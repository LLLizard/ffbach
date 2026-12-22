//! Local filesystem [`AudioProber`] implementation with native `Read + Seek` parsing on
//! `tokio::task::spawn_blocking` and async `ffprobe` subprocess fallback.

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use ffbach_core::{
    AudioProbe, IoEndpoint, ProbeParseError, parse_ffprobe_json, probe_native, scan_mp4_faststart,
};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use crate::capabilities::default_ffprobe_binary;
use crate::engine::safe_ffmpeg_file_arg;
use crate::lifecycle::{ChildTreeGuard, ProcessSupervisor};
use crate::{AudioProber, ProbeError};

/// Default timeout for fallback `ffprobe` subprocesses before terminating hung probes.
pub const DEFAULT_FFPROBE_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum JSON bytes retained from `ffprobe` stdout (remaining bytes are still drained to EOF).
const MAX_FFPROBE_STDOUT_BYTES: usize = 16 * 1024 * 1024;

/// Maximum `stderr` bytes retained from `ffprobe` (remaining bytes are still drained to EOF).
const MAX_FFPROBE_STDERR_BYTES: usize = 256 * 1024;

/// Desktop [`AudioProber`] backed by `ffbach-core`'s native `Read + Seek` parsers and an async
/// `ffprobe` fallback for exotic containers or malformed headers.
#[derive(Debug, Clone)]
pub struct LocalAudioProber {
    ffprobe_path: Option<PathBuf>,
    supervisor: Option<Arc<ProcessSupervisor>>,
    ffprobe_timeout: Duration,
}

impl LocalAudioProber {
    /// Creates a new prober resolving `ffprobe` via [`default_ffprobe_binary`]
    /// (`FFBACH_FFPROBE_PATH`, sibling next to `FFBACH_FFMPEG_PATH`, or `PATH`) lazily on
    /// `spawn_blocking` only when fallback probing is required.
    pub fn new() -> Self {
        Self {
            ffprobe_path: None,
            supervisor: None,
            ffprobe_timeout: DEFAULT_FFPROBE_TIMEOUT,
        }
    }

    /// Creates a new prober using a specific `ffprobe` executable path.
    pub fn with_ffprobe_path(path: impl Into<PathBuf>) -> Self {
        Self {
            ffprobe_path: Some(path.into()),
            supervisor: None,
            ffprobe_timeout: DEFAULT_FFPROBE_TIMEOUT,
        }
    }

    /// Attaches a shared [`ProcessSupervisor`] so `ffprobe` fallback subprocesses inherit OS-level
    /// containment (Win32 Job Object / Unix process group) and PID tracking alongside `ffmpeg`
    /// workers.
    pub fn with_process_supervisor(mut self, supervisor: Arc<ProcessSupervisor>) -> Self {
        self.supervisor = Some(supervisor);
        self
    }

    /// Overrides the maximum duration to wait for a fallback `ffprobe` subprocess before
    /// terminating it and returning [`ProbeError::FallbackFailed`].
    pub fn with_ffprobe_timeout(mut self, timeout: Duration) -> Self {
        self.ffprobe_timeout = timeout;
        self
    }

    async fn probe_with_ffprobe(
        &self,
        endpoint: &IoEndpoint,
        path: &Path,
        mp4_faststart: Option<bool>,
        cancel: CancellationToken,
    ) -> Result<AudioProbe, ProbeError> {
        if cancel.is_cancelled() {
            return Err(ProbeError::Cancelled {
                endpoint: endpoint.clone(),
            });
        }

        let ffprobe_path = match &self.ffprobe_path {
            Some(path) => path.clone(),
            None => tokio::task::spawn_blocking(default_ffprobe_binary)
                .await
                .unwrap_or_else(|_| PathBuf::from("ffprobe")),
        };

        if cancel.is_cancelled() {
            return Err(ProbeError::Cancelled {
                endpoint: endpoint.clone(),
            });
        }

        let mut cmd = Command::new(&ffprobe_path);
        cmd.args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            "-i",
        ])
        .arg(safe_ffmpeg_file_arg(path))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

        #[cfg(windows)]
        {
            cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NEW_PROCESS_GROUP);
        }

        #[cfg(unix)]
        {
            cmd.process_group(0);
        }

        let pid_guard;
        let mut child = cmd.spawn().map_err(|err| ProbeError::FallbackFailed {
            endpoint: endpoint.clone(),
            message: format!("failed to spawn {ffprobe_path:?}: {err}"),
        })?;

        let mut child_tree_guard = self.supervisor.as_ref().and_then(|sup| {
            sup.supervise_child(&child)
                .unwrap_or_else(|_| ChildTreeGuard::fallback_for_child(&child))
        });

        pid_guard = self
            .supervisor
            .as_ref()
            .and_then(|sup| child.id().map(|pid| sup.track_child_pid(pid)));

        let mut stdout_pipe = child.stdout.take();
        let mut stderr_pipe = child.stderr.take();

        enum WaitOutcome<T> {
            Cancelled,
            TimedOut,
            Completed(T),
        }

        let wait_outcome = tokio::select! {
            biased;
            _ = cancel.cancelled() => WaitOutcome::Cancelled,
            timed = tokio::time::timeout(self.ffprobe_timeout, async {
                tokio::join!(
                    child.wait(),
                    drain_pipe_capped(&mut stdout_pipe, MAX_FFPROBE_STDOUT_BYTES),
                    drain_pipe_capped(&mut stderr_pipe, MAX_FFPROBE_STDERR_BYTES),
                )
            }) => match timed {
                Ok(res) => WaitOutcome::Completed(res),
                Err(_) => WaitOutcome::TimedOut,
            },
        };

        let (status_res, stdout_bytes, stderr_bytes) = match wait_outcome {
            WaitOutcome::Cancelled => {
                if let Some(tree) = child_tree_guard.take() {
                    tree.terminate_and_close();
                }
                let _ = child.kill().await;
                drop(stdout_pipe);
                drop(stderr_pipe);
                drop(pid_guard);
                return Err(ProbeError::Cancelled {
                    endpoint: endpoint.clone(),
                });
            }
            WaitOutcome::TimedOut => {
                if let Some(tree) = child_tree_guard.take() {
                    tree.terminate_and_close();
                }
                let _ = child.kill().await;
                drop(stdout_pipe);
                drop(stderr_pipe);
                drop(pid_guard);
                return Err(ProbeError::FallbackFailed {
                    endpoint: endpoint.clone(),
                    message: format!(
                        "ffprobe timed out after {:.2}s",
                        self.ffprobe_timeout.as_secs_f64()
                    ),
                });
            }
            WaitOutcome::Completed(triple) => {
                if let Some(tree) = child_tree_guard.take() {
                    tree.disarm();
                }
                drop(pid_guard);
                triple
            }
        };

        let status = status_res.map_err(|err| ProbeError::FallbackFailed {
            endpoint: endpoint.clone(),
            message: format!("failed waiting for {ffprobe_path:?}: {err}"),
        })?;

        if cancel.is_cancelled() {
            return Err(ProbeError::Cancelled {
                endpoint: endpoint.clone(),
            });
        }

        if !status.success() {
            let stderr = String::from_utf8_lossy(&stderr_bytes).trim().to_string();
            let message = if stderr.is_empty() {
                format!("ffprobe exited with status {:?}", status.code())
            } else {
                stderr
            };
            return Err(ProbeError::FallbackFailed {
                endpoint: endpoint.clone(),
                message,
            });
        }

        let stdout = String::from_utf8(stdout_bytes).map_err(|err| ProbeError::FallbackFailed {
            endpoint: endpoint.clone(),
            message: format!("ffprobe returned non-UTF-8 JSON: {err}"),
        })?;

        let mut probe = parse_ffprobe_json(&stdout).map_err(|err| match err {
            ProbeParseError::NoAudioStream => ProbeError::Parse {
                endpoint: endpoint.clone(),
                message: err.to_string(),
            },
            other => ProbeError::FallbackFailed {
                endpoint: endpoint.clone(),
                message: other.to_string(),
            },
        })?;

        if probe.container == "mp4" && probe.mp4_faststart.is_none() {
            probe.mp4_faststart = mp4_faststart;
        }

        Ok(probe)
    }
}

async fn drain_pipe_capped<R: AsyncRead + Unpin>(
    pipe: &mut Option<R>,
    max_bytes: usize,
) -> Vec<u8> {
    let Some(reader) = pipe.as_mut() else {
        return Vec::new();
    };
    let mut captured = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let remaining = max_bytes.saturating_sub(captured.len());
                if remaining > 0 {
                    captured.extend_from_slice(&chunk[..n.min(remaining)]);
                }
            }
        }
    }
    captured
}

impl Default for LocalAudioProber {
    fn default() -> Self {
        Self::new()
    }
}

enum NativeProbeResult {
    Ready(Box<AudioProbe>),
    IoError(String),
    NeedsFallback { mp4_faststart: Option<bool> },
}

#[async_trait]
impl AudioProber for LocalAudioProber {
    async fn probe(&self, endpoint: &IoEndpoint) -> Result<AudioProbe, ProbeError> {
        self.probe_cancellable(endpoint, CancellationToken::new())
            .await
    }

    async fn probe_cancellable(
        &self,
        endpoint: &IoEndpoint,
        cancel: CancellationToken,
    ) -> Result<AudioProbe, ProbeError> {
        if cancel.is_cancelled() {
            return Err(ProbeError::Cancelled {
                endpoint: endpoint.clone(),
            });
        }

        let path = match endpoint.as_local_path() {
            Some(path) => path.to_path_buf(),
            None => {
                return Err(ProbeError::UnsupportedEndpoint {
                    endpoint: endpoint.clone(),
                });
            }
        };

        let blocking_path = path.clone();
        let native_result = tokio::task::spawn_blocking(move || -> NativeProbeResult {
            let file = match File::open(&blocking_path) {
                Ok(file) => file,
                Err(err) => return NativeProbeResult::IoError(err.to_string()),
            };

            let mut reader = BufReader::new(file);
            let ext_hint = blocking_path.extension().and_then(|ext| ext.to_str());

            match probe_native(&mut reader, ext_hint) {
                Ok(probe) => NativeProbeResult::Ready(Box::new(probe)),
                Err(ProbeParseError::Io { message }) => NativeProbeResult::IoError(message),
                Err(_) => {
                    let mp4_faststart = scan_mp4_faststart(&mut reader);
                    NativeProbeResult::NeedsFallback { mp4_faststart }
                }
            }
        })
        .await
        .map_err(|err| ProbeError::Io {
            endpoint: endpoint.clone(),
            message: format!("blocking probe task failed: {err}"),
        })?;

        if cancel.is_cancelled() {
            return Err(ProbeError::Cancelled {
                endpoint: endpoint.clone(),
            });
        }

        match native_result {
            NativeProbeResult::Ready(mut probe) => {
                if probe
                    .cover_art
                    .as_ref()
                    .is_some_and(|cover| cover.stream_index.is_none())
                {
                    // Rare ambiguous case (e.g. MP4 with real video + cover art, multi-track MP4,
                    // or WAV/OGG/AIFF with cover): refine the exact FFmpeg `attached_pic` stream
                    // index via `ffprobe` while preserving native container metadata.
                    match self
                        .probe_with_ffprobe(endpoint, &path, probe.mp4_faststart, cancel)
                        .await
                    {
                        Ok(refined) => {
                            probe.cover_art = refined.cover_art;
                        }
                        Err(ProbeError::Cancelled { endpoint }) => {
                            return Err(ProbeError::Cancelled { endpoint });
                        }
                        Err(_) => {
                            // Keep native probe intact; core planner safely degrades to `-vn` + Warning.
                        }
                    }
                }
                Ok(*probe)
            }
            NativeProbeResult::IoError(message) => Err(ProbeError::Io {
                endpoint: endpoint.clone(),
                message,
            }),
            NativeProbeResult::NeedsFallback { mp4_faststart } => {
                self.probe_with_ffprobe(endpoint, &path, mp4_faststart, cancel)
                    .await
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[tokio::test]
    async fn missing_file_returns_io_without_spawning_ffprobe() {
        let dir = tempdir().expect("create temp dir");
        let prober = LocalAudioProber::with_ffprobe_path("ffprobe-does-not-exist-binary");
        let err = prober
            .probe(&IoEndpoint::local_path(dir.path().join("missing.wav")))
            .await
            .unwrap_err();
        assert!(matches!(err, ProbeError::Io { .. }));
    }
}
