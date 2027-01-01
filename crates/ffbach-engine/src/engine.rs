//! Local FFmpeg and filesystem execution backend implementing [`AudioEngine`].
//!
//! All blocking filesystem work (`std::fs::create_dir_all`, atomic copy/rename, cleanup, metadata)
//! runs on `tokio::task::spawn_blocking`, never on async worker threads.

use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File};
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use ffbach_core::{
    BatchEvent, ConversionPlan, IoEndpoint, LoudnormPass2Mode, PlannedAction, PlannedJob,
    ProbeParseError, TimeRange, build_loudnorm_pass1_filtergraph, parse_loudnorm_json,
    probe_native, resolve_loudnorm_pass2_plan,
};
use tokio::io::AsyncReadExt;
use tokio::process::{ChildStderr, Command};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::atomic::{
    RenameRetryConfig, copy_file_atomic_cancellable, delete_source_if_distinct, rename_atomic,
    temp_path_for_job,
};
use crate::capabilities::default_ffmpeg_binary;
use crate::dispatcher::ThreadBudget;
use crate::lifecycle::{ChildTreeGuard, JobObjectStatus, ProcessSupervisor};
use crate::progress::{ProgressSummary, stream_ffmpeg_progress};
use crate::{AudioEngine, EngineError, JobExecutionOptions, JobOutcome};

/// Upper bound on `stderr` bytes retained per `ffmpeg` process (remaining bytes are still drained
/// to EOF so the child never blocks on a full OS pipe buffer).
const MAX_CAPTURED_STDERR_BYTES: usize = 256 * 1024;

/// Maximum UTF-8 character length of concise `stderr` diagnostics when `--debug` is disabled.
const MAX_CONCISE_STDERR_CHARS: usize = 400;

/// Diagnostic message emitted by [`FfmpegAudioEngine`] when `--debug` mode is active.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugLog {
    pub job_id: u64,
    pub message: String,
}

struct FfmpegPassRequest<'a> {
    job_id: u64,
    pass: u8,
    args: &'a [OsString],
    info_loglevel: bool,
    debug_label: &'a str,
}

struct PassOutcome {
    stderr: String,
    progress: ProgressSummary,
}

type DebugSink = Arc<dyn Fn(DebugLog) + Send + Sync>;

/// Local execution backend executing [`PlannedJob`] actions via atomic temporary files
/// (`.ffbach.<short_stem>.<pid>.<job_id>.tmp.<ext>`) committed with same-filesystem `rename`.
#[derive(Clone)]
pub struct FfmpegAudioEngine {
    ffmpeg_binary: PathBuf,
    rename_retry: RenameRetryConfig,
    supervisor: Arc<ProcessSupervisor>,
    debug: bool,
    debug_sink: Option<DebugSink>,
}

impl fmt::Debug for FfmpegAudioEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FfmpegAudioEngine")
            .field("ffmpeg_binary", &self.ffmpeg_binary)
            .field("rename_retry", &self.rename_retry)
            .field("supervisor", &self.supervisor)
            .field("debug", &self.debug)
            .field("has_debug_sink", &self.debug_sink.is_some())
            .finish()
    }
}

impl Default for FfmpegAudioEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl FfmpegAudioEngine {
    /// Creates an engine using [`default_ffmpeg_binary`] (`FFBACH_FFMPEG_PATH` or `"ffmpeg"`
    /// resolved from `PATH`).
    pub fn new() -> Self {
        Self {
            ffmpeg_binary: default_ffmpeg_binary(),
            rename_retry: RenameRetryConfig::platform_default(),
            supervisor: Arc::new(ProcessSupervisor::new()),
            debug: false,
            debug_sink: None,
        }
    }

    /// Creates an engine targeting a specific `ffmpeg` binary path.
    pub fn with_binary(ffmpeg_binary: impl Into<PathBuf>) -> Self {
        Self {
            ffmpeg_binary: ffmpeg_binary.into(),
            rename_retry: RenameRetryConfig::platform_default(),
            supervisor: Arc::new(ProcessSupervisor::new()),
            debug: false,
            debug_sink: None,
        }
    }

    /// Overrides the atomic `rename` / cleanup retry configuration.
    pub fn with_rename_retry(mut self, rename_retry: RenameRetryConfig) -> Self {
        self.rename_retry = rename_retry;
        self
    }

    /// Enables or disables diagnostic debug mode (full FFmpeg command/stderr diagnostics and
    /// one-time [`BatchEvent::Warning`] if the Win32 Job Object degrades to non-fatal fallback).
    pub fn with_debug(mut self, debug: bool) -> Self {
        self.debug = debug;
        self
    }

    /// Attaches a non-blocking diagnostic sink receiving [`DebugLog`] records (executed FFmpeg
    /// commands, stream-copy traces, and non-empty `stderr` output) when `debug == true`.
    pub fn with_debug_sink(mut self, sink: Arc<dyn Fn(DebugLog) + Send + Sync>) -> Self {
        self.debug_sink = Some(sink);
        self
    }

    fn emit_debug(&self, job_id: u64, message: impl Into<String>) {
        if self.debug
            && let Some(sink) = &self.debug_sink
        {
            sink(DebugLog {
                job_id,
                message: message.into(),
            });
        }
    }

    /// Attaches a custom shared [`ProcessSupervisor`] (for example to share a single Win32 Job
    /// Object across multiple engine handles or to exercise fallback handling in tests).
    pub fn with_process_supervisor(mut self, supervisor: Arc<ProcessSupervisor>) -> Self {
        self.supervisor = supervisor;
        self
    }

    /// Returns the configured `ffmpeg` binary path.
    pub fn ffmpeg_binary(&self) -> &Path {
        &self.ffmpeg_binary
    }

    /// Returns the shared [`ProcessSupervisor`] managing child containment and `.tmp` tracking.
    pub fn process_supervisor(&self) -> &Arc<ProcessSupervisor> {
        &self.supervisor
    }

    /// Returns the runtime status of the engine's OS-level Job Object containment.
    pub fn job_object_status(&self) -> JobObjectStatus {
        self.supervisor.job_object_status()
    }

    /// Returns `true` if diagnostic debug mode is enabled.
    pub fn is_debug(&self) -> bool {
        self.debug
    }

    async fn run_ffmpeg_pass(
        &self,
        req: FfmpegPassRequest<'_>,
        cancel: &CancellationToken,
        events: &mpsc::Sender<BatchEvent>,
    ) -> Result<PassOutcome, EngineError> {
        let job_id = req.job_id;
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled { job_id });
        }

        self.emit_debug(
            job_id,
            format!(
                "{}: {}",
                req.debug_label,
                format_ffmpeg_command(&self.ffmpeg_binary, req.args)
            ),
        );

        let mut cmd = Command::new(&self.ffmpeg_binary);
        cmd.args(req.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        #[cfg(windows)]
        {
            // Isolate child processes from parent console `CTRL_C_EVENT` broadcasts so
            // `ffbach` owns cooperative termination and `.tmp` cleanup deterministically.
            cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NEW_PROCESS_GROUP);
        }

        #[cfg(unix)]
        {
            // Place each child in its own process group (`pgid == pid`) so cancellation or
            // abort terminates wrapper scripts and all descendants via `SIGKILL`.
            cmd.process_group(0);
        }

        // Declare `pid_guard` before `child` and `child_tree_guard` so that on abrupt task abort
        // Rust drops `child_tree_guard` first (terminating the entire child/shim tree) before
        // `child`, `pid_guard`, and the outer `TempFileGuard`.
        let pid_guard;
        let mut child = cmd.spawn().map_err(|err| EngineError::Io {
            job_id,
            message: format!("failed to spawn {:?}: {err}", self.ffmpeg_binary),
        })?;

        let mut child_tree_guard = match self.supervisor.supervise_child(&child) {
            Ok(guard) => guard,
            Err(reason) => {
                if self.debug
                    && let Some(warning) = self.supervisor.take_fallback_warning_once(&reason)
                {
                    let _ = events
                        .send(BatchEvent::Warning {
                            job_id: None,
                            message: warning,
                        })
                        .await;
                }
                ChildTreeGuard::fallback_for_child(&child)
            }
        };

        pid_guard = child.id().map(|pid| self.supervisor.track_child_pid(pid));

        let mut stdout_pipe = child.stdout.take();
        let mut stderr_pipe = child.stderr.take();

        let wait_outcome = tokio::select! {
            biased;
            _ = cancel.cancelled() => None,
            res = async {
                tokio::join!(
                    child.wait(),
                    stream_ffmpeg_progress(&mut stdout_pipe, job_id, req.pass, events),
                    drain_stderr_capped(&mut stderr_pipe, MAX_CAPTURED_STDERR_BYTES),
                )
            } => Some(res),
        };

        let (status_res, progress, stderr_bytes) = match wait_outcome {
            None => {
                // Terminate the entire process tree (including Chocolatey/Scoop shims) and reap
                // the direct child BEFORE returning so OS handles are closed and zero orphan
                // `ffmpeg` processes survive.
                if let Some(tree) = child_tree_guard.take() {
                    tree.terminate_and_close();
                }
                let _ = child.kill().await;
                drop(stdout_pipe);
                drop(stderr_pipe);
                drop(pid_guard);
                return Err(EngineError::Cancelled { job_id });
            }
            Some(triple) => {
                if let Some(tree) = child_tree_guard.take() {
                    tree.disarm();
                }
                drop(pid_guard);
                triple
            }
        };

        let status = status_res.map_err(|err| EngineError::Io {
            job_id,
            message: format!("failed waiting for ffmpeg: {err}"),
        })?;

        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled { job_id });
        }

        let raw_stderr = String::from_utf8_lossy(&stderr_bytes).into_owned();
        if !status.success() {
            let formatted = if req.info_loglevel && !self.debug {
                format_info_mode_error_stderr(&raw_stderr)
            } else {
                format_ffmpeg_stderr(&raw_stderr, self.debug)
            };
            let detail = if formatted.is_empty() {
                format!("ffmpeg exited with status {:?}", status.code())
            } else {
                formatted
            };
            return Err(EngineError::ProcessFailed {
                job_id,
                message: detail,
            });
        }

        let trimmed = raw_stderr.trim();
        if !trimmed.is_empty() {
            if req.debug_label == "command" {
                self.emit_debug(job_id, format!("stderr:\n{trimmed}"));
            } else {
                self.emit_debug(job_id, format!("{} stderr:\n{trimmed}", req.debug_label));
            }
        }

        Ok(PassOutcome {
            stderr: raw_stderr,
            progress,
        })
    }
}

/// Formats a local filesystem path as a safe `ffmpeg`/`ffprobe` file argument.
///
/// Relative paths whose first normal component starts with `-` (option injection on positional
/// outputs) or contains `:` (interpreted by `libavformat` as a protocol scheme such as `http:`,
/// `tcp:`, or `concat:`) are prefixed with `.` + the platform separator using raw encoded bytes
/// (preserving non-UTF-8 Unix filenames losslessly).
pub(crate) fn safe_ffmpeg_file_arg(path: &Path) -> OsString {
    if path.is_absolute() {
        return path.as_os_str().to_os_string();
    }
    match path.components().next() {
        Some(Component::Normal(first)) => {
            let bytes = first.as_encoded_bytes();
            if bytes.starts_with(b"-") || bytes.contains(&b':') {
                Path::new(".").join(path).into_os_string()
            } else {
                path.as_os_str().to_os_string()
            }
        }
        _ => path.as_os_str().to_os_string(),
    }
}

/// Builds the exact `ffmpeg` argument list for [`PlannedAction::StreamCopyRemux`] or
/// [`PlannedAction::Convert`] using [`ThreadBudget::Unbounded`], returning `None` for filesystem
/// copy or skip actions.
pub fn build_ffmpeg_args(
    source: &Path,
    destination: &Path,
    action: &PlannedAction,
) -> Option<Vec<OsString>> {
    build_ffmpeg_args_with_budget(source, destination, action, ThreadBudget::Unbounded)
}

/// Builds the exact `ffmpeg` Pass 1 measurement argument list (`-v info ... -f null -`) for a
/// 2-pass `loudnorm-linear` [`ConversionPlan`] using [`ThreadBudget::Unbounded`].
pub fn build_loudnorm_pass1_args(source: &Path, plan: &ConversionPlan) -> Option<Vec<OsString>> {
    build_loudnorm_pass1_args_with_budget(source, plan, ThreadBudget::Unbounded)
}

/// Builds the exact `ffmpeg` Pass 1 measurement argument list (`-v info ... -f null -`) for a
/// 2-pass `loudnorm-linear` [`ConversionPlan`] with an explicit [`ThreadBudget`].
pub fn build_loudnorm_pass1_args_with_budget(
    source: &Path,
    plan: &ConversionPlan,
    thread_budget: ThreadBudget,
) -> Option<Vec<OsString>> {
    let af = build_loudnorm_pass1_filtergraph(plan)?;
    let mut args = build_ffmpeg_prefix_with_loglevel(source, thread_budget, "info", false);
    args.push(OsString::from("-vn"));
    args.push(OsString::from("-af"));
    args.push(OsString::from(af));
    args.push(OsString::from("-f"));
    args.push(OsString::from("null"));
    args.push(OsString::from("-"));
    Some(args)
}

/// Builds the exact `ffmpeg` argument list for [`PlannedAction::StreamCopyRemux`] or
/// [`PlannedAction::Convert`] with streaming `-progress pipe:1` output and an explicit
/// [`ThreadBudget`] (Tail Optimization).
pub fn build_ffmpeg_args_with_budget(
    source: &Path,
    destination: &Path,
    action: &PlannedAction,
    thread_budget: ThreadBudget,
) -> Option<Vec<OsString>> {
    match action {
        PlannedAction::StreamCopyFile
        | PlannedAction::SkipExisting
        | PlannedAction::SkipUpToDate => None,
        PlannedAction::StreamCopyRemux(remux) => {
            let mut args = build_ffmpeg_prefix(source, thread_budget);
            push_cover_args(&mut args, remux.strip_cover, remux.copy_cover_stream_index);
            args.push(OsString::from("-c:a"));
            args.push(OsString::from("copy"));
            if remux.mp4_faststart {
                args.push(OsString::from("-movflags"));
                args.push(OsString::from("+faststart"));
            }
            if remux.container.eq_ignore_ascii_case("wav") {
                args.push(OsString::from("-rf64"));
                args.push(OsString::from("auto"));
            }
            args.push(safe_ffmpeg_file_arg(destination));
            Some(args)
        }
        PlannedAction::Convert(plan) => Some(build_convert_args_with_loglevel(
            source,
            destination,
            plan,
            thread_budget,
            "error",
        )),
        _ => None,
    }
}

fn build_convert_args_with_loglevel(
    source: &Path,
    destination: &Path,
    plan: &ConversionPlan,
    thread_budget: ThreadBudget,
    loglevel: &str,
) -> Vec<OsString> {
    let mut args = build_ffmpeg_prefix_with_loglevel(source, thread_budget, loglevel, true);
    push_cover_args(&mut args, plan.strip_cover, plan.copy_cover_stream_index);
    if let Some(af) = plan.audio_filtergraph() {
        args.push(OsString::from("-af"));
        args.push(OsString::from(af));
    }
    args.push(OsString::from("-c:a"));
    args.push(OsString::from(&plan.encoder));
    if let ThreadBudget::Capped { threads, .. } = thread_budget {
        args.push(OsString::from("-threads"));
        args.push(OsString::from(threads.max(1).to_string()));
    }
    for arg in &plan.codec_args {
        args.push(OsString::from(arg));
    }
    args.push(safe_ffmpeg_file_arg(destination));
    args
}

fn build_ffmpeg_prefix(source: &Path, thread_budget: ThreadBudget) -> Vec<OsString> {
    build_ffmpeg_prefix_with_loglevel(source, thread_budget, "error", true)
}

fn build_ffmpeg_prefix_with_loglevel(
    source: &Path,
    thread_budget: ThreadBudget,
    loglevel: &str,
    map_metadata: bool,
) -> Vec<OsString> {
    let mut args = vec![
        OsString::from("-hide_banner"),
        OsString::from("-nostdin"),
        OsString::from("-v"),
        OsString::from(loglevel),
        OsString::from("-nostats"),
        OsString::from("-progress"),
        OsString::from("pipe:1"),
        OsString::from("-y"),
    ];
    if let ThreadBudget::Capped {
        threads,
        filter_threads,
    } = thread_budget
    {
        // Global filtergraph budget + input decoder thread cap before `-i`.
        args.push(OsString::from("-filter_threads"));
        args.push(OsString::from(filter_threads.max(1).to_string()));
        args.push(OsString::from("-threads"));
        args.push(OsString::from(threads.max(1).to_string()));
    }
    args.push(OsString::from("-i"));
    args.push(safe_ffmpeg_file_arg(source));
    if map_metadata {
        args.push(OsString::from("-map_metadata"));
        args.push(OsString::from("0"));
    }
    args.push(OsString::from("-map"));
    args.push(OsString::from("0:a:0"));
    args
}

/// Formats an `ffmpeg` invocation into a readable single-line command string for `--debug` output.
pub fn format_ffmpeg_command(binary: &Path, args: &[OsString]) -> String {
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(quote_command_arg(&binary.to_string_lossy()));
    for arg in args {
        parts.push(quote_command_arg(&arg.to_string_lossy()));
    }
    parts.join(" ")
}

fn quote_command_arg(value: &str) -> String {
    if value.is_empty()
        || value
            .chars()
            .any(|ch| ch.is_whitespace() || ch == '"' || ch == '\'')
    {
        let escaped = value.replace('"', "\\\"");
        format!("\"{escaped}\"")
    } else {
        value.to_string()
    }
}

/// Formats captured `ffmpeg` `stderr` into concise root-cause diagnostics by default, or returns
/// the full trimmed `stderr` capture when `debug == true`.
pub fn format_ffmpeg_stderr(raw: &str, debug: bool) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if debug {
        return trimmed.to_string();
    }

    let mut lines: Vec<&str> = Vec::new();
    for line in trimmed.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if lines.last().copied() != Some(line) {
            lines.push(line);
        }
    }

    let summary = match lines.as_slice() {
        [] => String::new(),
        [only] => (*only).to_string(),
        [first, second] => format!("{first}; {second}"),
        [first, .., last] => {
            if first == last {
                (*first).to_string()
            } else {
                format!("{first}; {last}")
            }
        }
    };

    if summary.chars().count() <= MAX_CONCISE_STDERR_CHARS {
        summary
    } else {
        let truncated: String = summary
            .chars()
            .take(MAX_CONCISE_STDERR_CHARS.saturating_sub(3))
            .collect();
        format!("{truncated}...")
    }
}

pub(crate) fn format_info_mode_error_stderr(raw: &str) -> String {
    let filtered: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|line| {
            !line.is_empty()
                && !line.starts_with("Input #")
                && !line.starts_with("Output #")
                && !line.starts_with("Duration:")
                && !line.starts_with("Stream #")
                && !line.starts_with("Stream mapping:")
                && !line.starts_with("Press [q]")
                && !line.starts_with("Metadata:")
                && !line.starts_with("Side data:")
                && !line.starts_with("Chapter #")
                && !line.starts_with("encoder ")
                && !line.starts_with("encoder\t")
                && !line.starts_with("size=")
                && !line.starts_with("[out#")
                && !line.starts_with("[Parsed_loudnorm_")
                && *line != "{"
                && *line != "}"
        })
        .collect();
    if filtered.is_empty() {
        format_ffmpeg_stderr(raw, false)
    } else {
        format_ffmpeg_stderr(&filtered.join("\n"), false)
    }
}

fn push_cover_args(
    args: &mut Vec<OsString>,
    strip_cover: bool,
    copy_cover_stream_index: Option<u32>,
) {
    if !strip_cover && let Some(idx) = copy_cover_stream_index {
        args.push(OsString::from("-map"));
        args.push(OsString::from(format!("0:{idx}")));
        args.push(OsString::from("-c:v"));
        args.push(OsString::from("copy"));
        args.push(OsString::from("-disposition:v:0"));
        args.push(OsString::from("attached_pic"));
    } else {
        args.push(OsString::from("-vn"));
    }
}

fn local_path_or_err(endpoint: &IoEndpoint) -> Result<PathBuf, EngineError> {
    endpoint
        .as_local_path()
        .map(Path::to_path_buf)
        .ok_or_else(|| EngineError::UnsupportedEndpoint {
            endpoint: endpoint.clone(),
        })
}

async fn ensure_parent_dir(job_id: u64, destination: PathBuf) -> Result<(), EngineError> {
    tokio::task::spawn_blocking(move || {
        if let Some(parent) = destination.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        Ok::<(), std::io::Error>(())
    })
    .await
    .map_err(|err| EngineError::Io {
        job_id,
        message: format!("parent directory task panicked: {err}"),
    })?
    .map_err(|err| EngineError::Io {
        job_id,
        message: format!("failed to create destination directory: {err}"),
    })
}

fn plan_has_silenceremove(action: &PlannedAction) -> bool {
    matches!(
        action,
        PlannedAction::Convert(plan)
            if plan
                .filter_chain
                .iter()
                .any(|stage| stage.starts_with("silenceremove="))
    )
}

async fn validate_temp_output(
    job_id: u64,
    tmp_path: PathBuf,
    check_audio_samples: bool,
    silence_removal_active: bool,
    progress: ProgressSummary,
) -> Result<u64, EngineError> {
    tokio::task::spawn_blocking(move || {
        let meta = fs::metadata(&tmp_path).map_err(|err| EngineError::Io {
            job_id,
            message: format!("failed to inspect temporary output file: {err}"),
        })?;
        if !meta.is_file() || meta.len() == 0 {
            return Err(EngineError::ProcessFailed {
                job_id,
                message: "ffmpeg produced an empty output file; existing files preserved"
                    .to_string(),
            });
        }

        if check_audio_samples {
            let ext = tmp_path.extension().and_then(|e| e.to_str());
            let mut file = File::open(&tmp_path).map_err(|err| EngineError::Io {
                job_id,
                message: format!("failed to open temporary output file for validation: {err}"),
            })?;

            let has_audio_samples = match probe_native(&mut file, ext) {
                Ok(probe) => probe.duration_secs.is_some_and(|d| d > 0.0),
                Err(ProbeParseError::UnsupportedFormat { .. }) => progress.max_out_time_secs > 0.0,
                Err(ProbeParseError::Io { message }) => {
                    return Err(EngineError::Io { job_id, message });
                }
                Err(_) => false,
            };

            if !has_audio_samples {
                let message = if silence_removal_active {
                    "all audio samples were removed by --trim-silence threshold; \
                     existing files preserved"
                } else {
                    "ffmpeg produced an output file with zero audio samples; \
                     existing files preserved"
                };
                return Err(EngineError::ProcessFailed {
                    job_id,
                    message: message.to_string(),
                });
            }
        }

        Ok(meta.len())
    })
    .await
    .map_err(|err| EngineError::Io {
        job_id,
        message: format!("temporary output validation task panicked: {err}"),
    })?
}

async fn drain_stderr_capped(pipe: &mut Option<ChildStderr>, max_bytes: usize) -> Vec<u8> {
    let Some(stderr) = pipe.as_mut() else {
        return Vec::new();
    };
    let mut captured = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match stderr.read(&mut chunk).await {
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

#[async_trait]
impl AudioEngine for FfmpegAudioEngine {
    async fn execute_job(
        &self,
        job: &PlannedJob,
        time_range: Option<TimeRange>,
        cancel: CancellationToken,
        events: mpsc::Sender<BatchEvent>,
    ) -> Result<JobOutcome, EngineError> {
        self.execute_job_with_options(
            job,
            time_range,
            JobExecutionOptions::default(),
            cancel,
            events,
        )
        .await
    }

    async fn execute_job_with_options(
        &self,
        job: &PlannedJob,
        time_range: Option<TimeRange>,
        options: JobExecutionOptions,
        cancel: CancellationToken,
        events: mpsc::Sender<BatchEvent>,
    ) -> Result<JobOutcome, EngineError> {
        let job_id = job.job_id;
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled { job_id });
        }
        if time_range.is_some() {
            return Err(EngineError::UnsupportedFeature {
                job_id,
                feature: "TimeRange slicing".to_string(),
            });
        }

        match &job.action {
            PlannedAction::SkipExisting => {
                let _ = events
                    .send(BatchEvent::JobSkipped {
                        job_id,
                        reason: "destination already exists".to_string(),
                    })
                    .await;
                return Ok(JobOutcome {
                    job_id,
                    elapsed_secs: 0.0,
                    output_bytes: None,
                });
            }
            PlannedAction::SkipUpToDate => {
                let _ = events
                    .send(BatchEvent::JobSkipped {
                        job_id,
                        reason: "destination is up to date".to_string(),
                    })
                    .await;
                return Ok(JobOutcome {
                    job_id,
                    elapsed_secs: 0.0,
                    output_bytes: None,
                });
            }
            PlannedAction::StreamCopyFile
            | PlannedAction::StreamCopyRemux(_)
            | PlannedAction::Convert(_) => {}
            other => {
                return Err(EngineError::UnsupportedFeature {
                    job_id,
                    feature: format!("planned action {other:?}"),
                });
            }
        }

        let source = local_path_or_err(&job.source)?;
        let destination = local_path_or_err(&job.destination)?;
        let started = Instant::now();

        let _ = events
            .send(BatchEvent::JobStarted {
                job_id,
                source: job.source.clone(),
                destination: job.destination.clone(),
            })
            .await;

        ensure_parent_dir(job_id, destination.clone()).await?;
        let tmp_path = temp_path_for_job(&destination, job_id);
        // Keep `tmp_guard` declared BEFORE spawning any child process so that on an abrupt future
        // drop / task abort, Rust drops `child` first (`kill_on_drop(true)`) and then deletes
        // `tmp_path` via `TempFileGuard::drop`.
        let tmp_guard = self.supervisor.track_temp(tmp_path.clone());

        let output_bytes = match &job.action {
            PlannedAction::StreamCopyFile => {
                self.emit_debug(
                    job_id,
                    format!(
                        "stream-copy (fs::copy): {} -> {}",
                        source.display(),
                        destination.display()
                    ),
                );
                match copy_file_atomic_cancellable(
                    job_id,
                    source.clone(),
                    tmp_path,
                    destination.clone(),
                    self.rename_retry,
                    cancel.clone(),
                )
                .await
                {
                    Ok(bytes) => {
                        tmp_guard.disarm();
                        bytes
                    }
                    Err(err) => {
                        tmp_guard.cleanup_async(self.rename_retry).await;
                        return Err(err);
                    }
                }
            }
            PlannedAction::StreamCopyRemux(_) | PlannedAction::Convert(_) => {
                if cancel.is_cancelled() {
                    tmp_guard.cleanup_async(self.rename_retry).await;
                    return Err(EngineError::Cancelled { job_id });
                }

                let two_pass_plan = match &job.action {
                    PlannedAction::Convert(plan) if plan.two_pass_loudnorm => {
                        build_loudnorm_pass1_args_with_budget(&source, plan, options.thread_budget)
                            .map(|pass1_args| (plan, pass1_args))
                    }
                    _ => None,
                };

                let silence_removal_active = plan_has_silenceremove(&job.action);

                let final_progress = if let Some((plan, pass1_args)) = two_pass_plan {
                    let pass1_outcome = match self
                        .run_ffmpeg_pass(
                            FfmpegPassRequest {
                                job_id,
                                pass: 1,
                                args: &pass1_args,
                                info_loglevel: true,
                                debug_label: "pass 1 command",
                            },
                            &cancel,
                            &events,
                        )
                        .await
                    {
                        Ok(outcome) => outcome,
                        Err(err) => {
                            tmp_guard.cleanup_async(self.rename_retry).await;
                            return Err(err);
                        }
                    };

                    let pass1_measurement = match parse_loudnorm_json(&pass1_outcome.stderr) {
                        Ok(m) => m,
                        Err(err) => {
                            tmp_guard.cleanup_async(self.rename_retry).await;
                            let message = if silence_removal_active
                                && pass1_outcome.progress.max_out_time_secs <= 0.0
                            {
                                "all audio samples were removed by --trim-silence threshold; \
                                 existing files preserved"
                                    .to_string()
                            } else {
                                format!(
                                    "loudnorm Pass 1 did not emit valid measurement JSON: {err}"
                                )
                            };
                            return Err(EngineError::ProcessFailed { job_id, message });
                        }
                    };

                    let pass2 = resolve_loudnorm_pass2_plan(
                        plan,
                        job.probe.sample_rate,
                        &pass1_measurement,
                    );
                    if let Some(warning) = pass2.warning {
                        let _ = events
                            .send(BatchEvent::Warning {
                                job_id: Some(job_id),
                                message: warning,
                            })
                            .await;
                    }

                    let inspect_pass2_json = pass2.mode == LoudnormPass2Mode::Linear;
                    let pass2_loglevel = if inspect_pass2_json { "info" } else { "error" };
                    let pass2_args = build_convert_args_with_loglevel(
                        &source,
                        &tmp_path,
                        &pass2.plan,
                        options.thread_budget,
                        pass2_loglevel,
                    );

                    let pass2_outcome = match self
                        .run_ffmpeg_pass(
                            FfmpegPassRequest {
                                job_id,
                                pass: 2,
                                args: &pass2_args,
                                info_loglevel: inspect_pass2_json,
                                debug_label: "pass 2 command",
                            },
                            &cancel,
                            &events,
                        )
                        .await
                    {
                        Ok(outcome) => outcome,
                        Err(err) => {
                            tmp_guard.cleanup_async(self.rename_retry).await;
                            return Err(err);
                        }
                    };

                    if inspect_pass2_json
                        && let Ok(pass2_measurement) = parse_loudnorm_json(&pass2_outcome.stderr)
                        && pass2_measurement.is_dynamic_fallback()
                    {
                        let _ = events
                            .send(BatchEvent::Warning {
                                job_id: Some(job_id),
                                message: "loudnorm-linear: FFmpeg fell back to dynamic mode \
                                          instead of linear mode (target LUFS/TP headroom or LRA \
                                          prevented pure linear gain)"
                                    .to_string(),
                            })
                            .await;
                    }

                    pass2_outcome.progress
                } else {
                    let args = build_ffmpeg_args_with_budget(
                        &source,
                        &tmp_path,
                        &job.action,
                        options.thread_budget,
                    )
                    .expect("remux and convert actions always build ffmpeg args");

                    match self
                        .run_ffmpeg_pass(
                            FfmpegPassRequest {
                                job_id,
                                pass: 1,
                                args: &args,
                                info_loglevel: false,
                                debug_label: "command",
                            },
                            &cancel,
                            &events,
                        )
                        .await
                    {
                        Ok(outcome) => outcome.progress,
                        Err(err) => {
                            tmp_guard.cleanup_async(self.rename_retry).await;
                            return Err(err);
                        }
                    }
                };

                let source_has_audio = job.probe.duration_secs.is_some_and(|d| d > 0.0);
                let check_audio_samples = silence_removal_active
                    || (source_has_audio && final_progress.max_out_time_secs <= 0.0);
                let output_bytes = match validate_temp_output(
                    job_id,
                    tmp_path.clone(),
                    check_audio_samples,
                    silence_removal_active,
                    final_progress,
                )
                .await
                {
                    Ok(bytes) => bytes,
                    Err(err) => {
                        tmp_guard.cleanup_async(self.rename_retry).await;
                        return Err(err);
                    }
                };

                match rename_atomic(job_id, tmp_path, destination.clone(), self.rename_retry).await
                {
                    Ok(()) => tmp_guard.disarm(),
                    Err(err) => {
                        // Idempotent cleanup: guarantees zero `.tmp` leftovers even if
                        // `rename_atomic` panicked before deleting `tmp_path`, while remaining a
                        // fast no-op on `NotFound` when already deleted.
                        tmp_guard.cleanup_async(self.rename_retry).await;
                        return Err(err);
                    }
                }
                output_bytes
            }
            PlannedAction::SkipExisting | PlannedAction::SkipUpToDate => unreachable!(),
            _ => unreachable!("unsupported planned actions are rejected above"),
        };

        if job.in_place && job.delete_source_after {
            delete_source_if_distinct(job_id, source, destination, self.rename_retry).await?;
        }

        let elapsed_secs = started.elapsed().as_secs_f64();
        let _ = events
            .send(BatchEvent::JobCompleted {
                job_id,
                elapsed_secs,
                output_bytes: Some(output_bytes),
            })
            .await;

        Ok(JobOutcome {
            job_id,
            elapsed_secs,
            output_bytes: Some(output_bytes),
        })
    }
}

#[cfg(test)]
mod tests {
    use ffbach_core::{ConversionPlan, RemuxPlan, SampleFormat};

    use super::*;

    fn to_strings(args: Vec<OsString>) -> Vec<String> {
        args.into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn build_ffmpeg_args_remux_and_convert() {
        let src = Path::new("in/source.mp4");
        let dst = Path::new("out/target.m4a");

        assert!(build_ffmpeg_args(src, dst, &PlannedAction::StreamCopyFile).is_none());
        assert!(build_ffmpeg_args(src, dst, &PlannedAction::SkipExisting).is_none());

        let remux = PlannedAction::StreamCopyRemux(RemuxPlan {
            container: "m4a".to_string(),
            mp4_faststart: true,
            strip_cover: true,
            copy_cover_stream_index: None,
        });
        let remux_args = to_strings(build_ffmpeg_args(src, dst, &remux).unwrap());
        assert_eq!(
            remux_args,
            vec![
                "-hide_banner",
                "-nostdin",
                "-v",
                "error",
                "-nostats",
                "-progress",
                "pipe:1",
                "-y",
                "-i",
                "in/source.mp4",
                "-map_metadata",
                "0",
                "-map",
                "0:a:0",
                "-vn",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                "out/target.m4a",
            ]
        );

        let wav_remux = PlannedAction::StreamCopyRemux(RemuxPlan {
            container: "wav".to_string(),
            mp4_faststart: false,
            strip_cover: true,
            copy_cover_stream_index: None,
        });
        let wav_args =
            to_strings(build_ffmpeg_args(src, Path::new("out/a.wav"), &wav_remux).unwrap());
        assert!(wav_args.windows(2).any(|w| w == ["-rf64", "auto"]));
        assert!(!wav_args.iter().any(|a| a == "-movflags"));

        let convert = PlannedAction::Convert(ConversionPlan {
            encoder: "flac".to_string(),
            container: "flac".to_string(),
            sample_rate: 48_000,
            channels: 2,
            sample_format: Some(SampleFormat::Int(24)),
            bitrate_bps: None,
            compression: Some(8),
            filter_chain: vec![
                "aresample=osr=48000:osf=s32:resampler=soxr:precision=28".to_string(),
            ],
            codec_args: vec![
                "-bits_per_raw_sample".to_string(),
                "24".to_string(),
                "-compression_level".to_string(),
                "8".to_string(),
            ],
            strip_cover: true,
            copy_cover_stream_index: None,
            two_pass_loudnorm: false,
        });
        let convert_args =
            to_strings(build_ffmpeg_args(src, Path::new("out/target.flac"), &convert).unwrap());
        assert_eq!(
            convert_args,
            vec![
                "-hide_banner",
                "-nostdin",
                "-v",
                "error",
                "-nostats",
                "-progress",
                "pipe:1",
                "-y",
                "-i",
                "in/source.mp4",
                "-map_metadata",
                "0",
                "-map",
                "0:a:0",
                "-vn",
                "-af",
                "aresample=osr=48000:osf=s32:resampler=soxr:precision=28",
                "-c:a",
                "flac",
                "-bits_per_raw_sample",
                "24",
                "-compression_level",
                "8",
                "out/target.flac",
            ]
        );
    }

    #[test]
    fn build_ffmpeg_args_includes_progress_and_thread_budget_flags() {
        let src = Path::new("in/source.wav");
        let dst = Path::new("out/target.flac");
        let convert = PlannedAction::Convert(ConversionPlan {
            encoder: "flac".to_string(),
            container: "flac".to_string(),
            sample_rate: 48_000,
            channels: 2,
            sample_format: Some(SampleFormat::Int(16)),
            bitrate_bps: None,
            compression: Some(5),
            filter_chain: vec![],
            codec_args: vec!["-compression_level".to_string(), "5".to_string()],
            strip_cover: true,
            copy_cover_stream_index: None,
            two_pass_loudnorm: false,
        });

        let unbounded = to_strings(
            build_ffmpeg_args_with_budget(src, dst, &convert, ThreadBudget::Unbounded).unwrap(),
        );
        assert!(unbounded.windows(2).any(|w| w == ["-progress", "pipe:1"]));
        assert!(unbounded.iter().any(|a| a == "-nostats"));
        assert!(!unbounded.iter().any(|a| a == "-threads"));
        assert!(!unbounded.iter().any(|a| a == "-filter_threads"));

        let capped = to_strings(
            build_ffmpeg_args_with_budget(
                src,
                dst,
                &convert,
                ThreadBudget::Capped {
                    threads: 4,
                    filter_threads: 2,
                },
            )
            .unwrap(),
        );
        let input_idx = capped.iter().position(|a| a == "-i").unwrap();
        // Decoder & filtergraph caps appear BEFORE `-i`.
        assert!(
            capped[..input_idx]
                .windows(2)
                .any(|w| w == ["-filter_threads", "2"])
        );
        assert!(
            capped[..input_idx]
                .windows(2)
                .any(|w| w == ["-threads", "4"])
        );
        // Encoder cap appears AFTER `-i`.
        assert!(
            capped[input_idx..]
                .windows(2)
                .any(|w| w == ["-threads", "4"])
        );
    }

    #[test]
    fn format_ffmpeg_stderr_concise_by_default_and_full_in_debug() {
        let raw = "\
[in#0 @ 0x1] Error opening input: Invalid data found when processing input
[in#0 @ 0x1] Error opening input: Invalid data found when processing input
Error opening input file bad.wav.
Error opening input files: Invalid data found when processing input
";
        let concise = format_ffmpeg_stderr(raw, false);
        assert_eq!(
            concise,
            "[in#0 @ 0x1] Error opening input: Invalid data found when processing input; Error opening input files: Invalid data found when processing input"
        );
        let full = format_ffmpeg_stderr(raw, true);
        assert_eq!(full, raw.trim());
        assert!(format_ffmpeg_stderr("   \n  ", false).is_empty());
    }

    #[test]
    fn format_ffmpeg_command_quotes_spaces_cleanly() {
        let cmd = format_ffmpeg_command(
            Path::new("ffmpeg"),
            &[
                OsString::from("-i"),
                OsString::from("my folder/track 01.wav"),
                OsString::from("-c:a"),
                OsString::from("flac"),
                OsString::from("out/track.flac"),
            ],
        );
        assert_eq!(
            cmd,
            "ffmpeg -i \"my folder/track 01.wav\" -c:a flac out/track.flac"
        );
    }

    #[test]
    fn build_loudnorm_pass1_args_and_info_error_filtering() {
        let plan = ConversionPlan {
            encoder: "flac".to_string(),
            container: "flac".to_string(),
            sample_rate: 44_100,
            channels: 1,
            sample_format: Some(SampleFormat::Int(16)),
            bitrate_bps: None,
            compression: Some(8),
            filter_chain: vec![
                "aformat=sample_fmts=dblp".to_string(),
                "highpass=f=80:poles=2".to_string(),
                "loudnorm=I=-16:TP=-1.5:LRA=11".to_string(),
                "aresample=osr=44100:osf=s16:resampler=soxr:precision=20:dither_method=triangular_hp"
                    .to_string(),
            ],
            codec_args: vec!["-compression_level".to_string(), "8".to_string()],
            strip_cover: false,
            copy_cover_stream_index: Some(1),
            two_pass_loudnorm: true,
        };

        let args = to_strings(
            build_loudnorm_pass1_args_with_budget(
                Path::new("in/voice.wav"),
                &plan,
                ThreadBudget::Capped {
                    threads: 2,
                    filter_threads: 1,
                },
            )
            .expect("2-pass plan builds Pass 1 args"),
        );
        assert_eq!(
            args,
            vec![
                "-hide_banner",
                "-nostdin",
                "-v",
                "info",
                "-nostats",
                "-progress",
                "pipe:1",
                "-y",
                "-filter_threads",
                "1",
                "-threads",
                "2",
                "-i",
                "in/voice.wav",
                "-map",
                "0:a:0",
                "-vn",
                "-af",
                "aformat=sample_fmts=dblp,highpass=f=80:poles=2,loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
                "-f",
                "null",
                "-",
            ]
        );

        let mut one_pass = plan;
        one_pass.two_pass_loudnorm = false;
        assert!(build_loudnorm_pass1_args(Path::new("in/voice.wav"), &one_pass).is_none());

        let noisy_err = "\
Input #0, wav, from 'bad.wav':
  Duration: 00:00:01.00, bitrate: 1411 kb/s
  Stream #0:0: Audio: pcm_s16le, 44100 Hz, stereo, s16
[in#0 @ 0x1] Error opening input: Invalid data found when processing input
Error opening input files: Invalid data found when processing input
";
        let concise = format_info_mode_error_stderr(noisy_err);
        assert!(!concise.contains("Input #0"));
        assert!(concise.contains("Invalid data found when processing input"));
    }

    #[tokio::test]
    async fn validate_temp_output_rejects_empty_and_zero_sample_files() {
        let dir = tempfile::TempDir::new().expect("temp dir");

        // 1. Missing file -> Io error.
        let missing = dir.path().join("missing.tmp.wav");
        let err = validate_temp_output(1, missing, false, false, ProgressSummary::default())
            .await
            .expect_err("missing temp file must fail");
        assert!(matches!(err, EngineError::Io { job_id: 1, .. }));

        // 2. Zero-byte file -> ProcessFailed even when check_audio_samples == false.
        let zero_bytes = dir.path().join("empty.tmp.flac");
        fs::write(&zero_bytes, b"").expect("write 0-byte file");
        let err = validate_temp_output(2, zero_bytes, false, false, ProgressSummary::default())
            .await
            .expect_err("0-byte temp file must fail");
        assert!(matches!(
            err,
            EngineError::ProcessFailed { job_id: 2, ref message }
                if message.contains("empty output file")
        ));

        // 3. Valid RIFF/WAVE header with 0 audio data bytes (44-byte header, data chunk size = 0).
        let mut zero_sample_wav = Vec::with_capacity(44);
        zero_sample_wav.extend_from_slice(b"RIFF");
        zero_sample_wav.extend_from_slice(&36u32.to_le_bytes());
        zero_sample_wav.extend_from_slice(b"WAVE");
        zero_sample_wav.extend_from_slice(b"fmt ");
        zero_sample_wav.extend_from_slice(&16u32.to_le_bytes());
        zero_sample_wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        zero_sample_wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        zero_sample_wav.extend_from_slice(&44_100u32.to_le_bytes());
        zero_sample_wav.extend_from_slice(&88_200u32.to_le_bytes());
        zero_sample_wav.extend_from_slice(&2u16.to_le_bytes());
        zero_sample_wav.extend_from_slice(&16u16.to_le_bytes());
        zero_sample_wav.extend_from_slice(b"data");
        zero_sample_wav.extend_from_slice(&0u32.to_le_bytes());

        let zero_samples_path = dir.path().join("silent.tmp.wav");
        fs::write(&zero_samples_path, &zero_sample_wav).expect("write 0-sample wav");
        let err = validate_temp_output(
            3,
            zero_samples_path,
            true,
            true,
            ProgressSummary {
                max_out_time_secs: 0.0,
                saw_valid_timestamp: false,
                saw_progress_end: true,
            },
        )
        .await
        .expect_err("0-sample wav must fail under silence removal check");
        assert!(matches!(
            err,
            EngineError::ProcessFailed { job_id: 3, ref message }
                if message.contains("--trim-silence")
        ));

        // 4. Valid non-empty RIFF/WAVE with 1 second of 16-bit mono PCM passes validation.
        let pcm_len = 88_200u32;
        let mut valid_wav = Vec::with_capacity(44 + pcm_len as usize);
        valid_wav.extend_from_slice(b"RIFF");
        valid_wav.extend_from_slice(&(36 + pcm_len).to_le_bytes());
        valid_wav.extend_from_slice(b"WAVE");
        valid_wav.extend_from_slice(b"fmt ");
        valid_wav.extend_from_slice(&16u32.to_le_bytes());
        valid_wav.extend_from_slice(&1u16.to_le_bytes());
        valid_wav.extend_from_slice(&1u16.to_le_bytes());
        valid_wav.extend_from_slice(&44_100u32.to_le_bytes());
        valid_wav.extend_from_slice(&88_200u32.to_le_bytes());
        valid_wav.extend_from_slice(&2u16.to_le_bytes());
        valid_wav.extend_from_slice(&16u16.to_le_bytes());
        valid_wav.extend_from_slice(b"data");
        valid_wav.extend_from_slice(&pcm_len.to_le_bytes());
        valid_wav.resize(44 + pcm_len as usize, 0);

        let valid_path = dir.path().join("valid.tmp.wav");
        fs::write(&valid_path, &valid_wav).expect("write valid wav");
        let bytes = validate_temp_output(
            4,
            valid_path,
            true,
            true,
            ProgressSummary {
                max_out_time_secs: 1.0,
                saw_valid_timestamp: true,
                saw_progress_end: true,
            },
        )
        .await
        .expect("valid wav with samples must pass validation");
        assert_eq!(bytes, valid_wav.len() as u64);
    }

    #[test]
    fn safe_ffmpeg_file_arg_prefixes_protocol_colon_and_leading_dash() {
        let dot_prefix = |p: &str| Path::new(".").join(p).into_os_string();

        // Relative protocol-like names and leading dashes MUST be prefixed with `.` + separator.
        assert_eq!(
            safe_ffmpeg_file_arg(Path::new("track:01.wav")),
            dot_prefix("track:01.wav")
        );
        assert_eq!(
            safe_ffmpeg_file_arg(Path::new("http:evil.wav")),
            dot_prefix("http:evil.wav")
        );
        assert_eq!(
            safe_ffmpeg_file_arg(Path::new("-weird.wav")),
            dot_prefix("-weird.wav")
        );
        assert_eq!(
            safe_ffmpeg_file_arg(Path::new("-out/track.flac")),
            dot_prefix("-out/track.flac")
        );
        assert_eq!(
            safe_ffmpeg_file_arg(Path::new("dir:sub/track.wav")),
            dot_prefix("dir:sub/track.wav")
        );

        // Normal relative, dot-prefixed, parent-prefixed, and absolute paths remain untouched.
        assert_eq!(
            safe_ffmpeg_file_arg(Path::new("in/voice.wav")),
            OsString::from("in/voice.wav")
        );
        assert_eq!(
            safe_ffmpeg_file_arg(Path::new("./-already-safe.wav")),
            OsString::from("./-already-safe.wav")
        );
        assert_eq!(
            safe_ffmpeg_file_arg(Path::new("../sibling:file.wav")),
            OsString::from("../sibling:file.wav")
        );
        assert_eq!(
            safe_ffmpeg_file_arg(Path::new("/tmp/track:01.wav")),
            OsString::from("/tmp/track:01.wav")
        );
        #[cfg(windows)]
        {
            assert_eq!(
                safe_ffmpeg_file_arg(Path::new(r"C:\Audio\track.wav")),
                OsString::from(r"C:\Audio\track.wav")
            );
            assert_eq!(
                safe_ffmpeg_file_arg(Path::new(r"\\server\share\track.wav")),
                OsString::from(r"\\server\share\track.wav")
            );
        }
    }

    #[tokio::test]
    async fn execute_job_rejects_time_range_until_s5() {
        use ffbach_core::{AudioProbe, ProbeSource};

        let dir = tempfile::tempdir().expect("create tempdir");
        let src = dir.path().join("input.wav");
        let out_dir = dir.path().join("nested_out");
        let dst = out_dir.join("output.flac");
        fs::write(&src, b"dummy").expect("write dummy source");

        // Point at a deliberately nonexistent binary to prove FFmpeg is never spawned.
        let engine = FfmpegAudioEngine::with_binary(dir.path().join("nonexistent_ffmpeg_binary"));
        let job = PlannedJob {
            job_id: 99,
            source: IoEndpoint::local_path(&src),
            destination: IoEndpoint::local_path(&dst),
            probe: AudioProbe {
                codec: "pcm_s16le".to_string(),
                is_lossy: false,
                container: "wav".to_string(),
                sample_rate: 48_000,
                channels: 2,
                channel_layout: Some("stereo".to_string()),
                sample_format: Some(SampleFormat::Int(16)),
                bitrate_bps: Some(1_536_000),
                duration_secs: Some(5.0),
                file_size_bytes: 5,
                has_video_track: false,
                cover_art: None,
                mp4_faststart: None,
                probe_source: ProbeSource::Native,
            },
            action: PlannedAction::Convert(ConversionPlan {
                encoder: "flac".to_string(),
                container: "flac".to_string(),
                sample_rate: 48_000,
                channels: 2,
                sample_format: Some(SampleFormat::Int(16)),
                bitrate_bps: None,
                compression: Some(8),
                filter_chain: Vec::new(),
                codec_args: Vec::new(),
                strip_cover: true,
                copy_cover_stream_index: None,
                two_pass_loudnorm: false,
            }),
            in_place: false,
            delete_source_after: false,
            estimated_weight: 5.0,
            warnings: Vec::new(),
            decision_notes: Vec::new(),
        };

        let (tx, mut rx) = mpsc::channel(8);
        let err = engine
            .execute_job(
                &job,
                Some(TimeRange {
                    start_sample: 48_000,
                    end_sample: Some(96_000),
                }),
                CancellationToken::new(),
                tx,
            )
            .await
            .expect_err("TimeRange slicing must be explicitly rejected as unsupported");

        assert_eq!(
            err,
            EngineError::UnsupportedFeature {
                job_id: 99,
                feature: "TimeRange slicing".to_string(),
            }
        );
        assert!(
            rx.try_recv().is_err(),
            "rejected TimeRange must not emit JobStarted or progress events"
        );
        assert!(
            !out_dir.exists(),
            "rejected TimeRange must not create output directories or .tmp files"
        );
    }
}
