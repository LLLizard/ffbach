//! Parallel single-pass FFmpeg deep signal auditing powering `ffbach info --deep`.
//!
//! Probes inputs via [`AudioProber`] (native headers + `ffprobe` fallback), executes single-pass
//! `ffmpeg -f null -` measurement passes across a bounded LPT `JoinSet` with dynamic Tail
//! Optimization thread budgeting and [`ProcessSupervisor`] lifecycle management, parses metrics
//! purely via `ffbach-core`, and generates deterministic non-binding recommendations via
//! [`Advisor`].

use std::collections::VecDeque;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Instant;

use ffbach_core::{
    Advisor, AdvisorThresholds, AudioProbe, AuditErrorEntry, AuditInput, AuditReport, IoEndpoint,
    SignalMetrics, build_deep_audit_filtergraph, parse_deep_audit_stderr,
};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use crate::AudioProber;
use crate::dispatcher::{
    ThreadBudget, compute_thread_budget, detect_logical_cores, probe_endpoints,
};
use crate::engine::{
    format_ffmpeg_command, format_ffmpeg_stderr, format_info_mode_error_stderr,
    safe_ffmpeg_file_arg,
};
use crate::info::format_probe_error_concise;
use crate::lifecycle::{ChildTreeGuard, ProcessSupervisor};

/// Maximum number of `silencedetect` lines retained per file so multi-hour audio never exhausts RAM.
const MAX_SILENCEDETECT_LINES: usize = 16_384;
/// Maximum number of non-filter diagnostic stderr lines retained for error/debug reporting.
const MAX_DIAGNOSTIC_LINES: usize = 256;
/// Maximum bytes accepted from a single stderr line to prevent pathological single-line OOM.
const MAX_SINGLE_LINE_BYTES: usize = 16 * 1024;

/// Options controlling [`audit_endpoints`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AuditOptions {
    /// Maximum concurrent FFmpeg audit workers (`None` uses all detected logical cores).
    pub max_concurrency: Option<usize>,
    /// Emit full FFmpeg command/stderr diagnostics when `true`.
    pub debug: bool,
    /// Include the EBU R128 `loudnorm` measurement branch (`true` when FFmpeg supports `loudnorm`).
    pub has_loudnorm: bool,
    /// Deterministic rule thresholds passed to [`Advisor`].
    pub thresholds: AdvisorThresholds,
}

impl Default for AuditOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl AuditOptions {
    /// Creates default deep-audit options.
    pub fn new() -> Self {
        Self {
            max_concurrency: None,
            debug: false,
            has_loudnorm: true,
            thresholds: AdvisorThresholds::default(),
        }
    }

    /// Overrides the maximum concurrent FFmpeg audit workers.
    pub const fn with_max_concurrency(mut self, max_concurrency: Option<usize>) -> Self {
        self.max_concurrency = max_concurrency;
        self
    }

    /// Enables or disables verbose FFmpeg debug diagnostics.
    pub const fn with_debug(mut self, debug: bool) -> Self {
        self.debug = debug;
        self
    }

    /// Sets whether the FFmpeg `loudnorm` filter is available.
    pub const fn with_loudnorm(mut self, has_loudnorm: bool) -> Self {
        self.has_loudnorm = has_loudnorm;
        self
    }

    /// Overrides [`AdvisorThresholds`].
    pub const fn with_thresholds(mut self, thresholds: AdvisorThresholds) -> Self {
        self.thresholds = thresholds;
        self
    }

    /// Resolves the effective worker concurrency bound.
    pub fn resolved_concurrency(self) -> usize {
        self.max_concurrency
            .unwrap_or_else(detect_logical_cores)
            .max(1)
    }
}

/// Progress notification emitted by [`audit_endpoints`] after each file completes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditProgress {
    pub completed: usize,
    pub total: usize,
    pub current: Option<IoEndpoint>,
}

/// Builds the exact single-pass `ffmpeg` argument list (`-v info ... -f null -`) for measuring
/// loudness, sample stats, silence spans, and stereo similarity on `source`.
pub fn build_deep_audit_args(
    source: &Path,
    channels: u16,
    has_loudnorm: bool,
    thread_budget: ThreadBudget,
) -> Vec<OsString> {
    let graph = build_deep_audit_filtergraph(channels, has_loudnorm);
    let mut args = vec![
        OsString::from("-hide_banner"),
        OsString::from("-nostdin"),
        OsString::from("-v"),
        OsString::from("info"),
        OsString::from("-nostats"),
    ];

    if let ThreadBudget::Capped {
        threads,
        filter_threads,
    } = thread_budget
    {
        args.push(OsString::from("-filter_threads"));
        args.push(OsString::from(filter_threads.max(1).to_string()));
        args.push(OsString::from("-threads"));
        args.push(OsString::from(threads.max(1).to_string()));
    }

    args.push(OsString::from("-i"));
    args.push(safe_ffmpeg_file_arg(source));
    args.push(OsString::from("-vn"));
    args.push(OsString::from("-filter_complex"));
    args.push(OsString::from(graph.filter_complex));
    for label in graph.map_labels {
        args.push(OsString::from("-map"));
        args.push(OsString::from(label));
    }
    args.push(OsString::from("-f"));
    args.push(OsString::from("null"));
    args.push(OsString::from("-"));
    args
}

/// Matches `silencedetect` log lines across FFmpeg `<= 8.0` (`[silencedetect @ 0x...]`)
/// and FFmpeg `>= 8.1` (`[Parsed_silencedetect_N @ 0x...]`).
fn is_silencedetect_log_line(stripped: &str) -> bool {
    stripped.starts_with("[Parsed_silencedetect_")
        || stripped.starts_with("[silencedetect ")
        || stripped.starts_with("[silencedetect@")
        || stripped.starts_with("[silencedetect]")
}

struct CapturedAuditStderr {
    /// Measurement lines (`astats`, `loudnorm` + JSON, bounded `silencedetect`).
    measurements: String,
    /// Diagnostic lines (for error reporting / `--debug`).
    diagnostics: String,
}

async fn read_deep_audit_stderr(
    stderr: Option<tokio::process::ChildStderr>,
) -> CapturedAuditStderr {
    let Some(pipe) = stderr else {
        return CapturedAuditStderr {
            measurements: String::new(),
            diagnostics: String::new(),
        };
    };

    let mut reader = BufReader::new(pipe);
    let mut raw_buf = Vec::with_capacity(512);
    let mut measurements = String::new();
    let mut diag_ring: VecDeque<String> = VecDeque::with_capacity(MAX_DIAGNOSTIC_LINES);
    let mut silence_lines = 0usize;
    let mut in_loudnorm_json = false;
    let mut saw_loudnorm_header = false;

    loop {
        raw_buf.clear();
        match reader.read_until(b'\n', &mut raw_buf).await {
            Ok(0) => break,
            Ok(_) => {
                let slice = if raw_buf.len() > MAX_SINGLE_LINE_BYTES {
                    &raw_buf[..MAX_SINGLE_LINE_BYTES]
                } else {
                    &raw_buf[..]
                };
                let line_owned = String::from_utf8_lossy(slice);
                let trimmed = line_owned.trim_end_matches(['\r', '\n']);
                let stripped = trimmed.trim();

                if stripped.starts_with("[Parsed_loudnorm_") {
                    saw_loudnorm_header = true;
                    measurements.push_str(trimmed);
                    measurements.push('\n');
                    if stripped.contains('{') && !stripped.contains('}') {
                        in_loudnorm_json = true;
                    }
                    continue;
                }

                if in_loudnorm_json {
                    measurements.push_str(trimmed);
                    measurements.push('\n');
                    if stripped.contains('}') {
                        in_loudnorm_json = false;
                        saw_loudnorm_header = false;
                    }
                    continue;
                }

                if saw_loudnorm_header && stripped.starts_with('{') {
                    measurements.push_str(trimmed);
                    measurements.push('\n');
                    if !stripped.contains('}') {
                        in_loudnorm_json = true;
                    } else {
                        saw_loudnorm_header = false;
                    }
                    continue;
                }

                if stripped.starts_with("[Parsed_astats_") {
                    measurements.push_str(trimmed);
                    measurements.push('\n');
                    continue;
                }

                if is_silencedetect_log_line(stripped) {
                    if silence_lines < MAX_SILENCEDETECT_LINES {
                        silence_lines += 1;
                        measurements.push_str(trimmed);
                        measurements.push('\n');
                    }
                    continue;
                }

                if !stripped.is_empty() {
                    if diag_ring.len() == MAX_DIAGNOSTIC_LINES {
                        diag_ring.pop_front();
                    }
                    diag_ring.push_back(trimmed.to_string());
                }
            }
            Err(_) => break,
        }
    }

    let diagnostics = diag_ring.into_iter().collect::<Vec<_>>().join("\n");
    CapturedAuditStderr {
        measurements,
        diagnostics,
    }
}

async fn run_single_deep_audit(
    ffmpeg_binary: &Path,
    endpoint: &IoEndpoint,
    probe: &AudioProbe,
    options: AuditOptions,
    thread_budget: ThreadBudget,
    supervisor: &Arc<ProcessSupervisor>,
    cancel: CancellationToken,
) -> Result<(SignalMetrics, Option<String>), String> {
    if cancel.is_cancelled() {
        return Err("deep audit cancelled".to_string());
    }

    let source = endpoint
        .as_local_path()
        .ok_or_else(|| format!("unsupported endpoint for deep audit: {endpoint:?}"))?;

    let args = build_deep_audit_args(source, probe.channels, options.has_loudnorm, thread_budget);
    let debug_cmd = options
        .debug
        .then(|| format_ffmpeg_command(ffmpeg_binary, &args));

    let mut cmd = Command::new(ffmpeg_binary);
    cmd.args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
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
    let mut child = cmd
        .spawn()
        .map_err(|err| format!("failed to spawn {:?}: {err}", ffmpeg_binary))?;

    let mut child_tree_guard = supervisor
        .supervise_child(&child)
        .unwrap_or_else(|_| ChildTreeGuard::fallback_for_child(&child));
    pid_guard = child.id().map(|pid| supervisor.track_child_pid(pid));
    let stderr_pipe = child.stderr.take();

    let wait_outcome = tokio::select! {
        biased;
        _ = cancel.cancelled() => None,
        res = async {
            tokio::join!(
                child.wait(),
                read_deep_audit_stderr(stderr_pipe),
            )
        } => Some(res),
    };

    let (status_res, captured) = match wait_outcome {
        None => {
            if let Some(tree) = child_tree_guard.take() {
                tree.terminate_and_close();
            }
            let _ = child.kill().await;
            drop(pid_guard);
            return Err("deep audit cancelled".to_string());
        }
        Some(pair) => {
            if let Some(tree) = child_tree_guard.take() {
                tree.disarm();
            }
            drop(pid_guard);
            pair
        }
    };

    let status = status_res.map_err(|err| format!("failed waiting for ffmpeg: {err}"))?;
    if cancel.is_cancelled() {
        return Err("deep audit cancelled".to_string());
    }

    if !status.success() {
        let combined = if captured.diagnostics.is_empty() {
            captured.measurements.as_str()
        } else {
            captured.diagnostics.as_str()
        };
        let formatted = if options.debug {
            format_ffmpeg_stderr(combined, true)
        } else {
            format_info_mode_error_stderr(combined)
        };
        let detail = if formatted.is_empty() {
            format!("ffmpeg exited with status {:?}", status.code())
        } else {
            formatted
        };
        return Err(detail);
    }

    let metrics =
        parse_deep_audit_stderr(&captured.measurements, probe.duration_secs, probe.channels)
            .map_err(|err| err.to_string())?;

    Ok((metrics, debug_cmd))
}

struct PendingAuditTask {
    orig_index: usize,
    endpoint: IoEndpoint,
    probe: AudioProbe,
    weight: f64,
}

/// Probes `endpoints`, runs parallel single-pass FFmpeg deep signal measurements across logical
/// cores (with LPT ordering and Tail Optimization thread budgeting), and produces a complete
/// [`AuditReport`] with deterministic non-binding [`Advisor`] recommendations.
pub async fn audit_endpoints(
    prober: Arc<dyn AudioProber>,
    ffmpeg_binary: PathBuf,
    endpoints: Vec<IoEndpoint>,
    options: AuditOptions,
    supervisor: Arc<ProcessSupervisor>,
    cancel: CancellationToken,
    progress_tx: Option<mpsc::Sender<AuditProgress>>,
) -> AuditReport {
    let started = Instant::now();
    let probe_concurrency = detect_logical_cores().clamp(2, 16);
    let probed = probe_endpoints(prober, endpoints, probe_concurrency, cancel.clone()).await;

    if cancel.is_cancelled() {
        let advisor = Advisor::with_thresholds(options.thresholds);
        return advisor.build_report(
            Vec::new(),
            Vec::new(),
            started.elapsed().as_secs_f64(),
            true,
        );
    }

    let mut pending: Vec<PendingAuditTask> = Vec::with_capacity(probed.len());
    let mut indexed_errors: Vec<(usize, AuditErrorEntry)> = Vec::new();

    for (orig_index, (endpoint, res)) in probed.into_iter().enumerate() {
        match res {
            Ok(probe) => {
                let weight = probe
                    .duration_secs
                    .filter(|d| d.is_finite() && *d > 0.0)
                    .unwrap_or_else(|| (probe.file_size_bytes as f64) / 100_000.0);
                pending.push(PendingAuditTask {
                    orig_index,
                    endpoint,
                    probe,
                    weight,
                });
            }
            Err(err) => indexed_errors.push((
                orig_index,
                AuditErrorEntry {
                    endpoint,
                    error: format_probe_error_concise(&err, options.debug),
                },
            )),
        }
    }

    // LPT ordering: longest/heaviest files start first to eliminate tail stalls.
    pending.sort_by(|a, b| {
        b.weight
            .total_cmp(&a.weight)
            .then_with(|| a.orig_index.cmp(&b.orig_index))
    });

    let total_audit_tasks = pending.len();
    let max_workers = options.resolved_concurrency();
    let logical_cores = detect_logical_cores();
    let mut queue: VecDeque<PendingAuditTask> = VecDeque::from(pending);
    let mut in_flight: JoinSet<(usize, IoEndpoint, AudioProbe, Result<SignalMetrics, String>)> =
        JoinSet::new();
    let mut indexed_inputs: Vec<(usize, AuditInput)> = Vec::with_capacity(total_audit_tasks);
    let mut completed = 0usize;

    let spawn_next = |queue: &mut VecDeque<PendingAuditTask>,
                      in_flight: &mut JoinSet<(
        usize,
        IoEndpoint,
        AudioProbe,
        Result<SignalMetrics, String>,
    )>| {
        if cancel.is_cancelled() {
            return false;
        }
        let Some(task) = queue.pop_front() else {
            return false;
        };
        let remaining = in_flight.len() + queue.len() + 1;
        let budget = compute_thread_budget(logical_cores, remaining);
        let ffmpeg = ffmpeg_binary.clone();
        let sup = Arc::clone(&supervisor);
        let tok = cancel.clone();

        in_flight.spawn(async move {
            let res = run_single_deep_audit(
                &ffmpeg,
                &task.endpoint,
                &task.probe,
                options,
                budget,
                &sup,
                tok,
            )
            .await
            .map(|(metrics, _cmd)| metrics);
            (task.orig_index, task.endpoint, task.probe, res)
        });
        true
    };

    while in_flight.len() < max_workers && spawn_next(&mut queue, &mut in_flight) {}

    while let Some(joined) = in_flight.join_next().await {
        match joined {
            Ok((orig_index, endpoint, probe, Ok(signal))) => {
                completed += 1;
                if let Some(tx) = &progress_tx {
                    let _ = tx
                        .send(AuditProgress {
                            completed,
                            total: total_audit_tasks,
                            current: Some(endpoint.clone()),
                        })
                        .await;
                }
                indexed_inputs.push((
                    orig_index,
                    AuditInput {
                        endpoint,
                        probe,
                        signal,
                    },
                ));
            }
            Ok((orig_index, endpoint, _probe, Err(error))) => {
                completed += 1;
                if let Some(tx) = &progress_tx {
                    let _ = tx
                        .send(AuditProgress {
                            completed,
                            total: total_audit_tasks,
                            current: Some(endpoint.clone()),
                        })
                        .await;
                }
                if !cancel.is_cancelled() {
                    indexed_errors.push((orig_index, AuditErrorEntry { endpoint, error }));
                }
            }
            Err(join_err) => {
                completed += 1;
                if !cancel.is_cancelled() {
                    indexed_errors.push((
                        usize::MAX,
                        AuditErrorEntry {
                            endpoint: IoEndpoint::local_path("<task>"),
                            error: format!("audit worker panicked: {join_err}"),
                        },
                    ));
                }
            }
        }

        if cancel.is_cancelled() {
            queue.clear();
        } else {
            while in_flight.len() < max_workers && spawn_next(&mut queue, &mut in_flight) {}
        }
    }

    // Restore original input order for deterministic reports.
    indexed_inputs.sort_by_key(|(idx, _)| *idx);
    indexed_errors.sort_by_key(|(idx, _)| *idx);

    let inputs: Vec<AuditInput> = indexed_inputs.into_iter().map(|(_, item)| item).collect();
    let errors: Vec<AuditErrorEntry> = indexed_errors.into_iter().map(|(_, err)| err).collect();

    let advisor = Advisor::with_thresholds(options.thresholds);
    advisor.build_report(
        inputs,
        errors,
        started.elapsed().as_secs_f64(),
        cancel.is_cancelled(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FailingMockProber;

    #[async_trait::async_trait]
    impl AudioProber for FailingMockProber {
        async fn probe(&self, endpoint: &IoEndpoint) -> Result<AudioProbe, crate::ProbeError> {
            let name = endpoint
                .as_local_path()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            Err(crate::ProbeError::Parse {
                endpoint: endpoint.clone(),
                message: format!("mock probe error for {name}"),
            })
        }
    }

    #[test]
    fn silencedetect_log_line_matcher_accepts_legacy_and_parsed_prefixes() {
        assert!(is_silencedetect_log_line(
            "[Parsed_silencedetect_2 @ 0x1] silence_start: 0"
        ));
        assert!(is_silencedetect_log_line(
            "[silencedetect @ 0x55a1c2001200] silence_start: 0"
        ));
        assert!(is_silencedetect_log_line(
            "[silencedetect @ 0x55a1c2001200] silence_end: 1.200023 | silence_duration: 1.200023"
        ));
        assert!(!is_silencedetect_log_line(
            "[Parsed_astats_3 @ 0x3] Peak level dB: -6.0"
        ));
        assert!(!is_silencedetect_log_line("unrelated stderr line"));
    }

    #[tokio::test]
    async fn audit_endpoints_mock_prober_preserves_error_order_and_handles_cancel() {
        let prober: Arc<dyn AudioProber> = Arc::new(FailingMockProber);
        let supervisor = Arc::new(ProcessSupervisor::new());
        let endpoints = vec![
            IoEndpoint::local_path("first.wav"),
            IoEndpoint::local_path("second.flac"),
            IoEndpoint::local_path("third.mp3"),
        ];

        // 1. All-probe-failure batch never spawns ffmpeg and preserves exact input error order.
        let report = audit_endpoints(
            Arc::clone(&prober),
            PathBuf::from("nonexistent_ffmpeg_binary_should_not_run"),
            endpoints.clone(),
            AuditOptions::new(),
            Arc::clone(&supervisor),
            CancellationToken::new(),
            None,
        )
        .await;
        assert!(!report.cancelled);
        assert_eq!(report.total_files, 3);
        assert_eq!(report.audited_files, 0);
        assert_eq!(report.error_count, 3);
        assert_eq!(report.errors[0].endpoint, endpoints[0]);
        assert_eq!(report.errors[1].endpoint, endpoints[1]);
        assert_eq!(report.errors[2].endpoint, endpoints[2]);
        assert!(report.errors[0].error.contains("first.wav"));
        assert!(report.errors[2].error.contains("third.mp3"));

        // 2. Pre-cancelled token returns immediately with cancelled == true and zero errors.
        let cancel = CancellationToken::new();
        cancel.cancel();
        let cancelled = audit_endpoints(
            prober,
            PathBuf::from("nonexistent_ffmpeg_binary_should_not_run"),
            endpoints,
            AuditOptions::new(),
            supervisor,
            cancel,
            None,
        )
        .await;
        assert!(cancelled.cancelled);
        assert_eq!(cancelled.total_files, 0);
        assert_eq!(cancelled.error_count, 0);
    }
}
