//! Terminal UI (`indicatif` ~10 FPS on TTY), non-TTY linear log mode, and `--quiet` mode.

use std::env;
use std::ffi::OsStr;
use std::io::{self, Write};
use std::time::{Duration, Instant};

use console::Term;
use ffbach_core::{BatchEvent, format_batch_event_jsonl};
use ffbach_engine::DebugLog;
use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};
use owo_colors::OwoColorize;
use tokio::sync::mpsc;
use tokio::time::{self, MissedTickBehavior};

use crate::telemetry::{
    ActiveWorkerState, BatchTelemetry, JobMeta, ProgressSnapshot, format_elapsed_human, format_eta,
};

/// Target TUI refresh rate (~10 FPS) matching the runtime UI contract.
const TTY_REFRESH_HZ: u8 = 10;
const TTY_TICK_INTERVAL: Duration = Duration::from_millis(100);

/// Maximum number of concurrent active worker rows rendered below the global bar.
const MAX_WORKER_BARS: usize = 16;

/// Fixed integer scale for the global `indicatif` progress bar (`100.00%` -> `10_000`).
const GLOBAL_BAR_SCALE: u64 = 10_000;

/// Active output rendering mode selected from `--quiet`, `--events jsonl`, and TTY detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    /// Interactive terminal: `indicatif` `MultiProgress` (~10 FPS) and scrolling per-file status
    /// on `stderr`.
    Tty,
    /// Non-TTY pipe/redirect/CI: deterministic linear per-file logs on `stderr` (zero ANSI by
    /// default unless forced via `CLICOLOR_FORCE`).
    Linear,
    /// `--quiet`: suppress bars, linear logs, warnings, and summary (errors only).
    Quiet,
    /// `--events jsonl`: stream single-line NDJSON records on `stdout` while auto-disabling TUI
    /// bars and redundant linear status logs on `stderr`.
    Jsonl,
}

/// Slot allocation for active worker lines truncated to current terminal height.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerSlotLayout {
    pub visible_workers: usize,
    pub overflow_count: usize,
}

/// Selects the active [`OutputMode`] from `--quiet`, `--events jsonl`, and `stderr.is_terminal()`.
///
/// `--events jsonl` takes precedence over both TTY and `--quiet` so progress bars are always
/// disabled and NDJSON output continues streaming on `stdout`.
pub const fn detect_output_mode(
    quiet: bool,
    events_jsonl: bool,
    stderr_is_tty: bool,
) -> OutputMode {
    if events_jsonl {
        OutputMode::Jsonl
    } else if quiet {
        OutputMode::Quiet
    } else if stderr_is_tty {
        OutputMode::Tty
    } else {
        OutputMode::Linear
    }
}

/// Evaluates ANSI color eligibility from stream TTY state and standard environment variables:
///
/// 1. Non-empty `NO_COLOR` disables color and takes precedence (`https://no-color.org`).
/// 2. Non-empty `CLICOLOR_FORCE` other than `"0"` forces color even on non-TTY streams.
/// 3. Otherwise falls back to `stream_is_tty`.
pub(crate) fn should_use_color_from_env(
    stream_is_tty: bool,
    no_color: Option<&OsStr>,
    clicolor_force: Option<&OsStr>,
) -> bool {
    if no_color.is_some_and(|v| !v.is_empty()) {
        return false;
    }
    if clicolor_force.is_some_and(|v| !v.is_empty() && v != "0") {
        return true;
    }
    stream_is_tty
}

/// Returns `true` when ANSI color styling is permitted on a stream, following `NO_COLOR`
/// (non-empty) and `CLICOLOR_FORCE` standards before falling back to `stream_is_tty`.
pub fn should_use_color(stream_is_tty: bool) -> bool {
    should_use_color_from_env(
        stream_is_tty,
        env::var_os("NO_COLOR").as_deref(),
        env::var_os("CLICOLOR_FORCE").as_deref(),
    )
}

/// Computes the maximum number of active worker rows that fit safely below the global bar for
/// `terminal_rows`.
pub fn max_visible_worker_bars(terminal_rows: u16) -> usize {
    if terminal_rows <= 3 {
        return 0;
    }
    usize::from(terminal_rows.saturating_sub(4)).clamp(1, MAX_WORKER_BARS)
}

/// Computes how many active workers to render directly vs fold into an overflow summary line.
pub fn compute_worker_slot_layout(active_count: usize, terminal_rows: u16) -> WorkerSlotLayout {
    let budget = max_visible_worker_bars(terminal_rows);
    if active_count == 0 {
        return WorkerSlotLayout {
            visible_workers: 0,
            overflow_count: 0,
        };
    }
    if budget == 0 {
        return WorkerSlotLayout {
            visible_workers: 0,
            overflow_count: active_count,
        };
    }
    if active_count <= budget {
        WorkerSlotLayout {
            visible_workers: active_count,
            overflow_count: 0,
        }
    } else if budget == 1 {
        WorkerSlotLayout {
            visible_workers: 0,
            overflow_count: active_count,
        }
    } else {
        let visible_workers = budget - 1;
        WorkerSlotLayout {
            visible_workers,
            overflow_count: active_count - visible_workers,
        }
    }
}

/// Strips redundant internal engine wrapper prefixes for concise user-facing error causes.
pub(crate) fn clean_engine_error(raw: &str) -> String {
    for prefix in ["backend execution failed for job ", "I/O error during job "] {
        if let Some(rest) = raw.strip_prefix(prefix)
            && let Some((_, detail)) = rest.split_once(": ")
        {
            return detail.to_string();
        }
    }
    if let Some(rest) = raw.strip_prefix("unsupported feature for job ")
        && let Some((_, detail)) = rest.split_once(": ")
    {
        return format!("unsupported feature: {detail}");
    }
    raw.to_string()
}

/// Checks whether a job-level warning repeats the already-printed batch header `libsoxr` warning.
pub(crate) fn is_redundant_libsoxr_warning(message: &str) -> bool {
    message.contains("libsoxr is unavailable in this FFmpeg build")
}

struct TtyUi {
    multi: MultiProgress,
    global_bar: ProgressBar,
    worker_slots: Vec<ProgressBar>,
    worker_style: ProgressStyle,
    use_color: bool,
}

impl TtyUi {
    fn new(use_color: bool) -> Self {
        let multi =
            MultiProgress::with_draw_target(ProgressDrawTarget::stderr_with_hz(TTY_REFRESH_HZ));
        let global_bar = multi.add(ProgressBar::new(GLOBAL_BAR_SCALE));

        let global_template = if use_color {
            "[{bar:28.cyan/blue}] {msg}"
        } else {
            "[{bar:28}] {msg}"
        };
        let global_style = ProgressStyle::with_template(global_template)
            .unwrap_or_else(|_| ProgressStyle::default_bar())
            .progress_chars("=> ");
        global_bar.set_style(global_style);
        global_bar.set_message("0.0% | --.-x realtime | ETA --:-- | 0/0");

        let worker_style = ProgressStyle::with_template("{msg}")
            .unwrap_or_else(|_| ProgressStyle::default_spinner());

        Self {
            multi,
            global_bar,
            worker_slots: Vec::new(),
            worker_style,
            use_color,
        }
    }

    fn println(&self, line: &str) {
        let _ = self.multi.println(line);
    }

    fn render(&mut self, snapshot: ProgressSnapshot, active: &[(&JobMeta, ActiveWorkerState)]) {
        let (rows, cols) = terminal_dimensions();
        let bar_pos = ((snapshot.percent * 100.0).round() as u64).min(GLOBAL_BAR_SCALE);
        self.global_bar.set_position(bar_pos);
        self.global_bar
            .set_message(format_global_status(&snapshot, self.use_color));

        let layout = compute_worker_slot_layout(active.len(), rows);
        let needed_slots = layout.visible_workers + usize::from(layout.overflow_count > 0);
        self.resize_worker_slots(needed_slots);

        for (slot_idx, (meta, state)) in active.iter().take(layout.visible_workers).enumerate() {
            let line = format_active_worker_line(meta, *state, cols, self.use_color);
            self.worker_slots[slot_idx].set_message(line);
        }

        if layout.overflow_count > 0 {
            let overflow_idx = layout.visible_workers;
            let raw = format!("  ... +{} more active worker(s)", layout.overflow_count);
            let msg = if self.use_color {
                raw.dimmed().to_string()
            } else {
                raw
            };
            self.worker_slots[overflow_idx].set_message(msg);
        }
    }

    fn resize_worker_slots(&mut self, needed: usize) {
        while self.worker_slots.len() > needed {
            if let Some(pb) = self.worker_slots.pop() {
                pb.finish_and_clear();
                self.multi.remove(&pb);
            }
        }
        while self.worker_slots.len() < needed {
            let pb = self.multi.add(ProgressBar::new_spinner());
            pb.set_style(self.worker_style.clone());
            self.worker_slots.push(pb);
        }
    }

    fn finish(mut self) {
        self.resize_worker_slots(0);
        self.global_bar.finish_and_clear();
        let _ = self.multi.clear();
    }
}

/// Consumes engine [`BatchEvent`] and [`DebugLog`] streams, driving either the ~10 FPS `indicatif`
/// TTY renderer, clean non-TTY linear logs, `--quiet` silence, or live `--events jsonl` NDJSON
/// streaming on `stdout`.
pub struct BatchReporter {
    mode: OutputMode,
    use_color_stderr: bool,
    telemetry: BatchTelemetry,
    debug_enabled: bool,
    suppress_libsoxr_job_warnings: bool,
    tty: Option<TtyUi>,
    jsonl_writer: Option<Box<dyn Write + Send>>,
    jsonl_closed: bool,
}

impl BatchReporter {
    /// Creates a new reporter configured for `mode`.
    pub fn new(
        mode: OutputMode,
        use_color_stderr: bool,
        telemetry: BatchTelemetry,
        debug_enabled: bool,
        suppress_libsoxr_job_warnings: bool,
    ) -> Self {
        let tty = match mode {
            OutputMode::Tty => Some(TtyUi::new(use_color_stderr)),
            OutputMode::Linear | OutputMode::Quiet | OutputMode::Jsonl => None,
        };
        let jsonl_writer: Option<Box<dyn Write + Send>> = match mode {
            OutputMode::Jsonl => Some(Box::new(io::stdout())),
            OutputMode::Tty | OutputMode::Linear | OutputMode::Quiet => None,
        };
        Self {
            mode,
            use_color_stderr,
            telemetry,
            debug_enabled,
            suppress_libsoxr_job_warnings,
            tty,
            jsonl_writer,
            jsonl_closed: false,
        }
    }

    /// Replaces the NDJSON output sink (intended for deterministic unit testing).
    #[cfg(test)]
    pub(crate) fn with_jsonl_writer(mut self, writer: Box<dyn Write + Send>) -> Self {
        self.jsonl_writer = Some(writer);
        self.jsonl_closed = false;
        self
    }

    /// Drains all runtime events until completion and returns the total real audio duration
    /// (seconds) processed across completed jobs for average `Nx` speed reporting.
    pub async fn run(
        mut self,
        mut event_rx: mpsc::Receiver<BatchEvent>,
        mut debug_rx: mpsc::UnboundedReceiver<DebugLog>,
    ) -> f64 {
        let started = Instant::now();
        let mut events_open = true;
        let mut debug_open = self.debug_enabled;
        let mut dirty = false;

        let tty_active = self.tty.is_some();
        let mut ticker = time::interval(TTY_TICK_INTERVAL);
        ticker.set_missed_tick_behavior(MissedTickBehavior::Skip);

        if tty_active {
            let snap = self.telemetry.sample_ema(Duration::ZERO);
            let active = self.telemetry.active_workers();
            if let Some(tty) = self.tty.as_mut() {
                tty.render(snap, &active);
            }
        }

        while events_open || debug_open {
            tokio::select! {
                maybe_event = event_rx.recv(), if events_open => {
                    match maybe_event {
                        Some(event) => {
                            let elapsed = started.elapsed();
                            self.handle_event(&event, elapsed);
                            dirty = true;
                        }
                        None => events_open = false,
                    }
                }
                maybe_debug = debug_rx.recv(), if debug_open => {
                    match maybe_debug {
                        Some(entry) => {
                            let line = format!("[debug][job {}] {}", entry.job_id, entry.message);
                            self.emit_stderr_line(&line);
                        }
                        None => debug_open = false,
                    }
                }
                _ = ticker.tick(), if tty_active && events_open => {
                    if dirty || !self.telemetry.active_workers().is_empty() {
                        let snap = self.telemetry.sample_ema(started.elapsed());
                        let active = self.telemetry.active_workers();
                        if let Some(tty) = self.tty.as_mut() {
                            tty.render(snap, &active);
                        }
                        dirty = false;
                    }
                }
            }
        }

        if let Some(tty) = self.tty.take() {
            tty.finish();
        }

        self.telemetry.completed_audio_secs()
    }

    fn handle_event(&mut self, event: &BatchEvent, elapsed: Duration) {
        self.telemetry.on_event(event, elapsed);
        if self.mode == OutputMode::Jsonl {
            self.emit_jsonl_event(event);
            return;
        }
        let indent = self.mode == OutputMode::Tty;
        let use_color = self.use_color_stderr;

        match event {
            BatchEvent::Warning {
                job_id: Some(id),
                message,
            } => {
                if self.mode == OutputMode::Quiet
                    || (self.suppress_libsoxr_job_warnings && is_redundant_libsoxr_warning(message))
                {
                    return;
                }
                let line = format_warning_line(Some(*id), message, use_color);
                self.emit_stderr_line(&line);
            }
            BatchEvent::Warning {
                job_id: None,
                message,
            } => {
                if self.mode == OutputMode::Quiet {
                    return;
                }
                let line = format_warning_line(None, message, use_color);
                self.emit_stderr_line(&line);
            }
            BatchEvent::JobCompleted {
                job_id,
                elapsed_secs,
                ..
            } => {
                if self.mode == OutputMode::Quiet {
                    return;
                }
                let line = format_completed_line(
                    self.telemetry.job_meta(*job_id),
                    *job_id,
                    *elapsed_secs,
                    use_color,
                    indent,
                );
                self.emit_log_line(&line);
            }
            BatchEvent::JobSkipped { job_id, reason } => {
                if self.mode == OutputMode::Quiet {
                    return;
                }
                let line = format_skipped_line(
                    self.telemetry.job_meta(*job_id),
                    *job_id,
                    reason,
                    use_color,
                    indent,
                );
                self.emit_log_line(&line);
            }
            BatchEvent::JobFailed { job_id, error } => {
                if self.mode == OutputMode::Quiet {
                    return;
                }
                let line = format_failed_line(
                    self.telemetry.job_meta(*job_id),
                    *job_id,
                    error,
                    use_color,
                    indent,
                );
                self.emit_stderr_line(&line);
            }
            BatchEvent::BatchStarted { .. }
            | BatchEvent::JobStarted { .. }
            | BatchEvent::JobProgress { .. }
            | BatchEvent::BatchFinished { .. } => {}
            _ => {}
        }
    }

    fn emit_jsonl_event(&mut self, event: &BatchEvent) {
        if self.jsonl_closed {
            return;
        }
        let Ok(mut line) = format_batch_event_jsonl(event) else {
            return;
        };
        line.push('\n');
        let Some(writer) = self.jsonl_writer.as_mut() else {
            return;
        };
        if let Err(err) = writer
            .write_all(line.as_bytes())
            .and_then(|()| writer.flush())
        {
            self.jsonl_closed = true;
            if err.kind() != io::ErrorKind::BrokenPipe {
                eprintln!("warning: failed to write NDJSON event to stdout: {err}");
            }
        }
    }

    /// Emits per-file live completion/skip status lines to `stderr` in both `Tty` (scrolling above
    /// progress bars) and `Linear` modes, keeping `stdout` clean for final batch summaries and
    /// `--events jsonl`.
    fn emit_log_line(&self, line: &str) {
        match self.mode {
            OutputMode::Tty => {
                if let Some(tty) = &self.tty {
                    tty.println(line);
                }
            }
            OutputMode::Linear => {
                eprintln!("{line}");
            }
            OutputMode::Quiet | OutputMode::Jsonl => {}
        }
    }

    fn emit_stderr_line(&self, line: &str) {
        match self.mode {
            OutputMode::Tty => {
                if let Some(tty) = &self.tty {
                    tty.println(line);
                }
            }
            OutputMode::Linear | OutputMode::Quiet | OutputMode::Jsonl => {
                eprintln!("{line}");
            }
        }
    }
}

fn terminal_dimensions() -> (u16, u16) {
    let (rows, cols) = Term::stderr().size();
    (
        if rows == 0 { 24 } else { rows },
        if cols == 0 { 80 } else { cols },
    )
}

fn format_global_status(snapshot: &ProgressSnapshot, use_color: bool) -> String {
    let pct = format!("{:5.1}%", snapshot.percent);
    let speed = match snapshot.speed_realtime {
        Some(x) => format!("{x:.1}x realtime"),
        None => "--.-x realtime".to_string(),
    };
    let eta = format!("ETA {}", format_eta(snapshot.eta));
    let counts = format!("{}/{}", snapshot.completed_jobs, snapshot.total_jobs);

    if use_color {
        format!(
            "{} | {} | {} | {}",
            pct.bold(),
            speed.cyan(),
            eta.yellow(),
            counts.dimmed()
        )
    } else {
        format!("{pct} | {speed} | {eta} | {counts}")
    }
}

/// Formats a compact single-line active worker status such as `[FLAC 48k] long_track.wav 42%`,
/// truncated safely to fit within `terminal_cols` without wrapping.
pub fn format_active_worker_line(
    meta: &JobMeta,
    state: ActiveWorkerState,
    terminal_cols: u16,
    use_color: bool,
) -> String {
    let badge = if meta.two_pass_loudnorm {
        let trimmed = meta.worker_badge.trim_end_matches(']');
        format!("{trimmed} P{}/2]", state.pass.clamp(1, 2))
    } else {
        meta.worker_badge.clone()
    };

    let suffix = if meta.is_stream_copy {
        String::new()
    } else {
        format!(" {:>3.0}%", state.percent.clamp(0.0, 99.0))
    };

    // Keep 2 chars prefix + 1 space after badge + 1 safety column to prevent line wrapping.
    let cols = usize::from(terminal_cols.max(24));
    let reserved = 2 + badge.chars().count() + 1 + suffix.chars().count() + 1;
    let name_budget = cols.saturating_sub(reserved).max(8);
    let truncated_name = truncate_char_safe(&meta.file_name, name_budget);

    if use_color {
        format!("  {} {truncated_name}{}", badge.cyan(), suffix.dimmed())
    } else {
        format!("  {badge} {truncated_name}{suffix}")
    }
}

fn truncate_char_safe(text: &str, max_chars: usize) -> String {
    let char_count = text.chars().count();
    if char_count <= max_chars {
        return text.to_string();
    }
    if max_chars <= 3 {
        return text.chars().take(max_chars).collect();
    }
    let keep = max_chars - 3;
    let mut out: String = text.chars().take(keep).collect();
    out.push_str("...");
    out
}

fn format_completed_line(
    meta: Option<&JobMeta>,
    job_id: u64,
    elapsed_secs: f64,
    use_color: bool,
    indent: bool,
) -> String {
    let elapsed = format_elapsed_human(elapsed_secs);
    let (tag, is_copy, detail) = match meta {
        Some(m) => {
            let tag = if m.is_stream_copy { "[COPY]" } else { "[OK]  " };
            (
                tag,
                m.is_stream_copy,
                format!("{} -> {} ({elapsed})", m.source_label, m.destination_label),
            )
        }
        None => ("[OK]  ", false, format!("job {job_id} ({elapsed})")),
    };

    let prefix = if indent { "  " } else { "" };
    if use_color {
        let styled_tag = if is_copy {
            tag.cyan().bold().to_string()
        } else {
            tag.green().bold().to_string()
        };
        format!("{prefix}{styled_tag} {detail}")
    } else {
        format!("{prefix}{tag} {detail}")
    }
}

fn format_skipped_line(
    meta: Option<&JobMeta>,
    job_id: u64,
    reason: &str,
    use_color: bool,
    indent: bool,
) -> String {
    let label = meta.map(|m| m.source_label.as_str()).unwrap_or("unknown");
    let detail = if meta.is_some() {
        format!("{label} ({reason})")
    } else {
        format!("job {job_id} ({reason})")
    };
    let prefix = if indent { "  " } else { "" };
    if use_color {
        format!("{prefix}{} {detail}", "[SKIP]".yellow().bold())
    } else {
        format!("{prefix}[SKIP] {detail}")
    }
}

fn format_failed_line(
    meta: Option<&JobMeta>,
    job_id: u64,
    error: &str,
    use_color: bool,
    indent: bool,
) -> String {
    let cause = clean_engine_error(error);
    let detail = match meta {
        Some(m) => format!("{}: {cause}", m.source_label),
        None => format!("job {job_id}: {cause}"),
    };
    let prefix = if indent { "  " } else { "" };
    if use_color {
        format!("{prefix}{} {detail}", "[FAIL]".red().bold())
    } else {
        format!("{prefix}[FAIL] {detail}")
    }
}

fn format_warning_line(job_id: Option<u64>, message: &str, use_color: bool) -> String {
    let prefix = match job_id {
        Some(id) => format!("warning [job {id}]:"),
        None => "warning:".to_string(),
    };
    if use_color {
        format!("{} {message}", prefix.yellow().bold())
    } else {
        format!("{prefix} {message}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_mode_and_terminal_height_truncation() {
        assert_eq!(detect_output_mode(false, false, true), OutputMode::Tty);
        assert_eq!(detect_output_mode(false, false, false), OutputMode::Linear);
        assert_eq!(detect_output_mode(true, false, true), OutputMode::Quiet);
        assert_eq!(detect_output_mode(true, false, false), OutputMode::Quiet);

        // Very short terminal (<= 3 rows): fold all active workers into overflow.
        assert_eq!(max_visible_worker_bars(3), 0);
        assert_eq!(
            compute_worker_slot_layout(4, 3),
            WorkerSlotLayout {
                visible_workers: 0,
                overflow_count: 4,
            }
        );

        // 8-row terminal => budget = 4 rows; 4 workers fit directly, 6 workers show 3 + overflow 3.
        assert_eq!(max_visible_worker_bars(8), 4);
        assert_eq!(
            compute_worker_slot_layout(4, 8),
            WorkerSlotLayout {
                visible_workers: 4,
                overflow_count: 0,
            }
        );
        assert_eq!(
            compute_worker_slot_layout(6, 8),
            WorkerSlotLayout {
                visible_workers: 3,
                overflow_count: 3,
            }
        );

        // Tall terminal caps at MAX_WORKER_BARS (16).
        assert_eq!(max_visible_worker_bars(60), 16);
        assert_eq!(
            compute_worker_slot_layout(20, 60),
            WorkerSlotLayout {
                visible_workers: 15,
                overflow_count: 5,
            }
        );
    }

    #[test]
    fn active_worker_line_formats_and_truncates_utf8_safely() {
        let meta = JobMeta {
            source_label: "in/long_track_èéàù_name.wav".to_string(),
            file_name: "long_track_èéàù_very_very_long_filename.wav".to_string(),
            destination_label: "out/long_track.flac".to_string(),
            worker_badge: "[FLAC 48k]".to_string(),
            base_duration_secs: 60.0,
            has_real_duration: true,
            two_pass_loudnorm: false,
            weighted_duration_secs: 60.0,
            is_stream_copy: false,
        };
        let state = ActiveWorkerState {
            job_id: 1,
            pass: 1,
            percent: 42.3,
        };

        let wide = format_active_worker_line(&meta, state, 120, false);
        assert!(wide.contains("[FLAC 48k]"));
        assert!(wide.contains("42%"));
        assert!(!wide.contains("\x1b["));

        let narrow = format_active_worker_line(&meta, state, 36, false);
        assert!(
            narrow.chars().count() <= 36,
            "line exceeded width: {narrow}"
        );
        assert!(narrow.contains("..."));

        let mut two_pass_meta = meta;
        two_pass_meta.two_pass_loudnorm = true;
        let p2_line = format_active_worker_line(
            &two_pass_meta,
            ActiveWorkerState {
                job_id: 1,
                pass: 2,
                percent: 78.0,
            },
            120,
            false,
        );
        assert!(p2_line.contains("[FLAC 48k P2/2]"));
        assert!(p2_line.contains("78%"));
    }

    #[test]
    fn output_mode_jsonl_auto_disables_tty_and_survives_quiet() {
        assert_eq!(detect_output_mode(false, true, true), OutputMode::Jsonl);
        assert_eq!(detect_output_mode(false, true, false), OutputMode::Jsonl);
        assert_eq!(detect_output_mode(true, true, true), OutputMode::Jsonl);
        assert_eq!(detect_output_mode(true, true, false), OutputMode::Jsonl);
    }

    #[tokio::test]
    async fn batch_reporter_jsonl_streams_flushed_events_and_handles_broken_pipe() {
        use std::sync::{Arc, Mutex};

        use ffbach_core::{
            BatchPlan, BatchSummary, EVENT_STREAM_SCHEMA_VERSION, EventPayload, IoEndpoint,
            parse_event_jsonl_line,
        };

        #[derive(Clone, Default)]
        struct SharedBuf {
            inner: Arc<Mutex<(Vec<u8>, usize)>>,
        }

        impl Write for SharedBuf {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                let mut guard = self.inner.lock().unwrap();
                guard.0.extend_from_slice(buf);
                Ok(buf.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                let mut guard = self.inner.lock().unwrap();
                guard.1 += 1;
                Ok(())
            }
        }

        let buf = SharedBuf::default();
        let empty_plan = BatchPlan {
            jobs: Vec::new(),
            warnings: Vec::new(),
        };
        let telemetry = BatchTelemetry::from_plan(&empty_plan, &[], None);
        let reporter = BatchReporter::new(OutputMode::Jsonl, true, telemetry, false, false)
            .with_jsonl_writer(Box::new(buf.clone()));
        assert!(reporter.tty.is_none(), "Jsonl mode must disable TTY UI");

        let (tx, rx) = mpsc::channel::<BatchEvent>(16);
        let (_dtx, drx) = mpsc::unbounded_channel::<DebugLog>();
        let handle = tokio::spawn(reporter.run(rx, drx));

        let expected = vec![
            BatchEvent::BatchStarted {
                total_jobs: 2,
                total_weight: 10.0,
            },
            BatchEvent::JobStarted {
                job_id: 1,
                source: IoEndpoint::local_path("in/a.wav"),
                destination: IoEndpoint::local_path("out/a.flac"),
            },
            BatchEvent::JobProgress {
                job_id: 1,
                pass: 1,
                out_time_secs: 2.5,
                speed: Some(32.0),
            },
            BatchEvent::JobCompleted {
                job_id: 1,
                elapsed_secs: 0.2,
                output_bytes: Some(4096),
            },
            BatchEvent::JobSkipped {
                job_id: 2,
                reason: "destination already exists".to_string(),
            },
            BatchEvent::BatchFinished {
                summary: BatchSummary {
                    total: 2,
                    converted: 1,
                    stream_copied: 0,
                    skipped: 1,
                    failed: 0,
                    elapsed_secs: 0.25,
                    input_bytes: 8192,
                    output_bytes: 4096,
                },
            },
        ];

        for ev in &expected {
            tx.send(ev.clone()).await.unwrap();
        }
        drop(tx);
        drop(_dtx);
        handle.await.unwrap();

        let (raw_bytes, flush_count) = {
            let guard = buf.inner.lock().unwrap();
            (guard.0.clone(), guard.1)
        };
        assert_eq!(
            flush_count,
            expected.len(),
            "each NDJSON event must flush immediately"
        );

        let text = String::from_utf8(raw_bytes).expect("NDJSON output must be UTF-8");
        assert!(!text.contains("\x1b["), "NDJSON must contain zero ANSI");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), expected.len());

        for (line, orig) in lines.iter().zip(&expected) {
            let parsed = parse_event_jsonl_line(line).expect("each line must parse as EventRecord");
            assert_eq!(parsed.schema_version, EVENT_STREAM_SCHEMA_VERSION);
            assert_eq!(&parsed.to_batch_event(), orig);
        }

        let last = parse_event_jsonl_line(lines.last().unwrap()).unwrap();
        assert!(matches!(last.payload, EventPayload::BatchFinished { .. }));

        // BrokenPipe on stdout must stop cleanly without panicking.
        struct BrokenPipeWriter;
        impl Write for BrokenPipeWriter {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed pipe"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let telemetry_bp = BatchTelemetry::from_plan(&empty_plan, &[], None);
        let reporter_bp = BatchReporter::new(OutputMode::Jsonl, false, telemetry_bp, false, false)
            .with_jsonl_writer(Box::new(BrokenPipeWriter));
        let (tx2, rx2) = mpsc::channel::<BatchEvent>(4);
        let (_dtx2, drx2) = mpsc::unbounded_channel::<DebugLog>();
        let handle2 = tokio::spawn(reporter_bp.run(rx2, drx2));
        tx2.send(BatchEvent::BatchStarted {
            total_jobs: 1,
            total_weight: 1.0,
        })
        .await
        .unwrap();
        tx2.send(BatchEvent::BatchFinished {
            summary: BatchSummary::default(),
        })
        .await
        .unwrap();
        drop(tx2);
        drop(_dtx2);
        handle2.await.expect("BrokenPipe must not panic reporter");
    }
}
