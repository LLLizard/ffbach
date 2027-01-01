//! Pure batch progress telemetry, duration-weighted EMA ETA, and summary formatting.
//!
//! All time-dependent logic accepts explicit [`Duration`] timestamps so unit tests are
//! deterministic without wall-clock sleeps.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Duration;

use ffbach_core::{BatchEvent, BatchPlan, BatchSummary, ConversionPlan, IoEndpoint, PlannedAction};
use ffbach_engine::PreBatchFailure;
use owo_colors::OwoColorize;

/// Continuous-time EMA time constant (seconds) used to smooth aggregate throughput across
/// initial LPT asymmetry.
const EMA_TAU_SECS: f64 = 3.0;

/// Minimum elapsed delta before updating the EMA when new progress arrives.
const MIN_EMA_SAMPLE_DT_SECS: f64 = 0.05;

/// Silence window after which the EMA gently decays if no progress has arrived (longer than
/// FFmpeg's ~0.5s `-progress` emission cadence to prevent sawtooth oscillation).
const EMA_STALL_DECAY_SECS: f64 = 1.5;

/// Cap rendered ETA to 99 days to avoid nonsensical overflow/formatting on near-zero rates.
const MAX_ETA_SECS: f64 = 99.0 * 86_400.0;

/// Static metadata derived from a planned job before execution begins.
#[derive(Debug, Clone)]
pub struct JobMeta {
    pub source_label: String,
    pub file_name: String,
    pub destination_label: String,
    pub worker_badge: String,
    pub base_duration_secs: f64,
    pub has_real_duration: bool,
    pub two_pass_loudnorm: bool,
    pub weighted_duration_secs: f64,
    pub is_stream_copy: bool,
}

/// Live execution state for a single active worker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActiveWorkerState {
    pub job_id: u64,
    pub pass: u8,
    pub percent: f64,
}

/// Aggregated progress snapshot rendered onto the global status bar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProgressSnapshot {
    pub processed_weighted_secs: f64,
    pub total_weighted_secs: f64,
    pub percent: f64,
    pub speed_realtime: Option<f64>,
    pub eta: Option<Duration>,
    pub completed_jobs: usize,
    pub total_jobs: usize,
}

/// Pure, clock-injectable telemetry accumulator for a running batch.
#[derive(Debug, Clone)]
pub struct BatchTelemetry {
    jobs: HashMap<u64, JobMeta>,
    processed_by_job: HashMap<u64, f64>,
    finished_jobs: HashMap<u64, bool>,
    active_order: Vec<u64>,
    active_state: HashMap<u64, ActiveWorkerState>,
    total_jobs: usize,
    completed_jobs: usize,
    total_weighted_secs: f64,
    processed_weighted_secs: f64,
    completed_real_audio_secs: f64,
    last_sample_elapsed_secs: f64,
    last_sample_processed_weighted: f64,
    ema_weighted_speed: Option<f64>,
}

impl BatchTelemetry {
    /// Builds initial telemetry metadata from the pre-flight [`BatchPlan`] and any pre-dispatch
    /// probing failures (matching [`ffbach_engine::BatchDispatcher`]'s synthetic failure job IDs).
    pub fn from_plan(
        plan: &BatchPlan,
        preflight_failures: &[PreBatchFailure],
        cwd: Option<&Path>,
    ) -> Self {
        let max_plan_job_id = plan.jobs.iter().map(|job| job.job_id).max().unwrap_or(0);
        let total_jobs = plan.jobs.len() + preflight_failures.len();

        let mut jobs = HashMap::with_capacity(total_jobs);
        let mut total_weighted_secs = 0.0;

        for job in &plan.jobs {
            let source_label = display_endpoint(&job.source, cwd);
            let destination_label = display_endpoint(&job.destination, cwd);
            let file_name = endpoint_file_name(&job.source, &source_label);
            let worker_badge = format_worker_badge(&job.action);

            let two_pass_loudnorm = matches!(
                &job.action,
                PlannedAction::Convert(conv) if conv.two_pass_loudnorm
            );
            let is_skip = matches!(
                job.action,
                PlannedAction::SkipExisting | PlannedAction::SkipUpToDate
            );
            let is_stream_copy = matches!(
                job.action,
                PlannedAction::StreamCopyFile | PlannedAction::StreamCopyRemux(_)
            );

            let (base_duration_secs, has_real_duration) = match job.probe.duration_secs {
                Some(dur) if dur.is_finite() && dur > 0.0 => (dur, true),
                _ => {
                    let fallback = if job.estimated_weight.is_finite() && job.estimated_weight > 0.0
                    {
                        if two_pass_loudnorm {
                            job.estimated_weight / 2.0
                        } else {
                            job.estimated_weight
                        }
                    } else {
                        ((job.probe.file_size_bytes as f64) / 1_000_000.0).max(1.0)
                    };
                    (fallback, false)
                }
            };

            let weighted_duration_secs = if is_skip {
                0.0
            } else if two_pass_loudnorm {
                base_duration_secs * 2.0
            } else {
                base_duration_secs
            };

            total_weighted_secs += weighted_duration_secs;

            jobs.insert(
                job.job_id,
                JobMeta {
                    source_label,
                    file_name,
                    destination_label,
                    worker_badge,
                    base_duration_secs,
                    has_real_duration,
                    two_pass_loudnorm,
                    weighted_duration_secs,
                    is_stream_copy,
                },
            );
        }

        for (offset, preflight) in preflight_failures.iter().enumerate() {
            let job_id = max_plan_job_id.saturating_add((offset as u64) + 1);
            let source_label = display_endpoint(&preflight.source, cwd);
            let file_name = endpoint_file_name(&preflight.source, &source_label);
            jobs.insert(
                job_id,
                JobMeta {
                    source_label,
                    file_name,
                    destination_label: String::new(),
                    worker_badge: "[ERR]".to_string(),
                    base_duration_secs: 0.0,
                    has_real_duration: false,
                    two_pass_loudnorm: false,
                    weighted_duration_secs: 0.0,
                    is_stream_copy: false,
                },
            );
        }

        Self {
            jobs,
            processed_by_job: HashMap::with_capacity(plan.jobs.len()),
            finished_jobs: HashMap::with_capacity(total_jobs),
            active_order: Vec::new(),
            active_state: HashMap::new(),
            total_jobs,
            completed_jobs: 0,
            total_weighted_secs,
            processed_weighted_secs: 0.0,
            completed_real_audio_secs: 0.0,
            last_sample_elapsed_secs: 0.0,
            last_sample_processed_weighted: 0.0,
            ema_weighted_speed: None,
        }
    }

    /// Looks up static metadata for `job_id`.
    pub fn job_meta(&self, job_id: u64) -> Option<&JobMeta> {
        self.jobs.get(&job_id)
    }

    /// Returns active workers in deterministic start order paired with their static metadata.
    pub fn active_workers(&self) -> Vec<(&JobMeta, ActiveWorkerState)> {
        self.active_order
            .iter()
            .filter_map(|job_id| {
                let meta = self.jobs.get(job_id)?;
                let state = self.active_state.get(job_id).copied()?;
                Some((meta, state))
            })
            .collect()
    }

    /// Total real audio duration (seconds) across completed non-skipped jobs with known duration.
    pub fn completed_audio_secs(&self) -> f64 {
        self.completed_real_audio_secs
    }

    /// Applies a single [`BatchEvent`] emitted by the dispatcher or engine.
    pub fn on_event(&mut self, event: &BatchEvent, elapsed: Duration) {
        match event {
            BatchEvent::BatchStarted { total_jobs, .. } => {
                if *total_jobs > self.total_jobs {
                    self.total_jobs = *total_jobs;
                }
            }
            BatchEvent::JobStarted { job_id, .. } => {
                self.ensure_active(*job_id);
            }
            BatchEvent::JobProgress {
                job_id,
                pass,
                out_time_secs,
                ..
            } => {
                self.ensure_active(*job_id);
                if let Some(meta) = self.jobs.get(job_id).cloned() {
                    let pass_num = (*pass).max(1);
                    let raw_time = if out_time_secs.is_finite() && *out_time_secs > 0.0 {
                        out_time_secs.min(meta.base_duration_secs)
                    } else {
                        0.0
                    };
                    let weighted = if meta.two_pass_loudnorm && pass_num >= 2 {
                        meta.base_duration_secs + raw_time
                    } else {
                        raw_time
                    };

                    let updated =
                        self.advance_job_weighted(*job_id, weighted, meta.weighted_duration_secs);
                    let percent = if meta.weighted_duration_secs > 0.0 {
                        (updated / meta.weighted_duration_secs * 100.0).clamp(0.0, 99.9)
                    } else {
                        0.0
                    };
                    self.active_state.insert(
                        *job_id,
                        ActiveWorkerState {
                            job_id: *job_id,
                            pass: pass_num,
                            percent,
                        },
                    );
                }
            }
            BatchEvent::JobCompleted { job_id, .. } => {
                self.remove_active(*job_id);
                if self.mark_finished(*job_id)
                    && let Some(meta) = self.jobs.get(job_id).cloned()
                {
                    self.advance_job_weighted(
                        *job_id,
                        meta.weighted_duration_secs,
                        meta.weighted_duration_secs,
                    );
                    if meta.has_real_duration {
                        self.completed_real_audio_secs += meta.base_duration_secs;
                    }
                }
                self.update_ema(elapsed);
            }
            BatchEvent::JobSkipped { job_id, .. } => {
                self.remove_active(*job_id);
                self.mark_finished(*job_id);
            }
            BatchEvent::JobFailed { job_id, .. } => {
                self.remove_active(*job_id);
                if self.mark_finished(*job_id)
                    && let Some(meta) = self.jobs.get(job_id)
                {
                    let already_processed =
                        self.processed_by_job.get(job_id).copied().unwrap_or(0.0);
                    let remaining_for_failed =
                        (meta.weighted_duration_secs - already_processed).max(0.0);
                    self.total_weighted_secs = (self.total_weighted_secs - remaining_for_failed)
                        .max(self.processed_weighted_secs);
                }
            }
            BatchEvent::BatchFinished { .. } | BatchEvent::Warning { .. } => {}
            _ => {}
        }
    }

    /// Updates the continuous-time EMA throughput estimate at `elapsed` and returns the current
    /// [`ProgressSnapshot`].
    pub fn sample_ema(&mut self, elapsed: Duration) -> ProgressSnapshot {
        self.update_ema(elapsed);

        let percent = if self.total_weighted_secs > 0.0 {
            (self.processed_weighted_secs / self.total_weighted_secs * 100.0).clamp(0.0, 100.0)
        } else if self.total_jobs > 0 {
            (self.completed_jobs as f64 / self.total_jobs as f64 * 100.0).clamp(0.0, 100.0)
        } else {
            100.0
        };

        let remaining_weighted = (self.total_weighted_secs - self.processed_weighted_secs).max(0.0);
        let eta = if remaining_weighted <= 1e-6 && self.completed_jobs >= self.total_jobs {
            Some(Duration::ZERO)
        } else if let Some(speed) = self.ema_weighted_speed
            && speed > 1e-6
        {
            let secs = (remaining_weighted / speed).clamp(0.0, MAX_ETA_SECS);
            Some(Duration::from_secs_f64(secs))
        } else {
            None
        };

        ProgressSnapshot {
            processed_weighted_secs: self.processed_weighted_secs,
            total_weighted_secs: self.total_weighted_secs,
            percent,
            speed_realtime: self
                .ema_weighted_speed
                .filter(|s| s.is_finite() && *s > 0.0),
            eta,
            completed_jobs: self.completed_jobs,
            total_jobs: self.total_jobs,
        }
    }

    fn ensure_active(&mut self, job_id: u64) {
        if self.finished_jobs.contains_key(&job_id) {
            return;
        }
        if !self.active_state.contains_key(&job_id) {
            self.active_order.push(job_id);
            self.active_state.insert(
                job_id,
                ActiveWorkerState {
                    job_id,
                    pass: 1,
                    percent: 0.0,
                },
            );
        }
    }

    fn remove_active(&mut self, job_id: u64) {
        self.active_state.remove(&job_id);
        self.active_order.retain(|id| *id != job_id);
    }

    fn mark_finished(&mut self, job_id: u64) -> bool {
        if self.finished_jobs.insert(job_id, true).is_none() {
            self.completed_jobs = self.completed_jobs.saturating_add(1);
            true
        } else {
            false
        }
    }

    fn advance_job_weighted(&mut self, job_id: u64, candidate: f64, max_weight: f64) -> f64 {
        let clamped = if candidate.is_finite() && candidate > 0.0 {
            candidate.min(max_weight)
        } else {
            0.0
        };
        let entry = self.processed_by_job.entry(job_id).or_insert(0.0);
        if clamped > *entry {
            let delta = clamped - *entry;
            *entry = clamped;
            self.processed_weighted_secs += delta;
        }
        *entry
    }

    fn update_ema(&mut self, elapsed: Duration) {
        let now_secs = elapsed.as_secs_f64();
        let dt = now_secs - self.last_sample_elapsed_secs;
        if dt < MIN_EMA_SAMPLE_DT_SECS {
            return;
        }

        let delta_weighted =
            (self.processed_weighted_secs - self.last_sample_processed_weighted).max(0.0);
        if delta_weighted <= 0.0 {
            // Avoid sawtooth decay between FFmpeg's ~0.5s progress ticks; decay only after a
            // sustained stall window.
            if dt < EMA_STALL_DECAY_SECS {
                return;
            }
            if let Some(prev) = self.ema_weighted_speed {
                let alpha = 1.0 - (-dt / EMA_TAU_SECS).exp();
                self.ema_weighted_speed = Some((1.0 - alpha) * prev);
                self.last_sample_elapsed_secs = now_secs;
            }
            return;
        }

        let inst_speed = delta_weighted / dt;
        self.ema_weighted_speed = match self.ema_weighted_speed {
            None => {
                // Seed with cumulative average when available to dampen initial burst spikes.
                let cumulative = if now_secs > 0.0 {
                    self.processed_weighted_secs / now_secs
                } else {
                    inst_speed
                };
                Some(cumulative.min(inst_speed).max(1e-6))
            }
            Some(prev) => {
                let alpha = 1.0 - (-dt / EMA_TAU_SECS).exp();
                Some(alpha * inst_speed + (1.0 - alpha) * prev)
            }
        };
        self.last_sample_elapsed_secs = now_secs;
        self.last_sample_processed_weighted = self.processed_weighted_secs;
    }
}

/// Formats a compact worker badge such as `[FLAC 48k]`, `[WAV 44.1k]`, `[COPY]`, or `[REMUX M4A]`.
pub fn format_worker_badge(action: &PlannedAction) -> String {
    match action {
        PlannedAction::Convert(plan) => {
            let codec = short_codec_tag(plan);
            let rate = format_compact_rate(plan.sample_rate);
            format!("[{codec} {rate}]")
        }
        PlannedAction::StreamCopyFile => "[COPY]".to_string(),
        PlannedAction::StreamCopyRemux(remux) => {
            format!("[REMUX {}]", remux.container.to_ascii_uppercase())
        }
        PlannedAction::SkipExisting | PlannedAction::SkipUpToDate => "[SKIP]".to_string(),
        _ => "[JOB]".to_string(),
    }
}

fn short_codec_tag(plan: &ConversionPlan) -> String {
    match plan.container.to_ascii_lowercase().as_str() {
        "wav" => "WAV".to_string(),
        "flac" => "FLAC".to_string(),
        "mp3" => "MP3".to_string(),
        "opus" => "OPUS".to_string(),
        "m4a" | "mp4" => {
            if plan.encoder.eq_ignore_ascii_case("alac") {
                "ALAC".to_string()
            } else {
                "AAC".to_string()
            }
        }
        other => other.to_ascii_uppercase(),
    }
}

fn format_compact_rate(hz: u32) -> String {
    if hz.is_multiple_of(1_000) {
        format!("{}k", hz / 1_000)
    } else if hz.is_multiple_of(100) {
        format!("{}.{}k", hz / 1_000, (hz % 1_000) / 100)
    } else {
        let khz = f64::from(hz) / 1_000.0;
        let rendered = format!("{khz:.2}");
        let trimmed = rendered.trim_end_matches('0').trim_end_matches('.');
        format!("{trimmed}k")
    }
}

/// Formats an ETA duration compactly as `MM:SS` or `HH:MM:SS` (or `--:--` when unknown).
pub fn format_eta(eta: Option<Duration>) -> String {
    let Some(dur) = eta else {
        return "--:--".to_string();
    };
    let total_secs = dur.as_secs();
    let hours = total_secs / 3_600;
    let mins = (total_secs % 3_600) / 60;
    let secs = total_secs % 60;
    if hours > 0 {
        format!("{hours:02}:{mins:02}:{secs:02}")
    } else {
        format!("{mins:02}:{secs:02}")
    }
}

/// Formats a wall-clock elapsed duration for human consumption (`4.21s`, `2m 14.3s`, `1h 04m 12s`).
pub fn format_elapsed_human(secs: f64) -> String {
    let clamped = if secs.is_finite() && secs >= 0.0 {
        secs
    } else {
        0.0
    };
    if clamped < 60.0 {
        format!("{clamped:.2}s")
    } else if clamped < 3_600.0 {
        let mins = (clamped / 60.0).floor() as u64;
        let rem = clamped - (mins as f64) * 60.0;
        format!("{mins}m {rem:.1}s")
    } else {
        let total = clamped.round() as u64;
        let hours = total / 3_600;
        let mins = (total % 3_600) / 60;
        let rem = total % 60;
        format!("{hours}h {mins:02}m {rem:02}s")
    }
}

/// Formats a byte count using unified decimal SI auto-scaling (`B`, `KB`, `MB`, `GB`, `TB`).
pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1_000.0;
    const MB: f64 = 1_000_000.0;
    const GB: f64 = 1_000_000_000.0;
    const TB: f64 = 1_000_000_000_000.0;
    let b = bytes as f64;
    if b >= TB {
        format!("{:.2} TB", b / TB)
    } else if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.2} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

/// Formats the relative disk space delta (`-53.2% saved`, `+120.4% larger`, or `0.0% change`).
pub fn format_space_delta(input_bytes: u64, output_bytes: u64) -> String {
    if input_bytes == 0 {
        return "0.0% change".to_string();
    }
    if output_bytes == input_bytes {
        return "0.0% saved".to_string();
    }
    if output_bytes < input_bytes {
        let saved_pct = (1.0 - (output_bytes as f64 / input_bytes as f64)) * 100.0;
        format!("-{saved_pct:.1}% saved")
    } else {
        let grown_pct = ((output_bytes as f64 / input_bytes as f64) - 1.0) * 100.0;
        format!("+{grown_pct:.1}% larger")
    }
}

/// Formats the final end-of-batch telemetry summary:
/// - counts (`converted / stream-copied / skipped / failed`)
/// - total wall-clock time and average `Nx` realtime speed
/// - disk space before vs after (`MB` and `%` saved)
///
/// Emits zero ANSI escape codes whenever `use_color == false`.
pub fn format_final_summary(
    summary: &BatchSummary,
    completed_audio_secs: f64,
    use_color: bool,
) -> String {
    let mut out = String::new();

    let header = if use_color {
        if summary.failed > 0 {
            "Done:".yellow().bold().to_string()
        } else {
            "Done:".green().bold().to_string()
        }
    } else {
        "Done:".to_string()
    };

    let failed_part = if use_color && summary.failed > 0 {
        format!("{} failed", summary.failed)
            .red()
            .bold()
            .to_string()
    } else {
        format!("{} failed", summary.failed)
    };

    let _ = writeln!(
        out,
        "{header} {} converted, {} stream-copied, {} skipped, {failed_part}",
        summary.converted, summary.stream_copied, summary.skipped
    );

    let elapsed_str = format_elapsed_human(summary.elapsed_secs);
    if completed_audio_secs > 0.0 && summary.elapsed_secs > 0.0 {
        let avg_speed = completed_audio_secs / summary.elapsed_secs;
        let speed_str = if use_color {
            format!("avg {avg_speed:.1}x realtime").cyan().to_string()
        } else {
            format!("avg {avg_speed:.1}x realtime")
        };
        let _ = writeln!(out, "  Time: {elapsed_str} ({speed_str})");
    } else {
        let _ = writeln!(out, "  Time: {elapsed_str}");
    }

    let before = format_bytes(summary.input_bytes);
    let after = format_bytes(summary.output_bytes);
    let delta_raw = format_space_delta(summary.input_bytes, summary.output_bytes);
    let delta_str = if use_color {
        if summary.output_bytes < summary.input_bytes {
            delta_raw.green().to_string()
        } else if summary.output_bytes > summary.input_bytes {
            delta_raw.yellow().to_string()
        } else {
            delta_raw.dimmed().to_string()
        }
    } else {
        delta_raw
    };
    let _ = writeln!(out, "  Size: {before} -> {after} ({delta_str})");

    out
}

fn display_path(path: &Path, cwd: Option<&Path>) -> String {
    if let Some(base) = cwd
        && let Ok(rel) = path.strip_prefix(base)
        && !rel.as_os_str().is_empty()
    {
        return rel.display().to_string();
    }
    path.display().to_string()
}

fn display_endpoint(endpoint: &IoEndpoint, cwd: Option<&Path>) -> String {
    match endpoint.as_local_path() {
        Some(path) => display_path(path, cwd),
        None => format!("{endpoint:?}"),
    }
}

fn endpoint_file_name(endpoint: &IoEndpoint, fallback: &str) -> String {
    endpoint
        .as_local_path()
        .and_then(|p| p.file_name())
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| fallback.to_string())
}

#[cfg(test)]
mod tests {
    use ffbach_core::{AudioProbe, PlannedJob, ProbeSource, SampleFormat};

    use super::*;

    fn sample_probe(duration_secs: Option<f64>, size_bytes: u64) -> AudioProbe {
        AudioProbe {
            codec: "pcm_s24le".to_string(),
            is_lossy: false,
            container: "wav".to_string(),
            sample_rate: 48_000,
            channels: 2,
            channel_layout: Some("stereo".to_string()),
            sample_format: Some(SampleFormat::Int(24)),
            bitrate_bps: Some(2_304_000),
            duration_secs,
            file_size_bytes: size_bytes,
            has_video_track: false,
            cover_art: None,
            mp4_faststart: None,
            probe_source: ProbeSource::Native,
        }
    }

    fn sample_convert_plan(two_pass_loudnorm: bool) -> ConversionPlan {
        ConversionPlan {
            encoder: "flac".to_string(),
            container: "flac".to_string(),
            sample_rate: 48_000,
            channels: 2,
            sample_format: Some(SampleFormat::Int(24)),
            bitrate_bps: None,
            compression: Some(8),
            filter_chain: vec![],
            codec_args: vec![],
            strip_cover: false,
            copy_cover_stream_index: None,
            two_pass_loudnorm,
        }
    }

    fn planned_job(
        job_id: u64,
        name: &str,
        duration_secs: Option<f64>,
        action: PlannedAction,
    ) -> PlannedJob {
        let base = duration_secs.unwrap_or(1.0);
        let weight = match &action {
            PlannedAction::Convert(c) if c.two_pass_loudnorm => base * 2.0,
            PlannedAction::SkipExisting | PlannedAction::SkipUpToDate => 0.0,
            _ => base,
        };
        PlannedJob {
            job_id,
            source: IoEndpoint::local_path(format!("in/{name}.wav")),
            destination: IoEndpoint::local_path(format!("out/{name}.flac")),
            probe: sample_probe(duration_secs, 1_000_000),
            action,
            in_place: false,
            delete_source_after: false,
            estimated_weight: weight,
            warnings: vec![],
            decision_notes: vec![],
        }
    }

    #[test]
    fn telemetry_single_pass_duration_weighted_progress() {
        let plan = BatchPlan {
            jobs: vec![
                planned_job(
                    1,
                    "short",
                    Some(10.0),
                    PlannedAction::Convert(sample_convert_plan(false)),
                ),
                planned_job(
                    2,
                    "long",
                    Some(30.0),
                    PlannedAction::Convert(sample_convert_plan(false)),
                ),
            ],
            warnings: vec![],
        };

        let mut telemetry = BatchTelemetry::from_plan(&plan, &[], None);
        assert_eq!(telemetry.job_meta(1).unwrap().worker_badge, "[FLAC 48k]");

        telemetry.on_event(
            &BatchEvent::JobStarted {
                job_id: 1,
                source: IoEndpoint::local_path("in/short.wav"),
                destination: IoEndpoint::local_path("out/short.flac"),
            },
            Duration::from_millis(100),
        );
        telemetry.on_event(
            &BatchEvent::JobProgress {
                job_id: 1,
                pass: 1,
                out_time_secs: 5.0,
                speed: Some(10.0),
            },
            Duration::from_millis(500),
        );

        let snap = telemetry.sample_ema(Duration::from_millis(500));
        // 5s out of (10s + 30s) = 12.5%, NOT 25% (file-count average).
        assert!((snap.percent - 12.5).abs() < 1e-6, "got {}", snap.percent);

        // Out-of-order lower timestamp must never move progress backward.
        telemetry.on_event(
            &BatchEvent::JobProgress {
                job_id: 1,
                pass: 1,
                out_time_secs: 3.0,
                speed: Some(10.0),
            },
            Duration::from_millis(600),
        );
        let snap2 = telemetry.sample_ema(Duration::from_millis(600));
        assert!((snap2.percent - 12.5).abs() < 1e-6, "got {}", snap2.percent);
    }

    #[test]
    fn telemetry_two_pass_loudnorm_uses_2x_weight() {
        let plan = BatchPlan {
            jobs: vec![planned_job(
                1,
                "podcast",
                Some(20.0),
                PlannedAction::Convert(sample_convert_plan(true)),
            )],
            warnings: vec![],
        };

        let mut telemetry = BatchTelemetry::from_plan(&plan, &[], None);
        assert!((telemetry.job_meta(1).unwrap().weighted_duration_secs - 40.0).abs() < 1e-6);

        // End of Pass 1 => 20 / 40 = 50%.
        telemetry.on_event(
            &BatchEvent::JobProgress {
                job_id: 1,
                pass: 1,
                out_time_secs: 20.0,
                speed: Some(40.0),
            },
            Duration::from_millis(500),
        );
        let p1 = telemetry.sample_ema(Duration::from_millis(500));
        assert!((p1.percent - 50.0).abs() < 1e-6, "got {}", p1.percent);

        // Halfway through Pass 2 => (20 + 10) / 40 = 75%.
        telemetry.on_event(
            &BatchEvent::JobProgress {
                job_id: 1,
                pass: 2,
                out_time_secs: 10.0,
                speed: Some(40.0),
            },
            Duration::from_millis(750),
        );
        let p2 = telemetry.sample_ema(Duration::from_millis(750));
        assert!((p2.percent - 75.0).abs() < 1e-6, "got {}", p2.percent);

        // Completion (even on early silent-bypass/fallback) snaps to 100% and counts real 20s duration.
        telemetry.on_event(
            &BatchEvent::JobCompleted {
                job_id: 1,
                elapsed_secs: 1.0,
                output_bytes: Some(500_000),
            },
            Duration::from_secs(1),
        );
        let done = telemetry.sample_ema(Duration::from_secs(1));
        assert!((done.percent - 100.0).abs() < 1e-6);
        assert_eq!(done.eta, Some(Duration::ZERO));
        assert!((telemetry.completed_audio_secs() - 20.0).abs() < 1e-6);
    }

    #[test]
    fn telemetry_ema_eta_stabilizes_after_lpt_burst() {
        let plan = BatchPlan {
            jobs: vec![planned_job(
                1,
                "long_set",
                Some(120.0),
                PlannedAction::Convert(sample_convert_plan(false)),
            )],
            warnings: vec![],
        };

        let mut telemetry = BatchTelemetry::from_plan(&plan, &[], None);

        // Initial slow startup: 1s of audio in 0.5s (2x)
        telemetry.on_event(
            &BatchEvent::JobProgress {
                job_id: 1,
                pass: 1,
                out_time_secs: 1.0,
                speed: Some(2.0),
            },
            Duration::from_millis(500),
        );
        let s1 = telemetry.sample_ema(Duration::from_millis(500));
        let speed1 = s1.speed_realtime.expect("EMA seeded");
        assert!((speed1 - 2.0).abs() < 1e-6);

        // Steady-state speed: +10s of audio every 0.5s (20x). EMA must rise smoothly, not jump instantaneously to 20x.
        telemetry.on_event(
            &BatchEvent::JobProgress {
                job_id: 1,
                pass: 1,
                out_time_secs: 11.0,
                speed: Some(20.0),
            },
            Duration::from_millis(1_000),
        );
        let s2 = telemetry.sample_ema(Duration::from_millis(1_000));
        let speed2 = s2.speed_realtime.unwrap();
        assert!(
            speed2 > speed1 && speed2 < 20.0,
            "expected smoothed EMA, got {speed2}"
        );
        assert!(s2.eta.is_some());

        // Several more steady 20x ticks converge toward 20x and tighten ETA.
        for step in 1..=10 {
            let t = Duration::from_millis(1_000 + step * 500);
            telemetry.on_event(
                &BatchEvent::JobProgress {
                    job_id: 1,
                    pass: 1,
                    out_time_secs: 11.0 + (step as f64) * 10.0,
                    speed: Some(20.0),
                },
                t,
            );
            let _ = telemetry.sample_ema(t);
        }
        let final_snap = telemetry.sample_ema(Duration::from_millis(6_000));
        let speed_final = final_snap.speed_realtime.unwrap();
        assert!(
            speed_final > 15.0 && speed_final <= 20.0,
            "got {speed_final}"
        );
        let eta_secs = final_snap.eta.unwrap().as_secs_f64();
        assert!(
            eta_secs > 0.0 && eta_secs < 2.0,
            "expected ~0.5s ETA, got {eta_secs}"
        );
    }

    #[test]
    fn telemetry_skips_and_failures_converge_to_100_percent() {
        let plan = BatchPlan {
            jobs: vec![
                planned_job(
                    1,
                    "ok",
                    Some(10.0),
                    PlannedAction::Convert(sample_convert_plan(false)),
                ),
                planned_job(
                    2,
                    "bad",
                    Some(30.0),
                    PlannedAction::Convert(sample_convert_plan(false)),
                ),
                planned_job(3, "skip", Some(50.0), PlannedAction::SkipExisting),
            ],
            warnings: vec![],
        };

        let mut telemetry = BatchTelemetry::from_plan(&plan, &[], None);
        // Skip job must carry 0 weight -> total = 10 + 30 = 40.
        let init = telemetry.sample_ema(Duration::ZERO);
        assert!((init.total_weighted_secs - 40.0).abs() < 1e-6);

        telemetry.on_event(
            &BatchEvent::JobSkipped {
                job_id: 3,
                reason: "destination already exists".to_string(),
            },
            Duration::from_millis(10),
        );
        telemetry.on_event(
            &BatchEvent::JobFailed {
                job_id: 2,
                error: "corrupt stream".to_string(),
            },
            Duration::from_millis(200),
        );
        telemetry.on_event(
            &BatchEvent::JobCompleted {
                job_id: 1,
                elapsed_secs: 0.5,
                output_bytes: Some(500_000),
            },
            Duration::from_millis(500),
        );

        let end = telemetry.sample_ema(Duration::from_millis(500));
        assert!((end.percent - 100.0).abs() < 1e-6, "got {}", end.percent);
        assert_eq!(end.completed_jobs, 3);
        assert_eq!(end.eta, Some(Duration::ZERO));
    }

    #[test]
    fn final_summary_formats_time_speed_mb_and_saved_percent() {
        let summary = BatchSummary {
            total: 5,
            converted: 3,
            stream_copied: 1,
            skipped: 1,
            failed: 0,
            elapsed_secs: 2.0,
            input_bytes: 10_000_000,
            output_bytes: 4_000_000,
        };
        let plain = format_final_summary(&summary, 120.0, false);
        assert!(plain.contains("Done: 3 converted, 1 stream-copied, 1 skipped, 0 failed"));
        assert!(plain.contains("Time: 2.00s (avg 60.0x realtime)"));
        assert!(plain.contains("Size: 10.00 MB -> 4.00 MB (-60.0% saved)"));
        assert!(
            !plain.contains("\x1b["),
            "plain summary must contain zero ANSI codes"
        );

        let grown = BatchSummary {
            input_bytes: 2_000_000,
            output_bytes: 5_000_000,
            ..summary.clone()
        };
        let grown_text = format_final_summary(&grown, 0.0, false);
        assert!(grown_text.contains("Size: 2.00 MB -> 5.00 MB (+150.0% larger)"));
        assert!(
            !grown_text.contains("realtime"),
            "no realtime speed when audio duration is 0"
        );

        let colored = format_final_summary(&summary, 120.0, true);
        assert!(
            colored.contains("\x1b["),
            "colored summary should include ANSI sequences"
        );
    }

    #[test]
    fn format_bytes_decimal_si_autoscaling() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(999), "999 B");
        assert_eq!(format_bytes(1_000), "1.0 KB");
        assert_eq!(format_bytes(1_500), "1.5 KB");
        // Verify pure decimal SI (1000^2), NOT binary 1024^2 with decimal MB label.
        assert_eq!(format_bytes(1_000_000), "1.00 MB");
        assert_eq!(format_bytes(1_048_576), "1.05 MB");
        assert_eq!(format_bytes(1_000_000_000), "1.00 GB");
        assert_eq!(format_bytes(8_260_000_000), "8.26 GB");
        assert_eq!(format_bytes(2_500_000_000_000), "2.50 TB");
    }
}
