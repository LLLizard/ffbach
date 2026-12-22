//! Empirical `--release` tuning harness validating automatic `--jobs` sizing and dynamic
//! Tail Optimization (`ThreadBudgetPolicy::DynamicTail`) on reproducible synthetic datasets.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use ffbach_core::{
    AudioProbe, BatchEvent, BatchInput, BitDepthMode, CaseSensitivity, IoEndpoint, JobConfig,
    PlanError, PlannerCapabilities, TargetFormat, plan_batch, resolve_destination_path,
};
use ffbach_engine::{
    AudioProber, BatchDispatcher, CapabilityError, DispatcherConfig, FfmpegAudioEngine,
    FfmpegCapabilityCache, LocalAudioProber, ProbeError, ThreadBudget, ThreadBudgetPolicy,
    detect_logical_cores, probe_endpoints,
};
use serde::Serialize;
use tempfile::TempDir;
use thiserror::Error;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{ChannelSpec, FixtureError, TuningBatchConfig, generate_mixed_batch, render_audio};

/// Errors returned while running the empirical tuning suite.
#[derive(Debug, Error)]
pub enum TuningError {
    #[error("fixture generation failed: {0}")]
    Fixture(#[from] FixtureError),
    #[error("capability probe failed: {0}")]
    Capability(#[from] CapabilityError),
    #[error("audio probe failed: {0}")]
    Probe(#[from] ProbeError),
    #[error("batch planning failed: {0}")]
    Plan(#[from] PlanError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Synthetic workload scenario evaluated by the tuning harness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TuningScenario {
    /// Mixed multi-codec CPU/DSP-bound batch converted to FLAC 48 kHz (`libsoxr` + FLAC L8).
    CpuFlac48k,
    /// Small/medium batch of longer Hi-Res 96k/24b files exercising Tail Optimization (`remaining < cores`).
    TailHiresFlac,
    /// Uncompressed local `WAV 24b -> WAV 16b` PCM-to-PCM batch validating `LOCAL_IO_CONCURRENCY_CAP`.
    IoWavPcm,
}

impl TuningScenario {
    /// Returns a concise identifier for tabular display.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CpuFlac48k => "cpu_flac_48k",
            Self::TailHiresFlac => "tail_hires_flac",
            Self::IoWavPcm => "io_wav_pcm",
        }
    }

    /// Returns a human-readable description of the synthetic workload.
    pub const fn description(self) -> &'static str {
        match self {
            Self::CpuFlac48k => "CPU/DSP-bound mixed batch -> FLAC 48 kHz (libsoxr + FLAC L8)",
            Self::TailHiresFlac => "Tail-heavy Hi-Res 96k/24b -> FLAC 48 kHz (remaining < cores)",
            Self::IoWavPcm => "Local I/O-bound WAV 24-bit 48k -> WAV 16-bit 48k (no resample)",
        }
    }
}

/// Configuration for [`run_tuning_suite`].
#[derive(Debug, Clone)]
pub struct TuningSuiteConfig {
    /// Which scenarios to run (in order).
    pub scenarios: Vec<TuningScenario>,
    /// Number of timed repetitions per configuration (median wall time is reported).
    pub runs: usize,
    /// Mixed-batch parameters for [`TuningScenario::CpuFlac48k`].
    pub cpu_batch: TuningBatchConfig,
    /// Duration (seconds) of each Hi-Res file in [`TuningScenario::TailHiresFlac`].
    pub tail_duration_secs: f64,
    /// Optional explicit file count for [`TuningScenario::TailHiresFlac`] (`None` -> `min(cores/2, 4).max(2)`).
    pub tail_file_count: Option<usize>,
    /// File count for [`TuningScenario::IoWavPcm`].
    pub io_file_count: usize,
    /// Duration (seconds) of each WAV file in [`TuningScenario::IoWavPcm`].
    pub io_duration_secs: f64,
}

impl Default for TuningSuiteConfig {
    fn default() -> Self {
        Self {
            scenarios: vec![
                TuningScenario::CpuFlac48k,
                TuningScenario::TailHiresFlac,
                TuningScenario::IoWavPcm,
            ],
            runs: 2,
            cpu_batch: TuningBatchConfig {
                short_duration_secs: 4.0,
                long_duration_secs: 12.0,
                copies_per_profile: 3,
            },
            tail_duration_secs: 20.0,
            tail_file_count: None,
            io_file_count: 12,
            io_duration_secs: 10.0,
        }
    }
}

impl TuningSuiteConfig {
    /// Fast smoke configuration (`0.5 s` fixtures, 1 run) suitable for automated tests.
    pub fn quick() -> Self {
        Self {
            scenarios: vec![
                TuningScenario::CpuFlac48k,
                TuningScenario::TailHiresFlac,
                TuningScenario::IoWavPcm,
            ],
            runs: 1,
            cpu_batch: TuningBatchConfig {
                short_duration_secs: 0.5,
                long_duration_secs: 1.0,
                copies_per_profile: 1,
            },
            tail_duration_secs: 0.75,
            tail_file_count: Some(2),
            io_file_count: 4,
            io_duration_secs: 0.5,
        }
    }
}

/// Single measured configuration point within a tuning scenario.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TuningMeasurement {
    pub scenario: TuningScenario,
    pub jobs_setting: Option<usize>,
    pub effective_workers: usize,
    pub policy_label: String,
    pub files: usize,
    pub total_audio_secs: f64,
    pub wall_secs: f64,
    pub realtime_x: f64,
    pub speedup_vs_j1: f64,
    pub failed: usize,
}

/// Complete report produced by [`run_tuning_suite`].
#[derive(Debug, Clone, Serialize)]
pub struct TuningReport {
    pub logical_cores: usize,
    pub ffmpeg_version: String,
    pub has_libsoxr: bool,
    pub runs_per_point: usize,
    pub measurements: Vec<TuningMeasurement>,
}

/// Computes the deduplicated, sorted candidate `--jobs` sweep for CPU/DSP-bound workloads.
pub fn candidate_cpu_job_counts(logical_cores: usize) -> Vec<usize> {
    let cores = logical_cores.max(1);
    let mut counts = vec![
        1,
        (cores / 4).max(1),
        (cores / 2).max(1),
        cores,
        cores.saturating_add((cores / 2).max(1)),
    ];
    counts.sort_unstable();
    counts.dedup();
    counts
}

/// Computes the deduplicated, sorted candidate `--jobs` sweep for local I/O-bound workloads.
pub fn candidate_io_job_counts(logical_cores: usize) -> Vec<usize> {
    let cores = logical_cores.max(1);
    let mut counts = vec![1, 2, 4, 8, cores];
    counts.retain(|&n| n <= cores.max(8));
    counts.sort_unstable();
    counts.dedup();
    counts
}

/// Computes `(realtime_x, speedup_vs_j1)` safely for positive durations.
pub fn compute_metrics(
    total_audio_secs: f64,
    wall_secs: f64,
    baseline_j1_wall_secs: f64,
) -> (f64, f64) {
    let safe_wall = wall_secs.max(1e-6);
    let realtime_x = total_audio_secs / safe_wall;
    let speedup_vs_j1 = if baseline_j1_wall_secs > 0.0 {
        baseline_j1_wall_secs / safe_wall
    } else {
        1.0
    };
    (realtime_x, speedup_vs_j1)
}

fn median_f64(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let len = values.len();
    if len == 0 {
        return 0.0;
    }
    if len % 2 == 1 {
        values[len / 2]
    } else {
        (values[len / 2 - 1] + values[len / 2]) * 0.5
    }
}

struct BenchPoint {
    jobs_setting: Option<usize>,
    policy: ThreadBudgetPolicy,
    policy_label: &'static str,
}

/// Runs the configured empirical tuning scenarios against the real `ffbach-engine` dispatcher and
/// local `ffmpeg` binary, returning structured timing and speedup measurements.
pub async fn run_tuning_suite(cfg: &TuningSuiteConfig) -> Result<TuningReport, TuningError> {
    let logical_cores = detect_logical_cores();
    let runs = cfg.runs.max(1);
    let cap_lookup = FfmpegCapabilityCache::new().load_or_probe().await?;
    let planner_caps = PlannerCapabilities::from(&cap_lookup.capabilities);

    let mut measurements = Vec::new();
    for &scenario in &cfg.scenarios {
        let mut scenario_results =
            run_single_scenario(scenario, cfg, logical_cores, runs, planner_caps).await?;
        measurements.append(&mut scenario_results);
    }

    Ok(TuningReport {
        logical_cores,
        ffmpeg_version: cap_lookup.capabilities.version,
        has_libsoxr: cap_lookup.capabilities.libsoxr,
        runs_per_point: runs,
        measurements,
    })
}

async fn run_single_scenario(
    scenario: TuningScenario,
    cfg: &TuningSuiteConfig,
    logical_cores: usize,
    runs: usize,
    planner_caps: PlannerCapabilities,
) -> Result<Vec<TuningMeasurement>, TuningError> {
    let fixture_dir = TempDir::new()?;
    let (sources, job_config, points) = match scenario {
        TuningScenario::CpuFlac48k => {
            let dir = fixture_dir.path().to_path_buf();
            let batch_cfg = cfg.cpu_batch;
            let sources =
                tokio::task::spawn_blocking(move || generate_mixed_batch(&dir, &batch_cfg))
                    .await
                    .expect("fixture generation task must not panic")?;

            let mut jc = JobConfig::default();
            jc.format = TargetFormat::Flac;
            jc.sample_rate = Some(48_000);
            jc.bit_depth = BitDepthMode::Auto;
            jc.force_reencode = true;

            let mut points = Vec::new();
            for j in candidate_cpu_job_counts(logical_cores) {
                points.push(BenchPoint {
                    jobs_setting: Some(j),
                    policy: ThreadBudgetPolicy::DynamicTail,
                    policy_label: "dynamic_tail",
                });
            }
            points.push(BenchPoint {
                jobs_setting: None,
                policy: ThreadBudgetPolicy::DynamicTail,
                policy_label: "dynamic_tail",
            });
            points.push(BenchPoint {
                jobs_setting: None,
                policy: ThreadBudgetPolicy::Fixed(ThreadBudget::Capped {
                    threads: 1,
                    filter_threads: 1,
                }),
                policy_label: "fixed_1t",
            });
            points.push(BenchPoint {
                jobs_setting: None,
                policy: ThreadBudgetPolicy::Fixed(ThreadBudget::Unbounded),
                policy_label: "unbounded",
            });

            (sources, jc, points)
        }
        TuningScenario::TailHiresFlac => {
            let count = cfg
                .tail_file_count
                .unwrap_or_else(|| (logical_cores / 2).clamp(2, 4));
            let dir = fixture_dir.path().to_path_buf();
            let dur = cfg.tail_duration_secs;
            let sources =
                tokio::task::spawn_blocking(move || generate_tail_hires_batch(&dir, count, dur))
                    .await
                    .expect("tail fixture generation task must not panic")?;

            let mut jc = JobConfig::default();
            jc.format = TargetFormat::Flac;
            jc.sample_rate = Some(48_000);
            jc.bit_depth = BitDepthMode::Bits24;
            jc.force_reencode = true;

            let points = vec![
                BenchPoint {
                    jobs_setting: Some(1),
                    policy: ThreadBudgetPolicy::Fixed(ThreadBudget::Capped {
                        threads: 1,
                        filter_threads: 1,
                    }),
                    policy_label: "fixed_1t",
                },
                BenchPoint {
                    jobs_setting: None,
                    policy: ThreadBudgetPolicy::Fixed(ThreadBudget::Capped {
                        threads: 1,
                        filter_threads: 1,
                    }),
                    policy_label: "fixed_1t",
                },
                BenchPoint {
                    jobs_setting: None,
                    policy: ThreadBudgetPolicy::DynamicTail,
                    policy_label: "dynamic_tail",
                },
                BenchPoint {
                    jobs_setting: None,
                    policy: ThreadBudgetPolicy::Fixed(ThreadBudget::Unbounded),
                    policy_label: "unbounded",
                },
            ];

            (sources, jc, points)
        }
        TuningScenario::IoWavPcm => {
            let dir = fixture_dir.path().to_path_buf();
            let count = cfg.io_file_count.max(1);
            let dur = cfg.io_duration_secs;
            let sources =
                tokio::task::spawn_blocking(move || generate_io_wav_batch(&dir, count, dur))
                    .await
                    .expect("io fixture generation task must not panic")?;

            let mut jc = JobConfig::default();
            jc.format = TargetFormat::Wav;
            jc.bit_depth = BitDepthMode::Bits16;
            jc.force_reencode = true;

            let mut points = Vec::new();
            for j in candidate_io_job_counts(logical_cores) {
                points.push(BenchPoint {
                    jobs_setting: Some(j),
                    policy: ThreadBudgetPolicy::DynamicTail,
                    policy_label: "dynamic_tail",
                });
            }
            points.push(BenchPoint {
                jobs_setting: None,
                policy: ThreadBudgetPolicy::DynamicTail,
                policy_label: "dynamic_tail",
            });

            (sources, jc, points)
        }
    };

    let prober: Arc<dyn AudioProber> = Arc::new(LocalAudioProber::new());
    let endpoints: Vec<IoEndpoint> = sources.iter().map(IoEndpoint::local_path).collect();
    let probed_pairs = probe_endpoints(
        prober,
        endpoints,
        logical_cores.clamp(2, 16),
        CancellationToken::new(),
    )
    .await;

    let mut probed_sources: Vec<(PathBuf, AudioProbe)> = Vec::with_capacity(probed_pairs.len());
    for (ep, res) in probed_pairs {
        let probe = res?;
        let path = ep.as_local_path().expect("local endpoint").to_path_buf();
        probed_sources.push((path, probe));
    }

    let total_audio_secs: f64 = probed_sources
        .iter()
        .map(|(_, p)| p.duration_secs.unwrap_or(0.0))
        .sum();
    let file_count = probed_sources.len();

    let mut raw_results: Vec<(BenchPoint, usize, f64, usize)> = Vec::with_capacity(points.len());
    let mut baseline_j1_wall_secs = 0.0;

    for point in points {
        let mut run_walls = Vec::with_capacity(runs);
        let mut effective_workers = 0usize;
        let mut failed_total = 0usize;

        for _ in 0..runs {
            let out_dir = TempDir::new()?;
            let batch_inputs: Vec<BatchInput> = probed_sources
                .iter()
                .map(|(src, probe)| {
                    let dst = resolve_destination_path(
                        src,
                        None,
                        Some(out_dir.path()),
                        job_config.format,
                        false,
                    );
                    BatchInput::new(
                        IoEndpoint::local_path(src),
                        IoEndpoint::local_path(dst),
                        probe.clone(),
                    )
                })
                .collect();

            let plan = plan_batch(
                &batch_inputs,
                &job_config,
                planner_caps,
                CaseSensitivity::platform_default(),
            )?;

            let dispatcher_cfg = DispatcherConfig::new()
                .with_jobs(point.jobs_setting)
                .with_thread_budget_policy(point.policy);
            let engine = Arc::new(FfmpegAudioEngine::new());
            let dispatcher = BatchDispatcher::new(engine, dispatcher_cfg);

            let (tx, mut rx) = mpsc::channel::<BatchEvent>(256);
            let drain = tokio::spawn(async move { while rx.recv().await.is_some() {} });

            let started = Instant::now();
            let report = dispatcher.run(plan, CancellationToken::new(), tx).await;
            let wall = started.elapsed().as_secs_f64();
            let _ = drain.await;

            effective_workers = report.concurrency.max_workers;
            failed_total += report.summary.failed;
            run_walls.push(wall);
        }

        let median_wall = median_f64(&mut run_walls);
        if point.jobs_setting == Some(1) && baseline_j1_wall_secs == 0.0 {
            baseline_j1_wall_secs = median_wall;
        }
        raw_results.push((point, effective_workers, median_wall, failed_total));
    }

    let measurements = raw_results
        .into_iter()
        .map(|(point, effective_workers, wall_secs, failed)| {
            let (realtime_x, speedup_vs_j1) =
                compute_metrics(total_audio_secs, wall_secs, baseline_j1_wall_secs);
            TuningMeasurement {
                scenario,
                jobs_setting: point.jobs_setting,
                effective_workers,
                policy_label: point.policy_label.to_string(),
                files: file_count,
                total_audio_secs,
                wall_secs,
                realtime_x,
                speedup_vs_j1,
                failed,
            }
        })
        .collect();

    Ok(measurements)
}

fn generate_tail_hires_batch(
    dir: &Path,
    count: usize,
    duration_secs: f64,
) -> Result<Vec<PathBuf>, FixtureError> {
    let mut paths = Vec::with_capacity(count);
    for idx in 0..count {
        let out = dir.join(format!("tail_{idx:02}_hires_96k24b.wav"));
        let seed_base = 20_000 + (idx as u64) * 10;
        render_audio(
            &out,
            96_000,
            duration_secs,
            ChannelSpec::DecorrelatedStereo {
                seed_left: seed_base,
                seed_right: seed_base + 1,
            },
            None,
            &["-c:a", "pcm_s24le", "-rf64", "auto", "-vn"],
        )?;
        paths.push(out);
    }
    Ok(paths)
}

fn generate_io_wav_batch(
    dir: &Path,
    count: usize,
    duration_secs: f64,
) -> Result<Vec<PathBuf>, FixtureError> {
    let mut paths = Vec::with_capacity(count);
    for idx in 0..count {
        let out = dir.join(format!("io_{idx:02}_pcm24_48k.wav"));
        let seed_base = 30_000 + (idx as u64) * 10;
        render_audio(
            &out,
            48_000,
            duration_secs,
            ChannelSpec::DecorrelatedStereo {
                seed_left: seed_base,
                seed_right: seed_base + 1,
            },
            None,
            &["-c:a", "pcm_s24le", "-rf64", "auto", "-vn"],
        )?;
        paths.push(out);
    }
    Ok(paths)
}

/// Renders a [`TuningReport`] into a human-readable ASCII summary table.
pub fn format_tuning_report(report: &TuningReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "ffbach empirical tuning report | logical_cores={} | ffmpeg={} | libsoxr={} | runs/point={}",
        report.logical_cores, report.ffmpeg_version, report.has_libsoxr, report.runs_per_point
    );

    let mut current_scenario: Option<TuningScenario> = None;
    for m in &report.measurements {
        if current_scenario != Some(m.scenario) {
            current_scenario = Some(m.scenario);
            let _ = writeln!(
                out,
                "\n[{}] {} ({} files, {:.1}s audio)",
                m.scenario.as_str(),
                m.scenario.description(),
                m.files,
                m.total_audio_secs
            );
            let _ = writeln!(
                out,
                "{:<10} {:>7} {:<14} {:>9} {:>10} {:>9} {:>6}",
                "jobs", "workers", "policy", "wall_s", "realtime", "vs_j1", "fail"
            );
        }

        let jobs_str = match m.jobs_setting {
            Some(n) => n.to_string(),
            None => "auto".to_string(),
        };
        let _ = writeln!(
            out,
            "{:<10} {:>7} {:<14} {:>8.3}s {:>9.1}x {:>8.2}x {:>6}",
            jobs_str,
            m.effective_workers,
            m.policy_label,
            m.wall_secs,
            m.realtime_x,
            m.speedup_vs_j1,
            m.failed
        );
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_grid_and_metrics_invariants() {
        assert_eq!(candidate_cpu_job_counts(1), vec![1, 2]);
        assert_eq!(candidate_cpu_job_counts(4), vec![1, 2, 4, 6]);
        assert_eq!(candidate_cpu_job_counts(8), vec![1, 2, 4, 8, 12]);
        assert_eq!(candidate_cpu_job_counts(16), vec![1, 4, 8, 16, 24]);

        assert_eq!(candidate_io_job_counts(4), vec![1, 2, 4, 8]);
        assert_eq!(candidate_io_job_counts(16), vec![1, 2, 4, 8, 16]);

        let (rt, speedup) = compute_metrics(120.0, 2.0, 10.0);
        assert!((rt - 60.0).abs() < 1e-9);
        assert!((speedup - 5.0).abs() < 1e-9);

        let mut odd = [3.0, 1.0, 2.0];
        assert!((median_f64(&mut odd) - 2.0).abs() < 1e-9);
        let mut even = [4.0, 1.0, 3.0, 2.0];
        assert!((median_f64(&mut even) - 2.5).abs() < 1e-9);
    }
}
