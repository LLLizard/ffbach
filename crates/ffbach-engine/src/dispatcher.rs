//! Async `tokio` batch dispatcher with LPT ordering, adaptive CPU vs I/O concurrency capping,
//! dynamic Tail Optimization thread budgeting, and bounded-concurrency parallel probing.
//!
//! All blocking I/O (`lofty`, RIFF/MP4 scanners, `std::fs::copy`, atomic rename) remains isolated
//! on `tokio::task::spawn_blocking` inside [`AudioProber`] and [`AudioEngine`] implementations;
//! the dispatcher itself performs zero blocking operations on `tokio` async worker threads.

use std::collections::{HashMap, VecDeque};
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use ffbach_core::{
    AudioProbe, BatchEvent, BatchPlan, BatchSummary, IoEndpoint, PlannedAction, PlannedJob,
};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use crate::{AudioEngine, AudioProber, EngineError, JobExecutionOptions, JobOutcome, ProbeError};

/// Default automatic worker cap for local uncompressed PCM-to-PCM / copy / remux I/O workloads.
pub const LOCAL_IO_CONCURRENCY_CAP: usize = 8;

/// Default automatic worker cap for network/UNC paths or slow spinning-disk workloads.
pub const NETWORK_IO_CONCURRENCY_CAP: usize = 4;

/// Dynamic FFmpeg internal thread budget computed per launched job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThreadBudget {
    /// Omit `-threads` and `-filter_threads` so FFmpeg's multi-threaded pipeline runs freely.
    #[default]
    Unbounded,
    /// Cap FFmpeg codec (`-threads`) and filtergraph (`-filter_threads`) thread counts.
    Capped {
        threads: usize,
        filter_threads: usize,
    },
}

/// Strategy controlling how the dispatcher assigns [`ThreadBudget`] to each FFmpeg job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThreadBudgetPolicy {
    /// Dynamic Tail Optimization from the specification (`compute_thread_budget`).
    #[default]
    DynamicTail,
    /// Fixed budget applied to every FFmpeg job (useful for deterministic tests and tuning).
    Fixed(ThreadBudget),
}

impl ThreadBudgetPolicy {
    /// Resolves the [`ThreadBudget`] for a job launched with `remaining` active + queued FFmpeg
    /// jobs on a host with `logical_cores` logical CPUs.
    pub fn resolve(self, logical_cores: usize, remaining: usize) -> ThreadBudget {
        self.resolve_with_cap(logical_cores, None, remaining)
    }

    /// Resolves the [`ThreadBudget`] for a job launched with `remaining` active + queued FFmpeg
    /// jobs on a host with `logical_cores` logical CPUs and an optional explicit `--jobs` cap.
    pub fn resolve_with_cap(
        self,
        logical_cores: usize,
        explicit_jobs: Option<usize>,
        remaining: usize,
    ) -> ThreadBudget {
        match self {
            Self::DynamicTail => {
                compute_thread_budget_with_cap(logical_cores, explicit_jobs, remaining)
            }
            Self::Fixed(budget) => budget,
        }
    }
}

/// Computes the specification Tail Optimization [`ThreadBudget`] for automatic concurrency:
///
/// - `remaining <= 1`: [`ThreadBudget::Unbounded`] (omit `-threads` / `-filter_threads`).
/// - `remaining >= logical_cores`: `-threads 1 -filter_threads 1`.
/// - `1 < remaining < logical_cores`: `budget = max(1, logical_cores / remaining)`, passing
///   `-threads <budget> -filter_threads <min(budget, 2)>`.
pub fn compute_thread_budget(logical_cores: usize, remaining: usize) -> ThreadBudget {
    compute_thread_budget_with_cap(logical_cores, None, remaining)
}

/// Computes the Tail Optimization [`ThreadBudget`] while respecting an optional explicit `-j <N>`
/// worker cap:
///
/// - When `explicit_jobs` is `None` or `Some(n)` with `n >= logical_cores`: identical to
///   [`compute_thread_budget`].
/// - When `explicit_jobs` is `Some(n)` with `n < logical_cores`: bounds Tail Optimization to
///   `cap = max(1, n)` and never returns [`ThreadBudget::Unbounded`] (at `remaining <= 1`, caps to
///   `-threads <cap> -filter_threads <min(cap, 2)>`), so total FFmpeg codec threads never exceed
///   `n`.
pub fn compute_thread_budget_with_cap(
    logical_cores: usize,
    explicit_jobs: Option<usize>,
    remaining: usize,
) -> ThreadBudget {
    let cores = logical_cores.max(1);
    let (effective_cores, allow_unbounded_last) = match explicit_jobs {
        Some(n) => {
            let cap = n.max(1);
            if cap < cores {
                (cap, false)
            } else {
                (cores, true)
            }
        }
        None => (cores, true),
    };

    if remaining <= 1 {
        return if allow_unbounded_last {
            ThreadBudget::Unbounded
        } else {
            ThreadBudget::Capped {
                threads: effective_cores,
                filter_threads: effective_cores.min(2),
            }
        };
    }
    if remaining >= effective_cores {
        return ThreadBudget::Capped {
            threads: 1,
            filter_threads: 1,
        };
    }
    let budget = (effective_cores / remaining).max(1);
    ThreadBudget::Capped {
        threads: budget,
        filter_threads: budget.min(2),
    }
}

/// Optional storage speed hint used by automatic I/O concurrency capping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StorageHint {
    /// Detect UNC/network paths automatically and assume local storage otherwise.
    #[default]
    Auto,
    /// Hint fast local storage (UNC paths still trigger network capping).
    LocalFast,
    /// Hint HDD or network storage, applying [`NETWORK_IO_CONCURRENCY_CAP`].
    SlowOrNetwork,
}

/// Dominant workload classification resolved for automatic `--jobs` sizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkloadClass {
    /// Compressed codecs (FLAC/Opus/MP3/AAC/ALAC) or heavy DSP (SoX resampling / loudnorm).
    CpuBound,
    /// Local uncompressed PCM-to-PCM WAV transcodes (without heavy DSP) or Stream Copy / remux.
    LocalIoBound,
    /// Batch touching UNC/network paths or configured with [`StorageHint::SlowOrNetwork`].
    NetworkOrSlowIo,
}

/// Effective concurrency limits selected for a batch run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedConcurrency {
    /// Maximum concurrent runnable jobs in flight.
    pub max_workers: usize,
    /// Maximum concurrent I/O-bound jobs in flight (prevents disk contention in mixed batches).
    pub max_io_workers: usize,
    /// Logical CPU count used for concurrency and Tail Optimization math.
    pub logical_cores: usize,
    /// Detected workload class for the batch.
    pub workload_class: WorkloadClass,
}

/// Configuration for [`BatchDispatcher`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DispatcherConfig {
    /// Explicit worker override (`--jobs`); `None` uses automatic CPU vs I/O sizing.
    pub jobs: Option<usize>,
    /// Override detected logical CPU count (primarily for deterministic tests and benchmarks).
    pub logical_cores: Option<usize>,
    /// Storage hint for adaptive I/O capping.
    pub storage_hint: StorageHint,
    /// Policy controlling per-job FFmpeg thread budgeting.
    pub thread_budget_policy: ThreadBudgetPolicy,
}

impl DispatcherConfig {
    /// Creates a default automatic dispatcher configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets an explicit worker concurrency override (`--jobs`).
    pub fn with_jobs(mut self, jobs: Option<usize>) -> Self {
        self.jobs = jobs;
        self
    }

    /// Overrides detected logical CPU cores.
    pub fn with_logical_cores(mut self, logical_cores: Option<usize>) -> Self {
        self.logical_cores = logical_cores;
        self
    }

    /// Sets the storage hint for automatic I/O capping.
    pub fn with_storage_hint(mut self, storage_hint: StorageHint) -> Self {
        self.storage_hint = storage_hint;
        self
    }

    /// Sets the FFmpeg thread budgeting policy.
    pub fn with_thread_budget_policy(mut self, policy: ThreadBudgetPolicy) -> Self {
        self.thread_budget_policy = policy;
        self
    }
}

/// Failure that occurred before batch dispatch (for example during audio probing), merged into
/// [`BatchDispatcher::run_with_preflight_failures`] so `BatchSummary`, `BatchEvent`, and
/// [`BatchRunReport::failures`] share a single consistent source of truth.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreBatchFailure {
    pub source: IoEndpoint,
    pub error: String,
}

/// Concise failure record for a single failed job within a batch run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobFailure {
    pub job_id: u64,
    pub source: IoEndpoint,
    pub destination: Option<IoEndpoint>,
    pub error: String,
}

/// Final structured report returned by [`BatchDispatcher::run`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchRunReport {
    pub summary: BatchSummary,
    pub concurrency: ResolvedConcurrency,
    pub cancelled: bool,
    pub failures: Vec<JobFailure>,
}

/// Returns the number of available logical CPU cores (at least `1`).
pub fn detect_logical_cores() -> usize {
    std::thread::available_parallelism()
        .map(NonZeroUsize::get)
        .unwrap_or(1)
}

/// Returns `true` when `path` uses a Windows UNC or network share prefix (`\\server\share`,
/// `\\?\UNC\server\share`, or `//server/share`), while excluding local extended device paths
/// (`\\?\C:\...`, `\\.\...`).
pub fn is_network_or_unc_path(path: &Path) -> bool {
    let raw = path.to_string_lossy();
    if raw.get(..8).is_some_and(|prefix| {
        prefix.eq_ignore_ascii_case(r"\\?\UNC\") || prefix.eq_ignore_ascii_case("//?/UNC/")
    }) {
        return true;
    }
    if raw.starts_with(r"\\?\")
        || raw.starts_with(r"\\.\")
        || raw.starts_with("//?/")
        || raw.starts_with("//./")
    {
        return false;
    }
    raw.starts_with(r"\\") || raw.starts_with("//")
}

/// Returns `true` if `job` is dominated by disk I/O rather than CPU/DSP encoding:
/// `StreamCopyFile`, `StreamCopyRemux`, or uncompressed `WAV -> WAV` PCM transcodes without
/// sample-rate conversion, `soxr`, or `loudnorm`.
pub fn is_io_bound_job(job: &PlannedJob) -> bool {
    match &job.action {
        PlannedAction::SkipExisting | PlannedAction::SkipUpToDate => false,
        PlannedAction::StreamCopyFile | PlannedAction::StreamCopyRemux(_) => true,
        PlannedAction::Convert(plan) => {
            if job.probe.is_lossy || plan.two_pass_loudnorm {
                return false;
            }
            let src_is_pcm_wav = job.probe.container.eq_ignore_ascii_case("wav")
                && job.probe.codec.to_ascii_lowercase().starts_with("pcm_");
            let dst_is_pcm_wav = plan.container.eq_ignore_ascii_case("wav")
                && plan.encoder.to_ascii_lowercase().starts_with("pcm_");
            if !src_is_pcm_wav || !dst_is_pcm_wav {
                return false;
            }
            if plan.sample_rate != job.probe.sample_rate {
                return false;
            }
            let has_heavy_dsp = plan.filter_chain.iter().any(|stage| {
                let lower = stage.to_ascii_lowercase();
                lower.contains("soxr") || lower.contains("loudnorm")
            });
            !has_heavy_dsp
        }
        _ => false,
    }
}

fn is_runnable(action: &PlannedAction) -> bool {
    !matches!(
        action,
        PlannedAction::SkipExisting | PlannedAction::SkipUpToDate
    )
}

fn uses_ffmpeg(action: &PlannedAction) -> bool {
    matches!(
        action,
        PlannedAction::Convert(_) | PlannedAction::StreamCopyRemux(_)
    )
}

/// Classifies a batch of [`PlannedJob`] items into CPU-bound, local I/O-bound, or network/slow I/O.
pub fn classify_workload(jobs: &[PlannedJob], storage_hint: StorageHint) -> WorkloadClass {
    if storage_hint == StorageHint::SlowOrNetwork {
        return WorkloadClass::NetworkOrSlowIo;
    }

    let mut runnable_count = 0usize;
    let mut all_io_bound = true;

    for job in jobs {
        if !is_runnable(&job.action) {
            continue;
        }
        runnable_count += 1;

        let touches_network = job
            .source
            .as_local_path()
            .is_some_and(is_network_or_unc_path)
            || job
                .destination
                .as_local_path()
                .is_some_and(is_network_or_unc_path);
        if touches_network {
            return WorkloadClass::NetworkOrSlowIo;
        }

        if !is_io_bound_job(job) {
            all_io_bound = false;
        }
    }

    if runnable_count > 0 && all_io_bound {
        WorkloadClass::LocalIoBound
    } else {
        WorkloadClass::CpuBound
    }
}

/// Resolves effective total and I/O worker concurrency for `jobs` under `config`.
pub fn resolve_concurrency(jobs: &[PlannedJob], config: &DispatcherConfig) -> ResolvedConcurrency {
    let logical_cores = config
        .logical_cores
        .unwrap_or_else(detect_logical_cores)
        .max(1);
    let workload_class = classify_workload(jobs, config.storage_hint);

    if let Some(explicit_jobs) = config.jobs {
        let max_workers = explicit_jobs.max(1);
        return ResolvedConcurrency {
            max_workers,
            max_io_workers: max_workers,
            logical_cores,
            workload_class,
        };
    }

    match workload_class {
        WorkloadClass::NetworkOrSlowIo => {
            let cap = logical_cores.clamp(1, NETWORK_IO_CONCURRENCY_CAP);
            ResolvedConcurrency {
                max_workers: cap,
                max_io_workers: cap,
                logical_cores,
                workload_class,
            }
        }
        WorkloadClass::LocalIoBound => {
            let cap = logical_cores.clamp(1, LOCAL_IO_CONCURRENCY_CAP);
            ResolvedConcurrency {
                max_workers: cap,
                max_io_workers: cap,
                logical_cores,
                workload_class,
            }
        }
        WorkloadClass::CpuBound => ResolvedConcurrency {
            max_workers: logical_cores,
            max_io_workers: logical_cores.clamp(1, LOCAL_IO_CONCURRENCY_CAP),
            logical_cores,
            workload_class,
        },
    }
}

fn sanitize_positive_f64(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

/// Sorts jobs in deterministic LPT (Longest Processing Time first) order:
///
/// 1. `estimated_weight` descending
/// 2. `probe.duration_secs` descending
/// 3. `probe.file_size_bytes` descending
/// 4. `job_id` ascending
pub fn sort_jobs_lpt(jobs: &mut [PlannedJob]) {
    jobs.sort_by(|a, b| {
        let a_weight = sanitize_positive_f64(a.estimated_weight);
        let b_weight = sanitize_positive_f64(b.estimated_weight);
        b_weight
            .total_cmp(&a_weight)
            .then_with(|| {
                let a_dur = a.probe.duration_secs.map_or(0.0, sanitize_positive_f64);
                let b_dur = b.probe.duration_secs.map_or(0.0, sanitize_positive_f64);
                b_dur.total_cmp(&a_dur)
            })
            .then_with(|| b.probe.file_size_bytes.cmp(&a.probe.file_size_bytes))
            .then_with(|| a.job_id.cmp(&b.job_id))
    });
}

struct ActiveTaskMeta {
    job_id: u64,
    source: IoEndpoint,
    destination: IoEndpoint,
    is_ffmpeg: bool,
    is_io: bool,
}

struct WorkerDone {
    job: PlannedJob,
    is_ffmpeg: bool,
    is_io: bool,
    result: Result<JobOutcome, EngineError>,
}

/// Pull-based async `tokio` dispatcher orchestrating a validated [`BatchPlan`].
pub struct BatchDispatcher {
    engine: Arc<dyn AudioEngine>,
    config: DispatcherConfig,
}

impl BatchDispatcher {
    /// Creates a new dispatcher backed by `engine` and `config`.
    pub fn new(engine: Arc<dyn AudioEngine>, config: DispatcherConfig) -> Self {
        Self { engine, config }
    }

    /// Returns the dispatcher's configuration.
    pub fn config(&self) -> DispatcherConfig {
        self.config
    }

    /// Executes `plan` with LPT scheduling, adaptive concurrency, dynamic Tail Optimization,
    /// cooperative cancellation, and typed [`BatchEvent`] reporting.
    pub async fn run(
        &self,
        plan: BatchPlan,
        cancel: CancellationToken,
        events: mpsc::Sender<BatchEvent>,
    ) -> BatchRunReport {
        self.run_with_preflight_failures(plan, Vec::new(), cancel, events)
            .await
    }

    /// Executes `plan` while merging pre-dispatch `preflight_failures` (e.g. probing errors) into
    /// `BatchStarted`, `JobFailed`, `BatchFinished`, [`BatchSummary`], and
    /// [`BatchRunReport::failures`] as a single source of truth.
    pub async fn run_with_preflight_failures(
        &self,
        plan: BatchPlan,
        preflight_failures: Vec<PreBatchFailure>,
        cancel: CancellationToken,
        events: mpsc::Sender<BatchEvent>,
    ) -> BatchRunReport {
        let started = Instant::now();
        let max_plan_job_id = plan.jobs.iter().map(|job| job.job_id).max().unwrap_or(0);
        let total_jobs = plan.jobs.len() + preflight_failures.len();
        let total_weight: f64 = plan
            .jobs
            .iter()
            .map(|job| sanitize_positive_f64(job.estimated_weight))
            .sum();
        let concurrency = resolve_concurrency(&plan.jobs, &self.config);

        let _ = events
            .send(BatchEvent::BatchStarted {
                total_jobs,
                total_weight,
            })
            .await;

        for warning in plan.warnings {
            let _ = events
                .send(BatchEvent::Warning {
                    job_id: None,
                    message: warning,
                })
                .await;
        }

        let mut summary = BatchSummary {
            total: total_jobs,
            ..BatchSummary::default()
        };
        let mut failures = Vec::with_capacity(preflight_failures.len());

        for (offset, preflight) in preflight_failures.into_iter().enumerate() {
            let job_id = max_plan_job_id.saturating_add((offset as u64) + 1);
            summary.failed += 1;
            let _ = events
                .send(BatchEvent::JobFailed {
                    job_id,
                    error: preflight.error.clone(),
                })
                .await;
            failures.push(JobFailure {
                job_id,
                source: preflight.source,
                destination: None,
                error: preflight.error,
            });
        }

        let mut skipped_jobs = Vec::new();
        let mut runnable_jobs = Vec::with_capacity(plan.jobs.len());
        for job in plan.jobs {
            if is_runnable(&job.action) {
                runnable_jobs.push(job);
            } else {
                skipped_jobs.push(job);
            }
        }

        // Handle skipped jobs immediately so they never consume worker permits or distort the
        // Tail Optimization `remaining` count.
        for job in skipped_jobs {
            if cancel.is_cancelled() {
                break;
            }
            for warning in job.warnings {
                let _ = events
                    .send(BatchEvent::Warning {
                        job_id: Some(job.job_id),
                        message: warning,
                    })
                    .await;
            }
            let reason = match job.action {
                PlannedAction::SkipExisting => "destination already exists",
                PlannedAction::SkipUpToDate => "destination is up to date",
                _ => unreachable!("non-runnable partition contains only skip actions"),
            };
            let _ = events
                .send(BatchEvent::JobSkipped {
                    job_id: job.job_id,
                    reason: reason.to_string(),
                })
                .await;
            summary.skipped += 1;
        }

        sort_jobs_lpt(&mut runnable_jobs);
        let mut queue: VecDeque<PlannedJob> = runnable_jobs.into();
        let mut join_set: JoinSet<WorkerDone> = JoinSet::new();
        let mut active_tasks: HashMap<tokio::task::Id, ActiveTaskMeta> = HashMap::new();

        let mut active_total: usize = 0;
        let mut active_io: usize = 0;
        let mut active_ffmpeg: usize = 0;
        let mut queued_ffmpeg: usize = queue.iter().filter(|j| uses_ffmpeg(&j.action)).count();

        loop {
            while !cancel.is_cancelled() && active_total < concurrency.max_workers {
                let next_idx = queue.iter().position(|job| {
                    !is_io_bound_job(job) || active_io < concurrency.max_io_workers
                });
                let Some(idx) = next_idx else {
                    break;
                };

                let job = queue.remove(idx).expect("index came from queue.iter()");
                for warning in &job.warnings {
                    let _ = events
                        .send(BatchEvent::Warning {
                            job_id: Some(job.job_id),
                            message: warning.clone(),
                        })
                        .await;
                }

                let is_ffmpeg = uses_ffmpeg(&job.action);
                let is_io = is_io_bound_job(&job);
                let thread_budget = if is_ffmpeg {
                    let remaining = active_ffmpeg + queued_ffmpeg;
                    let budget = self.config.thread_budget_policy.resolve_with_cap(
                        concurrency.logical_cores,
                        self.config.jobs,
                        remaining,
                    );
                    active_ffmpeg += 1;
                    queued_ffmpeg = queued_ffmpeg.saturating_sub(1);
                    budget
                } else {
                    ThreadBudget::Unbounded
                };

                active_total += 1;
                if is_io {
                    active_io += 1;
                }

                let meta = ActiveTaskMeta {
                    job_id: job.job_id,
                    source: job.source.clone(),
                    destination: job.destination.clone(),
                    is_ffmpeg,
                    is_io,
                };
                let engine = Arc::clone(&self.engine);
                let task_cancel = cancel.clone();
                let task_events = events.clone();
                let options = JobExecutionOptions { thread_budget };

                let abort_handle = join_set.spawn(async move {
                    let result = engine
                        .execute_job_with_options(&job, None, options, task_cancel, task_events)
                        .await;
                    WorkerDone {
                        job,
                        is_ffmpeg,
                        is_io,
                        result,
                    }
                });
                active_tasks.insert(abort_handle.id(), meta);
            }

            if join_set.is_empty() {
                break;
            }

            // Always await in-flight tasks even after cancellation so every worker finishes
            // killing its `ffmpeg` child and deleting `.tmp` files before returning.
            let Some(first_res) = join_set.join_next().await else {
                break;
            };

            // Drain any additional tasks that already completed before computing the next
            // Tail Optimization `remaining` count so burst completions expose idle cores immediately.
            let mut completed_batch = vec![first_res];
            while let Some(ready_res) = join_set.try_join_next() {
                completed_batch.push(ready_res);
            }

            for join_res in completed_batch {
                match join_res {
                    Ok(done) => {
                        active_tasks.retain(|_, meta| meta.job_id != done.job.job_id);
                        active_total = active_total.saturating_sub(1);
                        if done.is_ffmpeg {
                            active_ffmpeg = active_ffmpeg.saturating_sub(1);
                        }
                        if done.is_io {
                            active_io = active_io.saturating_sub(1);
                        }

                        match done.result {
                            Ok(outcome) => {
                                match done.job.action {
                                    PlannedAction::Convert(_) => summary.converted += 1,
                                    PlannedAction::StreamCopyFile
                                    | PlannedAction::StreamCopyRemux(_) => {
                                        summary.stream_copied += 1
                                    }
                                    PlannedAction::SkipExisting | PlannedAction::SkipUpToDate => {
                                        summary.skipped += 1
                                    }
                                    _ => {}
                                }
                                summary.input_bytes = summary
                                    .input_bytes
                                    .saturating_add(done.job.probe.file_size_bytes);
                                summary.output_bytes = summary
                                    .output_bytes
                                    .saturating_add(outcome.output_bytes.unwrap_or(0));
                            }
                            Err(EngineError::Cancelled { .. }) => {}
                            Err(err) => {
                                summary.failed += 1;
                                let error = err.to_string();
                                let _ = events
                                    .send(BatchEvent::JobFailed {
                                        job_id: done.job.job_id,
                                        error: error.clone(),
                                    })
                                    .await;
                                failures.push(JobFailure {
                                    job_id: done.job.job_id,
                                    source: done.job.source,
                                    destination: Some(done.job.destination),
                                    error,
                                });
                            }
                        }
                    }
                    Err(join_err) => {
                        if let Some(meta) = active_tasks.remove(&join_err.id()) {
                            active_total = active_total.saturating_sub(1);
                            if meta.is_ffmpeg {
                                active_ffmpeg = active_ffmpeg.saturating_sub(1);
                            }
                            if meta.is_io {
                                active_io = active_io.saturating_sub(1);
                            }
                            summary.failed += 1;
                            let error = format!("worker task panicked: {join_err}");
                            let _ = events
                                .send(BatchEvent::JobFailed {
                                    job_id: meta.job_id,
                                    error: error.clone(),
                                })
                                .await;
                            failures.push(JobFailure {
                                job_id: meta.job_id,
                                source: meta.source,
                                destination: Some(meta.destination),
                                error,
                            });
                        } else {
                            active_total = active_total.saturating_sub(1);
                            summary.failed += 1;
                        }
                    }
                }
            }
        }

        summary.elapsed_secs = started.elapsed().as_secs_f64();
        let cancelled = cancel.is_cancelled();

        let _ = events
            .send(BatchEvent::BatchFinished {
                summary: summary.clone(),
            })
            .await;

        BatchRunReport {
            summary,
            concurrency,
            cancelled,
            failures,
        }
    }
}

/// Probes `endpoints` concurrently with bounded parallelism (`max_concurrency`), preserving the
/// original input ordering and honoring cooperative [`CancellationToken`] shutdown.
///
/// Blocking header reads inside [`crate::LocalAudioProber`] execute on `tokio::task::spawn_blocking`,
/// never directly on `tokio` async worker threads.
pub async fn probe_endpoints(
    prober: Arc<dyn AudioProber>,
    endpoints: Vec<IoEndpoint>,
    max_concurrency: usize,
    cancel: CancellationToken,
) -> Vec<(IoEndpoint, Result<AudioProbe, ProbeError>)> {
    let limit = max_concurrency.max(1);
    let total = endpoints.len();
    if total == 0 {
        return Vec::new();
    }

    let mut pending: VecDeque<(usize, IoEndpoint)> = endpoints.into_iter().enumerate().collect();
    let mut slots: Vec<Option<(IoEndpoint, Result<AudioProbe, ProbeError>)>> =
        (0..total).map(|_| None).collect();
    let mut join_set: JoinSet<(usize, IoEndpoint, Result<AudioProbe, ProbeError>)> = JoinSet::new();
    let mut active_meta: HashMap<tokio::task::Id, (usize, IoEndpoint)> = HashMap::new();

    loop {
        while !cancel.is_cancelled() && join_set.len() < limit {
            let Some((idx, endpoint)) = pending.pop_front() else {
                break;
            };
            let prober = Arc::clone(&prober);
            let task_cancel = cancel.clone();
            let meta_endpoint = endpoint.clone();
            let handle = join_set.spawn(async move {
                let res = prober.probe_cancellable(&endpoint, task_cancel).await;
                (idx, endpoint, res)
            });
            active_meta.insert(handle.id(), (idx, meta_endpoint));
        }

        if join_set.is_empty() {
            break;
        }

        let Some(join_res) = join_set.join_next().await else {
            break;
        };

        match join_res {
            Ok((idx, endpoint, res)) => {
                active_meta.retain(|_, (i, _)| *i != idx);
                slots[idx] = Some((endpoint, res));
            }
            Err(join_err) => {
                if let Some((idx, endpoint)) = active_meta.remove(&join_err.id()) {
                    let err = ProbeError::Io {
                        endpoint: endpoint.clone(),
                        message: format!("probe task panicked: {join_err}"),
                    };
                    slots[idx] = Some((endpoint, Err(err)));
                }
            }
        }
    }

    slots.into_iter().flatten().collect()
}

#[cfg(test)]
#[path = "dispatcher_tests.rs"]
mod tests;
