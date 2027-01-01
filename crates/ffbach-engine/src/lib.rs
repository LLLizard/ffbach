//! Async execution engine traits, orchestration, probing backends, and atomic I/O for `ffbach`.
//!
//! Blocking and CPU-bound I/O operations must always run on `tokio::task::spawn_blocking` or
//! `rayon`, never directly on `tokio` async worker threads.

pub mod atomic;
pub mod audit;
pub mod capabilities;
pub mod discovery;
pub mod disk;
pub mod dispatcher;
pub mod doctor;
pub mod engine;
pub mod info;
pub mod lifecycle;
pub mod presets;
pub mod prober;
pub mod progress;

use async_trait::async_trait;
use ffbach_core::{AudioProbe, BatchEvent, IoEndpoint, PlannedJob, TimeRange};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub use atomic::{
    RenameRetryConfig, copy_file_atomic, copy_file_atomic_cancellable, delete_source_if_distinct,
    inspect_destination_states, remove_file_best_effort, rename_atomic, rename_atomic_blocking,
    temp_path_for_job, write_bytes_atomic,
};
pub use audit::{
    AuditDebugLog, AuditDebugSink, AuditHooks, AuditOptions, AuditProgress, audit_endpoints,
    audit_endpoints_with_hooks, build_deep_audit_args,
};
pub use capabilities::{
    BinaryFingerprint, CAPABILITY_CACHE_SCHEMA_VERSION, CapabilityCacheEntry, CapabilityError,
    CapabilityLookup, DEFAULT_CAPABILITY_QUERY_TIMEOUT, FFMPEG_PATH_ENV, FFPROBE_PATH_ENV,
    FfmpegCapabilities, FfmpegCapabilityCache, default_cache_path, default_ffmpeg_binary,
    default_ffprobe_binary, derive_sibling_ffprobe,
};
pub use discovery::{
    DiscoveredInput, DiscoveryError, DiscoveryOptions, DiscoveryReport, DiscoveryStats,
    discover_inputs, discover_inputs_with_report, discover_local_inputs, parse_stdin_paths,
};
pub use disk::{
    DiskSpaceCheckOutcome, DiskSpaceError, check_batch_disk_space, check_batch_disk_space_with,
    probe_volume_space, probe_volume_space_blocking,
};
pub use dispatcher::{
    BatchDispatcher, BatchRunReport, DispatcherConfig, JobFailure, LOCAL_IO_CONCURRENCY_CAP,
    NETWORK_IO_CONCURRENCY_CAP, PreBatchFailure, ResolvedConcurrency, StorageHint, ThreadBudget,
    ThreadBudgetPolicy, WorkloadClass, classify_workload, compute_thread_budget,
    compute_thread_budget_with_cap, detect_logical_cores, is_io_bound_job, is_network_or_unc_path,
    probe_endpoints, resolve_concurrency, sort_jobs_lpt,
};
pub use doctor::{
    BinaryCheck, BinaryStatus, CacheCheck, CacheStatus, DoctorError, DoctorOptions, DoctorReport,
    EnvOverride, PresetsCheck, PresetsStatus, WritePermissionCheck, active_env_overrides,
    run_doctor, run_doctor_with_options,
};
pub use engine::{
    DebugLog, FfmpegAudioEngine, build_ffmpeg_args, build_ffmpeg_args_with_budget,
    build_loudnorm_pass1_args, build_loudnorm_pass1_args_with_budget, format_ffmpeg_command,
    format_ffmpeg_stderr,
};
pub use info::{
    InfoAnomalies, InfoErrorEntry, InfoFileEntry, InfoOptions, InfoReport, ModalProfile,
    ModalSignature, build_info_report, compute_modal_profile, inspect_endpoints,
};
pub use lifecycle::{
    ChildTreeGuard, JobObjectStatus, ProcessSupervisor, ShutdownController, ShutdownListenerGuard,
    ShutdownReason, TempFileGuard, is_process_alive, wait_for_shutdown_signal,
};
pub use presets::{
    LoadedPresetCatalog, PRESETS_PATH_ENV, PresetInitError, PresetLoadError, default_presets_path,
    init_presets_file, init_presets_file_at, load_preset_catalog, load_preset_catalog_from_path,
};
pub use prober::{DEFAULT_FFPROBE_TIMEOUT, LocalAudioProber};
pub use progress::{ProgressParser, ProgressSummary, ProgressUpdate, stream_ffmpeg_progress};

/// Errors returned by an [`AudioProber`] implementation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[non_exhaustive]
pub enum ProbeError {
    #[error("unsupported endpoint for this prober backend: {endpoint:?}")]
    UnsupportedEndpoint { endpoint: IoEndpoint },
    #[error("I/O error while probing {endpoint:?}: {message}")]
    Io {
        endpoint: IoEndpoint,
        message: String,
    },
    #[error("failed to parse audio headers for {endpoint:?}: {message}")]
    Parse {
        endpoint: IoEndpoint,
        message: String,
    },
    #[error("ffprobe fallback failed for {endpoint:?}: {message}")]
    FallbackFailed {
        endpoint: IoEndpoint,
        message: String,
    },
    #[error("probing cancelled for {endpoint:?}")]
    Cancelled { endpoint: IoEndpoint },
}

/// Errors returned by an [`AudioEngine`] implementation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[non_exhaustive]
pub enum EngineError {
    #[error("job {job_id} was cancelled")]
    Cancelled { job_id: u64 },
    #[error("unsupported endpoint for this engine backend: {endpoint:?}")]
    UnsupportedEndpoint { endpoint: IoEndpoint },
    #[error("unsupported feature for job {job_id}: {feature}")]
    UnsupportedFeature { job_id: u64, feature: String },
    #[error("I/O error during job {job_id}: {message}")]
    Io { job_id: u64, message: String },
    #[error("backend execution failed for job {job_id}: {message}")]
    ProcessFailed { job_id: u64, message: String },
}

/// Execution telemetry returned when an [`AudioEngine`] finishes a single [`PlannedJob`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobOutcome {
    pub job_id: u64,
    pub elapsed_secs: f64,
    pub output_bytes: Option<u64>,
}

/// Abstracts inspecting an [`IoEndpoint`] and returning its [`AudioProbe`].
///
/// Desktop implementations open local files as `Read + Seek` on `spawn_blocking`/`rayon` using
/// `ffbach-core` native parsers and fall back to `ffprobe` + `parse_ffprobe_json` when required.
#[async_trait]
pub trait AudioProber: Send + Sync {
    async fn probe(&self, endpoint: &IoEndpoint) -> Result<AudioProbe, ProbeError>;

    /// Probes `endpoint` while observing cooperative cancellation via `cancel`.
    ///
    /// Default implementation races [`Self::probe`] against `cancel.cancelled()`, keeping simple
    /// backends and test mocks concise and immediately cancellable.
    async fn probe_cancellable(
        &self,
        endpoint: &IoEndpoint,
        cancel: CancellationToken,
    ) -> Result<AudioProbe, ProbeError> {
        tokio::select! {
            biased;
            _ = cancel.cancelled() => Err(ProbeError::Cancelled {
                endpoint: endpoint.clone(),
            }),
            res = self.probe(endpoint) => res,
        }
    }
}

/// Runtime execution options supplied by [`BatchDispatcher`] per launched [`PlannedJob`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct JobExecutionOptions {
    /// Dynamic FFmpeg internal thread budget for Tail Optimization.
    pub thread_budget: ThreadBudget,
}

/// Abstracts executing a single [`PlannedJob`] with optional sample-accurate [`TimeRange`]
/// chunking, cooperative cancellation, and typed [`BatchEvent`] progress emission.
#[async_trait]
pub trait AudioEngine: Send + Sync {
    async fn execute_job(
        &self,
        job: &PlannedJob,
        time_range: Option<TimeRange>,
        cancel: CancellationToken,
        events: mpsc::Sender<BatchEvent>,
    ) -> Result<JobOutcome, EngineError>;

    /// Executes a single [`PlannedJob`] with dispatcher-supplied [`JobExecutionOptions`] (such as
    /// a dynamic Tail Optimization [`ThreadBudget`]).
    ///
    /// Default implementation ignores execution options and delegates to [`Self::execute_job`],
    /// keeping simple backends and test mocks concise and backward-compatible.
    async fn execute_job_with_options(
        &self,
        job: &PlannedJob,
        time_range: Option<TimeRange>,
        options: JobExecutionOptions,
        cancel: CancellationToken,
        events: mpsc::Sender<BatchEvent>,
    ) -> Result<JobOutcome, EngineError> {
        let _ = options;
        self.execute_job(job, time_range, cancel, events).await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ffbach_core::{PlannedAction, ProbeSource, SampleFormat};

    use super::*;

    struct MockProber;

    #[async_trait]
    impl AudioProber for MockProber {
        async fn probe(&self, _endpoint: &IoEndpoint) -> Result<AudioProbe, ProbeError> {
            Ok(AudioProbe {
                codec: "pcm_s16le".to_string(),
                is_lossy: false,
                container: "wav".to_string(),
                sample_rate: 44_100,
                channels: 2,
                channel_layout: Some("stereo".to_string()),
                sample_format: Some(SampleFormat::Int(16)),
                bitrate_bps: Some(1_411_200),
                duration_secs: Some(3.0),
                file_size_bytes: 529_244,
                has_video_track: false,
                cover_art: None,
                mp4_faststart: None,
                probe_source: ProbeSource::Native,
            })
        }
    }

    struct MockEngine;

    #[async_trait]
    impl AudioEngine for MockEngine {
        async fn execute_job(
            &self,
            job: &PlannedJob,
            time_range: Option<TimeRange>,
            cancel: CancellationToken,
            events: mpsc::Sender<BatchEvent>,
        ) -> Result<JobOutcome, EngineError> {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled { job_id: job.job_id });
            }

            let _ = events
                .send(BatchEvent::JobStarted {
                    job_id: job.job_id,
                    source: job.source.clone(),
                    destination: job.destination.clone(),
                })
                .await;

            let out_time = match time_range {
                Some(range) => range.start_sample as f64 / f64::from(job.probe.sample_rate),
                None => job.probe.duration_secs.unwrap_or(0.0),
            };

            let _ = events
                .send(BatchEvent::JobProgress {
                    job_id: job.job_id,
                    pass: 1,
                    out_time_secs: out_time,
                    speed: Some(10.0),
                })
                .await;

            Ok(JobOutcome {
                job_id: job.job_id,
                elapsed_secs: 0.05,
                output_bytes: Some(250_000),
            })
        }
    }

    #[tokio::test]
    async fn traits_are_dyn_compatible_and_mockable() {
        let prober: Arc<dyn AudioProber> = Arc::new(MockProber);
        let engine: Arc<dyn AudioEngine> = Arc::new(MockEngine);

        let src = IoEndpoint::local_path("input.wav");
        let dst = IoEndpoint::local_path("out/input.wav");
        let probe = prober.probe(&src).await.expect("mock probe must succeed");

        let job = PlannedJob {
            job_id: 7,
            source: src,
            destination: dst,
            probe,
            action: PlannedAction::StreamCopyFile,
            in_place: false,
            delete_source_after: false,
            estimated_weight: 3.0,
            warnings: vec![],
            decision_notes: vec![],
        };

        let (tx, mut rx) = mpsc::channel(8);
        let cancel = CancellationToken::new();
        let range = Some(TimeRange {
            start_sample: 44_100,
            end_sample: Some(88_200),
        });

        let outcome = engine
            .execute_job(&job, range, cancel.clone(), tx.clone())
            .await
            .expect("mock execute_job must succeed");
        assert_eq!(outcome.job_id, 7);
        assert_eq!(outcome.output_bytes, Some(250_000));

        assert!(matches!(
            rx.recv().await,
            Some(BatchEvent::JobStarted { job_id: 7, .. })
        ));
        assert!(matches!(
            rx.recv().await,
            Some(BatchEvent::JobProgress {
                job_id: 7,
                pass: 1,
                ..
            })
        ));

        cancel.cancel();
        let cancelled = engine.execute_job(&job, None, cancel, tx).await;
        assert_eq!(cancelled, Err(EngineError::Cancelled { job_id: 7 }));
    }

    fn assert_owned_and_serde<T>()
    where
        T: 'static + Clone + Send + Sync + Serialize + serde::de::DeserializeOwned,
    {
    }

    #[test]
    fn engine_boundary_types_are_owned_and_serde() {
        assert_owned_and_serde::<ProbeError>();
        assert_owned_and_serde::<EngineError>();
        assert_owned_and_serde::<JobOutcome>();
        assert_owned_and_serde::<WorkloadClass>();
        assert_owned_and_serde::<ResolvedConcurrency>();
        assert_owned_and_serde::<PreBatchFailure>();
        assert_owned_and_serde::<JobFailure>();
        assert_owned_and_serde::<BatchRunReport>();
        assert_owned_and_serde::<AuditDebugLog>();
        assert_owned_and_serde::<AuditOptions>();
        assert_owned_and_serde::<AuditProgress>();
        assert_owned_and_serde::<DiscoveredInput>();
        assert_owned_and_serde::<DiscoveryStats>();
        assert_owned_and_serde::<DiscoveryReport>();
        assert_owned_and_serde::<DiskSpaceError>();
        assert_owned_and_serde::<DiskSpaceCheckOutcome>();
    }

    #[test]
    fn engine_boundary_types_json_roundtrip() {
        use ffbach_core::BatchSummary;

        let probe_err = ProbeError::FallbackFailed {
            endpoint: IoEndpoint::local_path("broken.mkv"),
            message: "ffprobe timed out after 30s".to_string(),
        };
        let decoded_probe_err: ProbeError =
            serde_json::from_str(&serde_json::to_string(&probe_err).unwrap()).unwrap();
        assert_eq!(decoded_probe_err, probe_err);

        let engine_err = EngineError::UnsupportedFeature {
            job_id: 42,
            feature: "TimeRange slicing".to_string(),
        };
        let decoded_engine_err: EngineError =
            serde_json::from_str(&serde_json::to_string(&engine_err).unwrap()).unwrap();
        assert_eq!(decoded_engine_err, engine_err);

        let outcome = JobOutcome {
            job_id: 42,
            elapsed_secs: 1.25,
            output_bytes: Some(123_456),
        };
        let decoded_outcome: JobOutcome =
            serde_json::from_str(&serde_json::to_string(&outcome).unwrap()).unwrap();
        assert_eq!(decoded_outcome, outcome);

        let pre_failure = PreBatchFailure {
            source: IoEndpoint::local_path("bad.flac"),
            error: "corrupt header".to_string(),
        };
        let decoded_pre_failure: PreBatchFailure =
            serde_json::from_str(&serde_json::to_string(&pre_failure).unwrap()).unwrap();
        assert_eq!(decoded_pre_failure, pre_failure);

        let report = BatchRunReport {
            summary: BatchSummary {
                total: 2,
                converted: 1,
                stream_copied: 0,
                skipped: 0,
                failed: 1,
                elapsed_secs: 2.5,
                input_bytes: 200_000,
                output_bytes: 123_456,
            },
            concurrency: ResolvedConcurrency {
                max_workers: 4,
                max_io_workers: 4,
                logical_cores: 8,
                workload_class: WorkloadClass::CpuBound,
            },
            cancelled: false,
            failures: vec![JobFailure {
                job_id: 2,
                source: IoEndpoint::local_path("in/corrupt.wav"),
                destination: Some(IoEndpoint::local_path("out/corrupt.flac")),
                error: "unsupported feature for job 2: TimeRange slicing".to_string(),
            }],
        };
        let decoded_report: BatchRunReport =
            serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
        assert_eq!(decoded_report, report);
    }
}
