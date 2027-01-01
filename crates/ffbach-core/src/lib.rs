//! Pure domain logic, boundary contracts, header/JSON parsers, and DSP planner for `ffbach`.
//!
//! This crate has zero dependencies on terminal UI, CLI parsing, async runtimes, or external
//! processes.

#![forbid(unsafe_code)]

pub mod audit;
pub mod contracts;
pub mod dsp;
pub mod estimate;
pub mod events;
pub mod explain;
pub mod loudnorm;
pub mod paths;
pub mod planner;
pub mod presets;
pub mod probe;

pub use audit::{
    Advisor, AdvisorThresholds, AuditErrorEntry, AuditFileEntry, AuditInput, AuditParseError,
    AuditReport, DeepAuditFiltergraph, InfoAnomalies, LoudnessSpread, ModalProfile, ModalSignature,
    Recommendation, RecommendationRule, RecommendationScope, RecommendationSeverity, SignalAlert,
    SignalMetrics, SilenceInterval, SilenceStats, build_deep_audit_filtergraph,
    combined_action_flags, compute_modal_profile, parse_deep_audit_stderr,
};

pub use contracts::{
    AudioProbe, BatchEvent, BatchPlan, BatchSummary, BitDepthMode, ChannelMode, ConflictPolicy,
    ConversionPlan, CoverArtInfo, DEFAULT_HIGHPASS_HZ, DEFAULT_LOUDNORM_LRA, DEFAULT_LOUDNORM_LUFS,
    DEFAULT_LOUDNORM_TP, DEFAULT_SILENCE_DURATION_SECS, DEFAULT_SILENCE_THRESHOLD_DB,
    DecisionCategory, DecisionNote, DestinationState, ExplicitFormatFlags, FileTimestamp,
    IoEndpoint, JobConfig, LoudnormConfig, LoudnormMode, PlanError, PlannedAction, PlannedJob,
    ProbeSource, RemuxPlan, SampleFormat, SilenceTrimConfig, TargetFormat, TimeRange,
};
pub use dsp::{
    AAC_VALID_SAMPLE_RATES, MAX_BITRATE_KBPS, MAX_HIGHPASS_HZ, MAX_LOUDNORM_LRA, MAX_LOUDNORM_LUFS,
    MAX_LOUDNORM_TP, MAX_SILENCE_DURATION_SECS, MAX_SILENCE_THRESHOLD_DB, MIN_BITRATE_KBPS,
    MIN_HIGHPASS_HZ, MIN_LOUDNORM_LRA, MIN_LOUDNORM_LUFS, MIN_LOUDNORM_TP,
    MIN_SILENCE_THRESHOLD_DB, MP3_VALID_SAMPLE_RATES, OPUS_VALID_SAMPLE_RATES, PlannedConversion,
    PlannerCapabilities, plan_conversion, resolve_job_config, validate_job_config,
};
pub use estimate::{
    BatchSizeEstimate, DiskSpaceReport, DiskSpaceStatus, EstimatedSize, JobSizeEstimate,
    VolumeDiskCheck, VolumeDiskDemand, VolumeSpaceInfo, estimate_action_size, estimate_batch_size,
    estimate_job_size, evaluate_disk_space,
};
pub use events::{
    EVENT_STREAM_SCHEMA_VERSION, EventPayload, EventRecord, format_batch_event_jsonl,
    parse_event_jsonl_line,
};
pub use explain::{DecisionGroup, ExplainActionKind, group_decision_notes};
pub use loudnorm::{
    LoudnormMeasurement, LoudnormParseError, LoudnormPass2Mode, LoudnormPass2Plan,
    build_loudnorm_pass1_filtergraph, parse_loudnorm_json, resolve_loudnorm_pass2_plan,
};
pub use paths::{
    CaseSensitivity, MAX_TEMP_STEM_CHARS, RECOGNIZED_AUDIO_EXTENSIONS, RECOGNIZED_VIDEO_EXTENSIONS,
    atomic_temp_path, endpoints_equivalent, is_ffbach_temp_filename, is_ffbach_temp_path,
    is_path_within, is_scannable_audio_path, is_scannable_media_path, is_scannable_video_path,
    normalize_endpoint_key, normalize_path_key, paths_equivalent, resolve_destination_path,
    sanitize_temp_stem,
};
pub use planner::{
    BatchInput, PlannedDecision, plan_action, plan_batch, validate_plan_capabilities,
    validate_preflight,
};
pub use presets::{
    JobOverrides, PORTABLE_AAC_FALLBACK_BITRATE_KBPS, PresetCatalog, PresetEntry, PresetError,
    PresetSource, PresetSpec, STARTER_PRESETS_TOML, builtin_presets, merge_preset_and_overrides,
    parse_presets_toml, resolve_preset_job_config, validate_preset_spec,
};
pub use probe::{ProbeParseError, parse_ffprobe_json, probe_native, scan_mp4_faststart};
