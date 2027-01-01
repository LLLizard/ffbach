//! Owned, Serde-serializable boundary contracts shared across `ffbach-core`, `ffbach-engine`,
//! `ffbach` (`crates/ffbach-cli`), and future frontends (e.g. Tauri 2 / UniFFI).

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::SystemTime;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Abstract source or destination endpoint for audio I/O.
///
/// Extensible to non-path backends such as Android SAF (`FileDescriptor` / `ContentUri`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum IoEndpoint {
    /// A standard local filesystem path.
    LocalPath(PathBuf),
}

impl IoEndpoint {
    /// Creates a [`IoEndpoint::LocalPath`] from any path-like value.
    pub fn local_path(path: impl Into<PathBuf>) -> Self {
        Self::LocalPath(path.into())
    }

    /// Returns the underlying local path if this endpoint is [`IoEndpoint::LocalPath`].
    pub fn as_local_path(&self) -> Option<&Path> {
        match self {
            Self::LocalPath(path) => Some(path.as_path()),
        }
    }
}

/// Bit depth and numeric representation of PCM or decoded audio samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SampleFormat {
    /// Signed or unsigned integer sample representation with the given bit width.
    Int(u8),
    /// IEEE floating-point sample representation with the given bit width (e.g. `32` or `64`).
    Float(u8),
}

/// Indicates which probing path produced an [`AudioProbe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ProbeSource {
    /// Parsed natively in Rust via `lofty` and RIFF/MP4 scanners over `Read + Seek`.
    Native,
    /// Decoded via `ffprobe` subprocess fallback and pure JSON parsing.
    FfprobeFallback,
}

/// Metadata describing an embedded cover art stream (`attached_pic`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoverArtInfo {
    /// Exact container stream index when known (used for selective `-map 0:<index>`).
    pub stream_index: Option<u32>,
    /// Image codec name (e.g. `"mjpeg"`, `"png"`).
    pub codec: Option<String>,
}

/// Technical audio metadata extracted from a source [`IoEndpoint`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioProbe {
    pub codec: String,
    pub is_lossy: bool,
    pub container: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub channel_layout: Option<String>,
    pub sample_format: Option<SampleFormat>,
    pub bitrate_bps: Option<u64>,
    pub duration_secs: Option<f64>,
    pub file_size_bytes: u64,
    /// `true` only when a real video track is present (never for cover art / `attached_pic`).
    pub has_video_track: bool,
    pub cover_art: Option<CoverArtInfo>,
    /// For MP4/M4A containers, `Some(true)` when `moov` precedes `mdat` (`+faststart`).
    pub mp4_faststart: Option<bool>,
    pub probe_source: ProbeSource,
}

/// Supported target audio formats/codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub enum TargetFormat {
    #[default]
    Wav,
    Flac,
    Alac,
    Aac,
    Mp3,
    Opus,
}

impl TargetFormat {
    /// Returns the lowercase CLI name for this target format (`wav`, `flac`, `alac`, `aac`, `mp3`,
    /// `opus`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Flac => "flac",
            Self::Alac => "alac",
            Self::Aac => "aac",
            Self::Mp3 => "mp3",
            Self::Opus => "opus",
        }
    }

    /// Returns the canonical output file extension (without leading dot).
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Flac => "flac",
            Self::Alac | Self::Aac => "m4a",
            Self::Mp3 => "mp3",
            Self::Opus => "opus",
        }
    }

    /// Returns `true` for lossless formats (`wav`, `flac`, `alac`).
    pub const fn is_lossless(self) -> bool {
        matches!(self, Self::Wav | Self::Flac | Self::Alac)
    }
}

impl fmt::Display for TargetFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Target bit-depth selection for lossless outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BitDepthMode {
    #[default]
    Auto,
    Bits16,
    Bits24,
    Float32,
}

/// Target channel routing or downmix policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ChannelMode {
    #[default]
    Keep,
    Mono,
    Stereo,
    Left,
    Right,
    SingleChannel(u16),
}

impl FromStr for ChannelMode {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("channel mode cannot be empty".to_string());
        }
        let lower = trimmed.to_ascii_lowercase();
        match lower.as_str() {
            "keep" => Ok(Self::Keep),
            "mono" => Ok(Self::Mono),
            "stereo" => Ok(Self::Stereo),
            "left" => Ok(Self::Left),
            "right" => Ok(Self::Right),
            _ => {
                if let Some(rest) = lower.strip_prefix("ch:") {
                    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
                        return Err(format!(
                            "invalid channel index in '{raw}'; expected non-negative integer like 'ch:0'"
                        ));
                    }
                    let idx = rest
                        .parse::<u16>()
                        .map_err(|_| format!("channel index out of range in '{raw}'"))?;
                    return Ok(Self::SingleChannel(idx));
                }
                Err(format!(
                    "invalid channel mode '{raw}'; expected keep, mono, stereo, left, right, or ch:<N>"
                ))
            }
        }
    }
}

/// Tracks which format-sensitive parameters were explicitly passed by the user (e.g. on CLI)
/// versus inherited from defaults or a `--preset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct ExplicitFormatFlags {
    pub bit_depth: bool,
    pub bitrate: bool,
    pub compression: bool,
    pub sample_rate: bool,
}

/// Behavior when a destination output file already exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ConflictPolicy {
    #[default]
    Skip,
    Overwrite,
    Update,
}

/// Signed Unix timestamp with nanosecond precision for pure `mtime` comparisons (`Owned + Serde`).
///
/// Uses floor-normalized `(secs, nanos)` where `nanos` is always in `0..1_000_000_000` added
/// toward positive infinity, preserving exact total ordering even for pre-1970 timestamps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FileTimestamp {
    /// Whole seconds relative to `1970-01-01T00:00:00Z` (negative for pre-1970 timestamps).
    pub secs: i64,
    /// Sub-second nanoseconds in `0..1_000_000_000`.
    pub nanos: u32,
}

impl FileTimestamp {
    /// Converts a [`SystemTime`] into a totally ordered, Serde-safe [`FileTimestamp`].
    pub fn from_system_time(time: SystemTime) -> Self {
        match time.duration_since(SystemTime::UNIX_EPOCH) {
            Ok(dur) => Self {
                secs: i64::try_from(dur.as_secs()).unwrap_or(i64::MAX),
                nanos: dur.subsec_nanos(),
            },
            Err(err) => {
                let dur = err.duration();
                let sub = dur.subsec_nanos();
                if sub == 0 {
                    let secs = i128::from(dur.as_secs()).saturating_neg();
                    Self {
                        secs: secs.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64,
                        nanos: 0,
                    }
                } else {
                    let secs = i128::from(dur.as_secs()).saturating_add(1).saturating_neg();
                    Self {
                        secs: secs.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64,
                        nanos: 1_000_000_000 - sub,
                    }
                }
            }
        }
    }
}

/// Pure snapshot of an existing destination endpoint's status, collected by the execution engine
/// before calling `plan_batch` for conflict resolution (`skip`, `-y/--overwrite`, `-u/--update`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DestinationState {
    /// Destination does not exist yet (or no existing-file check was supplied).
    #[default]
    Missing,
    /// Destination already exists as a regular file.
    Existing {
        /// Modification timestamp of the source file, if available.
        source_modified: Option<FileTimestamp>,
        /// Modification timestamp of the existing destination file, if available.
        destination_modified: Option<FileTimestamp>,
        /// `true` when source and destination resolve to the same physical file (e.g. via
        /// symlinks or platform path canonicalization).
        #[serde(default)]
        same_file: bool,
    },
}

impl DestinationState {
    /// Returns `true` when the destination already exists as a file.
    pub const fn exists(self) -> bool {
        matches!(self, Self::Existing { .. })
    }

    /// Returns `true` when source and destination refer to the same physical file.
    pub const fn is_same_file(self) -> bool {
        matches!(
            self,
            Self::Existing {
                same_file: true,
                ..
            }
        )
    }
}

/// Default 2-pole Butterworth high-pass cutoff frequency in Hz (`--highpass`).
pub const DEFAULT_HIGHPASS_HZ: f64 = 80.0;

/// Default silence detection threshold in dB (`--silence-threshold`).
pub const DEFAULT_SILENCE_THRESHOLD_DB: f64 = -50.0;

/// Default minimum silence duration in seconds (`--silence-duration`).
pub const DEFAULT_SILENCE_DURATION_SECS: f64 = 0.5;

/// Default EBU R128 integrated loudness target in LUFS (`--lufs`).
pub const DEFAULT_LOUDNORM_LUFS: f64 = -16.0;

/// Default EBU R128 maximum true peak ceiling in dBTP (`--tp`).
pub const DEFAULT_LOUDNORM_TP: f64 = -1.5;

/// Default EBU R128 target loudness range in LU (`LRA`).
pub const DEFAULT_LOUDNORM_LRA: f64 = 11.0;

/// Streaming `silenceremove` configuration (`--trim-silence`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SilenceTrimConfig {
    /// Detection threshold in dB (finite, `<= 0.0`, default `-50.0`).
    pub threshold_db: f64,
    /// Minimum stop-silence duration in seconds (finite, `> 0.0`, default `0.5`).
    pub duration_secs: f64,
}

impl Default for SilenceTrimConfig {
    fn default() -> Self {
        Self {
            threshold_db: DEFAULT_SILENCE_THRESHOLD_DB,
            duration_secs: DEFAULT_SILENCE_DURATION_SECS,
        }
    }
}

/// Execution mode for EBU R128 loudness normalization (`af_loudnorm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub enum LoudnormMode {
    /// Fast 1-pass dynamic loudness normalization (`--loudnorm`).
    #[default]
    OnePass,
    /// Transparent 2-pass linear loudness normalization (`--loudnorm-linear`).
    TwoPassLinear,
}

/// EBU R128 loudness normalization parameters (`--loudnorm` / `--loudnorm-linear`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LoudnormConfig {
    pub mode: LoudnormMode,
    /// Integrated loudness target in LUFS (`-70.0..=-5.0`, default `-16.0`).
    pub target_lufs: f64,
    /// Maximum true peak ceiling in dBTP (`-9.0..=0.0`, default `-1.5`).
    pub target_tp: f64,
    /// Target loudness range in LU (`1.0..=50.0`, default `11.0`).
    pub target_lra: f64,
}

impl Default for LoudnormConfig {
    fn default() -> Self {
        Self::one_pass()
    }
}

impl LoudnormConfig {
    /// Creates a 1-pass dynamic loudnorm configuration with specification defaults
    /// (`-16 LUFS`, `-1.5 dBTP`, `LRA=11`).
    pub const fn one_pass() -> Self {
        Self {
            mode: LoudnormMode::OnePass,
            target_lufs: DEFAULT_LOUDNORM_LUFS,
            target_tp: DEFAULT_LOUDNORM_TP,
            target_lra: DEFAULT_LOUDNORM_LRA,
        }
    }

    /// Creates a 2-pass linear loudnorm configuration with specification defaults
    /// (`-16 LUFS`, `-1.5 dBTP`, `LRA=11`).
    pub const fn two_pass_linear() -> Self {
        Self {
            mode: LoudnormMode::TwoPassLinear,
            target_lufs: DEFAULT_LOUDNORM_LUFS,
            target_tp: DEFAULT_LOUDNORM_TP,
            target_lra: DEFAULT_LOUDNORM_LRA,
        }
    }
}

/// User-level conversion configuration passed from CLI or GUI frontends to the planner.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct JobConfig {
    pub format: TargetFormat,
    pub sample_rate: Option<u32>,
    pub bit_depth: BitDepthMode,
    pub channels: ChannelMode,
    pub bitrate_kbps: Option<u32>,
    /// Optional fallback CBR bitrate (in kbps) used only for native `aac` when `libfdk_aac` is
    /// unavailable and `bitrate_kbps` is unset (e.g. `portable` preset: `libfdk_aac` VBR 5 or
    /// `256k` native CBR).
    #[serde(default)]
    pub aac_fallback_bitrate_kbps: Option<u32>,
    pub compression: Option<u8>,
    #[serde(default)]
    pub highpass_hz: Option<f64>,
    #[serde(default)]
    pub trim_silence: Option<SilenceTrimConfig>,
    #[serde(default)]
    pub loudnorm: Option<LoudnormConfig>,
    pub force_reencode: bool,
    pub strip_cover: bool,
    pub in_place: bool,
    pub delete_source: bool,
    pub conflict_policy: ConflictPolicy,
    pub dry_run: bool,
}

impl JobConfig {
    /// Returns `true` when any optional DSP filter (`highpass`, `trim_silence`, or `loudnorm`)
    /// is enabled, disabling Stream Copy and triggering 16-bit lossless dithering.
    pub const fn has_optional_dsp(&self) -> bool {
        self.highpass_hz.is_some() || self.trim_silence.is_some() || self.loudnorm.is_some()
    }
}

/// Typed DSP and encoder execution plan for a full re-encode job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversionPlan {
    pub encoder: String,
    pub container: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub sample_format: Option<SampleFormat>,
    pub bitrate_bps: Option<u64>,
    pub compression: Option<u8>,
    pub filter_chain: Vec<String>,
    pub codec_args: Vec<String>,
    pub strip_cover: bool,
    pub copy_cover_stream_index: Option<u32>,
    pub two_pass_loudnorm: bool,
}

impl ConversionPlan {
    /// Returns the unified `-af` filtergraph string, or `None` if `filter_chain` is empty.
    pub fn audio_filtergraph(&self) -> Option<String> {
        if self.filter_chain.is_empty() {
            None
        } else {
            Some(self.filter_chain.join(","))
        }
    }
}

/// Typed remux plan when audio stream copy (`-c:a copy`) is safe without re-encoding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemuxPlan {
    pub container: String,
    pub mp4_faststart: bool,
    pub strip_cover: bool,
    pub copy_cover_stream_index: Option<u32>,
}

/// Exact action decided by the core planner for a single input file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum PlannedAction {
    Convert(ConversionPlan),
    StreamCopyFile,
    StreamCopyRemux(RemuxPlan),
    SkipExisting,
    SkipUpToDate,
}

/// Category of an automatic planner decision surfaced by `--explain` and boundary contracts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DecisionCategory {
    Action,
    BitDepth,
    Resampling,
    Dithering,
    Channels,
    Encoder,
    Dsp,
    CoverArt,
}

impl DecisionCategory {
    /// Returns a concise lowercase display label for this decision category.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Action => "action",
            Self::BitDepth => "bit depth",
            Self::Resampling => "resampling",
            Self::Dithering => "dithering",
            Self::Channels => "channels",
            Self::Encoder => "encoder",
            Self::Dsp => "dsp",
            Self::CoverArt => "cover art",
        }
    }
}

/// Structured rationale for a single automatic planner decision (`Owned + Serde`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DecisionNote {
    pub category: DecisionCategory,
    /// Concise decision outcome (e.g. `"24-bit (auto)"`, `"libsoxr (precision=28)"`, `"fs::copy"`).
    pub decision: String,
    /// Human-readable rationale explaining why this decision was made.
    pub reason: String,
}

impl DecisionNote {
    /// Creates a new [`DecisionNote`].
    pub fn new(
        category: DecisionCategory,
        decision: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            category,
            decision: decision.into(),
            reason: reason.into(),
        }
    }
}

/// Self-contained execution plan for a single batch item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedJob {
    pub job_id: u64,
    pub source: IoEndpoint,
    pub destination: IoEndpoint,
    pub probe: AudioProbe,
    pub action: PlannedAction,
    pub in_place: bool,
    pub delete_source_after: bool,
    /// Relative scheduling weight for LPT ordering and weighted ETA calculation.
    pub estimated_weight: f64,
    pub warnings: Vec<String>,
    /// Structured rationale notes explaining automatic planner decisions for this job.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub decision_notes: Vec<DecisionNote>,
}

/// Complete, pre-flight validated execution plan for a batch run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchPlan {
    pub jobs: Vec<PlannedJob>,
    pub warnings: Vec<String>,
}

/// Pre-flight validation or DSP planning error.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[non_exhaustive]
pub enum PlanError {
    #[error("output collision at {destination:?} from {} sources", sources.len())]
    OutputCollision {
        destination: IoEndpoint,
        sources: Vec<IoEndpoint>,
    },
    #[error("source equals destination without --in-place: {endpoint:?}")]
    SourceEqualsDestination { endpoint: IoEndpoint },
    #[error("invalid configuration: {reason}")]
    InvalidConfiguration { reason: String },
    #[error("unsupported combination: {reason}")]
    UnsupportedCombination { reason: String },
    #[error("missing required FFmpeg capability '{capability}': {reason}")]
    MissingCapability { capability: String, reason: String },
}

/// Aggregated end-of-batch telemetry.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct BatchSummary {
    pub total: usize,
    pub converted: usize,
    pub stream_copied: usize,
    pub skipped: usize,
    pub failed: usize,
    pub elapsed_secs: f64,
    pub input_bytes: u64,
    pub output_bytes: u64,
}

/// Typed progress and lifecycle events emitted by the execution engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum BatchEvent {
    BatchStarted {
        total_jobs: usize,
        total_weight: f64,
    },
    JobStarted {
        job_id: u64,
        source: IoEndpoint,
        destination: IoEndpoint,
    },
    JobProgress {
        job_id: u64,
        /// Pass number (`1` for single-pass or measurement pass, `2` for 2-pass linear loudnorm).
        pass: u8,
        out_time_secs: f64,
        speed: Option<f64>,
    },
    JobCompleted {
        job_id: u64,
        elapsed_secs: f64,
        output_bytes: Option<u64>,
    },
    JobSkipped {
        job_id: u64,
        reason: String,
    },
    JobFailed {
        job_id: u64,
        error: String,
    },
    Warning {
        job_id: Option<u64>,
        message: String,
    },
    BatchFinished {
        summary: BatchSummary,
    },
}

/// Sample-accurate time segment hook reserved for future intra-file parallel chunking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TimeRange {
    /// Inclusive starting sample offset.
    pub start_sample: u64,
    /// Exclusive ending sample offset (`None` means until end of stream).
    pub end_sample: Option<u64>,
}

#[cfg(test)]
mod tests {
    use serde::de::DeserializeOwned;

    use super::*;

    fn assert_boundary_contract<T>()
    where
        T: 'static + Clone + Send + Sync + Serialize + DeserializeOwned,
    {
    }

    #[test]
    fn contracts_are_owned_send_sync_serde() {
        assert_boundary_contract::<IoEndpoint>();
        assert_boundary_contract::<SampleFormat>();
        assert_boundary_contract::<ProbeSource>();
        assert_boundary_contract::<CoverArtInfo>();
        assert_boundary_contract::<AudioProbe>();
        assert_boundary_contract::<TargetFormat>();
        assert_boundary_contract::<BitDepthMode>();
        assert_boundary_contract::<ChannelMode>();
        assert_boundary_contract::<ExplicitFormatFlags>();
        assert_boundary_contract::<ConflictPolicy>();
        assert_boundary_contract::<FileTimestamp>();
        assert_boundary_contract::<DestinationState>();
        assert_boundary_contract::<SilenceTrimConfig>();
        assert_boundary_contract::<LoudnormMode>();
        assert_boundary_contract::<LoudnormConfig>();
        assert_boundary_contract::<JobConfig>();
        assert_boundary_contract::<ConversionPlan>();
        assert_boundary_contract::<RemuxPlan>();
        assert_boundary_contract::<PlannedAction>();
        assert_boundary_contract::<DecisionCategory>();
        assert_boundary_contract::<DecisionNote>();
        assert_boundary_contract::<PlannedJob>();
        assert_boundary_contract::<BatchPlan>();
        assert_boundary_contract::<PlanError>();
        assert_boundary_contract::<BatchSummary>();
        assert_boundary_contract::<BatchEvent>();
        assert_boundary_contract::<TimeRange>();
    }

    #[test]
    fn contracts_json_roundtrip() {
        let probe = AudioProbe {
            codec: "pcm_s24le".to_string(),
            is_lossy: false,
            container: "wav".to_string(),
            sample_rate: 96_000,
            channels: 2,
            channel_layout: Some("stereo".to_string()),
            sample_format: Some(SampleFormat::Int(24)),
            bitrate_bps: Some(4_608_000),
            duration_secs: Some(12.5),
            file_size_bytes: 7_200_044,
            has_video_track: false,
            cover_art: Some(CoverArtInfo {
                stream_index: Some(1),
                codec: Some("mjpeg".to_string()),
            }),
            mp4_faststart: None,
            probe_source: ProbeSource::Native,
        };

        let plan = BatchPlan {
            jobs: vec![PlannedJob {
                job_id: 1,
                source: IoEndpoint::local_path("in/track.wav"),
                destination: IoEndpoint::local_path("out/track.flac"),
                probe,
                action: PlannedAction::Convert(ConversionPlan {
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
                    codec_args: vec!["-bits_per_raw_sample".to_string(), "24".to_string()],
                    strip_cover: false,
                    copy_cover_stream_index: Some(1),
                    two_pass_loudnorm: false,
                }),
                in_place: false,
                delete_source_after: false,
                estimated_weight: 12.5,
                warnings: vec![],
                decision_notes: vec![DecisionNote::new(
                    DecisionCategory::BitDepth,
                    "24-bit (auto)",
                    "preserved 24-bit lossless source at 24-bit precision",
                )],
            }],
            warnings: vec![],
        };

        let encoded_plan = serde_json::to_string(&plan).expect("BatchPlan must serialize");
        let decoded_plan: BatchPlan =
            serde_json::from_str(&encoded_plan).expect("BatchPlan must deserialize");
        assert_eq!(decoded_plan, plan);

        // Backward-compatible deserialization when `decision_notes` is omitted from JSON.
        let mut legacy_value =
            serde_json::to_value(&plan.jobs[0]).expect("PlannedJob must convert to JSON value");
        legacy_value
            .as_object_mut()
            .expect("PlannedJob JSON must be an object")
            .remove("decision_notes");
        let legacy_job: PlannedJob = serde_json::from_value(legacy_value)
            .expect("legacy PlannedJob without decision_notes must deserialize");
        assert!(legacy_job.decision_notes.is_empty());

        let event = BatchEvent::JobProgress {
            job_id: 1,
            pass: 2,
            out_time_secs: 6.25,
            speed: Some(42.0),
        };
        let encoded_event = serde_json::to_string(&event).expect("BatchEvent must serialize");
        let decoded_event: BatchEvent =
            serde_json::from_str(&encoded_event).expect("BatchEvent must deserialize");
        assert_eq!(decoded_event, event);

        let err = PlanError::OutputCollision {
            destination: IoEndpoint::local_path("out/track.mp3"),
            sources: vec![
                IoEndpoint::local_path("Track.wav"),
                IoEndpoint::local_path("track.flac"),
            ],
        };
        let encoded_err = serde_json::to_string(&err).expect("PlanError must serialize");
        let decoded_err: PlanError =
            serde_json::from_str(&encoded_err).expect("PlanError must deserialize");
        assert_eq!(decoded_err, err);

        let range = TimeRange {
            start_sample: 48_000,
            end_sample: Some(96_000),
        };
        let encoded_range = serde_json::to_string(&range).expect("TimeRange must serialize");
        let decoded_range: TimeRange =
            serde_json::from_str(&encoded_range).expect("TimeRange must deserialize");
        assert_eq!(decoded_range, range);

        let cfg = JobConfig {
            highpass_hz: Some(DEFAULT_HIGHPASS_HZ),
            trim_silence: Some(SilenceTrimConfig::default()),
            loudnorm: Some(LoudnormConfig::two_pass_linear()),
            ..JobConfig::default()
        };
        assert!(cfg.has_optional_dsp());
        let encoded_cfg = serde_json::to_string(&cfg).expect("JobConfig must serialize");
        let decoded_cfg: JobConfig =
            serde_json::from_str(&encoded_cfg).expect("JobConfig must deserialize");
        assert_eq!(decoded_cfg, cfg);
    }

    #[test]
    fn channel_mode_from_str_valid_and_invalid() {
        assert_eq!("keep".parse::<ChannelMode>().unwrap(), ChannelMode::Keep);
        assert_eq!("MONO".parse::<ChannelMode>().unwrap(), ChannelMode::Mono);
        assert_eq!(
            " Stereo ".parse::<ChannelMode>().unwrap(),
            ChannelMode::Stereo
        );
        assert_eq!("left".parse::<ChannelMode>().unwrap(), ChannelMode::Left);
        assert_eq!("Right".parse::<ChannelMode>().unwrap(), ChannelMode::Right);
        assert_eq!(
            "ch:0".parse::<ChannelMode>().unwrap(),
            ChannelMode::SingleChannel(0)
        );
        assert_eq!(
            "CH:12".parse::<ChannelMode>().unwrap(),
            ChannelMode::SingleChannel(12)
        );

        for invalid in [
            "", "   ", "ch:", "ch:-1", "ch:+1", "ch:abc", "ch:99999", "quad",
        ] {
            assert!(
                invalid.parse::<ChannelMode>().is_err(),
                "expected '{invalid}' to be rejected"
            );
        }
    }

    #[test]
    fn file_timestamp_ordering_and_serde() {
        use std::time::Duration;

        let epoch = SystemTime::UNIX_EPOCH;
        let pre_1_2 = FileTimestamp::from_system_time(epoch - Duration::new(1, 200_000_000));
        let pre_1_0 = FileTimestamp::from_system_time(epoch - Duration::from_secs(1));
        let pre_0_2 = FileTimestamp::from_system_time(epoch - Duration::from_millis(200));
        let at_epoch = FileTimestamp::from_system_time(epoch);
        let post_0_2 = FileTimestamp::from_system_time(epoch + Duration::from_millis(200));
        let post_10 = FileTimestamp::from_system_time(epoch + Duration::from_secs(10));

        assert_eq!(
            pre_1_2,
            FileTimestamp {
                secs: -2,
                nanos: 800_000_000
            }
        );
        assert_eq!(pre_1_0, FileTimestamp { secs: -1, nanos: 0 });
        assert_eq!(
            pre_0_2,
            FileTimestamp {
                secs: -1,
                nanos: 800_000_000
            }
        );
        assert_eq!(at_epoch, FileTimestamp { secs: 0, nanos: 0 });

        assert!(pre_1_2 < pre_1_0);
        assert!(pre_1_0 < pre_0_2);
        assert!(pre_0_2 < at_epoch);
        assert!(at_epoch < post_0_2);
        assert!(post_0_2 < post_10);

        let state = DestinationState::Existing {
            source_modified: Some(post_10),
            destination_modified: Some(pre_1_2),
            same_file: false,
        };
        let encoded = serde_json::to_string(&state).expect("DestinationState must serialize");
        let decoded: DestinationState =
            serde_json::from_str(&encoded).expect("DestinationState must deserialize");
        assert_eq!(decoded, state);
        assert!(decoded.exists());
        assert!(!decoded.is_same_file());

        // Backward-compatible deserialization when `same_file` is omitted from JSON.
        let legacy_json =
            r#"{"Existing":{"source_modified":null,"destination_modified":{"secs":10,"nanos":0}}}"#;
        let legacy: DestinationState =
            serde_json::from_str(legacy_json).expect("legacy DestinationState must deserialize");
        assert_eq!(
            legacy,
            DestinationState::Existing {
                source_modified: None,
                destination_modified: Some(FileTimestamp { secs: 10, nanos: 0 }),
                same_file: false,
            }
        );
    }
}
