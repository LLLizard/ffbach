//! Pure, deterministic output size estimation (`EstimatedSize`) and pre-flight disk-space
//! evaluation over volume capacity snapshots supplied by `ffbach-engine`.

use serde::{Deserialize, Serialize};

use crate::contracts::{
    AudioProbe, ConversionPlan, PlannedAction, PlannedJob, RemuxPlan, SampleFormat,
};

/// Container/metadata header allowance for WAV files (standard 44-byte RIFF header).
const WAV_HEADER_BYTES: u64 = 44;
/// Upper-bound WAV header allowance (RF64 + INFO/bext chunks).
const WAV_MAX_HEADER_BYTES: u64 = 4_096;
/// Expected container/metadata framing overhead for compressed formats.
const COMPRESSED_EXPECTED_OVERHEAD_BYTES: u64 = 8_192;
/// Upper-bound container/seektable/metadata overhead for compressed formats.
const COMPRESSED_MAX_OVERHEAD_BYTES: u64 = 65_536;
/// Fallback allowance for preserved cover art when source bitrate is unknown.
const UNKNOWN_COVER_ALLOWANCE_CAP_BYTES: u64 = 512 * 1024;
/// Empirical average bitrate per channel for `libfdk_aac -vbr 5`.
const FDK_AAC_VBR5_BPS_PER_CHANNEL: u64 = 112_000;

/// Lower/expected/upper bound estimate (in bytes) for planned audio output.
///
/// Always maintains the ordering invariant `min_bytes <= expected_bytes <= max_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EstimatedSize {
    pub min_bytes: u64,
    pub expected_bytes: u64,
    pub max_bytes: u64,
}

impl EstimatedSize {
    /// Zero-byte output estimate (e.g. skipped jobs or empty batch).
    pub const ZERO: Self = Self {
        min_bytes: 0,
        expected_bytes: 0,
        max_bytes: 0,
    };

    /// Creates an exact estimate where `min_bytes == expected_bytes == max_bytes`.
    pub const fn exact(bytes: u64) -> Self {
        Self {
            min_bytes: bytes,
            expected_bytes: bytes,
            max_bytes: bytes,
        }
    }

    /// Creates an [`EstimatedSize`] normalizing bounds so `min_bytes <= expected_bytes <= max_bytes`.
    pub const fn from_bounds(min_bytes: u64, expected_bytes: u64, max_bytes: u64) -> Self {
        let expected = if expected_bytes < min_bytes {
            min_bytes
        } else {
            expected_bytes
        };
        let max = if max_bytes < expected {
            expected
        } else {
            max_bytes
        };
        Self {
            min_bytes,
            expected_bytes: expected,
            max_bytes: max,
        }
    }

    /// Returns `true` when all three bounds are zero.
    pub const fn is_zero(self) -> bool {
        self.min_bytes == 0 && self.expected_bytes == 0 && self.max_bytes == 0
    }

    /// Adds two estimates with saturating arithmetic, preserving `min <= expected <= max`.
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self::from_bounds(
            self.min_bytes.saturating_add(rhs.min_bytes),
            self.expected_bytes.saturating_add(rhs.expected_bytes),
            self.max_bytes.saturating_add(rhs.max_bytes),
        )
    }
}

/// Output size estimate for a single planned job, indicating whether a fallback heuristic was used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct JobSizeEstimate {
    pub size: EstimatedSize,
    /// `true` when `probe.duration_secs` was unavailable and estimation fell back to bitrate or
    /// source file size ratios.
    pub used_fallback: bool,
}

/// Aggregated output size estimate across a planned batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BatchSizeEstimate {
    pub total: EstimatedSize,
    /// Number of non-skipped jobs contributing output bytes.
    pub active_jobs: usize,
    /// Number of active jobs whose estimate used a fallback heuristic due to missing duration.
    pub fallback_jobs: usize,
}

/// Observed storage capacity of a destination filesystem volume, supplied by `ffbach-engine`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VolumeSpaceInfo {
    /// Stable OS-level volume identifier (e.g. Windows volume GUID / drive root, Unix `dev:<st_dev>`).
    pub volume_id: String,
    /// Human-readable mount point or volume root (e.g. `"C:\\"`, `"/mnt/audio"`).
    pub mount_point: String,
    /// Bytes available to the current non-privileged user on this volume.
    pub available_bytes: u64,
    /// Total capacity of the volume in bytes, if reported by the OS.
    pub total_bytes: Option<u64>,
}

/// Aggregated estimated output demand targeting a single storage volume.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VolumeDiskDemand {
    pub volume: VolumeSpaceInfo,
    pub estimated: EstimatedSize,
    pub job_count: usize,
    pub fallback_jobs: usize,
}

/// Pre-flight disk-space verdict for a volume or overall batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DiskSpaceStatus {
    /// Even the upper-bound estimate (`max_bytes`) fits within available volume capacity.
    #[default]
    Ok,
    /// Expected output fits, but worst-case `max_bytes` exceeds available volume capacity.
    Tight,
    /// Expected output exceeds available volume capacity (blocks by default unless overridden).
    Insufficient,
}

impl DiskSpaceStatus {
    const fn rank(self) -> u8 {
        match self {
            Self::Ok => 0,
            Self::Tight => 1,
            Self::Insufficient => 2,
        }
    }

    const fn worst(self, other: Self) -> Self {
        if other.rank() > self.rank() {
            other
        } else {
            self
        }
    }
}

/// Pre-flight disk-space check result for a single destination volume.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VolumeDiskCheck {
    pub volume: VolumeSpaceInfo,
    pub estimated: EstimatedSize,
    pub job_count: usize,
    pub fallback_jobs: usize,
    pub status: DiskSpaceStatus,
    /// Bytes by which `estimated.expected_bytes` exceeds `volume.available_bytes` (`0` if sufficient).
    pub shortfall_bytes: u64,
}

/// Pre-flight disk-space evaluation report across all destination volumes in a batch.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DiskSpaceReport {
    pub volumes: Vec<VolumeDiskCheck>,
    /// Worst status across all checked volumes.
    pub status: DiskSpaceStatus,
    /// Sum of estimated output bytes across all checked volumes.
    pub total_estimated: EstimatedSize,
}

impl DiskSpaceReport {
    /// Returns `true` when at least one destination volume lacks space for expected output.
    pub fn has_insufficient(&self) -> bool {
        self.status == DiskSpaceStatus::Insufficient
    }

    /// Returns `true` when at least one volume has tight worst-case headroom (`max_bytes > available`).
    pub fn has_tight(&self) -> bool {
        self.volumes
            .iter()
            .any(|v| v.status == DiskSpaceStatus::Tight)
    }

    /// Iterates over all volumes marked [`DiskSpaceStatus::Insufficient`].
    pub fn insufficient_volumes(&self) -> impl Iterator<Item = &VolumeDiskCheck> {
        self.volumes
            .iter()
            .filter(|v| v.status == DiskSpaceStatus::Insufficient)
    }

    /// Iterates over all volumes marked [`DiskSpaceStatus::Tight`].
    pub fn tight_volumes(&self) -> impl Iterator<Item = &VolumeDiskCheck> {
        self.volumes
            .iter()
            .filter(|v| v.status == DiskSpaceStatus::Tight)
    }
}

/// Estimates output size bounds for a single [`PlannedAction`] given source [`AudioProbe`].
pub fn estimate_action_size(probe: &AudioProbe, action: &PlannedAction) -> JobSizeEstimate {
    match action {
        PlannedAction::SkipExisting | PlannedAction::SkipUpToDate => JobSizeEstimate {
            size: EstimatedSize::ZERO,
            used_fallback: false,
        },
        PlannedAction::StreamCopyFile => JobSizeEstimate {
            size: EstimatedSize::exact(probe.file_size_bytes),
            used_fallback: false,
        },
        PlannedAction::StreamCopyRemux(remux) => estimate_remux_size(probe, remux),
        PlannedAction::Convert(conv) => estimate_conversion_size(probe, conv),
    }
}

/// Estimates output size bounds for a [`PlannedJob`].
pub fn estimate_job_size(job: &PlannedJob) -> JobSizeEstimate {
    estimate_action_size(&job.probe, &job.action)
}

/// Aggregates output size estimates across all jobs in a planned batch.
pub fn estimate_batch_size(jobs: &[PlannedJob]) -> BatchSizeEstimate {
    let mut total = EstimatedSize::ZERO;
    let mut active_jobs = 0usize;
    let mut fallback_jobs = 0usize;

    for job in jobs {
        if matches!(
            job.action,
            PlannedAction::SkipExisting | PlannedAction::SkipUpToDate
        ) {
            continue;
        }
        let est = estimate_job_size(job);
        total = total.saturating_add(est.size);
        active_jobs += 1;
        if est.used_fallback {
            fallback_jobs += 1;
        }
    }

    BatchSizeEstimate {
        total,
        active_jobs,
        fallback_jobs,
    }
}

/// Evaluates pure disk-space verdicts across one or more destination volumes.
pub fn evaluate_disk_space(demands: &[VolumeDiskDemand]) -> DiskSpaceReport {
    let mut volumes = Vec::with_capacity(demands.len());
    let mut overall_status = DiskSpaceStatus::Ok;
    let mut total_estimated = EstimatedSize::ZERO;

    for demand in demands {
        let est = EstimatedSize::from_bounds(
            demand.estimated.min_bytes,
            demand.estimated.expected_bytes,
            demand.estimated.max_bytes,
        );
        let avail = demand.volume.available_bytes;
        let (status, shortfall_bytes) = if est.is_zero() {
            (DiskSpaceStatus::Ok, 0)
        } else if est.expected_bytes > avail {
            (
                DiskSpaceStatus::Insufficient,
                est.expected_bytes.saturating_sub(avail),
            )
        } else if est.max_bytes > avail {
            (DiskSpaceStatus::Tight, 0)
        } else {
            (DiskSpaceStatus::Ok, 0)
        };

        overall_status = overall_status.worst(status);
        total_estimated = total_estimated.saturating_add(est);

        volumes.push(VolumeDiskCheck {
            volume: demand.volume.clone(),
            estimated: est,
            job_count: demand.job_count,
            fallback_jobs: demand.fallback_jobs,
            status,
            shortfall_bytes,
        });
    }

    DiskSpaceReport {
        volumes,
        status: overall_status,
        total_estimated,
    }
}

fn estimate_remux_size(probe: &AudioProbe, remux: &RemuxPlan) -> JobSizeEstimate {
    let file_size = probe.file_size_bytes;
    let container_max_overhead = (file_size / 20).saturating_add(COMPRESSED_MAX_OVERHEAD_BYTES);

    if probe.has_video_track {
        if let Some(dur) = valid_duration(probe.duration_secs)
            && let Some(bps) = probe.bitrate_bps.filter(|&b| b > 0)
        {
            let audio_bytes = saturating_ceil_u64(dur * (bps as f64) / 8.0).min(file_size);
            let min = scale_u64(audio_bytes, 0.80)
                .saturating_add(512)
                .min(file_size);
            let expected = audio_bytes
                .saturating_add(COMPRESSED_EXPECTED_OVERHEAD_BYTES)
                .min(file_size.saturating_add(COMPRESSED_EXPECTED_OVERHEAD_BYTES));
            let max = file_size.saturating_add(COMPRESSED_MAX_OVERHEAD_BYTES);
            return JobSizeEstimate {
                size: EstimatedSize::from_bounds(min, expected, max),
                used_fallback: false,
            };
        }

        let min = file_size / 10;
        let expected = file_size;
        let max = file_size.saturating_add(COMPRESSED_MAX_OVERHEAD_BYTES);
        return JobSizeEstimate {
            size: EstimatedSize::from_bounds(min, expected, max),
            used_fallback: true,
        };
    }

    let min = if remux.strip_cover && probe.cover_art.is_some() {
        file_size / 2
    } else {
        scale_u64(file_size, 0.90)
    };
    let expected = file_size;
    let max = file_size.saturating_add(container_max_overhead);

    JobSizeEstimate {
        size: EstimatedSize::from_bounds(min, expected, max),
        used_fallback: false,
    }
}

fn estimate_conversion_size(probe: &AudioProbe, conv: &ConversionPlan) -> JobSizeEstimate {
    let has_silence_trim = conv
        .filter_chain
        .iter()
        .any(|stage| stage.starts_with("silenceremove="));

    let duration_source = if let Some(dur) = valid_duration(probe.duration_secs) {
        Some((dur, false))
    } else if !probe.has_video_track
        && probe.file_size_bytes > 0
        && let Some(bps) = probe.bitrate_bps.filter(|&b| b > 0)
    {
        let inferred = (probe.file_size_bytes as f64) * 8.0 / (bps as f64);
        valid_duration(Some(inferred)).map(|d| (d, true))
    } else {
        None
    };

    let (mut size, used_fallback) = match duration_source {
        Some((dur, used_fallback)) => {
            let mut est = estimate_from_duration(dur, conv);
            let cover_allowance = preserved_cover_allowance(probe, conv);
            if cover_allowance > 0 {
                est = EstimatedSize::from_bounds(
                    est.min_bytes,
                    est.expected_bytes.saturating_add(cover_allowance),
                    est.max_bytes.saturating_add(cover_allowance),
                );
            }
            (est, used_fallback)
        }
        None => (estimate_fallback_from_file_size(probe, conv), true),
    };

    if has_silence_trim {
        size = EstimatedSize::from_bounds(size.min_bytes / 10, size.expected_bytes, size.max_bytes);
    }

    JobSizeEstimate {
        size,
        used_fallback,
    }
}

fn estimate_from_duration(duration_secs: f64, conv: &ConversionPlan) -> EstimatedSize {
    let encoder = conv.encoder.to_ascii_lowercase();
    let channels = u64::from(conv.channels.max(1));

    match encoder.as_str() {
        "pcm_s16le" | "pcm_s24le" | "pcm_f32le" => {
            let bps = sample_format_bytes(conv.sample_format);
            let raw_pcm =
                duration_secs * f64::from(conv.sample_rate) * (channels as f64) * (bps as f64);
            let min = saturating_ceil_u64(raw_pcm * 0.98).saturating_add(WAV_HEADER_BYTES);
            let expected = saturating_ceil_u64(raw_pcm).saturating_add(WAV_HEADER_BYTES);
            let max = saturating_ceil_u64(raw_pcm * 1.02).saturating_add(WAV_MAX_HEADER_BYTES);
            EstimatedSize::from_bounds(min, expected, max)
        }
        "flac" => {
            let bps = sample_format_bytes(conv.sample_format);
            let raw_pcm =
                duration_secs * f64::from(conv.sample_rate) * (channels as f64) * (bps as f64);
            let is_high_depth = matches!(conv.sample_format, Some(SampleFormat::Int(b)) if b > 16);
            let base_expected = if is_high_depth { 0.65 } else { 0.55 };
            let level_adj = match conv.compression.unwrap_or(8) {
                0..=2 => 0.08,
                3..=5 => 0.03,
                6..=8 => 0.0,
                _ => -0.02,
            };
            let min = saturating_ceil_u64(raw_pcm * 0.05).saturating_add(256);
            let expected = saturating_ceil_u64(raw_pcm * (base_expected + level_adj))
                .saturating_add(COMPRESSED_EXPECTED_OVERHEAD_BYTES);
            let max =
                saturating_ceil_u64(raw_pcm * 1.05).saturating_add(COMPRESSED_MAX_OVERHEAD_BYTES);
            EstimatedSize::from_bounds(min, expected, max)
        }
        "alac" => {
            let bps = sample_format_bytes(conv.sample_format);
            let raw_pcm =
                duration_secs * f64::from(conv.sample_rate) * (channels as f64) * (bps as f64);
            let is_high_depth = matches!(conv.sample_format, Some(SampleFormat::Int(b)) if b > 16);
            let base_expected = if is_high_depth { 0.70 } else { 0.60 };
            let level_adj = match conv.compression.unwrap_or(2) {
                0 => 0.08,
                1 => 0.03,
                _ => 0.0,
            };
            let min = saturating_ceil_u64(raw_pcm * 0.05).saturating_add(512);
            let expected = saturating_ceil_u64(raw_pcm * (base_expected + level_adj))
                .saturating_add(COMPRESSED_EXPECTED_OVERHEAD_BYTES);
            let max =
                saturating_ceil_u64(raw_pcm * 1.08).saturating_add(COMPRESSED_MAX_OVERHEAD_BYTES);
            EstimatedSize::from_bounds(min, expected, max)
        }
        "libopus" => {
            let bitrate_bps = conv.bitrate_bps.unwrap_or(128_000);
            let payload = duration_secs * (bitrate_bps as f64) / 8.0;
            let min = saturating_ceil_u64(payload * 0.15).saturating_add(512);
            let expected = saturating_ceil_u64(payload).saturating_add(4_096);
            let max =
                saturating_ceil_u64(payload * 1.35).saturating_add(COMPRESSED_MAX_OVERHEAD_BYTES);
            EstimatedSize::from_bounds(min, expected, max)
        }
        "libfdk_aac" if conv.bitrate_bps.is_none() => {
            // `-vbr 5` highest VBR quality without explicit CBR cap.
            let bitrate_bps = channels.saturating_mul(FDK_AAC_VBR5_BPS_PER_CHANNEL);
            let payload = duration_secs * (bitrate_bps as f64) / 8.0;
            let min = saturating_ceil_u64(payload * 0.20).saturating_add(1_024);
            let expected =
                saturating_ceil_u64(payload).saturating_add(COMPRESSED_EXPECTED_OVERHEAD_BYTES);
            let max =
                saturating_ceil_u64(payload * 1.45).saturating_add(COMPRESSED_MAX_OVERHEAD_BYTES);
            EstimatedSize::from_bounds(min, expected, max)
        }
        _ => {
            // CBR lossy encoders (`aac`, `libmp3lame`, `libfdk_aac` with explicit `-b:a`) or
            // any future bitrate-driven encoder.
            let bitrate_bps = conv.bitrate_bps.unwrap_or(256_000);
            let payload = duration_secs * (bitrate_bps as f64) / 8.0;
            let min = saturating_ceil_u64(payload * 0.75).saturating_add(512);
            let expected =
                saturating_ceil_u64(payload).saturating_add(COMPRESSED_EXPECTED_OVERHEAD_BYTES);
            let max =
                saturating_ceil_u64(payload * 1.25).saturating_add(COMPRESSED_MAX_OVERHEAD_BYTES);
            EstimatedSize::from_bounds(min, expected, max)
        }
    }
}

fn estimate_fallback_from_file_size(probe: &AudioProbe, conv: &ConversionPlan) -> EstimatedSize {
    let src = probe.file_size_bytes;
    if src == 0 {
        return EstimatedSize::ZERO;
    }

    let encoder = conv.encoder.to_ascii_lowercase();
    let target_is_wav = matches!(encoder.as_str(), "pcm_s16le" | "pcm_s24le" | "pcm_f32le");
    let target_is_lossless_compressed = matches!(encoder.as_str(), "flac" | "alac");
    let src_is_wav = probe.container.eq_ignore_ascii_case("wav");

    let (min_ratio, expected_ratio, max_ratio, max_overhead) = if target_is_wav {
        if probe.is_lossy {
            (2.0, 8.0, 15.0, WAV_MAX_HEADER_BYTES)
        } else if src_is_wav {
            (0.5, 1.0, 2.0, WAV_MAX_HEADER_BYTES)
        } else {
            (1.0, 1.8, 3.0, WAV_MAX_HEADER_BYTES)
        }
    } else if target_is_lossless_compressed {
        if probe.is_lossy {
            (1.5, 5.0, 10.0, COMPRESSED_MAX_OVERHEAD_BYTES)
        } else {
            (0.25, 0.70, 1.20, COMPRESSED_MAX_OVERHEAD_BYTES)
        }
    } else if probe.is_lossy {
        (0.40, 1.0, 2.0, COMPRESSED_MAX_OVERHEAD_BYTES)
    } else {
        (0.05, 0.20, 0.50, COMPRESSED_MAX_OVERHEAD_BYTES)
    };

    let min = scale_u64(src, min_ratio);
    let expected = scale_u64(src, expected_ratio);
    let max = scale_u64(src, max_ratio).saturating_add(max_overhead);
    EstimatedSize::from_bounds(min, expected, max)
}

fn preserved_cover_allowance(probe: &AudioProbe, conv: &ConversionPlan) -> u64 {
    if conv.strip_cover || conv.copy_cover_stream_index.is_none() || probe.cover_art.is_none() {
        return 0;
    }

    if let Some(dur) = valid_duration(probe.duration_secs)
        && let Some(bps) = probe.bitrate_bps.filter(|&b| b > 0)
    {
        let src_audio = saturating_ceil_u64(dur * (bps as f64) / 8.0);
        return probe.file_size_bytes.saturating_sub(src_audio);
    }

    probe.file_size_bytes.min(UNKNOWN_COVER_ALLOWANCE_CAP_BYTES)
}

fn sample_format_bytes(sf: Option<SampleFormat>) -> u64 {
    match sf {
        Some(SampleFormat::Int(bits)) | Some(SampleFormat::Float(bits)) => {
            u64::from(bits).div_ceil(8).max(1)
        }
        None => 2,
    }
}

fn valid_duration(dur: Option<f64>) -> Option<f64> {
    dur.filter(|d| d.is_finite() && *d > 0.0)
}

fn scale_u64(value: u64, factor: f64) -> u64 {
    saturating_ceil_u64((value as f64) * factor)
}

fn saturating_ceil_u64(value: f64) -> u64 {
    if !value.is_finite() || value <= 0.0 {
        return 0;
    }
    if value >= u64::MAX as f64 {
        return u64::MAX;
    }
    value.ceil() as u64
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use serde::de::DeserializeOwned;

    use super::*;
    use crate::contracts::{CoverArtInfo, IoEndpoint, ProbeSource};

    fn assert_boundary_contract<T>()
    where
        T: 'static + Clone + Send + Sync + Serialize + DeserializeOwned,
    {
    }

    fn base_probe(
        codec: &str,
        container: &str,
        is_lossy: bool,
        duration_secs: Option<f64>,
        bitrate_bps: Option<u64>,
        file_size_bytes: u64,
    ) -> AudioProbe {
        AudioProbe {
            codec: codec.to_string(),
            is_lossy,
            container: container.to_string(),
            sample_rate: 48_000,
            channels: 2,
            channel_layout: Some("stereo".to_string()),
            sample_format: (!is_lossy).then_some(SampleFormat::Int(16)),
            bitrate_bps,
            duration_secs,
            file_size_bytes,
            has_video_track: false,
            cover_art: None,
            mp4_faststart: None,
            probe_source: ProbeSource::Native,
        }
    }

    fn conv_plan(
        encoder: &str,
        container: &str,
        sample_rate: u32,
        channels: u16,
        sample_format: Option<SampleFormat>,
        bitrate_bps: Option<u64>,
        compression: Option<u8>,
    ) -> ConversionPlan {
        ConversionPlan {
            encoder: encoder.to_string(),
            container: container.to_string(),
            sample_rate,
            channels,
            sample_format,
            bitrate_bps,
            compression,
            filter_chain: vec![],
            codec_args: vec![],
            strip_cover: true,
            copy_cover_stream_index: None,
            two_pass_loudnorm: false,
        }
    }

    fn make_job(job_id: u64, probe: AudioProbe, action: PlannedAction) -> PlannedJob {
        PlannedJob {
            job_id,
            source: IoEndpoint::local_path(format!("in/t{job_id}.wav")),
            destination: IoEndpoint::local_path(format!("out/t{job_id}.flac")),
            probe,
            action,
            in_place: false,
            delete_source_after: false,
            estimated_weight: 10.0,
            warnings: vec![],
            decision_notes: vec![],
        }
    }

    #[test]
    fn estimate_contracts_are_owned_send_sync_serde() {
        assert_boundary_contract::<EstimatedSize>();
        assert_boundary_contract::<JobSizeEstimate>();
        assert_boundary_contract::<BatchSizeEstimate>();
        assert_boundary_contract::<VolumeSpaceInfo>();
        assert_boundary_contract::<VolumeDiskDemand>();
        assert_boundary_contract::<DiskSpaceStatus>();
        assert_boundary_contract::<VolumeDiskCheck>();
        assert_boundary_contract::<DiskSpaceReport>();

        let report = evaluate_disk_space(&[VolumeDiskDemand {
            volume: VolumeSpaceInfo {
                volume_id: "vol-1".to_string(),
                mount_point: "C:\\".to_string(),
                available_bytes: 500_000,
                total_bytes: Some(1_000_000),
            },
            estimated: EstimatedSize::from_bounds(400_000, 600_000, 900_000),
            job_count: 3,
            fallback_jobs: 1,
        }]);
        let json = serde_json::to_string(&report).expect("serialize DiskSpaceReport");
        let decoded: DiskSpaceReport =
            serde_json::from_str(&json).expect("deserialize DiskSpaceReport");
        assert_eq!(decoded, report);
    }

    #[test]
    fn estimate_wav_flac_alac_lossy_and_copy_invariants() {
        let probe_10s = base_probe(
            "pcm_s16le",
            "wav",
            false,
            Some(10.0),
            Some(1_536_000),
            1_920_044,
        );

        // 10s * 48kHz * 2ch * 2B = 1_920_000 bytes + 44 header
        let wav16 = estimate_action_size(
            &probe_10s,
            &PlannedAction::Convert(conv_plan(
                "pcm_s16le",
                "wav",
                48_000,
                2,
                Some(SampleFormat::Int(16)),
                None,
                None,
            )),
        );
        assert!(!wav16.used_fallback);
        assert_eq!(wav16.size.expected_bytes, 1_920_044);
        assert!(wav16.size.min_bytes <= wav16.size.expected_bytes);
        assert!(wav16.size.expected_bytes <= wav16.size.max_bytes);

        // 24-bit WAV is 1.5x larger than 16-bit WAV
        let wav24 = estimate_action_size(
            &probe_10s,
            &PlannedAction::Convert(conv_plan(
                "pcm_s24le",
                "wav",
                48_000,
                2,
                Some(SampleFormat::Int(24)),
                None,
                None,
            )),
        );
        assert_eq!(wav24.size.expected_bytes, 2_880_044);

        // 32-bit float WAV is 2x larger than 16-bit WAV
        let wav32f = estimate_action_size(
            &probe_10s,
            &PlannedAction::Convert(conv_plan(
                "pcm_f32le",
                "wav",
                48_000,
                2,
                Some(SampleFormat::Float(32)),
                None,
                None,
            )),
        );
        assert_eq!(wav32f.size.expected_bytes, 3_840_044);

        // FLAC c=8 vs c=0 (higher compression yields smaller expected output)
        let flac_c8 = estimate_action_size(
            &probe_10s,
            &PlannedAction::Convert(conv_plan(
                "flac",
                "flac",
                48_000,
                2,
                Some(SampleFormat::Int(16)),
                None,
                Some(8),
            )),
        );
        let flac_c0 = estimate_action_size(
            &probe_10s,
            &PlannedAction::Convert(conv_plan(
                "flac",
                "flac",
                48_000,
                2,
                Some(SampleFormat::Int(16)),
                None,
                Some(0),
            )),
        );
        assert!(flac_c8.size.expected_bytes < flac_c0.size.expected_bytes);
        assert!(flac_c8.size.expected_bytes < wav16.size.expected_bytes);
        assert!(flac_c8.size.min_bytes < flac_c8.size.expected_bytes);
        assert!(flac_c8.size.expected_bytes < flac_c8.size.max_bytes);

        // ALAC expected is slightly larger than FLAC at same bit depth
        let alac_c2 = estimate_action_size(
            &probe_10s,
            &PlannedAction::Convert(conv_plan(
                "alac",
                "m4a",
                48_000,
                2,
                Some(SampleFormat::Int(16)),
                None,
                Some(2),
            )),
        );
        assert!(alac_c2.size.expected_bytes > flac_c8.size.expected_bytes);
        assert!(alac_c2.size.min_bytes < alac_c2.size.expected_bytes);
        assert!(alac_c2.size.expected_bytes < alac_c2.size.max_bytes);

        // MP3 320 kbps CBR: 10s * 320_000 / 8 = 400_000 + overhead
        let mp3 = estimate_action_size(
            &probe_10s,
            &PlannedAction::Convert(conv_plan(
                "libmp3lame",
                "mp3",
                48_000,
                2,
                None,
                Some(320_000),
                None,
            )),
        );
        assert_eq!(mp3.size.expected_bytes, 408_192);
        assert!(mp3.size.min_bytes < mp3.size.expected_bytes);
        assert!(mp3.size.expected_bytes < mp3.size.max_bytes);

        // Opus 128 kbps VBR: 10s * 128_000 / 8 = 160_000 + overhead
        let opus = estimate_action_size(
            &probe_10s,
            &PlannedAction::Convert(conv_plan(
                "libopus",
                "opus",
                48_000,
                2,
                Some(SampleFormat::Float(32)),
                Some(128_000),
                None,
            )),
        );
        assert_eq!(opus.size.expected_bytes, 164_096);
        assert!(opus.size.min_bytes < opus.size.expected_bytes);
        assert!(opus.size.expected_bytes < opus.size.max_bytes);

        // libfdk_aac VBR 5 (bitrate_bps: None)
        let fdk_vbr = estimate_action_size(
            &probe_10s,
            &PlannedAction::Convert(conv_plan("libfdk_aac", "m4a", 48_000, 2, None, None, None)),
        );
        assert!(fdk_vbr.size.expected_bytes > 200_000);
        assert!(fdk_vbr.size.min_bytes < fdk_vbr.size.expected_bytes);
        assert!(fdk_vbr.size.expected_bytes < fdk_vbr.size.max_bytes);

        // Silence trimming lowers min_bytes while keeping expected/max conservative
        let mut trimmed_conv = conv_plan(
            "pcm_s16le",
            "wav",
            48_000,
            2,
            Some(SampleFormat::Int(16)),
            None,
            None,
        );
        trimmed_conv
            .filter_chain
            .push("silenceremove=start_periods=1:stop_periods=-1:stop_duration=0.5s".to_string());
        let trimmed = estimate_action_size(&probe_10s, &PlannedAction::Convert(trimmed_conv));
        assert!(trimmed.size.min_bytes < wav16.size.min_bytes);
        assert_eq!(trimmed.size.expected_bytes, wav16.size.expected_bytes);
        assert_eq!(trimmed.size.max_bytes, wav16.size.max_bytes);

        // Preserved cover art adds source non-audio excess to expected & max
        let mut probe_with_cover =
            base_probe("mp3", "mp3", true, Some(10.0), Some(128_000), 460_000);
        probe_with_cover.cover_art = Some(CoverArtInfo {
            stream_index: Some(1),
            codec: Some("mjpeg".to_string()),
        });
        let mut conv_keep_cover =
            conv_plan("libmp3lame", "mp3", 48_000, 2, None, Some(128_000), None);
        conv_keep_cover.strip_cover = false;
        conv_keep_cover.copy_cover_stream_index = Some(1);
        let with_cover =
            estimate_action_size(&probe_with_cover, &PlannedAction::Convert(conv_keep_cover));
        assert!(
            with_cover.size.expected_bytes >= 460_000,
            "expected preserved 300 KB cover art to be accounted for: {:?}",
            with_cover.size
        );

        // StreamCopyFile is exact
        let copy = estimate_action_size(&probe_10s, &PlannedAction::StreamCopyFile);
        assert_eq!(copy.size, EstimatedSize::exact(probe_10s.file_size_bytes));
        assert!(!copy.used_fallback);

        // StreamCopyRemux audio-only vs video-stripped
        let remux = estimate_action_size(
            &probe_10s,
            &PlannedAction::StreamCopyRemux(RemuxPlan {
                container: "m4a".to_string(),
                mp4_faststart: true,
                strip_cover: true,
                copy_cover_stream_index: None,
            }),
        );
        assert_eq!(remux.size.expected_bytes, probe_10s.file_size_bytes);
        assert!(remux.size.min_bytes <= remux.size.expected_bytes);
        assert!(remux.size.expected_bytes <= remux.size.max_bytes);

        let mut video_probe = base_probe("aac", "mp4", true, Some(60.0), Some(128_000), 50_000_000);
        video_probe.has_video_track = true;
        let remux_video = estimate_action_size(
            &video_probe,
            &PlannedAction::StreamCopyRemux(RemuxPlan {
                container: "m4a".to_string(),
                mp4_faststart: true,
                strip_cover: true,
                copy_cover_stream_index: None,
            }),
        );
        assert!(remux_video.size.expected_bytes < 2_000_000);
        assert!(remux_video.size.max_bytes >= video_probe.file_size_bytes);

        // Skips are strictly zero
        assert_eq!(
            estimate_action_size(&probe_10s, &PlannedAction::SkipExisting).size,
            EstimatedSize::ZERO
        );
        assert_eq!(
            estimate_action_size(&probe_10s, &PlannedAction::SkipUpToDate).size,
            EstimatedSize::ZERO
        );
    }

    #[test]
    fn estimate_fallback_when_duration_missing() {
        // 1. Missing duration, bitrate available -> infer duration, mark used_fallback = true
        let mp3_no_dur_with_br = base_probe("mp3", "mp3", true, None, Some(128_000), 160_000);
        let est_inferred = estimate_action_size(
            &mp3_no_dur_with_br,
            &PlannedAction::Convert(conv_plan(
                "pcm_s16le",
                "wav",
                48_000,
                2,
                Some(SampleFormat::Int(16)),
                None,
                None,
            )),
        );
        assert!(est_inferred.used_fallback);
        assert_eq!(est_inferred.size.expected_bytes, 1_920_044);

        // 2. Missing both duration and bitrate -> ratio fallback from file_size_bytes
        let mp3_no_dur_no_br = base_probe("mp3", "mp3", true, None, None, 200_000);
        let est_ratio = estimate_action_size(
            &mp3_no_dur_no_br,
            &PlannedAction::Convert(conv_plan(
                "pcm_s16le",
                "wav",
                48_000,
                2,
                Some(SampleFormat::Int(16)),
                None,
                None,
            )),
        );
        assert!(est_ratio.used_fallback);
        assert_eq!(est_ratio.size.expected_bytes, 1_600_000);
        assert!(est_ratio.size.min_bytes < est_ratio.size.expected_bytes);
        assert!(est_ratio.size.expected_bytes < est_ratio.size.max_bytes);

        // Batch aggregation counts active and fallback jobs accurately, ignoring skips
        let jobs = vec![
            make_job(1, mp3_no_dur_no_br, PlannedAction::StreamCopyFile),
            make_job(
                2,
                mp3_no_dur_with_br,
                PlannedAction::Convert(conv_plan(
                    "flac",
                    "flac",
                    48_000,
                    2,
                    Some(SampleFormat::Int(16)),
                    None,
                    Some(8),
                )),
            ),
            make_job(
                3,
                base_probe("wav", "wav", false, Some(5.0), None, 960_000),
                PlannedAction::SkipExisting,
            ),
        ];
        let batch = estimate_batch_size(&jobs);
        assert_eq!(batch.active_jobs, 2);
        assert_eq!(batch.fallback_jobs, 1);
        assert!(batch.total.expected_bytes > 200_000);
    }

    #[test]
    fn evaluate_disk_space_statuses_and_multi_volume() {
        // Empty demands -> Ok
        let empty = evaluate_disk_space(&[]);
        assert_eq!(empty.status, DiskSpaceStatus::Ok);
        assert!(!empty.has_insufficient());
        assert!(!empty.has_tight());

        let vol_ok = VolumeSpaceInfo {
            volume_id: "vol-c".to_string(),
            mount_point: "C:\\".to_string(),
            available_bytes: 10_000_000,
            total_bytes: Some(100_000_000),
        };
        let vol_tight = VolumeSpaceInfo {
            volume_id: "vol-d".to_string(),
            mount_point: "D:\\".to_string(),
            available_bytes: 700_000,
            total_bytes: Some(10_000_000),
        };
        let vol_full = VolumeSpaceInfo {
            volume_id: "vol-e".to_string(),
            mount_point: "E:\\".to_string(),
            available_bytes: 400_000,
            total_bytes: Some(10_000_000),
        };

        // Zero demand on a 0-byte volume is still Ok (nothing will be written)
        let zero_report = evaluate_disk_space(&[VolumeDiskDemand {
            volume: VolumeSpaceInfo {
                volume_id: "vol-z".to_string(),
                mount_point: "/mnt/ro".to_string(),
                available_bytes: 0,
                total_bytes: Some(1_000_000),
            },
            estimated: EstimatedSize::ZERO,
            job_count: 0,
            fallback_jobs: 0,
        }]);
        assert_eq!(zero_report.status, DiskSpaceStatus::Ok);

        // Tight only: expected (500k) <= avail (700k) < max (900k)
        let tight_report = evaluate_disk_space(&[
            VolumeDiskDemand {
                volume: vol_ok.clone(),
                estimated: EstimatedSize::from_bounds(100_000, 200_000, 300_000),
                job_count: 1,
                fallback_jobs: 0,
            },
            VolumeDiskDemand {
                volume: vol_tight.clone(),
                estimated: EstimatedSize::from_bounds(300_000, 500_000, 900_000),
                job_count: 2,
                fallback_jobs: 0,
            },
        ]);
        assert_eq!(tight_report.status, DiskSpaceStatus::Tight);
        assert!(!tight_report.has_insufficient());
        assert!(tight_report.has_tight());
        assert_eq!(tight_report.tight_volumes().count(), 1);
        assert_eq!(tight_report.volumes[1].shortfall_bytes, 0);

        // Multi-volume with Ok + Tight + Insufficient -> overall Insufficient with exact shortfall
        let mixed_report = evaluate_disk_space(&[
            VolumeDiskDemand {
                volume: vol_ok,
                estimated: EstimatedSize::from_bounds(100_000, 200_000, 300_000),
                job_count: 1,
                fallback_jobs: 0,
            },
            VolumeDiskDemand {
                volume: vol_tight,
                estimated: EstimatedSize::from_bounds(300_000, 500_000, 900_000),
                job_count: 2,
                fallback_jobs: 0,
            },
            VolumeDiskDemand {
                volume: vol_full,
                estimated: EstimatedSize::from_bounds(500_000, 650_000, 900_000),
                job_count: 3,
                fallback_jobs: 1,
            },
        ]);
        assert_eq!(mixed_report.status, DiskSpaceStatus::Insufficient);
        assert!(mixed_report.has_insufficient());
        assert!(mixed_report.has_tight());
        let insuff: Vec<_> = mixed_report.insufficient_volumes().collect();
        assert_eq!(insuff.len(), 1);
        assert_eq!(insuff[0].volume.mount_point, "E:\\");
        assert_eq!(insuff[0].shortfall_bytes, 250_000);
        assert_eq!(mixed_report.total_estimated.expected_bytes, 1_350_000);
    }

    proptest! {
        #[test]
        fn proptest_estimated_size_ordering_and_addition(
            dur in prop::option::of(0.0f64..100_000.0),
            rate in prop::sample::select(vec![8_000u32, 16_000, 44_100, 48_000, 96_000, 192_000]),
            ch in 1u16..=8u16,
            file_size in 0u64..10_000_000_000u64,
            bitrate in prop::option::of(12_000u64..512_000u64),
            encoder_idx in 0usize..8usize,
            is_lossy in any::<bool>(),
            has_trim in any::<bool>(),
        ) {
            let encoders = [
                ("pcm_s16le", "wav", Some(SampleFormat::Int(16))),
                ("pcm_s24le", "wav", Some(SampleFormat::Int(24))),
                ("pcm_f32le", "wav", Some(SampleFormat::Float(32))),
                ("flac", "flac", Some(SampleFormat::Int(24))),
                ("alac", "m4a", Some(SampleFormat::Int(16))),
                ("libmp3lame", "mp3", None),
                ("libopus", "opus", Some(SampleFormat::Float(32))),
                ("libfdk_aac", "m4a", None),
            ];
            let (enc, cont, sf) = encoders[encoder_idx];
            let probe = base_probe("src", "wav", is_lossy, dur, bitrate, file_size);
            let mut conv = conv_plan(enc, cont, rate, ch, sf, bitrate, Some(8));
            if has_trim {
                conv.filter_chain.push("silenceremove=start_periods=1".to_string());
            }
            let est = estimate_action_size(&probe, &PlannedAction::Convert(conv));
            prop_assert!(est.size.min_bytes <= est.size.expected_bytes);
            prop_assert!(est.size.expected_bytes <= est.size.max_bytes);

            let doubled = est.size.saturating_add(est.size);
            prop_assert!(doubled.min_bytes <= doubled.expected_bytes);
            prop_assert!(doubled.expected_bytes <= doubled.max_bytes);
        }
    }
}
