//! Pure deep-audit signal metrics, FFmpeg single-pass measurement parser, modal-anomaly
//! profiling, and deterministic advisory engine (`Advisor`).
//!
//! All types are `Owned + Serde` (`'static + Clone + Send + Sync + Serialize + Deserialize`) for
//! direct reuse across `ffbach` (`crates/ffbach-cli`), `ffbach-engine`, and future Tauri 2 /
//! UniFFI frontends.
//! The [`Advisor`] engine is strictly non-binding and advisory-only: it never mutates files or
//! auto-applies filters.

use std::collections::{HashMap, HashSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::contracts::{
    AudioProbe, DEFAULT_LOUDNORM_LRA, DEFAULT_LOUDNORM_LUFS, DEFAULT_LOUDNORM_TP,
    DEFAULT_SILENCE_DURATION_SECS, DEFAULT_SILENCE_THRESHOLD_DB, IoEndpoint, SampleFormat,
};
use crate::loudnorm::{LoudnormParseError, format_dsp_number, parse_loudnorm_json};

/// Canonical `(Codec + Bit + Channels + kHz)` signature used to determine the batch modal profile.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModalSignature {
    pub codec: String,
    pub sample_format: Option<SampleFormat>,
    pub channels: u16,
    pub sample_rate: u32,
}

impl ModalSignature {
    /// Extracts the canonical modal signature from an [`AudioProbe`].
    pub fn from_probe(probe: &AudioProbe) -> Self {
        Self {
            codec: probe.codec.to_ascii_lowercase(),
            sample_format: probe.sample_format,
            channels: probe.channels,
            sample_rate: probe.sample_rate,
        }
    }
}

/// Modal (majority) technical profile across a probed batch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModalProfile {
    pub signature: ModalSignature,
    /// Number of successfully probed files matching [`ModalProfile::signature`].
    pub count: usize,
    /// Total number of successfully probed files in the batch.
    pub total: usize,
}

/// Field-level deviation flags comparing a single file against the batch [`ModalProfile`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InfoAnomalies {
    pub codec: bool,
    pub sample_format: bool,
    pub channels: bool,
    pub sample_rate: bool,
}

impl InfoAnomalies {
    /// Compares `probe` against `modal`, returning all-`false` when `modal` is `None`.
    pub fn against_modal(probe: &AudioProbe, modal: Option<&ModalProfile>) -> Self {
        let Some(profile) = modal else {
            return Self::default();
        };
        let sig = ModalSignature::from_probe(probe);
        Self {
            codec: sig.codec != profile.signature.codec,
            sample_format: sig.sample_format != profile.signature.sample_format,
            channels: sig.channels != profile.signature.channels,
            sample_rate: sig.sample_rate != profile.signature.sample_rate,
        }
    }

    /// Returns `true` when at least one modal field deviates from the batch majority.
    pub const fn is_any(self) -> bool {
        self.codec || self.sample_format || self.channels || self.sample_rate
    }

    /// Returns the list of deviating field labels in canonical order
    /// (`codec`, `bit_depth`, `channels`, `sample_rate`).
    pub fn deviating_fields(self) -> Vec<&'static str> {
        let mut fields = Vec::with_capacity(4);
        if self.codec {
            fields.push("codec");
        }
        if self.sample_format {
            fields.push("bit_depth");
        }
        if self.channels {
            fields.push("channels");
        }
        if self.sample_rate {
            fields.push("sample_rate");
        }
        fields
    }
}

/// Computes the batch modal `(Codec + Bit + Channels + kHz)` combination from `probes`.
///
/// Rules:
/// - Empty slice -> `None`.
/// - Single file (`len == 1`) -> `Some` with `count = 1, total = 1` (0 anomalies).
/// - Two or more files (`len >= 2`) -> `Some` only when a **unique** signature achieves the
///   highest count and appears at least twice (`max_count >= 2`). Ties at the top or fully
///   heterogeneous batches (`max_count == 1`) return `None` to avoid arbitrary false-positive
///   anomaly highlights.
pub fn compute_modal_profile(probes: &[&AudioProbe]) -> Option<ModalProfile> {
    let total = probes.len();
    if total == 0 {
        return None;
    }
    if total == 1 {
        return Some(ModalProfile {
            signature: ModalSignature::from_probe(probes[0]),
            count: 1,
            total: 1,
        });
    }

    let mut counts: HashMap<ModalSignature, usize> = HashMap::new();
    for probe in probes {
        let sig = ModalSignature::from_probe(probe);
        *counts.entry(sig).or_insert(0) += 1;
    }

    let mut best_sig: Option<ModalSignature> = None;
    let mut best_count = 0usize;
    let mut tied = false;

    for (sig, count) in counts {
        if count > best_count {
            best_count = count;
            best_sig = Some(sig);
            tied = false;
        } else if count == best_count {
            tied = true;
        }
    }

    if best_count < 2 || tied {
        return None;
    }

    best_sig.map(|signature| ModalProfile {
        signature,
        count: best_count,
        total,
    })
}

/// Specification for the single-pass FFmpeg `-filter_complex` deep-audit measurement graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeepAuditFiltergraph {
    /// Complete `-filter_complex` graph string.
    pub filter_complex: String,
    /// Output pad labels to map into `-f null -` (e.g. `["[out_ln]", "[out_st]", "[out_diff]"]`).
    pub map_labels: Vec<String>,
    /// Whether the EBU R128 `loudnorm` branch is included.
    pub includes_loudnorm: bool,
    /// Whether the stereo L-R side-energy branch (`0.5*c0-0.5*c1`) is included.
    pub includes_stereo_diff: bool,
}

/// Builds the single-pass FFmpeg `-filter_complex` measurement graph for deep folder auditing.
///
/// Always selects `0:a:0` (ignoring embedded cover art / video tracks). For 2-channel inputs,
/// includes a side-channel difference branch (`pan=mono|c0=0.5*c0-0.5*c1,astats`) to measure
/// exact L/R similarity without extra decode passes.
pub fn build_deep_audit_filtergraph(channels: u16, has_loudnorm: bool) -> DeepAuditFiltergraph {
    let includes_stereo_diff = channels == 2;
    let ln_filter = format!(
        "loudnorm=I={}:TP={}:LRA={}:print_format=json",
        format_dsp_number(DEFAULT_LOUDNORM_LUFS),
        format_dsp_number(DEFAULT_LOUDNORM_TP),
        format_dsp_number(DEFAULT_LOUDNORM_LRA),
    );
    let st_filter = format!(
        "silencedetect=n={}dB:d={},astats=measure_perchannel=none:measure_overall=Peak_level+RMS_level+DC_offset+Flat_factor+Peak_count",
        format_dsp_number(DEFAULT_SILENCE_THRESHOLD_DB),
        format_dsp_number(DEFAULT_SILENCE_DURATION_SECS),
    );
    let diff_filter = "pan=mono|c0=0.5*c0-0.5*c1,astats=measure_perchannel=none:measure_overall=RMS_level+Peak_level";

    let (filter_complex, map_labels) = match (has_loudnorm, includes_stereo_diff) {
        (true, true) => (
            format!(
                "[0:a:0]asplit=3[a_ln][a_st][a_diff];\
                 [a_ln]{ln_filter}[out_ln];\
                 [a_st]{st_filter}[out_st];\
                 [a_diff]{diff_filter}[out_diff]"
            ),
            vec![
                "[out_ln]".to_string(),
                "[out_st]".to_string(),
                "[out_diff]".to_string(),
            ],
        ),
        (true, false) => (
            format!(
                "[0:a:0]asplit=2[a_ln][a_st];\
                 [a_ln]{ln_filter}[out_ln];\
                 [a_st]{st_filter}[out_st]"
            ),
            vec!["[out_ln]".to_string(), "[out_st]".to_string()],
        ),
        (false, true) => (
            format!(
                "[0:a:0]asplit=2[a_st][a_diff];\
                 [a_st]{st_filter}[out_st];\
                 [a_diff]{diff_filter}[out_diff]"
            ),
            vec!["[out_st]".to_string(), "[out_diff]".to_string()],
        ),
        (false, false) => (
            format!("[0:a:0]{st_filter}[out_st]"),
            vec!["[out_st]".to_string()],
        ),
    };

    DeepAuditFiltergraph {
        filter_complex,
        map_labels,
        includes_loudnorm: has_loudnorm,
        includes_stereo_diff,
    }
}

/// A single silence span detected by FFmpeg `silencedetect`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SilenceInterval {
    pub start_secs: f64,
    pub end_secs: f64,
    pub duration_secs: f64,
}

/// Aggregated silence measurements derived from `silencedetect`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SilenceStats {
    #[serde(default)]
    pub leading_secs: f64,
    #[serde(default)]
    pub trailing_secs: f64,
    #[serde(default)]
    pub total_secs: f64,
    #[serde(default)]
    pub silence_ratio: f64,
    #[serde(default)]
    pub long_silence_count: usize,
    #[serde(default)]
    pub intervals: Vec<SilenceInterval>,
}

/// Per-file signal measurements extracted from a single-pass FFmpeg audit.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SignalMetrics {
    /// Integrated loudness in LUFS (EBU R128 `loudnorm`).
    #[serde(default)]
    pub lufs: Option<f64>,
    /// Loudness range in LU (EBU R128 `loudnorm`).
    #[serde(default)]
    pub lra_lu: Option<f64>,
    /// Oversampled True Peak in dBTP (EBU R128 `loudnorm`).
    #[serde(default)]
    pub true_peak_dbtp: Option<f64>,
    /// Sample peak level in dBFS (`astats`).
    #[serde(default)]
    pub sample_peak_db: Option<f64>,
    /// Overall RMS level in dBFS (`astats`).
    #[serde(default)]
    pub rms_db: Option<f64>,
    /// Mean DC offset in normalized sample units `[-1.0, 1.0]` (`astats`).
    #[serde(default)]
    pub dc_offset: Option<f64>,
    /// Consecutive flat peak factor (`astats`).
    #[serde(default)]
    pub flat_factor: Option<f64>,
    /// Peak sample occurrence count reported by `astats`.
    #[serde(default)]
    pub peak_count: Option<u64>,
    /// Estimated clipped sample count (non-zero when digital full-scale clipping/overs are detected).
    #[serde(default)]
    pub clipped_samples_est: u64,
    /// `true` when digital clipping or >0 dBFS float overs are detected.
    #[serde(default)]
    pub is_clipping: bool,
    /// `true` when the signal appears digitally silent (`-inf` loudness/peak).
    #[serde(default)]
    pub is_silent: bool,
    /// Leading, trailing, and total silence statistics (`silencedetect`).
    #[serde(default)]
    pub silence: SilenceStats,
    /// Stereo L/R normalized similarity in `[-1.0, 1.0]` (`1.0` = identical dual-mono,
    /// `0.0` = uncorrelated, `-1.0` = phase-inverted). `None` for non-stereo or silent files.
    #[serde(default)]
    pub channel_similarity: Option<f64>,
    /// `true` when a non-silent stereo file has effectively identical L and R channels.
    #[serde(default)]
    pub is_dual_mono: Option<bool>,
}

/// Per-file signal health alert flags derived from [`SignalMetrics`] and [`AdvisorThresholds`].
///
/// Shares the exact same deterministic predicates used by [`Advisor::evaluate`], ensuring
/// UI/report badges and advisory recommendations never drift apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum SignalAlert {
    /// Signal is digitally silent (`is_silent == true` or `silence_ratio >= all_silent_ratio`).
    Silent,
    /// Digital clipping or `> 0 dBFS` float overs were detected.
    Clipping,
    /// True Peak exceeds [`AdvisorThresholds::true_peak_ceiling_dbtp`].
    HotTruePeak,
    /// Absolute DC offset meets or exceeds [`AdvisorThresholds::dc_offset_abs`].
    DcOffset,
    /// Non-silent file exceeds edge or total silence thresholds.
    ExcessiveSilence,
    /// Stereo channels are effectively identical dual-mono.
    DualMono,
}

impl SignalAlert {
    /// Returns the canonical short label for terminal/Markdown alert columns.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Silent => "silent",
            Self::Clipping => "clip",
            Self::HotTruePeak => "hot-tp",
            Self::DcOffset => "dc",
            Self::ExcessiveSilence => "silence",
            Self::DualMono => "dual-mono",
        }
    }
}

impl fmt::Display for SignalAlert {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl SignalMetrics {
    /// Returns `true` when the signal is digitally silent (`is_silent`) or its silence ratio meets
    /// or exceeds [`AdvisorThresholds::all_silent_ratio`].
    pub fn is_effectively_silent(&self, thresholds: AdvisorThresholds) -> bool {
        self.is_silent || self.silence.silence_ratio >= thresholds.all_silent_ratio
    }

    /// Returns `true` when a non-silent file exceeds [`AdvisorThresholds::true_peak_ceiling_dbtp`].
    pub fn has_hot_true_peak(&self, thresholds: AdvisorThresholds) -> bool {
        !self.is_silent
            && self
                .true_peak_dbtp
                .is_some_and(|tp| tp > thresholds.true_peak_ceiling_dbtp)
    }

    /// Returns `true` when a non-silent file meets or exceeds [`AdvisorThresholds::dc_offset_abs`].
    pub fn has_dc_offset(&self, thresholds: AdvisorThresholds) -> bool {
        !self.is_silent
            && self
                .dc_offset
                .is_some_and(|dc| dc.abs() >= thresholds.dc_offset_abs)
    }

    /// Returns `true` when a non-effectively-silent file exceeds edge or total silence thresholds.
    pub fn has_excessive_silence(&self, thresholds: AdvisorThresholds) -> bool {
        if self.is_effectively_silent(thresholds) {
            return false;
        }
        self.silence.leading_secs >= thresholds.edge_silence_secs
            || self.silence.trailing_secs >= thresholds.edge_silence_secs
            || self.silence.silence_ratio >= thresholds.silence_ratio
    }

    /// Classifies all active [`SignalAlert`] flags for this file in canonical display order.
    pub fn alert_flags(&self, thresholds: AdvisorThresholds) -> Vec<SignalAlert> {
        let mut flags = Vec::with_capacity(6);
        if self.is_effectively_silent(thresholds) {
            flags.push(SignalAlert::Silent);
        }
        if self.is_clipping {
            flags.push(SignalAlert::Clipping);
        }
        if self.has_hot_true_peak(thresholds) {
            flags.push(SignalAlert::HotTruePeak);
        }
        if self.has_dc_offset(thresholds) {
            flags.push(SignalAlert::DcOffset);
        }
        if self.has_excessive_silence(thresholds) {
            flags.push(SignalAlert::ExcessiveSilence);
        }
        if self.is_dual_mono == Some(true) {
            flags.push(SignalAlert::DualMono);
        }
        flags
    }

    /// Returns `true` when at least one [`SignalAlert`] triggers under `thresholds`.
    pub fn has_alerts(&self, thresholds: AdvisorThresholds) -> bool {
        self.is_effectively_silent(thresholds)
            || self.is_clipping
            || self.has_hot_true_peak(thresholds)
            || self.has_dc_offset(thresholds)
            || self.has_excessive_silence(thresholds)
            || self.is_dual_mono == Some(true)
    }
}

/// Pure parsing errors returned by [`parse_deep_audit_stderr`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[non_exhaustive]
pub enum AuditParseError {
    #[error("no deep-audit signal measurements (astats or loudnorm) found in ffmpeg stderr")]
    MissingMeasurements,
    #[error("invalid loudnorm measurement payload: {message}")]
    InvalidLoudnorm { message: String },
}

#[derive(Debug, Default)]
struct AstatsBlock {
    dc_offset: Option<f64>,
    has_dc_offset_line: bool,
    peak_db: Option<f64>,
    peak_is_neg_inf: bool,
    rms_db: Option<f64>,
    rms_is_neg_inf: bool,
    flat_factor: Option<f64>,
    has_flat_factor_line: bool,
    peak_count: Option<u64>,
    has_peak_count_line: bool,
}

impl AstatsBlock {
    fn is_main_candidate(&self) -> bool {
        self.has_dc_offset_line || self.has_flat_factor_line || self.has_peak_count_line
    }

    fn has_any_metric(&self) -> bool {
        self.has_dc_offset_line
            || self.has_flat_factor_line
            || self.has_peak_count_line
            || self.peak_db.is_some()
            || self.peak_is_neg_inf
            || self.rms_db.is_some()
            || self.rms_is_neg_inf
    }
}

fn parse_signed_float_or_inf(raw: &str) -> (Option<f64>, bool) {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    if matches!(lower.as_str(), "-inf" | "-infinity") {
        return (None, true);
    }
    if matches!(lower.as_str(), "inf" | "+inf" | "infinity" | "nan") {
        return (None, false);
    }
    match trimmed.parse::<f64>() {
        Ok(v) if v.is_finite() => (Some(v), false),
        Ok(v) if v.is_infinite() && v.is_sign_negative() => (None, true),
        _ => (None, false),
    }
}

/// Extracts `(instance_key, payload_after_bracket)` from an FFmpeg filter log line like
/// `[Parsed_astats_3 @ 0x...] Peak level dB: -12.34`.
fn split_parsed_filter_line<'a>(line: &'a str, prefix: &str) -> Option<(&'a str, &'a str)> {
    let trimmed = line.trim();
    if !trimmed.starts_with(prefix) {
        return None;
    }
    let close = trimmed.find(']')?;
    let header = &trimmed[1..close];
    let key = header.split_whitespace().next().unwrap_or(header);
    let payload = trimmed[close + 1..].trim();
    Some((key, payload))
}

fn parse_astats_blocks(stderr: &str) -> Vec<(String, AstatsBlock)> {
    let mut order: Vec<String> = Vec::new();
    let mut blocks: HashMap<String, AstatsBlock> = HashMap::new();

    for line in stderr.lines() {
        let Some((key, payload)) = split_parsed_filter_line(line, "[Parsed_astats_") else {
            continue;
        };
        if !blocks.contains_key(key) {
            order.push(key.to_string());
        }
        let block = blocks.entry(key.to_string()).or_default();

        if let Some(val) = payload.strip_prefix("DC offset:") {
            block.has_dc_offset_line = true;
            let (parsed, _) = parse_signed_float_or_inf(val);
            block.dc_offset = parsed;
        } else if let Some(val) = payload.strip_prefix("Peak level dB:") {
            let (parsed, neg_inf) = parse_signed_float_or_inf(val);
            block.peak_db = parsed;
            block.peak_is_neg_inf = neg_inf;
        } else if let Some(val) = payload.strip_prefix("RMS level dB:") {
            let (parsed, neg_inf) = parse_signed_float_or_inf(val);
            block.rms_db = parsed;
            block.rms_is_neg_inf = neg_inf;
        } else if let Some(val) = payload.strip_prefix("Flat factor:") {
            block.has_flat_factor_line = true;
            let (parsed, _) = parse_signed_float_or_inf(val);
            block.flat_factor = parsed;
        } else if let Some(val) = payload.strip_prefix("Peak count:") {
            block.has_peak_count_line = true;
            let (parsed, _) = parse_signed_float_or_inf(val);
            block.peak_count = parsed.map(|v| v.max(0.0).round() as u64);
        }
    }

    order
        .into_iter()
        .filter_map(|key| {
            let block = blocks.remove(&key)?;
            block.has_any_metric().then_some((key, block))
        })
        .collect()
}

/// Extracts `(instance_key, payload_after_bracket)` from a `silencedetect` log line across both
/// FFmpeg `<= 8.0` (`[silencedetect @ 0x...]`) and FFmpeg `>= 8.1` (`[Parsed_silencedetect_N @ 0x...]`).
fn split_silencedetect_line(line: &str) -> Option<(&str, &str)> {
    split_parsed_filter_line(line, "[Parsed_silencedetect_")
        .or_else(|| split_parsed_filter_line(line, "[silencedetect "))
        .or_else(|| split_parsed_filter_line(line, "[silencedetect@"))
        .or_else(|| split_parsed_filter_line(line, "[silencedetect]"))
}

fn parse_silencedetect_stats(
    stderr: &str,
    duration_secs: Option<f64>,
    is_silent: bool,
) -> SilenceStats {
    const LEADING_TOLERANCE_SECS: f64 = 0.05;
    const TRAILING_TOLERANCE_SECS: f64 = 0.15;
    const LONG_SILENCE_MIN_SECS: f64 = 1.0;

    let mut intervals: Vec<SilenceInterval> = Vec::new();
    let mut pending_start: Option<f64> = None;

    for line in stderr.lines() {
        let Some((_key, payload)) = split_silencedetect_line(line) else {
            continue;
        };

        if let Some(rest) = payload.strip_prefix("silence_start:") {
            let token = rest.split_whitespace().next().unwrap_or("");
            if let Ok(start) = token.parse::<f64>()
                && start.is_finite()
            {
                pending_start = Some(start.max(0.0));
            }
        } else if let Some(rest) = payload.strip_prefix("silence_end:") {
            let mut end_val: Option<f64> = None;
            let mut dur_val: Option<f64> = None;

            for segment in rest.split('|') {
                let seg = segment.trim();
                if let Some(d_str) = seg.strip_prefix("silence_duration:") {
                    if let Ok(d) = d_str.trim().parse::<f64>()
                        && d.is_finite()
                    {
                        dur_val = Some(d.max(0.0));
                    }
                } else if end_val.is_none() {
                    let token = seg.split_whitespace().next().unwrap_or("");
                    if let Ok(e) = token.parse::<f64>()
                        && e.is_finite()
                    {
                        end_val = Some(e.max(0.0));
                    }
                }
            }

            if let Some(end) = end_val {
                let start = match (pending_start.take(), dur_val) {
                    (Some(s), _) => s,
                    (None, Some(d)) => (end - d).max(0.0),
                    (None, None) => end,
                };
                let duration = dur_val.unwrap_or_else(|| (end - start).max(0.0));
                if duration > 0.0 {
                    intervals.push(SilenceInterval {
                        start_secs: start,
                        end_secs: end.max(start),
                        duration_secs: duration,
                    });
                }
            }
        }
    }

    // Handle trailing silence whose `silence_end` was not emitted before EOF.
    let valid_duration = duration_secs.filter(|d| d.is_finite() && *d > 0.0);
    if let (Some(start), Some(total_dur)) = (pending_start.take(), valid_duration)
        && total_dur > start
    {
        intervals.push(SilenceInterval {
            start_secs: start,
            end_secs: total_dur,
            duration_secs: total_dur - start,
        });
    }

    let leading_secs = intervals
        .first()
        .filter(|iv| iv.start_secs <= LEADING_TOLERANCE_SECS)
        .map_or(0.0, |iv| iv.duration_secs);

    let trailing_secs = match (intervals.last(), valid_duration) {
        (Some(last), Some(total_dur)) if last.end_secs + TRAILING_TOLERANCE_SECS >= total_dur => {
            last.duration_secs
        }
        _ => 0.0,
    };

    let raw_total: f64 = intervals.iter().map(|iv| iv.duration_secs).sum();
    let total_secs = match valid_duration {
        Some(total_dur) => raw_total.min(total_dur),
        None => raw_total,
    };

    let silence_ratio = match valid_duration {
        Some(total_dur) => {
            if is_silent && total_secs == 0.0 {
                1.0
            } else {
                (total_secs / total_dur).clamp(0.0, 1.0)
            }
        }
        None => {
            if is_silent {
                1.0
            } else {
                0.0
            }
        }
    };

    let long_silence_count = intervals
        .iter()
        .filter(|iv| iv.duration_secs >= LONG_SILENCE_MIN_SECS)
        .count();

    SilenceStats {
        leading_secs,
        trailing_secs,
        total_secs,
        silence_ratio,
        long_silence_count,
        intervals,
    }
}

/// Parses FFmpeg single-pass deep-audit `stderr` output (`loudnorm`, `astats`, `silencedetect`,
/// and optional stereo L-R diff `astats`) into structured [`SignalMetrics`].
///
/// Pure function with zero I/O or subprocess dependencies.
pub fn parse_deep_audit_stderr(
    stderr: &str,
    duration_secs: Option<f64>,
    channels: u16,
) -> Result<SignalMetrics, AuditParseError> {
    let loudnorm = match parse_loudnorm_json(stderr) {
        Ok(m) => Some(m),
        Err(LoudnormParseError::MissingJsonBlock) => None,
        Err(err) => {
            return Err(AuditParseError::InvalidLoudnorm {
                message: err.to_string(),
            });
        }
    };

    let astats_blocks = parse_astats_blocks(stderr);
    if loudnorm.is_none() && astats_blocks.is_empty() {
        return Err(AuditParseError::MissingMeasurements);
    }

    let main_idx = astats_blocks
        .iter()
        .position(|(_, block)| block.is_main_candidate())
        .or_else(|| (!astats_blocks.is_empty()).then_some(0));

    let main_block = main_idx.map(|idx| &astats_blocks[idx].1);
    let diff_block = if channels == 2 {
        astats_blocks
            .iter()
            .enumerate()
            .find(|(idx, _)| Some(*idx) != main_idx)
            .map(|(_, (_, block))| block)
    } else {
        None
    };

    let lufs = loudnorm.as_ref().and_then(|m| m.input_i);
    let lra_lu = loudnorm.as_ref().and_then(|m| m.input_lra);
    let true_peak_dbtp = loudnorm.as_ref().and_then(|m| m.input_tp);
    let ln_silent = loudnorm.as_ref().is_some_and(|m| m.input_is_silent);

    let sample_peak_db = main_block.and_then(|b| b.peak_db);
    let rms_db = main_block.and_then(|b| b.rms_db);
    let dc_offset = main_block.and_then(|b| b.dc_offset);
    let flat_factor = main_block.and_then(|b| b.flat_factor);
    let peak_count = main_block.and_then(|b| b.peak_count);

    let main_silent = main_block.is_some_and(|b| b.peak_is_neg_inf && b.rms_is_neg_inf);
    let is_silent = ln_silent
        || main_silent
        || (lufs.is_none() && sample_peak_db.is_none() && rms_db.is_none());

    // Digital clipping detection:
    // - Float overs (> 0.0 dBFS), OR
    // - Digital full-scale peaks (>= -0.05 dBFS) paired with flat-topped runs or >= 3 peak hits.
    let is_clipping = !is_silent
        && (sample_peak_db.is_some_and(|p| p > 0.0)
            || (sample_peak_db.is_some_and(|p| p >= -0.05)
                && (flat_factor.is_some_and(|f| f > 0.0) || peak_count.is_some_and(|c| c >= 3))));
    let clipped_samples_est = if is_clipping {
        peak_count.unwrap_or(1).max(1)
    } else {
        0
    };

    let silence = parse_silencedetect_stats(stderr, duration_secs, is_silent);

    // Exact normalized L/R correlation from side-channel energy:
    // overall_power = (E[L^2] + E[R^2]) / 2
    // side = 0.5*(L - R) => side_power = 0.5*overall_power - 0.5*E[L*R]
    // => r = E[L*R] / overall_power = 1 - 2 * (side_power / overall_power).
    let (channel_similarity, is_dual_mono) = if channels == 2 && !is_silent {
        match (rms_db, diff_block) {
            (Some(_overall_rms), Some(diff))
                if diff.rms_is_neg_inf || (diff.rms_db.is_none() && diff.peak_is_neg_inf) =>
            {
                (Some(1.0), Some(true))
            }
            (Some(overall_rms), Some(diff)) => match diff.rms_db {
                Some(side_rms) => {
                    let delta_db = side_rms - overall_rms;
                    let power_ratio = 10.0_f64.powf(delta_db / 10.0);
                    let similarity = (1.0 - 2.0 * power_ratio).clamp(-1.0, 1.0);
                    let dual_mono = similarity >= 0.995 && delta_db <= -30.0;
                    (Some(similarity), Some(dual_mono))
                }
                None => (None, None),
            },
            _ => (None, None),
        }
    } else {
        (None, None)
    };

    Ok(SignalMetrics {
        lufs,
        lra_lu,
        true_peak_dbtp,
        sample_peak_db,
        rms_db,
        dc_offset,
        flat_factor,
        peak_count,
        clipped_samples_est,
        is_clipping,
        is_silent,
        silence,
        channel_similarity,
        is_dual_mono,
    })
}

/// Scope of an advisory [`Recommendation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum RecommendationScope {
    Batch,
    File,
}

/// Severity / priority level of an advisory [`Recommendation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum RecommendationSeverity {
    Info,
    Warning,
    Action,
}

/// Stable rule identifier emitted by [`Advisor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum RecommendationRule {
    LoudnessSpread,
    TruePeakCeiling,
    DigitalClipping,
    DcOffset,
    ExcessiveSilence,
    SilentAudio,
    DualMono,
    ModalDeviation,
    MissingMp4Faststart,
    VideoTrackPresent,
    EmbeddedCoverArt,
}

/// Non-binding advisory recommendation emitted by [`Advisor`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Recommendation {
    pub rule: RecommendationRule,
    pub scope: RecommendationScope,
    pub severity: RecommendationSeverity,
    pub title: String,
    pub rationale: String,
    #[serde(default)]
    pub suggested_flags: Vec<String>,
    #[serde(default)]
    pub affected_files: Vec<IoEndpoint>,
}

/// Cross-folder loudness statistics across non-silent audited files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoudnessSpread {
    pub min_lufs: f64,
    pub max_lufs: f64,
    pub spread_lu: f64,
    pub mean_lufs: f64,
    pub measured_count: usize,
}

/// Successfully audited file entry in an [`AuditReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditFileEntry {
    pub endpoint: IoEndpoint,
    pub probe: AudioProbe,
    pub anomalies: InfoAnomalies,
    pub is_anomaly: bool,
    pub signal: SignalMetrics,
}

impl AuditFileEntry {
    /// Returns `true` when this file deviates from the batch modal profile or triggers any
    /// per-file [`SignalAlert`] under `thresholds`.
    pub fn has_alerts(&self, thresholds: AdvisorThresholds) -> bool {
        self.is_anomaly || self.signal.has_alerts(thresholds)
    }
}

/// Failure entry for a file that failed probing or deep signal measurement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditErrorEntry {
    pub endpoint: IoEndpoint,
    pub error: String,
}

/// Complete `Owned + Serde` deep folder audit report produced by [`Advisor::build_report`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditReport {
    pub total_files: usize,
    pub audited_files: usize,
    pub error_count: usize,
    pub anomaly_count: usize,
    pub elapsed_secs: f64,
    pub total_duration_secs: f64,
    pub total_size_bytes: u64,
    pub modal: Option<ModalProfile>,
    #[serde(default)]
    pub loudness_spread: Option<LoudnessSpread>,
    pub files: Vec<AuditFileEntry>,
    pub errors: Vec<AuditErrorEntry>,
    #[serde(default)]
    pub recommendations: Vec<Recommendation>,
    pub cancelled: bool,
}

impl AuditReport {
    /// Returns a non-binding, deduplicated list of CLI flags aggregated from all
    /// [`RecommendationSeverity::Action`] recommendations in canonical priority order.
    pub fn combined_action_flags(&self) -> Vec<String> {
        combined_action_flags(&self.recommendations)
    }
}

/// Aggregates and deduplicates suggested CLI flags from all [`RecommendationSeverity::Action`]
/// recommendations in canonical priority order.
///
/// Only `Action` recommendations are included (`Warning` and `Info` suggestions are excluded so
/// the combined preview reflects actionable signal/format remediation only). When the same flag
/// key appears multiple times (for example `--loudnorm-linear` from both loudness spread and
/// True Peak rules, or `-c mono` before `-c stereo`), the first occurrence wins so the resulting
/// flag list remains free of duplicate or conflicting options.
pub fn combined_action_flags(recommendations: &[Recommendation]) -> Vec<String> {
    let mut combined = Vec::new();
    let mut seen_keys = HashSet::<String>::new();

    for rec in recommendations {
        if rec.severity != RecommendationSeverity::Action {
            continue;
        }
        let flags = &rec.suggested_flags;
        let mut idx = 0;
        while idx < flags.len() {
            let token = &flags[idx];
            let takes_next_value =
                !token.contains('=') && flag_takes_separate_value(token) && idx + 1 < flags.len();
            let key = canonical_flag_key(token);
            if seen_keys.insert(key) {
                combined.push(token.clone());
                if takes_next_value {
                    combined.push(flags[idx + 1].clone());
                }
            }
            idx += if takes_next_value { 2 } else { 1 };
        }
    }

    combined
}

fn flag_takes_separate_value(flag: &str) -> bool {
    matches!(
        flag,
        "-f" | "--format"
            | "-r"
            | "--rate"
            | "--bits"
            | "-c"
            | "--channels"
            | "-b"
            | "--bitrate"
            | "--compression"
            | "--tp"
            | "--lufs"
            | "--silence-threshold"
            | "--silence-duration"
    )
}

fn canonical_flag_key(token: &str) -> String {
    let head = token.split_once('=').map_or(token, |(k, _)| k);
    match head {
        "-f" | "--format" => "--format".to_string(),
        "-r" | "--rate" => "--rate".to_string(),
        "-c" | "--channels" => "--channels".to_string(),
        "-b" | "--bitrate" => "--bitrate".to_string(),
        other => other.to_string(),
    }
}

/// Input record supplied to [`Advisor::build_report`] for each successfully audited file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditInput {
    pub endpoint: IoEndpoint,
    pub probe: AudioProbe,
    pub signal: SignalMetrics,
}

/// Configurable deterministic thresholds used by [`Advisor`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdvisorThresholds {
    /// Minimum batch loudness spread (max - min LUFS) triggering `--loudnorm-linear`.
    pub loudness_spread_lu: f64,
    /// True peak ceiling in dBTP above which `--loudnorm-linear` is recommended.
    pub true_peak_ceiling_dbtp: f64,
    /// Absolute normalized DC offset above which `--highpass` is recommended.
    pub dc_offset_abs: f64,
    /// Minimum leading or trailing silence duration (seconds) triggering `--trim-silence`.
    pub edge_silence_secs: f64,
    /// Minimum total silence ratio (`0.0..=1.0`) triggering `--trim-silence` on non-silent files.
    pub silence_ratio: f64,
    /// Silence ratio at or above which a file is considered effectively all-silent.
    pub all_silent_ratio: f64,
}

impl Default for AdvisorThresholds {
    fn default() -> Self {
        Self {
            loudness_spread_lu: 4.0,
            true_peak_ceiling_dbtp: -1.0,
            dc_offset_abs: 0.005,
            edge_silence_secs: 1.0,
            silence_ratio: 0.25,
            all_silent_ratio: 0.99,
        }
    }
}

/// Pure, deterministic, threshold-driven advisory engine.
///
/// Inspects batch-wide [`AudioProbe`] metadata and [`SignalMetrics`] to produce transparent,
/// non-binding [`Recommendation`] entries with suggested `ffbach` flags.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Advisor {
    pub thresholds: AdvisorThresholds,
}

impl Advisor {
    /// Creates an [`Advisor`] with default thresholds.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an [`Advisor`] with custom thresholds.
    pub const fn with_thresholds(thresholds: AdvisorThresholds) -> Self {
        Self { thresholds }
    }

    /// Computes batch modal anomalies, cross-folder loudness spread, and deterministic advisory
    /// recommendations, assembling the final [`AuditReport`].
    pub fn build_report(
        &self,
        inputs: Vec<AuditInput>,
        errors: Vec<AuditErrorEntry>,
        elapsed_secs: f64,
        cancelled: bool,
    ) -> AuditReport {
        let total_files = inputs.len() + errors.len();
        let probe_refs: Vec<&AudioProbe> = inputs.iter().map(|i| &i.probe).collect();
        let modal = compute_modal_profile(&probe_refs);

        let mut total_duration_secs = 0.0f64;
        let mut total_size_bytes = 0u64;
        let mut anomaly_count = 0usize;
        let mut files = Vec::with_capacity(inputs.len());

        for item in inputs {
            if let Some(dur) = item.probe.duration_secs
                && dur.is_finite()
                && dur > 0.0
            {
                total_duration_secs += dur;
            }
            total_size_bytes = total_size_bytes.saturating_add(item.probe.file_size_bytes);

            let anomalies = InfoAnomalies::against_modal(&item.probe, modal.as_ref());
            let is_anomaly = anomalies.is_any();
            if is_anomaly {
                anomaly_count += 1;
            }

            files.push(AuditFileEntry {
                endpoint: item.endpoint,
                probe: item.probe,
                anomalies,
                is_anomaly,
                signal: item.signal,
            });
        }

        let loudness_spread = compute_loudness_spread(&files);
        let recommendations = self.evaluate(&files, modal.as_ref(), loudness_spread.as_ref());

        AuditReport {
            total_files,
            audited_files: files.len(),
            error_count: errors.len(),
            anomaly_count,
            elapsed_secs,
            total_duration_secs,
            total_size_bytes,
            modal,
            loudness_spread,
            files,
            errors,
            recommendations,
            cancelled,
        }
    }

    /// Evaluates all deterministic rules in canonical priority order.
    pub fn evaluate(
        &self,
        files: &[AuditFileEntry],
        modal: Option<&ModalProfile>,
        loudness_spread: Option<&LoudnessSpread>,
    ) -> Vec<Recommendation> {
        let mut recs = Vec::new();
        let t = self.thresholds;

        // 1. Batch loudness spread -> --loudnorm-linear
        if let Some(spread) = loudness_spread
            && spread.measured_count >= 2
            && spread.spread_lu >= t.loudness_spread_lu
        {
            recs.push(Recommendation {
                rule: RecommendationRule::LoudnessSpread,
                scope: RecommendationScope::Batch,
                severity: RecommendationSeverity::Action,
                title: format!(
                    "Normalize inconsistent folder loudness ({:.1} LU spread)",
                    spread.spread_lu
                ),
                rationale: format!(
                    "Integrated loudness varies from {:.1} LUFS to {:.1} LUFS (mean {:.1} LUFS across {} file(s)), exceeding the {:.1} LU threshold.",
                    spread.min_lufs,
                    spread.max_lufs,
                    spread.mean_lufs,
                    spread.measured_count,
                    t.loudness_spread_lu
                ),
                suggested_flags: vec!["--loudnorm-linear".to_string()],
                affected_files: Vec::new(),
            });
        }

        // 2. True peak ceiling exceeded -> --loudnorm-linear --tp -1.5
        let hot_tp_files: Vec<(&AuditFileEntry, f64)> = files
            .iter()
            .filter_map(|f| {
                f.signal
                    .has_hot_true_peak(t)
                    .then(|| f.signal.true_peak_dbtp.map(|tp| (f, tp)))
                    .flatten()
            })
            .collect();
        if !hot_tp_files.is_empty() {
            let max_tp = hot_tp_files
                .iter()
                .map(|(_, tp)| *tp)
                .fold(f64::NEG_INFINITY, f64::max);
            recs.push(Recommendation {
                rule: RecommendationRule::TruePeakCeiling,
                scope: if hot_tp_files.len() == 1 {
                    RecommendationScope::File
                } else {
                    RecommendationScope::Batch
                },
                severity: RecommendationSeverity::Action,
                title: format!(
                    "Control inter-sample True Peaks (max {max_tp:+.2} dBTP > {:+.1} dBTP)",
                    t.true_peak_ceiling_dbtp
                ),
                rationale: format!(
                    "{} file(s) exceed the {:+.1} dBTP ceiling (highest {max_tp:+.2} dBTP), risking inter-sample clipping during lossy encoding or DAC playback.",
                    hot_tp_files.len(),
                    t.true_peak_ceiling_dbtp
                ),
                suggested_flags: vec![
                    "--loudnorm-linear".to_string(),
                    "--tp".to_string(),
                    "-1.5".to_string(),
                ],
                affected_files: hot_tp_files
                    .iter()
                    .map(|(f, _)| f.endpoint.clone())
                    .collect(),
            });
        }

        // 3. Digital clipping / overs detected -> warning + headroom advice
        let clipped_files: Vec<&AuditFileEntry> =
            files.iter().filter(|f| f.signal.is_clipping).collect();
        if !clipped_files.is_empty() {
            let total_clipped: u64 = clipped_files
                .iter()
                .map(|f| f.signal.clipped_samples_est)
                .sum();
            let has_float_overs = clipped_files
                .iter()
                .any(|f| f.signal.sample_peak_db.is_some_and(|p| p > 0.0));
            let suggested_flags = if has_float_overs {
                vec!["--loudnorm-linear".to_string()]
            } else {
                Vec::new()
            };
            recs.push(Recommendation {
                rule: RecommendationRule::DigitalClipping,
                scope: if clipped_files.len() == 1 {
                    RecommendationScope::File
                } else {
                    RecommendationScope::Batch
                },
                severity: RecommendationSeverity::Warning,
                title: format!(
                    "Digital clipping detected in {} file(s) (~{total_clipped} peak sample(s))",
                    clipped_files.len()
                ),
                rationale: if has_float_overs {
                    "Floating-point overs (> 0 dBFS) were detected; attenuating via `--loudnorm-linear` prevents hard clipping when converting to integer formats."
                        .to_string()
                } else {
                    "Full-scale flat-topped peaks (>= -0.05 dBFS) indicate hard clipping baked into the source audio; inspect source masters before delivery."
                        .to_string()
                },
                suggested_flags,
                affected_files: clipped_files
                    .iter()
                    .map(|f| f.endpoint.clone())
                    .collect(),
            });
        }

        // 4. DC offset -> --highpass
        let dc_files: Vec<(&AuditFileEntry, f64)> = files
            .iter()
            .filter_map(|f| {
                f.signal
                    .has_dc_offset(t)
                    .then(|| f.signal.dc_offset.map(|dc| (f, dc)))
                    .flatten()
            })
            .collect();
        if !dc_files.is_empty() {
            let max_dc = dc_files
                .iter()
                .map(|(_, dc)| dc.abs())
                .fold(0.0_f64, f64::max);
            recs.push(Recommendation {
                rule: RecommendationRule::DcOffset,
                scope: if dc_files.len() == 1 {
                    RecommendationScope::File
                } else {
                    RecommendationScope::Batch
                },
                severity: RecommendationSeverity::Action,
                title: format!(
                    "Remove DC offset in {} file(s) (max |DC| = {max_dc:.4})",
                    dc_files.len()
                ),
                rationale: format!(
                    "{} file(s) exhibit a DC bias >= {:.4} (peak {:.4}), which wastes headroom and can cause clicks; a 2-pole Butterworth high-pass removes DC and subsonic rumble.",
                    dc_files.len(),
                    t.dc_offset_abs,
                    max_dc
                ),
                suggested_flags: vec!["--highpass".to_string()],
                affected_files: dc_files.iter().map(|(f, _)| f.endpoint.clone()).collect(),
            });
        }

        // 5. All-silent files -> Warning (never suggest destructive trimming on silent files)
        let silent_files: Vec<&AuditFileEntry> = files
            .iter()
            .filter(|f| f.signal.is_effectively_silent(t))
            .collect();
        if !silent_files.is_empty() {
            recs.push(Recommendation {
                rule: RecommendationRule::SilentAudio,
                scope: if silent_files.len() == 1 {
                    RecommendationScope::File
                } else {
                    RecommendationScope::Batch
                },
                severity: RecommendationSeverity::Warning,
                title: format!(
                    "{} file(s) appear digitally silent",
                    silent_files.len()
                ),
                rationale: "Signal level is at or below digital silence (-inf dBFS or >= 99% silence); verify recordings before running `--trim-silence` or publishing."
                    .to_string(),
                suggested_flags: Vec::new(),
                affected_files: silent_files
                    .iter()
                    .map(|f| f.endpoint.clone())
                    .collect(),
            });
        }

        // 6. Excessive leading/trailing/total silence on non-silent files -> --trim-silence
        let trim_files: Vec<&AuditFileEntry> = files
            .iter()
            .filter(|f| f.signal.has_excessive_silence(t))
            .collect();
        if !trim_files.is_empty() {
            let max_ratio_pct = trim_files
                .iter()
                .map(|f| f.signal.silence.silence_ratio * 100.0)
                .fold(0.0_f64, f64::max);
            let max_edge = trim_files
                .iter()
                .map(|f| {
                    f.signal
                        .silence
                        .leading_secs
                        .max(f.signal.silence.trailing_secs)
                })
                .fold(0.0_f64, f64::max);
            recs.push(Recommendation {
                rule: RecommendationRule::ExcessiveSilence,
                scope: if trim_files.len() == 1 {
                    RecommendationScope::File
                } else {
                    RecommendationScope::Batch
                },
                severity: RecommendationSeverity::Action,
                title: format!(
                    "Trim long silences in {} file(s) (up to {max_edge:.1}s edge / {max_ratio_pct:.0}% total)",
                    trim_files.len()
                ),
                rationale: format!(
                    "{} non-silent file(s) contain leading/trailing silence >= {:.1}s or >= {:.0}% total silence.",
                    trim_files.len(),
                    t.edge_silence_secs,
                    t.silence_ratio * 100.0
                ),
                suggested_flags: vec!["--trim-silence".to_string()],
                affected_files: trim_files.iter().map(|f| f.endpoint.clone()).collect(),
            });
        }

        // 7. Dual-mono stereo files -> -c mono
        let dual_mono_files: Vec<&AuditFileEntry> = files
            .iter()
            .filter(|f| f.signal.is_dual_mono == Some(true))
            .collect();
        if !dual_mono_files.is_empty() {
            recs.push(Recommendation {
                rule: RecommendationRule::DualMono,
                scope: if dual_mono_files.len() == 1 {
                    RecommendationScope::File
                } else {
                    RecommendationScope::Batch
                },
                severity: RecommendationSeverity::Action,
                title: format!(
                    "Downmix {} dual-mono stereo file(s) to mono",
                    dual_mono_files.len()
                ),
                rationale: "Left and right channels are effectively identical (correlation >= 0.995, side energy <= -30 dB); converting to mono halves bandwidth/storage with zero spatial loss."
                    .to_string(),
                suggested_flags: vec!["-c".to_string(), "mono".to_string()],
                affected_files: dual_mono_files
                    .iter()
                    .map(|f| f.endpoint.clone())
                    .collect(),
            });
        }

        // 8. Modal-profile anomalies -> targeted normalization flags
        if let Some(profile) = modal {
            let anomalous: Vec<&AuditFileEntry> = files.iter().filter(|f| f.is_anomaly).collect();
            if !anomalous.is_empty() {
                let mut flags = Vec::new();
                let mut deviating_axes = Vec::new();

                if anomalous.iter().any(|f| f.anomalies.codec) {
                    deviating_axes.push("codec");
                    if let Some(fmt) = modal_codec_to_target_flag(&profile.signature.codec) {
                        flags.push("-f".to_string());
                        flags.push(fmt.to_string());
                    }
                }
                if anomalous.iter().any(|f| f.anomalies.sample_format) {
                    deviating_axes.push("bit_depth");
                    if let Some(bits) = modal_sample_format_to_flag(profile.signature.sample_format)
                    {
                        flags.push("--bits".to_string());
                        flags.push(bits.to_string());
                    }
                }
                if anomalous.iter().any(|f| f.anomalies.channels) {
                    deviating_axes.push("channels");
                    match profile.signature.channels {
                        1 => {
                            flags.push("-c".to_string());
                            flags.push("mono".to_string());
                        }
                        2 => {
                            flags.push("-c".to_string());
                            flags.push("stereo".to_string());
                        }
                        _ => {}
                    }
                }
                if anomalous.iter().any(|f| f.anomalies.sample_rate) {
                    deviating_axes.push("sample_rate");
                    flags.push("-r".to_string());
                    flags.push(profile.signature.sample_rate.to_string());
                }

                recs.push(Recommendation {
                    rule: RecommendationRule::ModalDeviation,
                    scope: RecommendationScope::Batch,
                    severity: RecommendationSeverity::Action,
                    title: format!(
                        "Align {} file(s) deviating from modal profile ({})",
                        anomalous.len(),
                        deviating_axes.join(", ")
                    ),
                    rationale: format!(
                        "{}/{} files share `{}` ({}ch, {} Hz); harmonizing outliers avoids mixed sample rates or formats downstream.",
                        profile.count,
                        profile.total,
                        profile.signature.codec,
                        profile.signature.channels,
                        profile.signature.sample_rate
                    ),
                    suggested_flags: flags,
                    affected_files: anomalous.iter().map(|f| f.endpoint.clone()).collect(),
                });
            }
        }

        // 9. MP4/M4A missing +faststart
        let no_faststart: Vec<&AuditFileEntry> = files
            .iter()
            .filter(|f| f.probe.mp4_faststart == Some(false))
            .collect();
        if !no_faststart.is_empty() {
            recs.push(Recommendation {
                rule: RecommendationRule::MissingMp4Faststart,
                scope: if no_faststart.len() == 1 {
                    RecommendationScope::File
                } else {
                    RecommendationScope::Batch
                },
                severity: RecommendationSeverity::Info,
                title: format!(
                    "Optimize {} MP4/M4A file(s) missing faststart (`moov` after `mdat`)",
                    no_faststart.len()
                ),
                rationale: "Relocating the MP4 `moov` atom to the start improves streaming seek startup; `ffbach` remuxes with `-movflags +faststart` automatically when targeting `.m4a`."
                    .to_string(),
                suggested_flags: vec!["-f".to_string(), "m4a".to_string()],
                affected_files: no_faststart.iter().map(|f| f.endpoint.clone()).collect(),
            });
        }

        // 10. Real video tracks present
        let video_files: Vec<&AuditFileEntry> =
            files.iter().filter(|f| f.probe.has_video_track).collect();
        if !video_files.is_empty() {
            recs.push(Recommendation {
                rule: RecommendationRule::VideoTrackPresent,
                scope: if video_files.len() == 1 {
                    RecommendationScope::File
                } else {
                    RecommendationScope::Batch
                },
                severity: RecommendationSeverity::Info,
                title: format!(
                    "{} file(s) contain real video streams",
                    video_files.len()
                ),
                rationale: "Stream Copy is automatically disabled for containers with real video tracks so `ffbach` safely extracts audio-only outputs (`-vn`)."
                    .to_string(),
                suggested_flags: Vec::new(),
                affected_files: video_files.iter().map(|f| f.endpoint.clone()).collect(),
            });
        }

        // 11. Embedded cover art present
        let cover_files: Vec<&AuditFileEntry> = files
            .iter()
            .filter(|f| f.probe.cover_art.is_some())
            .collect();
        if !cover_files.is_empty() {
            recs.push(Recommendation {
                rule: RecommendationRule::EmbeddedCoverArt,
                scope: if cover_files.len() == 1 {
                    RecommendationScope::File
                } else {
                    RecommendationScope::Batch
                },
                severity: RecommendationSeverity::Info,
                title: format!(
                    "{} file(s) include embedded cover art",
                    cover_files.len()
                ),
                rationale: "Cover art is preserved where supported by default; pass `--strip-cover` if targeting speech/ML datasets or minimal file size."
                    .to_string(),
                suggested_flags: vec!["--strip-cover".to_string()],
                affected_files: cover_files.iter().map(|f| f.endpoint.clone()).collect(),
            });
        }

        recs
    }
}

fn compute_loudness_spread(files: &[AuditFileEntry]) -> Option<LoudnessSpread> {
    let mut min_lufs = f64::INFINITY;
    let mut max_lufs = f64::NEG_INFINITY;
    let mut sum = 0.0_f64;
    let mut count = 0usize;

    for entry in files {
        if entry.signal.is_silent {
            continue;
        }
        if let Some(lufs) = entry.signal.lufs
            && lufs.is_finite()
        {
            min_lufs = min_lufs.min(lufs);
            max_lufs = max_lufs.max(lufs);
            sum += lufs;
            count += 1;
        }
    }

    if count == 0 {
        return None;
    }

    Some(LoudnessSpread {
        min_lufs,
        max_lufs,
        spread_lu: (max_lufs - min_lufs).max(0.0),
        mean_lufs: sum / (count as f64),
        measured_count: count,
    })
}

fn modal_codec_to_target_flag(codec: &str) -> Option<&'static str> {
    let lower = codec.to_ascii_lowercase();
    if lower == "flac" {
        Some("flac")
    } else if lower == "alac" {
        Some("alac")
    } else if lower == "aac" {
        Some("m4a")
    } else if lower == "mp3" {
        Some("mp3")
    } else if lower == "opus" {
        Some("opus")
    } else if lower.starts_with("pcm_") || lower == "wav" {
        Some("wav")
    } else {
        None
    }
}

fn modal_sample_format_to_flag(sf: Option<SampleFormat>) -> Option<&'static str> {
    match sf {
        Some(SampleFormat::Int(16)) => Some("16"),
        Some(SampleFormat::Int(24)) => Some("24"),
        Some(SampleFormat::Float(32)) => Some("32f"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contracts::{CoverArtInfo, ProbeSource};

    fn assert_owned_and_serde<T>()
    where
        T: 'static + Clone + Send + Sync + Serialize + serde::de::DeserializeOwned,
    {
    }

    fn sample_probe(
        container: &str,
        codec: &str,
        sample_format: Option<SampleFormat>,
        channels: u16,
        sample_rate: u32,
        duration_secs: Option<f64>,
    ) -> AudioProbe {
        AudioProbe {
            codec: codec.to_string(),
            is_lossy: sample_format.is_none(),
            container: container.to_string(),
            sample_rate,
            channels,
            channel_layout: Some(if channels == 1 { "mono" } else { "stereo" }.to_string()),
            sample_format,
            bitrate_bps: Some(1_411_200),
            duration_secs,
            file_size_bytes: 500_000,
            has_video_track: false,
            cover_art: None,
            mp4_faststart: None,
            probe_source: ProbeSource::Native,
        }
    }

    #[test]
    fn audit_contracts_are_owned_and_serde() {
        assert_owned_and_serde::<ModalSignature>();
        assert_owned_and_serde::<ModalProfile>();
        assert_owned_and_serde::<InfoAnomalies>();
        assert_owned_and_serde::<DeepAuditFiltergraph>();
        assert_owned_and_serde::<SilenceInterval>();
        assert_owned_and_serde::<SilenceStats>();
        assert_owned_and_serde::<SignalAlert>();
        assert_owned_and_serde::<SignalMetrics>();
        assert_owned_and_serde::<AuditParseError>();
        assert_owned_and_serde::<RecommendationScope>();
        assert_owned_and_serde::<RecommendationSeverity>();
        assert_owned_and_serde::<RecommendationRule>();
        assert_owned_and_serde::<Recommendation>();
        assert_owned_and_serde::<LoudnessSpread>();
        assert_owned_and_serde::<AuditFileEntry>();
        assert_owned_and_serde::<AuditErrorEntry>();
        assert_owned_and_serde::<AuditReport>();
        assert_owned_and_serde::<AuditInput>();
        assert_owned_and_serde::<AdvisorThresholds>();
        assert_owned_and_serde::<Advisor>();

        let advisor = Advisor::new();
        let report = advisor.build_report(
            vec![AuditInput {
                endpoint: IoEndpoint::local_path("track.flac"),
                probe: sample_probe(
                    "flac",
                    "flac",
                    Some(SampleFormat::Int(24)),
                    2,
                    48_000,
                    Some(10.0),
                ),
                signal: SignalMetrics {
                    lufs: Some(-14.2),
                    lra_lu: Some(6.5),
                    true_peak_dbtp: Some(-0.4),
                    sample_peak_db: Some(-0.5),
                    rms_db: Some(-16.0),
                    dc_offset: Some(0.012),
                    flat_factor: Some(0.0),
                    peak_count: Some(2),
                    clipped_samples_est: 0,
                    is_clipping: false,
                    is_silent: false,
                    silence: SilenceStats::default(),
                    channel_similarity: Some(1.0),
                    is_dual_mono: Some(true),
                },
            }],
            vec![AuditErrorEntry {
                endpoint: IoEndpoint::local_path("broken.wav"),
                error: "corrupt header".to_string(),
            }],
            0.42,
            false,
        );

        let json = serde_json::to_string(&report).expect("AuditReport must serialize");
        let parsed: AuditReport =
            serde_json::from_str(&json).expect("AuditReport must deserialize");
        assert_eq!(parsed, report);
    }

    #[test]
    fn build_deep_audit_filtergraph_covers_stereo_mono_and_no_loudnorm() {
        let stereo = build_deep_audit_filtergraph(2, true);
        assert!(stereo.includes_loudnorm);
        assert!(stereo.includes_stereo_diff);
        assert_eq!(
            stereo.map_labels,
            vec!["[out_ln]", "[out_st]", "[out_diff]"]
        );
        assert!(stereo.filter_complex.contains("[0:a:0]asplit=3"));
        assert!(stereo.filter_complex.contains("0.5*c0-0.5*c1"));

        let mono = build_deep_audit_filtergraph(1, true);
        assert!(mono.includes_loudnorm);
        assert!(!mono.includes_stereo_diff);
        assert_eq!(mono.map_labels, vec!["[out_ln]", "[out_st]"]);
        assert!(mono.filter_complex.contains("[0:a:0]asplit=2"));

        let no_ln_stereo = build_deep_audit_filtergraph(2, false);
        assert!(!no_ln_stereo.includes_loudnorm);
        assert!(no_ln_stereo.includes_stereo_diff);
        assert_eq!(no_ln_stereo.map_labels, vec!["[out_st]", "[out_diff]"]);

        let no_ln_mono = build_deep_audit_filtergraph(1, false);
        assert!(!no_ln_mono.includes_loudnorm);
        assert!(!no_ln_mono.includes_stereo_diff);
        assert_eq!(no_ln_mono.map_labels, vec!["[out_st]"]);
    }

    #[test]
    fn parse_deep_audit_stderr_stereo_mono_silent_and_unclosed_silence() {
        // 1. Stereo dual-mono with clipping, DC offset, leading silence, and unclosed trailing silence.
        let stderr_dual_mono = r#"
[Parsed_silencedetect_2 @ 0x1] silence_start: 0
[Parsed_silencedetect_2 @ 0x1] silence_end: 1.500000 | silence_duration: 1.500000
[Parsed_silencedetect_2 @ 0x1] silence_start: 8.500000
[Parsed_astats_5 @ 0x2] Overall
[Parsed_astats_5 @ 0x2] Peak level dB: -inf
[Parsed_astats_5 @ 0x2] RMS level dB: -inf
[Parsed_astats_3 @ 0x3] Overall
[Parsed_astats_3 @ 0x3] DC offset: 0.015000
[Parsed_astats_3 @ 0x3] Peak level dB: -0.000265
[Parsed_astats_3 @ 0x3] RMS level dB: -14.200000
[Parsed_astats_3 @ 0x3] Flat factor: 2.500000
[Parsed_astats_3 @ 0x3] Peak count: 42.000000
[Parsed_loudnorm_1 @ 0x4]
{
    "input_i" : "-13.50",
    "input_tp" : "-0.20",
    "input_lra" : "4.80",
    "input_thresh" : "-24.00",
    "output_i" : "-16.00",
    "output_tp" : "-1.50",
    "output_lra" : "4.80",
    "output_thresh" : "-26.50",
    "normalization_type" : "linear",
    "target_offset" : "0.00"
}
"#;
        let m = parse_deep_audit_stderr(stderr_dual_mono, Some(10.0), 2).unwrap();
        assert_eq!(m.lufs, Some(-13.5));
        assert_eq!(m.true_peak_dbtp, Some(-0.2));
        assert_eq!(m.lra_lu, Some(4.8));
        assert_eq!(m.dc_offset, Some(0.015));
        assert!(m.is_clipping);
        assert_eq!(m.clipped_samples_est, 42);
        assert!(!m.is_silent);
        assert_eq!(m.channel_similarity, Some(1.0));
        assert_eq!(m.is_dual_mono, Some(true));
        assert!((m.silence.leading_secs - 1.5).abs() < 1e-6);
        assert!((m.silence.trailing_secs - 1.5).abs() < 1e-6);
        assert!((m.silence.total_secs - 3.0).abs() < 1e-6);
        assert!((m.silence.silence_ratio - 0.3).abs() < 1e-6);
        assert_eq!(m.silence.long_silence_count, 2);

        // 2. True stereo (uncorrelated L & R: side RMS is ~3.01 dB below overall RMS -> r ≈ 0.0).
        let stderr_stereo = r#"
[Parsed_astats_3 @ 0x3] Overall
[Parsed_astats_3 @ 0x3] DC offset: 0.000100
[Parsed_astats_3 @ 0x3] Peak level dB: -6.000000
[Parsed_astats_3 @ 0x3] RMS level dB: -18.000000
[Parsed_astats_3 @ 0x3] Flat factor: 0.000000
[Parsed_astats_3 @ 0x3] Peak count: 2.000000
[Parsed_astats_5 @ 0x2] Overall
[Parsed_astats_5 @ 0x2] Peak level dB: -9.000000
[Parsed_astats_5 @ 0x2] RMS level dB: -21.010300
"#;
        let st = parse_deep_audit_stderr(stderr_stereo, Some(5.0), 2).unwrap();
        assert!(!st.is_clipping);
        assert_eq!(st.clipped_samples_est, 0);
        assert!(st.channel_similarity.unwrap().abs() < 0.01);
        assert_eq!(st.is_dual_mono, Some(false));

        // 3. Mono file: channel_similarity and is_dual_mono must be None.
        let mono = parse_deep_audit_stderr(stderr_stereo, Some(5.0), 1).unwrap();
        assert_eq!(mono.channel_similarity, None);
        assert_eq!(mono.is_dual_mono, None);

        // 4. Digitally silent file.
        let stderr_silent = r#"
[Parsed_astats_3 @ 0x3] Overall
[Parsed_astats_3 @ 0x3] DC offset: 0.000000
[Parsed_astats_3 @ 0x3] Peak level dB: -inf
[Parsed_astats_3 @ 0x3] RMS level dB: -inf
[Parsed_astats_3 @ 0x3] Flat factor: 0.000000
[Parsed_astats_3 @ 0x3] Peak count: 0.000000
[Parsed_loudnorm_1 @ 0x4]
{
    "input_i" : "-inf",
    "input_tp" : "-inf",
    "input_lra" : "0.00",
    "input_thresh" : "-inf",
    "output_i" : "-inf",
    "output_tp" : "-inf",
    "output_lra" : "0.00",
    "output_thresh" : "-inf",
    "normalization_type" : "dynamic",
    "target_offset" : "inf"
}
"#;
        let sil = parse_deep_audit_stderr(stderr_silent, Some(2.0), 2).unwrap();
        assert!(sil.is_silent);
        assert!(!sil.is_clipping);
        assert_eq!(sil.channel_similarity, None);
        assert_eq!(sil.is_dual_mono, None);
        assert!((sil.silence.silence_ratio - 1.0).abs() < 1e-9);

        // 5. Empty stderr -> MissingMeasurements error.
        assert_eq!(
            parse_deep_audit_stderr("no filters here", Some(2.0), 2),
            Err(AuditParseError::MissingMeasurements)
        );
    }

    #[test]
    fn advisor_rules_deterministic_and_advisory_only() {
        let mut p1 = sample_probe(
            "flac",
            "flac",
            Some(SampleFormat::Int(24)),
            2,
            48_000,
            Some(10.0),
        );
        p1.cover_art = Some(CoverArtInfo {
            stream_index: Some(1),
            codec: Some("mjpeg".to_string()),
        });

        let mut p2 = sample_probe(
            "flac",
            "flac",
            Some(SampleFormat::Int(24)),
            2,
            48_000,
            Some(10.0),
        );
        p2.has_video_track = true;

        let mut p3 = sample_probe("m4a", "aac", None, 1, 44_100, Some(10.0));
        p3.mp4_faststart = Some(false);

        let inputs = vec![
            AuditInput {
                endpoint: IoEndpoint::local_path("a.flac"),
                probe: p1,
                signal: SignalMetrics {
                    lufs: Some(-10.0),
                    lra_lu: Some(3.0),
                    true_peak_dbtp: Some(-0.2),
                    sample_peak_db: Some(0.0),
                    rms_db: Some(-12.0),
                    dc_offset: Some(0.02),
                    flat_factor: Some(1.2),
                    peak_count: Some(18),
                    clipped_samples_est: 18,
                    is_clipping: true,
                    is_silent: false,
                    silence: SilenceStats {
                        leading_secs: 2.0,
                        trailing_secs: 0.0,
                        total_secs: 2.0,
                        silence_ratio: 0.2,
                        long_silence_count: 1,
                        intervals: vec![SilenceInterval {
                            start_secs: 0.0,
                            end_secs: 2.0,
                            duration_secs: 2.0,
                        }],
                    },
                    channel_similarity: Some(1.0),
                    is_dual_mono: Some(true),
                },
            },
            AuditInput {
                endpoint: IoEndpoint::local_path("b.flac"),
                probe: p2,
                signal: SignalMetrics {
                    lufs: Some(-22.0),
                    lra_lu: Some(8.0),
                    true_peak_dbtp: Some(-5.0),
                    sample_peak_db: Some(-6.0),
                    rms_db: Some(-24.0),
                    dc_offset: Some(0.0),
                    flat_factor: Some(0.0),
                    peak_count: Some(1),
                    clipped_samples_est: 0,
                    is_clipping: false,
                    is_silent: false,
                    silence: SilenceStats::default(),
                    channel_similarity: Some(0.1),
                    is_dual_mono: Some(false),
                },
            },
            AuditInput {
                endpoint: IoEndpoint::local_path("c.m4a"),
                probe: p3,
                signal: SignalMetrics {
                    is_silent: true,
                    silence: SilenceStats {
                        silence_ratio: 1.0,
                        ..SilenceStats::default()
                    },
                    ..SignalMetrics::default()
                },
            },
        ];

        let advisor = Advisor::new();
        let report_a = advisor.build_report(inputs.clone(), vec![], 0.5, false);
        let report_b = advisor.build_report(inputs, vec![], 0.5, false);
        assert_eq!(report_a, report_b, "Advisor must be 100% deterministic");

        let spread = report_a.loudness_spread.as_ref().expect("spread computed");
        assert_eq!(spread.measured_count, 2);
        assert!((spread.spread_lu - 12.0).abs() < 1e-9);
        assert_eq!(report_a.anomaly_count, 1);

        let rules: Vec<RecommendationRule> =
            report_a.recommendations.iter().map(|r| r.rule).collect();
        assert_eq!(
            rules,
            vec![
                RecommendationRule::LoudnessSpread,
                RecommendationRule::TruePeakCeiling,
                RecommendationRule::DigitalClipping,
                RecommendationRule::DcOffset,
                RecommendationRule::SilentAudio,
                RecommendationRule::ExcessiveSilence,
                RecommendationRule::DualMono,
                RecommendationRule::ModalDeviation,
                RecommendationRule::MissingMp4Faststart,
                RecommendationRule::VideoTrackPresent,
                RecommendationRule::EmbeddedCoverArt,
            ]
        );

        // Verify suggested flags match expected CLI options.
        let by_rule = |rule: RecommendationRule| {
            report_a
                .recommendations
                .iter()
                .find(|r| r.rule == rule)
                .expect("rule present")
        };
        assert_eq!(
            by_rule(RecommendationRule::LoudnessSpread).suggested_flags,
            vec!["--loudnorm-linear"]
        );
        assert_eq!(
            by_rule(RecommendationRule::DcOffset).suggested_flags,
            vec!["--highpass"]
        );
        assert_eq!(
            by_rule(RecommendationRule::ExcessiveSilence).suggested_flags,
            vec!["--trim-silence"]
        );
        assert_eq!(
            by_rule(RecommendationRule::DualMono).suggested_flags,
            vec!["-c", "mono"]
        );
        assert_eq!(
            by_rule(RecommendationRule::ModalDeviation).suggested_flags,
            vec!["-f", "flac", "--bits", "24", "-c", "stereo", "-r", "48000"]
        );
    }

    #[test]
    fn parse_deep_audit_stderr_edge_cases_and_errors() {
        // 1. Malformed loudnorm JSON block -> InvalidLoudnorm error.
        let bad_json = r#"
[Parsed_loudnorm_1 @ 0x4]
{
    "input_i" : "not_a_number",
    "input_tp" : "-1.0"
}
"#;
        assert!(matches!(
            parse_deep_audit_stderr(bad_json, Some(5.0), 2),
            Err(AuditParseError::InvalidLoudnorm { .. })
        ));

        // 2. Floating-point overs (> 0.0 dBFS) trigger clipping even with flat_factor == 0 and peak_count == 1;
        //    near-0 dBFS (-0.01 dB) with flat_factor == 0 and peak_count == 2 does NOT trigger clipping.
        let float_over = r#"
[Parsed_astats_3 @ 0x3] Overall
[Parsed_astats_3 @ 0x3] DC offset: -0.008500
[Parsed_astats_3 @ 0x3] Peak level dB: 1.250000
[Parsed_astats_3 @ 0x3] RMS level dB: -11.000000
[Parsed_astats_3 @ 0x3] Flat factor: 0.000000
[Parsed_astats_3 @ 0x3] Peak count: 1.000000
"#;
        let m_over = parse_deep_audit_stderr(float_over, Some(4.0), 1).unwrap();
        assert!(m_over.is_clipping);
        assert_eq!(m_over.clipped_samples_est, 1);
        assert_eq!(m_over.dc_offset, Some(-0.0085));
        assert_eq!(m_over.lufs, None);

        let near_zero_clean = r#"
[Parsed_astats_3 @ 0x3] Overall
[Parsed_astats_3 @ 0x3] DC offset: 0.000000
[Parsed_astats_3 @ 0x3] Peak level dB: -0.010000
[Parsed_astats_3 @ 0x3] RMS level dB: -14.000000
[Parsed_astats_3 @ 0x3] Flat factor: 0.000000
[Parsed_astats_3 @ 0x3] Peak count: 2.000000
"#;
        let m_clean = parse_deep_audit_stderr(near_zero_clean, Some(4.0), 1).unwrap();
        assert!(!m_clean.is_clipping);
        assert_eq!(m_clean.clipped_samples_est, 0);

        // 3. Phase-inverted stereo (L = -R): side RMS == overall RMS (delta_db = 0) -> similarity = -1.0.
        let phase_inverted = r#"
[Parsed_astats_3 @ 0x3] Overall
[Parsed_astats_3 @ 0x3] DC offset: 0.000000
[Parsed_astats_3 @ 0x3] Peak level dB: -6.000000
[Parsed_astats_3 @ 0x3] RMS level dB: -12.000000
[Parsed_astats_3 @ 0x3] Flat factor: 0.000000
[Parsed_astats_3 @ 0x3] Peak count: 1.000000
[Parsed_astats_5 @ 0x2] Overall
[Parsed_astats_5 @ 0x2] Peak level dB: -6.000000
[Parsed_astats_5 @ 0x2] RMS level dB: -12.000000
"#;
        let m_inv = parse_deep_audit_stderr(phase_inverted, Some(3.0), 2).unwrap();
        assert!((m_inv.channel_similarity.unwrap() + 1.0).abs() < 1e-6);
        assert_eq!(m_inv.is_dual_mono, Some(false));

        // 4. Multichannel (6 ch): channel_similarity & is_dual_mono remain None.
        let m_51 = parse_deep_audit_stderr(phase_inverted, Some(3.0), 6).unwrap();
        assert_eq!(m_51.channel_similarity, None);
        assert_eq!(m_51.is_dual_mono, None);

        // 5. Internal silence interval + unknown duration (`None`): leading/trailing = 0, total = 1.2s, ratio = 0.
        let internal_silence = r#"
[Parsed_silencedetect_2 @ 0x1] silence_start: 2.000000
[Parsed_silencedetect_2 @ 0x1] silence_end: 3.200000 | silence_duration: 1.200000
[Parsed_astats_3 @ 0x3] Overall
[Parsed_astats_3 @ 0x3] Peak level dB: -6.000000
[Parsed_astats_3 @ 0x3] RMS level dB: -18.000000
"#;
        let m_int = parse_deep_audit_stderr(internal_silence, None, 1).unwrap();
        assert_eq!(m_int.silence.leading_secs, 0.0);
        assert_eq!(m_int.silence.trailing_secs, 0.0);
        assert!((m_int.silence.total_secs - 1.2).abs() < 1e-6);
        assert_eq!(m_int.silence.silence_ratio, 0.0);
        assert_eq!(m_int.silence.long_silence_count, 1);

        // 6. Legacy FFmpeg <= 8.0 `silencedetect` prefix (`[silencedetect @ 0x...]`) parses identically.
        let legacy_silencedetect = r#"
[silencedetect @ 0x55a1c2001200] silence_start: 0
[silencedetect @ 0x55a1c2001200] silence_end: 1.200023 | silence_duration: 1.200023
[silencedetect @ 0x55a1c2001200] silence_start: 8.800000
[Parsed_astats_3 @ 0x3] Overall
[Parsed_astats_3 @ 0x3] Peak level dB: -6.000000
[Parsed_astats_3 @ 0x3] RMS level dB: -18.000000
"#;
        let m_legacy = parse_deep_audit_stderr(legacy_silencedetect, Some(10.0), 2).unwrap();
        assert!((m_legacy.silence.leading_secs - 1.200023).abs() < 1e-6);
        assert!((m_legacy.silence.trailing_secs - 1.2).abs() < 1e-6);
        assert!((m_legacy.silence.total_secs - 2.400023).abs() < 1e-6);
        assert_eq!(m_legacy.silence.long_silence_count, 2);
        assert_eq!(m_legacy.silence.intervals.len(), 2);
    }

    #[test]
    fn advisor_thresholds_clean_batch_negative_dc_and_scopes() {
        // 1. Clean homogeneous batch within every threshold -> zero recommendations.
        let clean_probe = sample_probe(
            "flac",
            "flac",
            Some(SampleFormat::Int(16)),
            2,
            44_100,
            Some(12.0),
        );
        let clean_signal = |lufs: f64| SignalMetrics {
            lufs: Some(lufs),
            lra_lu: Some(6.0),
            true_peak_dbtp: Some(-1.0), // exactly at default ceiling (-1.0) -> strict `>` does not trigger
            sample_peak_db: Some(-1.2),
            rms_db: Some(-18.0),
            dc_offset: Some(0.0049), // just below default 0.005
            flat_factor: Some(0.0),
            peak_count: Some(1),
            clipped_samples_est: 0,
            is_clipping: false,
            is_silent: false,
            silence: SilenceStats {
                leading_secs: 0.4,
                trailing_secs: 0.4,
                total_secs: 0.8,
                silence_ratio: 0.8 / 12.0,
                long_silence_count: 0,
                intervals: vec![],
            },
            channel_similarity: Some(0.25),
            is_dual_mono: Some(false),
        };
        let clean_inputs = vec![
            AuditInput {
                endpoint: IoEndpoint::local_path("clean_a.flac"),
                probe: clean_probe.clone(),
                signal: clean_signal(-14.0),
            },
            AuditInput {
                endpoint: IoEndpoint::local_path("clean_b.flac"),
                probe: clean_probe.clone(),
                signal: clean_signal(-17.9), // spread 3.9 LU < 4.0 LU
            },
        ];
        let clean_report = Advisor::new().build_report(clean_inputs.clone(), vec![], 0.1, false);
        assert!(
            clean_report.recommendations.is_empty(),
            "clean batch must emit zero recommendations, got {:?}",
            clean_report.recommendations
        );

        // 2. Tighter custom thresholds trigger LoudnessSpread, TruePeakCeiling (Batch scope), and DcOffset (Batch scope).
        let strict = Advisor::with_thresholds(AdvisorThresholds {
            loudness_spread_lu: 3.5,
            true_peak_ceiling_dbtp: -1.5,
            dc_offset_abs: 0.004,
            edge_silence_secs: 0.3,
            silence_ratio: 0.05,
            all_silent_ratio: 0.99,
        });
        let strict_report = strict.build_report(clean_inputs, vec![], 0.1, false);
        let find_rule = |rule: RecommendationRule| {
            strict_report
                .recommendations
                .iter()
                .find(|r| r.rule == rule)
                .unwrap_or_else(|| panic!("expected rule {rule:?}"))
        };
        assert_eq!(
            find_rule(RecommendationRule::LoudnessSpread).scope,
            RecommendationScope::Batch
        );
        assert_eq!(
            find_rule(RecommendationRule::TruePeakCeiling).scope,
            RecommendationScope::Batch
        );
        assert_eq!(
            find_rule(RecommendationRule::DcOffset).scope,
            RecommendationScope::Batch
        );
        assert_eq!(
            find_rule(RecommendationRule::ExcessiveSilence).scope,
            RecommendationScope::Batch
        );

        // 3. Single file with negative DC offset + float overs (> 0 dBFS) + a silent companion:
        //    - Negative DC triggers File-scoped DcOffset (`abs()`)
        //    - Float overs suggest `--loudnorm-linear` on DigitalClipping (File scope)
        //    - Silent companion triggers SilentAudio ONLY (excluded from LoudnessSpread and ExcessiveSilence).
        let single_inputs = vec![
            AuditInput {
                endpoint: IoEndpoint::local_path("hot_float.wav"),
                probe: clean_probe.clone(),
                signal: SignalMetrics {
                    lufs: Some(-12.0),
                    true_peak_dbtp: Some(0.8),
                    sample_peak_db: Some(0.75),
                    dc_offset: Some(-0.012),
                    is_clipping: true,
                    clipped_samples_est: 5,
                    ..SignalMetrics::default()
                },
            },
            AuditInput {
                endpoint: IoEndpoint::local_path("muted.wav"),
                probe: clean_probe,
                signal: SignalMetrics {
                    lufs: Some(-70.0), // ignored because is_silent == true
                    is_silent: true,
                    silence: SilenceStats {
                        leading_secs: 12.0,
                        trailing_secs: 12.0,
                        total_secs: 12.0,
                        silence_ratio: 1.0,
                        long_silence_count: 1,
                        intervals: vec![],
                    },
                    ..SignalMetrics::default()
                },
            },
        ];
        let single_report = Advisor::new().build_report(single_inputs, vec![], 0.1, false);
        assert_eq!(
            single_report
                .loudness_spread
                .as_ref()
                .map(|s| s.measured_count),
            Some(1),
            "silent file must be excluded from loudness spread"
        );
        let rules: Vec<RecommendationRule> = single_report
            .recommendations
            .iter()
            .map(|r| r.rule)
            .collect();
        assert!(!rules.contains(&RecommendationRule::LoudnessSpread));
        assert!(!rules.contains(&RecommendationRule::ExcessiveSilence));
        assert!(rules.contains(&RecommendationRule::SilentAudio));

        let clip_rec = single_report
            .recommendations
            .iter()
            .find(|r| r.rule == RecommendationRule::DigitalClipping)
            .expect("DigitalClipping present");
        assert_eq!(clip_rec.scope, RecommendationScope::File);
        assert_eq!(clip_rec.suggested_flags, vec!["--loudnorm-linear"]);

        let dc_rec = single_report
            .recommendations
            .iter()
            .find(|r| r.rule == RecommendationRule::DcOffset)
            .expect("DcOffset present");
        assert_eq!(dc_rec.scope, RecommendationScope::File);
        assert_eq!(
            dc_rec.affected_files,
            vec![IoEndpoint::local_path("hot_float.wav")]
        );
    }

    #[test]
    fn combined_action_flags_deduplicates_and_excludes_non_action() {
        let recs = vec![
            Recommendation {
                rule: RecommendationRule::LoudnessSpread,
                scope: RecommendationScope::Batch,
                severity: RecommendationSeverity::Action,
                title: "spread".to_string(),
                rationale: "r".to_string(),
                suggested_flags: vec!["--loudnorm-linear".to_string()],
                affected_files: vec![],
            },
            Recommendation {
                rule: RecommendationRule::TruePeakCeiling,
                scope: RecommendationScope::Batch,
                severity: RecommendationSeverity::Action,
                title: "tp".to_string(),
                rationale: "r".to_string(),
                suggested_flags: vec![
                    "--loudnorm-linear".to_string(),
                    "--tp".to_string(),
                    "-1.5".to_string(),
                ],
                affected_files: vec![],
            },
            Recommendation {
                rule: RecommendationRule::DigitalClipping,
                scope: RecommendationScope::File,
                severity: RecommendationSeverity::Warning,
                title: "clip".to_string(),
                rationale: "r".to_string(),
                suggested_flags: vec!["--force-reencode".to_string()],
                affected_files: vec![],
            },
            Recommendation {
                rule: RecommendationRule::DcOffset,
                scope: RecommendationScope::File,
                severity: RecommendationSeverity::Action,
                title: "dc".to_string(),
                rationale: "r".to_string(),
                suggested_flags: vec!["--highpass".to_string()],
                affected_files: vec![],
            },
            Recommendation {
                rule: RecommendationRule::DualMono,
                scope: RecommendationScope::File,
                severity: RecommendationSeverity::Action,
                title: "dual-mono".to_string(),
                rationale: "r".to_string(),
                suggested_flags: vec!["-c".to_string(), "mono".to_string()],
                affected_files: vec![],
            },
            Recommendation {
                rule: RecommendationRule::ModalDeviation,
                scope: RecommendationScope::Batch,
                severity: RecommendationSeverity::Action,
                title: "modal".to_string(),
                rationale: "r".to_string(),
                suggested_flags: vec![
                    "-f".to_string(),
                    "flac".to_string(),
                    "-c".to_string(),
                    "stereo".to_string(),
                    "-r".to_string(),
                    "48000".to_string(),
                ],
                affected_files: vec![],
            },
            Recommendation {
                rule: RecommendationRule::EmbeddedCoverArt,
                scope: RecommendationScope::Batch,
                severity: RecommendationSeverity::Info,
                title: "cover".to_string(),
                rationale: "r".to_string(),
                suggested_flags: vec!["--strip-cover".to_string()],
                affected_files: vec![],
            },
        ];

        // Deduplicates `--loudnorm-linear`, keeps `--tp -1.5`, preserves earlier `-c mono` over
        // conflicting `-c stereo`, and excludes `Warning` (`--force-reencode`) and `Info` (`--strip-cover`).
        let combined = combined_action_flags(&recs);
        assert_eq!(
            combined,
            vec![
                "--loudnorm-linear",
                "--tp",
                "-1.5",
                "--highpass",
                "-c",
                "mono",
                "-f",
                "flac",
                "-r",
                "48000",
            ]
        );

        // Info/Warning-only lists yield an empty combined ACTION list.
        let non_action = vec![recs[2].clone(), recs[6].clone()];
        assert!(combined_action_flags(&non_action).is_empty());
    }

    #[test]
    fn signal_alert_classification_aligns_with_advisor_and_all_silent_ratio() {
        let t = AdvisorThresholds::default();

        // 1. Clean signal -> zero alerts.
        let clean = SignalMetrics {
            lufs: Some(-16.0),
            true_peak_dbtp: Some(-2.0),
            dc_offset: Some(0.001),
            is_clipping: false,
            is_silent: false,
            silence: SilenceStats {
                leading_secs: 0.2,
                trailing_secs: 0.3,
                silence_ratio: 0.05,
                ..SilenceStats::default()
            },
            is_dual_mono: Some(false),
            ..SignalMetrics::default()
        };
        assert!(clean.alert_flags(t).is_empty());
        assert!(!clean.has_alerts(t));

        // 2. Non-`-inf` file with silence_ratio >= all_silent_ratio (0.99) -> Silent, NOT ExcessiveSilence,
        //    matching Advisor::evaluate Rule 5 vs Rule 6.
        let nearly_silent = SignalMetrics {
            lufs: Some(-48.0),
            true_peak_dbtp: Some(-20.0),
            dc_offset: Some(0.0),
            is_clipping: false,
            is_silent: false,
            silence: SilenceStats {
                leading_secs: 9.95,
                trailing_secs: 0.0,
                total_secs: 9.95,
                silence_ratio: 0.995,
                ..SilenceStats::default()
            },
            is_dual_mono: Some(false),
            ..SignalMetrics::default()
        };
        assert!(nearly_silent.is_effectively_silent(t));
        assert!(!nearly_silent.has_excessive_silence(t));
        assert_eq!(nearly_silent.alert_flags(t), vec![SignalAlert::Silent]);
        assert!(nearly_silent.has_alerts(t));

        let report = Advisor::with_thresholds(t).build_report(
            vec![AuditInput {
                endpoint: IoEndpoint::local_path("quiet.wav"),
                probe: sample_probe(
                    "wav",
                    "pcm_s16le",
                    Some(SampleFormat::Int(16)),
                    2,
                    48_000,
                    Some(10.0),
                ),
                signal: nearly_silent,
            }],
            vec![],
            0.1,
            false,
        );
        assert!(
            report
                .recommendations
                .iter()
                .any(|r| r.rule == RecommendationRule::SilentAudio)
        );
        assert!(
            !report
                .recommendations
                .iter()
                .any(|r| r.rule == RecommendationRule::ExcessiveSilence)
        );
        assert!(report.files[0].has_alerts(t));

        // 3. Multi-alert non-silent file emits canonical flag order + Display strings.
        let multi = SignalMetrics {
            lufs: Some(-10.0),
            true_peak_dbtp: Some(-0.2),
            dc_offset: Some(-0.01),
            is_clipping: true,
            is_silent: false,
            silence: SilenceStats {
                leading_secs: 1.5,
                trailing_secs: 0.0,
                total_secs: 1.5,
                silence_ratio: 0.15,
                ..SilenceStats::default()
            },
            is_dual_mono: Some(true),
            ..SignalMetrics::default()
        };
        let alerts = multi.alert_flags(t);
        assert_eq!(
            alerts,
            vec![
                SignalAlert::Clipping,
                SignalAlert::HotTruePeak,
                SignalAlert::DcOffset,
                SignalAlert::ExcessiveSilence,
                SignalAlert::DualMono,
            ]
        );
        let labels: Vec<&str> = alerts.iter().map(|a| a.as_str()).collect();
        assert_eq!(labels, vec!["clip", "hot-tp", "dc", "silence", "dual-mono"]);
        assert_eq!(SignalAlert::Silent.to_string(), "silent");
    }
}
