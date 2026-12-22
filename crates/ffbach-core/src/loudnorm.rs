//! Pure EBU R128 `loudnorm` JSON parsing and 2-pass linear filtergraph resolution.
//!
//! Handles FFmpeg `loudnorm=print_format=json` stderr extraction (resilient to unrelated `{...}`
//! metadata lines), `-inf` / silent-file detection, FFmpeg AVOption linear-range bounds, and
//! deterministic Pass 1 / Pass 2 filtergraph construction.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::contracts::ConversionPlan;

/// Minimum `measured_I` accepted by FFmpeg's `af_loudnorm` linear mode.
const FFMPEG_MEASURED_I_MIN: f64 = -99.0;
/// Maximum `measured_I` accepted by FFmpeg's `af_loudnorm` linear mode.
const FFMPEG_MEASURED_I_MAX: f64 = 0.0;
/// Minimum `measured_TP` accepted by FFmpeg's `af_loudnorm` linear mode.
const FFMPEG_MEASURED_TP_MIN: f64 = -99.0;
/// Maximum `measured_TP` accepted by FFmpeg's `af_loudnorm` linear mode.
const FFMPEG_MEASURED_TP_MAX: f64 = 99.0;
/// Minimum `measured_LRA` accepted by FFmpeg's `af_loudnorm` linear mode.
const FFMPEG_MEASURED_LRA_MIN: f64 = 0.0;
/// Maximum `measured_LRA` accepted by FFmpeg's `af_loudnorm` linear mode.
const FFMPEG_MEASURED_LRA_MAX: f64 = 99.0;
/// Minimum `measured_thresh` accepted by FFmpeg's `af_loudnorm` linear mode.
const FFMPEG_MEASURED_THRESH_MIN: f64 = -99.0;
/// Maximum `measured_thresh` accepted by FFmpeg's `af_loudnorm` linear mode.
const FFMPEG_MEASURED_THRESH_MAX: f64 = 0.0;
/// Minimum `offset` accepted by FFmpeg's `af_loudnorm` linear mode.
const FFMPEG_OFFSET_MIN: f64 = -99.0;
/// Maximum `offset` accepted by FFmpeg's `af_loudnorm` linear mode.
const FFMPEG_OFFSET_MAX: f64 = 99.0;

/// Parsed EBU R128 measurement metrics emitted by FFmpeg `loudnorm=print_format=json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoudnormMeasurement {
    /// Measured input integrated loudness in LUFS (`None` when `-inf` / non-finite).
    pub input_i: Option<f64>,
    /// Measured input true peak in dBTP (`None` when `-inf` / non-finite).
    pub input_tp: Option<f64>,
    /// Measured input loudness range in LU (`None` when non-finite).
    pub input_lra: Option<f64>,
    /// Measured input gating threshold in LUFS (`None` when `-inf` / non-finite).
    pub input_thresh: Option<f64>,
    /// Target offset gain in dB (`None` when `inf` / `-inf` / non-finite).
    pub target_offset: Option<f64>,
    /// FFmpeg-reported normalization mode (`"linear"` or `"dynamic"`), when present.
    pub normalization_type: Option<String>,
    /// `true` when input loudness/true-peak indicates digital silence (`-inf` or `< -99 LUFS`).
    pub input_is_silent: bool,
}

impl LoudnormMeasurement {
    /// Returns `true` when FFmpeg reported `normalization_type == "dynamic"`.
    pub fn is_dynamic_fallback(&self) -> bool {
        self.normalization_type
            .as_deref()
            .is_some_and(|mode| mode.trim().eq_ignore_ascii_case("dynamic"))
    }

    /// Returns `true` when FFmpeg reported `normalization_type == "linear"`.
    pub fn is_linear(&self) -> bool {
        self.normalization_type
            .as_deref()
            .is_some_and(|mode| mode.trim().eq_ignore_ascii_case("linear"))
    }
}

/// Pure parsing errors produced by [`parse_loudnorm_json`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[non_exhaustive]
pub enum LoudnormParseError {
    #[error("no loudnorm JSON measurement block found in ffmpeg stderr")]
    MissingJsonBlock,
    #[error("invalid loudnorm JSON payload: {message}")]
    InvalidJson { message: String },
    #[error("missing required loudnorm JSON field '{field}'")]
    MissingField { field: String },
    #[error("invalid numeric value '{raw}' for loudnorm JSON field '{field}'")]
    InvalidNumber { field: String, raw: String },
}

/// Strategy resolved for Pass 2 of `--loudnorm-linear` from Pass 1 [`LoudnormMeasurement`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LoudnormPass2Mode {
    /// Measured linear parameters injected into Pass 2 (`linear=true:measured_I=...:print_format=json`).
    Linear,
    /// Silent input (`measured_I == -inf` or `< -99 LUFS`): `loudnorm` stage bypassed safely.
    SilentBypass,
    /// Non-silent Pass 1 metrics outside FFmpeg linear range: fell back to 1-pass dynamic `loudnorm`.
    DynamicFallback,
}

/// Resolved Pass 2 execution plan and optional user warning for `--loudnorm-linear`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoudnormPass2Plan {
    pub mode: LoudnormPass2Mode,
    pub plan: ConversionPlan,
    pub warning: Option<String>,
}

/// Formats a finite DSP floating-point parameter cleanly for FFmpeg filter strings
/// (no trailing `.0`, no `-0`, and never scientific notation).
pub(crate) fn format_dsp_number(value: f64) -> String {
    let clean = if value == 0.0 { 0.0 } else { value };
    let rounded = clean.round();
    let rounded = if rounded == 0.0 { 0.0 } else { rounded };
    if (clean - rounded).abs() < 1e-9 && rounded.abs() < 1e15 {
        return format!("{rounded:.0}");
    }
    let formatted = format!("{clean:.6}");
    let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ParsedMetric {
    Finite(f64),
    NegInf,
    PosInf,
    Nan,
}

impl ParsedMetric {
    fn finite(self) -> Option<f64> {
        match self {
            Self::Finite(v) => Some(v),
            Self::NegInf | Self::PosInf | Self::Nan => None,
        }
    }
}

/// Parses FFmpeg `loudnorm=print_format=json` output from raw `stderr` text.
///
/// Prefers the JSON object directly following the last `[Parsed_loudnorm_` log line so unrelated
/// `{...}` tokens in input file metadata cannot confuse extraction, and falls back to the last
/// balanced JSON object containing `"input_i"`.
pub fn parse_loudnorm_json(stderr: &str) -> Result<LoudnormMeasurement, LoudnormParseError> {
    let json_slice =
        extract_loudnorm_json_slice(stderr).ok_or(LoudnormParseError::MissingJsonBlock)?;
    let value: Value =
        serde_json::from_str(json_slice).map_err(|err| LoudnormParseError::InvalidJson {
            message: err.to_string(),
        })?;
    let obj = value
        .as_object()
        .ok_or_else(|| LoudnormParseError::InvalidJson {
            message: "expected top-level JSON object".to_string(),
        })?;

    let input_i = parse_metric_field(obj, "input_i")?;
    let input_tp = parse_metric_field(obj, "input_tp")?;
    let input_lra = parse_metric_field(obj, "input_lra")?;
    let input_thresh = parse_metric_field(obj, "input_thresh")?;
    let target_offset = parse_metric_field(obj, "target_offset")?;

    let normalization_type = obj
        .get("normalization_type")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let input_is_silent = matches!(input_i, ParsedMetric::NegInf)
        || matches!(input_tp, ParsedMetric::NegInf)
        || matches!(input_i, ParsedMetric::Finite(v) if v < FFMPEG_MEASURED_I_MIN);

    Ok(LoudnormMeasurement {
        input_i: input_i.finite(),
        input_tp: input_tp.finite(),
        input_lra: input_lra.finite(),
        input_thresh: input_thresh.finite(),
        target_offset: target_offset.finite(),
        normalization_type,
        input_is_silent,
    })
}

fn parse_metric_field(
    obj: &serde_json::Map<String, Value>,
    field: &str,
) -> Result<ParsedMetric, LoudnormParseError> {
    let value = obj
        .get(field)
        .ok_or_else(|| LoudnormParseError::MissingField {
            field: field.to_string(),
        })?;

    match value {
        Value::Number(num) => {
            let v = num
                .as_f64()
                .ok_or_else(|| LoudnormParseError::InvalidNumber {
                    field: field.to_string(),
                    raw: num.to_string(),
                })?;
            if v.is_finite() {
                Ok(ParsedMetric::Finite(v))
            } else if v.is_nan() {
                Ok(ParsedMetric::Nan)
            } else if v.is_sign_negative() {
                Ok(ParsedMetric::NegInf)
            } else {
                Ok(ParsedMetric::PosInf)
            }
        }
        Value::String(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(LoudnormParseError::InvalidNumber {
                    field: field.to_string(),
                    raw: raw.clone(),
                });
            }
            let lower = trimmed.to_ascii_lowercase();
            match lower.as_str() {
                "-inf" | "-infinity" => Ok(ParsedMetric::NegInf),
                "inf" | "+inf" | "infinity" | "+infinity" => Ok(ParsedMetric::PosInf),
                "nan" | "-nan" | "+nan" => Ok(ParsedMetric::Nan),
                _ => {
                    let parsed =
                        trimmed
                            .parse::<f64>()
                            .map_err(|_| LoudnormParseError::InvalidNumber {
                                field: field.to_string(),
                                raw: raw.clone(),
                            })?;
                    if parsed.is_finite() {
                        Ok(ParsedMetric::Finite(parsed))
                    } else {
                        Err(LoudnormParseError::InvalidNumber {
                            field: field.to_string(),
                            raw: raw.clone(),
                        })
                    }
                }
            }
        }
        other => Err(LoudnormParseError::InvalidNumber {
            field: field.to_string(),
            raw: other.to_string(),
        }),
    }
}

fn extract_loudnorm_json_slice(stderr: &str) -> Option<&str> {
    // 1. Prefer the JSON block emitted directly after the last `[Parsed_loudnorm_` log header.
    if let Some(marker_pos) = stderr.rfind("[Parsed_loudnorm_") {
        let tail = &stderr[marker_pos..];
        if let Some(brace_offset) = tail.find('{')
            && let Some(block) = take_balanced_json_object(&tail[brace_offset..])
        {
            return Some(block);
        }
    }

    // 2. Fallback: scan all balanced `{ ... }` objects and choose the last one carrying `"input_i"`.
    let mut best: Option<&str> = None;
    let bytes = stderr.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'{'
            && let Some(block) = take_balanced_json_object(&stderr[idx..])
        {
            if block.contains("\"input_i\"") {
                best = Some(block);
            }
            idx += block.len();
            continue;
        }
        idx += 1;
    }
    best
}

fn take_balanced_json_object(input: &str) -> Option<&str> {
    if !input.starts_with('{') {
        return None;
    }

    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;

    for (idx, ch) in input.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }

        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&input[..=idx]);
                }
            }
            _ => {}
        }
    }

    None
}

/// Builds the Pass 1 measurement `-af` filtergraph for a 2-pass `loudnorm-linear` [`ConversionPlan`].
///
/// Includes every leading stage prior to `loudnorm` (`pan`, `aformat=sample_fmts=dblp`,
/// `highpass`, `silenceremove`) and terminates at `loudnorm=...:print_format=json`, omitting the
/// trailing `aresample` stage so Pass 1 measures the exact pre-loudnorm signal quickly into
/// `-f null -`.
pub fn build_loudnorm_pass1_filtergraph(plan: &ConversionPlan) -> Option<String> {
    if !plan.two_pass_loudnorm {
        return None;
    }
    let loudnorm_idx = plan
        .filter_chain
        .iter()
        .position(|stage| stage.starts_with("loudnorm="))?;

    let mut stages = Vec::with_capacity(loudnorm_idx + 1);
    stages.extend(plan.filter_chain[..loudnorm_idx].iter().cloned());

    let base_loudnorm = &plan.filter_chain[loudnorm_idx];
    if base_loudnorm.contains("print_format=") {
        stages.push(base_loudnorm.clone());
    } else {
        stages.push(format!("{base_loudnorm}:print_format=json"));
    }

    Some(stages.join(","))
}

/// Resolves the Pass 2 [`ConversionPlan`] from a 2-pass base plan and Pass 1
/// [`LoudnormMeasurement`]:
///
/// - Silent inputs (`measured_I == -inf` or `< -99 LUFS`) safely bypass the `loudnorm` stage (and
///   drop redundant `osr=`/`soxr` resampling when `src_sample_rate == base_plan.sample_rate`) with
///   an explicit warning.
/// - Valid in-range measurements inject `linear=true:measured_I=...:measured_TP=...:measured_LRA=...:measured_thresh=...:offset=...:print_format=json`.
/// - Non-silent measurements outside FFmpeg's accepted linear bounds fall back safely to 1-pass
///   dynamic `loudnorm` with an explicit warning.
pub fn resolve_loudnorm_pass2_plan(
    base_plan: &ConversionPlan,
    src_sample_rate: u32,
    measurement: &LoudnormMeasurement,
) -> LoudnormPass2Plan {
    if measurement.input_is_silent {
        let mut plan = base_plan.clone();
        plan.filter_chain
            .retain(|stage| !stage.starts_with("loudnorm="));

        if src_sample_rate == base_plan.sample_rate
            && let Some(last) = plan.filter_chain.last_mut()
            && last.starts_with("aresample=")
        {
            *last = strip_resampling_from_aresample(last);
        }

        let detail = match measurement.input_i {
            Some(lufs) => format!("measured_I = {} LUFS", format_dsp_number(lufs)),
            None => "measured_I = -inf".to_string(),
        };
        return LoudnormPass2Plan {
            mode: LoudnormPass2Mode::SilentBypass,
            plan,
            warning: Some(format!(
                "loudnorm-linear: input audio is silent ({detail}); skipping loudness normalization"
            )),
        };
    }

    let valid_metrics = match (
        measurement.input_i,
        measurement.input_tp,
        measurement.input_lra,
        measurement.input_thresh,
        measurement.target_offset,
    ) {
        (Some(i), Some(tp), Some(lra), Some(thresh), Some(offset))
            if (FFMPEG_MEASURED_I_MIN..=FFMPEG_MEASURED_I_MAX).contains(&i)
                && (FFMPEG_MEASURED_TP_MIN..=FFMPEG_MEASURED_TP_MAX).contains(&tp)
                && (FFMPEG_MEASURED_LRA_MIN..=FFMPEG_MEASURED_LRA_MAX).contains(&lra)
                && (FFMPEG_MEASURED_THRESH_MIN..=FFMPEG_MEASURED_THRESH_MAX).contains(&thresh)
                && (FFMPEG_OFFSET_MIN..=FFMPEG_OFFSET_MAX).contains(&offset) =>
        {
            Some((i, tp, lra, thresh, offset))
        }
        _ => None,
    };

    if let Some((input_i, input_tp, input_lra, input_thresh, offset)) = valid_metrics {
        let mut plan = base_plan.clone();
        if let Some(stage) = plan
            .filter_chain
            .iter_mut()
            .find(|s| s.starts_with("loudnorm="))
        {
            *stage = format!(
                "{stage}:linear=true:measured_I={}:measured_TP={}:measured_LRA={}:measured_thresh={}:offset={}:print_format=json",
                format_dsp_number(input_i),
                format_dsp_number(input_tp),
                format_dsp_number(input_lra),
                format_dsp_number(input_thresh),
                format_dsp_number(offset),
            );
        }
        return LoudnormPass2Plan {
            mode: LoudnormPass2Mode::Linear,
            plan,
            warning: None,
        };
    }

    LoudnormPass2Plan {
        mode: LoudnormPass2Mode::DynamicFallback,
        plan: base_plan.clone(),
        warning: Some(
            "loudnorm-linear: Pass 1 measurements fell outside FFmpeg linear bounds; falling back to dynamic mode"
                .to_string(),
        ),
    }
}

fn strip_resampling_from_aresample(stage: &str) -> String {
    let Some(body) = stage.strip_prefix("aresample=") else {
        return stage.to_string();
    };
    let kept: Vec<&str> = body
        .split(':')
        .filter(|part| {
            !part.starts_with("osr=")
                && !part.starts_with("resampler=")
                && !part.starts_with("precision=")
        })
        .collect();
    if kept.is_empty() {
        stage.to_string()
    } else {
        format!("aresample={}", kept.join(":"))
    }
}

#[cfg(test)]
mod tests {
    use serde::de::DeserializeOwned;

    use super::*;
    use crate::contracts::SampleFormat;

    fn assert_boundary_contract<T>()
    where
        T: 'static + Clone + Send + Sync + Serialize + DeserializeOwned,
    {
    }

    fn sample_two_pass_plan(sample_rate: u32) -> ConversionPlan {
        ConversionPlan {
            encoder: "flac".to_string(),
            container: "flac".to_string(),
            sample_rate,
            channels: 1,
            sample_format: Some(SampleFormat::Int(16)),
            bitrate_bps: None,
            compression: Some(8),
            filter_chain: vec![
                "pan=mono|c0=c0".to_string(),
                "aformat=sample_fmts=dblp".to_string(),
                "highpass=f=80:poles=2".to_string(),
                "silenceremove=start_periods=1:start_duration=0:start_threshold=-50dB:stop_periods=-1:stop_duration=0.5s:stop_threshold=-50dB:detection=rms".to_string(),
                "loudnorm=I=-16:TP=-1.5:LRA=11".to_string(),
                format!("aresample=osr={sample_rate}:osf=s16:resampler=soxr:precision=20:dither_method=triangular_hp"),
            ],
            codec_args: vec!["-compression_level".to_string(), "8".to_string()],
            strip_cover: true,
            copy_cover_stream_index: None,
            two_pass_loudnorm: true,
        }
    }

    #[test]
    fn loudnorm_types_are_owned_send_sync_serde() {
        assert_boundary_contract::<LoudnormMeasurement>();
        assert_boundary_contract::<LoudnormParseError>();
        assert_boundary_contract::<LoudnormPass2Mode>();
        assert_boundary_contract::<LoudnormPass2Plan>();
    }

    #[test]
    fn format_dsp_number_handles_zero_negative_zero_and_decimals() {
        assert_eq!(format_dsp_number(80.0), "80");
        assert_eq!(format_dsp_number(-16.0), "-16");
        assert_eq!(format_dsp_number(-1.5), "-1.5");
        assert_eq!(format_dsp_number(-0.0), "0");
        assert_eq!(format_dsp_number(-0.0000000001), "0");
        assert_eq!(format_dsp_number(0.05), "0.05");
        assert_eq!(format_dsp_number(-21.75), "-21.75");
    }

    #[test]
    fn parse_loudnorm_json_linear_silence_dynamic_and_noisy_stderr() {
        // 1. Standard linear measurement with unrelated `{...}` in metadata preamble.
        let noisy_linear = r#"
Input #0, flac, from 'track.flac':
  Metadata:
    comment         : { "not_loudnorm": true, "braces": "{{nested}}" }
  Stream #0:0: Audio: flac, 44100 Hz, stereo, s16
[Parsed_loudnorm_3 @ 000001c96d8aeec0]
{
	"input_i" : "-21.75",
	"input_tp" : "-18.06",
	"input_lra" : "3.40",
	"input_thresh" : "-31.75",
	"output_i" : "-16.05",
	"output_tp" : "-12.31",
	"output_lra" : "3.40",
	"output_thresh" : "-26.05",
	"normalization_type" : "linear",
	"target_offset" : "0.05"
}
size=N/A time=00:00:01.00 bitrate=N/A speed= 104x
"#;
        let m = parse_loudnorm_json(noisy_linear).expect("linear JSON must parse");
        assert_eq!(m.input_i, Some(-21.75));
        assert_eq!(m.input_tp, Some(-18.06));
        assert_eq!(m.input_lra, Some(3.4));
        assert_eq!(m.input_thresh, Some(-31.75));
        assert_eq!(m.target_offset, Some(0.05));
        assert_eq!(m.normalization_type.as_deref(), Some("linear"));
        assert!(!m.input_is_silent);
        assert!(m.is_linear());
        assert!(!m.is_dynamic_fallback());

        // 2. Digital silence (`-inf` / `inf`).
        let silence_stderr = r#"
[Parsed_loudnorm_0 @ 0x1]
{
	"input_i" : "-inf",
	"input_tp" : "-inf",
	"input_lra" : "0.00",
	"input_thresh" : "-70.00",
	"normalization_type" : "linear",
	"target_offset" : "inf"
}
"#;
        let silent = parse_loudnorm_json(silence_stderr).expect("silence JSON must parse");
        assert!(silent.input_is_silent);
        assert_eq!(silent.input_i, None);
        assert_eq!(silent.input_tp, None);
        assert_eq!(silent.target_offset, None);

        // 3. Dynamic fallback reported in Pass 2.
        let dynamic_stderr = r#"
{
    "input_i": -12.95,
    "input_tp": -0.92,
    "input_lra": 0.0,
    "input_thresh": -40.38,
    "normalization_type": "dynamic",
    "target_offset": 18.57
}
"#;
        let dyn_m = parse_loudnorm_json(dynamic_stderr).expect("dynamic JSON must parse");
        assert!(!dyn_m.input_is_silent);
        assert!(dyn_m.is_dynamic_fallback());
        assert!(!dyn_m.is_linear());

        // 4. Error cases.
        assert_eq!(
            parse_loudnorm_json("ffmpeg finished with no json"),
            Err(LoudnormParseError::MissingJsonBlock)
        );
        assert!(matches!(
            parse_loudnorm_json("[Parsed_loudnorm_0 @ 0x1] { \"input_i\": \"-20\" }"),
            Err(LoudnormParseError::MissingField { field }) if field == "input_tp"
        ));
        assert!(matches!(
            parse_loudnorm_json(
                "[Parsed_loudnorm_0 @ 0x1] {\"input_i\":\"oops\",\"input_tp\":\"-1\",\"input_lra\":\"1\",\"input_thresh\":\"-30\",\"target_offset\":\"0\"}"
            ),
            Err(LoudnormParseError::InvalidNumber { field, .. }) if field == "input_i"
        ));
    }

    #[test]
    fn build_pass1_and_resolve_pass2_linear_silent_and_dynamic_fallback() {
        let base = sample_two_pass_plan(44_100);

        // Pass 1 includes leading stages up to loudnorm=...:print_format=json and omits aresample.
        let pass1 = build_loudnorm_pass1_filtergraph(&base).expect("pass1 filtergraph");
        assert_eq!(
            pass1,
            "pan=mono|c0=c0,aformat=sample_fmts=dblp,highpass=f=80:poles=2,\
             silenceremove=start_periods=1:start_duration=0:start_threshold=-50dB:stop_periods=-1:stop_duration=0.5s:stop_threshold=-50dB:detection=rms,\
             loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json"
        );
        assert!(!pass1.contains("aresample="));

        // 1. Linear Pass 2 injection.
        let linear_m = LoudnormMeasurement {
            input_i: Some(-21.75),
            input_tp: Some(-18.06),
            input_lra: Some(3.4),
            input_thresh: Some(-31.75),
            target_offset: Some(0.05),
            normalization_type: Some("linear".to_string()),
            input_is_silent: false,
        };
        let p2_linear = resolve_loudnorm_pass2_plan(&base, 44_100, &linear_m);
        assert_eq!(p2_linear.mode, LoudnormPass2Mode::Linear);
        assert_eq!(p2_linear.warning, None);
        assert_eq!(
            p2_linear.plan.filter_chain[4],
            "loudnorm=I=-16:TP=-1.5:LRA=11:linear=true:measured_I=-21.75:measured_TP=-18.06:measured_LRA=3.4:measured_thresh=-31.75:offset=0.05:print_format=json"
        );
        assert!(p2_linear.plan.filter_chain[5].contains("osr=44100"));

        // 2. Silent bypass at unchanged sample rate drops loudnorm and redundant osr/soxr.
        let silent_m = LoudnormMeasurement {
            input_i: None,
            input_tp: None,
            input_lra: Some(0.0),
            input_thresh: Some(-70.0),
            target_offset: None,
            normalization_type: Some("linear".to_string()),
            input_is_silent: true,
        };
        let p2_silent = resolve_loudnorm_pass2_plan(&base, 44_100, &silent_m);
        assert_eq!(p2_silent.mode, LoudnormPass2Mode::SilentBypass);
        assert!(
            p2_silent
                .warning
                .as_deref()
                .is_some_and(|w| w.contains("-inf"))
        );
        assert!(
            !p2_silent
                .plan
                .filter_chain
                .iter()
                .any(|s| s.starts_with("loudnorm="))
        );
        assert_eq!(
            p2_silent.plan.filter_chain.last().map(String::as_str),
            Some("aresample=osf=s16:dither_method=triangular_hp")
        );

        // Silent bypass when sample rate DOES change preserves osr and soxr.
        let p2_silent_resample = resolve_loudnorm_pass2_plan(&base, 96_000, &silent_m);
        assert_eq!(p2_silent_resample.mode, LoudnormPass2Mode::SilentBypass);
        assert!(
            p2_silent_resample
                .plan
                .filter_chain
                .last()
                .unwrap()
                .contains("osr=44100:osf=s16:resampler=soxr:precision=20")
        );

        // 3. Out-of-range finite metrics (e.g. clipped input_i > 0 LUFS) fall back to 1-pass dynamic.
        let oob_m = LoudnormMeasurement {
            input_i: Some(2.5),
            input_tp: Some(3.0),
            input_lra: Some(1.0),
            input_thresh: Some(-10.0),
            target_offset: Some(-18.5),
            normalization_type: Some("dynamic".to_string()),
            input_is_silent: false,
        };
        let p2_fallback = resolve_loudnorm_pass2_plan(&base, 44_100, &oob_m);
        assert_eq!(p2_fallback.mode, LoudnormPass2Mode::DynamicFallback);
        assert!(
            p2_fallback
                .warning
                .as_deref()
                .is_some_and(|w| w.contains("dynamic"))
        );
        assert_eq!(
            p2_fallback.plan.filter_chain[4],
            "loudnorm=I=-16:TP=-1.5:LRA=11"
        );
    }
}
