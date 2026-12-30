//! Pure core DSP planner: Smart Auto Bit Depth, codec/container constraints, lossy sample-rate
//! tables, adaptive `libsoxr` resampling, and unified `aresample` filtergraph construction.

use serde::{Deserialize, Serialize};

use crate::contracts::{
    AudioProbe, BitDepthMode, ChannelMode, ConversionPlan, ExplicitFormatFlags, JobConfig,
    LoudnormConfig, LoudnormMode, PlanError, SampleFormat, TargetFormat,
};
use crate::loudnorm::format_dsp_number;

/// Valid AAC sample rates in Hz (ascending).
pub const AAC_VALID_SAMPLE_RATES: &[u32] = &[
    7_350, 8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 64_000, 88_200,
    96_000,
];

/// Valid MPEG/MP3 (`libmp3lame`) sample rates in Hz (ascending).
pub const MP3_VALID_SAMPLE_RATES: &[u32] = &[
    8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000,
];

/// Valid Opus (`libopus`) sample rates in Hz (ascending).
pub const OPUS_VALID_SAMPLE_RATES: &[u32] = &[8_000, 12_000, 16_000, 24_000, 48_000];

/// Default FLAC compression level.
pub const FLAC_DEFAULT_COMPRESSION: u8 = 8;
/// Maximum valid FLAC compression level.
pub const FLAC_MAX_COMPRESSION: u8 = 12;

/// Default ALAC compression level.
pub const ALAC_DEFAULT_COMPRESSION: u8 = 2;
/// Maximum valid ALAC compression level.
pub const ALAC_MAX_COMPRESSION: u8 = 2;

/// Default native AAC CBR bitrate in kbps when `libfdk_aac` is unavailable.
pub const AAC_NATIVE_DEFAULT_BITRATE_KBPS: u32 = 320;

/// Default MP3 (`libmp3lame`) CBR bitrate in kbps.
pub const MP3_DEFAULT_BITRATE_KBPS: u32 = 320;

/// Minimum accepted lossy target bitrate in kbps (`-b/--bitrate`).
pub const MIN_BITRATE_KBPS: u32 = 12;

/// Maximum accepted lossy target bitrate in kbps (`-b/--bitrate`).
pub const MAX_BITRATE_KBPS: u32 = 512;

/// Minimum accepted high-pass cutoff frequency in Hz (`--highpass`).
pub const MIN_HIGHPASS_HZ: f64 = 1.0;

/// Maximum accepted high-pass cutoff frequency in Hz (`--highpass`).
pub const MAX_HIGHPASS_HZ: f64 = 200_000.0;

/// Minimum accepted silence threshold in dB (`--silence-threshold`).
pub const MIN_SILENCE_THRESHOLD_DB: f64 = -120.0;

/// Maximum accepted silence threshold in dB (`--silence-threshold`).
pub const MAX_SILENCE_THRESHOLD_DB: f64 = 0.0;

/// Maximum accepted silence duration in seconds (`--silence-duration`).
pub const MAX_SILENCE_DURATION_SECS: f64 = 3_600.0;

/// Minimum accepted loudnorm integrated loudness target in LUFS (`--lufs`).
pub const MIN_LOUDNORM_LUFS: f64 = -70.0;

/// Maximum accepted loudnorm integrated loudness target in LUFS (`--lufs`).
pub const MAX_LOUDNORM_LUFS: f64 = -5.0;

/// Minimum accepted loudnorm true peak ceiling in dBTP (`--tp`).
pub const MIN_LOUDNORM_TP: f64 = -9.0;

/// Maximum accepted loudnorm true peak ceiling in dBTP (`--tp`).
pub const MAX_LOUDNORM_TP: f64 = 0.0;

/// Minimum accepted loudnorm loudness range target in LU (`LRA`).
pub const MIN_LOUDNORM_LRA: f64 = 1.0;

/// Maximum accepted loudnorm loudness range target in LU (`LRA`).
pub const MAX_LOUDNORM_LRA: f64 = 50.0;

const fn default_true() -> bool {
    true
}

/// Optional FFmpeg backend capabilities consumed by the pure DSP planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PlannerCapabilities {
    /// Whether the FFmpeg build includes `libsoxr` for high-precision resampling.
    pub has_libsoxr: bool,
    /// Whether the FFmpeg build includes `libfdk_aac` (preferred over native `aac`).
    pub has_libfdk_aac: bool,
    /// Whether the FFmpeg build includes the `libopus` encoder.
    #[serde(default = "default_true")]
    pub has_libopus: bool,
    /// Whether the FFmpeg build includes the `libmp3lame` encoder.
    #[serde(default = "default_true")]
    pub has_libmp3lame: bool,
    /// Whether the FFmpeg build includes the `flac` encoder.
    #[serde(default = "default_true")]
    pub has_flac: bool,
    /// Whether the FFmpeg build includes the `alac` encoder.
    #[serde(default = "default_true")]
    pub has_alac: bool,
    /// Whether the FFmpeg build includes the native `aac` encoder.
    #[serde(default = "default_true")]
    pub has_aac: bool,
    /// Whether the FFmpeg build includes the `loudnorm` filter.
    #[serde(default = "default_true")]
    pub has_loudnorm: bool,
}

impl Default for PlannerCapabilities {
    fn default() -> Self {
        Self {
            has_libsoxr: true,
            has_libfdk_aac: false,
            has_libopus: true,
            has_libmp3lame: true,
            has_flac: true,
            has_alac: true,
            has_aac: true,
            has_loudnorm: true,
        }
    }
}

/// Output of [`plan_conversion`]: a self-contained [`ConversionPlan`] plus planner warnings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedConversion {
    pub plan: ConversionPlan,
    pub warnings: Vec<String>,
}

struct ChannelDecision {
    target_channels: u16,
    pan_filter: Option<String>,
    ochl: Option<&'static str>,
    channel_summing: bool,
}

struct EncoderSpec {
    encoder: &'static str,
    osf: &'static str,
    bitrate_bps: Option<u64>,
    compression: Option<u8>,
    codec_args: Vec<String>,
}

/// Pure cover-art disposition decided from source probe metadata, target format, and user flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CoverDecision {
    pub strip_cover: bool,
    pub copy_cover_stream_index: Option<u32>,
    pub warning: Option<String>,
}

/// Returns `true` for target formats whose muxers preserve embedded `attached_pic` streams.
pub(crate) const fn format_supports_cover(format: TargetFormat) -> bool {
    matches!(
        format,
        TargetFormat::Flac | TargetFormat::Alac | TargetFormat::Aac | TargetFormat::Mp3
    )
}

fn is_compatible_cover_codec(codec: &str) -> bool {
    matches!(
        codec.trim().to_ascii_lowercase().as_str(),
        "mjpeg" | "jpeg" | "jpg" | "png"
    )
}

fn format_valid_rates_khz(rates_hz: &[u32]) -> String {
    let list = rates_hz
        .iter()
        .map(|&hz| {
            let whole = hz / 1_000;
            let frac = hz % 1_000;
            if frac == 0 {
                whole.to_string()
            } else {
                let frac_str = format!("{frac:03}");
                let trimmed = frac_str.trim_end_matches('0');
                format!("{whole}.{trimmed}")
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("{list} kHz")
}

/// Resolves whether an embedded `attached_pic` stream should be selectively stream-copied
/// (`-map 0:<index> -c:v copy -disposition:v:0 attached_pic`) or stripped (`-vn`), emitting a
/// non-fatal warning when a source cover cannot be muxed safely.
pub(crate) fn resolve_cover_policy(probe: &AudioProbe, config: &JobConfig) -> CoverDecision {
    if config.strip_cover || !format_supports_cover(config.format) {
        return CoverDecision {
            strip_cover: true,
            copy_cover_stream_index: None,
            warning: None,
        };
    }

    let Some(cover) = &probe.cover_art else {
        return CoverDecision {
            strip_cover: true,
            copy_cover_stream_index: None,
            warning: None,
        };
    };

    let codec_ok = cover
        .codec
        .as_deref()
        .is_some_and(is_compatible_cover_codec);
    if !codec_ok {
        let codec_label = cover.codec.as_deref().unwrap_or("unknown");
        return CoverDecision {
            strip_cover: true,
            copy_cover_stream_index: None,
            warning: Some(format!(
                "skipping embedded cover art: image codec '{codec_label}' is incompatible with {} (only mjpeg/png are preserved)",
                config.format
            )),
        };
    }

    match cover.stream_index {
        Some(idx) => CoverDecision {
            strip_cover: false,
            copy_cover_stream_index: Some(idx),
            warning: None,
        },
        None => CoverDecision {
            strip_cover: true,
            copy_cover_stream_index: None,
            warning: Some(
                "skipping embedded cover art: exact attached_pic stream index is unknown"
                    .to_string(),
            ),
        },
    }
}

/// Builds a deterministic, validated [`ConversionPlan`] from source [`AudioProbe`],
/// user [`JobConfig`], and detected [`PlannerCapabilities`].
pub fn plan_conversion(
    probe: &AudioProbe,
    config: &JobConfig,
    caps: PlannerCapabilities,
) -> Result<PlannedConversion, PlanError> {
    validate_inputs(probe, config)?;

    let channels = resolve_channels(probe, config)?;
    let target_hz = resolve_sample_rate(probe.sample_rate, config.format, config.sample_rate)?;
    let has_loudnorm = config.loudnorm.is_some();
    // Because `af_loudnorm` always upsamples internally to 192 kHz, enabling loudnorm always
    // requires explicit `osr=<target_or_src_hz>` with `libsoxr` in the trailing `aresample`.
    let needs_resample = target_hz != probe.sample_rate || has_loudnorm;

    let has_optional_dsp = config.has_optional_dsp();
    let sample_altering_ops = channels.channel_summing || needs_resample || has_optional_dsp;

    let (target_sample_format, apply_dither) =
        resolve_bit_depth_and_dither(probe, config, sample_altering_ops)?;

    let target_layout = match config.channels {
        ChannelMode::Keep => probe.channel_layout.as_deref(),
        ChannelMode::Mono
        | ChannelMode::Left
        | ChannelMode::Right
        | ChannelMode::SingleChannel(_) => Some("mono"),
        ChannelMode::Stereo => Some("stereo"),
    };

    let encoder_spec = resolve_encoder_spec(
        config,
        target_hz,
        target_sample_format,
        channels.target_channels,
        target_layout,
        caps,
    )?;

    let cover = resolve_cover_policy(probe, config);

    let mut warnings = Vec::new();
    let mut filter_chain = Vec::with_capacity(6);

    // 1. Optional bit-exact single-channel extraction (`left`, `right`, `ch:<N>`).
    if let Some(pan) = channels.pan_filter {
        filter_chain.push(pan);
    }

    // 2. Leading float promotion before IIR high-pass / silence filters to prevent intermediate
    //    `s16p` truncation and hard clipping of phase overshoot.
    if config.highpass_hz.is_some() || config.trim_silence.is_some() {
        filter_chain.push("aformat=sample_fmts=dblp".to_string());
    }

    // 3. Optional 2-pole Butterworth high-pass filter.
    if let Some(hz) = config.highpass_hz {
        let hz_str = format_dsp_number(hz);
        filter_chain.push(format!("highpass=f={hz_str}:poles=2"));
        if !has_loudnorm && matches!(target_sample_format, Some(SampleFormat::Int(16 | 24))) {
            warnings.push(format!(
                "highpass filter ({hz_str} Hz) without --loudnorm on integer output may cause \
                 phase overshoot near 0 dBFS; gain is not altered automatically"
            ));
        }
    }

    // 4. Optional streaming O(1) silence trimming (`silenceremove`).
    if let Some(trim) = config.trim_silence {
        let db = format_dsp_number(trim.threshold_db);
        let dur = format_dsp_number(trim.duration_secs);
        filter_chain.push(format!(
            "silenceremove=start_periods=1:start_duration=0:start_threshold={db}dB:\
             stop_periods=-1:stop_duration={dur}s:stop_threshold={db}dB:detection=rms"
        ));
    }

    // 5. Optional EBU R128 loudness normalization (`loudnorm`).
    if let Some(ln) = config.loudnorm {
        let i = format_dsp_number(ln.target_lufs);
        let tp = format_dsp_number(ln.target_tp);
        let lra = format_dsp_number(ln.target_lra);
        filter_chain.push(format!("loudnorm=I={i}:TP={tp}:LRA={lra}"));
    }

    // 6. Unified trailing `aresample` (`osr`, `osf`, `ochl`, `soxr`, `dither_method`).
    let aresample = build_unified_aresample(
        AresampleParams {
            target_hz,
            needs_resample,
            osf: encoder_spec.osf,
            ochl: channels.ochl,
            format: config.format,
            target_sample_format,
            apply_dither,
            has_libsoxr: caps.has_libsoxr,
        },
        &mut warnings,
    );
    filter_chain.push(aresample);

    if let Some(cover_warning) = cover.warning {
        warnings.push(cover_warning);
    }

    let two_pass_loudnorm = matches!(
        config.loudnorm,
        Some(LoudnormConfig {
            mode: LoudnormMode::TwoPassLinear,
            ..
        })
    );

    let plan = ConversionPlan {
        encoder: encoder_spec.encoder.to_string(),
        container: config.format.extension().to_string(),
        sample_rate: target_hz,
        channels: channels.target_channels,
        sample_format: target_sample_format,
        bitrate_bps: encoder_spec.bitrate_bps,
        compression: encoder_spec.compression,
        filter_chain,
        codec_args: encoder_spec.codec_args,
        strip_cover: cover.strip_cover,
        copy_cover_stream_index: cover.copy_cover_stream_index,
        two_pass_loudnorm,
    };

    Ok(PlannedConversion { plan, warnings })
}

/// Validates and resolves format-sensitive parameters on a [`JobConfig`].
///
/// Parameters incompatible with `config.format` return an explicit [`PlanError`] when marked as
/// explicitly passed on CLI (`explicit.* == true`), and are silently cleared when inherited from
/// a preset or default (`explicit.* == false`, e.g. `ffbach -p voice -f wav`).
pub fn resolve_job_config(
    config: &JobConfig,
    explicit: ExplicitFormatFlags,
) -> Result<JobConfig, PlanError> {
    let mut resolved = config.clone();

    if resolved.delete_source && !resolved.in_place {
        return Err(PlanError::InvalidConfiguration {
            reason: "--delete-source requires --in-place".to_string(),
        });
    }

    if resolved.sample_rate == Some(0) {
        return Err(PlanError::InvalidConfiguration {
            reason: "target sample rate must be greater than 0 Hz".to_string(),
        });
    }

    if let Some(hz) = resolved.highpass_hz
        && (!hz.is_finite() || !(MIN_HIGHPASS_HZ..=MAX_HIGHPASS_HZ).contains(&hz))
    {
        return Err(PlanError::InvalidConfiguration {
            reason: format!(
                "--highpass frequency must be in {MIN_HIGHPASS_HZ}..={MAX_HIGHPASS_HZ} Hz, got {hz}"
            ),
        });
    }

    if let Some(trim) = resolved.trim_silence {
        if !trim.threshold_db.is_finite()
            || !(MIN_SILENCE_THRESHOLD_DB..=MAX_SILENCE_THRESHOLD_DB).contains(&trim.threshold_db)
        {
            return Err(PlanError::InvalidConfiguration {
                reason: format!(
                    "--silence-threshold must be in {MIN_SILENCE_THRESHOLD_DB}..={MAX_SILENCE_THRESHOLD_DB} dB, got {}",
                    trim.threshold_db
                ),
            });
        }
        if !trim.duration_secs.is_finite()
            || trim.duration_secs <= 0.0
            || trim.duration_secs > MAX_SILENCE_DURATION_SECS
        {
            return Err(PlanError::InvalidConfiguration {
                reason: format!(
                    "--silence-duration must be greater than 0s and at most {MAX_SILENCE_DURATION_SECS}s, got {}s",
                    trim.duration_secs
                ),
            });
        }
    }

    if let Some(ln) = resolved.loudnorm {
        if !ln.target_lufs.is_finite()
            || !(MIN_LOUDNORM_LUFS..=MAX_LOUDNORM_LUFS).contains(&ln.target_lufs)
        {
            return Err(PlanError::InvalidConfiguration {
                reason: format!(
                    "--lufs must be in {MIN_LOUDNORM_LUFS}..={MAX_LOUDNORM_LUFS} LUFS, got {}",
                    ln.target_lufs
                ),
            });
        }
        if !ln.target_tp.is_finite() || !(MIN_LOUDNORM_TP..=MAX_LOUDNORM_TP).contains(&ln.target_tp)
        {
            return Err(PlanError::InvalidConfiguration {
                reason: format!(
                    "--tp must be in {MIN_LOUDNORM_TP}..={MAX_LOUDNORM_TP} dBTP, got {}",
                    ln.target_tp
                ),
            });
        }
        if !ln.target_lra.is_finite()
            || !(MIN_LOUDNORM_LRA..=MAX_LOUDNORM_LRA).contains(&ln.target_lra)
        {
            return Err(PlanError::InvalidConfiguration {
                reason: format!(
                    "loudnorm LRA must be in {MIN_LOUDNORM_LRA}..={MAX_LOUDNORM_LRA} LU, got {}",
                    ln.target_lra
                ),
            });
        }
    }

    if let Some(rate) = resolved.sample_rate {
        let valid_rates = match resolved.format {
            TargetFormat::Wav | TargetFormat::Flac | TargetFormat::Alac => None,
            TargetFormat::Aac => Some(AAC_VALID_SAMPLE_RATES),
            TargetFormat::Mp3 => Some(MP3_VALID_SAMPLE_RATES),
            TargetFormat::Opus => Some(OPUS_VALID_SAMPLE_RATES),
        };
        if let Some(valid) = valid_rates
            && !valid.contains(&rate)
        {
            if explicit.sample_rate {
                return Err(PlanError::InvalidConfiguration {
                    reason: format!(
                        "sample rate {rate} Hz is not supported by {}; valid rates: {}",
                        resolved.format,
                        format_valid_rates_khz(valid)
                    ),
                });
            }
            resolved.sample_rate = None;
        }
    }

    if resolved.format.is_lossless() {
        if resolved.bitrate_kbps.is_some() {
            if explicit.bitrate {
                return Err(PlanError::UnsupportedCombination {
                    reason: format!(
                        "--bitrate is not applicable to lossless format {}",
                        resolved.format
                    ),
                });
            }
            resolved.bitrate_kbps = None;
        }

        if resolved.bit_depth == BitDepthMode::Float32 && resolved.format != TargetFormat::Wav {
            if explicit.bit_depth {
                return Err(PlanError::UnsupportedCombination {
                    reason: format!(
                        "--bits 32f (IEEE 32-bit float) is only supported on wav, not {}",
                        resolved.format
                    ),
                });
            }
            resolved.bit_depth = BitDepthMode::Auto;
        }

        match resolved.format {
            TargetFormat::Wav => {
                if resolved.compression.is_some() {
                    if explicit.compression {
                        return Err(PlanError::UnsupportedCombination {
                            reason: "--compression is only supported on flac and alac, not wav"
                                .to_string(),
                        });
                    }
                    resolved.compression = None;
                }
            }
            TargetFormat::Flac => {
                if let Some(level) = resolved.compression
                    && level > FLAC_MAX_COMPRESSION
                {
                    if explicit.compression {
                        return Err(PlanError::InvalidConfiguration {
                            reason: format!(
                                "FLAC --compression must be in 0..={FLAC_MAX_COMPRESSION}, got {level}"
                            ),
                        });
                    }
                    resolved.compression = None;
                }
            }
            TargetFormat::Alac => {
                if let Some(level) = resolved.compression
                    && level > ALAC_MAX_COMPRESSION
                {
                    if explicit.compression {
                        return Err(PlanError::InvalidConfiguration {
                            reason: format!(
                                "ALAC --compression must be in 0..={ALAC_MAX_COMPRESSION}, got {level}"
                            ),
                        });
                    }
                    resolved.compression = None;
                }
            }
            TargetFormat::Aac | TargetFormat::Mp3 | TargetFormat::Opus => unreachable!(),
        }
    } else {
        if explicit.bit_depth {
            return Err(PlanError::UnsupportedCombination {
                reason: format!(
                    "--bits is only supported on lossless formats (wav, flac, alac), not {}",
                    resolved.format
                ),
            });
        }
        if resolved.bit_depth != BitDepthMode::Auto {
            resolved.bit_depth = BitDepthMode::Auto;
        }

        if resolved.compression.is_some() {
            if explicit.compression {
                return Err(PlanError::UnsupportedCombination {
                    reason: format!(
                        "--compression is only supported on flac and alac, not {}",
                        resolved.format
                    ),
                });
            }
            resolved.compression = None;
        }

        if let Some(kbps) = resolved.bitrate_kbps
            && !(MIN_BITRATE_KBPS..=MAX_BITRATE_KBPS).contains(&kbps)
        {
            return Err(PlanError::InvalidConfiguration {
                reason: format!(
                    "--bitrate must be in {MIN_BITRATE_KBPS}..={MAX_BITRATE_KBPS} kbps, got {kbps}"
                ),
            });
        }
    }

    if resolved.format != TargetFormat::Aac || resolved.bitrate_kbps.is_some() {
        resolved.aac_fallback_bitrate_kbps = None;
    } else if let Some(kbps) = resolved.aac_fallback_bitrate_kbps
        && !(MIN_BITRATE_KBPS..=MAX_BITRATE_KBPS).contains(&kbps)
    {
        return Err(PlanError::InvalidConfiguration {
            reason: format!(
                "AAC fallback bitrate must be in {MIN_BITRATE_KBPS}..={MAX_BITRATE_KBPS} kbps, got {kbps}"
            ),
        });
    }

    Ok(resolved)
}

/// Strictly validates a standalone [`JobConfig`], treating any non-default format-sensitive field
/// as explicitly specified.
pub fn validate_job_config(config: &JobConfig) -> Result<(), PlanError> {
    let explicit = ExplicitFormatFlags {
        bit_depth: config.bit_depth != BitDepthMode::Auto,
        bitrate: config.bitrate_kbps.is_some(),
        compression: config.compression.is_some(),
        sample_rate: config.sample_rate.is_some(),
    };
    resolve_job_config(config, explicit).map(|_| ())
}

fn validate_inputs(probe: &AudioProbe, config: &JobConfig) -> Result<(), PlanError> {
    if probe.sample_rate == 0 {
        return Err(PlanError::InvalidConfiguration {
            reason: "source audio probe has invalid sample_rate 0 Hz".to_string(),
        });
    }
    if probe.channels == 0 {
        return Err(PlanError::InvalidConfiguration {
            reason: "source audio probe has invalid channel count 0".to_string(),
        });
    }

    validate_job_config(config)?;

    if let Some(hz) = config.highpass_hz {
        let nyquist = f64::from(probe.sample_rate) / 2.0;
        if hz >= nyquist {
            return Err(PlanError::UnsupportedCombination {
                reason: format!(
                    "--highpass {} Hz must be below Nyquist ({} Hz) for {} Hz source",
                    format_dsp_number(hz),
                    format_dsp_number(nyquist),
                    probe.sample_rate
                ),
            });
        }
    }

    Ok(())
}

fn resolve_channels(probe: &AudioProbe, config: &JobConfig) -> Result<ChannelDecision, PlanError> {
    let decision = match config.channels {
        ChannelMode::Keep => ChannelDecision {
            target_channels: probe.channels,
            pan_filter: None,
            ochl: None,
            channel_summing: false,
        },
        ChannelMode::Mono => ChannelDecision {
            target_channels: 1,
            pan_filter: None,
            ochl: Some("mono"),
            channel_summing: probe.channels != 1,
        },
        ChannelMode::Stereo => ChannelDecision {
            target_channels: 2,
            pan_filter: None,
            ochl: Some("stereo"),
            channel_summing: probe.channels != 2,
        },
        ChannelMode::Left => ChannelDecision {
            target_channels: 1,
            pan_filter: Some("pan=mono|c0=c0".to_string()),
            ochl: None,
            channel_summing: false,
        },
        ChannelMode::Right => {
            if probe.channels <= 1 {
                return Err(PlanError::UnsupportedCombination {
                    reason: format!(
                        "cannot extract right channel (ch:1) from a {}-channel source",
                        probe.channels
                    ),
                });
            }
            ChannelDecision {
                target_channels: 1,
                pan_filter: Some("pan=mono|c0=c1".to_string()),
                ochl: None,
                channel_summing: false,
            }
        }
        ChannelMode::SingleChannel(idx) => {
            if probe.channels <= idx {
                return Err(PlanError::UnsupportedCombination {
                    reason: format!(
                        "cannot extract channel ch:{idx} from a {}-channel source (valid indices: 0..{})",
                        probe.channels, probe.channels
                    ),
                });
            }
            ChannelDecision {
                target_channels: 1,
                pan_filter: Some(format!("pan=mono|c0=c{idx}")),
                ochl: None,
                channel_summing: false,
            }
        }
    };

    if config.format == TargetFormat::Mp3 && decision.target_channels > 2 {
        return Err(PlanError::UnsupportedCombination {
            reason: format!(
                "MP3 supports at most 2 channels, but source has {} channels with `-c keep`; \
                 specify `-c stereo` or `-m` to downmix explicitly",
                probe.channels
            ),
        });
    }

    Ok(decision)
}

fn resolve_sample_rate(
    src_hz: u32,
    format: TargetFormat,
    requested_hz: Option<u32>,
) -> Result<u32, PlanError> {
    let valid_rates = match format {
        TargetFormat::Wav | TargetFormat::Flac | TargetFormat::Alac => {
            return Ok(requested_hz.unwrap_or(src_hz));
        }
        TargetFormat::Aac => AAC_VALID_SAMPLE_RATES,
        TargetFormat::Mp3 => MP3_VALID_SAMPLE_RATES,
        TargetFormat::Opus => OPUS_VALID_SAMPLE_RATES,
    };

    if let Some(explicit_hz) = requested_hz {
        if valid_rates.contains(&explicit_hz) {
            return Ok(explicit_hz);
        }
        return Err(PlanError::InvalidConfiguration {
            reason: format!(
                "sample rate {explicit_hz} Hz is not supported by {format}; valid rates: {}",
                format_valid_rates_khz(valid_rates)
            ),
        });
    }

    if valid_rates.contains(&src_hz) {
        return Ok(src_hz);
    }

    let auto_hz = match format {
        TargetFormat::Opus => 48_000,
        TargetFormat::Aac => {
            if src_hz > 96_000 {
                96_000
            } else {
                *valid_rates
                    .iter()
                    .find(|&&rate| rate >= src_hz)
                    .unwrap_or(&96_000)
            }
        }
        TargetFormat::Mp3 => {
            if src_hz > 48_000 {
                48_000
            } else {
                *valid_rates
                    .iter()
                    .find(|&&rate| rate >= src_hz)
                    .unwrap_or(&48_000)
            }
        }
        TargetFormat::Wav | TargetFormat::Flac | TargetFormat::Alac => unreachable!(),
    };

    Ok(auto_hz)
}

fn resolve_bit_depth_and_dither(
    probe: &AudioProbe,
    config: &JobConfig,
    sample_altering_ops: bool,
) -> Result<(Option<SampleFormat>, bool), PlanError> {
    if !config.format.is_lossless() {
        let fmt = match config.format {
            TargetFormat::Opus => Some(SampleFormat::Float(32)),
            TargetFormat::Aac | TargetFormat::Mp3 => None,
            TargetFormat::Wav | TargetFormat::Flac | TargetFormat::Alac => unreachable!(),
        };
        return Ok((fmt, false));
    }

    let src_is_lossless_le_16 = !probe.is_lossy
        && matches!(probe.sample_format, Some(SampleFormat::Int(bits)) if bits <= 16);

    let (sample_fmt, apply_dither) = match config.bit_depth {
        BitDepthMode::Auto => {
            if src_is_lossless_le_16 {
                (SampleFormat::Int(16), sample_altering_ops)
            } else {
                (SampleFormat::Int(24), false)
            }
        }
        BitDepthMode::Bits16 => (
            SampleFormat::Int(16),
            !src_is_lossless_le_16 || sample_altering_ops,
        ),
        BitDepthMode::Bits24 => (SampleFormat::Int(24), false),
        BitDepthMode::Float32 => (SampleFormat::Float(32), false),
    };

    Ok((Some(sample_fmt), apply_dither))
}

fn resolve_encoder_spec(
    config: &JobConfig,
    target_hz: u32,
    target_sample_format: Option<SampleFormat>,
    target_channels: u16,
    target_channel_layout: Option<&str>,
    caps: PlannerCapabilities,
) -> Result<EncoderSpec, PlanError> {
    match config.format {
        TargetFormat::Wav => {
            let (encoder, osf) = match target_sample_format {
                Some(SampleFormat::Int(16)) => ("pcm_s16le", "s16"),
                Some(SampleFormat::Int(24)) => ("pcm_s24le", "s32"),
                Some(SampleFormat::Float(32)) => ("pcm_f32le", "flt"),
                other => {
                    return Err(PlanError::InvalidConfiguration {
                        reason: format!("unexpected WAV target sample format: {other:?}"),
                    });
                }
            };
            Ok(EncoderSpec {
                encoder,
                osf,
                bitrate_bps: None,
                compression: None,
                codec_args: vec!["-rf64".to_string(), "auto".to_string()],
            })
        }
        TargetFormat::Flac => {
            let mut codec_args = Vec::with_capacity(4);
            let osf = match target_sample_format {
                Some(SampleFormat::Int(16)) => "s16",
                Some(SampleFormat::Int(24)) => {
                    codec_args.push("-bits_per_raw_sample".to_string());
                    codec_args.push("24".to_string());
                    "s32"
                }
                other => {
                    return Err(PlanError::InvalidConfiguration {
                        reason: format!("unexpected FLAC target sample format: {other:?}"),
                    });
                }
            };
            let level = config.compression.unwrap_or(FLAC_DEFAULT_COMPRESSION);
            codec_args.push("-compression_level".to_string());
            codec_args.push(level.to_string());
            if config.loudnorm.is_some() {
                // `af_loudnorm` buffers up to 3s and flushes short inputs as a single giant EOF
                // frame (> 65535 samples at 48/96/192 kHz), causing FFmpeg's `flac` encoder to
                // abort with `invalid block size` unless an explicit FLAC-Subset `-frame_size`
                // is set.
                let flac_frame_size = if target_hz <= 48_000 { "4608" } else { "8192" };
                codec_args.push("-frame_size".to_string());
                codec_args.push(flac_frame_size.to_string());
            }

            Ok(EncoderSpec {
                encoder: "flac",
                osf,
                bitrate_bps: None,
                compression: Some(level),
                codec_args,
            })
        }
        TargetFormat::Alac => {
            let mut codec_args = Vec::with_capacity(6);
            let osf = match target_sample_format {
                Some(SampleFormat::Int(16)) => "s16p",
                Some(SampleFormat::Int(24)) => {
                    codec_args.push("-bits_per_raw_sample".to_string());
                    codec_args.push("24".to_string());
                    "s32p"
                }
                other => {
                    return Err(PlanError::InvalidConfiguration {
                        reason: format!("unexpected ALAC target sample format: {other:?}"),
                    });
                }
            };
            let level = config.compression.unwrap_or(ALAC_DEFAULT_COMPRESSION);
            codec_args.push("-compression_level".to_string());
            codec_args.push(level.to_string());
            codec_args.push("-movflags".to_string());
            codec_args.push("+faststart".to_string());

            Ok(EncoderSpec {
                encoder: "alac",
                osf,
                bitrate_bps: None,
                compression: Some(level),
                codec_args,
            })
        }
        TargetFormat::Aac => {
            let mut codec_args = Vec::with_capacity(4);
            let (encoder, osf, bitrate_bps) = if caps.has_libfdk_aac {
                if let Some(kbps) = config.bitrate_kbps {
                    codec_args.push("-b:a".to_string());
                    codec_args.push(format!("{kbps}k"));
                    ("libfdk_aac", "s16", Some(u64::from(kbps) * 1_000))
                } else {
                    codec_args.push("-vbr".to_string());
                    codec_args.push("5".to_string());
                    ("libfdk_aac", "s16", None)
                }
            } else {
                let kbps = config
                    .bitrate_kbps
                    .or(config.aac_fallback_bitrate_kbps)
                    .unwrap_or(AAC_NATIVE_DEFAULT_BITRATE_KBPS);
                codec_args.push("-b:a".to_string());
                codec_args.push(format!("{kbps}k"));
                ("aac", "fltp", Some(u64::from(kbps) * 1_000))
            };
            codec_args.push("-movflags".to_string());
            codec_args.push("+faststart".to_string());

            Ok(EncoderSpec {
                encoder,
                osf,
                bitrate_bps,
                compression: None,
                codec_args,
            })
        }
        TargetFormat::Mp3 => {
            let kbps = config.bitrate_kbps.unwrap_or(MP3_DEFAULT_BITRATE_KBPS);
            let codec_args = vec![
                "-b:a".to_string(),
                format!("{kbps}k"),
                "-compression_level".to_string(),
                "0".to_string(),
            ];
            Ok(EncoderSpec {
                encoder: "libmp3lame",
                osf: "fltp",
                bitrate_bps: Some(u64::from(kbps) * 1_000),
                compression: None,
                codec_args,
            })
        }
        TargetFormat::Opus => {
            let kbps = config
                .bitrate_kbps
                .unwrap_or_else(|| opus_default_bitrate_kbps(target_channels));
            let mut codec_args = vec![
                "-b:a".to_string(),
                format!("{kbps}k"),
                "-vbr".to_string(),
                "on".to_string(),
                "-compression_level".to_string(),
                "10".to_string(),
            ];
            if let Some(mapping_family) =
                opus_mapping_family(target_channels, target_channel_layout)
            {
                codec_args.push("-mapping_family".to_string());
                codec_args.push(mapping_family.to_string());
            }
            Ok(EncoderSpec {
                encoder: "libopus",
                osf: "flt",
                bitrate_bps: Some(u64::from(kbps) * 1_000),
                compression: None,
                codec_args,
            })
        }
    }
}

fn opus_default_bitrate_kbps(channels: u16) -> u32 {
    match channels {
        0 | 1 => 96,
        2 => 160,
        3 | 4 => 192,
        _ => 256,
    }
}

fn opus_mapping_family(channels: u16, channel_layout: Option<&str>) -> Option<&'static str> {
    if channels <= 2 {
        return None;
    }
    // RFC 7845 / libopus mapping family 1 accepts only standard Vorbis surround layouts;
    // non-Vorbis layouts (e.g. `5.1(side)`, `4.0`, `2.1`), unlabeled layouts, or > 8 channels
    // require mapping family 255 to avoid `Invalid argument` encoder errors.
    let is_vorbis_layout = matches!(
        (channels, channel_layout.map(str::trim)),
        (3, Some("3.0"))
            | (4, Some("quad"))
            | (5, Some("5.0"))
            | (6, Some("5.1"))
            | (7, Some("6.1"))
            | (8, Some("7.1"))
    );
    if is_vorbis_layout {
        Some("1")
    } else {
        Some("255")
    }
}

struct AresampleParams<'a> {
    target_hz: u32,
    needs_resample: bool,
    osf: &'a str,
    ochl: Option<&'a str>,
    format: TargetFormat,
    target_sample_format: Option<SampleFormat>,
    apply_dither: bool,
    has_libsoxr: bool,
}

fn build_unified_aresample(params: AresampleParams<'_>, warnings: &mut Vec<String>) -> String {
    let mut parts = Vec::with_capacity(5);
    if params.needs_resample {
        parts.push(format!("osr={}", params.target_hz));
    }
    parts.push(format!("osf={}", params.osf));
    if let Some(layout) = params.ochl {
        parts.push(format!("ochl={layout}"));
    }
    if params.needs_resample {
        if params.has_libsoxr {
            let high_precision = params.format.is_lossless()
                && matches!(
                    params.target_sample_format,
                    Some(SampleFormat::Int(24) | SampleFormat::Float(32))
                );
            let precision = if high_precision { 28 } else { 20 };
            parts.push(format!("resampler=soxr:precision={precision}"));
        } else {
            warnings.push(
                "libsoxr is unavailable in this FFmpeg build; falling back to native swr resampler"
                    .to_string(),
            );
        }
    }
    if params.apply_dither {
        parts.push("dither_method=triangular_hp".to_string());
    }

    format!("aresample={}", parts.join(":"))
}

#[cfg(test)]
#[path = "dsp_tests.rs"]
mod tests;
