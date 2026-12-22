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
mod tests {
    use proptest::prelude::*;
    use serde::de::DeserializeOwned;

    use super::*;
    use crate::contracts::{CoverArtInfo, ProbeSource};

    fn sample_probe(
        codec: &str,
        is_lossy: bool,
        sample_rate: u32,
        channels: u16,
        sample_format: Option<SampleFormat>,
    ) -> AudioProbe {
        AudioProbe {
            codec: codec.to_string(),
            is_lossy,
            container: "wav".to_string(),
            sample_rate,
            channels,
            channel_layout: match channels {
                1 => Some("mono".to_string()),
                2 => Some("stereo".to_string()),
                6 => Some("5.1".to_string()),
                _ => None,
            },
            sample_format,
            bitrate_bps: None,
            duration_secs: Some(1.0),
            file_size_bytes: 100_000,
            has_video_track: false,
            cover_art: None,
            mp4_faststart: None,
            probe_source: ProbeSource::Native,
        }
    }

    fn base_config(format: TargetFormat) -> JobConfig {
        JobConfig {
            format,
            ..JobConfig::default()
        }
    }

    fn assert_boundary_contract<T>()
    where
        T: 'static + Clone + Send + Sync + Serialize + DeserializeOwned,
    {
    }

    #[test]
    fn planner_types_are_owned_send_sync_serde() {
        assert_boundary_contract::<PlannerCapabilities>();
        assert_boundary_contract::<PlannedConversion>();
    }

    #[test]
    fn smart_auto_bit_depth_matrix() {
        let caps = PlannerCapabilities::default();

        // 1. Lossless <= 16-bit, no DSP -> pure 16-bit, NO dither.
        let p16 = sample_probe("pcm_s16le", false, 44_100, 2, Some(SampleFormat::Int(16)));
        let res = plan_conversion(&p16, &base_config(TargetFormat::Flac), caps).unwrap();
        assert_eq!(res.plan.sample_format, Some(SampleFormat::Int(16)));
        assert_eq!(res.plan.filter_chain, vec!["aresample=osf=s16"]);

        // 2. Lossless <= 16-bit + bit-exact pan (`left`/`right`/`ch:<N>`) -> pure 16-bit, NO dither.
        let mut cfg_right = base_config(TargetFormat::Alac);
        cfg_right.channels = ChannelMode::Right;
        let res = plan_conversion(&p16, &cfg_right, caps).unwrap();
        assert_eq!(res.plan.sample_format, Some(SampleFormat::Int(16)));
        assert_eq!(
            res.plan.filter_chain,
            vec!["pan=mono|c0=c1", "aresample=osf=s16p"]
        );

        // 3. Lossless <= 16-bit + downmix (`mono` on stereo) -> 16-bit WITH triangular_hp dither.
        let mut cfg_mono = base_config(TargetFormat::Flac);
        cfg_mono.channels = ChannelMode::Mono;
        let res = plan_conversion(&p16, &cfg_mono, caps).unwrap();
        assert_eq!(res.plan.sample_format, Some(SampleFormat::Int(16)));
        assert_eq!(
            res.plan.filter_chain,
            vec!["aresample=osf=s16:ochl=mono:dither_method=triangular_hp"]
        );

        // 4. Lossless <= 16-bit + resample -> 16-bit WITH SoX 20 + triangular_hp dither.
        let mut cfg_rs = base_config(TargetFormat::Wav);
        cfg_rs.sample_rate = Some(48_000);
        let res = plan_conversion(&p16, &cfg_rs, caps).unwrap();
        assert_eq!(res.plan.sample_format, Some(SampleFormat::Int(16)));
        assert_eq!(
            res.plan.filter_chain,
            vec![
                "aresample=osr=48000:osf=s16:resampler=soxr:precision=20:dither_method=triangular_hp"
            ]
        );

        // 5. Lossless 24-bit, float 32f, and lossy sources -> 24-bit WITHOUT dither.
        let p24 = sample_probe("pcm_s24le", false, 96_000, 2, Some(SampleFormat::Int(24)));
        let pf32 = sample_probe("pcm_f32le", false, 48_000, 2, Some(SampleFormat::Float(32)));
        let plossy = sample_probe("mp3", true, 44_100, 2, Some(SampleFormat::Float(32)));
        for probe in [&p24, &pf32, &plossy] {
            let res = plan_conversion(probe, &base_config(TargetFormat::Flac), caps).unwrap();
            assert_eq!(res.plan.sample_format, Some(SampleFormat::Int(24)));
            assert!(
                !res.plan
                    .audio_filtergraph()
                    .unwrap()
                    .contains("dither_method"),
                "24-bit output must not apply dither"
            );
        }

        // 6. Explicit --bits 16 on 24-bit/lossy -> 16-bit WITH dither; on 16-bit no-DSP -> NO dither.
        let mut cfg_16 = base_config(TargetFormat::Wav);
        cfg_16.bit_depth = BitDepthMode::Bits16;
        let res_from_24 = plan_conversion(&p24, &cfg_16, caps).unwrap();
        assert_eq!(
            res_from_24.plan.filter_chain,
            vec!["aresample=osf=s16:dither_method=triangular_hp"]
        );
        let res_from_16 = plan_conversion(&p16, &cfg_16, caps).unwrap();
        assert_eq!(res_from_16.plan.filter_chain, vec!["aresample=osf=s16"]);

        // 7. Explicit --bits 24 on 16-bit -> 24-bit without dither.
        let mut cfg_24 = base_config(TargetFormat::Flac);
        cfg_24.bit_depth = BitDepthMode::Bits24;
        let res_24 = plan_conversion(&p16, &cfg_24, caps).unwrap();
        assert_eq!(res_24.plan.sample_format, Some(SampleFormat::Int(24)));
        assert_eq!(res_24.plan.filter_chain, vec!["aresample=osf=s32"]);

        // 8. Explicit --bits 32f allowed on WAV, rejected on FLAC/ALAC/lossy.
        let mut cfg_32f = base_config(TargetFormat::Wav);
        cfg_32f.bit_depth = BitDepthMode::Float32;
        let res_wav_32f = plan_conversion(&p24, &cfg_32f, caps).unwrap();
        assert_eq!(res_wav_32f.plan.encoder, "pcm_f32le");
        assert_eq!(
            res_wav_32f.plan.sample_format,
            Some(SampleFormat::Float(32))
        );
        assert_eq!(res_wav_32f.plan.filter_chain, vec!["aresample=osf=flt"]);

        for invalid_fmt in [
            TargetFormat::Flac,
            TargetFormat::Alac,
            TargetFormat::Aac,
            TargetFormat::Mp3,
            TargetFormat::Opus,
        ] {
            let mut bad_cfg = base_config(invalid_fmt);
            bad_cfg.bit_depth = BitDepthMode::Float32;
            let err = plan_conversion(&p24, &bad_cfg, caps).unwrap_err();
            assert!(matches!(err, PlanError::UnsupportedCombination { .. }));
        }
    }

    #[test]
    fn lossless_codec_flags_and_raw_bits() {
        let caps = PlannerCapabilities::default();
        let p24 = sample_probe("pcm_s24le", false, 96_000, 2, Some(SampleFormat::Int(24)));

        // WAV 24-bit: pcm_s24le, osf=s32, explicit -rf64 auto.
        let wav = plan_conversion(&p24, &base_config(TargetFormat::Wav), caps).unwrap();
        assert_eq!(wav.plan.encoder, "pcm_s24le");
        assert_eq!(wav.plan.container, "wav");
        assert_eq!(wav.plan.codec_args, vec!["-rf64", "auto"]);
        assert_eq!(wav.plan.filter_chain, vec!["aresample=osf=s32"]);

        // FLAC 24-bit: s32 + -bits_per_raw_sample 24 + -compression_level 8.
        let flac = plan_conversion(&p24, &base_config(TargetFormat::Flac), caps).unwrap();
        assert_eq!(flac.plan.encoder, "flac");
        assert_eq!(flac.plan.compression, Some(8));
        assert_eq!(
            flac.plan.codec_args,
            vec!["-bits_per_raw_sample", "24", "-compression_level", "8"]
        );
        assert_eq!(flac.plan.filter_chain, vec!["aresample=osf=s32"]);

        // ALAC 24-bit: s32p + -bits_per_raw_sample 24 + -compression_level 2 + -movflags +faststart.
        let alac = plan_conversion(&p24, &base_config(TargetFormat::Alac), caps).unwrap();
        assert_eq!(alac.plan.encoder, "alac");
        assert_eq!(alac.plan.container, "m4a");
        assert_eq!(alac.plan.compression, Some(2));
        assert_eq!(
            alac.plan.codec_args,
            vec![
                "-bits_per_raw_sample",
                "24",
                "-compression_level",
                "2",
                "-movflags",
                "+faststart"
            ]
        );
        assert_eq!(alac.plan.filter_chain, vec!["aresample=osf=s32p"]);
    }

    #[test]
    fn lossy_sample_rate_tables_and_auto_resample() {
        let caps = PlannerCapabilities::default();

        // AAC: 192 kHz -> auto 96 kHz (SoX 20); 10 kHz -> nearest higher 11025 Hz; explicit 50 kHz -> error.
        let p192 = sample_probe("pcm_s24le", false, 192_000, 2, Some(SampleFormat::Int(24)));
        let aac_hi = plan_conversion(&p192, &base_config(TargetFormat::Aac), caps).unwrap();
        assert_eq!(aac_hi.plan.sample_rate, 96_000);
        assert_eq!(
            aac_hi.plan.filter_chain,
            vec!["aresample=osr=96000:osf=fltp:resampler=soxr:precision=20"]
        );

        let p10k = sample_probe("pcm_s16le", false, 10_000, 2, Some(SampleFormat::Int(16)));
        let aac_mid = plan_conversion(&p10k, &base_config(TargetFormat::Aac), caps).unwrap();
        assert_eq!(aac_mid.plan.sample_rate, 11_025);

        let mut bad_aac = base_config(TargetFormat::Aac);
        bad_aac.sample_rate = Some(50_000);
        assert!(matches!(
            plan_conversion(&p192, &bad_aac, caps),
            Err(PlanError::InvalidConfiguration { .. })
        ));

        // MP3: 96 kHz -> auto 48 kHz (SoX 20); 7350 Hz -> nearest higher 8000 Hz; explicit 96 kHz -> error.
        let p96 = sample_probe("pcm_s24le", false, 96_000, 2, Some(SampleFormat::Int(24)));
        let mp3_hi = plan_conversion(&p96, &base_config(TargetFormat::Mp3), caps).unwrap();
        assert_eq!(mp3_hi.plan.sample_rate, 48_000);
        assert_eq!(
            mp3_hi.plan.filter_chain,
            vec!["aresample=osr=48000:osf=fltp:resampler=soxr:precision=20"]
        );

        let p7350 = sample_probe("pcm_s16le", false, 7_350, 2, Some(SampleFormat::Int(16)));
        let mp3_low = plan_conversion(&p7350, &base_config(TargetFormat::Mp3), caps).unwrap();
        assert_eq!(mp3_low.plan.sample_rate, 8_000);

        let mut bad_mp3 = base_config(TargetFormat::Mp3);
        bad_mp3.sample_rate = Some(96_000);
        assert!(matches!(
            plan_conversion(&p96, &bad_mp3, caps),
            Err(PlanError::InvalidConfiguration { .. })
        ));

        // Opus: 44.1 kHz -> auto 48 kHz (SoX 20); 22.05 kHz -> auto 48 kHz; explicit 44.1 kHz -> error.
        let p44 = sample_probe("pcm_s16le", false, 44_100, 2, Some(SampleFormat::Int(16)));
        let opus_44 = plan_conversion(&p44, &base_config(TargetFormat::Opus), caps).unwrap();
        assert_eq!(opus_44.plan.sample_rate, 48_000);
        assert_eq!(
            opus_44.plan.filter_chain,
            vec!["aresample=osr=48000:osf=flt:resampler=soxr:precision=20"]
        );

        let p22 = sample_probe("pcm_s16le", false, 22_050, 2, Some(SampleFormat::Int(16)));
        let opus_22 = plan_conversion(&p22, &base_config(TargetFormat::Opus), caps).unwrap();
        assert_eq!(opus_22.plan.sample_rate, 48_000);

        let mut bad_opus = base_config(TargetFormat::Opus);
        bad_opus.sample_rate = Some(44_100);
        assert!(matches!(
            plan_conversion(&p44, &bad_opus, caps),
            Err(PlanError::InvalidConfiguration { .. })
        ));
    }

    #[test]
    fn mp3_multichannel_keep_error() {
        let caps = PlannerCapabilities::default();
        let p51 = sample_probe("pcm_s24le", false, 48_000, 6, Some(SampleFormat::Int(24)));

        let err = plan_conversion(&p51, &base_config(TargetFormat::Mp3), caps).unwrap_err();
        match err {
            PlanError::UnsupportedCombination { reason } => {
                assert!(reason.contains("-c stereo"), "reason was: {reason}");
                assert!(reason.contains("-m"), "reason was: {reason}");
            }
            other => panic!("expected UnsupportedCombination, got {other:?}"),
        }

        // Explicit stereo or mono downmix succeeds.
        let mut cfg_stereo = base_config(TargetFormat::Mp3);
        cfg_stereo.channels = ChannelMode::Stereo;
        let ok_stereo = plan_conversion(&p51, &cfg_stereo, caps).unwrap();
        assert_eq!(ok_stereo.plan.channels, 2);
        assert_eq!(
            ok_stereo.plan.filter_chain,
            vec!["aresample=osf=fltp:ochl=stereo"]
        );

        let mut cfg_mono = base_config(TargetFormat::Mp3);
        cfg_mono.channels = ChannelMode::Mono;
        let ok_mono = plan_conversion(&p51, &cfg_mono, caps).unwrap();
        assert_eq!(ok_mono.plan.channels, 1);
    }

    #[test]
    fn adaptive_libsoxr_and_swr_fallback() {
        let p96 = sample_probe("pcm_s24le", false, 96_000, 2, Some(SampleFormat::Int(24)));

        // Lossless 24-bit resample -> precision=28.
        let mut cfg_flac = base_config(TargetFormat::Flac);
        cfg_flac.sample_rate = Some(48_000);
        let res24 = plan_conversion(&p96, &cfg_flac, PlannerCapabilities::default()).unwrap();
        assert_eq!(
            res24.plan.filter_chain,
            vec!["aresample=osr=48000:osf=s32:resampler=soxr:precision=28"]
        );
        assert!(res24.warnings.is_empty());

        // WAV 32f resample -> precision=28.
        let mut cfg_32f = base_config(TargetFormat::Wav);
        cfg_32f.bit_depth = BitDepthMode::Float32;
        cfg_32f.sample_rate = Some(48_000);
        let res32f = plan_conversion(&p96, &cfg_32f, PlannerCapabilities::default()).unwrap();
        assert_eq!(
            res32f.plan.filter_chain,
            vec!["aresample=osr=48000:osf=flt:resampler=soxr:precision=28"]
        );

        // No resample -> no osr, no resampler=soxr.
        let no_rs = plan_conversion(
            &p96,
            &base_config(TargetFormat::Flac),
            PlannerCapabilities::default(),
        )
        .unwrap();
        assert_eq!(no_rs.plan.filter_chain, vec!["aresample=osf=s32"]);

        // Missing libsoxr -> fallback to native swr + warning.
        let no_soxr_caps = PlannerCapabilities {
            has_libsoxr: false,
            has_libfdk_aac: false,
            ..PlannerCapabilities::default()
        };
        let fallback = plan_conversion(&p96, &cfg_flac, no_soxr_caps).unwrap();
        assert_eq!(
            fallback.plan.filter_chain,
            vec!["aresample=osr=48000:osf=s32"]
        );
        assert_eq!(fallback.warnings.len(), 1);
        assert!(fallback.warnings[0].contains("libsoxr"));
    }

    #[test]
    fn aac_encoder_selection_and_opus_adaptive_bitrate() {
        let p48_st = sample_probe("pcm_s24le", false, 48_000, 2, Some(SampleFormat::Int(24)));

        // libfdk_aac default: -vbr 5 without -b:a.
        let fdk_caps = PlannerCapabilities {
            has_libsoxr: true,
            has_libfdk_aac: true,
            ..PlannerCapabilities::default()
        };
        let fdk = plan_conversion(&p48_st, &base_config(TargetFormat::Aac), fdk_caps).unwrap();
        assert_eq!(fdk.plan.encoder, "libfdk_aac");
        assert_eq!(fdk.plan.bitrate_bps, None);
        assert_eq!(
            fdk.plan.codec_args,
            vec!["-vbr", "5", "-movflags", "+faststart"]
        );
        assert_eq!(fdk.plan.filter_chain, vec!["aresample=osf=s16"]);

        // Native aac fallback: 320k CBR.
        let native = plan_conversion(
            &p48_st,
            &base_config(TargetFormat::Aac),
            PlannerCapabilities::default(),
        )
        .unwrap();
        assert_eq!(native.plan.encoder, "aac");
        assert_eq!(native.plan.bitrate_bps, Some(320_000));
        assert_eq!(
            native.plan.codec_args,
            vec!["-b:a", "320k", "-movflags", "+faststart"]
        );

        // Opus channel-adaptive bitrates + layout-aware mapping_family.
        for (ch, layout, expected_kbps, expect_mapping) in [
            (1u16, Some("mono"), 96u32, None),
            (2, Some("stereo"), 160, None),
            (3, Some("3.0"), 192, Some("1")),
            (3, Some("2.1"), 192, Some("255")),
            (4, Some("quad"), 192, Some("1")),
            (4, Some("4.0"), 192, Some("255")),
            (4, None, 192, Some("255")),
            (5, Some("5.0"), 256, Some("1")),
            (6, Some("5.1"), 256, Some("1")),
            (6, Some("5.1(side)"), 256, Some("255")),
            (7, Some("6.1"), 256, Some("1")),
            (8, Some("7.1"), 256, Some("1")),
            (10, None, 256, Some("255")),
        ] {
            let mut probe =
                sample_probe("pcm_s24le", false, 48_000, ch, Some(SampleFormat::Int(24)));
            probe.channel_layout = layout.map(ToOwned::to_owned);
            let res = plan_conversion(
                &probe,
                &base_config(TargetFormat::Opus),
                PlannerCapabilities::default(),
            )
            .unwrap();
            assert_eq!(res.plan.encoder, "libopus");
            assert_eq!(res.plan.bitrate_bps, Some(u64::from(expected_kbps) * 1_000));
            assert_eq!(res.plan.filter_chain, vec!["aresample=osf=flt"]);
            assert!(
                res.plan.codec_args.windows(2).any(|w| w == ["-vbr", "on"]),
                "Opus must enable VBR"
            );
            assert!(
                res.plan
                    .codec_args
                    .windows(2)
                    .any(|w| w == ["-compression_level", "10"]),
                "Opus must set compression_level 10"
            );
            if let Some(mf) = expect_mapping {
                assert!(
                    res.plan
                        .codec_args
                        .windows(2)
                        .any(|w| w == ["-mapping_family", mf]),
                    "expected -mapping_family {mf} for {ch}ch ({layout:?}): {:?}",
                    res.plan.codec_args
                );
            } else {
                assert!(
                    !res.plan.codec_args.iter().any(|a| a == "-mapping_family"),
                    "unexpected -mapping_family for {ch}ch ({layout:?})"
                );
            }
        }

        // Opus preserves native valid rates (e.g. 16 kHz) without resampling.
        let p16k = sample_probe("pcm_s16le", false, 16_000, 1, Some(SampleFormat::Int(16)));
        let opus_16k = plan_conversion(
            &p16k,
            &base_config(TargetFormat::Opus),
            PlannerCapabilities::default(),
        )
        .unwrap();
        assert_eq!(opus_16k.plan.sample_rate, 16_000);
        assert_eq!(opus_16k.plan.filter_chain, vec!["aresample=osf=flt"]);
        assert_eq!(opus_16k.plan.bitrate_bps, Some(96_000));
    }

    #[test]
    fn flexible_channels_and_cover_art_policy_matrix() {
        let caps = PlannerCapabilities::default();

        // 1. Flexible channels on 6-channel 24-bit WAV: ch:0..ch:5 succeed with bit-exact pan,
        //    ch:6 errors; right on mono errors; stereo upmix from 16-bit mono enables dither.
        let p51 = sample_probe("pcm_s24le", false, 48_000, 6, Some(SampleFormat::Int(24)));
        let mut cfg_ch5 = base_config(TargetFormat::Flac);
        cfg_ch5.channels = ChannelMode::SingleChannel(5);
        let res_ch5 = plan_conversion(&p51, &cfg_ch5, caps).unwrap();
        assert_eq!(res_ch5.plan.channels, 1);
        assert_eq!(
            res_ch5.plan.filter_chain,
            vec!["pan=mono|c0=c5", "aresample=osf=s32"]
        );

        let mut cfg_ch6 = base_config(TargetFormat::Flac);
        cfg_ch6.channels = ChannelMode::SingleChannel(6);
        assert!(matches!(
            plan_conversion(&p51, &cfg_ch6, caps),
            Err(PlanError::UnsupportedCombination { .. })
        ));

        let p16_mono = sample_probe("pcm_s16le", false, 44_100, 1, Some(SampleFormat::Int(16)));
        let mut cfg_right = base_config(TargetFormat::Wav);
        cfg_right.channels = ChannelMode::Right;
        assert!(matches!(
            plan_conversion(&p16_mono, &cfg_right, caps),
            Err(PlanError::UnsupportedCombination { .. })
        ));

        let mut cfg_stereo = base_config(TargetFormat::Flac);
        cfg_stereo.channels = ChannelMode::Stereo;
        let upmix = plan_conversion(&p16_mono, &cfg_stereo, caps).unwrap();
        assert_eq!(upmix.plan.channels, 2);
        assert_eq!(
            upmix.plan.filter_chain,
            vec!["aresample=osf=s16:ochl=stereo:dither_method=triangular_hp"]
        );

        // 2. Selective attached_pic passthrough on exact stream index (mjpeg / png) vs
        //    incompatible codecs (webp/bmp/gif) vs unknown stream_index vs strip_cover vs wav/opus.
        let mut probe_mjpeg = sample_probe("flac", false, 48_000, 2, Some(SampleFormat::Int(24)));
        probe_mjpeg.cover_art = Some(CoverArtInfo {
            stream_index: Some(2),
            codec: Some("mjpeg".to_string()),
        });

        for fmt in [
            TargetFormat::Flac,
            TargetFormat::Alac,
            TargetFormat::Aac,
            TargetFormat::Mp3,
        ] {
            let res = plan_conversion(&probe_mjpeg, &base_config(fmt), caps).unwrap();
            assert!(!res.plan.strip_cover, "cover must be preserved on {fmt:?}");
            assert_eq!(res.plan.copy_cover_stream_index, Some(2));
            assert!(res.warnings.is_empty());

            let mut stripped_cfg = base_config(fmt);
            stripped_cfg.strip_cover = true;
            let stripped = plan_conversion(&probe_mjpeg, &stripped_cfg, caps).unwrap();
            assert!(stripped.plan.strip_cover);
            assert_eq!(stripped.plan.copy_cover_stream_index, None);
            assert!(stripped.warnings.is_empty());
        }

        // WAV and Opus always force -vn without warning.
        for fmt in [TargetFormat::Wav, TargetFormat::Opus] {
            let res = plan_conversion(&probe_mjpeg, &base_config(fmt), caps).unwrap();
            assert!(res.plan.strip_cover);
            assert_eq!(res.plan.copy_cover_stream_index, None);
            assert!(res.warnings.is_empty());
        }

        // PNG cover preserved on exact stream index.
        let mut probe_png = probe_mjpeg.clone();
        probe_png.cover_art = Some(CoverArtInfo {
            stream_index: Some(1),
            codec: Some("png".to_string()),
        });
        let png_res = plan_conversion(&probe_png, &base_config(TargetFormat::Mp3), caps).unwrap();
        assert!(!png_res.plan.strip_cover);
        assert_eq!(png_res.plan.copy_cover_stream_index, Some(1));
        assert!(png_res.warnings.is_empty());

        // Incompatible image codecs (webp, bmp, gif) -> skip cover with Warning, never fail.
        for bad_codec in ["webp", "bmp", "gif"] {
            let mut probe_bad = probe_mjpeg.clone();
            probe_bad.cover_art = Some(CoverArtInfo {
                stream_index: Some(1),
                codec: Some(bad_codec.to_string()),
            });
            let res = plan_conversion(&probe_bad, &base_config(TargetFormat::Flac), caps).unwrap();
            assert!(res.plan.strip_cover);
            assert_eq!(res.plan.copy_cover_stream_index, None);
            assert!(
                res.warnings
                    .iter()
                    .any(|w| w.contains(bad_codec) && w.contains("cover art")),
                "expected incompatible cover warning for {bad_codec}, got: {:?}",
                res.warnings
            );
        }

        // Unknown stream_index -> never blindly map 0:v:0; skip with Warning.
        let mut probe_unknown_idx = probe_mjpeg;
        probe_unknown_idx.cover_art = Some(CoverArtInfo {
            stream_index: None,
            codec: Some("mjpeg".to_string()),
        });
        let res_unknown =
            plan_conversion(&probe_unknown_idx, &base_config(TargetFormat::Alac), caps).unwrap();
        assert!(res_unknown.plan.strip_cover);
        assert_eq!(res_unknown.plan.copy_cover_stream_index, None);
        assert!(
            res_unknown
                .warnings
                .iter()
                .any(|w| w.contains("stream index"))
        );
    }

    #[test]
    fn resolve_job_config_explicit_errors_vs_preset_ignore() {
        // Explicit `--bits 32f` on FLAC/ALAC fails; on WAV succeeds.
        let mut flac_32f = base_config(TargetFormat::Flac);
        flac_32f.bit_depth = BitDepthMode::Float32;
        assert!(matches!(
            resolve_job_config(
                &flac_32f,
                ExplicitFormatFlags {
                    bit_depth: true,
                    ..Default::default()
                }
            ),
            Err(PlanError::UnsupportedCombination { .. })
        ));
        let mut wav_32f = base_config(TargetFormat::Wav);
        wav_32f.bit_depth = BitDepthMode::Float32;
        assert!(
            resolve_job_config(
                &wav_32f,
                ExplicitFormatFlags {
                    bit_depth: true,
                    ..Default::default()
                }
            )
            .is_ok()
        );

        // Explicit `--bits auto` or `--bits 24` on lossy fails.
        for lossy in [TargetFormat::Mp3, TargetFormat::Aac, TargetFormat::Opus] {
            let mut cfg_auto = base_config(lossy);
            cfg_auto.bit_depth = BitDepthMode::Auto;
            assert!(matches!(
                resolve_job_config(
                    &cfg_auto,
                    ExplicitFormatFlags {
                        bit_depth: true,
                        ..Default::default()
                    }
                ),
                Err(PlanError::UnsupportedCombination { .. })
            ));
            // Without explicit `--bits`, default `Auto` on lossy is valid.
            assert!(resolve_job_config(&cfg_auto, ExplicitFormatFlags::default()).is_ok());
        }

        // Explicit `--bitrate` on lossless fails; out-of-range bitrate on lossy fails.
        let mut wav_br = base_config(TargetFormat::Wav);
        wav_br.bitrate_kbps = Some(192);
        assert!(matches!(
            resolve_job_config(
                &wav_br,
                ExplicitFormatFlags {
                    bitrate: true,
                    ..Default::default()
                }
            ),
            Err(PlanError::UnsupportedCombination { .. })
        ));

        for bad_kbps in [0u32, 11, 513] {
            let mut mp3_br = base_config(TargetFormat::Mp3);
            mp3_br.bitrate_kbps = Some(bad_kbps);
            assert!(matches!(
                resolve_job_config(
                    &mp3_br,
                    ExplicitFormatFlags {
                        bitrate: true,
                        ..Default::default()
                    }
                ),
                Err(PlanError::InvalidConfiguration { .. })
            ));
        }

        // Explicit `--compression` on non-FLAC/ALAC fails; out-of-range FLAC/ALAC fails.
        for bad_fmt in [
            TargetFormat::Wav,
            TargetFormat::Mp3,
            TargetFormat::Aac,
            TargetFormat::Opus,
        ] {
            let mut cfg = base_config(bad_fmt);
            cfg.compression = Some(2);
            assert!(matches!(
                resolve_job_config(
                    &cfg,
                    ExplicitFormatFlags {
                        compression: true,
                        ..Default::default()
                    }
                ),
                Err(PlanError::UnsupportedCombination { .. })
            ));
        }

        let mut bad_flac_comp = base_config(TargetFormat::Flac);
        bad_flac_comp.compression = Some(13);
        assert!(matches!(
            resolve_job_config(
                &bad_flac_comp,
                ExplicitFormatFlags {
                    compression: true,
                    ..Default::default()
                }
            ),
            Err(PlanError::InvalidConfiguration { .. })
        ));

        let mut bad_alac_comp = base_config(TargetFormat::Alac);
        bad_alac_comp.compression = Some(3);
        assert!(matches!(
            resolve_job_config(
                &bad_alac_comp,
                ExplicitFormatFlags {
                    compression: true,
                    ..Default::default()
                }
            ),
            Err(PlanError::InvalidConfiguration { .. })
        ));

        // Explicit invalid lossy sample rate fails pre-probe.
        let mut bad_opus_rate = base_config(TargetFormat::Opus);
        bad_opus_rate.sample_rate = Some(44_100);
        assert!(matches!(
            resolve_job_config(
                &bad_opus_rate,
                ExplicitFormatFlags {
                    sample_rate: true,
                    ..Default::default()
                }
            ),
            Err(PlanError::InvalidConfiguration { .. })
        ));

        // Preset-inherited (`explicit = false`) incompatible parameters are silently cleared
        // when overridden by `-f` (e.g. `ffbach -p voice -f wav` or `ffbach -p archive -f mp3`).
        let preset_voice_as_wav = JobConfig {
            format: TargetFormat::Wav,
            bitrate_kbps: Some(96),
            compression: Some(8),
            ..JobConfig::default()
        };
        let resolved_wav =
            resolve_job_config(&preset_voice_as_wav, ExplicitFormatFlags::default()).unwrap();
        assert_eq!(resolved_wav.bitrate_kbps, None);
        assert_eq!(resolved_wav.compression, None);

        let preset_archive_as_mp3 = JobConfig {
            format: TargetFormat::Mp3,
            bit_depth: BitDepthMode::Bits24,
            compression: Some(8),
            sample_rate: Some(96_000),
            ..JobConfig::default()
        };
        let resolved_mp3 =
            resolve_job_config(&preset_archive_as_mp3, ExplicitFormatFlags::default()).unwrap();
        assert_eq!(resolved_mp3.bit_depth, BitDepthMode::Auto);
        assert_eq!(resolved_mp3.compression, None);
        assert_eq!(resolved_mp3.sample_rate, None);

        let preset_flac_as_alac = JobConfig {
            format: TargetFormat::Alac,
            compression: Some(8),
            bit_depth: BitDepthMode::Float32,
            ..JobConfig::default()
        };
        let resolved_alac =
            resolve_job_config(&preset_flac_as_alac, ExplicitFormatFlags::default()).unwrap();
        assert_eq!(resolved_alac.compression, None);
        assert_eq!(resolved_alac.bit_depth, BitDepthMode::Auto);
    }

    fn arb_sample_format() -> impl Strategy<Value = Option<SampleFormat>> {
        prop_oneof![
            Just(None),
            Just(Some(SampleFormat::Int(8))),
            Just(Some(SampleFormat::Int(16))),
            Just(Some(SampleFormat::Int(24))),
            Just(Some(SampleFormat::Int(32))),
            Just(Some(SampleFormat::Float(32))),
            Just(Some(SampleFormat::Float(64))),
        ]
    }

    fn arb_target_format() -> impl Strategy<Value = TargetFormat> {
        prop_oneof![
            Just(TargetFormat::Wav),
            Just(TargetFormat::Flac),
            Just(TargetFormat::Alac),
            Just(TargetFormat::Aac),
            Just(TargetFormat::Mp3),
            Just(TargetFormat::Opus),
        ]
    }

    fn arb_bit_depth() -> impl Strategy<Value = BitDepthMode> {
        prop_oneof![
            Just(BitDepthMode::Auto),
            Just(BitDepthMode::Bits16),
            Just(BitDepthMode::Bits24),
            Just(BitDepthMode::Float32),
        ]
    }

    fn arb_channel_mode() -> impl Strategy<Value = ChannelMode> {
        prop_oneof![
            Just(ChannelMode::Keep),
            Just(ChannelMode::Mono),
            Just(ChannelMode::Stereo),
            Just(ChannelMode::Left),
            Just(ChannelMode::Right),
            (0u16..10u16).prop_map(ChannelMode::SingleChannel),
        ]
    }

    fn arb_cover_art() -> impl Strategy<Value = Option<CoverArtInfo>> {
        prop_oneof![
            Just(None),
            Just(Some(CoverArtInfo {
                stream_index: Some(1),
                codec: Some("mjpeg".to_string()),
            })),
            Just(Some(CoverArtInfo {
                stream_index: Some(2),
                codec: Some("png".to_string()),
            })),
            Just(Some(CoverArtInfo {
                stream_index: Some(1),
                codec: Some("webp".to_string()),
            })),
            Just(Some(CoverArtInfo {
                stream_index: None,
                codec: Some("mjpeg".to_string()),
            })),
        ]
    }

    fn arb_channel_layout() -> impl Strategy<Value = Option<String>> {
        prop_oneof![
            Just(None),
            Just(Some("mono".to_string())),
            Just(Some("stereo".to_string())),
            Just(Some("3.0".to_string())),
            Just(Some("quad".to_string())),
            Just(Some("4.0".to_string())),
            Just(Some("5.1".to_string())),
            Just(Some("5.1(side)".to_string())),
            Just(Some("7.1".to_string())),
        ]
    }

    proptest! {
        #[test]
        fn prop_planner_invariants(
            is_lossy in any::<bool>(),
            src_rate in prop_oneof![
                Just(0u32),
                Just(7_350u32),
                Just(8_000u32),
                Just(10_000u32),
                Just(22_050u32),
                Just(44_100u32),
                Just(48_000u32),
                Just(96_000u32),
                Just(192_000u32),
                1_000u32..384_000u32,
            ],
            src_channels in 0u16..10u16,
            src_layout in arb_channel_layout(),
            src_fmt in arb_sample_format(),
            cover_art in arb_cover_art(),
            target_format in arb_target_format(),
            req_rate in prop_oneof![
                Just(None),
                Just(Some(0u32)),
                Just(Some(16_000u32)),
                Just(Some(44_100u32)),
                Just(Some(48_000u32)),
                Just(Some(96_000u32)),
                Just(Some(50_000u32)),
            ],
            bit_depth in arb_bit_depth(),
            channels in arb_channel_mode(),
            bitrate_kbps in prop_oneof![Just(None), Just(Some(0u32)), Just(Some(192u32))],
            compression in prop_oneof![Just(None), Just(Some(0u8)), Just(Some(2u8)), Just(Some(8u8)), Just(Some(15u8))],
            strip_cover in any::<bool>(),
            has_libsoxr in any::<bool>(),
            has_libfdk_aac in any::<bool>(),
        ) {
            let mut probe = sample_probe("src", is_lossy, src_rate, src_channels, src_fmt);
            probe.channel_layout = src_layout;
            probe.cover_art = cover_art.clone();
            let config = JobConfig {
                format: target_format,
                sample_rate: req_rate,
                bit_depth,
                channels,
                bitrate_kbps,
                compression,
                strip_cover,
                ..JobConfig::default()
            };
            let caps = PlannerCapabilities {
                has_libsoxr,
                has_libfdk_aac,
                ..PlannerCapabilities::default()
            };

            match plan_conversion(&probe, &config, caps) {
                Ok(PlannedConversion { plan, warnings }) => {
                    prop_assert!(src_rate > 0 && src_channels > 0);
                    prop_assert!(plan.sample_rate > 0);
                    prop_assert!(plan.channels > 0);

                    // Final filter is always unified aresample with explicit osf=.
                    let last_filter = plan.filter_chain.last().expect("filter_chain non-empty");
                    prop_assert!(last_filter.starts_with("aresample="));
                    prop_assert!(last_filter.contains("osf="));

                    // Resampling flags appear iff target rate differs from source rate.
                    let rate_changed = plan.sample_rate != src_rate;
                    prop_assert_eq!(last_filter.contains("osr="), rate_changed);
                    prop_assert_eq!(
                        last_filter.contains("resampler=soxr"),
                        rate_changed && has_libsoxr
                    );
                    if rate_changed && !has_libsoxr {
                        prop_assert!(warnings.iter().any(|w| w.contains("libsoxr")));
                    }

                    // Cover-art invariants.
                    if strip_cover || matches!(target_format, TargetFormat::Wav | TargetFormat::Opus) {
                        prop_assert!(plan.strip_cover);
                        prop_assert_eq!(plan.copy_cover_stream_index, None);
                    }
                    if let Some(idx) = plan.copy_cover_stream_index {
                        prop_assert!(!plan.strip_cover);
                        prop_assert!(format_supports_cover(target_format));
                        let c = cover_art.as_ref().expect("cover_art present when stream copied");
                        prop_assert_eq!(c.stream_index, Some(idx));
                        prop_assert!(matches!(c.codec.as_deref(), Some("mjpeg" | "png")));
                    }

                    // Format-specific invariants.
                    match target_format {
                        TargetFormat::Wav => {
                            prop_assert!(plan.codec_args.windows(2).any(|w| w == ["-rf64", "auto"]));
                        }
                        TargetFormat::Flac => {
                            if plan.sample_format == Some(SampleFormat::Int(24)) {
                                prop_assert!(plan.codec_args.windows(2).any(|w| w == ["-bits_per_raw_sample", "24"]));
                                prop_assert!(last_filter.contains("osf=s32"));
                            } else {
                                prop_assert_eq!(plan.sample_format, Some(SampleFormat::Int(16)));
                                prop_assert!(last_filter.contains("osf=s16"));
                            }
                        }
                        TargetFormat::Alac => {
                            prop_assert!(plan.codec_args.windows(2).any(|w| w == ["-movflags", "+faststart"]));
                            if plan.sample_format == Some(SampleFormat::Int(24)) {
                                prop_assert!(plan.codec_args.windows(2).any(|w| w == ["-bits_per_raw_sample", "24"]));
                                prop_assert!(last_filter.contains("osf=s32p"));
                            } else {
                                prop_assert_eq!(plan.sample_format, Some(SampleFormat::Int(16)));
                                prop_assert!(last_filter.contains("osf=s16p"));
                            }
                        }
                        TargetFormat::Aac => {
                            prop_assert!(AAC_VALID_SAMPLE_RATES.contains(&plan.sample_rate));
                            prop_assert!(plan.codec_args.windows(2).any(|w| w == ["-movflags", "+faststart"]));
                            if has_libfdk_aac && bitrate_kbps.is_none() {
                                prop_assert!(plan.codec_args.windows(2).any(|w| w == ["-vbr", "5"]));
                                prop_assert!(!plan.codec_args.iter().any(|a| a == "-b:a"));
                            }
                        }
                        TargetFormat::Mp3 => {
                            prop_assert!(MP3_VALID_SAMPLE_RATES.contains(&plan.sample_rate));
                            prop_assert!(plan.channels <= 2);
                        }
                        TargetFormat::Opus => {
                            prop_assert!(OPUS_VALID_SAMPLE_RATES.contains(&plan.sample_rate));
                            prop_assert!(last_filter.contains("osf=flt"));
                            if plan.channels > 2 {
                                prop_assert!(
                                    plan.codec_args.windows(2).any(|w| w == ["-mapping_family", "1"] || w == ["-mapping_family", "255"]),
                                    "multichannel Opus must specify valid mapping_family"
                                );
                            } else {
                                prop_assert!(!plan.codec_args.iter().any(|a| a == "-mapping_family"));
                            }
                        }
                    }

        // Dither is only ever enabled on 16-bit lossless outputs.
                    if last_filter.contains("dither_method=triangular_hp") {
                        prop_assert!(target_format.is_lossless());
                        prop_assert_eq!(plan.sample_format, Some(SampleFormat::Int(16)));
                    }
                }
                Err(_) => {
                    // Rejections must happen cleanly without panics.
                }
            }
        }

        #[test]
        fn prop_unified_filtergraph_invariants(
            is_lossy in any::<bool>(),
            src_rate in prop_oneof![
                Just(8_000u32),
                Just(22_050u32),
                Just(44_100u32),
                Just(48_000u32),
                Just(96_000u32),
            ],
            src_channels in 1u16..=6u16,
            src_fmt in arb_sample_format(),
            target_format in arb_target_format(),
            bit_depth in arb_bit_depth(),
            channels in arb_channel_mode(),
            highpass_hz in prop_oneof![
                Just(None),
                Just(Some(80.0)),
                Just(Some(120.5)),
                Just(Some(5_000.0)),
            ],
            trim_silence in prop_oneof![
                Just(None),
                Just(Some(crate::contracts::SilenceTrimConfig::default())),
                Just(Some(crate::contracts::SilenceTrimConfig {
                    threshold_db: -42.5,
                    duration_secs: 0.75,
                })),
            ],
            loudnorm in prop_oneof![
                Just(None),
                Just(Some(LoudnormConfig::one_pass())),
                Just(Some(LoudnormConfig::two_pass_linear())),
            ],
            has_libsoxr in any::<bool>(),
        ) {
            let probe = sample_probe("src", is_lossy, src_rate, src_channels, src_fmt);
            let config = JobConfig {
                format: target_format,
                bit_depth,
                channels,
                highpass_hz,
                trim_silence,
                loudnorm,
                ..JobConfig::default()
            };
            let caps = PlannerCapabilities {
                has_libsoxr,
                has_libfdk_aac: false,
                ..PlannerCapabilities::default()
            };

            if let Ok(PlannedConversion { plan, warnings }) = plan_conversion(&probe, &config, caps) {
                let chain = &plan.filter_chain;
                let idx_pan = chain.iter().position(|s| s.starts_with("pan="));
                let idx_aformat = chain.iter().position(|s| s == "aformat=sample_fmts=dblp");
                let idx_hp = chain.iter().position(|s| s.starts_with("highpass="));
                let idx_trim = chain.iter().position(|s| s.starts_with("silenceremove="));
                let idx_ln = chain.iter().position(|s| s.starts_with("loudnorm="));
                let idx_ar = chain.iter().position(|s| s.starts_with("aresample=")).expect("aresample always last");
                prop_assert_eq!(idx_ar, chain.len() - 1);

                // Exact float-promotion trigger: iff highpass or silenceremove is active.
                prop_assert_eq!(idx_aformat.is_some(), highpass_hz.is_some() || trim_silence.is_some());
                prop_assert_eq!(idx_hp.is_some(), highpass_hz.is_some());
                prop_assert_eq!(idx_trim.is_some(), trim_silence.is_some());
                prop_assert_eq!(idx_ln.is_some(), loudnorm.is_some());

                // Monotonic stage ordering across all present stages.
                let present_indices: Vec<usize> = [idx_pan, idx_aformat, idx_hp, idx_trim, idx_ln, Some(idx_ar)]
                    .into_iter()
                    .flatten()
                    .collect();
                for pair in present_indices.windows(2) {
                    prop_assert!(pair[0] < pair[1], "stage order violated in {:?}", chain);
                }

                // 192 kHz loudnorm constraint: osr= and libsoxr (if available) ALWAYS enforced.
                let last = &chain[idx_ar];
                let expected_resample = plan.sample_rate != src_rate || loudnorm.is_some();
                prop_assert_eq!(last.contains(&format!("osr={}", plan.sample_rate)), expected_resample);
                prop_assert_eq!(last.contains("resampler=soxr"), expected_resample && has_libsoxr);

                // Phase overshoot warning strictly iff highpass without loudnorm on integer 16/24-bit output.
                let expect_overshoot_warn = highpass_hz.is_some()
                    && loudnorm.is_none()
                    && matches!(plan.sample_format, Some(SampleFormat::Int(16 | 24)));
                prop_assert_eq!(
                    warnings.iter().any(|w| w.contains("phase overshoot")),
                    expect_overshoot_warn
                );

                // 2-pass flag matches LoudnormMode::TwoPassLinear.
                prop_assert_eq!(
                    plan.two_pass_loudnorm,
                    matches!(loudnorm, Some(LoudnormConfig { mode: LoudnormMode::TwoPassLinear, .. }))
                );

                // 16-bit lossless with any optional DSP must apply triangular_hp dither.
                if config.has_optional_dsp()
                    && target_format.is_lossless()
                    && plan.sample_format == Some(SampleFormat::Int(16))
                {
                    prop_assert!(last.contains("dither_method=triangular_hp"));
                }
            }
        }
    }

    #[test]
    fn unified_filtergraph_stage_order_and_float_promotion() {
        let caps = PlannerCapabilities::default();
        let p16 = sample_probe("pcm_s16le", false, 44_100, 2, Some(SampleFormat::Int(16)));

        // Full chain: pan + aformat + highpass + silenceremove + loudnorm + aresample.
        let mut full_cfg = base_config(TargetFormat::Flac);
        full_cfg.channels = ChannelMode::Left;
        full_cfg.highpass_hz = Some(80.0);
        full_cfg.trim_silence = Some(crate::contracts::SilenceTrimConfig::default());
        full_cfg.loudnorm = Some(LoudnormConfig::two_pass_linear());

        let planned = plan_conversion(&p16, &full_cfg, caps).unwrap();
        assert!(planned.plan.two_pass_loudnorm);
        assert!(planned.warnings.is_empty());
        assert_eq!(
            planned.plan.filter_chain,
            vec![
                "pan=mono|c0=c0",
                "aformat=sample_fmts=dblp",
                "highpass=f=80:poles=2",
                "silenceremove=start_periods=1:start_duration=0:start_threshold=-50dB:stop_periods=-1:stop_duration=0.5s:stop_threshold=-50dB:detection=rms",
                "loudnorm=I=-16:TP=-1.5:LRA=11",
                "aresample=osr=44100:osf=s16:resampler=soxr:precision=20:dither_method=triangular_hp",
            ]
        );

        // Loudnorm alone does NOT insert `aformat=sample_fmts=dblp`, but ALWAYS enforces osr + soxr + dither.
        let mut ln_only = base_config(TargetFormat::Flac);
        ln_only.loudnorm = Some(LoudnormConfig::one_pass());
        let ln_planned = plan_conversion(&p16, &ln_only, caps).unwrap();
        assert!(!ln_planned.plan.two_pass_loudnorm);
        assert_eq!(
            ln_planned.plan.filter_chain,
            vec![
                "loudnorm=I=-16:TP=-1.5:LRA=11",
                "aresample=osr=44100:osf=s16:resampler=soxr:precision=20:dither_method=triangular_hp",
            ]
        );

        // Trim silence alone inserts leading float promotion and 16-bit dither.
        let mut trim_only = base_config(TargetFormat::Wav);
        trim_only.trim_silence = Some(crate::contracts::SilenceTrimConfig {
            threshold_db: -42.5,
            duration_secs: 0.75,
        });
        let trim_planned = plan_conversion(&p16, &trim_only, caps).unwrap();
        assert_eq!(
            trim_planned.plan.filter_chain,
            vec![
                "aformat=sample_fmts=dblp",
                "silenceremove=start_periods=1:start_duration=0:start_threshold=-42.5dB:stop_periods=-1:stop_duration=0.75s:stop_threshold=-42.5dB:detection=rms",
                "aresample=osf=s16:dither_method=triangular_hp",
            ]
        );
        assert!(trim_planned.warnings.is_empty());
    }

    #[test]
    fn highpass_phase_overshoot_warning_and_validation_policy() {
        let caps = PlannerCapabilities::default();
        let p16 = sample_probe("pcm_s16le", false, 44_100, 2, Some(SampleFormat::Int(16)));
        let p24 = sample_probe("pcm_s24le", false, 96_000, 2, Some(SampleFormat::Int(24)));

        // Integer 16-bit and 24-bit without loudnorm -> explicit phase overshoot warning.
        for (probe, fmt) in [(&p16, TargetFormat::Flac), (&p24, TargetFormat::Alac)] {
            let mut cfg = base_config(fmt);
            cfg.highpass_hz = Some(80.0);
            let res = plan_conversion(probe, &cfg, caps).unwrap();
            assert!(
                res.warnings.iter().any(|w| w.contains("phase overshoot")),
                "expected overshoot warning for {:?}, got {:?}",
                fmt,
                res.warnings
            );
        }

        // WAV 32f without loudnorm -> NO overshoot warning.
        let mut wav32f = base_config(TargetFormat::Wav);
        wav32f.bit_depth = BitDepthMode::Float32;
        wav32f.highpass_hz = Some(80.0);
        let res_32f = plan_conversion(&p24, &wav32f, caps).unwrap();
        assert!(res_32f.warnings.is_empty());

        // Integer with loudnorm -> NO overshoot warning.
        let mut hp_ln = base_config(TargetFormat::Flac);
        hp_ln.highpass_hz = Some(80.0);
        hp_ln.loudnorm = Some(LoudnormConfig::one_pass());
        let res_hp_ln = plan_conversion(&p24, &hp_ln, caps).unwrap();
        assert!(res_hp_ln.warnings.is_empty());

        // High-pass >= Nyquist rejected cleanly.
        let p8k = sample_probe("pcm_s16le", false, 8_000, 1, Some(SampleFormat::Int(16)));
        let mut bad_nyq = base_config(TargetFormat::Wav);
        bad_nyq.highpass_hz = Some(4_000.0);
        assert!(matches!(
            plan_conversion(&p8k, &bad_nyq, caps),
            Err(PlanError::UnsupportedCombination { reason }) if reason.contains("Nyquist")
        ));

        // Out-of-range DSP values rejected in resolve_job_config.
        for bad_cfg in [
            JobConfig {
                highpass_hz: Some(0.0),
                ..JobConfig::default()
            },
            JobConfig {
                highpass_hz: Some(f64::NAN),
                ..JobConfig::default()
            },
            JobConfig {
                trim_silence: Some(crate::contracts::SilenceTrimConfig {
                    threshold_db: 5.0,
                    duration_secs: 0.5,
                }),
                ..JobConfig::default()
            },
            JobConfig {
                trim_silence: Some(crate::contracts::SilenceTrimConfig {
                    threshold_db: -50.0,
                    duration_secs: 0.0,
                }),
                ..JobConfig::default()
            },
            JobConfig {
                loudnorm: Some(LoudnormConfig {
                    mode: LoudnormMode::OnePass,
                    target_lufs: -2.0,
                    target_tp: -1.5,
                    target_lra: 11.0,
                }),
                ..JobConfig::default()
            },
            JobConfig {
                loudnorm: Some(LoudnormConfig {
                    mode: LoudnormMode::TwoPassLinear,
                    target_lufs: -16.0,
                    target_tp: 1.0,
                    target_lra: 11.0,
                }),
                ..JobConfig::default()
            },
        ] {
            assert!(
                validate_job_config(&bad_cfg).is_err(),
                "expected invalid DSP config to fail: {bad_cfg:?}"
            );
        }
    }

    #[test]
    fn loudnorm_enforces_24bit_soxr_28_and_swr_fallback_warning() {
        let p24 = sample_probe("pcm_s24le", false, 96_000, 2, Some(SampleFormat::Int(24)));
        let mut cfg = base_config(TargetFormat::Flac);
        cfg.loudnorm = Some(LoudnormConfig::two_pass_linear());

        // With libsoxr: 24-bit lossless gets precision=28, osr=96000 (unchanged source rate!),
        // and FLAC-Subset `-frame_size 8192` to prevent FFmpeg `invalid block size` on < 3s clips.
        let with_soxr = plan_conversion(&p24, &cfg, PlannerCapabilities::default()).unwrap();
        assert_eq!(
            with_soxr.plan.filter_chain,
            vec![
                "loudnorm=I=-16:TP=-1.5:LRA=11",
                "aresample=osr=96000:osf=s32:resampler=soxr:precision=28",
            ]
        );
        assert!(
            with_soxr
                .plan
                .codec_args
                .windows(2)
                .any(|w| w == ["-frame_size", "8192"])
        );
        assert!(with_soxr.warnings.is_empty());

        let p48 = sample_probe("pcm_s16le", false, 48_000, 2, Some(SampleFormat::Int(16)));
        let flac_48 = plan_conversion(&p48, &cfg, PlannerCapabilities::default()).unwrap();
        assert!(
            flac_48
                .plan
                .codec_args
                .windows(2)
                .any(|w| w == ["-frame_size", "4608"])
        );

        // Without libsoxr: still enforces osr=96000 and emits swr fallback warning.
        let no_soxr = plan_conversion(
            &p24,
            &cfg,
            PlannerCapabilities {
                has_libsoxr: false,
                has_libfdk_aac: false,
                ..PlannerCapabilities::default()
            },
        )
        .unwrap();
        assert_eq!(
            no_soxr.plan.filter_chain,
            vec![
                "loudnorm=I=-16:TP=-1.5:LRA=11",
                "aresample=osr=96000:osf=s32",
            ]
        );
        assert!(no_soxr.warnings.iter().any(|w| w.contains("libsoxr")));
    }

    #[test]
    fn user_facing_validation_errors_avoid_debug_formatting() {
        let mut opus_bad_rate = base_config(TargetFormat::Opus);
        opus_bad_rate.sample_rate = Some(44_100);
        let rate_err = validate_job_config(&opus_bad_rate).unwrap_err().to_string();
        assert!(
            rate_err.contains("not supported by opus; valid rates: 8, 12, 16, 24, 48 kHz"),
            "unexpected opus rate error: {rate_err}"
        );
        assert!(!rate_err.contains("Opus") && !rate_err.contains("[8000"));

        let mut aac_bad_rate = base_config(TargetFormat::Aac);
        aac_bad_rate.sample_rate = Some(50_000);
        let aac_err = validate_job_config(&aac_bad_rate).unwrap_err().to_string();
        assert!(
            aac_err.contains(
                "not supported by aac; valid rates: 7.35, 8, 11.025, 12, 16, 22.05, 24, 32, 44.1, 48, 64, 88.2, 96 kHz"
            ),
            "unexpected aac rate error: {aac_err}"
        );

        let mut flac_bitrate = base_config(TargetFormat::Flac);
        flac_bitrate.bitrate_kbps = Some(192);
        let br_err = validate_job_config(&flac_bitrate).unwrap_err().to_string();
        assert!(br_err.contains("lossless format flac"), "got: {br_err}");
        assert!(!br_err.contains("Flac"));

        let mut flac_32f = base_config(TargetFormat::Flac);
        flac_32f.bit_depth = BitDepthMode::Float32;
        let f32_err = validate_job_config(&flac_32f).unwrap_err().to_string();
        assert!(
            f32_err.contains("only supported on wav, not flac"),
            "got: {f32_err}"
        );
        assert!(!f32_err.contains("Flac"));

        let mut mp3_bits = base_config(TargetFormat::Mp3);
        mp3_bits.bit_depth = BitDepthMode::Bits24;
        let bits_err = validate_job_config(&mp3_bits).unwrap_err().to_string();
        assert!(bits_err.contains("not mp3"), "got: {bits_err}");
        assert!(!bits_err.contains("Mp3"));

        let mut opus_comp = base_config(TargetFormat::Opus);
        opus_comp.compression = Some(5);
        let comp_err = validate_job_config(&opus_comp).unwrap_err().to_string();
        assert!(
            comp_err.contains("only supported on flac and alac, not opus"),
            "got: {comp_err}"
        );
        assert!(!comp_err.contains("Opus"));

        let mut probe_with_bmp =
            sample_probe("flac", false, 48_000, 2, Some(SampleFormat::Int(16)));
        probe_with_bmp.cover_art = Some(crate::contracts::CoverArtInfo {
            stream_index: Some(1),
            codec: Some("bmp".to_string()),
        });
        let cover_plan = plan_conversion(
            &probe_with_bmp,
            &base_config(TargetFormat::Mp3),
            PlannerCapabilities::default(),
        )
        .unwrap();
        assert!(
            cover_plan
                .warnings
                .iter()
                .any(|w| w.contains("incompatible with mp3") && !w.contains("Mp3")),
            "unexpected cover warnings: {:?}",
            cover_plan.warnings
        );
    }
}
