//! Pure per-file action planner and pre-flight batch validator deciding between
//! `StreamCopyFile` (`fs::copy`), `StreamCopyRemux` (`ffmpeg -c:a copy`), and full DSP `Convert`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::contracts::{
    AudioProbe, BatchPlan, ChannelMode, ConflictPolicy, ConversionPlan, DestinationState,
    IoEndpoint, JobConfig, PlanError, PlannedAction, PlannedJob, RemuxPlan, TargetFormat,
};
use crate::dsp::{
    PlannerCapabilities, format_supports_cover, plan_conversion, resolve_cover_policy,
};
use crate::paths::{CaseSensitivity, endpoints_equivalent, normalize_endpoint_key};

/// Result of [`plan_action`]: the decided [`PlannedAction`] plus any planner warnings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedDecision {
    pub action: PlannedAction,
    pub warnings: Vec<String>,
}

/// Single probed source/destination pair supplied to [`plan_batch`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchInput {
    pub source: IoEndpoint,
    pub destination: IoEndpoint,
    pub probe: AudioProbe,
    /// Snapshot of existing destination state for conflict-policy resolution (`skip`/`-y`/`-u`).
    #[serde(default)]
    pub destination_state: DestinationState,
}

impl BatchInput {
    /// Creates a [`BatchInput`] assuming the destination does not exist yet
    /// ([`DestinationState::Missing`]).
    pub fn new(source: IoEndpoint, destination: IoEndpoint, probe: AudioProbe) -> Self {
        Self {
            source,
            destination,
            probe,
            destination_state: DestinationState::Missing,
        }
    }

    /// Attaches an observed [`DestinationState`] to this batch input.
    pub fn with_destination_state(mut self, destination_state: DestinationState) -> Self {
        self.destination_state = destination_state;
        self
    }
}

/// Validates pre-flight invariants across all [`PlannedJob`] entries before batch execution:
///
/// 1. Rejects any job where `source` equals `destination` without `in_place == true`
///    ([`PlanError::SourceEqualsDestination`]).
/// 2. Rejects any duplicate destination path, including case-insensitive collisions when
///    `case_sensitivity == CaseSensitivity::Insensitive` ([`PlanError::OutputCollision`]).
pub fn validate_preflight(
    jobs: &[PlannedJob],
    case_sensitivity: CaseSensitivity,
) -> Result<(), PlanError> {
    for job in jobs {
        if !job.in_place && endpoints_equivalent(&job.source, &job.destination, case_sensitivity) {
            return Err(PlanError::SourceEqualsDestination {
                endpoint: job.source.clone(),
            });
        }
    }

    let mut groups: Vec<(IoEndpoint, Vec<IoEndpoint>)> = Vec::new();
    let mut key_to_group: HashMap<String, usize> = HashMap::new();

    for job in jobs {
        let key = normalize_endpoint_key(&job.destination, case_sensitivity);
        if let Some(&idx) = key_to_group.get(&key) {
            groups[idx].1.push(job.source.clone());
        } else {
            let idx = groups.len();
            key_to_group.insert(key, idx);
            groups.push((job.destination.clone(), vec![job.source.clone()]));
        }
    }

    for (destination, sources) in groups {
        if sources.len() > 1 {
            return Err(PlanError::OutputCollision {
                destination,
                sources,
            });
        }
    }

    Ok(())
}

/// Plans all probed inputs into a pre-flight validated [`BatchPlan`].
pub fn plan_batch(
    inputs: &[BatchInput],
    config: &JobConfig,
    caps: PlannerCapabilities,
    case_sensitivity: CaseSensitivity,
) -> Result<BatchPlan, PlanError> {
    if config.delete_source && !config.in_place {
        return Err(PlanError::InvalidConfiguration {
            reason: "--delete-source requires --in-place".to_string(),
        });
    }

    let mut jobs = Vec::with_capacity(inputs.len());
    for (index, input) in inputs.iter().enumerate() {
        let same_endpoint =
            endpoints_equivalent(&input.source, &input.destination, case_sensitivity)
                || input.destination_state.is_same_file();
        if !config.in_place && same_endpoint {
            return Err(PlanError::SourceEqualsDestination {
                endpoint: input.source.clone(),
            });
        }

        let decision = plan_action(&input.probe, config, caps)?;
        let action = resolve_conflict_action(
            decision.action,
            input.destination_state,
            config.conflict_policy,
            same_endpoint,
        );
        let is_skipped = matches!(
            action,
            PlannedAction::SkipExisting | PlannedAction::SkipUpToDate
        );
        let warnings = if is_skipped {
            Vec::new()
        } else {
            decision.warnings
        };
        let delete_source_after =
            !is_skipped && config.in_place && config.delete_source && !same_endpoint;
        let estimated_weight = estimate_job_weight(&input.probe, &action);

        jobs.push(PlannedJob {
            job_id: (index as u64) + 1,
            source: input.source.clone(),
            destination: input.destination.clone(),
            probe: input.probe.clone(),
            action,
            in_place: config.in_place,
            delete_source_after,
            estimated_weight,
            warnings,
        });
    }

    validate_preflight(&jobs, case_sensitivity)?;
    validate_plan_capabilities(&jobs, caps)?;

    Ok(BatchPlan {
        jobs,
        warnings: Vec::new(),
    })
}

/// Validates that every `Convert` job in `jobs` has the required FFmpeg encoder and filter
/// capabilities available in `caps`, failing fast before spawning workers.
///
/// `StreamCopyFile`, `StreamCopyRemux`, `SkipExisting`, and `SkipUpToDate` jobs do not invoke
/// audio encoders or the `loudnorm` filter and therefore never fail this check.
pub fn validate_plan_capabilities(
    jobs: &[PlannedJob],
    caps: PlannerCapabilities,
) -> Result<(), PlanError> {
    for job in jobs {
        let PlannedAction::Convert(conv) = &job.action else {
            continue;
        };

        match conv.encoder.as_str() {
            "libopus" if !caps.has_libopus => {
                return Err(PlanError::MissingCapability {
                    capability: "libopus".to_string(),
                    reason: "the 'libopus' encoder is not available in this FFmpeg build (required for opus output)".to_string(),
                });
            }
            "libmp3lame" if !caps.has_libmp3lame => {
                return Err(PlanError::MissingCapability {
                    capability: "libmp3lame".to_string(),
                    reason: "the 'libmp3lame' encoder is not available in this FFmpeg build (required for mp3 output)".to_string(),
                });
            }
            "flac" if !caps.has_flac => {
                return Err(PlanError::MissingCapability {
                    capability: "flac".to_string(),
                    reason: "the 'flac' encoder is not available in this FFmpeg build (required for flac output)".to_string(),
                });
            }
            "alac" if !caps.has_alac => {
                return Err(PlanError::MissingCapability {
                    capability: "alac".to_string(),
                    reason: "the 'alac' encoder is not available in this FFmpeg build (required for alac output)".to_string(),
                });
            }
            "aac" if !caps.has_aac => {
                return Err(PlanError::MissingCapability {
                    capability: "aac".to_string(),
                    reason: "neither 'libfdk_aac' nor the native 'aac' encoder is available in this FFmpeg build (required for m4a/aac output)".to_string(),
                });
            }
            "libfdk_aac" if !caps.has_libfdk_aac => {
                return Err(PlanError::MissingCapability {
                    capability: "libfdk_aac".to_string(),
                    reason: "the 'libfdk_aac' encoder is not available in this FFmpeg build"
                        .to_string(),
                });
            }
            _ => {}
        }

        let uses_loudnorm = conv.two_pass_loudnorm
            || conv
                .filter_chain
                .iter()
                .any(|stage| stage.starts_with("loudnorm="));
        if uses_loudnorm && !caps.has_loudnorm {
            return Err(PlanError::MissingCapability {
                capability: "loudnorm".to_string(),
                reason: "the 'loudnorm' filter is not available in this FFmpeg build (required for --loudnorm / --loudnorm-linear)".to_string(),
            });
        }
    }

    Ok(())
}

fn resolve_conflict_action(
    planned: PlannedAction,
    destination_state: DestinationState,
    policy: ConflictPolicy,
    same_endpoint: bool,
) -> PlannedAction {
    if same_endpoint {
        // Explicit `--in-place` on the same file always allows Convert / StreamCopyRemux to
        // replace the source atomically, while avoiding a pointless byte-for-byte self-copy when
        // the source already matches all target constraints.
        return match planned {
            PlannedAction::StreamCopyFile => PlannedAction::SkipUpToDate,
            other => other,
        };
    }

    match destination_state {
        DestinationState::Missing => planned,
        DestinationState::Existing {
            source_modified,
            destination_modified,
            ..
        } => match policy {
            ConflictPolicy::Skip => PlannedAction::SkipExisting,
            ConflictPolicy::Overwrite => planned,
            ConflictPolicy::Update => {
                let source_is_newer = matches!(
                    (source_modified, destination_modified),
                    (Some(src), Some(dst)) if src > dst
                );
                if source_is_newer {
                    planned
                } else {
                    PlannedAction::SkipUpToDate
                }
            }
        },
    }
}

fn estimate_job_weight(probe: &AudioProbe, action: &PlannedAction) -> f64 {
    let base = probe
        .duration_secs
        .filter(|d| d.is_finite() && *d > 0.0)
        .unwrap_or_else(|| ((probe.file_size_bytes as f64) / 1_000_000.0).max(1.0));
    match action {
        PlannedAction::Convert(plan) if plan.two_pass_loudnorm => base * 2.0,
        PlannedAction::SkipExisting | PlannedAction::SkipUpToDate => 0.0,
        PlannedAction::Convert(_)
        | PlannedAction::StreamCopyFile
        | PlannedAction::StreamCopyRemux(_) => base,
    }
}

/// Decides whether a probed source can be fast-copied (`StreamCopyFile`), remuxed
/// (`StreamCopyRemux`), or must undergo full DSP re-encoding (`Convert`).
///
/// All configuration and codec constraints are validated first (e.g. MP3 `> 2` channels with
/// `-c keep`, invalid sample rates, unsupported `--bits 32f`) so invalid requests always fail
/// consistently regardless of whether the source codec matches the target.
pub fn plan_action(
    probe: &AudioProbe,
    config: &JobConfig,
    caps: PlannerCapabilities,
) -> Result<PlannedDecision, PlanError> {
    let converted = plan_conversion(probe, config, caps)?;

    if let Some(decision) = try_stream_copy(probe, config, &converted.plan) {
        return Ok(decision);
    }

    Ok(PlannedDecision {
        action: PlannedAction::Convert(converted.plan),
        warnings: converted.warnings,
    })
}

fn try_stream_copy(
    probe: &AudioProbe,
    config: &JobConfig,
    plan: &ConversionPlan,
) -> Option<PlannedDecision> {
    if config.force_reencode {
        return None;
    }

    // Any active channel extraction (`pan`) or optional DSP filter disables Stream Copy.
    if matches!(
        config.channels,
        ChannelMode::Left | ChannelMode::Right | ChannelMode::SingleChannel(_)
    ) || config.has_optional_dsp()
    {
        return None;
    }

    // Channels and sample rate must already satisfy the resolved target.
    if plan.channels != probe.channels || plan.sample_rate != probe.sample_rate {
        return None;
    }

    match config.format {
        TargetFormat::Wav => {
            // Exact PCM encoder match verifies both bit depth and signedness/endianness.
            if !probe.codec.eq_ignore_ascii_case(&plan.encoder) {
                return None;
            }
        }
        TargetFormat::Flac => {
            // Explicit --compression disables Stream Copy so requested recompression runs.
            if config.compression.is_some() {
                return None;
            }
            if !probe.codec.eq_ignore_ascii_case("flac")
                || probe.sample_format != plan.sample_format
            {
                return None;
            }
        }
        TargetFormat::Alac => {
            // Explicit --compression disables Stream Copy so requested recompression runs.
            if config.compression.is_some() {
                return None;
            }
            if !probe.codec.eq_ignore_ascii_case("alac")
                || probe.sample_format != plan.sample_format
            {
                return None;
            }
        }
        TargetFormat::Aac | TargetFormat::Mp3 | TargetFormat::Opus => {
            let expected_codec = match config.format {
                TargetFormat::Aac => "aac",
                TargetFormat::Mp3 => "mp3",
                TargetFormat::Opus => "opus",
                TargetFormat::Wav | TargetFormat::Flac | TargetFormat::Alac => unreachable!(),
            };
            if !probe.codec.eq_ignore_ascii_case(expected_codec) {
                return None;
            }

            // Unified 1.05x lossy threshold: re-encode only when --bitrate is explicitly
            // requested and source bitrate exceeds target_bitrate * 1.05 (or is unknown).
            if let Some(target_kbps) = config.bitrate_kbps {
                let target_bps = u64::from(target_kbps) * 1_000;
                let src_bps = probe.bitrate_bps?;
                if u128::from(src_bps) * 100 > u128::from(target_bps) * 105 {
                    return None;
                }
            }
        }
    }

    let container_matches = container_matches_target(&probe.container, config.format);
    let is_mp4_target = matches!(config.format, TargetFormat::Alac | TargetFormat::Aac);
    let needs_faststart_remux = is_mp4_target && probe.mp4_faststart != Some(true);
    let format_forbids_cover = !format_supports_cover(config.format);
    let must_strip_cover =
        probe.cover_art.is_some() && (config.strip_cover || format_forbids_cover);

    // Block direct fs::copy whenever a real video track exists, container differs, MP4 moov is not
    // confirmed before mdat, or an embedded cover must be stripped.
    let must_remux =
        probe.has_video_track || !container_matches || needs_faststart_remux || must_strip_cover;

    if !must_remux {
        return Some(PlannedDecision {
            action: PlannedAction::StreamCopyFile,
            warnings: Vec::new(),
        });
    }

    let cover = resolve_cover_policy(probe, config);
    let warnings = cover.warning.into_iter().collect();

    Some(PlannedDecision {
        action: PlannedAction::StreamCopyRemux(RemuxPlan {
            container: config.format.extension().to_string(),
            mp4_faststart: is_mp4_target,
            strip_cover: cover.strip_cover,
            copy_cover_stream_index: cover.copy_cover_stream_index,
        }),
        warnings,
    })
}

fn container_matches_target(container: &str, format: TargetFormat) -> bool {
    let lower = container.to_ascii_lowercase();
    match format {
        TargetFormat::Wav => lower == "wav",
        TargetFormat::Flac => lower == "flac",
        TargetFormat::Alac | TargetFormat::Aac => lower == "mp4" || lower == "m4a",
        TargetFormat::Mp3 => lower == "mp3",
        TargetFormat::Opus => lower == "ogg" || lower == "opus",
    }
}

#[cfg(test)]
mod tests {
    use serde::de::DeserializeOwned;

    use super::*;
    use crate::contracts::{BitDepthMode, CoverArtInfo, FileTimestamp, ProbeSource, SampleFormat};

    fn assert_boundary_contract<T>()
    where
        T: 'static + Clone + Send + Sync + Serialize + DeserializeOwned,
    {
    }

    fn make_probe(
        codec: &str,
        is_lossy: bool,
        container: &str,
        sample_rate: u32,
        channels: u16,
        sample_format: Option<SampleFormat>,
    ) -> AudioProbe {
        AudioProbe {
            codec: codec.to_string(),
            is_lossy,
            container: container.to_string(),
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
            duration_secs: Some(2.0),
            file_size_bytes: 200_000,
            has_video_track: false,
            cover_art: None,
            mp4_faststart: None,
            probe_source: ProbeSource::Native,
        }
    }

    fn cfg(format: TargetFormat) -> JobConfig {
        JobConfig {
            format,
            ..JobConfig::default()
        }
    }

    #[test]
    fn planned_decision_is_owned_send_sync_serde() {
        assert_boundary_contract::<PlannedDecision>();
    }

    #[test]
    fn lossless_stream_copy_vs_remux_and_compression_bypass() {
        let caps = PlannerCapabilities::default();

        // Matching WAV 16b -> StreamCopyFile.
        let wav16 = make_probe(
            "pcm_s16le",
            false,
            "wav",
            44_100,
            2,
            Some(SampleFormat::Int(16)),
        );
        let d = plan_action(&wav16, &cfg(TargetFormat::Wav), caps).unwrap();
        assert_eq!(d.action, PlannedAction::StreamCopyFile);

        // WAV 16b requesting --bits 24 -> Convert.
        let wav_to_24 = JobConfig {
            format: TargetFormat::Wav,
            bit_depth: BitDepthMode::Bits24,
            ..JobConfig::default()
        };
        let d = plan_action(&wav16, &wav_to_24, caps).unwrap();
        assert!(matches!(d.action, PlannedAction::Convert(_)));

        // Matching FLAC 24b -> StreamCopyFile; explicit --compression bypasses Stream Copy.
        let flac24 = make_probe(
            "flac",
            false,
            "flac",
            96_000,
            2,
            Some(SampleFormat::Int(24)),
        );
        let d = plan_action(&flac24, &cfg(TargetFormat::Flac), caps).unwrap();
        assert_eq!(d.action, PlannedAction::StreamCopyFile);

        let flac_comp = JobConfig {
            format: TargetFormat::Flac,
            compression: Some(8),
            ..JobConfig::default()
        };
        let d = plan_action(&flac24, &flac_comp, caps).unwrap();
        assert!(matches!(d.action, PlannedAction::Convert(_)));

        // FLAC inside matroska container -> StreamCopyRemux to .flac.
        let flac_mkv = make_probe(
            "flac",
            false,
            "matroska",
            96_000,
            2,
            Some(SampleFormat::Int(24)),
        );
        let d = plan_action(&flac_mkv, &cfg(TargetFormat::Flac), caps).unwrap();
        assert_eq!(
            d.action,
            PlannedAction::StreamCopyRemux(RemuxPlan {
                container: "flac".to_string(),
                mp4_faststart: false,
                strip_cover: true,
                copy_cover_stream_index: None,
            })
        );

        // ALAC with --compression explicitly set -> Convert.
        let mut alac24 = make_probe("alac", false, "mp4", 48_000, 2, Some(SampleFormat::Int(24)));
        alac24.mp4_faststart = Some(true);
        assert_eq!(
            plan_action(&alac24, &cfg(TargetFormat::Alac), caps)
                .unwrap()
                .action,
            PlannedAction::StreamCopyFile
        );
        let alac_comp = JobConfig {
            format: TargetFormat::Alac,
            compression: Some(1),
            ..JobConfig::default()
        };
        assert!(matches!(
            plan_action(&alac24, &alac_comp, caps).unwrap().action,
            PlannedAction::Convert(_)
        ));
    }

    #[test]
    fn mp4_faststart_and_real_video_block() {
        let caps = PlannerCapabilities::default();

        // AAC .m4a with mp4_faststart == Some(false) -> StreamCopyRemux with +faststart.
        let mut aac_slow = make_probe("aac", true, "mp4", 48_000, 2, None);
        aac_slow.bitrate_bps = Some(256_000);
        aac_slow.mp4_faststart = Some(false);
        let d = plan_action(&aac_slow, &cfg(TargetFormat::Aac), caps).unwrap();
        assert_eq!(
            d.action,
            PlannedAction::StreamCopyRemux(RemuxPlan {
                container: "m4a".to_string(),
                mp4_faststart: true,
                strip_cover: true,
                copy_cover_stream_index: None,
            })
        );

        // AAC .m4a with mp4_faststart == None (unknown) -> StreamCopyRemux with +faststart.
        let mut aac_unknown = aac_slow.clone();
        aac_unknown.mp4_faststart = None;
        assert!(matches!(
            plan_action(&aac_unknown, &cfg(TargetFormat::Aac), caps)
                .unwrap()
                .action,
            PlannedAction::StreamCopyRemux(RemuxPlan {
                mp4_faststart: true,
                ..
            })
        ));

        // AAC .m4a with mp4_faststart == Some(true) and NO video -> StreamCopyFile.
        let mut aac_fast = aac_slow.clone();
        aac_fast.mp4_faststart = Some(true);
        assert_eq!(
            plan_action(&aac_fast, &cfg(TargetFormat::Aac), caps)
                .unwrap()
                .action,
            PlannedAction::StreamCopyFile
        );

        // Real video track blocks fs::copy even when mp4_faststart == Some(true).
        let mut mp4_video = aac_fast;
        mp4_video.has_video_track = true;
        assert_eq!(
            plan_action(&mp4_video, &cfg(TargetFormat::Aac), caps)
                .unwrap()
                .action,
            PlannedAction::StreamCopyRemux(RemuxPlan {
                container: "m4a".to_string(),
                mp4_faststart: true,
                strip_cover: true,
                copy_cover_stream_index: None,
            })
        );
    }

    #[test]
    fn lossy_bitrate_105_percent_threshold() {
        let caps = PlannerCapabilities::default();
        let mut mp3_210 = make_probe("mp3", true, "mp3", 44_100, 2, None);
        mp3_210.bitrate_bps = Some(210_000);

        // Without explicit --bitrate -> StreamCopyFile.
        assert_eq!(
            plan_action(&mp3_210, &cfg(TargetFormat::Mp3), caps)
                .unwrap()
                .action,
            PlannedAction::StreamCopyFile
        );

        // Exact boundary: 210k <= 200k * 1.05 (210k) -> StreamCopyFile.
        let target_200 = JobConfig {
            format: TargetFormat::Mp3,
            bitrate_kbps: Some(200),
            ..JobConfig::default()
        };
        assert_eq!(
            plan_action(&mp3_210, &target_200, caps).unwrap().action,
            PlannedAction::StreamCopyFile
        );

        // Just over 1.05x boundary: 210_001 > 200_000 * 1.05 -> Convert.
        let mut mp3_over = mp3_210.clone();
        mp3_over.bitrate_bps = Some(210_001);
        assert!(matches!(
            plan_action(&mp3_over, &target_200, caps).unwrap().action,
            PlannedAction::Convert(_)
        ));

        // Explicit --bitrate with unknown source bitrate -> Convert.
        let mut mp3_unknown = mp3_210;
        mp3_unknown.bitrate_bps = None;
        assert!(matches!(
            plan_action(&mp3_unknown, &target_200, caps).unwrap().action,
            PlannedAction::Convert(_)
        ));
    }

    #[test]
    fn force_reencode_and_dsp_disable_stream_copy() {
        let caps = PlannerCapabilities::default();
        let wav16 = make_probe(
            "pcm_s16le",
            false,
            "wav",
            44_100,
            2,
            Some(SampleFormat::Int(16)),
        );

        // --force-reencode disables Stream Copy.
        let forced = JobConfig {
            format: TargetFormat::Wav,
            force_reencode: true,
            ..JobConfig::default()
        };
        assert!(matches!(
            plan_action(&wav16, &forced, caps).unwrap().action,
            PlannedAction::Convert(_)
        ));

        // Sample-rate change disables Stream Copy.
        let resampled = JobConfig {
            format: TargetFormat::Wav,
            sample_rate: Some(48_000),
            ..JobConfig::default()
        };
        assert!(matches!(
            plan_action(&wav16, &resampled, caps).unwrap().action,
            PlannedAction::Convert(_)
        ));

        // Channel downmix disables Stream Copy; Stereo on stereo stays StreamCopyFile.
        let mono_cfg = JobConfig {
            format: TargetFormat::Wav,
            channels: ChannelMode::Mono,
            ..JobConfig::default()
        };
        assert!(matches!(
            plan_action(&wav16, &mono_cfg, caps).unwrap().action,
            PlannedAction::Convert(_)
        ));
        let stereo_cfg = JobConfig {
            format: TargetFormat::Wav,
            channels: ChannelMode::Stereo,
            ..JobConfig::default()
        };
        assert_eq!(
            plan_action(&wav16, &stereo_cfg, caps).unwrap().action,
            PlannedAction::StreamCopyFile
        );

        // `pan` channel extraction disables Stream Copy even on mono source (`Left`).
        let wav16_mono = make_probe(
            "pcm_s16le",
            false,
            "wav",
            44_100,
            1,
            Some(SampleFormat::Int(16)),
        );
        let left_cfg = JobConfig {
            format: TargetFormat::Wav,
            channels: ChannelMode::Left,
            ..JobConfig::default()
        };
        assert!(matches!(
            plan_action(&wav16_mono, &left_cfg, caps).unwrap().action,
            PlannedAction::Convert(_)
        ));
    }

    #[test]
    fn strip_cover_blocks_fs_copy_when_cover_present() {
        let caps = PlannerCapabilities::default();
        let mut flac = make_probe(
            "flac",
            false,
            "flac",
            48_000,
            2,
            Some(SampleFormat::Int(24)),
        );
        flac.cover_art = Some(CoverArtInfo {
            stream_index: Some(1),
            codec: Some("mjpeg".to_string()),
        });

        // Default strip_cover=false -> StreamCopyFile preserves cover.
        assert_eq!(
            plan_action(&flac, &cfg(TargetFormat::Flac), caps)
                .unwrap()
                .action,
            PlannedAction::StreamCopyFile
        );

        // strip_cover=true with cover present -> StreamCopyRemux with -vn.
        let strip_cfg = JobConfig {
            format: TargetFormat::Flac,
            strip_cover: true,
            ..JobConfig::default()
        };
        assert_eq!(
            plan_action(&flac, &strip_cfg, caps).unwrap().action,
            PlannedAction::StreamCopyRemux(RemuxPlan {
                container: "flac".to_string(),
                mp4_faststart: false,
                strip_cover: true,
                copy_cover_stream_index: None,
            })
        );

        // strip_cover=true when NO cover is present -> still StreamCopyFile.
        flac.cover_art = None;
        assert_eq!(
            plan_action(&flac, &strip_cfg, caps).unwrap().action,
            PlannedAction::StreamCopyFile
        );
    }

    #[test]
    fn invalid_config_errors_even_when_codec_matches() {
        let caps = PlannerCapabilities::default();

        // MP3 with >2 channels and -c keep must still error even if source says mp3.
        let weird_mp3 = make_probe("mp3", true, "mp3", 48_000, 6, None);
        assert!(matches!(
            plan_action(&weird_mp3, &cfg(TargetFormat::Mp3), caps),
            Err(PlanError::UnsupportedCombination { .. })
        ));

        // Explicit invalid sample rate on MP3 must error.
        let valid_mp3 = make_probe("mp3", true, "mp3", 48_000, 2, None);
        let bad_rate = JobConfig {
            format: TargetFormat::Mp3,
            sample_rate: Some(96_000),
            ..JobConfig::default()
        };
        assert!(matches!(
            plan_action(&valid_mp3, &bad_rate, caps),
            Err(PlanError::InvalidConfiguration { .. })
        ));
    }

    #[test]
    fn batch_input_is_owned_send_sync_serde() {
        assert_boundary_contract::<BatchInput>();
    }

    #[test]
    fn preflight_collisions_exact_case_insensitive_and_lexical() {
        let caps = PlannerCapabilities::default();
        let wav = make_probe(
            "pcm_s16le",
            false,
            "wav",
            44_100,
            2,
            Some(SampleFormat::Int(16)),
        );
        let flac = make_probe(
            "flac",
            false,
            "flac",
            44_100,
            2,
            Some(SampleFormat::Int(16)),
        );

        // 1. Exact collision: Track.wav + Track.flac -> out/Track.mp3.
        let exact_inputs = vec![
            BatchInput::new(
                IoEndpoint::local_path("in/Track.wav"),
                IoEndpoint::local_path("out/Track.mp3"),
                wav.clone(),
            ),
            BatchInput::new(
                IoEndpoint::local_path("in/Track.flac"),
                IoEndpoint::local_path("out/Track.mp3"),
                flac.clone(),
            ),
        ];
        let err = plan_batch(
            &exact_inputs,
            &cfg(TargetFormat::Mp3),
            caps,
            CaseSensitivity::Sensitive,
        )
        .unwrap_err();
        assert_eq!(
            err,
            PlanError::OutputCollision {
                destination: IoEndpoint::local_path("out/Track.mp3"),
                sources: vec![
                    IoEndpoint::local_path("in/Track.wav"),
                    IoEndpoint::local_path("in/Track.flac"),
                ],
            }
        );

        // 2. Case-insensitive collision: Track.wav -> out/Track.mp3 vs track.flac -> out/track.mp3.
        let case_inputs = vec![
            BatchInput::new(
                IoEndpoint::local_path("Track.wav"),
                IoEndpoint::local_path("out/Track.mp3"),
                wav.clone(),
            ),
            BatchInput::new(
                IoEndpoint::local_path("track.flac"),
                IoEndpoint::local_path("out/track.mp3"),
                flac.clone(),
            ),
        ];
        // Allowed on case-sensitive filesystems.
        let sensitive_plan = plan_batch(
            &case_inputs,
            &cfg(TargetFormat::Mp3),
            caps,
            CaseSensitivity::Sensitive,
        )
        .expect("distinct case allowed on case-sensitive FS");
        assert_eq!(sensitive_plan.jobs.len(), 2);
        assert_eq!(sensitive_plan.jobs[0].job_id, 1);
        assert_eq!(sensitive_plan.jobs[1].job_id, 2);

        // Rejected on case-insensitive filesystems (Windows).
        let insensitive_err = plan_batch(
            &case_inputs,
            &cfg(TargetFormat::Mp3),
            caps,
            CaseSensitivity::Insensitive,
        )
        .unwrap_err();
        assert_eq!(
            insensitive_err,
            PlanError::OutputCollision {
                destination: IoEndpoint::local_path("out/Track.mp3"),
                sources: vec![
                    IoEndpoint::local_path("Track.wav"),
                    IoEndpoint::local_path("track.flac"),
                ],
            }
        );

        // 3. Lexical path equivalence collision: ./out/a.mp3 vs out/sub/../a.mp3.
        let lexical_inputs = vec![
            BatchInput::new(
                IoEndpoint::local_path("a.wav"),
                IoEndpoint::local_path("./out/a.mp3"),
                wav,
            ),
            BatchInput::new(
                IoEndpoint::local_path("b.flac"),
                IoEndpoint::local_path("out/sub/../a.mp3"),
                flac,
            ),
        ];
        assert!(matches!(
            plan_batch(
                &lexical_inputs,
                &cfg(TargetFormat::Mp3),
                caps,
                CaseSensitivity::Sensitive
            ),
            Err(PlanError::OutputCollision { .. })
        ));
    }

    #[test]
    fn preflight_source_equals_destination_and_in_place_rules() {
        let caps = PlannerCapabilities::default();
        let wav = make_probe(
            "pcm_s16le",
            false,
            "wav",
            44_100,
            2,
            Some(SampleFormat::Int(16)),
        );

        // Blocked without --in-place (including case-insensitive match).
        let same_case_diff = vec![BatchInput::new(
            IoEndpoint::local_path("dir/Track.wav"),
            IoEndpoint::local_path("./dir/track.WAV"),
            wav.clone(),
        )];
        assert_eq!(
            plan_batch(
                &same_case_diff,
                &cfg(TargetFormat::Wav),
                caps,
                CaseSensitivity::Insensitive
            )
            .unwrap_err(),
            PlanError::SourceEqualsDestination {
                endpoint: IoEndpoint::local_path("dir/Track.wav"),
            }
        );

        // Allowed when --in-place is enabled; delete_source_after stays false when same file.
        let in_place_delete = JobConfig {
            format: TargetFormat::Wav,
            in_place: true,
            delete_source: true,
            ..JobConfig::default()
        };
        let plan_same = plan_batch(
            &same_case_diff,
            &in_place_delete,
            caps,
            CaseSensitivity::Insensitive,
        )
        .expect("in-place allows source == destination");
        assert!(plan_same.jobs[0].in_place);
        assert!(
            !plan_same.jobs[0].delete_source_after,
            "must not schedule source deletion when destination replaces the exact same file"
        );

        // Extension change with --in-place --delete-source enables delete_source_after.
        let in_place_ext_change = vec![BatchInput::new(
            IoEndpoint::local_path("dir/Track.wav"),
            IoEndpoint::local_path("dir/Track.flac"),
            wav.clone(),
        )];
        let mut flac_in_place = in_place_delete;
        flac_in_place.format = TargetFormat::Flac;
        let plan_ext = plan_batch(
            &in_place_ext_change,
            &flac_in_place,
            caps,
            CaseSensitivity::Insensitive,
        )
        .expect("in-place extension change must succeed");
        assert!(plan_ext.jobs[0].in_place);
        assert!(plan_ext.jobs[0].delete_source_after);

        // --delete-source without --in-place is rejected.
        let invalid_delete = JobConfig {
            format: TargetFormat::Flac,
            in_place: false,
            delete_source: true,
            ..JobConfig::default()
        };
        assert!(matches!(
            plan_batch(
                &in_place_ext_change,
                &invalid_delete,
                caps,
                CaseSensitivity::Insensitive
            ),
            Err(PlanError::InvalidConfiguration { .. })
        ));
    }

    #[test]
    fn conflict_policies_skip_overwrite_update() {
        let caps = PlannerCapabilities {
            has_libsoxr: false,
            has_libfdk_aac: false,
            ..PlannerCapabilities::default()
        };
        // 96 kHz WAV -> MP3 triggers a coercion + no-soxr warning when converted.
        let wav96 = make_probe(
            "pcm_s24le",
            false,
            "wav",
            96_000,
            2,
            Some(SampleFormat::Int(24)),
        );
        let t_old = FileTimestamp {
            secs: 1_700_000_000,
            nanos: 0,
        };
        let t_new = FileTimestamp {
            secs: 1_700_000_000,
            nanos: 1,
        };

        let existing_older_src = BatchInput::new(
            IoEndpoint::local_path("in/a.wav"),
            IoEndpoint::local_path("out/a.mp3"),
            wav96.clone(),
        )
        .with_destination_state(DestinationState::Existing {
            source_modified: Some(t_old),
            destination_modified: Some(t_new),
            same_file: false,
        });

        let existing_equal_ts = BatchInput::new(
            IoEndpoint::local_path("in/b.wav"),
            IoEndpoint::local_path("out/b.mp3"),
            wav96.clone(),
        )
        .with_destination_state(DestinationState::Existing {
            source_modified: Some(t_old),
            destination_modified: Some(t_old),
            same_file: false,
        });

        let existing_newer_src = BatchInput::new(
            IoEndpoint::local_path("in/c.wav"),
            IoEndpoint::local_path("out/c.mp3"),
            wav96.clone(),
        )
        .with_destination_state(DestinationState::Existing {
            source_modified: Some(t_new),
            destination_modified: Some(t_old),
            same_file: false,
        });

        let existing_unknown_ts = BatchInput::new(
            IoEndpoint::local_path("in/d.wav"),
            IoEndpoint::local_path("out/d.mp3"),
            wav96.clone(),
        )
        .with_destination_state(DestinationState::Existing {
            source_modified: None,
            destination_modified: Some(t_old),
            same_file: false,
        });

        let missing_dst = BatchInput::new(
            IoEndpoint::local_path("in/e.wav"),
            IoEndpoint::local_path("out/e.mp3"),
            wav96,
        );

        let all_inputs = [
            existing_older_src,
            existing_equal_ts,
            existing_newer_src,
            existing_unknown_ts,
            missing_dst,
        ];

        // 1. Default Skip: all existing destinations -> SkipExisting with weight 0 and no warnings.
        let skip_cfg = cfg(TargetFormat::Mp3);
        let skip_plan =
            plan_batch(&all_inputs, &skip_cfg, caps, CaseSensitivity::Sensitive).unwrap();
        for job in &skip_plan.jobs[..4] {
            assert_eq!(job.action, PlannedAction::SkipExisting);
            assert_eq!(job.estimated_weight, 0.0);
            assert!(job.warnings.is_empty());
            assert!(!job.delete_source_after);
        }
        assert!(matches!(
            skip_plan.jobs[4].action,
            PlannedAction::Convert(_)
        ));
        assert!(skip_plan.jobs[4].estimated_weight > 0.0);
        assert!(!skip_plan.jobs[4].warnings.is_empty());

        // 2. Overwrite (-y): all inputs convert regardless of existence or mtime.
        let mut overwrite_cfg = cfg(TargetFormat::Mp3);
        overwrite_cfg.conflict_policy = ConflictPolicy::Overwrite;
        let overwrite_plan = plan_batch(
            &all_inputs,
            &overwrite_cfg,
            caps,
            CaseSensitivity::Sensitive,
        )
        .unwrap();
        for job in &overwrite_plan.jobs {
            assert!(matches!(job.action, PlannedAction::Convert(_)));
            assert!(job.estimated_weight > 0.0);
        }

        // 3. Update (-u): only strictly newer source (`c.wav`) and missing (`e.wav`) convert;
        //    older (`a.wav`), equal (`b.wav`), and unknown mtime (`d.wav`) -> SkipUpToDate.
        let mut update_cfg = cfg(TargetFormat::Mp3);
        update_cfg.conflict_policy = ConflictPolicy::Update;
        let update_plan =
            plan_batch(&all_inputs, &update_cfg, caps, CaseSensitivity::Sensitive).unwrap();
        assert_eq!(update_plan.jobs[0].action, PlannedAction::SkipUpToDate);
        assert_eq!(update_plan.jobs[0].estimated_weight, 0.0);
        assert!(update_plan.jobs[0].warnings.is_empty());
        assert_eq!(update_plan.jobs[1].action, PlannedAction::SkipUpToDate);
        assert!(matches!(
            update_plan.jobs[2].action,
            PlannedAction::Convert(_)
        ));
        assert_eq!(update_plan.jobs[3].action, PlannedAction::SkipUpToDate);
        assert!(matches!(
            update_plan.jobs[4].action,
            PlannedAction::Convert(_)
        ));
    }

    #[test]
    fn in_place_same_file_and_extension_change_conflict_rules() {
        let caps = PlannerCapabilities::default();
        let wav = make_probe(
            "pcm_s16le",
            false,
            "wav",
            44_100,
            2,
            Some(SampleFormat::Int(16)),
        );
        let t_old = FileTimestamp {
            secs: 1_700_000_000,
            nanos: 0,
        };
        let t_new = FileTimestamp {
            secs: 1_700_000_100,
            nanos: 0,
        };

        // 1. Physical same-file (e.g. symlinked out_dir) without --in-place -> SourceEqualsDestination.
        let symlink_same = [BatchInput::new(
            IoEndpoint::local_path("in/track.wav"),
            IoEndpoint::local_path("link_out/track.wav"),
            wav.clone(),
        )
        .with_destination_state(DestinationState::Existing {
            source_modified: Some(t_old),
            destination_modified: Some(t_old),
            same_file: true,
        })];
        assert_eq!(
            plan_batch(
                &symlink_same,
                &cfg(TargetFormat::Wav),
                caps,
                CaseSensitivity::Sensitive
            )
            .unwrap_err(),
            PlanError::SourceEqualsDestination {
                endpoint: IoEndpoint::local_path("in/track.wav"),
            }
        );

        // 2. Same-file --in-place:
        //    - StreamCopyFile (already matches target) degrades to SkipUpToDate (no pointless self-copy).
        let same_in_place = [BatchInput::new(
            IoEndpoint::local_path("dir/track.wav"),
            IoEndpoint::local_path("dir/track.wav"),
            wav.clone(),
        )
        .with_destination_state(DestinationState::Existing {
            source_modified: Some(t_old),
            destination_modified: Some(t_old),
            same_file: true,
        })];
        let mut cfg_in_place_wav = cfg(TargetFormat::Wav);
        cfg_in_place_wav.in_place = true;
        cfg_in_place_wav.delete_source = true;
        let noop_plan = plan_batch(
            &same_in_place,
            &cfg_in_place_wav,
            caps,
            CaseSensitivity::Sensitive,
        )
        .unwrap();
        assert_eq!(noop_plan.jobs[0].action, PlannedAction::SkipUpToDate);
        assert!(!noop_plan.jobs[0].delete_source_after);

        //    - Same-file --in-place with rate change or --force-reencode still Converts even under default Skip!
        let mut cfg_resample = cfg_in_place_wav.clone();
        cfg_resample.sample_rate = Some(48_000);
        let resample_plan = plan_batch(
            &same_in_place,
            &cfg_resample,
            caps,
            CaseSensitivity::Sensitive,
        )
        .unwrap();
        assert!(matches!(
            resample_plan.jobs[0].action,
            PlannedAction::Convert(_)
        ));
        assert!(!resample_plan.jobs[0].delete_source_after);

        let mut cfg_force = cfg_in_place_wav;
        cfg_force.force_reencode = true;
        let forced_plan =
            plan_batch(&same_in_place, &cfg_force, caps, CaseSensitivity::Sensitive).unwrap();
        assert!(matches!(
            forced_plan.jobs[0].action,
            PlannedAction::Convert(_)
        ));
        assert!(!forced_plan.jobs[0].delete_source_after);

        //    - Same-file --in-place non-faststart M4A remuxes atomically to add +faststart.
        let mut aac_slow = make_probe("aac", true, "mp4", 48_000, 2, None);
        aac_slow.mp4_faststart = Some(false);
        let same_m4a = [BatchInput::new(
            IoEndpoint::local_path("dir/track.m4a"),
            IoEndpoint::local_path("dir/track.m4a"),
            aac_slow,
        )
        .with_destination_state(DestinationState::Existing {
            source_modified: Some(t_old),
            destination_modified: Some(t_old),
            same_file: true,
        })];
        let mut cfg_m4a = cfg(TargetFormat::Aac);
        cfg_m4a.in_place = true;
        let remux_plan = plan_batch(&same_m4a, &cfg_m4a, caps, CaseSensitivity::Sensitive).unwrap();
        assert!(matches!(
            remux_plan.jobs[0].action,
            PlannedAction::StreamCopyRemux(RemuxPlan {
                mp4_faststart: true,
                ..
            })
        ));

        // 3. Extension-change --in-place --delete-source with an existing destination:
        //    - Default Skip -> SkipExisting and delete_source_after == false!
        let ext_existing = [BatchInput::new(
            IoEndpoint::local_path("dir/track.wav"),
            IoEndpoint::local_path("dir/track.flac"),
            wav,
        )
        .with_destination_state(DestinationState::Existing {
            source_modified: Some(t_old),
            destination_modified: Some(t_new),
            same_file: false,
        })];
        let mut flac_del = cfg(TargetFormat::Flac);
        flac_del.in_place = true;
        flac_del.delete_source = true;

        let skip_ext =
            plan_batch(&ext_existing, &flac_del, caps, CaseSensitivity::Sensitive).unwrap();
        assert_eq!(skip_ext.jobs[0].action, PlannedAction::SkipExisting);
        assert!(
            !skip_ext.jobs[0].delete_source_after,
            "skipped job must never schedule source deletion"
        );

        //    - Update with older source -> SkipUpToDate and delete_source_after == false!
        let mut flac_del_update = flac_del.clone();
        flac_del_update.conflict_policy = ConflictPolicy::Update;
        let upd_skip = plan_batch(
            &ext_existing,
            &flac_del_update,
            caps,
            CaseSensitivity::Sensitive,
        )
        .unwrap();
        assert_eq!(upd_skip.jobs[0].action, PlannedAction::SkipUpToDate);
        assert!(!upd_skip.jobs[0].delete_source_after);

        //    - Overwrite (-y) -> Convert and delete_source_after == true!
        let mut flac_del_overwrite = flac_del;
        flac_del_overwrite.conflict_policy = ConflictPolicy::Overwrite;
        let ovw_ext = plan_batch(
            &ext_existing,
            &flac_del_overwrite,
            caps,
            CaseSensitivity::Sensitive,
        )
        .unwrap();
        assert!(matches!(ovw_ext.jobs[0].action, PlannedAction::Convert(_)));
        assert!(ovw_ext.jobs[0].delete_source_after);
    }

    #[test]
    fn stream_copy_remux_selective_cover_and_incompatible_warning() {
        let caps = PlannerCapabilities::default();

        // 1. Real-video MP4 with AAC audio + mjpeg attached_pic at stream 2 ->
        //    StreamCopyRemux preserves ONLY stream 2 (never blind 0:v:0).
        let mut vid_with_cover = make_probe("aac", true, "mp4", 48_000, 2, None);
        vid_with_cover.has_video_track = true;
        vid_with_cover.mp4_faststart = Some(true);
        vid_with_cover.cover_art = Some(CoverArtInfo {
            stream_index: Some(2),
            codec: Some("mjpeg".to_string()),
        });
        let kept = plan_action(&vid_with_cover, &cfg(TargetFormat::Aac), caps).unwrap();
        assert_eq!(
            kept.action,
            PlannedAction::StreamCopyRemux(RemuxPlan {
                container: "m4a".to_string(),
                mp4_faststart: true,
                strip_cover: false,
                copy_cover_stream_index: Some(2),
            })
        );
        assert!(kept.warnings.is_empty());

        // 2. Same MP4 with --strip-cover -> StreamCopyRemux strips cover (-vn).
        let mut strip_aac = cfg(TargetFormat::Aac);
        strip_aac.strip_cover = true;
        let stripped = plan_action(&vid_with_cover, &strip_aac, caps).unwrap();
        assert_eq!(
            stripped.action,
            PlannedAction::StreamCopyRemux(RemuxPlan {
                container: "m4a".to_string(),
                mp4_faststart: true,
                strip_cover: true,
                copy_cover_stream_index: None,
            })
        );
        assert!(stripped.warnings.is_empty());

        // 3. Non-faststart ALAC M4A with PNG cover at stream 1 -> remux preserves PNG cover.
        let mut alac_slow =
            make_probe("alac", false, "mp4", 48_000, 2, Some(SampleFormat::Int(24)));
        alac_slow.mp4_faststart = Some(false);
        alac_slow.cover_art = Some(CoverArtInfo {
            stream_index: Some(1),
            codec: Some("png".to_string()),
        });
        let alac_remux = plan_action(&alac_slow, &cfg(TargetFormat::Alac), caps).unwrap();
        assert_eq!(
            alac_remux.action,
            PlannedAction::StreamCopyRemux(RemuxPlan {
                container: "m4a".to_string(),
                mp4_faststart: true,
                strip_cover: false,
                copy_cover_stream_index: Some(1),
            })
        );
        assert!(alac_remux.warnings.is_empty());

        // 4. MKV containing FLAC + incompatible webp cover -> remux drops cover + propagates Warning.
        let mut flac_mkv_webp = make_probe(
            "flac",
            false,
            "matroska",
            48_000,
            2,
            Some(SampleFormat::Int(24)),
        );
        flac_mkv_webp.cover_art = Some(CoverArtInfo {
            stream_index: Some(1),
            codec: Some("webp".to_string()),
        });
        let remux_warn = plan_action(&flac_mkv_webp, &cfg(TargetFormat::Flac), caps).unwrap();
        assert_eq!(
            remux_warn.action,
            PlannedAction::StreamCopyRemux(RemuxPlan {
                container: "flac".to_string(),
                mp4_faststart: false,
                strip_cover: true,
                copy_cover_stream_index: None,
            })
        );
        assert!(
            remux_warn
                .warnings
                .iter()
                .any(|w| w.contains("webp") && w.contains("cover art")),
            "StreamCopyRemux must propagate incompatible-cover warning, got: {:?}",
            remux_warn.warnings
        );

        // 5. WAV 32f matching target --bits 32f -> StreamCopyFile; default auto (24b) -> Convert.
        let wav32f = make_probe(
            "pcm_f32le",
            false,
            "wav",
            48_000,
            2,
            Some(SampleFormat::Float(32)),
        );
        let mut cfg_32f = cfg(TargetFormat::Wav);
        cfg_32f.bit_depth = BitDepthMode::Float32;
        assert_eq!(
            plan_action(&wav32f, &cfg_32f, caps).unwrap().action,
            PlannedAction::StreamCopyFile
        );
        assert!(matches!(
            plan_action(&wav32f, &cfg(TargetFormat::Wav), caps)
                .unwrap()
                .action,
            PlannedAction::Convert(ConversionPlan { ref encoder, .. }) if encoder == "pcm_s24le"
        ));
    }

    #[test]
    fn optional_dsp_disables_stream_copy_and_doubles_two_pass_weight() {
        use crate::contracts::{LoudnormConfig, SilenceTrimConfig};

        let caps = PlannerCapabilities::default();
        let wav16 = make_probe(
            "pcm_s16le",
            false,
            "wav",
            44_100,
            2,
            Some(SampleFormat::Int(16)),
        );

        // Baseline without optional DSP uses fast StreamCopyFile.
        assert_eq!(
            plan_action(&wav16, &cfg(TargetFormat::Wav), caps)
                .unwrap()
                .action,
            PlannedAction::StreamCopyFile
        );

        // Each optional DSP stage forces full Convert (never StreamCopyFile / StreamCopyRemux).
        let dsp_configs = [
            JobConfig {
                format: TargetFormat::Wav,
                highpass_hz: Some(80.0),
                ..JobConfig::default()
            },
            JobConfig {
                format: TargetFormat::Wav,
                trim_silence: Some(SilenceTrimConfig::default()),
                ..JobConfig::default()
            },
            JobConfig {
                format: TargetFormat::Wav,
                loudnorm: Some(LoudnormConfig::one_pass()),
                ..JobConfig::default()
            },
            JobConfig {
                format: TargetFormat::Wav,
                loudnorm: Some(LoudnormConfig::two_pass_linear()),
                ..JobConfig::default()
            },
        ];

        for dsp_cfg in &dsp_configs {
            let decision = plan_action(&wav16, dsp_cfg, caps).unwrap();
            assert!(
                matches!(decision.action, PlannedAction::Convert(_)),
                "optional DSP must disable Stream Copy for {dsp_cfg:?}"
            );
        }

        // Batch weight for 2-pass loudnorm-linear is 2x duration (2.0s -> 4.0).
        let batch_input = BatchInput::new(
            IoEndpoint::local_path("in/a.wav"),
            IoEndpoint::local_path("out/a.wav"),
            wav16,
        );
        let one_pass_plan = plan_batch(
            std::slice::from_ref(&batch_input),
            &dsp_configs[2],
            caps,
            CaseSensitivity::Sensitive,
        )
        .unwrap();
        let two_pass_plan = plan_batch(
            &[batch_input],
            &dsp_configs[3],
            caps,
            CaseSensitivity::Sensitive,
        )
        .unwrap();
        assert_eq!(one_pass_plan.jobs[0].estimated_weight, 2.0);
        assert_eq!(two_pass_plan.jobs[0].estimated_weight, 4.0);
    }

    #[test]
    fn validate_plan_capabilities_rejects_missing_encoders_and_loudnorm() {
        use crate::contracts::LoudnormConfig;

        let wav16 = make_probe(
            "pcm_s16le",
            false,
            "wav",
            48_000,
            2,
            Some(SampleFormat::Int(16)),
        );
        let input = BatchInput::new(
            IoEndpoint::local_path("in/a.wav"),
            IoEndpoint::local_path("out/a.out"),
            wav16,
        );

        let cases: &[(&str, JobConfig, PlannerCapabilities)] = &[
            (
                "libopus",
                JobConfig {
                    format: TargetFormat::Opus,
                    ..JobConfig::default()
                },
                PlannerCapabilities {
                    has_libopus: false,
                    ..PlannerCapabilities::default()
                },
            ),
            (
                "libmp3lame",
                JobConfig {
                    format: TargetFormat::Mp3,
                    ..JobConfig::default()
                },
                PlannerCapabilities {
                    has_libmp3lame: false,
                    ..PlannerCapabilities::default()
                },
            ),
            (
                "flac",
                JobConfig {
                    format: TargetFormat::Flac,
                    ..JobConfig::default()
                },
                PlannerCapabilities {
                    has_flac: false,
                    ..PlannerCapabilities::default()
                },
            ),
            (
                "alac",
                JobConfig {
                    format: TargetFormat::Alac,
                    ..JobConfig::default()
                },
                PlannerCapabilities {
                    has_alac: false,
                    ..PlannerCapabilities::default()
                },
            ),
            (
                "aac",
                JobConfig {
                    format: TargetFormat::Aac,
                    ..JobConfig::default()
                },
                PlannerCapabilities {
                    has_libfdk_aac: false,
                    has_aac: false,
                    ..PlannerCapabilities::default()
                },
            ),
            (
                "loudnorm",
                JobConfig {
                    format: TargetFormat::Wav,
                    loudnorm: Some(LoudnormConfig::one_pass()),
                    ..JobConfig::default()
                },
                PlannerCapabilities {
                    has_loudnorm: false,
                    ..PlannerCapabilities::default()
                },
            ),
            (
                "loudnorm",
                JobConfig {
                    format: TargetFormat::Wav,
                    loudnorm: Some(LoudnormConfig::two_pass_linear()),
                    ..JobConfig::default()
                },
                PlannerCapabilities {
                    has_loudnorm: false,
                    ..PlannerCapabilities::default()
                },
            ),
        ];

        for (expected_cap, cfg, caps) in cases {
            let err = plan_batch(
                std::slice::from_ref(&input),
                cfg,
                *caps,
                CaseSensitivity::Sensitive,
            )
            .expect_err("missing capability must fail fast during plan_batch");
            assert!(
                matches!(err, PlanError::MissingCapability { ref capability, .. } if capability == expected_cap),
                "expected MissingCapability({expected_cap}), got {err:?}"
            );
        }

        // AAC with libfdk_aac present succeeds even if native `aac` is reported false.
        let aac_fdk_ok = plan_batch(
            std::slice::from_ref(&input),
            &JobConfig {
                format: TargetFormat::Aac,
                ..JobConfig::default()
            },
            PlannerCapabilities {
                has_libfdk_aac: true,
                has_aac: false,
                ..PlannerCapabilities::default()
            },
            CaseSensitivity::Sensitive,
        );
        assert!(aac_fdk_ok.is_ok());
    }

    #[test]
    fn validate_plan_capabilities_allows_stream_copy_and_skipped_jobs() {
        use crate::contracts::LoudnormConfig;

        let mut opus_probe = make_probe("opus", true, "ogg", 48_000, 2, None);
        opus_probe.bitrate_bps = Some(128_000);

        let no_opus_caps = PlannerCapabilities {
            has_libopus: false,
            has_loudnorm: false,
            ..PlannerCapabilities::default()
        };

        // StreamCopyFile does not invoke libopus encoder -> succeeds.
        let copy_input = BatchInput::new(
            IoEndpoint::local_path("in/a.opus"),
            IoEndpoint::local_path("out/a.opus"),
            opus_probe.clone(),
        );
        let cfg = JobConfig {
            format: TargetFormat::Opus,
            bitrate_kbps: Some(128),
            ..JobConfig::default()
        };
        let copy_plan = plan_batch(
            &[copy_input],
            &cfg,
            no_opus_caps,
            CaseSensitivity::Sensitive,
        )
        .expect("stream copy must succeed without libopus");
        assert!(matches!(
            copy_plan.jobs[0].action,
            PlannedAction::StreamCopyFile
        ));

        // SkipExisting does not invoke encoder or loudnorm -> succeeds.
        let wav_probe = make_probe(
            "pcm_s16le",
            false,
            "wav",
            48_000,
            2,
            Some(SampleFormat::Int(16)),
        );
        let skip_input = BatchInput::new(
            IoEndpoint::local_path("in/b.wav"),
            IoEndpoint::local_path("out/b.opus"),
            wav_probe,
        )
        .with_destination_state(DestinationState::Existing {
            source_modified: None,
            destination_modified: None,
            same_file: false,
        });
        let ln_cfg = JobConfig {
            format: TargetFormat::Opus,
            loudnorm: Some(LoudnormConfig::one_pass()),
            conflict_policy: ConflictPolicy::Skip,
            ..JobConfig::default()
        };
        let skip_plan = plan_batch(
            &[skip_input],
            &ln_cfg,
            no_opus_caps,
            CaseSensitivity::Sensitive,
        )
        .expect("skipped jobs must not fail capability pre-flight");
        assert!(matches!(
            skip_plan.jobs[0].action,
            PlannedAction::SkipExisting
        ));
    }

    #[test]
    fn planner_capabilities_deserializes_legacy_two_field_json() {
        let caps: PlannerCapabilities =
            serde_json::from_str(r#"{"has_libsoxr":false,"has_libfdk_aac":true}"#)
                .expect("legacy 2-field PlannerCapabilities JSON must deserialize");
        assert!(!caps.has_libsoxr);
        assert!(caps.has_libfdk_aac);
        assert!(caps.has_libopus);
        assert!(caps.has_libmp3lame);
        assert!(caps.has_flac);
        assert!(caps.has_alac);
        assert!(caps.has_aac);
        assert!(caps.has_loudnorm);
    }
}
