//! Pure per-file action planner and pre-flight batch validator deciding between
//! `StreamCopyFile` (`fs::copy`), `StreamCopyRemux` (`ffmpeg -c:a copy`), and full DSP `Convert`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::contracts::{
    AudioProbe, BatchPlan, ChannelMode, ConflictPolicy, ConversionPlan, DecisionCategory,
    DecisionNote, DestinationState, IoEndpoint, JobConfig, PlanError, PlannedAction, PlannedJob,
    RemuxPlan, TargetFormat,
};
use crate::dsp::{
    PlannerCapabilities, format_supports_cover, plan_conversion, resolve_cover_policy,
};
use crate::explain::format_rate_khz;
use crate::paths::{CaseSensitivity, endpoints_equivalent, normalize_endpoint_key};

/// Result of [`plan_action`]: the decided [`PlannedAction`], planner warnings, and structured
/// [`DecisionNote`] rationales.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedDecision {
    pub action: PlannedAction,
    pub warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub decision_notes: Vec<DecisionNote>,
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
        let (warnings, decision_notes) = if is_skipped {
            let skip_note = match action {
                PlannedAction::SkipExisting => DecisionNote::new(
                    DecisionCategory::Action,
                    "skip (existing)",
                    "destination already exists and conflict policy is skip",
                ),
                PlannedAction::SkipUpToDate if same_endpoint => DecisionNote::new(
                    DecisionCategory::Action,
                    "skip (already matches target)",
                    "in-place source already matches target specs; skipped redundant self-copy",
                ),
                PlannedAction::SkipUpToDate => DecisionNote::new(
                    DecisionCategory::Action,
                    "skip (up to date)",
                    "destination is newer than or equal to source (--update)",
                ),
                _ => unreachable!(),
            };
            (Vec::new(), vec![skip_note])
        } else {
            (decision.warnings, decision.decision_notes)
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
            decision_notes,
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

    match try_stream_copy(probe, config, &converted.plan) {
        Ok(decision) => Ok(decision),
        Err(reencode_reasons) => {
            let mut notes = Vec::with_capacity(1 + converted.decision_notes.len());
            notes.push(DecisionNote::new(
                DecisionCategory::Action,
                "convert",
                format!("stream copy unavailable: {}", reencode_reasons.join("; ")),
            ));
            notes.extend(converted.decision_notes);
            Ok(PlannedDecision {
                action: PlannedAction::Convert(converted.plan),
                warnings: converted.warnings,
                decision_notes: notes,
            })
        }
    }
}

fn try_stream_copy(
    probe: &AudioProbe,
    config: &JobConfig,
    plan: &ConversionPlan,
) -> Result<PlannedDecision, Vec<String>> {
    let mut blockers = Vec::new();

    if config.force_reencode {
        blockers.push("--force-reencode requested".to_string());
    }

    // Any active channel extraction (`pan`) or optional DSP filter disables Stream Copy.
    if matches!(
        config.channels,
        ChannelMode::Left | ChannelMode::Right | ChannelMode::SingleChannel(_)
    ) {
        blockers.push("single-channel extraction (pan) active".to_string());
    }
    if config.has_optional_dsp() {
        blockers.push("optional DSP filter active".to_string());
    }

    // Channels and sample rate must already satisfy the resolved target.
    if plan.channels != probe.channels {
        blockers.push(format!(
            "channel count changes ({}ch -> {}ch)",
            probe.channels, plan.channels
        ));
    }
    if plan.sample_rate != probe.sample_rate {
        blockers.push(format!(
            "sample rate changes ({} -> {})",
            format_rate_khz(probe.sample_rate),
            format_rate_khz(plan.sample_rate)
        ));
    }

    match config.format {
        TargetFormat::Wav => {
            // Exact PCM encoder match verifies both bit depth and signedness/endianness.
            if !probe.codec.eq_ignore_ascii_case(&plan.encoder) {
                blockers.push(format!(
                    "PCM format differs ({} -> {})",
                    probe.codec, plan.encoder
                ));
            }
        }
        TargetFormat::Flac => {
            // Explicit --compression disables Stream Copy so requested recompression runs.
            if config.compression.is_some() {
                blockers.push("explicit --compression requested".to_string());
            }
            if !probe.codec.eq_ignore_ascii_case("flac") {
                blockers.push(format!("codec differs ({} -> flac)", probe.codec));
            } else if probe.sample_format != plan.sample_format {
                blockers.push("sample bit depth differs".to_string());
            }
        }
        TargetFormat::Alac => {
            // Explicit --compression disables Stream Copy so requested recompression runs.
            if config.compression.is_some() {
                blockers.push("explicit --compression requested".to_string());
            }
            if !probe.codec.eq_ignore_ascii_case("alac") {
                blockers.push(format!("codec differs ({} -> alac)", probe.codec));
            } else if probe.sample_format != plan.sample_format {
                blockers.push("sample bit depth differs".to_string());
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
                blockers.push(format!(
                    "codec differs ({} -> {expected_codec})",
                    probe.codec
                ));
            } else if let Some(target_kbps) = config.bitrate_kbps {
                // Unified 1.05x lossy threshold: re-encode only when --bitrate is explicitly
                // requested and source bitrate exceeds target_bitrate * 1.05 (or is unknown).
                let target_bps = u64::from(target_kbps) * 1_000;
                match probe.bitrate_bps {
                    None => {
                        blockers.push("source bitrate unknown with explicit --bitrate".to_string());
                    }
                    Some(src_bps) if u128::from(src_bps) * 100 > u128::from(target_bps) * 105 => {
                        let src_kbps = src_bps.saturating_add(500) / 1_000;
                        blockers.push(format!(
                            "source bitrate ({src_kbps} kbps) exceeds 1.05x target tolerance ({target_kbps} kbps)"
                        ));
                    }
                    Some(_) => {}
                }
            }
        }
    }

    if !blockers.is_empty() {
        return Err(blockers);
    }

    let container_matches = container_matches_target(&probe.container, config.format);
    let is_mp4_target = matches!(config.format, TargetFormat::Alac | TargetFormat::Aac);
    let needs_faststart_remux = is_mp4_target && probe.mp4_faststart != Some(true);
    let format_forbids_cover = !format_supports_cover(config.format);
    let must_strip_cover =
        probe.cover_art.is_some() && (config.strip_cover || format_forbids_cover);

    // Block direct fs::copy whenever a real video track exists, container differs, MP4 moov is not
    // confirmed before mdat, or an embedded cover must be stripped.
    let mut remux_reasons = Vec::new();
    if probe.has_video_track {
        remux_reasons.push("real video track excluded".to_string());
    }
    if !container_matches {
        remux_reasons.push(format!(
            "container differs ({} -> {})",
            probe.container,
            config.format.extension()
        ));
    }
    if needs_faststart_remux {
        remux_reasons.push("MP4 moov atom not confirmed before mdat (+faststart)".to_string());
    }
    if must_strip_cover {
        if config.strip_cover {
            remux_reasons.push("embedded cover art stripped via --strip-cover".to_string());
        } else {
            remux_reasons.push(format!(
                "target format {} does not support embedded cover art",
                config.format
            ));
        }
    }

    if remux_reasons.is_empty() {
        let mut copy_reasons =
            vec!["codec, container, sample rate, and channels already match target".to_string()];
        if config.format.is_lossless() {
            copy_reasons.push("bit depth matches target".to_string());
        } else if let Some(target_kbps) = config.bitrate_kbps
            && let Some(src_bps) = probe.bitrate_bps
        {
            let src_kbps = src_bps.saturating_add(500) / 1_000;
            copy_reasons.push(format!(
                "source bitrate ({src_kbps} kbps) is within 1.05x target tolerance ({target_kbps} kbps)"
            ));
        }
        if is_mp4_target {
            copy_reasons.push("MP4 +faststart already confirmed".to_string());
        }

        let mut decision_notes = vec![DecisionNote::new(
            DecisionCategory::Action,
            "stream-copy (fs::copy)",
            copy_reasons.join("; "),
        )];
        if probe.cover_art.is_some() {
            decision_notes.push(DecisionNote::new(
                DecisionCategory::CoverArt,
                "preserve (fs::copy)",
                "embedded cover art kept intact in copied file",
            ));
        }

        return Ok(PlannedDecision {
            action: PlannedAction::StreamCopyFile,
            warnings: Vec::new(),
            decision_notes,
        });
    }

    let cover = resolve_cover_policy(probe, config);
    let warnings = cover.warning.into_iter().collect();
    let mut decision_notes = vec![DecisionNote::new(
        DecisionCategory::Action,
        "stream-copy (remux)",
        format!(
            "audio stream compatible (-c:a copy); remux required: {}",
            remux_reasons.join("; ")
        ),
    )];
    if let Some(note) = cover.note {
        decision_notes.push(note);
    }

    Ok(PlannedDecision {
        action: PlannedAction::StreamCopyRemux(RemuxPlan {
            container: config.format.extension().to_string(),
            mp4_faststart: is_mp4_target,
            strip_cover: cover.strip_cover,
            copy_cover_stream_index: cover.copy_cover_stream_index,
        }),
        warnings,
        decision_notes,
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
#[path = "planner_tests.rs"]
mod tests;
