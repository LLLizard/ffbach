//! Declarative domain presets (`asr`, `voice`, `archive`, `portable`), pure `presets.toml`
//! parser/validator, and deterministic CLI-override merging (`Owned + Serde`).

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use serde::de::{self, Deserializer, Visitor};
use serde::{Deserialize, Serialize, Serializer};
use thiserror::Error;

use crate::contracts::{
    BitDepthMode, ChannelMode, ConflictPolicy, DEFAULT_HIGHPASS_HZ, DEFAULT_LOUDNORM_LRA,
    DEFAULT_LOUDNORM_LUFS, DEFAULT_LOUDNORM_TP, DEFAULT_SILENCE_DURATION_SECS,
    DEFAULT_SILENCE_THRESHOLD_DB, ExplicitFormatFlags, JobConfig, LoudnormConfig, LoudnormMode,
    PlanError, SilenceTrimConfig, TargetFormat,
};
use crate::dsp::{
    FLAC_MAX_COMPRESSION, MAX_BITRATE_KBPS, MAX_HIGHPASS_HZ, MAX_LOUDNORM_LRA, MAX_LOUDNORM_LUFS,
    MAX_LOUDNORM_TP, MAX_SILENCE_DURATION_SECS, MAX_SILENCE_THRESHOLD_DB, MIN_BITRATE_KBPS,
    MIN_HIGHPASS_HZ, MIN_LOUDNORM_LRA, MIN_LOUDNORM_LUFS, MIN_LOUDNORM_TP,
    MIN_SILENCE_THRESHOLD_DB, resolve_job_config, validate_job_config,
};

/// Native AAC fallback CBR bitrate (in kbps) for the built-in `portable` preset when `libfdk_aac`
/// is unavailable.
pub const PORTABLE_AAC_FALLBACK_BITRATE_KBPS: u32 = 256;

/// Commented starter `presets.toml` scaffold written by `ffbach presets --init`.
///
/// All examples are commented out by default so initializing the file never alters the active
/// catalog unexpectedly, while remaining valid TOML and ready to uncomment and customize.
pub const STARTER_PRESETS_TOML: &str = r#"# ffbach custom presets configuration
#
# Built-in presets (always available unless overridden by canonical name):
#   - asr      (alias: whisper)  -> 16 kHz mono 16-bit FLAC (comp=5), strip cover
#   - voice    (alias: podcast)  -> mono 64k Opus, 80 Hz highpass, -16 LUFS loudnorm, strip cover
#   - archive                    -> lossless FLAC (auto 16/24-bit, comp=8), keep cover
#   - portable                   -> AAC in .m4a (+faststart, fdk VBR 5 / 256k), keep cover
#
# Define custom presets as top-level TOML tables below, then verify with:
#   ffbach presets
#   ffbach doctor
#
# Supported keys per preset table:
#   description       = "..."
#   aliases           = ["short_name"]
#   format            = "wav" | "flac" | "alac" | "m4a" | "aac" | "mp3" | "opus"
#   sample_rate       = 48000                  # integer Hz (alias: rate)
#   bits              = "auto" | "16" | "24" | "32f"   # lossless only (32f WAV only)
#   channels          = "keep" | "mono" | "stereo" | "left" | "right" | "ch:<N>"
#   bitrate           = 128                    # kbps (12..=512, lossy formats only)
#   compression       = 8                      # FLAC 0..=12, ALAC 0..=2
#   highpass          = 80                     # Hz (or true for default 80 Hz)
#   trim_silence      = true                   # streaming silenceremove
#   silence_threshold = -50.0                  # dB (requires trim_silence = true)
#   silence_duration  = 0.5                    # seconds (requires trim_silence = true)
#   loudnorm          = "1pass" | "linear"     # (or true for 1pass)
#   lufs              = -16.0                  # target LUFS (requires loudnorm)
#   tp                = -1.5                   # max True Peak dBTP (requires loudnorm)
#   strip_cover       = true                   # strip embedded cover art (-vn)

# [audiobook]
# description = "Compact mono spoken-word Opus with 2-pass linear loudness"
# aliases = ["book"]
# format = "opus"
# channels = "mono"
# bitrate = 48
# highpass = 80
# trim_silence = true
# silence_threshold = -45.0
# silence_duration = 0.75
# loudnorm = "linear"
# lufs = -18.0
# tp = -1.0
# strip_cover = true

# [music_mobile]
# description = "Transparent 192 kbps Opus preserving stereo and sample rate"
# format = "opus"
# channels = "keep"
# bitrate = 192
# strip_cover = true
"#;

/// Origin of a preset entry in [`PresetCatalog`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PresetSource {
    /// Built-in domain preset shipped with `ffbach`.
    BuiltIn,
    /// Custom preset loaded from user `presets.toml`.
    User,
}

/// Declarative preset definition shared by built-in presets and user `presets.toml`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PresetSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "serde_target_format"
    )]
    pub format: Option<TargetFormat>,
    #[serde(default, alias = "rate", skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
    #[serde(
        default,
        rename = "bits",
        alias = "bit_depth",
        skip_serializing_if = "Option::is_none",
        with = "serde_bit_depth"
    )]
    pub bit_depth: Option<BitDepthMode>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "serde_channel_mode"
    )]
    pub channels: Option<ChannelMode>,
    #[serde(
        default,
        rename = "bitrate",
        alias = "bitrate_kbps",
        skip_serializing_if = "Option::is_none"
    )]
    pub bitrate_kbps: Option<u32>,
    #[serde(
        default,
        rename = "aac_fallback_bitrate",
        alias = "aac_fallback_bitrate_kbps",
        skip_serializing_if = "Option::is_none"
    )]
    pub aac_fallback_bitrate_kbps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compression: Option<u8>,
    #[serde(
        default,
        rename = "highpass",
        alias = "highpass_hz",
        skip_serializing_if = "Option::is_none",
        with = "serde_highpass"
    )]
    pub highpass_hz: Option<f64>,
    #[serde(default)]
    pub trim_silence: bool,
    #[serde(
        default,
        rename = "silence_threshold",
        alias = "silence_threshold_db",
        skip_serializing_if = "Option::is_none"
    )]
    pub silence_threshold_db: Option<f64>,
    #[serde(
        default,
        rename = "silence_duration",
        alias = "silence_duration_secs",
        skip_serializing_if = "Option::is_none"
    )]
    pub silence_duration_secs: Option<f64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "serde_loudnorm_mode"
    )]
    pub loudnorm: Option<LoudnormMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lufs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tp: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lra: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strip_cover: Option<bool>,
}

/// Named preset record with provenance ([`PresetSource::BuiltIn`] or [`PresetSource::User`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PresetEntry {
    pub name: String,
    pub source: PresetSource,
    pub spec: PresetSpec,
}

/// Errors produced when parsing, validating, or looking up presets.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
#[non_exhaustive]
pub enum PresetError {
    #[error("failed to parse presets.toml: {message}")]
    Parse { message: String },
    #[error("duplicate preset name '{name}' (case-insensitive) in presets.toml")]
    DuplicateName { name: String },
    #[error("preset alias '{alias}' on '{preset}' conflicts with '{existing}'")]
    AliasConflict {
        preset: String,
        alias: String,
        existing: String,
    },
    #[error("invalid preset '{name}': {reason}")]
    InvalidPreset { name: String, reason: String },
    #[error("unknown preset '{name}'; available presets: {available}")]
    UnknownPreset { name: String, available: String },
}

/// Resolved catalog combining built-in presets with optional user `presets.toml` entries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PresetCatalog {
    entries: Vec<PresetEntry>,
}

impl Default for PresetCatalog {
    fn default() -> Self {
        Self::built_in()
    }
}

impl PresetCatalog {
    /// Returns a catalog containing only the four built-in domain presets (`asr`, `voice`,
    /// `archive`, `portable`).
    pub fn built_in() -> Self {
        Self {
            entries: builtin_presets(),
        }
    }

    /// Parses user `presets.toml` content and overlays valid custom presets onto built-ins.
    pub fn from_toml(toml_content: &str) -> Result<Self, PresetError> {
        let user_entries = parse_presets_toml(toml_content)?;
        Self::with_user_presets(user_entries)
    }

    /// Overlays validated user presets onto built-ins.
    ///
    /// A user preset with the same canonical name as a built-in (case-insensitive) overrides it.
    /// Built-in aliases (such as `whisper -> asr` and `podcast -> voice`) continue pointing to the
    /// overridden canonical preset unless a user preset claims that alias or name explicitly.
    pub fn with_user_presets(user_entries: Vec<PresetEntry>) -> Result<Self, PresetError> {
        validate_user_entry_set(&user_entries)?;

        let mut entries = builtin_presets();

        // Collect all lowercase names and aliases explicitly claimed by user presets so we can
        // detach any built-in alias that a user preset explicitly reclaims.
        let mut user_claimed = HashMap::<String, String>::new();
        for user in &user_entries {
            user_claimed.insert(user.name.to_ascii_lowercase(), user.name.clone());
            for alias in &user.spec.aliases {
                user_claimed.insert(alias.to_ascii_lowercase(), user.name.clone());
            }
        }

        for entry in &mut entries {
            let entry_key = entry.name.to_ascii_lowercase();
            entry.spec.aliases.retain(|alias| {
                let alias_key = alias.to_ascii_lowercase();
                match user_claimed.get(&alias_key) {
                    None => true,
                    Some(owner) => owner.eq_ignore_ascii_case(&entry_key),
                }
            });
        }

        for mut user in user_entries {
            user.source = PresetSource::User;
            let key = user.name.to_ascii_lowercase();
            if let Some(existing) = entries
                .iter_mut()
                .find(|entry| entry.name.eq_ignore_ascii_case(&key))
            {
                // Keep non-conflicting built-in aliases on an overridden built-in preset.
                for builtin_alias in &existing.spec.aliases {
                    let alias_key = builtin_alias.to_ascii_lowercase();
                    let already_listed = user
                        .spec
                        .aliases
                        .iter()
                        .any(|a| a.eq_ignore_ascii_case(&alias_key));
                    let claimed_elsewhere = user_claimed
                        .get(&alias_key)
                        .is_some_and(|owner| !owner.eq_ignore_ascii_case(&key));
                    if !already_listed && !claimed_elsewhere {
                        user.spec.aliases.push(builtin_alias.clone());
                    }
                }
                *existing = user;
            } else {
                entries.push(user);
            }
        }

        Ok(Self { entries })
    }

    /// Returns all catalog entries in deterministic order (built-ins first, then user presets).
    pub fn entries(&self) -> &[PresetEntry] {
        &self.entries
    }

    /// Returns names of user-defined or user-overridden presets in deterministic order.
    pub fn user_preset_names(&self) -> Vec<&str> {
        self.entries
            .iter()
            .filter(|entry| entry.source == PresetSource::User)
            .map(|entry| entry.name.as_str())
            .collect()
    }

    /// Looks up a preset by canonical name or alias (case-insensitive, trimmed).
    pub fn get(&self, name: &str) -> Option<&PresetEntry> {
        let needle = name.trim();
        if needle.is_empty() {
            return None;
        }
        self.entries.iter().find(|entry| {
            entry.name.eq_ignore_ascii_case(needle)
                || entry
                    .spec
                    .aliases
                    .iter()
                    .any(|alias| alias.eq_ignore_ascii_case(needle))
        })
    }

    /// Resolves a preset by name or alias, returning [`PresetError::UnknownPreset`] with a list of
    /// available presets if not found.
    pub fn resolve(&self, name: &str) -> Result<&PresetEntry, PresetError> {
        self.get(name).ok_or_else(|| PresetError::UnknownPreset {
            name: name.trim().to_string(),
            available: self.available_names_display(),
        })
    }

    /// Formats available preset names and aliases for help and error messages.
    pub fn available_names_display(&self) -> String {
        self.entries
            .iter()
            .map(|entry| {
                if entry.spec.aliases.is_empty() {
                    entry.name.clone()
                } else {
                    format!("{} ({})", entry.name, entry.spec.aliases.join(", "))
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Explicit user/CLI overrides (including negative override flags) merged on top of an optional
/// [`PresetSpec`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct JobOverrides {
    pub format: Option<TargetFormat>,
    pub sample_rate: Option<u32>,
    pub bit_depth: Option<BitDepthMode>,
    pub channels: Option<ChannelMode>,
    pub bitrate_kbps: Option<u32>,
    pub compression: Option<u8>,
    pub highpass_hz: Option<f64>,
    pub no_highpass: bool,
    pub trim_silence: bool,
    pub no_trim_silence: bool,
    pub silence_threshold_db: Option<f64>,
    pub silence_duration_secs: Option<f64>,
    pub loudnorm: Option<LoudnormMode>,
    pub no_loudnorm: bool,
    pub lufs: Option<f64>,
    pub tp: Option<f64>,
    pub lra: Option<f64>,
    pub strip_cover: bool,
    pub keep_cover: bool,
    pub force_reencode: bool,
    pub in_place: bool,
    pub delete_source: bool,
    pub conflict_policy: ConflictPolicy,
    pub dry_run: bool,
}

/// Returns the four built-in domain presets defined by the specification:
/// - `asr` (alias `whisper`)
/// - `voice` (alias `podcast`)
/// - `archive`
/// - `portable`
pub fn builtin_presets() -> Vec<PresetEntry> {
    vec![
        PresetEntry {
            name: "asr".to_string(),
            source: PresetSource::BuiltIn,
            spec: PresetSpec {
                description: Some(
                    "16 kHz mono 16-bit FLAC (comp=5, SoX 20) for ASR / Whisper pipelines"
                        .to_string(),
                ),
                aliases: vec!["whisper".to_string()],
                format: Some(TargetFormat::Flac),
                sample_rate: Some(16_000),
                bit_depth: Some(BitDepthMode::Bits16),
                channels: Some(ChannelMode::Mono),
                compression: Some(5),
                strip_cover: Some(true),
                ..PresetSpec::default()
            },
        },
        PresetEntry {
            name: "voice".to_string(),
            source: PresetSource::BuiltIn,
            spec: PresetSpec {
                description: Some(
                    "Mono 64 kbps Opus (48 kHz or Opus native) with 80 Hz high-pass and -16 LUFS loudnorm"
                        .to_string(),
                ),
                aliases: vec!["podcast".to_string()],
                format: Some(TargetFormat::Opus),
                sample_rate: None,
                channels: Some(ChannelMode::Mono),
                bitrate_kbps: Some(64),
                highpass_hz: Some(DEFAULT_HIGHPASS_HZ),
                loudnorm: Some(LoudnormMode::OnePass),
                lufs: Some(DEFAULT_LOUDNORM_LUFS),
                tp: Some(DEFAULT_LOUDNORM_TP),
                lra: Some(DEFAULT_LOUDNORM_LRA),
                strip_cover: Some(true),
                ..PresetSpec::default()
            },
        },
        PresetEntry {
            name: "archive".to_string(),
            source: PresetSource::BuiltIn,
            spec: PresetSpec {
                description: Some(
                    "Lossless FLAC (auto 16/24-bit, comp=8) preserving channels, rate, and cover art"
                        .to_string(),
                ),
                format: Some(TargetFormat::Flac),
                bit_depth: Some(BitDepthMode::Auto),
                channels: Some(ChannelMode::Keep),
                // Uses FLAC's default comp=8 so matching FLAC sources remain eligible for Stream Copy.
                compression: None,
                strip_cover: Some(false),
                ..PresetSpec::default()
            },
        },
        PresetEntry {
            name: "portable".to_string(),
            source: PresetSource::BuiltIn,
            spec: PresetSpec {
                description: Some(
                    "AAC in .m4a (+faststart) using libfdk_aac VBR 5 or 256 kbps CBR, preserving cover art"
                        .to_string(),
                ),
                format: Some(TargetFormat::Aac),
                channels: Some(ChannelMode::Keep),
                aac_fallback_bitrate_kbps: Some(PORTABLE_AAC_FALLBACK_BITRATE_KBPS),
                strip_cover: Some(false),
                ..PresetSpec::default()
            },
        },
    ]
}

/// Parses and validates user `presets.toml` content into [`PresetEntry`] items.
///
/// Expected TOML layout uses top-level preset tables:
/// ```toml
/// [audiobook]
/// format = "opus"
/// channels = "mono"
/// bitrate = 48
/// highpass = 80
/// loudnorm = "linear"
/// strip_cover = true
/// ```
pub fn parse_presets_toml(input: &str) -> Result<Vec<PresetEntry>, PresetError> {
    let raw_map: BTreeMap<String, PresetSpec> =
        toml::from_str(input).map_err(|err| PresetError::Parse {
            message: err.to_string(),
        })?;

    let entries: Vec<PresetEntry> = raw_map
        .into_iter()
        .map(|(name, spec)| PresetEntry {
            name,
            source: PresetSource::User,
            spec,
        })
        .collect();

    validate_user_entry_set(&entries)?;
    Ok(entries)
}

/// Validates a single preset name and declarative [`PresetSpec`].
pub fn validate_preset_spec(name: &str, spec: &PresetSpec) -> Result<(), PresetError> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed != name || name.chars().any(char::is_whitespace) {
        return Err(PresetError::InvalidPreset {
            name: name.to_string(),
            reason: "preset name must be non-empty and contain no whitespace".to_string(),
        });
    }

    let mut seen_aliases = HashMap::<String, String>::new();
    for alias in &spec.aliases {
        let alias_trimmed = alias.trim();
        if alias_trimmed.is_empty()
            || alias_trimmed != alias
            || alias.chars().any(char::is_whitespace)
        {
            return Err(PresetError::InvalidPreset {
                name: name.to_string(),
                reason: format!("alias '{alias}' must be non-empty and contain no whitespace"),
            });
        }
        let alias_key = alias.to_ascii_lowercase();
        if alias_key == name.to_ascii_lowercase() {
            return Err(PresetError::InvalidPreset {
                name: name.to_string(),
                reason: format!("alias '{alias}' duplicates the preset's own name"),
            });
        }
        if let Some(prev) = seen_aliases.insert(alias_key, alias.clone()) {
            return Err(PresetError::InvalidPreset {
                name: name.to_string(),
                reason: format!("duplicate alias '{alias}' (already listed as '{prev}')"),
            });
        }
    }

    if (spec.silence_threshold_db.is_some() || spec.silence_duration_secs.is_some())
        && !spec.trim_silence
    {
        return Err(PresetError::InvalidPreset {
            name: name.to_string(),
            reason: "silence_threshold and silence_duration require trim_silence = true"
                .to_string(),
        });
    }

    if (spec.lufs.is_some() || spec.tp.is_some() || spec.lra.is_some()) && spec.loudnorm.is_none() {
        return Err(PresetError::InvalidPreset {
            name: name.to_string(),
            reason: "lufs, tp, and lra require loudnorm to be enabled".to_string(),
        });
    }

    if spec.sample_rate == Some(0) {
        return Err(PresetError::InvalidPreset {
            name: name.to_string(),
            reason: "sample_rate must be greater than 0 Hz".to_string(),
        });
    }

    if let Some(hz) = spec.highpass_hz
        && (!hz.is_finite() || !(MIN_HIGHPASS_HZ..=MAX_HIGHPASS_HZ).contains(&hz))
    {
        return Err(PresetError::InvalidPreset {
            name: name.to_string(),
            reason: format!(
                "highpass must be in {MIN_HIGHPASS_HZ}..={MAX_HIGHPASS_HZ} Hz, got {hz}"
            ),
        });
    }

    if let Some(db) = spec.silence_threshold_db
        && (!db.is_finite() || !(MIN_SILENCE_THRESHOLD_DB..=MAX_SILENCE_THRESHOLD_DB).contains(&db))
    {
        return Err(PresetError::InvalidPreset {
            name: name.to_string(),
            reason: format!(
                "silence_threshold must be in {MIN_SILENCE_THRESHOLD_DB}..={MAX_SILENCE_THRESHOLD_DB} dB, got {db}"
            ),
        });
    }

    if let Some(dur) = spec.silence_duration_secs
        && (!dur.is_finite() || dur <= 0.0 || dur > MAX_SILENCE_DURATION_SECS)
    {
        return Err(PresetError::InvalidPreset {
            name: name.to_string(),
            reason: format!(
                "silence_duration must be greater than 0s and at most {MAX_SILENCE_DURATION_SECS}s, got {dur}s"
            ),
        });
    }

    if let Some(lufs) = spec.lufs
        && (!lufs.is_finite() || !(MIN_LOUDNORM_LUFS..=MAX_LOUDNORM_LUFS).contains(&lufs))
    {
        return Err(PresetError::InvalidPreset {
            name: name.to_string(),
            reason: format!(
                "lufs must be in {MIN_LOUDNORM_LUFS}..={MAX_LOUDNORM_LUFS} LUFS, got {lufs}"
            ),
        });
    }

    if let Some(tp) = spec.tp
        && (!tp.is_finite() || !(MIN_LOUDNORM_TP..=MAX_LOUDNORM_TP).contains(&tp))
    {
        return Err(PresetError::InvalidPreset {
            name: name.to_string(),
            reason: format!("tp must be in {MIN_LOUDNORM_TP}..={MAX_LOUDNORM_TP} dBTP, got {tp}"),
        });
    }

    if let Some(lra) = spec.lra
        && (!lra.is_finite() || !(MIN_LOUDNORM_LRA..=MAX_LOUDNORM_LRA).contains(&lra))
    {
        return Err(PresetError::InvalidPreset {
            name: name.to_string(),
            reason: format!("lra must be in {MIN_LOUDNORM_LRA}..={MAX_LOUDNORM_LRA} LU, got {lra}"),
        });
    }

    if let Some(kbps) = spec.bitrate_kbps
        && !(MIN_BITRATE_KBPS..=MAX_BITRATE_KBPS).contains(&kbps)
    {
        return Err(PresetError::InvalidPreset {
            name: name.to_string(),
            reason: format!(
                "bitrate must be in {MIN_BITRATE_KBPS}..={MAX_BITRATE_KBPS} kbps, got {kbps}"
            ),
        });
    }

    if let Some(kbps) = spec.aac_fallback_bitrate_kbps {
        if !(MIN_BITRATE_KBPS..=MAX_BITRATE_KBPS).contains(&kbps) {
            return Err(PresetError::InvalidPreset {
                name: name.to_string(),
                reason: format!(
                    "aac_fallback_bitrate must be in {MIN_BITRATE_KBPS}..={MAX_BITRATE_KBPS} kbps, got {kbps}"
                ),
            });
        }
        if let Some(fmt) = spec.format
            && fmt != TargetFormat::Aac
        {
            return Err(PresetError::InvalidPreset {
                name: name.to_string(),
                reason: format!(
                    "aac_fallback_bitrate is only valid with format 'm4a'/'aac', not '{fmt}'"
                ),
            });
        }
    }

    if let Some(fmt) = spec.format {
        let cfg = JobConfig {
            format: fmt,
            sample_rate: spec.sample_rate,
            bit_depth: spec.bit_depth.unwrap_or_default(),
            channels: spec.channels.unwrap_or_default(),
            bitrate_kbps: spec.bitrate_kbps,
            aac_fallback_bitrate_kbps: spec.aac_fallback_bitrate_kbps,
            compression: spec.compression,
            highpass_hz: spec.highpass_hz,
            trim_silence: spec.trim_silence.then(|| SilenceTrimConfig {
                threshold_db: spec
                    .silence_threshold_db
                    .unwrap_or(DEFAULT_SILENCE_THRESHOLD_DB),
                duration_secs: spec
                    .silence_duration_secs
                    .unwrap_or(DEFAULT_SILENCE_DURATION_SECS),
            }),
            loudnorm: spec.loudnorm.map(|mode| LoudnormConfig {
                mode,
                target_lufs: spec.lufs.unwrap_or(DEFAULT_LOUDNORM_LUFS),
                target_tp: spec.tp.unwrap_or(DEFAULT_LOUDNORM_TP),
                target_lra: spec.lra.unwrap_or(DEFAULT_LOUDNORM_LRA),
            }),
            strip_cover: spec.strip_cover.unwrap_or(false),
            ..JobConfig::default()
        };

        validate_job_config(&cfg).map_err(|err| PresetError::InvalidPreset {
            name: name.to_string(),
            reason: err.to_string(),
        })?;
    } else if let Some(level) = spec.compression
        && level > FLAC_MAX_COMPRESSION
    {
        return Err(PresetError::InvalidPreset {
            name: name.to_string(),
            reason: format!("compression must be in 0..={FLAC_MAX_COMPRESSION}, got {level}"),
        });
    }

    Ok(())
}

fn validate_user_entry_set(entries: &[PresetEntry]) -> Result<(), PresetError> {
    let mut names = HashMap::<String, String>::new();
    let mut keys = HashMap::<String, String>::new();

    for entry in entries {
        validate_preset_spec(&entry.name, &entry.spec)?;
        let key = entry.name.to_ascii_lowercase();
        if names.insert(key.clone(), entry.name.clone()).is_some() {
            return Err(PresetError::DuplicateName {
                name: entry.name.clone(),
            });
        }
        keys.insert(key, entry.name.clone());
    }

    for entry in entries {
        for alias in &entry.spec.aliases {
            let alias_key = alias.to_ascii_lowercase();
            if let Some(existing) = keys.get(&alias_key) {
                return Err(PresetError::AliasConflict {
                    preset: entry.name.clone(),
                    alias: alias.clone(),
                    existing: existing.clone(),
                });
            }
            keys.insert(alias_key, entry.name.clone());
        }
    }

    Ok(())
}

/// Merges an optional [`PresetSpec`] with explicit [`JobOverrides`] (including negative override
/// flags `--no-highpass`, `--no-loudnorm`, `--no-trim-silence`, and `--keep-cover`), producing a
/// raw [`JobConfig`] and [`ExplicitFormatFlags`] for [`resolve_job_config`].
pub fn merge_preset_and_overrides(
    preset: Option<&PresetSpec>,
    overrides: &JobOverrides,
) -> Result<(JobConfig, ExplicitFormatFlags), PlanError> {
    if overrides.no_highpass && overrides.highpass_hz.is_some() {
        return Err(PlanError::InvalidConfiguration {
            reason: "--no-highpass cannot be combined with --highpass".to_string(),
        });
    }
    if overrides.no_trim_silence
        && (overrides.trim_silence
            || overrides.silence_threshold_db.is_some()
            || overrides.silence_duration_secs.is_some())
    {
        return Err(PlanError::InvalidConfiguration {
            reason: "--no-trim-silence cannot be combined with --trim-silence, --silence-threshold, or --silence-duration"
                .to_string(),
        });
    }
    if overrides.no_loudnorm
        && (overrides.loudnorm.is_some()
            || overrides.lufs.is_some()
            || overrides.tp.is_some()
            || overrides.lra.is_some())
    {
        return Err(PlanError::InvalidConfiguration {
            reason: "--no-loudnorm cannot be combined with --loudnorm, --loudnorm-linear, --lufs, or --tp"
                .to_string(),
        });
    }
    if overrides.strip_cover && overrides.keep_cover {
        return Err(PlanError::InvalidConfiguration {
            reason: "--strip-cover cannot be combined with --keep-cover".to_string(),
        });
    }

    let trim_silence = if overrides.no_trim_silence {
        None
    } else if overrides.trim_silence || preset.is_some_and(|p| p.trim_silence) {
        Some(SilenceTrimConfig {
            threshold_db: overrides
                .silence_threshold_db
                .or_else(|| preset.and_then(|p| p.silence_threshold_db))
                .unwrap_or(DEFAULT_SILENCE_THRESHOLD_DB),
            duration_secs: overrides
                .silence_duration_secs
                .or_else(|| preset.and_then(|p| p.silence_duration_secs))
                .unwrap_or(DEFAULT_SILENCE_DURATION_SECS),
        })
    } else if overrides.silence_threshold_db.is_some() || overrides.silence_duration_secs.is_some()
    {
        return Err(PlanError::InvalidConfiguration {
            reason: "--silence-threshold and --silence-duration require --trim-silence".to_string(),
        });
    } else {
        None
    };

    let loudnorm = if overrides.no_loudnorm {
        None
    } else if let Some(mode) = overrides
        .loudnorm
        .or_else(|| preset.and_then(|p| p.loudnorm))
    {
        Some(LoudnormConfig {
            mode,
            target_lufs: overrides
                .lufs
                .or_else(|| preset.and_then(|p| p.lufs))
                .unwrap_or(DEFAULT_LOUDNORM_LUFS),
            target_tp: overrides
                .tp
                .or_else(|| preset.and_then(|p| p.tp))
                .unwrap_or(DEFAULT_LOUDNORM_TP),
            target_lra: overrides
                .lra
                .or_else(|| preset.and_then(|p| p.lra))
                .unwrap_or(DEFAULT_LOUDNORM_LRA),
        })
    } else if overrides.lufs.is_some() || overrides.tp.is_some() || overrides.lra.is_some() {
        return Err(PlanError::InvalidConfiguration {
            reason: "--lufs and --tp require --loudnorm or --loudnorm-linear".to_string(),
        });
    } else {
        None
    };

    let cfg = JobConfig {
        format: overrides
            .format
            .or_else(|| preset.and_then(|p| p.format))
            .unwrap_or_default(),
        sample_rate: overrides
            .sample_rate
            .or_else(|| preset.and_then(|p| p.sample_rate)),
        bit_depth: overrides
            .bit_depth
            .or_else(|| preset.and_then(|p| p.bit_depth))
            .unwrap_or_default(),
        channels: overrides
            .channels
            .or_else(|| preset.and_then(|p| p.channels))
            .unwrap_or_default(),
        bitrate_kbps: overrides
            .bitrate_kbps
            .or_else(|| preset.and_then(|p| p.bitrate_kbps)),
        aac_fallback_bitrate_kbps: if overrides.bitrate_kbps.is_some() {
            None
        } else {
            preset.and_then(|p| p.aac_fallback_bitrate_kbps)
        },
        compression: overrides
            .compression
            .or_else(|| preset.and_then(|p| p.compression)),
        highpass_hz: if overrides.no_highpass {
            None
        } else {
            overrides
                .highpass_hz
                .or_else(|| preset.and_then(|p| p.highpass_hz))
        },
        trim_silence,
        loudnorm,
        strip_cover: if overrides.strip_cover {
            true
        } else if overrides.keep_cover {
            false
        } else {
            preset.and_then(|p| p.strip_cover).unwrap_or(false)
        },
        force_reencode: overrides.force_reencode,
        in_place: overrides.in_place,
        delete_source: overrides.delete_source,
        conflict_policy: overrides.conflict_policy,
        dry_run: overrides.dry_run,
    };

    let explicit = ExplicitFormatFlags {
        bit_depth: overrides.bit_depth.is_some(),
        bitrate: overrides.bitrate_kbps.is_some(),
        compression: overrides.compression.is_some(),
        sample_rate: overrides.sample_rate.is_some(),
    };

    Ok((cfg, explicit))
}

/// Merges an optional [`PresetSpec`] with [`JobOverrides`] and applies [`resolve_job_config`],
/// rejecting incompatible explicit CLI overrides while silently clearing incompatible preset
/// fields when overriding `-f/--format`.
pub fn resolve_preset_job_config(
    preset: Option<&PresetSpec>,
    overrides: &JobOverrides,
) -> Result<JobConfig, PlanError> {
    let (raw, explicit) = merge_preset_and_overrides(preset, overrides)?;
    resolve_job_config(&raw, explicit)
}

mod serde_target_format {
    use super::*;

    pub fn serialize<S: Serializer>(
        value: &Option<TargetFormat>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match value {
            None => serializer.serialize_none(),
            Some(fmt) => {
                let s = match fmt {
                    TargetFormat::Wav => "wav",
                    TargetFormat::Flac => "flac",
                    TargetFormat::Alac => "alac",
                    TargetFormat::Aac => "m4a",
                    TargetFormat::Mp3 => "mp3",
                    TargetFormat::Opus => "opus",
                };
                serializer.serialize_str(s)
            }
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<TargetFormat>, D::Error> {
        struct FormatVisitor;

        impl<'de> Visitor<'de> for FormatVisitor {
            type Value = Option<TargetFormat>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("audio format string: wav, flac, alac, m4a, aac, mp3, or opus")
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                match v.trim().to_ascii_lowercase().as_str() {
                    "wav" => Ok(Some(TargetFormat::Wav)),
                    "flac" => Ok(Some(TargetFormat::Flac)),
                    "alac" => Ok(Some(TargetFormat::Alac)),
                    "m4a" | "aac" => Ok(Some(TargetFormat::Aac)),
                    "mp3" => Ok(Some(TargetFormat::Mp3)),
                    "opus" => Ok(Some(TargetFormat::Opus)),
                    other => Err(E::custom(format!(
                        "invalid format '{other}'; expected wav, flac, alac, m4a, aac, mp3, or opus"
                    ))),
                }
            }
        }

        deserializer.deserialize_any(FormatVisitor)
    }
}

mod serde_bit_depth {
    use super::*;

    pub fn serialize<S: Serializer>(
        value: &Option<BitDepthMode>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match value {
            None => serializer.serialize_none(),
            Some(mode) => {
                let s = match mode {
                    BitDepthMode::Auto => "auto",
                    BitDepthMode::Bits16 => "16",
                    BitDepthMode::Bits24 => "24",
                    BitDepthMode::Float32 => "32f",
                };
                serializer.serialize_str(s)
            }
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<BitDepthMode>, D::Error> {
        struct BitDepthVisitor;

        impl<'de> Visitor<'de> for BitDepthVisitor {
            type Value = Option<BitDepthMode>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("bit depth: \"auto\", \"16\" (or 16), \"24\" (or 24), or \"32f\"")
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                match v {
                    16 => Ok(Some(BitDepthMode::Bits16)),
                    24 => Ok(Some(BitDepthMode::Bits24)),
                    other => Err(E::custom(format!(
                        "invalid bit depth {other}; expected \"auto\", 16, 24, or \"32f\""
                    ))),
                }
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                match v {
                    16 => Ok(Some(BitDepthMode::Bits16)),
                    24 => Ok(Some(BitDepthMode::Bits24)),
                    other => Err(E::custom(format!(
                        "invalid bit depth {other}; expected \"auto\", 16, 24, or \"32f\""
                    ))),
                }
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                match v.trim().to_ascii_lowercase().as_str() {
                    "auto" => Ok(Some(BitDepthMode::Auto)),
                    "16" => Ok(Some(BitDepthMode::Bits16)),
                    "24" => Ok(Some(BitDepthMode::Bits24)),
                    "32f" => Ok(Some(BitDepthMode::Float32)),
                    other => Err(E::custom(format!(
                        "invalid bit depth '{other}'; expected auto, 16, 24, or 32f"
                    ))),
                }
            }
        }

        deserializer.deserialize_any(BitDepthVisitor)
    }
}

mod serde_channel_mode {
    use super::*;

    pub fn serialize<S: Serializer>(
        value: &Option<ChannelMode>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match value {
            None => serializer.serialize_none(),
            Some(mode) => match mode {
                ChannelMode::Keep => serializer.serialize_str("keep"),
                ChannelMode::Mono => serializer.serialize_str("mono"),
                ChannelMode::Stereo => serializer.serialize_str("stereo"),
                ChannelMode::Left => serializer.serialize_str("left"),
                ChannelMode::Right => serializer.serialize_str("right"),
                ChannelMode::SingleChannel(idx) => serializer.serialize_str(&format!("ch:{idx}")),
            },
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<ChannelMode>, D::Error> {
        struct ChannelVisitor;

        impl<'de> Visitor<'de> for ChannelVisitor {
            type Value = Option<ChannelMode>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("channel mode: keep, mono, stereo, left, right, or ch:<N>")
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                v.parse::<ChannelMode>().map(Some).map_err(E::custom)
            }
        }

        deserializer.deserialize_any(ChannelVisitor)
    }
}

mod serde_highpass {
    use super::*;

    pub fn serialize<S: Serializer>(value: &Option<f64>, serializer: S) -> Result<S::Ok, S::Error> {
        match value {
            None => serializer.serialize_none(),
            Some(hz) => serializer.serialize_f64(*hz),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<f64>, D::Error> {
        struct HighpassVisitor;

        impl<'de> Visitor<'de> for HighpassVisitor {
            type Value = Option<f64>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("high-pass frequency in Hz (number) or boolean")
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(v.then_some(DEFAULT_HIGHPASS_HZ))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(Some(v as f64))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(Some(v as f64))
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                Ok(Some(v))
            }
        }

        deserializer.deserialize_any(HighpassVisitor)
    }
}

mod serde_loudnorm_mode {
    use super::*;

    pub fn serialize<S: Serializer>(
        value: &Option<LoudnormMode>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match value {
            None => serializer.serialize_none(),
            Some(LoudnormMode::OnePass) => serializer.serialize_str("one_pass"),
            Some(LoudnormMode::TwoPassLinear) => serializer.serialize_str("linear"),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<LoudnormMode>, D::Error> {
        struct LoudnormVisitor;

        impl<'de> Visitor<'de> for LoudnormVisitor {
            type Value = Option<LoudnormMode>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(
                    "loudnorm mode: false, true, \"one_pass\"/\"1pass\", or \"linear\"/\"2pass\"",
                )
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(v.then_some(LoudnormMode::OnePass))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                match v.trim().to_ascii_lowercase().as_str() {
                    "none" | "off" | "false" => Ok(None),
                    "one_pass" | "one-pass" | "1pass" | "dynamic" | "fast" | "true" => {
                        Ok(Some(LoudnormMode::OnePass))
                    }
                    "linear" | "two_pass" | "two-pass" | "2pass" | "loudnorm-linear" => {
                        Ok(Some(LoudnormMode::TwoPassLinear))
                    }
                    other => Err(E::custom(format!(
                        "invalid loudnorm mode '{other}'; expected true, false, \"one_pass\", or \"linear\""
                    ))),
                }
            }
        }

        deserializer.deserialize_any(LoudnormVisitor)
    }
}

#[cfg(test)]
mod tests {
    use serde::de::DeserializeOwned;

    use super::*;
    use crate::contracts::{AudioProbe, CoverArtInfo, PlannedAction, ProbeSource, SampleFormat};
    use crate::dsp::{PlannerCapabilities, plan_conversion};
    use crate::planner::plan_action;

    fn assert_boundary_contract<T>()
    where
        T: 'static + Clone + Send + Sync + Serialize + DeserializeOwned,
    {
    }

    fn stereo_48k_24b_wav_probe() -> AudioProbe {
        AudioProbe {
            codec: "pcm_s24le".to_string(),
            is_lossy: false,
            container: "wav".to_string(),
            sample_rate: 48_000,
            channels: 2,
            channel_layout: Some("stereo".to_string()),
            sample_format: Some(SampleFormat::Int(24)),
            bitrate_bps: Some(2_304_000),
            duration_secs: Some(5.0),
            file_size_bytes: 1_440_044,
            has_video_track: false,
            cover_art: Some(CoverArtInfo {
                stream_index: Some(1),
                codec: Some("mjpeg".to_string()),
            }),
            mp4_faststart: None,
            probe_source: ProbeSource::Native,
        }
    }

    #[test]
    fn serde_roundtrip_all_types() {
        assert_boundary_contract::<PresetSource>();
        assert_boundary_contract::<PresetSpec>();
        assert_boundary_contract::<PresetEntry>();
        assert_boundary_contract::<PresetError>();
        assert_boundary_contract::<PresetCatalog>();
        assert_boundary_contract::<JobOverrides>();

        let catalog = PresetCatalog::built_in();
        let json = serde_json::to_string(&catalog).expect("catalog JSON serialize");
        let decoded: PresetCatalog = serde_json::from_str(&json).expect("catalog JSON deserialize");
        assert_eq!(decoded, catalog);
    }

    #[test]
    fn builtin_presets_match_spec_and_aliases() {
        let catalog = PresetCatalog::built_in();
        let wav_probe = stereo_48k_24b_wav_probe();
        let caps_default = PlannerCapabilities {
            has_libsoxr: true,
            has_libfdk_aac: false,
            ..PlannerCapabilities::default()
        };
        let caps_fdk = PlannerCapabilities {
            has_libsoxr: true,
            has_libfdk_aac: true,
            ..PlannerCapabilities::default()
        };

        // 1. `asr` & alias `whisper`: FLAC, mono, 16-bit, comp=5, 16 kHz (SoX 20), --strip-cover, no dynamics.
        let asr = catalog.resolve("asr").unwrap();
        let whisper = catalog.resolve("WHISPER").unwrap();
        assert_eq!(asr, whisper);
        let asr_cfg = resolve_preset_job_config(Some(&asr.spec), &JobOverrides::default()).unwrap();
        assert_eq!(asr_cfg.format, TargetFormat::Flac);
        assert_eq!(asr_cfg.channels, ChannelMode::Mono);
        assert_eq!(asr_cfg.bit_depth, BitDepthMode::Bits16);
        assert_eq!(asr_cfg.compression, Some(5));
        assert_eq!(asr_cfg.sample_rate, Some(16_000));
        assert!(asr_cfg.strip_cover);
        assert!(!asr_cfg.has_optional_dsp());
        let asr_plan = plan_conversion(&wav_probe, &asr_cfg, caps_default).unwrap();
        assert_eq!(asr_plan.plan.encoder, "flac");
        assert_eq!(asr_plan.plan.sample_rate, 16_000);
        assert_eq!(asr_plan.plan.channels, 1);
        assert_eq!(asr_plan.plan.sample_format, Some(SampleFormat::Int(16)));
        assert_eq!(asr_plan.plan.compression, Some(5));
        assert!(asr_plan.plan.strip_cover);
        assert_eq!(
            asr_plan.plan.filter_chain,
            vec![
                "aresample=osr=16000:osf=s16:ochl=mono:resampler=soxr:precision=20:dither_method=triangular_hp"
            ]
        );

        // 2. `voice` & alias `podcast`: Opus, mono, 64 kbps VBR (comp=10), 48 kHz (or Opus native),
        //    --highpass 80, --loudnorm (-16 LUFS / -1.5 dBTP), --strip-cover.
        let voice = catalog.resolve("voice").unwrap();
        let podcast = catalog.resolve("Podcast").unwrap();
        assert_eq!(voice, podcast);
        let voice_cfg =
            resolve_preset_job_config(Some(&voice.spec), &JobOverrides::default()).unwrap();
        assert_eq!(voice_cfg.format, TargetFormat::Opus);
        assert_eq!(voice_cfg.channels, ChannelMode::Mono);
        assert_eq!(voice_cfg.bitrate_kbps, Some(64));
        assert_eq!(voice_cfg.highpass_hz, Some(80.0));
        assert_eq!(voice_cfg.loudnorm, Some(LoudnormConfig::one_pass()));
        assert!(voice_cfg.strip_cover);

        let voice_plan = plan_conversion(&wav_probe, &voice_cfg, caps_default).unwrap();
        assert_eq!(voice_plan.plan.encoder, "libopus");
        assert_eq!(voice_plan.plan.sample_rate, 48_000);
        assert_eq!(voice_plan.plan.channels, 1);
        assert_eq!(voice_plan.plan.bitrate_bps, Some(64_000));
        assert!(
            voice_plan
                .plan
                .codec_args
                .windows(2)
                .any(|w| w == ["-vbr", "on"])
        );
        assert!(
            voice_plan
                .plan
                .codec_args
                .windows(2)
                .any(|w| w == ["-compression_level", "10"])
        );
        assert_eq!(
            voice_plan.plan.filter_chain,
            vec![
                "aformat=sample_fmts=dblp",
                "highpass=f=80:poles=2",
                "loudnorm=I=-16:TP=-1.5:LRA=11",
                "aresample=osr=48000:osf=flt:ochl=mono:resampler=soxr:precision=20",
            ]
        );

        // Non-Opus rate (44.1 kHz) auto-resamples to 48 kHz; Opus-native 16 kHz stays 16 kHz.
        let mut p44 = wav_probe.clone();
        p44.sample_rate = 44_100;
        let voice_44 = plan_conversion(&p44, &voice_cfg, caps_default).unwrap();
        assert_eq!(voice_44.plan.sample_rate, 48_000);
        let mut p16 = wav_probe.clone();
        p16.sample_rate = 16_000;
        let voice_16 = plan_conversion(&p16, &voice_cfg, caps_default).unwrap();
        assert_eq!(voice_16.plan.sample_rate, 16_000);

        // 3. `archive`: FLAC, keep, auto (16/24-bit, comp=8), unchanged rate, preserves cover,
        //    and keeps Stream Copy eligible for already-matching FLAC files.
        let archive = catalog.resolve("archive").unwrap();
        let archive_cfg =
            resolve_preset_job_config(Some(&archive.spec), &JobOverrides::default()).unwrap();
        let archive_plan = plan_conversion(&wav_probe, &archive_cfg, caps_default).unwrap();
        assert_eq!(archive_plan.plan.encoder, "flac");
        assert_eq!(archive_plan.plan.compression, Some(8));
        assert_eq!(archive_plan.plan.sample_format, Some(SampleFormat::Int(24)));
        assert_eq!(archive_plan.plan.channels, 2);
        assert!(!archive_plan.plan.strip_cover);
        assert_eq!(archive_plan.plan.copy_cover_stream_index, Some(1));

        let flac_probe = AudioProbe {
            codec: "flac".to_string(),
            container: "flac".to_string(),
            ..wav_probe.clone()
        };
        let flac_decision = plan_action(&flac_probe, &archive_cfg, caps_default).unwrap();
        assert_eq!(flac_decision.action, PlannedAction::StreamCopyFile);

        // 4. `portable`: m4a (aac), keep, libfdk_aac VBR 5 or native aac 256k CBR (+faststart),
        //    unchanged rate, preserves cover.
        let portable = catalog.resolve("portable").unwrap();
        let portable_cfg =
            resolve_preset_job_config(Some(&portable.spec), &JobOverrides::default()).unwrap();
        let portable_native = plan_conversion(&wav_probe, &portable_cfg, caps_default).unwrap();
        assert_eq!(portable_native.plan.encoder, "aac");
        assert_eq!(portable_native.plan.container, "m4a");
        assert_eq!(portable_native.plan.bitrate_bps, Some(256_000));
        assert!(
            portable_native
                .plan
                .codec_args
                .windows(2)
                .any(|w| w == ["-b:a", "256k"])
        );
        assert!(
            portable_native
                .plan
                .codec_args
                .windows(2)
                .any(|w| w == ["-movflags", "+faststart"])
        );
        assert!(!portable_native.plan.strip_cover);
        assert_eq!(portable_native.plan.copy_cover_stream_index, Some(1));

        let portable_fdk = plan_conversion(&wav_probe, &portable_cfg, caps_fdk).unwrap();
        assert_eq!(portable_fdk.plan.encoder, "libfdk_aac");
        assert_eq!(portable_fdk.plan.bitrate_bps, None);
        assert!(
            portable_fdk
                .plan
                .codec_args
                .windows(2)
                .any(|w| w == ["-vbr", "5"])
        );
        assert!(!portable_fdk.plan.codec_args.iter().any(|a| a == "-b:a"));
    }

    #[test]
    fn overrides_and_negative_flags_resolve_cleanly() {
        let catalog = PresetCatalog::built_in();
        let asr = &catalog.resolve("asr").unwrap().spec;
        let voice = &catalog.resolve("voice").unwrap().spec;
        let portable = &catalog.resolve("portable").unwrap().spec;

        // `ffbach -p asr -f wav`: silently drops preset `compression = 5`, preserves mono/16-bit/16kHz.
        let asr_wav = resolve_preset_job_config(
            Some(asr),
            &JobOverrides {
                format: Some(TargetFormat::Wav),
                ..JobOverrides::default()
            },
        )
        .unwrap();
        assert_eq!(asr_wav.format, TargetFormat::Wav);
        assert_eq!(asr_wav.compression, None);
        assert_eq!(asr_wav.bit_depth, BitDepthMode::Bits16);
        assert_eq!(asr_wav.sample_rate, Some(16_000));
        assert_eq!(asr_wav.channels, ChannelMode::Mono);
        assert!(asr_wav.strip_cover);

        // Explicit incompatible override still fails: `ffbach -p asr -f wav --compression 5`.
        let err = resolve_preset_job_config(
            Some(asr),
            &JobOverrides {
                format: Some(TargetFormat::Wav),
                compression: Some(5),
                ..JobOverrides::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err, PlanError::UnsupportedCombination { .. }));

        // `ffbach -p voice --no-loudnorm --keep-cover`: removes loudnorm, disables strip_cover, keeps highpass.
        let voice_neg = resolve_preset_job_config(
            Some(voice),
            &JobOverrides {
                no_loudnorm: true,
                keep_cover: true,
                ..JobOverrides::default()
            },
        )
        .unwrap();
        assert_eq!(voice_neg.loudnorm, None);
        assert_eq!(voice_neg.highpass_hz, Some(80.0));
        assert!(!voice_neg.strip_cover);

        // `ffbach -p voice --no-highpass --loudnorm-linear --lufs -14`: tunes preset loudnorm & disables highpass.
        let voice_linear = resolve_preset_job_config(
            Some(voice),
            &JobOverrides {
                no_highpass: true,
                loudnorm: Some(LoudnormMode::TwoPassLinear),
                lufs: Some(-14.0),
                ..JobOverrides::default()
            },
        )
        .unwrap();
        assert_eq!(voice_linear.highpass_hz, None);
        assert_eq!(
            voice_linear.loudnorm,
            Some(LoudnormConfig {
                mode: LoudnormMode::TwoPassLinear,
                target_lufs: -14.0,
                target_tp: -1.5,
                target_lra: 11.0,
            })
        );

        // `ffbach -p voice --lufs -14` (without re-specifying `--loudnorm`) tunes active preset loudnorm.
        let voice_lufs = resolve_preset_job_config(
            Some(voice),
            &JobOverrides {
                lufs: Some(-14.0),
                ..JobOverrides::default()
            },
        )
        .unwrap();
        assert_eq!(voice_lufs.loudnorm.unwrap().target_lufs, -14.0);

        // `ffbach -p asr --lufs -14` fails because `asr` does not enable loudnorm.
        let asr_lufs_err = resolve_preset_job_config(
            Some(asr),
            &JobOverrides {
                lufs: Some(-14.0),
                ..JobOverrides::default()
            },
        )
        .unwrap_err();
        assert!(matches!(
            asr_lufs_err,
            PlanError::InvalidConfiguration { .. }
        ));

        // `ffbach -p portable -f mp3` clears `aac_fallback_bitrate_kbps` so MP3 uses its own default 320k.
        let portable_mp3 = resolve_preset_job_config(
            Some(portable),
            &JobOverrides {
                format: Some(TargetFormat::Mp3),
                ..JobOverrides::default()
            },
        )
        .unwrap();
        assert_eq!(portable_mp3.aac_fallback_bitrate_kbps, None);
        assert_eq!(portable_mp3.bitrate_kbps, None);

        // `ffbach -p portable -b 192` overrides libfdk_aac VBR 5 and fallback 256k with 192k CBR.
        let portable_192 = resolve_preset_job_config(
            Some(portable),
            &JobOverrides {
                bitrate_kbps: Some(192),
                ..JobOverrides::default()
            },
        )
        .unwrap();
        assert_eq!(portable_192.bitrate_kbps, Some(192));
        assert_eq!(portable_192.aac_fallback_bitrate_kbps, None);

        // `--no-trim-silence` disables a custom preset's `trim_silence`.
        let trim_preset = PresetSpec {
            format: Some(TargetFormat::Wav),
            trim_silence: true,
            silence_threshold_db: Some(-42.0),
            silence_duration_secs: Some(0.8),
            ..PresetSpec::default()
        };
        let untrimmed = resolve_preset_job_config(
            Some(&trim_preset),
            &JobOverrides {
                no_trim_silence: true,
                ..JobOverrides::default()
            },
        )
        .unwrap();
        assert_eq!(untrimmed.trim_silence, None);

        // Tuning `--silence-threshold` against a preset with `trim_silence = true` succeeds.
        let tuned = resolve_preset_job_config(
            Some(&trim_preset),
            &JobOverrides {
                silence_threshold_db: Some(-35.0),
                ..JobOverrides::default()
            },
        )
        .unwrap();
        assert_eq!(
            tuned.trim_silence,
            Some(SilenceTrimConfig {
                threshold_db: -35.0,
                duration_secs: 0.8,
            })
        );
    }

    #[test]
    fn toml_roundtrip_validation_and_user_override() {
        let toml_src = r#"
[audiobook]
description = "Compact spoken word"
aliases = ["book"]
format = "opus"
channels = "mono"
bitrate = 48
highpass = true
trim_silence = true
silence_threshold = -45.0
silence_duration = 0.75
loudnorm = "linear"
lufs = -18.0
tp = -1.0
strip_cover = true

[studio16]
format = "wav"
bits = 16
sample_rate = 44100
channels = "left"

[voice]
description = "Custom podcast override"
format = "opus"
channels = "mono"
bitrate = 96
highpass = 100
loudnorm = true
lufs = -14.0
tp = -1.0
strip_cover = true
"#;

        let catalog = PresetCatalog::from_toml(toml_src).expect("valid presets.toml must parse");
        assert_eq!(
            catalog.user_preset_names(),
            vec!["voice", "audiobook", "studio16"]
        );

        let book = catalog.resolve("BOOK").expect("alias must resolve");
        assert_eq!(book.name, "audiobook");
        assert_eq!(book.source, PresetSource::User);
        assert_eq!(book.spec.highpass_hz, Some(80.0));
        assert_eq!(book.spec.loudnorm, Some(LoudnormMode::TwoPassLinear));

        let studio = catalog.resolve("studio16").unwrap();
        assert_eq!(studio.spec.bit_depth, Some(BitDepthMode::Bits16));
        assert_eq!(studio.spec.channels, Some(ChannelMode::Left));

        // Built-in `voice` was overridden and retains its `podcast` alias.
        let podcast = catalog.resolve("podcast").unwrap();
        assert_eq!(podcast.name, "voice");
        assert_eq!(podcast.source, PresetSource::User);
        assert_eq!(podcast.spec.bitrate_kbps, Some(96));
        assert_eq!(podcast.spec.lufs, Some(-14.0));

        // Unknown field is rejected (`deny_unknown_fields`).
        let bad_field = "[broken]\nformat = \"mp3\"\nbitrat = 192\n";
        assert!(matches!(
            PresetCatalog::from_toml(bad_field),
            Err(PresetError::Parse { .. })
        ));

        // Format incompatibility in preset itself is rejected.
        let bad_combo = "[bad_wav]\nformat = \"wav\"\nbitrate = 128\n";
        assert!(matches!(
            PresetCatalog::from_toml(bad_combo),
            Err(PresetError::InvalidPreset { .. })
        ));

        // Alias collision between user presets is rejected.
        let alias_collision = "[a]\nformat = \"wav\"\naliases = [\"dup\"]\n[b]\nformat = \"flac\"\naliases = [\"DUP\"]\n";
        assert!(matches!(
            PresetCatalog::from_toml(alias_collision),
            Err(PresetError::AliasConflict { .. })
        ));

        // Unknown preset error lists available presets.
        let unknown = catalog.resolve("nonexistent").unwrap_err();
        assert!(matches!(unknown, PresetError::UnknownPreset { .. }));
        assert!(unknown.to_string().contains("asr (whisper)"));
        assert!(unknown.to_string().contains("audiobook (book)"));
    }

    #[test]
    fn aac_fallback_bitrate_error_uses_cli_format_name() {
        let bad_fallback = "[bad]\nformat = \"opus\"\naac_fallback_bitrate = 192\n";
        let err = PresetCatalog::from_toml(bad_fallback)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("only valid with format 'm4a'/'aac', not 'opus'"),
            "unexpected error: {err}"
        );
        assert!(!err.contains("Opus"));
    }

    #[test]
    fn starter_presets_toml_parses_as_commented_and_uncommented() {
        // Default scaffold is comment-only valid TOML that adds zero unexpected presets.
        let empty = parse_presets_toml(STARTER_PRESETS_TOML)
            .expect("commented starter presets.toml must parse cleanly");
        assert!(empty.is_empty());

        // Uncommenting the example tables must produce valid presets accepted by PresetCatalog.
        let uncommented: String = STARTER_PRESETS_TOML
            .lines()
            .skip_while(|line| !line.starts_with("# ["))
            .filter_map(|line| {
                if line.trim().is_empty() {
                    Some("")
                } else {
                    line.strip_prefix("# ")
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        let catalog = PresetCatalog::from_toml(&uncommented)
            .expect("uncommented starter examples must validate cleanly");
        let book = catalog
            .resolve("book")
            .expect("audiobook alias 'book' should resolve");
        assert_eq!(book.name, "audiobook");
        assert_eq!(book.spec.format, Some(TargetFormat::Opus));
        assert_eq!(book.spec.loudnorm, Some(LoudnormMode::TwoPassLinear));

        let mobile = catalog
            .resolve("music_mobile")
            .expect("music_mobile preset should resolve");
        assert_eq!(mobile.spec.bitrate_kbps, Some(192));
    }
}
