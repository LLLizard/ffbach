//! Command-line argument parsing, subcommands, conflict rules, and mapping to `ffbach-core` contracts.

use std::num::NonZeroUsize;
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use ffbach_core::{
    BitDepthMode, ChannelMode, ConflictPolicy, JobConfig, JobOverrides, LoudnormMode, PlanError,
    PresetSpec, TargetFormat, resolve_preset_job_config,
};

/// Maximum accepted target sample rate in Hz (guards against overflows and nonsensical inputs).
const MAX_SAMPLE_RATE_HZ: f64 = 1_000_000.0;

const HEADING_FORMAT_QUALITY: &str = "Format & Quality";
const HEADING_DSP_COVER: &str = "DSP & Cover Art";
const HEADING_IO_SAFETY: &str = "Input, Output & Safety";
const HEADING_PERF_DIAG: &str = "Performance & Diagnostics";

const CLI_AFTER_HELP: &str = "\
Examples:
  ffbach *.wav -f flac -r 48                      Convert WAVs to 48 kHz FLAC in ./out
  ffbach -p asr ./lectures -R -o ./whisper_ready  Recursive ASR/Whisper preset
  ffbach ./podcasts --highpass=100 --loudnorm     Custom high-pass + 1-pass loudnorm
  ffbach ./tracks -f opus -b 128k -o ./opus       Encode Opus at 128 kbps
  ffbach info ./library -R --deep --out audit.md  Deep signal audit exported to Markdown";

/// Supported CLI target audio formats (`m4a` and `aac` both select AAC in `.m4a`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum FormatArg {
    Wav,
    Flac,
    Alac,
    M4a,
    Aac,
    Mp3,
    Opus,
}

impl From<FormatArg> for TargetFormat {
    fn from(value: FormatArg) -> Self {
        match value {
            FormatArg::Wav => Self::Wav,
            FormatArg::Flac => Self::Flac,
            FormatArg::Alac => Self::Alac,
            FormatArg::M4a | FormatArg::Aac => Self::Aac,
            FormatArg::Mp3 => Self::Mp3,
            FormatArg::Opus => Self::Opus,
        }
    }
}

/// Supported CLI target bit depths for lossless outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum BitDepthArg {
    #[value(name = "auto")]
    Auto,
    #[value(name = "16")]
    Bits16,
    #[value(name = "24")]
    Bits24,
    #[value(name = "32f")]
    Float32,
}

impl From<BitDepthArg> for BitDepthMode {
    fn from(value: BitDepthArg) -> Self {
        match value {
            BitDepthArg::Auto => Self::Auto,
            BitDepthArg::Bits16 => Self::Bits16,
            BitDepthArg::Bits24 => Self::Bits24,
            BitDepthArg::Float32 => Self::Float32,
        }
    }
}

/// Supported CLI conflict policies (`--on-conflict`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ConflictPolicyArg {
    Skip,
    Overwrite,
    Update,
}

/// Supported live machine-readable event stream formats (`--events`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EventsFormatArg {
    #[value(name = "jsonl")]
    Jsonl,
}

impl From<ConflictPolicyArg> for ConflictPolicy {
    fn from(value: ConflictPolicyArg) -> Self {
        match value {
            ConflictPolicyArg::Skip => Self::Skip,
            ConflictPolicyArg::Overwrite => Self::Overwrite,
            ConflictPolicyArg::Update => Self::Update,
        }
    }
}

/// Supported shells for `ffbach completions <SHELL>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ShellArg {
    Powershell,
    Bash,
    Zsh,
    Fish,
}

impl From<ShellArg> for clap_complete::Shell {
    fn from(value: ShellArg) -> Self {
        match value {
            ShellArg::Powershell => Self::PowerShell,
            ShellArg::Bash => Self::Bash,
            ShellArg::Zsh => Self::Zsh,
            ShellArg::Fish => Self::Fish,
        }
    }
}

/// High-performance audio batch processor powered by Rust and FFmpeg.
#[derive(Debug, Parser)]
#[command(
    name = "ffbach",
    version,
    about,
    long_about = None,
    after_help = CLI_AFTER_HELP,
    args_conflicts_with_subcommands = true
)]
pub struct Cli {
    /// Explicit subcommand (`convert` is implicit when files or conversion flags are provided).
    #[command(subcommand)]
    pub command: Option<Commands>,

    /// Implicit conversion arguments when invoked without an explicit subcommand.
    #[command(flatten)]
    pub convert: ConvertArgs,
}

/// Explicit CLI subcommands.
#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Convert audio files (implicit default when files or flags are provided).
    Convert(ConvertArgs),
    /// Inspect audio files and print technical metadata.
    Info(InfoArgs),
    /// List built-in and custom presets, or scaffold a starter `presets.toml`.
    Presets(PresetsArgs),
    /// Check local FFmpeg/ffprobe installation, encoders, and capability cache.
    Doctor,
    /// Generate shell completion scripts.
    Completions(CompletionsArgs),
}

/// Arguments accepted by both implicit top-level conversion and explicit `ffbach convert`.
#[derive(Debug, Clone, Args)]
pub struct ConvertArgs {
    /// Input audio files, directories, globs, or `-` for newline-separated stdin paths.
    #[arg(value_name = "INPUTS")]
    pub inputs: Vec<PathBuf>,

    /// Built-in (`asr`/`whisper`, `voice`/`podcast`, `archive`, `portable`) or custom `presets.toml` preset.
    #[arg(short = 'p', long = "preset", value_name = "NAME", help_heading = HEADING_FORMAT_QUALITY)]
    pub preset: Option<String>,

    /// Target format/codec [default: wav].
    #[arg(short = 'f', long = "format", value_enum, value_name = "FMT", help_heading = HEADING_FORMAT_QUALITY)]
    pub format: Option<FormatArg>,

    /// Target sample rate in kHz (e.g. 48, 44.1, 44,1, 16) or Hz (e.g. 44100).
    #[arg(
        short = 'r',
        long = "rate",
        value_parser = parse_sample_rate,
        value_name = "RATE",
        help_heading = HEADING_FORMAT_QUALITY
    )]
    pub rate: Option<u32>,

    /// Bit depth for lossless formats (32f WAV only) [default: auto].
    #[arg(long = "bits", value_enum, value_name = "DEPTH", help_heading = HEADING_FORMAT_QUALITY)]
    pub bits: Option<BitDepthArg>,

    /// Channel mode or single-channel extraction: keep, mono, stereo, left, right, `ch:<N>`.
    #[arg(
        short = 'c',
        long = "channels",
        value_parser = parse_channel_mode,
        value_name = "MODE",
        conflicts_with = "mono",
        help_heading = HEADING_FORMAT_QUALITY
    )]
    pub channels: Option<ChannelMode>,

    /// Downmix to mono (shortcut for `-c mono`).
    #[arg(short = 'm', long = "mono", conflicts_with = "channels", help_heading = HEADING_FORMAT_QUALITY)]
    pub mono: bool,

    /// Target bitrate in kbps (12..=512; e.g. 128, 128k, 128kbps) for lossy formats (`mp3`, `aac`/`m4a`, `opus`).
    #[arg(
        short = 'b',
        long = "bitrate",
        value_parser = parse_bitrate_kbps,
        value_name = "KBPS",
        help_heading = HEADING_FORMAT_QUALITY
    )]
    pub bitrate: Option<u32>,

    /// Lossless compression level (FLAC 0..=12, ALAC 0..=2).
    #[arg(long = "compression", value_name = "LVL", help_heading = HEADING_FORMAT_QUALITY)]
    pub compression: Option<u8>,

    /// Output directory [default: ./out].
    #[arg(
        short = 'o',
        long = "out-dir",
        value_name = "DIR",
        conflicts_with = "in_place",
        help_heading = HEADING_IO_SAFETY
    )]
    pub out_dir: Option<PathBuf>,

    /// Scan directories recursively, replicating the relative hierarchy inside `--out-dir`.
    #[arg(short = 'R', long = "recursive", help_heading = HEADING_IO_SAFETY)]
    pub recursive: bool,

    /// Include video containers (`.mp4`, `.mkv`, `.mov`, `.webm`) in directory scans for audio extraction.
    #[arg(long = "include-video", help_heading = HEADING_IO_SAFETY)]
    pub include_video: bool,

    /// Write outputs alongside source files instead of `--out-dir`.
    #[arg(long = "in-place", conflicts_with = "out_dir", help_heading = HEADING_IO_SAFETY)]
    pub in_place: bool,

    /// Delete source file after `--in-place` conversion when the extension changes.
    #[arg(long = "delete-source", requires = "in_place", help_heading = HEADING_IO_SAFETY)]
    pub delete_source: bool,

    /// Behavior when a destination output file already exists [default: skip].
    #[arg(
        long = "on-conflict",
        value_enum,
        value_name = "POLICY",
        conflicts_with_all = ["overwrite", "update"],
        help_heading = HEADING_IO_SAFETY
    )]
    pub on_conflict: Option<ConflictPolicyArg>,

    /// Overwrite existing output files instead of skipping them.
    #[arg(
        short = 'y',
        long = "overwrite",
        conflicts_with_all = ["update", "on_conflict"],
        help_heading = HEADING_IO_SAFETY
    )]
    pub overwrite: bool,

    /// Re-convert only when the source file is newer than the existing output.
    #[arg(
        short = 'u',
        long = "update",
        conflicts_with_all = ["overwrite", "on_conflict"],
        help_heading = HEADING_IO_SAFETY
    )]
    pub update: bool,

    /// Simulate batch and print planned actions without writing anything to disk.
    #[arg(short = 'n', long = "dry-run", help_heading = HEADING_IO_SAFETY)]
    pub dry_run: bool,

    /// Bypass the pre-flight destination disk-space safety check.
    #[arg(long = "ignore-disk-space", help_heading = HEADING_IO_SAFETY)]
    pub ignore_disk_space: bool,

    /// Apply a 2-pole Butterworth high-pass filter (default: 80 Hz; use `--highpass=<HZ>` for a custom cutoff).
    #[arg(
        long = "highpass",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "80",
        value_parser = parse_highpass_hz,
        value_name = "HZ",
        conflicts_with = "no_highpass",
        help_heading = HEADING_DSP_COVER
    )]
    pub highpass: Option<f64>,

    /// Disable high-pass filtering (overrides a preset's `--highpass`).
    #[arg(long = "no-highpass", conflicts_with = "highpass", help_heading = HEADING_DSP_COVER)]
    pub no_highpass: bool,

    /// Trim leading and trailing/internal silences via streaming `silenceremove`.
    #[arg(long = "trim-silence", conflicts_with = "no_trim_silence", help_heading = HEADING_DSP_COVER)]
    pub trim_silence: bool,

    /// Disable silence trimming (overrides a preset's `--trim-silence`).
    #[arg(
        long = "no-trim-silence",
        conflicts_with_all = ["trim_silence", "silence_threshold", "silence_duration"],
        help_heading = HEADING_DSP_COVER
    )]
    pub no_trim_silence: bool,

    /// Silence detection threshold in dB for `--trim-silence` [default: -50dB].
    #[arg(
        long = "silence-threshold",
        allow_hyphen_values = true,
        value_parser = parse_db_value,
        value_name = "DB",
        conflicts_with = "no_trim_silence",
        help_heading = HEADING_DSP_COVER
    )]
    pub silence_threshold: Option<f64>,

    /// Minimum silence duration for `--trim-silence` (e.g. 0.5, 0.5s, 500ms) [default: 0.5s].
    #[arg(
        long = "silence-duration",
        value_parser = parse_duration_secs,
        value_name = "SEC",
        conflicts_with = "no_trim_silence",
        help_heading = HEADING_DSP_COVER
    )]
    pub silence_duration: Option<f64>,

    /// Enable fast 1-pass EBU R128 loudness normalization.
    #[arg(
        long = "loudnorm",
        conflicts_with_all = ["loudnorm_linear", "no_loudnorm"],
        help_heading = HEADING_DSP_COVER
    )]
    pub loudnorm: bool,

    /// Enable transparent 2-pass linear EBU R128 loudness normalization.
    #[arg(
        long = "loudnorm-linear",
        conflicts_with_all = ["loudnorm", "no_loudnorm"],
        help_heading = HEADING_DSP_COVER
    )]
    pub loudnorm_linear: bool,

    /// Disable EBU R128 loudness normalization (overrides a preset's `--loudnorm`).
    #[arg(
        long = "no-loudnorm",
        conflicts_with_all = ["loudnorm", "loudnorm_linear", "lufs", "tp"],
        help_heading = HEADING_DSP_COVER
    )]
    pub no_loudnorm: bool,

    /// Target integrated loudness in LUFS for `--loudnorm`/`--loudnorm-linear` [default: -16].
    #[arg(
        long = "lufs",
        allow_hyphen_values = true,
        value_parser = parse_lufs_or_tp,
        value_name = "LUFS",
        conflicts_with = "no_loudnorm",
        help_heading = HEADING_DSP_COVER
    )]
    pub lufs: Option<f64>,

    /// Maximum true peak ceiling in dBTP for `--loudnorm`/`--loudnorm-linear` [default: -1.5].
    #[arg(
        long = "tp",
        allow_hyphen_values = true,
        value_parser = parse_lufs_or_tp,
        value_name = "DBTP",
        conflicts_with = "no_loudnorm",
        help_heading = HEADING_DSP_COVER
    )]
    pub tp: Option<f64>,

    /// Strip embedded cover art (`-vn`).
    #[arg(long = "strip-cover", conflicts_with = "keep_cover", help_heading = HEADING_DSP_COVER)]
    pub strip_cover: bool,

    /// Preserve embedded cover art where supported (overrides a preset's `--strip-cover`).
    #[arg(long = "keep-cover", conflicts_with = "strip_cover", help_heading = HEADING_DSP_COVER)]
    pub keep_cover: bool,

    /// Maximum concurrent workers and FFmpeg thread budget cap (defaults to automatic CPU/I/O sizing).
    #[arg(short = 'j', long = "jobs", value_name = "N", help_heading = HEADING_PERF_DIAG)]
    pub jobs: Option<NonZeroUsize>,

    /// Disable Stream Copy and force full re-encoding.
    #[arg(long = "force-reencode", help_heading = HEADING_PERF_DIAG)]
    pub force_reencode: bool,

    /// Print structured planner rationales for automatic decisions (Stream Copy, bit depth, resampling, dithering, cover art).
    #[arg(long = "explain", help_heading = HEADING_PERF_DIAG)]
    pub explain: bool,

    /// Stream live `BatchEvent` and `BatchSummary` records as NDJSON on stdout (auto-disables TUI bars).
    #[arg(
        long = "events",
        value_enum,
        value_name = "FORMAT",
        conflicts_with = "dry_run",
        help_heading = HEADING_PERF_DIAG
    )]
    pub events: Option<EventsFormatArg>,

    /// Print full FFmpeg commands and full stderr diagnostics.
    #[arg(long = "debug", help_heading = HEADING_PERF_DIAG)]
    pub debug: bool,

    /// Suppress progress bars, linear logs, warnings, and summary (errors only).
    #[arg(short = 'q', long = "quiet", help_heading = HEADING_PERF_DIAG)]
    pub quiet: bool,
}

/// Arguments for `ffbach info`.
#[derive(Debug, Clone, Args)]
pub struct InfoArgs {
    /// Input audio files, directories, globs, or `-` for stdin (defaults to `.`).
    #[arg(value_name = "INPUTS")]
    pub inputs: Vec<PathBuf>,

    /// Run single-pass FFmpeg deep signal analysis and advisory recommendations.
    #[arg(long = "deep")]
    pub deep: bool,

    /// Export report as JSON.
    #[arg(long = "json", conflicts_with_all = ["csv", "md"])]
    pub json: bool,

    /// Export report as CSV.
    #[arg(long = "csv", conflicts_with_all = ["json", "md"])]
    pub csv: bool,

    /// Export report as Markdown.
    #[arg(long = "md", conflicts_with_all = ["json", "csv"])]
    pub md: bool,

    /// Write exported report to a file instead of stdout (auto-infers format from `.json`, `.csv`, or `.md`/`.markdown` when no format flag is set).
    #[arg(long = "out", value_name = "FILE")]
    pub out: Option<PathBuf>,

    /// Show only anomalous files (modal-profile deviations, or signal alerts in `--deep`).
    #[arg(long = "anomalies-only", conflicts_with = "summary")]
    pub anomalies_only: bool,

    /// Show only the aggregate summary, modal profile, and Advisor output (omitting per-file rows).
    #[arg(long = "summary", conflicts_with = "anomalies_only")]
    pub summary: bool,

    /// Scan directories recursively.
    #[arg(short = 'R', long = "recursive")]
    pub recursive: bool,

    /// Include video containers (`.mp4`, `.mkv`, `.mov`, `.webm`) in directory scans.
    #[arg(long = "include-video")]
    pub include_video: bool,

    /// Maximum concurrent workers for inspection / `--deep` audit.
    #[arg(short = 'j', long = "jobs", value_name = "N")]
    pub jobs: Option<NonZeroUsize>,

    /// Print full FFmpeg commands (in `--deep`) and verbose stderr diagnostics.
    #[arg(long = "debug")]
    pub debug: bool,
}

/// Arguments for `ffbach presets`.
#[derive(Debug, Clone, Args)]
pub struct PresetsArgs {
    /// Create a commented starter `presets.toml` at the resolved config path (never overwrites an existing file).
    #[arg(long = "init")]
    pub init: bool,
}

/// Arguments for `ffbach completions`.
#[derive(Debug, Clone, Args)]
pub struct CompletionsArgs {
    /// Target shell for completion script generation.
    #[arg(value_enum, value_name = "SHELL")]
    pub shell: ShellArg,
}

impl Cli {
    /// Returns `true` when invoked with zero subcommand, zero positional inputs, and zero flags.
    pub fn is_empty_invocation(&self) -> bool {
        self.command.is_none() && self.convert.is_empty()
    }
}

impl ConvertArgs {
    /// Returns `true` when no inputs and no conversion flags were provided.
    pub fn is_empty(&self) -> bool {
        let Self {
            inputs,
            preset,
            format,
            rate,
            bits,
            channels,
            mono,
            bitrate,
            compression,
            out_dir,
            recursive,
            include_video,
            in_place,
            delete_source,
            on_conflict,
            overwrite,
            update,
            dry_run,
            ignore_disk_space,
            highpass,
            no_highpass,
            trim_silence,
            no_trim_silence,
            silence_threshold,
            silence_duration,
            loudnorm,
            loudnorm_linear,
            no_loudnorm,
            lufs,
            tp,
            strip_cover,
            keep_cover,
            jobs,
            force_reencode,
            explain,
            events,
            debug,
            quiet,
        } = self;

        inputs.is_empty()
            && preset.is_none()
            && format.is_none()
            && rate.is_none()
            && bits.is_none()
            && channels.is_none()
            && !*mono
            && bitrate.is_none()
            && compression.is_none()
            && out_dir.is_none()
            && !*recursive
            && !*include_video
            && !*in_place
            && !*delete_source
            && on_conflict.is_none()
            && !*overwrite
            && !*update
            && !*dry_run
            && !*ignore_disk_space
            && highpass.is_none()
            && !*no_highpass
            && !*trim_silence
            && !*no_trim_silence
            && silence_threshold.is_none()
            && silence_duration.is_none()
            && !*loudnorm
            && !*loudnorm_linear
            && !*no_loudnorm
            && lufs.is_none()
            && tp.is_none()
            && !*strip_cover
            && !*keep_cover
            && jobs.is_none()
            && !*force_reencode
            && !*explain
            && events.is_none()
            && !*debug
            && !*quiet
    }

    /// Returns the resolved output directory (`./out` by default).
    pub fn resolved_out_dir(&self) -> PathBuf {
        self.out_dir.clone().unwrap_or_else(|| PathBuf::from("out"))
    }

    /// Converts explicit CLI flags (including negative override flags) into pure
    /// `ffbach_core::JobOverrides` for preset merging and validation.
    pub fn to_job_overrides(&self) -> JobOverrides {
        JobOverrides {
            format: self.format.map(TargetFormat::from),
            sample_rate: self.rate,
            bit_depth: self.bits.map(BitDepthMode::from),
            channels: if self.mono {
                Some(ChannelMode::Mono)
            } else {
                self.channels
            },
            bitrate_kbps: self.bitrate,
            compression: self.compression,
            highpass_hz: self.highpass,
            no_highpass: self.no_highpass,
            trim_silence: self.trim_silence,
            no_trim_silence: self.no_trim_silence,
            silence_threshold_db: self.silence_threshold,
            silence_duration_secs: self.silence_duration,
            loudnorm: if self.loudnorm {
                Some(LoudnormMode::OnePass)
            } else if self.loudnorm_linear {
                Some(LoudnormMode::TwoPassLinear)
            } else {
                None
            },
            no_loudnorm: self.no_loudnorm,
            lufs: self.lufs,
            tp: self.tp,
            lra: None,
            strip_cover: self.strip_cover,
            keep_cover: self.keep_cover,
            force_reencode: self.force_reencode,
            in_place: self.in_place,
            delete_source: self.delete_source,
            conflict_policy: if let Some(policy) = self.on_conflict {
                policy.into()
            } else if self.overwrite {
                ConflictPolicy::Overwrite
            } else if self.update {
                ConflictPolicy::Update
            } else {
                ConflictPolicy::Skip
            },
            dry_run: self.dry_run,
        }
    }

    /// Resolves CLI flags merged on top of an optional [`PresetSpec`] into a validated
    /// [`JobConfig`] via `ffbach-core`.
    pub fn resolve_config(&self, preset: Option<&PresetSpec>) -> Result<JobConfig, PlanError> {
        resolve_preset_job_config(preset, &self.to_job_overrides())
    }
}

/// Parses a CLI `-c/--channels` value via `ffbach_core::ChannelMode::from_str`.
pub fn parse_channel_mode(raw: &str) -> Result<ChannelMode, String> {
    raw.parse()
}

/// Parses a CLI `-b/--bitrate` value in kbps (e.g. `128`, `128k`, `128kbps`).
pub fn parse_bitrate_kbps(raw: &str) -> Result<u32, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("bitrate cannot be empty".to_string());
    }
    let lower = trimmed.to_ascii_lowercase();
    let num_part = lower
        .strip_suffix("kbps")
        .or_else(|| lower.strip_suffix('k'))
        .unwrap_or(&lower)
        .trim();
    if num_part.is_empty() || !num_part.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "invalid bitrate '{raw}'; expected integer kbps such as 128, 128k, or 128kbps"
        ));
    }
    num_part
        .parse::<u32>()
        .map_err(|_| format!("bitrate out of valid range: '{raw}'"))
}

fn parse_normalized_f64(raw: &str, label: &str) -> Result<f64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{label} cannot be empty"));
    }
    let normalized = trimmed.replace(',', ".");
    let value: f64 = normalized
        .parse()
        .map_err(|_| format!("invalid {label} '{raw}'"))?;
    if !value.is_finite() {
        return Err(format!("{label} must be finite, got '{raw}'"));
    }
    Ok(value)
}

/// Parses `--highpass [<HZ>]` (e.g. `80`, `80Hz`, `120.5`, `120,5Hz`).
pub fn parse_highpass_hz(raw: &str) -> Result<f64, String> {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    let num_part = lower.strip_suffix("hz").unwrap_or(&lower).trim();
    parse_normalized_f64(num_part, "highpass frequency")
}

/// Parses `--silence-threshold <DB>` (e.g. `-50`, `-50dB`, `-45.5db`, `-45,5dB`).
pub fn parse_db_value(raw: &str) -> Result<f64, String> {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    let num_part = lower.strip_suffix("db").unwrap_or(&lower).trim();
    parse_normalized_f64(num_part, "silence threshold")
}

/// Parses `--silence-duration <SEC>` (e.g. `0.5`, `0.5s`, `0,5s`, `500ms`).
pub fn parse_duration_secs(raw: &str) -> Result<f64, String> {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    if let Some(ms_part) = lower.strip_suffix("ms") {
        let ms = parse_normalized_f64(ms_part.trim(), "silence duration")?;
        return Ok(ms / 1_000.0);
    }
    let sec_part = lower
        .strip_suffix("sec")
        .or_else(|| lower.strip_suffix('s'))
        .unwrap_or(&lower)
        .trim();
    parse_normalized_f64(sec_part, "silence duration")
}

/// Parses `--lufs <F>` or `--tp <F>` (accepts optional `lufs`/`dbtp`/`db` suffix and `,` decimal).
pub fn parse_lufs_or_tp(raw: &str) -> Result<f64, String> {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    let num_part = lower
        .strip_suffix("lufs")
        .or_else(|| lower.strip_suffix("dbtp"))
        .or_else(|| lower.strip_suffix("db"))
        .unwrap_or(&lower)
        .trim();
    parse_normalized_f64(num_part, "loudness target")
}

/// Parses a user-supplied sample rate string in kHz (`48`, `44.1`, `44,1`, `16`, `48k`, `48kHz`)
/// or Hz (`44100`, `48000`, `44100Hz`) into integer Hertz.
pub fn parse_sample_rate(raw: &str) -> Result<u32, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("sample rate cannot be empty".to_string());
    }

    let lower = trimmed.to_ascii_lowercase();
    let (num_part, forced_khz) = if let Some(stem) = lower.strip_suffix("khz") {
        (stem.trim(), Some(true))
    } else if let Some(stem) = lower.strip_suffix('k') {
        (stem.trim(), Some(true))
    } else if let Some(stem) = lower.strip_suffix("hz") {
        (stem.trim(), Some(false))
    } else {
        (lower.as_str(), None)
    };

    if num_part.is_empty() {
        return Err(format!("invalid sample rate '{raw}'"));
    }

    let mut normalized = String::with_capacity(num_part.len());
    let mut dot_count = 0usize;
    for ch in num_part.chars() {
        match ch {
            '0'..='9' => normalized.push(ch),
            '.' | ',' => {
                dot_count += 1;
                if dot_count > 1 {
                    return Err(format!("invalid sample rate '{raw}'"));
                }
                normalized.push('.');
            }
            _ => return Err(format!("invalid sample rate '{raw}'")),
        }
    }

    if normalized == "." {
        return Err(format!("invalid sample rate '{raw}'"));
    }

    let value: f64 = normalized
        .parse()
        .map_err(|_| format!("invalid sample rate '{raw}'"))?;
    if !value.is_finite() || value <= 0.0 {
        return Err(format!("sample rate must be greater than 0, got '{raw}'"));
    }

    let is_khz = forced_khz.unwrap_or(value < 1_000.0);
    let hz_float = if is_khz { value * 1_000.0 } else { value };
    let rounded = hz_float.round();

    if !hz_float.is_finite() || rounded < 1.0 || rounded > MAX_SAMPLE_RATE_HZ {
        return Err(format!("sample rate out of valid range: '{raw}'"));
    }

    if (hz_float - rounded).abs() > 1e-6 {
        return Err(format!(
            "sample rate '{raw}' does not resolve to an integer Hz value"
        ));
    }

    Ok(rounded as u32)
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;
    use ffbach_core::{LoudnormConfig, PresetCatalog, SilenceTrimConfig};

    use super::*;

    #[test]
    fn cli_debug_assert() {
        Cli::command().debug_assert();
    }

    #[test]
    fn parse_sample_rate_khz_hz_and_invalid() {
        assert_eq!(parse_sample_rate("48").unwrap(), 48_000);
        assert_eq!(parse_sample_rate("44.1").unwrap(), 44_100);
        assert_eq!(parse_sample_rate("44,1").unwrap(), 44_100);
        assert_eq!(parse_sample_rate("16").unwrap(), 16_000);
        assert_eq!(parse_sample_rate("11.025").unwrap(), 11_025);
        assert_eq!(parse_sample_rate("22,05").unwrap(), 22_050);
        assert_eq!(parse_sample_rate("96").unwrap(), 96_000);
        assert_eq!(parse_sample_rate("44100").unwrap(), 44_100);
        assert_eq!(parse_sample_rate("48000").unwrap(), 48_000);
        assert_eq!(parse_sample_rate("48k").unwrap(), 48_000);
        assert_eq!(parse_sample_rate("44,1kHz").unwrap(), 44_100);
        assert_eq!(parse_sample_rate("44100Hz").unwrap(), 44_100);

        for invalid in [
            "", "   ", "0", "-48", "abc", "44.1.2", "44,1.2", "44.1234", "44100.5", "2000000",
            "kHz",
        ] {
            assert!(
                parse_sample_rate(invalid).is_err(),
                "expected '{invalid}' to be rejected"
            );
        }
    }

    #[test]
    fn empty_invocation_and_flag_mapping() {
        let empty = Cli::try_parse_from(["ffbach"]).unwrap();
        assert!(empty.is_empty_invocation());
        assert_eq!(empty.convert.resolved_out_dir(), PathBuf::from("out"));

        let explicit_convert = Cli::try_parse_from(["ffbach", "convert"]).unwrap();
        assert!(!explicit_convert.is_empty_invocation());
        assert!(matches!(
            explicit_convert.command,
            Some(Commands::Convert(_))
        ));

        let flag_only = Cli::try_parse_from(["ffbach", "-f", "flac"]).unwrap();
        assert!(!flag_only.is_empty_invocation());
        assert!(flag_only.command.is_none());
        assert!(flag_only.convert.inputs.is_empty());
        assert_eq!(
            flag_only.convert.resolve_config(None).unwrap().format,
            TargetFormat::Flac
        );

        let full = Cli::try_parse_from([
            "ffbach",
            "a.wav",
            "dir",
            "-f",
            "m4a",
            "-r",
            "44,1",
            "-b",
            "192",
            "-c",
            "ch:1",
            "-R",
            "-o",
            "custom_out",
            "-j",
            "4",
            "--force-reencode",
            "--debug",
        ])
        .unwrap();
        assert!(!full.is_empty_invocation());
        assert_eq!(
            full.convert.inputs,
            vec![PathBuf::from("a.wav"), PathBuf::from("dir")]
        );
        assert_eq!(full.convert.resolved_out_dir(), PathBuf::from("custom_out"));
        assert!(full.convert.recursive);
        assert_eq!(full.convert.jobs.map(NonZeroUsize::get), Some(4));
        assert!(full.convert.debug);

        let cfg = full.convert.resolve_config(None).unwrap();
        assert_eq!(cfg.format, TargetFormat::Aac);
        assert_eq!(cfg.sample_rate, Some(44_100));
        assert_eq!(cfg.bitrate_kbps, Some(192));
        assert_eq!(cfg.channels, ChannelMode::SingleChannel(1));
        assert!(cfg.force_reencode);

        // Zero jobs must be rejected by clap (`NonZeroUsize`).
        assert!(Cli::try_parse_from(["ffbach", "a.wav", "-j", "0"]).is_err());
    }

    #[test]
    fn cli_subcommands_conflicts_with_and_requires_matrix() {
        // `args_conflicts_with_subcommands`:
        // 1) Mixing top-level conversion flags with subcommand-only flags or passing convert flags
        //    after a subcommand is rejected by clap.
        for bad in [
            vec!["ffbach", "-f", "flac", "info", "--json"],
            vec!["ffbach", "info", "-f", "flac"],
            vec!["ffbach", "doctor", "-R"],
            vec!["ffbach", "doctor", "-f", "flac"],
            vec!["ffbach", "completions", "bash", "--debug"],
        ] {
            assert!(
                Cli::try_parse_from(&bad).is_err(),
                "expected args_conflicts_with_subcommands error for {bad:?}"
            );
        }

        // 2) Because `args_conflicts_with_subcommands = true`, once a top-level conversion flag
        //    is present, a word matching a subcommand name (e.g. `info`, `doctor`, `convert`) is
        //    NEVER dispatched as a subcommand — it stays a literal positional path for `convert`.
        let literal_info_dir = Cli::try_parse_from(["ffbach", "-f", "flac", "info"]).unwrap();
        assert!(literal_info_dir.command.is_none());
        assert_eq!(literal_info_dir.convert.inputs, vec![PathBuf::from("info")]);
        assert_eq!(literal_info_dir.convert.format, Some(FormatArg::Flac));

        let literal_doctor_dir = Cli::try_parse_from(["ffbach", "-R", "doctor"]).unwrap();
        assert!(literal_doctor_dir.command.is_none());
        assert_eq!(
            literal_doctor_dir.convert.inputs,
            vec![PathBuf::from("doctor")]
        );
        assert!(literal_doctor_dir.convert.recursive);

        // All 6 mutually exclusive `conflicts_with` + `requires` rules.
        for bad in [
            // 1. `--in-place` <-> `-o/--out-dir`, and `--delete-source` requires `--in-place`.
            vec!["ffbach", "a.wav", "--in-place", "-o", "out"],
            vec!["ffbach", "a.wav", "--in-place", "--out-dir", "out"],
            vec!["ffbach", "a.wav", "--delete-source"],
            vec!["ffbach", "convert", "a.wav", "--delete-source"],
            // 2. `--loudnorm` <-> `--loudnorm-linear`
            vec!["ffbach", "a.wav", "--loudnorm", "--loudnorm-linear"],
            // 3. `-m/--mono` <-> `-c/--channels`
            vec!["ffbach", "a.wav", "-m", "-c", "stereo"],
            vec!["ffbach", "a.wav", "--mono", "--channels", "mono"],
            // 4. `-y/--overwrite` <-> `-u/--update` <-> `--on-conflict`
            vec!["ffbach", "a.wav", "-y", "-u"],
            vec!["ffbach", "a.wav", "--overwrite", "--update"],
            vec!["ffbach", "a.wav", "--on-conflict", "skip", "-y"],
            vec!["ffbach", "a.wav", "--on-conflict", "overwrite", "-u"],
            vec!["ffbach", "a.wav", "--on-conflict", "update", "--overwrite"],
            // 5. `--strip-cover` <-> `--keep-cover`
            vec!["ffbach", "a.wav", "--strip-cover", "--keep-cover"],
            // 6. `info`: `--json` <-> `--csv` <-> `--md`
            vec!["ffbach", "info", "--json", "--csv"],
            vec!["ffbach", "info", "--json", "--md"],
            vec!["ffbach", "info", "--csv", "--md"],
        ] {
            assert!(
                Cli::try_parse_from(&bad).is_err(),
                "expected clap conflict/requires error for {bad:?}"
            );
        }

        // Valid combinations must parse cleanly.
        let valid_in_place =
            Cli::try_parse_from(["ffbach", "a.wav", "--in-place", "--delete-source"]).unwrap();
        assert!(valid_in_place.convert.in_place && valid_in_place.convert.delete_source);
        assert!(valid_in_place.convert.resolve_config(None).is_ok());

        let valid_dry_run = Cli::try_parse_from(["ffbach", "-n"]).unwrap();
        assert!(!valid_dry_run.is_empty_invocation());
        assert!(valid_dry_run.convert.resolve_config(None).unwrap().dry_run);

        let valid_on_conflict_update =
            Cli::try_parse_from(["ffbach", "a.wav", "--on-conflict", "update"]).unwrap();
        assert_eq!(
            valid_on_conflict_update
                .convert
                .resolve_config(None)
                .unwrap()
                .conflict_policy,
            ConflictPolicy::Update
        );

        let valid_on_conflict_skip =
            Cli::try_parse_from(["ffbach", "--on-conflict", "skip"]).unwrap();
        assert!(!valid_on_conflict_skip.is_empty_invocation());
        assert_eq!(
            valid_on_conflict_skip
                .convert
                .resolve_config(None)
                .unwrap()
                .conflict_policy,
            ConflictPolicy::Skip
        );

        let valid_overwrite = Cli::try_parse_from(["ffbach", "a.wav", "-y"]).unwrap();
        assert_eq!(
            valid_overwrite
                .convert
                .resolve_config(None)
                .unwrap()
                .conflict_policy,
            ConflictPolicy::Overwrite
        );

        let valid_strip_cover = Cli::try_parse_from(["ffbach", "a.flac", "--strip-cover"]).unwrap();
        assert!(
            valid_strip_cover
                .convert
                .resolve_config(None)
                .unwrap()
                .strip_cover
        );

        let valid_keep_cover = Cli::try_parse_from(["ffbach", "a.flac", "--keep-cover"]).unwrap();
        assert!(
            !valid_keep_cover
                .convert
                .resolve_config(None)
                .unwrap()
                .strip_cover
        );

        let valid_stdin = Cli::try_parse_from(["ffbach", "-", "-f", "flac"]).unwrap();
        assert_eq!(valid_stdin.convert.inputs, vec![PathBuf::from("-")]);

        let valid_convert_stdin =
            Cli::try_parse_from(["ffbach", "convert", "-", "-f", "mp3", "-b", "192"]).unwrap();
        match valid_convert_stdin.command {
            Some(Commands::Convert(args)) => {
                assert_eq!(args.inputs, vec![PathBuf::from("-")]);
                assert_eq!(args.bitrate, Some(192));
            }
            other => panic!("expected Commands::Convert, got {other:?}"),
        }

        let valid_info = Cli::try_parse_from([
            "ffbach", "info", "./dir", "-R", "--deep", "--json", "--out", "r.json",
        ])
        .unwrap();
        assert!(matches!(
            valid_info.command,
            Some(Commands::Info(InfoArgs {
                deep: true,
                json: true,
                csv: false,
                md: false,
                recursive: true,
                ..
            }))
        ));

        let valid_doctor = Cli::try_parse_from(["ffbach", "doctor"]).unwrap();
        assert!(matches!(valid_doctor.command, Some(Commands::Doctor)));

        let valid_comp = Cli::try_parse_from(["ffbach", "completions", "powershell"]).unwrap();
        assert!(matches!(
            valid_comp.command,
            Some(Commands::Completions(CompletionsArgs {
                shell: ShellArg::Powershell
            }))
        ));
    }

    #[test]
    fn cli_dsp_flags_parsing_negative_values_and_validation() {
        // 1. --highpass without explicit value defaults to 80 Hz and counts as non-empty invocation.
        let hp_default = Cli::try_parse_from(["ffbach", "--highpass"]).unwrap();
        assert!(!hp_default.is_empty_invocation());
        assert_eq!(
            hp_default.convert.resolve_config(None).unwrap().highpass_hz,
            Some(80.0)
        );

        // 2. --highpass with explicit value (`--highpass=<HZ>`, Hz suffix and comma decimals).
        let hp_custom = Cli::try_parse_from(["ffbach", "a.wav", "--highpass=120,5Hz"]).unwrap();
        assert_eq!(
            hp_custom.convert.resolve_config(None).unwrap().highpass_hz,
            Some(120.5)
        );

        // 3. --trim-silence with negative dB threshold and ms duration.
        let trim = Cli::try_parse_from([
            "ffbach",
            "a.wav",
            "--trim-silence",
            "--silence-threshold",
            "-42.5dB",
            "--silence-duration",
            "750ms",
        ])
        .unwrap();
        assert_eq!(
            trim.convert.resolve_config(None).unwrap().trim_silence,
            Some(SilenceTrimConfig {
                threshold_db: -42.5,
                duration_secs: 0.75,
            })
        );

        // 4. --loudnorm & --loudnorm-linear with negative --lufs and --tp values.
        let ln1 = Cli::try_parse_from([
            "ffbach",
            "a.wav",
            "--loudnorm",
            "--lufs",
            "-14",
            "--tp",
            "-1.0",
        ])
        .unwrap();
        assert_eq!(
            ln1.convert.resolve_config(None).unwrap().loudnorm,
            Some(LoudnormConfig {
                mode: LoudnormMode::OnePass,
                target_lufs: -14.0,
                target_tp: -1.0,
                target_lra: 11.0,
            })
        );

        let ln2 = Cli::try_parse_from([
            "ffbach",
            "a.wav",
            "--loudnorm-linear",
            "--lufs",
            "-18,5LUFS",
            "--tp",
            "-2dBTP",
        ])
        .unwrap();
        assert_eq!(
            ln2.convert.resolve_config(None).unwrap().loudnorm,
            Some(LoudnormConfig {
                mode: LoudnormMode::TwoPassLinear,
                target_lufs: -18.5,
                target_tp: -2.0,
                target_lra: 11.0,
            })
        );

        // 5. Sub-flags without parent DSP stage must fail explicit validation.
        let orphan_lufs = Cli::try_parse_from(["ffbach", "a.wav", "--lufs", "-14"]).unwrap();
        assert!(orphan_lufs.convert.resolve_config(None).is_err());

        let orphan_tp = Cli::try_parse_from(["ffbach", "a.wav", "--tp", "-1.5"]).unwrap();
        assert!(orphan_tp.convert.resolve_config(None).is_err());

        let orphan_thresh =
            Cli::try_parse_from(["ffbach", "a.wav", "--silence-threshold", "-40dB"]).unwrap();
        assert!(orphan_thresh.convert.resolve_config(None).is_err());

        let orphan_dur =
            Cli::try_parse_from(["ffbach", "a.wav", "--silence-duration", "0.5s"]).unwrap();
        assert!(orphan_dur.convert.resolve_config(None).is_err());

        // 6. Malformed negative/flag-like values are rejected by parsers.
        assert!(Cli::try_parse_from(["ffbach", "a.wav", "--loudnorm", "--lufs", "--tp"]).is_err());
        assert!(
            Cli::try_parse_from([
                "ffbach",
                "a.wav",
                "--trim-silence",
                "--silence-duration",
                "abc"
            ])
            .is_err()
        );
    }

    #[test]
    fn preset_and_negative_flag_conflicts() {
        // `-p/--preset` alone counts as non-empty invocation.
        let preset_only = Cli::try_parse_from(["ffbach", "-p", "asr"]).unwrap();
        assert!(!preset_only.is_empty_invocation());
        assert_eq!(preset_only.convert.preset.as_deref(), Some("asr"));

        // Negative override flags alone count as non-empty and conflict with their positive counterparts.
        for bad in [
            vec!["ffbach", "a.wav", "--highpass", "--no-highpass"],
            vec!["ffbach", "a.wav", "--highpass=100", "--no-highpass"],
            vec!["ffbach", "a.wav", "--loudnorm", "--no-loudnorm"],
            vec!["ffbach", "a.wav", "--loudnorm-linear", "--no-loudnorm"],
            vec!["ffbach", "a.wav", "--no-loudnorm", "--lufs", "-14"],
            vec!["ffbach", "a.wav", "--no-loudnorm", "--tp", "-1"],
            vec!["ffbach", "a.wav", "--trim-silence", "--no-trim-silence"],
            vec![
                "ffbach",
                "a.wav",
                "--no-trim-silence",
                "--silence-threshold",
                "-45",
            ],
            vec![
                "ffbach",
                "a.wav",
                "--no-trim-silence",
                "--silence-duration",
                "0.5",
            ],
            vec!["ffbach", "a.wav", "--strip-cover", "--keep-cover"],
        ] {
            assert!(
                Cli::try_parse_from(&bad).is_err(),
                "expected clap conflict error for {bad:?}"
            );
        }

        // Example preset overrides: `ffbach -p voice --no-loudnorm --keep-cover` and `ffbach -p asr -f wav`.
        let catalog = PresetCatalog::built_in();
        let voice_cli =
            Cli::try_parse_from(["ffbach", "-p", "voice", "--no-loudnorm", "--keep-cover"])
                .unwrap();
        let voice_spec = &catalog.resolve("voice").unwrap().spec;
        let voice_cfg = voice_cli.convert.resolve_config(Some(voice_spec)).unwrap();
        assert_eq!(voice_cfg.format, TargetFormat::Opus);
        assert_eq!(voice_cfg.highpass_hz, Some(80.0));
        assert_eq!(voice_cfg.loudnorm, None);
        assert!(!voice_cfg.strip_cover);

        let asr_wav_cli = Cli::try_parse_from(["ffbach", "-p", "asr", "-f", "wav"]).unwrap();
        let asr_spec = &catalog.resolve("asr").unwrap().spec;
        let asr_wav_cfg = asr_wav_cli.convert.resolve_config(Some(asr_spec)).unwrap();
        assert_eq!(asr_wav_cfg.format, TargetFormat::Wav);
        assert_eq!(asr_wav_cfg.compression, None);
        assert_eq!(asr_wav_cfg.sample_rate, Some(16_000));
        assert_eq!(asr_wav_cfg.bit_depth, BitDepthMode::Bits16);
    }

    #[test]
    fn args_quiet_flag_parses_and_updates_is_empty() {
        let short_cli = Cli::try_parse_from(["ffbach", "-q"]).unwrap();
        assert!(!short_cli.is_empty_invocation());
        assert!(short_cli.convert.quiet);

        let long_cli = Cli::try_parse_from(["ffbach", "convert", "a.wav", "--quiet"]).unwrap();
        match long_cli.command {
            Some(Commands::Convert(args)) => {
                assert!(args.quiet);
                assert_eq!(args.inputs, vec![PathBuf::from("a.wav")]);
            }
            other => panic!("expected explicit convert subcommand, got {other:?}"),
        }
    }

    #[test]
    fn completions_subcommand_maps_all_supported_shells() {
        let cases = [
            (
                "powershell",
                ShellArg::Powershell,
                clap_complete::Shell::PowerShell,
            ),
            ("bash", ShellArg::Bash, clap_complete::Shell::Bash),
            ("zsh", ShellArg::Zsh, clap_complete::Shell::Zsh),
            ("fish", ShellArg::Fish, clap_complete::Shell::Fish),
        ];

        for (raw, expected_arg, expected_shell) in cases {
            let cli = Cli::try_parse_from(["ffbach", "completions", raw])
                .unwrap_or_else(|e| panic!("failed to parse completions {raw}: {e}"));
            assert!(!cli.is_empty_invocation());
            match cli.command {
                Some(Commands::Completions(args)) => {
                    assert_eq!(args.shell, expected_arg);
                    assert_eq!(clap_complete::Shell::from(args.shell), expected_shell);
                }
                other => panic!("expected completions subcommand for {raw}, got {other:?}"),
            }
        }

        assert!(Cli::try_parse_from(["ffbach", "completions"]).is_err());
        assert!(Cli::try_parse_from(["ffbach", "completions", "elvish"]).is_err());
    }

    #[test]
    fn parse_bitrate_kbps_accepts_suffixes_and_rejects_invalid() {
        assert_eq!(parse_bitrate_kbps("128").unwrap(), 128);
        assert_eq!(parse_bitrate_kbps("128k").unwrap(), 128);
        assert_eq!(parse_bitrate_kbps("128K").unwrap(), 128);
        assert_eq!(parse_bitrate_kbps("128kbps").unwrap(), 128);
        assert_eq!(parse_bitrate_kbps(" 192 KBPS ").unwrap(), 192);
        assert_eq!(parse_bitrate_kbps("64 k").unwrap(), 64);

        for invalid in [
            "",
            "   ",
            "k",
            "kbps",
            "-128",
            "+128",
            "128.5",
            "128,5k",
            "128mbps",
            "abc",
            "999999999999",
        ] {
            assert!(
                parse_bitrate_kbps(invalid).is_err(),
                "expected '{invalid}' to be rejected"
            );
        }

        let cli = Cli::try_parse_from(["ffbach", "a.wav", "-f", "opus", "-b", "128k"]).unwrap();
        assert_eq!(cli.convert.bitrate, Some(128));
        assert_eq!(
            cli.convert.resolve_config(None).unwrap().bitrate_kbps,
            Some(128)
        );

        let cli_kbps =
            Cli::try_parse_from(["ffbach", "a.wav", "-f", "mp3", "--bitrate", "192kbps"]).unwrap();
        assert_eq!(cli_kbps.convert.bitrate, Some(192));
    }

    #[test]
    fn highpass_require_equals_preserves_positional_inputs() {
        // `--highpass ./dir` must apply default 80 Hz and keep `./dir` as positional input.
        let with_dir = Cli::try_parse_from(["ffbach", "--highpass", "./dir"]).unwrap();
        assert_eq!(with_dir.convert.highpass, Some(80.0));
        assert_eq!(with_dir.convert.inputs, vec![PathBuf::from("./dir")]);

        // `--highpass=120 ./dir` sets custom cutoff and preserves `./dir`.
        let with_eq = Cli::try_parse_from(["ffbach", "--highpass=120", "./dir"]).unwrap();
        assert_eq!(with_eq.convert.highpass, Some(120.0));
        assert_eq!(with_eq.convert.inputs, vec![PathBuf::from("./dir")]);

        // `--highpass=120,5Hz` works with Hz suffix and comma decimal.
        let with_hz = Cli::try_parse_from(["ffbach", "--highpass=120,5Hz", "a.wav"]).unwrap();
        assert_eq!(with_hz.convert.highpass, Some(120.5));
        assert_eq!(with_hz.convert.inputs, vec![PathBuf::from("a.wav")]);

        // Bare `--highpass` still defaults to 80 Hz with empty inputs.
        let bare = Cli::try_parse_from(["ffbach", "--highpass"]).unwrap();
        assert_eq!(bare.convert.highpass, Some(80.0));
        assert!(bare.convert.inputs.is_empty());
    }

    #[test]
    fn help_output_contains_headings_examples_and_info_out_hint() {
        let mut cmd = Cli::command();
        let help = cmd.render_long_help().to_string();
        for expected in [
            "Format & Quality:",
            "DSP & Cover Art:",
            "Input, Output & Safety:",
            "Performance & Diagnostics:",
            "Examples:",
            "--highpass=100",
            "-b 128k",
        ] {
            assert!(
                help.contains(expected),
                "expected '{expected}' in main --help output:\n{help}"
            );
        }

        let info_cmd = cmd
            .find_subcommand_mut("info")
            .expect("info subcommand must exist");
        let info_help = info_cmd.render_long_help().to_string();
        for expected in [".json", ".csv", ".md", "--include-video"] {
            assert!(
                info_help.contains(expected),
                "expected '{expected}' in `info --help` output:\n{info_help}"
            );
        }
    }

    #[test]
    fn include_video_flag_parses_for_convert_and_info_and_updates_is_empty() {
        let top = Cli::try_parse_from(["ffbach", "--include-video"]).unwrap();
        assert!(!top.is_empty_invocation());
        assert!(top.convert.include_video);

        let convert_cmd = Cli::try_parse_from([
            "ffbach",
            "convert",
            "./lectures",
            "--include-video",
            "-R",
            "-f",
            "flac",
        ])
        .unwrap();
        match convert_cmd.command {
            Some(Commands::Convert(args)) => {
                assert!(args.include_video);
                assert!(args.recursive);
                assert_eq!(args.inputs, vec![PathBuf::from("./lectures")]);
            }
            other => panic!("expected convert subcommand, got {other:?}"),
        }

        let info_cmd =
            Cli::try_parse_from(["ffbach", "info", "./lectures", "--include-video"]).unwrap();
        match info_cmd.command {
            Some(Commands::Info(args)) => {
                assert!(args.include_video);
                assert_eq!(args.inputs, vec![PathBuf::from("./lectures")]);
            }
            other => panic!("expected info subcommand, got {other:?}"),
        }
    }

    #[test]
    fn args_presets_and_info_filter_conflicts() {
        let presets_list = Cli::try_parse_from(["ffbach", "presets"]).unwrap();
        assert!(matches!(
            presets_list.command,
            Some(Commands::Presets(PresetsArgs { init: false }))
        ));

        let presets_init = Cli::try_parse_from(["ffbach", "presets", "--init"]).unwrap();
        assert!(matches!(
            presets_init.command,
            Some(Commands::Presets(PresetsArgs { init: true }))
        ));

        let anom = Cli::try_parse_from(["ffbach", "info", "--anomalies-only"]).unwrap();
        assert!(matches!(
            anom.command,
            Some(Commands::Info(InfoArgs {
                anomalies_only: true,
                summary: false,
                ..
            }))
        ));

        let summary = Cli::try_parse_from(["ffbach", "info", "--deep", "--summary"]).unwrap();
        assert!(matches!(
            summary.command,
            Some(Commands::Info(InfoArgs {
                deep: true,
                anomalies_only: false,
                summary: true,
                ..
            }))
        ));

        assert!(
            Cli::try_parse_from(["ffbach", "info", "--anomalies-only", "--summary"]).is_err(),
            "--anomalies-only and --summary must conflict"
        );
    }

    #[test]
    fn explain_flag_parsing_and_empty_invocation() {
        let bare = Cli::try_parse_from(["ffbach", "--explain"]).unwrap();
        assert!(!bare.is_empty_invocation());
        assert!(bare.convert.explain);

        let implicit = Cli::try_parse_from([
            "ffbach",
            "track.wav",
            "-f",
            "flac",
            "--dry-run",
            "--explain",
        ])
        .unwrap();
        assert!(implicit.command.is_none());
        assert!(implicit.convert.dry_run);
        assert!(implicit.convert.explain);

        let explicit =
            Cli::try_parse_from(["ffbach", "convert", "-p", "asr", "--explain", "-q"]).unwrap();
        match explicit.command {
            Some(Commands::Convert(args)) => {
                assert_eq!(args.preset.as_deref(), Some("asr"));
                assert!(args.explain);
                assert!(args.quiet);
            }
            other => panic!("expected convert subcommand, got {other:?}"),
        }
    }

    #[test]
    fn args_ignore_disk_space_parsing_and_is_empty() {
        let bare = Cli::try_parse_from(["ffbach", "--ignore-disk-space"]).unwrap();
        assert!(!bare.is_empty_invocation());
        assert!(bare.convert.ignore_disk_space);

        let implicit =
            Cli::try_parse_from(["ffbach", "track.wav", "-f", "flac", "--ignore-disk-space"])
                .unwrap();
        assert!(implicit.command.is_none());
        assert!(implicit.convert.ignore_disk_space);

        let explicit = Cli::try_parse_from([
            "ffbach",
            "convert",
            "track.wav",
            "--ignore-disk-space",
            "-n",
        ])
        .unwrap();
        match explicit.command {
            Some(Commands::Convert(args)) => {
                assert!(args.ignore_disk_space);
                assert!(args.dry_run);
            }
            other => panic!("expected convert subcommand, got {other:?}"),
        }
    }

    #[test]
    fn parse_events_jsonl_and_dry_run_conflict() {
        let bare = Cli::try_parse_from(["ffbach", "--events", "jsonl"]).unwrap();
        assert!(!bare.is_empty_invocation());
        assert_eq!(bare.convert.events, Some(EventsFormatArg::Jsonl));

        let implicit = Cli::try_parse_from([
            "ffbach",
            "track.wav",
            "-f",
            "flac",
            "--events=jsonl",
            "--quiet",
        ])
        .unwrap();
        assert!(implicit.command.is_none());
        assert_eq!(implicit.convert.events, Some(EventsFormatArg::Jsonl));
        assert!(implicit.convert.quiet);

        let explicit =
            Cli::try_parse_from(["ffbach", "convert", "track.wav", "--events", "jsonl"]).unwrap();
        match explicit.command {
            Some(Commands::Convert(args)) => {
                assert_eq!(args.events, Some(EventsFormatArg::Jsonl));
            }
            other => panic!("expected convert subcommand, got {other:?}"),
        }

        assert!(
            Cli::try_parse_from(["ffbach", "track.wav", "--events", "yaml"]).is_err(),
            "unsupported --events format must be rejected"
        );
        assert!(
            Cli::try_parse_from(["ffbach", "track.wav", "--events", "jsonl", "--dry-run"]).is_err(),
            "--events jsonl must conflict with --dry-run"
        );
    }

    #[test]
    fn package_metadata_and_bin_name_are_canonical() {
        use clap::CommandFactory;

        assert_eq!(env!("CARGO_PKG_NAME"), "ffbach");
        assert_eq!(Cli::command().get_name(), "ffbach");
    }
}
