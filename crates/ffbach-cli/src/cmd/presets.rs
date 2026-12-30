use std::io::IsTerminal;
use std::process::ExitCode;

use ffbach_core::{
    BitDepthMode, ChannelMode, LoudnormMode, PresetEntry, PresetSource, TargetFormat,
    builtin_presets,
};
use ffbach_engine::{
    LoadedPresetCatalog, PresetInitError, PresetLoadError, ShutdownController, init_presets_file,
    load_preset_catalog,
};
use owo_colors::OwoColorize;

use crate::args::PresetsArgs;
use crate::cmd::INTERRUPTED_EXIT_CODE;
use crate::cmd::doctor::display_doctor_path;
use crate::ui::should_use_color;
pub(crate) async fn run_presets(args: PresetsArgs) -> ExitCode {
    let shutdown = ShutdownController::new();
    let _signal_guard = shutdown.spawn_signal_listener();

    if args.init {
        return match init_presets_file(shutdown.token()).await {
            Ok(path) => {
                println!(
                    "Created starter presets.toml at {}",
                    display_doctor_path(&path)
                );
                println!(
                    "Edit it to add custom presets, then run `ffbach presets` or `ffbach doctor` to verify."
                );
                ExitCode::SUCCESS
            }
            Err(PresetInitError::AlreadyExists { path }) => {
                eprintln!(
                    "error: presets.toml already exists at {} (not overwritten)",
                    display_doctor_path(&path)
                );
                ExitCode::FAILURE
            }
            Err(PresetInitError::Cancelled) => {
                eprintln!("Interrupted: presets initialization cancelled.");
                ExitCode::from(INTERRUPTED_EXIT_CODE)
            }
            Err(PresetInitError::Io { path, message }) => {
                eprintln!(
                    "error: failed to create {}: {message}",
                    display_doctor_path(&path)
                );
                ExitCode::FAILURE
            }
        };
    }

    let loaded = match load_preset_catalog(shutdown.token()).await {
        Ok(loaded) => loaded,
        Err(PresetLoadError::Cancelled) => {
            eprintln!("Interrupted: cancelled while loading presets.");
            return ExitCode::from(INTERRUPTED_EXIT_CODE);
        }
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let use_color = should_use_color(std::io::stdout().is_terminal());
    print!("{}", format_presets_table(&loaded, use_color));
    ExitCode::SUCCESS
}

fn format_preset_rate(hz: u32) -> String {
    if hz.is_multiple_of(1_000) {
        format!("{}kHz", hz / 1_000)
    } else if hz.is_multiple_of(100) {
        format!("{}.{}kHz", hz / 1_000, (hz % 1_000) / 100)
    } else {
        let khz = f64::from(hz) / 1_000.0;
        let rendered = format!("{khz:.3}");
        let trimmed = rendered.trim_end_matches('0').trim_end_matches('.');
        format!("{trimmed}kHz")
    }
}

fn format_preset_number(val: f64) -> String {
    let rendered = format!("{val:.2}");
    let trimmed = rendered.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

fn format_preset_format_col(entry: &PresetEntry) -> String {
    let spec = &entry.spec;
    let base = match spec.format {
        Some(TargetFormat::Wav) => "wav",
        Some(TargetFormat::Flac) => "flac",
        Some(TargetFormat::Alac) => "alac",
        Some(TargetFormat::Aac) => "m4a",
        Some(TargetFormat::Mp3) => "mp3",
        Some(TargetFormat::Opus) => "opus",
        None => "default",
        _ => "other",
    };

    let mut details = Vec::new();
    if let Some(bits) = spec.bit_depth {
        let bits_label = match bits {
            BitDepthMode::Auto => "auto",
            BitDepthMode::Bits16 => "16b",
            BitDepthMode::Bits24 => "24b",
            BitDepthMode::Float32 => "32f",
        };
        details.push(bits_label.to_string());
    }
    if let Some(kbps) = spec.bitrate_kbps {
        details.push(format!("{kbps}k"));
    } else if let Some(fallback_kbps) = spec.aac_fallback_bitrate_kbps {
        details.push(format!("fdk VBR5/{fallback_kbps}k"));
    }
    if let Some(comp) = spec.compression {
        details.push(format!("comp={comp}"));
    } else if spec.format == Some(TargetFormat::Flac) && entry.name.eq_ignore_ascii_case("archive")
    {
        details.push("comp=8".to_string());
    }

    if details.is_empty() {
        base.to_string()
    } else {
        format!("{base} ({})", details.join(", "))
    }
}

fn format_preset_dsp_col(entry: &PresetEntry) -> String {
    let spec = &entry.spec;
    let mut parts = Vec::new();

    if let Some(hz) = spec.highpass_hz {
        parts.push(format!("highpass={}Hz", format_preset_number(hz)));
    }
    if spec.trim_silence {
        match (spec.silence_threshold_db, spec.silence_duration_secs) {
            (Some(db), Some(dur)) => parts.push(format!(
                "trim-silence({}dB, {}s)",
                format_preset_number(db),
                format_preset_number(dur)
            )),
            (Some(db), None) => parts.push(format!("trim-silence({}dB)", format_preset_number(db))),
            (None, Some(dur)) => {
                parts.push(format!("trim-silence({}s)", format_preset_number(dur)))
            }
            (None, None) => parts.push("trim-silence".to_string()),
        }
    }
    if let Some(mode) = spec.loudnorm {
        let mode_label = match mode {
            LoudnormMode::OnePass => "loudnorm",
            LoudnormMode::TwoPassLinear => "loudnorm-linear",
            _ => "loudnorm",
        };
        match (spec.lufs, spec.tp) {
            (Some(lufs), Some(tp)) => parts.push(format!(
                "{mode_label}({} LUFS/{} dBTP)",
                format_preset_number(lufs),
                format_preset_number(tp)
            )),
            (Some(lufs), None) => {
                parts.push(format!("{mode_label}({} LUFS)", format_preset_number(lufs)))
            }
            (None, Some(tp)) => {
                parts.push(format!("{mode_label}({} dBTP)", format_preset_number(tp)))
            }
            (None, None) => parts.push(mode_label.to_string()),
        }
    }
    match spec.strip_cover {
        Some(true) => parts.push("strip-cover".to_string()),
        Some(false) => parts.push("keep-cover".to_string()),
        None => {}
    }

    if parts.is_empty() {
        "-".to_string()
    } else {
        parts.join(", ")
    }
}

fn format_preset_channels(mode: ChannelMode) -> String {
    match mode {
        ChannelMode::Keep => "keep".to_string(),
        ChannelMode::Mono => "mono".to_string(),
        ChannelMode::Stereo => "stereo".to_string(),
        ChannelMode::Left => "left".to_string(),
        ChannelMode::Right => "right".to_string(),
        ChannelMode::SingleChannel(idx) => format!("ch:{idx}"),
        _ => "keep".to_string(),
    }
}

fn pad_right_col(text: &str, width: usize) -> String {
    let len = text.chars().count();
    if len >= width {
        text.to_string()
    } else {
        format!("{text}{}", " ".repeat(width - len))
    }
}

pub(super) fn format_presets_table(loaded: &LoadedPresetCatalog, use_color: bool) -> String {
    use std::fmt::Write;

    const HEADERS: [&str; 7] = [
        "Name",
        "Source",
        "Aliases",
        "Format",
        "Rate",
        "Channels",
        "DSP & Cover",
    ];

    let builtin_names: Vec<String> = builtin_presets()
        .into_iter()
        .map(|entry| entry.name.to_ascii_lowercase())
        .collect();

    let rows: Vec<[String; 7]> = loaded
        .catalog
        .entries()
        .iter()
        .map(|entry| {
            let source = match entry.source {
                PresetSource::BuiltIn => "built-in".to_string(),
                PresetSource::User => {
                    if builtin_names
                        .iter()
                        .any(|b| b.eq_ignore_ascii_case(&entry.name))
                    {
                        "user (override)".to_string()
                    } else {
                        "user".to_string()
                    }
                }
            };
            let aliases = if entry.spec.aliases.is_empty() {
                "-".to_string()
            } else {
                entry.spec.aliases.join(", ")
            };
            let format = format_preset_format_col(entry);
            let rate = match entry.spec.sample_rate {
                Some(hz) => format_preset_rate(hz),
                None if entry.spec.format == Some(TargetFormat::Opus) => "48kHz (opus)".to_string(),
                None => "keep".to_string(),
            };
            let channels = entry
                .spec
                .channels
                .map_or_else(|| "keep".to_string(), format_preset_channels);
            let dsp = format_preset_dsp_col(entry);
            [
                entry.name.clone(),
                source,
                aliases,
                format,
                rate,
                channels,
                dsp,
            ]
        })
        .collect();

    let mut widths: [usize; 7] = HEADERS.map(|h| h.chars().count());
    for row in &rows {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }

    let mut out = String::new();
    let header_line: Vec<String> = HEADERS
        .iter()
        .enumerate()
        .map(|(i, h)| {
            let padded = pad_right_col(h, widths[i]);
            if use_color {
                padded.bold().to_string()
            } else {
                padded
            }
        })
        .collect();
    let _ = writeln!(out, "{}", header_line.join("  "));

    let sep: String = widths
        .iter()
        .map(|&w| "-".repeat(w))
        .collect::<Vec<_>>()
        .join("  ");
    if use_color {
        let _ = writeln!(out, "{}", sep.dimmed());
    } else {
        let _ = writeln!(out, "{sep}");
    }

    for (entry, row) in loaded.catalog.entries().iter().zip(&rows) {
        let rendered: Vec<String> = row
            .iter()
            .enumerate()
            .map(|(i, cell)| {
                let padded = pad_right_col(cell, widths[i]);
                if use_color && i == 0 {
                    padded.cyan().bold().to_string()
                } else if use_color && i == 1 && entry.source == PresetSource::User {
                    padded.green().to_string()
                } else {
                    padded
                }
            })
            .collect();
        let _ = writeln!(out, "{}", rendered.join("  "));
    }

    let _ = writeln!(out);
    let path_str = display_doctor_path(&loaded.path);
    if loaded.file_loaded {
        let custom_count = loaded.catalog.user_preset_names().len();
        let _ = writeln!(
            out,
            "presets.toml: {path_str} (loaded, {custom_count} custom preset(s))"
        );
    } else {
        let _ = writeln!(
            out,
            "presets.toml: {path_str} (not found — run `ffbach presets --init` to create a starter template)"
        );
    }
    let _ = writeln!(
        out,
        "Tip: apply with `ffbach -p <NAME> ...` (any CLI flag overrides the preset)."
    );

    out
}
