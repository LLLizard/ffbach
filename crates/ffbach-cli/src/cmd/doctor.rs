use std::path::Path;
use std::process::ExitCode;

use ffbach_engine::{
    BinaryStatus, CacheStatus, DoctorError, DoctorReport, FFMPEG_PATH_ENV, PresetsStatus,
    ShutdownController, run_doctor,
};

use crate::cmd::{INTERRUPTED_EXIT_CODE, format_ffmpeg_install_hints};
pub(crate) async fn run_doctor_cmd() -> ExitCode {
    let shutdown = ShutdownController::new();
    let _signal_guard = shutdown.spawn_signal_listener();

    let report = match run_doctor(shutdown.token()).await {
        Ok(report) => report,
        Err(DoctorError::Cancelled) => {
            eprintln!("Interrupted: diagnostics cancelled.");
            return ExitCode::from(INTERRUPTED_EXIT_CODE);
        }
    };

    print!("{}", format_doctor_report(&report));

    if report.has_fatal_errors() {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn format_doctor_badge(tag: &str) -> String {
    format!("{:<6}", format!("[{tag}]"))
}

pub(crate) fn display_doctor_path(path: &Path) -> String {
    let raw = path.display().to_string();
    if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{unc}")
    } else if let Some(stripped) = raw.strip_prefix(r"\\?\") {
        stripped.to_string()
    } else {
        raw
    }
}

pub(super) fn format_doctor_report(report: &DoctorReport) -> String {
    use std::fmt::Write;

    let mut out = String::new();
    let _ = writeln!(out, "ffbach doctor");
    let _ = writeln!(out, "=============");

    let _ = writeln!(out, "System:");
    let _ = writeln!(
        out,
        "  [OK]   ffbach      {} ({}/{})",
        report.version, report.os, report.arch
    );
    let _ = writeln!(out, "  [OK]   CPU cores   {} logical", report.logical_cores);

    let _ = writeln!(out, "Environment:");
    if report.env_overrides.is_empty() {
        let _ = writeln!(out, "  [OK]   no active FFBACH_* overrides");
    } else {
        for ov in &report.env_overrides {
            let _ = writeln!(out, "  [INFO] {:<20} = {}", ov.name, ov.value);
        }
    }

    let _ = writeln!(out, "Binaries:");
    for (check, required) in [(&report.ffmpeg, true), (&report.ffprobe, false)] {
        match &check.status {
            BinaryStatus::Available { path, version } => {
                let _ = writeln!(
                    out,
                    "  {} {:<8} {} ({})",
                    format_doctor_badge("OK"),
                    check.name,
                    version,
                    display_doctor_path(path)
                );
            }
            BinaryStatus::Missing { configured } => {
                let tag = if required { "FAIL" } else { "WARN" };
                let _ = writeln!(
                    out,
                    "  {} {:<8} not found (configured: {})",
                    format_doctor_badge(tag),
                    check.name,
                    display_doctor_path(configured)
                );
            }
            BinaryStatus::Error {
                configured,
                path,
                message,
            } => {
                let tag = if required { "FAIL" } else { "WARN" };
                let shown = path.as_deref().unwrap_or(configured.as_path());
                let _ = writeln!(
                    out,
                    "  {} {:<8} error ({}): {message}",
                    format_doctor_badge(tag),
                    check.name,
                    display_doctor_path(shown)
                );
            }
        }
    }

    if matches!(report.ffmpeg.status, BinaryStatus::Missing { .. }) {
        if report
            .env_overrides
            .iter()
            .any(|ov| ov.name == FFMPEG_PATH_ENV)
        {
            let _ = writeln!(
                out,
                "  [INFO] {FFMPEG_PATH_ENV} is set; verify the configured path or unset it to search PATH"
            );
        }
        let _ = writeln!(out, "{}", format_ffmpeg_install_hints(&report.os));
    }

    let _ = writeln!(out, "Capability cache:");
    let (cache_tag, cache_desc) = match report.capability_cache.status {
        CacheStatus::Hit => ("OK", "hit"),
        CacheStatus::Refreshed => ("OK", "refreshed"),
        CacheStatus::Unwritable => ("WARN", "probed live (cache file unwritable)"),
        CacheStatus::Skipped => ("SKIP", "skipped (ffmpeg unavailable)"),
    };
    let _ = writeln!(
        out,
        "  {} {} ({cache_desc})",
        format_doctor_badge(cache_tag),
        display_doctor_path(&report.capability_cache.path)
    );

    let _ = writeln!(out, "Encoders & DSP:");
    if let Some(caps) = &report.capabilities {
        let soxr_line = if caps.libsoxr {
            "  [OK]   libsoxr     available"
        } else {
            "  [WARN] libsoxr     missing (resampling will fall back to native swr resampler)"
        };
        let _ = writeln!(out, "{soxr_line}");

        let fdk_line = if caps.libfdk_aac {
            "  [OK]   libfdk_aac  available (VBR 5 enabled for AAC/portable)"
        } else if caps.aac {
            "  [INFO] libfdk_aac  unavailable (falling back to native aac encoder)"
        } else {
            "  [WARN] libfdk_aac  unavailable (and native aac encoder missing; m4a/aac and portable preset unavailable)"
        };
        let _ = writeln!(out, "{fdk_line}");

        let opus_line = if caps.libopus {
            "  [OK]   libopus     available"
        } else {
            "  [WARN] libopus     missing (opus format and voice preset unavailable)"
        };
        let _ = writeln!(out, "{opus_line}");

        let mp3_line = if caps.libmp3lame {
            "  [OK]   libmp3lame  available"
        } else {
            "  [WARN] libmp3lame  missing (mp3 format unavailable)"
        };
        let _ = writeln!(out, "{mp3_line}");

        let core_ok = caps.flac && caps.alac && (caps.aac || caps.libfdk_aac) && caps.loudnorm;
        let core_tag = if core_ok { "OK" } else { "WARN" };
        let _ = writeln!(
            out,
            "  {} built-ins   flac={} alac={} aac={} loudnorm={}",
            format_doctor_badge(core_tag),
            yes_no(caps.flac),
            yes_no(caps.alac),
            yes_no(caps.aac),
            yes_no(caps.loudnorm),
        );
    } else {
        let _ = writeln!(out, "  [SKIP] unavailable (ffmpeg probe failed)");
    }

    let _ = writeln!(out, "Presets:");
    let _ = writeln!(
        out,
        "  path:  {}",
        display_doctor_path(&report.presets.path)
    );
    match &report.presets.status {
        PresetsStatus::NotFound { builtin_count } => {
            let _ = writeln!(
                out,
                "  [OK]   presets.toml not found ({builtin_count} built-in presets active: asr, voice, archive, portable)"
            );
        }
        PresetsStatus::Loaded {
            builtin_count,
            user_presets,
        } => {
            let names = if user_presets.is_empty() {
                "none".to_string()
            } else {
                user_presets.join(", ")
            };
            let _ = writeln!(
                out,
                "  [OK]   loaded {} custom preset(s) [{names}] (+ {builtin_count} built-in)",
                user_presets.len()
            );
        }
        PresetsStatus::Error { message } => {
            let _ = writeln!(out, "  [FAIL] invalid presets.toml: {message}");
        }
    }

    let _ = writeln!(out, "Write permissions:");
    for perm in &report.write_permissions {
        if perm.writable {
            let _ = writeln!(
                out,
                "  [OK]   {:<22} writable ({})",
                perm.label,
                display_doctor_path(&perm.probed_dir)
            );
        } else {
            let detail = perm.detail.as_deref().unwrap_or("permission denied");
            let _ = writeln!(
                out,
                "  [WARN] {:<22} not writable ({}: {detail})",
                perm.label,
                display_doctor_path(&perm.probed_dir)
            );
        }
    }

    let warnings = report.warnings();
    if !warnings.is_empty() {
        let _ = writeln!(out, "Warnings:");
        for w in &warnings {
            let _ = writeln!(out, "  ! {w}");
        }
    }

    if report.has_fatal_errors() {
        let _ = writeln!(out, "Status: FAILED");
    } else if !warnings.is_empty() {
        let _ = writeln!(out, "Status: OK ({} warning(s))", warnings.len());
    } else {
        let _ = writeln!(out, "Status: OK");
    }

    out
}

const fn yes_no(flag: bool) -> &'static str {
    if flag { "yes" } else { "no" }
}
