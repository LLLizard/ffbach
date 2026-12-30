pub(crate) mod convert;
pub(crate) mod doctor;
pub(crate) mod info;
pub(crate) mod presets;

#[cfg(test)]
mod tests;

use std::env;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::CommandFactory;
use ffbach_core::{IoEndpoint, PlanError};
use ffbach_engine::{
    DiscoveryStats, FFMPEG_PATH_ENV, ProbeError, ShutdownController, parse_stdin_paths,
};

use crate::args::{Cli, CompletionsArgs, ShellArg};
/// Exit code returned when interrupted via `Ctrl+C` / `SIGTERM`.
pub(crate) const INTERRUPTED_EXIT_CODE: u8 = 130;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FileErrorEntry {
    pub(crate) path: PathBuf,
    pub(crate) cause: String,
}

pub(super) fn generate_completions(shell: ShellArg) -> Vec<u8> {
    let mut cmd = Cli::command();
    let mut buf = Vec::new();
    clap_complete::generate(
        clap_complete::Shell::from(shell),
        &mut cmd,
        "ffbach",
        &mut buf,
    );
    buf
}

pub(crate) fn run_completions(args: CompletionsArgs) -> ExitCode {
    let script = generate_completions(args.shell);
    let mut stdout = io::stdout().lock();
    if let Err(err) = stdout.write_all(&script) {
        if err.kind() == io::ErrorKind::BrokenPipe {
            return ExitCode::SUCCESS;
        }
        eprintln!("error: failed to write shell completions: {err}");
        return ExitCode::FAILURE;
    }
    if let Err(err) = stdout.flush()
        && err.kind() != io::ErrorKind::BrokenPipe
    {
        eprintln!("error: failed to flush shell completions: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

pub(crate) fn format_ffmpeg_not_found_error(binary: &Path) -> String {
    if env::var_os(FFMPEG_PATH_ENV).is_some_and(|v| !v.is_empty()) {
        format!(
            "error: FFmpeg binary '{}' (from {FFMPEG_PATH_ENV}) was not found.\n\
             hint: verify {FFMPEG_PATH_ENV} points to a valid ffmpeg executable or unset it to search PATH, then run `ffbach doctor` for diagnostics.",
            binary.display()
        )
    } else {
        format!(
            "error: FFmpeg binary '{}' was not found in PATH.\n\
             hint: install FFmpeg and ensure it is available on your PATH (or set {FFMPEG_PATH_ENV}), then run `ffbach doctor` for diagnostics.",
            binary.display()
        )
    }
}

pub(crate) fn format_ffmpeg_install_hints(os: &str) -> &'static str {
    match os {
        "windows" => {
            "Install FFmpeg (Windows):\n\
             \x20 - winget install Gyan.FFmpeg\n\
             \x20 - scoop install ffmpeg\n\
             \x20 - choco install ffmpeg\n\
             \x20 Or download a full FFmpeg 7+ build and set FFBACH_FFMPEG_PATH."
        }
        "linux" => {
            "Install FFmpeg (Linux):\n\
             \x20 - Debian / Ubuntu: sudo apt install ffmpeg\n\
             \x20 - Fedora / RHEL:   sudo dnf install ffmpeg\n\
             \x20 - Arch Linux:      sudo pacman -S ffmpeg\n\
             \x20 Or point FFBACH_FFMPEG_PATH to a custom FFmpeg 7+ build (with --enable-libsoxr)."
        }
        _ => {
            "Install FFmpeg:\n\
             \x20 Install FFmpeg 7+ (with libsoxr, libopus, libmp3lame) on your PATH, or set FFBACH_FFMPEG_PATH."
        }
    }
}

/// Errors returned while resolving raw CLI inputs (including `stdin` `-`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ResolveInputsError {
    /// Cooperative cancellation (`Ctrl+C` / `SIGTERM`) arrived while waiting on `stdin`.
    Cancelled,
    /// Reading or spawning the `stdin` reader failed.
    Failed(String),
}

/// Expands any `-` entry by reading newline-separated paths from `stdin` on a dedicated OS thread
/// so `Ctrl+C`/`SIGTERM` cancels promptly without blocking Tokio runtime shutdown.
///
/// Returns `(expanded_inputs, default_to_cwd_if_empty)` so that an empty `stdin` stream never
/// silently falls back to scanning the current working directory.
pub(crate) async fn resolve_raw_inputs(
    inputs: Vec<PathBuf>,
    shutdown: &ShutdownController,
) -> Result<(Vec<PathBuf>, bool), ResolveInputsError> {
    resolve_raw_inputs_with_reader(inputs, shutdown, || std::io::stdin().lock()).await
}

pub(super) async fn resolve_raw_inputs_with_reader<F, R>(
    inputs: Vec<PathBuf>,
    shutdown: &ShutdownController,
    open_reader: F,
) -> Result<(Vec<PathBuf>, bool), ResolveInputsError>
where
    F: FnOnce() -> R + Send + 'static,
    R: BufRead,
{
    if inputs.is_empty() {
        return Ok((Vec::new(), true));
    }

    let has_stdin = inputs.iter().any(|p| p.as_os_str() == "-");
    if !has_stdin {
        return Ok((inputs, false));
    }

    let cancel = shutdown.token();
    if cancel.is_cancelled() {
        return Err(ResolveInputsError::Cancelled);
    }

    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::Builder::new()
        .name("ffbach-stdin".to_string())
        .spawn(move || {
            let reader = open_reader();
            let _ = tx.send(parse_stdin_paths(reader));
        })
        .map_err(|err| {
            ResolveInputsError::Failed(format!("failed to spawn stdin reader thread: {err}"))
        })?;

    let stdin_paths = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Err(ResolveInputsError::Cancelled),
        res = rx => res
            .map_err(|_| {
                ResolveInputsError::Failed(
                    "stdin reader thread terminated unexpectedly".to_string(),
                )
            })?
            .map_err(|err| {
                ResolveInputsError::Failed(format!("failed to read input paths from stdin: {err}"))
            })?,
    };

    let mut expanded = Vec::with_capacity(inputs.len() + stdin_paths.len());
    let mut stdin_inserted = false;
    for path in inputs {
        if path.as_os_str() == "-" {
            if !stdin_inserted {
                expanded.extend(stdin_paths.iter().cloned());
                stdin_inserted = true;
            }
        } else {
            expanded.push(path);
        }
    }

    Ok((expanded, false))
}

pub(crate) fn format_empty_discovery_message(
    include_video: bool,
    stats: &DiscoveryStats,
    from_empty_stdin: bool,
) -> String {
    let mut lines = Vec::new();
    if include_video {
        lines.push("error: no recognized audio or video files found".to_string());
    } else {
        lines.push("error: no recognized audio files found".to_string());
    }

    if from_empty_stdin {
        lines.push("hint: stdin provided no input paths.".to_string());
    }

    if stats.skipped_subdirs > 0 {
        let noun = if stats.skipped_subdirs == 1 {
            "subdirectory"
        } else {
            "subdirectories"
        };
        lines.push(format!(
            "hint: found {} {noun} skipped during non-recursive scan; pass -R/--recursive to scan nested folders.",
            stats.skipped_subdirs
        ));
    }

    if stats.skipped_video_files > 0 {
        let noun = if stats.skipped_video_files == 1 {
            "video container"
        } else {
            "video containers"
        };
        let ext_list = stats
            .skipped_video_extensions
            .iter()
            .map(|ext| format!(".{ext}"))
            .collect::<Vec<_>>()
            .join(", ");
        let example_ext = stats
            .skipped_video_extensions
            .first()
            .map(String::as_str)
            .unwrap_or("mp4");
        if ext_list.is_empty() {
            lines.push(format!(
                "hint: found {} {noun} skipped during audio-only scan; pass --include-video or specify explicit files/globs (e.g. \"*.{example_ext}\").",
                stats.skipped_video_files
            ));
        } else {
            lines.push(format!(
                "hint: found {} {noun} ({ext_list}) skipped during audio-only scan; pass --include-video or specify explicit files/globs (e.g. \"*.{example_ext}\").",
                stats.skipped_video_files
            ));
        }
    }

    if !from_empty_stdin
        && stats.skipped_subdirs == 0
        && stats.skipped_video_files == 0
        && stats.excluded_out_dir
    {
        lines.push(
            "hint: output directory was excluded from input scanning; specify a different input directory or --out-dir."
                .to_string(),
        );
    }

    lines.join("\n")
}

pub(crate) fn absolutize_path(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

pub(crate) fn display_path(path: &Path, cwd: Option<&Path>) -> String {
    if let Some(base) = cwd
        && let Ok(rel) = path.strip_prefix(base)
        && !rel.as_os_str().is_empty()
    {
        return rel.display().to_string();
    }
    path.display().to_string()
}

pub(crate) fn display_endpoint(endpoint: &IoEndpoint, cwd: Option<&Path>) -> String {
    match endpoint.as_local_path() {
        Some(path) => display_path(path, cwd),
        None => format!("{endpoint:?}"),
    }
}

pub(crate) fn format_plan_error(err: &PlanError, cwd: Option<&Path>) -> String {
    match err {
        PlanError::OutputCollision {
            destination,
            sources,
        } => {
            let dst = display_endpoint(destination, cwd);
            let src_list: Vec<String> = sources
                .iter()
                .map(|src| display_endpoint(src, cwd))
                .collect();
            format!(
                "output collision at \"{dst}\" from {} inputs: {}",
                sources.len(),
                src_list.join(", ")
            )
        }
        PlanError::SourceEqualsDestination { endpoint } => {
            let path = display_endpoint(endpoint, cwd);
            format!("source equals destination without --in-place: \"{path}\"")
        }
        PlanError::InvalidConfiguration { reason }
        | PlanError::UnsupportedCombination { reason } => reason.clone(),
        PlanError::MissingCapability { reason, .. } => format!(
            "{reason}\nhint: run `ffbach doctor` to inspect your FFmpeg build and available encoders/filters (or set {FFMPEG_PATH_ENV} to a full FFmpeg build)."
        ),
        other => other.to_string(),
    }
}

pub(crate) fn format_probe_error(err: &ProbeError, debug: bool) -> String {
    let fallback;
    let raw = match err {
        ProbeError::UnsupportedEndpoint { .. } => "unsupported input endpoint",
        ProbeError::Cancelled { .. } => "probing cancelled",
        ProbeError::Io { message, .. }
        | ProbeError::Parse { message, .. }
        | ProbeError::FallbackFailed { message, .. } => message.as_str(),
        other => {
            fallback = other.to_string();
            fallback.as_str()
        }
    };
    ffbach_engine::format_ffmpeg_stderr(raw, debug)
}

pub(crate) fn print_errors(errors: &[FileErrorEntry], cwd: Option<&Path>) {
    eprintln!("Errors ({}):", errors.len());
    for entry in errors {
        let label = display_path(&entry.path, cwd);
        eprintln!("  - {label}: {}", entry.cause);
    }
}
