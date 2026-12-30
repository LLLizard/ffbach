//! Persistent FFmpeg capability cache invalidated on binary path, size, or `mtime`.
//!
//! Records FFmpeg version, available audio encoders (`libfdk_aac`, `libopus`, `libmp3lame`,
//! `flac`, `alac`, `aac`), and filters/libraries (`libsoxr`, `loudnorm`) in the OS system cache
//! directory so repeated invocations avoid spawning FFmpeg probe processes.

use std::collections::HashSet;
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use ffbach_core::FileTimestamp;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use crate::lifecycle::{ChildTreeGuard, ProcessSupervisor, drain_pipe_capped};

/// Schema version embedded in persisted cache entries to invalidate incompatible layouts.
pub const CAPABILITY_CACHE_SCHEMA_VERSION: u32 = 1;

/// Default timeout for `ffmpeg`/`ffprobe` capability and version query subprocesses.
pub const DEFAULT_CAPABILITY_QUERY_TIMEOUT: Duration = Duration::from_secs(30);

/// Optional environment variable overriding the `ffmpeg` executable path.
pub const FFMPEG_PATH_ENV: &str = "FFBACH_FFMPEG_PATH";

/// Optional environment variable overriding the `ffprobe` executable path.
pub const FFPROBE_PATH_ENV: &str = "FFBACH_FFPROBE_PATH";

const CACHE_DIR_NAME: &str = "ffbach";
const CACHE_FILE_NAME: &str = "ffmpeg-capabilities.json";
const MAX_QUERY_STDOUT_BYTES: usize = 4 * 1024 * 1024;
const MAX_QUERY_STDERR_BYTES: usize = 256 * 1024;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Identity and filesystem metadata of an `ffmpeg` executable used for cache invalidation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BinaryFingerprint {
    pub absolute_path: PathBuf,
    pub file_size_bytes: u64,
    pub mtime_secs: i64,
    pub mtime_nanos: u32,
}

/// Cached FFmpeg version, audio encoder availability, and DSP filter/library flags.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FfmpegCapabilities {
    pub version: String,
    pub libfdk_aac: bool,
    pub libopus: bool,
    pub libmp3lame: bool,
    pub flac: bool,
    pub alac: bool,
    pub aac: bool,
    pub libsoxr: bool,
    pub loudnorm: bool,
}

impl From<&FfmpegCapabilities> for ffbach_core::PlannerCapabilities {
    fn from(caps: &FfmpegCapabilities) -> Self {
        Self {
            has_libsoxr: caps.libsoxr,
            has_libfdk_aac: caps.libfdk_aac,
            has_libopus: caps.libopus,
            has_libmp3lame: caps.libmp3lame,
            has_flac: caps.flac,
            has_alac: caps.alac,
            has_aac: caps.aac,
            has_loudnorm: caps.loudnorm,
        }
    }
}

/// On-disk JSON representation stored in the OS system cache directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityCacheEntry {
    pub schema_version: u32,
    pub fingerprint: BinaryFingerprint,
    pub capabilities: FfmpegCapabilities,
}

/// Result returned by [`FfmpegCapabilityCache::load_or_probe`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapabilityLookup {
    pub capabilities: FfmpegCapabilities,
    pub fingerprint: BinaryFingerprint,
    pub from_cache: bool,
}

/// Errors returned while resolving or probing FFmpeg capabilities.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CapabilityError {
    #[error("ffmpeg binary not found: {binary:?}")]
    BinaryNotFound { binary: PathBuf },
    #[error("I/O error while inspecting ffmpeg binary: {message}")]
    Io { message: String },
    #[error("failed to probe ffmpeg capabilities: {message}")]
    ProbeFailed { message: String },
    #[error("ffmpeg capability probe was cancelled")]
    Cancelled,
}

/// Persistent FFmpeg capability cache stored in the OS system cache directory.
#[derive(Debug, Clone)]
pub struct FfmpegCapabilityCache {
    ffmpeg_binary: PathBuf,
    cache_path: PathBuf,
    supervisor: Option<Arc<ProcessSupervisor>>,
    query_timeout: Duration,
}

impl FfmpegCapabilityCache {
    /// Creates a cache using [`default_ffmpeg_binary`] (`FFBACH_FFMPEG_PATH` or `ffmpeg` from
    /// `PATH`) and the default OS system cache location.
    pub fn new() -> Self {
        Self {
            ffmpeg_binary: default_ffmpeg_binary(),
            cache_path: default_cache_path(),
            supervisor: None,
            query_timeout: DEFAULT_CAPABILITY_QUERY_TIMEOUT,
        }
    }

    /// Creates a cache targeting a specific `ffmpeg` binary and explicit cache file path.
    pub fn with_paths(ffmpeg_binary: impl Into<PathBuf>, cache_path: impl Into<PathBuf>) -> Self {
        Self {
            ffmpeg_binary: ffmpeg_binary.into(),
            cache_path: cache_path.into(),
            supervisor: None,
            query_timeout: DEFAULT_CAPABILITY_QUERY_TIMEOUT,
        }
    }

    /// Attaches a shared [`ProcessSupervisor`] so capability query subprocesses inherit OS-level
    /// process-tree containment and active PID tracking.
    pub fn with_process_supervisor(mut self, supervisor: Arc<ProcessSupervisor>) -> Self {
        self.supervisor = Some(supervisor);
        self
    }

    /// Overrides the per-query timeout applied to `ffmpeg` capability probe subprocesses.
    pub fn with_query_timeout(mut self, timeout: Duration) -> Self {
        self.query_timeout = timeout;
        self
    }

    /// Returns the configured cache file path.
    pub fn cache_path(&self) -> &Path {
        &self.cache_path
    }

    /// Loads cached capabilities if the binary fingerprint (`absolute_path`, `file_size_bytes`,
    /// `mtime`) matches; otherwise probes `ffmpeg` concurrently and persists the updated entry.
    pub async fn load_or_probe(&self) -> Result<CapabilityLookup, CapabilityError> {
        self.load_or_probe_cancellable(CancellationToken::new())
            .await
    }

    /// Loads cached capabilities or probes `ffmpeg` while honoring cooperative cancellation.
    ///
    /// If `cancel` fires while FFmpeg query subprocesses are running, each child process tree
    /// (Win32 Job Object / fallback tree on Windows, process group on Unix) is terminated and
    /// reaped before returning [`CapabilityError::Cancelled`].
    pub async fn load_or_probe_cancellable(
        &self,
        cancel: CancellationToken,
    ) -> Result<CapabilityLookup, CapabilityError> {
        if cancel.is_cancelled() {
            return Err(CapabilityError::Cancelled);
        }

        let binary = self.ffmpeg_binary.clone();
        let cache_path = self.cache_path.clone();

        let (fingerprint, cached_caps) = tokio::task::spawn_blocking(move || {
            let fingerprint = inspect_binary_fingerprint(&binary)?;
            let cached_caps = read_valid_cache_entry(&cache_path, &fingerprint);
            Ok::<_, CapabilityError>((fingerprint, cached_caps))
        })
        .await
        .map_err(|err| CapabilityError::Io {
            message: format!("blocking capability lookup task failed: {err}"),
        })??;

        if let Some(capabilities) = cached_caps {
            return Ok(CapabilityLookup {
                capabilities,
                fingerprint,
                from_cache: true,
            });
        }

        if cancel.is_cancelled() {
            return Err(CapabilityError::Cancelled);
        }

        let capabilities = probe_ffmpeg_capabilities(
            &fingerprint.absolute_path,
            self.query_timeout,
            self.supervisor.as_ref(),
            cancel,
        )
        .await?;

        let entry = CapabilityCacheEntry {
            schema_version: CAPABILITY_CACHE_SCHEMA_VERSION,
            fingerprint: fingerprint.clone(),
            capabilities: capabilities.clone(),
        };
        let write_path = self.cache_path.clone();
        // Best-effort atomic persistence on a blocking worker; cache write failures never abort.
        let _ = tokio::task::spawn_blocking(move || write_cache_entry_atomic(&write_path, &entry))
            .await;

        Ok(CapabilityLookup {
            capabilities,
            fingerprint,
            from_cache: false,
        })
    }
}

impl Default for FfmpegCapabilityCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Returns the configured `ffmpeg` binary path:
/// - `FFBACH_FFMPEG_PATH` when set and non-empty
/// - `"ffmpeg"` (resolved from `PATH`) otherwise
pub fn default_ffmpeg_binary() -> PathBuf {
    non_empty_env_var(FFMPEG_PATH_ENV)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("ffmpeg"))
}

/// Returns the configured `ffprobe` binary path:
/// - `FFBACH_FFPROBE_PATH` when set and non-empty
/// - a sibling `ffprobe` executable next to `FFBACH_FFMPEG_PATH` when `FFBACH_FFMPEG_PATH` is set
///   and a sibling exists
/// - `"ffprobe"` (resolved from `PATH`) otherwise
pub fn default_ffprobe_binary() -> PathBuf {
    if let Some(override_path) = non_empty_env_var(FFPROBE_PATH_ENV) {
        return PathBuf::from(override_path);
    }

    if let Some(ffmpeg_override) = non_empty_env_var(FFMPEG_PATH_ENV) {
        let ffmpeg_path = PathBuf::from(ffmpeg_override);
        if let Some(sibling) = derive_sibling_ffprobe(&ffmpeg_path) {
            return sibling;
        }
    }

    PathBuf::from("ffprobe")
}

/// Attempts to locate a sibling `ffprobe` executable alongside `ffmpeg_path`.
///
/// Checks `ffmpeg_path`'s parent directory first (matching any extension on `ffmpeg_path`, then
/// extensionless `ffprobe` via `PATHEXT` on Windows). If not found and `ffmpeg_path` resolves via
/// `PATH` or symlink to a different directory, inspects that resolved directory as well.
pub fn derive_sibling_ffprobe(ffmpeg_path: &Path) -> Option<PathBuf> {
    if ffmpeg_path.as_os_str().is_empty() {
        return None;
    }

    let preferred_ext = ffmpeg_path.extension();
    let direct_parent = ffmpeg_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf);

    if let Some(dir) = &direct_parent
        && let Some(found) = find_sibling_ffprobe_in_dir(dir, preferred_ext)
    {
        return Some(found);
    }

    let resolved = resolve_executable_path(ffmpeg_path)?;
    let canonical = fs::canonicalize(&resolved).unwrap_or(resolved);
    let canonical_ext = canonical.extension().or(preferred_ext);
    let canonical_parent = canonical.parent().filter(|p| !p.as_os_str().is_empty())?;
    if direct_parent.as_deref() != Some(canonical_parent) {
        return find_sibling_ffprobe_in_dir(canonical_parent, canonical_ext);
    }

    None
}

fn find_sibling_ffprobe_in_dir(dir: &Path, preferred_ext: Option<&OsStr>) -> Option<PathBuf> {
    if let Some(ext) = preferred_ext {
        let mut name = OsString::from("ffprobe.");
        name.push(ext);
        let candidate = dir.join(name);
        if let Some(found) = resolve_executable_path(&candidate) {
            return Some(found);
        }
    }
    let candidate = dir.join("ffprobe");
    resolve_executable_path(&candidate)
}

pub(crate) fn non_empty_env_var(name: &str) -> Option<OsString> {
    env::var_os(name).filter(|v| !v.is_empty())
}

/// Returns the default OS system cache file path (`<os_cache>/ffbach/ffmpeg-capabilities.json`).
pub fn default_cache_path() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(env::temp_dir)
        .join(CACHE_DIR_NAME)
        .join(CACHE_FILE_NAME)
}

fn inspect_binary_fingerprint(binary: &Path) -> Result<BinaryFingerprint, CapabilityError> {
    let resolved =
        resolve_executable_path(binary).ok_or_else(|| CapabilityError::BinaryNotFound {
            binary: binary.to_path_buf(),
        })?;

    let absolute_path = fs::canonicalize(&resolved).unwrap_or(resolved);
    let meta = fs::metadata(&absolute_path).map_err(|err| CapabilityError::Io {
        message: format!("failed to read metadata for {absolute_path:?}: {err}"),
    })?;

    let modified = meta.modified().map_err(|err| CapabilityError::Io {
        message: format!("failed to read mtime for {absolute_path:?}: {err}"),
    })?;
    let modified_ts = FileTimestamp::from_system_time(modified);

    Ok(BinaryFingerprint {
        absolute_path,
        file_size_bytes: meta.len(),
        mtime_secs: modified_ts.secs,
        mtime_nanos: modified_ts.nanos,
    })
}

pub(crate) fn resolve_executable_path(binary: &Path) -> Option<PathBuf> {
    if binary.as_os_str().is_empty() {
        return None;
    }

    let has_path_components = binary.is_absolute() || binary.components().count() > 1;
    if has_path_components {
        return find_executable_in_dir(binary.parent().unwrap_or_else(|| Path::new("")), binary);
    }

    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        if let Some(found) = find_executable_in_dir(&dir, binary) {
            return Some(found);
        }
    }
    None
}

fn find_executable_in_dir(dir: &Path, binary: &Path) -> Option<PathBuf> {
    let base = if binary.is_absolute() || binary.components().count() > 1 {
        binary.to_path_buf()
    } else {
        dir.join(binary)
    };

    if is_executable_file(&base) {
        return Some(base);
    }

    #[cfg(windows)]
    {
        if base.extension().is_none() {
            let pathext = env::var_os("PATHEXT").unwrap_or_else(|| ".EXE;.COM;.BAT;.CMD".into());
            let base_os = base.as_os_str();
            for ext in pathext.to_string_lossy().split(';') {
                let trimmed = ext.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let mut candidate_os = base_os.to_os_string();
                if !trimmed.starts_with('.') {
                    candidate_os.push(".");
                }
                candidate_os.push(trimmed);
                let candidate = PathBuf::from(candidate_os);
                if is_executable_file(&candidate) {
                    return Some(candidate);
                }
            }
        }
    }

    None
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.is_file() && meta.permissions().mode() & 0o111 != 0
    }

    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

fn read_valid_cache_entry(
    cache_path: &Path,
    fingerprint: &BinaryFingerprint,
) -> Option<FfmpegCapabilities> {
    let raw = fs::read_to_string(cache_path).ok()?;
    let entry: CapabilityCacheEntry = serde_json::from_str(&raw).ok()?;
    if entry.schema_version != CAPABILITY_CACHE_SCHEMA_VERSION {
        return None;
    }
    if entry.fingerprint != *fingerprint {
        return None;
    }
    Some(entry.capabilities)
}

fn write_cache_entry_atomic(
    cache_path: &Path,
    entry: &CapabilityCacheEntry,
) -> Result<(), std::io::Error> {
    let parent = cache_path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;

    let payload = serde_json::to_vec_pretty(entry)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;

    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".ffmpeg-capabilities.{}.{seq}.tmp", std::process::id());
    let tmp_path = parent.join(tmp_name);

    fs::write(&tmp_path, &payload)?;

    match fs::rename(&tmp_path, cache_path) {
        Ok(()) => Ok(()),
        Err(rename_err) => {
            // On Windows, replacing an existing file can transiently fail if concurrently read.
            #[cfg(windows)]
            {
                if fs::remove_file(cache_path).is_ok() && fs::rename(&tmp_path, cache_path).is_ok()
                {
                    return Ok(());
                }
            }
            let _ = fs::remove_file(&tmp_path);
            Err(rename_err)
        }
    }
}

async fn probe_ffmpeg_capabilities(
    ffmpeg_abs_path: &Path,
    timeout: Duration,
    supervisor: Option<&Arc<ProcessSupervisor>>,
    cancel: CancellationToken,
) -> Result<FfmpegCapabilities, CapabilityError> {
    let (version_out, encoders_out, filters_out) = tokio::try_join!(
        run_ffmpeg_query(
            ffmpeg_abs_path,
            &["-hide_banner", "-version"],
            timeout,
            supervisor,
            cancel.clone(),
        ),
        run_ffmpeg_query(
            ffmpeg_abs_path,
            &["-hide_banner", "-encoders"],
            timeout,
            supervisor,
            cancel.clone(),
        ),
        run_ffmpeg_query(
            ffmpeg_abs_path,
            &["-hide_banner", "-filters"],
            timeout,
            supervisor,
            cancel,
        ),
    )?;

    let (version, libsoxr) = parse_version_output(&version_out);
    let encoders = parse_encoders_output(&encoders_out);
    let filters = parse_filters_output(&filters_out);

    Ok(FfmpegCapabilities {
        version,
        libfdk_aac: encoders.contains("libfdk_aac"),
        libopus: encoders.contains("libopus"),
        libmp3lame: encoders.contains("libmp3lame"),
        flac: encoders.contains("flac"),
        alac: encoders.contains("alac"),
        aac: encoders.contains("aac"),
        libsoxr,
        loudnorm: filters.contains("loudnorm"),
    })
}

pub(crate) async fn run_ffmpeg_query(
    binary_abs_path: &Path,
    args: &[&str],
    timeout: Duration,
    supervisor: Option<&Arc<ProcessSupervisor>>,
    cancel: CancellationToken,
) -> Result<String, CapabilityError> {
    if cancel.is_cancelled() {
        return Err(CapabilityError::Cancelled);
    }

    let mut cmd = Command::new(binary_abs_path);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    #[cfg(windows)]
    {
        cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NEW_PROCESS_GROUP);
    }

    #[cfg(unix)]
    {
        cmd.process_group(0);
    }

    let pid_guard;
    let mut child = cmd.spawn().map_err(|err| CapabilityError::ProbeFailed {
        message: format!("failed to spawn {binary_abs_path:?} with {args:?}: {err}"),
    })?;

    let mut child_tree_guard = match supervisor {
        Some(sup) => sup
            .supervise_child(&child)
            .unwrap_or_else(|_| ChildTreeGuard::fallback_for_child(&child)),
        None => ChildTreeGuard::supervise_or_fallback(&child),
    };

    pid_guard = supervisor.and_then(|sup| child.id().map(|pid| sup.track_child_pid(pid)));

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    enum QueryWaitOutcome<T> {
        Cancelled,
        TimedOut,
        Completed(T),
    }

    let wait_outcome = tokio::select! {
        biased;
        _ = cancel.cancelled() => QueryWaitOutcome::Cancelled,
        timed = tokio::time::timeout(timeout, async {
            tokio::join!(
                child.wait(),
                drain_pipe_capped(&mut stdout_pipe, MAX_QUERY_STDOUT_BYTES),
                drain_pipe_capped(&mut stderr_pipe, MAX_QUERY_STDERR_BYTES),
            )
        }) => match timed {
            Ok(res) => QueryWaitOutcome::Completed(res),
            Err(_) => QueryWaitOutcome::TimedOut,
        },
    };

    let (status_res, stdout_bytes, stderr_bytes) = match wait_outcome {
        QueryWaitOutcome::Cancelled => {
            if let Some(tree) = child_tree_guard.take() {
                tree.terminate_and_close();
            }
            let _ = child.kill().await;
            drop(stdout_pipe);
            drop(stderr_pipe);
            drop(pid_guard);
            return Err(CapabilityError::Cancelled);
        }
        QueryWaitOutcome::TimedOut => {
            if let Some(tree) = child_tree_guard.take() {
                tree.terminate_and_close();
            }
            let _ = child.kill().await;
            drop(stdout_pipe);
            drop(stderr_pipe);
            drop(pid_guard);
            return Err(CapabilityError::ProbeFailed {
                message: format!(
                    "{binary_abs_path:?} {args:?} timed out after {:.2}s",
                    timeout.as_secs_f64()
                ),
            });
        }
        QueryWaitOutcome::Completed(triple) => {
            if let Some(tree) = child_tree_guard.take() {
                tree.disarm();
            }
            drop(pid_guard);
            triple
        }
    };

    let status = status_res.map_err(|err| CapabilityError::ProbeFailed {
        message: format!("failed waiting for {binary_abs_path:?} with {args:?}: {err}"),
    })?;

    if cancel.is_cancelled() {
        return Err(CapabilityError::Cancelled);
    }

    if !status.success() {
        let stderr = String::from_utf8_lossy(&stderr_bytes).trim().to_string();
        let detail = if stderr.is_empty() {
            format!("exit status {:?}", status.code())
        } else {
            stderr
        };
        return Err(CapabilityError::ProbeFailed {
            message: format!("ffmpeg {args:?} failed: {detail}"),
        });
    }

    Ok(String::from_utf8_lossy(&stdout_bytes).into_owned())
}

pub(crate) fn parse_version_output(stdout: &str) -> (String, bool) {
    let mut version = String::new();
    let mut has_libsoxr = false;

    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if version.is_empty() {
            if let Some(rest) = line.strip_prefix("ffmpeg version ") {
                version = rest.split_whitespace().next().unwrap_or(line).to_string();
            } else {
                version = line.to_string();
            }
        }
        if let Some(config) = line.strip_prefix("configuration:")
            && config
                .split_whitespace()
                .any(|tok| tok == "--enable-libsoxr")
        {
            has_libsoxr = true;
        }
    }

    (version, has_libsoxr)
}

pub(crate) fn parse_ffprobe_version_output(stdout: &str) -> String {
    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("ffprobe version ") {
            return rest.split_whitespace().next().unwrap_or(line).to_string();
        }
        return line.to_string();
    }
    String::new()
}

pub(crate) fn parse_encoders_output(stdout: &str) -> HashSet<String> {
    let mut encoders = HashSet::new();
    let mut in_table = false;

    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if !in_table {
            if line.starts_with("------") {
                in_table = true;
            }
            continue;
        }
        if line.is_empty() || line.contains(" = ") {
            continue;
        }

        let mut tokens = line.split_whitespace();
        let Some(flags) = tokens.next() else {
            continue;
        };
        let Some(name) = tokens.next() else {
            continue;
        };

        // Audio encoders always carry 'A' as the leading type flag in FFmpeg's 6-char column.
        if flags.len() == 6 && flags.starts_with('A') {
            encoders.insert(name.to_string());
        }
    }

    encoders
}

pub(crate) fn parse_filters_output(stdout: &str) -> HashSet<String> {
    let mut filters = HashSet::new();

    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.contains(" = ") {
            continue;
        }

        let mut tokens = line.split_whitespace();
        let Some(flags) = tokens.next() else {
            continue;
        };
        let Some(name) = tokens.next() else {
            continue;
        };
        let Some(io_sig) = tokens.next() else {
            continue;
        };

        // FFmpeg <= 8 prints 3-char flags (`T..`/`.S.`/`..C`); FFmpeg 9+ prints 2-char flags (`T.`/`.S`).
        let valid_flags = (2..=4).contains(&flags.len())
            && flags.bytes().all(|b| b == b'.' || b.is_ascii_uppercase());
        if valid_flags && io_sig.contains("->") {
            filters.insert(name.to_string());
        }
    }

    filters
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn parsers_extract_version_encoders_and_filters_accurately() {
        let version_sample = "\
ffmpeg version 9.1-full_build Copyright (c) 2000-2026 the FFmpeg developers\r\n\
built with gcc 16.2.0\r\n\
configuration: --enable-gpl --enable-libmp3lame --enable-libopus --enable-libsoxr\r\n";
        let (version, has_soxr) = parse_version_output(version_sample);
        assert_eq!(version, "9.1-full_build");
        assert!(has_soxr);

        let no_soxr_sample = "ffmpeg version 7.0\nconfiguration: --enable-gpl\n";
        let (ver2, has_soxr2) = parse_version_output(no_soxr_sample);
        assert_eq!(ver2, "7.0");
        assert!(!has_soxr2);

        let encoders_sample = "\
Encoders:\r\n\
 V..... = Video\r\n\
 A..... = Audio\r\n\
 ------\r\n\
 V....D libx264              H.264 encoder\r\n\
 V..... flac                 Fake video encoder with same name must be ignored\r\n\
 A....D aac                  AAC (Advanced Audio Coding)\r\n\
 A..... alac                 ALAC (Apple Lossless Audio Codec)\r\n\
 A..... flac                 FLAC (Free Lossless Audio Codec)\r\n\
 A....D libfdk_aac           Fraunhofer FDK AAC\r\n\
 A....D libmp3lame           libmp3lame MP3\r\n\
 A....D libopus              libopus Opus\r\n";
        let encoders = parse_encoders_output(encoders_sample);
        assert!(encoders.contains("aac"));
        assert!(encoders.contains("alac"));
        assert!(encoders.contains("flac"));
        assert!(encoders.contains("libfdk_aac"));
        assert!(encoders.contains("libmp3lame"));
        assert!(encoders.contains("libopus"));
        assert!(!encoders.contains("libx264"));

        let filters_sample = "\
Filters:\r\n\
  T.. = Timeline support\r\n\
  .S. = Slice threading\r\n\
  ..C = Command support\r\n\
 ... abench            A->A       Benchmark part of a filtergraph.\r\n\
 ..C loudnorm          A->A       EBU R128 loudness normalization\r\n\
 TS. aresample         A->A       Resample audio data.\r\n";
        let filters = parse_filters_output(filters_sample);
        assert!(filters.contains("loudnorm"));
        assert!(filters.contains("aresample"));
        assert!(filters.contains("abench"));
        assert!(!filters.contains("="));

        // FFmpeg 9+ 2-character filter flags
        let filters_v9_sample = "\
Filters:\r\n\
  ------\r\n\
 .. loudnorm          A->A       EBU R128 loudness normalization\r\n\
 TS aresample         A->A       Resample audio data.\r\n";
        let filters_v9 = parse_filters_output(filters_v9_sample);
        assert!(filters_v9.contains("loudnorm"));
        assert!(filters_v9.contains("aresample"));
    }

    #[tokio::test]
    async fn missing_ffmpeg_binary_returns_binary_not_found() {
        let dir = tempdir().expect("create temp dir");
        let cache_path = dir.path().join("ffmpeg-capabilities.json");
        let cache =
            FfmpegCapabilityCache::with_paths("ffbach-nonexistent-ffmpeg-binary", &cache_path);

        let err = cache.load_or_probe().await.unwrap_err();
        assert!(matches!(err, CapabilityError::BinaryNotFound { .. }));
        assert!(!cache_path.exists());
    }

    #[tokio::test]
    async fn capability_cache_respects_cancellation() {
        let dir = tempdir().expect("create temp dir");
        let cache_path = dir.path().join("ffmpeg-capabilities.json");
        let cache = FfmpegCapabilityCache::with_paths("ffmpeg", &cache_path);

        let cancel = CancellationToken::new();
        cancel.cancel();

        let err = cache
            .load_or_probe_cancellable(cancel)
            .await
            .expect_err("pre-cancelled capability lookup must fail with Cancelled");
        assert!(matches!(err, CapabilityError::Cancelled));
        assert!(
            !cache_path.exists(),
            "cancelled lookup must not write cache file"
        );
    }

    #[test]
    fn derive_sibling_ffprobe_resolves_sibling_and_falls_back_cleanly() {
        let dir = tempdir().expect("create temp dir");

        #[cfg(windows)]
        let (ffmpeg_name, ffprobe_name) = ("ffmpeg.exe", "ffprobe.exe");
        #[cfg(not(windows))]
        let (ffmpeg_name, ffprobe_name) = ("ffmpeg", "ffprobe");

        let ffmpeg_path = dir.path().join(ffmpeg_name);
        let ffprobe_path = dir.path().join(ffprobe_name);

        fs::write(&ffmpeg_path, b"fake ffmpeg").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&ffmpeg_path, fs::Permissions::from_mode(0o755)).unwrap();
        }

        // Without sibling ffprobe -> returns None so caller falls back to PATH.
        assert_eq!(derive_sibling_ffprobe(&ffmpeg_path), None);

        // With sibling ffprobe next to ffmpeg -> returns sibling path.
        fs::write(&ffprobe_path, b"fake ffprobe").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&ffprobe_path, fs::Permissions::from_mode(0o755)).unwrap();
        }
        assert_eq!(
            derive_sibling_ffprobe(&ffmpeg_path),
            Some(ffprobe_path.clone())
        );

        // Windows wrapper script (.cmd) next to ffprobe.exe still discovers ffprobe.exe via PATHEXT.
        #[cfg(windows)]
        {
            let cmd_ffmpeg = dir.path().join("ffmpeg.cmd");
            fs::write(&cmd_ffmpeg, b"@echo off\r\n").unwrap();
            let derived = derive_sibling_ffprobe(&cmd_ffmpeg)
                .expect("should find ffprobe.exe next to ffmpeg.cmd");
            assert_eq!(
                derived
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(str::to_ascii_lowercase),
                Some("ffprobe.exe".to_string())
            );
        }

        // Empty path returns None cleanly.
        assert_eq!(derive_sibling_ffprobe(Path::new("")), None);
    }
}
