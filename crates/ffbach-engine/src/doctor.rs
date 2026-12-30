//! Runtime environment diagnostics powering `ffbach doctor`.
//!
//! Checks `ffmpeg` and `ffprobe` availability/path/version, capability cache status, encoder and
//! DSP library availability (`libsoxr`, `libfdk_aac`, `libopus`, `libmp3lame`, `flac`, `alac`,
//! `aac`, `loudnorm`), logical CPU cores, `presets.toml` path/validation, and cross-platform write
//! permissions on `spawn_blocking`.

use std::env;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ffbach_core::builtin_presets;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio_util::sync::CancellationToken;

use crate::capabilities::{
    CapabilityError, DEFAULT_CAPABILITY_QUERY_TIMEOUT, FFMPEG_PATH_ENV, FFPROBE_PATH_ENV,
    FfmpegCapabilities, FfmpegCapabilityCache, default_cache_path, default_ffmpeg_binary,
    default_ffprobe_binary, non_empty_env_var, parse_ffprobe_version_output,
    resolve_executable_path, run_ffmpeg_query,
};
use crate::dispatcher::detect_logical_cores;
use crate::presets::{
    PRESETS_PATH_ENV, PresetLoadError, default_presets_path, load_preset_catalog_from_path,
};

static WRITE_PROBE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Configurable paths and binaries inspected by [`run_doctor_with_options`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoctorOptions {
    pub ffmpeg_binary: PathBuf,
    pub ffprobe_binary: PathBuf,
    pub cache_path: PathBuf,
    pub presets_path: PathBuf,
    pub work_dir: PathBuf,
}

impl Default for DoctorOptions {
    fn default() -> Self {
        Self {
            ffmpeg_binary: default_ffmpeg_binary(),
            ffprobe_binary: default_ffprobe_binary(),
            cache_path: default_cache_path(),
            presets_path: default_presets_path(),
            work_dir: env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
        }
    }
}

/// Active `FFBACH_*` environment variable override observed during diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvOverride {
    pub name: String,
    pub value: String,
}

/// Returns all currently active (set and non-empty) runtime `FFBACH_*` environment overrides in
/// deterministic order (`FFBACH_FFMPEG_PATH`, `FFBACH_FFPROBE_PATH`, `FFBACH_PRESETS_PATH`).
pub fn active_env_overrides() -> Vec<EnvOverride> {
    [FFMPEG_PATH_ENV, FFPROBE_PATH_ENV, PRESETS_PATH_ENV]
        .into_iter()
        .filter_map(|name| {
            non_empty_env_var(name).map(|value| EnvOverride {
                name: name.to_string(),
                value: value.to_string_lossy().into_owned(),
            })
        })
        .collect()
}

fn default_doctor_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

fn default_doctor_os() -> String {
    env::consts::OS.to_string()
}

fn default_doctor_arch() -> String {
    env::consts::ARCH.to_string()
}

/// Resolution and version probe status of an external executable (`ffmpeg` / `ffprobe`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BinaryStatus {
    Available {
        path: PathBuf,
        version: String,
    },
    Missing {
        configured: PathBuf,
    },
    Error {
        configured: PathBuf,
        path: Option<PathBuf>,
        message: String,
    },
}

/// Diagnostic check result for a single required/fallback binary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BinaryCheck {
    pub name: String,
    pub status: BinaryStatus,
}

impl BinaryCheck {
    /// Returns `true` when the binary was found and responded cleanly to `-version`.
    pub const fn is_available(&self) -> bool {
        matches!(self.status, BinaryStatus::Available { .. })
    }
}

/// Status of the persistent FFmpeg capability cache after probing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CacheStatus {
    /// Loaded from an up-to-date on-disk cache matching the binary fingerprint.
    Hit,
    /// Cache missed or invalidated; probed live and persisted to disk.
    Refreshed,
    /// Probed live, but the cache file could not be written on disk.
    Unwritable,
    /// Cache check skipped because `ffmpeg` itself was unavailable.
    Skipped,
}

/// Capability cache diagnostic summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheCheck {
    pub path: PathBuf,
    pub status: CacheStatus,
}

/// Validation status of user `presets.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PresetsStatus {
    NotFound {
        builtin_count: usize,
    },
    Loaded {
        builtin_count: usize,
        user_presets: Vec<String>,
    },
    Error {
        message: String,
    },
}

/// Diagnostic summary for `presets.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PresetsCheck {
    pub path: PathBuf,
    pub status: PresetsStatus,
}

impl PresetsCheck {
    /// Returns `true` when `presets.toml` is either absent or parsed/validated cleanly.
    pub const fn is_ok(&self) -> bool {
        !matches!(self.status, PresetsStatus::Error { .. })
    }
}

/// Result of a safe create-and-delete write permission probe on a target directory (or nearest
/// existing ancestor).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WritePermissionCheck {
    pub label: String,
    pub target_dir: PathBuf,
    pub probed_dir: PathBuf,
    pub writable: bool,
    pub detail: Option<String>,
}

/// Structured, Serde-serializable diagnostic report returned by [`run_doctor`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DoctorReport {
    /// `ffbach` package version (e.g. `"0.1.0"`).
    #[serde(default = "default_doctor_version")]
    pub version: String,
    /// Target operating system (`std::env::consts::OS`, e.g. `"windows"` or `"linux"`).
    #[serde(default = "default_doctor_os")]
    pub os: String,
    /// Target CPU architecture (`std::env::consts::ARCH`, e.g. `"x86_64"`).
    #[serde(default = "default_doctor_arch")]
    pub arch: String,
    /// Active non-empty `FFBACH_*` environment overrides.
    #[serde(default)]
    pub env_overrides: Vec<EnvOverride>,
    pub ffmpeg: BinaryCheck,
    pub ffprobe: BinaryCheck,
    pub capability_cache: CacheCheck,
    pub capabilities: Option<FfmpegCapabilities>,
    pub logical_cores: usize,
    pub presets: PresetsCheck,
    pub write_permissions: Vec<WritePermissionCheck>,
}

impl DoctorReport {
    /// Returns `true` when a fatal configuration or runtime issue prevents reliable operation
    /// (missing/broken `ffmpeg` or malformed/invalid `presets.toml`).
    pub fn has_fatal_errors(&self) -> bool {
        !self.ffmpeg.is_available() || !self.presets.is_ok()
    }

    /// Collects non-fatal highlighted warnings (missing `libsoxr`, missing `ffprobe`, missing
    /// optional encoders/filters, or unwritable directories).
    pub fn warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.ffprobe.is_available() {
            out.push(
                "ffprobe is unavailable; exotic container fallback probing and ambiguous cover-index refinement are disabled"
                    .to_string(),
            );
        }
        if let Some(caps) = &self.capabilities {
            if !caps.libsoxr {
                out.push(
                    "libsoxr is unavailable in this FFmpeg build; resampling will fall back to native swr resampler"
                        .to_string(),
                );
            }
            if !caps.libopus {
                out.push(
                    "libopus encoder is unavailable; 'opus' format and 'voice' preset will fail"
                        .to_string(),
                );
            }
            if !caps.libmp3lame {
                out.push("libmp3lame encoder is unavailable; 'mp3' format will fail".to_string());
            }
            if !caps.flac {
                out.push(
                    "flac encoder is unavailable; 'flac' format and 'asr'/'archive' presets will fail"
                        .to_string(),
                );
            }
            if !caps.alac {
                out.push("alac encoder is unavailable; 'alac' format will fail".to_string());
            }
            if !caps.aac && !caps.libfdk_aac {
                out.push(
                    "aac encoder is unavailable (and libfdk_aac is unavailable); 'aac'/'m4a' format and 'portable' preset will fail"
                        .to_string(),
                );
            }
            if !caps.loudnorm {
                out.push(
                    "loudnorm filter is unavailable; --loudnorm, --loudnorm-linear, and 'voice' preset will fail"
                        .to_string(),
                );
            }
        }
        if self.capability_cache.status == CacheStatus::Unwritable {
            out.push(format!(
                "capability cache could not be persisted at {}",
                self.capability_cache.path.display()
            ));
        }
        for perm in &self.write_permissions {
            if !perm.writable {
                let reason = perm.detail.as_deref().unwrap_or("permission denied");
                out.push(format!(
                    "{} directory is not writable ({}): {reason}",
                    perm.label,
                    perm.probed_dir.display()
                ));
            }
        }
        out
    }
}

/// Errors returned if [`run_doctor`] is cancelled before completing.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DoctorError {
    #[error("doctor diagnostics were cancelled")]
    Cancelled,
}

/// Runs environment diagnostics using default OS paths and `ffmpeg`/`ffprobe` (respecting
/// `FFBACH_FFMPEG_PATH`, `FFBACH_FFPROBE_PATH`, and `FFBACH_PRESETS_PATH`).
pub async fn run_doctor(cancel: CancellationToken) -> Result<DoctorReport, DoctorError> {
    if cancel.is_cancelled() {
        return Err(DoctorError::Cancelled);
    }
    let options = tokio::task::spawn_blocking(DoctorOptions::default)
        .await
        .unwrap_or_default();
    run_doctor_with_options(options, cancel).await
}

/// Runs environment diagnostics with explicit binary, cache, presets, and working directory paths.
pub async fn run_doctor_with_options(
    options: DoctorOptions,
    cancel: CancellationToken,
) -> Result<DoctorReport, DoctorError> {
    if cancel.is_cancelled() {
        return Err(DoctorError::Cancelled);
    }

    let cap_cache = FfmpegCapabilityCache::with_paths(
        options.ffmpeg_binary.clone(),
        options.cache_path.clone(),
    );
    let (ffmpeg_res, ffprobe_res, presets_res) = tokio::join!(
        cap_cache.load_or_probe_cancellable(cancel.clone()),
        probe_ffprobe_binary(&options.ffprobe_binary, cancel.clone()),
        load_preset_catalog_from_path(options.presets_path.clone(), cancel.clone()),
    );

    if cancel.is_cancelled()
        || matches!(ffmpeg_res, Err(CapabilityError::Cancelled))
        || matches!(presets_res, Err(PresetLoadError::Cancelled))
    {
        return Err(DoctorError::Cancelled);
    }

    let ffprobe = ffprobe_res?;

    let (ffmpeg, capabilities, raw_cache_status) = match ffmpeg_res {
        Ok(lookup) => {
            let status = if lookup.from_cache {
                CacheStatus::Hit
            } else {
                CacheStatus::Refreshed
            };
            (
                BinaryCheck {
                    name: "ffmpeg".to_string(),
                    status: BinaryStatus::Available {
                        path: lookup.fingerprint.absolute_path,
                        version: lookup.capabilities.version.clone(),
                    },
                },
                Some(lookup.capabilities),
                status,
            )
        }
        Err(CapabilityError::BinaryNotFound { binary }) => (
            BinaryCheck {
                name: "ffmpeg".to_string(),
                status: BinaryStatus::Missing { configured: binary },
            },
            None,
            CacheStatus::Skipped,
        ),
        Err(CapabilityError::Io { message } | CapabilityError::ProbeFailed { message }) => (
            BinaryCheck {
                name: "ffmpeg".to_string(),
                status: BinaryStatus::Error {
                    configured: options.ffmpeg_binary.clone(),
                    path: None,
                    message,
                },
            },
            None,
            CacheStatus::Skipped,
        ),
        Err(CapabilityError::Cancelled) => return Err(DoctorError::Cancelled),
    };

    let builtin_count = builtin_presets().len();
    let presets = match presets_res {
        Ok(loaded) => {
            let status = if loaded.file_loaded {
                PresetsStatus::Loaded {
                    builtin_count,
                    user_presets: loaded
                        .catalog
                        .user_preset_names()
                        .into_iter()
                        .map(str::to_string)
                        .collect(),
                }
            } else {
                PresetsStatus::NotFound { builtin_count }
            };
            PresetsCheck {
                path: loaded.path,
                status,
            }
        }
        Err(PresetLoadError::Invalid { path, source }) => PresetsCheck {
            path,
            status: PresetsStatus::Error {
                message: source.to_string(),
            },
        },
        Err(PresetLoadError::Io { path, message }) => PresetsCheck {
            path,
            status: PresetsStatus::Error { message },
        },
        Err(PresetLoadError::Cancelled) => return Err(DoctorError::Cancelled),
    };

    let cache_path_check = options.cache_path.clone();
    let presets_path_check = options.presets_path.clone();
    let work_dir_check = options.work_dir.clone();

    let (cache_file_exists, write_permissions) = tokio::task::spawn_blocking(move || {
        let cache_exists = cache_path_check.is_file();
        let cache_dir = cache_path_check
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let config_dir = presets_path_check
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();

        let perms = vec![
            probe_dir_writable("capability cache", &cache_dir),
            probe_dir_writable("config (presets.toml)", &config_dir),
            probe_dir_writable("working directory", &work_dir_check),
        ];
        (cache_exists, perms)
    })
    .await
    .unwrap_or_else(|_| (false, Vec::new()));

    let cache_status = match raw_cache_status {
        CacheStatus::Refreshed if !cache_file_exists => CacheStatus::Unwritable,
        other => other,
    };

    Ok(DoctorReport {
        version: default_doctor_version(),
        os: default_doctor_os(),
        arch: default_doctor_arch(),
        env_overrides: active_env_overrides(),
        ffmpeg,
        ffprobe,
        capability_cache: CacheCheck {
            path: options.cache_path,
            status: cache_status,
        },
        capabilities,
        logical_cores: detect_logical_cores(),
        presets,
        write_permissions,
    })
}

async fn probe_ffprobe_binary(
    binary: &Path,
    cancel: CancellationToken,
) -> Result<BinaryCheck, DoctorError> {
    if cancel.is_cancelled() {
        return Err(DoctorError::Cancelled);
    }

    let configured = binary.to_path_buf();
    let lookup_bin = configured.clone();
    let resolved = tokio::task::spawn_blocking(move || {
        resolve_executable_path(&lookup_bin).map(|path| fs::canonicalize(&path).unwrap_or(path))
    })
    .await
    .ok()
    .flatten();

    let Some(abs_path) = resolved else {
        return Ok(BinaryCheck {
            name: "ffprobe".to_string(),
            status: BinaryStatus::Missing { configured },
        });
    };

    let query = run_ffmpeg_query(
        &abs_path,
        &["-hide_banner", "-version"],
        DEFAULT_CAPABILITY_QUERY_TIMEOUT,
        None,
        cancel,
    )
    .await;

    match query {
        Ok(stdout) => {
            let version = parse_ffprobe_version_output(&stdout);
            Ok(BinaryCheck {
                name: "ffprobe".to_string(),
                status: BinaryStatus::Available {
                    path: abs_path,
                    version: if version.is_empty() {
                        "unknown".to_string()
                    } else {
                        version
                    },
                },
            })
        }
        Err(CapabilityError::Cancelled) => Err(DoctorError::Cancelled),
        Err(err) => Ok(BinaryCheck {
            name: "ffprobe".to_string(),
            status: BinaryStatus::Error {
                configured,
                path: Some(abs_path),
                message: err.to_string(),
            },
        }),
    }
}

fn probe_dir_writable(label: &str, target_dir: &Path) -> WritePermissionCheck {
    let mut probed_dir = target_dir.to_path_buf();
    if probed_dir.as_os_str().is_empty() {
        probed_dir = PathBuf::from(".");
    }

    // If the target path exists as a non-directory (e.g. a file), it cannot hold files.
    if probed_dir.exists() && !probed_dir.is_dir() {
        return WritePermissionCheck {
            label: label.to_string(),
            target_dir: target_dir.to_path_buf(),
            probed_dir,
            writable: false,
            detail: Some("path exists and is not a directory".to_string()),
        };
    }

    // Walk up to the nearest existing ancestor without creating directories unnecessarily.
    while !probed_dir.exists() {
        match probed_dir.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => {
                probed_dir = parent.to_path_buf();
            }
            _ => {
                probed_dir = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                break;
            }
        }
    }

    if !probed_dir.is_dir() {
        return WritePermissionCheck {
            label: label.to_string(),
            target_dir: target_dir.to_path_buf(),
            probed_dir,
            writable: false,
            detail: Some("ancestor path is not a directory".to_string()),
        };
    }

    let seq = WRITE_PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
    let probe_name = format!(".ffbach.doctor.{}.{seq}.tmp", std::process::id());
    let probe_path = probed_dir.join(probe_name);

    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe_path)
    {
        Ok(file) => {
            drop(file);
            let remove_err = fs::remove_file(&probe_path).err();
            WritePermissionCheck {
                label: label.to_string(),
                target_dir: target_dir.to_path_buf(),
                probed_dir,
                writable: true,
                detail: remove_err.map(|e| format!("cleanup warning: {e}")),
            }
        }
        Err(err) => WritePermissionCheck {
            label: label.to_string(),
            target_dir: target_dir.to_path_buf(),
            probed_dir,
            writable: false,
            detail: Some(err.to_string()),
        },
    }
}

#[cfg(test)]
mod tests {
    use serde::de::DeserializeOwned;
    use tempfile::tempdir;

    use super::*;

    fn assert_boundary_contract<T>()
    where
        T: 'static + Clone + Send + Sync + Serialize + DeserializeOwned,
    {
    }

    #[tokio::test]
    async fn doctor_contracts_and_missing_binaries_without_ffmpeg() {
        assert_boundary_contract::<DoctorOptions>();
        assert_boundary_contract::<EnvOverride>();
        assert_boundary_contract::<BinaryCheck>();
        assert_boundary_contract::<CacheCheck>();
        assert_boundary_contract::<PresetsCheck>();
        assert_boundary_contract::<WritePermissionCheck>();
        assert_boundary_contract::<DoctorReport>();

        let dir = tempdir().unwrap();
        let work_dir = dir.path().join("work");
        fs::create_dir_all(&work_dir).unwrap();

        let missing_opts = DoctorOptions {
            ffmpeg_binary: dir.path().join("definitely-missing-ffmpeg"),
            ffprobe_binary: dir.path().join("definitely-missing-ffprobe"),
            cache_path: dir.path().join("cache").join("caps.json"),
            presets_path: dir.path().join("no-presets.toml"),
            work_dir: work_dir.clone(),
        };
        let missing = run_doctor_with_options(missing_opts, CancellationToken::new())
            .await
            .expect("doctor reports missing binaries in report");
        assert!(missing.has_fatal_errors());
        assert!(matches!(
            missing.ffmpeg.status,
            BinaryStatus::Missing { .. }
        ));
        assert!(matches!(
            missing.ffprobe.status,
            BinaryStatus::Missing { .. }
        ));
        assert_eq!(missing.capability_cache.status, CacheStatus::Skipped);
        assert!(missing.capabilities.is_none());
        assert_eq!(
            missing.presets.status,
            PresetsStatus::NotFound { builtin_count: 4 }
        );
        assert_eq!(missing.write_permissions.len(), 3);
        assert!(missing.write_permissions.iter().all(|p| p.writable));
        assert!(
            missing
                .warnings()
                .iter()
                .any(|w| w.contains("ffprobe is unavailable"))
        );
        assert!(
            fs::read_dir(&work_dir).unwrap().next().is_none(),
            "doctor probe must leave no .tmp files"
        );
        assert_eq!(missing.version, env!("CARGO_PKG_VERSION"));
        assert_eq!(missing.os, env::consts::OS);
        assert_eq!(missing.arch, env::consts::ARCH);
    }

    #[test]
    fn doctor_report_deserializes_legacy_json_with_default_metadata() {
        let legacy: DoctorReport = serde_json::from_value(serde_json::json!({
            "ffmpeg": { "name": "ffmpeg", "status": { "Missing": { "configured": "ffmpeg" } } },
            "ffprobe": { "name": "ffprobe", "status": { "Missing": { "configured": "ffprobe" } } },
            "capability_cache": { "path": "/cache/caps.json", "status": "Skipped" },
            "capabilities": null,
            "logical_cores": 4,
            "presets": { "path": "/cfg/presets.toml", "status": { "NotFound": { "builtin_count": 4 } } },
            "write_permissions": []
        }))
        .expect("legacy DoctorReport JSON must deserialize");
        assert_eq!(legacy.version, env!("CARGO_PKG_VERSION"));
        assert_eq!(legacy.os, env::consts::OS);
        assert_eq!(legacy.arch, env::consts::ARCH);
        assert!(legacy.env_overrides.is_empty());
    }

    #[test]
    fn doctor_warnings_cover_missing_flac_alac_and_aac() {
        let base_report = |caps: FfmpegCapabilities| DoctorReport {
            version: default_doctor_version(),
            os: default_doctor_os(),
            arch: default_doctor_arch(),
            env_overrides: Vec::new(),
            ffmpeg: BinaryCheck {
                name: "ffmpeg".to_string(),
                status: BinaryStatus::Available {
                    path: PathBuf::from("/usr/bin/ffmpeg"),
                    version: "7.1".to_string(),
                },
            },
            ffprobe: BinaryCheck {
                name: "ffprobe".to_string(),
                status: BinaryStatus::Available {
                    path: PathBuf::from("/usr/bin/ffprobe"),
                    version: "7.1".to_string(),
                },
            },
            capability_cache: CacheCheck {
                path: PathBuf::from("/cache/caps.json"),
                status: CacheStatus::Hit,
            },
            capabilities: Some(caps),
            logical_cores: 8,
            presets: PresetsCheck {
                path: PathBuf::from("/cfg/presets.toml"),
                status: PresetsStatus::NotFound { builtin_count: 4 },
            },
            write_permissions: Vec::new(),
        };

        // Missing flac, alac, and native aac (without libfdk_aac) must emit all three warnings.
        let missing_builtins = base_report(FfmpegCapabilities {
            version: "7.1".to_string(),
            libfdk_aac: false,
            libopus: true,
            libmp3lame: true,
            flac: false,
            alac: false,
            aac: false,
            libsoxr: true,
            loudnorm: true,
        });
        let warnings = missing_builtins.warnings();
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("flac encoder is unavailable")),
            "expected missing flac warning, got: {warnings:?}"
        );
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("alac encoder is unavailable")),
            "expected missing alac warning, got: {warnings:?}"
        );
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("aac encoder is unavailable")),
            "expected missing aac warning, got: {warnings:?}"
        );
        assert_eq!(warnings.len(), 3);

        // Missing native aac with libfdk_aac present still encodes m4a/aac/portable -> no aac warning.
        let fdk_only = base_report(FfmpegCapabilities {
            version: "7.1".to_string(),
            libfdk_aac: true,
            libopus: true,
            libmp3lame: true,
            flac: true,
            alac: true,
            aac: false,
            libsoxr: true,
            loudnorm: true,
        });
        assert!(
            fdk_only.warnings().is_empty(),
            "expected no warnings when libfdk_aac satisfies AAC, got: {:?}",
            fdk_only.warnings()
        );
    }
}
