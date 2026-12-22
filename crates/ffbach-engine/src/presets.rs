//! OS-specific `presets.toml` path resolution and blocking-isolated loading (`spawn_blocking`).

use std::env;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::PathBuf;

use ffbach_core::{PresetCatalog, PresetError, STARTER_PRESETS_TOML};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio_util::sync::CancellationToken;

/// Optional environment variable overriding the default `presets.toml` path.
pub const PRESETS_PATH_ENV: &str = "FFBACH_PRESETS_PATH";

const CONFIG_DIR_NAME: &str = "ffbach";
const PRESETS_FILE_NAME: &str = "presets.toml";

/// Result of loading the effective [`PresetCatalog`] (built-ins + optional user `presets.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadedPresetCatalog {
    /// Resolved `presets.toml` path that was checked.
    pub path: PathBuf,
    /// `true` when `presets.toml` existed on disk and was parsed successfully.
    pub file_loaded: bool,
    /// Combined catalog of built-in and optional user presets.
    pub catalog: PresetCatalog,
}

/// Errors returned while loading user `presets.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PresetLoadError {
    #[error("failed to read presets file {path:?}: {message}")]
    Io { path: PathBuf, message: String },
    #[error("invalid presets file {path:?}: {source}")]
    Invalid {
        path: PathBuf,
        #[source]
        source: PresetError,
    },
    #[error("loading presets was cancelled")]
    Cancelled,
}

/// Returns the default OS `presets.toml` path:
/// - `FFBACH_PRESETS_PATH` when set and non-empty
/// - Windows: `%APPDATA%\ffbach\presets.toml`
/// - Linux: `$XDG_CONFIG_HOME/ffbach/presets.toml` or `~/.config/ffbach/presets.toml`
pub fn default_presets_path() -> PathBuf {
    if let Some(override_path) = env::var_os(PRESETS_PATH_ENV)
        && !override_path.is_empty()
    {
        return PathBuf::from(override_path);
    }

    default_presets_config_dir()
        .join(CONFIG_DIR_NAME)
        .join(PRESETS_FILE_NAME)
}

fn default_presets_config_dir() -> PathBuf {
    #[cfg(windows)]
    {
        dirs::config_dir()
            .or_else(|| {
                env::var_os("APPDATA")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            })
            .unwrap_or_else(|| PathBuf::from("."))
    }

    #[cfg(not(windows))]
    {
        dirs::config_dir()
            .or_else(|| dirs::home_dir().map(|home| home.join(".config")))
            .unwrap_or_else(|| PathBuf::from("."))
    }
}

/// Loads the built-in presets overlaid with the default OS `presets.toml` (when present) on
/// `tokio::task::spawn_blocking`.
pub async fn load_preset_catalog(
    cancel: CancellationToken,
) -> Result<LoadedPresetCatalog, PresetLoadError> {
    load_preset_catalog_from_path(default_presets_path(), cancel).await
}

/// Loads the built-in presets overlaid with an explicit `presets.toml` path (when present) on
/// `tokio::task::spawn_blocking`.
pub async fn load_preset_catalog_from_path(
    path: PathBuf,
    cancel: CancellationToken,
) -> Result<LoadedPresetCatalog, PresetLoadError> {
    if cancel.is_cancelled() {
        return Err(PresetLoadError::Cancelled);
    }

    let read_path = path.clone();
    let result = tokio::task::spawn_blocking(move || load_presets_blocking(read_path))
        .await
        .map_err(|err| PresetLoadError::Io {
            path,
            message: format!("blocking presets loader task failed: {err}"),
        })?;

    if cancel.is_cancelled() {
        return Err(PresetLoadError::Cancelled);
    }

    result
}

fn load_presets_blocking(path: PathBuf) -> Result<LoadedPresetCatalog, PresetLoadError> {
    let raw = match fs::read_to_string(&path) {
        Ok(content) => content,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            return Ok(LoadedPresetCatalog {
                path,
                file_loaded: false,
                catalog: PresetCatalog::built_in(),
            });
        }
        Err(err) => {
            return Err(PresetLoadError::Io {
                path,
                message: err.to_string(),
            });
        }
    };

    let catalog = PresetCatalog::from_toml(&raw).map_err(|source| PresetLoadError::Invalid {
        path: path.clone(),
        source,
    })?;

    Ok(LoadedPresetCatalog {
        path,
        file_loaded: true,
        catalog,
    })
}

/// Errors returned while scaffolding a starter `presets.toml` via `ffbach presets --init`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PresetInitError {
    #[error("presets file already exists at {path:?}; refusing to overwrite")]
    AlreadyExists { path: PathBuf },
    #[error("failed to create presets file {path:?}: {message}")]
    Io { path: PathBuf, message: String },
    #[error("initializing presets file was cancelled")]
    Cancelled,
}

/// Scaffolds the commented starter `presets.toml` at [`default_presets_path`] on
/// `tokio::task::spawn_blocking`, never overwriting an existing file.
pub async fn init_presets_file(cancel: CancellationToken) -> Result<PathBuf, PresetInitError> {
    init_presets_file_at(default_presets_path(), STARTER_PRESETS_TOML, cancel).await
}

/// Scaffolds a `presets.toml` file with `content` at an explicit `path` on
/// `tokio::task::spawn_blocking`, creating parent directories as needed and failing with
/// [`PresetInitError::AlreadyExists`] if the target path already exists.
pub async fn init_presets_file_at(
    path: PathBuf,
    content: &str,
    cancel: CancellationToken,
) -> Result<PathBuf, PresetInitError> {
    if cancel.is_cancelled() {
        return Err(PresetInitError::Cancelled);
    }

    let write_path = path.clone();
    let payload = content.to_string();
    let result = tokio::task::spawn_blocking(move || init_presets_blocking(write_path, &payload))
        .await
        .map_err(|err| PresetInitError::Io {
            path,
            message: format!("blocking presets init task failed: {err}"),
        })?;

    if cancel.is_cancelled() {
        return Err(PresetInitError::Cancelled);
    }

    result
}

fn init_presets_blocking(path: PathBuf, content: &str) -> Result<PathBuf, PresetInitError> {
    if path.exists() {
        return Err(PresetInitError::AlreadyExists { path });
    }

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| PresetInitError::Io {
            path: path.clone(),
            message: err.to_string(),
        })?;
    }

    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(|err| {
            if err.kind() == ErrorKind::AlreadyExists {
                PresetInitError::AlreadyExists { path: path.clone() }
            } else {
                PresetInitError::Io {
                    path: path.clone(),
                    message: err.to_string(),
                }
            }
        })?;

    file.write_all(content.as_bytes()).map_err(|err| {
        let _ = fs::remove_file(&path);
        PresetInitError::Io {
            path: path.clone(),
            message: err.to_string(),
        }
    })?;
    file.flush().map_err(|err| {
        let _ = fs::remove_file(&path);
        PresetInitError::Io {
            path: path.clone(),
            message: err.to_string(),
        }
    })?;

    Ok(path)
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[tokio::test]
    async fn missing_valid_and_invalid_presets_toml() {
        let dir = tempdir().unwrap();

        // 1. Missing file -> built-in catalog, file_loaded == false.
        let missing = dir.path().join("presets.toml");
        let loaded_missing =
            load_preset_catalog_from_path(missing.clone(), CancellationToken::new())
                .await
                .expect("missing presets.toml should succeed with built-ins");
        assert_eq!(loaded_missing.path, missing);
        assert!(!loaded_missing.file_loaded);
        assert!(loaded_missing.catalog.user_preset_names().is_empty());
        assert!(loaded_missing.catalog.get("asr").is_some());

        // 2. Valid user presets.toml -> built-ins + custom preset.
        let valid_path = dir.path().join("valid-presets.toml");
        fs::write(
            &valid_path,
            r#"
[speech_fast]
format = "opus"
channels = "mono"
bitrate = 48
highpass = 90
strip_cover = true
"#,
        )
        .unwrap();
        let loaded_valid =
            load_preset_catalog_from_path(valid_path.clone(), CancellationToken::new())
                .await
                .expect("valid presets.toml should load");
        assert!(loaded_valid.file_loaded);
        assert_eq!(
            loaded_valid.catalog.user_preset_names(),
            vec!["speech_fast"]
        );
        assert!(loaded_valid.catalog.get("speech_fast").is_some());

        // 3. Invalid presets.toml -> PresetLoadError::Invalid.
        let invalid_path = dir.path().join("invalid-presets.toml");
        fs::write(&invalid_path, "[broken]\nformat = \"wav\"\nbitrate = 128\n").unwrap();
        let err = load_preset_catalog_from_path(invalid_path, CancellationToken::new())
            .await
            .unwrap_err();
        assert!(matches!(err, PresetLoadError::Invalid { .. }));
    }

    #[tokio::test]
    async fn init_presets_file_creates_once_and_refuses_overwrite() {
        let dir = tempdir().unwrap();
        let target = dir
            .path()
            .join("nested")
            .join("config")
            .join("presets.toml");

        let created = init_presets_file_at(
            target.clone(),
            STARTER_PRESETS_TOML,
            CancellationToken::new(),
        )
        .await
        .expect("initial scaffold should succeed");
        assert_eq!(created, target);
        assert!(target.exists());

        // The scaffolded file must load cleanly with zero errors.
        let loaded = load_preset_catalog_from_path(target.clone(), CancellationToken::new())
            .await
            .expect("scaffolded presets.toml should load cleanly");
        assert!(loaded.file_loaded);
        assert!(loaded.catalog.user_preset_names().is_empty());

        // Modify the file and verify a second `--init` refuses to overwrite it.
        let custom_content = "# user edits must survive\n[custom]\nformat = \"wav\"\n";
        fs::write(&target, custom_content).unwrap();

        let err = init_presets_file_at(
            target.clone(),
            STARTER_PRESETS_TOML,
            CancellationToken::new(),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, PresetInitError::AlreadyExists { .. }));
        assert_eq!(fs::read_to_string(&target).unwrap(), custom_content);
    }
}
