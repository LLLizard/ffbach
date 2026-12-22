//! Local input file, directory, safe glob, and `stdin` discovery executed on
//! `tokio::task::spawn_blocking`.
//!
//! Accepts explicit file paths (including non-standard or video containers), literal paths
//! containing glob metacharacters (`Path::exists()` checked before expanding `[...]`), internal
//! cross-platform glob patterns, non-recursive or recursive (`-R`) directory trees with canonical
//! `--out-dir` exclusion, and newline-separated path lists from `stdin` (`-`).

use std::cell::Cell;
use std::collections::HashSet;
use std::fs;
use std::io::{self, BufRead};
use std::path::{Component, Path, PathBuf};

use ffbach_core::{
    CaseSensitivity, is_ffbach_temp_path, is_path_within, is_scannable_media_path,
    is_scannable_video_path, normalize_path_key, paths_equivalent,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use walkdir::WalkDir;

/// Options controlling local input discovery.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DiscoveryOptions {
    /// Scan directories recursively (`-R/--recursive`) and populate `relative_subdir`.
    pub recursive: bool,
    /// Include recognized video containers (`.mp4`, `.mkv`, `.mov`, `.webm`) in directory scans.
    pub include_video: bool,
    /// Output directory whose canonicalized path is always auto-excluded from input scanning.
    pub out_dir: Option<PathBuf>,
    /// When `true` and `inputs` is empty, default to scanning the current directory (`.`).
    /// Set to `false` when inputs were read from `stdin` (`-`) so empty `stdin` never falls back to `.`.
    pub default_to_cwd_if_empty: bool,
}

/// A discovered local input file together with its optional relative subdirectory under a
/// recursively scanned root (used to replicate directory hierarchy inside `--out-dir`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredInput {
    pub path: PathBuf,
    pub relative_subdir: Option<PathBuf>,
}

/// Summary statistics collected during local input discovery to power actionable empty-scan hints.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DiscoveryStats {
    /// Number of non-excluded subdirectories encountered while `recursive == false`.
    pub skipped_subdirs: usize,
    /// Number of recognized video container files skipped while `include_video == false`.
    pub skipped_video_files: usize,
    /// Sorted, deduplicated lowercase extensions of skipped video containers (e.g. `["mkv", "mp4"]`).
    pub skipped_video_extensions: Vec<String>,
    /// `true` if at least one candidate directory or file was skipped because it matched `--out-dir`.
    pub excluded_out_dir: bool,
}

impl DiscoveryStats {
    fn record_skipped_video(&mut self, path: &Path) {
        self.skipped_video_files += 1;
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            let lower = ext.to_ascii_lowercase();
            if let Err(idx) = self.skipped_video_extensions.binary_search(&lower) {
                self.skipped_video_extensions.insert(idx, lower);
            }
        }
    }
}

/// Combined result of [`discover_inputs_with_report`]: discovered files plus scan statistics.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DiscoveryReport {
    pub inputs: Vec<DiscoveredInput>,
    pub stats: DiscoveryStats,
}

/// Errors returned while discovering local input files.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DiscoveryError {
    #[error("input path does not exist: {}", path.display())]
    NotFound { path: PathBuf },
    #[error("invalid glob pattern '{pattern}': {message}")]
    InvalidGlob { pattern: String, message: String },
    #[error("I/O error while reading {}: {message}", path.display())]
    Io { path: PathBuf, message: String },
}

/// Parses newline-separated input paths from `reader` (used for `stdin` via `-`).
///
/// Handles LF and CRLF line endings, strips a leading UTF-8 BOM on the first line if present,
/// skips empty or whitespace-only lines, and preserves spaces and brackets inside filenames.
pub fn parse_stdin_paths(reader: impl BufRead) -> io::Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let mut line = line_res?;
        if idx == 0
            && let Some(stripped) = line.strip_prefix('\u{feff}')
        {
            line = stripped.to_string();
        }
        if line.trim().is_empty() {
            continue;
        }
        paths.push(PathBuf::from(line));
    }
    Ok(paths)
}

/// Discovers local media input files and collects scan statistics on
/// `tokio::task::spawn_blocking`.
///
/// - Checks `Path::exists()` on each raw input before interpreting characters such as `[...]` as
///   glob syntax.
/// - Directory scans include recognized audio files by default and also recognized video
///   containers (`.mp4`, `.mkv`, `.mov`, `.webm`) when `options.include_video == true`.
/// - With `options.recursive == true`, traverses directories via `walkdir` (`follow_links(false)`),
///   populates `relative_subdir` for hierarchy replication, and prunes the canonicalized `out_dir`.
/// - Always excludes leftover `.ffbach.*.tmp.*` temporary files from directory scans and globs.
/// - Deduplicates physically identical source files (by canonical/normalized path) while preserving
///   deterministic first-seen order.
pub async fn discover_inputs_with_report(
    inputs: Vec<PathBuf>,
    options: DiscoveryOptions,
) -> Result<DiscoveryReport, DiscoveryError> {
    tokio::task::spawn_blocking(move || discover_inputs_blocking(&inputs, &options))
        .await
        .map_err(|err| DiscoveryError::Io {
            path: PathBuf::from("."),
            message: format!("input discovery task panicked: {err}"),
        })?
}

/// Discovers local media input files from explicit paths, directories, and glob patterns on
/// `tokio::task::spawn_blocking`.
pub async fn discover_inputs(
    inputs: Vec<PathBuf>,
    options: DiscoveryOptions,
) -> Result<Vec<DiscoveredInput>, DiscoveryError> {
    discover_inputs_with_report(inputs, options)
        .await
        .map(|report| report.inputs)
}

/// Convenience wrapper for non-recursive discovery defaulting to `.` when `inputs` is empty.
pub async fn discover_local_inputs(
    inputs: Vec<PathBuf>,
    out_dir: Option<PathBuf>,
) -> Result<Vec<PathBuf>, DiscoveryError> {
    let items = discover_inputs(
        inputs,
        DiscoveryOptions {
            recursive: false,
            include_video: false,
            out_dir,
            default_to_cwd_if_empty: true,
        },
    )
    .await?;
    Ok(items.into_iter().map(|item| item.path).collect())
}

fn discover_inputs_blocking(
    inputs: &[PathBuf],
    options: &DiscoveryOptions,
) -> Result<DiscoveryReport, DiscoveryError> {
    let default_inputs = [PathBuf::from(".")];
    let effective_inputs: &[PathBuf] = if inputs.is_empty() {
        if options.default_to_cwd_if_empty {
            &default_inputs
        } else {
            return Ok(DiscoveryReport::default());
        }
    } else {
        inputs
    };

    let case_sensitivity = CaseSensitivity::platform_default();
    let canonical_out_dir = options
        .out_dir
        .as_deref()
        .and_then(canonicalize_or_absolutize);

    let mut discovered = Vec::new();
    let mut seen_keys: HashSet<String> = HashSet::new();
    let mut stats = DiscoveryStats::default();

    for input in effective_inputs {
        // Safe glob rule: always check `Path::exists()` on the literal path before treating
        // characters such as `[...]` as a glob pattern.
        if input.exists() {
            let meta = fs::metadata(input).map_err(|err| map_fs_error(input, err))?;
            if meta.is_file() {
                push_unique(
                    &mut discovered,
                    &mut seen_keys,
                    DiscoveredInput {
                        path: input.clone(),
                        relative_subdir: None,
                    },
                    case_sensitivity,
                );
                continue;
            }
            if meta.is_dir() {
                let entries = scan_directory(
                    input,
                    options.recursive,
                    options.include_video,
                    canonical_out_dir.as_deref(),
                    case_sensitivity,
                    &mut stats,
                )?;
                for item in entries {
                    push_unique(&mut discovered, &mut seen_keys, item, case_sensitivity);
                }
                continue;
            }

            return Err(DiscoveryError::Io {
                path: input.clone(),
                message: "path is neither a regular file nor a directory".to_string(),
            });
        }

        if let Some(raw) = input.to_str() {
            if has_glob_meta(raw) {
                let matched = expand_glob_pattern(
                    raw,
                    input,
                    options.recursive,
                    options.include_video,
                    canonical_out_dir.as_deref(),
                    case_sensitivity,
                    &mut stats,
                )?;
                for item in matched {
                    push_unique(&mut discovered, &mut seen_keys, item, case_sensitivity);
                }
                continue;
            }
        } else if has_glob_meta(&input.to_string_lossy()) {
            // The `glob` crate operates on `&str` patterns and cannot expand non-UTF-8 globs;
            // surface a clear diagnostic instead of falling through to a misleading NotFound.
            return Err(DiscoveryError::InvalidGlob {
                pattern: input.to_string_lossy().into_owned(),
                message: "non-UTF-8 glob patterns are not supported; pass literal paths or a directory instead"
                    .to_string(),
            });
        }

        // Preserve non-NotFound errors (e.g. PermissionDenied) if metadata returns one.
        let err = fs::metadata(input)
            .err()
            .unwrap_or_else(|| io::Error::new(io::ErrorKind::NotFound, "not found"));
        return Err(map_fs_error(input, err));
    }

    Ok(DiscoveryReport {
        inputs: discovered,
        stats,
    })
}

fn push_unique(
    discovered: &mut Vec<DiscoveredInput>,
    seen_keys: &mut HashSet<String>,
    item: DiscoveredInput,
    case_sensitivity: CaseSensitivity,
) {
    let key_path = canonicalize_or_absolutize(&item.path).unwrap_or_else(|| item.path.clone());
    let key = normalize_path_key(&key_path, case_sensitivity);
    if seen_keys.insert(key) {
        discovered.push(item);
    }
}

fn has_glob_meta(raw: &str) -> bool {
    raw.contains('*') || raw.contains('?') || raw.contains('[')
}

fn literal_glob_base_dir(pattern: &Path) -> PathBuf {
    let mut base = PathBuf::new();
    for comp in pattern.components() {
        let seg = comp.as_os_str().to_string_lossy();
        if has_glob_meta(&seg) {
            break;
        }
        base.push(comp.as_os_str());
    }
    if base.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        base
    }
}

fn expand_glob_pattern(
    raw: &str,
    raw_path: &Path,
    recursive: bool,
    include_video: bool,
    canonical_out_dir: Option<&Path>,
    case_sensitivity: CaseSensitivity,
    stats: &mut DiscoveryStats,
) -> Result<Vec<DiscoveredInput>, DiscoveryError> {
    let match_options = glob::MatchOptions {
        case_sensitive: case_sensitivity == CaseSensitivity::Sensitive,
        require_literal_separator: true,
        require_literal_leading_dot: false,
    };

    let paths_iter =
        glob::glob_with(raw, match_options).map_err(|err| DiscoveryError::InvalidGlob {
            pattern: raw.to_string(),
            message: err.msg.to_string(),
        })?;

    let mut matched_paths = Vec::new();
    for entry_res in paths_iter {
        let matched = entry_res.map_err(|err| DiscoveryError::Io {
            path: err.path().to_path_buf(),
            message: err.error().to_string(),
        })?;
        matched_paths.push(matched);
    }

    matched_paths.sort_by(|a, b| a.to_string_lossy().cmp(&b.to_string_lossy()));

    let glob_base = literal_glob_base_dir(raw_path);
    let glob_base_canon = canonicalize_or_absolutize(&glob_base);
    let glob_base_strictly_inside_out = match (&glob_base_canon, canonical_out_dir) {
        (Some(base_c), Some(out_c)) => {
            is_path_within(base_c, out_c, case_sensitivity)
                && !paths_equivalent(base_c, out_c, case_sensitivity)
        }
        _ => false,
    };

    let mut results = Vec::new();
    for matched in matched_paths {
        if is_ffbach_temp_path(&matched) {
            continue;
        }

        let Ok(meta) = fs::metadata(&matched) else {
            // Skip broken symlinks or entries that vanished during scan.
            continue;
        };

        if let Some(out_canon) = canonical_out_dir
            && let Some(matched_canon) = canonicalize_or_absolutize(&matched)
        {
            if paths_equivalent(&matched_canon, out_canon, case_sensitivity) {
                stats.excluded_out_dir = true;
                continue;
            }
            if !glob_base_strictly_inside_out
                && is_path_within(&matched_canon, out_canon, case_sensitivity)
            {
                stats.excluded_out_dir = true;
                continue;
            }
        }

        if meta.is_file() {
            let relative_subdir = if recursive {
                compute_relative_subdir(&matched, &glob_base, glob_base_canon.as_deref())
            } else {
                None
            };
            results.push(DiscoveredInput {
                path: matched,
                relative_subdir,
            });
        } else if meta.is_dir() {
            let entries = scan_directory(
                &matched,
                recursive,
                include_video,
                canonical_out_dir,
                case_sensitivity,
                stats,
            )?;
            results.extend(entries);
        }
    }

    Ok(results)
}

fn scan_directory(
    dir: &Path,
    recursive: bool,
    include_video: bool,
    canonical_out_dir: Option<&Path>,
    case_sensitivity: CaseSensitivity,
    stats: &mut DiscoveryStats,
) -> Result<Vec<DiscoveredInput>, DiscoveryError> {
    let root_canon = canonicalize_or_absolutize(dir);

    // The canonicalized output directory itself is always excluded from input scanning.
    if let (Some(rc), Some(oc)) = (&root_canon, canonical_out_dir)
        && paths_equivalent(rc, oc, case_sensitivity)
    {
        stats.excluded_out_dir = true;
        return Ok(Vec::new());
    }

    let root_strictly_inside_out = match (&root_canon, canonical_out_dir) {
        (Some(rc), Some(oc)) => is_path_within(rc, oc, case_sensitivity),
        _ => false,
    };

    if !recursive {
        let read_dir = fs::read_dir(dir).map_err(|err| map_fs_error(dir, err))?;
        let mut dir_files = Vec::new();
        for entry_res in read_dir {
            let entry = entry_res.map_err(|err| map_fs_error(dir, err))?;
            let path = entry.path();

            // Follow symlinks to check regular files/dirs; skip broken symlinks.
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };

            if meta.is_dir() {
                let is_excluded_dir = if let Some(out_canon) = canonical_out_dir
                    && let Some(entry_canon) = canonicalize_or_absolutize(&path)
                {
                    paths_equivalent(&entry_canon, out_canon, case_sensitivity)
                        || (!root_strictly_inside_out
                            && is_path_within(&entry_canon, out_canon, case_sensitivity))
                } else {
                    false
                };
                if is_excluded_dir {
                    stats.excluded_out_dir = true;
                } else {
                    stats.skipped_subdirs += 1;
                }
                continue;
            }

            if !meta.is_file() {
                continue;
            }

            if !root_strictly_inside_out
                && let Some(out_canon) = canonical_out_dir
                && let Some(entry_canon) = canonicalize_or_absolutize(&path)
                && is_path_within(&entry_canon, out_canon, case_sensitivity)
            {
                stats.excluded_out_dir = true;
                continue;
            }

            if is_scannable_media_path(&path, include_video) {
                dir_files.push(DiscoveredInput {
                    path,
                    relative_subdir: None,
                });
            } else if !include_video && is_scannable_video_path(&path) {
                stats.record_skipped_video(&path);
            }
        }

        dir_files.sort_by(|a, b| a.path.to_string_lossy().cmp(&b.path.to_string_lossy()));
        return Ok(dir_files);
    }

    let mut results = Vec::new();
    let excluded_in_walk = Cell::new(false);
    let walker = WalkDir::new(dir)
        .follow_links(false)
        .sort_by(|a, b| {
            a.file_name()
                .to_string_lossy()
                .cmp(&b.file_name().to_string_lossy())
        })
        .into_iter()
        .filter_entry(|entry| {
            if entry.depth() == 0 {
                return true;
            }
            if entry.file_type().is_dir()
                && let Some(out_canon) = canonical_out_dir
                && let Some(entry_canon) = canonicalize_or_absolutize(entry.path())
            {
                if paths_equivalent(&entry_canon, out_canon, case_sensitivity) {
                    excluded_in_walk.set(true);
                    return false;
                }
                if !root_strictly_inside_out
                    && is_path_within(&entry_canon, out_canon, case_sensitivity)
                {
                    excluded_in_walk.set(true);
                    return false;
                }
            }
            true
        });

    for entry_res in walker {
        let entry = entry_res.map_err(|err| {
            let path = err
                .path()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| dir.to_path_buf());
            let message = err
                .io_error()
                .map(ToString::to_string)
                .unwrap_or_else(|| err.to_string());
            DiscoveryError::Io { path, message }
        })?;

        if entry.depth() == 0 || entry.file_type().is_dir() {
            continue;
        }

        let path = entry.path();
        let is_file = if entry.file_type().is_symlink() {
            fs::metadata(path).map(|m| m.is_file()).unwrap_or(false)
        } else {
            entry.file_type().is_file()
        };
        if !is_file {
            continue;
        }

        if !root_strictly_inside_out
            && let Some(out_canon) = canonical_out_dir
            && let Some(entry_canon) = canonicalize_or_absolutize(path)
            && is_path_within(&entry_canon, out_canon, case_sensitivity)
        {
            stats.excluded_out_dir = true;
            continue;
        }

        if is_scannable_media_path(path, include_video) {
            let relative_subdir = compute_relative_subdir(path, dir, root_canon.as_deref());
            results.push(DiscoveredInput {
                path: entry.into_path(),
                relative_subdir,
            });
        } else if !include_video && is_scannable_video_path(path) {
            stats.record_skipped_video(path);
        }
    }

    if excluded_in_walk.get() {
        stats.excluded_out_dir = true;
    }

    Ok(results)
}

fn compute_relative_subdir(
    file_path: &Path,
    base_dir: &Path,
    base_canon: Option<&Path>,
) -> Option<PathBuf> {
    let rel = if base_dir == Path::new(".") {
        file_path.strip_prefix(".").unwrap_or(file_path)
    } else if let Ok(stripped) = file_path.strip_prefix(base_dir) {
        stripped
    } else if let (Some(fc), Some(bc)) = (canonicalize_or_absolutize(file_path), base_canon)
        && let Ok(stripped) = fc.strip_prefix(bc)
    {
        return extract_parent_subdir(stripped);
    } else {
        return None;
    };

    extract_parent_subdir(rel)
}

fn extract_parent_subdir(rel_file: &Path) -> Option<PathBuf> {
    let parent = rel_file.parent()?;
    if parent.as_os_str().is_empty() || parent == Path::new(".") {
        return None;
    }
    // Only return clean relative subdirectories (never absolute or escaping `..`).
    if parent.components().any(|c| {
        matches!(
            c,
            Component::Prefix(_) | Component::RootDir | Component::ParentDir
        )
    }) {
        return None;
    }
    Some(parent.to_path_buf())
}

/// Resolves `path` to a canonical path when it exists, or canonicalizes its longest existing
/// ancestor and appends the remaining suffix components when it does not exist yet.
fn canonicalize_or_absolutize(path: &Path) -> Option<PathBuf> {
    if let Ok(canon) = fs::canonicalize(path) {
        return Some(canon);
    }

    let abs = std::path::absolute(path).ok()?;
    let mut existing = abs.as_path();
    let mut tail = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            return Some(abs);
        };
        tail.push(name.to_os_string());
        let Some(parent) = existing.parent() else {
            return Some(abs);
        };
        existing = parent;
    }

    let mut resolved = fs::canonicalize(existing).unwrap_or_else(|_| existing.to_path_buf());
    for part in tail.into_iter().rev() {
        resolved.push(part);
    }
    Some(resolved)
}

fn map_fs_error(path: &Path, err: io::Error) -> DiscoveryError {
    if err.kind() == io::ErrorKind::NotFound {
        DiscoveryError::NotFound {
            path: path.to_path_buf(),
        }
    } else {
        DiscoveryError::Io {
            path: path.to_path_buf(),
            message: err.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use tempfile::TempDir;

    use super::*;

    #[tokio::test]
    async fn discover_local_inputs_files_dirs_and_temp_exclusion() {
        let temp = TempDir::new().expect("create temp dir");
        let root = temp.path();

        let wav_b = root.join("b_track.wav");
        let flac_a = root.join("a_track.flac");
        let temp_leftover = root.join(".ffbach.stale.123.1.tmp.wav");
        let notes = root.join("readme.txt");
        let video_mp4 = root.join("clip.mp4");
        let nested_dir = root.join("nested");
        let nested_wav = nested_dir.join("deep.wav");

        fs::create_dir_all(&nested_dir).unwrap();
        for file in [
            &wav_b,
            &flac_a,
            &temp_leftover,
            &notes,
            &video_mp4,
            &nested_wav,
        ] {
            fs::write(file, b"stub").unwrap();
        }

        // Directory scan picks recognized audio files only, sorted, non-recursive, no temp files.
        let dir_only = discover_local_inputs(vec![root.to_path_buf()], None)
            .await
            .expect("directory discovery must succeed");
        assert_eq!(dir_only, vec![flac_a.clone(), wav_b.clone()]);

        // Explicit file inputs are accepted even for non-audio-list containers such as `.mp4`.
        let explicit = discover_local_inputs(vec![video_mp4.clone(), wav_b.clone()], None)
            .await
            .expect("explicit file discovery must succeed");
        assert_eq!(explicit, vec![video_mp4, wav_b]);

        // Missing path produces DiscoveryError::NotFound.
        let missing = root.join("does_not_exist.wav");
        let err = discover_local_inputs(vec![missing.clone()], None)
            .await
            .expect_err("missing path must fail");
        assert_eq!(err, DiscoveryError::NotFound { path: missing });
    }

    #[tokio::test]
    async fn discover_safe_glob_checks_exists_before_brackets() {
        let temp = TempDir::new().expect("create temp dir");
        let root = temp.path();

        let literal_bracket_file = root.join("Track [Live] (2024).wav");
        let unclosed_bracket_file = root.join("Song [Unclosed.wav");
        let bracket_dir = root.join("Album [FLAC]");
        let in_bracket_dir = bracket_dir.join("01.flac");
        let other_wav = root.join("plain.wav");
        let stale_tmp = root.join(".ffbach.stale.42.1.tmp.wav");
        let nested = root.join("sub");
        let nested_wav = nested.join("deep.wav");

        fs::create_dir_all(&bracket_dir).unwrap();
        fs::create_dir_all(&nested).unwrap();
        for f in [
            &literal_bracket_file,
            &unclosed_bracket_file,
            &in_bracket_dir,
            &other_wav,
            &stale_tmp,
            &nested_wav,
        ] {
            fs::write(f, b"stub").unwrap();
        }

        // 1. Existing files containing `[...]` (even unclosed `[`) resolve literally without globbing.
        let literal_res = discover_inputs(
            vec![literal_bracket_file.clone(), unclosed_bracket_file.clone()],
            DiscoveryOptions::default(),
        )
        .await
        .expect("literal bracket files must succeed");
        assert_eq!(
            literal_res,
            vec![
                DiscoveredInput {
                    path: literal_bracket_file.clone(),
                    relative_subdir: None,
                },
                DiscoveredInput {
                    path: unclosed_bracket_file.clone(),
                    relative_subdir: None,
                },
            ]
        );

        // 2. Existing directory containing `[...]` resolves literally as a directory scan.
        let dir_res = discover_inputs(vec![bracket_dir], DiscoveryOptions::default())
            .await
            .expect("literal bracket directory must succeed");
        assert_eq!(
            dir_res,
            vec![DiscoveredInput {
                path: in_bracket_dir,
                relative_subdir: None,
            }]
        );

        // 3. Wildcard `*.wav` expands internally and excludes `.ffbach.*.tmp.*`.
        let pattern = root.join("*.wav");
        let glob_res = discover_inputs(vec![pattern], DiscoveryOptions::default())
            .await
            .expect("glob expansion must succeed");
        let glob_paths: Vec<PathBuf> = glob_res.into_iter().map(|i| i.path).collect();
        assert_eq!(glob_paths.len(), 3);
        assert!(glob_paths.contains(&literal_bracket_file));
        assert!(glob_paths.contains(&unclosed_bracket_file));
        assert!(glob_paths.contains(&other_wav));
        assert!(!glob_paths.contains(&stale_tmp));

        // 4. Recursive `**/*.wav` with `-R` preserves `relative_subdir`.
        let rec_pattern = root.join("**").join("*.wav");
        let rec_glob = discover_inputs(
            vec![rec_pattern],
            DiscoveryOptions {
                recursive: true,
                ..DiscoveryOptions::default()
            },
        )
        .await
        .expect("recursive glob must succeed");
        let deep = rec_glob
            .iter()
            .find(|item| item.path == nested_wav)
            .expect("expected nested.wav in recursive glob");
        assert_eq!(deep.relative_subdir, Some(PathBuf::from("sub")));

        // 5. Non-existent invalid glob pattern produces DiscoveryError::InvalidGlob.
        let bad_glob = root.join("missing_[unclosed.wav");
        let err = discover_inputs(vec![bad_glob], DiscoveryOptions::default())
            .await
            .expect_err("invalid non-existent glob must fail");
        assert!(matches!(err, DiscoveryError::InvalidGlob { .. }));
    }

    #[tokio::test]
    async fn discover_recursive_replicates_subdirs_and_excludes_canonical_out_dir() {
        let temp = TempDir::new().expect("create temp dir");
        let root = temp.path();

        let top_wav = root.join("00_root.wav");
        let sub_a = root.join("disc1");
        let sub_a_deep = sub_a.join("bonus");
        let disc1_flac = sub_a.join("01_track.flac");
        let bonus_wav = sub_a_deep.join("02_bonus.wav");
        let stale_tmp = sub_a.join(".ffbach.leftover.1.2.tmp.wav");

        // Output directory inside scanned root with nested audio that must be pruned completely.
        let out_dir = root.join("out");
        let out_nested = out_dir.join("disc1");
        let out_audio = out_nested.join("already_converted.flac");

        // Sibling directory sharing the `out` prefix (`output`) must NOT be excluded!
        let sibling_output = root.join("output");
        let sibling_wav = sibling_output.join("keep_me.wav");

        for dir in [&sub_a_deep, &out_nested, &sibling_output] {
            fs::create_dir_all(dir).unwrap();
        }
        for file in [
            &top_wav,
            &disc1_flac,
            &bonus_wav,
            &stale_tmp,
            &out_audio,
            &sibling_wav,
        ] {
            fs::write(file, b"stub").unwrap();
        }

        // Pass a non-normalized `out_dir` containing `..` to verify canonicalized exclusion.
        let messy_out_dir = root.join("disc1").join("..").join("out");

        let found = discover_inputs(
            vec![root.to_path_buf(), top_wav.clone()],
            DiscoveryOptions {
                recursive: true,
                out_dir: Some(messy_out_dir),
                ..DiscoveryOptions::default()
            },
        )
        .await
        .expect("recursive discovery must succeed");

        assert_eq!(
            found,
            vec![
                DiscoveredInput {
                    path: top_wav,
                    relative_subdir: None,
                },
                DiscoveredInput {
                    path: disc1_flac,
                    relative_subdir: Some(PathBuf::from("disc1")),
                },
                DiscoveredInput {
                    path: bonus_wav,
                    relative_subdir: Some(PathBuf::from("disc1").join("bonus")),
                },
                DiscoveredInput {
                    path: sibling_wav,
                    relative_subdir: Some(PathBuf::from("output")),
                },
            ]
        );

        // Scanning `--out-dir` directly as the directory root is also excluded (returns empty).
        let direct_out = discover_inputs(
            vec![out_dir.clone()],
            DiscoveryOptions {
                recursive: true,
                out_dir: Some(out_dir),
                ..DiscoveryOptions::default()
            },
        )
        .await
        .expect("scanning out_dir directly must not fail");
        assert!(direct_out.is_empty());
    }

    #[tokio::test]
    async fn parse_stdin_paths_handles_crlf_bom_spaces_and_empty() {
        let input =
            "\u{feff}first track.wav\r\n\r\n   \nTrack [Live] (2024).flac\n\t\r\nsub/clip.mp3\r\n";
        let parsed = parse_stdin_paths(Cursor::new(input)).expect("parse stdin");
        assert_eq!(
            parsed,
            vec![
                PathBuf::from("first track.wav"),
                PathBuf::from("Track [Live] (2024).flac"),
                PathBuf::from("sub/clip.mp3"),
            ]
        );

        let empty = parse_stdin_paths(Cursor::new("  \r\n\n")).expect("parse empty stdin");
        assert!(empty.is_empty());

        // Empty inputs with `default_to_cwd_if_empty: false` must never fall back to `.`.
        let discovered = discover_inputs(empty, DiscoveryOptions::default())
            .await
            .expect("empty stdin discovery must return Ok(empty)");
        assert!(discovered.is_empty());
    }

    #[tokio::test]
    async fn discover_recognizes_m4b_oga_mka_and_include_video_opt_in() {
        let temp = TempDir::new().expect("create temp dir");
        let root = temp.path();

        let book_m4b = root.join("01_book.m4b");
        let voice_oga = root.join("02_voice.oga");
        let track_mka = root.join("03_track.mka");
        let clip_mp4 = root.join("04_clip.mp4");
        let movie_mkv = root.join("05_movie.mkv");
        let temp_mp4 = root.join(".ffbach.clip.1.1.tmp.mp4");
        let nested = root.join("lectures");
        let nested_mov = nested.join("06_lecture.mov");
        let nested_webm = nested.join("07_web.webm");
        let out_dir = root.join("out");
        let out_mp4 = out_dir.join("ignored.mp4");

        fs::create_dir_all(&nested).unwrap();
        fs::create_dir_all(&out_dir).unwrap();
        for f in [
            &book_m4b,
            &voice_oga,
            &track_mka,
            &clip_mp4,
            &movie_mkv,
            &temp_mp4,
            &nested_mov,
            &nested_webm,
            &out_mp4,
        ] {
            fs::write(f, b"stub").unwrap();
        }

        // Default non-recursive scan includes .m4b/.oga/.mka and excludes video containers.
        let audio_only = discover_inputs_with_report(
            vec![root.to_path_buf()],
            DiscoveryOptions {
                out_dir: Some(out_dir.clone()),
                ..DiscoveryOptions::default()
            },
        )
        .await
        .expect("default audio-only scan must succeed");
        assert_eq!(
            audio_only.inputs,
            vec![
                DiscoveredInput {
                    path: book_m4b.clone(),
                    relative_subdir: None,
                },
                DiscoveredInput {
                    path: voice_oga.clone(),
                    relative_subdir: None,
                },
                DiscoveredInput {
                    path: track_mka.clone(),
                    relative_subdir: None,
                },
            ]
        );
        assert_eq!(audio_only.stats.skipped_subdirs, 1);
        assert_eq!(audio_only.stats.skipped_video_files, 2);
        assert_eq!(
            audio_only.stats.skipped_video_extensions,
            vec!["mkv".to_string(), "mp4".to_string()]
        );
        assert!(audio_only.stats.excluded_out_dir);

        // Opt-in `--include-video` without `-R` adds top-level video containers (excluding `.tmp.mp4`).
        let with_video = discover_inputs_with_report(
            vec![root.to_path_buf()],
            DiscoveryOptions {
                include_video: true,
                out_dir: Some(out_dir.clone()),
                ..DiscoveryOptions::default()
            },
        )
        .await
        .expect("include-video non-recursive scan must succeed");
        let paths: Vec<PathBuf> = with_video.inputs.iter().map(|i| i.path.clone()).collect();
        assert_eq!(
            paths,
            vec![
                book_m4b.clone(),
                voice_oga.clone(),
                track_mka.clone(),
                clip_mp4.clone(),
                movie_mkv.clone(),
            ]
        );
        assert_eq!(with_video.stats.skipped_video_files, 0);
        assert!(with_video.stats.skipped_video_extensions.is_empty());

        // Opt-in `--include-video` with `-R` picks up nested `.mov`/`.webm` with `relative_subdir`
        // and still prunes `--out-dir`.
        let recursive_video = discover_inputs_with_report(
            vec![root.to_path_buf()],
            DiscoveryOptions {
                recursive: true,
                include_video: true,
                out_dir: Some(out_dir),
                ..DiscoveryOptions::default()
            },
        )
        .await
        .expect("recursive include-video scan must succeed");
        assert_eq!(recursive_video.inputs.len(), 7);
        assert!(recursive_video.inputs.contains(&DiscoveredInput {
            path: nested_mov,
            relative_subdir: Some(PathBuf::from("lectures")),
        }));
        assert!(recursive_video.inputs.contains(&DiscoveredInput {
            path: nested_webm,
            relative_subdir: Some(PathBuf::from("lectures")),
        }));
        assert!(
            !recursive_video
                .inputs
                .iter()
                .any(|item| item.path == out_mp4 || item.path == temp_mp4)
        );
    }

    #[tokio::test]
    async fn discover_report_tracks_skipped_subdirs_video_files_and_out_dir() {
        let temp = TempDir::new().expect("create temp dir");
        let root = temp.path();

        // Case 1: folder containing only `--out-dir` must NOT count it as a skipped subdir.
        let out_dir = root.join("out");
        fs::create_dir_all(&out_dir).unwrap();
        fs::write(out_dir.join("already.wav"), b"stub").unwrap();
        let only_out = discover_inputs_with_report(
            vec![root.to_path_buf()],
            DiscoveryOptions {
                out_dir: Some(out_dir.clone()),
                ..DiscoveryOptions::default()
            },
        )
        .await
        .expect("scan with only out_dir must succeed");
        assert!(only_out.inputs.is_empty());
        assert_eq!(only_out.stats.skipped_subdirs, 0);
        assert_eq!(only_out.stats.skipped_video_files, 0);
        assert!(only_out.stats.excluded_out_dir);

        // Case 2: recursive audio-only scan over nested video containers records skipped videos.
        let sub = root.join("nested");
        fs::create_dir_all(&sub).unwrap();
        fs::write(sub.join("talk.MP4"), b"stub").unwrap();
        fs::write(sub.join("screen.webm"), b"stub").unwrap();
        let rec_audio_only = discover_inputs_with_report(
            vec![root.to_path_buf()],
            DiscoveryOptions {
                recursive: true,
                out_dir: Some(out_dir),
                ..DiscoveryOptions::default()
            },
        )
        .await
        .expect("recursive audio-only scan must succeed");
        assert!(rec_audio_only.inputs.is_empty());
        assert_eq!(rec_audio_only.stats.skipped_subdirs, 0);
        assert_eq!(rec_audio_only.stats.skipped_video_files, 2);
        assert_eq!(
            rec_audio_only.stats.skipped_video_extensions,
            vec!["mp4".to_string(), "webm".to_string()]
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn discover_handles_non_utf8_paths_and_rejects_non_utf8_glob() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let dir = tempfile::TempDir::new().expect("temp dir");
        let non_utf8_file = dir.path().join(OsStr::from_bytes(b"track_\xff.wav"));
        fs::write(&non_utf8_file, b"RIFF").expect("write non-UTF-8 wav");

        // 1. Direct literal non-UTF-8 file path is discovered without silent failure.
        let direct = discover_inputs(vec![non_utf8_file.clone()], DiscoveryOptions::default())
            .await
            .expect("direct non-UTF-8 path discovery must succeed");
        assert_eq!(direct.len(), 1);
        assert_eq!(direct[0].path, non_utf8_file);

        // 2. Directory scan discovers the non-UTF-8 `.wav` file cleanly.
        let scanned = discover_inputs(vec![dir.path().to_path_buf()], DiscoveryOptions::default())
            .await
            .expect("directory scan with non-UTF-8 audio file must succeed");
        assert_eq!(scanned.len(), 1);
        assert_eq!(scanned[0].path, non_utf8_file);

        // 3. Non-UTF-8 glob pattern fails with an explicit InvalidGlob diagnostic.
        let non_utf8_glob = dir.path().join(OsStr::from_bytes(b"track_\xff*.wav"));
        let err = discover_inputs(vec![non_utf8_glob], DiscoveryOptions::default())
            .await
            .expect_err("non-UTF-8 glob pattern must return an explicit InvalidGlob error");
        assert!(
            matches!(err, DiscoveryError::InvalidGlob { ref message, .. } if message.contains("non-UTF-8")),
            "expected InvalidGlob mentioning non-UTF-8, got {err:?}"
        );
    }
}
