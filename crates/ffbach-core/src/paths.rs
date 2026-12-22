//! Pure path normalization, `.ffbach.*.tmp.*` scan exclusion, destination resolution,
//! and UTF-8-safe atomic temporary filename generation.
//!
//! All functions in this module are pure and perform no filesystem I/O.

use std::path::{Component, Path, PathBuf, Prefix, PrefixComponent};

use serde::{Deserialize, Serialize};

use crate::contracts::{IoEndpoint, TargetFormat};

/// Maximum number of Unicode scalar values (`char`s) kept in `<short_stem>` for atomic temp files
/// (`.ffbach.<short_stem>.<pid>.<job_id>.tmp.<ext>`) to preserve headroom under Windows `MAX_PATH`.
pub const MAX_TEMP_STEM_CHARS: usize = 24;

/// Audio file extensions recognized when scanning directories without explicit file paths.
pub const RECOGNIZED_AUDIO_EXTENSIONS: &[&str] = &[
    "wav", "flac", "m4a", "m4b", "aac", "mp3", "opus", "ogg", "oga", "aif", "aiff", "alac", "wma",
    "wv", "ape", "mka",
];

/// Video container extensions recognized in directory scans when `--include-video` is enabled.
pub const RECOGNIZED_VIDEO_EXTENSIONS: &[&str] = &["mp4", "mkv", "mov", "webm"];

/// Filesystem case-sensitivity policy used for pure pre-flight path comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CaseSensitivity {
    /// Paths differing only in case are treated as distinct (typical Linux filesystems).
    Sensitive,
    /// Paths differing only in case are treated as colliding (Windows NTFS/FAT).
    Insensitive,
}

impl CaseSensitivity {
    /// Returns the default case sensitivity for the current target operating system
    /// (`Insensitive` on Windows, `Sensitive` on Linux and elsewhere).
    pub const fn platform_default() -> Self {
        if cfg!(windows) {
            Self::Insensitive
        } else {
            Self::Sensitive
        }
    }
}

/// Sanitizes an arbitrary filename stem and truncates it in a UTF-8 char-safe manner to at most
/// [`MAX_TEMP_STEM_CHARS`] (`24`) characters.
///
/// Retains Unicode alphanumeric characters and `'-'`, collapses any other character sequence
/// (whitespace, dots, path separators, Windows-forbidden characters, symbols) into `'_'`, trims
/// leading/trailing `'_'`, and falls back to `"audio"` if no safe characters remain.
pub fn sanitize_temp_stem(stem: &str) -> String {
    let mut out = String::new();
    let mut char_count = 0usize;
    let mut prev_underscore = false;

    for ch in stem.chars() {
        if char_count >= MAX_TEMP_STEM_CHARS {
            break;
        }
        if ch.is_alphanumeric() || ch == '-' {
            out.push(ch);
            char_count += 1;
            prev_underscore = false;
        } else if !out.is_empty() && !prev_underscore {
            out.push('_');
            char_count += 1;
            prev_underscore = true;
        }
    }

    while out.ends_with('_') {
        out.pop();
    }

    if out.is_empty() {
        "audio".to_string()
    } else {
        out
    }
}

/// Computes the same-directory atomic temporary file path for a destination:
/// `.ffbach.<short_stem>.<pid>.<job_id>.tmp.<ext>`.
///
/// The target extension `<ext>` is placed at the end so FFmpeg automatically selects the matching
/// muxer/container format, and the generated path is always excluded by [`is_ffbach_temp_path`].
pub fn atomic_temp_path(destination: &Path, pid: u32, job_id: u64) -> PathBuf {
    let raw_stem = destination
        .file_stem()
        .map(|s| s.to_string_lossy())
        .unwrap_or_default();
    let short_stem = sanitize_temp_stem(&raw_stem);

    let ext = destination
        .extension()
        .map(|e| {
            e.to_string_lossy()
                .chars()
                .filter(char::is_ascii_alphanumeric)
                .collect::<String>()
        })
        .filter(|e| !e.is_empty())
        .unwrap_or_else(|| "out".to_string());

    let file_name = format!(".ffbach.{short_stem}.{pid}.{job_id}.tmp.{ext}");

    match destination.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(file_name),
        _ => PathBuf::from(file_name),
    }
}

/// Returns `true` if `file_name` matches the leftover temporary file pattern `.ffbach.*.tmp.*`
/// (ASCII case-insensitive on the `.ffbach.` and `.tmp.` markers).
pub fn is_ffbach_temp_filename(file_name: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    let Some(rest) = lower.strip_prefix(".ffbach.") else {
        return false;
    };
    rest.contains(".tmp.")
}

/// Returns `true` if the final component of `path` matches `.ffbach.*.tmp.*`.
pub fn is_ffbach_temp_path(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| is_ffbach_temp_filename(&name.to_string_lossy()))
}

/// Returns `true` if `path` has a recognized audio extension and is **not** a leftover
/// `.ffbach.*.tmp.*` temporary file.
pub fn is_scannable_audio_path(path: &Path) -> bool {
    if is_ffbach_temp_path(path) {
        return false;
    }
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    RECOGNIZED_AUDIO_EXTENSIONS
        .iter()
        .any(|known| ext.eq_ignore_ascii_case(known))
}

/// Returns `true` if `path` has a recognized video container extension and is **not** a leftover
/// `.ffbach.*.tmp.*` temporary file.
pub fn is_scannable_video_path(path: &Path) -> bool {
    if is_ffbach_temp_path(path) {
        return false;
    }
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    RECOGNIZED_VIDEO_EXTENSIONS
        .iter()
        .any(|known| ext.eq_ignore_ascii_case(known))
}

/// Returns `true` if `path` is scannable during directory discovery under the given
/// `include_video` policy (always excluding leftover `.ffbach.*.tmp.*` files).
pub fn is_scannable_media_path(path: &Path, include_video: bool) -> bool {
    is_scannable_audio_path(path) || (include_video && is_scannable_video_path(path))
}

/// Computes a deterministic, lexically normalized comparison key for `path` under the requested
/// [`CaseSensitivity`].
///
/// Resolves `.` and collapsible `..` segments without touching the filesystem and unifies Windows
/// verbatim prefixes (`\\?\C:\...`, `\\?\UNC\...`) with standard prefixes (`C:\...`, `\\...`).
pub fn normalize_path_key(path: &Path, case_sensitivity: CaseSensitivity) -> String {
    if path.as_os_str().is_empty() {
        return String::new();
    }

    let mut prefix: Option<String> = None;
    let mut has_root = false;
    let mut parts: Vec<String> = Vec::new();

    for comp in path.components() {
        match comp {
            Component::Prefix(p) => {
                prefix = Some(normalize_prefix(p, case_sensitivity));
            }
            Component::RootDir => {
                has_root = true;
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if let Some(last) = parts.last()
                    && last != ".."
                {
                    parts.pop();
                } else if !has_root {
                    parts.push("..".to_string());
                }
            }
            Component::Normal(seg) => {
                parts.push(fold_case(&seg.to_string_lossy(), case_sensitivity));
            }
        }
    }

    let mut key = String::new();
    if let Some(pref) = prefix {
        key.push_str(&pref);
    }
    if has_root {
        key.push('/');
    }
    if parts.is_empty() && key.is_empty() {
        key.push('.');
    } else {
        key.push_str(&parts.join("/"));
    }
    key
}

/// Computes a deterministic comparison key for an [`IoEndpoint`].
pub fn normalize_endpoint_key(endpoint: &IoEndpoint, case_sensitivity: CaseSensitivity) -> String {
    match endpoint {
        IoEndpoint::LocalPath(path) => normalize_path_key(path, case_sensitivity),
    }
}

/// Returns `true` if two local paths normalize to the same key under `case_sensitivity`.
pub fn paths_equivalent(a: &Path, b: &Path, case_sensitivity: CaseSensitivity) -> bool {
    normalize_path_key(a, case_sensitivity) == normalize_path_key(b, case_sensitivity)
}

/// Returns `true` if `path` equals `dir` or is contained inside `dir` after lexical normalization
/// under `case_sensitivity` (handling Windows verbatim prefixes and separator normalization).
pub fn is_path_within(path: &Path, dir: &Path, case_sensitivity: CaseSensitivity) -> bool {
    let p_key = normalize_path_key(path, case_sensitivity);
    let d_key = normalize_path_key(dir, case_sensitivity);
    if p_key.is_empty() || d_key.is_empty() {
        return false;
    }
    if p_key == d_key {
        return true;
    }
    if d_key == "." {
        let is_rooted = path.is_absolute()
            || path
                .components()
                .next()
                .is_some_and(|c| matches!(c, Component::Prefix(_) | Component::RootDir));
        return !is_rooted && p_key != ".." && !p_key.starts_with("../");
    }
    if d_key.ends_with('/') {
        return p_key.starts_with(&d_key);
    }
    p_key
        .strip_prefix(&d_key)
        .is_some_and(|rest| rest.starts_with('/'))
}

/// Returns `true` if two [`IoEndpoint`] values normalize to the same key under `case_sensitivity`.
pub fn endpoints_equivalent(
    a: &IoEndpoint,
    b: &IoEndpoint,
    case_sensitivity: CaseSensitivity,
) -> bool {
    normalize_endpoint_key(a, case_sensitivity) == normalize_endpoint_key(b, case_sensitivity)
}

/// Resolves the output path for a `source` file given an optional recursive `relative_subdir`,
/// `out_dir` (defaults to `./out`), target `format`, and `in_place` mode.
///
/// Any non-normal components (`..`, root, or OS drive prefixes) in `relative_subdir` are
/// stripped so the resolved output path can never escape `out_dir`.
pub fn resolve_destination_path(
    source: &Path,
    relative_subdir: Option<&Path>,
    out_dir: Option<&Path>,
    format: TargetFormat,
    in_place: bool,
) -> PathBuf {
    let ext = format.extension();
    if in_place {
        return source.with_extension(ext);
    }

    let base_out = out_dir.unwrap_or_else(|| Path::new("out"));
    let file_name = source
        .file_name()
        .map(|name| Path::new(name).with_extension(ext))
        .unwrap_or_else(|| PathBuf::from(format!("audio.{ext}")));

    let mut dest = base_out.to_path_buf();
    if let Some(rel) = relative_subdir {
        for component in rel.components() {
            if let Component::Normal(part) = component {
                dest.push(part);
            }
        }
    }
    dest.push(file_name);
    dest
}

fn fold_case(value: &str, case_sensitivity: CaseSensitivity) -> String {
    match case_sensitivity {
        CaseSensitivity::Sensitive => value.to_string(),
        CaseSensitivity::Insensitive => value.to_lowercase(),
    }
}

fn normalize_prefix(prefix: PrefixComponent<'_>, case_sensitivity: CaseSensitivity) -> String {
    let raw = match prefix.kind() {
        Prefix::VerbatimDisk(drive) | Prefix::Disk(drive) => {
            format!("{}:", (drive as char).to_ascii_uppercase())
        }
        Prefix::VerbatimUNC(server, share) | Prefix::UNC(server, share) => {
            format!("//{}/{}", server.to_string_lossy(), share.to_string_lossy())
        }
        Prefix::Verbatim(name) => name.to_string_lossy().into_owned(),
        Prefix::DeviceNS(device) => format!("//./{}", device.to_string_lossy()),
    };
    fold_case(&raw, case_sensitivity)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use serde::de::DeserializeOwned;

    use super::*;

    fn assert_boundary_contract<T>()
    where
        T: 'static + Clone + Send + Sync + Serialize + DeserializeOwned,
    {
    }

    #[test]
    fn case_sensitivity_is_owned_send_sync_serde() {
        assert_boundary_contract::<CaseSensitivity>();
        let encoded = serde_json::to_string(&CaseSensitivity::Insensitive).unwrap();
        let decoded: CaseSensitivity = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, CaseSensitivity::Insensitive);
    }

    #[test]
    fn sanitize_temp_stem_handles_utf8_limits_and_unsafe_chars() {
        assert_eq!(sanitize_temp_stem("track_01"), "track_01");
        assert_eq!(sanitize_temp_stem("  my   song..v2  "), "my_song_v2");
        assert_eq!(sanitize_temp_stem("___"), "audio");
        assert_eq!(sanitize_temp_stem("..."), "audio");
        assert_eq!(sanitize_temp_stem(""), "audio");
        assert_eq!(sanitize_temp_stem("🎵🎶🎼"), "audio");
        assert_eq!(
            sanitize_temp_stem("a:b*c?d<e>f|g\"h/i\\j"),
            "a_b_c_d_e_f_g_h_i_j"
        );

        // Long ASCII stem truncated cleanly to <= 24 chars without trailing underscore.
        let long_ascii = "a_very_long_audio_track_filename_exceeding_twenty_four";
        let short_ascii = sanitize_temp_stem(long_ascii);
        assert!(short_ascii.chars().count() <= MAX_TEMP_STEM_CHARS);
        assert_eq!(short_ascii, "a_very_long_audio_track");

        // Multi-byte UTF-8 (CJK, 3 bytes per char) truncated by char count, never panicking.
        let long_cjk = "日本語のとても長いトラック名で二十四文字を超えるファイル名";
        assert!(long_cjk.chars().count() > MAX_TEMP_STEM_CHARS);
        let short_cjk = sanitize_temp_stem(long_cjk);
        assert_eq!(short_cjk.chars().count(), MAX_TEMP_STEM_CHARS);
        assert!(short_cjk.starts_with("日本語"));

        // Mixed accented UTF-8 + emoji.
        let mixed = "café🎵résumé naïve über Straße 1234567890";
        let short_mixed = sanitize_temp_stem(mixed);
        assert!(short_mixed.chars().count() <= MAX_TEMP_STEM_CHARS);
        assert!(short_mixed.starts_with("café_résumé"));
    }

    #[test]
    fn atomic_temp_path_format_and_directory_placement() {
        let tmp = atomic_temp_path(Path::new("out/sub/My Track.v1.flac"), 4242, 7);
        assert_eq!(tmp.parent(), Some(Path::new("out/sub")));
        assert_eq!(
            tmp.file_name().unwrap().to_string_lossy(),
            ".ffbach.My_Track_v1.4242.7.tmp.flac"
        );
        assert!(is_ffbach_temp_path(&tmp));

        // Bare relative filename stays in current directory.
        let bare = atomic_temp_path(Path::new("track.wav"), 100, 1);
        assert_eq!(bare, PathBuf::from(".ffbach.track.100.1.tmp.wav"));
        assert!(is_ffbach_temp_path(&bare));

        // Extensionless destination still gets a `.tmp.<ext>` suffix excluded by scanner.
        let no_ext = atomic_temp_path(Path::new("out/noext"), 100, 2);
        assert_eq!(no_ext, PathBuf::from("out/.ffbach.noext.100.2.tmp.out"));
        assert!(is_ffbach_temp_path(&no_ext));
    }

    #[test]
    fn ffbach_temp_scan_exclusion_rules() {
        // Excluded temp patterns (even with valid audio extensions).
        for temp_path in [
            ".ffbach.track.1234.1.tmp.flac",
            "out/.ffbach.track.1234.1.tmp.wav",
            "dir/.ffbach.日本語.999.42.tmp.m4a",
            "dir/.FFBACH.Track.123.1.TMP.MP3",
            "dir/.ffbach.foo.tmp.opus",
        ] {
            let p = Path::new(temp_path);
            assert!(
                is_ffbach_temp_path(p),
                "expected temp exclusion for {temp_path}"
            );
            assert!(
                !is_scannable_audio_path(p),
                "temp file must never be scannable: {temp_path}"
            );
        }

        // Legitimate audio files must remain scannable.
        for audio_path in [
            "track.wav",
            "dir/track.tmp.wav",
            "dir/.ffbach.track.flac",
            "dir/.ffbach.tmp.flac",
            "dir/my.ffbach.track.1.1.tmp.mp3",
            "dir/TRACK.FLAC",
            "dir/podcast.opus",
        ] {
            let p = Path::new(audio_path);
            assert!(
                !is_ffbach_temp_path(p),
                "unexpected temp match for {audio_path}"
            );
            assert!(
                is_scannable_audio_path(p),
                "valid audio path must remain scannable: {audio_path}"
            );
        }

        // Non-audio extensions are not scannable.
        assert!(!is_scannable_audio_path(Path::new("notes.txt")));
        assert!(!is_scannable_audio_path(Path::new("cover.jpg")));
        assert!(!is_scannable_audio_path(Path::new("no_extension")));
    }

    #[test]
    fn scannable_audio_and_video_extensions_and_temp_exclusions() {
        for audio in [
            "book.m4b",
            "BOOK.M4B",
            "voice.oga",
            "VOICE.OGA",
            "tracks/concert.mka",
            "tracks/CONCERT.MKA",
        ] {
            let p = Path::new(audio);
            assert!(is_scannable_audio_path(p), "expected audio: {audio}");
            assert!(!is_scannable_video_path(p), "unexpected video: {audio}");
            assert!(is_scannable_media_path(p, false));
            assert!(is_scannable_media_path(p, true));
        }

        for video in [
            "lecture.mp4",
            "LECTURE.MP4",
            "capture.mkv",
            "clip.mov",
            "stream.webm",
        ] {
            let p = Path::new(video);
            assert!(!is_scannable_audio_path(p), "unexpected audio: {video}");
            assert!(is_scannable_video_path(p), "expected video: {video}");
            assert!(!is_scannable_media_path(p, false));
            assert!(is_scannable_media_path(p, true));
        }

        for tmp in [
            ".ffbach.clip.123.1.tmp.mp4",
            ".ffbach.book.123.2.tmp.m4b",
            "out/.ffbach.stream.99.3.tmp.webm",
        ] {
            let p = Path::new(tmp);
            assert!(!is_scannable_audio_path(p));
            assert!(!is_scannable_video_path(p));
            assert!(!is_scannable_media_path(p, true));
        }
    }

    #[test]
    fn path_normalization_and_case_sensitivity() {
        assert_eq!(
            normalize_path_key(
                Path::new("./out/sub/../Track.MP3"),
                CaseSensitivity::Insensitive
            ),
            "out/track.mp3"
        );
        assert_eq!(
            normalize_path_key(
                Path::new("./out/sub/../Track.MP3"),
                CaseSensitivity::Sensitive
            ),
            "out/Track.MP3"
        );
        assert!(paths_equivalent(
            Path::new("out/Track.mp3"),
            Path::new("./out/a/../track.MP3"),
            CaseSensitivity::Insensitive
        ));
        assert!(!paths_equivalent(
            Path::new("out/Track.mp3"),
            Path::new("out/track.mp3"),
            CaseSensitivity::Sensitive
        ));
        assert!(paths_equivalent(
            Path::new("out/Track.mp3"),
            Path::new("./out/sub/../Track.mp3"),
            CaseSensitivity::Sensitive
        ));
        assert_eq!(
            normalize_path_key(Path::new("."), CaseSensitivity::Sensitive),
            "."
        );
        assert_eq!(
            normalize_path_key(Path::new("../out/a.wav"), CaseSensitivity::Sensitive),
            "../out/a.wav"
        );
    }

    #[test]
    fn is_path_within_boundaries_and_case_sensitivity() {
        assert!(is_path_within(
            Path::new("/audio/out"),
            Path::new("/audio/out"),
            CaseSensitivity::Sensitive
        ));
        assert!(is_path_within(
            Path::new("/audio/out/sub/track.flac"),
            Path::new("/audio/out"),
            CaseSensitivity::Sensitive
        ));
        // Partial directory name prefix must NOT match (`output` != `out`).
        assert!(!is_path_within(
            Path::new("/audio/output/track.flac"),
            Path::new("/audio/out"),
            CaseSensitivity::Sensitive
        ));
        assert!(is_path_within(
            Path::new("/audio/OUT/sub/track.flac"),
            Path::new("/audio/out"),
            CaseSensitivity::Insensitive
        ));
        assert!(!is_path_within(
            Path::new("/audio/OUT/sub/track.flac"),
            Path::new("/audio/out"),
            CaseSensitivity::Sensitive
        ));
        assert!(is_path_within(
            Path::new("/a/b"),
            Path::new("/"),
            CaseSensitivity::Sensitive
        ));
        assert!(is_path_within(
            Path::new("sub/track.wav"),
            Path::new("."),
            CaseSensitivity::Sensitive
        ));
        assert!(!is_path_within(
            Path::new("../outside/track.wav"),
            Path::new("."),
            CaseSensitivity::Sensitive
        ));
        assert!(!is_path_within(
            Path::new("/abs/track.wav"),
            Path::new("."),
            CaseSensitivity::Sensitive
        ));
        assert!(is_path_within(
            Path::new("..leadingdots.wav"),
            Path::new("."),
            CaseSensitivity::Sensitive
        ));
        assert!(!is_path_within(
            Path::new("..leadingdots.wav"),
            Path::new(".."),
            CaseSensitivity::Sensitive
        ));
    }

    #[cfg(windows)]
    #[test]
    fn windows_verbatim_and_separator_normalization() {
        assert!(paths_equivalent(
            Path::new(r"\\?\C:\Audio\Out\Track.mp3"),
            Path::new(r"c:/audio/sub/../out/track.MP3"),
            CaseSensitivity::Insensitive
        ));
        assert!(paths_equivalent(
            Path::new(r"\\?\UNC\server\share\Out\Track.mp3"),
            Path::new(r"\\SERVER\Share\out\track.mp3"),
            CaseSensitivity::Insensitive
        ));
        assert!(is_path_within(
            Path::new(r"\\?\C:\Audio\Out\sub\track.flac"),
            Path::new(r"c:/audio/out"),
            CaseSensitivity::Insensitive
        ));
        assert!(!is_path_within(
            Path::new(r"\\?\C:\Audio\Out2\track.flac"),
            Path::new(r"c:/audio/out"),
            CaseSensitivity::Insensitive
        ));
        assert!(is_path_within(
            Path::new(r"C:\Audio\track.wav"),
            Path::new(r"c:\"),
            CaseSensitivity::Insensitive
        ));
        assert!(!is_path_within(
            Path::new(r"D:\Audio\track.wav"),
            Path::new(r"c:\"),
            CaseSensitivity::Insensitive
        ));
    }

    #[test]
    fn resolve_destination_path_rules() {
        assert_eq!(
            resolve_destination_path(
                Path::new("in/Track.wav"),
                None,
                Some(Path::new("out")),
                TargetFormat::Mp3,
                false
            ),
            PathBuf::from("out/Track.mp3")
        );
        assert_eq!(
            resolve_destination_path(
                Path::new("in/album/01.song.wav"),
                Some(Path::new("album")),
                Some(Path::new("out")),
                TargetFormat::Flac,
                false
            ),
            PathBuf::from("out/album/01.song.flac")
        );
        assert_eq!(
            resolve_destination_path(
                Path::new("in/album/01.wav"),
                Some(Path::new(".")),
                None,
                TargetFormat::Alac,
                false
            ),
            PathBuf::from("out/01.m4a")
        );
        assert_eq!(
            resolve_destination_path(
                Path::new("in/album/01.wav"),
                Some(Path::new("ignored")),
                Some(Path::new("ignored_out")),
                TargetFormat::Flac,
                true
            ),
            PathBuf::from("in/album/01.flac")
        );
    }

    #[test]
    fn resolve_destination_path_strips_traversal_and_root_components() {
        let base = Path::new("out_root");
        for malicious in [
            Path::new("../outside"),
            Path::new("../../escape/dir"),
            Path::new("sub/../../escape"),
            Path::new("/etc/passwd"),
            Path::new("/tmp"),
        ] {
            let resolved = resolve_destination_path(
                Path::new("in/track.wav"),
                Some(malicious),
                Some(base),
                TargetFormat::Flac,
                false,
            );
            assert!(
                resolved.starts_with(base),
                "resolved path {} escaped base {}",
                resolved.display(),
                base.display()
            );
            assert!(
                !resolved
                    .components()
                    .any(|c| matches!(c, Component::ParentDir)),
                "resolved path {} must not contain `..`",
                resolved.display()
            );
            assert!(is_path_within(&resolved, base, CaseSensitivity::Sensitive));
        }

        assert_eq!(
            resolve_destination_path(
                Path::new("in/track.wav"),
                Some(Path::new("../outside")),
                Some(base),
                TargetFormat::Flac,
                false
            ),
            PathBuf::from("out_root/outside/track.flac")
        );
    }

    proptest! {
        #[test]
        fn proptest_atomic_temp_path_invariants(
            stem in "\\PC{0,120}",
            ext in "[A-Za-z0-9]{0,8}",
            pid in any::<u32>(),
            job_id in any::<u64>(),
        ) {
            let short = sanitize_temp_stem(&stem);
            let char_len = short.chars().count();
            prop_assert!((1..=MAX_TEMP_STEM_CHARS).contains(&char_len));
            prop_assert!(short.chars().all(|c| c.is_alphanumeric() || c == '-' || c == '_'));
            prop_assert!(!short.starts_with('_'));
            prop_assert!(!short.ends_with('_'));

            let file_name = if ext.is_empty() {
                stem.clone()
            } else {
                format!("{stem}.{ext}")
            };
            let dst = Path::new("out_dir").join(file_name);
            let tmp = atomic_temp_path(&dst, pid, job_id);
            prop_assert!(is_ffbach_temp_path(&tmp));
            prop_assert!(!is_scannable_audio_path(&tmp));

            let tmp_name = tmp.file_name().unwrap().to_string_lossy();
            let expected_mid = format!(".{pid}.{job_id}.tmp.");
            prop_assert!(tmp_name.starts_with(".ffbach."));
            prop_assert!(tmp_name.contains(&expected_mid));
        }
    }
}
