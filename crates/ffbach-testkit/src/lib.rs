//! Reproducible synthetic audio fixture generator for `ffbach` E2E tests and internal tuning.
//!
//! Generates deterministic audio signals (`pink noise + multitone` calibrated around `-6 dBFS`)
//! via `ffmpeg -f lavfi`, including decorrelated Hi-Res 96 kHz / 24-bit stereo (two distinct
//! noise seeds merged with `amerge`), WAV 32-bit float, multichannel 5.1, embedded cover art
//! (`mjpeg` and `png` `attached_pic`), non-faststart MP4, and a real video container.

#![forbid(unsafe_code)]

pub mod tuning;

use std::collections::VecDeque;
use std::ffi::OsStr;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use ffbach_core::ConversionPlan;
use serde_json::Value;
use thiserror::Error;

/// Errors returned while generating or inspecting synthetic audio fixtures.
#[derive(Debug, Error)]
pub enum FixtureError {
    #[error("I/O error at {path:?}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to spawn {program}: {source}")]
    Spawn {
        program: &'static str,
        #[source]
        source: std::io::Error,
    },
    #[error("{program} exited with status {code:?}: {stderr}")]
    CommandFailed {
        program: &'static str,
        code: Option<i32>,
        stderr: String,
    },
    #[error("failed to parse {program} output: {message}")]
    ParseOutput {
        program: &'static str,
        message: String,
    },
}

/// Schema version included in the on-disk E2E fixture cache directory fingerprint.
///
/// Bump this whenever synthetic fixture specs, seeds, or container layouts change.
pub const E2E_FIXTURE_SCHEMA_VERSION: &str = "e2e-v1";

/// Environment variable overriding the root directory used by [`shared_e2e_suite`].
pub const FIXTURE_CACHE_DIR_ENV: &str = "FFBACH_TEST_FIXTURE_DIR";

/// Complete set of short E2E fixtures covering all core codecs, bit depths, covers, and edge cases.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixtureSet {
    pub wav_16b_44k1_stereo: PathBuf,
    pub wav_32f_48k_stereo: PathBuf,
    pub hires_96k_24b_stereo_wav: PathBuf,
    pub hires_96k_24b_stereo_flac_cover: PathBuf,
    pub alac_48k_24b_cover_png: PathBuf,
    pub mp3_44k1_320k_cover: PathBuf,
    pub aac_48k_256k_nofaststart: PathBuf,
    pub opus_48k_mono: PathBuf,
    pub multichannel_6ch_48k_wav: PathBuf,
    pub video_container_mp4: PathBuf,
}

impl FixtureSet {
    /// Builds the expected deterministic [`FixtureSet`] file paths inside `dir`.
    pub fn from_dir(dir: &Path) -> Self {
        Self {
            wav_16b_44k1_stereo: dir.join("short_wav_16b_44k1_stereo.wav"),
            wav_32f_48k_stereo: dir.join("short_wav_32f_48k_stereo.wav"),
            hires_96k_24b_stereo_wav: dir.join("short_hires_96k_24b_stereo.wav"),
            hires_96k_24b_stereo_flac_cover: dir.join("short_hires_96k_24b_stereo_cover.flac"),
            alac_48k_24b_cover_png: dir.join("short_alac_48k_24b_cover_png.m4a"),
            mp3_44k1_320k_cover: dir.join("short_mp3_44k1_320k_cover.mp3"),
            aac_48k_256k_nofaststart: dir.join("short_aac_48k_256k_nofaststart.m4a"),
            opus_48k_mono: dir.join("short_opus_48k_mono.opus"),
            multichannel_6ch_48k_wav: dir.join("short_multichannel_6ch_48k.wav"),
            video_container_mp4: dir.join("short_video_container.mp4"),
        }
    }

    /// Returns all 10 fixture paths in deterministic order.
    pub fn all_paths(&self) -> [&Path; 10] {
        [
            self.wav_16b_44k1_stereo.as_path(),
            self.wav_32f_48k_stereo.as_path(),
            self.hires_96k_24b_stereo_wav.as_path(),
            self.hires_96k_24b_stereo_flac_cover.as_path(),
            self.alac_48k_24b_cover_png.as_path(),
            self.mp3_44k1_320k_cover.as_path(),
            self.aac_48k_256k_nofaststart.as_path(),
            self.opus_48k_mono.as_path(),
            self.multichannel_6ch_48k_wav.as_path(),
            self.video_container_mp4.as_path(),
        ]
    }

    /// Returns `true` when all 10 fixture files exist on disk and are non-empty.
    pub fn is_complete(&self) -> bool {
        self.all_paths()
            .into_iter()
            .all(|path| fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() > 0))
    }
}

/// Configuration for generating a mixed synthetic batch used in Rust internal performance tuning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuningBatchConfig {
    pub short_duration_secs: f64,
    pub long_duration_secs: f64,
    pub copies_per_profile: usize,
}

impl Default for TuningBatchConfig {
    fn default() -> Self {
        Self {
            short_duration_secs: 4.0,
            long_duration_secs: 12.0,
            copies_per_profile: 2,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum ChannelSpec {
    Mono { seed: u64 },
    DecorrelatedStereo { seed_left: u64, seed_right: u64 },
    Multichannel51 { base_seed: u64 },
}

/// Generates the standard short E2E fixture suite (`1.0 s` clips) inside `dir`.
///
/// Independent fixture renders run in parallel with bounded concurrency while keeping every
/// output bit-exact and deterministic.
pub fn generate_e2e_suite(dir: &Path) -> Result<FixtureSet, FixtureError> {
    fs::create_dir_all(dir).map_err(|source| FixtureError::Io {
        path: dir.to_path_buf(),
        source,
    })?;

    let cover_dir = dir.join(".ffbach_cover_tmp");
    fs::create_dir_all(&cover_dir).map_err(|source| FixtureError::Io {
        path: cover_dir.clone(),
        source,
    })?;

    let suite = FixtureSet::from_dir(dir);

    let result = (|| -> Result<FixtureSet, FixtureError> {
        let cover_jpg = cover_dir.join("cover.jpg");
        let cover_png = cover_dir.join("cover.png");

        // Generate the two tiny cover images in parallel first.
        std::thread::scope(|scope| {
            let jpg_handle = scope.spawn(|| generate_synthetic_cover(&cover_jpg, "mjpeg"));
            let png_handle = scope.spawn(|| generate_synthetic_cover(&cover_png, "png"));
            jpg_handle
                .join()
                .expect("cover.jpg worker thread panicked")?;
            png_handle
                .join()
                .expect("cover.png worker thread panicked")?;
            Ok::<(), FixtureError>(())
        })?;

        let duration = 1.0;

        enum RenderJob<'a> {
            Audio {
                output: &'a Path,
                sample_rate: u32,
                channels: ChannelSpec,
                cover: Option<&'a Path>,
                codec_args: &'static [&'static str],
            },
            Video {
                output: &'a Path,
                sample_rate: u32,
                seed_left: u64,
                seed_right: u64,
            },
        }

        let jobs = Mutex::new(VecDeque::from([
            RenderJob::Audio {
                output: &suite.wav_16b_44k1_stereo,
                sample_rate: 44_100,
                channels: ChannelSpec::DecorrelatedStereo {
                    seed_left: 101,
                    seed_right: 202,
                },
                cover: None,
                codec_args: &["-c:a", "pcm_s16le", "-rf64", "auto", "-vn"],
            },
            RenderJob::Audio {
                output: &suite.wav_32f_48k_stereo,
                sample_rate: 48_000,
                channels: ChannelSpec::DecorrelatedStereo {
                    seed_left: 103,
                    seed_right: 204,
                },
                cover: None,
                codec_args: &["-c:a", "pcm_f32le", "-rf64", "auto", "-vn"],
            },
            RenderJob::Audio {
                output: &suite.hires_96k_24b_stereo_wav,
                sample_rate: 96_000,
                channels: ChannelSpec::DecorrelatedStereo {
                    seed_left: 1_001,
                    seed_right: 2_002,
                },
                cover: None,
                codec_args: &["-c:a", "pcm_s24le", "-rf64", "auto", "-vn"],
            },
            RenderJob::Audio {
                output: &suite.hires_96k_24b_stereo_flac_cover,
                sample_rate: 96_000,
                channels: ChannelSpec::DecorrelatedStereo {
                    seed_left: 1_003,
                    seed_right: 2_004,
                },
                cover: Some(cover_jpg.as_path()),
                codec_args: &[
                    "-c:a",
                    "flac",
                    "-sample_fmt",
                    "s32",
                    "-bits_per_raw_sample",
                    "24",
                    "-compression_level",
                    "8",
                ],
            },
            RenderJob::Audio {
                output: &suite.alac_48k_24b_cover_png,
                sample_rate: 48_000,
                channels: ChannelSpec::DecorrelatedStereo {
                    seed_left: 1_005,
                    seed_right: 2_006,
                },
                cover: Some(cover_png.as_path()),
                codec_args: &[
                    "-c:a",
                    "alac",
                    "-sample_fmt",
                    "s32p",
                    "-bits_per_raw_sample",
                    "24",
                    "-movflags",
                    "+faststart",
                ],
            },
            RenderJob::Audio {
                output: &suite.mp3_44k1_320k_cover,
                sample_rate: 44_100,
                channels: ChannelSpec::DecorrelatedStereo {
                    seed_left: 1_007,
                    seed_right: 2_008,
                },
                cover: Some(cover_jpg.as_path()),
                codec_args: &[
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "320k",
                    "-compression_level",
                    "0",
                    "-id3v2_version",
                    "3",
                ],
            },
            RenderJob::Audio {
                output: &suite.aac_48k_256k_nofaststart,
                sample_rate: 48_000,
                channels: ChannelSpec::DecorrelatedStereo {
                    seed_left: 1_009,
                    seed_right: 2_010,
                },
                cover: None,
                codec_args: &["-c:a", "aac", "-b:a", "256k", "-vn"],
            },
            RenderJob::Audio {
                output: &suite.opus_48k_mono,
                sample_rate: 48_000,
                channels: ChannelSpec::Mono { seed: 3_001 },
                cover: None,
                codec_args: &[
                    "-c:a",
                    "libopus",
                    "-b:a",
                    "96k",
                    "-vbr",
                    "on",
                    "-compression_level",
                    "10",
                    "-vn",
                ],
            },
            RenderJob::Audio {
                output: &suite.multichannel_6ch_48k_wav,
                sample_rate: 48_000,
                channels: ChannelSpec::Multichannel51 { base_seed: 4_001 },
                cover: None,
                codec_args: &["-c:a", "pcm_s24le", "-rf64", "auto", "-vn"],
            },
            RenderJob::Video {
                output: &suite.video_container_mp4,
                sample_rate: 48_000,
                seed_left: 5_001,
                seed_right: 5_002,
            },
        ]));

        let first_err: Mutex<Option<FixtureError>> = Mutex::new(None);
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .clamp(1, 6);

        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    loop {
                        if first_err.lock().unwrap().is_some() {
                            break;
                        }
                        let next_job = jobs.lock().unwrap().pop_front();
                        let Some(job) = next_job else {
                            break;
                        };
                        let res = match job {
                            RenderJob::Audio {
                                output,
                                sample_rate,
                                channels,
                                cover,
                                codec_args,
                            } => render_audio(
                                output,
                                sample_rate,
                                duration,
                                channels,
                                cover,
                                codec_args,
                            ),
                            RenderJob::Video {
                                output,
                                sample_rate,
                                seed_left,
                                seed_right,
                            } => render_video_container(
                                output,
                                sample_rate,
                                duration,
                                seed_left,
                                seed_right,
                            ),
                        };
                        if let Err(err) = res {
                            let mut slot = first_err.lock().unwrap();
                            if slot.is_none() {
                                *slot = Some(err);
                            }
                            break;
                        }
                    }
                });
            }
        });

        if let Some(err) = first_err.into_inner().unwrap() {
            return Err(err);
        }

        Ok(suite)
    })();

    let _ = fs::remove_dir_all(&cover_dir);
    result
}

/// Resolves the default on-disk directory used to cache shared synthetic test fixtures across
/// test binaries and `cargo-nextest` worker processes.
///
/// Lookup priority:
/// 1. `FFBACH_TEST_FIXTURE_DIR` environment variable (if set and non-empty),
/// 2. `CARGO_TARGET_DIR/ffbach-test-fixtures` (if set and non-empty),
/// 3. Nearest ancestor directory named `target` of the current executable,
/// 4. `<workspace_root>/target/ffbach-test-fixtures` derived from `CARGO_MANIFEST_DIR`,
/// 5. OS temp directory fallback (`<temp>/ffbach-test-fixtures`).
pub fn default_fixture_cache_root() -> PathBuf {
    if let Some(override_dir) = std::env::var_os(FIXTURE_CACHE_DIR_ENV)
        && !override_dir.is_empty()
    {
        return PathBuf::from(override_dir);
    }

    if let Some(target_dir) = std::env::var_os("CARGO_TARGET_DIR")
        && !target_dir.is_empty()
    {
        return PathBuf::from(target_dir).join("ffbach-test-fixtures");
    }

    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1) {
            if ancestor.file_name() == Some(OsStr::new("target")) {
                return ancestor.join("ffbach-test-fixtures");
            }
        }
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    if let Some(workspace_root) = manifest_dir.parent().and_then(Path::parent) {
        return workspace_root.join("target").join("ffbach-test-fixtures");
    }

    std::env::temp_dir().join("ffbach-test-fixtures")
}

/// Ensures the standard E2E [`FixtureSet`] exists in a versioned, FFmpeg-fingerprinted cache
/// directory under `cache_root`.
///
/// Safe to invoke concurrently across multiple threads and processes (including `cargo-nextest`):
/// uses an exclusive lockfile, a staging directory, and an atomic commit rename.
pub fn ensure_cached_e2e_suite(cache_root: &Path) -> Result<FixtureSet, FixtureError> {
    fs::create_dir_all(cache_root).map_err(|source| FixtureError::Io {
        path: cache_root.to_path_buf(),
        source,
    })?;

    let fingerprint = ffmpeg_suite_fingerprint()?;
    let suite_dir = cache_root.join(&fingerprint);
    let ready_marker = suite_dir.join(".ready");

    let is_ready = || ready_marker.is_file() && FixtureSet::from_dir(&suite_dir).is_complete();
    if is_ready() {
        return Ok(FixtureSet::from_dir(&suite_dir));
    }

    let lock_path = cache_root.join(format!("{fingerprint}.lock"));
    let Some(_guard) = acquire_cross_process_lock(&lock_path, is_ready)? else {
        return Ok(FixtureSet::from_dir(&suite_dir));
    };

    if is_ready() {
        return Ok(FixtureSet::from_dir(&suite_dir));
    }

    let staging_dir = unique_staging_path(cache_root, &fingerprint);
    if staging_dir.exists() {
        let _ = fs::remove_dir_all(&staging_dir);
    }

    let gen_res = (|| -> Result<(), FixtureError> {
        generate_e2e_suite(&staging_dir)?;
        fs::write(staging_dir.join(".ready"), format!("{fingerprint}\n")).map_err(|source| {
            FixtureError::Io {
                path: staging_dir.join(".ready"),
                source,
            }
        })?;
        if suite_dir.exists() {
            fs::remove_dir_all(&suite_dir).map_err(|source| FixtureError::Io {
                path: suite_dir.clone(),
                source,
            })?;
        }
        rename_with_windows_retry(&staging_dir, &suite_dir)?;
        Ok(())
    })();

    if let Err(err) = gen_res {
        let _ = fs::remove_dir_all(&staging_dir);
        return Err(err);
    }

    Ok(FixtureSet::from_dir(&suite_dir))
}

/// Returns a process-cached reference to the shared on-disk E2E [`FixtureSet`].
///
/// The returned files are **read-only shared inputs** across tests and processes. Tests that
/// mutate or delete files (e.g. `--in-place`, `--delete-source`) must copy them into a private
/// temporary directory first.
///
/// # Panics
///
/// Panics if `ffmpeg` is unavailable or fixture cache initialization fails.
pub fn shared_e2e_suite() -> &'static FixtureSet {
    static SUITE: OnceLock<FixtureSet> = OnceLock::new();
    SUITE.get_or_init(|| {
        let root = default_fixture_cache_root();
        ensure_cached_e2e_suite(&root).expect("initialize shared on-disk E2E audio fixture suite")
    })
}

/// Ensures a deterministic 48 kHz stereo `pcm_s16le` pink-noise WAV fixture of `duration_secs`
/// seconds exists in the shared on-disk fixture cache under `cache_root`.
///
/// Used by dispatcher and process-lifecycle E2E tests that need longer mid-flight inputs without
/// regenerating them per test process.
pub fn ensure_cached_long_wav(
    cache_root: &Path,
    duration_secs: u32,
    seed: u64,
) -> Result<PathBuf, FixtureError> {
    fs::create_dir_all(cache_root).map_err(|source| FixtureError::Io {
        path: cache_root.to_path_buf(),
        source,
    })?;

    let fingerprint = ffmpeg_suite_fingerprint()?;
    let extra_dir = cache_root.join(format!("{fingerprint}-extra"));
    fs::create_dir_all(&extra_dir).map_err(|source| FixtureError::Io {
        path: extra_dir.clone(),
        source,
    })?;

    let file_name = format!("long_{duration_secs}s_48k_stereo_seed{seed}.wav");
    let target_path = extra_dir.join(&file_name);
    let is_ready = || fs::metadata(&target_path).is_ok_and(|meta| meta.is_file() && meta.len() > 0);
    if is_ready() {
        return Ok(target_path);
    }

    let lock_path = extra_dir.join(format!("{file_name}.lock"));
    let Some(_guard) = acquire_cross_process_lock(&lock_path, is_ready)? else {
        return Ok(target_path);
    };

    if is_ready() {
        return Ok(target_path);
    }

    let staging_path = unique_staging_path(&extra_dir, &file_name);
    let filter = format!("anoisesrc=d={duration_secs}:r=48000:c=pink:a=0.25:seed={seed}");
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-hide_banner",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        &filter,
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        "-rf64",
        "auto",
        "-vn",
        "-fflags",
        "+bitexact",
        "-flags:a",
        "+bitexact",
    ])
    .arg(&staging_path);

    if let Err(err) = run_ffmpeg(cmd) {
        let _ = fs::remove_file(&staging_path);
        return Err(err);
    }

    if target_path.exists() {
        let _ = fs::remove_file(&target_path);
    }
    if let Err(err) = rename_with_windows_retry(&staging_path, &target_path) {
        let _ = fs::remove_file(&staging_path);
        return Err(err);
    }

    Ok(target_path)
}

/// Returns a shared on-disk cached 48 kHz stereo `pcm_s16le` pink-noise WAV path.
///
/// # Panics
///
/// Panics if `ffmpeg` is unavailable or fixture generation fails.
pub fn shared_long_wav(duration_secs: u32, seed: u64) -> PathBuf {
    let root = default_fixture_cache_root();
    ensure_cached_long_wav(&root, duration_secs, seed)
        .expect("initialize shared cached long WAV fixture")
}

fn ffmpeg_suite_fingerprint() -> Result<String, FixtureError> {
    static VERSION_LINE: OnceLock<String> = OnceLock::new();
    let version_line = if let Some(cached) = VERSION_LINE.get() {
        cached.as_str()
    } else {
        let output = Command::new("ffmpeg")
            .arg("-version")
            .output()
            .map_err(|source| FixtureError::Spawn {
                program: "ffmpeg",
                source,
            })?;
        if !output.status.success() {
            return Err(FixtureError::CommandFailed {
                program: "ffmpeg",
                code: output.status.code(),
                stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
            });
        }
        let first_line = String::from_utf8_lossy(&output.stdout)
            .lines()
            .next()
            .unwrap_or("unknown")
            .trim()
            .to_string();
        let _ = VERSION_LINE.set(first_line);
        VERSION_LINE.get().map(String::as_str).unwrap_or("unknown")
    };

    let hash = fnv1a_64(&format!("{E2E_FIXTURE_SCHEMA_VERSION}\n{version_line}"));
    Ok(format!("{E2E_FIXTURE_SCHEMA_VERSION}-{hash:016x}"))
}

fn fnv1a_64(input: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in input.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn unique_staging_path(parent: &Path, label: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    parent.join(format!(".staging-{pid}-{seq}-{label}"))
}

struct LockFileGuard {
    path: PathBuf,
}

impl Drop for LockFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn acquire_cross_process_lock(
    lock_path: &Path,
    ready_check: impl Fn() -> bool,
) -> Result<Option<LockFileGuard>, FixtureError> {
    const WAIT_TIMEOUT: Duration = Duration::from_secs(120);
    const STALE_LOCK_AGE: Duration = Duration::from_secs(120);
    const POLL_INTERVAL: Duration = Duration::from_millis(50);

    let deadline = Instant::now() + WAIT_TIMEOUT;
    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(lock_path)
        {
            Ok(mut file) => {
                let _ = writeln!(file, "pid={}", std::process::id());
                return Ok(Some(LockFileGuard {
                    path: lock_path.to_path_buf(),
                }));
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                if ready_check() {
                    return Ok(None);
                }
                if let Ok(meta) = fs::metadata(lock_path)
                    && let Ok(modified) = meta.modified()
                    && let Ok(age) = SystemTime::now().duration_since(modified)
                    && age > STALE_LOCK_AGE
                {
                    let _ = fs::remove_file(lock_path);
                    continue;
                }
                if Instant::now() >= deadline {
                    return Err(FixtureError::Io {
                        path: lock_path.to_path_buf(),
                        source: io::Error::new(
                            io::ErrorKind::TimedOut,
                            "timed out waiting for fixture cache lock",
                        ),
                    });
                }
                std::thread::sleep(POLL_INTERVAL);
            }
            Err(source) => {
                return Err(FixtureError::Io {
                    path: lock_path.to_path_buf(),
                    source,
                });
            }
        }
    }
}

fn rename_with_windows_retry(from: &Path, to: &Path) -> Result<(), FixtureError> {
    for attempt in 0..10u32 {
        match fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::PermissionDenied && attempt < 9 => {
                std::thread::sleep(Duration::from_millis(25 * u64::from(attempt + 1)));
            }
            Err(source) => {
                return Err(FixtureError::Io {
                    path: to.to_path_buf(),
                    source,
                });
            }
        }
    }
    unreachable!("loop returns on final attempt")
}

/// Generates a mixed synthetic batch (WAV 16b/24b/32f, Hi-Res 96k/24b decorrelated stereo,
/// FLAC/ALAC/MP3 with embedded covers) suitable for Rust internal performance tuning.
pub fn generate_mixed_batch(
    dir: &Path,
    cfg: &TuningBatchConfig,
) -> Result<Vec<PathBuf>, FixtureError> {
    fs::create_dir_all(dir).map_err(|source| FixtureError::Io {
        path: dir.to_path_buf(),
        source,
    })?;

    let cover_dir = dir.join(".ffbach_cover_tmp");
    fs::create_dir_all(&cover_dir).map_err(|source| FixtureError::Io {
        path: cover_dir.clone(),
        source,
    })?;

    let result = (|| {
        let cover_jpg = cover_dir.join("cover.jpg");
        let cover_png = cover_dir.join("cover.png");
        generate_synthetic_cover(&cover_jpg, "mjpeg")?;
        generate_synthetic_cover(&cover_png, "png")?;

        let mut generated = Vec::with_capacity(cfg.copies_per_profile * 6);

        for idx in 0..cfg.copies_per_profile {
            let offset = (idx as u64) * 100;

            let wav16 = dir.join(format!("batch_{idx:02}_wav16_44k1_short.wav"));
            render_audio(
                &wav16,
                44_100,
                cfg.short_duration_secs,
                ChannelSpec::DecorrelatedStereo {
                    seed_left: 10_001 + offset,
                    seed_right: 10_002 + offset,
                },
                None,
                &["-c:a", "pcm_s16le", "-rf64", "auto", "-vn"],
            )?;
            generated.push(wav16);

            let wav32f = dir.join(format!("batch_{idx:02}_wav32f_48k_short.wav"));
            render_audio(
                &wav32f,
                48_000,
                cfg.short_duration_secs,
                ChannelSpec::DecorrelatedStereo {
                    seed_left: 10_011 + offset,
                    seed_right: 10_012 + offset,
                },
                None,
                &["-c:a", "pcm_f32le", "-rf64", "auto", "-vn"],
            )?;
            generated.push(wav32f);

            let hires_wav = dir.join(format!("batch_{idx:02}_hires_96k24b_long.wav"));
            render_audio(
                &hires_wav,
                96_000,
                cfg.long_duration_secs,
                ChannelSpec::DecorrelatedStereo {
                    seed_left: 10_021 + offset,
                    seed_right: 10_022 + offset,
                },
                None,
                &["-c:a", "pcm_s24le", "-rf64", "auto", "-vn"],
            )?;
            generated.push(hires_wav);

            let hires_flac = dir.join(format!("batch_{idx:02}_hires_96k24b_cover.flac"));
            render_audio(
                &hires_flac,
                96_000,
                cfg.long_duration_secs,
                ChannelSpec::DecorrelatedStereo {
                    seed_left: 10_031 + offset,
                    seed_right: 10_032 + offset,
                },
                Some(&cover_jpg),
                &[
                    "-c:a",
                    "flac",
                    "-sample_fmt",
                    "s32",
                    "-bits_per_raw_sample",
                    "24",
                    "-compression_level",
                    "8",
                ],
            )?;
            generated.push(hires_flac);

            let alac_m4a = dir.join(format!("batch_{idx:02}_alac_48k24b_cover.m4a"));
            render_audio(
                &alac_m4a,
                48_000,
                cfg.short_duration_secs,
                ChannelSpec::DecorrelatedStereo {
                    seed_left: 10_041 + offset,
                    seed_right: 10_042 + offset,
                },
                Some(&cover_png),
                &[
                    "-c:a",
                    "alac",
                    "-sample_fmt",
                    "s32p",
                    "-bits_per_raw_sample",
                    "24",
                    "-movflags",
                    "+faststart",
                ],
            )?;
            generated.push(alac_m4a);

            let mp3_cover = dir.join(format!("batch_{idx:02}_mp3_44k1_cover.mp3"));
            render_audio(
                &mp3_cover,
                44_100,
                cfg.short_duration_secs,
                ChannelSpec::DecorrelatedStereo {
                    seed_left: 10_051 + offset,
                    seed_right: 10_052 + offset,
                },
                Some(&cover_jpg),
                &[
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "320k",
                    "-compression_level",
                    "0",
                    "-id3v2_version",
                    "3",
                ],
            )?;
            generated.push(mp3_cover);
        }

        Ok(generated)
    })();

    let _ = fs::remove_dir_all(&cover_dir);
    result
}

/// Runs `ffprobe` on `path` and returns the parsed JSON document (`format` + `streams`).
pub fn ffprobe_json(path: &Path) -> Result<Value, FixtureError> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .output()
        .map_err(|source| FixtureError::Spawn {
            program: "ffprobe",
            source,
        })?;

    if !output.status.success() {
        return Err(FixtureError::CommandFailed {
            program: "ffprobe",
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }

    serde_json::from_slice(&output.stdout).map_err(|err| FixtureError::ParseOutput {
        program: "ffprobe",
        message: err.to_string(),
    })
}

/// Computes the deterministic MD5 hash of the decoded primary audio stream (or a single channel
/// when `channel_expr` is provided, e.g. `"c0"` or `"c1"`).
pub fn decoded_audio_md5(path: &Path, channel_expr: Option<&str>) -> Result<String, FixtureError> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-i"]).arg(path);
    cmd.args(["-map", "0:a:0"]);
    if let Some(ch) = channel_expr {
        cmd.args(["-af", &format!("pan=mono|c0={ch}")]);
    }
    cmd.args(["-f", "md5", "-"]);

    let output = cmd.output().map_err(|source| FixtureError::Spawn {
        program: "ffmpeg",
        source,
    })?;

    if !output.status.success() {
        return Err(FixtureError::CommandFailed {
            program: "ffmpeg",
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }

    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    stdout
        .strip_prefix("MD5=")
        .map(ToOwned::to_owned)
        .ok_or_else(|| FixtureError::ParseOutput {
            program: "ffmpeg",
            message: format!("expected MD5=... output, got {stdout:?}"),
        })
}

/// Measures `max_volume` in dBFS for `path` using FFmpeg's `volumedetect` filter.
pub fn measure_max_volume_dbfs(path: &Path) -> Result<f64, FixtureError> {
    let output = Command::new("ffmpeg")
        .args(["-hide_banner", "-i"])
        .arg(path)
        .args(["-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-"])
        .output()
        .map_err(|source| FixtureError::Spawn {
            program: "ffmpeg",
            source,
        })?;

    if !output.status.success() {
        return Err(FixtureError::CommandFailed {
            program: "ffmpeg",
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    for line in stderr.lines() {
        if let Some(rest) = line.split("max_volume:").nth(1) {
            let token = rest.split_whitespace().next().unwrap_or("");
            let value = token
                .parse::<f64>()
                .map_err(|err| FixtureError::ParseOutput {
                    program: "ffmpeg",
                    message: format!("could not parse max_volume from {line:?}: {err}"),
                })?;
            return Ok(value);
        }
    }

    Err(FixtureError::ParseOutput {
        program: "ffmpeg",
        message: "volumedetect output did not include max_volume".to_string(),
    })
}

/// Verbose FFmpeg filtergraph execution report used to verify zero trailing `auto_aresample`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerboseFiltergraphReport {
    pub stderr: String,
    /// Lines where FFmpeg auto-inserted an `auto_aresample` filter directly before `format_out`.
    pub trailing_auto_aresample: Vec<String>,
}

/// Parses `ffmpeg -loglevel verbose` stderr and returns any lines indicating that FFmpeg
/// auto-inserted an `auto_aresample` stage immediately before `format_out`.
///
/// Harmless *input* conversions before intermediate float/planar DSP filters are ignored.
pub fn parse_trailing_auto_aresample(stderr: &str) -> Vec<String> {
    stderr
        .lines()
        .filter(|line| {
            line.contains("auto-inserting filter 'auto_aresample")
                && line.contains("and the filter 'format_out")
        })
        .map(|line| line.trim().to_string())
        .collect()
}

/// Executes a [`ConversionPlan`] via `ffmpeg -loglevel verbose` and inspects stderr for any
/// trailing `auto_aresample` between the final `aresample` stage and `format_out`.
pub fn run_conversion_plan_verbose(
    input: &Path,
    output: &Path,
    plan: &ConversionPlan,
) -> Result<VerboseFiltergraphReport, FixtureError> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "verbose", "-y", "-i"])
        .arg(input);
    cmd.args(["-map_metadata", "0", "-map", "0:a:0"]);

    if plan.strip_cover {
        cmd.arg("-vn");
    } else if let Some(idx) = plan.copy_cover_stream_index {
        cmd.args([
            "-map",
            &format!("0:{idx}"),
            "-c:v",
            "copy",
            "-disposition:v:0",
            "attached_pic",
        ]);
    } else {
        cmd.arg("-vn");
    }

    if let Some(af) = plan.audio_filtergraph() {
        cmd.args(["-af", &af]);
    }

    cmd.args(["-c:a", &plan.encoder]);
    cmd.args(&plan.codec_args);
    cmd.arg(output);

    let result = cmd.output().map_err(|source| FixtureError::Spawn {
        program: "ffmpeg",
        source,
    })?;

    let stderr = String::from_utf8_lossy(&result.stderr).to_string();
    if !result.status.success() {
        return Err(FixtureError::CommandFailed {
            program: "ffmpeg",
            code: result.status.code(),
            stderr: stderr.trim().to_string(),
        });
    }

    let trailing_auto_aresample = parse_trailing_auto_aresample(&stderr);
    Ok(VerboseFiltergraphReport {
        stderr,
        trailing_auto_aresample,
    })
}

fn build_channel_graph(
    label: &str,
    sample_rate: u32,
    duration_secs: f64,
    seed: u64,
    freqs: [f64; 3],
) -> String {
    // FFmpeg `sine` defaults to 0.125 amplitude and pink noise filtering attenuates peak energy;
    // `amplitude=0.60` + three `volume=0.30` sines calibrate the combined peak right around -6 dBFS.
    let [f0, f1, f2] = freqs;
    format!(
        "anoisesrc=color=pink:seed={seed}:amplitude=0.60:r={sample_rate}:d={duration_secs}[{label}_n];\
         sine=frequency={f0}:r={sample_rate}:d={duration_secs},volume=0.30[{label}_s0];\
         sine=frequency={f1}:r={sample_rate}:d={duration_secs},volume=0.30[{label}_s1];\
         sine=frequency={f2}:r={sample_rate}:d={duration_secs},volume=0.30[{label}_s2];\
         [{label}_n][{label}_s0][{label}_s1][{label}_s2]amix=inputs=4:normalize=0:duration=first[{label}]"
    )
}

fn build_audio_filtergraph(sample_rate: u32, duration_secs: f64, channels: ChannelSpec) -> String {
    match channels {
        ChannelSpec::Mono { seed } => {
            let ch = build_channel_graph(
                "m",
                sample_rate,
                duration_secs,
                seed,
                [440.0, 1_000.0, 4_000.0],
            );
            format!("{ch};[m]aformat=channel_layouts=mono[aout]")
        }
        ChannelSpec::DecorrelatedStereo {
            seed_left,
            seed_right,
        } => {
            let left = build_channel_graph(
                "l",
                sample_rate,
                duration_secs,
                seed_left,
                [440.0, 1_000.0, 4_000.0],
            );
            let right = build_channel_graph(
                "r",
                sample_rate,
                duration_secs,
                seed_right,
                [554.37, 1_318.51, 5_000.0],
            );
            format!("{left};{right};[l][r]amerge=inputs=2,aformat=channel_layouts=stereo[aout]")
        }
        ChannelSpec::Multichannel51 { base_seed } => {
            let mut parts = Vec::with_capacity(7);
            let mut inputs = String::new();
            for ch_idx in 0..6u64 {
                let label = format!("c{ch_idx}");
                let base_freq = 220.0 + (ch_idx as f64) * 110.0;
                parts.push(build_channel_graph(
                    &label,
                    sample_rate,
                    duration_secs,
                    base_seed + ch_idx,
                    [base_freq, base_freq * 2.0, base_freq * 3.0],
                ));
                inputs.push_str(&format!("[{label}]"));
            }
            parts.push(format!(
                "{inputs}amerge=inputs=6,aformat=channel_layouts=5.1[aout]"
            ));
            parts.join(";")
        }
    }
}

fn generate_synthetic_cover(output: &Path, codec: &str) -> Result<(), FixtureError> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x64:rate=1:duration=1",
        "-frames:v",
        "1",
        "-c:v",
        codec,
        "-fflags",
        "+bitexact",
    ])
    .arg(output);

    run_ffmpeg(cmd)
}

pub(crate) fn render_audio(
    output: &Path,
    sample_rate: u32,
    duration_secs: f64,
    channels: ChannelSpec,
    cover_art: Option<&Path>,
    codec_args: &[&str],
) -> Result<(), FixtureError> {
    let filtergraph = build_audio_filtergraph(sample_rate, duration_secs, channels);

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-y"]);
    if let Some(cover) = cover_art {
        cmd.arg("-i").arg(cover);
    }
    cmd.args(["-filter_complex", &filtergraph, "-map", "[aout]"]);

    if cover_art.is_some() {
        cmd.args([
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-disposition:v:0",
            "attached_pic",
        ]);
    }

    cmd.args(codec_args);
    cmd.args([
        "-fflags",
        "+bitexact",
        "-flags:a",
        "+bitexact",
        "-metadata",
        "title=ffbach synthetic fixture",
        "-metadata",
        "artist=ffbach-testkit",
    ]);
    cmd.arg(output);

    run_ffmpeg(cmd)
}

fn render_video_container(
    output: &Path,
    sample_rate: u32,
    duration_secs: f64,
    seed_left: u64,
    seed_right: u64,
) -> Result<(), FixtureError> {
    let audio_graph = build_audio_filtergraph(
        sample_rate,
        duration_secs,
        ChannelSpec::DecorrelatedStereo {
            seed_left,
            seed_right,
        },
    );
    let full_graph = format!(
        "{audio_graph};testsrc2=size=64x64:rate=10:duration={duration_secs},format=yuv420p[vout]"
    );

    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-v",
        "error",
        "-y",
        "-filter_complex",
        &full_graph,
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        "mpeg4",
        "-q:v",
        "5",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-fflags",
        "+bitexact",
        "-flags:a",
        "+bitexact",
    ])
    .arg(output);

    run_ffmpeg(cmd)
}

fn run_ffmpeg(mut cmd: Command) -> Result<(), FixtureError> {
    let output = cmd.output().map_err(|source| FixtureError::Spawn {
        program: "ffmpeg",
        source,
    })?;

    if !output.status.success() {
        return Err(FixtureError::CommandFailed {
            program: "ffmpeg",
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::parse_trailing_auto_aresample;

    #[test]
    fn parse_trailing_auto_aresample_detects_inserted_filter() {
        let log = "\
[graph_-1_in_0:0 @ 0x1] tb:1/44100 samplefmt:s16 samplerate:44100 chlayout:mono
[Parsed_highpass_0 @ 0x2] auto-inserting filter 'auto_aresample_0' between the filter 'graph_-1_in_0:0' and the filter 'Parsed_highpass_0'
[format_out_#0:0 @ 0x3] auto-inserting filter 'auto_aresample_1' between the filter 'Parsed_aresample_2' and the filter 'format_out_#0:0'
[format_out_0_0 @ 0x4] auto-inserting filter 'auto_aresample_2' between the filter 'Parsed_aresample_3' and the filter 'format_out_0_0'
";
        let hits = parse_trailing_auto_aresample(log);
        assert_eq!(hits.len(), 2);
        assert!(hits[0].contains("auto_aresample_1"));
        assert!(hits[1].contains("auto_aresample_2"));
    }

    #[test]
    fn parse_trailing_auto_aresample_clean_graph_is_empty() {
        let log = "\
[graph_-1_in_0:0 @ 0x1] tb:1/96000 samplefmt:s32 samplerate:96000 chlayout:stereo
[Parsed_aresample_0 @ 0x2] ch:2 chl:stereo fmt:s32 r:96000Hz -> ch:2 chl:stereo fmt:s32 r:48000Hz
";
        assert!(parse_trailing_auto_aresample(log).is_empty());
    }
}
