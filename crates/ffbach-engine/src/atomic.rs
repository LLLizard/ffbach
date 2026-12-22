//! Atomic temporary-file writes, Windows `rename` micro-retry, best-effort `.tmp` cleanup,
//! and post-rename source deletion for `--in-place --delete-source`.
//!
//! All blocking filesystem operations in this module execute on `tokio::task::spawn_blocking`,
//! never directly on `tokio` async worker threads.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use ffbach_core::{
    CaseSensitivity, DestinationState, FileTimestamp, IoEndpoint, atomic_temp_path,
    paths_equivalent,
};
use tokio_util::sync::CancellationToken;

use crate::EngineError;

/// Chunk size (256 KiB) used by cancellable atomic file copies so cancellation stops promptly
/// without waiting for multi-hundred-MB copies to finish.
const COPY_CHUNK_BYTES: usize = 256 * 1024;

/// Monotonic sequence counter for non-job atomic writes (e.g. exported `ffbach info` reports).
static ATOMIC_WRITE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Win32 `ERROR_ACCESS_DENIED`.
const WIN32_ERROR_ACCESS_DENIED: i32 = 5;
/// Win32 `ERROR_SHARING_VIOLATION` (e.g. antivirus/indexer transiently holding a handle).
const WIN32_ERROR_SHARING_VIOLATION: i32 = 32;
/// Win32 `ERROR_LOCK_VIOLATION`.
const WIN32_ERROR_LOCK_VIOLATION: i32 = 33;

/// Retry policy for transient Windows filesystem lock errors during atomic `rename` or cleanup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenameRetryConfig {
    /// Total attempts including the initial try (clamped to `>= 1`).
    pub max_attempts: usize,
    /// Delay before the first retry.
    pub initial_backoff: Duration,
    /// Upper bound on delay between retries.
    pub max_backoff: Duration,
}

impl RenameRetryConfig {
    /// Returns the default retry configuration for the current operating system:
    /// up to 8 bounded micro-retries (`10ms..100ms`) on Windows, single attempt (`1`) elsewhere.
    pub const fn platform_default() -> Self {
        if cfg!(windows) {
            Self {
                max_attempts: 8,
                initial_backoff: Duration::from_millis(10),
                max_backoff: Duration::from_millis(100),
            }
        } else {
            Self {
                max_attempts: 1,
                initial_backoff: Duration::from_millis(10),
                max_backoff: Duration::from_millis(100),
            }
        }
    }
}

impl Default for RenameRetryConfig {
    fn default() -> Self {
        Self::platform_default()
    }
}

/// Computes the same-directory atomic temporary path for a job using the current process PID:
/// `.ffbach.<short_stem>.<pid>.<job_id>.tmp.<ext>`.
pub fn temp_path_for_job(destination: &Path, job_id: u64) -> PathBuf {
    atomic_temp_path(destination, std::process::id(), job_id)
}

/// Returns `true` for transient lock errors commonly raised on Windows when antivirus scanners,
/// search indexers, or recently terminated child processes momentarily hold a handle.
pub(crate) fn is_transient_lock_error(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::PermissionDenied {
        return true;
    }
    matches!(
        err.raw_os_error(),
        Some(
            WIN32_ERROR_ACCESS_DENIED | WIN32_ERROR_SHARING_VIOLATION | WIN32_ERROR_LOCK_VIOLATION
        )
    )
}

fn retry_transient_io_with<F, S>(
    retry: RenameRetryConfig,
    mut op: F,
    mut sleep_fn: S,
) -> io::Result<()>
where
    F: FnMut() -> io::Result<()>,
    S: FnMut(Duration),
{
    let attempts = retry.max_attempts.max(1);
    let mut backoff = retry.initial_backoff.min(retry.max_backoff);

    for attempt in 1..=attempts {
        match op() {
            Ok(()) => return Ok(()),
            Err(err) if attempt < attempts && is_transient_lock_error(&err) => {
                sleep_fn(backoff);
                backoff = backoff.saturating_mul(2).min(retry.max_backoff);
            }
            Err(err) => return Err(err),
        }
    }

    unreachable!("loop always runs at least once because attempts >= 1")
}

/// Synchronously renames `tmp_path` onto `destination` on the same filesystem, retrying transient
/// Windows lock errors according to `retry` without ever removing `destination` beforehand.
///
/// Must only be invoked from blocking contexts (e.g. inside `tokio::task::spawn_blocking`).
pub fn rename_atomic_blocking(
    tmp_path: &Path,
    destination: &Path,
    retry: RenameRetryConfig,
) -> io::Result<()> {
    retry_transient_io_with(
        retry,
        || fs::rename(tmp_path, destination),
        std::thread::sleep,
    )
}

pub(crate) fn remove_file_blocking_best_effort(path: &Path, retry: RenameRetryConfig) {
    let _ = retry_transient_io_with(
        retry,
        || match fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(err),
        },
        std::thread::sleep,
    );
}

/// Atomically commits `tmp_path` onto `destination` on `spawn_blocking`, cleaning up `tmp_path`
/// on failure.
pub async fn rename_atomic(
    job_id: u64,
    tmp_path: PathBuf,
    destination: PathBuf,
    retry: RenameRetryConfig,
) -> Result<(), EngineError> {
    tokio::task::spawn_blocking(move || {
        let res = rename_atomic_blocking(&tmp_path, &destination, retry);
        if res.is_err() {
            remove_file_blocking_best_effort(&tmp_path, retry);
        }
        res
    })
    .await
    .map_err(|err| EngineError::Io {
        job_id,
        message: format!("atomic rename task panicked: {err}"),
    })?
    .map_err(|err| EngineError::Io {
        job_id,
        message: format!("failed to commit temporary output atomically: {err}"),
    })
}

/// Atomically copies `source` to `destination` via `tmp_path` on `spawn_blocking`, ensuring
/// `tmp_path` is removed if either copy or `rename` fails.
pub async fn copy_file_atomic(
    job_id: u64,
    source: PathBuf,
    tmp_path: PathBuf,
    destination: PathBuf,
    retry: RenameRetryConfig,
) -> Result<u64, EngineError> {
    copy_file_atomic_cancellable(
        job_id,
        source,
        tmp_path,
        destination,
        retry,
        CancellationToken::new(),
    )
    .await
}

fn copy_chunks_cancellable<R: Read, W: Write>(
    job_id: u64,
    reader: &mut R,
    writer: &mut W,
    cancel: &CancellationToken,
) -> Result<u64, CopyChunkError> {
    let mut buf = vec![0u8; COPY_CHUNK_BYTES];
    let mut copied: u64 = 0;

    loop {
        if cancel.is_cancelled() {
            return Err(CopyChunkError::Cancelled { job_id });
        }

        let read_len = match reader.read(&mut buf) {
            Ok(0) => return Ok(copied),
            Ok(n) => n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(CopyChunkError::Io(err)),
        };

        writer
            .write_all(&buf[..read_len])
            .map_err(CopyChunkError::Io)?;
        copied = copied.saturating_add(read_len as u64);
    }
}

enum CopyChunkError {
    Cancelled { job_id: u64 },
    Io(io::Error),
}

/// Atomically copies `source` to `destination` via `tmp_path` on `spawn_blocking`, polling
/// `cancel` between chunks and right before the final `rename` so cancelled copies abort promptly,
/// never commit `destination`, and remove `tmp_path`.
pub async fn copy_file_atomic_cancellable(
    job_id: u64,
    source: PathBuf,
    tmp_path: PathBuf,
    destination: PathBuf,
    retry: RenameRetryConfig,
    cancel: CancellationToken,
) -> Result<u64, EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled { job_id });
    }

    let src_dbg = source.clone();
    let dst_dbg = destination.clone();

    tokio::task::spawn_blocking(move || -> Result<u64, EngineError> {
        let io_err = |err: io::Error| EngineError::Io {
            job_id,
            message: format!("failed to copy {src_dbg:?} to {dst_dbg:?} atomically: {err}"),
        };

        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled { job_id });
        }

        let mut src_file = File::open(&source).map_err(io_err)?;
        let mut dst_file = match File::create(&tmp_path) {
            Ok(file) => file,
            Err(err) => {
                remove_file_blocking_best_effort(&tmp_path, retry);
                return Err(io_err(err));
            }
        };

        let copied = match copy_chunks_cancellable(job_id, &mut src_file, &mut dst_file, &cancel) {
            Ok(bytes) => bytes,
            Err(CopyChunkError::Cancelled { job_id }) => {
                drop(dst_file);
                drop(src_file);
                remove_file_blocking_best_effort(&tmp_path, retry);
                return Err(EngineError::Cancelled { job_id });
            }
            Err(CopyChunkError::Io(err)) => {
                drop(dst_file);
                drop(src_file);
                remove_file_blocking_best_effort(&tmp_path, retry);
                return Err(io_err(err));
            }
        };

        // Release OS handles before checking cancellation and committing the rename.
        drop(dst_file);
        drop(src_file);

        if cancel.is_cancelled() {
            remove_file_blocking_best_effort(&tmp_path, retry);
            return Err(EngineError::Cancelled { job_id });
        }

        if let Err(err) = rename_atomic_blocking(&tmp_path, &destination, retry) {
            remove_file_blocking_best_effort(&tmp_path, retry);
            return Err(io_err(err));
        }

        Ok(copied)
    })
    .await
    .map_err(|err| EngineError::Io {
        job_id,
        message: format!("atomic copy task panicked: {err}"),
    })?
}

/// Removes a temporary file on `spawn_blocking`, ignoring `NotFound` and tolerating cleanup errors.
pub async fn remove_file_best_effort(path: PathBuf, retry: RenameRetryConfig) {
    let _ = tokio::task::spawn_blocking(move || {
        remove_file_blocking_best_effort(&path, retry);
    })
    .await;
}

/// Deletes `source` after a successful `--in-place` atomic rename ONLY if `source` and
/// `destination` do not refer to the same file (checked both lexically with platform case
/// sensitivity and via `fs::canonicalize` when available).
///
/// Returns `Ok(true)` if `source` was deleted, `Ok(false)` if skipped because both paths resolve
/// to the same file.
pub async fn delete_source_if_distinct(
    job_id: u64,
    source: PathBuf,
    destination: PathBuf,
    retry: RenameRetryConfig,
) -> Result<bool, EngineError> {
    let src_dbg = source.clone();

    tokio::task::spawn_blocking(move || -> io::Result<bool> {
        let sensitivity = CaseSensitivity::platform_default();
        if paths_equivalent(&source, &destination, sensitivity) {
            return Ok(false);
        }

        if let (Ok(canon_src), Ok(canon_dst)) =
            (fs::canonicalize(&source), fs::canonicalize(&destination))
            && paths_equivalent(&canon_src, &canon_dst, sensitivity)
        {
            return Ok(false);
        }

        retry_transient_io_with(retry, || fs::remove_file(&source), std::thread::sleep)?;
        Ok(true)
    })
    .await
    .map_err(|err| EngineError::Io {
        job_id,
        message: format!("delete-source task panicked: {err}"),
    })?
    .map_err(|err| EngineError::Io {
        job_id,
        message: format!("failed to delete source {src_dbg:?} after --in-place rename: {err}"),
    })
}

fn inspect_pair_blocking(
    source: &IoEndpoint,
    destination: &IoEndpoint,
    sensitivity: CaseSensitivity,
) -> DestinationState {
    let Some(dst_path) = destination.as_local_path() else {
        return DestinationState::Missing;
    };
    let Ok(dst_meta) = fs::metadata(dst_path) else {
        return DestinationState::Missing;
    };
    if !dst_meta.is_file() {
        return DestinationState::Missing;
    }

    let destination_modified = dst_meta
        .modified()
        .ok()
        .map(FileTimestamp::from_system_time);
    let source_path = source.as_local_path();
    let source_modified = source_path
        .and_then(|src| fs::metadata(src).ok())
        .and_then(|meta| meta.modified().ok())
        .map(FileTimestamp::from_system_time);

    let same_file = source_path.is_some_and(|src| {
        if paths_equivalent(src, dst_path, sensitivity) {
            return true;
        }
        matches!(
            (fs::canonicalize(src), fs::canonicalize(dst_path)),
            (Ok(canon_src), Ok(canon_dst))
                if paths_equivalent(&canon_src, &canon_dst, sensitivity)
        )
    });

    DestinationState::Existing {
        source_modified,
        destination_modified,
        same_file,
    }
}

/// Inspects existing destination filesystem state (`Missing` vs `Existing` with `mtime` and
/// canonical same-file detection) for each `(source, destination)` pair on
/// `tokio::task::spawn_blocking`, respecting cooperative cancellation via `cancel`.
pub async fn inspect_destination_states(
    pairs: Vec<(IoEndpoint, IoEndpoint)>,
    cancel: CancellationToken,
) -> Result<Vec<DestinationState>, EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled { job_id: 0 });
    }
    if pairs.is_empty() {
        return Ok(Vec::new());
    }

    tokio::task::spawn_blocking(move || -> Result<Vec<DestinationState>, EngineError> {
        let sensitivity = CaseSensitivity::platform_default();
        let mut states = Vec::with_capacity(pairs.len());
        for (source, destination) in &pairs {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled { job_id: 0 });
            }
            states.push(inspect_pair_blocking(source, destination, sensitivity));
        }
        Ok(states)
    })
    .await
    .map_err(|err| EngineError::Io {
        job_id: 0,
        message: format!("destination inspection task panicked: {err}"),
    })?
}

/// Atomically writes `contents` to `destination` via a same-directory `.ffbach.*.tmp.*` file on
/// `tokio::task::spawn_blocking`, creating missing parent directories if needed and committing
/// with Windows micro-retry `rename`.
///
/// If cancelled or if any I/O step fails, the temporary file is removed best-effort and
/// `destination` is never partially written.
pub async fn write_bytes_atomic(
    destination: PathBuf,
    contents: Vec<u8>,
    retry: RenameRetryConfig,
    cancel: CancellationToken,
) -> Result<(), EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled { job_id: 0 });
    }

    let seq = ATOMIC_WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = temp_path_for_job(&destination, seq);
    let dst_dbg = destination.clone();

    tokio::task::spawn_blocking(move || -> Result<(), EngineError> {
        let io_err = |err: io::Error| EngineError::Io {
            job_id: 0,
            message: format!("failed to write {dst_dbg:?} atomically: {err}"),
        };

        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled { job_id: 0 });
        }

        if let Some(parent) = destination.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(io_err)?;
        }

        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled { job_id: 0 });
        }

        let write_result = (|| -> io::Result<()> {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&contents)?;
            file.flush()?;
            Ok(())
        })();

        if let Err(err) = write_result {
            remove_file_blocking_best_effort(&tmp_path, retry);
            return Err(io_err(err));
        }

        if cancel.is_cancelled() {
            remove_file_blocking_best_effort(&tmp_path, retry);
            return Err(EngineError::Cancelled { job_id: 0 });
        }

        if let Err(err) = rename_atomic_blocking(&tmp_path, &destination, retry) {
            remove_file_blocking_best_effort(&tmp_path, retry);
            return Err(io_err(err));
        }

        Ok(())
    })
    .await
    .map_err(|err| EngineError::Io {
        job_id: 0,
        message: format!("atomic write task panicked: {err}"),
    })?
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn retry_succeeds_immediately_without_sleeping() {
        let cfg = RenameRetryConfig {
            max_attempts: 5,
            initial_backoff: Duration::from_millis(10),
            max_backoff: Duration::from_millis(100),
        };
        let mut calls = 0usize;
        let mut sleeps = Vec::new();

        retry_transient_io_with(
            cfg,
            || {
                calls += 1;
                Ok(())
            },
            |d| sleeps.push(d),
        )
        .expect("immediate success");

        assert_eq!(calls, 1);
        assert!(sleeps.is_empty());
    }

    #[test]
    fn retry_recovers_from_transient_windows_lock_errors_with_bounded_backoff() {
        let cfg = RenameRetryConfig {
            max_attempts: 6,
            initial_backoff: Duration::from_millis(10),
            max_backoff: Duration::from_millis(30),
        };
        let mut calls = 0usize;
        let mut sleeps = Vec::new();

        retry_transient_io_with(
            cfg,
            || {
                calls += 1;
                match calls {
                    1 => Err(io::Error::from_raw_os_error(WIN32_ERROR_SHARING_VIOLATION)),
                    2 => Err(io::Error::from_raw_os_error(WIN32_ERROR_LOCK_VIOLATION)),
                    3 => Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "access denied",
                    )),
                    _ => Ok(()),
                }
            },
            |d| sleeps.push(d),
        )
        .expect("must recover on 4th attempt");

        assert_eq!(calls, 4);
        assert_eq!(
            sleeps,
            vec![
                Duration::from_millis(10),
                Duration::from_millis(20),
                Duration::from_millis(30),
            ]
        );
    }

    #[test]
    fn retry_fails_immediately_on_non_transient_error() {
        let cfg = RenameRetryConfig {
            max_attempts: 5,
            initial_backoff: Duration::from_millis(10),
            max_backoff: Duration::from_millis(100),
        };
        let mut calls = 0usize;
        let mut sleeps = Vec::new();

        let err = retry_transient_io_with(
            cfg,
            || {
                calls += 1;
                Err(io::Error::new(io::ErrorKind::NotFound, "missing"))
            },
            |d| sleeps.push(d),
        )
        .unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert_eq!(calls, 1);
        assert!(sleeps.is_empty());
    }

    #[test]
    fn retry_exhaustion_returns_last_transient_error() {
        let cfg = RenameRetryConfig {
            max_attempts: 3,
            initial_backoff: Duration::from_millis(5),
            max_backoff: Duration::from_millis(20),
        };
        let mut calls = 0usize;
        let mut sleeps = Vec::new();

        let err = retry_transient_io_with(
            cfg,
            || {
                calls += 1;
                Err(io::Error::from_raw_os_error(WIN32_ERROR_ACCESS_DENIED))
            },
            |d| sleeps.push(d),
        )
        .unwrap_err();

        assert_eq!(err.raw_os_error(), Some(WIN32_ERROR_ACCESS_DENIED));
        assert_eq!(calls, 3);
        assert_eq!(
            sleeps,
            vec![Duration::from_millis(5), Duration::from_millis(10)]
        );
    }

    #[test]
    fn rename_atomic_blocking_replaces_existing_destination() {
        let dir = TempDir::new().expect("temp dir");
        let dst = dir.path().join("track.flac");
        let tmp = temp_path_for_job(&dst, 42);

        fs::write(&dst, b"old-content").expect("write initial dst");
        fs::write(&tmp, b"new-atomic-content").expect("write tmp");

        rename_atomic_blocking(&tmp, &dst, RenameRetryConfig::platform_default())
            .expect("atomic rename must replace existing file");

        assert!(!tmp.exists(), "tmp file must be moved away");
        assert_eq!(fs::read(&dst).expect("read dst"), b"new-atomic-content");
    }

    #[cfg(windows)]
    #[test]
    fn windows_real_sharing_violation_recovers_via_micro_retry() {
        use std::fs::OpenOptions;
        use std::os::windows::fs::OpenOptionsExt;
        use std::sync::mpsc;

        const FILE_SHARE_READ: u32 = 1;

        let dir = TempDir::new().expect("temp dir");
        let dst = dir.path().join("locked_target.wav");
        let tmp = temp_path_for_job(&dst, 99);

        fs::write(&dst, b"original").expect("write dst");
        fs::write(&tmp, b"replacement").expect("write tmp");

        // Hold a handle on `tmp` without FILE_SHARE_DELETE to reproduce an antivirus/indexer lock.
        let tmp_for_lock = tmp.clone();
        let (locked_tx, locked_rx) = mpsc::channel();
        let handle_thread = std::thread::spawn(move || {
            let file = OpenOptions::new()
                .read(true)
                .share_mode(FILE_SHARE_READ)
                .open(&tmp_for_lock)
                .expect("open tmp with FILE_SHARE_READ only");
            locked_tx.send(()).expect("signal lock acquired");
            std::thread::sleep(Duration::from_millis(45));
            drop(file);
        });

        locked_rx.recv().expect("wait for lock");

        // Single-attempt rename must fail with sharing/access error while the handle is held;
        // default Windows micro-retry must wait out the transient lock and succeed.
        let single_err = rename_atomic_blocking(
            &tmp,
            &dst,
            RenameRetryConfig {
                max_attempts: 1,
                initial_backoff: Duration::from_millis(10),
                max_backoff: Duration::from_millis(10),
            },
        )
        .expect_err("single attempt should observe active sharing lock");
        assert!(
            is_transient_lock_error(&single_err),
            "expected transient lock error, got {single_err:?}"
        );

        rename_atomic_blocking(&tmp, &dst, RenameRetryConfig::platform_default())
            .expect("Windows micro-retry must succeed once lock releases");

        handle_thread.join().expect("lock thread join");
        assert!(!tmp.exists());
        assert_eq!(fs::read(&dst).expect("read dst"), b"replacement");
    }

    #[tokio::test]
    async fn copy_file_atomic_cancellable_aborts_and_removes_tmp() {
        let dir = TempDir::new().expect("temp dir");
        let src = dir.path().join("source.bin");
        let dst = dir.path().join("dest.bin");
        let tmp = temp_path_for_job(&dst, 7);

        fs::write(&src, vec![0xABu8; 512 * 1024]).expect("write source");

        let pre_cancelled = CancellationToken::new();
        pre_cancelled.cancel();

        let err = copy_file_atomic_cancellable(
            7,
            src.clone(),
            tmp.clone(),
            dst.clone(),
            RenameRetryConfig::platform_default(),
            pre_cancelled,
        )
        .await
        .expect_err("pre-cancelled copy must return Cancelled");
        assert_eq!(err, EngineError::Cancelled { job_id: 7 });
        assert!(!tmp.exists(), "cancelled copy must leave zero .tmp files");
        assert!(
            !dst.exists(),
            "cancelled copy must not create destination file"
        );

        // Non-cancelled copy succeeds and commits atomically.
        let copied = copy_file_atomic_cancellable(
            8,
            src.clone(),
            tmp.clone(),
            dst.clone(),
            RenameRetryConfig::platform_default(),
            CancellationToken::new(),
        )
        .await
        .expect("uncancelled copy must succeed");
        assert_eq!(copied, 512 * 1024);
        assert!(!tmp.exists());
        assert_eq!(fs::read(&dst).expect("read dst").len(), 512 * 1024);
    }

    #[test]
    fn copy_chunks_cancellable_stops_mid_stream() {
        struct CancelAfterFirstChunk {
            chunks_sent: usize,
            cancel: CancellationToken,
        }

        impl Read for CancelAfterFirstChunk {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                self.chunks_sent += 1;
                if self.chunks_sent == 1 {
                    buf[..4].copy_from_slice(b"data");
                    self.cancel.cancel();
                    Ok(4)
                } else {
                    panic!("reader must not be polled again after cancellation");
                }
            }
        }

        let cancel = CancellationToken::new();
        let mut reader = CancelAfterFirstChunk {
            chunks_sent: 0,
            cancel: cancel.clone(),
        };
        let mut out = Vec::new();
        let res = copy_chunks_cancellable(42, &mut reader, &mut out, &cancel);
        assert!(matches!(res, Err(CopyChunkError::Cancelled { job_id: 42 })));
        assert_eq!(out, b"data");
    }

    #[tokio::test]
    async fn inspect_destination_states_reports_missing_existing_mtime_and_same_file() {
        use std::time::SystemTime;

        let dir = TempDir::new().expect("temp dir");
        let src_old = dir.path().join("src_old.wav");
        let src_new = dir.path().join("src_new.wav");
        let dst_existing_newer = dir.path().join("dst_newer.flac");
        let dst_existing_older = dir.path().join("dst_older.flac");
        let dst_missing = dir.path().join("dst_missing.flac");
        let dst_dir = dir.path().join("dst_dir.flac");

        fs::write(&src_old, b"old").unwrap();
        fs::write(&src_new, b"new").unwrap();
        fs::write(&dst_existing_newer, b"existing newer").unwrap();
        fs::write(&dst_existing_older, b"existing older").unwrap();
        fs::create_dir_all(&dst_dir).unwrap();

        let base = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let t_earlier = base;
        let t_later = base + Duration::from_secs(120);

        File::options()
            .write(true)
            .open(&src_old)
            .unwrap()
            .set_modified(t_earlier)
            .unwrap();
        File::options()
            .write(true)
            .open(&dst_existing_newer)
            .unwrap()
            .set_modified(t_later)
            .unwrap();
        File::options()
            .write(true)
            .open(&src_new)
            .unwrap()
            .set_modified(t_later)
            .unwrap();
        File::options()
            .write(true)
            .open(&dst_existing_older)
            .unwrap()
            .set_modified(t_earlier)
            .unwrap();

        let pairs = vec![
            (
                IoEndpoint::local_path(&src_old),
                IoEndpoint::local_path(&dst_missing),
            ),
            (
                IoEndpoint::local_path(&src_old),
                IoEndpoint::local_path(&dst_dir),
            ),
            (
                IoEndpoint::local_path(&src_old),
                IoEndpoint::local_path(&dst_existing_newer),
            ),
            (
                IoEndpoint::local_path(&src_new),
                IoEndpoint::local_path(&dst_existing_older),
            ),
            (
                IoEndpoint::local_path(&src_old),
                IoEndpoint::local_path(dir.path().join(".").join("src_old.wav")),
            ),
        ];

        let states = inspect_destination_states(pairs.clone(), CancellationToken::new())
            .await
            .expect("inspect states must succeed");
        assert_eq!(states.len(), 5);
        assert_eq!(states[0], DestinationState::Missing);
        assert_eq!(
            states[1],
            DestinationState::Missing,
            "directory at destination must not be treated as existing file"
        );

        match states[2] {
            DestinationState::Existing {
                source_modified: Some(s),
                destination_modified: Some(d),
                same_file: false,
            } => assert!(
                s < d,
                "expected source older than destination: {s:?} vs {d:?}"
            ),
            other => panic!("unexpected state[2]: {other:?}"),
        }

        match states[3] {
            DestinationState::Existing {
                source_modified: Some(s),
                destination_modified: Some(d),
                same_file: false,
            } => assert!(
                s > d,
                "expected source newer than destination: {s:?} vs {d:?}"
            ),
            other => panic!("unexpected state[3]: {other:?}"),
        }

        assert!(
            states[4].is_same_file(),
            "expected same_file == true for equivalent source/destination, got {:?}",
            states[4]
        );

        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert_eq!(
            inspect_destination_states(pairs, cancelled).await,
            Err(EngineError::Cancelled { job_id: 0 })
        );
    }

    #[tokio::test]
    async fn write_bytes_atomic_creates_parents_and_leaves_no_tmp() {
        let dir = TempDir::new().unwrap();
        let dst = dir.path().join("nested").join("reports").join("info.json");

        write_bytes_atomic(
            dst.clone(),
            b"{\"ok\":true}\n".to_vec(),
            RenameRetryConfig::platform_default(),
            CancellationToken::new(),
        )
        .await
        .expect("atomic write must succeed");

        assert_eq!(fs::read_to_string(&dst).unwrap(), "{\"ok\":true}\n");

        // Overwrite existing file cleanly without leaving temp files behind.
        write_bytes_atomic(
            dst.clone(),
            b"{\"ok\":2}\n".to_vec(),
            RenameRetryConfig::platform_default(),
            CancellationToken::new(),
        )
        .await
        .expect("atomic overwrite must succeed");
        assert_eq!(fs::read_to_string(&dst).unwrap(), "{\"ok\":2}\n");

        let report_dir = dst.parent().unwrap();
        let remaining_tmps: Vec<_> = fs::read_dir(report_dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| ffbach_core::is_ffbach_temp_path(&e.path()))
            .collect();
        assert!(
            remaining_tmps.is_empty(),
            "unexpected leftover temp files: {remaining_tmps:?}"
        );

        let cancel = CancellationToken::new();
        cancel.cancel();
        let cancelled_dst = report_dir.join("cancelled.json");
        assert_eq!(
            write_bytes_atomic(
                cancelled_dst.clone(),
                b"never".to_vec(),
                RenameRetryConfig::platform_default(),
                cancel,
            )
            .await,
            Err(EngineError::Cancelled { job_id: 0 })
        );
        assert!(!cancelled_dst.exists());
    }
}
