//! Pre-flight destination volume free-space probing (`GetDiskFreeSpaceExW` on Windows,
//! `libc::statvfs` on Unix) and per-volume batch demand aggregation.
//!
//! All blocking filesystem queries execute on `tokio::task::spawn_blocking`, never directly on
//! `tokio` async worker threads.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};

use ffbach_core::{
    BatchPlan, DiskSpaceReport, EstimatedSize, PlannedAction, VolumeDiskDemand, VolumeSpaceInfo,
    estimate_job_size, evaluate_disk_space,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio_util::sync::CancellationToken;

/// Errors returned when probing destination volume free space.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[non_exhaustive]
pub enum DiskSpaceError {
    #[error("disk-space check cancelled")]
    Cancelled,
    #[error("failed to query volume free space for {path:?}: {message}")]
    Io { path: PathBuf, message: String },
    #[error("volume free-space probing is not supported on this platform")]
    UnsupportedPlatform,
}

/// Combined result of a pre-flight batch disk-space check, pairing the pure [`DiskSpaceReport`]
/// with any non-fatal volume probe warnings (e.g. virtual/FUSE filesystems that do not report
/// capacity).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DiskSpaceCheckOutcome {
    pub report: DiskSpaceReport,
    pub probe_warnings: Vec<String>,
}

/// Walks up `path` until an existing directory is found (falling back to the current working
/// directory for relative paths whose parent directories do not exist yet).
pub(crate) fn resolve_existing_ancestor(path: &Path) -> io::Result<PathBuf> {
    let mut candidate = if path.as_os_str().is_empty() {
        std::env::current_dir()?
    } else {
        path.to_path_buf()
    };

    loop {
        match std::fs::metadata(&candidate) {
            Ok(meta) => {
                if meta.is_dir() {
                    return Ok(candidate);
                }
                if let Some(parent) = candidate.parent()
                    && !parent.as_os_str().is_empty()
                {
                    return Ok(parent.to_path_buf());
                }
                return std::env::current_dir();
            }
            Err(_) => match candidate.parent() {
                Some(parent) if !parent.as_os_str().is_empty() => {
                    candidate = parent.to_path_buf();
                }
                _ => return std::env::current_dir(),
            },
        }
    }
}

/// Synchronously probes free and total space on the volume hosting `path` (walking up to the
/// nearest existing ancestor directory when `path` does not exist yet).
///
/// Must only be called from blocking contexts (e.g. inside `tokio::task::spawn_blocking`).
pub fn probe_volume_space_blocking(path: &Path) -> Result<VolumeSpaceInfo, DiskSpaceError> {
    let existing_dir = resolve_existing_ancestor(path).map_err(|err| DiskSpaceError::Io {
        path: path.to_path_buf(),
        message: err.to_string(),
    })?;
    platform::probe_existing_dir(&existing_dir)
}

/// Asynchronously probes free and total space on the volume hosting `path` via `spawn_blocking`.
pub async fn probe_volume_space(path: PathBuf) -> Result<VolumeSpaceInfo, DiskSpaceError> {
    let path_for_err = path.clone();
    tokio::task::spawn_blocking(move || probe_volume_space_blocking(&path))
        .await
        .map_err(|err| DiskSpaceError::Io {
            path: path_for_err,
            message: format!("volume free-space probe task panicked: {err}"),
        })?
}

/// Evaluates pre-flight destination disk space for all active (non-skipped) jobs in `plan`,
/// grouping estimated output sizes by OS storage volume on `spawn_blocking`.
///
/// Non-fatal OS probe errors (e.g. exotic FUSE/virtual mounts) are recorded in
/// [`DiskSpaceCheckOutcome::probe_warnings`] rather than aborting the batch.
pub async fn check_batch_disk_space(
    plan: &BatchPlan,
    cancel: CancellationToken,
) -> Result<DiskSpaceCheckOutcome, DiskSpaceError> {
    check_batch_disk_space_with(plan, cancel, probe_volume_space_blocking).await
}

/// Like [`check_batch_disk_space`], but uses a caller-supplied blocking volume prober for
/// deterministic unit testing without depending on host disk capacity.
pub async fn check_batch_disk_space_with<F>(
    plan: &BatchPlan,
    cancel: CancellationToken,
    probe_fn: F,
) -> Result<DiskSpaceCheckOutcome, DiskSpaceError>
where
    F: Fn(&Path) -> Result<VolumeSpaceInfo, DiskSpaceError> + Send + 'static,
{
    if cancel.is_cancelled() {
        return Err(DiskSpaceError::Cancelled);
    }

    let job_entries: Vec<(PathBuf, EstimatedSize, bool)> = plan
        .jobs
        .iter()
        .filter(|job| {
            !matches!(
                job.action,
                PlannedAction::SkipExisting | PlannedAction::SkipUpToDate
            )
        })
        .filter_map(|job| {
            let dst = job.destination.as_local_path()?;
            let est = estimate_job_size(job);
            if est.size.is_zero() {
                return None;
            }
            let dir_key = dst
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(dst)
                .to_path_buf();
            Some((dir_key, est.size, est.used_fallback))
        })
        .collect();

    if job_entries.is_empty() {
        return Ok(DiskSpaceCheckOutcome::default());
    }

    let cancel_inner = cancel.clone();
    tokio::task::spawn_blocking(move || {
        let mut dir_cache: HashMap<PathBuf, Result<VolumeSpaceInfo, String>> = HashMap::new();
        let mut demands: Vec<VolumeDiskDemand> = Vec::new();
        let mut volume_idx: HashMap<String, usize> = HashMap::new();
        let mut probe_warnings: Vec<String> = Vec::new();

        for (dir_key, est_size, used_fallback) in job_entries {
            if cancel_inner.is_cancelled() {
                return Err(DiskSpaceError::Cancelled);
            }

            let vol_result = match dir_cache.get(&dir_key) {
                Some(cached) => cached.clone(),
                None => match probe_fn(&dir_key) {
                    Ok(info) => {
                        dir_cache.insert(dir_key, Ok(info.clone()));
                        Ok(info)
                    }
                    Err(DiskSpaceError::Cancelled) => return Err(DiskSpaceError::Cancelled),
                    Err(err) => {
                        let msg = err.to_string();
                        probe_warnings.push(format!(
                            "could not query free disk space for '{}': {msg}",
                            dir_key.display()
                        ));
                        dir_cache.insert(dir_key, Err(msg.clone()));
                        Err(msg)
                    }
                },
            };

            let Ok(volume) = vol_result else {
                continue;
            };

            if let Some(&idx) = volume_idx.get(&volume.volume_id) {
                let demand = &mut demands[idx];
                demand.estimated = demand.estimated.saturating_add(est_size);
                demand.job_count += 1;
                if used_fallback {
                    demand.fallback_jobs += 1;
                }
            } else {
                let idx = demands.len();
                volume_idx.insert(volume.volume_id.clone(), idx);
                demands.push(VolumeDiskDemand {
                    volume,
                    estimated: est_size,
                    job_count: 1,
                    fallback_jobs: usize::from(used_fallback),
                });
            }
        }

        let report = evaluate_disk_space(&demands);
        Ok(DiskSpaceCheckOutcome {
            report,
            probe_warnings,
        })
    })
    .await
    .map_err(|err| DiskSpaceError::Io {
        path: PathBuf::new(),
        message: format!("disk-space check task panicked: {err}"),
    })?
}

#[cfg(windows)]
mod platform {
    use std::ffi::OsString;
    use std::io;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::path::Path;

    use ffbach_core::VolumeSpaceInfo;
    use windows_sys::Win32::Foundation::FALSE;
    use windows_sys::Win32::Storage::FileSystem::{
        GetDiskFreeSpaceExW, GetVolumeNameForVolumeMountPointW, GetVolumePathNameW,
    };

    use super::DiskSpaceError;

    fn encode_wide_nul(path: &Path) -> Vec<u16> {
        path.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    fn decode_wide_nul(buf: &[u16]) -> String {
        let len = buf.iter().position(|&ch| ch == 0).unwrap_or(buf.len());
        OsString::from_wide(&buf[..len])
            .to_string_lossy()
            .into_owned()
    }

    pub(super) fn probe_existing_dir(
        existing_dir: &Path,
    ) -> Result<VolumeSpaceInfo, DiskSpaceError> {
        let wide_path = encode_wide_nul(existing_dir);

        let mut free_available: u64 = 0;
        let mut total_bytes: u64 = 0;
        let mut total_free: u64 = 0;

        // SAFETY: `wide_path` is a NUL-terminated UTF-16 string alive for the duration of the call,
        // and all three output pointers reference valid, aligned, stack-allocated `u64` variables.
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide_path.as_ptr(),
                &raw mut free_available,
                &raw mut total_bytes,
                &raw mut total_free,
            )
        };
        if ok == FALSE {
            let err = io::Error::last_os_error();
            return Err(DiskSpaceError::Io {
                path: existing_dir.to_path_buf(),
                message: format!("GetDiskFreeSpaceExW failed: {err}"),
            });
        }

        let mount_buf_len = wide_path.len().saturating_add(260).max(1024);
        let mut mount_buf = vec![0u16; mount_buf_len];
        // SAFETY: `wide_path` is a NUL-terminated UTF-16 path and `mount_buf` is a writable
        // buffer of length `mount_buf.len()` `u16` elements (`u32` capacity).
        let mount_ok = unsafe {
            GetVolumePathNameW(
                wide_path.as_ptr(),
                mount_buf.as_mut_ptr(),
                mount_buf.len() as u32,
            )
        };

        let mount_point = if mount_ok != FALSE {
            let decoded = decode_wide_nul(&mount_buf);
            if decoded.is_empty() {
                existing_dir.display().to_string()
            } else {
                decoded
            }
        } else {
            existing_dir.display().to_string()
        };

        let volume_id = if mount_ok != FALSE {
            let mut guid_buf = [0u16; 64];
            // SAFETY: `mount_buf` contains a NUL-terminated volume mount path populated by
            // `GetVolumePathNameW`, and `guid_buf` is a writable 64-element UTF-16 buffer.
            let guid_ok = unsafe {
                GetVolumeNameForVolumeMountPointW(
                    mount_buf.as_ptr(),
                    guid_buf.as_mut_ptr(),
                    guid_buf.len() as u32,
                )
            };
            if guid_ok != FALSE {
                let guid = decode_wide_nul(&guid_buf);
                if guid.is_empty() {
                    mount_point.to_ascii_uppercase()
                } else {
                    guid
                }
            } else {
                mount_point.to_ascii_uppercase()
            }
        } else {
            mount_point.to_ascii_uppercase()
        };

        Ok(VolumeSpaceInfo {
            volume_id,
            mount_point,
            available_bytes: free_available,
            total_bytes: Some(total_bytes),
        })
    }
}

#[cfg(unix)]
mod platform {
    use std::ffi::CString;
    use std::io;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::MetadataExt;
    use std::path::Path;

    use ffbach_core::VolumeSpaceInfo;

    use super::DiskSpaceError;

    fn statvfs_u64<T: TryInto<u64>>(value: T) -> u64 {
        value.try_into().unwrap_or(0)
    }

    pub(super) fn probe_existing_dir(
        existing_dir: &Path,
    ) -> Result<VolumeSpaceInfo, DiskSpaceError> {
        let c_path = CString::new(existing_dir.as_os_str().as_bytes()).map_err(|err| {
            DiskSpaceError::Io {
                path: existing_dir.to_path_buf(),
                message: format!("path contains interior NUL byte: {err}"),
            }
        })?;

        // SAFETY: `libc::statvfs` is a C POD struct whose all-zero bit pattern is valid prior to
        // calling `libc::statvfs(c_path, &mut stat)`.
        let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
        // SAFETY: `c_path` is a valid NUL-terminated byte string and `&mut stat` points to an
        // initialized `libc::statvfs` struct.
        let rc = unsafe { libc::statvfs(c_path.as_ptr(), &raw mut stat) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            return Err(DiskSpaceError::Io {
                path: existing_dir.to_path_buf(),
                message: format!("statvfs failed: {err}"),
            });
        }

        let frsize = statvfs_u64(stat.f_frsize);
        let bsize = statvfs_u64(stat.f_bsize);
        let block_size = if frsize > 0 { frsize } else { bsize };
        let bavail = statvfs_u64(stat.f_bavail);
        let blocks = statvfs_u64(stat.f_blocks);

        let available_bytes = bavail.saturating_mul(block_size);
        let total_bytes = Some(blocks.saturating_mul(block_size));

        let meta = std::fs::metadata(existing_dir).map_err(|err| DiskSpaceError::Io {
            path: existing_dir.to_path_buf(),
            message: format!("failed to read directory metadata: {err}"),
        })?;
        let dev = meta.dev();
        let volume_id = format!("dev:{dev}");

        let mut mount_root = existing_dir
            .canonicalize()
            .unwrap_or_else(|_| existing_dir.to_path_buf());
        while let Some(parent) = mount_root.parent() {
            if parent == mount_root {
                break;
            }
            match std::fs::metadata(parent) {
                Ok(parent_meta) if parent_meta.dev() == dev => {
                    mount_root = parent.to_path_buf();
                }
                _ => break,
            }
        }

        Ok(VolumeSpaceInfo {
            volume_id,
            mount_point: mount_root.display().to_string(),
            available_bytes,
            total_bytes,
        })
    }
}

#[cfg(not(any(windows, unix)))]
mod platform {
    use std::path::Path;

    use ffbach_core::VolumeSpaceInfo;

    use super::DiskSpaceError;

    pub(super) fn probe_existing_dir(
        _existing_dir: &Path,
    ) -> Result<VolumeSpaceInfo, DiskSpaceError> {
        Err(DiskSpaceError::UnsupportedPlatform)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ffbach_core::{
        AudioProbe, ConversionPlan, DiskSpaceStatus, IoEndpoint, PlannedJob, ProbeSource,
        SampleFormat,
    };

    use super::*;

    fn dummy_probe(duration_secs: f64, file_size_bytes: u64) -> AudioProbe {
        AudioProbe {
            codec: "pcm_s16le".to_string(),
            is_lossy: false,
            container: "wav".to_string(),
            sample_rate: 48_000,
            channels: 2,
            channel_layout: Some("stereo".to_string()),
            sample_format: Some(SampleFormat::Int(16)),
            bitrate_bps: Some(1_536_000),
            duration_secs: Some(duration_secs),
            file_size_bytes,
            has_video_track: false,
            cover_art: None,
            mp4_faststart: None,
            probe_source: ProbeSource::Native,
        }
    }

    fn wav_job(job_id: u64, dst: &str, duration_secs: f64) -> PlannedJob {
        PlannedJob {
            job_id,
            source: IoEndpoint::local_path(format!("in/t{job_id}.wav")),
            destination: IoEndpoint::local_path(dst),
            probe: dummy_probe(duration_secs, 1_920_044),
            action: PlannedAction::Convert(ConversionPlan {
                encoder: "pcm_s16le".to_string(),
                container: "wav".to_string(),
                sample_rate: 48_000,
                channels: 2,
                sample_format: Some(SampleFormat::Int(16)),
                bitrate_bps: None,
                compression: None,
                filter_chain: vec![],
                codec_args: vec![],
                strip_cover: true,
                copy_cover_stream_index: None,
                two_pass_loudnorm: false,
            }),
            in_place: false,
            delete_source_after: false,
            estimated_weight: duration_secs,
            warnings: vec![],
            decision_notes: vec![],
        }
    }

    #[tokio::test]
    async fn check_batch_disk_space_aggregates_volumes_skips_inactive_and_handles_probe_warnings() {
        let mut skipped = wav_job(3, "/broken/out/skipped.wav", 10.0);
        skipped.action = PlannedAction::SkipExisting;

        let plan = BatchPlan {
            jobs: vec![
                // Two jobs in the same directory on vol-a -> single probe call, combined ~3.84 MB
                wav_job(1, "/vol_a/out/a1.wav", 10.0),
                wav_job(2, "/vol_a/out/a2.wav", 10.0),
                // Skipped job must be ignored completely (never probed)
                skipped,
                // Job on another subdir of vol-a -> shares volume_id "vol-a"
                wav_job(4, "/vol_a/sub/a3.wav", 10.0),
                // Job on vol-b with tight space
                wav_job(5, "/vol_b/out/b1.wav", 10.0),
                // Two jobs in a failing FUSE dir -> only 1 warning emitted thanks to dir cache
                wav_job(6, "/fuse_err/f1.wav", 10.0),
                wav_job(7, "/fuse_err/f2.wav", 10.0),
            ],
            warnings: vec![],
        };

        let probe_calls = Arc::new(AtomicUsize::new(0));
        let calls_ref = Arc::clone(&probe_calls);

        let outcome =
            check_batch_disk_space_with(&plan, CancellationToken::new(), move |dir: &Path| {
                calls_ref.fetch_add(1, Ordering::SeqCst);
                let s = dir.to_string_lossy().replace('\\', "/");
                if s.starts_with("/vol_a") {
                    // 3 x 1.92 MB = ~5.76 MB expected, only 4.0 MB available -> Insufficient
                    Ok(VolumeSpaceInfo {
                        volume_id: "vol-a".to_string(),
                        mount_point: "/vol_a".to_string(),
                        available_bytes: 4_000_000,
                        total_bytes: Some(100_000_000),
                    })
                } else if s.starts_with("/vol_b") {
                    // 1 x 1.92 MB expected, ~1.96 MB max, 1.94 MB available -> Tight
                    Ok(VolumeSpaceInfo {
                        volume_id: "vol-b".to_string(),
                        mount_point: "/vol_b".to_string(),
                        available_bytes: 1_940_000,
                        total_bytes: Some(100_000_000),
                    })
                } else {
                    Err(DiskSpaceError::Io {
                        path: dir.to_path_buf(),
                        message: "ENOSYS".to_string(),
                    })
                }
            })
            .await
            .expect("check_batch_disk_space_with must not hard-fail on probe warning");

        // 4 unique active dirs: /vol_a/out, /vol_a/sub, /vol_b/out, /fuse_err
        assert_eq!(probe_calls.load(Ordering::SeqCst), 4);
        assert_eq!(outcome.probe_warnings.len(), 1);
        assert!(outcome.probe_warnings[0].contains("ENOSYS"));

        assert_eq!(outcome.report.status, DiskSpaceStatus::Insufficient);
        assert_eq!(outcome.report.volumes.len(), 2);

        let vol_a = &outcome.report.volumes[0];
        assert_eq!(vol_a.volume.volume_id, "vol-a");
        assert_eq!(vol_a.job_count, 3);
        assert_eq!(vol_a.status, DiskSpaceStatus::Insufficient);
        assert!(vol_a.shortfall_bytes > 1_700_000);

        let vol_b = &outcome.report.volumes[1];
        assert_eq!(vol_b.volume.volume_id, "vol-b");
        assert_eq!(vol_b.job_count, 1);
        assert_eq!(vol_b.status, DiskSpaceStatus::Tight);
        assert_eq!(vol_b.shortfall_bytes, 0);
    }

    #[tokio::test]
    async fn check_batch_disk_space_respects_cancellation_and_empty_active_jobs() {
        let cancel = CancellationToken::new();
        cancel.cancel();

        let plan = BatchPlan {
            jobs: vec![wav_job(1, "/vol_a/out/a1.wav", 10.0)],
            warnings: vec![],
        };
        let err = check_batch_disk_space_with(&plan, cancel, |_| {
            panic!("prober must not be invoked when already cancelled")
        })
        .await
        .expect_err("cancelled token must return Cancelled");
        assert_eq!(err, DiskSpaceError::Cancelled);

        // All-skipped batch returns empty Ok outcome without invoking prober.
        let mut skipped = wav_job(1, "/vol_a/out/a1.wav", 10.0);
        skipped.action = PlannedAction::SkipUpToDate;
        let skip_plan = BatchPlan {
            jobs: vec![skipped],
            warnings: vec![],
        };
        let outcome = check_batch_disk_space_with(&skip_plan, CancellationToken::new(), |_| {
            panic!("prober must not be invoked for all-skipped batch")
        })
        .await
        .expect("all-skipped batch succeeds");
        assert_eq!(outcome.report.status, DiskSpaceStatus::Ok);
        assert!(outcome.report.volumes.is_empty());
        assert!(outcome.probe_warnings.is_empty());
    }
}
