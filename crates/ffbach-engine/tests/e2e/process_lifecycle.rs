use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use ffbach_core::{
    AudioProbe, BatchEvent, ConversionPlan, IoEndpoint, PlannedAction, PlannedJob, ProbeSource,
    SampleFormat, is_ffbach_temp_path,
};
use ffbach_engine::{
    AudioEngine, AudioProber, EngineError, FfmpegAudioEngine, JobObjectStatus, LocalAudioProber,
    ProbeError, ProcessSupervisor, ShutdownController, ShutdownReason, is_process_alive,
};
use ffbach_testkit::{FixtureSet, shared_e2e_suite, shared_long_wav};
use tempfile::TempDir;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

struct LifecycleFixtures {
    suite: &'static FixtureSet,
    long_wav_48k: PathBuf,
}

fn shared_fixtures() -> &'static LifecycleFixtures {
    static FIXTURES: OnceLock<LifecycleFixtures> = OnceLock::new();
    FIXTURES.get_or_init(|| LifecycleFixtures {
        suite: shared_e2e_suite(),
        long_wav_48k: shared_long_wav(15, 777),
    })
}

fn synthetic_wav_probe(path: &Path, sample_rate: u32, duration_secs: f64) -> AudioProbe {
    let file_size_bytes = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    AudioProbe {
        codec: "pcm_s16le".to_string(),
        is_lossy: false,
        container: "wav".to_string(),
        sample_rate,
        channels: 2,
        channel_layout: Some("stereo".to_string()),
        sample_format: Some(SampleFormat::Int(16)),
        bitrate_bps: Some(u64::from(sample_rate) * 2 * 16),
        duration_secs: Some(duration_secs),
        file_size_bytes,
        has_video_track: false,
        cover_art: None,
        mp4_faststart: None,
        probe_source: ProbeSource::Native,
    }
}

fn make_paced_flac_job(job_id: u64, source: &Path, destination: &Path) -> PlannedJob {
    PlannedJob {
        job_id,
        source: IoEndpoint::local_path(source),
        destination: IoEndpoint::local_path(destination),
        probe: synthetic_wav_probe(source, 48_000, 15.0),
        action: PlannedAction::Convert(ConversionPlan {
            encoder: "flac".to_string(),
            container: "flac".to_string(),
            sample_rate: 48_000,
            channels: 2,
            sample_format: Some(SampleFormat::Int(16)),
            bitrate_bps: None,
            compression: Some(5),
            // `arealtime` paces encoding to 1x wall-clock speed so cancellation deterministically
            // interrupts active FFmpeg children mid-encode without spinning CPU.
            filter_chain: vec![
                "arealtime".to_string(),
                "aresample=osr=48000:osf=s16".to_string(),
            ],
            codec_args: vec!["-compression_level".to_string(), "5".to_string()],
            strip_cover: true,
            copy_cover_stream_index: None,
            two_pass_loudnorm: false,
        }),
        in_place: false,
        delete_source_after: false,
        estimated_weight: 15.0,
        warnings: vec![],
        decision_notes: vec![],
    }
}

fn make_fast_flac_job(job_id: u64, source: &Path, destination: &Path) -> PlannedJob {
    PlannedJob {
        job_id,
        source: IoEndpoint::local_path(source),
        destination: IoEndpoint::local_path(destination),
        probe: synthetic_wav_probe(source, 44_100, 1.0),
        action: PlannedAction::Convert(ConversionPlan {
            encoder: "flac".to_string(),
            container: "flac".to_string(),
            sample_rate: 44_100,
            channels: 2,
            sample_format: Some(SampleFormat::Int(16)),
            bitrate_bps: None,
            compression: Some(5),
            filter_chain: vec!["aresample=osr=44100:osf=s16".to_string()],
            codec_args: vec!["-compression_level".to_string(), "5".to_string()],
            strip_cover: true,
            copy_cover_stream_index: None,
            two_pass_loudnorm: false,
        }),
        in_place: false,
        delete_source_after: false,
        estimated_weight: 1.0,
        warnings: vec![],
        decision_notes: vec![],
    }
}

fn list_ffbach_temps(dir: &Path) -> Vec<PathBuf> {
    fs::read_dir(dir)
        .expect("read dir for temp files")
        .map(|entry| entry.expect("dir entry").path())
        .filter(|path| is_ffbach_temp_path(path))
        .collect()
}

fn assert_no_ffbach_temps(dir: &Path) {
    let leftover = list_ffbach_temps(dir);
    assert!(
        leftover.is_empty(),
        "expected zero .ffbach.*.tmp.* files in {dir:?}, found: {leftover:?}"
    );
}

async fn wait_until<F>(timeout: Duration, mut pred: F) -> bool
where
    F: FnMut() -> bool,
{
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if pred() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    pred()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn e2e_cancel_mid_encode_leaves_zero_tmp_and_zero_orphan_ffmpeg() {
    let fixtures = shared_fixtures();
    let out_dir = TempDir::new().expect("output temp dir");

    let controller = ShutdownController::new();
    let _signal_guard = controller.spawn_signal_listener();

    let supervisor = Arc::new(ProcessSupervisor::new());
    let engine =
        Arc::new(FfmpegAudioEngine::new().with_process_supervisor(Arc::clone(&supervisor)));

    // Pre-existing sentinel file at job 1's destination must remain untouched on cancellation.
    let sentinel_dst = out_dir.path().join("job_1.flac");
    fs::write(&sentinel_dst, b"sentinel-original-bytes").expect("write sentinel");

    let mut handles = Vec::new();
    let (tx, mut rx) = mpsc::channel(64);

    for job_id in 1..=4_u64 {
        let dst = out_dir.path().join(format!("job_{job_id}.flac"));
        let job = make_paced_flac_job(job_id, &fixtures.long_wav_48k, &dst);
        let engine = Arc::clone(&engine);
        let cancel = controller.token();
        let tx = tx.clone();
        handles.push(tokio::spawn(async move {
            (job_id, engine.execute_job(&job, None, cancel, tx).await)
        }));
    }
    drop(tx);

    // Wait until all 4 FFmpeg children are actively running and at least one `.tmp` exists on disk.
    let all_active = wait_until(Duration::from_secs(10), || {
        supervisor.active_child_pids().len() == 4 && !list_ffbach_temps(out_dir.path()).is_empty()
    })
    .await;
    assert!(
        all_active,
        "expected 4 active ffmpeg processes and temp files before cancel; pids={:?}, temps={:?}",
        supervisor.active_child_pids(),
        list_ffbach_temps(out_dir.path())
    );

    let active_pids = supervisor.active_child_pids();
    assert_eq!(active_pids.len(), 4);
    for &pid in &active_pids {
        assert!(
            is_process_alive(pid),
            "expected spawned ffmpeg pid {pid} to be alive before cancellation"
        );
    }

    // Trigger Ctrl+C cancellation through ShutdownController.
    controller.cancel_with(ShutdownReason::CtrlC);
    assert_eq!(controller.reason(), Some(ShutdownReason::CtrlC));

    for handle in handles {
        let (job_id, res) = handle.await.expect("job task must not panic");
        assert_eq!(
            res,
            Err(EngineError::Cancelled { job_id }),
            "in-flight job {job_id} must report Cancelled"
        );
    }

    // Drain events cleanly.
    while rx.recv().await.is_some() {}

    assert!(
        supervisor.active_child_pids().is_empty(),
        "supervisor must track zero active child PIDs after cancellation"
    );
    assert!(
        supervisor.active_temp_paths().is_empty(),
        "supervisor must track zero active temp paths after cancellation"
    );

    // Confirm every single spawned `ffmpeg` PID is completely dead at the OS level.
    for pid in active_pids {
        assert!(
            !is_process_alive(pid),
            "orphan ffmpeg process detected after cancellation: pid={pid}"
        );
    }

    assert_no_ffbach_temps(out_dir.path());
    assert_eq!(
        fs::read(&sentinel_dst).expect("sentinel must still exist"),
        b"sentinel-original-bytes",
        "pre-existing destination must never be modified by a cancelled job"
    );
    for job_id in 2..=4_u64 {
        assert!(
            !out_dir.path().join(format!("job_{job_id}.flac")).exists(),
            "cancelled job {job_id} must not commit a partial destination file"
        );
    }
}

#[cfg(windows)]
#[tokio::test]
async fn e2e_win32_job_object_kills_child_on_close() {
    use std::process::Stdio;
    use tokio::process::Command;

    let supervisor = ProcessSupervisor::new();
    if let JobObjectStatus::Fallback { reason } = supervisor.job_object_status() {
        // If an external sandbox blocks nested Win32 Job Objects, the fallback path must still be
        // non-fatal (tested explicitly in `e2e_job_object_fallback_non_fatal_and_debug_warning`).
        eprintln!(
            "Skipping direct Win32 Job Object kill-on-close assertion due to host sandbox: {reason}"
        );
        return;
    }
    assert_eq!(supervisor.job_object_status(), JobObjectStatus::Active);

    // Spawn a long-running real `ffmpeg` with `kill_on_drop(false)` so ONLY closing the Win32 Job
    // Object handle can terminate it.
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-re",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=stereo",
            "-t",
            "30",
            "-f",
            "null",
            "-",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(false)
        .spawn()
        .expect("spawn long-running ffmpeg for Job Object test");

    let pid = child.id().expect("spawned ffmpeg must have a PID");
    let tree_guard = match supervisor.supervise_child(&child) {
        Ok(Some(guard)) => guard,
        Ok(None) => {
            let _ = child.kill().await;
            panic!("Windows supervise_child must return a ChildTreeGuard when Job Objects succeed");
        }
        Err(reason) => {
            let _ = child.kill().await;
            eprintln!(
                "Skipping direct Win32 Job Object kill-on-close assertion because AssignProcessToJobObject was blocked by host sandbox: {reason}"
            );
            return;
        }
    };

    assert!(
        is_process_alive(pid),
        "ffmpeg pid {pid} should be alive right after Job Object assignment"
    );

    // Drop the per-child tree guard (terminating and closing the Win32 Job Object handle with
    // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE) WITHOUT calling `child.kill()`.
    drop(tree_guard);

    let wait_res = tokio::time::timeout(Duration::from_secs(5), child.wait())
        .await
        .expect("Win32 JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE must terminate child promptly");
    assert!(
        wait_res.is_ok(),
        "waiting on kernel-terminated child failed: {wait_res:?}"
    );

    let exited = wait_until(Duration::from_secs(2), || !is_process_alive(pid)).await;
    assert!(
        exited,
        "ffmpeg pid {pid} must not remain alive after Job Object handle closed"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn e2e_job_object_fallback_non_fatal_and_debug_warning() {
    let fixtures = shared_fixtures();
    let out_dir = TempDir::new().expect("output temp dir");

    // 1. `--debug` enabled + simulated Job Object fallback: conversions must succeed (non-fatal)
    //    and emit a single deduplicated BatchEvent::Warning across multiple jobs.
    let debug_supervisor = Arc::new(ProcessSupervisor::with_simulated_fallback(
        "AssignProcessToJobObject blocked by sandbox",
    ));
    let debug_engine = FfmpegAudioEngine::new()
        .with_process_supervisor(Arc::clone(&debug_supervisor))
        .with_debug(true);

    assert!(debug_engine.is_debug());
    assert_eq!(
        debug_engine.job_object_status(),
        JobObjectStatus::Fallback {
            reason: "AssignProcessToJobObject blocked by sandbox".to_string(),
        }
    );

    let (tx, mut rx) = mpsc::channel(32);
    for job_id in 1..=2_u64 {
        let dst = out_dir.path().join(format!("fallback_debug_{job_id}.flac"));
        let job = make_fast_flac_job(job_id, &fixtures.suite.wav_16b_44k1_stereo, &dst);
        debug_engine
            .execute_job(&job, None, CancellationToken::new(), tx.clone())
            .await
            .expect("fallback mode must remain non-fatal for conversion");
        assert!(dst.exists(), "fallback output {dst:?} must be committed");
    }
    drop(tx);

    let mut debug_warnings = Vec::new();
    while let Some(ev) = rx.recv().await {
        if let BatchEvent::Warning { job_id, message } = ev {
            debug_warnings.push((job_id, message));
        }
    }
    assert_eq!(
        debug_warnings.len(),
        1,
        "expected exactly one deduplicated fallback warning under --debug, got: {debug_warnings:?}"
    );
    assert_eq!(debug_warnings[0].0, None);
    assert!(
        debug_warnings[0].1.contains("Win32 Job Object")
            && debug_warnings[0]
                .1
                .contains("AssignProcessToJobObject blocked by sandbox"),
        "unexpected warning text: {:?}",
        debug_warnings[0].1
    );

    // Cancellation in fallback mode must STILL terminate `ffmpeg` and delete `.tmp` cleanly.
    let cancel = CancellationToken::new();
    let cancel_dst = out_dir.path().join("fallback_cancelled.flac");
    let cancel_job = make_paced_flac_job(3, &fixtures.long_wav_48k, &cancel_dst);
    let (tx_cancel, _rx_cancel) = mpsc::channel(8);
    let engine_clone = debug_engine.clone();
    let cancel_clone = cancel.clone();
    let handle = tokio::spawn(async move {
        engine_clone
            .execute_job(&cancel_job, None, cancel_clone, tx_cancel)
            .await
    });

    let started = wait_until(Duration::from_secs(10), || {
        !debug_supervisor.active_child_pids().is_empty()
    })
    .await;
    assert!(started, "fallback job failed to start ffmpeg");
    let pids = debug_supervisor.active_child_pids();
    cancel.cancel();

    assert_eq!(
        handle.await.expect("join fallback cancel task"),
        Err(EngineError::Cancelled { job_id: 3 })
    );
    for pid in pids {
        assert!(
            !is_process_alive(pid),
            "fallback cancellation left orphan ffmpeg pid={pid}"
        );
    }
    assert!(!cancel_dst.exists());
    assert_no_ffbach_temps(out_dir.path());

    // 2. `--debug` disabled + simulated fallback: conversion succeeds with ZERO fallback warnings.
    let quiet_supervisor = Arc::new(ProcessSupervisor::with_simulated_fallback(
        "AssignProcessToJobObject blocked by sandbox",
    ));
    let quiet_engine = FfmpegAudioEngine::new()
        .with_process_supervisor(quiet_supervisor)
        .with_debug(false);
    assert!(!quiet_engine.is_debug());

    let (tx_quiet, mut rx_quiet) = mpsc::channel(16);
    let quiet_dst = out_dir.path().join("fallback_quiet.flac");
    let quiet_job = make_fast_flac_job(4, &fixtures.suite.wav_16b_44k1_stereo, &quiet_dst);
    quiet_engine
        .execute_job(&quiet_job, None, CancellationToken::new(), tx_quiet)
        .await
        .expect("quiet fallback conversion must succeed");

    let mut quiet_warnings = Vec::new();
    while let Some(ev) = rx_quiet.recv().await {
        if let BatchEvent::Warning { message, .. } = ev {
            quiet_warnings.push(message);
        }
    }
    assert!(
        quiet_warnings.is_empty(),
        "expected zero fallback warnings when --debug is false, got: {quiet_warnings:?}"
    );
    assert!(quiet_dst.exists());
    assert_no_ffbach_temps(out_dir.path());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn e2e_aborted_task_cleans_up_child_and_tmp() {
    let fixtures = shared_fixtures();
    let out_dir = TempDir::new().expect("output temp dir");

    let supervisor = Arc::new(ProcessSupervisor::new());
    let engine = FfmpegAudioEngine::new().with_process_supervisor(Arc::clone(&supervisor));

    let dst = out_dir.path().join("aborted.flac");
    let job = make_paced_flac_job(99, &fixtures.long_wav_48k, &dst);
    let (tx, _rx) = mpsc::channel(8);

    let handle = tokio::spawn(async move {
        engine
            .execute_job(&job, None, CancellationToken::new(), tx)
            .await
    });

    let active = wait_until(Duration::from_secs(10), || {
        supervisor.active_child_pids().len() == 1 && !list_ffbach_temps(out_dir.path()).is_empty()
    })
    .await;
    assert!(active, "expected active ffmpeg and temp file before abort");

    let pid = supervisor.active_child_pids()[0];
    assert!(is_process_alive(pid));

    // Abruptly abort the Tokio task without cooperative token cancellation.
    handle.abort();
    let join_err = handle
        .await
        .expect_err("aborted task must return JoinError");
    assert!(join_err.is_cancelled());

    let child_dead = wait_until(Duration::from_secs(5), || !is_process_alive(pid)).await;
    assert!(
        child_dead,
        "aborted task left orphan ffmpeg process alive: pid={pid}"
    );
    assert!(supervisor.active_child_pids().is_empty());
    assert!(supervisor.active_temp_paths().is_empty());
    assert_no_ffbach_temps(out_dir.path());
    assert!(!dst.exists(), "aborted task must not commit destination");
}

#[tokio::test]
async fn e2e_stream_copy_cancel_removes_tmp() {
    let fixtures = shared_fixtures();
    let out_dir = TempDir::new().expect("output temp dir");

    let supervisor = Arc::new(ProcessSupervisor::new());
    let engine = FfmpegAudioEngine::new().with_process_supervisor(Arc::clone(&supervisor));

    let dst = out_dir.path().join("cancelled_copy.wav");
    let job = PlannedJob {
        job_id: 55,
        source: IoEndpoint::local_path(&fixtures.long_wav_48k),
        destination: IoEndpoint::local_path(&dst),
        probe: synthetic_wav_probe(&fixtures.long_wav_48k, 48_000, 15.0),
        action: PlannedAction::StreamCopyFile,
        in_place: false,
        delete_source_after: false,
        estimated_weight: 15.0,
        warnings: vec![],
        decision_notes: vec![],
    };

    let cancel = CancellationToken::new();
    cancel.cancel();
    let (tx, _rx) = mpsc::channel(8);

    let err = engine
        .execute_job(&job, None, cancel, tx)
        .await
        .expect_err("cancelled StreamCopyFile must return Cancelled");
    assert_eq!(err, EngineError::Cancelled { job_id: 55 });
    assert!(!dst.exists());
    assert!(supervisor.active_temp_paths().is_empty());
    assert_no_ffbach_temps(out_dir.path());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "heavy concurrent process lifecycle cancellation stress test"]
async fn stress_repeated_concurrent_cancellations_zero_orphans() {
    let fixtures = shared_fixtures();
    let out_dir = TempDir::new().expect("stress output temp dir");

    let supervisor = Arc::new(ProcessSupervisor::new());
    let engine =
        Arc::new(FfmpegAudioEngine::new().with_process_supervisor(Arc::clone(&supervisor)));

    let mut all_seen_pids = HashSet::new();

    for round in 0..3_u64 {
        let controller = ShutdownController::new();
        let (tx, _rx) = mpsc::channel(128);
        let mut handles = Vec::new();

        for idx in 0..8_u64 {
            let job_id = round * 100 + idx + 1;
            let dst = out_dir.path().join(format!("stress_r{round}_j{idx}.flac"));
            let job = make_paced_flac_job(job_id, &fixtures.long_wav_48k, &dst);
            let engine = Arc::clone(&engine);
            let cancel = controller.token();
            let tx = tx.clone();
            handles.push(tokio::spawn(async move {
                engine.execute_job(&job, None, cancel, tx).await
            }));
        }
        drop(tx);

        let spawned = wait_until(Duration::from_secs(15), || {
            let pids = supervisor.active_child_pids();
            for &pid in &pids {
                all_seen_pids.insert(pid);
            }
            pids.len() >= 6 && !list_ffbach_temps(out_dir.path()).is_empty()
        })
        .await;
        assert!(
            spawned,
            "round {round}: expected concurrent ffmpeg workers to start; active_pids={:?}",
            supervisor.active_child_pids()
        );

        for pid in supervisor.active_child_pids() {
            all_seen_pids.insert(pid);
        }

        controller.cancel_with(ShutdownReason::CtrlC);

        for handle in handles {
            let res = handle.await.expect("stress worker must not panic");
            assert!(
                matches!(res, Err(EngineError::Cancelled { .. })),
                "round {round}: expected Cancelled, got {res:?}"
            );
        }

        assert!(
            supervisor.active_child_pids().is_empty(),
            "round {round}: active_child_pids must be empty after cancellation"
        );
        assert!(
            supervisor.active_temp_paths().is_empty(),
            "round {round}: active_temp_paths must be empty after cancellation"
        );
        assert_no_ffbach_temps(out_dir.path());
    }

    assert!(
        !all_seen_pids.is_empty(),
        "stress test must observe spawned ffmpeg PIDs"
    );
    for pid in all_seen_pids {
        assert!(
            !is_process_alive(pid),
            "stress test detected orphan ffmpeg process: pid={pid}"
        );
    }
}

#[tokio::test]
async fn local_prober_cancels_inflight_ffprobe_without_orphans() {
    let dir = TempDir::new().expect("create temp dir");
    // `.mkv` routes directly to the `ffprobe` fallback path without requiring valid media bytes.
    let mkv_stub = dir.path().join("slow_probe.mkv");
    fs::write(&mkv_stub, b"stub-mkv-for-cancel-test").expect("write mkv stub");

    // Cross-platform slow fake `ffprobe` backed by paced `ffmpeg` (`arealtime`, ~0% CPU).
    #[cfg(windows)]
    let fake_ffprobe = {
        let script = dir.path().join("fake_ffprobe.cmd");
        fs::write(
            &script,
            "@ffmpeg -hide_banner -nostdin -v error -f lavfi -i anullsrc=r=8000:d=15 -af arealtime -f null -\r\n",
        )
        .expect("write fake_ffprobe.cmd");
        script
    };

    #[cfg(unix)]
    let fake_ffprobe = {
        use std::os::unix::fs::PermissionsExt;
        let script = dir.path().join("fake_ffprobe.sh");
        fs::write(
            &script,
            "#!/bin/sh\nexec ffmpeg -hide_banner -nostdin -v error -f lavfi -i anullsrc=r=8000:d=15 -af arealtime -f null -\n",
        )
        .expect("write fake_ffprobe.sh");
        let mut perms = fs::metadata(&script).expect("stat script").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&script, perms).expect("chmod +x script");
        script
    };

    let supervisor = Arc::new(ProcessSupervisor::new());
    let prober = LocalAudioProber::with_ffprobe_path(&fake_ffprobe)
        .with_process_supervisor(Arc::clone(&supervisor));
    let endpoint = IoEndpoint::local_path(&mkv_stub);
    let cancel = CancellationToken::new();

    let started = Instant::now();
    let probe_cancel = cancel.clone();
    let probe_endpoint = endpoint.clone();
    let handle = tokio::spawn(async move {
        prober
            .probe_cancellable(&probe_endpoint, probe_cancel)
            .await
    });

    let spawned = wait_until(Duration::from_secs(5), || {
        !supervisor.active_child_pids().is_empty()
    })
    .await;
    assert!(spawned, "expected fake ffprobe child to start");

    let seen_pids = supervisor.active_child_pids();
    cancel.cancel();

    let result = handle.await.expect("probe task must not panic");
    assert!(
        matches!(result, Err(ProbeError::Cancelled { endpoint: ref ep }) if ep == &endpoint),
        "expected ProbeError::Cancelled, got {result:?}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "cancelled ffprobe should abort promptly instead of waiting 15s (elapsed={:?})",
        started.elapsed()
    );
    assert!(
        supervisor.active_child_pids().is_empty(),
        "supervisor must have zero active child PIDs after probe cancellation"
    );

    for pid in seen_pids {
        assert!(
            !is_process_alive(pid),
            "detected orphan ffprobe process after cancellation: pid={pid}"
        );
    }
}

#[cfg(windows)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn e2e_windows_shim_wrapper_cancel_and_abort_kill_grandchild_and_remove_tmp() {
    let fixtures = shared_fixtures();
    let out_dir = TempDir::new().expect("shim output temp dir");

    // Simulate a Windows package-manager shim (Chocolatey/Scoop): `cmd.exe` spawns the real
    // `ffmpeg` as a grandchild holding an open write handle on `.ffbach.*.tmp.flac`.
    let shim_path = out_dir.path().join("ffmpeg_shim.cmd");
    fs::write(&shim_path, "@ffmpeg %*\r\n").expect("write ffmpeg shim wrapper");

    let supervisor = Arc::new(ProcessSupervisor::new());
    let engine = Arc::new(
        FfmpegAudioEngine::with_binary(&shim_path).with_process_supervisor(Arc::clone(&supervisor)),
    );

    // 1. Cooperative cancellation kills both wrapper and grandchild `ffmpeg`, freeing `.tmp`.
    let cancel_dst = out_dir.path().join("shim_cancelled.flac");
    let cancel_job = make_paced_flac_job(201, &fixtures.long_wav_48k, &cancel_dst);
    let cancel = CancellationToken::new();
    let (tx, _rx) = mpsc::channel(16);
    let eng_a = Arc::clone(&engine);
    let tok_a = cancel.clone();
    let handle_a =
        tokio::spawn(async move { eng_a.execute_job(&cancel_job, None, tok_a, tx).await });

    let started_a = wait_until(Duration::from_secs(10), || {
        supervisor.active_child_pids().len() == 1 && !list_ffbach_temps(out_dir.path()).is_empty()
    })
    .await;
    assert!(
        started_a,
        "expected shim wrapper and temp file before cancellation"
    );

    cancel.cancel();
    let res_a = handle_a.await.expect("cancel worker must not panic");
    assert_eq!(res_a, Err(EngineError::Cancelled { job_id: 201 }));
    assert!(supervisor.active_child_pids().is_empty());
    assert!(supervisor.active_temp_paths().is_empty());
    assert_no_ffbach_temps(out_dir.path());
    assert!(!cancel_dst.exists());

    // 2. Abrupt task abort drops `ChildTreeGuard` first, terminating grandchild before `.tmp` drop.
    let abort_dst = out_dir.path().join("shim_aborted.flac");
    let abort_job = make_paced_flac_job(202, &fixtures.long_wav_48k, &abort_dst);
    let (tx_b, _rx_b) = mpsc::channel(16);
    let eng_b = Arc::clone(&engine);
    let handle_b = tokio::spawn(async move {
        eng_b
            .execute_job(&abort_job, None, CancellationToken::new(), tx_b)
            .await
    });

    let started_b = wait_until(Duration::from_secs(10), || {
        supervisor.active_child_pids().len() == 1 && !list_ffbach_temps(out_dir.path()).is_empty()
    })
    .await;
    assert!(
        started_b,
        "expected shim wrapper and temp file before abort"
    );

    handle_b.abort();
    let join_err = handle_b
        .await
        .expect_err("aborted shim task must return JoinError");
    assert!(join_err.is_cancelled());
    assert!(supervisor.active_child_pids().is_empty());
    assert!(supervisor.active_temp_paths().is_empty());
    assert_no_ffbach_temps(out_dir.path());
    assert!(!abort_dst.exists());
}

#[cfg(windows)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn e2e_windows_shim_wrapper_fallback_cancel_and_abort_kill_grandchild_and_remove_tmp() {
    let fixtures = shared_fixtures();
    let out_dir = TempDir::new().expect("shim fallback output temp dir");

    // Reproduces Chocolatey/Scoop shim `ffmpeg` running when Win32 Job Objects are unavailable.
    let shim_path = out_dir.path().join("ffmpeg_shim_fallback.cmd");
    fs::write(&shim_path, "@ffmpeg %*\r\n").expect("write ffmpeg fallback shim wrapper");

    let supervisor = Arc::new(ProcessSupervisor::with_simulated_fallback(
        "AssignProcessToJobObject blocked by sandbox",
    ));
    let engine = Arc::new(
        FfmpegAudioEngine::with_binary(&shim_path).with_process_supervisor(Arc::clone(&supervisor)),
    );

    // 1. Cooperative cancellation in fallback mode kills wrapper + grandchild `ffmpeg` and removes `.tmp`.
    let cancel_dst = out_dir.path().join("shim_fallback_cancelled.flac");
    let cancel_job = make_paced_flac_job(211, &fixtures.long_wav_48k, &cancel_dst);
    let cancel = CancellationToken::new();
    let (tx, _rx) = mpsc::channel(16);
    let eng_a = Arc::clone(&engine);
    let tok_a = cancel.clone();
    let handle_a =
        tokio::spawn(async move { eng_a.execute_job(&cancel_job, None, tok_a, tx).await });

    let started_a = wait_until(Duration::from_secs(10), || {
        supervisor.active_child_pids().len() == 1 && !list_ffbach_temps(out_dir.path()).is_empty()
    })
    .await;
    assert!(
        started_a,
        "expected fallback shim wrapper and temp file before cancellation"
    );

    cancel.cancel();
    let res_a = handle_a.await.expect("fallback shim cancel must not panic");
    assert_eq!(res_a, Err(EngineError::Cancelled { job_id: 211 }));
    assert!(supervisor.active_child_pids().is_empty());
    assert!(supervisor.active_temp_paths().is_empty());
    assert_no_ffbach_temps(out_dir.path());
    assert!(!cancel_dst.exists());

    // 2. Abrupt task abort in fallback mode drops `ChildTreeGuard` first, terminating grandchild before `.tmp` drop.
    let abort_dst = out_dir.path().join("shim_fallback_aborted.flac");
    let abort_job = make_paced_flac_job(212, &fixtures.long_wav_48k, &abort_dst);
    let (tx_b, _rx_b) = mpsc::channel(16);
    let eng_b = Arc::clone(&engine);
    let handle_b = tokio::spawn(async move {
        eng_b
            .execute_job(&abort_job, None, CancellationToken::new(), tx_b)
            .await
    });

    let started_b = wait_until(Duration::from_secs(10), || {
        supervisor.active_child_pids().len() == 1 && !list_ffbach_temps(out_dir.path()).is_empty()
    })
    .await;
    assert!(
        started_b,
        "expected fallback shim wrapper and temp file before abort"
    );

    handle_b.abort();
    let join_err = handle_b
        .await
        .expect_err("aborted fallback shim task must return JoinError");
    assert!(join_err.is_cancelled());
    assert!(supervisor.active_child_pids().is_empty());
    assert!(supervisor.active_temp_paths().is_empty());
    assert_no_ffbach_temps(out_dir.path());
    assert!(!abort_dst.exists());
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn e2e_unix_process_group_kills_wrapper_grandchildren() {
    use std::os::unix::fs::PermissionsExt;
    use std::process::Stdio;

    let work_dir = TempDir::new().expect("work dir");
    let pid_file = work_dir.path().join("grandchild.pid");
    let pid_tmp = work_dir.path().join("grandchild.pid.tmp");
    let wrapper = work_dir.path().join("wrapper.sh");

    // Wrapper shell intentionally spawns a grandchild without `exec` to mimic shell wrappers
    // around `ffmpeg`/`ffprobe`, publishing the grandchild PID atomically to avoid partial reads.
    let script = format!(
        "#!/bin/sh\nsleep 30 &\nprintf '%s\\n' \"$!\" > \"{}\" && mv \"{}\" \"{}\"\nwait\n",
        pid_tmp.display(),
        pid_tmp.display(),
        pid_file.display()
    );
    fs::write(&wrapper, script).expect("write wrapper script");
    fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755))
        .expect("chmod +x wrapper script");

    let supervisor = ProcessSupervisor::new();
    let mut cmd = tokio::process::Command::new(&wrapper);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(false)
        .process_group(0);

    let mut child = cmd.spawn().expect("spawn unix wrapper script");
    let wrapper_pid = child.id().expect("wrapper pid");
    let tree_guard = supervisor
        .supervise_child(&child)
        .expect("unix supervise_child must succeed")
        .expect("unix supervise_child must return a ChildTreeGuard");

    let wrote_pid = wait_until(Duration::from_secs(5), || {
        fs::read_to_string(&pid_file)
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .is_some()
    })
    .await;
    assert!(wrote_pid, "wrapper script must record grandchild pid");

    let grandchild_pid: u32 = fs::read_to_string(&pid_file)
        .expect("read grandchild pid")
        .trim()
        .parse()
        .expect("parse grandchild pid");
    assert!(is_process_alive(wrapper_pid), "wrapper must be alive");
    assert!(
        is_process_alive(grandchild_pid),
        "grandchild sleep must be alive"
    );

    tree_guard.terminate_and_close();
    let _ = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;

    let wrapper_dead = wait_until(Duration::from_secs(2), || !is_process_alive(wrapper_pid)).await;
    let grandchild_dead =
        wait_until(Duration::from_secs(2), || !is_process_alive(grandchild_pid)).await;
    assert!(wrapper_dead, "wrapper pid {wrapper_pid} must be terminated");
    assert!(
        grandchild_dead,
        "grandchild pid {grandchild_pid} must be terminated via Unix process group kill"
    );
}

fn write_grandchild_probe_wrapper(dir: &Path, pid_dir: &Path, stem: &str) -> PathBuf {
    fs::create_dir_all(pid_dir).expect("create pid dir");

    #[cfg(windows)]
    {
        let ps1 = dir.join(format!("{stem}.ps1"));
        let cmd = dir.join(format!("{stem}.cmd"));
        let ps_body = r#"param([string]$PidDir)
$p = Start-Process -FilePath 'ffmpeg' -ArgumentList '-hide_banner','-nostdin','-v','error','-f','lavfi','-i','anullsrc=r=8000:d=30','-af','arealtime','-f','null','-' -PassThru -WindowStyle Hidden
$tmp = Join-Path $PidDir ("{0}.tmp" -f $p.Id)
$dst = Join-Path $PidDir ("{0}.pid" -f $p.Id)
[System.IO.File]::WriteAllText($tmp, $p.Id.ToString())
Move-Item -LiteralPath $tmp -Destination $dst -Force
$p.WaitForExit()
"#;
        fs::write(&ps1, ps_body).expect("write wrapper ps1");
        let cmd_body = format!(
            "@powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"{}\" \"{}\"\r\n",
            ps1.display(),
            pid_dir.display()
        );
        fs::write(&cmd, cmd_body).expect("write wrapper cmd");
        cmd
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let script = dir.join(format!("{stem}.sh"));
        let body = format!(
            "#!/bin/sh\nffmpeg -hide_banner -nostdin -v error -f lavfi -i anullsrc=r=8000:d=30 -af arealtime -f null - >/dev/null 2>&1 &\nchild_pid=$!\nprintf '%s\\n' \"$child_pid\" > \"{0}/$child_pid.tmp\" && mv \"{0}/$child_pid.tmp\" \"{0}/$child_pid.pid\"\nwait \"$child_pid\"\n",
            pid_dir.display()
        );
        fs::write(&script, body).expect("write wrapper sh");
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755))
            .expect("chmod +x wrapper sh");
        script
    }
}

fn read_recorded_pids(pid_dir: &Path) -> Vec<u32> {
    let Ok(entries) = fs::read_dir(pid_dir) else {
        return Vec::new();
    };
    let mut pids = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("pid")
            && let Ok(raw) = fs::read_to_string(&path)
            && let Ok(pid) = raw.trim().parse::<u32>()
        {
            pids.push(pid);
        }
    }
    pids.sort_unstable();
    pids.dedup();
    pids
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_prober_without_supervisor_kills_wrapper_grandchild_on_timeout_and_cancel() {
    let dir = TempDir::new().expect("create temp dir");
    let mkv_stub = dir.path().join("slow_probe.mkv");
    fs::write(&mkv_stub, b"stub-mkv").expect("write mkv stub");
    let endpoint = IoEndpoint::local_path(&mkv_stub);

    // 1. Cooperative cancellation WITHOUT attaching a ProcessSupervisor must still kill the
    //    wrapper + grandchild process tree via ChildTreeGuard::fallback_for_child.
    let pid_dir_cancel = dir.path().join("pids_cancel");
    let wrapper_cancel =
        write_grandchild_probe_wrapper(dir.path(), &pid_dir_cancel, "ffprobe_cancel");
    let prober_cancel = LocalAudioProber::with_ffprobe_path(&wrapper_cancel);
    let cancel = CancellationToken::new();
    let probe_cancel = cancel.clone();
    let ep_cancel = endpoint.clone();
    let handle = tokio::spawn(async move {
        prober_cancel
            .probe_cancellable(&ep_cancel, probe_cancel)
            .await
    });

    let started = wait_until(Duration::from_secs(10), || {
        !read_recorded_pids(&pid_dir_cancel).is_empty()
    })
    .await;
    assert!(
        started,
        "expected wrapper to spawn and record grandchild pid"
    );

    let cancel_pids = read_recorded_pids(&pid_dir_cancel);
    for &pid in &cancel_pids {
        assert!(
            is_process_alive(pid),
            "grandchild pid {pid} should be alive before cancellation"
        );
    }

    cancel.cancel();
    let cancel_res = handle.await.expect("cancel probe task must not panic");
    assert!(
        matches!(cancel_res, Err(ProbeError::Cancelled { .. })),
        "expected ProbeError::Cancelled, got {cancel_res:?}"
    );

    for pid in read_recorded_pids(&pid_dir_cancel) {
        let dead = wait_until(Duration::from_secs(3), || !is_process_alive(pid)).await;
        assert!(
            dead,
            "unsupervised LocalAudioProber cancel left orphan grandchild pid={pid}"
        );
    }

    // 2. Timeout WITHOUT attaching a ProcessSupervisor must kill the wrapper + grandchild tree.
    let pid_dir_timeout = dir.path().join("pids_timeout");
    let wrapper_timeout =
        write_grandchild_probe_wrapper(dir.path(), &pid_dir_timeout, "ffprobe_timeout");
    let prober_timeout = LocalAudioProber::with_ffprobe_path(&wrapper_timeout)
        .with_ffprobe_timeout(Duration::from_secs(3));

    let started_at = Instant::now();
    let timeout_err = prober_timeout
        .probe_cancellable(&endpoint, CancellationToken::new())
        .await
        .expect_err("hung ffprobe wrapper must time out");
    assert!(
        started_at.elapsed() < Duration::from_secs(10),
        "timeout should complete promptly, elapsed={:?}",
        started_at.elapsed()
    );
    assert!(
        matches!(
            timeout_err,
            ProbeError::FallbackFailed { ref message, .. } if message.contains("timed out")
        ),
        "expected timeout FallbackFailed error, got {timeout_err:?}"
    );

    let timeout_pids = read_recorded_pids(&pid_dir_timeout);
    assert!(
        !timeout_pids.is_empty(),
        "expected wrapper to record grandchild pid before timeout fired"
    );
    for pid in timeout_pids {
        let dead = wait_until(Duration::from_secs(3), || !is_process_alive(pid)).await;
        assert!(
            dead,
            "unsupervised LocalAudioProber timeout left orphan grandchild pid={pid}"
        );
    }
}
