use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ffbach_core::{
    AudioProbe, ConversionPlan, IoEndpoint, PlannedAction, PlannedJob, ProbeSource, SampleFormat,
};
use ffbach_engine::{
    AudioEngine, BinaryStatus, CacheStatus, CapabilityError, DebugLog, DoctorOptions, EngineError,
    FfmpegAudioEngine, FfmpegCapabilityCache, PresetsStatus, ProcessSupervisor, is_process_alive,
    run_doctor_with_options,
};
use serde_json::Value;
use tempfile::{TempDir, tempdir};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[tokio::test]
async fn cache_hits_on_matching_fingerprint_and_persists_json() {
    let dir = tempdir().expect("create temp dir");
    let cache_path = dir.path().join("cache").join("ffmpeg-capabilities.json");
    let cache = FfmpegCapabilityCache::with_paths("ffmpeg", &cache_path);

    let first = cache.load_or_probe().await.expect("initial probe succeeds");
    assert!(!first.from_cache);
    assert!(!first.capabilities.version.is_empty());
    assert!(first.capabilities.flac);
    assert!(first.capabilities.alac);
    assert!(first.capabilities.aac);
    assert!(first.capabilities.loudnorm);
    assert!(first.fingerprint.absolute_path.is_absolute());
    assert!(first.fingerprint.file_size_bytes > 0);
    assert!(cache_path.is_file(), "cache file should be written to disk");

    let second = cache
        .load_or_probe()
        .await
        .expect("second lookup should hit cache");
    assert!(second.from_cache);
    assert_eq!(second.capabilities, first.capabilities);
    assert_eq!(second.fingerprint, first.fingerprint);
}

#[tokio::test]
async fn cache_invalidates_on_path_size_mtime_or_corrupt_json() {
    let dir = tempdir().expect("create temp dir");
    let cache_path = dir.path().join("ffmpeg-capabilities.json");
    let cache = FfmpegCapabilityCache::with_paths("ffmpeg", &cache_path);

    let baseline = cache.load_or_probe().await.expect("baseline probe");
    assert!(!baseline.from_cache);

    let base_entry: Value = serde_json::from_slice(&fs::read(&cache_path).unwrap()).unwrap();

    // 1. Invalidate on absolute_path change
    let mut altered_path = base_entry.clone();
    altered_path["fingerprint"]["absolute_path"] =
        Value::String("C:/different/path/ffmpeg.exe".to_string());
    fs::write(&cache_path, serde_json::to_vec(&altered_path).unwrap()).unwrap();
    let after_path = cache.load_or_probe().await.expect("re-probe on path diff");
    assert!(!after_path.from_cache);

    // 2. Invalidate on file_size_bytes change
    let mut altered_size = base_entry.clone();
    let orig_size = altered_size["fingerprint"]["file_size_bytes"]
        .as_u64()
        .expect("file_size_bytes");
    altered_size["fingerprint"]["file_size_bytes"] = Value::from(orig_size.saturating_add(1));
    fs::write(&cache_path, serde_json::to_vec(&altered_size).unwrap()).unwrap();
    let after_size = cache.load_or_probe().await.expect("re-probe on size diff");
    assert!(!after_size.from_cache);

    // 3. Invalidate on mtime change
    let mut altered_mtime = base_entry.clone();
    let orig_mtime = altered_mtime["fingerprint"]["mtime_secs"]
        .as_i64()
        .expect("mtime_secs");
    altered_mtime["fingerprint"]["mtime_secs"] = Value::from(orig_mtime.wrapping_sub(1));
    fs::write(&cache_path, serde_json::to_vec(&altered_mtime).unwrap()).unwrap();
    let after_mtime = cache.load_or_probe().await.expect("re-probe on mtime diff");
    assert!(!after_mtime.from_cache);

    // 4. Invalidate on schema_version change
    let mut altered_schema = base_entry;
    let orig_schema = altered_schema["schema_version"]
        .as_u64()
        .expect("schema_version");
    altered_schema["schema_version"] = Value::from(orig_schema + 1);
    fs::write(&cache_path, serde_json::to_vec(&altered_schema).unwrap()).unwrap();
    let after_schema = cache
        .load_or_probe()
        .await
        .expect("re-probe on schema diff");
    assert!(!after_schema.from_cache);

    // 5. Recover gracefully from corrupt JSON cache
    fs::write(&cache_path, b"{corrupt json").unwrap();
    let after_corrupt = cache
        .load_or_probe()
        .await
        .expect("re-probe on corrupt cache");
    assert!(!after_corrupt.from_cache);

    // Subsequent call must hit the freshly repaired cache
    let repaired_hit = cache.load_or_probe().await.expect("hit after repair");
    assert!(repaired_hit.from_cache);
}

#[tokio::test]
async fn reports_binaries_cache_codecs_presets_and_permissions() {
    let dir = tempdir().unwrap();
    let cache_path = dir.path().join("cache").join("ffmpeg-capabilities.json");
    let presets_path = dir.path().join("config").join("presets.toml");
    let work_dir = dir.path().join("work");
    fs::create_dir_all(&work_dir).unwrap();

    let opts = DoctorOptions {
        ffmpeg_binary: PathBuf::from("ffmpeg"),
        ffprobe_binary: PathBuf::from("ffprobe"),
        cache_path: cache_path.clone(),
        presets_path: presets_path.clone(),
        work_dir: work_dir.clone(),
    };

    // First run: cache Refreshed, missing presets.toml (OK), real ffmpeg/ffprobe found.
    let first = run_doctor_with_options(opts.clone(), CancellationToken::new())
        .await
        .expect("doctor must succeed");
    assert!(!first.has_fatal_errors());
    assert!(first.ffmpeg.is_available());
    assert!(first.ffprobe.is_available());
    assert_eq!(first.capability_cache.status, CacheStatus::Refreshed);
    assert!(first.capabilities.is_some());
    assert!(first.logical_cores >= 1);
    assert_eq!(
        first.presets.status,
        PresetsStatus::NotFound { builtin_count: 4 }
    );
    assert_eq!(first.write_permissions.len(), 3);
    assert!(first.write_permissions.iter().all(|p| p.writable));

    // Verify zero leftover probe files in work_dir.
    let leftovers: Vec<_> = fs::read_dir(&work_dir)
        .unwrap()
        .filter_map(Result::ok)
        .collect();
    assert!(
        leftovers.is_empty(),
        "doctor probe must leave no .tmp files"
    );

    // Second run with valid presets.toml: cache Hit + loaded custom preset.
    fs::create_dir_all(presets_path.parent().unwrap()).unwrap();
    fs::write(
        &presets_path,
        "[podcast_hq]\nformat = \"opus\"\nchannels = \"mono\"\nbitrate = 96\n",
    )
    .unwrap();
    let second = run_doctor_with_options(opts.clone(), CancellationToken::new())
        .await
        .expect("second doctor run must succeed");
    assert!(!second.has_fatal_errors());
    assert_eq!(second.capability_cache.status, CacheStatus::Hit);
    assert_eq!(
        second.presets.status,
        PresetsStatus::Loaded {
            builtin_count: 4,
            user_presets: vec!["podcast_hq".to_string()],
        }
    );

    // Invalid presets.toml triggers fatal error.
    fs::write(&presets_path, "[bad]\nunknown_key = 1\n").unwrap();
    let bad_presets = run_doctor_with_options(opts, CancellationToken::new())
        .await
        .expect("doctor reports invalid presets in report");
    assert!(bad_presets.has_fatal_errors());
    assert!(!bad_presets.presets.is_ok());

    // Missing binaries are reported cleanly without panicking.
    let missing_opts = DoctorOptions {
        ffmpeg_binary: dir.path().join("definitely-missing-ffmpeg"),
        ffprobe_binary: dir.path().join("definitely-missing-ffprobe"),
        cache_path: dir.path().join("cache2").join("caps.json"),
        presets_path: dir.path().join("no-presets.toml"),
        work_dir,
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
    assert!(
        missing
            .warnings()
            .iter()
            .any(|w| w.contains("ffprobe is unavailable"))
    );
}

#[tokio::test]
async fn debug_sink_emits_command_on_stream_copy_and_ffmpeg_failure() {
    let temp = TempDir::new().unwrap();
    let src = temp.path().join("corrupt.wav");
    let dst = temp.path().join("out/corrupt.flac");
    fs::write(&src, b"not valid audio data").unwrap();

    let logs: Arc<Mutex<Vec<DebugLog>>> = Arc::new(Mutex::new(Vec::new()));
    let logs_sink = Arc::clone(&logs);
    let engine = FfmpegAudioEngine::new()
        .with_debug(true)
        .with_debug_sink(Arc::new(move |entry| {
            logs_sink.lock().unwrap().push(entry);
        }));

    let job = PlannedJob {
        job_id: 9,
        source: IoEndpoint::local_path(&src),
        destination: IoEndpoint::local_path(&dst),
        probe: AudioProbe {
            codec: "pcm_s16le".to_string(),
            is_lossy: false,
            container: "wav".to_string(),
            sample_rate: 44_100,
            channels: 2,
            channel_layout: Some("stereo".to_string()),
            sample_format: Some(SampleFormat::Int(16)),
            bitrate_bps: Some(1_411_200),
            duration_secs: Some(1.0),
            file_size_bytes: 20,
            has_video_track: false,
            cover_art: None,
            mp4_faststart: None,
            probe_source: ProbeSource::Native,
        },
        action: PlannedAction::Convert(ConversionPlan {
            encoder: "flac".to_string(),
            container: "flac".to_string(),
            sample_rate: 44_100,
            channels: 2,
            sample_format: Some(SampleFormat::Int(16)),
            bitrate_bps: None,
            compression: Some(8),
            filter_chain: vec![],
            codec_args: vec!["-compression_level".to_string(), "8".to_string()],
            strip_cover: true,
            copy_cover_stream_index: None,
            two_pass_loudnorm: false,
        }),
        in_place: false,
        delete_source_after: false,
        estimated_weight: 1.0,
        warnings: vec![],
        decision_notes: vec![],
    };

    let (tx, _rx) = mpsc::channel(16);
    let err = engine
        .execute_job(&job, None, CancellationToken::new(), tx)
        .await
        .expect_err("corrupt input must fail ffmpeg");
    assert!(matches!(err, EngineError::ProcessFailed { job_id: 9, .. }));

    let recorded = logs.lock().unwrap();
    assert!(
        recorded
            .iter()
            .any(|entry| entry.job_id == 9 && entry.message.starts_with("command: ffmpeg")),
        "expected debug sink to record full ffmpeg command, got: {recorded:?}"
    );
}

fn write_slow_query_wrapper(dir: &Path, pid_dir: &Path, stem: &str) -> PathBuf {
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
        fs::write(&ps1, ps_body).expect("write query wrapper ps1");
        let cmd_body = format!(
            "@powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"{}\" \"{}\"\r\n",
            ps1.display(),
            pid_dir.display()
        );
        fs::write(&cmd, cmd_body).expect("write query wrapper cmd");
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
        fs::write(&script, body).expect("write query wrapper sh");
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755))
            .expect("chmod +x query wrapper sh");
        script
    }
}

fn collect_pid_files(pid_dir: &Path) -> Vec<u32> {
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

async fn wait_until_cond<F>(timeout: Duration, mut pred: F) -> bool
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn capability_query_timeout_and_cancel_kill_wrapper_grandchild_without_orphans() {
    let dir = TempDir::new().expect("create temp dir");

    // 1. Cancellation with attached ProcessSupervisor kills all concurrent query wrappers and
    //    their grandchild processes without writing the cache file.
    let pid_dir_cancel = dir.path().join("pids_cancel");
    let wrapper_cancel = write_slow_query_wrapper(dir.path(), &pid_dir_cancel, "ffmpeg_cancel");
    let cache_cancel_path = dir.path().join("cache_cancel.json");
    let supervisor = Arc::new(ProcessSupervisor::new());
    let cache_cancel = FfmpegCapabilityCache::with_paths(&wrapper_cancel, &cache_cancel_path)
        .with_process_supervisor(Arc::clone(&supervisor));

    let cancel = CancellationToken::new();
    let probe_cancel = cancel.clone();
    let handle =
        tokio::spawn(async move { cache_cancel.load_or_probe_cancellable(probe_cancel).await });

    let started = wait_until_cond(Duration::from_secs(10), || {
        !collect_pid_files(&pid_dir_cancel).is_empty() && !supervisor.active_child_pids().is_empty()
    })
    .await;
    assert!(
        started,
        "expected capability query wrapper and grandchild to start"
    );

    let tracked_pids = supervisor.active_child_pids();
    cancel.cancel();

    let cancel_err = handle
        .await
        .expect("cancelled capability task must not panic")
        .expect_err("cancelled capability query must fail");
    assert_eq!(cancel_err, CapabilityError::Cancelled);
    assert!(!cache_cancel_path.exists());
    assert!(
        supervisor.active_child_pids().is_empty(),
        "supervisor must unregister all query child PIDs after cancel"
    );

    for pid in tracked_pids
        .into_iter()
        .chain(collect_pid_files(&pid_dir_cancel))
    {
        let dead = wait_until_cond(Duration::from_secs(3), || !is_process_alive(pid)).await;
        assert!(
            dead,
            "cancelled capability query left orphan process pid={pid}"
        );
    }

    // 2. Timeout WITHOUT an explicit ProcessSupervisor kills wrapper + grandchild process trees
    //    via ChildTreeGuard::supervise_or_fallback and returns ProbeFailed ("timed out").
    let pid_dir_timeout = dir.path().join("pids_timeout");
    let wrapper_timeout = write_slow_query_wrapper(dir.path(), &pid_dir_timeout, "ffmpeg_timeout");
    let cache_timeout_path = dir.path().join("cache_timeout.json");
    let cache_timeout = FfmpegCapabilityCache::with_paths(&wrapper_timeout, &cache_timeout_path)
        .with_query_timeout(Duration::from_secs(3));

    let started_at = Instant::now();
    let timeout_err = cache_timeout
        .load_or_probe()
        .await
        .expect_err("hung capability query must time out");
    assert!(
        started_at.elapsed() < Duration::from_secs(10),
        "capability query timeout should complete promptly, elapsed={:?}",
        started_at.elapsed()
    );
    assert!(
        matches!(
            timeout_err,
            CapabilityError::ProbeFailed { ref message } if message.contains("timed out")
        ),
        "expected ProbeFailed timeout error, got {timeout_err:?}"
    );
    assert!(!cache_timeout_path.exists());

    let timeout_pids = collect_pid_files(&pid_dir_timeout);
    assert!(
        !timeout_pids.is_empty(),
        "expected wrapper to record grandchild pid before timeout fired"
    );
    for pid in timeout_pids {
        let dead = wait_until_cond(Duration::from_secs(3), || !is_process_alive(pid)).await;
        assert!(
            dead,
            "timed-out capability query left orphan grandchild pid={pid}"
        );
    }
}
