use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use ffbach_core::{
    AudioProbe, ConversionPlan, IoEndpoint, PlannedAction, PlannedJob, ProbeSource, SampleFormat,
};
use ffbach_engine::{
    AudioEngine, BinaryStatus, CacheStatus, DebugLog, DoctorOptions, EngineError,
    FfmpegAudioEngine, FfmpegCapabilityCache, PresetsStatus, run_doctor_with_options,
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
