use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use ffbach_core::{
    AudioProbe, BatchEvent, BatchInput, CaseSensitivity, IoEndpoint, JobConfig, PlanError,
    PlannedAction, PlannedJob, PlannerCapabilities, ProbeSource, SampleFormat, TargetFormat,
    is_ffbach_temp_path, is_scannable_audio_path, plan_action, plan_batch,
    resolve_destination_path, scan_mp4_faststart,
};
use ffbach_engine::{
    AudioEngine, AudioProber, EngineError, FfmpegAudioEngine, LocalAudioProber, ProcessSupervisor,
    RenameRetryConfig,
};
use ffbach_testkit::{FixtureSet, ffprobe_json, shared_e2e_suite};
use serde_json::Value;
use tempfile::TempDir;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

fn shared_fixtures() -> &'static FixtureSet {
    shared_e2e_suite()
}

fn audio_stream(doc: &Value) -> &Value {
    doc["streams"]
        .as_array()
        .expect("ffprobe streams array")
        .iter()
        .find(|s| s["codec_type"] == "audio")
        .expect("audio stream")
}

fn assert_no_ffbach_temps(dir: &Path) {
    let leftover: Vec<_> = fs::read_dir(dir)
        .expect("read dir for leftover temp check")
        .map(|entry| entry.expect("dir entry").path())
        .filter(|path| is_ffbach_temp_path(path))
        .collect();
    assert!(
        leftover.is_empty(),
        "expected zero .ffbach.*.tmp.* files in {dir:?}, found: {leftover:?}"
    );
}

#[tokio::test]
async fn e2e_atomic_writes_and_failure_preservation() {
    let suite = shared_fixtures();
    let out_dir = TempDir::new().expect("output temp dir");
    let prober = LocalAudioProber::new();
    let engine = FfmpegAudioEngine::new();

    // 1. StreamCopyFile with long multi-byte UTF-8 destination stem (> 24 chars).
    let long_utf8_dst = out_dir
        .path()
        .join("日本語のとても長いトラック名で二十四文字を超えるファイル名.wav");
    let wav_probe = prober
        .probe(&IoEndpoint::local_path(&suite.wav_16b_44k1_stereo))
        .await
        .expect("probe wav fixture");
    let mut wav_cfg = JobConfig::default();
    wav_cfg.format = TargetFormat::Wav;
    let copy_decision = plan_action(&wav_probe, &wav_cfg, PlannerCapabilities::default()).unwrap();
    assert_eq!(copy_decision.action, PlannedAction::StreamCopyFile);

    let copy_job = PlannedJob {
        job_id: 1,
        source: IoEndpoint::local_path(&suite.wav_16b_44k1_stereo),
        destination: IoEndpoint::local_path(&long_utf8_dst),
        probe: wav_probe.clone(),
        action: copy_decision.action,
        in_place: false,
        delete_source_after: false,
        estimated_weight: 1.0,
        warnings: copy_decision.warnings,
        decision_notes: copy_decision.decision_notes,
    };
    let (tx, mut rx) = mpsc::channel(8);
    let outcome = engine
        .execute_job(&copy_job, None, CancellationToken::new(), tx)
        .await
        .expect("atomic StreamCopyFile must succeed");
    assert_eq!(outcome.job_id, 1);
    assert!(matches!(
        rx.recv().await,
        Some(BatchEvent::JobStarted { job_id: 1, .. })
    ));
    assert!(matches!(
        rx.recv().await,
        Some(BatchEvent::JobCompleted { job_id: 1, .. })
    ));
    assert_eq!(
        fs::read(&long_utf8_dst).unwrap(),
        fs::read(&suite.wav_16b_44k1_stereo).unwrap()
    );
    assert_no_ffbach_temps(out_dir.path());

    // 2. StreamCopyRemux (non-faststart AAC -> faststart M4A) via atomic temp file.
    let remux_dst = out_dir.path().join("remuxed_faststart.m4a");
    let aac_probe = prober
        .probe(&IoEndpoint::local_path(&suite.aac_48k_256k_nofaststart))
        .await
        .expect("probe aac fixture");
    let mut aac_cfg = JobConfig::default();
    aac_cfg.format = TargetFormat::Aac;
    let remux_decision = plan_action(&aac_probe, &aac_cfg, PlannerCapabilities::default()).unwrap();
    assert!(matches!(
        remux_decision.action,
        PlannedAction::StreamCopyRemux(_)
    ));

    let remux_job = PlannedJob {
        job_id: 2,
        source: IoEndpoint::local_path(&suite.aac_48k_256k_nofaststart),
        destination: IoEndpoint::local_path(&remux_dst),
        probe: aac_probe,
        action: remux_decision.action,
        in_place: false,
        delete_source_after: false,
        estimated_weight: 1.0,
        warnings: remux_decision.warnings,
        decision_notes: remux_decision.decision_notes,
    };
    let (tx, _rx) = mpsc::channel(8);
    engine
        .execute_job(&remux_job, None, CancellationToken::new(), tx)
        .await
        .expect("atomic StreamCopyRemux must succeed");
    assert_no_ffbach_temps(out_dir.path());
    let mut remux_file = File::open(&remux_dst).expect("open remuxed m4a");
    assert!(
        scan_mp4_faststart(&mut remux_file).expect("scan faststart"),
        "remuxed m4a must have moov before mdat (+faststart)"
    );
    let remux_meta = ffprobe_json(&remux_dst).expect("ffprobe remuxed m4a");
    assert_eq!(audio_stream(&remux_meta)["codec_name"], "aac");

    // 3. Convert (WAV -> FLAC) via atomic temp file.
    let flac_dst = out_dir.path().join("converted_atomic.flac");
    let mut flac_cfg = JobConfig::default();
    flac_cfg.format = TargetFormat::Flac;
    let convert_decision =
        plan_action(&wav_probe, &flac_cfg, PlannerCapabilities::default()).unwrap();
    assert!(matches!(convert_decision.action, PlannedAction::Convert(_)));

    let convert_job = PlannedJob {
        job_id: 3,
        source: IoEndpoint::local_path(&suite.wav_16b_44k1_stereo),
        destination: IoEndpoint::local_path(&flac_dst),
        probe: wav_probe.clone(),
        action: convert_decision.action.clone(),
        in_place: false,
        delete_source_after: false,
        estimated_weight: 1.0,
        warnings: convert_decision.warnings,
        decision_notes: convert_decision.decision_notes,
    };
    let (tx, _rx) = mpsc::channel(8);
    engine
        .execute_job(&convert_job, None, CancellationToken::new(), tx)
        .await
        .expect("atomic Convert must succeed");
    assert_no_ffbach_temps(out_dir.path());
    let flac_meta = ffprobe_json(&flac_dst).expect("ffprobe converted flac");
    assert_eq!(audio_stream(&flac_meta)["codec_name"], "flac");

    // 4. Failure preservation: corrupt input fails ffmpeg, removes .tmp, keeps existing destination intact.
    let corrupt_src = out_dir.path().join("corrupt_input.wav");
    fs::write(&corrupt_src, b"definitely-not-valid-audio-data").expect("write corrupt src");
    let preserved_dst = out_dir.path().join("existing_output.flac");
    let sentinel = b"PRESERVE-EXISTING-OUTPUT-INTACT";
    fs::write(&preserved_dst, sentinel).expect("write sentinel dst");

    let failing_job = PlannedJob {
        job_id: 4,
        source: IoEndpoint::local_path(&corrupt_src),
        destination: IoEndpoint::local_path(&preserved_dst),
        probe: wav_probe,
        action: convert_decision.action,
        in_place: false,
        delete_source_after: false,
        estimated_weight: 1.0,
        warnings: vec![],
        decision_notes: vec![],
    };
    let (tx, _rx) = mpsc::channel(8);
    let err = engine
        .execute_job(&failing_job, None, CancellationToken::new(), tx)
        .await
        .expect_err("corrupt input must fail ffmpeg");
    assert!(
        matches!(err, EngineError::ProcessFailed { job_id: 4, .. }),
        "expected ProcessFailed, got {err:?}"
    );
    assert_no_ffbach_temps(out_dir.path());
    assert_eq!(
        fs::read(&preserved_dst).expect("read preserved dst"),
        sentinel,
        "existing destination must remain byte-for-byte untouched after ffmpeg failure"
    );
}

#[tokio::test]
async fn e2e_in_place_replace_and_delete_source() {
    let suite = shared_fixtures();
    let work_dir = TempDir::new().expect("work temp dir");
    let prober = LocalAudioProber::new();
    let engine = FfmpegAudioEngine::new();

    // A. Same-extension --in-place replace (44.1 kHz -> 48 kHz WAV) with delete_source=true.
    let in_place_wav = work_dir.path().join("track.wav");
    fs::copy(&suite.wav_16b_44k1_stereo, &in_place_wav).expect("seed track.wav");

    let wav_probe = prober
        .probe(&IoEndpoint::local_path(&in_place_wav))
        .await
        .expect("probe seeded wav");
    let mut resample_cfg = JobConfig::default();
    resample_cfg.format = TargetFormat::Wav;
    resample_cfg.sample_rate = Some(48_000);
    resample_cfg.in_place = true;
    resample_cfg.delete_source = true;

    let same_dst = resolve_destination_path(&in_place_wav, None, None, TargetFormat::Wav, true);
    let plan_same = plan_batch(
        &[BatchInput::new(
            IoEndpoint::local_path(&in_place_wav),
            IoEndpoint::local_path(&same_dst),
            wav_probe,
        )],
        &resample_cfg,
        PlannerCapabilities::default(),
        CaseSensitivity::platform_default(),
    )
    .expect("plan_batch same-extension in-place");
    assert!(plan_same.jobs[0].in_place);
    assert!(!plan_same.jobs[0].delete_source_after);

    let (tx, _rx) = mpsc::channel(8);
    engine
        .execute_job(&plan_same.jobs[0], None, CancellationToken::new(), tx)
        .await
        .expect("same-extension in-place replace must succeed");

    assert!(in_place_wav.exists(), "in-place output must still exist");
    assert_no_ffbach_temps(work_dir.path());
    let updated_meta = ffprobe_json(&in_place_wav).expect("ffprobe updated wav");
    assert_eq!(audio_stream(&updated_meta)["sample_rate"], "48000");

    // B. Extension-change --in-place --delete-source (track.wav -> track.flac).
    let updated_probe = prober
        .probe(&IoEndpoint::local_path(&in_place_wav))
        .await
        .expect("probe updated wav");
    let mut flac_in_place_cfg = JobConfig::default();
    flac_in_place_cfg.format = TargetFormat::Flac;
    flac_in_place_cfg.in_place = true;
    flac_in_place_cfg.delete_source = true;

    let flac_dst = resolve_destination_path(&in_place_wav, None, None, TargetFormat::Flac, true);
    let plan_ext = plan_batch(
        &[BatchInput::new(
            IoEndpoint::local_path(&in_place_wav),
            IoEndpoint::local_path(&flac_dst),
            updated_probe,
        )],
        &flac_in_place_cfg,
        PlannerCapabilities::default(),
        CaseSensitivity::platform_default(),
    )
    .expect("plan_batch extension-change in-place");
    assert!(plan_ext.jobs[0].delete_source_after);

    let (tx, _rx) = mpsc::channel(8);
    engine
        .execute_job(&plan_ext.jobs[0], None, CancellationToken::new(), tx)
        .await
        .expect("extension-change in-place conversion must succeed");

    assert!(flac_dst.exists(), "new .flac output must exist");
    assert!(
        !in_place_wav.exists(),
        "source .wav must be deleted after rename succeeds"
    );
    assert_no_ffbach_temps(work_dir.path());
    let flac_meta = ffprobe_json(&flac_dst).expect("ffprobe in-place flac");
    assert_eq!(audio_stream(&flac_meta)["codec_name"], "flac");
    assert_eq!(audio_stream(&flac_meta)["sample_rate"], "48000");

    // C. Failed --in-place --delete-source must NOT delete source and must leave zero .tmp files.
    let broken_src = work_dir.path().join("broken.wav");
    let broken_bytes = b"corrupt-in-place-source";
    fs::write(&broken_src, broken_bytes).expect("write broken source");
    let broken_dst = resolve_destination_path(&broken_src, None, None, TargetFormat::Flac, true);

    let synthetic_probe = AudioProbe {
        codec: "pcm_s16le".to_string(),
        is_lossy: false,
        container: "wav".to_string(),
        sample_rate: 44_100,
        channels: 2,
        channel_layout: Some("stereo".to_string()),
        sample_format: Some(SampleFormat::Int(16)),
        bitrate_bps: Some(1_411_200),
        duration_secs: Some(1.0),
        file_size_bytes: broken_bytes.len() as u64,
        has_video_track: false,
        cover_art: None,
        mp4_faststart: None,
        probe_source: ProbeSource::Native,
    };
    let failing_plan = plan_batch(
        &[BatchInput::new(
            IoEndpoint::local_path(&broken_src),
            IoEndpoint::local_path(&broken_dst),
            synthetic_probe,
        )],
        &flac_in_place_cfg,
        PlannerCapabilities::default(),
        CaseSensitivity::platform_default(),
    )
    .expect("plan failing in-place job");
    assert!(failing_plan.jobs[0].delete_source_after);

    let (tx, _rx) = mpsc::channel(8);
    let err = engine
        .execute_job(&failing_plan.jobs[0], None, CancellationToken::new(), tx)
        .await
        .expect_err("corrupt in-place job must fail");
    assert!(matches!(err, EngineError::ProcessFailed { .. }));
    assert_eq!(
        fs::read(&broken_src).expect("broken source must be preserved"),
        broken_bytes
    );
    assert!(!broken_dst.exists(), "destination must not be created");
    assert_no_ffbach_temps(work_dir.path());
}

#[tokio::test]
async fn e2e_preflight_case_insensitive_collision_and_temp_scan_exclusion() {
    let suite = shared_fixtures();
    let input_dir = TempDir::new().expect("input temp dir");
    let out_dir = input_dir.path().join("out");
    let prober = LocalAudioProber::new();

    // Seed two colliding sources (differing in stem case + extension) plus a leftover `.tmp.flac`.
    let upper_wav = input_dir.path().join("Track.wav");
    let lower_flac = input_dir.path().join("track.flac");
    let leftover_tmp = input_dir.path().join(".ffbach.track.99999.1.tmp.flac");
    fs::copy(&suite.wav_16b_44k1_stereo, &upper_wav).expect("copy Track.wav");
    fs::copy(&suite.hires_96k_24b_stereo_flac_cover, &lower_flac).expect("copy track.flac");
    fs::write(&leftover_tmp, b"partial-temp-bytes").expect("write leftover temp file");

    let mut scanned: Vec<_> = fs::read_dir(input_dir.path())
        .expect("read input_dir")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.is_file() && is_scannable_audio_path(p))
        .collect();
    scanned.sort();

    assert_eq!(
        scanned.len(),
        2,
        "leftover .ffbach.*.tmp.flac must be excluded from scan: {scanned:?}"
    );
    assert!(!scanned.iter().any(|p| is_ffbach_temp_path(p)));

    let mut batch_inputs = Vec::new();
    for src in scanned {
        let probe = prober
            .probe(&IoEndpoint::local_path(&src))
            .await
            .expect("probe scanned input");
        let dst = resolve_destination_path(&src, None, Some(&out_dir), TargetFormat::Mp3, false);
        batch_inputs.push(BatchInput::new(
            IoEndpoint::local_path(src),
            IoEndpoint::local_path(dst),
            probe,
        ));
    }

    let mut mp3_cfg = JobConfig::default();
    mp3_cfg.format = TargetFormat::Mp3;

    // Case-insensitive pre-flight catches Track.mp3 vs track.mp3 before any execution starts.
    let err = plan_batch(
        &batch_inputs,
        &mp3_cfg,
        PlannerCapabilities::default(),
        CaseSensitivity::Insensitive,
    )
    .expect_err("case-insensitive collision must fail pre-flight");
    match err {
        PlanError::OutputCollision { sources, .. } => assert_eq!(sources.len(), 2),
        other => panic!("expected OutputCollision, got {other:?}"),
    }

    // Case-sensitive pre-flight treats Track.mp3 and track.mp3 as distinct.
    let ok_plan = plan_batch(
        &batch_inputs,
        &mp3_cfg,
        PlannerCapabilities::default(),
        CaseSensitivity::Sensitive,
    )
    .expect("case-sensitive plan must succeed");
    assert_eq!(ok_plan.jobs.len(), 2);
}

#[tokio::test]
async fn rename_atomic_failure_untracks_and_cleans_temp_file() {
    let suite = shared_fixtures();
    let prober = LocalAudioProber::new();
    let probe = prober
        .probe(&IoEndpoint::local_path(&suite.wav_16b_44k1_stereo))
        .await
        .expect("probe wav16");

    let mut cfg = JobConfig::default();
    cfg.format = TargetFormat::Flac;
    let decision = plan_action(&probe, &cfg, PlannerCapabilities::default()).expect("plan flac");

    let out_dir = TempDir::new().expect("create output temp dir");
    // Pre-create a directory at the exact destination path so `ffmpeg` succeeds writing `.tmp`
    // and the final `rename_atomic` fails deterministically on all platforms.
    let blocked_dst = out_dir.path().join("blocked.flac");
    fs::create_dir_all(&blocked_dst).expect("create blocking directory at destination");

    let job = PlannedJob {
        job_id: 99,
        source: IoEndpoint::local_path(&suite.wav_16b_44k1_stereo),
        destination: IoEndpoint::local_path(&blocked_dst),
        probe,
        action: decision.action,
        in_place: false,
        delete_source_after: false,
        estimated_weight: 1.0,
        warnings: vec![],
        decision_notes: vec![],
    };

    let supervisor = Arc::new(ProcessSupervisor::new());
    let engine = FfmpegAudioEngine::new()
        .with_process_supervisor(Arc::clone(&supervisor))
        .with_rename_retry(RenameRetryConfig {
            max_attempts: 1,
            initial_backoff: Duration::from_millis(1),
            max_backoff: Duration::from_millis(1),
        });

    let (tx, _rx) = mpsc::channel(16);
    let err = engine
        .execute_job(&job, None, CancellationToken::new(), tx)
        .await
        .expect_err("rename onto existing directory must fail");
    assert!(
        matches!(err, EngineError::Io { job_id: 99, .. }),
        "expected EngineError::Io for failed rename, got {err:?}"
    );
    assert!(
        supervisor.active_temp_paths().is_empty(),
        "failed rename must leave zero tracked temporary paths"
    );

    let leftover_temps: Vec<_> = fs::read_dir(out_dir.path())
        .expect("read out_dir")
        .map(|entry| entry.expect("dir entry").path())
        .filter(|path| is_ffbach_temp_path(path))
        .collect();
    assert!(
        leftover_temps.is_empty(),
        "failed rename must leave zero `.ffbach.*.tmp.*` files: {leftover_temps:?}"
    );
}

#[tokio::test]
async fn probe_volume_space_resolves_local_and_nested_nonexistent_dirs() {
    use ffbach_engine::{check_batch_disk_space, probe_volume_space};

    let tmp = TempDir::new().expect("create temp dir");
    let root_info = probe_volume_space(tmp.path().to_path_buf())
        .await
        .expect("probe existing TempDir volume");
    assert!(!root_info.volume_id.is_empty());
    assert!(!root_info.mount_point.is_empty());
    assert!(
        root_info.available_bytes > 0,
        "test temp volume must report positive available_bytes: {root_info:?}"
    );
    if let Some(total) = root_info.total_bytes {
        assert!(
            total >= root_info.available_bytes,
            "total_bytes ({total}) must be >= available_bytes ({})",
            root_info.available_bytes
        );
    }

    // Non-existent nested path must walk up to the same volume.
    let nested_nonexistent = tmp
        .path()
        .join("not_created_yet")
        .join("deep")
        .join("track.flac");
    let nested_info = probe_volume_space(nested_nonexistent.clone())
        .await
        .expect("probe nonexistent nested path volume");
    assert_eq!(nested_info.volume_id, root_info.volume_id);
    assert_eq!(nested_info.mount_point, root_info.mount_point);

    // Real batch disk-space check on a tiny synthetic job reports Ok on the host volume.
    let suite = shared_e2e_suite();
    let prober = LocalAudioProber::new();
    let probe = prober
        .probe(&IoEndpoint::local_path(&suite.wav_16b_44k1_stereo))
        .await
        .expect("probe fixture");
    let plan = ffbach_core::BatchPlan {
        jobs: vec![PlannedJob {
            job_id: 1,
            source: IoEndpoint::local_path(&suite.wav_16b_44k1_stereo),
            destination: IoEndpoint::local_path(&nested_nonexistent),
            probe,
            action: PlannedAction::StreamCopyFile,
            in_place: false,
            delete_source_after: false,
            estimated_weight: 2.0,
            warnings: vec![],
            decision_notes: vec![],
        }],
        warnings: vec![],
    };
    let outcome = check_batch_disk_space(&plan, CancellationToken::new())
        .await
        .expect("check_batch_disk_space");
    assert!(outcome.probe_warnings.is_empty());
    assert_eq!(outcome.report.volumes.len(), 1);
    assert_eq!(
        outcome.report.volumes[0].volume.volume_id,
        root_info.volume_id
    );
    assert_eq!(outcome.report.status, ffbach_core::DiskSpaceStatus::Ok);
}

#[tokio::test]
async fn estimated_size_bounds_cover_real_ffmpeg_outputs() {
    use ffbach_core::{BitDepthMode, estimate_job_size};

    let suite = shared_e2e_suite();
    let prober = LocalAudioProber::new();
    let probe = prober
        .probe(&IoEndpoint::local_path(&suite.wav_16b_44k1_stereo))
        .await
        .expect("probe fixture");

    let out_dir = TempDir::new().expect("create output dir");
    let engine = FfmpegAudioEngine::new();
    let caps = PlannerCapabilities::default();

    let cases: &[(&str, TargetFormat, BitDepthMode, Option<u32>)] = &[
        (
            "out_wav16.wav",
            TargetFormat::Wav,
            BitDepthMode::Bits16,
            None,
        ),
        (
            "out_wav24.wav",
            TargetFormat::Wav,
            BitDepthMode::Bits24,
            None,
        ),
        (
            "out_wav32f.wav",
            TargetFormat::Wav,
            BitDepthMode::Float32,
            None,
        ),
        ("out.flac", TargetFormat::Flac, BitDepthMode::Auto, None),
        ("out_alac.m4a", TargetFormat::Alac, BitDepthMode::Auto, None),
        (
            "out_aac.m4a",
            TargetFormat::Aac,
            BitDepthMode::Auto,
            Some(192),
        ),
        ("out.mp3", TargetFormat::Mp3, BitDepthMode::Auto, Some(192)),
        (
            "out.opus",
            TargetFormat::Opus,
            BitDepthMode::Auto,
            Some(128),
        ),
    ];

    for (idx, &(filename, format, bit_depth, bitrate_kbps)) in cases.iter().enumerate() {
        let mut cfg = JobConfig::default();
        cfg.format = format;
        cfg.bit_depth = bit_depth;
        cfg.bitrate_kbps = bitrate_kbps;

        let decision = plan_action(&probe, &cfg, caps).expect("plan action");
        let dst = out_dir.path().join(filename);
        let job = PlannedJob {
            job_id: (idx as u64) + 1,
            source: IoEndpoint::local_path(&suite.wav_16b_44k1_stereo),
            destination: IoEndpoint::local_path(&dst),
            probe: probe.clone(),
            action: decision.action,
            in_place: false,
            delete_source_after: false,
            estimated_weight: 2.0,
            warnings: vec![],
            decision_notes: vec![],
        };

        let est = estimate_job_size(&job);
        assert!(!est.used_fallback, "{filename} has known probe duration");

        let (tx, _rx) = mpsc::channel(16);
        let outcome = engine
            .execute_job(&job, None, CancellationToken::new(), tx)
            .await
            .unwrap_or_else(|err| panic!("execute {filename} failed: {err}"));
        let actual = outcome.output_bytes.expect("output_bytes must be reported");

        assert!(
            actual >= est.size.min_bytes && actual <= est.size.max_bytes,
            "{filename}: actual {actual} bytes outside estimated [{}, {}] (expected {})",
            est.size.min_bytes,
            est.size.max_bytes,
            est.size.expected_bytes
        );
    }
}
