use std::collections::HashSet;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::Command as StdCommand;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use ffbach_core::{
    AudioProbe, BatchEvent, BatchPlan, ConversionPlan, IoEndpoint, JobConfig, PlannedAction,
    PlannedJob, PlannerCapabilities, ProbeSource, SampleFormat, TargetFormat, is_ffbach_temp_path,
    plan_action, scan_mp4_faststart,
};
use ffbach_engine::{
    AudioEngine, AudioProber, BatchDispatcher, DispatcherConfig, FfmpegAudioEngine,
    JobExecutionOptions, LocalAudioProber, ProcessSupervisor, ThreadBudget,
    build_ffmpeg_args_with_budget, is_process_alive, probe_endpoints,
};
use ffbach_testkit::{
    FixtureSet, ffprobe_json, parse_trailing_auto_aresample, shared_e2e_suite, shared_long_wav,
};
use serde_json::Value;
use tempfile::TempDir;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

struct DispatcherFixtures {
    suite: &'static FixtureSet,
    long_wav_8s: PathBuf,
}

fn shared_fixtures() -> &'static DispatcherFixtures {
    static FIXTURES: OnceLock<DispatcherFixtures> = OnceLock::new();
    FIXTURES.get_or_init(|| DispatcherFixtures {
        suite: shared_e2e_suite(),
        long_wav_8s: shared_long_wav(8, 5150),
    })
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
    let leftovers: Vec<PathBuf> = fs::read_dir(dir)
        .expect("read output dir")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| is_ffbach_temp_path(path))
        .collect();
    assert!(
        leftovers.is_empty(),
        "found leftover .ffbach.*.tmp.* files: {leftovers:?}"
    );
}

#[tokio::test]
async fn e2e_ffmpeg_progress_pipe_streams_monotonic_updates_and_valid_output() {
    let fixtures = shared_fixtures();
    let out_dir = TempDir::new().expect("temp output dir");
    let dst = out_dir.path().join("long_8s.flac");

    let prober = LocalAudioProber::new();
    let probe = prober
        .probe(&IoEndpoint::local_path(&fixtures.long_wav_8s))
        .await
        .expect("probe 8s wav");

    let mut cfg = JobConfig::default();
    cfg.format = TargetFormat::Flac;
    cfg.compression = Some(8);
    let decision = plan_action(&probe, &cfg, PlannerCapabilities::default()).unwrap();

    let job = PlannedJob {
        job_id: 42,
        source: IoEndpoint::local_path(&fixtures.long_wav_8s),
        destination: IoEndpoint::local_path(&dst),
        probe,
        action: decision.action,
        in_place: false,
        delete_source_after: false,
        estimated_weight: 8.0,
        warnings: decision.warnings,
        decision_notes: decision.decision_notes,
    };

    let (tx, mut rx) = mpsc::channel(64);
    let collector = tokio::spawn(async move {
        let mut events = Vec::new();
        while let Some(ev) = rx.recv().await {
            events.push(ev);
        }
        events
    });

    let engine = FfmpegAudioEngine::new();
    let outcome = engine
        .execute_job_with_options(
            &job,
            None,
            JobExecutionOptions {
                thread_budget: ThreadBudget::Capped {
                    threads: 2,
                    filter_threads: 2,
                },
            },
            CancellationToken::new(),
            tx,
        )
        .await
        .expect("8s FLAC conversion must succeed");
    assert_eq!(outcome.job_id, 42);
    assert!(outcome.output_bytes.unwrap_or(0) > 0);
    assert_no_ffbach_temps(out_dir.path());

    let events = collector.await.expect("collector task");
    assert!(matches!(
        events.first(),
        Some(BatchEvent::JobStarted { job_id: 42, .. })
    ));
    assert!(matches!(
        events.last(),
        Some(BatchEvent::JobCompleted { job_id: 42, .. })
    ));

    let progress_times: Vec<f64> = events
        .iter()
        .filter_map(|ev| match ev {
            BatchEvent::JobProgress {
                job_id: 42,
                pass: 1,
                out_time_secs,
                ..
            } => Some(*out_time_secs),
            _ => None,
        })
        .collect();
    assert!(
        !progress_times.is_empty(),
        "expected at least one JobProgress update from -progress pipe:1"
    );
    for pair in progress_times.windows(2) {
        assert!(
            pair[1] >= pair[0],
            "out_time_secs must be monotonically non-decreasing: {progress_times:?}"
        );
    }
    assert!(
        *progress_times.last().unwrap() >= 7.5,
        "final progress out_time_secs should approach 8.0s, got {:?}",
        progress_times.last()
    );

    let meta = ffprobe_json(&dst).expect("ffprobe converted flac");
    let stream = audio_stream(&meta);
    assert_eq!(stream["codec_name"], "flac");
    assert_eq!(stream["sample_rate"], "48000");
    assert_eq!(stream["channels"], 2);
}

#[tokio::test]
async fn e2e_dispatcher_runs_mixed_batch_and_verifies_ffprobe_and_zero_auto_aresample() {
    let fixtures = shared_fixtures();
    let out_dir = TempDir::new().expect("temp output dir");
    let prober = LocalAudioProber::new();

    // Job 1: 96k/24b WAV -> 48k/24b FLAC (Convert with SoX resampling + 24-bit raw flag)
    let hires_probe = prober
        .probe(&IoEndpoint::local_path(
            &fixtures.suite.hires_96k_24b_stereo_wav,
        ))
        .await
        .expect("probe hires wav");
    let mut flac_48k_cfg = JobConfig::default();
    flac_48k_cfg.format = TargetFormat::Flac;
    flac_48k_cfg.sample_rate = Some(48_000);
    let hires_decision =
        plan_action(&hires_probe, &flac_48k_cfg, PlannerCapabilities::default()).unwrap();
    assert!(matches!(hires_decision.action, PlannedAction::Convert(_)));
    let hires_dst = out_dir.path().join("hires_48k_24b.flac");

    // Verify zero trailing auto_aresample even with capped Tail Optimization threads + progress pipe!
    let verbose_dst = out_dir.path().join("verbose_check.flac");
    let mut verbose_args = build_ffmpeg_args_with_budget(
        &fixtures.suite.hires_96k_24b_stereo_wav,
        &verbose_dst,
        &hires_decision.action,
        ThreadBudget::Capped {
            threads: 2,
            filter_threads: 2,
        },
    )
    .expect("convert args");
    // Swap `-v error` -> `-v verbose` to inspect the exact FFmpeg filtergraph.
    if let Some(pos) = verbose_args.iter().position(|a| a == "-v") {
        verbose_args[pos + 1] = "verbose".into();
    }
    let verbose_out = StdCommand::new("ffmpeg")
        .args(&verbose_args)
        .output()
        .expect("run ffmpeg -v verbose");
    assert!(
        verbose_out.status.success(),
        "verbose ffmpeg failed: {}",
        String::from_utf8_lossy(&verbose_out.stderr)
    );
    let trailing_auto =
        parse_trailing_auto_aresample(&String::from_utf8_lossy(&verbose_out.stderr));
    assert!(
        trailing_auto.is_empty(),
        "unexpected trailing auto_aresample with thread budget + progress pipe: {trailing_auto:?}"
    );
    let _ = fs::remove_file(&verbose_dst);

    // Job 2: 8s WAV -> FLAC (heaviest Convert job)
    let long_probe = prober
        .probe(&IoEndpoint::local_path(&fixtures.long_wav_8s))
        .await
        .expect("probe 8s wav");
    let mut flac_cfg = JobConfig::default();
    flac_cfg.format = TargetFormat::Flac;
    let long_decision =
        plan_action(&long_probe, &flac_cfg, PlannerCapabilities::default()).unwrap();
    let long_dst = out_dir.path().join("long_8s.flac");

    // Job 3: WAV 16b -> WAV (StreamCopyFile)
    let wav_probe = prober
        .probe(&IoEndpoint::local_path(&fixtures.suite.wav_16b_44k1_stereo))
        .await
        .expect("probe wav16");
    let mut wav_cfg = JobConfig::default();
    wav_cfg.format = TargetFormat::Wav;
    let copy_decision = plan_action(&wav_probe, &wav_cfg, PlannerCapabilities::default()).unwrap();
    assert_eq!(copy_decision.action, PlannedAction::StreamCopyFile);
    let copy_dst = out_dir.path().join("stream_copy.wav");

    // Job 4: non-faststart AAC M4A -> faststart M4A (StreamCopyRemux)
    let aac_probe = prober
        .probe(&IoEndpoint::local_path(
            &fixtures.suite.aac_48k_256k_nofaststart,
        ))
        .await
        .expect("probe aac");
    let mut aac_cfg = JobConfig::default();
    aac_cfg.format = TargetFormat::Aac;
    let remux_decision = plan_action(&aac_probe, &aac_cfg, PlannerCapabilities::default()).unwrap();
    assert!(matches!(
        remux_decision.action,
        PlannedAction::StreamCopyRemux(_)
    ));
    let remux_dst = out_dir.path().join("remux_faststart.m4a");

    // Job 5: SkipExisting
    let skip_dst = out_dir.path().join("already_exists.wav");

    let plan = BatchPlan {
        jobs: vec![
            PlannedJob {
                job_id: 1,
                source: IoEndpoint::local_path(&fixtures.suite.hires_96k_24b_stereo_wav),
                destination: IoEndpoint::local_path(&hires_dst),
                probe: hires_probe,
                action: hires_decision.action,
                in_place: false,
                delete_source_after: false,
                estimated_weight: 1.0,
                warnings: hires_decision.warnings,
                decision_notes: hires_decision.decision_notes,
            },
            PlannedJob {
                job_id: 2,
                source: IoEndpoint::local_path(&fixtures.long_wav_8s),
                destination: IoEndpoint::local_path(&long_dst),
                probe: long_probe,
                action: long_decision.action,
                in_place: false,
                delete_source_after: false,
                estimated_weight: 8.0,
                warnings: long_decision.warnings,
                decision_notes: long_decision.decision_notes,
            },
            PlannedJob {
                job_id: 3,
                source: IoEndpoint::local_path(&fixtures.suite.wav_16b_44k1_stereo),
                destination: IoEndpoint::local_path(&copy_dst),
                probe: wav_probe.clone(),
                action: copy_decision.action,
                in_place: false,
                delete_source_after: false,
                estimated_weight: 1.0,
                warnings: copy_decision.warnings,
                decision_notes: copy_decision.decision_notes,
            },
            PlannedJob {
                job_id: 4,
                source: IoEndpoint::local_path(&fixtures.suite.aac_48k_256k_nofaststart),
                destination: IoEndpoint::local_path(&remux_dst),
                probe: aac_probe,
                action: remux_decision.action,
                in_place: false,
                delete_source_after: false,
                estimated_weight: 1.0,
                warnings: remux_decision.warnings,
                decision_notes: remux_decision.decision_notes,
            },
            PlannedJob {
                job_id: 5,
                source: IoEndpoint::local_path(&fixtures.suite.wav_16b_44k1_stereo),
                destination: IoEndpoint::local_path(&skip_dst),
                probe: wav_probe,
                action: PlannedAction::SkipExisting,
                in_place: false,
                delete_source_after: false,
                estimated_weight: 0.0,
                warnings: vec![],
                decision_notes: vec![],
            },
        ],
        warnings: vec![],
    };

    let (tx, mut rx) = mpsc::channel(256);
    let collector = tokio::spawn(async move {
        let mut events = Vec::new();
        while let Some(ev) = rx.recv().await {
            events.push(ev);
        }
        events
    });

    let engine = Arc::new(FfmpegAudioEngine::new());
    let dispatcher = BatchDispatcher::new(engine, DispatcherConfig::new());
    let report = dispatcher.run(plan, CancellationToken::new(), tx).await;

    assert!(!report.cancelled);
    assert!(report.failures.is_empty());
    assert_eq!(report.summary.total, 5);
    assert_eq!(report.summary.converted, 2);
    assert_eq!(report.summary.stream_copied, 2);
    assert_eq!(report.summary.skipped, 1);
    assert_eq!(report.summary.failed, 0);
    assert!(report.summary.input_bytes > 0);
    assert!(report.summary.output_bytes > 0);
    assert_no_ffbach_temps(out_dir.path());

    // Verify real output properties via ffprobe & byte comparison.
    let hires_meta = ffprobe_json(&hires_dst).expect("ffprobe hires flac");
    let hires_stream = audio_stream(&hires_meta);
    assert_eq!(hires_stream["codec_name"], "flac");
    assert_eq!(hires_stream["sample_rate"], "48000");
    assert_eq!(hires_stream["bits_per_raw_sample"], "24");

    assert_eq!(
        fs::read(&copy_dst).unwrap(),
        fs::read(&fixtures.suite.wav_16b_44k1_stereo).unwrap()
    );

    let mut remux_file = File::open(&remux_dst).expect("open remuxed m4a");
    assert!(scan_mp4_faststart(&mut remux_file).expect("scan faststart"));

    let events = collector.await.expect("collector");
    assert!(matches!(
        events.first(),
        Some(BatchEvent::BatchStarted { total_jobs: 5, .. })
    ));
    assert!(matches!(
        events.last(),
        Some(BatchEvent::BatchFinished { .. })
    ));
    assert!(
        events
            .iter()
            .any(|ev| matches!(ev, BatchEvent::JobProgress { job_id: 2, .. }))
    );
    assert!(
        events
            .iter()
            .any(|ev| matches!(ev, BatchEvent::JobSkipped { job_id: 5, .. }))
    );
}

fn make_paced_flac_job(job_id: u64, source: &Path, destination: &Path) -> PlannedJob {
    let file_size_bytes = fs::metadata(source).map(|m| m.len()).unwrap_or(0);
    PlannedJob {
        job_id,
        source: IoEndpoint::local_path(source),
        destination: IoEndpoint::local_path(destination),
        probe: AudioProbe {
            codec: "pcm_s16le".to_string(),
            is_lossy: false,
            container: "wav".to_string(),
            sample_rate: 48_000,
            channels: 2,
            channel_layout: Some("stereo".to_string()),
            sample_format: Some(SampleFormat::Int(16)),
            bitrate_bps: Some(1_536_000),
            duration_secs: Some(8.0),
            file_size_bytes,
            has_video_track: false,
            cover_art: None,
            mp4_faststart: None,
            probe_source: ProbeSource::Native,
        },
        action: PlannedAction::Convert(ConversionPlan {
            encoder: "flac".to_string(),
            container: "flac".to_string(),
            sample_rate: 48_000,
            channels: 2,
            sample_format: Some(SampleFormat::Int(16)),
            bitrate_bps: None,
            compression: Some(5),
            filter_chain: vec!["arealtime".to_string()],
            codec_args: vec!["-compression_level".to_string(), "5".to_string()],
            strip_cover: true,
            copy_cover_stream_index: None,
            two_pass_loudnorm: false,
        }),
        in_place: false,
        delete_source_after: false,
        estimated_weight: 8.0,
        warnings: vec![],
        decision_notes: vec![],
    }
}

#[tokio::test]
async fn e2e_dispatcher_mid_batch_cancellation_stops_queue_and_leaves_zero_tmp_or_orphans() {
    let fixtures = shared_fixtures();
    let out_dir = TempDir::new().expect("temp output dir");
    let supervisor = Arc::new(ProcessSupervisor::new());
    let engine =
        Arc::new(FfmpegAudioEngine::new().with_process_supervisor(Arc::clone(&supervisor)));

    let jobs: Vec<PlannedJob> = (1..=6)
        .map(|id| {
            make_paced_flac_job(
                id,
                &fixtures.long_wav_8s,
                &out_dir.path().join(format!("paced_{id}.flac")),
            )
        })
        .collect();
    let plan = BatchPlan {
        jobs,
        warnings: vec![],
    };

    let cancel = CancellationToken::new();
    let (tx, mut rx) = mpsc::channel(128);
    let collector = tokio::spawn(async move {
        let mut events = Vec::new();
        while let Some(ev) = rx.recv().await {
            events.push(ev);
        }
        events
    });

    let dispatcher = BatchDispatcher::new(engine, DispatcherConfig::new().with_jobs(Some(2)));
    let run_cancel = cancel.clone();
    let run_task = tokio::spawn(async move { dispatcher.run(plan, run_cancel, tx).await });

    // Wait until both concurrent workers have active `ffmpeg` PIDs, then trigger cancellation.
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut observed_pids: HashSet<u32> = HashSet::new();
    while Instant::now() < deadline {
        for pid in supervisor.active_child_pids() {
            observed_pids.insert(pid);
        }
        if observed_pids.len() >= 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        !observed_pids.is_empty(),
        "expected at least 1 active ffmpeg child PID before cancellation"
    );

    cancel.cancel();
    let report = run_task.await.expect("dispatcher task");
    let events = collector.await.expect("collector task");

    assert!(report.cancelled);
    assert_eq!(report.summary.failed, 0);
    assert!(
        report.summary.converted < 6,
        "cancellation should abort remaining jobs"
    );

    let started_count = events
        .iter()
        .filter(|ev| matches!(ev, BatchEvent::JobStarted { .. }))
        .count();
    assert!(
        started_count <= 2,
        "queued jobs must not launch after cancel; started_count={started_count}"
    );
    assert!(matches!(
        events.last(),
        Some(BatchEvent::BatchFinished { .. })
    ));

    assert_no_ffbach_temps(out_dir.path());
    assert!(supervisor.active_child_pids().is_empty());
    assert!(supervisor.active_temp_paths().is_empty());

    // Confirm zero orphan `ffmpeg` processes survive.
    for pid in observed_pids {
        let wait_dead = Instant::now() + Duration::from_secs(3);
        while is_process_alive(pid) && Instant::now() < wait_dead {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            !is_process_alive(pid),
            "orphan ffmpeg process survived cancellation: pid={pid}"
        );
    }
}

#[tokio::test]
async fn e2e_probe_endpoints_probes_fixture_suite_in_parallel() {
    let suite = &shared_fixtures().suite;
    let endpoints = vec![
        IoEndpoint::local_path(&suite.wav_16b_44k1_stereo),
        IoEndpoint::local_path(&suite.wav_32f_48k_stereo),
        IoEndpoint::local_path(&suite.hires_96k_24b_stereo_wav),
        IoEndpoint::local_path(&suite.hires_96k_24b_stereo_flac_cover),
        IoEndpoint::local_path(&suite.alac_48k_24b_cover_png),
        IoEndpoint::local_path(&suite.mp3_44k1_320k_cover),
        IoEndpoint::local_path(&suite.aac_48k_256k_nofaststart),
        IoEndpoint::local_path(&suite.opus_48k_mono),
        IoEndpoint::local_path(&suite.multichannel_6ch_48k_wav),
        IoEndpoint::local_path(&suite.video_container_mp4),
    ];

    let prober = Arc::new(LocalAudioProber::new());
    let results = probe_endpoints(prober, endpoints.clone(), 4, CancellationToken::new()).await;

    assert_eq!(results.len(), endpoints.len());
    for (idx, (ep, res)) in results.into_iter().enumerate() {
        assert_eq!(
            ep, endpoints[idx],
            "parallel probe must preserve input order"
        );
        let probe = res.expect("all standard fixtures must probe cleanly");
        assert_eq!(probe.probe_source, ProbeSource::Native);
    }
}
