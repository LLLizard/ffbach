use std::fs::{self, File};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use ffbach_core::{
    AudioProbe, BatchEvent, BatchInput, CaseSensitivity, IoEndpoint, JobConfig, LoudnormConfig,
    LoudnormMode, PlannerCapabilities, SilenceTrimConfig, TargetFormat, is_ffbach_temp_path,
    parse_loudnorm_json, plan_batch, probe_native, resolve_destination_path,
};
use ffbach_engine::{
    AudioEngine, BatchDispatcher, DispatcherConfig, EngineError, FfmpegAudioEngine,
    ProcessSupervisor, is_process_alive,
};
use ffbach_testkit::{FixtureSet, ffprobe_json, measure_max_volume_dbfs, shared_e2e_suite};
use serde_json::Value;
use tempfile::TempDir;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

fn shared_fixtures() -> &'static FixtureSet {
    shared_e2e_suite()
}

fn probe_file(path: &Path) -> AudioProbe {
    let mut file = File::open(path).expect("open audio fixture");
    let ext = path.extension().and_then(|e| e.to_str());
    probe_native(&mut file, ext).expect("native probe fixture")
}

fn audio_stream(doc: &Value) -> &Value {
    doc["streams"]
        .as_array()
        .expect("ffprobe streams")
        .iter()
        .find(|s| s["codec_type"] == "audio")
        .expect("audio stream")
}

fn measure_integrated_lufs(path: &Path) -> f64 {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-nostats", "-v", "info", "-i"])
        .arg(path)
        .args([
            "-map",
            "0:a:0",
            "-vn",
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ])
        .output()
        .expect("run ffmpeg loudnorm measurement");
    assert!(
        out.status.success(),
        "loudnorm measurement failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let m = parse_loudnorm_json(&String::from_utf8_lossy(&out.stderr))
        .expect("parse loudnorm JSON on output");
    m.input_i.expect("finite output integrated LUFS")
}

fn generate_lavfi_wav(path: &Path, filter: &str) {
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            filter,
            "-c:a",
            "pcm_s16le",
        ])
        .arg(path)
        .status()
        .expect("spawn ffmpeg lavfi");
    assert!(status.success(), "ffmpeg lavfi failed for {filter}");
}

#[tokio::test]
async fn e2e_loudnorm_linear_two_pass_events_normalization_and_osr_enforcement() {
    let suite = shared_fixtures();
    let out_dir = TempDir::new().expect("out dir");
    let dst = out_dir.path().join("normalized_linear.flac");

    // 44.1 kHz 16-bit WAV -> FLAC with 2-pass linear loudnorm (-16 LUFS, -1.5 dBTP) and no `-r`.
    let probe = probe_file(&suite.wav_16b_44k1_stereo);
    let mut cfg = JobConfig::default();
    cfg.format = TargetFormat::Flac;
    cfg.loudnorm = Some(LoudnormConfig::two_pass_linear());

    let plan = plan_batch(
        &[BatchInput::new(
            IoEndpoint::local_path(&suite.wav_16b_44k1_stereo),
            IoEndpoint::local_path(&dst),
            probe,
        )],
        &cfg,
        PlannerCapabilities::default(),
        CaseSensitivity::platform_default(),
    )
    .expect("plan 2-pass loudnorm");
    assert_eq!(plan.jobs.len(), 1);
    assert!(
        matches!(
            &plan.jobs[0].action,
            ffbach_core::PlannedAction::Convert(c) if c.two_pass_loudnorm
        ),
        "expected 2-pass Convert plan"
    );

    let engine = Arc::new(FfmpegAudioEngine::new());
    let dispatcher = BatchDispatcher::new(engine, DispatcherConfig::new().with_jobs(Some(1)));
    let (tx, mut rx) = mpsc::channel(256);
    let collector = tokio::spawn(async move {
        let mut events = Vec::new();
        while let Some(ev) = rx.recv().await {
            events.push(ev);
        }
        events
    });

    let report = dispatcher.run(plan, CancellationToken::new(), tx).await;
    let events = collector.await.unwrap();

    assert_eq!(report.summary.converted, 1);
    assert_eq!(report.summary.failed, 0);
    assert!(!report.cancelled);

    // Must emit progress events for BOTH Pass 1 and Pass 2.
    let saw_pass_1 = events
        .iter()
        .any(|ev| matches!(ev, BatchEvent::JobProgress { pass: 1, .. }));
    let saw_pass_2 = events
        .iter()
        .any(|ev| matches!(ev, BatchEvent::JobProgress { pass: 2, .. }));
    assert!(
        saw_pass_1,
        "expected pass 1 JobProgress event in {events:?}"
    );
    assert!(
        saw_pass_2,
        "expected pass 2 JobProgress event in {events:?}"
    );

    // Clean linear normalization must NOT emit a dynamic fallback warning.
    let dynamic_warnings: Vec<_> = events
        .iter()
        .filter(|ev| {
            matches!(
                ev,
                BatchEvent::Warning { message, .. } if message.to_ascii_lowercase().contains("dynamic")
            )
        })
        .collect();
    assert!(
        dynamic_warnings.is_empty(),
        "unexpected dynamic fallback warning on linear fixture: {dynamic_warnings:?}"
    );

    // Output sample rate MUST stay 44100 Hz (192 kHz loudnorm osr enforcement!).
    let doc = ffprobe_json(&dst).unwrap();
    let a = audio_stream(&doc);
    assert_eq!(a["codec_name"], "flac");
    assert_eq!(a["sample_rate"], "44100");
    assert_eq!(a["sample_fmt"], "s16");
    assert_eq!(a["channels"].as_u64(), Some(2));

    // Integrated loudness of the normalized output should land near -16 LUFS.
    let measured_out = measure_integrated_lufs(&dst);
    assert!(
        (measured_out - (-16.0)).abs() <= 1.5,
        "expected output integrated loudness near -16.0 LUFS, got {measured_out:.2} LUFS"
    );
}

#[tokio::test]
async fn e2e_loudnorm_linear_silent_file_inf_fallback_and_warning() {
    let work = TempDir::new().expect("work dir");
    let silent_wav = work.path().join("silent.wav");
    let dst = work.path().join("out/silent.flac");
    generate_lavfi_wav(&silent_wav, "anullsrc=r=44100:cl=stereo:d=1.0");

    let probe = probe_file(&silent_wav);
    let mut cfg = JobConfig::default();
    cfg.format = TargetFormat::Flac;
    cfg.loudnorm = Some(LoudnormConfig::two_pass_linear());

    let plan = plan_batch(
        &[BatchInput::new(
            IoEndpoint::local_path(&silent_wav),
            IoEndpoint::local_path(&dst),
            probe,
        )],
        &cfg,
        PlannerCapabilities::default(),
        CaseSensitivity::platform_default(),
    )
    .expect("plan silent loudnorm");

    let engine = Arc::new(FfmpegAudioEngine::new());
    let dispatcher = BatchDispatcher::new(engine, DispatcherConfig::new().with_jobs(Some(1)));
    let (tx, mut rx) = mpsc::channel(128);
    let collector = tokio::spawn(async move {
        let mut events = Vec::new();
        while let Some(ev) = rx.recv().await {
            events.push(ev);
        }
        events
    });

    let report = dispatcher.run(plan, CancellationToken::new(), tx).await;
    let events = collector.await.unwrap();

    assert_eq!(report.summary.converted, 1);
    assert_eq!(report.summary.failed, 0);
    assert!(dst.exists());

    let saw_silent_warning = events.iter().any(|ev| {
        matches!(
            ev,
            BatchEvent::Warning { job_id: Some(1), message }
                if message.contains("silent") && message.contains("-inf")
        )
    });
    assert!(
        saw_silent_warning,
        "expected explicit -inf silent-file warning, got events: {events:?}"
    );

    let doc = ffprobe_json(&dst).unwrap();
    let a = audio_stream(&doc);
    assert_eq!(a["codec_name"], "flac");
    assert_eq!(a["sample_rate"], "44100");
    assert_eq!(a["channels"].as_u64(), Some(2));
}

#[tokio::test]
async fn e2e_loudnorm_linear_dynamic_fallback_emits_explicit_warning() {
    let work = TempDir::new().expect("work dir");
    let high_crest = work.path().join("high_crest.wav");
    let dst = work.path().join("out/high_crest.flac");
    // Short -1 dBFS burst + quiet -46 dBFS tail: target -10 LUFS / -2 dBTP cannot be satisfied
    // linearly without violating the -2 dBTP ceiling, forcing FFmpeg Pass 2 into dynamic mode.
    generate_lavfi_wav(
        &high_crest,
        "aevalsrc=if(lt(t\\,0.05)\\,0.9*sin(2*PI*1000*t)\\,0.005*sin(2*PI*440*t)):s=44100:d=3.0",
    );

    let probe = probe_file(&high_crest);
    let mut cfg = JobConfig::default();
    cfg.format = TargetFormat::Flac;
    cfg.loudnorm = Some(LoudnormConfig {
        mode: LoudnormMode::TwoPassLinear,
        target_lufs: -10.0,
        target_tp: -2.0,
        target_lra: 11.0,
    });

    let plan = plan_batch(
        &[BatchInput::new(
            IoEndpoint::local_path(&high_crest),
            IoEndpoint::local_path(&dst),
            probe,
        )],
        &cfg,
        PlannerCapabilities::default(),
        CaseSensitivity::platform_default(),
    )
    .expect("plan dynamic fallback test");

    let engine = Arc::new(FfmpegAudioEngine::new());
    let dispatcher = BatchDispatcher::new(engine, DispatcherConfig::new().with_jobs(Some(1)));
    let (tx, mut rx) = mpsc::channel(128);
    let collector = tokio::spawn(async move {
        let mut events = Vec::new();
        while let Some(ev) = rx.recv().await {
            events.push(ev);
        }
        events
    });

    let report = dispatcher.run(plan, CancellationToken::new(), tx).await;
    let events = collector.await.unwrap();

    assert_eq!(report.summary.converted, 1);
    assert_eq!(report.summary.failed, 0);
    assert!(dst.exists());

    let saw_dynamic_warning = events.iter().any(|ev| {
        matches!(
            ev,
            BatchEvent::Warning { job_id: Some(1), message }
                if message.contains("dynamic mode")
        )
    });
    assert!(
        saw_dynamic_warning,
        "expected explicit dynamic-mode fallback warning from Pass 2, got events: {events:?}"
    );

    let doc = ffprobe_json(&dst).unwrap();
    let a = audio_stream(&doc);
    assert_eq!(a["codec_name"], "flac");
    assert_eq!(a["sample_rate"], "44100");
}

#[tokio::test]
async fn e2e_highpass_attenuates_low_frequency_and_trim_silence_shortens_duration() {
    let work = TempDir::new().expect("work dir");

    // 1. High-pass filter at 300 Hz strongly attenuates a pure 40 Hz sub-bass tone and emits
    //    the phase overshoot warning on integer output without loudnorm.
    let sub_wav = work.path().join("sub_40hz.wav");
    let sub_out = work.path().join("out/sub_40hz_hp.flac");
    generate_lavfi_wav(&sub_wav, "sine=frequency=40:sample_rate=44100:duration=1.0");
    let before_db = measure_max_volume_dbfs(&sub_wav).unwrap();

    let probe_sub = probe_file(&sub_wav);
    let mut hp_cfg = JobConfig::default();
    hp_cfg.format = TargetFormat::Flac;
    hp_cfg.highpass_hz = Some(300.0);

    let hp_plan = plan_batch(
        &[BatchInput::new(
            IoEndpoint::local_path(&sub_wav),
            IoEndpoint::local_path(&sub_out),
            probe_sub,
        )],
        &hp_cfg,
        PlannerCapabilities::default(),
        CaseSensitivity::platform_default(),
    )
    .unwrap();
    assert!(
        hp_plan.jobs[0]
            .warnings
            .iter()
            .any(|w| w.contains("phase overshoot")),
        "expected phase overshoot warning on integer highpass without loudnorm"
    );

    let engine: Arc<dyn AudioEngine> = Arc::new(FfmpegAudioEngine::new());
    let dispatcher = BatchDispatcher::new(engine, DispatcherConfig::new());
    let (tx, _rx) = mpsc::channel(64);
    let hp_report = dispatcher.run(hp_plan, CancellationToken::new(), tx).await;
    assert_eq!(hp_report.summary.converted, 1);

    let after_db = measure_max_volume_dbfs(&sub_out).unwrap();
    assert!(
        before_db - after_db >= 20.0,
        "expected >= 20 dB attenuation of 40 Hz tone with 300 Hz 2-pole highpass (before={before_db:.2} dB, after={after_db:.2} dB)"
    );

    // 2. Trim silence trims leading 1.0s and trailing 1.2s digital silence around a 0.8s tone.
    let padded_wav = work.path().join("padded_silence.wav");
    let trimmed_out = work.path().join("out/trimmed.flac");
    generate_lavfi_wav(
        &padded_wav,
        "aevalsrc=if(between(t\\,1.0\\,1.8)\\,0.5*sin(2*PI*440*t)\\,0):s=44100:d=3.0",
    );

    let probe_pad = probe_file(&padded_wav);
    let mut trim_cfg = JobConfig::default();
    trim_cfg.format = TargetFormat::Flac;
    trim_cfg.trim_silence = Some(SilenceTrimConfig::default());

    let trim_plan = plan_batch(
        &[BatchInput::new(
            IoEndpoint::local_path(&padded_wav),
            IoEndpoint::local_path(&trimmed_out),
            probe_pad,
        )],
        &trim_cfg,
        PlannerCapabilities::default(),
        CaseSensitivity::platform_default(),
    )
    .unwrap();

    let (tx2, _rx2) = mpsc::channel(64);
    let trim_report = dispatcher
        .run(trim_plan, CancellationToken::new(), tx2)
        .await;
    assert_eq!(trim_report.summary.converted, 1);

    let trim_doc = ffprobe_json(&trimmed_out).unwrap();
    let trimmed_duration: f64 = trim_doc["format"]["duration"]
        .as_str()
        .expect("ffprobe duration string")
        .parse()
        .expect("parse duration f64");
    assert!(
        trimmed_duration > 0.4 && trimmed_duration < 1.6,
        "expected trimmed duration near ~0.8s..1.3s (down from 3.0s), got {trimmed_duration:.3}s"
    );
}

#[tokio::test]
async fn e2e_two_pass_loudnorm_cancellation_leaves_zero_tmp_and_zero_orphans() {
    let work = TempDir::new().expect("work dir");
    let long_wav = work.path().join("long_cancel.wav");
    let out_dir = work.path().join("out");
    let dst = out_dir.join("long_cancel.flac");
    generate_lavfi_wav(
        &long_wav,
        "anoisesrc=color=pink:seed=77:amplitude=0.4:r=48000:d=20.0",
    );

    let probe = probe_file(&long_wav);
    let mut cfg = JobConfig::default();
    cfg.format = TargetFormat::Flac;
    cfg.compression = Some(12);
    cfg.loudnorm = Some(LoudnormConfig::two_pass_linear());

    let plan = plan_batch(
        &[BatchInput::new(
            IoEndpoint::local_path(&long_wav),
            IoEndpoint::local_path(&dst),
            probe,
        )],
        &cfg,
        PlannerCapabilities::default(),
        CaseSensitivity::platform_default(),
    )
    .unwrap();

    let supervisor = Arc::new(ProcessSupervisor::new());
    let engine = FfmpegAudioEngine::new().with_process_supervisor(Arc::clone(&supervisor));
    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    let (tx, mut rx) = mpsc::channel(64);

    // Wait until ffmpeg emits a progress update or a short timer elapses, then cancel mid-flight.
    let canceller = tokio::spawn(async move {
        let _ = tokio::time::timeout(Duration::from_millis(80), async {
            while let Some(ev) = rx.recv().await {
                if matches!(ev, BatchEvent::JobProgress { .. }) {
                    break;
                }
            }
        })
        .await;
        cancel_trigger.cancel();
    });

    let res = engine.execute_job(&plan.jobs[0], None, cancel, tx).await;
    let _ = canceller.await;

    assert!(
        matches!(res, Err(EngineError::Cancelled { job_id: 1 })),
        "expected EngineError::Cancelled, got {res:?}"
    );
    assert!(!dst.exists(), "cancelled 2-pass job must not commit output");

    if out_dir.exists() {
        for entry in fs::read_dir(&out_dir).unwrap() {
            let p = entry.unwrap().path();
            assert!(
                !is_ffbach_temp_path(&p),
                "leftover temp file after 2-pass cancellation: {}",
                p.display()
            );
        }
    }

    for pid in supervisor.active_child_pids() {
        assert!(
            !is_process_alive(pid),
            "orphan ffmpeg child pid {pid} survived 2-pass cancellation"
        );
    }
}

#[tokio::test]
async fn trim_silence_all_silent_in_place_preserves_original_across_codecs() {
    let work = TempDir::new().expect("work dir");
    let seed_wav = work.path().join("quiet_seed.wav");
    // -70 dBFS pink noise (amplitude ~0.000316): completely below the default -50 dB threshold.
    generate_lavfi_wav(
        &seed_wav,
        "anoisesrc=color=pink:seed=19:amplitude=0.0003:r=48000:d=1.5",
    );
    let seed_bytes = fs::read(&seed_wav).expect("read quiet seed bytes");

    let engine = FfmpegAudioEngine::new();
    for format in [TargetFormat::Wav, TargetFormat::Flac, TargetFormat::Opus] {
        let case_dir = work.path().join(format!("case_{}", format.extension()));
        fs::create_dir_all(&case_dir).expect("create case dir");
        let src = case_dir.join("quiet_recording.wav");
        fs::write(&src, &seed_bytes).expect("seed source wav");

        let dst = resolve_destination_path(&src, None, None, format, true);
        let probe = probe_file(&src);

        let mut cfg = JobConfig::default();
        cfg.format = format;
        cfg.trim_silence = Some(SilenceTrimConfig::default());
        cfg.in_place = true;
        cfg.delete_source = true;

        let plan = plan_batch(
            &[BatchInput::new(
                IoEndpoint::local_path(&src),
                IoEndpoint::local_path(&dst),
                probe,
            )],
            &cfg,
            PlannerCapabilities::default(),
            CaseSensitivity::platform_default(),
        )
        .expect("plan trim-silence in-place batch");

        let (tx, _rx) = mpsc::channel(32);
        let err = engine
            .execute_job(&plan.jobs[0], None, CancellationToken::new(), tx)
            .await
            .expect_err("all-silent --trim-silence job must fail before commit");

        assert!(
            matches!(
                err,
                EngineError::ProcessFailed { job_id: 1, ref message }
                    if message.contains("--trim-silence")
            ),
            "expected explicit --trim-silence failure for {format:?}, got {err:?}"
        );

        assert!(
            src.exists(),
            "original source must be preserved on failure for {format:?}"
        );
        assert_eq!(
            fs::read(&src).expect("re-read original source"),
            seed_bytes,
            "original source bytes must remain untouched for {format:?}"
        );
        if format != TargetFormat::Wav {
            assert!(
                !dst.exists(),
                "empty output must never be committed for {format:?}"
            );
        }
        for entry in fs::read_dir(&case_dir).expect("read case dir") {
            let p = entry.expect("dir entry").path();
            assert!(
                !is_ffbach_temp_path(&p),
                "leftover temp file after empty-output rejection ({format:?}): {}",
                p.display()
            );
        }
    }
}

#[tokio::test]
async fn trim_silence_with_loudnorm_linear_all_silent_fails_safely() {
    let work = TempDir::new().expect("work dir");
    let src = work.path().join("quiet_voice.wav");
    generate_lavfi_wav(
        &src,
        "anoisesrc=color=pink:seed=23:amplitude=0.0003:r=48000:d=1.5",
    );
    let original_bytes = fs::read(&src).expect("read original bytes");

    let engine = FfmpegAudioEngine::new();
    for format in [TargetFormat::Wav, TargetFormat::Flac] {
        let dst = resolve_destination_path(&src, None, None, format, true);
        let probe = probe_file(&src);

        let mut cfg = JobConfig::default();
        cfg.format = format;
        cfg.trim_silence = Some(SilenceTrimConfig::default());
        cfg.loudnorm = Some(LoudnormConfig::two_pass_linear());
        cfg.in_place = true;
        cfg.delete_source = true;

        let plan = plan_batch(
            &[BatchInput::new(
                IoEndpoint::local_path(&src),
                IoEndpoint::local_path(&dst),
                probe,
            )],
            &cfg,
            PlannerCapabilities::default(),
            CaseSensitivity::platform_default(),
        )
        .expect("plan combined trim-silence + loudnorm-linear");

        let (tx, _rx) = mpsc::channel(32);
        let err = engine
            .execute_job(&plan.jobs[0], None, CancellationToken::new(), tx)
            .await
            .expect_err("all-silent --trim-silence --loudnorm-linear must fail safely");

        assert!(
            matches!(
                err,
                EngineError::ProcessFailed { job_id: 1, ref message }
                    if message.contains("--trim-silence")
            ),
            "expected explicit --trim-silence failure for 2-pass {format:?}, got {err:?}"
        );

        assert!(src.exists(), "source must remain preserved for {format:?}");
        assert_eq!(
            fs::read(&src).expect("re-read source"),
            original_bytes,
            "source bytes must remain intact for 2-pass {format:?}"
        );
        if format != TargetFormat::Wav {
            assert!(
                !dst.exists(),
                "empty 2-pass output must never be committed for {format:?}"
            );
        }
        for entry in fs::read_dir(work.path()).expect("read work dir") {
            let p = entry.expect("dir entry").path();
            assert!(
                !is_ffbach_temp_path(&p),
                "leftover temp file after 2-pass rejection ({format:?}): {}",
                p.display()
            );
        }
    }
}
