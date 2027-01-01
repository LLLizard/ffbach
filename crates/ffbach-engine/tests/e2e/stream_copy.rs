use std::fs::{self, File};
use std::path::Path;

use ffbach_core::{
    BatchEvent, IoEndpoint, JobConfig, PlannedAction, PlannedJob, PlannerCapabilities,
    TargetFormat, plan_action, scan_mp4_faststart,
};
use ffbach_engine::{AudioEngine, AudioProber, FfmpegAudioEngine, LocalAudioProber};
use ffbach_testkit::{FixtureSet, decoded_audio_md5, ffprobe_json, shared_e2e_suite};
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

fn video_streams(doc: &Value) -> Vec<&Value> {
    doc["streams"]
        .as_array()
        .expect("ffprobe streams array")
        .iter()
        .filter(|s| s["codec_type"] == "video")
        .collect()
}

async fn run_planned_job(
    prober: &LocalAudioProber,
    engine: &FfmpegAudioEngine,
    job_id: u64,
    src: &Path,
    dst: &Path,
    config: &JobConfig,
) -> (PlannedAction, Vec<BatchEvent>) {
    let src_ep = IoEndpoint::local_path(src);
    let dst_ep = IoEndpoint::local_path(dst);
    let probe = prober
        .probe(&src_ep)
        .await
        .expect("LocalAudioProber must probe fixture");
    let decision = plan_action(&probe, config, PlannerCapabilities::default())
        .expect("plan_action must succeed");
    let action = decision.action.clone();

    let job = PlannedJob {
        job_id,
        source: src_ep,
        destination: dst_ep,
        probe,
        action: decision.action,
        in_place: false,
        delete_source_after: false,
        estimated_weight: 1.0,
        warnings: decision.warnings,
        decision_notes: decision.decision_notes,
    };

    let (tx, mut rx) = mpsc::channel(16);
    let outcome = engine
        .execute_job(&job, None, CancellationToken::new(), tx)
        .await
        .expect("execute_job must succeed");
    assert_eq!(outcome.job_id, job_id);
    assert!(outcome.output_bytes.unwrap_or(0) > 0);

    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }

    (action, events)
}

#[tokio::test]
async fn e2e_stream_copy_lossless_and_compression_bypass() {
    let suite = shared_fixtures();
    let out_dir = TempDir::new().expect("output temp dir");
    let prober = LocalAudioProber::new();
    let engine = FfmpegAudioEngine::new();

    // 1. WAV 16b -> WAV: StreamCopyFile (byte-for-byte identical).
    let wav_dst = out_dir.path().join("copy_wav16.wav");
    let mut wav_cfg = JobConfig::default();
    wav_cfg.format = TargetFormat::Wav;
    let (action, events) = run_planned_job(
        &prober,
        &engine,
        1,
        &suite.wav_16b_44k1_stereo,
        &wav_dst,
        &wav_cfg,
    )
    .await;
    assert_eq!(action, PlannedAction::StreamCopyFile);
    assert!(matches!(
        events.first(),
        Some(BatchEvent::JobStarted { .. })
    ));
    assert!(matches!(
        events.last(),
        Some(BatchEvent::JobCompleted { .. })
    ));
    assert_eq!(
        fs::read(&suite.wav_16b_44k1_stereo).unwrap(),
        fs::read(&wav_dst).unwrap()
    );

    // 2. FLAC 96k/24b with cover -> FLAC: StreamCopyFile (byte-identical, cover preserved).
    let flac_dst = out_dir.path().join("copy_hires.flac");
    let mut flac_cfg = JobConfig::default();
    flac_cfg.format = TargetFormat::Flac;
    let (action, _) = run_planned_job(
        &prober,
        &engine,
        2,
        &suite.hires_96k_24b_stereo_flac_cover,
        &flac_dst,
        &flac_cfg,
    )
    .await;
    assert_eq!(action, PlannedAction::StreamCopyFile);
    assert_eq!(
        fs::read(&suite.hires_96k_24b_stereo_flac_cover).unwrap(),
        fs::read(&flac_dst).unwrap()
    );

    // 3. ALAC 48k/24b (+faststart) with PNG cover -> ALAC: StreamCopyFile (byte-identical).
    let alac_dst = out_dir.path().join("copy_alac.m4a");
    let mut alac_cfg = JobConfig::default();
    alac_cfg.format = TargetFormat::Alac;
    let (action, _) = run_planned_job(
        &prober,
        &engine,
        3,
        &suite.alac_48k_24b_cover_png,
        &alac_dst,
        &alac_cfg,
    )
    .await;
    assert_eq!(action, PlannedAction::StreamCopyFile);
    assert_eq!(
        fs::read(&suite.alac_48k_24b_cover_png).unwrap(),
        fs::read(&alac_dst).unwrap()
    );

    // 4. FLAC 96k/24b with explicit --compression 0 -> Convert (bypasses Stream Copy).
    let flac_recomp_dst = out_dir.path().join("recomp_comp0.flac");
    let mut flac_comp0 = JobConfig::default();
    flac_comp0.format = TargetFormat::Flac;
    flac_comp0.compression = Some(0);
    let (action, _) = run_planned_job(
        &prober,
        &engine,
        4,
        &suite.hires_96k_24b_stereo_flac_cover,
        &flac_recomp_dst,
        &flac_comp0,
    )
    .await;
    assert!(matches!(action, PlannedAction::Convert(_)));
    let doc = ffprobe_json(&flac_recomp_dst).unwrap();
    let a = audio_stream(&doc);
    assert_eq!(a["codec_name"], "flac");
    assert_eq!(a["sample_rate"], "96000");
    assert_eq!(a["bits_per_raw_sample"], "24");
    let flac_covers = video_streams(&doc);
    assert_eq!(
        flac_covers.len(),
        1,
        "FLAC re-encode must preserve compatible mjpeg attached_pic by default"
    );
    assert_eq!(flac_covers[0]["codec_name"], "mjpeg");
    assert_eq!(flac_covers[0]["disposition"]["attached_pic"], 1);
    assert_eq!(
        decoded_audio_md5(&suite.hires_96k_24b_stereo_flac_cover, None).unwrap(),
        decoded_audio_md5(&flac_recomp_dst, None).unwrap()
    );

    // 5. WAV 16b with --force-reencode -> Convert (bit-perfect decoded MD5).
    let wav_forced_dst = out_dir.path().join("forced_wav16.wav");
    let mut wav_forced = JobConfig::default();
    wav_forced.format = TargetFormat::Wav;
    wav_forced.force_reencode = true;
    let (action, _) = run_planned_job(
        &prober,
        &engine,
        5,
        &suite.wav_16b_44k1_stereo,
        &wav_forced_dst,
        &wav_forced,
    )
    .await;
    assert!(matches!(action, PlannedAction::Convert(_)));
    assert_eq!(
        decoded_audio_md5(&suite.wav_16b_44k1_stereo, None).unwrap(),
        decoded_audio_md5(&wav_forced_dst, None).unwrap()
    );
}

#[tokio::test]
async fn e2e_real_video_block_and_mp4_faststart_remux() {
    let suite = shared_fixtures();
    let out_dir = TempDir::new().expect("output temp dir");
    let prober = LocalAudioProber::new();
    let engine = FfmpegAudioEngine::new();

    let mut aac_cfg = JobConfig::default();
    aac_cfg.format = TargetFormat::Aac;

    // 1. Real video container (.mp4 with MPEG4 + AAC) -> StreamCopyRemux (never fs::copy).
    let video_out = out_dir.path().join("audio_only_from_video.m4a");
    let (action, _) = run_planned_job(
        &prober,
        &engine,
        10,
        &suite.video_container_mp4,
        &video_out,
        &aac_cfg,
    )
    .await;
    assert!(
        matches!(action, PlannedAction::StreamCopyRemux(ref r) if r.mp4_faststart && r.strip_cover),
        "real video track must force StreamCopyRemux, got {action:?}"
    );
    let out_probe = prober
        .probe(&IoEndpoint::local_path(&video_out))
        .await
        .unwrap();
    assert!(!out_probe.has_video_track);
    assert_eq!(out_probe.mp4_faststart, Some(true));
    let doc = ffprobe_json(&video_out).unwrap();
    assert!(video_streams(&doc).is_empty());
    assert_eq!(audio_stream(&doc)["codec_name"], "aac");
    assert_eq!(
        decoded_audio_md5(&suite.video_container_mp4, None).unwrap(),
        decoded_audio_md5(&video_out, None).unwrap(),
        "remux must preserve AAC stream without re-encoding"
    );

    // 2. Non-faststart AAC .m4a (mdat before moov) -> StreamCopyRemux with +faststart.
    let src_probe = prober
        .probe(&IoEndpoint::local_path(&suite.aac_48k_256k_nofaststart))
        .await
        .unwrap();
    assert_eq!(
        src_probe.mp4_faststart,
        Some(false),
        "fixture must start as non-faststart"
    );

    let fast_out = out_dir.path().join("aac_now_faststart.m4a");
    let (action, _) = run_planned_job(
        &prober,
        &engine,
        11,
        &suite.aac_48k_256k_nofaststart,
        &fast_out,
        &aac_cfg,
    )
    .await;
    assert!(
        matches!(action, PlannedAction::StreamCopyRemux(ref r) if r.mp4_faststart),
        "non-faststart m4a must trigger StreamCopyRemux, got {action:?}"
    );
    let mut f = File::open(&fast_out).unwrap();
    assert!(scan_mp4_faststart(&mut f).unwrap());
    assert_eq!(
        decoded_audio_md5(&suite.aac_48k_256k_nofaststart, None).unwrap(),
        decoded_audio_md5(&fast_out, None).unwrap()
    );
}

#[tokio::test]
async fn e2e_lossy_105_threshold_and_strip_cover() {
    let suite = shared_fixtures();
    let out_dir = TempDir::new().expect("output temp dir");
    let prober = LocalAudioProber::new();
    let engine = FfmpegAudioEngine::new();

    // 1. MP3 320k without --bitrate -> StreamCopyFile (byte-identical, cover preserved).
    let mp3_copy = out_dir.path().join("mp3_copy.mp3");
    let mut mp3_default = JobConfig::default();
    mp3_default.format = TargetFormat::Mp3;
    let (action, _) = run_planned_job(
        &prober,
        &engine,
        20,
        &suite.mp3_44k1_320k_cover,
        &mp3_copy,
        &mp3_default,
    )
    .await;
    assert_eq!(action, PlannedAction::StreamCopyFile);
    assert_eq!(
        fs::read(&suite.mp3_44k1_320k_cover).unwrap(),
        fs::read(&mp3_copy).unwrap()
    );

    // 2. MP3 320k with --bitrate 320: Xing/Info overhead makes probed bitrate slightly > 320k
    //    (e.g. 327k), yet <= 320k * 1.05 (336k) -> StreamCopyFile (exact purpose of 1.05x rule).
    let mp3_probe = prober
        .probe(&IoEndpoint::local_path(&suite.mp3_44k1_320k_cover))
        .await
        .unwrap();
    let probed_bps = mp3_probe.bitrate_bps.expect("MP3 fixture has bitrate");
    assert!(
        probed_bps <= 320_000 * 105 / 100,
        "fixture bitrate {probed_bps} unexpectedly exceeded 320k * 1.05"
    );
    let mp3_within = out_dir.path().join("mp3_within_105.mp3");
    let mut mp3_320 = JobConfig::default();
    mp3_320.format = TargetFormat::Mp3;
    mp3_320.bitrate_kbps = Some(320);
    let (action, _) = run_planned_job(
        &prober,
        &engine,
        21,
        &suite.mp3_44k1_320k_cover,
        &mp3_within,
        &mp3_320,
    )
    .await;
    assert_eq!(action, PlannedAction::StreamCopyFile);
    assert_eq!(
        fs::read(&suite.mp3_44k1_320k_cover).unwrap(),
        fs::read(&mp3_within).unwrap()
    );

    // 3. MP3 320k with --bitrate 128 (320 > 128 * 1.05 = 134.4) -> Convert (re-encodes + preserves mjpeg cover).
    let mp3_reenc = out_dir.path().join("mp3_reencode_128k.mp3");
    let mut mp3_128 = JobConfig::default();
    mp3_128.format = TargetFormat::Mp3;
    mp3_128.bitrate_kbps = Some(128);
    let (action, _) = run_planned_job(
        &prober,
        &engine,
        22,
        &suite.mp3_44k1_320k_cover,
        &mp3_reenc,
        &mp3_128,
    )
    .await;
    assert!(matches!(action, PlannedAction::Convert(_)));
    let doc = ffprobe_json(&mp3_reenc).unwrap();
    let a = audio_stream(&doc);
    assert_eq!(a["codec_name"], "mp3");
    let out_bps: u64 = a["bit_rate"].as_str().unwrap().parse().unwrap();
    assert!(
        out_bps <= 160_000,
        "expected ~128 kbps re-encode, got {out_bps} bps"
    );
    let mp3_covers = video_streams(&doc);
    assert_eq!(
        mp3_covers.len(),
        1,
        "MP3 re-encode must preserve compatible mjpeg attached_pic by default"
    );
    assert_eq!(mp3_covers[0]["codec_name"], "mjpeg");
    assert_eq!(mp3_covers[0]["disposition"]["attached_pic"], 1);

    // 4. Opus 48k mono without --bitrate -> StreamCopyFile (byte-identical).
    let opus_copy = out_dir.path().join("opus_copy.opus");
    let mut opus_cfg = JobConfig::default();
    opus_cfg.format = TargetFormat::Opus;
    let (action, _) = run_planned_job(
        &prober,
        &engine,
        23,
        &suite.opus_48k_mono,
        &opus_copy,
        &opus_cfg,
    )
    .await;
    assert_eq!(action, PlannedAction::StreamCopyFile);
    assert_eq!(
        fs::read(&suite.opus_48k_mono).unwrap(),
        fs::read(&opus_copy).unwrap()
    );

    // 5. ALAC (+faststart) with PNG cover + strip_cover=true -> StreamCopyRemux (-vn, +faststart).
    let alac_stripped = out_dir.path().join("alac_stripped.m4a");
    let mut alac_strip_cfg = JobConfig::default();
    alac_strip_cfg.format = TargetFormat::Alac;
    alac_strip_cfg.strip_cover = true;
    let (action, _) = run_planned_job(
        &prober,
        &engine,
        24,
        &suite.alac_48k_24b_cover_png,
        &alac_stripped,
        &alac_strip_cfg,
    )
    .await;
    assert!(matches!(action, PlannedAction::StreamCopyRemux(_)));
    let stripped_probe = prober
        .probe(&IoEndpoint::local_path(&alac_stripped))
        .await
        .unwrap();
    assert_eq!(stripped_probe.cover_art, None);
    assert_eq!(stripped_probe.mp4_faststart, Some(true));
    let doc = ffprobe_json(&alac_stripped).unwrap();
    assert!(video_streams(&doc).is_empty());
    assert_eq!(
        decoded_audio_md5(&suite.alac_48k_24b_cover_png, None).unwrap(),
        decoded_audio_md5(&alac_stripped, None).unwrap()
    );

    // 6. FLAC with cover -> WAV (re-encode): safe -vn, pcm_s24le, bit-identical audio MD5.
    let wav_from_flac = out_dir.path().join("flac_to_wav24.wav");
    let mut wav_cfg = JobConfig::default();
    wav_cfg.format = TargetFormat::Wav;
    let (action, _) = run_planned_job(
        &prober,
        &engine,
        25,
        &suite.hires_96k_24b_stereo_flac_cover,
        &wav_from_flac,
        &wav_cfg,
    )
    .await;
    assert!(matches!(action, PlannedAction::Convert(_)));
    let doc = ffprobe_json(&wav_from_flac).unwrap();
    assert_eq!(audio_stream(&doc)["codec_name"], "pcm_s24le");
    assert!(video_streams(&doc).is_empty());
    assert_eq!(
        decoded_audio_md5(&suite.hires_96k_24b_stereo_flac_cover, None).unwrap(),
        decoded_audio_md5(&wav_from_flac, None).unwrap()
    );
}

#[tokio::test]
async fn e2e_attached_pic_passthrough_strip_incompatible_and_video_mp4() {
    use std::process::Command as StdCommand;

    let suite = shared_fixtures();
    let out_dir = TempDir::new().expect("output temp dir");
    let prober = LocalAudioProber::new();
    let engine = FfmpegAudioEngine::new();

    // 1. Cross-format re-encode preserves mjpeg (from FLAC) and png (from ALAC) across
    //    flac/mp3/alac/aac, while Opus always strips (-vn).
    for (job_id, src, fmt, ext, expected_cover) in [
        (
            30u64,
            &suite.hires_96k_24b_stereo_flac_cover,
            TargetFormat::Mp3,
            "mp3",
            Some("mjpeg"),
        ),
        (
            31,
            &suite.hires_96k_24b_stereo_flac_cover,
            TargetFormat::Alac,
            "m4a",
            Some("mjpeg"),
        ),
        (
            32,
            &suite.alac_48k_24b_cover_png,
            TargetFormat::Flac,
            "flac",
            Some("png"),
        ),
        (
            33,
            &suite.alac_48k_24b_cover_png,
            TargetFormat::Aac,
            "m4a",
            Some("png"),
        ),
        (
            34,
            &suite.alac_48k_24b_cover_png,
            TargetFormat::Opus,
            "opus",
            None,
        ),
    ] {
        let dst = out_dir.path().join(format!("cover_{job_id}.{ext}"));
        let mut cfg = JobConfig::default();
        cfg.format = fmt;
        let (action, _) = run_planned_job(&prober, &engine, job_id, src, &dst, &cfg).await;
        assert!(matches!(action, PlannedAction::Convert(_)));
        let doc = ffprobe_json(&dst).unwrap();
        let vs = video_streams(&doc);
        if let Some(codec) = expected_cover {
            assert_eq!(vs.len(), 1, "expected preserved cover on {dst:?}");
            assert_eq!(vs[0]["codec_name"], codec);
            assert_eq!(vs[0]["disposition"]["attached_pic"], 1);
        } else {
            assert!(vs.is_empty(), "expected -vn on {dst:?}");
        }
    }

    // 2. Explicit strip_cover=true removes cover on re-encode (FLAC -> MP3).
    let stripped_mp3 = out_dir.path().join("stripped_reencode.mp3");
    let mut strip_mp3_cfg = JobConfig::default();
    strip_mp3_cfg.format = TargetFormat::Mp3;
    strip_mp3_cfg.strip_cover = true;
    run_planned_job(
        &prober,
        &engine,
        35,
        &suite.hires_96k_24b_stereo_flac_cover,
        &stripped_mp3,
        &strip_mp3_cfg,
    )
    .await;
    assert!(video_streams(&ffprobe_json(&stripped_mp3).unwrap()).is_empty());

    // 3. Real video MP4 (stream 0: mpeg4 video, stream 1: aac audio, stream 2: mjpeg attached_pic)
    //    -> target Aac remuxes audio + maps ONLY stream 2 (drops real video!), and --strip-cover drops both.
    let cover_jpg = out_dir.path().join("tmp_cover.jpg");
    let vid_cover_mp4 = out_dir.path().join("real_video_and_cover.mp4");
    assert!(
        StdCommand::new("ffmpeg")
            .args([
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
                "mjpeg",
            ])
            .arg(&cover_jpg)
            .status()
            .unwrap()
            .success()
    );
    assert!(
        StdCommand::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x64:rate=10:duration=0.4",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=0.4",
                "-i",
            ])
            .arg(&cover_jpg)
            .args([
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map",
                "2:v:0",
                "-c:v:0",
                "mpeg4",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-c:v:1",
                "copy",
                "-disposition:v:1",
                "attached_pic",
            ])
            .arg(&vid_cover_mp4)
            .status()
            .unwrap()
            .success()
    );

    let keep_m4a = out_dir.path().join("from_video_keep_cover.m4a");
    let mut aac_keep = JobConfig::default();
    aac_keep.format = TargetFormat::Aac;
    let (action, _) =
        run_planned_job(&prober, &engine, 36, &vid_cover_mp4, &keep_m4a, &aac_keep).await;
    assert!(
        matches!(
            action,
            PlannedAction::StreamCopyRemux(ref r)
                if r.mp4_faststart && !r.strip_cover && r.copy_cover_stream_index == Some(2)
        ),
        "expected selective remux of stream 0:2, got {action:?}"
    );
    let kept_doc = ffprobe_json(&keep_m4a).unwrap();
    let kept_vs = video_streams(&kept_doc);
    assert_eq!(kept_vs.len(), 1, "must drop real video and keep only cover");
    assert_eq!(kept_vs[0]["codec_name"], "mjpeg");
    assert_eq!(kept_vs[0]["disposition"]["attached_pic"], 1);
    assert_eq!(
        decoded_audio_md5(&vid_cover_mp4, None).unwrap(),
        decoded_audio_md5(&keep_m4a, None).unwrap()
    );

    let strip_m4a = out_dir.path().join("from_video_strip_cover.m4a");
    let mut aac_strip = aac_keep;
    aac_strip.strip_cover = true;
    run_planned_job(&prober, &engine, 37, &vid_cover_mp4, &strip_m4a, &aac_strip).await;
    assert!(video_streams(&ffprobe_json(&strip_m4a).unwrap()).is_empty());

    // 4. Incompatible BMP cover inside FLAC -> re-encode to MP3 succeeds with -vn + explicit Warning.
    let cover_bmp = out_dir.path().join("tmp_cover.bmp");
    let flac_bmp = out_dir.path().join("src_bmp_cover.flac");
    assert!(
        StdCommand::new("ffmpeg")
            .args([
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
                "bmp",
            ])
            .arg(&cover_bmp)
            .status()
            .unwrap()
            .success()
    );
    assert!(
        StdCommand::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=0.3",
                "-i",
            ])
            .arg(&cover_bmp)
            .args([
                "-map",
                "0:a:0",
                "-map",
                "1:v:0",
                "-c:a",
                "flac",
                "-c:v",
                "copy",
                "-disposition:v:0",
                "attached_pic",
            ])
            .arg(&flac_bmp)
            .status()
            .unwrap()
            .success()
    );

    let bmp_probe = prober
        .probe(&IoEndpoint::local_path(&flac_bmp))
        .await
        .expect("probe flac with bmp cover");
    let mut mp3_cfg = JobConfig::default();
    mp3_cfg.format = TargetFormat::Mp3;
    let bmp_decision = plan_action(&bmp_probe, &mp3_cfg, PlannerCapabilities::default()).unwrap();
    assert!(
        bmp_decision
            .warnings
            .iter()
            .any(|w| w.contains("bmp") && w.contains("cover art")),
        "expected warning for incompatible bmp cover, got: {:?}",
        bmp_decision.warnings
    );

    let mp3_from_bmp = out_dir.path().join("from_bmp_cover.mp3");
    let (action, _) =
        run_planned_job(&prober, &engine, 38, &flac_bmp, &mp3_from_bmp, &mp3_cfg).await;
    assert!(matches!(action, PlannedAction::Convert(ref c) if c.strip_cover));
    let mp3_bmp_doc = ffprobe_json(&mp3_from_bmp).unwrap();
    assert_eq!(audio_stream(&mp3_bmp_doc)["codec_name"], "mp3");
    assert!(video_streams(&mp3_bmp_doc).is_empty());
}
