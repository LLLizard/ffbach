use std::fs::{self, File};
use std::process::Command as StdCommand;
use std::sync::Arc;
use std::time::Duration;

use ffbach_core::{
    CoverArtInfo, IoEndpoint, JobConfig, PlannerCapabilities, ProbeSource, SampleFormat,
    TargetFormat, parse_ffprobe_json, plan_conversion, probe_native,
};
use ffbach_engine::{AudioProber, LocalAudioProber, ProbeError, ProcessSupervisor};
use ffbach_testkit::shared_e2e_suite;
use tempfile::tempdir;
use tokio_util::sync::CancellationToken;

#[tokio::test]
async fn local_prober_native_matches_all_supported_fixtures() {
    let suite = shared_e2e_suite();
    let prober = LocalAudioProber::new();

    // 1. WAV 16-bit 44.1 kHz stereo
    let wav16 = prober
        .probe(&IoEndpoint::local_path(&suite.wav_16b_44k1_stereo))
        .await
        .expect("probe wav16");
    assert_eq!(wav16.probe_source, ProbeSource::Native);
    assert_eq!(wav16.codec, "pcm_s16le");
    assert!(!wav16.is_lossy);
    assert_eq!(wav16.container, "wav");
    assert_eq!(wav16.sample_rate, 44_100);
    assert_eq!(wav16.channels, 2);
    assert_eq!(wav16.channel_layout.as_deref(), Some("stereo"));
    assert_eq!(wav16.sample_format, Some(SampleFormat::Int(16)));
    assert!(!wav16.has_video_track);
    assert_eq!(wav16.cover_art, None);
    assert!((wav16.duration_secs.unwrap() - 1.0).abs() < 0.05);

    // 2. WAV 32-bit float 48 kHz stereo
    let wav32f = prober
        .probe(&IoEndpoint::local_path(&suite.wav_32f_48k_stereo))
        .await
        .expect("probe wav32f");
    assert_eq!(wav32f.probe_source, ProbeSource::Native);
    assert_eq!(wav32f.codec, "pcm_f32le");
    assert!(!wav32f.is_lossy);
    assert_eq!(wav32f.sample_rate, 48_000);
    assert_eq!(wav32f.channels, 2);
    assert_eq!(wav32f.sample_format, Some(SampleFormat::Float(32)));

    // 3. Hi-Res 96 kHz / 24-bit stereo WAV
    let hires_wav = prober
        .probe(&IoEndpoint::local_path(&suite.hires_96k_24b_stereo_wav))
        .await
        .expect("probe hires wav");
    assert_eq!(hires_wav.probe_source, ProbeSource::Native);
    assert_eq!(hires_wav.codec, "pcm_s24le");
    assert_eq!(hires_wav.sample_rate, 96_000);
    assert_eq!(hires_wav.sample_format, Some(SampleFormat::Int(24)));

    // 4. Hi-Res 96 kHz / 24-bit stereo FLAC with JPEG cover art
    let hires_flac = prober
        .probe(&IoEndpoint::local_path(
            &suite.hires_96k_24b_stereo_flac_cover,
        ))
        .await
        .expect("probe hires flac");
    assert_eq!(hires_flac.probe_source, ProbeSource::Native);
    assert_eq!(hires_flac.codec, "flac");
    assert!(!hires_flac.is_lossy);
    assert_eq!(hires_flac.container, "flac");
    assert_eq!(hires_flac.sample_rate, 96_000);
    assert_eq!(hires_flac.channels, 2);
    assert_eq!(hires_flac.sample_format, Some(SampleFormat::Int(24)));
    assert!(!hires_flac.has_video_track);
    assert_eq!(
        hires_flac.cover_art,
        Some(CoverArtInfo {
            stream_index: Some(1),
            codec: Some("mjpeg".to_string()),
        })
    );

    // 5. ALAC 48 kHz / 24-bit M4A with PNG cover art and +faststart
    let alac = prober
        .probe(&IoEndpoint::local_path(&suite.alac_48k_24b_cover_png))
        .await
        .expect("probe alac");
    assert_eq!(alac.probe_source, ProbeSource::Native);
    assert_eq!(alac.codec, "alac");
    assert!(!alac.is_lossy);
    assert_eq!(alac.container, "mp4");
    assert_eq!(alac.sample_rate, 48_000);
    assert_eq!(alac.channels, 2);
    assert_eq!(alac.sample_format, Some(SampleFormat::Int(24)));
    assert_eq!(alac.mp4_faststart, Some(true));
    assert!(!alac.has_video_track);
    assert_eq!(
        alac.cover_art,
        Some(CoverArtInfo {
            stream_index: Some(1),
            codec: Some("png".to_string()),
        })
    );

    // 6. MP3 44.1 kHz 320 kbps with JPEG cover art
    let mp3 = prober
        .probe(&IoEndpoint::local_path(&suite.mp3_44k1_320k_cover))
        .await
        .expect("probe mp3");
    assert_eq!(mp3.probe_source, ProbeSource::Native);
    assert_eq!(mp3.codec, "mp3");
    assert!(mp3.is_lossy);
    assert_eq!(mp3.container, "mp3");
    assert_eq!(mp3.sample_rate, 44_100);
    assert_eq!(mp3.channels, 2);
    assert_eq!(mp3.sample_format, None);
    assert!(!mp3.has_video_track);
    assert_eq!(
        mp3.cover_art,
        Some(CoverArtInfo {
            stream_index: Some(1),
            codec: Some("mjpeg".to_string()),
        })
    );

    // Confirm zero ffprobe subprocesses are spawned for standard cover-bearing FLAC/MP3/M4A.
    let native_only_prober =
        LocalAudioProber::with_ffprobe_path("ffprobe-must-not-be-invoked-binary");
    for path in [
        &suite.hires_96k_24b_stereo_flac_cover,
        &suite.alac_48k_24b_cover_png,
        &suite.mp3_44k1_320k_cover,
    ] {
        let p = native_only_prober
            .probe(&IoEndpoint::local_path(path))
            .await
            .expect("standard cover container must stay purely native");
        assert_eq!(p.probe_source, ProbeSource::Native);
        assert_eq!(p.cover_art.as_ref().and_then(|c| c.stream_index), Some(1));
    }

    // 7. AAC 48 kHz M4A without +faststart
    let aac = prober
        .probe(&IoEndpoint::local_path(&suite.aac_48k_256k_nofaststart))
        .await
        .expect("probe aac");
    assert_eq!(aac.probe_source, ProbeSource::Native);
    assert_eq!(aac.codec, "aac");
    assert!(aac.is_lossy);
    assert_eq!(aac.container, "mp4");
    assert_eq!(aac.sample_rate, 48_000);
    assert_eq!(aac.channels, 2);
    assert_eq!(aac.sample_format, None);
    assert_eq!(aac.mp4_faststart, Some(false));
    assert!(!aac.has_video_track);

    // 8. Opus 48 kHz mono
    let opus = prober
        .probe(&IoEndpoint::local_path(&suite.opus_48k_mono))
        .await
        .expect("probe opus");
    assert_eq!(opus.probe_source, ProbeSource::Native);
    assert_eq!(opus.codec, "opus");
    assert!(opus.is_lossy);
    assert_eq!(opus.container, "ogg");
    assert_eq!(opus.sample_rate, 48_000);
    assert_eq!(opus.channels, 1);
    assert_eq!(opus.channel_layout.as_deref(), Some("mono"));
    assert_eq!(opus.sample_format, None);

    // 9. Multichannel 5.1 48 kHz / 24-bit WAV (WAVE_FORMAT_EXTENSIBLE)
    let mc = prober
        .probe(&IoEndpoint::local_path(&suite.multichannel_6ch_48k_wav))
        .await
        .expect("probe 5.1 wav");
    assert_eq!(mc.probe_source, ProbeSource::Native);
    assert_eq!(mc.codec, "pcm_s24le");
    assert!(!mc.is_lossy);
    assert_eq!(mc.sample_rate, 48_000);
    assert_eq!(mc.channels, 6);
    assert_eq!(mc.sample_format, Some(SampleFormat::Int(24)));
    assert!(
        matches!(
            mc.channel_layout.as_deref(),
            Some("5.1") | Some("5.1(side)")
        ),
        "unexpected 5.1 channel layout: {:?}",
        mc.channel_layout
    );

    // 10. Real video MP4 container (must set has_video_track = true)
    let video = prober
        .probe(&IoEndpoint::local_path(&suite.video_container_mp4))
        .await
        .expect("probe video mp4");
    assert_eq!(video.probe_source, ProbeSource::Native);
    assert_eq!(video.codec, "aac");
    assert!(video.is_lossy);
    assert_eq!(video.container, "mp4");
    assert_eq!(video.sample_rate, 48_000);
    assert_eq!(video.channels, 2);
    assert!(video.has_video_track);
    assert_eq!(video.cover_art, None);

    // Cross-check parse_ffprobe_json agreement with native probe on key fixtures.
    for path in [
        &suite.wav_32f_48k_stereo,
        &suite.hires_96k_24b_stereo_flac_cover,
        &suite.alac_48k_24b_cover_png,
        &suite.video_container_mp4,
    ] {
        let native = prober
            .probe(&IoEndpoint::local_path(path))
            .await
            .expect("native probe");
        let json_val = ffbach_testkit::ffprobe_json(path).expect("run ffprobe");
        let from_ffprobe = parse_ffprobe_json(&json_val.to_string()).expect("parse ffprobe json");

        assert_eq!(
            native.codec, from_ffprobe.codec,
            "codec mismatch on {path:?}"
        );
        assert_eq!(
            native.is_lossy, from_ffprobe.is_lossy,
            "is_lossy mismatch on {path:?}"
        );
        assert_eq!(
            native.container, from_ffprobe.container,
            "container mismatch on {path:?}"
        );
        assert_eq!(
            native.sample_rate, from_ffprobe.sample_rate,
            "sample_rate mismatch on {path:?}"
        );
        assert_eq!(
            native.channels, from_ffprobe.channels,
            "channels mismatch on {path:?}"
        );
        assert_eq!(
            native.sample_format, from_ffprobe.sample_format,
            "sample_format mismatch on {path:?}"
        );
        assert_eq!(
            native.has_video_track, from_ffprobe.has_video_track,
            "has_video_track mismatch on {path:?}"
        );
        assert_eq!(
            native.cover_art, from_ffprobe.cover_art,
            "cover_art (stream_index + codec) mismatch on {path:?}"
        );
    }
}

#[tokio::test]
async fn local_prober_falls_back_to_ffprobe_for_exotic_containers_and_errors() {
    let dir = tempdir().expect("create temp dir");
    let prober = LocalAudioProber::new();

    // 1. Exotic Matroska (.mkv) container -> ProbeSource::FfprobeFallback
    let mkv_path = dir.path().join("sample.mkv");
    let mkv_status = StdCommand::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.5",
            "-c:a",
            "flac",
            "-sample_fmt",
            "s32",
            "-bits_per_raw_sample",
            "24",
        ])
        .arg(&mkv_path)
        .status()
        .expect("spawn ffmpeg for mkv");
    assert!(mkv_status.success(), "ffmpeg mkv fixture generation failed");

    let mkv_probe = prober
        .probe(&IoEndpoint::local_path(&mkv_path))
        .await
        .expect("probe mkv via ffprobe fallback");
    assert_eq!(mkv_probe.probe_source, ProbeSource::FfprobeFallback);
    assert_eq!(mkv_probe.codec, "flac");
    assert!(!mkv_probe.is_lossy);
    assert_eq!(mkv_probe.container, "matroska");
    assert_eq!(mkv_probe.sample_rate, 48_000);
    assert_eq!(mkv_probe.channels, 1);
    assert_eq!(mkv_probe.sample_format, Some(SampleFormat::Int(24)));
    assert!(mkv_probe.file_size_bytes > 0);
    assert!(!mkv_probe.has_video_track);

    // 2. Raw ADTS AAC (.aac) -> ProbeSource::FfprobeFallback
    let adts_path = dir.path().join("sample.aac");
    let adts_status = StdCommand::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=44100:duration=0.5",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-f",
            "adts",
        ])
        .arg(&adts_path)
        .status()
        .expect("spawn ffmpeg for adts");
    assert!(
        adts_status.success(),
        "ffmpeg adts fixture generation failed"
    );

    let adts_probe = prober
        .probe(&IoEndpoint::local_path(&adts_path))
        .await
        .expect("probe adts via ffprobe fallback");
    assert_eq!(adts_probe.probe_source, ProbeSource::FfprobeFallback);
    assert_eq!(adts_probe.codec, "aac");
    assert!(adts_probe.is_lossy);
    assert_eq!(adts_probe.container, "aac");
    assert_eq!(adts_probe.sample_rate, 44_100);
    assert_eq!(adts_probe.channels, 1);
    assert_eq!(adts_probe.sample_format, None);

    // 3. Corrupt file -> falls back to ffprobe and fails cleanly with FallbackFailed
    let corrupt_path = dir.path().join("corrupt.flac");
    fs::write(&corrupt_path, b"not a valid audio file at all").expect("write corrupt file");
    let corrupt_err = prober
        .probe(&IoEndpoint::local_path(&corrupt_path))
        .await
        .unwrap_err();
    assert!(matches!(corrupt_err, ProbeError::FallbackFailed { .. }));

    // 4. Missing file -> returns ProbeError::Io directly without spawning ffprobe
    let no_ffprobe = LocalAudioProber::with_ffprobe_path("ffprobe-does-not-exist-binary");
    let missing_err = no_ffprobe
        .probe(&IoEndpoint::local_path(dir.path().join("missing.wav")))
        .await
        .unwrap_err();
    assert!(matches!(missing_err, ProbeError::Io { .. }));
}

#[tokio::test]
async fn local_prober_refines_video_plus_cover_mp4_stream_index() {
    let dir = tempdir().expect("create temp dir");
    let cover_jpg = dir.path().join("cover.jpg");
    let vid_cover_mp4 = dir.path().join("video_plus_cover.mp4");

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
            .expect("spawn ffmpeg cover")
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
                "testsrc2=size=64x64:rate=10:duration=0.3",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=0.3",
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
                "-movflags",
                "+faststart",
            ])
            .arg(&vid_cover_mp4)
            .status()
            .expect("spawn ffmpeg video+cover mp4")
            .success()
    );

    // Native parser alone must NOT guess stream index 1 when has_video_track == true.
    let mut raw_file = File::open(&vid_cover_mp4).unwrap();
    let raw_native = probe_native(&mut raw_file, Some("mp4")).unwrap();
    assert!(raw_native.has_video_track);
    assert_eq!(
        raw_native.cover_art,
        Some(CoverArtInfo {
            stream_index: None,
            codec: Some("mjpeg".to_string()),
        })
    );

    // LocalAudioProber refines exact cover stream index (0:2) via ffprobe while keeping native metadata.
    let refined = LocalAudioProber::new()
        .probe(&IoEndpoint::local_path(&vid_cover_mp4))
        .await
        .expect("probe video+cover mp4");
    assert!(refined.has_video_track);
    assert_eq!(refined.mp4_faststart, Some(true));
    assert_eq!(
        refined.cover_art,
        Some(CoverArtInfo {
            stream_index: Some(2),
            codec: Some("mjpeg".to_string()),
        })
    );

    // If ffprobe is unavailable, refinement degrades gracefully (stream_index stays None).
    let degraded = LocalAudioProber::with_ffprobe_path("ffprobe-does-not-exist-binary")
        .probe(&IoEndpoint::local_path(&vid_cover_mp4))
        .await
        .expect("degraded probe must still succeed");
    assert!(degraded.has_video_track);
    assert_eq!(
        degraded.cover_art,
        Some(CoverArtInfo {
            stream_index: None,
            codec: Some("mjpeg".to_string()),
        })
    );
}

#[tokio::test]
async fn prober_ffprobe_timeout_terminates_hung_process() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    // Extension `.mkv` bypasses native header parsing and triggers ffprobe fallback directly.
    let dummy_mkv = dir.path().join("hung_input.mkv");
    std::fs::write(&dummy_mkv, b"not-a-real-mkv").expect("write dummy mkv");

    #[cfg(windows)]
    let fake_ffprobe = {
        let script = dir.path().join("hang_ffprobe.cmd");
        std::fs::write(
            &script,
            "@echo off\r\npowershell -NoProfile -NonInteractive -Command \"Start-Sleep -Seconds 30\"\r\n",
        )
        .expect("write hang cmd");
        script
    };

    #[cfg(unix)]
    let fake_ffprobe = {
        use std::os::unix::fs::PermissionsExt;
        let script = dir.path().join("hang_ffprobe.sh");
        std::fs::write(&script, "#!/bin/sh\nsleep 30\n").expect("write hang sh");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod +x hang sh");
        script
    };

    let supervisor = Arc::new(ProcessSupervisor::new());
    let prober = LocalAudioProber::with_ffprobe_path(&fake_ffprobe)
        .with_process_supervisor(Arc::clone(&supervisor))
        .with_ffprobe_timeout(Duration::from_millis(250));

    let started = std::time::Instant::now();
    let err = prober
        .probe_cancellable(
            &IoEndpoint::local_path(&dummy_mkv),
            CancellationToken::new(),
        )
        .await
        .expect_err("hung ffprobe must time out");

    assert!(
        started.elapsed() < Duration::from_secs(5),
        "timeout must trigger promptly, elapsed={:?}",
        started.elapsed()
    );
    assert!(
        matches!(
            err,
            ProbeError::FallbackFailed { ref message, .. } if message.contains("timed out")
        ),
        "expected timeout FallbackFailed error, got {err:?}"
    );
    assert!(
        supervisor.active_child_pids().is_empty(),
        "supervisor must unregister timed-out ffprobe child PID"
    );
}

#[tokio::test]
async fn prober_native_supports_secondary_aiff_and_ogg_containers() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let aiff_path = dir.path().join("tone.aiff");
    let ogg_path = dir.path().join("tone.ogg");

    let aiff_status = std::process::Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=0.5",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16be",
        ])
        .arg(&aiff_path)
        .status()
        .expect("spawn ffmpeg to generate synthetic AIFF");
    assert!(
        aiff_status.success(),
        "ffmpeg AIFF fixture generation failed"
    );

    let ogg_status = std::process::Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=48000:duration=0.5",
            "-ac",
            "2",
            "-c:a",
            "libvorbis",
            "-q:a",
            "4",
        ])
        .arg(&ogg_path)
        .status()
        .expect("spawn ffmpeg to generate synthetic OGG Vorbis");
    assert!(ogg_status.success(), "ffmpeg OGG fixture generation failed");

    // Point ffprobe at a nonexistent binary to prove pure native `lofty` probing.
    let prober = LocalAudioProber::with_ffprobe_path("ffprobe-does-not-exist-binary");

    let aiff_probe = prober
        .probe(&IoEndpoint::local_path(&aiff_path))
        .await
        .expect("native AIFF probe must succeed without ffprobe");
    assert_eq!(aiff_probe.probe_source, ProbeSource::Native);
    assert_eq!(aiff_probe.container, "aiff");
    assert_eq!(aiff_probe.codec, "pcm_s16be");
    assert!(!aiff_probe.is_lossy);
    assert_eq!(aiff_probe.sample_rate, 44_100);
    assert_eq!(aiff_probe.channels, 2);
    assert_eq!(aiff_probe.sample_format, Some(SampleFormat::Int(16)));
    assert!(aiff_probe.duration_secs.is_some_and(|d| d > 0.4));

    let ogg_probe = prober
        .probe(&IoEndpoint::local_path(&ogg_path))
        .await
        .expect("native OGG Vorbis probe must succeed without ffprobe");
    assert_eq!(ogg_probe.probe_source, ProbeSource::Native);
    assert_eq!(ogg_probe.container, "ogg");
    assert_eq!(ogg_probe.codec, "vorbis");
    assert!(ogg_probe.is_lossy);
    assert_eq!(ogg_probe.sample_rate, 48_000);
    assert_eq!(ogg_probe.channels, 2);
    assert_eq!(ogg_probe.sample_format, None);
    assert!(ogg_probe.duration_secs.is_some_and(|d| d > 0.4));
}

#[tokio::test]
async fn prober_hardened_mpeg_aifc_wavpack_and_multichannel_opus_mapping() {
    let dir = tempdir().expect("create temp dir");
    let prober = LocalAudioProber::new();
    let native_only = LocalAudioProber::with_ffprobe_path("ffprobe-must-not-be-invoked-binary");

    let run_ffmpeg = |args: &[&str], out: &std::path::Path| {
        let status = StdCommand::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-y"])
            .args(args)
            .arg(out)
            .status()
            .expect("spawn ffmpeg");
        assert!(status.success(), "ffmpeg failed for {out:?} ({args:?})");
    };

    // 1. MP2 (MPEG Layer 2) must stay native and report codec "mp2", never "mp3".
    let mp2_path = dir.path().join("layer2.mp2");
    run_ffmpeg(
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.3",
            "-ac",
            "2",
            "-c:a",
            "mp2",
        ],
        &mp2_path,
    );
    let mp2_probe = native_only
        .probe(&IoEndpoint::local_path(&mp2_path))
        .await
        .expect("native MP2 probe");
    assert_eq!(mp2_probe.probe_source, ProbeSource::Native);
    assert_eq!(mp2_probe.codec, "mp2");
    assert!(mp2_probe.is_lossy);

    // 2. AIFF-C: fl32 and sowt stay native; alaw falls back to ffprobe.
    let aifc_fl32 = dir.path().join("float.aifc");
    run_ffmpeg(
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.3",
            "-ac",
            "2",
            "-c:a",
            "pcm_f32be",
        ],
        &aifc_fl32,
    );
    let fl32_probe = native_only
        .probe(&IoEndpoint::local_path(&aifc_fl32))
        .await
        .expect("native AIFF-C fl32 probe");
    assert_eq!(fl32_probe.probe_source, ProbeSource::Native);
    assert_eq!(fl32_probe.codec, "pcm_f32be");
    assert_eq!(fl32_probe.sample_format, Some(SampleFormat::Float(32)));

    let aifc_sowt = dir.path().join("sowt.aifc");
    run_ffmpeg(
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.3",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
        ],
        &aifc_sowt,
    );
    let sowt_probe = native_only
        .probe(&IoEndpoint::local_path(&aifc_sowt))
        .await
        .expect("native AIFF-C sowt probe");
    assert_eq!(sowt_probe.probe_source, ProbeSource::Native);
    assert_eq!(sowt_probe.codec, "pcm_s16le");
    assert_eq!(sowt_probe.sample_format, Some(SampleFormat::Int(16)));

    let aifc_alaw = dir.path().join("alaw.aifc");
    run_ffmpeg(
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.3",
            "-ac",
            "2",
            "-c:a",
            "pcm_alaw",
        ],
        &aifc_alaw,
    );
    let alaw_probe = prober
        .probe(&IoEndpoint::local_path(&aifc_alaw))
        .await
        .expect("AIFF-C alaw fallback probe");
    assert_eq!(alaw_probe.probe_source, ProbeSource::FfprobeFallback);
    assert_eq!(alaw_probe.codec, "pcm_alaw");

    // 3. WavPack 32-bit IEEE float stays native with SampleFormat::Float(32); 5.1 WavPack probes cleanly.
    let wv_f32 = dir.path().join("float.wv");
    run_ffmpeg(
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.3",
            "-ac",
            "2",
            "-c:a",
            "wavpack",
            "-sample_fmt",
            "fltp",
        ],
        &wv_f32,
    );
    let wv_f32_probe = native_only
        .probe(&IoEndpoint::local_path(&wv_f32))
        .await
        .expect("native WavPack 32f probe");
    assert_eq!(wv_f32_probe.probe_source, ProbeSource::Native);
    assert_eq!(wv_f32_probe.codec, "wavpack");
    assert!(!wv_f32_probe.is_lossy);
    assert_eq!(wv_f32_probe.sample_format, Some(SampleFormat::Float(32)));

    // 4. Multichannel 5.1 / 7.1 across MP4, Ogg, WavPack, and AIFF -> Opus mapping_family & real encode.
    let cases: [(&str, &[&str], u16, &str, bool); 8] = [
        (
            "aac_51.m4a",
            &[
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=5.1:sample_rate=48000",
                "-t",
                "0.2",
                "-c:a",
                "aac",
            ],
            6,
            "1",
            true,
        ),
        (
            "aac_71.m4a",
            &[
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=7.1:sample_rate=48000",
                "-t",
                "0.2",
                "-c:a",
                "aac",
            ],
            8,
            "1",
            false, // falls back to ffprobe due to lofty 0.22 channelConfiguration >= 7 quirk
        ),
        (
            "alac_51.m4a",
            &[
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=5.1:sample_rate=48000",
                "-t",
                "0.2",
                "-c:a",
                "alac",
            ],
            6,
            "1",
            true,
        ),
        (
            "vorbis_51.ogg",
            &[
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=5.1:sample_rate=48000",
                "-t",
                "0.2",
                "-c:a",
                "libvorbis",
            ],
            6,
            "1",
            true,
        ),
        (
            "vorbis_71.ogg",
            &[
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=7.1:sample_rate=48000",
                "-t",
                "0.2",
                "-c:a",
                "libvorbis",
            ],
            8,
            "1",
            true,
        ),
        (
            "opus_51.opus",
            &[
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=5.1:sample_rate=48000",
                "-t",
                "0.2",
                "-c:a",
                "libopus",
                "-mapping_family",
                "1",
            ],
            6,
            "1",
            true,
        ),
        (
            "wv_51.wv",
            &[
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=5.1:sample_rate=48000",
                "-t",
                "0.2",
                "-c:a",
                "wavpack",
            ],
            6,
            "1",
            false,
        ),
        (
            "aiff_51.aiff",
            &[
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=5.1:sample_rate=48000",
                "-t",
                "0.2",
                "-c:a",
                "pcm_s16be",
            ],
            6,
            "255", // FFmpeg writes 5.1(side) CHAN chunk in AIFF -> must use mapping_family 255
            false,
        ),
    ];

    let mut opus_cfg = JobConfig::default();
    opus_cfg.format = TargetFormat::Opus;
    let caps = PlannerCapabilities::default();

    for (name, gen_args, expected_ch, expected_mf, must_be_native) in cases {
        let src = dir.path().join(name);
        run_ffmpeg(gen_args, &src);

        let probed = if must_be_native {
            let p = native_only
                .probe(&IoEndpoint::local_path(&src))
                .await
                .unwrap_or_else(|e| panic!("native probe failed for {name}: {e}"));
            assert_eq!(
                p.probe_source,
                ProbeSource::Native,
                "{name} must stay native"
            );
            p
        } else {
            prober
                .probe(&IoEndpoint::local_path(&src))
                .await
                .unwrap_or_else(|e| panic!("probe failed for {name}: {e}"))
        };

        assert_eq!(probed.channels, expected_ch, "channel count for {name}");

        let planned = plan_conversion(&probed, &opus_cfg, caps)
            .unwrap_or_else(|e| panic!("plan_conversion failed for {name}: {e}"));
        assert!(
            planned
                .plan
                .codec_args
                .windows(2)
                .any(|w| w == ["-mapping_family", expected_mf]),
            "{name} (layout={:?}) expected -mapping_family {expected_mf}, got {:?}",
            probed.channel_layout,
            planned.plan.codec_args
        );

        // Verify real FFmpeg transcode succeeds with planned filtergraph + codec_args.
        let out_opus = dir.path().join(format!("{name}.out.opus"));
        let mut cmd = StdCommand::new("ffmpeg");
        cmd.args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
            .arg(&src)
            .args(["-map", "0:a:0", "-vn"]);
        if let Some(af) = planned.plan.audio_filtergraph() {
            cmd.args(["-af", &af]);
        }
        cmd.args(["-c:a", &planned.plan.encoder])
            .args(&planned.plan.codec_args)
            .arg(&out_opus);
        let status = cmd.status().expect("spawn ffmpeg opus transcode");
        assert!(
            status.success(),
            "planned opus transcode failed for {name} (layout={:?}, args={:?})",
            probed.channel_layout,
            planned.plan.codec_args
        );
    }
}
