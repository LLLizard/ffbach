use std::fs;
use std::sync::Arc;

use ffbach_testkit::{
    TuningBatchConfig, decoded_audio_md5, ensure_cached_e2e_suite, ensure_cached_long_wav,
    ffprobe_json, generate_e2e_suite, generate_mixed_batch, measure_max_volume_dbfs,
};
use serde_json::Value;
use tempfile::TempDir;

fn audio_stream(doc: &Value) -> &Value {
    doc["streams"]
        .as_array()
        .expect("ffprobe output must have streams array")
        .iter()
        .find(|s| s["codec_type"] == "audio")
        .expect("fixture must contain an audio stream")
}

fn video_streams(doc: &Value) -> Vec<&Value> {
    doc["streams"]
        .as_array()
        .expect("ffprobe output must have streams array")
        .iter()
        .filter(|s| s["codec_type"] == "video")
        .collect()
}

fn assert_audio_params(
    doc: &Value,
    expected_codec: &str,
    expected_rate: &str,
    expected_channels: u64,
) {
    let a = audio_stream(doc);
    assert_eq!(a["codec_name"], expected_codec, "unexpected codec: {a}");
    assert_eq!(
        a["sample_rate"], expected_rate,
        "unexpected sample_rate: {a}"
    );
    assert_eq!(
        a["channels"].as_u64(),
        Some(expected_channels),
        "unexpected channels: {a}"
    );
}

#[test]
fn e2e_suite_matches_ffprobe_specs() {
    let tmp = TempDir::new().expect("temp dir");
    let suite = generate_e2e_suite(tmp.path()).expect("generate_e2e_suite must succeed");

    // 1. WAV 16-bit 44.1 kHz stereo
    let doc = ffprobe_json(&suite.wav_16b_44k1_stereo).expect("probe wav16");
    assert_audio_params(&doc, "pcm_s16le", "44100", 2);
    assert_eq!(audio_stream(&doc)["bits_per_sample"].as_u64(), Some(16));
    assert!(video_streams(&doc).is_empty());

    // 2. WAV 32-bit float 48 kHz stereo
    let doc = ffprobe_json(&suite.wav_32f_48k_stereo).expect("probe wav32f");
    assert_audio_params(&doc, "pcm_f32le", "48000", 2);
    assert_eq!(audio_stream(&doc)["sample_fmt"], "flt");
    assert_eq!(audio_stream(&doc)["bits_per_sample"].as_u64(), Some(32));

    // 3. Hi-Res WAV 96 kHz / 24-bit stereo
    let doc = ffprobe_json(&suite.hires_96k_24b_stereo_wav).expect("probe hires wav");
    assert_audio_params(&doc, "pcm_s24le", "96000", 2);
    assert_eq!(audio_stream(&doc)["bits_per_sample"].as_u64(), Some(24));

    // 4. Hi-Res FLAC 96 kHz / 24-bit stereo with embedded MJPEG attached_pic
    let doc = ffprobe_json(&suite.hires_96k_24b_stereo_flac_cover).expect("probe hires flac");
    assert_audio_params(&doc, "flac", "96000", 2);
    assert_eq!(audio_stream(&doc)["bits_per_raw_sample"], "24");
    let vstreams = video_streams(&doc);
    assert_eq!(vstreams.len(), 1, "FLAC must have 1 attached_pic stream");
    assert_eq!(vstreams[0]["codec_name"], "mjpeg");
    assert_eq!(vstreams[0]["disposition"]["attached_pic"].as_u64(), Some(1));

    // 5. ALAC 48 kHz / 24-bit stereo with embedded PNG attached_pic
    let doc = ffprobe_json(&suite.alac_48k_24b_cover_png).expect("probe alac");
    assert_audio_params(&doc, "alac", "48000", 2);
    assert_eq!(audio_stream(&doc)["bits_per_raw_sample"], "24");
    let vstreams = video_streams(&doc);
    assert_eq!(vstreams.len(), 1, "ALAC must have 1 attached_pic stream");
    assert_eq!(vstreams[0]["codec_name"], "png");
    assert_eq!(vstreams[0]["disposition"]["attached_pic"].as_u64(), Some(1));

    // 6. MP3 44.1 kHz 320k stereo with embedded MJPEG attached_pic
    let doc = ffprobe_json(&suite.mp3_44k1_320k_cover).expect("probe mp3");
    assert_audio_params(&doc, "mp3", "44100", 2);
    let vstreams = video_streams(&doc);
    assert_eq!(vstreams.len(), 1, "MP3 must have 1 attached_pic stream");
    assert_eq!(vstreams[0]["codec_name"], "mjpeg");
    assert_eq!(vstreams[0]["disposition"]["attached_pic"].as_u64(), Some(1));

    // 7. AAC 48 kHz 256k stereo (no faststart)
    let doc = ffprobe_json(&suite.aac_48k_256k_nofaststart).expect("probe aac");
    assert_audio_params(&doc, "aac", "48000", 2);
    assert!(video_streams(&doc).is_empty());

    // 8. Opus 48 kHz mono (-vn)
    let doc = ffprobe_json(&suite.opus_48k_mono).expect("probe opus");
    assert_audio_params(&doc, "opus", "48000", 1);
    assert!(video_streams(&doc).is_empty());

    // 9. Multichannel 5.1 (6 ch) 48 kHz 24-bit WAV
    let doc = ffprobe_json(&suite.multichannel_6ch_48k_wav).expect("probe 6ch");
    assert_audio_params(&doc, "pcm_s24le", "48000", 6);

    // 10. Real video container (.mp4) with non-attached_pic video track
    let doc = ffprobe_json(&suite.video_container_mp4).expect("probe mp4 video");
    assert_audio_params(&doc, "aac", "48000", 2);
    let vstreams = video_streams(&doc);
    assert_eq!(vstreams.len(), 1, "MP4 must have 1 real video track");
    assert_eq!(vstreams[0]["disposition"]["attached_pic"].as_u64(), Some(0));
}

#[test]
fn hires_stereo_is_decorrelated_and_calibrated_at_minus_6_dbfs() {
    let tmp = TempDir::new().expect("temp dir");
    let suite = generate_e2e_suite(tmp.path()).expect("generate_e2e_suite must succeed");

    let left_md5 =
        decoded_audio_md5(&suite.hires_96k_24b_stereo_wav, Some("c0")).expect("left channel md5");
    let right_md5 =
        decoded_audio_md5(&suite.hires_96k_24b_stereo_wav, Some("c1")).expect("right channel md5");
    assert_ne!(
        left_md5, right_md5,
        "Hi-Res stereo fixture must have decorrelated left/right channels"
    );

    let max_vol = measure_max_volume_dbfs(&suite.hires_96k_24b_stereo_wav)
        .expect("volumedetect must report max_volume");
    assert!(
        (-7.5..=-4.5).contains(&max_vol),
        "expected peak calibrated around -6 dBFS (within [-7.5, -4.5] dBFS), got {max_vol} dBFS"
    );
}

#[test]
fn fixture_generation_is_bitexact_reproducible() {
    let tmp_a = TempDir::new().expect("temp dir A");
    let tmp_b = TempDir::new().expect("temp dir B");

    let suite_a = generate_e2e_suite(tmp_a.path()).expect("suite A");
    let suite_b = generate_e2e_suite(tmp_b.path()).expect("suite B");

    for (path_a, path_b) in [
        (
            &suite_a.hires_96k_24b_stereo_wav,
            &suite_b.hires_96k_24b_stereo_wav,
        ),
        (
            &suite_a.hires_96k_24b_stereo_flac_cover,
            &suite_b.hires_96k_24b_stereo_flac_cover,
        ),
        (&suite_a.wav_32f_48k_stereo, &suite_b.wav_32f_48k_stereo),
    ] {
        let md5_a = decoded_audio_md5(path_a, None).expect("md5 A");
        let md5_b = decoded_audio_md5(path_b, None).expect("md5 B");
        assert_eq!(
            md5_a,
            md5_b,
            "fixture {} must be bit-exact reproducible across runs",
            path_a.display()
        );
    }
}

#[test]
fn mixed_tuning_batch_generates_expected_files() {
    let tmp = TempDir::new().expect("temp dir");
    let cfg = TuningBatchConfig {
        short_duration_secs: 0.5,
        long_duration_secs: 1.0,
        copies_per_profile: 1,
    };

    let files = generate_mixed_batch(tmp.path(), &cfg).expect("mixed batch");
    assert_eq!(files.len(), 6);
    for file in &files {
        assert!(file.exists(), "expected fixture file {}", file.display());
        let doc = ffprobe_json(file).expect("each batch fixture must be valid media");
        assert!(audio_stream(&doc)["sample_rate"].is_string());
    }
}

#[test]
fn cached_e2e_suite_reuses_disk_cache_and_handles_concurrent_init() {
    let cache_dir = Arc::new(TempDir::new().expect("temp cache root"));

    // Spawn 4 concurrent callers racing on the same cold cache directory.
    let mut handles = Vec::new();
    for _ in 0..4 {
        let root = Arc::clone(&cache_dir);
        handles.push(std::thread::spawn(move || {
            ensure_cached_e2e_suite(root.path()).expect("concurrent cached suite init")
        }));
    }

    let mut results = Vec::new();
    for h in handles {
        results.push(h.join().expect("worker thread must not panic"));
    }

    let first = &results[0];
    assert!(
        first.is_complete(),
        "cached suite must contain all 10 files"
    );
    for other in &results[1..] {
        assert_eq!(
            other, first,
            "all concurrent callers must resolve identical paths"
        );
    }

    let suite_dir = first
        .wav_16b_44k1_stereo
        .parent()
        .expect("suite dir parent");
    let ready_marker = suite_dir.join(".ready");
    assert!(
        ready_marker.is_file(),
        "cache directory must contain .ready marker"
    );

    let ready_mtime_before = fs::metadata(&ready_marker)
        .expect("ready metadata")
        .modified()
        .expect("ready mtime");
    let wav_mtime_before = fs::metadata(&first.wav_16b_44k1_stereo)
        .expect("wav metadata")
        .modified()
        .expect("wav mtime");

    // Second call must hit the on-disk cache without regenerating fixtures.
    let second = ensure_cached_e2e_suite(cache_dir.path()).expect("cache hit");
    assert_eq!(&second, first);
    assert_eq!(
        fs::metadata(&ready_marker).unwrap().modified().unwrap(),
        ready_mtime_before
    );
    assert_eq!(
        fs::metadata(&second.wav_16b_44k1_stereo)
            .unwrap()
            .modified()
            .unwrap(),
        wav_mtime_before
    );
}

#[test]
fn cached_long_wav_reuses_disk_cache() {
    let cache_dir = TempDir::new().expect("temp cache root");
    let first = ensure_cached_long_wav(cache_dir.path(), 1, 9001).expect("generate cached wav");
    assert!(first.is_file());
    let doc = ffprobe_json(&first).expect("probe cached long wav");
    assert_audio_params(&doc, "pcm_s16le", "48000", 2);

    let mtime_before = fs::metadata(&first).unwrap().modified().unwrap();
    let second = ensure_cached_long_wav(cache_dir.path(), 1, 9001).expect("cache hit long wav");
    assert_eq!(second, first);
    assert_eq!(
        fs::metadata(&second).unwrap().modified().unwrap(),
        mtime_before
    );
}
