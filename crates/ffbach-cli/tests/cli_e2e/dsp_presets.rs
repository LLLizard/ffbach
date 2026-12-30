use std::fs::{self, File};

use ffbach_core::{
    JobOverrides, PlannerCapabilities, PresetCatalog, plan_conversion, probe_native,
    resolve_preset_job_config, scan_mp4_faststart,
};
use ffbach_engine::PRESETS_PATH_ENV;
use ffbach_testkit::{ffprobe_json, run_conversion_plan_verbose};
use serde_json::Value;
use tempfile::TempDir;

use crate::{assert_no_leftover_temps, audio_stream, ffbach_cmd, shared_fixtures};

#[test]
fn cli_s3_03_channels_opus_wav32f_and_cover_flags() {
    use std::process::Command as StdCommand;

    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");

    // 1. Flexible channels: `-c ch:3` bit-exact extraction on 5.1 WAV, and out-of-range error on stereo.
    let ch_out = work.path().join("ch_out");
    let ch_res = ffbach_cmd()
        .arg(&fixtures.multichannel_6ch_48k_wav)
        .args(["-f", "flac", "-c", "ch:3", "-o"])
        .arg(&ch_out)
        .output()
        .expect("run -c ch:3");
    assert!(
        ch_res.status.success(),
        "stderr:\n{}",
        String::from_utf8_lossy(&ch_res.stderr)
    );
    let ch_file = ch_out.join("short_multichannel_6ch_48k.flac");
    let ch_doc = ffprobe_json(&ch_file).unwrap();
    assert_eq!(audio_stream(&ch_doc)["channels"], 1);
    assert_eq!(audio_stream(&ch_doc)["bits_per_raw_sample"], "24");
    assert_eq!(
        ffbach_testkit::decoded_audio_md5(&fixtures.multichannel_6ch_48k_wav, Some("c3")).unwrap(),
        ffbach_testkit::decoded_audio_md5(&ch_file, None).unwrap()
    );

    let bad_ch = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-f", "flac", "-c", "ch:2", "-o"])
        .arg(work.path().join("bad_ch_out"))
        .output()
        .expect("run out-of-range ch:2");
    assert!(!bad_ch.status.success());
    assert!(String::from_utf8_lossy(&bad_ch.stderr).contains("ch:2"));

    let bad_right = ffbach_cmd()
        .arg(&fixtures.opus_48k_mono)
        .args(["-f", "flac", "-c", "right", "-o"])
        .arg(work.path().join("bad_right_out"))
        .output()
        .expect("run -c right on mono");
    assert!(!bad_right.status.success());
    assert!(String::from_utf8_lossy(&bad_right.stderr).contains("right"));

    // 2. Opus: 44.1k stereo -> auto-48k Opus; explicit `-r 24 -b 64 -c mono`; reject `-r 44.1`.
    let opus_auto_out = work.path().join("opus_auto");
    let opus_res = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-f", "opus", "-o"])
        .arg(&opus_auto_out)
        .output()
        .expect("run -f opus auto-48k");
    assert!(
        opus_res.status.success(),
        "stderr:\n{}",
        String::from_utf8_lossy(&opus_res.stderr)
    );
    let opus_file = opus_auto_out.join("short_wav_16b_44k1_stereo.opus");
    let opus_doc = ffprobe_json(&opus_file).unwrap();
    assert_eq!(audio_stream(&opus_doc)["codec_name"], "opus");
    assert_eq!(audio_stream(&opus_doc)["sample_rate"], "48000");
    assert_eq!(audio_stream(&opus_doc)["channels"], 2);

    let opus_custom_out = work.path().join("opus_custom");
    let opus_custom = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-f", "opus", "-r", "24", "-b", "64", "-m", "-o"])
        .arg(&opus_custom_out)
        .output()
        .expect("run -f opus -r 24 -b 64 -m");
    assert!(
        opus_custom.status.success(),
        "stderr:\n{}",
        String::from_utf8_lossy(&opus_custom.stderr)
    );
    let opus_custom_doc =
        ffprobe_json(&opus_custom_out.join("short_wav_16b_44k1_stereo.opus")).unwrap();
    assert_eq!(audio_stream(&opus_custom_doc)["codec_name"], "opus");
    assert_eq!(audio_stream(&opus_custom_doc)["channels"], 1);

    // 3. WAV 32f: convert 96k/24b -> 48k/32f, stream-copy 32f -> 32f, auto-convert 32f -> 24b.
    let wav32f_out = work.path().join("wav32f_out");
    let wav32f_res = ffbach_cmd()
        .arg(&fixtures.hires_96k_24b_stereo_wav)
        .args(["-f", "wav", "--bits", "32f", "-r", "48", "-o"])
        .arg(&wav32f_out)
        .output()
        .expect("run -f wav --bits 32f -r 48");
    assert!(
        wav32f_res.status.success(),
        "stderr:\n{}",
        String::from_utf8_lossy(&wav32f_res.stderr)
    );
    let wav32f_doc = ffprobe_json(&wav32f_out.join("short_hires_96k_24b_stereo.wav")).unwrap();
    assert_eq!(audio_stream(&wav32f_doc)["codec_name"], "pcm_f32le");
    assert_eq!(audio_stream(&wav32f_doc)["sample_fmt"], "flt");
    assert_eq!(audio_stream(&wav32f_doc)["sample_rate"], "48000");

    let wav32f_copy_out = work.path().join("wav32f_copy");
    let wav32f_copy = ffbach_cmd()
        .arg(&fixtures.wav_32f_48k_stereo)
        .args(["-f", "wav", "--bits", "32f", "-o"])
        .arg(&wav32f_copy_out)
        .output()
        .expect("run wav 32f stream copy");
    assert!(wav32f_copy.status.success());
    assert!(String::from_utf8_lossy(&wav32f_copy.stdout).contains("1 stream-copied"));
    assert_eq!(
        fs::read(&fixtures.wav_32f_48k_stereo).unwrap(),
        fs::read(wav32f_copy_out.join("short_wav_32f_48k_stereo.wav")).unwrap()
    );

    // 4. Cover art passthrough + `--strip-cover` + `--keep-cover` + incompatible BMP cover warning.
    let cover_default_out = work.path().join("cover_default");
    let cover_default = ffbach_cmd()
        .arg(&fixtures.hires_96k_24b_stereo_flac_cover)
        .args(["-f", "mp3", "-o"])
        .arg(&cover_default_out)
        .output()
        .expect("run flac with cover -> mp3");
    assert!(
        cover_default.status.success(),
        "stderr:\n{}",
        String::from_utf8_lossy(&cover_default.stderr)
    );
    let mp3_default_doc =
        ffprobe_json(&cover_default_out.join("short_hires_96k_24b_stereo_cover.mp3")).unwrap();
    let default_v: Vec<&Value> = mp3_default_doc["streams"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["codec_type"] == "video")
        .collect();
    assert_eq!(default_v.len(), 1);
    assert_eq!(default_v[0]["codec_name"], "mjpeg");
    assert_eq!(default_v[0]["disposition"]["attached_pic"], 1);

    let cover_keep_out = work.path().join("cover_keep");
    let cover_keep = ffbach_cmd()
        .arg(&fixtures.alac_48k_24b_cover_png)
        .args(["-f", "flac", "--keep-cover", "-o"])
        .arg(&cover_keep_out)
        .output()
        .expect("run alac png -> flac --keep-cover");
    assert!(
        cover_keep.status.success(),
        "stderr:\n{}",
        String::from_utf8_lossy(&cover_keep.stderr)
    );
    let flac_keep_doc =
        ffprobe_json(&cover_keep_out.join("short_alac_48k_24b_cover_png.flac")).unwrap();
    let keep_v: Vec<&Value> = flac_keep_doc["streams"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["codec_type"] == "video")
        .collect();
    assert_eq!(keep_v.len(), 1);
    assert_eq!(keep_v[0]["codec_name"], "png");

    let cover_strip_out = work.path().join("cover_strip");
    let cover_strip = ffbach_cmd()
        .arg(&fixtures.hires_96k_24b_stereo_flac_cover)
        .args(["-f", "mp3", "--strip-cover", "-o"])
        .arg(&cover_strip_out)
        .output()
        .expect("run flac with cover -> mp3 --strip-cover");
    assert!(
        cover_strip.status.success(),
        "stderr:\n{}",
        String::from_utf8_lossy(&cover_strip.stderr)
    );
    let mp3_strip_doc =
        ffprobe_json(&cover_strip_out.join("short_hires_96k_24b_stereo_cover.mp3")).unwrap();
    assert!(
        mp3_strip_doc["streams"]
            .as_array()
            .unwrap()
            .iter()
            .all(|s| s["codec_type"] != "video")
    );

    // Opus always uses -vn even if --keep-cover is passed on CLI.
    let opus_keep_out = work.path().join("opus_keep_cover");
    let opus_keep = ffbach_cmd()
        .arg(&fixtures.alac_48k_24b_cover_png)
        .args(["-f", "opus", "--keep-cover", "-o"])
        .arg(&opus_keep_out)
        .output()
        .expect("run alac png -> opus --keep-cover");
    assert!(opus_keep.status.success());
    let opus_keep_doc =
        ffprobe_json(&opus_keep_out.join("short_alac_48k_24b_cover_png.opus")).unwrap();
    assert!(
        opus_keep_doc["streams"]
            .as_array()
            .unwrap()
            .iter()
            .all(|s| s["codec_type"] != "video")
    );

    // Incompatible BMP cover -> succeeds, omits cover, and prints warning to stderr.
    let bmp_img = work.path().join("bad.bmp");
    let bmp_flac = work.path().join("track_bmp.flac");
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
            .arg(&bmp_img)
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
            .arg(&bmp_img)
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
            .arg(&bmp_flac)
            .status()
            .unwrap()
            .success()
    );
    let bmp_out = work.path().join("bmp_out");
    let bmp_res = ffbach_cmd()
        .arg(&bmp_flac)
        .args(["-f", "mp3", "-o"])
        .arg(&bmp_out)
        .output()
        .expect("run flac bmp cover -> mp3");
    let bmp_stderr = String::from_utf8_lossy(&bmp_res.stderr);
    assert!(bmp_res.status.success(), "stderr:\n{bmp_stderr}");
    assert!(
        bmp_stderr.contains("warning") && bmp_stderr.contains("bmp"),
        "expected incompatible cover warning on stderr, got:\n{bmp_stderr}"
    );
    let bmp_mp3_doc = ffprobe_json(&bmp_out.join("track_bmp.mp3")).unwrap();
    assert_eq!(audio_stream(&bmp_mp3_doc)["codec_name"], "mp3");
    assert!(
        bmp_mp3_doc["streams"]
            .as_array()
            .unwrap()
            .iter()
            .all(|s| s["codec_type"] != "video")
    );
    assert_no_leftover_temps(&bmp_out);
}

#[test]
fn e2e_s3_04_cli_dsp_highpass_trim_and_loudnorm_1pass_2pass() {
    use std::process::Command;

    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");

    // 1. Dry-run with --highpass --trim-silence --loudnorm-linear --debug prints Pass 1 + Pass 2
    //    planned commands and DSP specs without creating the output directory.
    let dry_out = work.path().join("dry_out");
    let dry = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args([
            "-f",
            "flac",
            "--highpass",
            "--trim-silence",
            "--loudnorm-linear",
            "--lufs",
            "-16",
            "--tp",
            "-1.5",
            "-n",
            "--debug",
            "-o",
        ])
        .arg(&dry_out)
        .output()
        .expect("run DSP dry-run");
    let dry_stdout = String::from_utf8_lossy(&dry.stdout);
    let dry_stderr = String::from_utf8_lossy(&dry.stderr);
    assert!(dry.status.success(), "stderr:\n{dry_stderr}");
    assert!(!dry_out.exists(), "dry-run must not write output dir");
    assert!(
        dry_stdout.contains("hp=80Hz")
            && dry_stdout.contains("trim")
            && dry_stdout.contains("loudnorm-2pass"),
        "expected DSP tags in dry-run output, got:\n{dry_stdout}"
    );
    assert!(
        dry_stderr.contains("planned pass 1:") && dry_stderr.contains("planned pass 2 (template):"),
        "expected Pass 1 & Pass 2 planned commands in --debug --dry-run, got:\n{dry_stderr}"
    );

    // 2. Real CLI run with --highpass=100 (no loudnorm) on 16-bit WAV -> FLAC emits phase overshoot warning.
    let hp_out = work.path().join("hp_out");
    let hp_res = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-f", "flac", "--highpass=100", "-o"])
        .arg(&hp_out)
        .output()
        .expect("run CLI highpass");
    let hp_stderr = String::from_utf8_lossy(&hp_res.stderr);
    assert!(hp_res.status.success(), "stderr:\n{hp_stderr}");
    assert!(
        hp_stderr.contains("phase overshoot"),
        "expected phase overshoot warning on stderr, got:\n{hp_stderr}"
    );
    let hp_doc = ffprobe_json(&hp_out.join("short_wav_16b_44k1_stereo.flac")).unwrap();
    assert_eq!(audio_stream(&hp_doc)["sample_rate"], "44100");
    assert_no_leftover_temps(&hp_out);

    // 2b. `--highpass <path>` must not swallow positional input path, and `-b 128k` suffix works.
    let hp_pos_out = work.path().join("hp_pos_out");
    let hp_pos = ffbach_cmd()
        .args(["-f", "opus", "-b", "128k", "--highpass"])
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-n", "-o"])
        .arg(&hp_pos_out)
        .output()
        .expect("run CLI --highpass before positional path");
    let hp_pos_stdout = String::from_utf8_lossy(&hp_pos.stdout);
    let hp_pos_stderr = String::from_utf8_lossy(&hp_pos.stderr);
    assert!(hp_pos.status.success(), "stderr:\n{hp_pos_stderr}");
    assert!(
        hp_pos_stdout.contains("hp=80Hz") && hp_pos_stdout.contains("128k"),
        "expected default 80 Hz highpass and 128k bitrate in dry-run output, got:\n{hp_pos_stdout}"
    );

    // 3. Real CLI run with --loudnorm (1-pass) and --loudnorm-linear (2-pass) preserving 44.1 kHz
    //    (never 192 kHz) and handling custom --lufs / --tp negative values.
    let ln1_out = work.path().join("ln1_out");
    let ln1 = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args([
            "-f",
            "flac",
            "--loudnorm",
            "--lufs",
            "-14",
            "--tp",
            "-1.0",
            "-o",
        ])
        .arg(&ln1_out)
        .output()
        .expect("run CLI loudnorm 1-pass");
    assert!(
        ln1.status.success(),
        "1-pass loudnorm stderr:\n{}",
        String::from_utf8_lossy(&ln1.stderr)
    );
    let ln1_doc = ffprobe_json(&ln1_out.join("short_wav_16b_44k1_stereo.flac")).unwrap();
    assert_eq!(audio_stream(&ln1_doc)["sample_rate"], "44100");
    assert_no_leftover_temps(&ln1_out);

    let ln2_out = work.path().join("ln2_out");
    let ln2 = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args([
            "-f",
            "flac",
            "--highpass",
            "--trim-silence",
            "--silence-threshold",
            "-50dB",
            "--silence-duration",
            "0.5s",
            "--loudnorm-linear",
            "--lufs",
            "-16",
            "--tp",
            "-1.5",
            "-o",
        ])
        .arg(&ln2_out)
        .output()
        .expect("run CLI loudnorm 2-pass full chain");
    assert!(
        ln2.status.success(),
        "2-pass loudnorm stderr:\n{}",
        String::from_utf8_lossy(&ln2.stderr)
    );
    let ln2_doc = ffprobe_json(&ln2_out.join("short_wav_16b_44k1_stereo.flac")).unwrap();
    assert_eq!(audio_stream(&ln2_doc)["sample_rate"], "44100");
    assert_no_leftover_temps(&ln2_out);

    // 4. Silent WAV through CLI --loudnorm-linear completes cleanly with explicit `-inf` warning.
    let silent_src = work.path().join("silent_cli.wav");
    assert!(
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=44100:cl=mono:d=0.5",
                "-c:a",
                "pcm_s16le",
            ])
            .arg(&silent_src)
            .status()
            .unwrap()
            .success()
    );
    let silent_out = work.path().join("silent_out");
    let silent_res = ffbach_cmd()
        .arg(&silent_src)
        .args(["-f", "flac", "--loudnorm-linear", "-o"])
        .arg(&silent_out)
        .output()
        .expect("run CLI loudnorm-linear on silent file");
    let silent_stderr = String::from_utf8_lossy(&silent_res.stderr);
    assert!(silent_res.status.success(), "stderr:\n{silent_stderr}");
    assert!(
        silent_stderr.contains("silent") && silent_stderr.contains("-inf"),
        "expected silent -inf warning on CLI stderr, got:\n{silent_stderr}"
    );
    assert_no_leftover_temps(&silent_out);

    // 5. Validation errors: orphan sub-flags and out-of-range LUFS fail before discovery.
    for (args, expected) in [
        (vec!["--lufs", "-14"], "--loudnorm"),
        (vec!["--silence-threshold", "-45dB"], "--trim-silence"),
        (vec!["--loudnorm", "--lufs", "-2"], "-70..=-5"),
    ] {
        let out = ffbach_cmd()
            .current_dir(work.path())
            .args(&args)
            .output()
            .expect("run invalid DSP CLI args");
        assert!(!out.status.success(), "expected failure for {args:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected),
            "expected '{expected}' in stderr for {args:?}, got:\n{stderr}"
        );
    }
}

fn has_attached_pic(doc: &Value) -> bool {
    doc["streams"].as_array().is_some_and(|streams| {
        streams
            .iter()
            .any(|s| s["disposition"]["attached_pic"].as_i64() == Some(1))
    })
}

#[test]
fn cli_s3_05_presets_builtin_overrides_and_custom_toml() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    // Isolate from any user-installed presets.toml on the host machine.
    let missing_presets = work.path().join("no-user-presets.toml");

    // 1. Built-in `asr` (via alias `whisper`): 16 kHz mono 16-bit FLAC (comp=5), cover stripped.
    let asr_out = work.path().join("asr_out");
    let asr_res = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg(&fixtures.hires_96k_24b_stereo_flac_cover)
        .args(["-p", "whisper", "-o"])
        .arg(&asr_out)
        .output()
        .expect("run -p whisper");
    assert!(
        asr_res.status.success(),
        "whisper stderr:\n{}",
        String::from_utf8_lossy(&asr_res.stderr)
    );
    let asr_doc = ffprobe_json(&asr_out.join("short_hires_96k_24b_stereo_cover.flac")).unwrap();
    let asr_stream = audio_stream(&asr_doc);
    assert_eq!(asr_stream["codec_name"], "flac");
    assert_eq!(asr_stream["sample_rate"], "16000");
    assert_eq!(asr_stream["channels"], 1);
    assert_eq!(asr_stream["bits_per_raw_sample"], "16");
    assert!(!has_attached_pic(&asr_doc), "asr must strip cover art");
    assert_no_leftover_temps(&asr_out);

    // 2. Built-in `voice` (via alias `podcast`): mono 64k Opus, 48 kHz (from 44.1k), HP 80 + loudnorm.
    let voice_out = work.path().join("voice_out");
    let voice_res = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-p", "podcast", "-o"])
        .arg(&voice_out)
        .output()
        .expect("run -p podcast");
    assert!(
        voice_res.status.success(),
        "podcast stderr:\n{}",
        String::from_utf8_lossy(&voice_res.stderr)
    );
    let voice_doc = ffprobe_json(&voice_out.join("short_wav_16b_44k1_stereo.opus")).unwrap();
    let voice_stream = audio_stream(&voice_doc);
    assert_eq!(voice_stream["codec_name"], "opus");
    assert_eq!(voice_stream["sample_rate"], "48000");
    assert_eq!(voice_stream["channels"], 1);
    assert_no_leftover_temps(&voice_out);

    // 3. Built-in `archive`: 96k/24b WAV -> 96k/24b FLAC, and already-matching FLAC with cover -> Stream Copy.
    let archive_out = work.path().join("archive_out");
    let archive_res = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg(&fixtures.hires_96k_24b_stereo_wav)
        .arg(&fixtures.hires_96k_24b_stereo_flac_cover)
        .args(["-p", "archive", "-o"])
        .arg(&archive_out)
        .output()
        .expect("run -p archive");
    let archive_stdout = String::from_utf8_lossy(&archive_res.stdout);
    assert!(
        archive_res.status.success(),
        "archive stdout:\n{archive_stdout}\nstderr:\n{}",
        String::from_utf8_lossy(&archive_res.stderr)
    );
    assert!(
        archive_stdout.contains("1 converted, 1 stream-copied"),
        "archive must convert WAV and stream-copy matching FLAC, got:\n{archive_stdout}"
    );
    let arch_wav_doc = ffprobe_json(&archive_out.join("short_hires_96k_24b_stereo.flac")).unwrap();
    let arch_wav_stream = audio_stream(&arch_wav_doc);
    assert_eq!(arch_wav_stream["codec_name"], "flac");
    assert_eq!(arch_wav_stream["sample_rate"], "96000");
    assert_eq!(arch_wav_stream["channels"], 2);
    assert_eq!(arch_wav_stream["bits_per_raw_sample"], "24");
    let arch_flac_doc =
        ffprobe_json(&archive_out.join("short_hires_96k_24b_stereo_cover.flac")).unwrap();
    assert!(
        has_attached_pic(&arch_flac_doc),
        "archive must preserve embedded cover art"
    );
    assert_no_leftover_temps(&archive_out);

    // 4. Built-in `portable`: .m4a AAC (+faststart), preserves channels, rate, and cover art.
    let portable_out = work.path().join("portable_out");
    let portable_res = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg(&fixtures.hires_96k_24b_stereo_flac_cover)
        .args(["-p", "portable", "-o"])
        .arg(&portable_out)
        .output()
        .expect("run -p portable");
    assert!(
        portable_res.status.success(),
        "portable stderr:\n{}",
        String::from_utf8_lossy(&portable_res.stderr)
    );
    let portable_m4a = portable_out.join("short_hires_96k_24b_stereo_cover.m4a");
    let portable_doc = ffprobe_json(&portable_m4a).unwrap();
    let portable_stream = audio_stream(&portable_doc);
    assert_eq!(portable_stream["codec_name"], "aac");
    assert_eq!(portable_stream["sample_rate"], "96000");
    assert_eq!(portable_stream["channels"], 2);
    assert!(
        has_attached_pic(&portable_doc),
        "portable must preserve embedded cover art"
    );
    let mut m4a_file = File::open(&portable_m4a).unwrap();
    assert!(
        scan_mp4_faststart(&mut m4a_file).unwrap(),
        "portable .m4a must be written with +faststart"
    );
    assert_no_leftover_temps(&portable_out);

    // 5. CLI overrides & negative flags:
    //    - `ffbach -p asr -f wav` silently clears preset `comp=5` and outputs 16 kHz mono 16-bit WAV.
    let asr_wav_out = work.path().join("asr_wav_out");
    let asr_wav_res = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-p", "asr", "-f", "wav", "-o"])
        .arg(&asr_wav_out)
        .output()
        .expect("run -p asr -f wav");
    assert!(
        asr_wav_res.status.success(),
        "asr -f wav stderr:\n{}",
        String::from_utf8_lossy(&asr_wav_res.stderr)
    );
    let asr_wav_doc = ffprobe_json(&asr_wav_out.join("short_wav_16b_44k1_stereo.wav")).unwrap();
    let asr_wav_stream = audio_stream(&asr_wav_doc);
    assert_eq!(asr_wav_stream["codec_name"], "pcm_s16le");
    assert_eq!(asr_wav_stream["sample_rate"], "16000");
    assert_eq!(asr_wav_stream["channels"], 1);
    assert_no_leftover_temps(&asr_wav_out);

    //    - `ffbach -p voice -f flac --no-loudnorm --keep-cover --debug` keeps highpass, drops loudnorm,
    //      and preserves embedded cover art.
    let voice_neg_out = work.path().join("voice_neg_out");
    let voice_neg_res = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg(&fixtures.hires_96k_24b_stereo_flac_cover)
        .args([
            "-p",
            "voice",
            "-f",
            "flac",
            "--no-loudnorm",
            "--keep-cover",
            "--debug",
            "-o",
        ])
        .arg(&voice_neg_out)
        .output()
        .expect("run -p voice --no-loudnorm --keep-cover");
    let voice_neg_stderr = String::from_utf8_lossy(&voice_neg_res.stderr);
    assert!(
        voice_neg_res.status.success(),
        "stderr:\n{voice_neg_stderr}"
    );
    assert!(
        voice_neg_stderr.contains("highpass=f=80:poles=2"),
        "highpass from voice preset must remain active:\n{voice_neg_stderr}"
    );
    assert!(
        !voice_neg_stderr.contains("loudnorm="),
        "--no-loudnorm must disable loudnorm from voice preset:\n{voice_neg_stderr}"
    );
    let voice_neg_doc =
        ffprobe_json(&voice_neg_out.join("short_hires_96k_24b_stereo_cover.flac")).unwrap();
    assert_eq!(audio_stream(&voice_neg_doc)["channels"], 1);
    assert!(
        has_attached_pic(&voice_neg_doc),
        "--keep-cover must override voice preset's --strip-cover"
    );
    assert_no_leftover_temps(&voice_neg_out);

    //    - Explicit incompatible CLI flag (`-p asr -f wav --compression 5`) must fail cleanly.
    let bad_override = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-p", "asr", "-f", "wav", "--compression", "5", "-n"])
        .output()
        .expect("run invalid explicit override");
    assert!(!bad_override.status.success());
    assert!(String::from_utf8_lossy(&bad_override.stderr).contains("--compression"));

    // 6. Custom user `presets.toml` via `FFBACH_PRESETS_PATH` + negative flags `--no-highpass` / `--no-trim-silence`.
    let custom_presets = work.path().join("custom-presets.toml");
    fs::write(
        &custom_presets,
        r#"
[custom_speech]
aliases = ["cs"]
format = "wav"
bits = 16
channels = "mono"
sample_rate = 16000
highpass = 100
trim_silence = true
silence_threshold = -45.0
silence_duration = 0.4
strip_cover = true
"#,
    )
    .unwrap();

    let custom_out = work.path().join("custom_out");
    let custom_res = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &custom_presets)
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-p", "cs", "--debug", "-o"])
        .arg(&custom_out)
        .output()
        .expect("run custom preset alias cs");
    let custom_stderr = String::from_utf8_lossy(&custom_res.stderr);
    assert!(custom_res.status.success(), "stderr:\n{custom_stderr}");
    assert!(custom_stderr.contains("highpass=f=100:poles=2"));
    assert!(custom_stderr.contains("silenceremove="));
    let custom_doc = ffprobe_json(&custom_out.join("short_wav_16b_44k1_stereo.wav")).unwrap();
    let custom_stream = audio_stream(&custom_doc);
    assert_eq!(custom_stream["codec_name"], "pcm_s16le");
    assert_eq!(custom_stream["sample_rate"], "16000");
    assert_eq!(custom_stream["channels"], 1);
    assert_no_leftover_temps(&custom_out);

    let custom_neg = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &custom_presets)
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args([
            "-p",
            "custom_speech",
            "--no-highpass",
            "--no-trim-silence",
            "-n",
            "--debug",
        ])
        .output()
        .expect("run custom preset with --no-highpass --no-trim-silence");
    let custom_neg_stderr = String::from_utf8_lossy(&custom_neg.stderr);
    assert!(custom_neg.status.success(), "stderr:\n{custom_neg_stderr}");
    assert!(!custom_neg_stderr.contains("highpass="));
    assert!(!custom_neg_stderr.contains("silenceremove="));

    // Unknown preset fails cleanly listing built-in + custom presets.
    let unknown_res = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &custom_presets)
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-p", "does_not_exist"])
        .output()
        .expect("run unknown preset");
    assert!(!unknown_res.status.success());
    let unknown_err = String::from_utf8_lossy(&unknown_res.stderr);
    assert!(
        unknown_err.contains("unknown preset 'does_not_exist'")
            && unknown_err.contains("asr (whisper)")
            && unknown_err.contains("custom_speech (cs)"),
        "unexpected unknown preset error:\n{unknown_err}"
    );

    // 7. Verify zero trailing `auto_aresample` between final `aresample` and `format_out` for all
    //    four built-in presets via `ffmpeg -loglevel verbose`.
    let catalog = PresetCatalog::built_in();
    let mut probe_file = File::open(&fixtures.hires_96k_24b_stereo_wav).unwrap();
    let probe = probe_native(&mut probe_file, Some("wav")).unwrap();
    let caps = PlannerCapabilities {
        has_libsoxr: true,
        has_libfdk_aac: false,
        ..PlannerCapabilities::default()
    };
    for preset_name in ["asr", "voice", "archive", "portable"] {
        let spec = &catalog.resolve(preset_name).unwrap().spec;
        let cfg = resolve_preset_job_config(Some(spec), &JobOverrides::default()).unwrap();
        let planned = plan_conversion(&probe, &cfg, caps).unwrap();
        let out_file = work
            .path()
            .join(format!("verbose_{preset_name}.{}", planned.plan.container));
        let report = run_conversion_plan_verbose(
            &fixtures.hires_96k_24b_stereo_wav,
            &out_file,
            &planned.plan,
        )
        .unwrap_or_else(|err| panic!("verbose ffmpeg run failed for preset {preset_name}: {err}"));
        assert!(
            report.trailing_auto_aresample.is_empty(),
            "preset '{preset_name}' produced trailing auto_aresample before format_out: {:?}\nstderr:\n{}",
            report.trailing_auto_aresample,
            report.stderr
        );
    }
}

#[test]
fn cli_hybrid_contract_24bit_alac_flac_zero_auto_aresample_and_info_csv_stdout() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let out_dir = work.path().join("out_24b");

    // 1. CLI converts Hi-Res 96k/24b WAV -> ALAC 48k/24b and FLAC 48k/24b; verify ffprobe
    //    `bits_per_raw_sample == "24"` on both lossless containers.
    let alac_run = ffbach_cmd()
        .arg(&fixtures.hires_96k_24b_stereo_wav)
        .args(["-f", "alac", "-r", "48", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run ffbach hires -> alac 48k/24b");
    assert!(
        alac_run.status.success(),
        "alac 24b failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&alac_run.stdout),
        String::from_utf8_lossy(&alac_run.stderr)
    );
    let alac_out = out_dir.join("short_hires_96k_24b_stereo.m4a");
    let alac_doc = ffprobe_json(&alac_out).expect("ffprobe ALAC 24b");
    let alac_stream = audio_stream(&alac_doc);
    assert_eq!(alac_stream["codec_name"], "alac");
    assert_eq!(alac_stream["sample_rate"], "48000");
    assert_eq!(alac_stream["sample_fmt"], "s32p");
    assert_eq!(alac_stream["bits_per_raw_sample"], "24");

    let flac_run = ffbach_cmd()
        .arg(&fixtures.hires_96k_24b_stereo_wav)
        .args(["-f", "flac", "-r", "48", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run ffbach hires -> flac 48k/24b");
    assert!(
        flac_run.status.success(),
        "flac 24b failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&flac_run.stdout),
        String::from_utf8_lossy(&flac_run.stderr)
    );
    let flac_out = out_dir.join("short_hires_96k_24b_stereo.flac");
    let flac_doc = ffprobe_json(&flac_out).expect("ffprobe FLAC 24b");
    let flac_stream = audio_stream(&flac_doc);
    assert_eq!(flac_stream["codec_name"], "flac");
    assert_eq!(flac_stream["sample_rate"], "48000");
    assert_eq!(flac_stream["sample_fmt"], "s32");
    assert_eq!(flac_stream["bits_per_raw_sample"], "24");
    assert_no_leftover_temps(&out_dir);

    // 2. Verify zero trailing `auto_aresample` between `aresample` and `format_out` via
    //    `ffmpeg -loglevel verbose` for both 24-bit plans.
    let mut probe_file = File::open(&fixtures.hires_96k_24b_stereo_wav).unwrap();
    let probe = probe_native(&mut probe_file, Some("wav")).unwrap();
    let caps = PlannerCapabilities {
        has_libsoxr: true,
        has_libfdk_aac: false,
        ..PlannerCapabilities::default()
    };
    let verbose_dir = work.path().join("verbose");
    fs::create_dir_all(&verbose_dir).unwrap();
    for (target, ext) in [
        (ffbach_core::TargetFormat::Alac, "m4a"),
        (ffbach_core::TargetFormat::Flac, "flac"),
    ] {
        let mut cfg = ffbach_core::JobConfig::default();
        cfg.format = target;
        cfg.sample_rate = Some(48_000);
        let planned = plan_conversion(&probe, &cfg, caps).unwrap();
        let dst = verbose_dir.join(format!("check_24b.{ext}"));
        let report =
            run_conversion_plan_verbose(&fixtures.hires_96k_24b_stereo_wav, &dst, &planned.plan)
                .unwrap();
        assert!(
            report.trailing_auto_aresample.is_empty(),
            "unexpected trailing auto_aresample for {target:?}: {:?}",
            report.trailing_auto_aresample
        );
    }

    // 3. `ffbach info --csv` direct to stdout (no `--out`): RFC-4180 CSV header + 2 rows, zero ANSI.
    let csv_stdout_run = ffbach_cmd()
        .args(["info", "--csv"])
        .arg(&out_dir)
        .output()
        .expect("run ffbach info --csv stdout");
    let csv_stdout = String::from_utf8_lossy(&csv_stdout_run.stdout);
    let csv_stderr = String::from_utf8_lossy(&csv_stdout_run.stderr);
    assert!(
        csv_stdout_run.status.success(),
        "ffbach info --csv failed:\nstdout:\n{csv_stdout}\nstderr:\n{csv_stderr}"
    );
    assert!(
        csv_stderr.is_empty(),
        "expected empty stderr for info --csv, got:\n{csv_stderr}"
    );
    assert!(
        !csv_stdout.contains('\x1b'),
        "info --csv stdout must contain zero ANSI escapes"
    );
    let lines: Vec<&str> = csv_stdout.lines().collect();
    assert_eq!(
        lines.len(),
        3,
        "expected header + 2 rows in CSV:\n{csv_stdout}"
    );
    assert!(lines[0].starts_with("path,container,codec,is_lossy,bit_depth,"));
    assert!(
        csv_stdout.contains(",alac,false,24b,2,"),
        "expected ALAC 24b stereo row in CSV:\n{csv_stdout}"
    );
    assert!(
        csv_stdout.contains(",flac,false,24b,2,"),
        "expected FLAC 24b stereo row in CSV:\n{csv_stdout}"
    );
}

#[test]
fn cli_e2e_presets_list_and_init_no_overwrite() {
    let work = TempDir::new().expect("temp workdir");
    let presets_path = work.path().join("cfg").join("presets.toml");

    // 1. Before init: lists built-ins and reports presets.toml not found + --init hint.
    let list_before = ffbach_cmd()
        .current_dir(work.path())
        .env(PRESETS_PATH_ENV, &presets_path)
        .args(["presets"])
        .output()
        .expect("run ffbach presets");
    assert!(
        list_before.status.success(),
        "ffbach presets failed:\n{}",
        String::from_utf8_lossy(&list_before.stderr)
    );
    let before_stdout = String::from_utf8_lossy(&list_before.stdout);
    for expected in [
        "asr",
        "whisper",
        "voice",
        "podcast",
        "archive",
        "portable",
        "not found",
        "ffbach presets --init",
    ] {
        assert!(
            before_stdout.contains(expected),
            "expected '{expected}' in presets listing:\n{before_stdout}"
        );
    }

    // 2. `ffbach presets --init` creates parent directory and commented starter presets.toml.
    let init_ok = ffbach_cmd()
        .current_dir(work.path())
        .env(PRESETS_PATH_ENV, &presets_path)
        .args(["presets", "--init"])
        .output()
        .expect("run ffbach presets --init");
    assert!(
        init_ok.status.success(),
        "ffbach presets --init failed:\n{}",
        String::from_utf8_lossy(&init_ok.stderr)
    );
    assert!(presets_path.is_file(), "starter presets.toml must exist");
    let scaffolded = fs::read_to_string(&presets_path).unwrap();
    assert!(scaffolded.contains("# [audiobook]"));

    // 3. Add a custom preset, then run `--init` again -> must refuse without overwriting.
    let custom_toml = r#"
[custom_lecture]
aliases = ["lec"]
format = "opus"
channels = "mono"
bitrate = 48
highpass = 100
strip_cover = true
"#;
    fs::write(&presets_path, custom_toml).unwrap();

    let init_again = ffbach_cmd()
        .current_dir(work.path())
        .env(PRESETS_PATH_ENV, &presets_path)
        .args(["presets", "--init"])
        .output()
        .expect("run ffbach presets --init on existing file");
    assert!(!init_again.status.success());
    let init_again_stderr = String::from_utf8_lossy(&init_again.stderr);
    assert!(
        init_again_stderr.contains("already exists")
            && init_again_stderr.contains("not overwritten"),
        "expected no-overwrite error:\n{init_again_stderr}"
    );
    assert_eq!(
        fs::read_to_string(&presets_path).unwrap(),
        custom_toml,
        "existing presets.toml must remain untouched"
    );

    // 4. `ffbach presets` now displays the loaded custom preset alongside built-ins.
    let list_after = ffbach_cmd()
        .current_dir(work.path())
        .env(PRESETS_PATH_ENV, &presets_path)
        .args(["presets"])
        .output()
        .expect("run ffbach presets after custom config");
    assert!(list_after.status.success());
    let after_stdout = String::from_utf8_lossy(&list_after.stdout);
    for expected in [
        "custom_lecture",
        "lec",
        "opus (48k)",
        "highpass=100Hz",
        "loaded, 1 custom preset(s)",
    ] {
        assert!(
            after_stdout.contains(expected),
            "expected '{expected}' in custom presets listing:\n{after_stdout}"
        );
    }
}
