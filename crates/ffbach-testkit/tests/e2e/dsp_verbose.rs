use std::fs::File;
use std::path::Path;

use ffbach_core::{
    AudioProbe, BitDepthMode, ChannelMode, ConversionPlan, JobConfig, LoudnormConfig,
    LoudnormPass2Mode, PlannerCapabilities, SilenceTrimConfig, TargetFormat,
    build_loudnorm_pass1_filtergraph, parse_loudnorm_json, plan_conversion, probe_native,
    resolve_loudnorm_pass2_plan,
};
use ffbach_testkit::{
    FixtureSet, decoded_audio_md5, ffprobe_json, run_conversion_plan_verbose, shared_e2e_suite,
};
use serde_json::Value;
use tempfile::TempDir;

fn shared_fixtures() -> &'static FixtureSet {
    shared_e2e_suite()
}

fn probe_fixture(path: &Path) -> AudioProbe {
    let mut file = File::open(path).expect("open fixture");
    let ext = path.extension().and_then(|e| e.to_str());
    probe_native(&mut file, ext).expect("native probe fixture")
}

fn audio_stream(doc: &Value) -> &Value {
    doc["streams"]
        .as_array()
        .expect("ffprobe streams array")
        .iter()
        .find(|s| s["codec_type"] == "audio")
        .expect("audio stream")
}

fn config_for(format: TargetFormat) -> JobConfig {
    let mut cfg = JobConfig::default();
    cfg.format = format;
    cfg
}

#[test]
fn e2e_dsp_plans_zero_trailing_auto_aresample_and_ffprobe_verified() {
    let suite = shared_fixtures();
    let out_dir = TempDir::new().expect("output temp dir");
    let caps = PlannerCapabilities {
        has_libsoxr: true,
        has_libfdk_aac: false,
        ..PlannerCapabilities::default()
    };

    // 1. WAV 16-bit 44.1k -> FLAC 16-bit (bit-perfect MD5, zero trailing auto_aresample).
    {
        let probe = probe_fixture(&suite.wav_16b_44k1_stereo);
        let planned = plan_conversion(&probe, &config_for(TargetFormat::Flac), caps).unwrap();
        let out = out_dir.path().join("out_16b.flac");
        let report = run_conversion_plan_verbose(&suite.wav_16b_44k1_stereo, &out, &planned.plan)
            .expect("wav16 -> flac16");
        assert!(
            report.trailing_auto_aresample.is_empty(),
            "unexpected trailing auto_aresample: {:?}",
            report.trailing_auto_aresample
        );
        let doc = ffprobe_json(&out).unwrap();
        let a = audio_stream(&doc);
        assert_eq!(a["codec_name"], "flac");
        assert_eq!(a["sample_rate"], "44100");
        assert_eq!(a["sample_fmt"], "s16");
        assert_eq!(a["channels"].as_u64(), Some(2));
        let src_md5 = decoded_audio_md5(&suite.wav_16b_44k1_stereo, None).unwrap();
        let dst_md5 = decoded_audio_md5(&out, None).unwrap();
        assert_eq!(
            src_md5, dst_md5,
            "16-bit lossless transcode must be bit-perfect"
        );
    }

    // 2. WAV 16-bit stereo -> ALAC 16-bit right channel (`pan` + `aresample=osf=s16p`, bit-exact MD5).
    {
        let probe = probe_fixture(&suite.wav_16b_44k1_stereo);
        let mut cfg = config_for(TargetFormat::Alac);
        cfg.channels = ChannelMode::Right;
        let planned = plan_conversion(&probe, &cfg, caps).unwrap();
        let out = out_dir.path().join("out_right_16b.m4a");
        let report = run_conversion_plan_verbose(&suite.wav_16b_44k1_stereo, &out, &planned.plan)
            .expect("wav16 right -> alac16");
        assert!(
            report.trailing_auto_aresample.is_empty(),
            "unexpected trailing auto_aresample on pan->alac: {:?}",
            report.trailing_auto_aresample
        );
        let doc = ffprobe_json(&out).unwrap();
        let a = audio_stream(&doc);
        assert_eq!(a["codec_name"], "alac");
        assert_eq!(a["sample_fmt"], "s16p");
        assert_eq!(a["channels"].as_u64(), Some(1));
        let src_right_md5 = decoded_audio_md5(&suite.wav_16b_44k1_stereo, Some("c1")).unwrap();
        let dst_md5 = decoded_audio_md5(&out, None).unwrap();
        assert_eq!(
            src_right_md5, dst_md5,
            "pan right extraction must be bit-exact"
        );
    }

    // 3. Hi-Res 96k/24b WAV -> FLAC 48k/24b (SoX 28, bits_per_raw_sample == 24, zero auto_aresample).
    {
        let probe = probe_fixture(&suite.hires_96k_24b_stereo_wav);
        let mut cfg = config_for(TargetFormat::Flac);
        cfg.sample_rate = Some(48_000);
        let planned = plan_conversion(&probe, &cfg, caps).unwrap();
        let out = out_dir.path().join("out_48k_24b.flac");
        let report =
            run_conversion_plan_verbose(&suite.hires_96k_24b_stereo_wav, &out, &planned.plan)
                .expect("hires96/24 -> flac48/24");
        assert!(
            report.trailing_auto_aresample.is_empty(),
            "unexpected trailing auto_aresample: {:?}",
            report.trailing_auto_aresample
        );
        let doc = ffprobe_json(&out).unwrap();
        let a = audio_stream(&doc);
        assert_eq!(a["codec_name"], "flac");
        assert_eq!(a["sample_rate"], "48000");
        assert_eq!(a["sample_fmt"], "s32");
        assert_eq!(a["bits_per_raw_sample"], "24");
    }

    // 4. Hi-Res 96k/24b WAV -> ALAC 96k/24b (bits_per_raw_sample == 24, s32p, zero auto_aresample).
    {
        let probe = probe_fixture(&suite.hires_96k_24b_stereo_wav);
        let planned = plan_conversion(&probe, &config_for(TargetFormat::Alac), caps).unwrap();
        let out = out_dir.path().join("out_96k_24b.m4a");
        let report =
            run_conversion_plan_verbose(&suite.hires_96k_24b_stereo_wav, &out, &planned.plan)
                .expect("hires96/24 -> alac96/24");
        assert!(
            report.trailing_auto_aresample.is_empty(),
            "unexpected trailing auto_aresample: {:?}",
            report.trailing_auto_aresample
        );
        let doc = ffprobe_json(&out).unwrap();
        let a = audio_stream(&doc);
        assert_eq!(a["codec_name"], "alac");
        assert_eq!(a["sample_rate"], "96000");
        assert_eq!(a["sample_fmt"], "s32p");
        assert_eq!(a["bits_per_raw_sample"], "24");
    }

    // 5. Hi-Res 96k/24b WAV -> WAV 24b, WAV 32f, and WAV 16b (dithered).
    {
        let probe = probe_fixture(&suite.hires_96k_24b_stereo_wav);

        for (name, bit_depth, expected_codec, expected_fmt) in [
            ("wav24.wav", BitDepthMode::Auto, "pcm_s24le", "s32"),
            ("wav32f.wav", BitDepthMode::Float32, "pcm_f32le", "flt"),
            ("wav16.wav", BitDepthMode::Bits16, "pcm_s16le", "s16"),
        ] {
            let mut cfg = config_for(TargetFormat::Wav);
            cfg.bit_depth = bit_depth;
            let planned = plan_conversion(&probe, &cfg, caps).unwrap();
            let out = out_dir.path().join(name);
            let report =
                run_conversion_plan_verbose(&suite.hires_96k_24b_stereo_wav, &out, &planned.plan)
                    .expect(name);
            assert!(
                report.trailing_auto_aresample.is_empty(),
                "unexpected trailing auto_aresample for {name}: {:?}",
                report.trailing_auto_aresample
            );
            let doc = ffprobe_json(&out).unwrap();
            let a = audio_stream(&doc);
            assert_eq!(a["codec_name"], expected_codec);
            assert_eq!(a["sample_fmt"], expected_fmt);
        }
    }

    // 6. Hi-Res 96k/24b WAV -> AAC 96k & MP3 auto-48k (zero trailing auto_aresample).
    {
        let probe = probe_fixture(&suite.hires_96k_24b_stereo_wav);

        let aac_plan = plan_conversion(&probe, &config_for(TargetFormat::Aac), caps).unwrap();
        let aac_out = out_dir.path().join("out_96k.m4a");
        let aac_report =
            run_conversion_plan_verbose(&suite.hires_96k_24b_stereo_wav, &aac_out, &aac_plan.plan)
                .expect("hires96 -> aac");
        assert!(aac_report.trailing_auto_aresample.is_empty());
        let aac_doc = ffprobe_json(&aac_out).unwrap();
        assert_eq!(audio_stream(&aac_doc)["codec_name"], "aac");
        assert_eq!(audio_stream(&aac_doc)["sample_rate"], "96000");

        let mp3_plan = plan_conversion(&probe, &config_for(TargetFormat::Mp3), caps).unwrap();
        let mp3_out = out_dir.path().join("out_auto48k.mp3");
        let mp3_report =
            run_conversion_plan_verbose(&suite.hires_96k_24b_stereo_wav, &mp3_out, &mp3_plan.plan)
                .expect("hires96 -> mp3 auto48k");
        assert!(mp3_report.trailing_auto_aresample.is_empty());
        let mp3_doc = ffprobe_json(&mp3_out).unwrap();
        assert_eq!(audio_stream(&mp3_doc)["codec_name"], "mp3");
        assert_eq!(audio_stream(&mp3_doc)["sample_rate"], "48000");
    }

    // 7. WAV 44.1k -> Opus auto-48k & 5.1 48k -> MP3 stereo / Opus 5.1.
    {
        let probe_44 = probe_fixture(&suite.wav_16b_44k1_stereo);
        let opus_plan = plan_conversion(&probe_44, &config_for(TargetFormat::Opus), caps).unwrap();
        let opus_out = out_dir.path().join("out_auto48k.opus");
        let opus_report =
            run_conversion_plan_verbose(&suite.wav_16b_44k1_stereo, &opus_out, &opus_plan.plan)
                .expect("wav44 -> opus auto48k");
        assert!(opus_report.trailing_auto_aresample.is_empty());
        let opus_doc = ffprobe_json(&opus_out).unwrap();
        assert_eq!(audio_stream(&opus_doc)["codec_name"], "opus");
        assert_eq!(audio_stream(&opus_doc)["sample_rate"], "48000");

        let probe_51 = probe_fixture(&suite.multichannel_6ch_48k_wav);
        let mut mp3_stereo_cfg = config_for(TargetFormat::Mp3);
        mp3_stereo_cfg.channels = ChannelMode::Stereo;
        let mp3_51 = plan_conversion(&probe_51, &mp3_stereo_cfg, caps).unwrap();
        let mp3_51_out = out_dir.path().join("out_51_to_stereo.mp3");
        let mp3_51_report =
            run_conversion_plan_verbose(&suite.multichannel_6ch_48k_wav, &mp3_51_out, &mp3_51.plan)
                .expect("5.1 -> mp3 stereo");
        assert!(mp3_51_report.trailing_auto_aresample.is_empty());
        let mp3_51_doc = ffprobe_json(&mp3_51_out).unwrap();
        assert_eq!(audio_stream(&mp3_51_doc)["channels"].as_u64(), Some(2));

        let opus_51 = plan_conversion(&probe_51, &config_for(TargetFormat::Opus), caps).unwrap();
        let opus_51_out = out_dir.path().join("out_51.opus");
        let opus_51_report = run_conversion_plan_verbose(
            &suite.multichannel_6ch_48k_wav,
            &opus_51_out,
            &opus_51.plan,
        )
        .expect("5.1 -> opus 5.1");
        assert!(opus_51_report.trailing_auto_aresample.is_empty());
        let opus_51_doc = ffprobe_json(&opus_51_out).unwrap();
        assert_eq!(audio_stream(&opus_51_doc)["channels"].as_u64(), Some(6));
    }

    // 8. Negative control: mismatched `osf=s16` into planar `alac` MUST be caught by the helper.
    {
        let bad_plan = ConversionPlan {
            encoder: "alac".to_string(),
            container: "m4a".to_string(),
            sample_rate: 44_100,
            channels: 2,
            sample_format: None,
            bitrate_bps: None,
            compression: Some(2),
            filter_chain: vec!["aresample=osf=s16".to_string()],
            codec_args: vec!["-movflags".to_string(), "+faststart".to_string()],
            strip_cover: true,
            copy_cover_stream_index: None,
            two_pass_loudnorm: false,
        };
        let bad_out = out_dir.path().join("bad_mismatched_alac.m4a");
        let report = run_conversion_plan_verbose(&suite.wav_16b_44k1_stereo, &bad_out, &bad_plan)
            .expect("mismatched alac still encodes via auto_aresample");
        assert!(
            !report.trailing_auto_aresample.is_empty(),
            "helper must detect trailing auto_aresample when osf does not match encoder"
        );
    }
}

#[test]
fn e2e_s3_03_channels_opus_wav32f_and_covers_verbose() {
    use std::process::Command;

    let suite = shared_fixtures();
    let out_dir = TempDir::new().expect("output temp dir");
    let caps = PlannerCapabilities {
        has_libsoxr: true,
        has_libfdk_aac: false,
        ..PlannerCapabilities::default()
    };

    // 1. Flexible channels: `left` (16b bit-exact), `right` (24b bit-exact), `ch:2` & `ch:5` on 5.1,
    //    `mono` downmix on 5.1, and `stereo` upmix from mono.
    {
        let probe_16 = probe_fixture(&suite.wav_16b_44k1_stereo);
        let mut left_cfg = config_for(TargetFormat::Flac);
        left_cfg.channels = ChannelMode::Left;
        let left_plan = plan_conversion(&probe_16, &left_cfg, caps).unwrap();
        assert!(
            !left_plan
                .plan
                .audio_filtergraph()
                .unwrap()
                .contains("dither_method"),
            "16-bit pan left extraction must not dither"
        );
        let left_out = out_dir.path().join("ch_left_16b.flac");
        let rep =
            run_conversion_plan_verbose(&suite.wav_16b_44k1_stereo, &left_out, &left_plan.plan)
                .unwrap();
        assert!(rep.trailing_auto_aresample.is_empty());
        assert_eq!(
            decoded_audio_md5(&suite.wav_16b_44k1_stereo, Some("c0")).unwrap(),
            decoded_audio_md5(&left_out, None).unwrap()
        );

        let probe_24 = probe_fixture(&suite.hires_96k_24b_stereo_wav);
        let mut right_cfg = config_for(TargetFormat::Flac);
        right_cfg.channels = ChannelMode::Right;
        let right_plan = plan_conversion(&probe_24, &right_cfg, caps).unwrap();
        let right_out = out_dir.path().join("ch_right_24b.flac");
        let rep = run_conversion_plan_verbose(
            &suite.hires_96k_24b_stereo_wav,
            &right_out,
            &right_plan.plan,
        )
        .unwrap();
        assert!(rep.trailing_auto_aresample.is_empty());
        let doc = ffprobe_json(&right_out).unwrap();
        assert_eq!(audio_stream(&doc)["channels"].as_u64(), Some(1));
        assert_eq!(audio_stream(&doc)["bits_per_raw_sample"], "24");
        assert_eq!(
            decoded_audio_md5(&suite.hires_96k_24b_stereo_wav, Some("c1")).unwrap(),
            decoded_audio_md5(&right_out, None).unwrap()
        );

        let probe_51 = probe_fixture(&suite.multichannel_6ch_48k_wav);
        for (ch_idx, ch_expr) in [(2u16, "c2"), (5u16, "c5")] {
            let mut ch_cfg = config_for(TargetFormat::Flac);
            ch_cfg.channels = ChannelMode::SingleChannel(ch_idx);
            let planned = plan_conversion(&probe_51, &ch_cfg, caps).unwrap();
            let out = out_dir.path().join(format!("ch_{ch_idx}_from_51.flac"));
            let rep =
                run_conversion_plan_verbose(&suite.multichannel_6ch_48k_wav, &out, &planned.plan)
                    .unwrap();
            assert!(rep.trailing_auto_aresample.is_empty());
            let doc = ffprobe_json(&out).unwrap();
            assert_eq!(audio_stream(&doc)["channels"].as_u64(), Some(1));
            assert_eq!(audio_stream(&doc)["bits_per_raw_sample"], "24");
            assert_eq!(
                decoded_audio_md5(&suite.multichannel_6ch_48k_wav, Some(ch_expr)).unwrap(),
                decoded_audio_md5(&out, None).unwrap(),
                "5.1 channel {ch_expr} extraction must be bit-exact"
            );
        }

        let probe_mono = probe_fixture(&suite.opus_48k_mono);
        let mut upmix_cfg = config_for(TargetFormat::Flac);
        upmix_cfg.channels = ChannelMode::Stereo;
        let upmix_plan = plan_conversion(&probe_mono, &upmix_cfg, caps).unwrap();
        let upmix_out = out_dir.path().join("mono_to_stereo.flac");
        let rep = run_conversion_plan_verbose(&suite.opus_48k_mono, &upmix_out, &upmix_plan.plan)
            .unwrap();
        assert!(rep.trailing_auto_aresample.is_empty());
        assert_eq!(
            audio_stream(&ffprobe_json(&upmix_out).unwrap())["channels"].as_u64(),
            Some(2)
        );
    }

    // 2. WAV 32f resampled 96k -> 48k (SoX 28, pcm_f32le, flt, zero trailing auto_aresample).
    {
        let probe_96 = probe_fixture(&suite.hires_96k_24b_stereo_wav);
        let mut cfg = config_for(TargetFormat::Wav);
        cfg.bit_depth = BitDepthMode::Float32;
        cfg.sample_rate = Some(48_000);
        let planned = plan_conversion(&probe_96, &cfg, caps).unwrap();
        assert!(
            planned
                .plan
                .audio_filtergraph()
                .unwrap()
                .contains("resampler=soxr:precision=28")
        );
        let out = out_dir.path().join("hires_to_wav32f_48k.wav");
        let rep = run_conversion_plan_verbose(&suite.hires_96k_24b_stereo_wav, &out, &planned.plan)
            .unwrap();
        assert!(rep.trailing_auto_aresample.is_empty());
        let doc = ffprobe_json(&out).unwrap();
        let a = audio_stream(&doc);
        assert_eq!(a["codec_name"], "pcm_f32le");
        assert_eq!(a["sample_fmt"], "flt");
        assert_eq!(a["sample_rate"], "48000");
    }

    // 3. Opus: native 16 kHz (no resample), non-Vorbis 5.1(side) & 4.0 (mapping_family 255),
    //    and Vorbis quad (mapping_family 1) — all with zero trailing auto_aresample.
    {
        let wav_16k = out_dir.path().join("src_16k_mono.wav");
        assert!(
            Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=16000:duration=0.3",
                    "-c:a",
                    "pcm_s16le",
                ])
                .arg(&wav_16k)
                .status()
                .unwrap()
                .success()
        );
        let probe_16k = probe_fixture(&wav_16k);
        let plan_16k = plan_conversion(&probe_16k, &config_for(TargetFormat::Opus), caps).unwrap();
        assert_eq!(plan_16k.plan.sample_rate, 16_000);
        assert_eq!(plan_16k.plan.bitrate_bps, Some(96_000));
        assert_eq!(plan_16k.plan.filter_chain, vec!["aresample=osf=flt"]);
        let out_16k = out_dir.path().join("out_16k.opus");
        let rep_16k = run_conversion_plan_verbose(&wav_16k, &out_16k, &plan_16k.plan).unwrap();
        assert!(rep_16k.trailing_auto_aresample.is_empty());
        assert_eq!(
            audio_stream(&ffprobe_json(&out_16k).unwrap())["codec_name"],
            "opus"
        );

        for (name, layout, expected_ch, expected_kbps, expected_mf) in [
            ("quad", "quad", 4u64, 192_000u64, "1"),
            ("4_0", "4.0", 4, 192_000, "255"),
            ("51_side", "5.1(side)", 6, 256_000, "255"),
        ] {
            let src = out_dir.path().join(format!("src_{name}.wav"));
            assert!(
                Command::new("ffmpeg")
                    .args([
                        "-v",
                        "error",
                        "-y",
                        "-f",
                        "lavfi",
                        "-i",
                        &format!("anoisesrc=d=0.3:r=48000,aformat=channel_layouts={layout}"),
                        "-c:a",
                        "pcm_s16le",
                    ])
                    .arg(&src)
                    .status()
                    .unwrap()
                    .success()
            );
            let probe = probe_fixture(&src);
            let planned = plan_conversion(&probe, &config_for(TargetFormat::Opus), caps).unwrap();
            assert_eq!(planned.plan.bitrate_bps, Some(expected_kbps));
            assert!(
                planned
                    .plan
                    .codec_args
                    .windows(2)
                    .any(|w| w == ["-mapping_family", expected_mf]),
                "expected -mapping_family {expected_mf} for {layout}, got {:?}",
                planned.plan.codec_args
            );
            let dst = out_dir.path().join(format!("out_{name}.opus"));
            let rep = run_conversion_plan_verbose(&src, &dst, &planned.plan).unwrap();
            assert!(
                rep.trailing_auto_aresample.is_empty(),
                "trailing auto_aresample on Opus {layout}: {:?}",
                rep.trailing_auto_aresample
            );
            let doc = ffprobe_json(&dst).unwrap();
            assert_eq!(audio_stream(&doc)["codec_name"], "opus");
            assert_eq!(audio_stream(&doc)["channels"].as_u64(), Some(expected_ch));
        }
    }

    // 4. Selective attached_pic passthrough (mjpeg & png) with zero trailing auto_aresample.
    {
        let probe_flac_jpg = probe_fixture(&suite.hires_96k_24b_stereo_flac_cover);
        let mp3_plan =
            plan_conversion(&probe_flac_jpg, &config_for(TargetFormat::Mp3), caps).unwrap();
        assert_eq!(mp3_plan.plan.copy_cover_stream_index, Some(1));
        assert!(!mp3_plan.plan.strip_cover);
        let mp3_out = out_dir.path().join("cover_mjpeg.mp3");
        let rep = run_conversion_plan_verbose(
            &suite.hires_96k_24b_stereo_flac_cover,
            &mp3_out,
            &mp3_plan.plan,
        )
        .unwrap();
        assert!(rep.trailing_auto_aresample.is_empty());
        let mp3_doc = ffprobe_json(&mp3_out).unwrap();
        let covers: Vec<&Value> = mp3_doc["streams"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|s| s["codec_type"] == "video")
            .collect();
        assert_eq!(covers.len(), 1);
        assert_eq!(covers[0]["codec_name"], "mjpeg");
        assert_eq!(covers[0]["disposition"]["attached_pic"], 1);

        let probe_alac_png = probe_fixture(&suite.alac_48k_24b_cover_png);
        let flac_plan =
            plan_conversion(&probe_alac_png, &config_for(TargetFormat::Flac), caps).unwrap();
        assert_eq!(flac_plan.plan.copy_cover_stream_index, Some(1));
        assert!(!flac_plan.plan.strip_cover);
        let flac_out = out_dir.path().join("cover_png.flac");
        let rep =
            run_conversion_plan_verbose(&suite.alac_48k_24b_cover_png, &flac_out, &flac_plan.plan)
                .unwrap();
        assert!(rep.trailing_auto_aresample.is_empty());
        let flac_doc = ffprobe_json(&flac_out).unwrap();
        let covers: Vec<&Value> = flac_doc["streams"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|s| s["codec_type"] == "video")
            .collect();
        assert_eq!(covers.len(), 1);
        assert_eq!(covers[0]["codec_name"], "png");
        assert_eq!(covers[0]["disposition"]["attached_pic"], 1);
    }
}

#[test]
fn e2e_s3_04_unified_dsp_zero_trailing_auto_aresample() {
    use std::process::Command;

    let suite = shared_fixtures();
    let out_dir = TempDir::new().expect("output temp dir");
    let caps = PlannerCapabilities {
        has_libsoxr: true,
        has_libfdk_aac: false,
        ..PlannerCapabilities::default()
    };

    // 1. Full unified chain (pan + dblp promotion + highpass + silenceremove + loudnorm 1-pass + aresample)
    //    on 44.1 kHz 16-bit WAV -> 44.1 kHz 16-bit FLAC (verifies 192 kHz osr enforcement + zero auto_aresample).
    {
        let probe_16 = probe_fixture(&suite.wav_16b_44k1_stereo);
        let mut cfg = config_for(TargetFormat::Flac);
        cfg.channels = ChannelMode::Left;
        cfg.highpass_hz = Some(80.0);
        cfg.trim_silence = Some(SilenceTrimConfig::default());
        cfg.loudnorm = Some(LoudnormConfig::one_pass());
        let planned = plan_conversion(&probe_16, &cfg, caps).unwrap();
        assert!(planned.warnings.is_empty());

        let out = out_dir.path().join("full_chain_16b.flac");
        let rep = run_conversion_plan_verbose(&suite.wav_16b_44k1_stereo, &out, &planned.plan)
            .expect("full unified DSP chain -> flac 16b");
        assert!(
            rep.trailing_auto_aresample.is_empty(),
            "unexpected trailing auto_aresample on full DSP chain: {:?}",
            rep.trailing_auto_aresample
        );
        let doc = ffprobe_json(&out).unwrap();
        let a = audio_stream(&doc);
        assert_eq!(a["codec_name"], "flac");
        assert_eq!(a["sample_rate"], "44100");
        assert_eq!(a["sample_fmt"], "s16");
        assert_eq!(a["channels"].as_u64(), Some(1));
    }

    // 2. Hi-Res 96 kHz / 24-bit WAV with highpass + loudnorm -> FLAC 24b, ALAC 24b, and WAV 32f
    //    (all preserve 96 kHz — never 192 kHz — and 24-bit raw precision with zero trailing auto_aresample).
    {
        let probe_96 = probe_fixture(&suite.hires_96k_24b_stereo_wav);

        for (name, format, bit_depth, expected_codec, expected_fmt, expect_24b) in [
            (
                "hires_dsp.flac",
                TargetFormat::Flac,
                BitDepthMode::Auto,
                "flac",
                "s32",
                true,
            ),
            (
                "hires_dsp.m4a",
                TargetFormat::Alac,
                BitDepthMode::Auto,
                "alac",
                "s32p",
                true,
            ),
            (
                "hires_dsp_32f.wav",
                TargetFormat::Wav,
                BitDepthMode::Float32,
                "pcm_f32le",
                "flt",
                false,
            ),
        ] {
            let mut cfg = config_for(format);
            cfg.bit_depth = bit_depth;
            cfg.highpass_hz = Some(80.0);
            cfg.loudnorm = Some(LoudnormConfig::one_pass());
            let planned = plan_conversion(&probe_96, &cfg, caps).unwrap();

            let out = out_dir.path().join(name);
            let rep =
                run_conversion_plan_verbose(&suite.hires_96k_24b_stereo_wav, &out, &planned.plan)
                    .expect(name);
            assert!(
                rep.trailing_auto_aresample.is_empty(),
                "trailing auto_aresample for {name}: {:?}",
                rep.trailing_auto_aresample
            );
            let doc = ffprobe_json(&out).unwrap();
            let a = audio_stream(&doc);
            assert_eq!(a["codec_name"], expected_codec);
            assert_eq!(a["sample_rate"], "96000");
            assert_eq!(a["sample_fmt"], expected_fmt);
            if expect_24b {
                assert_eq!(a["bits_per_raw_sample"], "24");
            }
        }
    }

    // 3. Lossy targets (MP3, AAC, Opus) with highpass + loudnorm -> zero trailing auto_aresample & valid rates.
    {
        let probe_16 = probe_fixture(&suite.wav_16b_44k1_stereo);
        for (name, format, expected_codec, expected_rate) in [
            ("dsp.mp3", TargetFormat::Mp3, "mp3", "44100"),
            ("dsp.m4a", TargetFormat::Aac, "aac", "44100"),
            ("dsp.opus", TargetFormat::Opus, "opus", "48000"),
        ] {
            let mut cfg = config_for(format);
            cfg.highpass_hz = Some(80.0);
            cfg.loudnorm = Some(LoudnormConfig::one_pass());
            let planned = plan_conversion(&probe_16, &cfg, caps).unwrap();
            let out = out_dir.path().join(name);
            let rep = run_conversion_plan_verbose(&suite.wav_16b_44k1_stereo, &out, &planned.plan)
                .expect(name);
            assert!(
                rep.trailing_auto_aresample.is_empty(),
                "trailing auto_aresample for {name}: {:?}",
                rep.trailing_auto_aresample
            );
            let doc = ffprobe_json(&out).unwrap();
            let a = audio_stream(&doc);
            assert_eq!(a["codec_name"], expected_codec);
            assert_eq!(a["sample_rate"], expected_rate);
        }
    }

    // 4. Highpass + trim-silence WITHOUT loudnorm (float promotion only, no 192 kHz resample).
    {
        let probe_16 = probe_fixture(&suite.wav_16b_44k1_stereo);
        let mut cfg = config_for(TargetFormat::Flac);
        cfg.highpass_hz = Some(100.0);
        cfg.trim_silence = Some(SilenceTrimConfig::default());
        let planned = plan_conversion(&probe_16, &cfg, caps).unwrap();
        assert!(
            planned
                .warnings
                .iter()
                .any(|w| w.contains("phase overshoot"))
        );
        let out = out_dir.path().join("hp_trim_no_ln.flac");
        let rep = run_conversion_plan_verbose(&suite.wav_16b_44k1_stereo, &out, &planned.plan)
            .expect("hp + trim -> flac");
        assert!(
            rep.trailing_auto_aresample.is_empty(),
            "trailing auto_aresample on hp+trim: {:?}",
            rep.trailing_auto_aresample
        );
        let doc = ffprobe_json(&out).unwrap();
        let a = audio_stream(&doc);
        assert_eq!(a["codec_name"], "flac");
        assert_eq!(a["sample_rate"], "44100");
        assert_eq!(a["sample_fmt"], "s16");
    }

    // 5. Real 2-pass linear loudnorm Pass 1 -> resolve_loudnorm_pass2_plan -> Pass 2 verbose check
    //    confirming zero trailing auto_aresample and exact 44100 Hz output (not 192000 Hz).
    {
        let probe_16 = probe_fixture(&suite.wav_16b_44k1_stereo);
        let mut cfg = config_for(TargetFormat::Flac);
        cfg.highpass_hz = Some(80.0);
        cfg.loudnorm = Some(LoudnormConfig::two_pass_linear());
        let planned = plan_conversion(&probe_16, &cfg, caps).unwrap();
        let pass1_af =
            build_loudnorm_pass1_filtergraph(&planned.plan).expect("2-pass Pass 1 filtergraph");

        let p1_out = Command::new("ffmpeg")
            .args(["-hide_banner", "-nostats", "-v", "info", "-i"])
            .arg(&suite.wav_16b_44k1_stereo)
            .args(["-map", "0:a:0", "-vn", "-af", &pass1_af, "-f", "null", "-"])
            .output()
            .expect("run loudnorm pass 1");
        assert!(p1_out.status.success());
        let measurement = parse_loudnorm_json(&String::from_utf8_lossy(&p1_out.stderr))
            .expect("parse Pass 1 JSON");
        let pass2 = resolve_loudnorm_pass2_plan(&planned.plan, probe_16.sample_rate, &measurement);
        assert_eq!(pass2.mode, LoudnormPass2Mode::Linear);

        let out = out_dir.path().join("loudnorm_2pass_verbose.flac");
        let rep = run_conversion_plan_verbose(&suite.wav_16b_44k1_stereo, &out, &pass2.plan)
            .expect("2-pass linear verbose run");
        assert!(
            rep.trailing_auto_aresample.is_empty(),
            "trailing auto_aresample on 2-pass loudnorm: {:?}",
            rep.trailing_auto_aresample
        );
        let doc = ffprobe_json(&out).unwrap();
        let a = audio_stream(&doc);
        assert_eq!(a["codec_name"], "flac");
        assert_eq!(a["sample_rate"], "44100");
        assert_eq!(a["sample_fmt"], "s16");
    }
}
