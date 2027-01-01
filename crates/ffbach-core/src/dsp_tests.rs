use proptest::prelude::*;
use serde::de::DeserializeOwned;

use super::*;
use crate::contracts::{CoverArtInfo, ProbeSource};

fn sample_probe(
    codec: &str,
    is_lossy: bool,
    sample_rate: u32,
    channels: u16,
    sample_format: Option<SampleFormat>,
) -> AudioProbe {
    AudioProbe {
        codec: codec.to_string(),
        is_lossy,
        container: "wav".to_string(),
        sample_rate,
        channels,
        channel_layout: match channels {
            1 => Some("mono".to_string()),
            2 => Some("stereo".to_string()),
            6 => Some("5.1".to_string()),
            _ => None,
        },
        sample_format,
        bitrate_bps: None,
        duration_secs: Some(1.0),
        file_size_bytes: 100_000,
        has_video_track: false,
        cover_art: None,
        mp4_faststart: None,
        probe_source: ProbeSource::Native,
    }
}

fn base_config(format: TargetFormat) -> JobConfig {
    JobConfig {
        format,
        ..JobConfig::default()
    }
}

fn assert_boundary_contract<T>()
where
    T: 'static + Clone + Send + Sync + Serialize + DeserializeOwned,
{
}

#[test]
fn planner_types_are_owned_send_sync_serde() {
    assert_boundary_contract::<PlannerCapabilities>();
    assert_boundary_contract::<PlannedConversion>();
}

#[test]
fn smart_auto_bit_depth_matrix() {
    let caps = PlannerCapabilities::default();

    // 1. Lossless <= 16-bit, no DSP -> pure 16-bit, NO dither.
    let p16 = sample_probe("pcm_s16le", false, 44_100, 2, Some(SampleFormat::Int(16)));
    let res = plan_conversion(&p16, &base_config(TargetFormat::Flac), caps).unwrap();
    assert_eq!(res.plan.sample_format, Some(SampleFormat::Int(16)));
    assert_eq!(res.plan.filter_chain, vec!["aresample=osf=s16"]);

    // 2. Lossless <= 16-bit + bit-exact pan (`left`/`right`/`ch:<N>`) -> pure 16-bit, NO dither.
    let mut cfg_right = base_config(TargetFormat::Alac);
    cfg_right.channels = ChannelMode::Right;
    let res = plan_conversion(&p16, &cfg_right, caps).unwrap();
    assert_eq!(res.plan.sample_format, Some(SampleFormat::Int(16)));
    assert_eq!(
        res.plan.filter_chain,
        vec!["pan=mono|c0=c1", "aresample=osf=s16p"]
    );

    // 3. Lossless <= 16-bit + downmix (`mono` on stereo) -> 16-bit WITH triangular_hp dither.
    let mut cfg_mono = base_config(TargetFormat::Flac);
    cfg_mono.channels = ChannelMode::Mono;
    let res = plan_conversion(&p16, &cfg_mono, caps).unwrap();
    assert_eq!(res.plan.sample_format, Some(SampleFormat::Int(16)));
    assert_eq!(
        res.plan.filter_chain,
        vec!["aresample=osf=s16:ochl=mono:dither_method=triangular_hp"]
    );

    // 4. Lossless <= 16-bit + resample -> 16-bit WITH SoX 20 + triangular_hp dither.
    let mut cfg_rs = base_config(TargetFormat::Wav);
    cfg_rs.sample_rate = Some(48_000);
    let res = plan_conversion(&p16, &cfg_rs, caps).unwrap();
    assert_eq!(res.plan.sample_format, Some(SampleFormat::Int(16)));
    assert_eq!(
        res.plan.filter_chain,
        vec!["aresample=osr=48000:osf=s16:resampler=soxr:precision=20:dither_method=triangular_hp"]
    );

    // 5. Lossless 24-bit, float 32f, and lossy sources -> 24-bit WITHOUT dither.
    let p24 = sample_probe("pcm_s24le", false, 96_000, 2, Some(SampleFormat::Int(24)));
    let pf32 = sample_probe("pcm_f32le", false, 48_000, 2, Some(SampleFormat::Float(32)));
    let plossy = sample_probe("mp3", true, 44_100, 2, Some(SampleFormat::Float(32)));
    for probe in [&p24, &pf32, &plossy] {
        let res = plan_conversion(probe, &base_config(TargetFormat::Flac), caps).unwrap();
        assert_eq!(res.plan.sample_format, Some(SampleFormat::Int(24)));
        assert!(
            !res.plan
                .audio_filtergraph()
                .unwrap()
                .contains("dither_method"),
            "24-bit output must not apply dither"
        );
    }

    // 6. Explicit --bits 16 on 24-bit/lossy -> 16-bit WITH dither; on 16-bit no-DSP -> NO dither.
    let mut cfg_16 = base_config(TargetFormat::Wav);
    cfg_16.bit_depth = BitDepthMode::Bits16;
    let res_from_24 = plan_conversion(&p24, &cfg_16, caps).unwrap();
    assert_eq!(
        res_from_24.plan.filter_chain,
        vec!["aresample=osf=s16:dither_method=triangular_hp"]
    );
    let res_from_16 = plan_conversion(&p16, &cfg_16, caps).unwrap();
    assert_eq!(res_from_16.plan.filter_chain, vec!["aresample=osf=s16"]);

    // 7. Explicit --bits 24 on 16-bit -> 24-bit without dither.
    let mut cfg_24 = base_config(TargetFormat::Flac);
    cfg_24.bit_depth = BitDepthMode::Bits24;
    let res_24 = plan_conversion(&p16, &cfg_24, caps).unwrap();
    assert_eq!(res_24.plan.sample_format, Some(SampleFormat::Int(24)));
    assert_eq!(res_24.plan.filter_chain, vec!["aresample=osf=s32"]);

    // 8. Explicit --bits 32f allowed on WAV, rejected on FLAC/ALAC/lossy.
    let mut cfg_32f = base_config(TargetFormat::Wav);
    cfg_32f.bit_depth = BitDepthMode::Float32;
    let res_wav_32f = plan_conversion(&p24, &cfg_32f, caps).unwrap();
    assert_eq!(res_wav_32f.plan.encoder, "pcm_f32le");
    assert_eq!(
        res_wav_32f.plan.sample_format,
        Some(SampleFormat::Float(32))
    );
    assert_eq!(res_wav_32f.plan.filter_chain, vec!["aresample=osf=flt"]);

    for invalid_fmt in [
        TargetFormat::Flac,
        TargetFormat::Alac,
        TargetFormat::Aac,
        TargetFormat::Mp3,
        TargetFormat::Opus,
    ] {
        let mut bad_cfg = base_config(invalid_fmt);
        bad_cfg.bit_depth = BitDepthMode::Float32;
        let err = plan_conversion(&p24, &bad_cfg, caps).unwrap_err();
        assert!(matches!(err, PlanError::UnsupportedCombination { .. }));
    }
}

#[test]
fn lossless_codec_flags_and_raw_bits() {
    let caps = PlannerCapabilities::default();
    let p24 = sample_probe("pcm_s24le", false, 96_000, 2, Some(SampleFormat::Int(24)));

    // WAV 24-bit: pcm_s24le, osf=s32, explicit -rf64 auto.
    let wav = plan_conversion(&p24, &base_config(TargetFormat::Wav), caps).unwrap();
    assert_eq!(wav.plan.encoder, "pcm_s24le");
    assert_eq!(wav.plan.container, "wav");
    assert_eq!(wav.plan.codec_args, vec!["-rf64", "auto"]);
    assert_eq!(wav.plan.filter_chain, vec!["aresample=osf=s32"]);

    // FLAC 24-bit: s32 + -bits_per_raw_sample 24 + -compression_level 8.
    let flac = plan_conversion(&p24, &base_config(TargetFormat::Flac), caps).unwrap();
    assert_eq!(flac.plan.encoder, "flac");
    assert_eq!(flac.plan.compression, Some(8));
    assert_eq!(
        flac.plan.codec_args,
        vec!["-bits_per_raw_sample", "24", "-compression_level", "8"]
    );
    assert_eq!(flac.plan.filter_chain, vec!["aresample=osf=s32"]);

    // ALAC 24-bit: s32p + -bits_per_raw_sample 24 + -compression_level 2 + -movflags +faststart.
    let alac = plan_conversion(&p24, &base_config(TargetFormat::Alac), caps).unwrap();
    assert_eq!(alac.plan.encoder, "alac");
    assert_eq!(alac.plan.container, "m4a");
    assert_eq!(alac.plan.compression, Some(2));
    assert_eq!(
        alac.plan.codec_args,
        vec![
            "-bits_per_raw_sample",
            "24",
            "-compression_level",
            "2",
            "-movflags",
            "+faststart"
        ]
    );
    assert_eq!(alac.plan.filter_chain, vec!["aresample=osf=s32p"]);
}

#[test]
fn lossy_sample_rate_tables_and_auto_resample() {
    let caps = PlannerCapabilities::default();

    // AAC: 192 kHz -> auto 96 kHz (SoX 20); 10 kHz -> nearest higher 11025 Hz; explicit 50 kHz -> error.
    let p192 = sample_probe("pcm_s24le", false, 192_000, 2, Some(SampleFormat::Int(24)));
    let aac_hi = plan_conversion(&p192, &base_config(TargetFormat::Aac), caps).unwrap();
    assert_eq!(aac_hi.plan.sample_rate, 96_000);
    assert_eq!(
        aac_hi.plan.filter_chain,
        vec!["aresample=osr=96000:osf=fltp:resampler=soxr:precision=20"]
    );

    let p10k = sample_probe("pcm_s16le", false, 10_000, 2, Some(SampleFormat::Int(16)));
    let aac_mid = plan_conversion(&p10k, &base_config(TargetFormat::Aac), caps).unwrap();
    assert_eq!(aac_mid.plan.sample_rate, 11_025);

    let mut bad_aac = base_config(TargetFormat::Aac);
    bad_aac.sample_rate = Some(50_000);
    assert!(matches!(
        plan_conversion(&p192, &bad_aac, caps),
        Err(PlanError::InvalidConfiguration { .. })
    ));

    // MP3: 96 kHz -> auto 48 kHz (SoX 20); 7350 Hz -> nearest higher 8000 Hz; explicit 96 kHz -> error.
    let p96 = sample_probe("pcm_s24le", false, 96_000, 2, Some(SampleFormat::Int(24)));
    let mp3_hi = plan_conversion(&p96, &base_config(TargetFormat::Mp3), caps).unwrap();
    assert_eq!(mp3_hi.plan.sample_rate, 48_000);
    assert_eq!(
        mp3_hi.plan.filter_chain,
        vec!["aresample=osr=48000:osf=fltp:resampler=soxr:precision=20"]
    );

    let p7350 = sample_probe("pcm_s16le", false, 7_350, 2, Some(SampleFormat::Int(16)));
    let mp3_low = plan_conversion(&p7350, &base_config(TargetFormat::Mp3), caps).unwrap();
    assert_eq!(mp3_low.plan.sample_rate, 8_000);

    let mut bad_mp3 = base_config(TargetFormat::Mp3);
    bad_mp3.sample_rate = Some(96_000);
    assert!(matches!(
        plan_conversion(&p96, &bad_mp3, caps),
        Err(PlanError::InvalidConfiguration { .. })
    ));

    // Opus: 44.1 kHz -> auto 48 kHz (SoX 20); 22.05 kHz -> auto 48 kHz; explicit 44.1 kHz -> error.
    let p44 = sample_probe("pcm_s16le", false, 44_100, 2, Some(SampleFormat::Int(16)));
    let opus_44 = plan_conversion(&p44, &base_config(TargetFormat::Opus), caps).unwrap();
    assert_eq!(opus_44.plan.sample_rate, 48_000);
    assert_eq!(
        opus_44.plan.filter_chain,
        vec!["aresample=osr=48000:osf=flt:resampler=soxr:precision=20"]
    );

    let p22 = sample_probe("pcm_s16le", false, 22_050, 2, Some(SampleFormat::Int(16)));
    let opus_22 = plan_conversion(&p22, &base_config(TargetFormat::Opus), caps).unwrap();
    assert_eq!(opus_22.plan.sample_rate, 48_000);

    let mut bad_opus = base_config(TargetFormat::Opus);
    bad_opus.sample_rate = Some(44_100);
    assert!(matches!(
        plan_conversion(&p44, &bad_opus, caps),
        Err(PlanError::InvalidConfiguration { .. })
    ));
}

#[test]
fn mp3_multichannel_keep_error() {
    let caps = PlannerCapabilities::default();
    let p51 = sample_probe("pcm_s24le", false, 48_000, 6, Some(SampleFormat::Int(24)));

    let err = plan_conversion(&p51, &base_config(TargetFormat::Mp3), caps).unwrap_err();
    match err {
        PlanError::UnsupportedCombination { reason } => {
            assert!(reason.contains("-c stereo"), "reason was: {reason}");
            assert!(reason.contains("-m"), "reason was: {reason}");
        }
        other => panic!("expected UnsupportedCombination, got {other:?}"),
    }

    // Explicit stereo or mono downmix succeeds.
    let mut cfg_stereo = base_config(TargetFormat::Mp3);
    cfg_stereo.channels = ChannelMode::Stereo;
    let ok_stereo = plan_conversion(&p51, &cfg_stereo, caps).unwrap();
    assert_eq!(ok_stereo.plan.channels, 2);
    assert_eq!(
        ok_stereo.plan.filter_chain,
        vec!["aresample=osf=fltp:ochl=stereo"]
    );

    let mut cfg_mono = base_config(TargetFormat::Mp3);
    cfg_mono.channels = ChannelMode::Mono;
    let ok_mono = plan_conversion(&p51, &cfg_mono, caps).unwrap();
    assert_eq!(ok_mono.plan.channels, 1);
}

#[test]
fn adaptive_libsoxr_and_swr_fallback() {
    let p96 = sample_probe("pcm_s24le", false, 96_000, 2, Some(SampleFormat::Int(24)));

    // Lossless 24-bit resample -> precision=28.
    let mut cfg_flac = base_config(TargetFormat::Flac);
    cfg_flac.sample_rate = Some(48_000);
    let res24 = plan_conversion(&p96, &cfg_flac, PlannerCapabilities::default()).unwrap();
    assert_eq!(
        res24.plan.filter_chain,
        vec!["aresample=osr=48000:osf=s32:resampler=soxr:precision=28"]
    );
    assert!(res24.warnings.is_empty());

    // WAV 32f resample -> precision=28.
    let mut cfg_32f = base_config(TargetFormat::Wav);
    cfg_32f.bit_depth = BitDepthMode::Float32;
    cfg_32f.sample_rate = Some(48_000);
    let res32f = plan_conversion(&p96, &cfg_32f, PlannerCapabilities::default()).unwrap();
    assert_eq!(
        res32f.plan.filter_chain,
        vec!["aresample=osr=48000:osf=flt:resampler=soxr:precision=28"]
    );

    // No resample -> no osr, no resampler=soxr.
    let no_rs = plan_conversion(
        &p96,
        &base_config(TargetFormat::Flac),
        PlannerCapabilities::default(),
    )
    .unwrap();
    assert_eq!(no_rs.plan.filter_chain, vec!["aresample=osf=s32"]);

    // Missing libsoxr -> fallback to native swr + warning.
    let no_soxr_caps = PlannerCapabilities {
        has_libsoxr: false,
        has_libfdk_aac: false,
        ..PlannerCapabilities::default()
    };
    let fallback = plan_conversion(&p96, &cfg_flac, no_soxr_caps).unwrap();
    assert_eq!(
        fallback.plan.filter_chain,
        vec!["aresample=osr=48000:osf=s32"]
    );
    assert_eq!(fallback.warnings.len(), 1);
    assert!(fallback.warnings[0].contains("libsoxr"));
}

#[test]
fn aac_encoder_selection_and_opus_adaptive_bitrate() {
    let p48_st = sample_probe("pcm_s24le", false, 48_000, 2, Some(SampleFormat::Int(24)));

    // libfdk_aac default: -vbr 5 without -b:a.
    let fdk_caps = PlannerCapabilities {
        has_libsoxr: true,
        has_libfdk_aac: true,
        ..PlannerCapabilities::default()
    };
    let fdk = plan_conversion(&p48_st, &base_config(TargetFormat::Aac), fdk_caps).unwrap();
    assert_eq!(fdk.plan.encoder, "libfdk_aac");
    assert_eq!(fdk.plan.bitrate_bps, None);
    assert_eq!(
        fdk.plan.codec_args,
        vec!["-vbr", "5", "-movflags", "+faststart"]
    );
    assert_eq!(fdk.plan.filter_chain, vec!["aresample=osf=s16"]);

    // Native aac fallback: 320k CBR.
    let native = plan_conversion(
        &p48_st,
        &base_config(TargetFormat::Aac),
        PlannerCapabilities::default(),
    )
    .unwrap();
    assert_eq!(native.plan.encoder, "aac");
    assert_eq!(native.plan.bitrate_bps, Some(320_000));
    assert_eq!(
        native.plan.codec_args,
        vec!["-b:a", "320k", "-movflags", "+faststart"]
    );

    // Opus channel-adaptive bitrates + layout-aware mapping_family.
    for (ch, layout, expected_kbps, expect_mapping) in [
        (1u16, Some("mono"), 96u32, None),
        (2, Some("stereo"), 160, None),
        (3, Some("3.0"), 192, Some("1")),
        (3, Some("2.1"), 192, Some("255")),
        (4, Some("quad"), 192, Some("1")),
        (4, Some("4.0"), 192, Some("255")),
        (4, None, 192, Some("255")),
        (5, Some("5.0"), 256, Some("1")),
        (6, Some("5.1"), 256, Some("1")),
        (6, Some("5.1(side)"), 256, Some("255")),
        (7, Some("6.1"), 256, Some("1")),
        (8, Some("7.1"), 256, Some("1")),
        (10, None, 256, Some("255")),
    ] {
        let mut probe = sample_probe("pcm_s24le", false, 48_000, ch, Some(SampleFormat::Int(24)));
        probe.channel_layout = layout.map(ToOwned::to_owned);
        let res = plan_conversion(
            &probe,
            &base_config(TargetFormat::Opus),
            PlannerCapabilities::default(),
        )
        .unwrap();
        assert_eq!(res.plan.encoder, "libopus");
        assert_eq!(res.plan.bitrate_bps, Some(u64::from(expected_kbps) * 1_000));
        assert_eq!(res.plan.filter_chain, vec!["aresample=osf=flt"]);
        assert!(
            res.plan.codec_args.windows(2).any(|w| w == ["-vbr", "on"]),
            "Opus must enable VBR"
        );
        assert!(
            res.plan
                .codec_args
                .windows(2)
                .any(|w| w == ["-compression_level", "10"]),
            "Opus must set compression_level 10"
        );
        if let Some(mf) = expect_mapping {
            assert!(
                res.plan
                    .codec_args
                    .windows(2)
                    .any(|w| w == ["-mapping_family", mf]),
                "expected -mapping_family {mf} for {ch}ch ({layout:?}): {:?}",
                res.plan.codec_args
            );
        } else {
            assert!(
                !res.plan.codec_args.iter().any(|a| a == "-mapping_family"),
                "unexpected -mapping_family for {ch}ch ({layout:?})"
            );
        }
    }

    // Opus preserves native valid rates (e.g. 16 kHz) without resampling.
    let p16k = sample_probe("pcm_s16le", false, 16_000, 1, Some(SampleFormat::Int(16)));
    let opus_16k = plan_conversion(
        &p16k,
        &base_config(TargetFormat::Opus),
        PlannerCapabilities::default(),
    )
    .unwrap();
    assert_eq!(opus_16k.plan.sample_rate, 16_000);
    assert_eq!(opus_16k.plan.filter_chain, vec!["aresample=osf=flt"]);
    assert_eq!(opus_16k.plan.bitrate_bps, Some(96_000));
}

#[test]
fn flexible_channels_and_cover_art_policy_matrix() {
    let caps = PlannerCapabilities::default();

    // 1. Flexible channels on 6-channel 24-bit WAV: ch:0..ch:5 succeed with bit-exact pan,
    //    ch:6 errors; right on mono errors; stereo upmix from 16-bit mono enables dither.
    let p51 = sample_probe("pcm_s24le", false, 48_000, 6, Some(SampleFormat::Int(24)));
    let mut cfg_ch5 = base_config(TargetFormat::Flac);
    cfg_ch5.channels = ChannelMode::SingleChannel(5);
    let res_ch5 = plan_conversion(&p51, &cfg_ch5, caps).unwrap();
    assert_eq!(res_ch5.plan.channels, 1);
    assert_eq!(
        res_ch5.plan.filter_chain,
        vec!["pan=mono|c0=c5", "aresample=osf=s32"]
    );

    let mut cfg_ch6 = base_config(TargetFormat::Flac);
    cfg_ch6.channels = ChannelMode::SingleChannel(6);
    assert!(matches!(
        plan_conversion(&p51, &cfg_ch6, caps),
        Err(PlanError::UnsupportedCombination { .. })
    ));

    let p16_mono = sample_probe("pcm_s16le", false, 44_100, 1, Some(SampleFormat::Int(16)));
    let mut cfg_right = base_config(TargetFormat::Wav);
    cfg_right.channels = ChannelMode::Right;
    assert!(matches!(
        plan_conversion(&p16_mono, &cfg_right, caps),
        Err(PlanError::UnsupportedCombination { .. })
    ));

    let mut cfg_stereo = base_config(TargetFormat::Flac);
    cfg_stereo.channels = ChannelMode::Stereo;
    let upmix = plan_conversion(&p16_mono, &cfg_stereo, caps).unwrap();
    assert_eq!(upmix.plan.channels, 2);
    assert_eq!(
        upmix.plan.filter_chain,
        vec!["aresample=osf=s16:ochl=stereo:dither_method=triangular_hp"]
    );

    // 2. Selective attached_pic passthrough on exact stream index (mjpeg / png) vs
    //    incompatible codecs (webp/bmp/gif) vs unknown stream_index vs strip_cover vs wav/opus.
    let mut probe_mjpeg = sample_probe("flac", false, 48_000, 2, Some(SampleFormat::Int(24)));
    probe_mjpeg.cover_art = Some(CoverArtInfo {
        stream_index: Some(2),
        codec: Some("mjpeg".to_string()),
    });

    for fmt in [
        TargetFormat::Flac,
        TargetFormat::Alac,
        TargetFormat::Aac,
        TargetFormat::Mp3,
    ] {
        let res = plan_conversion(&probe_mjpeg, &base_config(fmt), caps).unwrap();
        assert!(!res.plan.strip_cover, "cover must be preserved on {fmt:?}");
        assert_eq!(res.plan.copy_cover_stream_index, Some(2));
        assert!(res.warnings.is_empty());

        let mut stripped_cfg = base_config(fmt);
        stripped_cfg.strip_cover = true;
        let stripped = plan_conversion(&probe_mjpeg, &stripped_cfg, caps).unwrap();
        assert!(stripped.plan.strip_cover);
        assert_eq!(stripped.plan.copy_cover_stream_index, None);
        assert!(stripped.warnings.is_empty());
    }

    // WAV and Opus always force -vn without warning.
    for fmt in [TargetFormat::Wav, TargetFormat::Opus] {
        let res = plan_conversion(&probe_mjpeg, &base_config(fmt), caps).unwrap();
        assert!(res.plan.strip_cover);
        assert_eq!(res.plan.copy_cover_stream_index, None);
        assert!(res.warnings.is_empty());
    }

    // PNG cover preserved on exact stream index.
    let mut probe_png = probe_mjpeg.clone();
    probe_png.cover_art = Some(CoverArtInfo {
        stream_index: Some(1),
        codec: Some("png".to_string()),
    });
    let png_res = plan_conversion(&probe_png, &base_config(TargetFormat::Mp3), caps).unwrap();
    assert!(!png_res.plan.strip_cover);
    assert_eq!(png_res.plan.copy_cover_stream_index, Some(1));
    assert!(png_res.warnings.is_empty());

    // Incompatible image codecs (webp, bmp, gif) -> skip cover with Warning, never fail.
    for bad_codec in ["webp", "bmp", "gif"] {
        let mut probe_bad = probe_mjpeg.clone();
        probe_bad.cover_art = Some(CoverArtInfo {
            stream_index: Some(1),
            codec: Some(bad_codec.to_string()),
        });
        let res = plan_conversion(&probe_bad, &base_config(TargetFormat::Flac), caps).unwrap();
        assert!(res.plan.strip_cover);
        assert_eq!(res.plan.copy_cover_stream_index, None);
        assert!(
            res.warnings
                .iter()
                .any(|w| w.contains(bad_codec) && w.contains("cover art")),
            "expected incompatible cover warning for {bad_codec}, got: {:?}",
            res.warnings
        );
    }

    // Unknown stream_index -> never blindly map 0:v:0; skip with Warning.
    let mut probe_unknown_idx = probe_mjpeg;
    probe_unknown_idx.cover_art = Some(CoverArtInfo {
        stream_index: None,
        codec: Some("mjpeg".to_string()),
    });
    let res_unknown =
        plan_conversion(&probe_unknown_idx, &base_config(TargetFormat::Alac), caps).unwrap();
    assert!(res_unknown.plan.strip_cover);
    assert_eq!(res_unknown.plan.copy_cover_stream_index, None);
    assert!(
        res_unknown
            .warnings
            .iter()
            .any(|w| w.contains("stream index"))
    );
}

#[test]
fn resolve_job_config_explicit_errors_vs_preset_ignore() {
    // Explicit `--bits 32f` on FLAC/ALAC fails; on WAV succeeds.
    let mut flac_32f = base_config(TargetFormat::Flac);
    flac_32f.bit_depth = BitDepthMode::Float32;
    assert!(matches!(
        resolve_job_config(
            &flac_32f,
            ExplicitFormatFlags {
                bit_depth: true,
                ..Default::default()
            }
        ),
        Err(PlanError::UnsupportedCombination { .. })
    ));
    let mut wav_32f = base_config(TargetFormat::Wav);
    wav_32f.bit_depth = BitDepthMode::Float32;
    assert!(
        resolve_job_config(
            &wav_32f,
            ExplicitFormatFlags {
                bit_depth: true,
                ..Default::default()
            }
        )
        .is_ok()
    );

    // Explicit `--bits auto` or `--bits 24` on lossy fails.
    for lossy in [TargetFormat::Mp3, TargetFormat::Aac, TargetFormat::Opus] {
        let mut cfg_auto = base_config(lossy);
        cfg_auto.bit_depth = BitDepthMode::Auto;
        assert!(matches!(
            resolve_job_config(
                &cfg_auto,
                ExplicitFormatFlags {
                    bit_depth: true,
                    ..Default::default()
                }
            ),
            Err(PlanError::UnsupportedCombination { .. })
        ));
        // Without explicit `--bits`, default `Auto` on lossy is valid.
        assert!(resolve_job_config(&cfg_auto, ExplicitFormatFlags::default()).is_ok());
    }

    // Explicit `--bitrate` on lossless fails; out-of-range bitrate on lossy fails.
    let mut wav_br = base_config(TargetFormat::Wav);
    wav_br.bitrate_kbps = Some(192);
    assert!(matches!(
        resolve_job_config(
            &wav_br,
            ExplicitFormatFlags {
                bitrate: true,
                ..Default::default()
            }
        ),
        Err(PlanError::UnsupportedCombination { .. })
    ));

    for bad_kbps in [0u32, 11, 513] {
        let mut mp3_br = base_config(TargetFormat::Mp3);
        mp3_br.bitrate_kbps = Some(bad_kbps);
        assert!(matches!(
            resolve_job_config(
                &mp3_br,
                ExplicitFormatFlags {
                    bitrate: true,
                    ..Default::default()
                }
            ),
            Err(PlanError::InvalidConfiguration { .. })
        ));
    }

    // Explicit `--compression` on non-FLAC/ALAC fails; out-of-range FLAC/ALAC fails.
    for bad_fmt in [
        TargetFormat::Wav,
        TargetFormat::Mp3,
        TargetFormat::Aac,
        TargetFormat::Opus,
    ] {
        let mut cfg = base_config(bad_fmt);
        cfg.compression = Some(2);
        assert!(matches!(
            resolve_job_config(
                &cfg,
                ExplicitFormatFlags {
                    compression: true,
                    ..Default::default()
                }
            ),
            Err(PlanError::UnsupportedCombination { .. })
        ));
    }

    let mut bad_flac_comp = base_config(TargetFormat::Flac);
    bad_flac_comp.compression = Some(13);
    assert!(matches!(
        resolve_job_config(
            &bad_flac_comp,
            ExplicitFormatFlags {
                compression: true,
                ..Default::default()
            }
        ),
        Err(PlanError::InvalidConfiguration { .. })
    ));

    let mut bad_alac_comp = base_config(TargetFormat::Alac);
    bad_alac_comp.compression = Some(3);
    assert!(matches!(
        resolve_job_config(
            &bad_alac_comp,
            ExplicitFormatFlags {
                compression: true,
                ..Default::default()
            }
        ),
        Err(PlanError::InvalidConfiguration { .. })
    ));

    // Explicit invalid lossy sample rate fails pre-probe.
    let mut bad_opus_rate = base_config(TargetFormat::Opus);
    bad_opus_rate.sample_rate = Some(44_100);
    assert!(matches!(
        resolve_job_config(
            &bad_opus_rate,
            ExplicitFormatFlags {
                sample_rate: true,
                ..Default::default()
            }
        ),
        Err(PlanError::InvalidConfiguration { .. })
    ));

    // Preset-inherited (`explicit = false`) incompatible parameters are silently cleared
    // when overridden by `-f` (e.g. `ffbach -p voice -f wav` or `ffbach -p archive -f mp3`).
    let preset_voice_as_wav = JobConfig {
        format: TargetFormat::Wav,
        bitrate_kbps: Some(96),
        compression: Some(8),
        ..JobConfig::default()
    };
    let resolved_wav =
        resolve_job_config(&preset_voice_as_wav, ExplicitFormatFlags::default()).unwrap();
    assert_eq!(resolved_wav.bitrate_kbps, None);
    assert_eq!(resolved_wav.compression, None);

    let preset_archive_as_mp3 = JobConfig {
        format: TargetFormat::Mp3,
        bit_depth: BitDepthMode::Bits24,
        compression: Some(8),
        sample_rate: Some(96_000),
        ..JobConfig::default()
    };
    let resolved_mp3 =
        resolve_job_config(&preset_archive_as_mp3, ExplicitFormatFlags::default()).unwrap();
    assert_eq!(resolved_mp3.bit_depth, BitDepthMode::Auto);
    assert_eq!(resolved_mp3.compression, None);
    assert_eq!(resolved_mp3.sample_rate, None);

    let preset_flac_as_alac = JobConfig {
        format: TargetFormat::Alac,
        compression: Some(8),
        bit_depth: BitDepthMode::Float32,
        ..JobConfig::default()
    };
    let resolved_alac =
        resolve_job_config(&preset_flac_as_alac, ExplicitFormatFlags::default()).unwrap();
    assert_eq!(resolved_alac.compression, None);
    assert_eq!(resolved_alac.bit_depth, BitDepthMode::Auto);
}

fn arb_sample_format() -> impl Strategy<Value = Option<SampleFormat>> {
    prop_oneof![
        Just(None),
        Just(Some(SampleFormat::Int(8))),
        Just(Some(SampleFormat::Int(16))),
        Just(Some(SampleFormat::Int(24))),
        Just(Some(SampleFormat::Int(32))),
        Just(Some(SampleFormat::Float(32))),
        Just(Some(SampleFormat::Float(64))),
    ]
}

fn arb_target_format() -> impl Strategy<Value = TargetFormat> {
    prop_oneof![
        Just(TargetFormat::Wav),
        Just(TargetFormat::Flac),
        Just(TargetFormat::Alac),
        Just(TargetFormat::Aac),
        Just(TargetFormat::Mp3),
        Just(TargetFormat::Opus),
    ]
}

fn arb_bit_depth() -> impl Strategy<Value = BitDepthMode> {
    prop_oneof![
        Just(BitDepthMode::Auto),
        Just(BitDepthMode::Bits16),
        Just(BitDepthMode::Bits24),
        Just(BitDepthMode::Float32),
    ]
}

fn arb_channel_mode() -> impl Strategy<Value = ChannelMode> {
    prop_oneof![
        Just(ChannelMode::Keep),
        Just(ChannelMode::Mono),
        Just(ChannelMode::Stereo),
        Just(ChannelMode::Left),
        Just(ChannelMode::Right),
        (0u16..10u16).prop_map(ChannelMode::SingleChannel),
    ]
}

fn arb_cover_art() -> impl Strategy<Value = Option<CoverArtInfo>> {
    prop_oneof![
        Just(None),
        Just(Some(CoverArtInfo {
            stream_index: Some(1),
            codec: Some("mjpeg".to_string()),
        })),
        Just(Some(CoverArtInfo {
            stream_index: Some(2),
            codec: Some("png".to_string()),
        })),
        Just(Some(CoverArtInfo {
            stream_index: Some(1),
            codec: Some("webp".to_string()),
        })),
        Just(Some(CoverArtInfo {
            stream_index: None,
            codec: Some("mjpeg".to_string()),
        })),
    ]
}

fn arb_channel_layout() -> impl Strategy<Value = Option<String>> {
    prop_oneof![
        Just(None),
        Just(Some("mono".to_string())),
        Just(Some("stereo".to_string())),
        Just(Some("3.0".to_string())),
        Just(Some("quad".to_string())),
        Just(Some("4.0".to_string())),
        Just(Some("5.1".to_string())),
        Just(Some("5.1(side)".to_string())),
        Just(Some("7.1".to_string())),
    ]
}

proptest! {
    #[test]
    fn prop_planner_invariants(
        is_lossy in any::<bool>(),
        src_rate in prop_oneof![
            Just(0u32),
            Just(7_350u32),
            Just(8_000u32),
            Just(10_000u32),
            Just(22_050u32),
            Just(44_100u32),
            Just(48_000u32),
            Just(96_000u32),
            Just(192_000u32),
            1_000u32..384_000u32,
        ],
        src_channels in 0u16..10u16,
        src_layout in arb_channel_layout(),
        src_fmt in arb_sample_format(),
        cover_art in arb_cover_art(),
        target_format in arb_target_format(),
        req_rate in prop_oneof![
            Just(None),
            Just(Some(0u32)),
            Just(Some(16_000u32)),
            Just(Some(44_100u32)),
            Just(Some(48_000u32)),
            Just(Some(96_000u32)),
            Just(Some(50_000u32)),
        ],
        bit_depth in arb_bit_depth(),
        channels in arb_channel_mode(),
        bitrate_kbps in prop_oneof![Just(None), Just(Some(0u32)), Just(Some(192u32))],
        compression in prop_oneof![Just(None), Just(Some(0u8)), Just(Some(2u8)), Just(Some(8u8)), Just(Some(15u8))],
        strip_cover in any::<bool>(),
        has_libsoxr in any::<bool>(),
        has_libfdk_aac in any::<bool>(),
    ) {
        let mut probe = sample_probe("src", is_lossy, src_rate, src_channels, src_fmt);
        probe.channel_layout = src_layout;
        probe.cover_art = cover_art.clone();
        let config = JobConfig {
            format: target_format,
            sample_rate: req_rate,
            bit_depth,
            channels,
            bitrate_kbps,
            compression,
            strip_cover,
            ..JobConfig::default()
        };
        let caps = PlannerCapabilities {
            has_libsoxr,
            has_libfdk_aac,
            ..PlannerCapabilities::default()
        };

        match plan_conversion(&probe, &config, caps) {
            Ok(PlannedConversion { plan, warnings, .. }) => {
                prop_assert!(src_rate > 0 && src_channels > 0);
                prop_assert!(plan.sample_rate > 0);
                prop_assert!(plan.channels > 0);

                // Final filter is always unified aresample with explicit osf=.
                let last_filter = plan.filter_chain.last().expect("filter_chain non-empty");
                prop_assert!(last_filter.starts_with("aresample="));
                prop_assert!(last_filter.contains("osf="));

                // Resampling flags appear iff target rate differs from source rate.
                let rate_changed = plan.sample_rate != src_rate;
                prop_assert_eq!(last_filter.contains("osr="), rate_changed);
                prop_assert_eq!(
                    last_filter.contains("resampler=soxr"),
                    rate_changed && has_libsoxr
                );
                if rate_changed && !has_libsoxr {
                    prop_assert!(warnings.iter().any(|w| w.contains("libsoxr")));
                }

                // Cover-art invariants.
                if strip_cover || matches!(target_format, TargetFormat::Wav | TargetFormat::Opus) {
                    prop_assert!(plan.strip_cover);
                    prop_assert_eq!(plan.copy_cover_stream_index, None);
                }
                if let Some(idx) = plan.copy_cover_stream_index {
                    prop_assert!(!plan.strip_cover);
                    prop_assert!(format_supports_cover(target_format));
                    let c = cover_art.as_ref().expect("cover_art present when stream copied");
                    prop_assert_eq!(c.stream_index, Some(idx));
                    prop_assert!(matches!(c.codec.as_deref(), Some("mjpeg" | "png")));
                }

                // Format-specific invariants.
                match target_format {
                    TargetFormat::Wav => {
                        prop_assert!(plan.codec_args.windows(2).any(|w| w == ["-rf64", "auto"]));
                    }
                    TargetFormat::Flac => {
                        if plan.sample_format == Some(SampleFormat::Int(24)) {
                            prop_assert!(plan.codec_args.windows(2).any(|w| w == ["-bits_per_raw_sample", "24"]));
                            prop_assert!(last_filter.contains("osf=s32"));
                        } else {
                            prop_assert_eq!(plan.sample_format, Some(SampleFormat::Int(16)));
                            prop_assert!(last_filter.contains("osf=s16"));
                        }
                    }
                    TargetFormat::Alac => {
                        prop_assert!(plan.codec_args.windows(2).any(|w| w == ["-movflags", "+faststart"]));
                        if plan.sample_format == Some(SampleFormat::Int(24)) {
                            prop_assert!(plan.codec_args.windows(2).any(|w| w == ["-bits_per_raw_sample", "24"]));
                            prop_assert!(last_filter.contains("osf=s32p"));
                        } else {
                            prop_assert_eq!(plan.sample_format, Some(SampleFormat::Int(16)));
                            prop_assert!(last_filter.contains("osf=s16p"));
                        }
                    }
                    TargetFormat::Aac => {
                        prop_assert!(AAC_VALID_SAMPLE_RATES.contains(&plan.sample_rate));
                        prop_assert!(plan.codec_args.windows(2).any(|w| w == ["-movflags", "+faststart"]));
                        if has_libfdk_aac && bitrate_kbps.is_none() {
                            prop_assert!(plan.codec_args.windows(2).any(|w| w == ["-vbr", "5"]));
                            prop_assert!(!plan.codec_args.iter().any(|a| a == "-b:a"));
                        }
                    }
                    TargetFormat::Mp3 => {
                        prop_assert!(MP3_VALID_SAMPLE_RATES.contains(&plan.sample_rate));
                        prop_assert!(plan.channels <= 2);
                    }
                    TargetFormat::Opus => {
                        prop_assert!(OPUS_VALID_SAMPLE_RATES.contains(&plan.sample_rate));
                        prop_assert!(last_filter.contains("osf=flt"));
                        if plan.channels > 2 {
                            prop_assert!(
                                plan.codec_args.windows(2).any(|w| w == ["-mapping_family", "1"] || w == ["-mapping_family", "255"]),
                                "multichannel Opus must specify valid mapping_family"
                            );
                        } else {
                            prop_assert!(!plan.codec_args.iter().any(|a| a == "-mapping_family"));
                        }
                    }
                }

    // Dither is only ever enabled on 16-bit lossless outputs.
                if last_filter.contains("dither_method=triangular_hp") {
                    prop_assert!(target_format.is_lossless());
                    prop_assert_eq!(plan.sample_format, Some(SampleFormat::Int(16)));
                }
            }
            Err(_) => {
                // Rejections must happen cleanly without panics.
            }
        }
    }

    #[test]
    fn prop_unified_filtergraph_invariants(
        is_lossy in any::<bool>(),
        src_rate in prop_oneof![
            Just(8_000u32),
            Just(22_050u32),
            Just(44_100u32),
            Just(48_000u32),
            Just(96_000u32),
        ],
        src_channels in 1u16..=6u16,
        src_fmt in arb_sample_format(),
        target_format in arb_target_format(),
        bit_depth in arb_bit_depth(),
        channels in arb_channel_mode(),
        highpass_hz in prop_oneof![
            Just(None),
            Just(Some(80.0)),
            Just(Some(120.5)),
            Just(Some(5_000.0)),
        ],
        trim_silence in prop_oneof![
            Just(None),
            Just(Some(crate::contracts::SilenceTrimConfig::default())),
            Just(Some(crate::contracts::SilenceTrimConfig {
                threshold_db: -42.5,
                duration_secs: 0.75,
            })),
        ],
        loudnorm in prop_oneof![
            Just(None),
            Just(Some(LoudnormConfig::one_pass())),
            Just(Some(LoudnormConfig::two_pass_linear())),
        ],
        has_libsoxr in any::<bool>(),
    ) {
        let probe = sample_probe("src", is_lossy, src_rate, src_channels, src_fmt);
        let config = JobConfig {
            format: target_format,
            bit_depth,
            channels,
            highpass_hz,
            trim_silence,
            loudnorm,
            ..JobConfig::default()
        };
        let caps = PlannerCapabilities {
            has_libsoxr,
            has_libfdk_aac: false,
            ..PlannerCapabilities::default()
        };

        if let Ok(PlannedConversion { plan, warnings, .. }) = plan_conversion(&probe, &config, caps) {
            let chain = &plan.filter_chain;
            let idx_pan = chain.iter().position(|s| s.starts_with("pan="));
            let idx_aformat = chain.iter().position(|s| s == "aformat=sample_fmts=dblp");
            let idx_hp = chain.iter().position(|s| s.starts_with("highpass="));
            let idx_trim = chain.iter().position(|s| s.starts_with("silenceremove="));
            let idx_ln = chain.iter().position(|s| s.starts_with("loudnorm="));
            let idx_ar = chain.iter().position(|s| s.starts_with("aresample=")).expect("aresample always last");
            prop_assert_eq!(idx_ar, chain.len() - 1);

            // Exact float-promotion trigger: iff highpass or silenceremove is active.
            prop_assert_eq!(idx_aformat.is_some(), highpass_hz.is_some() || trim_silence.is_some());
            prop_assert_eq!(idx_hp.is_some(), highpass_hz.is_some());
            prop_assert_eq!(idx_trim.is_some(), trim_silence.is_some());
            prop_assert_eq!(idx_ln.is_some(), loudnorm.is_some());

            // Monotonic stage ordering across all present stages.
            let present_indices: Vec<usize> = [idx_pan, idx_aformat, idx_hp, idx_trim, idx_ln, Some(idx_ar)]
                .into_iter()
                .flatten()
                .collect();
            for pair in present_indices.windows(2) {
                prop_assert!(pair[0] < pair[1], "stage order violated in {:?}", chain);
            }

            // 192 kHz loudnorm constraint: osr= and libsoxr (if available) ALWAYS enforced.
            let last = &chain[idx_ar];
            let expected_resample = plan.sample_rate != src_rate || loudnorm.is_some();
            prop_assert_eq!(last.contains(&format!("osr={}", plan.sample_rate)), expected_resample);
            prop_assert_eq!(last.contains("resampler=soxr"), expected_resample && has_libsoxr);

            // Phase overshoot warning strictly iff highpass without loudnorm on integer 16/24-bit output.
            let expect_overshoot_warn = highpass_hz.is_some()
                && loudnorm.is_none()
                && matches!(plan.sample_format, Some(SampleFormat::Int(16 | 24)));
            prop_assert_eq!(
                warnings.iter().any(|w| w.contains("phase overshoot")),
                expect_overshoot_warn
            );

            // 2-pass flag matches LoudnormMode::TwoPassLinear.
            prop_assert_eq!(
                plan.two_pass_loudnorm,
                matches!(loudnorm, Some(LoudnormConfig { mode: LoudnormMode::TwoPassLinear, .. }))
            );

            // 16-bit lossless with any optional DSP must apply triangular_hp dither.
            if config.has_optional_dsp()
                && target_format.is_lossless()
                && plan.sample_format == Some(SampleFormat::Int(16))
            {
                prop_assert!(last.contains("dither_method=triangular_hp"));
            }
        }
    }
}

#[test]
fn unified_filtergraph_stage_order_and_float_promotion() {
    let caps = PlannerCapabilities::default();
    let p16 = sample_probe("pcm_s16le", false, 44_100, 2, Some(SampleFormat::Int(16)));

    // Full chain: pan + aformat + highpass + silenceremove + loudnorm + aresample.
    let mut full_cfg = base_config(TargetFormat::Flac);
    full_cfg.channels = ChannelMode::Left;
    full_cfg.highpass_hz = Some(80.0);
    full_cfg.trim_silence = Some(crate::contracts::SilenceTrimConfig::default());
    full_cfg.loudnorm = Some(LoudnormConfig::two_pass_linear());

    let planned = plan_conversion(&p16, &full_cfg, caps).unwrap();
    assert!(planned.plan.two_pass_loudnorm);
    assert!(planned.warnings.is_empty());
    assert_eq!(
        planned.plan.filter_chain,
        vec![
            "pan=mono|c0=c0",
            "aformat=sample_fmts=dblp",
            "highpass=f=80:poles=2",
            "silenceremove=start_periods=1:start_duration=0:start_threshold=-50dB:stop_periods=-1:stop_duration=0.5s:stop_threshold=-50dB:detection=rms",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
            "aresample=osr=44100:osf=s16:resampler=soxr:precision=20:dither_method=triangular_hp",
        ]
    );

    // Loudnorm alone does NOT insert `aformat=sample_fmts=dblp`, but ALWAYS enforces osr + soxr + dither.
    let mut ln_only = base_config(TargetFormat::Flac);
    ln_only.loudnorm = Some(LoudnormConfig::one_pass());
    let ln_planned = plan_conversion(&p16, &ln_only, caps).unwrap();
    assert!(!ln_planned.plan.two_pass_loudnorm);
    assert_eq!(
        ln_planned.plan.filter_chain,
        vec![
            "loudnorm=I=-16:TP=-1.5:LRA=11",
            "aresample=osr=44100:osf=s16:resampler=soxr:precision=20:dither_method=triangular_hp",
        ]
    );

    // Trim silence alone inserts leading float promotion and 16-bit dither.
    let mut trim_only = base_config(TargetFormat::Wav);
    trim_only.trim_silence = Some(crate::contracts::SilenceTrimConfig {
        threshold_db: -42.5,
        duration_secs: 0.75,
    });
    let trim_planned = plan_conversion(&p16, &trim_only, caps).unwrap();
    assert_eq!(
        trim_planned.plan.filter_chain,
        vec![
            "aformat=sample_fmts=dblp",
            "silenceremove=start_periods=1:start_duration=0:start_threshold=-42.5dB:stop_periods=-1:stop_duration=0.75s:stop_threshold=-42.5dB:detection=rms",
            "aresample=osf=s16:dither_method=triangular_hp",
        ]
    );
    assert!(trim_planned.warnings.is_empty());
}

#[test]
fn highpass_phase_overshoot_warning_and_validation_policy() {
    let caps = PlannerCapabilities::default();
    let p16 = sample_probe("pcm_s16le", false, 44_100, 2, Some(SampleFormat::Int(16)));
    let p24 = sample_probe("pcm_s24le", false, 96_000, 2, Some(SampleFormat::Int(24)));

    // Integer 16-bit and 24-bit without loudnorm -> explicit phase overshoot warning.
    for (probe, fmt) in [(&p16, TargetFormat::Flac), (&p24, TargetFormat::Alac)] {
        let mut cfg = base_config(fmt);
        cfg.highpass_hz = Some(80.0);
        let res = plan_conversion(probe, &cfg, caps).unwrap();
        assert!(
            res.warnings.iter().any(|w| w.contains("phase overshoot")),
            "expected overshoot warning for {:?}, got {:?}",
            fmt,
            res.warnings
        );
    }

    // WAV 32f without loudnorm -> NO overshoot warning.
    let mut wav32f = base_config(TargetFormat::Wav);
    wav32f.bit_depth = BitDepthMode::Float32;
    wav32f.highpass_hz = Some(80.0);
    let res_32f = plan_conversion(&p24, &wav32f, caps).unwrap();
    assert!(res_32f.warnings.is_empty());

    // Integer with loudnorm -> NO overshoot warning.
    let mut hp_ln = base_config(TargetFormat::Flac);
    hp_ln.highpass_hz = Some(80.0);
    hp_ln.loudnorm = Some(LoudnormConfig::one_pass());
    let res_hp_ln = plan_conversion(&p24, &hp_ln, caps).unwrap();
    assert!(res_hp_ln.warnings.is_empty());

    // High-pass >= Nyquist rejected cleanly.
    let p8k = sample_probe("pcm_s16le", false, 8_000, 1, Some(SampleFormat::Int(16)));
    let mut bad_nyq = base_config(TargetFormat::Wav);
    bad_nyq.highpass_hz = Some(4_000.0);
    assert!(matches!(
        plan_conversion(&p8k, &bad_nyq, caps),
        Err(PlanError::UnsupportedCombination { reason }) if reason.contains("Nyquist")
    ));

    // Out-of-range DSP values rejected in resolve_job_config.
    for bad_cfg in [
        JobConfig {
            highpass_hz: Some(0.0),
            ..JobConfig::default()
        },
        JobConfig {
            highpass_hz: Some(f64::NAN),
            ..JobConfig::default()
        },
        JobConfig {
            trim_silence: Some(crate::contracts::SilenceTrimConfig {
                threshold_db: 5.0,
                duration_secs: 0.5,
            }),
            ..JobConfig::default()
        },
        JobConfig {
            trim_silence: Some(crate::contracts::SilenceTrimConfig {
                threshold_db: -50.0,
                duration_secs: 0.0,
            }),
            ..JobConfig::default()
        },
        JobConfig {
            loudnorm: Some(LoudnormConfig {
                mode: LoudnormMode::OnePass,
                target_lufs: -2.0,
                target_tp: -1.5,
                target_lra: 11.0,
            }),
            ..JobConfig::default()
        },
        JobConfig {
            loudnorm: Some(LoudnormConfig {
                mode: LoudnormMode::TwoPassLinear,
                target_lufs: -16.0,
                target_tp: 1.0,
                target_lra: 11.0,
            }),
            ..JobConfig::default()
        },
    ] {
        assert!(
            validate_job_config(&bad_cfg).is_err(),
            "expected invalid DSP config to fail: {bad_cfg:?}"
        );
    }
}

#[test]
fn loudnorm_enforces_24bit_soxr_28_and_swr_fallback_warning() {
    let p24 = sample_probe("pcm_s24le", false, 96_000, 2, Some(SampleFormat::Int(24)));
    let mut cfg = base_config(TargetFormat::Flac);
    cfg.loudnorm = Some(LoudnormConfig::two_pass_linear());

    // With libsoxr: 24-bit lossless gets precision=28, osr=96000 (unchanged source rate!),
    // and FLAC-Subset `-frame_size 8192` to prevent FFmpeg `invalid block size` on < 3s clips.
    let with_soxr = plan_conversion(&p24, &cfg, PlannerCapabilities::default()).unwrap();
    assert_eq!(
        with_soxr.plan.filter_chain,
        vec![
            "loudnorm=I=-16:TP=-1.5:LRA=11",
            "aresample=osr=96000:osf=s32:resampler=soxr:precision=28",
        ]
    );
    assert!(
        with_soxr
            .plan
            .codec_args
            .windows(2)
            .any(|w| w == ["-frame_size", "8192"])
    );
    assert!(with_soxr.warnings.is_empty());

    let p48 = sample_probe("pcm_s16le", false, 48_000, 2, Some(SampleFormat::Int(16)));
    let flac_48 = plan_conversion(&p48, &cfg, PlannerCapabilities::default()).unwrap();
    assert!(
        flac_48
            .plan
            .codec_args
            .windows(2)
            .any(|w| w == ["-frame_size", "4608"])
    );

    // Without libsoxr: still enforces osr=96000 and emits swr fallback warning.
    let no_soxr = plan_conversion(
        &p24,
        &cfg,
        PlannerCapabilities {
            has_libsoxr: false,
            has_libfdk_aac: false,
            ..PlannerCapabilities::default()
        },
    )
    .unwrap();
    assert_eq!(
        no_soxr.plan.filter_chain,
        vec![
            "loudnorm=I=-16:TP=-1.5:LRA=11",
            "aresample=osr=96000:osf=s32",
        ]
    );
    assert!(no_soxr.warnings.iter().any(|w| w.contains("libsoxr")));
}

#[test]
fn user_facing_validation_errors_avoid_debug_formatting() {
    let mut opus_bad_rate = base_config(TargetFormat::Opus);
    opus_bad_rate.sample_rate = Some(44_100);
    let rate_err = validate_job_config(&opus_bad_rate).unwrap_err().to_string();
    assert!(
        rate_err.contains("not supported by opus; valid rates: 8, 12, 16, 24, 48 kHz"),
        "unexpected opus rate error: {rate_err}"
    );
    assert!(!rate_err.contains("Opus") && !rate_err.contains("[8000"));

    let mut aac_bad_rate = base_config(TargetFormat::Aac);
    aac_bad_rate.sample_rate = Some(50_000);
    let aac_err = validate_job_config(&aac_bad_rate).unwrap_err().to_string();
    assert!(
        aac_err.contains(
            "not supported by aac; valid rates: 7.35, 8, 11.025, 12, 16, 22.05, 24, 32, 44.1, 48, 64, 88.2, 96 kHz"
        ),
        "unexpected aac rate error: {aac_err}"
    );

    let mut flac_bitrate = base_config(TargetFormat::Flac);
    flac_bitrate.bitrate_kbps = Some(192);
    let br_err = validate_job_config(&flac_bitrate).unwrap_err().to_string();
    assert!(br_err.contains("lossless format flac"), "got: {br_err}");
    assert!(!br_err.contains("Flac"));

    let mut flac_32f = base_config(TargetFormat::Flac);
    flac_32f.bit_depth = BitDepthMode::Float32;
    let f32_err = validate_job_config(&flac_32f).unwrap_err().to_string();
    assert!(
        f32_err.contains("only supported on wav, not flac"),
        "got: {f32_err}"
    );
    assert!(!f32_err.contains("Flac"));

    let mut mp3_bits = base_config(TargetFormat::Mp3);
    mp3_bits.bit_depth = BitDepthMode::Bits24;
    let bits_err = validate_job_config(&mp3_bits).unwrap_err().to_string();
    assert!(bits_err.contains("not mp3"), "got: {bits_err}");
    assert!(!bits_err.contains("Mp3"));

    let mut opus_comp = base_config(TargetFormat::Opus);
    opus_comp.compression = Some(5);
    let comp_err = validate_job_config(&opus_comp).unwrap_err().to_string();
    assert!(
        comp_err.contains("only supported on flac and alac, not opus"),
        "got: {comp_err}"
    );
    assert!(!comp_err.contains("Opus"));

    let mut probe_with_bmp = sample_probe("flac", false, 48_000, 2, Some(SampleFormat::Int(16)));
    probe_with_bmp.cover_art = Some(crate::contracts::CoverArtInfo {
        stream_index: Some(1),
        codec: Some("bmp".to_string()),
    });
    let cover_plan = plan_conversion(
        &probe_with_bmp,
        &base_config(TargetFormat::Mp3),
        PlannerCapabilities::default(),
    )
    .unwrap();
    assert!(
        cover_plan
            .warnings
            .iter()
            .any(|w| w.contains("incompatible with mp3") && !w.contains("Mp3")),
        "unexpected cover warnings: {:?}",
        cover_plan.warnings
    );
}

#[test]
fn decision_notes_cover_bit_depth_resampling_dithering_dsp_and_cover() {
    use crate::contracts::{CoverArtInfo, DecisionCategory, LoudnormConfig, SilenceTrimConfig};

    fn note_for(
        notes: &[crate::contracts::DecisionNote],
        cat: DecisionCategory,
    ) -> &crate::contracts::DecisionNote {
        notes
            .iter()
            .find(|n| n.category == cat)
            .unwrap_or_else(|| panic!("missing DecisionNote for {cat:?} in {notes:?}"))
    }

    // 1. 16-bit lossless -> FLAC with same rate & no DSP: 16-bit auto, keep rate, no dither.
    let wav16 = sample_probe("pcm_s16le", false, 44_100, 2, Some(SampleFormat::Int(16)));
    let res16 = plan_conversion(
        &wav16,
        &base_config(TargetFormat::Flac),
        PlannerCapabilities::default(),
    )
    .unwrap();
    assert_eq!(
        note_for(&res16.decision_notes, DecisionCategory::BitDepth).decision,
        "16-bit (auto)"
    );
    assert!(
        note_for(&res16.decision_notes, DecisionCategory::Resampling)
            .decision
            .contains("keep 44.1 kHz")
    );
    assert_eq!(
        note_for(&res16.decision_notes, DecisionCategory::Dithering).decision,
        "none"
    );
    assert!(
        note_for(&res16.decision_notes, DecisionCategory::Encoder)
            .decision
            .contains("flac (c=8)")
    );

    // 2. 32f 96 kHz -> 48 kHz FLAC with mjpeg cover: 24-bit auto, soxr precision=28, no dither, preserve cover.
    let mut wav32f = sample_probe("pcm_f32le", false, 96_000, 2, Some(SampleFormat::Float(32)));
    wav32f.cover_art = Some(CoverArtInfo {
        stream_index: Some(1),
        codec: Some("mjpeg".to_string()),
    });
    let mut cfg_flac48 = base_config(TargetFormat::Flac);
    cfg_flac48.sample_rate = Some(48_000);
    let res24 = plan_conversion(&wav32f, &cfg_flac48, PlannerCapabilities::default()).unwrap();
    assert_eq!(
        note_for(&res24.decision_notes, DecisionCategory::BitDepth).decision,
        "24-bit (auto)"
    );
    assert!(
        note_for(&res24.decision_notes, DecisionCategory::Resampling)
            .decision
            .contains("libsoxr (precision=28)")
    );
    assert_eq!(
        note_for(&res24.decision_notes, DecisionCategory::Dithering).decision,
        "none"
    );
    assert_eq!(
        note_for(&res24.decision_notes, DecisionCategory::CoverArt).decision,
        "preserve (stream 0:1)"
    );

    // 3. 16-bit 44.1 kHz -> 16-bit FLAC with loudnorm + highpass + trim + mono, without libsoxr:
    //    dithering triangular_hp, native swr fallback, loudnorm 192 kHz resampling, FLAC frame_size, DSP note.
    let mut cfg_dsp = base_config(TargetFormat::Flac);
    cfg_dsp.channels = ChannelMode::Mono;
    cfg_dsp.highpass_hz = Some(80.0);
    cfg_dsp.trim_silence = Some(SilenceTrimConfig::default());
    cfg_dsp.loudnorm = Some(LoudnormConfig::two_pass_linear());
    let no_soxr = PlannerCapabilities {
        has_libsoxr: false,
        ..PlannerCapabilities::default()
    };
    let res_dsp = plan_conversion(&wav16, &cfg_dsp, no_soxr).unwrap();
    assert_eq!(
        note_for(&res_dsp.decision_notes, DecisionCategory::Dithering).decision,
        "triangular_hp"
    );
    assert!(
        note_for(&res_dsp.decision_notes, DecisionCategory::Resampling)
            .decision
            .contains("native swr")
    );
    assert!(
        note_for(&res_dsp.decision_notes, DecisionCategory::Resampling)
            .reason
            .contains("192 kHz")
    );
    assert_eq!(
        note_for(&res_dsp.decision_notes, DecisionCategory::Channels).decision,
        "mono (downmix)"
    );
    assert!(
        note_for(&res_dsp.decision_notes, DecisionCategory::Dsp)
            .decision
            .contains("loudnorm 2-pass linear")
    );
    assert!(
        note_for(&res_dsp.decision_notes, DecisionCategory::Encoder)
            .reason
            .contains("-frame_size 4608")
    );

    // 4. Opus auto-resample from 44.1 kHz -> 48 kHz + multichannel mapping_family + cover strip.
    let mut surround = sample_probe("flac", false, 44_100, 6, Some(SampleFormat::Int(24)));
    surround.channel_layout = Some("5.1(side)".to_string());
    surround.cover_art = Some(CoverArtInfo {
        stream_index: Some(1),
        codec: Some("png".to_string()),
    });
    let res_opus = plan_conversion(
        &surround,
        &base_config(TargetFormat::Opus),
        PlannerCapabilities::default(),
    )
    .unwrap();
    assert!(
        note_for(&res_opus.decision_notes, DecisionCategory::Resampling)
            .reason
            .contains("auto-selected 48 kHz")
    );
    assert!(
        note_for(&res_opus.decision_notes, DecisionCategory::Encoder)
            .reason
            .contains("-mapping_family 255")
    );
    assert_eq!(
        note_for(&res_opus.decision_notes, DecisionCategory::CoverArt).decision,
        "strip (-vn)"
    );
    assert!(
        note_for(&res_opus.decision_notes, DecisionCategory::CoverArt)
            .reason
            .contains("does not support")
    );

    // 5. AAC encoder selection: libfdk_aac VBR 5 vs native aac fallback.
    let fdk_caps = PlannerCapabilities {
        has_libfdk_aac: true,
        ..PlannerCapabilities::default()
    };
    let res_fdk = plan_conversion(&wav16, &base_config(TargetFormat::Aac), fdk_caps).unwrap();
    assert!(
        note_for(&res_fdk.decision_notes, DecisionCategory::Encoder)
            .decision
            .contains("libfdk_aac (VBR 5")
    );
    let res_native = plan_conversion(
        &wav16,
        &base_config(TargetFormat::Aac),
        PlannerCapabilities::default(),
    )
    .unwrap();
    assert!(
        note_for(&res_native.decision_notes, DecisionCategory::Encoder)
            .decision
            .contains("aac (320 kbps")
    );
}
