//! Property-based tests for pure audio header parsers (`probe_native`, `scan_mp4_faststart`)
//! and `parse_ffprobe_json` in `ffbach-core`.

use std::io::Cursor;

use ffbach_core::{
    ProbeSource, SampleFormat, parse_ffprobe_json, probe_native, scan_mp4_faststart,
};
use proptest::prelude::*;
use serde_json::json;

const CASES: u32 = 128;

fn build_riff_wav(
    format_tag: u16,
    bits_per_sample: u16,
    sample_rate: u32,
    channels: u16,
    data_frames: u32,
) -> Vec<u8> {
    let block_align = channels * (bits_per_sample / 8);
    let byte_rate = sample_rate * u32::from(block_align);
    let data_bytes = data_frames * u32::from(block_align);
    let riff_size = 4u32 + (8 + 16) + (8 + data_bytes);

    let mut buf = Vec::with_capacity((riff_size + 8) as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");

    // fmt chunk (16 bytes)
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&format_tag.to_le_bytes());
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());

    // data chunk
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    buf.resize(buf.len() + data_bytes as usize, 0);
    buf
}

fn push_mp4_box(buf: &mut Vec<u8>, box_type: &[u8; 4], payload: &[u8], use_size64: bool) {
    if use_size64 {
        let total = 16u64 + payload.len() as u64;
        buf.extend_from_slice(&1u32.to_be_bytes());
        buf.extend_from_slice(box_type);
        buf.extend_from_slice(&total.to_be_bytes());
    } else {
        let total = 8u32 + payload.len() as u32;
        buf.extend_from_slice(&total.to_be_bytes());
        buf.extend_from_slice(box_type);
    }
    buf.extend_from_slice(payload);
}

fn extension_hint_strategy() -> impl Strategy<Value = Option<String>> {
    prop_oneof![
        Just(None),
        prop::sample::select(vec![
            "wav", "flac", "mp3", "m4a", "mp4", "ogg", "opus", "mkv", "webm", "wma", "aac", "WAV",
            ".mp4", "",
        ])
        .prop_map(|s| Some(s.to_string())),
        "[a-zA-Z0-9.]{0,8}".prop_map(Some),
    ]
}

fn mp4_box_fuzz_strategy() -> impl Strategy<Value = Vec<u8>> {
    prop::collection::vec(
        (
            prop_oneof![
                Just(0u32),
                Just(1u32),
                Just(4u32),
                Just(8u32),
                Just(16u32),
                Just(u32::MAX),
                any::<u32>(),
            ],
            prop_oneof![
                Just(*b"ftyp"),
                Just(*b"moov"),
                Just(*b"mdat"),
                Just(*b"free"),
                Just(*b"trak"),
                any::<[u8; 4]>(),
            ],
            prop::collection::vec(any::<u8>(), 0..=24),
        ),
        0..=16,
    )
    .prop_map(|boxes| {
        let mut out = Vec::new();
        for (size, kind, body) in boxes {
            out.extend_from_slice(&size.to_be_bytes());
            out.extend_from_slice(&kind);
            out.extend_from_slice(&body);
        }
        out
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    #[test]
    fn probe_native_never_panics_on_arbitrary_bytes(
        bytes in prop::collection::vec(any::<u8>(), 0..=512),
        hint in extension_hint_strategy(),
    ) {
        let mut cursor = Cursor::new(&bytes);
        if let Ok(probe) = probe_native(&mut cursor, hint.as_deref()) {
            prop_assert!(probe.sample_rate > 0);
            prop_assert!(probe.channels > 0);
            prop_assert_eq!(probe.probe_source, ProbeSource::Native);
            prop_assert_eq!(probe.file_size_bytes, bytes.len() as u64);
        }
    }

    #[test]
    fn probe_native_riff_wave_fuzz_and_valid_roundtrip(
        is_rf64 in any::<bool>(),
        raw_size in any::<u32>(),
        tail in prop::collection::vec(any::<u8>(), 0..=256),
        (format_tag, bits, expected_fmt) in prop::sample::select(vec![
            (0x0001u16, 16u16, SampleFormat::Int(16)),
            (0x0001u16, 24u16, SampleFormat::Int(24)),
            (0x0001u16, 32u16, SampleFormat::Int(32)),
            (0x0003u16, 32u16, SampleFormat::Float(32)),
            (0x0003u16, 64u16, SampleFormat::Float(64)),
        ]),
        sample_rate in prop::sample::select(vec![
            8_000u32, 16_000, 22_050, 44_100, 48_000, 88_200, 96_000, 192_000,
        ]),
        channels in 1u16..=8u16,
        data_frames in 0u32..=64u32,
    ) {
        // Part A: malformed/truncated RIFF/RF64 WAVE never panics.
        let mut malformed = Vec::with_capacity(12 + tail.len());
        malformed.extend_from_slice(if is_rf64 { b"RF64" } else { b"RIFF" });
        malformed.extend_from_slice(&raw_size.to_le_bytes());
        malformed.extend_from_slice(b"WAVE");
        malformed.extend_from_slice(&tail);

        let mut malformed_cursor = Cursor::new(&malformed);
        if let Ok(probe) = probe_native(&mut malformed_cursor, Some("wav")) {
            prop_assert!(probe.sample_rate > 0);
            prop_assert!(probe.channels > 0);
            prop_assert_eq!(probe.probe_source, ProbeSource::Native);
        }

        // Part B: valid RIFF WAVE header round-trips exact technical parameters.
        let valid_wav = build_riff_wav(format_tag, bits, sample_rate, channels, data_frames);
        let mut valid_cursor = Cursor::new(&valid_wav);
        let probe = probe_native(&mut valid_cursor, Some("wav"))
            .expect("valid synthetic WAV must parse natively");

        prop_assert_eq!(probe.container, "wav");
        prop_assert!(!probe.is_lossy);
        prop_assert_eq!(probe.sample_rate, sample_rate);
        prop_assert_eq!(probe.channels, channels);
        prop_assert_eq!(probe.sample_format, Some(expected_fmt));
        prop_assert_eq!(probe.file_size_bytes, valid_wav.len() as u64);
        prop_assert_eq!(probe.mp4_faststart, None);
        prop_assert_eq!(probe.probe_source, ProbeSource::Native);
    }

    #[test]
    fn scan_mp4_faststart_respects_box_order_and_never_panics(
        raw in prop::collection::vec(any::<u8>(), 0..=512),
        fuzzed_boxes in mp4_box_fuzz_strategy(),
        moov_first in any::<bool>(),
        include_moov in any::<bool>(),
        include_mdat in any::<bool>(),
        use_size64_moov in any::<bool>(),
        use_size64_mdat in any::<bool>(),
        pad_before in 0usize..=16usize,
        pad_between in 0usize..=16usize,
    ) {
        // Part A: arbitrary bytes and malformed box headers never panic or hang.
        let _ = scan_mp4_faststart(&mut Cursor::new(&raw));
        let _ = scan_mp4_faststart(&mut Cursor::new(&fuzzed_boxes));
        let _ = probe_native(&mut Cursor::new(&fuzzed_boxes), Some("m4a"));

        // Part B: valid top-level box ordering determines mp4_faststart deterministically.
        let mut mp4 = Vec::new();
        push_mp4_box(&mut mp4, b"ftyp", b"M4A \0\0\0\0M4A isom", false);
        if pad_before > 0 {
            push_mp4_box(&mut mp4, b"free", &vec![0u8; pad_before], false);
        }

        let first_is_moov = moov_first;
        if first_is_moov {
            if include_moov {
                push_mp4_box(&mut mp4, b"moov", &[0u8; 8], use_size64_moov);
            }
            if pad_between > 0 {
                push_mp4_box(&mut mp4, b"free", &vec![0u8; pad_between], false);
            }
            if include_mdat {
                push_mp4_box(&mut mp4, b"mdat", &[0u8; 8], use_size64_mdat);
            }
        } else {
            if include_mdat {
                push_mp4_box(&mut mp4, b"mdat", &[0u8; 8], use_size64_mdat);
            }
            if pad_between > 0 {
                push_mp4_box(&mut mp4, b"free", &vec![0u8; pad_between], false);
            }
            if include_moov {
                push_mp4_box(&mut mp4, b"moov", &[0u8; 8], use_size64_moov);
            }
        }

        let expected = match (include_moov, include_mdat) {
            (true, true) => Some(moov_first),
            _ => None,
        };
        prop_assert_eq!(scan_mp4_faststart(&mut Cursor::new(&mp4)), expected);
    }

    #[test]
    fn parse_ffprobe_json_never_panics_and_preserves_invariants(
        raw_text in any::<String>(),
        codec in prop::sample::select(vec!["flac", "pcm_s24le", "mp3", "aac", "opus", "alac"]),
        sample_rate in prop::sample::select(vec![8_000u32, 16_000, 44_100, 48_000, 96_000]),
        channels in 1u16..=8u16,
        has_cover in any::<bool>(),
        has_real_video in any::<bool>(),
        file_size in 1u64..=10_000_000u64,
    ) {
        // Part A: arbitrary strings never panic.
        if let Ok(probe) = parse_ffprobe_json(&raw_text) {
            prop_assert!(probe.sample_rate > 0);
            prop_assert!(probe.channels > 0);
            prop_assert_eq!(probe.probe_source, ProbeSource::FfprobeFallback);
        }

        // Part B: valid synthetic ffprobe JSON preserves key invariants.
        let mut streams = vec![json!({
            "index": 0,
            "codec_name": codec,
            "codec_type": "audio",
            "sample_fmt": "s32",
            "sample_rate": sample_rate.to_string(),
            "channels": channels,
            "bits_per_raw_sample": "24",
            "duration": "1.250000",
        })];

        let mut next_idx = 1u32;
        if has_cover {
            streams.push(json!({
                "index": next_idx,
                "codec_name": "mjpeg",
                "codec_type": "video",
                "disposition": { "attached_pic": 1 },
            }));
            next_idx += 1;
        }
        if has_real_video {
            streams.push(json!({
                "index": next_idx,
                "codec_name": "h264",
                "codec_type": "video",
                "disposition": { "attached_pic": 0 },
            }));
        }

        let payload = json!({
            "streams": streams,
            "format": {
                "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
                "duration": "1.250000",
                "size": file_size.to_string(),
                "bit_rate": "320000",
            }
        });

        let probe = parse_ffprobe_json(&payload.to_string())
            .expect("valid synthetic ffprobe JSON must parse");
        prop_assert_eq!(probe.codec, codec);
        prop_assert_eq!(probe.sample_rate, sample_rate);
        prop_assert_eq!(probe.channels, channels);
        prop_assert_eq!(probe.has_video_track, has_real_video);
        prop_assert_eq!(probe.cover_art.is_some(), has_cover);
        prop_assert_eq!(probe.file_size_bytes, file_size);
        prop_assert_eq!(probe.mp4_faststart, None);
        prop_assert_eq!(probe.probe_source, ProbeSource::FfprobeFallback);
    }
}
