//! Pure RIFF / RF64 WAV `fmt ` micro-parser over `Read + Seek`.
//!
//! Explicitly distinguishes `WAVE_FORMAT_PCM` (`0x0001`), `WAVE_FORMAT_IEEE_FLOAT` (`0x0003`),
//! and `WAVE_FORMAT_EXTENSIBLE` (`0xFFFE` via SubFormat GUID + `wValidBitsPerSample` +
//! `dwChannelMask`) without relying on external processes.

use std::io::{Read, Seek, SeekFrom};

use crate::contracts::SampleFormat;
use crate::probe::ProbeParseError;

const WAVE_FORMAT_PCM: u16 = 0x0001;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// `KSDATAFORMAT_SUBTYPE_PCM` (`00000001-0000-0010-8000-00aa00389b71`).
const SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT` (`00000003-0000-0010-8000-00aa00389b71`).
const SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Maximum number of chunks scanned before aborting a malformed RIFF container.
const MAX_RIFF_CHUNKS: usize = 4_096;

/// Parsed technical metadata from a RIFF/RF64 WAVE container.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RiffWavInfo {
    pub codec: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub channel_layout: Option<String>,
    pub sample_format: SampleFormat,
    pub bitrate_bps: Option<u64>,
    pub duration_secs: Option<f64>,
}

#[derive(Debug, Clone)]
struct FmtChunk {
    codec: String,
    sample_rate: u32,
    channels: u16,
    channel_layout: Option<String>,
    sample_format: SampleFormat,
    byte_rate: u32,
    block_align: u16,
    bits_per_sample: u16,
}

/// Parses a RIFF or RF64 WAVE stream from `reader`.
pub(crate) fn parse_riff_wav<R: Read + Seek>(
    reader: &mut R,
    file_size_bytes: u64,
) -> Result<RiffWavInfo, ProbeParseError> {
    if file_size_bytes < 12 {
        return Err(ProbeParseError::InvalidHeader {
            reason: "RIFF/WAV file is shorter than 12-byte header".to_string(),
        });
    }

    reader
        .seek(SeekFrom::Start(0))
        .map_err(ProbeParseError::from_io)?;

    let mut header = [0u8; 12];
    reader
        .read_exact(&mut header)
        .map_err(ProbeParseError::from_io)?;

    let is_rf64 = match &header[0..4] {
        b"RIFF" => false,
        b"RF64" => true,
        _ => {
            return Err(ProbeParseError::InvalidHeader {
                reason: "missing RIFF/RF64 signature".to_string(),
            });
        }
    };

    if &header[8..12] != b"WAVE" {
        return Err(ProbeParseError::UnsupportedFormat {
            reason: "RIFF container is not WAVE".to_string(),
        });
    }

    let mut offset: u64 = 12;
    let mut ds64_data_size: Option<u64> = None;
    let mut fmt_info: Option<FmtChunk> = None;
    let mut data_size: Option<u64> = None;

    for _ in 0..MAX_RIFF_CHUNKS {
        if offset.saturating_add(8) > file_size_bytes {
            break;
        }

        reader
            .seek(SeekFrom::Start(offset))
            .map_err(ProbeParseError::from_io)?;

        let mut chunk_hdr = [0u8; 8];
        if reader.read_exact(&mut chunk_hdr).is_err() {
            break;
        }

        let chunk_id = [chunk_hdr[0], chunk_hdr[1], chunk_hdr[2], chunk_hdr[3]];
        let raw_size = u32::from_le_bytes([chunk_hdr[4], chunk_hdr[5], chunk_hdr[6], chunk_hdr[7]]);

        let actual_size = if is_rf64 && chunk_id == *b"data" && raw_size == u32::MAX {
            ds64_data_size.ok_or_else(|| ProbeParseError::InvalidHeader {
                reason: "RF64 data chunk has 0xFFFFFFFF size without ds64 chunk".to_string(),
            })?
        } else {
            u64::from(raw_size)
        };

        let payload_start = offset + 8;
        let payload_end = payload_start.checked_add(actual_size).ok_or_else(|| {
            ProbeParseError::InvalidHeader {
                reason: "RIFF chunk size overflow".to_string(),
            }
        })?;

        match &chunk_id {
            b"ds64" => {
                if actual_size < 28 || payload_end > file_size_bytes {
                    return Err(ProbeParseError::InvalidHeader {
                        reason: "truncated RF64 ds64 chunk".to_string(),
                    });
                }
                let mut ds64_buf = [0u8; 28];
                reader
                    .read_exact(&mut ds64_buf)
                    .map_err(ProbeParseError::from_io)?;
                ds64_data_size = Some(u64::from_le_bytes([
                    ds64_buf[8],
                    ds64_buf[9],
                    ds64_buf[10],
                    ds64_buf[11],
                    ds64_buf[12],
                    ds64_buf[13],
                    ds64_buf[14],
                    ds64_buf[15],
                ]));
            }
            b"fmt " => {
                if actual_size < 16 || payload_end > file_size_bytes {
                    return Err(ProbeParseError::InvalidHeader {
                        reason: "truncated WAV fmt chunk".to_string(),
                    });
                }
                // Read up to 40 bytes (enough for full WAVE_FORMAT_EXTENSIBLE).
                let to_read = usize::try_from(actual_size.min(40)).unwrap_or(40);
                let mut fmt_buf = vec![0u8; to_read];
                reader
                    .read_exact(&mut fmt_buf)
                    .map_err(ProbeParseError::from_io)?;
                fmt_info = Some(parse_fmt_chunk(&fmt_buf)?);
            }
            b"data" => {
                // Clamp data size to remaining file size for streaming/incomplete headers.
                let available = file_size_bytes.saturating_sub(payload_start);
                data_size = Some(actual_size.min(available));
            }
            _ => {}
        }

        if fmt_info.is_some() && data_size.is_some() {
            break;
        }

        let padded_size = actual_size.checked_add(actual_size & 1).ok_or_else(|| {
            ProbeParseError::InvalidHeader {
                reason: "RIFF chunk padding overflow".to_string(),
            }
        })?;
        offset = payload_start.checked_add(padded_size).ok_or_else(|| {
            ProbeParseError::InvalidHeader {
                reason: "RIFF chunk offset overflow".to_string(),
            }
        })?;
    }

    let fmt = fmt_info.ok_or_else(|| ProbeParseError::InvalidHeader {
        reason: "WAV file missing fmt chunk".to_string(),
    })?;

    let duration_secs = data_size.and_then(|bytes| {
        if fmt.block_align > 0 && fmt.sample_rate > 0 {
            let frames = bytes as f64 / f64::from(fmt.block_align);
            Some(frames / f64::from(fmt.sample_rate))
        } else if fmt.byte_rate > 0 {
            Some(bytes as f64 / f64::from(fmt.byte_rate))
        } else {
            None
        }
    });

    let bitrate_bps = if fmt.byte_rate > 0 {
        Some(u64::from(fmt.byte_rate) * 8)
    } else if fmt.bits_per_sample > 0 {
        Some(u64::from(fmt.sample_rate) * u64::from(fmt.channels) * u64::from(fmt.bits_per_sample))
    } else {
        None
    };

    Ok(RiffWavInfo {
        codec: fmt.codec,
        sample_rate: fmt.sample_rate,
        channels: fmt.channels,
        channel_layout: fmt.channel_layout,
        sample_format: fmt.sample_format,
        bitrate_bps,
        duration_secs,
    })
}

fn parse_fmt_chunk(buf: &[u8]) -> Result<FmtChunk, ProbeParseError> {
    if buf.len() < 16 {
        return Err(ProbeParseError::InvalidHeader {
            reason: "WAV fmt chunk shorter than 16 bytes".to_string(),
        });
    }

    let format_tag = u16::from_le_bytes([buf[0], buf[1]]);
    let channels = u16::from_le_bytes([buf[2], buf[3]]);
    let sample_rate = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let byte_rate = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
    let block_align = u16::from_le_bytes([buf[12], buf[13]]);
    let bits_per_sample = u16::from_le_bytes([buf[14], buf[15]]);

    if sample_rate == 0 || channels == 0 {
        return Err(ProbeParseError::InvalidHeader {
            reason: format!(
                "invalid WAV fmt parameters: sample_rate={sample_rate}, channels={channels}"
            ),
        });
    }

    let (is_float, valid_bits, channel_mask) = match format_tag {
        WAVE_FORMAT_PCM => (false, bits_per_sample, None),
        WAVE_FORMAT_IEEE_FLOAT => (true, bits_per_sample, None),
        WAVE_FORMAT_EXTENSIBLE => {
            if buf.len() < 40 {
                return Err(ProbeParseError::InvalidHeader {
                    reason: "WAVE_FORMAT_EXTENSIBLE fmt chunk shorter than 40 bytes".to_string(),
                });
            }
            let cb_size = u16::from_le_bytes([buf[16], buf[17]]);
            if cb_size < 22 {
                return Err(ProbeParseError::InvalidHeader {
                    reason: format!("WAVE_FORMAT_EXTENSIBLE cbSize too small: {cb_size}"),
                });
            }
            let valid_bits = u16::from_le_bytes([buf[18], buf[19]]);
            let mask = u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]);
            let subformat = &buf[24..40];

            let is_float = if subformat == SUBTYPE_PCM {
                false
            } else if subformat == SUBTYPE_IEEE_FLOAT {
                true
            } else {
                return Err(ProbeParseError::UnsupportedFormat {
                    reason: "unsupported WAVE_FORMAT_EXTENSIBLE SubFormat GUID".to_string(),
                });
            };

            if valid_bits > bits_per_sample {
                return Err(ProbeParseError::InvalidHeader {
                    reason: format!(
                        "WAVE_FORMAT_EXTENSIBLE wValidBitsPerSample ({valid_bits}) exceeds container wBitsPerSample ({bits_per_sample})"
                    ),
                });
            }

            let effective = if valid_bits > 0 {
                valid_bits
            } else {
                bits_per_sample
            };
            (is_float, effective, Some(mask))
        }
        other => {
            return Err(ProbeParseError::UnsupportedFormat {
                reason: format!("unsupported WAV wFormatTag 0x{other:04X}"),
            });
        }
    };

    // Container wire codec is determined by `wBitsPerSample` (the on-disk sample slot width),
    // while `sample_format` reflects effective valid precision (`wValidBitsPerSample` for
    // extensible PCM such as 24-in-32). Separating them keeps native probing aligned with
    // `ffprobe` and prevents false WAV Stream Copy when container packing differs from target
    // bit depth.
    let codec = match (is_float, bits_per_sample) {
        (true, 32) => "pcm_f32le",
        (true, 64) => "pcm_f64le",
        (false, 8) => "pcm_u8",
        (false, 16) => "pcm_s16le",
        (false, 24) => "pcm_s24le",
        (false, 32) => "pcm_s32le",
        _ => {
            return Err(ProbeParseError::UnsupportedFormat {
                reason: format!(
                    "unsupported WAV container sample width (float={is_float}, bits={bits_per_sample})"
                ),
            });
        }
    };

    let sample_format = if is_float {
        if valid_bits != bits_per_sample {
            return Err(ProbeParseError::UnsupportedFormat {
                reason: format!(
                    "unsupported IEEE float WAV valid bit depth ({valid_bits} in {bits_per_sample}-bit container)"
                ),
            });
        }
        match valid_bits {
            32 => SampleFormat::Float(32),
            64 => SampleFormat::Float(64),
            _ => unreachable!("float container width validated above"),
        }
    } else {
        let bits_u8 = u8::try_from(valid_bits).map_err(|_| ProbeParseError::UnsupportedFormat {
            reason: format!("unsupported WAV valid bit depth: {valid_bits}"),
        })?;
        SampleFormat::Int(bits_u8)
    };

    let channel_layout = channel_mask
        .and_then(channel_layout_from_wav_mask)
        .or_else(|| default_channel_layout(channels))
        .map(ToOwned::to_owned);

    Ok(FmtChunk {
        codec: codec.to_string(),
        sample_rate,
        channels,
        channel_layout,
        sample_format,
        byte_rate,
        block_align,
        bits_per_sample,
    })
}

pub(crate) fn channel_layout_from_wav_mask(mask: u32) -> Option<&'static str> {
    match mask {
        0 => None,
        0x0004 => Some("mono"),
        0x0003 => Some("stereo"),
        0x0007 => Some("3.0"),
        0x0033 => Some("quad"),
        0x0037 => Some("5.0"),
        0x0607 => Some("5.0(side)"),
        0x003F => Some("5.1"),
        0x060F => Some("5.1(side)"),
        0x070F => Some("6.1"),
        0x013F => Some("6.1(back)"),
        0x063F => Some("7.1"),
        _ => None,
    }
}

pub(crate) fn default_channel_layout(channels: u16) -> Option<&'static str> {
    match channels {
        1 => Some("mono"),
        2 => Some("stereo"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn build_wav_bytes(
        riff_tag: &[u8; 4],
        ds64_chunk: Option<&[u8]>,
        fmt_payload: &[u8],
        data_size_header: u32,
        data_payload: &[u8],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(riff_tag);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(b"WAVE");

        if let Some(ds64) = ds64_chunk {
            out.extend_from_slice(b"ds64");
            out.extend_from_slice(&(ds64.len() as u32).to_le_bytes());
            out.extend_from_slice(ds64);
            if ds64.len() % 2 == 1 {
                out.push(0);
            }
        }

        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&(fmt_payload.len() as u32).to_le_bytes());
        out.extend_from_slice(fmt_payload);
        if fmt_payload.len() % 2 == 1 {
            out.push(0);
        }

        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_size_header.to_le_bytes());
        out.extend_from_slice(data_payload);

        let riff_size = if riff_tag == b"RF64" {
            u32::MAX
        } else {
            (out.len() - 8) as u32
        };
        out[4..8].copy_from_slice(&riff_size.to_le_bytes());
        out
    }

    fn fmt_basic(tag: u16, channels: u16, sample_rate: u32, bits_per_sample: u16) -> Vec<u8> {
        let block_align = channels * (bits_per_sample / 8);
        let byte_rate = sample_rate * u32::from(block_align);
        let mut buf = Vec::with_capacity(16);
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&bits_per_sample.to_le_bytes());
        buf
    }

    fn fmt_extensible(
        channels: u16,
        sample_rate: u32,
        container_bits: u16,
        valid_bits: u16,
        channel_mask: u32,
        subtype: &[u8; 16],
    ) -> Vec<u8> {
        let mut buf = fmt_basic(
            WAVE_FORMAT_EXTENSIBLE,
            channels,
            sample_rate,
            container_bits,
        );
        buf.extend_from_slice(&22u16.to_le_bytes());
        buf.extend_from_slice(&valid_bits.to_le_bytes());
        buf.extend_from_slice(&channel_mask.to_le_bytes());
        buf.extend_from_slice(subtype);
        buf
    }

    #[test]
    fn riff_parses_pcm_16_24_ieee_float_and_extensible() {
        // 1. PCM 16-bit 44.1 kHz stereo (1 second = 176,400 bytes)
        let pcm16_data = vec![0u8; 44_100 * 4];
        let wav16 = build_wav_bytes(
            b"RIFF",
            None,
            &fmt_basic(WAVE_FORMAT_PCM, 2, 44_100, 16),
            pcm16_data.len() as u32,
            &pcm16_data,
        );
        let info16 = parse_riff_wav(&mut Cursor::new(&wav16), wav16.len() as u64).unwrap();
        assert_eq!(info16.codec, "pcm_s16le");
        assert_eq!(info16.sample_format, SampleFormat::Int(16));
        assert_eq!(info16.sample_rate, 44_100);
        assert_eq!(info16.channels, 2);
        assert_eq!(info16.channel_layout.as_deref(), Some("stereo"));
        assert_eq!(info16.bitrate_bps, Some(1_411_200));
        assert!((info16.duration_secs.unwrap() - 1.0).abs() < 1e-6);

        // 2. IEEE Float 32-bit 48 kHz stereo (0.5 second)
        let f32_data = vec![0u8; 24_000 * 8];
        let wav32f = build_wav_bytes(
            b"RIFF",
            None,
            &fmt_basic(WAVE_FORMAT_IEEE_FLOAT, 2, 48_000, 32),
            f32_data.len() as u32,
            &f32_data,
        );
        let info32f = parse_riff_wav(&mut Cursor::new(&wav32f), wav32f.len() as u64).unwrap();
        assert_eq!(info32f.codec, "pcm_f32le");
        assert_eq!(info32f.sample_format, SampleFormat::Float(32));
        assert!((info32f.duration_secs.unwrap() - 0.5).abs() < 1e-6);

        // 3. WAVE_FORMAT_EXTENSIBLE 24-bit 5.1 (mask 0x3F) + RF64 ds64
        let ext_data = vec![0u8; 48_000 * 6 * 3];
        let mut ds64 = [0u8; 28];
        ds64[8..16].copy_from_slice(&(ext_data.len() as u64).to_le_bytes());
        let wav_ext = build_wav_bytes(
            b"RF64",
            Some(&ds64),
            &fmt_extensible(6, 48_000, 24, 24, 0x003F, &SUBTYPE_PCM),
            u32::MAX,
            &ext_data,
        );
        let info_ext = parse_riff_wav(&mut Cursor::new(&wav_ext), wav_ext.len() as u64).unwrap();
        assert_eq!(info_ext.codec, "pcm_s24le");
        assert_eq!(info_ext.sample_format, SampleFormat::Int(24));
        assert_eq!(info_ext.channels, 6);
        assert_eq!(info_ext.channel_layout.as_deref(), Some("5.1"));
        assert!((info_ext.duration_secs.unwrap() - 1.0).abs() < 1e-6);

        // 4. WAVE_FORMAT_EXTENSIBLE IEEE Float 32-bit
        let wav_ext_f32 = build_wav_bytes(
            b"RIFF",
            None,
            &fmt_extensible(2, 96_000, 32, 32, 0x0003, &SUBTYPE_IEEE_FLOAT),
            16,
            &[0u8; 16],
        );
        let info_ext_f32 =
            parse_riff_wav(&mut Cursor::new(&wav_ext_f32), wav_ext_f32.len() as u64).unwrap();
        assert_eq!(info_ext_f32.codec, "pcm_f32le");
        assert_eq!(info_ext_f32.sample_format, SampleFormat::Float(32));

        // 5. Non-PCM wFormatTag (e.g., ADPCM 0x0002) returns UnsupportedFormat for fallback
        let wav_adpcm = build_wav_bytes(
            b"RIFF",
            None,
            &fmt_basic(0x0002, 2, 44_100, 4),
            8,
            &[0u8; 8],
        );
        let err = parse_riff_wav(&mut Cursor::new(&wav_adpcm), wav_adpcm.len() as u64).unwrap_err();
        assert!(matches!(err, ProbeParseError::UnsupportedFormat { .. }));
    }

    #[test]
    fn riff_extensible_24_in_32_separates_container_codec_and_sample_format() {
        // 1. 24-in-32 WAVE_FORMAT_EXTENSIBLE PCM -> container codec pcm_s32le, valid Int(24)
        let data_32 = vec![0u8; 48_000 * 2 * 4];
        let wav_24_in_32 = build_wav_bytes(
            b"RIFF",
            None,
            &fmt_extensible(2, 48_000, 32, 24, 0x0003, &SUBTYPE_PCM),
            data_32.len() as u32,
            &data_32,
        );
        let info =
            parse_riff_wav(&mut Cursor::new(&wav_24_in_32), wav_24_in_32.len() as u64).unwrap();
        assert_eq!(info.codec, "pcm_s32le");
        assert_eq!(info.sample_format, SampleFormat::Int(24));
        assert_eq!(info.channels, 2);
        assert_eq!(info.channel_layout.as_deref(), Some("stereo"));
        assert!((info.duration_secs.unwrap() - 1.0).abs() < 1e-6);

        // 2. 20-in-24 WAVE_FORMAT_EXTENSIBLE PCM -> container codec pcm_s24le, valid Int(20)
        let wav_20_in_24 = build_wav_bytes(
            b"RIFF",
            None,
            &fmt_extensible(2, 48_000, 24, 20, 0x0003, &SUBTYPE_PCM),
            24,
            &[0u8; 24],
        );
        let info20 =
            parse_riff_wav(&mut Cursor::new(&wav_20_in_24), wav_20_in_24.len() as u64).unwrap();
        assert_eq!(info20.codec, "pcm_s24le");
        assert_eq!(info20.sample_format, SampleFormat::Int(20));

        // 3. 16-in-24 WAVE_FORMAT_EXTENSIBLE PCM -> container codec pcm_s24le, valid Int(16)
        let wav_16_in_24 = build_wav_bytes(
            b"RIFF",
            None,
            &fmt_extensible(2, 44_100, 24, 16, 0x0003, &SUBTYPE_PCM),
            24,
            &[0u8; 24],
        );
        let info16 =
            parse_riff_wav(&mut Cursor::new(&wav_16_in_24), wav_16_in_24.len() as u64).unwrap();
        assert_eq!(info16.codec, "pcm_s24le");
        assert_eq!(info16.sample_format, SampleFormat::Int(16));

        // 4. Invalid wValidBitsPerSample > wBitsPerSample returns InvalidHeader
        let wav_invalid = build_wav_bytes(
            b"RIFF",
            None,
            &fmt_extensible(2, 48_000, 24, 32, 0x0003, &SUBTYPE_PCM),
            24,
            &[0u8; 24],
        );
        let err =
            parse_riff_wav(&mut Cursor::new(&wav_invalid), wav_invalid.len() as u64).unwrap_err();
        assert!(matches!(err, ProbeParseError::InvalidHeader { .. }));

        // 5. 6.1 and 6.1(back) channel masks
        assert_eq!(channel_layout_from_wav_mask(0x070F), Some("6.1"));
        assert_eq!(channel_layout_from_wav_mask(0x013F), Some("6.1(back)"));
    }
}
