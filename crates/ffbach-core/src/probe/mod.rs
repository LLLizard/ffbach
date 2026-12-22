//! Pure audio header probing (`lofty` + RIFF `fmt ` + MP4 box scanner over `Read + Seek`)
//! and pure `ffprobe` JSON decoding.
//!
//! All native parsers accept generic `impl Read + Seek` readers (never `&Path` alone) to stay
//! compatible with Android SAF `FileDescriptor` backends and deterministic unit tests.

mod ffprobe;
mod mp4;
mod riff;

use std::io::{Read, Seek, SeekFrom};

use lofty::config::{ParseOptions, ParsingMode};
use lofty::file::{AudioFile, FileType, TaggedFileExt};
use lofty::flac::FlacFile;
use lofty::mp4::{Mp4Codec, Mp4File};
use lofty::ogg::OggPictureStorage;
use lofty::picture::{MimeType, Picture};
use lofty::probe::Probe;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::contracts::{AudioProbe, CoverArtInfo, ProbeSource, SampleFormat};
use crate::probe::mp4::scan_mp4_boxes;
use crate::probe::riff::{channel_layout_from_wav_mask, default_channel_layout, parse_riff_wav};

pub use ffprobe::parse_ffprobe_json;

/// EBML magic bytes identifying Matroska (`.mkv`/`.mka`) and WebM containers.
const EBML_MAGIC: [u8; 4] = [0x1A, 0x45, 0xDF, 0xA3];

/// ASF Header Object GUID identifying `.wma` / `.asf` containers.
const ASF_HEADER_GUID: [u8; 16] = [
    0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11, 0xA6, 0xD9, 0x00, 0xAA, 0x00, 0x62, 0xCE, 0x6C,
];

/// Extensions routed directly to `ffprobe` fallback rather than native probing.
const FALLBACK_EXTENSIONS: &[&str] = &[
    "mkv", "mka", "webm", "wma", "asf", "avi", "ts", "m2ts", "vob", "aac", "ac3", "eac3", "dts",
    "amr", "flv", "mov",
];

/// Errors produced by pure header or `ffprobe` JSON parsers in `ffbach-core`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[non_exhaustive]
pub enum ProbeParseError {
    #[error("I/O error while reading stream: {message}")]
    Io { message: String },
    #[error("unsupported format for native probing: {reason}")]
    UnsupportedFormat { reason: String },
    #[error("incomplete metadata from native parser: {reason}")]
    IncompleteMetadata { reason: String },
    #[error("invalid or corrupt container header: {reason}")]
    InvalidHeader { reason: String },
    #[error("invalid ffprobe JSON payload: {message}")]
    InvalidFfprobeJson { message: String },
    #[error("no audio stream found in media container")]
    NoAudioStream,
}

impl ProbeParseError {
    pub(crate) fn from_io(err: std::io::Error) -> Self {
        Self::Io {
            message: err.to_string(),
        }
    }
}

/// Inspects an audio stream natively using RIFF `fmt `, ISO BMFF/MP4 box scanning, and `lofty`.
///
/// Accepts any `Read + Seek` stream (never `&Path` alone). `extension_hint` is an optional
/// lowercase or mixed-case file extension (without leading dot, e.g. `"flac"`, `"mkv"`) used
/// only as a fast hint to route exotic containers directly to `ffprobe` fallback.
pub fn probe_native<R: Read + Seek>(
    reader: &mut R,
    extension_hint: Option<&str>,
) -> Result<AudioProbe, ProbeParseError> {
    if let Some(ext) = extension_hint {
        let lower = ext.trim_start_matches('.').to_ascii_lowercase();
        if FALLBACK_EXTENSIONS.contains(&lower.as_str()) {
            return Err(ProbeParseError::UnsupportedFormat {
                reason: format!("extension '.{lower}' requires ffprobe fallback"),
            });
        }
    }

    let file_size_bytes = reader
        .seek(SeekFrom::End(0))
        .map_err(ProbeParseError::from_io)?;
    if file_size_bytes == 0 {
        return Err(ProbeParseError::InvalidHeader {
            reason: "input stream is empty".to_string(),
        });
    }

    reader
        .seek(SeekFrom::Start(0))
        .map_err(ProbeParseError::from_io)?;
    let mut sniff = [0u8; 16];
    let sniff_len = read_prefix(reader, &mut sniff)?;

    // Fast-reject exotic containers by magic bytes even when extension_hint is None.
    if sniff_len >= 4 && sniff[0..4] == EBML_MAGIC {
        return Err(ProbeParseError::UnsupportedFormat {
            reason: "EBML (Matroska/WebM) container requires ffprobe fallback".to_string(),
        });
    }
    if sniff_len >= 16 && sniff == ASF_HEADER_GUID {
        return Err(ProbeParseError::UnsupportedFormat {
            reason: "ASF/WMA container requires ffprobe fallback".to_string(),
        });
    }
    if sniff_len >= 12 && &sniff[0..4] == b"RIFF" && &sniff[8..12] == b"AVI " {
        return Err(ProbeParseError::UnsupportedFormat {
            reason: "AVI container requires ffprobe fallback".to_string(),
        });
    }
    // Raw ADTS AAC sync word: 12-bit 0xFFF sync + layer bits == 00 ((byte1 & 0xF6) == 0xF0).
    if sniff_len >= 2 && sniff[0] == 0xFF && (sniff[1] & 0xF6) == 0xF0 {
        return Err(ProbeParseError::UnsupportedFormat {
            reason: "raw ADTS AAC stream requires ffprobe fallback".to_string(),
        });
    }

    // 1. RIFF / RF64 WAVE (authoritative fmt micro-parser)
    if sniff_len >= 12
        && (&sniff[0..4] == b"RIFF" || &sniff[0..4] == b"RF64")
        && &sniff[8..12] == b"WAVE"
    {
        return probe_riff_wav(reader, file_size_bytes);
    }

    // 2. ISO BMFF / MP4 / M4A (box scanner + lofty Mp4File)
    if sniff_len >= 8 && &sniff[4..8] == b"ftyp" {
        return probe_mp4(reader, file_size_bytes);
    }

    // 3. Native FLAC stream (direct FlacFile preserves FLAC PICTURE metadata blocks)
    if sniff_len >= 4 && &sniff[0..4] == b"fLaC" {
        return probe_flac(reader, file_size_bytes);
    }

    // 4. General lofty probing (MP3/MPEG, Opus, Vorbis, AIFF, WavPack, APE, Speex, ID3-prefixed FLAC)
    probe_generic_lofty(reader, file_size_bytes)
}

/// Scans an MP4 stream solely for `mp4_faststart` (`moov` before `mdat`).
///
/// Useful when `AudioProber` falls back to `ffprobe` on an MP4/M4A container and wants to
/// preserve the `mp4_faststart` flag that `ffprobe` JSON does not expose.
pub fn scan_mp4_faststart<R: Read + Seek>(reader: &mut R) -> Option<bool> {
    let file_size_bytes = reader.seek(SeekFrom::End(0)).ok()?;
    scan_mp4_boxes(reader, file_size_bytes)
        .ok()
        .and_then(|scan| scan.mp4_faststart())
}

fn probe_riff_wav<R: Read + Seek>(
    reader: &mut R,
    file_size_bytes: u64,
) -> Result<AudioProbe, ProbeParseError> {
    let wav = parse_riff_wav(reader, file_size_bytes)?;

    // Best-effort cover art detection (ID3 chunk inside WAV, if present).
    let cover_art = (|| {
        reader.seek(SeekFrom::Start(0)).ok()?;
        let tagged = Probe::with_file_type(&mut *reader, FileType::Wav)
            .options(relaxed_parse_options())
            .read()
            .ok()?;
        extract_cover_from_tags(tagged.tags(), None)
    })();

    Ok(AudioProbe {
        codec: wav.codec,
        is_lossy: false,
        container: "wav".to_string(),
        sample_rate: wav.sample_rate,
        channels: wav.channels,
        channel_layout: wav.channel_layout,
        sample_format: Some(wav.sample_format),
        bitrate_bps: wav.bitrate_bps,
        duration_secs: wav.duration_secs,
        file_size_bytes,
        has_video_track: false,
        cover_art,
        mp4_faststart: None,
        probe_source: ProbeSource::Native,
    })
}

fn probe_mp4<R: Read + Seek>(
    reader: &mut R,
    file_size_bytes: u64,
) -> Result<AudioProbe, ProbeParseError> {
    let box_scan = scan_mp4_boxes(reader, file_size_bytes)?;
    if !box_scan.has_audio_track {
        return Err(ProbeParseError::NoAudioStream);
    }

    reader
        .seek(SeekFrom::Start(0))
        .map_err(ProbeParseError::from_io)?;
    let mp4 = Mp4File::read_from(reader, relaxed_parse_options()).map_err(|err| {
        ProbeParseError::InvalidHeader {
            reason: format!("lofty MP4 parse failed: {err}"),
        }
    })?;

    let props = mp4.properties();
    let (codec, is_lossy) = match props.codec() {
        Mp4Codec::AAC => ("aac", true),
        Mp4Codec::ALAC => ("alac", false),
        Mp4Codec::FLAC => ("flac", false),
        Mp4Codec::MP3 => ("mp3", true),
        other => {
            return Err(ProbeParseError::UnsupportedFormat {
                reason: format!("unsupported MP4 audio codec: {other:?}"),
            });
        }
    };

    // `lofty` 0.22 exposes AAC/ALAC/FLAC/MP3 in `Mp4Codec`; Opus-in-MP4 falls back to `ffprobe`.
    let sample_rate = props.sample_rate();

    let channels = u16::from(props.channels());
    if sample_rate == 0 || channels == 0 {
        return Err(ProbeParseError::IncompleteMetadata {
            reason: format!(
                "MP4 missing audio parameters (sample_rate={sample_rate}, channels={channels})"
            ),
        });
    }

    let sample_format = if is_lossy {
        None
    } else {
        props.bit_depth().filter(|&b| b > 0).map(SampleFormat::Int)
    };

    if !is_lossy && sample_format.is_none() {
        return Err(ProbeParseError::IncompleteMetadata {
            reason: format!("lossless MP4 ({codec}) missing bit depth"),
        });
    }

    let bitrate_bps = nonzero_kbps_to_bps(props.audio_bitrate())
        .or_else(|| nonzero_kbps_to_bps(props.overall_bitrate()));
    let duration_secs = duration_to_option(props.duration());
    let cover_stream_index = box_scan.simple_cover_stream_index();
    let cover_art = mp4.ilst().and_then(|ilst| {
        ilst.pictures()?
            .find_map(|pic| cover_from_picture(pic, cover_stream_index))
    });

    Ok(AudioProbe {
        codec: codec.to_string(),
        is_lossy,
        container: "mp4".to_string(),
        sample_rate,
        channels,
        channel_layout: default_channel_layout(channels).map(ToOwned::to_owned),
        sample_format,
        bitrate_bps,
        duration_secs,
        file_size_bytes,
        has_video_track: box_scan.has_video_track,
        cover_art,
        mp4_faststart: box_scan.mp4_faststart(),
        probe_source: ProbeSource::Native,
    })
}

fn probe_flac<R: Read + Seek>(
    reader: &mut R,
    file_size_bytes: u64,
) -> Result<AudioProbe, ProbeParseError> {
    reader
        .seek(SeekFrom::Start(0))
        .map_err(ProbeParseError::from_io)?;
    let flac = FlacFile::read_from(reader, relaxed_parse_options()).map_err(|err| {
        ProbeParseError::InvalidHeader {
            reason: format!("lofty FLAC parse failed: {err}"),
        }
    })?;

    let props = flac.properties();
    let sample_rate = props.sample_rate();
    let channels = u16::from(props.channels());
    let bit_depth = props.bit_depth();

    if sample_rate == 0 || channels == 0 || bit_depth == 0 {
        return Err(ProbeParseError::IncompleteMetadata {
            reason: format!(
                "FLAC missing STREAMINFO parameters (sample_rate={sample_rate}, channels={channels}, bit_depth={bit_depth})"
            ),
        });
    }

    let cover_art = flac
        .pictures()
        .iter()
        .find_map(|(pic, _)| cover_from_picture(pic, Some(1)))
        .or_else(|| {
            flac.vorbis_comments().and_then(|vc| {
                vc.pictures()
                    .iter()
                    .find_map(|(pic, _)| cover_from_picture(pic, Some(1)))
            })
        });

    let explicit_mask = flac
        .vorbis_comments()
        .and_then(|vc| vc.get("WAVEFORMATEXTENSIBLE_CHANNEL_MASK"))
        .and_then(parse_channel_mask)
        .filter(|&mask| mask != 0);
    let channel_layout = match explicit_mask {
        Some(mask) => channel_layout_from_wav_mask(mask),
        None => flac_default_channel_layout(channels),
    }
    .map(ToOwned::to_owned);

    let bitrate_bps = nonzero_kbps_to_bps(props.audio_bitrate())
        .or_else(|| nonzero_kbps_to_bps(props.overall_bitrate()));
    let duration_secs = duration_to_option(props.duration());

    Ok(AudioProbe {
        codec: "flac".to_string(),
        is_lossy: false,
        container: "flac".to_string(),
        sample_rate,
        channels,
        channel_layout,
        sample_format: Some(SampleFormat::Int(bit_depth)),
        bitrate_bps,
        duration_secs,
        file_size_bytes,
        has_video_track: false,
        cover_art,
        mp4_faststart: None,
        probe_source: ProbeSource::Native,
    })
}

fn probe_generic_lofty<R: Read + Seek>(
    reader: &mut R,
    file_size_bytes: u64,
) -> Result<AudioProbe, ProbeParseError> {
    reader
        .seek(SeekFrom::Start(0))
        .map_err(ProbeParseError::from_io)?;

    let probe = Probe::new(&mut *reader)
        .options(relaxed_parse_options())
        .guess_file_type()
        .map_err(ProbeParseError::from_io)?;

    let file_type = probe
        .file_type()
        .ok_or_else(|| ProbeParseError::UnsupportedFormat {
            reason: "could not identify audio container natively".to_string(),
        })?;

    match file_type {
        FileType::Wav => return probe_riff_wav(reader, file_size_bytes),
        FileType::Mp4 => return probe_mp4(reader, file_size_bytes),
        FileType::Flac => return probe_flac(reader, file_size_bytes),
        FileType::Aac | FileType::Mpc => {
            return Err(ProbeParseError::UnsupportedFormat {
                reason: format!("{file_type:?} requires ffprobe fallback"),
            });
        }
        _ => {}
    }

    let tagged = probe.read().map_err(|err| ProbeParseError::InvalidHeader {
        reason: format!("lofty parse failed for {file_type:?}: {err}"),
    })?;

    let props = tagged.properties();
    let channels = props.channels().map(u16::from).unwrap_or(0);
    let bit_depth = props.bit_depth().filter(|&b| b > 0);

    let (codec, container, is_lossy, sample_rate) = match file_type {
        FileType::Mpeg => (
            "mp3".to_string(),
            "mp3".to_string(),
            true,
            props.sample_rate().unwrap_or(0),
        ),
        FileType::Opus => (
            "opus".to_string(),
            "ogg".to_string(),
            true,
            // RFC 7845 Opus always decodes at 48 kHz regardless of OpusHead input_sample_rate.
            48_000,
        ),
        FileType::Vorbis => (
            "vorbis".to_string(),
            "ogg".to_string(),
            true,
            props.sample_rate().unwrap_or(0),
        ),
        FileType::Speex => (
            "speex".to_string(),
            "ogg".to_string(),
            true,
            props.sample_rate().unwrap_or(0),
        ),
        FileType::Aiff => {
            let pcm_codec = match bit_depth {
                Some(8) => "pcm_s8",
                Some(16) => "pcm_s16be",
                Some(24) => "pcm_s24be",
                Some(32) => "pcm_s32be",
                _ => {
                    return Err(ProbeParseError::UnsupportedFormat {
                        reason: format!("unsupported AIFF bit depth: {bit_depth:?}"),
                    });
                }
            };
            (
                pcm_codec.to_string(),
                "aiff".to_string(),
                false,
                props.sample_rate().unwrap_or(0),
            )
        }
        FileType::WavPack => (
            "wavpack".to_string(),
            "wv".to_string(),
            false,
            props.sample_rate().unwrap_or(0),
        ),
        FileType::Ape => (
            "ape".to_string(),
            "ape".to_string(),
            false,
            props.sample_rate().unwrap_or(0),
        ),
        other => {
            return Err(ProbeParseError::UnsupportedFormat {
                reason: format!("unsupported lofty FileType: {other:?}"),
            });
        }
    };

    if sample_rate == 0 || channels == 0 {
        return Err(ProbeParseError::IncompleteMetadata {
            reason: format!(
                "{file_type:?} missing audio parameters (sample_rate={sample_rate}, channels={channels})"
            ),
        });
    }

    let sample_format = if is_lossy {
        None
    } else {
        bit_depth.map(SampleFormat::Int)
    };

    let bitrate_bps = props
        .audio_bitrate()
        .and_then(nonzero_kbps_to_bps)
        .or_else(|| props.overall_bitrate().and_then(nonzero_kbps_to_bps));

    let duration_secs = duration_to_option(props.duration());
    let cover_stream_index = matches!(file_type, FileType::Mpeg).then_some(1);
    let cover_art = extract_cover_from_tags(tagged.tags(), cover_stream_index);

    Ok(AudioProbe {
        codec,
        is_lossy,
        container,
        sample_rate,
        channels,
        channel_layout: default_channel_layout(channels).map(ToOwned::to_owned),
        sample_format,
        bitrate_bps,
        duration_secs,
        file_size_bytes,
        has_video_track: false,
        cover_art,
        mp4_faststart: None,
        probe_source: ProbeSource::Native,
    })
}

fn relaxed_parse_options() -> ParseOptions {
    ParseOptions::new().parsing_mode(ParsingMode::Relaxed)
}

fn read_prefix<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<usize, ProbeParseError> {
    let mut total = 0;
    while total < buf.len() {
        match reader.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(ProbeParseError::from_io(err)),
        }
    }
    Ok(total)
}

fn nonzero_kbps_to_bps(kbps: u32) -> Option<u64> {
    if kbps == 0 {
        None
    } else {
        Some(u64::from(kbps) * 1_000)
    }
}

fn duration_to_option(duration: std::time::Duration) -> Option<f64> {
    if duration.is_zero() {
        None
    } else {
        Some(duration.as_secs_f64())
    }
}

fn parse_channel_mask(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u32::from_str_radix(hex, 16).ok()
    } else {
        trimmed.parse::<u32>().ok()
    }
}

fn flac_default_channel_layout(channels: u16) -> Option<&'static str> {
    // RFC 9639 standard FLAC channel assignments for 1..=8 channels.
    match channels {
        1 => Some("mono"),
        2 => Some("stereo"),
        3 => Some("3.0"),
        4 => Some("quad"),
        5 => Some("5.0"),
        6 => Some("5.1"),
        7 => Some("6.1"),
        8 => Some("7.1"),
        _ => None,
    }
}

fn extract_cover_from_tags(
    tags: &[lofty::tag::Tag],
    stream_index: Option<u32>,
) -> Option<CoverArtInfo> {
    for tag in tags {
        if let Some(cover) = extract_cover_from_pictures(tag.pictures(), stream_index) {
            return Some(cover);
        }
    }
    None
}

fn extract_cover_from_pictures(
    pictures: &[Picture],
    stream_index: Option<u32>,
) -> Option<CoverArtInfo> {
    pictures
        .iter()
        .find_map(|pic| cover_from_picture(pic, stream_index))
}

fn cover_from_picture(picture: &Picture, stream_index: Option<u32>) -> Option<CoverArtInfo> {
    let data = picture.data();
    if data.is_empty() {
        return None;
    }

    let codec = match picture.mime_type() {
        Some(MimeType::Jpeg) => Some("mjpeg".to_string()),
        Some(MimeType::Png) => Some("png".to_string()),
        Some(MimeType::Bmp) => Some("bmp".to_string()),
        Some(MimeType::Gif) => Some("gif".to_string()),
        Some(MimeType::Tiff) => Some("tiff".to_string()),
        Some(MimeType::Unknown(other)) => {
            let trimmed = other.trim();
            if trimmed == "-->" {
                // ID3v2 external URL reference frame rather than an embedded image stream.
                return None;
            }
            normalize_mime_to_codec(trimmed)
                .map(ToOwned::to_owned)
                .or_else(|| sniff_image_codec(data).map(ToOwned::to_owned))
                .or_else(|| {
                    let lower = trimmed.to_ascii_lowercase();
                    let stripped = lower.strip_prefix("image/").unwrap_or(&lower);
                    (!stripped.is_empty()).then(|| stripped.to_string())
                })
        }
        None => sniff_image_codec(data).map(ToOwned::to_owned),
        _ => sniff_image_codec(data).map(ToOwned::to_owned),
    };

    Some(CoverArtInfo {
        stream_index,
        codec,
    })
}

fn normalize_mime_to_codec(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "image/jpeg" | "image/jpg" | "jpeg" | "jpg" | "mjpeg" => Some("mjpeg"),
        "image/png" | "png" => Some("png"),
        "image/webp" | "webp" => Some("webp"),
        "image/bmp" | "image/x-bmp" | "image/x-ms-bmp" | "bmp" => Some("bmp"),
        "image/gif" | "gif" => Some("gif"),
        "image/tiff" | "tiff" => Some("tiff"),
        _ => None,
    }
}

fn sniff_image_codec(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("mjpeg")
    } else if data.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some("png")
    } else if data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        Some("webp")
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        Some("gif")
    } else if data.starts_with(b"BM") {
        Some("bmp")
    } else if data.starts_with(&[b'I', b'I', 0x2A, 0x00])
        || data.starts_with(&[b'M', b'M', 0x00, 0x2A])
    {
        Some("tiff")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use serde::de::DeserializeOwned;

    use super::*;

    fn assert_owned_serde<T: 'static + Clone + Send + Sync + Serialize + DeserializeOwned>() {}

    #[test]
    fn probe_parse_error_is_owned_serde() {
        assert_owned_serde::<ProbeParseError>();

        let err = ProbeParseError::UnsupportedFormat {
            reason: "mkv".to_string(),
        };
        let encoded = serde_json::to_string(&err).unwrap();
        let decoded: ProbeParseError = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, err);
    }

    #[test]
    fn native_rejects_exotic_magic_and_extensions() {
        // 1. EBML magic bytes (Matroska / WebM) without extension hint
        let ebml = [0x1A, 0x45, 0xDF, 0xA3, 0x9F, 0x42, 0x86, 0x81];
        assert!(matches!(
            probe_native(&mut Cursor::new(&ebml), None).unwrap_err(),
            ProbeParseError::UnsupportedFormat { .. }
        ));

        // 2. ASF GUID magic bytes (WMA) without extension hint
        assert!(matches!(
            probe_native(&mut Cursor::new(&ASF_HEADER_GUID), None).unwrap_err(),
            ProbeParseError::UnsupportedFormat { .. }
        ));

        // 3. Raw ADTS AAC header (sync 0xFFF, MPEG-4, layer 00) without extension hint
        let adts = [0xFF, 0xF1, 0x50, 0x80, 0x02, 0x1F, 0xFC];
        assert!(matches!(
            probe_native(&mut Cursor::new(&adts), None).unwrap_err(),
            ProbeParseError::UnsupportedFormat { .. }
        ));

        // 4. Exotic extension hint routes immediately to UnsupportedFormat
        let dummy = [0u8; 32];
        for ext in ["mkv", "webm", "wma", "aac", ".MKV"] {
            assert!(matches!(
                probe_native(&mut Cursor::new(&dummy), Some(ext)).unwrap_err(),
                ProbeParseError::UnsupportedFormat { .. }
            ));
        }

        // 5. Empty stream returns InvalidHeader
        assert!(matches!(
            probe_native(&mut Cursor::new(&[] as &[u8]), Some("wav")).unwrap_err(),
            ProbeParseError::InvalidHeader { .. }
        ));
    }

    #[test]
    fn cover_mime_normalization_and_magic_sniffing() {
        assert_eq!(normalize_mime_to_codec("image/jpeg"), Some("mjpeg"));
        assert_eq!(normalize_mime_to_codec("image/jpg"), Some("mjpeg"));
        assert_eq!(normalize_mime_to_codec("image/png"), Some("png"));
        assert_eq!(normalize_mime_to_codec("image/webp"), Some("webp"));
        assert_eq!(normalize_mime_to_codec("image/x-ms-bmp"), Some("bmp"));
        assert_eq!(normalize_mime_to_codec("image/gif"), Some("gif"));

        assert_eq!(sniff_image_codec(&[0xFF, 0xD8, 0xFF, 0xE0]), Some("mjpeg"));
        assert_eq!(
            sniff_image_codec(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]),
            Some("png")
        );
        assert_eq!(sniff_image_codec(b"RIFF\x10\x00\x00\x00WEBP"), Some("webp"));
        assert_eq!(sniff_image_codec(b"GIF89a\x01\x00"), Some("gif"));
        assert_eq!(sniff_image_codec(b"BM\x00\x00"), Some("bmp"));
        assert_eq!(sniff_image_codec(b"unknown"), None);

        assert_eq!(flac_default_channel_layout(6), Some("5.1"));
        assert_eq!(flac_default_channel_layout(4), Some("quad"));
        assert_eq!(parse_channel_mask("0x060F"), Some(0x060F));
        assert_eq!(parse_channel_mask("63"), Some(0x003F));
    }
}
