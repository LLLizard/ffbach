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
use lofty::file::{AudioFile, FileType, TaggedFile, TaggedFileExt};
use lofty::flac::FlacFile;
use lofty::iff::aiff::{AiffCompressionType, AiffFile};
use lofty::mp4::{Mp4Codec, Mp4File};
use lofty::mpeg::{Layer, MpegFile};
use lofty::ogg::OggPictureStorage;
use lofty::picture::{MimeType, Picture};
use lofty::probe::Probe;
use lofty::wavpack::WavPackFile;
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

/// WavPack block header flag indicating hybrid lossy compression.
const WV_FLAG_HYBRID_COMPRESSION: u32 = 0x0000_0008;

/// WavPack block header flag indicating 32-bit IEEE floating-point samples.
const WV_FLAG_FLOAT_DATA: u32 = 0x0000_0080;

/// WavPack block header flag indicating DSD audio.
const WV_FLAG_DSD: u32 = 0x8000_0000;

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
    let mp4_codec = *props.codec();
    let (codec, is_lossy) = match mp4_codec {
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

    // In ISO/IEC 14496-3 AudioSpecificConfig, `channelConfiguration` values >= 7 are layout enum
    // codes rather than channel counts (e.g. 7 -> 8ch, 11 -> 7ch, 12 -> 8ch 7.1, 14 -> 8ch),
    // which `lofty` 0.22 stores verbatim in `properties.channels()`. Fall back to `ffprobe` for
    // `channels >= 7` so both channel count and layout are exact.
    if mp4_codec == Mp4Codec::AAC && channels >= 7 {
        return Err(ProbeParseError::IncompleteMetadata {
            reason: format!(
                "MP4 AAC channels={channels} is an ISO/IEC 14496-3 channelConfiguration code in lofty; requires ffprobe fallback"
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
        channel_layout: mp4_default_channel_layout(mp4_codec, channels).map(ToOwned::to_owned),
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
        None => vorbis_default_channel_layout(channels),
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

fn probe_mpeg<R: Read + Seek>(
    reader: &mut R,
    file_size_bytes: u64,
) -> Result<AudioProbe, ProbeParseError> {
    reader
        .seek(SeekFrom::Start(0))
        .map_err(ProbeParseError::from_io)?;
    let mpeg = MpegFile::read_from(reader, relaxed_parse_options()).map_err(|err| {
        ProbeParseError::InvalidHeader {
            reason: format!("lofty MPEG parse failed: {err}"),
        }
    })?;

    let props = *mpeg.properties();
    let sample_rate = props.sample_rate();
    let channels = u16::from(props.channels());
    if sample_rate == 0 || channels == 0 {
        return Err(ProbeParseError::IncompleteMetadata {
            reason: format!(
                "MPEG missing audio parameters (sample_rate={sample_rate}, channels={channels})"
            ),
        });
    }

    let codec = match props.layer() {
        Layer::Layer1 => "mp1",
        Layer::Layer2 => "mp2",
        Layer::Layer3 => "mp3",
    };

    let bitrate_bps = nonzero_kbps_to_bps(props.audio_bitrate())
        .or_else(|| nonzero_kbps_to_bps(props.overall_bitrate()));
    let duration_secs = duration_to_option(props.duration());
    let tagged: TaggedFile = mpeg.into();
    let cover_art = extract_cover_from_tags(tagged.tags(), Some(1));

    Ok(AudioProbe {
        codec: codec.to_string(),
        is_lossy: true,
        container: "mp3".to_string(),
        sample_rate,
        channels,
        channel_layout: default_channel_layout(channels).map(ToOwned::to_owned),
        sample_format: None,
        bitrate_bps,
        duration_secs,
        file_size_bytes,
        has_video_track: false,
        cover_art,
        mp4_faststart: None,
        probe_source: ProbeSource::Native,
    })
}

fn probe_aiff<R: Read + Seek>(
    reader: &mut R,
    file_size_bytes: u64,
) -> Result<AudioProbe, ProbeParseError> {
    reader
        .seek(SeekFrom::Start(0))
        .map_err(ProbeParseError::from_io)?;
    let aiff = AiffFile::read_from(reader, relaxed_parse_options()).map_err(|err| {
        ProbeParseError::InvalidHeader {
            reason: format!("lofty AIFF parse failed: {err}"),
        }
    })?;

    let props = aiff.properties().clone();
    let sample_rate = props.sample_rate();
    let channels = props.channels();
    if sample_rate == 0 || channels == 0 {
        return Err(ProbeParseError::IncompleteMetadata {
            reason: format!(
                "AIFF missing audio parameters (sample_rate={sample_rate}, channels={channels})"
            ),
        });
    }

    // Multichannel AIFF stores channel layouts in an optional Apple CoreAudio `CHAN` chunk
    // (often `5.1(side)` or custom 8ch layouts that `libopus -mapping_family 1` rejects), which
    // `lofty` does not parse. Fall back to `ffprobe` for `>2ch` AIFF to read exact layouts.
    if channels > 2 {
        return Err(ProbeParseError::IncompleteMetadata {
            reason: format!(
                "multichannel AIFF ({channels}ch) requires ffprobe fallback for CoreAudio CHAN layout"
            ),
        });
    }

    let sample_size = props.sample_size();
    let (codec, sample_format) = match props.compression_type() {
        None | Some(AiffCompressionType::None) => match sample_size {
            8 => ("pcm_s8", SampleFormat::Int(8)),
            16 => ("pcm_s16be", SampleFormat::Int(16)),
            24 => ("pcm_s24be", SampleFormat::Int(24)),
            32 => ("pcm_s32be", SampleFormat::Int(32)),
            other => {
                return Err(ProbeParseError::UnsupportedFormat {
                    reason: format!("unsupported AIFF PCM bit depth: {other}"),
                });
            }
        },
        Some(AiffCompressionType::sowt) => match sample_size {
            8 => ("pcm_s8", SampleFormat::Int(8)),
            16 => ("pcm_s16le", SampleFormat::Int(16)),
            24 => ("pcm_s24le", SampleFormat::Int(24)),
            32 => ("pcm_s32le", SampleFormat::Int(32)),
            other => {
                return Err(ProbeParseError::UnsupportedFormat {
                    reason: format!("unsupported AIFF-C sowt bit depth: {other}"),
                });
            }
        },
        Some(AiffCompressionType::fl32 | AiffCompressionType::FL32) => {
            ("pcm_f32be", SampleFormat::Float(32))
        }
        Some(AiffCompressionType::fl64) => ("pcm_f64be", SampleFormat::Float(64)),
        Some(other) => {
            return Err(ProbeParseError::UnsupportedFormat {
                reason: format!("AIFF-C compression '{other:?}' requires ffprobe fallback"),
            });
        }
    };

    let bitrate_bps = nonzero_kbps_to_bps(props.audio_bitrate())
        .or_else(|| nonzero_kbps_to_bps(props.overall_bitrate()));
    let duration_secs = duration_to_option(props.duration());
    let tagged: TaggedFile = aiff.into();
    let cover_art = extract_cover_from_tags(tagged.tags(), None);

    Ok(AudioProbe {
        codec: codec.to_string(),
        is_lossy: false,
        container: "aiff".to_string(),
        sample_rate,
        channels,
        channel_layout: default_channel_layout(channels).map(ToOwned::to_owned),
        sample_format: Some(sample_format),
        bitrate_bps,
        duration_secs,
        file_size_bytes,
        has_video_track: false,
        cover_art,
        mp4_faststart: None,
        probe_source: ProbeSource::Native,
    })
}

fn probe_wavpack<R: Read + Seek>(
    reader: &mut R,
    file_size_bytes: u64,
) -> Result<AudioProbe, ProbeParseError> {
    let header_flags = peek_wavpack_header_flags(reader)?;
    if header_flags.is_some_and(|flags| flags & WV_FLAG_DSD != 0) {
        return Err(ProbeParseError::UnsupportedFormat {
            reason: "DSD WavPack stream requires ffprobe fallback".to_string(),
        });
    }

    reader
        .seek(SeekFrom::Start(0))
        .map_err(ProbeParseError::from_io)?;
    let wv = WavPackFile::read_from(reader, relaxed_parse_options()).map_err(|err| {
        ProbeParseError::InvalidHeader {
            reason: format!("lofty WavPack parse failed: {err}"),
        }
    })?;

    let props = *wv.properties();
    let sample_rate = props.sample_rate();
    let channels = props.channels();
    if sample_rate == 0 || channels == 0 {
        return Err(ProbeParseError::IncompleteMetadata {
            reason: format!(
                "WavPack missing audio parameters (sample_rate={sample_rate}, channels={channels})"
            ),
        });
    }

    let is_hybrid_lossy = !props.is_lossless()
        || header_flags.is_some_and(|flags| flags & WV_FLAG_HYBRID_COMPRESSION != 0);
    let is_float = header_flags.is_some_and(|flags| flags & WV_FLAG_FLOAT_DATA != 0);

    let sample_format = if is_hybrid_lossy {
        None
    } else if is_float {
        Some(SampleFormat::Float(32))
    } else {
        let bit_depth = props.bit_depth();
        if bit_depth == 0 {
            return Err(ProbeParseError::IncompleteMetadata {
                reason: "lossless WavPack missing bit depth".to_string(),
            });
        }
        Some(SampleFormat::Int(bit_depth))
    };

    let mask_bits = props.channel_mask().bits();
    let channel_layout = if mask_bits != 0 {
        channel_layout_from_wav_mask(mask_bits)
    } else {
        wavpack_default_channel_layout(channels)
    }
    .map(ToOwned::to_owned);

    let bitrate_bps = nonzero_kbps_to_bps(props.audio_bitrate())
        .or_else(|| nonzero_kbps_to_bps(props.overall_bitrate()));
    let duration_secs = duration_to_option(props.duration());
    let tagged: TaggedFile = wv.into();
    let cover_art = extract_cover_from_tags(tagged.tags(), None);

    Ok(AudioProbe {
        codec: "wavpack".to_string(),
        is_lossy: is_hybrid_lossy,
        container: "wv".to_string(),
        sample_rate,
        channels,
        channel_layout,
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
        FileType::Mpeg => return probe_mpeg(reader, file_size_bytes),
        FileType::Aiff => return probe_aiff(reader, file_size_bytes),
        FileType::WavPack => return probe_wavpack(reader, file_size_bytes),
        FileType::Aac | FileType::Mpc => {
            return Err(ProbeParseError::UnsupportedFormat {
                reason: format!("{file_type:?} requires ffprobe fallback"),
            });
        }
        _ => {}
    }

    // Peek RFC 7845 `OpusHead` before invoking `lofty` so >8ch Opus streams (where `lofty` 0.22
    // panics on `ChannelMask::from_opus_channels`) fall back safely and `mapping_family == 255`
    // streams keep `channel_layout = None`.
    let opus_head = if file_type == FileType::Opus {
        let head = peek_opus_head(reader)?;
        if let Some((opus_ch, _)) = head
            && (opus_ch == 0 || opus_ch > 8)
        {
            return Err(ProbeParseError::UnsupportedFormat {
                reason: format!(
                    "Ogg Opus stream with {opus_ch} channels requires ffprobe fallback"
                ),
            });
        }
        reader
            .seek(SeekFrom::Start(0))
            .map_err(ProbeParseError::from_io)?;
        head
    } else {
        None
    };

    let tagged = Probe::with_file_type(&mut *reader, file_type)
        .options(relaxed_parse_options())
        .read()
        .map_err(|err| ProbeParseError::InvalidHeader {
            reason: format!("lofty parse failed for {file_type:?}: {err}"),
        })?;

    let props = tagged.properties();
    let channels = props.channels().map(u16::from).unwrap_or(0);
    let bit_depth = props.bit_depth().filter(|&b| b > 0);

    let (codec, container, is_lossy, sample_rate) = match file_type {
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
        let Some(bits) = bit_depth else {
            return Err(ProbeParseError::IncompleteMetadata {
                reason: format!("lossless {file_type:?} missing bit depth"),
            });
        };
        Some(SampleFormat::Int(bits))
    };

    let channel_layout = match file_type {
        FileType::Opus => match opus_head {
            Some((_, mf)) if mf != 0 && mf != 1 => None,
            _ => vorbis_default_channel_layout(channels),
        },
        FileType::Vorbis => vorbis_default_channel_layout(channels),
        _ => default_channel_layout(channels),
    }
    .map(ToOwned::to_owned);

    let bitrate_bps = props
        .audio_bitrate()
        .and_then(nonzero_kbps_to_bps)
        .or_else(|| props.overall_bitrate().and_then(nonzero_kbps_to_bps));

    let duration_secs = duration_to_option(props.duration());
    let cover_art = extract_cover_from_tags(tagged.tags(), None);

    Ok(AudioProbe {
        codec,
        is_lossy,
        container,
        sample_rate,
        channels,
        channel_layout,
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

fn peek_wavpack_header_flags<R: Read + Seek>(
    reader: &mut R,
) -> Result<Option<u32>, ProbeParseError> {
    reader
        .seek(SeekFrom::Start(0))
        .map_err(ProbeParseError::from_io)?;
    let mut hdr = [0u8; 32];
    let n = read_prefix(reader, &mut hdr)?;
    if n < 28 || &hdr[0..4] != b"wvpk" {
        return Ok(None);
    }
    Ok(Some(u32::from_le_bytes([
        hdr[24], hdr[25], hdr[26], hdr[27],
    ])))
}

/// Peeks `(channels, channel_mapping_family)` from the first Ogg page's `OpusHead` packet.
fn peek_opus_head<R: Read + Seek>(reader: &mut R) -> Result<Option<(u8, u8)>, ProbeParseError> {
    reader
        .seek(SeekFrom::Start(0))
        .map_err(ProbeParseError::from_io)?;
    let mut buf = [0u8; 320];
    let n = read_prefix(reader, &mut buf)?;
    if n < 28 || &buf[0..4] != b"OggS" {
        return Ok(None);
    }
    let page_segments = usize::from(buf[26]);
    let head_offset = 27 + page_segments;
    if n < head_offset + 19 || &buf[head_offset..head_offset + 8] != b"OpusHead" {
        return Ok(None);
    }
    Ok(Some((buf[head_offset + 9], buf[head_offset + 18])))
}

fn vorbis_default_channel_layout(channels: u16) -> Option<&'static str> {
    // Standard RFC 9639 (FLAC), Vorbis I, and RFC 7845 (Opus family 1) layouts for 1..=8 channels.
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

fn mp4_default_channel_layout(codec: Mp4Codec, channels: u16) -> Option<&'static str> {
    match codec {
        Mp4Codec::FLAC => vorbis_default_channel_layout(channels),
        Mp4Codec::AAC => match channels {
            1 => Some("mono"),
            2 => Some("stereo"),
            3 => Some("3.0"),
            5 => Some("5.0"),
            6 => Some("5.1"),
            8 => Some("7.1"),
            _ => None,
        },
        Mp4Codec::ALAC => match channels {
            1 => Some("mono"),
            2 => Some("stereo"),
            3 => Some("3.0"),
            4 => Some("4.0"),
            5 => Some("5.0"),
            6 => Some("5.1"),
            7 => Some("6.1(back)"),
            _ => None,
        },
        _ => default_channel_layout(channels),
    }
}

fn wavpack_default_channel_layout(channels: u16) -> Option<&'static str> {
    match channels {
        1 => Some("mono"),
        2 => Some("stereo"),
        6 => Some("5.1"),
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

        assert_eq!(vorbis_default_channel_layout(6), Some("5.1"));
        assert_eq!(vorbis_default_channel_layout(4), Some("quad"));
        assert_eq!(vorbis_default_channel_layout(8), Some("7.1"));
        assert_eq!(parse_channel_mask("0x060F"), Some(0x060F));
        assert_eq!(parse_channel_mask("63"), Some(0x003F));
    }

    fn build_mpeg_frames(layer_bits: u8, frame_len: usize) -> Vec<u8> {
        // MPEG1 (0b11), layer_bits (01=L3, 10=L2, 11=L1), no CRC (1), bitrate_idx=9,
        // sample_rate_idx=1 (48 kHz), padding=0, stereo (0b00).
        let header: u32 = (0x7FF << 21)
            | (0b11 << 19)
            | (u32::from(layer_bits) << 17)
            | (1 << 16)
            | (9 << 12)
            | (1 << 10);
        let hdr_bytes = header.to_be_bytes();
        let mut out = Vec::with_capacity(frame_len * 2);
        for _ in 0..2 {
            out.extend_from_slice(&hdr_bytes);
            out.resize(out.len() + frame_len - 4, 0);
        }
        out
    }

    fn build_aiff_bytes(
        form_type: &[u8; 4],
        channels: u16,
        sample_size: u16,
        compression: Option<&[u8; 4]>,
    ) -> Vec<u8> {
        // 48000 Hz in 80-bit IEEE 754 extended big-endian.
        const RATE_48K_EXT80: [u8; 10] = [0x40, 0x0E, 0xBB, 0x80, 0, 0, 0, 0, 0, 0];

        let mut comm = Vec::new();
        comm.extend_from_slice(&channels.to_be_bytes());
        comm.extend_from_slice(&48_000u32.to_be_bytes());
        comm.extend_from_slice(&sample_size.to_be_bytes());
        comm.extend_from_slice(&RATE_48K_EXT80);
        if let Some(comp) = compression {
            comm.extend_from_slice(comp);
            comm.push(0); // empty pascal string
        }

        let ssnd_payload = vec![0u8; 24];

        let mut body = Vec::new();
        body.extend_from_slice(form_type);
        body.extend_from_slice(b"COMM");
        body.extend_from_slice(&(comm.len() as u32).to_be_bytes());
        body.extend_from_slice(&comm);
        if comm.len() % 2 == 1 {
            body.push(0);
        }
        body.extend_from_slice(b"SSND");
        body.extend_from_slice(&(ssnd_payload.len() as u32).to_be_bytes());
        body.extend_from_slice(&ssnd_payload);

        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(b"FORM");
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(&body);
        out
    }

    fn build_wavpack_block(flags: u32, meta_payload: &[u8]) -> Vec<u8> {
        let block_size = (24 + meta_payload.len()) as u32;
        let mut out = Vec::with_capacity(32 + meta_payload.len());
        out.extend_from_slice(b"wvpk");
        out.extend_from_slice(&block_size.to_le_bytes());
        out.extend_from_slice(&0x0410u16.to_le_bytes()); // version
        out.extend_from_slice(&[0, 0]); // track/sub
        out.extend_from_slice(&48_000u32.to_le_bytes()); // total_samples
        out.extend_from_slice(&0u32.to_le_bytes()); // block_index
        out.extend_from_slice(&48_000u32.to_le_bytes()); // block_samples
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // crc
        out.extend_from_slice(meta_payload);
        out
    }

    fn build_ogg_opus_head_page(channels: u8, mapping_family: u8) -> Vec<u8> {
        let mut packet = Vec::new();
        packet.extend_from_slice(b"OpusHead");
        packet.push(1); // version
        packet.push(channels);
        packet.extend_from_slice(&312u16.to_le_bytes()); // pre_skip
        packet.extend_from_slice(&48_000u32.to_le_bytes()); // input_sample_rate
        packet.extend_from_slice(&0u16.to_le_bytes()); // output_gain
        packet.push(mapping_family);
        if mapping_family != 0 {
            packet.push(channels); // stream_count
            packet.push(0); // coupled_count
            for i in 0..channels {
                packet.push(i);
            }
        }

        let mut page = Vec::new();
        page.extend_from_slice(b"OggS");
        page.push(0); // version
        page.push(0x02); // BOS
        page.extend_from_slice(&0u64.to_le_bytes()); // granule
        page.extend_from_slice(&1u32.to_le_bytes()); // serial
        page.extend_from_slice(&0u32.to_le_bytes()); // seq
        page.extend_from_slice(&0u32.to_le_bytes()); // crc
        page.push(1); // 1 segment
        page.push(packet.len() as u8);
        page.extend_from_slice(&packet);
        page
    }

    #[test]
    fn native_probe_hardens_mpeg_layers_aifc_wavpack_and_channel_layouts() {
        // 1. MPEG Layer 1 / 2 / 3 must map to mp1 / mp2 / mp3 rather than always "mp3".
        let mp1 = build_mpeg_frames(0b11, 288);
        let p_mp1 = probe_native(&mut Cursor::new(&mp1), Some("mp1")).unwrap();
        assert_eq!(p_mp1.codec, "mp1");
        assert!(p_mp1.is_lossy);
        assert_eq!(p_mp1.sample_rate, 48_000);

        let mp2 = build_mpeg_frames(0b10, 480);
        let p_mp2 = probe_native(&mut Cursor::new(&mp2), Some("mp2")).unwrap();
        assert_eq!(p_mp2.codec, "mp2");
        assert!(p_mp2.is_lossy);
        assert_eq!(p_mp2.sample_rate, 48_000);

        let mp3 = build_mpeg_frames(0b01, 384);
        let p_mp3 = probe_native(&mut Cursor::new(&mp3), Some("mp3")).unwrap();
        assert_eq!(p_mp3.codec, "mp3");
        assert!(p_mp3.is_lossy);

        // 2. AIFF-C compression detection (NONE, sowt, fl32, fl64 native; alaw/ACE2 & >2ch fallback).
        let aifc_none = build_aiff_bytes(b"AIFC", 2, 24, Some(b"NONE"));
        let p_none = probe_native(&mut Cursor::new(&aifc_none), Some("aifc")).unwrap();
        assert_eq!(p_none.codec, "pcm_s24be");
        assert_eq!(p_none.sample_format, Some(SampleFormat::Int(24)));

        let aifc_sowt = build_aiff_bytes(b"AIFC", 2, 16, Some(b"sowt"));
        let p_sowt = probe_native(&mut Cursor::new(&aifc_sowt), Some("aifc")).unwrap();
        assert_eq!(p_sowt.codec, "pcm_s16le");
        assert_eq!(p_sowt.sample_format, Some(SampleFormat::Int(16)));

        let aifc_fl32 = build_aiff_bytes(b"AIFC", 2, 32, Some(b"fl32"));
        let p_fl32 = probe_native(&mut Cursor::new(&aifc_fl32), Some("aifc")).unwrap();
        assert_eq!(p_fl32.codec, "pcm_f32be");
        assert_eq!(p_fl32.sample_format, Some(SampleFormat::Float(32)));

        let aifc_fl64 = build_aiff_bytes(b"AIFC", 2, 64, Some(b"fl64"));
        let p_fl64 = probe_native(&mut Cursor::new(&aifc_fl64), Some("aifc")).unwrap();
        assert_eq!(p_fl64.codec, "pcm_f64be");
        assert_eq!(p_fl64.sample_format, Some(SampleFormat::Float(64)));

        for compressed in [b"alaw", b"ACE2"] {
            let aifc_comp = build_aiff_bytes(b"AIFC", 2, 16, Some(compressed));
            assert!(matches!(
                probe_native(&mut Cursor::new(&aifc_comp), Some("aifc")).unwrap_err(),
                ProbeParseError::UnsupportedFormat { .. }
            ));
        }

        let aiff_51 = build_aiff_bytes(b"AIFF", 6, 16, None);
        assert!(matches!(
            probe_native(&mut Cursor::new(&aiff_51), Some("aiff")).unwrap_err(),
            ProbeParseError::IncompleteMetadata { .. }
        ));

        // 3. WavPack: lossless int, hybrid lossy, 32-bit IEEE float, and DSD fallback.
        const WV_BASE_48K: u32 = 0x800 | 0x1000 | (10 << 23); // initial + final + 48 kHz
        let wv_24b = build_wavpack_block(WV_BASE_48K | 2, &[]);
        let p_wv24 = probe_native(&mut Cursor::new(&wv_24b), Some("wv")).unwrap();
        assert_eq!(p_wv24.codec, "wavpack");
        assert!(!p_wv24.is_lossy);
        assert_eq!(p_wv24.sample_format, Some(SampleFormat::Int(24)));
        assert_eq!(p_wv24.channel_layout.as_deref(), Some("stereo"));

        let wv_hybrid = build_wavpack_block(WV_BASE_48K | 1 | WV_FLAG_HYBRID_COMPRESSION, &[]);
        let p_hybrid = probe_native(&mut Cursor::new(&wv_hybrid), Some("wv")).unwrap();
        assert!(p_hybrid.is_lossy);
        assert_eq!(p_hybrid.sample_format, None);

        let wv_float = build_wavpack_block(WV_BASE_48K | 3 | WV_FLAG_FLOAT_DATA, &[]);
        let p_wv_f32 = probe_native(&mut Cursor::new(&wv_float), Some("wv")).unwrap();
        assert!(!p_wv_f32.is_lossy);
        assert_eq!(p_wv_f32.sample_format, Some(SampleFormat::Float(32)));

        let wv_dsd = build_wavpack_block(WV_BASE_48K | WV_FLAG_DSD, &[]);
        assert!(matches!(
            probe_native(&mut Cursor::new(&wv_dsd), Some("wv")).unwrap_err(),
            ProbeParseError::UnsupportedFormat { .. }
        ));

        // 4. OpusHead guard: >8ch falls back cleanly without panicking in lofty; mapping_family
        //    is extracted accurately.
        let opus_9ch = build_ogg_opus_head_page(9, 255);
        assert_eq!(
            peek_opus_head(&mut Cursor::new(&opus_9ch)).unwrap(),
            Some((9, 255))
        );
        assert!(matches!(
            probe_native(&mut Cursor::new(&opus_9ch), Some("opus")).unwrap_err(),
            ProbeParseError::UnsupportedFormat { .. }
        ));

        let opus_51_mf1 = build_ogg_opus_head_page(6, 1);
        assert_eq!(
            peek_opus_head(&mut Cursor::new(&opus_51_mf1)).unwrap(),
            Some((6, 1))
        );

        let opus_51_mf255 = build_ogg_opus_head_page(6, 255);
        assert_eq!(
            peek_opus_head(&mut Cursor::new(&opus_51_mf255)).unwrap(),
            Some((6, 255))
        );

        // 5. MP4 / WavPack / Vorbis 5.1 & 7.1 channel_layout defaults for Opus mapping_family.
        assert_eq!(mp4_default_channel_layout(Mp4Codec::AAC, 6), Some("5.1"));
        assert_eq!(mp4_default_channel_layout(Mp4Codec::AAC, 8), Some("7.1"));
        assert_eq!(mp4_default_channel_layout(Mp4Codec::ALAC, 6), Some("5.1"));
        assert_eq!(
            mp4_default_channel_layout(Mp4Codec::ALAC, 7),
            Some("6.1(back)")
        );
        assert_eq!(mp4_default_channel_layout(Mp4Codec::FLAC, 8), Some("7.1"));
        assert_eq!(wavpack_default_channel_layout(6), Some("5.1"));
        assert_eq!(wavpack_default_channel_layout(8), Some("7.1"));
    }
}
