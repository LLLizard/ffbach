//! Pure JSON parser for `ffprobe -v error -print_format json -show_format -show_streams`.
//!
//! Executes zero external processes and decodes `ffprobe` JSON directly into [`AudioProbe`].

use serde::Deserialize;

use crate::contracts::{AudioProbe, CoverArtInfo, ProbeSource, SampleFormat};
use crate::probe::ProbeParseError;
use crate::probe::riff::default_channel_layout;

#[derive(Debug, Default, Deserialize)]
struct FfprobeDocument {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    #[serde(default)]
    format: Option<FfprobeFormat>,
}

#[derive(Debug, Default, Deserialize)]
struct FfprobeStream {
    #[serde(default)]
    index: Option<u32>,
    #[serde(default)]
    codec_name: Option<String>,
    #[serde(default)]
    codec_type: Option<String>,
    #[serde(default)]
    sample_fmt: Option<String>,
    #[serde(default)]
    sample_rate: Option<String>,
    #[serde(default)]
    channels: Option<u16>,
    #[serde(default)]
    channel_layout: Option<String>,
    #[serde(default)]
    bits_per_sample: Option<u32>,
    #[serde(default)]
    bits_per_raw_sample: Option<String>,
    #[serde(default)]
    bit_rate: Option<String>,
    #[serde(default)]
    duration: Option<String>,
    #[serde(default)]
    disposition: FfprobeDisposition,
}

#[derive(Debug, Default, Deserialize)]
struct FfprobeDisposition {
    #[serde(default)]
    attached_pic: i32,
}

#[derive(Debug, Default, Deserialize)]
struct FfprobeFormat {
    #[serde(default)]
    format_name: Option<String>,
    #[serde(default)]
    duration: Option<String>,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    bit_rate: Option<String>,
}

/// Parses `ffprobe` JSON (`-show_format -show_streams`) into an [`AudioProbe`].
///
/// Always tags the resulting probe with [`ProbeSource::FfprobeFallback`].
pub fn parse_ffprobe_json(json: &str) -> Result<AudioProbe, ProbeParseError> {
    let doc: FfprobeDocument =
        serde_json::from_str(json).map_err(|err| ProbeParseError::InvalidFfprobeJson {
            message: err.to_string(),
        })?;

    let audio = doc
        .streams
        .iter()
        .find(|stream| stream.codec_type.as_deref() == Some("audio"))
        .ok_or(ProbeParseError::NoAudioStream)?;

    let mut has_video_track = false;
    let mut cover_art: Option<CoverArtInfo> = None;

    for stream in &doc.streams {
        if stream.codec_type.as_deref() == Some("video") {
            if stream.disposition.attached_pic == 1 {
                if cover_art.is_none() {
                    cover_art = Some(CoverArtInfo {
                        stream_index: stream.index,
                        codec: stream.codec_name.clone(),
                    });
                }
            } else {
                has_video_track = true;
            }
        }
    }

    let codec = audio
        .codec_name
        .as_deref()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ProbeParseError::InvalidFfprobeJson {
            message: "audio stream missing codec_name".to_string(),
        })?
        .to_ascii_lowercase();

    let is_lossy = is_lossy_codec(&codec);

    let sample_rate = audio
        .sample_rate
        .as_deref()
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&sr| sr > 0)
        .ok_or_else(|| ProbeParseError::InvalidFfprobeJson {
            message: "audio stream missing valid sample_rate".to_string(),
        })?;

    let channels =
        audio
            .channels
            .filter(|&ch| ch > 0)
            .ok_or_else(|| ProbeParseError::InvalidFfprobeJson {
                message: "audio stream missing valid channels".to_string(),
            })?;

    let channel_layout = audio
        .channel_layout
        .as_deref()
        .filter(|s| !s.is_empty() && *s != "unknown")
        .map(ToOwned::to_owned)
        .or_else(|| default_channel_layout(channels).map(ToOwned::to_owned));

    let sample_format = if is_lossy {
        None
    } else {
        resolve_lossless_sample_format(&codec, audio)
    };

    let format = doc.format.as_ref();
    let container =
        normalize_ffprobe_container(format.and_then(|f| f.format_name.as_deref()), &codec);

    let bitrate_bps = parse_positive_u64(audio.bit_rate.as_deref())
        .or_else(|| parse_positive_u64(format.and_then(|f| f.bit_rate.as_deref())));

    let duration_secs = parse_non_negative_f64(audio.duration.as_deref())
        .or_else(|| parse_non_negative_f64(format.and_then(|f| f.duration.as_deref())));

    let file_size_bytes = format
        .and_then(|f| f.size.as_deref())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);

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
        has_video_track,
        cover_art,
        mp4_faststart: None,
        probe_source: ProbeSource::FfprobeFallback,
    })
}

pub(crate) fn is_lossy_codec(codec: &str) -> bool {
    let is_lossless = codec.starts_with("pcm_")
        || matches!(
            codec,
            "flac"
                | "alac"
                | "wavpack"
                | "ape"
                | "tta"
                | "mlp"
                | "truehd"
                | "tak"
                | "shorten"
                | "wmalossless"
                | "als"
                | "dst"
                | "s302m"
        );
    !is_lossless
}

fn resolve_lossless_sample_format(codec: &str, stream: &FfprobeStream) -> Option<SampleFormat> {
    // Explicit PCM floating-point codecs always take precedence.
    if codec.starts_with("pcm_f32") {
        return Some(SampleFormat::Float(32));
    }
    if codec.starts_with("pcm_f64") {
        return Some(SampleFormat::Float(64));
    }

    let sample_fmt = stream.sample_fmt.as_deref().unwrap_or("");
    let is_float_fmt = sample_fmt.starts_with("flt") || sample_fmt.starts_with("dbl");

    if let Some(raw_bits) = stream
        .bits_per_raw_sample
        .as_deref()
        .and_then(|s| s.parse::<u8>().ok())
        .filter(|&b| b > 0)
    {
        return Some(if is_float_fmt {
            SampleFormat::Float(raw_bits)
        } else {
            SampleFormat::Int(raw_bits)
        });
    }

    if let Some(bits) = stream
        .bits_per_sample
        .and_then(|b| u8::try_from(b).ok())
        .filter(|&b| b > 0)
    {
        return Some(if is_float_fmt {
            SampleFormat::Float(bits)
        } else {
            SampleFormat::Int(bits)
        });
    }

    match sample_fmt {
        "u8" | "u8p" => Some(SampleFormat::Int(8)),
        "s16" | "s16p" => Some(SampleFormat::Int(16)),
        "s32" | "s32p" => Some(SampleFormat::Int(32)),
        "flt" | "fltp" => Some(SampleFormat::Float(32)),
        "dbl" | "dblp" => Some(SampleFormat::Float(64)),
        _ => None,
    }
}

fn normalize_ffprobe_container(format_name: Option<&str>, codec: &str) -> String {
    let Some(raw) = format_name.filter(|s| !s.is_empty()) else {
        return codec.to_string();
    };

    let parts: Vec<&str> = raw
        .split(',')
        .map(|part| part.trim())
        .filter(|part| !part.is_empty())
        .collect();

    if parts.contains(&"mp4") || parts.contains(&"m4a") {
        return "mp4".to_string();
    }
    for canonical in [
        "matroska", "webm", "ogg", "wav", "flac", "mp3", "aiff", "asf", "aac",
    ] {
        if parts.contains(&canonical) {
            return canonical.to_string();
        }
    }

    parts
        .first()
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| codec.to_string())
}

fn parse_positive_u64(raw: Option<&str>) -> Option<u64> {
    raw.and_then(|s| s.parse::<u64>().ok()).filter(|&v| v > 0)
}

fn parse_non_negative_f64(raw: Option<&str>) -> Option<f64> {
    raw.and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_ffprobe_json_extracts_audio_cover_video_and_bitdepth() {
        // 1. Hi-Res 96k/24b FLAC with attached_pic cover (must NOT set has_video_track)
        let flac_json = r#"{
            "streams": [
                {
                    "index": 0,
                    "codec_name": "flac",
                    "codec_type": "audio",
                    "sample_fmt": "s32",
                    "sample_rate": "96000",
                    "channels": 2,
                    "channel_layout": "stereo",
                    "bits_per_sample": 0,
                    "bits_per_raw_sample": "24",
                    "duration": "1.000000",
                    "disposition": { "attached_pic": 0 }
                },
                {
                    "index": 1,
                    "codec_name": "mjpeg",
                    "codec_type": "video",
                    "disposition": { "attached_pic": 1 }
                }
            ],
            "format": {
                "format_name": "flac",
                "duration": "1.000000",
                "size": "450000",
                "bit_rate": "3600000"
            }
        }"#;
        let flac = parse_ffprobe_json(flac_json).unwrap();
        assert_eq!(flac.codec, "flac");
        assert!(!flac.is_lossy);
        assert_eq!(flac.container, "flac");
        assert_eq!(flac.sample_rate, 96_000);
        assert_eq!(flac.channels, 2);
        assert_eq!(flac.sample_format, Some(SampleFormat::Int(24)));
        assert_eq!(flac.file_size_bytes, 450_000);
        assert_eq!(flac.bitrate_bps, Some(3_600_000));
        assert!(!flac.has_video_track);
        assert_eq!(
            flac.cover_art,
            Some(CoverArtInfo {
                stream_index: Some(1),
                codec: Some("mjpeg".to_string()),
            })
        );
        assert_eq!(flac.probe_source, ProbeSource::FfprobeFallback);

        // 2. WAV 32-bit float
        let wav_f32_json = r#"{
            "streams": [
                {
                    "index": 0,
                    "codec_name": "pcm_f32le",
                    "codec_type": "audio",
                    "sample_fmt": "flt",
                    "sample_rate": "48000",
                    "channels": 2,
                    "bits_per_sample": 32,
                    "bit_rate": "3072000",
                    "duration": "2.0"
                }
            ],
            "format": {
                "format_name": "wav",
                "size": "768044"
            }
        }"#;
        let wav_f32 = parse_ffprobe_json(wav_f32_json).unwrap();
        assert_eq!(wav_f32.sample_format, Some(SampleFormat::Float(32)));
        assert!(!wav_f32.is_lossy);

        // 3. Real video MP4 container with lossy AAC audio
        let video_json = r#"{
            "streams": [
                {
                    "index": 0,
                    "codec_name": "mpeg4",
                    "codec_type": "video",
                    "disposition": { "attached_pic": 0 }
                },
                {
                    "index": 1,
                    "codec_name": "aac",
                    "codec_type": "audio",
                    "sample_fmt": "fltp",
                    "sample_rate": "48000",
                    "channels": 2,
                    "channel_layout": "stereo",
                    "bit_rate": "192000",
                    "duration": "1.0"
                }
            ],
            "format": {
                "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
                "size": "88000"
            }
        }"#;
        let video = parse_ffprobe_json(video_json).unwrap();
        assert_eq!(video.codec, "aac");
        assert!(video.is_lossy);
        assert_eq!(video.container, "mp4");
        assert_eq!(video.sample_format, None);
        assert!(video.has_video_track);
        assert_eq!(video.cover_art, None);

        // 4. Video-only file -> NoAudioStream
        let no_audio_json = r#"{
            "streams": [{ "index": 0, "codec_name": "h264", "codec_type": "video" }],
            "format": { "format_name": "matroska,webm", "size": "1000" }
        }"#;
        assert_eq!(
            parse_ffprobe_json(no_audio_json).unwrap_err(),
            ProbeParseError::NoAudioStream
        );

        // 5. Malformed JSON -> InvalidFfprobeJson
        assert!(matches!(
            parse_ffprobe_json("{not valid json").unwrap_err(),
            ProbeParseError::InvalidFfprobeJson { .. }
        ));
    }
}
