//! Pure ISO BMFF / MP4 box scanner over `Read + Seek`.
//!
//! Detects:
//! - `mp4_faststart` by comparing the byte offset of top-level `moov` and `mdat` boxes.
//! - Real video tracks (`has_video_track`) by inspecting `moov -> trak -> mdia -> hdlr`
//!   handler types for `b"vide"` (embedded cover art lives in `ilst/covr` and never sets
//!   `has_video_track`).

use std::io::{Read, Seek, SeekFrom};

use crate::probe::ProbeParseError;

/// Maximum box count visited at any single level to guard against malformed inputs.
const MAX_BOXES_PER_LEVEL: usize = 4_096;

/// Structural metadata extracted from an ISO BMFF / MP4 container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Mp4BoxScan {
    pub has_ftyp: bool,
    pub moov_offset: Option<u64>,
    pub mdat_offset: Option<u64>,
    pub has_video_track: bool,
    pub has_audio_track: bool,
    pub trak_count: u32,
    pub trak_after_udta: bool,
}

impl Mp4BoxScan {
    /// Returns `Some(true)` when `moov` precedes `mdat` (`+faststart`), `Some(false)` when `mdat`
    /// precedes `moov`, and `None` when either box is absent.
    pub(crate) fn mp4_faststart(&self) -> Option<bool> {
        match (self.moov_offset, self.mdat_offset) {
            (Some(moov), Some(mdat)) => Some(moov < mdat),
            _ => None,
        }
    }

    /// Returns `Some(1)` when the MP4 container is a simple single-track audio-only file whose
    /// `udta`/`meta` cover metadata appears after the sole `trak` box (meaning FFmpeg's `mov`
    /// demuxer deterministically places `covr` at stream index `1`).
    ///
    /// Returns `None` for video containers, multi-track MP4s, or unusual box ordering so the
    /// engine can refine the exact `attached_pic` stream index via `ffprobe`.
    pub(crate) fn simple_cover_stream_index(&self) -> Option<u32> {
        if !self.has_video_track
            && self.has_audio_track
            && self.trak_count == 1
            && !self.trak_after_udta
        {
            Some(1)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct BoxHeader {
    box_type: [u8; 4],
    payload_start: u64,
    box_end: u64,
}

/// Scans top-level boxes and `moov -> trak -> mdia -> hdlr` entries on `reader`.
pub(crate) fn scan_mp4_boxes<R: Read + Seek>(
    reader: &mut R,
    file_size_bytes: u64,
) -> Result<Mp4BoxScan, ProbeParseError> {
    if file_size_bytes < 8 {
        return Err(ProbeParseError::InvalidHeader {
            reason: "MP4 file is shorter than 8-byte box header".to_string(),
        });
    }

    let mut scan = Mp4BoxScan {
        has_ftyp: false,
        moov_offset: None,
        mdat_offset: None,
        has_video_track: false,
        has_audio_track: false,
        trak_count: 0,
        trak_after_udta: false,
    };

    let mut offset: u64 = 0;
    for _ in 0..MAX_BOXES_PER_LEVEL {
        if offset >= file_size_bytes {
            break;
        }
        let header = read_box_header(reader, offset, file_size_bytes)?;
        match &header.box_type {
            b"ftyp" => scan.has_ftyp = true,
            b"moov" => {
                if scan.moov_offset.is_none() {
                    scan.moov_offset = Some(offset);
                }
                scan_moov(reader, header.payload_start, header.box_end, &mut scan)?;
            }
            b"mdat" if scan.mdat_offset.is_none() => {
                scan.mdat_offset = Some(offset);
            }
            _ => {}
        }
        offset = header.box_end;
    }

    if !scan.has_ftyp {
        return Err(ProbeParseError::InvalidHeader {
            reason: "ISO BMFF stream missing ftyp box".to_string(),
        });
    }

    Ok(scan)
}

fn scan_moov<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    scan: &mut Mp4BoxScan,
) -> Result<(), ProbeParseError> {
    let mut offset = start;
    let mut seen_udta_or_meta = false;
    for _ in 0..MAX_BOXES_PER_LEVEL {
        if offset >= end {
            break;
        }
        let header = read_box_header(reader, offset, end)?;
        match &header.box_type {
            b"trak" => {
                if seen_udta_or_meta {
                    scan.trak_after_udta = true;
                }
                scan.trak_count = scan.trak_count.saturating_add(1);
                scan_trak(reader, header.payload_start, header.box_end, scan)?;
            }
            b"udta" | b"meta" => {
                seen_udta_or_meta = true;
            }
            _ => {}
        }
        offset = header.box_end;
    }
    Ok(())
}

fn scan_trak<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    scan: &mut Mp4BoxScan,
) -> Result<(), ProbeParseError> {
    let mut offset = start;
    for _ in 0..MAX_BOXES_PER_LEVEL {
        if offset >= end {
            break;
        }
        let header = read_box_header(reader, offset, end)?;
        if &header.box_type == b"mdia" {
            scan_mdia(reader, header.payload_start, header.box_end, scan)?;
        }
        offset = header.box_end;
    }
    Ok(())
}

fn scan_mdia<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    scan: &mut Mp4BoxScan,
) -> Result<(), ProbeParseError> {
    let mut offset = start;
    for _ in 0..MAX_BOXES_PER_LEVEL {
        if offset >= end {
            break;
        }
        let header = read_box_header(reader, offset, end)?;
        if &header.box_type == b"hdlr" {
            let payload_len = header.box_end.saturating_sub(header.payload_start);
            if payload_len < 12 {
                return Err(ProbeParseError::InvalidHeader {
                    reason: "MP4 hdlr box payload shorter than 12 bytes".to_string(),
                });
            }
            reader
                .seek(SeekFrom::Start(header.payload_start))
                .map_err(ProbeParseError::from_io)?;
            let mut hdlr = [0u8; 12];
            reader
                .read_exact(&mut hdlr)
                .map_err(ProbeParseError::from_io)?;
            match &hdlr[8..12] {
                b"vide" => scan.has_video_track = true,
                b"soun" => scan.has_audio_track = true,
                _ => {}
            }
        }
        offset = header.box_end;
    }
    Ok(())
}

fn read_box_header<R: Read + Seek>(
    reader: &mut R,
    box_start: u64,
    parent_end: u64,
) -> Result<BoxHeader, ProbeParseError> {
    if parent_end.saturating_sub(box_start) < 8 {
        return Err(ProbeParseError::InvalidHeader {
            reason: "truncated MP4 box header".to_string(),
        });
    }

    reader
        .seek(SeekFrom::Start(box_start))
        .map_err(ProbeParseError::from_io)?;

    let mut hdr = [0u8; 8];
    reader
        .read_exact(&mut hdr)
        .map_err(ProbeParseError::from_io)?;

    let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let box_type = [hdr[4], hdr[5], hdr[6], hdr[7]];

    let (header_size, box_end) = match size32 {
        0 => (8u64, parent_end),
        1 => {
            if parent_end.saturating_sub(box_start) < 16 {
                return Err(ProbeParseError::InvalidHeader {
                    reason: "truncated MP4 64-bit extended box header".to_string(),
                });
            }
            let mut ext = [0u8; 8];
            reader
                .read_exact(&mut ext)
                .map_err(ProbeParseError::from_io)?;
            let large_size = u64::from_be_bytes(ext);
            if large_size < 16 {
                return Err(ProbeParseError::InvalidHeader {
                    reason: format!("invalid MP4 64-bit box size: {large_size}"),
                });
            }
            let end = box_start.checked_add(large_size).ok_or_else(|| {
                ProbeParseError::InvalidHeader {
                    reason: "MP4 64-bit box size overflow".to_string(),
                }
            })?;
            (16u64, end)
        }
        2..=7 => {
            return Err(ProbeParseError::InvalidHeader {
                reason: format!("invalid MP4 box size: {size32}"),
            });
        }
        size => {
            let end = box_start.checked_add(u64::from(size)).ok_or_else(|| {
                ProbeParseError::InvalidHeader {
                    reason: "MP4 box size overflow".to_string(),
                }
            })?;
            (8u64, end)
        }
    };

    if box_end > parent_end || box_end <= box_start {
        return Err(ProbeParseError::InvalidHeader {
            reason: format!(
                "MP4 box extends past parent boundary (start={box_start}, end={box_end}, parent_end={parent_end})"
            ),
        });
    }

    Ok(BoxHeader {
        box_type,
        payload_start: box_start + header_size,
        box_end,
    })
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn make_box(box_type: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let total = (8 + payload.len()) as u32;
        let mut out = Vec::with_capacity(total as usize);
        out.extend_from_slice(&total.to_be_bytes());
        out.extend_from_slice(box_type);
        out.extend_from_slice(payload);
        out
    }

    fn make_hdlr(handler_type: &[u8; 4]) -> Vec<u8> {
        let mut payload = vec![0u8; 24];
        payload[8..12].copy_from_slice(handler_type);
        make_box(b"hdlr", &payload)
    }

    fn make_trak(handler_type: &[u8; 4]) -> Vec<u8> {
        let mdia = make_box(b"mdia", &make_hdlr(handler_type));
        make_box(b"trak", &mdia)
    }

    #[test]
    fn mp4_scans_faststart_and_real_video_track() {
        let ftyp = make_box(b"ftyp", b"M4A \x00\x00\x00\x00M4A isom");
        let mdat = make_box(b"mdat", &[0xAA; 16]);

        // 1. Audio-only faststart (moov before mdat) with udta/covr (never sets has_video_track)
        let mut moov_audio_payload = make_trak(b"soun");
        moov_audio_payload.extend_from_slice(&make_box(b"udta", &[0u8; 8]));
        let moov_audio = make_box(b"moov", &moov_audio_payload);

        let mut faststart_mp4 = Vec::new();
        faststart_mp4.extend_from_slice(&ftyp);
        faststart_mp4.extend_from_slice(&moov_audio);
        faststart_mp4.extend_from_slice(&mdat);

        let scan_fast =
            scan_mp4_boxes(&mut Cursor::new(&faststart_mp4), faststart_mp4.len() as u64).unwrap();
        assert_eq!(scan_fast.mp4_faststart(), Some(true));
        assert!(scan_fast.has_audio_track);
        assert!(!scan_fast.has_video_track);
        assert_eq!(scan_fast.trak_count, 1);
        assert!(!scan_fast.trak_after_udta);
        assert_eq!(scan_fast.simple_cover_stream_index(), Some(1));

        // 2. Non-faststart with real video track (mdat before moov + hdlr=vide)
        let mut moov_video_payload = make_trak(b"soun");
        moov_video_payload.extend_from_slice(&make_trak(b"vide"));
        let moov_video = make_box(b"moov", &moov_video_payload);

        let mut video_mp4 = Vec::new();
        video_mp4.extend_from_slice(&ftyp);
        video_mp4.extend_from_slice(&mdat);
        video_mp4.extend_from_slice(&moov_video);

        let scan_video =
            scan_mp4_boxes(&mut Cursor::new(&video_mp4), video_mp4.len() as u64).unwrap();
        assert_eq!(scan_video.mp4_faststart(), Some(false));
        assert!(scan_video.has_audio_track);
        assert!(scan_video.has_video_track);
        assert_eq!(scan_video.trak_count, 2);
        assert_eq!(scan_video.simple_cover_stream_index(), None);

        // 2b. Audio + auxiliary track (e.g. chapter/text `trak`) -> `simple_cover_stream_index` is None.
        let mut moov_multi_payload = make_trak(b"soun");
        moov_multi_payload.extend_from_slice(&make_trak(b"text"));
        moov_multi_payload.extend_from_slice(&make_box(b"udta", &[0u8; 8]));
        let mut multi_mp4 = Vec::new();
        multi_mp4.extend_from_slice(&ftyp);
        multi_mp4.extend_from_slice(&make_box(b"moov", &moov_multi_payload));
        multi_mp4.extend_from_slice(&mdat);
        let scan_multi =
            scan_mp4_boxes(&mut Cursor::new(&multi_mp4), multi_mp4.len() as u64).unwrap();
        assert!(!scan_multi.has_video_track);
        assert_eq!(scan_multi.trak_count, 2);
        assert_eq!(scan_multi.simple_cover_stream_index(), None);

        // 2c. `udta` appearing BEFORE `trak` -> `simple_cover_stream_index` is None.
        let mut moov_udta_first = make_box(b"udta", &[0u8; 8]);
        moov_udta_first.extend_from_slice(&make_trak(b"soun"));
        let mut udta_first_mp4 = Vec::new();
        udta_first_mp4.extend_from_slice(&ftyp);
        udta_first_mp4.extend_from_slice(&make_box(b"moov", &moov_udta_first));
        udta_first_mp4.extend_from_slice(&mdat);
        let scan_udta_first = scan_mp4_boxes(
            &mut Cursor::new(&udta_first_mp4),
            udta_first_mp4.len() as u64,
        )
        .unwrap();
        assert!(scan_udta_first.trak_after_udta);
        assert_eq!(scan_udta_first.simple_cover_stream_index(), None);

        // 3. Malformed box size (size = 4 < 8) returns InvalidHeader cleanly
        let mut malformed = ftyp.clone();
        malformed.extend_from_slice(&4u32.to_be_bytes());
        malformed.extend_from_slice(b"moov");
        let err = scan_mp4_boxes(&mut Cursor::new(&malformed), malformed.len() as u64).unwrap_err();
        assert!(matches!(err, ProbeParseError::InvalidHeader { .. }));

        // 4. Box with size = 0 (extends to EOF) terminates safely without looping
        let mut eof_box = ftyp;
        eof_box.extend_from_slice(&0u32.to_be_bytes());
        eof_box.extend_from_slice(b"mdat");
        eof_box.extend_from_slice(&[1, 2, 3, 4]);
        let scan_eof = scan_mp4_boxes(&mut Cursor::new(&eof_box), eof_box.len() as u64).unwrap();
        assert_eq!(scan_eof.mp4_faststart(), None);
        assert!(scan_eof.mdat_offset.is_some());
    }
}
