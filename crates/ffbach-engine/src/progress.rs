//! Lightweight streaming parser for FFmpeg `-progress pipe:1` output.
//!
//! Reads stdout line-by-line with a bounded reused buffer (never buffering full process output),
//! extracting `out_time_us` (with `out_time_ms` fallback) and `speed` and emitting
//! [`BatchEvent::JobProgress`] snapshots on every `progress=continue|end` block without
//! blocking FFmpeg pipes or starving terminal lifecycle events on bounded channels.

use ffbach_core::BatchEvent;
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::process::ChildStdout;
use tokio::sync::mpsc;

/// Remaining channel slots reserved for terminal lifecycle events (`JobCompleted`, `JobFailed`,
/// `Warning`) so high-frequency `JobProgress` updates cannot fill an undrained bounded channel
/// and deadlock completion delivery.
const RESERVED_TERMINAL_SLOTS: usize = 2;

/// Maximum bytes accumulated for a single `-progress pipe:1` line before discarding that line
/// as malformed. Real FFmpeg progress lines are short `key=value` pairs (< 128 bytes).
const MAX_PROGRESS_LINE_BYTES: usize = 4096;

/// Parsed progress snapshot flushed on a `progress=continue` or `progress=end` boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProgressUpdate {
    /// Monotonically non-decreasing processed output audio timestamp in seconds.
    pub out_time_secs: f64,
    /// Instantaneous realtime speed multiplier (e.g. `68.4` for `68.4x`), when reported and > 0.
    pub speed: Option<f64>,
    /// `true` when FFmpeg emitted `progress=end`, `false` for `progress=continue`.
    pub is_end: bool,
}

/// Aggregated summary of FFmpeg `-progress pipe:1` output observed across a single pass.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct ProgressSummary {
    /// Highest processed output audio timestamp observed in seconds (`0.0` if none > 0).
    pub max_out_time_secs: f64,
    /// `true` if at least one progress block carried a numeric `out_time_us`/`out_time_ms`.
    pub saw_valid_timestamp: bool,
    /// `true` if FFmpeg emitted a `progress=end` terminator line.
    pub saw_progress_end: bool,
}

/// Stateful line-by-line parser for FFmpeg `-progress pipe:1` key/value blocks.
#[derive(Debug, Default, Clone)]
pub struct ProgressParser {
    out_time_us: Option<i64>,
    out_time_ms: Option<i64>,
    speed: Option<f64>,
    last_out_time_secs: f64,
    saw_valid_timestamp: bool,
    saw_progress_end: bool,
}

impl ProgressParser {
    /// Creates a new streaming parser starting at `0.0` seconds.
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds one line from FFmpeg `-progress pipe:1` output.
    ///
    /// Returns `Some(ProgressUpdate)` whenever a `progress=continue` or `progress=end` line
    /// completes a block that carried a valid timestamp (`out_time_us` or `out_time_ms`).
    pub fn feed_line(&mut self, line: &str) -> Option<ProgressUpdate> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }

        let (raw_key, raw_val) = trimmed.split_once('=')?;
        let key = raw_key.trim();
        let val = raw_val.trim();

        match key {
            "out_time_us" => {
                if let Some(us) = parse_microseconds(val) {
                    self.out_time_us = Some(us);
                }
                None
            }
            // Historical FFmpeg quirk: `out_time_ms` is also emitted in microseconds.
            "out_time_ms" => {
                if let Some(us) = parse_microseconds(val) {
                    self.out_time_ms = Some(us);
                }
                None
            }
            "speed" => {
                self.speed = parse_speed(val);
                None
            }
            "progress" => {
                let is_end = match val {
                    "continue" => false,
                    "end" => {
                        self.saw_progress_end = true;
                        true
                    }
                    _ => return None,
                };

                let raw_us = self.out_time_us.take().or_else(|| self.out_time_ms.take());
                self.out_time_ms = None;
                let speed = self.speed.take();

                let us = raw_us?;
                self.saw_valid_timestamp = true;
                let secs = if us <= 0 {
                    0.0
                } else {
                    (us as f64) / 1_000_000.0
                };
                let monotonic = secs.max(self.last_out_time_secs);
                self.last_out_time_secs = monotonic;

                Some(ProgressUpdate {
                    out_time_secs: monotonic,
                    speed,
                    is_end,
                })
            }
            _ => None,
        }
    }

    /// Returns the aggregated [`ProgressSummary`] observed so far.
    pub const fn summary(&self) -> ProgressSummary {
        ProgressSummary {
            max_out_time_secs: self.last_out_time_secs,
            saw_valid_timestamp: self.saw_valid_timestamp,
            saw_progress_end: self.saw_progress_end,
        }
    }
}

fn parse_microseconds(val: &str) -> Option<i64> {
    if val.is_empty() || val.eq_ignore_ascii_case("N/A") {
        return None;
    }
    val.parse::<i64>().ok()
}

fn parse_speed(val: &str) -> Option<f64> {
    if val.is_empty() || val.eq_ignore_ascii_case("N/A") {
        return None;
    }
    let numeric = val.trim_end_matches(['x', 'X']).trim();
    let parsed = numeric.parse::<f64>().ok()?;
    if parsed.is_finite() && parsed > 0.0 {
        Some(parsed)
    } else {
        None
    }
}

/// Streams FFmpeg `-progress pipe:1` output from `stdout` until EOF, emitting
/// [`BatchEvent::JobProgress`] updates without buffering full output or stalling the pipe,
/// and returning a [`ProgressSummary`] of the observed pass.
pub async fn stream_ffmpeg_progress(
    pipe: &mut Option<ChildStdout>,
    job_id: u64,
    pass: u8,
    events: &mpsc::Sender<BatchEvent>,
) -> ProgressSummary {
    let Some(stdout) = pipe.as_mut() else {
        return ProgressSummary::default();
    };
    stream_progress_reader(stdout, job_id, pass, events).await
}

pub(crate) async fn stream_progress_reader<R: AsyncRead + Unpin>(
    reader: R,
    job_id: u64,
    pass: u8,
    events: &mpsc::Sender<BatchEvent>,
) -> ProgressSummary {
    let mut buf_reader = BufReader::new(reader);
    let mut line_buf = Vec::with_capacity(128);
    let mut line_overflowed = false;
    let mut parser = ProgressParser::new();

    while let Ok(available) = buf_reader.fill_buf().await {
        if available.is_empty() {
            if !line_buf.is_empty() && !line_overflowed {
                emit_parsed_line(&mut parser, &line_buf, job_id, pass, events);
            }
            break;
        }

        if let Some(newline_pos) = available.iter().position(|&b| b == b'\n') {
            append_capped(
                &mut line_buf,
                &mut line_overflowed,
                &available[..newline_pos],
            );
            buf_reader.consume(newline_pos + 1);

            if !line_overflowed {
                emit_parsed_line(&mut parser, &line_buf, job_id, pass, events);
            }
            line_buf.clear();
            line_overflowed = false;
        } else {
            let len = available.len();
            append_capped(&mut line_buf, &mut line_overflowed, available);
            buf_reader.consume(len);
        }
    }

    parser.summary()
}

fn append_capped(line_buf: &mut Vec<u8>, overflowed: &mut bool, chunk: &[u8]) {
    if *overflowed {
        return;
    }
    if line_buf.len().saturating_add(chunk.len()) > MAX_PROGRESS_LINE_BYTES {
        *overflowed = true;
        line_buf.clear();
    } else {
        line_buf.extend_from_slice(chunk);
    }
}

fn emit_parsed_line(
    parser: &mut ProgressParser,
    line_bytes: &[u8],
    job_id: u64,
    pass: u8,
    events: &mpsc::Sender<BatchEvent>,
) {
    let line = String::from_utf8_lossy(line_bytes);
    if let Some(update) = parser.feed_line(&line)
        && events.capacity() > RESERVED_TERMINAL_SLOTS
    {
        let _ = events.try_send(BatchEvent::JobProgress {
            job_id,
            pass,
            out_time_secs: update.out_time_secs,
            speed: update.speed,
        });
    }
}

#[cfg(test)]
mod tests {
    use tokio::io::AsyncWriteExt;

    use super::*;

    #[test]
    fn progress_parser_emits_updates_for_continue_and_end_blocks() {
        let mut parser = ProgressParser::new();

        let lines = [
            "bitrate= 912.3kbits/s\r\n",
            "total_size=57123\r\n",
            "out_time_us=500000\r\n",
            "out_time_ms=500000\r\n",
            "out_time=00:00:00.500000\r\n",
            "speed= 68.4x\r\n",
            "progress=continue\r\n",
            "bitrate=N/A\n",
            "out_time_us=1250000\n",
            "speed= 120x\n",
            "progress=end\n",
        ];

        let mut updates = Vec::new();
        for line in lines {
            if let Some(u) = parser.feed_line(line) {
                updates.push(u);
            }
        }

        assert_eq!(updates.len(), 2);
        assert_eq!(
            updates[0],
            ProgressUpdate {
                out_time_secs: 0.5,
                speed: Some(68.4),
                is_end: false,
            }
        );
        assert_eq!(
            updates[1],
            ProgressUpdate {
                out_time_secs: 1.25,
                speed: Some(120.0),
                is_end: true,
            }
        );
    }

    #[test]
    fn progress_parser_handles_na_negative_malformed_and_monotonic_time() {
        let mut parser = ProgressParser::new();

        // Block 1: N/A timestamp -> skipped without emitting bogus progress.
        assert!(parser.feed_line("out_time_us=N/A").is_none());
        assert!(parser.feed_line("speed=N/A").is_none());
        assert!(parser.feed_line("progress=continue").is_none());

        // Block 2: negative timestamp clamps to 0.0 and speed=0x maps to None.
        assert!(parser.feed_line("out_time_us=-577014").is_none());
        assert!(parser.feed_line("speed=0x").is_none());
        assert_eq!(
            parser.feed_line("progress=continue"),
            Some(ProgressUpdate {
                out_time_secs: 0.0,
                speed: None,
                is_end: false,
            })
        );

        // Block 3: valid forward progress + malformed lines ignored.
        assert!(parser.feed_line("not_a_key_value_line").is_none());
        assert!(parser.feed_line("   ").is_none());
        assert!(parser.feed_line("out_time_us=2000000").is_none());
        assert!(parser.feed_line("speed= 42.5X").is_none());
        assert_eq!(
            parser.feed_line("progress=continue"),
            Some(ProgressUpdate {
                out_time_secs: 2.0,
                speed: Some(42.5),
                is_end: false,
            })
        );

        // Block 4: backward jitter is clamped monotonically + out_time_ms fallback works.
        assert!(parser.feed_line("out_time_ms=1500000").is_none());
        assert!(parser.feed_line("speed=N/A").is_none());
        assert_eq!(
            parser.feed_line("progress=end"),
            Some(ProgressUpdate {
                out_time_secs: 2.0,
                speed: None,
                is_end: true,
            })
        );
    }

    #[tokio::test]
    async fn stream_ffmpeg_progress_does_not_deadlock_on_full_bounded_channel() {
        // Channel capacity = 4 with undrained receiver: at most `4 - RESERVED_TERMINAL_SLOTS = 2`
        // progress events may be queued so terminal lifecycle events still have free slots.
        let (tx, mut rx) = mpsc::channel(4);
        let (mut writer, reader) = tokio::io::duplex(256);

        let write_task = tokio::spawn(async move {
            // Also inject one oversized malformed line to confirm bounded-memory skip.
            let mut oversized = vec![b'a'; MAX_PROGRESS_LINE_BYTES + 64];
            oversized.push(b'\n');
            writer.write_all(&oversized).await.unwrap();

            for i in 1..=20 {
                let block = format!(
                    "out_time_us={}\nspeed= 50.0x\nprogress=continue\n",
                    i * 100_000
                );
                writer.write_all(block.as_bytes()).await.unwrap();
            }
            writer
                .write_all(b"out_time_us=2500000\nspeed= 55.0x\nprogress=end\n")
                .await
                .unwrap();
            writer.shutdown().await.unwrap();
        });

        stream_progress_reader(reader, 9, 1, &tx).await;
        write_task.await.unwrap();

        // Must still have RESERVED_TERMINAL_SLOTS free for terminal events without draining!
        assert!(
            tx.capacity() >= RESERVED_TERMINAL_SLOTS,
            "expected at least {RESERVED_TERMINAL_SLOTS} free slots, got {}",
            tx.capacity()
        );
        tx.try_send(BatchEvent::JobCompleted {
            job_id: 9,
            elapsed_secs: 0.1,
            output_bytes: Some(1234),
        })
        .expect("terminal JobCompleted must fit without blocking");

        drop(tx);
        let mut progress_count = 0;
        let mut saw_completed = false;
        while let Some(ev) = rx.recv().await {
            match ev {
                BatchEvent::JobProgress {
                    job_id: 9, pass: 1, ..
                } => progress_count += 1,
                BatchEvent::JobCompleted { job_id: 9, .. } => saw_completed = true,
                other => panic!("unexpected event: {other:?}"),
            }
        }
        assert_eq!(progress_count, 4 - RESERVED_TERMINAL_SLOTS);
        assert!(saw_completed);
    }

    #[tokio::test]
    async fn progress_summary_tracks_zero_vs_positive_out_time() {
        let (tx, _rx) = mpsc::channel(16);

        // All-N/A progress stream (e.g. FFmpeg producing 0 output audio samples):
        let empty_stream = b"out_time_us=N/A\nspeed=N/A\nprogress=end\n";
        let empty_summary = stream_progress_reader(&empty_stream[..], 1, 1, &tx).await;
        assert_eq!(empty_summary.max_out_time_secs, 0.0);
        assert!(!empty_summary.saw_valid_timestamp);
        assert!(empty_summary.saw_progress_end);

        // Zero-timestamp stream:
        let zero_stream = b"out_time_us=0\nspeed=0x\nprogress=end\n";
        let zero_summary = stream_progress_reader(&zero_stream[..], 2, 1, &tx).await;
        assert_eq!(zero_summary.max_out_time_secs, 0.0);
        assert!(zero_summary.saw_valid_timestamp);
        assert!(zero_summary.saw_progress_end);

        // Valid positive stream:
        let valid_stream =
            b"out_time_us=250000\nspeed=40x\nprogress=continue\nout_time_us=1500000\nspeed=50x\nprogress=end\n";
        let valid_summary = stream_progress_reader(&valid_stream[..], 3, 1, &tx).await;
        assert_eq!(valid_summary.max_out_time_secs, 1.5);
        assert!(valid_summary.saw_valid_timestamp);
        assert!(valid_summary.saw_progress_end);
    }
}
