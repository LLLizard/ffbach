//! Pure NDJSON (`--events jsonl`) event stream contracts and serialization helpers.
//!
//! Converts runtime [`BatchEvent`] values (including [`BatchSummary`] in
//! [`BatchEvent::BatchFinished`]) into a flat, versioned, single-line JSON wire format designed
//! for CI pipelines, external GUIs, and AI agents without breaking the existing [`BatchEvent`]
//! Serde representation.

use serde::{Deserialize, Serialize};

use crate::contracts::{BatchEvent, BatchSummary, IoEndpoint};

/// Current schema version stamped on every NDJSON [`EventRecord`].
pub const EVENT_STREAM_SCHEMA_VERSION: u32 = 1;

/// Versioned, self-describing NDJSON event record emitted by `--events jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventRecord {
    /// Wire schema version (currently [`EVENT_STREAM_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Flat, internally tagged event payload (`"event": "<snake_case>"`).
    #[serde(flatten)]
    pub payload: EventPayload,
}

/// Internally tagged NDJSON payload corresponding 1-to-1 with [`BatchEvent`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
#[non_exhaustive]
pub enum EventPayload {
    BatchStarted {
        total_jobs: usize,
        total_weight: f64,
    },
    JobStarted {
        job_id: u64,
        source: String,
        destination: String,
    },
    JobProgress {
        job_id: u64,
        /// Pass number (`1` for single-pass or measurement pass, `2` for 2-pass linear loudnorm).
        pass: u8,
        out_time_secs: f64,
        speed: Option<f64>,
    },
    JobCompleted {
        job_id: u64,
        elapsed_secs: f64,
        output_bytes: Option<u64>,
    },
    JobSkipped {
        job_id: u64,
        reason: String,
    },
    JobFailed {
        job_id: u64,
        error: String,
    },
    Warning {
        job_id: Option<u64>,
        message: String,
    },
    BatchFinished {
        summary: BatchSummary,
    },
}

fn sanitize_non_negative_f64(value: f64) -> f64 {
    if value.is_finite() && value >= 0.0 {
        value
    } else {
        0.0
    }
}

fn sanitize_optional_non_negative_f64(value: Option<f64>) -> Option<f64> {
    value.filter(|v| v.is_finite() && *v >= 0.0)
}

fn sanitize_summary(summary: &BatchSummary) -> BatchSummary {
    BatchSummary {
        total: summary.total,
        converted: summary.converted,
        stream_copied: summary.stream_copied,
        skipped: summary.skipped,
        failed: summary.failed,
        elapsed_secs: sanitize_non_negative_f64(summary.elapsed_secs),
        input_bytes: summary.input_bytes,
        output_bytes: summary.output_bytes,
    }
}

fn endpoint_to_string(endpoint: &IoEndpoint) -> String {
    match endpoint.as_local_path() {
        Some(path) => path.to_string_lossy().into_owned(),
        None => format!("{endpoint:?}"),
    }
}

impl EventRecord {
    /// Builds a versioned [`EventRecord`] from a runtime [`BatchEvent`], sanitizing non-finite
    /// floats so every serialized record is strictly valid JSON.
    pub fn from_batch_event(event: &BatchEvent) -> Self {
        let payload = match event {
            BatchEvent::BatchStarted {
                total_jobs,
                total_weight,
            } => EventPayload::BatchStarted {
                total_jobs: *total_jobs,
                total_weight: sanitize_non_negative_f64(*total_weight),
            },
            BatchEvent::JobStarted {
                job_id,
                source,
                destination,
            } => EventPayload::JobStarted {
                job_id: *job_id,
                source: endpoint_to_string(source),
                destination: endpoint_to_string(destination),
            },
            BatchEvent::JobProgress {
                job_id,
                pass,
                out_time_secs,
                speed,
            } => EventPayload::JobProgress {
                job_id: *job_id,
                pass: *pass,
                out_time_secs: sanitize_non_negative_f64(*out_time_secs),
                speed: sanitize_optional_non_negative_f64(*speed),
            },
            BatchEvent::JobCompleted {
                job_id,
                elapsed_secs,
                output_bytes,
            } => EventPayload::JobCompleted {
                job_id: *job_id,
                elapsed_secs: sanitize_non_negative_f64(*elapsed_secs),
                output_bytes: *output_bytes,
            },
            BatchEvent::JobSkipped { job_id, reason } => EventPayload::JobSkipped {
                job_id: *job_id,
                reason: reason.clone(),
            },
            BatchEvent::JobFailed { job_id, error } => EventPayload::JobFailed {
                job_id: *job_id,
                error: error.clone(),
            },
            BatchEvent::Warning { job_id, message } => EventPayload::Warning {
                job_id: *job_id,
                message: message.clone(),
            },
            BatchEvent::BatchFinished { summary } => EventPayload::BatchFinished {
                summary: sanitize_summary(summary),
            },
        };

        Self {
            schema_version: EVENT_STREAM_SCHEMA_VERSION,
            payload,
        }
    }

    /// Converts this NDJSON record back into a domain [`BatchEvent`].
    pub fn to_batch_event(&self) -> BatchEvent {
        match &self.payload {
            EventPayload::BatchStarted {
                total_jobs,
                total_weight,
            } => BatchEvent::BatchStarted {
                total_jobs: *total_jobs,
                total_weight: *total_weight,
            },
            EventPayload::JobStarted {
                job_id,
                source,
                destination,
            } => BatchEvent::JobStarted {
                job_id: *job_id,
                source: IoEndpoint::local_path(source),
                destination: IoEndpoint::local_path(destination),
            },
            EventPayload::JobProgress {
                job_id,
                pass,
                out_time_secs,
                speed,
            } => BatchEvent::JobProgress {
                job_id: *job_id,
                pass: *pass,
                out_time_secs: *out_time_secs,
                speed: *speed,
            },
            EventPayload::JobCompleted {
                job_id,
                elapsed_secs,
                output_bytes,
            } => BatchEvent::JobCompleted {
                job_id: *job_id,
                elapsed_secs: *elapsed_secs,
                output_bytes: *output_bytes,
            },
            EventPayload::JobSkipped { job_id, reason } => BatchEvent::JobSkipped {
                job_id: *job_id,
                reason: reason.clone(),
            },
            EventPayload::JobFailed { job_id, error } => BatchEvent::JobFailed {
                job_id: *job_id,
                error: error.clone(),
            },
            EventPayload::Warning { job_id, message } => BatchEvent::Warning {
                job_id: *job_id,
                message: message.clone(),
            },
            EventPayload::BatchFinished { summary } => BatchEvent::BatchFinished {
                summary: summary.clone(),
            },
        }
    }

    /// Serializes this record as a compact, single-line JSON string (without a trailing newline).
    pub fn to_jsonl_line(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Parses a single NDJSON line back into an [`EventRecord`].
    pub fn from_jsonl_line(line: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(line)
    }
}

impl From<&BatchEvent> for EventRecord {
    fn from(event: &BatchEvent) -> Self {
        Self::from_batch_event(event)
    }
}

/// Encodes a [`BatchEvent`] directly into a compact, single-line NDJSON string (without trailing
/// newline).
pub fn format_batch_event_jsonl(event: &BatchEvent) -> Result<String, serde_json::Error> {
    EventRecord::from_batch_event(event).to_jsonl_line()
}

/// Parses a single NDJSON line into an [`EventRecord`].
pub fn parse_event_jsonl_line(line: &str) -> Result<EventRecord, serde_json::Error> {
    EventRecord::from_jsonl_line(line)
}

#[cfg(test)]
mod tests {
    use serde::de::DeserializeOwned;

    use super::*;

    fn assert_boundary_contract<T>()
    where
        T: 'static + Clone + Send + Sync + Serialize + DeserializeOwned,
    {
    }

    #[test]
    fn event_record_contracts_are_owned_send_sync_serde() {
        assert_boundary_contract::<EventRecord>();
        assert_boundary_contract::<EventPayload>();
    }

    #[test]
    fn event_record_roundtrips_all_batch_event_variants_and_single_line_jsonl() {
        let cases: Vec<(BatchEvent, &str)> = vec![
            (
                BatchEvent::BatchStarted {
                    total_jobs: 4,
                    total_weight: 42.5,
                },
                "batch_started",
            ),
            (
                BatchEvent::JobStarted {
                    job_id: 1,
                    source: IoEndpoint::local_path("in/track 01.wav"),
                    destination: IoEndpoint::local_path("out/track 01.flac"),
                },
                "job_started",
            ),
            (
                BatchEvent::JobProgress {
                    job_id: 1,
                    pass: 2,
                    out_time_secs: 6.25,
                    speed: Some(38.4),
                },
                "job_progress",
            ),
            (
                BatchEvent::JobCompleted {
                    job_id: 1,
                    elapsed_secs: 0.35,
                    output_bytes: Some(128_000),
                },
                "job_completed",
            ),
            (
                BatchEvent::JobSkipped {
                    job_id: 2,
                    reason: "destination already exists".to_string(),
                },
                "job_skipped",
            ),
            (
                BatchEvent::JobFailed {
                    job_id: 3,
                    error: "invalid data found when processing input".to_string(),
                },
                "job_failed",
            ),
            (
                BatchEvent::Warning {
                    job_id: Some(1),
                    message: "libsoxr unavailable".to_string(),
                },
                "warning",
            ),
            (
                BatchEvent::BatchFinished {
                    summary: BatchSummary {
                        total: 4,
                        converted: 1,
                        stream_copied: 1,
                        skipped: 1,
                        failed: 1,
                        elapsed_secs: 1.25,
                        input_bytes: 500_000,
                        output_bytes: 250_000,
                    },
                },
                "batch_finished",
            ),
        ];

        for (event, expected_tag) in cases {
            let line = format_batch_event_jsonl(&event).expect("encode JSONL line");
            assert!(
                !line.contains('\n') && !line.contains('\r'),
                "NDJSON line must be single-line: {line}"
            );

            let raw: serde_json::Value =
                serde_json::from_str(&line).expect("parse JSONL line as JSON value");
            assert_eq!(
                raw.get("schema_version")
                    .and_then(serde_json::Value::as_u64),
                Some(u64::from(EVENT_STREAM_SCHEMA_VERSION))
            );
            assert_eq!(
                raw.get("event").and_then(serde_json::Value::as_str),
                Some(expected_tag),
                "unexpected event tag in {line}"
            );

            let decoded = parse_event_jsonl_line(&line).expect("decode EventRecord");
            assert_eq!(decoded.schema_version, EVENT_STREAM_SCHEMA_VERSION);
            assert_eq!(decoded.to_batch_event(), event);
        }
    }

    #[test]
    fn event_record_sanitizes_non_finite_floats_and_escapes_multiline_strings() {
        let progress = BatchEvent::JobProgress {
            job_id: 7,
            pass: 1,
            out_time_secs: f64::NAN,
            speed: Some(f64::INFINITY),
        };
        let progress_line = format_batch_event_jsonl(&progress).expect("encode non-finite floats");
        let decoded_progress =
            parse_event_jsonl_line(&progress_line).expect("sanitized float line must decode");
        assert_eq!(
            decoded_progress.payload,
            EventPayload::JobProgress {
                job_id: 7,
                pass: 1,
                out_time_secs: 0.0,
                speed: None,
            }
        );

        let finished = BatchEvent::BatchFinished {
            summary: BatchSummary {
                total: 1,
                elapsed_secs: f64::NEG_INFINITY,
                ..BatchSummary::default()
            },
        };
        let finished_line = format_batch_event_jsonl(&finished).expect("encode finished");
        let decoded_finished =
            parse_event_jsonl_line(&finished_line).expect("decode sanitized finished");
        assert_eq!(
            decoded_finished.payload,
            EventPayload::BatchFinished {
                summary: BatchSummary {
                    total: 1,
                    elapsed_secs: 0.0,
                    ..BatchSummary::default()
                }
            }
        );

        let multiline = BatchEvent::JobFailed {
            job_id: 9,
            error: "line 1\nline 2\r\nline 3".to_string(),
        };
        let multiline_line = format_batch_event_jsonl(&multiline).expect("encode multiline error");
        assert!(
            !multiline_line.contains('\n') && !multiline_line.contains('\r'),
            "multiline error must be escaped into a single NDJSON line: {multiline_line}"
        );
        let decoded_multiline =
            parse_event_jsonl_line(&multiline_line).expect("decode multiline error");
        assert_eq!(decoded_multiline.to_batch_event(), multiline);
    }
}
