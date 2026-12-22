//! Parallel audio inspection and modal-combination anomaly detection powering `ffbach info`.
//!
//! Uses [`crate::probe_endpoints`] (native `lofty`/RIFF/MP4 header parsing on `spawn_blocking`
//! with supervised `ffprobe` fallback) to analyze batches concurrently, compute the modal
//! `(codec, sample_format, channels, sample_rate)` profile, and flag deviating files/fields.

use std::sync::Arc;
use std::time::Instant;

use ffbach_core::{AudioProbe, IoEndpoint};
pub use ffbach_core::{InfoAnomalies, ModalProfile, ModalSignature, compute_modal_profile};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::dispatcher::{detect_logical_cores, probe_endpoints};
use crate::engine::format_ffmpeg_stderr;
use crate::{AudioProber, ProbeError};

/// Options controlling [`inspect_endpoints`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct InfoOptions {
    /// Maximum concurrent probing tasks (`None` uses automatic `clamp(logical_cores, 2, 16)`).
    pub max_concurrency: Option<usize>,
}

impl InfoOptions {
    /// Creates default inspection options.
    pub const fn new() -> Self {
        Self {
            max_concurrency: None,
        }
    }

    /// Overrides maximum concurrent probing tasks.
    pub const fn with_max_concurrency(mut self, max_concurrency: Option<usize>) -> Self {
        self.max_concurrency = max_concurrency;
        self
    }

    /// Resolves the effective concurrency bound.
    pub fn resolved_concurrency(self) -> usize {
        self.max_concurrency
            .unwrap_or_else(|| detect_logical_cores().clamp(2, 16))
            .max(1)
    }
}

/// Successfully inspected audio entry in an [`InfoReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InfoFileEntry {
    pub endpoint: IoEndpoint,
    pub probe: AudioProbe,
    pub anomalies: InfoAnomalies,
    pub is_anomaly: bool,
}

/// Inspection failure entry for a single input that could not be probed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InfoErrorEntry {
    pub endpoint: IoEndpoint,
    pub error: String,
}

/// Structured, `Owned + Serde` report returned by [`inspect_endpoints`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InfoReport {
    pub total_files: usize,
    pub probed_files: usize,
    pub error_count: usize,
    pub anomaly_count: usize,
    pub elapsed_secs: f64,
    pub total_duration_secs: f64,
    pub total_size_bytes: u64,
    pub modal: Option<ModalProfile>,
    pub files: Vec<InfoFileEntry>,
    pub errors: Vec<InfoErrorEntry>,
    pub cancelled: bool,
}

pub(crate) fn format_probe_error_concise(err: &ProbeError, debug: bool) -> String {
    let raw = match err {
        ProbeError::UnsupportedEndpoint { .. } => "unsupported input endpoint",
        ProbeError::Cancelled { .. } => "probing cancelled",
        ProbeError::Io { message, .. }
        | ProbeError::Parse { message, .. }
        | ProbeError::FallbackFailed { message, .. } => message.as_str(),
    };
    format_ffmpeg_stderr(raw, debug)
}

/// Computes the batch modal profile and builds an [`InfoReport`] from ordered probe outcomes
/// purely in memory.
pub fn build_info_report(
    results: Vec<(IoEndpoint, Result<AudioProbe, ProbeError>)>,
    elapsed_secs: f64,
    cancelled: bool,
    debug: bool,
) -> InfoReport {
    let total_files = results.len();
    let mut probed_pairs: Vec<(IoEndpoint, AudioProbe)> = Vec::with_capacity(total_files);
    let mut errors: Vec<InfoErrorEntry> = Vec::new();

    for (endpoint, res) in results {
        match res {
            Ok(probe) => probed_pairs.push((endpoint, probe)),
            Err(err) => errors.push(InfoErrorEntry {
                endpoint,
                error: format_probe_error_concise(&err, debug),
            }),
        }
    }

    let probe_refs: Vec<&AudioProbe> = probed_pairs.iter().map(|(_, p)| p).collect();
    let modal = compute_modal_profile(&probe_refs);

    let mut total_duration_secs = 0.0f64;
    let mut total_size_bytes = 0u64;
    let mut anomaly_count = 0usize;
    let mut files = Vec::with_capacity(probed_pairs.len());

    for (endpoint, probe) in probed_pairs {
        if let Some(dur) = probe.duration_secs
            && dur.is_finite()
            && dur > 0.0
        {
            total_duration_secs += dur;
        }
        total_size_bytes = total_size_bytes.saturating_add(probe.file_size_bytes);

        let anomalies = InfoAnomalies::against_modal(&probe, modal.as_ref());
        let is_anomaly = anomalies.is_any();
        if is_anomaly {
            anomaly_count += 1;
        }
        files.push(InfoFileEntry {
            endpoint,
            probe,
            anomalies,
            is_anomaly,
        });
    }

    InfoReport {
        total_files,
        probed_files: files.len(),
        error_count: errors.len(),
        anomaly_count,
        elapsed_secs,
        total_duration_secs,
        total_size_bytes,
        modal,
        files,
        errors,
        cancelled,
    }
}

/// Probes `endpoints` concurrently via [`probe_endpoints`] and produces an [`InfoReport`] with
/// modal-combination anomaly detection while preserving input order.
pub async fn inspect_endpoints(
    prober: Arc<dyn AudioProber>,
    endpoints: Vec<IoEndpoint>,
    options: InfoOptions,
    cancel: CancellationToken,
    debug: bool,
) -> InfoReport {
    let started = Instant::now();
    let concurrency = options.resolved_concurrency();
    let results = probe_endpoints(prober, endpoints, concurrency, cancel.clone()).await;
    let elapsed_secs = started.elapsed().as_secs_f64();
    build_info_report(results, elapsed_secs, cancel.is_cancelled(), debug)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use async_trait::async_trait;
    use ffbach_core::{ProbeSource, SampleFormat};

    use super::*;

    fn make_probe(
        codec: &str,
        sample_format: Option<SampleFormat>,
        channels: u16,
        sample_rate: u32,
        duration_secs: Option<f64>,
        file_size_bytes: u64,
    ) -> AudioProbe {
        AudioProbe {
            codec: codec.to_string(),
            is_lossy: sample_format.is_none(),
            container: codec.to_string(),
            sample_rate,
            channels,
            channel_layout: None,
            sample_format,
            bitrate_bps: None,
            duration_secs,
            file_size_bytes,
            has_video_track: false,
            cover_art: None,
            mp4_faststart: None,
            probe_source: ProbeSource::Native,
        }
    }

    #[test]
    fn modal_profile_majority_tie_single_and_empty() {
        // Empty
        assert_eq!(compute_modal_profile(&[]), None);

        // Single file -> trivially its own modal profile, 0 anomalies
        let p_flac_48 = make_probe(
            "flac",
            Some(SampleFormat::Int(24)),
            2,
            48_000,
            Some(10.0),
            1000,
        );
        let single_modal = compute_modal_profile(&[&p_flac_48]).expect("single file modal");
        assert_eq!(single_modal.count, 1);
        assert_eq!(single_modal.total, 1);
        assert!(!InfoAnomalies::against_modal(&p_flac_48, Some(&single_modal)).is_any());

        // Clear majority: 3x FLAC 24b 2ch 48k vs 1x WAV 16b 1ch 44.1k
        let p_wav_44 = make_probe(
            "pcm_s16le",
            Some(SampleFormat::Int(16)),
            1,
            44_100,
            Some(5.0),
            500,
        );
        let p_flac_96 = make_probe(
            "FLAC",
            Some(SampleFormat::Int(24)),
            2,
            96_000,
            Some(8.0),
            2000,
        );

        let majority =
            compute_modal_profile(&[&p_flac_48, &p_flac_48, &p_wav_44, &p_flac_96]).unwrap();
        assert_eq!(majority.signature.codec, "flac");
        assert_eq!(
            majority.signature.sample_format,
            Some(SampleFormat::Int(24))
        );
        assert_eq!(majority.signature.channels, 2);
        assert_eq!(majority.signature.sample_rate, 48_000);
        assert_eq!(majority.count, 2);
        assert_eq!(majority.total, 4);

        let a_ok = InfoAnomalies::against_modal(&p_flac_48, Some(&majority));
        assert!(!a_ok.is_any());
        assert!(a_ok.deviating_fields().is_empty());

        let a_rate_only = InfoAnomalies::against_modal(&p_flac_96, Some(&majority));
        assert!(a_rate_only.is_any());
        assert!(
            !a_rate_only.codec,
            "codec comparison must be case-insensitive"
        );
        assert!(!a_rate_only.sample_format);
        assert!(!a_rate_only.channels);
        assert!(a_rate_only.sample_rate);
        assert_eq!(a_rate_only.deviating_fields(), vec!["sample_rate"]);

        let a_all = InfoAnomalies::against_modal(&p_wav_44, Some(&majority));
        assert_eq!(
            a_all.deviating_fields(),
            vec!["codec", "bit_depth", "channels", "sample_rate"]
        );

        // Strict tie (2 vs 2) -> None (no arbitrary anomaly flagging)
        assert_eq!(
            compute_modal_profile(&[&p_flac_48, &p_flac_48, &p_wav_44, &p_wav_44]),
            None
        );

        // All unique (1 vs 1 vs 1) -> None
        assert_eq!(
            compute_modal_profile(&[&p_flac_48, &p_wav_44, &p_flac_96]),
            None
        );
    }

    struct MockProber {
        responses: Mutex<HashMap<String, Result<AudioProbe, ProbeError>>>,
    }

    #[async_trait]
    impl AudioProber for MockProber {
        async fn probe(&self, endpoint: &IoEndpoint) -> Result<AudioProbe, ProbeError> {
            let key = endpoint
                .as_local_path()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default();
            let guard = self.responses.lock().unwrap();
            guard.get(&key).cloned().unwrap_or_else(|| {
                Err(ProbeError::Io {
                    endpoint: endpoint.clone(),
                    message: "not found in mock".to_string(),
                })
            })
        }
    }

    #[tokio::test]
    async fn inspect_endpoints_parallel_order_errors_and_cancel() {
        let ep1 = IoEndpoint::local_path("a.flac");
        let ep2 = IoEndpoint::local_path("b.wav");
        let ep3 = IoEndpoint::local_path("c.flac");
        let ep_bad = IoEndpoint::local_path("corrupt.wav");

        let p_flac = make_probe(
            "flac",
            Some(SampleFormat::Int(24)),
            2,
            48_000,
            Some(3.5),
            4000,
        );
        let p_wav = make_probe(
            "pcm_s16le",
            Some(SampleFormat::Int(16)),
            1,
            44_100,
            Some(1.5),
            2000,
        );

        let mut map = HashMap::new();
        map.insert("a.flac".to_string(), Ok(p_flac.clone()));
        map.insert("b.wav".to_string(), Ok(p_wav));
        map.insert("c.flac".to_string(), Ok(p_flac));
        map.insert(
            "corrupt.wav".to_string(),
            Err(ProbeError::Parse {
                endpoint: ep_bad.clone(),
                message: "invalid RIFF header".to_string(),
            }),
        );

        let prober: Arc<dyn AudioProber> = Arc::new(MockProber {
            responses: Mutex::new(map),
        });

        let report = inspect_endpoints(
            Arc::clone(&prober),
            vec![ep1.clone(), ep2.clone(), ep3.clone(), ep_bad.clone()],
            InfoOptions::new().with_max_concurrency(Some(4)),
            CancellationToken::new(),
            false,
        )
        .await;

        assert!(!report.cancelled);
        assert_eq!(report.total_files, 4);
        assert_eq!(report.probed_files, 3);
        assert_eq!(report.error_count, 1);
        assert_eq!(report.anomaly_count, 1);
        assert!((report.total_duration_secs - 8.5).abs() < 1e-9);
        assert_eq!(report.total_size_bytes, 10_000);

        // Input order preserved for probed entries.
        assert_eq!(report.files[0].endpoint, ep1);
        assert!(!report.files[0].is_anomaly);
        assert_eq!(report.files[1].endpoint, ep2);
        assert!(report.files[1].is_anomaly);
        assert_eq!(report.files[2].endpoint, ep3);
        assert!(!report.files[2].is_anomaly);

        assert_eq!(report.errors.len(), 1);
        assert_eq!(report.errors[0].endpoint, ep_bad);
        assert!(report.errors[0].error.contains("invalid RIFF header"));

        // Serde round-trip check.
        let json = serde_json::to_string(&report).expect("InfoReport must serialize");
        let parsed: InfoReport = serde_json::from_str(&json).expect("InfoReport must deserialize");
        assert_eq!(parsed, report);

        // Pre-cancelled token returns promptly with cancelled == true.
        let cancel = CancellationToken::new();
        cancel.cancel();
        let cancelled_report =
            inspect_endpoints(prober, vec![ep1, ep2], InfoOptions::new(), cancel, false).await;
        assert!(cancelled_report.cancelled);
        assert_eq!(cancelled_report.total_files, 0);
    }
}
