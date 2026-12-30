use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::sync::{Arc, Mutex};

use ffbach_core::{IoEndpoint, RecommendationRule};
use ffbach_engine::{
    AudioProber, AuditDebugLog, AuditHooks, AuditOptions, LocalAudioProber, ProcessSupervisor,
    audit_endpoints, audit_endpoints_with_hooks,
};
use tempfile::TempDir;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

fn assert_ffmpeg_available() {
    let ok = StdCommand::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    assert!(
        ok,
        "ffmpeg must be available on PATH to run deep-audit E2E tests (run `cargo xtask check --fast` for offline unit tests)"
    );
}

fn run_lavfi(args: &[&str], out: &Path) {
    let mut cmd = StdCommand::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(args)
        .arg(out);
    let output = cmd.output().expect("spawn ffmpeg lavfi");
    assert!(
        output.status.success(),
        "lavfi generation failed for {}: {}",
        out.display(),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[tokio::test]
async fn deep_audit_engine_e2e_synthetic_signals() {
    assert_ffmpeg_available();

    let dir = TempDir::new().expect("tempdir");

    // 1. Dual-mono stereo file (identical L and R, 440 Hz tone at -6 dBFS).
    let dual_mono = dir.path().join("01_dual_mono.wav");
    run_lavfi(
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:r=48000:d=1.2,volume=0.5,pan=stereo|c0=c0|c1=c0",
            "-c:a",
            "pcm_s16le",
        ],
        &dual_mono,
    );

    // 2. True decorrelated stereo file (two independent pink noise seeds).
    let true_stereo = dir.path().join("02_true_stereo.wav");
    run_lavfi(
        &[
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=c=pink:r=48000:d=1.2:a=0.15:seed=11[l];\
             anoisesrc=c=pink:r=48000:d=1.2:a=0.15:seed=29[r];\
             [l][r]amerge=inputs=2",
            "-c:a",
            "pcm_s16le",
        ],
        &true_stereo,
    );

    // 3. Signal with strong DC offset (+0.15) + leading 1.2s silence.
    let dc_and_silence = dir.path().join("03_dc_silence.wav");
    run_lavfi(
        &[
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=mono:d=1.2[s];\
             aevalsrc=0.15+0.2*sin(2*PI*440*t):s=48000:d=1.2[a];\
             [s][a]concat=n=2:v=0:a=1",
            "-c:a",
            "pcm_s16le",
        ],
        &dc_and_silence,
    );

    // 4. Digitally silent file.
    let silent = dir.path().join("04_silent.wav");
    run_lavfi(
        &[
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=stereo:d=1.0",
            "-c:a",
            "pcm_s16le",
        ],
        &silent,
    );

    let supervisor = Arc::new(ProcessSupervisor::new());
    let prober: Arc<dyn AudioProber> =
        Arc::new(LocalAudioProber::new().with_process_supervisor(Arc::clone(&supervisor)));
    let endpoints = vec![
        IoEndpoint::local_path(&dual_mono),
        IoEndpoint::local_path(&true_stereo),
        IoEndpoint::local_path(&dc_and_silence),
        IoEndpoint::local_path(&silent),
    ];

    let (tx, mut rx) = mpsc::channel(16);
    let report = audit_endpoints(
        Arc::clone(&prober),
        PathBuf::from("ffmpeg"),
        endpoints.clone(),
        AuditOptions::new().with_max_concurrency(Some(2)),
        Arc::clone(&supervisor),
        CancellationToken::new(),
        Some(tx),
    )
    .await;

    assert!(!report.cancelled);
    assert_eq!(report.total_files, 4);
    assert_eq!(report.audited_files, 4);
    assert_eq!(report.error_count, 0);

    // Input order must be preserved despite parallel LPT execution.
    assert_eq!(report.files[0].endpoint, endpoints[0]);
    assert_eq!(report.files[1].endpoint, endpoints[1]);
    assert_eq!(report.files[2].endpoint, endpoints[2]);
    assert_eq!(report.files[3].endpoint, endpoints[3]);

    // Progress notifications received for all 4 files.
    let mut progress_count = 0usize;
    while rx.try_recv().is_ok() {
        progress_count += 1;
    }
    assert_eq!(progress_count, 4);

    // Dual-mono detection.
    let m_dual = &report.files[0].signal;
    assert!(m_dual.lufs.is_some());
    assert_eq!(m_dual.is_dual_mono, Some(true));
    assert!(m_dual.channel_similarity.unwrap_or(0.0) > 0.999);

    // Decorrelated stereo must NOT be flagged dual-mono.
    let m_stereo = &report.files[1].signal;
    assert_eq!(m_stereo.is_dual_mono, Some(false));
    assert!(m_stereo.channel_similarity.unwrap_or(1.0).abs() < 0.2);

    // DC offset + leading silence detection.
    let m_dc = &report.files[2].signal;
    assert!(
        m_dc.dc_offset.unwrap_or(0.0).abs() > 0.05,
        "expected DC offset > 0.05, got {:?}",
        m_dc.dc_offset
    );
    assert!(
        m_dc.silence.leading_secs >= 1.0,
        "expected leading silence >= 1.0s, got {:?}",
        m_dc.silence
    );

    // Digital silence detection.
    let m_silent = &report.files[3].signal;
    assert!(m_silent.is_silent);

    // Advisor recommendations cover DualMono, DcOffset, ExcessiveSilence, SilentAudio.
    let rules: Vec<RecommendationRule> = report.recommendations.iter().map(|r| r.rule).collect();
    assert!(rules.contains(&RecommendationRule::DualMono));
    assert!(rules.contains(&RecommendationRule::DcOffset));
    assert!(rules.contains(&RecommendationRule::ExcessiveSilence));
    assert!(rules.contains(&RecommendationRule::SilentAudio));

    // Debug mode emits both executed ffmpeg command and captured stderr via AuditHooks.
    let debug_logs: Arc<Mutex<Vec<AuditDebugLog>>> = Arc::new(Mutex::new(Vec::new()));
    let sink_logs = Arc::clone(&debug_logs);
    let debug_report = audit_endpoints_with_hooks(
        Arc::clone(&prober),
        PathBuf::from("ffmpeg"),
        vec![endpoints[0].clone()],
        AuditOptions::new().with_debug(true),
        Arc::clone(&supervisor),
        CancellationToken::new(),
        AuditHooks::new().with_debug_sink(Arc::new(move |entry| {
            sink_logs.lock().expect("lock debug logs").push(entry);
        })),
    )
    .await;
    assert_eq!(debug_report.audited_files, 1);
    assert_eq!(debug_report.error_count, 0);
    {
        let recorded = debug_logs.lock().expect("lock debug logs");
        assert!(
            recorded.iter().any(|log| log.endpoint == endpoints[0]
                && log.message.starts_with("command: ")
                && log.message.contains("-filter_complex")),
            "expected ffmpeg command debug log, got: {recorded:?}"
        );
        assert!(
            recorded.iter().any(|log| log.endpoint == endpoints[0]
                && log.message.starts_with("stderr:\n")
                && log.message.contains("Parsed_astats_")),
            "expected ffmpeg stderr debug log, got: {recorded:?}"
        );
    }

    // Pre-cancelled token returns immediately with cancelled == true.
    let cancel = CancellationToken::new();
    cancel.cancel();
    let cancelled_report = audit_endpoints(
        prober,
        PathBuf::from("ffmpeg"),
        endpoints,
        AuditOptions::new(),
        supervisor,
        cancel,
        None,
    )
    .await;
    assert!(cancelled_report.cancelled);
    assert_eq!(cancelled_report.audited_files, 0);
}
