use ffbach_testkit::tuning::{TuningSuiteConfig, format_tuning_report, run_tuning_suite};

#[tokio::test]
#[ignore = "spawns multiple real ffmpeg batches across tuning scenarios"]
async fn tuning_harness_smoke() {
    let report = run_tuning_suite(&TuningSuiteConfig::quick())
        .await
        .expect("quick tuning suite must succeed");

    assert!(report.logical_cores >= 1);
    assert!(!report.measurements.is_empty());

    for m in &report.measurements {
        assert_eq!(m.failed, 0, "unexpected failed jobs in {m:?}");
        assert!(m.wall_secs.is_finite() && m.wall_secs > 0.0);
        assert!(m.realtime_x.is_finite() && m.realtime_x > 0.0);
        assert!(m.speedup_vs_j1.is_finite() && m.speedup_vs_j1 > 0.0);
    }

    let rendered = format_tuning_report(&report);
    assert!(rendered.contains("cpu_flac_48k"));
    assert!(rendered.contains("tail_hires_flac"));
    assert!(rendered.contains("io_wav_pcm"));
}
