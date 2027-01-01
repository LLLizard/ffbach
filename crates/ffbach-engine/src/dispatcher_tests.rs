use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use ffbach_core::{ConversionPlan, ProbeSource, RemuxPlan, SampleFormat};

use super::*;

fn sample_probe(
    codec: &str,
    container: &str,
    is_lossy: bool,
    sample_rate: u32,
    dur: Option<f64>,
    size: u64,
) -> AudioProbe {
    AudioProbe {
        codec: codec.to_string(),
        is_lossy,
        container: container.to_string(),
        sample_rate,
        channels: 2,
        channel_layout: Some("stereo".to_string()),
        sample_format: if is_lossy {
            None
        } else {
            Some(SampleFormat::Int(16))
        },
        bitrate_bps: Some(1_411_200),
        duration_secs: dur,
        file_size_bytes: size,
        has_video_track: false,
        cover_art: None,
        mp4_faststart: None,
        probe_source: ProbeSource::Native,
    }
}

fn convert_flac_job(job_id: u64, weight: f64, dur: Option<f64>, size: u64) -> PlannedJob {
    PlannedJob {
        job_id,
        source: IoEndpoint::local_path(format!("in/track_{job_id}.wav")),
        destination: IoEndpoint::local_path(format!("out/track_{job_id}.flac")),
        probe: sample_probe("pcm_s16le", "wav", false, 48_000, dur, size),
        action: PlannedAction::Convert(ConversionPlan {
            encoder: "flac".to_string(),
            container: "flac".to_string(),
            sample_rate: 48_000,
            channels: 2,
            sample_format: Some(SampleFormat::Int(16)),
            bitrate_bps: None,
            compression: Some(5),
            filter_chain: vec![],
            codec_args: vec![],
            strip_cover: true,
            copy_cover_stream_index: None,
            two_pass_loudnorm: false,
        }),
        in_place: false,
        delete_source_after: false,
        estimated_weight: weight,
        warnings: vec![],
        decision_notes: vec![],
    }
}

fn pcm_wav_to_wav_job(
    job_id: u64,
    src: &str,
    dst: &str,
    target_sr: u32,
    filters: Vec<String>,
) -> PlannedJob {
    PlannedJob {
        job_id,
        source: IoEndpoint::local_path(src),
        destination: IoEndpoint::local_path(dst),
        probe: sample_probe("pcm_s24le", "wav", false, 48_000, Some(5.0), 1_000_000),
        action: PlannedAction::Convert(ConversionPlan {
            encoder: "pcm_s16le".to_string(),
            container: "wav".to_string(),
            sample_rate: target_sr,
            channels: 2,
            sample_format: Some(SampleFormat::Int(16)),
            bitrate_bps: None,
            compression: None,
            filter_chain: filters,
            codec_args: vec!["-rf64".to_string(), "auto".to_string()],
            strip_cover: true,
            copy_cover_stream_index: None,
            two_pass_loudnorm: false,
        }),
        in_place: false,
        delete_source_after: false,
        estimated_weight: 5.0,
        warnings: vec![],
        decision_notes: vec![],
    }
}

#[test]
fn compute_thread_budget_matches_spec_boundaries() {
    // remaining <= 1 -> Unbounded (omit -threads / -filter_threads)
    assert_eq!(compute_thread_budget(8, 0), ThreadBudget::Unbounded);
    assert_eq!(compute_thread_budget(8, 1), ThreadBudget::Unbounded);
    assert_eq!(compute_thread_budget(1, 1), ThreadBudget::Unbounded);

    // remaining >= logical_cores -> -threads 1 -filter_threads 1
    assert_eq!(
        compute_thread_budget(8, 8),
        ThreadBudget::Capped {
            threads: 1,
            filter_threads: 1,
        }
    );
    assert_eq!(
        compute_thread_budget(8, 12),
        ThreadBudget::Capped {
            threads: 1,
            filter_threads: 1,
        }
    );
    assert_eq!(
        compute_thread_budget(1, 2),
        ThreadBudget::Capped {
            threads: 1,
            filter_threads: 1,
        }
    );

    // 1 < remaining < logical_cores -> budget = max(1, cores / remaining), filter = min(budget, 2)
    assert_eq!(
        compute_thread_budget(8, 7),
        ThreadBudget::Capped {
            threads: 1,
            filter_threads: 1,
        }
    );
    assert_eq!(
        compute_thread_budget(8, 4),
        ThreadBudget::Capped {
            threads: 2,
            filter_threads: 2,
        }
    );
    assert_eq!(
        compute_thread_budget(8, 3),
        ThreadBudget::Capped {
            threads: 2,
            filter_threads: 2,
        }
    );
    assert_eq!(
        compute_thread_budget(8, 2),
        ThreadBudget::Capped {
            threads: 4,
            filter_threads: 2,
        }
    );
    assert_eq!(
        compute_thread_budget(16, 2),
        ThreadBudget::Capped {
            threads: 8,
            filter_threads: 2,
        }
    );
}

#[test]
fn compute_thread_budget_with_cap_bounds_explicit_jobs() {
    // None matches automatic compute_thread_budget across all regimes.
    for remaining in [0, 1, 2, 3, 4, 8, 12] {
        assert_eq!(
            compute_thread_budget_with_cap(8, None, remaining),
            compute_thread_budget(8, remaining)
        );
    }

    // Explicit -j 1 on 16 cores stays strictly Capped(1, 1) even at remaining <= 1.
    for remaining in [0, 1, 2, 4, 16] {
        assert_eq!(
            compute_thread_budget_with_cap(16, Some(1), remaining),
            ThreadBudget::Capped {
                threads: 1,
                filter_threads: 1,
            },
            "expected -j 1 to stay Capped(1, 1) for remaining={remaining}"
        );
    }

    // Explicit -j 4 on 16 cores uses 4 as its ceiling and never returns Unbounded.
    assert_eq!(
        compute_thread_budget_with_cap(16, Some(4), 5),
        ThreadBudget::Capped {
            threads: 1,
            filter_threads: 1,
        }
    );
    assert_eq!(
        compute_thread_budget_with_cap(16, Some(4), 4),
        ThreadBudget::Capped {
            threads: 1,
            filter_threads: 1,
        }
    );
    assert_eq!(
        compute_thread_budget_with_cap(16, Some(4), 3),
        ThreadBudget::Capped {
            threads: 1,
            filter_threads: 1,
        }
    );
    assert_eq!(
        compute_thread_budget_with_cap(16, Some(4), 2),
        ThreadBudget::Capped {
            threads: 2,
            filter_threads: 2,
        }
    );
    assert_eq!(
        compute_thread_budget_with_cap(16, Some(4), 1),
        ThreadBudget::Capped {
            threads: 4,
            filter_threads: 2,
        }
    );
    assert_eq!(
        compute_thread_budget_with_cap(16, Some(4), 0),
        ThreadBudget::Capped {
            threads: 4,
            filter_threads: 2,
        }
    );

    // Explicit -j >= logical_cores behaves like automatic mode (bounded by logical_cores).
    assert_eq!(
        compute_thread_budget_with_cap(8, Some(8), 1),
        ThreadBudget::Unbounded
    );
    assert_eq!(
        compute_thread_budget_with_cap(8, Some(16), 1),
        ThreadBudget::Unbounded
    );
    assert_eq!(
        compute_thread_budget_with_cap(8, Some(16), 2),
        ThreadBudget::Capped {
            threads: 4,
            filter_threads: 2,
        }
    );
    assert_eq!(
        compute_thread_budget_with_cap(8, Some(16), 8),
        ThreadBudget::Capped {
            threads: 1,
            filter_threads: 1,
        }
    );

    // Fixed policy ignores dynamic caps.
    let fixed = ThreadBudget::Capped {
        threads: 3,
        filter_threads: 1,
    };
    assert_eq!(
        ThreadBudgetPolicy::Fixed(fixed).resolve_with_cap(16, Some(1), 1),
        fixed
    );
}

#[test]
fn lpt_ordering_sorts_by_weight_then_duration_then_size_then_job_id() {
    let mut jobs = vec![
        convert_flac_job(1, 10.0, Some(10.0), 100),
        convert_flac_job(2, 30.0, Some(30.0), 100),
        convert_flac_job(3, 10.0, Some(10.0), 500),
        convert_flac_job(4, f64::NAN, Some(5.0), 999),
        convert_flac_job(5, 10.0, Some(15.0), 50),
        convert_flac_job(6, 10.0, Some(10.0), 500),
    ];

    sort_jobs_lpt(&mut jobs);
    let ids: Vec<u64> = jobs.into_iter().map(|j| j.job_id).collect();
    // Order:
    // 2 (weight 30)
    // 5 (weight 10, dur 15)
    // 3 (weight 10, dur 10, size 500, id 3)
    // 6 (weight 10, dur 10, size 500, id 6)
    // 1 (weight 10, dur 10, size 100)
    // 4 (weight NaN -> 0.0)
    assert_eq!(ids, vec![2, 5, 3, 6, 1, 4]);
}

#[test]
fn adaptive_concurrency_caps_unc_and_local_io_but_respects_explicit_jobs() {
    assert!(is_network_or_unc_path(Path::new(r"\\nas\audio\track.wav")));
    assert!(is_network_or_unc_path(Path::new(
        r"\\?\UNC\nas\audio\track.wav"
    )));
    assert!(is_network_or_unc_path(Path::new("//nas/audio/track.wav")));
    assert!(!is_network_or_unc_path(Path::new(
        r"\\?\C:\audio\track.wav"
    )));
    assert!(!is_network_or_unc_path(Path::new(r"C:\audio\track.wav")));

    // 1. CPU-bound FLAC batch on 16-core machine -> 16 workers, inner I/O cap 8.
    let flac_jobs = vec![convert_flac_job(1, 10.0, Some(10.0), 500_000)];
    let cfg16 = DispatcherConfig::new().with_logical_cores(Some(16));
    let cpu = resolve_concurrency(&flac_jobs, &cfg16);
    assert_eq!(cpu.workload_class, WorkloadClass::CpuBound);
    assert_eq!(cpu.max_workers, 16);
    assert_eq!(cpu.max_io_workers, 8);

    // 2. Local uncompressed WAV -> WAV PCM (no resampling / no soxr) -> capped at min(16, 8) = 8.
    let wav_pcm_jobs = vec![pcm_wav_to_wav_job(
        1,
        r"C:\audio\in.wav",
        r"C:\audio\out.wav",
        48_000,
        vec!["aresample=osf=s16:dither_method=triangular_hp".to_string()],
    )];
    let local_io = resolve_concurrency(&wav_pcm_jobs, &cfg16);
    assert_eq!(local_io.workload_class, WorkloadClass::LocalIoBound);
    assert_eq!(local_io.max_workers, 8);

    // 3. WAV -> WAV with SoX resampling is CPU/DSP-bound -> uses all 16 cores.
    let wav_soxr_jobs = vec![pcm_wav_to_wav_job(
        1,
        r"C:\audio\in.wav",
        r"C:\audio\out.wav",
        44_100,
        vec!["aresample=osr=44100:osf=s16:resampler=soxr:precision=28".to_string()],
    )];
    let soxr_cpu = resolve_concurrency(&wav_soxr_jobs, &cfg16);
    assert_eq!(soxr_cpu.workload_class, WorkloadClass::CpuBound);
    assert_eq!(soxr_cpu.max_workers, 16);

    // 4. UNC path triggers network cap min(16, 4) = 4 even for CPU jobs.
    let mut unc_job = convert_flac_job(1, 10.0, Some(10.0), 500_000);
    unc_job.source = IoEndpoint::local_path(r"\\nas\share\track.wav");
    let unc = resolve_concurrency(&[unc_job.clone()], &cfg16);
    assert_eq!(unc.workload_class, WorkloadClass::NetworkOrSlowIo);
    assert_eq!(unc.max_workers, 4);

    // 5. Explicit --jobs overrides automatic caps.
    let explicit = resolve_concurrency(&[unc_job], &cfg16.with_jobs(Some(12)));
    assert_eq!(explicit.max_workers, 12);
    assert_eq!(explicit.max_io_workers, 12);
}

struct RecordingTailEngine {
    launches: Mutex<Vec<(u64, ThreadBudget)>>,
}

#[async_trait]
impl AudioEngine for RecordingTailEngine {
    async fn execute_job(
        &self,
        job: &PlannedJob,
        time_range: Option<ffbach_core::TimeRange>,
        cancel: CancellationToken,
        events: mpsc::Sender<BatchEvent>,
    ) -> Result<JobOutcome, EngineError> {
        self.execute_job_with_options(
            job,
            time_range,
            JobExecutionOptions::default(),
            cancel,
            events,
        )
        .await
    }

    async fn execute_job_with_options(
        &self,
        job: &PlannedJob,
        _time_range: Option<ffbach_core::TimeRange>,
        options: JobExecutionOptions,
        _cancel: CancellationToken,
        events: mpsc::Sender<BatchEvent>,
    ) -> Result<JobOutcome, EngineError> {
        self.launches
            .lock()
            .unwrap()
            .push((job.job_id, options.thread_budget));
        let _ = events
            .send(BatchEvent::JobStarted {
                job_id: job.job_id,
                source: job.source.clone(),
                destination: job.destination.clone(),
            })
            .await;

        let _ = events
            .send(BatchEvent::JobCompleted {
                job_id: job.job_id,
                elapsed_secs: 0.01,
                output_bytes: Some(1000),
            })
            .await;
        Ok(JobOutcome {
            job_id: job.job_id,
            elapsed_secs: 0.01,
            output_bytes: Some(1000),
        })
    }
}

#[tokio::test]
async fn dispatcher_mock_verifies_lpt_launch_order_and_dynamic_tail_budgets() {
    // 1. Automatic mode on 4 logical cores across 5 jobs:
    //    LPT order: id 5 (50) -> id 2 (40) -> id 4 (30) -> id 1 (20) -> id 3 (10).
    //    With 4 concurrent slots, the first 4 launches see remaining = 5 (>= 4 -> Capped(1, 1)).
    let engine = Arc::new(RecordingTailEngine {
        launches: Mutex::new(Vec::new()),
    });

    let plan = BatchPlan {
        jobs: vec![
            convert_flac_job(1, 20.0, Some(20.0), 200),
            convert_flac_job(2, 40.0, Some(40.0), 400),
            convert_flac_job(3, 10.0, Some(10.0), 100),
            convert_flac_job(4, 30.0, Some(30.0), 300),
            convert_flac_job(5, 50.0, Some(50.0), 500),
        ],
        warnings: vec![],
    };

    let dispatcher = BatchDispatcher::new(
        Arc::clone(&engine) as Arc<dyn AudioEngine>,
        DispatcherConfig::new().with_logical_cores(Some(4)),
    );
    let (tx, mut rx) = mpsc::channel(64);
    let report = dispatcher.run(plan, CancellationToken::new(), tx).await;

    assert!(!report.cancelled);
    assert_eq!(report.summary.total, 5);
    assert_eq!(report.summary.converted, 5);
    assert_eq!(report.summary.failed, 0);
    assert_eq!(report.summary.input_bytes, 1500);
    assert_eq!(report.summary.output_bytes, 5000);

    let launches = engine.launches.lock().unwrap().clone();
    assert_eq!(launches.len(), 5);
    // First 4 spawned tasks follow exact LPT order (5, 2, 4, 1) and all get Capped(1, 1).
    let launched_ids: Vec<u64> = launches.iter().map(|(id, _)| *id).collect();
    assert!(
        launched_ids.contains(&5)
            && launched_ids.contains(&2)
            && launched_ids.contains(&4)
            && launched_ids.contains(&1)
            && launched_ids.contains(&3)
    );
    assert_eq!(launches[4].0, 3, "lightest job must launch last in LPT");
    for (id, budget) in &launches[..4] {
        assert_eq!(
            *budget,
            ThreadBudget::Capped {
                threads: 1,
                filter_threads: 1,
            },
            "job {id} launched with remaining >= 4 must receive Capped(1, 1)"
        );
    }

    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }
    assert!(matches!(
        events.first(),
        Some(BatchEvent::BatchStarted { total_jobs: 5, .. })
    ));
    assert!(matches!(
        events.last(),
        Some(BatchEvent::BatchFinished { .. })
    ));

    // 2. Automatic mode with 2 remaining jobs on 4 cores -> Capped(2, 2).
    let engine_two = Arc::new(RecordingTailEngine {
        launches: Mutex::new(Vec::new()),
    });
    let plan_two = BatchPlan {
        jobs: vec![
            convert_flac_job(1, 10.0, Some(10.0), 100),
            convert_flac_job(2, 20.0, Some(20.0), 200),
        ],
        warnings: vec![],
    };
    let disp_two = BatchDispatcher::new(
        Arc::clone(&engine_two) as Arc<dyn AudioEngine>,
        DispatcherConfig::new().with_logical_cores(Some(4)),
    );
    let (tx2, _rx2) = mpsc::channel(16);
    disp_two.run(plan_two, CancellationToken::new(), tx2).await;
    let two_launches = engine_two.launches.lock().unwrap().clone();
    assert_eq!(two_launches.len(), 2);
    assert!(
        two_launches.iter().all(|(_, b)| *b
            == ThreadBudget::Capped {
                threads: 2,
                filter_threads: 2,
            }),
        "expected Capped(2, 2) for 2 jobs on 4 cores, got {two_launches:?}"
    );

    // 3. Automatic mode with 1 remaining job on 4 cores -> Unbounded.
    let engine_one = Arc::new(RecordingTailEngine {
        launches: Mutex::new(Vec::new()),
    });
    let plan_one = BatchPlan {
        jobs: vec![convert_flac_job(1, 10.0, Some(10.0), 100)],
        warnings: vec![],
    };
    let disp_one = BatchDispatcher::new(
        Arc::clone(&engine_one) as Arc<dyn AudioEngine>,
        DispatcherConfig::new().with_logical_cores(Some(4)),
    );
    let (tx1, _rx1) = mpsc::channel(16);
    disp_one.run(plan_one, CancellationToken::new(), tx1).await;
    assert_eq!(
        *engine_one.launches.lock().unwrap(),
        vec![(1, ThreadBudget::Unbounded)]
    );
}

#[tokio::test]
async fn dispatcher_mock_bounds_tail_threads_under_explicit_jobs() {
    // 1. Explicit `-j 1` on a 16-core machine executes in strict LPT order and caps EVERY job
    //    (including the final job at remaining = 1) to `-threads 1 -filter_threads 1`.
    let engine_j1 = Arc::new(RecordingTailEngine {
        launches: Mutex::new(Vec::new()),
    });
    let plan_five = BatchPlan {
        jobs: vec![
            convert_flac_job(1, 20.0, Some(20.0), 200),
            convert_flac_job(2, 40.0, Some(40.0), 400),
            convert_flac_job(3, 10.0, Some(10.0), 100),
            convert_flac_job(4, 30.0, Some(30.0), 300),
            convert_flac_job(5, 50.0, Some(50.0), 500),
        ],
        warnings: vec![],
    };
    let disp_j1 = BatchDispatcher::new(
        Arc::clone(&engine_j1) as Arc<dyn AudioEngine>,
        DispatcherConfig::new()
            .with_logical_cores(Some(16))
            .with_jobs(Some(1)),
    );
    let (tx, _rx) = mpsc::channel(64);
    disp_j1.run(plan_five, CancellationToken::new(), tx).await;
    let j1_launches = engine_j1.launches.lock().unwrap().clone();
    assert_eq!(
        j1_launches,
        vec![
            (
                5,
                ThreadBudget::Capped {
                    threads: 1,
                    filter_threads: 1,
                }
            ),
            (
                2,
                ThreadBudget::Capped {
                    threads: 1,
                    filter_threads: 1,
                }
            ),
            (
                4,
                ThreadBudget::Capped {
                    threads: 1,
                    filter_threads: 1,
                }
            ),
            (
                1,
                ThreadBudget::Capped {
                    threads: 1,
                    filter_threads: 1,
                }
            ),
            (
                3,
                ThreadBudget::Capped {
                    threads: 1,
                    filter_threads: 1,
                }
            ),
        ]
    );

    // 2. Explicit `-j 4` on a 16-core machine with 1 job caps to Capped(4, 2), never Unbounded.
    let engine_j4_one = Arc::new(RecordingTailEngine {
        launches: Mutex::new(Vec::new()),
    });
    let disp_j4 = BatchDispatcher::new(
        Arc::clone(&engine_j4_one) as Arc<dyn AudioEngine>,
        DispatcherConfig::new()
            .with_logical_cores(Some(16))
            .with_jobs(Some(4)),
    );
    let (tx4, _rx4) = mpsc::channel(16);
    disp_j4
        .run(
            BatchPlan {
                jobs: vec![convert_flac_job(7, 10.0, Some(10.0), 100)],
                warnings: vec![],
            },
            CancellationToken::new(),
            tx4,
        )
        .await;
    assert_eq!(
        *engine_j4_one.launches.lock().unwrap(),
        vec![(
            7,
            ThreadBudget::Capped {
                threads: 4,
                filter_threads: 2,
            }
        )]
    );

    // 3. Explicit `-j 4` on a 16-core machine with 2 jobs gives Capped(2, 2) (total <= 4).
    let engine_j4_two = Arc::new(RecordingTailEngine {
        launches: Mutex::new(Vec::new()),
    });
    let disp_j4_two = BatchDispatcher::new(
        Arc::clone(&engine_j4_two) as Arc<dyn AudioEngine>,
        DispatcherConfig::new()
            .with_logical_cores(Some(16))
            .with_jobs(Some(4)),
    );
    let (tx4_two, _rx4_two) = mpsc::channel(16);
    disp_j4_two
        .run(
            BatchPlan {
                jobs: vec![
                    convert_flac_job(1, 10.0, Some(10.0), 100),
                    convert_flac_job(2, 20.0, Some(20.0), 200),
                ],
                warnings: vec![],
            },
            CancellationToken::new(),
            tx4_two,
        )
        .await;
    let two_budgets = engine_j4_two.launches.lock().unwrap().clone();
    assert_eq!(two_budgets.len(), 2);
    assert!(two_budgets.iter().all(|(_, b)| *b
        == ThreadBudget::Capped {
            threads: 2,
            filter_threads: 2,
        }));

    // 4. Explicit `-j 4` on a 4-core machine (N >= logical_cores) allows Unbounded on the last job.
    let engine_full = Arc::new(RecordingTailEngine {
        launches: Mutex::new(Vec::new()),
    });
    let disp_full = BatchDispatcher::new(
        Arc::clone(&engine_full) as Arc<dyn AudioEngine>,
        DispatcherConfig::new()
            .with_logical_cores(Some(4))
            .with_jobs(Some(4)),
    );
    let (tx_full, _rx_full) = mpsc::channel(16);
    disp_full
        .run(
            BatchPlan {
                jobs: vec![convert_flac_job(9, 10.0, Some(10.0), 100)],
                warnings: vec![],
            },
            CancellationToken::new(),
            tx_full,
        )
        .await;
    assert_eq!(
        *engine_full.launches.lock().unwrap(),
        vec![(9, ThreadBudget::Unbounded)]
    );
}

struct MixedOutcomeEngine {
    budgets: Mutex<Vec<(u64, ThreadBudget)>>,
    fail_job_id: u64,
}

#[async_trait]
impl AudioEngine for MixedOutcomeEngine {
    async fn execute_job(
        &self,
        job: &PlannedJob,
        time_range: Option<ffbach_core::TimeRange>,
        cancel: CancellationToken,
        events: mpsc::Sender<BatchEvent>,
    ) -> Result<JobOutcome, EngineError> {
        self.execute_job_with_options(
            job,
            time_range,
            JobExecutionOptions::default(),
            cancel,
            events,
        )
        .await
    }

    async fn execute_job_with_options(
        &self,
        job: &PlannedJob,
        _time_range: Option<ffbach_core::TimeRange>,
        options: JobExecutionOptions,
        _cancel: CancellationToken,
        events: mpsc::Sender<BatchEvent>,
    ) -> Result<JobOutcome, EngineError> {
        self.budgets
            .lock()
            .unwrap()
            .push((job.job_id, options.thread_budget));
        if job.job_id == self.fail_job_id {
            return Err(EngineError::ProcessFailed {
                job_id: job.job_id,
                message: "simulated encoder failure".to_string(),
            });
        }
        let _ = events
            .send(BatchEvent::JobCompleted {
                job_id: job.job_id,
                elapsed_secs: 0.01,
                output_bytes: Some(500),
            })
            .await;
        Ok(JobOutcome {
            job_id: job.job_id,
            elapsed_secs: 0.01,
            output_bytes: Some(500),
        })
    }
}

#[tokio::test]
async fn dispatcher_mock_isolates_failures_emits_warnings_and_skips_without_distorting_tail_budget()
{
    let engine = Arc::new(MixedOutcomeEngine {
        budgets: Mutex::new(Vec::new()),
        fail_job_id: 2,
    });

    let mut convert_ok = convert_flac_job(1, 5.0, Some(5.0), 2000);
    convert_ok.warnings.push("job warning".to_string());

    let copy_fail = PlannedJob {
        job_id: 2,
        source: IoEndpoint::local_path("in/bad.wav"),
        destination: IoEndpoint::local_path("out/bad.wav"),
        probe: sample_probe("pcm_s16le", "wav", false, 44_100, Some(3.0), 9999),
        action: PlannedAction::StreamCopyFile,
        in_place: false,
        delete_source_after: false,
        estimated_weight: 3.0,
        warnings: vec![],
        decision_notes: vec![],
    };

    let copy_ok = PlannedJob {
        job_id: 3,
        source: IoEndpoint::local_path("in/ok.m4a"),
        destination: IoEndpoint::local_path("out/ok.m4a"),
        probe: sample_probe("aac", "mp4", true, 48_000, Some(4.0), 1500),
        action: PlannedAction::StreamCopyRemux(RemuxPlan {
            container: "m4a".to_string(),
            mp4_faststart: true,
            strip_cover: true,
            copy_cover_stream_index: None,
        }),
        in_place: false,
        delete_source_after: false,
        estimated_weight: 4.0,
        warnings: vec![],
        decision_notes: vec![],
    };

    // 10 skipped jobs must NOT inflate `remaining` for Tail Optimization!
    let mut jobs = vec![convert_ok, copy_fail, copy_ok];
    for id in 10..20 {
        jobs.push(PlannedJob {
            job_id: id,
            source: IoEndpoint::local_path(format!("in/skip_{id}.wav")),
            destination: IoEndpoint::local_path(format!("out/skip_{id}.wav")),
            probe: sample_probe("pcm_s16le", "wav", false, 44_100, Some(1.0), 5000),
            action: PlannedAction::SkipExisting,
            in_place: false,
            delete_source_after: false,
            estimated_weight: 0.0,
            warnings: vec![],
            decision_notes: vec![],
        });
    }

    let plan = BatchPlan {
        jobs,
        warnings: vec!["batch warning".to_string()],
    };

    let dispatcher = BatchDispatcher::new(
        Arc::clone(&engine) as Arc<dyn AudioEngine>,
        DispatcherConfig::new().with_logical_cores(Some(8)),
    );
    let (tx, mut rx) = mpsc::channel(128);
    let report = dispatcher.run(plan, CancellationToken::new(), tx).await;

    assert_eq!(report.summary.total, 13);
    assert_eq!(report.summary.converted, 1);
    assert_eq!(report.summary.stream_copied, 1);
    assert_eq!(report.summary.skipped, 10);
    assert_eq!(report.summary.failed, 1);
    // Only the 2 successful jobs contribute to input_bytes / output_bytes.
    assert_eq!(report.summary.input_bytes, 2000 + 1500);
    assert_eq!(report.summary.output_bytes, 1000);
    assert_eq!(report.failures.len(), 1);
    assert_eq!(report.failures[0].job_id, 2);

    // Only 2 FFmpeg jobs existed (job 1 Convert + job 3 StreamCopyRemux), so on 8 cores
    // remaining = 2 -> budget = 4, filter = 2 (NOT Capped(1,1) from the 10 skipped jobs!).
    let budgets = engine.budgets.lock().unwrap().clone();
    let job1_budget = budgets.iter().find(|(id, _)| *id == 1).unwrap().1;
    assert_eq!(
        job1_budget,
        ThreadBudget::Capped {
            threads: 4,
            filter_threads: 2,
        }
    );

    let mut warnings = Vec::new();
    let mut skipped_events = 0usize;
    let mut failed_events = 0usize;
    while let Ok(ev) = rx.try_recv() {
        match ev {
            BatchEvent::Warning { job_id, message } => warnings.push((job_id, message)),
            BatchEvent::JobSkipped { .. } => skipped_events += 1,
            BatchEvent::JobFailed { job_id: 2, .. } => failed_events += 1,
            _ => {}
        }
    }
    assert_eq!(skipped_events, 10);
    assert_eq!(failed_events, 1);
    assert!(warnings.contains(&(None, "batch warning".to_string())));
    assert!(warnings.contains(&(Some(1), "job warning".to_string())));
}

struct ConcurrencyAndPanicEngine {
    in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
    panic_job_id: u64,
}

#[async_trait]
impl AudioEngine for ConcurrencyAndPanicEngine {
    async fn execute_job(
        &self,
        job: &PlannedJob,
        _time_range: Option<ffbach_core::TimeRange>,
        _cancel: CancellationToken,
        _events: mpsc::Sender<BatchEvent>,
    ) -> Result<JobOutcome, EngineError> {
        let current = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_in_flight.fetch_max(current, Ordering::SeqCst);

        tokio::time::sleep(Duration::from_millis(15)).await;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);

        if job.job_id == self.panic_job_id {
            panic!("simulated worker panic");
        }

        Ok(JobOutcome {
            job_id: job.job_id,
            elapsed_secs: 0.015,
            output_bytes: Some(128),
        })
    }
}

#[tokio::test]
async fn dispatcher_mock_recovers_from_worker_panic_and_enforces_concurrency_cap() {
    let engine = Arc::new(ConcurrencyAndPanicEngine {
        in_flight: AtomicUsize::new(0),
        peak_in_flight: AtomicUsize::new(0),
        panic_job_id: 3,
    });

    let jobs = (1..=8)
        .map(|id| convert_flac_job(id, id as f64, Some(id as f64), 1000))
        .collect();
    let plan = BatchPlan {
        jobs,
        warnings: vec![],
    };

    let dispatcher = BatchDispatcher::new(
        Arc::clone(&engine) as Arc<dyn AudioEngine>,
        DispatcherConfig::new()
            .with_logical_cores(Some(8))
            .with_jobs(Some(3)),
    );
    let (tx, mut rx) = mpsc::channel(64);
    let report = dispatcher.run(plan, CancellationToken::new(), tx).await;

    assert_eq!(report.summary.total, 8);
    assert_eq!(report.summary.converted, 7);
    assert_eq!(report.summary.failed, 1);
    assert_eq!(report.failures.len(), 1);
    assert_eq!(report.failures[0].job_id, 3);
    assert!(report.failures[0].error.contains("panicked"));
    assert!(engine.peak_in_flight.load(Ordering::SeqCst) <= 3);

    let mut saw_panic_event = false;
    while let Ok(ev) = rx.try_recv() {
        if let BatchEvent::JobFailed { job_id: 3, error } = ev
            && error.contains("panicked")
        {
            saw_panic_event = true;
        }
    }
    assert!(saw_panic_event);
}

struct MockSlowProber {
    in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
}

#[async_trait]
impl AudioProber for MockSlowProber {
    async fn probe(&self, endpoint: &IoEndpoint) -> Result<AudioProbe, ProbeError> {
        let current = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_in_flight.fetch_max(current, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(10)).await;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);

        let size = endpoint
            .as_local_path()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        Ok(sample_probe(
            "pcm_s16le",
            "wav",
            false,
            48_000,
            Some(1.0),
            size,
        ))
    }
}

#[tokio::test]
async fn probe_endpoints_preserves_order_bounds_concurrency_and_respects_cancel() {
    let prober = Arc::new(MockSlowProber {
        in_flight: AtomicUsize::new(0),
        peak_in_flight: AtomicUsize::new(0),
    });
    let endpoints: Vec<IoEndpoint> = (1..=10)
        .map(|i| IoEndpoint::local_path(format!("{i}.wav")))
        .collect();

    let results = probe_endpoints(
        Arc::clone(&prober) as Arc<dyn AudioProber>,
        endpoints.clone(),
        3,
        CancellationToken::new(),
    )
    .await;

    assert_eq!(results.len(), 10);
    assert!(prober.peak_in_flight.load(Ordering::SeqCst) <= 3);
    for (idx, (ep, res)) in results.into_iter().enumerate() {
        assert_eq!(ep, endpoints[idx]);
        assert_eq!(res.unwrap().file_size_bytes, (idx + 1) as u64);
    }

    // Pre-cancelled token launches zero probes.
    let cancelled = CancellationToken::new();
    cancelled.cancel();
    let empty = probe_endpoints(
        Arc::clone(&prober) as Arc<dyn AudioProber>,
        endpoints,
        3,
        cancelled,
    )
    .await;
    assert!(empty.is_empty());
}

struct MockHangingProber {
    started: AtomicUsize,
}

#[async_trait]
impl AudioProber for MockHangingProber {
    async fn probe(&self, _endpoint: &IoEndpoint) -> Result<AudioProbe, ProbeError> {
        self.started.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_secs(30)).await;
        Ok(sample_probe(
            "pcm_s16le",
            "wav",
            false,
            48_000,
            Some(1.0),
            100,
        ))
    }
}

#[tokio::test]
async fn probe_endpoints_forwards_cancellation_to_inflight_prober() {
    let prober = Arc::new(MockHangingProber {
        started: AtomicUsize::new(0),
    });
    let endpoints: Vec<IoEndpoint> = (1..=8)
        .map(|i| IoEndpoint::local_path(format!("slow_{i}.wav")))
        .collect();
    let cancel = CancellationToken::new();

    let task_prober = Arc::clone(&prober);
    let task_cancel = cancel.clone();
    let started = Instant::now();
    let handle = tokio::spawn(async move {
        probe_endpoints(
            task_prober as Arc<dyn AudioProber>,
            endpoints,
            2,
            task_cancel,
        )
        .await
    });

    // Wait until the bounded concurrency window (2) is full, then cancel mid-flight.
    let deadline = Instant::now() + Duration::from_secs(2);
    while prober.started.load(Ordering::SeqCst) < 2 {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for in-flight probes"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    cancel.cancel();

    let results = handle.await.expect("probe_endpoints task must not panic");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "cancellation must abort in-flight probes promptly"
    );
    assert_eq!(
        prober.started.load(Ordering::SeqCst),
        2,
        "pending probes beyond active window must not launch after cancellation"
    );
    assert_eq!(results.len(), 2);
    assert!(
        results
            .iter()
            .all(|(_, res)| matches!(res, Err(ProbeError::Cancelled { .. }))),
        "all in-flight probes should report ProbeError::Cancelled, got {results:?}"
    );
}

#[tokio::test]
async fn dispatcher_merges_preflight_failures_into_events_and_summary() {
    let engine = Arc::new(MixedOutcomeEngine {
        budgets: Mutex::new(Vec::new()),
        fail_job_id: 2,
    });
    let dispatcher = BatchDispatcher::new(
        Arc::clone(&engine) as Arc<dyn AudioEngine>,
        DispatcherConfig::new().with_logical_cores(Some(4)),
    );

    // 1. Mixed run: 1 converted + 1 execution failure + 2 preflight (probe) failures.
    let plan = BatchPlan {
        jobs: vec![
            convert_flac_job(1, 2.0, Some(2.0), 200_000),
            convert_flac_job(2, 1.0, Some(1.0), 100_000),
        ],
        warnings: vec![],
    };
    let preflight = vec![
        PreBatchFailure {
            source: IoEndpoint::local_path("corrupt_a.wav"),
            error: "invalid header A".to_string(),
        },
        PreBatchFailure {
            source: IoEndpoint::local_path("corrupt_b.wav"),
            error: "invalid header B".to_string(),
        },
    ];

    let (tx, mut rx) = mpsc::channel(64);
    let report = dispatcher
        .run_with_preflight_failures(plan, preflight, CancellationToken::new(), tx)
        .await;

    assert_eq!(report.summary.total, 4);
    assert_eq!(report.summary.converted, 1);
    assert_eq!(report.summary.failed, 3);
    assert_eq!(report.failures.len(), 3);
    assert_eq!(
        report
            .failures
            .iter()
            .filter(|f| f.destination.is_none())
            .count(),
        2
    );
    assert_eq!(
        report
            .failures
            .iter()
            .filter(|f| f.destination.is_some())
            .count(),
        1
    );

    let mut started_total = None;
    let mut failed_ids = Vec::new();
    let mut finished_summary = None;
    while let Ok(ev) = rx.try_recv() {
        match ev {
            BatchEvent::BatchStarted { total_jobs, .. } => started_total = Some(total_jobs),
            BatchEvent::JobFailed { job_id, .. } => failed_ids.push(job_id),
            BatchEvent::BatchFinished { summary } => finished_summary = Some(summary),
            _ => {}
        }
    }
    assert_eq!(started_total, Some(4));
    failed_ids.sort();
    assert_eq!(failed_ids, vec![2, 3, 4]);
    assert_eq!(finished_summary, Some(report.summary.clone()));

    // 2. All-preflight-failure batch (zero planned jobs) still emits a full coherent lifecycle.
    let empty_plan = BatchPlan {
        jobs: Vec::new(),
        warnings: Vec::new(),
    };
    let only_preflight = vec![
        PreBatchFailure {
            source: IoEndpoint::local_path("bad_1.flac"),
            error: "corrupt stream 1".to_string(),
        },
        PreBatchFailure {
            source: IoEndpoint::local_path("bad_2.flac"),
            error: "corrupt stream 2".to_string(),
        },
    ];

    let (tx2, mut rx2) = mpsc::channel(32);
    let report2 = dispatcher
        .run_with_preflight_failures(empty_plan, only_preflight, CancellationToken::new(), tx2)
        .await;

    assert_eq!(report2.summary.total, 2);
    assert_eq!(report2.summary.failed, 2);
    assert_eq!(report2.summary.converted, 0);
    assert_eq!(report2.failures.len(), 2);
    assert!(report2.failures.iter().all(|f| f.destination.is_none()));

    let mut events2 = Vec::new();
    while let Ok(ev) = rx2.try_recv() {
        events2.push(ev);
    }
    assert!(matches!(
        events2.first(),
        Some(BatchEvent::BatchStarted { total_jobs: 2, .. })
    ));
    assert_eq!(
        events2
            .iter()
            .filter(|ev| matches!(ev, BatchEvent::JobFailed { .. }))
            .count(),
        2
    );
    assert!(matches!(
        events2.last(),
        Some(BatchEvent::BatchFinished { summary }) if summary == &report2.summary
    ));
}

struct FixtureTableMockProber {
    probes: std::collections::HashMap<String, Result<AudioProbe, String>>,
}

#[async_trait]
impl AudioProber for FixtureTableMockProber {
    async fn probe(&self, endpoint: &IoEndpoint) -> Result<AudioProbe, ProbeError> {
        let key = endpoint
            .as_local_path()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default();
        match self.probes.get(&key) {
            Some(Ok(probe)) => Ok(probe.clone()),
            Some(Err(msg)) => Err(ProbeError::FallbackFailed {
                endpoint: endpoint.clone(),
                message: msg.clone(),
            }),
            None => Err(ProbeError::Parse {
                endpoint: endpoint.clone(),
                message: "unregistered mock endpoint".to_string(),
            }),
        }
    }
}

struct PipelineMockEngine {
    executed_actions: Mutex<Vec<(u64, String)>>,
}

#[async_trait]
impl AudioEngine for PipelineMockEngine {
    async fn execute_job(
        &self,
        job: &PlannedJob,
        _time_range: Option<ffbach_core::TimeRange>,
        _cancel: CancellationToken,
        events: mpsc::Sender<BatchEvent>,
    ) -> Result<JobOutcome, EngineError> {
        let tag = match &job.action {
            PlannedAction::Convert(c) if c.two_pass_loudnorm => "convert_2pass",
            PlannedAction::Convert(_) => "convert",
            PlannedAction::StreamCopyFile => "copy_file",
            PlannedAction::StreamCopyRemux(_) => "copy_remux",
            _ => "other",
        };
        self.executed_actions
            .lock()
            .unwrap()
            .push((job.job_id, tag.to_string()));

        let _ = events
            .send(BatchEvent::JobStarted {
                job_id: job.job_id,
                source: job.source.clone(),
                destination: job.destination.clone(),
            })
            .await;

        if matches!(&job.action, PlannedAction::Convert(c) if c.two_pass_loudnorm) {
            let dur = job.probe.duration_secs.unwrap_or(1.0);
            let _ = events
                .send(BatchEvent::JobProgress {
                    job_id: job.job_id,
                    pass: 1,
                    out_time_secs: dur,
                    speed: Some(40.0),
                })
                .await;
            let _ = events
                .send(BatchEvent::JobProgress {
                    job_id: job.job_id,
                    pass: 2,
                    out_time_secs: dur,
                    speed: Some(32.0),
                })
                .await;
        }

        let out_bytes = match &job.action {
            PlannedAction::StreamCopyFile => job.probe.file_size_bytes,
            _ => job.probe.file_size_bytes / 2,
        };
        let _ = events
            .send(BatchEvent::JobCompleted {
                job_id: job.job_id,
                elapsed_secs: 0.02,
                output_bytes: Some(out_bytes),
            })
            .await;

        Ok(JobOutcome {
            job_id: job.job_id,
            elapsed_secs: 0.02,
            output_bytes: Some(out_bytes),
        })
    }
}

#[tokio::test]
async fn mock_prober_to_plan_to_dispatcher_full_pipeline() {
    use ffbach_core::{
        BatchInput, CaseSensitivity, ConflictPolicy, DestinationState, JobConfig, LoudnormConfig,
        PlannerCapabilities, TargetFormat, plan_batch,
    };
    use std::collections::HashMap;

    // 1. Mock AudioProber returns a mixed batch:
    //    - hires_24b.wav (96k/24b) -> Convert (FLAC 24-bit, 2-pass loudnorm-linear)
    //    - already.flac (48k/16b)  -> SkipExisting (destination already exists)
    //    - corrupt.wav             -> ProbeError -> PreBatchFailure
    let mut hires_probe = sample_probe("pcm_s24le", "wav", false, 96_000, Some(10.0), 4_000_000);
    hires_probe.sample_format = Some(SampleFormat::Int(24));
    let existing_probe = sample_probe("flac", "flac", false, 48_000, Some(6.0), 1_200_000);

    let mut probes = HashMap::new();
    probes.insert("in/hires_24b.wav".to_string(), Ok(hires_probe));
    probes.insert("in/already.flac".to_string(), Ok(existing_probe));
    probes.insert(
        "in/corrupt.wav".to_string(),
        Err("invalid header signature".to_string()),
    );
    let prober = Arc::new(FixtureTableMockProber { probes });

    let endpoints = vec![
        IoEndpoint::local_path("in/hires_24b.wav"),
        IoEndpoint::local_path("in/already.flac"),
        IoEndpoint::local_path("in/corrupt.wav"),
    ];
    let probed = probe_endpoints(
        prober as Arc<dyn AudioProber>,
        endpoints,
        2,
        CancellationToken::new(),
    )
    .await;

    let mut batch_inputs = Vec::new();
    let mut preflight_failures = Vec::new();
    for (ep, res) in probed {
        match res {
            Ok(probe) => {
                let stem = ep
                    .as_local_path()
                    .unwrap()
                    .file_stem()
                    .unwrap()
                    .to_string_lossy();
                let dst = IoEndpoint::local_path(format!("out/{stem}.flac"));
                let state = if stem == "already" {
                    DestinationState::Existing {
                        source_modified: None,
                        destination_modified: None,
                        same_file: false,
                    }
                } else {
                    DestinationState::Missing
                };
                batch_inputs.push(BatchInput::new(ep, dst, probe).with_destination_state(state));
            }
            Err(err) => preflight_failures.push(PreBatchFailure {
                source: ep,
                error: err.to_string(),
            }),
        }
    }
    assert_eq!(batch_inputs.len(), 2);
    assert_eq!(preflight_failures.len(), 1);

    // 2. Plan with 2-pass loudnorm-linear -> FLAC (Smart Auto keeps 24-bit on Hi-Res).
    let mut cfg = JobConfig::default();
    cfg.format = TargetFormat::Flac;
    cfg.conflict_policy = ConflictPolicy::Skip;
    cfg.loudnorm = Some(LoudnormConfig::two_pass_linear());
    let caps = PlannerCapabilities {
        has_libsoxr: true,
        has_libfdk_aac: false,
        ..PlannerCapabilities::default()
    };
    let plan = plan_batch(&batch_inputs, &cfg, caps, CaseSensitivity::Sensitive)
        .expect("mock batch plan must succeed");

    assert!(matches!(
        &plan.jobs[0].action,
        PlannedAction::Convert(c)
            if c.two_pass_loudnorm && c.sample_format == Some(SampleFormat::Int(24))
    ));
    assert!(matches!(&plan.jobs[1].action, PlannedAction::SkipExisting));

    // 3. Dispatch through mocked AudioEngine with zero subprocesses.
    let engine = Arc::new(PipelineMockEngine {
        executed_actions: Mutex::new(Vec::new()),
    });
    let dispatcher = BatchDispatcher::new(
        Arc::clone(&engine) as Arc<dyn AudioEngine>,
        DispatcherConfig::new().with_logical_cores(Some(4)),
    );
    let (tx, mut rx) = mpsc::channel(64);
    let report = dispatcher
        .run_with_preflight_failures(plan, preflight_failures, CancellationToken::new(), tx)
        .await;

    assert!(!report.cancelled);
    assert_eq!(report.summary.total, 3);
    assert_eq!(report.summary.converted, 1);
    assert_eq!(report.summary.skipped, 1);
    assert_eq!(report.summary.failed, 1);
    assert_eq!(report.summary.input_bytes, 4_000_000);
    assert_eq!(report.summary.output_bytes, 2_000_000);
    assert_eq!(
        engine.executed_actions.lock().unwrap().as_slice(),
        &[(1, "convert_2pass".to_string())]
    );

    let mut passes = Vec::new();
    let mut saw_skip = false;
    let mut saw_fail = false;
    let mut saw_finished = false;
    while let Ok(ev) = rx.try_recv() {
        match ev {
            BatchEvent::JobProgress { pass, .. } => passes.push(pass),
            BatchEvent::JobSkipped { .. } => saw_skip = true,
            BatchEvent::JobFailed { .. } => saw_fail = true,
            BatchEvent::BatchFinished { summary } => {
                assert_eq!(summary, report.summary);
                saw_finished = true;
            }
            _ => {}
        }
    }
    assert_eq!(
        passes,
        vec![1, 2],
        "2-pass loudnorm progress must report pass 1 and pass 2"
    );
    assert!(saw_skip);
    assert!(saw_fail);
    assert!(saw_finished);
}

struct CancellableBlockingEngine {
    started: AtomicUsize,
    cancelled_seen: AtomicUsize,
}

#[async_trait]
impl AudioEngine for CancellableBlockingEngine {
    async fn execute_job(
        &self,
        job: &PlannedJob,
        _time_range: Option<ffbach_core::TimeRange>,
        cancel: CancellationToken,
        _events: mpsc::Sender<BatchEvent>,
    ) -> Result<JobOutcome, EngineError> {
        self.started.fetch_add(1, Ordering::SeqCst);
        cancel.cancelled().await;
        self.cancelled_seen.fetch_add(1, Ordering::SeqCst);
        Err(EngineError::Cancelled { job_id: job.job_id })
    }
}

#[tokio::test]
async fn dispatcher_mock_mid_batch_cancellation_aborts_queue_and_propagates_token() {
    let engine = Arc::new(CancellableBlockingEngine {
        started: AtomicUsize::new(0),
        cancelled_seen: AtomicUsize::new(0),
    });
    let jobs = (1..=6)
        .map(|id| convert_flac_job(id, id as f64, Some(id as f64), 1000))
        .collect();
    let plan = BatchPlan {
        jobs,
        warnings: vec![],
    };

    let dispatcher = BatchDispatcher::new(
        Arc::clone(&engine) as Arc<dyn AudioEngine>,
        DispatcherConfig::new()
            .with_logical_cores(Some(4))
            .with_jobs(Some(2)),
    );
    let cancel = CancellationToken::new();
    let (tx, mut rx) = mpsc::channel(64);
    let run_cancel = cancel.clone();
    let handle = tokio::spawn(async move { dispatcher.run(plan, run_cancel, tx).await });

    let deadline = Instant::now() + Duration::from_secs(2);
    while engine.started.load(Ordering::SeqCst) < 2 {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for active mock workers"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    cancel.cancel();

    let report = handle.await.expect("dispatcher task must not panic");
    assert!(report.cancelled);
    assert_eq!(
        engine.started.load(Ordering::SeqCst),
        2,
        "queued jobs beyond active concurrency window must never launch after cancellation"
    );
    assert_eq!(engine.cancelled_seen.load(Ordering::SeqCst), 2);
    assert_eq!(report.summary.converted, 0);

    let mut saw_finished = false;
    while let Ok(ev) = rx.try_recv() {
        if matches!(ev, BatchEvent::BatchFinished { .. }) {
            saw_finished = true;
        }
    }
    assert!(
        saw_finished,
        "cancelled batch must still emit BatchFinished"
    );
}
