use std::path::{Path, PathBuf};
use std::time::Duration;

use ffbach_core::{
    AudioProbe, BatchPlan, CaseSensitivity, ConversionPlan, IoEndpoint, PlanError, PlannedAction,
    PlannedJob, SampleFormat,
};
use ffbach_engine::{DiscoveryStats, DoctorReport, LoadedPresetCatalog};
use indicatif::ProgressStyle;

use super::convert::{
    DiskSpaceGateAction, SkipBreakdown, evaluate_disk_space_gate, format_dry_run_plan,
    format_dry_run_size_estimate, format_plan_explanation, format_skip_hint,
};
use super::doctor::format_doctor_report;
use super::info::{audit_progress_template, format_audit_progress_message};
use super::presets::format_presets_table;
use super::*;
use crate::args::ShellArg;
use crate::ui::clean_engine_error;

#[test]
fn concise_error_formatting_strips_internal_wrappers() {
    let cwd = Path::new("workspace");
    let collision = PlanError::OutputCollision {
        destination: IoEndpoint::local_path("workspace/out/track.mp3"),
        sources: vec![
            IoEndpoint::local_path("workspace/Track.wav"),
            IoEndpoint::local_path("workspace/track.flac"),
        ],
    };
    let rendered = format_plan_error(&collision, Some(cwd));
    assert!(rendered.contains("output collision at"));
    assert!(rendered.contains("Track.wav"));
    assert!(rendered.contains("track.flac"));
    assert!(!rendered.contains("LocalPath"));

    let same = PlanError::SourceEqualsDestination {
        endpoint: IoEndpoint::local_path("workspace/out/track.wav"),
    };
    let rendered_same = format_plan_error(&same, Some(cwd));
    assert!(rendered_same.contains("source equals destination"));
    assert!(!rendered_same.contains("LocalPath"));

    assert_eq!(
        clean_engine_error(
            "backend execution failed for job 3: Invalid data found when processing input"
        ),
        "Invalid data found when processing input"
    );
    assert_eq!(
        clean_engine_error("I/O error during job 1: permission denied"),
        "permission denied"
    );
}

#[test]
fn dry_run_formatting_covers_convert_copy_remux_skip_and_in_place() {
    use ffbach_core::{ProbeSource, RemuxPlan};

    let probe_wav = AudioProbe {
        codec: "pcm_s16le".to_string(),
        is_lossy: false,
        container: "wav".to_string(),
        sample_rate: 44_100,
        channels: 2,
        channel_layout: Some("stereo".to_string()),
        sample_format: Some(SampleFormat::Int(16)),
        bitrate_bps: Some(1_411_200),
        duration_secs: Some(2.0),
        file_size_bytes: 352_844,
        has_video_track: false,
        cover_art: None,
        mp4_faststart: None,
        probe_source: ProbeSource::Native,
    };
    let probe_aac = AudioProbe {
        codec: "aac".to_string(),
        is_lossy: true,
        container: "mp4".to_string(),
        sample_rate: 48_000,
        channels: 2,
        channel_layout: Some("stereo".to_string()),
        sample_format: None,
        bitrate_bps: Some(256_000),
        duration_secs: Some(2.0),
        file_size_bytes: 64_000,
        has_video_track: false,
        cover_art: None,
        mp4_faststart: Some(false),
        probe_source: ProbeSource::Native,
    };

    let cwd = Path::new("workspace");
    let plan = BatchPlan {
        jobs: vec![
            PlannedJob {
                job_id: 1,
                source: IoEndpoint::local_path("workspace/in/a.wav"),
                destination: IoEndpoint::local_path("workspace/in/a.flac"),
                probe: probe_wav.clone(),
                action: PlannedAction::Convert(ConversionPlan {
                    encoder: "flac".to_string(),
                    container: "flac".to_string(),
                    sample_rate: 48_000,
                    channels: 1,
                    sample_format: Some(SampleFormat::Int(24)),
                    bitrate_bps: None,
                    compression: Some(8),
                    filter_chain: vec![],
                    codec_args: vec![],
                    strip_cover: true,
                    copy_cover_stream_index: None,
                    two_pass_loudnorm: false,
                }),
                in_place: true,
                delete_source_after: true,
                estimated_weight: 2.0,
                warnings: vec![],
                decision_notes: vec![],
            },
            PlannedJob {
                job_id: 2,
                source: IoEndpoint::local_path("workspace/in/b.wav"),
                destination: IoEndpoint::local_path("workspace/out/b.wav"),
                probe: probe_wav.clone(),
                action: PlannedAction::StreamCopyFile,
                in_place: false,
                delete_source_after: false,
                estimated_weight: 2.0,
                warnings: vec![],
                decision_notes: vec![],
            },
            PlannedJob {
                job_id: 3,
                source: IoEndpoint::local_path("workspace/in/c.m4a"),
                destination: IoEndpoint::local_path("workspace/in/c.m4a"),
                probe: probe_aac,
                action: PlannedAction::StreamCopyRemux(RemuxPlan {
                    container: "m4a".to_string(),
                    mp4_faststart: true,
                    strip_cover: true,
                    copy_cover_stream_index: None,
                }),
                in_place: true,
                delete_source_after: false,
                estimated_weight: 2.0,
                warnings: vec![],
                decision_notes: vec![],
            },
            PlannedJob {
                job_id: 4,
                source: IoEndpoint::local_path("workspace/in/d.wav"),
                destination: IoEndpoint::local_path("workspace/out/d.flac"),
                probe: probe_wav.clone(),
                action: PlannedAction::SkipExisting,
                in_place: false,
                delete_source_after: false,
                estimated_weight: 0.0,
                warnings: vec![],
                decision_notes: vec![],
            },
            PlannedJob {
                job_id: 5,
                source: IoEndpoint::local_path("workspace/in/e.wav"),
                destination: IoEndpoint::local_path("workspace/out/e.flac"),
                probe: probe_wav,
                action: PlannedAction::SkipUpToDate,
                in_place: false,
                delete_source_after: false,
                estimated_weight: 0.0,
                warnings: vec![],
                decision_notes: vec![],
            },
        ],
        warnings: vec![],
    };

    let rendered = format_dry_run_plan(&plan, 1, Some(cwd));
    assert!(rendered.contains("Dry run (no files will be modified):"));
    assert!(rendered.contains("[CONVERT"));
    assert!(rendered.contains("pcm_s16le 44.1kHz 16b 2ch -> flac 48kHz 24b 1ch c=8"));
    assert!(rendered.contains("[in-place, delete-source]"));
    assert!(rendered.contains("[STREAM-COPY]"));
    assert!(rendered.contains("fs::copy"));
    assert!(rendered.contains("aac 48kHz 2ch 256kbps -> remux m4a +faststart"));
    assert!(rendered.contains("[in-place]"));
    assert!(rendered.contains("[SKIP"));
    assert!(rendered.contains("destination already exists"));
    assert!(rendered.contains("destination is up to date"));
    assert!(rendered.contains(
        "Dry run summary: 1 convert, 2 stream-copy, 2 skip, 1 failed (no files written)"
    ));

    let breakdown = SkipBreakdown::from_plan(&plan, CaseSensitivity::Sensitive);
    assert_eq!(breakdown.existing, 1);
    assert_eq!(breakdown.up_to_date, 1);
    let hint = format_skip_hint(breakdown, 2).expect("hint must be present");
    assert!(hint.contains("-y/--overwrite") && hint.contains("-u/--update"));
}

#[test]
fn doctor_report_formatting_highlights_missing_libsoxr_and_errors() {
    let degraded: DoctorReport = serde_json::from_value(serde_json::json!({
        "ffmpeg": {
            "name": "ffmpeg",
            "status": {
                "Available": {
                    "path": "/usr/bin/ffmpeg",
                    "version": "7.1"
                }
            }
        },
        "ffprobe": {
            "name": "ffprobe",
            "status": {
                "Available": {
                    "path": "/usr/bin/ffprobe",
                    "version": "7.1"
                }
            }
        },
        "capability_cache": {
            "path": "/cache/ffmpeg-capabilities.json",
            "status": "Hit"
        },
        "capabilities": {
            "version": "7.1",
            "libfdk_aac": false,
            "libopus": true,
            "libmp3lame": true,
            "flac": true,
            "alac": true,
            "aac": true,
            "libsoxr": false,
            "loudnorm": true
        },
        "logical_cores": 8,
        "presets": {
            "path": "/cfg/presets.toml",
            "status": {
                "Loaded": {
                    "builtin_count": 4,
                    "user_presets": ["podcast_custom"]
                }
            }
        },
        "write_permissions": [
            {
                "label": "working directory",
                "target_dir": ".",
                "probed_dir": ".",
                "writable": true,
                "detail": null
            }
        ]
    }))
    .expect("DoctorReport JSON must deserialize");

    let text = format_doctor_report(&degraded);
    assert!(text.contains("ffmpeg"));
    assert!(text.contains("ffprobe"));
    assert!(text.contains("[WARN] libsoxr"));
    assert!(text.contains("swr resampler"));
    assert!(text.contains("[INFO] libfdk_aac"));
    assert!(text.contains("8 logical"));
    assert!(text.contains("podcast_custom"));
    assert!(text.contains("Status: OK (1 warning(s))"));
}

#[test]
fn doctor_report_formatting_warns_on_missing_builtin_encoders() {
    let missing_builtins: DoctorReport = serde_json::from_value(serde_json::json!({
        "ffmpeg": { "name": "ffmpeg", "status": { "Available": { "path": "/usr/bin/ffmpeg", "version": "7.1" } } },
        "ffprobe": { "name": "ffprobe", "status": { "Available": { "path": "/usr/bin/ffprobe", "version": "7.1" } } },
        "capability_cache": { "path": "/cache/ffmpeg-capabilities.json", "status": "Hit" },
        "capabilities": {
            "version": "7.1",
            "libfdk_aac": false,
            "libopus": true,
            "libmp3lame": true,
            "flac": false,
            "alac": false,
            "aac": false,
            "libsoxr": true,
            "loudnorm": true
        },
        "logical_cores": 8,
        "presets": { "path": "/cfg/presets.toml", "status": { "NotFound": { "builtin_count": 4 } } },
        "write_permissions": []
    }))
    .expect("DoctorReport JSON must deserialize");

    let text = format_doctor_report(&missing_builtins);
    assert!(text.contains("[WARN] libfdk_aac"));
    assert!(text.contains("[WARN] built-ins   flac=no alac=no aac=no loudnorm=yes"));
    assert!(text.contains("flac encoder is unavailable"));
    assert!(text.contains("alac encoder is unavailable"));
    assert!(text.contains("aac encoder is unavailable"));
    assert!(text.contains("Status: OK (3 warning(s))"));

    // libfdk_aac present satisfies AAC even when native `aac` is absent.
    let fdk_only: DoctorReport = serde_json::from_value(serde_json::json!({
        "ffmpeg": { "name": "ffmpeg", "status": { "Available": { "path": "/usr/bin/ffmpeg", "version": "7.1" } } },
        "ffprobe": { "name": "ffprobe", "status": { "Available": { "path": "/usr/bin/ffprobe", "version": "7.1" } } },
        "capability_cache": { "path": "/cache/ffmpeg-capabilities.json", "status": "Hit" },
        "capabilities": {
            "version": "7.1",
            "libfdk_aac": true,
            "libopus": true,
            "libmp3lame": true,
            "flac": true,
            "alac": true,
            "aac": false,
            "libsoxr": true,
            "loudnorm": true
        },
        "logical_cores": 8,
        "presets": { "path": "/cfg/presets.toml", "status": { "NotFound": { "builtin_count": 4 } } },
        "write_permissions": []
    }))
    .expect("DoctorReport JSON must deserialize");

    let fdk_text = format_doctor_report(&fdk_only);
    assert!(fdk_text.contains("[OK]   libfdk_aac"));
    assert!(fdk_text.contains("[OK]   built-ins   flac=yes alac=yes aac=no loudnorm=yes"));
    assert!(!fdk_text.contains("Warnings:"));
    assert!(fdk_text.contains("Status: OK\n"));
}

#[test]
fn doctor_report_formatting_includes_version_target_overrides_and_os_install_hints() {
    let missing_win: DoctorReport = serde_json::from_value(serde_json::json!({
        "version": "0.1.0",
        "os": "windows",
        "arch": "x86_64",
        "env_overrides": [
            { "name": "FFBACH_FFMPEG_PATH", "value": "C:\\missing\\ffmpeg.exe" }
        ],
        "ffmpeg": { "name": "ffmpeg", "status": { "Missing": { "configured": "C:\\missing\\ffmpeg.exe" } } },
        "ffprobe": { "name": "ffprobe", "status": { "Missing": { "configured": "ffprobe" } } },
        "capability_cache": { "path": "C:\\cache\\caps.json", "status": "Skipped" },
        "capabilities": null,
        "logical_cores": 12,
        "presets": { "path": "C:\\cfg\\presets.toml", "status": { "NotFound": { "builtin_count": 4 } } },
        "write_permissions": []
    }))
    .expect("Windows DoctorReport JSON must deserialize");

    let win_text = format_doctor_report(&missing_win);
    assert!(win_text.contains("0.1.0 (windows/x86_64)"));
    assert!(win_text.contains("FFBACH_FFMPEG_PATH"));
    assert!(win_text.contains("C:\\missing\\ffmpeg.exe"));
    assert!(win_text.contains("Install FFmpeg (Windows):"));
    assert!(win_text.contains("winget install Gyan.FFmpeg"));
    assert!(win_text.contains("scoop install ffmpeg"));
    assert!(win_text.contains("Status: FAILED"));

    let missing_linux: DoctorReport = serde_json::from_value(serde_json::json!({
        "version": "0.1.0",
        "os": "linux",
        "arch": "x86_64",
        "env_overrides": [],
        "ffmpeg": { "name": "ffmpeg", "status": { "Missing": { "configured": "ffmpeg" } } },
        "ffprobe": { "name": "ffprobe", "status": { "Missing": { "configured": "ffprobe" } } },
        "capability_cache": { "path": "/cache/caps.json", "status": "Skipped" },
        "capabilities": null,
        "logical_cores": 16,
        "presets": { "path": "/cfg/presets.toml", "status": { "NotFound": { "builtin_count": 4 } } },
        "write_permissions": []
    }))
    .expect("Linux DoctorReport JSON must deserialize");

    let linux_text = format_doctor_report(&missing_linux);
    assert!(linux_text.contains("0.1.0 (linux/x86_64)"));
    assert!(linux_text.contains("no active FFBACH_* overrides"));
    assert!(linux_text.contains("Install FFmpeg (Linux):"));
    assert!(linux_text.contains("sudo apt install ffmpeg"));
    assert!(linux_text.contains("sudo dnf install ffmpeg"));
    assert!(linux_text.contains("sudo pacman -S ffmpeg"));
    assert!(linux_text.contains("Status: FAILED"));
}

#[test]
fn format_plan_error_missing_capability_points_to_doctor() {
    let err = PlanError::MissingCapability {
        capability: "libopus".to_string(),
        reason:
            "the 'libopus' encoder is not available in this FFmpeg build (required for opus output)"
                .to_string(),
    };
    let rendered = format_plan_error(&err, None);
    assert!(rendered.contains("libopus"));
    assert!(rendered.contains("ffbach doctor"));
    assert!(rendered.contains("FFBACH_FFMPEG_PATH"));
}

#[test]
fn generate_completions_produces_valid_scripts_for_all_shells() {
    let shells = [
        (
            ShellArg::Powershell,
            "Register-ArgumentCompleter",
            ["--deep", "--format", "--loudnorm-linear"],
        ),
        (
            ShellArg::Bash,
            "_ffbach()",
            ["--deep", "--format", "--loudnorm-linear"],
        ),
        (
            ShellArg::Zsh,
            "#compdef ffbach",
            ["--deep", "--format", "--loudnorm-linear"],
        ),
        (
            ShellArg::Fish,
            "complete -c ffbach",
            ["-l deep", "-l format", "-l loudnorm-linear"],
        ),
    ];

    for (shell, marker, flags) in shells {
        let bytes = generate_completions(shell);
        let script =
            String::from_utf8(bytes).expect("generated completion script must be valid UTF-8");
        assert!(
            !script.is_empty(),
            "completion script for {shell:?} must not be empty"
        );
        assert!(
            !script.contains('\x1b'),
            "completion script for {shell:?} must contain zero ANSI escape codes"
        );
        assert!(
            script.contains(marker),
            "expected shell marker '{marker}' in {shell:?} script"
        );
        for expected in ["convert", "info", "presets", "doctor", "completions"]
            .into_iter()
            .chain(flags)
        {
            assert!(
                script.contains(expected),
                "expected '{expected}' in {shell:?} completion script"
            );
        }
    }
}

#[test]
fn format_empty_discovery_message_emits_targeted_hints() {
    let plain = format_empty_discovery_message(false, &DiscoveryStats::default(), false);
    assert_eq!(plain, "error: no recognized audio files found");

    let plain_video = format_empty_discovery_message(true, &DiscoveryStats::default(), false);
    assert_eq!(
        plain_video,
        "error: no recognized audio or video files found"
    );

    let stdin_empty = format_empty_discovery_message(false, &DiscoveryStats::default(), true);
    assert!(stdin_empty.contains("no recognized audio files found"));
    assert!(stdin_empty.contains("stdin provided no input paths"));

    let subdirs_only = format_empty_discovery_message(
        false,
        &DiscoveryStats {
            skipped_subdirs: 1,
            ..DiscoveryStats::default()
        },
        false,
    );
    assert!(subdirs_only.contains("1 subdirectory skipped during non-recursive scan"));
    assert!(subdirs_only.contains("-R/--recursive"));

    let videos_and_subdirs = format_empty_discovery_message(
        false,
        &DiscoveryStats {
            skipped_subdirs: 2,
            skipped_video_files: 3,
            skipped_video_extensions: vec!["mkv".to_string(), "mp4".to_string()],
            excluded_out_dir: true,
        },
        false,
    );
    assert!(videos_and_subdirs.contains("2 subdirectories"));
    assert!(videos_and_subdirs.contains("-R/--recursive"));
    assert!(videos_and_subdirs.contains("3 video containers (.mkv, .mp4)"));
    assert!(videos_and_subdirs.contains("--include-video"));
    assert!(videos_and_subdirs.contains("\"*.mkv\""));
    assert!(!videos_and_subdirs.contains("output directory was excluded"));

    let only_out = format_empty_discovery_message(
        false,
        &DiscoveryStats {
            excluded_out_dir: true,
            ..DiscoveryStats::default()
        },
        false,
    );
    assert!(only_out.contains("output directory was excluded"));
}

#[test]
fn audit_progress_template_and_eta_message() {
    for colored in [false, true] {
        let tpl = audit_progress_template(colored);
        assert!(
            tpl.contains("{elapsed_precise}"),
            "expected {{elapsed_precise}} in template: {tpl}"
        );
        assert!(
            ProgressStyle::with_template(tpl).is_ok(),
            "template must parse cleanly in indicatif: {tpl}"
        );
    }

    // Before first file completes -> unknown ETA (`--:--`).
    assert_eq!(
        format_audit_progress_message(0, 10, Duration::from_secs(2), None),
        "ETA --:--"
    );
    // 2 of 10 files in 4s -> 8 remaining * 2s = 16s ETA.
    assert_eq!(
        format_audit_progress_message(2, 10, Duration::from_secs(4), Some("tracks/a.flac")),
        "ETA 00:16 | tracks/a.flac"
    );
    // All complete -> ETA 00:00.
    assert_eq!(
        format_audit_progress_message(10, 10, Duration::from_secs(20), None),
        "ETA 00:00"
    );
}

#[test]
fn format_presets_table_shows_builtins_custom_and_path() {
    let loaded_missing = LoadedPresetCatalog {
        path: PathBuf::from("/tmp/ffbach/presets.toml"),
        file_loaded: false,
        catalog: ffbach_core::PresetCatalog::built_in(),
    };
    let plain = format_presets_table(&loaded_missing, false);
    assert!(!plain.contains('\x1b'));
    for expected in [
        "asr",
        "whisper",
        "16kHz",
        "voice",
        "podcast",
        "highpass=80Hz",
        "loudnorm(-16 LUFS/-1.5 dBTP)",
        "archive",
        "portable",
        "presets.toml: /tmp/ffbach/presets.toml (not found",
        "ffbach presets --init",
    ] {
        assert!(
            plain.contains(expected),
            "expected '{expected}' in presets output:\n{plain}"
        );
    }

    let custom_toml = r#"
[audiobook]
aliases = ["book"]
format = "opus"
channels = "mono"
bitrate = 48
highpass = 80
trim_silence = true
loudnorm = "linear"
lufs = -18.0
tp = -1.0
strip_cover = true

[voice]
format = "opus"
channels = "mono"
bitrate = 96
"#;
    let loaded_custom = LoadedPresetCatalog {
        path: PathBuf::from("/tmp/ffbach/presets.toml"),
        file_loaded: true,
        catalog: ffbach_core::PresetCatalog::from_toml(custom_toml).unwrap(),
    };
    let custom_out = format_presets_table(&loaded_custom, false);
    assert!(custom_out.contains("audiobook"));
    assert!(custom_out.contains("book"));
    assert!(custom_out.contains("opus (48k)"));
    assert!(custom_out.contains("loudnorm-linear(-18 LUFS/-1 dBTP)"));
    assert!(custom_out.contains("user (override)"));
    assert!(custom_out.contains("(loaded, 2 custom preset(s))"));
}

#[test]
fn color_env_follows_no_color_and_clicolor_force_standards() {
    use std::ffi::OsStr;

    use crate::ui::should_use_color_from_env;

    let empty = Some(OsStr::new(""));
    let zero = Some(OsStr::new("0"));
    let one = Some(OsStr::new("1"));
    let yes = Some(OsStr::new("yes"));

    // Default TTY / non-TTY behavior when env vars are unset.
    assert!(should_use_color_from_env(true, None, None));
    assert!(!should_use_color_from_env(false, None, None));

    // Empty NO_COLOR is ignored per https://no-color.org.
    assert!(should_use_color_from_env(true, empty, None));
    assert!(!should_use_color_from_env(false, empty, None));
    assert!(should_use_color_from_env(false, empty, one));

    // Any non-empty NO_COLOR disables color and takes precedence over TTY and CLICOLOR_FORCE.
    assert!(!should_use_color_from_env(true, one, None));
    assert!(!should_use_color_from_env(true, zero, None));
    assert!(!should_use_color_from_env(true, one, one));
    assert!(!should_use_color_from_env(false, one, one));

    // CLICOLOR_FORCE non-empty and != "0" enables color even on non-TTY streams.
    assert!(should_use_color_from_env(false, None, one));
    assert!(should_use_color_from_env(false, None, yes));

    // CLICOLOR_FORCE="0" or empty does not force color on non-TTY, and does not disable TTY.
    assert!(!should_use_color_from_env(false, None, zero));
    assert!(!should_use_color_from_env(false, None, empty));
    assert!(should_use_color_from_env(true, None, zero));
}

#[tokio::test]
async fn resolve_raw_inputs_cancels_promptly_while_stdin_blocks() {
    use std::io::{self, BufReader, Cursor, Read};
    use std::sync::mpsc;
    use std::time::Instant;

    struct BlockingReader {
        entered_tx: Option<tokio::sync::oneshot::Sender<()>>,
        release_rx: mpsc::Receiver<()>,
    }

    impl Read for BlockingReader {
        fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
            if let Some(tx) = self.entered_tx.take() {
                let _ = tx.send(());
            }
            let _ = self.release_rx.recv();
            Ok(0)
        }
    }

    // 1. Pre-cancelled controller returns Cancelled immediately without invoking the reader.
    let pre_cancelled = ShutdownController::new();
    pre_cancelled.cancel();
    let opened = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let opened_clone = std::sync::Arc::clone(&opened);
    let pre_res =
        resolve_raw_inputs_with_reader(vec![PathBuf::from("-")], &pre_cancelled, move || {
            opened_clone.store(true, std::sync::atomic::Ordering::SeqCst);
            Cursor::new(Vec::<u8>::new())
        })
        .await;
    assert_eq!(pre_res, Err(ResolveInputsError::Cancelled));
    assert!(
        !opened.load(std::sync::atomic::Ordering::SeqCst),
        "reader must not be opened when already cancelled"
    );

    // 2. Active blocking stdin read cancels promptly when ShutdownController fires.
    let shutdown = ShutdownController::new();
    let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = mpsc::channel();

    let task_shutdown = shutdown.clone();
    let handle = tokio::spawn(async move {
        resolve_raw_inputs_with_reader(vec![PathBuf::from("-")], &task_shutdown, move || {
            BufReader::new(BlockingReader {
                entered_tx: Some(entered_tx),
                release_rx,
            })
        })
        .await
    });

    tokio::time::timeout(Duration::from_secs(2), entered_rx)
        .await
        .expect("stdin reader thread should start blocking")
        .expect("entered_tx must not drop before signaling");

    let cancel_started = Instant::now();
    shutdown.cancel();
    let res = tokio::time::timeout(Duration::from_secs(2), handle)
        .await
        .expect("resolve_raw_inputs must cancel promptly without waiting for EOF")
        .expect("task must not panic");
    assert_eq!(res, Err(ResolveInputsError::Cancelled));
    assert!(
        cancel_started.elapsed() < Duration::from_secs(1),
        "cancellation took too long: {:?}",
        cancel_started.elapsed()
    );

    // Unblock the detached test reader thread so the test process exits cleanly.
    drop(release_tx);

    // 3. Normal non-cancelled stdin read expands `-` cleanly in place.
    let ok_shutdown = ShutdownController::new();
    let (expanded, default_cwd) = resolve_raw_inputs_with_reader(
        vec![PathBuf::from("first.wav"), PathBuf::from("-")],
        &ok_shutdown,
        || Cursor::new(b"second.wav\r\nthird.flac\n".to_vec()),
    )
    .await
    .expect("normal stdin expansion must succeed");
    assert!(!default_cwd);
    assert_eq!(
        expanded,
        vec![
            PathBuf::from("first.wav"),
            PathBuf::from("second.wav"),
            PathBuf::from("third.flac"),
        ]
    );
}

#[test]
fn explain_formatting_single_and_grouped_large_batch() {
    use ffbach_core::{DecisionCategory, DecisionNote, ProbeSource};

    let probe = AudioProbe {
        codec: "pcm_s16le".to_string(),
        is_lossy: false,
        container: "wav".to_string(),
        sample_rate: 44_100,
        channels: 2,
        channel_layout: Some("stereo".to_string()),
        sample_format: Some(SampleFormat::Int(16)),
        bitrate_bps: Some(1_411_200),
        duration_secs: Some(2.0),
        file_size_bytes: 352_844,
        has_video_track: false,
        cover_art: None,
        mp4_faststart: None,
        probe_source: ProbeSource::Native,
    };

    let shared_notes = vec![
        DecisionNote::new(
            DecisionCategory::Action,
            "convert",
            "stream copy unavailable: codec differs (pcm_s16le -> flac)",
        ),
        DecisionNote::new(
            DecisionCategory::BitDepth,
            "16-bit (auto)",
            "preserved 16-bit lossless source without upsampling",
        ),
    ];
    let unique_notes = vec![DecisionNote::new(
        DecisionCategory::Action,
        "stream-copy (fs::copy)",
        "codec, container, sample rate, and channels already match target",
    )];

    let mut jobs = Vec::new();
    for id in 1..=5u64 {
        jobs.push(PlannedJob {
            job_id: id,
            source: IoEndpoint::local_path(format!("workspace/in/track_{id}.wav")),
            destination: IoEndpoint::local_path(format!("workspace/out/track_{id}.flac")),
            probe: probe.clone(),
            action: PlannedAction::Convert(ConversionPlan {
                encoder: "flac".to_string(),
                container: "flac".to_string(),
                sample_rate: 44_100,
                channels: 2,
                sample_format: Some(SampleFormat::Int(16)),
                bitrate_bps: None,
                compression: Some(8),
                filter_chain: vec![],
                codec_args: vec![],
                strip_cover: true,
                copy_cover_stream_index: None,
                two_pass_loudnorm: false,
            }),
            in_place: false,
            delete_source_after: false,
            estimated_weight: 2.0,
            warnings: vec![],
            decision_notes: shared_notes.clone(),
        });
    }
    jobs.push(PlannedJob {
        job_id: 6,
        source: IoEndpoint::local_path("workspace/in/direct.wav"),
        destination: IoEndpoint::local_path("workspace/out/direct.wav"),
        probe,
        action: PlannedAction::StreamCopyFile,
        in_place: false,
        delete_source_after: false,
        estimated_weight: 2.0,
        warnings: vec![],
        decision_notes: unique_notes,
    });

    let plan = BatchPlan {
        jobs,
        warnings: vec![],
    };
    let rendered = format_plan_explanation(&plan, Some(Path::new("workspace")), false);
    assert!(rendered.contains("Planner explanation:"));
    assert!(rendered.contains("[CONVERT    ] 5 files ("));
    assert!(rendered.contains("+2 more)"));
    assert!(rendered.contains("bit depth:  16-bit (auto)"));
    assert!(rendered.contains("[STREAM-COPY]"));
    assert!(rendered.contains("direct.wav ->"));
    assert!(
        !rendered.contains("\x1b["),
        "plain explanation must not contain ANSI escapes"
    );
}

#[test]
fn disk_space_gate_blocks_insufficient_warns_tight_and_respects_ignore_flag() {
    use ffbach_core::{
        EstimatedSize, ProbeSource, VolumeDiskDemand, VolumeSpaceInfo, evaluate_disk_space,
    };
    use ffbach_engine::DiskSpaceCheckOutcome;

    let ok_report = evaluate_disk_space(&[VolumeDiskDemand {
        volume: VolumeSpaceInfo {
            volume_id: "vol-c".to_string(),
            mount_point: "C:\\".to_string(),
            available_bytes: 50_000_000,
            total_bytes: Some(500_000_000),
        },
        estimated: EstimatedSize::from_bounds(1_000_000, 2_000_000, 4_000_000),
        job_count: 2,
        fallback_jobs: 0,
    }]);
    let ok_outcome = DiskSpaceCheckOutcome {
        report: ok_report.clone(),
        probe_warnings: vec![],
    };
    assert_eq!(
        evaluate_disk_space_gate(&ok_outcome, false),
        DiskSpaceGateAction::Proceed
    );

    let tight_outcome = DiskSpaceCheckOutcome {
        report: evaluate_disk_space(&[VolumeDiskDemand {
            volume: VolumeSpaceInfo {
                volume_id: "vol-d".to_string(),
                mount_point: "D:\\".to_string(),
                available_bytes: 3_000_000,
                total_bytes: Some(50_000_000),
            },
            estimated: EstimatedSize::from_bounds(1_000_000, 2_000_000, 4_000_000),
            job_count: 2,
            fallback_jobs: 0,
        }]),
        probe_warnings: vec![],
    };
    match evaluate_disk_space_gate(&tight_outcome, false) {
        DiskSpaceGateAction::Warn(warnings) => {
            assert_eq!(warnings.len(), 1);
            assert!(warnings[0].contains("tight disk space"));
            assert!(warnings[0].contains("D:\\"));
        }
        other => panic!("expected Warn for tight volume, got {other:?}"),
    }

    let insuff_outcome = DiskSpaceCheckOutcome {
        report: evaluate_disk_space(&[VolumeDiskDemand {
            volume: VolumeSpaceInfo {
                volume_id: "vol-e".to_string(),
                mount_point: "E:\\".to_string(),
                available_bytes: 1_500_000,
                total_bytes: Some(50_000_000),
            },
            estimated: EstimatedSize::from_bounds(2_000_000, 5_000_000, 7_000_000),
            job_count: 4,
            fallback_jobs: 0,
        }]),
        probe_warnings: vec![],
    };
    match evaluate_disk_space_gate(&insuff_outcome, false) {
        DiskSpaceGateAction::Block(msg) => {
            assert!(msg.contains("insufficient disk space"));
            assert!(msg.contains("E:\\"));
            assert!(msg.contains("--ignore-disk-space"));
            assert!(msg.contains("short by ~3.50 MB"));
        }
        other => panic!("expected Block for insufficient volume, got {other:?}"),
    }
    match evaluate_disk_space_gate(&insuff_outcome, true) {
        DiskSpaceGateAction::Warn(warnings) => {
            assert_eq!(warnings.len(), 1);
            assert!(warnings[0].contains("--ignore-disk-space"));
        }
        other => panic!("expected Warn when ignore_disk_space=true, got {other:?}"),
    }

    // Dry-run size estimate formatting (active batch vs all-skipped batch)
    let probe = AudioProbe {
        codec: "pcm_s16le".to_string(),
        is_lossy: false,
        container: "wav".to_string(),
        sample_rate: 48_000,
        channels: 2,
        channel_layout: Some("stereo".to_string()),
        sample_format: Some(SampleFormat::Int(16)),
        bitrate_bps: Some(1_536_000),
        duration_secs: Some(10.0),
        file_size_bytes: 1_920_044,
        has_video_track: false,
        cover_art: None,
        mp4_faststart: None,
        probe_source: ProbeSource::Native,
    };
    let active_plan = BatchPlan {
        jobs: vec![PlannedJob {
            job_id: 1,
            source: IoEndpoint::local_path("in/a.wav"),
            destination: IoEndpoint::local_path("out/a.wav"),
            probe: probe.clone(),
            action: PlannedAction::StreamCopyFile,
            in_place: false,
            delete_source_after: false,
            estimated_weight: 10.0,
            warnings: vec![],
            decision_notes: vec![],
        }],
        warnings: vec![],
    };
    let line = format_dry_run_size_estimate(&active_plan, Some(&ok_report))
        .expect("active plan must produce size estimate line");
    assert!(line.contains("Estimated output: 1.92 MB"));
    assert!(line.contains("available: 50.00 MB on C:\\"));

    let skip_only_plan = BatchPlan {
        jobs: vec![PlannedJob {
            job_id: 1,
            source: IoEndpoint::local_path("in/a.wav"),
            destination: IoEndpoint::local_path("out/a.wav"),
            probe,
            action: PlannedAction::SkipExisting,
            in_place: false,
            delete_source_after: false,
            estimated_weight: 0.0,
            warnings: vec![],
            decision_notes: vec![],
        }],
        warnings: vec![],
    };
    assert!(format_dry_run_size_estimate(&skip_only_plan, Some(&ok_report)).is_none());
}
