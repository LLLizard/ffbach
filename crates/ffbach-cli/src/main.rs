//! Thin CLI shell for `ffbach`.
//!
//! All DSP logic and business rules live in `ffbach-core`; orchestration, probing, discovery,
//! capability caching, and process lifecycle live in `ffbach-engine`.

#![forbid(unsafe_code)]

mod args;
mod info;
mod telemetry;
mod ui;

use std::env;
use std::io::{self, IsTerminal, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{CommandFactory, Parser};
use ffbach_core::{
    AudioProbe, BatchEvent, BatchInput, BatchPlan, BitDepthMode, CaseSensitivity, ChannelMode,
    ConversionPlan, IoEndpoint, LoudnormMode, PlanError, PlannedAction, PlannedJob,
    PlannerCapabilities, PresetEntry, PresetSource, SampleFormat, TargetFormat, builtin_presets,
    endpoints_equivalent, plan_batch, resolve_destination_path,
};
use ffbach_engine::{
    AudioProber, AuditOptions, AuditProgress, BatchDispatcher, BinaryStatus, CacheStatus,
    CapabilityError, DebugLog, DiscoveryOptions, DiscoveryStats, DispatcherConfig, DoctorError,
    DoctorReport, EngineError, FFMPEG_PATH_ENV, FfmpegAudioEngine, FfmpegCapabilityCache,
    InfoOptions, LoadedPresetCatalog, LocalAudioProber, PreBatchFailure, PresetInitError,
    PresetLoadError, PresetsStatus, ProbeError, ProcessSupervisor, RenameRetryConfig,
    ShutdownController, audit_endpoints, build_ffmpeg_args, build_loudnorm_pass1_args,
    detect_logical_cores, discover_inputs_with_report, format_ffmpeg_command, init_presets_file,
    inspect_destination_states, inspect_endpoints, load_preset_catalog, parse_stdin_paths,
    probe_endpoints, run_doctor, write_bytes_atomic,
};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use owo_colors::OwoColorize;
use tokio::sync::mpsc;

use crate::args::{Cli, Commands, CompletionsArgs, ConvertArgs, InfoArgs, PresetsArgs, ShellArg};
use crate::info::{
    InfoFilter, InfoOutputFormat, render_audit_report, render_info_report, resolve_info_format,
};
use crate::telemetry::{BatchTelemetry, format_eta, format_final_summary};
use crate::ui::{
    BatchReporter, OutputMode, clean_engine_error, detect_output_mode,
    is_redundant_libsoxr_warning, should_use_color,
};

/// Exit code returned when interrupted via `Ctrl+C` / `SIGTERM`.
const INTERRUPTED_EXIT_CODE: u8 = 130;

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileErrorEntry {
    path: PathBuf,
    cause: String,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SkipBreakdown {
    existing: usize,
    up_to_date: usize,
    in_place_same_file_noop: usize,
}

impl SkipBreakdown {
    fn from_plan(plan: &BatchPlan, case_sensitivity: CaseSensitivity) -> Self {
        let mut counts = Self::default();
        for job in &plan.jobs {
            match job.action {
                PlannedAction::SkipExisting => counts.existing += 1,
                PlannedAction::SkipUpToDate => {
                    counts.up_to_date += 1;
                    if job.in_place
                        && endpoints_equivalent(&job.source, &job.destination, case_sensitivity)
                    {
                        counts.in_place_same_file_noop += 1;
                    }
                }
                PlannedAction::Convert(_)
                | PlannedAction::StreamCopyFile
                | PlannedAction::StreamCopyRemux(_) => {}
                _ => {}
            }
        }
        counts
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    if cli.is_empty_invocation() {
        let mut cmd = Cli::command();
        let _ = cmd.print_help();
        println!();
        return ExitCode::SUCCESS;
    }

    match cli.command {
        None => run_convert(cli.convert).await,
        Some(Commands::Convert(args)) => run_convert(args).await,
        Some(Commands::Info(args)) => run_info(args).await,
        Some(Commands::Presets(args)) => run_presets(args).await,
        Some(Commands::Doctor) => run_doctor_cmd().await,
        Some(Commands::Completions(args)) => run_completions(args),
    }
}

fn generate_completions(shell: ShellArg) -> Vec<u8> {
    let mut cmd = Cli::command();
    let mut buf = Vec::new();
    clap_complete::generate(
        clap_complete::Shell::from(shell),
        &mut cmd,
        "ffbach",
        &mut buf,
    );
    buf
}

fn run_completions(args: CompletionsArgs) -> ExitCode {
    let script = generate_completions(args.shell);
    let mut stdout = io::stdout().lock();
    if let Err(err) = stdout.write_all(&script) {
        if err.kind() == io::ErrorKind::BrokenPipe {
            return ExitCode::SUCCESS;
        }
        eprintln!("error: failed to write shell completions: {err}");
        return ExitCode::FAILURE;
    }
    if let Err(err) = stdout.flush()
        && err.kind() != io::ErrorKind::BrokenPipe
    {
        eprintln!("error: failed to flush shell completions: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

async fn run_convert(args: ConvertArgs) -> ExitCode {
    let cwd = env::current_dir().ok();
    let shutdown = ShutdownController::new();
    let _signal_guard = shutdown.spawn_signal_listener();

    let resolved_preset = if let Some(preset_name) = args.preset.as_deref() {
        let loaded = match load_preset_catalog(shutdown.token()).await {
            Ok(catalog) => catalog,
            Err(PresetLoadError::Cancelled) => {
                eprintln!("Interrupted: cancelled before conversion started.");
                return ExitCode::from(INTERRUPTED_EXIT_CODE);
            }
            Err(err) => {
                eprintln!("error: {err}");
                return ExitCode::FAILURE;
            }
        };
        match loaded.catalog.resolve(preset_name) {
            Ok(entry) => {
                if args.debug {
                    eprintln!(
                        "[debug] preset: {} ({:?}, presets.toml={}, loaded={})",
                        entry.name,
                        entry.source,
                        loaded.path.display(),
                        loaded.file_loaded
                    );
                }
                Some(entry.spec.clone())
            }
            Err(err) => {
                eprintln!("error: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let config = match args.resolve_config(resolved_preset.as_ref()) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("error: {}", format_plan_error(&err, cwd.as_deref()));
            return ExitCode::FAILURE;
        }
    };

    let out_dir = args.resolved_out_dir();

    let (raw_inputs, default_to_cwd_if_empty) = match resolve_raw_inputs(args.inputs.clone()).await
    {
        Ok(res) => res,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };

    let from_empty_stdin = raw_inputs.is_empty() && !default_to_cwd_if_empty;
    let discovery_options = DiscoveryOptions {
        recursive: args.recursive,
        include_video: args.include_video,
        out_dir: (!config.in_place).then(|| out_dir.clone()),
        default_to_cwd_if_empty,
    };

    let discovery_report = match discover_inputs_with_report(raw_inputs, discovery_options).await {
        Ok(report) => report,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    if discovery_report.inputs.is_empty() {
        eprintln!(
            "{}",
            format_empty_discovery_message(
                args.include_video,
                &discovery_report.stats,
                from_empty_stdin
            )
        );
        return ExitCode::FAILURE;
    }
    let discovered = discovery_report.inputs;

    let abs_out_dir = absolutize_path(&out_dir);
    let abs_sources: Vec<PathBuf> = discovered
        .iter()
        .map(|item| absolutize_path(&item.path))
        .collect();

    let cap_lookup = match FfmpegCapabilityCache::new()
        .load_or_probe_cancellable(shutdown.token())
        .await
    {
        Ok(lookup) => lookup,
        Err(CapabilityError::Cancelled) => {
            eprintln!("Interrupted: cancelled before conversion started.");
            return ExitCode::from(INTERRUPTED_EXIT_CODE);
        }
        Err(CapabilityError::BinaryNotFound { binary }) => {
            eprintln!("{}", format_ffmpeg_not_found_error(&binary));
            return ExitCode::FAILURE;
        }
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let libsoxr_header_warned = !cap_lookup.capabilities.libsoxr;
    if libsoxr_header_warned && !args.quiet {
        eprintln!(
            "warning: libsoxr is unavailable in this FFmpeg build; resampling will fall back to native swr resampler"
        );
    }

    if args.debug {
        eprintln!(
            "[debug] ffmpeg: {} (version={}, cached={}, libsoxr={}, libfdk_aac={})",
            cap_lookup.fingerprint.absolute_path.display(),
            cap_lookup.capabilities.version,
            cap_lookup.from_cache,
            cap_lookup.capabilities.libsoxr,
            cap_lookup.capabilities.libfdk_aac,
        );
    }

    let supervisor = Arc::new(ProcessSupervisor::new());
    let prober: Arc<dyn AudioProber> =
        Arc::new(LocalAudioProber::new().with_process_supervisor(Arc::clone(&supervisor)));
    let endpoints: Vec<IoEndpoint> = abs_sources.iter().map(IoEndpoint::local_path).collect();
    let probe_concurrency = detect_logical_cores().clamp(2, 16);
    let probed = probe_endpoints(prober, endpoints, probe_concurrency, shutdown.token()).await;

    if shutdown.is_cancelled() {
        eprintln!("Interrupted: cancelled before conversion started.");
        return ExitCode::from(INTERRUPTED_EXIT_CODE);
    }

    let mut pending_inputs: Vec<(IoEndpoint, IoEndpoint, AudioProbe)> =
        Vec::with_capacity(probed.len());
    let mut preflight_failures: Vec<PreBatchFailure> = Vec::new();

    for (item, (endpoint, probe_res)) in discovered.iter().zip(probed) {
        let src_path = endpoint
            .as_local_path()
            .map(Path::to_path_buf)
            .unwrap_or_default();
        match probe_res {
            Ok(probe) => {
                let dst_path = resolve_destination_path(
                    &src_path,
                    item.relative_subdir.as_deref(),
                    Some(&abs_out_dir),
                    config.format,
                    config.in_place,
                );
                pending_inputs.push((endpoint, IoEndpoint::local_path(dst_path), probe));
            }
            Err(err) => {
                preflight_failures.push(PreBatchFailure {
                    source: endpoint,
                    error: format_probe_error(&err, args.debug),
                });
            }
        }
    }

    let endpoint_pairs: Vec<(IoEndpoint, IoEndpoint)> = pending_inputs
        .iter()
        .map(|(src, dst, _)| (src.clone(), dst.clone()))
        .collect();
    let dest_states = match inspect_destination_states(endpoint_pairs, shutdown.token()).await {
        Ok(states) => states,
        Err(EngineError::Cancelled { .. }) => {
            eprintln!("Interrupted: cancelled before conversion started.");
            return ExitCode::from(INTERRUPTED_EXIT_CODE);
        }
        Err(err) => {
            eprintln!("error: {}", clean_engine_error(&err.to_string()));
            return ExitCode::FAILURE;
        }
    };

    let batch_inputs: Vec<BatchInput> = pending_inputs
        .into_iter()
        .zip(dest_states)
        .map(|((source, destination, probe), state)| {
            BatchInput::new(source, destination, probe).with_destination_state(state)
        })
        .collect();

    let case_sensitivity = CaseSensitivity::platform_default();
    let plan = if batch_inputs.is_empty() {
        BatchPlan {
            jobs: Vec::new(),
            warnings: Vec::new(),
        }
    } else {
        let planner_caps = PlannerCapabilities::from(&cap_lookup.capabilities);
        match plan_batch(&batch_inputs, &config, planner_caps, case_sensitivity) {
            Ok(plan) => plan,
            Err(err) => {
                eprintln!("error: {}", format_plan_error(&err, cwd.as_deref()));
                return ExitCode::FAILURE;
            }
        }
    };

    let skip_counts = SkipBreakdown::from_plan(&plan, case_sensitivity);

    if config.dry_run {
        for warning in &plan.warnings {
            eprintln!("warning: {warning}");
        }
        for job in &plan.jobs {
            for warning in &job.warnings {
                if libsoxr_header_warned && is_redundant_libsoxr_warning(warning) {
                    continue;
                }
                eprintln!("warning [job {}]: {warning}", job.job_id);
            }
            if args.debug
                && let (Some(src), Some(dst)) =
                    (job.source.as_local_path(), job.destination.as_local_path())
            {
                if let PlannedAction::Convert(conv) = &job.action
                    && conv.two_pass_loudnorm
                    && let Some(p1_args) = build_loudnorm_pass1_args(src, conv)
                {
                    eprintln!(
                        "[debug][job {}] planned pass 1: {}",
                        job.job_id,
                        format_ffmpeg_command(&cap_lookup.fingerprint.absolute_path, &p1_args)
                    );
                    if let Some(p2_args) = build_ffmpeg_args(src, dst, &job.action) {
                        eprintln!(
                            "[debug][job {}] planned pass 2 (template): {}",
                            job.job_id,
                            format_ffmpeg_command(&cap_lookup.fingerprint.absolute_path, &p2_args)
                        );
                    }
                } else if let Some(cmd_args) = build_ffmpeg_args(src, dst, &job.action) {
                    eprintln!(
                        "[debug][job {}] planned command: {}",
                        job.job_id,
                        format_ffmpeg_command(&cap_lookup.fingerprint.absolute_path, &cmd_args)
                    );
                }
            }
        }

        print!(
            "{}",
            format_dry_run_plan(&plan, preflight_failures.len(), cwd.as_deref())
        );

        let total_skipped = skip_counts.existing + skip_counts.up_to_date;
        if let Some(hint) = format_skip_hint(skip_counts, total_skipped) {
            println!("{hint}");
        }

        if !preflight_failures.is_empty() {
            let all_errors: Vec<FileErrorEntry> = preflight_failures
                .into_iter()
                .map(|failure| FileErrorEntry {
                    path: failure
                        .source
                        .as_local_path()
                        .map(Path::to_path_buf)
                        .unwrap_or_default(),
                    cause: failure.error,
                })
                .collect();
            print_errors(&all_errors, cwd.as_deref());
            return ExitCode::FAILURE;
        }

        return ExitCode::SUCCESS;
    }

    let (debug_tx, debug_rx) = mpsc::unbounded_channel::<DebugLog>();
    let mut engine = FfmpegAudioEngine::with_binary(&cap_lookup.fingerprint.absolute_path)
        .with_process_supervisor(supervisor)
        .with_debug(args.debug);

    if args.debug {
        let sink_tx = debug_tx.clone();
        engine = engine.with_debug_sink(Arc::new(move |entry| {
            let _ = sink_tx.send(entry);
        }));
    }
    drop(debug_tx);

    let dispatcher_cfg = DispatcherConfig::new().with_jobs(args.jobs.map(NonZeroUsize::get));
    let dispatcher = BatchDispatcher::new(Arc::new(engine), dispatcher_cfg);

    let output_mode = detect_output_mode(args.quiet, std::io::stderr().is_terminal());
    let use_color_stderr = should_use_color(std::io::stderr().is_terminal());
    let use_color_stdout = should_use_color(std::io::stdout().is_terminal());
    let telemetry = BatchTelemetry::from_plan(&plan, &preflight_failures, cwd.as_deref());

    let (event_tx, event_rx) = mpsc::channel::<BatchEvent>(128);
    let reporter = BatchReporter::new(
        output_mode,
        use_color_stderr,
        telemetry,
        args.debug,
        libsoxr_header_warned,
    );
    let reporter_handle = tokio::spawn(reporter.run(event_rx, debug_rx));

    let report = dispatcher
        .run_with_preflight_failures(plan, preflight_failures, shutdown.token(), event_tx)
        .await;
    drop(dispatcher);
    let completed_audio_secs = reporter_handle.await.unwrap_or(0.0);

    let all_errors: Vec<FileErrorEntry> = report
        .failures
        .into_iter()
        .map(|failure| FileErrorEntry {
            path: failure
                .source
                .as_local_path()
                .map(Path::to_path_buf)
                .unwrap_or_default(),
            cause: clean_engine_error(&failure.error),
        })
        .collect();

    let summary = &report.summary;
    if output_mode != OutputMode::Quiet {
        print!(
            "{}",
            format_final_summary(summary, completed_audio_secs, use_color_stdout)
        );
        if let Some(hint) = format_skip_hint(skip_counts, summary.skipped) {
            println!("{hint}");
        }
    }

    if !all_errors.is_empty() {
        print_errors(&all_errors, cwd.as_deref());
    }

    if report.cancelled {
        eprintln!("Interrupted: cancelled remaining jobs cleanly.");
        return ExitCode::from(INTERRUPTED_EXIT_CODE);
    }

    if summary.failed > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

async fn run_info(args: InfoArgs) -> ExitCode {
    let cwd = env::current_dir().ok();
    let shutdown = ShutdownController::new();
    let _signal_guard = shutdown.spawn_signal_listener();

    let format = resolve_info_format(&args);
    let filter = InfoFilter::from_args(&args);

    let (raw_inputs, default_to_cwd_if_empty) = match resolve_raw_inputs(args.inputs.clone()).await
    {
        Ok(res) => res,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };

    let from_empty_stdin = raw_inputs.is_empty() && !default_to_cwd_if_empty;
    let discovery_options = DiscoveryOptions {
        recursive: args.recursive,
        include_video: args.include_video,
        out_dir: None,
        default_to_cwd_if_empty,
    };

    let discovery_report = match discover_inputs_with_report(raw_inputs, discovery_options).await {
        Ok(report) => report,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    if discovery_report.inputs.is_empty() {
        eprintln!(
            "{}",
            format_empty_discovery_message(
                args.include_video,
                &discovery_report.stats,
                from_empty_stdin
            )
        );
        return ExitCode::FAILURE;
    }
    let discovered = discovery_report.inputs;

    let endpoints: Vec<IoEndpoint> = discovered
        .iter()
        .map(|item| IoEndpoint::local_path(absolutize_path(&item.path)))
        .collect();

    let use_color = args.out.is_none()
        && format == InfoOutputFormat::Table
        && should_use_color(std::io::stdout().is_terminal());

    if args.deep {
        return run_info_deep(
            args,
            endpoints,
            shutdown,
            format,
            filter,
            cwd.as_deref(),
            use_color,
        )
        .await;
    }

    let supervisor = Arc::new(ProcessSupervisor::new());
    let prober: Arc<dyn AudioProber> =
        Arc::new(LocalAudioProber::new().with_process_supervisor(Arc::clone(&supervisor)));

    let report = inspect_endpoints(
        prober,
        endpoints,
        InfoOptions::new().with_max_concurrency(args.jobs.map(NonZeroUsize::get)),
        shutdown.token(),
        args.debug,
    )
    .await;

    if report.cancelled {
        eprintln!("Interrupted: inspection cancelled.");
        return ExitCode::from(INTERRUPTED_EXIT_CODE);
    }

    let rendered = match render_info_report(&report, format, filter, cwd.as_deref(), use_color) {
        Ok(text) => text,
        Err(err) => {
            eprintln!("error: failed to serialize info report: {err}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(out_path) = args.out {
        let abs_out = absolutize_path(&out_path);
        match write_bytes_atomic(
            abs_out.clone(),
            rendered.into_bytes(),
            RenameRetryConfig::platform_default(),
            shutdown.token(),
        )
        .await
        {
            Ok(()) => {
                eprintln!(
                    "Wrote {} report ({} file(s), {} anomaly(ies), {} error(s)) to {}",
                    format.label(),
                    report.probed_files,
                    report.anomaly_count,
                    report.error_count,
                    display_path(&abs_out, cwd.as_deref())
                );
            }
            Err(EngineError::Cancelled { .. }) => {
                eprintln!("Interrupted: cancelled before writing report.");
                return ExitCode::from(INTERRUPTED_EXIT_CODE);
            }
            Err(err) => {
                eprintln!("error: {}", clean_engine_error(&err.to_string()));
                return ExitCode::FAILURE;
            }
        }
    } else {
        print!("{rendered}");
    }

    if report.error_count > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

async fn run_info_deep(
    args: InfoArgs,
    endpoints: Vec<IoEndpoint>,
    shutdown: ShutdownController,
    format: InfoOutputFormat,
    filter: InfoFilter,
    cwd: Option<&Path>,
    use_color: bool,
) -> ExitCode {
    let supervisor = Arc::new(ProcessSupervisor::new());
    let prober: Arc<dyn AudioProber> =
        Arc::new(LocalAudioProber::new().with_process_supervisor(Arc::clone(&supervisor)));

    let cap_lookup = match FfmpegCapabilityCache::new()
        .load_or_probe_cancellable(shutdown.token())
        .await
    {
        Ok(lookup) => lookup,
        Err(CapabilityError::Cancelled) => {
            eprintln!("Interrupted: deep audit cancelled.");
            return ExitCode::from(INTERRUPTED_EXIT_CODE);
        }
        Err(CapabilityError::BinaryNotFound { binary }) => {
            eprintln!("{}", format_ffmpeg_not_found_error(&binary));
            return ExitCode::FAILURE;
        }
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    if args.debug {
        eprintln!(
            "[debug] ffmpeg: {} (version={}, cached={}, loudnorm={})",
            cap_lookup.fingerprint.absolute_path.display(),
            cap_lookup.capabilities.version,
            cap_lookup.from_cache,
            cap_lookup.capabilities.loudnorm,
        );
    }

    let options = AuditOptions::new()
        .with_max_concurrency(args.jobs.map(NonZeroUsize::get))
        .with_debug(args.debug)
        .with_loudnorm(cap_lookup.capabilities.loudnorm);

    let total_files = endpoints.len();
    let show_progress = std::io::stderr().is_terminal() && total_files > 0;
    let (progress_tx, progress_handle) = if show_progress {
        let (tx, mut rx) = mpsc::channel::<AuditProgress>(32);
        let pb = ProgressBar::with_draw_target(
            Some(total_files as u64),
            ProgressDrawTarget::stderr_with_hz(10),
        );
        let pb_use_color = should_use_color(std::io::stderr().is_terminal());
        pb.set_style(audit_progress_style(pb_use_color));
        pb.enable_steady_tick(Duration::from_millis(100));
        pb.set_message(format_audit_progress_message(
            0,
            total_files,
            Duration::ZERO,
            None,
        ));
        let started = Instant::now();
        let cwd_owned = cwd.map(Path::to_path_buf);
        let handle = tokio::spawn(async move {
            while let Some(update) = rx.recv().await {
                pb.set_length(update.total as u64);
                pb.set_position(update.completed as u64);
                let current_label = update
                    .current
                    .as_ref()
                    .and_then(|ep| ep.as_local_path())
                    .map(|path| display_path(path, cwd_owned.as_deref()));
                pb.set_message(format_audit_progress_message(
                    update.completed,
                    update.total,
                    started.elapsed(),
                    current_label.as_deref(),
                ));
            }
            pb.finish_and_clear();
        });
        (Some(tx), Some(handle))
    } else {
        (None, None)
    };

    let report = audit_endpoints(
        prober,
        cap_lookup.fingerprint.absolute_path,
        endpoints,
        options,
        supervisor,
        shutdown.token(),
        progress_tx,
    )
    .await;

    if let Some(handle) = progress_handle {
        let _ = handle.await;
    }

    if report.cancelled {
        eprintln!("Interrupted: deep audit cancelled.");
        return ExitCode::from(INTERRUPTED_EXIT_CODE);
    }

    let rendered = match render_audit_report(&report, format, filter, cwd, use_color) {
        Ok(text) => text,
        Err(err) => {
            eprintln!("error: failed to serialize deep audit report: {err}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(out_path) = args.out {
        let abs_out = absolutize_path(&out_path);
        match write_bytes_atomic(
            abs_out.clone(),
            rendered.into_bytes(),
            RenameRetryConfig::platform_default(),
            shutdown.token(),
        )
        .await
        {
            Ok(()) => {
                eprintln!(
                    "Wrote {} deep audit report ({} file(s), {} recommendation(s), {} error(s)) to {}",
                    format.label(),
                    report.audited_files,
                    report.recommendations.len(),
                    report.error_count,
                    display_path(&abs_out, cwd)
                );
            }
            Err(EngineError::Cancelled { .. }) => {
                eprintln!("Interrupted: cancelled before writing report.");
                return ExitCode::from(INTERRUPTED_EXIT_CODE);
            }
            Err(err) => {
                eprintln!("error: {}", clean_engine_error(&err.to_string()));
                return ExitCode::FAILURE;
            }
        }
    } else {
        print!("{rendered}");
    }

    if report.error_count > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn audit_progress_template(use_color: bool) -> &'static str {
    if use_color {
        "{spinner:.cyan} Auditing [{bar:30.cyan/blue}] {pos}/{len} | {elapsed_precise} | {msg}"
    } else {
        "{spinner} Auditing [{bar:30}] {pos}/{len} | {elapsed_precise} | {msg}"
    }
}

fn audit_progress_style(use_color: bool) -> ProgressStyle {
    ProgressStyle::with_template(audit_progress_template(use_color))
        .unwrap_or_else(|_| ProgressStyle::default_bar())
        .progress_chars("=> ")
}

fn format_audit_progress_message(
    completed: usize,
    total: usize,
    elapsed: Duration,
    current_label: Option<&str>,
) -> String {
    let eta = if total == 0 || completed >= total {
        Some(Duration::ZERO)
    } else if completed > 0 && !elapsed.is_zero() {
        let remaining = (total - completed) as f64;
        let secs =
            (elapsed.as_secs_f64() * remaining / (completed as f64)).clamp(0.0, 99.0 * 86_400.0);
        Some(Duration::from_secs_f64(secs))
    } else {
        None
    };

    let eta_str = format_eta(eta);
    match current_label {
        Some(label) if !label.is_empty() => format!("ETA {eta_str} | {label}"),
        _ => format!("ETA {eta_str}"),
    }
}

async fn run_presets(args: PresetsArgs) -> ExitCode {
    let shutdown = ShutdownController::new();
    let _signal_guard = shutdown.spawn_signal_listener();

    if args.init {
        return match init_presets_file(shutdown.token()).await {
            Ok(path) => {
                println!(
                    "Created starter presets.toml at {}",
                    display_doctor_path(&path)
                );
                println!(
                    "Edit it to add custom presets, then run `ffbach presets` or `ffbach doctor` to verify."
                );
                ExitCode::SUCCESS
            }
            Err(PresetInitError::AlreadyExists { path }) => {
                eprintln!(
                    "error: presets.toml already exists at {} (not overwritten)",
                    display_doctor_path(&path)
                );
                ExitCode::FAILURE
            }
            Err(PresetInitError::Cancelled) => {
                eprintln!("Interrupted: presets initialization cancelled.");
                ExitCode::from(INTERRUPTED_EXIT_CODE)
            }
            Err(PresetInitError::Io { path, message }) => {
                eprintln!(
                    "error: failed to create {}: {message}",
                    display_doctor_path(&path)
                );
                ExitCode::FAILURE
            }
        };
    }

    let loaded = match load_preset_catalog(shutdown.token()).await {
        Ok(loaded) => loaded,
        Err(PresetLoadError::Cancelled) => {
            eprintln!("Interrupted: cancelled while loading presets.");
            return ExitCode::from(INTERRUPTED_EXIT_CODE);
        }
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let use_color = should_use_color(std::io::stdout().is_terminal());
    print!("{}", format_presets_table(&loaded, use_color));
    ExitCode::SUCCESS
}

fn format_preset_rate(hz: u32) -> String {
    if hz.is_multiple_of(1_000) {
        format!("{}kHz", hz / 1_000)
    } else if hz.is_multiple_of(100) {
        format!("{}.{}kHz", hz / 1_000, (hz % 1_000) / 100)
    } else {
        let khz = f64::from(hz) / 1_000.0;
        let rendered = format!("{khz:.3}");
        let trimmed = rendered.trim_end_matches('0').trim_end_matches('.');
        format!("{trimmed}kHz")
    }
}

fn format_preset_number(val: f64) -> String {
    let rendered = format!("{val:.2}");
    let trimmed = rendered.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

fn format_preset_format_col(entry: &PresetEntry) -> String {
    let spec = &entry.spec;
    let base = match spec.format {
        Some(TargetFormat::Wav) => "wav",
        Some(TargetFormat::Flac) => "flac",
        Some(TargetFormat::Alac) => "alac",
        Some(TargetFormat::Aac) => "m4a",
        Some(TargetFormat::Mp3) => "mp3",
        Some(TargetFormat::Opus) => "opus",
        None => "default",
        _ => "other",
    };

    let mut details = Vec::new();
    if let Some(bits) = spec.bit_depth {
        let bits_label = match bits {
            BitDepthMode::Auto => "auto",
            BitDepthMode::Bits16 => "16b",
            BitDepthMode::Bits24 => "24b",
            BitDepthMode::Float32 => "32f",
        };
        details.push(bits_label.to_string());
    }
    if let Some(kbps) = spec.bitrate_kbps {
        details.push(format!("{kbps}k"));
    } else if let Some(fallback_kbps) = spec.aac_fallback_bitrate_kbps {
        details.push(format!("fdk VBR5/{fallback_kbps}k"));
    }
    if let Some(comp) = spec.compression {
        details.push(format!("comp={comp}"));
    } else if spec.format == Some(TargetFormat::Flac) && entry.name.eq_ignore_ascii_case("archive")
    {
        details.push("comp=8".to_string());
    }

    if details.is_empty() {
        base.to_string()
    } else {
        format!("{base} ({})", details.join(", "))
    }
}

fn format_preset_dsp_col(entry: &PresetEntry) -> String {
    let spec = &entry.spec;
    let mut parts = Vec::new();

    if let Some(hz) = spec.highpass_hz {
        parts.push(format!("highpass={}Hz", format_preset_number(hz)));
    }
    if spec.trim_silence {
        match (spec.silence_threshold_db, spec.silence_duration_secs) {
            (Some(db), Some(dur)) => parts.push(format!(
                "trim-silence({}dB, {}s)",
                format_preset_number(db),
                format_preset_number(dur)
            )),
            (Some(db), None) => parts.push(format!("trim-silence({}dB)", format_preset_number(db))),
            (None, Some(dur)) => {
                parts.push(format!("trim-silence({}s)", format_preset_number(dur)))
            }
            (None, None) => parts.push("trim-silence".to_string()),
        }
    }
    if let Some(mode) = spec.loudnorm {
        let mode_label = match mode {
            LoudnormMode::OnePass => "loudnorm",
            LoudnormMode::TwoPassLinear => "loudnorm-linear",
            _ => "loudnorm",
        };
        match (spec.lufs, spec.tp) {
            (Some(lufs), Some(tp)) => parts.push(format!(
                "{mode_label}({} LUFS/{} dBTP)",
                format_preset_number(lufs),
                format_preset_number(tp)
            )),
            (Some(lufs), None) => {
                parts.push(format!("{mode_label}({} LUFS)", format_preset_number(lufs)))
            }
            (None, Some(tp)) => {
                parts.push(format!("{mode_label}({} dBTP)", format_preset_number(tp)))
            }
            (None, None) => parts.push(mode_label.to_string()),
        }
    }
    match spec.strip_cover {
        Some(true) => parts.push("strip-cover".to_string()),
        Some(false) => parts.push("keep-cover".to_string()),
        None => {}
    }

    if parts.is_empty() {
        "-".to_string()
    } else {
        parts.join(", ")
    }
}

fn format_preset_channels(mode: ChannelMode) -> String {
    match mode {
        ChannelMode::Keep => "keep".to_string(),
        ChannelMode::Mono => "mono".to_string(),
        ChannelMode::Stereo => "stereo".to_string(),
        ChannelMode::Left => "left".to_string(),
        ChannelMode::Right => "right".to_string(),
        ChannelMode::SingleChannel(idx) => format!("ch:{idx}"),
        _ => "keep".to_string(),
    }
}

fn pad_right_col(text: &str, width: usize) -> String {
    let len = text.chars().count();
    if len >= width {
        text.to_string()
    } else {
        format!("{text}{}", " ".repeat(width - len))
    }
}

fn format_presets_table(loaded: &LoadedPresetCatalog, use_color: bool) -> String {
    use std::fmt::Write;

    const HEADERS: [&str; 7] = [
        "Name",
        "Source",
        "Aliases",
        "Format",
        "Rate",
        "Channels",
        "DSP & Cover",
    ];

    let builtin_names: Vec<String> = builtin_presets()
        .into_iter()
        .map(|entry| entry.name.to_ascii_lowercase())
        .collect();

    let rows: Vec<[String; 7]> = loaded
        .catalog
        .entries()
        .iter()
        .map(|entry| {
            let source = match entry.source {
                PresetSource::BuiltIn => "built-in".to_string(),
                PresetSource::User => {
                    if builtin_names
                        .iter()
                        .any(|b| b.eq_ignore_ascii_case(&entry.name))
                    {
                        "user (override)".to_string()
                    } else {
                        "user".to_string()
                    }
                }
            };
            let aliases = if entry.spec.aliases.is_empty() {
                "-".to_string()
            } else {
                entry.spec.aliases.join(", ")
            };
            let format = format_preset_format_col(entry);
            let rate = match entry.spec.sample_rate {
                Some(hz) => format_preset_rate(hz),
                None if entry.spec.format == Some(TargetFormat::Opus) => "48kHz (opus)".to_string(),
                None => "keep".to_string(),
            };
            let channels = entry
                .spec
                .channels
                .map_or_else(|| "keep".to_string(), format_preset_channels);
            let dsp = format_preset_dsp_col(entry);
            [
                entry.name.clone(),
                source,
                aliases,
                format,
                rate,
                channels,
                dsp,
            ]
        })
        .collect();

    let mut widths: [usize; 7] = HEADERS.map(|h| h.chars().count());
    for row in &rows {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }

    let mut out = String::new();
    let header_line: Vec<String> = HEADERS
        .iter()
        .enumerate()
        .map(|(i, h)| {
            let padded = pad_right_col(h, widths[i]);
            if use_color {
                padded.bold().to_string()
            } else {
                padded
            }
        })
        .collect();
    let _ = writeln!(out, "{}", header_line.join("  "));

    let sep: String = widths
        .iter()
        .map(|&w| "-".repeat(w))
        .collect::<Vec<_>>()
        .join("  ");
    if use_color {
        let _ = writeln!(out, "{}", sep.dimmed());
    } else {
        let _ = writeln!(out, "{sep}");
    }

    for (entry, row) in loaded.catalog.entries().iter().zip(&rows) {
        let rendered: Vec<String> = row
            .iter()
            .enumerate()
            .map(|(i, cell)| {
                let padded = pad_right_col(cell, widths[i]);
                if use_color && i == 0 {
                    padded.cyan().bold().to_string()
                } else if use_color && i == 1 && entry.source == PresetSource::User {
                    padded.green().to_string()
                } else {
                    padded
                }
            })
            .collect();
        let _ = writeln!(out, "{}", rendered.join("  "));
    }

    let _ = writeln!(out);
    let path_str = display_doctor_path(&loaded.path);
    if loaded.file_loaded {
        let custom_count = loaded.catalog.user_preset_names().len();
        let _ = writeln!(
            out,
            "presets.toml: {path_str} (loaded, {custom_count} custom preset(s))"
        );
    } else {
        let _ = writeln!(
            out,
            "presets.toml: {path_str} (not found — run `ffbach presets --init` to create a starter template)"
        );
    }
    let _ = writeln!(
        out,
        "Tip: apply with `ffbach -p <NAME> ...` (any CLI flag overrides the preset)."
    );

    out
}

async fn run_doctor_cmd() -> ExitCode {
    let shutdown = ShutdownController::new();
    let _signal_guard = shutdown.spawn_signal_listener();

    let report = match run_doctor(shutdown.token()).await {
        Ok(report) => report,
        Err(DoctorError::Cancelled) => {
            eprintln!("Interrupted: diagnostics cancelled.");
            return ExitCode::from(INTERRUPTED_EXIT_CODE);
        }
    };

    print!("{}", format_doctor_report(&report));

    if report.has_fatal_errors() {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn format_doctor_badge(tag: &str) -> String {
    format!("{:<6}", format!("[{tag}]"))
}

fn display_doctor_path(path: &Path) -> String {
    let raw = path.display().to_string();
    if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{unc}")
    } else if let Some(stripped) = raw.strip_prefix(r"\\?\") {
        stripped.to_string()
    } else {
        raw
    }
}

fn format_ffmpeg_not_found_error(binary: &Path) -> String {
    if env::var_os(FFMPEG_PATH_ENV).is_some_and(|v| !v.is_empty()) {
        format!(
            "error: FFmpeg binary '{}' (from {FFMPEG_PATH_ENV}) was not found.\n\
             hint: verify {FFMPEG_PATH_ENV} points to a valid ffmpeg executable or unset it to search PATH, then run `ffbach doctor` for diagnostics.",
            binary.display()
        )
    } else {
        format!(
            "error: FFmpeg binary '{}' was not found in PATH.\n\
             hint: install FFmpeg and ensure it is available on your PATH (or set {FFMPEG_PATH_ENV}), then run `ffbach doctor` for diagnostics.",
            binary.display()
        )
    }
}

fn format_ffmpeg_install_hints(os: &str) -> &'static str {
    match os {
        "windows" => {
            "Install FFmpeg (Windows):\n\
             \x20 - winget install Gyan.FFmpeg\n\
             \x20 - scoop install ffmpeg\n\
             \x20 - choco install ffmpeg\n\
             \x20 Or download a full FFmpeg 7+ build and set FFBACH_FFMPEG_PATH."
        }
        "linux" => {
            "Install FFmpeg (Linux):\n\
             \x20 - Debian / Ubuntu: sudo apt install ffmpeg\n\
             \x20 - Fedora / RHEL:   sudo dnf install ffmpeg\n\
             \x20 - Arch Linux:      sudo pacman -S ffmpeg\n\
             \x20 Or point FFBACH_FFMPEG_PATH to a custom FFmpeg 7+ build (with --enable-libsoxr)."
        }
        _ => {
            "Install FFmpeg:\n\
             \x20 Install FFmpeg 7+ (with libsoxr, libopus, libmp3lame) on your PATH, or set FFBACH_FFMPEG_PATH."
        }
    }
}

fn format_doctor_report(report: &DoctorReport) -> String {
    use std::fmt::Write;

    let mut out = String::new();
    let _ = writeln!(out, "ffbach doctor");
    let _ = writeln!(out, "=============");

    let _ = writeln!(out, "System:");
    let _ = writeln!(
        out,
        "  [OK]   ffbach      {} ({}/{})",
        report.version, report.os, report.arch
    );
    let _ = writeln!(out, "  [OK]   CPU cores   {} logical", report.logical_cores);

    let _ = writeln!(out, "Environment:");
    if report.env_overrides.is_empty() {
        let _ = writeln!(out, "  [OK]   no active FFBACH_* overrides");
    } else {
        for ov in &report.env_overrides {
            let _ = writeln!(out, "  [INFO] {:<20} = {}", ov.name, ov.value);
        }
    }

    let _ = writeln!(out, "Binaries:");
    for (check, required) in [(&report.ffmpeg, true), (&report.ffprobe, false)] {
        match &check.status {
            BinaryStatus::Available { path, version } => {
                let _ = writeln!(
                    out,
                    "  {} {:<8} {} ({})",
                    format_doctor_badge("OK"),
                    check.name,
                    version,
                    display_doctor_path(path)
                );
            }
            BinaryStatus::Missing { configured } => {
                let tag = if required { "FAIL" } else { "WARN" };
                let _ = writeln!(
                    out,
                    "  {} {:<8} not found (configured: {})",
                    format_doctor_badge(tag),
                    check.name,
                    display_doctor_path(configured)
                );
            }
            BinaryStatus::Error {
                configured,
                path,
                message,
            } => {
                let tag = if required { "FAIL" } else { "WARN" };
                let shown = path.as_deref().unwrap_or(configured.as_path());
                let _ = writeln!(
                    out,
                    "  {} {:<8} error ({}): {message}",
                    format_doctor_badge(tag),
                    check.name,
                    display_doctor_path(shown)
                );
            }
        }
    }

    if matches!(report.ffmpeg.status, BinaryStatus::Missing { .. }) {
        if report
            .env_overrides
            .iter()
            .any(|ov| ov.name == FFMPEG_PATH_ENV)
        {
            let _ = writeln!(
                out,
                "  [INFO] {FFMPEG_PATH_ENV} is set; verify the configured path or unset it to search PATH"
            );
        }
        let _ = writeln!(out, "{}", format_ffmpeg_install_hints(&report.os));
    }

    let _ = writeln!(out, "Capability cache:");
    let (cache_tag, cache_desc) = match report.capability_cache.status {
        CacheStatus::Hit => ("OK", "hit"),
        CacheStatus::Refreshed => ("OK", "refreshed"),
        CacheStatus::Unwritable => ("WARN", "probed live (cache file unwritable)"),
        CacheStatus::Skipped => ("SKIP", "skipped (ffmpeg unavailable)"),
    };
    let _ = writeln!(
        out,
        "  {} {} ({cache_desc})",
        format_doctor_badge(cache_tag),
        display_doctor_path(&report.capability_cache.path)
    );

    let _ = writeln!(out, "Encoders & DSP:");
    if let Some(caps) = &report.capabilities {
        let soxr_line = if caps.libsoxr {
            "  [OK]   libsoxr     available"
        } else {
            "  [WARN] libsoxr     missing (resampling will fall back to native swr resampler)"
        };
        let _ = writeln!(out, "{soxr_line}");

        let fdk_line = if caps.libfdk_aac {
            "  [OK]   libfdk_aac  available (VBR 5 enabled for AAC/portable)"
        } else {
            "  [INFO] libfdk_aac  unavailable (falling back to native aac encoder)"
        };
        let _ = writeln!(out, "{fdk_line}");

        let opus_line = if caps.libopus {
            "  [OK]   libopus     available"
        } else {
            "  [WARN] libopus     missing (opus format and voice preset unavailable)"
        };
        let _ = writeln!(out, "{opus_line}");

        let mp3_line = if caps.libmp3lame {
            "  [OK]   libmp3lame  available"
        } else {
            "  [WARN] libmp3lame  missing (mp3 format unavailable)"
        };
        let _ = writeln!(out, "{mp3_line}");

        let core_ok = caps.flac && caps.alac && caps.aac && caps.loudnorm;
        let core_tag = if core_ok { "OK" } else { "WARN" };
        let _ = writeln!(
            out,
            "  {} built-ins   flac={} alac={} aac={} loudnorm={}",
            format_doctor_badge(core_tag),
            yes_no(caps.flac),
            yes_no(caps.alac),
            yes_no(caps.aac),
            yes_no(caps.loudnorm),
        );
    } else {
        let _ = writeln!(out, "  [SKIP] unavailable (ffmpeg probe failed)");
    }

    let _ = writeln!(out, "Presets:");
    let _ = writeln!(
        out,
        "  path:  {}",
        display_doctor_path(&report.presets.path)
    );
    match &report.presets.status {
        PresetsStatus::NotFound { builtin_count } => {
            let _ = writeln!(
                out,
                "  [OK]   presets.toml not found ({builtin_count} built-in presets active: asr, voice, archive, portable)"
            );
        }
        PresetsStatus::Loaded {
            builtin_count,
            user_presets,
        } => {
            let names = if user_presets.is_empty() {
                "none".to_string()
            } else {
                user_presets.join(", ")
            };
            let _ = writeln!(
                out,
                "  [OK]   loaded {} custom preset(s) [{names}] (+ {builtin_count} built-in)",
                user_presets.len()
            );
        }
        PresetsStatus::Error { message } => {
            let _ = writeln!(out, "  [FAIL] invalid presets.toml: {message}");
        }
    }

    let _ = writeln!(out, "Write permissions:");
    for perm in &report.write_permissions {
        if perm.writable {
            let _ = writeln!(
                out,
                "  [OK]   {:<22} writable ({})",
                perm.label,
                display_doctor_path(&perm.probed_dir)
            );
        } else {
            let detail = perm.detail.as_deref().unwrap_or("permission denied");
            let _ = writeln!(
                out,
                "  [WARN] {:<22} not writable ({}: {detail})",
                perm.label,
                display_doctor_path(&perm.probed_dir)
            );
        }
    }

    let warnings = report.warnings();
    if !warnings.is_empty() {
        let _ = writeln!(out, "Warnings:");
        for w in &warnings {
            let _ = writeln!(out, "  ! {w}");
        }
    }

    if report.has_fatal_errors() {
        let _ = writeln!(out, "Status: FAILED");
    } else if !warnings.is_empty() {
        let _ = writeln!(out, "Status: OK ({} warning(s))", warnings.len());
    } else {
        let _ = writeln!(out, "Status: OK");
    }

    out
}

const fn yes_no(flag: bool) -> &'static str {
    if flag { "yes" } else { "no" }
}

/// Expands any `-` entry by reading newline-separated paths from `stdin` on `spawn_blocking`.
///
/// Returns `(expanded_inputs, default_to_cwd_if_empty)` so that an empty `stdin` stream never
/// silently falls back to scanning the current working directory.
async fn resolve_raw_inputs(inputs: Vec<PathBuf>) -> Result<(Vec<PathBuf>, bool), String> {
    if inputs.is_empty() {
        return Ok((Vec::new(), true));
    }

    let has_stdin = inputs.iter().any(|p| p.as_os_str() == "-");
    if !has_stdin {
        return Ok((inputs, false));
    }

    let stdin_paths = tokio::task::spawn_blocking(|| {
        let stdin = std::io::stdin();
        parse_stdin_paths(stdin.lock())
    })
    .await
    .map_err(|err| format!("failed to join stdin reader task: {err}"))?
    .map_err(|err| format!("failed to read input paths from stdin: {err}"))?;

    let mut expanded = Vec::with_capacity(inputs.len() + stdin_paths.len());
    let mut stdin_inserted = false;
    for path in inputs {
        if path.as_os_str() == "-" {
            if !stdin_inserted {
                expanded.extend(stdin_paths.iter().cloned());
                stdin_inserted = true;
            }
        } else {
            expanded.push(path);
        }
    }

    Ok((expanded, false))
}

fn format_empty_discovery_message(
    include_video: bool,
    stats: &DiscoveryStats,
    from_empty_stdin: bool,
) -> String {
    let mut lines = Vec::new();
    if include_video {
        lines.push("error: no recognized audio or video files found".to_string());
    } else {
        lines.push("error: no recognized audio files found".to_string());
    }

    if from_empty_stdin {
        lines.push("hint: stdin provided no input paths.".to_string());
    }

    if stats.skipped_subdirs > 0 {
        let noun = if stats.skipped_subdirs == 1 {
            "subdirectory"
        } else {
            "subdirectories"
        };
        lines.push(format!(
            "hint: found {} {noun} skipped during non-recursive scan; pass -R/--recursive to scan nested folders.",
            stats.skipped_subdirs
        ));
    }

    if stats.skipped_video_files > 0 {
        let noun = if stats.skipped_video_files == 1 {
            "video container"
        } else {
            "video containers"
        };
        let ext_list = stats
            .skipped_video_extensions
            .iter()
            .map(|ext| format!(".{ext}"))
            .collect::<Vec<_>>()
            .join(", ");
        let example_ext = stats
            .skipped_video_extensions
            .first()
            .map(String::as_str)
            .unwrap_or("mp4");
        if ext_list.is_empty() {
            lines.push(format!(
                "hint: found {} {noun} skipped during audio-only scan; pass --include-video or specify explicit files/globs (e.g. \"*.{example_ext}\").",
                stats.skipped_video_files
            ));
        } else {
            lines.push(format!(
                "hint: found {} {noun} ({ext_list}) skipped during audio-only scan; pass --include-video or specify explicit files/globs (e.g. \"*.{example_ext}\").",
                stats.skipped_video_files
            ));
        }
    }

    if !from_empty_stdin
        && stats.skipped_subdirs == 0
        && stats.skipped_video_files == 0
        && stats.excluded_out_dir
    {
        lines.push(
            "hint: output directory was excluded from input scanning; specify a different input directory or --out-dir."
                .to_string(),
        );
    }

    lines.join("\n")
}

fn absolutize_path(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

fn display_path(path: &Path, cwd: Option<&Path>) -> String {
    if let Some(base) = cwd
        && let Ok(rel) = path.strip_prefix(base)
        && !rel.as_os_str().is_empty()
    {
        return rel.display().to_string();
    }
    path.display().to_string()
}

fn display_endpoint(endpoint: &IoEndpoint, cwd: Option<&Path>) -> String {
    match endpoint.as_local_path() {
        Some(path) => display_path(path, cwd),
        None => format!("{endpoint:?}"),
    }
}

fn format_plan_error(err: &PlanError, cwd: Option<&Path>) -> String {
    match err {
        PlanError::OutputCollision {
            destination,
            sources,
        } => {
            let dst = display_endpoint(destination, cwd);
            let src_list: Vec<String> = sources
                .iter()
                .map(|src| display_endpoint(src, cwd))
                .collect();
            format!(
                "output collision at \"{dst}\" from {} inputs: {}",
                sources.len(),
                src_list.join(", ")
            )
        }
        PlanError::SourceEqualsDestination { endpoint } => {
            let path = display_endpoint(endpoint, cwd);
            format!("source equals destination without --in-place: \"{path}\"")
        }
        PlanError::InvalidConfiguration { reason }
        | PlanError::UnsupportedCombination { reason } => reason.clone(),
        PlanError::MissingCapability { reason, .. } => format!(
            "{reason}\nhint: run `ffbach doctor` to inspect your FFmpeg build and available encoders/filters (or set {FFMPEG_PATH_ENV} to a full FFmpeg build)."
        ),
        other => other.to_string(),
    }
}

fn format_probe_error(err: &ProbeError, debug: bool) -> String {
    let fallback;
    let raw = match err {
        ProbeError::UnsupportedEndpoint { .. } => "unsupported input endpoint",
        ProbeError::Cancelled { .. } => "probing cancelled",
        ProbeError::Io { message, .. }
        | ProbeError::Parse { message, .. }
        | ProbeError::FallbackFailed { message, .. } => message.as_str(),
        other => {
            fallback = other.to_string();
            fallback.as_str()
        }
    };
    ffbach_engine::format_ffmpeg_stderr(raw, debug)
}

fn print_errors(errors: &[FileErrorEntry], cwd: Option<&Path>) {
    eprintln!("Errors ({}):", errors.len());
    for entry in errors {
        let label = display_path(&entry.path, cwd);
        eprintln!("  - {label}: {}", entry.cause);
    }
}

fn format_sample_rate(hz: u32) -> String {
    if hz.is_multiple_of(1_000) {
        format!("{}kHz", hz / 1_000)
    } else if hz.is_multiple_of(100) {
        format!("{}.{}kHz", hz / 1_000, (hz % 1_000) / 100)
    } else {
        let khz = f64::from(hz) / 1_000.0;
        let rendered = format!("{khz:.3}");
        let trimmed = rendered.trim_end_matches('0').trim_end_matches('.');
        format!("{trimmed}kHz")
    }
}

fn format_sample_format(sf: SampleFormat) -> String {
    match sf {
        SampleFormat::Int(bits) => format!("{bits}b"),
        SampleFormat::Float(bits) => format!("{bits}f"),
    }
}

fn format_probe_spec(probe: &AudioProbe) -> String {
    let mut parts = Vec::with_capacity(5);
    parts.push(probe.codec.clone());
    parts.push(format_sample_rate(probe.sample_rate));
    if let Some(sf) = probe.sample_format {
        parts.push(format_sample_format(sf));
    }
    parts.push(format!("{}ch", probe.channels));
    if probe.is_lossy
        && let Some(bps) = probe.bitrate_bps
    {
        parts.push(format!("{}kbps", bps.saturating_add(500) / 1_000));
    }
    parts.join(" ")
}

fn format_conversion_spec(plan: &ConversionPlan) -> String {
    let mut parts = Vec::with_capacity(9);
    parts.push(plan.encoder.clone());
    parts.push(format_sample_rate(plan.sample_rate));
    if let Some(sf) = plan.sample_format {
        parts.push(format_sample_format(sf));
    }
    parts.push(format!("{}ch", plan.channels));
    if let Some(bps) = plan.bitrate_bps {
        parts.push(format!("{}kbps", bps.saturating_add(500) / 1_000));
    }
    if let Some(lvl) = plan.compression {
        parts.push(format!("c={lvl}"));
    }
    for stage in &plan.filter_chain {
        if let Some(rest) = stage.strip_prefix("highpass=f=") {
            let hz = rest.split(':').next().unwrap_or(rest);
            parts.push(format!("hp={hz}Hz"));
        } else if stage.starts_with("silenceremove=") {
            parts.push("trim".to_string());
        } else if stage.starts_with("loudnorm=") {
            if plan.two_pass_loudnorm {
                parts.push("loudnorm-2pass".to_string());
            } else {
                parts.push("loudnorm".to_string());
            }
        }
    }
    parts.join(" ")
}

fn format_dry_run_job(job: &PlannedJob, cwd: Option<&Path>) -> String {
    let src = display_endpoint(&job.source, cwd);
    let dst = display_endpoint(&job.destination, cwd);
    let src_spec = format_probe_spec(&job.probe);

    let (tag, detail) = match &job.action {
        PlannedAction::Convert(plan) => (
            "CONVERT",
            format!("{src_spec} -> {}", format_conversion_spec(plan)),
        ),
        PlannedAction::StreamCopyFile => ("STREAM-COPY", format!("{src_spec} -> fs::copy")),
        PlannedAction::StreamCopyRemux(remux) => {
            let mut target = format!("remux {}", remux.container);
            if remux.mp4_faststart {
                target.push_str(" +faststart");
            }
            ("STREAM-COPY", format!("{src_spec} -> {target}"))
        }
        PlannedAction::SkipExisting => ("SKIP", "destination already exists".to_string()),
        PlannedAction::SkipUpToDate => ("SKIP", "destination is up to date".to_string()),
        other => ("OTHER", format!("{src_spec} -> {other:?}")),
    };

    let mode_note = if job.in_place && job.delete_source_after {
        " [in-place, delete-source]"
    } else if job.in_place {
        " [in-place]"
    } else {
        ""
    };

    format!("  [{tag:<11}] {src} -> {dst}  ({detail}){mode_note}")
}

fn format_dry_run_plan(plan: &BatchPlan, failed_count: usize, cwd: Option<&Path>) -> String {
    use std::fmt::Write;

    let mut out = String::new();
    let _ = writeln!(out, "Dry run (no files will be modified):");

    let mut convert_count = 0usize;
    let mut copy_count = 0usize;
    let mut skip_count = 0usize;

    for job in &plan.jobs {
        match job.action {
            PlannedAction::Convert(_) => convert_count += 1,
            PlannedAction::StreamCopyFile | PlannedAction::StreamCopyRemux(_) => copy_count += 1,
            PlannedAction::SkipExisting | PlannedAction::SkipUpToDate => skip_count += 1,
            _ => {}
        }
        let _ = writeln!(out, "{}", format_dry_run_job(job, cwd));
    }

    let _ = writeln!(
        out,
        "Dry run summary: {convert_count} convert, {copy_count} stream-copy, {skip_count} skip, {failed_count} failed (no files written)"
    );
    out
}

fn format_skip_hint(counts: SkipBreakdown, reported_skipped: usize) -> Option<String> {
    if reported_skipped == 0 {
        return None;
    }

    if counts.existing > 0 {
        if counts.up_to_date > 0 {
            Some(format!(
                "Hint: {reported_skipped} file(s) skipped ({} already exist, {} up to date). Use -y/--overwrite to replace or -u/--update to re-convert newer sources.",
                counts.existing, counts.up_to_date
            ))
        } else {
            Some(format!(
                "Hint: {reported_skipped} file(s) skipped because the destination already exists. Use -y/--overwrite to replace or -u/--update to re-convert newer sources."
            ))
        }
    } else if counts.in_place_same_file_noop > 0 {
        Some(format!(
            "Hint: {reported_skipped} file(s) skipped because they already match target specs. Use --force-reencode to re-process in place or -y/--overwrite for existing outputs."
        ))
    } else {
        Some(format!(
            "Hint: {reported_skipped} file(s) skipped because the destination is up to date. Use -y/--overwrite to re-convert anyway."
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            reason: "the 'libopus' encoder is not available in this FFmpeg build (required for opus output)".to_string(),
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
}
