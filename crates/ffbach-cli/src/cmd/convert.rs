use std::collections::HashMap;
use std::env;
use std::io::IsTerminal;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use ffbach_core::{
    AudioProbe, BatchEvent, BatchInput, BatchPlan, CaseSensitivity, ConversionPlan,
    DiskSpaceReport, ExplainActionKind, IoEndpoint, PlannedAction, PlannedJob, PlannerCapabilities,
    SampleFormat, endpoints_equivalent, estimate_batch_size, group_decision_notes, plan_batch,
    resolve_destination_path,
};
use ffbach_engine::{
    AudioProber, BatchDispatcher, CapabilityError, DebugLog, DiscoveryOptions,
    DiskSpaceCheckOutcome, DiskSpaceError, DispatcherConfig, EngineError, FfmpegAudioEngine,
    FfmpegCapabilityCache, LocalAudioProber, PreBatchFailure, PresetLoadError, ProcessSupervisor,
    ShutdownController, build_ffmpeg_args, build_loudnorm_pass1_args, check_batch_disk_space,
    detect_logical_cores, discover_inputs_with_report, format_ffmpeg_command,
    inspect_destination_states, load_preset_catalog, probe_endpoints,
};
use owo_colors::OwoColorize;
use tokio::sync::mpsc;

use crate::args::{ConvertArgs, EventsFormatArg};
use crate::cmd::{
    FileErrorEntry, INTERRUPTED_EXIT_CODE, ResolveInputsError, absolutize_path, display_endpoint,
    format_empty_discovery_message, format_ffmpeg_not_found_error, format_plan_error,
    format_probe_error, print_errors, resolve_raw_inputs,
};
use crate::telemetry::{BatchTelemetry, format_bytes, format_final_summary};
use crate::ui::{
    BatchReporter, OutputMode, clean_engine_error, detect_output_mode,
    is_redundant_libsoxr_warning, should_use_color,
};
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct SkipBreakdown {
    pub(super) existing: usize,
    pub(super) up_to_date: usize,
    pub(super) in_place_same_file_noop: usize,
}

impl SkipBreakdown {
    pub(super) fn from_plan(plan: &BatchPlan, case_sensitivity: CaseSensitivity) -> Self {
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

pub(crate) async fn run_convert(args: ConvertArgs) -> ExitCode {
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

    let (raw_inputs, default_to_cwd_if_empty) =
        match resolve_raw_inputs(args.inputs.clone(), &shutdown).await {
            Ok(res) => res,
            Err(ResolveInputsError::Cancelled) => {
                eprintln!("Interrupted: cancelled before conversion started.");
                return ExitCode::from(INTERRUPTED_EXIT_CODE);
            }
            Err(ResolveInputsError::Failed(msg)) => {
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

    if shutdown.is_cancelled() {
        eprintln!("Interrupted: cancelled before conversion started.");
        return ExitCode::from(INTERRUPTED_EXIT_CODE);
    }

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
    let use_color_stderr = should_use_color(std::io::stderr().is_terminal());
    let use_color_stdout = should_use_color(std::io::stdout().is_terminal());

    if config.dry_run {
        let dry_run_disk = if args.ignore_disk_space || plan.jobs.is_empty() {
            None
        } else {
            match check_batch_disk_space(&plan, shutdown.token()).await {
                Ok(outcome) => Some(outcome),
                Err(DiskSpaceError::Cancelled) => {
                    eprintln!("Interrupted: cancelled before conversion started.");
                    return ExitCode::from(INTERRUPTED_EXIT_CODE);
                }
                Err(err) => {
                    if !args.quiet {
                        eprintln!("warning: pre-flight disk-space check failed: {err}");
                    }
                    None
                }
            }
        };

        if !args.quiet {
            for warning in &plan.warnings {
                eprintln!("warning: {warning}");
            }
            if let Some(outcome) = &dry_run_disk {
                match evaluate_disk_space_gate(outcome, false) {
                    DiskSpaceGateAction::Proceed => {}
                    DiskSpaceGateAction::Warn(warnings) => {
                        for warning in warnings {
                            eprintln!("warning: {warning}");
                        }
                    }
                    DiskSpaceGateAction::Block(message) => {
                        eprintln!("warning: {message}");
                    }
                }
            }
        }
        for job in &plan.jobs {
            if !args.quiet {
                for warning in &job.warnings {
                    if libsoxr_header_warned && is_redundant_libsoxr_warning(warning) {
                        continue;
                    }
                    eprintln!("warning [job {}]: {warning}", job.job_id);
                }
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

        if !args.quiet {
            print!(
                "{}",
                format_dry_run_plan(&plan, preflight_failures.len(), cwd.as_deref())
            );
            if let Some(est_line) = format_dry_run_size_estimate(
                &plan,
                dry_run_disk.as_ref().map(|outcome| &outcome.report),
            ) {
                print!("{est_line}");
            }

            let total_skipped = skip_counts.existing + skip_counts.up_to_date;
            if let Some(hint) = format_skip_hint(skip_counts, total_skipped) {
                println!("{hint}");
            }
            if args.explain {
                print!(
                    "{}",
                    format_plan_explanation(&plan, cwd.as_deref(), use_color_stdout)
                );
            }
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

    if args.ignore_disk_space {
        if args.debug {
            eprintln!("[debug] skipping pre-flight disk-space check (--ignore-disk-space)");
        }
    } else if !plan.jobs.is_empty() {
        match check_batch_disk_space(&plan, shutdown.token()).await {
            Ok(outcome) => {
                if args.debug {
                    for vol in &outcome.report.volumes {
                        eprintln!(
                            "[debug] disk space: mount={} id={} jobs={} est={}..{} (expected {}) avail={} status={:?}",
                            vol.volume.mount_point,
                            vol.volume.volume_id,
                            vol.job_count,
                            format_bytes(vol.estimated.min_bytes),
                            format_bytes(vol.estimated.max_bytes),
                            format_bytes(vol.estimated.expected_bytes),
                            format_bytes(vol.volume.available_bytes),
                            vol.status,
                        );
                    }
                }
                match evaluate_disk_space_gate(&outcome, false) {
                    DiskSpaceGateAction::Proceed => {}
                    DiskSpaceGateAction::Warn(warnings) => {
                        if !args.quiet {
                            for warning in warnings {
                                eprintln!("warning: {warning}");
                            }
                        }
                    }
                    DiskSpaceGateAction::Block(message) => {
                        eprintln!("error: {message}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            Err(DiskSpaceError::Cancelled) => {
                eprintln!("Interrupted: cancelled before conversion started.");
                return ExitCode::from(INTERRUPTED_EXIT_CODE);
            }
            Err(err) => {
                if !args.quiet {
                    eprintln!("warning: pre-flight disk-space check failed: {err}");
                }
            }
        }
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

    let events_jsonl = matches!(args.events, Some(EventsFormatArg::Jsonl));
    let output_mode = detect_output_mode(args.quiet, events_jsonl, std::io::stderr().is_terminal());
    if args.explain && !args.quiet {
        eprint!(
            "{}",
            format_plan_explanation(&plan, cwd.as_deref(), use_color_stderr)
        );
    }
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
    if output_mode != OutputMode::Quiet && output_mode != OutputMode::Jsonl {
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

pub(super) fn format_dry_run_plan(
    plan: &BatchPlan,
    failed_count: usize,
    cwd: Option<&Path>,
) -> String {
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

/// Maximum number of representative file paths listed inline for a grouped `--explain` entry.
const MAX_EXPLAIN_SAMPLE_FILES: usize = 3;

pub(super) fn format_plan_explanation(
    plan: &BatchPlan,
    cwd: Option<&Path>,
    use_color: bool,
) -> String {
    use std::fmt::Write;

    let groups = group_decision_notes(&plan.jobs);
    if groups.is_empty() {
        return String::new();
    }

    let jobs_by_id: HashMap<u64, &PlannedJob> =
        plan.jobs.iter().map(|job| (job.job_id, job)).collect();

    let mut out = String::new();
    if use_color {
        let _ = writeln!(out, "{}", "Planner explanation:".bold());
    } else {
        let _ = writeln!(out, "Planner explanation:");
    }

    for group in groups {
        let raw_tag = format!("[{:<11}]", group.action_kind.tag());
        let styled_tag = if use_color {
            match group.action_kind {
                ExplainActionKind::Convert => raw_tag.green().bold().to_string(),
                ExplainActionKind::StreamCopyFile | ExplainActionKind::StreamCopyRemux => {
                    raw_tag.cyan().bold().to_string()
                }
                ExplainActionKind::SkipExisting | ExplainActionKind::SkipUpToDate => {
                    raw_tag.yellow().bold().to_string()
                }
                _ => raw_tag.bold().to_string(),
            }
        } else {
            raw_tag
        };

        if group.job_ids.len() == 1
            && let Some(job) = jobs_by_id.get(&group.job_ids[0])
        {
            let src = display_endpoint(&job.source, cwd);
            let dst = display_endpoint(&job.destination, cwd);
            let _ = writeln!(out, "  {styled_tag} {src} -> {dst}");
        } else {
            let mut samples: Vec<String> = group
                .job_ids
                .iter()
                .take(MAX_EXPLAIN_SAMPLE_FILES)
                .filter_map(|id| jobs_by_id.get(id))
                .map(|job| display_endpoint(&job.source, cwd))
                .collect();
            let extra = group.job_ids.len().saturating_sub(samples.len());
            if extra > 0 {
                samples.push(format!("+{extra} more"));
            }
            let _ = writeln!(
                out,
                "  {styled_tag} {} files ({})",
                group.job_ids.len(),
                samples.join(", ")
            );
        }

        for note in &group.notes {
            let label = format!("{}:", note.category.label());
            let padded_label = format!("{label:<11}");
            if use_color {
                let _ = writeln!(
                    out,
                    "    - {} {} — {}",
                    padded_label.dimmed(),
                    note.decision.bold(),
                    note.reason
                );
            } else {
                let _ = writeln!(
                    out,
                    "    - {padded_label} {} — {}",
                    note.decision, note.reason
                );
            }
        }
    }

    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum DiskSpaceGateAction {
    Proceed,
    Warn(Vec<String>),
    Block(String),
}

fn format_estimated_range(min_bytes: u64, expected_bytes: u64, max_bytes: u64) -> String {
    if min_bytes == max_bytes {
        format_bytes(expected_bytes)
    } else {
        format!(
            "~{} (range {} - {})",
            format_bytes(expected_bytes),
            format_bytes(min_bytes),
            format_bytes(max_bytes)
        )
    }
}

pub(super) fn evaluate_disk_space_gate(
    outcome: &DiskSpaceCheckOutcome,
    ignore_disk_space: bool,
) -> DiskSpaceGateAction {
    if outcome.report.has_insufficient() {
        let mut lines = Vec::new();
        for vol in outcome.report.insufficient_volumes() {
            let range = format_estimated_range(
                vol.estimated.min_bytes,
                vol.estimated.expected_bytes,
                vol.estimated.max_bytes,
            );
            lines.push(format!(
                "insufficient disk space on '{}' ({} file(s)): estimated output {range}, available {} (short by ~{})",
                vol.volume.mount_point,
                vol.job_count,
                format_bytes(vol.volume.available_bytes),
                format_bytes(vol.shortfall_bytes),
            ));
        }

        if ignore_disk_space {
            let mut warnings = outcome.probe_warnings.clone();
            for line in lines {
                warnings.push(format!(
                    "{line}; proceeding because --ignore-disk-space was set"
                ));
            }
            return DiskSpaceGateAction::Warn(warnings);
        }

        lines.push(
            "hint: free up space, choose another --out-dir, or pass --ignore-disk-space to override."
                .to_string(),
        );
        return DiskSpaceGateAction::Block(lines.join("\n"));
    }

    let mut warnings = outcome.probe_warnings.clone();
    for vol in outcome.report.tight_volumes() {
        warnings.push(format!(
            "tight disk space on '{}': estimated output ~{} (worst-case up to {}), available {}",
            vol.volume.mount_point,
            format_bytes(vol.estimated.expected_bytes),
            format_bytes(vol.estimated.max_bytes),
            format_bytes(vol.volume.available_bytes),
        ));
    }

    if warnings.is_empty() {
        DiskSpaceGateAction::Proceed
    } else {
        DiskSpaceGateAction::Warn(warnings)
    }
}

pub(super) fn format_dry_run_size_estimate(
    plan: &BatchPlan,
    disk_report: Option<&DiskSpaceReport>,
) -> Option<String> {
    let est = estimate_batch_size(&plan.jobs);
    if est.active_jobs == 0 {
        return None;
    }

    let mut line = format!(
        "Estimated output: {}",
        format_estimated_range(
            est.total.min_bytes,
            est.total.expected_bytes,
            est.total.max_bytes,
        )
    );
    if est.fallback_jobs > 0 {
        line.push_str(&format!(
            " [approximate: {} file(s) missing duration]",
            est.fallback_jobs
        ));
    }

    if let Some(report) = disk_report {
        match report.volumes.as_slice() {
            [] => {}
            [single] => {
                line.push_str(&format!(
                    ", available: {} on {}",
                    format_bytes(single.volume.available_bytes),
                    single.volume.mount_point
                ));
            }
            many => {
                let parts: Vec<String> = many
                    .iter()
                    .map(|v| {
                        format!(
                            "{}: {} free",
                            v.volume.mount_point,
                            format_bytes(v.volume.available_bytes)
                        )
                    })
                    .collect();
                line.push_str(&format!(" ({})", parts.join("; ")));
            }
        }
    }

    line.push('\n');
    Some(line)
}

pub(super) fn format_skip_hint(counts: SkipBreakdown, reported_skipped: usize) -> Option<String> {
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
