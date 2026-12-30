use std::env;
use std::io::IsTerminal;
use std::num::NonZeroUsize;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ffbach_core::IoEndpoint;
use ffbach_engine::{
    AudioProber, AuditDebugLog, AuditDebugSink, AuditHooks, AuditOptions, AuditProgress,
    CapabilityError, DiscoveryOptions, EngineError, FfmpegCapabilityCache, InfoOptions,
    LocalAudioProber, ProcessSupervisor, RenameRetryConfig, ShutdownController,
    audit_endpoints_with_hooks, discover_inputs_with_report, inspect_endpoints, write_bytes_atomic,
};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use tokio::sync::mpsc;

use crate::args::InfoArgs;
use crate::cmd::{
    INTERRUPTED_EXIT_CODE, ResolveInputsError, absolutize_path, display_path,
    format_empty_discovery_message, format_ffmpeg_not_found_error, resolve_raw_inputs,
};
use crate::info::{
    InfoFilter, InfoOutputFormat, render_audit_report, render_info_report, resolve_info_format,
};
use crate::telemetry::format_eta;
use crate::ui::{clean_engine_error, should_use_color};
pub(crate) async fn run_info(args: InfoArgs) -> ExitCode {
    let cwd = env::current_dir().ok();
    let shutdown = ShutdownController::new();
    let _signal_guard = shutdown.spawn_signal_listener();

    let format = resolve_info_format(&args);
    let filter = InfoFilter::from_args(&args);

    let (raw_inputs, default_to_cwd_if_empty) =
        match resolve_raw_inputs(args.inputs.clone(), &shutdown).await {
            Ok(res) => res,
            Err(ResolveInputsError::Cancelled) => {
                eprintln!("Interrupted: inspection cancelled.");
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

    if shutdown.is_cancelled() {
        eprintln!("Interrupted: inspection cancelled.");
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
    let (progress_tx, progress_bar, progress_handle) = if show_progress {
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
        let pb_for_debug = pb.clone();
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
        (Some(tx), Some(pb_for_debug), Some(handle))
    } else {
        (None, None, None)
    };

    let debug_sink: Option<AuditDebugSink> = args.debug.then(|| {
        let cwd_for_debug = cwd.map(Path::to_path_buf);
        Arc::new(move |entry: AuditDebugLog| {
            let label = entry
                .endpoint
                .as_local_path()
                .map(|path| display_path(path, cwd_for_debug.as_deref()))
                .unwrap_or_else(|| format!("{:?}", entry.endpoint));
            let line = format!("[debug][{label}] {}", entry.message);
            if let Some(pb) = &progress_bar {
                pb.println(line);
            } else {
                eprintln!("{line}");
            }
        }) as AuditDebugSink
    });

    let report = audit_endpoints_with_hooks(
        prober,
        cap_lookup.fingerprint.absolute_path,
        endpoints,
        options,
        supervisor,
        shutdown.token(),
        AuditHooks {
            progress_tx,
            debug_sink,
        },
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

pub(super) fn audit_progress_template(use_color: bool) -> &'static str {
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

pub(super) fn format_audit_progress_message(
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
