//! `--release` empirical tuning binary for validating `--jobs` and Tail Optimization defaults
//! on reproducible synthetic datasets.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, ValueEnum};
use ffbach_testkit::tuning::{
    TuningScenario, TuningSuiteConfig, format_tuning_report, run_tuning_suite,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ScenarioArg {
    All,
    Cpu,
    Tail,
    Io,
}

#[derive(Debug, Parser)]
#[command(
    name = "ffbach-tune",
    about = "Empirical --release benchmark harness for ffbach --jobs and Tail Optimization"
)]
struct Args {
    /// Scenario subset to execute.
    #[arg(long, value_enum, default_value_t = ScenarioArg::All)]
    scenario: ScenarioArg,

    /// Use fast 0.5s synthetic fixtures and 1 run per configuration for quick smoke checks.
    #[arg(long)]
    quick: bool,

    /// Timed repetitions per configuration point (median wall time is reported).
    #[arg(long)]
    runs: Option<usize>,

    /// Copies per sub-profile for the mixed CPU/DSP batch.
    #[arg(long)]
    copies: Option<usize>,

    /// Duration in seconds per Hi-Res file in the tail scenario.
    #[arg(long)]
    tail_secs: Option<f64>,

    /// Duration in seconds per WAV file in the local I/O scenario.
    #[arg(long)]
    io_secs: Option<f64>,

    /// Optional JSON output path for the complete tuning report.
    #[arg(long)]
    json: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> ExitCode {
    let args = Args::parse();
    let mut cfg = if args.quick {
        TuningSuiteConfig::quick()
    } else {
        TuningSuiteConfig::default()
    };

    cfg.scenarios = match args.scenario {
        ScenarioArg::All => vec![
            TuningScenario::CpuFlac48k,
            TuningScenario::TailHiresFlac,
            TuningScenario::IoWavPcm,
        ],
        ScenarioArg::Cpu => vec![TuningScenario::CpuFlac48k],
        ScenarioArg::Tail => vec![TuningScenario::TailHiresFlac],
        ScenarioArg::Io => vec![TuningScenario::IoWavPcm],
    };

    if let Some(runs) = args.runs {
        cfg.runs = runs.max(1);
    }
    if let Some(copies) = args.copies {
        cfg.cpu_batch.copies_per_profile = copies.max(1);
    }
    if let Some(tail_secs) = args.tail_secs {
        cfg.tail_duration_secs = tail_secs.max(0.5);
    }
    if let Some(io_secs) = args.io_secs {
        cfg.io_duration_secs = io_secs.max(0.5);
    }

    match run_tuning_suite(&cfg).await {
        Ok(report) => {
            print!("{}", format_tuning_report(&report));
            if let Some(json_path) = args.json {
                match serde_json::to_string_pretty(&report) {
                    Ok(payload) => {
                        if let Err(err) = fs::write(&json_path, payload) {
                            eprintln!(
                                "error writing JSON report to {}: {err}",
                                json_path.display()
                            );
                            return ExitCode::FAILURE;
                        }
                    }
                    Err(err) => {
                        eprintln!("error serializing JSON report: {err}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            let any_failed = report.measurements.iter().any(|m| m.failed > 0);
            if any_failed {
                eprintln!("error: one or more benchmark jobs failed");
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
