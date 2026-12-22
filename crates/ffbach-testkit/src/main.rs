//! CLI entry point for generating reproducible synthetic `ffbach` fixture datasets on disk.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, ValueEnum};
use ffbach_testkit::{TuningBatchConfig, generate_e2e_suite, generate_mixed_batch};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Profile {
    /// Short 1-second clips covering every format, bit depth, cover art, and container edge case.
    E2e,
    /// Mixed batch (WAV 16b/32f, Hi-Res 96k/24b WAV/FLAC, ALAC/MP3 with covers) for tuning.
    Tuning,
}

#[derive(Debug, Parser)]
#[command(
    name = "ffbach-gen-fixtures",
    about = "Generate reproducible synthetic audio fixtures for ffbach E2E tests and tuning"
)]
struct Args {
    /// Fixture profile to generate.
    #[arg(long, value_enum, default_value_t = Profile::E2e)]
    profile: Profile,

    /// Destination directory where fixtures will be written.
    #[arg(long, default_value = "target/fixtures")]
    out: PathBuf,

    /// Copies per sub-profile when `--profile tuning` is selected.
    #[arg(long, default_value_t = 2)]
    copies: usize,
}

fn main() -> ExitCode {
    let args = Args::parse();
    let res = match args.profile {
        Profile::E2e => generate_e2e_suite(&args.out).map(|_| 10usize),
        Profile::Tuning => {
            let cfg = TuningBatchConfig {
                copies_per_profile: args.copies,
                ..TuningBatchConfig::default()
            };
            generate_mixed_batch(&args.out, &cfg).map(|files| files.len())
        }
    };

    match res {
        Ok(count) => {
            println!("Generated {count} fixture files in {}", args.out.display());
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
