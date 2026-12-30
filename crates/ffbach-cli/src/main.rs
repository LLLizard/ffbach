//! Thin CLI shell for `ffbach`.
//!
//! All DSP logic and business rules live in `ffbach-core`; orchestration, probing, discovery,
//! capability caching, and process lifecycle live in `ffbach-engine`.

#![forbid(unsafe_code)]

mod args;
mod cmd;
mod info;
mod telemetry;
mod ui;

use std::process::ExitCode;

use clap::{CommandFactory, Parser};

use crate::args::{Cli, Commands};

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
        None => cmd::convert::run_convert(cli.convert).await,
        Some(Commands::Convert(args)) => cmd::convert::run_convert(args).await,
        Some(Commands::Info(args)) => cmd::info::run_info(args).await,
        Some(Commands::Presets(args)) => cmd::presets::run_presets(args).await,
        Some(Commands::Doctor) => cmd::doctor::run_doctor_cmd().await,
        Some(Commands::Completions(args)) => cmd::run_completions(args),
    }
}
