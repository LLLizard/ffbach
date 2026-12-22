//! Cross-platform workspace verification and maintenance runner for `ffbach`.
//!
//! Invoked via `cargo xtask <command> [options]` (configured in `.cargo/config.toml`).
//! Uses pure `std` with zero external crate dependencies for sub-second cold builds.

#![forbid(unsafe_code)]

use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::Instant;

const USAGE: &str = "\
ffbach workspace task runner

Usage:
  cargo xtask check [OPTIONS]
  cargo xtask security [--agent]
  cargo xtask clean-fixtures

Commands:
  check           Run formatting, Clippy, and tests (auto-detects cargo-nextest)
  security        Run cargo-deny and cargo-audit security/license checks
  clean-fixtures  Remove cached synthetic E2E fixtures under target/ffbach-test-fixtures

Check options:
  --fast          Format, Clippy, and pure offline unit/proptest suite (no FFmpeg required)
  --full          Include #[ignore] stress/tuning tests, doc-tests, and cargo doc (-D warnings)
  --ci            CI mode (implies --full, nextest --profile ci, GitHub Actions log groups)
  --agent         Compact output (prints full command output only on failure)
  --security      Also run cargo-deny and cargo-audit after tests
  --no-nextest    Force standard `cargo test` even when `cargo-nextest` is installed
  -h, --help      Show this help message
";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CheckMode {
    Fast,
    Standard,
    Full,
    Ci,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CheckOptions {
    mode: CheckMode,
    agent: bool,
    security: bool,
    no_nextest: bool,
}

impl Default for CheckOptions {
    fn default() -> Self {
        Self {
            mode: CheckMode::Standard,
            agent: false,
            security: false,
            no_nextest: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TaskCommand {
    Help,
    Check(CheckOptions),
    Security { agent: bool },
    CleanFixtures,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Step {
    label: String,
    program: OsString,
    args: Vec<String>,
    env: Vec<(String, String)>,
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let command = match parse_args(&raw_args) {
        Ok(cmd) => cmd,
        Err(msg) => {
            eprintln!("[FAIL] {msg}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };

    let workspace_root = workspace_root();

    match command {
        TaskCommand::Help => {
            print!("{USAGE}");
            ExitCode::SUCCESS
        }
        TaskCommand::CleanFixtures => run_clean_fixtures(&workspace_root),
        TaskCommand::Security { agent } => run_security(&workspace_root, agent),
        TaskCommand::Check(opts) => run_check(&workspace_root, &opts),
    }
}

fn parse_args(args: &[String]) -> Result<TaskCommand, String> {
    let Some(first) = args.first().map(String::as_str) else {
        return Ok(TaskCommand::Help);
    };

    match first {
        "-h" | "--help" | "help" => Ok(TaskCommand::Help),
        "clean-fixtures" => {
            if let Some(extra) = args.get(1) {
                if extra == "-h" || extra == "--help" {
                    return Ok(TaskCommand::Help);
                }
                return Err(format!("unknown argument for clean-fixtures: {extra}"));
            }
            Ok(TaskCommand::CleanFixtures)
        }
        "security" => {
            let mut agent = false;
            for arg in &args[1..] {
                match arg.as_str() {
                    "--agent" | "-a" => agent = true,
                    "-h" | "--help" => return Ok(TaskCommand::Help),
                    other => return Err(format!("unknown argument for security: {other}")),
                }
            }
            Ok(TaskCommand::Security { agent })
        }
        "check" => parse_check_args(&args[1..]),
        other => Err(format!("unknown command: {other}")),
    }
}

fn parse_check_args(args: &[String]) -> Result<TaskCommand, String> {
    let mut opts = CheckOptions::default();
    let mut saw_fast = false;
    let mut saw_full = false;
    let mut saw_ci = false;

    for arg in args {
        match arg.as_str() {
            "--fast" => saw_fast = true,
            "--full" | "-f" => saw_full = true,
            "--ci" => saw_ci = true,
            "--agent" | "-a" => opts.agent = true,
            "--security" => opts.security = true,
            "--no-nextest" => opts.no_nextest = true,
            "-h" | "--help" => return Ok(TaskCommand::Help),
            other => return Err(format!("unknown argument for check: {other}")),
        }
    }

    if saw_fast && (saw_full || saw_ci) {
        return Err("--fast cannot be combined with --full or --ci".to_string());
    }

    opts.mode = if saw_ci {
        CheckMode::Ci
    } else if saw_full {
        CheckMode::Full
    } else if saw_fast {
        CheckMode::Fast
    } else {
        CheckMode::Standard
    };

    Ok(TaskCommand::Check(opts))
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask crate must live under workspace root")
        .to_path_buf()
}

fn cargo_bin() -> OsString {
    env::var_os("CARGO").unwrap_or_else(|| OsString::from("cargo"))
}

fn tool_succeeds(program: impl AsRef<std::ffi::OsStr>, args: &[&str]) -> bool {
    Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

fn fixture_cache_dir(workspace_root: &Path) -> PathBuf {
    if let Some(override_dir) = env::var_os("FFBACH_TEST_FIXTURE_DIR")
        && !override_dir.is_empty()
    {
        return PathBuf::from(override_dir);
    }
    if let Some(target_dir) = env::var_os("CARGO_TARGET_DIR")
        && !target_dir.is_empty()
    {
        return PathBuf::from(target_dir).join("ffbach-test-fixtures");
    }
    workspace_root.join("target").join("ffbach-test-fixtures")
}

fn run_clean_fixtures(workspace_root: &Path) -> ExitCode {
    let dir = fixture_cache_dir(workspace_root);
    if !dir.exists() {
        println!("[OK] No cached fixtures found at {}", dir.display());
        return ExitCode::SUCCESS;
    }
    match fs::remove_dir_all(&dir) {
        Ok(()) => {
            println!("[OK] Removed fixture cache {}", dir.display());
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("[FAIL] Failed to remove {}: {err}", dir.display());
            ExitCode::FAILURE
        }
    }
}

fn build_security_steps(cargo: &OsString) -> Vec<Step> {
    vec![
        Step {
            label: "cargo deny --all-features check".to_string(),
            program: cargo.clone(),
            args: vec![
                "deny".to_string(),
                "--all-features".to_string(),
                "check".to_string(),
            ],
            env: Vec::new(),
        },
        Step {
            label: "cargo audit".to_string(),
            program: cargo.clone(),
            args: vec!["audit".to_string()],
            env: Vec::new(),
        },
    ]
}

fn rustdoc_warnings_env(existing: Option<&str>) -> String {
    match existing.map(str::trim).filter(|s| !s.is_empty()) {
        Some(prev) => format!("{prev} -D warnings"),
        None => "-D warnings".to_string(),
    }
}

fn build_check_steps(
    cargo: &OsString,
    opts: &CheckOptions,
    has_nextest: bool,
    existing_rustdocflags: Option<&str>,
) -> Vec<Step> {
    let mut steps = Vec::new();
    let use_nextest = has_nextest && !opts.no_nextest && opts.mode != CheckMode::Fast;

    // 1. Formatting
    steps.push(Step {
        label: "cargo fmt --all -- --check".to_string(),
        program: cargo.clone(),
        args: vec![
            "fmt".to_string(),
            "--all".to_string(),
            "--".to_string(),
            "--check".to_string(),
        ],
        env: Vec::new(),
    });

    // 2. Clippy across all targets & features (-D warnings)
    let mut clippy_args = vec![
        "clippy".to_string(),
        "--workspace".to_string(),
        "--all-targets".to_string(),
        "--all-features".to_string(),
    ];
    if opts.agent {
        clippy_args.push("--quiet".to_string());
        clippy_args.push("--message-format=short".to_string());
    }
    clippy_args.extend(["--".to_string(), "-D".to_string(), "warnings".to_string()]);
    steps.push(Step {
        label: format!("cargo {}", clippy_args.join(" ")),
        program: cargo.clone(),
        args: clippy_args,
        env: Vec::new(),
    });

    // 3. Tests
    // Exclude `xtask` from workspace-wide test invocations to avoid relinking the running
    // `target/debug/xtask.exe` binary on Windows, then test `xtask` unit tests explicitly.
    match opts.mode {
        CheckMode::Fast => {
            let mut unit_args = vec![
                "test".to_string(),
                "--workspace".to_string(),
                "--exclude".to_string(),
                "xtask".to_string(),
                "--lib".to_string(),
                "--bins".to_string(),
            ];
            if opts.agent {
                unit_args.push("--quiet".to_string());
            }
            steps.push(Step {
                label: format!("cargo {} (pure offline unit tests)", unit_args.join(" ")),
                program: cargo.clone(),
                args: unit_args,
                env: Vec::new(),
            });

            let mut prop_args = vec![
                "test".to_string(),
                "-p".to_string(),
                "ffbach-core".to_string(),
                "--test".to_string(),
                "probe_proptest".to_string(),
            ];
            if opts.agent {
                prop_args.push("--quiet".to_string());
            }
            steps.push(Step {
                label: format!("cargo {}", prop_args.join(" ")),
                program: cargo.clone(),
                args: prop_args,
                env: Vec::new(),
            });

            let mut xtask_args = vec![
                "test".to_string(),
                "-p".to_string(),
                "xtask".to_string(),
                "--bin".to_string(),
                "xtask".to_string(),
            ];
            if opts.agent {
                xtask_args.push("--quiet".to_string());
            }
            steps.push(Step {
                label: format!("cargo {}", xtask_args.join(" ")),
                program: cargo.clone(),
                args: xtask_args,
                env: Vec::new(),
            });
        }
        CheckMode::Standard | CheckMode::Full | CheckMode::Ci => {
            let include_ignored = matches!(opts.mode, CheckMode::Full | CheckMode::Ci);

            if use_nextest {
                let mut nextest_args = vec![
                    "nextest".to_string(),
                    "run".to_string(),
                    "--workspace".to_string(),
                    "--exclude".to_string(),
                    "xtask".to_string(),
                    "--all-targets".to_string(),
                ];
                if opts.mode == CheckMode::Ci {
                    nextest_args.extend(["--profile".to_string(), "ci".to_string()]);
                }
                if include_ignored {
                    nextest_args.extend(["--run-ignored".to_string(), "all".to_string()]);
                }
                if opts.agent {
                    nextest_args.extend([
                        "--status-level".to_string(),
                        "fail".to_string(),
                        "--final-status-level".to_string(),
                        "fail".to_string(),
                    ]);
                }
                steps.push(Step {
                    label: format!("cargo {}", nextest_args.join(" ")),
                    program: cargo.clone(),
                    args: nextest_args,
                    env: Vec::new(),
                });
            } else {
                let mut test_args = vec![
                    "test".to_string(),
                    "--workspace".to_string(),
                    "--exclude".to_string(),
                    "xtask".to_string(),
                    "--all-targets".to_string(),
                ];
                if opts.agent {
                    test_args.push("--quiet".to_string());
                }
                if include_ignored {
                    test_args.extend(["--".to_string(), "--include-ignored".to_string()]);
                }
                steps.push(Step {
                    label: format!("cargo {}", test_args.join(" ")),
                    program: cargo.clone(),
                    args: test_args,
                    env: Vec::new(),
                });
            }

            let mut xtask_args = vec![
                "test".to_string(),
                "-p".to_string(),
                "xtask".to_string(),
                "--bin".to_string(),
                "xtask".to_string(),
            ];
            if opts.agent {
                xtask_args.push("--quiet".to_string());
            }
            steps.push(Step {
                label: format!("cargo {}", xtask_args.join(" ")),
                program: cargo.clone(),
                args: xtask_args,
                env: Vec::new(),
            });

            if include_ignored {
                let mut doc_test_args = vec![
                    "test".to_string(),
                    "--workspace".to_string(),
                    "--exclude".to_string(),
                    "xtask".to_string(),
                    "--doc".to_string(),
                ];
                if opts.agent {
                    doc_test_args.push("--quiet".to_string());
                }
                steps.push(Step {
                    label: format!("cargo {}", doc_test_args.join(" ")),
                    program: cargo.clone(),
                    args: doc_test_args,
                    env: Vec::new(),
                });

                let mut doc_args = vec![
                    "doc".to_string(),
                    "--workspace".to_string(),
                    "--no-deps".to_string(),
                ];
                if opts.agent {
                    doc_args.push("--quiet".to_string());
                }
                steps.push(Step {
                    label: format!("cargo {} (RUSTDOCFLAGS=-D warnings)", doc_args.join(" ")),
                    program: cargo.clone(),
                    args: doc_args,
                    env: vec![(
                        "RUSTDOCFLAGS".to_string(),
                        rustdoc_warnings_env(existing_rustdocflags),
                    )],
                });
            }
        }
    }

    if opts.security {
        steps.extend(build_security_steps(cargo));
    }

    steps
}

fn check_security_tools(cargo: &OsString) -> Result<(), String> {
    if !tool_succeeds(cargo, &["deny", "--version"]) {
        return Err(
            "cargo-deny not found. Install it with `cargo install --locked cargo-deny`."
                .to_string(),
        );
    }
    if !tool_succeeds(cargo, &["audit", "--version"]) {
        return Err(
            "cargo-audit not found. Install it with `cargo install --locked cargo-audit`."
                .to_string(),
        );
    }
    Ok(())
}

fn run_security(workspace_root: &Path, agent: bool) -> ExitCode {
    let cargo = cargo_bin();
    if let Err(msg) = check_security_tools(&cargo) {
        eprintln!("[FAIL] {msg}");
        return ExitCode::FAILURE;
    }
    let steps = build_security_steps(&cargo);
    execute_steps(workspace_root, &steps, agent)
}

fn run_check(workspace_root: &Path, opts: &CheckOptions) -> ExitCode {
    let cargo = cargo_bin();

    if opts.mode != CheckMode::Fast {
        for tool in ["ffmpeg", "ffprobe"] {
            if !tool_succeeds(tool, &["-version"]) {
                eprintln!(
                    "[FAIL] {tool} not found in PATH. Install FFmpeg (with ffprobe) or run `cargo xtask check --fast` for offline unit checks."
                );
                return ExitCode::FAILURE;
            }
        }
    }

    if opts.security
        && let Err(msg) = check_security_tools(&cargo)
    {
        eprintln!("[FAIL] {msg}");
        return ExitCode::FAILURE;
    }

    let has_nextest = !opts.no_nextest
        && opts.mode != CheckMode::Fast
        && tool_succeeds(&cargo, &["nextest", "--version"]);
    let existing_rustdocflags = env::var("RUSTDOCFLAGS").ok();
    let steps = build_check_steps(&cargo, opts, has_nextest, existing_rustdocflags.as_deref());

    execute_steps(workspace_root, &steps, opts.agent)
}

fn execute_steps(workspace_root: &Path, steps: &[Step], agent: bool) -> ExitCode {
    let github_actions = !agent && env::var("GITHUB_ACTIONS").is_ok_and(|v| v == "true");
    let total_start = Instant::now();

    for step in steps {
        let step_start = Instant::now();
        let mut cmd = Command::new(&step.program);
        cmd.current_dir(workspace_root).args(&step.args);
        for (key, val) in &step.env {
            cmd.env(key, val);
        }

        if agent {
            match cmd.output() {
                Ok(output) if output.status.success() => {
                    println!(
                        "[OK] {} ({:.2}s)",
                        step.label,
                        step_start.elapsed().as_secs_f64()
                    );
                }
                Ok(output) => {
                    let code = output.status.code().unwrap_or(1);
                    println!("[FAIL] {} (exit code: {code})", step.label);
                    let _ = io::stdout().write_all(&output.stdout);
                    let _ = io::stdout().write_all(&output.stderr);
                    return ExitCode::from(u8::try_from(code.clamp(1, 255)).unwrap_or(1));
                }
                Err(err) => {
                    println!("[FAIL] {} (spawn error: {err})", step.label);
                    return ExitCode::FAILURE;
                }
            }
        } else {
            if github_actions {
                println!("::group::{}", step.label);
            } else {
                println!("\n==> {}", step.label);
            }
            let _ = io::stdout().flush();
            let status_res = cmd.status();
            if github_actions {
                println!("::endgroup::");
            }
            match status_res {
                Ok(status) if status.success() => {
                    println!(
                        "[OK] {} ({:.2}s)",
                        step.label,
                        step_start.elapsed().as_secs_f64()
                    );
                }
                Ok(status) => {
                    let code = status.code().unwrap_or(1);
                    eprintln!("[FAIL] {} (exit code: {code})", step.label);
                    return ExitCode::from(u8::try_from(code.clamp(1, 255)).unwrap_or(1));
                }
                Err(err) => {
                    eprintln!("[FAIL] {} (spawn error: {err})", step.label);
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    let elapsed = total_start.elapsed().as_secs_f64();
    if agent {
        println!("[PASS] ({elapsed:.2}s)");
    } else {
        println!("\n[PASS] All checks passed in {elapsed:.2}s.");
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn cli_parsing_and_step_plan_invariants() {
        assert_eq!(parse_args(&[]).unwrap(), TaskCommand::Help);
        assert_eq!(parse_args(&s(&["--help"])).unwrap(), TaskCommand::Help);
        assert_eq!(
            parse_args(&s(&["clean-fixtures"])).unwrap(),
            TaskCommand::CleanFixtures
        );
        assert_eq!(
            parse_args(&s(&["security", "--agent"])).unwrap(),
            TaskCommand::Security { agent: true }
        );

        // Conflicting check modes must fail fast.
        assert!(parse_args(&s(&["check", "--fast", "--full"])).is_err());
        assert!(parse_args(&s(&["check", "--fast", "--ci"])).is_err());
        assert!(parse_args(&s(&["unknown"])).is_err());

        let cargo = OsString::from("cargo");

        // Fast mode: fmt + clippy + pure unit + proptest + xtask unit (no nextest, no doc).
        let TaskCommand::Check(fast_opts) =
            parse_args(&s(&["check", "--fast", "--agent"])).unwrap()
        else {
            panic!("expected Check");
        };
        let fast_steps = build_check_steps(&cargo, &fast_opts, true, None);
        assert_eq!(fast_steps.len(), 5);
        assert!(fast_steps[0].args.starts_with(&s(&["fmt", "--all"])));
        assert!(
            fast_steps[1]
                .args
                .contains(&"--message-format=short".to_string())
        );
        assert!(fast_steps[2].args.contains(&"--lib".to_string()));
        assert!(fast_steps[2].args.contains(&"--bins".to_string()));
        assert!(fast_steps[3].args.contains(&"probe_proptest".to_string()));
        assert!(fast_steps[4].args.contains(&"xtask".to_string()));

        // CI mode with nextest: fmt + clippy + nextest(--profile ci --run-ignored all) + xtask unit + doc-tests + cargo doc.
        let TaskCommand::Check(ci_opts) = parse_args(&s(&["check", "--ci"])).unwrap() else {
            panic!("expected Check");
        };
        let ci_steps = build_check_steps(&cargo, &ci_opts, true, Some("--cfg docsrs"));
        assert_eq!(ci_steps.len(), 6);
        assert!(ci_steps[2].args.starts_with(&s(&["nextest", "run"])));
        assert!(ci_steps[2].args.contains(&"ci".to_string()));
        assert!(ci_steps[2].args.contains(&"--run-ignored".to_string()));
        assert!(ci_steps[4].args.contains(&"--doc".to_string()));
        assert_eq!(
            ci_steps[5].env,
            vec![(
                "RUSTDOCFLAGS".to_string(),
                "--cfg docsrs -D warnings".to_string()
            )]
        );

        // Full mode with --no-nextest + --security falls back to cargo test and appends deny/audit.
        let TaskCommand::Check(full_opts) =
            parse_args(&s(&["check", "--full", "--no-nextest", "--security"])).unwrap()
        else {
            panic!("expected Check");
        };
        let full_steps = build_check_steps(&cargo, &full_opts, true, None);
        assert_eq!(full_steps.len(), 8);
        assert!(full_steps[2].args.starts_with(&s(&["test", "--workspace"])));
        assert!(
            full_steps[2]
                .args
                .contains(&"--include-ignored".to_string())
        );
        assert!(
            full_steps[6]
                .args
                .starts_with(&s(&["deny", "--all-features", "check"]))
        );
        assert!(full_steps[7].args.starts_with(&s(&["audit"])));
    }
}
