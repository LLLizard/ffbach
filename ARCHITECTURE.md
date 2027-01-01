# Architecture

`ffbach` is organized as a Rust workspace with strict separation between pure domain logic, asynchronous execution, and the CLI shell.

## High-Level Data Flow

```mermaid
flowchart LR
    CLI["ffbach (crates/ffbach-cli)<br/>(clap, indicatif TUI, export)"]
    ENG["ffbach-engine<br/>(tokio dispatcher, AudioProber, AudioEngine,<br/>FFmpeg/ffprobe, atomic I/O, lifecycle)"]
    CORE["ffbach-core<br/>(pure Read+Seek probing, DSP & stream-copy planner,<br/>presets, deep-audit parser, Advisor)"]

    CLI -->|"JobConfig + IoEndpoint"| ENG
    ENG <-->|"Read+Seek / AudioProbe / BatchPlan"| CORE
    ENG -->|"BatchEvent / BatchSummary / Reports"| CLI
```

## Workspace Layout

```text
ffbach/
├── .cargo/config.toml         # Registers the `cargo xtask` alias
├── .config/nextest.toml       # Per-test timeouts and leak detection for cargo-nextest
├── .github/workflows/         # Cross-platform CI (Linux/Windows) and binary Release pipelines
├── Cargo.toml                 # Workspace root (Edition 2024, MSRV 1.89, MIT OR Apache-2.0)
├── deny.toml                  # cargo-deny license, advisory, ban, and source policy
├── crates/
│   ├── ffbach-core/           # Pure domain contracts, header parsers, DSP planner, presets, Advisor
│   ├── ffbach-engine/         # Async execution engine, FFmpeg/ffprobe orchestration, atomic I/O
│   ├── ffbach-cli/            # Package `ffbach`: thin CLI binary (`convert`, `info`, `presets`, `doctor`, `completions`)
│   └── ffbach-testkit/        # [publish = false] Synthetic lavfi fixtures, E2E helpers, tuning harness
└── xtask/                     # [publish = false] Pure-std cross-platform verification runner
```

## Crate Boundaries

| Crate | Responsibilities | Strict Constraints |
|---|---|---|
| `ffbach-core` | Boundary contracts (`Owned + Serde`), native header probing (`lofty`, RIFF `fmt `, MP4 `moov`/`mdat`/`hdlr`), pure `ffprobe` JSON parsing, DSP & stream-copy planning with structured `DecisionNote` explainability (`explain`), output size estimation & disk-space evaluation (`estimate`), versioned NDJSON event stream records (`events`), collision pre-flight, presets, deep-audit stderr parsing, and deterministic `Advisor` rules. | `#![forbid(unsafe_code)]`; zero CLI, UI, async runtime, or subprocess dependencies; never writes to `stdout`/`stderr`; native probing takes `impl Read + Seek` (never `&Path`). |
| `ffbach-engine` | Local input discovery, `AudioProber` (`spawn_blocking` native probe + cancellable `ffprobe` fallback), persistent FFmpeg capability cache, volume free-space probing (`disk`), LPT `tokio` dispatcher with Tail Optimization, `AudioEngine` (1-pass/2-pass `ffmpeg` execution, `-progress pipe:1` streaming), parallel `info`/`info --deep`, `doctor`, atomic I/O, and process supervision. | All blocking work (`walkdir`, `lofty`, filesystem ops) is isolated on `spawn_blocking`. `unsafe` is permitted only here for OS FFI (Win32 Job Object / volume free-space APIs) with mandatory `// SAFETY:` comments. |
| `ffbach` (`crates/ffbach-cli`) | `clap` argument parsing and flag-conflict validation, `indicatif` TTY progress UI (~10 FPS on `stderr`), linear non-TTY/`--quiet` output, live `--events jsonl` NDJSON streaming on `stdout`, `info`/`info --deep` table & `--json`/`--csv`/`--md` exporters, `presets` listing/scaffolding, `doctor` output, and `clap_complete` scripts. | `#![forbid(unsafe_code)]`; thin shell with zero DSP rules or business logic. |
| `ffbach-testkit` | Deterministic `lavfi` synthetic audio fixture generator (cached on disk under `target/ffbach-test-fixtures`), `ffprobe` and `ffmpeg -loglevel verbose` inspection helpers, and `--release` concurrency tuning harness. | `publish = false`; `dev-dependencies` only. |
| `xtask` | Cross-platform workspace task runner (`cargo xtask check`, `security`, `clean-fixtures`) that auto-detects `cargo-nextest`. | `publish = false`; `#![forbid(unsafe_code)]`; zero external dependencies. |

## Key DSP & Data-Safety Invariants

- **Single unified filtergraph:** Re-encodes assemble one deterministic filter chain with leading 64-bit float promotion (`aformat=sample_fmts=dblp`), optional stages (`highpass`, streaming `silenceremove`, 1-pass or 2-pass linear `loudnorm` with 192 kHz oversampling), adaptive `libsoxr` resampling, and a single trailing `aresample` (`osf`/`ochl`). E2E tests assert zero trailing `auto_aresample` between `aresample` and `format_out`.
- **Smart Auto Bit Depth & lossless fidelity:** Preserves source precision up to 24-bit raw samples for FLAC/ALAC/WAV, supports WAV `32f` with `-rf64 auto`, and guards FLAC Subset frame sizing under `loudnorm`.
- **Safe Stream Copy & cover art:** Fast-paths to filesystem copy or container remux when compatible (including a `1.05x` lossy bitrate tolerance and `mp4_faststart`), blocks stream copy on real video tracks, and selectively passes through `mjpeg`/`png` `attached_pic` streams on their exact stream index.
- **Atomic writes & pre-flight checks:** Pre-flight detects output path collisions (including case-insensitive conflicts), prevents path traversal in `-R` mode, and checks estimated output size (`EstimatedSize`) against destination volume free space (overridable via `--ignore-disk-space`). Every output writes to `.ffbach.<short_stem>.<pid>.<job_id>.tmp.<ext>`, validates non-empty output, and commits via atomic rename (with Windows micro-retry). Temporary `.ffbach.*.tmp.*` files are excluded from discovery.
- **Zero orphan processes:** Child `ffmpeg`/`ffprobe` processes are isolated via per-child Win32 Job Objects (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) on Windows and process groups (`SIGKILL`) on Linux. Release builds keep `panic = "unwind"` so `TempFileGuard` and `ChildTreeGuard` drop handlers always run.
- **LPT scheduling & Tail Optimization:** Jobs are ordered Longest-Processing-Time first, capped adaptively for CPU vs. I/O-bound workloads, and dynamically assign spare FFmpeg threads to straggling jobs near batch completion.

## Build & Test Guide

`ffbach` targets **Windows** and **Linux** (Rust `1.89+`, Edition 2024). Full E2E tests require `ffmpeg` and `ffprobe` in `PATH` (with `--enable-libsoxr`).

```bash
# Fast offline verification (fmt, clippy -D warnings, pure unit + proptest; no FFmpeg required)
cargo xtask check --fast

# Standard workspace + consolidated E2E suite (auto-detects cargo-nextest if installed)
cargo xtask check

# Full verification (adds #[ignore] stress/tuning tests, doc-tests, and cargo doc -D warnings)
cargo xtask check --full

# License & vulnerability audit (requires cargo-deny and cargo-audit)
cargo xtask security

# Clear cached synthetic E2E fixtures under target/ffbach-test-fixtures
cargo xtask clean-fixtures
```

Unit tests in `crates/*/src/*.rs` are kept strictly pure and offline; FFmpeg and subprocess E2E tests live in the consolidated test binaries (`crates/ffbach-engine/tests/e2e/`, `crates/ffbach-cli/tests/cli_e2e/`, and `crates/ffbach-testkit/tests/e2e/`).
