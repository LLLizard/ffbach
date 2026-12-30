# Contributing to `ffbach`

Thank you for your interest in contributing to `ffbach`! This guide covers the development environment, architectural boundaries, test conventions, and pull request workflow.

## Supported Platforms & Prerequisites

`ffbach` targets **Windows** (`x86_64-pc-windows-msvc`) and **Linux** (`x86_64-unknown-linux-gnu`, `x86_64-unknown-linux-musl`, `aarch64-unknown-linux-gnu`, and `aarch64-unknown-linux-musl`). macOS is currently out of scope — please keep Linux and Windows compatibility first-class and avoid macOS-specific code or CI jobs.

### Required Tools
- **Rust toolchain:** `1.89+` (Edition 2024) with `rustfmt` and `clippy`.
- **FFmpeg & ffprobe:** Required in `PATH` for full end-to-end tests. Build with `--enable-libsoxr` to exercise adaptive high-quality resampling tests.

### Optional Recommended Tools
- **`cargo-nextest`:** Automatically detected and used by `cargo xtask check` with per-test timeouts and leak detection configured in `.config/nextest.toml`.
- **`cargo-deny`** and **`cargo-audit`:** Used by `cargo xtask security` and CI to verify licenses, bans, sources, and RustSec advisories.

## Architectural Boundaries

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full workspace overview. Keep these crate boundaries intact:

- **`ffbach-core`:** `#![forbid(unsafe_code)]`; pure, synchronous, offline domain logic. Never add CLI, terminal, async runtime, or subprocess dependencies, and never write to `stdout`/`stderr`. Native header parsers accept `impl Read + Seek` rather than `&Path`. Public boundary types are `Owned + Serde` (`'static + Clone + Send + Sync + Serialize + Deserialize`).
- **`ffbach-engine`:** Executes probing and conversion plans asynchronously with `tokio`. Isolate all blocking work (`walkdir`, `lofty`, filesystem operations) on `spawn_blocking`. Any OS-specific `unsafe` FFI requires a clear `// SAFETY:` comment explaining why invariants hold.
- **`ffbach` (`crates/ffbach-cli`):** `#![forbid(unsafe_code)]`; thin `clap` + UI shell. Do not place DSP rules or business logic in the CLI crate.
- **`ffbach-testkit`:** `publish = false`, `dev-dependencies` only.
- **Dependencies & lints:** Declare shared external dependencies in root `[workspace.dependencies]` and keep `[lints] workspace = true` in every crate. All new dependencies must be compatible with our dual `MIT OR Apache-2.0` license and pass `deny.toml`.

## Testing & Verification

Use the cross-platform `cargo xtask` runner for local checks:

```bash
# Fast offline loop: formatting, Clippy (-D warnings), pure unit tests & proptest (no FFmpeg needed)
cargo xtask check --fast

# Full workspace & E2E suite (auto-detects cargo-nextest; pass --no-nextest to force cargo test)
cargo xtask check

# Pre-PR full verification: adds #[ignore] stress/tuning tests, doc-tests, and cargo doc (-D warnings)
cargo xtask check --full

# Security & license audit (cargo-deny + cargo-audit)
cargo xtask security

# Clean cached synthetic E2E fixtures (target/ffbach-test-fixtures)
cargo xtask clean-fixtures
```

### Test Placement Rules
- **Pure unit tests (`crates/*/src/*.rs`):** Must remain strictly offline and spawn zero `ffmpeg`/`ffprobe` or OS subprocesses so `cargo xtask check --fast` stays sub-second.
- **FFmpeg & subprocess E2E tests:** Add new cases as modules inside the existing consolidated E2E binaries rather than creating new `tests/*_e2e.rs` files:
  - `crates/ffbach-engine/tests/e2e/`
  - `crates/ffbach-cli/tests/cli_e2e/`
  - `crates/ffbach-testkit/tests/e2e/`
- **Fixtures:** Reuse `ffbach-testkit`'s on-disk cached fixtures (`shared_e2e_suite()`, `shared_long_wav()`). Treat shared fixtures as strictly read-only — copy them into a `TempDir` before destructive (`--in-place`, `--delete-source`) tests.
- **DSP & codec changes:** Verify real output stream parameters via `ffprobe` and confirm zero trailing `auto_aresample` between the final `aresample` stage and `format_out` using `ffbach-testkit` verbose filtergraph helpers.

## Pull Request Guidelines

1. Fork the repository and create a focused branch from `main`.
2. Keep changes scoped and well-tested; avoid unrelated refactors.
3. Do not silence warnings with gratuitous `#[allow(...)]` attributes or disable existing tests to make checks pass.
4. Run `cargo xtask check --full` (and `cargo xtask security` if you modified dependencies) before opening a pull request.
5. Fill out `.github/PULL_REQUEST_TEMPLATE.md` clearly describing the motivation, changes, and verification performed.

## License

By contributing to `ffbach`, you agree that your contributions will be dual-licensed under the [MIT License](LICENSE-MIT) and the [Apache License, Version 2.0](LICENSE-APACHE).
