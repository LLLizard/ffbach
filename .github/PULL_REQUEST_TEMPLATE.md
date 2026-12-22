## Summary

<!-- Briefly describe what this PR changes and why. -->

Closes #<!-- issue number, if applicable -->

## Type of Change

- [ ] Bug fix
- [ ] New feature
- [ ] DSP / Codec change
- [ ] Performance / Refactor
- [ ] Documentation / CI / Tooling

## Verification Checklist

- [ ] `cargo xtask check --full` passes locally (formatting, Clippy `-D warnings`, unit/E2E/`#[ignore]` tests, doc-tests, `cargo doc -D warnings`)
- [ ] `cargo xtask security` passes (required if `Cargo.toml` / `Cargo.lock` changed)
- [ ] Crate boundaries preserved (`ffbach-core` remains pure/offline with `#![forbid(unsafe_code)]`; blocking I/O in `ffbach-engine` stays on `spawn_blocking`; `ffbach` in `crates/ffbach-cli` remains a thin shell)
- [ ] Pure unit tests in `src/*.rs` remain FFmpeg-free and offline; new FFmpeg/subprocess tests are placed in the consolidated E2E binaries
- [ ] For DSP/codec changes: verified real output stream parameters via `ffprobe` and confirmed zero trailing `auto_aresample`
- [ ] Updated documentation (`ARCHITECTURE.md`, `CHANGELOG.md`, or `README.md`) if user-facing behavior or structure changed
