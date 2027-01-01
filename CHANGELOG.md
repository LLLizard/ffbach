# Changelog

All notable changes to `ffbach` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2027-01-01

### Added
- **Explainable planner (`--explain`):** prints structured, grouped rationales for automatic planner decisions (Stream Copy/remux vs. re-encode, Smart Auto Bit Depth, channel routing, `libsoxr` resampling, `triangular_hp` dithering, DSP stages, and cover art) on `stdout` for `--dry-run` and `stderr` during live runs, honoring `-q/--quiet`, `NO_COLOR`, and `CLICOLOR_FORCE`. Exposed in `ffbach-core` via `DecisionCategory`, `DecisionNote`, `PlannedJob::decision_notes`, and `explain::group_decision_notes`.
- **Pre-flight disk-space check & output size estimation:** estimates min/expected/max output size per job (`ffbach-core::estimate`) and queries destination OS volume free space (`GetDiskFreeSpaceExW` on Windows, `statvfs` on Unix via `ffbach-engine::disk`) before encoding begins — blocking when expected output exceeds available space, warning when worst-case headroom is tight, showing estimated output size in `--dry-run`, and supporting explicit override via `--ignore-disk-space`.
- **Live NDJSON event streaming (`--events jsonl`):** streams compact, line-flushed, ANSI-free NDJSON (`schema_version = 1`) for every `BatchEvent` and final `BatchSummary` on `stdout`, automatically disabling `indicatif` TUI bars and handling downstream `BrokenPipe` cleanly (conflicts with `--dry-run`). Exposed in `ffbach-core::events` (`EventRecord`, `EventPayload`, `EVENT_STREAM_SCHEMA_VERSION`).

## [0.1.1] - 2026-12-30

### Added
- Prebuilt Linux ARM64 release archives (`aarch64-unknown-linux-gnu` and static `aarch64-unknown-linux-musl`).
- `NO_COLOR` and `CLICOLOR_FORCE` support for terminal color control.
- `ffbach doctor` warnings when `flac`, `alac`, or `aac` encoders are missing.
- `ffbach info --deep --debug` now prints the invoked FFmpeg command and stderr (to `stderr`, keeping `stdout` clean).

### Changed
- Minimum Supported Rust Version (MSRV) is now `1.89`.

### Fixed
- Native probing accuracy for `WAVE_FORMAT_EXTENSIBLE` (24-in-32, 6.1), MPEG Layer 1/2/3, AIFF/AIFF-C, WavPack, and multichannel Opus layouts.
- Subprocess timeouts, cleanup, and bounded output capture during `ffprobe` fallback, capability probing, and `info --deep` audits.
- `Ctrl+C`/`SIGTERM` cancellation while reading `stdin` (`-`) inputs (exits cleanly with code `130`).
- `--dry-run` now respects `-q/--quiet`, and live per-file output is consistently routed to `stderr`.
- Explicit `-j/--jobs` limits are now respected by Tail Optimization thread budgeting.

## [0.1.0] - 2026-12-22

Initial public release of `ffbach`, a high-performance batch audio converter, inspector, and signal auditor written in Rust and powered by FFmpeg.

### Added

#### Conversion, Codecs & DSP
- Multi-format audio conversion targeting `wav`, `flac`, `alac`, `aac`/`m4a`, `mp3`, and `opus`.
- **Smart Auto Bit Depth** (`--bits auto|16|24|32f`): preserves lossless source bit depth up to 24-bit raw samples, supports 32-bit float WAV with automatic RF64 (`-rf64 auto`), and enforces format sample-rate and channel constraints.
- Flexible channel routing (`-c keep|mono|stereo|left|right|ch:<N>`, `-m/--mono`) with bit-exact `pan` extraction and layout-aware Opus channel mapping.
- Single unified FFmpeg filtergraph with leading 64-bit float promotion (`dblp`), adaptive `libsoxr` resampling, and a single trailing `aresample` stage verified to insert zero trailing `auto_aresample`.
- Optional DSP stages:
  - 2-pole Butterworth high-pass filter (`--highpass[=<HZ>]`, defaulting to `80` Hz; `require_equals` prevents swallowing positional filenames).
  - Streaming silence trimming (`--trim-silence`, `--silence-threshold`, `--silence-duration`).
  - EBU R128 loudness normalization in fast 1-pass (`--loudnorm`) and transparent 2-pass linear (`--loudnorm-linear`) modes with 192 kHz oversampling, `--lufs`/`--tp` targets, and silent-bypass / dynamic fallback handling.
- Flexible CLI quality parsing: `-b/--bitrate` accepts optional `k`/`kbps` suffixes (`128`, `128k`, `128kbps`) alongside kHz/Hz `-r/--rate` values.
- **Stream Copy & Remux fast-paths**: copies or remuxes already-compliant audio without re-encoding (including `1.05x` lossy bitrate tolerance, `mp4_faststart` detection, `--force-reencode` override, and real-video stream protection).
- Selective `attached_pic` cover art passthrough (`mjpeg`/`png` on exact stream index) with `--strip-cover` and `--keep-cover`.
- Built-in domain presets (`asr`/`whisper`, `voice`/`podcast`, `archive`, `portable`), negative override flags (`--no-highpass`, `--no-loudnorm`, `--no-trim-silence`, `--keep-cover`), custom user `presets.toml` support (`FFBACH_PRESETS_PATH` or OS config directory), and `ffbach presets [--init]` listing/scaffolding.

#### Parallel Engine, I/O Safety & Process Lifecycle
- Hybrid audio probing: fast native header scanning (`lofty` + RIFF `fmt ` + MP4 `moov`/`mdat`/`hdlr`) on `Read + Seek` with automatic `ffprobe` subprocess fallback.
- Persistent OS-cached FFmpeg capability probing (`libsoxr`, `loudnorm`, and encoder detection) with fail-fast pre-flight encoder capability checks, binary overrides (`FFBACH_FFMPEG_PATH` with automatic sibling `ffprobe` derivation and `FFBACH_FFPROBE_PATH`), and automatic invalidation on binary path, size, or timestamp changes.
- Longest-Processing-Time (LPT) async batch dispatcher (`tokio`) with adaptive CPU vs. local/network I/O concurrency caps and dynamic Tail Optimization thread budgeting.
- Pre-flight case-insensitive output collision detection and path-traversal protection for recursive (`-R`) directory replication with canonical `--out-dir` pruning.
- Atomic temporary writes (`.ffbach.<short_stem>.<pid>.<job_id>.tmp.<ext>`) with pre-commit output validation and Windows rename micro-retry.
- Conflict policies (`--on-conflict skip|overwrite|update`, `-y/--overwrite`, `-u/--update`), `--in-place`, `--delete-source`, and zero-write `-n/--dry-run` planning.
- Safe input discovery supporting literal paths with brackets before glob expansion, audio-only directory defaults (including `.m4b`, `.oga`, `.mka`) with opt-in `--include-video`, `-R`, newline-separated `stdin` (`-`), and actionable empty-scan hints.
- Clean `Ctrl+C` / `SIGTERM` cancellation with automatic `.tmp` cleanup and OS-level child process supervision (Win32 Job Object on Windows; process groups on Linux).

#### Inspection, Deep Signal Audit & CLI Experience
- `ffbach info`: parallel header inspection with modal-anomaly highlighting, `--anomalies-only`/`--summary` filters, `--include-video`, and `--json`, `--csv`, and `--md` exports (`stdout` or atomic `--out <FILE>` with format auto-inference).
- `ffbach info --deep`: single-pass FFmpeg signal audit with live elapsed/ETA progress measuring integrated loudness (`LUFS`), `LRA`, `True Peak`, digital clipping, DC offset, silence ratios, and stereo dual-mono correlation, paired with a deterministic non-binding `Advisor` engine emitting per-finding recommendations and a deduplicated combined flag summary.
- Interactive `indicatif` TTY progress UI (~10 FPS on `stderr`) with duration-weighted EMA ETA, terminal-height-aware worker display, unified decimal SI byte telemetry, and clean ANSI-free non-TTY / `-q/--quiet` output.
- `ffbach doctor`: self-contained environment diagnostics reporting `ffbach` version, `os/arch`, active `FFBACH_*` overrides, `ffmpeg`/`ffprobe` binaries, encoders, `libsoxr`/`loudnorm`, capability cache, `presets.toml`, write permissions, and Windows/Linux install hints.
- `ffbach completions <SHELL>`: shell completion generation for `powershell`, `bash`, `zsh`, and `fish`.

#### Distribution
- Dual-licensed under `MIT OR Apache-2.0`, published under the canonical `ffbach` crate name with `cargo-binstall` metadata.
- Prebuilt release archives for Windows (`x86_64-pc-windows-msvc`) and Linux (`x86_64-unknown-linux-gnu`, `x86_64-unknown-linux-musl`) with `SHA256SUMS.txt` checksums, `CHANGELOG.md`, and bundled shell completions (LF-normalized for Unix shells).

[0.2.0]: https://github.com/LLLizard/ffbach/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/LLLizard/ffbach/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/LLLizard/ffbach/releases/tag/v0.1.0
