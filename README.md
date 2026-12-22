# ffbach

**Fast, safety-first batch audio processing, inspection, and deep signal auditing in Rust — powered by FFmpeg with native Rust probing and planning, engineered not to touch your originals.**

[![CI](https://github.com/LLLizard/ffbach/actions/workflows/ci.yml/badge.svg)](https://github.com/LLLizard/ffbach/actions/workflows/ci.yml)
[![GitHub Release](https://img.shields.io/github/v/release/LLLizard/ffbach)](https://github.com/LLLizard/ffbach/releases/latest)
![MSRV](https://img.shields.io/badge/Rust-1.88%2B-orange)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-blue)
![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-green)

> *Originally a typo for `ffbatch` that turned into a feature: batch audio processing over FFmpeg, executed with the contrapuntal discipline of J. S. Bach — multiple streams in parallel, mathematically clean DSP, and every voice landing on time.*

Turn a messy folder of `.wav`, `.flac`, `.aiff`, `.m4a`, `.mp3`, and `.ogg` recordings into loudness-normalized, compact Opus — saturating every CPU core with zero manual FFmpeg flags:

```bash
ffbach ./recordings -p voice -R -o ./out
```

*(Need 16 kHz mono FLAC for Whisper/ASR, or bit-exact 24-bit archival FLAC? Swap `-p voice` for `-p asr` or `-p archive`.)*

![ffbach live TUI progress bar saturating 16 Opus workers](assets/tui_progress.png)

No fragile shell loops. No per-file `ffprobe` startup tax. No corrupted partial files on `Ctrl+C`. No silent lossy-to-lossy re-encodes.

---

## Why `ffbach`?

| Pain point in shell scripts + `ffmpeg` | How `ffbach` handles it |
|---|---|
| `ffmpeg` is single-job by design — no native folder batching, recursion, or per-file adaptation across mixed formats | **Parallel heterogeneous batching** across mixed audio folders (`.wav`, `.flac`, `.m4a`, `.m4b`, `.mp3`, `.ogg`, `.mka`, … plus opt-in `--include-video` or explicit `*.mp4`/`.mkv` audio extraction) with `-R` tree replication and per-file Stream Copy, remux, or re-encode decisions |
| Spawning `ffprobe` per file crawls on large folders | **Native Rust header probing** in microseconds (`Read + Seek`), falling back to `ffprobe` only for exotic/video containers |
| Idle cores while the last huge file finishes | **LPT scheduling + Tail Optimization** dynamically hands idle cores back to remaining FFmpeg workers |
| `Ctrl+C` leaves half-written outputs & orphan workers | **Atomic `.tmp` renames**, RAII cleanup, and **Win32 Job Objects / Unix process groups** (zero orphan processes) |
| Silent `auto_aresample`, fake 24-bit upsampling, bad overwrites | **Single-pass `libsoxr` filtergraph**, Smart Auto Bit Depth, pre-flight case-insensitive collision checks |

---

## Visual Tour

### Parallel Batch Conversion & Graceful `Ctrl+C` Telemetry

Interactive TTY sessions render a ~10 FPS `indicatif` progress bar with duration-weighted progress (`2×` for 2-pass `--loudnorm-linear`), EMA-stabilized ETA, and active worker slots. Interrupting mid-batch cleanly terminates child `ffmpeg` trees, deletes all partial `.tmp` files, and prints exact telemetry for completed outputs:

![ffbach final telemetry summary and clean Ctrl+C cancellation](assets/tui_progress_end.png)

### Instant Header Inspection (`ffbach info`)

Scan thousands of audio files in parallel using native Rust header parsing, automatically highlighting outliers against the folder's modal profile (`Codec + Bit + Channels + kHz`) and container notes (`no-faststart`, `video`):

![ffbach info modal anomaly highlighting](assets/info_anomalies.png)

### Deep Signal Audit & Deterministic `Advisor` (`ffbach info --deep`)

Run a parallel single-pass FFmpeg signal audit measuring integrated loudness (`LUFS`), `LRA`, `True Peak`, digital clipping, DC offset, silence ratios, and stereo dual-mono correlation — paired with a strictly read-only **`Advisor`** that emits non-binding `ffbach` flag recommendations and isolates corrupted files without aborting the scan:

![ffbach info --deep signal audit and Advisor recommendations](assets/info_deep_advisor.png)

Applying the `Advisor`'s recommended pipeline (`--highpass --trim-silence --loudnorm-linear --tp -1.5`) to the defect suite above:

| Metric | Before | After |
|---|---:|---:|
| Loudness spread (`LU`) | `41.1 LU` (`-45.8`..`-4.7` LUFS) | **`1.3 LU`** (`-17.0`..`-15.7` LUFS, mean `-16.0`) |
| Max True Peak (`dBTP`) | `+0.20 dBTP` | **`-1.50 dBTP`** |
| Digital clipping / max `\|DC\|` | `~27,497` peak samples / `+0.0800` | **`0`** / **`0.0000`** |
| Excessive silence | `75%` total (`6.0 s` edge) | **`11%`** total (`0.0 s` edge) |

---

## Benchmarks

Measured with `ffbach 0.1.0` (`--release`) on an AMD Ryzen 7 7735HS (8 cores / 16 threads, Windows 11, FFmpeg 9.1 with `libsoxr`) against two open-source datasets — **LibriSpeech `dev-clean`** (2,703 FLAC files, 5h 23m, CC BY 4.0) and **J.S. Bach — *The Open Goldberg Variations*** (248 files across 8 formats, 10h 57m, 8.26 GB, CC0 1.0):

| Workload | Dataset | Wall-Clock | Effective Speed / Result | vs. Sequential / Size Delta |
|---|---|---:|---:|---:|
| **Native header scan (`info -R`)** | LibriSpeech (2,703 FLAC) | **`0.68 s`** | **`3,958 files/s`** (100% native, 0 `ffprobe`) | — |
| **96 kHz / 24-bit WAV → FLAC (`-p archive`)** | Bach WAV (31 files, 2.84 GB) | **`4.93 s`** | **`1,000.9×` realtime** | **`5.0×`** faster vs. `25.66 s` `ffmpeg` loop, **`-53.2%`** size |
| **96 kHz / 24-bit WAV → Opus 128k** | Bach WAV (31 files, 2.84 GB) | **`5.32 s`** | **`926.7×` realtime** | **`5.7×`** faster vs. `31.30 s` `ffmpeg` loop |
| **8-Format Corpus → `-p asr` (16k FLAC)** | Bach 8-format (248 files, 8.26 GB) | **`15.50 s`** | **`2,545.2×` realtime** | **`-92.3%`** (`8.26 GB → 639.9 MB`) |
| **8-Format Corpus → `-p archive` (FLAC)** | Bach 8-format (248 files, 8.26 GB) | **`36.49 s`** | **`1,080.8×` realtime** | Auto **Stream Copy** on 31 FLAC (`0.0%` loss) |
| **Speech Corpus → `-p voice` (64k Opus)** | LibriSpeech (2,703 FLAC, 359 MB) | **`1m 14.0 s`** | **`262.2×` realtime** | **`5.6×`** faster (`7m 7.7 s` `-j 1`), **`-51.6%`** size |

> **Full benchmark report:** See **[`BENCHMARKS.md`](BENCHMARKS.md)** for the complete methodology, 8×4 per-format compression matrix, `info --deep` throughput (`238.4×` RT), before/after `Advisor` measurements, safety/idempotency timings (`0.60 s` incremental `-u` across 8.26 GB), and commands to reproduce on your hardware.

---

## Installation

### Prerequisites

`ffbach` requires **`ffmpeg`** and **`ffprobe`** in your `PATH` (a build with `--enable-libsoxr` is recommended for high-precision resampling; otherwise `ffbach` falls back to FFmpeg's native `swr` resampler with a single warning):

```bash
# Windows (pick one)
winget install Gyan.FFmpeg
scoop install ffmpeg
choco install ffmpeg-full

# Linux (Debian / Ubuntu)
sudo apt install ffmpeg
```

Verify your environment at any time with:

```bash
ffbach doctor
```

### Option 1: Prebuilt Binaries (GitHub Releases — Recommended)

Download the archive for your platform from the [GitHub Releases](https://github.com/LLLizard/ffbach/releases/latest) page:

| Platform | Target | Archive |
|---|---|---|
| **Windows (x64)** | `x86_64-pc-windows-msvc` | `ffbach-v0.1.0-x86_64-pc-windows-msvc.zip` |
| **Linux (x64, glibc)** | `x86_64-unknown-linux-gnu` | `ffbach-v0.1.0-x86_64-unknown-linux-gnu.tar.gz` |
| **Linux (x64, static musl)** | `x86_64-unknown-linux-musl` | `ffbach-v0.1.0-x86_64-unknown-linux-musl.tar.gz` |

#### Verify Checksums (`SHA256SUMS.txt`)

Download `SHA256SUMS.txt` alongside your archive and verify integrity before extracting:

```bash
# Linux
sha256sum -c --ignore-missing SHA256SUMS.txt
```

```powershell
# Windows (PowerShell)
$archive = "ffbach-v0.1.0-x86_64-pc-windows-msvc.zip"
$expected = (Select-String -Path SHA256SUMS.txt -SimpleMatch $archive).Line.Split()[0]
$actual = (Get-FileHash $archive -Algorithm SHA256).Hash.ToLower()
if ($actual -eq $expected) { "OK: $archive" } else { throw "Checksum mismatch!" }
```

#### Shell Completions (Bundled or Generated)

Every release archive already includes pre-generated completion scripts under `completions/` (`ffbach.bash`, `_ffbach` for Zsh, `ffbach.fish`, `_ffbach.ps1` for PowerShell). You can also generate them directly at any time:

```bash
# Bash
ffbach completions bash > ~/.local/share/bash-completion/completions/ffbach

# Zsh (ensure directory is on your $fpath)
ffbach completions zsh > ~/.zfunc/_ffbach

# Fish
ffbach completions fish > ~/.config/fish/completions/ffbach.fish
```

```powershell
# PowerShell (dot-source from your $PROFILE)
ffbach completions powershell > "$HOME\_ffbach.ps1"
```

### Option 2: Install with Cargo (`MSRV 1.88+`)

```bash
cargo install --git https://github.com/LLLizard/ffbach.git --locked ffbach
```

To pin a specific release tag, add `--tag v0.1.0`.

### Option 3: Build from Source (`Rust 1.88+`, Edition 2024)

```bash
git clone https://github.com/LLLizard/ffbach.git
cd ffbach
cargo build --release --locked
```

The compiled binary is written to `target/release/ffbach` (or `target\release\ffbach.exe` on Windows).

---

## Quick Start & Common Workflows

```bash
# Print quick help without touching any files
ffbach

# Prepare a recursive folder of lectures for Whisper / ASR (16 kHz mono 16-bit FLAC)
ffbach ./lectures -p asr -R -o ./whisper_ready

# Voice/podcast cleanup with 2-pass linear EBU R128 loudness normalization + silence trimming
ffbach ./recordings -p voice -R --loudnorm-linear --trim-silence

# Override any preset parameter freely (including negative flags)
ffbach ./lectures -p asr -f wav
ffbach ./lectures -p voice -f flac --no-loudnorm --keep-cover

# Preview every planned action and DSP chain without creating directories or writing bytes
ffbach ./lectures -p asr -R -n

# Archive mixed WAV/FLAC folders with Smart Auto Bit Depth, updating only newer sources
ffbach ./raw_audio -p archive -R -u

# Extract a single channel bit-exactly (no summing attenuation, no dithering)
ffbach ./multitrack -f flac -c left -o ./mono_left

# Instant parallel header inspection & JSON export
ffbach info ./lectures -R
ffbach info ./lectures -R --json | jq '.anomaly_count'

# Read-only deep folder signal audit + Advisor report (inferred from .md/.json/.csv)
ffbach info ./lectures -R --deep --out audit.md

# Pipe newline-separated file paths from stdin
find ./lectures -name "*.m4a" | ffbach - -p portable -o ./out

# Inspect exact generated FFmpeg commands, capability cache status, and full stderr
ffbach lecture_01.m4a lecture_02.wav -f wav -r 44.1 -j 4 --debug
```

<details>
<summary>Sample <code>--debug</code> output (single-pass <code>libsoxr</code> filtergraph + atomic temp file)</summary>

```text
[debug] ffmpeg: ...\ffmpeg.exe (version=9.1, cached=true, libsoxr=true, libfdk_aac=false)
[debug][job 3] command: ffmpeg -hide_banner -nostdin -v error -nostats -progress pipe:1 -y
  -filter_threads 1 -threads 1 -i ...\short_hires_96k_24b_stereo.wav
  -map_metadata 0 -map 0:a:0 -vn
  -af aresample=osr=16000:osf=s16:ochl=mono:resampler=soxr:precision=20:dither_method=triangular_hp
  -c:a flac -threads 1 -compression_level 8
  ...\out\.ffbach.short_hires_96k_24b_ster.19256.3.tmp.flac
Done: 9 converted, 0 stream-copied, 0 skipped, 0 failed
  Time: 0.12s (avg 150.0x realtime)
  Size: 2.87 MB -> 309.8 KB (-89.2% saved)
```

</details>

---

## Presets & CLI Reference

### Built-In Presets & Custom `presets.toml`

Apply a domain preset with `-p <NAME>` / `--preset <NAME>`; every parameter can be overridden on the CLI, including negative flags (`--no-highpass`, `--no-loudnorm`, `--no-trim-silence`, `--keep-cover`):

| Preset (alias) | Format | Channels | Bit Depth / Quality | Sample Rate | DSP & Cover Art |
|---|---|---|---|---|---|
| **`asr`** (`whisper`) | `flac` | `mono` | `16-bit` (`comp=5`) | `16 kHz` (SoX 20) | `--strip-cover`, zero dynamics-altering filters |
| **`voice`** (`podcast`) | `opus` | `mono` | `64 kbps` VBR (`comp=10`) | `48 kHz` (Opus native) | `--highpass=80`, `--loudnorm` (`-16 LUFS` / `-1.5 dBTP`), `--strip-cover` |
| **`archive`** | `flac` | `keep` | `auto` (`16`/`24-bit`, `comp=8`) | Unchanged | Preserves compatible `attached_pic` |
| **`portable`** | `m4a` (`aac`) | `keep` | `libfdk_aac` VBR 5 or `256k` CBR (`+faststart`) | Unchanged | Preserves compatible `attached_pic` |

Custom presets are optionally loaded from `%APPDATA%\ffbach\presets.toml` (Windows), `~/.config/ffbach/presets.toml` (Linux), or `FFBACH_PRESETS_PATH`. Run `ffbach presets` to list all built-in and custom presets, or `ffbach presets --init` to scaffold a commented starter `presets.toml` (never overwrites an existing file).

<details>
<summary>Example custom <code>presets.toml</code></summary>

```toml
[audiobook]
description = "Compact mono spoken-word Opus with 2-pass linear loudness"
aliases = ["book"]
format = "opus"
channels = "mono"
bitrate = 48
highpass = 80
trim_silence = true
silence_threshold = -45.0
silence_duration = 0.75
loudnorm = "linear"
lufs = -18.0
tp = -1.0
strip_cover = true
```

</details>

### Subcommands

- **`ffbach [convert]`** — Batch audio conversion (implicit default when inputs or conversion flags are provided). Emits an interactive TTY progress UI on `stderr` or clean ANSI-free linear logs when piped or under `-q/--quiet` (`NO_COLOR` respected).
- **`ffbach info [INPUTS...]`** — Parallel header inspection with modal-anomaly highlighting, `--anomalies-only`/`--summary` filters, `--include-video`, `--json`/`--csv`/`--md`, atomic `--out <FILE>` (auto-inferring format from `.json`/`.csv`/`.md`), `stdin` (`-`), and **`--deep`** signal auditing + `Advisor`.
- **`ffbach presets [--init]`** — Lists built-in and custom presets with their full settings, or creates a commented starter `presets.toml` via `--init` (without overwriting existing files).
- **`ffbach doctor`** — Verifies `ffbach` version/platform, active `FFBACH_*` overrides, `ffmpeg`/`ffprobe` binaries and versions, capability cache, `libsoxr`/`libfdk_aac`/`libopus`/`libmp3lame`/`loudnorm`, logical cores, `presets.toml`, write permissions, and OS install hints.
- **`ffbach completions <SHELL>`** — Generates completion scripts on `stdout` for `powershell`, `bash`, `zsh`, and `fish`.

<details>
<summary>Full CLI flag reference</summary>

| Flag | Values / Default | Description |
|---|---|---|
| `[INPUTS...]` | Files, directories, globs, or `-` (`stdin`); defaults to `.` when flags are given | Input sources (checks `Path::exists()` before globbing `[...]`) |
| `-p, --preset <NAME>` | `asr`/`whisper`, `voice`/`podcast`, `archive`, `portable`, or custom | Apply a built-in or `presets.toml` preset |
| `-f, --format <FMT>` | `wav` (default), `flac`, `alac`, `m4a`/`aac`, `mp3`, `opus` | Target format/codec |
| `-r, --rate <RATE>` | kHz (`48`, `44.1`, `44,1`, `16`, `48k`) or Hz (`44100`) | Target sample rate (default: unchanged, subject to codec constraints) |
| `--bits <DEPTH>` | `auto` (default), `16`, `24`, `32f` (`wav` only) | Bit depth for lossless formats |
| `-c, --channels <MODE>` | `keep` (default), `mono`, `stereo`, `left`, `right`, `ch:<N>` | Channel routing or bit-exact single-channel extraction |
| `-m, --mono` | Boolean | Downmix to mono (shortcut for `-c mono`) |
| `-b, --bitrate <KBPS>` | `12..=512` (optional `k`/`kbps` suffix, e.g. `128k`) | Target bitrate in kbps for lossy formats (`mp3`, `aac`/`m4a`, `opus`) |
| `--compression <LVL>` | FLAC `0..=12` (default `8`), ALAC `0..=2` (default `2`) | Lossless compression level (explicit value disables Stream Copy) |
| `--highpass[=<HZ>]` | Default `80` Hz without value (`--highpass=<HZ>` for custom cutoff) | 2-pole Butterworth high-pass filter (with automatic `dblp` float promotion) |
| `--trim-silence` | Boolean (`--silence-threshold`, `--silence-duration`) | Streaming O(1) RAM silence removal (defaults `-50dB`, `0.5s`) |
| `--loudnorm` / `--loudnorm-linear` | `--lufs` (default `-16`), `--tp` (default `-1.5`) | 1-pass dynamic or 2-pass linear EBU R128 loudness normalization |
| `--no-highpass`, `--no-loudnorm`, `--no-trim-silence` | Boolean | Negative override flags to disable preset DSP stages |
| `--strip-cover` / `--keep-cover` | Boolean | Strip (`-vn`) or preserve compatible embedded `attached_pic` (`mjpeg`/`png`) |
| `-o, --out-dir <DIR>` | Default: `./out` | Output directory (canonicalized and excluded from input scans) |
| `-R, --recursive` | Boolean | Scan directories recursively and replicate hierarchy inside `--out-dir` |
| `--include-video` | Boolean | Include video containers (`.mp4`, `.mkv`, `.mov`, `.webm`) in directory scans (default scans audio only; explicit files/globs always accepted; also on `info`) |
| `--in-place` / `--delete-source` | Boolean (`--delete-source` requires `--in-place`) | Write alongside source files; delete source only after verified rename on extension change |
| `--on-conflict <POLICY>`, `-y`, `-u` | `skip` (default), `overwrite` (`-y`), `update` (`-u`) | Destination conflict policy (`-u` re-converts only when source is newer) |
| `-n, --dry-run` | Boolean | Print complete planned actions and DSP specs without writing to disk |
| `-j, --jobs <N>` | Automatic (CPU cores / adaptive I/O cap) | Maximum concurrent workers |
| `--force-reencode` | Boolean | Disable Stream Copy and force full re-encoding |
| `-q, --quiet` | Boolean | Suppress TUI progress and normal output (errors only on `stderr`) |
| `--debug` | Boolean | Print full FFmpeg commands, preset/cache status, and full stderr |

</details>

---

## Data Safety & DSP Guarantees

### Protecting Your Originals
- **Non-destructive by default:** outputs go to `./out` (or `-o <DIR>`), existing targets are skipped by default (instant resume, with explicit `-y`/`-u`), `-n/--dry-run` writes zero bytes, and `--in-place --delete-source` removes the source only **after** atomic rename succeeds on an extension change.
- **Pre-flight & path safety:** literal `Path::exists()` checks run before glob expansion (so filenames like `Lecture [01].m4a` never mis-match), pre-flight validation aborts before encoding on case-insensitive destination collisions, recursive `-R` scans block path traversal and prune `--out-dir` + leftover `.ffbach.*.tmp.*` files.
- **Atomic commits & zero orphan processes:** every job writes to `.ffbach.<short_stem>.<pid>.<job_id>.tmp.<ext>` (UTF-8-safe truncated stem for Windows `MAX_PATH`), verifies non-empty output, and commits via atomic rename (with bounded Windows lock retries). On `Ctrl+C` / `SIGTERM`, child `ffmpeg` trees are terminated via **Win32 Job Objects** (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) on Windows or process groups (`SIGKILL`) on Linux, leaving zero partial outputs or orphan processes.

### DSP Rigor & Throughput
- **Smart Auto Bit Depth (`--bits auto`):** never fakes 16-to-24-bit upsampling. Untouched 16-bit lossless sources and bit-exact single-channel extractions (`left`/`right`/`ch:<N>`) stay bit-perfect 16-bit without dithering; resampling, downmixing, DSP, or quantization automatically enable `triangular_hp` dithering; `>= 24`-bit, float, or lossy sources export at 24-bit (`32f` + `-rf64 auto` supported for WAV).
- **Unified single-pass filtergraph:** DSP stages chain in strict precision order (`pan` → `aformat=sample_fmts=dblp` → `highpass` → streaming `silenceremove` → 1- or 2-pass `loudnorm` with 192 kHz oversampling → unified `aresample` with adaptive `libsoxr` precision `28`/`20`). Verified by E2E tests running `ffmpeg -loglevel verbose` to confirm **zero trailing `auto_aresample`** stages before output.
- **Smart Stream Copy & cover art:** already-compliant files fast-path to native Rust copy or `-c:a copy` remuxing (fixing missing `.m4a` `+faststart`, blocking real video tracks via `-map 0:a:0 -vn`, honoring a `1.05×` lossy bitrate tolerance, and selectively copying `mjpeg`/`png` `attached_pic` streams on their exact stream index).
- **LPT scheduling & Tail Optimization:** heavy files launch first with `-threads 1` while saturated, then idle cores dynamically flow to remaining workers as the queue drains; local uncompressed PCM and network/UNC paths engage an adaptive I/O concurrency cap.

---

## Troubleshooting & Exit Codes

- **Missing `ffmpeg` / `ffprobe` or `libsoxr`:** run `ffbach doctor` to check binary resolution, platform install hints, and detected filters/encoders. You can also point to custom builds via `FFBACH_FFMPEG_PATH` (automatically deriving a sibling `ffprobe`) and `FFBACH_FFPROBE_PATH`. Without `libsoxr`, `ffbach` warns once and falls back to native `swr` resampling.
- **`libfdk_aac` absent:** most redistributable FFmpeg builds omit `libfdk_aac`; `ffbach` transparently falls back to FFmpeg's native `aac` encoder (`320k` CBR, or `256k` under `-p portable`).
- **Unsupported cover art (`webp`, `bmp`, `gif`):** only `mjpeg`/`png` `attached_pic` streams are copied into `flac`/`mp3`/`m4a`; incompatible covers emit a non-fatal warning while audio conversion succeeds.
- **Windows antivirus / indexer locks:** atomic `.tmp` renames automatically retry transient locks. Use `--debug` to inspect exact FFmpeg commands and full stderr.
- **Exit codes:** `0` = all jobs succeeded (or `--dry-run`/help/completions), `1` = one or more file failures or pre-flight/runtime error, `2` = CLI argument/flag conflict error (`clap`), `130` = clean `Ctrl+C` / `SIGTERM` cancellation.

---

## Roadmap

| Stage | Highlights | Status |
|---|---|---|
| **v0.1.0 (Current)** | Native `Read + Seek` probing, capability cache, Smart Auto Bit Depth, unified `libsoxr` filtergraph, Stream Copy, atomic I/O, Win32 Job Object / Unix process-group lifecycle, LPT + Tail Optimization, DSP filters (`highpass`, `trim-silence`, 1-/2-pass `loudnorm`), built-in & custom presets (`presets` subcommand), `indicatif` TUI, `info` / `info --deep` + `Advisor`, `doctor`, shell completions, CI/CD & prebuilt releases | **Released** |
| **Querying & Reproducibility** | `--explain` planner rationales, pre-flight disk-space checks, live NDJSON `--events jsonl`, `--where` filtering, `--out-template`, `--preserve-timestamps`, `--eco`/`--background`, static HTML reports, BLAKE3 `--manifest` / `--sync-manifest` | **Next** |
| **Native Rust DSP, GUI & Automation** | Intra-file `TimeRange` chunking, **Tauri 2** desktop/Android app, pure-Rust audio forensics & deterministic DSP (`ffbach-dsp`: effective bit depth, fake Hi-Res audit, album loudness, ATH dithering, de-clipping, de-hum), opt-in license-audited CPU ML plugins (`ffbach-ml`), `ffbach verify`, `--trash` + `ffbach undo`, `ffbach.toml` pipelines & `ffbach watch` | Planned |

---

## Architecture, Contributing & Security

`ffbach` separates pure domain planning (`ffbach-core`, `#![forbid(unsafe_code)]`, zero I/O or subprocesses, `Owned + Serde` contracts) from async OS execution (`ffbach-engine`) and the thin CLI shell (`ffbach` in `crates/ffbach-cli/`):

- **[`ARCHITECTURE.md`](ARCHITECTURE.md)** — workspace layout, crate boundaries, and key invariants
- **[`BENCHMARKS.md`](BENCHMARKS.md)** — full real-world benchmark tables and reproduction guide
- **[`CHANGELOG.md`](CHANGELOG.md)** — version history and release notes
- **[`CONTRIBUTING.md`](CONTRIBUTING.md)** — development setup, test placement rules, and PR workflow
- **[`SECURITY.md`](SECURITY.md)** — threat model and private vulnerability reporting

Run local verification via the zero-dependency cross-platform `cargo xtask` runner:

```bash
cargo xtask check --fast    # fmt + clippy (-D warnings) + offline unit/proptest suite (no FFmpeg required)
cargo xtask check           # fmt + clippy (-D warnings) + full workspace & E2E suite
cargo xtask check --full    # adds #[ignore] stress/tuning tests, doc-tests, and cargo doc (-D warnings)
cargo xtask security        # cargo-deny + cargo-audit
```

---

## Origin Story & Note on AI-Assisted Development

### Why `ffbach` Exists

This project started from a practical everyday need: processing long audio recordings of university lectures in mixed formats (`.m4a`, `.wav`, `.mp3`, `.mp4` screen captures) to clean them up and prepare 16 kHz mono batches for ASR / speech-to-text models like Whisper.

It began as a **PowerShell script** wrapping `ffmpeg`, which quickly hit structural limits: scaling concurrency without oversubscribing cores or leaving orphan `ffmpeg` processes on `Ctrl+C`, paying heavy per-file `ffprobe` startup latency on Windows, handling `[brackets]`, Unicode, case-insensitive collisions, and `MAX_PATH` reliably, and encoding real DSP rules in a testable, cross-platform way. That led to building `ffbach` as a dedicated Rust binary.

### A Note on AI-Assisted Development

In the interest of complete transparency: **this codebase is built with heavy use of AI coding tools.**

The underlying problem, lecture/ASR workflow, safety constraints, and design direction are mine; AI tools handle a large share of the day-to-day implementation under my supervision. Rather than relying on unverified "vibe coding", the project is held to strict engineering guardrails:

- Specification-driven design defining contracts, DSP rules, CLI behavior, and safety invariants before implementation.
- Hard crate boundaries: the entire decision engine (`ffbach-core`) enforces `#![forbid(unsafe_code)]`, performs zero I/O, and spawns zero subprocesses.
- Automated verification on every change (`cargo fmt`, `cargo clippy --all-targets --all-features -D warnings`, `proptest` property tests for DSP invariants, mocked unit tests, real `ffmpeg`/`ffprobe` E2E verification of exact bit depths and filtergraph topology, plus `cargo-deny` and `cargo-audit`).

---

## License & Dataset Attribution

Dual-licensed under either:

- **MIT License** ([`LICENSE-MIT`](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)
- **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)

at your option.

**Benchmark dataset attribution:**
- **LibriSpeech `dev-clean`** — Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur, *"Librispeech: An ASR corpus based on public domain audio books"*, ICASSP 2015 ([OpenSLR SLR12](https://www.openslr.org/12)), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **J.S. Bach — *The Open Goldberg Variations* (BWV 988)** — performed by Kimiko Ishizaka, recorded by Anne-Marie Sylvestre, produced by Robert Douglass ([opengoldbergvariations.org](https://www.opengoldbergvariations.org/)), dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
