# Benchmarks & Real-World Verification

This document records end-to-end real-world performance, size-reduction, signal-audit, and safety benchmarks for **`ffbach 0.1.0`** (`--release`) across public, permissively licensed open-source audio datasets.

---

## 1. Test Environment

All real-world runs were executed with a `--release` build of `ffbach 0.1.0` (`cargo build --release --locked`) on local NVMe storage:

| Parameter | Value |
|---|---|
| **OS** | Windows 11 Home 26H2 (Build 26300.9974) |
| **CPU** | AMD Ryzen 7 7735HS (8 physical cores / 16 logical threads) |
| **RAM** | 16 GB |
| **FFmpeg** | `9.1-full_build` (`--enable-libsoxr`, `libopus`, `libmp3lame`, native `aac` encoder) |
| **`ffbach` Build** | `ffbach 0.1.0` (`--release`, `rustc 1.100.1`) |

> **Note on units:** Audio file sizes in conversion telemetry tables below follow `ffbach`'s decimal MB (`1 MB = 1,000,000 B`) reporting so totals match CLI output directly; binary sizes (`MiB` / `GiB`) are noted alongside the corpus summary.

---

## 2. Open-Source Benchmark Corpus

| Dataset | Source & Attribution | License | Files | Total Audio | Corpus Size | Characteristics |
|---|---|---|---:|---:|---:|---|
| **LibriSpeech `dev-clean`** | [OpenSLR SLR12](https://www.openslr.org/12) (Vassil Panayotov et al., 2014) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 2,703 `.flac` (+ 102 `.TXT`) | 5h 23m | 342.4 MiB (359.0 MB) | 16 kHz, 16-bit mono speech across 40 speakers / 97 nested chapters |
| **J.S. Bach — *The Open Goldberg Variations* (BWV 988)** | Performed by Kimiko Ishizaka ([opengoldbergvariations.org](https://www.opengoldbergvariations.org/)) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | 248 (8 × 31 tracks) | 10h 57m | 7.88 GiB (8,262.6 MB) | 8 formats of the same 82.2 min master: `wav` (96k/24b), `aiff` (96k/24b + cover), `flac` (96k/24b + cover), `alac` (48k/24b + cover + faststart), `aac` (48k + cover + faststart), `mp3_320` (44.1k + cover), `ogg` (96k), `opus` (48k) |
| **Controlled Edge-Case Suite** | Derived from *The Open Goldberg Variations* track 01 (*Aria*) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | 18 (12 valid + 6 corrupted) | 1m 56s | 16.3 MB | Signal defects (clipping, DC offset, dual-mono, silence, extreme LUFS), container edge cases (missing `faststart`, real video track, Unicode + `[brackets]`), corrupted files, and collision pairs |

---

## 3. Parallel Speedup: Sequential `ffmpeg` vs. `ffbach`

Apples-to-apples wall-clock comparison between running `ffmpeg` sequentially (one file at a time with identical encoding parameters) and `ffbach`'s default auto-concurrency (LPT scheduling + dynamic Tail Optimization):

| Workload | Files / Size | Baseline: Sequential `ffmpeg` | **`ffbach` (Auto Parallel)** | **`ffbach` Speedup** | **`ffbach` Throughput** |
|---|---:|---:|---:|---:|---:|
| **Bach WAV 96 kHz / 24-bit → Opus 128k** | 31 / 2.84 GB | `31.30 s` *(plain `ffmpeg` loop)* | **`5.32 s`** *(`5.49 s` CLI)* | **`5.7×`** *(`5.9×` exec)* | **`926.7×` realtime** |
| **Bach WAV 96 kHz / 24-bit → FLAC 24-bit (`-p archive`)** | 31 / 2.84 GB | `25.66 s` *(plain `ffmpeg` loop)* | **`4.93 s`** *(`5.09 s` CLI)* | **`5.0×`** *(`5.2×` exec)* | **`1,000.9×` realtime** |
| **LibriSpeech `dev-clean` → `-p voice`** | 2,703 / 359 MB | `7m 7.7 s` *(`428.88 s` CLI, `-j 1`)* | **`1m 14.0 s`** *(`76.53 s` CLI)* | **`5.6×`** *(`5.8×` exec)* | **`262.2×` realtime** |

*Key takeaways (sequential `ffmpeg` → `ffbach`):*
- **Opus 128k (2.84 GB Hi-Res WAV):** `31.30 s` in a plain `ffmpeg` loop → **`5.32 s`** with `ffbach` (**`5.7×` faster**).
- **FLAC 24-bit (2.84 GB Hi-Res WAV):** `25.66 s` in a plain `ffmpeg` loop → **`4.93 s`** with `ffbach` (**`5.0×` faster**, exceeding **`1,000×` realtime**).
- **Speech batch (2,703 FLAC → `-p voice`):** `7m 7.7 s` single-worker sequential → **`1m 14.0 s`** with `ffbach` (**`5.6×` faster**, saving nearly 6 minutes).

*CLI* denotes full end-to-end process wall-clock time including directory discovery and probing; *exec* denotes batch execution time reported by `ffbach`.

---

## 4. Native Header Probing (`info`) vs. Deep Signal Audit (`info --deep`)

`ffbach info` parses headers natively in Rust via `lofty` plus custom RIFF/MP4 (`Read + Seek`) scanners without spawning `ffprobe`. `ffbach info --deep` adds parallel single-pass FFmpeg signal analysis (`LUFS`, `LRA`, `True Peak`, digital clipping, DC offset, silence ratios, stereo dual-mono correlation) paired with the deterministic read-only `Advisor`.

```bash
ffbach info -R ./librispeech_dev_clean --out librispeech_info.json
ffbach info --deep -R ./librispeech_dev_clean --out librispeech_deep.md
ffbach info -R ./bach_goldberg --out bach_info.json
ffbach info --deep -R ./bach_goldberg --out bach_deep.md
```

| Dataset | Files | Audio Duration | Mode | Wall-Clock | Throughput | Native Probe % | Key Findings / `Advisor` |
|---|---:|---:|---|---:|---:|---:|---|
| **LibriSpeech `dev-clean`** | 2,703 | 5h 23m | `info` | **`0.68 s`** *(`0.24 s` scan)* | **`3,958 files/s`** *(`11,378` scan)* | **100.0%** (2,703/2,703) | 0 anomalies, 0 errors |
| **LibriSpeech `dev-clean`** | 2,703 | 5h 23m | `info --deep` | **`81.38 s`** *(`78.62 s` warm)* | **`238.4×` RT** *(`33.2 files/s`)* | **100.0%** (2,703/2,703) | **5 recs:** 34.2 LU spread (`-44.9`..`-10.7`), max `+3.81 dBTP`, 1 clipped file, 30 DC offset (max `0.0144`), 35 excessive silence |
| **Bach 8-format master** | 248 | 10h 57m | `info` | **`0.49 s`** *(`0.42 s` scan)* | **`508 files/s`** *(`597` scan)* | **100.0%** (248/248) | 0 errors across all 8 formats (including cover art index & `mp4_faststart`) |
| **Bach 8-format master** | 248 | 10h 57m | `info --deep` | **`358.08 s`** *(`347.98 s` warm)* | **`110.1×` RT** *(`113.3×` warm)* | **100.0%** (248/248) | **4 recs:** 11.5 LU spread (`-28.6`..`-17.1`), max `-0.38 dBTP`, 88 edge silence (up to `7.0 s`), 155 embedded covers |

---

## 5. Built-In Presets Across Diverse Formats

### 5.1 Eight-Format Matrix (*Open Goldberg Variations*, 248 files, 10h 57m, 8,262.64 MB)

```bash
ffbach -R ./bach_goldberg -p archive  -o ./out/archive
ffbach -R ./bach_goldberg -p portable -o ./out/portable
ffbach -R ./bach_goldberg -p voice    -o ./out/voice
ffbach -R ./bach_goldberg -p asr      -o ./out/asr
```

| Preset | Target Spec | Converted / Stream-Copied | Wall-Clock | Avg Speed | Input → Output Size | Size Delta |
|---|---|---:|---:|---:|---:|---:|
| **`archive`** | FLAC auto 16/24-bit (`comp=8`), keep ch/rate/cover | 217 / **31** | `36.49 s` *(`37.02 s` CLI)* | **`1,080.8×` RT** | `8,262.64 MB → 8,357.87 MB` | `+1.2%` *(lossy expanded; `-53.2%` WAV, `-51.4%` AIFF)* |
| **`portable`** | `.m4a` AAC (`+faststart`), keep ch/cover | 217 / **31** | `1m 43.6 s` *(`104.35 s` CLI)* | **`380.6×` RT** | `8,262.64 MB → 1,201.24 MB` | **`-85.5%`** |
| **`voice`** | 64 kbps mono Opus, HPF 80 Hz, `-16 LUFS` | 248 / 0 | `5m 49.7 s` *(`350.33 s` CLI)* | **`112.8×` RT** | `8,262.64 MB → 366.81 MB` | **`-95.6%`** |
| **`asr`** | 16 kHz mono 16-bit FLAC (`comp=5`, SoX) | 248 / 0 | **`15.50 s`** *(`16.06 s` CLI)* | **`2,545.2×` RT** | `8,262.64 MB → 639.90 MB` | **`-92.3%`** |

#### Per-Input-Format Size Breakdown (31 tracks per format, decimal MB)

| Input Format | Input Size | `archive` (FLAC) | `portable` (AAC `.m4a`) | `voice` (64k Opus) | `asr` (16k FLAC) |
|---|---:|---:|---:|---:|---:|
| `wav` (96k / 24b) | 2,839.4 MB | 1,327.5 MB (**-53.2%**) | 159.6 MB (-94.4%) | 46.0 MB (-98.4%) | 84.4 MB (-97.0%) |
| `aiff` (96k / 24b + cover) | 2,841.3 MB | 1,381.2 MB (**-51.4%**) | 161.4 MB (-94.3%) | 46.0 MB (-98.4%) | 84.4 MB (-97.0%) |
| `flac` (96k / 24b + cover) | 1,333.0 MB | 1,333.0 MB (**0.0%, Stream Copy**) | 161.4 MB (-87.9%) | 46.0 MB (-96.5%) | 84.4 MB (-93.7%) |
| `alac` (48k / 24b + cover) | 764.0 MB | 712.4 MB (-6.8%) | 160.5 MB (-79.0%) | 46.0 MB (-94.0%) | 85.4 MB (-88.8%) |
| `mp3_320` (44.1k + cover) | 199.3 MB | 1,122.6 MB (+463.2%) | 160.4 MB (-19.5%) | 46.0 MB (-76.9%) | 71.9 MB (-63.9%) |
| `ogg` (96k) | 111.4 MB | 1,092.4 MB (+880.3%) | 159.6 MB (+43.2%) | 45.4 MB (-59.3%) | 84.3 MB (-24.3%) |
| `opus` (48k) | 94.4 MB | 702.8 MB (+644.2%) | 158.7 MB (+68.0%) | 45.5 MB (-51.8%) | 72.5 MB (-23.3%) |
| `aac` (48k + cover + faststart) | 79.7 MB | 686.1 MB (+760.3%) | 79.7 MB (**0.0%, Stream Copy**) | 45.8 MB (-42.5%) | 72.5 MB (-9.1%) |

### 5.2 Speech Presets at Scale (LibriSpeech `dev-clean`, 2,703 `.flac`, 5h 23m)

```bash
ffbach -R ./librispeech_dev_clean -p voice -o ./out/speech_voice
ffbach -R ./librispeech_dev_clean -p asr   -o ./out/speech_asr
```

| Preset | Files | Converted / Stream-Copied | Wall-Clock | Avg Speed | Input → Output Size | Size Delta |
|---|---:|---:|---:|---:|---:|---:|
| **`voice`** | 2,703 | 2,703 / 0 | `1m 14.0 s` *(`76.53 s` CLI)* | **`262.2×` RT** | `359.03 MB → 173.95 MB` | **`-51.6%`** |
| **`asr`** | 2,703 | 2,703 / 0 | `23.77 s` *(`24.94 s` CLI)* | **`815.9×` RT** | `359.03 MB → 363.88 MB` | `+1.3%` *(re-encoded `comp=8` → `comp=5`)* |

---

## 6. "Before vs. After" `Advisor` Proof & DSP Verification

### 6.1 Audit → Apply Recommended Flags → Re-Audit

Running `ffbach info --deep` on the 7-file `signal_defects/` suite flagged loudness spread, true-peak overs, digital clipping, DC offset, excessive silence, digital silence, and dual-mono stereo. Applying the recommended DSP pipeline and re-auditing:

```bash
ffbach info --deep ./edge_cases/signal_defects --out defects_before.md
ffbach ./edge_cases/signal_defects -f flac --highpass --trim-silence --loudnorm-linear --tp -1.5 -o ./defects_fixed
ffbach info --deep ./defects_fixed --out defects_after.md
```

| Metric | Before (`signal_defects/`) | After (`defects_fixed/`) |
|---|---:|---:|
| **Loudness Spread (`LU`)** | **41.1 LU** (`-45.8` .. `-4.7` LUFS) | **1.3 LU** (`-17.0` .. `-15.7` LUFS, mean `-16.0`) |
| **Max True Peak (`dBTP`)** | **`+0.20 dBTP`** (`01_digital_clipping.wav`) | **`-1.50 dBTP`** (exact ceiling compliance) |
| **Digital Clipping Samples** | **~27,497 peak samples** | **0** |
| **Max `\|DC\|` Offset** | **`+0.0800`** (`02_dc_offset.wav`) | **`0.0000`** |
| **Excessive Silence** | **75% total** (`6.0 s` edge) | **11% total** (`0.0 s` edge) |
| **All-Silent File (`04_all_silent.wav`)** | **100% silence** (`-inf LUFS`) | Pass-1 `-inf` bypass warning + pre-commit 0-sample guard (rejected cleanly; zero empty output written) |
| **`Advisor` Recommendations** | **7** (5 Action, 2 Warn) | **1** (only `DualMonoInStereo` on `03_dual_mono_in_stereo.flac`, intentionally not forced globally) |

**Dual-mono extraction (`-c mono` on `03_dual_mono_in_stereo.wav`, 1,920,078 B):**
- WAV stereo → WAV mono: `960,114 B` (**-50.0%**)
- Opus stereo → Opus mono: `182,690 B → 131,472 B` (**-28.0%**)
- FLAC stereo → FLAC mono: `209,130 B → 208,762 B` (**-0.2%**, as FLAC mid-side coding already collapses zero side energy)

> **Listening check:** Objective signal metrics (`LUFS`, `True Peak`, clipping counts, DC offset, silence ratios) are helpful diagnostic indicators, not a substitute for human listening. Always audition the processed audio before publishing or archiving — especially after applying loudness normalization, filtering, or silence trimming — to confirm that musical dynamics, room tone, and speech naturalness sound right even when every measured number looks clean.

### 6.2 Verified `ffprobe` & Filtergraph Invariants

Spot-checked on real benchmark outputs via `ffprobe` and `ffmpeg -loglevel verbose`:

- **24-bit lossless preservation:** `-p archive` on 96 kHz / 24-bit WAV and AIFF confirmed `codec_name=flac`, `sample_fmt=s32`, `sample_rate=96000`, `channels=2`, `bits_per_raw_sample=24`.
- **Selective cover art:** embedded `mjpeg` `attached_pic=1` streams preserved under `-p archive` and `-p portable`, and cleanly stripped under `-p asr` and `-p voice`.
- **Zero-reencode `faststart` repair:** `01_no_faststart.m4a` (`mp4_faststart=false`) relocated to `mp4_faststart=true` via `-c:a copy -movflags +faststart` in `0.06 s`.
- **Single-pass filtergraph precision:** confirmed leading `aformat=sample_fmts=dblp`, `highpass=f=80:poles=2`, `silenceremove`, `loudnorm`, `resampler=soxr:precision=20`, and **zero trailing `auto_aresample`** stages between the final `Parsed_aresample` and `format_out`.

---

## 7. Operational Safety, Resilience & Idempotency

| Verification Scenario | Observed Result |
|---|---|
| **Pre-flight output collision** (`goldberg_aria.mp3` + `goldberg_aria.ogg` → `.opus`) | Exit code `1` before spawning FFmpeg; destination directory not even created (`0` files written) |
| **Corrupted file isolation** (6 malformed/truncated/zero-byte files) | Exit code `1`, `0 converted, 6 failed` with concise root-cause errors, zero panics, `0` `.tmp` leaks |
| **Container with real video stream** (`02_with_real_video.m4a`) | Direct `fs::copy` blocked; safely remuxed audio-only (`-map 0:a:0 -vn -c:a copy -movflags +faststart`) in `0.06 s` (`-4.1%` size, 0 video streams) |
| **Unicode & bracket literal path** (`03_unicode_[BWV 988]_(Aria_è_Fine)_テスト.flac`) | Literal `Path::exists()` matched ahead of glob expansion; UTF-8-safe truncated `.tmp` stem committed cleanly in `0.11 s` |
| **Idempotent resume (`skip`)** across 248 files / 8.26 GB (`-p archive`) | `248 skipped` in **`0.86 s`** wall-clock (`0.00 s` execution) |
| **Incremental update (`-u`)** across 248 files / 8.26 GB (`-p archive`) | `248 skipped` (`SkipUpToDate`) in **`0.60 s`** wall-clock (`0.00 s` execution) |

---

## 8. Reproducing Synthetic Concurrency Tuning on Your Hardware

To benchmark concurrency scaling, Tail Optimization, and adaptive PCM I/O capping on your own machine without downloading external datasets, run the built-in synthetic tuning harness (`ffbach-testkit`, generates deterministic `lavfi` fixtures locally):

```bash
cargo run --release -p ffbach-testkit --bin ffbach-tune -- --runs 2
```

Reference median wall-clock timings on the same 16-thread Windows machine (`ffmpeg 9.1` with `libsoxr`):

| Synthetic Workload | Baseline: Sequential (`-j 1` `ffmpeg`) | **`ffbach` (`auto`)** | **`ffbach` Speed** | **Speedup** |
|---|---:|---:|---:|---:|
| **Mixed batch → FLAC 48 kHz** (`libsoxr` + FLAC L8, 18 files / 120s) | `1.268 s` (`94.8×` RT) | **`0.263 s`** (16 workers) | **`457.7×` RT** | **`4.83×`** |
| **Hi-Res 96 kHz / 24-bit → FLAC 48 kHz** (4 files / 80s, tail-heavy) | `0.409 s` (`195.6×` RT) | **`0.133 s`** (`dynamic_tail`) | **`602.4×` RT** | **`3.08×`** |
| **Local PCM WAV 24-bit → 16-bit** (12 files / 120s, I/O-bound) | `0.640 s` (`187.4×` RT) | **`0.154 s`** (capped at 8 workers) | **`778.1×` RT** | **`4.15×`** |

Notice the final row: on uncompressed local PCM I/O, `auto` caps concurrency at 8 workers instead of 16 (`0.154 s` vs `0.162 s` at `-j 16`), preventing storage queue contention from slowing down the batch.
