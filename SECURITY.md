# Security Policy

## Supported Versions

Security fixes are provided for the latest minor release on the `main` branch:

| Version | Supported |
| ------- | --------- |
| `0.1.x` | Yes       |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, report vulnerabilities privately using **GitHub Private Vulnerability Reporting**:

- Open a private advisory at: <https://github.com/LLLizard/ffbach/security/advisories/new>

When reporting an issue, please include as much of the following as possible:

- `ffbach` version (`ffbach --version`) and target platform (OS / architecture).
- `ffbach doctor` output (redacting any private file paths if needed).
- Minimal reproduction steps, input sample characteristics, or command arguments.
- Expected impact and any suggested mitigation.

We aim to acknowledge reports within 5 business days and coordinate a fix and disclosure timeline with the reporter once the issue is confirmed.

## Security Design & Scope

`ffbach` processes untrusted local audio files and invokes external `ffmpeg`/`ffprobe` binaries. Key built-in safeguards include:

- **No shell interpolation:** External binaries are spawned directly via `Command` argument vectors with explicit `--` / `./` path disambiguation for relative paths starting with `-` or containing `:`.
- **Filesystem safety:** Recursive output path resolution blocks path traversal (`Component::Normal` validation), pre-flight checks reject output path collisions before encoding starts, and outputs are written atomically to `.ffbach.*.tmp.*` files before rename.
- **Memory safety:** `ffbach-core`, `ffbach` (`crates/ffbach-cli`), and `xtask` enforce `#![forbid(unsafe_code)]`. `unsafe` is isolated solely to minimal OS process-supervision FFI in `ffbach-engine` (Win32 Job Objects).
- **Supply-chain checks:** CI enforces `cargo-deny` (licenses, bans, sources, advisories) and `cargo-audit` (RustSec) on every push and pull request.

### Out of Scope
- Vulnerabilities inside upstream `ffmpeg` or `ffprobe` codecs/demuxers themselves (please report those directly to the [FFmpeg project](https://ffmpeg.org/security.html) and update your local FFmpeg installation).
