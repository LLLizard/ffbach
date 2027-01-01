use std::fs;

use ffbach_engine::{FFMPEG_PATH_ENV, FFPROBE_PATH_ENV, PRESETS_PATH_ENV};
use tempfile::TempDir;

use crate::{assert_no_leftover_temps, ffbach_cmd, shared_fixtures};

#[test]
fn cli_s3_05_doctor_subcommand_reports_environment_and_detects_invalid_presets() {
    let work = TempDir::new().expect("temp workdir");
    let missing_presets = work.path().join("presets-missing.toml");

    // 1. Healthy environment without user presets.toml -> exit 0 and complete diagnostics.
    let ok_res = ffbach_cmd()
        .current_dir(work.path())
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg("doctor")
        .output()
        .expect("run ffbach doctor");
    let ok_stdout = String::from_utf8_lossy(&ok_res.stdout);
    let ok_stderr = String::from_utf8_lossy(&ok_res.stderr);
    assert!(
        ok_res.status.success(),
        "doctor failed:\nstdout:\n{ok_stdout}\nstderr:\n{ok_stderr}"
    );
    for needle in [
        "ffbach doctor",
        "ffmpeg",
        "ffprobe",
        "Capability cache:",
        "libsoxr",
        "libfdk_aac",
        "libopus",
        "libmp3lame",
        "CPU cores",
        "presets.toml not found",
        "Write permissions:",
        "Status: OK",
    ] {
        assert!(
            ok_stdout.contains(needle),
            "expected '{needle}' in doctor output:\n{ok_stdout}"
        );
    }

    // 2. Valid user presets.toml -> exit 0 and lists loaded custom preset.
    let valid_presets = work.path().join("presets-valid.toml");
    fs::write(
        &valid_presets,
        "[meeting_notes]\nformat = \"flac\"\nchannels = \"mono\"\nsample_rate = 16000\n",
    )
    .unwrap();
    let loaded_res = ffbach_cmd()
        .current_dir(work.path())
        .env(PRESETS_PATH_ENV, &valid_presets)
        .arg("doctor")
        .output()
        .expect("run ffbach doctor with valid presets.toml");
    let loaded_stdout = String::from_utf8_lossy(&loaded_res.stdout);
    assert!(loaded_res.status.success(), "stdout:\n{loaded_stdout}");
    assert!(
        loaded_stdout.contains("loaded 1 custom preset(s) [meeting_notes]"),
        "expected loaded custom preset in doctor output:\n{loaded_stdout}"
    );

    // 3. Invalid user presets.toml -> non-zero exit code with [FAIL] diagnostic.
    let bad_presets = work.path().join("presets-invalid.toml");
    fs::write(&bad_presets, "[broken]\nformat = \"wav\"\nbitrate = 128\n").unwrap();
    let fail_res = ffbach_cmd()
        .current_dir(work.path())
        .env(PRESETS_PATH_ENV, &bad_presets)
        .arg("doctor")
        .output()
        .expect("run ffbach doctor with invalid presets.toml");
    let fail_stdout = String::from_utf8_lossy(&fail_res.stdout);
    assert!(
        !fail_res.status.success(),
        "doctor must fail on invalid presets.toml:\n{fail_stdout}"
    );
    assert!(
        fail_stdout.contains("[FAIL] invalid presets.toml")
            && fail_stdout.contains("Status: FAILED"),
        "expected FAIL diagnostic in doctor output:\n{fail_stdout}"
    );
}

#[test]
fn missing_ffmpeg_binary_shows_doctor_hint() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let empty_bin = TempDir::new().expect("empty PATH dir");
    let src = work.path().join("track.wav");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &src).unwrap();

    let output = ffbach_cmd()
        .current_dir(work.path())
        .env("PATH", empty_bin.path())
        .args([src.to_str().unwrap(), "-f", "flac"])
        .output()
        .expect("run ffbach with empty PATH");

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "expected failure when ffmpeg is missing from PATH"
    );
    assert!(
        stderr.contains("PATH") && stderr.contains("ffbach doctor"),
        "expected friendly PATH + `ffbach doctor` hint in stderr, got:\n{stderr}"
    );
}

#[test]
fn missing_libsoxr_emits_single_global_warning_across_batch() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let fake_bin = TempDir::new().expect("fake bin dir");
    let fake_cache = TempDir::new().expect("fake cache dir");
    let out_dir = work.path().join("out");

    let src1 = work.path().join("track_a.wav");
    let src2 = work.path().join("track_b.wav");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &src1).unwrap();
    fs::copy(&fixtures.wav_16b_44k1_stereo, &src2).unwrap();

    let orig_path = std::env::var_os("PATH").expect("PATH must be set");
    #[cfg(windows)]
    let real_ffmpeg = std::env::split_paths(&orig_path)
        .map(|d| d.join("ffmpeg.exe"))
        .find(|p| p.is_file())
        .expect("locate real ffmpeg.exe on PATH");
    #[cfg(not(windows))]
    let real_ffmpeg = std::env::split_paths(&orig_path)
        .map(|d| d.join("ffmpeg"))
        .find(|p| p.is_file())
        .expect("locate real ffmpeg on PATH");

    #[cfg(windows)]
    {
        let wrapper = fake_bin.path().join("ffmpeg.cmd");
        let script = format!(
            "@echo off\r\n\
             if \"%~1\"==\"-hide_banner\" if \"%~2\"==\"-version\" (\r\n\
               echo ffmpeg version 7.0-no-soxr\r\n\
               echo configuration: --enable-libmp3lame --enable-libopus\r\n\
               exit /b 0\r\n\
             )\r\n\
             if \"%~1\"==\"-hide_banner\" if \"%~2\"==\"-encoders\" (\r\n\
               echo  ------\r\n\
               echo  A..... flac                 FLAC\r\n\
               echo  A..... pcm_s16le            PCM\r\n\
               exit /b 0\r\n\
             )\r\n\
             if \"%~1\"==\"-hide_banner\" if \"%~2\"==\"-filters\" (\r\n\
               echo  ... loudnorm          A-^>A       EBU R128 loudness normalization\r\n\
               exit /b 0\r\n\
             )\r\n\
             \"{}\" %*\r\n",
            real_ffmpeg.display()
        );
        fs::write(&wrapper, script).expect("write fake ffmpeg.cmd");
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let wrapper = fake_bin.path().join("ffmpeg");
        let script = format!(
            "#!/bin/sh\n\
             if [ \"$1\" = \"-hide_banner\" ] && [ \"$2\" = \"-version\" ]; then\n\
               echo \"ffmpeg version 7.0-no-soxr\"\n\
               echo \"configuration: --enable-libmp3lame --enable-libopus\"\n\
               exit 0\n\
             fi\n\
             if [ \"$1\" = \"-hide_banner\" ] && [ \"$2\" = \"-encoders\" ]; then\n\
               echo \" ------\"\n\
               echo \" A..... flac                 FLAC\"\n\
               echo \" A..... pcm_s16le            PCM\"\n\
               exit 0\n\
             fi\n\
             if [ \"$1\" = \"-hide_banner\" ] && [ \"$2\" = \"-filters\" ]; then\n\
               echo \" ... loudnorm          A->A       EBU R128 loudness normalization\"\n\
               exit 0\n\
             fi\n\
             exec \"{}\" \"$@\"\n",
            real_ffmpeg.display()
        );
        fs::write(&wrapper, script).expect("write fake ffmpeg sh");
        fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755))
            .expect("chmod +x fake ffmpeg");
    }

    let mut path_entries = vec![fake_bin.path().to_path_buf()];
    path_entries.extend(std::env::split_paths(&orig_path));
    let patched_path = std::env::join_paths(path_entries).expect("join patched PATH");

    let output = ffbach_cmd()
        .current_dir(work.path())
        .env("PATH", &patched_path)
        .env("XDG_CACHE_HOME", fake_cache.path())
        .args([
            src1.to_str().unwrap(),
            src2.to_str().unwrap(),
            "-f",
            "flac",
            "-r",
            "48k",
            "-o",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run ffbach with fake no-libsoxr ffmpeg");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "conversion without libsoxr must succeed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(out_dir.join("track_a.flac").is_file());
    assert!(out_dir.join("track_b.flac").is_file());
    assert_no_leftover_temps(&out_dir);

    let soxr_warning_count = stderr.matches("libsoxr is unavailable").count();
    assert_eq!(
        soxr_warning_count, 1,
        "expected libsoxr warning exactly once in stderr (no duplicate header or per-job spam), got {soxr_warning_count}:\n{stderr}"
    );
}

#[test]
fn cli_e2e_linear_non_tty_telemetry_and_no_ansi() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let out_dir = work.path().join("out");

    let src1 = work.path().join("track_a.wav");
    let src2 = work.path().join("track_b.wav");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &src1).unwrap();
    fs::copy(&fixtures.hires_96k_24b_stereo_wav, &src2).unwrap();

    // Non-TTY piped execution with 2-pass `--loudnorm-linear` must emit deterministic linear
    // logs, rich telemetry (`MB`, `%`, `realtime`), and zero ANSI escape sequences.
    let output = ffbach_cmd()
        .current_dir(work.path())
        .args([
            src1.to_str().unwrap(),
            src2.to_str().unwrap(),
            "-f",
            "flac",
            "--loudnorm-linear",
            "-o",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run ffbach in non-TTY linear mode");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "linear non-TTY run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        !stdout.contains("\x1b[") && !stderr.contains("\x1b["),
        "non-TTY output must contain zero ANSI escape codes:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("[OK]") && stderr.contains("track_a.wav") && stderr.contains("track_b.wav"),
        "expected per-file linear completion logs on stderr:\nstderr:\n{stderr}\nstdout:\n{stdout}"
    );
    assert!(
        !stdout.contains("[OK]"),
        "expected stdout to stay clean of per-file [OK] logs ahead of --events jsonl:\n{stdout}"
    );
    assert!(
        stdout.contains("Done: 2 converted, 0 stream-copied, 0 skipped, 0 failed"),
        "expected final counts line on stdout:\n{stdout}"
    );
    assert!(
        stdout.contains("Time:") && stdout.contains("realtime"),
        "expected wall-clock time and Nx realtime speed on stdout:\n{stdout}"
    );
    assert!(
        stdout.contains("Size:")
            && (stdout.contains(" KB")
                || stdout.contains(" MB")
                || stdout.contains(" GB")
                || stdout.contains(" B"))
            && stdout.contains('%'),
        "expected unified byte-size unit and % disk-space summary on stdout:\n{stdout}"
    );
    assert_no_leftover_temps(&out_dir);
}

#[test]
fn cli_e2e_quiet_mode_suppresses_output_except_errors() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let out_ok = work.path().join("out_ok");
    let out_err = work.path().join("out_err");

    let good = work.path().join("good.wav");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &good).unwrap();

    // 1. Successful `-q` run emits nothing on stdout or stderr.
    let ok_res = ffbach_cmd()
        .current_dir(work.path())
        .args([
            good.to_str().unwrap(),
            "-f",
            "flac",
            "-q",
            "-o",
            out_ok.to_str().unwrap(),
        ])
        .output()
        .expect("run ffbach -q on valid file");

    let ok_stdout = String::from_utf8_lossy(&ok_res.stdout);
    let ok_stderr = String::from_utf8_lossy(&ok_res.stderr);
    assert!(
        ok_res.status.success(),
        "quiet run failed:\nstdout:\n{ok_stdout}\nstderr:\n{ok_stderr}"
    );
    assert!(
        ok_stdout.trim().is_empty(),
        "expected empty stdout under -q on success, got:\n{ok_stdout}"
    );
    assert!(
        ok_stderr.trim().is_empty(),
        "expected empty stderr under -q on success, got:\n{ok_stderr}"
    );
    assert!(out_ok.join("good.flac").is_file());

    // 2. Failing `--quiet` run suppresses summary/logs on stdout but still reports root-cause error on stderr.
    let corrupt = work.path().join("corrupt.wav");
    fs::write(&corrupt, b"not a valid audio file").unwrap();

    let err_res = ffbach_cmd()
        .current_dir(work.path())
        .args([
            good.to_str().unwrap(),
            corrupt.to_str().unwrap(),
            "-f",
            "flac",
            "--quiet",
            "-o",
            out_err.to_str().unwrap(),
        ])
        .output()
        .expect("run ffbach --quiet with corrupt file");

    let err_stdout = String::from_utf8_lossy(&err_res.stdout);
    let err_stderr = String::from_utf8_lossy(&err_res.stderr);
    assert!(
        !err_res.status.success(),
        "expected non-zero exit with corrupt input under --quiet"
    );
    assert!(
        err_stdout.trim().is_empty(),
        "expected empty stdout under --quiet even with mixed errors, got:\n{err_stdout}"
    );
    assert!(
        err_stderr.contains("Errors (1):") && err_stderr.contains("corrupt.wav"),
        "expected concise error report on stderr under --quiet, got:\n{err_stderr}"
    );
    assert!(
        !err_stderr.contains("\x1b["),
        "expected zero ANSI escapes under --quiet, got:\n{err_stderr}"
    );
}

#[test]
fn cli_completions_all_shells_and_invalid_shell() {
    let shells = [
        (
            "powershell",
            "Register-ArgumentCompleter",
            ["--deep", "--format", "--loudnorm-linear"],
        ),
        (
            "bash",
            "_ffbach()",
            ["--deep", "--format", "--loudnorm-linear"],
        ),
        (
            "zsh",
            "#compdef ffbach",
            ["--deep", "--format", "--loudnorm-linear"],
        ),
        (
            "fish",
            "complete -c ffbach",
            ["-l deep", "-l format", "-l loudnorm-linear"],
        ),
    ];

    for (shell, marker, flags) in shells {
        let out = ffbach_cmd()
            .args(["completions", shell])
            .output()
            .unwrap_or_else(|e| panic!("failed to run ffbach completions {shell}: {e}"));
        let stdout = String::from_utf8(out.stdout)
            .unwrap_or_else(|e| panic!("non-UTF-8 completion script for {shell}: {e}"));
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "ffbach completions {shell} failed:\nstderr:\n{stderr}"
        );
        assert!(
            stderr.is_empty(),
            "expected empty stderr for completions {shell}, got:\n{stderr}"
        );
        assert!(
            !stdout.is_empty() && !stdout.contains('\x1b'),
            "completions {shell} must emit non-empty ANSI-free script"
        );
        assert!(
            stdout.contains(marker),
            "expected marker '{marker}' in completions {shell}"
        );
        for token in ["convert", "info", "doctor", "completions"]
            .into_iter()
            .chain(flags)
        {
            assert!(
                stdout.contains(token),
                "expected '{token}' in completions {shell}"
            );
        }
    }

    // Missing or unsupported shell must fail cleanly with non-zero exit code.
    for invalid in [&["completions"][..], &["completions", "elvish"][..]] {
        let out = ffbach_cmd()
            .args(invalid)
            .output()
            .expect("run invalid completions");
        assert!(
            !out.status.success(),
            "expected non-zero exit for {invalid:?}"
        );
    }
}

#[test]
fn cli_pre03_env_binary_overrides_across_convert_info_deep_and_doctor() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let empty_bin = TempDir::new().expect("empty PATH dir");
    let missing_presets = work.path().join("presets-missing.toml");

    let orig_path = std::env::var_os("PATH").expect("PATH must be set");
    #[cfg(windows)]
    let real_ffmpeg = std::env::split_paths(&orig_path)
        .map(|d| d.join("ffmpeg.exe"))
        .find(|p| p.is_file())
        .expect("locate real ffmpeg.exe on PATH");
    #[cfg(not(windows))]
    let real_ffmpeg = std::env::split_paths(&orig_path)
        .map(|d| d.join("ffmpeg"))
        .find(|p| p.is_file())
        .expect("locate real ffmpeg on PATH");

    let src_wav = work.path().join("track.wav");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &src_wav).unwrap();

    // 1. With PATH emptied and FFBACH_FFMPEG_PATH set, `doctor` resolves ffmpeg AND auto-derives
    //    sibling ffprobe, while printing version, OS/arch, and active FFBACH_* overrides.
    let doc_ok = ffbach_cmd()
        .current_dir(work.path())
        .env("PATH", empty_bin.path())
        .env(FFMPEG_PATH_ENV, &real_ffmpeg)
        .env_remove(FFPROBE_PATH_ENV)
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg("doctor")
        .output()
        .expect("run ffbach doctor with FFBACH_FFMPEG_PATH");
    let doc_stdout = String::from_utf8_lossy(&doc_ok.stdout);
    assert!(
        doc_ok.status.success(),
        "doctor with FFBACH_FFMPEG_PATH must succeed:\nstdout:\n{doc_stdout}\nstderr:\n{}",
        String::from_utf8_lossy(&doc_ok.stderr)
    );
    let expected_target = format!(
        "{} ({}/{})",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    assert!(
        doc_stdout.contains(&expected_target),
        "expected version + target '{expected_target}' in doctor output:\n{doc_stdout}"
    );
    assert!(
        doc_stdout.contains("FFBACH_FFMPEG_PATH"),
        "expected active FFBACH_FFMPEG_PATH in doctor output:\n{doc_stdout}"
    );
    assert!(
        doc_stdout.contains("[OK]   ffmpeg") && doc_stdout.contains("[OK]   ffprobe"),
        "expected both ffmpeg and sibling ffprobe OK in doctor output:\n{doc_stdout}"
    );

    // 2. `convert` succeeds with empty PATH via FFBACH_FFMPEG_PATH (verifying resolved binary is
    //    passed to FfmpegAudioEngine::with_binary).
    let out_dir = work.path().join("out");
    let conv = ffbach_cmd()
        .current_dir(work.path())
        .env("PATH", empty_bin.path())
        .env(FFMPEG_PATH_ENV, &real_ffmpeg)
        .env_remove(FFPROBE_PATH_ENV)
        .args([
            src_wav.to_str().unwrap(),
            "-f",
            "flac",
            "-o",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run convert with FFBACH_FFMPEG_PATH");
    assert!(
        conv.status.success(),
        "convert with FFBACH_FFMPEG_PATH must succeed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&conv.stdout),
        String::from_utf8_lossy(&conv.stderr)
    );
    assert!(out_dir.join("track.flac").is_file());

    // 3. `info` on an exotic container (.mka -> ffprobe fallback) succeeds with empty PATH by
    //    auto-deriving sibling ffprobe next to FFBACH_FFMPEG_PATH.
    let exotic_mka = work.path().join("track.mka");
    let mk_mka = std::process::Command::new(&real_ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(&fixtures.opus_48k_mono)
        .args(["-c:a", "copy"])
        .arg(&exotic_mka)
        .status()
        .expect("remux opus fixture into .mka");
    assert!(mk_mka.success(), "remuxing opus to .mka must succeed");

    let info_mkv = ffbach_cmd()
        .current_dir(work.path())
        .env("PATH", empty_bin.path())
        .env(FFMPEG_PATH_ENV, &real_ffmpeg)
        .env_remove(FFPROBE_PATH_ENV)
        .args(["info", exotic_mka.to_str().unwrap(), "--json"])
        .output()
        .expect("run info on mka with sibling ffprobe");
    let info_stdout = String::from_utf8_lossy(&info_mkv.stdout);
    assert!(
        info_mkv.status.success(),
        "info on mka with sibling ffprobe must succeed:\nstdout:\n{info_stdout}\nstderr:\n{}",
        String::from_utf8_lossy(&info_mkv.stderr)
    );
    assert!(
        info_stdout.contains("FfprobeFallback"),
        "expected ffprobe fallback probe in info JSON:\n{info_stdout}"
    );

    // 4. `info --deep` succeeds with empty PATH via FFBACH_FFMPEG_PATH.
    let info_deep = ffbach_cmd()
        .current_dir(work.path())
        .env("PATH", empty_bin.path())
        .env(FFMPEG_PATH_ENV, &real_ffmpeg)
        .env_remove(FFPROBE_PATH_ENV)
        .args(["info", src_wav.to_str().unwrap(), "--deep", "--json"])
        .output()
        .expect("run info --deep with FFBACH_FFMPEG_PATH");
    assert!(
        info_deep.status.success(),
        "info --deep with FFBACH_FFMPEG_PATH must succeed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&info_deep.stdout),
        String::from_utf8_lossy(&info_deep.stderr)
    );

    // 5. Explicit FFBACH_FFPROBE_PATH takes precedence over sibling auto-derivation.
    let missing_ffprobe = work.path().join("explicit-missing-ffprobe");
    let doc_override = ffbach_cmd()
        .current_dir(work.path())
        .env("PATH", empty_bin.path())
        .env(FFMPEG_PATH_ENV, &real_ffmpeg)
        .env(FFPROBE_PATH_ENV, &missing_ffprobe)
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg("doctor")
        .output()
        .expect("run doctor with explicit FFBACH_FFPROBE_PATH");
    let doc_ov_stdout = String::from_utf8_lossy(&doc_override.stdout);
    assert!(
        doc_ov_stdout.contains("FFBACH_FFPROBE_PATH")
            && doc_ov_stdout.contains("[WARN] ffprobe  not found"),
        "expected explicit FFBACH_FFPROBE_PATH override to take precedence:\n{doc_ov_stdout}"
    );

    // 6. Missing ffmpeg in `doctor` reports OS-specific install hints.
    let doc_missing = ffbach_cmd()
        .current_dir(work.path())
        .env("PATH", empty_bin.path())
        .env_remove(FFMPEG_PATH_ENV)
        .env_remove(FFPROBE_PATH_ENV)
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg("doctor")
        .output()
        .expect("run doctor without ffmpeg");
    assert!(!doc_missing.status.success());
    let doc_missing_stdout = String::from_utf8_lossy(&doc_missing.stdout);
    #[cfg(windows)]
    assert!(
        doc_missing_stdout.contains("Install FFmpeg (Windows):")
            && doc_missing_stdout.contains("winget install Gyan.FFmpeg"),
        "expected Windows install hints in doctor output:\n{doc_missing_stdout}"
    );
    #[cfg(target_os = "linux")]
    assert!(
        doc_missing_stdout.contains("Install FFmpeg (Linux):")
            && doc_missing_stdout.contains("sudo apt install ffmpeg"),
        "expected Linux install hints in doctor output:\n{doc_missing_stdout}"
    );
}

#[test]
fn cli_pre03_preflight_encoder_and_loudnorm_guard_fails_fast() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let fake_bin = TempDir::new().expect("fake bin dir");

    let src = work.path().join("track.wav");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &src).unwrap();

    #[cfg(windows)]
    let fake_ffmpeg = {
        let wrapper = fake_bin.path().join("ffmpeg.cmd");
        let script = "\
@echo off\r\n\
if \"%~1\"==\"-hide_banner\" if \"%~2\"==\"-version\" (\r\n\
  echo ffmpeg version 7.1-minimal\r\n\
  echo configuration: --enable-libsoxr\r\n\
  exit /b 0\r\n\
)\r\n\
if \"%~1\"==\"-hide_banner\" if \"%~2\"==\"-encoders\" (\r\n\
  echo  ------\r\n\
  echo  A..... flac                 FLAC\r\n\
  echo  A..... pcm_s16le            PCM\r\n\
  exit /b 0\r\n\
)\r\n\
if \"%~1\"==\"-hide_banner\" if \"%~2\"==\"-filters\" (\r\n\
  echo  TS. aresample         A-^>A       Resample audio data.\r\n\
  exit /b 0\r\n\
)\r\n\
echo WORKER_SHOULD_NOT_SPAWN 1>&2\r\n\
exit /b 99\r\n";
        fs::write(&wrapper, script).expect("write minimal fake ffmpeg.cmd");
        wrapper
    };

    #[cfg(unix)]
    let fake_ffmpeg = {
        use std::os::unix::fs::PermissionsExt;
        let wrapper = fake_bin.path().join("ffmpeg");
        let script = "\
#!/bin/sh\n\
if [ \"$1\" = \"-hide_banner\" ] && [ \"$2\" = \"-version\" ]; then\n\
  echo \"ffmpeg version 7.1-minimal\"\n\
  echo \"configuration: --enable-libsoxr\"\n\
  exit 0\n\
fi\n\
if [ \"$1\" = \"-hide_banner\" ] && [ \"$2\" = \"-encoders\" ]; then\n\
  echo \" ------\"\n\
  echo \" A..... flac                 FLAC\"\n\
  echo \" A..... pcm_s16le            PCM\"\n\
  exit 0\n\
fi\n\
if [ \"$1\" = \"-hide_banner\" ] && [ \"$2\" = \"-filters\" ]; then\n\
  echo \" TS. aresample         A->A       Resample audio data.\"\n\
  exit 0\n\
fi\n\
echo \"WORKER_SHOULD_NOT_SPAWN\" >&2\n\
exit 99\n";
        fs::write(&wrapper, script).expect("write minimal fake ffmpeg sh");
        fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755))
            .expect("chmod +x fake ffmpeg");
        wrapper
    };

    // 1. Missing `libopus` encoder fails fast before spawning workers.
    let out_opus = work.path().join("out_opus");
    let opus_res = ffbach_cmd()
        .current_dir(work.path())
        .env(FFMPEG_PATH_ENV, &fake_ffmpeg)
        .args([
            src.to_str().unwrap(),
            "-f",
            "opus",
            "-o",
            out_opus.to_str().unwrap(),
        ])
        .output()
        .expect("run convert -f opus with minimal ffmpeg");
    let opus_stderr = String::from_utf8_lossy(&opus_res.stderr);
    assert!(!opus_res.status.success());
    assert!(
        opus_stderr.contains("libopus") && opus_stderr.contains("ffbach doctor"),
        "expected missing libopus + doctor hint, got:\n{opus_stderr}"
    );
    assert!(
        !opus_stderr.contains("WORKER_SHOULD_NOT_SPAWN"),
        "preflight must fail before spawning ffmpeg workers:\n{opus_stderr}"
    );
    assert!(!out_opus.exists());

    // 2. Missing `loudnorm` filter fails fast before spawning workers.
    let out_ln = work.path().join("out_ln");
    let ln_res = ffbach_cmd()
        .current_dir(work.path())
        .env(FFMPEG_PATH_ENV, &fake_ffmpeg)
        .args([
            src.to_str().unwrap(),
            "-f",
            "wav",
            "--loudnorm",
            "-o",
            out_ln.to_str().unwrap(),
        ])
        .output()
        .expect("run convert --loudnorm with minimal ffmpeg");
    let ln_stderr = String::from_utf8_lossy(&ln_res.stderr);
    assert!(!ln_res.status.success());
    assert!(
        ln_stderr.contains("loudnorm") && ln_stderr.contains("ffbach doctor"),
        "expected missing loudnorm + doctor hint, got:\n{ln_stderr}"
    );
    assert!(
        !ln_stderr.contains("WORKER_SHOULD_NOT_SPAWN"),
        "preflight must fail before spawning ffmpeg workers:\n{ln_stderr}"
    );
    assert!(!out_ln.exists());

    // 3. StreamCopyFile (WAV -> WAV matching specs) still succeeds without spawning ffmpeg.
    let out_copy = work.path().join("out_copy");
    let copy_res = ffbach_cmd()
        .current_dir(work.path())
        .env(FFMPEG_PATH_ENV, &fake_ffmpeg)
        .args([
            src.to_str().unwrap(),
            "-f",
            "wav",
            "-o",
            out_copy.to_str().unwrap(),
        ])
        .output()
        .expect("run stream-copy wav with minimal ffmpeg");
    assert!(
        copy_res.status.success(),
        "stream-copy WAV should succeed without spawning ffmpeg:\nstderr:\n{}",
        String::from_utf8_lossy(&copy_res.stderr)
    );
    assert!(out_copy.join("track.wav").is_file());
}

#[test]
fn cli_e2e_no_color_and_clicolor_force_semantics() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let src = work.path().join("track.wav");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &src).unwrap();

    // 1. CLICOLOR_FORCE=1 enables ANSI colors on non-TTY human outputs (convert summary + linear
    //    logs, info table, presets) while NEVER polluting machine formats like `info --json`.
    let out_forced = work.path().join("out_forced");
    let conv_forced = ffbach_cmd()
        .current_dir(work.path())
        .env_remove("NO_COLOR")
        .env("CLICOLOR_FORCE", "1")
        .args([
            src.to_str().unwrap(),
            "-f",
            "flac",
            "-o",
            out_forced.to_str().unwrap(),
        ])
        .output()
        .expect("run convert with CLICOLOR_FORCE=1");
    let forced_stdout = String::from_utf8_lossy(&conv_forced.stdout);
    let forced_stderr = String::from_utf8_lossy(&conv_forced.stderr);
    assert!(
        conv_forced.status.success(),
        "stdout:\n{forced_stdout}\nstderr:\n{forced_stderr}"
    );
    assert!(
        forced_stdout.contains("\x1b["),
        "expected ANSI in convert summary under CLICOLOR_FORCE=1:\n{forced_stdout}"
    );
    assert!(
        forced_stderr.contains("\x1b[") && forced_stderr.contains("[OK]"),
        "expected ANSI in linear stderr log under CLICOLOR_FORCE=1:\n{forced_stderr}"
    );

    let info_json = ffbach_cmd()
        .current_dir(work.path())
        .env_remove("NO_COLOR")
        .env("CLICOLOR_FORCE", "1")
        .args(["info", src.to_str().unwrap(), "--json"])
        .output()
        .expect("run info --json with CLICOLOR_FORCE=1");
    let info_json_stdout = String::from_utf8_lossy(&info_json.stdout);
    assert!(info_json.status.success());
    assert!(
        !info_json_stdout.contains("\x1b["),
        "info --json must NEVER contain ANSI even with CLICOLOR_FORCE=1:\n{info_json_stdout}"
    );
    serde_json::from_str::<serde_json::Value>(&info_json_stdout)
        .expect("info --json must remain valid JSON under CLICOLOR_FORCE=1");

    // 2. Empty NO_COLOR="" is ignored per no-color.org (CLICOLOR_FORCE=1 still takes effect).
    let presets_empty_no_color = ffbach_cmd()
        .current_dir(work.path())
        .env("NO_COLOR", "")
        .env("CLICOLOR_FORCE", "1")
        .arg("presets")
        .output()
        .expect("run presets with NO_COLOR='' CLICOLOR_FORCE=1");
    let presets_stdout = String::from_utf8_lossy(&presets_empty_no_color.stdout);
    assert!(presets_empty_no_color.status.success());
    assert!(
        presets_stdout.contains("\x1b["),
        "empty NO_COLOR='' must not suppress CLICOLOR_FORCE=1:\n{presets_stdout}"
    );

    // 3. Non-empty NO_COLOR=1 overrides CLICOLOR_FORCE=1 and strips all ANSI escapes.
    let presets_no_color = ffbach_cmd()
        .current_dir(work.path())
        .env("NO_COLOR", "1")
        .env("CLICOLOR_FORCE", "1")
        .arg("presets")
        .output()
        .expect("run presets with NO_COLOR=1 CLICOLOR_FORCE=1");
    let presets_plain = String::from_utf8_lossy(&presets_no_color.stdout);
    assert!(presets_no_color.status.success());
    assert!(
        !presets_plain.contains("\x1b["),
        "non-empty NO_COLOR=1 must override CLICOLOR_FORCE=1:\n{presets_plain}"
    );

    // 4. CLICOLOR_FORCE=0 does not enable color on non-TTY streams.
    let presets_force_zero = ffbach_cmd()
        .current_dir(work.path())
        .env_remove("NO_COLOR")
        .env("CLICOLOR_FORCE", "0")
        .arg("presets")
        .output()
        .expect("run presets with CLICOLOR_FORCE=0");
    let presets_zero_stdout = String::from_utf8_lossy(&presets_force_zero.stdout);
    assert!(presets_force_zero.status.success());
    assert!(
        !presets_zero_stdout.contains("\x1b["),
        "CLICOLOR_FORCE=0 must not enable ANSI on non-TTY:\n{presets_zero_stdout}"
    );
}

#[cfg(unix)]
#[test]
fn cli_e2e_stdin_cancellation_exits_130() {
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    let work = TempDir::new().expect("temp workdir");
    let bin = env!("CARGO_BIN_EXE_ffbach");

    for args in [&["-", "-f", "flac"][..], &["info", "-"][..]] {
        let mut child = Command::new(bin)
            .current_dir(work.path())
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("failed to spawn ffbach {args:?}: {e}"));

        // Keep child's stdin open so ffbach blocks waiting for newline-separated paths.
        let _open_stdin = child.stdin.take().expect("piped stdin");
        std::thread::sleep(Duration::from_millis(150));

        let pid = child.id().to_string();
        let kill_status = Command::new("kill")
            .args(["-TERM", &pid])
            .status()
            .expect("send SIGTERM to ffbach waiting on stdin");
        assert!(kill_status.success(), "kill -TERM failed for pid {pid}");

        let deadline = Instant::now() + Duration::from_secs(5);
        let status = loop {
            if let Some(st) = child.try_wait().expect("try_wait ffbach") {
                break st;
            }
            assert!(
                Instant::now() < deadline,
                "ffbach {args:?} hung after SIGTERM while reading stdin"
            );
            std::thread::sleep(Duration::from_millis(20));
        };

        let output = child.wait_with_output().expect("collect output");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            status.code(),
            Some(130),
            "expected exit code 130 on SIGTERM for {args:?}, got {status:?}; stderr:\n{stderr}"
        );
        assert!(
            stderr.contains("Interrupted"),
            "expected Interrupted message on stderr for {args:?}, got:\n{stderr}"
        );
    }
}

#[test]
fn cli_e2e_s5_03_events_jsonl_streams_valid_ndjson_with_summary() {
    use ffbach_core::{EVENT_STREAM_SCHEMA_VERSION, EventPayload, parse_event_jsonl_line};

    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let out_mixed = work.path().join("out_mixed");
    fs::create_dir_all(&out_mixed).unwrap();

    // 1. Mixed batch with --events jsonl + CLICOLOR_FORCE=1:
    //    - conv.wav: 2-pass --loudnorm-linear conversion to FLAC (emits pass 1 & pass 2 progress)
    //    - skip.wav: existing destination skipped
    //    - corrupt.wav: invalid audio triggering preflight JobFailed
    let conv_src = work.path().join("conv.wav");
    let skip_src = work.path().join("skip.wav");
    let corrupt_src = work.path().join("corrupt.wav");
    fs::copy(&fixtures.hires_96k_24b_stereo_wav, &conv_src).unwrap();
    fs::copy(&fixtures.wav_16b_44k1_stereo, &skip_src).unwrap();
    fs::write(&corrupt_src, b"not a valid audio file").unwrap();
    fs::write(out_mixed.join("skip.flac"), b"existing output").unwrap();

    let mixed = ffbach_cmd()
        .current_dir(work.path())
        .env_remove("NO_COLOR")
        .env("CLICOLOR_FORCE", "1")
        .args([
            conv_src.to_str().unwrap(),
            skip_src.to_str().unwrap(),
            corrupt_src.to_str().unwrap(),
            "-f",
            "flac",
            "--loudnorm-linear",
            "--events",
            "jsonl",
            "-o",
            out_mixed.to_str().unwrap(),
        ])
        .output()
        .expect("run ffbach --events jsonl on mixed batch");

    let mixed_stdout = String::from_utf8(mixed.stdout).expect("NDJSON stdout must be valid UTF-8");
    let mixed_stderr = String::from_utf8_lossy(&mixed.stderr);

    assert!(
        !mixed.status.success(),
        "batch with corrupt file must exit non-zero"
    );
    assert!(
        !mixed_stdout.contains("\x1b["),
        "NDJSON stdout must NEVER contain ANSI even under CLICOLOR_FORCE=1:\n{mixed_stdout}"
    );
    assert!(
        !mixed_stdout.contains("Done:")
            && !mixed_stdout.contains("Hint:")
            && !mixed_stdout.contains("[OK]"),
        "NDJSON stdout must contain no human summary or status lines:\n{mixed_stdout}"
    );

    let lines: Vec<&str> = mixed_stdout.lines().collect();
    assert!(
        lines.len() >= 6,
        "expected full lifecycle NDJSON records, got {} lines:\n{mixed_stdout}",
        lines.len()
    );

    let records: Vec<_> = lines
        .iter()
        .map(|line| {
            let rec = parse_event_jsonl_line(line)
                .unwrap_or_else(|e| panic!("invalid NDJSON line ({e}): {line}"));
            assert_eq!(rec.schema_version, EVENT_STREAM_SCHEMA_VERSION);
            rec
        })
        .collect();

    assert!(
        matches!(
            records.first().map(|r| &r.payload),
            Some(EventPayload::BatchStarted { total_jobs: 3, .. })
        ),
        "first NDJSON record must be batch_started with total_jobs=3, got {:?}",
        records.first()
    );

    let mut saw_started = false;
    let mut saw_pass1 = false;
    let mut saw_pass2 = false;
    let mut completed_bytes = None;
    let mut saw_skipped = false;
    let mut saw_failed = false;

    for rec in &records {
        match &rec.payload {
            EventPayload::JobStarted {
                source,
                destination,
                ..
            } if source.ends_with("conv.wav") && destination.ends_with("conv.flac") => {
                saw_started = true;
            }
            EventPayload::JobProgress { pass: 1, .. } => saw_pass1 = true,
            EventPayload::JobProgress { pass: 2, .. } => saw_pass2 = true,
            EventPayload::JobCompleted { output_bytes, .. } => {
                completed_bytes = *output_bytes;
            }
            EventPayload::JobSkipped { reason, .. } if reason.contains("already exists") => {
                saw_skipped = true;
            }
            EventPayload::JobFailed { error, .. } if !error.is_empty() => {
                saw_failed = true;
            }
            _ => {}
        }
    }

    let expected_flac_len = fs::metadata(out_mixed.join("conv.flac"))
        .expect("conv.flac must exist")
        .len();
    assert!(
        saw_started,
        "missing job_started for conv.wav:\n{mixed_stdout}"
    );
    assert!(saw_pass1, "missing pass 1 job_progress:\n{mixed_stdout}");
    assert!(saw_pass2, "missing pass 2 job_progress:\n{mixed_stdout}");
    assert_eq!(
        completed_bytes,
        Some(expected_flac_len),
        "job_completed output_bytes must match written file size"
    );
    assert!(saw_skipped, "missing job_skipped:\n{mixed_stdout}");
    assert!(saw_failed, "missing job_failed:\n{mixed_stdout}");

    match records.last().map(|r| &r.payload) {
        Some(EventPayload::BatchFinished { summary }) => {
            assert_eq!(summary.total, 3);
            assert_eq!(summary.converted, 1);
            assert_eq!(summary.stream_copied, 0);
            assert_eq!(summary.skipped, 1);
            assert_eq!(summary.failed, 1);
            assert!(summary.input_bytes > 0);
            assert_eq!(summary.output_bytes, expected_flac_len);
        }
        other => panic!("last NDJSON record must be batch_finished, got {other:?}"),
    }

    assert!(
        mixed_stderr.contains("Errors (1):") && mixed_stderr.contains("corrupt.wav"),
        "expected error summary on stderr:\n{mixed_stderr}"
    );
    assert!(
        !mixed_stderr.contains("[OK]") && !mixed_stderr.contains("[SKIP]"),
        "stderr must not emit redundant linear [OK]/[SKIP] lines in --events jsonl mode:\n{mixed_stderr}"
    );
    assert_no_leftover_temps(&out_mixed);

    // 2. Clean stream-copy run with --events jsonl --quiet:
    //    stdout still emits full NDJSON stream and stderr is completely empty.
    let out_copy = work.path().join("out_copy");
    let copy_run = ffbach_cmd()
        .current_dir(work.path())
        .args([
            skip_src.to_str().unwrap(),
            "-f",
            "wav",
            "--events",
            "jsonl",
            "--quiet",
            "-o",
            out_copy.to_str().unwrap(),
        ])
        .output()
        .expect("run ffbach --events jsonl --quiet for stream-copy");

    let copy_stdout = String::from_utf8(copy_run.stdout).expect("UTF-8 NDJSON stdout");
    let copy_stderr = String::from_utf8_lossy(&copy_run.stderr);
    assert!(
        copy_run.status.success(),
        "stream-copy --events jsonl --quiet failed:\nstdout:\n{copy_stdout}\nstderr:\n{copy_stderr}"
    );
    assert!(
        copy_stderr.trim().is_empty(),
        "expected completely empty stderr on clean --events jsonl --quiet run, got:\n{copy_stderr}"
    );
    let copy_records: Vec<_> = copy_stdout
        .lines()
        .map(|l| parse_event_jsonl_line(l).expect("valid NDJSON line"))
        .collect();
    assert!(matches!(
        copy_records.first().map(|r| &r.payload),
        Some(EventPayload::BatchStarted { total_jobs: 1, .. })
    ));
    match copy_records.last().map(|r| &r.payload) {
        Some(EventPayload::BatchFinished { summary }) => {
            assert_eq!(summary.total, 1);
            assert_eq!(summary.converted, 0);
            assert_eq!(summary.stream_copied, 1);
            assert_eq!(summary.skipped, 0);
            assert_eq!(summary.failed, 0);
        }
        other => panic!("expected batch_finished summary, got {other:?}"),
    }
    assert!(out_copy.join("skip.wav").is_file());
    assert_no_leftover_temps(&out_copy);

    // 3. --events jsonl conflicts with --dry-run (prevents corrupting NDJSON stdout).
    let conflict = ffbach_cmd()
        .current_dir(work.path())
        .args([skip_src.to_str().unwrap(), "--events", "jsonl", "--dry-run"])
        .output()
        .expect("run conflicting --events jsonl --dry-run");
    assert!(!conflict.status.success());
    assert!(
        conflict.stdout.is_empty(),
        "conflicting invocation must leave stdout empty"
    );
}
