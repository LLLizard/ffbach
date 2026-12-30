use std::fs;

use ffbach_core::CaseSensitivity;
use ffbach_testkit::{decoded_audio_md5, ffprobe_json, shared_e2e_suite};
use tempfile::TempDir;

use crate::{assert_no_leftover_temps, audio_stream, ffbach_cmd, shared_fixtures};

#[test]
fn empty_invocation_prints_help_and_exits_zero() {
    let work = TempDir::new().expect("temp workdir");
    let output = ffbach_cmd()
        .current_dir(work.path())
        .output()
        .expect("run ffbach");

    assert!(output.status.success(), "empty invocation must exit 0");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("Usage:") && stdout.contains("--format"),
        "expected concise CLI help on stdout, got:\n{stdout}"
    );
    assert!(
        !work.path().join("out").exists(),
        "empty invocation must not create ./out"
    );
}

#[test]
fn flag_without_positional_inputs_scans_current_directory() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    fs::copy(
        &fixtures.wav_16b_44k1_stereo,
        work.path().join("cwd_track.wav"),
    )
    .unwrap();

    let output = ffbach_cmd()
        .current_dir(work.path())
        .args(["-f", "flac"])
        .output()
        .expect("run ffbach -f flac in cwd");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "expected success; stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("1 converted"), "stdout:\n{stdout}");
    assert!(work.path().join("out/cwd_track.flac").is_file());
    assert_no_leftover_temps(&work.path().join("out"));
}

#[test]
fn single_file_flac_24b_48k_mono_verified_by_ffprobe() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let out_dir = work.path().join("out");

    let output = ffbach_cmd()
        .arg(&fixtures.hires_96k_24b_stereo_wav)
        .args(["-f", "flac", "-r", "48", "--bits", "24", "-m", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run ffbach");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "expected success; stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("1 converted"), "stdout:\n{stdout}");

    let out_file = out_dir.join("short_hires_96k_24b_stereo.flac");
    assert!(out_file.is_file(), "expected output FLAC at {out_file:?}");
    assert_no_leftover_temps(&out_dir);

    let probed = ffprobe_json(&out_file).expect("ffprobe output FLAC");
    let stream = audio_stream(&probed);
    assert_eq!(stream["codec_name"], "flac");
    assert_eq!(stream["sample_rate"], "48000");
    assert_eq!(stream["channels"], 1);
    assert_eq!(stream["bits_per_raw_sample"], "24");
}

#[test]
fn comma_rate_and_m4a_format_alias() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let out_dir = work.path().join("out");

    let output = ffbach_cmd()
        .arg(&fixtures.wav_32f_48k_stereo)
        .args(["-f", "m4a", "-r", "44,1", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run ffbach");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "expected success; stdout:\n{stdout}\nstderr:\n{stderr}"
    );

    let out_file = out_dir.join("short_wav_32f_48k_stereo.m4a");
    assert!(out_file.is_file(), "expected output M4A at {out_file:?}");
    assert_no_leftover_temps(&out_dir);

    let probed = ffprobe_json(&out_file).expect("ffprobe output M4A");
    let stream = audio_stream(&probed);
    assert_eq!(stream["codec_name"], "aac");
    assert_eq!(stream["sample_rate"], "44100");
    assert_eq!(stream["channels"], 2);
}

#[test]
fn directory_input_excludes_leftover_temps_and_respects_jobs() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let in_dir = work.path().join("in");
    let out_dir = work.path().join("out");
    fs::create_dir_all(&in_dir).unwrap();

    fs::copy(&fixtures.wav_16b_44k1_stereo, in_dir.join("clip_a.wav")).unwrap();
    fs::copy(&fixtures.wav_32f_48k_stereo, in_dir.join("clip_b.wav")).unwrap();
    // Stale leftover temp file with valid `.wav` extension must be excluded automatically.
    fs::write(in_dir.join(".ffbach.stale.9999.1.tmp.wav"), b"not audio").unwrap();

    let output = ffbach_cmd()
        .arg(&in_dir)
        .args(["-f", "flac", "-j", "2", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run ffbach");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "expected success; stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("2 converted"), "stdout:\n{stdout}");
    assert!(stdout.contains("0 failed"), "stdout:\n{stdout}");

    assert!(out_dir.join("clip_a.flac").is_file());
    assert!(out_dir.join("clip_b.flac").is_file());
    let output_count = fs::read_dir(&out_dir).unwrap().count();
    assert_eq!(output_count, 2, "stale temp file must not produce output");
    assert_no_leftover_temps(&out_dir);
}

#[test]
fn stream_copy_vs_force_reencode_and_debug() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let copy_out = work.path().join("copy_out");
    let reencode_out = work.path().join("reencode_out");

    // Matching WAV 16-bit -> WAV uses StreamCopyFile by default.
    let copy_res = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-f", "wav", "-o"])
        .arg(&copy_out)
        .output()
        .expect("run stream copy");
    let copy_stdout = String::from_utf8_lossy(&copy_res.stdout);
    assert!(copy_res.status.success(), "stdout:\n{copy_stdout}");
    assert!(
        copy_stdout.contains("1 stream-copied"),
        "expected stream copy, got:\n{copy_stdout}"
    );

    let copied_file = copy_out.join("short_wav_16b_44k1_stereo.wav");
    assert_eq!(
        decoded_audio_md5(&fixtures.wav_16b_44k1_stereo, None).unwrap(),
        decoded_audio_md5(&copied_file, None).unwrap()
    );

    // `--force-reencode --debug` forces FFmpeg execution and logs the full command on stderr.
    let reencode_res = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-f", "wav", "--force-reencode", "--debug", "-o"])
        .arg(&reencode_out)
        .output()
        .expect("run force reencode debug");
    let reencode_stdout = String::from_utf8_lossy(&reencode_res.stdout);
    let reencode_stderr = String::from_utf8_lossy(&reencode_res.stderr);
    assert!(
        reencode_res.status.success(),
        "stdout:\n{reencode_stdout}\nstderr:\n{reencode_stderr}"
    );
    assert!(
        reencode_stdout.contains("1 converted"),
        "expected forced conversion, got:\n{reencode_stdout}"
    );
    assert!(
        reencode_stderr.contains("[debug][job 1] command:")
            && reencode_stderr.contains("pcm_s16le")
            && reencode_stderr.contains("-rf64 auto"),
        "expected full ffmpeg command on stderr with --debug, got:\n{reencode_stderr}"
    );
    assert_no_leftover_temps(&reencode_out);
}

#[test]
fn preflight_and_concise_root_cause_errors() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");

    // 1. Unsupported format combination: `--bits 32f` on FLAC.
    let bits_out = work.path().join("bits_out");
    let bits_res = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-f", "flac", "--bits", "32f", "-o"])
        .arg(&bits_out)
        .output()
        .expect("run invalid bits");
    assert!(!bits_res.status.success());
    let bits_err = String::from_utf8_lossy(&bits_res.stderr);
    assert!(
        bits_err.contains("32f")
            && bits_err.contains("wav")
            && bits_err.contains("flac")
            && !bits_err.contains("Flac"),
        "expected concise --bits 32f error, got:\n{bits_err}"
    );
    assert!(!bits_out.exists(), "pre-flight error must not write output");

    // 2. Multichannel 6ch -> MP3 without `-m` must fail pre-flight with guidance.
    let mp3_out = work.path().join("mp3_out");
    let mp3_res = ffbach_cmd()
        .arg(&fixtures.multichannel_6ch_48k_wav)
        .args(["-f", "mp3", "-o"])
        .arg(&mp3_out)
        .output()
        .expect("run 6ch to mp3");
    assert!(!mp3_res.status.success());
    let mp3_err = String::from_utf8_lossy(&mp3_res.stderr);
    assert!(
        mp3_err.contains("MP3") && mp3_err.contains("6 channels"),
        "expected concise MP3 channel error, got:\n{mp3_err}"
    );
    assert!(!mp3_out.exists());

    // 3a. Exact output collision (`track.wav` + `track.flac` -> `out/track.mp3`) fails on all OSes.
    let coll_in_a = work.path().join("coll_a");
    let coll_in_b = work.path().join("coll_b");
    let coll_out = work.path().join("coll_out");
    fs::create_dir_all(&coll_in_a).unwrap();
    fs::create_dir_all(&coll_in_b).unwrap();
    let track_wav = coll_in_a.join("track.wav");
    let track_flac = coll_in_b.join("track.flac");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &track_wav).unwrap();
    fs::copy(&fixtures.hires_96k_24b_stereo_flac_cover, &track_flac).unwrap();

    let coll_res = ffbach_cmd()
        .arg(&track_wav)
        .arg(&track_flac)
        .args(["-f", "mp3", "-o"])
        .arg(&coll_out)
        .output()
        .expect("run exact collision check");
    assert!(!coll_res.status.success());
    let coll_err = String::from_utf8_lossy(&coll_res.stderr);
    assert!(
        coll_err.contains("output collision") && !coll_err.contains("LocalPath"),
        "expected clean collision error, got:\n{coll_err}"
    );
    assert!(!coll_out.exists());

    // 3b. Case-only collision (`Track.wav` + `track.flac`) follows OS filesystem case sensitivity:
    //     fails pre-flight on Windows (case-insensitive), succeeds as distinct outputs on Linux.
    let case_in_a = work.path().join("case_a");
    let case_in_b = work.path().join("case_b");
    let case_out = work.path().join("case_out");
    fs::create_dir_all(&case_in_a).unwrap();
    fs::create_dir_all(&case_in_b).unwrap();
    let track_upper = case_in_a.join("Track.wav");
    let track_lower = case_in_b.join("track.flac");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &track_upper).unwrap();
    fs::copy(&fixtures.hires_96k_24b_stereo_flac_cover, &track_lower).unwrap();

    let case_res = ffbach_cmd()
        .arg(&track_upper)
        .arg(&track_lower)
        .args(["-f", "mp3", "-o"])
        .arg(&case_out)
        .output()
        .expect("run case-sensitivity collision check");
    match CaseSensitivity::platform_default() {
        CaseSensitivity::Insensitive => {
            assert!(!case_res.status.success());
            let case_err = String::from_utf8_lossy(&case_res.stderr);
            assert!(
                case_err.contains("output collision") && !case_err.contains("LocalPath"),
                "expected clean case-insensitive collision error, got:\n{case_err}"
            );
            assert!(!case_out.exists());
        }
        CaseSensitivity::Sensitive => {
            assert!(
                case_res.status.success(),
                "distinct case outputs should succeed on case-sensitive FS, stderr:\n{}",
                String::from_utf8_lossy(&case_res.stderr)
            );
            assert!(case_out.join("Track.mp3").exists());
            assert!(case_out.join("track.mp3").exists());
        }
    }

    // 4. Missing input path produces concise error.
    let missing_res = ffbach_cmd()
        .arg(work.path().join("missing_file.wav"))
        .args(["-f", "flac"])
        .output()
        .expect("run missing path");
    assert!(!missing_res.status.success());
    let missing_err = String::from_utf8_lossy(&missing_res.stderr);
    assert!(
        missing_err.contains("does not exist"),
        "expected concise missing-path error, got:\n{missing_err}"
    );

    // 5. Partial-batch resilience: 1 valid + 1 corrupt file -> valid converts, corrupt reported concisely.
    let mixed_in = work.path().join("mixed_in");
    let mixed_out = work.path().join("mixed_out");
    fs::create_dir_all(&mixed_in).unwrap();
    fs::copy(&fixtures.wav_16b_44k1_stereo, mixed_in.join("good.wav")).unwrap();
    fs::write(mixed_in.join("corrupt.wav"), b"totally invalid audio bytes").unwrap();

    let mixed_res = ffbach_cmd()
        .arg(&mixed_in)
        .args(["-f", "flac", "-o"])
        .arg(&mixed_out)
        .output()
        .expect("run mixed valid + corrupt batch");
    assert!(
        !mixed_res.status.success(),
        "corrupt file must return non-zero exit"
    );
    let mixed_stdout = String::from_utf8_lossy(&mixed_res.stdout);
    let mixed_stderr = String::from_utf8_lossy(&mixed_res.stderr);
    assert!(
        mixed_stdout.contains("1 converted") && mixed_stdout.contains("1 failed"),
        "expected 1 converted + 1 failed, got:\n{mixed_stdout}"
    );
    assert!(
        mixed_stderr.contains("Errors (1):") && mixed_stderr.contains("corrupt.wav"),
        "expected concise root-cause error for corrupt.wav, got:\n{mixed_stderr}"
    );
    assert!(
        mixed_out.join("good.flac").is_file(),
        "valid file must still complete cleanly"
    );
    assert_no_leftover_temps(&mixed_out);
}

#[test]
fn explicit_convert_scans_cwd() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    fs::copy(&fixtures.wav_16b_44k1_stereo, work.path().join("track.wav")).unwrap();

    // `ffbach convert` with zero other flags still scans `.` and writes to `./out`.
    let output = ffbach_cmd()
        .current_dir(work.path())
        .arg("convert")
        .output()
        .expect("run ffbach convert");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "expected success; stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("1 stream-copied"), "stdout:\n{stdout}");
    assert!(work.path().join("out/track.wav").is_file());
    assert_no_leftover_temps(&work.path().join("out"));

    // Explicit `ffbach convert -f flac -o flac_out`.
    let flac_out = work.path().join("flac_out");
    let flac_res = ffbach_cmd()
        .current_dir(work.path())
        .args(["convert", "-f", "flac", "-o"])
        .arg(&flac_out)
        .output()
        .expect("run ffbach convert -f flac");
    assert!(flac_res.status.success());
    assert!(flac_out.join("track.flac").is_file());
}

#[test]
fn safe_glob_literal_brackets_and_wildcard_expansion() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");

    let bracket_file = work.path().join("Track [Live] (2024).wav");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &bracket_file).unwrap();
    fs::copy(&fixtures.wav_32f_48k_stereo, work.path().join("clip_1.wav")).unwrap();
    fs::copy(
        &fixtures.hires_96k_24b_stereo_flac_cover,
        work.path().join("other.flac"),
    )
    .unwrap();
    fs::write(work.path().join(".ffbach.stale.999.1.tmp.wav"), b"junk").unwrap();

    // 1. Existing literal filename with `[...]` resolves directly without glob misinterpretation.
    let out_literal = work.path().join("out_literal");
    let lit_res = ffbach_cmd()
        .current_dir(work.path())
        .args(["Track [Live] (2024).wav", "-f", "flac", "-o"])
        .arg(&out_literal)
        .output()
        .expect("run literal bracket file");
    let lit_stdout = String::from_utf8_lossy(&lit_res.stdout);
    let lit_stderr = String::from_utf8_lossy(&lit_res.stderr);
    assert!(
        lit_res.status.success(),
        "stdout:\n{lit_stdout}\nstderr:\n{lit_stderr}"
    );
    assert!(lit_stdout.contains("1 converted"), "stdout:\n{lit_stdout}");
    assert!(out_literal.join("Track [Live] (2024).flac").is_file());

    // 2. Internal glob expansion (`*.wav`) matches both WAVs and excludes `.ffbach.*.tmp.*` and `.flac`.
    let out_glob = work.path().join("out_glob");
    let glob_res = ffbach_cmd()
        .current_dir(work.path())
        .args(["*.wav", "-f", "flac", "-o"])
        .arg(&out_glob)
        .output()
        .expect("run internal glob");
    let glob_stdout = String::from_utf8_lossy(&glob_res.stdout);
    let glob_stderr = String::from_utf8_lossy(&glob_res.stderr);
    assert!(
        glob_res.status.success(),
        "stdout:\n{glob_stdout}\nstderr:\n{glob_stderr}"
    );
    assert!(
        glob_stdout.contains("2 converted"),
        "stdout:\n{glob_stdout}"
    );
    assert!(out_glob.join("Track [Live] (2024).flac").is_file());
    assert!(out_glob.join("clip_1.flac").is_file());
    assert!(!out_glob.join("other.flac").exists());
    assert_no_leftover_temps(&out_glob);

    // 2b. Multiple glob patterns (including an unmatched pattern & overlap) expand cleanly and dedup.
    let out_multi = work.path().join("out_multi_glob");
    let multi_res = ffbach_cmd()
        .current_dir(work.path())
        .args(["*.wav", "*.flac", "*.ogg", "clip_*.wav", "-f", "wav", "-o"])
        .arg(&out_multi)
        .output()
        .expect("run multi glob");
    let multi_stdout = String::from_utf8_lossy(&multi_res.stdout);
    let multi_stderr = String::from_utf8_lossy(&multi_res.stderr);
    assert!(
        multi_res.status.success(),
        "stdout:\n{multi_stdout}\nstderr:\n{multi_stderr}"
    );
    assert!(out_multi.join("Track [Live] (2024).wav").is_file());
    assert!(out_multi.join("clip_1.wav").is_file());
    assert!(out_multi.join("other.wav").is_file());
    assert_no_leftover_temps(&out_multi);

    // 3. Non-existent malformed glob pattern returns concise invalid-glob error.
    let bad_glob = ffbach_cmd()
        .current_dir(work.path())
        .args(["missing_[unclosed.wav", "-f", "flac"])
        .output()
        .expect("run invalid glob");
    assert!(!bad_glob.status.success());
    let bad_err = String::from_utf8_lossy(&bad_glob.stderr);
    assert!(
        bad_err.contains("invalid glob pattern"),
        "expected invalid glob error, got:\n{bad_err}"
    );
}

#[test]
fn recursive_replicates_hierarchy_and_excludes_out_dir() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let root = work.path();

    let album_a = root.join("album_a");
    let bonus = album_a.join("bonus");
    let pre_out = root.join("out");
    let pre_out_nested = pre_out.join("album_a");
    let sibling_output = root.join("output");

    for dir in [&bonus, &pre_out_nested, &sibling_output] {
        fs::create_dir_all(dir).unwrap();
    }

    fs::copy(&fixtures.wav_16b_44k1_stereo, root.join("root.wav")).unwrap();
    fs::copy(&fixtures.wav_16b_44k1_stereo, album_a.join("01.wav")).unwrap();
    fs::copy(&fixtures.wav_32f_48k_stereo, bonus.join("02.wav")).unwrap();
    fs::copy(
        &fixtures.wav_16b_44k1_stereo,
        sibling_output.join("keep.wav"),
    )
    .unwrap();
    // Pre-existing files inside default `./out` must never be re-scanned.
    fs::copy(&fixtures.wav_16b_44k1_stereo, pre_out.join("existing.wav")).unwrap();
    fs::copy(
        &fixtures.wav_16b_44k1_stereo,
        pre_out_nested.join("old_nested.wav"),
    )
    .unwrap();

    let output = ffbach_cmd()
        .current_dir(root)
        .args(["-R", "-f", "flac"])
        .output()
        .expect("run recursive ffbach -R -f flac");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("4 converted"), "stdout:\n{stdout}");
    assert!(stdout.contains("0 failed"), "stdout:\n{stdout}");

    assert!(pre_out.join("root.flac").is_file());
    assert!(pre_out.join("album_a/01.flac").is_file());
    let bonus_flac = pre_out.join("album_a/bonus/02.flac");
    assert!(bonus_flac.is_file());
    assert!(pre_out.join("output/keep.flac").is_file());

    // Canonical `./out` must have been excluded completely.
    assert!(!pre_out.join("existing.flac").exists());
    assert!(!pre_out.join("out").exists());
    assert!(!pre_out.join("album_a/old_nested.flac").exists());

    let probed = ffprobe_json(&bonus_flac).expect("ffprobe nested bonus FLAC");
    assert_eq!(audio_stream(&probed)["codec_name"], "flac");
}

#[test]
fn stdin_pipe_inputs_and_empty_stdin_does_not_scan_cwd() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let root = work.path();

    fs::copy(&fixtures.wav_16b_44k1_stereo, root.join("first.wav")).unwrap();
    fs::copy(&fixtures.wav_32f_48k_stereo, root.join("Track [Live].wav")).unwrap();
    fs::copy(
        &fixtures.wav_16b_44k1_stereo,
        root.join("ignored_in_cwd.wav"),
    )
    .unwrap();

    // 1. Pipe CRLF + BOM + blank lines + bracketed filename via `-`.
    let out_dir = root.join("stdin_out");
    let stdin_payload = "\u{feff}first.wav\r\n\r\nTrack [Live].wav\n  \n";
    let res = ffbach_cmd()
        .current_dir(root)
        .args(["-", "-f", "flac", "-o"])
        .arg(&out_dir)
        .write_stdin(stdin_payload)
        .output()
        .expect("run ffbach - with stdin paths");
    let stdout = String::from_utf8_lossy(&res.stdout);
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(res.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(stdout.contains("2 converted"), "stdout:\n{stdout}");
    assert!(out_dir.join("first.flac").is_file());
    assert!(out_dir.join("Track [Live].flac").is_file());
    assert!(!out_dir.join("ignored_in_cwd.flac").exists());

    // 2. Empty `stdin` with `-` must NOT fall back to scanning `.`.
    let empty_out = root.join("empty_stdin_out");
    let empty_res = ffbach_cmd()
        .current_dir(root)
        .args(["-", "-f", "flac", "-o"])
        .arg(&empty_out)
        .write_stdin("   \r\n\n")
        .output()
        .expect("run ffbach - with empty stdin");
    assert!(
        !empty_res.status.success(),
        "empty stdin must fail cleanly without scanning cwd"
    );
    let empty_err = String::from_utf8_lossy(&empty_res.stderr);
    assert!(
        empty_err.contains("no recognized audio files found"),
        "stderr:\n{empty_err}"
    );
    assert!(
        !empty_out.exists(),
        "empty stdin must not create output dir or convert cwd files"
    );
}

#[test]
fn cli_conflicts_and_format_compatibility_fail_fast() {
    let work = TempDir::new().expect("empty temp workdir");

    // 1. Clap `args_conflicts_with_subcommands` and `conflicts_with` / `requires`.
    for bad_args in [
        vec!["-f", "flac", "info", "--json"],
        vec!["info", "-f", "flac"],
        vec!["doctor", "-R"],
        vec!["a.wav", "--in-place", "-o", "out"],
        vec!["a.wav", "--delete-source"],
        vec!["a.wav", "-m", "-c", "stereo"],
        vec!["a.wav", "-y", "-u"],
        vec!["a.wav", "--on-conflict", "skip", "-y"],
        vec!["a.wav", "--on-conflict", "overwrite", "-u"],
        vec!["a.wav", "--loudnorm", "--loudnorm-linear"],
        vec!["a.wav", "--strip-cover", "--keep-cover"],
        vec!["info", "--json", "--csv"],
    ] {
        let out = ffbach_cmd()
            .current_dir(work.path())
            .args(&bad_args)
            .output()
            .expect("run conflicting cli args");
        assert!(
            !out.status.success(),
            "expected clap conflict failure for {bad_args:?}"
        );
    }

    // With `args_conflicts_with_subcommands`, `-f flac info` treats `info` as an input path
    // (never dispatching to the `info` subcommand).
    let flag_then_info = ffbach_cmd()
        .current_dir(work.path())
        .args(["-f", "flac", "info"])
        .output()
        .expect("run -f flac info");
    assert!(!flag_then_info.status.success());
    let flag_then_info_err = String::from_utf8_lossy(&flag_then_info.stderr);
    assert!(
        flag_then_info_err.contains("input path does not exist: info"),
        "expected missing path error (not subcommand dispatch), got:\n{flag_then_info_err}"
    );

    // 2. Format-compatibility checks must fail fast pre-discovery (even in an empty workdir!).
    for (args, expected_substr) in [
        (vec!["-f", "flac", "--bits", "32f"], "32f"),
        (vec!["-f", "mp3", "--bits", "auto"], "--bits"),
        (vec!["-f", "mp3", "--bits", "24"], "--bits"),
        (vec!["-f", "wav", "-b", "192"], "--bitrate"),
        (vec!["-f", "wav", "--compression", "5"], "--compression"),
        (vec!["-f", "mp3", "--compression", "5"], "--compression"),
        (vec!["-f", "flac", "--compression", "13"], "0..=12"),
        (vec!["-f", "alac", "--compression", "3"], "0..=2"),
        (
            vec!["-f", "opus", "-r", "44.1"],
            "not supported by opus; valid rates: 8, 12, 16, 24, 48 kHz",
        ),
        (vec!["-f", "mp3", "-b", "8"], "12..=512"),
    ] {
        let out = ffbach_cmd()
            .current_dir(work.path())
            .args(&args)
            .output()
            .expect("run incompatible format flags");
        assert!(
            !out.status.success(),
            "expected validation error for {args:?}"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected_substr),
            "expected '{expected_substr}' in stderr for {args:?}, got:\n{stderr}"
        );
        assert!(
            !stderr.contains("Opus")
                && !stderr.contains("Flac")
                && !stderr.contains("Mp3")
                && !stderr.contains("[8000"),
            "validation stderr must not leak Rust Debug formatting for {args:?}, got:\n{stderr}"
        );
        assert!(
            !stderr.contains("no recognized audio files found"),
            "validation must fail before discovery for {args:?}, got:\n{stderr}"
        );
    }
}

#[test]
fn cli_discovery_include_video_and_empty_scan_hints() {
    let fixtures = shared_e2e_suite();
    let work = TempDir::new().expect("temp workdir");

    // 1. Directory containing only a `.mp4` video container:
    //    default audio-only scan fails with an actionable `--include-video` / `*.mp4` hint.
    let video_dir = work.path().join("videos");
    fs::create_dir_all(&video_dir).unwrap();
    fs::copy(&fixtures.video_container_mp4, video_dir.join("lecture.mp4")).unwrap();

    let default_convert = ffbach_cmd()
        .arg(&video_dir)
        .args(["-n", "-f", "flac"])
        .output()
        .expect("run default convert on video-only dir");
    assert!(!default_convert.status.success());
    let default_stderr = String::from_utf8_lossy(&default_convert.stderr);
    assert!(
        default_stderr.contains("no recognized audio files found"),
        "stderr:\n{default_stderr}"
    );
    assert!(
        default_stderr.contains("--include-video") && default_stderr.contains("\"*.mp4\""),
        "expected --include-video and *.mp4 hint, got:\n{default_stderr}"
    );

    let default_info = ffbach_cmd()
        .args(["info", "--json"])
        .arg(&video_dir)
        .output()
        .expect("run default info on video-only dir");
    assert!(!default_info.status.success());
    let default_info_stderr = String::from_utf8_lossy(&default_info.stderr);
    assert!(
        default_info_stderr.contains("--include-video"),
        "expected --include-video hint from info, got:\n{default_info_stderr}"
    );

    // 2. Opting in with `--include-video` succeeds for both `info` and `convert` audio extraction.
    let info_video = ffbach_cmd()
        .args(["info", "--include-video", "--json"])
        .arg(&video_dir)
        .output()
        .expect("run info --include-video");
    let info_stdout = String::from_utf8_lossy(&info_video.stdout);
    let info_stderr = String::from_utf8_lossy(&info_video.stderr);
    assert!(
        info_video.status.success(),
        "info --include-video failed:\nstdout:\n{info_stdout}\nstderr:\n{info_stderr}"
    );
    let info_json: serde_json::Value =
        serde_json::from_str(&info_stdout).expect("valid JSON from info --include-video");
    assert_eq!(info_json["probed_files"], 1);
    assert_eq!(info_json["files"][0]["has_video_track"], true);

    let video_out = work.path().join("video_out");
    let convert_video = ffbach_cmd()
        .arg(&video_dir)
        .args(["--include-video", "-f", "flac", "-o"])
        .arg(&video_out)
        .output()
        .expect("run convert --include-video");
    assert!(
        convert_video.status.success(),
        "convert --include-video failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&convert_video.stdout),
        String::from_utf8_lossy(&convert_video.stderr)
    );
    let extracted_flac = video_out.join("lecture.flac");
    assert!(extracted_flac.exists(), "expected extracted lecture.flac");
    let flac_doc = ffprobe_json(&extracted_flac).expect("ffprobe extracted flac");
    assert_eq!(audio_stream(&flac_doc)["codec_name"], "flac");
    assert_no_leftover_temps(&video_out);

    // 3. Directory with audio only inside a nested subdirectory:
    //    non-recursive scan fails with `-R/--recursive` hint; `-R` succeeds.
    let nested_root = work.path().join("nested_root");
    let nested_sub = nested_root.join("week01");
    fs::create_dir_all(&nested_sub).unwrap();
    fs::copy(
        &fixtures.wav_16b_44k1_stereo,
        nested_sub.join("session.wav"),
    )
    .unwrap();

    let non_rec = ffbach_cmd()
        .arg(&nested_root)
        .args(["-n", "-f", "flac"])
        .output()
        .expect("run non-recursive convert on nested dir");
    assert!(!non_rec.status.success());
    let non_rec_stderr = String::from_utf8_lossy(&non_rec.stderr);
    assert!(
        non_rec_stderr.contains("-R/--recursive"),
        "expected -R/--recursive hint, got:\n{non_rec_stderr}"
    );

    let with_rec = ffbach_cmd()
        .arg(&nested_root)
        .args(["-R", "-n", "-f", "flac"])
        .output()
        .expect("run recursive dry-run on nested dir");
    assert!(
        with_rec.status.success(),
        "recursive dry-run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&with_rec.stdout),
        String::from_utf8_lossy(&with_rec.stderr)
    );
    let with_rec_stdout = String::from_utf8_lossy(&with_rec.stdout);
    assert!(
        with_rec_stdout.contains("session.wav"),
        "expected session.wav in recursive dry-run plan:\n{with_rec_stdout}"
    );
}
