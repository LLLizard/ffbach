use std::fs::{self, File};
use std::path::Path;
use std::time::{Duration, SystemTime};

use assert_cmd::Command;
use ffbach_core::{
    CaseSensitivity, JobOverrides, PlannerCapabilities, PresetCatalog, is_ffbach_temp_path,
    plan_conversion, probe_native, resolve_preset_job_config, scan_mp4_faststart,
};
use ffbach_engine::{FFMPEG_PATH_ENV, FFPROBE_PATH_ENV, PRESETS_PATH_ENV};
use ffbach_testkit::{
    FixtureSet, decoded_audio_md5, ffprobe_json, run_conversion_plan_verbose, shared_e2e_suite,
};
use serde_json::Value;
use tempfile::TempDir;

fn shared_fixtures() -> &'static FixtureSet {
    shared_e2e_suite()
}

fn ffbach_cmd() -> Command {
    Command::new(assert_cmd::cargo::cargo_bin!("ffbach"))
}

fn audio_stream(doc: &Value) -> &Value {
    doc["streams"]
        .as_array()
        .expect("ffprobe streams array")
        .iter()
        .find(|s| s["codec_type"] == "audio")
        .expect("audio stream")
}

fn assert_no_leftover_temps(dir: &Path) {
    if !dir.exists() {
        return;
    }
    for entry in fs::read_dir(dir).expect("read output dir") {
        let path = entry.expect("dir entry").path();
        assert!(
            !is_ffbach_temp_path(&path),
            "unexpected leftover ffbach temp file: {}",
            path.display()
        );
    }
}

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

fn set_mtime(path: &Path, time: SystemTime) {
    File::options()
        .write(true)
        .open(path)
        .expect("open file for set_modified")
        .set_modified(time)
        .expect("set_modified");
}

#[test]
fn conflict_policies_skip_overwrite_and_update() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let in_dir = work.path().join("in");
    let out_dir = work.path().join("out");
    fs::create_dir_all(&in_dir).unwrap();

    let clip_a = in_dir.join("clip_a.wav");
    let clip_b = in_dir.join("clip_b.wav");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &clip_a).unwrap();
    fs::copy(&fixtures.wav_32f_48k_stereo, &clip_b).unwrap();

    // 1. Initial batch converts both to 44.1 kHz FLAC.
    let init = ffbach_cmd()
        .arg(&in_dir)
        .args(["-f", "flac", "-r", "44.1", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run initial batch");
    let init_stdout = String::from_utf8_lossy(&init.stdout);
    let init_stderr = String::from_utf8_lossy(&init.stderr);
    assert!(
        init.status.success(),
        "stdout:\n{init_stdout}\nstderr:\n{init_stderr}"
    );
    assert!(
        init_stdout.contains("2 converted"),
        "stdout:\n{init_stdout}"
    );

    let out_a = out_dir.join("clip_a.flac");
    let out_b = out_dir.join("clip_b.flac");
    assert_eq!(
        audio_stream(&ffprobe_json(&out_a).unwrap())["sample_rate"],
        "44100"
    );
    assert_eq!(
        audio_stream(&ffprobe_json(&out_b).unwrap())["sample_rate"],
        "44100"
    );

    // 2. Instant resume with default `skip`: add clip_c and request 48 kHz -> existing a & b skip.
    let clip_c = in_dir.join("clip_c.wav");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &clip_c).unwrap();
    let resume = ffbach_cmd()
        .arg(&in_dir)
        .args(["-f", "flac", "-r", "48", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run resume skip");
    let resume_stdout = String::from_utf8_lossy(&resume.stdout);
    let resume_stderr = String::from_utf8_lossy(&resume.stderr);
    assert!(
        resume.status.success(),
        "stdout:\n{resume_stdout}\nstderr:\n{resume_stderr}"
    );
    assert!(
        resume_stdout.contains("1 converted") && resume_stdout.contains("2 skipped"),
        "expected 1 converted + 2 skipped, got:\n{resume_stdout}"
    );
    assert!(
        resume_stdout.contains("-y/--overwrite") && resume_stdout.contains("-u/--update"),
        "expected skip reminder for -y/--overwrite and -u/--update, got:\n{resume_stdout}"
    );

    let out_c = out_dir.join("clip_c.flac");
    assert_eq!(
        audio_stream(&ffprobe_json(&out_a).unwrap())["sample_rate"],
        "44100",
        "skipped clip_a must remain untouched"
    );
    assert_eq!(
        audio_stream(&ffprobe_json(&out_c).unwrap())["sample_rate"],
        "48000",
        "new clip_c must be converted at 48 kHz"
    );

    // Explicit `--on-conflict skip` skips all 3.
    let explicit_skip = ffbach_cmd()
        .arg(&in_dir)
        .args(["-f", "flac", "--on-conflict", "skip", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run explicit --on-conflict skip");
    assert!(explicit_skip.status.success());
    let explicit_skip_out = String::from_utf8_lossy(&explicit_skip.stdout);
    assert!(
        explicit_skip_out.contains("0 converted") && explicit_skip_out.contains("3 skipped"),
        "stdout:\n{explicit_skip_out}"
    );

    // 3. Incremental `-u/--update`:
    //    - clip_a: source newer than output -> re-converted to 48 kHz
    //    - clip_b: source older than output -> SkipUpToDate (stays 44.1 kHz)
    //    - clip_c: equal mtime -> SkipUpToDate
    let base = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    let newer = base + Duration::from_secs(120);
    set_mtime(&clip_a, newer);
    set_mtime(&out_a, base);
    set_mtime(&clip_b, base);
    set_mtime(&out_b, newer);
    set_mtime(&clip_c, base);
    set_mtime(&out_c, base);

    let update = ffbach_cmd()
        .arg(&in_dir)
        .args(["-f", "flac", "-r", "48", "-u", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run -u update");
    let update_stdout = String::from_utf8_lossy(&update.stdout);
    let update_stderr = String::from_utf8_lossy(&update.stderr);
    assert!(
        update.status.success(),
        "stdout:\n{update_stdout}\nstderr:\n{update_stderr}"
    );
    assert!(
        update_stdout.contains("1 converted") && update_stdout.contains("2 skipped"),
        "expected 1 converted + 2 SkipUpToDate, got:\n{update_stdout}"
    );
    assert_eq!(
        audio_stream(&ffprobe_json(&out_a).unwrap())["sample_rate"],
        "48000",
        "newer source clip_a must be re-converted under -u"
    );
    assert_eq!(
        audio_stream(&ffprobe_json(&out_b).unwrap())["sample_rate"],
        "44100",
        "older source clip_b must remain untouched under -u"
    );

    // 4. Overwrite (`-y` and `--on-conflict overwrite`) re-converts all 3 atomically.
    let overwrite = ffbach_cmd()
        .arg(&in_dir)
        .args(["-f", "flac", "-r", "48", "-y", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run -y overwrite");
    let overwrite_stdout = String::from_utf8_lossy(&overwrite.stdout);
    let overwrite_stderr = String::from_utf8_lossy(&overwrite.stderr);
    assert!(
        overwrite.status.success(),
        "stdout:\n{overwrite_stdout}\nstderr:\n{overwrite_stderr}"
    );
    assert!(
        overwrite_stdout.contains("3 converted") && overwrite_stdout.contains("0 skipped"),
        "stdout:\n{overwrite_stdout}"
    );
    assert_eq!(
        audio_stream(&ffprobe_json(&out_b).unwrap())["sample_rate"],
        "48000",
        "-y must overwrite clip_b to 48 kHz"
    );

    let on_conflict_ovw = ffbach_cmd()
        .arg(&clip_b)
        .args([
            "-f",
            "flac",
            "-r",
            "44.1",
            "--on-conflict",
            "overwrite",
            "-o",
        ])
        .arg(&out_dir)
        .output()
        .expect("run --on-conflict overwrite");
    assert!(on_conflict_ovw.status.success());
    assert_eq!(
        audio_stream(&ffprobe_json(&out_b).unwrap())["sample_rate"],
        "44100"
    );
    assert_no_leftover_temps(&out_dir);
}

#[test]
fn in_place_replace_extension_change_delete_source_and_safety() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");

    // A. Blocked by default without `--in-place` (SourceEqualsDestination).
    let blocked_dir = work.path().join("blocked");
    fs::create_dir_all(&blocked_dir).unwrap();
    let blocked_wav = blocked_dir.join("track.wav");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &blocked_wav).unwrap();

    let blocked_res = ffbach_cmd()
        .arg(&blocked_wav)
        .args(["-f", "wav", "-o"])
        .arg(&blocked_dir)
        .output()
        .expect("run same source/dest without --in-place");
    assert!(
        !blocked_res.status.success(),
        "source == destination without --in-place must fail"
    );
    let blocked_err = String::from_utf8_lossy(&blocked_res.stderr);
    assert!(
        blocked_err.contains("source equals destination without --in-place"),
        "stderr:\n{blocked_err}"
    );

    // B. Same-extension `--in-place`:
    //    - Matching specs -> SkipUpToDate (avoids pointless self-copy).
    let noop_res = ffbach_cmd()
        .arg(&blocked_wav)
        .args(["-f", "wav", "--in-place"])
        .output()
        .expect("run matching in-place wav");
    let noop_stdout = String::from_utf8_lossy(&noop_res.stdout);
    assert!(noop_res.status.success(), "stdout:\n{noop_stdout}");
    assert!(
        noop_stdout.contains("0 converted")
            && noop_stdout.contains("0 stream-copied")
            && noop_stdout.contains("1 skipped"),
        "already matching same-file --in-place must skip no-op copy, got:\n{noop_stdout}"
    );

    //    - Resample in place (44.1 kHz -> 48 kHz WAV) replaces file atomically.
    let resample_res = ffbach_cmd()
        .arg(&blocked_wav)
        .args(["-f", "wav", "-r", "48", "--in-place"])
        .output()
        .expect("run same-ext in-place resample");
    let resample_stdout = String::from_utf8_lossy(&resample_res.stdout);
    let resample_stderr = String::from_utf8_lossy(&resample_res.stderr);
    assert!(
        resample_res.status.success(),
        "stdout:\n{resample_stdout}\nstderr:\n{resample_stderr}"
    );
    assert!(
        resample_stdout.contains("1 converted"),
        "stdout:\n{resample_stdout}"
    );
    assert!(blocked_wav.is_file());
    assert_eq!(
        audio_stream(&ffprobe_json(&blocked_wav).unwrap())["sample_rate"],
        "48000"
    );
    assert_no_leftover_temps(&blocked_dir);

    //    - `--force-reencode --in-place` forces conversion even when specs already match.
    let force_res = ffbach_cmd()
        .arg(&blocked_wav)
        .args(["-f", "wav", "--in-place", "--force-reencode"])
        .output()
        .expect("run forced in-place wav");
    assert!(force_res.status.success());
    assert!(String::from_utf8_lossy(&force_res.stdout).contains("1 converted"));

    // C. Extension change with `--in-place` WITHOUT `--delete-source` keeps BOTH files.
    let keep_both = ffbach_cmd()
        .arg(&blocked_wav)
        .args(["-f", "flac", "--in-place"])
        .output()
        .expect("run in-place wav -> flac keeping source");
    assert!(keep_both.status.success());
    let flac_alongside = blocked_dir.join("track.flac");
    assert!(
        blocked_wav.is_file(),
        "source must be kept without --delete-source"
    );
    assert!(
        flac_alongside.is_file(),
        "output .flac must exist alongside source"
    );
    assert_eq!(
        audio_stream(&ffprobe_json(&flac_alongside).unwrap())["codec_name"],
        "flac"
    );

    // D. Extension change with `--in-place --delete-source`:
    //    - Default `skip` when track.flac already exists MUST NOT delete track.wav!
    let skip_del = ffbach_cmd()
        .arg(&blocked_wav)
        .args(["-f", "flac", "--in-place", "--delete-source"])
        .output()
        .expect("run in-place --delete-source when target exists");
    assert!(skip_del.status.success());
    assert!(String::from_utf8_lossy(&skip_del.stdout).contains("1 skipped"));
    assert!(
        blocked_wav.is_file(),
        "source must NEVER be deleted when destination is skipped"
    );

    //    - With `-y`, overwrites track.flac and deletes track.wav only after rename succeeds.
    let ovw_del = ffbach_cmd()
        .arg(&blocked_wav)
        .args(["-f", "flac", "--in-place", "--delete-source", "-y"])
        .output()
        .expect("run in-place --delete-source -y");
    let ovw_del_stdout = String::from_utf8_lossy(&ovw_del.stdout);
    assert!(ovw_del.status.success(), "stdout:\n{ovw_del_stdout}");
    assert!(ovw_del_stdout.contains("1 converted"));
    assert!(flac_alongside.is_file());
    assert!(
        !blocked_wav.exists(),
        "source .wav must be deleted after verified rename"
    );
    assert_no_leftover_temps(&blocked_dir);

    // E. Corrupt input with `--in-place --delete-source` must fail cleanly and preserve source.
    let corrupt_wav = blocked_dir.join("corrupt.wav");
    let corrupt_bytes = b"corrupt-audio-must-stay-intact";
    fs::write(&corrupt_wav, corrupt_bytes).unwrap();
    let corrupt_res = ffbach_cmd()
        .arg(&corrupt_wav)
        .args(["-f", "flac", "--in-place", "--delete-source"])
        .output()
        .expect("run corrupt in-place --delete-source");
    assert!(!corrupt_res.status.success());
    assert_eq!(
        fs::read(&corrupt_wav).expect("corrupt source must still exist"),
        corrupt_bytes
    );
    assert!(!blocked_dir.join("corrupt.flac").exists());
    assert_no_leftover_temps(&blocked_dir);

    // F. Recursive `-R --in-place --delete-source` converts nested files alongside each source.
    let tree = work.path().join("tree");
    let sub_a = tree.join("album_a");
    let sub_b = tree.join("album_b");
    fs::create_dir_all(&sub_a).unwrap();
    fs::create_dir_all(&sub_b).unwrap();
    let src_a = sub_a.join("01.wav");
    let src_b = sub_b.join("02.wav");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &src_a).unwrap();
    fs::copy(&fixtures.wav_32f_48k_stereo, &src_b).unwrap();

    let rec_res = ffbach_cmd()
        .arg(&tree)
        .args(["-R", "-f", "flac", "--in-place", "--delete-source"])
        .output()
        .expect("run recursive in-place delete-source");
    let rec_stdout = String::from_utf8_lossy(&rec_res.stdout);
    let rec_stderr = String::from_utf8_lossy(&rec_res.stderr);
    assert!(
        rec_res.status.success(),
        "stdout:\n{rec_stdout}\nstderr:\n{rec_stderr}"
    );
    assert!(rec_stdout.contains("2 converted"));
    assert!(sub_a.join("01.flac").is_file() && !src_a.exists());
    assert!(sub_b.join("02.flac").is_file() && !src_b.exists());
    assert_no_leftover_temps(&sub_a);
    assert_no_leftover_temps(&sub_b);
}

#[test]
fn dry_run_prints_complete_plan_without_disk_writes() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let in_dir = work.path().join("in");
    fs::create_dir_all(&in_dir).unwrap();

    // convert_me (32f 48k -> default auto 24b wav = CONVERT),
    // copy_me (16b 44.1k wav -> wav = STREAM-COPY),
    // skip_me (16b 44.1k wav -> already exists in out_partial = SKIP).
    let convert_src = in_dir.join("convert_me.wav");
    let copy_src = in_dir.join("copy_me.wav");
    let skip_src = in_dir.join("skip_me.wav");
    fs::copy(&fixtures.wav_32f_48k_stereo, &convert_src).unwrap();
    fs::copy(&fixtures.wav_16b_44k1_stereo, &copy_src).unwrap();
    fs::copy(&fixtures.wav_16b_44k1_stereo, &skip_src).unwrap();

    // 1. Fresh non-existent out dir: `-n` prints plan and creates NOTHING on disk.
    let fresh_out = work.path().join("fresh_out");
    let dry_fresh = ffbach_cmd()
        .current_dir(work.path())
        .arg(&in_dir)
        .args(["-f", "wav", "-n", "-o"])
        .arg(&fresh_out)
        .output()
        .expect("run -n fresh out");
    let dry_fresh_stdout = String::from_utf8_lossy(&dry_fresh.stdout);
    let dry_fresh_stderr = String::from_utf8_lossy(&dry_fresh.stderr);
    assert!(
        dry_fresh.status.success(),
        "stdout:\n{dry_fresh_stdout}\nstderr:\n{dry_fresh_stderr}"
    );
    assert!(
        dry_fresh_stdout.contains("Dry run (no files will be modified):"),
        "stdout:\n{dry_fresh_stdout}"
    );
    assert!(
        dry_fresh_stdout.contains("[CONVERT"),
        "stdout:\n{dry_fresh_stdout}"
    );
    assert!(
        dry_fresh_stdout.contains("[STREAM-COPY]") && dry_fresh_stdout.contains("fs::copy"),
        "stdout:\n{dry_fresh_stdout}"
    );
    assert!(
        dry_fresh_stdout.contains(
            "Dry run summary: 1 convert, 2 stream-copy, 0 skip, 0 failed (no files written)"
        ),
        "stdout:\n{dry_fresh_stdout}"
    );
    assert!(
        !fresh_out.exists(),
        "-n/--dry-run must NOT create output directory"
    );

    // 2. Partial existing out dir: `--dry-run` shows CONVERT, STREAM-COPY, SKIP + skip hint,
    //    without touching existing files or creating new ones.
    let partial_out = work.path().join("partial_out");
    fs::create_dir_all(&partial_out).unwrap();
    let sentinel = b"existing-output-must-remain-untouched";
    fs::write(partial_out.join("skip_me.wav"), sentinel).unwrap();

    let dry_partial = ffbach_cmd()
        .current_dir(work.path())
        .arg(&in_dir)
        .args(["-f", "wav", "--dry-run", "-o"])
        .arg(&partial_out)
        .output()
        .expect("run --dry-run partial out");
    let dry_partial_stdout = String::from_utf8_lossy(&dry_partial.stdout);
    assert!(
        dry_partial.status.success(),
        "stdout:\n{dry_partial_stdout}"
    );
    assert!(
        dry_partial_stdout.contains("[CONVERT"),
        "stdout:\n{dry_partial_stdout}"
    );
    assert!(
        dry_partial_stdout.contains("[STREAM-COPY]"),
        "stdout:\n{dry_partial_stdout}"
    );
    assert!(
        dry_partial_stdout.contains("[SKIP")
            && dry_partial_stdout.contains("destination already exists"),
        "stdout:\n{dry_partial_stdout}"
    );
    assert!(
        dry_partial_stdout.contains("-y/--overwrite") && dry_partial_stdout.contains("-u/--update"),
        "stdout:\n{dry_partial_stdout}"
    );
    assert_eq!(fs::read(partial_out.join("skip_me.wav")).unwrap(), sentinel);
    assert!(!partial_out.join("convert_me.wav").exists());
    assert!(!partial_out.join("copy_me.wav").exists());
    assert_no_leftover_temps(&partial_out);

    // 3. `--dry-run --in-place --delete-source` annotates plan and NEVER writes or deletes source.
    let dry_in_place = ffbach_cmd()
        .current_dir(work.path())
        .arg(&convert_src)
        .args(["-f", "flac", "--in-place", "--delete-source", "-n"])
        .output()
        .expect("run -n --in-place --delete-source");
    let dry_ip_stdout = String::from_utf8_lossy(&dry_in_place.stdout);
    assert!(dry_in_place.status.success(), "stdout:\n{dry_ip_stdout}");
    assert!(
        dry_ip_stdout.contains("[CONVERT") && dry_ip_stdout.contains("[in-place, delete-source]"),
        "stdout:\n{dry_ip_stdout}"
    );
    assert!(convert_src.is_file(), "dry-run must never delete source");
    assert!(
        !in_dir.join("convert_me.flac").exists(),
        "dry-run must never write target"
    );
    assert_no_leftover_temps(&in_dir);

    // 4. Dry run still enforces pre-flight SourceEqualsDestination checks.
    let dry_blocked = ffbach_cmd()
        .arg(&copy_src)
        .args(["-f", "wav", "-n", "-o"])
        .arg(&in_dir)
        .output()
        .expect("run -n blocked source==dest");
    assert!(!dry_blocked.status.success());
    assert!(
        String::from_utf8_lossy(&dry_blocked.stderr)
            .contains("source equals destination without --in-place")
    );
}

#[test]
fn cli_s3_03_channels_opus_wav32f_and_cover_flags() {
    use std::process::Command as StdCommand;

    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");

    // 1. Flexible channels: `-c ch:3` bit-exact extraction on 5.1 WAV, and out-of-range error on stereo.
    let ch_out = work.path().join("ch_out");
    let ch_res = ffbach_cmd()
        .arg(&fixtures.multichannel_6ch_48k_wav)
        .args(["-f", "flac", "-c", "ch:3", "-o"])
        .arg(&ch_out)
        .output()
        .expect("run -c ch:3");
    assert!(
        ch_res.status.success(),
        "stderr:\n{}",
        String::from_utf8_lossy(&ch_res.stderr)
    );
    let ch_file = ch_out.join("short_multichannel_6ch_48k.flac");
    let ch_doc = ffprobe_json(&ch_file).unwrap();
    assert_eq!(audio_stream(&ch_doc)["channels"], 1);
    assert_eq!(audio_stream(&ch_doc)["bits_per_raw_sample"], "24");
    assert_eq!(
        ffbach_testkit::decoded_audio_md5(&fixtures.multichannel_6ch_48k_wav, Some("c3")).unwrap(),
        ffbach_testkit::decoded_audio_md5(&ch_file, None).unwrap()
    );

    let bad_ch = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-f", "flac", "-c", "ch:2", "-o"])
        .arg(work.path().join("bad_ch_out"))
        .output()
        .expect("run out-of-range ch:2");
    assert!(!bad_ch.status.success());
    assert!(String::from_utf8_lossy(&bad_ch.stderr).contains("ch:2"));

    let bad_right = ffbach_cmd()
        .arg(&fixtures.opus_48k_mono)
        .args(["-f", "flac", "-c", "right", "-o"])
        .arg(work.path().join("bad_right_out"))
        .output()
        .expect("run -c right on mono");
    assert!(!bad_right.status.success());
    assert!(String::from_utf8_lossy(&bad_right.stderr).contains("right"));

    // 2. Opus: 44.1k stereo -> auto-48k Opus; explicit `-r 24 -b 64 -c mono`; reject `-r 44.1`.
    let opus_auto_out = work.path().join("opus_auto");
    let opus_res = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-f", "opus", "-o"])
        .arg(&opus_auto_out)
        .output()
        .expect("run -f opus auto-48k");
    assert!(
        opus_res.status.success(),
        "stderr:\n{}",
        String::from_utf8_lossy(&opus_res.stderr)
    );
    let opus_file = opus_auto_out.join("short_wav_16b_44k1_stereo.opus");
    let opus_doc = ffprobe_json(&opus_file).unwrap();
    assert_eq!(audio_stream(&opus_doc)["codec_name"], "opus");
    assert_eq!(audio_stream(&opus_doc)["sample_rate"], "48000");
    assert_eq!(audio_stream(&opus_doc)["channels"], 2);

    let opus_custom_out = work.path().join("opus_custom");
    let opus_custom = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-f", "opus", "-r", "24", "-b", "64", "-m", "-o"])
        .arg(&opus_custom_out)
        .output()
        .expect("run -f opus -r 24 -b 64 -m");
    assert!(
        opus_custom.status.success(),
        "stderr:\n{}",
        String::from_utf8_lossy(&opus_custom.stderr)
    );
    let opus_custom_doc =
        ffprobe_json(&opus_custom_out.join("short_wav_16b_44k1_stereo.opus")).unwrap();
    assert_eq!(audio_stream(&opus_custom_doc)["codec_name"], "opus");
    assert_eq!(audio_stream(&opus_custom_doc)["channels"], 1);

    // 3. WAV 32f: convert 96k/24b -> 48k/32f, stream-copy 32f -> 32f, auto-convert 32f -> 24b.
    let wav32f_out = work.path().join("wav32f_out");
    let wav32f_res = ffbach_cmd()
        .arg(&fixtures.hires_96k_24b_stereo_wav)
        .args(["-f", "wav", "--bits", "32f", "-r", "48", "-o"])
        .arg(&wav32f_out)
        .output()
        .expect("run -f wav --bits 32f -r 48");
    assert!(
        wav32f_res.status.success(),
        "stderr:\n{}",
        String::from_utf8_lossy(&wav32f_res.stderr)
    );
    let wav32f_doc = ffprobe_json(&wav32f_out.join("short_hires_96k_24b_stereo.wav")).unwrap();
    assert_eq!(audio_stream(&wav32f_doc)["codec_name"], "pcm_f32le");
    assert_eq!(audio_stream(&wav32f_doc)["sample_fmt"], "flt");
    assert_eq!(audio_stream(&wav32f_doc)["sample_rate"], "48000");

    let wav32f_copy_out = work.path().join("wav32f_copy");
    let wav32f_copy = ffbach_cmd()
        .arg(&fixtures.wav_32f_48k_stereo)
        .args(["-f", "wav", "--bits", "32f", "-o"])
        .arg(&wav32f_copy_out)
        .output()
        .expect("run wav 32f stream copy");
    assert!(wav32f_copy.status.success());
    assert!(String::from_utf8_lossy(&wav32f_copy.stdout).contains("1 stream-copied"));
    assert_eq!(
        fs::read(&fixtures.wav_32f_48k_stereo).unwrap(),
        fs::read(wav32f_copy_out.join("short_wav_32f_48k_stereo.wav")).unwrap()
    );

    // 4. Cover art passthrough + `--strip-cover` + `--keep-cover` + incompatible BMP cover warning.
    let cover_default_out = work.path().join("cover_default");
    let cover_default = ffbach_cmd()
        .arg(&fixtures.hires_96k_24b_stereo_flac_cover)
        .args(["-f", "mp3", "-o"])
        .arg(&cover_default_out)
        .output()
        .expect("run flac with cover -> mp3");
    assert!(
        cover_default.status.success(),
        "stderr:\n{}",
        String::from_utf8_lossy(&cover_default.stderr)
    );
    let mp3_default_doc =
        ffprobe_json(&cover_default_out.join("short_hires_96k_24b_stereo_cover.mp3")).unwrap();
    let default_v: Vec<&Value> = mp3_default_doc["streams"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["codec_type"] == "video")
        .collect();
    assert_eq!(default_v.len(), 1);
    assert_eq!(default_v[0]["codec_name"], "mjpeg");
    assert_eq!(default_v[0]["disposition"]["attached_pic"], 1);

    let cover_keep_out = work.path().join("cover_keep");
    let cover_keep = ffbach_cmd()
        .arg(&fixtures.alac_48k_24b_cover_png)
        .args(["-f", "flac", "--keep-cover", "-o"])
        .arg(&cover_keep_out)
        .output()
        .expect("run alac png -> flac --keep-cover");
    assert!(
        cover_keep.status.success(),
        "stderr:\n{}",
        String::from_utf8_lossy(&cover_keep.stderr)
    );
    let flac_keep_doc =
        ffprobe_json(&cover_keep_out.join("short_alac_48k_24b_cover_png.flac")).unwrap();
    let keep_v: Vec<&Value> = flac_keep_doc["streams"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["codec_type"] == "video")
        .collect();
    assert_eq!(keep_v.len(), 1);
    assert_eq!(keep_v[0]["codec_name"], "png");

    let cover_strip_out = work.path().join("cover_strip");
    let cover_strip = ffbach_cmd()
        .arg(&fixtures.hires_96k_24b_stereo_flac_cover)
        .args(["-f", "mp3", "--strip-cover", "-o"])
        .arg(&cover_strip_out)
        .output()
        .expect("run flac with cover -> mp3 --strip-cover");
    assert!(
        cover_strip.status.success(),
        "stderr:\n{}",
        String::from_utf8_lossy(&cover_strip.stderr)
    );
    let mp3_strip_doc =
        ffprobe_json(&cover_strip_out.join("short_hires_96k_24b_stereo_cover.mp3")).unwrap();
    assert!(
        mp3_strip_doc["streams"]
            .as_array()
            .unwrap()
            .iter()
            .all(|s| s["codec_type"] != "video")
    );

    // Opus always uses -vn even if --keep-cover is passed on CLI.
    let opus_keep_out = work.path().join("opus_keep_cover");
    let opus_keep = ffbach_cmd()
        .arg(&fixtures.alac_48k_24b_cover_png)
        .args(["-f", "opus", "--keep-cover", "-o"])
        .arg(&opus_keep_out)
        .output()
        .expect("run alac png -> opus --keep-cover");
    assert!(opus_keep.status.success());
    let opus_keep_doc =
        ffprobe_json(&opus_keep_out.join("short_alac_48k_24b_cover_png.opus")).unwrap();
    assert!(
        opus_keep_doc["streams"]
            .as_array()
            .unwrap()
            .iter()
            .all(|s| s["codec_type"] != "video")
    );

    // Incompatible BMP cover -> succeeds, omits cover, and prints warning to stderr.
    let bmp_img = work.path().join("bad.bmp");
    let bmp_flac = work.path().join("track_bmp.flac");
    assert!(
        StdCommand::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x64:rate=1:duration=1",
                "-frames:v",
                "1",
                "-c:v",
                "bmp",
            ])
            .arg(&bmp_img)
            .status()
            .unwrap()
            .success()
    );
    assert!(
        StdCommand::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=0.3",
                "-i",
            ])
            .arg(&bmp_img)
            .args([
                "-map",
                "0:a:0",
                "-map",
                "1:v:0",
                "-c:a",
                "flac",
                "-c:v",
                "copy",
                "-disposition:v:0",
                "attached_pic",
            ])
            .arg(&bmp_flac)
            .status()
            .unwrap()
            .success()
    );
    let bmp_out = work.path().join("bmp_out");
    let bmp_res = ffbach_cmd()
        .arg(&bmp_flac)
        .args(["-f", "mp3", "-o"])
        .arg(&bmp_out)
        .output()
        .expect("run flac bmp cover -> mp3");
    let bmp_stderr = String::from_utf8_lossy(&bmp_res.stderr);
    assert!(bmp_res.status.success(), "stderr:\n{bmp_stderr}");
    assert!(
        bmp_stderr.contains("warning") && bmp_stderr.contains("bmp"),
        "expected incompatible cover warning on stderr, got:\n{bmp_stderr}"
    );
    let bmp_mp3_doc = ffprobe_json(&bmp_out.join("track_bmp.mp3")).unwrap();
    assert_eq!(audio_stream(&bmp_mp3_doc)["codec_name"], "mp3");
    assert!(
        bmp_mp3_doc["streams"]
            .as_array()
            .unwrap()
            .iter()
            .all(|s| s["codec_type"] != "video")
    );
    assert_no_leftover_temps(&bmp_out);
}

#[test]
fn e2e_s3_04_cli_dsp_highpass_trim_and_loudnorm_1pass_2pass() {
    use std::process::Command;

    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");

    // 1. Dry-run with --highpass --trim-silence --loudnorm-linear --debug prints Pass 1 + Pass 2
    //    planned commands and DSP specs without creating the output directory.
    let dry_out = work.path().join("dry_out");
    let dry = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args([
            "-f",
            "flac",
            "--highpass",
            "--trim-silence",
            "--loudnorm-linear",
            "--lufs",
            "-16",
            "--tp",
            "-1.5",
            "-n",
            "--debug",
            "-o",
        ])
        .arg(&dry_out)
        .output()
        .expect("run DSP dry-run");
    let dry_stdout = String::from_utf8_lossy(&dry.stdout);
    let dry_stderr = String::from_utf8_lossy(&dry.stderr);
    assert!(dry.status.success(), "stderr:\n{dry_stderr}");
    assert!(!dry_out.exists(), "dry-run must not write output dir");
    assert!(
        dry_stdout.contains("hp=80Hz")
            && dry_stdout.contains("trim")
            && dry_stdout.contains("loudnorm-2pass"),
        "expected DSP tags in dry-run output, got:\n{dry_stdout}"
    );
    assert!(
        dry_stderr.contains("planned pass 1:") && dry_stderr.contains("planned pass 2 (template):"),
        "expected Pass 1 & Pass 2 planned commands in --debug --dry-run, got:\n{dry_stderr}"
    );

    // 2. Real CLI run with --highpass=100 (no loudnorm) on 16-bit WAV -> FLAC emits phase overshoot warning.
    let hp_out = work.path().join("hp_out");
    let hp_res = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-f", "flac", "--highpass=100", "-o"])
        .arg(&hp_out)
        .output()
        .expect("run CLI highpass");
    let hp_stderr = String::from_utf8_lossy(&hp_res.stderr);
    assert!(hp_res.status.success(), "stderr:\n{hp_stderr}");
    assert!(
        hp_stderr.contains("phase overshoot"),
        "expected phase overshoot warning on stderr, got:\n{hp_stderr}"
    );
    let hp_doc = ffprobe_json(&hp_out.join("short_wav_16b_44k1_stereo.flac")).unwrap();
    assert_eq!(audio_stream(&hp_doc)["sample_rate"], "44100");
    assert_no_leftover_temps(&hp_out);

    // 2b. `--highpass <path>` must not swallow positional input path, and `-b 128k` suffix works.
    let hp_pos_out = work.path().join("hp_pos_out");
    let hp_pos = ffbach_cmd()
        .args(["-f", "opus", "-b", "128k", "--highpass"])
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-n", "-o"])
        .arg(&hp_pos_out)
        .output()
        .expect("run CLI --highpass before positional path");
    let hp_pos_stdout = String::from_utf8_lossy(&hp_pos.stdout);
    let hp_pos_stderr = String::from_utf8_lossy(&hp_pos.stderr);
    assert!(hp_pos.status.success(), "stderr:\n{hp_pos_stderr}");
    assert!(
        hp_pos_stdout.contains("hp=80Hz") && hp_pos_stdout.contains("128k"),
        "expected default 80 Hz highpass and 128k bitrate in dry-run output, got:\n{hp_pos_stdout}"
    );

    // 3. Real CLI run with --loudnorm (1-pass) and --loudnorm-linear (2-pass) preserving 44.1 kHz
    //    (never 192 kHz) and handling custom --lufs / --tp negative values.
    let ln1_out = work.path().join("ln1_out");
    let ln1 = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args([
            "-f",
            "flac",
            "--loudnorm",
            "--lufs",
            "-14",
            "--tp",
            "-1.0",
            "-o",
        ])
        .arg(&ln1_out)
        .output()
        .expect("run CLI loudnorm 1-pass");
    assert!(
        ln1.status.success(),
        "1-pass loudnorm stderr:\n{}",
        String::from_utf8_lossy(&ln1.stderr)
    );
    let ln1_doc = ffprobe_json(&ln1_out.join("short_wav_16b_44k1_stereo.flac")).unwrap();
    assert_eq!(audio_stream(&ln1_doc)["sample_rate"], "44100");
    assert_no_leftover_temps(&ln1_out);

    let ln2_out = work.path().join("ln2_out");
    let ln2 = ffbach_cmd()
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args([
            "-f",
            "flac",
            "--highpass",
            "--trim-silence",
            "--silence-threshold",
            "-50dB",
            "--silence-duration",
            "0.5s",
            "--loudnorm-linear",
            "--lufs",
            "-16",
            "--tp",
            "-1.5",
            "-o",
        ])
        .arg(&ln2_out)
        .output()
        .expect("run CLI loudnorm 2-pass full chain");
    assert!(
        ln2.status.success(),
        "2-pass loudnorm stderr:\n{}",
        String::from_utf8_lossy(&ln2.stderr)
    );
    let ln2_doc = ffprobe_json(&ln2_out.join("short_wav_16b_44k1_stereo.flac")).unwrap();
    assert_eq!(audio_stream(&ln2_doc)["sample_rate"], "44100");
    assert_no_leftover_temps(&ln2_out);

    // 4. Silent WAV through CLI --loudnorm-linear completes cleanly with explicit `-inf` warning.
    let silent_src = work.path().join("silent_cli.wav");
    assert!(
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=44100:cl=mono:d=0.5",
                "-c:a",
                "pcm_s16le",
            ])
            .arg(&silent_src)
            .status()
            .unwrap()
            .success()
    );
    let silent_out = work.path().join("silent_out");
    let silent_res = ffbach_cmd()
        .arg(&silent_src)
        .args(["-f", "flac", "--loudnorm-linear", "-o"])
        .arg(&silent_out)
        .output()
        .expect("run CLI loudnorm-linear on silent file");
    let silent_stderr = String::from_utf8_lossy(&silent_res.stderr);
    assert!(silent_res.status.success(), "stderr:\n{silent_stderr}");
    assert!(
        silent_stderr.contains("silent") && silent_stderr.contains("-inf"),
        "expected silent -inf warning on CLI stderr, got:\n{silent_stderr}"
    );
    assert_no_leftover_temps(&silent_out);

    // 5. Validation errors: orphan sub-flags and out-of-range LUFS fail before discovery.
    for (args, expected) in [
        (vec!["--lufs", "-14"], "--loudnorm"),
        (vec!["--silence-threshold", "-45dB"], "--trim-silence"),
        (vec!["--loudnorm", "--lufs", "-2"], "-70..=-5"),
    ] {
        let out = ffbach_cmd()
            .current_dir(work.path())
            .args(&args)
            .output()
            .expect("run invalid DSP CLI args");
        assert!(!out.status.success(), "expected failure for {args:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected),
            "expected '{expected}' in stderr for {args:?}, got:\n{stderr}"
        );
    }
}

fn has_attached_pic(doc: &Value) -> bool {
    doc["streams"].as_array().is_some_and(|streams| {
        streams
            .iter()
            .any(|s| s["disposition"]["attached_pic"].as_i64() == Some(1))
    })
}

#[test]
fn cli_s3_05_presets_builtin_overrides_and_custom_toml() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    // Isolate from any user-installed presets.toml on the host machine.
    let missing_presets = work.path().join("no-user-presets.toml");

    // 1. Built-in `asr` (via alias `whisper`): 16 kHz mono 16-bit FLAC (comp=5), cover stripped.
    let asr_out = work.path().join("asr_out");
    let asr_res = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg(&fixtures.hires_96k_24b_stereo_flac_cover)
        .args(["-p", "whisper", "-o"])
        .arg(&asr_out)
        .output()
        .expect("run -p whisper");
    assert!(
        asr_res.status.success(),
        "whisper stderr:\n{}",
        String::from_utf8_lossy(&asr_res.stderr)
    );
    let asr_doc = ffprobe_json(&asr_out.join("short_hires_96k_24b_stereo_cover.flac")).unwrap();
    let asr_stream = audio_stream(&asr_doc);
    assert_eq!(asr_stream["codec_name"], "flac");
    assert_eq!(asr_stream["sample_rate"], "16000");
    assert_eq!(asr_stream["channels"], 1);
    assert_eq!(asr_stream["bits_per_raw_sample"], "16");
    assert!(!has_attached_pic(&asr_doc), "asr must strip cover art");
    assert_no_leftover_temps(&asr_out);

    // 2. Built-in `voice` (via alias `podcast`): mono 64k Opus, 48 kHz (from 44.1k), HP 80 + loudnorm.
    let voice_out = work.path().join("voice_out");
    let voice_res = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-p", "podcast", "-o"])
        .arg(&voice_out)
        .output()
        .expect("run -p podcast");
    assert!(
        voice_res.status.success(),
        "podcast stderr:\n{}",
        String::from_utf8_lossy(&voice_res.stderr)
    );
    let voice_doc = ffprobe_json(&voice_out.join("short_wav_16b_44k1_stereo.opus")).unwrap();
    let voice_stream = audio_stream(&voice_doc);
    assert_eq!(voice_stream["codec_name"], "opus");
    assert_eq!(voice_stream["sample_rate"], "48000");
    assert_eq!(voice_stream["channels"], 1);
    assert_no_leftover_temps(&voice_out);

    // 3. Built-in `archive`: 96k/24b WAV -> 96k/24b FLAC, and already-matching FLAC with cover -> Stream Copy.
    let archive_out = work.path().join("archive_out");
    let archive_res = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg(&fixtures.hires_96k_24b_stereo_wav)
        .arg(&fixtures.hires_96k_24b_stereo_flac_cover)
        .args(["-p", "archive", "-o"])
        .arg(&archive_out)
        .output()
        .expect("run -p archive");
    let archive_stdout = String::from_utf8_lossy(&archive_res.stdout);
    assert!(
        archive_res.status.success(),
        "archive stdout:\n{archive_stdout}\nstderr:\n{}",
        String::from_utf8_lossy(&archive_res.stderr)
    );
    assert!(
        archive_stdout.contains("1 converted, 1 stream-copied"),
        "archive must convert WAV and stream-copy matching FLAC, got:\n{archive_stdout}"
    );
    let arch_wav_doc = ffprobe_json(&archive_out.join("short_hires_96k_24b_stereo.flac")).unwrap();
    let arch_wav_stream = audio_stream(&arch_wav_doc);
    assert_eq!(arch_wav_stream["codec_name"], "flac");
    assert_eq!(arch_wav_stream["sample_rate"], "96000");
    assert_eq!(arch_wav_stream["channels"], 2);
    assert_eq!(arch_wav_stream["bits_per_raw_sample"], "24");
    let arch_flac_doc =
        ffprobe_json(&archive_out.join("short_hires_96k_24b_stereo_cover.flac")).unwrap();
    assert!(
        has_attached_pic(&arch_flac_doc),
        "archive must preserve embedded cover art"
    );
    assert_no_leftover_temps(&archive_out);

    // 4. Built-in `portable`: .m4a AAC (+faststart), preserves channels, rate, and cover art.
    let portable_out = work.path().join("portable_out");
    let portable_res = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg(&fixtures.hires_96k_24b_stereo_flac_cover)
        .args(["-p", "portable", "-o"])
        .arg(&portable_out)
        .output()
        .expect("run -p portable");
    assert!(
        portable_res.status.success(),
        "portable stderr:\n{}",
        String::from_utf8_lossy(&portable_res.stderr)
    );
    let portable_m4a = portable_out.join("short_hires_96k_24b_stereo_cover.m4a");
    let portable_doc = ffprobe_json(&portable_m4a).unwrap();
    let portable_stream = audio_stream(&portable_doc);
    assert_eq!(portable_stream["codec_name"], "aac");
    assert_eq!(portable_stream["sample_rate"], "96000");
    assert_eq!(portable_stream["channels"], 2);
    assert!(
        has_attached_pic(&portable_doc),
        "portable must preserve embedded cover art"
    );
    let mut m4a_file = File::open(&portable_m4a).unwrap();
    assert!(
        scan_mp4_faststart(&mut m4a_file).unwrap(),
        "portable .m4a must be written with +faststart"
    );
    assert_no_leftover_temps(&portable_out);

    // 5. CLI overrides & negative flags:
    //    - `ffbach -p asr -f wav` silently clears preset `comp=5` and outputs 16 kHz mono 16-bit WAV.
    let asr_wav_out = work.path().join("asr_wav_out");
    let asr_wav_res = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-p", "asr", "-f", "wav", "-o"])
        .arg(&asr_wav_out)
        .output()
        .expect("run -p asr -f wav");
    assert!(
        asr_wav_res.status.success(),
        "asr -f wav stderr:\n{}",
        String::from_utf8_lossy(&asr_wav_res.stderr)
    );
    let asr_wav_doc = ffprobe_json(&asr_wav_out.join("short_wav_16b_44k1_stereo.wav")).unwrap();
    let asr_wav_stream = audio_stream(&asr_wav_doc);
    assert_eq!(asr_wav_stream["codec_name"], "pcm_s16le");
    assert_eq!(asr_wav_stream["sample_rate"], "16000");
    assert_eq!(asr_wav_stream["channels"], 1);
    assert_no_leftover_temps(&asr_wav_out);

    //    - `ffbach -p voice -f flac --no-loudnorm --keep-cover --debug` keeps highpass, drops loudnorm,
    //      and preserves embedded cover art.
    let voice_neg_out = work.path().join("voice_neg_out");
    let voice_neg_res = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg(&fixtures.hires_96k_24b_stereo_flac_cover)
        .args([
            "-p",
            "voice",
            "-f",
            "flac",
            "--no-loudnorm",
            "--keep-cover",
            "--debug",
            "-o",
        ])
        .arg(&voice_neg_out)
        .output()
        .expect("run -p voice --no-loudnorm --keep-cover");
    let voice_neg_stderr = String::from_utf8_lossy(&voice_neg_res.stderr);
    assert!(
        voice_neg_res.status.success(),
        "stderr:\n{voice_neg_stderr}"
    );
    assert!(
        voice_neg_stderr.contains("highpass=f=80:poles=2"),
        "highpass from voice preset must remain active:\n{voice_neg_stderr}"
    );
    assert!(
        !voice_neg_stderr.contains("loudnorm="),
        "--no-loudnorm must disable loudnorm from voice preset:\n{voice_neg_stderr}"
    );
    let voice_neg_doc =
        ffprobe_json(&voice_neg_out.join("short_hires_96k_24b_stereo_cover.flac")).unwrap();
    assert_eq!(audio_stream(&voice_neg_doc)["channels"], 1);
    assert!(
        has_attached_pic(&voice_neg_doc),
        "--keep-cover must override voice preset's --strip-cover"
    );
    assert_no_leftover_temps(&voice_neg_out);

    //    - Explicit incompatible CLI flag (`-p asr -f wav --compression 5`) must fail cleanly.
    let bad_override = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &missing_presets)
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-p", "asr", "-f", "wav", "--compression", "5", "-n"])
        .output()
        .expect("run invalid explicit override");
    assert!(!bad_override.status.success());
    assert!(String::from_utf8_lossy(&bad_override.stderr).contains("--compression"));

    // 6. Custom user `presets.toml` via `FFBACH_PRESETS_PATH` + negative flags `--no-highpass` / `--no-trim-silence`.
    let custom_presets = work.path().join("custom-presets.toml");
    fs::write(
        &custom_presets,
        r#"
[custom_speech]
aliases = ["cs"]
format = "wav"
bits = 16
channels = "mono"
sample_rate = 16000
highpass = 100
trim_silence = true
silence_threshold = -45.0
silence_duration = 0.4
strip_cover = true
"#,
    )
    .unwrap();

    let custom_out = work.path().join("custom_out");
    let custom_res = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &custom_presets)
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-p", "cs", "--debug", "-o"])
        .arg(&custom_out)
        .output()
        .expect("run custom preset alias cs");
    let custom_stderr = String::from_utf8_lossy(&custom_res.stderr);
    assert!(custom_res.status.success(), "stderr:\n{custom_stderr}");
    assert!(custom_stderr.contains("highpass=f=100:poles=2"));
    assert!(custom_stderr.contains("silenceremove="));
    let custom_doc = ffprobe_json(&custom_out.join("short_wav_16b_44k1_stereo.wav")).unwrap();
    let custom_stream = audio_stream(&custom_doc);
    assert_eq!(custom_stream["codec_name"], "pcm_s16le");
    assert_eq!(custom_stream["sample_rate"], "16000");
    assert_eq!(custom_stream["channels"], 1);
    assert_no_leftover_temps(&custom_out);

    let custom_neg = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &custom_presets)
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args([
            "-p",
            "custom_speech",
            "--no-highpass",
            "--no-trim-silence",
            "-n",
            "--debug",
        ])
        .output()
        .expect("run custom preset with --no-highpass --no-trim-silence");
    let custom_neg_stderr = String::from_utf8_lossy(&custom_neg.stderr);
    assert!(custom_neg.status.success(), "stderr:\n{custom_neg_stderr}");
    assert!(!custom_neg_stderr.contains("highpass="));
    assert!(!custom_neg_stderr.contains("silenceremove="));

    // Unknown preset fails cleanly listing built-in + custom presets.
    let unknown_res = ffbach_cmd()
        .env(PRESETS_PATH_ENV, &custom_presets)
        .arg(&fixtures.wav_16b_44k1_stereo)
        .args(["-p", "does_not_exist"])
        .output()
        .expect("run unknown preset");
    assert!(!unknown_res.status.success());
    let unknown_err = String::from_utf8_lossy(&unknown_res.stderr);
    assert!(
        unknown_err.contains("unknown preset 'does_not_exist'")
            && unknown_err.contains("asr (whisper)")
            && unknown_err.contains("custom_speech (cs)"),
        "unexpected unknown preset error:\n{unknown_err}"
    );

    // 7. Verify zero trailing `auto_aresample` between final `aresample` and `format_out` for all
    //    four built-in presets via `ffmpeg -loglevel verbose`.
    let catalog = PresetCatalog::built_in();
    let mut probe_file = File::open(&fixtures.hires_96k_24b_stereo_wav).unwrap();
    let probe = probe_native(&mut probe_file, Some("wav")).unwrap();
    let caps = PlannerCapabilities {
        has_libsoxr: true,
        has_libfdk_aac: false,
        ..PlannerCapabilities::default()
    };
    for preset_name in ["asr", "voice", "archive", "portable"] {
        let spec = &catalog.resolve(preset_name).unwrap().spec;
        let cfg = resolve_preset_job_config(Some(spec), &JobOverrides::default()).unwrap();
        let planned = plan_conversion(&probe, &cfg, caps).unwrap();
        let out_file = work
            .path()
            .join(format!("verbose_{preset_name}.{}", planned.plan.container));
        let report = run_conversion_plan_verbose(
            &fixtures.hires_96k_24b_stereo_wav,
            &out_file,
            &planned.plan,
        )
        .unwrap_or_else(|err| panic!("verbose ffmpeg run failed for preset {preset_name}: {err}"));
        assert!(
            report.trailing_auto_aresample.is_empty(),
            "preset '{preset_name}' produced trailing auto_aresample before format_out: {:?}\nstderr:\n{}",
            report.trailing_auto_aresample,
            report.stderr
        );
    }
}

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
        stdout.contains("[OK]") && stdout.contains("track_a.wav") && stdout.contains("track_b.wav"),
        "expected per-file linear completion logs on stdout:\n{stdout}"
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
fn info_batch_modal_anomalies_and_exports() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let sub = work.path().join("nested");
    fs::create_dir_all(&sub).unwrap();

    // Majority (2x): WAV 16b 2ch 44.1kHz; anomalies: Hi-Res FLAC 24b 2ch 96kHz (nested) + Opus mono 48kHz.
    let wav1 = work.path().join("track_01.wav");
    let wav2 = work.path().join("track_02.wav");
    let opus_anom = work.path().join("voice_note.opus");
    let flac_nested = sub.join("master_96k.flac");

    fs::copy(&fixtures.wav_16b_44k1_stereo, &wav1).unwrap();
    fs::copy(&fixtures.wav_16b_44k1_stereo, &wav2).unwrap();
    fs::copy(&fixtures.opus_48k_mono, &opus_anom).unwrap();
    fs::copy(&fixtures.hires_96k_24b_stereo_flac_cover, &flac_nested).unwrap();

    // 1. Default non-recursive table output on cwd (non-TTY pipe -> zero ANSI escapes).
    let table_out = ffbach_cmd()
        .current_dir(work.path())
        .args(["info"])
        .output()
        .expect("run ffbach info");
    let table_stdout = String::from_utf8_lossy(&table_out.stdout);
    let table_stderr = String::from_utf8_lossy(&table_out.stderr);
    assert!(
        table_out.status.success(),
        "ffbach info failed:\nstdout:\n{table_stdout}\nstderr:\n{table_stderr}"
    );
    assert!(
        !table_stdout.contains('\x1b'),
        "piped ffbach info table must contain zero ANSI escapes:\n{table_stdout}"
    );
    assert!(
        table_stdout
            .contains("Modal profile: pcm_s16le 16b 2ch 44.1kHz (2/3 files) | 1 anomaly(ies)"),
        "expected modal profile with 1 anomaly in table:\n{table_stdout}"
    );
    assert!(table_stdout.contains("track_01.wav"));
    assert!(table_stdout.contains("voice_note.opus"));
    assert!(
        !table_stdout.contains("master_96k.flac"),
        "non-recursive info must not scan nested dir"
    );

    // 2. Recursive `--json` export to stdout.
    let json_out = ffbach_cmd()
        .current_dir(work.path())
        .args(["info", "-R", "--json"])
        .output()
        .expect("run ffbach info -R --json");
    let json_stdout = String::from_utf8_lossy(&json_out.stdout);
    let json_stderr = String::from_utf8_lossy(&json_out.stderr);
    assert!(
        json_out.status.success(),
        "ffbach info -R --json failed:\nstdout:\n{json_stdout}\nstderr:\n{json_stderr}"
    );
    let parsed: Value = serde_json::from_str(&json_stdout).expect("valid JSON report");
    assert_eq!(parsed["total_files"], 4);
    assert_eq!(parsed["probed_files"], 4);
    assert_eq!(parsed["error_count"], 0);
    assert_eq!(parsed["anomaly_count"], 2);
    assert_eq!(parsed["modal"]["signature"]["codec"], "pcm_s16le");
    assert_eq!(parsed["modal"]["signature"]["sample_rate"], 44_100);
    assert_eq!(parsed["modal"]["count"], 2);
    assert_eq!(parsed["modal"]["total"], 4);

    let files = parsed["files"].as_array().expect("files array");
    let flac_row = files
        .iter()
        .find(|f| {
            f["path"]
                .as_str()
                .is_some_and(|p| p.contains("master_96k.flac"))
        })
        .expect("nested flac present");
    assert_eq!(flac_row["is_anomaly"], true);
    assert_eq!(flac_row["anomalies"]["codec"], true);
    assert_eq!(flac_row["anomalies"]["sample_format"], true);
    assert_eq!(flac_row["anomalies"]["channels"], false);
    assert_eq!(flac_row["anomalies"]["sample_rate"], true);

    // 3. `--csv` and `--md` exports to `--out <FILE>` (plus extension inference).
    let csv_path = work.path().join("reports").join("audit.csv");
    let csv_out = ffbach_cmd()
        .current_dir(work.path())
        .args(["info", "-R", "--csv", "--out"])
        .arg(&csv_path)
        .output()
        .expect("run ffbach info --csv --out");
    assert!(
        csv_out.status.success(),
        "csv export failed: {}",
        String::from_utf8_lossy(&csv_out.stderr)
    );
    assert!(
        csv_out.stdout.is_empty(),
        "expected empty stdout when writing --out"
    );
    let csv_text = fs::read_to_string(&csv_path).expect("read csv report");
    let csv_lines: Vec<&str> = csv_text.lines().collect();
    assert_eq!(csv_lines.len(), 5, "header + 4 files in CSV:\n{csv_text}");
    assert!(csv_lines[0].starts_with("path,container,codec,"));
    assert!(csv_text.contains("master_96k.flac"));
    assert_no_leftover_temps(csv_path.parent().unwrap());

    // Extension inference: `--out reports/audit.md` without `--md`.
    let md_path = work.path().join("reports").join("audit.md");
    let md_out = ffbach_cmd()
        .current_dir(work.path())
        .args(["info", "-R", "--out"])
        .arg(&md_path)
        .output()
        .expect("run ffbach info --out audit.md");
    assert!(
        md_out.status.success(),
        "md export failed: {}",
        String::from_utf8_lossy(&md_out.stderr)
    );
    let md_text = fs::read_to_string(&md_path).expect("read md report");
    assert!(md_text.contains("# ffbach info Report"));
    assert!(md_text.contains("**anomaly**"));
    assert!(md_text.contains("**96kHz**"));
    assert_no_leftover_temps(md_path.parent().unwrap());

    // 4. Stdin (`-`) input + partial probe failure -> full report emitted + non-zero exit.
    let corrupt = work.path().join("broken.wav");
    fs::write(&corrupt, b"not valid audio data").unwrap();
    let stdin_payload = format!(
        "{}\n{}\n{}\n",
        wav1.display(),
        wav2.display(),
        corrupt.display()
    );
    let stdin_out = ffbach_cmd()
        .current_dir(work.path())
        .args(["info", "-", "--json"])
        .write_stdin(stdin_payload)
        .output()
        .expect("run ffbach info - --json");
    assert!(
        !stdin_out.status.success(),
        "partial probe failure must return non-zero exit"
    );
    let stdin_json: Value =
        serde_json::from_slice(&stdin_out.stdout).expect("valid JSON even on partial failure");
    assert_eq!(stdin_json["total_files"], 3);
    assert_eq!(stdin_json["probed_files"], 2);
    assert_eq!(stdin_json["error_count"], 1);
    assert_eq!(stdin_json["anomaly_count"], 0);
    assert_eq!(stdin_json["errors"][0]["path"], "broken.wav");
}

#[test]
fn cli_info_deep_out_exports_json_csv_md() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let nested = work.path().join("album");
    fs::create_dir_all(&nested).unwrap();

    let wav_a = work.path().join("01_stereo.wav");
    let wav_b = work.path().join("02_stereo.wav");
    let hi_res = nested.join("03_hires.flac");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &wav_a).unwrap();
    fs::copy(&fixtures.wav_16b_44k1_stereo, &wav_b).unwrap();
    fs::copy(&fixtures.hires_96k_24b_stereo_flac_cover, &hi_res).unwrap();

    // Synthesize a dual-mono + leading-silence WAV to exercise multiple Advisor rules in one pass.
    let dual_sil = nested.join("04_dual_silence.wav");
    let gen_out = std::process::Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=stereo:d=1.2[s];\
             sine=f=440:r=44100:d=1.0,volume=0.8,pan=stereo|c0=c0|c1=c0[t];\
             [s][t]concat=n=2:v=0:a=1",
            "-c:a",
            "pcm_s16le",
        ])
        .arg(&dual_sil)
        .output()
        .expect("generate synthetic dual-mono silence wav");
    assert!(
        gen_out.status.success(),
        "lavfi failed: {}",
        String::from_utf8_lossy(&gen_out.stderr)
    );

    // Record source bytes before audit to guarantee advisory-only immutability.
    let before_a = fs::read(&wav_a).unwrap();
    let before_dual = fs::read(&dual_sil).unwrap();

    // 1. `ffbach info --deep -R --out reports/deep.json` (extension-inferred JSON).
    let json_path = work.path().join("reports").join("deep.json");
    let json_res = ffbach_cmd()
        .current_dir(work.path())
        .args(["info", "--deep", "-R", "-j", "2", "--out"])
        .arg(&json_path)
        .output()
        .expect("run ffbach info --deep --out deep.json");
    let json_stderr = String::from_utf8_lossy(&json_res.stderr);
    assert!(
        json_res.status.success(),
        "info --deep --out deep.json failed:\nstdout:\n{}\nstderr:\n{json_stderr}",
        String::from_utf8_lossy(&json_res.stdout)
    );
    assert!(
        json_res.stdout.is_empty(),
        "stdout must remain empty when writing --out"
    );
    assert_no_leftover_temps(json_path.parent().unwrap());

    let json_text = fs::read_to_string(&json_path).expect("read deep.json");
    let parsed: Value = serde_json::from_str(&json_text).expect("valid deep audit JSON");
    assert_eq!(parsed["total_files"], 4);
    assert_eq!(parsed["audited_files"], 4);
    assert_eq!(parsed["error_count"], 0);
    assert!(
        parsed["loudness_spread"]["measured_count"]
            .as_u64()
            .unwrap_or(0)
            >= 3
    );

    let files = parsed["files"].as_array().expect("files array");
    let dual_entry = files
        .iter()
        .find(|f| {
            f["path"]
                .as_str()
                .is_some_and(|p| p.contains("04_dual_silence.wav"))
        })
        .expect("dual-mono silence file present");
    assert_eq!(dual_entry["signal"]["is_dual_mono"], true);
    assert!(
        dual_entry["signal"]["silence"]["leading_secs"]
            .as_f64()
            .unwrap_or(0.0)
            >= 1.0
    );

    let recs = parsed["recommendations"]
        .as_array()
        .expect("recommendations array");
    let rec_rules: Vec<&str> = recs.iter().filter_map(|r| r["rule"].as_str()).collect();
    assert!(
        rec_rules.contains(&"DualMono"),
        "expected DualMono recommendation, got {rec_rules:?}"
    );
    assert!(
        rec_rules.contains(&"ExcessiveSilence"),
        "expected ExcessiveSilence recommendation, got {rec_rules:?}"
    );
    assert!(
        rec_rules.contains(&"ModalDeviation"),
        "expected ModalDeviation recommendation, got {rec_rules:?}"
    );

    // 2. `ffbach info --deep -R --out reports/deep.csv` (extension-inferred CSV).
    let csv_path = work.path().join("reports").join("deep.csv");
    let csv_res = ffbach_cmd()
        .current_dir(work.path())
        .args(["info", "--deep", "-R", "--out"])
        .arg(&csv_path)
        .output()
        .expect("run ffbach info --deep --out deep.csv");
    assert!(
        csv_res.status.success(),
        "info --deep csv failed: {}",
        String::from_utf8_lossy(&csv_res.stderr)
    );
    let csv_text = fs::read_to_string(&csv_path).expect("read deep.csv");
    let csv_lines: Vec<&str> = csv_text.lines().collect();
    assert_eq!(csv_lines.len(), 5, "header + 4 files in CSV:\n{csv_text}");
    assert!(csv_lines[0].contains(",lufs,lra_lu,true_peak_dbtp,"));
    assert!(csv_text.contains("--trim-silence"));
    assert!(csv_text.contains("-c mono"));
    assert_no_leftover_temps(csv_path.parent().unwrap());

    // 3. `ffbach info --deep -R --out reports/deep.md` (extension-inferred Markdown).
    let md_path = work.path().join("reports").join("deep.md");
    let md_res = ffbach_cmd()
        .current_dir(work.path())
        .args(["info", "--deep", "-R", "--out"])
        .arg(&md_path)
        .output()
        .expect("run ffbach info --deep --out deep.md");
    assert!(
        md_res.status.success(),
        "info --deep md failed: {}",
        String::from_utf8_lossy(&md_res.stderr)
    );
    let md_text = fs::read_to_string(&md_path).expect("read deep.md");
    assert!(md_text.contains("# ffbach Deep Folder Audit Report"));
    assert!(md_text.contains("## Advisory Recommendations (Non-Binding)"));
    assert!(md_text.contains("`-c mono`"));
    assert!(md_text.contains("`--trim-silence`"));
    assert_no_leftover_temps(md_path.parent().unwrap());

    // 4. Default table output to stdout (non-TTY -> zero ANSI escapes).
    let table_res = ffbach_cmd()
        .current_dir(work.path())
        .args(["info", "--deep", "-R"])
        .output()
        .expect("run ffbach info --deep -R");
    let table_stdout = String::from_utf8_lossy(&table_res.stdout);
    assert!(
        table_res.status.success(),
        "info --deep table failed: {}",
        String::from_utf8_lossy(&table_res.stderr)
    );
    assert!(
        !table_stdout.contains('\x1b'),
        "non-TTY audit table must not emit ANSI escapes"
    );
    assert!(table_stdout.contains("Advisory recommendations"));

    // 5. Advisory-only guarantee: source files are byte-for-byte untouched.
    assert_eq!(fs::read(&wav_a).unwrap(), before_a);
    assert_eq!(fs::read(&dual_sil).unwrap(), before_dual);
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
fn cli_hybrid_contract_24bit_alac_flac_zero_auto_aresample_and_info_csv_stdout() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let out_dir = work.path().join("out_24b");

    // 1. CLI converts Hi-Res 96k/24b WAV -> ALAC 48k/24b and FLAC 48k/24b; verify ffprobe
    //    `bits_per_raw_sample == "24"` on both lossless containers.
    let alac_run = ffbach_cmd()
        .arg(&fixtures.hires_96k_24b_stereo_wav)
        .args(["-f", "alac", "-r", "48", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run ffbach hires -> alac 48k/24b");
    assert!(
        alac_run.status.success(),
        "alac 24b failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&alac_run.stdout),
        String::from_utf8_lossy(&alac_run.stderr)
    );
    let alac_out = out_dir.join("short_hires_96k_24b_stereo.m4a");
    let alac_doc = ffprobe_json(&alac_out).expect("ffprobe ALAC 24b");
    let alac_stream = audio_stream(&alac_doc);
    assert_eq!(alac_stream["codec_name"], "alac");
    assert_eq!(alac_stream["sample_rate"], "48000");
    assert_eq!(alac_stream["sample_fmt"], "s32p");
    assert_eq!(alac_stream["bits_per_raw_sample"], "24");

    let flac_run = ffbach_cmd()
        .arg(&fixtures.hires_96k_24b_stereo_wav)
        .args(["-f", "flac", "-r", "48", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run ffbach hires -> flac 48k/24b");
    assert!(
        flac_run.status.success(),
        "flac 24b failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&flac_run.stdout),
        String::from_utf8_lossy(&flac_run.stderr)
    );
    let flac_out = out_dir.join("short_hires_96k_24b_stereo.flac");
    let flac_doc = ffprobe_json(&flac_out).expect("ffprobe FLAC 24b");
    let flac_stream = audio_stream(&flac_doc);
    assert_eq!(flac_stream["codec_name"], "flac");
    assert_eq!(flac_stream["sample_rate"], "48000");
    assert_eq!(flac_stream["sample_fmt"], "s32");
    assert_eq!(flac_stream["bits_per_raw_sample"], "24");
    assert_no_leftover_temps(&out_dir);

    // 2. Verify zero trailing `auto_aresample` between `aresample` and `format_out` via
    //    `ffmpeg -loglevel verbose` for both 24-bit plans.
    let mut probe_file = File::open(&fixtures.hires_96k_24b_stereo_wav).unwrap();
    let probe = probe_native(&mut probe_file, Some("wav")).unwrap();
    let caps = PlannerCapabilities {
        has_libsoxr: true,
        has_libfdk_aac: false,
        ..PlannerCapabilities::default()
    };
    let verbose_dir = work.path().join("verbose");
    fs::create_dir_all(&verbose_dir).unwrap();
    for (target, ext) in [
        (ffbach_core::TargetFormat::Alac, "m4a"),
        (ffbach_core::TargetFormat::Flac, "flac"),
    ] {
        let mut cfg = ffbach_core::JobConfig::default();
        cfg.format = target;
        cfg.sample_rate = Some(48_000);
        let planned = plan_conversion(&probe, &cfg, caps).unwrap();
        let dst = verbose_dir.join(format!("check_24b.{ext}"));
        let report =
            run_conversion_plan_verbose(&fixtures.hires_96k_24b_stereo_wav, &dst, &planned.plan)
                .unwrap();
        assert!(
            report.trailing_auto_aresample.is_empty(),
            "unexpected trailing auto_aresample for {target:?}: {:?}",
            report.trailing_auto_aresample
        );
    }

    // 3. `ffbach info --csv` direct to stdout (no `--out`): RFC-4180 CSV header + 2 rows, zero ANSI.
    let csv_stdout_run = ffbach_cmd()
        .args(["info", "--csv"])
        .arg(&out_dir)
        .output()
        .expect("run ffbach info --csv stdout");
    let csv_stdout = String::from_utf8_lossy(&csv_stdout_run.stdout);
    let csv_stderr = String::from_utf8_lossy(&csv_stdout_run.stderr);
    assert!(
        csv_stdout_run.status.success(),
        "ffbach info --csv failed:\nstdout:\n{csv_stdout}\nstderr:\n{csv_stderr}"
    );
    assert!(
        csv_stderr.is_empty(),
        "expected empty stderr for info --csv, got:\n{csv_stderr}"
    );
    assert!(
        !csv_stdout.contains('\x1b'),
        "info --csv stdout must contain zero ANSI escapes"
    );
    let lines: Vec<&str> = csv_stdout.lines().collect();
    assert_eq!(
        lines.len(),
        3,
        "expected header + 2 rows in CSV:\n{csv_stdout}"
    );
    assert!(lines[0].starts_with("path,container,codec,is_lossy,bit_depth,"));
    assert!(
        csv_stdout.contains(",alac,false,24b,2,"),
        "expected ALAC 24b stereo row in CSV:\n{csv_stdout}"
    );
    assert!(
        csv_stdout.contains(",flac,false,24b,2,"),
        "expected FLAC 24b stereo row in CSV:\n{csv_stdout}"
    );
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
fn cli_e2e_info_anomalies_only_summary_and_combined_action_flags() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");

    let normal_a = work.path().join("normal_a.wav");
    let normal_b = work.path().join("normal_b.wav");
    let outlier = work.path().join("outlier_hires.wav");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &normal_a).unwrap();
    fs::copy(&fixtures.wav_16b_44k1_stereo, &normal_b).unwrap();
    fs::copy(&fixtures.hires_96k_24b_stereo_wav, &outlier).unwrap();

    // 1. `info --anomalies-only`: shows only the modal outlier while preserving full batch totals.
    let anom_res = ffbach_cmd()
        .current_dir(work.path())
        .args(["info", ".", "--anomalies-only"])
        .output()
        .expect("run ffbach info --anomalies-only");
    assert!(
        anom_res.status.success(),
        "info --anomalies-only failed:\n{}",
        String::from_utf8_lossy(&anom_res.stderr)
    );
    let anom_stdout = String::from_utf8_lossy(&anom_res.stdout);
    assert!(
        anom_stdout.contains("outlier_hires.wav"),
        "expected outlier row:\n{anom_stdout}"
    );
    assert!(
        !anom_stdout.contains("normal_a.wav") && !anom_stdout.contains("normal_b.wav"),
        "expected non-anomalous rows filtered out:\n{anom_stdout}"
    );
    assert!(
        anom_stdout.contains("3 file(s) scanned (3 probed, 0 error(s))"),
        "expected full batch totals in summary:\n{anom_stdout}"
    );

    // 2. `info --summary`: omits per-file rows while keeping Modal profile + Summary.
    let summary_res = ffbach_cmd()
        .current_dir(work.path())
        .args(["info", ".", "--summary"])
        .output()
        .expect("run ffbach info --summary");
    assert!(summary_res.status.success());
    let summary_stdout = String::from_utf8_lossy(&summary_res.stdout);
    assert!(
        !summary_stdout.contains("outlier_hires.wav") && !summary_stdout.contains("normal_a.wav"),
        "expected per-file rows omitted in --summary:\n{summary_stdout}"
    );
    assert!(
        summary_stdout.contains("Modal profile:")
            && summary_stdout.contains("3 file(s) scanned (3 probed, 0 error(s))"),
        "expected modal profile + summary:\n{summary_stdout}"
    );

    // 3. `info --deep --summary`: omits file table yet emits Advisory recommendations + Combined ACTION flags line.
    let deep_res = ffbach_cmd()
        .current_dir(work.path())
        .args(["info", ".", "--deep", "--summary"])
        .output()
        .expect("run ffbach info --deep --summary");
    assert!(
        deep_res.status.success(),
        "info --deep --summary failed:\n{}",
        String::from_utf8_lossy(&deep_res.stderr)
    );
    let deep_stdout = String::from_utf8_lossy(&deep_res.stdout);
    assert!(
        !deep_stdout.contains("outlier_hires.wav"),
        "expected per-file rows omitted in --deep --summary:\n{deep_stdout}"
    );
    assert!(
        deep_stdout.contains("Advisory recommendations"),
        "expected Advisor section:\n{deep_stdout}"
    );
    assert!(
        deep_stdout.contains("Combined suggested ACTION flags (preview with `-n`):"),
        "expected combined ACTION flags line:\n{deep_stdout}"
    );

    // 4. `info --anomalies-only --summary` must be rejected by clap.
    let conflict = ffbach_cmd()
        .current_dir(work.path())
        .args(["info", ".", "--anomalies-only", "--summary"])
        .output()
        .expect("run conflicting info flags");
    assert!(!conflict.status.success());
}

#[test]
fn cli_e2e_presets_list_and_init_no_overwrite() {
    let work = TempDir::new().expect("temp workdir");
    let presets_path = work.path().join("cfg").join("presets.toml");

    // 1. Before init: lists built-ins and reports presets.toml not found + --init hint.
    let list_before = ffbach_cmd()
        .current_dir(work.path())
        .env(PRESETS_PATH_ENV, &presets_path)
        .args(["presets"])
        .output()
        .expect("run ffbach presets");
    assert!(
        list_before.status.success(),
        "ffbach presets failed:\n{}",
        String::from_utf8_lossy(&list_before.stderr)
    );
    let before_stdout = String::from_utf8_lossy(&list_before.stdout);
    for expected in [
        "asr",
        "whisper",
        "voice",
        "podcast",
        "archive",
        "portable",
        "not found",
        "ffbach presets --init",
    ] {
        assert!(
            before_stdout.contains(expected),
            "expected '{expected}' in presets listing:\n{before_stdout}"
        );
    }

    // 2. `ffbach presets --init` creates parent directory and commented starter presets.toml.
    let init_ok = ffbach_cmd()
        .current_dir(work.path())
        .env(PRESETS_PATH_ENV, &presets_path)
        .args(["presets", "--init"])
        .output()
        .expect("run ffbach presets --init");
    assert!(
        init_ok.status.success(),
        "ffbach presets --init failed:\n{}",
        String::from_utf8_lossy(&init_ok.stderr)
    );
    assert!(presets_path.is_file(), "starter presets.toml must exist");
    let scaffolded = fs::read_to_string(&presets_path).unwrap();
    assert!(scaffolded.contains("# [audiobook]"));

    // 3. Add a custom preset, then run `--init` again -> must refuse without overwriting.
    let custom_toml = r#"
[custom_lecture]
aliases = ["lec"]
format = "opus"
channels = "mono"
bitrate = 48
highpass = 100
strip_cover = true
"#;
    fs::write(&presets_path, custom_toml).unwrap();

    let init_again = ffbach_cmd()
        .current_dir(work.path())
        .env(PRESETS_PATH_ENV, &presets_path)
        .args(["presets", "--init"])
        .output()
        .expect("run ffbach presets --init on existing file");
    assert!(!init_again.status.success());
    let init_again_stderr = String::from_utf8_lossy(&init_again.stderr);
    assert!(
        init_again_stderr.contains("already exists")
            && init_again_stderr.contains("not overwritten"),
        "expected no-overwrite error:\n{init_again_stderr}"
    );
    assert_eq!(
        fs::read_to_string(&presets_path).unwrap(),
        custom_toml,
        "existing presets.toml must remain untouched"
    );

    // 4. `ffbach presets` now displays the loaded custom preset alongside built-ins.
    let list_after = ffbach_cmd()
        .current_dir(work.path())
        .env(PRESETS_PATH_ENV, &presets_path)
        .args(["presets"])
        .output()
        .expect("run ffbach presets after custom config");
    assert!(list_after.status.success());
    let after_stdout = String::from_utf8_lossy(&list_after.stdout);
    for expected in [
        "custom_lecture",
        "lec",
        "opus (48k)",
        "highpass=100Hz",
        "loaded, 1 custom preset(s)",
    ] {
        assert!(
            after_stdout.contains(expected),
            "expected '{expected}' in custom presets listing:\n{after_stdout}"
        );
    }
}
