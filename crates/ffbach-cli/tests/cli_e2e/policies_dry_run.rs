use crate::{assert_no_leftover_temps, audio_stream, ffbach_cmd, shared_fixtures};
use ffbach_testkit::ffprobe_json;
use std::fs::{self, File};
use std::path::Path;
use std::time::{Duration, SystemTime};
use tempfile::TempDir;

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
fn dry_run_honors_quiet_flag() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let in_dir = work.path().join("in");
    let out_dir = work.path().join("out");
    fs::create_dir_all(&in_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    let good = in_dir.join("good.wav");
    let existing_skip = in_dir.join("skip_me.wav");
    fs::copy(&fixtures.wav_32f_48k_stereo, &good).unwrap();
    fs::copy(&fixtures.wav_16b_44k1_stereo, &existing_skip).unwrap();
    // Pre-existing file triggers SkipExisting + skip hint when not quiet.
    fs::write(out_dir.join("skip_me.wav"), b"existing").unwrap();

    // 1. Successful `-n -q` suppresses plan, skip hint, and warnings (both stdout & stderr empty).
    let quiet_ok = ffbach_cmd()
        .current_dir(work.path())
        .arg(&in_dir)
        .args(["-f", "wav", "-n", "-q", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run -n -q on valid batch");
    let ok_stdout = String::from_utf8_lossy(&quiet_ok.stdout);
    let ok_stderr = String::from_utf8_lossy(&quiet_ok.stderr);
    assert!(
        quiet_ok.status.success(),
        "expected success for -n -q; stdout:\n{ok_stdout}\nstderr:\n{ok_stderr}"
    );
    assert!(
        ok_stdout.trim().is_empty(),
        "expected empty stdout under -n -q, got:\n{ok_stdout}"
    );
    assert!(
        ok_stderr.trim().is_empty(),
        "expected empty stderr under -n -q, got:\n{ok_stderr}"
    );
    assert!(
        !out_dir.join("good.wav").exists(),
        "-n -q must not write output files"
    );

    // 2. Failing `--dry-run --quiet` keeps stdout empty but still reports errors on stderr.
    let corrupt = in_dir.join("corrupt.wav");
    fs::write(&corrupt, b"invalid audio bytes").unwrap();

    let quiet_err = ffbach_cmd()
        .current_dir(work.path())
        .arg(&in_dir)
        .args(["-f", "flac", "--dry-run", "--quiet", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run --dry-run --quiet with corrupt input");
    let err_stdout = String::from_utf8_lossy(&quiet_err.stdout);
    let err_stderr = String::from_utf8_lossy(&quiet_err.stderr);
    assert!(
        !quiet_err.status.success(),
        "expected non-zero exit for --dry-run --quiet with corrupt input"
    );
    assert!(
        err_stdout.trim().is_empty(),
        "expected empty stdout under --dry-run --quiet even with errors, got:\n{err_stdout}"
    );
    assert!(
        err_stderr.contains("Errors (1):") && err_stderr.contains("corrupt.wav"),
        "expected concise error report on stderr under --dry-run --quiet, got:\n{err_stderr}"
    );
    assert!(!out_dir.join("good.flac").exists());
}

#[test]
fn dry_run_explain_reports_decisions_and_groups_identical_jobs() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let in_dir = work.path().join("in");
    let out_dir = work.path().join("out");
    fs::create_dir_all(&in_dir).unwrap();

    // 4 identical 16-bit 44.1 kHz WAVs -> should collapse into one grouped CONVERT entry (+1 more).
    for idx in 1..=4 {
        fs::copy(
            &fixtures.wav_16b_44k1_stereo,
            in_dir.join(format!("identical_{idx}.wav")),
        )
        .unwrap();
    }
    // 1 distinct 32-bit float 48 kHz WAV -> separate CONVERT group with 24-bit auto + soxr 28.
    fs::copy(&fixtures.wav_32f_48k_stereo, in_dir.join("float_48k.wav")).unwrap();

    let out = ffbach_cmd()
        .current_dir(work.path())
        .arg(&in_dir)
        .args(["-f", "flac", "-r", "48", "--dry-run", "--explain", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run --dry-run --explain");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        !out_dir.exists(),
        "--dry-run --explain must not write files"
    );
    assert!(
        stdout.contains("Planner explanation:"),
        "expected Planner explanation section on stdout:\n{stdout}"
    );
    assert!(
        stdout.contains("4 files (") && stdout.contains("+1 more)"),
        "expected 4 identical WAVs grouped with +1 more:\n{stdout}"
    );
    assert!(
        stdout.contains("16-bit (auto)") && stdout.contains("triangular_hp"),
        "expected 16-bit auto + triangular_hp dithering rationale for resampled 16-bit WAVs:\n{stdout}"
    );
    assert!(
        stdout.contains("24-bit (auto)") && stdout.contains("keep 48 kHz"),
        "expected separate 24-bit auto + keep 48 kHz rationale for float 48 kHz WAV:\n{stdout}"
    );

    // Stream copy + cover art rationale via `--dry-run --explain`.
    let copy_dir = work.path().join("copy_in");
    fs::create_dir_all(&copy_dir).unwrap();
    fs::copy(
        &fixtures.wav_16b_44k1_stereo,
        copy_dir.join("already_wav.wav"),
    )
    .unwrap();
    fs::copy(
        &fixtures.hires_96k_24b_stereo_flac_cover,
        copy_dir.join("with_cover.flac"),
    )
    .unwrap();

    let copy_out = ffbach_cmd()
        .current_dir(work.path())
        .arg(&copy_dir)
        .args(["-f", "wav", "-n", "--explain", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run stream-copy + cover --explain");
    let copy_stdout = String::from_utf8_lossy(&copy_out.stdout);
    let copy_stderr = String::from_utf8_lossy(&copy_out.stderr);
    assert!(
        copy_out.status.success(),
        "stdout:\n{copy_stdout}\nstderr:\n{copy_stderr}"
    );
    assert!(
        copy_stdout.contains("stream-copy (fs::copy)"),
        "expected fs::copy rationale:\n{copy_stdout}"
    );
    assert!(
        copy_stdout.contains("cover art:") && copy_stdout.contains("strip (-vn)"),
        "expected cover art strip rationale for WAV target:\n{copy_stdout}"
    );
}

#[test]
fn live_convert_explain_routes_to_stderr_and_converts_files() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let in_dir = work.path().join("in");
    let out_dir = work.path().join("out");
    fs::create_dir_all(&in_dir).unwrap();

    fs::copy(&fixtures.wav_16b_44k1_stereo, in_dir.join("clip.wav")).unwrap();

    let run = ffbach_cmd()
        .current_dir(work.path())
        .arg(&in_dir)
        .args(["-f", "flac", "--explain", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run live convert --explain");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        stderr.contains("Planner explanation:") && stderr.contains("16-bit (auto)"),
        "expected Planner explanation on stderr during live convert:\nstderr:\n{stderr}\nstdout:\n{stdout}"
    );
    assert!(
        !stdout.contains("Planner explanation:"),
        "stdout must stay clean for final summary during live convert:\nstdout:\n{stdout}"
    );
    assert!(
        stdout.contains("1 converted"),
        "expected final summary on stdout:\n{stdout}"
    );

    let flac_out = out_dir.join("clip.flac");
    assert!(flac_out.exists());
    let meta = ffprobe_json(&flac_out).expect("ffprobe converted flac");
    assert_eq!(audio_stream(&meta)["codec_name"], "flac");
    assert_eq!(audio_stream(&meta)["sample_rate"], "44100");
    assert_no_leftover_temps(&out_dir);
}

#[test]
fn dry_run_shows_estimated_output_and_ignore_disk_space_flag_succeeds() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let in_dir = work.path().join("in");
    let out_dir = work.path().join("out");
    fs::create_dir_all(&in_dir).unwrap();

    fs::copy(&fixtures.wav_16b_44k1_stereo, in_dir.join("clip.wav")).unwrap();

    // 1. `--dry-run` displays estimated output range and available space on destination volume.
    let dry = ffbach_cmd()
        .current_dir(work.path())
        .arg(&in_dir)
        .args(["-f", "flac", "--dry-run", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run --dry-run");
    let dry_stdout = String::from_utf8_lossy(&dry.stdout);
    let dry_stderr = String::from_utf8_lossy(&dry.stderr);
    assert!(
        dry.status.success(),
        "stdout:\n{dry_stdout}\nstderr:\n{dry_stderr}"
    );
    assert!(
        dry_stdout.contains("Estimated output:") && dry_stdout.contains("available:"),
        "expected Estimated output + available volume space in --dry-run:\n{dry_stdout}"
    );
    assert!(!out_dir.exists(), "--dry-run must not create out_dir");

    // 2. `--dry-run --quiet` suppresses the size estimate cleanly.
    let dry_quiet = ffbach_cmd()
        .current_dir(work.path())
        .arg(&in_dir)
        .args(["-f", "flac", "--dry-run", "--quiet", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run --dry-run --quiet");
    assert!(dry_quiet.status.success());
    assert!(String::from_utf8_lossy(&dry_quiet.stdout).is_empty());

    // 3. Live convert with `--ignore-disk-space` bypasses volume probing and converts normally.
    let live = ffbach_cmd()
        .current_dir(work.path())
        .arg(&in_dir)
        .args(["-f", "flac", "--ignore-disk-space", "--debug", "-o"])
        .arg(&out_dir)
        .output()
        .expect("run --ignore-disk-space");
    let live_stdout = String::from_utf8_lossy(&live.stdout);
    let live_stderr = String::from_utf8_lossy(&live.stderr);
    assert!(
        live.status.success(),
        "stdout:\n{live_stdout}\nstderr:\n{live_stderr}"
    );
    assert!(
        live_stderr.contains("skipping pre-flight disk-space check (--ignore-disk-space)"),
        "expected debug notice for skipped disk-space check:\n{live_stderr}"
    );
    assert!(
        live_stdout.contains("1 converted"),
        "expected 1 converted on stdout:\n{live_stdout}"
    );

    let flac_out = out_dir.join("clip.flac");
    assert!(flac_out.exists());
    let meta = ffprobe_json(&flac_out).expect("ffprobe converted flac");
    assert_eq!(audio_stream(&meta)["codec_name"], "flac");
    assert_no_leftover_temps(&out_dir);
}
