use std::fs;

use serde_json::Value;
use tempfile::TempDir;

use crate::{assert_no_leftover_temps, ffbach_cmd, shared_fixtures};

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
fn cli_info_deep_debug_emits_ffmpeg_command_and_stderr_without_polluting_stdout() {
    let fixtures = shared_fixtures();
    let work = TempDir::new().expect("temp workdir");
    let track = work.path().join("sample.wav");
    fs::copy(&fixtures.wav_16b_44k1_stereo, &track).unwrap();

    let res = ffbach_cmd()
        .current_dir(work.path())
        .args(["info", "sample.wav", "--deep", "--debug", "--json"])
        .output()
        .expect("run ffbach info --deep --debug --json");
    let stdout = String::from_utf8_lossy(&res.stdout);
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(
        res.status.success(),
        "info --deep --debug --json failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );

    // stdout must remain pure, parseable JSON without any [debug] contamination.
    assert!(
        !stdout.contains("[debug]"),
        "stdout must not contain [debug] diagnostics:\n{stdout}"
    );
    let parsed: Value = serde_json::from_str(&stdout).expect("valid JSON on stdout");
    assert_eq!(parsed["audited_files"], 1);
    assert_eq!(parsed["error_count"], 0);

    // stderr must contain header + executed ffmpeg command + captured stderr diagnostics.
    assert!(
        stderr.contains("[debug] ffmpeg:"),
        "expected [debug] ffmpeg header on stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("[debug][sample.wav] command:") && stderr.contains("-filter_complex"),
        "expected executed ffmpeg command on stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("[debug][sample.wav] stderr:") && stderr.contains("Parsed_astats_"),
        "expected captured ffmpeg stderr diagnostics on stderr:\n{stderr}"
    );
}
