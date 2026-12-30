mod convert_io;
mod dsp_presets;
mod info_audit;
mod policies_dry_run;
mod runtime_doctor;

use std::fs;
use std::path::Path;

use assert_cmd::Command;
use ffbach_core::is_ffbach_temp_path;
use ffbach_testkit::{FixtureSet, shared_e2e_suite};
use serde_json::Value;

pub(crate) fn shared_fixtures() -> &'static FixtureSet {
    shared_e2e_suite()
}

pub(crate) fn ffbach_cmd() -> Command {
    Command::new(assert_cmd::cargo::cargo_bin!("ffbach"))
}

pub(crate) fn audio_stream(doc: &Value) -> &Value {
    doc["streams"]
        .as_array()
        .expect("ffprobe streams array")
        .iter()
        .find(|s| s["codec_type"] == "audio")
        .expect("audio stream")
}

pub(crate) fn assert_no_leftover_temps(dir: &Path) {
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
