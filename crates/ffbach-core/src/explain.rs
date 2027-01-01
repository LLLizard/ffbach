//! Pure planner explanation grouping and formatting helpers (`--explain`).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::contracts::{DecisionNote, PlannedAction, PlannedJob};

/// High-level action classification used to group identical planner decisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ExplainActionKind {
    Convert,
    StreamCopyFile,
    StreamCopyRemux,
    SkipExisting,
    SkipUpToDate,
}

impl ExplainActionKind {
    /// Classifies a [`PlannedAction`] into its grouping action kind.
    pub fn from_action(action: &PlannedAction) -> Self {
        match action {
            PlannedAction::Convert(_) => Self::Convert,
            PlannedAction::StreamCopyFile => Self::StreamCopyFile,
            PlannedAction::StreamCopyRemux(_) => Self::StreamCopyRemux,
            PlannedAction::SkipExisting => Self::SkipExisting,
            PlannedAction::SkipUpToDate => Self::SkipUpToDate,
        }
    }

    /// Returns the short uppercase tag used in CLI explanations.
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Convert => "CONVERT",
            Self::StreamCopyFile | Self::StreamCopyRemux => "STREAM-COPY",
            Self::SkipExisting | Self::SkipUpToDate => "SKIP",
        }
    }
}

/// Deterministic group of [`PlannedJob`] items sharing identical action kind and decision notes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionGroup {
    pub action_kind: ExplainActionKind,
    pub notes: Vec<DecisionNote>,
    pub job_ids: Vec<u64>,
}

/// Groups planned jobs whose `(action_kind, decision_notes)` are identical, preserving
/// first-seen group order and per-group `job_id` order.
pub fn group_decision_notes(jobs: &[PlannedJob]) -> Vec<DecisionGroup> {
    let mut groups: Vec<DecisionGroup> = Vec::new();
    let mut key_to_index: HashMap<(ExplainActionKind, Vec<DecisionNote>), usize> = HashMap::new();

    for job in jobs {
        let action_kind = ExplainActionKind::from_action(&job.action);
        let key = (action_kind, job.decision_notes.clone());
        if let Some(&idx) = key_to_index.get(&key) {
            groups[idx].job_ids.push(job.job_id);
        } else {
            let idx = groups.len();
            key_to_index.insert(key.clone(), idx);
            groups.push(DecisionGroup {
                action_kind: key.0,
                notes: key.1,
                job_ids: vec![job.job_id],
            });
        }
    }

    groups
}

/// Formats a sample rate in Hz as a concise human-readable kHz string (e.g. `48 kHz`, `44.1 kHz`,
/// `11.025 kHz`).
pub(crate) fn format_rate_khz(hz: u32) -> String {
    let whole = hz / 1_000;
    let frac = hz % 1_000;
    if frac == 0 {
        format!("{whole} kHz")
    } else {
        let frac_str = format!("{frac:03}");
        let trimmed = frac_str.trim_end_matches('0');
        format!("{whole}.{trimmed} kHz")
    }
}

#[cfg(test)]
mod tests {
    use serde::de::DeserializeOwned;

    use super::*;
    use crate::contracts::{AudioProbe, DecisionCategory, IoEndpoint, ProbeSource, SampleFormat};

    fn assert_boundary_contract<T>()
    where
        T: 'static + Clone + Send + Sync + Serialize + DeserializeOwned,
    {
    }

    fn dummy_probe() -> AudioProbe {
        AudioProbe {
            codec: "pcm_s16le".to_string(),
            is_lossy: false,
            container: "wav".to_string(),
            sample_rate: 44_100,
            channels: 2,
            channel_layout: Some("stereo".to_string()),
            sample_format: Some(SampleFormat::Int(16)),
            bitrate_bps: Some(1_411_200),
            duration_secs: Some(3.0),
            file_size_bytes: 529_244,
            has_video_track: false,
            cover_art: None,
            mp4_faststart: None,
            probe_source: ProbeSource::Native,
        }
    }

    fn make_job(job_id: u64, action: PlannedAction, notes: Vec<DecisionNote>) -> PlannedJob {
        PlannedJob {
            job_id,
            source: IoEndpoint::local_path(format!("in/track_{job_id}.wav")),
            destination: IoEndpoint::local_path(format!("out/track_{job_id}.flac")),
            probe: dummy_probe(),
            action,
            in_place: false,
            delete_source_after: false,
            estimated_weight: 3.0,
            warnings: vec![],
            decision_notes: notes,
        }
    }

    #[test]
    fn explain_contracts_are_owned_send_sync_serde() {
        assert_boundary_contract::<ExplainActionKind>();
        assert_boundary_contract::<DecisionGroup>();
    }

    #[test]
    fn group_decision_notes_preserves_order_and_collapses_identical_jobs() {
        let note_copy = vec![DecisionNote::new(
            DecisionCategory::Action,
            "stream-copy (fs::copy)",
            "source already matches target",
        )];
        let note_skip = vec![DecisionNote::new(
            DecisionCategory::Action,
            "skip (existing)",
            "destination already exists and conflict policy is skip",
        )];
        let note_copy_alt = vec![DecisionNote::new(
            DecisionCategory::Action,
            "stream-copy (fs::copy)",
            "source bitrate within 1.05x tolerance",
        )];

        let mut jobs = Vec::new();
        // 50 identical stream-copy jobs interleaved with skips and a distinct copy profile.
        jobs.push(make_job(
            1,
            PlannedAction::StreamCopyFile,
            note_copy.clone(),
        ));
        jobs.push(make_job(2, PlannedAction::SkipExisting, note_skip.clone()));
        jobs.push(make_job(
            3,
            PlannedAction::StreamCopyFile,
            note_copy_alt.clone(),
        ));
        for id in 4..=52 {
            jobs.push(make_job(
                id,
                PlannedAction::StreamCopyFile,
                note_copy.clone(),
            ));
        }
        jobs.push(make_job(53, PlannedAction::SkipExisting, note_skip.clone()));

        let groups = group_decision_notes(&jobs);
        assert_eq!(groups.len(), 3);

        assert_eq!(groups[0].action_kind, ExplainActionKind::StreamCopyFile);
        assert_eq!(groups[0].notes, note_copy);
        assert_eq!(groups[0].job_ids.len(), 50);
        assert_eq!(groups[0].job_ids[0], 1);
        assert_eq!(groups[0].job_ids[1], 4);
        assert_eq!(groups[0].job_ids[49], 52);

        assert_eq!(groups[1].action_kind, ExplainActionKind::SkipExisting);
        assert_eq!(groups[1].notes, note_skip);
        assert_eq!(groups[1].job_ids, vec![2, 53]);

        assert_eq!(groups[2].action_kind, ExplainActionKind::StreamCopyFile);
        assert_eq!(groups[2].notes, note_copy_alt);
        assert_eq!(groups[2].job_ids, vec![3]);
    }

    #[test]
    fn format_rate_khz_formats_integer_and_fractional_rates() {
        assert_eq!(format_rate_khz(48_000), "48 kHz");
        assert_eq!(format_rate_khz(44_100), "44.1 kHz");
        assert_eq!(format_rate_khz(11_025), "11.025 kHz");
        assert_eq!(format_rate_khz(7_350), "7.35 kHz");
    }
}
