//! Presentation and export formatters (`table`, `--json`, `--csv`, `--md`) for `ffbach info`.
//!
//! All probing, concurrency, and modal-anomaly computations live in `ffbach-engine::info`; this
//! module handles format selection, TTY-gated alert color highlighting, and serialization.

use std::fmt::Write;
use std::path::Path;

use ffbach_core::{
    AdvisorThresholds, AudioProbe, AuditFileEntry, AuditReport, CoverArtInfo, IoEndpoint,
    LoudnessSpread, ProbeSource, Recommendation, RecommendationSeverity, SampleFormat, SignalAlert,
    SignalMetrics,
};
use ffbach_engine::{InfoAnomalies, InfoFileEntry, InfoReport, ModalProfile, ModalSignature};
use owo_colors::OwoColorize;
use serde::Serialize;

use crate::args::InfoArgs;
use crate::telemetry::format_bytes;

/// Output row filter selected for `ffbach info` / `ffbach info --deep`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum InfoFilter {
    /// Display all scanned files alongside batch summary.
    #[default]
    All,
    /// Display only files deviating from the modal profile (or carrying signal alerts in `--deep`).
    AnomaliesOnly,
    /// Omit per-file rows and render only aggregate summary, modal profile, and Advisor output.
    SummaryOnly,
}

impl InfoFilter {
    /// Derives the active [`InfoFilter`] from parsed [`InfoArgs`].
    pub const fn from_args(args: &InfoArgs) -> Self {
        if args.summary {
            Self::SummaryOnly
        } else if args.anomalies_only {
            Self::AnomaliesOnly
        } else {
            Self::All
        }
    }
}

/// Output format selected for `ffbach info`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InfoOutputFormat {
    Table,
    Json,
    Csv,
    Markdown,
}

impl InfoOutputFormat {
    /// Human-readable short format label used in `--out` confirmation messages.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Table => "text table",
            Self::Json => "JSON",
            Self::Csv => "CSV",
            Self::Markdown => "Markdown",
        }
    }
}

/// Resolves the output format from explicit `--json`/`--csv`/`--md` flags, falling back to
/// inferring from `--out <FILE>` extension (`.json`, `.csv`, `.md`/`.markdown`) before
/// defaulting to [`InfoOutputFormat::Table`].
pub fn resolve_info_format(args: &InfoArgs) -> InfoOutputFormat {
    if args.json {
        return InfoOutputFormat::Json;
    }
    if args.csv {
        return InfoOutputFormat::Csv;
    }
    if args.md {
        return InfoOutputFormat::Markdown;
    }
    if let Some(out_path) = &args.out
        && let Some(ext) = out_path.extension().and_then(|e| e.to_str())
    {
        match ext.to_ascii_lowercase().as_str() {
            "json" => return InfoOutputFormat::Json,
            "csv" => return InfoOutputFormat::Csv,
            "md" | "markdown" => return InfoOutputFormat::Markdown,
            _ => {}
        }
    }
    InfoOutputFormat::Table
}

/// Renders an [`InfoReport`] in the selected [`InfoOutputFormat`] with optional row filtering.
pub fn render_info_report(
    report: &InfoReport,
    format: InfoOutputFormat,
    filter: InfoFilter,
    cwd: Option<&Path>,
    use_color: bool,
) -> Result<String, serde_json::Error> {
    match format {
        InfoOutputFormat::Table => Ok(render_info_table(report, filter, cwd, use_color)),
        InfoOutputFormat::Json => render_info_json(report, filter, cwd),
        InfoOutputFormat::Csv => Ok(render_info_csv(report, filter, cwd)),
        InfoOutputFormat::Markdown => Ok(render_info_markdown(report, filter, cwd)),
    }
}

/// Renders a deep-audit [`AuditReport`] in the selected [`InfoOutputFormat`] with optional row
/// filtering.
pub fn render_audit_report(
    report: &AuditReport,
    format: InfoOutputFormat,
    filter: InfoFilter,
    cwd: Option<&Path>,
    use_color: bool,
) -> Result<String, serde_json::Error> {
    match format {
        InfoOutputFormat::Table => Ok(render_audit_table(report, filter, cwd, use_color)),
        InfoOutputFormat::Json => render_audit_json(report, filter, cwd),
        InfoOutputFormat::Csv => Ok(render_audit_csv(report, filter, cwd)),
        InfoOutputFormat::Markdown => Ok(render_audit_markdown(report, filter, cwd)),
    }
}

fn display_endpoint_path(endpoint: &IoEndpoint, cwd: Option<&Path>) -> String {
    match endpoint.as_local_path() {
        Some(path) => {
            if let Some(base) = cwd
                && let Ok(rel) = path.strip_prefix(base)
                && !rel.as_os_str().is_empty()
            {
                return rel.display().to_string();
            }
            path.display().to_string()
        }
        None => format!("{endpoint:?}"),
    }
}

fn format_sample_rate_khz(hz: u32) -> String {
    if hz.is_multiple_of(1_000) {
        format!("{}kHz", hz / 1_000)
    } else if hz.is_multiple_of(100) {
        format!("{}.{}kHz", hz / 1_000, (hz % 1_000) / 100)
    } else {
        let khz = f64::from(hz) / 1_000.0;
        let rendered = format!("{khz:.3}");
        let trimmed = rendered.trim_end_matches('0').trim_end_matches('.');
        format!("{trimmed}kHz")
    }
}

fn format_bit_depth(sf: Option<SampleFormat>) -> String {
    match sf {
        Some(SampleFormat::Int(bits)) => format!("{bits}b"),
        Some(SampleFormat::Float(bits)) => format!("{bits}f"),
        None => "-".to_string(),
    }
}

fn format_channels(ch: u16) -> String {
    format!("{ch}ch")
}

fn format_bitrate(bps: Option<u64>) -> String {
    match bps {
        Some(b) if b > 0 => format!("{}k", b.saturating_add(500) / 1_000),
        _ => "-".to_string(),
    }
}

fn format_duration(secs: Option<f64>) -> String {
    let Some(s) = secs else {
        return "-".to_string();
    };
    if !s.is_finite() || s < 0.0 {
        return "-".to_string();
    }
    let tenths_total = (s * 10.0).round() as u64;
    let tenths = tenths_total % 10;
    let total_secs = tenths_total / 10;
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let rem_secs = total_secs % 60;
    if hours > 0 {
        format!("{hours}:{mins:02}:{rem_secs:02}.{tenths}")
    } else {
        format!("{mins:02}:{rem_secs:02}.{tenths}")
    }
}

fn format_cover(cover: Option<&CoverArtInfo>) -> String {
    match cover {
        Some(info) => info.codec.clone().unwrap_or_else(|| "yes".to_string()),
        None => "-".to_string(),
    }
}

fn format_probe_source(source: ProbeSource) -> &'static str {
    match source {
        ProbeSource::Native => "native",
        ProbeSource::FfprobeFallback => "ffprobe",
        _ => "other",
    }
}

fn format_notes(probe: &AudioProbe) -> String {
    let mut notes = Vec::new();
    if probe.has_video_track {
        notes.push("video");
    }
    if probe.mp4_faststart == Some(false) {
        notes.push("no-faststart");
    }
    if probe.probe_source == ProbeSource::FfprobeFallback {
        notes.push("ffprobe");
    }
    if notes.is_empty() {
        "-".to_string()
    } else {
        notes.join(",")
    }
}

fn format_modal_signature(sig: &ModalSignature) -> String {
    format!(
        "{} {} {} {}",
        sig.codec,
        format_bit_depth(sig.sample_format),
        format_channels(sig.channels),
        format_sample_rate_khz(sig.sample_rate)
    )
}

struct TableRow {
    marker: String,
    file: String,
    container: String,
    codec: String,
    bit: String,
    channels: String,
    rate: String,
    bitrate: String,
    duration: String,
    size: String,
    cover: String,
    notes: String,
    anomalies: InfoAnomalies,
    is_anomaly: bool,
}

impl TableRow {
    fn from_entry(entry: &InfoFileEntry, cwd: Option<&Path>) -> Self {
        let p = &entry.probe;
        Self {
            marker: if entry.is_anomaly {
                "!".to_string()
            } else {
                String::new()
            },
            file: display_endpoint_path(&entry.endpoint, cwd),
            container: p.container.clone(),
            codec: p.codec.clone(),
            bit: format_bit_depth(p.sample_format),
            channels: format_channels(p.channels),
            rate: format_sample_rate_khz(p.sample_rate),
            bitrate: format_bitrate(p.bitrate_bps),
            duration: format_duration(p.duration_secs),
            size: format_bytes(p.file_size_bytes),
            cover: format_cover(p.cover_art.as_ref()),
            notes: format_notes(p),
            anomalies: entry.anomalies,
            is_anomaly: entry.is_anomaly,
        }
    }

    fn cells(&self) -> [&str; 12] {
        [
            &self.marker,
            &self.file,
            &self.container,
            &self.codec,
            &self.bit,
            &self.channels,
            &self.rate,
            &self.bitrate,
            &self.duration,
            &self.size,
            &self.cover,
            &self.notes,
        ]
    }
}

fn pad_left(text: &str, width: usize) -> String {
    let len = text.chars().count();
    if len >= width {
        text.to_string()
    } else {
        format!("{}{}", " ".repeat(width - len), text)
    }
}

fn pad_right(text: &str, width: usize) -> String {
    let len = text.chars().count();
    if len >= width {
        text.to_string()
    } else {
        format!("{}{}", text, " ".repeat(width - len))
    }
}

fn style_alert(text: String, use_color: bool) -> String {
    if use_color {
        text.yellow().bold().to_string()
    } else {
        text
    }
}

fn style_marker(text: String, is_anomaly: bool, use_color: bool) -> String {
    if use_color && is_anomaly {
        text.bright_red().bold().to_string()
    } else {
        text
    }
}

fn filtered_info_entries(report: &InfoReport, filter: InfoFilter) -> Vec<&InfoFileEntry> {
    match filter {
        InfoFilter::All => report.files.iter().collect(),
        InfoFilter::AnomaliesOnly => report.files.iter().filter(|e| e.is_anomaly).collect(),
        InfoFilter::SummaryOnly => Vec::new(),
    }
}

fn is_audit_entry_anomalous(entry: &AuditFileEntry) -> bool {
    entry.has_alerts(AdvisorThresholds::default())
}

fn filtered_audit_entries(report: &AuditReport, filter: InfoFilter) -> Vec<&AuditFileEntry> {
    match filter {
        InfoFilter::All => report.files.iter().collect(),
        InfoFilter::AnomaliesOnly => report
            .files
            .iter()
            .filter(|e| is_audit_entry_anomalous(e))
            .collect(),
        InfoFilter::SummaryOnly => Vec::new(),
    }
}

/// Renders an aligned human-readable terminal table with cell-level modal anomaly highlighting.
///
/// When `use_color` is `true`, only the deviating modal cells (`Codec`, `Bit`, `Ch`, `Rate`) and
/// the `!` anomaly marker are styled with ANSI alert colors. When `use_color` is `false`, output
/// contains zero ANSI escape sequences.
pub fn render_info_table(
    report: &InfoReport,
    filter: InfoFilter,
    cwd: Option<&Path>,
    use_color: bool,
) -> String {
    const HEADERS: [&str; 12] = [
        "!",
        "File",
        "Container",
        "Codec",
        "Bit",
        "Ch",
        "Rate",
        "Bitrate",
        "Duration",
        "Size",
        "Cover",
        "Notes",
    ];
    const RIGHT_ALIGN: [bool; 12] = [
        false, false, false, false, true, true, true, true, true, true, false, false,
    ];

    let visible_entries = filtered_info_entries(report, filter);
    let rows: Vec<TableRow> = visible_entries
        .iter()
        .map(|entry| TableRow::from_entry(entry, cwd))
        .collect();

    let mut widths: [usize; 12] = HEADERS.map(|h| h.chars().count());
    for row in &rows {
        for (i, cell) in row.cells().iter().enumerate() {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }

    let mut out = String::new();

    if !rows.is_empty() {
        let mut header_parts = Vec::with_capacity(12);
        for (i, h) in HEADERS.iter().enumerate() {
            let padded = if RIGHT_ALIGN[i] {
                pad_left(h, widths[i])
            } else {
                pad_right(h, widths[i])
            };
            header_parts.push(if use_color {
                padded.bold().to_string()
            } else {
                padded
            });
        }
        let _ = writeln!(out, "{}", header_parts.join("  "));

        let sep: Vec<String> = widths.iter().map(|&w| "-".repeat(w)).collect();
        let sep_line = sep.join("  ");
        if use_color {
            let _ = writeln!(out, "{}", sep_line.dimmed());
        } else {
            let _ = writeln!(out, "{sep_line}");
        }

        for row in &rows {
            let raw_cells = row.cells();
            let mut rendered = Vec::with_capacity(12);
            for (i, cell) in raw_cells.iter().enumerate() {
                let padded = if RIGHT_ALIGN[i] {
                    pad_left(cell, widths[i])
                } else {
                    pad_right(cell, widths[i])
                };
                let styled = match i {
                    0 => style_marker(padded, row.is_anomaly, use_color),
                    3 if row.anomalies.codec => style_alert(padded, use_color),
                    4 if row.anomalies.sample_format => style_alert(padded, use_color),
                    5 if row.anomalies.channels => style_alert(padded, use_color),
                    6 if row.anomalies.sample_rate => style_alert(padded, use_color),
                    _ => padded,
                };
                rendered.push(styled);
            }
            let _ = writeln!(out, "{}", rendered.join("  "));
        }
        let _ = writeln!(out);
    } else if filter == InfoFilter::AnomaliesOnly && !report.files.is_empty() {
        let _ = writeln!(
            out,
            "No anomalies detected across {} probed file(s).",
            report.files.len()
        );
        let _ = writeln!(out);
    }

    if let Some(modal) = &report.modal {
        let sig = format_modal_signature(&modal.signature);
        let anomaly_text = if report.anomaly_count > 0 {
            let raw = format!("{} anomaly(ies)", report.anomaly_count);
            if use_color {
                raw.yellow().bold().to_string()
            } else {
                raw
            }
        } else {
            "0 anomalies".to_string()
        };
        let _ = writeln!(
            out,
            "Modal profile: {sig} ({}/{} files) | {anomaly_text}",
            modal.count, modal.total
        );
    } else if report.probed_files > 1 {
        let _ = writeln!(
            out,
            "Modal profile: none (heterogeneous or tied batch across {} files)",
            report.probed_files
        );
    }

    let _ = writeln!(
        out,
        "Summary: {} file(s) scanned ({} probed, {} error(s)) | total duration {} | total size {} | elapsed {:.2}s",
        report.total_files,
        report.probed_files,
        report.error_count,
        format_duration(Some(report.total_duration_secs)),
        format_bytes(report.total_size_bytes),
        report.elapsed_secs
    );

    if !report.errors.is_empty() {
        let _ = writeln!(out);
        let heading = format!("Errors ({}):", report.errors.len());
        if use_color {
            let _ = writeln!(out, "{}", heading.bright_red().bold());
        } else {
            let _ = writeln!(out, "{heading}");
        }
        for err in &report.errors {
            let path = display_endpoint_path(&err.endpoint, cwd);
            let _ = writeln!(out, "  - {path}: {}", err.error);
        }
    }

    out
}

#[derive(Debug, Serialize)]
struct JsonInfoReport<'a> {
    total_files: usize,
    probed_files: usize,
    error_count: usize,
    anomaly_count: usize,
    elapsed_secs: f64,
    total_duration_secs: f64,
    total_size_bytes: u64,
    cancelled: bool,
    modal: Option<&'a ModalProfile>,
    files: Vec<JsonInfoFileEntry<'a>>,
    errors: Vec<JsonInfoErrorEntry<'a>>,
}

#[derive(Debug, Serialize)]
struct JsonInfoFileEntry<'a> {
    path: String,
    #[serde(flatten)]
    probe: &'a AudioProbe,
    is_anomaly: bool,
    anomalies: InfoAnomalies,
    anomaly_fields: Vec<&'static str>,
}

#[derive(Debug, Serialize)]
struct JsonInfoErrorEntry<'a> {
    path: String,
    error: &'a str,
}

/// Renders an [`InfoReport`] as pretty-printed JSON with normalized display paths and full
/// [`AudioProbe`] + modal-anomaly fidelity.
pub fn render_info_json(
    report: &InfoReport,
    filter: InfoFilter,
    cwd: Option<&Path>,
) -> Result<String, serde_json::Error> {
    let visible_entries = filtered_info_entries(report, filter);
    let payload = JsonInfoReport {
        total_files: report.total_files,
        probed_files: report.probed_files,
        error_count: report.error_count,
        anomaly_count: report.anomaly_count,
        elapsed_secs: report.elapsed_secs,
        total_duration_secs: report.total_duration_secs,
        total_size_bytes: report.total_size_bytes,
        cancelled: report.cancelled,
        modal: report.modal.as_ref(),
        files: visible_entries
            .into_iter()
            .map(|entry| JsonInfoFileEntry {
                path: display_endpoint_path(&entry.endpoint, cwd),
                probe: &entry.probe,
                is_anomaly: entry.is_anomaly,
                anomalies: entry.anomalies,
                anomaly_fields: entry.anomalies.deviating_fields(),
            })
            .collect(),
        errors: report
            .errors
            .iter()
            .map(|err| JsonInfoErrorEntry {
                path: display_endpoint_path(&err.endpoint, cwd),
                error: err.error.as_str(),
            })
            .collect(),
    };

    let mut rendered = serde_json::to_string_pretty(&payload)?;
    rendered.push('\n');
    Ok(rendered)
}

fn csv_escape(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        let escaped = field.replace('"', "\"\"");
        format!("\"{escaped}\"")
    } else {
        field.to_string()
    }
}

fn csv_join(fields: &[String]) -> String {
    fields
        .iter()
        .map(|f| csv_escape(f))
        .collect::<Vec<_>>()
        .join(",")
}

/// Renders an [`InfoReport`] as RFC 4180 CSV (including both probed files and probe errors).
pub fn render_info_csv(report: &InfoReport, filter: InfoFilter, cwd: Option<&Path>) -> String {
    const HEADER: &str = "path,container,codec,is_lossy,bit_depth,channels,channel_layout,sample_rate_hz,bitrate_kbps,duration_secs,file_size_bytes,cover_art,has_video_track,mp4_faststart,probe_source,is_anomaly,anomaly_fields,error";

    let mut out = String::new();
    let _ = writeln!(out, "{HEADER}");

    for entry in filtered_info_entries(report, filter) {
        let p = &entry.probe;
        let bit_depth = match p.sample_format {
            Some(SampleFormat::Int(b)) => format!("{b}b"),
            Some(SampleFormat::Float(b)) => format!("{b}f"),
            None => String::new(),
        };
        let bitrate_kbps = p
            .bitrate_bps
            .filter(|&b| b > 0)
            .map(|b| (b.saturating_add(500) / 1_000).to_string())
            .unwrap_or_default();
        let duration_secs = p
            .duration_secs
            .filter(|d| d.is_finite() && *d >= 0.0)
            .map(|d| format!("{d:.3}"))
            .unwrap_or_default();
        let cover_art = match &p.cover_art {
            Some(info) => info.codec.clone().unwrap_or_else(|| "yes".to_string()),
            None => String::new(),
        };
        let mp4_faststart = p.mp4_faststart.map(|v| v.to_string()).unwrap_or_default();
        let anomaly_fields = entry.anomalies.deviating_fields().join(";");

        let row = [
            display_endpoint_path(&entry.endpoint, cwd),
            p.container.clone(),
            p.codec.clone(),
            p.is_lossy.to_string(),
            bit_depth,
            p.channels.to_string(),
            p.channel_layout.clone().unwrap_or_default(),
            p.sample_rate.to_string(),
            bitrate_kbps,
            duration_secs,
            p.file_size_bytes.to_string(),
            cover_art,
            p.has_video_track.to_string(),
            mp4_faststart,
            format_probe_source(p.probe_source).to_string(),
            entry.is_anomaly.to_string(),
            anomaly_fields,
            String::new(),
        ];
        let _ = writeln!(out, "{}", csv_join(&row));
    }

    for err in &report.errors {
        let row = [
            display_endpoint_path(&err.endpoint, cwd),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            "false".to_string(),
            String::new(),
            err.error.clone(),
        ];
        let _ = writeln!(out, "{}", csv_join(&row));
    }

    out
}

fn md_escape(text: &str) -> String {
    text.replace('|', "\\|")
        .replace("\r\n", " ")
        .replace(['\n', '\r'], " ")
}

fn md_cell(text: &str, highlight: bool) -> String {
    let escaped = md_escape(text);
    if highlight {
        format!("**{escaped}**")
    } else {
        escaped
    }
}

/// Renders an [`InfoReport`] as a GitHub-Flavored Markdown report highlighting deviating cells
/// in **bold**.
pub fn render_info_markdown(report: &InfoReport, filter: InfoFilter, cwd: Option<&Path>) -> String {
    let visible_entries = filtered_info_entries(report, filter);
    let mut out = String::new();
    let _ = writeln!(out, "# ffbach info Report");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "- **Files:** {} scanned ({} probed, {} error(s))",
        report.total_files, report.probed_files, report.error_count
    );
    let _ = writeln!(
        out,
        "- **Total duration:** {}",
        format_duration(Some(report.total_duration_secs))
    );
    let _ = writeln!(
        out,
        "- **Total size:** {}",
        format_bytes(report.total_size_bytes)
    );
    if let Some(modal) = &report.modal {
        let _ = writeln!(
            out,
            "- **Modal profile:** `{}` ({}/{} files) — **{} anomaly(ies)**",
            format_modal_signature(&modal.signature),
            modal.count,
            modal.total,
            report.anomaly_count
        );
    } else {
        let _ = writeln!(
            out,
            "- **Modal profile:** none (heterogeneous or tied batch)"
        );
    }
    match filter {
        InfoFilter::All => {}
        InfoFilter::AnomaliesOnly => {
            let _ = writeln!(
                out,
                "- **Filter:** anomalies only ({}/{} files)",
                visible_entries.len(),
                report.files.len()
            );
        }
        InfoFilter::SummaryOnly => {
            let _ = writeln!(out, "- **Filter:** summary only");
        }
    }
    let _ = writeln!(out);

    if !visible_entries.is_empty() {
        let _ = writeln!(
            out,
            "| Status | File | Container | Codec | Bit | Ch | Rate | Bitrate | Duration | Size | Cover | Notes |"
        );
        let _ = writeln!(
            out,
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"
        );

        for entry in visible_entries {
            let p = &entry.probe;
            let status = if entry.is_anomaly {
                "**anomaly**"
            } else {
                "ok"
            };
            let file = md_escape(&display_endpoint_path(&entry.endpoint, cwd));
            let container = md_escape(&p.container);
            let codec = md_cell(&p.codec, entry.anomalies.codec);
            let bit = md_cell(
                &format_bit_depth(p.sample_format),
                entry.anomalies.sample_format,
            );
            let ch = md_cell(&format_channels(p.channels), entry.anomalies.channels);
            let rate = md_cell(
                &format_sample_rate_khz(p.sample_rate),
                entry.anomalies.sample_rate,
            );
            let bitrate = md_escape(&format_bitrate(p.bitrate_bps));
            let duration = md_escape(&format_duration(p.duration_secs));
            let size = md_escape(&format_bytes(p.file_size_bytes));
            let cover = md_escape(&format_cover(p.cover_art.as_ref()));
            let notes = md_escape(&format_notes(p));

            let _ = writeln!(
                out,
                "| {status} | {file} | {container} | {codec} | {bit} | {ch} | {rate} | {bitrate} | {duration} | {size} | {cover} | {notes} |"
            );
        }
    } else if filter == InfoFilter::AnomaliesOnly && !report.files.is_empty() {
        let _ = writeln!(
            out,
            "_No anomalies detected across {} probed file(s)._",
            report.files.len()
        );
    }

    if !report.errors.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(out, "## Errors ({})", report.errors.len());
        let _ = writeln!(out);
        for err in &report.errors {
            let path = md_escape(&display_endpoint_path(&err.endpoint, cwd));
            let msg = md_escape(&err.error);
            let _ = writeln!(out, "- `{path}`: {msg}");
        }
    }

    out
}

fn format_opt_db(val: Option<f64>, decimals: usize) -> String {
    match val {
        Some(v) if v.is_finite() => format!("{v:.decimals$}"),
        _ => "-".to_string(),
    }
}

fn format_opt_dc(val: Option<f64>) -> String {
    match val {
        Some(v) if v.is_finite() => format!("{v:+.4}"),
        _ => "-".to_string(),
    }
}

fn format_silence_pct(signal: &SignalMetrics) -> String {
    format!(
        "{:.0}%",
        (signal.silence.silence_ratio * 100.0).clamp(0.0, 100.0)
    )
}

fn format_channel_sim(signal: &SignalMetrics) -> String {
    match signal.channel_similarity {
        Some(r) if r.is_finite() => format!("{r:.3}"),
        _ => "-".to_string(),
    }
}

fn format_signal_flags(signal: &SignalMetrics) -> String {
    let alerts = signal.alert_flags(AdvisorThresholds::default());
    if alerts.is_empty() {
        "-".to_string()
    } else {
        alerts
            .into_iter()
            .map(SignalAlert::as_str)
            .collect::<Vec<_>>()
            .join(",")
    }
}

fn severity_badge(severity: RecommendationSeverity) -> &'static str {
    match severity {
        RecommendationSeverity::Action => "ACTION",
        RecommendationSeverity::Warning => "WARN",
        RecommendationSeverity::Info => "INFO",
        _ => "NOTE",
    }
}

fn format_spread_line(spread: &LoudnessSpread) -> String {
    format!(
        "{:.1} .. {:.1} LUFS (spread {:.1} LU, mean {:.1} LUFS across {} file(s))",
        spread.min_lufs, spread.max_lufs, spread.spread_lu, spread.mean_lufs, spread.measured_count
    )
}

struct AuditTableRow {
    marker: String,
    file: String,
    codec: String,
    bit: String,
    channels: String,
    rate: String,
    lufs: String,
    lra: String,
    tp: String,
    peak: String,
    dc: String,
    sil_pct: String,
    ch_sim: String,
    signals: String,
    anomalies: InfoAnomalies,
    is_anomaly: bool,
    has_signal_alert: bool,
}

impl AuditTableRow {
    fn from_entry(entry: &AuditFileEntry, cwd: Option<&Path>) -> Self {
        let p = &entry.probe;
        let s = &entry.signal;
        let signals = format_signal_flags(s);
        let has_signal_alert = signals != "-";
        Self {
            marker: if entry.is_anomaly || has_signal_alert {
                "!".to_string()
            } else {
                String::new()
            },
            file: display_endpoint_path(&entry.endpoint, cwd),
            codec: p.codec.clone(),
            bit: format_bit_depth(p.sample_format),
            channels: format_channels(p.channels),
            rate: format_sample_rate_khz(p.sample_rate),
            lufs: format_opt_db(s.lufs, 1),
            lra: format_opt_db(s.lra_lu, 1),
            tp: format_opt_db(s.true_peak_dbtp, 1),
            peak: format_opt_db(s.sample_peak_db, 1),
            dc: format_opt_dc(s.dc_offset),
            sil_pct: format_silence_pct(s),
            ch_sim: format_channel_sim(s),
            signals,
            anomalies: entry.anomalies,
            is_anomaly: entry.is_anomaly,
            has_signal_alert,
        }
    }

    fn cells(&self) -> [&str; 14] {
        [
            &self.marker,
            &self.file,
            &self.codec,
            &self.bit,
            &self.channels,
            &self.rate,
            &self.lufs,
            &self.lra,
            &self.tp,
            &self.peak,
            &self.dc,
            &self.sil_pct,
            &self.ch_sim,
            &self.signals,
        ]
    }
}

/// Renders an [`AuditReport`] as an aligned terminal table with loudness, signal health, modal
/// anomaly highlights, and non-binding advisory recommendations.
pub fn render_audit_table(
    report: &AuditReport,
    filter: InfoFilter,
    cwd: Option<&Path>,
    use_color: bool,
) -> String {
    const HEADERS: [&str; 14] = [
        "!", "File", "Codec", "Bit", "Ch", "Rate", "LUFS", "LRA", "TP", "Peak", "DC", "Sil%",
        "ChSim", "Signals",
    ];
    const RIGHT_ALIGN: [bool; 14] = [
        false, false, false, true, true, true, true, true, true, true, true, true, true, false,
    ];

    let visible_entries = filtered_audit_entries(report, filter);
    let rows: Vec<AuditTableRow> = visible_entries
        .iter()
        .map(|entry| AuditTableRow::from_entry(entry, cwd))
        .collect();

    let mut widths: [usize; 14] = HEADERS.map(|h| h.chars().count());
    for row in &rows {
        for (i, cell) in row.cells().iter().enumerate() {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }

    let mut out = String::new();

    if !rows.is_empty() {
        let mut header_parts = Vec::with_capacity(14);
        for (i, h) in HEADERS.iter().enumerate() {
            let padded = if RIGHT_ALIGN[i] {
                pad_left(h, widths[i])
            } else {
                pad_right(h, widths[i])
            };
            header_parts.push(if use_color {
                padded.bold().to_string()
            } else {
                padded
            });
        }
        let _ = writeln!(out, "{}", header_parts.join("  "));

        let sep: Vec<String> = widths.iter().map(|&w| "-".repeat(w)).collect();
        let sep_line = sep.join("  ");
        if use_color {
            let _ = writeln!(out, "{}", sep_line.dimmed());
        } else {
            let _ = writeln!(out, "{sep_line}");
        }

        for row in &rows {
            let raw_cells = row.cells();
            let mut rendered = Vec::with_capacity(14);
            for (i, cell) in raw_cells.iter().enumerate() {
                let padded = if RIGHT_ALIGN[i] {
                    pad_left(cell, widths[i])
                } else {
                    pad_right(cell, widths[i])
                };
                let styled = match i {
                    0 => style_marker(padded, row.is_anomaly || row.has_signal_alert, use_color),
                    2 if row.anomalies.codec => style_alert(padded, use_color),
                    3 if row.anomalies.sample_format => style_alert(padded, use_color),
                    4 if row.anomalies.channels => style_alert(padded, use_color),
                    5 if row.anomalies.sample_rate => style_alert(padded, use_color),
                    13 if row.has_signal_alert => style_alert(padded, use_color),
                    _ => padded,
                };
                rendered.push(styled);
            }
            let _ = writeln!(out, "{}", rendered.join("  "));
        }
        let _ = writeln!(out);
    } else if filter == InfoFilter::AnomaliesOnly && !report.files.is_empty() {
        let _ = writeln!(
            out,
            "No anomalies or signal alerts detected across {} audited file(s).",
            report.files.len()
        );
        let _ = writeln!(out);
    }

    if let Some(modal) = &report.modal {
        let sig = format_modal_signature(&modal.signature);
        let _ = writeln!(
            out,
            "Modal profile: {sig} ({}/{} files) | {} anomaly(ies)",
            modal.count, modal.total, report.anomaly_count
        );
    } else if report.audited_files > 1 {
        let _ = writeln!(
            out,
            "Modal profile: none (heterogeneous or tied batch across {} files)",
            report.audited_files
        );
    }

    if let Some(spread) = &report.loudness_spread {
        let _ = writeln!(out, "Loudness spread: {}", format_spread_line(spread));
    }

    let _ = writeln!(
        out,
        "Summary: {} file(s) audited ({} ok, {} error(s)) | total duration {} | total size {} | elapsed {:.2}s",
        report.total_files,
        report.audited_files,
        report.error_count,
        format_duration(Some(report.total_duration_secs)),
        format_bytes(report.total_size_bytes),
        report.elapsed_secs
    );

    let _ = writeln!(out);
    if report.recommendations.is_empty() {
        let _ = writeln!(
            out,
            "Advisory recommendations: none (no loudness, signal-health, or format issues detected)."
        );
    } else {
        let heading = format!(
            "Advisory recommendations ({}, non-binding — review before applying):",
            report.recommendations.len()
        );
        if use_color {
            let _ = writeln!(out, "{}", heading.bold());
        } else {
            let _ = writeln!(out, "{heading}");
        }
        for rec in &report.recommendations {
            let badge = format!("[{}]", severity_badge(rec.severity));
            let styled_badge = if use_color {
                match rec.severity {
                    RecommendationSeverity::Action => badge.cyan().bold().to_string(),
                    RecommendationSeverity::Warning => badge.yellow().bold().to_string(),
                    _ => badge.dimmed().to_string(),
                }
            } else {
                badge
            };
            let _ = writeln!(out, "  {styled_badge} {}", rec.title);
            let _ = writeln!(out, "    {}", rec.rationale);
            if !rec.suggested_flags.is_empty() {
                let _ = writeln!(
                    out,
                    "    Suggested flags: {}",
                    rec.suggested_flags.join(" ")
                );
            }
        }

        let combined = report.combined_action_flags();
        if !combined.is_empty() {
            let label = "Combined suggested ACTION flags (preview with `-n`):";
            let flags = combined.join(" ");
            let _ = writeln!(out);
            if use_color {
                let _ = writeln!(out, "  {} {}", label.bold(), flags.cyan());
            } else {
                let _ = writeln!(out, "  {label} {flags}");
            }
        }
    }

    if !report.errors.is_empty() {
        let _ = writeln!(out);
        let heading = format!("Errors ({}):", report.errors.len());
        if use_color {
            let _ = writeln!(out, "{}", heading.bright_red().bold());
        } else {
            let _ = writeln!(out, "{heading}");
        }
        for err in &report.errors {
            let path = display_endpoint_path(&err.endpoint, cwd);
            let _ = writeln!(out, "  - {path}: {}", err.error);
        }
    }

    out
}

#[derive(Debug, Serialize)]
struct JsonAuditReport<'a> {
    total_files: usize,
    audited_files: usize,
    error_count: usize,
    anomaly_count: usize,
    elapsed_secs: f64,
    total_duration_secs: f64,
    total_size_bytes: u64,
    cancelled: bool,
    modal: Option<&'a ModalProfile>,
    loudness_spread: Option<&'a LoudnessSpread>,
    files: Vec<JsonAuditFileEntry<'a>>,
    recommendations: Vec<JsonAuditRecommendation<'a>>,
    combined_action_flags: Vec<String>,
    errors: Vec<JsonInfoErrorEntry<'a>>,
}

#[derive(Debug, Serialize)]
struct JsonAuditFileEntry<'a> {
    path: String,
    #[serde(flatten)]
    probe: &'a AudioProbe,
    is_anomaly: bool,
    anomalies: InfoAnomalies,
    anomaly_fields: Vec<&'static str>,
    signal: &'a SignalMetrics,
}

#[derive(Debug, Serialize)]
struct JsonAuditRecommendation<'a> {
    rule: ffbach_core::RecommendationRule,
    scope: ffbach_core::RecommendationScope,
    severity: RecommendationSeverity,
    title: &'a str,
    rationale: &'a str,
    suggested_flags: &'a [String],
    affected_files: Vec<String>,
}

/// Renders an [`AuditReport`] as pretty-printed JSON with normalized display paths, full
/// [`AudioProbe`] + [`SignalMetrics`], and deterministic [`Recommendation`] entries.
pub fn render_audit_json(
    report: &AuditReport,
    filter: InfoFilter,
    cwd: Option<&Path>,
) -> Result<String, serde_json::Error> {
    let visible_entries = filtered_audit_entries(report, filter);
    let payload = JsonAuditReport {
        total_files: report.total_files,
        audited_files: report.audited_files,
        error_count: report.error_count,
        anomaly_count: report.anomaly_count,
        elapsed_secs: report.elapsed_secs,
        total_duration_secs: report.total_duration_secs,
        total_size_bytes: report.total_size_bytes,
        cancelled: report.cancelled,
        modal: report.modal.as_ref(),
        loudness_spread: report.loudness_spread.as_ref(),
        files: visible_entries
            .into_iter()
            .map(|entry| JsonAuditFileEntry {
                path: display_endpoint_path(&entry.endpoint, cwd),
                probe: &entry.probe,
                is_anomaly: entry.is_anomaly,
                anomalies: entry.anomalies,
                anomaly_fields: entry.anomalies.deviating_fields(),
                signal: &entry.signal,
            })
            .collect(),
        recommendations: report
            .recommendations
            .iter()
            .map(|rec| JsonAuditRecommendation {
                rule: rec.rule,
                scope: rec.scope,
                severity: rec.severity,
                title: rec.title.as_str(),
                rationale: rec.rationale.as_str(),
                suggested_flags: rec.suggested_flags.as_slice(),
                affected_files: rec
                    .affected_files
                    .iter()
                    .map(|ep| display_endpoint_path(ep, cwd))
                    .collect(),
            })
            .collect(),
        combined_action_flags: report.combined_action_flags(),
        errors: report
            .errors
            .iter()
            .map(|err| JsonInfoErrorEntry {
                path: display_endpoint_path(&err.endpoint, cwd),
                error: err.error.as_str(),
            })
            .collect(),
    };

    let mut rendered = serde_json::to_string_pretty(&payload)?;
    rendered.push('\n');
    Ok(rendered)
}

fn recommendations_for_endpoint(recs: &[Recommendation], endpoint: &IoEndpoint) -> String {
    let mut labels: Vec<String> = Vec::new();
    for rec in recs {
        let applies = rec.affected_files.is_empty() || rec.affected_files.contains(endpoint);
        if !applies {
            continue;
        }
        let item = if rec.suggested_flags.is_empty() {
            format!("{:?}", rec.rule)
        } else {
            rec.suggested_flags.join(" ")
        };
        if !labels.contains(&item) {
            labels.push(item);
        }
    }
    labels.join(";")
}

fn csv_opt_f64(val: Option<f64>, decimals: usize) -> String {
    val.filter(|v| v.is_finite())
        .map(|v| format!("{v:.decimals$}"))
        .unwrap_or_default()
}

/// Renders an [`AuditReport`] as RFC 4180 CSV containing header metadata, deep signal metrics,
/// per-file advisory flags, and audit errors.
pub fn render_audit_csv(report: &AuditReport, filter: InfoFilter, cwd: Option<&Path>) -> String {
    const HEADER: &str = "path,container,codec,is_lossy,bit_depth,channels,channel_layout,sample_rate_hz,bitrate_kbps,duration_secs,file_size_bytes,cover_art,has_video_track,mp4_faststart,probe_source,is_anomaly,anomaly_fields,lufs,lra_lu,true_peak_dbtp,sample_peak_db,rms_db,dc_offset,flat_factor,clipped_samples_est,is_clipping,is_silent,leading_silence_secs,trailing_silence_secs,total_silence_secs,silence_ratio,channel_similarity,is_dual_mono,recommendations,error";

    let mut out = String::new();
    let _ = writeln!(out, "{HEADER}");

    for entry in filtered_audit_entries(report, filter) {
        let p = &entry.probe;
        let s = &entry.signal;
        let bit_depth = match p.sample_format {
            Some(SampleFormat::Int(b)) => format!("{b}b"),
            Some(SampleFormat::Float(b)) => format!("{b}f"),
            None => String::new(),
        };
        let bitrate_kbps = p
            .bitrate_bps
            .filter(|&b| b > 0)
            .map(|b| (b.saturating_add(500) / 1_000).to_string())
            .unwrap_or_default();
        let duration_secs = p
            .duration_secs
            .filter(|d| d.is_finite() && *d >= 0.0)
            .map(|d| format!("{d:.3}"))
            .unwrap_or_default();
        let cover_art = match &p.cover_art {
            Some(info) => info.codec.clone().unwrap_or_else(|| "yes".to_string()),
            None => String::new(),
        };
        let mp4_faststart = p.mp4_faststart.map(|v| v.to_string()).unwrap_or_default();
        let anomaly_fields = entry.anomalies.deviating_fields().join(";");
        let recs_str = recommendations_for_endpoint(&report.recommendations, &entry.endpoint);

        let row = [
            display_endpoint_path(&entry.endpoint, cwd),
            p.container.clone(),
            p.codec.clone(),
            p.is_lossy.to_string(),
            bit_depth,
            p.channels.to_string(),
            p.channel_layout.clone().unwrap_or_default(),
            p.sample_rate.to_string(),
            bitrate_kbps,
            duration_secs,
            p.file_size_bytes.to_string(),
            cover_art,
            p.has_video_track.to_string(),
            mp4_faststart,
            format_probe_source(p.probe_source).to_string(),
            entry.is_anomaly.to_string(),
            anomaly_fields,
            csv_opt_f64(s.lufs, 2),
            csv_opt_f64(s.lra_lu, 2),
            csv_opt_f64(s.true_peak_dbtp, 2),
            csv_opt_f64(s.sample_peak_db, 2),
            csv_opt_f64(s.rms_db, 2),
            csv_opt_f64(s.dc_offset, 6),
            csv_opt_f64(s.flat_factor, 4),
            s.clipped_samples_est.to_string(),
            s.is_clipping.to_string(),
            s.is_silent.to_string(),
            format!("{:.3}", s.silence.leading_secs),
            format!("{:.3}", s.silence.trailing_secs),
            format!("{:.3}", s.silence.total_secs),
            format!("{:.4}", s.silence.silence_ratio),
            csv_opt_f64(s.channel_similarity, 4),
            s.is_dual_mono.map(|v| v.to_string()).unwrap_or_default(),
            recs_str,
            String::new(),
        ];
        let _ = writeln!(out, "{}", csv_join(&row));
    }

    for err in &report.errors {
        let mut row = vec![String::new(); 35];
        row[0] = display_endpoint_path(&err.endpoint, cwd);
        row[15] = "false".to_string();
        row[34] = err.error.clone();
        let _ = writeln!(out, "{}", csv_join(&row));
    }

    out
}

/// Renders an [`AuditReport`] as a GitHub-Flavored Markdown deep folder audit summary with
/// per-file signal metrics and non-binding advisory recommendations.
pub fn render_audit_markdown(
    report: &AuditReport,
    filter: InfoFilter,
    cwd: Option<&Path>,
) -> String {
    let visible_entries = filtered_audit_entries(report, filter);
    let mut out = String::new();
    let _ = writeln!(out, "# ffbach Deep Folder Audit Report");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "- **Files:** {} scanned ({} audited, {} error(s))",
        report.total_files, report.audited_files, report.error_count
    );
    let _ = writeln!(
        out,
        "- **Total duration:** {}",
        format_duration(Some(report.total_duration_secs))
    );
    let _ = writeln!(
        out,
        "- **Total size:** {}",
        format_bytes(report.total_size_bytes)
    );
    if let Some(modal) = &report.modal {
        let _ = writeln!(
            out,
            "- **Modal profile:** `{}` ({}/{} files) — **{} anomaly(ies)**",
            format_modal_signature(&modal.signature),
            modal.count,
            modal.total,
            report.anomaly_count
        );
    } else {
        let _ = writeln!(
            out,
            "- **Modal profile:** none (heterogeneous or tied batch)"
        );
    }
    if let Some(spread) = &report.loudness_spread {
        let _ = writeln!(out, "- **Loudness spread:** {}", format_spread_line(spread));
    }
    match filter {
        InfoFilter::All => {}
        InfoFilter::AnomaliesOnly => {
            let _ = writeln!(
                out,
                "- **Filter:** anomalies only ({}/{} files)",
                visible_entries.len(),
                report.files.len()
            );
        }
        InfoFilter::SummaryOnly => {
            let _ = writeln!(out, "- **Filter:** summary only");
        }
    }
    let _ = writeln!(out);

    if !visible_entries.is_empty() {
        let _ = writeln!(
            out,
            "| Status | File | Codec | Bit | Ch | Rate | LUFS | LRA | TP (dBTP) | Peak (dBFS) | DC | Sil% | ChSim | Signals |"
        );
        let _ = writeln!(
            out,
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
        );

        for entry in visible_entries {
            let p = &entry.probe;
            let s = &entry.signal;
            let signals = format_signal_flags(s);
            let has_signal_alert = signals != "-";
            let status = if entry.is_anomaly || has_signal_alert {
                "**alert**"
            } else {
                "ok"
            };
            let file = md_escape(&display_endpoint_path(&entry.endpoint, cwd));
            let codec = md_cell(&p.codec, entry.anomalies.codec);
            let bit = md_cell(
                &format_bit_depth(p.sample_format),
                entry.anomalies.sample_format,
            );
            let ch = md_cell(&format_channels(p.channels), entry.anomalies.channels);
            let rate = md_cell(
                &format_sample_rate_khz(p.sample_rate),
                entry.anomalies.sample_rate,
            );
            let lufs = md_escape(&format_opt_db(s.lufs, 1));
            let lra = md_escape(&format_opt_db(s.lra_lu, 1));
            let tp = md_escape(&format_opt_db(s.true_peak_dbtp, 1));
            let peak = md_escape(&format_opt_db(s.sample_peak_db, 1));
            let dc = md_escape(&format_opt_dc(s.dc_offset));
            let sil = md_escape(&format_silence_pct(s));
            let ch_sim = md_escape(&format_channel_sim(s));
            let sig_cell = md_cell(&signals, has_signal_alert);

            let _ = writeln!(
                out,
                "| {status} | {file} | {codec} | {bit} | {ch} | {rate} | {lufs} | {lra} | {tp} | {peak} | {dc} | {sil} | {ch_sim} | {sig_cell} |"
            );
        }
    } else if filter == InfoFilter::AnomaliesOnly && !report.files.is_empty() {
        let _ = writeln!(
            out,
            "_No anomalies or signal alerts detected across {} audited file(s)._",
            report.files.len()
        );
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "## Advisory Recommendations (Non-Binding)");
    let _ = writeln!(out);
    if report.recommendations.is_empty() {
        let _ = writeln!(
            out,
            "No loudness, signal-health, or format anomalies detected. No filters are recommended."
        );
    } else {
        let _ = writeln!(
            out,
            "> Advisory only: `ffbach` never modifies files or auto-applies filters. Review the findings below and pass only the flags you want."
        );
        let _ = writeln!(out);
        for rec in &report.recommendations {
            let badge = severity_badge(rec.severity);
            let _ = writeln!(out, "### [{badge}] {}", md_escape(&rec.title));
            let _ = writeln!(out);
            let _ = writeln!(out, "- **Rationale:** {}", md_escape(&rec.rationale));
            if !rec.suggested_flags.is_empty() {
                let _ = writeln!(
                    out,
                    "- **Suggested flags:** `{}`",
                    md_escape(&rec.suggested_flags.join(" "))
                );
            }
            if !rec.affected_files.is_empty() {
                let paths: Vec<String> = rec
                    .affected_files
                    .iter()
                    .map(|ep| format!("`{}`", md_escape(&display_endpoint_path(ep, cwd))))
                    .collect();
                let _ = writeln!(out, "- **Affected files:** {}", paths.join(", "));
            }
            let _ = writeln!(out);
        }

        let combined = report.combined_action_flags();
        if !combined.is_empty() {
            let _ = writeln!(
                out,
                "**Combined suggested ACTION flags (preview with `-n`):** `{}`",
                md_escape(&combined.join(" "))
            );
            let _ = writeln!(out);
        }
    }

    if !report.errors.is_empty() {
        let _ = writeln!(out, "## Errors ({})", report.errors.len());
        let _ = writeln!(out);
        for err in &report.errors {
            let path = md_escape(&display_endpoint_path(&err.endpoint, cwd));
            let msg = md_escape(&err.error);
            let _ = writeln!(out, "- `{path}`: {msg}");
        }
    }

    out
}
#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use ffbach_core::{Advisor, AuditErrorEntry, AuditInput, SilenceStats};
    use ffbach_engine::{ProbeError, build_info_report};

    use super::*;

    fn sample_probe(
        container: &str,
        codec: &str,
        sample_format: Option<SampleFormat>,
        channels: u16,
        sample_rate: u32,
        duration_secs: Option<f64>,
        size: u64,
    ) -> AudioProbe {
        AudioProbe {
            codec: codec.to_string(),
            is_lossy: sample_format.is_none(),
            container: container.to_string(),
            sample_rate,
            channels,
            channel_layout: Some(if channels == 1 { "mono" } else { "stereo" }.to_string()),
            sample_format,
            bitrate_bps: Some(1_411_200),
            duration_secs,
            file_size_bytes: size,
            has_video_track: false,
            cover_art: None,
            mp4_faststart: None,
            probe_source: ProbeSource::Native,
        }
    }

    fn sample_report() -> InfoReport {
        let p_majority = sample_probe(
            "flac",
            "flac",
            Some(SampleFormat::Int(24)),
            2,
            48_000,
            Some(10.0),
            2_000_000,
        );
        let p_rate_anomaly = sample_probe(
            "flac",
            "flac",
            Some(SampleFormat::Int(24)),
            2,
            96_000,
            Some(12.5),
            4_000_000,
        );
        build_info_report(
            vec![
                (IoEndpoint::local_path("ws/a.flac"), Ok(p_majority.clone())),
                (IoEndpoint::local_path("ws/b.flac"), Ok(p_majority)),
                (IoEndpoint::local_path("ws/hi_res.flac"), Ok(p_rate_anomaly)),
            ],
            0.05,
            false,
            false,
        )
    }

    #[test]
    fn table_highlights_only_deviating_cells_and_respects_no_color() {
        let report = sample_report();
        let cwd = Path::new("ws");

        let plain = render_info_table(&report, InfoFilter::All, Some(cwd), false);
        assert!(
            !plain.contains('\x1b'),
            "non-color table must emit zero ANSI escapes: {plain}"
        );
        assert!(plain.contains("Modal profile: flac 24b 2ch 48kHz (2/3 files) | 1 anomaly(ies)"));
        assert!(plain.contains("hi_res.flac"));
        let hi_res_line = plain
            .lines()
            .find(|l| l.contains("hi_res.flac"))
            .expect("hi_res row present");
        assert!(
            hi_res_line.starts_with('!'),
            "anomalous row must show '!' marker"
        );
        let a_line = plain
            .lines()
            .find(|l| l.contains("a.flac"))
            .expect("a.flac row present");
        assert!(
            a_line.starts_with(' '),
            "normal row must not show '!' marker"
        );

        let colored = render_info_table(&report, InfoFilter::All, Some(cwd), true);
        let colored_a = colored
            .lines()
            .find(|l| l.contains("a.flac"))
            .expect("a.flac row");
        assert!(
            !colored_a.contains('\x1b'),
            "non-anomalous row must not contain alert ANSI escapes: {colored_a:?}"
        );
        let colored_hi = colored
            .lines()
            .find(|l| l.contains("hi_res.flac"))
            .expect("hi_res row");
        assert!(
            colored_hi.contains('\x1b'),
            "anomalous row must highlight deviating cells"
        );
        // Only the marker and the deviating 96kHz cell are styled; matching cells ("flac", "24b", "2ch") remain plain.
        assert!(
            colored_hi.contains("\x1b[91m!\x1b[39m"),
            "expected alert styling on '!' marker in {colored_hi:?}"
        );
        assert!(
            colored_hi.contains("\x1b[33m96kHz\x1b[39m"),
            "expected alert styling on deviating 96kHz cell in {colored_hi:?}"
        );
        assert!(
            colored_hi.contains("  flac   24b  2ch  "),
            "matching codec/bit/ch cells must remain uncolored in {colored_hi:?}"
        );
    }

    #[test]
    fn csv_rfc4180_escaping_and_markdown_pipe_escaping() {
        let p = sample_probe(
            "wav",
            "pcm_s16le",
            Some(SampleFormat::Int(16)),
            2,
            44_100,
            Some(2.0),
            1024,
        );
        let p_other = sample_probe(
            "flac",
            "flac",
            Some(SampleFormat::Int(24)),
            1,
            48_000,
            Some(3.0),
            2048,
        );

        let report = build_info_report(
            vec![
                (
                    IoEndpoint::local_path("ws/track, \"live\" | 01.wav"),
                    Ok(p.clone()),
                ),
                (IoEndpoint::local_path("ws/track_02.wav"), Ok(p)),
                (IoEndpoint::local_path("ws/odd.flac"), Ok(p_other)),
                (
                    IoEndpoint::local_path("ws/bad, file|name.wav"),
                    Err(ProbeError::Parse {
                        endpoint: IoEndpoint::local_path("ws/bad, file|name.wav"),
                        message: "corrupt \"RIFF\"\nheader | truncated".to_string(),
                    }),
                ),
            ],
            0.12,
            false,
            false,
        );

        let csv = render_info_csv(&report, InfoFilter::All, Some(Path::new("ws")));
        assert!(csv.contains("\"track, \"\"live\"\" | 01.wav\""));
        assert!(csv.contains("\"bad, file|name.wav\""));
        assert!(csv.contains("codec;bit_depth;channels;sample_rate"));

        let md = render_info_markdown(&report, InfoFilter::All, Some(Path::new("ws")));
        assert!(md.contains("track, \"live\" \\| 01.wav"));
        assert!(md.contains("**anomaly**"));
        assert!(md.contains("**flac**"));
        assert!(md.contains("**24b**"));
        assert!(md.contains("**1ch**"));
        assert!(md.contains("**48kHz**"));
        assert!(md.contains("## Errors (1)"));
        assert!(md.contains("bad, file\\|name.wav"));

        let json_str =
            render_info_json(&report, InfoFilter::All, Some(Path::new("ws"))).expect("json render");
        let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid json");
        assert_eq!(parsed["total_files"], 4);
        assert_eq!(parsed["probed_files"], 3);
        assert_eq!(parsed["error_count"], 1);
        assert_eq!(parsed["anomaly_count"], 1);
        assert_eq!(parsed["files"][0]["path"], "track, \"live\" | 01.wav");
        assert_eq!(parsed["files"][2]["is_anomaly"], true);
        assert_eq!(parsed["errors"][0]["path"], "bad, file|name.wav");
    }

    #[test]
    fn resolve_format_infers_out_extension_and_honors_explicit_flags() {
        let base = InfoArgs {
            inputs: vec![],
            deep: false,
            json: false,
            csv: false,
            md: false,
            out: None,
            anomalies_only: false,
            summary: false,
            recursive: false,
            include_video: false,
            jobs: None,
            debug: false,
        };
        assert_eq!(resolve_info_format(&base), InfoOutputFormat::Table);

        let mut inferred_json = base.clone();
        inferred_json.out = Some(PathBuf::from("report.JSON"));
        assert_eq!(resolve_info_format(&inferred_json), InfoOutputFormat::Json);

        let mut inferred_csv = base.clone();
        inferred_csv.out = Some(PathBuf::from("out/summary.csv"));
        assert_eq!(resolve_info_format(&inferred_csv), InfoOutputFormat::Csv);

        let mut inferred_md = base.clone();
        inferred_md.out = Some(PathBuf::from("audit.md"));
        assert_eq!(
            resolve_info_format(&inferred_md),
            InfoOutputFormat::Markdown
        );

        let mut inferred_txt = base.clone();
        inferred_txt.out = Some(PathBuf::from("summary.txt"));
        assert_eq!(resolve_info_format(&inferred_txt), InfoOutputFormat::Table);

        // Explicit flag overrides file extension.
        let mut explicit_override = base;
        explicit_override.csv = true;
        explicit_override.out = Some(PathBuf::from("report.json"));
        assert_eq!(
            resolve_info_format(&explicit_override),
            InfoOutputFormat::Csv
        );
    }

    #[test]
    fn render_deep_audit_table_json_csv_md() {
        let p_main = sample_probe(
            "flac",
            "flac",
            Some(SampleFormat::Int(24)),
            2,
            48_000,
            Some(10.0),
            2_000_000,
        );
        let p_odd = sample_probe(
            "wav",
            "pcm_s16le",
            Some(SampleFormat::Int(16)),
            2,
            44_100,
            Some(10.0),
            1_500_000,
        );

        let report = Advisor::new().build_report(
            vec![
                AuditInput {
                    endpoint: IoEndpoint::local_path("ws/a.flac"),
                    probe: p_main.clone(),
                    signal: SignalMetrics {
                        lufs: Some(-12.0),
                        lra_lu: Some(4.0),
                        true_peak_dbtp: Some(-0.3),
                        sample_peak_db: Some(-0.4),
                        rms_db: Some(-14.0),
                        dc_offset: Some(0.01),
                        flat_factor: Some(0.0),
                        peak_count: Some(2),
                        clipped_samples_est: 0,
                        is_clipping: false,
                        is_silent: false,
                        silence: SilenceStats::default(),
                        channel_similarity: Some(1.0),
                        is_dual_mono: Some(true),
                    },
                },
                AuditInput {
                    endpoint: IoEndpoint::local_path("ws/b.flac"),
                    probe: p_main,
                    signal: SignalMetrics {
                        lufs: Some(-20.0),
                        lra_lu: Some(7.0),
                        true_peak_dbtp: Some(-3.0),
                        sample_peak_db: Some(-3.5),
                        rms_db: Some(-22.0),
                        dc_offset: Some(0.0),
                        flat_factor: Some(0.0),
                        peak_count: Some(1),
                        clipped_samples_est: 0,
                        is_clipping: false,
                        is_silent: false,
                        silence: SilenceStats::default(),
                        channel_similarity: Some(0.05),
                        is_dual_mono: Some(false),
                    },
                },
                AuditInput {
                    endpoint: IoEndpoint::local_path("ws/odd.wav"),
                    probe: p_odd,
                    signal: SignalMetrics {
                        lufs: Some(-16.0),
                        lra_lu: Some(5.0),
                        true_peak_dbtp: Some(-2.0),
                        sample_peak_db: Some(-2.2),
                        rms_db: Some(-18.0),
                        dc_offset: Some(0.0),
                        flat_factor: Some(0.0),
                        peak_count: Some(1),
                        clipped_samples_est: 0,
                        is_clipping: false,
                        is_silent: false,
                        silence: SilenceStats::default(),
                        channel_similarity: Some(0.1),
                        is_dual_mono: Some(false),
                    },
                },
            ],
            vec![AuditErrorEntry {
                endpoint: IoEndpoint::local_path("ws/bad.wav"),
                error: "corrupt stream".to_string(),
            }],
            0.35,
            false,
        );
        let cwd = Path::new("ws");

        let plain_table = render_audit_table(&report, InfoFilter::All, Some(cwd), false);
        assert!(
            !plain_table.contains('\x1b'),
            "plain audit table must emit zero ANSI escapes"
        );
        assert!(plain_table.contains("Loudness spread: -20.0 .. -12.0 LUFS"));
        assert!(plain_table.contains("Advisory recommendations"));
        assert!(plain_table.contains("--loudnorm-linear"));
        assert!(plain_table.contains("--highpass"));
        assert!(plain_table.contains("-c mono"));
        assert!(
            plain_table.contains("Combined suggested ACTION flags (preview with `-n`):"),
            "expected combined ACTION flags line:\n{plain_table}"
        );
        assert!(plain_table.contains("Errors (1):"));

        let json_str = render_audit_json(&report, InfoFilter::All, Some(cwd)).expect("audit json");
        let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid json");
        assert_eq!(parsed["audited_files"], 3);
        assert_eq!(parsed["error_count"], 1);
        assert_eq!(parsed["files"][0]["path"], "a.flac");
        assert_eq!(parsed["files"][0]["signal"]["is_dual_mono"], true);
        assert!(parsed["recommendations"].as_array().unwrap().len() >= 4);
        assert!(
            parsed["combined_action_flags"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v == "--loudnorm-linear")
        );

        let csv_str = render_audit_csv(&report, InfoFilter::All, Some(cwd));
        let csv_lines: Vec<&str> = csv_str.lines().collect();
        assert_eq!(csv_lines.len(), 5, "header + 3 files + 1 error");
        assert!(csv_lines[0].contains(",lufs,lra_lu,true_peak_dbtp,"));
        assert!(csv_str.contains("-c mono"));
        assert!(csv_str.contains("corrupt stream"));

        let md_str = render_audit_markdown(&report, InfoFilter::All, Some(cwd));
        assert!(md_str.contains("# ffbach Deep Folder Audit Report"));
        assert!(md_str.contains("## Advisory Recommendations (Non-Binding)"));
        assert!(md_str.contains("`--loudnorm-linear`"));
        assert!(md_str.contains("`--highpass`"));
        assert!(md_str.contains("`-c mono`"));
        assert!(md_str.contains("**Combined suggested ACTION flags (preview with `-n`):**"));
        assert!(md_str.contains("## Errors (1)"));
    }

    #[test]
    fn info_filter_anomalies_only_and_summary_preserve_batch_totals() {
        let report = sample_report();
        let cwd = Path::new("ws");

        let anom_table = render_info_table(&report, InfoFilter::AnomaliesOnly, Some(cwd), false);
        assert!(anom_table.contains("hi_res.flac"));
        assert!(!anom_table.contains("a.flac"));
        assert!(!anom_table.contains("b.flac"));
        assert!(anom_table.contains("3 file(s) scanned (3 probed, 0 error(s))"));
        assert!(anom_table.contains("8.00 MB"));

        let summary_table = render_info_table(&report, InfoFilter::SummaryOnly, Some(cwd), false);
        assert!(!summary_table.contains("hi_res.flac"));
        assert!(!summary_table.contains("a.flac"));
        assert!(
            summary_table
                .contains("Modal profile: flac 24b 2ch 48kHz (2/3 files) | 1 anomaly(ies)")
        );
        assert!(summary_table.contains("3 file(s) scanned (3 probed, 0 error(s))"));

        let anom_json: serde_json::Value = serde_json::from_str(
            &render_info_json(&report, InfoFilter::AnomaliesOnly, Some(cwd)).unwrap(),
        )
        .unwrap();
        assert_eq!(anom_json["total_files"], 3);
        assert_eq!(anom_json["files"].as_array().unwrap().len(), 1);
        assert_eq!(anom_json["files"][0]["path"], "hi_res.flac");

        let summary_json: serde_json::Value = serde_json::from_str(
            &render_info_json(&report, InfoFilter::SummaryOnly, Some(cwd)).unwrap(),
        )
        .unwrap();
        assert_eq!(summary_json["total_files"], 3);
        assert!(summary_json["files"].as_array().unwrap().is_empty());

        let anom_md = render_info_markdown(&report, InfoFilter::AnomaliesOnly, Some(cwd));
        assert!(anom_md.contains("anomalies only (1/3 files)"));
        assert!(anom_md.contains("hi_res.flac"));
        assert!(!anom_md.contains("a.flac"));

        let summary_md = render_info_markdown(&report, InfoFilter::SummaryOnly, Some(cwd));
        assert!(summary_md.contains("summary only"));
        assert!(!summary_md.contains("| Status | File |"));
    }

    #[test]
    fn audit_render_appends_combined_action_flags_line_only_when_actions_present() {
        let p_clean = sample_probe(
            "flac",
            "flac",
            Some(SampleFormat::Int(16)),
            2,
            48_000,
            Some(5.0),
            1_000_000,
        );
        let clean_report = Advisor::new().build_report(
            vec![AuditInput {
                endpoint: IoEndpoint::local_path("ws/clean.flac"),
                probe: p_clean,
                signal: SignalMetrics {
                    lufs: Some(-16.0),
                    lra_lu: Some(4.0),
                    true_peak_dbtp: Some(-2.0),
                    sample_peak_db: Some(-2.5),
                    rms_db: Some(-18.0),
                    dc_offset: Some(0.0),
                    flat_factor: Some(0.0),
                    peak_count: Some(1),
                    clipped_samples_est: 0,
                    is_clipping: false,
                    is_silent: false,
                    silence: SilenceStats::default(),
                    channel_similarity: Some(0.2),
                    is_dual_mono: Some(false),
                },
            }],
            vec![],
            0.1,
            false,
        );

        let clean_table = render_audit_table(
            &clean_report,
            InfoFilter::AnomaliesOnly,
            Some(Path::new("ws")),
            false,
        );
        assert!(
            clean_table
                .contains("No anomalies or signal alerts detected across 1 audited file(s).")
        );
        assert!(!clean_table.contains("Combined suggested ACTION flags"));

        let clean_md = render_audit_markdown(
            &clean_report,
            InfoFilter::SummaryOnly,
            Some(Path::new("ws")),
        );
        assert!(!clean_md.contains("Combined suggested ACTION flags"));
        assert!(!clean_md.contains("| Status | File |"));
    }

    #[test]
    fn audit_render_uses_core_signal_alerts_for_all_silent_ratio() {
        let p = sample_probe(
            "wav",
            "pcm_s16le",
            Some(SampleFormat::Int(16)),
            2,
            48_000,
            Some(10.0),
            1_000_000,
        );
        let report = Advisor::new().build_report(
            vec![AuditInput {
                endpoint: IoEndpoint::local_path("ws/all_silent_ratio.wav"),
                probe: p,
                signal: SignalMetrics {
                    lufs: Some(-50.0),
                    lra_lu: Some(1.0),
                    true_peak_dbtp: Some(-24.0),
                    sample_peak_db: Some(-25.0),
                    rms_db: Some(-52.0),
                    dc_offset: Some(0.0),
                    flat_factor: Some(0.0),
                    peak_count: Some(1),
                    clipped_samples_est: 0,
                    is_clipping: false,
                    is_silent: false,
                    silence: SilenceStats {
                        leading_secs: 9.95,
                        trailing_secs: 0.0,
                        total_secs: 9.95,
                        silence_ratio: 0.995,
                        long_silence_count: 1,
                        intervals: vec![],
                    },
                    channel_similarity: Some(0.1),
                    is_dual_mono: Some(false),
                },
            }],
            vec![],
            0.1,
            false,
        );
        let cwd = Path::new("ws");

        let table = render_audit_table(&report, InfoFilter::AnomaliesOnly, Some(cwd), false);
        let row = table
            .lines()
            .find(|line| line.contains("all_silent_ratio.wav"))
            .expect("all_silent_ratio row must appear under --anomalies-only");
        assert!(row.starts_with('!'), "expected '!' alert marker: {row}");
        assert!(row.contains("silent"), "expected 'silent' flag: {row}");
        assert!(
            !row.contains("silence"),
            "must NOT classify >= all_silent_ratio as trimmable 'silence': {row}"
        );

        let md = render_audit_markdown(&report, InfoFilter::AnomaliesOnly, Some(cwd));
        let md_row = md
            .lines()
            .find(|line| line.contains("all_silent_ratio.wav"))
            .expect("markdown row present");
        assert!(
            md_row.contains("**silent**"),
            "expected **silent**: {md_row}"
        );
        assert!(
            !md_row.contains("silence"),
            "must NOT emit 'silence' in markdown: {md_row}"
        );
    }
}
