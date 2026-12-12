//! Pure zero-legacy termination policy formatting, decision-timestamp, and
//! sidecar payload helpers (ADR-020 Stage 1a-ii).
//!
//! Legacy `AlfarsLab::research_termination_source` lives strictly inside
//! quarantined strategy legacy plane over `LegacySessionSlots`.

use std::fmt::Display;
use std::path::Path;

use alfars_core::time::{Timestamp, TradingDate};

use crate::error::LabError;

pub(crate) fn invalid(detail: impl Display) -> LabError {
    LabError::ResourceLimit {
        detail: format!("termination replay context: {detail}"),
    }
}

pub(crate) fn termination_policy_tag(
    fingerprint: Option<&str>,
    cutoff_micros: Option<u64>,
) -> serde_json::Value {
    match (fingerprint, cutoff_micros) {
        (Some(fingerprint), Some(data_cutoff_micros)) => serde_json::json!({
            "policy": "public-termination-exit.v1",
            "source_fingerprint": fingerprint,
            "data_cutoff_micros": data_cutoff_micros,
        }),
        _ => serde_json::Value::Null,
    }
}

pub(crate) fn decision_at(date: TradingDate) -> Result<Timestamp, LabError> {
    let micros = date
        .days()
        .checked_mul(86_400_000_000)
        .and_then(|n| n.checked_add(3_600_000_000))
        .ok_or_else(|| invalid("decision time overflow"))?;
    Ok(Timestamp::from_micros(micros))
}

pub(crate) fn write_sidecar_payload(
    payload: &impl serde::Serialize,
    path: &Path,
) -> Result<(), LabError> {
    use std::io::Write;
    let file = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .map_err(invalid)?;
    let mut writer = std::io::BufWriter::with_capacity(65536, file);
    serde_json::to_writer(&mut writer, payload).map_err(invalid)?;
    writer.flush().map_err(invalid)?;
    writer.get_ref().sync_all().map_err(invalid)
}
