//! Bounded CSI 300 price-index observations owned by Data.
use std::collections::BTreeMap;
use std::path::Path;

use arrow::array::{Array, Float64Array, StringArray};
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::hive;
use super::pit_helpers::inspect_file;
use super::state::FetchState;
use crate::{AssembledDataEnv, DataError};
use alfars_core::time::{Timestamp, TradingDate};

#[derive(Debug, Serialize)]
pub struct ResearchIndexClose {
    pub code: String,
    pub source: String,
    pub observed_at: String,
    pub content_fingerprint: String,
    pub calendar_fingerprint: String,
    pub dates: Vec<TradingDate>,
    pub close: Vec<f64>,
    pub unit: String,
}

fn invalid(detail: impl Into<String>) -> DataError {
    DataError::Contract {
        detail: format!("research index close: {}", detail.into()),
    }
}

/// Called only while a bounded Tushare acquisition holds the selected source read lease.
pub(crate) fn read_index_close(
    env: &AssembledDataEnv,
    source: &str,
    dates: &[TradingDate],
    cutoff: Timestamp,
    cap: u64,
) -> Result<ResearchIndexClose, DataError> {
    if dates.len() < 2 || dates.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(invalid(
            "a strictly ordered anchor and execution axis is required",
        ));
    }
    let calendar = env.bound_calendar()?;
    if calendar.lineage().source() != source {
        return Err(invalid("calendar and model source differ"));
    }
    let first_date =
        alfars_core::time::Date::try_from(dates[0]).map_err(|e| invalid(e.to_string()))?;
    let last_date = alfars_core::time::Date::try_from(dates[dates.len() - 1])
        .map_err(|e| invalid(e.to_string()))?;
    let window = alfars_core::time::DateRange::new(first_date, last_date)
        .ok_or_else(|| invalid("invalid date range"))?;
    if calendar.semantics().trading_days_in(window) != dates {
        return Err(invalid(
            "requested dates are not the complete actual trading axis",
        ));
    }
    let root = Path::new(
        env.tushare_roots
            .get(source)
            .ok_or_else(|| invalid("model source is not configured TuShare"))?,
    );
    let state =
        FetchState::load(&root.join("_fetch_state.json")).map_err(|e| invalid(e.to_string()))?;
    let table = state
        .tables
        .get("index_daily")
        .ok_or_else(|| invalid("index_daily has no committed fetch state"))?;
    if table.contains_key("pending_run") {
        return Err(invalid("index_daily publication is pending"));
    }
    let logical = hive::checkpoint_logical_path("000300.SH").map_err(|e| invalid(e.to_string()))?;
    let cutoff_text = chrono::DateTime::<chrono::Utc>::from_timestamp_micros(
        i64::try_from(cutoff.micros()).map_err(|_| invalid("cutoff overflow"))?,
    )
    .ok_or_else(|| invalid("invalid cutoff"))?
    .format("%Y%m%dT%H%M%S%fZ")
    .to_string();
    let (observed, retained_path) =
        hive::pit_file_as_of(&root.join("pit"), "index_daily", &logical, &cutoff_text)
            .map_err(|e| invalid(e.to_string()))?
            .ok_or_else(|| invalid("CSI 300 has no retained observation at the Research cutoff"))?;
    let latest = hive::latest_pit_observed_at(&root.join("pit"), "index_daily", &logical)
        .map_err(|e| invalid(e.to_string()))?
        .ok_or_else(|| invalid("CSI 300 observation is absent"))?;
    let latest_path = hive::pit_version_file(&root.join("pit"), "index_daily", &logical, &latest)
        .map_err(|e| invalid(e.to_string()))?;
    let current_path = root.join("index_daily/000300.SH.parquet");
    if !retained_path.is_file() || !current_path.is_file() {
        return Err(invalid(
            "CSI 300 current or retained observation is missing",
        ));
    }
    // Authenticate the current publication separately; a genuine later revision
    // does not replace the retained observation selected by the model cutoff.
    let mut current_digest = Sha256::new();
    inspect_file(
        &current_path,
        "index_daily current",
        &mut current_digest,
        cap / 2,
    )?;
    inspect_file(
        &latest_path,
        "index_daily latest",
        &mut current_digest,
        cap / 2,
    )?;
    let published = hive::read_parquet(&current_path).map_err(|e| invalid(e.to_string()))?;
    let latest_batch = hive::read_parquet(&latest_path).map_err(|e| invalid(e.to_string()))?;
    if published != latest_batch {
        return Err(invalid(
            "current and committed retained CSI 300 observations differ",
        ));
    }
    drop((published, latest_batch));
    let mut digest = Sha256::new();
    digest.update(source.as_bytes());
    digest.update(observed.as_bytes());
    inspect_file(&retained_path, "index_daily selected", &mut digest, cap / 2)?;
    let current = hive::read_parquet(&retained_path).map_err(|e| invalid(e.to_string()))?;
    let string_column = |name: &str| -> Result<&StringArray, DataError> {
        current
            .column_by_name(name)
            .and_then(|column| column.as_any().downcast_ref::<StringArray>())
            .ok_or_else(|| invalid(format!("{name} must be a string column")))
    };
    let codes = string_column("ts_code")?;
    let prices = current
        .column_by_name("close")
        .and_then(|column| column.as_any().downcast_ref::<Float64Array>())
        .ok_or_else(|| invalid("close must be a floating-point column"))?;
    let mut positions = BTreeMap::new();
    for row in 0..current.num_rows() {
        if codes.is_null(row) || codes.value(row) != "000300.SH" {
            return Err(invalid("foreign index code or unavailable trading date"));
        }
        let day =
            super::source::required_date_text(&current, "trade_date", row).map_err(invalid)?;
        if positions.insert(day, row).is_some() {
            return Err(invalid("duplicate index date"));
        }
    }
    let mut close = Vec::new();
    close
        .try_reserve_exact(dates.len())
        .map_err(|e| DataError::ResourceLimit {
            detail: e.to_string(),
        })?;
    for day in dates {
        let date = alfars_core::time::Date::try_from(*day)
            .and_then(chrono::NaiveDate::try_from)
            .map_err(|e| invalid(e.to_string()))?
            .format("%Y%m%d")
            .to_string();
        let row = *positions
            .get(date.as_str())
            .ok_or_else(|| invalid(format!("missing CSI 300 close on {date}")))?;
        if prices.is_null(row) || !prices.value(row).is_finite() || prices.value(row) <= 0.0 {
            return Err(invalid(format!(
                "unavailable or nonpositive CSI 300 close on {date}"
            )));
        }
        close.push(prices.value(row));
        digest.update(day.days().to_le_bytes());
        digest.update(prices.value(row).to_bits().to_le_bytes());
    }
    Ok(ResearchIndexClose {
        code: "000300.SH".into(),
        source: source.into(),
        observed_at: observed,
        content_fingerprint: format!("{:x}", digest.finalize()),
        calendar_fingerprint: calendar.lineage().content_fingerprint().into(),
        dates: dates.to_vec(),
        close,
        unit: "index_points".into(),
    })
}
