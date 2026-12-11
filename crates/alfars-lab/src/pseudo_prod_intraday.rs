//! L3 Arrow/Parquet loader and `LabError` boundary adapter for intraday L1/L2
//! snapshot and L2/L3 MBO (LOB) matching (`AF-108`, ADR-015 Stage 2).
//!
//! Pure matching DTOs, `IntradayMatchIndex`, snapshot sweep matching, FIFO MBO
//! `LimitOrderBook`, fill trimming, two-leg futures roll, and multi-day replay
//! live authoritatively in L2 `alfars-executor::intraday`.

use std::collections::{BTreeMap, HashSet};

use arrow::array::Array;
use chrono::{Datelike, NaiveDate};

use alfars_core::time::Date;
use alfars_data::panel::dataspec::spec::{SessionClock, TableSource};
use alfars_data::panel::dataspec::table::{
    ColumnData, ColumnKind, DataTable, epoch_days_to_naive_date, naive_date_to_epoch_days,
    parse_date_str,
};
use alfars_data::storage::io::load_table_raw;
use alfars_executor::ExecError;

pub use alfars_executor::{
    BookSide, IntradayDayExecutionRequest, IntradayDayExecutionResult,
    IntradayExecutionAttribution, IntradayMatchIndex, IntradayMatchMode, IntradayReplayConfig,
    IntradayReplayResult, IntradayStepOptions, MboEvent, MboEventType, PriceLevel,
    SnapshotBookEvent, merge_attribution,
};

use crate::error::LabError;

const EPS: f64 = 1e-12;
const MAX_SNAPSHOT_LEVELS: usize = 10;
const WIND_INT_PRICE_SCALE: f64 = 1e-4;

// ---------------------------------------------------------------------------
// Date / Timestamp Parsing Helpers (Zero String Slicing / Zero Raw Indexing)
// ---------------------------------------------------------------------------

#[inline]
fn naive_date_to_ymd_i32(d: NaiveDate) -> i32 {
    d.year() * 10_000 + (d.month() as i32) * 100 + (d.day() as i32)
}

#[inline]
fn try_date_to_ymd_i32(date: Date) -> Option<i32> {
    NaiveDate::try_from(date).ok().map(naive_date_to_ymd_i32)
}

#[inline]
fn epoch_days_to_ymd_i32(days: i32) -> Option<i32> {
    epoch_days_to_naive_date(days).map(naive_date_to_ymd_i32)
}

#[inline]
fn is_explicit_trading_day_col(name: &str) -> bool {
    matches!(
        name,
        "trading_day" | "TradingDay" | "trading_date" | "TradingDate"
    )
}

fn parse_hhmmss_us(v: i64) -> Option<i64> {
    if !(0..=235_959).contains(&v) {
        return None;
    }
    let h = v / 10_000;
    let m = (v / 100) % 100;
    let s = v % 100;
    if (0..=23).contains(&h) && (0..=59).contains(&m) && (0..=59).contains(&s) {
        Some((h * 3600 + m * 60 + s) * 1_000_000)
    } else {
        None
    }
}

fn parse_hhmmssmmm_us(v: i64) -> Option<i64> {
    if !(0..=235_959_999).contains(&v) {
        return None;
    }
    let h = v / 10_000_000;
    let m = (v / 100_000) % 100;
    let s = (v / 1_000) % 100;
    let ms = v % 1_000;
    if (0..=23).contains(&h)
        && (0..=59).contains(&m)
        && (0..=59).contains(&s)
        && (0..=999).contains(&ms)
    {
        Some((h * 3600 + m * 60 + s) * 1_000_000 + ms * 1_000)
    } else {
        None
    }
}

fn parse_time_part_us(raw: &str) -> Option<i64> {
    let stripped_tz = raw
        .trim()
        .split(['Z', 'z', '+'])
        .next()
        .unwrap_or_default()
        .split('-')
        .next()
        .unwrap_or_default()
        .trim();
    if stripped_tz.is_empty() {
        return None;
    }
    let mut dot_parts = stripped_tz.split('.');
    let hms = dot_parts.next()?.trim();
    let frac_opt = dot_parts.next();
    if dot_parts.next().is_some() {
        return None;
    }

    let mut colon_parts = hms.split(':');
    let h = colon_parts.next()?.parse::<i64>().ok()?;
    let m = colon_parts.next()?.parse::<i64>().ok()?;
    let s = match colon_parts.next() {
        Some(ss) => ss.parse::<i64>().ok()?,
        None => 0,
    };
    if colon_parts.next().is_some() {
        return None;
    }
    if !(0..=23).contains(&h) || !(0..=59).contains(&m) || !(0..=59).contains(&s) {
        return None;
    }

    let mut frac_us = 0_i64;
    if let Some(frac) = frac_opt {
        if frac.is_empty() || !frac.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let mut digits_used = 0usize;
        for b in frac.bytes().take(6) {
            frac_us = frac_us * 10 + i64::from(b.saturating_sub(b'0'));
            digits_used += 1;
        }
        while digits_used < 6 {
            frac_us *= 10;
            digits_used += 1;
        }
    }

    Some((h * 3600 + m * 60 + s) * 1_000_000 + frac_us)
}

#[derive(Debug, Clone, Copy)]
struct ParsedTimestamp {
    /// Calendar epoch days embedded directly in the timestamp (when present).
    cal_epoch_days: Option<i32>,
    /// Time-of-day in microseconds since midnight (`0..86_400_000_000`).
    tod_us: i64,
    /// Full Unix epoch microseconds when calendar date was embedded.
    full_epoch_us: Option<i64>,
}

fn parse_epoch_us(us: i64) -> ParsedTimestamp {
    let day = us.div_euclid(86_400_000_000) as i32;
    let tod_us = us.rem_euclid(86_400_000_000);
    ParsedTimestamp {
        cal_epoch_days: Some(day),
        tod_us,
        full_epoch_us: Some(us),
    }
}

fn parse_timestamp_str(raw: &str, prefer_hhmmssmmm: bool) -> Option<ParsedTimestamp> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((date_part, time_part)) =
        trimmed.split_once(' ').or_else(|| trimmed.split_once('T'))
    {
        let nd = parse_date_str(date_part)?;
        let day = naive_date_to_epoch_days(nd);
        let tod_us = parse_time_part_us(time_part)?;
        let full = i64::from(day)
            .checked_mul(86_400_000_000)?
            .checked_add(tod_us)?;
        return Some(ParsedTimestamp {
            cal_epoch_days: Some(day),
            tod_us,
            full_epoch_us: Some(full),
        });
    }
    if trimmed.contains(':') {
        let tod_us = parse_time_part_us(trimmed)?;
        return Some(ParsedTimestamp {
            cal_epoch_days: None,
            tod_us,
            full_epoch_us: None,
        });
    }
    if trimmed.bytes().all(|b| b.is_ascii_digit()) {
        let v = trimmed.parse::<i64>().ok()?;
        let use_ms = prefer_hhmmssmmm || (trimmed.len() >= 7 && trimmed.len() <= 9);
        return parse_timestamp_i64(v, use_ms);
    }
    None
}

fn parse_timestamp_i64(v: i64, use_hhmmssmmm: bool) -> Option<ParsedTimestamp> {
    if v < 0 {
        return None;
    }
    if v >= 1_000_000_000_000_000_000 {
        return Some(parse_epoch_us(v / 1_000));
    }
    if v >= 1_000_000_000_000_000 {
        return Some(parse_epoch_us(v));
    }
    if v >= 1_000_000_000_000 {
        return Some(parse_epoch_us(v.checked_mul(1_000)?));
    }
    if v >= 900_000_000 {
        return Some(parse_epoch_us(v.checked_mul(1_000_000)?));
    }
    let tod_us = if use_hhmmssmmm {
        parse_hhmmssmmm_us(v)?
    } else {
        parse_hhmmss_us(v)?
    };
    Some(ParsedTimestamp {
        cal_epoch_days: None,
        tod_us,
        full_epoch_us: None,
    })
}

fn detect_column_hhmmssmmm(col_name: &str, col: &ColumnData) -> bool {
    if matches!(col_name, "时间" | "订单时间") {
        return true;
    }
    match col {
        ColumnData::I64 { values, valid } => values.iter().enumerate().any(|(i, &v)| {
            !valid
                .as_ref()
                .is_some_and(|m| m.get(i).copied().unwrap_or(0) == 0)
                && (235_960..=235_959_999).contains(&v)
        }),
        ColumnData::F64 { values, valid } => values.iter().enumerate().any(|(i, &v)| {
            !valid
                .as_ref()
                .is_some_and(|m| m.get(i).copied().unwrap_or(0) == 0)
                && v.is_finite()
                && (235_960.0..=235_959_999.0).contains(&v)
        }),
        _ => false,
    }
}

fn parse_timestamp_column(
    col_name: &str,
    col: &ColumnData,
    table_label: &str,
) -> Result<Vec<ParsedTimestamp>, LabError> {
    let n = col.len();
    let use_ms = detect_column_hhmmssmmm(col_name, col);
    let mut out = Vec::with_capacity(n);
    match col {
        ColumnData::Str(arr) => {
            for i in 0..n {
                if arr.is_null(i) {
                    return Err(LabError::Internal(format!(
                        "{table_label}: null timestamp at row {i} in column {col_name:?}"
                    )));
                }
                let raw = arr.value(i);
                let parsed = parse_timestamp_str(raw, use_ms).ok_or_else(|| {
                    LabError::Internal(format!(
                        "{table_label}: invalid/empty timestamp {raw:?} at row {i} in column {col_name:?}"
                    ))
                })?;
                out.push(parsed);
            }
        }
        ColumnData::I64 { values, valid } => {
            for (i, &v) in values.iter().enumerate() {
                if valid
                    .as_ref()
                    .is_some_and(|m| m.get(i).copied().unwrap_or(0) == 0)
                {
                    return Err(LabError::Internal(format!(
                        "{table_label}: null integer timestamp at row {i} in column {col_name:?}"
                    )));
                }
                let parsed = parse_timestamp_i64(v, use_ms).ok_or_else(|| {
                    LabError::Internal(format!(
                        "{table_label}: invalid integer timestamp {v} at row {i} in column {col_name:?}"
                    ))
                })?;
                out.push(parsed);
            }
        }
        ColumnData::F64 { values, valid } => {
            for (i, &v) in values.iter().enumerate() {
                if valid
                    .as_ref()
                    .is_some_and(|m| m.get(i).copied().unwrap_or(0) == 0)
                    || !v.is_finite()
                {
                    return Err(LabError::Internal(format!(
                        "{table_label}: null/non-finite numeric timestamp at row {i} in column {col_name:?}"
                    )));
                }
                let rounded = v.round();
                if (v - rounded).abs() > 1e-6 {
                    return Err(LabError::Internal(format!(
                        "{table_label}: non-integer float timestamp {v} at row {i} in column {col_name:?}"
                    )));
                }
                let parsed = parse_timestamp_i64(rounded as i64, use_ms).ok_or_else(|| {
                    LabError::Internal(format!(
                        "{table_label}: invalid numeric timestamp {v} at row {i} in column {col_name:?}"
                    ))
                })?;
                out.push(parsed);
            }
        }
        ColumnData::Date32 { values, valid } => {
            for (i, &d) in values.iter().enumerate() {
                if valid
                    .as_ref()
                    .is_some_and(|m| m.get(i).copied().unwrap_or(0) == 0)
                {
                    return Err(LabError::Internal(format!(
                        "{table_label}: null Date32 timestamp at row {i} in column {col_name:?}"
                    )));
                }
                let full = i64::from(d).saturating_mul(86_400_000_000);
                out.push(ParsedTimestamp {
                    cal_epoch_days: Some(d),
                    tod_us: 0,
                    full_epoch_us: Some(full),
                });
            }
        }
        ColumnData::Bool { .. } => {
            return Err(LabError::Internal(format!(
                "{table_label}: timestamp column {col_name:?} has unsupported Boolean type"
            )));
        }
    }
    Ok(out)
}

/// Resolve `(trade_date_ymd, sort_timestamp_us)` for a single row respecting `SessionClock`.
fn resolve_row_session_date_and_ts(
    parsed_ts: ParsedTimestamp,
    date_col_day: Option<i32>,
    date_is_explicit_trading_day: bool,
    clock: Option<&SessionClock>,
) -> Option<(i32, i64)> {
    let night_roll = clock.and_then(SessionClock::night_rollover_sec);
    let tod_sec = (parsed_ts.tod_us / 1_000_000) as i32;

    let trade_epoch_days = if let Some(d) = date_col_day {
        if !date_is_explicit_trading_day && night_roll.is_some_and(|roll| tod_sec >= roll) {
            d.saturating_add(1)
        } else {
            d
        }
    } else {
        let cal_d = parsed_ts.cal_epoch_days?;
        if night_roll.is_some_and(|roll| tod_sec >= roll) {
            cal_d.saturating_add(1)
        } else {
            cal_d
        }
    };

    let ymd = epoch_days_to_ymd_i32(trade_epoch_days)?;
    let sort_us = if let Some(full_us) = parsed_ts.full_epoch_us {
        full_us
    } else {
        let intra_us = if night_roll.is_some_and(|roll| tod_sec >= roll) {
            parsed_ts.tod_us.saturating_sub(86_400_000_000)
        } else {
            parsed_ts.tod_us
        };
        i64::from(trade_epoch_days)
            .saturating_mul(86_400_000_000)
            .saturating_add(intra_us)
    };

    Some((ymd, sort_us))
}

// ---------------------------------------------------------------------------
// Column Resolution Helpers
// ---------------------------------------------------------------------------

fn resolve_symbol_col(
    table: &DataTable,
    source: &TableSource,
    table_label: &str,
) -> Result<String, LabError> {
    if !source.key.trim().is_empty() && table.has_column(source.key.trim()) {
        return Ok(source.key.trim().to_string());
    }
    const CANDIDATES: &[&str] = &[
        "ts_code",
        "symbol",
        "InstrumentID",
        "instrument_id",
        "order_book_id",
        "code",
        "万得代码",
    ];
    for &c in CANDIDATES {
        if table.has_column(c) {
            return Ok(c.to_string());
        }
    }
    Err(LabError::Internal(format!(
        "{table_label}: missing symbol column (expected {:?} or one of {:?}; available: {:?})",
        source.key,
        CANDIDATES,
        table.column_names()
    )))
}

fn resolve_timestamp_col(
    table: &DataTable,
    source: &TableSource,
    table_label: &str,
) -> Result<String, LabError> {
    if let Some(explicit) = source.timestamp_col.as_deref() {
        let trimmed = explicit.trim();
        if table.has_column(trimmed) {
            return Ok(trimmed.to_string());
        }
        return Err(LabError::Internal(format!(
            "{table_label}: configured timestamp_col {trimmed:?} not found (available: {:?})",
            table.column_names()
        )));
    }
    const CANDIDATES: &[&str] = &[
        "timestamp",
        "TimeStamp",
        "datetime",
        "时间",
        "time",
        "bar_time",
        "ts",
        "订单时间",
    ];
    for &c in CANDIDATES {
        if table.has_column(c) {
            return Ok(c.to_string());
        }
    }
    Err(LabError::Internal(format!(
        "{table_label}: missing timestamp column (expected one of {:?}; available: {:?})",
        CANDIDATES,
        table.column_names()
    )))
}

fn resolve_optional_date_col(table: &DataTable, source: &TableSource) -> Option<(String, bool)> {
    // Prefer explicit trading-day columns over calendar date columns when present.
    const TRADING_DAY_COLS: &[&str] = &["trading_day", "TradingDay", "trading_date", "TradingDate"];
    let configured = source.date_col.trim();
    if !configured.is_empty()
        && is_explicit_trading_day_col(configured)
        && table.has_column(configured)
    {
        return Some((configured.to_string(), true));
    }
    for &c in TRADING_DAY_COLS {
        if table.has_column(c) {
            return Some((c.to_string(), true));
        }
    }
    if !configured.is_empty() && table.has_column(configured) {
        return Some((configured.to_string(), false));
    }
    const CAL_DATE_COLS: &[&str] = &["trade_date", "自然日", "date"];
    for &c in CAL_DATE_COLS {
        if table.has_column(c) {
            return Some((c.to_string(), false));
        }
    }
    None
}

fn find_first_col(table: &DataTable, candidates: &[&str]) -> Option<String> {
    candidates
        .iter()
        .find(|&&c| table.has_column(c))
        .map(|&c| c.to_string())
}

/// Extract numeric column as `(values, valid)` with explicit Wind integer `1e-4` scaling
/// ONLY when `is_wind_chinese_price_col && col.kind() == ColumnKind::I64`.
fn extract_price_col(table: &DataTable, col_name: &str, is_wind_col: bool) -> (Vec<f64>, Vec<u8>) {
    let Some(col) = table.column(col_name) else {
        return (Vec::new(), Vec::new());
    };
    let scale = if is_wind_col && col.kind() == ColumnKind::I64 {
        WIND_INT_PRICE_SCALE
    } else {
        1.0
    };
    let (mut vals, valid) = col.to_f64_with_valid();
    if (scale - 1.0).abs() > EPS {
        for v in &mut vals {
            if v.is_finite() {
                *v *= scale;
            }
        }
    }
    (vals, valid)
}

fn extract_u64_col(col: &ColumnData) -> Vec<u64> {
    let n = col.len();
    match col {
        ColumnData::I64 { values, valid } => values
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if valid
                    .as_ref()
                    .is_some_and(|m| m.get(i).copied().unwrap_or(0) == 0)
                    || v <= 0
                {
                    0
                } else {
                    v as u64
                }
            })
            .collect(),
        ColumnData::F64 { values, valid } => values
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if valid
                    .as_ref()
                    .is_some_and(|m| m.get(i).copied().unwrap_or(0) == 0)
                    || !v.is_finite()
                    || v <= 0.0
                {
                    0
                } else {
                    v.round() as u64
                }
            })
            .collect(),
        ColumnData::Str(arr) => (0..n)
            .map(|i| {
                if arr.is_null(i) {
                    0
                } else {
                    arr.value(i).trim().parse::<u64>().unwrap_or(0)
                }
            })
            .collect(),
        ColumnData::Bool { .. } | ColumnData::Date32 { .. } => vec![0; n],
    }
}

#[inline]
fn get_valid_f64(vals: &[f64], valid: &[u8], idx: usize) -> Option<f64> {
    if valid.get(idx).copied().unwrap_or(0) == 0 {
        return None;
    }
    vals.get(idx).copied().filter(|v| v.is_finite())
}

// ---------------------------------------------------------------------------
// Table Loading & Index Construction
// ---------------------------------------------------------------------------

fn load_source_with_cutoff(
    source: &TableSource,
    cutoff_naive: NaiveDate,
    default_clock: Option<&SessionClock>,
    label: &str,
) -> Result<DataTable, LabError> {
    let mut eff_source = source.clone();
    if eff_source.session_clock.is_none() {
        eff_source.session_clock = default_clock.cloned();
    }
    load_table_raw(&eff_source, Some(cutoff_naive), None, None, None, None)
        .map_err(|e| LabError::Internal(format!("{label}: failed loading TableSource: {e:?}")))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SnapshotSchemaFamily {
    CanonicalEnglish,
    CnFutures,
    CnCbRqdatac,
    CnAshareWind,
}

fn snapshot_level_col_names(
    family: SnapshotSchemaFamily,
    level: usize,
) -> (String, String, String, String) {
    match family {
        SnapshotSchemaFamily::CanonicalEnglish => (
            format!("bid_px_{level}"),
            format!("bid_sz_{level}"),
            format!("ask_px_{level}"),
            format!("ask_sz_{level}"),
        ),
        SnapshotSchemaFamily::CnFutures => (
            format!("BidPrice{level}"),
            format!("BidVolume{level}"),
            format!("AskPrice{level}"),
            format!("AskVolume{level}"),
        ),
        SnapshotSchemaFamily::CnCbRqdatac => (
            format!("b{level}"),
            format!("b{level}_v"),
            format!("a{level}"),
            format!("a{level}_v"),
        ),
        SnapshotSchemaFamily::CnAshareWind => (
            format!("申买价{level}"),
            format!("申买量{level}"),
            format!("申卖价{level}"),
            format!("申卖量{level}"),
        ),
    }
}

fn detect_snapshot_family(table: &DataTable) -> Result<SnapshotSchemaFamily, LabError> {
    const FAMILIES: &[SnapshotSchemaFamily] = &[
        SnapshotSchemaFamily::CanonicalEnglish,
        SnapshotSchemaFamily::CnFutures,
        SnapshotSchemaFamily::CnCbRqdatac,
        SnapshotSchemaFamily::CnAshareWind,
    ];
    for &fam in FAMILIES {
        let (bp1, bs1, ap1, as1) = snapshot_level_col_names(fam, 1);
        if table.has_column(&bp1)
            && table.has_column(&bs1)
            && table.has_column(&ap1)
            && table.has_column(&as1)
        {
            return Ok(fam);
        }
    }
    Err(LabError::Internal(format!(
        "snapshot table missing required Level-1 bid/ask price+size columns. \
         Expected one of: \
         (1) canonical English: bid_px_1, bid_sz_1, ask_px_1, ask_sz_1; \
         (2) CN Futures: BidPrice1, BidVolume1, AskPrice1, AskVolume1; \
         (3) CN CB (rqdatac): b1, b1_v, a1, a1_v; \
         (4) CN A-share Wind L2: 申买价1, 申买量1, 申卖价1, 申卖量1. \
         Available columns: {:?}",
        table.column_names()
    )))
}

struct LevelCols {
    px_vals: Vec<f64>,
    px_valid: Vec<u8>,
    sz_vals: Vec<f64>,
    sz_valid: Vec<u8>,
}

fn build_snapshot_index(
    primary_source: &TableSource,
    cutoff_date: Date,
    target_symbols: Option<&HashSet<String>>,
    default_clock: Option<&SessionClock>,
) -> Result<IntradayMatchIndex, LabError> {
    let cutoff_naive = NaiveDate::try_from(cutoff_date)
        .map_err(|e| LabError::Internal(format!("intraday: invalid cutoff_date: {e}")))?;
    let cutoff_ymd = naive_date_to_ymd_i32(cutoff_naive);
    let table = load_source_with_cutoff(primary_source, cutoff_naive, default_clock, "snapshot")?;

    if table.num_cols() == 0 && table.num_rows() == 0 {
        if primary_source.source.as_batch().is_some() {
            return Err(LabError::Internal(
                "snapshot table has zero columns (missing symbol, timestamp, and bid/ask columns)"
                    .into(),
            ));
        }
        return Ok(IntradayMatchIndex::from_snapshot_sessions(
            cutoff_ymd,
            BTreeMap::new(),
        ));
    }

    let sym_col = resolve_symbol_col(&table, primary_source, "snapshot")?;
    let ts_col = resolve_timestamp_col(&table, primary_source, "snapshot")?;
    let family = detect_snapshot_family(&table)?;
    let is_wind = family == SnapshotSchemaFamily::CnAshareWind;
    let date_col_info = resolve_optional_date_col(&table, primary_source);
    let eff_clock = primary_source.session_clock.as_ref().or(default_clock);

    let ts_data = table.column(&ts_col).ok_or_else(|| {
        LabError::Internal(format!("snapshot: timestamp column {ts_col:?} missing"))
    })?;
    let parsed_ts = parse_timestamp_column(&ts_col, ts_data, "snapshot")?;

    let sym_arr = table
        .column(&sym_col)
        .ok_or_else(|| LabError::Internal(format!("snapshot: symbol column {sym_col:?} missing")))?
        .to_str_array();

    let date_vec_opt = date_col_info
        .as_ref()
        .and_then(|(dc, is_td)| table.column(dc).map(|c| (c.to_date32(), *is_td)));

    let mut bid_levels: Vec<LevelCols> = Vec::new();
    let mut ask_levels: Vec<LevelCols> = Vec::new();
    for lvl in 1..=MAX_SNAPSHOT_LEVELS {
        let (bp, bs, ap, asz) = snapshot_level_col_names(family, lvl);
        if table.has_column(&bp)
            && table.has_column(&bs)
            && let Some(sz_col) = table.column(&bs)
        {
            let (px_vals, px_valid) = extract_price_col(&table, &bp, is_wind);
            let (sz_vals, sz_valid) = sz_col.to_f64_with_valid();
            bid_levels.push(LevelCols {
                px_vals,
                px_valid,
                sz_vals,
                sz_valid,
            });
        }
        if table.has_column(&ap)
            && table.has_column(&asz)
            && let Some(sz_col) = table.column(&asz)
        {
            let (px_vals, px_valid) = extract_price_col(&table, &ap, is_wind);
            let (sz_vals, sz_valid) = sz_col.to_f64_with_valid();
            ask_levels.push(LevelCols {
                px_vals,
                px_valid,
                sz_vals,
                sz_valid,
            });
        }
    }

    let last_col = match family {
        SnapshotSchemaFamily::CanonicalEnglish => find_first_col(&table, &["last_px", "last"]),
        SnapshotSchemaFamily::CnFutures => find_first_col(&table, &["LastPrice", "last_px"]),
        SnapshotSchemaFamily::CnCbRqdatac => find_first_col(&table, &["last", "last_px"]),
        SnapshotSchemaFamily::CnAshareWind => find_first_col(&table, &["成交价", "last_px"]),
    };
    let last_data = last_col.as_deref().map(|c| {
        let wind_col = c == "成交价";
        extract_price_col(&table, c, wind_col)
    });

    let limit_up_col = find_first_col(&table, &["limit_up", "UpperLimitPrice", "涨停价"]);
    let limit_up_data = limit_up_col
        .as_deref()
        .map(|c| extract_price_col(&table, c, c == "涨停价"));

    let limit_dn_col = find_first_col(&table, &["limit_down", "LowerLimitPrice", "跌停价"]);
    let limit_dn_data = limit_dn_col
        .as_deref()
        .map(|c| extract_price_col(&table, c, c == "跌停价"));

    let n = table.num_rows();
    let mut buckets: BTreeMap<(i32, String), Vec<SnapshotBookEvent>> = BTreeMap::new();

    for (row, &ts_entry) in parsed_ts.iter().enumerate().take(n) {
        if sym_arr.is_null(row) {
            continue;
        }
        let sym = sym_arr.value(row).trim();
        if sym.is_empty() {
            continue;
        }
        if let Some(allowed) = target_symbols
            && !allowed.contains(sym)
        {
            continue;
        }

        let (date_col_day, is_explicit_td) = match &date_vec_opt {
            Some(((days, valid), is_td)) => {
                let d_opt = if valid.get(row).copied().unwrap_or(0) != 0 {
                    days.get(row).copied()
                } else {
                    None
                };
                (d_opt, *is_td)
            }
            None => (None, false),
        };

        let Some((ymd, sort_ts_us)) =
            resolve_row_session_date_and_ts(ts_entry, date_col_day, is_explicit_td, eff_clock)
        else {
            return Err(LabError::Internal(format!(
                "snapshot: unable to determine trading date for row {row} (provide a date column or datetime timestamp)"
            )));
        };

        // Strict PIT cutoff enforcement: zero post-cutoff events ever enter the index.
        if ymd > cutoff_ymd {
            continue;
        }

        let mut bids = Vec::with_capacity(bid_levels.len());
        for lvl in &bid_levels {
            if let (Some(px), Some(sz)) = (
                get_valid_f64(&lvl.px_vals, &lvl.px_valid, row),
                get_valid_f64(&lvl.sz_vals, &lvl.sz_valid, row),
            ) && px > 0.0
                && sz > 0.0
            {
                bids.push(PriceLevel { price: px, qty: sz });
            }
        }
        bids.sort_by(|a, b| b.price.total_cmp(&a.price));

        let mut asks = Vec::with_capacity(ask_levels.len());
        for lvl in &ask_levels {
            if let (Some(px), Some(sz)) = (
                get_valid_f64(&lvl.px_vals, &lvl.px_valid, row),
                get_valid_f64(&lvl.sz_vals, &lvl.sz_valid, row),
            ) && px > 0.0
                && sz > 0.0
            {
                asks.push(PriceLevel { price: px, qty: sz });
            }
        }
        asks.sort_by(|a, b| a.price.total_cmp(&b.price));

        let last_px = last_data
            .as_ref()
            .and_then(|(v, m)| get_valid_f64(v, m, row))
            .filter(|&p| p > 0.0);
        let limit_up = limit_up_data
            .as_ref()
            .and_then(|(v, m)| get_valid_f64(v, m, row))
            .filter(|&p| p > 0.0);
        let limit_down = limit_dn_data
            .as_ref()
            .and_then(|(v, m)| get_valid_f64(v, m, row))
            .filter(|&p| p > 0.0);

        buckets
            .entry((ymd, sym.to_string()))
            .or_default()
            .push(SnapshotBookEvent {
                timestamp_us: sort_ts_us,
                seq: row,
                bids,
                asks,
                last_px,
                limit_up,
                limit_down,
            });
    }

    for events in buckets.values_mut() {
        events.sort_by(|a, b| a.timestamp_us.cmp(&b.timestamp_us).then(a.seq.cmp(&b.seq)));
    }

    Ok(IntradayMatchIndex::from_snapshot_sessions(
        cutoff_ymd, buckets,
    ))
}

fn parse_mbo_event_type_str(raw: &str, default_if_wind_order: bool) -> Option<MboEventType> {
    let trimmed = raw.trim().trim_matches('\0');
    if trimmed.is_empty() {
        return if default_if_wind_order {
            Some(MboEventType::Add)
        } else {
            None
        };
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "add" | "a" | "new" | "insert" | "limit" => Some(MboEventType::Add),
        "cancel" | "c" | "del" | "delete" | "d" | "withdraw" => Some(MboEventType::Cancel),
        "trade" | "t" | "fill" | "exec" | "execute" | "f" | "match" => Some(MboEventType::Trade),
        "modify" | "m" | "replace" | "update" => Some(MboEventType::Modify),
        "0" | "1" | "u" if default_if_wind_order => Some(MboEventType::Add),
        _ => None,
    }
}

fn parse_trade_table_event_type_str(raw: &str) -> Option<MboEventType> {
    let trimmed = raw.trim().trim_matches('\0');
    if trimmed.is_empty() {
        return Some(MboEventType::Trade);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "c" | "cancel" | "del" | "delete" | "d" | "withdraw" => Some(MboEventType::Cancel),
        "0" | "f" | "trade" | "t" | "fill" | "exec" | "match" => Some(MboEventType::Trade),
        _ => None,
    }
}

fn parse_side_str(raw: &str) -> Result<Option<BookSide>, String> {
    let trimmed = raw.trim().trim_matches('\0');
    if trimmed.is_empty() {
        return Ok(None);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "buy" | "b" | "bid" | "1" | "66" => Ok(Some(BookSide::Buy)),
        "sell" | "s" | "ask" | "2" | "-1" | "65" | "83" => Ok(Some(BookSide::Sell)),
        "0" | "n" | "none" | "neutral" => Ok(None),
        other => Err(other.to_string()),
    }
}

fn ingest_unified_mbo_table(
    table: &DataTable,
    source: &TableSource,
    cutoff_ymd: i32,
    target_symbols: Option<&HashSet<String>>,
    default_clock: Option<&SessionClock>,
    buckets: &mut BTreeMap<(i32, String), Vec<MboEvent>>,
) -> Result<(), LabError> {
    let label = "lob(mbo)";
    let sym_col = resolve_symbol_col(table, source, label)?;
    let ts_col = resolve_timestamp_col(table, source, label)?;
    let ev_col = find_first_col(
        table,
        &["event_type", "type", "action", "委托类型", "成交代码"],
    )
    .ok_or_else(|| {
        LabError::Internal(format!(
            "{label}: missing event_type column (expected one of [\"event_type\", \"type\", \"action\", \"委托类型\", \"成交代码\"]; available: {:?})",
            table.column_names()
        ))
    })?;
    let side_col = find_first_col(
        table,
        &["side", "direction", "bs_flag", "委托代码", "BS标志", "买卖方向"],
    )
    .ok_or_else(|| {
        LabError::Internal(format!(
            "{label}: missing side column (expected one of [\"side\", \"direction\", \"bs_flag\", \"委托代码\", \"BS标志\", \"买卖方向\"]; available: {:?})",
            table.column_names()
        ))
    })?;
    let price_col = find_first_col(table, &["price", "px", "委托价格", "成交价格"]).ok_or_else(
        || {
            LabError::Internal(format!(
                "{label}: missing price column (expected one of [\"price\", \"px\", \"委托价格\", \"成交价格\"]; available: {:?})",
                table.column_names()
            ))
        },
    )?;
    let qty_col = find_first_col(
        table,
        &["qty", "size", "volume", "quantity", "委托数量", "成交数量"],
    )
    .ok_or_else(|| {
        LabError::Internal(format!(
            "{label}: missing qty column (expected one of [\"qty\", \"size\", \"volume\", \"quantity\", \"委托数量\", \"成交数量\"]; available: {:?})",
            table.column_names()
        ))
    })?;
    let oid_col = find_first_col(table, &["order_id", "交易所委托号", "委托编号", "id"])
        .ok_or_else(|| {
            LabError::Internal(format!(
                "{label}: missing order_id column (expected one of [\"order_id\", \"交易所委托号\", \"委托编号\", \"id\"]; available: {:?})",
                table.column_names()
            ))
        })?;

    let bid_oid_col = find_first_col(table, &["bid_order_id", "buy_order_id", "叫买序号"]);
    let ask_oid_col = find_first_col(table, &["ask_order_id", "sell_order_id", "叫卖序号"]);
    let date_col_info = resolve_optional_date_col(table, source);
    let eff_clock = source.session_clock.as_ref().or(default_clock);

    let ts_data = table.column(&ts_col).ok_or_else(|| {
        LabError::Internal(format!("{label}: timestamp column {ts_col:?} missing"))
    })?;
    let parsed_ts = parse_timestamp_column(&ts_col, ts_data, label)?;

    let sym_arr = table
        .column(&sym_col)
        .ok_or_else(|| LabError::Internal(format!("{label}: symbol column {sym_col:?} missing")))?
        .to_str_array();
    let ev_arr = table
        .column(&ev_col)
        .ok_or_else(|| {
            LabError::Internal(format!("{label}: event_type column {ev_col:?} missing"))
        })?
        .to_str_array();
    let side_arr = table
        .column(&side_col)
        .ok_or_else(|| LabError::Internal(format!("{label}: side column {side_col:?} missing")))?
        .to_str_array();

    let is_wind_px = matches!(price_col.as_str(), "委托价格" | "成交价格");
    let (px_vals, px_valid) = extract_price_col(table, &price_col, is_wind_px);
    let (qty_vals, qty_valid) = table
        .column(&qty_col)
        .ok_or_else(|| LabError::Internal(format!("{label}: qty column {qty_col:?} missing")))?
        .to_f64_with_valid();
    let oid_vals = table
        .column(&oid_col)
        .map(extract_u64_col)
        .unwrap_or_default();
    let bid_oid_vals = bid_oid_col
        .as_deref()
        .and_then(|c| table.column(c))
        .map(extract_u64_col);
    let ask_oid_vals = ask_oid_col
        .as_deref()
        .and_then(|c| table.column(c))
        .map(extract_u64_col);
    let date_vec_opt = date_col_info
        .as_ref()
        .and_then(|(dc, is_td)| table.column(dc).map(|c| (c.to_date32(), *is_td)));

    let is_wind_order_ev = ev_col == "委托类型";
    let n = table.num_rows();
    for (row, &ts_entry) in parsed_ts.iter().enumerate().take(n) {
        if sym_arr.is_null(row) {
            continue;
        }
        let sym = sym_arr.value(row).trim();
        if sym.is_empty() {
            continue;
        }
        if let Some(allowed) = target_symbols
            && !allowed.contains(sym)
        {
            continue;
        }

        let (date_col_day, is_explicit_td) = match &date_vec_opt {
            Some(((days, valid), is_td)) => {
                let d_opt = if valid.get(row).copied().unwrap_or(0) != 0 {
                    days.get(row).copied()
                } else {
                    None
                };
                (d_opt, *is_td)
            }
            None => (None, false),
        };
        let Some((ymd, sort_ts_us)) =
            resolve_row_session_date_and_ts(ts_entry, date_col_day, is_explicit_td, eff_clock)
        else {
            return Err(LabError::Internal(format!(
                "{label}: unable to determine trading date for row {row}"
            )));
        };
        if ymd > cutoff_ymd {
            continue;
        }

        let ev_raw = if ev_arr.is_null(row) {
            ""
        } else {
            ev_arr.value(row)
        };
        let event_type = parse_mbo_event_type_str(ev_raw, is_wind_order_ev).ok_or_else(|| {
            LabError::Internal(format!(
                "{label}: unsupported event_type {ev_raw:?} at row {row} (expected add/cancel/trade/modify)"
            ))
        })?;

        let side_raw = if side_arr.is_null(row) {
            ""
        } else {
            side_arr.value(row)
        };
        let side = parse_side_str(side_raw).map_err(|bad| {
            LabError::Internal(format!(
                "{label}: unsupported side {bad:?} at row {row} (expected buy/sell/b/s/bid/ask/1/2)"
            ))
        })?;
        if event_type == MboEventType::Add && side.is_none() {
            return Err(LabError::Internal(format!(
                "{label}: Add event at row {row} requires valid side (got {side_raw:?})"
            )));
        }

        let price = get_valid_f64(&px_vals, &px_valid, row).unwrap_or(0.0);
        let qty = get_valid_f64(&qty_vals, &qty_valid, row).unwrap_or(0.0);
        if qty <= 0.0 && event_type != MboEventType::Cancel {
            continue;
        }
        let order_id = oid_vals.get(row).copied().unwrap_or(0);
        let bid_order_id = bid_oid_vals
            .as_ref()
            .and_then(|v| v.get(row).copied())
            .unwrap_or(0);
        let ask_order_id = ask_oid_vals
            .as_ref()
            .and_then(|v| v.get(row).copied())
            .unwrap_or(0);

        buckets
            .entry((ymd, sym.to_string()))
            .or_default()
            .push(MboEvent {
                timestamp_us: sort_ts_us,
                source_rank: 0,
                seq: row,
                event_type,
                side,
                price,
                qty,
                order_id,
                bid_order_id,
                ask_order_id,
            });
    }
    Ok(())
}

fn ingest_paired_orders_table(
    table: &DataTable,
    source: &TableSource,
    cutoff_ymd: i32,
    target_symbols: Option<&HashSet<String>>,
    default_clock: Option<&SessionClock>,
    buckets: &mut BTreeMap<(i32, String), Vec<MboEvent>>,
) -> Result<(), LabError> {
    let label = "lob(orders)";
    let sym_col = resolve_symbol_col(table, source, label)?;
    let ts_col = resolve_timestamp_col(table, source, label)?;
    let side_col = find_first_col(
        table,
        &["side", "direction", "委托代码", "买卖方向", "bs_flag"],
    )
    .ok_or_else(|| {
        LabError::Internal(format!(
            "{label}: missing side column (expected one of [\"side\", \"direction\", \"委托代码\", \"买卖方向\"]; available: {:?})",
            table.column_names()
        ))
    })?;
    let price_col = find_first_col(table, &["price", "px", "委托价格"]).ok_or_else(|| {
        LabError::Internal(format!(
            "{label}: missing price column (expected one of [\"price\", \"px\", \"委托价格\"]; available: {:?})",
            table.column_names()
        ))
    })?;
    let qty_col = find_first_col(table, &["qty", "size", "volume", "quantity", "委托数量"])
        .ok_or_else(|| {
            LabError::Internal(format!(
                "{label}: missing qty column (expected one of [\"qty\", \"size\", \"volume\", \"委托数量\"]; available: {:?})",
                table.column_names()
            ))
        })?;
    // Prefer `交易所委托号` over `委托编号` so order IDs match `l2_trade`'s `叫买序号`/`叫卖序号`.
    let oid_col = find_first_col(table, &["order_id", "交易所委托号", "委托编号", "id"])
        .ok_or_else(|| {
            LabError::Internal(format!(
                "{label}: missing order_id column (expected one of [\"order_id\", \"交易所委托号\", \"委托编号\", \"id\"]; available: {:?})",
                table.column_names()
            ))
        })?;
    let ev_col = find_first_col(table, &["event_type", "type", "action", "委托类型"]);
    let date_col_info = resolve_optional_date_col(table, source);
    let eff_clock = source.session_clock.as_ref().or(default_clock);

    let ts_data = table.column(&ts_col).ok_or_else(|| {
        LabError::Internal(format!("{label}: timestamp column {ts_col:?} missing"))
    })?;
    let parsed_ts = parse_timestamp_column(&ts_col, ts_data, label)?;

    let sym_arr = table
        .column(&sym_col)
        .ok_or_else(|| LabError::Internal(format!("{label}: symbol column {sym_col:?} missing")))?
        .to_str_array();
    let side_arr = table
        .column(&side_col)
        .ok_or_else(|| LabError::Internal(format!("{label}: side column {side_col:?} missing")))?
        .to_str_array();
    let ev_arr_opt = ev_col
        .as_deref()
        .and_then(|c| table.column(c))
        .map(ColumnData::to_str_array);

    let is_wind_px = price_col == "委托价格";
    let (px_vals, px_valid) = extract_price_col(table, &price_col, is_wind_px);
    let (qty_vals, qty_valid) = table
        .column(&qty_col)
        .ok_or_else(|| LabError::Internal(format!("{label}: qty column {qty_col:?} missing")))?
        .to_f64_with_valid();
    let oid_vals = table
        .column(&oid_col)
        .map(extract_u64_col)
        .unwrap_or_default();
    let date_vec_opt = date_col_info
        .as_ref()
        .and_then(|(dc, is_td)| table.column(dc).map(|c| (c.to_date32(), *is_td)));

    let n = table.num_rows();
    for (row, &ts_entry) in parsed_ts.iter().enumerate().take(n) {
        if sym_arr.is_null(row) {
            continue;
        }
        let sym = sym_arr.value(row).trim();
        if sym.is_empty() {
            continue;
        }
        if let Some(allowed) = target_symbols
            && !allowed.contains(sym)
        {
            continue;
        }
        let (date_col_day, is_explicit_td) = match &date_vec_opt {
            Some(((days, valid), is_td)) => {
                let d_opt = if valid.get(row).copied().unwrap_or(0) != 0 {
                    days.get(row).copied()
                } else {
                    None
                };
                (d_opt, *is_td)
            }
            None => (None, false),
        };
        let Some((ymd, sort_ts_us)) =
            resolve_row_session_date_and_ts(ts_entry, date_col_day, is_explicit_td, eff_clock)
        else {
            return Err(LabError::Internal(format!(
                "{label}: unable to determine trading date for row {row}"
            )));
        };
        if ymd > cutoff_ymd {
            continue;
        }

        let event_type = match &ev_arr_opt {
            Some(arr) => {
                let raw = if arr.is_null(row) { "" } else { arr.value(row) };
                parse_mbo_event_type_str(raw, true).ok_or_else(|| {
                    LabError::Internal(format!(
                        "{label}: unsupported order event_type {raw:?} at row {row}"
                    ))
                })?
            }
            None => MboEventType::Add,
        };

        let side_raw = if side_arr.is_null(row) {
            ""
        } else {
            side_arr.value(row)
        };
        let side = parse_side_str(side_raw).map_err(|bad| {
            LabError::Internal(format!("{label}: unsupported side {bad:?} at row {row}"))
        })?;
        if event_type == MboEventType::Add && side.is_none() {
            continue;
        }

        let price = get_valid_f64(&px_vals, &px_valid, row).unwrap_or(0.0);
        let qty = get_valid_f64(&qty_vals, &qty_valid, row).unwrap_or(0.0);
        if qty <= 0.0 && event_type != MboEventType::Cancel {
            continue;
        }
        let order_id = oid_vals.get(row).copied().unwrap_or(0);

        buckets
            .entry((ymd, sym.to_string()))
            .or_default()
            .push(MboEvent {
                timestamp_us: sort_ts_us,
                source_rank: 0,
                seq: row,
                event_type,
                side,
                price,
                qty,
                order_id,
                bid_order_id: 0,
                ask_order_id: 0,
            });
    }
    Ok(())
}

fn ingest_paired_trades_table(
    table: &DataTable,
    source: &TableSource,
    cutoff_ymd: i32,
    target_symbols: Option<&HashSet<String>>,
    default_clock: Option<&SessionClock>,
    buckets: &mut BTreeMap<(i32, String), Vec<MboEvent>>,
) -> Result<(), LabError> {
    let label = "lob(trades)";
    let sym_col = resolve_symbol_col(table, source, label)?;
    let ts_col = resolve_timestamp_col(table, source, label)?;
    let price_col = find_first_col(table, &["price", "px", "成交价格"]).ok_or_else(|| {
        LabError::Internal(format!(
            "{label}: missing price column (expected one of [\"price\", \"px\", \"成交价格\"]; available: {:?})",
            table.column_names()
        ))
    })?;
    let qty_col = find_first_col(table, &["qty", "size", "volume", "quantity", "成交数量"])
        .ok_or_else(|| {
            LabError::Internal(format!(
                "{label}: missing qty column (expected one of [\"qty\", \"size\", \"volume\", \"成交数量\"]; available: {:?})",
                table.column_names()
            ))
        })?;
    let ev_col = find_first_col(table, &["event_type", "type", "action", "成交代码"]);
    let side_col = find_first_col(table, &["side", "direction", "bs_flag", "BS标志"]);
    let bid_oid_col = find_first_col(table, &["bid_order_id", "buy_order_id", "叫买序号"]);
    let ask_oid_col = find_first_col(table, &["ask_order_id", "sell_order_id", "叫卖序号"]);
    let oid_col = find_first_col(table, &["order_id", "成交编号", "id"]);
    let date_col_info = resolve_optional_date_col(table, source);
    let eff_clock = source.session_clock.as_ref().or(default_clock);

    let ts_data = table.column(&ts_col).ok_or_else(|| {
        LabError::Internal(format!("{label}: timestamp column {ts_col:?} missing"))
    })?;
    let parsed_ts = parse_timestamp_column(&ts_col, ts_data, label)?;

    let sym_arr = table
        .column(&sym_col)
        .ok_or_else(|| LabError::Internal(format!("{label}: symbol column {sym_col:?} missing")))?
        .to_str_array();
    let ev_arr_opt = ev_col
        .as_deref()
        .and_then(|c| table.column(c))
        .map(ColumnData::to_str_array);
    let side_arr_opt = side_col
        .as_deref()
        .and_then(|c| table.column(c))
        .map(ColumnData::to_str_array);

    let is_wind_px = price_col == "成交价格";
    let (px_vals, px_valid) = extract_price_col(table, &price_col, is_wind_px);
    let (qty_vals, qty_valid) = table
        .column(&qty_col)
        .ok_or_else(|| LabError::Internal(format!("{label}: qty column {qty_col:?} missing")))?
        .to_f64_with_valid();
    let bid_oid_vals = bid_oid_col
        .as_deref()
        .and_then(|c| table.column(c))
        .map(extract_u64_col);
    let ask_oid_vals = ask_oid_col
        .as_deref()
        .and_then(|c| table.column(c))
        .map(extract_u64_col);
    let oid_vals = oid_col
        .as_deref()
        .and_then(|c| table.column(c))
        .map(extract_u64_col);
    let date_vec_opt = date_col_info
        .as_ref()
        .and_then(|(dc, is_td)| table.column(dc).map(|c| (c.to_date32(), *is_td)));

    let n = table.num_rows();
    for (row, &ts_entry) in parsed_ts.iter().enumerate().take(n) {
        if sym_arr.is_null(row) {
            continue;
        }
        let sym = sym_arr.value(row).trim();
        if sym.is_empty() {
            continue;
        }
        if let Some(allowed) = target_symbols
            && !allowed.contains(sym)
        {
            continue;
        }
        let (date_col_day, is_explicit_td) = match &date_vec_opt {
            Some(((days, valid), is_td)) => {
                let d_opt = if valid.get(row).copied().unwrap_or(0) != 0 {
                    days.get(row).copied()
                } else {
                    None
                };
                (d_opt, *is_td)
            }
            None => (None, false),
        };
        let Some((ymd, sort_ts_us)) =
            resolve_row_session_date_and_ts(ts_entry, date_col_day, is_explicit_td, eff_clock)
        else {
            return Err(LabError::Internal(format!(
                "{label}: unable to determine trading date for row {row}"
            )));
        };
        if ymd > cutoff_ymd {
            continue;
        }

        let event_type = match &ev_arr_opt {
            Some(arr) => {
                let raw = if arr.is_null(row) { "" } else { arr.value(row) };
                parse_trade_table_event_type_str(raw).ok_or_else(|| {
                    LabError::Internal(format!(
                        "{label}: unsupported trade event_type {raw:?} at row {row}"
                    ))
                })?
            }
            None => MboEventType::Trade,
        };

        let mut side = match &side_arr_opt {
            Some(arr) => {
                let raw = if arr.is_null(row) { "" } else { arr.value(row) };
                parse_side_str(raw).map_err(|bad| {
                    LabError::Internal(format!("{label}: unsupported side {bad:?} at row {row}"))
                })?
            }
            None => None,
        };

        let bid_order_id = bid_oid_vals
            .as_ref()
            .and_then(|v| v.get(row).copied())
            .unwrap_or(0);
        let ask_order_id = ask_oid_vals
            .as_ref()
            .and_then(|v| v.get(row).copied())
            .unwrap_or(0);
        let mut order_id = oid_vals
            .as_ref()
            .and_then(|v| v.get(row).copied())
            .unwrap_or(0);

        // In Wind SZSE `l2_trade`, cancel records carry `成交代码 == 'C'` and identify the
        // cancelled resting order via `叫买序号` (bid) or `叫卖序号` (ask).
        if event_type == MboEventType::Cancel {
            if bid_order_id != 0 {
                order_id = bid_order_id;
                if side.is_none() {
                    side = Some(BookSide::Buy);
                }
            } else if ask_order_id != 0 {
                order_id = ask_order_id;
                if side.is_none() {
                    side = Some(BookSide::Sell);
                }
            }
        }

        let price = get_valid_f64(&px_vals, &px_valid, row).unwrap_or(0.0);
        let qty = get_valid_f64(&qty_vals, &qty_valid, row).unwrap_or(0.0);
        if qty <= 0.0 && event_type != MboEventType::Cancel {
            continue;
        }

        buckets
            .entry((ymd, sym.to_string()))
            .or_default()
            .push(MboEvent {
                timestamp_us: sort_ts_us,
                source_rank: 1,
                seq: row,
                event_type,
                side,
                price,
                qty,
                order_id,
                bid_order_id,
                ask_order_id,
            });
    }
    Ok(())
}

fn build_lob_index(
    primary_source: &TableSource,
    trades_source: Option<&TableSource>,
    cutoff_date: Date,
    target_symbols: Option<&HashSet<String>>,
    default_clock: Option<&SessionClock>,
) -> Result<IntradayMatchIndex, LabError> {
    let cutoff_naive = NaiveDate::try_from(cutoff_date)
        .map_err(|e| LabError::Internal(format!("intraday: invalid cutoff_date: {e}")))?;
    let cutoff_ymd = naive_date_to_ymd_i32(cutoff_naive);
    let mut buckets: BTreeMap<(i32, String), Vec<MboEvent>> = BTreeMap::new();

    match trades_source {
        None => {
            let table =
                load_source_with_cutoff(primary_source, cutoff_naive, default_clock, "lob(mbo)")?;
            if table.num_cols() == 0 && table.num_rows() == 0 {
                if primary_source.source.as_batch().is_some() {
                    return Err(LabError::Internal(
                        "lob(mbo): table has zero columns (missing MBO schema)".into(),
                    ));
                }
            } else {
                ingest_unified_mbo_table(
                    &table,
                    primary_source,
                    cutoff_ymd,
                    target_symbols,
                    default_clock,
                    &mut buckets,
                )?;
            }
        }
        Some(trades_src) => {
            let orders_tbl = load_source_with_cutoff(
                primary_source,
                cutoff_naive,
                default_clock,
                "lob(orders)",
            )?;
            if orders_tbl.num_cols() == 0 && orders_tbl.num_rows() == 0 {
                if primary_source.source.as_batch().is_some() {
                    return Err(LabError::Internal(
                        "lob(orders): table has zero columns (missing order schema)".into(),
                    ));
                }
            } else {
                ingest_paired_orders_table(
                    &orders_tbl,
                    primary_source,
                    cutoff_ymd,
                    target_symbols,
                    default_clock,
                    &mut buckets,
                )?;
            }

            let trades_tbl =
                load_source_with_cutoff(trades_src, cutoff_naive, default_clock, "lob(trades)")?;
            if trades_tbl.num_cols() == 0 && trades_tbl.num_rows() == 0 {
                if trades_src.source.as_batch().is_some() {
                    return Err(LabError::Internal(
                        "lob(trades): table has zero columns (missing trade schema)".into(),
                    ));
                }
            } else {
                ingest_paired_trades_table(
                    &trades_tbl,
                    trades_src,
                    cutoff_ymd,
                    target_symbols,
                    default_clock,
                    &mut buckets,
                )?;
            }
        }
    }

    for events in buckets.values_mut() {
        events.sort_by(|a, b| {
            a.timestamp_us
                .cmp(&b.timestamp_us)
                .then(a.source_rank.cmp(&b.source_rank))
                .then(a.seq.cmp(&b.seq))
        });
    }

    Ok(IntradayMatchIndex::from_mbo_sessions(cutoff_ymd, buckets))
}

/// Load, strictly validate, and PIT-prune (`<= cutoff_date`) an intraday matching index
/// from a `TableSource` (and optional paired `trades_source` in LOB mode).
pub fn load_intraday_match_index(
    mode: IntradayMatchMode,
    primary_source: &TableSource,
    trades_source: Option<&TableSource>,
    cutoff_date: Date,
    target_symbols: Option<&HashSet<String>>,
    default_clock: Option<SessionClock>,
) -> Result<IntradayMatchIndex, LabError> {
    match mode {
        IntradayMatchMode::Snapshot => build_snapshot_index(
            primary_source,
            cutoff_date,
            target_symbols,
            default_clock.as_ref(),
        ),
        IntradayMatchMode::Lob => build_lob_index(
            primary_source,
            trades_source,
            cutoff_date,
            target_symbols,
            default_clock.as_ref(),
        ),
    }
}

// ---------------------------------------------------------------------------
// L3 Error-Mapping Wrappers Delegating to Core `alfars_executor::intraday`
// ---------------------------------------------------------------------------

fn map_intraday_exec_error(err: ExecError, exec_date: Option<Date>, cutoff_ymd: i32) -> LabError {
    match err {
        ExecError::CutoffViolation => {
            let detail = match exec_date.and_then(try_date_to_ymd_i32) {
                Some(exec_ymd) => {
                    format!("intraday execution date {exec_ymd} exceeds index cutoff {cutoff_ymd}")
                }
                None => format!("intraday execution date exceeds index cutoff {cutoff_ymd}"),
            };
            LabError::Lookahead { detail }
        }
        other => LabError::Internal(other.to_string()),
    }
}

/// Execute a single day's rebalance against an immutable, cutoff-pruned [`IntradayMatchIndex`].
pub fn execute_intraday_rebalance_step(
    index: &IntradayMatchIndex,
    req: IntradayDayExecutionRequest<'_>,
) -> Result<IntradayDayExecutionResult, LabError> {
    let exec_date = req.exec_date;
    alfars_executor::execute_intraday_rebalance_step(index, req)
        .map_err(|e| map_intraday_exec_error(e, Some(exec_date), index.cutoff_ymd()))
}

/// Execute a single day's rebalance with full AF-114 / AF-119 / AF-130 / AF-134 options.
pub fn execute_intraday_rebalance_step_with_options(
    index: &IntradayMatchIndex,
    req: IntradayDayExecutionRequest<'_>,
    opts: IntradayStepOptions<'_>,
) -> Result<IntradayDayExecutionResult, LabError> {
    let exec_date = req.exec_date;
    alfars_executor::execute_intraday_rebalance_step_with_options(index, req, opts)
        .map_err(|e| map_intraday_exec_error(e, Some(exec_date), index.cutoff_ymd()))
}

/// Multi-day intraday replay engine delegating strictly to L2 `alfars_executor::run_intraday_replay`.
pub fn run_intraday_replay(
    index: &IntradayMatchIndex,
    cfg: &IntradayReplayConfig<'_>,
) -> Result<IntradayReplayResult, LabError> {
    alfars_executor::run_intraday_replay(index, cfg)
        .map_err(|e| map_intraday_exec_error(e, None, index.cutoff_ymd()))
}
