//! Intraday L1/L2 snapshot and L2/L3 MBO (LOB) queue-replay matching engine
//! for `run_pseudo_prod(matching='snapshot'|'lob')` (`AF-108`).
//!
//! Pure Rust, zero `unsafe`, zero panics/unwraps, strictly PIT-pruned (`<= cutoff_date`)
//! with cross-midnight `SessionClock` support and fail-closed schema validation.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use arrow::array::Array;
use chrono::{Datelike, NaiveDate};
use serde::{Deserialize, Serialize};

use alfars_core::time::Date;
use alfars_data::panel::dataspec::spec::{SessionClock, TableSource};
use alfars_data::panel::dataspec::table::{
    ColumnData, ColumnKind, DataTable, epoch_days_to_naive_date, naive_date_to_epoch_days,
    parse_date_str,
};
use alfars_data::storage::io::load_table_raw;
use alfars_executor::{LotRoundingPolicy, compute_fill_cost};

use crate::error::LabError;

const EPS: f64 = 1e-12;
const PRICE_TOL: f64 = 1e-9;
const MAX_SNAPSHOT_LEVELS: usize = 10;
const MAX_VWAP_SLICES: usize = 8;
const WIND_INT_PRICE_SCALE: f64 = 1e-4;
const PRICE_TICK_SCALE: f64 = 10_000.0;
const OUR_ORDER_ID: u64 = u64::MAX;

/// Intraday execution matching mode (`AF-108`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntradayMatchMode {
    /// Multi-level L1/L2 depth-book snapshot sweep matching.
    Snapshot,
    /// Full L2/L3 Market-By-Order (MBO) deterministic price-time FIFO queue replay.
    Lob,
}

/// Realized intraday execution attribution aggregated over orders & sessions (`AF-108`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IntradayExecutionAttribution {
    pub total_intended_notional: f64,
    pub total_filled_notional: f64,
    pub fill_rate: f64,
    pub unfilled_ratio: f64,
    pub spread_cost_bps: f64,
    pub market_impact_bps: f64,
    pub total_slippage_bps: f64,
    pub total_orders: usize,
    pub filled_orders: usize,
    pub partial_fill_orders: usize,
    pub unfilled_orders: usize,
    pub matched_sessions: usize,
}

/// Single price-quantity level on an order book snapshot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PriceLevel {
    pub price: f64,
    pub qty: f64,
}

/// Canonical L1/L2 depth snapshot event within a trading session.
#[derive(Debug, Clone)]
pub struct SnapshotBookEvent {
    pub timestamp_us: i64,
    pub seq: usize,
    pub bids: Vec<PriceLevel>,
    pub asks: Vec<PriceLevel>,
    pub last_px: Option<f64>,
    pub limit_up: Option<f64>,
    pub limit_down: Option<f64>,
}

/// Order side in MBO / LOB replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BookSide {
    Buy,
    Sell,
}

/// Normalized MBO event kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MboEventType {
    Add,
    Cancel,
    Trade,
    Modify,
}

/// Canonical L2/L3 Market-By-Order event within a trading session.
#[derive(Debug, Clone)]
pub struct MboEvent {
    pub timestamp_us: i64,
    pub source_rank: u8,
    pub seq: usize,
    pub event_type: MboEventType,
    pub side: Option<BookSide>,
    pub price: f64,
    pub qty: f64,
    pub order_id: u64,
    pub bid_order_id: u64,
    pub ask_order_id: u64,
}

#[derive(Debug, Clone)]
enum MatchIndexPayload {
    Snapshot(BTreeMap<(i32, String), Vec<SnapshotBookEvent>>),
    Lob(BTreeMap<(i32, String), Vec<MboEvent>>),
}

/// Immutable, cutoff-pruned intraday matching index keyed by `(trade_date_ymd, symbol)`.
#[derive(Debug, Clone)]
pub struct IntradayMatchIndex {
    cutoff_ymd: i32,
    payload: MatchIndexPayload,
}

impl IntradayMatchIndex {
    pub fn mode(&self) -> IntradayMatchMode {
        match &self.payload {
            MatchIndexPayload::Snapshot(_) => IntradayMatchMode::Snapshot,
            MatchIndexPayload::Lob(_) => IntradayMatchMode::Lob,
        }
    }

    pub fn cutoff_ymd(&self) -> i32 {
        self.cutoff_ymd
    }

    pub fn session_count(&self) -> usize {
        match &self.payload {
            MatchIndexPayload::Snapshot(m) => m.len(),
            MatchIndexPayload::Lob(m) => m.len(),
        }
    }

    pub fn event_count(&self) -> usize {
        match &self.payload {
            MatchIndexPayload::Snapshot(m) => m.values().map(Vec::len).sum(),
            MatchIndexPayload::Lob(m) => m.values().map(Vec::len).sum(),
        }
    }

    pub fn has_session(&self, date: Date, symbol: &str) -> bool {
        let Some(ymd) = try_date_to_ymd_i32(date) else {
            return false;
        };
        let key = (ymd, symbol.to_string());
        match &self.payload {
            MatchIndexPayload::Snapshot(m) => m.contains_key(&key),
            MatchIndexPayload::Lob(m) => m.contains_key(&key),
        }
    }

    pub fn snapshot_events(&self, date: Date, symbol: &str) -> Option<&[SnapshotBookEvent]> {
        let key = (try_date_to_ymd_i32(date)?, symbol.to_string());
        match &self.payload {
            MatchIndexPayload::Snapshot(m) => m.get(&key).map(Vec::as_slice),
            MatchIndexPayload::Lob(_) => None,
        }
    }

    pub fn mbo_events(&self, date: Date, symbol: &str) -> Option<&[MboEvent]> {
        let key = (try_date_to_ymd_i32(date)?, symbol.to_string());
        match &self.payload {
            MatchIndexPayload::Lob(m) => m.get(&key).map(Vec::as_slice),
            MatchIndexPayload::Snapshot(_) => None,
        }
    }
}

/// Single-day intraday rebalance execution request passed from `run_pseudo_prod`.
pub struct IntradayDayExecutionRequest<'a> {
    pub exec_date: Date,
    pub symbols: &'a [String],
    pub shares: &'a mut [f64],
    pub cash: f64,
    pub target_vals: &'a [f64],
    pub fallback_exec_px: &'a [f64],
    pub can_buy: &'a [bool],
    pub can_sell: &'a [bool],
    pub buy_fee_rate: f64,
    pub sell_fee_rate: f64,
    pub lot_size: Option<f64>,
    pub lot_rounding: LotRoundingPolicy,
    pub sell_before_buy: bool,
    pub max_vals: Option<&'a [f64]>,
    pub exec_field: &'a str,
}

/// Single-day intraday rebalance settlement & attribution result.
#[derive(Debug, Clone)]
pub struct IntradayDayExecutionResult {
    pub new_cash: f64,
    pub total_traded_notional: f64,
    pub attribution: IntradayExecutionAttribution,
}

/// Extended per-day intraday execution options for AF-114 (signed long/short),
/// AF-119 (contract multipliers), AF-130 (dominant-contract routing & roll-day
/// two-leg execution), and AF-134 (brokerage-only minimum commission floor).
pub struct IntradayStepOptions<'a> {
    /// AF-114: Enable signed long/short intraday settlement (default `false`).
    pub allow_short: bool,
    /// AF-119: Optional per-asset contract multipliers (length `N`, finite `> 0.0`).
    pub contract_multipliers: Option<&'a [f64]>,
    /// AF-134: Per-fill brokerage-only minimum commission floor in account currency (default `0.0`).
    pub min_commission: f64,
    /// AF-134: Optional explicit buy-side brokerage commission rate (defaults to `req.buy_fee_rate`).
    pub buy_commission_rate: Option<f64>,
    /// AF-134: Optional explicit sell-side brokerage commission rate (defaults to `req.sell_fee_rate`).
    pub sell_commission_rate: Option<f64>,
    /// AF-134: Non-brokerage buy-side rate (statutory + extra; defaults to `0.0`).
    pub buy_extra_rate: f64,
    /// AF-134: Non-brokerage sell-side rate (stamp duty + statutory + extra; defaults to `0.0`).
    pub sell_extra_rate: f64,
    /// AF-130: Optional per-asset active routing contract symbols for this day (length `N`).
    pub routing_symbols: Option<&'a [Option<String>]>,
    /// AF-130: Optional mutable per-asset held contract tracker carried across trading days (length `N`).
    pub held_contract: Option<&'a mut [Option<String>]>,
}

impl Default for IntradayStepOptions<'_> {
    fn default() -> Self {
        Self {
            allow_short: false,
            contract_multipliers: None,
            min_commission: 0.0,
            buy_commission_rate: None,
            sell_commission_rate: None,
            buy_extra_rate: 0.0,
            sell_extra_rate: 0.0,
            routing_symbols: None,
            held_contract: None,
        }
    }
}

/// Multi-day intraday replay configuration supporting AF-114 (signed long/short +
/// equity floor), AF-119 (contract multipliers), AF-130 (`T * N` `routing_symbols`
/// + `held_contract` two-leg rolls), and AF-134 (`min_commission` + split rates).
pub struct IntradayReplayConfig<'a> {
    pub dates: &'a [Date],
    pub symbols: &'a [String],
    /// Row-major `T * N` daily close prices for EOD MTM.
    pub close: &'a [f64],
    /// Row-major `T * N` fallback reference prices when a session has no intraday book.
    pub fallback_exec_px: &'a [f64],
    /// Row-major `T * N` buy-tradability mask.
    pub can_buy: &'a [bool],
    /// Row-major `T * N` sell-tradability mask.
    pub can_sell: &'a [bool],
    /// Row-major `T * N` target weights (signed when `allow_short == true`).
    pub target_weights: &'a [f64],
    pub booksize: f64,
    pub warmup_days: usize,
    pub allow_short: bool,
    pub contract_multipliers: Option<&'a [f64]>,
    /// Optional row-major `T * N` active contract routing symbols (`AF-130`).
    pub routing_symbols: Option<&'a [Option<String>]>,
    /// Per-day (`T`) buy-side brokerage commission rates.
    pub buy_commission_rates: &'a [f64],
    /// Per-day (`T`) sell-side brokerage commission rates.
    pub sell_commission_rates: &'a [f64],
    /// Per-day (`T`) buy-side statutory/extra rates (exempt from `min_commission`).
    pub buy_extra_rates: &'a [f64],
    /// Per-day (`T`) sell-side statutory/extra rates (stamp duty + statutory; exempt from `min_commission`).
    pub sell_extra_rates: &'a [f64],
    pub min_commission: f64,
    pub lot_size: Option<f64>,
    pub lot_rounding: LotRoundingPolicy,
    pub sell_before_buy: bool,
    pub exec_field: &'a str,
    pub min_trade_delta: f64,
    pub skip_rebalance: Option<&'a [bool]>,
}

/// Multi-day intraday replay output with signed realized weights and held-contract state.
#[derive(Debug, Clone)]
pub struct IntradayReplayResult {
    pub nav: Vec<f64>,
    pub returns: Vec<f64>,
    pub pnl: Vec<f64>,
    pub turnover: Vec<f64>,
    pub cash_ratio: Vec<f64>,
    pub n_holdings: Vec<usize>,
    /// Row-major `T * N` EOD realized weights (`shares[i] * close[i] * mult[i] / equity`).
    pub realized_weights: Vec<f64>,
    /// Final per-asset held contract symbols (`AF-130`).
    pub held_contract: Vec<Option<String>>,
    pub attribution: IntradayExecutionAttribution,
}

/// Aggregate a single-day attribution record into a running multi-day accumulator.
pub fn merge_attribution(
    acc: &mut IntradayExecutionAttribution,
    day: &IntradayExecutionAttribution,
) {
    let day_filled = day.total_filled_notional.max(0.0);
    if day_filled > EPS {
        let prev_filled = acc.total_filled_notional.max(0.0);
        let new_filled = prev_filled + day_filled;
        if new_filled > EPS {
            acc.spread_cost_bps =
                (acc.spread_cost_bps * prev_filled + day.spread_cost_bps * day_filled) / new_filled;
            acc.market_impact_bps = (acc.market_impact_bps * prev_filled
                + day.market_impact_bps * day_filled)
                / new_filled;
            acc.total_slippage_bps = (acc.total_slippage_bps * prev_filled
                + day.total_slippage_bps * day_filled)
                / new_filled;
        }
        acc.total_filled_notional = new_filled;
    }
    acc.total_intended_notional += day.total_intended_notional.max(0.0);
    acc.fill_rate = if acc.total_intended_notional <= EPS {
        1.0
    } else {
        (acc.total_filled_notional / acc.total_intended_notional).clamp(0.0, 1.0)
    };
    acc.unfilled_ratio = (1.0 - acc.fill_rate).clamp(0.0, 1.0);
    acc.total_orders = acc.total_orders.saturating_add(day.total_orders);
    acc.filled_orders = acc.filled_orders.saturating_add(day.filled_orders);
    acc.partial_fill_orders = acc
        .partial_fill_orders
        .saturating_add(day.partial_fill_orders);
    acc.unfilled_orders = acc.unfilled_orders.saturating_add(day.unfilled_orders);
    acc.matched_sessions = acc.matched_sessions.saturating_add(day.matched_sessions);
}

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
        return Ok(IntradayMatchIndex {
            cutoff_ymd,
            payload: MatchIndexPayload::Snapshot(BTreeMap::new()),
        });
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

    Ok(IntradayMatchIndex {
        cutoff_ymd,
        payload: MatchIndexPayload::Snapshot(buckets),
    })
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

    Ok(IntradayMatchIndex {
        cutoff_ymd,
        payload: MatchIndexPayload::Lob(buckets),
    })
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
// Intraday Order Execution & Accounting Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct OrderFillResult {
    filled_qty: f64,
    filled_notional: f64,
    spread_bps: f64,
    impact_bps: f64,
    total_bps: f64,
}

impl OrderFillResult {
    fn unfilled() -> Self {
        Self {
            filled_qty: 0.0,
            filled_notional: 0.0,
            spread_bps: 0.0,
            impact_bps: 0.0,
            total_bps: 0.0,
        }
    }
}

fn compute_bps_breakdown(
    side: BookSide,
    arrival_mid: f64,
    arrival_touch: f64,
    fill_vwap: f64,
) -> (f64, f64, f64) {
    if !arrival_mid.is_finite() || arrival_mid <= EPS {
        return (0.0, 0.0, 0.0);
    }
    match side {
        BookSide::Buy => {
            let spread = (arrival_touch - arrival_mid) / arrival_mid * 1e4;
            let impact = (fill_vwap - arrival_touch) / arrival_mid * 1e4;
            let total = (fill_vwap - arrival_mid) / arrival_mid * 1e4;
            (spread, impact, total)
        }
        BookSide::Sell => {
            let spread = (arrival_mid - arrival_touch) / arrival_mid * 1e4;
            let impact = (arrival_touch - fill_vwap) / arrival_mid * 1e4;
            let total = (arrival_mid - fill_vwap) / arrival_mid * 1e4;
            (spread, impact, total)
        }
    }
}

/// Trim executed `(price, qty)` fill segments down to a multiple of `lot_size` (removing from
/// the last/worst filled segments first so notional remains exact).
fn trim_fills_to_lot(segments: &mut Vec<(f64, f64)>, lot_size: Option<f64>) -> (f64, f64) {
    let total_qty: f64 = segments.iter().map(|(_, q)| *q).sum();
    if total_qty <= EPS {
        segments.clear();
        return (0.0, 0.0);
    }
    if let Some(lot) = lot_size.filter(|l| l.is_finite() && *l > EPS) {
        let target_qty = ((total_qty + 1e-9) / lot).floor() * lot;
        let mut excess = total_qty - target_qty;
        while excess > EPS {
            let Some(last) = segments.last_mut() else {
                break;
            };
            if last.1 <= excess + EPS {
                excess -= last.1;
                segments.pop();
            } else {
                last.1 -= excess;
                excess = 0.0;
            }
        }
    }
    let mut final_qty = 0.0;
    let mut final_notional = 0.0;
    for &(px, q) in segments.iter() {
        final_qty += q;
        final_notional += px * q;
    }
    (final_qty, final_notional)
}

/// Trim buy fill segments to integer lots AND verify strict non-negative cash when
/// `avail_cash.is_finite()` and `min_commission > 0.0` (`AF-134`).
#[allow(clippy::too_many_arguments)]
fn trim_buy_fills_to_cash_and_lot(
    segments: &mut Vec<(f64, f64)>,
    lot_size: Option<f64>,
    contract_mult: f64,
    avail_cash: f64,
    buy_comm_rate: f64,
    buy_extra_rate: f64,
    min_commission: f64,
) -> (f64, f64) {
    let (mut qty, mut raw_notional) = trim_fills_to_lot(segments, lot_size);
    if qty <= EPS || !avail_cash.is_finite() || min_commission <= 0.0 {
        return (qty, raw_notional);
    }
    let mult = contract_mult.max(EPS);
    loop {
        if qty <= EPS || segments.is_empty() {
            segments.clear();
            return (0.0, 0.0);
        }
        let notional = raw_notional * mult;
        let fee = compute_fill_cost(
            notional,
            true,
            buy_comm_rate,
            buy_extra_rate,
            min_commission,
        );
        if notional + fee <= avail_cash + 1e-10 {
            return (qty, raw_notional);
        }
        let excess_cash = (notional + fee) - avail_cash;
        if let Some(lot) = lot_size.filter(|l| l.is_finite() && *l > EPS) {
            // Drop 1 lot at a time from the worst/last filled segment until affordable.
            let mut drop_qty = lot;
            while drop_qty > EPS {
                let Some(last) = segments.last_mut() else {
                    break;
                };
                if last.1 <= drop_qty + EPS {
                    drop_qty -= last.1;
                    segments.pop();
                } else {
                    last.1 -= drop_qty;
                    drop_qty = 0.0;
                }
            }
            let (q2, n2) = trim_fills_to_lot(segments, lot_size);
            qty = q2;
            raw_notional = n2;
        } else {
            let Some(&(last_px, last_q)) = segments.last() else {
                return (0.0, 0.0);
            };
            let unit_denom = (last_px * mult * (1.0 + buy_extra_rate.max(0.0))).max(EPS);
            let drop_qty = (excess_cash / unit_denom).max(EPS);
            if drop_qty >= last_q - EPS {
                segments.pop();
            } else if let Some(last) = segments.last_mut() {
                last.1 -= drop_qty;
            }
            qty = 0.0;
            raw_notional = 0.0;
            for &(px, q) in segments.iter() {
                qty += q;
                raw_notional += px * q;
            }
        }
    }
}

fn snapshot_arrival_mid_and_touch(snap: &SnapshotBookEvent, side: BookSide) -> Option<(f64, f64)> {
    let best_bid = snap.bids.first().map(|l| l.price);
    let best_ask = snap.asks.first().map(|l| l.price);
    let mid = match (best_bid, best_ask) {
        (Some(b), Some(a)) => 0.5 * (b + a),
        (Some(b), None) => b,
        (None, Some(a)) => a,
        (None, None) => return None,
    };
    let touch = match side {
        BookSide::Buy => best_ask.unwrap_or(mid),
        BookSide::Sell => best_bid.unwrap_or(mid),
    };
    Some((mid, touch))
}

fn select_snapshot_indices(usable_len: usize, exec_field: &str) -> Vec<usize> {
    if usable_len == 0 {
        return Vec::new();
    }
    match exec_field.trim().to_ascii_lowercase().as_str() {
        "open" => vec![0],
        "close" => vec![usable_len.saturating_sub(1)],
        _ => {
            if usable_len == 1 {
                return vec![0];
            }
            let n_slices = usable_len.min(MAX_VWAP_SLICES);
            let mut indices = Vec::with_capacity(n_slices);
            let last = usable_len.saturating_sub(1);
            let denom = n_slices.saturating_sub(1).max(1);
            for k in 0..n_slices {
                let idx = (k.saturating_mul(last)) / denom;
                if indices.last().copied() != Some(idx) {
                    indices.push(idx);
                }
            }
            indices
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_snapshot_order(
    events: &[SnapshotBookEvent],
    side: BookSide,
    order_qty: f64,
    exec_field: &str,
    avail_cash: f64,
    buy_comm_rate: f64,
    buy_extra_rate: f64,
    min_commission: f64,
    contract_mult: f64,
    lot_size: Option<f64>,
) -> OrderFillResult {
    if order_qty <= EPS {
        return OrderFillResult::unfilled();
    }
    let usable: Vec<&SnapshotBookEvent> = events
        .iter()
        .filter(|e| !e.bids.is_empty() || !e.asks.is_empty())
        .collect();
    if usable.is_empty() {
        return OrderFillResult::unfilled();
    }

    let selected_idxs = select_snapshot_indices(usable.len(), exec_field);
    let Some(&first_idx) = selected_idxs.first() else {
        return OrderFillResult::unfilled();
    };
    let Some(&arrival_snap) = usable.get(first_idx) else {
        return OrderFillResult::unfilled();
    };
    let Some((arrival_mid, arrival_touch)) = snapshot_arrival_mid_and_touch(arrival_snap, side)
    else {
        return OrderFillResult::unfilled();
    };

    let n_slices = selected_idxs.len().max(1);
    let base_slice_qty = order_qty / (n_slices as f64);
    let mut carry_qty = 0.0_f64;
    let mut rem_cash = if side == BookSide::Buy {
        if avail_cash.is_finite() {
            avail_cash.max(0.0)
        } else {
            f64::INFINITY
        }
    } else {
        f64::INFINITY
    };
    let unit_mult = contract_mult.max(EPS);
    let fee_mult = 1.0 + (buy_comm_rate + buy_extra_rate).max(0.0);
    let mut segments: Vec<(f64, f64)> = Vec::new();
    let mut total_assigned = 0.0_f64;

    for (s_pos, &u_idx) in selected_idxs.iter().enumerate() {
        let Some(&snap) = usable.get(u_idx) else {
            continue;
        };
        let this_alloc = if s_pos + 1 == n_slices {
            (order_qty - total_assigned).max(0.0)
        } else {
            base_slice_qty
        };
        total_assigned += this_alloc;
        let mut target_slice = this_alloc + carry_qty;
        if target_slice <= EPS {
            continue;
        }

        match side {
            BookSide::Buy => {
                for lvl in &snap.asks {
                    if target_slice <= EPS || rem_cash <= EPS {
                        break;
                    }
                    if let Some(lu) = snap.limit_up
                        && lvl.price > lu + PRICE_TOL
                    {
                        continue;
                    }
                    let unit_cash = lvl.price * unit_mult * fee_mult;
                    let max_aff = if rem_cash.is_finite() {
                        (rem_cash / unit_cash).max(0.0)
                    } else {
                        f64::INFINITY
                    };
                    let take = target_slice.min(lvl.qty).min(max_aff);
                    if take <= EPS {
                        if max_aff <= EPS {
                            break;
                        }
                        continue;
                    }
                    segments.push((lvl.price, take));
                    target_slice -= take;
                    if rem_cash.is_finite() {
                        rem_cash = (rem_cash - take * unit_cash).max(0.0);
                    }
                }
            }
            BookSide::Sell => {
                for lvl in &snap.bids {
                    if target_slice <= EPS {
                        break;
                    }
                    if let Some(ld) = snap.limit_down
                        && lvl.price < ld - PRICE_TOL
                    {
                        continue;
                    }
                    let take = target_slice.min(lvl.qty);
                    if take <= EPS {
                        continue;
                    }
                    segments.push((lvl.price, take));
                    target_slice -= take;
                }
            }
        }
        carry_qty = target_slice.max(0.0);
    }

    let (filled_qty, raw_notional) = match side {
        BookSide::Buy => trim_buy_fills_to_cash_and_lot(
            &mut segments,
            lot_size,
            unit_mult,
            avail_cash,
            buy_comm_rate,
            buy_extra_rate,
            min_commission,
        ),
        BookSide::Sell => trim_fills_to_lot(&mut segments, lot_size),
    };
    if filled_qty <= EPS {
        return OrderFillResult::unfilled();
    }
    let fill_vwap = raw_notional / filled_qty;
    let filled_notional = raw_notional * unit_mult;
    let (spread_bps, impact_bps, total_bps) =
        compute_bps_breakdown(side, arrival_mid, arrival_touch, fill_vwap);
    OrderFillResult {
        filled_qty,
        filled_notional,
        spread_bps,
        impact_bps,
        total_bps,
    }
}

// ---------------------------------------------------------------------------
// Deterministic Price-Time FIFO Limit Order Book (LOB / MBO Replay)
// ---------------------------------------------------------------------------

#[inline]
fn price_to_ticks(price: f64) -> i64 {
    (price * PRICE_TICK_SCALE).round() as i64
}

#[inline]
fn ticks_to_price(ticks: i64) -> f64 {
    (ticks as f64) / PRICE_TICK_SCALE
}

#[derive(Debug, Clone, Copy)]
struct RestingOrder {
    order_id: u64,
    qty: f64,
    is_ours: bool,
}

#[derive(Debug, Clone, Copy)]
struct OrderLoc {
    side: BookSide,
    price_ticks: i64,
}

#[derive(Debug, Clone, Copy)]
struct OurRestingState {
    side: BookSide,
    price_ticks: i64,
    remaining_qty: f64,
}

#[derive(Default)]
struct LimitOrderBook {
    bids: BTreeMap<i64, VecDeque<RestingOrder>>,
    asks: BTreeMap<i64, VecDeque<RestingOrder>>,
    order_index: HashMap<u64, OrderLoc>,
    our_resting: Option<OurRestingState>,
}

impl LimitOrderBook {
    fn side_map(&self, side: BookSide) -> &BTreeMap<i64, VecDeque<RestingOrder>> {
        match side {
            BookSide::Buy => &self.bids,
            BookSide::Sell => &self.asks,
        }
    }

    fn side_map_mut(&mut self, side: BookSide) -> &mut BTreeMap<i64, VecDeque<RestingOrder>> {
        match side {
            BookSide::Buy => &mut self.bids,
            BookSide::Sell => &mut self.asks,
        }
    }

    fn best_bid_ticks(&self) -> Option<i64> {
        self.bids
            .iter()
            .rev()
            .find(|(_, q)| q.iter().any(|o| !o.is_ours && o.qty > EPS))
            .map(|(&p, _)| p)
    }

    fn best_ask_ticks(&self) -> Option<i64> {
        self.asks
            .iter()
            .find(|(_, q)| q.iter().any(|o| !o.is_ours && o.qty > EPS))
            .map(|(&p, _)| p)
    }

    fn has_any_market_depth(&self) -> bool {
        self.best_bid_ticks().is_some() || self.best_ask_ticks().is_some()
    }

    fn arrival_mid_and_touch(&self, side: BookSide) -> Option<(f64, f64)> {
        let bb = self.best_bid_ticks().map(ticks_to_price);
        let ba = self.best_ask_ticks().map(ticks_to_price);
        let mid = match (bb, ba) {
            (Some(b), Some(a)) => 0.5 * (b + a),
            (Some(b), None) => b,
            (None, Some(a)) => a,
            (None, None) => return None,
        };
        let touch = match side {
            BookSide::Buy => match ba {
                Some(a) if a >= mid => a,
                Some(_) => mid,
                None => mid,
            },
            BookSide::Sell => match bb {
                Some(b) if b <= mid => b,
                Some(_) => mid,
                None => mid,
            },
        };
        Some((mid, touch))
    }

    fn apply_add(&mut self, side: BookSide, price: f64, qty: f64, order_id: u64) {
        if !price.is_finite() || price <= 0.0 || !qty.is_finite() || qty <= EPS {
            return;
        }
        let ticks = price_to_ticks(price);
        if ticks <= 0 {
            return;
        }
        // If duplicate order_id exists, remove stale entry first.
        if order_id != 0 && order_id != OUR_ORDER_ID && self.order_index.contains_key(&order_id) {
            self.remove_order_by_id(order_id);
        }
        self.side_map_mut(side)
            .entry(ticks)
            .or_default()
            .push_back(RestingOrder {
                order_id,
                qty,
                is_ours: false,
            });
        if order_id != 0 && order_id != OUR_ORDER_ID {
            self.order_index.insert(
                order_id,
                OrderLoc {
                    side,
                    price_ticks: ticks,
                },
            );
        }
    }

    fn remove_order_by_id(&mut self, order_id: u64) -> Option<(OrderLoc, f64)> {
        let loc = self.order_index.remove(&order_id)?;
        let mut removed_qty = 0.0;
        let remove_level = if let Some(q) = self.side_map_mut(loc.side).get_mut(&loc.price_ticks) {
            if let Some(pos) = q.iter().position(|o| !o.is_ours && o.order_id == order_id)
                && let Some(removed) = q.remove(pos)
            {
                removed_qty = removed.qty;
            }
            q.is_empty()
        } else {
            false
        };
        if remove_level {
            self.side_map_mut(loc.side).remove(&loc.price_ticks);
        }
        Some((loc, removed_qty))
    }

    fn reduce_order_by_id(&mut self, order_id: u64, cancel_qty: f64) -> f64 {
        if order_id == 0 || order_id == OUR_ORDER_ID {
            return 0.0;
        }
        let Some(&loc) = self.order_index.get(&order_id) else {
            return 0.0;
        };
        let mut reduced = 0.0;
        let mut fully_removed = false;
        let remove_level = if let Some(q) = self.side_map_mut(loc.side).get_mut(&loc.price_ticks) {
            if let Some(pos) = q.iter().position(|o| !o.is_ours && o.order_id == order_id)
                && let Some(order) = q.get_mut(pos)
            {
                if cancel_qty <= EPS || cancel_qty + EPS >= order.qty {
                    reduced = order.qty;
                    q.remove(pos);
                    fully_removed = true;
                } else {
                    order.qty -= cancel_qty;
                    reduced = cancel_qty;
                }
            }
            q.is_empty()
        } else {
            false
        };
        if fully_removed {
            self.order_index.remove(&order_id);
        }
        if remove_level {
            self.side_map_mut(loc.side).remove(&loc.price_ticks);
        }
        reduced
    }

    fn apply_cancel(&mut self, ev: &MboEvent) {
        if ev.order_id != 0 {
            let _ = self.reduce_order_by_id(ev.order_id, ev.qty);
            return;
        }
        if let Some(side) = ev.side
            && ev.price.is_finite()
            && ev.price > 0.0
        {
            let ticks = price_to_ticks(ev.price);
            let mut rem = if ev.qty > EPS { ev.qty } else { f64::INFINITY };
            let mut removed_ids: Vec<u64> = Vec::new();
            let remove_level = if let Some(q) = self.side_map_mut(side).get_mut(&ticks) {
                let mut idx = 0usize;
                while idx < q.len() && rem > EPS {
                    let is_ours = q.get(idx).is_some_and(|o| o.is_ours);
                    if is_ours {
                        idx += 1;
                        continue;
                    }
                    let o_qty = q.get(idx).map(|o| o.qty).unwrap_or(0.0);
                    if o_qty <= rem + EPS {
                        if let Some(removed) = q.remove(idx) {
                            rem -= removed.qty;
                            if removed.order_id != 0 {
                                removed_ids.push(removed.order_id);
                            }
                        }
                    } else if let Some(order) = q.get_mut(idx) {
                        order.qty -= rem;
                        rem = 0.0;
                    }
                }
                q.is_empty()
            } else {
                false
            };
            for oid in removed_ids {
                self.order_index.remove(&oid);
            }
            if remove_level {
                self.side_map_mut(side).remove(&ticks);
            }
        }
    }

    fn apply_modify(&mut self, ev: &MboEvent) {
        if ev.order_id == 0 || ev.order_id == OUR_ORDER_ID {
            return;
        }
        if !ev.qty.is_finite() || ev.qty <= EPS {
            let _ = self.remove_order_by_id(ev.order_id);
            return;
        }
        let Some(&loc) = self.order_index.get(&ev.order_id) else {
            if let Some(side) = ev.side {
                self.apply_add(side, ev.price, ev.qty, ev.order_id);
            }
            return;
        };
        let new_ticks = if ev.price.is_finite() && ev.price > 0.0 {
            price_to_ticks(ev.price)
        } else {
            loc.price_ticks
        };
        let new_side = ev.side.unwrap_or(loc.side);

        // Preserve queue priority ONLY when side and price are unchanged and qty decreases.
        if new_side == loc.side && new_ticks == loc.price_ticks {
            let mut preserve_ok = false;
            if let Some(q) = self.side_map_mut(loc.side).get_mut(&loc.price_ticks)
                && let Some(order) = q
                    .iter_mut()
                    .find(|o| !o.is_ours && o.order_id == ev.order_id)
                && ev.qty <= order.qty + EPS
            {
                order.qty = ev.qty;
                preserve_ok = true;
            }
            if preserve_ok {
                return;
            }
        }

        // Otherwise remove and re-append at back of target level (loses queue priority).
        let _ = self.remove_order_by_id(ev.order_id);
        self.apply_add(new_side, ticks_to_price(new_ticks), ev.qty, ev.order_id);
    }

    /// Aggressively sweep opposite resting book levels (never touching `is_ours`).
    fn sweep_opposite(
        &mut self,
        side: BookSide,
        qty: f64,
        rem_cash: &mut f64,
        fee_mult: f64,
        segments: &mut Vec<(f64, f64)>,
    ) -> f64 {
        let mut remaining = qty;
        let opp_side = match side {
            BookSide::Buy => BookSide::Sell,
            BookSide::Sell => BookSide::Buy,
        };
        let price_keys: Vec<i64> = match opp_side {
            BookSide::Sell => self.asks.keys().copied().collect(),
            BookSide::Buy => self.bids.keys().rev().copied().collect(),
        };
        let mut empty_levels: Vec<i64> = Vec::new();
        let mut removed_ids: Vec<u64> = Vec::new();

        for ticks in price_keys {
            if remaining <= EPS || (side == BookSide::Buy && *rem_cash <= EPS) {
                break;
            }
            let lvl_px = ticks_to_price(ticks);
            if lvl_px <= EPS {
                continue;
            }
            if let Some(q) = self.side_map_mut(opp_side).get_mut(&ticks) {
                let mut idx = 0usize;
                while idx < q.len() && remaining > EPS {
                    let is_ours = q.get(idx).is_some_and(|o| o.is_ours);
                    if is_ours {
                        idx += 1;
                        continue;
                    }
                    let max_aff = if side == BookSide::Buy && rem_cash.is_finite() {
                        (*rem_cash / (lvl_px * fee_mult)).max(0.0)
                    } else {
                        f64::INFINITY
                    };
                    if side == BookSide::Buy && max_aff <= EPS {
                        break;
                    }
                    let o_qty = q.get(idx).map(|o| o.qty).unwrap_or(0.0);
                    let take = remaining.min(o_qty).min(max_aff);
                    if take <= EPS {
                        break;
                    }
                    segments.push((lvl_px, take));
                    remaining -= take;
                    if side == BookSide::Buy && rem_cash.is_finite() {
                        *rem_cash = (*rem_cash - take * lvl_px * fee_mult).max(0.0);
                    }
                    if o_qty <= take + EPS {
                        if let Some(removed) = q.remove(idx)
                            && removed.order_id != 0
                        {
                            removed_ids.push(removed.order_id);
                        }
                    } else if let Some(order) = q.get_mut(idx) {
                        order.qty -= take;
                        idx += 1;
                    }
                }
                if q.is_empty() {
                    empty_levels.push(ticks);
                }
            }
        }
        for oid in removed_ids {
            self.order_index.remove(&oid);
        }
        for ticks in empty_levels {
            self.side_map_mut(opp_side).remove(&ticks);
        }
        (qty - remaining).max(0.0)
    }

    fn place_our_passive(&mut self, side: BookSide, price_ticks: i64, qty: f64) {
        if qty <= EPS || price_ticks <= 0 {
            return;
        }
        self.side_map_mut(side)
            .entry(price_ticks)
            .or_default()
            .push_back(RestingOrder {
                order_id: OUR_ORDER_ID,
                qty,
                is_ours: true,
            });
        self.our_resting = Some(OurRestingState {
            side,
            price_ticks,
            remaining_qty: qty,
        });
    }

    fn record_our_passive_fill(
        &mut self,
        fill_qty: f64,
        rem_cash: &mut f64,
        fee_mult: f64,
        segments: &mut Vec<(f64, f64)>,
    ) {
        let Some(our) = self.our_resting else {
            return;
        };
        let px = ticks_to_price(our.price_ticks);
        if px <= EPS || fill_qty <= EPS {
            return;
        }
        let max_aff = if our.side == BookSide::Buy && rem_cash.is_finite() {
            (*rem_cash / (px * fee_mult)).max(0.0)
        } else {
            f64::INFINITY
        };
        let actual_fill = fill_qty.min(our.remaining_qty).min(max_aff);
        if actual_fill <= EPS {
            return;
        }
        segments.push((px, actual_fill));
        if our.side == BookSide::Buy && rem_cash.is_finite() {
            *rem_cash = (*rem_cash - actual_fill * px * fee_mult).max(0.0);
        }
        let new_rem = (our.remaining_qty - actual_fill).max(0.0);
        let remove_level = if let Some(q) = self.side_map_mut(our.side).get_mut(&our.price_ticks) {
            if let Some(pos) = q.iter().position(|o| o.is_ours) {
                if new_rem <= EPS {
                    q.remove(pos);
                } else if let Some(slot) = q.get_mut(pos) {
                    slot.qty = new_rem;
                }
            }
            q.is_empty()
        } else {
            false
        };
        if remove_level {
            self.side_map_mut(our.side).remove(&our.price_ticks);
        }
        if new_rem <= EPS {
            self.our_resting = None;
        } else {
            self.our_resting = Some(OurRestingState {
                side: our.side,
                price_ticks: our.price_ticks,
                remaining_qty: new_rem,
            });
        }
    }

    fn apply_trade(
        &mut self,
        ev: &MboEvent,
        rem_cash: &mut f64,
        fee_mult: f64,
        segments: &mut Vec<(f64, f64)>,
    ) {
        if !ev.qty.is_finite() || ev.qty <= EPS {
            return;
        }
        let trade_ticks = if ev.price.is_finite() && ev.price > 0.0 {
            price_to_ticks(ev.price)
        } else {
            0
        };
        let mut handled_bid_oid = false;
        let mut handled_ask_oid = false;
        let mut handled_anon_level = false;

        if let Some(our) = self.our_resting {
            let traded_through = match our.side {
                BookSide::Buy => trade_ticks > 0 && trade_ticks < our.price_ticks,
                BookSide::Sell => trade_ticks > our.price_ticks,
            };
            if traded_through {
                self.record_our_passive_fill(ev.qty, rem_cash, fee_mult, segments);
            } else if trade_ticks == our.price_ticks {
                let passive_oid = match our.side {
                    BookSide::Buy => ev.bid_order_id,
                    BookSide::Sell => ev.ask_order_id,
                };
                let passive_oid_rests_at_our_level = passive_oid != 0
                    && self.order_index.get(&passive_oid).is_some_and(|loc| {
                        loc.side == our.side && loc.price_ticks == our.price_ticks
                    });
                let hits_our_passive_side = match our.side {
                    BookSide::Buy => {
                        ev.side == Some(BookSide::Sell)
                            || passive_oid_rests_at_our_level
                            || (ev.side.is_none()
                                && (passive_oid != 0
                                    || self.best_bid_ticks().is_none_or(|b| b <= our.price_ticks)))
                    }
                    BookSide::Sell => {
                        ev.side == Some(BookSide::Buy)
                            || passive_oid_rests_at_our_level
                            || (ev.side.is_none()
                                && (passive_oid != 0
                                    || self.best_ask_ticks().is_none_or(|a| a >= our.price_ticks)))
                    }
                };
                if hits_our_passive_side {
                    let (our_pos_opt, queue_ahead, target_pos_opt) =
                        match self.side_map(our.side).get(&our.price_ticks) {
                            Some(q) => {
                                let our_pos = q.iter().position(|o| o.is_ours);
                                let ahead: f64 = match our_pos {
                                    Some(p) => {
                                        q.iter().take(p).filter(|o| !o.is_ours).map(|o| o.qty).sum()
                                    }
                                    None => 0.0,
                                };
                                let t_pos = if passive_oid != 0 {
                                    q.iter()
                                        .position(|o| !o.is_ours && o.order_id == passive_oid)
                                } else {
                                    None
                                };
                                (our_pos, ahead, t_pos)
                            }
                            None => (None, 0.0, None),
                        };

                    if let Some(our_pos) = our_pos_opt {
                        match target_pos_opt {
                            Some(t_pos) if t_pos < our_pos => {
                                // Trade consumed a resting order strictly ahead of us.
                                let consumed = self.reduce_order_by_id(passive_oid, ev.qty);
                                if our.side == BookSide::Buy {
                                    handled_bid_oid = true;
                                } else {
                                    handled_ask_oid = true;
                                }
                                let spillover = (ev.qty - consumed).max(0.0);
                                if spillover > EPS && queue_ahead - consumed <= EPS {
                                    self.record_our_passive_fill(
                                        spillover, rem_cash, fee_mult, segments,
                                    );
                                }
                            }
                            Some(_) => {
                                // Trade matched an order behind us in historical data; fill us if
                                // we are at the front of the queue (`queue_ahead == 0`).
                                let _ = self.reduce_order_by_id(passive_oid, ev.qty);
                                if our.side == BookSide::Buy {
                                    handled_bid_oid = true;
                                } else {
                                    handled_ask_oid = true;
                                }
                                if queue_ahead <= EPS {
                                    self.record_our_passive_fill(
                                        ev.qty, rem_cash, fee_mult, segments,
                                    );
                                }
                            }
                            None => {
                                // Anonymous trade or pre-session order ID: consume front-to-back
                                // through `queue_ahead`, then fill our resting order!
                                let mut rem_trade = ev.qty;
                                let mut removed_ids: Vec<u64> = Vec::new();
                                if let Some(q) =
                                    self.side_map_mut(our.side).get_mut(&our.price_ticks)
                                {
                                    while rem_trade > EPS {
                                        let front_is_ours = q.front().is_some_and(|o| o.is_ours);
                                        if front_is_ours || q.is_empty() {
                                            break;
                                        }
                                        let front_qty = q.front().map(|o| o.qty).unwrap_or(0.0);
                                        if front_qty <= rem_trade + EPS {
                                            if let Some(removed) = q.pop_front() {
                                                rem_trade -= removed.qty;
                                                if removed.order_id != 0 {
                                                    removed_ids.push(removed.order_id);
                                                }
                                            }
                                        } else if let Some(front) = q.front_mut() {
                                            front.qty -= rem_trade;
                                            rem_trade = 0.0;
                                        }
                                    }
                                }
                                for oid in removed_ids {
                                    self.order_index.remove(&oid);
                                }
                                if rem_trade > EPS {
                                    self.record_our_passive_fill(
                                        rem_trade, rem_cash, fee_mult, segments,
                                    );
                                }
                                handled_anon_level = true;
                            }
                        }
                    }
                }
            }
        }

        // Keep historical market book synchronized for all referenced resting IDs.
        if ev.bid_order_id != 0 && !handled_bid_oid {
            let _ = self.reduce_order_by_id(ev.bid_order_id, ev.qty);
        }
        if ev.ask_order_id != 0 && !handled_ask_oid {
            let _ = self.reduce_order_by_id(ev.ask_order_id, ev.qty);
        }
        if ev.bid_order_id == 0 && ev.ask_order_id == 0 && !handled_anon_level && trade_ticks > 0 {
            let passive_side = match ev.side {
                Some(BookSide::Buy) => Some(BookSide::Sell),
                Some(BookSide::Sell) => Some(BookSide::Buy),
                None => None,
            };
            if let Some(p_side) = passive_side {
                let mut rem = ev.qty;
                let mut removed_ids: Vec<u64> = Vec::new();
                let remove_level = if let Some(q) = self.side_map_mut(p_side).get_mut(&trade_ticks)
                {
                    let mut idx = 0usize;
                    while idx < q.len() && rem > EPS {
                        if q.get(idx).is_some_and(|o| o.is_ours) {
                            idx += 1;
                            continue;
                        }
                        let o_qty = q.get(idx).map(|o| o.qty).unwrap_or(0.0);
                        if o_qty <= rem + EPS {
                            if let Some(removed) = q.remove(idx) {
                                rem -= removed.qty;
                                if removed.order_id != 0 {
                                    removed_ids.push(removed.order_id);
                                }
                            }
                        } else if let Some(order) = q.get_mut(idx) {
                            order.qty -= rem;
                            rem = 0.0;
                        }
                    }
                    q.is_empty()
                } else {
                    false
                };
                for oid in removed_ids {
                    self.order_index.remove(&oid);
                }
                if remove_level {
                    self.side_map_mut(p_side).remove(&trade_ticks);
                }
            }
        }
    }

    fn apply_event(
        &mut self,
        ev: &MboEvent,
        rem_cash: &mut f64,
        fee_mult: f64,
        segments: &mut Vec<(f64, f64)>,
    ) {
        match ev.event_type {
            MboEventType::Add => {
                if let Some(side) = ev.side {
                    self.apply_add(side, ev.price, ev.qty, ev.order_id);
                }
            }
            MboEventType::Cancel => self.apply_cancel(ev),
            MboEventType::Modify => self.apply_modify(ev),
            MboEventType::Trade => self.apply_trade(ev, rem_cash, fee_mult, segments),
        }
    }
}

fn find_lob_opening_inject_idx(events: &[MboEvent]) -> usize {
    let has_bids = events.iter().any(|e| {
        e.event_type == MboEventType::Add && e.side == Some(BookSide::Buy) && e.price > 0.0
    });
    let has_asks = events.iter().any(|e| {
        e.event_type == MboEventType::Add && e.side == Some(BookSide::Sell) && e.price > 0.0
    });
    let expect_two_sided = has_bids && has_asks;

    let mut seen_bid = false;
    let mut seen_ask = false;
    let mut seen_any = false;

    for (idx, ev) in events.iter().enumerate() {
        let ready = if expect_two_sided {
            seen_bid && seen_ask
        } else {
            seen_any
        };
        if ev.event_type != MboEventType::Add && ready {
            return idx;
        }
        if ev.event_type == MboEventType::Trade && seen_any {
            return idx;
        }
        if ev.event_type == MboEventType::Add && ev.price > 0.0 && ev.qty > EPS {
            seen_any = true;
            if ev.side == Some(BookSide::Buy) {
                seen_bid = true;
            } else if ev.side == Some(BookSide::Sell) {
                seen_ask = true;
            }
        }
    }
    events.len()
}

fn lob_reference_price(events: &[MboEvent]) -> Option<f64> {
    let inject_idx = find_lob_opening_inject_idx(events);
    let mut book = LimitOrderBook::default();
    let mut dummy_cash = f64::INFINITY;
    let mut dummy_segs = Vec::new();
    for ev in events.iter().take(inject_idx) {
        book.apply_event(ev, &mut dummy_cash, 1.0, &mut dummy_segs);
    }
    if let Some((mid, _)) = book.arrival_mid_and_touch(BookSide::Buy) {
        return Some(mid);
    }
    events
        .iter()
        .find(|e| e.price.is_finite() && e.price > 0.0)
        .map(|e| e.price)
}

#[allow(clippy::too_many_arguments)]
fn execute_lob_order(
    events: &[MboEvent],
    side: BookSide,
    order_qty: f64,
    exec_field: &str,
    avail_cash: f64,
    buy_comm_rate: f64,
    buy_extra_rate: f64,
    min_commission: f64,
    contract_mult: f64,
    lot_size: Option<f64>,
) -> OrderFillResult {
    if events.is_empty() || order_qty <= EPS {
        return OrderFillResult::unfilled();
    }
    let open_idx = find_lob_opening_inject_idx(events);
    let field_lower = exec_field.trim().to_ascii_lowercase();
    let inject_idx = match field_lower.as_str() {
        "close" => open_idx.max((events.len().saturating_mul(9)) / 10),
        _ => open_idx,
    };
    let passive_first = field_lower == "vwap";

    let mut book = LimitOrderBook::default();
    let mut rem_cash = if side == BookSide::Buy {
        if avail_cash.is_finite() {
            avail_cash.max(0.0)
        } else {
            f64::INFINITY
        }
    } else {
        f64::INFINITY
    };
    let unit_mult = contract_mult.max(EPS);
    let cash_price_scale = unit_mult * (1.0 + (buy_comm_rate + buy_extra_rate).max(0.0));
    let mut segments: Vec<(f64, f64)> = Vec::new();

    // Replay pre-injection MBO events to construct the causal book state.
    for ev in events.iter().take(inject_idx) {
        book.apply_event(ev, &mut rem_cash, cash_price_scale, &mut segments);
    }

    if !book.has_any_market_depth() {
        // Advance until first valid resting order forms if pre-injection events cleared the book.
        let mut cursor = inject_idx;
        while cursor < events.len() && !book.has_any_market_depth() {
            if let Some(ev) = events.get(cursor) {
                book.apply_event(ev, &mut rem_cash, cash_price_scale, &mut segments);
            }
            cursor += 1;
        }
        return finish_lob_after_injection(
            &mut book,
            events,
            cursor,
            side,
            order_qty,
            passive_first,
            &mut rem_cash,
            avail_cash,
            buy_comm_rate,
            buy_extra_rate,
            min_commission,
            unit_mult,
            cash_price_scale,
            lot_size,
            &mut segments,
        );
    }

    finish_lob_after_injection(
        &mut book,
        events,
        inject_idx,
        side,
        order_qty,
        passive_first,
        &mut rem_cash,
        avail_cash,
        buy_comm_rate,
        buy_extra_rate,
        min_commission,
        unit_mult,
        cash_price_scale,
        lot_size,
        &mut segments,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_lob_after_injection(
    book: &mut LimitOrderBook,
    events: &[MboEvent],
    inject_idx: usize,
    side: BookSide,
    order_qty: f64,
    passive_first: bool,
    rem_cash: &mut f64,
    avail_cash: f64,
    buy_comm_rate: f64,
    buy_extra_rate: f64,
    min_commission: f64,
    unit_mult: f64,
    cash_price_scale: f64,
    lot_size: Option<f64>,
    segments: &mut Vec<(f64, f64)>,
) -> OrderFillResult {
    let Some((arrival_mid, arrival_touch)) = book.arrival_mid_and_touch(side) else {
        return OrderFillResult::unfilled();
    };

    let mut remaining = order_qty;
    let own_touch_ticks = match side {
        BookSide::Buy => book.best_bid_ticks(),
        BookSide::Sell => book.best_ask_ticks(),
    };
    let opp_touch_ticks = match side {
        BookSide::Buy => book.best_ask_ticks(),
        BookSide::Sell => book.best_bid_ticks(),
    };

    if passive_first {
        // Passive-first FIFO queue replay at own-side touch (or aggressive if own side is empty).
        if let Some(rest_ticks) = own_touch_ticks {
            book.place_our_passive(side, rest_ticks, remaining);
        } else if opp_touch_ticks.is_some() {
            let filled = book.sweep_opposite(side, remaining, rem_cash, cash_price_scale, segments);
            let leftover = (remaining - filled).max(0.0);
            if leftover > EPS {
                let rest_ticks = opp_touch_ticks.unwrap_or_else(|| price_to_ticks(arrival_mid));
                book.place_our_passive(side, rest_ticks, leftover);
            }
        }
    } else {
        // Aggressive crossing sweeps opposite levels immediately; any unfilled remainder rests
        // passively at touch behind existing queue ahead.
        if opp_touch_ticks.is_some() {
            let filled = book.sweep_opposite(side, remaining, rem_cash, cash_price_scale, segments);
            remaining = (remaining - filled).max(0.0);
        }
        if remaining > EPS {
            let rest_ticks = own_touch_ticks
                .or(opp_touch_ticks)
                .unwrap_or_else(|| price_to_ticks(arrival_mid));
            book.place_our_passive(side, rest_ticks, remaining);
        }
    }

    // Replay remaining session events through session close.
    for ev in events.iter().skip(inject_idx) {
        if book.our_resting.is_none() {
            break;
        }
        book.apply_event(ev, rem_cash, cash_price_scale, segments);
    }

    let (filled_qty, raw_notional) = match side {
        BookSide::Buy => trim_buy_fills_to_cash_and_lot(
            segments,
            lot_size,
            unit_mult,
            avail_cash,
            buy_comm_rate,
            buy_extra_rate,
            min_commission,
        ),
        BookSide::Sell => trim_fills_to_lot(segments, lot_size),
    };
    if filled_qty <= EPS {
        return OrderFillResult::unfilled();
    }
    let fill_vwap = raw_notional / filled_qty;
    let filled_notional = raw_notional * unit_mult;
    let (spread_bps, impact_bps, total_bps) =
        compute_bps_breakdown(side, arrival_mid, arrival_touch, fill_vwap);
    OrderFillResult {
        filled_qty,
        filled_notional,
        spread_bps,
        impact_bps,
        total_bps,
    }
}

// ---------------------------------------------------------------------------
// Public Rebalance Step Entrypoint
// ---------------------------------------------------------------------------

fn round_order_qty(
    raw_qty: f64,
    lot_size: Option<f64>,
    lot_rounding: LotRoundingPolicy,
    max_qty: f64,
) -> f64 {
    let clamped = raw_qty.clamp(0.0, max_qty.max(0.0));
    let Some(lot) = lot_size.filter(|l| l.is_finite() && *l > EPS) else {
        return clamped;
    };
    let lots = match lot_rounding {
        LotRoundingPolicy::Floor | LotRoundingPolicy::GreedyTopup => (clamped / lot).floor(),
        LotRoundingPolicy::Nearest => (clamped / lot).round(),
    };
    let max_lots = ((max_qty.max(0.0) + 1e-9) / lot).floor();
    lots.clamp(0.0, max_lots) * lot
}

fn session_ref_price(
    index: &IntradayMatchIndex,
    exec_ymd: i32,
    symbol: &str,
    exec_field: &str,
    fallback_px: f64,
) -> (bool, Option<f64>) {
    let key = (exec_ymd, symbol.to_string());
    match &index.payload {
        MatchIndexPayload::Snapshot(map) => {
            if let Some(evts) = map.get(&key) {
                let usable: Vec<&SnapshotBookEvent> = evts
                    .iter()
                    .filter(|e| !e.bids.is_empty() || !e.asks.is_empty())
                    .collect();
                let idxs = select_snapshot_indices(usable.len(), exec_field);
                let mid_opt = idxs
                    .first()
                    .and_then(|&idx| usable.get(idx))
                    .and_then(|snap| snapshot_arrival_mid_and_touch(snap, BookSide::Buy))
                    .map(|(mid, _)| mid);
                if let Some(mid) = mid_opt
                    && mid.is_finite()
                    && mid > EPS
                {
                    return (true, Some(mid));
                }
            }
        }
        MatchIndexPayload::Lob(map) => {
            if let Some(evts) = map.get(&key)
                && !evts.is_empty()
                && let Some(mid) = lob_reference_price(evts)
                && mid.is_finite()
                && mid > EPS
            {
                return (true, Some(mid));
            }
        }
    }
    let fb = (fallback_px.is_finite() && fallback_px > EPS).then_some(fallback_px);
    (false, fb)
}

#[derive(Debug, Clone)]
struct PlannedOrder {
    idx: usize,
    route_sym: String,
    has_session: bool,
    ref_px: f64,
    mult: f64,
    qty: f64,
    tgt_val: f64,
    cur_val: f64,
    cap_val: Option<f64>,
    is_full_close: bool,
}

#[derive(Default)]
struct ExecStepAcc {
    avail_cash: f64,
    total_traded_notional: f64,
    weighted_spread: f64,
    weighted_impact: f64,
    weighted_total: f64,
    filled_notional_sum: f64,
    intended_notional_sum: f64,
    attr: IntradayExecutionAttribution,
}

#[allow(clippy::too_many_arguments)]
fn match_single_order(
    index: &IntradayMatchIndex,
    exec_ymd: i32,
    route_sym: &str,
    has_session: bool,
    side: BookSide,
    qty: f64,
    exec_field: &str,
    avail_cash: f64,
    buy_comm_rate: f64,
    buy_extra_rate: f64,
    min_commission: f64,
    contract_mult: f64,
    lot_size: Option<f64>,
) -> OrderFillResult {
    if !has_session || (side == BookSide::Buy && avail_cash <= EPS) {
        return OrderFillResult::unfilled();
    }
    let key = (exec_ymd, route_sym.to_string());
    match &index.payload {
        MatchIndexPayload::Snapshot(map) => match map.get(&key) {
            Some(evts) => execute_snapshot_order(
                evts,
                side,
                qty,
                exec_field,
                avail_cash,
                buy_comm_rate,
                buy_extra_rate,
                min_commission,
                contract_mult,
                lot_size,
            ),
            None => OrderFillResult::unfilled(),
        },
        MatchIndexPayload::Lob(map) => match map.get(&key) {
            Some(evts) => execute_lob_order(
                evts,
                side,
                qty,
                exec_field,
                avail_cash,
                buy_comm_rate,
                buy_extra_rate,
                min_commission,
                contract_mult,
                lot_size,
            ),
            None => OrderFillResult::unfilled(),
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_order_fill_to_acc(
    side: BookSide,
    ord_idx: usize,
    ord_qty: f64,
    res: OrderFillResult,
    shares: &mut [f64],
    acc: &mut ExecStepAcc,
    allow_short: bool,
    comm_rate: f64,
    extra_rate: f64,
    min_commission: f64,
    cash_ref_scale: f64,
) {
    if res.filled_qty <= EPS {
        acc.attr.unfilled_orders = acc.attr.unfilled_orders.saturating_add(1);
        return;
    }
    if res.filled_qty + 1e-9 >= ord_qty {
        acc.attr.filled_orders = acc.attr.filled_orders.saturating_add(1);
    } else {
        acc.attr.partial_fill_orders = acc.attr.partial_fill_orders.saturating_add(1);
    }
    let signed_fill_qty = match side {
        BookSide::Buy => res.filled_qty,
        BookSide::Sell => -res.filled_qty,
    };
    if let Some(sh_slot) = shares.get_mut(ord_idx) {
        let updated = *sh_slot + signed_fill_qty;
        *sh_slot = if allow_short {
            if updated.abs() <= EPS { 0.0 } else { updated }
        } else {
            let clamped = updated.max(0.0);
            if clamped <= EPS { 0.0 } else { clamped }
        };
    }
    let is_buy = side == BookSide::Buy;
    let fee = compute_fill_cost(
        res.filled_notional,
        is_buy,
        comm_rate,
        extra_rate,
        min_commission,
    );
    // Cash accounting: cash -= signed_fill_qty * fill_px * mult + fill_cost.
    if is_buy {
        acc.avail_cash -= res.filled_notional + fee;
    } else {
        acc.avail_cash += res.filled_notional - fee;
    }
    let cash_eps = cash_ref_scale * 1e-12;
    if acc.avail_cash.abs() <= cash_eps {
        acc.avail_cash = 0.0;
    }
    acc.total_traded_notional += res.filled_notional;
    acc.filled_notional_sum += res.filled_notional;
    acc.weighted_spread += res.spread_bps * res.filled_notional;
    acc.weighted_impact += res.impact_bps * res.filled_notional;
    acc.weighted_total += res.total_bps * res.filled_notional;
}

#[allow(clippy::too_many_arguments)]
fn plan_rebalance_order(
    idx: usize,
    route_sym: String,
    has_session: bool,
    ref_px: f64,
    mult: f64,
    cur_shares: f64,
    tgt_val: f64,
    cap_val: Option<f64>,
    can_buy: bool,
    can_sell: bool,
    allow_short: bool,
    lot_size: Option<f64>,
    lot_rounding: LotRoundingPolicy,
    sell_orders: &mut Vec<PlannedOrder>,
    buy_orders: &mut Vec<PlannedOrder>,
) {
    let unit_px = ref_px * mult;
    if !unit_px.is_finite() || unit_px <= EPS {
        return;
    }
    let cur_val = cur_shares * unit_px;
    let delta_val = tgt_val - cur_val;
    if delta_val.abs() <= 1e-9 {
        return;
    }

    if delta_val < 0.0 {
        if !can_sell {
            return;
        }
        if !allow_short && cur_shares <= EPS {
            return;
        }
        let (qty, is_full_close) = if allow_short {
            if tgt_val.abs() <= 1e-9 {
                (cur_shares.max(0.0), true)
            } else if let Some(lot) = lot_size.filter(|l| l.is_finite() && *l > EPS) {
                let raw_tgt_lots = tgt_val / (unit_px * lot);
                let rounded_lots = match lot_rounding {
                    LotRoundingPolicy::Floor | LotRoundingPolicy::GreedyTopup => {
                        raw_tgt_lots.trunc()
                    }
                    LotRoundingPolicy::Nearest => raw_tgt_lots.round(),
                };
                let tgt_shares = rounded_lots * lot;
                let sell_q = (cur_shares - tgt_shares).max(0.0);
                (sell_q, tgt_shares.abs() <= EPS)
            } else {
                (-delta_val / unit_px, false)
            }
        } else {
            let raw_qty = (-delta_val / unit_px).min(cur_shares);
            if tgt_val <= 1e-9 {
                (cur_shares, true)
            } else {
                (
                    round_order_qty(raw_qty, lot_size, lot_rounding, cur_shares),
                    false,
                )
            }
        };
        if qty > EPS {
            sell_orders.push(PlannedOrder {
                idx,
                route_sym,
                has_session,
                ref_px,
                mult,
                qty,
                tgt_val,
                cur_val,
                cap_val,
                is_full_close,
            });
        }
    } else {
        if !can_buy {
            return;
        }
        let eff_tgt_val = match cap_val {
            Some(cap) => {
                if allow_short {
                    tgt_val.min(cap)
                } else {
                    tgt_val.min(cap.max(0.0))
                }
            }
            None => tgt_val,
        };
        let eff_delta_val = eff_tgt_val - cur_val;
        if eff_delta_val <= 1e-9 {
            return;
        }
        let (qty, is_full_close) = if allow_short {
            if eff_tgt_val.abs() <= 1e-9 && cur_shares < -EPS {
                (-cur_shares, true)
            } else if let Some(lot) = lot_size.filter(|l| l.is_finite() && *l > EPS) {
                let raw_tgt_lots = eff_tgt_val / (unit_px * lot);
                let rounded_lots = match lot_rounding {
                    LotRoundingPolicy::Floor | LotRoundingPolicy::GreedyTopup => {
                        raw_tgt_lots.trunc()
                    }
                    LotRoundingPolicy::Nearest => raw_tgt_lots.round(),
                };
                let tgt_shares = rounded_lots * lot;
                let buy_q = (tgt_shares - cur_shares).max(0.0);
                (buy_q, tgt_shares.abs() <= EPS)
            } else {
                (eff_delta_val / unit_px, false)
            }
        } else {
            let max_buy_qty = match cap_val {
                Some(cap) => ((cap.max(0.0) + 1e-9 - cur_val).max(0.0)) / unit_px,
                None => f64::INFINITY,
            };
            let raw_qty = eff_delta_val / unit_px;
            (
                round_order_qty(raw_qty, lot_size, lot_rounding, max_buy_qty),
                false,
            )
        };
        if qty > EPS {
            buy_orders.push(PlannedOrder {
                idx,
                route_sym,
                has_session,
                ref_px,
                mult,
                qty,
                tgt_val: eff_tgt_val,
                cur_val,
                cap_val,
                is_full_close,
            });
        }
    }
}

/// Execute a single day's rebalance against an immutable, cutoff-pruned [`IntradayMatchIndex`].
///
/// Mutates `req.shares` in place, conserves non-negative cash (`new_cash >= 0`), fails closed
/// (0 fill, recorded as unfilled) for any symbol lacking intraday data on `req.exec_date`, and
/// returns exact notional-weighted spread/impact/slippage attribution.
pub fn execute_intraday_rebalance_step(
    index: &IntradayMatchIndex,
    req: IntradayDayExecutionRequest<'_>,
) -> Result<IntradayDayExecutionResult, LabError> {
    execute_intraday_rebalance_step_with_options(index, req, IntradayStepOptions::default())
}

/// Execute a single day's rebalance with full AF-114 (signed long/short), AF-119 (contract
/// multipliers), AF-130 (dominant-contract routing + two-leg roll-day execution), and AF-134
/// (brokerage-only minimum commission floor) support.
pub fn execute_intraday_rebalance_step_with_options(
    index: &IntradayMatchIndex,
    req: IntradayDayExecutionRequest<'_>,
    mut opts: IntradayStepOptions<'_>,
) -> Result<IntradayDayExecutionResult, LabError> {
    let n = req.symbols.len();
    if req.shares.len() != n
        || req.target_vals.len() != n
        || req.fallback_exec_px.len() != n
        || req.can_buy.len() != n
        || req.can_sell.len() != n
    {
        return Err(LabError::Internal(format!(
            "execute_intraday_rebalance_step slice length mismatch: symbols={n}, shares={}, target_vals={}, fallback_exec_px={}, can_buy={}, can_sell={}",
            req.shares.len(),
            req.target_vals.len(),
            req.fallback_exec_px.len(),
            req.can_buy.len(),
            req.can_sell.len(),
        )));
    }
    if let Some(caps) = req.max_vals
        && caps.len() != n
    {
        return Err(LabError::Internal(format!(
            "execute_intraday_rebalance_step max_vals length {} != symbols length {n}",
            caps.len()
        )));
    }
    if let Some(mults) = opts.contract_multipliers {
        if mults.len() != n {
            return Err(LabError::Internal(format!(
                "execute_intraday_rebalance_step contract_multipliers length {} != symbols length {n}",
                mults.len()
            )));
        }
        if let Some((i, m)) = mults
            .iter()
            .enumerate()
            .find(|(_, m)| !m.is_finite() || **m <= 0.0)
        {
            return Err(LabError::Internal(format!(
                "execute_intraday_rebalance_step contract_multipliers[{i}] must be finite positive (got {m})"
            )));
        }
    }
    if let Some(rs) = opts.routing_symbols
        && rs.len() != n
    {
        return Err(LabError::Internal(format!(
            "execute_intraday_rebalance_step routing_symbols length {} != symbols length {n}",
            rs.len()
        )));
    }
    if let Some(ref hc) = opts.held_contract
        && hc.len() != n
    {
        return Err(LabError::Internal(format!(
            "execute_intraday_rebalance_step held_contract length {} != symbols length {n}",
            hc.len()
        )));
    }
    if !req.cash.is_finite() {
        return Err(LabError::Internal(format!(
            "execute_intraday_rebalance_step requires finite cash (got {})",
            req.cash
        )));
    }
    if !req.buy_fee_rate.is_finite()
        || req.buy_fee_rate < 0.0
        || !req.sell_fee_rate.is_finite()
        || req.sell_fee_rate < 0.0
    {
        return Err(LabError::Internal(format!(
            "execute_intraday_rebalance_step requires non-negative finite fee rates (buy={}, sell={})",
            req.buy_fee_rate, req.sell_fee_rate
        )));
    }
    if !opts.min_commission.is_finite() || opts.min_commission < 0.0 {
        return Err(LabError::Internal(format!(
            "execute_intraday_rebalance_step requires non-negative finite min_commission (got {})",
            opts.min_commission
        )));
    }
    if !opts.buy_extra_rate.is_finite()
        || opts.buy_extra_rate < 0.0
        || !opts.sell_extra_rate.is_finite()
        || opts.sell_extra_rate < 0.0
    {
        return Err(LabError::Internal(format!(
            "execute_intraday_rebalance_step requires non-negative finite extra rates (buy={}, sell={})",
            opts.buy_extra_rate, opts.sell_extra_rate
        )));
    }
    let buy_comm_rate = opts.buy_commission_rate.unwrap_or(req.buy_fee_rate);
    let sell_comm_rate = opts.sell_commission_rate.unwrap_or(req.sell_fee_rate);
    if !buy_comm_rate.is_finite()
        || buy_comm_rate < 0.0
        || !sell_comm_rate.is_finite()
        || sell_comm_rate < 0.0
    {
        return Err(LabError::Internal(format!(
            "execute_intraday_rebalance_step requires non-negative finite commission rates (buy={buy_comm_rate}, sell={sell_comm_rate})"
        )));
    }
    let buy_extra_rate = opts.buy_extra_rate;
    let sell_extra_rate = opts.sell_extra_rate;
    let min_commission = opts.min_commission;
    let allow_short = opts.allow_short;

    let exec_ymd = NaiveDate::try_from(req.exec_date)
        .map(naive_date_to_ymd_i32)
        .map_err(|e| LabError::Internal(format!("intraday: invalid exec_date: {e}")))?;
    if exec_ymd > index.cutoff_ymd {
        return Err(LabError::Lookahead {
            detail: format!(
                "intraday execution date {exec_ymd} exceeds index cutoff {}",
                index.cutoff_ymd
            ),
        });
    }

    let mult_at = |i: usize| -> f64 { opts.contract_multipliers.map_or(1.0, |m| m[i]) };
    let active_syms: Vec<String> = (0..n)
        .map(|i| {
            opts.routing_symbols
                .and_then(|rs| rs.get(i).and_then(|s| s.as_deref()))
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| req.symbols[i].as_str())
                .to_string()
        })
        .collect();

    let mut acc = ExecStepAcc {
        avail_cash: req.cash,
        ..ExecStepAcc::default()
    };
    let cash_ref_scale = req.cash.abs().max(1.0);
    let mut matched_sessions_set: HashSet<String> = HashSet::new();
    let mut sell_orders: Vec<PlannedOrder> = Vec::new();
    let mut buy_orders: Vec<PlannedOrder> = Vec::new();
    let mut roll_unclosed = vec![false; n];

    // Phase 0 (AF-130): Two-leg roll-day execution — Leg 1 closes existing position on the old
    // contract's L1/LOB book before Leg 2 opens the target position on today's active contract.
    for i in 0..n {
        let raw_sh = req.shares.get(i).copied().unwrap_or(0.0);
        let cur_shares = if !raw_sh.is_finite() {
            0.0
        } else if allow_short {
            raw_sh
        } else {
            raw_sh.max(0.0)
        };
        let active_sym = &active_syms[i];
        let old_sym_opt: Option<String> = opts
            .held_contract
            .as_ref()
            .and_then(|hc| hc.get(i).and_then(|s| s.as_ref()))
            .filter(|old| old.as_str() != active_sym.as_str())
            .cloned();

        let mult = mult_at(i);
        let fallback_px = req.fallback_exec_px.get(i).copied().unwrap_or(f64::NAN);

        if cur_shares.abs() > EPS
            && let Some(old_sym) = old_sym_opt
        {
            let (has_old_session, old_ref_px_opt) =
                session_ref_price(index, exec_ymd, &old_sym, req.exec_field, fallback_px);
            if has_old_session {
                matched_sessions_set.insert(old_sym.clone());
            }
            let close_side = if cur_shares > 0.0 {
                BookSide::Sell
            } else {
                BookSide::Buy
            };
            let close_allowed = match close_side {
                BookSide::Sell => req.can_sell.get(i).copied().unwrap_or(false),
                BookSide::Buy => req.can_buy.get(i).copied().unwrap_or(false),
            };
            if close_allowed {
                let close_qty = cur_shares.abs();
                let intended_px = old_ref_px_opt.unwrap_or(0.0);
                acc.intended_notional_sum += close_qty * intended_px * mult;
                acc.attr.total_orders = acc.attr.total_orders.saturating_add(1);
                let leg1_avail_cash = match close_side {
                    BookSide::Sell => f64::INFINITY,
                    BookSide::Buy => {
                        if allow_short {
                            f64::INFINITY
                        } else {
                            acc.avail_cash
                        }
                    }
                };
                let (comm_r, extra_r) = match close_side {
                    BookSide::Buy => (buy_comm_rate, buy_extra_rate),
                    BookSide::Sell => (sell_comm_rate, sell_extra_rate),
                };
                let res = match_single_order(
                    index,
                    exec_ymd,
                    &old_sym,
                    has_old_session,
                    close_side,
                    close_qty,
                    req.exec_field,
                    leg1_avail_cash,
                    buy_comm_rate,
                    buy_extra_rate,
                    min_commission,
                    mult,
                    None, // Full close of expiring contract avoids odd-lot residual
                );
                apply_order_fill_to_acc(
                    close_side,
                    i,
                    close_qty,
                    res,
                    req.shares,
                    &mut acc,
                    allow_short,
                    comm_r,
                    extra_r,
                    min_commission,
                    cash_ref_scale,
                );
            }

            let rem_shares = req.shares.get(i).copied().unwrap_or(0.0);
            if rem_shares.abs() > EPS {
                // Fail-closed: old contract was not fully closed, so retain old_sym and do not
                // open overlapping Leg 2 exposure in the single per-product share slot.
                roll_unclosed[i] = true;
                continue;
            }
            if let Some(sh_slot) = req.shares.get_mut(i) {
                *sh_slot = 0.0;
            }
            if let Some(ref mut hc) = opts.held_contract
                && let Some(slot) = hc.get_mut(i)
            {
                *slot = None;
            }
        }

        // Plan normal rebalance order (or Leg 2 roll-open from 0.0 shares) on `active_sym`.
        let post_roll_sh = req.shares.get(i).copied().unwrap_or(0.0);
        let eff_shares = if !post_roll_sh.is_finite() {
            0.0
        } else if allow_short {
            post_roll_sh
        } else {
            post_roll_sh.max(0.0)
        };
        let (has_session, ref_px_opt) =
            session_ref_price(index, exec_ymd, active_sym, req.exec_field, fallback_px);
        let Some(ref_px) = ref_px_opt else {
            continue;
        };
        if has_session {
            matched_sessions_set.insert(active_sym.clone());
        }

        let raw_tgt = req.target_vals.get(i).copied().unwrap_or(0.0);
        let tgt_val = if !raw_tgt.is_finite() {
            0.0
        } else if allow_short {
            raw_tgt
        } else {
            raw_tgt.max(0.0)
        };
        let cap_val = req
            .max_vals
            .and_then(|caps| caps.get(i).copied())
            .filter(|c| c.is_finite());

        plan_rebalance_order(
            i,
            active_sym.clone(),
            has_session,
            ref_px,
            mult,
            eff_shares,
            tgt_val,
            cap_val,
            req.can_buy.get(i).copied().unwrap_or(false),
            req.can_sell.get(i).copied().unwrap_or(false),
            allow_short,
            req.lot_size,
            req.lot_rounding,
            &mut sell_orders,
            &mut buy_orders,
        );
    }

    let run_sells = |sells: &[PlannedOrder], shares: &mut [f64], acc: &mut ExecStepAcc| {
        for ord in sells {
            let intended_notional = ord.qty * ord.ref_px * ord.mult;
            acc.intended_notional_sum += intended_notional;
            acc.attr.total_orders = acc.attr.total_orders.saturating_add(1);

            let eff_sell_lot = if ord.is_full_close {
                None
            } else {
                req.lot_size
            };
            let res = match_single_order(
                index,
                exec_ymd,
                &ord.route_sym,
                ord.has_session,
                BookSide::Sell,
                ord.qty,
                req.exec_field,
                f64::INFINITY,
                0.0,
                0.0,
                0.0,
                ord.mult,
                eff_sell_lot,
            );
            apply_order_fill_to_acc(
                BookSide::Sell,
                ord.idx,
                ord.qty,
                res,
                shares,
                acc,
                allow_short,
                sell_comm_rate,
                sell_extra_rate,
                min_commission,
                cash_ref_scale,
            );
        }
    };

    let run_buys = |buys: &mut [PlannedOrder], shares: &mut [f64], acc: &mut ExecStepAcc| {
        // Optional GreedyTopup 1-lot allocation (long-only cash conservation mode).
        if !allow_short
            && req.lot_rounding == LotRoundingPolicy::GreedyTopup
            && let Some(lot) = req.lot_size.filter(|l| l.is_finite() && *l > EPS)
            && acc.avail_cash > EPS
        {
            let planned_cash: f64 = buys
                .iter()
                .map(|o| {
                    let n_val = o.qty * o.ref_px * o.mult;
                    n_val
                        + compute_fill_cost(
                            n_val,
                            true,
                            buy_comm_rate,
                            buy_extra_rate,
                            min_commission,
                        )
                })
                .sum();
            let mut extra_cash = (acc.avail_cash - planned_cash).max(0.0);
            loop {
                let mut best_pos: Option<usize> = None;
                let mut best_deficit = 0.0_f64;
                let mut best_lot_cost = 0.0_f64;
                for (pos, ord) in buys.iter().enumerate() {
                    let unit_px = ord.ref_px * ord.mult;
                    let old_n = ord.qty * unit_px;
                    let new_n = (ord.qty + lot) * unit_px;
                    let old_fee = compute_fill_cost(
                        old_n,
                        true,
                        buy_comm_rate,
                        buy_extra_rate,
                        min_commission,
                    );
                    let new_fee = compute_fill_cost(
                        new_n,
                        true,
                        buy_comm_rate,
                        buy_extra_rate,
                        min_commission,
                    );
                    let lot_cost = lot * unit_px + (new_fee - old_fee).max(0.0);
                    if lot_cost > extra_cash + 1e-9 {
                        continue;
                    }
                    let next_val = ord.cur_val + new_n;
                    if let Some(cap) = ord.cap_val
                        && next_val > cap + 1e-9
                    {
                        continue;
                    }
                    let deficit = ord.tgt_val - (ord.cur_val + old_n);
                    if deficit > best_deficit + 1e-9 {
                        best_deficit = deficit;
                        best_pos = Some(pos);
                        best_lot_cost = lot_cost;
                    }
                }
                let Some(pos) = best_pos else {
                    break;
                };
                if let Some(ord) = buys.get_mut(pos) {
                    ord.qty += lot;
                    extra_cash = (extra_cash - best_lot_cost).max(0.0);
                } else {
                    break;
                }
            }
        }

        for ord in buys.iter() {
            let intended_notional = ord.qty * ord.ref_px * ord.mult;
            acc.intended_notional_sum += intended_notional;
            acc.attr.total_orders = acc.attr.total_orders.saturating_add(1);

            let buy_avail_cash = if allow_short {
                f64::INFINITY
            } else {
                acc.avail_cash
            };
            let eff_buy_lot = if ord.is_full_close {
                None
            } else {
                req.lot_size
            };
            let res = match_single_order(
                index,
                exec_ymd,
                &ord.route_sym,
                ord.has_session,
                BookSide::Buy,
                ord.qty,
                req.exec_field,
                buy_avail_cash,
                buy_comm_rate,
                buy_extra_rate,
                min_commission,
                ord.mult,
                eff_buy_lot,
            );
            apply_order_fill_to_acc(
                BookSide::Buy,
                ord.idx,
                ord.qty,
                res,
                shares,
                acc,
                allow_short,
                buy_comm_rate,
                buy_extra_rate,
                min_commission,
                cash_ref_scale,
            );
        }
    };

    if req.sell_before_buy {
        run_sells(&sell_orders, req.shares, &mut acc);
        run_buys(&mut buy_orders, req.shares, &mut acc);
    } else {
        run_buys(&mut buy_orders, req.shares, &mut acc);
        run_sells(&sell_orders, req.shares, &mut acc);
    }

    // Update held_contract tracker for all assets whose roll did not fail to close.
    if let Some(hc) = opts.held_contract {
        for i in 0..n {
            if roll_unclosed[i] {
                continue;
            }
            let sh = req.shares.get(i).copied().unwrap_or(0.0);
            if sh.abs() > EPS {
                if let Some(slot) = hc.get_mut(i) {
                    *slot = Some(active_syms[i].clone());
                }
            } else {
                if let Some(sh_slot) = req.shares.get_mut(i) {
                    *sh_slot = 0.0;
                }
                if let Some(slot) = hc.get_mut(i) {
                    *slot = None;
                }
            }
        }
    }

    let cash_eps = cash_ref_scale * 1e-12;
    if acc.avail_cash.abs() <= cash_eps {
        acc.avail_cash = 0.0;
    }

    let mut attr = acc.attr;
    attr.total_intended_notional = acc.intended_notional_sum;
    attr.total_filled_notional = acc.filled_notional_sum;
    attr.fill_rate = if acc.intended_notional_sum <= EPS {
        1.0
    } else {
        (acc.filled_notional_sum / acc.intended_notional_sum).clamp(0.0, 1.0)
    };
    attr.unfilled_ratio = (1.0 - attr.fill_rate).clamp(0.0, 1.0);
    if acc.filled_notional_sum > EPS {
        attr.spread_cost_bps = acc.weighted_spread / acc.filled_notional_sum;
        attr.market_impact_bps = acc.weighted_impact / acc.filled_notional_sum;
        attr.total_slippage_bps = acc.weighted_total / acc.filled_notional_sum;
    }
    attr.matched_sessions = matched_sessions_set.len();

    Ok(IntradayDayExecutionResult {
        new_cash: acc.avail_cash,
        total_traded_notional: acc.total_traded_notional,
        attribution: attr,
    })
}

/// Multi-day intraday replay engine supporting signed long/short settlement (`AF-114`),
/// contract multipliers (`AF-119`), dominant-contract routing + two-leg roll-day execution
/// (`AF-130`), and brokerage-only minimum commission floors (`AF-134`).
pub fn run_intraday_replay(
    index: &IntradayMatchIndex,
    cfg: &IntradayReplayConfig<'_>,
) -> Result<IntradayReplayResult, LabError> {
    let n_dates = cfg.dates.len();
    let n_assets = cfg.symbols.len();
    if n_dates == 0 || n_assets == 0 {
        return Err(LabError::Internal("run_intraday_replay: empty axes".into()));
    }
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| LabError::Internal("run_intraday_replay: D*N overflow".into()))?;
    if cfg.close.len() != cells
        || cfg.fallback_exec_px.len() != cells
        || cfg.can_buy.len() != cells
        || cfg.can_sell.len() != cells
        || cfg.target_weights.len() != cells
    {
        return Err(LabError::Internal(
            "run_intraday_replay: market/target plane shape mismatch".into(),
        ));
    }
    if cfg.buy_commission_rates.len() != n_dates
        || cfg.sell_commission_rates.len() != n_dates
        || cfg.buy_extra_rates.len() != n_dates
        || cfg.sell_extra_rates.len() != n_dates
    {
        return Err(LabError::Internal(
            "run_intraday_replay: per-day fee rate vector length mismatch".into(),
        ));
    }
    if let Some(rs) = cfg.routing_symbols
        && rs.len() != cells
    {
        return Err(LabError::Internal(format!(
            "run_intraday_replay: routing_symbols length {} != D*N ({cells})",
            rs.len()
        )));
    }
    if let Some(skip) = cfg.skip_rebalance
        && skip.len() != n_dates
    {
        return Err(LabError::Internal(format!(
            "run_intraday_replay: skip_rebalance length {} != n_dates ({n_dates})",
            skip.len()
        )));
    }
    if !cfg.booksize.is_finite() || cfg.booksize <= 0.0 {
        return Err(LabError::Internal(format!(
            "run_intraday_replay: booksize must be finite positive (got {})",
            cfg.booksize
        )));
    }
    if let Some(mults) = cfg.contract_multipliers {
        if mults.len() != n_assets {
            return Err(LabError::Internal(
                "run_intraday_replay: contract_multipliers length mismatch".into(),
            ));
        }
        if mults.iter().any(|m| !m.is_finite() || *m <= 0.0) {
            return Err(LabError::Internal(
                "run_intraday_replay: contract_multipliers must be finite positive".into(),
            ));
        }
    }

    let mult_at = |i: usize| -> f64 {
        cfg.contract_multipliers
            .and_then(|m| m.get(i).copied())
            .unwrap_or(1.0)
    };
    let mut shares = vec![0.0_f64; n_assets];
    let mut last_px = vec![f64::NAN; n_assets];
    let mut held_contract: Vec<Option<String>> = vec![None; n_assets];
    let mut cash = cfg.booksize;
    let mut bankrupt = false;
    let mut prev_nav = cfg.booksize;

    let mut nav = Vec::with_capacity(n_dates);
    let mut returns = Vec::with_capacity(n_dates);
    let mut pnl = Vec::with_capacity(n_dates);
    let mut turnover = Vec::with_capacity(n_dates);
    let mut cash_ratio = Vec::with_capacity(n_dates);
    let mut n_holdings = Vec::with_capacity(n_dates);
    let mut realized_weights = vec![0.0_f64; cells];
    let mut attribution = IntradayExecutionAttribution::default();
    let mut target_vals = vec![0.0_f64; n_assets];

    for t in 0..n_dates {
        let row_off = t * n_assets;
        let c_row = cfg.close.get(row_off..row_off + n_assets).ok_or_else(|| {
            LabError::Internal("run_intraday_replay: close row out of bounds".into())
        })?;
        let fb_row = cfg
            .fallback_exec_px
            .get(row_off..row_off + n_assets)
            .ok_or_else(|| {
                LabError::Internal("run_intraday_replay: fallback_exec_px row out of bounds".into())
            })?;
        let cb_row = cfg
            .can_buy
            .get(row_off..row_off + n_assets)
            .ok_or_else(|| {
                LabError::Internal("run_intraday_replay: can_buy row out of bounds".into())
            })?;
        let cs_row = cfg
            .can_sell
            .get(row_off..row_off + n_assets)
            .ok_or_else(|| {
                LabError::Internal("run_intraday_replay: can_sell row out of bounds".into())
            })?;
        let tw_row = cfg
            .target_weights
            .get(row_off..row_off + n_assets)
            .ok_or_else(|| {
                LabError::Internal("run_intraday_replay: target_weights row out of bounds".into())
            })?;

        for (lp, &c) in last_px.iter_mut().zip(c_row.iter()) {
            if c.is_finite() && c > 0.0 {
                *lp = c;
            }
        }

        if bankrupt {
            nav.push(0.0);
            returns.push(0.0);
            pnl.push(0.0);
            turnover.push(0.0);
            cash_ratio.push(0.0);
            n_holdings.push(0);
            prev_nav = 0.0;
            continue;
        }

        let skip_today = cfg
            .skip_rebalance
            .and_then(|s| s.get(t).copied())
            .unwrap_or(false);
        let mut traded_notional = 0.0_f64;

        if t >= cfg.warmup_days && !skip_today {
            let mut pre_hold = 0.0_f64;
            for (i, ((&fb_i, &lp_i), &sh_i)) in fb_row.iter().zip(&last_px).zip(&shares).enumerate()
            {
                let mark_px = if fb_i.is_finite() && fb_i > 0.0 {
                    fb_i
                } else if lp_i.is_finite() && lp_i > 0.0 {
                    lp_i
                } else {
                    0.0
                };
                if sh_i.abs() > EPS && mark_px > 0.0 {
                    pre_hold += sh_i * mark_px * mult_at(i);
                }
            }
            let exec_eq = cash + pre_hold;
            if exec_eq <= 0.0 {
                bankrupt = true;
                shares.fill(0.0);
                held_contract.fill(None);
                cash = 0.0;
                nav.push(0.0);
                pnl.push(-prev_nav);
                returns.push(if prev_nav > EPS { -1.0 } else { 0.0 });
                turnover.push(0.0);
                cash_ratio.push(0.0);
                n_holdings.push(0);
                prev_nav = 0.0;
                continue;
            }
            for (i, ((((&fb_i, &lp_i), &sh_i), &tw_i), tv_slot)) in fb_row
                .iter()
                .zip(&last_px)
                .zip(&shares)
                .zip(tw_row)
                .zip(&mut target_vals)
                .enumerate()
            {
                let mark_px = if fb_i.is_finite() && fb_i > 0.0 {
                    fb_i
                } else if lp_i.is_finite() && lp_i > 0.0 {
                    lp_i
                } else {
                    0.0
                };
                let cur_val = if mark_px > 0.0 {
                    sh_i * mark_px * mult_at(i)
                } else {
                    0.0
                };
                let cur_w = cur_val / exec_eq;
                let tgt_w = if !tw_i.is_finite() {
                    0.0
                } else if cfg.allow_short {
                    tw_i
                } else {
                    tw_i.max(0.0)
                };
                let must_exit = tgt_w.abs() <= EPS && cur_w.abs() > EPS;
                if cfg.min_trade_delta > 0.0
                    && !must_exit
                    && (tgt_w - cur_w).abs() < cfg.min_trade_delta
                {
                    *tv_slot = cur_val;
                } else {
                    *tv_slot = tgt_w * exec_eq;
                }
            }
            let day_routing = cfg
                .routing_symbols
                .and_then(|rs| rs.get(row_off..row_off + n_assets));
            let exec_date = cfg.dates.get(t).copied().ok_or_else(|| {
                LabError::Internal("run_intraday_replay: date index out of bounds".into())
            })?;
            let buy_comm = cfg.buy_commission_rates.get(t).copied().unwrap_or(0.0);
            let sell_comm = cfg.sell_commission_rates.get(t).copied().unwrap_or(0.0);
            let buy_extra = cfg.buy_extra_rates.get(t).copied().unwrap_or(0.0);
            let sell_extra = cfg.sell_extra_rates.get(t).copied().unwrap_or(0.0);
            let day_res = execute_intraday_rebalance_step_with_options(
                index,
                IntradayDayExecutionRequest {
                    exec_date,
                    symbols: cfg.symbols,
                    shares: &mut shares,
                    cash,
                    target_vals: &target_vals,
                    fallback_exec_px: fb_row,
                    can_buy: cb_row,
                    can_sell: cs_row,
                    buy_fee_rate: buy_comm + buy_extra,
                    sell_fee_rate: sell_comm + sell_extra,
                    lot_size: cfg.lot_size,
                    lot_rounding: cfg.lot_rounding,
                    sell_before_buy: cfg.sell_before_buy,
                    max_vals: None,
                    exec_field: cfg.exec_field,
                },
                IntradayStepOptions {
                    allow_short: cfg.allow_short,
                    contract_multipliers: cfg.contract_multipliers,
                    min_commission: cfg.min_commission,
                    buy_commission_rate: Some(buy_comm),
                    sell_commission_rate: Some(sell_comm),
                    buy_extra_rate: buy_extra,
                    sell_extra_rate: sell_extra,
                    routing_symbols: day_routing,
                    held_contract: Some(&mut held_contract),
                },
            )?;
            cash = day_res.new_cash;
            traded_notional = day_res.total_traded_notional;
            merge_attribution(&mut attribution, &day_res.attribution);
        }

        // EOD mark-to-market: equity = cash + sum(shares[i] * close[i] * mult[i]).
        let mut eod_hold = 0.0_f64;
        let mut active_cnt = 0usize;
        let rw_row = realized_weights
            .get_mut(row_off..row_off + n_assets)
            .ok_or_else(|| {
                LabError::Internal("run_intraday_replay: realized_weights row out of bounds".into())
            })?;
        for (i, (((&sh_i, &c_i), &lp_i), rw_slot)) in shares
            .iter()
            .zip(c_row)
            .zip(&last_px)
            .zip(rw_row.iter_mut())
            .enumerate()
        {
            if sh_i.abs() > EPS {
                let mpx = if c_i.is_finite() && c_i > 0.0 {
                    c_i
                } else {
                    lp_i
                };
                if mpx.is_finite() && mpx > 0.0 {
                    let v = sh_i * mpx * mult_at(i);
                    eod_hold += v;
                    active_cnt += 1;
                    *rw_slot = v;
                }
            }
        }
        let mut equity = cash + eod_hold;
        if equity <= 0.0 {
            bankrupt = true;
            shares.fill(0.0);
            held_contract.fill(None);
            cash = 0.0;
            equity = 0.0;
            active_cnt = 0;
            rw_row.fill(0.0);
        } else {
            for rw in rw_row.iter_mut() {
                *rw /= equity;
            }
        }
        nav.push(equity);
        n_holdings.push(active_cnt);
        cash_ratio.push(if equity > EPS { cash / equity } else { 0.0 });
        pnl.push(equity - prev_nav);
        returns.push(if prev_nav > EPS {
            equity / prev_nav - 1.0
        } else {
            0.0
        });
        turnover.push(if prev_nav > EPS {
            traded_notional / prev_nav
        } else {
            0.0
        });
        prev_nav = equity;
    }

    Ok(IntradayReplayResult {
        nav,
        returns,
        pnl,
        turnover,
        cash_ratio,
        n_holdings,
        realized_weights,
        held_contract,
        attribution,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot_index_from_map(
        cutoff: Date,
        entries: Vec<(Date, &str, Vec<SnapshotBookEvent>)>,
    ) -> IntradayMatchIndex {
        let mut map = BTreeMap::new();
        for (d, sym, evts) in entries {
            map.insert((try_date_to_ymd_i32(d).unwrap(), sym.to_string()), evts);
        }
        IntradayMatchIndex {
            cutoff_ymd: try_date_to_ymd_i32(cutoff).unwrap(),
            payload: MatchIndexPayload::Snapshot(map),
        }
    }

    fn simple_snap(bid: f64, ask: f64, qty: f64) -> SnapshotBookEvent {
        SnapshotBookEvent {
            timestamp_us: 1_000,
            seq: 0,
            bids: vec![PriceLevel { price: bid, qty }],
            asks: vec![PriceLevel { price: ask, qty }],
            last_px: Some(0.5 * (bid + ask)),
            limit_up: None,
            limit_down: None,
        }
    }

    #[test]
    fn af114_af119_signed_short_settlement_multiplier_and_bankruptcy_freeze() {
        let d0 = Date::from_civil(2024, 3, 1).unwrap();
        let d1 = Date::from_civil(2024, 3, 4).unwrap();
        let d2 = Date::from_civil(2024, 3, 5).unwrap();
        let idx = snapshot_index_from_map(
            d2,
            vec![
                (d0, "IF", vec![simple_snap(100.0, 100.0, 100.0)]),
                (d1, "IF", vec![simple_snap(100.0, 100.0, 100.0)]),
                (d2, "IF", vec![simple_snap(250.0, 250.0, 100.0)]),
            ],
        );

        let symbols = vec!["IF".to_string()];
        let mults = [10.0];
        // Day 0: warmup; Day 1: short -1.0 weight (10 contracts @ 100 * 10 = -10_000 notional);
        // Day 1 close drops to 90 -> profit +1_000 (equity = 11_000, realized_w = -9000/11000).
        // Day 2 close spikes to 250 -> equity = 20_000 - 25_000 = -5_000 <= 0 -> bankruptcy freeze at 0.0.
        let cfg = IntradayReplayConfig {
            dates: &[d0, d1, d2],
            symbols: &symbols,
            close: &[100.0, 90.0, 250.0],
            fallback_exec_px: &[100.0, 100.0, 250.0],
            can_buy: &[true; 3],
            can_sell: &[true; 3],
            target_weights: &[0.0, -1.0, -1.0],
            booksize: 10_000.0,
            warmup_days: 1,
            allow_short: true,
            contract_multipliers: Some(&mults),
            routing_symbols: None,
            buy_commission_rates: &[0.0; 3],
            sell_commission_rates: &[0.0; 3],
            buy_extra_rates: &[0.0; 3],
            sell_extra_rates: &[0.0; 3],
            min_commission: 0.0,
            lot_size: Some(1.0),
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            exec_field: "open",
            min_trade_delta: 0.0,
            skip_rebalance: Some(&[false, false, true]),
        };

        let out = run_intraday_replay(&idx, &cfg).unwrap();
        assert!((out.nav[0] - 10_000.0).abs() < 1e-9);
        assert!((out.nav[1] - 11_000.0).abs() < 1e-9);
        assert!((out.realized_weights[1] - (-9_000.0 / 11_000.0)).abs() < 1e-9);
        assert_eq!(out.nav[2], 0.0);
        assert_eq!(out.realized_weights[2], 0.0);
        assert_eq!(out.n_holdings[2], 0);
    }

    #[test]
    fn af134_min_commission_floor_isolated_from_statutory_tax() {
        let d0 = Date::from_civil(2024, 3, 1).unwrap();
        let idx = snapshot_index_from_map(
            d0,
            vec![(d0, "000001.SZ", vec![simple_snap(10.0, 10.0, 10_000.0)])],
        );
        let symbols = vec!["000001.SZ".to_string()];
        let mut shares = vec![100.0];
        // Sell 100 shares @ 10 = 1_000 notional.
        // Brokerage comm = 1000 * 0.00025 = 0.25 -> floored to 5.0!
        // Stamp + transfer extra = 1000 * 0.0005641 = 0.5641 (MUST NOT be swallowed by 5.0 floor).
        let res = execute_intraday_rebalance_step_with_options(
            &idx,
            IntradayDayExecutionRequest {
                exec_date: d0,
                symbols: &symbols,
                shares: &mut shares,
                cash: 10_000.0,
                target_vals: &[0.0],
                fallback_exec_px: &[10.0],
                can_buy: &[true],
                can_sell: &[true],
                buy_fee_rate: 0.00025 + 0.0000641,
                sell_fee_rate: 0.00025 + 0.0005641,
                lot_size: Some(100.0),
                lot_rounding: LotRoundingPolicy::Floor,
                sell_before_buy: true,
                max_vals: None,
                exec_field: "open",
            },
            IntradayStepOptions {
                min_commission: 5.0,
                buy_commission_rate: Some(0.00025),
                sell_commission_rate: Some(0.00025),
                buy_extra_rate: 0.0000641,
                sell_extra_rate: 0.0005641,
                ..Default::default()
            },
        )
        .unwrap();
        let expected_fee = 5.0 + 1_000.0 * 0.0005641;
        assert_eq!(shares[0], 0.0);
        assert!((res.new_cash - (10_000.0 + 1_000.0 - expected_fee)).abs() < 1e-9);
    }

    #[test]
    fn af130_dominant_contract_two_leg_roll_executes_against_old_and_new_books() {
        let d0 = Date::from_civil(2024, 3, 1).unwrap();
        let d1 = Date::from_civil(2024, 3, 4).unwrap();
        let d2 = Date::from_civil(2024, 3, 5).unwrap();
        // Roll happens on d2: old contract IF2403 closes at bid=105, new contract IF2406 opens at ask=110.
        let idx = snapshot_index_from_map(
            d2,
            vec![
                (d1, "IF2403", vec![simple_snap(99.0, 100.0, 100.0)]),
                (d2, "IF2403", vec![simple_snap(105.0, 106.0, 100.0)]),
                (d2, "IF2406", vec![simple_snap(109.0, 110.0, 100.0)]),
            ],
        );
        let symbols = vec!["IF".to_string()];
        let routing = vec![
            Some("IF2403".to_string()),
            Some("IF2403".to_string()),
            Some("IF2406".to_string()),
        ];
        let mults = [10.0];
        let cfg = IntradayReplayConfig {
            dates: &[d0, d1, d2],
            symbols: &symbols,
            close: &[100.0, 105.0, 112.0],
            fallback_exec_px: &[100.0, 100.0, 105.0],
            can_buy: &[true; 3],
            can_sell: &[true; 3],
            target_weights: &[0.0, 1.0, 1.0],
            booksize: 10_000.0,
            warmup_days: 1,
            allow_short: true,
            contract_multipliers: Some(&mults),
            routing_symbols: Some(&routing),
            buy_commission_rates: &[0.0; 3],
            sell_commission_rates: &[0.0; 3],
            buy_extra_rates: &[0.0; 3],
            sell_extra_rates: &[0.0; 3],
            min_commission: 0.0,
            lot_size: Some(1.0),
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            exec_field: "open",
            min_trade_delta: 0.0,
            skip_rebalance: None,
        };
        let out = run_intraday_replay(&idx, &cfg).unwrap();
        // d1: bought 10 contracts of IF2403 @ 100 * 10 = 10_000; cash = 0.
        // d2: Leg 1 sells 10 contracts of IF2403 @ bid=105 * 10 = 10_500 -> cash = 10_500.
        //     Leg 2 opens target on IF2406 @ ask=110 * 10 = 1_100/contract -> floor(10_500 / 1_100) = 9 contracts (9_900), cash = 600.
        //     EOD MTM @ close=112 -> equity = 600 + 9 * 112 * 10 = 10_680!
        assert_eq!(out.held_contract, vec![Some("IF2406".to_string())]);
        // d1: 1 order; d2: 2 orders (Leg 1 close IF2403 + Leg 2 open IF2406) = 3 total orders.
        assert_eq!(out.attribution.total_orders, 3);
        assert_eq!(out.attribution.filled_orders, 3);
        assert!(
            (out.nav[2] - 10_680.0).abs() < 1e-6,
            "nav[2]={}",
            out.nav[2]
        );
    }
}
