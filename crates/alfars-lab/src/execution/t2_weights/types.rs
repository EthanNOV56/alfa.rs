//! Explicit-weights backtest request/report DTOs, binary market cache codec,
//! PIT lookahead checks, and request validation.

use std::path::{Path, PathBuf};

use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, Timestamp, TradingDate};
use alfars_diag::performance::BacktestSummary;
use alfars_executor::{
    FeeSchedule, LimitRule, LotRoundingPolicy, MatrixCostDecl, NavSlippageModel,
};
use serde::{Deserialize, Serialize};

use crate::Sha256Hasher as Sha256;
use crate::data::data_env::format_ymd;
use crate::error::LabError;
use crate::session::CachedMarket;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExplicitTier {
    T1,
    #[default]
    T2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExplicitMode {
    #[default]
    Auto,
    LongOnly,
    Signed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExplicitExecution {
    #[default]
    Vwap,
    Open,
    Close,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExplicitRebalance {
    #[default]
    Daily,
    Sparse {
        threshold: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExplicitSizing {
    #[default]
    Booksize,
    Nav,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExplicitWeightsRequest {
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    /// Canonical ts_code for each instrument (same order).
    pub symbols: Vec<String>,
    /// Row-major dates × instruments. Row 0 must be exact zero unless `pre_lagged == true`.
    pub weights: Vec<f64>,
    pub research_cutoff: Timestamp,
    pub booksize: f64,
    pub cost: MatrixCostDecl,
    #[serde(default)]
    pub fee_schedule: FeeSchedule,
    pub max_task_allocation_bytes: u64,
    #[serde(default)]
    pub max_threads: Option<usize>,
    /// Optional disk cache directory. When `None`, cross-process disk caching
    /// is disabled (only session in-memory market caching is used).
    #[serde(default)]
    pub cache_dir: Option<PathBuf>,
    /// Paper mode: ignore limit/suspend/delist exchange states (uses bar availability only).
    pub ignore_tradability: bool,
    pub tier: ExplicitTier,
    pub mode: ExplicitMode,
    pub execution: ExplicitExecution,
    pub rebalance: ExplicitRebalance,
    pub allow_cash: bool,
    /// Optional per-cell `NotInUniverse` participation mask from `Factor` / `StratPreview`
    /// (mirrors `scheduler.rs:6601` so cells outside the PIT universe without `stk_limit`
    /// observations, such as pre-IPO or paused/restructuring names, resolve as
    /// `OutsideParticipation` rather than tripping missing-`stk_limit` errors).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outside_participation: Option<Vec<bool>>,
    /// Sizing policy (`Booksize` fixed-notional T2 vs `Nav` explicit account compounding T3).
    #[serde(default)]
    pub sizing: ExplicitSizing,
    /// Limit-lock derivation rule when `tradable=True` on Parquet/CB panels.
    #[serde(default)]
    pub limit_rule: LimitRule,
    /// Optional integer lot size (triggers explicit account T3 execution).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lot_size: Option<usize>,
    /// Lot-rounding policy when `lot_size` is set (`floor` | `nearest` | `greedy_topup`, `AF-103`).
    #[serde(default)]
    pub lot_rounding: LotRoundingPolicy,
    /// Additional causal publish-delay sessions (`>= 0`, `AF-103`).
    #[serde(default)]
    pub extra_lag_sessions: usize,
    /// Optional liquidity-tiered impact slippage model (triggers explicit account T3 execution).
    #[serde(default)]
    pub slippage_model: NavSlippageModel,
    /// Optional panel field name for ADV when `slippage_model` is `SqrtImpact`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adv_field: Option<String>,
    /// True when weights already come from a verified `lag_sessions == 1` Rust object (`OptResult`),
    /// allowing row 0 to be active when the slice starts after the initial lag session.
    #[serde(default)]
    pub pre_lagged: bool,
    /// Optional per-day skip mask (length `n_dates`): when `true`, hold existing positions with
    /// `0.0` turnover and `0.0` transaction cost (`AF-118`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skip_rebalance: Option<Vec<bool>>,
    /// Optional per-asset contract multipliers (length `n_assets`, finite `> 0.0`) (`AF-119`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contract_multipliers: Option<Vec<f64>>,
    /// Per-fill brokerage-only minimum commission floor in account currency (`AF-134`, default `0.0`).
    #[serde(default)]
    pub min_commission: f64,
    /// Optional explicit buy-side brokerage commission rate isolated from statutory fees (`AF-134`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buy_commission_rate: Option<f64>,
    /// Optional explicit sell-side brokerage commission rate isolated from statutory fees (`AF-134`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sell_commission_rate: Option<f64>,
}

pub(super) const RESULT_SCHEMA: &str = "explicit-weights-result-v6";
pub(super) const MARKET_SCHEMA: &str = "explicit-weights-market-v6";
const SIGMA_W_TOL: f64 = 1e-6;

pub(super) fn default_turnover_convention() -> String {
    "two_sided".to_string()
}

pub(super) fn format_trading_ymd(td: TradingDate) -> String {
    Date::try_from(td)
        .map(format_ymd)
        .unwrap_or_else(|_| format!("day-{}", td.days()))
}

pub(crate) fn explicit_execution_field_name(execution: ExplicitExecution) -> &'static str {
    match execution {
        ExplicitExecution::Vwap => "vwap",
        ExplicitExecution::Open => "open",
        ExplicitExecution::Close => "close",
    }
}

/// AF-046: Enrich raw executor `(t=..., i=...)` coordinates with human-readable
/// `(date=YYYY-MM-DD, symbol=<code>, field=<exec>)` context while keeping the
/// original message intact.
pub(crate) fn enrich_executor_coords(
    err_msg: &str,
    dates: &[TradingDate],
    symbols: &[String],
    exec_field: &str,
) -> String {
    let Some(t_pos) = err_msg.find("(t=") else {
        return err_msg.to_string();
    };
    let rest = &err_msg[t_pos + 3..];
    let t_digits_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if t_digits_len == 0 {
        return err_msg.to_string();
    }
    let Ok(t_idx) = rest[..t_digits_len].parse::<usize>() else {
        return err_msg.to_string();
    };
    let after_t = &rest[t_digits_len..];
    let Some(i_rest) = after_t.strip_prefix(", i=") else {
        return err_msg.to_string();
    };
    let i_digits_len = i_rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if i_digits_len == 0 {
        return err_msg.to_string();
    }
    let Ok(i_idx) = i_rest[..i_digits_len].parse::<usize>() else {
        return err_msg.to_string();
    };
    let date_str = dates
        .get(t_idx)
        .map(|d| format_trading_ymd(*d))
        .unwrap_or_else(|| format!("t={t_idx}"));
    let sym_str = symbols
        .get(i_idx)
        .map(String::as_str)
        .unwrap_or("<unknown>");
    let inferred_field = if err_msg.contains("close must be") || err_msg.contains("close gap") {
        "close"
    } else if err_msg.contains("execution_price") {
        exec_field
    } else if err_msg.contains("sizing_price") {
        "close"
    } else {
        exec_field
    };
    format!("{err_msg} [date={date_str}, symbol={sym_str}, field={inferred_field}]")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExplicitWeightsReport {
    pub schema_version: String,
    pub dates: Vec<TradingDate>,
    pub returns: Vec<f64>,
    pub nav: Vec<f64>,
    pub pnl: Vec<f64>,
    pub turnover: Vec<f64>,
    pub summary: BacktestSummary,
    pub cache_hit: bool,
    #[serde(default = "default_turnover_convention")]
    pub turnover_convention: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_holdings: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cash_ratio: Option<Vec<f64>>,
}

pub struct MarketPanelRequest {
    pub symbols: Option<Vec<String>>,
    pub fields: Vec<String>,
    pub window: Option<DateRange>,
    pub research_cutoff: Option<Timestamp>,
    pub adjusted: bool,
    pub max_task_allocation_bytes: u64,
    pub max_threads: Option<usize>,
}

pub struct MarketPanelResult {
    pub dates: Vec<TradingDate>,
    pub codes: Vec<String>,
    /// Field name -> row-major dates × codes values (matching `codes` order).
    pub fields: Vec<(String, Vec<f64>)>,
}

pub(super) fn hex(bytes: impl AsRef<[u8]>) -> String {
    bytes.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

pub(super) fn hash_json<T: Serialize>(value: &T) -> Result<String, LabError> {
    let bytes = serde_json::to_vec(value)
        .map_err(|e| LabError::Internal(format!("explicit weights cache encode: {e}")))?;
    Ok(hex(Sha256::digest(bytes)))
}

use alfars_persistence::atomic::{AtomicWriteOptions, write_bytes_atomic};
use alfars_persistence::fs::read_regular_nofollow_bounded;

const MAX_MARKET_BINARY_BYTES: usize = 512 * 1024 * 1024;

pub(super) fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), LabError> {
    let options = AtomicWriteOptions {
        create_parents: true,
        unix_mode: Some(0o600),
        sync_parent: true,
    };
    write_bytes_atomic(path, bytes, &options)
        .map_err(|e| LabError::Internal(format!("explicit weights cache atomic write: {e}")))
}

fn write_f64_vec(bytes: &mut Vec<u8>, values: &[f64]) {
    bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for value in values {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
}

fn read_f64_vec(bytes: &[u8], at: &mut usize) -> Result<Vec<f64>, LabError> {
    let raw_len = take_u64(bytes, at)?;
    let len = usize::try_from(raw_len).map_err(|_| {
        LabError::Internal("explicit weights market vector length exceeds usize".into())
    })?;
    let byte_len = len
        .checked_mul(8)
        .ok_or_else(|| LabError::Internal("explicit weights market vector byte overflow".into()))?;
    if byte_len > bytes.len().saturating_sub(*at) {
        return Err(LabError::Internal(
            "explicit weights market truncated".into(),
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| LabError::ResourceLimit {
            detail: format!("explicit weights market allocation failed for {len} f64 elements"),
        })?;
    for _ in 0..len {
        out.push(f64::from_bits(take_u64(bytes, at)?));
    }
    Ok(out)
}

fn take_u64(bytes: &[u8], at: &mut usize) -> Result<u64, LabError> {
    let Some(end) = at.checked_add(8) else {
        return Err(LabError::Internal(
            "explicit weights market offset overflow".into(),
        ));
    };
    if end > bytes.len() {
        return Err(LabError::Internal(
            "explicit weights market truncated".into(),
        ));
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[*at..end]);
    *at = end;
    Ok(u64::from_le_bytes(b))
}

pub(super) fn write_market_binary(path: &Path, market: &CachedMarket) -> Result<(), LabError> {
    let mut bytes = Vec::with_capacity(
        36 + 8 * (market.open.len() + market.close.len() + market.vwap.len()) + market.states.len(),
    );
    bytes.extend_from_slice(b"T2W3");
    write_f64_vec(&mut bytes, &market.open);
    write_f64_vec(&mut bytes, &market.close);
    write_f64_vec(&mut bytes, &market.vwap);
    bytes.extend_from_slice(&(market.states.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&market.states);
    atomic_write(path, &bytes)
}

fn decode_market_binary(bytes: &[u8]) -> Result<CachedMarket, LabError> {
    if bytes.len() < 4 || &bytes[..4] != b"T2W3" {
        return Err(LabError::Internal(
            "explicit weights market cache version mismatch".into(),
        ));
    }
    let mut at = 4usize;
    let open = read_f64_vec(bytes, &mut at)?;
    let close = read_f64_vec(bytes, &mut at)?;
    let vwap = read_f64_vec(bytes, &mut at)?;
    let raw_states_len = take_u64(bytes, &mut at)?;
    let states_len = usize::try_from(raw_states_len).map_err(|_| {
        LabError::Internal("explicit weights market states length exceeds usize".into())
    })?;
    let Some(end) = at.checked_add(states_len) else {
        return Err(LabError::Internal(
            "explicit weights market states offset overflow".into(),
        ));
    };
    if end > bytes.len() {
        return Err(LabError::Internal(
            "explicit weights market truncated".into(),
        ));
    }
    let states = bytes[at..end].to_vec();
    Ok(CachedMarket {
        open,
        close,
        vwap,
        states,
    })
}

pub(super) fn read_market_binary(path: &Path) -> Result<CachedMarket, LabError> {
    let bytes = read_regular_nofollow_bounded(path, MAX_MARKET_BINARY_BYTES)
        .map_err(|e| LabError::Internal(format!("explicit weights market read: {e}")))?;
    decode_market_binary(&bytes)
}

pub(crate) fn check_lookahead(last_date: Date, cutoff: Timestamp) -> Result<(), LabError> {
    let day_start = u64::from(last_date.days())
        .checked_mul(86_400_000_000)
        .ok_or_else(|| LabError::Internal("date timestamp overflow".into()))?;
    if day_start >= cutoff.micros() {
        return Err(LabError::Lookahead {
            detail: format!(
                "requested end date {} exceeds research cutoff",
                format_ymd(last_date)
            ),
        });
    }
    Ok(())
}

pub(super) fn resolve_mode(req: &ExplicitWeightsRequest) -> Result<ExplicitMode, LabError> {
    match req.mode {
        ExplicitMode::LongOnly => Ok(ExplicitMode::LongOnly),
        ExplicitMode::Signed => Ok(ExplicitMode::Signed),
        ExplicitMode::Auto => {
            if req.weights.iter().any(|v| v.is_finite() && *v < 0.0) {
                Ok(ExplicitMode::Signed)
            } else {
                Ok(ExplicitMode::LongOnly)
            }
        }
    }
}

pub(super) fn validate(
    req: &ExplicitWeightsRequest,
) -> Result<(usize, ExplicitMode, usize), LabError> {
    if req.dates.len() < 2
        || req.instruments.is_empty()
        || req.symbols.len() != req.instruments.len()
    {
        return Err(LabError::Internal(
            "backtest requires at least 2 dates and 1 instrument".into(),
        ));
    }
    if !req.dates.windows(2).all(|p| p[0] < p[1])
        || !req.instruments.windows(2).all(|p| p[0] < p[1])
    {
        return Err(LabError::Internal(
            "backtest date/instrument axes must be strictly increasing".into(),
        ));
    }
    let last_civil = Date::try_from(req.dates[req.dates.len() - 1])
        .map_err(|_| LabError::Internal("backtest end date out of civil Date range".into()))?;
    check_lookahead(last_civil, req.research_cutoff)?;
    let cells = req
        .dates
        .len()
        .checked_mul(req.instruments.len())
        .ok_or_else(|| LabError::Internal("backtest D*N overflow".into()))?;
    if req.weights.len() != cells {
        return Err(LabError::Internal("backtest weights shape mismatch".into()));
    }
    if !req.booksize.is_finite() || req.booksize <= 0.0 || req.max_task_allocation_bytes == 0 {
        return Err(LabError::Internal(
            "backtest booksize and allocation budget must be finite positive".into(),
        ));
    }
    for (name, val) in [
        ("buy_fee", req.cost.buy_fee),
        ("sell_fee", req.cost.sell_fee),
        ("buy_slippage", req.cost.buy_slippage),
        ("sell_slippage", req.cost.sell_slippage),
    ] {
        if !val.is_finite() || val < 0.0 {
            return Err(LabError::Internal(format!(
                "backtest {name} must be finite non-negative (got {val})"
            )));
        }
    }
    if let ExplicitRebalance::Sparse { threshold } = req.rebalance
        && (!threshold.is_finite() || threshold < 0.0)
    {
        return Err(LabError::Internal(format!(
            "backtest rebalance threshold must be finite non-negative (got {threshold})"
        )));
    }
    let n_assets = req.instruments.len();
    for (t, row) in req.weights.chunks_exact(n_assets).enumerate() {
        for (i, v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(LabError::Internal(format!(
                    "backtest weight must be finite (t={t}, i={i})"
                )));
            }
        }
    }
    if !req.pre_lagged && req.weights[..n_assets].iter().any(|v| v.to_bits() != 0) {
        return Err(LabError::Internal(
            "backtest weights row 0 must be exact zero (1-session execution lag)".into(),
        ));
    }
    if let Some(mask) = req.outside_participation.as_ref()
        && mask.len() != cells
    {
        return Err(LabError::Internal(format!(
            "backtest outside_participation length {} != dates*codes ({cells})",
            mask.len()
        )));
    }
    if let Some(skip) = req.skip_rebalance.as_ref()
        && skip.len() != req.dates.len()
    {
        return Err(LabError::Internal(format!(
            "backtest skip_rebalance length {} != dates ({})",
            skip.len(),
            req.dates.len()
        )));
    }
    if let Some(mults) = req.contract_multipliers.as_ref() {
        if mults.len() != n_assets {
            return Err(LabError::Internal(format!(
                "backtest contract_multipliers length {} != instruments ({n_assets})",
                mults.len()
            )));
        }
        if let Some((i, m)) = mults
            .iter()
            .enumerate()
            .find(|(_, m)| !m.is_finite() || **m <= 0.0)
        {
            return Err(LabError::Internal(format!(
                "backtest contract_multipliers[{i}] must be finite positive (got {m})"
            )));
        }
    }
    if !req.min_commission.is_finite() || req.min_commission < 0.0 {
        return Err(LabError::Internal(format!(
            "backtest min_commission must be finite non-negative (got {})",
            req.min_commission
        )));
    }
    if req.min_commission > 0.0 {
        if req.tier == ExplicitTier::T1 {
            return Err(LabError::Internal(
                "min_commission > 0 requires stateful account execution (not stateless T1)".into(),
            ));
        }
        if req.booksize <= req.min_commission {
            return Err(LabError::Internal(format!(
                "backtest booksize ({}) must exceed min_commission ({})",
                req.booksize, req.min_commission
            )));
        }
    }
    if let Some(c) = req.buy_commission_rate
        && (!c.is_finite() || c < 0.0)
    {
        return Err(LabError::Internal(format!(
            "backtest buy_commission_rate must be finite non-negative (got {c})"
        )));
    }
    if let Some(c) = req.sell_commission_rate
        && (!c.is_finite() || c < 0.0)
    {
        return Err(LabError::Internal(format!(
            "backtest sell_commission_rate must be finite non-negative (got {c})"
        )));
    }

    let resolved = resolve_mode(req)?;
    let row0_nonzero = req.weights[..n_assets].iter().any(|v| v.to_bits() != 0);
    let mut warmup_days = if req.pre_lagged && row0_nonzero {
        0usize
    } else {
        1usize
    };
    let mut active_seen = req.pre_lagged && row0_nonzero;
    let skip_rows = if req.pre_lagged && row0_nonzero {
        0usize
    } else {
        1usize
    };
    for (t, row) in req
        .weights
        .chunks_exact(n_assets)
        .enumerate()
        .skip(skip_rows)
    {
        let mut pos = 0.0;
        let mut neg = 0.0;
        let mut all_zero = true;
        for v in row {
            if v.to_bits() != 0 {
                all_zero = false;
            }
            if *v > 0.0 {
                pos += *v;
            } else if *v < 0.0 {
                neg += *v;
            }
        }
        if !active_seen && all_zero {
            warmup_days = t + 1;
            continue;
        }
        active_seen = true;
        if req.tier == ExplicitTier::T2 {
            match resolved {
                ExplicitMode::Signed => {
                    // AF-123 / AF-114 / AF-121: arbitrary finite signed weights are valid
                    // (including gross=1.0 [+0.5, -0.5], beta-neutral [+0.6, -0.4],
                    // directional CTA [+1.0]/[-1.0], and interior flat 0.0 rows).
                }
                ExplicitMode::LongOnly => {
                    if neg < 0.0 {
                        return Err(LabError::Internal(format!(
                            "T2 long-only backtest rejects negative weights (t={t}, neg={neg})"
                        )));
                    }
                    if !req.allow_cash && (pos - 1.0).abs() > SIGMA_W_TOL {
                        return Err(LabError::Internal(format!(
                            "T2 long-only active row requires sum(w) == 1.0 within 1e-6 (t={t}, sum={pos}); pass allow_cash=True for partial cash"
                        )));
                    }
                    if req.allow_cash && pos > 1.0 + SIGMA_W_TOL {
                        return Err(LabError::Internal(format!(
                            "T2 long-only active row exceeds 1.0 (t={t}, sum={pos})"
                        )));
                    }
                }
                ExplicitMode::Auto => {
                    return Err(LabError::Internal("unresolved ExplicitMode::Auto".into()));
                }
            }
        }
    }
    if !active_seen && !req.allow_cash && resolved == ExplicitMode::LongOnly {
        return Err(LabError::Internal(
            "backtest weights require at least one non-zero active row".into(),
        ));
    }
    Ok((cells, resolved, warmup_days))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn concurrent_market_binary_writes_never_race_or_corrupt_header() {
        let dir = tempfile::tempdir().unwrap();
        let target = Arc::new(dir.path().join("cache").join("market_t2w3.bin"));
        let n_threads = 8usize;
        let iters = 15usize;
        let barrier = Arc::new(Barrier::new(n_threads));

        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let target = Arc::clone(&target);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for iter in 0..iters {
                    let base = (tid * 1000 + iter) as f64;
                    let market = CachedMarket {
                        open: vec![base + 1.0, base + 2.0, base + 3.0],
                        close: vec![base + 1.5, base + 2.5, base + 3.5],
                        vwap: vec![base + 1.25, base + 2.25, base + 3.25],
                        states: vec![1u8, 2u8, 3u8],
                    };
                    write_market_binary(&target, &market).unwrap();
                    let read_back = read_market_binary(&target).unwrap();
                    assert_eq!(read_back.open.len(), 3);
                    assert_eq!(read_back.close.len(), 3);
                    assert_eq!(read_back.vwap.len(), 3);
                    assert_eq!(read_back.states, vec![1u8, 2u8, 3u8]);
                    // Every observed snapshot must be internally consistent (single writer's base).
                    let observed_base = read_back.open[0] - 1.0;
                    assert_eq!(read_back.open[2], observed_base + 3.0);
                    assert_eq!(read_back.close[1], observed_base + 2.5);
                    assert_eq!(read_back.vwap[2], observed_base + 3.25);
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(target.as_path())
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn decode_market_binary_rejects_crafted_max_lengths_without_oom_or_overflow() {
        // 12-byte crafted T2W3 header with len = u64::MAX in first f64 vector.
        let mut bad_vec = Vec::with_capacity(12);
        bad_vec.extend_from_slice(b"T2W3");
        bad_vec.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(decode_market_binary(&bad_vec).is_err());

        // Valid 0-len open/close/vwap followed by states_len = usize::MAX (would wrap `at + states_len`).
        let mut bad_states = Vec::new();
        bad_states.extend_from_slice(b"T2W3");
        bad_states.extend_from_slice(&0u64.to_le_bytes());
        bad_states.extend_from_slice(&0u64.to_le_bytes());
        bad_states.extend_from_slice(&0u64.to_le_bytes());
        bad_states.extend_from_slice(&(usize::MAX as u64).to_le_bytes());
        assert!(decode_market_binary(&bad_states).is_err());

        #[cfg(unix)]
        {
            let dir = tempfile::tempdir().unwrap();
            let real = dir.path().join("real.bin");
            let market = CachedMarket {
                open: vec![1.0],
                close: vec![1.0],
                vwap: vec![1.0],
                states: vec![0],
            };
            write_market_binary(&real, &market).unwrap();
            let link = dir.path().join("link.bin");
            std::os::unix::fs::symlink(&real, &link).unwrap();
            assert!(read_market_binary(&link).is_err());
        }
    }
}
