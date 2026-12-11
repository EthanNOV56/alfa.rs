//! Research-only explicit-weights backtesting (T1 stateless & T2 stateful)
//! and cutoff-enforced market panel loading.
//!
//! All price loading, cutoff lookahead checks, return calculations, and cost
//! deductions stay in Rust (`data` + `executor`); Python strategies only supply
//! target weight matrices and inspect results.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use chrono::Datelike;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use alfars_book::heuristic::{
    HeuristicWeights, SignalAllocation, SignalMatrixView, signal_to_weights,
};
use alfars_core::ids::InstrumentId;
use alfars_core::time::{
    Date, DateRange, Frequency, ResearchCtx, ResearchCutoff, Timestamp, TradingDate,
};
use alfars_data::PanelPriceBasis;
use alfars_data::legacy::research::{
    LegacyResearchEnvExt, MarketTradableState, ParticipationState, StateBenchmark,
};
use alfars_data::storage::sources::tushare::source::TushareProduct;
use alfars_executor::legacy::serial_matrix::{
    ExecutionBenchmark, FixedBooksizeAdditive, NoExecutionReason, OrderExecutionModel,
    SizingPolicy, WeightRowState, serial_matrix_signed_factor_writeoff_with_schedule_and_skip,
    serial_matrix_signed_general_writeoff, serial_matrix_t2_with_cost_schedule_and_skip,
    serial_matrix_t2_with_cost_schedule_gross_and_skip,
};
use alfars_executor::{
    LotRoundingPolicy, MatrixCostDecl, NavAccountConfig, NavMode, NavSlippageModel,
    PanelExecutionPriceKind, PanelTradabilityInput, RebalanceSchedule, T1CostDecl, TradableState,
    bar_availability_states, decode_tradable_state_u8, evaluate_panel_tradability,
    resolve_limit_rule_for_schedule, run_nav_account_weights, t1_nav,
};

pub use alfars_diag::ic::{RankAutocorrSummary, RankIcSummary, YearlyRankIc};
use alfars_diag::ic::{summarize_rank_autocorr, summarize_rank_ic_streaming};
pub use alfars_diag::performance::{
    BacktestSummary, TRADING_DAYS_PER_YEAR, summarize_backtest_series,
};
pub use alfars_diag::quantile::{
    DecileGeometryBlock, DecileGeometrySummary, DecileRole, LongOnlyExcessSummary,
    MrBootstrapInput, QuantileCoverage, QuantileMinObsPolicy, QuantileSliceSummary, RoleThresholds,
    classify_decile_role, compute_decile_geometry, compute_mr_stationary_bootstrap,
};
use alfars_diag::quantile::{
    MR_SLICE_TAG_FULL, MR_SLICE_TAG_IS, MR_SLICE_TAG_OOS, QuantileAssignment,
    build_long_only_excess, build_quantile_assignment,
};
pub use alfars_executor::{
    CommissionAndExtraRates, FeeSchedule, LimitRule, cn_ashare_pit_cost, cn_ashare_pit_cost_sided,
    cn_ashare_pit_statutory_rates, cn_cb_pit_cost, cn_cb_pit_cost_sided,
    resolve_commission_and_extra_rates, resolve_daily_costs,
};

use super::AlfarsLab;
use super::error::LabError;
use super::scheduler::{LabDataEnv, factor_market_role};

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

const RESULT_SCHEMA: &str = "explicit-weights-result-v6";
const MARKET_SCHEMA: &str = "explicit-weights-market-v6";
const SIGMA_W_TOL: f64 = 1e-6;

fn default_turnover_convention() -> String {
    "two_sided".to_string()
}

pub fn date_to_ymd_i64(date: Date) -> i64 {
    chrono::NaiveDate::try_from(date)
        .map(|naive| {
            i64::from(naive.year()) * 10_000
                + i64::from(naive.month()) * 100
                + i64::from(naive.day())
        })
        .unwrap_or(0)
}

fn format_trading_ymd(td: TradingDate) -> String {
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

pub struct CachedMarket {
    pub open: Vec<f64>,
    pub close: Vec<f64>,
    pub vwap: Vec<f64>,
    pub states: Vec<u8>,
}

impl CachedMarket {
    pub fn bytes(&self) -> u64 {
        ((self.open.capacity() + self.close.capacity() + self.vwap.capacity()) as u64)
            .saturating_mul(std::mem::size_of::<f64>() as u64)
            .saturating_add(self.states.capacity() as u64)
    }
}

pub struct SessionCachedMarket {
    pub key: String,
    pub market: std::sync::Arc<CachedMarket>,
    pub bytes: u64,
}

fn hex(bytes: impl AsRef<[u8]>) -> String {
    bytes.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

fn hash_json<T: Serialize>(value: &T) -> Result<String, LabError> {
    let bytes = serde_json::to_vec(value)
        .map_err(|e| LabError::Internal(format!("explicit weights cache encode: {e}")))?;
    Ok(hex(Sha256::digest(bytes)))
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), LabError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| LabError::Internal(format!("explicit weights cache mkdir: {e}")))?;
    }
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, bytes)
        .map_err(|e| LabError::Internal(format!("explicit weights cache write: {e}")))?;
    fs::rename(&tmp, path)
        .map_err(|e| LabError::Internal(format!("explicit weights cache rename: {e}")))
}

fn write_f64_vec(bytes: &mut Vec<u8>, values: &[f64]) {
    bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for value in values {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
}

fn read_f64_vec(bytes: &[u8], at: &mut usize) -> Result<Vec<f64>, LabError> {
    let len = take_u64(bytes, at)? as usize;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(f64::from_bits(take_u64(bytes, at)?));
    }
    Ok(out)
}

fn take_u64(bytes: &[u8], at: &mut usize) -> Result<u64, LabError> {
    if *at + 8 > bytes.len() {
        return Err(LabError::Internal(
            "explicit weights market truncated".into(),
        ));
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[*at..*at + 8]);
    *at += 8;
    Ok(u64::from_le_bytes(b))
}

fn write_market_binary(path: &Path, market: &CachedMarket) -> Result<(), LabError> {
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

fn read_market_binary(path: &Path) -> Result<CachedMarket, LabError> {
    let bytes = fs::read(path)
        .map_err(|e| LabError::Internal(format!("explicit weights market read: {e}")))?;
    if bytes.len() < 4 || &bytes[..4] != b"T2W3" {
        return Err(LabError::Internal(
            "explicit weights market cache version mismatch".into(),
        ));
    }
    let mut at = 4usize;
    let open = read_f64_vec(&bytes, &mut at)?;
    let close = read_f64_vec(&bytes, &mut at)?;
    let vwap = read_f64_vec(&bytes, &mut at)?;
    let states_len = take_u64(&bytes, &mut at)? as usize;
    if at + states_len > bytes.len() {
        return Err(LabError::Internal(
            "explicit weights market truncated".into(),
        ));
    }
    let states = bytes[at..at + states_len].to_vec();
    Ok(CachedMarket {
        open,
        close,
        vwap,
        states,
    })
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

pub fn format_ymd(date: Date) -> String {
    let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).expect("unix epoch valid");
    let d = epoch + chrono::Duration::days(i64::from(date.days()));
    d.format("%Y-%m-%d").to_string()
}

fn resolve_mode(req: &ExplicitWeightsRequest) -> Result<ExplicitMode, LabError> {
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

fn validate(req: &ExplicitWeightsRequest) -> Result<(usize, ExplicitMode, usize), LabError> {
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
                ExplicitMode::Auto => unreachable!(),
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

/// Apply exact `FirstValid` backward adjustment (`raw * adj_factor / first_valid_adj`)
/// for OHLC fields that `Panel::BackwardAdjusted` does not directly emit.
fn apply_first_valid_backward_adj(
    raw: &[f64],
    adj_factor: &[f64],
    n_dates: usize,
    n_assets: usize,
) -> Vec<f64> {
    let mut out = vec![f64::NAN; n_dates * n_assets];
    for i in 0..n_assets {
        let anchor = (0..n_dates)
            .map(|t| adj_factor[t * n_assets + i])
            .find(|v| v.is_finite() && *v > 0.0);
        let Some(anchor) = anchor else {
            continue;
        };
        for t in 0..n_dates {
            let idx = t * n_assets + i;
            let p = raw[idx];
            let f = adj_factor[idx];
            if p.is_finite() && f.is_finite() && f > 0.0 {
                out[idx] = p * (f / anchor);
            }
        }
    }
    out
}

const MARKET_FIXED_SLACK_BYTES: u64 = 64 * 1024 * 1024;

fn checked_remaining_budget(cap: u64, already_live: u64, stage: &str) -> Result<u64, LabError> {
    cap.checked_sub(already_live)
        .filter(|remaining| *remaining > 0)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: format!(
                "{stage}: already-live bytes ({already_live}) exceed max_task_allocation_bytes ({cap})"
            ),
        })
}

pub(crate) fn resolve_market_dataset(
    env: &alfars_data::AssembledDataEnv,
) -> Result<String, LabError> {
    env.market_input("CN", Frequency::D1)
        .map(|b| b.dataset().to_string())
        .or_else(|_| {
            env.routes.get("1d").cloned().ok_or_else(|| {
                LabError::Internal(
                    "backtest requires a 1d dataset binding ([[data.market_inputs]] or [data.routes] \"1d\")"
                        .into(),
                )
            })
        })
}

fn fingerprint_single_file(path: &Path, hasher: &mut Sha256) {
    use std::io::{Read, Seek, SeekFrom};
    use std::time::UNIX_EPOCH;

    let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    hasher.update(canonical.to_string_lossy().as_bytes());
    hasher.update([0u8]);
    let Ok(meta) = fs::metadata(&canonical) else {
        hasher.update(b"missing");
        return;
    };
    let len = meta.len();
    hasher.update(len.to_le_bytes());
    let mtime_ns: u128 = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    hasher.update(mtime_ns.to_le_bytes());
    const FULL_HASH_LIMIT: u64 = 4 * 1024 * 1024;
    const EDGE_SAMPLE_BYTES: usize = 64 * 1024;
    if let Ok(mut f) = fs::File::open(&canonical) {
        if len <= FULL_HASH_LIMIT {
            let mut buf = Vec::with_capacity(len as usize);
            if f.read_to_end(&mut buf).is_ok() {
                hasher.update(Sha256::digest(&buf));
            }
        } else {
            let mut head = vec![0u8; EDGE_SAMPLE_BYTES];
            if f.read_exact(&mut head).is_ok() {
                hasher.update(Sha256::digest(&head));
            }
            if f.seek(SeekFrom::End(-(EDGE_SAMPLE_BYTES as i64))).is_ok() {
                let mut tail = vec![0u8; EDGE_SAMPLE_BYTES];
                if f.read_exact(&mut tail).is_ok() {
                    hasher.update(Sha256::digest(&tail));
                }
            }
        }
    }
}

fn collect_parquet_files_sorted(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    children.sort();
    for child in children {
        if child.is_dir() {
            collect_parquet_files_sorted(&child, out);
        } else if child.extension().and_then(|e| e.to_str()) == Some("parquet") {
            out.push(child);
        }
    }
}

fn fingerprint_source_root(root_str: &str, hasher: &mut Sha256) {
    use std::time::UNIX_EPOCH;

    let path = Path::new(root_str);
    let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    hasher.update(canonical.to_string_lossy().as_bytes());
    hasher.update([0u8]);
    let Ok(meta) = fs::metadata(&canonical) else {
        hasher.update(b"missing_root");
        return;
    };
    if meta.is_file() {
        hasher.update(b"file");
        fingerprint_single_file(&canonical, hasher);
        return;
    }
    hasher.update(b"dir");
    // Tushare lake root: fingerprint `_fetch_state.json` + hive top-level metadata
    // to stay O(1) on large lakes while catching every sync/update.
    let fetch_state = canonical.join("_fetch_state.json");
    if fetch_state.is_file() {
        hasher.update(b"tushare_lake");
        fingerprint_single_file(&fetch_state, hasher);
        for sub in [
            "hive/daily",
            "hive/adj_factor",
            "hive/stk_limit",
            "hive/suspend_d",
        ] {
            let sub_path = canonical.join(sub);
            if let Ok(m) = fs::metadata(&sub_path) {
                let ns: u128 = m
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_nanos());
                hasher.update(sub.as_bytes());
                hasher.update(ns.to_le_bytes());
            }
        }
        return;
    }
    // Generic Parquet directory (Hive / date-leaf): fingerprint every parquet file's
    // relative path, byte length, and mtime (plus full content digest when small).
    let mut files = Vec::new();
    collect_parquet_files_sorted(&canonical, &mut files);
    hasher.update((files.len() as u64).to_le_bytes());
    let small_dir = files.len() <= 32;
    for f in &files {
        if let Ok(rel) = f.strip_prefix(&canonical) {
            hasher.update(rel.to_string_lossy().as_bytes());
            hasher.update([0u8]);
        }
        if small_dir {
            fingerprint_single_file(f, hasher);
        } else if let Ok(m) = fs::metadata(f) {
            hasher.update(m.len().to_le_bytes());
            let ns: u128 = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            hasher.update(ns.to_le_bytes());
        }
    }
}

fn compute_market_source_fingerprint(lab: &AlfarsLab, market_dataset: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"market-source-fp-v1:");
    hasher.update(market_dataset.as_bytes());
    hasher.update([0u8]);
    let Some(env) = lab.data_env.as_ref() else {
        hasher.update(b"no_env");
        return hex(hasher.finalize());
    };
    if let Some(src_name) = env.env.dataset_sources.get(market_dataset) {
        hasher.update(b"src:");
        hasher.update(src_name.as_bytes());
        hasher.update([0u8]);
        if let Some(root) = env.env.source_roots.get(src_name) {
            fingerprint_source_root(root, &mut hasher);
        }
        if let Some(Some(layout)) = env.env.source_layouts.get(src_name) {
            hasher.update(b"layout:");
            hasher.update(layout.as_bytes());
            hasher.update([0u8]);
        }
        if let Some(derive) = env.env.source_derive.get(src_name) {
            hasher.update(b"derive:");
            for d in derive {
                hasher.update(d.as_bytes());
                hasher.update([0u8]);
            }
        }
    }
    if let Ok(handle) = env.env.registry.resolve(market_dataset)
        && let Ok(meta) = env.env.registry.panel_metadata(&handle)
    {
        hasher.update(b"fields:");
        let mut names: Vec<&str> = meta
            .contract
            .fields
            .iter()
            .map(|f| f.name.as_str())
            .collect();
        names.sort_unstable();
        for name in names {
            hasher.update(name.as_bytes());
            hasher.update([0u8]);
        }
    }
    if let Some(cal) = env.env.bound_calendar.as_ref() {
        let cal_src = cal.lineage().source();
        hasher.update(b"cal:");
        hasher.update(cal_src.as_bytes());
        hasher.update([0u8]);
        if let Some(cal_root) = env.env.source_roots.get(cal_src) {
            fingerprint_source_root(cal_root, &mut hasher);
        }
    }
    hex(hasher.finalize())
}

pub(crate) fn load_optional_adv_plane(
    lab: &mut AlfarsLab,
    req: &ExplicitWeightsRequest,
) -> Result<Option<Vec<f64>>, LabError> {
    if !matches!(req.slippage_model, NavSlippageModel::SqrtImpact { .. }) {
        return Ok(None);
    }
    let (market_dataset, dataset_fields) = {
        let env = lab
            .data_env
            .as_mut()
            .ok_or_else(|| LabError::Internal("adv loading requires configured Data".into()))?;
        let market_dataset = resolve_market_dataset(&env.env)?;
        let dataset_fields: BTreeSet<String> = env
            .env
            .registry
            .resolve(&market_dataset)
            .ok()
            .and_then(|handle| env.env.registry.panel_metadata(&handle).ok())
            .map(|meta| {
                meta.contract
                    .fields
                    .iter()
                    .map(|f| f.name.as_str().to_string())
                    .collect()
            })
            .unwrap_or_default();
        (market_dataset, dataset_fields)
    };
    let field_name = if let Some(ref f) = req.adv_field {
        f.clone()
    } else if dataset_fields.contains("cb_adv20_wan") {
        "cb_adv20_wan".to_string()
    } else if dataset_fields.contains("amount") {
        "amount".to_string()
    } else {
        return Ok(None);
    };
    if !dataset_fields.contains(&field_name) {
        // Support Expr DSL strings (e.g. `adv_field="ts_mean(amount, 20)"`),
        // strictly t-1 lagged and cutoff-guarded, matching `BookSpec(adv=...)`.
        let lagged = super::research_opt::eval_lagged_expr_aligned(
            lab,
            &req.dates,
            &req.instruments,
            &field_name,
            req.max_task_allocation_bytes,
            req.max_threads,
        )
        .map_err(|e| {
            LabError::Internal(format!(
                "adv_field {field_name:?} not found in dataset {market_dataset:?} and failed Expr evaluation: {e}"
            ))
        })?;
        return Ok(Some(lagged));
    }
    let env = lab
        .data_env
        .as_mut()
        .ok_or_else(|| LabError::Internal("adv loading requires configured Data".into()))?;
    let first_civil = Date::try_from(req.dates[0])
        .map_err(|_| LabError::Internal("adv start date out of civil Date range".into()))?;
    let last_civil = Date::try_from(req.dates[req.dates.len() - 1])
        .map_err(|_| LabError::Internal("adv end date out of civil Date range".into()))?;
    let window = DateRange::new(first_civil, last_civil)
        .ok_or_else(|| LabError::Internal("adv window invalid".into()))?;
    super::scheduler::materialize_dataset_columns_on_demand(
        env,
        &market_dataset,
        window,
        std::slice::from_ref(&field_name),
        None,
        Some(req.max_task_allocation_bytes),
        req.max_threads,
    )?;
    let calendar = env
        .env
        .bound_calendar()
        .map_err(|e| LabError::Internal(format!("adv calendar: {e:?}")))?
        .clone();
    let ctx = ResearchCtx::new(ResearchCutoff::at(req.research_cutoff), 0);
    let panel = factor_market_role(
        env,
        &calendar,
        ctx,
        &req.dates,
        &req.instruments,
        &field_name,
        PanelPriceBasis::Raw,
        None,
        "explicit-weights-adv.v1",
        req.max_task_allocation_bytes,
    )?;
    let raw = panel
        .core
        .channel_values(0)
        .map_err(|e| LabError::Internal(format!("adv channel: {e:?}")))?;
    // Strictly lag ADV by 1 session (`adv[t]` uses `raw[t-1]`, row 0 = NaN -> adv_floor)
    let n_dates = req.dates.len();
    let n_assets = req.instruments.len();
    let mut lagged = vec![f64::NAN; n_dates * n_assets];
    for t in 1..n_dates {
        let src = (t - 1) * n_assets;
        let dst = t * n_assets;
        lagged[dst..dst + n_assets].copy_from_slice(&raw[src..src + n_assets]);
    }
    Ok(Some(lagged))
}

fn build_market(
    lab: &mut AlfarsLab,
    req: &ExplicitWeightsRequest,
    cache_key: &str,
    caller_live_bytes: u64,
) -> Result<CachedMarket, LabError> {
    let cap = req.max_task_allocation_bytes;
    let cells = req
        .dates
        .len()
        .checked_mul(req.instruments.len())
        .ok_or_else(|| LabError::Internal("backtest D*N overflow".into()))?;
    let plane_bytes = (cells as u64)
        .checked_mul(std::mem::size_of::<f64>() as u64)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "backtest market plane accounting overflow".into(),
        })?;
    let env: &mut LabDataEnv = lab
        .data_env
        .as_mut()
        .ok_or_else(|| LabError::Internal("backtest requires AlfarsLab.from_config".into()))?;
    for (instrument, symbol) in req.instruments.iter().zip(&req.symbols) {
        env.env
            .symbol_ids
            .entry(instrument.as_u64())
            .or_insert_with(|| symbol.clone());
    }
    let first = Date::try_from(req.dates[0])
        .map_err(|_| LabError::Internal("backtest start date out of civil Date range".into()))?;
    let last = Date::try_from(req.dates[req.dates.len() - 1])
        .map_err(|_| LabError::Internal("backtest end date out of civil Date range".into()))?;
    let window = DateRange::new(first, last)
        .ok_or_else(|| LabError::Internal("backtest window invalid".into()))?;
    let market_dataset = resolve_market_dataset(&env.env)?;
    let is_fund = env.env.tushare_dataset_product(&market_dataset) == Some(TushareProduct::Fund);
    let dataset_fields: BTreeSet<String> = env
        .env
        .registry
        .resolve(&market_dataset)
        .ok()
        .and_then(|handle| env.env.registry.panel_metadata(&handle).ok())
        .map(|meta| {
            meta.contract
                .fields
                .iter()
                .map(|f| f.name.as_str().to_string())
                .collect()
        })
        .unwrap_or_default();
    let has_adj_factor = dataset_fields.contains("adj_factor");
    let has_vwap = dataset_fields.contains("vwap");
    let has_open = dataset_fields.contains("open");
    let has_volume = dataset_fields.contains("volume");
    let has_amount = dataset_fields.contains("amount");
    let has_up_limit = dataset_fields.contains("up_limit");
    let has_down_limit = dataset_fields.contains("down_limit");
    let has_is_suspended = dataset_fields.contains("is_suspended");
    let has_tradable_col = dataset_fields.contains("tradable");
    let has_high = dataset_fields.contains("high");
    let has_low = dataset_fields.contains("low");
    let has_prev_close = dataset_fields.contains("prev_close");
    let has_pre_close = dataset_fields.contains("pre_close");
    let eff_limit_rule = resolve_limit_rule_for_schedule(req.limit_rule, req.fee_schedule);
    let need_pit_limit_fallback =
        matches!(eff_limit_rule, LimitRule::CnCbPit | LimitRule::CnAsharePit)
            && !has_up_limit
            && !has_down_limit;

    if req.execution == ExplicitExecution::Open && !has_open {
        return Err(LabError::Internal(format!(
            "backtest execution='open' requires 'open' field in dataset {market_dataset:?}"
        )));
    }
    if req.execution == ExplicitExecution::Vwap && !has_vwap && !(has_amount && has_volume) {
        return Err(LabError::Internal(format!(
            "backtest execution='vwap' requires 'vwap' (or 'amount' and 'volume') in dataset {market_dataset:?}"
        )));
    }

    let calendar = env
        .env
        .bound_calendar()
        .map_err(|e| LabError::Internal(format!("backtest calendar: {e:?}")))?
        .clone();
    let is_tushare_stock = env.env.tushare_dataset_product(&market_dataset)
        == Some(TushareProduct::Stock)
        && env
            .env
            .strict_tushare_root(calendar.lineage().source())
            .is_ok();
    let use_panel_tradable = !req.ignore_tradability && !is_fund && !is_tushare_stock;

    // Projected, chunked, parallel materialization bounded by `cap - caller_live`:
    // skips columns already resident in the session Pool (e.g. `close` and
    // `adj_factor` loaded by `lab.factor.eval`) and skips `daily_basic` completely.
    let sync_cap = checked_remaining_budget(
        cap,
        caller_live_bytes.saturating_add(MARKET_FIXED_SLACK_BYTES),
        "build_market sync",
    )?;
    let mut market_cols: Vec<String> = vec!["close".to_string()];
    if has_vwap {
        market_cols.push("vwap".to_string());
    } else if has_amount && has_volume {
        market_cols.push("amount".to_string());
        market_cols.push("volume".to_string());
    }
    if has_open {
        market_cols.push("open".to_string());
    }
    if has_adj_factor {
        market_cols.push("adj_factor".to_string());
    }
    if use_panel_tradable {
        for opt_col in [
            "volume",
            "up_limit",
            "down_limit",
            "is_suspended",
            "tradable",
        ] {
            if dataset_fields.contains(opt_col) && !market_cols.iter().any(|c| c == opt_col) {
                market_cols.push(opt_col.to_string());
            }
        }
        if need_pit_limit_fallback {
            for opt_col in ["high", "low", "prev_close", "pre_close"] {
                if dataset_fields.contains(opt_col) && !market_cols.iter().any(|c| c == opt_col) {
                    market_cols.push(opt_col.to_string());
                }
            }
        }
    }
    super::scheduler::materialize_dataset_columns_on_demand(
        env,
        &market_dataset,
        window,
        &market_cols,
        None,
        Some(sync_cap),
        req.max_threads,
    )?;
    let ctx = ResearchCtx::new(ResearchCutoff::at(req.research_cutoff), 0);
    let price_basis = || {
        if has_adj_factor {
            PanelPriceBasis::BackwardAdjusted {
                anchor: alfars_data::AdjustmentAnchor::FirstValid,
            }
        } else {
            PanelPriceBasis::Raw
        }
    };
    let base_live: u64 = env
        .pool
        .retained_data_bytes()
        .saturating_add(caller_live_bytes)
        .saturating_add(MARKET_FIXED_SLACK_BYTES);

    // Extract each f64 plane and immediately drop its VersionedPanelInput so we
    // never hold 4 full Panel objects + their missing-reason planes simultaneously.
    let close_values = {
        let budget = checked_remaining_budget(cap, base_live, "build_market close")?;
        let close = factor_market_role(
            env,
            &calendar,
            ctx,
            &req.dates,
            &req.instruments,
            "close",
            price_basis(),
            None,
            "explicit-weights-close.v1",
            budget,
        )?;
        close
            .core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("backtest close channel: {e:?}")))?
            .to_vec()
    };
    let need_raw_adj = has_adj_factor && (has_open || (!has_vwap && has_amount && has_volume));
    let raw_adj_values = if need_raw_adj {
        let budget = checked_remaining_budget(
            cap,
            base_live.saturating_add(plane_bytes),
            "build_market adj_factor",
        )?;
        let raw_adj = factor_market_role(
            env,
            &calendar,
            ctx,
            &req.dates,
            &req.instruments,
            "adj_factor",
            PanelPriceBasis::Raw,
            None,
            "explicit-weights-adj.v1",
            budget,
        )?;
        Some(
            raw_adj
                .core
                .channel_values(0)
                .map_err(|e| LabError::Internal(format!("backtest adj_factor channel: {e:?}")))?
                .to_vec(),
        )
    } else {
        None
    };
    let vwap_values = if has_vwap {
        let budget = checked_remaining_budget(
            cap,
            base_live.saturating_add(plane_bytes.saturating_mul(2)),
            "build_market vwap",
        )?;
        let vwap = factor_market_role(
            env,
            &calendar,
            ctx,
            &req.dates,
            &req.instruments,
            "vwap",
            price_basis(),
            None,
            "explicit-weights-vwap.v1",
            budget,
        )?;
        vwap.core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("backtest vwap channel: {e:?}")))?
            .to_vec()
    } else if has_amount && has_volume {
        let budget = checked_remaining_budget(
            cap,
            base_live.saturating_add(plane_bytes.saturating_mul(2)),
            "build_market vwap_derive",
        )?;
        let amt = factor_market_role(
            env,
            &calendar,
            ctx,
            &req.dates,
            &req.instruments,
            "amount",
            PanelPriceBasis::Raw,
            None,
            "explicit-weights-amount.v1",
            budget,
        )?;
        let vol = factor_market_role(
            env,
            &calendar,
            ctx,
            &req.dates,
            &req.instruments,
            "volume",
            PanelPriceBasis::Raw,
            None,
            "explicit-weights-volume.v1",
            budget,
        )?;
        let amt_v = amt
            .core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("backtest amount channel: {e:?}")))?;
        let vol_v = vol
            .core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("backtest volume channel: {e:?}")))?;
        let raw_vwap: Vec<f64> = amt_v
            .iter()
            .zip(vol_v.iter())
            .map(|(&a, &v)| {
                if a.is_finite() && a > 0.0 && v.is_finite() && v > 0.0 {
                    a / v
                } else {
                    f64::NAN
                }
            })
            .collect();
        if let Some(adj) = raw_adj_values.as_deref() {
            apply_first_valid_backward_adj(&raw_vwap, adj, req.dates.len(), req.instruments.len())
        } else {
            raw_vwap
        }
    } else {
        vec![f64::NAN; cells]
    };
    let raw_open = if has_open {
        let budget = checked_remaining_budget(
            cap,
            base_live.saturating_add(plane_bytes.saturating_mul(3)),
            "build_market open",
        )?;
        Some(factor_market_role(
            env,
            &calendar,
            ctx,
            &req.dates,
            &req.instruments,
            "open",
            PanelPriceBasis::Raw,
            None,
            "explicit-weights-open.v1",
            budget,
        )?)
    } else {
        None
    };
    let open_values = if let Some(ref ro) = raw_open {
        let raw_open_values = ro
            .core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("backtest open channel: {e:?}")))?;
        if let Some(adj) = raw_adj_values.as_deref() {
            apply_first_valid_backward_adj(
                raw_open_values,
                adj,
                req.dates.len(),
                req.instruments.len(),
            )
        } else {
            raw_open_values.to_vec()
        }
    } else {
        vec![f64::NAN; cells]
    };
    drop(raw_adj_values);

    let states = if req.ignore_tradability || is_fund {
        drop(raw_open);
        // Fund/ETF sources do not live in A-share stock_basic/stk_limit; bar
        // availability guards against trading missing/suspended sessions.
        let exec_ref = match req.execution {
            ExplicitExecution::Open => &open_values,
            ExplicitExecution::Close => &close_values,
            ExplicitExecution::Vwap => &vwap_values,
        };
        bar_availability_states(&close_values, exec_ref)
            .into_iter()
            .map(|s| s as u8)
            .collect()
    } else if use_panel_tradable {
        // Non-Tushare / Parquet / CB panel-derived tradability (AF-012):
        // strictly row-local on execution day `t`, no Tushare root required.
        let exec_ref = match req.execution {
            ExplicitExecution::Open => &open_values,
            ExplicitExecution::Close => &close_values,
            ExplicitExecution::Vwap => &vwap_values,
        };
        let load_opt_raw = |env: &mut LabDataEnv, field: &str| -> Result<Vec<f64>, LabError> {
            let budget = checked_remaining_budget(
                cap,
                base_live.saturating_add(plane_bytes.saturating_mul(4)),
                "build_market panel_tradable",
            )?;
            let role = factor_market_role(
                env,
                &calendar,
                ctx,
                &req.dates,
                &req.instruments,
                field,
                PanelPriceBasis::Raw,
                None,
                "explicit-weights-tradable.v1",
                budget,
            )?;
            Ok(role
                .core
                .channel_values(0)
                .map_err(|e| LabError::Internal(format!("backtest {field} channel: {e:?}")))?
                .to_vec())
        };
        let vol_col = if has_volume {
            Some(load_opt_raw(env, "volume")?)
        } else {
            None
        };
        let susp_col = if has_is_suspended {
            Some(load_opt_raw(env, "is_suspended")?)
        } else {
            None
        };
        let trad_col = if has_tradable_col {
            Some(load_opt_raw(env, "tradable")?)
        } else {
            None
        };
        let up_col = if eff_limit_rule != LimitRule::None && has_up_limit {
            Some(load_opt_raw(env, "up_limit")?)
        } else {
            None
        };
        let dn_col = if eff_limit_rule != LimitRule::None && has_down_limit {
            Some(load_opt_raw(env, "down_limit")?)
        } else {
            None
        };
        let raw_exec_for_limit = if up_col.is_some()
            || dn_col.is_some()
            || (need_pit_limit_fallback && req.execution != ExplicitExecution::Vwap)
        {
            let raw_field = match req.execution {
                ExplicitExecution::Open if has_open => Some("open"),
                ExplicitExecution::Vwap if has_vwap => Some("vwap"),
                _ => Some("close"),
            };
            match (raw_field, raw_open.as_ref()) {
                (Some("open"), Some(open_panel)) => Some(
                    open_panel
                        .core
                        .channel_values(0)
                        .map_err(|e| LabError::Internal(format!("backtest open channel: {e:?}")))?
                        .to_vec(),
                ),
                (Some(f), _) => Some(load_opt_raw(env, f)?),
                (None, _) => None,
            }
        } else {
            None
        };
        let (pit_prev_close, pit_high, pit_low) = if need_pit_limit_fallback {
            let pc = if has_prev_close {
                Some(load_opt_raw(env, "prev_close")?)
            } else if has_pre_close {
                Some(load_opt_raw(env, "pre_close")?)
            } else {
                let raw_c = load_opt_raw(env, "close")?;
                let n_d = req.dates.len();
                let n_a = req.instruments.len();
                let mut lagged_c = vec![f64::NAN; cells];
                for t in 1..n_d {
                    let src = (t - 1) * n_a;
                    let dst = t * n_a;
                    lagged_c[dst..dst + n_a].copy_from_slice(&raw_c[src..src + n_a]);
                }
                Some(lagged_c)
            };
            let hi = if has_high {
                Some(load_opt_raw(env, "high")?)
            } else {
                None
            };
            let lo = if has_low {
                Some(load_opt_raw(env, "low")?)
            } else {
                None
            };
            (pc, hi, lo)
        } else {
            (None, None, None)
        };
        drop(raw_open);
        let date_ymds: Vec<i64> = req
            .dates
            .iter()
            .map(|d| {
                Date::try_from(*d)
                    .map(date_to_ymd_i64)
                    .map_err(|_| LabError::Internal("backtest date out of civil Date range".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let execution_kind = match req.execution {
            ExplicitExecution::Open => PanelExecutionPriceKind::Open,
            ExplicitExecution::Close => PanelExecutionPriceKind::Close,
            ExplicitExecution::Vwap => PanelExecutionPriceKind::Vwap,
        };
        let evaluated = evaluate_panel_tradability(&PanelTradabilityInput {
            n_dates: req.dates.len(),
            n_assets: req.instruments.len(),
            date_ymds: &date_ymds,
            symbols: &req.symbols,
            close: Some(&close_values),
            exec_price: exec_ref,
            raw_exec_price: raw_exec_for_limit.as_deref(),
            volume: vol_col.as_deref(),
            is_suspended: susp_col.as_deref(),
            tradable_flag: trad_col.as_deref(),
            up_limit: up_col.as_deref(),
            down_limit: dn_col.as_deref(),
            prev_close: pit_prev_close.as_deref(),
            high: pit_high.as_deref(),
            low: pit_low.as_deref(),
            execution_kind,
            effective_limit_rule: eff_limit_rule,
            vwap_fallback_to_exec: false,
        })
        .ok_or_else(|| LabError::Internal("backtest panel tradability shape mismatch".into()))?;
        evaluated.into_iter().map(|s| s as u8).collect()
    } else {
        let raw_open = raw_open.ok_or_else(|| {
            LabError::Internal("Tushare tradable state requires 'open' channel".into())
        })?;
        let state_budget = checked_remaining_budget(
            cap,
            base_live.saturating_add(plane_bytes.saturating_mul(4)),
            "build_market tradable_state",
        )?;
        let root = env
            .env
            .strict_tushare_root(&raw_open.version.calendar.source_name)
            .map_err(|e| LabError::Internal(format!("backtest source root: {e:?}")))?;
        let compact = alfars_data::legacy::execution::compact_cutoff(req.research_cutoff.micros())
            .map_err(|e| LabError::Internal(format!("backtest listing cutoff: {e:?}")))?;
        let (listing_dates, _) = alfars_data::legacy::research::daily_listing_dates(
            &root,
            &compact,
            state_budget,
            false,
        )
        .map_err(|e| LabError::Internal(format!("backtest listing dates: {e:?}")))?;
        let n_assets = req.instruments.len();
        let list_delist_ymds: Vec<Option<(i64, Option<i64>)>> = req
            .symbols
            .iter()
            .map(|sym| listing_dates.get(sym).copied())
            .collect();
        let mut participation = vec![ParticipationState::InUniverse; cells];
        let outside_mask = req
            .outside_participation
            .as_deref()
            .filter(|mask| mask.len() == cells);
        for (t, d) in req.dates.iter().enumerate() {
            let ymd =
                date_to_ymd_i64(Date::try_from(*d).map_err(|_| {
                    LabError::Internal("backtest date out of civil Date range".into())
                })?);
            let row_off = t * n_assets;
            for (i, &ld_opt) in list_delist_ymds.iter().enumerate() {
                let idx = row_off + i;
                // CR-205 F3: On a paused-listing first day (`listed <= ymd < delist`,
                // no daily bar), causal `lag_factor_panel_once` leaves `outside_mask`
                // false whenever `i` was active on `t - 1`. Mark such no-bar listed
                // cells `OutsideParticipation` before `daily_tradable_state` so any
                // `suspend_d` row still resolves to `Suspended` and unrecorded
                // exchange paused-listings map cleanly to `TradableState::Suspended`
                // below rather than failing as `(None, InUniverse)`.
                let listed_pre_delist_no_bar = ld_opt.is_some_and(|(listed, delist)| {
                    ymd >= listed && delist.is_none_or(|dl| ymd < dl)
                }) && !(open_values[idx].is_finite()
                    && open_values[idx] > 0.0)
                    && !(close_values[idx].is_finite() && close_values[idx] > 0.0);
                if ld_opt.is_some_and(|(listed, _)| ymd < listed)
                    || outside_mask.is_some_and(|mask| mask[idx])
                    || listed_pre_delist_no_bar
                {
                    participation[idx] = ParticipationState::OutsideParticipation;
                }
            }
        }
        let daily = env
            .env
            .daily_tradable_state(
                &raw_open,
                &participation,
                StateBenchmark::Open,
                state_budget,
            )
            .map_err(|e| LabError::Internal(format!("backtest tradable state: {e:?}")))?;
        drop(raw_open);
        drop(participation);
        if daily.dates != req.dates || daily.instruments != req.instruments {
            return Err(LabError::Internal(
                "backtest state axes differ from request".into(),
            ));
        }
        let mut out = Vec::with_capacity(cells);
        for (idx, cell) in daily.cells.iter().enumerate() {
            let t = idx / n_assets;
            let i = idx % n_assets;
            out.push(match (cell.market, cell.participation) {
                (None, ParticipationState::OutsideParticipation) => {
                    // Exchange paused-listing (暂停上市, e.g. 300104.SZ 2019-05-13..2020-06-04):
                    // listed and not yet delisted, with no bar and no suspend_d row.
                    // Physically untradable -> map to Suspended so any existing holding
                    // stays pinned until resumption or delisting rather than failing as
                    // non-existent OutsideParticipation. Pre-listing and limit-free trading
                    // days (finite bar) remain strictly OutsideParticipation.
                    let ymd = date_to_ymd_i64(Date::try_from(req.dates[t]).map_err(|_| {
                        LabError::Internal("backtest date out of civil Date range".into())
                    })?);
                    let listed_pre_delist = list_delist_ymds[i].is_some_and(|(listed, delist)| {
                        ymd >= listed && delist.is_none_or(|d| ymd < d)
                    });
                    let no_bar = !(open_values[idx].is_finite() && open_values[idx] > 0.0)
                        && !(close_values[idx].is_finite() && close_values[idx] > 0.0);
                    if listed_pre_delist && no_bar {
                        TradableState::Suspended as u8
                    } else {
                        TradableState::OutsideParticipation as u8
                    }
                }
                (Some(MarketTradableState::Normal), _) => TradableState::Normal as u8,
                (Some(MarketTradableState::Suspended), _) => TradableState::Suspended as u8,
                (Some(MarketTradableState::LimitUp), _) => TradableState::LimitUp as u8,
                (Some(MarketTradableState::LimitDown), _) => TradableState::LimitDown as u8,
                (Some(MarketTradableState::Delisted), _) => TradableState::Delisted as u8,
                (None, ParticipationState::InUniverse) => {
                    return Err(LabError::Internal(
                        "backtest state market/participation pair invalid".into(),
                    ));
                }
            });
        }
        out
    };

    let out = CachedMarket {
        open: open_values,
        close: close_values,
        vwap: vwap_values,
        states,
    };
    if let Some(ref dir) = req.cache_dir {
        write_market_binary(&dir.join(format!("market_{cache_key}.bin")), &out)?;
    }
    Ok(out)
}

pub(crate) fn decode_states(bytes: &[u8]) -> Result<Vec<TradableState>, LabError> {
    bytes
        .iter()
        .map(|&b| {
            decode_tradable_state_u8(b).ok_or_else(|| {
                LabError::Internal(format!("explicit weights cached state {b} invalid"))
            })
        })
        .collect()
}

pub(crate) fn select_execution_prices(market: &CachedMarket, exec: ExplicitExecution) -> &[f64] {
    match exec {
        ExplicitExecution::Vwap => &market.vwap,
        ExplicitExecution::Open => &market.open,
        ExplicitExecution::Close => &market.close,
    }
}

/// Fill strictly pre-listing leading-NaN price cells with a neutral sentinel `1.0`
/// only when the instrument has exact zero target weight and `Suspended` state on
/// those days. Any nonzero weight on a missing price fails closed immediately.
type PreparedLongOnlyPrices = (Vec<f64>, Vec<f64>, Vec<f64>);

fn prepare_long_only_prices(
    weights: &[f64],
    close_raw: &[f64],
    exec_raw: &[f64],
    states: &mut [TradableState],
    symbols: &[String],
    n_dates: usize,
    n_assets: usize,
) -> Result<PreparedLongOnlyPrices, LabError> {
    let mut close = close_raw.to_vec();
    let mut exec = exec_raw.to_vec();
    for i in 0..n_assets {
        let sym = symbols.get(i).map_or("?", String::as_str);
        let mut seen_valid = false;
        for t in 0..n_dates {
            let idx = t * n_assets + i;
            if matches!(states[idx], TradableState::OutsideParticipation) && weights[idx] != 0.0 {
                return Err(LabError::Internal(format!(
                    "backtest assigned nonzero weight ({}) to outside-participation cell without tradability state (t={t}, symbol={sym}, asset_index={i})",
                    weights[idx]
                )));
            }
            let c_ok = close[idx].is_finite() && close[idx] > 0.0;
            let x_ok = exec[idx].is_finite() && exec[idx] > 0.0;
            if c_ok && x_ok {
                seen_valid = true;
                continue;
            }
            if !seen_valid {
                if weights[idx] != 0.0 {
                    return Err(LabError::Internal(format!(
                        "backtest assigned nonzero weight ({}) to pre-listing/missing price (t={t}, symbol={sym}, asset_index={i})",
                        weights[idx]
                    )));
                }
                close[idx] = 1.0;
                exec[idx] = 1.0;
                states[idx] = TradableState::Suspended;
            }
        }
    }
    // Lagged close as FixedAtDecision sizing price (t=0 uses close[0] because
    // row 0 is gated by eff_warmup >= 1 and never executes).
    let mut sizing = vec![0.0; n_dates * n_assets];
    for i in 0..n_assets {
        sizing[i] = close[i];
        let mut prev_valid = if close[i].is_finite() && close[i] > 0.0 {
            close[i]
        } else {
            1.0
        };
        for t in 1..n_dates {
            let idx = t * n_assets + i;
            sizing[idx] = prev_valid;
            if close[idx].is_finite() && close[idx] > 0.0 {
                prev_valid = close[idx];
            }
        }
    }
    Ok((close, exec, sizing))
}

fn compound_nav(returns: &[f64], booksize: f64) -> Vec<f64> {
    let mut nav = Vec::with_capacity(returns.len());
    let mut level = booksize;
    for r in returns {
        level *= 1.0 + *r;
        nav.push(level);
    }
    nav
}

fn additive_nav(returns: &[f64], booksize: f64) -> Vec<f64> {
    let mut nav = Vec::with_capacity(returns.len());
    let mut cum = 0.0;
    for r in returns {
        cum += *r;
        nav.push(booksize * (1.0 + cum));
    }
    nav
}

pub fn summarize_backtest(
    req: &ExplicitWeightsRequest,
    warmup_days: usize,
    returns: &[f64],
    nav: &[f64],
    turnover: &[f64],
    compound: bool,
) -> BacktestSummary {
    let mut summary =
        summarize_backtest_series(req.booksize, warmup_days, returns, nav, turnover, compound);
    if summary.active_days == 0 {
        return summary;
    }
    let n_dates = returns.len();
    let n_assets = req.instruments.len();
    let active_start = warmup_days.min(n_dates);
    let n = summary.active_days;
    for (i, sym) in req.symbols.iter().enumerate() {
        let mean_w = (active_start..n_dates)
            .map(|t| req.weights[t * n_assets + i])
            .sum::<f64>()
            / (n as f64);
        summary
            .holding_share
            .insert(sym.clone(), (mean_w * 10_000.0).round() / 10_000.0);
    }
    summary
}

/// Resolve `InstrumentId`s to canonical `ts_code` strings via `lab`'s bound `data_env`.
pub fn resolve_symbols(
    lab: &AlfarsLab,
    instruments: &[InstrumentId],
) -> Result<Vec<String>, LabError> {
    let env = lab
        .data_env
        .as_ref()
        .ok_or_else(|| LabError::Internal("backtest requires AlfarsLab.from_config".into()))?;
    instruments
        .iter()
        .map(|id| {
            env.env
                .symbol_ids
                .get(&id.as_u64())
                .cloned()
                .ok_or_else(|| {
                    LabError::Internal(format!(
                        "cannot resolve symbol for instrument id {}",
                        id.as_u64()
                    ))
                })
        })
        .collect()
}

fn execute_kernel(
    req: &ExplicitWeightsRequest,
    resolved: ExplicitMode,
    warmup_days: usize,
    market: &CachedMarket,
    adv_plane: Option<&[f64]>,
) -> Result<ExplicitWeightsReport, LabError> {
    let n_dates = req.dates.len();
    let n_assets = req.instruments.len();
    let shifted_weights: Option<Vec<f64>> = if req.extra_lag_sessions > 0 {
        let mut sw = vec![0.0_f64; req.weights.len()];
        let lag = req.extra_lag_sessions.min(n_dates);
        if lag < n_dates && n_assets > 0 {
            let copy_elems = (n_dates - lag) * n_assets;
            if let (Some(dst), Some(src)) = (
                sw.get_mut(lag * n_assets..lag * n_assets + copy_elems),
                req.weights.get(..copy_elems),
            ) {
                dst.copy_from_slice(src);
            }
        }
        Some(sw)
    } else {
        None
    };
    let shifted_skip_rebalance: Option<Vec<bool>> = if req.extra_lag_sessions > 0 {
        req.skip_rebalance.as_ref().map(|skip| {
            let mut shifted = vec![false; skip.len()];
            let lag = req.extra_lag_sessions.min(n_dates).min(skip.len());
            let copy_len = skip.len().saturating_sub(lag);
            if let (Some(dst), Some(src)) =
                (shifted.get_mut(lag..lag + copy_len), skip.get(..copy_len))
            {
                dst.copy_from_slice(src);
            }
            shifted
        })
    } else {
        None
    };
    let eff_weights: &[f64] = shifted_weights.as_deref().unwrap_or(&req.weights);
    let eff_skip_rebalance: Option<&[bool]> = shifted_skip_rebalance
        .as_deref()
        .or(req.skip_rebalance.as_deref());
    let eff_warmup_days = warmup_days
        .saturating_add(req.extra_lag_sessions)
        .min(n_dates);
    let exec_prices = select_execution_prices(market, req.execution);
    let daily_costs = resolve_daily_costs(&req.dates, &req.cost, req.fee_schedule);
    let use_account_engine = req.sizing == ExplicitSizing::Nav
        || req.lot_size.is_some()
        || matches!(req.slippage_model, NavSlippageModel::SqrtImpact { .. })
        || req.min_commission > 0.0;

    if use_account_engine {
        if req.tier == ExplicitTier::T1 {
            return Err(LabError::Internal(
                "sizing='nav', lot_size, min_commission, and sqrt_impact slippage require stateful account execution (not stateless T1)"
                    .into(),
            ));
        }
        let states = decode_states(&market.states)?;
        let schedule = match req.rebalance {
            ExplicitRebalance::Daily => RebalanceSchedule::Daily,
            ExplicitRebalance::Sparse { threshold } => RebalanceSchedule::Sparse { threshold },
        };
        let buy_commission_rate = Some(req.buy_commission_rate.unwrap_or(req.cost.buy_fee));
        let sell_commission_rate = Some(req.sell_commission_rate.unwrap_or(req.cost.sell_fee));
        let cfg = NavAccountConfig {
            booksize: req.booksize,
            schedule,
            warmup_days: eff_warmup_days,
            allow_cash: req.allow_cash,
            lot_size: req.lot_size,
            lot_rounding: req.lot_rounding,
            slippage_model: req.slippage_model,
            min_trade_delta: 0.0,
            skip_rebalance: eff_skip_rebalance.map(<[bool]>::to_vec),
            allow_short: resolved == ExplicitMode::Signed,
            sell_before_buy: true,
            contract_multipliers: req.contract_multipliers.clone(),
            min_commission: req.min_commission,
            buy_commission_rate,
            sell_commission_rate,
        };
        let out = run_nav_account_weights(
            eff_weights,
            &market.close,
            exec_prices,
            &states,
            adv_plane,
            n_dates,
            n_assets,
            &req.cost,
            daily_costs.as_deref(),
            &cfg,
        )
        .map_err(|e| LabError::Internal(format!("Account NAV kernel: {e}")))?;
        let summary = summarize_backtest(
            req,
            eff_warmup_days,
            &out.ret,
            &out.nav,
            &out.turnover,
            true,
        );
        return Ok(ExplicitWeightsReport {
            schema_version: RESULT_SCHEMA.into(),
            dates: req.dates.clone(),
            returns: out.ret,
            nav: out.nav,
            pnl: out.pnl,
            turnover: out.turnover,
            summary,
            cache_hit: false,
            turnover_convention: default_turnover_convention(),
            cost: Some(out.cost),
            n_holdings: Some(out.n_holdings),
            cash_ratio: Some(out.cash_ratio),
        });
    }

    match req.tier {
        ExplicitTier::T1 => {
            if daily_costs.is_some() {
                return Err(LabError::Internal(
                    "T1 backtest requires constant fees; use tier='t2' for fee_schedule='cn_ashare_pit' or 'cn_cb_pit'"
                        .into(),
                ));
            }
            let w_rows: Vec<Vec<f64>> = eff_weights
                .chunks_exact(n_assets)
                .map(|r| r.to_vec())
                .collect();
            let c_rows: Vec<Vec<f64>> = market
                .close
                .chunks_exact(n_assets)
                .map(|r| r.to_vec())
                .collect();
            let x_rows: Vec<Vec<f64>> = exec_prices
                .chunks_exact(n_assets)
                .map(|r| r.to_vec())
                .collect();
            let cost = T1CostDecl {
                buy_fee: req.cost.buy_fee,
                sell_fee: req.cost.sell_fee,
                buy_slippage: req.cost.buy_slippage,
                sell_slippage: req.cost.sell_slippage,
            };
            let nav_mode = match resolved {
                ExplicitMode::LongOnly => NavMode::Compound,
                ExplicitMode::Signed | ExplicitMode::Auto => NavMode::Additive,
            };
            let out = t1_nav(
                &w_rows,
                &c_rows,
                &x_rows,
                &cost,
                req.booksize,
                nav_mode,
                None,
                None,
            );
            let mut turnover = vec![0.0; n_dates];
            for t in 0..n_dates {
                let mut tv = 0.0;
                for i in 0..n_assets {
                    let prev = if t == 0 { 0.0 } else { w_rows[t - 1][i] };
                    tv += (w_rows[t][i] - prev).abs();
                }
                turnover[t] = tv;
            }
            let nav: Vec<f64> = out.nav.into_iter().skip(1).collect();
            let pnl: Vec<f64> = out
                .ret
                .iter()
                .enumerate()
                .map(|(t, r)| {
                    if nav_mode == NavMode::Compound {
                        let prev_nav = if t == 0 { req.booksize } else { nav[t - 1] };
                        prev_nav * *r
                    } else {
                        req.booksize * *r
                    }
                })
                .collect();
            let summary = summarize_backtest(
                req,
                eff_warmup_days,
                &out.ret,
                &nav,
                &turnover,
                nav_mode == NavMode::Compound,
            );
            Ok(ExplicitWeightsReport {
                schema_version: RESULT_SCHEMA.into(),
                dates: req.dates.clone(),
                returns: out.ret,
                nav,
                pnl,
                turnover,
                summary,
                cache_hit: false,
                turnover_convention: default_turnover_convention(),
                cost: None,
                n_holdings: None,
                cash_ratio: None,
            })
        }
        ExplicitTier::T2 => match resolved {
            ExplicitMode::Signed => {
                let mut row_states = Vec::with_capacity(n_dates);
                let row0_nonzero = eff_weights[..n_assets].iter().any(|v| v.to_bits() != 0);
                let mut active_seen = req.pre_lagged && row0_nonzero;
                if active_seen {
                    row_states.push(WeightRowState::Active);
                } else {
                    row_states.push(WeightRowState::NoExecution(NoExecutionReason::UpstreamLag));
                }
                for row in eff_weights.chunks_exact(n_assets).skip(1) {
                    let all_zero = row.iter().all(|v| v.to_bits() == 0);
                    if !active_seen && all_zero {
                        row_states.push(WeightRowState::NoExecution(
                            NoExecutionReason::FormationWarmup,
                        ));
                    } else {
                        active_seen = true;
                        row_states.push(WeightRowState::Active);
                    }
                }
                let states = decode_states(&market.states)?;
                let schedule = match req.rebalance {
                    ExplicitRebalance::Daily => RebalanceSchedule::Daily,
                    ExplicitRebalance::Sparse { threshold } => {
                        RebalanceSchedule::Sparse { threshold }
                    }
                };
                let kernel = serial_matrix_signed_general_writeoff(
                    eff_weights,
                    &row_states,
                    &market.close,
                    exec_prices,
                    &states,
                    n_dates,
                    n_assets,
                    &req.cost,
                    daily_costs.as_deref(),
                    &schedule,
                    FixedBooksizeAdditive {
                        booksize: req.booksize,
                    },
                    eff_skip_rebalance,
                )
                .map_err(|e| {
                    let exec_field = explicit_execution_field_name(req.execution);
                    let enriched = enrich_executor_coords(
                        &e.to_string(),
                        &req.dates,
                        &req.symbols,
                        exec_field,
                    );
                    LabError::Internal(format!("T2 signed kernel: {enriched}"))
                })?;
                let nav = additive_nav(&kernel.returns, req.booksize);
                let summary = summarize_backtest(
                    req,
                    eff_warmup_days,
                    &kernel.returns,
                    &nav,
                    &kernel.executed_turnover,
                    false,
                );
                Ok(ExplicitWeightsReport {
                    schema_version: RESULT_SCHEMA.into(),
                    dates: req.dates.clone(),
                    returns: kernel.returns,
                    nav,
                    pnl: kernel.net_pnl,
                    turnover: kernel.executed_turnover,
                    summary,
                    cache_hit: false,
                    turnover_convention: default_turnover_convention(),
                    cost: None,
                    n_holdings: None,
                    cash_ratio: None,
                })
            }
            ExplicitMode::LongOnly => {
                let mut states = decode_states(&market.states)?;
                let (close, exec, sizing) = prepare_long_only_prices(
                    eff_weights,
                    &market.close,
                    exec_prices,
                    &mut states,
                    &req.symbols,
                    n_dates,
                    n_assets,
                )?;
                let (model, sizing_opt) = match req.execution {
                    ExplicitExecution::Vwap => (
                        OrderExecutionModel {
                            benchmark: ExecutionBenchmark::CanonicalDailyVwap,
                            sizing: SizingPolicy::ContinuousSizing,
                        },
                        None,
                    ),
                    ExplicitExecution::Open => (
                        OrderExecutionModel {
                            benchmark: ExecutionBenchmark::Open,
                            sizing: SizingPolicy::FixedAtDecision,
                        },
                        Some(sizing.as_slice()),
                    ),
                    ExplicitExecution::Close => (
                        OrderExecutionModel {
                            benchmark: ExecutionBenchmark::Close,
                            sizing: SizingPolicy::FixedAtDecision,
                        },
                        Some(sizing.as_slice()),
                    ),
                };
                let schedule = match req.rebalance {
                    ExplicitRebalance::Daily => RebalanceSchedule::Daily,
                    ExplicitRebalance::Sparse { threshold } => {
                        RebalanceSchedule::Sparse { threshold }
                    }
                };
                let kernel = serial_matrix_t2_with_cost_schedule_and_skip(
                    eff_weights,
                    &close,
                    sizing_opt,
                    &exec,
                    &states,
                    n_dates,
                    n_assets,
                    &req.cost,
                    daily_costs.as_deref(),
                    &model,
                    &schedule,
                    eff_warmup_days,
                    1e-12,
                    req.allow_cash,
                    req.pre_lagged && eff_warmup_days == 0,
                    eff_skip_rebalance,
                )
                .map_err(|e| {
                    let exec_field = explicit_execution_field_name(req.execution);
                    let enriched = enrich_executor_coords(
                        &e.to_string(),
                        &req.dates,
                        &req.symbols,
                        exec_field,
                    );
                    LabError::Internal(format!("T2 long-only kernel: {enriched}"))
                })?;
                let nav = if req.allow_cash {
                    additive_nav(&kernel.pnl, req.booksize)
                } else {
                    compound_nav(&kernel.ret, req.booksize)
                };
                // Carbon Round-2 N1: under `allow_cash = true` (`sigma_w_waiver`),
                // `nav` accumulates booksize-normalized `kernel.pnl`, whereas
                // `kernel.ret` is holdings-normalized (`pnl / open_asset`).
                let summary_ret = if req.allow_cash {
                    &kernel.pnl
                } else {
                    &kernel.ret
                };
                let summary = summarize_backtest(
                    req,
                    eff_warmup_days,
                    summary_ret,
                    &nav,
                    &kernel.turnover,
                    !req.allow_cash,
                );
                let pnl: Vec<f64> = kernel.pnl.into_iter().map(|v| v * req.booksize).collect();
                Ok(ExplicitWeightsReport {
                    schema_version: RESULT_SCHEMA.into(),
                    dates: req.dates.clone(),
                    returns: kernel.ret,
                    nav,
                    pnl,
                    turnover: kernel.turnover,
                    summary,
                    cache_hit: false,
                    turnover_convention: default_turnover_convention(),
                    cost: None,
                    n_holdings: None,
                    cash_ratio: None,
                })
            }
            ExplicitMode::Auto => unreachable!(),
        },
    }
}

pub(crate) fn load_or_build_market(
    lab: &mut AlfarsLab,
    probe_req: &ExplicitWeightsRequest,
    caller_live_bytes: u64,
) -> Result<(String, std::sync::Arc<CachedMarket>, bool), LabError> {
    let dataset_tag = lab
        .data_env
        .as_ref()
        .and_then(|env| resolve_market_dataset(&env.env).ok())
        .unwrap_or_default();
    let source_fp = compute_market_source_fingerprint(lab, &dataset_tag);
    let eff_limit = resolve_limit_rule_for_schedule(probe_req.limit_rule, probe_req.fee_schedule);
    let market_key = hash_json(&(
        MARKET_SCHEMA,
        &dataset_tag,
        &source_fp,
        &probe_req.dates,
        &probe_req.instruments,
        probe_req.research_cutoff.micros(),
        probe_req.ignore_tradability,
        probe_req.execution,
        eff_limit,
        probe_req.outside_participation.as_deref().map(|m| {
            hex(Sha256::digest(
                m.iter().map(|&b| u8::from(b)).collect::<Vec<_>>(),
            ))
        }),
    ))?;
    let (market, hit): (std::sync::Arc<CachedMarket>, bool) =
        if let Some(cached) = lab.market_cache.as_ref().filter(|c| c.key == market_key) {
            (std::sync::Arc::clone(&cached.market), true)
        } else {
            lab.evict_market_cache();
            lab.evict_postprocess_cache();
            let disk_path = probe_req
                .cache_dir
                .as_ref()
                .map(|dir| dir.join(format!("market_{market_key}.bin")));
            let disk_hit = disk_path.as_ref().is_some_and(|p| p.exists());
            let loaded = if disk_hit {
                read_market_binary(disk_path.as_ref().expect("disk_path verified"))?
            } else {
                build_market(lab, probe_req, &market_key, caller_live_bytes)?
            };
            let arc = std::sync::Arc::new(loaded);
            let bytes = arc.bytes();
            lab.market_cache = Some(SessionCachedMarket {
                key: market_key.clone(),
                market: std::sync::Arc::clone(&arc),
                bytes,
            });
            (arc, disk_hit)
        };
    Ok((market_key, market, hit))
}

pub fn run_explicit_weights(
    lab: &mut AlfarsLab,
    req: &ExplicitWeightsRequest,
) -> Result<ExplicitWeightsReport, LabError> {
    let (cells, resolved, warmup_days) = validate(req)?;
    let dataset_tag = lab
        .data_env
        .as_ref()
        .and_then(|env| resolve_market_dataset(&env.env).ok())
        .unwrap_or_default();
    let source_fp = compute_market_source_fingerprint(lab, &dataset_tag);
    let eff_limit = resolve_limit_rule_for_schedule(req.limit_rule, req.fee_schedule);
    let market_key = hash_json(&(
        MARKET_SCHEMA,
        &dataset_tag,
        &source_fp,
        &req.dates,
        &req.instruments,
        req.research_cutoff.micros(),
        req.ignore_tradability,
        req.execution,
        eff_limit,
        req.outside_participation.as_deref().map(|m| {
            hex(Sha256::digest(
                m.iter().map(|&b| u8::from(b)).collect::<Vec<_>>(),
            ))
        }),
    ))?;
    let mults_bits: Option<Vec<u64>> = req
        .contract_multipliers
        .as_ref()
        .map(|v| v.iter().map(|m| m.to_bits()).collect());
    let weight_key = hash_json(&(
        RESULT_SCHEMA,
        &market_key,
        &req.weights,
        req.booksize.to_bits(),
        req.cost,
        req.fee_schedule,
        req.max_task_allocation_bytes,
        req.tier,
        resolved,
        req.execution,
        req.rebalance,
        req.allow_cash,
        (
            req.sizing,
            req.limit_rule,
            req.lot_size,
            req.lot_rounding,
            req.extra_lag_sessions,
            req.slippage_model,
            &req.adv_field,
            req.pre_lagged,
        ),
        (
            &req.skip_rebalance,
            &mults_bits,
            req.min_commission.to_bits(),
            req.buy_commission_rate.map(f64::to_bits),
            req.sell_commission_rate.map(f64::to_bits),
        ),
    ))?;
    let result_path = req
        .cache_dir
        .as_ref()
        .map(|dir| dir.join(format!("result_{weight_key}.json")));
    if let Some(ref rp) = result_path
        && rp.exists()
        && let Ok(bytes) = fs::read(rp)
        && let Ok(mut report) = serde_json::from_slice::<ExplicitWeightsReport>(&bytes)
        && report.schema_version == RESULT_SCHEMA
        && report.dates == req.dates
        && report.returns.len() == req.dates.len()
        && report.nav.len() == req.dates.len()
        && report.pnl.len() == req.dates.len()
        && report.turnover.len() == req.dates.len()
    {
        report.cache_hit = true;
        return Ok(report);
    }
    let caller_live_bytes = (req.weights.capacity() as u64)
        .saturating_mul(std::mem::size_of::<f64>() as u64)
        .saturating_add(lab.retained_participation_cache_bytes());
    let (_mk, market, _hit) = load_or_build_market(lab, req, caller_live_bytes)?;
    if market.open.len() != cells
        || market.close.len() != cells
        || market.vwap.len() != cells
        || market.states.len() != cells
    {
        return Err(LabError::Internal(
            "explicit weights cached market shape mismatch".into(),
        ));
    }
    let adv_plane = load_optional_adv_plane(lab, req)?;
    let report = execute_kernel(req, resolved, warmup_days, &market, adv_plane.as_deref())?;
    if let Some(ref rp) = result_path {
        let bytes = serde_json::to_vec(&report)
            .map_err(|e| LabError::Internal(format!("explicit weights result encode: {e}")))?;
        atomic_write(rp, &bytes)?;
    }
    Ok(report)
}

/// Signal-level backtest request: loads market panel FIRST so unpriceable/suspended
/// instruments on rebalance dates are excluded from new buys, then runs `run_explicit_weights`.
#[allow(clippy::too_many_arguments)]
pub fn run_signal_backtest(
    lab: &mut AlfarsLab,
    dates: Vec<TradingDate>,
    instruments: Vec<InstrumentId>,
    symbols: Vec<String>,
    values: &[f64],
    valid_mask: &[bool],
    alloc: &SignalAllocation,
    mut base_req: ExplicitWeightsRequest,
) -> Result<ExplicitWeightsReport, LabError> {
    let n_dates = dates.len();
    let n_assets = instruments.len();
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| LabError::Internal("backtest D*N overflow".into()))?;
    if n_dates < 2 || n_assets == 0 {
        return Err(LabError::Internal(
            "backtest requires at least 2 dates and 1 instrument".into(),
        ));
    }
    let last_civil = Date::try_from(dates[n_dates - 1])
        .map_err(|_| LabError::Internal("backtest end date out of civil Date range".into()))?;
    check_lookahead(last_civil, base_req.research_cutoff)?;
    base_req.dates = dates;
    base_req.instruments = instruments;
    base_req.symbols = symbols;
    let caller_signal_bytes = (values.len() as u64)
        .saturating_mul(std::mem::size_of::<f64>() as u64)
        .saturating_add(valid_mask.len() as u64)
        .saturating_add(lab.retained_participation_cache_bytes());
    let (_mk, market, _hit) = load_or_build_market(lab, &base_req, caller_signal_bytes)?;
    if market.close.len() != cells {
        return Err(LabError::Internal(
            "signal backtest cached market shape mismatch".into(),
        ));
    }
    let exec_prices = select_execution_prices(&market, base_req.execution);
    let HeuristicWeights {
        weights,
        skip_rebalance,
    } = signal_to_weights(
        &SignalMatrixView {
            dates: &base_req.dates,
            values,
            valid_mask,
            symbols: &base_req.symbols,
        },
        alloc,
        Some((&market.close, exec_prices)),
    )
    .map_err(|e| LabError::Internal(e.to_string()))?;
    if base_req.skip_rebalance.is_none() && skip_rebalance.iter().any(|&s| s) {
        base_req.skip_rebalance = Some(skip_rebalance);
    }
    if alloc.top_k.is_none() && base_req.mode == ExplicitMode::Auto {
        base_req.mode = ExplicitMode::Signed;
    }
    if weights.iter().all(|v| v.to_bits() == 0) && base_req.mode != ExplicitMode::Signed {
        // AF-121: 100%-flat signal outputs (e.g. constant factor or no eligible names)
        // settle cleanly as zero-return, zero-turnover, constant-booksize.
        base_req.allow_cash = true;
    }
    base_req.weights = weights;
    run_explicit_weights(lab, &base_req)
}

#[derive(Debug, Clone)]
pub struct QuantileBacktestRequest {
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub symbols: Vec<String>,
    pub values: Vec<f64>,
    pub valid_mask: Vec<bool>,
    pub groups: usize,
    pub rebalance_every: usize,
    pub warmup: usize,
    pub auto_warmup: bool,
    pub research_cutoff: Timestamp,
    pub booksize: f64,
    pub cost: MatrixCostDecl,
    pub fee_schedule: FeeSchedule,
    pub max_task_allocation_bytes: u64,
    pub max_threads: Option<usize>,
    pub cache_dir: Option<PathBuf>,
    pub ignore_tradability: bool,
    pub execution: ExplicitExecution,
    pub rebalance: ExplicitRebalance,
    pub outside_participation: Option<Vec<bool>>,
    pub include_reverse_ls: bool,
    pub oos_start: Option<Date>,
    pub ic_horizon: usize,
    pub ic_horizons: Option<Vec<usize>>,
    pub ic_only: bool,
    pub return_series: bool,
    pub role_thresholds: RoleThresholds,
    pub mr_bootstrap_reps: usize,
    pub mr_block_len: f64,
    pub mr_seed: u64,
    pub factor_name: Option<String>,
    pub min_obs_policy: QuantileMinObsPolicy,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantileBudgetTelemetry {
    pub max_bytes: u64,
    pub max_threads_requested: Option<usize>,
    pub workers_admitted: usize,
    pub peak_active_workers: usize,
    pub retained_pool_bytes: u64,
    pub shared_bytes: u64,
    pub per_job_bytes: u64,
    pub peak_planned_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IcDecayHorizonSummary {
    pub horizon: usize,
    pub open: RankIcSummary,
    pub vwap: RankIcSummary,
    pub close: RankIcSummary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CausalOosSummary {
    pub direction: String,
    pub is_mean_rank_ic_vwap: f64,
    pub is_ann_icir_vwap: f64,
    pub is_daily_icir_vwap: f64,
    pub oos_mean_rank_ic_vwap: f64,
    pub oos_ann_icir_vwap: f64,
    pub oos_daily_icir_vwap: f64,
    pub oos_mean_rank_ic_close: f64,
    pub oos_ann_icir_close: f64,
    pub role_thresholds: RoleThresholds,
    pub is_role: DecileRole,
    pub oos_role: DecileRole,
    pub oos_net: QuantileSliceSummary,
    pub oos_gross: QuantileSliceSummary,
    pub is_net: QuantileSliceSummary,
    pub is_gross: QuantileSliceSummary,
    pub is_long_only: LongOnlyExcessSummary,
    pub oos_long_only: LongOnlyExcessSummary,
    pub is_decile_geometry: DecileGeometrySummary,
    pub oos_decile_geometry: DecileGeometrySummary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantileGroupSummary {
    pub active_days: usize,
    pub total_return: f64,
    pub ann_return: f64,
    pub ann_vol: f64,
    pub sharpe: f64,
    pub max_drawdown: f64,
    pub calmar: f64,
    pub avg_daily_turnover: f64,
    pub ann_turnover: f64,
    pub wall_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_summary: Option<QuantileSliceSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oos_summary: Option<QuantileSliceSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nav: Option<Vec<f64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantileTimings {
    pub weights_s: f64,
    pub market_load_s: f64,
    pub market_cache_hit: bool,
    pub q1_t2_s: f64,
    pub q2_to_qn_t2_avg_s: f64,
    pub all_groups_t2_s: f64,
    pub ls_net_t2_s: f64,
    pub ls_gross_t2_s: f64,
    pub rank_ic_s: f64,
    pub total_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantileBacktestReport {
    pub n_dates_total: usize,
    pub n_instruments: usize,
    pub window_full: [String; 2],
    pub window_active: [String; 2],
    pub effective_warmup: usize,
    pub groups: usize,
    pub ic_horizon: usize,
    pub ic_only: bool,
    pub execution: String,
    #[serde(default = "default_turnover_convention")]
    pub turnover_convention: String,
    pub coverage: QuantileCoverage,
    pub timings: QuantileTimings,
    pub budget: QuantileBudgetTelemetry,
    pub deciles: Vec<(String, QuantileGroupSummary)>,
    pub deciles_gross: Vec<(String, QuantileGroupSummary)>,
    pub ew_gross: QuantileGroupSummary,
    pub decile_geometry: DecileGeometryBlock,
    pub top_minus_bottom_net: QuantileGroupSummary,
    pub top_minus_bottom_gross: QuantileGroupSummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bottom_minus_top_net: Option<QuantileGroupSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bottom_minus_top_gross: Option<QuantileGroupSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub causal_summary: Option<CausalOosSummary>,
    pub rank_ic_open: RankIcSummary,
    pub rank_ic_vwap: RankIcSummary,
    pub rank_ic_close: RankIcSummary,
    pub rank_autocorr: RankAutocorrSummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ic_decay: Option<BTreeMap<usize, IcDecayHorizonSummary>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub series_dates: Option<Vec<String>>,
}

fn round_secs(elapsed: std::time::Duration) -> f64 {
    (elapsed.as_secs_f64() * 1000.0).round() / 1000.0
}

/// Partition a 1-session-lagged cross-sectional signal into `groups` equal-weight
/// quantile portfolios (`Q1` = lowest score .. `Q{groups}` = highest) plus a
/// `Q{groups} - Q1` (+1/-1) long-short portfolio using deterministic `array_split` sizing.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn build_quantile_weights(
    dates: &[TradingDate],
    values: &[f64],
    valid_mask: &[bool],
    symbols: &[String],
    n_dates: usize,
    n_assets: usize,
    groups: usize,
    rebalance_every: usize,
    warmup: usize,
) -> Result<(Vec<Vec<f64>>, Vec<f64>, QuantileCoverage), LabError> {
    let (assign, coverage) = build_quantile_assignment(
        dates,
        values,
        valid_mask,
        symbols,
        n_dates,
        n_assets,
        groups,
        rebalance_every,
        warmup,
        false,
        None,
        None,
        QuantileMinObsPolicy::Raise,
    )
    .map_err(|e| LabError::Internal(e.to_string()))?;
    let group_w = (0..groups).map(|g| assign.materialize_group(g)).collect();
    let ls_w = assign.materialize_ls();
    Ok((group_w, ls_w, coverage))
}

/// Pre-prepared immutable long-only market buffers shared across all `Q1..Q{groups}`
/// workers so each parallel T2 run avoids cloning `close`/`exec`/`states` or
/// allocating unused `sizing` arrays under `execution="vwap"`.
struct SharedLongOnlyMarket {
    close: Vec<f64>,
    exec: Vec<f64>,
    sizing: Option<Vec<f64>>,
    states: Vec<TradableState>,
}

fn prepare_shared_long_only_market(
    assign: &QuantileAssignment,
    market: &CachedMarket,
    symbols: &[String],
    execution: ExplicitExecution,
) -> Result<SharedLongOnlyMarket, LabError> {
    let n_dates = assign.n_dates;
    let n_assets = assign.n_assets;
    let exec_raw = select_execution_prices(market, execution);
    let mut close = market.close.clone();
    let mut exec = exec_raw.to_vec();
    let mut states = decode_states(&market.states)?;
    for i in 0..n_assets {
        let sym = symbols.get(i).map_or("?", String::as_str);
        let mut seen_valid = false;
        for t in 0..n_dates {
            let idx = t * n_assets + i;
            if matches!(states[idx], TradableState::OutsideParticipation)
                && assign.group_of[idx] != 0
            {
                return Err(LabError::Internal(format!(
                    "backtest assigned nonzero quantile weight to outside-participation cell without tradability state (t={t}, symbol={sym}, asset_index={i})"
                )));
            }
            let c_ok = close[idx].is_finite() && close[idx] > 0.0;
            let x_ok = exec[idx].is_finite() && exec[idx] > 0.0;
            if c_ok && x_ok {
                seen_valid = true;
                continue;
            }
            if !seen_valid {
                if assign.group_of[idx] != 0 {
                    return Err(LabError::Internal(format!(
                        "backtest assigned nonzero quantile weight to pre-listing/missing price (t={t}, symbol={sym}, asset_index={i})"
                    )));
                }
                close[idx] = 1.0;
                exec[idx] = 1.0;
                states[idx] = TradableState::Suspended;
            }
        }
    }
    let sizing = match execution {
        ExplicitExecution::Vwap => None,
        ExplicitExecution::Open | ExplicitExecution::Close => {
            let mut buf = vec![0.0; n_dates * n_assets];
            for i in 0..n_assets {
                buf[i] = close[i];
                let mut prev_valid = if close[i].is_finite() && close[i] > 0.0 {
                    close[i]
                } else {
                    1.0
                };
                for t in 1..n_dates {
                    let idx = t * n_assets + i;
                    buf[idx] = prev_valid;
                    if close[idx].is_finite() && close[idx] > 0.0 {
                        prev_valid = close[idx];
                    }
                }
            }
            Some(buf)
        }
    };
    Ok(SharedLongOnlyMarket {
        close,
        exec,
        sizing,
        states,
    })
}

fn summarize_period_slice(
    booksize: f64,
    returns: &[f64],
    turnover: &[f64],
    compound: bool,
) -> QuantileSliceSummary {
    if returns.is_empty() {
        return QuantileSliceSummary {
            active_days: 0,
            total_return: 0.0,
            ann_return: 0.0,
            ann_vol: 0.0,
            sharpe: 0.0,
            max_drawdown: 0.0,
            calmar: 0.0,
            avg_daily_turnover: 0.0,
            ann_turnover: 0.0,
        };
    }
    let nav = if compound {
        compound_nav(returns, booksize)
    } else {
        additive_nav(returns, booksize)
    };
    let s = summarize_backtest_series(booksize, 0, returns, &nav, turnover, compound);
    QuantileSliceSummary {
        active_days: s.active_days,
        total_return: s.total_return,
        ann_return: s.ann_return,
        ann_vol: s.ann_vol,
        sharpe: s.sharpe,
        max_drawdown: s.max_drawdown,
        calmar: s.calmar,
        avg_daily_turnover: s.avg_daily_turnover,
        ann_turnover: s.ann_turnover,
    }
}

#[allow(clippy::too_many_arguments)]
fn summarize_compact_group(
    booksize: f64,
    warmup_days: usize,
    returns: &[f64],
    nav: &[f64],
    turnover: &[f64],
    wall_s: f64,
    oos_t: Option<usize>,
    compound: bool,
    return_series: bool,
) -> QuantileGroupSummary {
    let n_dates = returns.len();
    let active_start = warmup_days.min(n_dates);
    let active_nav = &nav[active_start..];
    let (is_summary, oos_summary) = if let Some(split_t) = oos_t {
        let split = split_t.clamp(active_start, n_dates);
        (
            Some(summarize_period_slice(
                booksize,
                &returns[active_start..split],
                &turnover[active_start..split],
                compound,
            )),
            Some(summarize_period_slice(
                booksize,
                &returns[split..n_dates],
                &turnover[split..n_dates],
                compound,
            )),
        )
    } else {
        (None, None)
    };
    let s = summarize_backtest_series(booksize, warmup_days, returns, nav, turnover, compound);
    let normalized_nav = if return_series {
        if s.active_days == 0 {
            Some(Vec::new())
        } else {
            let start_nav = if active_start > 0 {
                nav[active_start - 1]
            } else {
                booksize
            };
            let series: Vec<f64> = if compound {
                active_nav
                    .iter()
                    .map(|&v| if start_nav > 0.0 { v / start_nav } else { 1.0 })
                    .collect()
            } else {
                active_nav
                    .iter()
                    .map(|&v| {
                        if booksize > 0.0 {
                            1.0 + (v - start_nav) / booksize
                        } else {
                            1.0
                        }
                    })
                    .collect()
            };
            Some(series)
        }
    } else {
        None
    };
    QuantileGroupSummary {
        active_days: s.active_days,
        total_return: s.total_return,
        ann_return: s.ann_return,
        ann_vol: s.ann_vol,
        sharpe: s.sharpe,
        max_drawdown: s.max_drawdown,
        calmar: s.calmar,
        avg_daily_turnover: s.avg_daily_turnover,
        ann_turnover: s.ann_turnover,
        wall_s,
        is_summary,
        oos_summary,
        nav: normalized_nav,
    }
}

fn empty_group_summary() -> QuantileGroupSummary {
    QuantileGroupSummary {
        active_days: 0,
        total_return: 0.0,
        ann_return: 0.0,
        ann_vol: 0.0,
        sharpe: 0.0,
        max_drawdown: 0.0,
        calmar: 0.0,
        avg_daily_turnover: 0.0,
        ann_turnover: 0.0,
        wall_s: 0.0,
        is_summary: None,
        oos_summary: None,
        nav: None,
    }
}

fn empty_decile_geometry(groups: usize) -> DecileGeometryBlock {
    DecileGeometryBlock {
        full: DecileGeometrySummary {
            groups,
            spearman_mono: 0.0,
            linearity_r2: 0.0,
            step_pos_rate: 0.0,
            spread_gross_ann: 0.0,
            top_step_gross_ann: 0.0,
            ew_decile_mean_gross_ann: 0.0,
            long_share: None,
            top_gap: None,
            mr_pvalue: None,
            mr_studentized_pvalue: None,
        },
        is_summary: None,
        oos_summary: None,
    }
}

fn validate_quantile_request(
    req: &QuantileBacktestRequest,
) -> Result<(usize, usize, usize), LabError> {
    let n_dates = req.dates.len();
    let n_assets = req.instruments.len();
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| LabError::Internal("quantile backtest D*N overflow".into()))?;
    if !req.booksize.is_finite() || req.booksize <= 0.0 || req.max_task_allocation_bytes == 0 {
        return Err(LabError::ResourceLimit {
            detail: "quantile backtest booksize and max_bytes must be finite positive".into(),
        });
    }
    if req.dates.len() < 2
        || req.instruments.is_empty()
        || req.symbols.len() != req.instruments.len()
    {
        return Err(LabError::Internal(
            "quantile backtest requires at least 2 dates and 1 instrument".into(),
        ));
    }
    if !req.dates.windows(2).all(|p| p[0] < p[1])
        || !req.instruments.windows(2).all(|p| p[0] < p[1])
    {
        return Err(LabError::Internal(
            "quantile backtest date/instrument axes must be strictly increasing".into(),
        ));
    }
    let last_civil = Date::try_from(req.dates[n_dates - 1]).map_err(|_| {
        LabError::Internal("quantile backtest end date out of civil Date range".into())
    })?;
    check_lookahead(last_civil, req.research_cutoff)?;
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
    if req.ic_horizon == 0 {
        return Err(LabError::Internal("ic_horizon must be >= 1".into()));
    }
    if let Some(ref horizons) = req.ic_horizons {
        if horizons.is_empty() {
            return Err(LabError::Internal(
                "ic_horizons must be non-empty when provided".into(),
            ));
        }
        if horizons.contains(&0) {
            return Err(LabError::Internal("ic_horizons values must be >= 1".into()));
        }
    }
    req.role_thresholds
        .validate()
        .map_err(|e| LabError::Internal(e.to_string()))?;
    if !req.mr_block_len.is_finite() || req.mr_block_len <= 0.0 {
        return Err(LabError::Internal(format!(
            "mr_block_len must be finite positive (got {})",
            req.mr_block_len
        )));
    }
    Ok((n_dates, n_assets, cells))
}

fn probe_market_request(req: &QuantileBacktestRequest) -> ExplicitWeightsRequest {
    ExplicitWeightsRequest {
        dates: req.dates.clone(),
        instruments: req.instruments.clone(),
        symbols: req.symbols.clone(),
        weights: Vec::new(),
        research_cutoff: req.research_cutoff,
        booksize: req.booksize,
        cost: req.cost,
        fee_schedule: req.fee_schedule,
        max_task_allocation_bytes: req.max_task_allocation_bytes,
        max_threads: req.max_threads,
        cache_dir: req.cache_dir.clone(),
        ignore_tradability: req.ignore_tradability,
        tier: ExplicitTier::T2,
        mode: ExplicitMode::LongOnly,
        execution: req.execution,
        rebalance: req.rebalance,
        allow_cash: false,
        outside_participation: req.outside_participation.clone(),
        sizing: ExplicitSizing::Booksize,
        limit_rule: LimitRule::Auto,
        lot_size: None,
        lot_rounding: LotRoundingPolicy::Floor,
        extra_lag_sessions: 0,
        slippage_model: NavSlippageModel::Flat,
        adv_field: None,
        pre_lagged: false,
        skip_rebalance: None,
        contract_multipliers: None,
        min_commission: 0.0,
        buy_commission_rate: None,
        sell_commission_rate: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_ic_decay_map(
    req: &QuantileBacktestRequest,
    market: &CachedMarket,
    n_dates: usize,
    n_assets: usize,
    start_t: usize,
    rank_ic_open: &RankIcSummary,
    rank_ic_vwap: &RankIcSummary,
    rank_ic_close: &RankIcSummary,
) -> Option<BTreeMap<usize, IcDecayHorizonSummary>> {
    let horizons = req.ic_horizons.as_ref()?;
    let mut map = BTreeMap::new();
    for &h in horizons {
        if map.contains_key(&h) {
            continue;
        }
        let (open, vwap, close) = if h == req.ic_horizon {
            (
                rank_ic_open.clone(),
                rank_ic_vwap.clone(),
                rank_ic_close.clone(),
            )
        } else {
            (
                summarize_rank_ic_streaming(
                    &req.dates,
                    &req.values,
                    &req.valid_mask,
                    &market.open,
                    true,
                    h,
                    n_dates,
                    n_assets,
                    start_t,
                    req.oos_start,
                    false,
                ),
                summarize_rank_ic_streaming(
                    &req.dates,
                    &req.values,
                    &req.valid_mask,
                    &market.vwap,
                    true,
                    h,
                    n_dates,
                    n_assets,
                    start_t,
                    req.oos_start,
                    false,
                ),
                summarize_rank_ic_streaming(
                    &req.dates,
                    &req.values,
                    &req.valid_mask,
                    &market.close,
                    false,
                    h,
                    n_dates,
                    n_assets,
                    start_t,
                    req.oos_start,
                    false,
                ),
            )
        };
        map.insert(
            h,
            IcDecayHorizonSummary {
                horizon: h,
                open,
                vwap,
                close,
            },
        );
    }
    Some(map)
}

#[allow(clippy::too_many_arguments)]
fn run_quantile_backtest_with_market(
    req: &QuantileBacktestRequest,
    market: &CachedMarket,
    market_cache_hit: bool,
    market_load_s: f64,
    retained_pool_bytes: u64,
    max_threads_override: Option<usize>,
) -> Result<QuantileBacktestReport, LabError> {
    use super::strat_lgbm_research::parallel::{ResearchPool, Workers};

    let t_total = Instant::now();
    let (n_dates, n_assets, cells) = validate_quantile_request(req)?;
    if market.open.len() != cells
        || market.close.len() != cells
        || market.vwap.len() != cells
        || market.states.len() != cells
    {
        return Err(LabError::Internal(
            "quantile backtest cached market shape mismatch".into(),
        ));
    }

    let caller_signal_bytes = (req.values.capacity() as u64)
        .saturating_mul(std::mem::size_of::<f64>() as u64)
        .saturating_add(req.valid_mask.capacity() as u64);

    let exec_prices = select_execution_prices(market, req.execution);
    let min_start_t = req.warmup.max(1);
    let eff_max_threads = max_threads_override.or(req.max_threads);
    let execution_str = explicit_execution_field_name(req.execution).to_string();

    // Fast IC-only screening path (AF-014 / AF-097): decoupled completely from quantile
    // `groups` count checks and skips all T2 portfolio jobs.
    if req.ic_only {
        let t_ic = Instant::now();
        let start_t = if req.auto_warmup {
            (min_start_t..n_dates)
                .find(|&t| {
                    let row_off = t * n_assets;
                    (0..n_assets)
                        .filter(|&i| {
                            req.valid_mask[row_off + i] && req.values[row_off + i].is_finite()
                        })
                        .count()
                        >= 2
                })
                .unwrap_or(min_start_t)
        } else {
            min_start_t
        };
        let mut valid_counts: Vec<usize> = (start_t..n_dates)
            .map(|t| {
                let row_off = t * n_assets;
                (0..n_assets)
                    .filter(|&i| req.valid_mask[row_off + i] && req.values[row_off + i].is_finite())
                    .count()
            })
            .collect();
        valid_counts.sort_unstable();
        let n_active = valid_counts.len();
        let median = if n_active == 0 {
            0.0
        } else if n_active % 2 == 1 {
            valid_counts[n_active / 2] as f64
        } else {
            0.5 * ((valid_counts[n_active / 2 - 1] + valid_counts[n_active / 2]) as f64)
        };
        let coverage = QuantileCoverage {
            active_days: n_active,
            valid_min: valid_counts.first().copied().unwrap_or(0),
            valid_median: median,
            valid_max: valid_counts.last().copied().unwrap_or(0),
        };
        let rank_ic_open = summarize_rank_ic_streaming(
            &req.dates,
            &req.values,
            &req.valid_mask,
            &market.open,
            true,
            req.ic_horizon,
            n_dates,
            n_assets,
            start_t,
            req.oos_start,
            req.return_series,
        );
        let rank_ic_vwap = summarize_rank_ic_streaming(
            &req.dates,
            &req.values,
            &req.valid_mask,
            &market.vwap,
            true,
            req.ic_horizon,
            n_dates,
            n_assets,
            start_t,
            req.oos_start,
            req.return_series,
        );
        let rank_ic_close = summarize_rank_ic_streaming(
            &req.dates,
            &req.values,
            &req.valid_mask,
            &market.close,
            false,
            req.ic_horizon,
            n_dates,
            n_assets,
            start_t,
            req.oos_start,
            req.return_series,
        );
        let rank_autocorr = summarize_rank_autocorr(
            &req.dates,
            &req.values,
            &req.valid_mask,
            n_dates,
            n_assets,
            start_t,
            req.rebalance_every,
            req.oos_start,
        );
        let ic_decay = compute_ic_decay_map(
            req,
            market,
            n_dates,
            n_assets,
            start_t,
            &rank_ic_open,
            &rank_ic_vwap,
            &rank_ic_close,
        );
        let rank_ic_s = round_secs(t_ic.elapsed());
        let total_s = round_secs(t_total.elapsed());
        let series_dates = if req.return_series {
            Some(
                req.dates[start_t..]
                    .iter()
                    .map(|d| format_trading_ymd(*d))
                    .collect(),
            )
        } else {
            None
        };
        return Ok(QuantileBacktestReport {
            n_dates_total: n_dates,
            n_instruments: n_assets,
            window_full: [
                format_trading_ymd(req.dates[0]),
                format_trading_ymd(req.dates[n_dates - 1]),
            ],
            window_active: [
                format_trading_ymd(req.dates[start_t]),
                format_trading_ymd(req.dates[n_dates - 1]),
            ],
            effective_warmup: start_t,
            groups: req.groups,
            ic_horizon: req.ic_horizon,
            ic_only: true,
            execution: execution_str,
            turnover_convention: default_turnover_convention(),
            coverage,
            timings: QuantileTimings {
                weights_s: 0.0,
                market_load_s,
                market_cache_hit,
                q1_t2_s: 0.0,
                q2_to_qn_t2_avg_s: 0.0,
                all_groups_t2_s: 0.0,
                ls_net_t2_s: 0.0,
                ls_gross_t2_s: 0.0,
                rank_ic_s,
                total_s,
            },
            budget: QuantileBudgetTelemetry {
                max_bytes: req.max_task_allocation_bytes,
                max_threads_requested: eff_max_threads,
                workers_admitted: 1,
                peak_active_workers: 1,
                retained_pool_bytes,
                shared_bytes: retained_pool_bytes
                    .saturating_add(caller_signal_bytes)
                    .saturating_add(market.bytes()),
                per_job_bytes: 0,
                peak_planned_bytes: retained_pool_bytes
                    .saturating_add(caller_signal_bytes)
                    .saturating_add(market.bytes()),
            },
            deciles: Vec::new(),
            deciles_gross: Vec::new(),
            ew_gross: empty_group_summary(),
            decile_geometry: empty_decile_geometry(req.groups),
            top_minus_bottom_net: empty_group_summary(),
            top_minus_bottom_gross: empty_group_summary(),
            bottom_minus_top_net: None,
            bottom_minus_top_gross: None,
            causal_summary: None,
            rank_ic_open,
            rank_ic_vwap,
            rank_ic_close,
            rank_autocorr,
            ic_decay,
            series_dates,
        });
    }

    let t_w = Instant::now();
    let (assign, coverage) = build_quantile_assignment(
        &req.dates,
        &req.values,
        &req.valid_mask,
        &req.symbols,
        n_dates,
        n_assets,
        req.groups,
        req.rebalance_every,
        min_start_t,
        req.auto_warmup,
        Some((&market.close, exec_prices)),
        req.factor_name.as_deref(),
        req.min_obs_policy,
    )
    .map_err(|e| LabError::Internal(e.to_string()))?;
    let start_t = assign.start_t;
    let weights_s = round_secs(t_w.elapsed());

    // Pre-prepare shared immutable long-only market + signed states ONCE.
    let shared_lo = prepare_shared_long_only_market(&assign, market, &req.symbols, req.execution)?;
    let signed_states = decode_states(&market.states)?;
    let daily_costs = resolve_daily_costs(&req.dates, &req.cost, req.fee_schedule);
    let exec_prices_signed = select_execution_prices(market, req.execution);

    // Exact simultaneous live-set model for the parallel T2 stage:
    //   shared_bytes = retained_pool + participation_cache + caller_signal + cached_market
    //                + shared_lo + signed_states + compact_assignment + fixed_slack
    //   per_job_bytes = 1 dense weight matrix (D*N*8) + T2 kernel scratch
    let cached_market_bytes = market.bytes();
    let shared_lo_bytes = ((shared_lo.close.capacity()
        + shared_lo.exec.capacity()
        + shared_lo.sizing.as_ref().map_or(0, Vec::capacity)) as u64)
        .saturating_mul(std::mem::size_of::<f64>() as u64)
        .saturating_add(
            (shared_lo.states.capacity() as u64)
                .saturating_mul(std::mem::size_of::<TradableState>() as u64),
        );
    let signed_states_bytes = (signed_states.capacity() as u64)
        .saturating_mul(std::mem::size_of::<TradableState>() as u64);
    let date_f64_bytes = (n_dates as u64)
        .checked_mul(std::mem::size_of::<f64>() as u64)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "quantile per-date f64 accounting overflow".into(),
        })?;
    let retained_returns_bytes = (req.groups as u64)
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .and_then(|v| v.checked_mul(date_f64_bytes))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "quantile retained daily returns accounting overflow".into(),
        })?;
    let return_series_nav_bytes = if req.return_series {
        (req.groups as u64)
            .checked_add(1)
            .and_then(|v| v.checked_mul(date_f64_bytes))
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "quantile return_series NAV accounting overflow".into(),
            })?
    } else {
        0
    };
    let mr_scratch_bytes = if req.mr_bootstrap_reps > 0 && req.groups >= 2 {
        (req.mr_bootstrap_reps as u64)
            .checked_add(n_dates as u64)
            .and_then(|v| v.checked_mul((req.groups - 1) as u64))
            .and_then(|v| v.checked_mul(std::mem::size_of::<f64>() as u64))
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "quantile MR bootstrap scratch accounting overflow".into(),
            })?
    } else {
        0
    };
    let shared_bytes = retained_pool_bytes
        .checked_add(caller_signal_bytes)
        .and_then(|v| v.checked_add(cached_market_bytes))
        .and_then(|v| v.checked_add(shared_lo_bytes))
        .and_then(|v| v.checked_add(signed_states_bytes))
        .and_then(|v| v.checked_add(assign.bytes()))
        .and_then(|v| v.checked_add(retained_returns_bytes))
        .and_then(|v| v.checked_add(return_series_nav_bytes))
        .and_then(|v| v.checked_add(mr_scratch_bytes))
        .and_then(|v| v.checked_add(MARKET_FIXED_SLACK_BYTES))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "quantile backtest shared memory accounting overflow".into(),
        })?;
    let weight_matrix_bytes = (cells as u64)
        .checked_mul(std::mem::size_of::<f64>() as u64)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "quantile weight matrix accounting overflow".into(),
        })?;
    let gross_job_scratch_bytes =
        date_f64_bytes
            .checked_mul(2)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "quantile gross per-job scratch accounting overflow".into(),
            })?;
    let kernel_scratch_bytes = (n_assets as u64)
        .saturating_mul(128)
        .saturating_add((n_dates as u64).saturating_mul(128))
        .saturating_add(gross_job_scratch_bytes)
        .saturating_add(16 * 1024 * 1024);
    let per_job_bytes = weight_matrix_bytes
        .checked_add(kernel_scratch_bytes)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "quantile per-job memory accounting overflow".into(),
        })?;

    // Jobs:
    //   0..groups     => Q1..Q{groups}
    //   groups        => Top - Bottom PIT-net
    //   groups + 1    => Top - Bottom Gross
    //   groups + 2    => Bottom - Top PIT-net (when include_reverse_ls)
    //   groups + 3    => Bottom - Top Gross   (when include_reverse_ls)
    let n_jobs = req.groups + if req.include_reverse_ls { 4 } else { 2 };
    let oos_t = req
        .oos_start
        .map(|split| req.dates.partition_point(|d| *d < TradingDate::from(split)));
    let mut workers = Workers::resolve(eff_max_threads, true)?.capped(n_jobs);
    // Gracefully reduce worker thread count if thread stacks alone would push
    // a single concurrent job over `max_task_allocation_bytes`.
    while workers.count() > 1 {
        let min_with_workers = shared_bytes
            .saturating_add(workers.overhead()?)
            .saturating_add(per_job_bytes);
        if min_with_workers <= req.max_task_allocation_bytes {
            break;
        }
        workers = workers.capped(workers.count() - 1);
    }
    let pool = ResearchPool::new(workers, shared_bytes, req.max_task_allocation_bytes)?;

    let (lo_model, lo_sizing) = match req.execution {
        ExplicitExecution::Vwap => (
            OrderExecutionModel {
                benchmark: ExecutionBenchmark::CanonicalDailyVwap,
                sizing: SizingPolicy::ContinuousSizing,
            },
            None,
        ),
        ExplicitExecution::Open => (
            OrderExecutionModel {
                benchmark: ExecutionBenchmark::Open,
                sizing: SizingPolicy::FixedAtDecision,
            },
            shared_lo.sizing.as_deref(),
        ),
        ExplicitExecution::Close => (
            OrderExecutionModel {
                benchmark: ExecutionBenchmark::Close,
                sizing: SizingPolicy::FixedAtDecision,
            },
            shared_lo.sizing.as_deref(),
        ),
    };
    let lo_schedule = match req.rebalance {
        ExplicitRebalance::Daily => RebalanceSchedule::Daily,
        ExplicitRebalance::Sparse { threshold } => RebalanceSchedule::Sparse { threshold },
    };
    let mut signed_row_states = Vec::with_capacity(n_dates);
    signed_row_states.push(WeightRowState::NoExecution(NoExecutionReason::UpstreamLag));
    for t in 1..n_dates {
        let leading_unassigned = req.min_obs_policy == QuantileMinObsPolicy::SkipDay
            && assign.group_inv_size[t * req.groups] == 0.0;
        if t < start_t || leading_unassigned {
            signed_row_states.push(WeightRowState::NoExecution(
                NoExecutionReason::FormationWarmup,
            ));
        } else {
            signed_row_states.push(WeightRowState::Active);
        }
    }

    struct DecileJobOutput {
        net: QuantileGroupSummary,
        gross: QuantileGroupSummary,
        net_ret: Vec<f64>,
        gross_ret: Vec<f64>,
    }

    enum QuantileJobResult {
        Decile(Box<DecileJobOutput>),
        LongShort(Box<QuantileGroupSummary>),
    }

    let skip_mask: Option<&[bool]> = if assign.skip_rebalance.iter().any(|&s| s) {
        Some(assign.skip_rebalance.as_slice())
    } else {
        None
    };

    let job_costs: Vec<Result<u64, LabError>> = (0..n_jobs).map(|_| Ok(per_job_bytes)).collect();
    let mut job_results: Vec<Option<QuantileJobResult>> = (0..n_jobs).map(|_| None).collect();
    let t_t2_wall = Instant::now();
    pool.stream(
        &job_costs,
        |job_idx, _grant| {
            let t_j = Instant::now();
            if job_idx < req.groups {
                let weights = assign.materialize_group(job_idx);
                let kernel = serial_matrix_t2_with_cost_schedule_gross_and_skip(
                    &weights,
                    &shared_lo.close,
                    lo_sizing,
                    &shared_lo.exec,
                    &shared_lo.states,
                    n_dates,
                    n_assets,
                    &req.cost,
                    daily_costs.as_deref(),
                    &lo_model,
                    &lo_schedule,
                    start_t,
                    1e-12,
                    req.min_obs_policy == QuantileMinObsPolicy::SkipDay,
                    false,
                    skip_mask,
                )
                .map_err(|e| {
                    let exec_field = explicit_execution_field_name(req.execution);
                    let enriched = enrich_executor_coords(
                        &e.to_string(),
                        &req.dates,
                        &req.symbols,
                        exec_field,
                    );
                    LabError::Internal(format!("T2 quantile Q{} kernel: {enriched}", job_idx + 1))
                })?;
                let nav_net = compound_nav(&kernel.net.ret, req.booksize);
                let nav_gross = compound_nav(&kernel.gross_ret, req.booksize);
                let elapsed = round_secs(t_j.elapsed());
                let net_summary = summarize_compact_group(
                    req.booksize,
                    start_t,
                    &kernel.net.ret,
                    &nav_net,
                    &kernel.net.turnover,
                    elapsed,
                    oos_t,
                    true,
                    req.return_series,
                );
                let gross_summary = summarize_compact_group(
                    req.booksize,
                    start_t,
                    &kernel.gross_ret,
                    &nav_gross,
                    &kernel.net.turnover,
                    elapsed,
                    oos_t,
                    true,
                    req.return_series,
                );
                Ok(QuantileJobResult::Decile(Box::new(DecileJobOutput {
                    net: net_summary,
                    gross: gross_summary,
                    net_ret: kernel.net.ret,
                    gross_ret: kernel.gross_ret,
                })))
            } else {
                let ls_slot = job_idx - req.groups;
                let is_gross = ls_slot == 1 || ls_slot == 3;
                let is_reverse = ls_slot >= 2;
                let weights = if is_reverse {
                    assign.materialize_ls_reverse()
                } else {
                    assign.materialize_ls()
                };
                let (cost, schedule_costs) = if is_gross {
                    (
                        MatrixCostDecl {
                            buy_fee: 0.0,
                            sell_fee: 0.0,
                            buy_slippage: 0.0,
                            sell_slippage: 0.0,
                        },
                        None,
                    )
                } else {
                    (req.cost, daily_costs.as_deref())
                };
                let kernel = serial_matrix_signed_factor_writeoff_with_schedule_and_skip(
                    &weights,
                    &signed_row_states,
                    &market.close,
                    exec_prices_signed,
                    &signed_states,
                    n_dates,
                    n_assets,
                    &cost,
                    schedule_costs,
                    &lo_schedule,
                    FixedBooksizeAdditive {
                        booksize: req.booksize,
                    },
                    skip_mask,
                )
                .map_err(|e| LabError::Internal(format!("T2 signed L/S kernel: {e}")))?;
                let nav = additive_nav(&kernel.returns, req.booksize);
                let elapsed = round_secs(t_j.elapsed());
                Ok(QuantileJobResult::LongShort(Box::new(
                    summarize_compact_group(
                        req.booksize,
                        start_t,
                        &kernel.returns,
                        &nav,
                        &kernel.executed_turnover,
                        elapsed,
                        oos_t,
                        false,
                        req.return_series,
                    ),
                )))
            }
        },
        |job_idx, summary| {
            job_results[job_idx] = Some(summary);
            Ok(())
        },
    )?;
    let _t2_wall_s = round_secs(t_t2_wall.elapsed());

    let mut deciles = Vec::with_capacity(req.groups);
    let mut deciles_gross = Vec::with_capacity(req.groups);
    let mut decile_net_daily: Vec<Vec<f64>> = Vec::with_capacity(req.groups);
    let mut decile_gross_daily: Vec<Vec<f64>> = Vec::with_capacity(req.groups);
    let mut group_secs = Vec::with_capacity(req.groups);
    for (g, slot) in job_results.iter_mut().take(req.groups).enumerate() {
        let Some(QuantileJobResult::Decile(out)) = slot.take() else {
            unreachable!("decile job produces Decile result");
        };
        let DecileJobOutput {
            net,
            gross,
            net_ret,
            gross_ret,
        } = *out;
        group_secs.push(net.wall_s);
        let label = format!("Q{}", g + 1);
        deciles.push((label.clone(), net));
        deciles_gross.push((label, gross));
        decile_net_daily.push(net_ret);
        decile_gross_daily.push(gross_ret);
    }
    let take_ls = |slot: Option<QuantileJobResult>| -> QuantileGroupSummary {
        match slot {
            Some(QuantileJobResult::LongShort(s)) => *s,
            _ => unreachable!("L/S job produces LongShort result"),
        }
    };
    let top_minus_bottom_net = take_ls(job_results[req.groups].take());
    let top_minus_bottom_gross = take_ls(job_results[req.groups + 1].take());
    let (bottom_minus_top_net, bottom_minus_top_gross) = if req.include_reverse_ls {
        (
            Some(take_ls(job_results[req.groups + 2].take())),
            Some(take_ls(job_results[req.groups + 3].take())),
        )
    } else {
        (None, None)
    };
    let ls_net_t2_s = top_minus_bottom_net.wall_s;
    let ls_gross_t2_s = top_minus_bottom_gross.wall_s;

    // Factor-domain zero-cost daily equal-weight decile-average gross benchmark (CR-206).
    let inv_g = 1.0 / (req.groups as f64);
    let mut ew_gross_ret = vec![0.0_f64; n_dates];
    for (t, dst) in ew_gross_ret.iter_mut().enumerate() {
        let mut s = 0.0_f64;
        for daily in &decile_gross_daily {
            s += daily[t];
        }
        *dst = s * inv_g;
    }
    let ew_gross_nav = compound_nav(&ew_gross_ret, req.booksize);
    let zero_turnover = vec![0.0_f64; n_dates];
    let ew_gross = summarize_compact_group(
        req.booksize,
        start_t,
        &ew_gross_ret,
        &ew_gross_nav,
        &zero_turnover,
        0.0,
        oos_t,
        true,
        req.return_series,
    );

    // Normalized active slice indices shared by decile_geometry, MR bootstrap, and Long-Only excess (CR-206 D-6).
    let active_start = start_t.min(n_dates);
    let split_clamped = oos_t.map(|s| s.clamp(active_start, n_dates));

    let full_gross_ann: Vec<f64> = deciles_gross.iter().map(|(_, s)| s.ann_return).collect();
    let full_gross_slices: Vec<&[f64]> = decile_gross_daily
        .iter()
        .map(|v| &v[active_start..n_dates])
        .collect();
    let geom_full = compute_decile_geometry(
        &full_gross_ann,
        Some(MrBootstrapInput {
            daily: &full_gross_slices,
            reps: req.mr_bootstrap_reps,
            block_len: req.mr_block_len,
            seed: req.mr_seed,
            slice_tag: MR_SLICE_TAG_FULL,
        }),
    )
    .map_err(|e| LabError::Internal(e.to_string()))?;
    let (geom_is, geom_oos) = if let Some(split) = split_clamped {
        let is_gross_ann: Vec<f64> = deciles_gross
            .iter()
            .map(|(_, s)| s.is_summary.as_ref().map_or(0.0, |x| x.ann_return))
            .collect();
        let oos_gross_ann: Vec<f64> = deciles_gross
            .iter()
            .map(|(_, s)| s.oos_summary.as_ref().map_or(0.0, |x| x.ann_return))
            .collect();
        let is_gross_slices: Vec<&[f64]> = decile_gross_daily
            .iter()
            .map(|v| &v[active_start..split])
            .collect();
        let oos_gross_slices: Vec<&[f64]> = decile_gross_daily
            .iter()
            .map(|v| &v[split..n_dates])
            .collect();
        (
            Some(
                compute_decile_geometry(
                    &is_gross_ann,
                    Some(MrBootstrapInput {
                        daily: &is_gross_slices,
                        reps: req.mr_bootstrap_reps,
                        block_len: req.mr_block_len,
                        seed: req.mr_seed,
                        slice_tag: MR_SLICE_TAG_IS,
                    }),
                )
                .map_err(|e| LabError::Internal(e.to_string()))?,
            ),
            Some(
                compute_decile_geometry(
                    &oos_gross_ann,
                    Some(MrBootstrapInput {
                        daily: &oos_gross_slices,
                        reps: req.mr_bootstrap_reps,
                        block_len: req.mr_block_len,
                        seed: req.mr_seed,
                        slice_tag: MR_SLICE_TAG_OOS,
                    }),
                )
                .map_err(|e| LabError::Internal(e.to_string()))?,
            ),
        )
    } else {
        (None, None)
    };
    let decile_geometry = DecileGeometryBlock {
        full: geom_full,
        is_summary: geom_is,
        oos_summary: geom_oos,
    };

    let budget = QuantileBudgetTelemetry {
        max_bytes: req.max_task_allocation_bytes,
        max_threads_requested: eff_max_threads,
        workers_admitted: pool.workers(),
        peak_active_workers: pool.peak_active(),
        retained_pool_bytes,
        shared_bytes,
        per_job_bytes,
        peak_planned_bytes: pool.peak_allocation(),
    };

    // Streaming O(N)-scratch cross-sectional RankIC (run Open, VWAP, and Close in parallel
    // through the admitted pool when workers >= 2; AF-098).
    let t_ic = Instant::now();
    let ic_scratch_bytes = (n_assets as u64).saturating_mul(64).max(1);
    let ic_costs = [
        Ok(ic_scratch_bytes),
        Ok(ic_scratch_bytes),
        Ok(ic_scratch_bytes),
    ];
    let mut ic_out: [Option<RankIcSummary>; 3] = [None, None, None];
    pool.stream(
        &ic_costs,
        |idx, _grant| {
            let summary = match idx {
                0 => summarize_rank_ic_streaming(
                    &req.dates,
                    &req.values,
                    &req.valid_mask,
                    &market.vwap,
                    true,
                    req.ic_horizon,
                    n_dates,
                    n_assets,
                    start_t,
                    req.oos_start,
                    req.return_series,
                ),
                1 => summarize_rank_ic_streaming(
                    &req.dates,
                    &req.values,
                    &req.valid_mask,
                    &market.close,
                    false,
                    req.ic_horizon,
                    n_dates,
                    n_assets,
                    start_t,
                    req.oos_start,
                    req.return_series,
                ),
                _ => summarize_rank_ic_streaming(
                    &req.dates,
                    &req.values,
                    &req.valid_mask,
                    &market.open,
                    true,
                    req.ic_horizon,
                    n_dates,
                    n_assets,
                    start_t,
                    req.oos_start,
                    req.return_series,
                ),
            };
            Ok(summary)
        },
        |idx, summary| {
            ic_out[idx] = Some(summary);
            Ok(())
        },
    )?;
    let rank_ic_vwap = ic_out[0].take().expect("vwap RankIC completed");
    let rank_ic_close = ic_out[1].take().expect("close RankIC completed");
    let rank_ic_open = ic_out[2]
        .take()
        .ok_or_else(|| LabError::Internal("open RankIC job did not populate output".into()))?;
    let rank_autocorr = summarize_rank_autocorr(
        &req.dates,
        &req.values,
        &req.valid_mask,
        n_dates,
        n_assets,
        start_t,
        req.rebalance_every,
        req.oos_start,
    );
    let ic_decay = compute_ic_decay_map(
        req,
        market,
        n_dates,
        n_assets,
        start_t,
        &rank_ic_open,
        &rank_ic_vwap,
        &rank_ic_close,
    );
    let rank_ic_s = round_secs(t_ic.elapsed());
    drop(pool);

    // Rust-owned causal IS-selected OOS summary (CR-205 / CR-206): direction frozen
    // strictly from exact IS VWAP RankIC (settled strictly before `oos_start`).
    // Fail-closed (D-6): when `is_v.days == 0`, return `None` rather than fabricating a direction.
    let causal_summary = if let (
        Some(is_v),
        Some(oos_v),
        Some(oos_c),
        Some(rev_net),
        Some(rev_gross),
        Some(split),
    ) = (
        rank_ic_vwap.is_summary.as_ref().filter(|s| s.days > 0),
        rank_ic_vwap.oos_summary.as_ref(),
        rank_ic_close.oos_summary.as_ref(),
        &bottom_minus_top_net,
        &bottom_minus_top_gross,
        split_clamped,
    ) {
        let is_positive = is_v.mean_rank_ic >= 0.0;
        let sign = if is_positive { 1.0 } else { -1.0 };
        let (net_leg, gross_leg, dir_label, top_idx, bot_idx, top_leg_label) = if is_positive {
            (
                &top_minus_bottom_net,
                &top_minus_bottom_gross,
                format!("Q{}-Q1", req.groups),
                req.groups - 1,
                0usize,
                format!("Q{}", req.groups),
            )
        } else {
            (
                rev_net,
                rev_gross,
                format!("Q1-Q{}", req.groups),
                0usize,
                req.groups - 1,
                "Q1".to_string(),
            )
        };
        if let (
            Some(oos_net),
            Some(oos_gross),
            Some(is_net),
            Some(is_gross),
            Some(top_is_net),
            Some(top_oos_net),
            Some(top_is_gross),
            Some(top_oos_gross),
            Some(bot_is_net),
            Some(bot_oos_net),
            Some(bot_is_gross),
            Some(bot_oos_gross),
            Some(ew_is_gross),
            Some(ew_oos_gross),
        ) = (
            net_leg.oos_summary.clone(),
            gross_leg.oos_summary.clone(),
            net_leg.is_summary.clone(),
            gross_leg.is_summary.clone(),
            deciles[top_idx].1.is_summary.as_ref(),
            deciles[top_idx].1.oos_summary.as_ref(),
            deciles_gross[top_idx].1.is_summary.as_ref(),
            deciles_gross[top_idx].1.oos_summary.as_ref(),
            deciles[bot_idx].1.is_summary.as_ref(),
            deciles[bot_idx].1.oos_summary.as_ref(),
            deciles_gross[bot_idx].1.is_summary.as_ref(),
            deciles_gross[bot_idx].1.oos_summary.as_ref(),
            ew_gross.is_summary.as_ref(),
            ew_gross.oos_summary.as_ref(),
        ) {
            let sqrt_252 = TRADING_DAYS_PER_YEAR.sqrt();
            let is_daily_icir_vwap = is_v.ann_icir / sqrt_252;
            let oos_ann_icir_vwap = sign * oos_v.ann_icir;
            let oos_daily_icir_vwap = oos_ann_icir_vwap / sqrt_252;

            let (is_decile_geometry, oos_decile_geometry) = if is_positive {
                (
                    decile_geometry
                        .is_summary
                        .clone()
                        .expect("is_summary present when split_clamped is Some"),
                    decile_geometry
                        .oos_summary
                        .clone()
                        .expect("oos_summary present when split_clamped is Some"),
                )
            } else {
                let is_rev_ann: Vec<f64> = deciles_gross
                    .iter()
                    .rev()
                    .map(|(_, s)| s.is_summary.as_ref().map_or(0.0, |x| x.ann_return))
                    .collect();
                let oos_rev_ann: Vec<f64> = deciles_gross
                    .iter()
                    .rev()
                    .map(|(_, s)| s.oos_summary.as_ref().map_or(0.0, |x| x.ann_return))
                    .collect();
                let is_rev_slices: Vec<&[f64]> = decile_gross_daily
                    .iter()
                    .rev()
                    .map(|v| &v[active_start..split])
                    .collect();
                let oos_rev_slices: Vec<&[f64]> = decile_gross_daily
                    .iter()
                    .rev()
                    .map(|v| &v[split..n_dates])
                    .collect();
                (
                    compute_decile_geometry(
                        &is_rev_ann,
                        Some(MrBootstrapInput {
                            daily: &is_rev_slices,
                            reps: req.mr_bootstrap_reps,
                            block_len: req.mr_block_len,
                            seed: req.mr_seed,
                            slice_tag: MR_SLICE_TAG_IS,
                        }),
                    )
                    .map_err(|e| LabError::Internal(e.to_string()))?,
                    compute_decile_geometry(
                        &oos_rev_ann,
                        Some(MrBootstrapInput {
                            daily: &oos_rev_slices,
                            reps: req.mr_bootstrap_reps,
                            block_len: req.mr_block_len,
                            seed: req.mr_seed,
                            slice_tag: MR_SLICE_TAG_OOS,
                        }),
                    )
                    .map_err(|e| LabError::Internal(e.to_string()))?,
                )
            };

            let is_role = classify_decile_role(
                sign * is_daily_icir_vwap,
                &is_decile_geometry,
                &req.role_thresholds,
            );
            let oos_role = classify_decile_role(
                oos_daily_icir_vwap,
                &oos_decile_geometry,
                &req.role_thresholds,
            );

            let is_long_only = build_long_only_excess(
                top_leg_label.clone(),
                top_is_net,
                top_is_gross,
                bot_is_net,
                bot_is_gross,
                ew_is_gross,
                &decile_net_daily[top_idx][active_start..split],
                &decile_gross_daily[top_idx][active_start..split],
                &ew_gross_ret[active_start..split],
            );
            let oos_long_only = build_long_only_excess(
                top_leg_label,
                top_oos_net,
                top_oos_gross,
                bot_oos_net,
                bot_oos_gross,
                ew_oos_gross,
                &decile_net_daily[top_idx][split..n_dates],
                &decile_gross_daily[top_idx][split..n_dates],
                &ew_gross_ret[split..n_dates],
            );

            Some(CausalOosSummary {
                direction: dir_label,
                is_mean_rank_ic_vwap: is_v.mean_rank_ic,
                is_ann_icir_vwap: is_v.ann_icir,
                is_daily_icir_vwap,
                oos_mean_rank_ic_vwap: sign * oos_v.mean_rank_ic,
                oos_ann_icir_vwap,
                oos_daily_icir_vwap,
                oos_mean_rank_ic_close: sign * oos_c.mean_rank_ic,
                oos_ann_icir_close: sign * oos_c.ann_icir,
                role_thresholds: req.role_thresholds,
                is_role,
                oos_role,
                oos_net,
                oos_gross,
                is_net,
                is_gross,
                is_long_only,
                oos_long_only,
                is_decile_geometry,
                oos_decile_geometry,
            })
        } else {
            None
        }
    } else {
        None
    };

    let q1_t2_s = group_secs[0];
    let q2_to_qn_t2_avg_s = if group_secs.len() > 1 {
        let sum: f64 = group_secs[1..].iter().sum();
        ((sum / ((group_secs.len() - 1) as f64)) * 1000.0).round() / 1000.0
    } else {
        q1_t2_s
    };
    let all_groups_t2_s = _t2_wall_s;
    let total_s = round_secs(t_total.elapsed());

    let series_dates = if req.return_series {
        Some(
            req.dates[start_t..]
                .iter()
                .map(|d| format_trading_ymd(*d))
                .collect(),
        )
    } else {
        None
    };

    Ok(QuantileBacktestReport {
        n_dates_total: n_dates,
        n_instruments: n_assets,
        window_full: [
            format_trading_ymd(req.dates[0]),
            format_trading_ymd(req.dates[n_dates - 1]),
        ],
        window_active: [
            format_trading_ymd(req.dates[start_t]),
            format_trading_ymd(req.dates[n_dates - 1]),
        ],
        effective_warmup: start_t,
        groups: req.groups,
        ic_horizon: req.ic_horizon,
        ic_only: false,
        execution: execution_str,
        turnover_convention: default_turnover_convention(),
        coverage,
        timings: QuantileTimings {
            weights_s,
            market_load_s,
            market_cache_hit,
            q1_t2_s,
            q2_to_qn_t2_avg_s,
            all_groups_t2_s,
            ls_net_t2_s,
            ls_gross_t2_s,
            rank_ic_s,
            total_s,
        },
        budget,
        deciles,
        deciles_gross,
        ew_gross,
        decile_geometry,
        top_minus_bottom_net,
        top_minus_bottom_gross,
        bottom_minus_top_net,
        bottom_minus_top_gross,
        causal_summary,
        rank_ic_open,
        rank_ic_vwap,
        rank_ic_close,
        rank_autocorr,
        ic_decay,
        series_dates,
    })
}

/// Native Rust quantile (`Q1..Q{groups}`) + `Top - Bottom` (`Q{groups} - Q1`) T2 backtest
/// and cross-sectional RankIC diagnostics sharing immutable in-memory market buffers and
/// scheduling concurrent T2 jobs through `ResearchPool::stream()` under `(max_bytes, max_threads)`.
pub fn run_quantile_backtest(
    lab: &mut AlfarsLab,
    req: &QuantileBacktestRequest,
) -> Result<QuantileBacktestReport, LabError> {
    let _ = validate_quantile_request(req)?;
    let caller_signal_bytes = (req.values.capacity() as u64)
        .saturating_mul(std::mem::size_of::<f64>() as u64)
        .saturating_add(req.valid_mask.capacity() as u64)
        .saturating_add(lab.retained_participation_cache_bytes());
    let probe = probe_market_request(req);
    let t_mkt = Instant::now();
    let (_mk, market, market_cache_hit) = load_or_build_market(lab, &probe, caller_signal_bytes)?;
    let market_load_s = round_secs(t_mkt.elapsed());
    let retained_pool_bytes = lab
        .data_env
        .as_ref()
        .map(|env| env.pool.retained_data_bytes())
        .unwrap_or(0)
        .saturating_add(lab.retained_participation_cache_bytes());
    run_quantile_backtest_with_market(
        req,
        &market,
        market_cache_hit,
        market_load_s,
        retained_pool_bytes,
        None,
    )
}

/// Native Rust parallel batch quantile evaluation sharing one loaded `CachedMarket`
/// per unique `(dates, instruments, outside_participation)` axis across all factors.
pub fn run_quantile_backtest_many(
    lab: &mut AlfarsLab,
    items: Vec<(String, QuantileBacktestRequest)>,
    max_threads: Option<usize>,
) -> Result<Vec<(String, QuantileBacktestReport)>, LabError> {
    let (ok, _failures) = run_quantile_backtest_many_ext(lab, items, max_threads, false)?;
    Ok(ok)
}

/// Result of batch quantile screening with isolated per-factor errors (`AF-097`).
pub type QuantileBatchOutcome = (
    Vec<(String, QuantileBacktestReport)>,
    BTreeMap<String, String>,
);

/// Batch quantile backtest with optional per-factor failure isolation (`AF-097`).
pub fn run_quantile_backtest_many_ext(
    lab: &mut AlfarsLab,
    mut items: Vec<(String, QuantileBacktestRequest)>,
    max_threads: Option<usize>,
    ignore_failures: bool,
) -> Result<QuantileBatchOutcome, LabError> {
    use super::strat_lgbm_research::parallel::Workers;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    if items.is_empty() {
        return Ok((Vec::new(), BTreeMap::new()));
    }
    let mut failures: BTreeMap<String, String> = BTreeMap::new();
    let mut valid_items: Vec<(String, QuantileBacktestRequest)> = Vec::with_capacity(items.len());
    for (name, mut req) in items.drain(..) {
        if req.factor_name.is_none() {
            req.factor_name = Some(name.clone());
        }
        match validate_quantile_request(&req) {
            Ok(_) => valid_items.push((name, req)),
            Err(e) if ignore_failures => {
                failures.insert(name, e.to_string());
            }
            Err(e) => return Err(e),
        }
    }
    if valid_items.is_empty() {
        return Ok((Vec::new(), failures));
    }

    // Phase 1 (sequential on `&mut AlfarsLab`): load/cache each unique market panel ONCE.
    let mut loaded_markets: Vec<(Arc<CachedMarket>, bool, f64)> =
        Vec::with_capacity(valid_items.len());
    let mut batch_cache: BTreeMap<String, Arc<CachedMarket>> = BTreeMap::new();
    for (_, req) in &valid_items {
        let caller_signal_bytes = (req.values.capacity() as u64)
            .saturating_mul(std::mem::size_of::<f64>() as u64)
            .saturating_add(req.valid_mask.capacity() as u64)
            .saturating_add(lab.retained_participation_cache_bytes());
        let probe = probe_market_request(req);
        let t_mkt = Instant::now();
        let (mk, market, hit) = load_or_build_market(lab, &probe, caller_signal_bytes)?;
        let load_s = round_secs(t_mkt.elapsed());
        let reused = if let Some(prev) = batch_cache.get(&mk) {
            (Arc::clone(prev), true, 0.0)
        } else {
            batch_cache.insert(mk, Arc::clone(&market));
            (market, hit, load_s)
        };
        loaded_markets.push(reused);
    }
    let retained_pool_bytes = lab
        .data_env
        .as_ref()
        .map(|env| env.pool.retained_data_bytes())
        .unwrap_or(0)
        .saturating_add(lab.retained_participation_cache_bytes());

    // Phase 2 (parallel across Rust worker threads, zero `&mut AlfarsLab` contention).
    let n_items = valid_items.len();
    let total_workers = Workers::resolve(max_threads, true)?.count();
    let outer_workers = total_workers.min(n_items).max(1);
    let inner_threads = Some((total_workers / outer_workers).max(1));

    type QuantileSlot =
        std::sync::Mutex<Option<(String, Result<QuantileBacktestReport, LabError>)>>;
    let results_mutex: Vec<QuantileSlot> =
        (0..n_items).map(|_| std::sync::Mutex::new(None)).collect();
    let next_idx = AtomicUsize::new(0);

    std::thread::scope(|scope| {
        for _ in 0..outer_workers {
            let items_ref = &valid_items;
            let markets_ref = &loaded_markets;
            let out_ref = &results_mutex;
            let counter_ref = &next_idx;
            scope.spawn(move || {
                loop {
                    let idx = counter_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= n_items {
                        break;
                    }
                    let (name, req) = &items_ref[idx];
                    let (ref market, hit, load_s) = markets_ref[idx];
                    let res = run_quantile_backtest_with_market(
                        req,
                        market,
                        hit,
                        load_s,
                        retained_pool_bytes,
                        inner_threads,
                    );
                    if let Ok(mut guard) = out_ref[idx].lock() {
                        *guard = Some((name.clone(), res));
                    }
                }
            });
        }
    });

    let mut out = Vec::with_capacity(n_items);
    for slot in results_mutex {
        let (name, res) = slot
            .into_inner()
            .map_err(|_| LabError::Internal("batch quantile worker mutex poisoned".into()))?
            .ok_or_else(|| {
                LabError::Internal("batch quantile worker did not populate result slot".into())
            })?;
        match res {
            Ok(rep) => out.push((name, rep)),
            Err(e) if ignore_failures => {
                failures.insert(name, e.to_string());
            }
            Err(e) => return Err(e),
        }
    }
    Ok((out, failures))
}

/// Load a cutoff-enforced, calendar-aligned market panel directly from `data`.
pub fn load_market_panel(
    lab: &mut AlfarsLab,
    req: &MarketPanelRequest,
) -> Result<MarketPanelResult, LabError> {
    if req.fields.is_empty() {
        return Err(LabError::Internal(
            "panel requires at least one field".into(),
        ));
    }
    if req.max_task_allocation_bytes == 0 {
        return Err(LabError::Internal(
            "panel max_bytes must be positive".into(),
        ));
    }
    let cutoff = match req.research_cutoff {
        Some(ts) => ts,
        None => lab.epoch_snapshot().map(|(ts, _)| ts).ok_or_else(|| {
            LabError::Internal(
                "panel requires a research cutoff (call lab.set_cutoff(...) or pass cutoff=)"
                    .into(),
            )
        })?,
    };
    let window = match req.window {
        Some(w) => w,
        None => lab.data_range.ok_or_else(|| {
            LabError::Internal(
                "panel requires a date window (call lab.set_data_range(...) or pass window=)"
                    .into(),
            )
        })?,
    };
    check_lookahead(window.end(), cutoff)?;

    let env: &mut LabDataEnv = lab.data_env.as_mut().ok_or_else(|| {
        LabError::Internal(
            "panel requires a configured data environment — construct with \
             AlfarsLab.from_config(toml_path), AlfarsLab.from_parquet(path), or \
             AlfarsLab.from_dataframe(df) (AlfarsLab.from_env() has no bound data sources)"
                .into(),
        )
    })?;

    let caller_codes: Vec<String> = match &req.symbols {
        Some(codes) if !codes.is_empty() => codes.iter().map(|c| c.trim().to_string()).collect(),
        Some(_) => {
            return Err(LabError::Internal(
                "panel codes list cannot be empty".into(),
            ));
        }
        None => {
            let declared: Vec<String> = env
                .env
                .instruments
                .iter()
                .map(|s| s.symbol.clone())
                .collect();
            if declared.is_empty() {
                return Err(LabError::Internal(
                    "panel requires codes (or [[instrument.symbols]] in config)".into(),
                ));
            }
            declared
        }
    };

    let mut code_ids = Vec::with_capacity(caller_codes.len());
    for code in &caller_codes {
        code_ids.push(alfars_data::storage::sources::stable_instrument_id(code));
    }
    let mut order: Vec<usize> = (0..caller_codes.len()).collect();
    order.sort_by_key(|index| code_ids[*index]);
    let mut instruments = Vec::with_capacity(caller_codes.len());
    let mut seen = BTreeSet::new();
    for &idx in &order {
        let id = code_ids[idx];
        if !seen.insert(id) {
            return Err(LabError::Internal(format!(
                "panel codes must be unique (duplicate {})",
                caller_codes[idx]
            )));
        }
        instruments.push(id);
        env.env
            .symbol_ids
            .entry(id.as_u64())
            .or_insert_with(|| caller_codes[idx].clone());
    }

    let market_dataset = env
        .env
        .market_input("CN", Frequency::D1)
        .map(|b| b.dataset().to_string())
        .or_else(|_| {
            env.env.routes.get("1d").cloned().ok_or_else(|| {
                LabError::Internal(
                    "panel requires a 1d dataset binding ([[data.market_inputs]] or [data.routes] \"1d\")"
                        .into(),
                )
            })
        })?;
    let dataset_has_adj_factor = env
        .env
        .registry
        .resolve(&market_dataset)
        .ok()
        .and_then(|handle| env.env.registry.panel_metadata(&handle).ok())
        .is_some_and(|meta| {
            meta.contract
                .fields
                .iter()
                .any(|f| f.name.as_str() == "adj_factor")
        });
    let effective_adjusted = req.adjusted && dataset_has_adj_factor;
    let mut sync_cols = req.fields.clone();
    if effective_adjusted && !sync_cols.iter().any(|c| c == "adj_factor") {
        sync_cols.push("adj_factor".to_string());
    }
    super::scheduler::materialize_dataset_columns_on_demand(
        env,
        &market_dataset,
        window,
        &sync_cols,
        None,
        Some(req.max_task_allocation_bytes),
        req.max_threads,
    )?;
    let calendar = env
        .env
        .bound_calendar()
        .map_err(|e| LabError::Internal(format!("panel calendar: {e:?}")))?
        .clone();
    let semantics = calendar.semantics();
    let dates: Vec<TradingDate> = (window.start().days()..=window.end().days())
        .map(|d| TradingDate::from_days(u64::from(d)))
        .filter(|&td| !semantics.sessions_of(td).is_empty())
        .collect();
    if dates.is_empty() {
        return Err(LabError::Internal(
            "panel window contains no open trading days".into(),
        ));
    }

    let ctx = ResearchCtx::new(ResearchCutoff::at(cutoff), 0);
    let per_field_budget = (req.max_task_allocation_bytes / (req.fields.len() as u64)).max(1);
    let n_dates = dates.len();
    let n_codes = caller_codes.len();
    // Map sorted instrument index -> caller column index
    let mut sorted_to_caller = vec![0usize; n_codes];
    for (sorted_pos, &caller_pos) in order.iter().enumerate() {
        sorted_to_caller[sorted_pos] = caller_pos;
    }

    let needs_manual_adj = effective_adjusted
        && req
            .fields
            .iter()
            .any(|f| matches!(f.as_str(), "open" | "high" | "low" | "prev_close"));
    let adj_factors = if needs_manual_adj {
        let adj_role = factor_market_role(
            env,
            &calendar,
            ctx,
            &dates,
            &instruments,
            "adj_factor",
            PanelPriceBasis::Raw,
            None,
            "lab-data-panel-adj.v1",
            per_field_budget,
        )?;
        Some(
            adj_role
                .core
                .channel_values(0)
                .map_err(|e| LabError::Internal(format!("panel adj_factor channel: {e:?}")))?
                .to_vec(),
        )
    } else {
        None
    };

    let mut out_fields = Vec::with_capacity(req.fields.len());
    for field in &req.fields {
        let manual_adj =
            effective_adjusted && matches!(field.as_str(), "open" | "high" | "low" | "prev_close");
        let field_basis =
            if effective_adjusted && !manual_adj && matches!(field.as_str(), "close" | "vwap") {
                PanelPriceBasis::BackwardAdjusted {
                    anchor: alfars_data::AdjustmentAnchor::FirstValid,
                }
            } else {
                PanelPriceBasis::Raw
            };
        let role = factor_market_role(
            env,
            &calendar,
            ctx,
            &dates,
            &instruments,
            field,
            field_basis,
            None,
            "lab-data-panel.v1",
            per_field_budget,
        )?;
        let raw = role
            .core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("panel {field} channel: {e:?}")))?;
        let adjusted_buf;
        let source_slice: &[f64] = if manual_adj {
            adjusted_buf = apply_first_valid_backward_adj(
                raw,
                adj_factors.as_deref().expect("adj_factors loaded"),
                n_dates,
                n_codes,
            );
            &adjusted_buf
        } else {
            raw
        };
        let mut reordered = vec![f64::NAN; n_dates * n_codes];
        for t in 0..n_dates {
            for s in 0..n_codes {
                reordered[t * n_codes + sorted_to_caller[s]] = source_slice[t * n_codes + s];
            }
        }
        out_fields.push((field.clone(), reordered));
    }

    Ok(MarketPanelResult {
        dates,
        codes: caller_codes,
        fields: out_fields,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_request(weights: Vec<f64>) -> ExplicitWeightsRequest {
        ExplicitWeightsRequest {
            dates: (0..4).map(|d| TradingDate::from_days(19_000 + d)).collect(),
            instruments: vec![InstrumentId(1), InstrumentId(2)],
            symbols: vec!["510300.SH".into(), "511010.SH".into()],
            weights,
            research_cutoff: Timestamp::from_micros(20_000 * 86_400_000_000),
            booksize: 1.0,
            cost: MatrixCostDecl {
                buy_fee: 0.0,
                sell_fee: 0.0,
                buy_slippage: 0.0,
                sell_slippage: 0.0,
            },
            fee_schedule: FeeSchedule::Constant,
            max_task_allocation_bytes: 16 * 1024 * 1024,
            max_threads: None,
            cache_dir: None,
            ignore_tradability: true,
            tier: ExplicitTier::T2,
            mode: ExplicitMode::Auto,
            execution: ExplicitExecution::Open,
            rebalance: ExplicitRebalance::Sparse { threshold: 0.0 },
            allow_cash: false,
            outside_participation: None,
            sizing: ExplicitSizing::Booksize,
            limit_rule: LimitRule::Auto,
            lot_size: None,
            lot_rounding: LotRoundingPolicy::Floor,
            extra_lag_sessions: 0,
            slippage_model: NavSlippageModel::Flat,
            adv_field: None,
            pre_lagged: false,
            skip_rebalance: None,
            contract_multipliers: None,
            min_commission: 0.0,
            buy_commission_rate: None,
            sell_commission_rate: None,
        }
    }

    #[test]
    fn long_only_t1_and_t2_match_on_clean_two_etf_rotation() {
        // Day 0: lag row (0, 0)
        // Day 1: hold ETF A 100%
        // Day 2: keep ETF A 100% (sparse -> no drift rebalance)
        // Day 3: rotate 100% from ETF A to ETF B at open
        let weights = vec![
            0.0, 0.0, // t=0
            1.0, 0.0, // t=1
            1.0, 0.0, // t=2
            0.0, 1.0, // t=3
        ];
        let market = CachedMarket {
            open: vec![
                1.0, 1.0, // t=0
                1.0, 1.0, // t=1 (buy A at 1.0)
                1.1, 1.0, // t=2
                1.2, 1.0, // t=3 (sell A at 1.2, buy B at 1.0)
            ],
            close: vec![
                1.0, 1.0, // t=0
                1.1, 1.0, // t=1 (A +10%)
                1.2, 1.0, // t=2 (A +9.0909%)
                1.2, 1.05, // t=3 (B +5%)
            ],
            vwap: vec![1.0, 1.0, 1.0, 1.0, 1.1, 1.0, 1.2, 1.0],
            states: vec![TradableState::Normal as u8; 8],
        };

        let req_t2 = sample_request(weights.clone());
        let (_, mode_t2, warmup_t2) = validate(&req_t2).unwrap();
        assert_eq!(mode_t2, ExplicitMode::LongOnly);
        assert_eq!(warmup_t2, 1);
        let r2 = execute_kernel(&req_t2, mode_t2, warmup_t2, &market, None).unwrap();

        let mut req_t1 = sample_request(weights);
        req_t1.tier = ExplicitTier::T1;
        let (_, mode_t1, warmup_t1) = validate(&req_t1).unwrap();
        let r1 = execute_kernel(&req_t1, mode_t1, warmup_t1, &market, None).unwrap();

        assert_eq!(r2.returns.len(), 4);
        assert!((r2.returns[0] - 0.0).abs() < 1e-12);
        assert!((r2.returns[1] - 0.1).abs() < 1e-12);
        assert!((r2.returns[2] - (1.2 / 1.1 - 1.0)).abs() < 1e-12);
        assert!((r2.returns[3] - 0.05).abs() < 1e-12);
        // Compound NAV: 1.0 -> 1.1 -> 1.2 -> 1.26
        assert!((r2.nav[3] - 1.26).abs() < 1e-10);
        // T1 matches T2 on every bar when no blocking/drift occurs
        for t in 0..4 {
            assert!(
                (r1.returns[t] - r2.returns[t]).abs() < 1e-10,
                "t={t}: t1={} vs t2={}",
                r1.returns[t],
                r2.returns[t]
            );
        }
        // Day 2 held ETF A unchanged under Sparse -> zero turnover
        assert!(r2.turnover[2].abs() < 1e-12);
        // Day 3 rotated 100% out of A into B -> double-sided turnover = 2.0
        assert!((r2.turnover[3] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn pre_listing_zero_weight_is_allowed_but_nonzero_fails_closed() {
        let weights_ok = vec![0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let market = CachedMarket {
            open: vec![f64::NAN, 1.0, f64::NAN, 1.0, 2.0, 1.0, 2.0, 1.0],
            close: vec![f64::NAN, 1.0, f64::NAN, 1.0, 2.0, 1.0, 2.2, 1.0],
            vwap: vec![f64::NAN, 1.0, f64::NAN, 1.0, 2.0, 1.0, 2.0, 1.0],
            states: vec![
                TradableState::Suspended as u8,
                TradableState::Normal as u8,
                TradableState::Suspended as u8,
                TradableState::Normal as u8,
                TradableState::Normal as u8,
                TradableState::Normal as u8,
                TradableState::Normal as u8,
                TradableState::Normal as u8,
            ],
        };
        let req_ok = sample_request(weights_ok);
        let (_, m, w) = validate(&req_ok).unwrap();
        let rep = execute_kernel(&req_ok, m, w, &market, None).unwrap();
        assert!((rep.returns[3] - 0.1).abs() < 1e-10);

        let weights_bad = vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let req_bad = sample_request(weights_bad);
        let (_, m, w) = validate(&req_bad).unwrap();
        assert!(execute_kernel(&req_bad, m, w, &market, None).is_err());
    }

    #[test]
    fn af121_zero_dispersion_signed_signal_emits_flat_zeros_and_valid_report() {
        let dates: Vec<TradingDate> = (0..4).map(|d| TradingDate::from_days(19_000 + d)).collect();
        let symbols = vec!["A".to_string(), "B".to_string(), "C".to_string()];
        // Day 1: signal with dispersion -> +1/-1
        // Day 2: constant 5.0 -> zero dispersion -> exact 0.0 and reset prev_target
        // Day 3: all-zero -> exact 0.0
        let values = vec![
            0.0, 0.0, 0.0, // t=0 (lag)
            1.0, 2.0, 3.0, // t=1
            5.0, 5.0, 5.0, // t=2 (constant)
            0.0, 0.0, 0.0, // t=3 (all zero)
        ];
        let valid_mask = vec![true; 12];
        let alloc = SignalAllocation {
            top_k: None,
            top_hold: None,
            rebalance_every: 1,
            warmup: 1,
            min_score: None,
            fallback: None,
        };
        let w = signal_to_weights(
            &SignalMatrixView {
                dates: &dates,
                values: &values,
                valid_mask: &valid_mask,
                symbols: &symbols,
            },
            &alloc,
            None,
        )
        .unwrap()
        .weights;
        assert!(w[3..6].iter().any(|&v| v > 0.0) && w[3..6].iter().any(|&v| v < 0.0));
        assert!(w[6..9].iter().all(|&v| v == 0.0));
        assert!(w[9..12].iter().all(|&v| v == 0.0));

        // 100%-flat all-zero signed window validates and returns zero return / zero turnover / constant booksize.
        let mut req = sample_request(vec![0.0; 8]);
        req.mode = ExplicitMode::Signed;
        req.booksize = 100_000.0;
        let market = CachedMarket {
            open: vec![10.0; 8],
            close: vec![10.0; 8],
            vwap: vec![10.0; 8],
            states: vec![TradableState::Normal as u8; 8],
        };
        let (_, mode, warmup) = validate(&req).unwrap();
        assert_eq!(mode, ExplicitMode::Signed);
        let rep = execute_kernel(&req, mode, warmup, &market, None).unwrap();
        assert!(rep.returns.iter().all(|&r| r == 0.0));
        assert!(rep.turnover.iter().all(|&t| t == 0.0));
        assert!(rep.nav.iter().all(|&n| (n - 100_000.0).abs() < 1e-12));
    }

    #[test]
    fn af123_af114_af118_signed_general_weights_and_nav_account_with_skip() {
        // Gross=1.0 [+0.5, -0.5], interior flat [0.0, 0.0], directional [-0.8, 0.0].
        let weights = vec![
            0.0, 0.0, // t=0
            0.5, -0.5, // t=1
            0.0, 0.0, // t=2 (flat or skipped)
            -0.8, 0.0, // t=3
        ];
        let market = CachedMarket {
            open: vec![10.0, 20.0, 10.0, 20.0, 11.0, 18.0, 11.0, 18.0],
            close: vec![10.0, 20.0, 11.0, 18.0, 12.0, 18.0, 10.0, 18.0],
            vwap: vec![10.0, 20.0, 10.0, 20.0, 11.0, 18.0, 11.0, 18.0],
            states: vec![TradableState::Normal as u8; 8],
        };

        // 1) T2 Signed booksize with arbitrary gross/net + interior flat row
        let mut req_t2 = sample_request(weights.clone());
        req_t2.rebalance = ExplicitRebalance::Daily;
        req_t2.mode = ExplicitMode::Signed;
        let (_, mode, warmup) = validate(&req_t2).unwrap();
        let rep_t2 = execute_kernel(&req_t2, mode, warmup, &market, None).unwrap();
        assert!(rep_t2.returns[1] > 0.0);
        // Day 2 liquidates to flat -> positive turnover on day 2, zero return on day 2 close
        assert!(rep_t2.turnover[2] > 0.0);

        // 2) T2 Signed with skip_rebalance on day 2 -> zero turnover on day 2!
        let mut req_skip = req_t2.clone();
        req_skip.skip_rebalance = Some(vec![false, false, true, false]);
        let (_, mode_s, warmup_s) = validate(&req_skip).unwrap();
        let rep_skip = execute_kernel(&req_skip, mode_s, warmup_s, &market, None).unwrap();
        assert!(rep_skip.turnover[2].abs() < 1e-12);

        // 3) Signed NAV account with lot_size + contract_multipliers
        let mut req_nav = sample_request(weights);
        req_nav.rebalance = ExplicitRebalance::Daily;
        req_nav.sizing = ExplicitSizing::Nav;
        req_nav.booksize = 100_000.0;
        req_nav.lot_size = Some(1);
        req_nav.contract_multipliers = Some(vec![10.0, 5.0]);
        let (_, mode_n, warmup_n) = validate(&req_nav).unwrap();
        assert_eq!(mode_n, ExplicitMode::Signed);
        let rep_nav = execute_kernel(&req_nav, mode_n, warmup_n, &market, None).unwrap();
        assert!(rep_nav.returns[1] > 0.0);
        assert!(rep_nav.cost.is_some());
    }

    #[test]
    fn af134_cn_ashare_commission_split_and_min_commission_validation() {
        let post_2023 = Date::from_civil(2024, 1, 10).unwrap();
        let base = MatrixCostDecl {
            buy_fee: 0.00025,
            sell_fee: 0.00025,
            buy_slippage: 0.0005,
            sell_slippage: 0.0005,
        };
        let split = resolve_commission_and_extra_rates(
            post_2023,
            &base,
            FeeSchedule::CnAsharePit,
            None,
            None,
        );
        // Brokerage commission isolated from stamp duty (5 bps) + handling/reg (0.541 bps) + transfer (0.1 bps).
        assert!((split.buy_commission_rate - 0.00025).abs() < 1e-15);
        assert!((split.sell_commission_rate - 0.00025).abs() < 1e-15);
        assert!((split.buy_extra_rate - (0.0000541 + 0.00001 + 0.0005)).abs() < 1e-15);
        assert!((split.sell_extra_rate - (0.0000541 + 0.00001 + 0.0005 + 0.0005)).abs() < 1e-15);

        // Fail fast on T1 or booksize <= min_commission
        let mut req_t1 = sample_request(vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        req_t1.tier = ExplicitTier::T1;
        req_t1.booksize = 100_000.0;
        req_t1.min_commission = 5.0;
        assert!(validate(&req_t1).is_err());

        let mut req_small = sample_request(vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        req_small.booksize = 5.0;
        req_small.min_commission = 5.0;
        assert!(validate(&req_small).is_err());
    }

    #[test]
    fn lookahead_cutoff_is_rejected_fail_closed() {
        let mut req = sample_request(vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        // Cutoff earlier than last requested date (19_003)
        req.research_cutoff = Timestamp::from_micros(19_002 * 86_400_000_000);
        let err = validate(&req).unwrap_err();
        assert!(matches!(err, LabError::Lookahead { .. }));
    }

    #[test]
    fn compact_quantile_assignment_matches_dense_weights_and_streaming_rank_ic() {
        let n_dates = 6;
        let n_assets = 25;
        let groups = 5;
        let dates: Vec<TradingDate> = (0..n_dates)
            .map(|d| TradingDate::from_days(19_500 + d as u64))
            .collect();
        let symbols: Vec<String> = (0..n_assets).map(|i| format!("{:06}.SZ", i + 1)).collect();
        let mut values = vec![f64::NAN; n_dates * n_assets];
        let mut valid_mask = vec![false; n_dates * n_assets];
        for t in 1..n_dates {
            for i in 0..n_assets {
                let idx = t * n_assets + i;
                // Deterministic pseudo-scores with occasional ties and missing cells
                if (t + i) % 11 == 0 {
                    continue;
                }
                values[idx] = ((i * 7 + t * 3) % 19) as f64 - 9.0;
                valid_mask[idx] = true;
            }
        }

        // Test rebalance_every = 2 carry-forward + tie-breaking
        let (assign, cov1) = build_quantile_assignment(
            &dates,
            &values,
            &valid_mask,
            &symbols,
            n_dates,
            n_assets,
            groups,
            2,
            1,
            false,
            None,
            None,
            QuantileMinObsPolicy::Raise,
        )
        .unwrap();
        let (dense_groups, dense_ls, cov2) = build_quantile_weights(
            &dates,
            &values,
            &valid_mask,
            &symbols,
            n_dates,
            n_assets,
            groups,
            2,
            1,
        )
        .unwrap();
        assert_eq!(cov1.active_days, cov2.active_days);
        assert_eq!(cov1.valid_min, cov2.valid_min);
        assert_eq!(cov1.valid_max, cov2.valid_max);
        assert_eq!(assign.group_of.len(), n_dates * n_assets);
        for g in 0..groups {
            let mat = assign.materialize_group(g);
            assert_eq!(mat.len(), dense_groups[g].len());
            for (a, b) in mat.iter().zip(&dense_groups[g]) {
                assert_eq!(a.to_bits(), b.to_bits(), "group {g} weight mismatch");
            }
        }
        let ls = assign.materialize_ls();
        for (a, b) in ls.iter().zip(&dense_ls) {
            assert_eq!(a.to_bits(), b.to_bits(), "L/S weight mismatch");
        }
        // Compact assignment must be dramatically smaller than (groups + 1) dense f64 matrices.
        let dense_bytes = ((groups + 1) * n_dates * n_assets * std::mem::size_of::<f64>()) as u64;
        assert!(assign.bytes() < dense_bytes / 4);

        // Verify streaming RankIC matches explicit forward-return computation.
        let mut prices = vec![10.0_f64; n_dates * n_assets];
        for t in 0..n_dates {
            for i in 0..n_assets {
                prices[t * n_assets + i] =
                    10.0 + 0.25 * (t as f64) + 0.05 * (((t * i) % 13) as f64);
            }
        }
        let oos_cut = Date(dates[n_dates / 2].days() as u32);
        let ic_fwd = summarize_rank_ic_streaming(
            &dates,
            &values,
            &valid_mask,
            &prices,
            true,
            1,
            n_dates,
            n_assets,
            1,
            Some(oos_cut),
            true,
        );
        let ic_close = summarize_rank_ic_streaming(
            &dates,
            &values,
            &valid_mask,
            &prices,
            false,
            1,
            n_dates,
            n_assets,
            1,
            Some(oos_cut),
            false,
        );
        assert_eq!(ic_fwd.horizon, 1);
        assert_eq!(ic_fwd.scored_days, n_dates - 2);
        assert_eq!(ic_fwd.dates.as_ref().unwrap().len(), ic_fwd.scored_days);
        assert_eq!(ic_fwd.daily_ic.as_ref().unwrap().len(), ic_fwd.scored_days);
        assert_eq!(ic_fwd.cum_ic.as_ref().unwrap().len(), ic_fwd.scored_days);
        assert_eq!(ic_close.scored_days, n_dates - 1);
        assert!(ic_close.dates.is_none());
        // Multi-horizon RankIC (horizon=3): VWAP needs t+3 < n_dates, Close needs t+2 < n_dates
        let ic_h3_fwd = summarize_rank_ic_streaming(
            &dates,
            &values,
            &valid_mask,
            &prices,
            true,
            3,
            n_dates,
            n_assets,
            1,
            Some(oos_cut),
            true,
        );
        assert_eq!(ic_h3_fwd.horizon, 3);
        assert_eq!(ic_h3_fwd.scored_days, n_dates - 4);
        assert_eq!(
            ic_h3_fwd.dates.as_ref().unwrap()[0],
            format_trading_ymd(dates[4])
        );
        assert_eq!(
            ic_fwd.is_summary.as_ref().unwrap().days + ic_fwd.oos_summary.as_ref().unwrap().days,
            ic_fwd.scored_days
        );
        assert_eq!(
            ic_close.is_summary.as_ref().unwrap().days
                + ic_close.oos_summary.as_ref().unwrap().days,
            ic_close.scored_days
        );
        assert!(ic_fwd.mean_rank_ic.is_finite());
        assert!(ic_close.mean_rank_ic.is_finite());
    }

    #[test]
    fn cr206_clamped_split_fail_closed() {
        // Verify clamped split when oos_t < active_start never panics and yields empty IS slice.
        let returns = [0.0, 0.0, 0.0, 0.01, 0.02, -0.01];
        let nav = compound_nav(&returns, 1.0);
        let tv = [0.0; 6];
        let summary =
            summarize_compact_group(1.0, 3, &returns, &nav, &tv, 0.0, Some(1), true, false);
        assert_eq!(summary.is_summary.as_ref().unwrap().active_days, 0);
        assert_eq!(summary.oos_summary.as_ref().unwrap().active_days, 3);
    }
}
