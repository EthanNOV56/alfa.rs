//! Quantile backtest request/report DTOs, shared long-only market preparation,
//! compact group summaries, validation, and multi-horizon IC decay computation.

use std::collections::BTreeMap;
use std::path::PathBuf;

use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, Timestamp, TradingDate};
use alfars_diag::ic::{RankAutocorrSummary, RankIcSummary, summarize_rank_ic_streaming};
use alfars_diag::performance::summarize_backtest_series;
use alfars_diag::quantile::{
    DecileGeometryBlock, DecileGeometrySummary, DecileRole, LongOnlyExcessSummary,
    QuantileAssignment, QuantileCoverage, QuantileMinObsPolicy, QuantileSliceSummary,
    RoleThresholds,
};
use alfars_executor::{
    FeeSchedule, LimitRule, LotRoundingPolicy, MatrixCostDecl, NavSlippageModel, TradableState,
};
use serde::{Deserialize, Serialize};

use super::explicit::{additive_nav, compound_nav};
use super::market::{decode_states, select_execution_prices};
use super::types::{
    ExplicitExecution, ExplicitMode, ExplicitRebalance, ExplicitSizing, ExplicitTier,
    ExplicitWeightsRequest, check_lookahead, default_turnover_convention,
};
use crate::error::LabError;
use crate::session::CachedMarket;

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

pub(super) fn round_secs(elapsed: std::time::Duration) -> f64 {
    (elapsed.as_secs_f64() * 1000.0).round() / 1000.0
}

#[cfg(test)]
use alfars_diag::quantile::build_quantile_assignment;

/// Partition a 1-session-lagged cross-sectional signal into `groups` equal-weight
/// quantile portfolios (`Q1` = lowest score .. `Q{groups}` = highest) plus a
/// `Q{groups} - Q1` (+1/-1) long-short portfolio using deterministic `array_split` sizing.
#[cfg(test)]
#[allow(
    clippy::too_many_arguments,
    reason = "quantile summary and IC decay helpers bind market slices, rank-IC windows, and horizon settings"
)]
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
pub(super) struct SharedLongOnlyMarket {
    pub(super) close: Vec<f64>,
    pub(super) exec: Vec<f64>,
    pub(super) sizing: Option<Vec<f64>>,
    pub(super) states: Vec<TradableState>,
}

pub(super) fn prepare_shared_long_only_market(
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

pub(super) fn summarize_period_slice(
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

#[allow(
    clippy::too_many_arguments,
    reason = "quantile summary and IC decay helpers bind market slices, rank-IC windows, and horizon settings"
)]
pub(super) fn summarize_compact_group(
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

pub(super) fn empty_group_summary() -> QuantileGroupSummary {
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

pub(super) fn empty_decile_geometry(groups: usize) -> DecileGeometryBlock {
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

pub(super) fn validate_quantile_request(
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

pub(super) fn probe_market_request(req: &QuantileBacktestRequest) -> ExplicitWeightsRequest {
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

#[allow(
    clippy::too_many_arguments,
    reason = "quantile summary and IC decay helpers bind market slices, rank-IC windows, and horizon settings"
)]
pub(super) fn compute_ic_decay_map(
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
