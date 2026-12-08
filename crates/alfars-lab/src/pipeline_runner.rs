//! Pure-Rust declarative `Pipeline` execution runtime, hoisted close-of-day live
//! inference (`lag_sessions = 0`), chronological pseudo-production replay & settlement
//! engine, and physical in-memory truncation auditing (L3, zero PyO3, `#![forbid(unsafe_code)]`).
//!
//! Pure-Rust consumers (`alfars::lab::pipeline_runner`) can execute the entire flagship
//! `Universe -> Factor -> Model -> Blend -> BookSpec Optimizer -> Backtest` pipeline,
//! live inference, pseudo-production replay, and `tol = 0.0` physical truncation audits
//! directly without Python or PyO3. `crates/alfars-py/src/pipeline.rs` delegates its
//! core math, comparison, live-step, replay, and pipeline orchestration here.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use arrow::array::{Array, ArrayRef, Float64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::error::ArrowError;
use arrow::record_batch::RecordBatch;
use chrono::NaiveDate;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{CalendarKind, CalendarVersion};
use alfars_core::time::{Date, DateRange, Frequency, Timestamp, TradingDate};
use alfars_data::PanelCalendarLineage;
use alfars_data::panel::dataspec::{
    ColumnData, DataTable, InMemoryEnvOptions, TableSource, load_calendar_dates,
    naive_date_to_epoch_days,
};
use alfars_executor::{
    LotRoundingPolicy, MatrixCostDecl, NavSlippageModel, compute_fill_cost,
    settle_continuous_rebalance, settle_lot_rebalance_step,
};
use alfars_strat::{
    FeatureTransformKind, ImputePolicy, LinearModelKind, MissingPolicy, OnlineExpertConfig,
    PreviewMethod, StratError,
};

use crate::AlfarsLab;
use crate::dataspec::{DirectLabOptions, cutoff_date_to_timestamp};
use crate::error::LabError;
use crate::factor_matrix::{
    FactorMatrixCandidate, FactorMatrixRequest, eval_raw_factor_matrix_many,
    eval_universe_mask_matrix, eval_universe_masks_matrix, plan_field_chunks, run_factor_matrix,
};
use crate::live_predict::{
    LiveOptExtras, LivePredictionResult, LiveRefitMode, UnknownInitialPolicy, blend_live_rows,
    canonicalize_live_prediction, compute_live_max_weight_caps, resolve_live_as_of_index,
    score_linear_live_row, solve_live_opt_step_with_extras,
};
use crate::pipeline::{
    BlendSpec, BlendWeights, LgbmSpec, ModelSpec, OnlineExpertPipelineSpec, PipelineSpec,
    TruncationAuditReport, TruncationAuditRow, UniverseSpecDto, canonical_sha256_prefix16,
    hash_external_factor_tensor,
};
use crate::pseudo_prod_intraday::{
    IntradayDayExecutionRequest, IntradayExecutionAttribution, IntradayMatchIndex,
    IntradayMatchMode, IntradayStepOptions, execute_intraday_rebalance_step_with_options,
    load_intraday_match_index, merge_attribution,
};
use crate::records::FactorValueRecord;
use crate::reports::{ContractMultiplierSpec, ExecutionSpec, resolve_contract_multipliers};
use crate::research_opt::{
    DisqualifiedPolicy, LaggedPlaneInput, ResearchCovModel, ResearchOptExtras, ResearchOptMode,
    ResearchOptResult, ResearchOptSolver, ResearchOptSpec, ResearchSignalInput, RiskBudgetsSpec,
    run_closed_loop_opt_backtest, run_research_opt,
};
use crate::strat_label::{FitMode, reject_label_only_ops, resolve_strat_mask};
use crate::strat_lgbm_research::{ResearchLgbmOptions, StratLgbmResearch};
use crate::strat_linear_research::{ResearchLinearOptions, StratLinearResearch};
use crate::strat_online_research::{
    OnlineExpertResearchOptions, OnlineExpertResearchResult, parse_online_expert_method,
    parse_online_loss_kind,
};
use crate::strat_preview::StratPreview;
use crate::t2_weights::{
    ExplicitExecution, ExplicitMode, ExplicitRebalance, ExplicitSizing, ExplicitTier,
    ExplicitWeightsReport, ExplicitWeightsRequest, FeeSchedule, LimitRule, MarketPanelRequest,
    SignalAllocation, format_ymd, load_market_panel, resolve_commission_and_extra_rates,
    resolve_daily_costs, resolve_symbols, run_explicit_weights, run_signal_backtest,
    summarize_backtest_series,
};
use crate::trial_ledger::{StrategyTrialRecord, TrialLedgerMode};

// ---------------------------------------------------------------------------
// 1. Error & Date Helpers
// ---------------------------------------------------------------------------

#[inline]
fn invalid_arg(detail: impl Into<String>) -> LabError {
    LabError::Strat(StratError::InvalidRequest {
        detail: detail.into(),
    })
}

#[inline]
fn format_trading_ymd(td: TradingDate) -> String {
    Date::try_from(td)
        .map(format_ymd)
        .unwrap_or_else(|_| format!("day-{}", td.days()))
}

#[inline]
pub fn naive_date_to_temporal(nd: NaiveDate) -> Result<Date, LabError> {
    let days = naive_date_to_epoch_days(nd);
    if days < 0 {
        return Err(invalid_arg(format!(
            "date {} precedes 1970-01-01 epoch",
            nd.format("%Y-%m-%d")
        )));
    }
    Ok(Date::from_days(days as u32))
}

#[inline]
pub fn naive_window_to_date_range(
    win: (NaiveDate, NaiveDate),
    label: &str,
) -> Result<DateRange, LabError> {
    let s = naive_date_to_temporal(win.0)?;
    let e = naive_date_to_temporal(win.1)?;
    DateRange::new(s, e).ok_or_else(|| invalid_arg(format!("{label} start must be <= end")))
}

// ---------------------------------------------------------------------------
// 2. Shared Pure-Rust Data Structures & Validation Helpers
// ---------------------------------------------------------------------------

/// Key inside `LgbmSpec.lgbm_params` storing canonicalized monotone constraints.
pub const LGBM_MONOTONE_KEY: &str = "monotone_constraints";

/// Synthetic zero-alpha factor key used for alpha-free ERC / RiskBudget pipelines (`AF-155`).
pub const SYNTHETIC_ZERO_ALPHA_KEY: &str = "__zero_alpha__";

/// Synthetic zero-alpha DSL expression used for alpha-free ERC / RiskBudget pipelines (`AF-155`).
pub const SYNTHETIC_ZERO_ALPHA_EXPR: &str = "where(is_finite(close), 0.0, nan)";

/// Pure-Rust counterpart of `PyBookSpec`: declarative optimizer specification plus optional
/// pre-evaluated lagged plane overrides.
#[derive(Debug, Clone, Default)]
pub struct PipelineBookConfig {
    pub spec: ResearchOptSpec,
    pub extras: ResearchOptExtras,
}

impl PipelineBookConfig {
    pub fn new(spec: ResearchOptSpec) -> Self {
        Self {
            spec,
            extras: ResearchOptExtras::default(),
        }
    }

    pub fn has_mask(&self) -> bool {
        self.spec.mask_expr.is_some() || self.extras.mask_plane.is_some()
    }

    pub fn with_mask_expr(&self, mask_expr: Option<String>) -> Self {
        let mut cloned = self.clone();
        cloned.spec.mask_expr = mask_expr;
        cloned.extras.mask_plane = None;
        cloned
    }
}

/// Pure-Rust pre-computed external `lag_sessions == 1` factor tensor (`AF-126`).
#[derive(Debug, Clone)]
pub struct ExternalFactorPanel {
    pub record: FactorValueRecord,
    pub date_strs: Vec<String>,
    pub symbols: Vec<String>,
    pub values: Vec<f64>,
    pub digest: String,
}

impl ExternalFactorPanel {
    /// Construct an `ExternalFactorPanel` from a verified `lag_sessions == 1` `FactorValueRecord`
    /// and optional human-readable symbol labels aligned with `record.instruments()`.
    pub fn from_factor_record(
        record: FactorValueRecord,
        symbols: Option<Vec<String>>,
        name: &str,
    ) -> Result<Self, LabError> {
        let lag = record.lag_sessions();
        if lag != 1 {
            return Err(LabError::Lookahead {
                detail: format!(
                    "Pipeline external factor {name:?} has lag_sessions={lag} (expected lag_sessions == 1; \
                     unlagged lag_sessions == 0 tensors are rejected to prevent lookahead)"
                ),
            });
        }
        let date_strs: Vec<String> = record
            .dates()
            .iter()
            .map(|d| format_trading_ymd(*d))
            .collect();
        let raw_syms: Vec<String> = match symbols {
            Some(syms) => syms,
            None => record
                .instruments()
                .iter()
                .map(|id| id.as_u64().to_string())
                .collect(),
        };
        let n_rows = date_strs.len();
        let n_cols = raw_syms.len();
        let mut col_order: Vec<usize> = (0..n_cols).collect();
        col_order.sort_by(|&a, &b| raw_syms.get(a).cmp(&raw_syms.get(b)));
        let canon_syms: Vec<String> = col_order
            .iter()
            .filter_map(|&c| raw_syms.get(c).cloned())
            .collect();
        let panel = record.panel();
        let mut values = vec![f64::NAN; n_rows * n_cols];
        for r in 0..n_rows {
            let src_off = r * n_cols;
            let dst_off = r * n_cols;
            for (dst_c, &src_c) in col_order.iter().enumerate() {
                let idx = src_off + src_c;
                let miss = panel.missing.get(idx).and_then(|m| m.as_ref());
                if miss.is_none()
                    && let Some(&v) = panel.values.get(idx)
                    && let Some(slot) = values.get_mut(dst_off + dst_c)
                {
                    *slot = v.unwrap_or(f64::NAN);
                }
            }
        }
        let digest = hash_external_factor_tensor(&date_strs, &canon_syms, &values);
        Ok(Self {
            record,
            date_strs,
            symbols: canon_syms,
            values,
            digest,
        })
    }
}

/// Per-stage research funnel KPI row (`signal_top_q`, `opt_backtest`, `backtest`, etc.).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunnelRow {
    pub stage: String,
    pub sharpe: Option<f64>,
    pub ann_return: Option<f64>,
    pub max_drawdown: Option<f64>,
    pub turnover_1way: Option<f64>,
    pub net_profit: Option<f64>,
}

/// First exact `(trunc_date, key, trade_date, symbol, full_val, trunc_val, abs_diff)` cell
/// violating `tol` during a physical future-truncation audit (`AF-100`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TruncationViolation {
    pub trunc_date: String,
    pub key: String,
    pub trade_date: String,
    pub symbol: String,
    pub full_val: f64,
    pub trunc_val: f64,
    pub abs_diff: f64,
}

/// Canonical `(dates, symbols, row-major values)` 2D matrix used across truncation auditing
/// and Matrix-vs-Pseudo-Prod parity comparison.
#[derive(Debug, Clone)]
pub struct RawMatrix {
    pub dates: Vec<String>,
    pub symbols: Vec<String>,
    pub values: Vec<f64>,
}

impl RawMatrix {
    pub fn from_factor_record(lab: &AlfarsLab, record: &FactorValueRecord) -> Self {
        let dates: Vec<String> = record
            .dates()
            .iter()
            .map(|d| format_trading_ymd(*d))
            .collect();
        let symbols: Vec<String> =
            resolve_symbols(lab, record.instruments()).unwrap_or_else(|_| {
                record
                    .instruments()
                    .iter()
                    .map(|id| id.as_u64().to_string())
                    .collect()
            });
        let panel = record.panel();
        let values: Vec<f64> = panel
            .values
            .iter()
            .zip(&panel.missing)
            .map(|(v, m)| match (v, m) {
                (Some(x), None) => *x,
                _ => f64::NAN,
            })
            .collect();
        Self {
            dates,
            symbols,
            values,
        }
    }

    pub fn from_opt_result(opt: &ResearchOptResult) -> Self {
        let dates: Vec<String> = opt.dates.iter().map(|d| format_trading_ymd(*d)).collect();
        Self {
            dates,
            symbols: opt.symbols.clone(),
            values: opt.values.clone(),
        }
    }
}

/// Detailed aligned matrix comparison outcome carrying exact first offending cell (`AF-100`).
#[derive(Debug, Clone, PartialEq)]
pub struct DetailedMatrixCompare {
    pub max_abs_diff: f64,
    pub n_dates: usize,
    pub n_symbols: usize,
    pub first_violation: Option<TruncationViolation>,
}

/// Detailed PIT universe membership comparison outcome carrying exact first offending cell (`AF-100`).
#[derive(Debug, Clone, PartialEq)]
pub struct DetailedUniverseCompare {
    pub mismatches: usize,
    pub n_dates: usize,
    pub n_symbols: usize,
    pub max_abs_diff: f64,
    pub first_violation: Option<TruncationViolation>,
}

/// Parsed monotone constraints: either named (`BTreeMap<String, i8>`) or positional (`Vec<i8>`).
pub type ParsedMonotoneConstraints = (Option<BTreeMap<String, i8>>, Option<Vec<i8>>);

/// LightGBM string parameters paired with optional named monotone constraints.
pub type LgbmOptionsParams = (BTreeMap<String, String>, Option<BTreeMap<String, i8>>);

/// Parse monotone constraints from a JSON `Value` (mapping, array, or CSV string).
pub fn parse_monotone_from_json_value(val: &Value) -> Result<ParsedMonotoneConstraints, LabError> {
    match val {
        Value::Null => Ok((None, None)),
        Value::Object(obj) => {
            let mut map = BTreeMap::new();
            for (k, v) in obj {
                let raw = v.as_i64().ok_or_else(|| {
                    invalid_arg(format!(
                        "monotone_constraints[{k:?}] must be an integer in {{-1, 0, 1}} (got {v})"
                    ))
                })?;
                if raw != -1 && raw != 0 && raw != 1 {
                    return Err(invalid_arg(format!(
                        "monotone_constraints[{k:?}] must be -1, 0, or 1 (got {raw})"
                    )));
                }
                map.insert(k.clone(), raw as i8);
            }
            Ok((Some(map), None))
        }
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for (i, v) in arr.iter().enumerate() {
                let raw = v.as_i64().ok_or_else(|| {
                    invalid_arg(format!(
                        "monotone_constraints[{i}] must be an integer in {{-1, 0, 1}} (got {v})"
                    ))
                })?;
                if raw != -1 && raw != 0 && raw != 1 {
                    return Err(invalid_arg(format!(
                        "monotone_constraints[{i}] must be -1, 0, or 1 (got {raw})"
                    )));
                }
                out.push(raw as i8);
            }
            Ok((None, Some(out)))
        }
        Value::String(s) => {
            let trimmed = s
                .trim()
                .trim_start_matches(['[', '('])
                .trim_end_matches([']', ')'])
                .trim();
            if trimmed.is_empty() {
                return Ok((None, None));
            }
            let mut out = Vec::new();
            for part in trimmed.split(',') {
                let raw: i64 = part.trim().parse().map_err(|_| {
                    invalid_arg(format!(
                        "monotone_constraints string entry {part:?} must be -1, 0, or 1"
                    ))
                })?;
                if raw != -1 && raw != 0 && raw != 1 {
                    return Err(invalid_arg(format!(
                        "monotone_constraints value must be -1, 0, or 1 (got {raw})"
                    )));
                }
                out.push(raw as i8);
            }
            Ok((None, Some(out)))
        }
        other => Err(invalid_arg(format!(
            "monotone_constraints must be a mapping or sequence of -1/0/1 (got {other})"
        ))),
    }
}

/// Canonicalize parsed monotone constraints back into a JSON `Value`.
pub fn monotone_to_json_value(
    mc_map: Option<BTreeMap<String, i8>>,
    mc_vec: Option<Vec<i8>>,
) -> Option<Value> {
    if let Some(map) = mc_map {
        let mut obj = Map::new();
        for (k, v) in map {
            obj.insert(k, Value::Number(i64::from(v).into()));
        }
        Some(Value::Object(obj))
    } else if let Some(vec) = mc_vec {
        let arr: Vec<Value> = vec
            .into_iter()
            .map(|v| Value::Number(i64::from(v).into()))
            .collect();
        Some(Value::Array(arr))
    } else {
        None
    }
}

/// Extract parsed monotone constraints from an `LgbmSpec`.
pub fn extract_lgbm_spec_monotone(lg: &LgbmSpec) -> Result<ParsedMonotoneConstraints, LabError> {
    match lg
        .lgbm_params
        .as_ref()
        .and_then(|m| m.get(LGBM_MONOTONE_KEY))
    {
        None => Ok((None, None)),
        Some(v) => parse_monotone_from_json_value(v),
    }
}

/// Enforce AF-109 invariant: positional `monotone_constraints` requires explicit `LgbmSpec.features`.
pub fn validate_lgbm_spec_monotone_af109(lg: &LgbmSpec, context: &str) -> Result<(), LabError> {
    let (_, pos_vec) = extract_lgbm_spec_monotone(lg)?;
    if pos_vec.is_some() && lg.features.is_none() {
        return Err(invalid_arg(format!(
            "{context}: positional monotone_constraints requires LgbmSpec.features=[...] to be \
             specified explicitly, or pass a name-keyed dict[str, int] (e.g. {{'feat': 1}}) so \
             AF-109 canonical feature sorting cannot misalign constraints"
        )));
    }
    Ok(())
}

/// Convert JSON `lgbm_params` entries into LightGBM string-keyed parameter map.
pub fn json_lgbm_params_to_string_map(
    params: Option<&BTreeMap<String, Value>>,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let Some(map) = params else {
        return out;
    };
    for (k, v) in map {
        match v {
            Value::Null => {}
            Value::Bool(b) => {
                out.insert(k.clone(), if *b { "true" } else { "false" }.to_string());
            }
            Value::Number(n) => {
                out.insert(k.clone(), n.to_string());
            }
            Value::String(s) => {
                out.insert(k.clone(), s.clone());
            }
            other => {
                out.insert(k.clone(), other.to_string());
            }
        }
    }
    out
}

/// Build LightGBM string params + optional named monotone constraint map for `ResearchLgbmOptions`.
pub fn lgbm_spec_to_options_params(
    lg: &LgbmSpec,
    feat_names: &[String],
    context: &str,
) -> Result<LgbmOptionsParams, LabError> {
    validate_lgbm_spec_monotone_af109(lg, context)?;
    let (mc_map, mc_vec) = extract_lgbm_spec_monotone(lg)?;
    let mut params = json_lgbm_params_to_string_map(lg.lgbm_params.as_ref());
    params.remove(LGBM_MONOTONE_KEY);
    if let Some(map) = mc_map {
        Ok((params, Some(map)))
    } else if let Some(vec) = mc_vec {
        if vec.len() != feat_names.len() {
            return Err(invalid_arg(format!(
                "{context}: monotone_constraints length {} != feature count {}",
                vec.len(),
                feat_names.len()
            )));
        }
        let csv = vec.iter().map(i8::to_string).collect::<Vec<_>>().join(",");
        params.insert(LGBM_MONOTONE_KEY.to_string(), csv);
        Ok((params, None))
    } else {
        Ok((params, None))
    }
}

/// Default `OnlineExpertPipelineSpec` aligned with `OnlineExpertSpec(...)` defaults.
pub fn default_online_expert_pipeline_spec() -> OnlineExpertPipelineSpec {
    OnlineExpertPipelineSpec {
        method: "fixed_share".to_string(),
        eta: 1.0,
        alpha_share: 0.05,
        discount: 0.98,
        loss: "rank_ic".to_string(),
        label: None,
        mask: None,
        purge_gap: None,
        min_obs: 5,
        feature_transform: "none".to_string(),
        post_zscore: false,
        features: None,
    }
}

/// Validate an `OnlineExpertPipelineSpec` against `alfars_strat::OnlineExpertConfig` invariants.
pub fn validate_online_expert_spec(spec: &OnlineExpertPipelineSpec) -> Result<(), LabError> {
    let parsed_method = parse_online_expert_method(&spec.method)?;
    let parsed_loss = parse_online_loss_kind(&spec.loss)?;
    FeatureTransformKind::parse(&spec.feature_transform)
        .map_err(|e| invalid_arg(format!("{e}")))?;
    let eff_purge = match spec.purge_gap {
        Some(pg) if pg < 1 => {
            return Err(invalid_arg(format!(
                "OnlineExpertSpec.purge_gap must be >= 1 (got {pg})"
            )));
        }
        Some(pg) => pg as usize,
        None => 1,
    };
    let cfg = OnlineExpertConfig {
        method: parsed_method,
        eta: spec.eta,
        alpha_share: spec.alpha_share,
        discount: spec.discount,
        loss: parsed_loss,
        purge_gap: eff_purge,
        min_obs: spec.min_obs,
        post_zscore: spec.post_zscore,
    };
    cfg.validate().map_err(|e| invalid_arg(format!("{e}")))?;
    Ok(())
}

/// Returns `true` if `opt` uses an alpha-free risk-parity solver (`Erc` or `RiskBudget`, `AF-155`).
pub fn is_alpha_free_risk_solver(opt: Option<&PipelineBookConfig>) -> bool {
    opt.is_some_and(|o| {
        matches!(
            o.spec.solver,
            ResearchOptSolver::Erc | ResearchOptSolver::RiskBudget
        )
    })
}

/// Resolve effective pipeline factor list, synthesizing a zero-alpha eligibility factor when
/// `spec_factors` is empty (alpha-free ERC / RiskBudget pipelines, `AF-155`).
pub fn effective_pipeline_factors(spec_factors: &[(String, String)]) -> Vec<(String, String)> {
    if spec_factors.is_empty() {
        vec![(
            SYNTHETIC_ZERO_ALPHA_KEY.to_string(),
            SYNTHETIC_ZERO_ALPHA_EXPR.to_string(),
        )]
    } else {
        spec_factors.to_vec()
    }
}

/// Resolve canonical deterministic feature column order across `run`, `predict_live`, and
/// `run_pseudo_prod` (`AF-109`).
pub fn resolve_canonical_model_features(
    spec_features: Option<&[String]>,
    pipeline_factors: &[(String, String)],
) -> Vec<String> {
    match spec_features {
        Some(explicit) => {
            let mut seen = BTreeSet::new();
            explicit
                .iter()
                .filter(|f| seen.insert((*f).clone()))
                .cloned()
                .collect()
        }
        None => {
            let mut names: Vec<String> = pipeline_factors.iter().map(|(k, _)| k.clone()).collect();
            names.sort();
            names.dedup();
            names
        }
    }
}

/// Compute `(skewness, excess_kurtosis)` of a finite return series (returns `(0.0, 0.0)` when `< 4` obs).
pub fn compute_return_moments(rets: &[f64]) -> (f64, f64) {
    let finite: Vec<f64> = rets.iter().copied().filter(|v| v.is_finite()).collect();
    let n = finite.len();
    if n < 4 {
        return (0.0, 0.0);
    }
    let nf = n as f64;
    let mean = finite.iter().sum::<f64>() / nf;
    let mut m2 = 0.0_f64;
    let mut m3 = 0.0_f64;
    let mut m4 = 0.0_f64;
    for &x in &finite {
        let d = x - mean;
        let d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    let var = m2 / nf;
    if !var.is_finite() || var <= 1e-24 {
        return (0.0, 0.0);
    }
    let sd = var.sqrt();
    let skew = (m3 / nf) / (sd * sd * sd);
    let ex_kurt = (m4 / nf) / (var * var) - 3.0;
    (
        if skew.is_finite() { skew } else { 0.0 },
        if ex_kurt.is_finite() { ex_kurt } else { 0.0 },
    )
}

pub fn default_fee_for_schedule(fee_schedule: Option<&str>) -> f64 {
    match fee_schedule {
        Some("cn_ashare_pit") => 0.0001,
        Some("cn_cb_pit") => 0.00005,
        _ => 0.0,
    }
}

pub fn parse_lot_rounding(policy: &str) -> Result<LotRoundingPolicy, LabError> {
    match policy {
        "floor" => Ok(LotRoundingPolicy::Floor),
        "nearest" => Ok(LotRoundingPolicy::Nearest),
        "greedy_topup" => Ok(LotRoundingPolicy::GreedyTopup),
        other => Err(invalid_arg(format!(
            "unknown lot_rounding {other:?} (expected 'floor', 'nearest', or 'greedy_topup')"
        ))),
    }
}

pub fn parse_fee_schedule(fee_schedule: Option<&str>) -> Result<FeeSchedule, LabError> {
    match fee_schedule {
        None | Some("constant") => Ok(FeeSchedule::Constant),
        Some("cn_ashare_pit") => Ok(FeeSchedule::CnAsharePit),
        Some("cn_cb_pit") => Ok(FeeSchedule::CnCbPit),
        Some(other) => Err(invalid_arg(format!(
            "unknown fee_schedule {other:?} (expected None, 'constant', 'cn_ashare_pit', or 'cn_cb_pit')"
        ))),
    }
}

pub fn parse_limit_rule(s: &str) -> Result<LimitRule, LabError> {
    match s {
        "auto" => Ok(LimitRule::Auto),
        "columns_only" => Ok(LimitRule::ColumnsOnly),
        "cn_cb_pit" => Ok(LimitRule::CnCbPit),
        "cn_ashare_pit" => Ok(LimitRule::CnAsharePit),
        "none" => Ok(LimitRule::None),
        other => Err(invalid_arg(format!(
            "unknown limit_rule {other:?} (expected 'auto', 'columns_only', 'cn_cb_pit', 'cn_ashare_pit', or 'none')"
        ))),
    }
}

pub fn parse_explicit_sizing(s: &str) -> Result<ExplicitSizing, LabError> {
    match s {
        "booksize" => Ok(ExplicitSizing::Booksize),
        "nav" => Ok(ExplicitSizing::Nav),
        other => Err(invalid_arg(format!(
            "unknown sizing {other:?} (expected 'booksize' or 'nav')"
        ))),
    }
}

pub fn parse_slippage_model(
    model: &str,
    impact_bps: f64,
    adv_floor: f64,
) -> Result<NavSlippageModel, LabError> {
    match model {
        "flat" => Ok(NavSlippageModel::Flat),
        "sqrt_impact" => {
            if !impact_bps.is_finite() || impact_bps < 0.0 {
                return Err(invalid_arg(format!(
                    "impact_bps must be finite >= 0 (got {impact_bps})"
                )));
            }
            if !adv_floor.is_finite() || adv_floor <= 0.0 {
                return Err(invalid_arg(format!(
                    "adv_floor must be finite > 0 (got {adv_floor})"
                )));
            }
            Ok(NavSlippageModel::SqrtImpact {
                impact_bps,
                adv_floor,
            })
        }
        other => Err(invalid_arg(format!(
            "unknown slippage_model {other:?} (expected 'flat' or 'sqrt_impact')"
        ))),
    }
}

pub fn parse_execution(execution: &str) -> Result<ExplicitExecution, LabError> {
    match execution {
        "vwap" => Ok(ExplicitExecution::Vwap),
        "open" => Ok(ExplicitExecution::Open),
        "close" => Ok(ExplicitExecution::Close),
        other => Err(invalid_arg(format!(
            "unknown execution {other:?} (expected 'vwap', 'open', or 'close')"
        ))),
    }
}

pub fn parse_tier(tier: &str) -> Result<ExplicitTier, LabError> {
    match tier {
        "t1" | "T1" => Ok(ExplicitTier::T1),
        "t2" | "T2" => Ok(ExplicitTier::T2),
        other => Err(invalid_arg(format!(
            "unknown tier {other:?} (expected 't1' or 't2')"
        ))),
    }
}

pub fn parse_mode(mode: &str) -> Result<ExplicitMode, LabError> {
    match mode {
        "auto" => Ok(ExplicitMode::Auto),
        "long_only" => Ok(ExplicitMode::LongOnly),
        "signed" => Ok(ExplicitMode::Signed),
        other => Err(invalid_arg(format!(
            "unknown mode {other:?} (expected 'auto', 'long_only', or 'signed')"
        ))),
    }
}

/// Topologically register `PipelineSpec.universes` onto `lab` so parent universes are always
/// registered before children (`AF-034`).
pub fn register_pipeline_universes(
    lab: &mut AlfarsLab,
    universes: &[UniverseSpecDto],
) -> Result<(), LabError> {
    if universes.is_empty() {
        return Ok(());
    }
    let mut pending: BTreeMap<String, &UniverseSpecDto> = BTreeMap::new();
    let mut order_keys: Vec<String> = Vec::with_capacity(universes.len());
    for dto in universes {
        if !pending.contains_key(&dto.name) {
            order_keys.push(dto.name.clone());
        }
        pending.insert(dto.name.clone(), dto);
    }

    let mut registered_now: BTreeSet<String> = BTreeSet::new();
    for dto in universes {
        if let Some(ref p) = dto.parent
            && lab.field_universe_def(p).is_some()
        {
            registered_now.insert(p.clone());
        }
    }

    let mut ordered: Vec<&UniverseSpecDto> = Vec::with_capacity(pending.len());
    while !pending.is_empty() {
        let mut progressed = false;
        let keys_snapshot: Vec<String> = order_keys
            .iter()
            .filter(|k| pending.contains_key(*k))
            .cloned()
            .collect();
        for name in keys_snapshot {
            let ready = pending
                .get(&name)
                .is_some_and(|s| s.parent.as_ref().is_none_or(|p| registered_now.contains(p)));
            if ready && let Some(s) = pending.remove(&name) {
                registered_now.insert(name);
                ordered.push(s);
                progressed = true;
            }
        }
        if !progressed {
            for name in &order_keys {
                if let Some(s) = pending.remove(name) {
                    ordered.push(s);
                }
            }
            break;
        }
    }

    for dto in ordered {
        lab.define_universe_spec(&dto.name, &dto.expr, dto.parent.as_deref())?;
    }
    Ok(())
}

/// Batch-evaluate lagged (`lag_sessions == 1`) `FactorValueRecord`s directly via
/// `alfars_lab::factor_matrix::run_factor_matrix` (zero PyO3).
pub fn eval_lagged_factors_batch(
    lab: &mut AlfarsLab,
    items: &[(String, String)],
    mask: Option<&str>,
    max_threads: Option<usize>,
) -> Result<HashMap<String, FactorValueRecord>, LabError> {
    lab.ensure_open()?;
    if items.is_empty() {
        return Ok(HashMap::new());
    }
    for (_, expr) in items {
        reject_label_only_ops(expr)?;
    }
    let eff_bytes = lab.budget_max_bytes().unwrap_or(8_589_934_592);
    let eff_threads = max_threads.or_else(|| lab.budget_max_threads());
    let est_dims = lab.estimated_panel_dims();
    let candidates: Vec<FactorMatrixCandidate> = items
        .iter()
        .map(|(key, expression)| FactorMatrixCandidate {
            name: key.clone(),
            key: key.clone(),
            aliases: Vec::new(),
            expression: expression.clone(),
            direction: "long".to_string(),
            class: None,
            factor_id: None,
        })
        .collect();
    let est_cells = (est_dims.0 as u64).saturating_mul(est_dims.1 as u64);
    let max_union_fields = if est_cells > 0 {
        let bytes_per_field = est_cells.saturating_mul(24).max(1);
        let affordable = ((eff_bytes / 4) / bytes_per_field) as usize;
        affordable.clamp(5, 64)
    } else if eff_bytes >= 8_589_934_592 {
        5
    } else {
        3
    };
    let chunk_size = candidates.len().clamp(1, 256);
    let chunks = plan_field_chunks(&candidates, max_union_fields, chunk_size);
    let mut out = HashMap::with_capacity(items.len());
    let mut retained_bytes: u64 = 0;

    for chunk in chunks {
        let request = FactorMatrixRequest {
            universe: None,
            mask,
            frequency: Frequency::D1,
            market: "CN",
            candidates: &chunk,
            max_task_allocation_bytes: eff_bytes,
            max_threads: eff_threads,
            cache_dir: None,
            caller_retained_bytes: retained_bytes,
        };
        let mut produced = Vec::with_capacity(chunk.len());
        let outcome = run_factor_matrix(lab, &request, &mut |value| {
            produced.push((value.meta.key, value.record));
            Ok(())
        })?;
        if let Some(first_fail) = outcome.failures.first() {
            return Err(LabError::Internal(format!(
                "Pipeline factor {:?} failed: [{}] {}",
                first_fail.key, first_fail.stage, first_fail.message
            )));
        }
        for (k, rec) in produced {
            retained_bytes = retained_bytes.saturating_add(rec.estimated_heap_bytes());
            out.insert(k, rec);
        }
    }
    Ok(out)
}

/// Evaluate a registered universe mask directly into a `RawMatrix`.
pub fn eval_universe_mask_raw(lab: &mut AlfarsLab, mask_name: &str) -> Result<RawMatrix, LabError> {
    let eff_bytes = lab.budget_max_bytes().unwrap_or(8_589_934_592);
    let eff_threads = lab.budget_max_threads();
    let out = eval_universe_mask_matrix(lab, mask_name, eff_bytes, eff_threads)?;
    let dates: Vec<String> = out.dates.iter().map(|d| format_trading_ymd(*d)).collect();
    Ok(RawMatrix {
        dates,
        symbols: out.codes,
        values: out.values,
    })
}

/// Build a pure-Rust `FactorValueRecord` + sorted symbol list from a custom row-major matrix
/// aligned to `lab`'s research cutoff and calendar lineage.
#[allow(clippy::too_many_arguments)]
pub fn factor_record_from_matrix(
    lab: &AlfarsLab,
    date_strs: &[String],
    codes: &[String],
    values: &[f64],
    name: &str,
    direction: &str,
    already_lagged: bool,
    market: &str,
) -> Result<(FactorValueRecord, Vec<String>), LabError> {
    let n_dates = date_strs.len();
    let n_codes = codes.len();
    if values.len() != n_dates * n_codes {
        return Err(invalid_arg(format!(
            "values length {} does not match dates({n_dates}) x codes({n_codes})",
            values.len()
        )));
    }
    let mut raw_dates = Vec::with_capacity(n_dates);
    for d in date_strs {
        let parsed = crate::scheduler::parse_date(d)
            .map_err(|e| invalid_arg(format!("invalid date {d:?}: {e:?}")))?;
        raw_dates.push(TradingDate::from_days(u64::from(parsed.days())));
    }
    let raw_instruments: Vec<InstrumentId> = codes
        .iter()
        .map(|c| alfars_data::storage::sources::stable_instrument_id(c))
        .collect();

    let mut row_order: Vec<usize> = (0..n_dates).collect();
    row_order.sort_by_key(|&r| raw_dates.get(r).copied());
    for w in row_order.windows(2) {
        if let [a, b] = w
            && raw_dates.get(*a) == raw_dates.get(*b)
        {
            return Err(invalid_arg("from_matrix dates must be unique"));
        }
    }
    let mut col_order: Vec<usize> = (0..n_codes).collect();
    col_order.sort_by_key(|&c| raw_instruments.get(c).copied());
    for w in col_order.windows(2) {
        if let [a, b] = w
            && raw_instruments.get(*a) == raw_instruments.get(*b)
        {
            return Err(invalid_arg("from_matrix codes must be unique"));
        }
    }
    let trading_dates: Vec<TradingDate> = row_order
        .iter()
        .filter_map(|&r| raw_dates.get(r).copied())
        .collect();
    let instruments: Vec<InstrumentId> = col_order
        .iter()
        .filter_map(|&c| raw_instruments.get(c).copied())
        .collect();
    let sorted_codes: Vec<String> = col_order
        .iter()
        .filter_map(|&c| codes.get(c).cloned())
        .collect();
    let mut flat = Vec::with_capacity(n_dates * n_codes);
    for &r in &row_order {
        let row_off = r * n_codes;
        for &c in &col_order {
            flat.push(values.get(row_off + c).copied().unwrap_or(f64::NAN));
        }
    }

    let as_of = if let Some(cut_as_of) = lab.research_as_of()? {
        let cutoff_day = cut_as_of.micros() / 86_400_000_000;
        if let Some(last) = trading_dates.last()
            && last.days() > cutoff_day
        {
            return Err(LabError::Lookahead {
                detail: format!(
                    "from_matrix max date {} exceeds Lab research cutoff",
                    format_trading_ymd(*last)
                ),
            });
        }
        cut_as_of
    } else {
        let last_day = trading_dates
            .last()
            .map_or(0, |d| d.days().saturating_add(1));
        Timestamp::from_micros(last_day.saturating_mul(86_400_000_000))
    };
    let calendar = lab
        .bound_calendar_lineage()
        .unwrap_or_else(|| PanelCalendarLineage {
            source: "custom".to_string(),
            market: market.to_string(),
            kind: CalendarKind::Trading,
            version: CalendarVersion::Official,
            published_at: as_of,
            rule_schema: "custom-matrix-v1".to_string(),
            content_fingerprint: "custom".to_string(),
        });
    let record = FactorValueRecord::from_custom_matrix(
        trading_dates,
        instruments,
        &flat,
        name.to_string(),
        direction.to_string(),
        market.to_string(),
        !already_lagged,
        as_of,
        &calendar,
    )
    .map_err(|e| invalid_arg(format!("{e}")))?;
    Ok((record, sorted_codes))
}

/// Align and physically truncate an external pre-computed `lag_sessions == 1` `ExternalFactorPanel`
/// (`AF-126`) to the Lab's cutoff-bounded `(target_dates, target_codes)` panel axis, optionally
/// applying a PIT universe mask matrix.
#[allow(clippy::too_many_arguments)]
pub fn align_external_factor_matrix(
    lab: &AlfarsLab,
    entry: &ExternalFactorPanel,
    name: &str,
    target_dates: &[String],
    target_codes: &[String],
    mask_mat: Option<&RawMatrix>,
    cutoff_iso: Option<&str>,
) -> Result<(FactorValueRecord, Vec<String>), LabError> {
    let eff_dates: Vec<String> = target_dates
        .iter()
        .filter(|d| cutoff_iso.is_none_or(|c| d.as_str() <= c))
        .cloned()
        .collect();
    let n_d = eff_dates.len();
    let n_c = target_codes.len();
    if n_d == 0 || n_c == 0 {
        return Err(invalid_arg(format!(
            "external factor {name:?} aligned onto empty lab (dates={n_d}, symbols={n_c}) axis"
        )));
    }
    let ext_d_map: HashMap<&str, usize> = entry
        .date_strs
        .iter()
        .enumerate()
        .map(|(i, d)| (d.as_str(), i))
        .collect();
    let ext_c_map: HashMap<&str, usize> = entry
        .symbols
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let ext_ncols = entry.symbols.len();

    let mask_d_map: HashMap<&str, usize> = mask_mat
        .map(|m| {
            m.dates
                .iter()
                .enumerate()
                .map(|(i, d)| (d.as_str(), i))
                .collect()
        })
        .unwrap_or_default();
    let mask_c_map: HashMap<&str, usize> = mask_mat
        .map(|m| {
            m.symbols
                .iter()
                .enumerate()
                .map(|(i, s)| (s.as_str(), i))
                .collect()
        })
        .unwrap_or_default();
    let mask_ncols = mask_mat.map_or(0, |m| m.symbols.len());

    let mut aligned_vals = vec![f64::NAN; n_d * n_c];
    for (r, d) in eff_dates.iter().enumerate() {
        let Some(&er) = ext_d_map.get(d.as_str()) else {
            continue;
        };
        let src_off = er * ext_ncols;
        let dst_off = r * n_c;
        let mr_opt = mask_mat.and_then(|_| mask_d_map.get(d.as_str()).copied());
        for (c, sym) in target_codes.iter().enumerate() {
            if let Some(m) = mask_mat {
                let m_ok = mr_opt
                    .and_then(|mr| mask_c_map.get(sym.as_str()).map(|&mc| (mr, mc)))
                    .and_then(|(mr, mc)| m.values.get(mr * mask_ncols + mc).copied())
                    .is_some_and(|v| v.is_finite() && v != 0.0);
                if !m_ok {
                    continue;
                }
            }
            if let Some(&ec) = ext_c_map.get(sym.as_str())
                && let Some(&v) = entry.values.get(src_off + ec)
                && let Some(slot) = aligned_vals.get_mut(dst_off + c)
            {
                *slot = v;
            }
        }
    }

    factor_record_from_matrix(
        lab,
        &eff_dates,
        target_codes,
        &aligned_vals,
        name,
        "long",
        true,
        "CN",
    )
}

// ---------------------------------------------------------------------------
// 3. Detailed Aligned Matrix, Universe & Callback Comparison (AF-100)
// ---------------------------------------------------------------------------

pub fn update_per_key_max(map: &mut BTreeMap<String, f64>, key: &str, diff: f64) {
    let entry = map.entry(key.to_string()).or_insert(0.0);
    if diff.is_nan() || entry.is_nan() {
        *entry = f64::NAN;
    } else if diff > *entry {
        *entry = diff;
    }
}

/// Detailed aligned matrix comparison mirroring `crate::pipeline::compare_aligned_matrices`
/// while capturing the exact first `(trade_date, symbol, full_val, trunc_val, abs_diff)` cell
/// violating `tol` (`AF-100`).
#[allow(clippy::too_many_arguments)]
pub fn compare_aligned_matrices_detailed(
    full_mat: &RawMatrix,
    trunc_mat: &RawMatrix,
    start_iso: Option<&str>,
    trunc_iso: &str,
    check_future_zero: bool,
    tol: f64,
    key: &str,
) -> DetailedMatrixCompare {
    let f_ncols = full_mat.symbols.len();
    let t_ncols = trunc_mat.symbols.len();
    if full_mat.values.len() != full_mat.dates.len() * f_ncols
        || trunc_mat.values.len() != trunc_mat.dates.len() * t_ncols
    {
        return DetailedMatrixCompare {
            max_abs_diff: f64::INFINITY,
            n_dates: 0,
            n_symbols: 0,
            first_violation: Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: trunc_iso.to_string(),
                symbol: "<shape_mismatch>".to_string(),
                full_val: f64::NAN,
                trunc_val: f64::NAN,
                abs_diff: f64::INFINITY,
            }),
        };
    }

    let mut f_d_idx: HashMap<&str, usize> = HashMap::with_capacity(full_mat.dates.len());
    for (i, d) in full_mat.dates.iter().enumerate() {
        f_d_idx.insert(d.as_str(), i);
    }
    let mut t_d_idx: HashMap<&str, usize> = HashMap::with_capacity(trunc_mat.dates.len());
    for (i, d) in trunc_mat.dates.iter().enumerate() {
        t_d_idx.insert(d.as_str(), i);
    }
    let mut f_s_idx: HashMap<&str, usize> = HashMap::with_capacity(full_mat.symbols.len());
    for (j, s) in full_mat.symbols.iter().enumerate() {
        f_s_idx.insert(s.as_str(), j);
    }
    let mut t_s_idx: HashMap<&str, usize> = HashMap::with_capacity(trunc_mat.symbols.len());
    for (j, s) in trunc_mat.symbols.iter().enumerate() {
        t_s_idx.insert(s.as_str(), j);
    }

    let mut common_dates: Vec<&str> = f_d_idx
        .keys()
        .copied()
        .filter(|&d| {
            t_d_idx.contains_key(d) && d <= trunc_iso && start_iso.is_none_or(|start| d >= start)
        })
        .collect();
    common_dates.sort_unstable();

    let mut common_syms: Vec<&str> = f_s_idx
        .keys()
        .copied()
        .filter(|&s| t_s_idx.contains_key(s))
        .collect();
    common_syms.sort_unstable();

    let n_dates = common_dates.len();
    let n_symbols = common_syms.len();
    if n_dates == 0 || n_symbols == 0 {
        return DetailedMatrixCompare {
            max_abs_diff: f64::INFINITY,
            n_dates,
            n_symbols,
            first_violation: Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: trunc_iso.to_string(),
                symbol: "<empty_intersection>".to_string(),
                full_val: f64::NAN,
                trunc_val: f64::NAN,
                abs_diff: f64::INFINITY,
            }),
        };
    }

    let mut max_diff = 0.0_f64;
    let mut saw_nan_diff = false;
    let mut first_violation: Option<TruncationViolation> = None;

    for &d_str in &common_dates {
        let (Some(&rf), Some(&rt)) = (f_d_idx.get(d_str), t_d_idx.get(d_str)) else {
            continue;
        };
        let f_row_off = rf * f_ncols;
        let t_row_off = rt * t_ncols;
        for &s_str in &common_syms {
            let (Some(&cf), Some(&ct)) = (f_s_idx.get(s_str), t_s_idx.get(s_str)) else {
                continue;
            };
            let a = full_mat
                .values
                .get(f_row_off + cf)
                .copied()
                .unwrap_or(f64::NAN);
            let b = trunc_mat
                .values
                .get(t_row_off + ct)
                .copied()
                .unwrap_or(f64::NAN);
            let a_nan = a.is_nan();
            let b_nan = b.is_nan();
            if a_nan != b_nan {
                if first_violation.is_none() {
                    first_violation = Some(TruncationViolation {
                        trunc_date: trunc_iso.to_string(),
                        key: key.to_string(),
                        trade_date: d_str.to_string(),
                        symbol: s_str.to_string(),
                        full_val: a,
                        trunc_val: b,
                        abs_diff: f64::INFINITY,
                    });
                }
                return DetailedMatrixCompare {
                    max_abs_diff: f64::INFINITY,
                    n_dates,
                    n_symbols,
                    first_violation,
                };
            }
            if !a_nan {
                let d = (a - b).abs();
                if d.is_nan() {
                    saw_nan_diff = true;
                    if first_violation.is_none() {
                        first_violation = Some(TruncationViolation {
                            trunc_date: trunc_iso.to_string(),
                            key: key.to_string(),
                            trade_date: d_str.to_string(),
                            symbol: s_str.to_string(),
                            full_val: a,
                            trunc_val: b,
                            abs_diff: d,
                        });
                    }
                } else {
                    if d > max_diff {
                        max_diff = d;
                    }
                    if d > tol && first_violation.is_none() {
                        first_violation = Some(TruncationViolation {
                            trunc_date: trunc_iso.to_string(),
                            key: key.to_string(),
                            trade_date: d_str.to_string(),
                            symbol: s_str.to_string(),
                            full_val: a,
                            trunc_val: b,
                            abs_diff: d,
                        });
                    }
                }
            }
        }
    }
    if saw_nan_diff {
        max_diff = f64::NAN;
    }

    if check_future_zero {
        let mut extra_syms: Vec<&str> = full_mat
            .symbols
            .iter()
            .map(String::as_str)
            .filter(|s| !t_s_idx.contains_key(s))
            .collect();
        extra_syms.sort_unstable();
        if !extra_syms.is_empty() {
            let mut extra_max = 0.0_f64;
            let mut found_non_nan = false;
            for &d_str in &common_dates {
                let Some(&rf) = f_d_idx.get(d_str) else {
                    continue;
                };
                let f_row_off = rf * f_ncols;
                for &s_str in &extra_syms {
                    let Some(&cf) = f_s_idx.get(s_str) else {
                        continue;
                    };
                    let v = full_mat
                        .values
                        .get(f_row_off + cf)
                        .copied()
                        .unwrap_or(f64::NAN);
                    if !v.is_nan() {
                        found_non_nan = true;
                        let av = v.abs();
                        if av > extra_max {
                            extra_max = av;
                        }
                        if av > tol && first_violation.is_none() {
                            first_violation = Some(TruncationViolation {
                                trunc_date: trunc_iso.to_string(),
                                key: key.to_string(),
                                trade_date: d_str.to_string(),
                                symbol: s_str.to_string(),
                                full_val: v,
                                trunc_val: 0.0,
                                abs_diff: av,
                            });
                        }
                    }
                }
            }
            if found_non_nan && !max_diff.is_nan() && extra_max > max_diff {
                max_diff = extra_max;
            }
        }
    }

    DetailedMatrixCompare {
        max_abs_diff: max_diff,
        n_dates,
        n_symbols,
        first_violation,
    }
}

/// Exact PIT universe membership comparison across `[start_iso, trunc_iso]`
/// returning total mismatch cell count and the first mismatching `(trade_date, symbol)` (`AF-100`).
pub fn compare_universe_matrices_detailed(
    full_u: &RawMatrix,
    trunc_u: &RawMatrix,
    start_iso: &str,
    trunc_iso: &str,
    key: &str,
) -> DetailedUniverseCompare {
    let f_ncols = full_u.symbols.len();
    let t_ncols = trunc_u.symbols.len();

    let mut f_d: HashMap<&str, usize> = HashMap::with_capacity(full_u.dates.len());
    for (i, d) in full_u.dates.iter().enumerate() {
        f_d.insert(d.as_str(), i);
    }
    let mut t_d: HashMap<&str, usize> = HashMap::with_capacity(trunc_u.dates.len());
    for (i, d) in trunc_u.dates.iter().enumerate() {
        t_d.insert(d.as_str(), i);
    }
    let mut f_c: HashMap<&str, usize> = HashMap::with_capacity(full_u.symbols.len());
    for (j, c) in full_u.symbols.iter().enumerate() {
        f_c.insert(c.as_str(), j);
    }
    let mut t_c: HashMap<&str, usize> = HashMap::with_capacity(trunc_u.symbols.len());
    for (j, c) in trunc_u.symbols.iter().enumerate() {
        t_c.insert(c.as_str(), j);
    }

    let mut all_dates_set: BTreeSet<&str> = BTreeSet::new();
    for &d in f_d.keys().chain(t_d.keys()) {
        if d >= start_iso && d <= trunc_iso {
            all_dates_set.insert(d);
        }
    }

    let mut both_dates: Vec<&str> = Vec::with_capacity(all_dates_set.len());
    let mut first_violation: Option<TruncationViolation> = None;
    for &d in &all_dates_set {
        let in_f = f_d.contains_key(d);
        let in_t = t_d.contains_key(d);
        if in_f && in_t {
            both_dates.push(d);
        } else if first_violation.is_none() {
            first_violation = Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: d.to_string(),
                symbol: "<date_axis_mismatch>".to_string(),
                full_val: if in_f { 1.0 } else { 0.0 },
                trunc_val: if in_t { 1.0 } else { 0.0 },
                abs_diff: 1.0,
            });
        }
    }

    let mut mismatches: usize = 0;
    let missing_dates = all_dates_set.len().saturating_sub(both_dates.len());
    if missing_dates > 0 {
        mismatches += missing_dates * f_ncols.max(t_ncols).max(1);
    }

    let mut common_syms: Vec<&str> = f_c
        .keys()
        .copied()
        .filter(|&s| t_c.contains_key(s))
        .collect();
    common_syms.sort_unstable();

    let n_dates = both_dates.len();
    let n_symbols = common_syms.len();
    if both_dates.is_empty() {
        return DetailedUniverseCompare {
            mismatches,
            n_dates,
            n_symbols,
            max_abs_diff: if mismatches > 0 { 1.0 } else { 0.0 },
            first_violation,
        };
    }

    for &d in &both_dates {
        let (Some(&fr), Some(&tr)) = (f_d.get(d), t_d.get(d)) else {
            continue;
        };
        let f_off = fr * f_ncols;
        let t_off = tr * t_ncols;
        for &s in &common_syms {
            let (Some(&fc), Some(&tc)) = (f_c.get(s), t_c.get(s)) else {
                continue;
            };
            let fa = full_u.values.get(f_off + fc).copied().unwrap_or(f64::NAN);
            let ta = trunc_u.values.get(t_off + tc).copied().unwrap_or(f64::NAN);
            let fb = fa.is_finite() && fa != 0.0;
            let tb = ta.is_finite() && ta != 0.0;
            if fb != tb {
                mismatches += 1;
                if first_violation.is_none() {
                    first_violation = Some(TruncationViolation {
                        trunc_date: trunc_iso.to_string(),
                        key: key.to_string(),
                        trade_date: d.to_string(),
                        symbol: s.to_string(),
                        full_val: if fb { 1.0 } else { 0.0 },
                        trunc_val: if tb { 1.0 } else { 0.0 },
                        abs_diff: 1.0,
                    });
                }
            }
        }
    }

    let mut only_f: Vec<&str> = f_c
        .keys()
        .copied()
        .filter(|s| !t_c.contains_key(s))
        .collect();
    only_f.sort_unstable();
    if !only_f.is_empty() {
        for &d in &both_dates {
            let Some(&fr) = f_d.get(d) else {
                continue;
            };
            let f_off = fr * f_ncols;
            for &s in &only_f {
                let Some(&fc) = f_c.get(s) else {
                    continue;
                };
                let fa = full_u.values.get(f_off + fc).copied().unwrap_or(f64::NAN);
                if fa.is_finite() && fa != 0.0 {
                    mismatches += 1;
                    if first_violation.is_none() {
                        first_violation = Some(TruncationViolation {
                            trunc_date: trunc_iso.to_string(),
                            key: key.to_string(),
                            trade_date: d.to_string(),
                            symbol: s.to_string(),
                            full_val: 1.0,
                            trunc_val: 0.0,
                            abs_diff: 1.0,
                        });
                    }
                }
            }
        }
    }

    let mut only_t: Vec<&str> = t_c
        .keys()
        .copied()
        .filter(|s| !f_c.contains_key(s))
        .collect();
    only_t.sort_unstable();
    if !only_t.is_empty() {
        for &d in &both_dates {
            let Some(&tr) = t_d.get(d) else {
                continue;
            };
            let t_off = tr * t_ncols;
            for &s in &only_t {
                let Some(&tc) = t_c.get(s) else {
                    continue;
                };
                let ta = trunc_u.values.get(t_off + tc).copied().unwrap_or(f64::NAN);
                if ta.is_finite() && ta != 0.0 {
                    mismatches += 1;
                    if first_violation.is_none() {
                        first_violation = Some(TruncationViolation {
                            trunc_date: trunc_iso.to_string(),
                            key: key.to_string(),
                            trade_date: d.to_string(),
                            symbol: s.to_string(),
                            full_val: 0.0,
                            trunc_val: 1.0,
                            abs_diff: 1.0,
                        });
                    }
                }
            }
        }
    }

    DetailedUniverseCompare {
        mismatches,
        n_dates,
        n_symbols,
        max_abs_diff: if mismatches > 0 { 1.0 } else { 0.0 },
        first_violation,
    }
}

/// Strict callback matrix comparison on all dates `<= trunc_iso` (`AF-100`).
pub fn compare_callback_matrices_strict(
    full_mat: &RawMatrix,
    trunc_mat: &RawMatrix,
    start_iso: Option<&str>,
    trunc_iso: &str,
    tol: f64,
    key: &str,
) -> DetailedMatrixCompare {
    if let Some(bad_d) = trunc_mat.dates.iter().find(|d| d.as_str() > trunc_iso) {
        return DetailedMatrixCompare {
            max_abs_diff: f64::INFINITY,
            n_dates: 0,
            n_symbols: 0,
            first_violation: Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: bad_d.clone(),
                symbol: "<date_beyond_trunc>".to_string(),
                full_val: f64::NAN,
                trunc_val: f64::NAN,
                abs_diff: f64::INFINITY,
            }),
        };
    }

    let mut full_dates_le: Vec<&str> = full_mat
        .dates
        .iter()
        .map(String::as_str)
        .filter(|&d| d <= trunc_iso && start_iso.is_none_or(|s| d >= s))
        .collect();
    full_dates_le.sort_unstable();
    full_dates_le.dedup();

    let mut trunc_dates_le: Vec<&str> = trunc_mat
        .dates
        .iter()
        .map(String::as_str)
        .filter(|&d| d <= trunc_iso && start_iso.is_none_or(|s| d >= s))
        .collect();
    trunc_dates_le.sort_unstable();
    trunc_dates_le.dedup();

    if full_dates_le.is_empty() || trunc_dates_le.is_empty() || full_dates_le != trunc_dates_le {
        return DetailedMatrixCompare {
            max_abs_diff: f64::INFINITY,
            n_dates: 0,
            n_symbols: 0,
            first_violation: Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: trunc_iso.to_string(),
                symbol: "<date_axis_mismatch>".to_string(),
                full_val: full_dates_le.len() as f64,
                trunc_val: trunc_dates_le.len() as f64,
                abs_diff: f64::INFINITY,
            }),
        };
    }

    if !trunc_dates_le.contains(&trunc_iso) {
        return DetailedMatrixCompare {
            max_abs_diff: f64::INFINITY,
            n_dates: 0,
            n_symbols: 0,
            first_violation: Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: trunc_iso.to_string(),
                symbol: "<missing_trunc_date>".to_string(),
                full_val: f64::NAN,
                trunc_val: f64::NAN,
                abs_diff: f64::INFINITY,
            }),
        };
    }

    let cmp = compare_aligned_matrices_detailed(
        full_mat, trunc_mat, start_iso, trunc_iso, false, tol, key,
    );
    if !cmp.max_abs_diff.is_finite() || cmp.n_dates == 0 || cmp.n_symbols == 0 {
        return cmp;
    }

    let trunc_sym_set: BTreeSet<&str> = trunc_mat.symbols.iter().map(String::as_str).collect();
    let full_sym_set: BTreeSet<&str> = full_mat.symbols.iter().map(String::as_str).collect();
    let f_ncols = full_mat.symbols.len();
    for (r, d) in full_mat.dates.iter().enumerate() {
        if d.as_str() > trunc_iso || start_iso.is_some_and(|s| d.as_str() < s) {
            continue;
        }
        let off = r * f_ncols;
        for (c, sym) in full_mat.symbols.iter().enumerate() {
            let v = full_mat.values.get(off + c).copied().unwrap_or(f64::NAN);
            if !trunc_sym_set.contains(sym.as_str()) && !v.is_nan() {
                return DetailedMatrixCompare {
                    max_abs_diff: f64::INFINITY,
                    n_dates: cmp.n_dates,
                    n_symbols: cmp.n_symbols,
                    first_violation: Some(TruncationViolation {
                        trunc_date: trunc_iso.to_string(),
                        key: key.to_string(),
                        trade_date: d.clone(),
                        symbol: sym.clone(),
                        full_val: v,
                        trunc_val: f64::NAN,
                        abs_diff: f64::INFINITY,
                    }),
                };
            }
        }
    }
    let t_ncols = trunc_mat.symbols.len();
    for (r, d) in trunc_mat.dates.iter().enumerate() {
        if d.as_str() > trunc_iso || start_iso.is_some_and(|s| d.as_str() < s) {
            continue;
        }
        let off = r * t_ncols;
        for (c, sym) in trunc_mat.symbols.iter().enumerate() {
            let v = trunc_mat.values.get(off + c).copied().unwrap_or(f64::NAN);
            if !full_sym_set.contains(sym.as_str()) && !v.is_nan() {
                return DetailedMatrixCompare {
                    max_abs_diff: f64::INFINITY,
                    n_dates: cmp.n_dates,
                    n_symbols: cmp.n_symbols,
                    first_violation: Some(TruncationViolation {
                        trunc_date: trunc_iso.to_string(),
                        key: key.to_string(),
                        trade_date: d.clone(),
                        symbol: sym.clone(),
                        full_val: f64::NAN,
                        trunc_val: v,
                        abs_diff: f64::INFINITY,
                    }),
                };
            }
        }
    }

    cmp
}

// ---------------------------------------------------------------------------
// 4. Hoisted Live Prediction Engine (Zero PyO3, AF-058 / AF-125..AF-154)
// ---------------------------------------------------------------------------

pub fn align_raw_batch_matrix(
    src_dates: &[TradingDate],
    src_codes: &[String],
    src_vals: &[f64],
    dst_dates: &[TradingDate],
    dst_codes: &[String],
) -> Vec<f64> {
    let n_d = dst_dates.len();
    let n_c = dst_codes.len();
    if src_dates == dst_dates && src_codes == dst_codes && src_vals.len() == n_d * n_c {
        return src_vals.to_vec();
    }
    let s_ncols = src_codes.len();
    let d_map: HashMap<TradingDate, usize> = src_dates
        .iter()
        .copied()
        .enumerate()
        .map(|(i, d)| (d, i))
        .collect();
    let c_map: HashMap<&str, usize> = src_codes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.as_str(), i))
        .collect();
    let mut out = vec![f64::NAN; n_d * n_c];
    for (t, d) in dst_dates.iter().enumerate() {
        if let Some(&sr) = d_map.get(d)
            && let Some(dst_row) = out.get_mut(t * n_c..(t + 1) * n_c)
        {
            let s_off = sr * s_ncols;
            for (dst, code) in dst_row.iter_mut().zip(dst_codes.iter()) {
                if let Some(&sc) = c_map.get(code.as_str())
                    && let Some(&v) = src_vals.get(s_off + sc)
                {
                    *dst = v;
                }
            }
        }
    }
    out
}

pub fn extract_lagged_plane_row_at(
    plane: &LaggedPlaneInput,
    dates: &[TradingDate],
    as_of_idx: usize,
    dst_insts: &[InstrumentId],
) -> Option<Vec<f64>> {
    let target_date = if plane.lag_sessions == 1 {
        dates.get(as_of_idx + 1).copied()?
    } else {
        dates.get(as_of_idx).copied()?
    };
    let row_idx = plane.dates.iter().position(|d| *d == target_date)?;
    let p_ncols = plane.instruments.len();
    let inst_map: HashMap<InstrumentId, usize> = plane
        .instruments
        .iter()
        .copied()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let src_off = row_idx * p_ncols;
    let mut out = vec![f64::NAN; dst_insts.len()];
    for (dst, id) in out.iter_mut().zip(dst_insts.iter()) {
        if let Some(&pc) = inst_map.get(id)
            && let Some(&v) = plane.values.get(src_off + pc)
        {
            *dst = v;
        }
    }
    Some(out)
}

pub fn resolve_rebalance_anchor_idx_live(
    dates: &[TradingDate],
    spec: &ResearchOptSpec,
) -> Option<usize> {
    if spec.rebalance_every <= 1 {
        return None;
    }
    if let Some(ref anchor_str) = spec.rebalance_anchor
        && let Ok(nd) = NaiveDate::parse_from_str(anchor_str.trim(), "%Y-%m-%d")
            .or_else(|_| NaiveDate::parse_from_str(anchor_str.trim(), "%Y%m%d"))
        && let Ok(anchor_date) = naive_date_to_temporal(nd)
        && let Some(idx) = dates
            .iter()
            .position(|d| *d >= TradingDate::from(anchor_date))
    {
        return Some(idx);
    }
    Some(0)
}

pub fn canonicalize_bool_vec_by_symbols(
    symbols: &[String],
    vec: Option<Vec<bool>>,
) -> Option<Vec<bool>> {
    let v = vec?;
    let n = symbols.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| symbols.get(a).cmp(&symbols.get(b)));
    if order.iter().enumerate().all(|(i, &p)| i == p) {
        return Some(v);
    }
    Some(order.iter().filter_map(|&i| v.get(i).copied()).collect())
}

/// Cutoff-bounded hoisted evaluation context shared between standalone `predict_live`
/// and chronological `run_pseudo_prod` (`AF-125`, `AF-126`, `AF-128`, `AF-132`, `AF-133`).
///
/// All DSL panels, masks, unmasked closes, causal return histories, optimizer constraint
/// planes, and lagged training `FactorValueRecord`s are evaluated ONCE strictly `<= lab.cutoff`,
/// while per-day inference slices strictly `..=as_of_idx` for bit-exact zero-lookahead parity.
#[derive(Debug, Clone)]
pub struct HoistedLiveContext {
    pub pipe_factors: Vec<(String, String)>,
    pub is_alpha_free: bool,
    pub external_factors: BTreeMap<String, ExternalFactorPanel>,
    pub pipe_models: Option<Vec<(String, ModelSpec)>>,
    pub pipe_blend: Option<BlendSpec>,
    pub eff_mask_str: Option<String>,
    pub eff_opt: Option<PipelineBookConfig>,
    pub dates: Vec<TradingDate>,
    pub date_strs: Vec<String>,
    pub codes: Vec<String>,
    pub instruments: Vec<InstrumentId>,
    pub cutoff: Option<Timestamp>,
    pub dsl_values: HashMap<String, Vec<f64>>,
    pub masks_bool: BTreeMap<String, Vec<bool>>,
    pub close_aligned: Option<Vec<f64>>,
    pub returns_history: Option<Vec<f64>>,
    pub opt_panels: HashMap<String, Vec<f64>>,
    pub lagged_records: HashMap<String, FactorValueRecord>,
    pub has_fitted_models: bool,
    pub max_threads: Option<usize>,
}

/// Single-step live output including optimizer eligibility mask and effective mask row (`AF-154`).
#[derive(Debug, Clone)]
pub struct HoistedLiveStepOutput {
    pub pred: LivePredictionResult,
    pub eligible_mask: Option<Vec<bool>>,
    pub eff_mask_row: Option<Vec<bool>>,
}

/// Build a pure-Rust `HoistedLiveContext` directly from `&mut AlfarsLab` and `PipelineSpec`.
///
/// `mask_override` follows `OptArg` semantics (`AF-104`):
/// - `None` => use `spec.mask`, falling back to `default_mask`.
/// - `Some(None)` => explicitly clear mask.
/// - `Some(Some(m))` => explicit mask override (`""` treated as `None`).
#[allow(clippy::too_many_arguments)]
pub fn build_hoisted_live_context_pure(
    lab: &mut AlfarsLab,
    spec: &PipelineSpec,
    external_factors: &BTreeMap<String, ExternalFactorPanel>,
    optimizer: Option<PipelineBookConfig>,
    mask_override: Option<Option<String>>,
    default_mask: Option<&str>,
    max_threads: Option<usize>,
) -> Result<HoistedLiveContext, LabError> {
    lab.ensure_open()?;
    let pipe_factors = effective_pipeline_factors(&spec.factors);
    let is_alpha_free = spec.factors.is_empty();
    let pipe_models = spec.models.clone();
    let pipe_blend = spec.blend.clone();

    if pipe_factors.is_empty() {
        return Err(invalid_arg(
            "predict_live requires at least one factor expression",
        ));
    }

    let mut dsl_factor_items: Vec<(String, String)> = Vec::new();
    for (k, expr) in &pipe_factors {
        if !external_factors.contains_key(k) {
            reject_label_only_ops(expr)?;
            dsl_factor_items.push((k.clone(), expr.clone()));
        }
    }
    if let Some(ref model_entries) = pipe_models {
        for (m_name, m_spec) in model_entries {
            if let ModelSpec::Lgbm(lg) = m_spec {
                validate_lgbm_spec_monotone_af109(lg, &format!("predict_live model {m_name:?}"))?;
            }
        }
    }

    if !spec.universes.is_empty() {
        register_pipeline_universes(lab, &spec.universes)?;
    }

    let eff_mask_str: Option<String> = match mask_override {
        Some(None) => None,
        Some(Some(s)) => {
            if s.is_empty() {
                None
            } else {
                Some(s)
            }
        }
        None => spec.mask.clone().filter(|s| !s.is_empty()).or_else(|| {
            default_mask
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
        }),
    };

    let eff_opt = optimizer;

    let mut needed_masks: Vec<String> = Vec::new();
    let mut push_unique_mask = |m: &str| {
        if !m.is_empty() && !needed_masks.iter().any(|x| x == m) {
            needed_masks.push(m.to_string());
        }
    };
    if let Some(ref m) = eff_mask_str {
        push_unique_mask(m);
    }
    for dto in &spec.universes {
        push_unique_mask(&dto.name);
    }
    if let Some(ref entries) = pipe_models {
        for (_, ms) in entries {
            if let Some(m) = ms.mask() {
                push_unique_mask(m);
            }
        }
    }
    if let Some(ref b) = pipe_blend
        && let Some(ref m) = b.mask
    {
        push_unique_mask(m);
    }
    if let Some(ref o) = eff_opt
        && let Some(ref m) = o.spec.mask_expr
    {
        push_unique_mask(m);
    }

    let need_cov_returns = eff_opt
        .as_ref()
        .is_some_and(|o| !matches!(o.spec.covariance, ResearchCovModel::None));

    let mut opt_expr_items: Vec<(String, String)> = Vec::new();
    if let Some(ref o) = eff_opt {
        if o.extras.max_weight_plane.is_none()
            && let Some(ref e) = o.spec.max_weight_expr
        {
            opt_expr_items.push(("__opt_max_w".into(), e.clone()));
        }
        if o.extras.min_weight_plane.is_none()
            && let Some(ref e) = o.spec.min_weight_expr
        {
            opt_expr_items.push(("__opt_min_w".into(), e.clone()));
        }
        if o.extras.adv_plane.is_none()
            && let Some(ref e) = o.spec.adv_expr
        {
            opt_expr_items.push(("__opt_adv".into(), e.clone()));
        }
        if o.extras.target_sum_plane.is_none()
            && let Some(ref e) = o.spec.target_sum_expr
        {
            opt_expr_items.push(("__opt_target_sum".into(), e.clone()));
        }
        if o.extras.gross_limit_plane.is_none()
            && let Some(ref e) = o.spec.gross_limit_expr
        {
            opt_expr_items.push(("__opt_gross_limit".into(), e.clone()));
        }
        if o.spec.group_map.is_none()
            && let Some(ref g) = o.spec.group_field
        {
            opt_expr_items.push(("__opt_group".into(), g.clone()));
        }
        if o.extras.benchmark_plane.is_none()
            && let Some(ref b) = o.spec.benchmark_expr
            && b != "equal_weight"
        {
            opt_expr_items.push(("__opt_benchmark".into(), b.clone()));
        }
        if o.extras.risk_budgets_plane.is_none()
            && let Some(RiskBudgetsSpec::Field(ref f)) = o.spec.risk_budgets
        {
            opt_expr_items.push(("__opt_risk_budgets".into(), f.clone()));
        }
        if o.extras.style_planes.is_empty() {
            for (k, expr) in o.spec.style_exprs.iter().enumerate() {
                opt_expr_items.push((format!("__opt_style_{k}"), expr.clone()));
            }
        }
    }

    let cap = lab.budget_max_bytes().unwrap_or(8_589_934_592);
    let eff_threads = max_threads.or_else(|| lab.budget_max_threads());
    let cutoff = lab.epoch_snapshot().map(|(ts, _)| ts);

    let (dates, codes, dsl_values) = if !dsl_factor_items.is_empty() {
        let raw = eval_raw_factor_matrix_many(
            lab,
            &dsl_factor_items,
            "long",
            None,
            eff_mask_str.as_deref(),
            "CN",
            cap,
            eff_threads,
        )?;
        if !raw.failures.is_empty() {
            return Err(LabError::Internal(format!(
                "predict_live failed evaluating factor(s): {:?}",
                raw.failures
            )));
        }
        let val_map: HashMap<String, Vec<f64>> = raw.values.into_iter().collect();
        (raw.dates, raw.codes, val_map)
    } else {
        let raw_axis = eval_raw_factor_matrix_many(
            lab,
            &[("__live_axis_close".to_string(), "close".to_string())],
            "long",
            None,
            None,
            "CN",
            cap,
            eff_threads,
        )?;
        if !raw_axis.failures.is_empty() {
            return Err(LabError::Internal(format!(
                "predict_live failed resolving lab axis: {:?}",
                raw_axis.failures
            )));
        }
        (raw_axis.dates, raw_axis.codes, HashMap::new())
    };

    let n_dates = dates.len();
    let n_codes = codes.len();

    let mut masks_bool: BTreeMap<String, Vec<bool>> = BTreeMap::new();
    if !needed_masks.is_empty() {
        let mb = eval_universe_masks_matrix(lab, &needed_masks, cap, eff_threads)?;
        for (mname, vals) in &mb.values {
            let aligned = align_raw_batch_matrix(&mb.dates, &mb.codes, vals, &dates, &codes);
            let bools: Vec<bool> = aligned
                .into_iter()
                .map(|v| v.is_finite() && v != 0.0)
                .collect();
            masks_bool.insert(mname.clone(), bools);
        }
    }

    let close_panel_opt = eval_raw_factor_matrix_many(
        lab,
        &[("__live_close".to_string(), "close".to_string())],
        "long",
        None,
        None,
        "CN",
        cap,
        eff_threads,
    )
    .ok()
    .filter(|cp| cp.failures.is_empty() && !cp.dates.is_empty() && !cp.codes.is_empty());

    let (close_aligned, returns_history) = if let Some(cp) = close_panel_opt
        && let Some((_, cvals)) = cp.values.iter().find(|(k, _)| k == "__live_close")
    {
        let closes = align_raw_batch_matrix(&cp.dates, &cp.codes, cvals, &dates, &codes);
        let rets_opt = if need_cov_returns {
            let mut rets = vec![f64::NAN; n_dates * n_codes];
            for t in 1..n_dates {
                if let (Some(prev_r), Some(curr_r), Some(dst_r)) = (
                    closes.get((t - 1) * n_codes..t * n_codes),
                    closes.get(t * n_codes..(t + 1) * n_codes),
                    rets.get_mut(t * n_codes..(t + 1) * n_codes),
                ) {
                    for ((&p0, &p1), dst) in prev_r.iter().zip(curr_r.iter()).zip(dst_r.iter_mut())
                    {
                        if p0.is_finite() && p0 > 0.0 && p1.is_finite() && p1 > 0.0 {
                            *dst = p1 / p0 - 1.0;
                        }
                    }
                }
            }
            Some(rets)
        } else {
            None
        };
        (Some(closes), rets_opt)
    } else {
        (None, None)
    };

    let mut opt_panels: HashMap<String, Vec<f64>> = HashMap::new();
    if !opt_expr_items.is_empty() {
        let opt_raw = eval_raw_factor_matrix_many(
            lab,
            &opt_expr_items,
            "long",
            None,
            None,
            "CN",
            cap,
            eff_threads,
        )?;
        if !opt_raw.failures.is_empty() {
            return Err(LabError::Internal(format!(
                "predict_live failed evaluating optimizer constraint expression(s): {:?}",
                opt_raw.failures
            )));
        }
        for (k, vals) in &opt_raw.values {
            let aligned =
                align_raw_batch_matrix(&opt_raw.dates, &opt_raw.codes, vals, &dates, &codes);
            opt_panels.insert(k.clone(), aligned);
        }
    }

    let date_strs: Vec<String> = dates.iter().map(|d| format_trading_ymd(*d)).collect();
    let instruments: Vec<InstrumentId> = codes
        .iter()
        .map(|c| alfars_data::storage::sources::stable_instrument_id(c))
        .collect();

    // Determine whether any model requires lagged `FactorValueRecord` training history and
    // batch-evaluate all required lagged FactorValueRecords ONCE.
    let mut needed_lagged_names: BTreeSet<String> = BTreeSet::new();
    let mut has_fitted_models = false;
    if let Some(ref model_entries) = pipe_models {
        for (_, m_spec) in model_entries {
            let needs_fit = match m_spec {
                ModelSpec::Lgbm(_) | ModelSpec::OnlineExpert(_) => true,
                ModelSpec::Linear(ls) => {
                    let kind = LinearModelKind::parse(&ls.model)
                        .map_err(|e| invalid_arg(format!("{e}")))?;
                    !(kind.is_label_free() || ls.weights.is_some())
                }
            };
            if needs_fit {
                has_fitted_models = true;
                match m_spec.features() {
                    Some(fs) => {
                        for f in fs {
                            needed_lagged_names.insert(f.clone());
                        }
                    }
                    None => {
                        for (k, _) in &pipe_factors {
                            needed_lagged_names.insert(k.clone());
                        }
                    }
                }
            }
        }
    }

    let mut lagged_records: HashMap<String, FactorValueRecord> = HashMap::new();
    if !needed_lagged_names.is_empty() {
        let mut dsl_lagged_items: Vec<(String, String)> = Vec::new();
        let mut needed_ext: Vec<String> = Vec::new();
        for nm in &needed_lagged_names {
            if external_factors.contains_key(nm) {
                needed_ext.push(nm.clone());
            } else {
                let ex = pipe_factors
                    .iter()
                    .find(|(k, _)| k == nm)
                    .map(|(_, v)| v.as_str())
                    .ok_or_else(|| {
                        invalid_arg(format!(
                            "predict_live model references unknown factor {nm:?}"
                        ))
                    })?;
                dsl_lagged_items.push((nm.clone(), ex.to_string()));
            }
        }
        if !dsl_lagged_items.is_empty() {
            let evaluated = eval_lagged_factors_batch(
                lab,
                &dsl_lagged_items,
                eff_mask_str.as_deref(),
                max_threads,
            )?;
            lagged_records.extend(evaluated);
        }
        if !needed_ext.is_empty() {
            let mask_mat = match eff_mask_str.as_deref() {
                Some(m) if !m.is_empty() => Some(eval_universe_mask_raw(lab, m)?),
                _ => None,
            };
            let cutoff_iso = cutoff.and_then(|ts| {
                let last_micros = ts.micros().saturating_sub(1);
                chrono::DateTime::from_timestamp_micros(last_micros as i64)
                    .map(|dt| dt.date_naive().format("%Y-%m-%d").to_string())
            });
            for nm in &needed_ext {
                if let Some(entry) = external_factors.get(nm) {
                    let (rec, _) = align_external_factor_matrix(
                        lab,
                        entry,
                        nm,
                        &date_strs,
                        &codes,
                        mask_mat.as_ref(),
                        cutoff_iso.as_deref(),
                    )?;
                    lagged_records.insert(nm.clone(), rec);
                }
            }
        }
    }

    Ok(HoistedLiveContext {
        pipe_factors,
        is_alpha_free,
        external_factors: external_factors.clone(),
        pipe_models,
        pipe_blend,
        eff_mask_str,
        eff_opt,
        dates,
        date_strs,
        codes,
        instruments,
        cutoff,
        dsl_values,
        masks_bool,
        close_aligned,
        returns_history,
        opt_panels,
        lagged_records,
        has_fitted_models,
        max_threads,
    })
}

/// Evaluate a single causal live step at `as_of_idx` directly from a `HoistedLiveContext`,
/// strictly slicing history `..=as_of_idx` (`AF-125`, `AF-126`, `AF-128`, `AF-132`, `AF-133`, `AF-154`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_live_step_from_hoisted(
    lab: &mut AlfarsLab,
    ctx: &HoistedLiveContext,
    as_of_idx: usize,
    as_of_str: &str,
    fit_window_range: Option<DateRange>,
    cur_w_raw_order: Option<&[f64]>,
    parsed_refit_mode: LiveRefitMode,
    skip_model_on_hold: bool,
) -> Result<HoistedLiveStepOutput, LabError> {
    let n_codes = ctx.codes.len();
    let row_off = as_of_idx * n_codes;

    let mut live_mask_rows: BTreeMap<String, Vec<bool>> = BTreeMap::new();
    for (mname, flat_bools) in &ctx.masks_bool {
        if let Some(slice) = flat_bools.get(row_off..row_off + n_codes) {
            live_mask_rows.insert(mname.clone(), slice.to_vec());
        }
    }

    let ref_prices: Option<Vec<f64>> = ctx
        .close_aligned
        .as_ref()
        .and_then(|c| c.get(row_off..row_off + n_codes))
        .map(|s| s.to_vec());

    let extract_opt_panel_row = |key: &str| -> Option<Vec<f64>> {
        ctx.opt_panels
            .get(key)
            .and_then(|v| v.get(row_off..row_off + n_codes))
            .map(|s| s.to_vec())
    };

    // AF-125 hold-day fast path.
    let mut off_cadence_hold_outcome: Option<(Vec<f64>, String, Vec<f64>)> = None;
    if skip_model_on_hold
        && let Some(ref opt_spec) = ctx.eff_opt
        && opt_spec.spec.rebalance_every > 1
        && let Some(cur_w) = cur_w_raw_order
        && cur_w.len() == n_codes
        && cur_w.iter().any(|w| w.abs() > 1e-9)
    {
        let anchor_idx = resolve_rebalance_anchor_idx_live(&ctx.dates, &opt_spec.spec);
        let exec_idx = as_of_idx.saturating_add(1);
        let is_reb = match anchor_idx {
            Some(a) => exec_idx.abs_diff(a) % opt_spec.spec.rebalance_every == 0,
            None => true,
        };
        if !is_reb {
            let mask_row: Option<Vec<bool>> = opt_spec
                .extras
                .mask_plane
                .as_ref()
                .and_then(|p| {
                    extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments)
                })
                .map(|r| r.into_iter().map(|v| v.is_finite() && v != 0.0).collect())
                .or_else(|| {
                    opt_spec
                        .spec
                        .mask_expr
                        .as_deref()
                        .or(ctx.eff_mask_str.as_deref())
                        .and_then(|k| live_mask_rows.get(k).cloned())
                });
            let max_w_row = opt_spec
                .extras
                .max_weight_plane
                .as_ref()
                .and_then(|p| {
                    extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments)
                })
                .or_else(|| extract_opt_panel_row("__opt_max_w"));
            let adv_row = opt_spec
                .extras
                .adv_plane
                .as_ref()
                .and_then(|p| {
                    extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments)
                })
                .or_else(|| extract_opt_panel_row("__opt_adv"));
            let vol_ubs = compute_live_max_weight_caps(
                n_codes,
                max_w_row.as_deref(),
                adv_row.as_deref(),
                &opt_spec.spec,
            );
            let mut out_w = cur_w.to_vec();
            let mut changed = false;
            for (i, w) in out_w.iter_mut().enumerate() {
                if w.abs() <= 1e-12 {
                    continue;
                }
                let mask_ok = mask_row
                    .as_deref()
                    .is_none_or(|m| m.get(i).copied().unwrap_or(false));
                let hard_cap_zero = vol_ubs.get(i).copied().unwrap_or(f64::INFINITY) <= 1e-12;
                let force_exit_mask =
                    !mask_ok && opt_spec.spec.disqualified_policy == DisqualifiedPolicy::ForceExit;
                if hard_cap_zero || force_exit_mask {
                    *w = 0.0;
                    changed = true;
                }
            }
            let st = if changed {
                "hard_exit_off_cadence".to_string()
            } else {
                "hold_off_cadence".to_string()
            };
            if ctx.has_fitted_models {
                let inst_ids: Vec<u64> = ctx.instruments.iter().map(|id| id.as_u64()).collect();
                let eff_mask_canon = canonicalize_bool_vec_by_symbols(&ctx.codes, mask_row);
                return Ok(HoistedLiveStepOutput {
                    pred: canonicalize_live_prediction(LivePredictionResult {
                        as_of_date: as_of_str.to_string(),
                        for_execution_session: "next_open".to_string(),
                        lag_sessions: 0,
                        symbols: ctx.codes.clone(),
                        instruments: inst_ids,
                        signal: vec![f64::NAN; n_codes],
                        target_weights: Some(out_w),
                        solver_status: Some(st),
                        is_rebalance_day: Some(false),
                        ref_prices,
                        universe_flags: live_mask_rows,
                        max_weight_caps: Some(vol_ubs),
                        factor_values: BTreeMap::new(),
                        model_scores: BTreeMap::new(),
                    }),
                    eligible_mask: None,
                    eff_mask_row: eff_mask_canon,
                });
            }
            off_cadence_hold_outcome = Some((out_w, st, vol_ubs));
        }
    }

    let eff_mask_row = ctx
        .eff_mask_str
        .as_deref()
        .and_then(|k| live_mask_rows.get(k).map(Vec::as_slice));
    let mut factor_values: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (name, _) in &ctx.pipe_factors {
        if let Some(ext) = ctx.external_factors.get(name) {
            let next_date_str = ctx.date_strs.get(as_of_idx + 1).ok_or_else(|| {
                invalid_arg(format!(
                    "predict_live(as_of={as_of_str}): external lag_sessions=1 Factor {name:?} \
                     has no T+1 row at the final date {as_of_str} (a lag_sessions=1 external \
                     Factor stores bar-T signal at row T+1)"
                ))
            })?;
            let ext_row_idx = ext
                .date_strs
                .iter()
                .position(|d| d == next_date_str)
                .ok_or_else(|| {
                    invalid_arg(format!(
                        "predict_live(as_of={as_of_str}): external lag_sessions=1 Factor {name:?} \
                         is missing execution-date row {next_date_str} (a lag_sessions=1 external \
                         Factor stores bar-T signal at row T+1)"
                    ))
                })?;
            let ext_c_map: HashMap<&str, usize> = ext
                .symbols
                .iter()
                .enumerate()
                .map(|(i, s)| (s.as_str(), i))
                .collect();
            let ext_off = ext_row_idx * ext.symbols.len();
            let mut row = vec![f64::NAN; n_codes];
            for (i, code) in ctx.codes.iter().enumerate() {
                if eff_mask_row.is_some_and(|m| !m.get(i).copied().unwrap_or(false)) {
                    continue;
                }
                if let Some(&ec) = ext_c_map.get(code.as_str())
                    && let Some(&v) = ext.values.get(ext_off + ec)
                    && let Some(slot) = row.get_mut(i)
                {
                    *slot = v;
                }
            }
            factor_values.insert(name.clone(), row);
        } else {
            let mat = ctx.dsl_values.get(name.as_str()).ok_or_else(|| {
                LabError::Internal(format!("predict_live missing evaluated factor {name:?}"))
            })?;
            let row_slice = mat.get(row_off..row_off + n_codes).ok_or_else(|| {
                LabError::Internal(format!(
                    "predict_live factor {name:?} row {as_of_idx} out of bounds"
                ))
            })?;
            factor_values.insert(name.clone(), row_slice.to_vec());
        }
    }

    let mut model_scores: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut score_keys: Vec<String> = Vec::new();
    let mut score_rows: Vec<Vec<f64>> = Vec::new();
    let has_models = ctx.pipe_models.as_ref().is_some_and(|m| !m.is_empty());
    let as_of_trading_date = ctx.dates.get(as_of_idx).copied();

    if let Some(ref model_entries) = ctx.pipe_models
        && !model_entries.is_empty()
    {
        for (m_name, m_spec) in model_entries {
            let feat_names: Vec<String> =
                resolve_canonical_model_features(m_spec.features(), &ctx.pipe_factors);
            let raw_feats: Vec<Vec<f64>> = feat_names
                .iter()
                .map(|fnm| {
                    factor_values.get(fnm).cloned().ok_or_else(|| {
                        invalid_arg(format!(
                            "predict_live model {m_name:?} references unknown factor {fnm:?}"
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;

            let model_mask_name = m_spec.mask().or(ctx.eff_mask_str.as_deref());
            let model_mask_slice =
                model_mask_name.and_then(|k| live_mask_rows.get(k).map(Vec::as_slice));

            let scored = match m_spec {
                ModelSpec::Linear(ls) => {
                    let parsed_model = LinearModelKind::parse(&ls.model)
                        .map_err(|e| invalid_arg(format!("{e}")))?;
                    let parsed_transform = FeatureTransformKind::parse(&ls.feature_transform)
                        .map_err(|e| invalid_arg(format!("{e}")))?;
                    let parsed_impute =
                        ImputePolicy::parse(&ls.impute).map_err(|e| invalid_arg(format!("{e}")))?;
                    let is_label_free = parsed_model.is_label_free() || ls.weights.is_some();

                    if is_label_free {
                        let p = feat_names.len();
                        let fixed_w = match &ls.weights {
                            Some(wm) => {
                                let mut wv = Vec::with_capacity(p);
                                for nm in &feat_names {
                                    wv.push(*wm.get(nm).ok_or_else(|| {
                                        invalid_arg(format!(
                                            "predict_live LinearSpec.weights missing {nm:?}"
                                        ))
                                    })?);
                                }
                                Some(wv)
                            }
                            None => None,
                        };
                        let coefs: Vec<f64> = if let Some(ref fw) = fixed_w {
                            if ls.l1_normalize {
                                let s: f64 = fw.iter().map(|v| v.abs()).sum();
                                if s > 1e-12 {
                                    fw.iter().map(|v| v / s).collect()
                                } else {
                                    vec![0.0; p]
                                }
                            } else {
                                fw.clone()
                            }
                        } else {
                            vec![1.0 / (p as f64); p]
                        };
                        score_linear_live_row(
                            &raw_feats,
                            model_mask_slice,
                            &coefs,
                            0.0,
                            parsed_transform,
                            parsed_impute,
                            ls.post_zscore,
                        )?
                    } else {
                        let parsed_fit_mode = FitMode::parse(&ls.fit_mode)?;
                        let factor_refs: Vec<&FactorValueRecord> = feat_names
                            .iter()
                            .map(|nm| {
                                ctx.lagged_records.get(nm).ok_or_else(|| {
                                    LabError::Internal(format!(
                                        "predict_live missing lagged factor {nm:?}"
                                    ))
                                })
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        let factor_as_of_idx = as_of_trading_date
                            .and_then(|td| {
                                factor_refs
                                    .first()
                                    .and_then(|f| f.dates().iter().position(|d| *d == td))
                            })
                            .unwrap_or(as_of_idx);
                        let options = ResearchLinearOptions {
                            model: parsed_model,
                            label: ls.label.clone(),
                            mask_expr: model_mask_name.map(ToString::to_string),
                            fit_mode: parsed_fit_mode,
                            rolling_window_days: ls
                                .rolling_window_days
                                .map(|v| usize::try_from(v).unwrap_or(0)),
                            purge_gap: ls.purge_gap.map(|v| usize::try_from(v).unwrap_or(0)),
                            alpha: ls.alpha,
                            alphas: ls.alphas.clone(),
                            l1_ratio: ls.l1_ratio,
                            cv_folds: ls.cv_folds.max(2) as usize,
                            positive: ls.positive,
                            fit_intercept: ls.fit_intercept,
                            l1_normalize: ls.l1_normalize,
                            feature_transform: parsed_transform,
                            impute: parsed_impute,
                            post_zscore: ls.post_zscore,
                            max_threads: ctx.max_threads,
                            feature_names: Some(feat_names.clone()),
                            fixed_weights: None,
                            min_feature_weight: ls.min_feature_weight,
                            max_feature_weight: ls.max_feature_weight,
                        };
                        let cadence = usize::try_from(ls.cadence_days).map_err(|_| {
                            invalid_arg(format!(
                                "LinearSpec.cadence_days must be positive (got {})",
                                ls.cadence_days
                            ))
                        })?;
                        let cap = lab
                            .budget_max_bytes()
                            .map(|b| b as usize)
                            .unwrap_or(4 << 30);
                        lab.research_linear_live_row(
                            &factor_refs,
                            None,
                            &raw_feats,
                            model_mask_slice,
                            factor_as_of_idx,
                            fit_window_range,
                            cadence,
                            parsed_refit_mode,
                            options,
                            cap,
                        )?
                    }
                }
                ModelSpec::Lgbm(lg) => {
                    let parsed_fit_mode = FitMode::parse(&lg.fit_mode)?;
                    let parsed_transform = FeatureTransformKind::parse(&lg.feature_transform)
                        .map_err(|e| invalid_arg(format!("{e}")))?;
                    let factor_refs: Vec<&FactorValueRecord> = feat_names
                        .iter()
                        .map(|nm| {
                            ctx.lagged_records.get(nm).ok_or_else(|| {
                                LabError::Internal(format!(
                                    "predict_live missing lagged factor {nm:?}"
                                ))
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let factor_as_of_idx = as_of_trading_date
                        .and_then(|td| {
                            factor_refs
                                .first()
                                .and_then(|f| f.dates().iter().position(|d| *d == td))
                        })
                        .unwrap_or(as_of_idx);
                    let cadence = usize::try_from(lg.cadence_days).map_err(|_| {
                        invalid_arg(format!(
                            "LgbmSpec.cadence_days must be positive (got {})",
                            lg.cadence_days
                        ))
                    })?;
                    let n_est = usize::try_from(lg.n_estimators).map_err(|_| {
                        invalid_arg(format!(
                            "LgbmSpec.n_estimators must be positive (got {})",
                            lg.n_estimators
                        ))
                    })?;
                    let (lgbm_params, monotone_constraints) = lgbm_spec_to_options_params(
                        lg,
                        &feat_names,
                        &format!("predict_live model {m_name:?}"),
                    )?;
                    let options = ResearchLgbmOptions {
                        label: lg.label.clone(),
                        mask_expr: model_mask_name.map(ToString::to_string),
                        fit_mode: parsed_fit_mode,
                        rolling_window_days: lg
                            .rolling_window_days
                            .map(|v| usize::try_from(v).unwrap_or(0)),
                        purge_gap: lg.purge_gap.map(|v| usize::try_from(v).unwrap_or(0)),
                        lgbm_params,
                        feature_transform: parsed_transform,
                        post_zscore: lg.post_zscore,
                        include_model_text: false,
                        max_threads: ctx.max_threads,
                        feature_names: Some(feat_names.clone()),
                        monotone_constraints,
                    };
                    let cap = lab
                        .budget_max_bytes()
                        .map(|b| b as usize)
                        .unwrap_or(4 << 30);
                    lab.research_lgbm_live_row(
                        &factor_refs,
                        None,
                        &raw_feats,
                        model_mask_slice,
                        factor_as_of_idx,
                        fit_window_range,
                        cadence,
                        n_est,
                        parsed_refit_mode,
                        options,
                        cap,
                    )?
                }
                ModelSpec::OnlineExpert(oe) => {
                    let parsed_method = parse_online_expert_method(&oe.method)?;
                    let parsed_loss = parse_online_loss_kind(&oe.loss)?;
                    let parsed_transform = FeatureTransformKind::parse(&oe.feature_transform)
                        .map_err(|e| invalid_arg(format!("{e}")))?;
                    let factor_refs: Vec<&FactorValueRecord> = feat_names
                        .iter()
                        .map(|nm| {
                            ctx.lagged_records.get(nm).ok_or_else(|| {
                                LabError::Internal(format!(
                                    "predict_live missing lagged factor {nm:?}"
                                ))
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let factor_as_of_idx = as_of_trading_date
                        .and_then(|td| {
                            factor_refs
                                .first()
                                .and_then(|f| f.dates().iter().position(|d| *d == td))
                        })
                        .unwrap_or(as_of_idx);
                    let pg_opt: Option<usize> = match oe.purge_gap {
                        Some(pg) => Some(usize::try_from(pg).map_err(|_| {
                            invalid_arg(format!(
                                "OnlineExpertSpec.purge_gap must be >= 1 (got {pg})"
                            ))
                        })?),
                        None => None,
                    };
                    let options = OnlineExpertResearchOptions {
                        method: parsed_method,
                        eta: oe.eta,
                        alpha_share: oe.alpha_share,
                        discount: oe.discount,
                        loss: parsed_loss,
                        purge_gap: pg_opt,
                        min_obs: oe.min_obs,
                        label: oe.label.clone(),
                        mask_expr: model_mask_name.map(ToString::to_string),
                        feature_transform: parsed_transform,
                        post_zscore: oe.post_zscore,
                        max_threads: ctx.max_threads,
                        feature_names: Some(feat_names.clone()),
                    };
                    let cap = lab
                        .budget_max_bytes()
                        .map(|b| b as usize)
                        .unwrap_or(4 << 30);
                    let (live_scores, _w, _neff, _nupd) = lab.research_online_live_row(
                        &factor_refs,
                        None,
                        &raw_feats,
                        model_mask_slice,
                        factor_as_of_idx,
                        fit_window_range,
                        options,
                        cap,
                    )?;
                    live_scores
                }
            };
            model_scores.insert(m_name.clone(), scored.clone());
            score_keys.push(m_name.clone());
            score_rows.push(scored);
        }
    } else {
        for (name, _) in &ctx.pipe_factors {
            score_keys.push(name.clone());
            if let Some(fv) = factor_values.get(name) {
                score_rows.push(fv.clone());
            }
        }
    }

    let final_signal = if score_rows.len() == 1
        && (ctx.pipe_blend.is_none() || ctx.is_alpha_free)
        && let Some(first_row) = score_rows.first()
    {
        first_row.clone()
    } else {
        let default_blend = if has_models {
            "zscore_average"
        } else {
            "rank_average"
        };
        let blend_method = ctx
            .pipe_blend
            .as_ref()
            .map(|b| b.method.as_str())
            .unwrap_or(default_blend);
        let blend_weights: Option<Vec<f64>> = ctx.pipe_blend.as_ref().and_then(|b| {
            b.weights.as_ref().map(|bw| match bw {
                BlendWeights::Positional(v) => v.clone(),
                BlendWeights::Named(wm) => score_keys
                    .iter()
                    .map(|k| wm.get(k).copied().unwrap_or(1.0))
                    .collect(),
            })
        });
        let blend_mask_slice = ctx
            .pipe_blend
            .as_ref()
            .and_then(|b| b.mask.as_deref())
            .or(ctx.eff_mask_str.as_deref())
            .and_then(|k| live_mask_rows.get(k).map(Vec::as_slice));
        blend_live_rows(
            &score_rows,
            blend_method,
            blend_weights.as_deref(),
            blend_mask_slice,
        )?
    };

    let (
        target_weights,
        solver_status,
        is_rebalance_day,
        max_weight_caps,
        eligible_mask_raw,
        eff_mask_raw,
    ) = if let Some((hold_w, hold_st, hold_caps)) = off_cadence_hold_outcome {
        (
            Some(hold_w),
            Some(hold_st),
            Some(false),
            Some(hold_caps),
            None,
            None,
        )
    } else if let Some(ref opt_spec) = ctx.eff_opt {
        let mask_row: Option<Vec<bool>> = opt_spec
            .extras
            .mask_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .map(|r| r.into_iter().map(|v| v.is_finite() && v != 0.0).collect())
            .or_else(|| {
                opt_spec
                    .spec
                    .mask_expr
                    .as_deref()
                    .or(ctx.eff_mask_str.as_deref())
                    .and_then(|k| live_mask_rows.get(k).cloned())
            });
        let max_w_row = opt_spec
            .extras
            .max_weight_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_max_w"));
        let min_w_row = opt_spec
            .extras
            .min_weight_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_min_w"));
        let adv_row = opt_spec
            .extras
            .adv_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_adv"));
        let ts_override = opt_spec
            .extras
            .target_sum_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_target_sum"))
            .and_then(|v| {
                let fin: Vec<f64> = v.into_iter().filter(|x| x.is_finite()).collect();
                (!fin.is_empty()).then(|| fin.iter().sum::<f64>() / (fin.len() as f64))
            })
            .or_else(|| {
                opt_spec
                    .spec
                    .target_sum_by_date
                    .as_ref()
                    .and_then(|m| m.get(as_of_str).copied())
            })
            .or_else(|| {
                opt_spec
                    .spec
                    .target_sum_series
                    .as_ref()
                    .and_then(|s| s.get(as_of_idx).copied())
            });
        let gl_override = opt_spec
            .extras
            .gross_limit_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_gross_limit"))
            .and_then(|v| {
                let fin: Vec<f64> = v.into_iter().filter(|x| x.is_finite()).collect();
                (!fin.is_empty()).then(|| fin.iter().sum::<f64>() / (fin.len() as f64))
            })
            .or_else(|| {
                opt_spec
                    .spec
                    .gross_limit_by_date
                    .as_ref()
                    .and_then(|m| m.get(as_of_str).copied())
            })
            .or_else(|| {
                opt_spec
                    .spec
                    .gross_limit_series
                    .as_ref()
                    .and_then(|s| s.get(as_of_idx).copied())
            });

        let group_ids: Option<Vec<i64>> = if let Some(ref gm) = opt_spec.spec.group_map {
            Some(
                ctx.codes
                    .iter()
                    .map(|s| *gm.get(s).unwrap_or(&-1))
                    .collect(),
            )
        } else {
            extract_opt_panel_row("__opt_group").map(|row| {
                row.into_iter()
                    .map(|v| if v.is_finite() { v.round() as i64 } else { -1 })
                    .collect()
            })
        };

        let benchmark_row: Option<Vec<f64>> = opt_spec
            .extras
            .benchmark_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_benchmark"));

        let risk_budgets_row: Option<Vec<f64>> = opt_spec
            .extras
            .risk_budgets_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_risk_budgets"));

        let (styles_row_major, n_styles): (Option<Vec<f64>>, usize) =
            if !opt_spec.extras.style_planes.is_empty() {
                let ns = opt_spec.extras.style_planes.len();
                let mut rows = Vec::with_capacity(ns);
                for plane in &opt_spec.extras.style_planes {
                    let r =
                        extract_lagged_plane_row_at(plane, &ctx.dates, as_of_idx, &ctx.instruments)
                            .unwrap_or_else(|| vec![f64::NAN; n_codes]);
                    rows.push(r);
                }
                let mut packed = vec![0.0_f64; n_codes * ns];
                for i in 0..n_codes {
                    let dst_off = i * ns;
                    for (k, r) in rows.iter().enumerate() {
                        if let (Some(dst), Some(&v)) = (packed.get_mut(dst_off + k), r.get(i)) {
                            *dst = v;
                        }
                    }
                }
                (Some(packed), ns)
            } else if !opt_spec.spec.style_exprs.is_empty() {
                let ns = opt_spec.spec.style_exprs.len();
                let mut packed = vec![f64::NAN; n_codes * ns];
                for k in 0..ns {
                    if let Some(r) = extract_opt_panel_row(&format!("__opt_style_{k}")) {
                        for (i, &v) in r.iter().enumerate() {
                            if let Some(dst) = packed.get_mut(i * ns + k) {
                                *dst = v;
                            }
                        }
                    }
                }
                (Some(packed), ns)
            } else {
                (None, 0)
            };

        let style_bounds_vec: Option<Vec<f64>> = if n_styles > 0 && !opt_spec.spec.style_neutral {
            if let Some(ref bmap) = opt_spec.spec.style_bound_map {
                let style_names: Vec<String> = if !opt_spec.extras.style_planes.is_empty() {
                    opt_spec
                        .extras
                        .style_planes
                        .iter()
                        .map(|sp| sp.name.clone())
                        .collect()
                } else {
                    opt_spec.spec.style_exprs.clone()
                };
                let mut bv = Vec::with_capacity(n_styles);
                for name in &style_names {
                    if let Some(&b) = bmap.get(name) {
                        bv.push(b);
                    } else {
                        return Err(invalid_arg(format!(
                            "style_bounds missing entry for style {name:?}"
                        )));
                    }
                }
                Some(bv)
            } else {
                opt_spec.spec.style_bound_scalar.map(|s| vec![s; n_styles])
            }
        } else {
            None
        };

        let extras = LiveOptExtras {
            benchmark_row: benchmark_row.as_deref(),
            risk_budgets_row: risk_budgets_row.as_deref(),
            symbols: Some(ctx.codes.as_slice()),
            styles_row_major: styles_row_major.as_deref(),
            n_styles,
            style_bounds: style_bounds_vec.as_deref(),
        };

        let caps = compute_live_max_weight_caps(
            n_codes,
            max_w_row.as_deref(),
            adv_row.as_deref(),
            &opt_spec.spec,
        );
        let outcome = solve_live_opt_step_with_extras(
            as_of_str,
            &ctx.dates,
            as_of_idx,
            &final_signal,
            mask_row.as_deref(),
            max_w_row.as_deref(),
            min_w_row.as_deref(),
            adv_row.as_deref(),
            group_ids.as_deref(),
            ts_override,
            gl_override,
            ctx.returns_history.as_deref(),
            &opt_spec.spec,
            cur_w_raw_order,
            &extras,
        )?;
        (
            Some(outcome.weights),
            Some(outcome.solver_status),
            Some(outcome.is_rebalance_day),
            Some(caps),
            Some(outcome.eligible_mask),
            mask_row,
        )
    } else {
        (None, None, None, None, None, None)
    };

    let inst_ids: Vec<u64> = ctx.instruments.iter().map(|id| id.as_u64()).collect();
    let eligible_mask = canonicalize_bool_vec_by_symbols(&ctx.codes, eligible_mask_raw);
    let eff_mask_row = canonicalize_bool_vec_by_symbols(&ctx.codes, eff_mask_raw);
    Ok(HoistedLiveStepOutput {
        pred: canonicalize_live_prediction(LivePredictionResult {
            as_of_date: as_of_str.to_string(),
            for_execution_session: "next_open".to_string(),
            lag_sessions: 0,
            symbols: ctx.codes.clone(),
            instruments: inst_ids,
            signal: final_signal,
            target_weights,
            solver_status,
            is_rebalance_day,
            ref_prices,
            universe_flags: live_mask_rows,
            max_weight_caps,
            factor_values: if ctx.is_alpha_free {
                BTreeMap::new()
            } else {
                factor_values
            },
            model_scores,
        }),
        eligible_mask,
        eff_mask_row,
    })
}

// ---------------------------------------------------------------------------
// 5. Pseudo-Production Settlement Math, Cache & Routing Panel (Zero PyO3)
// ---------------------------------------------------------------------------

pub fn effective_pseudo_rate(
    base_rate: f64,
    trade_notional: f64,
    adv: Option<f64>,
    model: NavSlippageModel,
) -> f64 {
    match model {
        NavSlippageModel::Flat => base_rate,
        NavSlippageModel::SqrtImpact {
            impact_bps,
            adv_floor,
        } => {
            if trade_notional <= 0.0 || impact_bps <= 0.0 {
                return base_rate;
            }
            let denom = adv
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(adv_floor)
                .max(adv_floor.max(1e-12));
            let part = (trade_notional / denom).clamp(0.0, 1.0);
            base_rate + impact_bps * 1e-4 * part.sqrt()
        }
    }
}

/// Buy-before-sell continuous settlement (when `sell_before_buy == false`),
/// funding buys strictly from pre-existing cash before sells settle.
#[allow(clippy::too_many_arguments)]
pub fn settle_continuous_buy_then_sell(
    old_vals: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    buy_rate: f64,
    sell_rate: f64,
    adv_row: Option<&[f64]>,
    slippage_model: NavSlippageModel,
) -> (Vec<f64>, f64, f64) {
    let n = old_vals.len();
    let mut buy_vals = vec![0.0_f64; n];
    let mut buy_rates = vec![buy_rate; n];
    let mut need_cash = 0.0_f64;

    for i in 0..n {
        let old_v = old_vals.get(i).copied().unwrap_or(0.0);
        let tgt = target_vals.get(i).copied().unwrap_or(0.0).max(0.0);
        let cb = can_buy.get(i).copied().unwrap_or(false);
        if cb && tgt > old_v {
            let bv = tgt - old_v;
            let adv_i = adv_row.and_then(|r| r.get(i).copied());
            let r_b = effective_pseudo_rate(buy_rate, bv, adv_i, slippage_model);
            if let Some(slot) = buy_vals.get_mut(i) {
                *slot = bv;
            }
            if let Some(slot) = buy_rates.get_mut(i) {
                *slot = r_b;
            }
            need_cash += bv * (1.0 + r_b);
        }
    }
    if need_cash > cash && need_cash > 1e-12 {
        let scale = (cash / need_cash).max(0.0);
        for (i, (bv, br)) in buy_vals.iter_mut().zip(buy_rates.iter_mut()).enumerate() {
            if *bv > 0.0 {
                *bv *= scale;
                let adv_i = adv_row.and_then(|r| r.get(i).copied());
                *br = effective_pseudo_rate(buy_rate, *bv, adv_i, slippage_model);
            }
        }
        let need2: f64 = buy_vals
            .iter()
            .zip(buy_rates.iter())
            .map(|(&bv, &br)| bv * (1.0 + br))
            .sum();
        if need2 > cash && need2 > 1e-12 {
            let s2 = (cash / need2).max(0.0);
            for bv in &mut buy_vals {
                *bv *= s2;
            }
        }
    }

    let mut buy_val_sum = 0.0_f64;
    let mut buy_fee_sum = 0.0_f64;
    for (&bv, &br) in buy_vals.iter().zip(buy_rates.iter()) {
        buy_val_sum += bv;
        buy_fee_sum += bv * br;
    }
    let cash_after_buys = (cash - buy_val_sum - buy_fee_sum).max(0.0);

    let mut sell_val_sum = 0.0_f64;
    let mut sell_fee_sum = 0.0_f64;
    let mut new_vals = vec![0.0_f64; n];
    for (i, nv_dst) in new_vals.iter_mut().enumerate() {
        let old_v = old_vals.get(i).copied().unwrap_or(0.0);
        let tgt = target_vals.get(i).copied().unwrap_or(0.0).max(0.0);
        let cs = can_sell.get(i).copied().unwrap_or(false);
        let bv = buy_vals.get(i).copied().unwrap_or(0.0);
        let sv = if cs && tgt < old_v { old_v - tgt } else { 0.0 };
        if sv > 0.0 {
            let adv_i = adv_row.and_then(|r| r.get(i).copied());
            let r_s = effective_pseudo_rate(sell_rate, sv, adv_i, slippage_model);
            sell_val_sum += sv;
            sell_fee_sum += sv * r_s;
        }
        *nv_dst = (old_v - sv + bv).max(0.0);
    }

    let mut new_cash = cash_after_buys + (sell_val_sum - sell_fee_sum);
    if new_cash.abs() < 1e-10 {
        new_cash = 0.0;
    }
    (new_vals, new_cash, sell_val_sum + buy_val_sum)
}

/// Isolated brokerage commission vs statutory fee split for pseudo-production settlement (`AF-134`).
#[derive(Debug, Clone, Copy)]
pub struct PpFeeSplit {
    pub buy_comm: f64,
    pub sell_comm: f64,
    pub buy_extra: f64,
    pub sell_extra: f64,
    pub min_commission: f64,
    pub slippage_model: NavSlippageModel,
}

impl PpFeeSplit {
    pub fn impact_rate(&self, notional: f64, adv: Option<f64>) -> f64 {
        match self.slippage_model {
            NavSlippageModel::Flat => 0.0,
            NavSlippageModel::SqrtImpact {
                impact_bps,
                adv_floor,
            } => {
                if !notional.is_finite() || notional <= 0.0 || impact_bps <= 0.0 {
                    return 0.0;
                }
                let denom = adv
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(adv_floor)
                    .max(adv_floor.max(1e-12));
                let part = (notional / denom).clamp(0.0, 1.0);
                impact_bps * 1e-4 * part.sqrt()
            }
        }
    }

    pub fn fill_cost(&self, notional: f64, is_buy: bool, adv: Option<f64>) -> f64 {
        let impact = self.impact_rate(notional, adv);
        if is_buy {
            compute_fill_cost(
                notional,
                true,
                self.buy_comm,
                self.buy_extra + impact,
                self.min_commission,
            )
        } else {
            compute_fill_cost(
                notional,
                false,
                self.sell_comm,
                self.sell_extra + impact,
                self.min_commission,
            )
        }
    }
}

/// Signed continuous rebalance for `run_pseudo_prod` (`AF-114`, `AF-119`, `AF-134`),
/// matching `alfars-executor/src/nav_account.rs::settle_signed_continuous_rebalance`.
#[allow(clippy::too_many_arguments)]
pub fn settle_signed_continuous_pp(
    shares: &mut [f64],
    unit_px: &[f64],
    old_vals: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    fee_split: PpFeeSplit,
    adv_row: Option<&[f64]>,
) -> (f64, f64) {
    let mut new_cash = cash;
    let mut total_traded = 0.0;
    for (i, (((((sh, &upx), &old_v), &tgt_raw), &cb), &cs)) in shares
        .iter_mut()
        .zip(unit_px.iter())
        .zip(old_vals.iter())
        .zip(target_vals.iter())
        .zip(can_buy.iter())
        .zip(can_sell.iter())
        .enumerate()
    {
        if !upx.is_finite() || upx <= 0.0 {
            continue;
        }
        let mut tgt = tgt_raw;
        if !cb {
            tgt = tgt.min(old_v);
        }
        if !cs {
            tgt = tgt.max(old_v);
        }
        let delta_val = tgt - old_v;
        if delta_val.abs() <= 1e-12 {
            continue;
        }
        let delta_shares = if tgt.abs() <= 1e-12 {
            -*sh
        } else {
            delta_val / upx
        };
        if delta_shares.abs() <= 1e-12 {
            continue;
        }
        let exec_delta_val = delta_shares * upx;
        let notional = exec_delta_val.abs();
        let is_buy = delta_shares > 0.0;
        let adv_i = adv_row.and_then(|r| r.get(i).copied());
        let fee = fee_split.fill_cost(notional, is_buy, adv_i);
        *sh += delta_shares;
        if sh.abs() < 1e-12 {
            *sh = 0.0;
        }
        new_cash -= exec_delta_val + fee;
        total_traded += notional;
    }
    if new_cash.abs() < 1e-10 {
        new_cash = 0.0;
    }
    (new_cash, total_traded)
}

/// Signed integer-lot rebalance for `run_pseudo_prod` (`AF-114`, `AF-119`, `AF-134`),
/// matching `alfars-executor/src/nav_account.rs::settle_signed_lot_rebalance_step`.
#[allow(clippy::too_many_arguments)]
pub fn settle_signed_lot_pp(
    shares: &mut [f64],
    unit_px: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    fee_split: PpFeeSplit,
    lot_size: usize,
    adv_row: Option<&[f64]>,
    lot_rounding: LotRoundingPolicy,
) -> (f64, f64) {
    let lot = lot_size.max(1) as f64;
    let mut new_cash = cash;
    let mut total_traded = 0.0;
    for (i, ((((sh, &upx), &tgt_val), &cb), &cs)) in shares
        .iter_mut()
        .zip(unit_px.iter())
        .zip(target_vals.iter())
        .zip(can_buy.iter())
        .zip(can_sell.iter())
        .enumerate()
    {
        if !upx.is_finite() || upx <= 0.0 {
            continue;
        }
        let old_s = *sh;
        let desired_shares = if tgt_val.abs() <= 1e-12 {
            0.0
        } else {
            let raw_lots = tgt_val / (upx * lot);
            let rounded_lots = match lot_rounding {
                LotRoundingPolicy::Floor | LotRoundingPolicy::GreedyTopup => raw_lots.trunc(),
                LotRoundingPolicy::Nearest => raw_lots.round(),
            };
            rounded_lots * lot
        };
        let mut delta_shares = desired_shares - old_s;
        if !cb && delta_shares > 0.0 {
            delta_shares = 0.0;
        }
        if !cs && delta_shares < 0.0 {
            delta_shares = 0.0;
        }
        if delta_shares.abs() <= 1e-12 {
            continue;
        }
        let exec_delta_val = delta_shares * upx;
        let notional = exec_delta_val.abs();
        let is_buy = delta_shares > 0.0;
        let adv_i = adv_row.and_then(|r| r.get(i).copied());
        let fee = fee_split.fill_cost(notional, is_buy, adv_i);
        *sh = old_s + delta_shares;
        if sh.abs() < 1e-12 {
            *sh = 0.0;
        }
        new_cash -= exec_delta_val + fee;
        total_traded += notional;
    }
    if new_cash.abs() < 1e-10 {
        new_cash = 0.0;
    }
    (new_cash, total_traded)
}

/// Long-only continuous settlement with brokerage-only minimum commission (`AF-134`).
#[allow(clippy::too_many_arguments)]
pub fn settle_long_only_continuous_with_min_comm(
    shares: &mut [f64],
    unit_px: &[f64],
    old_vals: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    fee_split: PpFeeSplit,
    adv_row: Option<&[f64]>,
    sell_before_buy: bool,
) -> (f64, f64) {
    let n = shares.len();
    let mut new_cash = cash;
    let mut total_traded = 0.0;
    let mut new_vals = old_vals.to_vec();

    let run_sells = |nv: &mut [f64], cur_cash: &mut f64, traded: &mut f64| {
        for (i, (((nv_slot, &old_raw), &tgt_raw), &cs)) in nv
            .iter_mut()
            .zip(old_vals.iter())
            .zip(target_vals.iter())
            .zip(can_sell.iter())
            .enumerate()
        {
            let old_v = old_raw.max(0.0);
            let tgt = tgt_raw.max(0.0);
            if cs && tgt < old_v {
                let sv = old_v - tgt;
                let adv_i = adv_row.and_then(|r| r.get(i).copied());
                let fee = fee_split.fill_cost(sv, false, adv_i);
                *cur_cash += sv - fee;
                *traded += sv;
                *nv_slot = tgt;
            }
        }
    };

    let run_buys = |nv: &mut [f64], cur_cash: &mut f64, traded: &mut f64| {
        let mut buy_vals = vec![0.0_f64; n];
        let mut need_cash = 0.0_f64;
        let mut n_active_buys = 0usize;
        for (i, (((bv_slot, &old_raw), &tgt_raw), &cb)) in buy_vals
            .iter_mut()
            .zip(old_vals.iter())
            .zip(target_vals.iter())
            .zip(can_buy.iter())
            .enumerate()
        {
            let old_v = old_raw.max(0.0);
            let tgt = tgt_raw.max(0.0);
            if cb && tgt > old_v {
                let bv = tgt - old_v;
                let adv_i = adv_row.and_then(|r| r.get(i).copied());
                let fee = fee_split.fill_cost(bv, true, adv_i);
                *bv_slot = bv;
                need_cash += bv + fee;
                n_active_buys += 1;
            }
        }
        let avail = cur_cash.max(0.0);
        if need_cash > avail && need_cash > 1e-12 && n_active_buys > 0 {
            for _ in 0..6 {
                let total_out: f64 = buy_vals
                    .iter()
                    .enumerate()
                    .filter(|&(_, &bv)| bv > 1e-12)
                    .map(|(i, &bv)| {
                        let adv_i = adv_row.and_then(|r| r.get(i).copied());
                        bv + fee_split.fill_cost(bv, true, adv_i)
                    })
                    .sum();
                if total_out <= avail + 1e-9 || total_out <= 1e-12 {
                    break;
                }
                let scale = (avail / total_out).clamp(0.0, 1.0) * 0.999999;
                for bv in &mut buy_vals {
                    *bv *= scale;
                }
            }
        }
        for (i, (&bv, nv_slot)) in buy_vals.iter().zip(nv.iter_mut()).enumerate() {
            if bv > 1e-12 {
                let adv_i = adv_row.and_then(|r| r.get(i).copied());
                let fee = fee_split.fill_cost(bv, true, adv_i);
                if bv + fee <= *cur_cash + 1e-6 {
                    *cur_cash = (*cur_cash - bv - fee).max(0.0);
                    *traded += bv;
                    *nv_slot += bv;
                }
            }
        }
    };

    if sell_before_buy {
        run_sells(&mut new_vals, &mut new_cash, &mut total_traded);
        run_buys(&mut new_vals, &mut new_cash, &mut total_traded);
    } else {
        run_buys(&mut new_vals, &mut new_cash, &mut total_traded);
        run_sells(&mut new_vals, &mut new_cash, &mut total_traded);
    }

    for ((sh, &upx), &nv) in shares.iter_mut().zip(unit_px.iter()).zip(new_vals.iter()) {
        if upx.is_finite() && upx > 0.0 {
            *sh = (nv / upx).max(0.0);
            if *sh < 1e-12 {
                *sh = 0.0;
            }
        }
    }
    if new_cash.abs() < 1e-10 {
        new_cash = 0.0;
    }
    (new_cash, total_traded)
}

pub fn max_lots_for_cap_pp(cur_shares: f64, px: f64, lot: f64, cap: Option<f64>) -> Option<f64> {
    let cap_val = cap?;
    if cap_val.is_infinite() && cap_val.is_sign_positive() {
        return None;
    }
    if !cap_val.is_finite() {
        return Some(0.0);
    }
    let headroom = cap_val + 1e-9 - cur_shares * px;
    if headroom <= 0.0 {
        return Some(0.0);
    }
    let mut max_lots = (headroom / (px * lot)).floor();
    if max_lots >= 1.0 && (cur_shares + max_lots * lot) * px > cap_val + 1e-9 {
        max_lots -= 1.0;
    }
    Some(max_lots.max(0.0))
}

/// Long-only integer-lot settlement with brokerage-only minimum commission (`AF-134`, `AF-152`),
/// matching `alfars-executor/src/nav_account.rs::settle_lot_rebalance_step_with_fees`.
#[allow(clippy::too_many_arguments)]
pub fn settle_long_only_lot_with_min_comm(
    shares: &mut [f64],
    unit_px: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    fee_split: PpFeeSplit,
    lot_size: usize,
    adv_row: Option<&[f64]>,
    lot_rounding: LotRoundingPolicy,
    max_vals: Option<&[f64]>,
    sell_before_buy: bool,
) -> (f64, f64) {
    let n = shares
        .len()
        .min(unit_px.len())
        .min(target_vals.len())
        .min(can_buy.len())
        .min(can_sell.len());
    let lot = lot_size.max(1) as f64;
    let mut new_cash = cash;
    let mut total_traded = 0.0;

    let mut initial_pos_val = 0.0;
    for (&s_i, &px) in shares.iter().zip(unit_px.iter()).take(n) {
        if px.is_finite() && px > 0.0 && s_i > 1e-12 {
            initial_pos_val += s_i * px;
        }
    }
    let total_eq = (cash + initial_pos_val).max(1e-12);

    let track_phase1_sells = !matches!(lot_rounding, LotRoundingPolicy::Floor);
    let mut sold_in_phase1 = if track_phase1_sells {
        vec![false; n]
    } else {
        Vec::new()
    };
    let mut bought_in_phase = if !sell_before_buy {
        vec![false; n]
    } else {
        Vec::new()
    };

    let run_sells = |sh: &mut [f64],
                     cur_cash: &mut f64,
                     traded: &mut f64,
                     sold_flags: &mut [bool],
                     skip_bought: &[bool]| {
        for (i, (((s_slot, &px), &tgt_raw), &sell_ok)) in sh
            .iter_mut()
            .zip(unit_px.iter())
            .zip(target_vals.iter())
            .zip(can_sell.iter())
            .enumerate()
            .take(n)
        {
            if skip_bought.get(i).copied().unwrap_or(false)
                || !sell_ok
                || !px.is_finite()
                || px <= 0.0
                || *s_slot <= 1e-12
            {
                continue;
            }
            let cur_val = *s_slot * px;
            let tgt_val = tgt_raw.max(0.0);
            if tgt_val >= cur_val {
                continue;
            }
            let desired_sell_shares = (cur_val - tgt_val) / px;
            let sell_shares = if tgt_val <= 1e-12 {
                *s_slot
            } else {
                ((desired_sell_shares / lot).round() * lot).min(*s_slot)
            };
            if sell_shares <= 1e-12 {
                continue;
            }
            let sv = sell_shares * px;
            let adv_i = adv_row.and_then(|r| r.get(i).copied());
            let fee = fee_split.fill_cost(sv, false, adv_i);
            *s_slot = (*s_slot - sell_shares).max(0.0);
            if *s_slot < 1e-12 {
                *s_slot = 0.0;
            }
            if let Some(sold_slot) = sold_flags.get_mut(i) {
                *sold_slot = true;
            }
            *cur_cash += sv - fee;
            *traded += sv;
        }
    };

    let run_buys = |sh: &mut [f64], cur_cash: &mut f64, traded: &mut f64, sold_flags: &[bool]| {
        let mut buy_intents: Vec<(usize, f64)> = Vec::new();
        let mut gross_need = 0.0;
        for (i, (((&s_i, &px), &tgt_raw), &buy_ok)) in sh
            .iter()
            .zip(unit_px.iter())
            .zip(target_vals.iter())
            .zip(can_buy.iter())
            .enumerate()
            .take(n)
        {
            if !buy_ok || !px.is_finite() || px <= 0.0 {
                continue;
            }
            if track_phase1_sells && sold_flags.get(i).copied().unwrap_or(false) {
                continue;
            }
            let cur_val = s_i * px;
            let tgt_val = tgt_raw.max(0.0);
            if tgt_val <= cur_val {
                continue;
            }
            let want_val = tgt_val - cur_val;
            let adv_i = adv_row.and_then(|r| r.get(i).copied());
            let want_fee = fee_split.fill_cost(want_val, true, adv_i);
            gross_need += want_val + want_fee;
            buy_intents.push((i, want_val));
        }
        let scale = if gross_need > *cur_cash && gross_need > 1e-12 {
            (*cur_cash / gross_need).max(0.0)
        } else {
            1.0
        };

        let track_buys = matches!(lot_rounding, LotRoundingPolicy::GreedyTopup);
        let mut bought_val = if track_buys { vec![0.0; n] } else { Vec::new() };
        let mut bought_fee = if track_buys { vec![0.0; n] } else { Vec::new() };
        let buy_base_rate = fee_split.buy_comm + fee_split.buy_extra;

        for (i, want_val) in buy_intents {
            let Some(&px) = unit_px.get(i) else {
                continue;
            };
            let Some(s_slot) = sh.get_mut(i) else {
                continue;
            };
            let scaled_val = want_val * scale;
            let adv_i = adv_row.and_then(|r| r.get(i).copied());
            let r_b = buy_base_rate + fee_split.impact_rate(scaled_val, adv_i);

            let mut target_lots = match lot_rounding {
                LotRoundingPolicy::Floor | LotRoundingPolicy::GreedyTopup => {
                    (scaled_val / (px * lot)).floor()
                }
                LotRoundingPolicy::Nearest => (scaled_val / (px * lot)).round(),
            };
            if let Some(caps) = max_vals
                && let Some(cap_lots) = max_lots_for_cap_pp(*s_slot, px, lot, caps.get(i).copied())
            {
                target_lots = target_lots.min(cap_lots);
            }

            let max_lots_by_cash = (*cur_cash / (px * lot * (1.0 + r_b))).floor();
            let mut lots = target_lots.min(max_lots_by_cash).max(0.0);
            if lots < 1.0 {
                continue;
            }

            while lots >= 1.0 {
                let buy_shares = lots * lot;
                let bv = buy_shares * px;
                let fee = fee_split.fill_cost(bv, true, adv_i);
                if bv + fee <= *cur_cash {
                    *s_slot += buy_shares;
                    *cur_cash -= bv + fee;
                    *traded += bv;
                    if track_buys {
                        if let Some(slot) = bought_val.get_mut(i) {
                            *slot = bv;
                        }
                        if let Some(slot) = bought_fee.get_mut(i) {
                            *slot = fee;
                        }
                    }
                    break;
                }
                lots -= 1.0;
            }
        }

        if matches!(lot_rounding, LotRoundingPolicy::GreedyTopup) && *cur_cash > 0.0 {
            loop {
                let mut best: Option<(usize, f64, f64, f64, f64, f64)> = None;
                for (i, ((((&s_i, &px), &tgt_val), &buy_ok), (&sold, (&bv_prev, &bf_prev)))) in sh
                    .iter()
                    .zip(unit_px.iter())
                    .zip(target_vals.iter())
                    .zip(can_buy.iter())
                    .zip(
                        sold_flags
                            .iter()
                            .zip(bought_val.iter().zip(bought_fee.iter())),
                    )
                    .enumerate()
                    .take(n)
                {
                    if sold || !buy_ok {
                        continue;
                    }
                    if !px.is_finite() || px <= 0.0 {
                        continue;
                    }
                    if !tgt_val.is_finite() || tgt_val <= 0.0 {
                        continue;
                    }
                    let cur_val = s_i * px;
                    let deficit_w = tgt_val / total_eq - cur_val / total_eq;
                    if deficit_w <= 1e-12 {
                        continue;
                    }

                    let next_shares = s_i + lot;
                    if let Some(caps) = max_vals {
                        if let Some(cap) = caps.get(i).copied()
                            && (cap.is_nan() || next_shares * px > cap + 1e-9)
                        {
                            continue;
                        }
                    } else {
                        let max_shares = ((tgt_val / (px * lot)).floor() + 1.0) * lot;
                        if next_shares > max_shares + 1e-9 {
                            continue;
                        }
                    }

                    let lot_val = lot * px;
                    let adv_i = adv_row.and_then(|r| r.get(i).copied());
                    let new_bv = bv_prev + lot_val;
                    let new_fee = fee_split.fill_cost(new_bv, true, adv_i);
                    let inc_fee = (new_fee - bf_prev).max(0.0);
                    if lot_val + inc_fee > *cur_cash {
                        continue;
                    }

                    let is_better = match best {
                        None => true,
                        Some((_, best_def, _, _, _, _)) => deficit_w > best_def,
                    };
                    if is_better {
                        best = Some((i, deficit_w, lot_val, inc_fee, new_bv, new_fee));
                    }
                }

                let Some((i, _, lot_val, inc_fee, new_bv, new_fee)) = best else {
                    break;
                };
                if let Some(slot) = sh.get_mut(i) {
                    *slot += lot;
                }
                if let Some(slot) = bought_val.get_mut(i) {
                    *slot = new_bv;
                }
                if let Some(slot) = bought_fee.get_mut(i) {
                    *slot = new_fee;
                }
                *cur_cash -= lot_val + inc_fee;
                *traded += lot_val;
            }
        }
    };

    if sell_before_buy {
        run_sells(
            shares,
            &mut new_cash,
            &mut total_traded,
            &mut sold_in_phase1,
            &[],
        );
        run_buys(shares, &mut new_cash, &mut total_traded, &sold_in_phase1);
    } else {
        let pre_buy_shares = shares.to_vec();
        run_buys(shares, &mut new_cash, &mut total_traded, &sold_in_phase1);
        for (slot, (&before, &after)) in bought_in_phase
            .iter_mut()
            .zip(pre_buy_shares.iter().zip(shares.iter()))
        {
            if after > before + 1e-12 {
                *slot = true;
            }
        }
        run_sells(
            shares,
            &mut new_cash,
            &mut total_traded,
            &mut sold_in_phase1,
            &bought_in_phase,
        );
    }

    if new_cash.abs() < 1e-10 {
        new_cash = 0.0;
    }
    (new_cash, total_traded)
}

// ---------------------------------------------------------------------------
// Bounded Session-Level Pseudo-Prod Target-Weight LRU Cache (AF-125)
// ---------------------------------------------------------------------------

pub const PSEUDO_PROD_CACHE_CAPACITY: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PseudoProdCacheKey {
    pub lab_instance_id: u64,
    pub mem_table_gen: u64,
    pub cutoff_micros: Option<u64>,
    pub data_range: Option<(NaiveDate, NaiveDate)>,
    pub default_mask: Option<String>,
    pub univ_digest: String,
    pub signal_opt_fp: String,
    pub fit_win_iso: Option<(String, String)>,
    pub win_start_iso: String,
    pub win_end_iso: String,
    pub extra_lag: usize,
    pub refit_mode: String,
}

#[derive(Debug, Clone)]
pub struct PseudoProdTargetCacheEntry {
    pub symbols: Vec<String>,
    pub signals: Vec<f64>,
    pub target_weights: Vec<f64>,
    pub solver_statuses: Vec<String>,
    pub day_caps: Vec<Option<Vec<f64>>>,
}

type PseudoProdCacheEntrySlot = (PseudoProdCacheKey, Arc<PseudoProdTargetCacheEntry>);

static PSEUDO_PROD_TARGET_CACHE: OnceLock<Mutex<VecDeque<PseudoProdCacheEntrySlot>>> =
    OnceLock::new();

pub fn pseudo_prod_cache_get(key: &PseudoProdCacheKey) -> Option<Arc<PseudoProdTargetCacheEntry>> {
    let lock = PSEUDO_PROD_TARGET_CACHE.get_or_init(|| Mutex::new(VecDeque::new()));
    let mut guard = lock.lock().ok()?;
    let pos = guard.iter().position(|(k, _)| k == key)?;
    let entry = guard.remove(pos)?;
    let val = Arc::clone(&entry.1);
    guard.push_back(entry);
    Some(val)
}

pub fn pseudo_prod_cache_put(key: PseudoProdCacheKey, val: Arc<PseudoProdTargetCacheEntry>) {
    let lock = PSEUDO_PROD_TARGET_CACHE.get_or_init(|| Mutex::new(VecDeque::new()));
    if let Ok(mut guard) = lock.lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
            guard.remove(pos);
        }
        while guard.len() >= PSEUDO_PROD_CACHE_CAPACITY {
            guard.pop_front();
        }
        guard.push_back((key, val));
    }
}

// ---------------------------------------------------------------------------
// Dominant-Contract Routing Panel Extraction (AF-130)
// ---------------------------------------------------------------------------

/// Owned reference to an in-memory panel table + schema aliases for dominant-contract routing.
#[derive(Clone)]
pub struct RoutingTableInput {
    pub table: Arc<DataTable>,
    pub env_opts: InMemoryEnvOptions,
    pub physical_date_col: String,
    pub physical_symbol_col: Option<String>,
}

pub fn resolve_table_string_column<'a>(
    state: &'a RoutingTableInput,
    logical_name: &str,
) -> Option<&'a StringArray> {
    let table = &state.table;
    if let Some(ColumnData::Str(arr)) = table.column(logical_name) {
        return Some(arr);
    }
    if let Some(ref aliases) = state.env_opts.aliases {
        if let Some(target) = aliases.get(logical_name)
            && let Some(ColumnData::Str(arr)) = table.column(target)
        {
            return Some(arr);
        }
        for (phys, aliased) in aliases {
            if aliased == logical_name
                && let Some(ColumnData::Str(arr)) = table.column(phys)
            {
                return Some(arr);
            }
        }
    }
    if let Some(ref rename) = state.env_opts.rename {
        for (phys, renamed) in rename {
            if renamed == logical_name
                && let Some(ColumnData::Str(arr)) = table.column(phys)
            {
                return Some(arr);
            }
        }
    }
    None
}

pub fn resolve_table_symbol_column(state: &RoutingTableInput) -> Option<&StringArray> {
    if let Some(ref sym_col) = state.physical_symbol_col
        && let Some(arr) = resolve_table_string_column(state, sym_col)
    {
        return Some(arr);
    }
    for candidate in ["symbol", "ts_code", "code", "instrument", "ticker"] {
        if let Some(arr) = resolve_table_string_column(state, candidate) {
            return Some(arr);
        }
    }
    None
}

pub fn extract_routing_symbol_panel(
    routing_table: Option<&RoutingTableInput>,
    explicit_field: Option<&str>,
    all_dates: &[TradingDate],
    canon_symbols: &[String],
    cutoff_date: Option<NaiveDate>,
) -> Result<Option<Vec<Option<String>>>, LabError> {
    let field_name = explicit_field.unwrap_or("dominant_contract");
    let Some(state) = routing_table else {
        if let Some(explicit) = explicit_field {
            return Err(invalid_arg(format!(
                "matching_symbol_field={explicit:?} requires a Lab with an in-memory panel table \
                 (from_dataframe / from_parquet / from_data_spec)"
            )));
        }
        return Ok(None);
    };
    let Some(val_arr) = resolve_table_string_column(state, field_name) else {
        if let Some(explicit) = explicit_field {
            return Err(invalid_arg(format!(
                "matching_symbol_field={explicit:?} not found as a string column in lab data"
            )));
        }
        return Ok(None);
    };
    let Some(sym_arr) = resolve_table_symbol_column(state) else {
        return Err(invalid_arg(format!(
            "matching_symbol_field={field_name:?}: could not locate symbol column in lab data"
        )));
    };
    let Some(date_col_data) = state.table.column(&state.physical_date_col) else {
        return Err(invalid_arg(format!(
            "matching_symbol_field={field_name:?}: date column {:?} not found in lab data",
            state.physical_date_col
        )));
    };

    let (date_days, date_valid) = date_col_data.to_date32();
    let cutoff_days = cutoff_date.map(naive_date_to_epoch_days);
    let mut date_to_row: HashMap<i32, usize> = HashMap::with_capacity(all_dates.len());
    for (t, d) in all_dates.iter().enumerate() {
        let civil =
            Date::try_from(*d).map_err(|_| invalid_arg("trading date out of civil Date range"))?;
        let nd = NaiveDate::try_from(civil)
            .map_err(|_| invalid_arg("trading date out of NaiveDate range"))?;
        let ed = naive_date_to_epoch_days(nd);
        if cutoff_days.is_none_or(|c| ed <= c) {
            date_to_row.insert(ed, t);
        }
    }
    let sym_to_col: HashMap<&str, usize> = canon_symbols
        .iter()
        .enumerate()
        .map(|(j, s)| (s.as_str(), j))
        .collect();
    let n_dates = all_dates.len();
    let n_syms = canon_symbols.len();
    let mut panel: Vec<Option<String>> = vec![None; n_dates * n_syms];
    let n_rows = state.table.num_rows();
    for r in 0..n_rows {
        if date_valid.get(r).copied().unwrap_or(0) == 0 {
            continue;
        }
        let Some(&ed) = date_days.get(r) else {
            continue;
        };
        let Some(&t) = date_to_row.get(&ed) else {
            continue;
        };
        if sym_arr.is_null(r) || val_arr.is_null(r) {
            continue;
        }
        let sym = sym_arr.value(r).trim();
        let routed = val_arr.value(r).trim();
        if routed.is_empty() {
            continue;
        }
        if let Some(&j) = sym_to_col.get(sym)
            && let Some(slot) = panel.get_mut(t * n_syms + j)
        {
            *slot = Some(routed.to_string());
        }
    }
    Ok(Some(panel))
}

// ---------------------------------------------------------------------------
// 6. Pseudo-Production Replay Request, Outcome & Pure-Rust Engine (AF-102..AF-157)
// ---------------------------------------------------------------------------

/// Optional session-identity metadata enabling bounded target-weight LRU caching (`AF-125`).
#[derive(Debug, Clone)]
pub struct PseudoProdCacheContext {
    pub lab_instance_id: u64,
    pub mem_table_gen: u64,
    pub data_range: Option<(NaiveDate, NaiveDate)>,
    pub default_mask: Option<String>,
    pub univ_digest: String,
    pub signal_opt_fp: Option<String>,
}

/// Pure-Rust request configuration for `PipelineRunner::run_pseudo_prod` / `run_pseudo_prod_pure`.
#[derive(Clone)]
pub struct PseudoProdRequest {
    pub fit_window: Option<(NaiveDate, NaiveDate)>,
    pub window: Option<(NaiveDate, NaiveDate)>,
    pub initial_cash: f64,
    pub matching: String,
    pub intraday_sources: Option<(TableSource, Option<TableSource>)>,
    pub lot_rounding: Option<String>,
    pub sell_before_buy: bool,
    pub refit_mode: LiveRefitMode,
    pub execution: Option<ExecutionSpec>,
    pub matching_symbol_field: Option<String>,
    pub optimizer: Option<PipelineBookConfig>,
    pub external_factors: BTreeMap<String, ExternalFactorPanel>,
    pub default_mask: Option<String>,
    pub max_threads: Option<usize>,
    pub cache_context: Option<PseudoProdCacheContext>,
    pub routing_table: Option<RoutingTableInput>,
}

impl Default for PseudoProdRequest {
    fn default() -> Self {
        Self {
            fit_window: None,
            window: None,
            initial_cash: 1_000_000.0,
            matching: "bar".to_string(),
            intraday_sources: None,
            lot_rounding: None,
            sell_before_buy: true,
            refit_mode: LiveRefitMode::AnchoredCadence,
            execution: None,
            matching_symbol_field: None,
            optimizer: None,
            external_factors: BTreeMap::new(),
            default_mask: None,
            max_threads: None,
            cache_context: None,
            routing_table: None,
        }
    }
}

/// Summary KPIs produced by `run_pseudo_prod_pure`.
#[derive(Debug, Clone)]
pub struct PseudoProdSummaryData {
    pub total_return: f64,
    pub ann_return: f64,
    pub ann_vol: f64,
    pub sharpe: f64,
    pub max_drawdown: f64,
    pub avg_daily_turnover_1way: f64,
    pub final_nav: f64,
    pub avg_cash_ratio: f64,
    pub n_days: usize,
    pub intraday_attribution: Option<IntradayExecutionAttribution>,
}

/// Per-day row in a Matrix-vs-Pseudo-Prod parity comparison (`AF-102`).
#[derive(Debug, Clone, PartialEq)]
pub struct PseudoProdParityDayRow {
    pub trade_date: String,
    pub signal_max_abs_diff: f64,
    pub weight_max_abs_diff: f64,
    pub pp_solver_status: String,
    pub matrix_solver_status: Option<String>,
    pub solver_status_match: bool,
    pub pp_return: f64,
    pub matrix_return: Option<f64>,
    pub return_diff: Option<f64>,
    pub pp_nav_norm: f64,
    pub matrix_nav_norm: Option<f64>,
}

/// Aggregate Matrix-vs-Pseudo-Prod parity diagnostics (`AF-102`).
#[derive(Debug, Clone, PartialEq)]
pub struct PseudoProdParityReport {
    pub signal_max_abs_diff: f64,
    pub weight_max_abs_diff: f64,
    pub solver_status_match_rate: f64,
    pub nav_tracking_error: f64,
    pub final_nav_diff: f64,
    pub n_days: usize,
    pub per_day: Vec<PseudoProdParityDayRow>,
    pub passed: bool,
}

/// Pure-Rust outcome of chronological day-by-day pseudo-production replay (`AF-102`, `AF-108`).
#[derive(Debug, Clone)]
pub struct PseudoProdOutcome {
    pub dates: Vec<String>,
    pub symbols: Vec<String>,
    pub matching: String,
    pub initial_cash: f64,
    pub nav: Vec<f64>,
    pub daily_returns: Vec<f64>,
    pub cash: Vec<f64>,
    pub cash_ratio: Vec<f64>,
    pub turnover_1way: Vec<f64>,
    pub realized_weights: Vec<f64>,
    pub target_weights: Vec<f64>,
    pub signals: Vec<f64>,
    pub solver_statuses: Vec<String>,
    pub summary_data: PseudoProdSummaryData,
}

impl PseudoProdOutcome {
    /// Build the 9-column Arrow `RecordBatch` backing `to_polars()` and `to_pandas()` (`AF-157`).
    pub fn build_record_batch(&self) -> Result<RecordBatch, ArrowError> {
        let turnover_2way: Vec<f64> = self.turnover_1way.iter().map(|&v| 2.0 * v).collect();
        let schema = Arc::new(Schema::new(vec![
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("nav", DataType::Float64, false),
            Field::new("daily_return", DataType::Float64, false),
            Field::new("return", DataType::Float64, false),
            Field::new("cash", DataType::Float64, false),
            Field::new("cash_ratio", DataType::Float64, false),
            Field::new("turnover_1way", DataType::Float64, false),
            Field::new("turnover_2way", DataType::Float64, false),
            Field::new("solver_status", DataType::Utf8, false),
        ]));
        let cols: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter_values(
                self.dates.iter().map(String::as_str),
            )),
            Arc::new(Float64Array::from(self.nav.clone())),
            Arc::new(Float64Array::from(self.daily_returns.clone())),
            Arc::new(Float64Array::from(self.daily_returns.clone())),
            Arc::new(Float64Array::from(self.cash.clone())),
            Arc::new(Float64Array::from(self.cash_ratio.clone())),
            Arc::new(Float64Array::from(self.turnover_1way.clone())),
            Arc::new(Float64Array::from(turnover_2way)),
            Arc::new(StringArray::from_iter_values(
                self.solver_statuses.iter().map(String::as_str),
            )),
        ];
        RecordBatch::try_new(schema, cols)
    }

    /// Compare this chronological replay against pre-extracted Matrix signal, optimizer weights,
    /// solver statuses, and backtest daily returns (`AF-102`).
    #[allow(clippy::too_many_arguments)]
    pub fn compare_matrix_raw(
        &self,
        mat_sig: Option<&RawMatrix>,
        mat_opt: Option<&RawMatrix>,
        mat_status_by_date: &HashMap<String, String>,
        mat_ret_by_date: &HashMap<String, f64>,
        signal_tol: f64,
        weight_tol: f64,
        tracking_error_tol: f64,
    ) -> Result<PseudoProdParityReport, LabError> {
        if !signal_tol.is_finite() || signal_tol < 0.0 {
            return Err(invalid_arg("signal_tol must be finite >= 0.0"));
        }
        if !weight_tol.is_finite() || weight_tol < 0.0 {
            return Err(invalid_arg("weight_tol must be finite >= 0.0"));
        }
        if !tracking_error_tol.is_finite() || tracking_error_tol < 0.0 {
            return Err(invalid_arg("tracking_error_tol must be finite >= 0.0"));
        }

        let n_syms = self.symbols.len();
        let sig_d_idx: HashMap<&str, usize> = mat_sig
            .map(|m| {
                m.dates
                    .iter()
                    .enumerate()
                    .map(|(i, d)| (d.as_str(), i))
                    .collect()
            })
            .unwrap_or_default();
        let sig_s_idx: HashMap<&str, usize> = mat_sig
            .map(|m| {
                m.symbols
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.as_str(), i))
                    .collect()
            })
            .unwrap_or_default();

        let opt_d_idx: HashMap<&str, usize> = mat_opt
            .map(|m| {
                m.dates
                    .iter()
                    .enumerate()
                    .map(|(i, d)| (d.as_str(), i))
                    .collect()
            })
            .unwrap_or_default();
        let opt_s_idx: HashMap<&str, usize> = mat_opt
            .map(|m| {
                m.symbols
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.as_str(), i))
                    .collect()
            })
            .unwrap_or_default();

        let mut signal_max_abs_diff = 0.0_f64;
        let mut weight_max_abs_diff = 0.0_f64;
        let mut status_matches: usize = 0;
        let mut status_total: usize = 0;
        let mut ret_diffs: Vec<f64> = Vec::with_capacity(self.dates.len());
        let mut pp_cum = 1.0_f64;
        let mut mat_cum = 1.0_f64;
        let mut has_mat_ret = false;
        let mut n_days: usize = 0;
        let mut per_day: Vec<PseudoProdParityDayRow> = Vec::with_capacity(self.dates.len());

        for (t, d) in self.dates.iter().enumerate() {
            let row_off = t * n_syms;
            let pp_st = self
                .solver_statuses
                .get(t)
                .map(String::as_str)
                .unwrap_or("");
            let is_skipped_hold_signal =
                matches!(pp_st, "hold_off_cadence" | "hard_exit_off_cadence")
                    && self
                        .signals
                        .get(row_off..row_off + n_syms)
                        .is_some_and(|row| row.iter().all(|v| v.is_nan()));
            let mut day_sig_diff = 0.0_f64;
            let mut aligned_any = false;

            if let Some(ms) = mat_sig
                && let Some(&mr) = sig_d_idx.get(d.as_str())
            {
                aligned_any = true;
                if !is_skipped_hold_signal {
                    let m_ncols = ms.symbols.len();
                    let m_off = mr * m_ncols;
                    for (j, sym) in self.symbols.iter().enumerate() {
                        if let Some(&mc) = sig_s_idx.get(sym.as_str()) {
                            let a = self.signals.get(row_off + j).copied().unwrap_or(f64::NAN);
                            let b = ms.values.get(m_off + mc).copied().unwrap_or(f64::NAN);
                            if a.is_nan() && b.is_nan() {
                                continue;
                            }
                            if a.is_nan() != b.is_nan() {
                                day_sig_diff = f64::INFINITY;
                                signal_max_abs_diff = f64::INFINITY;
                            } else {
                                let diff = (a - b).abs();
                                if diff > day_sig_diff {
                                    day_sig_diff = diff;
                                }
                                if diff > signal_max_abs_diff {
                                    signal_max_abs_diff = diff;
                                }
                            }
                        }
                    }
                }
            }

            let mat_st_opt = mat_status_by_date.get(d.as_str()).map(String::as_str);
            let is_agreed_hold_day =
                matches!(pp_st, "hold_off_cadence" | "no_eligible") && mat_st_opt == Some(pp_st);

            let mut day_w_diff = 0.0_f64;
            if let Some(mo) = mat_opt
                && let Some(&mr) = opt_d_idx.get(d.as_str())
            {
                aligned_any = true;
                if !is_agreed_hold_day {
                    let m_ncols = mo.symbols.len();
                    let m_off = mr * m_ncols;
                    for (j, sym) in self.symbols.iter().enumerate() {
                        if let Some(&mc) = opt_s_idx.get(sym.as_str()) {
                            let a = self.target_weights.get(row_off + j).copied().unwrap_or(0.0);
                            let b = mo.values.get(m_off + mc).copied().unwrap_or(0.0);
                            let a_eff = if a.is_finite() { a } else { 0.0 };
                            let b_eff = if b.is_finite() { b } else { 0.0 };
                            let diff = (a_eff - b_eff).abs();
                            if diff > day_w_diff {
                                day_w_diff = diff;
                            }
                            if diff > weight_max_abs_diff {
                                weight_max_abs_diff = diff;
                            }
                        }
                    }
                }
            }

            let st_match = match mat_st_opt {
                Some(mst) => {
                    aligned_any = true;
                    status_total += 1;
                    let ok = pp_st == mst;
                    if ok {
                        status_matches += 1;
                    }
                    ok
                }
                None => true,
            };

            let pp_r = self.daily_returns.get(t).copied().unwrap_or(0.0);
            let mat_r_opt = mat_ret_by_date.get(d.as_str()).copied();
            if mat_r_opt.is_some() {
                aligned_any = true;
            }
            if !aligned_any && mat_sig.is_some() {
                continue;
            }
            n_days += 1;
            if pp_r.is_finite() {
                pp_cum *= 1.0 + pp_r;
            }
            let (r_diff_opt, mat_cum_opt) = match mat_r_opt {
                Some(mr) if mr.is_finite() => {
                    has_mat_ret = true;
                    mat_cum *= 1.0 + mr;
                    let rd = pp_r - mr;
                    if rd.is_finite() {
                        ret_diffs.push(rd);
                    }
                    (Some(rd), Some(mat_cum))
                }
                _ => (None, None),
            };

            per_day.push(PseudoProdParityDayRow {
                trade_date: d.clone(),
                signal_max_abs_diff: day_sig_diff,
                weight_max_abs_diff: day_w_diff,
                pp_solver_status: pp_st.to_string(),
                matrix_solver_status: mat_st_opt.map(ToString::to_string),
                solver_status_match: st_match,
                pp_return: pp_r,
                matrix_return: mat_r_opt,
                return_diff: r_diff_opt,
                pp_nav_norm: pp_cum,
                matrix_nav_norm: mat_cum_opt,
            });
        }

        let solver_status_match_rate = if status_total > 0 {
            (status_matches as f64) / (status_total as f64)
        } else {
            1.0
        };

        let nav_tracking_error = if ret_diffs.len() > 1 {
            let nf = ret_diffs.len() as f64;
            let mean = ret_diffs.iter().sum::<f64>() / nf;
            let var = ret_diffs.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (nf - 1.0);
            var.max(0.0).sqrt() * 252.0_f64.sqrt()
        } else {
            0.0
        };

        let final_nav_diff = if has_mat_ret {
            (pp_cum - mat_cum).abs()
        } else {
            0.0
        };

        let passed = n_days > 0
            && signal_max_abs_diff.is_finite()
            && signal_max_abs_diff <= signal_tol
            && weight_max_abs_diff.is_finite()
            && weight_max_abs_diff <= weight_tol
            && solver_status_match_rate >= 0.99
            && nav_tracking_error.is_finite()
            && nav_tracking_error <= tracking_error_tol
            && final_nav_diff.is_finite()
            && final_nav_diff <= tracking_error_tol;

        Ok(PseudoProdParityReport {
            signal_max_abs_diff,
            weight_max_abs_diff,
            solver_status_match_rate,
            nav_tracking_error,
            final_nav_diff,
            n_days,
            per_day,
            passed,
        })
    }
}

struct PseudoProdOptionalPanels {
    vol: Option<Vec<f64>>,
    adv: Option<Vec<f64>>,
    trad: Option<Vec<f64>>,
    susp: Option<Vec<f64>>,
    up_limit: Option<Vec<f64>>,
    down_limit: Option<Vec<f64>>,
    low: Option<Vec<f64>>,
    high: Option<Vec<f64>>,
    mult_field: Option<Vec<f64>>,
}

/// Core pure-Rust chronological day-by-day pseudo-production replay loop (`AF-102`..`AF-157`).
pub fn run_pseudo_prod_pure(
    lab: &mut AlfarsLab,
    spec: &PipelineSpec,
    req: &PseudoProdRequest,
) -> Result<PseudoProdOutcome, LabError> {
    lab.ensure_open()?;

    let intraday_mode: Option<IntradayMatchMode> = match req.matching.as_str() {
        "bar" => None,
        "snapshot" => Some(IntradayMatchMode::Snapshot),
        "lob" => Some(IntradayMatchMode::Lob),
        _ => {
            return Err(invalid_arg("matching must be 'bar', 'snapshot', or 'lob'"));
        }
    };
    if intraday_mode.is_some() && req.intraday_sources.is_none() {
        return Err(invalid_arg(
            "matching='snapshot'/'lob' requires a matching_source TableSource with L1/L2 depth or MBO order columns",
        ));
    }
    if !req.initial_cash.is_finite() || req.initial_cash <= 0.0 {
        return Err(invalid_arg(format!(
            "initial_cash must be finite and > 0.0 (got {})",
            req.initial_cash
        )));
    }

    if !spec.universes.is_empty() {
        register_pipeline_universes(lab, &spec.universes)?;
    }

    let exec_spec: ExecutionSpec = if let Some(ref e) = req.execution {
        e.clone()
    } else if let Some(ref pe) = spec.execution {
        pe.clone()
    } else {
        ExecutionSpec {
            tier: "t2".to_string(),
            sizing: Some("nav".to_string()),
            execution: "open".to_string(),
            booksize: req.initial_cash,
            ..Default::default()
        }
    };

    let eff_lot_rounding_str = req
        .lot_rounding
        .as_deref()
        .unwrap_or(exec_spec.lot_rounding.as_str());
    let lot_rounding_policy = parse_lot_rounding(eff_lot_rounding_str)?;

    let exec_field: &str = match exec_spec.execution.as_str() {
        "open" => "open",
        "vwap" => "vwap",
        "close" => "close",
        other => {
            return Err(invalid_arg(format!(
                "unknown execution price {other:?} (expected 'open', 'vwap', or 'close')"
            )));
        }
    };

    let fee_schedule_val = parse_fee_schedule(exec_spec.fee_schedule.as_deref())?;
    let limit_rule_val = parse_limit_rule(&exec_spec.limit_rule)?;
    let eff_limit_rule = match limit_rule_val {
        LimitRule::Auto => match fee_schedule_val {
            FeeSchedule::CnCbPit => LimitRule::CnCbPit,
            FeeSchedule::CnAsharePit => LimitRule::CnAsharePit,
            FeeSchedule::Constant => LimitRule::ColumnsOnly,
        },
        other => other,
    };
    let slippage_model = parse_slippage_model(
        &exec_spec.slippage_model,
        exec_spec.impact_bps,
        exec_spec.adv_floor,
    )?;

    let (cutoff_date, cutoff_micros): (Option<NaiveDate>, Option<u64>) = match lab.epoch_snapshot()
    {
        Some((ts, _)) => {
            let last_micros = ts.micros().saturating_sub(1);
            let nd = chrono::DateTime::from_timestamp_micros(last_micros as i64)
                .map(|dt| dt.date_naive());
            (nd, Some(ts.micros()))
        }
        None => (None, None),
    };

    if let Some((ws, we)) = req.window {
        if ws > we {
            return Err(invalid_arg("window start must be <= end"));
        }
        if let Some(c) = cutoff_date
            && we > c
        {
            return Err(LabError::Lookahead {
                detail: format!(
                    "run_pseudo_prod window end {} exceeds lab.cutoff ({})",
                    we.format("%Y-%m-%d"),
                    c.format("%Y-%m-%d")
                ),
            });
        }
    }

    let (fit_window_range, fit_end_opt, fit_win_iso): (
        Option<DateRange>,
        Option<NaiveDate>,
        Option<(String, String)>,
    ) = match req.fit_window {
        Some((fs, fe)) => {
            let dr = naive_window_to_date_range((fs, fe), "fit_window")?;
            (
                Some(dr),
                Some(fe),
                Some((
                    fs.format("%Y-%m-%d").to_string(),
                    fe.format("%Y-%m-%d").to_string(),
                )),
            )
        }
        None => (None, None, None),
    };

    let want_adv = exec_spec.adv_field.is_some()
        || matches!(slippage_model, NavSlippageModel::SqrtImpact { .. });
    let adv_expr_str = exec_spec
        .adv_field
        .clone()
        .unwrap_or_else(|| "amount".to_string());
    let exec_field_owned = exec_field.to_string();
    let want_tradable = exec_spec.tradable;
    let want_limit_cols = want_tradable && eff_limit_rule != LimitRule::None;
    let want_vwap_hl = want_tradable
        && exec_field_owned == "vwap"
        && matches!(eff_limit_rule, LimitRule::CnCbPit | LimitRule::CnAsharePit);
    let mult_field_opt: Option<String> = match &exec_spec.contract_multiplier {
        Some(ContractMultiplierSpec::Field(f)) => Some(f.clone()),
        _ => None,
    };

    let cap = lab.budget_max_bytes().unwrap_or(8_589_934_592);
    let eff_threads = req.max_threads.or_else(|| lab.budget_max_threads());

    let mut req_items: Vec<(String, String)> =
        vec![("__pp_close".to_string(), "close".to_string())];
    if exec_field_owned != "close" {
        req_items.push(("__pp_exec".to_string(), exec_field_owned.clone()));
    }
    let px_raw =
        eval_raw_factor_matrix_many(lab, &req_items, "long", None, None, "CN", cap, eff_threads)?;
    if !px_raw.failures.is_empty() {
        return Err(invalid_arg(format!(
            "run_pseudo_prod failed loading price panel(s): {:?}",
            px_raw.failures
        )));
    }
    if px_raw.dates.is_empty() || px_raw.codes.is_empty() {
        return Err(invalid_arg("run_pseudo_prod price panel is empty"));
    }

    let n_dates = px_raw.dates.len();
    let n_syms = px_raw.codes.len();
    let mut sym_order: Vec<usize> = (0..n_syms).collect();
    sym_order.sort_by(|&a, &b| px_raw.codes.get(a).cmp(&px_raw.codes.get(b)));
    let canon_symbols: Vec<String> = sym_order
        .iter()
        .filter_map(|&i| px_raw.codes.get(i).cloned())
        .collect();

    let raw_close = px_raw
        .values
        .iter()
        .find(|(k, _)| k == "__pp_close")
        .map(|(_, v)| v.as_slice())
        .ok_or_else(|| {
            LabError::Internal("run_pseudo_prod missing evaluated close panel".into())
        })?;
    let raw_exec = if exec_field_owned == "close" {
        raw_close
    } else {
        px_raw
            .values
            .iter()
            .find(|(k, _)| k == "__pp_exec")
            .map(|(_, v)| v.as_slice())
            .ok_or_else(|| {
                LabError::Internal(format!(
                    "run_pseudo_prod missing evaluated {exec_field_owned:?} panel"
                ))
            })?
    };

    let mut close_mat = vec![f64::NAN; n_dates * n_syms];
    let mut exec_mat = vec![f64::NAN; n_dates * n_syms];
    for (t, (dst_c, dst_e)) in close_mat
        .chunks_exact_mut(n_syms)
        .zip(exec_mat.chunks_exact_mut(n_syms))
        .enumerate()
    {
        let off = t * n_syms;
        for (cj, &orig_j) in sym_order.iter().enumerate() {
            if let (Some(dc), Some(&rc)) = (dst_c.get_mut(cj), raw_close.get(off + orig_j)) {
                *dc = rc;
            }
            if let (Some(de), Some(&re)) = (dst_e.get_mut(cj), raw_exec.get(off + orig_j)) {
                *de = re;
            }
        }
    }

    let all_dates = px_raw.dates;
    let load_optional_panel = |lg: &mut AlfarsLab, key: &str, expr: &str| -> Option<Vec<f64>> {
        let items = vec![(key.to_string(), expr.to_string())];
        let raw_opt =
            eval_raw_factor_matrix_many(lg, &items, "long", None, None, "CN", cap, eff_threads)
                .ok()?;
        if raw_opt.dates.is_empty() || raw_opt.codes.is_empty() {
            return None;
        }
        let (_, vals) = raw_opt.values.iter().find(|(k, _)| k == key)?;
        Some(align_raw_batch_matrix(
            &raw_opt.dates,
            &raw_opt.codes,
            vals,
            &all_dates,
            &canon_symbols,
        ))
    };

    let mult_field_panel = match mult_field_opt.as_deref() {
        Some(fname) => {
            let loaded = load_optional_panel(lab, "__pp_mult", fname);
            if loaded.is_none() {
                return Err(invalid_arg(format!(
                    "contract_multiplier field {fname:?} not found in panel"
                )));
            }
            loaded
        }
        None => None,
    };

    let opt_panels = PseudoProdOptionalPanels {
        vol: want_tradable
            .then(|| load_optional_panel(lab, "__pp_vol", "volume"))
            .flatten(),
        adv: want_adv
            .then(|| load_optional_panel(lab, "__pp_adv", &adv_expr_str))
            .flatten(),
        trad: want_tradable
            .then(|| load_optional_panel(lab, "__pp_trad", "tradable"))
            .flatten(),
        susp: want_tradable
            .then(|| load_optional_panel(lab, "__pp_susp", "suspended"))
            .flatten(),
        up_limit: want_limit_cols
            .then(|| load_optional_panel(lab, "__pp_up_lim", "up_limit"))
            .flatten(),
        down_limit: want_limit_cols
            .then(|| load_optional_panel(lab, "__pp_dn_lim", "down_limit"))
            .flatten(),
        low: want_vwap_hl
            .then(|| load_optional_panel(lab, "__pp_low", "low"))
            .flatten(),
        high: want_vwap_hl
            .then(|| load_optional_panel(lab, "__pp_high", "high"))
            .flatten(),
        mult_field: mult_field_panel,
    };

    let mult_vec: Option<Vec<f64>> = resolve_contract_multipliers(
        &exec_spec.contract_multiplier,
        &canon_symbols,
        opt_panels.mult_field.as_deref(),
    )
    .map_err(invalid_arg)?;
    let mult_at = |i: usize| -> f64 {
        mult_vec
            .as_ref()
            .and_then(|v| v.get(i).copied())
            .unwrap_or(1.0)
    };

    let n_all_dates = all_dates.len();
    let extra_lag = exec_spec.extra_lag_sessions;
    let min_exec_idx = 1_usize.saturating_add(extra_lag);
    if n_all_dates <= min_exec_idx {
        return Err(invalid_arg(format!(
            "run_pseudo_prod requires at least {} trading sessions (extra_lag_sessions={extra_lag})",
            min_exec_idx + 1
        )));
    }

    let mut win_start_idx: usize = match req.window {
        Some((ws, _)) => {
            let ws_core = naive_date_to_temporal(ws)?;
            all_dates
                .iter()
                .position(|d| *d >= TradingDate::from(ws_core))
                .ok_or_else(|| invalid_arg("run_pseudo_prod window contains no trading sessions"))?
        }
        None => match fit_end_opt {
            Some(fe) => {
                let fe_core = naive_date_to_temporal(fe)?;
                all_dates
                    .iter()
                    .position(|d| *d > TradingDate::from(fe_core))
                    .ok_or_else(|| {
                        invalid_arg("run_pseudo_prod has no trading sessions after fit_window end")
                    })?
            }
            None => min_exec_idx,
        },
    };
    let mut win_end_idx: usize = match req.window {
        Some((_, we)) => {
            let we_core = naive_date_to_temporal(we)?;
            all_dates
                .iter()
                .rposition(|d| *d <= TradingDate::from(we_core))
                .ok_or_else(|| invalid_arg("run_pseudo_prod window contains no trading sessions"))?
        }
        None => n_all_dates - 1,
    };
    if let Some(c) = cutoff_date {
        let c_core = naive_date_to_temporal(c)?;
        if let Some(c_idx) = all_dates
            .iter()
            .rposition(|d| *d <= TradingDate::from(c_core))
        {
            win_end_idx = win_end_idx.min(c_idx);
        } else {
            return Err(invalid_arg(
                "run_pseudo_prod has no trading sessions <= lab.cutoff",
            ));
        }
    }
    if win_start_idx < min_exec_idx {
        if win_end_idx >= min_exec_idx {
            win_start_idx = min_exec_idx;
        } else {
            return Err(invalid_arg(format!(
                "run_pseudo_prod requires at least {min_exec_idx} prior session(s) before window[0] for causal as_of (extra_lag_sessions={extra_lag})"
            )));
        }
    }
    if win_start_idx > win_end_idx {
        return Err(invalid_arg(
            "run_pseudo_prod resolved empty execution window",
        ));
    }

    let routing_panel: Option<Vec<Option<String>>> = if intraday_mode.is_some() {
        extract_routing_symbol_panel(
            req.routing_table.as_ref(),
            req.matching_symbol_field.as_deref(),
            &all_dates,
            &canon_symbols,
            cutoff_date,
        )?
    } else {
        None
    };

    let intraday_index: Option<IntradayMatchIndex> =
        if let (Some(mode), Some((primary_ts, trades_ts))) =
            (intraday_mode, req.intraday_sources.as_ref())
        {
            let eff_cutoff_date: Date = match cutoff_date {
                Some(c) => naive_date_to_temporal(c)?,
                None => {
                    let last = all_dates
                        .last()
                        .copied()
                        .ok_or_else(|| invalid_arg("run_pseudo_prod has no trading sessions"))?;
                    Date::try_from(last).map_err(|_| {
                        invalid_arg("run_pseudo_prod last trading date out of range")
                    })?
                }
            };
            let mut target_sym_set: HashSet<String> = canon_symbols.iter().cloned().collect();
            if let Some(ref rpanel) = routing_panel {
                for sym in rpanel.iter().flatten() {
                    target_sym_set.insert(sym.clone());
                }
            }
            let idx = load_intraday_match_index(
                mode,
                primary_ts,
                trades_ts.as_ref(),
                eff_cutoff_date,
                Some(&target_sym_set),
                None,
            )?;
            Some(idx)
        } else {
            None
        };

    let mut intraday_attr: Option<IntradayExecutionAttribution> =
        intraday_index
            .as_ref()
            .map(|_| IntradayExecutionAttribution {
                fill_rate: 1.0,
                unfilled_ratio: 0.0,
                ..Default::default()
            });

    let pipe_opt = req.optimizer.as_ref();
    let opt_allows_short = pipe_opt.is_some_and(|o| {
        matches!(
            o.spec.mode,
            ResearchOptMode::MarketNeutral | ResearchOptMode::Signed
        )
    });
    let drift_band_opt = pipe_opt.and_then(|o| o.spec.drift_band);
    let max_hold_days_opt = pipe_opt.and_then(|o| o.spec.max_hold_days);
    let opt_disq_policy = pipe_opt
        .map(|o| o.spec.disqualified_policy)
        .unwrap_or(DisqualifiedPolicy::ForceExit);
    let use_drift_trigger =
        drift_band_opt.is_some_and(|db| db > 0.0) || max_hold_days_opt.is_some();
    let cache_eligible = pipe_opt.is_none_or(|opt| {
        opt.spec.rebalance_every <= 1
            && opt.spec.turnover_l1 == 0.0
            && opt.spec.turnover_l2 == 0.0
            && opt.spec.max_turnover_1way.is_none()
            && opt.spec.disqualified_policy != DisqualifiedPolicy::Hold
            && opt.spec.ramp_daily_deploy >= 1.0
            && opt.spec.drift_band.is_none()
            && opt.spec.max_hold_days.is_none()
    });
    let eff_opt_for_hoist: Option<PipelineBookConfig> = match pipe_opt {
        Some(opt_spec)
            if opt_spec.spec.rebalance_every > 1 && opt_spec.spec.rebalance_anchor.is_none() =>
        {
            let anchor_idx = win_start_idx.saturating_sub(extra_lag);
            let anchor_date = all_dates.get(anchor_idx).ok_or_else(|| {
                LabError::Internal("run_pseudo_prod failed resolving cadence anchor date".into())
            })?;
            let mut cloned = opt_spec.clone();
            cloned.spec.rebalance_anchor = Some(format_trading_ymd(*anchor_date));
            Some(cloned)
        }
        other => other.cloned(),
    };

    let win_start_iso = all_dates
        .get(win_start_idx)
        .map(|d| format_trading_ymd(*d))
        .unwrap_or_default();
    let win_end_iso = all_dates
        .get(win_end_idx)
        .map(|d| format_trading_ymd(*d))
        .unwrap_or_default();
    let cache_key: Option<PseudoProdCacheKey> = if cache_eligible
        && let Some(ref cc) = req.cache_context
        && let Some(ref fp) = cc.signal_opt_fp
    {
        Some(PseudoProdCacheKey {
            lab_instance_id: cc.lab_instance_id,
            mem_table_gen: cc.mem_table_gen,
            cutoff_micros,
            data_range: cc.data_range,
            default_mask: cc.default_mask.clone(),
            univ_digest: cc.univ_digest.clone(),
            signal_opt_fp: fp.clone(),
            fit_win_iso,
            win_start_iso,
            win_end_iso,
            extra_lag,
            refit_mode: req.refit_mode.as_str().to_string(),
        })
    } else {
        None
    };

    let cached_targets: Option<Arc<PseudoProdTargetCacheEntry>> = cache_key
        .as_ref()
        .and_then(pseudo_prod_cache_get)
        .filter(|e| e.symbols == canon_symbols);

    let hoisted_ctx: Option<HoistedLiveContext> = if cached_targets.is_none() {
        Some(build_hoisted_live_context_pure(
            lab,
            spec,
            &req.external_factors,
            eff_opt_for_hoist,
            None,
            req.default_mask.as_deref(),
            req.max_threads,
        )?)
    } else {
        None
    };

    let sym_to_idx: HashMap<&str, usize> = canon_symbols
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let ctx_to_canon: Vec<Option<usize>> = hoisted_ctx
        .as_ref()
        .map(|ctx| {
            ctx.codes
                .iter()
                .map(|c| sym_to_idx.get(c.as_str()).copied())
                .collect()
        })
        .unwrap_or_default();
    let ctx_date_to_idx: HashMap<TradingDate, usize> = hoisted_ctx
        .as_ref()
        .map(|ctx| {
            ctx.dates
                .iter()
                .copied()
                .enumerate()
                .map(|(i, d)| (d, i))
                .collect()
        })
        .unwrap_or_default();

    let def_fee = default_fee_for_schedule(exec_spec.fee_schedule.as_deref());
    let base_cost = MatrixCostDecl {
        buy_fee: exec_spec.buy_fee.or(exec_spec.fee).unwrap_or(def_fee),
        sell_fee: exec_spec.sell_fee.or(exec_spec.fee).unwrap_or(def_fee),
        buy_slippage: exec_spec.buy_slippage.or(exec_spec.slippage).unwrap_or(0.0),
        sell_slippage: exec_spec
            .sell_slippage
            .or(exec_spec.slippage)
            .unwrap_or(0.0),
    };
    let daily_costs = resolve_daily_costs(&all_dates, &base_cost, fee_schedule_val);

    let eff_lot_size: Option<usize> = exec_spec.lot_size.filter(|&l| l > 0).map(|l| l as usize);
    let n_window_days = win_end_idx - win_start_idx + 1;

    let mut out_dates: Vec<String> = Vec::with_capacity(n_window_days);
    let mut out_nav: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_daily_returns: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_cash: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_cash_ratio: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_turnover_1way: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_turnover_2way: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_realized_weights: Vec<f64> = Vec::with_capacity(n_window_days * n_syms);
    let mut out_target_weights: Vec<f64> = Vec::with_capacity(n_window_days * n_syms);
    let mut out_signals: Vec<f64> = Vec::with_capacity(n_window_days * n_syms);
    let mut out_solver_statuses: Vec<String> = Vec::with_capacity(n_window_days);
    let mut cache_day_caps: Vec<Option<Vec<f64>>> =
        if cached_targets.is_none() && cache_key.is_some() {
            Vec::with_capacity(n_window_days)
        } else {
            Vec::new()
        };

    let mut shares = vec![0.0_f64; n_syms];
    let mut held_contract: Vec<Option<String>> = vec![None; n_syms];
    let mut cash = req.initial_cash;
    let mut prev_nav = req.initial_cash;
    let mut bankrupt = false;
    let mut last_valid_close = vec![f64::NAN; n_syms];
    for t in 0..win_start_idx {
        if let Some(row) = close_mat.get(t * n_syms..(t + 1) * n_syms) {
            for (lvc, &p) in last_valid_close.iter_mut().zip(row.iter()) {
                if p.is_finite() && p > 0.0 {
                    *lvc = p;
                }
            }
        }
    }

    let ashare_limit_thresholds = |symbol: &str, ymd: i64| -> (f64, f64) {
        let code = symbol.split('.').next().unwrap_or(symbol);
        if code.starts_with("688")
            || code.starts_with("689")
            || ((code.starts_with("300") || code.starts_with("301")) && ymd >= 20_200_824)
        {
            (1.198, 0.802)
        } else if code.starts_with('8') || code.starts_with('4') || code.starts_with("920") {
            (1.298, 0.702)
        } else {
            (1.098, 0.902)
        }
    };

    let mut drift_has_rebalanced = false;
    let mut drift_days_since_rebalance: usize = 0;
    let mut drift_prev_eligible: Vec<bool> = vec![false; n_syms];
    for (day_step, t_exec) in (win_start_idx..=win_end_idx).enumerate() {
        let prev_idx = t_exec - 1;
        let as_of_idx = t_exec - 1 - extra_lag;
        let prev_off = prev_idx * n_syms;
        let exec_off = t_exec * n_syms;
        let as_of_date = all_dates
            .get(as_of_idx)
            .ok_or_else(|| LabError::Internal("run_pseudo_prod as_of_idx out of bounds".into()))?;
        let exec_date = all_dates
            .get(t_exec)
            .ok_or_else(|| LabError::Internal("run_pseudo_prod t_exec out of bounds".into()))?;
        let as_of_str = format_trading_ymd(*as_of_date);
        let exec_date_str = format_trading_ymd(*exec_date);
        let exec_ymd: i64 = exec_date_str.replace('-', "").parse::<i64>().unwrap_or(0);

        if use_drift_trigger && drift_has_rebalanced {
            drift_days_since_rebalance = drift_days_since_rebalance.saturating_add(1);
        }

        let mut pos_val_prev = 0.0_f64;
        let mut px_prev = vec![0.0_f64; n_syms];
        let prev_close_slice = close_mat.get(prev_off..prev_off + n_syms).ok_or_else(|| {
            LabError::Internal("run_pseudo_prod prev close row out of bounds".into())
        })?;
        for (i, (((&raw_c, lvc), px_dst), &sh)) in prev_close_slice
            .iter()
            .zip(last_valid_close.iter_mut())
            .zip(px_prev.iter_mut())
            .zip(shares.iter())
            .enumerate()
        {
            let p = if raw_c.is_finite() && raw_c > 0.0 {
                *lvc = raw_c;
                raw_c
            } else if lvc.is_finite() && *lvc > 0.0 {
                *lvc
            } else {
                0.0
            };
            *px_dst = p;
            if sh.abs() > 1e-12 && p > 0.0 {
                pos_val_prev += sh * p * mult_at(i);
            }
        }
        let tot_eq_prev = (cash + pos_val_prev).max(1e-12);
        let cur_w_canon: Vec<f64> = if use_drift_trigger {
            (0..n_syms)
                .map(|i| {
                    let sh = shares.get(i).copied().unwrap_or(0.0);
                    let p = px_prev.get(i).copied().unwrap_or(0.0);
                    if sh.abs() > 1e-12 && p > 0.0 {
                        (sh * p * mult_at(i)) / tot_eq_prev
                    } else {
                        0.0
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        let (day_signal, day_target_w, day_caps, day_status) = if let Some(ref cached) =
            cached_targets
        {
            let c_off = day_step * n_syms;
            let sig = cached
                .signals
                .get(c_off..c_off + n_syms)
                .map(|s| s.to_vec())
                .unwrap_or_else(|| vec![f64::NAN; n_syms]);
            let tw = cached
                .target_weights
                .get(c_off..c_off + n_syms)
                .map(|s| s.to_vec())
                .unwrap_or_else(|| vec![0.0; n_syms]);
            let caps = cached.day_caps.get(day_step).cloned().flatten();
            let st = cached
                .solver_statuses
                .get(day_step)
                .cloned()
                .unwrap_or_else(|| "signal_only".to_string());
            (sig, tw, caps, st)
        } else {
            let ctx = hoisted_ctx.as_ref().ok_or_else(|| {
                LabError::Internal("run_pseudo_prod missing hoisted live context".into())
            })?;
            let ctx_as_of_idx = ctx_date_to_idx
                .get(as_of_date)
                .copied()
                .unwrap_or(as_of_idx);
            let mut cur_w_raw = vec![0.0_f64; ctx.codes.len()];
            for (dst, &canon_opt) in cur_w_raw.iter_mut().zip(ctx_to_canon.iter()) {
                if let Some(ci) = canon_opt
                    && let (Some(&sh), Some(&p)) = (shares.get(ci), px_prev.get(ci))
                    && sh.abs() > 1e-12
                    && p > 0.0
                {
                    *dst = (sh * p * mult_at(ci)) / tot_eq_prev;
                }
            }
            let step = evaluate_live_step_from_hoisted(
                lab,
                ctx,
                ctx_as_of_idx,
                &as_of_str,
                fit_window_range,
                Some(&cur_w_raw),
                req.refit_mode,
                true,
            )?;
            let live = step.pred;

            let mut day_signal = vec![f64::NAN; n_syms];
            let mut day_target_w = vec![0.0_f64; n_syms];
            let mut day_caps: Option<Vec<f64>> = live
                .max_weight_caps
                .as_ref()
                .map(|_| vec![f64::INFINITY; n_syms]);
            let mut day_eligible = vec![false; n_syms];
            let mut day_eff_mask: Option<Vec<bool>> =
                step.eff_mask_row.as_ref().map(|_| vec![false; n_syms]);

            for (li, sym) in live.symbols.iter().enumerate() {
                if let Some(&ci) = sym_to_idx.get(sym.as_str()) {
                    if let (Some(dst), Some(&sv)) = (day_signal.get_mut(ci), live.signal.get(li)) {
                        *dst = sv;
                    }
                    if let Some(ref tw) = live.target_weights
                        && let (Some(dst), Some(&w)) = (day_target_w.get_mut(ci), tw.get(li))
                    {
                        *dst = if w.is_finite() { w } else { 0.0 };
                    }
                    if let (Some(src_caps), Some(dst_caps)) =
                        (live.max_weight_caps.as_ref(), day_caps.as_mut())
                        && let (Some(dst), Some(&cv)) = (dst_caps.get_mut(ci), src_caps.get(li))
                    {
                        *dst = cv;
                    }
                    if let Some(ref em) = step.eligible_mask
                        && let (Some(dst), Some(&ev)) = (day_eligible.get_mut(ci), em.get(li))
                    {
                        *dst = ev;
                    }
                    if let (Some(src_m), Some(dst_m)) =
                        (step.eff_mask_row.as_ref(), day_eff_mask.as_mut())
                        && let (Some(dst), Some(&mv)) = (dst_m.get_mut(ci), src_m.get(li))
                    {
                        *dst = mv;
                    }
                }
            }
            if live.target_weights.is_none() {
                let pos_sum: f64 = day_signal
                    .iter()
                    .filter(|v| v.is_finite() && **v > 0.0)
                    .sum();
                if pos_sum > 1e-12 {
                    for (&sig_v, tw_dst) in day_signal.iter().zip(day_target_w.iter_mut()) {
                        if sig_v.is_finite() && sig_v > 0.0 {
                            *tw_dst = sig_v / pos_sum;
                        }
                    }
                } else {
                    let n_fin = day_signal.iter().filter(|v| v.is_finite()).count();
                    if n_fin > 0 {
                        let w = 1.0 / (n_fin as f64);
                        for (&sig_v, tw_dst) in day_signal.iter().zip(day_target_w.iter_mut()) {
                            if sig_v.is_finite() {
                                *tw_dst = w;
                            }
                        }
                    }
                }
            }
            let day_status = live
                .solver_status
                .unwrap_or_else(|| "signal_only".to_string());
            let (day_target_w, day_status) = if use_drift_trigger
                && !matches!(
                    day_status.as_str(),
                    "warmup_cov"
                        | "no_eligible"
                        | "hold_off_cadence"
                        | "hard_exit_off_cadence"
                        | "skipped_no_signal"
                        | "skipped_empty"
                        | "empty"
                ) {
                let max_diff = day_target_w
                    .iter()
                    .zip(&cur_w_canon)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                let eligible_changed = drift_has_rebalanced && drift_prev_eligible != day_eligible;
                let drift_exceeded = drift_band_opt.is_some_and(|db| db > 0.0 && max_diff >= db);
                let hold_cap_hit =
                    max_hold_days_opt.is_some_and(|mhd| drift_days_since_rebalance >= mhd);
                let should_rebalance =
                    !drift_has_rebalanced || eligible_changed || drift_exceeded || hold_cap_hit;
                if should_rebalance {
                    drift_has_rebalanced = true;
                    drift_days_since_rebalance = 0;
                    drift_prev_eligible = day_eligible;
                    (day_target_w, day_status)
                } else {
                    let mut hold_w = cur_w_canon;
                    let mut hard_exit = false;
                    for (i, w) in hold_w.iter_mut().enumerate() {
                        if w.abs() <= 1e-12 {
                            continue;
                        }
                        let cap_zero = day_caps
                            .as_ref()
                            .and_then(|c| c.get(i).copied())
                            .is_some_and(|c| c <= 1e-12);
                        let mask_ok = day_eff_mask
                            .as_ref()
                            .is_none_or(|m| m.get(i).copied().unwrap_or(false));
                        let force_exit_mask =
                            !mask_ok && opt_disq_policy == DisqualifiedPolicy::ForceExit;
                        if cap_zero || force_exit_mask {
                            *w = 0.0;
                            hard_exit = true;
                        }
                    }
                    let hold_status = if hard_exit {
                        "hard_exit_off_cadence".to_string()
                    } else {
                        "hold_off_cadence".to_string()
                    };
                    (hold_w, hold_status)
                }
            } else {
                (day_target_w, day_status)
            };
            if cache_key.is_some() {
                cache_day_caps.push(day_caps.clone());
            }
            (day_signal, day_target_w, day_caps, day_status)
        };

        let day_routing: Option<&[Option<String>]> = routing_panel
            .as_ref()
            .and_then(|rp| rp.get(exec_off..exec_off + n_syms));
        let has_contract_roll = day_routing.is_some_and(|day_r| {
            shares.iter().enumerate().any(|(i, &sh)| {
                sh.abs() > 1e-12
                    && held_contract.get(i).and_then(|h| h.as_deref())
                        != day_r.get(i).and_then(|r| r.as_deref())
            })
        });

        let day_allow_short = opt_allows_short
            || day_target_w.iter().any(|&w| w < -1e-12)
            || shares.iter().any(|&s| s < -1e-12);

        let skip_settlement = bankrupt
            || (!has_contract_roll
                && matches!(day_status.as_str(), "hold_off_cadence" | "no_eligible"));
        let traded_notional: f64 = if skip_settlement {
            0.0
        } else {
            let exec_px_slice = exec_mat.get(exec_off..exec_off + n_syms).ok_or_else(|| {
                LabError::Internal("run_pseudo_prod exec row out of bounds".into())
            })?;
            let vol_row_opt = opt_panels
                .vol
                .as_ref()
                .and_then(|vm| vm.get(exec_off..exec_off + n_syms));
            let adv_row_opt = opt_panels
                .adv
                .as_ref()
                .and_then(|am| am.get(exec_off..exec_off + n_syms));
            let trad_row_opt = opt_panels
                .trad
                .as_ref()
                .and_then(|tm| tm.get(exec_off..exec_off + n_syms));
            let susp_row_opt = opt_panels
                .susp
                .as_ref()
                .and_then(|sm| sm.get(exec_off..exec_off + n_syms));
            let up_row_opt = opt_panels
                .up_limit
                .as_ref()
                .and_then(|um| um.get(exec_off..exec_off + n_syms));
            let dn_row_opt = opt_panels
                .down_limit
                .as_ref()
                .and_then(|dm| dm.get(exec_off..exec_off + n_syms));
            let low_row_opt = opt_panels
                .low
                .as_ref()
                .and_then(|lm| lm.get(exec_off..exec_off + n_syms));
            let high_row_opt = opt_panels
                .high
                .as_ref()
                .and_then(|hm| hm.get(exec_off..exec_off + n_syms));

            let mut can_buy = vec![false; n_syms];
            let mut can_sell = vec![false; n_syms];
            let mut exec_pos_val = 0.0_f64;
            for i in 0..n_syms {
                let px = exec_px_slice.get(i).copied().unwrap_or(f64::NAN);
                let px_ok = px.is_finite() && px > 0.0;
                let (cb, cs) = if !px_ok {
                    (false, false)
                } else if !exec_spec.tradable {
                    (true, true)
                } else {
                    let vol_ok = vol_row_opt
                        .and_then(|vr| vr.get(i).copied())
                        .is_none_or(|v| v.is_finite() && v > 0.0);
                    let trad_ok = trad_row_opt
                        .and_then(|tr| tr.get(i).copied())
                        .is_none_or(|v| !v.is_finite() || v != 0.0);
                    let susp_ok = susp_row_opt
                        .and_then(|sr| sr.get(i).copied())
                        .is_none_or(|v| !v.is_finite() || v == 0.0);
                    let base_ok = vol_ok && trad_ok && susp_ok;
                    if !base_ok {
                        (false, false)
                    } else if eff_limit_rule == LimitRule::None {
                        (true, true)
                    } else {
                        let col_up = up_row_opt
                            .and_then(|ur| ur.get(i).copied())
                            .is_some_and(|u| u.is_finite() && u > 0.0 && px >= u - 1e-6);
                        let col_dn = dn_row_opt
                            .and_then(|dr| dr.get(i).copied())
                            .is_some_and(|d| d.is_finite() && d > 0.0 && px <= d + 1e-6);
                        let (pit_up, pit_dn) = if !col_up && !col_dn {
                            let pc = px_prev.get(i).copied().unwrap_or(0.0);
                            if pc.is_finite() && pc > 0.0 {
                                let thresholds = match eff_limit_rule {
                                    LimitRule::CnCbPit => {
                                        if exec_ymd >= 20_220_801 {
                                            Some((1.198, 0.802))
                                        } else {
                                            None
                                        }
                                    }
                                    LimitRule::CnAsharePit => {
                                        let sym =
                                            canon_symbols.get(i).map(String::as_str).unwrap_or("");
                                        Some(ashare_limit_thresholds(sym, exec_ymd))
                                    }
                                    _ => None,
                                };
                                if let Some((up_th, dn_th)) = thresholds {
                                    let is_up = if exec_field == "vwap" {
                                        low_row_opt
                                            .and_then(|lr| lr.get(i).copied())
                                            .filter(|v| v.is_finite() && *v > 0.0)
                                            .unwrap_or(px)
                                            >= pc * up_th
                                    } else {
                                        px >= pc * up_th
                                    };
                                    let is_dn = if exec_field == "vwap" {
                                        high_row_opt
                                            .and_then(|hr| hr.get(i).copied())
                                            .filter(|v| v.is_finite() && *v > 0.0)
                                            .unwrap_or(px)
                                            <= pc * dn_th
                                    } else {
                                        px <= pc * dn_th
                                    };
                                    (is_up, is_dn)
                                } else {
                                    (false, false)
                                }
                            } else {
                                (false, false)
                            }
                        } else {
                            (false, false)
                        };
                        (!(col_up || pit_up), !(col_dn || pit_dn))
                    }
                };
                if let Some(slot) = can_buy.get_mut(i) {
                    *slot = cb;
                }
                if let Some(slot) = can_sell.get_mut(i) {
                    *slot = cs;
                }
                let lvc = last_valid_close.get(i).copied().unwrap_or(f64::NAN);
                let mark_px = if px_ok {
                    px
                } else if lvc.is_finite() && lvc > 0.0 {
                    lvc
                } else {
                    0.0
                };
                let sh = shares.get(i).copied().unwrap_or(0.0);
                if sh.abs() > 1e-12 && mark_px > 0.0 {
                    exec_pos_val += sh * mark_px * mult_at(i);
                }
            }
            let exec_eq_raw = cash + exec_pos_val;
            if day_allow_short && exec_eq_raw <= 0.0 {
                bankrupt = true;
                shares.fill(0.0);
                held_contract.fill(None);
                cash = 0.0;
                0.0
            } else {
                let exec_eq = exec_eq_raw.max(1e-12);

                let mut target_vals = vec![0.0_f64; n_syms];
                for (i, (((&px, &sh), &day_tw), tv_dst)) in exec_px_slice
                    .iter()
                    .zip(shares.iter())
                    .zip(day_target_w.iter())
                    .zip(target_vals.iter_mut())
                    .enumerate()
                {
                    let cur_val = if px.is_finite() && px > 0.0 {
                        sh * px * mult_at(i)
                    } else {
                        0.0
                    };
                    let cur_w = cur_val / exec_eq;
                    let tgt_w = if day_allow_short {
                        day_tw
                    } else {
                        day_tw.max(0.0)
                    };
                    if exec_spec.min_trade_delta > 0.0
                        && tgt_w.abs() > 1e-12
                        && (tgt_w - cur_w).abs() < exec_spec.min_trade_delta
                    {
                        *tv_dst = cur_val;
                    } else {
                        *tv_dst = tgt_w * exec_eq;
                    }
                }

                let max_vals: Option<Vec<f64>> = day_caps.as_ref().map(|caps| {
                    caps.iter()
                        .map(|&c| {
                            if c.is_finite() {
                                (c.max(0.0)) * exec_eq
                            } else {
                                f64::INFINITY
                            }
                        })
                        .collect()
                });

                let cost_t = daily_costs
                    .as_ref()
                    .and_then(|dc| dc.get(t_exec))
                    .copied()
                    .unwrap_or(base_cost);
                let buy_rate = cost_t.buy_fee + cost_t.buy_slippage;
                let sell_rate = cost_t.sell_fee + cost_t.sell_slippage;
                let exec_civil = Date::try_from(*exec_date)
                    .map_err(|_| invalid_arg("run_pseudo_prod exec_date out of range"))?;
                let split = resolve_commission_and_extra_rates(
                    exec_civil,
                    &base_cost,
                    fee_schedule_val,
                    None,
                    None,
                );
                let fee_split = PpFeeSplit {
                    buy_comm: split.buy_commission_rate,
                    sell_comm: split.sell_commission_rate,
                    buy_extra: split.buy_extra_rate,
                    sell_extra: split.sell_extra_rate,
                    min_commission: exec_spec.min_commission,
                    slippage_model,
                };

                let unit_px: Vec<f64> = exec_px_slice
                    .iter()
                    .enumerate()
                    .map(|(i, &px)| px * mult_at(i))
                    .collect();

                if let Some(ref idx) = intraday_index {
                    let buy_stat_extra =
                        (split.buy_extra_rate - base_cost.buy_slippage.max(0.0)).max(0.0);
                    let sell_stat_extra =
                        (split.sell_extra_rate - base_cost.sell_slippage.max(0.0)).max(0.0);
                    let day_res = execute_intraday_rebalance_step_with_options(
                        idx,
                        IntradayDayExecutionRequest {
                            exec_date: exec_civil,
                            symbols: &canon_symbols,
                            shares: &mut shares,
                            cash,
                            target_vals: &target_vals,
                            fallback_exec_px: exec_px_slice,
                            can_buy: &can_buy,
                            can_sell: &can_sell,
                            buy_fee_rate: cost_t.buy_fee,
                            sell_fee_rate: cost_t.sell_fee,
                            lot_size: eff_lot_size.map(|l| l as f64),
                            lot_rounding: lot_rounding_policy,
                            sell_before_buy: req.sell_before_buy,
                            max_vals: max_vals.as_deref(),
                            exec_field,
                        },
                        IntradayStepOptions {
                            allow_short: day_allow_short,
                            contract_multipliers: mult_vec.as_deref(),
                            min_commission: exec_spec.min_commission,
                            buy_commission_rate: Some(split.buy_commission_rate),
                            sell_commission_rate: Some(split.sell_commission_rate),
                            buy_extra_rate: buy_stat_extra,
                            sell_extra_rate: sell_stat_extra,
                            routing_symbols: day_routing,
                            held_contract: day_routing.map(|_| held_contract.as_mut_slice()),
                        },
                    )?;
                    cash = day_res.new_cash;
                    if let Some(ref mut acc) = intraday_attr {
                        merge_attribution(acc, &day_res.attribution);
                    }
                    day_res.total_traded_notional
                } else if day_allow_short {
                    if let Some(lot) = eff_lot_size {
                        let (new_cash, traded) = settle_signed_lot_pp(
                            &mut shares,
                            &unit_px,
                            &target_vals,
                            &can_buy,
                            &can_sell,
                            cash,
                            fee_split,
                            lot,
                            adv_row_opt,
                            lot_rounding_policy,
                        );
                        cash = new_cash;
                        traded
                    } else {
                        let mut old_vals = vec![0.0_f64; n_syms];
                        for ((&upx, &sh), ov_dst) in
                            unit_px.iter().zip(shares.iter()).zip(old_vals.iter_mut())
                        {
                            if upx.is_finite() && upx > 0.0 && sh.abs() > 1e-12 {
                                *ov_dst = sh * upx;
                            }
                        }
                        let (new_cash, traded) = settle_signed_continuous_pp(
                            &mut shares,
                            &unit_px,
                            &old_vals,
                            &target_vals,
                            &can_buy,
                            &can_sell,
                            cash,
                            fee_split,
                            adv_row_opt,
                        );
                        cash = new_cash;
                        traded
                    }
                } else if let Some(lot) = eff_lot_size {
                    if exec_spec.min_commission > 0.0 {
                        let (new_cash, traded) = settle_long_only_lot_with_min_comm(
                            &mut shares,
                            &unit_px,
                            &target_vals,
                            &can_buy,
                            &can_sell,
                            cash,
                            fee_split,
                            lot,
                            adv_row_opt,
                            lot_rounding_policy,
                            max_vals.as_deref(),
                            req.sell_before_buy,
                        );
                        cash = new_cash;
                        traded
                    } else if req.sell_before_buy {
                        let settled = settle_lot_rebalance_step(
                            &mut shares,
                            &unit_px,
                            &target_vals,
                            &can_buy,
                            &can_sell,
                            cash,
                            buy_rate,
                            sell_rate,
                            lot,
                            adv_row_opt,
                            slippage_model,
                            lot_rounding_policy,
                            max_vals.as_deref(),
                        );
                        cash = settled.new_cash;
                        settled.total_traded
                    } else {
                        let no_flags = vec![false; n_syms];
                        let buy_phase = settle_lot_rebalance_step(
                            &mut shares,
                            &unit_px,
                            &target_vals,
                            &can_buy,
                            &no_flags,
                            cash,
                            buy_rate,
                            sell_rate,
                            lot,
                            adv_row_opt,
                            slippage_model,
                            lot_rounding_policy,
                            max_vals.as_deref(),
                        );
                        let sell_phase = settle_lot_rebalance_step(
                            &mut shares,
                            &unit_px,
                            &target_vals,
                            &no_flags,
                            &can_sell,
                            buy_phase.new_cash,
                            buy_rate,
                            sell_rate,
                            lot,
                            adv_row_opt,
                            slippage_model,
                            lot_rounding_policy,
                            max_vals.as_deref(),
                        );
                        cash = sell_phase.new_cash;
                        buy_phase.total_traded + sell_phase.total_traded
                    }
                } else {
                    let mut old_vals = vec![0.0_f64; n_syms];
                    for ((&upx, &sh), ov_dst) in
                        unit_px.iter().zip(shares.iter()).zip(old_vals.iter_mut())
                    {
                        if upx.is_finite() && upx > 0.0 && sh > 1e-12 {
                            *ov_dst = sh * upx;
                        }
                    }
                    if exec_spec.min_commission > 0.0 {
                        let (new_cash, traded) = settle_long_only_continuous_with_min_comm(
                            &mut shares,
                            &unit_px,
                            &old_vals,
                            &target_vals,
                            &can_buy,
                            &can_sell,
                            cash,
                            fee_split,
                            adv_row_opt,
                            req.sell_before_buy,
                        );
                        cash = new_cash;
                        traded
                    } else {
                        let (new_vals, new_cash, total_traded) = if req.sell_before_buy {
                            let settled = settle_continuous_rebalance(
                                &old_vals,
                                &target_vals,
                                &can_buy,
                                &can_sell,
                                cash,
                                buy_rate,
                                sell_rate,
                                adv_row_opt,
                                slippage_model,
                            );
                            (settled.new_vals, settled.new_cash, settled.total_traded)
                        } else {
                            settle_continuous_buy_then_sell(
                                &old_vals,
                                &target_vals,
                                &can_buy,
                                &can_sell,
                                cash,
                                buy_rate,
                                sell_rate,
                                adv_row_opt,
                                slippage_model,
                            )
                        };
                        for ((&upx, &nv), sh_dst) in
                            unit_px.iter().zip(new_vals.iter()).zip(shares.iter_mut())
                        {
                            if upx.is_finite() && upx > 0.0 {
                                *sh_dst = (nv / upx).max(0.0);
                            }
                        }
                        cash = new_cash;
                        total_traded
                    }
                }
            }
        };

        let tv_2way = if prev_nav > 1e-12 {
            traded_notional / prev_nav
        } else {
            0.0
        };
        let tv_1way = 0.5 * tv_2way;

        let close_t_slice = close_mat
            .get(exec_off..exec_off + n_syms)
            .ok_or_else(|| LabError::Internal("run_pseudo_prod close row out of bounds".into()))?;
        let mut eod_pos_val = 0.0_f64;
        let mut mtm_px = vec![0.0_f64; n_syms];
        for (i, (((&c, lvc), mtm_dst), &sh)) in close_t_slice
            .iter()
            .zip(last_valid_close.iter_mut())
            .zip(mtm_px.iter_mut())
            .zip(shares.iter())
            .enumerate()
        {
            let p = if c.is_finite() && c > 0.0 {
                *lvc = c;
                c
            } else if lvc.is_finite() && *lvc > 0.0 {
                *lvc
            } else {
                0.0
            };
            *mtm_dst = p;
            if sh.abs() > 1e-12 && p > 0.0 {
                eod_pos_val += sh * p * mult_at(i);
            }
        }
        let mut eod_nav = if bankrupt { 0.0 } else { cash + eod_pos_val };
        if !bankrupt && day_allow_short && eod_nav <= 0.0 {
            bankrupt = true;
            shares.fill(0.0);
            held_contract.fill(None);
            cash = 0.0;
            eod_nav = 0.0;
        }
        let daily_ret = if bankrupt {
            if prev_nav > 1e-12 { -1.0 } else { 0.0 }
        } else if prev_nav > 1e-12 {
            eod_nav / prev_nav - 1.0
        } else {
            0.0
        };
        let cash_ratio_t = if bankrupt {
            0.0
        } else if eod_nav.abs() > 1e-12 {
            cash / eod_nav
        } else {
            1.0
        };

        out_dates.push(exec_date_str);
        out_nav.push(eod_nav);
        out_daily_returns.push(daily_ret);
        out_cash.push(cash);
        out_cash_ratio.push(cash_ratio_t);
        out_turnover_1way.push(tv_1way);
        out_turnover_2way.push(tv_2way);
        for (i, (&sh, &p)) in shares.iter().zip(mtm_px.iter()).enumerate() {
            let rw = if !bankrupt && eod_nav.abs() > 1e-12 && sh.abs() > 1e-12 && p > 0.0 {
                (sh * p * mult_at(i)) / eod_nav
            } else {
                0.0
            };
            out_realized_weights.push(rw);
        }
        out_target_weights.extend_from_slice(&day_target_w);
        out_signals.extend_from_slice(&day_signal);
        out_solver_statuses.push(day_status);

        prev_nav = eod_nav;
    }

    if cached_targets.is_none()
        && let Some(key) = cache_key
    {
        pseudo_prod_cache_put(
            key,
            Arc::new(PseudoProdTargetCacheEntry {
                symbols: canon_symbols.clone(),
                signals: out_signals.clone(),
                target_weights: out_target_weights.clone(),
                solver_statuses: out_solver_statuses.clone(),
                day_caps: cache_day_caps,
            }),
        );
    }

    let n_days = out_dates.len();
    let bt_sum = summarize_backtest_series(
        req.initial_cash,
        0,
        &out_daily_returns,
        &out_nav,
        &out_turnover_2way,
        true,
    );
    let avg_daily_turnover_1way = if n_days > 0 {
        out_turnover_1way.iter().sum::<f64>() / (n_days as f64)
    } else {
        0.0
    };
    let avg_cash_ratio = if n_days > 0 {
        out_cash_ratio.iter().sum::<f64>() / (n_days as f64)
    } else {
        0.0
    };
    let final_nav = out_nav.last().copied().unwrap_or(req.initial_cash);

    Ok(PseudoProdOutcome {
        dates: out_dates,
        symbols: canon_symbols,
        matching: req.matching.clone(),
        initial_cash: req.initial_cash,
        nav: out_nav,
        daily_returns: out_daily_returns,
        cash: out_cash,
        cash_ratio: out_cash_ratio,
        turnover_1way: out_turnover_1way,
        realized_weights: out_realized_weights,
        target_weights: out_target_weights,
        signals: out_signals,
        solver_statuses: out_solver_statuses,
        summary_data: PseudoProdSummaryData {
            total_return: bt_sum.total_return,
            ann_return: bt_sum.ann_return,
            ann_vol: bt_sum.ann_vol,
            sharpe: bt_sum.sharpe,
            max_drawdown: bt_sum.max_drawdown,
            avg_daily_turnover_1way,
            final_nav,
            avg_cash_ratio,
            n_days,
            intraday_attribution: intraday_attr,
        },
    })
}

// ---------------------------------------------------------------------------
// 7. Public Pure-Rust `PipelineRunner` Orchestrator (Zero PyO3)
// ---------------------------------------------------------------------------

/// Typed model output produced by `PipelineRunner::run`.
#[derive(Debug)]
pub enum PipelineModelOutput {
    Linear(Box<StratLinearResearch>),
    Lgbm(Box<StratLgbmResearch>),
    OnlineExpert(Box<OnlineExpertResearchResult>),
}

impl PipelineModelOutput {
    /// Convert any model output into a lagged (`lag_sessions == 1`) `FactorValueRecord`
    /// carrying strictly OOS inference scores (`include_fitted = false`).
    pub fn to_factor_record(&self, name: Option<&str>) -> Result<FactorValueRecord, LabError> {
        match self {
            Self::Linear(r) => r.to_factor_record(name, false),
            Self::Lgbm(r) => r.to_factor_record(name, false),
            Self::OnlineExpert(r) => r.to_factor_record(name),
        }
    }

    /// Extract a `ResearchSignalInput` matching `alfars-py::conversions::extract_signal_matrix`.
    pub fn to_research_signal_input(
        &self,
        lab: &AlfarsLab,
    ) -> Result<ResearchSignalInput, LabError> {
        match self {
            Self::Linear(linear) => {
                let s = &linear.baseline().signal;
                let vals = linear.values().to_vec();
                let miss = linear.missing();
                let mask: Vec<bool> = vals
                    .iter()
                    .zip(miss)
                    .map(|(v, m)| m.is_none() && v.is_finite())
                    .collect();
                let outside: Vec<bool> = miss
                    .iter()
                    .map(|m| matches!(m, Some(MissingReason::NotInUniverse)))
                    .collect();
                let symbols = resolve_symbols(lab, &s.instruments).unwrap_or_else(|_| {
                    s.instruments
                        .iter()
                        .map(|id| id.as_u64().to_string())
                        .collect()
                });
                Ok(ResearchSignalInput {
                    dates: s.rows.clone(),
                    instruments: s.instruments.clone(),
                    symbols,
                    values: vals,
                    valid_mask: mask,
                    outside_participation: Some(outside),
                    lag_sessions: linear.baseline().lag_sessions,
                })
            }
            Self::Lgbm(lgbm) => {
                let s = &lgbm.baseline().signal;
                let vals = lgbm.values().to_vec();
                let miss = lgbm.missing();
                let mask: Vec<bool> = vals
                    .iter()
                    .zip(miss)
                    .map(|(v, m)| m.is_none() && v.is_finite())
                    .collect();
                let outside: Vec<bool> = miss
                    .iter()
                    .map(|m| matches!(m, Some(MissingReason::NotInUniverse)))
                    .collect();
                let symbols = resolve_symbols(lab, &s.instruments).unwrap_or_else(|_| {
                    s.instruments
                        .iter()
                        .map(|id| id.as_u64().to_string())
                        .collect()
                });
                Ok(ResearchSignalInput {
                    dates: s.rows.clone(),
                    instruments: s.instruments.clone(),
                    symbols,
                    values: vals,
                    valid_mask: mask,
                    outside_participation: Some(outside),
                    lag_sessions: lgbm.baseline().lag_sessions,
                })
            }
            Self::OnlineExpert(oe) => {
                let rec = oe.to_factor_record(None)?;
                factor_record_to_research_signal_input(lab, &rec)
            }
        }
    }
}

fn factor_record_to_research_signal_input(
    lab: &AlfarsLab,
    factor: &FactorValueRecord,
) -> Result<ResearchSignalInput, LabError> {
    let panel = factor.panel();
    let mut vals = Vec::with_capacity(panel.values.len());
    let mut mask = Vec::with_capacity(panel.values.len());
    let mut outside = Vec::with_capacity(panel.values.len());
    for (v, m) in panel.values.iter().zip(&panel.missing) {
        outside.push(matches!(m, Some(MissingReason::NotInUniverse)));
        match (v, m) {
            (Some(x), None) if x.is_finite() => {
                vals.push(*x);
                mask.push(true);
            }
            _ => {
                vals.push(f64::NAN);
                mask.push(false);
            }
        }
    }
    let symbols = resolve_symbols(lab, factor.instruments()).unwrap_or_else(|_| {
        factor
            .instruments()
            .iter()
            .map(|id| id.as_u64().to_string())
            .collect()
    });
    Ok(ResearchSignalInput {
        dates: factor.dates().to_vec(),
        instruments: factor.instruments().to_vec(),
        symbols,
        values: vals,
        valid_mask: mask,
        outside_participation: Some(outside),
        lag_sessions: factor.lag_sessions(),
    })
}

/// Typed blended/final signal output produced by `PipelineRunner::run`.
#[derive(Debug)]
pub enum PipelineSignalOutput {
    Factor(Box<FactorValueRecord>),
    /// References a single model in `PipelineRunOutcome::models[idx]` without cloning.
    SingleModel(usize),
    Preview(Box<StratPreview>),
}

impl PipelineSignalOutput {
    /// Convert the signal stage into a lagged (`lag_sessions == 1`) `FactorValueRecord`.
    pub fn to_factor_record(
        &self,
        models: &[(String, PipelineModelOutput)],
        name: Option<&str>,
    ) -> Result<FactorValueRecord, LabError> {
        match self {
            Self::Factor(r) => Ok((**r).clone()),
            Self::SingleModel(idx) => {
                let (m_name, m_out) = models
                    .get(*idx)
                    .ok_or_else(|| LabError::Internal("signal model index out of bounds".into()))?;
                m_out.to_factor_record(name.or(Some(m_name.as_str())))
            }
            Self::Preview(r) => r.to_factor_record(name),
        }
    }

    /// Extract a `ResearchSignalInput` matching `alfars-py::conversions::extract_signal_matrix`.
    pub fn to_research_signal_input(
        &self,
        lab: &AlfarsLab,
        models: &[(String, PipelineModelOutput)],
    ) -> Result<ResearchSignalInput, LabError> {
        match self {
            Self::Preview(preview) => {
                let s = &preview.signal;
                let mask: Vec<bool> = s.missing.iter().map(Option::is_none).collect();
                let outside: Vec<bool> = s
                    .missing
                    .iter()
                    .map(|m| matches!(m, Some(MissingReason::NotInUniverse)))
                    .collect();
                let symbols = resolve_symbols(lab, &s.instruments).unwrap_or_else(|_| {
                    s.instruments
                        .iter()
                        .map(|id| id.as_u64().to_string())
                        .collect()
                });
                Ok(ResearchSignalInput {
                    dates: s.rows.clone(),
                    instruments: s.instruments.clone(),
                    symbols,
                    values: s.values.clone(),
                    valid_mask: mask,
                    outside_participation: Some(outside),
                    lag_sessions: preview.lag_sessions,
                })
            }
            Self::SingleModel(idx) => {
                let (_, m_out) = models
                    .get(*idx)
                    .ok_or_else(|| LabError::Internal("signal model index out of bounds".into()))?;
                m_out.to_research_signal_input(lab)
            }
            Self::Factor(factor) => factor_record_to_research_signal_input(lab, factor),
        }
    }

    /// Extract a canonical `RawMatrix` for truncation comparison and parity diagnostics.
    pub fn to_raw_matrix(
        &self,
        lab: &AlfarsLab,
        models: &[(String, PipelineModelOutput)],
    ) -> Result<RawMatrix, LabError> {
        let sig = self.to_research_signal_input(lab, models)?;
        let dates: Vec<String> = sig.dates.iter().map(|d| format_trading_ymd(*d)).collect();
        Ok(RawMatrix {
            dates,
            symbols: sig.symbols,
            values: sig.values,
        })
    }
}

/// Execution options for `PipelineRunner::run`.
#[derive(Clone, Default)]
pub struct PipelineRunOptions {
    pub fit_window: Option<(NaiveDate, NaiveDate)>,
    pub inference_window: Option<(NaiveDate, NaiveDate)>,
    pub optimizer: Option<PipelineBookConfig>,
    pub external_factors: BTreeMap<String, ExternalFactorPanel>,
    pub default_mask: Option<String>,
    pub max_threads: Option<usize>,
    pub run_backtest: bool,
    pub closed_loop_backtest: bool,
    pub precomputed_factors: Option<HashMap<(Option<String>, String), FactorValueRecord>>,
    pub strategy_name_override: Option<String>,
    pub record_trial_ledger: bool,
    pub fingerprint_override: Option<String>,
}

/// Complete pure-Rust output of `PipelineRunner::run`.
#[derive(Debug)]
pub struct PipelineRunOutcome {
    pub factors: Vec<(String, FactorValueRecord)>,
    pub models: Vec<(String, PipelineModelOutput)>,
    pub signal: PipelineSignalOutput,
    pub signal_record: FactorValueRecord,
    pub opt: Option<ResearchOptResult>,
    pub backtest: Option<ExplicitWeightsReport>,
    pub funnel: Vec<FunnelRow>,
    pub fingerprint: String,
    pub elapsed_ms: f64,
}

/// Options for `PipelineRunner::predict_live`.
#[derive(Clone)]
pub struct PipelineLiveOptions {
    pub as_of: Option<NaiveDate>,
    pub fit_window: Option<(NaiveDate, NaiveDate)>,
    pub current_weights_by_symbol: Option<BTreeMap<String, f64>>,
    pub current_weights_canonical: Option<Vec<f64>>,
    pub optimizer: Option<PipelineBookConfig>,
    pub external_factors: BTreeMap<String, ExternalFactorPanel>,
    /// `None` => use `spec.mask` / `default_mask`; `Some(None)` => explicit clear;
    /// `Some(Some(m))` => explicit override.
    pub mask_override: Option<Option<String>>,
    pub default_mask: Option<String>,
    pub refit_mode: LiveRefitMode,
    pub unknown_initial_policy: UnknownInitialPolicy,
    pub max_threads: Option<usize>,
}

impl Default for PipelineLiveOptions {
    fn default() -> Self {
        Self {
            as_of: None,
            fit_window: None,
            current_weights_by_symbol: None,
            current_weights_canonical: None,
            optimizer: None,
            external_factors: BTreeMap::new(),
            mask_override: None,
            default_mask: None,
            refit_mode: LiveRefitMode::AnchoredCadence,
            unknown_initial_policy: UnknownInitialPolicy::Error,
            max_threads: None,
        }
    }
}

/// Options for `PipelineRunner::audit_truncation_table`.
#[derive(Clone, Default)]
pub struct TruncationTableAuditOptions {
    pub fit_window: Option<(NaiveDate, NaiveDate)>,
    pub inference_window: Option<(NaiveDate, NaiveDate)>,
    pub optimizer: Option<PipelineBookConfig>,
    pub external_factors: BTreeMap<String, ExternalFactorPanel>,
    pub default_mask: Option<String>,
    pub extra_universes: Vec<String>,
    pub max_threads: Option<usize>,
    pub physical_date_col: Option<String>,
    pub fingerprint_override: Option<String>,
}

/// Outcome of `PipelineRunner::audit_truncation_table`.
#[derive(Debug, Clone)]
pub struct TruncationAuditOutcome {
    pub report: TruncationAuditReport,
    pub per_key_max_diff: BTreeMap<String, f64>,
    pub first_violation: Option<TruncationViolation>,
}

/// Physically filter an in-memory `DataTable` to rows with `warmup_start <= date <= cutoff`.
pub fn filter_table_by_date_bounds(
    table: DataTable,
    date_col: &str,
    warmup_start: Option<NaiveDate>,
    cutoff: Option<NaiveDate>,
) -> DataTable {
    if table.is_empty() || (warmup_start.is_none() && cutoff.is_none()) {
        return table;
    }
    let Some(col) = table.column(date_col) else {
        return table;
    };
    let (days, valid) = col.to_date32();
    let lo = warmup_start.map(naive_date_to_epoch_days);
    let hi = cutoff.map(naive_date_to_epoch_days);
    let mut all_keep = true;
    let mut keep = Vec::with_capacity(days.len());
    for (&day, &is_valid) in days.iter().zip(valid.iter()) {
        let ok = is_valid != 0 && lo.is_none_or(|m| day >= m) && hi.is_none_or(|c| day <= c);
        if !ok {
            all_keep = false;
        }
        keep.push(ok);
    }
    if all_keep {
        table
    } else {
        table.filter_mask(&keep)
    }
}

fn resolve_backtest_window_pure(
    dates: &[TradingDate],
    window: Option<(NaiveDate, NaiveDate)>,
    research_cutoff: Timestamp,
) -> Result<Option<(usize, usize)>, LabError> {
    let Some((start_nd, end_nd)) = window else {
        return Ok(None);
    };
    let start_d = naive_date_to_temporal(start_nd)?;
    let end_d = naive_date_to_temporal(end_nd)?;
    if start_d > end_d {
        return Err(invalid_arg(format!(
            "window start ({}) must be <= end ({})",
            start_nd.format("%Y-%m-%d"),
            end_nd.format("%Y-%m-%d")
        )));
    }
    let end_micros = u64::from(end_d.days())
        .checked_mul(86_400_000_000)
        .ok_or_else(|| invalid_arg("window end date overflow"))?;
    if end_micros >= research_cutoff.micros() {
        return Err(LabError::Lookahead {
            detail: format!(
                "backtest window end {} exceeds research cutoff",
                end_nd.format("%Y-%m-%d")
            ),
        });
    }
    let i0 = dates.iter().position(|d| *d >= TradingDate::from(start_d));
    let i1 = dates.iter().rposition(|d| *d <= TradingDate::from(end_d));
    match (i0, i1) {
        (Some(a), Some(b)) if b > a => Ok(Some((a, b))),
        _ => Err(invalid_arg(format!(
            "backtest window ({}, {}) contains fewer than 2 trading dates",
            start_nd.format("%Y-%m-%d"),
            end_nd.format("%Y-%m-%d")
        ))),
    }
}

fn resolve_req_contract_multipliers_pure(
    lab: &mut AlfarsLab,
    spec: &Option<ContractMultiplierSpec>,
    dates: &[TradingDate],
    symbols: &[String],
    research_cutoff: Timestamp,
    max_bytes: u64,
    max_threads: Option<usize>,
) -> Result<Option<Vec<f64>>, LabError> {
    let Some(spec_ref) = spec.as_ref() else {
        return Ok(None);
    };
    let field_values: Option<Vec<f64>> = match spec_ref {
        ContractMultiplierSpec::Field(field_name) => {
            let (Some(first_d), Some(last_d)) = (dates.first(), dates.last()) else {
                return Ok(Some(Vec::new()));
            };
            if symbols.is_empty() {
                return Ok(Some(Vec::new()));
            }
            let first_civil = Date::try_from(*first_d)
                .map_err(|_| invalid_arg("contract_multiplier window start invalid"))?;
            let last_civil = Date::try_from(*last_d)
                .map_err(|_| invalid_arg("contract_multiplier window end invalid"))?;
            let window = DateRange::new(first_civil, last_civil)
                .ok_or_else(|| invalid_arg("contract_multiplier window invalid"))?;
            let panel = load_market_panel(
                lab,
                &MarketPanelRequest {
                    symbols: Some(symbols.to_vec()),
                    fields: vec![field_name.clone()],
                    window: Some(window),
                    research_cutoff: Some(research_cutoff),
                    adjusted: false,
                    max_task_allocation_bytes: max_bytes,
                    max_threads,
                },
            )?;
            let vals = panel
                .fields
                .into_iter()
                .next()
                .map(|(_, v)| v)
                .ok_or_else(|| {
                    invalid_arg(format!(
                        "contract_multiplier field {field_name:?} not found in panel"
                    ))
                })?;
            Some(vals)
        }
        _ => None,
    };
    resolve_contract_multipliers(spec, symbols, field_values.as_deref()).map_err(invalid_arg)
}

fn resolve_blend_weights_vec(
    blend: &BlendSpec,
    keys: &[String],
) -> Result<Option<Vec<f64>>, LabError> {
    match &blend.weights {
        None => Ok(None),
        Some(BlendWeights::Positional(v)) => Ok(Some(v.clone())),
        Some(BlendWeights::Named(w_map)) => {
            let missing_keys: Vec<&String> = keys
                .iter()
                .filter(|n| !w_map.contains_key(n.as_str()))
                .collect();
            let extra_keys: Vec<&String> = w_map.keys().filter(|k| !keys.contains(*k)).collect();
            if !missing_keys.is_empty() || !extra_keys.is_empty() {
                return Err(invalid_arg(format!(
                    "weights keys must match factor names (missing={missing_keys:?}, extra={extra_keys:?})"
                )));
            }
            Ok(Some(
                keys.iter().filter_map(|n| w_map.get(n).copied()).collect(),
            ))
        }
    }
}

fn funnel_row_from_report(stage: String, report: &ExplicitWeightsReport) -> FunnelRow {
    let fin = |v: f64| v.is_finite().then_some(v);
    let net_profit = report
        .nav
        .first()
        .zip(report.nav.last())
        .map(|(&first, &last)| last - first)
        .filter(|v| v.is_finite());
    FunnelRow {
        stage,
        sharpe: fin(report.summary.sharpe),
        ann_return: fin(report.summary.ann_return),
        max_drawdown: fin(report.summary.max_drawdown),
        turnover_1way: fin(report.summary.avg_daily_turnover * 0.5),
        net_profit,
    }
}

fn now_rfc3339_utc() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

/// Pure-Rust flagship pipeline orchestrator (`Universe -> Factor -> Model -> Blend -> Opt -> Backtest`,
/// close-of-day live inference, chronological pseudo-production replay, and physical table
/// truncation auditing — zero PyO3).
pub struct PipelineRunner;

impl PipelineRunner {
    /// Execute a declarative `PipelineSpec` end-to-end on `&mut AlfarsLab` without Python/PyO3.
    pub fn run(
        lab: &mut AlfarsLab,
        spec: &PipelineSpec,
        opts: &PipelineRunOptions,
    ) -> Result<PipelineRunOutcome, LabError> {
        let t0 = Instant::now();
        lab.ensure_open()?;

        // 1. Register pipeline universes if any.
        if !spec.universes.is_empty() {
            register_pipeline_universes(lab, &spec.universes)?;
        }

        // 2. Resolve effective mask.
        let eff_mask: Option<String> = spec
            .mask
            .clone()
            .filter(|s| !s.is_empty())
            .or_else(|| opts.default_mask.clone().filter(|s| !s.is_empty()));

        // 3. Evaluate factors (reusing optional precomputed cache and aligning external factors).
        let eff_factors = effective_pipeline_factors(&spec.factors);
        let mut raw_factors: HashMap<String, FactorValueRecord> =
            HashMap::with_capacity(eff_factors.len());
        let mut missing_exprs: Vec<(String, String)> = Vec::new();
        let mut external_keys: Vec<String> = Vec::new();

        for (k, expr) in &eff_factors {
            if opts.external_factors.contains_key(k) {
                external_keys.push(k.clone());
            } else if let Some(ref cache) = opts.precomputed_factors
                && let Some(rec) = cache.get(&(eff_mask.clone(), expr.clone()))
            {
                raw_factors.insert(k.clone(), rec.clone());
            } else {
                missing_exprs.push((k.clone(), expr.clone()));
            }
        }

        if !missing_exprs.is_empty() {
            let evaluated = eval_lagged_factors_batch(
                lab,
                &missing_exprs,
                eff_mask.as_deref(),
                opts.max_threads,
            )?;
            raw_factors.extend(evaluated);
        }

        if !external_keys.is_empty() {
            let cutoff_iso = lab.epoch_snapshot().and_then(|(ts, _)| {
                let last_micros = ts.micros().saturating_sub(1);
                chrono::DateTime::from_timestamp_micros(last_micros as i64)
                    .map(|dt| dt.date_naive().format("%Y-%m-%d").to_string())
            });
            let (target_dates, target_codes): (Vec<String>, Vec<String>) =
                if let Some(first_rec) = raw_factors.values().next() {
                    let ds: Vec<String> = first_rec
                        .dates()
                        .iter()
                        .map(|d| format_trading_ymd(*d))
                        .collect();
                    let cs: Vec<String> = resolve_symbols(lab, first_rec.instruments())
                        .unwrap_or_else(|_| {
                            first_rec
                                .instruments()
                                .iter()
                                .map(|id| id.as_u64().to_string())
                                .collect()
                        });
                    (ds, cs)
                } else {
                    let cap = lab.budget_max_bytes().unwrap_or(8_589_934_592);
                    let eff_threads = opts.max_threads.or_else(|| lab.budget_max_threads());
                    let raw_axis = eval_raw_factor_matrix_many(
                        lab,
                        &[("__ext_axis".to_string(), "close".to_string())],
                        "long",
                        None,
                        None,
                        "CN",
                        cap,
                        eff_threads,
                    )?;
                    let ds: Vec<String> = raw_axis
                        .dates
                        .iter()
                        .map(|d| format_trading_ymd(*d))
                        .collect();
                    (ds, raw_axis.codes)
                };
            let mask_mat = match eff_mask.as_deref() {
                Some(m) if !m.is_empty() => Some(eval_universe_mask_raw(lab, m)?),
                _ => None,
            };
            for k in &external_keys {
                if let Some(entry) = opts.external_factors.get(k) {
                    let (rec, _) = align_external_factor_matrix(
                        lab,
                        entry,
                        k,
                        &target_dates,
                        &target_codes,
                        mask_mat.as_ref(),
                        cutoff_iso.as_deref(),
                    )?;
                    raw_factors.insert(k.clone(), rec);
                }
            }
        }

        // Preserve declared `spec.factors` insertion order.
        let mut factors_ordered: Vec<(String, FactorValueRecord)> =
            Vec::with_capacity(spec.factors.len());
        let mut factors_lookup: HashMap<String, FactorValueRecord> =
            HashMap::with_capacity(spec.factors.len());
        for (k, _) in &spec.factors {
            if let Some(rec) = raw_factors.get(k) {
                factors_ordered.push((k.clone(), rec.clone()));
                factors_lookup.insert(k.clone(), rec.clone());
            }
        }

        let eff_bytes = lab.budget_max_bytes().unwrap_or(4_294_967_296);
        let cap_usize = lab
            .budget_max_bytes()
            .map(|b| b as usize)
            .unwrap_or(4 << 30);
        let eff_threads = opts.max_threads.or_else(|| lab.budget_max_threads());

        // 4. Evaluate models (if declared).
        let mut models_ordered: Vec<(String, PipelineModelOutput)> = Vec::new();
        if let Some(ref model_entries) = spec.models
            && !model_entries.is_empty()
        {
            let all_label_free = model_entries.iter().all(|(_, m)| match m {
                ModelSpec::Linear(ls) => ls.model == "equal_weight" || ls.weights.is_some(),
                ModelSpec::Lgbm(_) | ModelSpec::OnlineExpert(_) => false,
            });
            let eff_fit_win = match opts.fit_window {
                Some(fw) => Some(fw),
                None if all_label_free => opts.inference_window.map(|(inf_s, _)| {
                    let prior = inf_s.pred_opt().unwrap_or(inf_s);
                    (prior, prior)
                }),
                None => None,
            };
            let (Some(fw), Some(iw)) = (eff_fit_win, opts.inference_window) else {
                return Err(invalid_arg(
                    "Pipeline with models requires both fit_window= and inference_window=",
                ));
            };
            let fit_dr = naive_window_to_date_range(fw, "fit_window")?;
            let inf_dr = naive_window_to_date_range(iw, "inference_window")?;

            for (m_name, m_spec) in model_entries {
                let feat_names = resolve_canonical_model_features(m_spec.features(), &spec.factors);
                let mut missing = Vec::new();
                let mut feat_recs: Vec<FactorValueRecord> = Vec::with_capacity(feat_names.len());
                for f in &feat_names {
                    if let Some(rec) = factors_lookup.get(f) {
                        feat_recs.push(rec.clone());
                    } else {
                        missing.push(f.clone());
                    }
                }
                if !missing.is_empty() {
                    return Err(invalid_arg(format!(
                        "model {m_name:?} references unknown pipeline factor(s): {missing:?}"
                    )));
                }
                let feat_refs: Vec<&FactorValueRecord> = feat_recs.iter().collect();
                let m_mask: Option<String> = m_spec
                    .mask()
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .or_else(|| eff_mask.clone());

                let out = match m_spec {
                    ModelSpec::Linear(ls) => {
                        let parsed_model = LinearModelKind::parse(&ls.model)
                            .map_err(|e| invalid_arg(format!("{e}")))?;
                        let parsed_fit_mode = FitMode::parse(&ls.fit_mode)?;
                        let parsed_transform = FeatureTransformKind::parse(&ls.feature_transform)
                            .map_err(|e| invalid_arg(format!("{e}")))?;
                        let parsed_impute = ImputePolicy::parse(&ls.impute)
                            .map_err(|e| invalid_arg(format!("{e}")))?;
                        let cadence = usize::try_from(ls.cadence_days).map_err(|_| {
                            invalid_arg(format!(
                                "LinearSpec.cadence_days must be positive (got {})",
                                ls.cadence_days
                            ))
                        })?;
                        let fixed_weights: Option<Vec<f64>> = match &ls.weights {
                            Some(wmap) => {
                                let mut wv = Vec::with_capacity(feat_names.len());
                                for fnm in &feat_names {
                                    let w = wmap.get(fnm).copied().ok_or_else(|| {
                                        invalid_arg(format!(
                                            "LinearSpec.weights missing feature {fnm:?}"
                                        ))
                                    })?;
                                    wv.push(w);
                                }
                                Some(wv)
                            }
                            None => None,
                        };
                        let lin_opts = ResearchLinearOptions {
                            model: parsed_model,
                            label: ls.label.clone(),
                            mask_expr: m_mask,
                            fit_mode: parsed_fit_mode,
                            rolling_window_days: ls
                                .rolling_window_days
                                .map(|v| usize::try_from(v).unwrap_or(0)),
                            purge_gap: ls.purge_gap.map(|v| usize::try_from(v).unwrap_or(0)),
                            alpha: ls.alpha,
                            alphas: ls.alphas.clone(),
                            l1_ratio: ls.l1_ratio,
                            cv_folds: ls.cv_folds.max(2) as usize,
                            positive: ls.positive,
                            fit_intercept: ls.fit_intercept,
                            l1_normalize: ls.l1_normalize,
                            feature_transform: parsed_transform,
                            impute: parsed_impute,
                            post_zscore: ls.post_zscore,
                            max_threads: eff_threads,
                            feature_names: Some(feat_names),
                            fixed_weights,
                            min_feature_weight: ls.min_feature_weight,
                            max_feature_weight: ls.max_feature_weight,
                        };
                        let res = lab.research_linear(
                            &feat_refs, None, fit_dr, inf_dr, cadence, lin_opts, cap_usize,
                        )?;
                        PipelineModelOutput::Linear(Box::new(res))
                    }
                    ModelSpec::Lgbm(lg) => {
                        let parsed_fit_mode = FitMode::parse(&lg.fit_mode)?;
                        let parsed_transform = FeatureTransformKind::parse(&lg.feature_transform)
                            .map_err(|e| invalid_arg(format!("{e}")))?;
                        let cadence = usize::try_from(lg.cadence_days).map_err(|_| {
                            invalid_arg(format!(
                                "LgbmSpec.cadence_days must be positive (got {})",
                                lg.cadence_days
                            ))
                        })?;
                        let n_est = usize::try_from(lg.n_estimators).map_err(|_| {
                            invalid_arg(format!(
                                "LgbmSpec.n_estimators must be positive (got {})",
                                lg.n_estimators
                            ))
                        })?;
                        let (lgbm_params, monotone_constraints) = lgbm_spec_to_options_params(
                            lg,
                            &feat_names,
                            &format!("Pipeline models[{m_name:?}]"),
                        )?;
                        let lg_opts = ResearchLgbmOptions {
                            label: lg.label.clone(),
                            mask_expr: m_mask,
                            fit_mode: parsed_fit_mode,
                            rolling_window_days: lg
                                .rolling_window_days
                                .map(|v| usize::try_from(v).unwrap_or(0)),
                            purge_gap: lg.purge_gap.map(|v| usize::try_from(v).unwrap_or(0)),
                            lgbm_params,
                            feature_transform: parsed_transform,
                            post_zscore: lg.post_zscore,
                            include_model_text: lg.include_model_text,
                            max_threads: eff_threads,
                            feature_names: Some(feat_names),
                            monotone_constraints,
                        };
                        let res = lab.research_lgbm_with_options(
                            &feat_refs, None, fit_dr, inf_dr, cadence, n_est, lg_opts, cap_usize,
                        )?;
                        PipelineModelOutput::Lgbm(Box::new(res))
                    }
                    ModelSpec::OnlineExpert(oe) => {
                        validate_online_expert_spec(oe)?;
                        let parsed_method = parse_online_expert_method(&oe.method)?;
                        let parsed_loss = parse_online_loss_kind(&oe.loss)?;
                        let parsed_transform = FeatureTransformKind::parse(&oe.feature_transform)
                            .map_err(|e| invalid_arg(format!("{e}")))?;
                        let pg_opt: Option<usize> = match oe.purge_gap {
                            Some(pg) => Some(usize::try_from(pg).map_err(|_| {
                                invalid_arg(format!(
                                    "OnlineExpertSpec.purge_gap must be >= 1 (got {pg})"
                                ))
                            })?),
                            None => None,
                        };
                        let oe_opts = OnlineExpertResearchOptions {
                            method: parsed_method,
                            eta: oe.eta,
                            alpha_share: oe.alpha_share,
                            discount: oe.discount,
                            loss: parsed_loss,
                            purge_gap: pg_opt,
                            min_obs: oe.min_obs,
                            label: oe.label.clone(),
                            mask_expr: m_mask,
                            feature_transform: parsed_transform,
                            post_zscore: oe.post_zscore,
                            max_threads: eff_threads,
                            feature_names: Some(feat_names),
                        };
                        let res = lab.research_online(
                            &feat_refs,
                            None,
                            fit_dr,
                            Some(inf_dr),
                            oe_opts,
                            cap_usize,
                        )?;
                        PipelineModelOutput::OnlineExpert(Box::new(res))
                    }
                };
                models_ordered.push((m_name.clone(), out));
            }
        }

        // 5. Blend / signal stage.
        let signal: PipelineSignalOutput = if !models_ordered.is_empty() {
            if models_ordered.len() == 1 {
                let (m_name, m_out) = models_ordered
                    .first()
                    .ok_or_else(|| LabError::Internal("empty models list".into()))?;
                match m_out {
                    PipelineModelOutput::Linear(_) | PipelineModelOutput::Lgbm(_) => {
                        PipelineSignalOutput::SingleModel(0)
                    }
                    PipelineModelOutput::OnlineExpert(r) => {
                        PipelineSignalOutput::Factor(Box::new(r.to_factor_record(Some(m_name))?))
                    }
                }
            } else {
                let mut m_keys: Vec<String> = Vec::with_capacity(models_ordered.len());
                let mut m_recs: Vec<FactorValueRecord> = Vec::with_capacity(models_ordered.len());
                for (mk, mv) in &models_ordered {
                    m_keys.push(mk.clone());
                    m_recs.push(mv.to_factor_record(Some(mk))?);
                }
                let m_refs: Vec<&FactorValueRecord> = m_recs.iter().collect();
                let (method, weights, b_mask, policy) = if let Some(ref b) = spec.blend {
                    let pm =
                        PreviewMethod::parse(&b.method).map_err(|e| invalid_arg(format!("{e}")))?;
                    let mp = MissingPolicy::parse(&b.missing_policy)
                        .map_err(|e| invalid_arg(format!("{e}")))?;
                    let ws = resolve_blend_weights_vec(b, &m_keys)?;
                    let bm = b
                        .mask
                        .clone()
                        .filter(|s| !s.is_empty())
                        .or_else(|| eff_mask.clone());
                    (pm, ws, bm, mp)
                } else {
                    (
                        PreviewMethod::ZScoreAverage,
                        None,
                        eff_mask.clone(),
                        MissingPolicy::Renormalize,
                    )
                };
                let resolved_mask = if let Some(first_ref) = m_refs.first()
                    && b_mask.is_some()
                {
                    resolve_strat_mask(
                        lab,
                        first_ref,
                        b_mask.as_deref(),
                        None,
                        cap_usize as u64,
                        eff_threads,
                    )?
                } else {
                    None
                };
                let preview = lab.preview_strat_ext(
                    &m_refs,
                    method,
                    weights.as_deref(),
                    resolved_mask.as_deref(),
                    policy,
                    cap_usize,
                )?;
                PipelineSignalOutput::Preview(Box::new(preview))
            }
        } else if factors_ordered.is_empty() {
            let synth_key = eff_factors
                .first()
                .map(|(k, _)| k.as_str())
                .unwrap_or(SYNTHETIC_ZERO_ALPHA_KEY);
            let rec = raw_factors.get(synth_key).cloned().ok_or_else(|| {
                LabError::Internal("missing synthesized zero-alpha factor".into())
            })?;
            PipelineSignalOutput::Factor(Box::new(rec))
        } else if factors_ordered.len() == 1 {
            let (_, rec) = factors_ordered
                .first()
                .ok_or_else(|| LabError::Internal("empty factors list".into()))?;
            PipelineSignalOutput::Factor(Box::new(rec.clone()))
        } else {
            let f_keys: Vec<String> = factors_ordered.iter().map(|(k, _)| k.clone()).collect();
            let f_refs: Vec<&FactorValueRecord> = factors_ordered.iter().map(|(_, r)| r).collect();
            let (method, weights, b_mask, policy) = if let Some(ref b) = spec.blend {
                let pm =
                    PreviewMethod::parse(&b.method).map_err(|e| invalid_arg(format!("{e}")))?;
                let mp = MissingPolicy::parse(&b.missing_policy)
                    .map_err(|e| invalid_arg(format!("{e}")))?;
                let ws = resolve_blend_weights_vec(b, &f_keys)?;
                let bm = b
                    .mask
                    .clone()
                    .filter(|s| !s.is_empty())
                    .or_else(|| eff_mask.clone());
                (pm, ws, bm, mp)
            } else {
                (
                    PreviewMethod::RankAverage,
                    None,
                    eff_mask.clone(),
                    MissingPolicy::Renormalize,
                )
            };
            let resolved_mask = if let Some(first_ref) = f_refs.first()
                && b_mask.is_some()
            {
                resolve_strat_mask(
                    lab,
                    first_ref,
                    b_mask.as_deref(),
                    None,
                    cap_usize as u64,
                    eff_threads,
                )?
            } else {
                None
            };
            let preview = lab.preview_strat_ext(
                &f_refs,
                method,
                weights.as_deref(),
                resolved_mask.as_deref(),
                policy,
                cap_usize,
            )?;
            PipelineSignalOutput::Preview(Box::new(preview))
        };

        let signal_record = signal.to_factor_record(&models_ordered, None)?;

        let inf_dr: Option<DateRange> = match opts.inference_window {
            Some(iw) => Some(naive_window_to_date_range(iw, "inference_window")?),
            None => None,
        };

        // 6. Optimizer stage (standalone decoupled optimization unless closed-loop backtest).
        let opt_res: Option<ResearchOptResult> = if let Some(ref book_cfg) = opts.optimizer
            && !(opts.run_backtest && opts.closed_loop_backtest && spec.execution.is_some())
        {
            let eff_book = if !book_cfg.has_mask() && eff_mask.is_some() {
                book_cfg.with_mask_expr(eff_mask.clone())
            } else {
                book_cfg.clone()
            };
            let sig_input = signal.to_research_signal_input(lab, &models_ordered)?;
            let cutoff = lab.epoch_snapshot().map(|(ts, _)| ts).ok_or_else(|| {
                invalid_arg("Pipeline optimizer requires cutoff (call lab.set_cutoff(...))")
            })?;
            Some(run_research_opt(
                lab,
                &sig_input,
                &eff_book.spec,
                &eff_book.extras,
                inf_dr,
                None,
                None,
                cutoff,
                eff_bytes,
                eff_threads,
            )?)
        } else {
            None
        };

        // 7. Backtest stage.
        let mut funnel: Vec<FunnelRow> = Vec::new();
        let bt_res: Option<ExplicitWeightsReport> = if opts.run_backtest
            && let Some(ref exec_spec) = spec.execution
        {
            let research_cutoff = lab.epoch_snapshot().map(|(ts, _)| ts).ok_or_else(|| {
                invalid_arg("Pipeline backtest requires cutoff (call lab.set_cutoff(...))")
            })?;
            let tier_val = parse_tier(&exec_spec.tier)?;
            let exec_val = parse_execution(&exec_spec.execution)?;
            let fee_schedule_val = parse_fee_schedule(exec_spec.fee_schedule.as_deref())?;
            let limit_rule_val = parse_limit_rule(&exec_spec.limit_rule)?;
            let lot_rounding_val = parse_lot_rounding(&exec_spec.lot_rounding)?;
            let slippage_val = parse_slippage_model(
                &exec_spec.slippage_model,
                exec_spec.impact_bps,
                exec_spec.adv_floor,
            )?;
            let eff_lot_size = exec_spec.lot_size.filter(|&v| v > 0).map(|v| v as usize);
            let default_fee = default_fee_for_schedule(exec_spec.fee_schedule.as_deref());
            let bf = exec_spec
                .buy_fee
                .unwrap_or_else(|| exec_spec.fee.unwrap_or(default_fee));
            let sf = exec_spec
                .sell_fee
                .unwrap_or_else(|| exec_spec.fee.unwrap_or(default_fee));
            let bs = exec_spec
                .buy_slippage
                .unwrap_or_else(|| exec_spec.slippage.unwrap_or(0.0));
            let ss = exec_spec
                .sell_slippage
                .unwrap_or_else(|| exec_spec.slippage.unwrap_or(0.0));
            if !exec_spec.min_commission.is_finite() || exec_spec.min_commission < 0.0 {
                return Err(invalid_arg(format!(
                    "min_commission must be finite >= 0.0 (got {})",
                    exec_spec.min_commission
                )));
            }

            let report = if opts.closed_loop_backtest
                && let Some(ref book_cfg) = opts.optimizer
            {
                let eff_book = if !book_cfg.has_mask() && eff_mask.is_some() {
                    book_cfg.with_mask_expr(eff_mask.clone())
                } else {
                    book_cfg.clone()
                };
                let sig_input = signal.to_research_signal_input(lab, &models_ordered)?;
                let contract_multipliers = resolve_req_contract_multipliers_pure(
                    lab,
                    &exec_spec.contract_multiplier,
                    &sig_input.dates,
                    &sig_input.symbols,
                    research_cutoff,
                    eff_bytes,
                    eff_threads,
                )?;
                let base_req = ExplicitWeightsRequest {
                    dates: Vec::new(),
                    instruments: Vec::new(),
                    symbols: Vec::new(),
                    weights: Vec::new(),
                    research_cutoff,
                    booksize: exec_spec.booksize,
                    cost: MatrixCostDecl {
                        buy_fee: bf,
                        sell_fee: sf,
                        buy_slippage: bs,
                        sell_slippage: ss,
                    },
                    fee_schedule: fee_schedule_val,
                    max_task_allocation_bytes: eff_bytes,
                    max_threads: eff_threads,
                    cache_dir: None,
                    ignore_tradability: !exec_spec.tradable,
                    tier: tier_val,
                    mode: ExplicitMode::LongOnly,
                    execution: exec_val,
                    rebalance: ExplicitRebalance::Daily,
                    allow_cash: true,
                    outside_participation: None,
                    sizing: ExplicitSizing::Nav,
                    limit_rule: limit_rule_val,
                    lot_size: eff_lot_size,
                    lot_rounding: lot_rounding_val,
                    extra_lag_sessions: exec_spec.extra_lag_sessions,
                    slippage_model: slippage_val,
                    adv_field: exec_spec.adv_field.clone(),
                    pre_lagged: true,
                    skip_rebalance: None,
                    contract_multipliers,
                    min_commission: exec_spec.min_commission,
                    buy_commission_rate: Some(bf),
                    sell_commission_rate: Some(sf),
                };
                let cl = run_closed_loop_opt_backtest(
                    lab,
                    &sig_input,
                    &eff_book.spec,
                    &eff_book.extras,
                    inf_dr,
                    base_req,
                    exec_spec.min_trade_delta,
                )?;
                cl.report
            } else if let Some(ref opt) = opt_res {
                if opt.lag_sessions != 1 {
                    return Err(LabError::Lookahead {
                        detail: format!(
                            "backtest(OptResult) requires lag_sessions == 1, got {}",
                            opt.lag_sessions
                        ),
                    });
                }
                let is_long_only = opt.mode == "long_only";
                let eff_sizing_str = exec_spec.sizing.as_deref().unwrap_or(
                    if is_long_only
                        || eff_lot_size.is_some()
                        || exec_spec.slippage_model != "flat"
                        || exec_spec.min_commission > 0.0
                    {
                        "nav"
                    } else {
                        "booksize"
                    },
                );
                let sizing_val = parse_explicit_sizing(eff_sizing_str)?;
                let eff_allow_cash = if is_long_only {
                    true
                } else {
                    exec_spec.allow_cash
                };
                let eff_mode = if is_long_only {
                    ExplicitMode::LongOnly
                } else {
                    ExplicitMode::Signed
                };
                let skip_vec: Vec<bool> = opt
                    .diagnostics
                    .solver_status
                    .iter()
                    .map(|status| status == "hold_off_cadence" || status == "no_eligible")
                    .collect();
                let mut skip_rebalance =
                    if skip_vec.len() == opt.dates.len() && skip_vec.iter().any(|&b| b) {
                        Some(skip_vec)
                    } else {
                        None
                    };

                // Align columns by InstrumentId order (matching `run_explicit_weights_dict`).
                let n_dates = opt.dates.len();
                let n_codes = opt.symbols.len();
                let mut order: Vec<usize> = (0..n_codes).collect();
                order.sort_by_key(|&idx| opt.instruments.get(idx).copied());
                let identity_order = order.iter().enumerate().all(|(i, &idx)| i == idx);
                let instruments: Vec<InstrumentId> = order
                    .iter()
                    .filter_map(|&idx| opt.instruments.get(idx).copied())
                    .collect();
                let symbols: Vec<String> = order
                    .iter()
                    .filter_map(|&idx| opt.symbols.get(idx).cloned())
                    .collect();
                let mut weights = if identity_order {
                    opt.values.clone()
                } else {
                    let mut out = Vec::with_capacity(n_dates * n_codes);
                    for t in 0..n_dates {
                        let off = t * n_codes;
                        for &idx in &order {
                            out.push(opt.values.get(off + idx).copied().unwrap_or(f64::NAN));
                        }
                    }
                    out
                };
                let mut dates = opt.dates.clone();
                if let Some((i0, i1)) =
                    resolve_backtest_window_pure(&dates, opts.inference_window, research_cutoff)?
                {
                    dates = dates.get(i0..=i1).unwrap_or_default().to_vec();
                    let cell_range = i0 * n_codes..(i1 + 1) * n_codes;
                    weights = weights.get(cell_range).unwrap_or_default().to_vec();
                    skip_rebalance =
                        skip_rebalance.map(|v| v.get(i0..=i1).unwrap_or_default().to_vec());
                }
                let contract_multipliers = resolve_req_contract_multipliers_pure(
                    lab,
                    &exec_spec.contract_multiplier,
                    &dates,
                    &symbols,
                    research_cutoff,
                    eff_bytes,
                    eff_threads,
                )?;
                let req = ExplicitWeightsRequest {
                    dates,
                    instruments,
                    symbols,
                    weights,
                    research_cutoff,
                    booksize: exec_spec.booksize,
                    cost: MatrixCostDecl {
                        buy_fee: bf,
                        sell_fee: sf,
                        buy_slippage: bs,
                        sell_slippage: ss,
                    },
                    fee_schedule: fee_schedule_val,
                    max_task_allocation_bytes: eff_bytes,
                    max_threads: eff_threads,
                    cache_dir: None,
                    ignore_tradability: !exec_spec.tradable,
                    tier: tier_val,
                    mode: eff_mode,
                    execution: exec_val,
                    rebalance: ExplicitRebalance::Daily,
                    allow_cash: eff_allow_cash,
                    outside_participation: None,
                    sizing: sizing_val,
                    limit_rule: limit_rule_val,
                    lot_size: eff_lot_size,
                    lot_rounding: lot_rounding_val,
                    extra_lag_sessions: exec_spec.extra_lag_sessions,
                    slippage_model: slippage_val,
                    adv_field: exec_spec.adv_field.clone(),
                    pre_lagged: true,
                    skip_rebalance,
                    contract_multipliers,
                    min_commission: exec_spec.min_commission,
                    buy_commission_rate: Some(bf),
                    sell_commission_rate: Some(sf),
                };
                run_explicit_weights(lab, &req)?
            } else {
                let sig = signal.to_research_signal_input(lab, &models_ordered)?;
                if sig.lag_sessions != 1 {
                    return Err(LabError::Lookahead {
                        detail: format!(
                            "signal backtest requires lag_sessions == 1, got {}",
                            sig.lag_sessions
                        ),
                    });
                }
                let n_assets = sig.instruments.len();
                let (dates, values, valid_mask, outside_participation) = if let Some((i0, i1)) =
                    resolve_backtest_window_pure(
                        &sig.dates,
                        opts.inference_window,
                        research_cutoff,
                    )? {
                    let sub_dates = sig.dates.get(i0..=i1).unwrap_or_default().to_vec();
                    let cell_range = i0 * n_assets..(i1 + 1) * n_assets;
                    let sub_vals = sig
                        .values
                        .get(cell_range.clone())
                        .unwrap_or_default()
                        .to_vec();
                    let sub_mask = sig
                        .valid_mask
                        .get(cell_range.clone())
                        .unwrap_or_default()
                        .to_vec();
                    let sub_out = sig
                        .outside_participation
                        .map(|v| v.get(cell_range).unwrap_or_default().to_vec());
                    (sub_dates, sub_vals, sub_mask, sub_out)
                } else {
                    (
                        sig.dates,
                        sig.values,
                        sig.valid_mask,
                        sig.outside_participation,
                    )
                };
                let eff_sizing_str = exec_spec.sizing.as_deref().unwrap_or(
                    if eff_lot_size.is_some()
                        || exec_spec.slippage_model != "flat"
                        || exec_spec.min_commission > 0.0
                    {
                        "nav"
                    } else {
                        "booksize"
                    },
                );
                let sizing_val = parse_explicit_sizing(eff_sizing_str)?;
                let contract_multipliers = resolve_req_contract_multipliers_pure(
                    lab,
                    &exec_spec.contract_multiplier,
                    &dates,
                    &sig.symbols,
                    research_cutoff,
                    eff_bytes,
                    eff_threads,
                )?;
                let alloc = SignalAllocation {
                    top_k: None,
                    top_hold: None,
                    rebalance_every: 1,
                    warmup: 1,
                    min_score: None,
                    fallback: None,
                };
                let base_req = ExplicitWeightsRequest {
                    dates: Vec::new(),
                    instruments: Vec::new(),
                    symbols: Vec::new(),
                    weights: Vec::new(),
                    research_cutoff,
                    booksize: exec_spec.booksize,
                    cost: MatrixCostDecl {
                        buy_fee: bf,
                        sell_fee: sf,
                        buy_slippage: bs,
                        sell_slippage: ss,
                    },
                    fee_schedule: fee_schedule_val,
                    max_task_allocation_bytes: eff_bytes,
                    max_threads: eff_threads,
                    cache_dir: None,
                    ignore_tradability: !exec_spec.tradable,
                    tier: tier_val,
                    mode: ExplicitMode::Signed,
                    execution: exec_val,
                    rebalance: ExplicitRebalance::Daily,
                    allow_cash: exec_spec.allow_cash,
                    outside_participation,
                    sizing: sizing_val,
                    limit_rule: limit_rule_val,
                    lot_size: eff_lot_size,
                    lot_rounding: lot_rounding_val,
                    extra_lag_sessions: exec_spec.extra_lag_sessions,
                    slippage_model: slippage_val,
                    adv_field: exec_spec.adv_field.clone(),
                    pre_lagged: false,
                    skip_rebalance: None,
                    contract_multipliers,
                    min_commission: exec_spec.min_commission,
                    buy_commission_rate: Some(bf),
                    sell_commission_rate: Some(sf),
                };
                run_signal_backtest(
                    lab,
                    dates,
                    sig.instruments,
                    sig.symbols,
                    &values,
                    &valid_mask,
                    &alloc,
                    base_req,
                )?
            };

            let stage_name = if opt_res.is_some() || opts.closed_loop_backtest {
                "opt_backtest".to_string()
            } else {
                "backtest".to_string()
            };
            funnel.push(funnel_row_from_report(stage_name, &report));

            if opts.record_trial_ledger && lab.trial_ledger_mode() == TrialLedgerMode::Record {
                let pipe_fp = opts
                    .fingerprint_override
                    .clone()
                    .unwrap_or_else(|| spec.fingerprint());
                let exec_fp = exec_spec.fingerprint();
                let strat_name = opts
                    .strategy_name_override
                    .clone()
                    .or_else(|| spec.name.clone())
                    .unwrap_or_else(|| format!("pipeline_{pipe_fp}"));
                let dates_vec: Vec<String> = report
                    .dates
                    .iter()
                    .map(|d| format_trading_ymd(*d))
                    .collect();
                let rets_vec = report.returns.clone();
                if !dates_vec.is_empty() && dates_vec.len() == rets_vec.len() {
                    let scope_win = opts
                        .inference_window
                        .map(|(s, e)| {
                            (
                                s.format("%Y-%m-%d").to_string(),
                                e.format("%Y-%m-%d").to_string(),
                            )
                        })
                        .unwrap_or_else(|| {
                            let first = dates_vec.first().cloned().unwrap_or_default();
                            let last = dates_vec.last().cloned().unwrap_or_default();
                            (first, last)
                        });
                    let (skewness, excess_kurtosis) = compute_return_moments(&rets_vec);
                    let n_obs = rets_vec.iter().filter(|v| v.is_finite()).count();
                    let record = StrategyTrialRecord {
                        dataset_fingerprint: "default".to_string(),
                        eval_window: scope_win,
                        pipeline_fingerprint: pipe_fp,
                        exec_fingerprint: exec_fp,
                        strategy_name: strat_name,
                        sharpe_ann: report.summary.sharpe,
                        skewness,
                        excess_kurtosis,
                        n_obs,
                        daily_dates: dates_vec,
                        daily_returns: rets_vec,
                        recorded_at: now_rfc3339_utc(),
                    };
                    let _ = lab.record_strategy_trial(record)?;
                }
            }

            Some(report)
        } else {
            None
        };

        let fingerprint = opts
            .fingerprint_override
            .clone()
            .unwrap_or_else(|| spec.fingerprint());
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(PipelineRunOutcome {
            factors: factors_ordered,
            models: models_ordered,
            signal,
            signal_record,
            opt: opt_res,
            backtest: bt_res,
            funnel,
            fingerprint,
            elapsed_ms,
        })
    }

    /// Evaluate an unlagged (`lag_sessions = 0`) bar-`as_of <= cutoff` live prediction for
    /// `T+1 Open` execution directly in pure Rust (`AF-058`, `AF-092`..`AF-154`).
    ///
    /// Returns `(LivePredictionResult, warnings)` where `warnings` contains any non-fatal
    /// warning strings emitted when `unknown_initial_policy == UnknownInitialPolicy::Warn`.
    pub fn predict_live(
        lab: &mut AlfarsLab,
        spec: &PipelineSpec,
        opts: &PipelineLiveOptions,
    ) -> Result<(LivePredictionResult, Vec<String>), LabError> {
        let as_of_core: Option<Date> = match opts.as_of {
            None => None,
            Some(nd) => Some(naive_date_to_temporal(nd)?),
        };
        let fit_window_range: Option<DateRange> = match opts.fit_window {
            None => None,
            Some(fw) => Some(naive_window_to_date_range(fw, "fit_window")?),
        };

        let ctx = build_hoisted_live_context_pure(
            lab,
            spec,
            &opts.external_factors,
            opts.optimizer.clone(),
            opts.mask_override.clone(),
            opts.default_mask.as_deref(),
            opts.max_threads,
        )?;
        let (as_of_idx, as_of_str) = resolve_live_as_of_index(&ctx.dates, as_of_core, ctx.cutoff)?;

        let n_codes = ctx.codes.len();
        let mut warnings: Vec<String> = Vec::new();
        let cur_w_vec: Option<Vec<f64>> = if let Some(ref wmap) = opts.current_weights_by_symbol {
            let mut wv = vec![0.0_f64; n_codes];
            let sym_to_idx: HashMap<&str, usize> = ctx
                .codes
                .iter()
                .enumerate()
                .map(|(i, s)| (s.as_str(), i))
                .collect();
            let mut unknown: Vec<String> = Vec::new();
            for (ks, &fv) in wmap {
                if !fv.is_finite() {
                    return Err(invalid_arg(format!(
                        "predict_live current_weights[{ks:?}] must be finite (got {fv})"
                    )));
                }
                if let Some(&idx) = sym_to_idx.get(ks.trim()) {
                    if let Some(slot) = wv.get_mut(idx) {
                        *slot = fv;
                    }
                } else if fv.abs() > 1e-12 {
                    unknown.push(format!("{ks}={fv:.6}"));
                }
            }
            if !unknown.is_empty() {
                unknown.sort();
                let msg = format!(
                    "predict_live current_weights contains non-zero weight(s) for unknown symbol(s) not in axis: {} (pass unknown_initial_policy='warn' or 'ignore' to drop them)",
                    unknown.join(", ")
                );
                match opts.unknown_initial_policy {
                    UnknownInitialPolicy::Error => return Err(invalid_arg(msg)),
                    UnknownInitialPolicy::Warn => warnings.push(msg),
                    UnknownInitialPolicy::Ignore => {}
                }
            }
            Some(wv)
        } else if let Some(ref wv) = opts.current_weights_canonical {
            for &fv in wv {
                if !fv.is_finite() {
                    return Err(invalid_arg(format!(
                        "predict_live current_weights values must be finite (got {fv})"
                    )));
                }
            }
            if wv.len() == n_codes {
                let mut sorted_order: Vec<usize> = (0..n_codes).collect();
                sorted_order.sort_by(|&a, &b| ctx.codes.get(a).cmp(&ctx.codes.get(b)));
                let mut mapped = vec![0.0_f64; n_codes];
                for (&w_val, &raw_i) in wv.iter().zip(sorted_order.iter()) {
                    if let Some(slot) = mapped.get_mut(raw_i) {
                        *slot = w_val;
                    }
                }
                Some(mapped)
            } else {
                Some(wv.clone())
            }
        } else {
            None
        };

        let step = evaluate_live_step_from_hoisted(
            lab,
            &ctx,
            as_of_idx,
            &as_of_str,
            fit_window_range,
            cur_w_vec.as_deref(),
            opts.refit_mode,
            false,
        )?;
        Ok((step.pred, warnings))
    }

    /// Execute chronological day-by-day pseudo-production replay directly in pure Rust (`AF-102`).
    pub fn run_pseudo_prod(
        lab: &mut AlfarsLab,
        spec: &PipelineSpec,
        req: &PseudoProdRequest,
    ) -> Result<PseudoProdOutcome, LabError> {
        run_pseudo_prod_pure(lab, spec, req)
    }

    /// Physically truncate an in-memory `DataTable` at each date in `cutoffs`, re-run the
    /// complete pure-Rust `PipelineRunner::run` on both the full table and every physically
    /// truncated table, and certify element-wise invariance (`max_abs_diff <= tol`) (`AF-100`).
    pub fn audit_truncation_table(
        table: &DataTable,
        env_opts: &InMemoryEnvOptions,
        spec: &PipelineSpec,
        cutoffs: &[NaiveDate],
        tol: f64,
        opts: &TruncationTableAuditOptions,
    ) -> Result<TruncationAuditOutcome, LabError> {
        let audit_t0 = Instant::now();
        if cutoffs.is_empty() {
            return Err(invalid_arg(
                "audit_truncation_table requires at least one cutoff date",
            ));
        }
        if !tol.is_finite() || tol < 0.0 {
            return Err(invalid_arg(format!(
                "tol must be finite >= 0.0 (got {tol})"
            )));
        }

        // 1. Build full Lab from in-memory DataTable.
        let mut full_built = AlfarsLab::from_data_table(
            table.clone(),
            DirectLabOptions {
                env_opts: env_opts.clone(),
                data_range: None,
            },
        )?;
        let phys_date_col = opts
            .physical_date_col
            .clone()
            .unwrap_or_else(|| full_built.meta.physical_date_col.clone());
        let data_range = full_built.lab.data_range.ok_or_else(|| {
            invalid_arg("audit_truncation_table requires non-empty data_range on table")
        })?;
        let orig_start = NaiveDate::try_from(data_range.start())
            .map_err(|_| invalid_arg("audit_truncation_table data_range start out of range"))?;
        let orig_end = NaiveDate::try_from(data_range.end())
            .map_err(|_| invalid_arg("audit_truncation_table data_range end out of range"))?;
        if full_built.lab.epoch_snapshot().is_none() {
            full_built
                .lab
                .set_cutoff(cutoff_date_to_timestamp(orig_end))?;
        }

        for &t_star in cutoffs {
            let t_iso = t_star.format("%Y-%m-%d").to_string();
            if t_star < orig_start {
                return Err(invalid_arg(format!(
                    "trunc_date {t_iso} is before data_range start ({})",
                    orig_start.format("%Y-%m-%d")
                )));
            }
            if let Some((_, fit_end)) = opts.fit_window
                && t_star < fit_end
            {
                return Err(invalid_arg(format!(
                    "trunc_date {t_iso} is before fit_window end ({})",
                    fit_end.format("%Y-%m-%d")
                )));
            }
            if let Some((inf_start, _)) = opts.inference_window
                && t_star < inf_start
            {
                return Err(invalid_arg(format!(
                    "trunc_date {t_iso} is before inference_window start ({})",
                    inf_start.format("%Y-%m-%d")
                )));
            }
        }

        let audit_mask_name = spec
            .mask
            .clone()
            .filter(|s| !s.is_empty())
            .or_else(|| opts.default_mask.clone().filter(|s| !s.is_empty()));
        let extra_universes: Vec<String> = opts
            .extra_universes
            .iter()
            .filter(|u| audit_mask_name.as_deref() != Some(u.as_str()))
            .cloned()
            .collect();

        // Run full branch.
        let full_run_opts = PipelineRunOptions {
            fit_window: opts.fit_window,
            inference_window: opts.inference_window,
            optimizer: opts.optimizer.clone(),
            external_factors: opts.external_factors.clone(),
            default_mask: opts.default_mask.clone(),
            max_threads: opts.max_threads,
            run_backtest: false,
            closed_loop_backtest: false,
            precomputed_factors: None,
            strategy_name_override: None,
            record_trial_ledger: false,
            fingerprint_override: opts.fingerprint_override.clone(),
        };
        let full_run = Self::run(&mut full_built.lab, spec, &full_run_opts)?;
        let full_sig = full_run
            .signal
            .to_raw_matrix(&full_built.lab, &full_run.models)?;
        let full_opt = full_run.opt.as_ref().map(RawMatrix::from_opt_result);
        let full_univ = if let Some(ref m) = audit_mask_name {
            Some(eval_universe_mask_raw(&mut full_built.lab, m)?)
        } else {
            None
        };
        let mut full_extra_univs: BTreeMap<String, RawMatrix> = BTreeMap::new();
        for u in &extra_universes {
            full_extra_univs.insert(u.clone(), eval_universe_mask_raw(&mut full_built.lab, u)?);
        }

        let orig_start_iso = orig_start.format("%Y-%m-%d").to_string();
        let start_cmp_iso: Option<String> = opts
            .inference_window
            .map(|(s, _)| s.format("%Y-%m-%d").to_string());
        let trunc_isos: Vec<String> = cutoffs
            .iter()
            .map(|d| d.format("%Y-%m-%d").to_string())
            .collect();
        let pipe_fp = opts
            .fingerprint_override
            .clone()
            .unwrap_or_else(|| spec.fingerprint());

        let mut per_date: Vec<TruncationAuditRow> = Vec::with_capacity(cutoffs.len());
        let mut per_key_max_diff: BTreeMap<String, f64> = BTreeMap::new();
        let mut first_violation: Option<TruncationViolation> = None;

        // 2. Run physically truncated branch for each cutoff date.
        for (&t_star, t_iso) in cutoffs.iter().zip(trunc_isos.iter()) {
            let branch_t0 = Instant::now();
            let trunc_table =
                filter_table_by_date_bounds(table.clone(), &phys_date_col, None, Some(t_star));
            if trunc_table.is_empty() {
                return Err(invalid_arg(format!(
                    "physical truncation at {t_iso} produced 0 rows"
                )));
            }

            let mut trunc_env = env_opts.clone();
            trunc_env.symbols = None;
            trunc_env.precomputed_symbols = None;
            trunc_env.cutoff = Some(t_star);
            if let Some(ref cal_path) = trunc_env.calendar_source {
                let cal_src = TableSource::new(cal_path);
                let cal_dates = load_calendar_dates(&cal_src, Some(t_star)).map_err(|e| {
                    LabError::Internal(format!("calendar truncation failed: {e:?}"))
                })?;
                trunc_env.calendar_source = None;
                trunc_env.calendar_dates = Some(cal_dates);
            } else if let Some(ref cal_dates) = trunc_env.calendar_dates {
                trunc_env.calendar_dates =
                    Some(cal_dates.iter().copied().filter(|&d| d <= t_star).collect());
            }

            let mut trunc_built = AlfarsLab::from_data_table(
                trunc_table,
                DirectLabOptions {
                    env_opts: trunc_env,
                    data_range: None,
                },
            )?;
            trunc_built
                .lab
                .set_cutoff(cutoff_date_to_timestamp(t_star))?;
            let dr = naive_window_to_date_range((orig_start, t_star), "trunc_data_range")?;
            trunc_built.lab.set_data_range(dr)?;

            let clamped_inf = opts.inference_window.map(|(s, e)| (s, e.min(t_star)));
            let trunc_run_opts = PipelineRunOptions {
                fit_window: opts.fit_window,
                inference_window: clamped_inf,
                optimizer: opts.optimizer.clone(),
                external_factors: opts.external_factors.clone(),
                default_mask: opts.default_mask.clone(),
                max_threads: opts.max_threads,
                run_backtest: false,
                closed_loop_backtest: false,
                precomputed_factors: None,
                strategy_name_override: None,
                record_trial_ledger: false,
                fingerprint_override: opts.fingerprint_override.clone(),
            };
            let trunc_run = Self::run(&mut trunc_built.lab, spec, &trunc_run_opts)?;
            let trunc_sig = trunc_run
                .signal
                .to_raw_matrix(&trunc_built.lab, &trunc_run.models)?;
            let trunc_opt = trunc_run.opt.as_ref().map(RawMatrix::from_opt_result);
            let trunc_univ = if let Some(ref m) = audit_mask_name {
                Some(eval_universe_mask_raw(&mut trunc_built.lab, m)?)
            } else {
                None
            };
            let mut trunc_extra_univs: BTreeMap<String, RawMatrix> = BTreeMap::new();
            for u in &extra_universes {
                trunc_extra_univs
                    .insert(u.clone(), eval_universe_mask_raw(&mut trunc_built.lab, u)?);
            }
            let branch_elapsed_ms = branch_t0.elapsed().as_secs_f64() * 1000.0;

            let mut univ_mismatches: usize = 0;
            if let (Some(fu), Some(tu)) = (&full_univ, &trunc_univ) {
                let u_key = match &audit_mask_name {
                    Some(nm) => format!("universe:{nm}"),
                    None => "universe".to_string(),
                };
                let u_cmp =
                    compare_universe_matrices_detailed(fu, tu, &orig_start_iso, t_iso, &u_key);
                univ_mismatches += u_cmp.mismatches;
                update_per_key_max(&mut per_key_max_diff, &u_key, u_cmp.max_abs_diff);
                if first_violation.is_none() {
                    first_violation = u_cmp.first_violation;
                }
            }
            for u_name in &extra_universes {
                if let (Some(fu), Some(tu)) =
                    (full_extra_univs.get(u_name), trunc_extra_univs.get(u_name))
                {
                    let u_key = format!("universe:{u_name}");
                    let u_cmp =
                        compare_universe_matrices_detailed(fu, tu, &orig_start_iso, t_iso, &u_key);
                    univ_mismatches += u_cmp.mismatches;
                    update_per_key_max(&mut per_key_max_diff, &u_key, u_cmp.max_abs_diff);
                    if first_violation.is_none() {
                        first_violation = u_cmp.first_violation;
                    }
                }
            }

            let sig_cmp = compare_aligned_matrices_detailed(
                &full_sig,
                &trunc_sig,
                start_cmp_iso.as_deref(),
                t_iso,
                false,
                tol,
                "signal",
            );
            update_per_key_max(&mut per_key_max_diff, "signal", sig_cmp.max_abs_diff);
            if first_violation.is_none() {
                first_violation = sig_cmp.first_violation;
            }

            let mut n_dates = sig_cmp.n_dates;
            let mut n_symbols = sig_cmp.n_symbols;
            let mut weight_diff: Option<f64> = None;
            if let (Some(f_opt), Some(t_opt)) = (&full_opt, &trunc_opt) {
                let w_cmp = compare_aligned_matrices_detailed(
                    f_opt,
                    t_opt,
                    start_cmp_iso.as_deref(),
                    t_iso,
                    true,
                    tol,
                    "weights",
                );
                update_per_key_max(&mut per_key_max_diff, "weights", w_cmp.max_abs_diff);
                if first_violation.is_none() {
                    first_violation = w_cmp.first_violation;
                }
                weight_diff = Some(w_cmp.max_abs_diff);
                n_dates = w_cmp.n_dates;
                n_symbols = w_cmp.n_symbols;
            }

            let row_max = match weight_diff {
                None => sig_cmp.max_abs_diff,
                Some(wd) => {
                    if sig_cmp.max_abs_diff.is_nan() || wd.is_nan() {
                        f64::NAN
                    } else {
                        sig_cmp.max_abs_diff.max(wd)
                    }
                }
            };
            let row_passed = row_max.is_finite() && row_max <= tol && univ_mismatches == 0;

            per_date.push(TruncationAuditRow {
                trunc_date: t_iso.clone(),
                n_dates,
                n_symbols,
                universe_mismatch_cells: univ_mismatches,
                signal_max_abs_diff: sig_cmp.max_abs_diff,
                weight_max_abs_diff: weight_diff,
                max_abs_diff: row_max,
                passed: row_passed,
                elapsed_ms: (branch_elapsed_ms * 100.0).round() / 100.0,
            });
        }

        let total_elapsed_ms = audit_t0.elapsed().as_secs_f64() * 1000.0;
        let report = TruncationAuditReport::from_rows(
            &pipe_fp,
            &trunc_isos,
            tol,
            per_date,
            total_elapsed_ms,
        );

        Ok(TruncationAuditOutcome {
            report,
            per_key_max_diff,
            first_violation,
        })
    }
}

/// Convenience helper for converting a `PipelineSpec` (without `execution`) into a canonical
/// signal+optimizer fingerprint used by `PseudoProdCacheKey` (`AF-125`).
pub fn pipeline_signal_opt_fingerprint(spec: &PipelineSpec) -> String {
    let mut cloned = spec.clone();
    cloned.execution = None;
    canonical_sha256_prefix16(&cloned.to_json_value())
}
