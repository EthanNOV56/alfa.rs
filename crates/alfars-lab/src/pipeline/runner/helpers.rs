//! Pipeline execution spec helpers, book/model/execution option parsers,
//! factor matrix alignment, and dynamic universe registration.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use chrono::NaiveDate;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use alfars_core::ids::InstrumentId;
use alfars_core::time::{
    CalendarKind, CalendarVersion, Date, DateRange, Frequency, Timestamp, TradingDate,
};
use alfars_data::PanelCalendarLineage;
use alfars_data::panel::dataspec::naive_date_to_epoch_days;
use alfars_executor::{ExecError, FeeSchedule, LimitRule, NavSlippageModel};
use alfars_portfolio::LotRoundingPolicy;
use alfars_strat::{
    FeatureTransformKind, OnlineExpertConfig, OnlineExpertMethod, OnlineLossKind,
    ParsedMonotoneConstraints, StratError, json_lgbm_params_to_string_map,
    parse_monotone_from_json_value,
};

use crate::data::data_env::parse_date;
use crate::data::factor_record::FactorValueRecord;
use crate::error::LabError;
use crate::execution::t2_weights::{
    ExplicitExecution, ExplicitMode, ExplicitSizing, ExplicitTier, format_ymd, resolve_symbols,
};
use crate::factors::matrix::{
    FactorMatrixCandidate, FactorMatrixRequest, eval_universe_mask_matrix, plan_field_chunks,
    reject_label_only_ops, run_factor_matrix,
};
use crate::modeling::research_opt::{
    ResearchOptExtras, ResearchOptResult, ResearchOptSolver, ResearchOptSpec,
};
use crate::pipeline::spec::{
    LgbmSpec, OnlineExpertPipelineSpec, UniverseSpecDto, hash_external_factor_tensor,
};
use crate::session::AlfarsLab;

// ---------------------------------------------------------------------------
// 1. Error & Date Helpers
// ---------------------------------------------------------------------------

#[inline]
pub(super) fn invalid_arg(detail: impl Into<String>) -> LabError {
    LabError::Strat(StratError::InvalidRequest {
        detail: detail.into(),
    })
}

#[inline]
pub(super) fn format_trading_ymd(td: TradingDate) -> String {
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

/// LightGBM string parameters paired with optional named monotone constraints.
pub type LgbmOptionsParams = (BTreeMap<String, String>, Option<BTreeMap<String, i8>>);

/// Extract parsed monotone constraints from an `LgbmSpec`.
pub fn extract_lgbm_spec_monotone(
    lg: &LgbmSpec,
) -> Result<Option<ParsedMonotoneConstraints>, LabError> {
    match lg
        .lgbm_params
        .as_ref()
        .and_then(|m| m.get(LGBM_MONOTONE_KEY))
    {
        None => Ok(None),
        Some(v) => parse_monotone_from_json_value(v).map_err(LabError::from),
    }
}

/// Enforce AF-109 invariant: positional `monotone_constraints` requires explicit `LgbmSpec.features`.
pub fn validate_lgbm_spec_monotone_af109(lg: &LgbmSpec, context: &str) -> Result<(), LabError> {
    if matches!(
        extract_lgbm_spec_monotone(lg)?,
        Some(ParsedMonotoneConstraints::Positional(_))
    ) && lg.features.is_none()
    {
        return Err(invalid_arg(format!(
            "{context}: positional monotone_constraints requires LgbmSpec.features=[...] to be \
             specified explicitly, or pass a name-keyed dict[str, int] (e.g. {{'feat': 1}}) so \
             AF-109 canonical feature sorting cannot misalign constraints"
        )));
    }
    Ok(())
}

/// Build LightGBM string params + optional named monotone constraint map for `ResearchLgbmOptions`.
pub fn lgbm_spec_to_options_params(
    lg: &LgbmSpec,
    feat_names: &[String],
    context: &str,
) -> Result<LgbmOptionsParams, LabError> {
    validate_lgbm_spec_monotone_af109(lg, context)?;
    let parsed_mc = extract_lgbm_spec_monotone(lg)?;
    let filtered: BTreeMap<String, Value> = lg
        .lgbm_params
        .as_ref()
        .map(|m| {
            m.iter()
                .filter(|(k, _)| k.as_str() != LGBM_MONOTONE_KEY)
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        })
        .unwrap_or_default();
    let mut params = json_lgbm_params_to_string_map(&filtered).map_err(LabError::from)?;
    match parsed_mc {
        Some(ParsedMonotoneConstraints::Named(map)) => Ok((params, Some(map))),
        Some(ParsedMonotoneConstraints::Positional(vec)) => {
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
        }
        None => Ok((params, None)),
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
        role: alfars_strat::roles::ModelOutputRole::AlphaScore,
    }
}

/// Validate an `OnlineExpertPipelineSpec` against `alfars_strat::OnlineExpertConfig` invariants.
pub fn validate_online_expert_spec(spec: &OnlineExpertPipelineSpec) -> Result<(), LabError> {
    let parsed_method = OnlineExpertMethod::parse(&spec.method).map_err(LabError::Strat)?;
    let parsed_loss = OnlineLossKind::parse(&spec.loss).map_err(LabError::Strat)?;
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
    FeeSchedule::parse(fee_schedule).map_err(|err| match err {
        ExecError::InvalidCost(msg) => invalid_arg(msg),
        other => invalid_arg(other.to_string()),
    })
}

pub fn parse_limit_rule(s: &str) -> Result<LimitRule, LabError> {
    LimitRule::parse(s).ok_or_else(|| {
        invalid_arg(format!(
            "unknown limit_rule {s:?} (expected 'auto', 'columns_only', 'cn_cb_pit', 'cn_ashare_pit', or 'none')"
        ))
    })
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
#[allow(
    clippy::too_many_arguments,
    reason = "pipeline factor alignment and matrix construction carry axes, session state, and alignment options"
)]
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
        let parsed =
            parse_date(d).map_err(|e| invalid_arg(format!("invalid date {d:?}: {e:?}")))?;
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
#[allow(
    clippy::too_many_arguments,
    reason = "pipeline factor alignment and matrix construction carry axes, session state, and alignment options"
)]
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
