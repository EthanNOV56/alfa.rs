//! Decoupled research portfolio optimization (`lab.opt.optimize`, `BookSpec`, `OptResult`)
//! and closed-loop drifted-weight account backtesting (`lab.backtest(sig, optimizer=spec)` /
//! `lab.opt.backtest(sig, ...)`) (AF-021, AF-022, AF-023, AF-024, AF-025).
//!
//! Strictly causal:
//! - Signal input must have `lag_sessions == 1`.
//! - Every auxiliary field (`mask`, `adv`, `group`, `styles`, `max_weight`, `min_weight`,
//!   `benchmark_weights`) is evaluated strictly at `t - 1` (`<= dates[t - 1]`).
//! - Trailing return covariance (`ledoit_wolf` / `diagonal`) uses strictly prior returns
//!   `<= dates[t - 1]`.
//! - End dates are fail-closed checked against `research_cutoff` (`LookaheadError`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use alfars_book::{
    KktSolveParams, ResearchQpCovariance, ResearchQpMode, ResearchQpProblem, solve_kkt_section,
    solve_research_qp, solve_risk_budget,
};
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, ResearchCtx, ResearchCutoff, Timestamp, TradingDate};
use alfars_data::PanelPriceBasis;
use alfars_executor::{NavAccountConfig, RebalanceSchedule, run_nav_account_closed_loop};
use alfars_risk::{
    diagonal_variance_masked, ewma_covariance_pairwise_psd, ledoit_wolf_pairwise_psd,
    sample_covariance_complete_case,
};

use super::AlfarsLab;
use super::error::LabError;
use super::factor_matrix::eval_raw_factor_matrix;
use super::scheduler::{factor_market_role, materialize_dataset_columns_on_demand};
use super::strat_label::reject_label_only_ops;
use super::t2_weights::{
    ExplicitRebalance, ExplicitWeightsReport, ExplicitWeightsRequest, check_lookahead,
    decode_states, format_ymd, load_optional_adv_plane, load_or_build_market, resolve_daily_costs,
    resolve_market_dataset, select_execution_prices, summarize_backtest,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchOptSolver {
    #[default]
    Kkt,
    Qp,
    Erc,
    RiskBudget,
}

impl ResearchOptSolver {
    pub fn parse(s: &str) -> Result<Self, LabError> {
        match s {
            "kkt" | "KKT" => Ok(Self::Kkt),
            "qp" | "QP" | "clarabel" => Ok(Self::Qp),
            "erc" | "ERC" => Ok(Self::Erc),
            "risk_budget" | "RISK_BUDGET" => Ok(Self::RiskBudget),
            other => Err(LabError::Internal(format!(
                "unknown optimizer solver {other:?} (expected 'kkt', 'qp', 'erc', or 'risk_budget')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Kkt => "kkt",
            Self::Qp => "qp",
            Self::Erc => "erc",
            Self::RiskBudget => "risk_budget",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchOptMode {
    #[default]
    LongOnly,
    MarketNeutral,
    Signed,
}

impl ResearchOptMode {
    pub fn parse(s: &str) -> Result<Self, LabError> {
        match s {
            "long_only" => Ok(Self::LongOnly),
            "market_neutral" => Ok(Self::MarketNeutral),
            "signed" => Ok(Self::Signed),
            other => Err(LabError::Internal(format!(
                "unknown optimizer mode {other:?} (expected 'long_only', 'market_neutral', or 'signed')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LongOnly => "long_only",
            Self::MarketNeutral => "market_neutral",
            Self::Signed => "signed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchAlphaTransform {
    #[default]
    None,
    Zscore,
    ZscoreClip,
    Rank,
}

impl ResearchAlphaTransform {
    pub fn parse(s: &str) -> Result<Self, LabError> {
        match s {
            "none" => Ok(Self::None),
            "zscore" => Ok(Self::Zscore),
            "zscore_clip" => Ok(Self::ZscoreClip),
            "rank" => Ok(Self::Rank),
            other => Err(LabError::Internal(format!(
                "unknown alpha_transform {other:?} (expected 'none', 'zscore', 'zscore_clip', or 'rank')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Zscore => "zscore",
            Self::ZscoreClip => "zscore_clip",
            Self::Rank => "rank",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchCovModel {
    #[default]
    None,
    Diagonal,
    LedoitWolf,
    Sample,
    Ewma,
}

impl ResearchCovModel {
    pub fn parse(s: &str) -> Result<Self, LabError> {
        match s {
            "none" => Ok(Self::None),
            "diagonal" => Ok(Self::Diagonal),
            "ledoit_wolf" => Ok(Self::LedoitWolf),
            "sample" => Ok(Self::Sample),
            "ewma" => Ok(Self::Ewma),
            other => Err(LabError::Internal(format!(
                "unknown covariance model {other:?} (expected 'none', 'diagonal', 'ledoit_wolf', 'sample', or 'ewma')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Diagonal => "diagonal",
            Self::LedoitWolf => "ledoit_wolf",
            Self::Sample => "sample",
            Self::Ewma => "ewma",
        }
    }
}

/// Risk budget specification for `solver="erc"` / `solver="risk_budget"` (AF-127, AF-156).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskBudgetsSpec {
    Equal,
    EqualGroup,
    Field(String),
    Map(BTreeMap<String, f64>),
    GroupMap(BTreeMap<String, f64>),
    Vector(Vec<f64>),
}

/// Parse `rebalance_anchor` accepting both `YYYY-MM-DD` and `YYYYMMDD` (AF-143).
pub fn parse_rebalance_anchor_date(anchor: &str) -> Result<chrono::NaiveDate, LabError> {
    let trimmed = anchor.trim();
    chrono::NaiveDate::parse_from_str(trimmed, "%Y-%m-%d")
        .or_else(|_| chrono::NaiveDate::parse_from_str(trimmed, "%Y%m%d"))
        .map_err(|_| {
            LabError::Internal(format!(
                "BookSpec.rebalance_anchor must be YYYY-MM-DD or YYYYMMDD (got {anchor:?})"
            ))
        })
}

/// Normalize a valid `rebalance_anchor` (`YYYY-MM-DD` or `YYYYMMDD`) to `%Y-%m-%d` (AF-143).
pub fn normalize_rebalance_anchor(anchor: &str) -> Result<String, LabError> {
    let nd = parse_rebalance_anchor_date(anchor)?;
    Ok(nd.format("%Y-%m-%d").to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisqualifiedPolicy {
    #[default]
    ForceExit,
    Hold,
}

impl DisqualifiedPolicy {
    pub fn parse(s: &str) -> Result<Self, LabError> {
        match s {
            "force_exit" => Ok(Self::ForceExit),
            "hold" => Ok(Self::Hold),
            other => Err(LabError::Internal(format!(
                "unknown disqualified_policy {other:?} (expected 'force_exit' or 'hold')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ForceExit => "force_exit",
            Self::Hold => "hold",
        }
    }
}

/// Reusable, solver-agnostic optimizer specification backing `alfars.BookSpec`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResearchOptSpec {
    pub solver: ResearchOptSolver,
    pub mode: ResearchOptMode,
    pub mask_expr: Option<String>,
    pub alpha_transform: ResearchAlphaTransform,
    pub gamma: f64,
    pub covariance: ResearchCovModel,
    pub cov_lookback: usize,
    pub cov_min_obs: usize,
    /// AF-153: Exponential decay halflife in trading sessions for `covariance="ewma"`.
    #[serde(default = "default_cov_halflife")]
    pub cov_halflife: f64,
    /// AF-153: Variance-preserving diagonal shrinkage intensity in `[0.0, 1.0]` for `covariance="ewma"`.
    #[serde(default = "default_cov_diag_shrink")]
    pub cov_diag_shrink: f64,
    pub risk_aversion: f64,
    pub regularization_l2: f64,
    pub turnover_l1: f64,
    pub turnover_l2: f64,
    pub max_weight: f64,
    pub max_weight_expr: Option<String>,
    pub min_weight: Option<f64>,
    pub min_weight_expr: Option<String>,
    pub gross_limit: Option<f64>,
    #[serde(default)]
    pub gross_limit_expr: Option<String>,
    #[serde(default)]
    pub gross_limit_series: Option<Vec<f64>>,
    #[serde(default)]
    pub gross_limit_by_date: Option<BTreeMap<String, f64>>,
    pub adv_expr: Option<String>,
    pub aum: Option<f64>,
    pub adv_cap_frac: f64,
    pub group_field: Option<String>,
    pub group_map: Option<BTreeMap<String, i64>>,
    /// AF-156: Optional integer group ID -> original group label map (populated for string-valued `group` mappings).
    #[serde(default)]
    pub group_labels: Option<BTreeMap<i64, String>>,
    pub group_neutral: bool,
    pub max_group_weight: Option<f64>,
    pub style_exprs: Vec<String>,
    pub style_neutral: bool,
    pub style_bound_scalar: Option<f64>,
    pub style_bound_map: Option<BTreeMap<String, f64>>,
    pub benchmark_expr: Option<String>,
    pub benchmark_weights: Option<Vec<f64>>,
    /// AF-128: Penalize active risk `(w - w_b)^T Sigma (w - w_b)` & L2 around `w_b`.
    /// `None` resolves automatically to `benchmark_weights.is_some()`.
    #[serde(default)]
    pub active_risk: Option<bool>,
    /// AF-128: Optional per-asset active weight deviation cap `|w_i - w_{b,i}| <= delta`.
    #[serde(default)]
    pub max_active_weight: Option<f64>,
    /// AF-129: Optional net exposure bounds `(lo, hi)` in `mode == Signed` (mutually exclusive with `target_sum`).
    #[serde(default)]
    pub net_bounds: Option<(f64, f64)>,
    /// AF-127 / AF-156: Risk budget specification for `solver="risk_budget"` / `"erc"`.
    #[serde(default)]
    pub risk_budgets: Option<RiskBudgetsSpec>,
    pub max_turnover_1way: Option<f64>,
    pub min_pos_weight: f64,
    pub target_sum: Option<f64>,
    #[serde(default)]
    pub target_sum_expr: Option<String>,
    #[serde(default)]
    pub target_sum_series: Option<Vec<f64>>,
    #[serde(default)]
    pub target_sum_by_date: Option<BTreeMap<String, f64>>,
    #[serde(default = "default_rebalance_every")]
    pub rebalance_every: usize,
    #[serde(default)]
    pub rebalance_anchor: Option<String>,
    /// AF-154: Optional max-abs weight drift threshold triggering rebalance on cadence days.
    #[serde(default)]
    pub drift_band: Option<f64>,
    /// AF-154: Optional maximum trading sessions between full rebalances.
    #[serde(default)]
    pub max_hold_days: Option<usize>,
    pub ramp_daily_deploy: f64,
    pub disqualified_policy: DisqualifiedPolicy,
    pub solver_tol: f64,
    pub solver_max_iter: usize,
}

fn default_rebalance_every() -> usize {
    1
}

fn default_cov_halflife() -> f64 {
    60.0
}

fn default_cov_diag_shrink() -> f64 {
    0.10
}

impl Default for ResearchOptSpec {
    fn default() -> Self {
        Self {
            solver: ResearchOptSolver::Kkt,
            mode: ResearchOptMode::LongOnly,
            mask_expr: None,
            alpha_transform: ResearchAlphaTransform::None,
            gamma: 10.0,
            covariance: ResearchCovModel::None,
            cov_lookback: 60,
            cov_min_obs: 20,
            cov_halflife: default_cov_halflife(),
            cov_diag_shrink: default_cov_diag_shrink(),
            risk_aversion: 1.0,
            regularization_l2: 1e-4,
            turnover_l1: 0.0,
            turnover_l2: 0.0,
            max_weight: 0.05,
            max_weight_expr: None,
            min_weight: None,
            min_weight_expr: None,
            gross_limit: None,
            gross_limit_expr: None,
            gross_limit_series: None,
            gross_limit_by_date: None,
            adv_expr: None,
            aum: None,
            adv_cap_frac: 0.10,
            group_field: None,
            group_map: None,
            group_labels: None,
            group_neutral: false,
            max_group_weight: None,
            style_exprs: Vec::new(),
            style_neutral: false,
            style_bound_scalar: None,
            style_bound_map: None,
            benchmark_expr: None,
            benchmark_weights: None,
            active_risk: None,
            max_active_weight: None,
            net_bounds: None,
            risk_budgets: None,
            max_turnover_1way: None,
            min_pos_weight: 0.0,
            target_sum: None,
            target_sum_expr: None,
            target_sum_series: None,
            target_sum_by_date: None,
            rebalance_every: 1,
            rebalance_anchor: None,
            drift_band: None,
            max_hold_days: None,
            ramp_daily_deploy: 1.0,
            disqualified_policy: DisqualifiedPolicy::ForceExit,
            solver_tol: 1e-9,
            solver_max_iter: 200,
        }
    }
}

impl ResearchOptSpec {
    pub fn has_group(&self) -> bool {
        self.group_field.is_some() || self.group_map.is_some()
    }
    pub fn has_benchmark_in_spec(&self) -> bool {
        self.benchmark_expr.is_some() || self.benchmark_weights.is_some()
    }

    pub fn is_equal_weight_benchmark(&self) -> bool {
        self.benchmark_expr
            .as_deref()
            .is_some_and(|s| s.trim() == "equal_weight")
    }

    pub fn has_explicit_target_sum(&self) -> bool {
        self.target_sum.is_some()
            || self.target_sum_expr.is_some()
            || self.target_sum_series.is_some()
            || self.target_sum_by_date.is_some()
    }

    /// Normalize canonical fields in place (e.g. `YYYYMMDD` -> `YYYY-MM-DD` for `rebalance_anchor`).
    pub fn normalize(&mut self) -> Result<(), LabError> {
        if let Some(ref anchor) = self.rebalance_anchor {
            self.rebalance_anchor = Some(normalize_rebalance_anchor(anchor)?);
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), LabError> {
        self.validate_inner(false, false, false, false)
    }

    pub fn validate_with_extras(&self, extras: &ResearchOptExtras) -> Result<(), LabError> {
        self.validate_inner(
            extras.benchmark_plane.is_some(),
            extras.target_sum_plane.is_some(),
            extras.risk_budgets_plane.is_some(),
            !extras.style_planes.is_empty(),
        )
    }

    pub(crate) fn validate_inner(
        &self,
        has_external_benchmark: bool,
        has_external_target_sum: bool,
        has_external_risk_budgets: bool,
        has_external_styles: bool,
    ) -> Result<(), LabError> {
        let has_benchmark = self.has_benchmark_in_spec() || has_external_benchmark;
        let has_target_sum = self.has_explicit_target_sum() || has_external_target_sum;
        let has_styles = !self.style_exprs.is_empty() || has_external_styles;

        match self.solver {
            ResearchOptSolver::Kkt => {
                if self.mode != ResearchOptMode::LongOnly {
                    return Err(LabError::Internal(format!(
                        "solver='kkt' supports mode='long_only'; use solver='qp' for mode='{}'",
                        self.mode.as_str()
                    )));
                }
                if !self.gamma.is_finite() || self.gamma <= 0.0 {
                    return Err(LabError::Internal(format!(
                        "BookSpec.gamma must be finite > 0 (got {})",
                        self.gamma
                    )));
                }
                if self.covariance != ResearchCovModel::None {
                    return Err(LabError::Internal(
                        "covariance risk models require solver='qp', 'erc', or 'risk_budget'"
                            .into(),
                    ));
                }
                if self.group_neutral || self.style_neutral || has_styles {
                    return Err(LabError::Internal(
                        "group_neutral / style_neutral / styles require solver='qp'".into(),
                    ));
                }
                if self.active_risk == Some(true) || self.max_active_weight.is_some() {
                    return Err(LabError::Internal(
                        "active_risk / max_active_weight require solver='qp'".into(),
                    ));
                }
                if self.risk_budgets.is_some() || has_external_risk_budgets {
                    return Err(LabError::Internal(
                        "risk_budgets is only valid for solver='risk_budget' or 'erc'".into(),
                    ));
                }
            }
            ResearchOptSolver::Qp => {
                if self.risk_budgets.is_some() || has_external_risk_budgets {
                    return Err(LabError::Internal(
                        "risk_budgets is only valid for solver='risk_budget' or 'erc'".into(),
                    ));
                }
            }
            ResearchOptSolver::Erc | ResearchOptSolver::RiskBudget => {
                if self.mode != ResearchOptMode::LongOnly {
                    return Err(LabError::Internal(format!(
                        "solver='{}' requires mode='long_only' (got mode='{}')",
                        self.solver.as_str(),
                        self.mode.as_str()
                    )));
                }
                if self.covariance == ResearchCovModel::None {
                    return Err(LabError::Internal(format!(
                        "solver='{}' requires covariance='diagonal', 'ledoit_wolf', 'sample', or 'ewma'",
                        self.solver.as_str()
                    )));
                }
                if self.turnover_l1 > 0.0 {
                    return Err(LabError::Internal(format!(
                        "solver='{}' does not support turnover_l1 > 0",
                        self.solver.as_str()
                    )));
                }
                if self.group_neutral {
                    return Err(LabError::Internal(format!(
                        "solver='{}' does not support group_neutral",
                        self.solver.as_str()
                    )));
                }
                if self.style_neutral || has_styles {
                    return Err(LabError::Internal(format!(
                        "solver='{}' does not support styles / style_neutral",
                        self.solver.as_str()
                    )));
                }
                if self.active_risk == Some(true) || self.max_active_weight.is_some() {
                    return Err(LabError::Internal(format!(
                        "solver='{}' does not support active_risk / max_active_weight",
                        self.solver.as_str()
                    )));
                }
                if self.solver == ResearchOptSolver::Erc
                    && (has_external_risk_budgets
                        || self
                            .risk_budgets
                            .as_ref()
                            .is_some_and(|rb| !matches!(rb, RiskBudgetsSpec::Equal)))
                {
                    return Err(LabError::Internal(
                        "non-equal risk_budgets require solver='risk_budget' (not solver='erc')"
                            .into(),
                    ));
                }
                if let Some(ref rb) = self.risk_budgets {
                    match rb {
                        RiskBudgetsSpec::Equal => {}
                        RiskBudgetsSpec::EqualGroup => {
                            if !self.has_group() {
                                return Err(LabError::Internal(
                                    "risk_budgets='equal_group' / group_risk_budgets requires group= to be specified"
                                        .into(),
                                ));
                            }
                        }
                        RiskBudgetsSpec::Field(expr) => {
                            if expr.trim().is_empty() {
                                return Err(LabError::Internal(
                                    "BookSpec.risk_budgets field expression must be non-empty"
                                        .into(),
                                ));
                            }
                        }
                        RiskBudgetsSpec::Map(m) => {
                            if m.values().any(|v| v.is_finite() && *v < 0.0) {
                                return Err(LabError::Internal(
                                    "BookSpec.risk_budgets map values must be >= 0".into(),
                                ));
                            }
                            if !m.values().any(|v| v.is_finite() && *v > 0.0) {
                                return Err(LabError::Internal(
                                    "BookSpec.risk_budgets map must contain at least one finite > 0 budget".into(),
                                ));
                            }
                        }
                        RiskBudgetsSpec::GroupMap(m) => {
                            if !self.has_group() {
                                return Err(LabError::Internal(
                                    "risk_budgets='equal_group' / group_risk_budgets requires group= to be specified"
                                        .into(),
                                ));
                            }
                            if m.values().any(|v| !v.is_finite() || *v < 0.0) {
                                return Err(LabError::Internal(
                                    "BookSpec.group_risk_budgets values must be finite >= 0".into(),
                                ));
                            }
                            if !m.values().any(|v| *v > 0.0) {
                                return Err(LabError::Internal(
                                    "BookSpec.group_risk_budgets must contain at least one finite > 0 budget"
                                        .into(),
                                ));
                            }
                        }
                        RiskBudgetsSpec::Vector(v) => {
                            if v.iter().any(|x| x.is_finite() && *x < 0.0) {
                                return Err(LabError::Internal(
                                    "BookSpec.risk_budgets vector entries must be >= 0".into(),
                                ));
                            }
                            if !v.iter().any(|x| x.is_finite() && *x > 0.0) {
                                return Err(LabError::Internal(
                                    "BookSpec.risk_budgets vector must contain at least one finite > 0 budget".into(),
                                ));
                            }
                        }
                    }
                }
            }
        }

        if let Some(delta) = self.max_active_weight {
            if !delta.is_finite() || delta <= 0.0 {
                return Err(LabError::Internal(format!(
                    "BookSpec.max_active_weight must be finite > 0 (got {delta})"
                )));
            }
            if !has_benchmark {
                return Err(LabError::Internal(
                    "BookSpec.max_active_weight requires benchmark_weights to be set".into(),
                ));
            }
        }

        if let Some((lo, hi)) = self.net_bounds {
            if self.mode != ResearchOptMode::Signed {
                return Err(LabError::Internal(format!(
                    "BookSpec.net_bounds is only valid in mode='signed' (got mode='{}')",
                    self.mode.as_str()
                )));
            }
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(LabError::Internal(format!(
                    "BookSpec.net_bounds must be finite with lo <= hi (got ({lo}, {hi}))"
                )));
            }
            if has_target_sum {
                return Err(LabError::Internal(
                    "BookSpec.net_bounds and target_sum are mutually exclusive in mode='signed'"
                        .into(),
                ));
            }
        }

        if !self.risk_aversion.is_finite()
            || self.risk_aversion < 0.0
            || !self.regularization_l2.is_finite()
            || self.regularization_l2 < 0.0
            || !self.turnover_l1.is_finite()
            || self.turnover_l1 < 0.0
            || !self.turnover_l2.is_finite()
            || self.turnover_l2 < 0.0
        {
            return Err(LabError::Internal(
                "BookSpec risk/regularization/turnover penalties must be finite non-negative"
                    .into(),
            ));
        }
        if !self.max_weight.is_finite() || self.max_weight <= 0.0 {
            return Err(LabError::Internal(format!(
                "BookSpec.max_weight must be finite > 0 (got {})",
                self.max_weight
            )));
        }
        if let Some(mw) = self.min_weight
            && !mw.is_finite()
        {
            return Err(LabError::Internal(
                "BookSpec.min_weight must be finite".into(),
            ));
        }
        if let Some(cap) = self.max_group_weight
            && (!cap.is_finite() || cap <= 0.0)
        {
            return Err(LabError::Internal(format!(
                "BookSpec.max_group_weight must be finite > 0 (got {cap})"
            )));
        }
        if let Some(to) = self.max_turnover_1way
            && (!to.is_finite() || to < 0.0)
        {
            return Err(LabError::Internal(format!(
                "BookSpec.max_turnover_1way must be finite >= 0 (got {to})"
            )));
        }
        if !self.min_pos_weight.is_finite() || self.min_pos_weight < 0.0 {
            return Err(LabError::Internal(
                "BookSpec.min_pos_weight must be finite >= 0".into(),
            ));
        }
        if !self.ramp_daily_deploy.is_finite() || self.ramp_daily_deploy <= 0.0 {
            return Err(LabError::Internal(
                "BookSpec.ramp_daily_deploy must be finite > 0".into(),
            ));
        }
        if self.cov_min_obs < 2 || self.cov_lookback < self.cov_min_obs {
            return Err(LabError::Internal(
                "BookSpec requires cov_lookback >= cov_min_obs >= 2".into(),
            ));
        }
        if !self.cov_halflife.is_finite() || self.cov_halflife <= 0.0 {
            return Err(LabError::Internal(
                "BookSpec.cov_halflife must be finite > 0".into(),
            ));
        }
        if !self.cov_diag_shrink.is_finite() || !(0.0..=1.0).contains(&self.cov_diag_shrink) {
            return Err(LabError::Internal(
                "BookSpec.cov_diag_shrink must be in [0.0, 1.0]".into(),
            ));
        }
        if !self.solver_tol.is_finite() || self.solver_tol <= 0.0 || self.solver_max_iter == 0 {
            return Err(LabError::Internal(
                "BookSpec requires solver_tol > 0 and solver_max_iter > 0".into(),
            ));
        }
        if let Some(aum) = self.aum
            && (!aum.is_finite() || aum <= 0.0)
        {
            return Err(LabError::Internal("BookSpec.aum must be finite > 0".into()));
        }
        if !self.adv_cap_frac.is_finite() || self.adv_cap_frac <= 0.0 {
            return Err(LabError::Internal(
                "BookSpec.adv_cap_frac must be finite > 0".into(),
            ));
        }
        if self.rebalance_every == 0 {
            return Err(LabError::Internal(
                "BookSpec.rebalance_every must be >= 1".into(),
            ));
        }
        if let Some(ref anchor) = self.rebalance_anchor {
            let _ = parse_rebalance_anchor_date(anchor)?;
        }
        if let Some(db) = self.drift_band
            && (!db.is_finite() || db < 0.0)
        {
            return Err(LabError::Internal(
                "BookSpec.drift_band must be finite >= 0.0".into(),
            ));
        }
        if let Some(mhd) = self.max_hold_days
            && mhd == 0
        {
            return Err(LabError::Internal(
                "BookSpec.max_hold_days must be >= 1".into(),
            ));
        }
        if let Some(ref series) = self.target_sum_series
            && series.iter().any(|v| !v.is_finite())
        {
            return Err(LabError::Internal(
                "BookSpec.target_sum sequence entries must be finite".into(),
            ));
        }
        if let Some(ref map) = self.target_sum_by_date
            && map.values().any(|v| !v.is_finite())
        {
            return Err(LabError::Internal(
                "BookSpec.target_sum mapping values must be finite".into(),
            ));
        }
        if let Some(ref series) = self.gross_limit_series
            && series.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(LabError::Internal(
                "BookSpec.gross_limit sequence entries must be finite >= 0".into(),
            ));
        }
        if let Some(ref map) = self.gross_limit_by_date
            && map.values().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(LabError::Internal(
                "BookSpec.gross_limit mapping values must be finite >= 0".into(),
            ));
        }
        Ok(())
    }

    pub fn effective_target_sum(&self) -> f64 {
        self.target_sum.unwrap_or(match self.mode {
            ResearchOptMode::LongOnly => 1.0,
            ResearchOptMode::MarketNeutral | ResearchOptMode::Signed => 0.0,
        })
    }
}

/// Pre-aligned `(dates, instruments)` signal matrix input (strictly `lag_sessions == 1`).
#[derive(Debug, Clone)]
pub struct ResearchSignalInput {
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub symbols: Vec<String>,
    pub values: Vec<f64>,
    pub valid_mask: Vec<bool>,
    pub outside_participation: Option<Vec<bool>>,
    pub lag_sessions: u8,
}

/// Pre-aligned lagged plane `(dates, instruments)` extracted from a `Factor` object.
#[derive(Debug, Clone)]
pub struct LaggedPlaneInput {
    pub name: String,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub values: Vec<f64>,
    pub lag_sessions: u8,
}

/// Optional pre-evaluated `Factor` overrides supplied alongside `ResearchOptSpec`.
#[derive(Debug, Clone, Default)]
pub struct ResearchOptExtras {
    pub mask_plane: Option<LaggedPlaneInput>,
    pub max_weight_plane: Option<LaggedPlaneInput>,
    pub min_weight_plane: Option<LaggedPlaneInput>,
    pub adv_plane: Option<LaggedPlaneInput>,
    pub style_planes: Vec<LaggedPlaneInput>,
    pub benchmark_plane: Option<LaggedPlaneInput>,
    pub risk_budgets_plane: Option<LaggedPlaneInput>,
    pub target_sum_plane: Option<LaggedPlaneInput>,
    pub gross_limit_plane: Option<LaggedPlaneInput>,
}

/// Daily per-session optimizer diagnostics exposed via `OptResult.diagnostics`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptDiagnostics {
    pub dates: Vec<String>,
    pub n_holdings: Vec<usize>,
    pub turnover_1way: Vec<f64>,
    pub turnover_2way: Vec<f64>,
    pub cash_weight: Vec<f64>,
    pub max_weight: Vec<f64>,
    pub min_pos_weight: Vec<f64>,
    pub max_group_weight: Vec<f64>,
    pub solver_status: Vec<String>,
    pub max_constraint_residual: Vec<f64>,
}

/// Aggregate summary metrics exposed via `OptResult.summary`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptSummary {
    pub avg_daily_turnover_1way: f64,
    pub avg_rebalance_turnover_1way: f64,
    pub max_daily_turnover_1way: f64,
    pub avg_holdings: f64,
    pub max_group_weight: f64,
    pub infeasible_days: usize,
    pub elapsed_ms: f64,
    pub n_dates: usize,
    pub n_instruments: usize,
}

/// Standalone decoupled optimization output backing `alfars.OptResult`.
#[derive(Debug, Clone)]
pub struct ResearchOptResult {
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub symbols: Vec<String>,
    pub values: Vec<f64>,
    pub lag_sessions: u8,
    pub solver: String,
    pub mode: String,
    pub fingerprint: String,
    pub diagnostics: OptDiagnostics,
    pub summary: OptSummary,
}

/// Closed-loop drifted-weight account backtest output.
#[derive(Debug, Clone)]
pub struct ClosedLoopBacktestResult {
    pub report: ExplicitWeightsReport,
    pub symbols: Vec<String>,
    pub weights: Vec<f64>,
    pub opt_diagnostics: OptDiagnostics,
    pub opt_summary: OptSummary,
}

fn align_lagged_plane(
    plane: &LaggedPlaneInput,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    role: &str,
) -> Result<Vec<f64>, LabError> {
    if plane.lag_sessions != 1 {
        return Err(LabError::Lookahead {
            detail: format!(
                "Opt {role} Factor must have lag_sessions == 1, got {}",
                plane.lag_sessions
            ),
        });
    }
    let n_dates = dates.len();
    let n_assets = instruments.len();
    let src_d: HashMap<TradingDate, usize> = plane
        .dates
        .iter()
        .copied()
        .enumerate()
        .map(|(i, d)| (d, i))
        .collect();
    let src_i: HashMap<InstrumentId, usize> = plane
        .instruments
        .iter()
        .copied()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let src_cols = plane.instruments.len();
    let mut out = vec![f64::NAN; n_dates * n_assets];
    for (t, d) in dates.iter().enumerate() {
        let Some(&sr) = src_d.get(d) else {
            continue;
        };
        for (a, id) in instruments.iter().enumerate() {
            if let Some(&sc) = src_i.get(id) {
                out[t * n_assets + a] = plane.values[sr * src_cols + sc];
            }
        }
    }
    Ok(out)
}

/// Evaluate a field or Expr DSL expression strictly lagged by 1 session (`out[t] = raw[t - 1]`).
pub(crate) fn eval_lagged_expr_aligned(
    lab: &mut AlfarsLab,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    expr: &str,
    max_bytes: u64,
    max_threads: Option<usize>,
) -> Result<Vec<f64>, LabError> {
    let trimmed = expr.trim();
    let raw = if let Some(chain) = lab.field_universe_chain(trimmed) {
        for def in &chain {
            reject_label_only_ops(&def.expr)?;
        }
        crate::factor_matrix::eval_universe_mask_matrix(lab, trimmed, max_bytes, max_threads)?
    } else {
        reject_label_only_ops(trimmed)?;
        eval_raw_factor_matrix(
            lab,
            trimmed,
            "long",
            None,
            None,
            "CN",
            max_bytes,
            max_threads,
        )?
    };
    let n_dates = dates.len();
    let n_assets = instruments.len();
    let raw_d: HashMap<TradingDate, usize> = raw
        .dates
        .iter()
        .copied()
        .enumerate()
        .map(|(i, d)| (d, i))
        .collect();
    let raw_i: HashMap<InstrumentId, usize> = raw
        .instruments
        .iter()
        .copied()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let raw_cols = raw.instruments.len();
    let mut lagged = vec![f64::NAN; n_dates * n_assets];
    for t in 1..n_dates {
        let Some(&sr) = raw_d.get(&dates[t - 1]) else {
            continue;
        };
        for (a, id) in instruments.iter().enumerate() {
            if let Some(&sc) = raw_i.get(id) {
                lagged[t * n_assets + a] = raw.values[sr * raw_cols + sc];
            }
        }
    }
    Ok(lagged)
}

/// Evaluate unlagged `close` prices aligned to `(dates, instruments)` strictly <= cutoff,
/// then compute daily close-to-close returns (`ret[s] = close[s]/close[s-1] - 1` for `s >= 1`).
/// When solving day `t`, only rows `s < t` (strictly `<= dates[t - 1]`) are ever accessed.
fn load_daily_returns_matrix(
    lab: &mut AlfarsLab,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    max_bytes: u64,
    max_threads: Option<usize>,
) -> Result<Vec<f64>, LabError> {
    let raw = eval_raw_factor_matrix(
        lab,
        "close",
        "long",
        None,
        None,
        "CN",
        max_bytes,
        max_threads,
    )?;
    let n_dates = dates.len();
    let n_assets = instruments.len();
    let raw_d: HashMap<TradingDate, usize> = raw
        .dates
        .iter()
        .copied()
        .enumerate()
        .map(|(i, d)| (d, i))
        .collect();
    let raw_i: HashMap<InstrumentId, usize> = raw
        .instruments
        .iter()
        .copied()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let raw_cols = raw.instruments.len();
    let mut closes = vec![f64::NAN; n_dates * n_assets];
    for (t, d) in dates.iter().enumerate() {
        let Some(&sr) = raw_d.get(d) else {
            continue;
        };
        for (a, id) in instruments.iter().enumerate() {
            if let Some(&sc) = raw_i.get(id) {
                closes[t * n_assets + a] = raw.values[sr * raw_cols + sc];
            }
        }
    }
    let mut rets = vec![f64::NAN; n_dates * n_assets];
    for t in 1..n_dates {
        for a in 0..n_assets {
            let p0 = closes[(t - 1) * n_assets + a];
            let p1 = closes[t * n_assets + a];
            if p0.is_finite() && p0 > 0.0 && p1.is_finite() && p1 > 0.0 {
                rets[t * n_assets + a] = p1 / p0 - 1.0;
            }
        }
    }
    Ok(rets)
}

struct PreparedOptContext {
    mask: Option<Vec<bool>>,
    max_w_plane: Option<Vec<f64>>,
    min_w_plane: Option<Vec<f64>>,
    adv_plane: Option<Vec<f64>>,
    group_plane: Option<Vec<i64>>,
    group_static: Option<Vec<i64>>,
    style_planes: Vec<(String, Vec<f64>)>,
    style_bounds_vec: Option<Vec<f64>>,
    benchmark_plane: Option<Vec<f64>>,
    benchmark_equal_weight: bool,
    risk_budgets_plane: Option<Vec<f64>>,
    risk_budgets_static: Option<Vec<f64>>,
    returns_plane: Option<Vec<f64>>,
    target_sum_by_t: Option<Vec<f64>>,
    gross_limit_by_t: Option<Vec<f64>>,
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn preload_bare_lagged_fields(
    lab: &mut AlfarsLab,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    symbols: &[String],
    candidate_exprs: &[&str],
    need_close_returns: bool,
    cutoff: Timestamp,
    max_bytes: u64,
    max_threads: Option<usize>,
) -> Result<(HashMap<String, Vec<f64>>, Option<Vec<f64>>), LabError> {
    let mut lagged_map = HashMap::new();
    if dates.is_empty() || instruments.is_empty() {
        return Ok((lagged_map, None));
    }
    let resolved_exprs: Vec<(&str, String)> = candidate_exprs
        .iter()
        .filter_map(|&raw| {
            let trimmed = raw.trim();
            if let Some(def) = lab.field_universe_def(trimmed) {
                if def.parent.is_some() {
                    return None;
                }
                return Some((raw, def.expr.clone()));
            }
            Some((raw, trimmed.to_string()))
        })
        .collect();

    let Some(env) = lab.data_env.as_mut() else {
        return Ok((lagged_map, None));
    };
    for (instrument, symbol) in instruments.iter().zip(symbols) {
        env.env
            .symbol_ids
            .entry(instrument.as_u64())
            .or_insert_with(|| symbol.clone());
    }
    let Ok(market_dataset) = resolve_market_dataset(&env.env) else {
        return Ok((lagged_map, None));
    };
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

    let mut bare_cols: Vec<String> = Vec::new();
    for (_, eff) in &resolved_exprs {
        if dataset_fields.contains(eff) && !bare_cols.iter().any(|c| c == eff) {
            bare_cols.push(eff.clone());
        }
    }
    let has_adj_factor = dataset_fields.contains("adj_factor");
    let can_load_close = need_close_returns && dataset_fields.contains("close");
    if can_load_close {
        if !bare_cols.iter().any(|c| c == "close") {
            bare_cols.push("close".to_string());
        }
        if has_adj_factor && !bare_cols.iter().any(|c| c == "adj_factor") {
            bare_cols.push("adj_factor".to_string());
        }
    }
    if bare_cols.is_empty() {
        return Ok((lagged_map, None));
    }

    let first_date = Date::try_from(dates[0])
        .map_err(|e| LabError::Internal(format!("opt preload start date invalid: {e}")))?;
    let last_date = Date::try_from(dates[dates.len() - 1])
        .map_err(|e| LabError::Internal(format!("opt preload end date invalid: {e}")))?;
    let window = DateRange::new(first_date, last_date)
        .ok_or_else(|| LabError::Internal("opt preload window invalid".into()))?;
    materialize_dataset_columns_on_demand(
        env,
        &market_dataset,
        window,
        &bare_cols,
        None,
        Some(max_bytes),
        max_threads,
    )?;
    let calendar = env
        .env
        .bound_calendar()
        .map_err(|e| LabError::Internal(format!("opt calendar: {e:?}")))?
        .clone();
    let rctx = ResearchCtx::new(ResearchCutoff::at(cutoff), 0);
    let n_dates = dates.len();
    let n_assets = instruments.len();

    let mut extracted_eff: HashMap<String, Vec<f64>> = HashMap::new();
    for (_, eff) in &resolved_exprs {
        if !dataset_fields.contains(eff) || extracted_eff.contains_key(eff) {
            continue;
        }
        let panel = factor_market_role(
            env,
            &calendar,
            rctx,
            dates,
            instruments,
            eff,
            PanelPriceBasis::Raw,
            None,
            "research-opt-field.v1",
            max_bytes,
        )?;
        let raw = panel
            .core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("opt field {eff:?} channel: {e:?}")))?;
        let mut lagged = vec![f64::NAN; n_dates * n_assets];
        for t in 1..n_dates {
            let src = (t - 1) * n_assets;
            let dst = t * n_assets;
            lagged[dst..dst + n_assets].copy_from_slice(&raw[src..src + n_assets]);
        }
        extracted_eff.insert(eff.clone(), lagged);
    }
    for (raw_key, eff) in resolved_exprs {
        if let Some(plane) = extracted_eff.get(&eff) {
            lagged_map.insert(raw_key.to_string(), plane.clone());
        }
    }

    let returns_plane = if can_load_close {
        let basis = if has_adj_factor {
            PanelPriceBasis::BackwardAdjusted {
                anchor: alfars_data::AdjustmentAnchor::FirstValid,
            }
        } else {
            PanelPriceBasis::Raw
        };
        let panel = factor_market_role(
            env,
            &calendar,
            rctx,
            dates,
            instruments,
            "close",
            basis,
            None,
            "research-opt-close.v1",
            max_bytes,
        )?;
        let closes = panel
            .core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("opt close channel: {e:?}")))?;
        let mut rets = vec![f64::NAN; n_dates * n_assets];
        for t in 1..n_dates {
            for a in 0..n_assets {
                let p0 = closes[(t - 1) * n_assets + a];
                let p1 = closes[t * n_assets + a];
                if p0.is_finite() && p0 > 0.0 && p1.is_finite() && p1 > 0.0 {
                    rets[t * n_assets + a] = p1 / p0 - 1.0;
                }
            }
        }
        Some(rets)
    } else {
        None
    };

    Ok((lagged_map, returns_plane))
}

#[allow(clippy::too_many_arguments)]
fn prepare_opt_context(
    lab: &mut AlfarsLab,
    signal: &ResearchSignalInput,
    spec: &ResearchOptSpec,
    extras: &ResearchOptExtras,
    cutoff: Timestamp,
    max_bytes: u64,
    max_threads: Option<usize>,
) -> Result<PreparedOptContext, LabError> {
    let dates = &signal.dates;
    let instruments = &signal.instruments;
    let n_dates = dates.len();
    let n_assets = instruments.len();

    let mut candidate_exprs: Vec<&str> = Vec::new();
    if extras.mask_plane.is_none()
        && let Some(ref e) = spec.mask_expr
    {
        candidate_exprs.push(e.as_str());
    }
    if extras.max_weight_plane.is_none()
        && let Some(ref e) = spec.max_weight_expr
    {
        candidate_exprs.push(e.as_str());
    }
    if extras.min_weight_plane.is_none()
        && let Some(ref e) = spec.min_weight_expr
    {
        candidate_exprs.push(e.as_str());
    }
    if extras.adv_plane.is_none()
        && let Some(ref e) = spec.adv_expr
    {
        candidate_exprs.push(e.as_str());
    }
    if spec.group_map.is_none()
        && let Some(ref e) = spec.group_field
    {
        candidate_exprs.push(e.as_str());
    }
    for e in &spec.style_exprs {
        candidate_exprs.push(e.as_str());
    }
    if extras.benchmark_plane.is_none()
        && let Some(ref e) = spec.benchmark_expr
        && e.trim() != "equal_weight"
    {
        candidate_exprs.push(e.as_str());
    }
    if extras.risk_budgets_plane.is_none()
        && let Some(RiskBudgetsSpec::Field(ref e)) = spec.risk_budgets
    {
        candidate_exprs.push(e.as_str());
    }
    if extras.target_sum_plane.is_none()
        && let Some(ref e) = spec.target_sum_expr
    {
        candidate_exprs.push(e.as_str());
    }
    if extras.gross_limit_plane.is_none()
        && let Some(ref e) = spec.gross_limit_expr
    {
        candidate_exprs.push(e.as_str());
    }

    let need_returns = spec.covariance != ResearchCovModel::None
        || spec.rebalance_every > 1
        || spec.drift_band.is_some()
        || spec.max_hold_days.is_some();
    let (mut preloaded, preloaded_rets) = preload_bare_lagged_fields(
        lab,
        dates,
        instruments,
        &signal.symbols,
        &candidate_exprs,
        need_returns,
        cutoff,
        max_bytes,
        max_threads,
    )?;

    let mut resolve_expr_plane = |lab: &mut AlfarsLab, expr: &str| -> Result<Vec<f64>, LabError> {
        if let Some(p) = preloaded.remove(expr) {
            Ok(p)
        } else {
            eval_lagged_expr_aligned(lab, dates, instruments, expr, max_bytes, max_threads)
        }
    };

    let mask = if let Some(ref mp) = extras.mask_plane {
        let aligned = align_lagged_plane(mp, dates, instruments, "mask")?;
        Some(
            aligned
                .into_iter()
                .map(|v| v.is_finite() && v > 0.0)
                .collect(),
        )
    } else if let Some(ref expr) = spec.mask_expr {
        let lagged = resolve_expr_plane(lab, expr)?;
        Some(
            lagged
                .into_iter()
                .map(|v| v.is_finite() && v != 0.0)
                .collect(),
        )
    } else {
        None
    };

    let max_w_plane = if let Some(ref p) = extras.max_weight_plane {
        Some(align_lagged_plane(p, dates, instruments, "max_weight")?)
    } else if let Some(ref expr) = spec.max_weight_expr {
        Some(resolve_expr_plane(lab, expr)?)
    } else {
        None
    };

    let min_w_plane = if let Some(ref p) = extras.min_weight_plane {
        Some(align_lagged_plane(p, dates, instruments, "min_weight")?)
    } else if let Some(ref expr) = spec.min_weight_expr {
        Some(resolve_expr_plane(lab, expr)?)
    } else {
        None
    };

    let adv_plane = if let Some(ref p) = extras.adv_plane {
        Some(align_lagged_plane(p, dates, instruments, "adv")?)
    } else if let Some(ref expr) = spec.adv_expr {
        Some(resolve_expr_plane(lab, expr)?)
    } else {
        None
    };

    let (group_plane, group_static) = if let Some(ref gmap) = spec.group_map {
        let static_ids: Vec<i64> = signal
            .symbols
            .iter()
            .map(|sym| *gmap.get(sym).unwrap_or(&-1))
            .collect();
        (None, Some(static_ids))
    } else if let Some(ref gfield) = spec.group_field {
        let lagged = resolve_expr_plane(lab, gfield)?;
        let ids: Vec<i64> = lagged
            .into_iter()
            .map(|v| if v.is_finite() { v.round() as i64 } else { -1 })
            .collect();
        (Some(ids), None)
    } else {
        (None, None)
    };

    let mut style_planes = Vec::new();
    for expr in &spec.style_exprs {
        let lagged = resolve_expr_plane(lab, expr)?;
        style_planes.push((expr.clone(), lagged));
    }
    for sp in &extras.style_planes {
        let aligned = align_lagged_plane(sp, dates, instruments, "style")?;
        style_planes.push((sp.name.clone(), aligned));
    }

    let style_bounds_vec = if !style_planes.is_empty() && !spec.style_neutral {
        if let Some(ref bmap) = spec.style_bound_map {
            let mut v = Vec::with_capacity(style_planes.len());
            for (name, _) in &style_planes {
                let b = bmap.get(name).copied().ok_or_else(|| {
                    LabError::Internal(format!("style_bounds missing entry for style {name:?}"))
                })?;
                if !b.is_finite() || b < 0.0 {
                    return Err(LabError::Internal(format!(
                        "style_bounds[{name:?}] must be finite >= 0 (got {b})"
                    )));
                }
                v.push(b);
            }
            Some(v)
        } else if let Some(s) = spec.style_bound_scalar {
            if !s.is_finite() || s < 0.0 {
                return Err(LabError::Internal(format!(
                    "style_bounds must be finite >= 0 (got {s})"
                )));
            }
            Some(vec![s; style_planes.len()])
        } else {
            None
        }
    } else {
        None
    };

    let (benchmark_plane, benchmark_equal_weight) = if let Some(ref p) = extras.benchmark_plane {
        (
            Some(align_lagged_plane(
                p,
                dates,
                instruments,
                "benchmark_weights",
            )?),
            false,
        )
    } else if spec.is_equal_weight_benchmark() {
        (None, true)
    } else if let Some(ref expr) = spec.benchmark_expr {
        (Some(resolve_expr_plane(lab, expr)?), false)
    } else if let Some(ref bw) = spec.benchmark_weights {
        if bw.len() != n_assets {
            return Err(LabError::Internal(format!(
                "benchmark_weights length {} != n_assets ({n_assets})",
                bw.len()
            )));
        }
        // AF-057: positional benchmark_weights follow canonical lexicographical symbol order;
        // remap into signal.symbols's internal order when unsorted.
        let aligned_bw = remap_canonical_1d(bw, &signal.symbols);
        let mut flat = Vec::with_capacity(n_dates * n_assets);
        for _ in 0..n_dates {
            flat.extend_from_slice(&aligned_bw);
        }
        (Some(flat), false)
    } else {
        (None, false)
    };

    let (risk_budgets_plane, risk_budgets_static) = if let Some(ref p) = extras.risk_budgets_plane {
        (
            Some(align_lagged_plane(p, dates, instruments, "risk_budgets")?),
            None,
        )
    } else {
        match &spec.risk_budgets {
            Some(RiskBudgetsSpec::Field(expr)) => (Some(resolve_expr_plane(lab, expr)?), None),
            Some(RiskBudgetsSpec::Map(map)) => {
                let static_rb: Vec<f64> = signal
                    .symbols
                    .iter()
                    .map(|sym| map.get(sym).copied().unwrap_or(0.0))
                    .collect();
                (None, Some(static_rb))
            }
            Some(RiskBudgetsSpec::Vector(vec)) => {
                if vec.len() != n_assets {
                    return Err(LabError::Internal(format!(
                        "risk_budgets length {} != n_assets ({n_assets})",
                        vec.len()
                    )));
                }
                (None, Some(remap_canonical_1d(vec, &signal.symbols)))
            }
            Some(
                RiskBudgetsSpec::Equal | RiskBudgetsSpec::EqualGroup | RiskBudgetsSpec::GroupMap(_),
            )
            | None => (None, None),
        }
    };

    let returns_plane = if need_returns {
        if let Some(r) = preloaded_rets {
            Some(r)
        } else {
            load_daily_returns_matrix(lab, dates, instruments, max_bytes, max_threads).ok()
        }
    } else {
        None
    };

    // AF-042: resolve optional time-varying target_sum & gross_limit per signal date.
    let collapse_plane_to_series =
        |plane: &[f64], default_val: f64, label: &str| -> Result<Vec<f64>, LabError> {
            let mut out = Vec::with_capacity(n_dates);
            for t in 0..n_dates {
                let row = &plane[t * n_assets..(t + 1) * n_assets];
                let mut sum = 0.0;
                let mut cnt = 0usize;
                for &v in row {
                    if v.is_finite() {
                        sum += v;
                        cnt += 1;
                    }
                }
                let val = if cnt > 0 {
                    sum / (cnt as f64)
                } else {
                    default_val
                };
                if !val.is_finite() {
                    return Err(LabError::Internal(format!(
                        "BookSpec.{label} evaluated to non-finite value at t={t}"
                    )));
                }
                out.push(val);
            }
            Ok(out)
        };

    let target_sum_default = spec.effective_target_sum();
    let target_sum_by_t = if let Some(ref p) = extras.target_sum_plane {
        let aligned = align_lagged_plane(p, dates, instruments, "target_sum")?;
        Some(collapse_plane_to_series(
            &aligned,
            target_sum_default,
            "target_sum",
        )?)
    } else if let Some(ref expr) = spec.target_sum_expr {
        let lagged = resolve_expr_plane(lab, expr)?;
        Some(collapse_plane_to_series(
            &lagged,
            target_sum_default,
            "target_sum",
        )?)
    } else if let Some(ref series) = spec.target_sum_series {
        if series.len() == n_dates {
            Some(series.clone())
        } else {
            return Err(LabError::Internal(format!(
                "BookSpec.target_sum sequence length {} != signal dates length ({n_dates})",
                series.len()
            )));
        }
    } else if let Some(ref map) = spec.target_sum_by_date {
        let mut out = Vec::with_capacity(n_dates);
        for &d in dates {
            let ds = Date::try_from(d)
                .map(format_ymd)
                .unwrap_or_else(|_| format!("day-{}", d.days()));
            out.push(map.get(&ds).copied().unwrap_or(target_sum_default));
        }
        Some(out)
    } else {
        None
    };

    let gross_limit_default = spec.gross_limit.unwrap_or(2.0);
    let gross_limit_by_t = if let Some(ref p) = extras.gross_limit_plane {
        let aligned = align_lagged_plane(p, dates, instruments, "gross_limit")?;
        Some(collapse_plane_to_series(
            &aligned,
            gross_limit_default,
            "gross_limit",
        )?)
    } else if let Some(ref expr) = spec.gross_limit_expr {
        let lagged = resolve_expr_plane(lab, expr)?;
        Some(collapse_plane_to_series(
            &lagged,
            gross_limit_default,
            "gross_limit",
        )?)
    } else if let Some(ref series) = spec.gross_limit_series {
        if series.len() == n_dates {
            Some(series.clone())
        } else {
            return Err(LabError::Internal(format!(
                "BookSpec.gross_limit sequence length {} != signal dates length ({n_dates})",
                series.len()
            )));
        }
    } else if let Some(ref map) = spec.gross_limit_by_date {
        let mut out = Vec::with_capacity(n_dates);
        for &d in dates {
            let ds = Date::try_from(d)
                .map(format_ymd)
                .unwrap_or_else(|_| format!("day-{}", d.days()));
            out.push(map.get(&ds).copied().unwrap_or(gross_limit_default));
        }
        Some(out)
    } else {
        None
    };

    Ok(PreparedOptContext {
        mask,
        max_w_plane,
        min_w_plane,
        adv_plane,
        group_plane,
        group_static,
        style_planes,
        style_bounds_vec,
        benchmark_plane,
        benchmark_equal_weight,
        risk_budgets_plane,
        risk_budgets_static,
        returns_plane,
        target_sum_by_t,
        gross_limit_by_t,
    })
}

#[inline]
pub(crate) fn safe_clamp(val: f64, lo: f64, hi: f64) -> f64 {
    if !val.is_finite() {
        return lo;
    }
    if !lo.is_finite() || !hi.is_finite() {
        return val;
    }
    if lo > hi { lo } else { val.clamp(lo, hi) }
}

pub(crate) fn transform_alpha(
    raw_sig: &[f64],
    elig: &[bool],
    transform: ResearchAlphaTransform,
) -> Vec<f64> {
    let n = raw_sig.len();
    let mut out = match transform {
        ResearchAlphaTransform::ZscoreClip => vec![-3.0; n],
        _ => vec![0.0; n],
    };
    let elig_idx: Vec<usize> = (0..n)
        .filter(|&i| elig[i] && raw_sig[i].is_finite())
        .collect();
    if elig_idx.is_empty() {
        return out;
    }
    match transform {
        ResearchAlphaTransform::None => {
            for &i in &elig_idx {
                out[i] = raw_sig[i];
            }
        }
        ResearchAlphaTransform::Zscore | ResearchAlphaTransform::ZscoreClip => {
            let m = elig_idx.len() as f64;
            let mean: f64 = elig_idx.iter().map(|&i| raw_sig[i]).sum::<f64>() / m;
            let var: f64 = elig_idx
                .iter()
                .map(|&i| {
                    let d = raw_sig[i] - mean;
                    d * d
                })
                .sum::<f64>()
                / m;
            let sd = var.sqrt() + 1e-8;
            let clip = transform == ResearchAlphaTransform::ZscoreClip;
            for &i in &elig_idx {
                let z = (raw_sig[i] - mean) / sd;
                out[i] = if clip { z.clamp(-3.0, 3.0) } else { z };
            }
        }
        ResearchAlphaTransform::Rank => {
            let mut pairs: Vec<(f64, usize)> = elig_idx.iter().map(|&i| (raw_sig[i], i)).collect();
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let k = pairs.len();
            let mut pos = 0usize;
            while pos < k {
                let mut end = pos + 1;
                while end < k && pairs[end].0 == pairs[pos].0 {
                    end += 1;
                }
                let avg_rank = 0.5 * ((pos + end - 1) as f64);
                let pct = if k > 1 {
                    avg_rank / ((k - 1) as f64) - 0.5
                } else {
                    0.0
                };
                for p in &pairs[pos..end] {
                    out[p.1] = pct;
                }
                pos = end;
            }
        }
    }
    out
}

#[inline]
pub(crate) fn remap_canonical_1d(vals: &[f64], symbols: &[String]) -> Vec<f64> {
    let n = vals.len();
    if symbols.len() == n && symbols.windows(2).any(|w| w[0] > w[1]) {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| symbols[a].cmp(&symbols[b]));
        let mut remapped = vec![0.0_f64; n];
        for (sorted_pos, &internal_idx) in order.iter().enumerate() {
            remapped[internal_idx] = vals[sorted_pos];
        }
        remapped
    } else {
        vals.to_vec()
    }
}

/// Outcome of NaN-preserving trailing covariance estimation (AF-115 / AF-144).
pub(crate) enum MaskedCovOutcome {
    WarmupCov(String),
    Diagonal(Vec<f64>),
    Dense(Vec<f64>),
}

/// Count finite trailing returns per asset over rows `[win_start..win_end)`.
pub(crate) fn count_finite_returns_in_window(
    rets: &[f64],
    n_assets: usize,
    win_start: usize,
    win_end: usize,
) -> Vec<usize> {
    let mut counts = vec![0usize; n_assets];
    if n_assets == 0 || win_start >= win_end {
        return counts;
    }
    let max_rows = rets.len() / n_assets;
    let hi = win_end.min(max_rows);
    for s in win_start..hi {
        let s_off = s * n_assets;
        for (i, cnt) in counts.iter_mut().enumerate().take(n_assets) {
            if rets[s_off + i].is_finite() {
                *cnt += 1;
            }
        }
    }
    counts
}

/// Build NaN-preserving row-major `(win_len, act_idx.len())` return matrix over
/// `[win_start..win_end)` and invoke the matching `alfars_risk` estimator (AF-115 / AF-144 / AF-153).
///
/// Precondition: every asset in `act_idx` has `obs_i >= cov_min_obs.max(2)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_masked_covariance(
    cov_model: ResearchCovModel,
    rets: &[f64],
    n_assets: usize,
    win_start: usize,
    win_end: usize,
    act_idx: &[usize],
    cov_min_obs: usize,
    cov_halflife: f64,
    cov_diag_shrink: f64,
) -> Result<MaskedCovOutcome, LabError> {
    let eff_min = cov_min_obs.max(2);
    let m = act_idx.len();
    let max_rows = rets.len().checked_div(n_assets).unwrap_or(0);
    let hi = win_end.min(max_rows);
    let win_len = hi.saturating_sub(win_start);
    if m == 0 || win_len < eff_min {
        return Ok(MaskedCovOutcome::WarmupCov(format!(
            "only {win_len} prior return rows available (< cov_min_obs={eff_min})"
        )));
    }
    let mut obs_mat = Vec::with_capacity(win_len * m);
    for s in win_start..hi {
        let s_off = s * n_assets;
        for &i in act_idx {
            let r = rets.get(s_off + i).copied().unwrap_or(f64::NAN);
            obs_mat.push(if r.is_finite() { r } else { f64::NAN });
        }
    }
    match cov_model {
        ResearchCovModel::None => Ok(MaskedCovOutcome::WarmupCov(
            "covariance model is none".into(),
        )),
        ResearchCovModel::Diagonal => {
            let vars = diagonal_variance_masked(&obs_mat, win_len, m, eff_min)
                .map_err(|e| LabError::Internal(format!("diagonal cov: {e}")))?;
            Ok(MaskedCovOutcome::Diagonal(vars))
        }
        ResearchCovModel::LedoitWolf => {
            let sigma = ledoit_wolf_pairwise_psd(&obs_mat, win_len, m, eff_min)
                .map_err(|e| LabError::Internal(format!("Ledoit-Wolf cov: {e}")))?;
            Ok(MaskedCovOutcome::Dense(sigma))
        }
        ResearchCovModel::Sample => {
            let complete_rows = obs_mat
                .chunks_exact(m)
                .filter(|row| row.iter().all(|v| v.is_finite()))
                .count();
            if complete_rows < eff_min {
                return Ok(MaskedCovOutcome::WarmupCov(format!(
                    "only {complete_rows} complete-case return dates across {m} eligible assets (< cov_min_obs={eff_min})"
                )));
            }
            let sigma = sample_covariance_complete_case(&obs_mat, win_len, m, eff_min)
                .map_err(|e| LabError::Internal(format!("sample cov: {e}")))?;
            Ok(MaskedCovOutcome::Dense(sigma))
        }
        ResearchCovModel::Ewma => {
            let sigma = ewma_covariance_pairwise_psd(
                &obs_mat,
                win_len,
                m,
                eff_min,
                cov_halflife,
                cov_diag_shrink,
            )
            .map_err(|e| LabError::Internal(format!("EWMA cov: {e}")))?;
            Ok(MaskedCovOutcome::Dense(sigma))
        }
    }
}

fn normalize_group_key(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Ok(v) = trimmed.parse::<f64>()
        && v.is_finite()
        && v.fract() == 0.0
        && v >= (i64::MIN as f64)
        && v <= (i64::MAX as f64)
    {
        return format!("{}", v as i64);
    }
    trimmed.to_string()
}

/// Convert a row of integer group IDs into canonical `Option<String>` group labels,
/// resolving string-valued `group_labels` when present and treating unmapped `-1`
/// sentinel values as `None` (AF-156).
pub(crate) fn group_labels_row_from_ids(
    group_ids: &[i64],
    group_labels: Option<&BTreeMap<i64, String>>,
    group_map: Option<&BTreeMap<String, i64>>,
) -> Vec<Option<String>> {
    let has_explicit_neg_one = group_labels.is_some_and(|gl| gl.contains_key(&-1))
        || group_map.is_some_and(|gm| gm.values().any(|&v| v == -1));
    group_ids
        .iter()
        .map(|&gid| {
            if let Some(label) = group_labels.and_then(|gl| gl.get(&gid)) {
                Some(label.clone())
            } else if gid == -1 && !has_explicit_neg_one {
                None
            } else {
                Some(gid.to_string())
            }
        })
        .collect()
}

/// Resolve per-asset risk budgets for hierarchical group risk budgeting (`AF-156`)
/// over the date-`t` active eligible asset indices `act_idx`.
///
/// - `RiskBudgetsSpec::EqualGroup`: splits total risk budget equally across the `k_active`
///   distinct active groups (`1 / k_active` per group), then splits each group's budget
///   equally across its `n_g` active members (`(1 / k_active) / n_g`).
/// - `RiskBudgetsSpec::GroupMap(map)`: looks up each active group's budget `w_g` (normalizing
///   integer-valued numeric strings such as `"1.0"` -> `"1"`), renormalizes across active
///   groups (`w_g / total_w`), and splits equally across each group's `n_g` active members.
///   Groups with `w_g == 0` or missing from `map` receive `0.0` (excluded by `solve_risk_budget`).
pub(crate) fn resolve_group_risk_budgets(
    rb: &RiskBudgetsSpec,
    act_idx: &[usize],
    group_ids_row: &[Option<String>],
) -> Result<Vec<f64>, LabError> {
    match rb {
        RiskBudgetsSpec::EqualGroup => {
            let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
            for &i in act_idx {
                if let Some(Some(label)) = group_ids_row.get(i) {
                    *counts.entry(label.as_str()).or_insert(0) += 1;
                }
            }
            let k_active = counts.len();
            if k_active == 0 {
                return Err(LabError::Internal(
                    "risk_budgets='equal_group': no active eligible assets have a valid group assignment"
                        .into(),
                ));
            }
            let group_share = 1.0 / (k_active as f64);
            let mut budgets = Vec::with_capacity(act_idx.len());
            for &i in act_idx {
                let b = match group_ids_row.get(i).and_then(|opt| opt.as_deref()) {
                    Some(label) => counts
                        .get(label)
                        .copied()
                        .filter(|&cnt| cnt > 0)
                        .map_or(0.0, |cnt| group_share / (cnt as f64)),
                    None => 0.0,
                };
                budgets.push(b);
            }
            Ok(budgets)
        }
        RiskBudgetsSpec::GroupMap(map) => {
            let mut norm_map: BTreeMap<String, f64> = BTreeMap::new();
            for (k, &v) in map {
                norm_map.entry(k.clone()).or_insert(v);
                let nk = normalize_group_key(k);
                norm_map.entry(nk).or_insert(v);
            }
            let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
            for &i in act_idx {
                if let Some(Some(label)) = group_ids_row.get(i) {
                    *counts.entry(label.as_str()).or_insert(0) += 1;
                }
            }
            let mut group_weights: BTreeMap<&str, f64> = BTreeMap::new();
            let mut total_w = 0.0_f64;
            for &label in counts.keys() {
                let w_g = norm_map
                    .get(label)
                    .copied()
                    .or_else(|| norm_map.get(&normalize_group_key(label)).copied())
                    .unwrap_or(0.0);
                if w_g.is_finite() && w_g > 0.0 {
                    group_weights.insert(label, w_g);
                    total_w += w_g;
                }
            }
            if !total_w.is_finite() || total_w <= 0.0 {
                return Err(LabError::Internal(
                    "group_risk_budgets: active eligible groups have zero total risk budget".into(),
                ));
            }
            let mut budgets = Vec::with_capacity(act_idx.len());
            for &i in act_idx {
                let b = match group_ids_row.get(i).and_then(|opt| opt.as_deref()) {
                    Some(label) => match (group_weights.get(label), counts.get(label)) {
                        (Some(&w_g), Some(&cnt)) if cnt > 0 => (w_g / total_w) / (cnt as f64),
                        _ => 0.0,
                    },
                    None => 0.0,
                };
                budgets.push(b);
            }
            Ok(budgets)
        }
        _ => Err(LabError::Internal(
            "resolve_group_risk_budgets requires EqualGroup or GroupMap".into(),
        )),
    }
}

/// Expand a `MaskedCovOutcome` (Diagonal or Dense) into a dense `m x m` row-major covariance matrix.
pub(crate) fn expand_cov_to_dense(cov: MaskedCovOutcome, m: usize) -> Result<Vec<f64>, String> {
    match cov {
        MaskedCovOutcome::WarmupCov(msg) => Err(msg),
        MaskedCovOutcome::Dense(d) => Ok(d),
        MaskedCovOutcome::Diagonal(vars) => {
            let mut dense = vec![0.0_f64; m * m];
            for (k, &v) in vars.iter().enumerate().take(m) {
                dense[k * m + k] = v;
            }
            Ok(dense)
        }
    }
}

/// Compute pinned weight for a disqualified already-held asset (outside covariance or ERC active set),
/// respecting `disqualified_policy` (`ForceExit` vs `Hold`), `can_sell`, `can_buy`, and `vol_ub`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pinned_disqualified_weight(
    mode: ResearchOptMode,
    policy: DisqualifiedPolicy,
    hp: f64,
    min_w_i: f64,
    vol_ub: f64,
    cb: bool,
    cs: bool,
) -> f64 {
    match mode {
        ResearchOptMode::LongOnly => match policy {
            DisqualifiedPolicy::ForceExit => {
                if cs {
                    0.0
                } else {
                    hp
                }
            }
            DisqualifiedPolicy::Hold => {
                if !cs {
                    hp
                } else if vol_ub <= 1e-12 {
                    0.0
                } else if !cb {
                    hp
                } else {
                    hp.min(vol_ub).max(0.0)
                }
            }
        },
        ResearchOptMode::MarketNeutral | ResearchOptMode::Signed => {
            let target = match policy {
                DisqualifiedPolicy::ForceExit => 0.0,
                DisqualifiedPolicy::Hold => safe_clamp(hp, min_w_i, vol_ub),
            };
            if !cs && hp > 0.0 {
                target.max(hp)
            } else if !cb && hp >= 0.0 {
                target.min(hp)
            } else {
                target
            }
        }
    }
}

struct SingleDateSolveOutput {
    weights: Vec<f64>,
    status: String,
    max_residual: f64,
    eligible_mask: Vec<bool>,
}

#[allow(clippy::too_many_arguments)]
fn solve_single_date(
    t: usize,
    date_label: &str,
    signal: &ResearchSignalInput,
    ctx: &PreparedOptContext,
    spec: &ResearchOptSpec,
    h_prev: &[f64],
    can_buy: Option<&[bool]>,
    can_sell: Option<&[bool]>,
    allow_cov_warmup: bool,
) -> Result<SingleDateSolveOutput, LabError> {
    let n = signal.instruments.len();
    let row_off = t * n;
    let sig_row = signal
        .values
        .get(row_off..row_off + n)
        .ok_or_else(|| LabError::Internal("signal values row out of bounds".into()))?;
    let val_row = signal
        .valid_mask
        .get(row_off..row_off + n)
        .ok_or_else(|| LabError::Internal("signal valid_mask row out of bounds".into()))?;

    let mut elig = vec![false; n];
    let mut any_elig = false;
    for (i, ((e_slot, &sig_i), &val_i)) in elig
        .iter_mut()
        .zip(sig_row)
        .zip(val_row)
        .enumerate()
        .take(n)
    {
        let mask_ok = ctx
            .mask
            .as_ref()
            .is_none_or(|m| m.get(row_off + i).copied().unwrap_or(false));
        if mask_ok && val_i && sig_i.is_finite() {
            *e_slot = true;
            any_elig = true;
        }
    }
    if !any_elig {
        return Ok(SingleDateSolveOutput {
            weights: h_prev.to_vec(),
            status: "skipped_no_signal".into(),
            max_residual: 0.0,
            eligible_mask: elig,
        });
    }

    let eff_min_obs = spec.cov_min_obs.max(2);
    let cov_win_end = t;
    let cov_win_start = t.saturating_sub(spec.cov_lookback).max(1).min(cov_win_end);

    // AF-115 / AF-144: enforce per-asset `obs_i >= cov_min_obs` (and >= 2) strictly over `< t`
    // without zero-filling missing / unlisted returns.
    let obs_counts: Option<Vec<usize>> = if spec.covariance != ResearchCovModel::None {
        let Some(rets) = ctx.returns_plane.as_ref() else {
            if allow_cov_warmup {
                return Ok(SingleDateSolveOutput {
                    weights: h_prev.to_vec(),
                    status: "warmup_cov".into(),
                    max_residual: 0.0,
                    eligible_mask: elig,
                });
            }
            return Err(LabError::Internal(
                "covariance estimation requires returns plane".into(),
            ));
        };
        let counts = count_finite_returns_in_window(rets, n, cov_win_start, cov_win_end);
        for (e, &cnt) in elig.iter_mut().zip(&counts) {
            if cnt < eff_min_obs {
                *e = false;
            }
        }
        if !elig.iter().any(|&e| e) {
            if allow_cov_warmup {
                return Ok(SingleDateSolveOutput {
                    weights: h_prev.to_vec(),
                    status: "warmup_cov".into(),
                    max_residual: 0.0,
                    eligible_mask: elig,
                });
            }
            return Err(LabError::Internal(format!(
                "covariance on {date_label}: no eligible assets have >= {eff_min_obs} prior return observations"
            )));
        }
        Some(counts)
    } else {
        None
    };

    let default_min_w = spec.min_weight.unwrap_or(match spec.mode {
        ResearchOptMode::LongOnly => 0.0,
        ResearchOptMode::MarketNeutral | ResearchOptMode::Signed => -spec.max_weight,
    });

    let asset_bounds_inputs = |i: usize| -> (f64, f64, bool, bool) {
        let cb = can_buy.is_none_or(|v| v[i]);
        let cs = can_sell.is_none_or(|v| v[i]);
        let max_w_i = ctx
            .max_w_plane
            .as_ref()
            .and_then(|p| {
                let v = p[row_off + i];
                (v.is_finite() && v >= 0.0).then_some(v)
            })
            .unwrap_or(spec.max_weight);
        let min_w_i = ctx
            .min_w_plane
            .as_ref()
            .and_then(|p| {
                let v = p[row_off + i];
                v.is_finite().then_some(v)
            })
            .unwrap_or(default_min_w);
        let vol_ub = if let (Some(adv_p), Some(aum)) = (ctx.adv_plane.as_ref(), spec.aum) {
            let adv_v = adv_p[row_off + i];
            let adv_eff = if adv_v.is_finite() && adv_v > 0.0 {
                adv_v
            } else {
                500.0
            };
            max_w_i.min((spec.adv_cap_frac * adv_eff) / aum.max(1.0))
        } else {
            max_w_i
        };
        (min_w_i, vol_ub, cb, cs)
    };

    let target_sum_base = ctx
        .target_sum_by_t
        .as_ref()
        .map(|v| v[t])
        .unwrap_or_else(|| spec.effective_target_sum());
    let eff_gross_limit = ctx
        .gross_limit_by_t
        .as_ref()
        .map(|v| v[t])
        .or(spec.gross_limit);
    let cur_invested: f64 = h_prev.iter().sum();
    let (eff_target_sum, mut eff_max_to, eff_min_pos) =
        if spec.mode == ResearchOptMode::LongOnly && spec.ramp_daily_deploy < target_sum_base {
            let tgt = target_sum_base.min(cur_invested + spec.ramp_daily_deploy);
            let max_to = if cur_invested < target_sum_base - 0.01 {
                None
            } else {
                spec.max_turnover_1way
            };
            let min_pos = if tgt >= target_sum_base - 0.01 {
                spec.min_pos_weight
            } else {
                0.0
            };
            (tgt, max_to, min_pos)
        } else {
            (target_sum_base, spec.max_turnover_1way, spec.min_pos_weight)
        };

    // AF-127: ERC / Risk Budgeting solver path over eligible assets with valid covariance history.
    if matches!(
        spec.solver,
        ResearchOptSolver::Erc | ResearchOptSolver::RiskBudget
    ) {
        let mut pinned_weights = vec![0.0_f64; n];
        let mut pinned_sum = 0.0_f64;
        let mut elig_idx = Vec::new();
        for i in 0..n {
            if elig[i] {
                elig_idx.push(i);
            } else if h_prev[i].abs() > 1e-9 {
                let (min_w_i, vol_ub, cb, cs) = asset_bounds_inputs(i);
                let w_pin = pinned_disqualified_weight(
                    spec.mode,
                    spec.disqualified_policy,
                    h_prev[i],
                    min_w_i,
                    vol_ub,
                    cb,
                    cs,
                );
                pinned_weights[i] = w_pin;
                pinned_sum += w_pin;
            }
        }
        let n_elig = elig_idx.len();
        if n_elig == 0 {
            return Ok(SingleDateSolveOutput {
                weights: pinned_weights,
                status: "skipped_empty".into(),
                max_residual: 0.0,
                eligible_mask: elig,
            });
        }
        let rets = ctx.returns_plane.as_ref().ok_or_else(|| {
            LabError::Internal("ERC/RiskBudget covariance requires returns plane".into())
        })?;
        let cov_out = compute_masked_covariance(
            spec.covariance,
            rets,
            n,
            cov_win_start,
            cov_win_end,
            &elig_idx,
            eff_min_obs,
            spec.cov_halflife,
            spec.cov_diag_shrink,
        )?;
        let cov_dense = match expand_cov_to_dense(cov_out, n_elig) {
            Ok(d) => d,
            Err(msg) => {
                if allow_cov_warmup {
                    return Ok(SingleDateSolveOutput {
                        weights: h_prev.to_vec(),
                        status: "warmup_cov".into(),
                        max_residual: 0.0,
                        eligible_mask: elig,
                    });
                }
                return Err(LabError::Internal(format!(
                    "ERC/RiskBudget covariance on {date_label}: {msg}"
                )));
            }
        };
        let budgets: Vec<f64> = if spec.solver == ResearchOptSolver::Erc {
            vec![1.0 / (n_elig as f64); n_elig]
        } else if let Some(ref plane) = ctx.risk_budgets_plane {
            elig_idx
                .iter()
                .map(|&i| plane.get(row_off + i).copied().unwrap_or(0.0))
                .collect()
        } else if let Some(ref st) = ctx.risk_budgets_static {
            elig_idx
                .iter()
                .map(|&i| st.get(i).copied().unwrap_or(0.0))
                .collect()
        } else if let Some(rb @ (RiskBudgetsSpec::EqualGroup | RiskBudgetsSpec::GroupMap(_))) =
            spec.risk_budgets.as_ref()
        {
            let gids_slice: &[i64] = if let Some(ref gs) = ctx.group_static {
                gs.as_slice()
            } else if let Some(ref gp) = ctx.group_plane {
                gp.get(row_off..row_off + n).unwrap_or(&[])
            } else {
                return Err(LabError::Internal(
                    "risk_budgets='equal_group' / group_risk_budgets requires group= to be specified"
                        .into(),
                ));
            };
            let labels_row = group_labels_row_from_ids(
                gids_slice,
                spec.group_labels.as_ref(),
                spec.group_map.as_ref(),
            );
            resolve_group_risk_budgets(rb, &elig_idx, &labels_row)?
        } else {
            vec![1.0 / (n_elig as f64); n_elig]
        };
        let rb_target_sum = (eff_target_sum - pinned_sum).max(0.0);
        let sol = solve_risk_budget(
            &cov_dense,
            n_elig,
            &budgets,
            rb_target_sum,
            spec.solver_tol,
            spec.solver_max_iter,
        )
        .map_err(|e| {
            LabError::Internal(format!(
                "{} solve failed on {date_label}: {e}",
                spec.solver.as_str()
            ))
        })?;
        let mut full = pinned_weights;
        for (&i, &w) in elig_idx.iter().zip(&sol.weights) {
            if let Some(slot) = full.get_mut(i) {
                *slot = w;
            }
        }
        let status = if sol.converged {
            "solved".to_string()
        } else {
            "almost_solved".to_string()
        };
        return Ok(SingleDateSolveOutput {
            weights: full,
            status,
            max_residual: sol.max_budget_error,
            eligible_mask: elig,
        });
    }

    // Separate held assets that lack `cov_min_obs` returns into pinned weights (respecting
    // `disqualified_policy` and `can_sell`) so every asset passed into the covariance matrix
    // satisfies `obs_i >= cov_min_obs`.
    let mut pinned_weights = vec![0.0_f64; n];
    let mut pinned_sum = 0.0_f64;
    let mut pinned_gross = 0.0_f64;
    let mut pinned_l1_delta = 0.0_f64;
    let mut act_idx = Vec::new();
    for i in 0..n {
        if elig[i] {
            act_idx.push(i);
        } else if h_prev[i].abs() > 1e-9 {
            let has_cov_obs = obs_counts
                .as_ref()
                .is_none_or(|counts| counts[i] >= eff_min_obs);
            if has_cov_obs {
                act_idx.push(i);
            } else {
                let (min_w_i, vol_ub, cb, cs) = asset_bounds_inputs(i);
                let w_pin = pinned_disqualified_weight(
                    spec.mode,
                    spec.disqualified_policy,
                    h_prev[i],
                    min_w_i,
                    vol_ub,
                    cb,
                    cs,
                );
                pinned_weights[i] = w_pin;
                pinned_sum += w_pin;
                pinned_gross += w_pin.abs();
                pinned_l1_delta += (w_pin - h_prev[i]).abs();
            }
        }
    }
    if act_idx.is_empty() {
        return Ok(SingleDateSolveOutput {
            weights: pinned_weights,
            status: "skipped_empty".into(),
            max_residual: 0.0,
            eligible_mask: elig,
        });
    }

    let alpha_full = transform_alpha(sig_row, &elig, spec.alpha_transform);
    let m = act_idx.len();
    let mut alpha_act = Vec::with_capacity(m);
    let mut hp_act = Vec::with_capacity(m);
    let mut lb_act = Vec::with_capacity(m);
    let mut ub_act = Vec::with_capacity(m);

    for &i in &act_idx {
        let hp = h_prev[i];
        let is_el = elig[i];
        let (min_w_i, vol_ub, cb, cs) = asset_bounds_inputs(i);

        let (lo, hi) = match spec.mode {
            ResearchOptMode::LongOnly => {
                if !is_el {
                    match spec.disqualified_policy {
                        DisqualifiedPolicy::ForceExit => {
                            if cs {
                                (0.0, 0.0)
                            } else {
                                (hp, hp)
                            }
                        }
                        // AF-049 counter-proposal: Hold strictly obeys per-asset vol_ub (max_weight),
                        // so max_weight == 0.0 (e.g. `where(U_hold, cap, 0.0)`) forces immediate exit
                        // even if min_weight > 0, while assets inside the hysteresis band stay hold/trim-only.
                        DisqualifiedPolicy::Hold => {
                            if !cs {
                                (hp, hp)
                            } else if vol_ub <= 1e-12 {
                                (0.0, 0.0)
                            } else {
                                let hi_i = if !cb { hp } else { hp.min(vol_ub).max(0.0) };
                                let lo_i = min_w_i.max(0.0).min(hi_i);
                                (lo_i, hi_i)
                            }
                        }
                    }
                } else {
                    let lo_i = if !cs { hp } else { min_w_i.max(0.0) };
                    let hi_i = if !cb { hp } else { vol_ub.max(lo_i) };
                    (lo_i, hi_i.max(lo_i))
                }
            }
            ResearchOptMode::MarketNeutral | ResearchOptMode::Signed => {
                let (lo_i, hi_i) = if is_el {
                    (min_w_i, vol_ub)
                } else {
                    match spec.disqualified_policy {
                        DisqualifiedPolicy::ForceExit => (0.0, 0.0),
                        DisqualifiedPolicy::Hold => {
                            let clamped = safe_clamp(hp, min_w_i, vol_ub);
                            if clamped >= 0.0 {
                                (0.0_f64.max(min_w_i).min(clamped), clamped)
                            } else {
                                (clamped, 0.0_f64.min(vol_ub).max(clamped))
                            }
                        }
                    }
                };
                let lo_c = if !cs && hp > 0.0 { lo_i.max(hp) } else { lo_i };
                let hi_c = if !cb && hp >= 0.0 { hi_i.min(hp) } else { hi_i };
                (lo_c.min(hi_c), hi_c.max(lo_c))
            }
        };

        alpha_act.push(alpha_full[i]);
        hp_act.push(hp);
        lb_act.push(lo);
        ub_act.push(hi);
    }

    let group_act: Option<Vec<i64>> = if let Some(ref gs) = ctx.group_static {
        Some(
            act_idx
                .iter()
                .map(|&i| gs.get(i).copied().unwrap_or(-1))
                .collect(),
        )
    } else {
        ctx.group_plane.as_ref().map(|gp| {
            act_idx
                .iter()
                .map(|&i| gp.get(row_off + i).copied().unwrap_or(-1))
                .collect()
        })
    };

    let enforce_target_sum = match spec.mode {
        ResearchOptMode::LongOnly | ResearchOptMode::MarketNeutral => true,
        ResearchOptMode::Signed => ctx.target_sum_by_t.is_some() || spec.has_explicit_target_sum(),
    };
    let eff_target_sum_sub = eff_target_sum - pinned_sum;
    let eff_gross_limit_sub = eff_gross_limit.map(|g| (g - pinned_gross).max(0.0));
    let eff_net_bounds_sub = if enforce_target_sum {
        None
    } else {
        spec.net_bounds
            .map(|(lo, hi)| (lo - pinned_sum, hi - pinned_sum))
    };
    if pinned_l1_delta > 0.0 {
        eff_max_to = eff_max_to.map(|cap| (cap - 0.5 * pinned_l1_delta).max(0.0));
    }

    // Initial deployment from all-cash (or mandatory exposure/box shift from AF-042 / AF-049)
    // cannot mathematically satisfy a steady-state max_turnover_1way cap strictly smaller than
    // the unavoidable box-clamp + net-exposure change; relax only the unavoidable minimum so
    // Clarabel QP never trips PrimalInfeasible on day 0 or cash re-entry.
    if spec.mode == ResearchOptMode::LongOnly && cur_invested <= 1e-9 && eff_target_sum > 1e-9 {
        eff_max_to = None;
    } else if let Some(cap) = eff_max_to {
        let mut l1_clamp = 0.0_f64;
        let mut sum_clamped = 0.0_f64;
        for k in 0..m {
            let clamped = safe_clamp(hp_act[k], lb_act[k], ub_act[k]);
            l1_clamp += (clamped - hp_act[k]).abs();
            sum_clamped += clamped;
        }
        let net_shift = if enforce_target_sum {
            (eff_target_sum_sub - sum_clamped).abs()
        } else if let Some((lo, hi)) = eff_net_bounds_sub {
            if sum_clamped < lo {
                lo - sum_clamped
            } else if sum_clamped > hi {
                sum_clamped - hi
            } else {
                0.0
            }
        } else {
            0.0
        };
        let min_feasible_to = 0.5 * (l1_clamp + net_shift);
        if min_feasible_to > cap {
            eff_max_to = Some(min_feasible_to + 1e-4);
        }
    }

    let (w_act, status, max_res) = match spec.solver {
        ResearchOptSolver::Kkt => {
            let w = solve_kkt_section(
                &alpha_act,
                &hp_act,
                &lb_act,
                &ub_act,
                group_act.as_deref(),
                &KktSolveParams {
                    gamma: spec.gamma,
                    lam_tc: spec.turnover_l1,
                    max_group_weight: spec.max_group_weight,
                    max_turnover_1way: eff_max_to,
                    min_pos_weight: eff_min_pos,
                    target_sum: eff_target_sum_sub,
                },
            )
            .map_err(|e| LabError::Internal(format!("KKT solve failed on {date_label}: {e}")))?;

            let mut res = (w.iter().sum::<f64>() - eff_target_sum_sub).abs();
            for k in 0..m {
                res = res.max((lb_act[k] - w[k]).max(0.0));
                res = res.max((w[k] - ub_act[k]).max(0.0));
            }
            (w, "solved".to_string(), res)
        }
        ResearchOptSolver::Qp => {
            // Assemble strictly prior trailing return matrix (rows < t, i.e., <= dates[t - 1])
            let (cov_diag, cov_dense) = match spec.covariance {
                ResearchCovModel::None => (None, None),
                ResearchCovModel::Diagonal
                | ResearchCovModel::LedoitWolf
                | ResearchCovModel::Sample
                | ResearchCovModel::Ewma => {
                    let rets = ctx.returns_plane.as_ref().ok_or_else(|| {
                        LabError::Internal("QP covariance requires returns plane".into())
                    })?;
                    match compute_masked_covariance(
                        spec.covariance,
                        rets,
                        n,
                        cov_win_start,
                        cov_win_end,
                        &act_idx,
                        eff_min_obs,
                        spec.cov_halflife,
                        spec.cov_diag_shrink,
                    )? {
                        MaskedCovOutcome::WarmupCov(msg) => {
                            if allow_cov_warmup {
                                return Ok(SingleDateSolveOutput {
                                    weights: h_prev.to_vec(),
                                    status: "warmup_cov".into(),
                                    max_residual: 0.0,
                                    eligible_mask: elig,
                                });
                            }
                            return Err(LabError::Internal(format!(
                                "QP covariance on {date_label}: {msg}"
                            )));
                        }
                        MaskedCovOutcome::Diagonal(vars) => (Some(vars), None),
                        MaskedCovOutcome::Dense(sigma) => (None, Some(sigma)),
                    }
                }
            };
            let cov_arg = if let Some(ref d) = cov_dense {
                ResearchQpCovariance::Dense(d.as_slice())
            } else if let Some(ref v) = cov_diag {
                ResearchQpCovariance::Diagonal(v.as_slice())
            } else {
                ResearchQpCovariance::None
            };

            let n_styles = ctx.style_planes.len();
            let styles_act: Option<Vec<f64>> = if n_styles > 0 {
                let mut mat = Vec::with_capacity(m * n_styles);
                for &i in &act_idx {
                    for (_, sp) in &ctx.style_planes {
                        let v = sp[row_off + i];
                        mat.push(if v.is_finite() { v } else { 0.0 });
                    }
                }
                Some(mat)
            } else {
                None
            };

            let bench_act: Option<Vec<f64>> = if ctx.benchmark_equal_weight {
                let n_elig = act_idx.iter().filter(|&&i| elig[i]).count();
                let w_ew = if n_elig > 0 {
                    1.0 / (n_elig as f64)
                } else {
                    0.0
                };
                Some(
                    act_idx
                        .iter()
                        .map(|&i| if elig[i] { w_ew } else { 0.0 })
                        .collect(),
                )
            } else {
                ctx.benchmark_plane.as_ref().map(|bp| {
                    act_idx
                        .iter()
                        .map(|&i| {
                            let v = bp[row_off + i];
                            if v.is_finite() { v } else { 0.0 }
                        })
                        .collect()
                })
            };
            let eff_active_risk = spec.active_risk.unwrap_or(bench_act.is_some());

            let qp_mode = match spec.mode {
                ResearchOptMode::LongOnly => ResearchQpMode::LongOnly,
                ResearchOptMode::MarketNeutral | ResearchOptMode::Signed => {
                    ResearchQpMode::MarketNeutral
                }
            };

            let sol = solve_research_qp(&ResearchQpProblem {
                mode: qp_mode,
                alpha: &alpha_act,
                h_prev: &hp_act,
                lb: &lb_act,
                ub: &ub_act,
                covariance: cov_arg,
                risk_aversion: spec.risk_aversion,
                regularization_l2: spec.regularization_l2,
                turnover_l1: spec.turnover_l1,
                turnover_l2: spec.turnover_l2,
                max_turnover_1way: eff_max_to,
                min_pos_weight: eff_min_pos,
                target_sum: eff_target_sum_sub,
                gross_limit: eff_gross_limit_sub,
                group_ids: group_act.as_deref(),
                group_neutral: spec.group_neutral,
                max_group_weight: spec.max_group_weight,
                styles: styles_act.as_deref(),
                n_styles,
                style_neutral: spec.style_neutral,
                style_bounds: ctx.style_bounds_vec.as_deref(),
                benchmark_weights: bench_act.as_deref(),
                active_risk: eff_active_risk,
                max_active_weight: spec.max_active_weight,
                enforce_target_sum,
                net_bounds: eff_net_bounds_sub,
                solver_tol: spec.solver_tol,
                solver_max_iter: spec.solver_max_iter,
            })
            .map_err(|e| LabError::Internal(format!("QP solve failed on {date_label}: {e}")))?;

            (sol.weights, sol.status, sol.max_constraint_residual)
        }
        ResearchOptSolver::Erc | ResearchOptSolver::RiskBudget => {
            return Err(LabError::Internal(
                "ERC/RiskBudget solver should have been dispatched before QP/KKT path".into(),
            ));
        }
    };

    let mut full = pinned_weights;
    for (&i, &w) in act_idx.iter().zip(&w_act) {
        if let Some(slot) = full.get_mut(i) {
            *slot = w;
        }
    }
    Ok(SingleDateSolveOutput {
        weights: full,
        status,
        max_residual: max_res,
        eligible_mask: elig,
    })
}

fn compute_row_group_max(w: &[f64], t: usize, n: usize, ctx: &PreparedOptContext) -> f64 {
    let mut gsums: BTreeMap<i64, f64> = BTreeMap::new();
    if let Some(ref gs) = ctx.group_static {
        for (i, &wt) in w.iter().enumerate() {
            if wt.abs() > 1e-12 {
                *gsums.entry(gs[i]).or_insert(0.0) += wt;
            }
        }
    } else if let Some(ref gp) = ctx.group_plane {
        let off = t * n;
        for (i, &wt) in w.iter().enumerate() {
            if wt.abs() > 1e-12 {
                *gsums.entry(gp[off + i]).or_insert(0.0) += wt;
            }
        }
    }
    gsums.values().map(|v| v.abs()).fold(0.0_f64, f64::max)
}

fn resolve_date_slice(
    dates: &[TradingDate],
    window: Option<DateRange>,
    at: Option<Date>,
) -> Result<(usize, usize), LabError> {
    if dates.is_empty() {
        return Err(LabError::Internal("Opt signal has no dates".into()));
    }
    if let Some(target_day) = at {
        let target_td = TradingDate::from(target_day);
        let idx = dates.iter().position(|&d| d == target_td).ok_or_else(|| {
            LabError::Internal(format!(
                "requested optimization date {} not found in signal dates",
                format_ymd(target_day)
            ))
        })?;
        return Ok((idx, idx));
    }
    if let Some(win) = window {
        let win_start = TradingDate::from(win.start());
        let win_end = TradingDate::from(win.end());
        let start = dates
            .iter()
            .position(|&d| d >= win_start)
            .ok_or_else(|| LabError::Internal("Opt window contains no trading sessions".into()))?;
        let end = dates
            .iter()
            .rposition(|&d| d <= win_end)
            .ok_or_else(|| LabError::Internal("Opt window contains no trading sessions".into()))?;
        if start > end {
            return Err(LabError::Internal(
                "Opt window contains no trading sessions".into(),
            ));
        }
        return Ok((start, end));
    }
    Ok((0, dates.len() - 1))
}

fn build_opt_summary(diag: &OptDiagnostics, n_instruments: usize, elapsed_ms: f64) -> OptSummary {
    let n_dates = diag.dates.len();
    let solved_indices: Vec<usize> = diag
        .solver_status
        .iter()
        .enumerate()
        .filter_map(|(i, s)| (s == "solved" || s == "almost_solved").then_some(i))
        .collect();
    let active_indices: Vec<usize> = diag
        .solver_status
        .iter()
        .enumerate()
        .filter_map(|(i, s)| (s != "warmup" && s != "failed").then_some(i))
        .collect();

    // AF-096: avg_daily_turnover_1way averages over all finite trading sessions in the
    // optimization window (matching np.nanmean(diagnostics["turnover_1way"]) and BacktestResult),
    // while avg_rebalance_turnover_1way reports the solved-rebalance-day-only mean separately.
    let mut all_to_sum = 0.0_f64;
    let mut all_to_cnt = 0usize;
    let mut max_to = 0.0_f64;
    for &t in &diag.turnover_1way {
        if t.is_finite() {
            all_to_sum += t;
            all_to_cnt += 1;
            if t > max_to {
                max_to = t;
            }
        }
    }
    let avg_to = if all_to_cnt > 0 {
        all_to_sum / (all_to_cnt as f64)
    } else {
        0.0
    };
    let avg_reb_to = if !solved_indices.is_empty() {
        solved_indices
            .iter()
            .filter_map(|&i| diag.turnover_1way.get(i).copied())
            .filter(|v| v.is_finite())
            .sum::<f64>()
            / (solved_indices.len() as f64)
    } else {
        0.0
    };
    let hold_indices = if active_indices.is_empty() {
        &solved_indices
    } else {
        &active_indices
    };
    let avg_hold = if !hold_indices.is_empty() {
        hold_indices
            .iter()
            .filter_map(|&i| diag.n_holdings.get(i).copied())
            .map(|h| h as f64)
            .sum::<f64>()
            / (hold_indices.len() as f64)
    } else {
        0.0
    };
    let max_grp = diag
        .max_group_weight
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let infeasible_days = diag
        .solver_status
        .iter()
        .filter(|s| s.as_str() == "failed")
        .count();
    OptSummary {
        avg_daily_turnover_1way: avg_to,
        avg_rebalance_turnover_1way: avg_reb_to,
        max_daily_turnover_1way: max_to,
        avg_holdings: avg_hold,
        max_group_weight: max_grp,
        infeasible_days,
        elapsed_ms,
        n_dates,
        n_instruments,
    }
}

fn opt_result_fingerprint(
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    values: &[f64],
    spec: &ResearchOptSpec,
) -> String {
    let mut h = Sha256::new();
    h.update(b"alfars.research-opt-result.v1\0");
    if let Ok(spec_json) = serde_json::to_vec(spec) {
        h.update((spec_json.len() as u64).to_le_bytes());
        h.update(spec_json);
    }
    for d in dates {
        h.update(d.days().to_le_bytes());
    }
    for id in instruments {
        h.update(id.as_u64().to_le_bytes());
    }
    for v in values {
        h.update(v.to_bits().to_le_bytes());
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

pub(crate) fn resolve_rebalance_anchor_from_dates(
    dates: &[TradingDate],
    spec: &ResearchOptSpec,
) -> Option<usize> {
    if spec.rebalance_every <= 1 {
        return None;
    }
    if let Some(ref anchor_str) = spec.rebalance_anchor
        && let Ok(nd) = parse_rebalance_anchor_date(anchor_str)
    {
        let epoch_days = (nd - chrono::DateTime::UNIX_EPOCH.date_naive()).num_days();
        if let Ok(days_u32) = u32::try_from(epoch_days) {
            let anchor_td = TradingDate::from(Date::from_days(days_u32));
            if let Some(idx) = dates.iter().position(|&d| d >= anchor_td) {
                return Some(idx);
            }
        }
    }
    None
}

fn resolve_rebalance_anchor_idx(
    dates: &[TradingDate],
    signal: &ResearchSignalInput,
    start_idx: usize,
    end_idx: usize,
    spec: &ResearchOptSpec,
) -> Option<usize> {
    if spec.rebalance_every <= 1 {
        return None;
    }
    if let Some(idx) = resolve_rebalance_anchor_from_dates(dates, spec) {
        return Some(idx);
    }
    let n = signal.instruments.len();
    for t in start_idx..=end_idx {
        let off = t * n;
        let has_sig =
            (0..n).any(|i| signal.valid_mask[off + i] && signal.values[off + i].is_finite());
        if has_sig {
            return Some(t);
        }
    }
    Some(start_idx)
}

#[inline]
pub(crate) fn is_rebalance_day(
    t: usize,
    anchor_idx: Option<usize>,
    spec: &ResearchOptSpec,
) -> bool {
    if spec.rebalance_every <= 1 {
        return true;
    }
    let Some(anchor) = anchor_idx else {
        return true;
    };
    t.abs_diff(anchor) % spec.rebalance_every == 0
}

fn drift_weights_causal(
    h_prev: &[f64],
    t: usize,
    n: usize,
    ctx: &PreparedOptContext,
    mode: ResearchOptMode,
) -> Vec<f64> {
    let Some(ref rets) = ctx.returns_plane else {
        return h_prev.to_vec();
    };
    if t == 0 {
        return h_prev.to_vec();
    }
    // Strictly causal prior-session realized return (row t-1)
    let off = (t - 1) * n;
    let Some(ret_row) = rets.get(off..off + n) else {
        return h_prev.to_vec();
    };
    let mut drifted = h_prev.to_vec();
    if mode == ResearchOptMode::LongOnly {
        let mut port_ret = 0.0;
        for (&hp, &r) in h_prev.iter().zip(ret_row) {
            let r_eff = if r.is_finite() { r } else { 0.0 };
            port_ret += hp * r_eff;
        }
        let denom = 1.0 + port_ret;
        if denom.is_finite() && denom > 1e-6 {
            for ((dst, &hp), &r) in drifted.iter_mut().zip(h_prev).zip(ret_row) {
                let r_eff = if r.is_finite() { r } else { 0.0 };
                *dst = hp * (1.0 + r_eff) / denom;
            }
        }
    }
    drifted
}

fn apply_off_rebalance_hard_exits(
    t: usize,
    n: usize,
    ctx: &PreparedOptContext,
    spec: &ResearchOptSpec,
    h_prev: &[f64],
    can_sell: Option<&[bool]>,
) -> (Vec<f64>, bool) {
    let row_off = t * n;
    let mut out = h_prev.to_vec();
    let mut changed = false;
    for i in 0..n {
        if out[i].abs() <= 1e-12 {
            continue;
        }
        if !can_sell.is_none_or(|v| v[i]) {
            continue;
        }
        let max_w_i = ctx
            .max_w_plane
            .as_ref()
            .and_then(|p| {
                let v = p[row_off + i];
                (v.is_finite() && v >= 0.0).then_some(v)
            })
            .unwrap_or(spec.max_weight);
        let vol_ub = if let (Some(adv_p), Some(aum)) = (ctx.adv_plane.as_ref(), spec.aum) {
            let adv_v = adv_p[row_off + i];
            let adv_eff = if adv_v.is_finite() && adv_v > 0.0 {
                adv_v
            } else {
                500.0
            };
            max_w_i.min((spec.adv_cap_frac * adv_eff) / aum.max(1.0))
        } else {
            max_w_i
        };
        let mask_ok = ctx.mask.as_ref().is_none_or(|m| m[row_off + i]);
        let hard_cap_zero = vol_ub <= 1e-12;
        let force_exit_mask = !mask_ok && spec.disqualified_policy == DisqualifiedPolicy::ForceExit;
        if hard_cap_zero || force_exit_mask {
            out[i] = 0.0;
            changed = true;
        }
    }
    (out, changed)
}

fn canonicalize_symbol_order_2d(
    instruments: &[InstrumentId],
    symbols: &[String],
    values: &[f64],
    n_dates: usize,
) -> (Vec<InstrumentId>, Vec<String>, Vec<f64>) {
    let n = symbols.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| symbols[a].cmp(&symbols[b]));
    if order.iter().enumerate().all(|(idx, &pos)| idx == pos) {
        return (instruments.to_vec(), symbols.to_vec(), values.to_vec());
    }
    let sorted_insts: Vec<InstrumentId> = order.iter().map(|&i| instruments[i]).collect();
    let sorted_syms: Vec<String> = order.iter().map(|&i| symbols[i].clone()).collect();
    let mut sorted_vals = vec![0.0_f64; n_dates * n];
    for t in 0..n_dates {
        let src_off = t * n;
        let dst_off = t * n;
        for (new_j, &old_j) in order.iter().enumerate() {
            sorted_vals[dst_off + new_j] = values[src_off + old_j];
        }
    }
    (sorted_insts, sorted_syms, sorted_vals)
}

/// Standalone decoupled multi-date or single-date research optimization (`lab.opt.optimize`).
#[allow(clippy::too_many_arguments)]
pub fn run_research_opt(
    lab: &mut AlfarsLab,
    signal: &ResearchSignalInput,
    spec: &ResearchOptSpec,
    extras: &ResearchOptExtras,
    window: Option<DateRange>,
    at: Option<Date>,
    initial_weights: Option<&[f64]>,
    cutoff: Timestamp,
    max_bytes: u64,
    max_threads: Option<usize>,
) -> Result<ResearchOptResult, LabError> {
    let t0 = Instant::now();
    spec.validate_with_extras(extras)?;
    if signal.lag_sessions != 1 {
        return Err(LabError::Lookahead {
            detail: format!(
                "lab.opt.optimize requires lag_sessions == 1, got {}",
                signal.lag_sessions
            ),
        });
    }
    let (start_idx, end_idx) = resolve_date_slice(&signal.dates, window, at)?;
    let end_civil = Date::try_from(signal.dates[end_idx])
        .map_err(|e| LabError::Internal(format!("opt end date out of range: {e}")))?;
    check_lookahead(end_civil, cutoff)?;

    let n = signal.instruments.len();
    if let Some(iw) = initial_weights
        && iw.len() != n
    {
        return Err(LabError::Internal(format!(
            "initial_weights length {} != n_instruments ({n})",
            iw.len()
        )));
    }

    let ctx = prepare_opt_context(lab, signal, spec, extras, cutoff, max_bytes, max_threads)?;

    let out_len = end_idx - start_idx + 1;
    let allow_cov_warmup = at.is_none() && out_len > 1;
    let mut out_dates = Vec::with_capacity(out_len);
    let mut out_values = Vec::with_capacity(out_len * n);
    let mut diag = OptDiagnostics {
        dates: Vec::with_capacity(out_len),
        n_holdings: Vec::with_capacity(out_len),
        turnover_1way: Vec::with_capacity(out_len),
        turnover_2way: Vec::with_capacity(out_len),
        cash_weight: Vec::with_capacity(out_len),
        max_weight: Vec::with_capacity(out_len),
        min_pos_weight: Vec::with_capacity(out_len),
        max_group_weight: Vec::with_capacity(out_len),
        solver_status: Vec::with_capacity(out_len),
        max_constraint_residual: Vec::with_capacity(out_len),
    };

    let mut h_prev = initial_weights.map_or_else(|| vec![0.0_f64; n], |w| w.to_vec());
    let anchor_idx = resolve_rebalance_anchor_idx(&signal.dates, signal, start_idx, end_idx, spec);
    let use_drift_trigger =
        spec.drift_band.is_some_and(|db| db > 0.0) || spec.max_hold_days.is_some();
    let mut has_rebalanced = false;
    let mut days_since_rebalance: usize = 0;
    let mut prev_eligible = vec![false; n];

    for t in start_idx..=end_idx {
        let d = signal
            .dates
            .get(t)
            .copied()
            .ok_or_else(|| LabError::Internal("opt date index out of bounds".into()))?;
        let d_str = Date::try_from(d)
            .map(format_ymd)
            .unwrap_or_else(|_| format!("day-{}", d.days()));
        let (w_t, status, max_res) = if !use_drift_trigger {
            if is_rebalance_day(t, anchor_idx, spec) {
                let sol = solve_single_date(
                    t,
                    &d_str,
                    signal,
                    &ctx,
                    spec,
                    &h_prev,
                    None,
                    None,
                    allow_cov_warmup,
                )?;
                (sol.weights, sol.status, sol.max_residual)
            } else {
                let drifted = if t > start_idx {
                    drift_weights_causal(&h_prev, t, n, &ctx, spec.mode)
                } else {
                    h_prev.clone()
                };
                let (w_off, changed) =
                    apply_off_rebalance_hard_exits(t, n, &ctx, spec, &drifted, None);
                let st = if changed {
                    "hard_exit_off_cadence".to_string()
                } else {
                    "hold_off_cadence".to_string()
                };
                (w_off, st, 0.0)
            }
        } else {
            if has_rebalanced {
                days_since_rebalance = days_since_rebalance.saturating_add(1);
            }
            let drifted = if t > start_idx {
                drift_weights_causal(&h_prev, t, n, &ctx, spec.mode)
            } else {
                h_prev.clone()
            };
            if !is_rebalance_day(t, anchor_idx, spec) {
                let (w_off, changed) =
                    apply_off_rebalance_hard_exits(t, n, &ctx, spec, &drifted, None);
                let st = if changed {
                    "hard_exit_off_cadence".to_string()
                } else {
                    "hold_off_cadence".to_string()
                };
                (w_off, st, 0.0)
            } else {
                let sol = solve_single_date(
                    t,
                    &d_str,
                    signal,
                    &ctx,
                    spec,
                    &drifted,
                    None,
                    None,
                    allow_cov_warmup,
                )?;
                if matches!(
                    sol.status.as_str(),
                    "warmup_cov" | "no_eligible" | "skipped_no_signal" | "skipped_empty"
                ) {
                    (sol.weights, sol.status, sol.max_residual)
                } else {
                    let max_diff = sol
                        .weights
                        .iter()
                        .zip(&drifted)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    let eligible_changed = has_rebalanced && prev_eligible != sol.eligible_mask;
                    let drift_exceeded =
                        spec.drift_band.is_some_and(|db| db > 0.0 && max_diff >= db);
                    let hold_cap_hit = spec
                        .max_hold_days
                        .is_some_and(|mhd| days_since_rebalance >= mhd);
                    let should_rebalance =
                        !has_rebalanced || eligible_changed || drift_exceeded || hold_cap_hit;
                    if should_rebalance {
                        has_rebalanced = true;
                        days_since_rebalance = 0;
                        prev_eligible = sol.eligible_mask;
                        (sol.weights, sol.status, sol.max_residual)
                    } else {
                        let (w_off, changed) =
                            apply_off_rebalance_hard_exits(t, n, &ctx, spec, &drifted, None);
                        let st = if changed {
                            "hard_exit_off_cadence".to_string()
                        } else {
                            "hold_off_cadence".to_string()
                        };
                        (w_off, st, 0.0)
                    }
                }
            }
        };

        let to2: f64 = w_t.iter().zip(&h_prev).map(|(a, b)| (a - b).abs()).sum();
        let to1 = 0.5 * to2;
        let mut n_hold = 0usize;
        let mut max_w = 0.0_f64;
        let mut min_pos = f64::INFINITY;
        let mut sum_w = 0.0_f64;
        for &wt in &w_t {
            sum_w += wt;
            if wt.abs() > 1e-8 {
                n_hold += 1;
                max_w = max_w.max(wt.abs());
                min_pos = min_pos.min(wt.abs());
            }
        }
        let cash_w = match spec.mode {
            ResearchOptMode::LongOnly => (1.0 - sum_w).max(0.0),
            ResearchOptMode::MarketNeutral | ResearchOptMode::Signed => 0.0,
        };
        let max_grp = compute_row_group_max(&w_t, t, n, &ctx);

        out_dates.push(d);
        out_values.extend_from_slice(&w_t);
        diag.dates.push(d_str);
        diag.n_holdings.push(n_hold);
        diag.turnover_1way.push(to1);
        diag.turnover_2way.push(to2);
        diag.cash_weight.push(cash_w);
        diag.max_weight.push(max_w);
        diag.min_pos_weight
            .push(if n_hold > 0 { min_pos } else { f64::NAN });
        diag.max_group_weight.push(max_grp);
        diag.solver_status.push(status);
        diag.max_constraint_residual.push(max_res);

        h_prev = w_t;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let summary = build_opt_summary(&diag, n, elapsed_ms);
    let (canon_insts, canon_syms, canon_vals) = canonicalize_symbol_order_2d(
        &signal.instruments,
        &signal.symbols,
        &out_values,
        out_dates.len(),
    );
    let fingerprint = opt_result_fingerprint(&out_dates, &canon_insts, &canon_vals, spec);

    Ok(ResearchOptResult {
        dates: out_dates,
        instruments: canon_insts,
        symbols: canon_syms,
        values: canon_vals,
        lag_sessions: 1,
        solver: spec.solver.as_str().into(),
        mode: spec.mode.as_str().into(),
        fingerprint,
        diagnostics: diag,
        summary,
    })
}

/// Closed-loop drifted-weight optimization + explicit account execution (`lab.backtest(sig, optimizer=spec)`
/// and `lab.opt.backtest(sig, ...)`).
#[allow(clippy::too_many_arguments)]
pub fn run_closed_loop_opt_backtest(
    lab: &mut AlfarsLab,
    signal: &ResearchSignalInput,
    spec: &ResearchOptSpec,
    extras: &ResearchOptExtras,
    window: Option<DateRange>,
    mut base_req: ExplicitWeightsRequest,
    min_trade_delta: f64,
) -> Result<ClosedLoopBacktestResult, LabError> {
    let t0 = Instant::now();
    spec.validate_with_extras(extras)?;
    if spec.mode != ResearchOptMode::LongOnly {
        return Err(LabError::Internal(
            "closed-loop account backtest currently supports mode='long_only'; use standalone lab.opt.optimize(..., mode='market_neutral'|'signed') -> lab.backtest(opt_res) for signed portfolios"
                .into(),
        ));
    }
    if signal.lag_sessions != 1 {
        return Err(LabError::Lookahead {
            detail: format!(
                "closed-loop opt backtest requires lag_sessions == 1, got {}",
                signal.lag_sessions
            ),
        });
    }
    let (start_idx, end_idx) = resolve_date_slice(&signal.dates, window, None)?;
    let end_date = signal
        .dates
        .get(end_idx)
        .ok_or_else(|| LabError::Internal("end_idx out of bounds".into()))?;
    let end_civil = Date::try_from(*end_date)
        .map_err(|e| LabError::Internal(format!("opt backtest end date out of range: {e}")))?;
    check_lookahead(end_civil, base_req.research_cutoff)?;

    let n_assets = signal.instruments.len();
    let slice_dates = signal
        .dates
        .get(start_idx..=end_idx)
        .ok_or_else(|| LabError::Internal("date slice out of bounds".into()))?
        .to_vec();
    let n_dates = slice_dates.len();
    if n_dates < 2 {
        return Err(LabError::Internal(
            "closed-loop opt backtest requires at least 2 trading sessions".into(),
        ));
    }

    // Prepare strictly t-1 lagged opt context over full signal history (preserves lookback!).
    let ctx = prepare_opt_context(
        lab,
        signal,
        spec,
        extras,
        base_req.research_cutoff,
        base_req.max_task_allocation_bytes,
        base_req.max_threads,
    )?;

    // Build/load market panel over the backtest window using the exact same market loader as t2_weights.
    base_req.dates = slice_dates.clone();
    base_req.instruments = signal.instruments.clone();
    base_req.symbols = signal.symbols.clone();
    if let Some(ref out_p) = signal.outside_participation {
        let start_cell = start_idx.saturating_mul(n_assets);
        let end_cell = (end_idx + 1).saturating_mul(n_assets);
        base_req.outside_participation = Some(
            out_p
                .get(start_cell..end_cell)
                .ok_or_else(|| {
                    LabError::Internal("outside_participation slice out of bounds".into())
                })?
                .to_vec(),
        );
    }
    let caller_bytes = (signal.values.len() as u64) * 8;
    let (_mk, market, _hit) = load_or_build_market(lab, &base_req, caller_bytes)?;
    let adv_plane = load_optional_adv_plane(lab, &base_req)?;
    let states = decode_states(&market.states)?;
    let exec_prices = select_execution_prices(&market, base_req.execution);
    let daily_costs = resolve_daily_costs(&slice_dates, &base_req.cost, base_req.fee_schedule);

    let extra_lag = base_req.extra_lag_sessions;
    let warmup_days: usize = if start_idx == 0 { 1 } else { 0 };
    let eff_warmup_days = warmup_days.saturating_add(extra_lag).min(n_dates);
    let schedule = match base_req.rebalance {
        ExplicitRebalance::Daily => RebalanceSchedule::Daily,
        ExplicitRebalance::Sparse { threshold } => RebalanceSchedule::Sparse { threshold },
    };
    let nav_cfg = NavAccountConfig {
        booksize: base_req.booksize,
        schedule,
        warmup_days: eff_warmup_days,
        allow_cash: true,
        allow_short: matches!(
            spec.mode,
            ResearchOptMode::MarketNeutral | ResearchOptMode::Signed
        ),
        lot_size: base_req.lot_size,
        lot_rounding: base_req.lot_rounding,
        slippage_model: base_req.slippage_model,
        min_trade_delta,
        contract_multipliers: base_req.contract_multipliers.clone(),
        min_commission: base_req.min_commission,
        buy_commission_rate: base_req.buy_commission_rate,
        sell_commission_rate: base_req.sell_commission_rate,
        ..Default::default()
    };

    let mut diag = OptDiagnostics {
        dates: slice_dates
            .iter()
            .map(|&d| {
                Date::try_from(d)
                    .map(format_ymd)
                    .unwrap_or_else(|_| format!("day-{}", d.days()))
            })
            .collect(),
        n_holdings: vec![0; n_dates],
        turnover_1way: vec![0.0; n_dates],
        turnover_2way: vec![0.0; n_dates],
        cash_weight: vec![1.0; n_dates],
        max_weight: vec![0.0; n_dates],
        min_pos_weight: vec![f64::NAN; n_dates],
        max_group_weight: vec![0.0; n_dates],
        solver_status: vec!["warmup".into(); n_dates],
        max_constraint_residual: vec![0.0; n_dates],
    };

    let anchor_idx = resolve_rebalance_anchor_idx(&signal.dates, signal, start_idx, end_idx, spec);
    let use_drift_trigger =
        spec.drift_band.is_some_and(|db| db > 0.0) || spec.max_hold_days.is_some();
    let mut has_rebalanced = false;
    let mut days_since_rebalance: usize = 0;
    let mut prev_eligible = vec![false; n_assets];

    let mut decide = |local_t: usize,
                      h_prev: &[f64],
                      can_buy: &[bool],
                      can_sell: &[bool],
                      _tot_eq: f64|
     -> Result<Option<Vec<f64>>, alfars_executor::ExecError> {
        let full_t = start_idx + local_t;
        let Some(sig_t) = full_t.checked_sub(extra_lag) else {
            return Ok(None);
        };
        if use_drift_trigger && has_rebalanced {
            days_since_rebalance = days_since_rebalance.saturating_add(1);
        }
        if !is_rebalance_day(sig_t, anchor_idx, spec) {
            let (w_off, changed) =
                apply_off_rebalance_hard_exits(sig_t, n_assets, &ctx, spec, h_prev, Some(can_sell));
            if changed {
                if let Some(slot) = diag.solver_status.get_mut(local_t) {
                    *slot = "hard_exit_off_cadence".to_string();
                }
                if let Some(slot) = diag.max_constraint_residual.get_mut(local_t) {
                    *slot = 0.0;
                }
                return Ok(Some(w_off));
            }
            if let Some(slot) = diag.solver_status.get_mut(local_t) {
                *slot = "hold_off_cadence".to_string();
            }
            if let Some(slot) = diag.max_constraint_residual.get_mut(local_t) {
                *slot = 0.0;
            }
            return Ok(None);
        }
        let d_str = diag.dates.get(local_t).map_or("", String::as_str);
        let sol = solve_single_date(
            sig_t,
            d_str,
            signal,
            &ctx,
            spec,
            h_prev,
            Some(can_buy),
            Some(can_sell),
            true,
        )
        .map_err(|e| alfars_executor::ExecError::Internal(format!("{e:?}")))?;
        if !use_drift_trigger
            || matches!(
                sol.status.as_str(),
                "warmup_cov" | "no_eligible" | "skipped_no_signal" | "skipped_empty"
            )
        {
            if let Some(slot) = diag.solver_status.get_mut(local_t) {
                *slot = sol.status;
            }
            if let Some(slot) = diag.max_constraint_residual.get_mut(local_t) {
                *slot = sol.max_residual;
            }
            return Ok(Some(sol.weights));
        }

        let max_diff = sol
            .weights
            .iter()
            .zip(h_prev)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let eligible_changed = has_rebalanced && prev_eligible != sol.eligible_mask;
        let drift_exceeded = spec.drift_band.is_some_and(|db| db > 0.0 && max_diff >= db);
        let hold_cap_hit = spec
            .max_hold_days
            .is_some_and(|mhd| days_since_rebalance >= mhd);
        let should_rebalance =
            !has_rebalanced || eligible_changed || drift_exceeded || hold_cap_hit;
        if should_rebalance {
            has_rebalanced = true;
            days_since_rebalance = 0;
            prev_eligible = sol.eligible_mask;
            if let Some(slot) = diag.solver_status.get_mut(local_t) {
                *slot = sol.status;
            }
            if let Some(slot) = diag.max_constraint_residual.get_mut(local_t) {
                *slot = sol.max_residual;
            }
            Ok(Some(sol.weights))
        } else {
            let (w_off, changed) =
                apply_off_rebalance_hard_exits(sig_t, n_assets, &ctx, spec, h_prev, Some(can_sell));
            if changed {
                if let Some(slot) = diag.solver_status.get_mut(local_t) {
                    *slot = "hard_exit_off_cadence".to_string();
                }
                if let Some(slot) = diag.max_constraint_residual.get_mut(local_t) {
                    *slot = 0.0;
                }
                Ok(Some(w_off))
            } else {
                if let Some(slot) = diag.solver_status.get_mut(local_t) {
                    *slot = "hold_off_cadence".to_string();
                }
                if let Some(slot) = diag.max_constraint_residual.get_mut(local_t) {
                    *slot = 0.0;
                }
                Ok(None)
            }
        }
    };

    let nav_out = run_nav_account_closed_loop(
        &market.close,
        exec_prices,
        &states,
        adv_plane.as_deref(),
        n_dates,
        n_assets,
        &base_req.cost,
        daily_costs.as_deref(),
        &nav_cfg,
        &mut decide,
    )
    .map_err(|e| {
        let exec_field = crate::t2_weights::explicit_execution_field_name(base_req.execution);
        let enriched = crate::t2_weights::enrich_executor_coords(
            &e.to_string(),
            &slice_dates,
            &signal.symbols,
            exec_field,
        );
        LabError::Internal(format!("closed-loop opt account kernel: {enriched}"))
    })?;

    // Populate EOD realized diagnostics
    diag.n_holdings.copy_from_slice(&nav_out.n_holdings);
    diag.turnover_2way.copy_from_slice(&nav_out.turnover);
    for (dst, &to2) in diag.turnover_1way.iter_mut().zip(&nav_out.turnover) {
        *dst = 0.5 * to2;
    }
    diag.cash_weight.copy_from_slice(&nav_out.cash_ratio);
    for (local_t, w_row) in nav_out.realized_weights.chunks_exact(n_assets).enumerate() {
        let mut max_w = 0.0_f64;
        let mut min_pos = f64::INFINITY;
        for &wt in w_row {
            if wt > 1e-8 {
                max_w = max_w.max(wt);
                min_pos = min_pos.min(wt);
            }
        }
        if let Some(slot) = diag.max_weight.get_mut(local_t) {
            *slot = max_w;
        }
        let n_hold = nav_out.n_holdings.get(local_t).copied().unwrap_or(0);
        if let Some(slot) = diag.min_pos_weight.get_mut(local_t) {
            *slot = if n_hold > 0 { min_pos } else { f64::NAN };
        }
        if let Some(slot) = diag.max_group_weight.get_mut(local_t) {
            *slot = compute_row_group_max(w_row, start_idx + local_t, n_assets, &ctx);
        }
    }

    // Build BacktestSummary using realized weights
    base_req.weights = nav_out.realized_weights.clone();
    let summary = summarize_backtest(
        &base_req,
        eff_warmup_days,
        &nav_out.ret,
        &nav_out.nav,
        &nav_out.turnover,
        true,
    );
    let report = ExplicitWeightsReport {
        schema_version: "explicit-weights-result-v6".into(),
        dates: slice_dates,
        returns: nav_out.ret,
        nav: nav_out.nav,
        pnl: nav_out.pnl,
        turnover: nav_out.turnover,
        summary,
        cache_hit: false,
        turnover_convention: "two_sided".into(),
        cost: Some(nav_out.cost),
        n_holdings: Some(nav_out.n_holdings),
        cash_ratio: Some(nav_out.cash_ratio),
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let opt_summary = build_opt_summary(&diag, n_assets, elapsed_ms);

    Ok(ClosedLoopBacktestResult {
        report,
        symbols: signal.symbols.clone(),
        weights: nav_out.realized_weights,
        opt_diagnostics: diag,
        opt_summary,
    })
}

#[cfg(test)]
mod af153_154_156_tests {
    use super::*;
    use crate::live_predict::{LiveOptExtras, solve_live_opt_step_with_extras};

    #[test]
    fn af153_ewma_spec_parsing_and_validation() {
        assert_eq!(
            ResearchCovModel::parse("ewma").unwrap(),
            ResearchCovModel::Ewma
        );
        assert_eq!(ResearchCovModel::Ewma.as_str(), "ewma");

        let mut spec = ResearchOptSpec {
            solver: ResearchOptSolver::RiskBudget,
            covariance: ResearchCovModel::Ewma,
            ..Default::default()
        };
        assert_eq!(spec.cov_halflife, 60.0);
        assert_eq!(spec.cov_diag_shrink, 0.10);
        assert!(spec.validate().is_ok());

        spec.cov_halflife = 0.0;
        assert!(spec.validate().is_err());
        spec.cov_halflife = -5.0;
        assert!(spec.validate().is_err());
        spec.cov_halflife = f64::NAN;
        assert!(spec.validate().is_err());
        spec.cov_halflife = 30.0;

        spec.cov_diag_shrink = -0.01;
        assert!(spec.validate().is_err());
        spec.cov_diag_shrink = 1.01;
        assert!(spec.validate().is_err());
        spec.cov_diag_shrink = f64::INFINITY;
        assert!(spec.validate().is_err());
        spec.cov_diag_shrink = 0.0;
        assert!(spec.validate().is_ok());
        spec.cov_diag_shrink = 1.0;
        assert!(spec.validate().is_ok());
    }

    #[test]
    fn af154_drift_band_and_max_hold_days_validation() {
        let mut spec = ResearchOptSpec::default();
        spec.drift_band = Some(0.05);
        spec.max_hold_days = Some(20);
        assert!(spec.validate().is_ok());

        spec.drift_band = Some(0.0);
        assert!(spec.validate().is_ok());

        spec.drift_band = Some(-0.01);
        assert!(spec.validate().is_err());
        spec.drift_band = Some(f64::NAN);
        assert!(spec.validate().is_err());
        spec.drift_band = Some(0.05);

        spec.max_hold_days = Some(0);
        assert!(spec.validate().is_err());
    }

    #[test]
    fn af156_group_risk_budget_validation_and_resolution() {
        let mut spec = ResearchOptSpec {
            solver: ResearchOptSolver::RiskBudget,
            covariance: ResearchCovModel::Ewma,
            risk_budgets: Some(RiskBudgetsSpec::EqualGroup),
            ..Default::default()
        };
        // Requires group=
        let err = spec.validate().unwrap_err();
        assert!(
            err.to_string()
                .contains("risk_budgets='equal_group' / group_risk_budgets requires group=")
        );

        // Rejected for ERC / QP / KKT
        spec.group_field = Some("bucket_id".into());
        assert!(spec.validate().is_ok());
        spec.solver = ResearchOptSolver::Erc;
        assert!(spec.validate().is_err());
        spec.solver = ResearchOptSolver::Qp;
        assert!(spec.validate().is_err());
        spec.solver = ResearchOptSolver::Kkt;
        assert!(spec.validate().is_err());

        // GroupMap validation
        spec.solver = ResearchOptSolver::RiskBudget;
        spec.risk_budgets = Some(RiskBudgetsSpec::GroupMap(BTreeMap::from([
            ("1".into(), 0.4),
            ("2".into(), 0.6),
        ])));
        assert!(spec.validate().is_ok());
        spec.group_field = None;
        assert!(spec.validate().is_err());
        spec.group_field = Some("bucket_id".into());

        spec.risk_budgets = Some(RiskBudgetsSpec::GroupMap(BTreeMap::from([
            ("1".into(), -0.1),
            ("2".into(), 0.6),
        ])));
        assert!(spec.validate().is_err());
        spec.risk_budgets = Some(RiskBudgetsSpec::GroupMap(BTreeMap::from([
            ("1".into(), 0.0),
            ("2".into(), 0.0),
        ])));
        assert!(spec.validate().is_err());

        // Resolution: EqualGroup with 3 assets in group "eq", 1 in "bond", 1 missing (-1)
        let labels = vec![
            Some("eq".to_string()),
            Some("eq".to_string()),
            Some("eq".to_string()),
            Some("bond".to_string()),
            None,
        ];
        let b_eq =
            resolve_group_risk_budgets(&RiskBudgetsSpec::EqualGroup, &[0, 1, 2, 3, 4], &labels)
                .unwrap();
        assert!((b_eq[0] - 1.0 / 6.0).abs() < 1e-12);
        assert!((b_eq[1] - 1.0 / 6.0).abs() < 1e-12);
        assert!((b_eq[2] - 1.0 / 6.0).abs() < 1e-12);
        assert!((b_eq[3] - 0.5).abs() < 1e-12);
        assert_eq!(b_eq[4], 0.0);

        // Resolution: GroupMap with numeric float key normalization & active group renormalization
        let gmap = RiskBudgetsSpec::GroupMap(BTreeMap::from([
            ("1.0".into(), 0.4),
            ("2".into(), 0.4),
            ("3".into(), 0.2),
        ]));
        let num_labels = group_labels_row_from_ids(&[1, 1, 2, -1], None, None);
        let b_gm = resolve_group_risk_budgets(&gmap, &[0, 1, 2, 3], &num_labels).unwrap();
        // Active groups: "1" (w=0.4) and "2" (w=0.4) -> total_w=0.8 -> 0.5 each -> [0.25, 0.25, 0.5, 0.0]
        assert!((b_gm[0] - 0.25).abs() < 1e-12);
        assert!((b_gm[1] - 0.25).abs() < 1e-12);
        assert!((b_gm[2] - 0.50).abs() < 1e-12);
        assert_eq!(b_gm[3], 0.0);
    }

    #[test]
    fn af153_af156_live_opt_ewma_equal_group_exact_risk_contributions() {
        let t_rows = 60;
        let n = 4; // 3 equities in "eq" + 1 bond in "bond"
        let mut state = 0xAF156_u64;
        let mut next_u = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        let mut rets = vec![0.0_f64; t_rows * n];
        for t in 0..t_rows {
            let mkt = next_u() * 0.02;
            for j in 0..3 {
                rets[t * n + j] = 0.6 * mkt + next_u() * 0.015;
            }
            rets[t * n + 3] = -0.1 * mkt + next_u() * 0.002;
        }
        let symbols = vec![
            "SPY".to_string(),
            "QQQ".to_string(),
            "IWM".to_string(),
            "TLT".to_string(),
        ];
        let group_map = BTreeMap::from([
            ("SPY".to_string(), 1),
            ("QQQ".to_string(), 1),
            ("IWM".to_string(), 1),
            ("TLT".to_string(), 0),
        ]);
        let group_labels = BTreeMap::from([(0, "bond".to_string()), (1, "eq".to_string())]);
        let spec = ResearchOptSpec {
            solver: ResearchOptSolver::RiskBudget,
            mode: ResearchOptMode::LongOnly,
            covariance: ResearchCovModel::Ewma,
            cov_lookback: 60,
            cov_min_obs: 20,
            cov_halflife: 30.0,
            cov_diag_shrink: 0.10,
            group_map: Some(group_map),
            group_labels: Some(group_labels),
            risk_budgets: Some(RiskBudgetsSpec::EqualGroup),
            ..Default::default()
        };
        let signal_row = vec![1.0; n];
        let gids = vec![1, 1, 1, 0];
        let extras = LiveOptExtras {
            symbols: Some(symbols.as_slice()),
            ..Default::default()
        };
        let outcome = solve_live_opt_step_with_extras(
            "2025-03-31",
            &[],
            t_rows - 1,
            &signal_row,
            None,
            None,
            None,
            None,
            Some(&gids),
            None,
            None,
            Some(&rets),
            &spec,
            None,
            &extras,
        )
        .unwrap();

        assert_eq!(outcome.solver_status, "solved");
        assert_eq!(outcome.eligible_mask, vec![true; n]);
        assert!((outcome.weights.iter().sum::<f64>() - 1.0).abs() < 1e-8);

        // Verify exact group risk contributions under EWMA covariance: 50% eq, 50% bond!
        let cov = ewma_covariance_pairwise_psd(&rets, t_rows, n, 20, 30.0, 0.10).unwrap();
        let mut sw = vec![0.0; n];
        for i in 0..n {
            for j in 0..n {
                sw[i] += cov[i * n + j] * outcome.weights[j];
            }
        }
        let port_var: f64 = outcome.weights.iter().zip(&sw).map(|(w, s)| w * s).sum();
        let rcs: Vec<f64> = outcome
            .weights
            .iter()
            .zip(&sw)
            .map(|(w, s)| (w * s) / port_var)
            .collect();
        let rc_eq = rcs[0] + rcs[1] + rcs[2];
        let rc_bond = rcs[3];
        assert!(
            (rc_eq - 0.5).abs() < 1e-6,
            "expected eq group RC = 0.5, got {rc_eq}"
        );
        assert!(
            (rc_bond - 0.5).abs() < 1e-6,
            "expected bond group RC = 0.5, got {rc_bond}"
        );
    }
}
