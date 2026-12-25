//! Declarative research portfolio optimization specification, solver/covariance
//! enums, signal/extras inputs, and result/diagnostic carriers (`AF-021..025`).

use std::collections::{BTreeMap, BTreeSet};

use alfars_book::prep::{AlphaTransform, DisqualifiedPolicy, PortfolioMode};
use alfars_core::ids::InstrumentId;
use alfars_core::time::TradingDate;
use alfars_risk::cov::masked::MaskedCovarianceMethod;
use serde::{Deserialize, Serialize};

use crate::error::LabError;
use crate::execution::t2_weights::ExplicitWeightsReport;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchOptSolver {
    #[default]
    Kkt,
    Qp,
    Admm,
    Erc,
    RiskBudget,
}

impl ResearchOptSolver {
    pub fn parse(s: &str) -> Result<Self, LabError> {
        match s {
            "kkt" | "KKT" => Ok(Self::Kkt),
            "qp" | "QP" | "clarabel" => Ok(Self::Qp),
            "admm" | "ADMM" => Ok(Self::Admm),
            "erc" | "ERC" => Ok(Self::Erc),
            "risk_budget" | "RISK_BUDGET" => Ok(Self::RiskBudget),
            other => Err(LabError::Internal(format!(
                "unknown optimizer solver {other:?} (expected 'kkt', 'qp', 'admm', 'erc', or 'risk_budget')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Kkt => "kkt",
            Self::Qp => "qp",
            Self::Admm => "admm",
            Self::Erc => "erc",
            Self::RiskBudget => "risk_budget",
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
    FactorModel,
}

impl ResearchCovModel {
    pub fn parse(s: &str) -> Result<Self, LabError> {
        match s {
            "none" => Ok(Self::None),
            "diagonal" => Ok(Self::Diagonal),
            "ledoit_wolf" => Ok(Self::LedoitWolf),
            "sample" => Ok(Self::Sample),
            "ewma" => Ok(Self::Ewma),
            "factor_model" => Ok(Self::FactorModel),
            other => Err(LabError::Internal(format!(
                "unknown covariance model {other:?} (expected 'none', 'diagonal', 'ledoit_wolf', 'sample', 'ewma', or 'factor_model')"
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
            Self::FactorModel => "factor_model",
        }
    }

    pub(crate) fn to_masked_method(
        self,
        halflife: f64,
        diag_shrink: f64,
    ) -> Option<MaskedCovarianceMethod> {
        match self {
            Self::None | Self::FactorModel => None,
            Self::Diagonal => Some(MaskedCovarianceMethod::Diagonal),
            Self::LedoitWolf => Some(MaskedCovarianceMethod::LedoitWolf),
            Self::Sample => Some(MaskedCovarianceMethod::Sample),
            Self::Ewma => Some(MaskedCovarianceMethod::Ewma {
                halflife,
                diag_shrink,
            }),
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

/// Reusable, solver-agnostic optimizer specification backing `alfars.BookSpec`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResearchOptSpec {
    pub solver: ResearchOptSolver,
    pub mode: PortfolioMode,
    pub mask_expr: Option<String>,
    pub alpha_transform: AlphaTransform,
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
    /// Optional per-entry labels corresponding to `style_exprs` when `styles` is provided as a mapping (`AF-023`).
    #[serde(default)]
    pub style_labels: Vec<String>,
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
    /// Optional symmetric active group weight deviation cap `|sum_{i in g} (w_i - w_{b,i})| <= delta`.
    #[serde(default)]
    pub group_active_bound: Option<f64>,
    /// Optional cap on total weight allocated to off-benchmark assets (`w_{b,i} <= 1e-12`).
    #[serde(default)]
    pub max_off_benchmark_weight: Option<f64>,
    /// Optional hard ex-ante tracking-error ceiling `||(Sigma)^{1/2}(w - w_ref)||_2 <= te_max`.
    #[serde(default)]
    pub max_ex_ante_te: Option<f64>,
    /// Optional cross-sectional Ridge penalty `lambda > 0` for `covariance="factor_model"`.
    #[serde(default)]
    pub factor_ridge_lambda: Option<f64>,
    /// Optional diagonal shrinkage intensity in `[0.0, 1.0]` for `covariance="factor_model"`.
    #[serde(default)]
    pub factor_shrinkage: Option<f64>,
    /// Optional ADMM penalty hint `rho > 0` for `solver="admm"`.
    #[serde(default)]
    pub admm_rho: Option<f64>,
    /// Optional ADMM over-relaxation factor `omega in [1.0, 1.95]` for `solver="admm"`.
    #[serde(default)]
    pub admm_omega: Option<f64>,
    /// Whether `solver="admm"` falls back to Clarabel on unsupported cones/non-convergence (default `true`).
    #[serde(default)]
    pub admm_fallback_clarabel: Option<bool>,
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
            mode: PortfolioMode::LongOnly,
            mask_expr: None,
            alpha_transform: AlphaTransform::None,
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
            style_labels: Vec::new(),
            style_neutral: false,
            style_bound_scalar: None,
            style_bound_map: None,
            benchmark_expr: None,
            benchmark_weights: None,
            active_risk: None,
            max_active_weight: None,
            group_active_bound: None,
            max_off_benchmark_weight: None,
            max_ex_ante_te: None,
            factor_ridge_lambda: None,
            factor_shrinkage: None,
            admm_rho: None,
            admm_omega: None,
            admm_fallback_clarabel: None,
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

    /// Resolve display/lookup names for each entry in `style_exprs`, preferring explicit
    /// mapping labels from `style_labels` and falling back to the expression string itself.
    #[must_use]
    pub fn resolved_style_names(&self) -> Vec<String> {
        self.style_exprs
            .iter()
            .enumerate()
            .map(|(idx, expr)| {
                self.style_labels
                    .get(idx)
                    .filter(|s| !s.is_empty())
                    .cloned()
                    .unwrap_or_else(|| expr.clone())
            })
            .collect()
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
        if !self.style_labels.is_empty() && self.style_labels.len() != self.style_exprs.len() {
            return Err(LabError::Internal(format!(
                "BookSpec.style_labels length {} must match style_exprs length {}",
                self.style_labels.len(),
                self.style_exprs.len()
            )));
        }

        match self.solver {
            ResearchOptSolver::Kkt => {
                if self.mode != PortfolioMode::LongOnly {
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
                if self.active_risk == Some(true)
                    || self.max_active_weight.is_some()
                    || self.group_active_bound.is_some()
                    || self.max_off_benchmark_weight.is_some()
                    || self.max_ex_ante_te.is_some()
                {
                    return Err(LabError::Internal(
                        "active_risk / max_active_weight / group_active_bound / max_off_benchmark_weight / max_ex_ante_te require solver='qp' or 'admm'".into(),
                    ));
                }
                if self.risk_budgets.is_some() || has_external_risk_budgets {
                    return Err(LabError::Internal(
                        "risk_budgets is only valid for solver='risk_budget' or 'erc'".into(),
                    ));
                }
            }
            ResearchOptSolver::Qp | ResearchOptSolver::Admm => {
                if self.risk_budgets.is_some() || has_external_risk_budgets {
                    return Err(LabError::Internal(
                        "risk_budgets is only valid for solver='risk_budget' or 'erc'".into(),
                    ));
                }
            }
            ResearchOptSolver::Erc | ResearchOptSolver::RiskBudget => {
                if self.mode != PortfolioMode::LongOnly {
                    return Err(LabError::Internal(format!(
                        "solver='{}' requires mode='long_only' (got mode='{}')",
                        self.solver.as_str(),
                        self.mode.as_str()
                    )));
                }
                if self.covariance == ResearchCovModel::None {
                    return Err(LabError::Internal(format!(
                        "solver='{}' requires covariance='diagonal', 'ledoit_wolf', 'sample', 'ewma', or 'factor_model'",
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
                if self.active_risk == Some(true)
                    || self.max_active_weight.is_some()
                    || self.group_active_bound.is_some()
                    || self.max_off_benchmark_weight.is_some()
                    || self.max_ex_ante_te.is_some()
                {
                    return Err(LabError::Internal(format!(
                        "solver='{}' does not support active_risk / max_active_weight / group_active_bound / max_off_benchmark_weight / max_ex_ante_te",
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
        if let Some(delta) = self.group_active_bound {
            if !delta.is_finite() || delta < 0.0 {
                return Err(LabError::Internal(format!(
                    "BookSpec.group_active_bound must be finite >= 0 (got {delta})"
                )));
            }
            if !self.has_group() {
                return Err(LabError::Internal(
                    "BookSpec.group_active_bound requires group to be set".into(),
                ));
            }
        }
        if let Some(c_off) = self.max_off_benchmark_weight {
            if !c_off.is_finite() || c_off < 0.0 {
                return Err(LabError::Internal(format!(
                    "BookSpec.max_off_benchmark_weight must be finite >= 0 (got {c_off})"
                )));
            }
            if !has_benchmark {
                return Err(LabError::Internal(
                    "BookSpec.max_off_benchmark_weight requires benchmark_weights to be set".into(),
                ));
            }
        }
        if let Some(te_max) = self.max_ex_ante_te {
            if !te_max.is_finite() || te_max < 0.0 {
                return Err(LabError::Internal(format!(
                    "BookSpec.max_ex_ante_te must be finite >= 0 (got {te_max})"
                )));
            }
            if self.covariance == ResearchCovModel::None {
                return Err(LabError::Internal(
                    "BookSpec.max_ex_ante_te requires a covariance model".into(),
                ));
            }
        }
        if let Some(lam) = self.factor_ridge_lambda
            && (!lam.is_finite() || lam <= 0.0)
        {
            return Err(LabError::Internal(format!(
                "BookSpec.factor_ridge_lambda must be finite > 0 (got {lam})"
            )));
        }
        if let Some(shrink) = self.factor_shrinkage
            && (!shrink.is_finite() || !(0.0..=1.0).contains(&shrink))
        {
            return Err(LabError::Internal(format!(
                "BookSpec.factor_shrinkage must be in [0.0, 1.0] (got {shrink})"
            )));
        }
        if let Some(rho) = self.admm_rho
            && (!rho.is_finite() || rho <= 0.0)
        {
            return Err(LabError::Internal(format!(
                "BookSpec.admm_rho must be finite > 0 (got {rho})"
            )));
        }
        if let Some(omega) = self.admm_omega
            && (!omega.is_finite() || !(1.0..=1.95).contains(&omega))
        {
            return Err(LabError::Internal(format!(
                "BookSpec.admm_omega must be in [1.0, 1.95] (got {omega})"
            )));
        }

        if let Some((lo, hi)) = self.net_bounds {
            if self.mode != PortfolioMode::Signed {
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
            PortfolioMode::LongOnly => 1.0,
            PortfolioMode::MarketNeutral | PortfolioMode::Signed => 0.0,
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

/// Single asset rebalance trade row produced by [`ResearchOptResult::trades_from_map`].
#[derive(Debug, Clone, PartialEq)]
pub struct OptTradeRow {
    pub symbol: String,
    pub prev_weight: f64,
    pub target_weight: f64,
    pub delta_weight: f64,
    pub side: &'static str,
    pub turnover_1way: f64,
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

impl ResearchOptResult {
    /// Extract a non-zero `symbol -> weight` map from the session immediately
    /// preceding `target_date` (or the final session if `target_date` is absent
    /// or index 0).
    pub fn prev_weights_map_at(
        &self,
        target_date: TradingDate,
    ) -> Result<BTreeMap<String, f64>, LabError> {
        if self.dates.is_empty() {
            return Err(LabError::Internal(
                "prev_weights OptResult has no dates".into(),
            ));
        }
        let prev_row = match self.dates.iter().position(|&d| d == target_date) {
            Some(idx) if idx > 0 => idx - 1,
            _ => self.dates.len() - 1,
        };
        let p_n = self.symbols.len();
        let p_off = prev_row * p_n;
        let mut prev_map = BTreeMap::new();
        for (a, sym) in self.symbols.iter().enumerate() {
            let w = self.values.get(p_off + a).copied().unwrap_or(0.0);
            if w.abs() > 1e-12 {
                prev_map.insert(sym.clone(), w);
            }
        }
        Ok(prev_map)
    }

    /// Compute sorted rebalance trade rows (`|delta_weight| >= min_delta`) at
    /// `row_idx` relative to `prev_weights`, sorted descending by `|delta_weight|`
    /// with deterministic symbol tie-breaking.
    pub fn trades_from_map(
        &self,
        row_idx: usize,
        prev_weights: &BTreeMap<String, f64>,
        min_delta: f64,
    ) -> Result<(TradingDate, Vec<OptTradeRow>), LabError> {
        let target_date = *self
            .dates
            .get(row_idx)
            .ok_or_else(|| LabError::Internal("OptResult row_idx out of bounds".into()))?;
        let n_assets = self.symbols.len();
        let off = row_idx * n_assets;
        let mut target_map = BTreeMap::new();
        for (a, sym) in self.symbols.iter().enumerate() {
            let w = self.values.get(off + a).copied().unwrap_or(0.0);
            target_map.insert(sym.clone(), w);
        }
        let mut all_syms = BTreeSet::new();
        all_syms.extend(prev_weights.keys().cloned());
        all_syms.extend(target_map.keys().cloned());

        let mut rows = Vec::new();
        for symbol in all_syms {
            let prev_weight = prev_weights.get(&symbol).copied().unwrap_or(0.0);
            let target_weight = target_map.get(&symbol).copied().unwrap_or(0.0);
            let delta_weight = target_weight - prev_weight;
            if delta_weight.abs() < min_delta {
                continue;
            }
            rows.push(OptTradeRow {
                symbol,
                prev_weight,
                target_weight,
                delta_weight,
                side: if delta_weight > 0.0 { "BUY" } else { "SELL" },
                turnover_1way: 0.5 * delta_weight.abs(),
            });
        }
        rows.sort_by(|a, b| {
            b.delta_weight
                .abs()
                .total_cmp(&a.delta_weight.abs())
                .then_with(|| a.symbol.cmp(&b.symbol))
        });
        Ok((target_date, rows))
    }

    /// Return a flat row-major `(T, N)` execution weight matrix guaranteed to have
    /// exact-zero row 0 (1-session execution lag, `AF-045`).
    pub fn to_execution_weights(&self, shift: Option<bool>) -> Vec<f64> {
        let t = self.dates.len();
        let n = self.instruments.len();
        let mut out = vec![0.0_f64; t * n];
        if t == 0 || n == 0 {
            return out;
        }
        let row0_is_zero = self
            .values
            .get(..n)
            .is_none_or(|row0| row0.iter().all(|v| !v.is_finite() || v.abs() <= 1e-12));
        let do_shift = shift.unwrap_or(!row0_is_zero);
        if do_shift {
            for r in 1..t {
                if let (Some(dst), Some(src)) = (
                    out.get_mut(r * n..(r + 1) * n),
                    self.values.get((r - 1) * n..r * n),
                ) {
                    dst.copy_from_slice(src);
                }
            }
        } else if let (Some(dst), Some(src)) = (out.get_mut(n..), self.values.get(n..)) {
            dst.copy_from_slice(src);
        }
        out
    }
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
