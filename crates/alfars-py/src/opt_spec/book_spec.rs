//! Declarative `BookSpec` PyO3 class for single-sleeve portfolio optimization.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use alfars_lab::modeling::research_opt::{
    ResearchCovModel, ResearchOptExtras, ResearchOptSolver, ResearchOptSpec, RiskBudgetsSpec,
};

use super::parse::{
    extract_mapping_items, opt_spec_err, parse_benchmark_weights_arg, parse_group_arg,
    parse_net_bounds_arg, parse_risk_budgets_args, parse_style_bounds_arg, parse_styles_arg,
    parse_time_varying_scalar,
};
use crate::conversions::{extract_factor_lagged_plane, normalize_naive_date};
use crate::factor::PyFactor;

#[derive(Clone, Default)]
pub(crate) struct BookSpecPlaneFingerprints {
    pub(crate) mask: Option<String>,
    pub(crate) max_weight: Option<String>,
    pub(crate) min_weight: Option<String>,
    pub(crate) adv: Option<String>,
    pub(crate) styles: Vec<(String, String)>,
    pub(crate) benchmark_weights: Option<String>,
    pub(crate) risk_budgets: Option<String>,
    pub(crate) target_sum: Option<String>,
    pub(crate) gross_limit: Option<String>,
}

/// Reusable, solver-agnostic single-sleeve book construction & portfolio optimization specification
/// shared across standalone ``lab.opt.optimize(...)``, ``Pipeline(optimizer=spec)``, and closed-loop
/// ``lab.backtest(signal, optimizer=spec)`` / ``lab.opt.backtest(...)``.
///
/// Objective conventions (exact 1/2 quadratic scaling):
/// - ``solver="kkt"``: ``min (gamma/2) * ||w||_2^2 - alpha^T w + turnover_l1 * ||w - w_prev||_1``
///   subject to ``lb <= w <= ub``, ``sum(w) = target_sum``, group caps with glidepath, and hard 1-way
///   turnover cap (``max_turnover_1way``).
/// - ``solver="qp"`` (Clarabel): ``min (risk_aversion/2) * (w - w_b)^T Sigma (w - w_b)
///   + (regularization_l2/2) * ||w - w_b||_2^2 + (turnover_l2/2) * ||w - w_prev||_2^2
///   - alpha^T w + turnover_l1 * ||w - w_prev||_1`` subject to ``mode="long_only"|"market_neutral"|"signed"``,
///   optional group/style neutrality or bands (``styles`` + ``style_bounds``), active-risk &
///   ``max_active_weight`` around ``benchmark_weights`` (including ``"equal_weight"``),
///   ``net_bounds``, gross limits, and 1-way turnover caps.
/// - ``solver="erc"`` / ``"risk_budget"``: long-only equal-risk-contribution or risk-budgeting portfolio
///   matching ``risk_budgets`` (including ``"equal"`` / ``"equal_group"`` / mapping / vector / field / ``Factor``)
///   or ``group_risk_budgets`` under ``covariance="diagonal"|"ledoit_wolf"|"sample"|"ewma"``.
///
/// Covariance (``Sigma``) & alpha scaling guidance:
/// - ``Sigma`` is estimated in **daily return variance** units (typically ``~1e-4`` to ``5e-4``, i.e.
///   daily vol ~1%–2%), whereas ``alpha_transform="rank"`` / ``"zscore_clip"`` produces dimensionless
///   ``O(1)`` alpha scores. Balance risk variance against alpha by scaling ``risk_aversion`` accordingly
///   (e.g. ``1e3``–``1e5`` for ``O(1)`` alpha vs ``1``–``20`` when ``alpha`` is in daily expected return
///   units ``~1e-3``). ``turnover_l1`` is evaluated in the same units as alpha.
/// - ``covariance="ewma"`` computes causal pairwise-complete exponentially weighted covariance with
///   ``cov_halflife`` (in trading sessions) and variance-preserving diagonal shrinkage ``cov_diag_shrink``.
///
/// Rebalancing, active risk, and entry/hold hysteresis:
/// - Dual-mask hysteresis recipe: pair ``mask="U_entry"`` + ``disqualified_policy="hold"`` with
///   ``max_weight="where(U_hold, cap, 0.0)"`` (or ``where(in_universe('U_hold'), cap, 0.0)``) so
///   registered ``UniverseSpec`` names resolve causally as ``1.0 / 0.0`` predicates, held positions stay
///   capped inside ``U_hold``, and assets leaving ``U_hold`` force-exit via ``max_weight == 0.0``.
/// - Cadence & drift triggers: ``rebalance_every`` (aligned to ``rebalance_anchor``) controls scheduled
///   rebalances; ``drift_band`` skips off-band rebalances until max absolute weight drift exceeds the
///   threshold; ``max_hold_days`` forces a full rebalance after at most that many sessions.
/// - Active risk & directional bounds: set ``benchmark_weights="equal_weight"`` (or field/vector/``Factor``),
///   ``active_risk=True`` (defaults to ``True`` whenever ``benchmark_weights`` is set), and
///   ``max_active_weight`` to bound ``|w_i - w_{b,i}|``. In ``mode="signed"``, ``net_bounds=(lo, hi)``
///   constrains net exposure ``lo <= sum(w) <= hi`` (mutually exclusive with ``target_sum``).
#[pyclass(name = "BookSpec", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyBookSpec {
    pub(crate) inner: ResearchOptSpec,
    pub(crate) extras: ResearchOptExtras,
    pub(crate) plane_fingerprints: BookSpecPlaneFingerprints,
}

#[pymethods]
impl PyBookSpec {
    #[new]
    #[pyo3(signature = (
        *,
        solver="kkt",
        mode="long_only",
        mask=None,
        alpha_transform="none",
        gamma=10.0,
        covariance="none",
        cov_lookback=60,
        cov_min_obs=20,
        cov_halflife=60.0,
        cov_diag_shrink=0.10,
        risk_aversion=1.0,
        regularization_l2=1e-4,
        turnover_l1=0.0,
        turnover_l2=0.0,
        max_weight=None,
        min_weight=None,
        gross_limit=None,
        adv=None,
        aum=None,
        adv_cap_frac=0.10,
        group=None,
        group_neutral=false,
        max_group_weight=None,
        styles=None,
        style_neutral=false,
        style_bounds=None,
        benchmark_weights=None,
        active_risk=None,
        max_active_weight=None,
        group_active_bound=None,
        max_off_benchmark_weight=None,
        max_ex_ante_te=None,
        factor_ridge_lambda=None,
        factor_shrinkage=None,
        admm_rho=None,
        admm_omega=None,
        admm_fallback_clarabel=None,
        net_bounds=None,
        risk_budgets=None,
        group_risk_budgets=None,
        max_turnover_1way=None,
        min_pos_weight=0.0,
        target_sum=None,
        rebalance_every=1,
        rebalance_anchor=None,
        drift_band=None,
        max_hold_days=None,
        ramp_daily_deploy=1.0,
        disqualified_policy="force_exit",
        solver_tol=1e-9,
        solver_max_iter=200,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword constructor exposes the full BookSpec configuration surface"
    )]
    pub(crate) fn new(
        solver: &str,
        mode: &str,
        mask: Option<&Bound<'_, PyAny>>,
        alpha_transform: &str,
        gamma: f64,
        covariance: &str,
        cov_lookback: usize,
        cov_min_obs: usize,
        cov_halflife: f64,
        cov_diag_shrink: f64,
        risk_aversion: f64,
        regularization_l2: f64,
        turnover_l1: f64,
        turnover_l2: f64,
        max_weight: Option<&Bound<'_, PyAny>>,
        min_weight: Option<&Bound<'_, PyAny>>,
        gross_limit: Option<&Bound<'_, PyAny>>,
        adv: Option<&Bound<'_, PyAny>>,
        aum: Option<f64>,
        adv_cap_frac: f64,
        group: Option<&Bound<'_, PyAny>>,
        group_neutral: bool,
        max_group_weight: Option<f64>,
        styles: Option<&Bound<'_, PyAny>>,
        style_neutral: bool,
        style_bounds: Option<&Bound<'_, PyAny>>,
        benchmark_weights: Option<&Bound<'_, PyAny>>,
        active_risk: Option<bool>,
        max_active_weight: Option<f64>,
        group_active_bound: Option<f64>,
        max_off_benchmark_weight: Option<f64>,
        max_ex_ante_te: Option<f64>,
        factor_ridge_lambda: Option<f64>,
        factor_shrinkage: Option<f64>,
        admm_rho: Option<f64>,
        admm_omega: Option<f64>,
        admm_fallback_clarabel: Option<bool>,
        net_bounds: Option<&Bound<'_, PyAny>>,
        risk_budgets: Option<&Bound<'_, PyAny>>,
        group_risk_budgets: Option<&Bound<'_, PyAny>>,
        max_turnover_1way: Option<f64>,
        min_pos_weight: f64,
        target_sum: Option<&Bound<'_, PyAny>>,
        rebalance_every: usize,
        rebalance_anchor: Option<&Bound<'_, PyAny>>,
        drift_band: Option<f64>,
        max_hold_days: Option<usize>,
        ramp_daily_deploy: f64,
        disqualified_policy: &str,
        solver_tol: f64,
        solver_max_iter: usize,
    ) -> PyResult<Self> {
        let mut extras = ResearchOptExtras::default();
        let mut plane_fingerprints = BookSpecPlaneFingerprints::default();
        let solver_val = ResearchOptSolver::parse(solver).map_err(opt_spec_err)?;
        let mode_val = alfars_book::prep::PortfolioMode::parse(mode)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let alpha_val = alfars_book::prep::AlphaTransform::parse(alpha_transform)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let cov_val = ResearchCovModel::parse(covariance).map_err(opt_spec_err)?;
        let disq_val = alfars_book::prep::DisqualifiedPolicy::parse(disqualified_policy)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let mask_expr = match mask {
            None => None,
            Some(obj) => {
                if let Ok(s) = obj.extract::<String>() {
                    Some(s)
                } else if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
                    plane_fingerprints.mask = Some(f.inner.deterministic_fingerprint().to_string());
                    extras.mask_plane = Some(extract_factor_lagged_plane(f, "mask".into()));
                    None
                } else {
                    return Err(PyTypeError::new_err(
                        "mask must be a field/Expr str, Factor, or None",
                    ));
                }
            }
        };

        // AF-060: keep conservative scalar fallback (0.05) instead of 1.0 when max_weight is an Expr/Factor
        let (max_weight_scalar, max_weight_expr) = match max_weight {
            None => (0.05, None),
            Some(obj) => {
                if let Ok(v) = obj.extract::<f64>() {
                    (v, None)
                } else if let Ok(s) = obj.extract::<String>() {
                    (0.05, Some(s))
                } else if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
                    plane_fingerprints.max_weight =
                        Some(f.inner.deterministic_fingerprint().to_string());
                    extras.max_weight_plane =
                        Some(extract_factor_lagged_plane(f, "max_weight".into()));
                    (0.05, None)
                } else {
                    return Err(PyTypeError::new_err(
                        "max_weight must be float, field/Expr str, Factor, or None",
                    ));
                }
            }
        };

        let (min_weight_scalar, min_weight_expr) = match min_weight {
            None => (None, None),
            Some(obj) => {
                if let Ok(v) = obj.extract::<f64>() {
                    (Some(v), None)
                } else if let Ok(s) = obj.extract::<String>() {
                    (None, Some(s))
                } else if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
                    plane_fingerprints.min_weight =
                        Some(f.inner.deterministic_fingerprint().to_string());
                    extras.min_weight_plane =
                        Some(extract_factor_lagged_plane(f, "min_weight".into()));
                    (None, None)
                } else {
                    return Err(PyTypeError::new_err(
                        "min_weight must be float, field/Expr str, Factor, or None",
                    ));
                }
            }
        };

        let adv_expr = match adv {
            None => None,
            Some(obj) => {
                if let Ok(s) = obj.extract::<String>() {
                    Some(s)
                } else if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
                    plane_fingerprints.adv = Some(f.inner.deterministic_fingerprint().to_string());
                    extras.adv_plane = Some(extract_factor_lagged_plane(f, "adv".into()));
                    None
                } else {
                    return Err(PyTypeError::new_err(
                        "adv must be a field/Expr str, Factor, or None",
                    ));
                }
            }
        };

        let (group_field, group_map, group_labels) = parse_group_arg(group)?;
        let (style_exprs, style_labels, style_plane_fps) = parse_styles_arg(styles, &mut extras)?;
        plane_fingerprints.styles = style_plane_fps;
        let (style_bound_scalar, style_bound_map) = parse_style_bounds_arg(style_bounds)?;
        let (benchmark_expr, bench_vec, bench_fp) =
            parse_benchmark_weights_arg(benchmark_weights, &mut extras)?;
        plane_fingerprints.benchmark_weights = bench_fp;
        let net_bounds_val = parse_net_bounds_arg(net_bounds)?;
        let (risk_budgets_spec, rb_fp) =
            parse_risk_budgets_args(risk_budgets, group_risk_budgets, &mut extras)?;
        plane_fingerprints.risk_budgets = rb_fp;

        let rebalance_anchor_norm: Option<String> = match rebalance_anchor {
            None => None,
            Some(obj) if obj.is_none() => None,
            Some(obj) => {
                let nd = normalize_naive_date(obj, "rebalance_anchor")?;
                Some(nd.format("%Y-%m-%d").to_string())
            }
        };

        let ts_parsed = parse_time_varying_scalar(target_sum, "target_sum")?;
        extras.target_sum_plane = ts_parsed.plane;
        plane_fingerprints.target_sum = ts_parsed.plane_fp;

        let gl_parsed = parse_time_varying_scalar(gross_limit, "gross_limit")?;
        extras.gross_limit_plane = gl_parsed.plane;
        plane_fingerprints.gross_limit = gl_parsed.plane_fp;

        let mut inner = ResearchOptSpec {
            solver: solver_val,
            mode: mode_val,
            mask_expr,
            alpha_transform: alpha_val,
            gamma,
            covariance: cov_val,
            cov_lookback,
            cov_min_obs,
            cov_halflife,
            cov_diag_shrink,
            risk_aversion,
            regularization_l2,
            turnover_l1,
            turnover_l2,
            max_weight: max_weight_scalar,
            max_weight_expr,
            min_weight: min_weight_scalar,
            min_weight_expr,
            gross_limit: gl_parsed.scalar,
            gross_limit_expr: gl_parsed.expr,
            gross_limit_series: gl_parsed.series,
            gross_limit_by_date: gl_parsed.by_date,
            adv_expr,
            aum,
            adv_cap_frac,
            group_field,
            group_map,
            group_labels,
            group_neutral,
            max_group_weight,
            style_exprs,
            style_labels,
            style_neutral,
            style_bound_scalar,
            style_bound_map,
            benchmark_expr,
            benchmark_weights: bench_vec,
            active_risk,
            max_active_weight,
            group_active_bound,
            max_off_benchmark_weight,
            max_ex_ante_te,
            factor_ridge_lambda,
            factor_shrinkage,
            admm_rho,
            admm_omega,
            admm_fallback_clarabel,
            net_bounds: net_bounds_val,
            risk_budgets: risk_budgets_spec,
            max_turnover_1way,
            min_pos_weight,
            target_sum: ts_parsed.scalar,
            target_sum_expr: ts_parsed.expr,
            target_sum_series: ts_parsed.series,
            target_sum_by_date: ts_parsed.by_date,
            rebalance_every,
            rebalance_anchor: rebalance_anchor_norm,
            drift_band,
            max_hold_days,
            ramp_daily_deploy,
            disqualified_policy: disq_val,
            solver_tol,
            solver_max_iter,
        };
        inner.normalize().map_err(opt_spec_err)?;
        inner.validate_with_extras(&extras).map_err(opt_spec_err)?;
        Ok(Self {
            inner,
            extras,
            plane_fingerprints,
        })
    }

    #[getter]
    fn solver(&self) -> &str {
        self.inner.solver.as_str()
    }
    #[getter]
    fn mode(&self) -> &str {
        self.inner.mode.as_str()
    }
    #[getter]
    fn alpha_transform(&self) -> &str {
        self.inner.alpha_transform.as_str()
    }
    #[getter]
    fn gamma(&self) -> f64 {
        self.inner.gamma
    }
    #[getter]
    fn covariance(&self) -> &str {
        self.inner.covariance.as_str()
    }
    #[getter]
    fn cov_lookback(&self) -> usize {
        self.inner.cov_lookback
    }
    #[getter]
    fn cov_min_obs(&self) -> usize {
        self.inner.cov_min_obs
    }
    #[getter]
    fn cov_halflife(&self) -> f64 {
        self.inner.cov_halflife
    }
    #[getter]
    fn cov_diag_shrink(&self) -> f64 {
        self.inner.cov_diag_shrink
    }
    #[getter]
    fn risk_aversion(&self) -> f64 {
        self.inner.risk_aversion
    }
    #[getter]
    fn regularization_l2(&self) -> f64 {
        self.inner.regularization_l2
    }
    #[getter]
    fn turnover_l1(&self) -> f64 {
        self.inner.turnover_l1
    }
    #[getter]
    fn turnover_l2(&self) -> f64 {
        self.inner.turnover_l2
    }
    #[getter]
    fn max_weight(&self) -> f64 {
        self.inner.max_weight
    }
    #[getter]
    fn min_weight(&self) -> Option<f64> {
        self.inner.min_weight
    }
    #[getter]
    fn gross_limit(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(ref e) = self.inner.gross_limit_expr {
            Ok(e.clone().into_pyobject(py)?.into_any().unbind())
        } else if let Some(ref seq) = self.inner.gross_limit_series {
            Ok(seq.clone().into_pyobject(py)?.into_any().unbind())
        } else if let Some(ref map) = self.inner.gross_limit_by_date {
            let d = PyDict::new(py);
            for (k, v) in map {
                d.set_item(k, *v)?;
            }
            Ok(d.into_any().unbind())
        } else {
            Ok(self
                .inner
                .gross_limit
                .into_pyobject(py)?
                .into_any()
                .unbind())
        }
    }
    #[getter]
    fn aum(&self) -> Option<f64> {
        self.inner.aum
    }
    #[getter]
    fn adv_cap_frac(&self) -> f64 {
        self.inner.adv_cap_frac
    }
    #[getter]
    fn group_neutral(&self) -> bool {
        self.inner.group_neutral
    }
    #[getter]
    fn max_group_weight(&self) -> Option<f64> {
        self.inner.max_group_weight
    }
    #[getter]
    fn style_neutral(&self) -> bool {
        self.inner.style_neutral
    }
    #[getter]
    fn benchmark_weights(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(ref be) = self.inner.benchmark_expr {
            Ok(be.clone().into_pyobject(py)?.into_any().unbind())
        } else if let Some(ref bv) = self.inner.benchmark_weights {
            Ok(bv.clone().into_pyobject(py)?.into_any().unbind())
        } else {
            Ok(py.None())
        }
    }
    #[getter]
    fn active_risk(&self) -> Option<bool> {
        self.inner.active_risk
    }
    #[getter]
    fn max_active_weight(&self) -> Option<f64> {
        self.inner.max_active_weight
    }
    #[getter]
    fn group_active_bound(&self) -> Option<f64> {
        self.inner.group_active_bound
    }
    #[getter]
    fn max_off_benchmark_weight(&self) -> Option<f64> {
        self.inner.max_off_benchmark_weight
    }
    #[getter]
    fn max_ex_ante_te(&self) -> Option<f64> {
        self.inner.max_ex_ante_te
    }
    #[getter]
    fn factor_ridge_lambda(&self) -> Option<f64> {
        self.inner.factor_ridge_lambda
    }
    #[getter]
    fn factor_shrinkage(&self) -> Option<f64> {
        self.inner.factor_shrinkage
    }
    #[getter]
    fn admm_rho(&self) -> Option<f64> {
        self.inner.admm_rho
    }
    #[getter]
    fn admm_omega(&self) -> Option<f64> {
        self.inner.admm_omega
    }
    #[getter]
    fn admm_fallback_clarabel(&self) -> Option<bool> {
        self.inner.admm_fallback_clarabel
    }
    #[getter]
    fn net_bounds(&self) -> Option<(f64, f64)> {
        self.inner.net_bounds
    }
    #[getter]
    fn risk_budgets(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner.risk_budgets {
            None | Some(RiskBudgetsSpec::GroupMap(_)) => Ok(py.None()),
            Some(RiskBudgetsSpec::Equal) => Ok("equal".into_pyobject(py)?.into_any().unbind()),
            Some(RiskBudgetsSpec::EqualGroup) => {
                Ok("equal_group".into_pyobject(py)?.into_any().unbind())
            }
            Some(RiskBudgetsSpec::Field(s)) => Ok(s.clone().into_pyobject(py)?.into_any().unbind()),
            Some(RiskBudgetsSpec::Map(m)) => {
                let d = PyDict::new(py);
                for (k, v) in m {
                    d.set_item(k, *v)?;
                }
                Ok(d.into_any().unbind())
            }
            Some(RiskBudgetsSpec::Vector(v)) => {
                Ok(v.clone().into_pyobject(py)?.into_any().unbind())
            }
        }
    }
    #[getter]
    fn group_risk_budgets(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner.risk_budgets {
            Some(RiskBudgetsSpec::GroupMap(m)) => {
                let d = PyDict::new(py);
                for (k, v) in m {
                    d.set_item(k, *v)?;
                }
                Ok(d.into_any().unbind())
            }
            _ => Ok(py.None()),
        }
    }
    #[getter]
    fn max_turnover_1way(&self) -> Option<f64> {
        self.inner.max_turnover_1way
    }
    #[getter]
    fn min_pos_weight(&self) -> f64 {
        self.inner.min_pos_weight
    }
    #[getter]
    fn target_sum(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(ref e) = self.inner.target_sum_expr {
            Ok(e.clone().into_pyobject(py)?.into_any().unbind())
        } else if let Some(ref seq) = self.inner.target_sum_series {
            Ok(seq.clone().into_pyobject(py)?.into_any().unbind())
        } else if let Some(ref map) = self.inner.target_sum_by_date {
            let d = PyDict::new(py);
            for (k, v) in map {
                d.set_item(k, *v)?;
            }
            Ok(d.into_any().unbind())
        } else {
            Ok(self.inner.target_sum.into_pyobject(py)?.into_any().unbind())
        }
    }
    #[getter]
    fn rebalance_every(&self) -> usize {
        self.inner.rebalance_every
    }
    #[getter]
    fn rebalance_anchor(&self) -> Option<&str> {
        self.inner.rebalance_anchor.as_deref()
    }
    #[getter]
    fn drift_band(&self) -> Option<f64> {
        self.inner.drift_band
    }
    #[getter]
    fn max_hold_days(&self) -> Option<usize> {
        self.inner.max_hold_days
    }
    #[getter]
    fn ramp_daily_deploy(&self) -> f64 {
        self.inner.ramp_daily_deploy
    }
    #[getter]
    fn disqualified_policy(&self) -> &str {
        self.inner.disqualified_policy.as_str()
    }
    #[getter]
    fn mask(&self) -> Option<&str> {
        self.inner.mask_expr.as_deref()
    }
    #[getter]
    pub(crate) fn _has_mask(&self) -> bool {
        self.inner.mask_expr.is_some() || self.extras.mask_plane.is_some()
    }
    #[getter]
    fn solver_tol(&self) -> f64 {
        self.inner.solver_tol
    }
    #[getter]
    fn solver_max_iter(&self) -> usize {
        self.inner.solver_max_iter
    }

    /// Return a cloned `BookSpec` with `mask` replaced (preserving all other fields & planes).
    pub(crate) fn with_mask(&self, mask: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let mut cloned = self.clone();
        cloned.extras.mask_plane = None;
        cloned.plane_fingerprints.mask = None;
        cloned.inner.mask_expr = match mask {
            None => None,
            Some(obj) => {
                if let Ok(s) = obj.extract::<String>() {
                    if s.is_empty() { None } else { Some(s) }
                } else if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
                    cloned.plane_fingerprints.mask =
                        Some(f.inner.deterministic_fingerprint().to_string());
                    cloned.extras.mask_plane = Some(extract_factor_lagged_plane(f, "mask".into()));
                    None
                } else {
                    return Err(PyTypeError::new_err(
                        "mask must be a field/Expr str, Factor, or None",
                    ));
                }
            }
        };
        Ok(cloned)
    }

    /// Serialize this `BookSpec` into a JSON-compatible dictionary (requires no in-memory `Factor` planes).
    pub(crate) fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.to_dict_inner(py, false)
    }

    /// Reconstruct a `BookSpec` from a dictionary or mapping created by `to_dict()`.
    #[classmethod]
    fn from_dict(
        cls: &Bound<'_, pyo3::types::PyType>,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let py = cls.py();
        if let Ok(dict) = data.cast::<PyDict>() {
            let obj = cls.call((), Some(dict))?;
            return Ok(obj.unbind());
        }
        let Some(pairs) = extract_mapping_items(data)? else {
            return Err(PyTypeError::new_err("BookSpec.from_dict expects a mapping"));
        };
        let dict = PyDict::new(py);
        for (k, v) in pairs {
            dict.set_item(k, v)?;
        }
        let obj = cls.call((), Some(&dict))?;
        Ok(obj.unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "BookSpec(solver={:?}, mode={:?}, covariance={:?}, gamma={}, turnover_l1={}, max_weight={})",
            self.inner.solver.as_str(),
            self.inner.mode.as_str(),
            self.inner.covariance.as_str(),
            self.inner.gamma,
            self.inner.turnover_l1,
            self.inner.max_weight,
        )
    }
}

impl PyBookSpec {
    fn has_factor_planes(&self) -> bool {
        self.extras.mask_plane.is_some()
            || self.extras.max_weight_plane.is_some()
            || self.extras.min_weight_plane.is_some()
            || self.extras.adv_plane.is_some()
            || !self.extras.style_planes.is_empty()
            || self.extras.benchmark_plane.is_some()
            || self.extras.risk_budgets_plane.is_some()
            || self.extras.target_sum_plane.is_some()
            || self.extras.gross_limit_plane.is_some()
    }

    /// Deterministic dictionary representation for `Pipeline.fingerprint` / `audit_truncation`
    /// where in-memory `Factor` planes are encoded via their `deterministic_fingerprint()`.
    pub(crate) fn to_fingerprint_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.to_dict_inner(py, true)
    }

    fn to_dict_inner(&self, py: Python<'_>, allow_factor_planes: bool) -> PyResult<Py<PyAny>> {
        if !allow_factor_planes && self.has_factor_planes() {
            return Err(PyValueError::new_err(
                "BookSpec containing in-memory Factor planes cannot be serialized; use field/Expr strings",
            ));
        }
        let d = PyDict::new(py);
        d.set_item("solver", self.inner.solver.as_str())?;
        d.set_item("mode", self.inner.mode.as_str())?;
        if let Some(ref fp) = self.plane_fingerprints.mask {
            d.set_item("mask", format!("__factor_plane__:{fp}"))?;
        } else {
            d.set_item("mask", self.inner.mask_expr.as_deref())?;
        }
        d.set_item("alpha_transform", self.inner.alpha_transform.as_str())?;
        d.set_item("gamma", self.inner.gamma)?;
        d.set_item("covariance", self.inner.covariance.as_str())?;
        d.set_item("cov_lookback", self.inner.cov_lookback)?;
        d.set_item("cov_min_obs", self.inner.cov_min_obs)?;
        d.set_item("cov_halflife", self.inner.cov_halflife)?;
        d.set_item("cov_diag_shrink", self.inner.cov_diag_shrink)?;
        d.set_item("risk_aversion", self.inner.risk_aversion)?;
        d.set_item("regularization_l2", self.inner.regularization_l2)?;
        d.set_item("turnover_l1", self.inner.turnover_l1)?;
        d.set_item("turnover_l2", self.inner.turnover_l2)?;
        if let Some(ref fp) = self.plane_fingerprints.max_weight {
            d.set_item("max_weight", format!("__factor_plane__:{fp}"))?;
        } else if let Some(ref e) = self.inner.max_weight_expr {
            d.set_item("max_weight", e.as_str())?;
        } else {
            d.set_item("max_weight", self.inner.max_weight)?;
        }
        if let Some(ref fp) = self.plane_fingerprints.min_weight {
            d.set_item("min_weight", format!("__factor_plane__:{fp}"))?;
        } else if let Some(ref e) = self.inner.min_weight_expr {
            d.set_item("min_weight", e.as_str())?;
        } else {
            d.set_item("min_weight", self.inner.min_weight)?;
        }
        if let Some(ref fp) = self.plane_fingerprints.gross_limit {
            d.set_item("gross_limit", format!("__factor_plane__:{fp}"))?;
        } else {
            d.set_item("gross_limit", self.gross_limit(py)?)?;
        }
        if let Some(ref fp) = self.plane_fingerprints.adv {
            d.set_item("adv", format!("__factor_plane__:{fp}"))?;
        } else {
            d.set_item("adv", self.inner.adv_expr.as_deref())?;
        }
        d.set_item("aum", self.inner.aum)?;
        d.set_item("adv_cap_frac", self.inner.adv_cap_frac)?;
        if let Some(ref gf) = self.inner.group_field {
            d.set_item("group", gf.as_str())?;
        } else if let Some(ref gm) = self.inner.group_map {
            let gd = PyDict::new(py);
            if let Some(ref gl) = self.inner.group_labels {
                for (k, v) in gm {
                    if let Some(label) = gl.get(v) {
                        gd.set_item(k, label.as_str())?;
                    } else {
                        gd.set_item(k, *v)?;
                    }
                }
            } else {
                for (k, v) in gm {
                    gd.set_item(k, *v)?;
                }
            }
            d.set_item("group", gd)?;
        } else {
            d.set_item("group", py.None())?;
        }
        d.set_item("group_neutral", self.inner.group_neutral)?;
        d.set_item("max_group_weight", self.inner.max_group_weight)?;
        if !self.plane_fingerprints.styles.is_empty() {
            let sd = PyDict::new(py);
            let names = self.inner.resolved_style_names();
            for (lbl, expr) in names.iter().zip(self.inner.style_exprs.iter()) {
                sd.set_item(lbl, expr.as_str())?;
            }
            for (lbl, fp) in &self.plane_fingerprints.styles {
                sd.set_item(lbl, format!("__factor_plane__:{fp}"))?;
            }
            d.set_item("styles", sd)?;
        } else if self.inner.style_exprs.is_empty() {
            d.set_item("styles", py.None())?;
        } else if self.inner.style_labels.len() == self.inner.style_exprs.len() {
            let sd = PyDict::new(py);
            for (lbl, expr) in self
                .inner
                .style_labels
                .iter()
                .zip(self.inner.style_exprs.iter())
            {
                sd.set_item(lbl, expr.as_str())?;
            }
            d.set_item("styles", sd)?;
        } else {
            d.set_item("styles", self.inner.style_exprs.clone())?;
        }
        d.set_item("style_neutral", self.inner.style_neutral)?;
        if let Some(ref bm) = self.inner.style_bound_map {
            let bd = PyDict::new(py);
            for (k, v) in bm {
                bd.set_item(k, *v)?;
            }
            d.set_item("style_bounds", bd)?;
        } else {
            d.set_item("style_bounds", self.inner.style_bound_scalar)?;
        }
        if let Some(ref fp) = self.plane_fingerprints.benchmark_weights {
            d.set_item("benchmark_weights", format!("__factor_plane__:{fp}"))?;
        } else if let Some(ref be) = self.inner.benchmark_expr {
            d.set_item("benchmark_weights", be.as_str())?;
        } else if let Some(ref bv) = self.inner.benchmark_weights {
            d.set_item("benchmark_weights", bv.clone())?;
        } else {
            d.set_item("benchmark_weights", py.None())?;
        }
        d.set_item("active_risk", self.inner.active_risk)?;
        d.set_item("max_active_weight", self.inner.max_active_weight)?;
        if let Some(v) = self.inner.group_active_bound {
            d.set_item("group_active_bound", v)?;
        }
        if let Some(v) = self.inner.max_off_benchmark_weight {
            d.set_item("max_off_benchmark_weight", v)?;
        }
        if let Some(v) = self.inner.max_ex_ante_te {
            d.set_item("max_ex_ante_te", v)?;
        }
        if let Some(v) = self.inner.factor_ridge_lambda {
            d.set_item("factor_ridge_lambda", v)?;
        }
        if let Some(v) = self.inner.factor_shrinkage {
            d.set_item("factor_shrinkage", v)?;
        }
        if let Some(v) = self.inner.admm_rho {
            d.set_item("admm_rho", v)?;
        }
        if let Some(v) = self.inner.admm_omega {
            d.set_item("admm_omega", v)?;
        }
        if let Some(v) = self.inner.admm_fallback_clarabel {
            d.set_item("admm_fallback_clarabel", v)?;
        }
        d.set_item("net_bounds", self.inner.net_bounds)?;
        if let Some(ref fp) = self.plane_fingerprints.risk_budgets {
            d.set_item("risk_budgets", format!("__factor_plane__:{fp}"))?;
        } else {
            d.set_item("risk_budgets", self.risk_budgets(py)?)?;
        }
        d.set_item("group_risk_budgets", self.group_risk_budgets(py)?)?;
        d.set_item("max_turnover_1way", self.inner.max_turnover_1way)?;
        d.set_item("min_pos_weight", self.inner.min_pos_weight)?;
        if let Some(ref fp) = self.plane_fingerprints.target_sum {
            d.set_item("target_sum", format!("__factor_plane__:{fp}"))?;
        } else {
            d.set_item("target_sum", self.target_sum(py)?)?;
        }
        d.set_item("rebalance_every", self.inner.rebalance_every)?;
        d.set_item("rebalance_anchor", self.inner.rebalance_anchor.as_deref())?;
        d.set_item("drift_band", self.inner.drift_band)?;
        d.set_item("max_hold_days", self.inner.max_hold_days)?;
        d.set_item("ramp_daily_deploy", self.inner.ramp_daily_deploy)?;
        d.set_item(
            "disqualified_policy",
            self.inner.disqualified_policy.as_str(),
        )?;
        d.set_item("solver_tol", self.inner.solver_tol)?;
        d.set_item("solver_max_iter", self.inner.solver_max_iter)?;
        Ok(d.into_any().unbind())
    }
}
