//! Declarative `BookSpec` PyO3 class for single-sleeve portfolio optimization.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use alfars_lab::modeling::research_opt::{
    ResearchCovModel, ResearchOptExtras, ResearchOptSolver, ResearchOptSpec, RiskBudgetsSpec,
};

use super::parse::{
    opt_spec_err, parse_benchmark_weights_arg, parse_group_arg, parse_net_bounds_arg,
    parse_risk_budgets_args, parse_style_bounds_arg, parse_styles_arg, parse_time_varying_scalar,
};
use crate::conversions::{extract_factor_lagged_plane, normalize_naive_date};
use crate::factor::PyFactor;

/// Declarative single-sleeve book construction & portfolio optimization specification (QP, KKT, ERC, Risk Budget).
/// Covariance (`Sigma`) is estimated in daily return variance units; `risk_aversion` / `gamma` scales daily return variance; `turnover_l1` scales in alpha units.
#[pyclass(name = "BookSpec", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyBookSpec {
    pub(crate) inner: ResearchOptSpec,
    pub(crate) extras: ResearchOptExtras,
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
        let style_exprs = parse_styles_arg(styles, &mut extras)?;
        let (style_bound_scalar, style_bound_map) = parse_style_bounds_arg(style_bounds)?;
        let (benchmark_expr, bench_vec) =
            parse_benchmark_weights_arg(benchmark_weights, &mut extras)?;
        let net_bounds_val = parse_net_bounds_arg(net_bounds)?;
        let risk_budgets_spec =
            parse_risk_budgets_args(risk_budgets, group_risk_budgets, &mut extras)?;

        let rebalance_anchor_norm: Option<String> = match rebalance_anchor {
            None => None,
            Some(obj) if obj.is_none() => None,
            Some(obj) => {
                let nd = normalize_naive_date(obj, "rebalance_anchor")?;
                Some(nd.format("%Y-%m-%d").to_string())
            }
        };

        let (
            target_sum_scalar,
            target_sum_expr,
            target_sum_series,
            target_sum_by_date,
            target_sum_plane,
        ) = parse_time_varying_scalar(target_sum, "target_sum")?;
        extras.target_sum_plane = target_sum_plane;

        let (
            gross_limit_scalar,
            gross_limit_expr,
            gross_limit_series,
            gross_limit_by_date,
            gross_limit_plane,
        ) = parse_time_varying_scalar(gross_limit, "gross_limit")?;
        extras.gross_limit_plane = gross_limit_plane;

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
            gross_limit: gross_limit_scalar,
            gross_limit_expr,
            gross_limit_series,
            gross_limit_by_date,
            adv_expr,
            aum,
            adv_cap_frac,
            group_field,
            group_map,
            group_labels,
            group_neutral,
            max_group_weight,
            style_exprs,
            style_neutral,
            style_bound_scalar,
            style_bound_map,
            benchmark_expr,
            benchmark_weights: bench_vec,
            active_risk,
            max_active_weight,
            net_bounds: net_bounds_val,
            risk_budgets: risk_budgets_spec,
            max_turnover_1way,
            min_pos_weight,
            target_sum: target_sum_scalar,
            target_sum_expr,
            target_sum_series,
            target_sum_by_date,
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
        Ok(Self { inner, extras })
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
        cloned.inner.mask_expr = match mask {
            None => None,
            Some(obj) => {
                if let Ok(s) = obj.extract::<String>() {
                    if s.is_empty() { None } else { Some(s) }
                } else if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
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
        if self.extras.mask_plane.is_some()
            || self.extras.max_weight_plane.is_some()
            || self.extras.min_weight_plane.is_some()
            || self.extras.adv_plane.is_some()
            || !self.extras.style_planes.is_empty()
            || self.extras.benchmark_plane.is_some()
            || self.extras.risk_budgets_plane.is_some()
            || self.extras.target_sum_plane.is_some()
            || self.extras.gross_limit_plane.is_some()
        {
            return Err(PyValueError::new_err(
                "BookSpec containing in-memory Factor planes cannot be serialized; use field/Expr strings",
            ));
        }
        let d = PyDict::new(py);
        d.set_item("solver", self.inner.solver.as_str())?;
        d.set_item("mode", self.inner.mode.as_str())?;
        d.set_item("mask", self.inner.mask_expr.as_deref())?;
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
        if let Some(ref e) = self.inner.max_weight_expr {
            d.set_item("max_weight", e.as_str())?;
        } else {
            d.set_item("max_weight", self.inner.max_weight)?;
        }
        if let Some(ref e) = self.inner.min_weight_expr {
            d.set_item("min_weight", e.as_str())?;
        } else {
            d.set_item("min_weight", self.inner.min_weight)?;
        }
        d.set_item("gross_limit", self.gross_limit(py)?)?;
        d.set_item("adv", self.inner.adv_expr.as_deref())?;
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
        if self.inner.style_exprs.is_empty() {
            d.set_item("styles", py.None())?;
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
        if let Some(ref be) = self.inner.benchmark_expr {
            d.set_item("benchmark_weights", be.as_str())?;
        } else if let Some(ref bv) = self.inner.benchmark_weights {
            d.set_item("benchmark_weights", bv.clone())?;
        } else {
            d.set_item("benchmark_weights", py.None())?;
        }
        d.set_item("active_risk", self.inner.active_risk)?;
        d.set_item("max_active_weight", self.inner.max_active_weight)?;
        d.set_item("net_bounds", self.inner.net_bounds)?;
        d.set_item("risk_budgets", self.risk_budgets(py)?)?;
        d.set_item("group_risk_budgets", self.group_risk_budgets(py)?)?;
        d.set_item("max_turnover_1way", self.inner.max_turnover_1way)?;
        d.set_item("min_pos_weight", self.inner.min_pos_weight)?;
        d.set_item("target_sum", self.target_sum(py)?)?;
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

    /// Reconstruct a `BookSpec` from a dictionary created by `to_dict()`.
    #[classmethod]
    fn from_dict(
        cls: &Bound<'_, pyo3::types::PyType>,
        data: &Bound<'_, PyDict>,
    ) -> PyResult<Py<PyAny>> {
        let obj = cls.call((), Some(data))?;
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
