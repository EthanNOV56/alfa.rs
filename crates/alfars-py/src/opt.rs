use std::sync::Arc;

use alfars_core::time::MarketTz;
use alfars_lab::legacy::opt_portfolio_legacy::OptRunRecord;
use alfars_lab::legacy::task_graph::{ErrorClass, RetryPolicy, TaskId, TaskKind, TaskSpec};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDate, PyDateTime, PyDict, PyModule};

use super::portfolio::{PyBook, PyBookInner};
use super::tasks::PyTaskSpec;

use super::conversions::*;

pub(super) fn parse_market_tz(raw: &str) -> PyResult<MarketTz> {
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "asia/shanghai" | "asia_shanghai" => return Ok(MarketTz::AsiaShanghai),
        "utc" | "z" => return Ok(MarketTz::Utc),
        _ => {}
    }
    let offset_part = trimmed
        .strip_prefix("UTC")
        .or_else(|| trimmed.strip_prefix("utc"))
        .unwrap_or(trimmed);
    let (sign, rest) = if let Some(rest) = offset_part.strip_prefix('+') {
        (1_i32, rest)
    } else if let Some(rest) = offset_part.strip_prefix('-') {
        (-1_i32, rest)
    } else {
        return Err(PyValueError::new_err(format!(
            "invalid market_tz {raw:?}: expected 'Asia/Shanghai', 'UTC', or fixed offset '±HH:MM'"
        )));
    };
    let Some((hh_str, mm_str)) = rest.split_once(':') else {
        return Err(PyValueError::new_err(format!(
            "invalid market_tz {raw:?}: expected fixed offset '±HH:MM'"
        )));
    };
    if hh_str.len() != 2
        || mm_str.len() != 2
        || !hh_str.bytes().all(|b| b.is_ascii_digit())
        || !mm_str.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(PyValueError::new_err(format!(
            "invalid market_tz {raw:?}: expected fixed offset '±HH:MM'"
        )));
    }
    let hours: i32 = hh_str
        .parse()
        .map_err(|_| PyValueError::new_err(format!("invalid market_tz hours in {raw:?}")))?;
    let minutes: i32 = mm_str
        .parse()
        .map_err(|_| PyValueError::new_err(format!("invalid market_tz minutes in {raw:?}")))?;
    if minutes >= 60 {
        return Err(PyValueError::new_err(format!(
            "invalid market_tz {raw:?}: minutes must be < 60"
        )));
    }
    let total_minutes = sign * (hours * 60 + minutes);
    let tz = MarketTz::FixedOffsetMinutes(total_minutes);
    tz.offset_seconds()
        .map_err(|e| PyValueError::new_err(format!("invalid market_tz {raw:?}: {e}")))?;
    Ok(tz)
}

fn format_market_tz(tz: MarketTz) -> String {
    match tz {
        MarketTz::AsiaShanghai => "Asia/Shanghai".to_string(),
        MarketTz::Utc => "UTC".to_string(),
        MarketTz::FixedOffsetMinutes(total_minutes) => {
            let sign = if total_minutes < 0 { '-' } else { '+' };
            let abs = total_minutes.unsigned_abs();
            format!("{sign}{:02}:{:02}", abs / 60, abs % 60)
        }
    }
}

fn py_bool(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}

fn py_opt_f64(value: Option<f64>) -> String {
    match value {
        Some(v) => format!("{v}"),
        None => "None".to_string(),
    }
}

fn risk_err_to_py(err: alfars_risk::RiskError) -> PyErr {
    match err {
        alfars_risk::RiskError::InvalidInput(msg) => PyValueError::new_err(msg),
        alfars_risk::RiskError::ComputationFailed(msg) => PyRuntimeError::new_err(msg),
    }
}

/// Estimate an `(N, N)` symmetric covariance matrix from a 2D `(T, N)` float64 return matrix.
///
/// Supported methods:
/// - `"ledoit_wolf"`: pairwise-complete Ledoit-Wolf shrinkage toward scaled identity with PSD floor.
/// - `"ewma"`: causal pairwise-complete EWMA covariance with variance-preserving diagonal shrinkage and PSD floor.
/// - `"sample"`: complete-case unbiased sample covariance (`ddof=1`).
/// - `"diagonal"`: masked per-asset unbiased sample variance (`ddof=1`) expanded to a diagonal matrix.
#[pyfunction]
#[pyo3(signature = (returns, method = "ledoit_wolf", min_obs = 2, halflife = 20.0, diag_shrink = 0.0))]
pub fn estimate_covariance<'py>(
    py: Python<'py>,
    returns: &Bound<'py, PyAny>,
    method: &str,
    min_obs: usize,
    halflife: f64,
    diag_shrink: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let arr: PyReadonlyArray2<f64> = if let Ok(direct) = returns.extract::<PyReadonlyArray2<f64>>()
    {
        direct
    } else {
        let np = PyModule::import(py, "numpy")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", np.getattr("float64")?)?;
        let converted = np.call_method("asarray", (returns,), Some(&kwargs))?;
        let ndim: usize = converted.getattr("ndim")?.extract()?;
        if ndim != 2 {
            return Err(PyValueError::new_err(format!(
                "returns must be a 2D (T, N) float64 array, got {ndim}D"
            )));
        }
        converted.extract::<PyReadonlyArray2<f64>>().map_err(|_| {
            PyValueError::new_err("returns must be convertible to a 2D float64 NumPy array")
        })?
    };

    let view = arr.as_array();
    let (t_rows, n_assets) = view.dim();
    let mut flat = Vec::with_capacity(t_rows.saturating_mul(n_assets));
    for row in view.rows() {
        flat.extend(row.iter().copied());
    }

    let cov = match method {
        "ledoit_wolf" => {
            alfars_risk::cov::dense::ledoit_wolf_pairwise_psd(&flat, t_rows, n_assets, min_obs)
                .map_err(risk_err_to_py)?
        }
        "diagonal" => {
            let vars =
                alfars_risk::cov::dense::diagonal_variance_masked(&flat, t_rows, n_assets, min_obs)
                    .map_err(risk_err_to_py)?;
            alfars_risk::cov::masked::expand_to_dense(
                alfars_risk::cov::masked::MaskedCovarianceEstimate::Diagonal(vars),
                n_assets,
            )
            .map_err(risk_err_to_py)?
        }
        "sample" => alfars_risk::cov::dense::sample_covariance_complete_case(
            &flat, t_rows, n_assets, min_obs,
        )
        .map_err(risk_err_to_py)?,
        "ewma" => alfars_risk::cov::dense::ewma_covariance_pairwise_psd(
            &flat,
            t_rows,
            n_assets,
            min_obs,
            halflife,
            diag_shrink,
        )
        .map_err(risk_err_to_py)?,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown covariance method {other:?} (expected 'ledoit_wolf', 'diagonal', 'sample', or 'ewma')"
            )));
        }
    };

    Ok(Array2::from_shape_vec((n_assets, n_assets), cov)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Shared PyO3 helper mirrors the exact keyword-only signature of alfars.solve_kkt and OptNS.solve_kkt"
)]
pub(crate) fn solve_kkt_py_impl<'py>(
    py: Python<'py>,
    alpha: &Bound<'_, PyAny>,
    h_prev: &Bound<'_, PyAny>,
    lb: &Bound<'_, PyAny>,
    ub: &Bound<'_, PyAny>,
    gamma: f64,
    turnover_l1: f64,
    group_ids: Option<&Bound<'_, PyAny>>,
    max_group_weight: Option<f64>,
    max_turnover_1way: Option<f64>,
    min_pos_weight: f64,
    target_sum: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let a_v = extract_1d_f64(alpha, "alpha")?;
    let hp_v = extract_1d_f64(h_prev, "h_prev")?;
    let lb_v = extract_1d_f64(lb, "lb")?;
    let ub_v = extract_1d_f64(ub, "ub")?;
    let g_v: Option<Vec<i64>> = match group_ids {
        Some(obj) if !obj.is_none() => Some(extract_1d_i64(obj, "group_ids")?),
        _ => None,
    };
    let sol = alfars_book::solve_kkt_section(
        &a_v,
        &hp_v,
        &lb_v,
        &ub_v,
        g_v.as_deref(),
        &alfars_book::KktSolveParams {
            gamma,
            lam_tc: turnover_l1,
            max_group_weight,
            max_turnover_1way,
            min_pos_weight,
            target_sum,
        },
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(sol.into_pyarray(py))
}

/// Solve a single cross-section exact KKT L1-turnover capped-simplex portfolio problem.
///
/// Minimizes `(gamma / 2) * ||w||_2^2 - alpha^T w + turnover_l1 * ||w - h_prev||_1`
/// subject to `lb <= w <= ub`, `sum(w) == target_sum`, optional per-group weight cap,
/// optional hard 1-way turnover cap, and optional minimum non-zero position weight.
#[pyfunction]
#[pyo3(signature = (
    alpha,
    h_prev,
    lb,
    ub,
    *,
    gamma=10.0,
    turnover_l1=0.45,
    group_ids=None,
    max_group_weight=None,
    max_turnover_1way=None,
    min_pos_weight=0.0,
    target_sum=1.0,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Top-level stateless PyO3 entry point mirrors OptNS.solve_kkt keyword parameters"
)]
pub fn solve_kkt<'py>(
    py: Python<'py>,
    alpha: &Bound<'_, PyAny>,
    h_prev: &Bound<'_, PyAny>,
    lb: &Bound<'_, PyAny>,
    ub: &Bound<'_, PyAny>,
    gamma: f64,
    turnover_l1: f64,
    group_ids: Option<&Bound<'_, PyAny>>,
    max_group_weight: Option<f64>,
    max_turnover_1way: Option<f64>,
    min_pos_weight: f64,
    target_sum: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    solve_kkt_py_impl(
        py,
        alpha,
        h_prev,
        lb,
        ub,
        gamma,
        turnover_l1,
        group_ids,
        max_group_weight,
        max_turnover_1way,
        min_pos_weight,
        target_sum,
    )
}

// ---------------------------------------------------------------------------
// CR-083 typed neutral Opt projection.
// ---------------------------------------------------------------------------

/// Cross-sectional preprocessing declaration for style exposure dimensions (winsorization and standardization).
#[pyclass(name = "ExposurePreprocessDeclaration", from_py_object)]
#[derive(Clone)]
pub struct PyExposurePreprocessDeclaration {
    pub(super) inner: alfars_risk::ExposurePreprocessDeclaration,
}

#[pymethods]
impl PyExposurePreprocessDeclaration {
    #[new]
    #[pyo3(signature = (winsorize_quantile=None, standardize=false))]
    fn new(winsorize_quantile: Option<f64>, standardize: bool) -> PyResult<Self> {
        let inner = alfars_risk::ExposurePreprocessDeclaration {
            winsorize_quantile,
            standardize,
        };
        inner.validate().map_err(risk_err_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn winsorize_quantile(&self) -> Option<f64> {
        self.inner.winsorize_quantile
    }
    #[getter]
    fn standardize(&self) -> bool {
        self.inner.standardize
    }
    fn __repr__(&self) -> String {
        format!(
            "ExposurePreprocessDeclaration(winsorize_quantile={}, standardize={})",
            py_opt_f64(self.inner.winsorize_quantile),
            py_bool(self.inner.standardize),
        )
    }
}

/// Single named style exposure dimension bound to a warehouse FactorReleaseId and preprocessing rule.
#[pyclass(name = "ChinaStyleExposureDimension", from_py_object)]
#[derive(Clone)]
pub struct PyChinaStyleExposureDimension {
    pub(super) inner: alfars_book::legacy::neutral_qp::ChinaStyleExposureDimension,
}

#[pymethods]
impl PyChinaStyleExposureDimension {
    #[new]
    fn new(
        name: String,
        release_id: String,
        preprocess: PyExposurePreprocessDeclaration,
    ) -> PyResult<Self> {
        let release_id = alfars_contracts::domain_ids::expr::FactorReleaseId::parse(&release_id)
            .map_err(|error| PyValueError::new_err(format!("release id invalid: {error:?}")))?;
        let inner = alfars_book::legacy::neutral_qp::ChinaStyleExposureDimension {
            name,
            release_id,
            preprocess: preprocess.inner,
        };
        inner
            .validate()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { inner })
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }
    #[getter]
    fn release_id(&self) -> String {
        self.inner.release_id.as_str().to_string()
    }
    #[getter]
    fn preprocess(&self) -> PyExposurePreprocessDeclaration {
        PyExposurePreprocessDeclaration {
            inner: self.inner.preprocess.clone(),
        }
    }
    fn __repr__(&self) -> String {
        let pre = PyExposurePreprocessDeclaration {
            inner: self.inner.preprocess.clone(),
        }
        .__repr__();
        format!(
            "ChinaStyleExposureDimension(name={:?}, release_id='{}', preprocess={pre})",
            self.inner.name,
            self.inner.release_id.as_str(),
        )
    }
}

/// Ordered collection of style exposure dimensions for warehouse neutral optimization.
#[pyclass(name = "ChinaStyleExposureSet", from_py_object)]
#[derive(Clone)]
pub struct PyChinaStyleExposureSet {
    pub(super) inner: alfars_book::legacy::neutral_qp::ChinaStyleExposureSet,
}

#[pymethods]
impl PyChinaStyleExposureSet {
    #[new]
    fn new(dimensions: Vec<PyChinaStyleExposureDimension>) -> PyResult<Self> {
        let inner = alfars_book::legacy::neutral_qp::ChinaStyleExposureSet {
            dimensions: dimensions.into_iter().map(|value| value.inner).collect(),
        };
        inner
            .validate()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { inner })
    }

    #[getter]
    fn dimensions(&self) -> Vec<PyChinaStyleExposureDimension> {
        self.inner
            .dimensions
            .iter()
            .cloned()
            .map(|inner| PyChinaStyleExposureDimension { inner })
            .collect()
    }
    fn __repr__(&self) -> String {
        let names = self
            .inner
            .dimensions
            .iter()
            .map(|d| format!("{:?}", d.name))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "ChinaStyleExposureSet(n_dimensions={}, names=[{names}])",
            self.inner.dimensions.len(),
        )
    }
}

/// Ledoit-Wolf shrinkage covariance estimator declaration (trailing lookback and minimum observation count).
#[pyclass(name = "LedoitWolfDeclaration", from_py_object)]
#[derive(Clone)]
pub struct PyLedoitWolfDeclaration {
    pub(super) inner: alfars_risk::LedoitWolfDeclaration,
}

#[pymethods]
impl PyLedoitWolfDeclaration {
    #[new]
    fn new(lookback_sessions: usize, minimum_observations: usize) -> PyResult<Self> {
        let inner = alfars_risk::LedoitWolfDeclaration {
            lookback_sessions,
            minimum_observations,
        };
        inner.validate().map_err(risk_err_to_py)?;
        Ok(Self { inner })
    }
    #[getter]
    fn lookback_sessions(&self) -> usize {
        self.inner.lookback_sessions
    }
    #[getter]
    fn minimum_observations(&self) -> usize {
        self.inner.minimum_observations
    }
    fn __repr__(&self) -> String {
        format!(
            "LedoitWolfDeclaration(lookback_sessions={}, minimum_observations={})",
            self.inner.lookback_sessions, self.inner.minimum_observations,
        )
    }
}

/// Mean-variance objective declaration (risk aversion, L2 turnover penalty, and L2 weight regularization).
#[pyclass(name = "NeutralObjectiveDeclaration", from_py_object)]
#[derive(Clone)]
pub struct PyNeutralObjectiveDeclaration {
    pub(super) inner: alfars_book::legacy::neutral_qp::NeutralObjectiveDeclaration,
}

#[pymethods]
impl PyNeutralObjectiveDeclaration {
    #[new]
    fn new(risk_aversion: f64, turnover_l2: f64, regularization_l2: f64) -> PyResult<Self> {
        let inner = alfars_book::legacy::neutral_qp::NeutralObjectiveDeclaration {
            risk_aversion,
            turnover_l2,
            regularization_l2,
        };
        inner
            .validate()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { inner })
    }
    #[getter]
    fn risk_aversion(&self) -> f64 {
        self.inner.risk_aversion
    }
    #[getter]
    fn turnover_l2(&self) -> f64 {
        self.inner.turnover_l2
    }
    #[getter]
    fn regularization_l2(&self) -> f64 {
        self.inner.regularization_l2
    }
    fn __repr__(&self) -> String {
        format!(
            "NeutralObjectiveDeclaration(risk_aversion={}, turnover_l2={}, regularization_l2={})",
            self.inner.risk_aversion, self.inner.turnover_l2, self.inner.regularization_l2,
        )
    }
}

/// Clarabel interior-point linearly constrained convex QP solver tolerance and maximum iteration declaration.
#[pyclass(name = "ClarabelSolverDeclaration", from_py_object)]
#[derive(Clone)]
pub struct PyClarabelSolverDeclaration {
    pub(super) inner: alfars_book::ClarabelSolverDeclaration,
}

#[pymethods]
impl PyClarabelSolverDeclaration {
    #[new]
    fn new(tolerance: f64, max_iterations: usize) -> PyResult<Self> {
        let inner = alfars_book::ClarabelSolverDeclaration {
            tolerance,
            max_iterations,
        };
        inner
            .validate()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { inner })
    }
    #[getter]
    fn tolerance(&self) -> f64 {
        self.inner.tolerance
    }
    #[getter]
    fn max_iterations(&self) -> usize {
        self.inner.max_iterations
    }
    fn __repr__(&self) -> String {
        format!(
            "ClarabelSolverDeclaration(tolerance={}, max_iterations={})",
            self.inner.tolerance, self.inner.max_iterations,
        )
    }
}

/// Portfolio neutrality and position-cap constraint declaration for Clarabel optimization.
#[pyclass(name = "NeutralConstraintDeclaration", from_py_object)]
#[derive(Clone)]
pub struct PyNeutralConstraintDeclaration {
    pub(super) inner: alfars_book::legacy::neutral_qp::NeutralConstraintDeclaration,
}

#[pymethods]
impl PyNeutralConstraintDeclaration {
    #[new]
    #[pyo3(signature = (max_position=None, industry_neutral=true, style_neutral=true))]
    fn new(
        max_position: Option<f64>,
        industry_neutral: bool,
        style_neutral: bool,
    ) -> PyResult<Self> {
        let inner = alfars_book::legacy::neutral_qp::NeutralConstraintDeclaration {
            max_position,
            industry_neutral,
            style_neutral,
        };
        inner
            .validate()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { inner })
    }
    #[getter]
    fn max_position(&self) -> Option<f64> {
        self.inner.max_position
    }
    #[getter]
    fn industry_neutral(&self) -> bool {
        self.inner.industry_neutral
    }
    #[getter]
    fn style_neutral(&self) -> bool {
        self.inner.style_neutral
    }
    fn __repr__(&self) -> String {
        format!(
            "NeutralConstraintDeclaration(max_position={}, industry_neutral={}, style_neutral={})",
            py_opt_f64(self.inner.max_position),
            py_bool(self.inner.industry_neutral),
            py_bool(self.inner.style_neutral),
        )
    }
}

/// Warehouse-governed single-date portfolio optimization request configuration.
#[pyclass(name = "OptimizeConfig", from_py_object)]
#[derive(Clone)]
pub struct PyOptimizeConfig {
    pub(super) inner: alfars_book::legacy::neutral_qp::OptRunRequest,
}

#[pymethods]
impl PyOptimizeConfig {
    #[new]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor maps directly onto all OptRunRequest fields"
    )]
    #[pyo3(signature = (strat_fingerprint, rebalance_at, previous_run_id, universe_name, return_dataset_name, style_set, covariance, objective, solver, constraints, max_task_allocation_bytes))]
    fn new(
        strat_fingerprint: String,
        rebalance_at: &Bound<'_, PyAny>,
        previous_run_id: Option<String>,
        universe_name: String,
        return_dataset_name: String,
        style_set: PyChinaStyleExposureSet,
        covariance: PyLedoitWolfDeclaration,
        objective: PyNeutralObjectiveDeclaration,
        solver: PyClarabelSolverDeclaration,
        constraints: PyNeutralConstraintDeclaration,
        max_task_allocation_bytes: usize,
    ) -> PyResult<Self> {
        let previous_run = previous_run_id
            .map(|value| alfars_contracts::domain_ids::opt::OptRunId::parse(&value))
            .transpose()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let inner = alfars_book::legacy::neutral_qp::OptRunRequest {
            strat_fingerprint,
            rebalance_at: ts_from_py(rebalance_at)?,
            previous_run,
            universe_name,
            return_dataset_name,
            style_set: style_set.inner,
            covariance: covariance.inner,
            objective: objective.inner,
            solver: solver.inner,
            constraints: constraints.inner,
            max_task_allocation_bytes,
        };
        inner
            .validate()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { inner })
    }

    fn to_spec(&self) -> PyResult<PyTaskSpec> {
        let digest = self
            .inner
            .deterministic_fingerprint()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(PyTaskSpec {
            inner: TaskSpec {
                id: TaskId::new(format!("opt-{digest}")),
                kind: TaskKind::BookRun,
                inputs: vec![serde_json::to_string(&self.inner).map_err(|error| {
                    PyValueError::new_err(format!("Opt request encoding failed: {error}"))
                })?],
                outputs: vec![format!("opt-{digest}")],
                retry: RetryPolicy {
                    error_class: ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: alfars_core::time::Duration::from_micros(0),
                },
                depends_on: vec![],
            },
        })
    }

    #[getter]
    fn request_fingerprint(&self) -> PyResult<String> {
        self.inner
            .deterministic_fingerprint()
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn __repr__(&self) -> String {
        format!(
            "OptimizeConfig(universe={:?}, return_dataset={:?}, n_styles={}, max_bytes={})",
            self.inner.universe_name,
            self.inner.return_dataset_name,
            self.inner.style_set.dimensions.len(),
            self.inner.max_task_allocation_bytes,
        )
    }
}

/// Configurable cross-sectional daily style calculation parameters (defaults to the AsiaBarra7 preset).
#[pyclass(name = "DailyStyleDeclaration", from_py_object)]
#[derive(Clone)]
pub struct PyDailyStyleDeclaration {
    pub(super) inner: alfars_risk::DailyStyleDeclaration,
}

#[pymethods]
impl PyDailyStyleDeclaration {
    #[new]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword constructor exposes the full DailyStyleDeclaration configuration surface"
    )]
    #[pyo3(signature = (*, beta_lookback_sessions=252, beta_minimum_observations=50,
        momentum_lookback_sessions=252, momentum_skip_sessions=21, liquidity_sessions=21,
        winsorize_quantile=Some(0.01), verified_suspensions=false, suspension_warmup_sessions=0,
        estimate_ipo_momentum=false, clip_suspended_zero_liquidity=false,
        descriptors=None, market_tz=None))]
    fn new(
        beta_lookback_sessions: usize,
        beta_minimum_observations: usize,
        momentum_lookback_sessions: usize,
        momentum_skip_sessions: usize,
        liquidity_sessions: usize,
        winsorize_quantile: Option<f64>,
        verified_suspensions: bool,
        suspension_warmup_sessions: usize,
        estimate_ipo_momentum: bool,
        clip_suspended_zero_liquidity: bool,
        descriptors: Option<Vec<String>>,
        market_tz: Option<String>,
    ) -> PyResult<Self> {
        let parsed_descriptors = match descriptors {
            None => alfars_risk::StyleModelPreset::AsiaBarra7.descriptors(),
            Some(names) => names
                .iter()
                .map(|raw| alfars_risk::StyleDescriptorKind::parse(raw).map_err(risk_err_to_py))
                .collect::<PyResult<Vec<_>>>()?,
        };
        let parsed_market_tz = match market_tz {
            None => alfars_risk::StyleModelPreset::AsiaBarra7.market_tz(),
            Some(raw) => parse_market_tz(&raw)?,
        };
        let inner = alfars_risk::DailyStyleDeclaration {
            beta_lookback_sessions,
            beta_minimum_observations,
            momentum_lookback_sessions,
            momentum_skip_sessions,
            liquidity_sessions,
            winsorize_quantile,
            verified_suspensions,
            suspension_warmup_sessions,
            estimate_ipo_momentum,
            clip_suspended_zero_liquidity,
            descriptors: parsed_descriptors,
            market_tz: parsed_market_tz,
        };
        inner.validate().map_err(risk_err_to_py)?;
        inner.history_sessions().map_err(risk_err_to_py)?;
        Ok(Self { inner })
    }
    #[getter]
    fn beta_lookback_sessions(&self) -> usize {
        self.inner.beta_lookback_sessions
    }
    #[getter]
    fn beta_minimum_observations(&self) -> usize {
        self.inner.beta_minimum_observations
    }
    #[getter]
    fn momentum_lookback_sessions(&self) -> usize {
        self.inner.momentum_lookback_sessions
    }
    #[getter]
    fn momentum_skip_sessions(&self) -> usize {
        self.inner.momentum_skip_sessions
    }
    #[getter]
    fn liquidity_sessions(&self) -> usize {
        self.inner.liquidity_sessions
    }
    #[getter]
    fn winsorize_quantile(&self) -> Option<f64> {
        self.inner.winsorize_quantile
    }
    #[getter]
    fn verified_suspensions(&self) -> bool {
        self.inner.verified_suspensions
    }
    #[getter]
    fn suspension_warmup_sessions(&self) -> usize {
        self.inner.suspension_warmup_sessions
    }
    #[getter]
    fn estimate_ipo_momentum(&self) -> bool {
        self.inner.estimate_ipo_momentum
    }
    #[getter]
    fn clip_suspended_zero_liquidity(&self) -> bool {
        self.inner.clip_suspended_zero_liquidity
    }
    #[getter]
    fn descriptors(&self) -> Vec<String> {
        self.inner
            .descriptors
            .iter()
            .map(|d| d.as_str().to_string())
            .collect()
    }
    #[getter]
    fn market_tz(&self) -> String {
        format_market_tz(self.inner.market_tz)
    }
    fn __repr__(&self) -> String {
        let names = self
            .inner
            .descriptors
            .iter()
            .map(|d| format!("'{}'", d.as_str()))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "DailyStyleDeclaration(descriptors=[{names}], market_tz='{}', beta_lookback_sessions={}, beta_minimum_observations={}, momentum_lookback_sessions={}, momentum_skip_sessions={}, liquidity_sessions={}, winsorize_quantile={})",
            format_market_tz(self.inner.market_tz),
            self.inner.beta_lookback_sessions,
            self.inner.beta_minimum_observations,
            self.inner.momentum_lookback_sessions,
            self.inner.momentum_skip_sessions,
            self.inner.liquidity_sessions,
            py_opt_f64(self.inner.winsorize_quantile),
        )
    }
}

/// Cross-sectional daily style exposure report for a single rebalance date.
#[pyclass(name = "DailyStyleReport", from_py_object)]
#[derive(Clone)]
pub struct PyDailyStyleReport {
    pub(super) inner: Arc<alfars_risk::DailyStyleReport>,
}

#[pymethods]
impl PyDailyStyleReport {
    #[getter]
    fn at<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDateTime>> {
        timestamp_to_py(py, self.inner.at())
    }
    #[getter]
    fn observation_end<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDate>> {
        trading_date_to_py(py, self.inner.observation_end())
    }
    #[getter]
    fn asset_keys(&self) -> Vec<u64> {
        self.inner.asset_keys().to_vec()
    }
    #[getter]
    fn symbols(&self) -> Vec<String> {
        self.inner.symbols().to_vec()
    }
    #[getter]
    fn style_names(&self) -> Vec<String> {
        self.inner.style_names().to_vec()
    }
    #[getter]
    fn raw_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let k = self.inner.style_names().len();
        let values = self
            .inner
            .raw_values()
            .iter()
            .map(|v| v.unwrap_or(f64::NAN))
            .collect();
        Ok(
            Array2::from_shape_vec((self.inner.asset_keys().len(), k), values)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .into_pyarray(py),
        )
    }
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let k = self.inner.style_names().len();
        let values = self
            .inner
            .values()
            .iter()
            .map(|v| v.unwrap_or(f64::NAN))
            .collect();
        Ok(
            Array2::from_shape_vec((self.inner.asset_keys().len(), k), values)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .into_pyarray(py),
        )
    }
    #[getter]
    fn missing_reasons(&self) -> Vec<Vec<Option<String>>> {
        let k = self.inner.style_names().len();
        if k == 0 {
            return Vec::new();
        }
        self.inner
            .missing_reasons()
            .chunks_exact(k)
            .map(|r| r.iter().map(|v| v.map(|v| format!("{v:?}"))).collect())
            .collect()
    }
    #[getter]
    fn observation_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<usize>>> {
        let k = self.inner.style_names().len();
        Ok(Array2::from_shape_vec(
            (self.inner.asset_keys().len(), k),
            self.inner.observation_counts().to_vec(),
        )
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py))
    }
    #[getter]
    fn suspension_derived_counts<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<usize>>> {
        let k = self.inner.style_names().len();
        Ok(Array2::from_shape_vec(
            (self.inner.asset_keys().len(), k),
            self.inner.suspension_derived_counts().to_vec(),
        )
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py))
    }
    #[getter]
    fn market_estimated_return_counts<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<usize>>> {
        let k = self.inner.style_names().len();
        Ok(Array2::from_shape_vec(
            (self.inner.asset_keys().len(), k),
            self.inner.market_estimated_return_counts().to_vec(),
        )
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py))
    }
    #[getter]
    fn liquidity_clipped<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<bool>> {
        self.inner.liquidity_clipped().to_vec().into_pyarray(py)
    }
    #[getter]
    fn declaration(&self) -> PyDailyStyleDeclaration {
        PyDailyStyleDeclaration {
            inner: self.inner.declaration().clone(),
        }
    }
    #[getter]
    fn input_fingerprint(&self) -> String {
        self.inner.input_fingerprint().into()
    }
    #[getter]
    fn fingerprint(&self) -> String {
        self.inner.fingerprint().into()
    }
    #[getter]
    fn estimated_allocation_bytes(&self) -> usize {
        self.inner.estimated_allocation_bytes()
    }
    fn __repr__(&self) -> String {
        let fp = self.inner.fingerprint();
        let short_fp = &fp[..fp.len().min(12)];
        format!(
            "DailyStyleReport(n_assets={}, n_styles={}, observation_end='{}', fingerprint='{short_fp}')",
            self.inner.asset_keys().len(),
            self.inner.style_names().len(),
            fmt_trading_day(&self.inner.observation_end()),
        )
    }
}

/// Unit-style, industry-neutral pure style diagnostic portfolio report.
#[pyclass(name = "PureStylePortfolioReport", from_py_object)]
#[derive(Clone)]
pub struct PyPureStylePortfolioReport {
    pub(super) inner: Arc<alfars_risk::PureStylePortfolioReport>,
}

#[pymethods]
impl PyPureStylePortfolioReport {
    #[getter]
    fn styles(&self) -> PyDailyStyleReport {
        PyDailyStyleReport {
            inner: self.inner.styles_owner(),
        }
    }
    #[getter]
    fn industries(&self) -> Vec<String> {
        self.inner.industries().to_vec()
    }
    #[getter]
    fn industry_names(&self) -> Vec<String> {
        self.inner.industry_names().to_vec()
    }
    #[getter]
    fn regression_weights(&self) -> Vec<f64> {
        self.inner.regression_weights().to_vec()
    }
    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let k = self.inner.styles().style_names().len();
        Ok(Array2::from_shape_vec(
            (self.inner.styles().asset_keys().len(), k),
            self.inner.weights().to_vec(),
        )
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py))
    }
    #[getter]
    fn style_exposures<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let k = self.inner.styles().style_names().len();
        Ok(
            Array2::from_shape_vec((k, k), self.inner.style_exposures().to_vec())
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .into_pyarray(py),
        )
    }
    #[getter]
    fn industry_exposures<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let k = self.inner.styles().style_names().len();
        Ok(Array2::from_shape_vec(
            (self.inner.industry_names().len(), k),
            self.inner.industry_exposures().to_vec(),
        )
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py))
    }
    #[getter]
    fn net_weights(&self) -> Vec<f64> {
        self.inner.net_weights().to_vec()
    }
    #[getter]
    fn gross_weights(&self) -> Vec<f64> {
        self.inner.gross_weights().to_vec()
    }
    #[getter]
    fn singular_values(&self) -> Vec<f64> {
        self.inner.singular_values().to_vec()
    }
    #[getter]
    fn max_exposure_error(&self) -> f64 {
        self.inner.max_exposure_error()
    }
    #[getter]
    fn fingerprint(&self) -> String {
        self.inner.fingerprint().into()
    }
    #[getter]
    fn estimated_allocation_bytes(&self) -> usize {
        self.inner.estimated_allocation_bytes()
    }
    fn __repr__(&self) -> String {
        let fp = self.inner.fingerprint();
        let short_fp = &fp[..fp.len().min(12)];
        format!(
            "PureStylePortfolioReport(n_assets={}, n_styles={}, n_industries={}, max_exposure_error={:.3e}, fingerprint='{short_fp}')",
            self.inner.styles().asset_keys().len(),
            self.inner.styles().style_names().len(),
            self.inner.industry_names().len(),
            self.inner.max_exposure_error(),
        )
    }
}

/// Independent constraint residual verification report for a committed OptRun.
#[pyclass(name = "OptComparison", from_py_object)]
#[derive(Clone)]
pub struct PyOptComparison {
    pub(super) inner: alfars_diag::OptCmpReport,
}

#[pymethods]
impl PyOptComparison {
    #[getter]
    fn fingerprint(&self) -> String {
        self.inner.deterministic_fingerprint().to_string()
    }
    #[getter]
    fn status(&self) -> String {
        self.inner.status().to_string()
    }
    #[getter]
    fn weight_sum_residual(&self) -> f64 {
        self.inner.weight_sum_residual()
    }
    #[getter]
    fn max_industry_residual(&self) -> f64 {
        self.inner.max_industry_residual()
    }
    #[getter]
    fn max_style_residual(&self) -> f64 {
        self.inner.max_style_residual()
    }
    #[getter]
    fn max_bound_residual(&self) -> f64 {
        self.inner.max_bound_residual()
    }
    #[getter]
    fn tolerance(&self) -> f64 {
        self.inner.tolerance()
    }
    fn __repr__(&self) -> String {
        format!(
            "OptComparison(status={:?}, weight_sum_residual={:.3e}, max_bound_residual={:.3e})",
            self.inner.status(),
            self.inner.weight_sum_residual(),
            self.inner.max_bound_residual(),
        )
    }
}

/// Committed warehouse optimization run record containing weights, book metadata, and verification comparison.
#[pyclass(name = "OptRun", from_py_object)]
#[derive(Clone)]
pub struct PyOptRun {
    pub(super) inner: OptRunRecord,
}

#[pymethods]
impl PyOptRun {
    #[getter]
    fn id(&self) -> String {
        self.inner.id().as_str().to_string()
    }
    #[getter]
    fn request_fingerprint(&self) -> String {
        self.inner.request_fingerprint().to_string()
    }
    #[getter]
    fn weights_artifact(&self) -> String {
        self.inner.weights_artifact().as_str().to_string()
    }
    #[getter]
    fn weights(&self) -> Vec<f64> {
        self.inner.weights().to_vec()
    }
    #[getter]
    fn comparison(&self) -> PyOptComparison {
        PyOptComparison {
            inner: self.inner.comparison().clone(),
        }
    }
    #[getter]
    fn book(&self) -> PyBook {
        PyBook {
            inner: PyBookInner::Neutral {
                book: self.inner.book().clone(),
                opt_run_id: self.inner.id().clone(),
            },
        }
    }
    fn __repr__(&self) -> String {
        let id = self.inner.id().as_str();
        let short_id = &id[..id.len().min(12)];
        format!(
            "OptRun(id='{short_id}', n_assets={}, status={:?})",
            self.inner.weights().len(),
            self.inner.comparison().status(),
        )
    }
}
