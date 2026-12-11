use std::sync::Arc;

use ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDate, PyDateTime};

use super::portfolio::{PyBook, PyBookInner};
use super::tasks::PyTaskSpec;

use super::conversions::*;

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
        if winsorize_quantile
            .is_some_and(|value| !value.is_finite() || value <= 0.0 || value >= 0.5)
        {
            return Err(PyValueError::new_err(
                "winsorize_quantile must be finite and lie in (0, 0.5)",
            ));
        }
        Ok(Self {
            inner: alfars_risk::ExposurePreprocessDeclaration {
                winsorize_quantile,
                standardize,
            },
        })
    }

    #[getter]
    fn winsorize_quantile(&self) -> Option<f64> {
        self.inner.winsorize_quantile
    }
    #[getter]
    fn standardize(&self) -> bool {
        self.inner.standardize
    }
}

/// Single named style exposure dimension bound to a warehouse FactorReleaseId and preprocessing rule.
#[pyclass(name = "ChinaStyleExposureDimension", from_py_object)]
#[derive(Clone)]
pub struct PyChinaStyleExposureDimension {
    pub(super) inner: alfars_book::ChinaStyleExposureDimension,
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
        Ok(Self {
            inner: alfars_book::ChinaStyleExposureDimension {
                name,
                release_id,
                preprocess: preprocess.inner,
            },
        })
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
}

/// Ordered collection of style exposure dimensions for warehouse neutral optimization.
#[pyclass(name = "ChinaStyleExposureSet", from_py_object)]
#[derive(Clone)]
pub struct PyChinaStyleExposureSet {
    pub(super) inner: alfars_book::ChinaStyleExposureSet,
}

#[pymethods]
impl PyChinaStyleExposureSet {
    #[new]
    fn new(dimensions: Vec<PyChinaStyleExposureDimension>) -> Self {
        Self {
            inner: alfars_book::ChinaStyleExposureSet {
                dimensions: dimensions.into_iter().map(|value| value.inner).collect(),
            },
        }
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
    fn new(lookback_sessions: usize, minimum_observations: usize) -> Self {
        Self {
            inner: alfars_risk::LedoitWolfDeclaration {
                lookback_sessions,
                minimum_observations,
            },
        }
    }
    #[getter]
    fn lookback_sessions(&self) -> usize {
        self.inner.lookback_sessions
    }
    #[getter]
    fn minimum_observations(&self) -> usize {
        self.inner.minimum_observations
    }
}

/// Mean-variance objective declaration (risk aversion, L2 turnover penalty, and L2 weight regularization).
#[pyclass(name = "NeutralObjectiveDeclaration", from_py_object)]
#[derive(Clone)]
pub struct PyNeutralObjectiveDeclaration {
    pub(super) inner: alfars_book::NeutralObjectiveDeclaration,
}

#[pymethods]
impl PyNeutralObjectiveDeclaration {
    #[new]
    fn new(risk_aversion: f64, turnover_l2: f64, regularization_l2: f64) -> Self {
        Self {
            inner: alfars_book::NeutralObjectiveDeclaration {
                risk_aversion,
                turnover_l2,
                regularization_l2,
            },
        }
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
}

/// Clarabel interior-point conic/QP solver tolerance and maximum iteration declaration.
#[pyclass(name = "ClarabelSolverDeclaration", from_py_object)]
#[derive(Clone)]
pub struct PyClarabelSolverDeclaration {
    pub(super) inner: alfars_book::ClarabelSolverDeclaration,
}

#[pymethods]
impl PyClarabelSolverDeclaration {
    #[new]
    fn new(tolerance: f64, max_iterations: usize) -> Self {
        Self {
            inner: alfars_book::ClarabelSolverDeclaration {
                tolerance,
                max_iterations,
            },
        }
    }
    #[getter]
    fn tolerance(&self) -> f64 {
        self.inner.tolerance
    }
    #[getter]
    fn max_iterations(&self) -> usize {
        self.inner.max_iterations
    }
}

/// Portfolio neutrality and position-cap constraint declaration for Clarabel optimization.
#[pyclass(name = "NeutralConstraintDeclaration", from_py_object)]
#[derive(Clone)]
pub struct PyNeutralConstraintDeclaration {
    pub(super) inner: alfars_book::NeutralConstraintDeclaration,
}

#[pymethods]
impl PyNeutralConstraintDeclaration {
    #[new]
    #[pyo3(signature = (max_position=None, industry_neutral=true, style_neutral=true))]
    fn new(max_position: Option<f64>, industry_neutral: bool, style_neutral: bool) -> Self {
        Self {
            inner: alfars_book::NeutralConstraintDeclaration {
                max_position,
                industry_neutral,
                style_neutral,
            },
        }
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
}

/// Warehouse-governed single-date portfolio optimization request configuration.
#[pyclass(name = "OptimizeConfig", from_py_object)]
#[derive(Clone)]
pub struct PyOptimizeConfig {
    pub(super) inner: alfars_book::OptRunRequest,
}

#[pymethods]
impl PyOptimizeConfig {
    #[new]
    #[allow(clippy::too_many_arguments)]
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
            .map(|value| alfars_book::OptRunId::parse(&value))
            .transpose()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let inner = alfars_book::OptRunRequest {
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
            inner: alfars_lab::TaskSpec {
                id: alfars_lab::TaskId::new(format!("opt-{digest}")),
                kind: alfars_lab::TaskKind::BookRun,
                inputs: vec![serde_json::to_string(&self.inner).map_err(|error| {
                    PyValueError::new_err(format!("Opt request encoding failed: {error}"))
                })?],
                outputs: vec![format!("opt-{digest}")],
                retry: alfars_lab::RetryPolicy {
                    error_class: alfars_lab::ErrorClass::NonRetryable,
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
}

/// Seven-factor A-share Barra daily style calculation parameters.
#[pyclass(name = "DailyStyleDeclaration", from_py_object)]
#[derive(Clone)]
pub struct PyDailyStyleDeclaration {
    pub(super) inner: alfars_risk::DailyStyleDeclaration,
}

#[pymethods]
impl PyDailyStyleDeclaration {
    #[new]
    // CR-148 preserves the existing keyword arguments and adds explicit context.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, beta_lookback_sessions=252, beta_minimum_observations=50,
        momentum_lookback_sessions=252, momentum_skip_sessions=21, liquidity_sessions=21,
        winsorize_quantile=Some(0.01), verified_suspensions=false, suspension_warmup_sessions=0,
        estimate_ipo_momentum=false, clip_suspended_zero_liquidity=false))]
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
    ) -> PyResult<Self> {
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
            descriptors: alfars_risk::StyleModelPreset::AsiaBarra7.descriptors(),
            market_tz: alfars_risk::StyleModelPreset::AsiaBarra7.market_tz(),
        };
        inner
            .history_sessions()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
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
}

/// Daily seven-factor A-share style exposure report for a single rebalance date.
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
        let values = self
            .inner
            .raw_values()
            .iter()
            .map(|v| v.unwrap_or(f64::NAN))
            .collect();
        Ok(
            Array2::from_shape_vec((self.inner.asset_keys().len(), 7), values)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .into_pyarray(py),
        )
    }
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let values = self
            .inner
            .values()
            .iter()
            .map(|v| v.unwrap_or(f64::NAN))
            .collect();
        Ok(
            Array2::from_shape_vec((self.inner.asset_keys().len(), 7), values)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .into_pyarray(py),
        )
    }
    #[getter]
    fn missing_reasons(&self) -> Vec<Vec<Option<String>>> {
        self.inner
            .missing_reasons()
            .as_chunks::<7>()
            .0
            .iter()
            .map(|r| r.iter().map(|v| v.map(|v| format!("{v:?}"))).collect())
            .collect()
    }
    #[getter]
    fn observation_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<usize>>> {
        Ok(Array2::from_shape_vec(
            (self.inner.asset_keys().len(), 7),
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
        Ok(Array2::from_shape_vec(
            (self.inner.asset_keys().len(), 7),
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
        Ok(Array2::from_shape_vec(
            (self.inner.asset_keys().len(), 7),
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
        Ok(Array2::from_shape_vec(
            (self.inner.styles().asset_keys().len(), 7),
            self.inner.weights().to_vec(),
        )
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py))
    }
    #[getter]
    fn style_exposures<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(
            Array2::from_shape_vec((7, 7), self.inner.style_exposures().to_vec())
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .into_pyarray(py),
        )
    }
    #[getter]
    fn industry_exposures<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(Array2::from_shape_vec(
            (self.inner.industry_names().len(), 7),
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
}

/// Prepared warehouse optimization handle ready for completion via `complete_opt`.
#[pyclass(name = "OptPreparation", from_py_object)]
#[derive(Clone)]
pub struct PyOptPreparation {
    pub(super) inner: alfars_lab::OptPreparation,
}

#[pymethods]
impl PyOptPreparation {
    #[getter]
    fn preparation_id(&self) -> String {
        self.inner.id().to_string()
    }
    #[getter]
    fn request_fingerprint(&self) -> String {
        self.inner.request_fingerprint().to_string()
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
}

/// Committed warehouse optimization run record containing weights, book metadata, and verification comparison.
#[pyclass(name = "OptRun", from_py_object)]
#[derive(Clone)]
pub struct PyOptRun {
    pub(super) inner: alfars_lab::OptRunRecord,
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
}
