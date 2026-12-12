use std::sync::Arc;

use ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use alfars_core::time::TradingDate;
use alfars_lab::legacy::strat_legacy::{
    StratCatalogSelection, StratFactorBenchmark, StratFactorBenchmarks, StratLibrarySelection,
    StratResearchBacktest,
};
use alfars_strat::legacy::factor_warehouse::{
    BuiltinMethod, NATIVE_LGBM_MODEL_ID, StratBenchmarkDecl, StratPreparation, StratRecord,
    StratRunRequest, SynthesisMethod, native_lightgbm_model_id,
};

use super::factor::PyFactor;
use super::factor_warehouse::{format_factor_research_range, parse_factor_research_range};

use super::conversions::*;

// ---------------------------------------------------------------------------
// Factor-warehouse strategy declaration: stable release ids -> Strat.
// ---------------------------------------------------------------------------

/// Factor-warehouse strategy synthesis configuration mapping stable factor release IDs into a `Strat` run.
#[pyclass(name = "SynthesizeConfig", from_py_object)]
#[derive(Clone)]
pub struct PySynthesizeConfig {
    pub(super) inner: StratRunRequest,
}

pub(super) fn exact_py_dict_keys(
    value: &Bound<'_, PyDict>,
    required: &[&str],
    optional: &[&str],
    label: &str,
) -> PyResult<()> {
    let keys = value.keys().extract::<Vec<String>>()?;
    if required
        .iter()
        .any(|key| !keys.iter().any(|item| item == key))
        || keys
            .iter()
            .any(|key| !required.contains(&key.as_str()) && !optional.contains(&key.as_str()))
    {
        return Err(PyValueError::new_err(format!(
            "{label} keys must be exactly required={required:?}, optional={optional:?}"
        )));
    }
    Ok(())
}

pub(super) fn required_py_item<'py, T>(
    value: &Bound<'py, PyDict>,
    key: &str,
    label: &str,
) -> PyResult<T>
where
    T: FromPyObjectOwned<'py>,
{
    let item = value
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("{label} is missing {key:?}")))?;
    item.extract::<T>()
        .map_err(|_| PyTypeError::new_err(format!("{label}.{key} has the wrong type")))
}

pub(super) fn strat_method_name(method: &SynthesisMethod) -> &'static str {
    match method {
        SynthesisMethod::Builtin(BuiltinMethod::EqualWeight) => "equal_weight",
        SynthesisMethod::Builtin(BuiltinMethod::ICWeighted { .. }) => "ic_weighted",
        SynthesisMethod::Builtin(BuiltinMethod::InverseVolatility { .. }) => "inverse_volatility",
        SynthesisMethod::Model(id) if id.as_str() == NATIVE_LGBM_MODEL_ID => "lgbm",
        _ => "unsupported",
    }
}

#[pymethods]
impl PySynthesizeConfig {
    #[new]
    // This is the exact public Python configuration surface: collapsing these
    // fields into an opaque bag would weaken PyO3's type and keyword checks.
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors public Python SynthesizeConfig keyword signature"
    )]
    #[pyo3(signature = (
        release_ids,
        method,
        fit_window,
        inference_window,
        mapping,
        *,
        method_params,
        benchmark_params,
        max_task_allocation_bytes
    ))]
    fn new(
        release_ids: Vec<String>,
        method: String,
        fit_window: (String, String),
        inference_window: (String, String),
        mapping: &Bound<'_, PyDict>,
        method_params: &Bound<'_, PyDict>,
        benchmark_params: &Bound<'_, PyDict>,
        max_task_allocation_bytes: usize,
    ) -> PyResult<Self> {
        let release_ids = release_ids
            .into_iter()
            .map(|value| {
                alfars_contracts::domain_ids::expr::FactorReleaseId::parse(&value).map_err(
                    |error| PyValueError::new_err(format!("release id invalid: {error:?}")),
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        exact_py_dict_keys(mapping, &["shape", "sign"], &["clip"], "mapping")?;
        let shape = match required_py_item::<String>(mapping, "shape", "mapping")?.as_str() {
            "rank" => alfars_contracts::alpha::signal::MappingShape::Rank,
            "z_score" => alfars_contracts::alpha::signal::MappingShape::ZScore,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported mapping shape {other:?}"
                )));
            }
        };
        let sign = match required_py_item::<String>(mapping, "sign", "mapping")?.as_str() {
            "as_is" => alfars_contracts::alpha::signal::SignConvention::AsIs,
            "flip_fitted" => alfars_contracts::alpha::signal::SignConvention::FlipFitted,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported sign convention {other:?}"
                )));
            }
        };
        let clip = mapping
            .get_item("clip")?
            .map(|value| value.extract::<(f64, f64)>())
            .transpose()?;
        if clip.is_some_and(|(low, high)| !low.is_finite() || !high.is_finite() || low > high) {
            return Err(PyValueError::new_err(
                "mapping.clip must be finite low <= high",
            ));
        }
        let mapping = alfars_contracts::alpha::signal::SignalMapping::new(shape, clip, sign);

        let (method, lgbm) = match method.as_str() {
            "equal_weight" => {
                exact_py_dict_keys(method_params, &[], &[], "method_params")?;
                (SynthesisMethod::Builtin(BuiltinMethod::EqualWeight), None)
            }
            "ic_weighted" => {
                exact_py_dict_keys(method_params, &[], &[], "method_params")?;
                (
                    SynthesisMethod::Builtin(BuiltinMethod::ICWeighted {
                        lookback_days: None,
                    }),
                    None,
                )
            }
            "inverse_volatility" => {
                exact_py_dict_keys(
                    method_params,
                    &["lookback_days", "min_observations", "volatility_floor"],
                    &[],
                    "method_params",
                )?;
                (
                    SynthesisMethod::Builtin(BuiltinMethod::InverseVolatility {
                        lookback_days: required_py_item(
                            method_params,
                            "lookback_days",
                            "method_params",
                        )?,
                        min_observations: required_py_item(
                            method_params,
                            "min_observations",
                            "method_params",
                        )?,
                        volatility_floor: required_py_item(
                            method_params,
                            "volatility_floor",
                            "method_params",
                        )?,
                    }),
                    None,
                )
            }
            "lgbm" => {
                exact_py_dict_keys(
                    method_params,
                    &[
                        "cadence_days",
                        "parameters",
                        "seed",
                        "num_threads",
                        "histogram_pool_size_mb",
                        "package_version",
                        "max_model_bytes_per_window",
                        "max_artifact_series_bytes",
                    ],
                    &[],
                    "method_params",
                )?;
                let package_version: String =
                    required_py_item(method_params, "package_version", "method_params")?;
                if package_version != alfars_strat::NATIVE_LGBM_PACKAGE_VERSION {
                    return Err(PyValueError::new_err(
                        "method_params.package_version is not the pinned native tuple",
                    ));
                }
                let declaration = alfars_strat::LgbmTrainingDecl::new(
                    required_py_item(method_params, "cadence_days", "method_params")?,
                    required_py_item(method_params, "parameters", "method_params")?,
                    required_py_item(method_params, "seed", "method_params")?,
                    required_py_item(method_params, "num_threads", "method_params")?,
                    required_py_item(method_params, "histogram_pool_size_mb", "method_params")?,
                    required_py_item(method_params, "max_model_bytes_per_window", "method_params")?,
                    required_py_item(method_params, "max_artifact_series_bytes", "method_params")?,
                )
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
                (
                    SynthesisMethod::Model(native_lightgbm_model_id()),
                    Some(declaration),
                )
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported Strat method {other:?}"
                )));
            }
        };
        exact_py_dict_keys(
            benchmark_params,
            &[
                "inverse_volatility_lookback_days",
                "inverse_volatility_min_observations",
                "inverse_volatility_floor",
                "minimum_pairs_per_date",
            ],
            &[],
            "benchmark_params",
        )?;
        let benchmark = StratBenchmarkDecl {
            inverse_volatility_lookback_days: required_py_item(
                benchmark_params,
                "inverse_volatility_lookback_days",
                "benchmark_params",
            )?,
            inverse_volatility_min_observations: required_py_item(
                benchmark_params,
                "inverse_volatility_min_observations",
                "benchmark_params",
            )?,
            inverse_volatility_floor: required_py_item(
                benchmark_params,
                "inverse_volatility_floor",
                "benchmark_params",
            )?,
            minimum_pairs_per_date: required_py_item(
                benchmark_params,
                "minimum_pairs_per_date",
                "benchmark_params",
            )?,
        };
        let inner = StratRunRequest {
            release_ids,
            method,
            lgbm,
            fit_window: parse_factor_research_range(&fit_window)?,
            inference_window: parse_factor_research_range(&inference_window)?,
            mapping,
            benchmark,
            max_task_allocation_bytes,
        };
        inner
            .validate()
            .map_err(|error| PyValueError::new_err(format!("invalid Strat request: {error:?}")))?;
        Ok(Self { inner })
    }

    #[getter]
    fn release_ids(&self) -> Vec<String> {
        self.inner
            .release_ids
            .iter()
            .map(|value| value.as_str().to_string())
            .collect()
    }

    #[getter]
    fn method(&self) -> &'static str {
        strat_method_name(&self.inner.method)
    }

    #[getter]
    fn fit_window(&self) -> (String, String) {
        format_factor_research_range(self.inner.fit_window)
    }

    #[getter]
    fn inference_window(&self) -> (String, String) {
        format_factor_research_range(self.inner.inference_window)
    }

    fn __repr__(&self) -> String {
        format!(
            "SynthesizeConfig(method={:?}, releases={}, fit_window={:?}, inference_window={:?})",
            self.method(),
            self.inner.release_ids.len(),
            self.fit_window(),
            self.inference_window()
        )
    }
}

/// Prepared factor-warehouse input bundle produced prior to strategy synthesis (`CR-082`).
#[pyclass(name = "StratPreparation", from_py_object)]
#[derive(Clone)]
pub struct PyStratPreparation {
    pub(super) inner: StratPreparation,
}

#[pymethods]
impl PyStratPreparation {
    #[getter]
    fn preparation_id(&self) -> String {
        self.inner.preparation_id.clone()
    }

    #[getter]
    fn reference_batch(&self) -> PyResult<Option<String>> {
        self.inner
            .reference_batch
            .as_ref()
            .map(|batch| {
                serde_json::to_string(batch).map_err(|error| {
                    PyRuntimeError::new_err(format!("reference batch encode failed: {error}"))
                })
            })
            .transpose()
    }

    fn __repr__(&self) -> String {
        format!(
            "StratPreparation(preparation_id={:?}, has_reference_batch={})",
            self.inner.preparation_id,
            self.inner.reference_batch.is_some()
        )
    }
}

/// Cryptographically fingerprinted strategy benchmark Rank IC comparison report (`CR-082`).
///
/// Compares the subject signal against built-in `equal_weight`, `ic_weighted`, and
/// `inverse_volatility` benchmarks on a common forward-return label panel.
#[pyclass(name = "StratBenchmarkComparison", from_py_object)]
#[derive(Clone)]
pub struct PyStratBenchmarkComparison {
    pub(super) inner: alfars_diag::StratBenchmarkComparison,
}

#[pymethods]
impl PyStratBenchmarkComparison {
    /// Canonical SHA-256 deterministic fingerprint of the sealed benchmark comparison.
    #[getter]
    fn fingerprint(&self) -> String {
        self.inner.deterministic_fingerprint.clone()
    }

    /// Mean cross-sectional Rank IC of the evaluated subject signal (`None` if unmeasured).
    #[getter]
    fn subject_mean_rank_ic(&self) -> Option<f64> {
        self.inner.subject.mean_rank_ic
    }

    /// Mean cross-sectional Rank IC keyed by benchmark name (`equal_weight`, `ic_weighted`, `inverse_volatility`).
    #[getter]
    fn benchmark_mean_rank_ic(&self) -> std::collections::HashMap<String, Option<f64>> {
        [
            (
                "equal_weight".to_string(),
                self.inner.equal_weight.mean_rank_ic,
            ),
            (
                "ic_weighted".to_string(),
                self.inner.ic_weighted.mean_rank_ic,
            ),
            (
                "inverse_volatility".to_string(),
                self.inner.inverse_volatility.mean_rank_ic,
            ),
        ]
        .into_iter()
        .collect()
    }

    /// Count of measured trading dates for `subject` and each built-in benchmark.
    #[getter]
    fn measured_dates(&self) -> std::collections::HashMap<String, u64> {
        [
            ("subject".to_string(), self.inner.subject.measured_dates),
            (
                "equal_weight".to_string(),
                self.inner.equal_weight.measured_dates,
            ),
            (
                "ic_weighted".to_string(),
                self.inner.ic_weighted.measured_dates,
            ),
            (
                "inverse_volatility".to_string(),
                self.inner.inverse_volatility.measured_dates,
            ),
        ]
        .into_iter()
        .collect()
    }

    fn __repr__(&self) -> String {
        let subj = self
            .inner
            .subject
            .mean_rank_ic
            .map_or_else(|| "None".to_string(), |v| format!("{v:.4}"));
        let fp = &self.inner.deterministic_fingerprint
            [..self.inner.deterministic_fingerprint.len().min(12)];
        format!(
            "StratBenchmarkComparison(subject_mean_rank_ic={subj}, measured_dates={}, fingerprint={fp:?})",
            self.inner.subject.measured_dates,
        )
    }
}

/// Synthesized alpha strategy record with causal signal panel, model versions, and benchmark comparison link.
#[pyclass(name = "Strat", from_py_object)]
#[derive(Clone)]
pub struct PyStrat {
    pub(super) inner: StratRecord,
}

/// Lightweight in-memory multi-factor blend preview signal (`lab.strat.preview`).
#[pyclass(name = "StratPreview", frozen)]
pub struct PyStratPreview {
    pub(super) inner: alfars_lab::StratPreview,
    pub(super) symbols: Option<Vec<String>>,
}

/// Factor-library subset selection summary returned by `lab.strat.select_library`.
#[pyclass(name = "StratLibrarySelection", frozen)]
pub struct PyStratLibrarySelection {
    pub(super) inner: StratLibrarySelection,
}

#[pymethods]
impl PyStratLibrarySelection {
    #[getter]
    fn summary(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, self.inner.summary())
    }
    fn __repr__(&self) -> String {
        let s = self.inner.summary();
        format!(
            "StratLibrarySelection(plan_id={:?}, selected={}, excluded={})",
            s.plan_id,
            s.selected.len(),
            s.excluded.len(),
        )
    }
}

/// Factor-catalog subset selection summary returned by `lab.strat.select_catalog`.
#[pyclass(name = "StratCatalogSelection", frozen)]
pub struct PyStratCatalogSelection {
    pub(super) inner: StratCatalogSelection,
}

#[pymethods]
impl PyStratCatalogSelection {
    #[getter]
    fn summary(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, self.inner.summary())
    }
    fn __repr__(&self) -> String {
        let s = self.inner.summary();
        format!(
            "StratCatalogSelection(plan_id={:?}, selected={}, excluded={})",
            s.plan_id,
            s.selected.len(),
            s.excluded.len(),
        )
    }
}

/// Strategy research backtest outcome containing daily PnL, cost, turnover, NAV, and benchmark excess curves.
#[pyclass(name = "StratResearchBacktest", frozen)]
pub struct PyStratResearchBacktest {
    pub(super) inner: StratResearchBacktest,
}

#[pymethods]
impl PyStratResearchBacktest {
    #[getter]
    fn dates(&self) -> Vec<u64> {
        self.inner
            .dates()
            .iter()
            .copied()
            .map(TradingDate::days)
            .collect()
    }
    #[getter]
    fn summary(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, self.inner.summary())
    }
    #[getter]
    fn net_pnl(&self) -> Vec<f64> {
        self.inner.net_pnl().to_vec()
    }
    #[getter]
    fn gross_pnl(&self) -> Vec<f64> {
        self.inner.gross_pnl().to_vec()
    }
    #[getter]
    fn commission(&self) -> Vec<f64> {
        self.inner.commission().to_vec()
    }
    #[getter]
    fn slippage(&self) -> Vec<f64> {
        self.inner.slippage().to_vec()
    }
    #[getter]
    fn turnover(&self) -> Vec<f64> {
        self.inner.turnover().to_vec()
    }
    #[getter]
    fn nav(&self) -> Vec<f64> {
        self.inner.nav().to_vec()
    }
    #[getter]
    fn gross_nav(&self) -> Vec<f64> {
        self.inner.gross_nav().to_vec()
    }
    #[getter]
    fn benchmark_nav(&self) -> Vec<f64> {
        self.inner.benchmark_nav().to_vec()
    }
    #[getter]
    fn excess(&self) -> Vec<f64> {
        self.inner.excess().to_vec()
    }
    fn __repr__(&self) -> String {
        format!(
            "StratResearchBacktest(dates={}, final_nav={:.4})",
            self.inner.dates().len(),
            self.inner.nav().last().copied().unwrap_or(1.0),
        )
    }
}

/// Pair of baseline factor-synthesis benchmarks (`equal_weight` and `ic_weighted`).
#[pyclass(name = "StratFactorBenchmarks", frozen)]
pub struct PyStratFactorBenchmarks {
    pub(super) inner: StratFactorBenchmarks,
}

#[pymethods]
impl PyStratFactorBenchmarks {
    #[getter]
    fn equal_weight(&self) -> PyStratFactorBenchmark {
        PyStratFactorBenchmark {
            inner: self.inner.equal_weight_handle(),
        }
    }
    #[getter]
    fn ic_weighted(&self) -> PyStratFactorBenchmark {
        PyStratFactorBenchmark {
            inner: self.inner.ic_weighted_handle(),
        }
    }
    fn __repr__(&self) -> &'static str {
        "StratFactorBenchmarks(benchmarks=['equal_weight', 'ic_weighted'])"
    }
}

/// Single baseline factor-synthesis benchmark panel carrying fitted/inference signals and evaluation summary.
#[pyclass(name = "StratFactorBenchmark", frozen)]
pub struct PyStratFactorBenchmark {
    pub(super) inner: Arc<StratFactorBenchmark>,
}

impl PyStratFactorBenchmark {
    fn array<'py>(&self, py: Python<'py>, values: Vec<f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let signal = &self.inner.baseline().signal;
        let matrix = Array2::from_shape_vec((signal.rows.len(), signal.instruments.len()), values)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(matrix.into_pyarray(py))
    }

    fn missing_rows<T: std::fmt::Debug>(&self, missing: &[Option<T>]) -> Vec<Vec<Option<String>>> {
        missing
            .chunks(self.inner.baseline().signal.instruments.len())
            .map(|row| {
                row.iter()
                    .map(|reason| reason.as_ref().map(|reason| format!("{reason:?}")))
                    .collect()
            })
            .collect()
    }
}

#[pymethods]
impl PyStratFactorBenchmark {
    #[getter]
    fn fitted_dates(&self) -> Vec<u64> {
        self.inner
            .fitted_dates()
            .iter()
            .copied()
            .map(TradingDate::days)
            .collect()
    }
    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let shape = (
            self.inner.fitted_dates().len(),
            self.inner.baseline().signal.instruments.len(),
        );
        let matrix = Array2::from_shape_vec(shape, self.inner.fitted_values().to_vec())
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(matrix.into_pyarray(py))
    }
    #[getter]
    fn fitted_missing(&self) -> Vec<Vec<Option<String>>> {
        self.missing_rows(self.inner.fitted_missing())
    }
    #[getter]
    fn fitted_summary(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, self.inner.fitted_summary())
    }
    #[getter]
    fn dates(&self) -> Vec<u64> {
        self.inner
            .baseline()
            .signal
            .rows
            .iter()
            .copied()
            .map(TradingDate::days)
            .collect()
    }
    #[getter]
    fn instruments(&self) -> Vec<u64> {
        self.inner
            .baseline()
            .signal
            .instruments
            .iter()
            .copied()
            .map(alfars_core::ids::InstrumentId::as_u64)
            .collect()
    }
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.array(py, self.inner.values().to_vec())
    }
    #[getter]
    fn missing(&self) -> Vec<Vec<Option<String>>> {
        self.missing_rows(self.inner.missing())
    }
    #[getter]
    fn label(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let label = self.inner.label();
        let result = PyDict::new(py);
        result.set_item(
            "values",
            self.array(
                py,
                label
                    .panel
                    .values
                    .iter()
                    .map(|v| v.unwrap_or(f64::NAN))
                    .collect(),
            )?,
        )?;
        result.set_item("missing", self.missing_rows(&label.panel.missing))?;
        result.set_item(
            "input_version",
            serde_to_py_dict(py, &label.source_input_version)?,
        )?;
        Ok(result.into_any().unbind())
    }
    #[getter]
    fn summary(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, self.inner.summary())
    }
    #[getter]
    fn estimated_allocation_bytes(&self) -> usize {
        self.inner.estimated_allocation_bytes()
    }
    fn __repr__(&self) -> String {
        let sig = &self.inner.baseline().signal;
        format!(
            "StratFactorBenchmark(dates={}, assets={}, fitted_dates={})",
            sig.rows.len(),
            sig.instruments.len(),
            self.inner.fitted_dates().len(),
        )
    }
}

/// Walk-forward LightGBM alpha research output carrying out-of-sample predictions, windows, and feature importances.
#[pyclass(name = "StratLgbmResearch", frozen)]
pub struct PyStratLgbmResearch {
    pub(super) inner: alfars_lab::StratLgbmResearch,
    pub(super) symbols: Option<Vec<String>>,
}

#[cfg(test)]
pub(crate) fn with_research_fitted_projection<R>(
    research: alfars_lab::StratLgbmResearch,
    replay: impl FnOnce(&alfars_lab::StratLgbmResearch) -> R,
) -> R {
    Python::initialize();
    Python::attach(|py| {
        let holder = Py::new(
            py,
            PyStratLgbmResearch {
                inner: research,
                symbols: None,
            },
        )
        .unwrap();
        let values = holder.bind(py).getattr("fitted_values").unwrap();
        let missing = holder.bind(py).getattr("fitted_missing").unwrap();
        let model = holder.borrow(py);
        let result = replay(&model.inner);
        // The actual public ndarray and Python list stay alive throughout replay.
        assert_eq!(values.len().unwrap(), model.inner.fitted_dates().len());
        assert_eq!(missing.len().unwrap(), model.inner.fitted_dates().len());
        result
    })
}

#[cfg(test)]
pub(crate) fn with_benchmark_fitted_projections<R>(
    pair: &StratFactorBenchmarks,
    replay: impl FnOnce() -> R,
) -> R {
    Python::initialize();
    Python::attach(|py| {
        let equal = Py::new(
            py,
            PyStratFactorBenchmark {
                inner: pair.equal_weight_handle(),
            },
        )
        .unwrap();
        let ic = Py::new(
            py,
            PyStratFactorBenchmark {
                inner: pair.ic_weighted_handle(),
            },
        )
        .unwrap();
        let projections = [&equal, &ic].map(|owner| {
            (
                owner.bind(py).getattr("fitted_values").unwrap(),
                owner.bind(py).getattr("fitted_missing").unwrap(),
            )
        });
        let result = replay();
        for (values, missing) in &projections {
            assert_eq!(
                values.len().unwrap(),
                pair.equal_weight().fitted_dates().len()
            );
            assert_eq!(
                missing.len().unwrap(),
                pair.equal_weight().fitted_dates().len()
            );
        }
        result
    })
}

fn canonical_symbol_perm(symbols: &Option<Vec<String>>) -> Option<Vec<usize>> {
    let syms = symbols.as_ref()?;
    let n = syms.len();
    if n <= 1 {
        return None;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| syms[a].cmp(&syms[b]));
    if order.iter().enumerate().all(|(i, &p)| i == p) {
        None
    } else {
        Some(order)
    }
}

fn permute_matrix_cols(
    values: Vec<f64>,
    n_rows: usize,
    n_cols: usize,
    perm: Option<&[usize]>,
) -> Vec<f64> {
    let Some(order) = perm else {
        return values;
    };
    let mut out = vec![f64::NAN; n_rows * n_cols];
    for r in 0..n_rows {
        let off = r * n_cols;
        for (new_c, &old_c) in order.iter().enumerate() {
            out[off + new_c] = values[off + old_c];
        }
    }
    out
}

impl PyStratLgbmResearch {
    fn array<'py>(&self, py: Python<'py>, values: Vec<f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let signal = &self.inner.baseline().signal;
        let n_rows = signal.rows.len();
        let n_cols = signal.instruments.len();
        let perm = canonical_symbol_perm(&self.symbols);
        let vals = permute_matrix_cols(values, n_rows, n_cols, perm.as_deref());
        let matrix = Array2::from_shape_vec((n_rows, n_cols), vals)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(matrix.into_pyarray(py))
    }
}

#[pymethods]
impl PyStratLgbmResearch {
    #[getter]
    fn _is_native_library(&self) -> bool {
        self.inner.has_native_library_origin()
    }
    #[getter]
    fn fitted_dates(&self) -> Vec<u64> {
        self.inner
            .fitted_dates()
            .iter()
            .copied()
            .map(TradingDate::days)
            .collect()
    }
    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n_rows = self.inner.fitted_dates().len();
        let n_cols = self.inner.baseline().signal.instruments.len();
        let perm = canonical_symbol_perm(&self.symbols);
        let vals = permute_matrix_cols(
            self.inner.fitted_values().to_vec(),
            n_rows,
            n_cols,
            perm.as_deref(),
        );
        let matrix = Array2::from_shape_vec((n_rows, n_cols), vals)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(matrix.into_pyarray(py))
    }
    #[getter]
    fn fitted_missing(&self) -> Vec<Vec<Option<String>>> {
        let n_cols = self.inner.baseline().signal.instruments.len();
        let perm = canonical_symbol_perm(&self.symbols);
        self.inner
            .fitted_missing()
            .chunks(n_cols)
            .map(|row| match perm.as_deref() {
                None => row
                    .iter()
                    .map(|reason| reason.as_ref().map(|r| format!("{r:?}")))
                    .collect(),
                Some(order) => order
                    .iter()
                    .map(|&j| row[j].as_ref().map(|r| format!("{r:?}")))
                    .collect(),
            })
            .collect()
    }
    #[getter]
    fn fitted_summary(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, self.inner.fitted_summary())
    }
    #[getter]
    fn catalog_selection(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.inner.catalog_selection() {
            Some(summary) => serde_to_py_dict(py, summary),
            None => Ok(py.None()),
        }
    }
    #[getter]
    fn library_selection(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.inner.library_selection() {
            Some(summary) => serde_to_py_dict(py, summary),
            None => Ok(py.None()),
        }
    }
    #[getter]
    fn dates(&self) -> Vec<u64> {
        self.inner
            .baseline()
            .signal
            .rows
            .iter()
            .copied()
            .map(TradingDate::days)
            .collect()
    }
    #[getter]
    fn instruments(&self) -> Vec<u64> {
        let insts = &self.inner.baseline().signal.instruments;
        match canonical_symbol_perm(&self.symbols) {
            None => insts
                .iter()
                .copied()
                .map(alfars_core::ids::InstrumentId::as_u64)
                .collect(),
            Some(order) => order.into_iter().map(|i| insts[i].as_u64()).collect(),
        }
    }
    #[getter]
    fn factor_fingerprints(&self) -> Vec<String> {
        self.inner.baseline().factor_fingerprints.clone()
    }
    #[getter]
    fn input_version_fingerprints(&self) -> Vec<String> {
        self.inner.baseline().input_version_fingerprints.clone()
    }
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.array(py, self.inner.values().to_vec())
    }
    #[getter]
    fn baseline<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.array(py, self.inner.baseline().signal.values.clone())
    }
    #[getter]
    fn labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.array(
            py,
            self.inner
                .label()
                .panel
                .values
                .iter()
                .map(|value| value.unwrap_or(f64::NAN))
                .collect(),
        )
    }
    #[getter]
    fn missing(&self) -> Vec<Vec<Option<String>>> {
        let n_cols = self.inner.baseline().signal.instruments.len();
        let perm = canonical_symbol_perm(&self.symbols);
        self.inner
            .missing()
            .chunks(n_cols)
            .map(|row| match perm.as_deref() {
                None => row
                    .iter()
                    .map(|reason| reason.as_ref().map(|r| format!("{r:?}")))
                    .collect(),
                Some(order) => order
                    .iter()
                    .map(|&j| row[j].as_ref().map(|r| format!("{r:?}")))
                    .collect(),
            })
            .collect()
    }
    #[getter]
    fn label_missing(&self) -> Vec<Vec<Option<String>>> {
        let n_cols = self.inner.baseline().signal.instruments.len();
        let perm = canonical_symbol_perm(&self.symbols);
        self.inner
            .label()
            .panel
            .missing
            .chunks(n_cols)
            .map(|row| match perm.as_deref() {
                None => row
                    .iter()
                    .map(|reason| reason.as_ref().map(|r| format!("{r:?}")))
                    .collect(),
                Some(order) => order
                    .iter()
                    .map(|&j| row[j].as_ref().map(|r| format!("{r:?}")))
                    .collect(),
            })
            .collect()
    }
    #[getter]
    fn label_input_version(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, &self.inner.label().source_input_version)
    }
    #[getter]
    fn parameters(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, &self.inner.parameters())
    }
    #[getter]
    fn windows(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        // AF-105: emit ISO YYYY-MM-DD window dates and named feature_importance dict[str, float].
        let feature_names = self.inner.feature_names();
        let out = pyo3::types::PyList::empty(py);
        for w in self.inner.windows() {
            let d = PyDict::new(py);
            let fmt = |days: u64| -> PyResult<String> {
                let d = u32::try_from(days)
                    .map_err(|_| PyValueError::new_err("window day index out of u32 range"))?;
                Ok(alfars_lab::execution::t2_weights::format_ymd(
                    alfars_core::time::Date::from_days(d),
                ))
            };
            d.set_item("training_start", fmt(w.training_start)?)?;
            d.set_item("training_end", fmt(w.training_end)?)?;
            d.set_item("inference_start", fmt(w.inference_start)?)?;
            d.set_item("inference_end", fmt(w.inference_end)?)?;
            d.set_item("training_samples", w.training_samples)?;
            d.set_item("model_text", &w.model_text)?;
            let fi_map = PyDict::new(py);
            for (idx, &imp) in w.feature_importance.iter().enumerate() {
                let name = feature_names
                    .get(idx)
                    .cloned()
                    .unwrap_or_else(|| format!("f{idx}"));
                fi_map.set_item(name, imp)?;
            }
            d.set_item("feature_importance", fi_map)?;
            d.set_item("feature_names", feature_names.to_vec())?;
            out.append(d)?;
        }
        Ok(out.into_any().unbind())
    }
    #[getter]
    fn estimated_allocation_bytes(&self) -> usize {
        self.inner.estimated_allocation_bytes()
    }
    #[getter]
    fn date_strs(&self) -> Vec<String> {
        self.inner
            .baseline()
            .signal
            .rows
            .iter()
            .map(fmt_trading_day)
            .collect()
    }
    #[getter]
    fn symbols(&self) -> PyResult<Vec<String>> {
        let syms = self.symbols.as_ref().ok_or_else(|| {
            PyValueError::new_err(
                "StratLgbmResearch.symbols unavailable; call lab.resolve_symbols(res.instruments)",
            )
        })?;
        match canonical_symbol_perm(&self.symbols) {
            None => Ok(syms.clone()),
            Some(order) => Ok(order.into_iter().map(|i| syms[i].clone()).collect()),
        }
    }
    #[pyo3(signature = (name=None, *, include_fitted=false))]
    fn to_factor(&self, name: Option<&str>, include_fitted: bool) -> PyResult<PyFactor> {
        let record = self
            .inner
            .to_factor_record(name, include_fitted)
            .map_err(lab_err)?;
        Ok(PyFactor {
            inner: record,
            symbols: self.symbols.clone(),
        })
    }
    #[pyo3(signature = (*, symbols=None, include_fitted=false))]
    fn to_polars(
        &self,
        py: Python<'_>,
        symbols: Option<Vec<String>>,
        include_fitted: bool,
    ) -> PyResult<Py<PyAny>> {
        let factor = self.to_factor(None, include_fitted)?;
        factor.to_polars(py, symbols, "lagged")
    }
    #[pyo3(signature = (*, symbols=None, include_fitted=false))]
    fn to_pandas(
        &self,
        py: Python<'_>,
        symbols: Option<Vec<String>>,
        include_fitted: bool,
    ) -> PyResult<Py<PyAny>> {
        let factor = self.to_factor(None, include_fitted)?;
        factor.to_pandas(py, symbols, "lagged")
    }
    fn __repr__(&self) -> String {
        let sig = &self.inner.baseline().signal;
        format!(
            "StratLgbmResearch(dates={}, assets={}, windows={}, features={})",
            sig.rows.len(),
            sig.instruments.len(),
            self.inner.windows().len(),
            self.inner.feature_names().len(),
        )
    }
}

/// Walk-forward linear alpha research output (`OLS`/`Ridge`/`Lasso`/`ElasticNet`) carrying predictions and window weights.
#[pyclass(name = "StratLinearResearch", frozen)]
pub struct PyStratLinearResearch {
    pub(super) inner: alfars_lab::StratLinearResearch,
    pub(super) symbols: Option<Vec<String>>,
}

impl PyStratLinearResearch {
    fn array<'py>(&self, py: Python<'py>, values: Vec<f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let signal = &self.inner.baseline().signal;
        let n_rows = signal.rows.len();
        let n_cols = signal.instruments.len();
        let perm = canonical_symbol_perm(&self.symbols);
        let vals = permute_matrix_cols(values, n_rows, n_cols, perm.as_deref());
        let matrix = Array2::from_shape_vec((n_rows, n_cols), vals)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(matrix.into_pyarray(py))
    }
}

#[pymethods]
impl PyStratLinearResearch {
    #[getter]
    fn fitted_dates(&self) -> Vec<u64> {
        self.inner
            .fitted_dates()
            .iter()
            .copied()
            .map(TradingDate::days)
            .collect()
    }
    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n_rows = self.inner.fitted_dates().len();
        let n_cols = self.inner.baseline().signal.instruments.len();
        let perm = canonical_symbol_perm(&self.symbols);
        let vals = permute_matrix_cols(
            self.inner.fitted_values().to_vec(),
            n_rows,
            n_cols,
            perm.as_deref(),
        );
        let matrix = Array2::from_shape_vec((n_rows, n_cols), vals)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(matrix.into_pyarray(py))
    }
    #[getter]
    fn fitted_missing(&self) -> Vec<Vec<Option<String>>> {
        let n_cols = self.inner.baseline().signal.instruments.len();
        let perm = canonical_symbol_perm(&self.symbols);
        self.inner
            .fitted_missing()
            .chunks(n_cols)
            .map(|row| match perm.as_deref() {
                None => row
                    .iter()
                    .map(|reason| reason.as_ref().map(|r| format!("{r:?}")))
                    .collect(),
                Some(order) => order
                    .iter()
                    .map(|&j| row[j].as_ref().map(|r| format!("{r:?}")))
                    .collect(),
            })
            .collect()
    }
    #[getter]
    fn fitted_summary(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, self.inner.fitted_summary())
    }
    #[getter]
    fn dates(&self) -> Vec<u64> {
        self.inner
            .baseline()
            .signal
            .rows
            .iter()
            .copied()
            .map(TradingDate::days)
            .collect()
    }
    #[getter]
    fn date_strs(&self) -> Vec<String> {
        self.inner
            .baseline()
            .signal
            .rows
            .iter()
            .map(fmt_trading_day)
            .collect()
    }
    #[getter]
    fn instruments(&self) -> Vec<u64> {
        let insts = &self.inner.baseline().signal.instruments;
        match canonical_symbol_perm(&self.symbols) {
            None => insts
                .iter()
                .copied()
                .map(alfars_core::ids::InstrumentId::as_u64)
                .collect(),
            Some(order) => order.into_iter().map(|i| insts[i].as_u64()).collect(),
        }
    }
    #[getter]
    fn symbols(&self) -> PyResult<Vec<String>> {
        let syms = self.symbols.as_ref().ok_or_else(|| {
            PyValueError::new_err(
                "StratLinearResearch.symbols unavailable; call lab.resolve_symbols(res.instruments)",
            )
        })?;
        match canonical_symbol_perm(&self.symbols) {
            None => Ok(syms.clone()),
            Some(order) => Ok(order.into_iter().map(|i| syms[i].clone()).collect()),
        }
    }
    #[getter]
    fn factor_fingerprints(&self) -> Vec<String> {
        self.inner.baseline().factor_fingerprints.clone()
    }
    #[getter]
    fn input_version_fingerprints(&self) -> Vec<String> {
        self.inner.baseline().input_version_fingerprints.clone()
    }
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.array(py, self.inner.values().to_vec())
    }
    #[getter]
    fn baseline<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.array(py, self.inner.baseline().signal.values.clone())
    }
    #[getter]
    fn labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.array(
            py,
            self.inner
                .label()
                .panel
                .values
                .iter()
                .map(|value| value.unwrap_or(f64::NAN))
                .collect(),
        )
    }
    #[getter]
    fn missing(&self) -> Vec<Vec<Option<String>>> {
        let n_cols = self.inner.baseline().signal.instruments.len();
        let perm = canonical_symbol_perm(&self.symbols);
        self.inner
            .missing()
            .chunks(n_cols)
            .map(|row| match perm.as_deref() {
                None => row
                    .iter()
                    .map(|reason| reason.as_ref().map(|r| format!("{r:?}")))
                    .collect(),
                Some(order) => order
                    .iter()
                    .map(|&j| row[j].as_ref().map(|r| format!("{r:?}")))
                    .collect(),
            })
            .collect()
    }
    #[getter]
    fn label_missing(&self) -> Vec<Vec<Option<String>>> {
        let n_cols = self.inner.baseline().signal.instruments.len();
        let perm = canonical_symbol_perm(&self.symbols);
        self.inner
            .label()
            .panel
            .missing
            .chunks(n_cols)
            .map(|row| match perm.as_deref() {
                None => row
                    .iter()
                    .map(|reason| reason.as_ref().map(|r| format!("{r:?}")))
                    .collect(),
                Some(order) => order
                    .iter()
                    .map(|&j| row[j].as_ref().map(|r| format!("{r:?}")))
                    .collect(),
            })
            .collect()
    }
    #[getter]
    fn label_input_version(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, &self.inner.label().source_input_version)
    }
    #[getter]
    fn parameters(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, self.inner.parameters())
    }
    #[getter]
    fn windows(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        // AF-105: emit ISO YYYY-MM-DD window dates matching StratLgbmResearch.windows.
        let out = pyo3::types::PyList::empty(py);
        for w in self.inner.windows() {
            let d = PyDict::new(py);
            let fmt = |days: u64| -> PyResult<String> {
                let d = u32::try_from(days)
                    .map_err(|_| PyValueError::new_err("window day index out of u32 range"))?;
                Ok(alfars_lab::execution::t2_weights::format_ymd(
                    alfars_core::time::Date::from_days(d),
                ))
            };
            d.set_item("training_start", fmt(w.training_start)?)?;
            d.set_item("training_end", fmt(w.training_end)?)?;
            d.set_item("inference_start", fmt(w.inference_start)?)?;
            d.set_item("inference_end", fmt(w.inference_end)?)?;
            d.set_item("training_samples", w.training_samples)?;
            d.set_item("alpha", w.alpha)?;
            d.set_item("intercept", w.intercept)?;
            let coefs = PyDict::new(py);
            for (k, &v) in &w.coefficients {
                coefs.set_item(k, v)?;
            }
            d.set_item("coefficients", coefs)?;
            d.set_item("n_nonzero", w.n_nonzero)?;
            out.append(d)?;
        }
        Ok(out.into_any().unbind())
    }
    #[getter]
    fn estimated_allocation_bytes(&self) -> usize {
        self.inner.estimated_allocation_bytes()
    }
    #[pyo3(signature = (name=None, *, include_fitted=false))]
    fn to_factor(&self, name: Option<&str>, include_fitted: bool) -> PyResult<PyFactor> {
        let record = self
            .inner
            .to_factor_record(name, include_fitted)
            .map_err(lab_err)?;
        Ok(PyFactor {
            inner: record,
            symbols: self.symbols.clone(),
        })
    }
    #[pyo3(signature = (*, symbols=None, include_fitted=false))]
    fn to_polars(
        &self,
        py: Python<'_>,
        symbols: Option<Vec<String>>,
        include_fitted: bool,
    ) -> PyResult<Py<PyAny>> {
        let factor = self.to_factor(None, include_fitted)?;
        factor.to_polars(py, symbols, "lagged")
    }
    #[pyo3(signature = (*, symbols=None, include_fitted=false))]
    fn to_pandas(
        &self,
        py: Python<'_>,
        symbols: Option<Vec<String>>,
        include_fitted: bool,
    ) -> PyResult<Py<PyAny>> {
        let factor = self.to_factor(None, include_fitted)?;
        factor.to_pandas(py, symbols, "lagged")
    }
    fn __repr__(&self) -> String {
        let sig = &self.inner.baseline().signal;
        format!(
            "StratLinearResearch(dates={}, assets={}, windows={})",
            sig.rows.len(),
            sig.instruments.len(),
            self.inner.windows().len(),
        )
    }
}

#[pymethods]
impl PyStratPreview {
    #[getter]
    fn method(&self) -> &str {
        &self.inner.method
    }

    #[getter]
    fn factor_fingerprints(&self) -> Vec<String> {
        self.inner.factor_fingerprints.clone()
    }

    #[getter]
    fn input_version_fingerprints(&self) -> Vec<String> {
        self.inner.input_version_fingerprints.clone()
    }

    #[getter]
    fn dates(&self) -> Vec<u64> {
        self.inner
            .signal
            .rows
            .iter()
            .copied()
            .map(TradingDate::days)
            .collect()
    }

    #[getter]
    fn instruments(&self) -> Vec<u64> {
        let insts = &self.inner.signal.instruments;
        match canonical_symbol_perm(&self.symbols) {
            None => insts
                .iter()
                .copied()
                .map(alfars_core::ids::InstrumentId::as_u64)
                .collect(),
            Some(order) => order.into_iter().map(|i| insts[i].as_u64()).collect(),
        }
    }

    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let signal = &self.inner.signal;
        let n_rows = signal.rows.len();
        let n_cols = signal.instruments.len();
        let perm = canonical_symbol_perm(&self.symbols);
        let vals = permute_matrix_cols(signal.values.clone(), n_rows, n_cols, perm.as_deref());
        let matrix = Array2::from_shape_vec((n_rows, n_cols), vals)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(matrix.into_pyarray(py))
    }

    #[getter]
    fn missing(&self) -> Vec<Vec<Option<String>>> {
        let n_cols = self.inner.signal.instruments.len();
        let perm = canonical_symbol_perm(&self.symbols);
        self.inner
            .signal
            .missing
            .chunks(n_cols)
            .map(|row| match perm.as_deref() {
                None => row
                    .iter()
                    .map(|reason| reason.as_ref().map(|reason| format!("{reason:?}")))
                    .collect(),
                Some(order) => order
                    .iter()
                    .map(|&j| row[j].as_ref().map(|reason| format!("{reason:?}")))
                    .collect(),
            })
            .collect()
    }

    #[getter]
    fn lag_sessions(&self) -> u8 {
        self.inner.lag_sessions
    }

    #[getter]
    fn estimated_allocation_bytes(&self) -> usize {
        self.inner.estimated_allocation_bytes
    }

    #[getter]
    fn date_strs(&self) -> Vec<String> {
        self.inner.signal.rows.iter().map(fmt_trading_day).collect()
    }

    #[getter]
    fn symbols(&self) -> PyResult<Vec<String>> {
        let syms = self.symbols.as_ref().ok_or_else(|| {
            PyValueError::new_err(
                "StratPreview.symbols unavailable; call lab.resolve_symbols(preview.instruments)",
            )
        })?;
        match canonical_symbol_perm(&self.symbols) {
            None => Ok(syms.clone()),
            Some(order) => Ok(order.into_iter().map(|i| syms[i].clone()).collect()),
        }
    }

    #[pyo3(signature = (name=None))]
    fn to_factor(&self, name: Option<&str>) -> PyResult<PyFactor> {
        let record = self.inner.to_factor_record(name).map_err(lab_err)?;
        Ok(PyFactor {
            inner: record,
            symbols: self.symbols.clone(),
        })
    }

    #[pyo3(signature = (*, symbols=None, align="lagged"))]
    fn to_polars(
        &self,
        py: Python<'_>,
        symbols: Option<Vec<String>>,
        align: &str,
    ) -> PyResult<Py<PyAny>> {
        let factor = self.to_factor(None)?;
        factor.to_polars(py, symbols, align)
    }

    #[pyo3(signature = (*, symbols=None, align="lagged"))]
    fn to_pandas(
        &self,
        py: Python<'_>,
        symbols: Option<Vec<String>>,
        align: &str,
    ) -> PyResult<Py<PyAny>> {
        let factor = self.to_factor(None)?;
        factor.to_pandas(py, symbols, align)
    }

    fn __repr__(&self) -> String {
        let sig = &self.inner.signal;
        format!(
            "StratPreview(method={:?}, dates={}, assets={}, lag_sessions={})",
            self.inner.method,
            sig.rows.len(),
            sig.instruments.len(),
            self.inner.lag_sessions,
        )
    }
}

#[pymethods]
impl PyStrat {
    #[getter]
    fn fingerprint(&self) -> String {
        self.inner.deterministic_fingerprint.clone()
    }

    #[getter]
    fn release_ids(&self) -> Vec<String> {
        self.inner
            .request
            .release_ids
            .iter()
            .map(|value| value.as_str().to_string())
            .collect()
    }

    #[getter]
    fn method(&self) -> &'static str {
        strat_method_name(&self.inner.request.method)
    }

    #[getter]
    fn fit_window(&self) -> (String, String) {
        format_factor_research_range(self.inner.request.fit_window)
    }

    #[getter]
    fn inference_window(&self) -> (String, String) {
        format_factor_research_range(self.inner.request.inference_window)
    }

    #[getter]
    fn dates(&self) -> Vec<u64> {
        self.inner
            .signal
            .rows
            .iter()
            .copied()
            .map(TradingDate::days)
            .collect()
    }

    #[getter]
    fn instruments(&self) -> Vec<u64> {
        self.inner
            .signal
            .instruments
            .iter()
            .copied()
            .map(alfars_core::ids::InstrumentId::as_u64)
            .collect()
    }

    #[getter]
    fn signal_values(&self) -> Vec<Option<f64>> {
        self.inner
            .signal
            .values
            .iter()
            .zip(&self.inner.signal.missing)
            .map(|(value, missing)| (missing.is_none() && value.is_finite()).then_some(*value))
            .collect()
    }

    #[getter]
    fn signal_missing(&self) -> Vec<Option<String>> {
        self.inner
            .signal
            .missing
            .iter()
            .map(|missing| missing.as_ref().map(|value| format!("{value:?}")))
            .collect()
    }

    #[getter]
    fn parameter_version_id(&self) -> Option<String> {
        self.inner
            .parameter_version
            .as_ref()
            .map(|version| version.id.as_str().to_string())
    }

    #[getter]
    fn model_version_ids(&self) -> Vec<String> {
        self.inner
            .model_versions
            .iter()
            .map(|version| version.id.as_str().to_string())
            .collect()
    }

    #[getter]
    fn model_artifact_fingerprint(&self) -> Option<String> {
        self.inner.model_artifact_fingerprint.clone()
    }

    #[getter]
    fn benchmark_comparison_fingerprint(&self) -> String {
        self.inner.benchmark_comparison_fingerprint.clone()
    }

    fn __repr__(&self) -> String {
        let fp = &self.inner.deterministic_fingerprint;
        let fp_short = &fp[..fp.len().min(12)];
        format!(
            "Strat(method={:?}, dates={}, assets={}, fingerprint={fp_short:?})",
            self.method(),
            self.inner.signal.rows.len(),
            self.inner.signal.instruments.len(),
        )
    }
}
