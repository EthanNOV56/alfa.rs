use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use alfars_core::time::TradingDate;

use super::conversions::{
    canonical_symbol_perm, fmt_trading_day, lab_err, permute_matrix_cols, serde_to_py_dict,
};
use super::factor::PyFactor;

/// Lightweight in-memory multi-factor blend preview signal (`lab.strat.preview`).
#[pyclass(name = "StratPreview", frozen)]
pub(crate) struct PyStratPreview {
    pub(super) inner: alfars_lab::StratPreview,
    pub(super) symbols: Option<Vec<String>>,
}

/// Walk-forward LightGBM alpha research output carrying out-of-sample predictions, windows, and feature importances.
#[pyclass(name = "StratLgbmResearch", frozen)]
pub(crate) struct PyStratLgbmResearch {
    pub(super) inner: alfars_lab::StratLgbmResearch,
    pub(super) symbols: Option<Vec<String>>,
}

impl PyStratLgbmResearch {
    fn array<'py>(&self, py: Python<'py>, values: Vec<f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let signal = &self.inner.baseline().signal;
        let n_rows = signal.rows.len();
        let n_cols = signal.instruments.len();
        let perm = self.symbols.as_deref().and_then(canonical_symbol_perm);
        let vals = permute_matrix_cols(values, n_rows, n_cols, perm.as_deref())?;
        let matrix = Array2::from_shape_vec((n_rows, n_cols), vals)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(matrix.into_pyarray(py))
    }
}

#[pymethods]
impl PyStratLgbmResearch {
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
        let perm = self.symbols.as_deref().and_then(canonical_symbol_perm);
        let vals = permute_matrix_cols(
            self.inner.fitted_values().to_vec(),
            n_rows,
            n_cols,
            perm.as_deref(),
        )?;
        let matrix = Array2::from_shape_vec((n_rows, n_cols), vals)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(matrix.into_pyarray(py))
    }
    #[getter]
    fn fitted_missing(&self) -> Vec<Vec<Option<String>>> {
        let n_cols = self.inner.baseline().signal.instruments.len();
        let perm = self.symbols.as_deref().and_then(canonical_symbol_perm);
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
        match self.symbols.as_deref().and_then(canonical_symbol_perm) {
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
        let perm = self.symbols.as_deref().and_then(canonical_symbol_perm);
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
        let perm = self.symbols.as_deref().and_then(canonical_symbol_perm);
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
        match self.symbols.as_deref().and_then(canonical_symbol_perm) {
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
        Ok(PyFactor::new(record, self.symbols.clone()))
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
pub(crate) struct PyStratLinearResearch {
    pub(super) inner: alfars_lab::StratLinearResearch,
    pub(super) symbols: Option<Vec<String>>,
}

impl PyStratLinearResearch {
    fn array<'py>(&self, py: Python<'py>, values: Vec<f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let signal = &self.inner.baseline().signal;
        let n_rows = signal.rows.len();
        let n_cols = signal.instruments.len();
        let perm = self.symbols.as_deref().and_then(canonical_symbol_perm);
        let vals = permute_matrix_cols(values, n_rows, n_cols, perm.as_deref())?;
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
        let perm = self.symbols.as_deref().and_then(canonical_symbol_perm);
        let vals = permute_matrix_cols(
            self.inner.fitted_values().to_vec(),
            n_rows,
            n_cols,
            perm.as_deref(),
        )?;
        let matrix = Array2::from_shape_vec((n_rows, n_cols), vals)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(matrix.into_pyarray(py))
    }
    #[getter]
    fn fitted_missing(&self) -> Vec<Vec<Option<String>>> {
        let n_cols = self.inner.baseline().signal.instruments.len();
        let perm = self.symbols.as_deref().and_then(canonical_symbol_perm);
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
        match self.symbols.as_deref().and_then(canonical_symbol_perm) {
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
        match self.symbols.as_deref().and_then(canonical_symbol_perm) {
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
        let perm = self.symbols.as_deref().and_then(canonical_symbol_perm);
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
        let perm = self.symbols.as_deref().and_then(canonical_symbol_perm);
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
        Ok(PyFactor::new(record, self.symbols.clone()))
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
        match self.symbols.as_deref().and_then(canonical_symbol_perm) {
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
        let perm = self.symbols.as_deref().and_then(canonical_symbol_perm);
        let vals = permute_matrix_cols(signal.values.clone(), n_rows, n_cols, perm.as_deref())?;
        let matrix = Array2::from_shape_vec((n_rows, n_cols), vals)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(matrix.into_pyarray(py))
    }

    #[getter]
    fn missing(&self) -> Vec<Vec<Option<String>>> {
        let n_cols = self.inner.signal.instruments.len();
        let perm = self.symbols.as_deref().and_then(canonical_symbol_perm);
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
        match self.symbols.as_deref().and_then(canonical_symbol_perm) {
            None => Ok(syms.clone()),
            Some(order) => Ok(order.into_iter().map(|i| syms[i].clone()).collect()),
        }
    }

    #[pyo3(signature = (name=None))]
    fn to_factor(&self, name: Option<&str>) -> PyResult<PyFactor> {
        let record = self.inner.to_factor_record(name).map_err(lab_err)?;
        Ok(PyFactor::new(record, self.symbols.clone()))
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

/// Walk-forward neural alpha research output returned by `lab.strat.research_neural(...)`.
#[pyclass(name = "StratNeuralResearch", frozen)]
pub(crate) struct PyStratNeuralResearch {
    pub(super) inner: alfars_lab::StratNeuralResearch,
    pub(super) symbols: Option<Vec<String>>,
}

impl PyStratNeuralResearch {
    fn array<'py>(&self, py: Python<'py>, values: Vec<f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let signal = &self.inner.baseline().signal;
        let n_rows = signal.rows.len();
        let n_cols = signal.instruments.len();
        let perm = self.symbols.as_deref().and_then(canonical_symbol_perm);
        let vals = permute_matrix_cols(values, n_rows, n_cols, perm.as_deref())?;
        let matrix = Array2::from_shape_vec((n_rows, n_cols), vals)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(matrix.into_pyarray(py))
    }
}

#[pymethods]
impl PyStratNeuralResearch {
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
        match self.symbols.as_deref().and_then(canonical_symbol_perm) {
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
                "StratNeuralResearch.symbols unavailable; call lab.resolve_symbols(res.instruments)",
            )
        })?;
        match self.symbols.as_deref().and_then(canonical_symbol_perm) {
            None => Ok(syms.clone()),
            Some(order) => Ok(order.into_iter().map(|i| syms[i].clone()).collect()),
        }
    }
    #[getter]
    fn feature_names(&self) -> Vec<String> {
        self.inner.feature_names().to_vec()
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
        let perm = self.symbols.as_deref().and_then(canonical_symbol_perm);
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
        let perm = self.symbols.as_deref().and_then(canonical_symbol_perm);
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
            d.set_item("seed_final_losses", w.seed_final_losses.clone())?;
            d.set_item("seeds_used", w.seeds_used.clone())?;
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
        Ok(PyFactor::new(record, self.symbols.clone()))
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
            "StratNeuralResearch(dates={}, assets={}, windows={}, features={})",
            sig.rows.len(),
            sig.instruments.len(),
            self.inner.windows().len(),
            self.inner.feature_names().len(),
        )
    }
}
