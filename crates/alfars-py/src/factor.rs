use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use alfars_lab::FactorValueRecord;

use super::conversions::{canonical_symbol_perm, fmt_trading_day};

/// Evaluated point-in-time factor panel carrying causal values, provenance, and canonical symbol axes.
#[pyclass(name = "Factor", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyFactor {
    pub inner: FactorValueRecord,
    pub symbols: Option<Vec<String>>,
}

#[pymethods]
impl PyFactor {
    #[getter]
    fn id(&self) -> u64 {
        self.inner.id()
    }
    #[getter]
    fn market(&self) -> String {
        self.inner.market().to_string()
    }
    /// CR-201: the input panel frequency label this factor value was computed
    /// on ("1d" | "1q"). Q1 records carry "1q"; daily records stay "1d".
    #[getter]
    fn frequency_code(&self) -> String {
        self.inner.frequency_code().to_string()
    }
    /// cr-066: the per-day participation mask fingerprint (None = the run
    /// carried no mask); participates in the deterministic fingerprint.
    #[getter]
    fn mask_fingerprint(&self) -> Option<String> {
        self.inner.mask_fingerprint()
    }
    #[getter]
    fn dates(&self) -> Vec<u64> {
        self.inner.dates().iter().map(|date| date.days()).collect()
    }
    /// ISO `"YYYY-MM-DD"` strings corresponding to `self.dates`.
    #[getter]
    fn date_strs(&self) -> Vec<String> {
        self.inner.dates().iter().map(fmt_trading_day).collect()
    }
    /// Deprecated compatibility alias; dates are the sole row axis.
    #[getter]
    fn rows(&self) -> Vec<u64> {
        self.dates()
    }
    #[getter]
    fn instruments(&self) -> Vec<u64> {
        let raw: Vec<u64> = self
            .inner
            .instruments()
            .iter()
            .map(|instrument| instrument.as_u64())
            .collect();
        match self.canonical_col_order() {
            None => raw,
            Some(order) => order
                .into_iter()
                .filter_map(|i| raw.get(i).copied())
                .collect(),
        }
    }
    /// Resolved canonical instrument codes in deterministic lexicographical order (AF-057),
    /// matching `lab.panel()['codes']` and `self.values` columns.
    #[getter]
    fn symbols(&self) -> PyResult<Vec<String>> {
        let syms = self.symbols.as_ref().ok_or_else(|| {
            PyValueError::new_err(
                "Factor.symbols unavailable on detached artifact; call lab.resolve_symbols(factor.instruments)",
            )
        })?;
        match self.canonical_col_order() {
            None => Ok(syms.clone()),
            Some(order) => Ok(order
                .into_iter()
                .filter_map(|i| syms.get(i).cloned())
                .collect()),
        }
    }
    /// Ergonomic alias for `self.symbols` matching `lab.panel()['codes']` (AF-057).
    #[getter]
    fn codes(&self) -> PyResult<Vec<String>> {
        self.symbols()
    }
    /// Convert this `Factor` into a wide `polars.DataFrame` with a `"date"` column
    /// (ISO `"YYYY-MM-DD"` strings) and one `Float64` column per instrument symbol.
    ///
    /// - `align="lagged"` (default): `values[i]` is the actionable signal for `dates[i]`
    ///   (computed from data through `dates[i - lag_sessions]`).
    /// - `align="raw"`: shifts rows up by `lag_sessions` so row `i` aligns to the
    ///   evaluation date `dates[i]` (trailing `lag_sessions` rows become NaN; for
    ///   complete unlagged parity including the final date, use `lab.factor.eval_raw`).
    #[pyo3(signature = (*, symbols=None, align="lagged"))]
    pub(super) fn to_polars(
        &self,
        py: Python<'_>,
        symbols: Option<Vec<String>>,
        align: &str,
    ) -> PyResult<Py<PyAny>> {
        let (date_strs, col_names, shifted_values) = self.aligned_matrix(symbols, align)?;
        let n_dates = date_strs.len();
        let n_cols = col_names.len();
        let pl = py.import("polars")?;
        let data = PyDict::new(py);
        data.set_item("date", date_strs)?;
        for (c, sym) in col_names.into_iter().enumerate() {
            let mut col_vec = Vec::with_capacity(n_dates);
            for r in 0..n_dates {
                col_vec.push(
                    shifted_values
                        .get(r * n_cols + c)
                        .copied()
                        .unwrap_or(f64::NAN),
                );
            }
            data.set_item(sym, col_vec)?;
        }
        let df = pl.call_method1("DataFrame", (data,))?;
        Ok(df.unbind())
    }
    /// Convert this `Factor` into a `pandas.DataFrame` indexed by ISO `"YYYY-MM-DD"`
    /// date strings with instrument symbols as columns.
    ///
    /// Pass `align="raw"` to un-shift by `lag_sessions` for evaluation-date inspection.
    #[pyo3(signature = (*, symbols=None, align="lagged"))]
    pub(super) fn to_pandas(
        &self,
        py: Python<'_>,
        symbols: Option<Vec<String>>,
        align: &str,
    ) -> PyResult<Py<PyAny>> {
        let (date_strs, col_names, shifted_values) = self.aligned_matrix(symbols, align)?;
        let n_dates = date_strs.len();
        let n_cols = col_names.len();
        let matrix =
            Array2::from_shape_vec((n_dates, n_cols), shifted_values).map_err(|error| {
                PyRuntimeError::new_err(format!("factor value panel shape is invalid: {error}"))
            })?;
        let pd = py.import("pandas")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("index", date_strs)?;
        kwargs.set_item("columns", col_names)?;
        let df = pd.call_method("DataFrame", (matrix.into_pyarray(py),), Some(&kwargs))?;
        Ok(df.unbind())
    }
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let dates = self.inner.dates().len();
        let instruments = self.inner.instruments().len();
        let raw_values: Vec<f64> = self
            .inner
            .values()
            .iter()
            .map(|value| value.unwrap_or(f64::NAN))
            .collect();
        let values = match self.canonical_col_order() {
            None => raw_values,
            Some(order) => {
                let mut permuted = vec![f64::NAN; dates * instruments];
                for r in 0..dates {
                    let off = r * instruments;
                    for (new_c, &old_c) in order.iter().enumerate() {
                        if let (Some(dst), Some(&val)) =
                            (permuted.get_mut(off + new_c), raw_values.get(off + old_c))
                        {
                            *dst = val;
                        }
                    }
                }
                permuted
            }
        };
        let matrix = Array2::from_shape_vec((dates, instruments), values).map_err(|error| {
            PyRuntimeError::new_err(format!("factor value panel shape is invalid: {error}"))
        })?;
        Ok(matrix.into_pyarray(py))
    }
    #[getter]
    fn missing(&self) -> PyResult<Vec<Vec<Option<String>>>> {
        let dates = self.inner.dates().len();
        let instruments = self.inner.instruments().len();
        let missing = self.inner.missing();
        let expected = dates.checked_mul(instruments).ok_or_else(|| {
            PyRuntimeError::new_err("factor missing panel shape overflows address space")
        })?;
        if missing.len() != expected {
            return Err(PyRuntimeError::new_err(format!(
                "factor missing panel has {} cells, expected {dates} x {instruments} = {expected}",
                missing.len()
            )));
        }
        let order = self.canonical_col_order();
        Ok((0..dates)
            .map(|row| {
                let start = row * instruments;
                match order {
                    None => missing
                        .get(start..start + instruments)
                        .unwrap_or_default()
                        .to_vec(),
                    Some(ref ord) => ord
                        .iter()
                        .map(|&old_c| missing.get(start + old_c).cloned().flatten())
                        .collect(),
                }
            })
            .collect())
    }
    #[getter]
    fn datasets(&self) -> Vec<String> {
        self.inner.datasets()
    }
    #[getter]
    fn data_versions(&self) -> std::collections::HashMap<String, String> {
        self.inner.data_versions()
    }
    /// Deprecated compatibility alias; ambiguous multi-input provenance is
    /// intentionally not collapsed to one dataset.
    #[getter]
    fn dataset(&self) -> PyResult<String> {
        let datasets = self.inner.datasets();
        match datasets.as_slice() {
            [dataset] => Ok(dataset.clone()),
            [] => Err(PyValueError::new_err(
                "factor.dataset is unavailable because this artifact has no dataset; use factor.datasets",
            )),
            _ => Err(PyValueError::new_err(
                "factor.dataset is ambiguous for multi-dataset provenance; use factor.datasets",
            )),
        }
    }
    /// cr-058 v9: factor value instance direction self-description
    /// ("long" | "reverse"; instance property, not factor_id-global).
    #[getter]
    fn direction(&self) -> String {
        self.inner.direction().to_string()
    }
    /// cr-058 v9: the user-written expression verbatim.
    #[getter]
    fn expression(&self) -> String {
        self.inner.expression().to_string()
    }
    /// cr-058 v9: normalization note (e.g. "neg(expr)").
    #[getter]
    fn normalization(&self) -> String {
        self.inner.normalization().to_string()
    }
    /// Expr owns the sole one-session lag before any downstream consumer.
    #[getter]
    fn lag_sessions(&self) -> u8 {
        self.inner.lag_sessions()
    }
    #[getter]
    fn raw_factor_fingerprint(&self) -> String {
        self.inner.raw_factor_fingerprint().to_string()
    }
    /// cr-058 v9: instance fingerprint (direction + normalized values feed
    /// it — two direction instances differ).
    #[getter]
    fn deterministic_fingerprint(&self) -> String {
        self.inner.deterministic_fingerprint().to_string()
    }
    fn __repr__(&self) -> String {
        let fp = self.inner.deterministic_fingerprint();
        let fp_short = &fp[..fp.len().min(12)];
        format!(
            "Factor(dates={}, assets={}, lag_sessions={}, direction={:?}, fingerprint={fp_short:?})",
            self.inner.dates().len(),
            self.inner.instruments().len(),
            self.inner.lag_sessions(),
            self.inner.direction(),
        )
    }
}

impl PyFactor {
    /// Deterministic lexicographical symbol column permutation (`AF-057`), or `None` if already sorted / detached.
    pub(crate) fn canonical_col_order(&self) -> Option<Vec<usize>> {
        self.symbols.as_deref().and_then(canonical_symbol_perm)
    }

    fn aligned_matrix(
        &self,
        symbols: Option<Vec<String>>,
        align: &str,
    ) -> PyResult<(Vec<String>, Vec<String>, Vec<f64>)> {
        let lag_shift = match align {
            "lagged" => 0usize,
            "raw" => self.inner.lag_sessions() as usize,
            other => {
                return Err(PyValueError::new_err(format!(
                    "align must be \"lagged\" or \"raw\", got {other:?}"
                )));
            }
        };
        let n_dates = self.inner.dates().len();
        let n_cols = self.inner.instruments().len();
        let (col_names, perm) = match symbols {
            Some(s) => {
                if s.len() != n_cols {
                    return Err(PyValueError::new_err(format!(
                        "symbols length {} does not match Factor.instruments length {}",
                        s.len(),
                        n_cols
                    )));
                }
                // AF-057: attached Factor artifacts expose canonical sorted order on `.symbols`/`.values`/`.instruments`;
                // keep the same column permutation when callers pass explicit `symbols=factor.symbols` or `panel['codes']`.
                let p = if self.symbols.is_some() {
                    self.canonical_col_order()
                } else {
                    None
                };
                (s, p)
            }
            None => (self.symbols()?, self.canonical_col_order()),
        };
        let date_strs = self.date_strs();
        let raw_vals_unpermuted: Vec<f64> = self
            .inner
            .values()
            .iter()
            .map(|v| v.unwrap_or(f64::NAN))
            .collect();
        let raw_vals = match perm {
            None => raw_vals_unpermuted,
            Some(order) => {
                let mut permuted = vec![f64::NAN; n_dates * n_cols];
                for r in 0..n_dates {
                    let off = r * n_cols;
                    for (new_c, &old_c) in order.iter().enumerate() {
                        if let (Some(dst), Some(&val)) = (
                            permuted.get_mut(off + new_c),
                            raw_vals_unpermuted.get(off + old_c),
                        ) {
                            *dst = val;
                        }
                    }
                }
                permuted
            }
        };
        if lag_shift == 0 {
            return Ok((date_strs, col_names, raw_vals));
        }
        let mut shifted = vec![f64::NAN; n_dates * n_cols];
        for r in 0..n_dates.saturating_sub(lag_shift) {
            let src_start = (r + lag_shift) * n_cols;
            let dst_start = r * n_cols;
            if let (Some(dst), Some(src)) = (
                shifted.get_mut(dst_start..dst_start + n_cols),
                raw_vals.get(src_start..src_start + n_cols),
            ) {
                dst.copy_from_slice(src);
            }
        }
        Ok((date_strs, col_names, shifted))
    }
}
