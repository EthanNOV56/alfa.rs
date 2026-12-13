//! `FactorCorrMatrix` PyO3 class and pairwise factor correlation helpers.

use std::collections::HashSet;
use std::sync::Arc;

use arrow::array::{Float64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyModule, PyString};

use alfars_core::time::TradingDate;
use alfars_lab::factors::corr::{FactorCorrMatrixReport, FactorCorrMethod, FactorCorrRequest};

use super::eval::resolve_postprocess_mask;
use crate::arrow_bridge::record_batch_to_polars;
use crate::conversions::{
    OptArg, lab_err, naive_date_to_temporal, normalize_naive_date, unwrap_eval_many_envelope,
};
use crate::factor::PyFactor;
use crate::lab::{PyLab, checked_lab};

fn is_py_mapping(obj: &Bound<'_, PyAny>) -> bool {
    if obj.cast::<PyDict>().is_ok() {
        return true;
    }
    if let Ok(py_abc) = PyModule::import(obj.py(), "collections.abc")
        && let Ok(mapping_cls) = py_abc.getattr("Mapping")
        && let Ok(ok) = obj.is_instance(&mapping_cls)
    {
        return ok;
    }
    false
}

/// Extract named `Factor` entries from `Mapping[str, Factor]` (auto-unwrapping
/// `eval_many`'s `{"factors": {...}, "failures": ...}` envelope) or
/// `Sequence[tuple[str, Factor]]`.
pub(super) fn extract_named_factors<'py>(
    factors: &Bound<'py, PyAny>,
    ctx: &str,
) -> PyResult<Vec<(String, PyRef<'py, PyFactor>)>> {
    let mut out: Vec<(String, PyRef<'py, PyFactor>)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    if is_py_mapping(factors) {
        // AF-139: Auto-unwrap eval_many() result envelope {"factors": {...}, "failures": ..., "failed": N},
        // raising ValueError immediately when failed > 0 instead of silently dropping failed factors.
        let target: Bound<'py, PyAny> =
            if let Some(unwrapped) = unwrap_eval_many_envelope(factors, ctx)? {
                unwrapped.into_any()
            } else {
                factors.clone()
            };

        let items = target.call_method0("items")?;
        for entry in items.try_iter()? {
            let (k, v): (Bound<'py, PyAny>, Bound<'py, PyAny>) = entry?.extract()?;
            let name = k
                .extract::<String>()
                .map_err(|_| PyTypeError::new_err(format!("{ctx}: factor names must be str")))?;
            let fac = v.extract::<PyRef<'py, PyFactor>>().map_err(|_| {
                PyTypeError::new_err(format!("{ctx}: value for {name:?} must be a Factor"))
            })?;
            if !seen.insert(name.clone()) {
                return Err(PyValueError::new_err(format!(
                    "{ctx}: duplicate factor name {name:?}"
                )));
            }
            out.push((name, fac));
        }
        return Ok(out);
    }

    if factors.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(format!(
            "{ctx}: factors must be a Mapping[str, Factor] or Sequence[tuple[str, Factor]], not str"
        )));
    }
    for entry in factors.try_iter()? {
        let pair = entry?;
        let (k, v): (Bound<'py, PyAny>, Bound<'py, PyAny>) = pair.extract().map_err(|_| {
            PyTypeError::new_err(format!(
                "{ctx}: sequence elements must be (name: str, factor: Factor) pairs"
            ))
        })?;
        let name = k
            .extract::<String>()
            .map_err(|_| PyTypeError::new_err(format!("{ctx}: factor names must be str")))?;
        let fac = v.extract::<PyRef<'py, PyFactor>>().map_err(|_| {
            PyTypeError::new_err(format!("{ctx}: value for {name:?} must be a Factor"))
        })?;
        if !seen.insert(name.clone()) {
            return Err(PyValueError::new_err(format!(
                "{ctx}: duplicate factor name {name:?}"
            )));
        }
        out.push((name, fac));
    }
    Ok(out)
}

/// Cross-sectional pairwise factor correlation matrix returned by `lab.factor.corr_matrix` (AF-074).
#[pyclass(name = "FactorCorrMatrix", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub(crate) struct PyFactorCorrMatrix {
    pub(crate) inner: FactorCorrMatrixReport,
}

#[pymethods]
impl PyFactorCorrMatrix {
    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let k = self.inner.names.len();
        let arr = Array2::from_shape_vec((k, k), self.inner.values.clone())
            .map_err(|e| PyRuntimeError::new_err(format!("corr_matrix values shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn valid_days<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let k = self.inner.names.len();
        let as_i64: Vec<i64> = self
            .inner
            .valid_days
            .iter()
            .map(|&n| i64::try_from(n).unwrap_or(i64::MAX))
            .collect();
        let arr = Array2::from_shape_vec((k, k), as_i64).map_err(|e| {
            PyRuntimeError::new_err(format!("corr_matrix valid_days shape error: {e}"))
        })?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn method(&self) -> &'static str {
        match self.inner.method {
            FactorCorrMethod::Spearman => "spearman",
            FactorCorrMethod::Pearson => "pearson",
        }
    }

    #[getter]
    fn max_abs_offdiag(&self) -> f64 {
        self.inner.max_abs_offdiag
    }

    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let k = self.inner.names.len();
        let mut fields: Vec<Field> = Vec::with_capacity(k + 1);
        let mut cols: Vec<Arc<dyn arrow::array::Array>> = Vec::with_capacity(k + 1);
        fields.push(Field::new("factor", DataType::Utf8, false));
        cols.push(Arc::new(StringArray::from(self.inner.names.clone())));
        for (j, name) in self.inner.names.iter().enumerate() {
            fields.push(Field::new(name, DataType::Float64, true));
            let col_vals: Vec<Option<f64>> = (0..k)
                .map(|i| {
                    self.inner
                        .values
                        .get(i * k + j)
                        .copied()
                        .filter(|v| v.is_finite())
                })
                .collect();
            cols.push(Arc::new(Float64Array::from(col_vals)));
        }
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), cols)
            .map_err(|e| PyRuntimeError::new_err(format!("FactorCorrMatrix Arrow error: {e}")))?;
        record_batch_to_polars(py, batch)
    }

    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let pd = PyModule::import(py, "pandas")?;
        let vals = self.values(py)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("index", self.inner.names.clone())?;
        kwargs.set_item("columns", self.inner.names.clone())?;
        pd.getattr("DataFrame")?.call((vals,), Some(&kwargs))
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let k = self.inner.names.len();
        let vals_rows = PyList::empty(py);
        let days_rows = PyList::empty(py);
        if k > 0 {
            for (vslice, dslice_raw) in self
                .inner
                .values
                .chunks(k)
                .zip(self.inner.valid_days.chunks(k))
            {
                let vrow = PyList::new(py, vslice)?;
                vals_rows.append(vrow)?;
                let dslice: Vec<i64> = dslice_raw
                    .iter()
                    .map(|&n| i64::try_from(n).unwrap_or(i64::MAX))
                    .collect();
                days_rows.append(PyList::new(py, dslice)?)?;
            }
        }
        let d = PyDict::new(py);
        d.set_item("names", self.inner.names.clone())?;
        d.set_item("values", vals_rows)?;
        d.set_item("valid_days", days_rows)?;
        d.set_item("method", self.method())?;
        d.set_item("max_abs_offdiag", self.inner.max_abs_offdiag)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorCorrMatrix(k={}, method={:?}, max_abs_offdiag={:.4})",
            self.inner.names.len(),
            self.method(),
            self.inner.max_abs_offdiag
        )
    }
}

pub(super) struct CorrMatrixArgs<'a> {
    pub(super) lab: &'a Py<PyLab>,
    pub(super) factors: &'a Bound<'a, PyAny>,
    pub(super) mask: OptArg<Option<Py<PyAny>>>,
    pub(super) method: &'a str,
    pub(super) window: Option<&'a Bound<'a, PyAny>>,
    pub(super) min_obs: usize,
    pub(super) min_days: usize,
    pub(super) cutoff: Option<&'a Bound<'a, PyAny>>,
    pub(super) max_threads: Option<usize>,
}

pub(super) fn corr_matrix_impl(
    py: Python<'_>,
    args: CorrMatrixArgs<'_>,
) -> PyResult<PyFactorCorrMatrix> {
    let CorrMatrixArgs {
        lab: lab_py,
        factors,
        mask,
        method,
        window,
        min_obs,
        min_days,
        cutoff,
        max_threads,
    } = args;
    let corr_method = match method {
        "spearman" => FactorCorrMethod::Spearman,
        "pearson" => FactorCorrMethod::Pearson,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown corr_matrix method {other:?} (expected 'spearman' or 'pearson')"
            )));
        }
    };
    let norm_window = if let Some(w) = window
        && !w.is_none()
    {
        let items: Vec<Bound<'_, PyAny>> = w.try_iter()?.collect::<PyResult<Vec<_>>>()?;
        let [start_obj, end_obj] = items.as_slice() else {
            return Err(PyValueError::new_err(
                "window must be a (start, end) 2-tuple",
            ));
        };
        let s_d = naive_date_to_temporal(normalize_naive_date(start_obj, "window[0]")?)?;
        let e_d = naive_date_to_temporal(normalize_naive_date(end_obj, "window[1]")?)?;
        let s = TradingDate::from_days(u64::from(s_d.days()));
        let e = TradingDate::from_days(u64::from(e_d.days()));
        Some((s, e))
    } else {
        None
    };
    let norm_cutoff = if let Some(c) = cutoff
        && !c.is_none()
    {
        let c_d = naive_date_to_temporal(normalize_naive_date(c, "cutoff")?)?;
        Some(TradingDate::from_days(u64::from(c_d.days())))
    } else {
        None
    };

    let named = extract_named_factors(factors, "corr_matrix")?;
    let lab_ref = lab_py.borrow(py);
    let eff_mask_py = lab_ref.resolve_mask_any(py, &mask)?;
    let mut lab = checked_lab(&lab_ref.inner)?;
    let eff_bytes = lab.budget_max_bytes().unwrap_or(8_589_934_592);
    let eff_threads = max_threads.or_else(|| lab.budget_max_threads());

    let extra_mask = if let Some((_, first_fac)) = named.first() {
        resolve_postprocess_mask(
            py,
            &mut lab,
            &first_fac.inner,
            eff_mask_py,
            eff_bytes,
            eff_threads,
        )?
    } else {
        None
    };

    let factor_refs: Vec<(String, &alfars_lab::FactorValueRecord)> = named
        .iter()
        .map(|(name, f)| (name.clone(), f.inner.as_ref()))
        .collect();
    let req = FactorCorrRequest {
        method: corr_method,
        window: norm_window,
        min_obs,
        min_days,
        cutoff: norm_cutoff,
    };
    let report = alfars_lab::factors::corr::compute_factor_corr_matrix(
        &lab,
        &factor_refs,
        extra_mask.as_ref(),
        &req,
        eff_threads,
    )
    .map_err(lab_err)?;
    Ok(PyFactorCorrMatrix { inner: report })
}
