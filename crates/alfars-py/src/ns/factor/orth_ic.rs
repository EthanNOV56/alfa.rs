//! `BatchOrthIcReport` PyO3 class and `lab.factor.orth_ic_batch` handler.

use std::sync::Arc;

use arrow::array::{Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use alfars_core::time::TradingDate;
use alfars_lab::{
    BatchOrthIcReport, BatchOrthIcRequest, BatchOrthIcRow, evaluate_batch_orthogonal_ic,
};

use super::corr::extract_named_factors;
use super::eval::resolve_postprocess_mask;
use crate::arrow_bridge::{record_batch_to_pandas, record_batch_to_polars};
use crate::conversions::{OptArg, lab_err, naive_date_to_temporal, normalize_naive_date};
use crate::lab::{PyLab, checked_lab};

/// Multi-factor, multi-horizon orthogonalized cross-sectional Rank IC report returned by
/// `lab.factor.orth_ic_batch(...)` with Newey-West HAC inference and BH-FDR q-values.
#[pyclass(name = "BatchOrthIcReport", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub(crate) struct PyBatchOrthIcReport {
    pub(crate) inner: BatchOrthIcReport,
}

fn orth_ic_row_to_py<'py>(py: Python<'py>, row: &BatchOrthIcRow) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("factor_name", row.factor_name.as_str())?;
    d.set_item("horizon", row.horizon)?;
    d.set_item("n_days", row.n_days)?;
    d.set_item("mean_ic", row.mean_ic)?;
    d.set_item("ic_std", row.ic_std)?;
    d.set_item("ic_ir", row.ic_ir)?;
    d.set_item("t_stat_hac", row.t_stat_hac)?;
    d.set_item("p_value_hac", row.p_value_hac)?;
    d.set_item("q_value_bh", row.q_value_bh)?;
    Ok(d)
}

impl PyBatchOrthIcReport {
    fn to_record_batch(&self) -> PyResult<RecordBatch> {
        let rows = &self.inner.rows;
        let schema = Arc::new(Schema::new(vec![
            Field::new("factor_name", DataType::Utf8, false),
            Field::new("horizon", DataType::Int64, false),
            Field::new("n_days", DataType::Int64, false),
            Field::new("mean_ic", DataType::Float64, true),
            Field::new("ic_std", DataType::Float64, true),
            Field::new("ic_ir", DataType::Float64, true),
            Field::new("t_stat_hac", DataType::Float64, true),
            Field::new("p_value_hac", DataType::Float64, true),
            Field::new("q_value_bh", DataType::Float64, true),
        ]));
        let f_names: Vec<&str> = rows.iter().map(|r| r.factor_name.as_str()).collect();
        let horizons: Vec<i64> = rows
            .iter()
            .map(|r| i64::try_from(r.horizon).unwrap_or(i64::MAX))
            .collect();
        let n_days: Vec<i64> = rows
            .iter()
            .map(|r| i64::try_from(r.n_days).unwrap_or(i64::MAX))
            .collect();
        let opt_f = |f: fn(&BatchOrthIcRow) -> f64| -> Float64Array {
            Float64Array::from(
                rows.iter()
                    .map(|r| {
                        let v = f(r);
                        v.is_finite().then_some(v)
                    })
                    .collect::<Vec<Option<f64>>>(),
            )
        };
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(f_names)),
                Arc::new(Int64Array::from(horizons)),
                Arc::new(Int64Array::from(n_days)),
                Arc::new(opt_f(|r| r.mean_ic)),
                Arc::new(opt_f(|r| r.ic_std)),
                Arc::new(opt_f(|r| r.ic_ir)),
                Arc::new(opt_f(|r| r.t_stat_hac)),
                Arc::new(opt_f(|r| r.p_value_hac)),
                Arc::new(opt_f(|r| r.q_value_bh)),
            ],
        )
        .map_err(|e| PyRuntimeError::new_err(format!("BatchOrthIcReport Arrow error: {e}")))
    }
}

#[pymethods]
impl PyBatchOrthIcReport {
    #[getter]
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for row in &self.inner.rows {
            out.append(orth_ic_row_to_py(py, row)?)?;
        }
        Ok(out)
    }

    #[getter]
    fn basis_names(&self) -> Vec<String> {
        self.inner.basis_names.clone()
    }

    #[getter]
    fn horizons(&self) -> Vec<usize> {
        self.inner.horizons.clone()
    }

    #[getter]
    fn n_factors(&self) -> usize {
        self.inner.n_factors
    }

    #[getter]
    fn elapsed_ms(&self) -> f64 {
        self.inner.elapsed_ms
    }

    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        record_batch_to_polars(py, self.to_record_batch()?)
    }

    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        record_batch_to_pandas(py, self.to_record_batch()?)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("rows", self.rows(py)?)?;
        d.set_item("basis_names", self.inner.basis_names.clone())?;
        d.set_item("horizons", self.inner.horizons.clone())?;
        d.set_item("n_factors", self.inner.n_factors)?;
        d.set_item("elapsed_ms", self.inner.elapsed_ms)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "BatchOrthIcReport(n_factors={}, horizons={:?}, basis={}, rows={})",
            self.inner.n_factors,
            self.inner.horizons,
            self.inner.basis_names.len(),
            self.inner.rows.len(),
        )
    }
}

pub(super) struct OrthIcBatchArgs<'a> {
    pub(super) lab: &'a Py<PyLab>,
    pub(super) factors: &'a Bound<'a, PyAny>,
    pub(super) basis: &'a Bound<'a, PyAny>,
    pub(super) mask: OptArg<Option<Py<PyAny>>>,
    pub(super) horizons: Vec<usize>,
    pub(super) window: Option<&'a Bound<'a, PyAny>>,
    pub(super) cutoff: Option<&'a Bound<'a, PyAny>>,
    pub(super) min_obs: usize,
    pub(super) min_days: usize,
    pub(super) hac_lags: Option<usize>,
    pub(super) include_intercept: bool,
    pub(super) orthogonalize_returns: bool,
    pub(super) price_field: String,
    pub(super) max_threads: Option<usize>,
}

pub(super) fn orth_ic_batch_impl(
    py: Python<'_>,
    args: OrthIcBatchArgs<'_>,
) -> PyResult<PyBatchOrthIcReport> {
    let OrthIcBatchArgs {
        lab: lab_py,
        factors,
        basis,
        mask,
        horizons,
        window,
        cutoff,
        min_obs,
        min_days,
        hac_lags,
        include_intercept,
        orthogonalize_returns,
        price_field,
        max_threads,
    } = args;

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
        Some((
            TradingDate::from_days(u64::from(s_d.days())),
            TradingDate::from_days(u64::from(e_d.days())),
        ))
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

    let named_factors = extract_named_factors(factors, "orth_ic_batch.factors")?;
    let named_basis = extract_named_factors(basis, "orth_ic_batch.basis")?;

    let lab_ref = lab_py.borrow(py);
    let eff_mask_py = lab_ref.resolve_mask_any(py, &mask)?;
    let mut lab = checked_lab(&lab_ref.inner)?;
    let eff_bytes = lab.budget_max_bytes().unwrap_or(8_589_934_592);
    let eff_threads = max_threads.or_else(|| lab.budget_max_threads());

    let extra_mask = if let Some((_, first_fac)) = named_factors.first() {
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

    let factor_refs: Vec<(String, &alfars_lab::FactorValueRecord)> = named_factors
        .iter()
        .map(|(n, f)| (n.clone(), f.inner.as_ref()))
        .collect();
    let basis_refs: Vec<(String, &alfars_lab::FactorValueRecord)> = named_basis
        .iter()
        .map(|(n, f)| (n.clone(), f.inner.as_ref()))
        .collect();

    let req = BatchOrthIcRequest {
        horizons,
        window: norm_window,
        cutoff: norm_cutoff,
        min_obs,
        min_days,
        hac_lags,
        include_intercept,
        orthogonalize_returns,
        price_field,
    };

    let report = evaluate_batch_orthogonal_ic(
        &mut lab,
        &factor_refs,
        &basis_refs,
        extra_mask.as_ref(),
        &req,
        eff_threads,
    )
    .map_err(lab_err)?;

    Ok(PyBatchOrthIcReport { inner: report })
}
