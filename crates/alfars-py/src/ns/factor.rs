//! Native Rust `FactorNS` (`lab.factor`): combines Expr DSL evaluation,
//! custom matrix/Polars construction, cross-sectional postprocessing, and all
//! warehouse/catalog/onboarding methods (formerly `FactorResearch`).

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use arrow::array::{Float64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyModule, PyString, PyTuple};

use alfars_core::time::{Timestamp, TradingDate};
use alfars_data::panel::dataspec::DataTable;
use alfars_lab::factors::corr::{FactorCorrMatrixReport, FactorCorrMethod, FactorCorrRequest};
use alfars_lab::factors::postprocess::{
    IndustrySpec, MissingIndustryPolicy, PostprocessConfig, PostprocessCovariate, PostprocessMask,
    RegressWeightSpec, SizeSpec, StandardizeSpec, WinsorizeSpec,
};
use alfars_lab::legacy::factor_warehouse::LegacyLabWarehouseExt;
use alfars_lab::{AlfarsLab, LabError};

use crate::arrow_bridge::{py_to_record_batch, record_batch_to_polars};
use crate::cluster_warehouse::PyFactorResearch;
use crate::conversions::{
    OptArg, expand_tilde, lab_err, naive_date_to_temporal, normalize_naive_date,
};
use crate::factor::PyFactor;
use crate::factor_warehouse::{PyFactorCandidate, PyFactorReservation};
use crate::lab::{PyLab, checked_lab};

pub(crate) use super::factor_ops::{eval_factor_inner, eval_factors_inner, factor_from_matrix_raw};

fn extract_expr_items(expressions: &Bound<'_, PyAny>) -> PyResult<Vec<(String, String)>> {
    let mut out = Vec::new();
    if let Ok(dict) = expressions.cast::<PyDict>() {
        for (k, v) in dict.iter() {
            out.push((k.extract::<String>()?, v.extract::<String>()?));
        }
    } else {
        for entry in expressions.try_iter()? {
            let pair = entry?;
            let (k, v): (String, String) = pair.extract()?;
            out.push((k, v));
        }
    }
    Ok(out)
}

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
fn extract_named_factors<'py>(
    factors: &Bound<'py, PyAny>,
    ctx: &str,
) -> PyResult<Vec<(String, PyRef<'py, PyFactor>)>> {
    let mut out: Vec<(String, PyRef<'py, PyFactor>)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    if is_py_mapping(factors) {
        // AF-139: Auto-unwrap eval_many() result envelope {"factors": {...}, "failures": ..., "failed": N},
        // raising ValueError immediately when failed > 0 instead of silently dropping failed factors.
        let target: Bound<'py, PyAny> =
            if let Some(unwrapped) = crate::conversions::unwrap_eval_many_envelope(factors, ctx)? {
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

fn parse_postprocess_config(
    py: Python<'_>,
    winsorize: OptArg<Option<Py<PyAny>>>,
    industry: Option<&str>,
    size: Option<&str>,
    weights: &str,
    missing_industry: &str,
    standardize: Option<&str>,
) -> PyResult<PostprocessConfig> {
    let winsorize_spec = match winsorize {
        OptArg::Unset => Some(WinsorizeSpec::Mad(5.0)),
        OptArg::Set(None) => None,
        OptArg::Set(Some(obj_py)) => {
            let obj = obj_py.bind(py);
            if let Ok(s) = obj.extract::<String>() {
                match s.as_str() {
                    "none" => None,
                    "mad" => Some(WinsorizeSpec::Mad(5.0)),
                    "sigma" => Some(WinsorizeSpec::Sigma(3.0)),
                    "quantile" => Some(WinsorizeSpec::Quantile(0.01, 0.99)),
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unknown winsorize method {other:?} (expected None, 'mad', 'sigma', or 'quantile')"
                        )));
                    }
                }
            } else if let Ok(tup) = obj.cast::<PyTuple>() {
                match tup.len() {
                    2 => {
                        let m: String = tup.get_item(0)?.str()?.to_string();
                        let p1: f64 = tup.get_item(1)?.extract()?;
                        match m.as_str() {
                            "mad" => Some(WinsorizeSpec::Mad(p1)),
                            "sigma" => Some(WinsorizeSpec::Sigma(p1)),
                            _ => {
                                return Err(PyValueError::new_err(format!(
                                    "2-tuple winsorize requires 'mad' or 'sigma' (got {}); use ('quantile', lo, hi) for quantile clipping",
                                    tup.repr()?
                                )));
                            }
                        }
                    }
                    3 => {
                        let m: String = tup.get_item(0)?.str()?.to_string();
                        let p1: f64 = tup.get_item(1)?.extract()?;
                        let p2: f64 = tup.get_item(2)?.extract()?;
                        if m != "quantile" {
                            return Err(PyValueError::new_err(format!(
                                "3-tuple winsorize is valid only for 'quantile' (got {}); use ('mad', k) or ('sigma', k)",
                                tup.repr()?
                            )));
                        }
                        Some(WinsorizeSpec::Quantile(p1, p2))
                    }
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "winsorize tuple must have length 2 or 3 (got {})",
                            tup.repr()?
                        )));
                    }
                }
            } else {
                let ty = obj
                    .get_type()
                    .name()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|_| "unknown".to_string());
                return Err(PyTypeError::new_err(format!(
                    "winsorize must be None, str, or tuple (got {ty})"
                )));
            }
        }
    };

    let ind_spec = match industry {
        None | Some("none") => None,
        Some("sw_l1") => Some(IndustrySpec::SwL1),
        Some("sw_l2") => Some(IndustrySpec::SwL2),
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "unknown industry {other:?} (expected None, 'sw_l1', or 'sw_l2')"
            )));
        }
    };
    let size_spec = match size {
        None | Some("none") => None,
        Some("log_circ_mv") => Some(SizeSpec::CircMv),
        Some("log_total_mv") => Some(SizeSpec::TotalMv),
        Some("log_circ_mv_nl") => Some(SizeSpec::CircMvNl),
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "unknown size {other:?} (expected None, 'log_circ_mv', 'log_total_mv', or 'log_circ_mv_nl')"
            )));
        }
    };
    let wt_spec = match weights {
        "ols" => RegressWeightSpec::Ols,
        "sqrt_mv" => RegressWeightSpec::SqrtMv,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown weights {other:?} (expected 'ols' or 'sqrt_mv')"
            )));
        }
    };
    let miss_spec = match missing_industry {
        "drop" => MissingIndustryPolicy::Drop,
        "other" => MissingIndustryPolicy::OtherBucket,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown missing_industry {other:?} (expected 'drop' or 'other')"
            )));
        }
    };
    let std_spec = match standardize {
        None | Some("none") => None,
        Some("zscore") => Some(StandardizeSpec::ZScore),
        Some("rank") => Some(StandardizeSpec::Rank),
        Some("rank_gauss") => Some(StandardizeSpec::RankGauss),
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "unknown standardize {other:?} (expected None, 'zscore', 'rank', or 'rank_gauss')"
            )));
        }
    };

    Ok(PostprocessConfig {
        winsorize: winsorize_spec,
        industry: ind_spec,
        size: size_spec,
        weights: wt_spec,
        missing_industry: miss_spec,
        standardize: std_spec,
    })
}

fn parse_research_cutoff(cutoff: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Timestamp>> {
    match cutoff {
        Some(c) if !c.is_none() => {
            let d = naive_date_to_temporal(normalize_naive_date(c, "cutoff")?)?;
            let micros = u64::from(d.days() + 1)
                .checked_mul(86_400_000_000)
                .ok_or_else(|| PyValueError::new_err("cutoff overflow"))?;
            Ok(Some(Timestamp::from_micros(micros)))
        }
        _ => Ok(None),
    }
}

fn resolve_postprocess_covariates(
    lab: &mut AlfarsLab,
    ref_factor: &alfars_lab::FactorValueRecord,
    neutralize: Option<&Bound<'_, PyAny>>,
    eff_bytes: u64,
    eff_threads: Option<usize>,
) -> PyResult<Vec<PostprocessCovariate>> {
    let mut extra_covariates: Vec<PostprocessCovariate> = Vec::new();
    if let Some(cov_seq) = neutralize
        && !cov_seq.is_none()
    {
        if cov_seq.is_instance_of::<PyString>() {
            return Err(PyTypeError::new_err(
                "neutralize must be a sequence of str or Factor, not a single str",
            ));
        }
        for item_res in cov_seq.try_iter()? {
            let item = item_res?;
            if let Ok(expr_str) = item.extract::<String>() {
                let lagged = alfars_lab::factors::postprocess::eval_lagged_plane_for_factor(
                    lab,
                    ref_factor,
                    &expr_str,
                    eff_bytes,
                    eff_threads,
                )
                .map_err(|error| match error {
                    LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
                    other => lab_err(other),
                })?;
                extra_covariates.push(PostprocessCovariate {
                    label: expr_str,
                    lagged_values: lagged,
                });
            } else if let Ok(cov_factor) = item.extract::<PyRef<'_, PyFactor>>() {
                let lagged = alfars_lab::factors::postprocess::extract_factor_plane_for_target(
                    ref_factor,
                    &cov_factor.inner,
                    "neutralize covariate",
                )
                .map_err(lab_err)?;
                extra_covariates.push(PostprocessCovariate {
                    label: cov_factor.inner.expression().to_string(),
                    lagged_values: lagged,
                });
            } else {
                return Err(PyTypeError::new_err(
                    "neutralize items must be str (field/Expr DSL) or Factor",
                ));
            }
        }
    }
    Ok(extra_covariates)
}

fn resolve_postprocess_mask(
    py: Python<'_>,
    lab: &mut AlfarsLab,
    ref_factor: &alfars_lab::FactorValueRecord,
    eff_mask_py: Option<Py<PyAny>>,
    eff_bytes: u64,
    eff_threads: Option<usize>,
) -> PyResult<Option<PostprocessMask>> {
    let Some(mask_obj_py) = eff_mask_py else {
        return Ok(None);
    };
    let mask_obj = mask_obj_py.bind(py);
    if let Ok(mask_str) = mask_obj.extract::<String>() {
        let lagged = alfars_lab::factors::postprocess::eval_lagged_plane_for_factor(
            lab,
            ref_factor,
            &mask_str,
            eff_bytes,
            eff_threads,
        )
        .map_err(|error| match error {
            LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
            other => lab_err(other),
        })?;
        let active = lagged
            .into_iter()
            .map(|v| v.is_finite() && v != 0.0)
            .collect();
        Ok(Some(PostprocessMask {
            label: mask_str,
            lagged_active: active,
        }))
    } else if let Ok(mask_factor) = mask_obj.extract::<PyRef<'_, PyFactor>>() {
        let lagged = alfars_lab::factors::postprocess::extract_factor_plane_for_target(
            ref_factor,
            &mask_factor.inner,
            "mask",
        )
        .map_err(lab_err)?;
        let active = lagged
            .into_iter()
            .map(|v| v.is_finite() && v != 0.0)
            .collect();
        Ok(Some(PostprocessMask {
            label: mask_factor.inner.expression().to_string(),
            lagged_active: active,
        }))
    } else {
        Err(PyTypeError::new_err(
            "mask must be None, str (field/Expr DSL/universe name), or Factor",
        ))
    }
}

/// Cross-sectional pairwise factor correlation matrix returned by `lab.factor.corr_matrix` (AF-074).
#[pyclass(name = "FactorCorrMatrix", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub struct PyFactorCorrMatrix {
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

/// `lab.factor` namespace: Expr DSL evaluation, custom matrices, cross-sectional
/// post-processing, and warehouse/catalog/onboarding verbs.
#[pyclass(name = "FactorNS")]
pub struct PyFactorNS {
    pub(crate) lab: Py<PyLab>,
}

impl PyFactorNS {
    fn research(&self, py: Python<'_>) -> PyFactorResearch {
        PyFactorResearch {
            lab: Arc::clone(&self.lab.borrow(py).inner),
        }
    }
}

#[pymethods]
impl PyFactorNS {
    #[pyo3(signature = (
        expression,
        *,
        direction="long",
        universe=None,
        mask=OptArg::Unset,
        market="CN",
        max_bytes=None,
        max_threads=None,
        cache_dir=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn eval(
        &self,
        py: Python<'_>,
        expression: String,
        direction: &str,
        universe: Option<String>,
        mask: OptArg<Option<Py<PyAny>>>,
        market: &str,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
        cache_dir: Option<PathBuf>,
    ) -> PyResult<PyFactor> {
        let lab_ref = self.lab.borrow(py);
        // AF-104: When explicit `universe=` is supplied and `mask` is omitted, do not implicitly
        // overlay `lab.default_mask`; explicit `mask=` or omitted `universe` still applies normally.
        let eff_mask = if universe.is_some() && matches!(mask, OptArg::Unset) {
            None
        } else {
            lab_ref.resolve_mask_str(py, &mask)?
        };
        eval_factor_inner(
            &lab_ref,
            expression,
            direction,
            universe,
            eff_mask,
            market,
            max_bytes,
            max_threads,
            cache_dir.map(expand_tilde),
        )
    }

    #[pyo3(signature = (
        expression,
        *,
        direction="long",
        universe=None,
        mask=OptArg::Unset,
        market="CN",
        max_bytes=None,
        max_threads=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn eval_raw(
        &self,
        py: Python<'_>,
        expression: String,
        direction: &str,
        universe: Option<String>,
        mask: OptArg<Option<Py<PyAny>>>,
        market: &str,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        alfars_lab::factors::matrix::reject_label_only_ops(&expression).map_err(lab_err)?;
        let lab_ref = self.lab.borrow(py);
        let eff_mask = if universe.is_some() && matches!(mask, OptArg::Unset) {
            None
        } else {
            lab_ref.resolve_mask_str(py, &mask)?
        };
        let mut lab = checked_lab(&lab_ref.inner)?;
        let eff_bytes = max_bytes
            .or_else(|| lab.budget_max_bytes())
            .unwrap_or(8_589_934_592);
        let eff_threads = max_threads.or_else(|| lab.budget_max_threads());
        let raw = alfars_lab::factors::matrix::eval_raw_factor_matrix(
            &mut lab,
            &expression,
            direction,
            universe.as_deref(),
            eff_mask.as_deref(),
            market,
            eff_bytes,
            eff_threads,
        )
        .map_err(|error| match error {
            LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
            other => lab_err(other),
        })?;
        let n_dates = raw.dates.len();
        let n_codes = raw.codes.len();
        let date_strs: Vec<String> = raw
            .dates
            .iter()
            .map(crate::conversions::fmt_trading_day)
            .collect();
        // AF-057: canonicalize column order to deterministic lexicographical symbol order
        let mut order: Vec<usize> = (0..n_codes).collect();
        order.sort_by(|&a, &b| raw.codes.get(a).cmp(&raw.codes.get(b)));
        let sorted_codes: Vec<String> = order
            .iter()
            .filter_map(|&i| raw.codes.get(i).cloned())
            .collect();
        let mut sorted_vals = vec![f64::NAN; n_dates * n_codes];
        if n_codes > 0 {
            for (dst_row, src_row) in sorted_vals
                .chunks_mut(n_codes)
                .zip(raw.values.chunks(n_codes))
            {
                for (dst, &old_c) in dst_row.iter_mut().zip(order.iter()) {
                    if let Some(&v) = src_row.get(old_c) {
                        *dst = v;
                    }
                }
            }
        }
        let matrix = Array2::from_shape_vec((n_dates, n_codes), sorted_vals)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let dict = PyDict::new(py);
        dict.set_item("dates", date_strs)?;
        dict.set_item("codes", sorted_codes)?;
        dict.set_item("values", matrix.into_pyarray(py))?;
        dict.set_item("lag_sessions", 0u8)?;
        dict.set_item("expression", raw.expression)?;
        dict.set_item("direction", raw.direction)?;
        Ok(dict.into_any().unbind())
    }

    #[pyo3(signature = (
        expressions,
        *,
        direction="long",
        universe=None,
        mask=OptArg::Unset,
        market="CN",
        on_result=None,
        batch_size=None,
        max_bytes=None,
        max_threads=None,
        cache_dir=None,
        strict=false,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn eval_many(
        &self,
        py: Python<'_>,
        expressions: &Bound<'_, PyAny>,
        direction: &str,
        universe: Option<String>,
        mask: OptArg<Option<Py<PyAny>>>,
        market: &str,
        on_result: Option<Py<PyAny>>,
        batch_size: Option<usize>,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
        cache_dir: Option<PathBuf>,
        strict: bool,
    ) -> PyResult<Py<PyAny>> {
        let items = extract_expr_items(expressions)?;
        let (eff_mask, inner_arc) = {
            let lab_ref = self.lab.borrow(py);
            let m = if universe.is_some() && matches!(mask, OptArg::Unset) {
                None
            } else {
                lab_ref.resolve_mask_str(py, &mask)?
            };
            (m, Arc::clone(&lab_ref.inner))
        };
        eval_factors_inner(
            py,
            inner_arc,
            items,
            direction,
            universe,
            eff_mask,
            market,
            on_result,
            batch_size,
            max_bytes,
            max_threads,
            cache_dir.map(expand_tilde),
            strict,
        )
    }

    #[pyo3(signature = (
        expressions,
        *,
        direction="long",
        universe=None,
        mask=OptArg::Unset,
        market="CN",
        max_bytes=None,
        max_threads=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn eval_many_raw(
        &self,
        py: Python<'_>,
        expressions: &Bound<'_, PyAny>,
        direction: &str,
        universe: Option<String>,
        mask: OptArg<Option<Py<PyAny>>>,
        market: &str,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let items = extract_expr_items(expressions)?;
        for (_, expr) in &items {
            alfars_lab::factors::matrix::reject_label_only_ops(expr).map_err(lab_err)?;
        }
        let (eff_mask, inner_arc) = {
            let lab_ref = self.lab.borrow(py);
            let m = if universe.is_some() && matches!(mask, OptArg::Unset) {
                None
            } else {
                lab_ref.resolve_mask_str(py, &mask)?
            };
            (m, Arc::clone(&lab_ref.inner))
        };
        let raw = py.detach(move || {
            let mut lab = checked_lab(&inner_arc)?;
            let eff_bytes = max_bytes
                .or_else(|| lab.budget_max_bytes())
                .unwrap_or(8_589_934_592);
            let eff_threads = max_threads.or_else(|| lab.budget_max_threads());
            alfars_lab::factors::matrix::eval_raw_factor_matrix_many(
                &mut lab,
                &items,
                direction,
                universe.as_deref(),
                eff_mask.as_deref(),
                market,
                eff_bytes,
                eff_threads,
            )
            .map_err(|error| match error {
                LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
                other => lab_err(other),
            })
        })?;
        let n_dates = raw.dates.len();
        let n_codes = raw.codes.len();
        let date_strs: Vec<String> = raw
            .dates
            .iter()
            .map(crate::conversions::fmt_trading_day)
            .collect();
        // AF-057: canonicalize column order to deterministic lexicographical symbol order
        let mut order: Vec<usize> = (0..n_codes).collect();
        order.sort_by(|&a, &b| raw.codes.get(a).cmp(&raw.codes.get(b)));
        let sorted_codes: Vec<String> = order
            .iter()
            .filter_map(|&i| raw.codes.get(i).cloned())
            .collect();
        let values_dict = PyDict::new(py);
        let succeeded = raw.values.len();
        for (key, vals) in raw.values {
            let mut sorted_vals = vec![f64::NAN; n_dates * n_codes];
            if n_codes > 0 {
                for (dst_row, src_row) in sorted_vals.chunks_mut(n_codes).zip(vals.chunks(n_codes))
                {
                    for (dst, &old_c) in dst_row.iter_mut().zip(order.iter()) {
                        if let Some(&v) = src_row.get(old_c) {
                            *dst = v;
                        }
                    }
                }
            }
            let matrix = Array2::from_shape_vec((n_dates, n_codes), sorted_vals)
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            values_dict.set_item(key, matrix.into_pyarray(py))?;
        }
        let failures_dict = PyDict::new(py);
        let failed = raw.failures.len();
        for (key, msg) in raw.failures {
            failures_dict.set_item(key, msg)?;
        }
        let out = PyDict::new(py);
        out.set_item("dates", date_strs)?;
        out.set_item("codes", sorted_codes)?;
        out.set_item("values", values_dict)?;
        out.set_item("failures", failures_dict)?;
        out.set_item("succeeded", succeeded)?;
        out.set_item("failed", failed)?;
        out.set_item("lag_sessions", 0u8)?;
        Ok(out.into_any().unbind())
    }

    #[pyo3(signature = (dates, codes, values, *, name="custom", direction="long", already_lagged=false, market="CN"))]
    #[allow(
        clippy::too_many_arguments,
        clippy::wrong_self_convention,
        reason = "PyO3 namespace method `from_*` takes `&self` (namespace handle) and public keyword args"
    )]
    fn from_matrix(
        &self,
        py: Python<'_>,
        dates: &Bound<'_, PyAny>,
        codes: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
        name: &str,
        direction: &str,
        already_lagged: bool,
        market: &str,
    ) -> PyResult<PyFactor> {
        let mut date_strs = Vec::new();
        for d in dates.try_iter()? {
            date_strs.push(
                normalize_naive_date(&d?, "dates")?
                    .format("%Y-%m-%d")
                    .to_string(),
            );
        }
        let mut code_strs = Vec::new();
        for c in codes.try_iter()? {
            code_strs.push(c?.str()?.to_string());
        }
        let (n_dates, n_codes, flat_vals) =
            if let Ok(arr) = values.extract::<PyReadonlyArray2<f64>>() {
                let view = arr.as_array();
                let (nr, nc) = view.dim();
                let vals = if let Some(s) = view.as_slice() {
                    s.to_vec()
                } else {
                    view.iter().copied().collect()
                };
                (nr, nc, vals)
            } else {
                let np = PyModule::import(py, "numpy")?;
                let kwargs = PyDict::new(py);
                kwargs.set_item("dtype", np.getattr("float64")?)?;
                let arr_any = np.call_method("ascontiguousarray", (values,), Some(&kwargs))?;
                let ndim: usize = arr_any.getattr("ndim")?.extract()?;
                if ndim != 2 {
                    let shape = arr_any.getattr("shape")?.str()?;
                    return Err(PyValueError::new_err(format!(
                        "values must be a 2D array (got shape {shape})"
                    )));
                }
                let arr = arr_any.extract::<PyReadonlyArray2<f64>>()?;
                let view = arr.as_array();
                let (nr, nc) = view.dim();
                (nr, nc, view.iter().copied().collect())
            };
        let lab_ref = self.lab.borrow(py);
        factor_from_matrix_raw(
            &lab_ref,
            date_strs,
            code_strs,
            flat_vals,
            n_dates,
            n_codes,
            name,
            direction,
            already_lagged,
            market,
        )
    }

    #[pyo3(signature = (
        df,
        *,
        value_col,
        date_col="trade_date",
        code_col="ts_code",
        name=None,
        direction="long",
        already_lagged=false,
        market="CN",
    ))]
    #[allow(
        clippy::too_many_arguments,
        clippy::wrong_self_convention,
        reason = "PyO3 namespace method `from_*` takes `&self` (namespace handle) and public keyword args"
    )]
    fn from_polars(
        &self,
        py: Python<'_>,
        df: &Bound<'_, PyAny>,
        value_col: &str,
        date_col: &str,
        code_col: &str,
        name: Option<&str>,
        direction: &str,
        already_lagged: bool,
        market: &str,
    ) -> PyResult<PyFactor> {
        let pl = PyModule::import(py, "polars")?;
        let df_cls = pl.getattr("DataFrame")?;
        if !df.is_instance(&df_cls)? {
            let ty = df
                .get_type()
                .name()
                .map(|s| s.to_string())
                .unwrap_or_else(|_| "unknown".to_string());
            return Err(PyTypeError::new_err(format!(
                "from_polars expects a polars.DataFrame (got {ty})"
            )));
        }
        let sub = df.call_method1("select", (vec![date_col, code_col, value_col],))?;
        let batch = py_to_record_batch(py, &sub)?;
        let tbl = DataTable::from_record_batch(&batch)
            .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
        let d_col = tbl
            .column(date_col)
            .ok_or_else(|| PyValueError::new_err(format!("missing date column {date_col:?}")))?;
        let c_col = tbl
            .column(code_col)
            .ok_or_else(|| PyValueError::new_err(format!("missing code column {code_col:?}")))?;
        let v_col = tbl
            .column(value_col)
            .ok_or_else(|| PyValueError::new_err(format!("missing value column {value_col:?}")))?;

        let (days, d_valid) = d_col.to_date32();
        let code_arr = c_col.to_str_array();
        let (vals, v_valid) = v_col.to_f64_with_valid();
        let n_rows = tbl.num_rows();

        use arrow::array::Array;
        let mut unique_days: Vec<i32> = Vec::new();
        let mut unique_codes: Vec<String> = Vec::new();
        for (i, (&dv, &day)) in d_valid.iter().zip(days.iter()).enumerate().take(n_rows) {
            if dv == 0 {
                return Err(PyValueError::new_err(format!(
                    "{date_col}: null date at row {i}"
                )));
            }
            if code_arr.is_null(i) {
                return Err(PyValueError::new_err(format!(
                    "{code_col}: null code at row {i}"
                )));
            }
            unique_days.push(day);
            unique_codes.push(code_arr.value(i).to_string());
        }
        unique_days.sort_unstable();
        unique_days.dedup();
        unique_codes.sort();
        unique_codes.dedup();

        let n_dates = unique_days.len();
        let n_codes = unique_codes.len();
        let day_map: std::collections::HashMap<i32, usize> = unique_days
            .iter()
            .enumerate()
            .map(|(i, &d)| (d, i))
            .collect();
        let code_map: std::collections::HashMap<&str, usize> = unique_codes
            .iter()
            .enumerate()
            .map(|(j, c)| (c.as_str(), j))
            .collect();
        let mut mat = vec![f64::NAN; n_dates * n_codes];
        for (i, ((&vv, &day), &val)) in v_valid
            .iter()
            .zip(days.iter())
            .zip(vals.iter())
            .enumerate()
            .take(n_rows)
        {
            if vv != 0
                && let Some(&r) = day_map.get(&day)
                && let Some(&c) = code_map.get(code_arr.value(i))
                && let Some(slot) = mat.get_mut(r * n_codes + c)
            {
                *slot = val;
            }
        }
        let epoch = chrono::DateTime::UNIX_EPOCH.date_naive();
        let date_strs: Vec<String> = unique_days
            .iter()
            .map(|&d| {
                (epoch + chrono::Duration::days(i64::from(d)))
                    .format("%Y-%m-%d")
                    .to_string()
            })
            .collect();
        let lab_ref = self.lab.borrow(py);
        factor_from_matrix_raw(
            &lab_ref,
            date_strs,
            unique_codes,
            mat,
            n_dates,
            n_codes,
            name.unwrap_or(value_col),
            direction,
            already_lagged,
            market,
        )
    }

    #[pyo3(signature = (
        factor,
        *,
        winsorize=OptArg::Unset,
        industry=Some("sw_l1"),
        size=Some("log_circ_mv"),
        neutralize=None,
        mask=OptArg::Unset,
        weights="ols",
        missing_industry="drop",
        standardize=Some("zscore"),
        cutoff=None,
        max_bytes=None,
        max_threads=None,
        cache_dir=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn postprocess(
        &self,
        py: Python<'_>,
        factor: &PyFactor,
        winsorize: OptArg<Option<Py<PyAny>>>,
        industry: Option<&str>,
        size: Option<&str>,
        neutralize: Option<&Bound<'_, PyAny>>,
        mask: OptArg<Option<Py<PyAny>>>,
        weights: &str,
        missing_industry: &str,
        standardize: Option<&str>,
        cutoff: Option<&Bound<'_, PyAny>>,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
        cache_dir: Option<PathBuf>,
    ) -> PyResult<PyFactor> {
        let cfg = parse_postprocess_config(
            py,
            winsorize,
            industry,
            size,
            weights,
            missing_industry,
            standardize,
        )?;
        let research_cutoff = parse_research_cutoff(cutoff)?;

        let lab_ref = self.lab.borrow(py);
        let eff_mask_py = lab_ref.resolve_mask_any(py, &mask)?;
        let mut lab = checked_lab(&lab_ref.inner)?;
        let eff_bytes = max_bytes
            .or_else(|| lab.budget_max_bytes())
            .unwrap_or(8_589_934_592);
        let eff_threads = max_threads.or_else(|| lab.budget_max_threads());

        let extra_covariates = resolve_postprocess_covariates(
            &mut lab,
            &factor.inner,
            neutralize,
            eff_bytes,
            eff_threads,
        )?;
        let extra_mask = resolve_postprocess_mask(
            py,
            &mut lab,
            &factor.inner,
            eff_mask_py,
            eff_bytes,
            eff_threads,
        )?;

        let expanded_cache = cache_dir.map(expand_tilde);
        let out = alfars_lab::factors::postprocess::postprocess_factor_with_extras(
            &mut lab,
            &factor.inner,
            &cfg,
            &extra_covariates,
            extra_mask.as_ref(),
            research_cutoff,
            eff_bytes,
            eff_threads,
            expanded_cache.as_deref(),
        )
        .map_err(|error| match error {
            LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
            other => lab_err(other),
        })?;
        let symbols = factor.symbols.clone().or_else(|| {
            alfars_lab::execution::t2_weights::resolve_symbols(&lab, out.instruments()).ok()
        });
        Ok(PyFactor {
            inner: out,
            symbols,
        })
    }

    #[pyo3(signature = (
        factors,
        *,
        winsorize=OptArg::Unset,
        industry=Some("sw_l1"),
        size=Some("log_circ_mv"),
        neutralize=None,
        mask=OptArg::Unset,
        weights="ols",
        missing_industry="drop",
        standardize=Some("zscore"),
        cutoff=None,
        max_bytes=None,
        max_threads=None,
        cache_dir=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn postprocess_many<'py>(
        &self,
        py: Python<'py>,
        factors: &Bound<'py, PyAny>,
        winsorize: OptArg<Option<Py<PyAny>>>,
        industry: Option<&str>,
        size: Option<&str>,
        neutralize: Option<&Bound<'py, PyAny>>,
        mask: OptArg<Option<Py<PyAny>>>,
        weights: &str,
        missing_industry: &str,
        standardize: Option<&str>,
        cutoff: Option<&Bound<'py, PyAny>>,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
        cache_dir: Option<PathBuf>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cfg = parse_postprocess_config(
            py,
            winsorize,
            industry,
            size,
            weights,
            missing_industry,
            standardize,
        )?;
        let research_cutoff = parse_research_cutoff(cutoff)?;
        let named = extract_named_factors(factors, "postprocess_many")?;

        let lab_ref = self.lab.borrow(py);
        let eff_mask_py = lab_ref.resolve_mask_any(py, &mask)?;
        let mut lab = checked_lab(&lab_ref.inner)?;
        let Some((_, first_fac)) = named.first() else {
            cfg.validate().map_err(lab_err)?;
            return Ok(PyDict::new(py));
        };

        let eff_bytes = max_bytes
            .or_else(|| lab.budget_max_bytes())
            .unwrap_or(8_589_934_592);
        let eff_threads = max_threads.or_else(|| lab.budget_max_threads());

        let ref_factor = &first_fac.inner;
        let extra_covariates = resolve_postprocess_covariates(
            &mut lab,
            ref_factor,
            neutralize,
            eff_bytes,
            eff_threads,
        )?;
        let extra_mask = resolve_postprocess_mask(
            py,
            &mut lab,
            ref_factor,
            eff_mask_py,
            eff_bytes,
            eff_threads,
        )?;

        let factor_refs: Vec<(String, &alfars_lab::FactorValueRecord)> = named
            .iter()
            .map(|(name, f)| (name.clone(), &f.inner))
            .collect();
        let expanded_cache = cache_dir.map(expand_tilde);
        let results = alfars_lab::factors::postprocess::postprocess_factors_many_with_extras(
            &mut lab,
            &factor_refs,
            &cfg,
            &extra_covariates,
            extra_mask.as_ref(),
            research_cutoff,
            eff_bytes,
            eff_threads,
            expanded_cache.as_deref(),
        )
        .map_err(|error| match error {
            LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
            other => lab_err(other),
        })?;

        let out_dict = PyDict::new(py);
        for ((name, rec), (_, orig)) in results.into_iter().zip(named.iter()) {
            let symbols = orig.symbols.clone().or_else(|| {
                alfars_lab::execution::t2_weights::resolve_symbols(&lab, rec.instruments()).ok()
            });
            out_dict.set_item(
                name,
                PyFactor {
                    inner: rec,
                    symbols,
                }
                .into_pyobject(py)?,
            )?;
        }
        Ok(out_dict)
    }

    #[pyo3(signature = (
        factors,
        *,
        mask=OptArg::Unset,
        method="spearman",
        window=None,
        min_obs=10,
        min_days=1,
        cutoff=None,
        max_threads=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn corr_matrix(
        &self,
        py: Python<'_>,
        factors: &Bound<'_, PyAny>,
        mask: OptArg<Option<Py<PyAny>>>,
        method: &str,
        window: Option<&Bound<'_, PyAny>>,
        min_obs: usize,
        min_days: usize,
        cutoff: Option<&Bound<'_, PyAny>>,
        max_threads: Option<usize>,
    ) -> PyResult<PyFactorCorrMatrix> {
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
        let lab_ref = self.lab.borrow(py);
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
            .map(|(name, f)| (name.clone(), &f.inner))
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

    // -----------------------------------------------------------------------
    // Warehouse / catalog / onboarding verbs (forwarded to PyFactorResearch)
    // -----------------------------------------------------------------------

    #[pyo3(signature = (*, readiness=None))]
    fn catalog(&self, py: Python<'_>, readiness: Option<&str>) -> PyResult<Py<PyAny>> {
        self.research(py).catalog(py, readiness)
    }

    fn definition(&self, py: Python<'_>, id: &str) -> PyResult<Py<PyAny>> {
        self.research(py).definition(py, id)
    }

    #[pyo3(signature = (id, *, universe, direction))]
    fn candidate(
        &self,
        py: Python<'_>,
        id: &str,
        universe: &str,
        direction: &str,
    ) -> PyResult<PyFactorCandidate> {
        self.research(py).candidate(id, universe, direction)
    }

    #[pyo3(signature = (ids=None, *, chunk_size=1, max_allocation_bytes=4_294_967_296, evaluation="daily_library", share_exchange_catalog=None))]
    fn plan_onboarding(
        &self,
        py: Python<'_>,
        ids: Option<Vec<String>>,
        chunk_size: usize,
        max_allocation_bytes: u64,
        evaluation: &str,
        share_exchange_catalog: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        self.research(py).plan_onboarding(
            py,
            ids,
            chunk_size,
            max_allocation_bytes,
            evaluation,
            share_exchange_catalog,
        )
    }

    #[pyo3(signature = (plan_id, *, chunk_size, max_allocation_bytes))]
    fn revise_onboarding_resources(
        &self,
        py: Python<'_>,
        plan_id: &str,
        chunk_size: usize,
        max_allocation_bytes: u64,
    ) -> PyResult<Py<PyAny>> {
        self.research(py)
            .revise_onboarding_resources(py, plan_id, chunk_size, max_allocation_bytes)
    }

    fn repair_onboarding_declaration(&self, py: Python<'_>, plan_id: &str) -> PyResult<Py<PyAny>> {
        self.research(py).repair_onboarding_declaration(py, plan_id)
    }

    fn repair_onboarding_execution(&self, py: Python<'_>, plan_id: &str) -> PyResult<Py<PyAny>> {
        self.research(py).repair_onboarding_execution(py, plan_id)
    }

    fn onboard(&self, py: Python<'_>, plan_id: &str) -> PyResult<Py<PyAny>> {
        self.research(py).onboard(py, plan_id)
    }

    fn onboarding_status(&self, py: Python<'_>, plan_id: &str) -> PyResult<Py<PyAny>> {
        self.research(py).onboarding_status(py, plan_id)
    }

    /// Return the active factor warehouse profile / configuration.
    ///
    /// Returns :class:`FactorResearchProfile` when a legacy research-store warehouse is bound,
    /// or :class:`FactorWarehouseConfig` when configured via ``lab.configure_factor_warehouse(...)``.
    fn profile(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let lab_ref = self.lab.borrow(py);
        let (has_legacy, decl_cfg) = {
            let lab = checked_lab(&lab_ref.inner)?;
            (
                lab.has_legacy_factor_warehouse(),
                lab.declarative_factor_warehouse()
                    .map(|wh| wh.config().clone()),
            )
        };
        drop(lab_ref);
        if has_legacy {
            return Ok(self
                .research(py)
                .profile()?
                .into_pyobject(py)?
                .into_any()
                .unbind());
        }
        if let Some(cfg) = decl_cfg {
            return Ok(
                crate::declarative_warehouse::PyFactorWarehouseConfig { inner: cfg }
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
            );
        }
        Err(PyRuntimeError::new_err(
            crate::declarative_warehouse::UNBOUND_WAREHOUSE_MSG,
        ))
    }

    /// Reserve a factor candidate with canonical AST synonym deduplication.
    ///
    /// Accepts :class:`FactorCandidate` (or a candidate dict when declarative warehouse is bound).
    fn reserve(
        &self,
        py: Python<'_>,
        candidate: &Bound<'_, PyAny>,
    ) -> PyResult<PyFactorReservation> {
        let lab_ref = self.lab.borrow(py);
        let (has_legacy, has_decl) = {
            let lab = checked_lab(&lab_ref.inner)?;
            (
                lab.has_legacy_factor_warehouse(),
                lab.declarative_factor_warehouse().is_some(),
            )
        };
        if has_legacy {
            drop(lab_ref);
            let py_cand: PyFactorCandidate = candidate.extract()?;
            return self.research(py).reserve(py_cand);
        }
        if !has_decl {
            return Err(PyRuntimeError::new_err(
                crate::declarative_warehouse::UNBOUND_WAREHOUSE_MSG,
            ));
        }
        let mut input = crate::declarative_warehouse::extract_declarative_candidate(candidate)?;
        if input.universe.is_none()
            && let Some(dm) = lab_ref.default_mask_str(py)
        {
            input.universe = Some(dm);
        }
        let lab = checked_lab(&lab_ref.inner)?;
        let wh = lab.declarative_factor_warehouse().ok_or_else(|| {
            PyRuntimeError::new_err(crate::declarative_warehouse::UNBOUND_WAREHOUSE_MSG)
        })?;
        let res = wh
            .reserve(&input)
            .map_err(crate::declarative_warehouse::map_warehouse_err)?;
        let candidate_id =
            alfars_contracts::domain_ids::expr::FactorCandidateId::parse(res.candidate_id)
                .map_err(|e| PyRuntimeError::new_err(format!("candidate_id error: {e:?}")))?;
        let definition_id =
            alfars_contracts::domain_ids::expr::FactorDefinitionId::parse(res.definition_id)
                .map_err(|e| PyRuntimeError::new_err(format!("definition_id error: {e:?}")))?;
        let release_id = alfars_contracts::domain_ids::expr::FactorReleaseId::parse(res.release_id)
            .map_err(|e| PyRuntimeError::new_err(format!("release_id error: {e:?}")))?;
        Ok(PyFactorReservation {
            inner: alfars_expr::legacy::registry::FactorReservation {
                candidate_id,
                definition_id,
                release_id,
                local_factor_id: alfars_contracts::domain_ids::expr::FactorId::new(res.factor_id),
                existing_definition_alias: res.existing_definition_alias,
            },
        })
    }

    /// Evaluate and admit a batch of factor candidates under Train-only PIT & FDR governance.
    ///
    /// When a declarative warehouse is bound via ``lab.configure_factor_warehouse(...)``,
    /// enforces tiered ``role='alpha'`` vs ``role='context'`` admission gates, shares ``M_cum``
    /// with ``TrialLedger``, persists falsified graveyard records, and returns
    /// :class:`DeclarativeFactorBatchReport` (with ``.to_polars()`` / ``.summary_table()``).
    #[pyo3(signature = (
        candidates,
        *,
        fdr_alpha=None,
        reason=None,
        window=None,
        train_end=None,
        groups=None,
        ic_horizon=None,
        execution=None,
        mask=None,
        actor=None,
        family=None
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn test_batch(
        &self,
        py: Python<'_>,
        candidates: &Bound<'_, PyAny>,
        fdr_alpha: Option<f64>,
        reason: Option<String>,
        window: Option<&Bound<'_, PyAny>>,
        train_end: Option<&Bound<'_, PyAny>>,
        groups: Option<usize>,
        ic_horizon: Option<usize>,
        execution: Option<String>,
        mask: Option<String>,
        actor: Option<String>,
        family: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let lab_ref = self.lab.borrow(py);
        let (has_legacy, has_decl) = {
            let lab = checked_lab(&lab_ref.inner)?;
            (
                lab.has_legacy_factor_warehouse(),
                lab.declarative_factor_warehouse().is_some(),
            )
        };
        if has_legacy {
            drop(lab_ref);
            if window.is_some_and(|v| !v.is_none())
                || train_end.is_some_and(|v| !v.is_none())
                || groups.is_some()
                || ic_horizon.is_some()
                || execution.is_some()
                || mask.is_some()
                || actor.is_some()
                || family.is_some()
            {
                return Err(PyValueError::new_err(
                    "window, train_end, groups, ic_horizon, execution, mask, actor, and family \
                     require declarative FactorWarehouse via lab.configure_factor_warehouse(...)",
                ));
            }
            let py_cands: Vec<PyFactorCandidate> = candidates.extract()?;
            return Ok(self
                .research(py)
                .test_batch(py_cands, fdr_alpha, reason)?
                .into_pyobject(py)?
                .into_any()
                .unbind());
        }
        if !has_decl {
            return Err(PyRuntimeError::new_err(
                crate::declarative_warehouse::UNBOUND_WAREHOUSE_MSG,
            ));
        }

        let mut inputs = Vec::new();
        for item in candidates.try_iter()? {
            inputs.push(crate::declarative_warehouse::extract_declarative_candidate(
                &item?,
            )?);
        }

        let norm_window = if let Some(w) = window
            && !w.is_none()
        {
            let items: Vec<Bound<'_, PyAny>> = w.try_iter()?.collect::<PyResult<Vec<_>>>()?;
            let [s_obj, e_obj] = items.as_slice() else {
                return Err(PyValueError::new_err(
                    "window must be a (start, end) 2-tuple",
                ));
            };
            let s = normalize_naive_date(s_obj, "window[0]")?
                .format("%Y-%m-%d")
                .to_string();
            let e = normalize_naive_date(e_obj, "window[1]")?
                .format("%Y-%m-%d")
                .to_string();
            Some((s, e))
        } else {
            None
        };
        let norm_train_end =
            crate::declarative_warehouse::parse_opt_iso_date(train_end, "train_end")?;
        let default_mask = mask.or_else(|| lab_ref.default_mask_str(py));

        let opts = alfars_lab::DeclarativeBatchOptions {
            fdr_alpha,
            reason,
            window: norm_window,
            train_end: norm_train_end,
            groups,
            ic_horizon,
            execution,
            default_mask,
            actor,
            family,
        };

        let mut lab = checked_lab(&lab_ref.inner)?;
        let cfg = lab
            .declarative_factor_warehouse()
            .ok_or_else(|| {
                PyRuntimeError::new_err(crate::declarative_warehouse::UNBOUND_WAREHOUSE_MSG)
            })?
            .config()
            .clone();
        let report = alfars_lab::run_declarative_test_batch(&mut lab, &inputs, &opts)
            .map_err(crate::declarative_warehouse::map_warehouse_err)?;
        Ok(
            crate::declarative_warehouse::PyDeclarativeFactorBatchReport {
                inner: report,
                config: cfg,
            }
            .into_pyobject(py)?
            .into_any()
            .unbind(),
        )
    }

    /// Revise the multiple-testing / admission policy for a hypothesis family without re-running market data.
    #[pyo3(signature = (
        family_id,
        *,
        fdr_method,
        fdr_alpha,
        minimum_effect,
        desired_power,
        actor,
        reason,
        max_task_allocation_bytes=None,
        min_monotonicity=None
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn revise_policy(
        &self,
        py: Python<'_>,
        family_id: String,
        fdr_method: &str,
        fdr_alpha: f64,
        minimum_effect: f64,
        desired_power: f64,
        actor: String,
        reason: String,
        max_task_allocation_bytes: Option<u64>,
        min_monotonicity: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        let lab_ref = self.lab.borrow(py);
        let (has_legacy, has_decl) = {
            let lab = checked_lab(&lab_ref.inner)?;
            (
                lab.has_legacy_factor_warehouse(),
                lab.declarative_factor_warehouse().is_some(),
            )
        };
        if has_legacy {
            drop(lab_ref);
            if min_monotonicity.is_some() {
                return Err(PyValueError::new_err(
                    "min_monotonicity requires declarative FactorWarehouse via lab.configure_factor_warehouse(...)",
                ));
            }
            let bytes = max_task_allocation_bytes.ok_or_else(|| {
                PyValueError::new_err(
                    "max_task_allocation_bytes is required for legacy FactorWarehouse revise_policy",
                )
            })?;
            return Ok(self
                .research(py)
                .revise_policy(
                    family_id,
                    fdr_method,
                    fdr_alpha,
                    minimum_effect,
                    desired_power,
                    actor,
                    reason,
                    bytes,
                )?
                .into_pyobject(py)?
                .into_any()
                .unbind());
        }
        if !has_decl {
            return Err(PyRuntimeError::new_err(
                crate::declarative_warehouse::UNBOUND_WAREHOUSE_MSG,
            ));
        }
        let lab = checked_lab(&lab_ref.inner)?;
        let cfg = lab
            .declarative_factor_warehouse()
            .ok_or_else(|| {
                PyRuntimeError::new_err(crate::declarative_warehouse::UNBOUND_WAREHOUSE_MSG)
            })?
            .config()
            .clone();
        let report = alfars_lab::run_declarative_revise_policy(
            &lab,
            &family_id,
            fdr_method,
            fdr_alpha,
            minimum_effect,
            desired_power,
            min_monotonicity,
            &actor,
            &reason,
        )
        .map_err(crate::declarative_warehouse::map_warehouse_err)?;
        Ok(
            crate::declarative_warehouse::PyDeclarativeFactorBatchReport {
                inner: report,
                config: cfg,
            }
            .into_pyobject(py)?
            .into_any()
            .unbind(),
        )
    }

    /// Fetch the current warehouse record for ``release_id``.
    fn get(&self, py: Python<'_>, release_id: String) -> PyResult<Py<PyAny>> {
        let lab_ref = self.lab.borrow(py);
        let (has_legacy, has_decl) = {
            let lab = checked_lab(&lab_ref.inner)?;
            (
                lab.has_legacy_factor_warehouse(),
                lab.declarative_factor_warehouse().is_some(),
            )
        };
        if has_legacy {
            drop(lab_ref);
            return Ok(self
                .research(py)
                .get(release_id)?
                .into_pyobject(py)?
                .into_any()
                .unbind());
        }
        if !has_decl {
            return Err(PyRuntimeError::new_err(
                crate::declarative_warehouse::UNBOUND_WAREHOUSE_MSG,
            ));
        }
        let lab = checked_lab(&lab_ref.inner)?;
        let wh = lab.declarative_factor_warehouse().ok_or_else(|| {
            PyRuntimeError::new_err(crate::declarative_warehouse::UNBOUND_WAREHOUSE_MSG)
        })?;
        let rec = wh
            .get(&release_id)
            .map_err(crate::declarative_warehouse::map_warehouse_err)?;
        Ok(
            crate::declarative_warehouse::PyDeclarativeFactorRecord { inner: rec }
                .into_pyobject(py)?
                .into_any()
                .unbind(),
        )
    }

    /// Fetch paginated decision history for ``release_id``.
    #[pyo3(signature = (release_id, after_event_id=None, limit=100))]
    fn history(
        &self,
        py: Python<'_>,
        release_id: String,
        after_event_id: Option<String>,
        limit: usize,
    ) -> PyResult<Py<PyAny>> {
        let lab_ref = self.lab.borrow(py);
        let (has_legacy, has_decl) = {
            let lab = checked_lab(&lab_ref.inner)?;
            (
                lab.has_legacy_factor_warehouse(),
                lab.declarative_factor_warehouse().is_some(),
            )
        };
        if has_legacy {
            drop(lab_ref);
            return Ok(self
                .research(py)
                .history(release_id, after_event_id, limit)?
                .into_pyobject(py)?
                .into_any()
                .unbind());
        }
        if !has_decl {
            return Err(PyRuntimeError::new_err(
                crate::declarative_warehouse::UNBOUND_WAREHOUSE_MSG,
            ));
        }
        let lab = checked_lab(&lab_ref.inner)?;
        let wh = lab.declarative_factor_warehouse().ok_or_else(|| {
            PyRuntimeError::new_err(crate::declarative_warehouse::UNBOUND_WAREHOUSE_MSG)
        })?;
        let hist = wh
            .history(&release_id, after_event_id.as_deref(), limit)
            .map_err(crate::declarative_warehouse::map_warehouse_err)?;
        Ok(
            crate::declarative_warehouse::PyDeclarativeFactorHistory { inner: hist }
                .into_pyobject(py)?
                .into_any()
                .unbind(),
        )
    }

    /// Fetch synonym aliases registered under ``release_id``.
    #[pyo3(signature = (release_id, after_candidate_id=None, limit=100))]
    fn aliases(
        &self,
        py: Python<'_>,
        release_id: String,
        after_candidate_id: Option<String>,
        limit: usize,
    ) -> PyResult<Vec<PyFactorCandidate>> {
        let lab_ref = self.lab.borrow(py);
        let (has_legacy, has_decl) = {
            let lab = checked_lab(&lab_ref.inner)?;
            (
                lab.has_legacy_factor_warehouse(),
                lab.declarative_factor_warehouse().is_some(),
            )
        };
        if has_legacy {
            drop(lab_ref);
            return self
                .research(py)
                .aliases(release_id, after_candidate_id, limit);
        }
        if !has_decl {
            return Err(PyRuntimeError::new_err(
                crate::declarative_warehouse::UNBOUND_WAREHOUSE_MSG,
            ));
        }
        let lab = checked_lab(&lab_ref.inner)?;
        let wh = lab.declarative_factor_warehouse().ok_or_else(|| {
            PyRuntimeError::new_err(crate::declarative_warehouse::UNBOUND_WAREHOUSE_MSG)
        })?;
        let aliases = wh
            .aliases(&release_id, after_candidate_id.as_deref(), limit)
            .map_err(crate::declarative_warehouse::map_warehouse_err)?;
        Ok(aliases
            .into_iter()
            .map(crate::declarative_warehouse::alias_record_to_py_candidate)
            .collect())
    }

    /// List factors in the warehouse filtered by lifecycle, freshness, family, tags, tiered ``role``,
    /// ``pillar``, and free-text ``search``.
    ///
    /// When ``freshness`` is ``None`` (default), resolves to ``"valid"`` when ``status == "registered"``
    /// and ``"any"`` for terminal/aggregate statuses (``"rejected"``, ``"invalidated"``, ``"retired"``, ``"any"``)
    /// (AF-122).
    #[pyo3(signature = (
        status="registered",
        freshness=None,
        family_id=None,
        tags=None,
        after_release_id=None,
        limit=100,
        *,
        role=None,
        pillar=None,
        search=None
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn list(
        &self,
        py: Python<'_>,
        status: &str,
        freshness: Option<&str>,
        family_id: Option<String>,
        tags: Option<Vec<String>>,
        after_release_id: Option<String>,
        limit: usize,
        role: Option<&str>,
        pillar: Option<String>,
        search: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let eff_freshness = match freshness {
            Some(f) => f,
            None => match status {
                "rejected" | "invalidated" | "retired" | "any" => "any",
                _ => "valid",
            },
        };
        let lab_ref = self.lab.borrow(py);
        let (has_legacy, has_decl) = {
            let lab = checked_lab(&lab_ref.inner)?;
            (
                lab.has_legacy_factor_warehouse(),
                lab.declarative_factor_warehouse().is_some(),
            )
        };
        if has_legacy {
            drop(lab_ref);
            if role.is_some() || pillar.is_some() || search.is_some() {
                return Err(PyValueError::new_err(
                    "role, pillar, and search filters require declarative FactorWarehouse via lab.configure_factor_warehouse(...)",
                ));
            }
            return Ok(self
                .research(py)
                .list(
                    status,
                    eff_freshness,
                    family_id,
                    tags,
                    after_release_id,
                    limit,
                )?
                .into_pyobject(py)?
                .into_any()
                .unbind());
        }
        if !has_decl {
            return Err(PyRuntimeError::new_err(
                crate::declarative_warehouse::UNBOUND_WAREHOUSE_MSG,
            ));
        }
        crate::declarative_warehouse::parse_lifecycle_filter(status)?;
        crate::declarative_warehouse::parse_freshness_filter(eff_freshness)?;
        let parsed_role = crate::declarative_warehouse::parse_opt_role(role)?;
        let mut norm_tags = tags.unwrap_or_default();
        if norm_tags.iter().any(|t| t.trim().is_empty()) {
            return Err(PyValueError::new_err("tags must be non-empty strings"));
        }
        norm_tags.sort_unstable();
        norm_tags.dedup();
        let tags_opt = if norm_tags.is_empty() {
            None
        } else {
            Some(norm_tags.as_slice())
        };

        let lab = checked_lab(&lab_ref.inner)?;
        let wh = lab.declarative_factor_warehouse().ok_or_else(|| {
            PyRuntimeError::new_err(crate::declarative_warehouse::UNBOUND_WAREHOUSE_MSG)
        })?;
        let cfg = wh.config().clone();
        let page = wh
            .list_filtered(
                status,
                eff_freshness,
                family_id.as_deref(),
                tags_opt,
                parsed_role,
                pillar.as_deref(),
                search.as_deref(),
                after_release_id.as_deref(),
                limit,
            )
            .map_err(crate::declarative_warehouse::map_warehouse_err)?;
        Ok(crate::declarative_warehouse::PyDeclarativeFactorPage {
            inner: page,
            config: cfg,
        }
        .into_pyobject(py)?
        .into_any()
        .unbind())
    }

    /// Export a read-only Train-only static Markdown or HTML catalog of admitted factors
    /// and falsified graveyards (`AF-107`). Never exposes Val/Test returns.
    #[pyo3(signature = (*, format="markdown", role=None, include_graveyard=true, path=None))]
    fn export_catalog(
        &self,
        py: Python<'_>,
        format: &str,
        role: Option<&str>,
        include_graveyard: bool,
        path: Option<PathBuf>,
    ) -> PyResult<String> {
        let parsed_role = crate::declarative_warehouse::parse_opt_role(role)?;
        let lab_ref = self.lab.borrow(py);
        let lab = checked_lab(&lab_ref.inner)?;
        if lab.has_legacy_factor_warehouse() {
            return Err(PyValueError::new_err(
                "export_catalog requires declarative FactorWarehouse via lab.configure_factor_warehouse(...)",
            ));
        }
        let wh = lab.declarative_factor_warehouse().ok_or_else(|| {
            PyRuntimeError::new_err(crate::declarative_warehouse::UNBOUND_WAREHOUSE_MSG)
        })?;
        let rendered = alfars_lab::governance::declarative_warehouse::export_declarative_catalog(
            wh,
            format,
            parsed_role,
            include_graveyard,
        )
        .map_err(crate::declarative_warehouse::map_warehouse_err)?;
        if let Some(p) = path {
            let expanded = expand_tilde(p);
            if let Some(parent) = expanded.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|e| {
                    PyRuntimeError::new_err(format!("failed to create catalog dir: {e}"))
                })?;
            }
            std::fs::write(&expanded, &rendered).map_err(|e| {
                PyRuntimeError::new_err(format!(
                    "failed to write catalog to {}: {e}",
                    expanded.display()
                ))
            })?;
        }
        Ok(rendered)
    }

    fn __repr__(&self) -> &'static str {
        "FactorNS()"
    }
}
