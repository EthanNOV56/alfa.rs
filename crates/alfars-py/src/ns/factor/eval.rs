//! `FactorNS` evaluation, custom matrix/Polars construction, and postprocessing helpers.

use std::path::PathBuf;
use std::sync::Arc;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyReadonlyArray2};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule, PyString, PyTuple};

use alfars_core::time::Timestamp;
use alfars_data::panel::dataspec::DataTable;
use alfars_lab::factors::postprocess::{
    IndustrySpec, MissingIndustryPolicy, PostprocessConfig, PostprocessCovariate, PostprocessMask,
    RegressWeightSpec, SizeSpec, StandardizeSpec, WinsorizeSpec,
};
use alfars_lab::{AlfarsLab, LabError};

use super::corr::extract_named_factors;
use crate::arrow_bridge::py_to_record_batch;
use crate::conversions::{
    OptArg, canonical_symbol_perm, expand_tilde, fmt_trading_day, lab_err, naive_date_to_temporal,
    normalize_naive_date, permute_matrix_cols,
};
use crate::factor::PyFactor;
use crate::lab::{DetachedLabError, PyLab, checked_lab, checked_lab_detached};
use crate::ns::factor_ops::{FactorFromMatrixArgs, factor_from_matrix_raw};

pub(super) fn extract_expr_items(
    expressions: &Bound<'_, PyAny>,
) -> PyResult<Vec<(String, String)>> {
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

pub(super) fn resolve_postprocess_mask(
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

pub(super) struct EvalRawArgs<'a> {
    pub(super) lab: &'a Py<PyLab>,
    pub(super) expression: String,
    pub(super) direction: &'a str,
    pub(super) universe: Option<String>,
    pub(super) mask: OptArg<Option<Py<PyAny>>>,
    pub(super) market: &'a str,
    pub(super) max_bytes: Option<u64>,
    pub(super) max_threads: Option<usize>,
}

pub(super) fn eval_raw_impl(py: Python<'_>, args: EvalRawArgs<'_>) -> PyResult<Py<PyAny>> {
    let EvalRawArgs {
        lab: lab_py,
        expression,
        direction,
        universe,
        mask,
        market,
        max_bytes,
        max_threads,
    } = args;
    alfars_lab::factors::matrix::reject_label_only_ops(&expression).map_err(lab_err)?;
    let lab_ref = lab_py.borrow(py);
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
    drop(lab);
    let n_dates = raw.dates.len();
    let n_codes = raw.codes.len();
    let date_strs: Vec<String> = raw.dates.iter().map(fmt_trading_day).collect();
    // AF-057: canonicalize column order to deterministic lexicographical symbol order
    let perm = canonical_symbol_perm(&raw.codes);
    let sorted_codes: Vec<String> = match &perm {
        None => raw.codes,
        Some(order) => order
            .iter()
            .filter_map(|&i| raw.codes.get(i).cloned())
            .collect(),
    };
    let sorted_vals = permute_matrix_cols(raw.values, n_dates, n_codes, perm.as_deref())?;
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

pub(super) struct EvalManyRawArgs<'a> {
    pub(super) lab: &'a Py<PyLab>,
    pub(super) expressions: &'a Bound<'a, PyAny>,
    pub(super) direction: &'a str,
    pub(super) universe: Option<String>,
    pub(super) mask: OptArg<Option<Py<PyAny>>>,
    pub(super) market: &'a str,
    pub(super) max_bytes: Option<u64>,
    pub(super) max_threads: Option<usize>,
}

pub(super) fn eval_many_raw_impl(py: Python<'_>, args: EvalManyRawArgs<'_>) -> PyResult<Py<PyAny>> {
    let EvalManyRawArgs {
        lab: lab_py,
        expressions,
        direction,
        universe,
        mask,
        market,
        max_bytes,
        max_threads,
    } = args;
    let items = extract_expr_items(expressions)?;
    for (_, expr) in &items {
        alfars_lab::factors::matrix::reject_label_only_ops(expr).map_err(lab_err)?;
    }
    let (eff_mask, inner_arc) = {
        let lab_ref = lab_py.borrow(py);
        let m = if universe.is_some() && matches!(mask, OptArg::Unset) {
            None
        } else {
            lab_ref.resolve_mask_str(py, &mask)?
        };
        (m, Arc::clone(&lab_ref.inner))
    };
    let (date_strs, sorted_codes, matrices, raw_failures) = py
        .detach(move || {
            let mut lab = checked_lab_detached(&inner_arc)?;
            let eff_bytes = max_bytes
                .or_else(|| lab.budget_max_bytes())
                .unwrap_or(8_589_934_592);
            let eff_threads = max_threads.or_else(|| lab.budget_max_threads());
            let raw = alfars_lab::factors::matrix::eval_raw_factor_matrix_many(
                &mut lab,
                &items,
                direction,
                universe.as_deref(),
                eff_mask.as_deref(),
                market,
                eff_bytes,
                eff_threads,
            )
            .map_err(DetachedLabError::Lab)?;
            let n_dates = raw.dates.len();
            let n_codes = raw.codes.len();
            let date_strs: Vec<String> = raw.dates.iter().map(fmt_trading_day).collect();
            // AF-057: canonicalize column order to deterministic lexicographical symbol order
            // inside `py.detach` so the GIL is only held for dict/ndarray handle wrapping.
            let perm = canonical_symbol_perm(&raw.codes);
            let sorted_codes: Vec<String> = match &perm {
                None => raw.codes,
                Some(order) => order
                    .iter()
                    .filter_map(|&i| raw.codes.get(i).cloned())
                    .collect(),
            };
            let mut matrices: Vec<(String, Array2<f64>)> = Vec::with_capacity(raw.values.len());
            for (key, vals) in raw.values {
                let sorted_vals = if let Some(order) = perm.as_deref() {
                    if vals.len() != n_dates.saturating_mul(n_codes) {
                        return Err(DetachedLabError::Lab(LabError::Internal(format!(
                            "matrix length {} does not match {}x{}",
                            vals.len(),
                            n_dates,
                            n_codes
                        ))));
                    }
                    let mut out = vec![0.0_f64; vals.len()];
                    for r in 0..n_dates {
                        let base = r * n_codes;
                        for (new_c, &old_c) in order.iter().enumerate() {
                            out[base + new_c] = vals[base + old_c];
                        }
                    }
                    out
                } else {
                    vals
                };
                let matrix =
                    Array2::from_shape_vec((n_dates, n_codes), sorted_vals).map_err(|error| {
                        DetachedLabError::Lab(LabError::Internal(error.to_string()))
                    })?;
                matrices.push((key, matrix));
            }
            Ok((date_strs, sorted_codes, matrices, raw.failures))
        })
        .map_err(|err| {
            err.into_py_err(|error| match error {
                LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
                other => lab_err(other),
            })
        })?;
    let values_dict = PyDict::new(py);
    let succeeded = matrices.len();
    for (key, matrix) in matrices {
        values_dict.set_item(key, matrix.into_pyarray(py))?;
    }
    let failures_dict = PyDict::new(py);
    let failed = raw_failures.len();
    for (key, msg) in raw_failures {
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

pub(super) struct FromMatrixArgs<'a> {
    pub(super) lab: &'a Py<PyLab>,
    pub(super) dates: &'a Bound<'a, PyAny>,
    pub(super) codes: &'a Bound<'a, PyAny>,
    pub(super) values: &'a Bound<'a, PyAny>,
    pub(super) name: &'a str,
    pub(super) direction: &'a str,
    pub(super) already_lagged: bool,
    pub(super) market: &'a str,
}

pub(super) fn from_matrix_impl(py: Python<'_>, args: FromMatrixArgs<'_>) -> PyResult<PyFactor> {
    let FromMatrixArgs {
        lab: lab_py,
        dates,
        codes,
        values,
        name,
        direction,
        already_lagged,
        market,
    } = args;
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
    let (n_dates, n_codes, flat_vals) = if let Ok(arr) = values.extract::<PyReadonlyArray2<f64>>() {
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
    let lab_ref = lab_py.borrow(py);
    factor_from_matrix_raw(FactorFromMatrixArgs {
        lab_ref: &lab_ref,
        date_strs,
        codes: code_strs,
        values: flat_vals,
        n_dates,
        n_codes,
        name,
        direction,
        already_lagged,
        market,
    })
}

pub(super) struct FromPolarsArgs<'a> {
    pub(super) lab: &'a Py<PyLab>,
    pub(super) df: &'a Bound<'a, PyAny>,
    pub(super) value_col: &'a str,
    pub(super) date_col: &'a str,
    pub(super) code_col: &'a str,
    pub(super) name: Option<&'a str>,
    pub(super) direction: &'a str,
    pub(super) already_lagged: bool,
    pub(super) market: &'a str,
}

pub(super) fn from_polars_impl(py: Python<'_>, args: FromPolarsArgs<'_>) -> PyResult<PyFactor> {
    let FromPolarsArgs {
        lab: lab_py,
        df,
        value_col,
        date_col,
        code_col,
        name,
        direction,
        already_lagged,
        market,
    } = args;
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
    let budget_bytes = {
        let lab_ref = lab_py.borrow(py);
        let lab = checked_lab(&lab_ref.inner)?;
        lab.budget_max_bytes().unwrap_or(8_589_934_592)
    };
    let cells = n_dates.checked_mul(n_codes).ok_or_else(|| {
        PyMemoryError::new_err("from_polars matrix dimensions overflow address space")
    })?;
    let alloc_bytes = u64::try_from(cells)
        .ok()
        .and_then(|c| c.checked_mul(std::mem::size_of::<f64>() as u64))
        .ok_or_else(|| PyMemoryError::new_err("from_polars matrix byte size overflow"))?;
    if alloc_bytes > budget_bytes {
        return Err(PyMemoryError::new_err(format!(
            "from_polars matrix requires {alloc_bytes} bytes ({n_dates} x {n_codes}), exceeding budget {budget_bytes} bytes"
        )));
    }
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
    let mut mat = Vec::new();
    mat.try_reserve_exact(cells).map_err(|_| {
        PyMemoryError::new_err(format!(
            "from_polars failed to allocate {alloc_bytes} bytes ({n_dates} x {n_codes})"
        ))
    })?;
    mat.resize(cells, f64::NAN);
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
    let mut date_strs = Vec::with_capacity(n_dates);
    for &d in &unique_days {
        let delta = chrono::TimeDelta::try_days(i64::from(d)).ok_or_else(|| {
            PyValueError::new_err(format!(
                "{date_col}: Date32 value {d} is out of valid calendar range"
            ))
        })?;
        let nd = epoch.checked_add_signed(delta).ok_or_else(|| {
            PyValueError::new_err(format!(
                "{date_col}: Date32 value {d} is out of valid calendar range"
            ))
        })?;
        date_strs.push(nd.format("%Y-%m-%d").to_string());
    }
    let lab_ref = lab_py.borrow(py);
    factor_from_matrix_raw(FactorFromMatrixArgs {
        lab_ref: &lab_ref,
        date_strs,
        codes: unique_codes,
        values: mat,
        n_dates,
        n_codes,
        name: name.unwrap_or(value_col),
        direction,
        already_lagged,
        market,
    })
}

pub(super) struct PostprocessOpts<'a, 'py> {
    pub(super) winsorize: OptArg<Option<Py<PyAny>>>,
    pub(super) industry: Option<&'a str>,
    pub(super) size: Option<&'a str>,
    pub(super) neutralize: Option<&'a Bound<'py, PyAny>>,
    pub(super) mask: OptArg<Option<Py<PyAny>>>,
    pub(super) weights: &'a str,
    pub(super) missing_industry: &'a str,
    pub(super) standardize: Option<&'a str>,
    pub(super) cutoff: Option<&'a Bound<'py, PyAny>>,
    pub(super) max_bytes: Option<u64>,
    pub(super) max_threads: Option<usize>,
    pub(super) cache_dir: Option<PathBuf>,
}

pub(super) fn postprocess_impl(
    py: Python<'_>,
    lab_py: &Py<PyLab>,
    factor: &PyFactor,
    opts: PostprocessOpts<'_, '_>,
) -> PyResult<PyFactor> {
    let cfg = parse_postprocess_config(
        py,
        opts.winsorize,
        opts.industry,
        opts.size,
        opts.weights,
        opts.missing_industry,
        opts.standardize,
    )?;
    let research_cutoff = parse_research_cutoff(opts.cutoff)?;

    let lab_ref = lab_py.borrow(py);
    let eff_mask_py = lab_ref.resolve_mask_any(py, &opts.mask)?;
    let mut lab = checked_lab(&lab_ref.inner)?;
    let eff_bytes = opts
        .max_bytes
        .or_else(|| lab.budget_max_bytes())
        .unwrap_or(8_589_934_592);
    let eff_threads = opts.max_threads.or_else(|| lab.budget_max_threads());

    let extra_covariates = resolve_postprocess_covariates(
        &mut lab,
        &factor.inner,
        opts.neutralize,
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

    let expanded_cache = opts.cache_dir.map(expand_tilde);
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
    Ok(PyFactor::new(out, symbols))
}

pub(super) fn postprocess_many_impl<'py>(
    py: Python<'py>,
    lab_py: &Py<PyLab>,
    factors: &Bound<'py, PyAny>,
    opts: PostprocessOpts<'_, 'py>,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = parse_postprocess_config(
        py,
        opts.winsorize,
        opts.industry,
        opts.size,
        opts.weights,
        opts.missing_industry,
        opts.standardize,
    )?;
    let research_cutoff = parse_research_cutoff(opts.cutoff)?;
    let named = extract_named_factors(factors, "postprocess_many")?;

    let lab_ref = lab_py.borrow(py);
    let eff_mask_py = lab_ref.resolve_mask_any(py, &opts.mask)?;
    let mut lab = checked_lab(&lab_ref.inner)?;
    let Some((_, first_fac)) = named.first() else {
        cfg.validate().map_err(lab_err)?;
        return Ok(PyDict::new(py));
    };

    let eff_bytes = opts
        .max_bytes
        .or_else(|| lab.budget_max_bytes())
        .unwrap_or(8_589_934_592);
    let eff_threads = opts.max_threads.or_else(|| lab.budget_max_threads());

    let ref_factor = &first_fac.inner;
    let extra_covariates = resolve_postprocess_covariates(
        &mut lab,
        ref_factor,
        opts.neutralize,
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
        .map(|(name, f)| (name.clone(), f.inner.as_ref()))
        .collect();
    let expanded_cache = opts.cache_dir.map(expand_tilde);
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

    let resolved: Vec<(String, alfars_lab::FactorValueRecord, Option<Vec<String>>)> = results
        .into_iter()
        .zip(named.iter())
        .map(|((name, rec), (_, orig))| {
            let symbols = orig.symbols.clone().or_else(|| {
                alfars_lab::execution::t2_weights::resolve_symbols(&lab, rec.instruments()).ok()
            });
            (name, rec, symbols)
        })
        .collect();
    drop(lab);

    let out_dict = PyDict::new(py);
    for (name, rec, symbols) in resolved {
        out_dict.set_item(name, PyFactor::new(rec, symbols).into_pyobject(py)?)?;
    }
    Ok(out_dict)
}
