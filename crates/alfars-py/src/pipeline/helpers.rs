//! Shared Python ↔ JSON, mapping, date, universe, and matrix extraction
//! helpers backing the declarative `Pipeline` subsystem.

use std::collections::BTreeMap;
use std::sync::Arc;

use chrono::{Datelike, NaiveDate};
use numpy::PyReadonlyArray2;
use pyo3::exceptions::{
    PyFileNotFoundError, PyMemoryError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDate, PyDict, PyFloat, PyInt, PyList, PyModule, PyString};
use serde_json::{Map, Value};

use alfars_data::DataError;
use alfars_data::panel::dataspec::UniverseSpec;
use alfars_lab::pipeline::runner::{RawMatrix, eval_universe_mask_raw};
use alfars_lab::pipeline::{BlendWeights, PipelineSpec, UniverseSpecDto};

use crate::LookaheadError;
use crate::conversions::{
    canonical_symbol_perm, fmt_trading_day, lab_err, parse_window_pair, permute_matrix_cols,
};
use crate::dataspec::PyUniverseSpec;
use crate::lab::{DetachedLabError, PyLab, checked_lab_detached};
use crate::ns::PyOnlineExpertResult;
use crate::opt_spec::PyOptResult;

pub(super) fn py_type_name(obj: &Bound<'_, PyAny>) -> String {
    obj.get_type()
        .name()
        .map(|s| s.to_string())
        .unwrap_or_else(|_| "unknown".to_string())
}

pub(super) fn is_mapping(obj: &Bound<'_, PyAny>) -> bool {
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

pub(super) fn mapping_entries<'py>(
    obj: &Bound<'py, PyAny>,
    context: &str,
) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
    if let Ok(d) = obj.cast::<PyDict>() {
        let mut out = Vec::with_capacity(d.len());
        for (k, v) in d.iter() {
            let ks: String = if let Ok(s) = k.extract::<String>() {
                s
            } else {
                k.str()?.to_string()
            };
            out.push((ks, v));
        }
        return Ok(out);
    }
    if !is_mapping(obj) {
        return Err(PyTypeError::new_err(format!(
            "{context} expected a mapping (got {})",
            py_type_name(obj)
        )));
    }
    let items = obj.call_method0("items")?;
    let mut out = Vec::new();
    for entry in items.try_iter()? {
        let pair = entry?;
        let (k, v): (Bound<'py, PyAny>, Bound<'py, PyAny>) = pair.extract()?;
        let ks: String = if let Ok(s) = k.extract::<String>() {
            s
        } else {
            k.str()?.to_string()
        };
        out.push((ks, v));
    }
    Ok(out)
}

pub(super) fn py_to_json_value(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::Null);
    }
    if obj.is_instance_of::<PyBool>() {
        return Ok(Value::Bool(obj.extract::<bool>()?));
    }
    if obj.is_instance_of::<PyInt>() {
        if let Ok(i) = obj.extract::<i64>() {
            return Ok(Value::Number(i.into()));
        }
        if let Ok(u) = obj.extract::<u64>() {
            return Ok(Value::Number(u.into()));
        }
    }
    if obj.is_instance_of::<PyFloat>() {
        let f: f64 = obj.extract()?;
        return serde_json::Number::from_f64(f)
            .map(Value::Number)
            .ok_or_else(|| PyValueError::new_err(format!("non-finite float cannot be JSON: {f}")));
    }
    if let Ok(s) = obj.extract::<String>() {
        return Ok(Value::String(s));
    }
    if is_mapping(obj) {
        let entries = mapping_entries(obj, "JSON object")?;
        let mut map = Map::new();
        for (k, v) in entries {
            map.insert(k, py_to_json_value(&v)?);
        }
        return Ok(Value::Object(map));
    }
    if let Ok(iter) = obj.try_iter() {
        let mut arr = Vec::new();
        for item in iter {
            arr.push(py_to_json_value(&item?)?);
        }
        return Ok(Value::Array(arr));
    }
    Err(PyTypeError::new_err(format!(
        "value of type {} is not JSON serializable",
        py_type_name(obj)
    )))
}

pub(super) fn json_value_to_py<'py>(py: Python<'py>, val: &Value) -> PyResult<Bound<'py, PyAny>> {
    match val {
        Value::Null => Ok(py.None().into_bound(py)),
        Value::Bool(b) => Ok((*b).into_pyobject(py)?.to_owned().into_any()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any())
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_pyobject(py)?.into_any())
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_pyobject(py)?.into_any())
            } else {
                Err(PyValueError::new_err(format!(
                    "unsupported JSON number {n}"
                )))
            }
        }
        Value::String(s) => Ok(s.as_str().into_pyobject(py)?.into_any()),
        Value::Array(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(json_value_to_py(py, item)?)?;
            }
            Ok(list.into_any())
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_value_to_py(py, v)?)?;
            }
            Ok(dict.into_any())
        }
    }
}

pub(super) fn extract_opt_f64_vec(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f64>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    let mut out = Vec::new();
    for item in val.try_iter()? {
        out.push(item?.extract::<f64>()?);
    }
    Ok(Some(out))
}

pub(super) fn extract_opt_str_vec(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<String>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    let mut out = Vec::new();
    for item in val.try_iter()? {
        let elem = item?;
        if let Ok(s) = elem.extract::<String>() {
            out.push(s);
        } else {
            out.push(elem.str()?.to_string());
        }
    }
    Ok(Some(out))
}

pub(super) fn extract_opt_lgbm_params(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<BTreeMap<String, Value>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    let entries = mapping_entries(val, "lgbm_params")?;
    let mut map = BTreeMap::new();
    for (k, v) in entries {
        map.insert(k, py_to_json_value(&v)?);
    }
    Ok(Some(map))
}

pub(super) fn extract_opt_blend_weights(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<BlendWeights>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if is_mapping(val) {
        let entries = mapping_entries(val, "weights")?;
        let mut map = BTreeMap::new();
        for (k, v) in entries {
            map.insert(k, v.extract::<f64>()?);
        }
        return Ok(Some(BlendWeights::Named(map)));
    }
    if val.is_instance_of::<PyString>() || val.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "weights must be a sequence of floats, mapping of {name: float}, or None",
        ));
    }
    let mut seq = Vec::new();
    for item in val.try_iter()? {
        seq.push(item?.extract::<f64>()?);
    }
    Ok(Some(BlendWeights::Positional(seq)))
}

pub(super) fn naive_date_to_py<'py>(py: Python<'py>, d: NaiveDate) -> PyResult<Bound<'py, PyDate>> {
    PyDate::new(py, d.year(), d.month() as u8, d.day() as u8)
}

pub(super) fn universe_spec_class<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    Ok(py.get_type::<PyUniverseSpec>().into_any())
}

pub(super) fn extract_universe_spec_dto(
    obj: &Bound<'_, PyAny>,
    _univ_cls: &Bound<'_, PyAny>,
    err_ctx: &str,
) -> PyResult<UniverseSpecDto> {
    let u = obj
        .extract::<PyRef<'_, PyUniverseSpec>>()
        .map_err(|_| PyTypeError::new_err(format!("{err_ctx} (got {})", py_type_name(obj))))?;
    Ok(UniverseSpecDto {
        name: u.inner.name.clone(),
        expr: u.inner.expr.clone(),
        parent: u.inner.parent.clone(),
        description: u.inner.description.clone(),
    })
}

pub(super) fn universe_dto_to_py<'py>(
    py: Python<'py>,
    dto: &UniverseSpecDto,
) -> PyResult<Bound<'py, PyAny>> {
    let inner = UniverseSpec::try_new(
        dto.name.clone(),
        dto.expr.clone(),
        dto.parent.clone(),
        dto.description.clone(),
    )
    .map_err(map_data_error)?;
    Ok(PyUniverseSpec { inner }.into_pyobject(py)?.into_any())
}

fn map_data_error(e: DataError) -> PyErr {
    match e {
        DataError::VisibilityBreach { reason } => LookaheadError::new_err(reason),
        DataError::Contract { detail } => PyValueError::new_err(detail),
        DataError::Storage { reason, .. }
            if reason.contains("does not exist") || reason.contains("FileNotFound:") =>
        {
            PyFileNotFoundError::new_err(reason)
        }
        other => PyRuntimeError::new_err(format!("{other:?}")),
    }
}

pub(super) fn opt_finite_f64(val: Option<Bound<'_, PyAny>>) -> Option<f64> {
    let v = val?;
    if v.is_none() || v.is_instance_of::<PyBool>() {
        return None;
    }
    v.extract::<f64>().ok().filter(|x| x.is_finite())
}

pub(super) fn py_mapping_get<'py>(
    obj: &Bound<'py, PyAny>,
    key: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        return d.get_item(key);
    }
    if let Ok(v) = obj.call_method1("get", (key,)) {
        if v.is_none() {
            return Ok(None);
        }
        return Ok(Some(v));
    }
    Ok(None)
}

pub(super) fn extract_matrix_with_axes(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<RawMatrix> {
    // Fast path: OptResult directly from Rust memory (zero NumPy copy).
    if let Ok(opt) = obj.extract::<PyRef<'_, PyOptResult>>() {
        let dates = opt.inner.dates.iter().map(fmt_trading_day).collect();
        return Ok(RawMatrix {
            dates,
            symbols: opt.inner.symbols.clone(),
            values: opt.inner.values.clone(),
        });
    }

    // Fast path: OnlineExpertResult directly from Rust memory (AF-132).
    if let Ok(oe) = obj.extract::<PyRef<'_, PyOnlineExpertResult>>() {
        let dates: Vec<String> = oe.inner.dates().iter().map(fmt_trading_day).collect();
        let raw_syms: Vec<String> = match &oe.symbols {
            Some(syms) => syms.clone(),
            None => oe
                .inner
                .instruments()
                .iter()
                .map(|id| id.as_u64().to_string())
                .collect(),
        };
        let n_rows = dates.len();
        let n_cols = raw_syms.len();
        let perm = canonical_symbol_perm(&raw_syms);
        let symbols: Vec<String> = match &perm {
            None => raw_syms,
            Some(order) => order
                .iter()
                .filter_map(|&c| raw_syms.get(c).cloned())
                .collect(),
        };
        let values =
            permute_matrix_cols(oe.inner.values().to_vec(), n_rows, n_cols, perm.as_deref())?;
        return Ok(RawMatrix {
            dates,
            symbols,
            values,
        });
    }

    if obj.hasattr("date_strs")? && obj.hasattr("values")? {
        let dates: Vec<String> = obj.getattr("date_strs")?.extract()?;
        let symbols: Vec<String> = if obj.hasattr("symbols")? {
            obj.getattr("symbols")?.extract()?
        } else if obj.hasattr("codes")? {
            obj.getattr("codes")?.extract()?
        } else {
            let insts = obj.getattr("instruments")?;
            let mut out = Vec::new();
            for item in insts.try_iter()? {
                out.push(item?.str()?.to_string());
            }
            out
        };
        let vals_obj = obj.getattr("values")?;
        let values = extract_2d_f64_row_major(py, &vals_obj)?;
        return Ok(RawMatrix {
            dates,
            symbols,
            values,
        });
    }

    Err(PyTypeError::new_err(format!(
        "cannot extract (dates, symbols, values) matrix from {}",
        py_type_name(obj)
    )))
}

fn extract_2d_f64_row_major(py: Python<'_>, arr_obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(ro) = arr_obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let view = ro.as_array();
        if let Some(slice) = view.as_slice() {
            return Ok(slice.to_vec());
        }
        return Ok(view.iter().copied().collect());
    }
    let np = PyModule::import(py, "numpy")?;
    let dtype = np.getattr("float64")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", dtype)?;
    let arr = np
        .getattr("ascontiguousarray")?
        .call((arr_obj,), Some(&kwargs))?;
    let ro: PyReadonlyArray2<'_, f64> = arr.extract()?;
    let view = ro.as_array();
    if let Some(slice) = view.as_slice() {
        Ok(slice.to_vec())
    } else {
        Ok(view.iter().copied().collect())
    }
}

pub(super) fn pipeline_lab_err(err: alfars_lab::LabError) -> PyErr {
    match err {
        alfars_lab::LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
        other => lab_err(other),
    }
}

pub(super) fn expr_to_pipeline_spec(expr: String) -> PipelineSpec {
    PipelineSpec {
        name: None,
        mask: None,
        universes: Vec::new(),
        factors: vec![("signal".to_string(), expr)],
        external_factor_hashes: BTreeMap::new(),
        learned_features: None,
        models: None,
        blend: None,
        direct_weights_guardrail: None,
        optimizer_json: None,
        execution: None,
    }
}

pub(super) fn eval_universe_mask_raw_direct(
    py: Python<'_>,
    lab_obj: &Bound<'_, PyAny>,
    mask_name: &str,
) -> PyResult<RawMatrix> {
    let inner = {
        let py_lab = lab_obj.extract::<PyRef<'_, PyLab>>()?;
        Arc::clone(&py_lab.inner)
    };
    let name_owned = mask_name.to_string();
    py.detach(move || {
        let mut lab = checked_lab_detached(&inner)?;
        eval_universe_mask_raw(&mut lab, &name_owned).map_err(DetachedLabError::Lab)
    })
    .map_err(|err| err.into_py_err(pipeline_lab_err))
}

pub(super) fn opt_window_to_naive_pair(
    win: Option<&Bound<'_, PyAny>>,
    arg: &str,
) -> PyResult<Option<(NaiveDate, NaiveDate)>> {
    let Some(w) = win else {
        return Ok(None);
    };
    if w.is_none() {
        return Ok(None);
    }
    Ok(Some(parse_window_pair(w, arg)?))
}
