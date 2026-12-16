//! Shared Python ↔ Rust extraction, validation, and JSON serialization helpers
//! for Stage-1 `DataSpec` types.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyModule, PyString, PyTuple};
use serde_json::Value;

use alfars_data::DataError;
use alfars_data::panel::dataspec::{SourceRef, normalize_fields_spec};

use crate::arrow_bridge::py_to_record_batch;

pub(super) fn py_type_name(obj: &Bound<'_, PyAny>) -> String {
    obj.get_type()
        .name()
        .map(|s| s.to_string())
        .unwrap_or_else(|_| "unknown".to_string())
}

pub(super) fn map_data_err(e: DataError) -> PyErr {
    match e {
        DataError::VisibilityBreach { reason } => crate::LookaheadError::new_err(reason),
        DataError::Contract { detail } => PyValueError::new_err(detail),
        DataError::Storage { reason, .. }
            if reason.contains("does not exist") || reason.contains("FileNotFound:") =>
        {
            PyFileNotFoundError::new_err(reason)
        }
        other => PyRuntimeError::new_err(format!("{other:?}")),
    }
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

pub(super) fn mapping_str_pairs(
    obj: &Bound<'_, PyAny>,
    ctx: &str,
) -> PyResult<Vec<(String, String)>> {
    if let Ok(d) = obj.cast::<PyDict>() {
        let mut out = Vec::with_capacity(d.len());
        for (k, v) in d.iter() {
            out.push((k.str()?.to_string(), v.str()?.to_string()));
        }
        return Ok(out);
    }
    if !is_mapping(obj) {
        return Err(PyTypeError::new_err(format!(
            "{ctx} expected a mapping (got {})",
            py_type_name(obj)
        )));
    }
    let items = obj.call_method0("items")?;
    let mut out = Vec::new();
    for entry in items.try_iter()? {
        let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
        out.push((k.str()?.to_string(), v.str()?.to_string()));
    }
    Ok(out)
}

pub(super) fn mapping_to_btreemap(
    obj: Option<&Bound<'_, PyAny>>,
    ctx: &str,
) -> PyResult<Option<BTreeMap<String, String>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    let pairs = mapping_str_pairs(val, ctx)?;
    let mut map = BTreeMap::new();
    for (k, v) in pairs {
        map.insert(k, v);
    }
    Ok(Some(map))
}

pub(super) fn extract_str_seq(obj: &Bound<'_, PyAny>, ctx: &str) -> PyResult<Vec<String>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{ctx} expected a sequence of strings (got {})",
            py_type_name(obj)
        )));
    }
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        out.push(item?.str()?.to_string());
    }
    Ok(out)
}

pub(super) fn extract_opt_str_seq(
    obj: Option<&Bound<'_, PyAny>>,
    ctx: &str,
) -> PyResult<Option<Vec<String>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    Ok(Some(extract_str_seq(val, ctx)?))
}

pub(super) fn extract_opt_str_or_seq(
    obj: Option<&Bound<'_, PyAny>>,
    ctx: &str,
) -> PyResult<Option<Vec<String>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if val.is_instance_of::<PyString>() {
        return Ok(Some(vec![val.extract::<String>()?]));
    }
    Ok(Some(extract_str_seq(val, ctx)?))
}

type FieldsAndAliases = (Option<Vec<String>>, BTreeMap<String, String>);

/// Extract `(fields, aliases)` supporting both `Sequence[str]` and `Mapping[str, str]` for `fields`.
pub(super) fn extract_fields_and_aliases(
    fields: Option<&Bound<'_, PyAny>>,
    aliases: Option<&Bound<'_, PyAny>>,
    ctx: &str,
) -> PyResult<FieldsAndAliases> {
    let mut alias_map = BTreeMap::new();
    if let Some(am) = mapping_to_btreemap(aliases, ctx)? {
        alias_map = am;
    }
    let (phys, merged_aliases) = match fields {
        None => normalize_fields_spec(None, None, &alias_map),
        Some(f) if f.is_none() => normalize_fields_spec(None, None, &alias_map),
        Some(f) if is_mapping(f) => {
            let pairs = mapping_str_pairs(f, ctx)?;
            normalize_fields_spec(None, Some(&pairs), &alias_map)
        }
        Some(f) => {
            let seq = extract_str_seq(f, ctx)?;
            normalize_fields_spec(Some(&seq), None, &alias_map)
        }
    };
    Ok((phys, merged_aliases))
}

fn is_pathlike(obj: &Bound<'_, PyAny>) -> bool {
    if obj.is_instance_of::<PyString>() {
        return false;
    }
    if let Ok(os) = PyModule::import(obj.py(), "os")
        && let Ok(pl_cls) = os.getattr("PathLike")
        && let Ok(ok) = obj.is_instance(&pl_cls)
    {
        return ok;
    }
    false
}

/// Extract a `SourceRef` plus a canonical Python representation (`Path` for `PathLike`,
/// `str` for `str`, tuple of `Path`/`str` for file-list sequences, original DataFrame for in-memory objects).
pub(crate) fn extract_source_ref<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<(SourceRef, Bound<'py, PyAny>)> {
    if let Ok(s) = obj.extract::<String>() {
        return Ok((SourceRef::Path(PathBuf::from(s)), obj.clone()));
    }
    if is_pathlike(obj) {
        let p: PathBuf = obj.extract()?;
        let pathlib = PyModule::import(py, "pathlib")?;
        let py_path = pathlib.getattr("Path")?.call1((obj,))?;
        return Ok((SourceRef::Path(p), py_path));
    }
    // AF-038: support explicit Sequence[str | PathLike] of parquet files
    if (obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>())
        && let Ok(iter) = obj.try_iter()
    {
        let mut files: Vec<PathBuf> = Vec::new();
        let mut py_items: Vec<Py<PyAny>> = Vec::new();
        let pathlib = PyModule::import(py, "pathlib")?;
        let mut all_paths = true;
        for item in iter {
            let item = item?;
            if let Ok(s) = item.extract::<String>() {
                files.push(PathBuf::from(s));
                py_items.push(item.unbind());
            } else if is_pathlike(&item) {
                let p: PathBuf = item.extract()?;
                let py_p = pathlib.getattr("Path")?.call1((&item,))?;
                files.push(p);
                py_items.push(py_p.unbind());
            } else {
                all_paths = false;
                break;
            }
        }
        if all_paths {
            let tup = PyTuple::new(py, py_items)?;
            return Ok((SourceRef::Files(files), tup.into_any()));
        }
    }
    let batch = py_to_record_batch(py, obj)?;
    Ok((SourceRef::Batch(Arc::new(batch)), obj.clone()))
}

/// Extract `(by, left_on, right_on)` from `by: str | tuple[str, str]` + optional `left_on`/`right_on` (AF-054).
pub(super) fn extract_join_by_keys(
    by: &Bound<'_, PyAny>,
    left_on: Option<String>,
    right_on: Option<String>,
    cls_name: &str,
) -> PyResult<(String, Option<String>, Option<String>)> {
    if let Ok(s) = by.extract::<String>() {
        return Ok((s, left_on, right_on));
    }
    if let Ok((l, r)) = by.extract::<(String, String)>() {
        if left_on.is_some() || right_on.is_some() {
            return Err(PyValueError::new_err(format!(
                "{cls_name}: pass either by=(left, right) or left_on/right_on, not both"
            )));
        }
        return Ok((l.clone(), Some(l), Some(r)));
    }
    Err(PyTypeError::new_err(format!(
        "{cls_name}.by must be str or 2-tuple (left_col, right_col), got {}",
        py_type_name(by)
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

pub(super) fn dump_json_py(py: Python<'_>, val: &Value, indent: Option<usize>) -> PyResult<String> {
    let py_obj = json_value_to_py(py, val)?;
    let json_mod = PyModule::import(py, "json")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("sort_keys", true)?;
    match indent {
        Some(n) => kwargs.set_item("indent", n)?,
        None => kwargs.set_item("indent", py.None())?,
    }
    json_mod
        .getattr("dumps")?
        .call((py_obj,), Some(&kwargs))?
        .extract()
}

pub(super) fn opt_py_clone<'py>(
    py: Python<'py>,
    opt: &Option<Arc<Py<PyAny>>>,
) -> Bound<'py, PyAny> {
    match opt {
        Some(a) => a.as_ref().bind(py).clone(),
        None => py.None().into_bound(py),
    }
}

pub(super) fn opt_store(obj: Option<&Bound<'_, PyAny>>) -> Option<Arc<Py<PyAny>>> {
    obj.filter(|v| !v.is_none())
        .map(|v| Arc::new(v.clone().unbind()))
}
