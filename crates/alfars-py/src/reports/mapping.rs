//! Shared read-only Python `collections.abc.Mapping` protocol helpers and
//! dictionary extraction utilities consumed by all Mapping report classes.

use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyModule};

pub(super) fn safe_float(obj: Option<Bound<'_, PyAny>>) -> Option<f64> {
    let val = obj?;
    if val.is_none() || val.is_instance_of::<PyBool>() {
        return None;
    }
    let f = val.extract::<f64>().ok()?;
    if f.is_finite() { Some(f) } else { None }
}

pub(super) fn update_dict_from_mapping(
    target: &Bound<'_, PyDict>,
    source: &Bound<'_, PyAny>,
) -> PyResult<()> {
    if let Ok(d) = source.cast::<PyDict>() {
        target.update(d.as_mapping())?;
        return Ok(());
    }
    let items = source
        .call_method0("items")
        .map_err(|_| PyTypeError::new_err("expected a mapping"))?;
    for entry in items.try_iter()? {
        let pair = entry?;
        let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract()?;
        target.set_item(k, v)?;
    }
    Ok(())
}

pub(super) fn py_mapping_get_str<'py>(
    obj: &Bound<'py, PyAny>,
    key: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        return d.get_item(key);
    }
    if let Ok(val) = obj.call_method1("get", (key,)) {
        if val.is_none() {
            return Ok(None);
        }
        return Ok(Some(val));
    }
    Ok(None)
}

pub(crate) fn mapping_getitem(
    dict: &Bound<'_, PyDict>,
    key: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    match dict.get_item(key)? {
        Some(val) => Ok(val.unbind()),
        None => Err(PyKeyError::new_err((key.clone().unbind(),))),
    }
}

pub(crate) fn mapping_contains(dict: &Bound<'_, PyDict>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
    dict.contains(key)
}

pub(crate) fn mapping_len(dict: &Bound<'_, PyDict>) -> usize {
    dict.len()
}

pub(crate) fn mapping_bool(dict: &Bound<'_, PyDict>) -> bool {
    !dict.is_empty()
}

pub(crate) fn mapping_iter(dict: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>> {
    Ok(dict.as_any().call_method0("__iter__")?.unbind())
}

pub(crate) fn mapping_richcmp(
    dict: &Bound<'_, PyDict>,
    other: &Bound<'_, PyAny>,
    op: CompareOp,
) -> PyResult<Py<PyAny>> {
    let py = dict.py();
    let want_eq = match op {
        CompareOp::Eq => true,
        CompareOp::Ne => false,
        CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge => {
            return Ok(py.NotImplemented());
        }
    };
    let is_eq = if other.cast::<PyDict>().is_ok() {
        dict.as_any().eq(other)?
    } else {
        let abc = PyModule::import(py, "collections.abc")?;
        let mapping_abc = abc.getattr("Mapping")?;
        if !other.is_instance(&mapping_abc)? {
            return Ok(py.NotImplemented());
        }
        if other.len()? != dict.len() {
            false
        } else {
            let mut all_match = true;
            for (k, v) in dict.iter() {
                if !other.contains(&k)? {
                    all_match = false;
                    break;
                }
                let other_val = other.get_item(&k)?;
                if !other_val.is(&v) && !other_val.eq(&v)? {
                    all_match = false;
                    break;
                }
            }
            all_match
        }
    };
    let res = if want_eq { is_eq } else { !is_eq };
    Ok(res.into_pyobject(py)?.to_owned().into_any().unbind())
}

pub(crate) fn mapping_keys(dict: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>> {
    Ok(dict.as_any().call_method0("keys")?.unbind())
}

pub(crate) fn mapping_values(dict: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>> {
    Ok(dict.as_any().call_method0("values")?.unbind())
}

pub(crate) fn mapping_items(dict: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>> {
    Ok(dict.as_any().call_method0("items")?.unbind())
}

pub(crate) fn mapping_get(
    dict: &Bound<'_, PyDict>,
    key: &Bound<'_, PyAny>,
    default: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    match dict.get_item(key)? {
        Some(val) => Ok(val.unbind()),
        None => Ok(default.unwrap_or_else(|| dict.py().None())),
    }
}

pub(crate) fn mapping_to_dict(dict: &Bound<'_, PyDict>) -> PyResult<Py<PyDict>> {
    Ok(dict.copy()?.unbind())
}

pub(crate) fn extract_string_vec(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<String>> {
    let Some(val) = dict.get_item(key)? else {
        return Ok(Vec::new());
    };
    if val.is_none() {
        return Ok(Vec::new());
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
    Ok(out)
}

pub(crate) fn extract_f64_vec(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<f64>> {
    let Some(val) = dict.get_item(key)? else {
        return Ok(Vec::new());
    };
    if val.is_none() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for item in val.try_iter()? {
        out.push(item?.extract::<f64>()?);
    }
    Ok(out)
}

pub(super) fn path_is_html(py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<bool> {
    let pathlib = PyModule::import(py, "pathlib")?;
    let p = pathlib.getattr("Path")?.call1((path,))?;
    let suffix: String = p.getattr("suffix")?.extract()?;
    let lower = suffix.to_ascii_lowercase();
    Ok(lower == ".html" || lower == ".htm")
}

pub(super) fn extract_window_pair<'py>(
    window: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let items: Vec<Bound<'py, PyAny>> = window.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let [first, second] = items.as_slice() else {
        return Err(PyValueError::new_err(format!(
            "window must be a 2-tuple (start, end), got length {}",
            items.len()
        )));
    };
    Ok((first.clone(), second.clone()))
}
