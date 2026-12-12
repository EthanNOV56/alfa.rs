//! 1D/2D NumPy & sequence extractors, JSON-to-Python dict projection, and
//! shared canonical symbol permutation helpers.

use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyInt, PyModule, PyString};

pub(crate) fn serde_to_py_dict<T: serde::Serialize>(
    py: Python<'_>,
    value: &T,
) -> PyResult<Py<PyAny>> {
    let encoded = serde_json::to_string(value)
        .map_err(|error| PyRuntimeError::new_err(format!("report projection failed: {error}")))?;
    Ok(PyModule::import(py, "json")?
        .call_method1("loads", (encoded,))?
        .unbind())
}

/// Returns the lexicographical column permutation `perm[new_col] = old_col`
/// for `symbols`, or `None` when `symbols` is already sorted (including `len <= 1`).
pub(crate) fn canonical_symbol_perm(symbols: &[String]) -> Option<Vec<usize>> {
    let n = symbols.len();
    if n <= 1 || !symbols.windows(2).any(|w| matches!(w, [a, b] if a > b)) {
        return None;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| symbols.get(a).cmp(&symbols.get(b)));
    Some(order)
}

/// Permutes columns of a row-major `n_rows × n_cols` matrix according to
/// `perm[new_col] = old_col`, returning `values` unchanged when `perm` is `None`.
pub(crate) fn permute_matrix_cols(
    values: Vec<f64>,
    n_rows: usize,
    n_cols: usize,
    perm: Option<&[usize]>,
) -> PyResult<Vec<f64>> {
    let Some(order) = perm else {
        return Ok(values);
    };
    if n_rows == 0 || n_cols == 0 {
        return Ok(values);
    }
    let cells = n_rows.checked_mul(n_cols).ok_or_else(|| {
        PyMemoryError::new_err("matrix permutation dimensions overflow address space")
    })?;
    let mut out = Vec::new();
    out.try_reserve_exact(cells).map_err(|_| {
        PyMemoryError::new_err(format!(
            "matrix permutation failed to allocate {cells} cells ({n_rows} x {n_cols})"
        ))
    })?;
    out.resize(cells, f64::NAN);
    for r in 0..n_rows {
        let off = r * n_cols;
        for (new_c, &old_c) in order.iter().enumerate() {
            if let (Some(dst), Some(&val)) = (out.get_mut(off + new_c), values.get(off + old_c)) {
                *dst = val;
            }
        }
    }
    Ok(out)
}

pub(crate) fn extract_initial_weights(
    obj: &Bound<'_, PyAny>,
    symbols: &[String],
    unknown_initial_policy: &str,
) -> PyResult<Vec<f64>> {
    if unknown_initial_policy != "error" && unknown_initial_policy != "ignore" {
        return Err(PyValueError::new_err(format!(
            "unknown_initial_policy must be 'error' or 'ignore' (got {unknown_initial_policy:?})"
        )));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let sym_idx: std::collections::HashMap<&str, usize> = symbols
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        let mut weights = vec![0.0_f64; symbols.len()];
        let mut unknown: Vec<String> = Vec::new();
        for (k, v) in dict.iter() {
            let ks: String = k.extract()?;
            let val: f64 = v.extract()?;
            if !val.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "initial_weights[{ks:?}] must be finite (got {val})"
                )));
            }
            if let Some(&idx) = sym_idx.get(ks.trim()) {
                if let Some(slot) = weights.get_mut(idx) {
                    *slot = val;
                }
            } else if val.abs() > 1e-12 {
                unknown.push(format!("{ks}={val:.6}"));
            }
        }
        if !unknown.is_empty() && unknown_initial_policy == "error" {
            unknown.sort();
            return Err(PyValueError::new_err(format!(
                "initial_weights contains non-zero weight(s) for unknown symbol(s) not in optimizer axis: {} (pass unknown_initial_policy='ignore' to drop them)",
                unknown.join(", ")
            )));
        }
        return Ok(weights);
    }
    let raw = extract_1d_f64(obj, "initial_weights")?;
    // AF-057: all public Python surfaces (Factor.symbols, OptResult.symbols/values,
    // panel['codes']) expose symbols in canonical lexicographical order. Remap
    // positional weight vectors from canonical sorted order into `symbols`'s internal
    // order so `initial_weights=opt.values[-2]` matches `initial_weights=opt.weights_at(...)`.
    if raw.len() == symbols.len()
        && let Some(order) = canonical_symbol_perm(symbols)
    {
        let mut remapped = vec![0.0_f64; symbols.len()];
        for (&internal_idx, &w) in order.iter().zip(raw.iter()) {
            if let Some(slot) = remapped.get_mut(internal_idx) {
                *slot = w;
            }
        }
        return Ok(remapped);
    }
    Ok(raw)
}

pub(crate) fn extract_1d_f64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 1D float array or sequence"
        )));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<f64>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<f32>>() {
        return Ok(arr.as_array().iter().map(|&v| f64::from(v)).collect());
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i64>>() {
        return Ok(arr.as_array().iter().map(|&v| v as f64).collect());
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i32>>() {
        return Ok(arr.as_array().iter().map(|&v| f64::from(v)).collect());
    }
    if let Ok(v) = obj.extract::<Vec<f64>>() {
        return Ok(v);
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be a 1D float array or sequence"
    )))
}

pub(crate) fn extract_1d_u64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u64>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 1D non-negative integer array or sequence"
        )));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<u64>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<u32>>() {
        return Ok(arr.as_array().iter().map(|&v| u64::from(v)).collect());
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i64>>() {
        let view = arr.as_array();
        let mut out = Vec::with_capacity(view.len());
        for &v in view.iter() {
            if v < 0 {
                return Err(PyValueError::new_err(format!(
                    "{name} entries must be non-negative integers, got {v}"
                )));
            }
            out.push(v as u64);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i32>>() {
        let view = arr.as_array();
        let mut out = Vec::with_capacity(view.len());
        for &v in view.iter() {
            if v < 0 {
                return Err(PyValueError::new_err(format!(
                    "{name} entries must be non-negative integers, got {v}"
                )));
            }
            out.push(v as u64);
        }
        return Ok(out);
    }
    if let Ok(iter) = obj.try_iter() {
        let mut out = Vec::new();
        for item in iter {
            let item = item?;
            if item.is_instance_of::<PyBool>() || item.cast::<PyInt>().is_err() {
                return Err(PyTypeError::new_err(format!(
                    "{name} entries must be non-negative integers"
                )));
            }
            let val: u64 = item.extract().map_err(|_| {
                PyValueError::new_err(format!("{name} entries must be non-negative u64 integers"))
            })?;
            out.push(val);
        }
        return Ok(out);
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be a 1D non-negative integer array or sequence"
    )))
}

pub(crate) fn extract_1d_i64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<i64>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 1D integer array or sequence"
        )));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i64>>() {
        Ok(arr.as_array().iter().copied().collect())
    } else if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i32>>() {
        Ok(arr.as_array().iter().map(|&v| i64::from(v)).collect())
    } else if let Ok(v) = obj.extract::<Vec<i64>>() {
        Ok(v)
    } else {
        Err(PyTypeError::new_err(format!(
            "{name} must be a 1D integer array or sequence"
        )))
    }
}

fn is_bool_like(elem: &Bound<'_, PyAny>) -> bool {
    if elem.is_instance_of::<PyBool>() {
        return true;
    }
    elem.get_type()
        .name()
        .is_ok_and(|n| matches!(n.to_str(), Ok("bool_" | "bool")))
}

pub(crate) fn extract_1d_bool(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<bool>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 1D boolean array or sequence"
        )));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<bool>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(ndim) = obj.getattr("ndim").and_then(|v| v.extract::<usize>())
        && ndim != 1
    {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 1D boolean array or sequence (got {ndim}D)"
        )));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!("{name} must be a 1D boolean array or sequence"))
    })?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        if !is_bool_like(&elem) {
            return Err(PyTypeError::new_err(format!(
                "{name} entries must be booleans"
            )));
        }
        out.push(elem.extract::<bool>()?);
    }
    Ok(out)
}

pub(crate) fn extract_2d_f64(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(usize, usize, Vec<f64>)> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 2D float array or nested sequence"
        )));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray2<f64>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        return Ok((rows, cols, view.iter().copied().collect()));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray2<f32>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        return Ok((rows, cols, view.iter().map(|&v| f64::from(v)).collect()));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray2<i64>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        return Ok((rows, cols, view.iter().map(|&v| v as f64).collect()));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray2<i32>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        return Ok((rows, cols, view.iter().map(|&v| f64::from(v)).collect()));
    }
    if let Ok(ndim) = obj.getattr("ndim").and_then(|v| v.extract::<usize>())
        && ndim != 2
    {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 2D float array or nested sequence (got {ndim}D)"
        )));
    }
    let outer = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name} must be a 2D float array or nested sequence"
        ))
    })?;
    let mut rows = 0usize;
    let mut cols: Option<usize> = None;
    let mut flat = Vec::new();
    for (r_idx, row_item) in outer.enumerate() {
        let row_obj = row_item?;
        if row_obj.is_instance_of::<PyString>() || row_obj.is_instance_of::<PyBytes>() {
            return Err(PyTypeError::new_err(format!(
                "{name}[{r_idx}] must be a numeric sequence"
            )));
        }
        let inner = row_obj.try_iter().map_err(|_| {
            PyValueError::new_err(format!(
                "{name} must be a 2D float array or nested sequence"
            ))
        })?;
        let mut row_len = 0usize;
        for elem_item in inner {
            let elem = elem_item?;
            if elem.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(format!(
                    "{name} entries must be floats, not bool"
                )));
            }
            let val: f64 = elem.extract().map_err(|_| {
                PyTypeError::new_err(format!("{name} entries must be numeric floats"))
            })?;
            flat.push(val);
            row_len += 1;
        }
        match cols {
            None => cols = Some(row_len),
            Some(expected) if expected != row_len => {
                return Err(PyValueError::new_err(format!(
                    "{name} has ragged row {r_idx}: length {row_len} != expected {expected}"
                )));
            }
            Some(_) => {}
        }
        rows += 1;
    }
    Ok((rows, cols.unwrap_or(0), flat))
}

pub(crate) fn extract_2d_bool(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(usize, usize, Vec<bool>)> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 2D boolean array or nested sequence"
        )));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray2<bool>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        return Ok((rows, cols, view.iter().copied().collect()));
    }
    if let Ok(ndim) = obj.getattr("ndim").and_then(|v| v.extract::<usize>())
        && ndim != 2
    {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 2D boolean array or nested sequence (got {ndim}D)"
        )));
    }
    let outer = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name} must be a 2D boolean array or nested sequence"
        ))
    })?;
    let mut rows = 0usize;
    let mut cols: Option<usize> = None;
    let mut flat = Vec::new();
    for (r_idx, row_item) in outer.enumerate() {
        let row_obj = row_item?;
        if row_obj.is_instance_of::<PyString>() || row_obj.is_instance_of::<PyBytes>() {
            return Err(PyTypeError::new_err(format!(
                "{name}[{r_idx}] must be a boolean sequence"
            )));
        }
        let inner = row_obj.try_iter().map_err(|_| {
            PyValueError::new_err(format!(
                "{name} must be a 2D boolean array or nested sequence"
            ))
        })?;
        let mut row_len = 0usize;
        for elem_item in inner {
            let elem = elem_item?;
            if !is_bool_like(&elem) {
                return Err(PyTypeError::new_err(format!(
                    "{name} entries must be booleans"
                )));
            }
            flat.push(elem.extract::<bool>()?);
            row_len += 1;
        }
        match cols {
            None => cols = Some(row_len),
            Some(expected) if expected != row_len => {
                return Err(PyValueError::new_err(format!(
                    "{name} has ragged row {r_idx}: length {row_len} != expected {expected}"
                )));
            }
            Some(_) => {}
        }
        rows += 1;
    }
    Ok((rows, cols.unwrap_or(0), flat))
}
