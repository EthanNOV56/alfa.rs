//! Zero-copy Arrow C Data Interface bridge (`__arrow_c_stream__` / `__arrow_c_schema__`)
//! using `arrow = { version = "60", features = ["ffi"] }` and `PyCapsule`.
//!
//! Exports Rust `arrow::record_batch::RecordBatch` objects to Polars (`polars.DataFrame`)
//! and Pandas (`pyarrow.table(...).to_pandas()`, with Polars and pure-Pandas fallbacks
//! if `pyarrow` is absent), and imports any Python DataFrame / Arrow object
//! (Polars `DataFrame`/`LazyFrame`, PyArrow `Table`/`RecordBatch`, DuckDB, Pandas)
//! zero-copy via the standard Arrow PyCapsule Interface (`__arrow_c_stream__`).

use arrow::array::{
    Array, ArrayRef, BooleanArray, BooleanBuilder, Float64Array, Float64Builder, Int64Array,
    Int64Builder, StringArray, StringBuilder,
};
use arrow::compute::concat_batches;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::ffi::FFI_ArrowSchema;
use arrow::ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader};
use arrow::record_batch::{RecordBatch, RecordBatchIterator, RecordBatchReader};
use pyo3::exceptions::{
    PyMemoryError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyCapsule, PyDict, PyFloat, PyInt, PyList};

const MAX_ARROW_IMPORT_BYTES: usize = 2 * 1024 * 1024 * 1024;
const MAX_ARROW_IMPORT_ROWS: usize = 200_000_000;

/// Internal Arrow PyCapsule Interface stream producer (not registered on `_core`).
///
/// Implements the standard Arrow PyCapsule Interface (`__arrow_c_stream__` and
/// `__arrow_c_schema__`), consumed zero-copy by Polars, PyArrow, DuckDB, and Pandas.
#[pyclass(name = "_ArrowStreamExport")]
struct ArrowStreamExport {
    schema: std::sync::Arc<Schema>,
    batches: Vec<RecordBatch>,
}

impl ArrowStreamExport {
    fn from_single(batch: RecordBatch) -> Self {
        let schema = batch.schema();
        Self {
            schema,
            batches: vec![batch],
        }
    }

    fn from_batches(schema: std::sync::Arc<Schema>, batches: Vec<RecordBatch>) -> Self {
        Self { schema, batches }
    }
}

#[pymethods]
impl ArrowStreamExport {
    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        let ffi_schema = FFI_ArrowSchema::try_from(self.schema.as_ref())
            .map_err(|e| PyRuntimeError::new_err(format!("Arrow FFI schema export failed: {e}")))?;
        PyCapsule::new_with_value(py, ffi_schema, c"arrow_schema")
    }

    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        if requested_schema.is_some() {
            return Err(PyNotImplementedError::new_err(
                "ArrowStreamExport does not support requested_schema casting",
            ));
        }
        let schema = std::sync::Arc::clone(&self.schema);
        let iter = self.batches.clone().into_iter().map(Ok);
        let reader = RecordBatchIterator::new(iter, schema);
        let stream = FFI_ArrowArrayStream::new(Box::new(reader));
        PyCapsule::new_with_value(py, stream, c"arrow_array_stream")
    }

    fn __repr__(&self) -> String {
        let rows: usize = self.batches.iter().map(RecordBatch::num_rows).sum();
        format!(
            "_ArrowStreamExport(batches={}, rows={}, cols={})",
            self.batches.len(),
            rows,
            self.schema.fields().len()
        )
    }
}

/// Consume a Python object implementing `__arrow_c_stream__` zero-copy into a Rust `RecordBatch`.
fn import_from_arrow_c_stream(obj: &Bound<'_, PyAny>) -> PyResult<Option<RecordBatch>> {
    if !obj.hasattr("__arrow_c_stream__")? {
        return Ok(None);
    }
    let py = obj.py();
    let capsule_any = obj.call_method0("__arrow_c_stream__")?;
    let capsule = capsule_any
        .cast::<PyCapsule>()
        .map_err(|_| PyTypeError::new_err("__arrow_c_stream__() did not return a PyCapsule"))?;
    let ptr = capsule
        .pointer_checked(Some(c"arrow_array_stream"))
        .map_err(|e| PyRuntimeError::new_err(format!("invalid arrow_array_stream PyCapsule: {e}")))?
        .cast::<FFI_ArrowArrayStream>();
    if !ptr.is_aligned() {
        return Err(PyValueError::new_err(
            "arrow_array_stream PyCapsule pointer is misaligned for FFI_ArrowArrayStream",
        ));
    }

    #[allow(
        unsafe_code,
        reason = "Arrow C Stream PyCapsule ABI requires ptr::replace ownership transfer after pointer_checked and alignment validation"
    )]
    // SAFETY: Required by the Arrow C Stream PyCapsule ABI specification.
    // `pointer_checked(Some(c"arrow_array_stream"))` verified both non-null pointer and exact
    // capsule name, and `ptr.is_aligned()` verified alignment for `FFI_ArrowArrayStream`.
    // Moving the `FFI_ArrowArrayStream` out via `ptr::replace(..., empty())` transfers
    // ownership to `RecordBatchStreamReader` and sets the capsule's `release` callback to NULL
    // so Python GC performs a safe no-op without double-freeing.
    let ffi_stream = unsafe { std::ptr::replace(ptr.as_ptr(), FFI_ArrowArrayStream::empty()) };

    let reader = RecordBatchStreamReader::try_new(ffi_stream)
        .map_err(|e| PyRuntimeError::new_err(format!("Arrow C stream reader init failed: {e}")))?;
    let schema = reader.schema();
    let mut batches: Vec<RecordBatch> = Vec::new();
    let mut total_rows: usize = 0;
    let mut total_bytes: usize = 0;
    for res in reader {
        py.check_signals()?;
        let b = res.map_err(|e| {
            PyRuntimeError::new_err(format!("Arrow C stream batch read failed: {e}"))
        })?;
        if b.num_rows() > 0 {
            total_rows = total_rows.checked_add(b.num_rows()).ok_or_else(|| {
                PyMemoryError::new_err("Arrow C stream import row count overflow")
            })?;
            if total_rows > MAX_ARROW_IMPORT_ROWS {
                return Err(PyMemoryError::new_err(format!(
                    "Arrow C stream import exceeds maximum row limit ({total_rows} > {MAX_ARROW_IMPORT_ROWS})"
                )));
            }
            let batch_bytes = b.get_array_memory_size();
            total_bytes = total_bytes.checked_add(batch_bytes).ok_or_else(|| {
                PyMemoryError::new_err("Arrow C stream import byte size overflow")
            })?;
            if total_bytes > MAX_ARROW_IMPORT_BYTES {
                return Err(PyMemoryError::new_err(format!(
                    "Arrow C stream import exceeds maximum memory limit ({total_bytes} > {MAX_ARROW_IMPORT_BYTES} bytes)"
                )));
            }
            batches.push(b);
        }
    }
    if batches.is_empty() {
        Ok(Some(RecordBatch::new_empty(schema)))
    } else if batches.len() == 1 {
        Ok(batches.into_iter().next())
    } else {
        py.check_signals()?;
        let merged = concat_batches(&schema, &batches).map_err(|e| {
            PyRuntimeError::new_err(format!("Arrow C stream batch concat failed: {e}"))
        })?;
        Ok(Some(merged))
    }
}

/// Pure-Python column-wise fallback for Pandas DataFrames when neither `__arrow_c_stream__`
/// nor `pyarrow`/`polars` is available.
fn pandas_columns_fallback(obj: &Bound<'_, PyAny>) -> PyResult<RecordBatch> {
    let cols_attr = obj.getattr("columns")?;
    let mut fields: Vec<Field> = Vec::new();
    let mut arrays: Vec<ArrayRef> = Vec::new();

    for col_name_any in cols_attr.try_iter()? {
        let col_name = col_name_any?.str()?.to_string();
        let series = obj.get_item(col_name.as_str())?;
        let py_vals: Vec<Bound<'_, PyAny>> = series
            .call_method0("tolist")?
            .try_iter()?
            .collect::<PyResult<Vec<_>>>()?;
        let n = py_vals.len();

        // Classify column type from first non-null / non-NaN element
        let mut has_str = false;
        let mut has_float = false;
        let mut has_int = false;
        let mut has_bool = false;
        for v in &py_vals {
            if v.is_none() {
                continue;
            }
            if v.is_instance_of::<PyBool>() {
                has_bool = true;
            } else if v.is_instance_of::<PyInt>() {
                has_int = true;
            } else if v.is_instance_of::<PyFloat>() {
                has_float = true;
            } else {
                has_str = true;
                break;
            }
        }

        let arr: ArrayRef = if has_str {
            let mut b = StringBuilder::with_capacity(n, n * 10);
            for v in &py_vals {
                if v.is_none() {
                    b.append_null();
                } else {
                    b.append_value(v.str()?.to_str()?);
                }
            }
            std::sync::Arc::new(b.finish())
        } else if has_float {
            let mut b = Float64Builder::with_capacity(n);
            for v in &py_vals {
                if v.is_none() {
                    b.append_null();
                } else {
                    let f: f64 = v.extract()?;
                    if f.is_nan() {
                        b.append_null();
                    } else {
                        b.append_value(f);
                    }
                }
            }
            std::sync::Arc::new(b.finish())
        } else if has_int {
            let mut b = Int64Builder::with_capacity(n);
            for v in &py_vals {
                if v.is_none() {
                    b.append_null();
                } else {
                    b.append_value(v.extract::<i64>()?);
                }
            }
            std::sync::Arc::new(b.finish())
        } else if has_bool {
            let mut b = BooleanBuilder::with_capacity(n);
            for v in &py_vals {
                if v.is_none() {
                    b.append_null();
                } else {
                    b.append_value(v.extract::<bool>()?);
                }
            }
            std::sync::Arc::new(b.finish())
        } else {
            let mut b = Float64Builder::with_capacity(n);
            for _ in 0..n {
                b.append_null();
            }
            std::sync::Arc::new(b.finish())
        };

        fields.push(Field::new(col_name, arr.data_type().clone(), true));
        arrays.push(arr);
    }

    let schema = std::sync::Arc::new(Schema::new(fields));
    if arrays.is_empty() {
        return Ok(RecordBatch::new_empty(schema));
    }
    RecordBatch::try_new(schema, arrays)
        .map_err(|e| PyRuntimeError::new_err(format!("Pandas fallback RecordBatch failed: {e}")))
}

/// Import any Python DataFrame or Arrow object (Polars `DataFrame`/`LazyFrame`,
/// PyArrow `Table`/`RecordBatch`, DuckDB, Pandas `DataFrame`) into a Rust `RecordBatch`.
///
/// Uses the zero-copy Arrow PyCapsule Interface (`__arrow_c_stream__`) first, falling back
/// cleanly to `.to_arrow()`, `pyarrow.Table.from_pandas`, `polars.from_pandas`, or
/// column-wise extraction for older Pandas. Rejects non-DataFrame objects with `TypeError`.
pub(crate) fn py_to_record_batch(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<RecordBatch> {
    // 1) Direct Arrow PyCapsule Interface (Polars DataFrame, PyArrow Table/RecordBatch, DuckDB, Pandas >= 2.2)
    if let Some(batch) = import_from_arrow_c_stream(obj)? {
        return Ok(batch);
    }

    // 2) Polars LazyFrame (`.collect()` -> `__arrow_c_stream__`)
    if let Ok(mod_name) = obj.get_type().module()
        && mod_name.to_str().unwrap_or("").starts_with("polars")
        && obj.hasattr("collect")?
    {
        let collected = obj.call_method0("collect")?;
        if let Some(batch) = import_from_arrow_c_stream(&collected)? {
            return Ok(batch);
        }
    }

    // 3) Objects exposing `.to_arrow()`
    if obj.hasattr("to_arrow")? {
        let to_arrow = obj.getattr("to_arrow")?;
        if to_arrow.is_callable() {
            let arrow_obj = to_arrow.call0()?;
            if let Some(batch) = import_from_arrow_c_stream(&arrow_obj)? {
                return Ok(batch);
            }
        }
    }

    // 4) Pandas DataFrame fallback (objects with `.columns` and `.to_dict`)
    if obj.hasattr("columns")? && obj.hasattr("to_dict")? {
        if let Ok(pa) = PyModule::import(py, "pyarrow")
            && let Ok(table_cls) = pa.getattr("Table")
            && let Ok(tbl) = table_cls.call_method1("from_pandas", (obj,))
            && let Some(batch) = import_from_arrow_c_stream(&tbl)?
        {
            return Ok(batch);
        }
        if let Ok(pl) = PyModule::import(py, "polars")
            && let Ok(df) = pl.call_method1("from_pandas", (obj,))
            && let Some(batch) = import_from_arrow_c_stream(&df)?
        {
            return Ok(batch);
        }
        return pandas_columns_fallback(obj);
    }

    let ty = obj
        .get_type()
        .name()
        .map(|s| s.to_string())
        .unwrap_or_else(|_| "unknown".to_string());
    Err(PyTypeError::new_err(format!(
        "expected a polars.DataFrame, pyarrow.Table, or pandas.DataFrame (got {ty})"
    )))
}

/// Convert a Rust `RecordBatch` into a `polars.DataFrame` via the Arrow C Stream Interface.
pub(crate) fn record_batch_to_polars<'py>(
    py: Python<'py>,
    batch: RecordBatch,
) -> PyResult<Bound<'py, PyAny>> {
    let polars = PyModule::import(py, "polars")?;
    let exporter = Bound::new(py, ArrowStreamExport::from_single(batch))?;
    polars.getattr("DataFrame")?.call1((exporter,))
}

/// Export zero-copy multi-batch Arrow `RecordBatch` stream into a `pyarrow.Table`,
/// `polars.DataFrame`, or `pandas.DataFrame` via the Arrow C Stream PyCapsule Interface.
pub(crate) fn record_batches_to_format<'py>(
    py: Python<'py>,
    schema: std::sync::Arc<Schema>,
    batches: Vec<RecordBatch>,
    as_format: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let exporter = Bound::new(py, ArrowStreamExport::from_batches(schema, batches))?;
    match as_format {
        "pyarrow" | "arrow" => {
            let pa = PyModule::import(py, "pyarrow")?;
            pa.call_method1("table", (&exporter,))
        }
        "polars" => {
            let pl = PyModule::import(py, "polars")?;
            pl.getattr("DataFrame")?.call1((&exporter,))
        }
        "pandas" => {
            if let Ok(pa) = PyModule::import(py, "pyarrow") {
                let table = pa.call_method1("table", (&exporter,))?;
                return table.call_method0("to_pandas");
            }
            let pl = PyModule::import(py, "polars")?;
            let df = pl.getattr("DataFrame")?.call1((&exporter,))?;
            df.call_method0("to_pandas")
        }
        other => Err(PyValueError::new_err(format!(
            "unknown as_format {other:?} (expected 'pyarrow', 'polars', or 'pandas')"
        ))),
    }
}

/// Convert a Rust `RecordBatch` into a `pandas.DataFrame` via PyArrow (zero-copy C Stream)
/// with automatic Polars and pure-Pandas fallbacks when `pyarrow` is not installed.
pub(crate) fn record_batch_to_pandas<'py>(
    py: Python<'py>,
    batch: RecordBatch,
) -> PyResult<Bound<'py, PyAny>> {
    let exporter = Bound::new(py, ArrowStreamExport::from_single(batch.clone()))?;
    if let Ok(pa) = PyModule::import(py, "pyarrow") {
        let table = pa.call_method1("table", (&exporter,))?;
        return table.call_method0("to_pandas");
    }
    if let Ok(polars) = PyModule::import(py, "polars") {
        let df = polars.getattr("DataFrame")?.call1((exporter,))?;
        return df.call_method0("to_pandas");
    }
    record_batch_to_pandas_dict_fallback(py, &batch)
}

fn record_batch_to_pandas_dict_fallback<'py>(
    py: Python<'py>,
    batch: &RecordBatch,
) -> PyResult<Bound<'py, PyAny>> {
    let pandas = PyModule::import(py, "pandas")?;
    let schema = batch.schema();
    let cols = PyDict::new(py);
    let col_names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    for (idx, field) in schema.fields().iter().enumerate() {
        let arr = batch.column(idx);
        let values = PyList::empty(py);
        match field.data_type() {
            DataType::Utf8 => {
                let a = arr
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .ok_or_else(|| PyRuntimeError::new_err("expected Utf8 array"))?;
                for i in 0..a.len() {
                    if a.is_null(i) {
                        values.append(py.None())?;
                    } else {
                        values.append(a.value(i))?;
                    }
                }
            }
            DataType::Float64 => {
                let a = arr
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| PyRuntimeError::new_err("expected Float64 array"))?;
                for i in 0..a.len() {
                    if a.is_null(i) {
                        values.append(py.None())?;
                    } else {
                        values.append(a.value(i))?;
                    }
                }
            }
            DataType::Int64 => {
                let a = arr
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| PyRuntimeError::new_err("expected Int64 array"))?;
                for i in 0..a.len() {
                    if a.is_null(i) {
                        values.append(py.None())?;
                    } else {
                        values.append(a.value(i))?;
                    }
                }
            }
            DataType::Boolean => {
                let a = arr
                    .as_any()
                    .downcast_ref::<BooleanArray>()
                    .ok_or_else(|| PyRuntimeError::new_err("expected Boolean array"))?;
                for i in 0..a.len() {
                    if a.is_null(i) {
                        values.append(py.None())?;
                    } else {
                        values.append(a.value(i))?;
                    }
                }
            }
            other => {
                return Err(PyRuntimeError::new_err(format!(
                    "unsupported Arrow column type in pandas fallback: {other:?}"
                )));
            }
        }
        cols.set_item(field.name().as_str(), values)?;
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("columns", col_names)?;
    pandas.getattr("DataFrame")?.call((cols,), Some(&kwargs))
}
