//! Native Rust PyO3 surface for declarative research pipelines, physical
//! future-truncation PIT auditing, multi-pipeline batch comparisons, live
//! inference (`lag_sessions = 0`), and chronological pseudo-production replay
//! (`LinearSpec`, `LgbmSpec`, `OnlineExpertSpec`, `BlendSpec`, `Pipeline`,
//! `PipelineRun`, `PipelineComparison`, `LivePrediction`, `PseudoProdResult`,
//! `TruncationAuditReport`).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use arrow::array::{Array, ArrayRef, Float64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use chrono::{Datelike, NaiveDate};
use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyDate, PyDict, PyFloat, PyInt, PyList, PyModule, PyString, PyTuple, PyType,
};
use serde_json::{Map, Value};

use alfars_data::DataError;
use alfars_data::dataspec::{ColumnData, UniverseSpec, naive_date_to_epoch_days};
use alfars_data::parquet_filter::{filter_calendar_parquet_physically, filter_parquet_physically};
use alfars_lab::pipeline::{
    BlendSpec, BlendWeights, LgbmSpec, LinearSpec, ModelSpec, OnlineExpertPipelineSpec,
    PipelineSpec, TruncationAuditReport, TruncationAuditRow, UniverseSpecDto,
    canonical_json_string, canonical_sha256_prefix16, hash_external_factor_tensor,
};

use super::LookaheadError;
use super::arrow_bridge::{record_batch_to_pandas, record_batch_to_polars};
use super::conversions::{
    OptArg, lab_err, naive_date_to_temporal, normalize_naive_date, parse_fee_schedule,
    parse_limit_rule, parse_monotone_constraints_arg, parse_window_pair, unwrap_eval_many_envelope,
};
use super::dataspec::PyUniverseSpec;
use super::factor::PyFactor;
use super::lab::{PyLab, checked_lab};
use super::lab_backtest::default_fee_for_schedule;
use super::lab_direct::{InMemoryLabState, clone_truncated_in_memory_impl};
use super::ns::factor_ops::factor_from_matrix_raw;
use super::opt_spec::{PyBookSpec, PyOptResult};
use super::reports::{PyBacktestComparison, PyExecutionSpec};
use super::trial_ledger::{build_scope_key, map_ledger_err, now_rfc3339};

// ---------------------------------------------------------------------------
// Internal Python <-> JSON / Mapping helpers
// ---------------------------------------------------------------------------

fn py_type_name(obj: &Bound<'_, PyAny>) -> String {
    obj.get_type()
        .name()
        .map(|s| s.to_string())
        .unwrap_or_else(|_| "unknown".to_string())
}

fn is_mapping(obj: &Bound<'_, PyAny>) -> bool {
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

fn mapping_entries<'py>(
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

fn py_to_json_value(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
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

fn json_value_to_py<'py>(py: Python<'py>, val: &Value) -> PyResult<Bound<'py, PyAny>> {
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

fn extract_opt_f64_vec(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f64>>> {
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

fn extract_opt_str_vec(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<String>>> {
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

fn extract_opt_lgbm_params(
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

fn extract_opt_blend_weights(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<BlendWeights>> {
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

fn naive_date_to_py<'py>(py: Python<'py>, d: NaiveDate) -> PyResult<Bound<'py, PyDate>> {
    PyDate::new(py, d.year(), d.month() as u8, d.day() as u8)
}

fn universe_spec_class<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    Ok(py.get_type::<PyUniverseSpec>().into_any())
}

fn extract_universe_spec_dto(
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

fn universe_dto_to_py<'py>(py: Python<'py>, dto: &UniverseSpecDto) -> PyResult<Bound<'py, PyAny>> {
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
        other => PyRuntimeError::new_err(format!("{other:?}")),
    }
}

// ---------------------------------------------------------------------------
// 1. LinearSpec
// ---------------------------------------------------------------------------

const LINEAR_SPEC_FIELDS: [&str; 21] = [
    "model",
    "label",
    "mask",
    "cadence_days",
    "fit_mode",
    "rolling_window_days",
    "purge_gap",
    "alpha",
    "alphas",
    "l1_ratio",
    "cv_folds",
    "positive",
    "fit_intercept",
    "l1_normalize",
    "feature_transform",
    "impute",
    "post_zscore",
    "features",
    "weights",
    "min_feature_weight",
    "max_feature_weight",
];

fn extract_opt_f64_btreemap(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
) -> PyResult<Option<BTreeMap<String, f64>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    let mut out = BTreeMap::new();
    for (k, v) in mapping_entries(val, field)? {
        out.insert(k, v.extract::<f64>()?);
    }
    Ok(Some(out))
}

fn apply_linear_spec_field(
    spec: &mut LinearSpec,
    key: &str,
    val: &Bound<'_, PyAny>,
) -> PyResult<()> {
    match key {
        "model" => spec.model = val.extract()?,
        "label" => spec.label = val.extract()?,
        "mask" => spec.mask = val.extract()?,
        "cadence_days" => spec.cadence_days = val.extract()?,
        "fit_mode" => spec.fit_mode = val.extract()?,
        "rolling_window_days" => spec.rolling_window_days = val.extract()?,
        "purge_gap" => spec.purge_gap = val.extract()?,
        "alpha" => spec.alpha = val.extract()?,
        "alphas" => spec.alphas = extract_opt_f64_vec(Some(val))?,
        "l1_ratio" => spec.l1_ratio = val.extract()?,
        "cv_folds" => spec.cv_folds = val.extract()?,
        "positive" => spec.positive = val.extract()?,
        "fit_intercept" => spec.fit_intercept = val.extract()?,
        "l1_normalize" => spec.l1_normalize = val.extract()?,
        "feature_transform" => spec.feature_transform = val.extract()?,
        "impute" => spec.impute = val.extract()?,
        "post_zscore" => spec.post_zscore = val.extract()?,
        "features" => spec.features = extract_opt_str_vec(Some(val))?,
        "weights" => spec.weights = extract_opt_f64_btreemap(Some(val), "LinearSpec.weights")?,
        "min_feature_weight" => spec.min_feature_weight = val.extract()?,
        "max_feature_weight" => spec.max_feature_weight = val.extract()?,
        _ => {}
    }
    Ok(())
}

/// Declarative walk-forward linear synthesis specification for `lab.strat.research_linear(...)` and `Pipeline(models=...)`.
///
/// Supports regularized cross-sectional models (`ols`, `ridge`, `ridge_cv`, `lasso`, `lasso_cv`,
/// `elastic_net`, `elastic_net_cv`) as well as 0-DOF label-free combinations (`equal_weight` or explicit `weights`).
#[pyclass(name = "LinearSpec", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub struct PyLinearSpec {
    pub(crate) inner: LinearSpec,
}

#[pymethods]
impl PyLinearSpec {
    #[new]
    #[pyo3(signature = (
        model="lasso_cv",
        label=Some("cs_rank_gauss(fwd_ret(vwap, 5))"),
        mask=None,
        cadence_days=20,
        fit_mode="expanding",
        rolling_window_days=None,
        purge_gap=None,
        alpha=None,
        alphas=None,
        l1_ratio=0.5,
        cv_folds=5,
        positive=false,
        fit_intercept=false,
        l1_normalize=false,
        feature_transform="cs_rank",
        impute="zero",
        post_zscore=false,
        features=None,
        weights=None,
        min_feature_weight=None,
        max_feature_weight=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        model: &str,
        label: Option<&str>,
        mask: Option<String>,
        cadence_days: i64,
        fit_mode: &str,
        rolling_window_days: Option<i64>,
        purge_gap: Option<i64>,
        alpha: Option<f64>,
        alphas: Option<&Bound<'_, PyAny>>,
        l1_ratio: f64,
        cv_folds: i64,
        positive: bool,
        fit_intercept: bool,
        l1_normalize: bool,
        feature_transform: &str,
        impute: &str,
        post_zscore: bool,
        features: Option<&Bound<'_, PyAny>>,
        weights: Option<&Bound<'_, PyAny>>,
        min_feature_weight: Option<f64>,
        max_feature_weight: Option<f64>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: LinearSpec {
                model: model.to_string(),
                label: label.map(ToString::to_string),
                mask,
                cadence_days,
                fit_mode: fit_mode.to_string(),
                rolling_window_days,
                purge_gap,
                alpha,
                alphas: extract_opt_f64_vec(alphas)?,
                l1_ratio,
                cv_folds,
                positive,
                fit_intercept,
                l1_normalize,
                feature_transform: feature_transform.to_string(),
                impute: impute.to_string(),
                post_zscore,
                features: extract_opt_str_vec(features)?,
                weights: extract_opt_f64_btreemap(weights, "LinearSpec.weights")?,
                min_feature_weight,
                max_feature_weight,
            },
        })
    }

    #[getter]
    fn model(&self) -> &str {
        &self.inner.model
    }
    #[getter]
    fn label(&self) -> Option<&str> {
        self.inner.label.as_deref()
    }
    #[getter]
    fn mask(&self) -> Option<&str> {
        self.inner.mask.as_deref()
    }
    #[getter]
    fn cadence_days(&self) -> i64 {
        self.inner.cadence_days
    }
    #[getter]
    fn fit_mode(&self) -> &str {
        &self.inner.fit_mode
    }
    #[getter]
    fn rolling_window_days(&self) -> Option<i64> {
        self.inner.rolling_window_days
    }
    #[getter]
    fn purge_gap(&self) -> Option<i64> {
        self.inner.purge_gap
    }
    #[getter]
    fn alpha(&self) -> Option<f64> {
        self.inner.alpha
    }
    #[getter]
    fn alphas<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        match &self.inner.alphas {
            None => Ok(None),
            Some(v) => Ok(Some(PyTuple::new(py, v)?)),
        }
    }
    #[getter]
    fn l1_ratio(&self) -> f64 {
        self.inner.l1_ratio
    }
    #[getter]
    fn cv_folds(&self) -> i64 {
        self.inner.cv_folds
    }
    #[getter]
    fn positive(&self) -> bool {
        self.inner.positive
    }
    #[getter]
    fn fit_intercept(&self) -> bool {
        self.inner.fit_intercept
    }
    #[getter]
    fn l1_normalize(&self) -> bool {
        self.inner.l1_normalize
    }
    #[getter]
    fn feature_transform(&self) -> &str {
        &self.inner.feature_transform
    }
    #[getter]
    fn impute(&self) -> &str {
        &self.inner.impute
    }
    #[getter]
    fn post_zscore(&self) -> bool {
        self.inner.post_zscore
    }
    #[getter]
    fn features<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        match &self.inner.features {
            None => Ok(None),
            Some(v) => Ok(Some(PyTuple::new(py, v)?)),
        }
    }
    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match &self.inner.weights {
            None => Ok(None),
            Some(map) => {
                let d = PyDict::new(py);
                for (k, v) in map {
                    d.set_item(k, *v)?;
                }
                Ok(Some(d))
            }
        }
    }
    #[getter]
    fn min_feature_weight(&self) -> Option<f64> {
        self.inner.min_feature_weight
    }
    #[getter]
    fn max_feature_weight(&self) -> Option<f64> {
        self.inner.max_feature_weight
    }

    pub(crate) fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("kind", "linear")?;
        d.set_item("model", self.inner.model.as_str())?;
        d.set_item("label", self.inner.label.as_deref())?;
        d.set_item("mask", self.inner.mask.as_deref())?;
        d.set_item("cadence_days", self.inner.cadence_days)?;
        d.set_item("fit_mode", self.inner.fit_mode.as_str())?;
        d.set_item("rolling_window_days", self.inner.rolling_window_days)?;
        d.set_item("purge_gap", self.inner.purge_gap)?;
        d.set_item("alpha", self.inner.alpha)?;
        match &self.inner.alphas {
            None => d.set_item("alphas", py.None())?,
            Some(v) => d.set_item("alphas", PyList::new(py, v)?)?,
        }
        d.set_item("l1_ratio", self.inner.l1_ratio)?;
        d.set_item("cv_folds", self.inner.cv_folds)?;
        d.set_item("positive", self.inner.positive)?;
        d.set_item("fit_intercept", self.inner.fit_intercept)?;
        d.set_item("l1_normalize", self.inner.l1_normalize)?;
        d.set_item("feature_transform", self.inner.feature_transform.as_str())?;
        d.set_item("impute", self.inner.impute.as_str())?;
        d.set_item("post_zscore", self.inner.post_zscore)?;
        match &self.inner.features {
            None => d.set_item("features", py.None())?,
            Some(v) => d.set_item("features", PyList::new(py, v)?)?,
        }
        match &self.inner.weights {
            None => d.set_item("weights", py.None())?,
            Some(map) => {
                let wd = PyDict::new(py);
                for (k, v) in map {
                    wd.set_item(k, *v)?;
                }
                d.set_item("weights", wd)?;
            }
        }
        d.set_item("min_feature_weight", self.inner.min_feature_weight)?;
        d.set_item("max_feature_weight", self.inner.max_feature_weight)?;
        Ok(d)
    }

    #[classmethod]
    pub(crate) fn from_dict(_cls: &Bound<'_, PyType>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let entries = mapping_entries(data, "LinearSpec.from_dict()")?;
        let mut spec = LinearSpec::default();
        let mut unknown = BTreeSet::new();
        for (k, _) in &entries {
            if k != "kind" && !LINEAR_SPEC_FIELDS.contains(&k.as_str()) {
                unknown.insert(k.clone());
            }
        }
        if !unknown.is_empty() {
            let list: Vec<String> = unknown.into_iter().collect();
            return Err(PyTypeError::new_err(format!(
                "LinearSpec.from_dict() got unexpected field(s): {list:?}"
            )));
        }
        for (k, v) in entries {
            if k != "kind" {
                apply_linear_spec_field(&mut spec, &k, &v)?;
            }
        }
        Ok(Self { inner: spec })
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other_spec) = other.extract::<PyRef<'_, PyLinearSpec>>() else {
            return Ok(py.NotImplemented());
        };
        match op {
            CompareOp::Eq => Ok((self.inner == other_spec.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            CompareOp::Ne => Ok((self.inner != other_spec.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "LinearSpec(model={:?}, label={:?}, cadence_days={}, fit_mode={:?}, feature_transform={:?}, post_zscore={})",
            self.inner.model,
            self.inner.label,
            self.inner.cadence_days,
            self.inner.fit_mode,
            self.inner.feature_transform,
            if self.inner.post_zscore {
                "True"
            } else {
                "False"
            },
        )
    }
}

// ---------------------------------------------------------------------------
// 2. LgbmSpec
// ---------------------------------------------------------------------------

const LGBM_MONOTONE_KEY: &str = "monotone_constraints";

const LGBM_SPEC_FIELDS: [&str; 13] = [
    "label",
    "mask",
    "cadence_days",
    "n_estimators",
    "fit_mode",
    "rolling_window_days",
    "purge_gap",
    "lgbm_params",
    "feature_transform",
    "post_zscore",
    "include_model_text",
    "features",
    "monotone_constraints",
];

fn parse_monotone_from_json_value(
    val: &Value,
) -> PyResult<(Option<BTreeMap<String, i8>>, Option<Vec<i8>>)> {
    match val {
        Value::Null => Ok((None, None)),
        Value::Object(obj) => {
            let mut map = BTreeMap::new();
            for (k, v) in obj {
                let raw = v.as_i64().ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "monotone_constraints[{k:?}] must be an integer in {{-1, 0, 1}} (got {v})"
                    ))
                })?;
                if raw != -1 && raw != 0 && raw != 1 {
                    return Err(PyValueError::new_err(format!(
                        "monotone_constraints[{k:?}] must be -1, 0, or 1 (got {raw})"
                    )));
                }
                map.insert(k.clone(), raw as i8);
            }
            Ok((Some(map), None))
        }
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for (i, v) in arr.iter().enumerate() {
                let raw = v.as_i64().ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "monotone_constraints[{i}] must be an integer in {{-1, 0, 1}} (got {v})"
                    ))
                })?;
                if raw != -1 && raw != 0 && raw != 1 {
                    return Err(PyValueError::new_err(format!(
                        "monotone_constraints[{i}] must be -1, 0, or 1 (got {raw})"
                    )));
                }
                out.push(raw as i8);
            }
            Ok((None, Some(out)))
        }
        Value::String(s) => {
            let trimmed = s
                .trim()
                .trim_start_matches(['[', '('])
                .trim_end_matches([']', ')'])
                .trim();
            if trimmed.is_empty() {
                return Ok((None, None));
            }
            let mut out = Vec::new();
            for part in trimmed.split(',') {
                let raw: i64 = part.trim().parse().map_err(|_| {
                    PyValueError::new_err(format!(
                        "monotone_constraints string entry {part:?} must be -1, 0, or 1"
                    ))
                })?;
                if raw != -1 && raw != 0 && raw != 1 {
                    return Err(PyValueError::new_err(format!(
                        "monotone_constraints value must be -1, 0, or 1 (got {raw})"
                    )));
                }
                out.push(raw as i8);
            }
            Ok((None, Some(out)))
        }
        other => Err(PyValueError::new_err(format!(
            "monotone_constraints must be a mapping or sequence of -1/0/1 (got {other})"
        ))),
    }
}

fn monotone_to_json_value(
    mc_map: Option<BTreeMap<String, i8>>,
    mc_vec: Option<Vec<i8>>,
) -> Option<Value> {
    if let Some(map) = mc_map {
        let mut obj = Map::new();
        for (k, v) in map {
            obj.insert(k, Value::Number((v as i64).into()));
        }
        Some(Value::Object(obj))
    } else if let Some(vec) = mc_vec {
        let arr: Vec<Value> = vec
            .into_iter()
            .map(|v| Value::Number((v as i64).into()))
            .collect();
        Some(Value::Array(arr))
    } else {
        None
    }
}

fn extract_lgbm_spec_monotone(
    lg: &LgbmSpec,
) -> PyResult<(Option<BTreeMap<String, i8>>, Option<Vec<i8>>)> {
    match lg
        .lgbm_params
        .as_ref()
        .and_then(|m| m.get(LGBM_MONOTONE_KEY))
    {
        None => Ok((None, None)),
        Some(v) => parse_monotone_from_json_value(v),
    }
}

fn validate_lgbm_spec_monotone_af109(lg: &LgbmSpec, context: &str) -> PyResult<()> {
    let (_, pos_vec) = extract_lgbm_spec_monotone(lg)?;
    if pos_vec.is_some() && lg.features.is_none() {
        return Err(PyValueError::new_err(format!(
            "{context}: positional monotone_constraints requires LgbmSpec.features=[...] to be \
             specified explicitly, or pass a name-keyed dict[str, int] (e.g. {{'feat': 1}}) so \
             AF-109 canonical feature sorting cannot misalign constraints"
        )));
    }
    Ok(())
}

fn lgbm_spec_to_options_params(
    lg: &LgbmSpec,
    feat_names: &[String],
    context: &str,
) -> PyResult<(BTreeMap<String, String>, Option<BTreeMap<String, i8>>)> {
    validate_lgbm_spec_monotone_af109(lg, context)?;
    let (mc_map, mc_vec) = extract_lgbm_spec_monotone(lg)?;
    let mut params = json_lgbm_params_to_string_map(lg.lgbm_params.as_ref());
    params.remove(LGBM_MONOTONE_KEY);
    if let Some(map) = mc_map {
        Ok((params, Some(map)))
    } else if let Some(vec) = mc_vec {
        if vec.len() != feat_names.len() {
            return Err(PyValueError::new_err(format!(
                "{context}: monotone_constraints length {} != feature count {}",
                vec.len(),
                feat_names.len()
            )));
        }
        let csv = vec.iter().map(i8::to_string).collect::<Vec<_>>().join(",");
        params.insert(LGBM_MONOTONE_KEY.to_string(), csv);
        Ok((params, None))
    } else {
        Ok((params, None))
    }
}

fn apply_lgbm_spec_field(spec: &mut LgbmSpec, key: &str, val: &Bound<'_, PyAny>) -> PyResult<()> {
    match key {
        "label" => spec.label = val.extract()?,
        "mask" => spec.mask = val.extract()?,
        "cadence_days" => spec.cadence_days = val.extract()?,
        "n_estimators" => spec.n_estimators = val.extract()?,
        "fit_mode" => spec.fit_mode = val.extract()?,
        "rolling_window_days" => spec.rolling_window_days = val.extract()?,
        "purge_gap" => spec.purge_gap = val.extract()?,
        "lgbm_params" => {
            let existing_mc = spec
                .lgbm_params
                .as_ref()
                .and_then(|m| m.get(LGBM_MONOTONE_KEY))
                .cloned();
            let mut next = extract_opt_lgbm_params(Some(val))?.unwrap_or_default();
            if let Some(inner_mc) = next.get(LGBM_MONOTONE_KEY).cloned() {
                if !inner_mc.is_null() && existing_mc.is_some() {
                    return Err(PyValueError::new_err(
                        "pass monotone_constraints either via monotone_constraints= or lgbm_params['monotone_constraints'], not both",
                    ));
                }
                if inner_mc.is_null() {
                    next.remove(LGBM_MONOTONE_KEY);
                } else {
                    let (mm, mv) = parse_monotone_from_json_value(&inner_mc)?;
                    if let Some(canon) = monotone_to_json_value(mm, mv) {
                        next.insert(LGBM_MONOTONE_KEY.to_string(), canon);
                    } else {
                        next.remove(LGBM_MONOTONE_KEY);
                    }
                }
            }
            if let Some(mc) = existing_mc {
                next.entry(LGBM_MONOTONE_KEY.to_string()).or_insert(mc);
            }
            spec.lgbm_params = (!next.is_empty()).then_some(next);
        }
        "monotone_constraints" => {
            if !val.is_none() {
                let (mm, mv) = parse_monotone_constraints_arg(Some(val))?;
                if let Some(canon) = monotone_to_json_value(mm, mv) {
                    let mut map = spec.lgbm_params.take().unwrap_or_default();
                    if map.get(LGBM_MONOTONE_KEY).is_some_and(|v| !v.is_null()) {
                        return Err(PyValueError::new_err(
                            "pass monotone_constraints either via monotone_constraints= or lgbm_params['monotone_constraints'], not both",
                        ));
                    }
                    map.insert(LGBM_MONOTONE_KEY.to_string(), canon);
                    spec.lgbm_params = Some(map);
                }
            }
        }
        "feature_transform" => spec.feature_transform = val.extract()?,
        "post_zscore" => spec.post_zscore = val.extract()?,
        "include_model_text" => spec.include_model_text = val.extract()?,
        "features" => spec.features = extract_opt_str_vec(Some(val))?,
        _ => {}
    }
    Ok(())
}

/// Declarative walk-forward LightGBM specification for `lab.strat.research_lgbm(...)` and `Pipeline(models=...)`.
///
/// Captures label expression, PIT universe mask, refit cadence, tree count, rolling/expanding fit mode,
/// purge gap, optional LightGBM parameter overrides, optional `monotone_constraints` (`AF-133`),
/// and feature cross-sectional transforms.
#[pyclass(name = "LgbmSpec", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub struct PyLgbmSpec {
    pub(crate) inner: LgbmSpec,
}

#[pymethods]
impl PyLgbmSpec {
    #[new]
    #[pyo3(signature = (
        label=None,
        mask=None,
        cadence_days=20,
        n_estimators=64,
        fit_mode="expanding",
        rolling_window_days=None,
        purge_gap=None,
        lgbm_params=None,
        feature_transform="none",
        post_zscore=false,
        include_model_text=false,
        features=None,
        monotone_constraints=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        label: Option<String>,
        mask: Option<String>,
        cadence_days: i64,
        n_estimators: i64,
        fit_mode: &str,
        rolling_window_days: Option<i64>,
        purge_gap: Option<i64>,
        lgbm_params: Option<&Bound<'_, PyAny>>,
        feature_transform: &str,
        post_zscore: bool,
        include_model_text: bool,
        features: Option<&Bound<'_, PyAny>>,
        monotone_constraints: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut params_map = extract_opt_lgbm_params(lgbm_params)?.unwrap_or_default();
        let (mc_map, mc_vec) = parse_monotone_constraints_arg(monotone_constraints)?;
        if let Some(existing) = params_map.get(LGBM_MONOTONE_KEY).cloned() {
            if existing.is_null() {
                params_map.remove(LGBM_MONOTONE_KEY);
            } else if mc_map.is_some() || mc_vec.is_some() {
                return Err(PyValueError::new_err(
                    "pass monotone_constraints either via monotone_constraints= or lgbm_params['monotone_constraints'], not both",
                ));
            } else {
                let (em, ev) = parse_monotone_from_json_value(&existing)?;
                if let Some(canon) = monotone_to_json_value(em, ev) {
                    params_map.insert(LGBM_MONOTONE_KEY.to_string(), canon);
                } else {
                    params_map.remove(LGBM_MONOTONE_KEY);
                }
            }
        }
        if let Some(canon) = monotone_to_json_value(mc_map, mc_vec) {
            params_map.insert(LGBM_MONOTONE_KEY.to_string(), canon);
        }
        Ok(Self {
            inner: LgbmSpec {
                label,
                mask,
                cadence_days,
                n_estimators,
                fit_mode: fit_mode.to_string(),
                rolling_window_days,
                purge_gap,
                lgbm_params: (!params_map.is_empty()).then_some(params_map),
                feature_transform: feature_transform.to_string(),
                post_zscore,
                include_model_text,
                features: extract_opt_str_vec(features)?,
            },
        })
    }

    #[getter]
    fn label(&self) -> Option<&str> {
        self.inner.label.as_deref()
    }
    #[getter]
    fn mask(&self) -> Option<&str> {
        self.inner.mask.as_deref()
    }
    #[getter]
    fn cadence_days(&self) -> i64 {
        self.inner.cadence_days
    }
    #[getter]
    fn n_estimators(&self) -> i64 {
        self.inner.n_estimators
    }
    #[getter]
    fn fit_mode(&self) -> &str {
        &self.inner.fit_mode
    }
    #[getter]
    fn rolling_window_days(&self) -> Option<i64> {
        self.inner.rolling_window_days
    }
    #[getter]
    fn purge_gap(&self) -> Option<i64> {
        self.inner.purge_gap
    }
    #[getter]
    fn lgbm_params<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match &self.inner.lgbm_params {
            None => Ok(None),
            Some(map) => {
                let d = PyDict::new(py);
                for (k, v) in map {
                    if k != LGBM_MONOTONE_KEY {
                        d.set_item(k, json_value_to_py(py, v)?)?;
                    }
                }
                if d.is_empty() { Ok(None) } else { Ok(Some(d)) }
            }
        }
    }
    #[getter]
    fn monotone_constraints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let (mc_map, mc_vec) = extract_lgbm_spec_monotone(&self.inner)?;
        if let Some(map) = mc_map {
            let d = PyDict::new(py);
            for (k, v) in map {
                d.set_item(k, v)?;
            }
            Ok(d.into_any())
        } else if let Some(vec) = mc_vec {
            Ok(PyTuple::new(py, vec)?.into_any())
        } else {
            Ok(py.None().into_bound(py))
        }
    }
    #[getter]
    fn feature_transform(&self) -> &str {
        &self.inner.feature_transform
    }
    #[getter]
    fn post_zscore(&self) -> bool {
        self.inner.post_zscore
    }
    #[getter]
    fn include_model_text(&self) -> bool {
        self.inner.include_model_text
    }
    #[getter]
    fn features<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        match &self.inner.features {
            None => Ok(None),
            Some(v) => Ok(Some(PyTuple::new(py, v)?)),
        }
    }
    #[getter]
    fn fingerprint(&self) -> String {
        canonical_sha256_prefix16(&self.inner.to_json_value())
    }

    pub(crate) fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("kind", "lgbm")?;
        d.set_item("label", self.inner.label.as_deref())?;
        d.set_item("mask", self.inner.mask.as_deref())?;
        d.set_item("cadence_days", self.inner.cadence_days)?;
        d.set_item("n_estimators", self.inner.n_estimators)?;
        d.set_item("fit_mode", self.inner.fit_mode.as_str())?;
        d.set_item("rolling_window_days", self.inner.rolling_window_days)?;
        d.set_item("purge_gap", self.inner.purge_gap)?;
        match &self.inner.lgbm_params {
            None => d.set_item("lgbm_params", py.None())?,
            Some(map) => {
                let pd = PyDict::new(py);
                for (k, v) in map {
                    if k != LGBM_MONOTONE_KEY {
                        pd.set_item(k, json_value_to_py(py, v)?)?;
                    }
                }
                if pd.is_empty() {
                    d.set_item("lgbm_params", py.None())?;
                } else {
                    d.set_item("lgbm_params", pd)?;
                }
            }
        }
        let (mc_map, mc_vec) = extract_lgbm_spec_monotone(&self.inner)?;
        if let Some(map) = mc_map {
            let md = PyDict::new(py);
            for (k, v) in map {
                md.set_item(k, v)?;
            }
            d.set_item("monotone_constraints", md)?;
        } else if let Some(vec) = mc_vec {
            d.set_item("monotone_constraints", PyList::new(py, vec)?)?;
        } else {
            d.set_item("monotone_constraints", py.None())?;
        }
        d.set_item("feature_transform", self.inner.feature_transform.as_str())?;
        d.set_item("post_zscore", self.inner.post_zscore)?;
        d.set_item("include_model_text", self.inner.include_model_text)?;
        match &self.inner.features {
            None => d.set_item("features", py.None())?,
            Some(v) => d.set_item("features", PyList::new(py, v)?)?,
        }
        Ok(d)
    }

    #[classmethod]
    pub(crate) fn from_dict(_cls: &Bound<'_, PyType>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let entries = mapping_entries(data, "LgbmSpec.from_dict()")?;
        let mut spec = LgbmSpec::default();
        let mut unknown = BTreeSet::new();
        for (k, _) in &entries {
            if k != "kind" && !LGBM_SPEC_FIELDS.contains(&k.as_str()) {
                unknown.insert(k.clone());
            }
        }
        if !unknown.is_empty() {
            let list: Vec<String> = unknown.into_iter().collect();
            return Err(PyTypeError::new_err(format!(
                "LgbmSpec.from_dict() got unexpected field(s): {list:?}"
            )));
        }
        for (k, v) in entries {
            if k != "kind" {
                apply_lgbm_spec_field(&mut spec, &k, &v)?;
            }
        }
        Ok(Self { inner: spec })
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other_spec) = other.extract::<PyRef<'_, PyLgbmSpec>>() else {
            return Ok(py.NotImplemented());
        };
        match op {
            CompareOp::Eq => Ok((self.inner == other_spec.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            CompareOp::Ne => Ok((self.inner != other_spec.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "LgbmSpec(label={:?}, cadence_days={}, n_estimators={}, fit_mode={:?}, post_zscore={})",
            self.inner.label,
            self.inner.cadence_days,
            self.inner.n_estimators,
            self.inner.fit_mode,
            if self.inner.post_zscore {
                "True"
            } else {
                "False"
            },
        )
    }
}

// ---------------------------------------------------------------------------
// 2b. OnlineExpertSpec (AF-132)
// ---------------------------------------------------------------------------

const ONLINE_EXPERT_SPEC_FIELDS: [&str; 12] = [
    "method",
    "eta",
    "alpha_share",
    "discount",
    "loss",
    "label",
    "mask",
    "purge_gap",
    "min_obs",
    "feature_transform",
    "post_zscore",
    "features",
];

fn default_online_expert_pipeline_spec() -> OnlineExpertPipelineSpec {
    OnlineExpertPipelineSpec {
        method: "fixed_share".to_string(),
        eta: 1.0,
        alpha_share: 0.05,
        discount: 0.98,
        loss: "rank_ic".to_string(),
        label: None,
        mask: None,
        purge_gap: None,
        min_obs: 5,
        feature_transform: "none".to_string(),
        post_zscore: false,
        features: None,
    }
}

fn validate_online_expert_spec(spec: &OnlineExpertPipelineSpec) -> PyResult<()> {
    let parsed_method = alfars_lab::parse_online_expert_method(&spec.method).map_err(lab_err)?;
    let parsed_loss = alfars_lab::parse_online_loss_kind(&spec.loss).map_err(lab_err)?;
    alfars_strat::FeatureTransformKind::parse(&spec.feature_transform)
        .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    let eff_purge = match spec.purge_gap {
        Some(pg) if pg < 1 => {
            return Err(PyValueError::new_err(format!(
                "OnlineExpertSpec.purge_gap must be >= 1 (got {pg})"
            )));
        }
        Some(pg) => pg as usize,
        None => 1,
    };
    let cfg = alfars_strat::OnlineExpertConfig {
        method: parsed_method,
        eta: spec.eta,
        alpha_share: spec.alpha_share,
        discount: spec.discount,
        loss: parsed_loss,
        purge_gap: eff_purge,
        min_obs: spec.min_obs,
        post_zscore: spec.post_zscore,
    };
    cfg.validate()
        .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    Ok(())
}

fn apply_online_expert_spec_field(
    spec: &mut OnlineExpertPipelineSpec,
    key: &str,
    val: &Bound<'_, PyAny>,
) -> PyResult<()> {
    match key {
        "method" => spec.method = val.extract()?,
        "eta" => spec.eta = val.extract()?,
        "alpha_share" => spec.alpha_share = val.extract()?,
        "discount" => spec.discount = val.extract()?,
        "loss" => spec.loss = val.extract()?,
        "label" => spec.label = val.extract()?,
        "mask" => spec.mask = val.extract()?,
        "purge_gap" => spec.purge_gap = val.extract()?,
        "min_obs" => spec.min_obs = val.extract()?,
        "feature_transform" => spec.feature_transform = val.extract()?,
        "post_zscore" => spec.post_zscore = val.extract()?,
        "features" => spec.features = extract_opt_str_vec(Some(val))?,
        _ => {}
    }
    Ok(())
}

/// Declarative strictly causal PIT online expert stacking specification (`Fixed-Share` /
/// `Discounted-MWU`) for `lab.strat.research_online(...)` and `Pipeline(models=...)` (`AF-132`).
#[pyclass(name = "OnlineExpertSpec", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub struct PyOnlineExpertSpec {
    pub(crate) inner: OnlineExpertPipelineSpec,
}

#[pymethods]
impl PyOnlineExpertSpec {
    #[new]
    #[pyo3(signature = (
        method="fixed_share",
        eta=1.0,
        alpha_share=0.05,
        discount=0.98,
        loss="rank_ic",
        label=None,
        mask=None,
        purge_gap=None,
        min_obs=5,
        feature_transform="none",
        post_zscore=false,
        features=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        method: &str,
        eta: f64,
        alpha_share: f64,
        discount: f64,
        loss: &str,
        label: Option<String>,
        mask: Option<String>,
        purge_gap: Option<i64>,
        min_obs: usize,
        feature_transform: &str,
        post_zscore: bool,
        features: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let inner = OnlineExpertPipelineSpec {
            method: method.to_string(),
            eta,
            alpha_share,
            discount,
            loss: loss.to_string(),
            label,
            mask,
            purge_gap,
            min_obs,
            feature_transform: feature_transform.to_string(),
            post_zscore,
            features: extract_opt_str_vec(features)?,
        };
        validate_online_expert_spec(&inner)?;
        Ok(Self { inner })
    }

    #[getter]
    fn method(&self) -> &str {
        &self.inner.method
    }
    #[getter]
    fn eta(&self) -> f64 {
        self.inner.eta
    }
    #[getter]
    fn alpha_share(&self) -> f64 {
        self.inner.alpha_share
    }
    #[getter]
    fn discount(&self) -> f64 {
        self.inner.discount
    }
    #[getter]
    fn loss(&self) -> &str {
        &self.inner.loss
    }
    #[getter]
    fn label(&self) -> Option<&str> {
        self.inner.label.as_deref()
    }
    #[getter]
    fn mask(&self) -> Option<&str> {
        self.inner.mask.as_deref()
    }
    #[getter]
    fn purge_gap(&self) -> Option<i64> {
        self.inner.purge_gap
    }
    #[getter]
    fn min_obs(&self) -> usize {
        self.inner.min_obs
    }
    #[getter]
    fn feature_transform(&self) -> &str {
        &self.inner.feature_transform
    }
    #[getter]
    fn post_zscore(&self) -> bool {
        self.inner.post_zscore
    }
    #[getter]
    fn features<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        match &self.inner.features {
            None => Ok(None),
            Some(v) => Ok(Some(PyTuple::new(py, v)?)),
        }
    }
    #[getter]
    fn fingerprint(&self) -> String {
        self.inner.fingerprint()
    }

    pub(crate) fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("kind", "online_expert")?;
        d.set_item("method", self.inner.method.as_str())?;
        d.set_item("eta", self.inner.eta)?;
        d.set_item("alpha_share", self.inner.alpha_share)?;
        d.set_item("discount", self.inner.discount)?;
        d.set_item("loss", self.inner.loss.as_str())?;
        d.set_item("label", self.inner.label.as_deref())?;
        d.set_item("mask", self.inner.mask.as_deref())?;
        d.set_item("purge_gap", self.inner.purge_gap)?;
        d.set_item("min_obs", self.inner.min_obs)?;
        d.set_item("feature_transform", self.inner.feature_transform.as_str())?;
        d.set_item("post_zscore", self.inner.post_zscore)?;
        match &self.inner.features {
            None => d.set_item("features", py.None())?,
            Some(v) => d.set_item("features", PyList::new(py, v)?)?,
        }
        Ok(d)
    }

    #[classmethod]
    pub(crate) fn from_dict(_cls: &Bound<'_, PyType>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let entries = mapping_entries(data, "OnlineExpertSpec.from_dict()")?;
        let mut spec = default_online_expert_pipeline_spec();
        let mut unknown = BTreeSet::new();
        for (k, _) in &entries {
            if k != "kind" && !ONLINE_EXPERT_SPEC_FIELDS.contains(&k.as_str()) {
                unknown.insert(k.clone());
            }
        }
        if !unknown.is_empty() {
            let list: Vec<String> = unknown.into_iter().collect();
            return Err(PyTypeError::new_err(format!(
                "OnlineExpertSpec.from_dict() got unexpected field(s): {list:?}"
            )));
        }
        for (k, v) in entries {
            if k != "kind" {
                apply_online_expert_spec_field(&mut spec, &k, &v)?;
            }
        }
        validate_online_expert_spec(&spec)?;
        Ok(Self { inner: spec })
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other_spec) = other.extract::<PyRef<'_, PyOnlineExpertSpec>>() else {
            return Ok(py.NotImplemented());
        };
        match op {
            CompareOp::Eq => Ok((self.inner == other_spec.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            CompareOp::Ne => Ok((self.inner != other_spec.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "OnlineExpertSpec(method={:?}, eta={}, alpha_share={}, discount={}, loss={:?}, min_obs={}, post_zscore={})",
            self.inner.method,
            self.inner.eta,
            self.inner.alpha_share,
            self.inner.discount,
            self.inner.loss,
            self.inner.min_obs,
            if self.inner.post_zscore {
                "True"
            } else {
                "False"
            },
        )
    }
}

// ---------------------------------------------------------------------------
// 3. BlendSpec
// ---------------------------------------------------------------------------

/// Declarative signal blending specification for `lab.strat.preview(...)` and `Pipeline(blend=...)`.
///
/// Supports `equal_weight`, `rank_average`, `zscore_average`, and `rank_gauss_average` with positional or named weights.
#[pyclass(name = "BlendSpec", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub struct PyBlendSpec {
    pub(crate) inner: BlendSpec,
}

#[pymethods]
impl PyBlendSpec {
    #[new]
    #[pyo3(signature = (
        method="rank_average",
        weights=None,
        mask=None,
        missing_policy="renormalize",
    ))]
    fn new(
        method: &str,
        weights: Option<&Bound<'_, PyAny>>,
        mask: Option<String>,
        missing_policy: &str,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: BlendSpec {
                method: method.to_string(),
                weights: extract_opt_blend_weights(weights)?,
                mask,
                missing_policy: missing_policy.to_string(),
            },
        })
    }

    #[getter]
    fn method(&self) -> &str {
        &self.inner.method
    }
    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.inner.weights {
            None => Ok(py.None().into_bound(py)),
            Some(BlendWeights::Positional(v)) => Ok(PyTuple::new(py, v)?.into_any()),
            Some(BlendWeights::Named(m)) => {
                let d = PyDict::new(py);
                for (k, v) in m {
                    d.set_item(k, *v)?;
                }
                Ok(d.into_any())
            }
        }
    }
    #[getter]
    fn mask(&self) -> Option<&str> {
        self.inner.mask.as_deref()
    }
    #[getter]
    fn missing_policy(&self) -> &str {
        &self.inner.missing_policy
    }

    pub(crate) fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("method", self.inner.method.as_str())?;
        match &self.inner.weights {
            None => d.set_item("weights", py.None())?,
            Some(BlendWeights::Positional(v)) => d.set_item("weights", PyList::new(py, v)?)?,
            Some(BlendWeights::Named(m)) => {
                let wd = PyDict::new(py);
                for (k, v) in m {
                    wd.set_item(k, *v)?;
                }
                d.set_item("weights", wd)?;
            }
        }
        d.set_item("mask", self.inner.mask.as_deref())?;
        d.set_item("missing_policy", self.inner.missing_policy.as_str())?;
        Ok(d)
    }

    #[classmethod]
    pub(crate) fn from_dict(_cls: &Bound<'_, PyType>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let entries = mapping_entries(data, "BlendSpec.from_dict()")?;
        let mut method = "rank_average".to_string();
        let mut weights = None;
        let mut mask = None;
        let mut missing_policy = "renormalize".to_string();
        for (k, v) in entries {
            match k.as_str() {
                "method" if !v.is_none() => method = v.str()?.to_string(),
                "weights" => weights = extract_opt_blend_weights(Some(&v))?,
                "mask" => mask = v.extract()?,
                "missing_policy" if !v.is_none() => missing_policy = v.str()?.to_string(),
                _ => {}
            }
        }
        Ok(Self {
            inner: BlendSpec {
                method,
                weights,
                mask,
                missing_policy,
            },
        })
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other_spec) = other.extract::<PyRef<'_, PyBlendSpec>>() else {
            return Ok(py.NotImplemented());
        };
        match op {
            CompareOp::Eq => Ok((self.inner == other_spec.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            CompareOp::Ne => Ok((self.inner != other_spec.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "BlendSpec(method={:?}, weights={:?}, mask={:?}, missing_policy={:?})",
            self.inner.method, self.inner.weights, self.inner.mask, self.inner.missing_policy,
        )
    }
}

// ---------------------------------------------------------------------------
// 4. Pipeline
// ---------------------------------------------------------------------------

/// Pre-computed external `Factor` payload stored inside `Pipeline.factors` (`AF-126`).
#[derive(Clone)]
pub(crate) struct ExternalFactorEntry {
    pub(crate) factor: PyFactor,
    pub(crate) date_strs: Vec<String>,
    pub(crate) symbols: Vec<String>,
    pub(crate) values: Vec<f64>,
    pub(crate) digest: String,
}

fn build_external_factor_entry(pf: &PyFactor, name: &str) -> PyResult<ExternalFactorEntry> {
    let lag = pf.inner.lag_sessions();
    if lag != 1 {
        return Err(LookaheadError::new_err(format!(
            "Pipeline external factor {name:?} has lag_sessions={lag} (expected lag_sessions == 1; \
             unlagged lag_sessions == 0 tensors are rejected to prevent lookahead)"
        )));
    }
    let dates = pf.inner.dates();
    let date_strs: Vec<String> = dates
        .iter()
        .map(|d| alfars_lab::t2_weights::format_ymd(d.date()))
        .collect();
    let raw_syms: Vec<String> = match &pf.symbols {
        Some(syms) => syms.clone(),
        None => pf
            .inner
            .instruments()
            .iter()
            .map(|id| id.as_u64().to_string())
            .collect(),
    };
    let n_rows = date_strs.len();
    let n_cols = raw_syms.len();
    let mut col_order: Vec<usize> = (0..n_cols).collect();
    col_order.sort_by(|&a, &b| raw_syms.get(a).cmp(&raw_syms.get(b)));
    let symbols: Vec<String> = col_order
        .iter()
        .filter_map(|&c| raw_syms.get(c).cloned())
        .collect();
    let panel = pf.inner.panel();
    let mut values = vec![f64::NAN; n_rows * n_cols];
    for r in 0..n_rows {
        let src_off = r * n_cols;
        let dst_off = r * n_cols;
        for (dst_c, &src_c) in col_order.iter().enumerate() {
            let idx = src_off + src_c;
            let miss = panel.missing.get(idx).and_then(|m| m.as_ref());
            if miss.is_none()
                && let Some(&v) = panel.values.get(idx)
                && let Some(slot) = values.get_mut(dst_off + dst_c)
            {
                *slot = v.unwrap_or(f64::NAN);
            }
        }
    }
    let digest = hash_external_factor_tensor(&date_strs, &symbols, &values);
    Ok(ExternalFactorEntry {
        factor: pf.clone(),
        date_strs,
        symbols,
        values,
        digest,
    })
}

const SYNTHETIC_ZERO_ALPHA_KEY: &str = "__zero_alpha__";
const SYNTHETIC_ZERO_ALPHA_EXPR: &str = "where(is_finite(close), 0.0, nan)";

fn is_alpha_free_risk_solver(opt: Option<&PyBookSpec>) -> bool {
    opt.is_some_and(|o| {
        matches!(
            o.inner.solver,
            alfars_lab::research_opt::ResearchOptSolver::Erc
                | alfars_lab::research_opt::ResearchOptSolver::RiskBudget
        )
    })
}

fn effective_pipeline_factors(spec_factors: &[(String, String)]) -> Vec<(String, String)> {
    if spec_factors.is_empty() {
        vec![(
            SYNTHETIC_ZERO_ALPHA_KEY.to_string(),
            SYNTHETIC_ZERO_ALPHA_EXPR.to_string(),
        )]
    } else {
        spec_factors.to_vec()
    }
}

/// Composable, JSON-serializable multi-stage research pipeline (`Universe -> Factor -> Strat -> Blend -> Opt -> Backtest`).
///
/// Serializes deterministically via `to_json()` / `from_json()` and exposes a canonical 16-hex SHA-256 `fingerprint`
/// for trial-ledger deduplication, truncation auditing, and Matrix vs Pseudo-Prod parity verification.
#[pyclass(name = "Pipeline", from_py_object, frozen)]
#[derive(Clone)]
pub struct PyPipeline {
    pub(crate) spec: PipelineSpec,
    pub(crate) optimizer: Option<PyBookSpec>,
    pub(crate) external_factors: BTreeMap<String, ExternalFactorEntry>,
}

impl PyPipeline {
    fn to_json_value_py(&self, py: Python<'_>) -> PyResult<Value> {
        let mut spec = self.spec.clone();
        if let Some(ref opt) = self.optimizer {
            let opt_dict = opt.to_dict(py)?;
            spec.optimizer_json = Some(py_to_json_value(opt_dict.bind(py))?);
        } else {
            spec.optimizer_json = None;
        }
        Ok(spec.to_json_value())
    }

    /// Canonical fingerprint of the signal + model + blend + optimizer stages, excluding
    /// `execution` parameters so `run_pseudo_prod` target-weight caching (`AF-125`) hits
    /// across execution sweeps (`initial_cash`, `lot_rounding`, `matching`, `contract_multiplier`,
    /// `min_commission`).
    fn signal_opt_fingerprint(&self, py: Python<'_>) -> PyResult<String> {
        let mut spec = self.spec.clone();
        spec.execution = None;
        if let Some(ref opt) = self.optimizer {
            let opt_dict = opt.to_dict(py)?;
            spec.optimizer_json = Some(py_to_json_value(opt_dict.bind(py))?);
        } else {
            spec.optimizer_json = None;
        }
        Ok(canonical_sha256_prefix16(&spec.to_json_value()))
    }
}

#[pymethods]
impl PyPipeline {
    #[new]
    #[pyo3(signature = (
        *,
        factors=None,
        mask=None,
        universe=None,
        universes=None,
        models=None,
        blend=None,
        optimizer=None,
        execution=None,
        name=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        factors: Option<&Bound<'_, PyAny>>,
        mask: Option<String>,
        universe: Option<&Bound<'_, PyAny>>,
        universes: Option<&Bound<'_, PyAny>>,
        models: Option<&Bound<'_, PyAny>>,
        blend: Option<&Bound<'_, PyAny>>,
        optimizer: Option<&Bound<'_, PyAny>>,
        execution: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let univ_cls = if universes.is_some() || universe.is_some() {
            Some(universe_spec_class(py)?)
        } else {
            None
        };

        let mut u_list: Vec<UniverseSpecDto> = Vec::new();
        let mut seen_u: BTreeSet<String> = BTreeSet::new();
        if let Some(u_seq) = universes
            && !u_seq.is_none()
            && let Some(cls) = univ_cls.as_ref()
        {
            for item in u_seq.try_iter()? {
                let u_obj = item?;
                let dto = extract_universe_spec_dto(
                    &u_obj,
                    cls,
                    "Pipeline universes items must be UniverseSpec",
                )?;
                if seen_u.insert(dto.name.clone()) {
                    u_list.push(dto);
                }
            }
        }

        let mut eff_mask = mask;
        if let Some(u_obj) = universe
            && !u_obj.is_none()
            && let Some(cls) = univ_cls.as_ref()
        {
            if u_obj.is_instance(cls)? {
                let dto = extract_universe_spec_dto(
                    u_obj,
                    cls,
                    "Pipeline universe must be UniverseSpec, str, or None",
                )?;
                if eff_mask.is_none() {
                    eff_mask = Some(dto.name.clone());
                }
                if seen_u.insert(dto.name.clone()) {
                    u_list.push(dto);
                }
            } else if let Ok(s) = u_obj.extract::<String>() {
                if eff_mask.is_none() {
                    eff_mask = Some(s);
                }
            } else {
                return Err(PyTypeError::new_err(format!(
                    "Pipeline universe must be UniverseSpec, str, or None (got {})",
                    py_type_name(u_obj)
                )));
            }
        }

        let models_vec = if let Some(m_obj) = models
            && !m_obj.is_none()
        {
            let entries = mapping_entries(m_obj, "models")?;
            let mut m_vec = Vec::with_capacity(entries.len());
            for (k, v) in entries {
                if let Ok(lin) = v.extract::<PyRef<'_, PyLinearSpec>>() {
                    m_vec.push((k, ModelSpec::Linear(lin.inner.clone())));
                } else if let Ok(lgb) = v.extract::<PyRef<'_, PyLgbmSpec>>() {
                    validate_lgbm_spec_monotone_af109(
                        &lgb.inner,
                        &format!("Pipeline models[{k:?}]"),
                    )?;
                    m_vec.push((k, ModelSpec::Lgbm(lgb.inner.clone())));
                } else if let Ok(oe) = v.extract::<PyRef<'_, PyOnlineExpertSpec>>() {
                    m_vec.push((k, ModelSpec::OnlineExpert(oe.inner.clone())));
                } else {
                    return Err(PyTypeError::new_err(format!(
                        "Pipeline models[{k:?}] must be LinearSpec, LgbmSpec, or OnlineExpertSpec (got {})",
                        py_type_name(&v)
                    )));
                }
            }
            Some(m_vec)
        } else {
            None
        };

        let blend_spec = if let Some(b_obj) = blend
            && !b_obj.is_none()
        {
            let b = b_obj.extract::<PyRef<'_, PyBlendSpec>>().map_err(|_| {
                PyTypeError::new_err(format!(
                    "blend must be a BlendSpec or None (got {})",
                    py_type_name(b_obj)
                ))
            })?;
            Some(b.inner.clone())
        } else {
            None
        };

        let opt_spec = if let Some(o_obj) = optimizer
            && !o_obj.is_none()
        {
            let o = o_obj.extract::<PyRef<'_, PyBookSpec>>().map_err(|_| {
                PyTypeError::new_err(format!(
                    "optimizer must be a BookSpec or None (got {})",
                    py_type_name(o_obj)
                ))
            })?;
            Some(o.clone())
        } else {
            None
        };

        let exec_spec = if let Some(e_obj) = execution
            && !e_obj.is_none()
        {
            let e = e_obj.extract::<PyRef<'_, PyExecutionSpec>>().map_err(|_| {
                PyTypeError::new_err(format!(
                    "execution must be an ExecutionSpec or None (got {})",
                    py_type_name(e_obj)
                ))
            })?;
            Some(e.inner.clone())
        } else {
            None
        };

        let raw_factors = match factors {
            None => Vec::new(),
            Some(f) if f.is_none() => Vec::new(),
            Some(f) => {
                if !is_mapping(f) {
                    return Err(PyValueError::new_err(
                        "Pipeline requires a non-empty {name: expr | Factor} factors mapping",
                    ));
                }
                mapping_entries(f, "factors")?
            }
        };
        let has_models = models_vec.as_ref().is_some_and(|ms| !ms.is_empty());
        let alpha_free_ok = !has_models && is_alpha_free_risk_solver(opt_spec.as_ref());
        if raw_factors.is_empty() && !alpha_free_ok {
            return Err(PyValueError::new_err(
                "Pipeline requires a non-empty {name: expr | Factor} factors mapping \
                 (empty/omitted factors are only permitted when models=None and optimizer uses \
                 solver='erc' or 'risk_budget')",
            ));
        }
        let mut factor_vec = Vec::with_capacity(raw_factors.len());
        let mut external_factors: BTreeMap<String, ExternalFactorEntry> = BTreeMap::new();
        let mut external_factor_hashes: BTreeMap<String, String> = BTreeMap::new();
        for (k, v) in raw_factors {
            if let Ok(s) = v.extract::<String>() {
                factor_vec.push((k, s));
            } else if v.extract::<PyRef<'_, PyLivePrediction>>().is_ok() {
                return Err(LookaheadError::new_err(format!(
                    "Pipeline factors[{k:?}] cannot accept LivePrediction (lag_sessions=0)"
                )));
            } else if let Ok(pf) = v.extract::<PyRef<'_, PyFactor>>() {
                let entry = build_external_factor_entry(&pf, &k)?;
                let placeholder = format!("__external_factor__:{}", entry.digest);
                external_factor_hashes.insert(k.clone(), entry.digest.clone());
                external_factors.insert(k.clone(), entry);
                factor_vec.push((k, placeholder));
            } else {
                return Err(PyTypeError::new_err(format!(
                    "Pipeline factors[{k:?}] must be a DSL expression str or lagged Factor (got {})",
                    py_type_name(&v)
                )));
            }
        }

        Ok(Self {
            spec: PipelineSpec {
                name,
                mask: eff_mask,
                universes: u_list,
                factors: factor_vec,
                external_factor_hashes,
                models: models_vec,
                blend: blend_spec,
                optimizer_json: None,
                execution: exec_spec,
            },
            optimizer: opt_spec,
            external_factors,
        })
    }

    #[getter]
    fn factors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.spec.factors {
            if let Some(ext) = self.external_factors.get(k) {
                d.set_item(k, Bound::new(py, ext.factor.clone())?)?;
            } else {
                d.set_item(k, v)?;
            }
        }
        Ok(d)
    }

    #[getter]
    fn mask(&self) -> Option<&str> {
        self.spec.mask.as_deref()
    }

    #[getter]
    fn universes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let mut items = Vec::with_capacity(self.spec.universes.len());
        for dto in &self.spec.universes {
            items.push(universe_dto_to_py(py, dto)?);
        }
        PyTuple::new(py, items)
    }

    #[getter]
    fn models<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(ref ms) = self.spec.models else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        for (k, v) in ms {
            match v {
                ModelSpec::Linear(lin) => {
                    d.set_item(k, Bound::new(py, PyLinearSpec { inner: lin.clone() })?)?;
                }
                ModelSpec::Lgbm(lgb) => {
                    d.set_item(k, Bound::new(py, PyLgbmSpec { inner: lgb.clone() })?)?;
                }
                ModelSpec::OnlineExpert(oe) => {
                    d.set_item(k, Bound::new(py, PyOnlineExpertSpec { inner: oe.clone() })?)?;
                }
            }
        }
        Ok(Some(d))
    }

    #[getter]
    fn blend(&self) -> Option<PyBlendSpec> {
        self.spec
            .blend
            .as_ref()
            .map(|b| PyBlendSpec { inner: b.clone() })
    }

    #[getter]
    fn optimizer(&self) -> Option<PyBookSpec> {
        self.optimizer.clone()
    }

    #[getter]
    fn execution(&self) -> Option<PyExecutionSpec> {
        self.spec
            .execution
            .as_ref()
            .map(|e| PyExecutionSpec { inner: e.clone() })
    }

    #[getter]
    fn name(&self) -> Option<&str> {
        self.spec.name.as_deref()
    }

    #[getter]
    fn fingerprint(&self, py: Python<'_>) -> PyResult<String> {
        let val = self.to_json_value_py(py)?;
        Ok(canonical_sha256_prefix16(&val))
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        if self.spec.has_external_factors() {
            return Err(PyValueError::new_err(
                "Pipeline.to_dict() is not supported when Pipeline.factors contains external \
                 pre-computed Factor objects (use Pipeline.fingerprint for deterministic identity)",
            ));
        }
        let d = PyDict::new(py);
        d.set_item("schema_version", 2_i64)?;
        d.set_item("name", self.spec.name.as_deref())?;
        d.set_item("mask", self.spec.mask.as_deref())?;

        let u_list = PyList::empty(py);
        for u in &self.spec.universes {
            let ud = PyDict::new(py);
            ud.set_item("name", u.name.as_str())?;
            ud.set_item("expr", u.expr.as_str())?;
            ud.set_item("parent", u.parent.as_deref())?;
            ud.set_item("description", u.description.as_deref())?;
            u_list.append(ud)?;
        }
        d.set_item("universes", u_list)?;

        let f_dict = PyDict::new(py);
        for (k, v) in &self.spec.factors {
            f_dict.set_item(k, v)?;
        }
        d.set_item("factors", f_dict)?;

        match &self.spec.models {
            None => d.set_item("models", py.None())?,
            Some(ms) => {
                let m_dict = PyDict::new(py);
                for (k, v) in ms {
                    match v {
                        ModelSpec::Linear(lin) => {
                            let plin = PyLinearSpec { inner: lin.clone() };
                            m_dict.set_item(k, plin.to_dict(py)?)?;
                        }
                        ModelSpec::Lgbm(lgb) => {
                            let plgb = PyLgbmSpec { inner: lgb.clone() };
                            m_dict.set_item(k, plgb.to_dict(py)?)?;
                        }
                        ModelSpec::OnlineExpert(oe) => {
                            let poe = PyOnlineExpertSpec { inner: oe.clone() };
                            m_dict.set_item(k, poe.to_dict(py)?)?;
                        }
                    }
                }
                d.set_item("models", m_dict)?;
            }
        }

        match &self.spec.blend {
            None => d.set_item("blend", py.None())?,
            Some(b) => {
                let pb = PyBlendSpec { inner: b.clone() };
                d.set_item("blend", pb.to_dict(py)?)?;
            }
        }

        match &self.optimizer {
            None => d.set_item("optimizer", py.None())?,
            Some(opt) => d.set_item("optimizer", opt.to_dict(py)?)?,
        }

        match &self.spec.execution {
            None => d.set_item("execution", py.None())?,
            Some(exec) => {
                let pe = PyExecutionSpec {
                    inner: exec.clone(),
                };
                d.set_item("execution", pe.to_dict(py)?)?;
            }
        }

        Ok(d)
    }

    #[pyo3(signature = (*, indent=Some(2)))]
    fn to_json(&self, py: Python<'_>, indent: Option<usize>) -> PyResult<String> {
        if self.spec.has_external_factors() {
            return Err(PyValueError::new_err(
                "Pipeline.to_json() is not supported when Pipeline.factors contains external \
                 pre-computed Factor objects (external tensors cannot be serialized into portable \
                 JSON; use Pipeline.fingerprint for deterministic identity)",
            ));
        }
        let val = self.to_json_value_py(py)?;
        Ok(canonical_json_string(&val, indent))
    }

    #[classmethod]
    fn from_dict(cls: &Bound<'_, PyType>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let py = cls.py();
        let entries = mapping_entries(data, "Pipeline.from_dict()")?;
        let mut raw: BTreeMap<String, Bound<'_, PyAny>> = BTreeMap::new();
        for (k, v) in entries {
            raw.insert(k, v);
        }

        let factors = raw.get("factors");

        let models_py: Option<Bound<'_, PyAny>> = if let Some(rm) = raw.get("models")
            && !rm.is_none()
        {
            if is_mapping(rm) {
                let m_entries = mapping_entries(rm, "models")?;
                let md = PyDict::new(py);
                let lin_cls = py.get_type::<PyLinearSpec>();
                let lgb_cls = py.get_type::<PyLgbmSpec>();
                let oe_cls = py.get_type::<PyOnlineExpertSpec>();
                for (k, v) in m_entries {
                    if !is_mapping(&v) {
                        return Err(PyTypeError::new_err(format!(
                            "model entry {k:?} must be a mapping"
                        )));
                    }
                    let v_entries = mapping_entries(&v, "model entry")?;
                    let kind = v_entries
                        .iter()
                        .find(|(ek, _)| ek == "kind")
                        .and_then(|(_, ev)| ev.extract::<String>().ok());
                    match kind.as_deref() {
                        Some("linear") => {
                            let spec = PyLinearSpec::from_dict(&lin_cls, &v)?;
                            md.set_item(k, Bound::new(py, spec)?)?;
                        }
                        Some("lgbm") => {
                            let spec = PyLgbmSpec::from_dict(&lgb_cls, &v)?;
                            md.set_item(k, Bound::new(py, spec)?)?;
                        }
                        Some("online_expert") => {
                            let spec = PyOnlineExpertSpec::from_dict(&oe_cls, &v)?;
                            md.set_item(k, Bound::new(py, spec)?)?;
                        }
                        other => {
                            return Err(PyValueError::new_err(format!(
                                "unknown model kind {other:?} for model {k:?}"
                            )));
                        }
                    }
                }
                Some(md.into_any())
            } else {
                None
            }
        } else {
            None
        };

        let blend_py: Option<Bound<'_, PyAny>> = if let Some(rb) = raw.get("blend")
            && !rb.is_none()
            && is_mapping(rb)
        {
            let b_cls = py.get_type::<PyBlendSpec>();
            Some(Bound::new(py, PyBlendSpec::from_dict(&b_cls, rb)?)?.into_any())
        } else {
            None
        };

        let opt_py: Option<Bound<'_, PyAny>> = if let Some(ro) = raw.get("optimizer")
            && !ro.is_none()
            && is_mapping(ro)
        {
            let opt_dict = PyDict::new(py);
            for (ok, ov) in mapping_entries(ro, "optimizer")? {
                opt_dict.set_item(ok, ov)?;
            }
            let opt_cls = py.get_type::<PyBookSpec>();
            Some(opt_cls.call_method1("from_dict", (opt_dict,))?)
        } else {
            None
        };

        let exec_py: Option<Bound<'_, PyAny>> = if let Some(re) = raw.get("execution")
            && !re.is_none()
            && is_mapping(re)
        {
            let exec_cls = py.get_type::<PyExecutionSpec>();
            Some(Bound::new(py, PyExecutionSpec::from_dict(&exec_cls, re)?)?.into_any())
        } else {
            None
        };

        let univs_py: Option<Bound<'_, PyAny>> = if let Some(ru) = raw.get("universes")
            && !ru.is_none()
            && !ru.is_instance_of::<PyString>()
            && !ru.is_instance_of::<PyBytes>()
        {
            let u_cls = universe_spec_class(py)?;
            let list = PyList::empty(py);
            for item in ru.try_iter()? {
                let u_obj = u_cls.call_method1("from_dict", (item?,))?;
                list.append(u_obj)?;
            }
            Some(list.into_any())
        } else {
            None
        };

        let mask: Option<String> = raw
            .get("mask")
            .filter(|v| !v.is_none())
            .map(|v| v.extract())
            .transpose()?;
        let name: Option<String> = raw
            .get("name")
            .filter(|v| !v.is_none())
            .map(|v| v.extract())
            .transpose()?;

        Self::new(
            py,
            factors,
            mask,
            None,
            univs_py.as_ref(),
            models_py.as_ref(),
            blend_py.as_ref(),
            opt_py.as_ref(),
            exec_py.as_ref(),
            name,
        )
    }

    /// Deserialize a `Pipeline` from a canonical JSON string produced by `Pipeline.to_json()`.
    #[classmethod]
    fn from_json(cls: &Bound<'_, PyType>, payload: &str) -> PyResult<Self> {
        let py = cls.py();
        let val: Value = serde_json::from_str(payload)
            .map_err(|e| PyValueError::new_err(format!("invalid Pipeline JSON: {e}")))?;
        let py_obj = json_value_to_py(py, &val)?;
        Self::from_dict(cls, &py_obj)
    }

    fn __repr__(&self) -> String {
        let m_names: Vec<&str> = self
            .spec
            .models
            .as_ref()
            .map(|ms| ms.iter().map(|(k, _)| k.as_str()).collect())
            .unwrap_or_default();
        format!(
            "Pipeline(factors={}, models={:?}, optimizer={}, execution={})",
            self.spec.factors.len(),
            m_names,
            if self.optimizer.is_some() {
                "True"
            } else {
                "False"
            },
            if self.spec.execution.is_some() {
                "True"
            } else {
                "False"
            },
        )
    }
}

// ---------------------------------------------------------------------------
// 5. PipelineRun & PipelineComparison
// ---------------------------------------------------------------------------

struct FunnelRow {
    stage: String,
    ann_return: Option<f64>,
    sharpe: Option<f64>,
    max_drawdown: Option<f64>,
    avg_daily_turnover_1way: Option<f64>,
    total_return: Option<f64>,
}

fn opt_finite_f64(val: Option<Bound<'_, PyAny>>) -> Option<f64> {
    let v = val?;
    if v.is_none() || v.is_instance_of::<PyBool>() {
        return None;
    }
    v.extract::<f64>().ok().filter(|x| x.is_finite())
}

fn py_mapping_get<'py>(obj: &Bound<'py, PyAny>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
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

fn funnel_row_from_backtest(stage: String, bt: &Bound<'_, PyAny>) -> PyResult<FunnelRow> {
    let summary = py_mapping_get(bt, "summary")?;
    let (ann_return, sharpe, max_drawdown, avg_daily_turnover_1way, total_return) = match &summary {
        Some(s) => {
            let tv2 = opt_finite_f64(py_mapping_get(s, "avg_daily_turnover_2way")?)
                .or_else(|| opt_finite_f64(py_mapping_get(s, "avg_daily_turnover").ok().flatten()));
            let tv1 = opt_finite_f64(py_mapping_get(s, "avg_daily_turnover_1way")?)
                .or_else(|| tv2.map(|v| 0.5 * v));
            (
                opt_finite_f64(py_mapping_get(s, "ann_return")?),
                opt_finite_f64(py_mapping_get(s, "sharpe")?),
                opt_finite_f64(py_mapping_get(s, "max_drawdown")?),
                tv1,
                opt_finite_f64(py_mapping_get(s, "total_return")?),
            )
        }
        None => (None, None, None, None, None),
    };
    Ok(FunnelRow {
        stage,
        ann_return,
        sharpe,
        max_drawdown,
        avg_daily_turnover_1way,
        total_return,
    })
}

fn funnel_row_from_quantile_top(
    stage: String,
    qrep: &Bound<'_, PyAny>,
    groups: usize,
    use_gross: bool,
) -> PyResult<FunnelRow> {
    let decs = py_mapping_get(qrep, "deciles")?.or(py_mapping_get(qrep, "groups")?);
    let q_key = format!("Q{groups}");
    let top_opt = match &decs {
        Some(d) => py_mapping_get(d, &q_key)?,
        None => None,
    };
    let (ann_return, sharpe, max_drawdown, avg_daily_turnover_1way, total_return) = match top_opt {
        Some(top_v) => {
            let leg = if use_gross {
                py_mapping_get(&top_v, "gross")?
                    .or(py_mapping_get(&top_v, "net")?)
                    .unwrap_or(top_v)
            } else {
                py_mapping_get(&top_v, "net")?.unwrap_or(top_v)
            };
            let tv2 =
                opt_finite_f64(py_mapping_get(&leg, "avg_daily_turnover_2way")?).or_else(|| {
                    opt_finite_f64(py_mapping_get(&leg, "avg_daily_turnover").ok().flatten())
                });
            let tv1 = opt_finite_f64(py_mapping_get(&leg, "avg_daily_turnover_1way")?)
                .or_else(|| tv2.map(|v| 0.5 * v));
            (
                opt_finite_f64(py_mapping_get(&leg, "ann_return")?),
                opt_finite_f64(py_mapping_get(&leg, "sharpe")?),
                opt_finite_f64(py_mapping_get(&leg, "max_drawdown")?),
                tv1,
                opt_finite_f64(py_mapping_get(&leg, "total_return")?),
            )
        }
        None => (None, None, None, None, None),
    };
    Ok(FunnelRow {
        stage,
        ann_return,
        sharpe,
        max_drawdown,
        avg_daily_turnover_1way,
        total_return,
    })
}

/// Outputs of a single `lab.run_pipeline(...)` execution, holding evaluated factors,
/// walk-forward model results, blended signal, optimizer weights, backtest report,
/// and `conversion_funnel(...)` attribution diagnostics.
#[pyclass(name = "PipelineRun", from_py_object, frozen)]
pub struct PyPipelineRun {
    pipeline: Py<PyPipeline>,
    factors: Py<PyAny>,
    models: Py<PyAny>,
    signal: Py<PyAny>,
    opt: Py<PyAny>,
    backtest: Py<PyAny>,
    lab: Option<Py<PyAny>>,
    fit_window: Option<(String, String)>,
    inference_window: Option<(String, String)>,
    n_factors: usize,
    n_models: usize,
    has_opt: bool,
    has_backtest: bool,
}

impl Clone for PyPipelineRun {
    fn clone(&self) -> Self {
        Python::attach(|py| Self {
            pipeline: self.pipeline.clone_ref(py),
            factors: self.factors.clone_ref(py),
            models: self.models.clone_ref(py),
            signal: self.signal.clone_ref(py),
            opt: self.opt.clone_ref(py),
            backtest: self.backtest.clone_ref(py),
            lab: self.lab.as_ref().map(|l| l.clone_ref(py)),
            fit_window: self.fit_window.clone(),
            inference_window: self.inference_window.clone(),
            n_factors: self.n_factors,
            n_models: self.n_models,
            has_opt: self.has_opt,
            has_backtest: self.has_backtest,
        })
    }
}

#[pymethods]
impl PyPipelineRun {
    #[new]
    #[pyo3(signature = (*, pipeline, factors, models, signal, opt=None, backtest=None))]
    fn new(
        py: Python<'_>,
        pipeline: Py<PyPipeline>,
        factors: &Bound<'_, PyAny>,
        models: &Bound<'_, PyAny>,
        signal: Py<PyAny>,
        opt: Option<Py<PyAny>>,
        backtest: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let n_factors = factors.len().unwrap_or(0);
        let n_models = models.len().unwrap_or(0);
        let opt_obj = opt.unwrap_or_else(|| py.None());
        let bt_obj = backtest.unwrap_or_else(|| py.None());
        let has_opt = !opt_obj.is_none(py);
        let has_backtest = !bt_obj.is_none(py);
        Ok(Self {
            pipeline,
            factors: factors.clone().unbind(),
            models: models.clone().unbind(),
            signal,
            opt: opt_obj,
            backtest: bt_obj,
            lab: None,
            fit_window: None,
            inference_window: None,
            n_factors,
            n_models,
            has_opt,
            has_backtest,
        })
    }

    #[getter]
    fn pipeline(&self, py: Python<'_>) -> Py<PyPipeline> {
        self.pipeline.clone_ref(py)
    }
    #[getter]
    fn factors(&self, py: Python<'_>) -> Py<PyAny> {
        self.factors.clone_ref(py)
    }
    #[getter]
    fn models(&self, py: Python<'_>) -> Py<PyAny> {
        self.models.clone_ref(py)
    }
    #[getter]
    fn signal(&self, py: Python<'_>) -> Py<PyAny> {
        self.signal.clone_ref(py)
    }
    #[getter]
    fn opt(&self, py: Python<'_>) -> Py<PyAny> {
        self.opt.clone_ref(py)
    }
    #[getter]
    fn backtest(&self, py: Python<'_>) -> Py<PyAny> {
        self.backtest.clone_ref(py)
    }

    /// Build a multi-stage signal-to-execution conversion funnel comparing Benchmark,
    /// Broad Top-Q (Paper & Live), Zero-Cost Opt Target, Base Friction (No Lot / With Lot),
    /// and friction stress multipliers (`AF-101`).
    #[pyo3(signature = (*, groups=5, benchmark=None, friction_mults=vec![0.0, 1.0, 2.0], as_polars=true))]
    fn conversion_funnel<'py>(
        &self,
        py: Python<'py>,
        groups: usize,
        benchmark: Option<&Bound<'py, PyAny>>,
        friction_mults: Vec<f64>,
        as_polars: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let Some(ref lab_py) = self.lab else {
            return Err(PyRuntimeError::new_err(
                "PipelineRun.conversion_funnel() requires a run produced by lab.run_pipeline(...)",
            ));
        };
        if groups < 2 {
            return Err(PyValueError::new_err(format!(
                "conversion_funnel groups must be >= 2 (got {groups})"
            )));
        }
        let lab = lab_py.bind(py);
        let pipe_ref = self.pipeline.bind(py).borrow();
        let base_exec = pipe_ref.spec.execution.clone().unwrap_or_default();
        drop(pipe_ref);

        let inf_win_py: Option<Bound<'py, PyTuple>> = match &self.inference_window {
            Some((s, e)) => Some(PyTuple::new(py, [s.as_str(), e.as_str()])?),
            None => None,
        };
        let inf_start_str: Option<&str> = self.inference_window.as_ref().map(|(s, _)| s.as_str());

        let mut rows: Vec<FunnelRow> = Vec::new();

        // 1. Optional Benchmark
        if let Some(bm_obj) = benchmark
            && !bm_obj.is_none()
        {
            let bm_res = if let Ok(bm_str) = bm_obj.extract::<String>() {
                let kw = PyDict::new(py);
                if let Some(ref w) = inf_win_py {
                    kw.set_item("window", w)?;
                }
                lab.getattr("benchmark")?.call((bm_str,), Some(&kw))?
            } else {
                bm_obj.clone()
            };
            rows.push(funnel_row_from_backtest("Benchmark".to_string(), &bm_res)?);
        }

        // 2. Broad Top-Q (Paper)
        {
            let kw = PyDict::new(py);
            kw.set_item("groups", groups)?;
            kw.set_item("tradable", false)?;
            kw.set_item("fee", 0.0_f64)?;
            kw.set_item("slippage", 0.0_f64)?;
            kw.set_item("execution", base_exec.execution.as_str())?;
            if let Some(s) = inf_start_str {
                kw.set_item("active_start", s)?;
            }
            let q_paper = lab
                .getattr("backtest_quantiles")?
                .call((self.signal.bind(py),), Some(&kw))?;
            rows.push(funnel_row_from_quantile_top(
                "Broad Top-Q (Paper)".to_string(),
                &q_paper,
                groups,
                true,
            )?);
        }

        // 3. Broad Top-Q (Live)
        {
            let kw = PyDict::new(py);
            kw.set_item("groups", groups)?;
            kw.set_item("tradable", base_exec.tradable)?;
            kw.set_item("execution", base_exec.execution.as_str())?;
            kw.set_item("fee", base_exec.fee)?;
            kw.set_item("slippage", base_exec.slippage)?;
            kw.set_item("buy_fee", base_exec.buy_fee)?;
            kw.set_item("sell_fee", base_exec.sell_fee)?;
            kw.set_item("buy_slippage", base_exec.buy_slippage)?;
            kw.set_item("sell_slippage", base_exec.sell_slippage)?;
            kw.set_item("fee_schedule", base_exec.fee_schedule.as_deref())?;
            if let Some(s) = inf_start_str {
                kw.set_item("active_start", s)?;
            }
            let q_live = lab
                .getattr("backtest_quantiles")?
                .call((self.signal.bind(py),), Some(&kw))?;
            rows.push(funnel_row_from_quantile_top(
                "Broad Top-Q (Live)".to_string(),
                &q_live,
                groups,
                false,
            )?);
        }

        let bt_target = if self.has_opt {
            self.opt.bind(py)
        } else {
            self.signal.bind(py)
        };
        let run_bt = |spec: alfars_lab::reports::ExecutionSpec| -> PyResult<Bound<'py, PyAny>> {
            let kw = PyDict::new(py);
            kw.set_item("exec", Bound::new(py, PyExecutionSpec { inner: spec })?)?;
            if let Some(ref w) = inf_win_py {
                kw.set_item("window", w)?;
            }
            lab.getattr("backtest")?.call((bt_target,), Some(&kw))
        };

        // 4. Zero-Cost Opt Target (if opt present)
        if self.has_opt {
            let mut zero_spec = base_exec.clone();
            zero_spec.fee = Some(0.0);
            zero_spec.slippage = Some(0.0);
            zero_spec.buy_fee = Some(0.0);
            zero_spec.sell_fee = Some(0.0);
            zero_spec.buy_slippage = Some(0.0);
            zero_spec.sell_slippage = Some(0.0);
            zero_spec.fee_schedule = None;
            zero_spec.lot_size = None;
            zero_spec.slippage_model = "flat".to_string();
            zero_spec.impact_bps = 0.0;
            zero_spec.min_commission = 0.0;
            let bt_zero = run_bt(zero_spec)?;
            rows.push(funnel_row_from_backtest(
                "Zero-Cost Opt Target".to_string(),
                &bt_zero,
            )?);
        }

        // 5. Base Friction (No Lot)
        {
            let mut no_lot_spec = base_exec.clone();
            no_lot_spec.lot_size = None;
            let bt_no_lot = if self.has_backtest && base_exec.lot_size.is_none() {
                self.backtest.bind(py).clone()
            } else {
                run_bt(no_lot_spec)?
            };
            rows.push(funnel_row_from_backtest(
                "Base Friction (No Lot)".to_string(),
                &bt_no_lot,
            )?);
        }

        // 6. Base Friction (With Lot)
        {
            let bt_base = if self.has_backtest {
                self.backtest.bind(py).clone()
            } else {
                run_bt(base_exec.clone())?
            };
            rows.push(funnel_row_from_backtest(
                "Base Friction (With Lot)".to_string(),
                &bt_base,
            )?);
        }

        // 7. Friction Stress Multipliers (excluding 0.0 and 1.0)
        for m in friction_mults {
            if !m.is_finite() || m < 0.0 || (m - 0.0).abs() <= 1e-12 || (m - 1.0).abs() <= 1e-12 {
                continue;
            }
            let mut stress_spec = base_exec.clone();
            let def_fee = default_fee_for_schedule(base_exec.fee_schedule.as_deref());
            let eff_bf = base_exec.buy_fee.or(base_exec.fee).unwrap_or(def_fee);
            let eff_sf = base_exec.sell_fee.or(base_exec.fee).unwrap_or(def_fee);
            let eff_bs = base_exec.buy_slippage.or(base_exec.slippage).unwrap_or(0.0);
            let eff_ss = base_exec
                .sell_slippage
                .or(base_exec.slippage)
                .unwrap_or(0.0);
            stress_spec.fee = None;
            stress_spec.slippage = None;
            stress_spec.buy_fee = Some(eff_bf * m);
            stress_spec.sell_fee = Some(eff_sf * m);
            stress_spec.buy_slippage = Some(eff_bs * m);
            stress_spec.sell_slippage = Some(eff_ss * m);
            stress_spec.impact_bps = base_exec.impact_bps * m;
            let bt_stress = run_bt(stress_spec)?;
            let label = if (m - m.round()).abs() < 1e-9 {
                format!("{}x Friction Stress", m.round() as i64)
            } else {
                format!("{m}x Friction Stress")
            };
            rows.push(funnel_row_from_backtest(label, &bt_stress)?);
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("stage", DataType::Utf8, false),
            Field::new("ann_return", DataType::Float64, true),
            Field::new("sharpe", DataType::Float64, true),
            Field::new("max_drawdown", DataType::Float64, true),
            Field::new("avg_daily_turnover_1way", DataType::Float64, true),
            Field::new("total_return", DataType::Float64, true),
        ]));
        let cols: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.stage.as_str()),
            )),
            Arc::new(Float64Array::from_iter(rows.iter().map(|r| r.ann_return))),
            Arc::new(Float64Array::from_iter(rows.iter().map(|r| r.sharpe))),
            Arc::new(Float64Array::from_iter(rows.iter().map(|r| r.max_drawdown))),
            Arc::new(Float64Array::from_iter(
                rows.iter().map(|r| r.avg_daily_turnover_1way),
            )),
            Arc::new(Float64Array::from_iter(rows.iter().map(|r| r.total_return))),
        ];
        let batch = RecordBatch::try_new(schema, cols).map_err(|e| {
            PyRuntimeError::new_err(format!("conversion_funnel Arrow build failed: {e}"))
        })?;
        if as_polars {
            record_batch_to_polars(py, batch)
        } else {
            record_batch_to_pandas(py, batch)
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "PipelineRun(factors={}, models={}, opt={}, backtest={})",
            self.n_factors,
            self.n_models,
            if self.has_opt { "True" } else { "False" },
            if self.has_backtest { "True" } else { "False" },
        )
    }
}

/// Multi-pipeline batch execution and side-by-side comparison container returned by
/// `lab.run_pipelines(...)` (`AF-101`), sharing evaluated factors across pipelines and
/// exposing `.runs`, `.comparison`, `.summary_table(...)`, `.to_polars(...)`,
/// `.to_pandas(...)`, and `.pbo(...)`.
#[pyclass(name = "PipelineComparison", frozen)]
pub struct PyPipelineComparison {
    runs: Py<PyDict>,
    comparison: Py<PyAny>,
    n_eff: Option<f64>,
    dsr_cum: BTreeMap<String, f64>,
}

#[pymethods]
impl PyPipelineComparison {
    #[getter]
    fn runs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(self.runs.bind(py).copy()?.into_any().unbind())
    }

    #[getter]
    fn comparison(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(self.comparison.clone_ref(py))
    }

    /// Build a Polars or Pandas KPI comparison table across all executed pipelines.
    #[pyo3(signature = (*, detail="compact", n_trials=None, rf=0.0, as_polars=true))]
    fn summary_table<'py>(
        &self,
        py: Python<'py>,
        detail: &str,
        n_trials: Option<usize>,
        rf: f64,
        as_polars: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let eff_n_trials = n_trials.or_else(|| {
            self.n_eff
                .filter(|v| v.is_finite() && *v >= 1.0)
                .map(|v| v.round().max(1.0) as usize)
        });
        let kw = PyDict::new(py);
        kw.set_item("detail", detail)?;
        kw.set_item("n_trials", eff_n_trials)?;
        kw.set_item("rf", rf)?;
        kw.set_item("as_polars", as_polars)?;
        let df = self
            .comparison
            .bind(py)
            .call_method("summary_table", (), Some(&kw))?;

        if self.n_eff.is_none() && self.dsr_cum.is_empty() {
            return Ok(df);
        }

        // Enrich with ledger n_eff and dsr_cum when TrialLedger is active.
        let strat_col = df.get_item("strategy")?;
        let mut strat_names: Vec<String> = Vec::new();
        for item in strat_col.try_iter()? {
            strat_names.push(item?.str()?.to_string());
        }
        let runs_dict = self.runs.bind(py);
        let mut n_eff_vals: Vec<Option<f64>> = Vec::with_capacity(strat_names.len());
        let mut dsr_vals: Vec<Option<f64>> = Vec::with_capacity(strat_names.len());
        for s in &strat_names {
            let is_run = runs_dict.contains(s.as_str()).unwrap_or(false);
            n_eff_vals.push(if is_run { self.n_eff } else { None });
            dsr_vals.push(self.dsr_cum.get(s).copied());
        }

        if as_polars {
            let pl = py.import("polars")?;
            let cols: Vec<String> = df.getattr("columns")?.extract()?;
            let mut add_cols = Vec::new();
            if !cols.iter().any(|c| c == "n_eff") {
                add_cols.push(pl.call_method1("Series", ("n_eff", n_eff_vals))?);
            }
            if !cols.iter().any(|c| c == "dsr_cum") {
                add_cols.push(pl.call_method1("Series", ("dsr_cum", dsr_vals))?);
            }
            if !add_cols.is_empty() {
                return df.call_method1("with_columns", (PyList::new(py, add_cols)?,));
            }
            Ok(df)
        } else {
            let cols: Vec<String> = df
                .getattr("columns")?
                .try_iter()?
                .map(|c| c.and_then(|v| v.str().map(|s| s.to_string())))
                .collect::<PyResult<Vec<_>>>()?;
            if !cols.iter().any(|c| c == "n_eff") {
                df.set_item("n_eff", n_eff_vals)?;
            }
            if !cols.iter().any(|c| c == "dsr_cum") {
                df.set_item("dsr_cum", dsr_vals)?;
            }
            Ok(df)
        }
    }

    /// Return the KPI comparison table as a Polars DataFrame.
    #[pyo3(signature = (*, detail="compact", n_trials=None, rf=0.0))]
    fn to_polars<'py>(
        &self,
        py: Python<'py>,
        detail: &str,
        n_trials: Option<usize>,
        rf: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.summary_table(py, detail, n_trials, rf, true)
    }

    /// Return the KPI comparison table as a Pandas DataFrame.
    #[pyo3(signature = (*, detail="compact", n_trials=None, rf=0.0))]
    fn to_pandas<'py>(
        &self,
        py: Python<'py>,
        detail: &str,
        n_trials: Option<usize>,
        rf: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.summary_table(py, detail, n_trials, rf, false)
    }

    /// Compute CSCV Probability of Backtest Overfitting (PBO) across the compared pipelines.
    #[pyo3(signature = (*, n_subperiods=16, max_combos=4096, seed=42, rf=0.0))]
    fn pbo<'py>(
        &self,
        py: Python<'py>,
        n_subperiods: usize,
        max_combos: usize,
        seed: u64,
        rf: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let kw = PyDict::new(py);
        kw.set_item("n_subperiods", n_subperiods)?;
        kw.set_item("max_combos", max_combos)?;
        kw.set_item("seed", seed)?;
        kw.set_item("rf", rf)?;
        self.comparison.bind(py).call_method("pbo", (), Some(&kw))
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.runs.bind(py).len()
    }

    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        match self.runs.bind(py).get_item(key)? {
            Some(v) => Ok(v.unbind()),
            None => Err(PyKeyError::new_err(format!("pipeline {key:?} not found"))),
        }
    }

    fn __contains__(&self, py: Python<'_>, key: &str) -> PyResult<bool> {
        self.runs.bind(py).contains(key)
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let keys: Vec<String> = self
            .runs
            .bind(py)
            .keys()
            .iter()
            .filter_map(|k| k.extract::<String>().ok())
            .collect();
        format!(
            "PipelineComparison(n_pipelines={}, names={keys:?}, n_eff={:?})",
            keys.len(),
            self.n_eff,
        )
    }
}

// ---------------------------------------------------------------------------
// 6. TruncationAuditReport
// ---------------------------------------------------------------------------

/// First cell-level or axis-level lookahead violation pinpointed by `audit_truncation` (`AF-100`).
#[derive(Debug, Clone)]
pub(crate) struct TruncationViolation {
    pub(crate) trunc_date: String,
    pub(crate) key: String,
    pub(crate) trade_date: String,
    pub(crate) symbol: String,
    pub(crate) full_val: f64,
    pub(crate) trunc_val: f64,
    pub(crate) abs_diff: f64,
}

/// Multi-date physical future-truncation zero-lookahead certification report (`AF-100`).
///
/// Exposes aggregate pass/fail status, `max_abs_diff`, per-date breakdown (`per_date`),
/// per-key maximum diffs (`per_key_max_diff`), and pinpoint coordinates of the first
/// failing cell (`first_violation`) when `passed == False`.
#[pyclass(name = "TruncationAuditReport", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub struct PyTruncationAuditReport {
    pub(crate) inner: TruncationAuditReport,
    pub(crate) per_key_max_diff: BTreeMap<String, f64>,
    pub(crate) first_violation: Option<TruncationViolation>,
}

#[pymethods]
impl PyTruncationAuditReport {
    #[getter]
    fn passed(&self) -> bool {
        self.inner.passed
    }
    #[getter]
    fn max_abs_diff(&self) -> f64 {
        self.inner.max_abs_diff
    }
    #[getter]
    fn tol(&self) -> f64 {
        self.inner.tol
    }
    #[getter]
    fn fingerprint(&self) -> &str {
        &self.inner.fingerprint
    }
    #[getter]
    fn universe_mismatch_cells(&self) -> usize {
        self.inner.universe_mismatch_cells
    }
    #[getter]
    fn elapsed_ms(&self) -> f64 {
        self.inner.elapsed_ms
    }
    #[getter]
    fn per_key_max_diff<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.per_key_max_diff {
            d.set_item(k, *v)?;
        }
        Ok(d)
    }
    #[getter]
    fn first_violation<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(ref v) = self.first_violation else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("trunc_date", v.trunc_date.as_str())?;
        d.set_item("key", v.key.as_str())?;
        d.set_item("trade_date", v.trade_date.as_str())?;
        d.set_item("symbol", v.symbol.as_str())?;
        d.set_item("full_val", v.full_val)?;
        d.set_item("trunc_val", v.trunc_val)?;
        d.set_item("abs_diff", v.abs_diff)?;
        Ok(Some(d))
    }
    #[getter]
    fn per_date<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for row in &self.inner.per_date {
            let d = PyDict::new(py);
            d.set_item("trunc_date", row.trunc_date.as_str())?;
            d.set_item("n_dates", row.n_dates)?;
            d.set_item("n_symbols", row.n_symbols)?;
            d.set_item("universe_mismatch_cells", row.universe_mismatch_cells)?;
            d.set_item("signal_max_abs_diff", row.signal_max_abs_diff)?;
            d.set_item("weight_max_abs_diff", row.weight_max_abs_diff)?;
            d.set_item("max_abs_diff", row.max_abs_diff)?;
            d.set_item("passed", row.passed)?;
            d.set_item("elapsed_ms", row.elapsed_ms)?;
            list.append(d)?;
        }
        Ok(list)
    }

    #[pyo3(signature = (*, as_polars=false))]
    fn summary_table<'py>(&self, py: Python<'py>, as_polars: bool) -> PyResult<Bound<'py, PyAny>> {
        let batch = self.inner.summary_record_batch().map_err(|e| {
            PyRuntimeError::new_err(format!("summary_table Arrow build failed: {e}"))
        })?;
        if as_polars {
            record_batch_to_polars(py, batch)
        } else {
            record_batch_to_pandas(py, batch)
        }
    }

    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.summary_table(py, true)
    }

    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.summary_table(py, false)
    }

    fn _repr_html_(&self) -> String {
        self.inner.render_html()
    }

    fn __repr__(&self) -> String {
        let base = self.inner.repr_string();
        if self.inner.passed {
            return base;
        }
        let failing_keys: Vec<String> = self
            .per_key_max_diff
            .iter()
            .filter(|(_, d)| !d.is_finite() || **d > self.inner.tol)
            .map(|(k, d)| format!("{k}={d:.3e}"))
            .collect();
        let fv_str = match &self.first_violation {
            Some(v) => format!(
                ", first_violation=(trunc={}, key={:?}, date={}, sym={:?}, full={}, trunc={}, diff={:.3e})",
                v.trunc_date, v.key, v.trade_date, v.symbol, v.full_val, v.trunc_val, v.abs_diff
            ),
            None => String::new(),
        };
        if let Some(stripped) = base.strip_suffix(')') {
            format!(
                "{stripped}, failing_keys=[{}]{fv_str})",
                failing_keys.join(", ")
            )
        } else {
            format!("{base} failing_keys={failing_keys:?}{fv_str}")
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Orchestration: _run_pipeline_py & _audit_truncation_py
// ---------------------------------------------------------------------------

struct RawMatrix {
    dates: Vec<String>,
    symbols: Vec<String>,
    values: Vec<f64>,
}

fn extract_matrix_with_axes(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<RawMatrix> {
    // Fast path: OptResult directly from Rust memory (zero NumPy copy).
    if let Ok(opt) = obj.extract::<PyRef<'_, PyOptResult>>() {
        let dates = opt
            .inner
            .dates
            .iter()
            .map(|d| alfars_lab::t2_weights::format_ymd(d.date()))
            .collect();
        return Ok(RawMatrix {
            dates,
            symbols: opt.inner.symbols.clone(),
            values: opt.inner.values.clone(),
        });
    }

    // Fast path: OnlineExpertResult directly from Rust memory (AF-132).
    if let Ok(oe) = obj.extract::<PyRef<'_, super::ns::PyOnlineExpertResult>>() {
        let dates: Vec<String> = oe
            .inner
            .dates()
            .iter()
            .map(|d| alfars_lab::t2_weights::format_ymd(d.date()))
            .collect();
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
        let mut order: Vec<usize> = (0..n_cols).collect();
        order.sort_by(|&a, &b| raw_syms.get(a).cmp(&raw_syms.get(b)));
        let symbols: Vec<String> = order
            .iter()
            .filter_map(|&c| raw_syms.get(c).cloned())
            .collect();
        let src_vals = oe.inner.values();
        let mut values = vec![f64::NAN; n_rows * n_cols];
        for r in 0..n_rows {
            let off = r * n_cols;
            for (dst_c, &src_c) in order.iter().enumerate() {
                if let (Some(dst), Some(&v)) =
                    (values.get_mut(off + dst_c), src_vals.get(off + src_c))
                {
                    *dst = v;
                }
            }
        }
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

fn eval_universe_mask_raw_direct(
    py: Python<'_>,
    lab_obj: &Bound<'_, PyAny>,
    mask_name: &str,
) -> PyResult<RawMatrix> {
    let inner = {
        let py_lab = lab_obj.extract::<PyRef<'_, PyLab>>()?;
        std::sync::Arc::clone(&py_lab.inner)
    };
    let name_owned = mask_name.to_string();
    let out = py.detach(move || {
        let mut lab = checked_lab(&inner)?;
        let eff_bytes = lab.budget_max_bytes().unwrap_or(8_589_934_592);
        let eff_threads = lab.budget_max_threads();
        alfars_lab::factor_matrix::eval_universe_mask_matrix(
            &mut lab,
            &name_owned,
            eff_bytes,
            eff_threads,
        )
        .map_err(lab_err)
    })?;
    let dates: Vec<String> = out
        .dates
        .iter()
        .map(|d| d.date().as_naive().format("%Y-%m-%d").to_string())
        .collect();
    Ok(RawMatrix {
        dates,
        symbols: out.codes,
        values: out.values,
    })
}

fn compute_return_moments(rets: &[f64]) -> (f64, f64) {
    let finite: Vec<f64> = rets.iter().copied().filter(|v| v.is_finite()).collect();
    let n = finite.len();
    if n < 4 {
        return (0.0, 0.0);
    }
    let nf = n as f64;
    let mean = finite.iter().sum::<f64>() / nf;
    let mut m2 = 0.0_f64;
    let mut m3 = 0.0_f64;
    let mut m4 = 0.0_f64;
    for &x in &finite {
        let d = x - mean;
        let d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    let var = m2 / nf;
    if !var.is_finite() || var <= 1e-24 {
        return (0.0, 0.0);
    }
    let sd = var.sqrt();
    let skew = (m3 / nf) / (sd * sd * sd);
    let ex_kurt = (m4 / nf) / (var * var) - 3.0;
    (
        if skew.is_finite() { skew } else { 0.0 },
        if ex_kurt.is_finite() { ex_kurt } else { 0.0 },
    )
}

fn opt_window_to_iso_pair(
    win: Option<&Bound<'_, PyAny>>,
    arg: &str,
) -> PyResult<Option<(String, String)>> {
    let Some(w) = win else {
        return Ok(None);
    };
    if w.is_none() {
        return Ok(None);
    }
    let (s, e) = parse_window_pair(w, arg)?;
    Ok(Some((
        s.format("%Y-%m-%d").to_string(),
        e.format("%Y-%m-%d").to_string(),
    )))
}

/// Resolve canonical deterministic feature column order for `LgbmSpec` and `LinearSpec`
/// across `run_pipeline`, `run_pipelines`, `predict_live`, and `run_pseudo_prod` (AF-109).
///
/// - When `spec_features` is `Some(explicit)`, preserves the caller's explicit order
///   verbatim (deduplicating repeated entries by first occurrence to match `PyDict`).
/// - When `spec_features` is `None`, returns all pipeline factor names sorted in ascending
///   lexicographical (`Ord`) order — independent of Python dict insertion order,
///   `eval_many` field-chunk packing order, or hash-map iteration order.
fn resolve_canonical_model_features(
    spec_features: Option<&[String]>,
    pipeline_factors: &[(String, String)],
) -> Vec<String> {
    match spec_features {
        Some(explicit) => {
            let mut seen = BTreeSet::new();
            explicit
                .iter()
                .filter(|f| seen.insert((*f).clone()))
                .cloned()
                .collect()
        }
        None => {
            let mut names: Vec<String> = pipeline_factors.iter().map(|(k, _)| k.clone()).collect();
            names.sort();
            names.dedup();
            names
        }
    }
}

/// Align and physically truncate an external pre-computed `lag_sessions == 1` `Factor`
/// (`AF-126`) to the Lab's cutoff-bounded `(target_dates, target_codes)` panel axis,
/// optionally applying a PIT universe mask matrix so external factors combine seamlessly
/// with DSL-evaluated factors inside `run_pipeline`, `predict_live`, and `run_pseudo_prod`.
#[allow(clippy::too_many_arguments)]
fn align_external_factor_to_lab(
    lab_ref: &PyLab,
    entry: &ExternalFactorEntry,
    name: &str,
    target_dates: &[String],
    target_codes: &[String],
    mask_mat: Option<&RawMatrix>,
    cutoff_iso: Option<&str>,
) -> PyResult<PyFactor> {
    let eff_dates: Vec<String> = target_dates
        .iter()
        .filter(|d| cutoff_iso.is_none_or(|c| d.as_str() <= c))
        .cloned()
        .collect();
    let n_d = eff_dates.len();
    let n_c = target_codes.len();
    if n_d == 0 || n_c == 0 {
        return Err(PyValueError::new_err(format!(
            "external factor {name:?} aligned onto empty lab (dates={n_d}, symbols={n_c}) axis"
        )));
    }
    let ext_d_map: HashMap<&str, usize> = entry
        .date_strs
        .iter()
        .enumerate()
        .map(|(i, d)| (d.as_str(), i))
        .collect();
    let ext_c_map: HashMap<&str, usize> = entry
        .symbols
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let ext_ncols = entry.symbols.len();

    let mask_d_map: HashMap<&str, usize> = mask_mat
        .map(|m| {
            m.dates
                .iter()
                .enumerate()
                .map(|(i, d)| (d.as_str(), i))
                .collect()
        })
        .unwrap_or_default();
    let mask_c_map: HashMap<&str, usize> = mask_mat
        .map(|m| {
            m.symbols
                .iter()
                .enumerate()
                .map(|(i, s)| (s.as_str(), i))
                .collect()
        })
        .unwrap_or_default();
    let mask_ncols = mask_mat.map_or(0, |m| m.symbols.len());

    let mut aligned_vals = vec![f64::NAN; n_d * n_c];
    for (r, d) in eff_dates.iter().enumerate() {
        let Some(&er) = ext_d_map.get(d.as_str()) else {
            continue;
        };
        let src_off = er * ext_ncols;
        let dst_off = r * n_c;
        let mr_opt = mask_mat.and_then(|_| mask_d_map.get(d.as_str()).copied());
        for (c, sym) in target_codes.iter().enumerate() {
            if let Some(m) = mask_mat {
                let m_ok = mr_opt
                    .and_then(|mr| mask_c_map.get(sym.as_str()).map(|&mc| (mr, mc)))
                    .and_then(|(mr, mc)| m.values.get(mr * mask_ncols + mc).copied())
                    .is_some_and(|v| v.is_finite() && v != 0.0);
                if !m_ok {
                    continue;
                }
            }
            if let Some(&ec) = ext_c_map.get(sym.as_str())
                && let Some(&v) = entry.values.get(src_off + ec)
                && let Some(slot) = aligned_vals.get_mut(dst_off + c)
            {
                *slot = v;
            }
        }
    }

    factor_from_matrix_raw(
        lab_ref,
        eff_dates,
        target_codes.to_vec(),
        aligned_vals,
        n_d,
        n_c,
        name,
        "long",
        true,
        "CN",
    )
}

#[allow(clippy::too_many_arguments)]
fn run_pipeline_impl(
    py: Python<'_>,
    lab: &Bound<'_, PyAny>,
    pipeline_obj: &Bound<'_, PyAny>,
    fit_window: Option<&Bound<'_, PyAny>>,
    inference_window: Option<&Bound<'_, PyAny>>,
    max_threads: Option<usize>,
    run_backtest: bool,
    precomputed_factors: Option<&HashMap<(Option<String>, String), Py<PyAny>>>,
    strategy_name_override: Option<&str>,
    store_lab_ref: bool,
) -> PyResult<PyPipelineRun> {
    let pipeline_ref = pipeline_obj
        .extract::<PyRef<'_, PyPipeline>>()
        .map_err(|_| {
            PyTypeError::new_err(format!(
                "pipeline must be a Pipeline (got {})",
                py_type_name(pipeline_obj)
            ))
        })?;
    let pipeline_clone = pipeline_ref.clone();
    drop(pipeline_ref);

    let fit_win_iso = opt_window_to_iso_pair(fit_window, "fit_window")?;
    let inf_win_iso = opt_window_to_iso_pair(inference_window, "inference_window")?;

    // 1. Register pipeline universes if any
    if !pipeline_clone.spec.universes.is_empty() {
        let mut univ_args = Vec::with_capacity(pipeline_clone.spec.universes.len());
        for dto in &pipeline_clone.spec.universes {
            univ_args.push(universe_dto_to_py(py, dto)?);
        }
        let args_tuple = PyTuple::new(py, univ_args)?;
        lab.getattr("universe")?
            .getattr("register")?
            .call(args_tuple, None)?;
    }

    // 2. Resolve effective mask
    let eff_mask_py: Bound<'_, PyAny> = match &pipeline_clone.spec.mask {
        Some(m) => m.as_str().into_pyobject(py)?.into_any(),
        None => lab.getattr("default_mask")?,
    };
    let mask_str: Option<String> = eff_mask_py.extract::<String>().ok();

    // 3. Evaluate factors (reusing shared precomputed cache when available; aligning &
    //    physically truncating external `Factor` inputs to `<= lab.cutoff`, AF-126;
    //    synthesizing a zero-alpha eligibility factor for alpha-free ERC/RiskBudget
    //    pipelines, AF-155).
    let eff_factors = effective_pipeline_factors(&pipeline_clone.spec.factors);
    let raw_factors_dict = PyDict::new(py);
    let mut missing_exprs: Vec<(&str, &str)> = Vec::new();
    let mut external_keys: Vec<&str> = Vec::new();
    for (k, v) in &eff_factors {
        if pipeline_clone.external_factors.contains_key(k) {
            external_keys.push(k.as_str());
        } else if let Some(cache) = precomputed_factors
            && let Some(fac_py) = cache.get(&(mask_str.clone(), v.clone()))
        {
            raw_factors_dict.set_item(k, fac_py.bind(py))?;
        } else {
            missing_exprs.push((k.as_str(), v.as_str()));
        }
    }
    if !missing_exprs.is_empty() {
        let factors_expr_dict = PyDict::new(py);
        for (k, v) in &missing_exprs {
            factors_expr_dict.set_item(*k, *v)?;
        }
        let eval_kw = PyDict::new(py);
        eval_kw.set_item("mask", mask_str.as_deref())?;
        eval_kw.set_item("batch_size", missing_exprs.len().max(1))?;
        eval_kw.set_item("max_threads", max_threads)?;
        let many = lab
            .getattr("factor")?
            .getattr("eval_many")?
            .call((&factors_expr_dict,), Some(&eval_kw))?;
        let failed: i64 = many.get_item("failed")?.extract().unwrap_or(0);
        if failed != 0 {
            let failures = many.get_item("failures")?;
            let items = failures.call_method0("items")?;
            if let Some(first) = items.try_iter()?.next() {
                let (fk, ferr): (String, Bound<'_, PyAny>) = first?.extract()?;
                return Err(PyRuntimeError::new_err(format!(
                    "Pipeline factor {fk:?} failed: {}",
                    ferr.str()?
                )));
            }
            return Err(PyRuntimeError::new_err("Pipeline factor evaluation failed"));
        }
        for (k, v) in mapping_entries(&many.get_item("factors")?, "many['factors']")? {
            raw_factors_dict.set_item(k, v)?;
        }
    }
    if !external_keys.is_empty() {
        // Resolve the lab's cutoff-bounded (dates, codes) axis from an evaluated DSL factor if
        // present, or from the lab's `close` panel when all pipeline factors are external.
        let (target_dates, target_codes, cutoff_iso): (Vec<String>, Vec<String>, Option<String>) = {
            let py_lab_ref = lab.extract::<PyRef<'_, PyLab>>()?;
            let inner_arc = Arc::clone(&py_lab_ref.inner);
            let cutoff_iso = {
                let g = checked_lab(&inner_arc)?;
                g.epoch_snapshot().and_then(|(ts, _)| {
                    let last_micros = ts.micros().saturating_sub(1);
                    chrono::DateTime::from_timestamp_micros(last_micros as i64)
                        .map(|dt| dt.date_naive().format("%Y-%m-%d").to_string())
                })
            };
            drop(py_lab_ref);

            if let Some((_, first_dsl)) = raw_factors_dict.iter().next()
                && let Ok(pf) = first_dsl.extract::<PyRef<'_, PyFactor>>()
            {
                let ds: Vec<String> = pf
                    .inner
                    .dates()
                    .iter()
                    .map(|d| alfars_lab::t2_weights::format_ymd(d.date()))
                    .collect();
                let cs: Vec<String> = match &pf.symbols {
                    Some(s) => s.clone(),
                    None => pf
                        .inner
                        .instruments()
                        .iter()
                        .map(|id| id.as_u64().to_string())
                        .collect(),
                };
                (ds, cs, cutoff_iso)
            } else {
                let raw_axis = py.detach(move || {
                    let mut g = checked_lab(&inner_arc)?;
                    let cap = g.budget_max_bytes().unwrap_or(8_589_934_592);
                    let eff_threads = max_threads.or_else(|| g.budget_max_threads());
                    alfars_lab::factor_matrix::eval_raw_factor_matrix_many(
                        &mut g,
                        &[("__ext_axis".to_string(), "close".to_string())],
                        "long",
                        None,
                        None,
                        "CN",
                        cap,
                        eff_threads,
                    )
                    .map_err(lab_err)
                })?;
                let ds: Vec<String> = raw_axis
                    .dates
                    .iter()
                    .map(|d| alfars_lab::t2_weights::format_ymd(d.date()))
                    .collect();
                (ds, raw_axis.codes, cutoff_iso)
            }
        };
        let mask_mat = match mask_str.as_deref() {
            Some(m) if !m.is_empty() => Some(eval_universe_mask_raw_direct(py, lab, m)?),
            _ => None,
        };
        let py_lab_ref = lab.extract::<PyRef<'_, PyLab>>()?;
        for k in &external_keys {
            if let Some(entry) = pipeline_clone.external_factors.get(*k) {
                let aligned = align_external_factor_to_lab(
                    &py_lab_ref,
                    entry,
                    k,
                    &target_dates,
                    &target_codes,
                    mask_mat.as_ref(),
                    cutoff_iso.as_deref(),
                )?;
                raw_factors_dict.set_item(*k, Bound::new(py, aligned)?)?;
            }
        }
    }
    // Preserve declared `Pipeline.factors` insertion order on `run.factors` and factor-only
    // positional blends so `eval_many` field-chunk packing never perturbs factor ordering.
    let factors_dict = PyDict::new(py);
    for (k, _) in &pipeline_clone.spec.factors {
        if let Some(val) = raw_factors_dict.get_item(k)? {
            factors_dict.set_item(k, val)?;
        }
    }
    let n_factors = factors_dict.len();

    // 4. Evaluate models (if declared)
    let models_out = PyDict::new(py);
    if let Some(ref model_entries) = pipeline_clone.spec.models
        && !model_entries.is_empty()
    {
        let all_label_free = model_entries.iter().all(|(_, m)| match m {
            ModelSpec::Linear(ls) => ls.model == "equal_weight" || ls.weights.is_some(),
            ModelSpec::Lgbm(_) | ModelSpec::OnlineExpert(_) => false,
        });
        let synth_fit_window: Option<Bound<'_, PyAny>> =
            if fit_window.is_none_or(|w| w.is_none()) && all_label_free {
                if let Some(inf_w) = inference_window
                    && !inf_w.is_none()
                    && let Ok((inf_start_obj, _)) =
                        inf_w.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()
                    && let Ok(inf_start) = normalize_naive_date(&inf_start_obj, "inference_window")
                {
                    let prior = inf_start.pred_opt().unwrap_or(inf_start);
                    let prior_s = prior.format("%Y-%m-%d").to_string();
                    Some(PyTuple::new(py, [prior_s.as_str(), prior_s.as_str()])?.into_any())
                } else {
                    None
                }
            } else {
                None
            };
        let eff_fit_window = match &synth_fit_window {
            Some(w) => Some(w),
            None => fit_window,
        };
        if eff_fit_window.is_none_or(|w| w.is_none())
            || inference_window.is_none_or(|w| w.is_none())
        {
            return Err(PyValueError::new_err(
                "Pipeline with models requires both fit_window= and inference_window=",
            ));
        }
        let fit_window = eff_fit_window;
        let strat_ns = lab.getattr("strat")?;
        for (m_name, m_spec) in model_entries {
            let feat_names =
                resolve_canonical_model_features(m_spec.features(), &pipeline_clone.spec.factors);
            let mut missing = Vec::new();
            let feat_map = PyDict::new(py);
            for f in &feat_names {
                if let Some(val) = factors_dict.get_item(f)? {
                    feat_map.set_item(f, val)?;
                } else {
                    missing.push(f.clone());
                }
            }
            if !missing.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "model {m_name:?} references unknown pipeline factor(s): {missing:?}"
                )));
            }

            let m_mask_py: Bound<'_, PyAny> = match m_spec.mask() {
                Some(m) => m.into_pyobject(py)?.into_any(),
                None => eff_mask_py.clone(),
            };

            let model_res = match m_spec {
                ModelSpec::Linear(ls) => {
                    let kw = PyDict::new(py);
                    kw.set_item("model", ls.model.as_str())?;
                    kw.set_item("label", ls.label.as_deref())?;
                    kw.set_item("mask", &m_mask_py)?;
                    kw.set_item("fit_window", fit_window)?;
                    kw.set_item("inference_window", inference_window)?;
                    kw.set_item("cadence_days", ls.cadence_days)?;
                    kw.set_item("fit_mode", ls.fit_mode.as_str())?;
                    kw.set_item("rolling_window_days", ls.rolling_window_days)?;
                    kw.set_item("purge_gap", ls.purge_gap)?;
                    kw.set_item("alpha", ls.alpha)?;
                    match &ls.alphas {
                        None => kw.set_item("alphas", py.None())?,
                        Some(v) => kw.set_item("alphas", PyTuple::new(py, v)?)?,
                    }
                    kw.set_item("l1_ratio", ls.l1_ratio)?;
                    kw.set_item("cv_folds", ls.cv_folds)?;
                    kw.set_item("positive", ls.positive)?;
                    kw.set_item("fit_intercept", ls.fit_intercept)?;
                    kw.set_item("l1_normalize", ls.l1_normalize)?;
                    kw.set_item("feature_transform", ls.feature_transform.as_str())?;
                    kw.set_item("impute", ls.impute.as_str())?;
                    kw.set_item("post_zscore", ls.post_zscore)?;
                    if let Some(ref wmap) = ls.weights {
                        let wd = PyDict::new(py);
                        for (wk, wv) in wmap {
                            wd.set_item(wk, *wv)?;
                        }
                        kw.set_item("weights", wd)?;
                    }
                    kw.set_item("min_feature_weight", ls.min_feature_weight)?;
                    kw.set_item("max_feature_weight", ls.max_feature_weight)?;
                    kw.set_item("max_threads", max_threads)?;
                    strat_ns
                        .getattr("research_linear")?
                        .call((&feat_map,), Some(&kw))?
                }
                ModelSpec::Lgbm(lg) => {
                    validate_lgbm_spec_monotone_af109(lg, &format!("Pipeline models[{m_name:?}]"))?;
                    let (mc_map, mc_vec) = extract_lgbm_spec_monotone(lg)?;
                    let kw = PyDict::new(py);
                    kw.set_item("fit_window", fit_window)?;
                    kw.set_item("inference_window", inference_window)?;
                    kw.set_item("cadence_days", lg.cadence_days)?;
                    kw.set_item("n_estimators", lg.n_estimators)?;
                    kw.set_item("label", lg.label.as_deref())?;
                    kw.set_item("mask", &m_mask_py)?;
                    kw.set_item("fit_mode", lg.fit_mode.as_str())?;
                    kw.set_item("rolling_window_days", lg.rolling_window_days)?;
                    kw.set_item("purge_gap", lg.purge_gap)?;
                    match &lg.lgbm_params {
                        None => kw.set_item("lgbm_params", py.None())?,
                        Some(map) => {
                            let pd = PyDict::new(py);
                            for (pk, pv) in map {
                                if pk != LGBM_MONOTONE_KEY {
                                    pd.set_item(pk, json_value_to_py(py, pv)?)?;
                                }
                            }
                            if pd.is_empty() {
                                kw.set_item("lgbm_params", py.None())?;
                            } else {
                                kw.set_item("lgbm_params", pd)?;
                            }
                        }
                    }
                    if let Some(map) = mc_map {
                        let md = PyDict::new(py);
                        for (mk, mv) in map {
                            md.set_item(mk, mv)?;
                        }
                        kw.set_item("monotone_constraints", md)?;
                    } else if let Some(vec) = mc_vec {
                        kw.set_item("monotone_constraints", PyList::new(py, vec)?)?;
                    } else {
                        kw.set_item("monotone_constraints", py.None())?;
                    }
                    kw.set_item("feature_transform", lg.feature_transform.as_str())?;
                    kw.set_item("post_zscore", lg.post_zscore)?;
                    kw.set_item("include_model_text", lg.include_model_text)?;
                    kw.set_item("max_threads", max_threads)?;
                    strat_ns
                        .getattr("research_lgbm")?
                        .call((&feat_map,), Some(&kw))?
                }
                ModelSpec::OnlineExpert(oe) => {
                    let kw = PyDict::new(py);
                    kw.set_item("fit_window", fit_window)?;
                    kw.set_item("inference_window", inference_window)?;
                    kw.set_item("method", oe.method.as_str())?;
                    kw.set_item("eta", oe.eta)?;
                    kw.set_item("alpha_share", oe.alpha_share)?;
                    kw.set_item("discount", oe.discount)?;
                    kw.set_item("loss", oe.loss.as_str())?;
                    kw.set_item("label", oe.label.as_deref())?;
                    kw.set_item("mask", &m_mask_py)?;
                    let pg_opt: Option<usize> = match oe.purge_gap {
                        Some(pg) => Some(usize::try_from(pg).map_err(|_| {
                            PyValueError::new_err(format!(
                                "OnlineExpertSpec.purge_gap must be >= 1 (got {pg})"
                            ))
                        })?),
                        None => None,
                    };
                    kw.set_item("purge_gap", pg_opt)?;
                    kw.set_item("min_obs", oe.min_obs)?;
                    kw.set_item("feature_transform", oe.feature_transform.as_str())?;
                    kw.set_item("post_zscore", oe.post_zscore)?;
                    kw.set_item("max_threads", max_threads)?;
                    strat_ns
                        .getattr("research_online")?
                        .call((&feat_map,), Some(&kw))?
                }
            };
            models_out.set_item(m_name, model_res)?;
        }
    }
    let n_models = models_out.len();

    // 5. Blend / signal stage
    // Convert any `OnlineExpertResult` to a `lag_sessions == 1` `Factor` for downstream
    // `strat.preview` / `opt.optimize` / `backtest` interoperability while preserving the
    // full `OnlineExpertResult` object inside `run.models[m_name]`.
    let signal: Bound<'_, PyAny> = if n_models > 0 {
        if n_models == 1 {
            let (first_k, first_v) = models_out
                .iter()
                .next()
                .ok_or_else(|| PyRuntimeError::new_err("empty models dict"))?;
            if first_v
                .extract::<PyRef<'_, super::ns::PyOnlineExpertResult>>()
                .is_ok()
            {
                let m_name: String = first_k.extract()?;
                first_v.call_method1("to_factor", (m_name.as_str(),))?
            } else {
                first_v
            }
        } else {
            let blend_models = PyDict::new(py);
            for (mk, mv) in models_out.iter() {
                if mv
                    .extract::<PyRef<'_, super::ns::PyOnlineExpertResult>>()
                    .is_ok()
                {
                    let m_name: String = mk.extract()?;
                    blend_models.set_item(mk, mv.call_method1("to_factor", (m_name.as_str(),))?)?;
                } else {
                    blend_models.set_item(mk, mv)?;
                }
            }
            if let Some(ref b) = pipeline_clone.spec.blend {
                let b_mask_py: Bound<'_, PyAny> = match &b.mask {
                    Some(m) => m.as_str().into_pyobject(py)?.into_any(),
                    None => eff_mask_py.clone(),
                };
                let pb = PyBlendSpec { inner: b.clone() };
                let kw = PyDict::new(py);
                kw.set_item("method", b.method.as_str())?;
                kw.set_item("weights", pb.weights(py)?)?;
                kw.set_item("mask", &b_mask_py)?;
                kw.set_item("missing_policy", b.missing_policy.as_str())?;
                lab.getattr("strat")?
                    .getattr("preview")?
                    .call((&blend_models,), Some(&kw))?
            } else {
                let kw = PyDict::new(py);
                kw.set_item("method", "zscore_average")?;
                kw.set_item("mask", &eff_mask_py)?;
                lab.getattr("strat")?
                    .getattr("preview")?
                    .call((&blend_models,), Some(&kw))?
            }
        }
    } else if n_factors == 0 {
        let synth_key = eff_factors
            .first()
            .map(|(k, _)| k.as_str())
            .unwrap_or(SYNTHETIC_ZERO_ALPHA_KEY);
        raw_factors_dict
            .get_item(synth_key)?
            .ok_or_else(|| PyRuntimeError::new_err("missing synthesized zero-alpha factor"))?
    } else if n_factors == 1 {
        factors_dict
            .values()
            .get_item(0)
            .map_err(|_| PyRuntimeError::new_err("empty factors dict"))?
    } else if let Some(ref b) = pipeline_clone.spec.blend {
        let b_mask_py: Bound<'_, PyAny> = match &b.mask {
            Some(m) => m.as_str().into_pyobject(py)?.into_any(),
            None => eff_mask_py.clone(),
        };
        let pb = PyBlendSpec { inner: b.clone() };
        let kw = PyDict::new(py);
        kw.set_item("method", b.method.as_str())?;
        kw.set_item("weights", pb.weights(py)?)?;
        kw.set_item("mask", &b_mask_py)?;
        kw.set_item("missing_policy", b.missing_policy.as_str())?;
        lab.getattr("strat")?
            .getattr("preview")?
            .call((&factors_dict,), Some(&kw))?
    } else {
        let kw = PyDict::new(py);
        kw.set_item("method", "rank_average")?;
        kw.set_item("mask", &eff_mask_py)?;
        lab.getattr("strat")?
            .getattr("preview")?
            .call((&factors_dict,), Some(&kw))?
    };

    // 6. Optimizer stage
    let opt_res: Option<Bound<'_, PyAny>> = if let Some(ref opt_spec) = pipeline_clone.optimizer {
        let has_mask = opt_spec.inner.mask_expr.is_some() || opt_spec.extras.mask_plane.is_some();
        let eff_opt = if !has_mask && !eff_mask_py.is_none() {
            opt_spec.with_mask(Some(&eff_mask_py))?
        } else {
            opt_spec.clone()
        };
        let kw = PyDict::new(py);
        kw.set_item("spec", Bound::new(py, eff_opt)?)?;
        kw.set_item("window", inference_window)?;
        kw.set_item("max_threads", max_threads)?;
        Some(
            lab.getattr("opt")?
                .getattr("optimize")?
                .call((&signal,), Some(&kw))?,
        )
    } else {
        None
    };

    // 7. Backtest stage
    let bt_res: Option<Bound<'_, PyAny>> =
        if run_backtest && let Some(ref exec_spec) = pipeline_clone.spec.execution {
            let bt_target = opt_res.as_ref().unwrap_or(&signal);
            let kw = PyDict::new(py);
            kw.set_item(
                "exec",
                Bound::new(
                    py,
                    PyExecutionSpec {
                        inner: exec_spec.clone(),
                    },
                )?,
            )?;
            kw.set_item("window", inference_window)?;
            kw.set_item("max_threads", max_threads)?;
            let bt = lab.getattr("backtest")?.call((bt_target,), Some(&kw))?;

            // AF-099: Auto-record strategy trial idempotently when TrialLedgerMode::Record is active.
            let should_record = if let Ok(py_lab) = lab.extract::<PyRef<'_, PyLab>>() {
                checked_lab(&py_lab.inner)
                    .map(|g| g.trial_ledger_mode() == alfars_lab::TrialLedgerMode::Record)
                    .unwrap_or(false)
            } else {
                false
            };
            if should_record {
                let pipe_fp = pipeline_clone.fingerprint(py)?;
                let exec_fp = exec_spec.fingerprint();
                let strat_name = strategy_name_override
                    .map(ToString::to_string)
                    .or_else(|| pipeline_clone.spec.name.clone())
                    .unwrap_or_else(|| format!("pipeline_{pipe_fp}"));
                let dates_vec: Vec<String> = py_mapping_get(&bt, "dates")?
                    .map(|v| {
                        let mut out = Vec::new();
                        for item in v.try_iter()? {
                            out.push(item?.str()?.to_string());
                        }
                        Ok::<_, PyErr>(out)
                    })
                    .transpose()?
                    .unwrap_or_default();
                let rets_vec: Vec<f64> = py_mapping_get(&bt, "returns")?
                    .map(|v| {
                        let mut out = Vec::new();
                        for item in v.try_iter()? {
                            out.push(item?.extract::<f64>()?);
                        }
                        Ok::<_, PyErr>(out)
                    })
                    .transpose()?
                    .unwrap_or_default();
                let sharpe_ann = py_mapping_get(&bt, "summary")?
                    .and_then(|s| opt_finite_f64(py_mapping_get(&s, "sharpe").ok().flatten()))
                    .unwrap_or(f64::NAN);
                if !dates_vec.is_empty() && dates_vec.len() == rets_vec.len() {
                    let scope_win = inf_win_iso.clone().unwrap_or_else(|| {
                        let first = dates_vec.first().cloned().unwrap_or_default();
                        let last = dates_vec.last().cloned().unwrap_or_default();
                        (first, last)
                    });
                    let (skewness, excess_kurtosis) = compute_return_moments(&rets_vec);
                    let n_obs = rets_vec.iter().filter(|v| v.is_finite()).count();
                    let record = alfars_lab::StrategyTrialRecord {
                        dataset_fingerprint: "default".to_string(),
                        eval_window: scope_win,
                        pipeline_fingerprint: pipe_fp,
                        exec_fingerprint: exec_fp,
                        strategy_name: strat_name,
                        sharpe_ann,
                        skewness,
                        excess_kurtosis,
                        n_obs,
                        daily_dates: dates_vec,
                        daily_returns: rets_vec,
                        recorded_at: now_rfc3339(),
                    };
                    let py_lab = lab.extract::<PyRef<'_, PyLab>>()?;
                    let guard = checked_lab(&py_lab.inner)?;
                    let _ = guard
                        .record_strategy_trial(record)
                        .map_err(map_ledger_err)?;
                }
            }
            Some(bt)
        } else {
            None
        };

    let has_opt = opt_res.is_some();
    let has_backtest = bt_res.is_some();
    let pipeline_py: Py<PyPipeline> = pipeline_obj.cast::<PyPipeline>()?.clone().unbind();

    Ok(PyPipelineRun {
        pipeline: pipeline_py,
        factors: factors_dict.into_any().unbind(),
        models: models_out.into_any().unbind(),
        signal: signal.unbind(),
        opt: opt_res.map(Bound::unbind).unwrap_or_else(|| py.None()),
        backtest: bt_res.map(Bound::unbind).unwrap_or_else(|| py.None()),
        lab: store_lab_ref.then(|| lab.clone().unbind()),
        fit_window: fit_win_iso,
        inference_window: inf_win_iso,
        n_factors,
        n_models,
        has_opt,
        has_backtest,
    })
}

/// Internal Rust orchestration entry point backing `AlfarsLab.run_pipeline(...)`.
pub(crate) fn run_pipeline_for_lab(
    py: Python<'_>,
    lab: &Bound<'_, PyAny>,
    pipeline: &Bound<'_, PyAny>,
    fit_window: Option<&Bound<'_, PyAny>>,
    inference_window: Option<&Bound<'_, PyAny>>,
    max_threads: Option<usize>,
    run_backtest: bool,
) -> PyResult<PyPipelineRun> {
    run_pipeline_impl(
        py,
        lab,
        pipeline,
        fit_window,
        inference_window,
        max_threads,
        run_backtest,
        None,
        None,
        true,
    )
}

/// Internal Rust orchestration entry point backing `AlfarsLab.run_pipelines(...)` (`AF-101`).
///
/// Deduplicates and evaluates shared `(mask, expr)` factor expressions across all pipelines
/// once, executes each pipeline without redundant factor computation or double-backtesting,
/// and assembles a `PipelineComparison` backed by `BacktestComparison` and optional `TrialLedger`
/// `n_eff` / `dsr_cum` accounting.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_pipelines_for_lab(
    py: Python<'_>,
    lab: &Bound<'_, PyAny>,
    pipelines: &Bound<'_, PyAny>,
    fit_window: Option<&Bound<'_, PyAny>>,
    inference_window: Option<&Bound<'_, PyAny>>,
    benchmark: Option<&Bound<'_, PyAny>>,
    benchmark_name: &str,
    max_threads: Option<usize>,
    run_backtest: bool,
) -> PyResult<PyPipelineComparison> {
    let entries = mapping_entries(pipelines, "run_pipelines(pipelines)")?;
    if entries.is_empty() {
        return Err(PyValueError::new_err(
            "run_pipelines requires a non-empty {name: Pipeline} mapping",
        ));
    }

    // Validate all values are `Pipeline`, register union of declared universes, and group
    // unique `(mask, expr)` pairs across all pipelines for single-pass evaluation.
    let default_mask_str: Option<String> = lab.getattr("default_mask")?.extract::<String>().ok();
    let mut parsed_pipes: Vec<(String, Bound<'_, PyAny>, PyPipeline)> =
        Vec::with_capacity(entries.len());
    let mut seen_univs: BTreeSet<String> = BTreeSet::new();
    let mut all_univ_dtos: Vec<UniverseSpecDto> = Vec::new();
    let mut grouped_exprs: BTreeMap<Option<String>, BTreeSet<String>> = BTreeMap::new();

    for (name, obj) in entries {
        let p_ref = obj.extract::<PyRef<'_, PyPipeline>>().map_err(|_| {
            PyTypeError::new_err(format!(
                "run_pipelines pipelines[{name:?}] must be a Pipeline (got {})",
                py_type_name(&obj)
            ))
        })?;
        let p_clone = p_ref.clone();
        drop(p_ref);
        for dto in &p_clone.spec.universes {
            if seen_univs.insert(dto.name.clone()) {
                all_univ_dtos.push(dto.clone());
            }
        }
        let eff_mask = p_clone
            .spec
            .mask
            .clone()
            .or_else(|| default_mask_str.clone());
        let set = grouped_exprs.entry(eff_mask).or_default();
        let eff_factors = effective_pipeline_factors(&p_clone.spec.factors);
        for (k, expr) in &eff_factors {
            if !p_clone.external_factors.contains_key(k) {
                set.insert(expr.clone());
            }
        }
        parsed_pipes.push((name, obj, p_clone));
    }

    if !all_univ_dtos.is_empty() {
        let mut univ_args = Vec::with_capacity(all_univ_dtos.len());
        for dto in &all_univ_dtos {
            univ_args.push(universe_dto_to_py(py, dto)?);
        }
        let args_tuple = PyTuple::new(py, univ_args)?;
        lab.getattr("universe")?
            .getattr("register")?
            .call(args_tuple, None)?;
    }

    // Evaluate shared factor union once per unique effective mask.
    let mut shared_cache: HashMap<(Option<String>, String), Py<PyAny>> = HashMap::new();
    let factor_ns = lab.getattr("factor")?;
    for (mask_opt, expr_set) in grouped_exprs {
        if expr_set.is_empty() {
            continue;
        }
        let expr_dict = PyDict::new(py);
        let mut key_to_expr: Vec<(String, String)> = Vec::with_capacity(expr_set.len());
        for (idx, expr) in expr_set.into_iter().enumerate() {
            let key = format!("__shared_f_{idx}");
            expr_dict.set_item(&key, &expr)?;
            key_to_expr.push((key, expr));
        }
        let eval_kw = PyDict::new(py);
        eval_kw.set_item("mask", mask_opt.as_deref())?;
        eval_kw.set_item("batch_size", key_to_expr.len().max(1))?;
        eval_kw.set_item("max_threads", max_threads)?;
        let many = factor_ns
            .getattr("eval_many")?
            .call((&expr_dict,), Some(&eval_kw))?;
        let failed: i64 = many.get_item("failed")?.extract().unwrap_or(0);
        if failed != 0 {
            let failures = many.get_item("failures")?;
            let items = failures.call_method0("items")?;
            if let Some(first) = items.try_iter()?.next() {
                let (fk, ferr): (String, Bound<'_, PyAny>) = first?.extract()?;
                return Err(PyRuntimeError::new_err(format!(
                    "run_pipelines shared factor {fk:?} failed: {}",
                    ferr.str()?
                )));
            }
            return Err(PyRuntimeError::new_err(
                "run_pipelines shared factor evaluation failed",
            ));
        }
        let fac_map = many.get_item("factors")?;
        for (key, expr) in key_to_expr {
            if let Some(val) = py_mapping_get(&fac_map, &key)? {
                shared_cache.insert((mask_opt.clone(), expr), val.unbind());
            }
        }
    }

    // Execute each pipeline reusing the shared evaluated factor cache.
    let runs_dict = PyDict::new(py);
    let bt_dict = PyDict::new(py);
    let mut name_to_fp: Vec<(String, String)> = Vec::with_capacity(parsed_pipes.len());

    for (name, pipe_obj, pipe_clone) in &parsed_pipes {
        let pipe_fp = pipe_clone.fingerprint(py)?;
        let run = run_pipeline_impl(
            py,
            lab,
            pipe_obj,
            fit_window,
            inference_window,
            max_threads,
            run_backtest,
            Some(&shared_cache),
            Some(name.as_str()),
            true,
        )?;
        if run.has_backtest {
            bt_dict.set_item(name.as_str(), run.backtest.bind(py))?;
        }
        runs_dict.set_item(name.as_str(), Bound::new(py, run)?)?;
        name_to_fp.push((name.clone(), pipe_fp));
    }

    // Resolve optional benchmark (str symbol/expr or precomputed BacktestResult).
    let bm_obj: Option<Bound<'_, PyAny>> = match benchmark {
        Some(bm) if !bm.is_none() => {
            if let Ok(bm_str) = bm.extract::<String>() {
                let kw = PyDict::new(py);
                if let Some(iw) = inference_window
                    && !iw.is_none()
                {
                    kw.set_item("window", iw)?;
                }
                Some(lab.getattr("benchmark")?.call((bm_str,), Some(&kw))?)
            } else {
                Some(bm.clone())
            }
        }
        _ => None,
    };

    // Build BacktestComparison directly via `BacktestComparison.from_results` (or constructor).
    let cmp_cls = py.get_type::<PyBacktestComparison>();
    let cmp_kw = PyDict::new(py);
    if let Some(ref bm) = bm_obj {
        cmp_kw.set_item("benchmark", bm)?;
    }
    cmp_kw.set_item("benchmark_name", benchmark_name)?;
    let cmp_obj = if cmp_cls.hasattr("from_results")? {
        cmp_cls.call_method("from_results", (&bt_dict,), Some(&cmp_kw))?
    } else {
        cmp_cls.call((&bt_dict,), Some(&cmp_kw))?
    };

    // Query TrialLedger for cumulative n_eff / dsr_cum when active.
    let mut n_eff: Option<f64> = None;
    let mut dsr_cum: BTreeMap<String, f64> = BTreeMap::new();
    if let Ok(py_lab) = lab.extract::<PyRef<'_, PyLab>>()
        && let Ok(guard) = checked_lab(&py_lab.inner)
        && guard.trial_ledger_mode() != alfars_lab::TrialLedgerMode::Off
    {
        let asset_class = guard
            .trial_ledger()
            .map_or("default", |l| l.config().asset_class.as_str());
        let scope_win = opt_window_to_iso_pair(inference_window, "inference_window")?
            .unwrap_or_else(|| (String::new(), String::new()));
        let scope = build_scope_key(asset_class, alfars_lab::TrialSplitRole::Val, scope_win);
        if let Ok(summary) = guard.query_strategy_ledger(&scope)
            && summary.n_strategies > 0
        {
            if summary.n_eff.is_finite() {
                n_eff = Some(summary.n_eff);
            }
            for (strat_name, fp) in &name_to_fp {
                if let Some(entry) = summary
                    .entries
                    .iter()
                    .find(|e| e.record.pipeline_fingerprint == *fp)
                    && entry.cumulative_dsr.is_finite()
                {
                    dsr_cum.insert(strat_name.clone(), entry.cumulative_dsr);
                }
            }
        }
    }

    Ok(PyPipelineComparison {
        runs: runs_dict.unbind(),
        comparison: cmp_obj.unbind(),
        n_eff,
        dsr_cum,
    })
}

fn update_per_key_max(map: &mut BTreeMap<String, f64>, key: &str, diff: f64) {
    let entry = map.entry(key.to_string()).or_insert(0.0);
    if diff.is_nan() || entry.is_nan() {
        *entry = f64::NAN;
    } else if diff > *entry {
        *entry = diff;
    }
}

struct DetailedMatrixCompare {
    max_abs_diff: f64,
    n_dates: usize,
    n_symbols: usize,
    first_violation: Option<TruncationViolation>,
}

/// Detailed aligned matrix comparison mirroring `alfars_lab::pipeline::compare_aligned_matrices`
/// while capturing the exact first `(trade_date, symbol, full_val, trunc_val, abs_diff)` cell
/// violating `tol` (`AF-100`).
#[allow(clippy::too_many_arguments)]
fn compare_aligned_matrices_detailed(
    full_mat: &RawMatrix,
    trunc_mat: &RawMatrix,
    start_iso: Option<&str>,
    trunc_iso: &str,
    check_future_zero: bool,
    tol: f64,
    key: &str,
) -> DetailedMatrixCompare {
    let f_ncols = full_mat.symbols.len();
    let t_ncols = trunc_mat.symbols.len();
    if full_mat.values.len() != full_mat.dates.len() * f_ncols
        || trunc_mat.values.len() != trunc_mat.dates.len() * t_ncols
    {
        return DetailedMatrixCompare {
            max_abs_diff: f64::INFINITY,
            n_dates: 0,
            n_symbols: 0,
            first_violation: Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: trunc_iso.to_string(),
                symbol: "<shape_mismatch>".to_string(),
                full_val: f64::NAN,
                trunc_val: f64::NAN,
                abs_diff: f64::INFINITY,
            }),
        };
    }

    let mut f_d_idx: HashMap<&str, usize> = HashMap::with_capacity(full_mat.dates.len());
    for (i, d) in full_mat.dates.iter().enumerate() {
        f_d_idx.insert(d.as_str(), i);
    }
    let mut t_d_idx: HashMap<&str, usize> = HashMap::with_capacity(trunc_mat.dates.len());
    for (i, d) in trunc_mat.dates.iter().enumerate() {
        t_d_idx.insert(d.as_str(), i);
    }
    let mut f_s_idx: HashMap<&str, usize> = HashMap::with_capacity(full_mat.symbols.len());
    for (j, s) in full_mat.symbols.iter().enumerate() {
        f_s_idx.insert(s.as_str(), j);
    }
    let mut t_s_idx: HashMap<&str, usize> = HashMap::with_capacity(trunc_mat.symbols.len());
    for (j, s) in trunc_mat.symbols.iter().enumerate() {
        t_s_idx.insert(s.as_str(), j);
    }

    let mut common_dates: Vec<&str> = f_d_idx
        .keys()
        .copied()
        .filter(|&d| {
            t_d_idx.contains_key(d) && d <= trunc_iso && start_iso.is_none_or(|start| d >= start)
        })
        .collect();
    common_dates.sort_unstable();

    let mut common_syms: Vec<&str> = f_s_idx
        .keys()
        .copied()
        .filter(|&s| t_s_idx.contains_key(s))
        .collect();
    common_syms.sort_unstable();

    let n_dates = common_dates.len();
    let n_symbols = common_syms.len();
    if n_dates == 0 || n_symbols == 0 {
        return DetailedMatrixCompare {
            max_abs_diff: f64::INFINITY,
            n_dates,
            n_symbols,
            first_violation: Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: trunc_iso.to_string(),
                symbol: "<empty_intersection>".to_string(),
                full_val: f64::NAN,
                trunc_val: f64::NAN,
                abs_diff: f64::INFINITY,
            }),
        };
    }

    let mut max_diff = 0.0_f64;
    let mut saw_nan_diff = false;
    let mut first_violation: Option<TruncationViolation> = None;

    for &d_str in &common_dates {
        let (Some(&rf), Some(&rt)) = (f_d_idx.get(d_str), t_d_idx.get(d_str)) else {
            continue;
        };
        let f_row_off = rf * f_ncols;
        let t_row_off = rt * t_ncols;
        for &s_str in &common_syms {
            let (Some(&cf), Some(&ct)) = (f_s_idx.get(s_str), t_s_idx.get(s_str)) else {
                continue;
            };
            let a = full_mat
                .values
                .get(f_row_off + cf)
                .copied()
                .unwrap_or(f64::NAN);
            let b = trunc_mat
                .values
                .get(t_row_off + ct)
                .copied()
                .unwrap_or(f64::NAN);
            let a_nan = a.is_nan();
            let b_nan = b.is_nan();
            if a_nan != b_nan {
                if first_violation.is_none() {
                    first_violation = Some(TruncationViolation {
                        trunc_date: trunc_iso.to_string(),
                        key: key.to_string(),
                        trade_date: d_str.to_string(),
                        symbol: s_str.to_string(),
                        full_val: a,
                        trunc_val: b,
                        abs_diff: f64::INFINITY,
                    });
                }
                return DetailedMatrixCompare {
                    max_abs_diff: f64::INFINITY,
                    n_dates,
                    n_symbols,
                    first_violation,
                };
            }
            if !a_nan {
                let d = (a - b).abs();
                if d.is_nan() {
                    saw_nan_diff = true;
                    if first_violation.is_none() {
                        first_violation = Some(TruncationViolation {
                            trunc_date: trunc_iso.to_string(),
                            key: key.to_string(),
                            trade_date: d_str.to_string(),
                            symbol: s_str.to_string(),
                            full_val: a,
                            trunc_val: b,
                            abs_diff: d,
                        });
                    }
                } else {
                    if d > max_diff {
                        max_diff = d;
                    }
                    if d > tol && first_violation.is_none() {
                        first_violation = Some(TruncationViolation {
                            trunc_date: trunc_iso.to_string(),
                            key: key.to_string(),
                            trade_date: d_str.to_string(),
                            symbol: s_str.to_string(),
                            full_val: a,
                            trunc_val: b,
                            abs_diff: d,
                        });
                    }
                }
            }
        }
    }
    if saw_nan_diff {
        max_diff = f64::NAN;
    }

    if check_future_zero {
        let mut extra_syms: Vec<&str> = full_mat
            .symbols
            .iter()
            .map(String::as_str)
            .filter(|s| !t_s_idx.contains_key(s))
            .collect();
        extra_syms.sort_unstable();
        if !extra_syms.is_empty() {
            let mut extra_max = 0.0_f64;
            let mut found_non_nan = false;
            for &d_str in &common_dates {
                let Some(&rf) = f_d_idx.get(d_str) else {
                    continue;
                };
                let f_row_off = rf * f_ncols;
                for &s_str in &extra_syms {
                    let Some(&cf) = f_s_idx.get(s_str) else {
                        continue;
                    };
                    let v = full_mat
                        .values
                        .get(f_row_off + cf)
                        .copied()
                        .unwrap_or(f64::NAN);
                    if !v.is_nan() {
                        found_non_nan = true;
                        let av = v.abs();
                        if av > extra_max {
                            extra_max = av;
                        }
                        if av > tol && first_violation.is_none() {
                            first_violation = Some(TruncationViolation {
                                trunc_date: trunc_iso.to_string(),
                                key: key.to_string(),
                                trade_date: d_str.to_string(),
                                symbol: s_str.to_string(),
                                full_val: v,
                                trunc_val: 0.0,
                                abs_diff: av,
                            });
                        }
                    }
                }
            }
            if found_non_nan && !max_diff.is_nan() && extra_max > max_diff {
                max_diff = extra_max;
            }
        }
    }

    DetailedMatrixCompare {
        max_abs_diff: max_diff,
        n_dates,
        n_symbols,
        first_violation,
    }
}

struct DetailedUniverseCompare {
    mismatches: usize,
    n_dates: usize,
    n_symbols: usize,
    max_abs_diff: f64,
    first_violation: Option<TruncationViolation>,
}

/// Exact PIT universe membership comparison across `[start_iso, trunc_iso]`
/// returning total mismatch cell count AND the first mismatching `(trade_date, symbol)` (`AF-100`).
fn compare_universe_matrices_detailed(
    full_u: &RawMatrix,
    trunc_u: &RawMatrix,
    start_iso: &str,
    trunc_iso: &str,
    key: &str,
) -> DetailedUniverseCompare {
    let f_ncols = full_u.symbols.len();
    let t_ncols = trunc_u.symbols.len();

    let mut f_d: HashMap<&str, usize> = HashMap::with_capacity(full_u.dates.len());
    for (i, d) in full_u.dates.iter().enumerate() {
        f_d.insert(d.as_str(), i);
    }
    let mut t_d: HashMap<&str, usize> = HashMap::with_capacity(trunc_u.dates.len());
    for (i, d) in trunc_u.dates.iter().enumerate() {
        t_d.insert(d.as_str(), i);
    }
    let mut f_c: HashMap<&str, usize> = HashMap::with_capacity(full_u.symbols.len());
    for (j, c) in full_u.symbols.iter().enumerate() {
        f_c.insert(c.as_str(), j);
    }
    let mut t_c: HashMap<&str, usize> = HashMap::with_capacity(trunc_u.symbols.len());
    for (j, c) in trunc_u.symbols.iter().enumerate() {
        t_c.insert(c.as_str(), j);
    }

    let mut all_dates_set: BTreeSet<&str> = BTreeSet::new();
    for &d in f_d.keys().chain(t_d.keys()) {
        if d >= start_iso && d <= trunc_iso {
            all_dates_set.insert(d);
        }
    }

    let mut both_dates: Vec<&str> = Vec::with_capacity(all_dates_set.len());
    let mut first_violation: Option<TruncationViolation> = None;
    for &d in &all_dates_set {
        let in_f = f_d.contains_key(d);
        let in_t = t_d.contains_key(d);
        if in_f && in_t {
            both_dates.push(d);
        } else if first_violation.is_none() {
            first_violation = Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: d.to_string(),
                symbol: "<date_axis_mismatch>".to_string(),
                full_val: if in_f { 1.0 } else { 0.0 },
                trunc_val: if in_t { 1.0 } else { 0.0 },
                abs_diff: 1.0,
            });
        }
    }

    let mut mismatches: usize = 0;
    let missing_dates = all_dates_set.len().saturating_sub(both_dates.len());
    if missing_dates > 0 {
        mismatches += missing_dates * f_ncols.max(t_ncols).max(1);
    }

    let mut common_syms: Vec<&str> = f_c
        .keys()
        .copied()
        .filter(|&s| t_c.contains_key(s))
        .collect();
    common_syms.sort_unstable();

    let n_dates = both_dates.len();
    let n_symbols = common_syms.len();
    if both_dates.is_empty() {
        return DetailedUniverseCompare {
            mismatches,
            n_dates,
            n_symbols,
            max_abs_diff: if mismatches > 0 { 1.0 } else { 0.0 },
            first_violation,
        };
    }

    for &d in &both_dates {
        let (Some(&fr), Some(&tr)) = (f_d.get(d), t_d.get(d)) else {
            continue;
        };
        let f_off = fr * f_ncols;
        let t_off = tr * t_ncols;
        for &s in &common_syms {
            let (Some(&fc), Some(&tc)) = (f_c.get(s), t_c.get(s)) else {
                continue;
            };
            let fa = full_u.values.get(f_off + fc).copied().unwrap_or(f64::NAN);
            let ta = trunc_u.values.get(t_off + tc).copied().unwrap_or(f64::NAN);
            let fb = fa.is_finite() && fa != 0.0;
            let tb = ta.is_finite() && ta != 0.0;
            if fb != tb {
                mismatches += 1;
                if first_violation.is_none() {
                    first_violation = Some(TruncationViolation {
                        trunc_date: trunc_iso.to_string(),
                        key: key.to_string(),
                        trade_date: d.to_string(),
                        symbol: s.to_string(),
                        full_val: if fb { 1.0 } else { 0.0 },
                        trunc_val: if tb { 1.0 } else { 0.0 },
                        abs_diff: 1.0,
                    });
                }
            }
        }
    }

    let mut only_f: Vec<&str> = f_c
        .keys()
        .copied()
        .filter(|s| !t_c.contains_key(s))
        .collect();
    only_f.sort_unstable();
    if !only_f.is_empty() {
        for &d in &both_dates {
            let Some(&fr) = f_d.get(d) else {
                continue;
            };
            let f_off = fr * f_ncols;
            for &s in &only_f {
                let Some(&fc) = f_c.get(s) else {
                    continue;
                };
                let fa = full_u.values.get(f_off + fc).copied().unwrap_or(f64::NAN);
                if fa.is_finite() && fa != 0.0 {
                    mismatches += 1;
                    if first_violation.is_none() {
                        first_violation = Some(TruncationViolation {
                            trunc_date: trunc_iso.to_string(),
                            key: key.to_string(),
                            trade_date: d.to_string(),
                            symbol: s.to_string(),
                            full_val: 1.0,
                            trunc_val: 0.0,
                            abs_diff: 1.0,
                        });
                    }
                }
            }
        }
    }

    let mut only_t: Vec<&str> = t_c
        .keys()
        .copied()
        .filter(|s| !f_c.contains_key(s))
        .collect();
    only_t.sort_unstable();
    if !only_t.is_empty() {
        for &d in &both_dates {
            let Some(&tr) = t_d.get(d) else {
                continue;
            };
            let t_off = tr * t_ncols;
            for &s in &only_t {
                let Some(&tc) = t_c.get(s) else {
                    continue;
                };
                let ta = trunc_u.values.get(t_off + tc).copied().unwrap_or(f64::NAN);
                if ta.is_finite() && ta != 0.0 {
                    mismatches += 1;
                    if first_violation.is_none() {
                        first_violation = Some(TruncationViolation {
                            trunc_date: trunc_iso.to_string(),
                            key: key.to_string(),
                            trade_date: d.to_string(),
                            symbol: s.to_string(),
                            full_val: 0.0,
                            trunc_val: 1.0,
                            abs_diff: 1.0,
                        });
                    }
                }
            }
        }
    }

    DetailedUniverseCompare {
        mismatches,
        n_dates,
        n_symbols,
        max_abs_diff: if mismatches > 0 { 1.0 } else { 0.0 },
        first_violation,
    }
}

/// Resolve `universes` argument (`None`, `"all"`, single registered universe `str`, or
/// `Sequence[str]`) against the Lab's registered `UniverseSpec` / `field_universes`
/// plus optional pipeline-declared universes (`AF-100`).
fn resolve_audit_universes(
    universes: Option<&Bound<'_, PyAny>>,
    registered: &BTreeSet<String>,
) -> PyResult<Vec<String>> {
    let Some(obj) = universes else {
        return Ok(Vec::new());
    };
    if obj.is_none() {
        return Ok(Vec::new());
    }
    if let Ok(s) = obj.extract::<String>() {
        if s == "all" {
            if registered.is_empty() {
                return Err(PyValueError::new_err(
                    "audit_truncation(universes='all') found no registered universes on lab",
                ));
            }
            return Ok(registered.iter().cloned().collect());
        }
        if !registered.contains(&s) {
            return Err(PyValueError::new_err(format!(
                "audit_truncation: unknown universe {s:?} (registered: {:?})",
                registered.iter().collect::<Vec<_>>()
            )));
        }
        return Ok(vec![s]);
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for item in obj.try_iter()? {
        let name: String = item?
            .extract()
            .map_err(|_| PyTypeError::new_err("audit_truncation universes elements must be str"))?;
        if !registered.contains(&name) {
            return Err(PyValueError::new_err(format!(
                "audit_truncation: unknown universe {name:?} (registered: {:?})",
                registered.iter().collect::<Vec<_>>()
            )));
        }
        if seen.insert(name.clone()) {
            out.push(name);
        }
    }
    Ok(out)
}

/// Immutable snapshot of Lab configuration + source lineage used by worker threads
/// inside `_audit_truncation_py`.
struct AuditSnapshot {
    lab_cls: Py<PyAny>,
    pipeline_py: Py<PyPipeline>,
    pipeline_universes: Vec<UniverseSpecDto>,
    audit_mask_name: Option<String>,
    extra_universes: Vec<String>,
    orig_start: NaiveDate,
    norm_fit: Option<(NaiveDate, NaiveDate)>,
    norm_inf: Option<(NaiveDate, NaiveDate)>,
    max_threads: Option<usize>,
    budget_max_bytes: Option<u64>,
    budget_max_threads: Option<usize>,
    reg_specs: Vec<Py<PyAny>>,
    field_univs: Vec<(String, String)>,
    default_mask: Option<String>,
    // Source lineage
    data_spec: Option<Py<PyAny>>,
    in_memory_state: Option<InMemoryLabState>,
    warmup_start: Py<PyAny>,
    market: String,
    scope: String,
    // Parquet/DataFrame lineage (when data_spec is None)
    src_path: Option<String>,
    date_col: String,
    partition_keys: Vec<String>,
    calendar_source: Option<String>,
    fields: Py<PyAny>,
    rename: Py<PyAny>,
    aliases: Py<PyAny>,
    custom_fields: Py<PyAny>,
    allow_custom_fields: bool,
}

struct BranchOutput {
    signal: RawMatrix,
    opt: Option<RawMatrix>,
    univ_raw: Option<RawMatrix>,
    extra_univs: BTreeMap<String, RawMatrix>,
    elapsed_ms: f64,
}

type TruncLabOutputs = (
    RawMatrix,
    Option<RawMatrix>,
    Option<RawMatrix>,
    BTreeMap<String, RawMatrix>,
);

fn setup_and_run_trunc_lab(
    py: Python<'_>,
    snap: &AuditSnapshot,
    trunc_lab: &Bound<'_, PyAny>,
    t_star: NaiveDate,
) -> PyResult<TruncLabOutputs> {
    if snap.budget_max_bytes.is_some() || snap.budget_max_threads.is_some() {
        let bkw = PyDict::new(py);
        bkw.set_item("max_bytes", snap.budget_max_bytes)?;
        bkw.set_item("max_threads", snap.budget_max_threads)?;
        trunc_lab.getattr("set_budget")?.call((), Some(&bkw))?;
    }
    let t_star_py = naive_date_to_py(py, t_star)?;
    let orig_start_py = naive_date_to_py(py, snap.orig_start)?;
    trunc_lab.call_method1("set_cutoff", (&t_star_py,))?;
    trunc_lab.call_method1("set_data_range", (&orig_start_py, &t_star_py))?;

    if !snap.reg_specs.is_empty() {
        let args = PyTuple::new(py, snap.reg_specs.iter().map(|s| s.bind(py)))?;
        trunc_lab
            .getattr("universe")?
            .getattr("register")?
            .call(args, None)?;
    } else {
        for (u_name, u_expr) in &snap.field_univs {
            trunc_lab
                .getattr("universe")?
                .call_method1("from_field", (u_name.as_str(), u_expr.as_str()))?;
        }
    }
    if !snap.pipeline_universes.is_empty() {
        let mut pu = Vec::with_capacity(snap.pipeline_universes.len());
        for dto in &snap.pipeline_universes {
            pu.push(universe_dto_to_py(py, dto)?);
        }
        let args = PyTuple::new(py, pu)?;
        trunc_lab
            .getattr("universe")?
            .getattr("register")?
            .call(args, None)?;
    }
    if let Some(ref dm) = snap.default_mask {
        trunc_lab.call_method1("set_default_mask", (dm.as_str(),))?;
    }

    let trunc_univ = if let Some(ref mask_name) = snap.audit_mask_name {
        Some(eval_universe_mask_raw_direct(py, trunc_lab, mask_name)?)
    } else {
        None
    };

    let mut extra_univs = BTreeMap::new();
    for u_name in &snap.extra_universes {
        extra_univs.insert(
            u_name.clone(),
            eval_universe_mask_raw_direct(py, trunc_lab, u_name)?,
        );
    }

    let fit_py = match snap.norm_fit {
        None => None,
        Some((s, e)) => Some(PyTuple::new(
            py,
            [naive_date_to_py(py, s)?, naive_date_to_py(py, e)?],
        )?),
    };
    let inf_py = match snap.norm_inf {
        None => None,
        Some((s, e)) => Some(PyTuple::new(
            py,
            [
                naive_date_to_py(py, s)?,
                naive_date_to_py(py, e.min(t_star))?,
            ],
        )?),
    };

    let run = run_pipeline_impl(
        py,
        trunc_lab,
        snap.pipeline_py.bind(py).as_any(),
        fit_py.as_ref().map(|t| t.as_any()),
        inf_py.as_ref().map(|t| t.as_any()),
        snap.max_threads,
        false,
        None,
        None,
        false,
    )?;

    let sig_mat = extract_matrix_with_axes(py, run.signal.bind(py))?;
    let opt_mat = if !run.opt.is_none(py) {
        Some(extract_matrix_with_axes(py, run.opt.bind(py))?)
    } else {
        None
    };
    Ok((sig_mat, opt_mat, trunc_univ, extra_univs))
}

fn run_one_trunc_branch(snap: &AuditSnapshot, t_star: NaiveDate) -> PyResult<BranchOutput> {
    let t0 = Instant::now();

    if let Some(data_spec) = snap.data_spec.as_ref() {
        let (sig, opt, univ, extra_univs) = Python::attach(|py| -> PyResult<_> {
            let ds = data_spec.bind(py);
            let kw = PyDict::new(py);
            kw.set_item("cutoff", naive_date_to_py(py, t_star)?)?;
            kw.set_item("warmup_start", snap.warmup_start.bind(py))?;
            kw.set_item("cache_dir", py.None())?;
            kw.set_item("market", snap.market.as_str())?;
            kw.set_item("scope", snap.scope.as_str())?;
            let trunc_lab = snap
                .lab_cls
                .bind(py)
                .getattr("from_data_spec")?
                .call((ds,), Some(&kw))?;
            let res = setup_and_run_trunc_lab(py, snap, &trunc_lab, t_star);
            drop(trunc_lab.call_method0("close"));
            res
        })?;
        return Ok(BranchOutput {
            signal: sig,
            opt,
            univ_raw: univ,
            extra_univs,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    if let Some(ref mem_state) = snap.in_memory_state {
        // Pure-Rust in-memory physical truncation (ZERO temp Parquet files, runs GIL-free!)
        let trunc_py_lab = clone_truncated_in_memory_impl(mem_state, t_star)?;
        let (sig, opt, univ, extra_univs) = Python::attach(|py| -> PyResult<_> {
            let trunc_lab = Bound::new(py, trunc_py_lab)?.into_any();
            let res = setup_and_run_trunc_lab(py, snap, &trunc_lab, t_star);
            drop(trunc_lab.call_method0("close"));
            res
        })?;
        return Ok(BranchOutput {
            signal: sig,
            opt,
            univ_raw: univ,
            extra_univs,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // Pure-Rust physical Parquet & calendar truncation (ZERO Polars, runs GIL-free!)
    let tmp_dir = tempfile::Builder::new()
        .prefix("alfars_trunc_audit_")
        .tempdir()
        .map_err(|e| PyRuntimeError::new_err(format!("failed to create temp dir: {e}")))?;
    let trunc_pq = tmp_dir.path().join("panel_trunc.parquet");
    let src_path_str = snap
        .src_path
        .as_deref()
        .ok_or_else(|| PyRuntimeError::new_err("audit_truncation: source meta missing 'path'"))?;
    filter_parquet_physically(
        Path::new(src_path_str),
        &snap.date_col,
        t_star,
        &trunc_pq,
        &snap.partition_keys,
    )
    .map_err(map_data_error)?;

    let trunc_cal_path = if let Some(ref cal_src) = snap.calendar_source
        && Path::new(cal_src).is_file()
    {
        let out_cal = tmp_dir.path().join("trade_cal_trunc.parquet");
        filter_calendar_parquet_physically(Path::new(cal_src), t_star, &out_cal)
            .map_err(map_data_error)?;
        Some(out_cal)
    } else {
        None
    };

    let (sig, opt, univ, extra_univs) = Python::attach(|py| -> PyResult<_> {
        let kw = PyDict::new(py);
        kw.set_item("symbols", py.None())?;
        kw.set_item("fields", snap.fields.bind(py))?;
        kw.set_item("rename", snap.rename.bind(py))?;
        kw.set_item("aliases", snap.aliases.bind(py))?;
        match &trunc_cal_path {
            None => kw.set_item("calendar_source", py.None())?,
            Some(p) => kw.set_item("calendar_source", p.to_string_lossy().as_ref())?,
        }
        kw.set_item("layout", "1d_panel")?;
        kw.set_item("partition_keys", PyList::empty(py))?;
        kw.set_item("custom_fields", snap.custom_fields.bind(py))?;
        kw.set_item("allow_custom_fields", snap.allow_custom_fields)?;
        kw.set_item("market", snap.market.as_str())?;
        kw.set_item("scope", snap.scope.as_str())?;

        let trunc_lab = snap
            .lab_cls
            .bind(py)
            .getattr("from_parquet")?
            .call((trunc_pq.to_string_lossy().as_ref(),), Some(&kw))?;
        let res = setup_and_run_trunc_lab(py, snap, &trunc_lab, t_star);
        drop(trunc_lab.call_method0("close"));
        res
    })?;

    Ok(BranchOutput {
        signal: sig,
        opt,
        univ_raw: univ,
        extra_univs,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

fn run_full_branch(lab_py: &Py<PyAny>, snap: &AuditSnapshot) -> PyResult<BranchOutput> {
    let t0 = Instant::now();
    let (sig, opt, univ, extra_univs) = Python::attach(|py| -> PyResult<_> {
        let lab = lab_py.bind(py);
        let fit_py = match snap.norm_fit {
            None => None,
            Some((s, e)) => Some(PyTuple::new(
                py,
                [naive_date_to_py(py, s)?, naive_date_to_py(py, e)?],
            )?),
        };
        let inf_py = match snap.norm_inf {
            None => None,
            Some((s, e)) => Some(PyTuple::new(
                py,
                [naive_date_to_py(py, s)?, naive_date_to_py(py, e)?],
            )?),
        };
        let run = run_pipeline_impl(
            py,
            lab,
            snap.pipeline_py.bind(py).as_any(),
            fit_py.as_ref().map(|t| t.as_any()),
            inf_py.as_ref().map(|t| t.as_any()),
            snap.max_threads,
            false,
            None,
            None,
            false,
        )?;
        let univ_raw = if let Some(ref mask_name) = snap.audit_mask_name {
            Some(eval_universe_mask_raw_direct(py, lab, mask_name)?)
        } else {
            None
        };
        let mut extra_univs = BTreeMap::new();
        for u_name in &snap.extra_universes {
            extra_univs.insert(
                u_name.clone(),
                eval_universe_mask_raw_direct(py, lab, u_name)?,
            );
        }
        let sig_mat = extract_matrix_with_axes(py, run.signal.bind(py))?;
        let opt_mat = if !run.opt.is_none(py) {
            Some(extract_matrix_with_axes(py, run.opt.bind(py))?)
        } else {
            None
        };
        Ok((sig_mat, opt_mat, univ_raw, extra_univs))
    })?;
    Ok(BranchOutput {
        signal: sig,
        opt,
        univ_raw: univ,
        extra_univs,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Extract single `Factor` or `Mapping[str, Factor]` (or `eval_many` envelope, `AF-139`)
/// returned by a callback builder_fn.
fn extract_callback_factors(
    py: Python<'_>,
    result_obj: &Bound<'_, PyAny>,
) -> PyResult<Vec<(String, RawMatrix)>> {
    if let Some(unwrapped) = unwrap_eval_many_envelope(result_obj, "audit_truncation callback")? {
        return extract_callback_factors(py, unwrapped.as_any());
    }
    if result_obj.extract::<PyRef<'_, PyFactor>>().is_ok() {
        let mat = extract_matrix_with_axes(py, result_obj)?;
        return Ok(vec![("__factor__".to_string(), mat)]);
    }
    if is_mapping(result_obj) {
        let items = result_obj.call_method0("items")?;
        let mut out: Vec<(String, RawMatrix)> = Vec::new();
        for entry in items.try_iter()? {
            let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
            let key = k.extract::<String>().map_err(|_| {
                PyTypeError::new_err("audit_truncation callback mapping keys must be str")
            })?;
            if v.extract::<PyRef<'_, PyFactor>>().is_err() {
                return Err(PyTypeError::new_err(format!(
                    "audit_truncation callback mapping value for {key:?} must be a Factor (got {})",
                    py_type_name(&v)
                )));
            }
            let mat = extract_matrix_with_axes(py, &v)?;
            out.push((key, mat));
        }
        if out.is_empty() {
            return Err(PyValueError::new_err(
                "audit_truncation callback returned an empty mapping",
            ));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        return Ok(out);
    }
    Err(PyTypeError::new_err(format!(
        "audit_truncation callback must return a Factor or Mapping[str, Factor] (got {})",
        py_type_name(result_obj)
    )))
}

/// Strict callback matrix comparison on all dates `<= trunc_iso`:
/// - rejects any truncated date `> trunc_iso`;
/// - enforces identical date axes on `<= trunc_iso` (and `>= start_iso` if set);
/// - refuses vacuous pass when zero rows exist on `trunc_iso`;
/// - verifies identical NaN patterns & max abs diff on common `(date, symbol)` cells;
/// - verifies any symbol present in only one matrix is strictly NaN on all common dates;
/// - records the exact first offending cell (`TruncationViolation`, `AF-100`).
fn compare_callback_matrices_strict(
    full_mat: &RawMatrix,
    trunc_mat: &RawMatrix,
    start_iso: Option<&str>,
    trunc_iso: &str,
    tol: f64,
    key: &str,
) -> DetailedMatrixCompare {
    if let Some(bad_d) = trunc_mat.dates.iter().find(|d| d.as_str() > trunc_iso) {
        return DetailedMatrixCompare {
            max_abs_diff: f64::INFINITY,
            n_dates: 0,
            n_symbols: 0,
            first_violation: Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: bad_d.clone(),
                symbol: "<date_beyond_trunc>".to_string(),
                full_val: f64::NAN,
                trunc_val: f64::NAN,
                abs_diff: f64::INFINITY,
            }),
        };
    }

    let mut full_dates_le: Vec<&str> = full_mat
        .dates
        .iter()
        .map(String::as_str)
        .filter(|&d| d <= trunc_iso && start_iso.is_none_or(|s| d >= s))
        .collect();
    full_dates_le.sort_unstable();
    full_dates_le.dedup();

    let mut trunc_dates_le: Vec<&str> = trunc_mat
        .dates
        .iter()
        .map(String::as_str)
        .filter(|&d| d <= trunc_iso && start_iso.is_none_or(|s| d >= s))
        .collect();
    trunc_dates_le.sort_unstable();
    trunc_dates_le.dedup();

    if full_dates_le.is_empty() || trunc_dates_le.is_empty() || full_dates_le != trunc_dates_le {
        return DetailedMatrixCompare {
            max_abs_diff: f64::INFINITY,
            n_dates: 0,
            n_symbols: 0,
            first_violation: Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: trunc_iso.to_string(),
                symbol: "<date_axis_mismatch>".to_string(),
                full_val: full_dates_le.len() as f64,
                trunc_val: trunc_dates_le.len() as f64,
                abs_diff: f64::INFINITY,
            }),
        };
    }

    // Refuse vacuous pass when zero rows exist on `t_star` itself.
    if !trunc_dates_le.contains(&trunc_iso) {
        return DetailedMatrixCompare {
            max_abs_diff: f64::INFINITY,
            n_dates: 0,
            n_symbols: 0,
            first_violation: Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: trunc_iso.to_string(),
                symbol: "<missing_trunc_date>".to_string(),
                full_val: f64::NAN,
                trunc_val: f64::NAN,
                abs_diff: f64::INFINITY,
            }),
        };
    }

    let cmp = compare_aligned_matrices_detailed(
        full_mat, trunc_mat, start_iso, trunc_iso, false, tol, key,
    );
    if !cmp.max_abs_diff.is_finite() || cmp.n_dates == 0 || cmp.n_symbols == 0 {
        return cmp;
    }

    // Verify symbols present only in `full_mat` (e.g. future-listed) are strictly NaN on `<= trunc_iso`.
    let trunc_sym_set: BTreeSet<&str> = trunc_mat.symbols.iter().map(String::as_str).collect();
    let full_sym_set: BTreeSet<&str> = full_mat.symbols.iter().map(String::as_str).collect();
    let f_ncols = full_mat.symbols.len();
    for (r, d) in full_mat.dates.iter().enumerate() {
        if d.as_str() > trunc_iso || start_iso.is_some_and(|s| d.as_str() < s) {
            continue;
        }
        let off = r * f_ncols;
        for (c, sym) in full_mat.symbols.iter().enumerate() {
            let v = full_mat.values.get(off + c).copied().unwrap_or(f64::NAN);
            if !trunc_sym_set.contains(sym.as_str()) && !v.is_nan() {
                return DetailedMatrixCompare {
                    max_abs_diff: f64::INFINITY,
                    n_dates: cmp.n_dates,
                    n_symbols: cmp.n_symbols,
                    first_violation: Some(TruncationViolation {
                        trunc_date: trunc_iso.to_string(),
                        key: key.to_string(),
                        trade_date: d.clone(),
                        symbol: sym.clone(),
                        full_val: v,
                        trunc_val: f64::NAN,
                        abs_diff: f64::INFINITY,
                    }),
                };
            }
        }
    }
    let t_ncols = trunc_mat.symbols.len();
    for (r, d) in trunc_mat.dates.iter().enumerate() {
        if d.as_str() > trunc_iso || start_iso.is_some_and(|s| d.as_str() < s) {
            continue;
        }
        let off = r * t_ncols;
        for (c, sym) in trunc_mat.symbols.iter().enumerate() {
            let v = trunc_mat.values.get(off + c).copied().unwrap_or(f64::NAN);
            if !full_sym_set.contains(sym.as_str()) && !v.is_nan() {
                return DetailedMatrixCompare {
                    max_abs_diff: f64::INFINITY,
                    n_dates: cmp.n_dates,
                    n_symbols: cmp.n_symbols,
                    first_violation: Some(TruncationViolation {
                        trunc_date: trunc_iso.to_string(),
                        key: key.to_string(),
                        trade_date: d.clone(),
                        symbol: sym.clone(),
                        full_val: f64::NAN,
                        trunc_val: v,
                        abs_diff: f64::INFINITY,
                    }),
                };
            }
        }
    }

    cmp
}

/// Shared sequential callback and/or universe-only physical future-truncation auditor (`AF-100`).
#[allow(clippy::too_many_arguments)]
fn audit_truncation_callback_or_universes_for_lab(
    py: Python<'_>,
    lab_bound: &Bound<'_, PyLab>,
    callback: Option<&Bound<'_, PyAny>>,
    trunc_dates: &Bound<'_, PyAny>,
    fit_window: Option<&Bound<'_, PyAny>>,
    inference_window: Option<&Bound<'_, PyAny>>,
    tol: f64,
    audit_universes: Vec<String>,
    audit_t0: Instant,
) -> PyResult<PyTruncationAuditReport> {
    let mut norm_trunc: Vec<NaiveDate> = Vec::new();
    for item in trunc_dates.try_iter()? {
        norm_trunc.push(normalize_naive_date(&item?, "trunc_dates")?);
    }
    if norm_trunc.is_empty() {
        return Err(PyValueError::new_err(
            "audit_truncation requires at least one trunc_date",
        ));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(PyValueError::new_err(format!(
            "tol must be finite >= 0.0 (got {tol})"
        )));
    }

    let norm_fit = if let Some(fw) = fit_window
        && !fw.is_none()
    {
        Some(parse_window_pair(fw, "fit_window")?)
    } else {
        None
    };

    let norm_inf = if let Some(iw) = inference_window
        && !iw.is_none()
    {
        Some(parse_window_pair(iw, "inference_window")?)
    } else {
        None
    };

    let py_lab_ref = lab_bound.borrow();
    let (budget_max_bytes, budget_max_threads, lab_cutoff_date) = {
        let g = checked_lab(&py_lab_ref.inner)?;
        let lc = g.epoch_snapshot().and_then(|(ts, _)| {
            let last_micros = ts.micros().saturating_sub(1);
            chrono::DateTime::from_timestamp_micros(last_micros as i64).map(|dt| dt.date_naive())
        });
        (g.budget_max_bytes(), g.budget_max_threads(), lc)
    };
    let in_memory_state = py_lab_ref.clone_in_memory_state();
    let (meta, data_spec, orig_start_opt, default_mask_snap, reg_specs_rust, field_univs) = {
        let sess = py_lab_ref
            .session
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?;
        let Some(meta) = sess.source_meta.clone() else {
            return Err(PyRuntimeError::new_err(
                "lab.audit_truncation() requires a Lab built via AlfarsLab.from_data_spec(...), \
                 AlfarsLab.from_parquet(...), or AlfarsLab.from_dataframe(...) so source rows can be physically truncated",
            ));
        };
        let orig_start_opt = sess.data_range.map(|(s, _)| s);
        let dm = sess
            .default_mask
            .as_ref()
            .and_then(|m| m.bind(py).extract::<String>().ok());
        let ds_py = sess.data_spec_py.as_ref().map(|d| d.clone_ref(py));
        let reg_specs: Vec<UniverseSpec> = sess.universe_specs.values().cloned().collect();
        let field_u: Vec<(String, String)> = sess
            .field_universes
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        (meta, ds_py, orig_start_opt, dm, reg_specs, field_u)
    };
    drop(py_lab_ref);

    for &t_star in &norm_trunc {
        let t_iso = t_star.format("%Y-%m-%d").to_string();
        if let Some(lc) = lab_cutoff_date
            && t_star > lc
        {
            return Err(PyValueError::new_err(format!(
                "trunc_date {t_iso} exceeds lab.cutoff ({})",
                lc.format("%Y-%m-%d")
            )));
        }
        if let Some(orig_start) = orig_start_opt
            && t_star < orig_start
        {
            return Err(PyValueError::new_err(format!(
                "trunc_date {t_iso} is before data_range start ({})",
                orig_start.format("%Y-%m-%d")
            )));
        }
        if let Some((_, fit_end)) = norm_fit
            && t_star < fit_end
        {
            return Err(PyValueError::new_err(format!(
                "trunc_date {t_iso} is before fit_window end ({})",
                fit_end.format("%Y-%m-%d")
            )));
        }
        if let Some((inf_start, _)) = norm_inf
            && t_star < inf_start
        {
            return Err(PyValueError::new_err(format!(
                "trunc_date {t_iso} is before inference_window start ({})",
                inf_start.format("%Y-%m-%d")
            )));
        }
    }

    // Evaluate full run ONCE on parent lab.
    let full_factors: Vec<(String, RawMatrix)> = if let Some(cb) = callback {
        let full_obj = cb.call1((lab_bound,))?;
        extract_callback_factors(py, &full_obj)?
    } else {
        Vec::new()
    };
    let mut full_univs: Vec<(String, RawMatrix)> = Vec::with_capacity(audit_universes.len());
    for u_name in &audit_universes {
        full_univs.push((
            u_name.clone(),
            eval_universe_mask_raw_direct(py, lab_bound.as_any(), u_name)?,
        ));
    }

    let lab_cls = py.get_type::<PyLab>().into_any();
    let mut reg_specs: Vec<Py<PyAny>> = Vec::with_capacity(reg_specs_rust.len());
    for u in reg_specs_rust {
        reg_specs.push(
            Bound::new(py, PyUniverseSpec { inner: u })?
                .into_any()
                .unbind(),
        );
    }

    let warmup_start: Py<PyAny> = match meta.warmup_start {
        Some(d) => naive_date_to_py(py, d)?.into_any().unbind(),
        None => py.None(),
    };
    let market = if meta.market.is_empty() {
        "CN".to_string()
    } else {
        meta.market
    };
    let scope = if meta.scope.is_empty() {
        "research".to_string()
    } else {
        meta.scope
    };
    let src_path = meta.path;
    let date_col = if meta.date_col.is_empty() {
        "trade_date".to_string()
    } else {
        meta.date_col
    };
    let partition_keys = meta.partition_keys;
    let calendar_source = meta.calendar_source;
    let fields: Py<PyAny> = match meta.fields {
        Some(v) => v.into_pyobject(py)?.into_any().unbind(),
        None => py.None(),
    };
    let rename: Py<PyAny> = match meta.rename {
        Some(m) => {
            let d = PyDict::new(py);
            for (k, v) in m {
                d.set_item(k, v)?;
            }
            d.into_any().unbind()
        }
        None => py.None(),
    };
    let aliases: Py<PyAny> = match meta.aliases {
        Some(m) => {
            let d = PyDict::new(py);
            for (k, v) in m {
                d.set_item(k, v)?;
            }
            d.into_any().unbind()
        }
        None => py.None(),
    };
    let custom_fields: Py<PyAny> = match meta.custom_fields {
        Some(v) => v.into_pyobject(py)?.into_any().unbind(),
        None => py.None(),
    };
    let allow_custom_fields = meta.allow_custom_fields;

    let start_cmp_iso: Option<String> = norm_inf.map(|(s, _)| s.format("%Y-%m-%d").to_string());
    let univ_start_iso: String = orig_start_opt
        .map(|d| d.format("%Y-%m-%d").to_string())
        .or_else(|| {
            full_univs
                .first()
                .and_then(|(_, m)| m.dates.first().cloned())
        })
        .unwrap_or_else(|| "1900-01-01".to_string());
    let trunc_isos: Vec<String> = norm_trunc
        .iter()
        .map(|d| d.format("%Y-%m-%d").to_string())
        .collect();

    let mut per_date: Vec<TruncationAuditRow> = Vec::with_capacity(norm_trunc.len());
    let mut per_key_max_diff: BTreeMap<String, f64> = BTreeMap::new();
    let mut first_violation: Option<TruncationViolation> = None;

    for (&t_star, t_iso) in norm_trunc.iter().zip(trunc_isos.iter()) {
        let t0 = Instant::now();

        // Construct physically truncated child lab using the exact 3-path engine.
        let _tmp_dir_guard: Option<tempfile::TempDir>;
        let trunc_lab: Bound<'_, PyAny> = if let Some(ref ds_py) = data_spec {
            _tmp_dir_guard = None;
            let ds = ds_py.bind(py);
            let kw = PyDict::new(py);
            kw.set_item("cutoff", naive_date_to_py(py, t_star)?)?;
            kw.set_item("warmup_start", warmup_start.bind(py))?;
            kw.set_item("cache_dir", py.None())?;
            kw.set_item("market", market.as_str())?;
            kw.set_item("scope", scope.as_str())?;
            lab_cls.getattr("from_data_spec")?.call((ds,), Some(&kw))?
        } else if let Some(ref mem_state) = in_memory_state {
            _tmp_dir_guard = None;
            let trunc_py_lab = clone_truncated_in_memory_impl(mem_state, t_star)?;
            Bound::new(py, trunc_py_lab)?.into_any()
        } else {
            let tmp_dir = tempfile::Builder::new()
                .prefix("alfars_trunc_audit_")
                .tempdir()
                .map_err(|e| PyRuntimeError::new_err(format!("failed to create temp dir: {e}")))?;
            let trunc_pq = tmp_dir.path().join("panel_trunc.parquet");
            let src_path_str = src_path.as_deref().ok_or_else(|| {
                PyRuntimeError::new_err("audit_truncation: source meta missing 'path'")
            })?;
            filter_parquet_physically(
                Path::new(src_path_str),
                &date_col,
                t_star,
                &trunc_pq,
                &partition_keys,
            )
            .map_err(map_data_error)?;
            let trunc_cal_path = if let Some(ref cal_src) = calendar_source
                && Path::new(cal_src).is_file()
            {
                let out_cal = tmp_dir.path().join("trade_cal_trunc.parquet");
                filter_calendar_parquet_physically(Path::new(cal_src), t_star, &out_cal)
                    .map_err(map_data_error)?;
                Some(out_cal)
            } else {
                None
            };
            let kw = PyDict::new(py);
            kw.set_item("symbols", py.None())?;
            kw.set_item("fields", fields.bind(py))?;
            kw.set_item("rename", rename.bind(py))?;
            kw.set_item("aliases", aliases.bind(py))?;
            match &trunc_cal_path {
                None => kw.set_item("calendar_source", py.None())?,
                Some(p) => kw.set_item("calendar_source", p.to_string_lossy().as_ref())?,
            }
            kw.set_item("layout", "1d_panel")?;
            kw.set_item("partition_keys", PyList::empty(py))?;
            kw.set_item("custom_fields", custom_fields.bind(py))?;
            kw.set_item("allow_custom_fields", allow_custom_fields)?;
            kw.set_item("market", market.as_str())?;
            kw.set_item("scope", scope.as_str())?;
            let child = lab_cls
                .getattr("from_parquet")?
                .call((trunc_pq.to_string_lossy().as_ref(),), Some(&kw))?;
            _tmp_dir_guard = Some(tmp_dir);
            child
        };

        // Configure child lab, invoke callback and/or universes, ALWAYS closing child lab.
        let run_res: PyResult<(Vec<(String, RawMatrix)>, Vec<(String, RawMatrix)>)> = (|| {
            if budget_max_bytes.is_some() || budget_max_threads.is_some() {
                let bkw = PyDict::new(py);
                bkw.set_item("max_bytes", budget_max_bytes)?;
                bkw.set_item("max_threads", budget_max_threads)?;
                trunc_lab.getattr("set_budget")?.call((), Some(&bkw))?;
            }
            let t_star_py = naive_date_to_py(py, t_star)?;
            trunc_lab.call_method1("set_cutoff", (&t_star_py,))?;
            if let Some(orig_start) = orig_start_opt {
                let orig_start_py = naive_date_to_py(py, orig_start)?;
                trunc_lab.call_method1("set_data_range", (&orig_start_py, &t_star_py))?;
            }
            if !reg_specs.is_empty() {
                let args = PyTuple::new(py, reg_specs.iter().map(|s| s.bind(py)))?;
                trunc_lab
                    .getattr("universe")?
                    .getattr("register")?
                    .call(args, None)?;
            } else {
                for (u_name, u_expr) in &field_univs {
                    trunc_lab
                        .getattr("universe")?
                        .call_method1("from_field", (u_name.as_str(), u_expr.as_str()))?;
                }
            }
            if let Some(ref dm) = default_mask_snap {
                trunc_lab.call_method1("set_default_mask", (dm.as_str(),))?;
            }
            let t_facs = if let Some(cb) = callback {
                let trunc_obj = cb.call1((&trunc_lab,))?;
                extract_callback_factors(py, &trunc_obj)?
            } else {
                Vec::new()
            };
            let mut t_univs = Vec::with_capacity(audit_universes.len());
            for u_name in &audit_universes {
                t_univs.push((
                    u_name.clone(),
                    eval_universe_mask_raw_direct(py, &trunc_lab, u_name)?,
                ));
            }
            Ok((t_facs, t_univs))
        })();
        drop(trunc_lab.call_method0("close"));
        let (trunc_factors, trunc_univs) = run_res?;

        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

        let mut row_max = 0.0_f64;
        let mut min_dates = usize::MAX;
        let mut min_syms = usize::MAX;
        let mut row_univ_mismatches: usize = 0;

        if callback.is_some() {
            let keys_match = full_factors.len() == trunc_factors.len()
                && full_factors
                    .iter()
                    .zip(trunc_factors.iter())
                    .all(|((fk, _), (tk, _))| fk == tk);

            if !keys_match {
                row_max = f64::INFINITY;
                min_dates = 0;
                min_syms = 0;
                update_per_key_max(&mut per_key_max_diff, "__keys__", f64::INFINITY);
                if first_violation.is_none() {
                    first_violation = Some(TruncationViolation {
                        trunc_date: t_iso.clone(),
                        key: "__keys__".to_string(),
                        trade_date: t_iso.clone(),
                        symbol: "<callback_keys_mismatch>".to_string(),
                        full_val: full_factors.len() as f64,
                        trunc_val: trunc_factors.len() as f64,
                        abs_diff: f64::INFINITY,
                    });
                }
            } else {
                for ((key, f_mat), (_, t_mat)) in full_factors.iter().zip(trunc_factors.iter()) {
                    let cmp = compare_callback_matrices_strict(
                        f_mat,
                        t_mat,
                        start_cmp_iso.as_deref(),
                        t_iso,
                        tol,
                        key,
                    );
                    update_per_key_max(&mut per_key_max_diff, key, cmp.max_abs_diff);
                    if first_violation.is_none() {
                        first_violation = cmp.first_violation;
                    }
                    if cmp.max_abs_diff.is_nan() || row_max.is_nan() {
                        row_max = f64::NAN;
                    } else if cmp.max_abs_diff > row_max {
                        row_max = cmp.max_abs_diff;
                    }
                    min_dates = min_dates.min(cmp.n_dates);
                    min_syms = min_syms.min(cmp.n_symbols);
                }
            }
        }

        for ((u_name, f_u), (_, t_u)) in full_univs.iter().zip(trunc_univs.iter()) {
            let u_key = format!("universe:{u_name}");
            let u_cmp =
                compare_universe_matrices_detailed(f_u, t_u, &univ_start_iso, t_iso, &u_key);
            row_univ_mismatches += u_cmp.mismatches;
            update_per_key_max(&mut per_key_max_diff, &u_key, u_cmp.max_abs_diff);
            if first_violation.is_none() {
                first_violation = u_cmp.first_violation;
            }
            if u_cmp.max_abs_diff > row_max && !row_max.is_nan() {
                row_max = u_cmp.max_abs_diff;
            }
            min_dates = min_dates.min(u_cmp.n_dates);
            min_syms = min_syms.min(u_cmp.n_symbols);
        }

        if min_dates == usize::MAX {
            min_dates = 0;
        }
        if min_syms == usize::MAX {
            min_syms = 0;
        }

        let row_passed = row_max.is_finite()
            && row_max <= tol
            && row_univ_mismatches == 0
            && min_dates > 0
            && min_syms > 0;
        per_date.push(TruncationAuditRow {
            trunc_date: t_iso.clone(),
            n_dates: min_dates,
            n_symbols: min_syms,
            universe_mismatch_cells: row_univ_mismatches,
            signal_max_abs_diff: row_max,
            weight_max_abs_diff: None,
            max_abs_diff: row_max,
            passed: row_passed,
            elapsed_ms,
        });
    }

    let fp_desc = if let Some(cb) = callback {
        let cb_name = cb
            .getattr("__qualname__")
            .or_else(|_| cb.getattr("__name__"))
            .and_then(|s| s.extract::<String>())
            .unwrap_or_else(|_| "callback".to_string());
        let key_list: Vec<&str> = full_factors.iter().map(|(k, _)| k.as_str()).collect();
        format!("callback:{cb_name}:{key_list:?}:universes:{audit_universes:?}")
    } else {
        format!("universes:{audit_universes:?}")
    };
    let fp = canonical_sha256_prefix16(&Value::String(fp_desc));
    let total_elapsed_ms = audit_t0.elapsed().as_secs_f64() * 1000.0;
    let report =
        TruncationAuditReport::from_rows(&fp, &trunc_isos, tol, per_date, total_elapsed_ms);
    Ok(PyTruncationAuditReport {
        inner: report,
        per_key_max_diff,
        first_violation,
    })
}

/// Internal Rust orchestration entry point backing `AlfarsLab.audit_truncation(...)` (`AF-100`).
///
/// Accepts a `Pipeline`, a callable `builder_fn(lab) -> Factor | Mapping[str, Factor]`, or
/// `None` (when `universes=` is supplied) and verifies physical future-truncation invariance.
#[allow(clippy::too_many_arguments)]
pub(crate) fn audit_truncation_for_lab(
    py: Python<'_>,
    lab_bound: &Bound<'_, PyLab>,
    pipeline: Option<&Bound<'_, PyAny>>,
    trunc_dates: &Bound<'_, PyAny>,
    fit_window: Option<&Bound<'_, PyAny>>,
    inference_window: Option<&Bound<'_, PyAny>>,
    tol: f64,
    max_threads: Option<usize>,
    universes: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyTruncationAuditReport> {
    let audit_t0 = Instant::now();

    let target_opt = pipeline.filter(|p| !p.is_none());

    // Collect currently registered universe names (+ pipeline universes if target is a Pipeline).
    let mut registered_univ_names: BTreeSet<String> = {
        let py_lab_ref = lab_bound.borrow();
        let sess = py_lab_ref
            .session
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?;
        let mut set: BTreeSet<String> = sess.universe_specs.keys().cloned().collect();
        set.extend(sess.field_universes.keys().cloned());
        set
    };
    if let Some(target) = target_opt
        && let Ok(p) = target.extract::<PyRef<'_, PyPipeline>>()
    {
        for dto in &p.spec.universes {
            registered_univ_names.insert(dto.name.clone());
        }
    }

    let audit_universes = resolve_audit_universes(universes, &registered_univ_names)?;

    let Some(target) = target_opt else {
        if audit_universes.is_empty() {
            return Err(PyValueError::new_err(
                "audit_truncation requires a Pipeline/callable target or universes=",
            ));
        }
        return audit_truncation_callback_or_universes_for_lab(
            py,
            lab_bound,
            None,
            trunc_dates,
            fit_window,
            inference_window,
            tol,
            audit_universes,
            audit_t0,
        );
    };

    let pipe_ref = match target.extract::<PyRef<'_, PyPipeline>>() {
        Ok(p) => p,
        Err(_) => {
            if target.is_callable() {
                return audit_truncation_callback_or_universes_for_lab(
                    py,
                    lab_bound,
                    Some(target),
                    trunc_dates,
                    fit_window,
                    inference_window,
                    tol,
                    audit_universes,
                    audit_t0,
                );
            }
            return Err(PyTypeError::new_err(format!(
                "target must be a Pipeline, callable builder_fn(lab) -> Factor | Mapping[str, Factor], or None (with universes=) (got {})",
                py_type_name(target)
            )));
        }
    };
    let pipe_universes = pipe_ref.spec.universes.clone();
    let pipe_mask = pipe_ref.spec.mask.clone();
    let pipe_fp = pipe_ref.fingerprint(py)?;
    drop(pipe_ref);

    let mut norm_trunc: Vec<NaiveDate> = Vec::new();
    for item in trunc_dates.try_iter()? {
        norm_trunc.push(normalize_naive_date(&item?, "trunc_dates")?);
    }
    if norm_trunc.is_empty() {
        return Err(PyValueError::new_err(
            "audit_truncation requires at least one trunc_date",
        ));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(PyValueError::new_err(format!(
            "tol must be finite >= 0.0 (got {tol})"
        )));
    }

    let norm_fit = if let Some(fw) = fit_window
        && !fw.is_none()
    {
        Some(parse_window_pair(fw, "fit_window")?)
    } else {
        None
    };

    let norm_inf = if let Some(iw) = inference_window
        && !iw.is_none()
    {
        Some(parse_window_pair(iw, "inference_window")?)
    } else {
        None
    };

    // Snapshot immutable config & source lineage directly from Rust `PyLab`.
    let py_lab_ref = lab_bound.borrow();
    let (budget_max_bytes, budget_max_threads) = {
        let g = checked_lab(&py_lab_ref.inner)?;
        (g.budget_max_bytes(), g.budget_max_threads())
    };
    let in_memory_state = py_lab_ref.clone_in_memory_state();
    let (meta, data_spec, orig_start, default_mask_snap, reg_specs_rust, field_univs) = {
        let sess = py_lab_ref
            .session
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?;
        let Some(meta) = sess.source_meta.clone() else {
            return Err(PyRuntimeError::new_err(
                "lab.audit_truncation() requires a Lab built via AlfarsLab.from_parquet(...) or \
                 AlfarsLab.from_dataframe(...) so source rows can be physically truncated",
            ));
        };
        let Some((orig_start, _)) = sess.data_range else {
            return Err(PyValueError::new_err(
                "audit_truncation requires lab.set_data_range(...) to be configured",
            ));
        };
        let dm = sess
            .default_mask
            .as_ref()
            .and_then(|m| m.bind(py).extract::<String>().ok());
        let ds_py = sess.data_spec_py.as_ref().map(|d| d.clone_ref(py));
        let reg_specs: Vec<UniverseSpec> = sess.universe_specs.values().cloned().collect();
        let field_u: Vec<(String, String)> = sess
            .field_universes
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        (meta, ds_py, orig_start, dm, reg_specs, field_u)
    };
    drop(py_lab_ref);

    // Validate all truncation dates up front before running any work.
    for &t_star in &norm_trunc {
        let t_iso = t_star.format("%Y-%m-%d").to_string();
        if t_star < orig_start {
            return Err(PyValueError::new_err(format!(
                "trunc_date {t_iso} is before data_range start ({})",
                orig_start.format("%Y-%m-%d")
            )));
        }
        if let Some((_, fit_end)) = norm_fit
            && t_star < fit_end
        {
            return Err(PyValueError::new_err(format!(
                "trunc_date {t_iso} is before fit_window end ({})",
                fit_end.format("%Y-%m-%d")
            )));
        }
        if let Some((inf_start, _)) = norm_inf
            && t_star < inf_start
        {
            return Err(PyValueError::new_err(format!(
                "trunc_date {t_iso} is before inference_window start ({})",
                inf_start.format("%Y-%m-%d")
            )));
        }
    }

    let audit_mask_name = pipe_mask.or_else(|| default_mask_snap.clone());
    // Deduplicate extra_universes against audit_mask_name so we don't evaluate the same universe twice.
    let extra_universes: Vec<String> = audit_universes
        .into_iter()
        .filter(|u| audit_mask_name.as_deref() != Some(u.as_str()))
        .collect();

    let mut reg_specs: Vec<Py<PyAny>> = Vec::with_capacity(reg_specs_rust.len());
    for u in reg_specs_rust {
        reg_specs.push(
            Bound::new(py, PyUniverseSpec { inner: u })?
                .into_any()
                .unbind(),
        );
    }

    let warmup_start: Py<PyAny> = match meta.warmup_start {
        Some(d) => naive_date_to_py(py, d)?.into_any().unbind(),
        None => py.None(),
    };
    let market = if meta.market.is_empty() {
        "CN".to_string()
    } else {
        meta.market
    };
    let scope = if meta.scope.is_empty() {
        "research".to_string()
    } else {
        meta.scope
    };
    let src_path = meta.path;
    let date_col = if meta.date_col.is_empty() {
        "trade_date".to_string()
    } else {
        meta.date_col
    };
    let partition_keys = meta.partition_keys;
    let calendar_source = meta.calendar_source;
    let fields: Py<PyAny> = match meta.fields {
        Some(v) => v.into_pyobject(py)?.into_any().unbind(),
        None => py.None(),
    };
    let rename: Py<PyAny> = match meta.rename {
        Some(m) => {
            let d = PyDict::new(py);
            for (k, v) in m {
                d.set_item(k, v)?;
            }
            d.into_any().unbind()
        }
        None => py.None(),
    };
    let aliases: Py<PyAny> = match meta.aliases {
        Some(m) => {
            let d = PyDict::new(py);
            for (k, v) in m {
                d.set_item(k, v)?;
            }
            d.into_any().unbind()
        }
        None => py.None(),
    };
    let custom_fields: Py<PyAny> = match meta.custom_fields {
        Some(v) => v.into_pyobject(py)?.into_any().unbind(),
        None => py.None(),
    };
    let allow_custom_fields = meta.allow_custom_fields;

    let lab_cls = py.get_type::<PyLab>().into_any().unbind();
    let pipeline_py: Py<PyPipeline> = target.cast::<PyPipeline>()?.clone().unbind();
    let lab_py: Py<PyAny> = lab_bound.as_any().clone().unbind();

    let snap = AuditSnapshot {
        lab_cls,
        pipeline_py,
        pipeline_universes: pipe_universes,
        audit_mask_name: audit_mask_name.clone(),
        extra_universes: extra_universes.clone(),
        orig_start,
        norm_fit,
        norm_inf,
        max_threads,
        budget_max_bytes,
        budget_max_threads,
        reg_specs,
        field_univs,
        default_mask: default_mask_snap,
        data_spec,
        in_memory_state,
        warmup_start,
        market,
        scope,
        src_path,
        date_col,
        partition_keys,
        calendar_source,
        fields,
        rename,
        aliases,
        custom_fields,
        allow_custom_fields,
    };

    // Execute full_run and independent truncation labs concurrently (up to 3 workers)
    let eff_parallel = max_threads.is_none_or(|t| t > 1) && !norm_trunc.is_empty();
    let (full_out, trunc_outs): (BranchOutput, Vec<BranchOutput>) = if eff_parallel {
        py.detach(|| -> PyResult<(BranchOutput, Vec<BranchOutput>)> {
            let n_trunc = norm_trunc.len();
            let queue = Mutex::new(
                norm_trunc
                    .iter()
                    .copied()
                    .enumerate()
                    .collect::<VecDeque<(usize, NaiveDate)>>(),
            );
            let results: Mutex<Vec<Option<PyResult<BranchOutput>>>> =
                Mutex::new((0..n_trunc).map(|_| None).collect());
            let full_res: Mutex<Option<PyResult<BranchOutput>>> = Mutex::new(None);
            let n_trunc_workers = n_trunc.min(2); // 1 full + up to 2 trunc = max 3 workers

            std::thread::scope(|s| {
                let full_handle = s.spawn(|| {
                    let r = run_full_branch(&lab_py, &snap);
                    if let Ok(mut guard) = full_res.lock() {
                        *guard = Some(r);
                    }
                });
                let mut trunc_handles = Vec::with_capacity(n_trunc_workers);
                for _ in 0..n_trunc_workers {
                    trunc_handles.push(s.spawn(|| {
                        loop {
                            let next = queue.lock().ok().and_then(|mut q| q.pop_front());
                            let Some((idx, t_star)) = next else {
                                break;
                            };
                            let r = run_one_trunc_branch(&snap, t_star);
                            if let Ok(mut guard) = results.lock()
                                && let Some(slot) = guard.get_mut(idx)
                            {
                                *slot = Some(r);
                            }
                        }
                    }));
                }
                let _ = full_handle.join();
                for h in trunc_handles {
                    let _ = h.join();
                }
            });

            let full = full_res
                .into_inner()
                .map_err(|_| PyRuntimeError::new_err("full branch lock poisoned"))?
                .ok_or_else(|| PyRuntimeError::new_err("full branch panicked"))??;
            let raw_truncs = results
                .into_inner()
                .map_err(|_| PyRuntimeError::new_err("truncation results lock poisoned"))?;
            let mut outs = Vec::with_capacity(n_trunc);
            for slot in raw_truncs {
                outs.push(
                    slot.ok_or_else(|| PyRuntimeError::new_err("truncation worker panicked"))??,
                );
            }
            Ok((full, outs))
        })?
    } else {
        py.detach(|| -> PyResult<(BranchOutput, Vec<BranchOutput>)> {
            let full = run_full_branch(&lab_py, &snap)?;
            let mut outs = Vec::with_capacity(norm_trunc.len());
            for &t_star in &norm_trunc {
                outs.push(run_one_trunc_branch(&snap, t_star)?);
            }
            Ok((full, outs))
        })?
    };

    // Pure-Rust matrix & universe comparison across all truncation dates (GIL-free).
    let orig_start_iso = orig_start.format("%Y-%m-%d").to_string();
    let start_cmp_iso: Option<String> = norm_inf.map(|(s, _)| s.format("%Y-%m-%d").to_string());
    let trunc_isos: Vec<String> = norm_trunc
        .iter()
        .map(|d| d.format("%Y-%m-%d").to_string())
        .collect();

    let mut per_date: Vec<TruncationAuditRow> = Vec::with_capacity(norm_trunc.len());
    let mut per_key_max_diff: BTreeMap<String, f64> = BTreeMap::new();
    let mut first_violation: Option<TruncationViolation> = None;

    for (t_iso, trunc_out) in trunc_isos.iter().zip(trunc_outs.iter()) {
        let mut univ_mismatches: usize = 0;
        if let (Some(fu), Some(tu)) = (&full_out.univ_raw, &trunc_out.univ_raw) {
            let u_key = match &audit_mask_name {
                Some(nm) => format!("universe:{nm}"),
                None => "universe".to_string(),
            };
            let u_cmp = compare_universe_matrices_detailed(fu, tu, &orig_start_iso, t_iso, &u_key);
            univ_mismatches += u_cmp.mismatches;
            update_per_key_max(&mut per_key_max_diff, &u_key, u_cmp.max_abs_diff);
            if first_violation.is_none() {
                first_violation = u_cmp.first_violation;
            }
        }
        for u_name in &extra_universes {
            if let (Some(fu), Some(tu)) = (
                full_out.extra_univs.get(u_name),
                trunc_out.extra_univs.get(u_name),
            ) {
                let u_key = format!("universe:{u_name}");
                let u_cmp =
                    compare_universe_matrices_detailed(fu, tu, &orig_start_iso, t_iso, &u_key);
                univ_mismatches += u_cmp.mismatches;
                update_per_key_max(&mut per_key_max_diff, &u_key, u_cmp.max_abs_diff);
                if first_violation.is_none() {
                    first_violation = u_cmp.first_violation;
                }
            }
        }

        let sig_cmp = compare_aligned_matrices_detailed(
            &full_out.signal,
            &trunc_out.signal,
            start_cmp_iso.as_deref(),
            t_iso,
            false,
            tol,
            "signal",
        );
        update_per_key_max(&mut per_key_max_diff, "signal", sig_cmp.max_abs_diff);
        if first_violation.is_none() {
            first_violation = sig_cmp.first_violation;
        }

        let mut n_dates = sig_cmp.n_dates;
        let mut n_symbols = sig_cmp.n_symbols;
        let mut weight_diff: Option<f64> = None;
        if let (Some(f_opt), Some(t_opt)) = (&full_out.opt, &trunc_out.opt) {
            let w_cmp = compare_aligned_matrices_detailed(
                f_opt,
                t_opt,
                start_cmp_iso.as_deref(),
                t_iso,
                true,
                tol,
                "weights",
            );
            update_per_key_max(&mut per_key_max_diff, "weights", w_cmp.max_abs_diff);
            if first_violation.is_none() {
                first_violation = w_cmp.first_violation;
            }
            weight_diff = Some(w_cmp.max_abs_diff);
            n_dates = w_cmp.n_dates;
            n_symbols = w_cmp.n_symbols;
        }

        let row_max = match weight_diff {
            None => sig_cmp.max_abs_diff,
            Some(wd) => {
                if sig_cmp.max_abs_diff.is_nan() || wd.is_nan() {
                    f64::NAN
                } else {
                    sig_cmp.max_abs_diff.max(wd)
                }
            }
        };
        let row_passed = row_max.is_finite() && row_max <= tol && univ_mismatches == 0;

        per_date.push(TruncationAuditRow {
            trunc_date: t_iso.clone(),
            n_dates,
            n_symbols,
            universe_mismatch_cells: univ_mismatches,
            signal_max_abs_diff: sig_cmp.max_abs_diff,
            weight_max_abs_diff: weight_diff,
            max_abs_diff: row_max,
            passed: row_passed,
            elapsed_ms: (trunc_out.elapsed_ms * 100.0).round() / 100.0,
        });
    }

    let total_elapsed_ms = audit_t0.elapsed().as_secs_f64() * 1000.0;
    let report =
        TruncationAuditReport::from_rows(&pipe_fp, &trunc_isos, tol, per_date, total_elapsed_ms);

    Ok(PyTruncationAuditReport {
        inner: report,
        per_key_max_diff,
        first_violation,
    })
}

// ---------------------------------------------------------------------------
// LivePrediction & predict_live_for_lab (AF-058, AF-092..095, AF-104)
// ---------------------------------------------------------------------------

/// Type-isolated close-of-day live prediction (`lag_sessions = 0`, `for_execution_session = "next_open"`).
///
/// Structurally incompatible with `lab.backtest(...)`, `lab.backtest_quantiles(...)`,
/// and historical `lab.opt.optimize(...)`, all of which raise `LookaheadError`.
/// Exposes `signal`, optional `target_weights`, `solver_status`, `is_rebalance_day`,
/// `ref_prices`, `universe_flags`, `max_weight_caps`, `factor_values`, and `model_scores`.
#[pyclass(name = "LivePrediction", frozen)]
pub struct PyLivePrediction {
    pub(crate) inner: alfars_lab::live_predict::LivePredictionResult,
}

#[pymethods]
impl PyLivePrediction {
    #[getter]
    fn as_of_date(&self) -> &str {
        &self.inner.as_of_date
    }

    #[getter]
    fn for_execution_session(&self) -> &str {
        &self.inner.for_execution_session
    }

    #[getter]
    fn lag_sessions(&self) -> u8 {
        self.inner.lag_sessions
    }

    #[getter]
    fn symbols(&self) -> Vec<String> {
        self.inner.symbols.clone()
    }

    #[getter]
    fn instruments(&self) -> Vec<u64> {
        self.inner.instruments.clone()
    }

    #[getter]
    fn signal<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.signal)
    }

    #[getter]
    fn target_weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .target_weights
            .as_ref()
            .map(|w| PyArray1::from_slice(py, w))
    }

    #[getter]
    fn solver_status(&self) -> Option<&str> {
        self.inner.solver_status.as_deref()
    }

    #[getter]
    fn is_rebalance_day(&self) -> Option<bool> {
        self.inner.is_rebalance_day
    }

    #[getter]
    fn ref_prices<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .ref_prices
            .as_ref()
            .map(|p| PyArray1::from_slice(py, p))
    }

    #[getter]
    fn universe_flags<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.inner.universe_flags {
            d.set_item(k, PyArray1::from_slice(py, v))?;
        }
        Ok(d)
    }

    #[getter]
    fn max_weight_caps<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .max_weight_caps
            .as_ref()
            .map(|c| PyArray1::from_slice(py, c))
    }

    #[getter]
    fn factor_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.inner.factor_values {
            d.set_item(k, PyArray1::from_slice(py, v))?;
        }
        Ok(d)
    }

    #[getter]
    fn model_scores<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.inner.model_scores {
            d.set_item(k, PyArray1::from_slice(py, v))?;
        }
        Ok(d)
    }

    fn to_polars(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let pl = py.import("polars")?;
        let d = PyDict::new(py);
        d.set_item("symbol", self.inner.symbols.clone())?;
        d.set_item("signal", self.inner.signal.clone())?;
        if let Some(ref w) = self.inner.target_weights {
            d.set_item("target_weight", w.clone())?;
        }
        if let Some(ref p) = self.inner.ref_prices {
            d.set_item("ref_price", p.clone())?;
        }
        if let Some(ref c) = self.inner.max_weight_caps {
            d.set_item("max_weight_cap", c.clone())?;
        }
        Ok(pl.call_method1("DataFrame", (d,))?.into_any().unbind())
    }

    fn to_pandas(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let pd = py.import("pandas")?;
        let d = PyDict::new(py);
        d.set_item("symbol", self.inner.symbols.clone())?;
        d.set_item("signal", self.inner.signal.clone())?;
        if let Some(ref w) = self.inner.target_weights {
            d.set_item("target_weight", w.clone())?;
        }
        if let Some(ref p) = self.inner.ref_prices {
            d.set_item("ref_price", p.clone())?;
        }
        if let Some(ref c) = self.inner.max_weight_caps {
            d.set_item("max_weight_cap", c.clone())?;
        }
        Ok(pd.call_method1("DataFrame", (d,))?.into_any().unbind())
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("as_of_date", self.inner.as_of_date.as_str())?;
        d.set_item(
            "for_execution_session",
            self.inner.for_execution_session.as_str(),
        )?;
        d.set_item("lag_sessions", self.inner.lag_sessions)?;
        d.set_item("symbols", self.inner.symbols.clone())?;
        d.set_item("signal", self.inner.signal.clone())?;
        d.set_item("target_weights", self.inner.target_weights.clone())?;
        d.set_item("solver_status", self.inner.solver_status.as_deref())?;
        d.set_item("is_rebalance_day", self.inner.is_rebalance_day)?;
        d.set_item("ref_prices", self.inner.ref_prices.clone())?;
        let uf = PyDict::new(py);
        for (k, v) in &self.inner.universe_flags {
            uf.set_item(k, v.clone())?;
        }
        d.set_item("universe_flags", uf)?;
        d.set_item("max_weight_caps", self.inner.max_weight_caps.clone())?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        let n_fin = self.inner.signal.iter().filter(|v| v.is_finite()).count();
        format!(
            "LivePrediction(as_of_date={:?}, for_execution_session={:?}, lag_sessions={}, symbols={}, finite_signals={}, has_weights={}, solver_status={:?}, is_rebalance_day={:?})",
            self.inner.as_of_date,
            self.inner.for_execution_session,
            self.inner.lag_sessions,
            self.inner.symbols.len(),
            n_fin,
            self.inner.target_weights.is_some(),
            self.inner.solver_status,
            self.inner.is_rebalance_day,
        )
    }
}

fn json_lgbm_params_to_string_map(
    params: Option<&BTreeMap<String, Value>>,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let Some(map) = params else {
        return out;
    };
    for (k, v) in map {
        match v {
            Value::Null => {}
            Value::Bool(b) => {
                out.insert(k.clone(), if *b { "true" } else { "false" }.to_string());
            }
            Value::Number(n) => {
                out.insert(k.clone(), n.to_string());
            }
            Value::String(s) => {
                out.insert(k.clone(), s.clone());
            }
            other => {
                out.insert(k.clone(), other.to_string());
            }
        }
    }
    out
}

fn align_raw_batch_matrix(
    src_dates: &[alfars_core::temporal::TradingDate],
    src_codes: &[String],
    src_vals: &[f64],
    dst_dates: &[alfars_core::temporal::TradingDate],
    dst_codes: &[String],
) -> Vec<f64> {
    let n_d = dst_dates.len();
    let n_c = dst_codes.len();
    if src_dates == dst_dates && src_codes == dst_codes && src_vals.len() == n_d * n_c {
        return src_vals.to_vec();
    }
    let s_ncols = src_codes.len();
    let d_map: HashMap<alfars_core::temporal::TradingDate, usize> = src_dates
        .iter()
        .copied()
        .enumerate()
        .map(|(i, d)| (d, i))
        .collect();
    let c_map: HashMap<&str, usize> = src_codes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.as_str(), i))
        .collect();
    let mut out = vec![f64::NAN; n_d * n_c];
    for (t, d) in dst_dates.iter().enumerate() {
        if let Some(&sr) = d_map.get(d)
            && let Some(dst_row) = out.get_mut(t * n_c..(t + 1) * n_c)
        {
            let s_off = sr * s_ncols;
            for (dst, code) in dst_row.iter_mut().zip(dst_codes.iter()) {
                if let Some(&sc) = c_map.get(code.as_str())
                    && let Some(&v) = src_vals.get(s_off + sc)
                {
                    *dst = v;
                }
            }
        }
    }
    out
}

fn extract_lagged_plane_row_at(
    plane: &alfars_lab::research_opt::LaggedPlaneInput,
    dates: &[alfars_core::temporal::TradingDate],
    as_of_idx: usize,
    dst_insts: &[alfars_data::InstrumentId],
) -> Option<Vec<f64>> {
    let target_date = if plane.lag_sessions == 1 {
        dates.get(as_of_idx + 1).copied()?
    } else {
        dates.get(as_of_idx).copied()?
    };
    let row_idx = plane.dates.iter().position(|d| *d == target_date)?;
    let p_ncols = plane.instruments.len();
    let inst_map: HashMap<alfars_data::InstrumentId, usize> = plane
        .instruments
        .iter()
        .copied()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let src_off = row_idx * p_ncols;
    let mut out = vec![f64::NAN; dst_insts.len()];
    for (dst, id) in out.iter_mut().zip(dst_insts.iter()) {
        if let Some(&pc) = inst_map.get(id)
            && let Some(&v) = plane.values.get(src_off + pc)
        {
            *dst = v;
        }
    }
    Some(out)
}

fn resolve_rebalance_anchor_idx_live(
    dates: &[alfars_core::temporal::TradingDate],
    spec: &alfars_lab::research_opt::ResearchOptSpec,
) -> Option<usize> {
    if spec.rebalance_every <= 1 {
        return None;
    }
    if let Some(ref anchor_str) = spec.rebalance_anchor
        && let Ok(nd) = NaiveDate::parse_from_str(anchor_str.trim(), "%Y-%m-%d")
            .or_else(|_| NaiveDate::parse_from_str(anchor_str.trim(), "%Y%m%d"))
        && let Ok(anchor_date) = naive_date_to_temporal(nd)
        && let Some(idx) = dates.iter().position(|d| d.date() >= anchor_date)
    {
        return Some(idx);
    }
    Some(0)
}

/// Cutoff-bounded hoisted evaluation context shared between standalone `predict_live`
/// and chronological `run_pseudo_prod` (`AF-125`, `AF-126`, `AF-128`, `AF-132`, `AF-133`).
///
/// All DSL panels, masks, unmasked closes, causal return histories, optimizer constraint
/// planes, and lagged training `FactorValueRecord`s are evaluated ONCE strictly `<= lab.cutoff`,
/// while per-day inference slices strictly `..=as_of_idx` for bit-exact zero-lookahead parity.
struct HoistedLiveContext {
    inner_arc: Arc<Mutex<alfars_lab::AlfarsLab>>,
    pipe_factors: Vec<(String, String)>,
    is_alpha_free: bool,
    external_factors: BTreeMap<String, ExternalFactorEntry>,
    pipe_models: Option<Vec<(String, ModelSpec)>>,
    pipe_blend: Option<BlendSpec>,
    eff_mask_str: Option<String>,
    eff_opt: Option<PyBookSpec>,
    dates: Vec<alfars_core::temporal::TradingDate>,
    date_strs: Vec<String>,
    codes: Vec<String>,
    instruments: Vec<alfars_data::InstrumentId>,
    cutoff: Option<alfars_core::temporal::Timestamp>,
    dsl_values: HashMap<String, Vec<f64>>,
    masks_bool: BTreeMap<String, Vec<bool>>,
    close_aligned: Option<Vec<f64>>,
    returns_history: Option<Vec<f64>>,
    opt_panels: HashMap<String, Vec<f64>>,
    lagged_records: HashMap<String, alfars_lab::records::FactorValueRecord>,
    has_fitted_models: bool,
    max_threads: Option<usize>,
}

#[allow(clippy::too_many_arguments)]
fn build_hoisted_live_context(
    py: Python<'_>,
    lab: &Bound<'_, PyAny>,
    pipeline: &Bound<'_, PyAny>,
    optimizer_override: Option<PyBookSpec>,
    mask: OptArg<Option<Py<PyAny>>>,
    max_threads: Option<usize>,
) -> PyResult<HoistedLiveContext> {
    type LivePipelineParts = (
        Vec<(String, String)>,
        bool,
        BTreeMap<String, ExternalFactorEntry>,
        Option<Vec<(String, ModelSpec)>>,
        Option<BlendSpec>,
        Option<String>,
        Option<PyBookSpec>,
        Vec<UniverseSpecDto>,
    );
    let (
        pipe_factors,
        is_alpha_free,
        external_factors,
        pipe_models,
        pipe_blend,
        pipe_mask,
        pipe_opt,
        pipe_universes,
    ): LivePipelineParts = if let Ok(p) = pipeline.extract::<PyRef<'_, PyPipeline>>() {
        (
            effective_pipeline_factors(&p.spec.factors),
            p.spec.factors.is_empty(),
            p.external_factors.clone(),
            p.spec.models.clone(),
            p.spec.blend.clone(),
            p.spec.mask.clone(),
            p.optimizer.clone(),
            p.spec.universes.clone(),
        )
    } else if let Ok(expr) = pipeline.extract::<String>() {
        (
            vec![("signal".to_string(), expr)],
            false,
            BTreeMap::new(),
            None,
            None,
            None,
            None,
            Vec::new(),
        )
    } else {
        return Err(PyTypeError::new_err(
            "predict_live expects a Pipeline or factor Expr str",
        ));
    };

    if pipe_factors.is_empty() {
        return Err(PyValueError::new_err(
            "predict_live requires at least one factor expression",
        ));
    }
    let mut dsl_factor_items: Vec<(String, String)> = Vec::new();
    for (k, expr) in &pipe_factors {
        if !external_factors.contains_key(k) {
            alfars_lab::strat_label::reject_label_only_ops(expr).map_err(lab_err)?;
            dsl_factor_items.push((k.clone(), expr.clone()));
        }
    }
    if let Some(ref model_entries) = pipe_models {
        for (m_name, m_spec) in model_entries {
            if let ModelSpec::Lgbm(lg) = m_spec {
                validate_lgbm_spec_monotone_af109(lg, &format!("predict_live model {m_name:?}"))?;
            }
        }
    }

    // Register pipeline universes if declared so mask evaluation resolves cleanly.
    if !pipe_universes.is_empty() {
        let mut univ_args = Vec::with_capacity(pipe_universes.len());
        for dto in &pipe_universes {
            univ_args.push(universe_dto_to_py(py, dto)?);
        }
        let args_tuple = PyTuple::new(py, univ_args)?;
        lab.getattr("universe")?
            .getattr("register")?
            .call(args_tuple, None)?;
    }

    // OptArg mask semantics (AF-104):
    // - OptArg::Set(None) => explicitly clears both pipeline mask and lab.default_mask.
    // - OptArg::Set(Some(obj)) => explicit mask override ("" treated as None).
    // - OptArg::Unset => pipeline.mask falling back to lab.default_mask.
    let eff_mask_str: Option<String> = match mask {
        OptArg::Set(None) => None,
        OptArg::Set(Some(obj_py)) => {
            let obj = obj_py.bind(py);
            if obj.is_none() {
                None
            } else {
                let s: String = obj.extract()?;
                if s.is_empty() { None } else { Some(s) }
            }
        }
        OptArg::Unset => match pipe_mask {
            Some(m) => Some(m),
            None => {
                let dm = lab.getattr("default_mask")?;
                if dm.is_none() {
                    None
                } else {
                    dm.extract::<String>().ok().filter(|s| !s.is_empty())
                }
            }
        },
    };

    let eff_opt = optimizer_override.or(pipe_opt);

    let py_lab = lab.extract::<PyRef<'_, PyLab>>()?;
    let inner_arc = Arc::clone(&py_lab.inner);
    drop(py_lab);

    let mut needed_masks: Vec<String> = Vec::new();
    let mut push_unique_mask = |m: &str| {
        if !m.is_empty() && !needed_masks.iter().any(|x| x == m) {
            needed_masks.push(m.to_string());
        }
    };
    if let Some(ref m) = eff_mask_str {
        push_unique_mask(m);
    }
    for dto in &pipe_universes {
        push_unique_mask(&dto.name);
    }
    if let Some(ref entries) = pipe_models {
        for (_, ms) in entries {
            if let Some(m) = ms.mask() {
                push_unique_mask(m);
            }
        }
    }
    if let Some(ref b) = pipe_blend
        && let Some(ref m) = b.mask
    {
        push_unique_mask(m);
    }
    if let Some(ref o) = eff_opt
        && let Some(ref m) = o.inner.mask_expr
    {
        push_unique_mask(m);
    }

    let need_cov_returns = eff_opt.as_ref().is_some_and(|o| {
        !matches!(
            o.inner.covariance,
            alfars_lab::research_opt::ResearchCovModel::None
        )
    });

    // Build list of dynamic optimizer expressions to evaluate ONCE (AF-128, AF-127, AF-125).
    let mut opt_expr_items: Vec<(String, String)> = Vec::new();
    if let Some(ref o) = eff_opt {
        if o.extras.max_weight_plane.is_none()
            && let Some(ref e) = o.inner.max_weight_expr
        {
            opt_expr_items.push(("__opt_max_w".into(), e.clone()));
        }
        if o.extras.min_weight_plane.is_none()
            && let Some(ref e) = o.inner.min_weight_expr
        {
            opt_expr_items.push(("__opt_min_w".into(), e.clone()));
        }
        if o.extras.adv_plane.is_none()
            && let Some(ref e) = o.inner.adv_expr
        {
            opt_expr_items.push(("__opt_adv".into(), e.clone()));
        }
        if o.extras.target_sum_plane.is_none()
            && let Some(ref e) = o.inner.target_sum_expr
        {
            opt_expr_items.push(("__opt_target_sum".into(), e.clone()));
        }
        if o.extras.gross_limit_plane.is_none()
            && let Some(ref e) = o.inner.gross_limit_expr
        {
            opt_expr_items.push(("__opt_gross_limit".into(), e.clone()));
        }
        if o.inner.group_map.is_none()
            && let Some(ref g) = o.inner.group_field
        {
            opt_expr_items.push(("__opt_group".into(), g.clone()));
        }
        if o.extras.benchmark_plane.is_none()
            && let Some(ref b) = o.inner.benchmark_expr
            && b != "equal_weight"
        {
            opt_expr_items.push(("__opt_benchmark".into(), b.clone()));
        }
        if o.extras.risk_budgets_plane.is_none()
            && let Some(alfars_lab::research_opt::RiskBudgetsSpec::Field(ref f)) =
                o.inner.risk_budgets
        {
            opt_expr_items.push(("__opt_risk_budgets".into(), f.clone()));
        }
        if o.extras.style_planes.is_empty() {
            for (k, expr) in o.inner.style_exprs.iter().enumerate() {
                opt_expr_items.push((format!("__opt_style_{k}"), expr.clone()));
            }
        }
    }

    let (dates, codes, cutoff, dsl_values, masks_bool, close_aligned, returns_history, opt_panels) = {
        let dsl_items_clone = dsl_factor_items.clone();
        let mask_clone = eff_mask_str.clone();
        let masks_clone = needed_masks.clone();
        let opt_items_clone = opt_expr_items;
        let inner_for_detach = Arc::clone(&inner_arc);
        py.detach(move || {
            let mut lab_guard = checked_lab(&inner_for_detach)?;
            let cap = lab_guard.budget_max_bytes().unwrap_or(8_589_934_592);
            let eff_threads = max_threads.or_else(|| lab_guard.budget_max_threads());
            let cutoff = lab_guard.epoch_snapshot().map(|(ts, _)| ts);

            let (dates, codes, dsl_values) = if !dsl_items_clone.is_empty() {
                let raw = alfars_lab::factor_matrix::eval_raw_factor_matrix_many(
                    &mut lab_guard,
                    &dsl_items_clone,
                    "long",
                    None,
                    mask_clone.as_deref(),
                    "CN",
                    cap,
                    eff_threads,
                )
                .map_err(lab_err)?;
                if !raw.failures.is_empty() {
                    return Err(PyRuntimeError::new_err(format!(
                        "predict_live failed evaluating factor(s): {:?}",
                        raw.failures
                    )));
                }
                let val_map: HashMap<String, Vec<f64>> = raw.values.into_iter().collect();
                (raw.dates, raw.codes, val_map)
            } else {
                let raw_axis = alfars_lab::factor_matrix::eval_raw_factor_matrix_many(
                    &mut lab_guard,
                    &[("__live_axis_close".to_string(), "close".to_string())],
                    "long",
                    None,
                    None,
                    "CN",
                    cap,
                    eff_threads,
                )
                .map_err(lab_err)?;
                if !raw_axis.failures.is_empty() {
                    return Err(PyRuntimeError::new_err(format!(
                        "predict_live failed resolving lab axis: {:?}",
                        raw_axis.failures
                    )));
                }
                (raw_axis.dates, raw_axis.codes, HashMap::new())
            };

            let n_dates = dates.len();
            let n_codes = codes.len();

            let mut masks_bool: BTreeMap<String, Vec<bool>> = BTreeMap::new();
            if !masks_clone.is_empty() {
                let mb = alfars_lab::factor_matrix::eval_universe_masks_matrix(
                    &mut lab_guard,
                    &masks_clone,
                    cap,
                    eff_threads,
                )
                .map_err(lab_err)?;
                for (mname, vals) in &mb.values {
                    let aligned =
                        align_raw_batch_matrix(&mb.dates, &mb.codes, vals, &dates, &codes);
                    let bools: Vec<bool> = aligned
                        .into_iter()
                        .map(|v| v.is_finite() && v != 0.0)
                        .collect();
                    masks_bool.insert(mname.clone(), bools);
                }
            }

            // Best-effort unmasked `close` panel for `ref_prices` and causal covariance returns.
            let close_panel_opt = alfars_lab::factor_matrix::eval_raw_factor_matrix_many(
                &mut lab_guard,
                &[("__live_close".to_string(), "close".to_string())],
                "long",
                None,
                None,
                "CN",
                cap,
                eff_threads,
            )
            .ok()
            .filter(|cp| cp.failures.is_empty() && !cp.dates.is_empty() && !cp.codes.is_empty());

            let (close_aligned, returns_history) = if let Some(cp) = close_panel_opt
                && let Some((_, cvals)) = cp.values.iter().find(|(k, _)| k == "__live_close")
            {
                let closes = align_raw_batch_matrix(&cp.dates, &cp.codes, cvals, &dates, &codes);
                let rets_opt = if need_cov_returns {
                    let mut rets = vec![f64::NAN; n_dates * n_codes];
                    for t in 1..n_dates {
                        if let (Some(prev_r), Some(curr_r), Some(dst_r)) = (
                            closes.get((t - 1) * n_codes..t * n_codes),
                            closes.get(t * n_codes..(t + 1) * n_codes),
                            rets.get_mut(t * n_codes..(t + 1) * n_codes),
                        ) {
                            for ((&p0, &p1), dst) in
                                prev_r.iter().zip(curr_r.iter()).zip(dst_r.iter_mut())
                            {
                                if p0.is_finite() && p0 > 0.0 && p1.is_finite() && p1 > 0.0 {
                                    *dst = p1 / p0 - 1.0;
                                }
                            }
                        }
                    }
                    Some(rets)
                } else {
                    None
                };
                (Some(closes), rets_opt)
            } else {
                (None, None)
            };

            let mut opt_panels: HashMap<String, Vec<f64>> = HashMap::new();
            if !opt_items_clone.is_empty() {
                let opt_raw = alfars_lab::factor_matrix::eval_raw_factor_matrix_many(
                    &mut lab_guard,
                    &opt_items_clone,
                    "long",
                    None,
                    None,
                    "CN",
                    cap,
                    eff_threads,
                )
                .map_err(lab_err)?;
                if !opt_raw.failures.is_empty() {
                    return Err(PyRuntimeError::new_err(format!(
                        "predict_live failed evaluating optimizer constraint expression(s): {:?}",
                        opt_raw.failures
                    )));
                }
                for (k, vals) in &opt_raw.values {
                    let aligned = align_raw_batch_matrix(
                        &opt_raw.dates,
                        &opt_raw.codes,
                        vals,
                        &dates,
                        &codes,
                    );
                    opt_panels.insert(k.clone(), aligned);
                }
            }

            Ok::<_, PyErr>((
                dates,
                codes,
                cutoff,
                dsl_values,
                masks_bool,
                close_aligned,
                returns_history,
                opt_panels,
            ))
        })?
    };

    let date_strs: Vec<String> = dates
        .iter()
        .map(|d| alfars_lab::t2_weights::format_ymd(d.date()))
        .collect();
    let instruments: Vec<alfars_data::InstrumentId> = codes
        .iter()
        .map(|c| alfars_data::sources::stable_instrument_id(c))
        .collect();

    // Determine whether any model requires lagged `FactorValueRecord` training history and
    // batch-evaluate all required lagged FactorValueRecords ONCE.
    let mut needed_lagged_names: BTreeSet<String> = BTreeSet::new();
    let mut has_fitted_models = false;
    if let Some(ref model_entries) = pipe_models {
        for (_, m_spec) in model_entries {
            let needs_fit = match m_spec {
                ModelSpec::Lgbm(_) | ModelSpec::OnlineExpert(_) => true,
                ModelSpec::Linear(ls) => {
                    let kind = alfars_strat::LinearModelKind::parse(&ls.model)
                        .map_err(|e| PyValueError::new_err(format!("{e}")))?;
                    !(kind.is_label_free() || ls.weights.is_some())
                }
            };
            if needs_fit {
                has_fitted_models = true;
                match m_spec.features() {
                    Some(fs) => {
                        for f in fs {
                            needed_lagged_names.insert(f.clone());
                        }
                    }
                    None => {
                        for (k, _) in &pipe_factors {
                            needed_lagged_names.insert(k.clone());
                        }
                    }
                }
            }
        }
    }

    let mut lagged_records: HashMap<String, alfars_lab::records::FactorValueRecord> =
        HashMap::new();
    if !needed_lagged_names.is_empty() {
        let f_exprs = PyDict::new(py);
        let mut needed_ext: Vec<String> = Vec::new();
        for nm in &needed_lagged_names {
            if external_factors.contains_key(nm) {
                needed_ext.push(nm.clone());
            } else {
                let ex = pipe_factors
                    .iter()
                    .find(|(k, _)| k == nm)
                    .map(|(_, v)| v.as_str())
                    .ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "predict_live model references unknown factor {nm:?}"
                        ))
                    })?;
                f_exprs.set_item(nm.as_str(), ex)?;
            }
        }
        if !f_exprs.is_empty() {
            let eval_kw = PyDict::new(py);
            eval_kw.set_item("mask", eff_mask_str.as_deref())?;
            eval_kw.set_item("batch_size", f_exprs.len().max(1))?;
            eval_kw.set_item("max_threads", max_threads)?;
            let eval_res = lab
                .getattr("factor")?
                .getattr("eval_many")?
                .call((&f_exprs,), Some(&eval_kw))?;
            let failed: i64 = eval_res.get_item("failed")?.extract().unwrap_or(0);
            if failed != 0 {
                let failures = eval_res.get_item("failures")?;
                return Err(PyRuntimeError::new_err(format!(
                    "predict_live failed evaluating lagged training factors: {}",
                    failures.str()?
                )));
            }
            let fac_map = eval_res.get_item("factors")?;
            for (k, v) in mapping_entries(&fac_map, "eval_many['factors']")? {
                let pf = v.extract::<PyRef<'_, PyFactor>>().map_err(|_| {
                    PyRuntimeError::new_err(format!(
                        "predict_live expected Factor for lagged feature {k:?}"
                    ))
                })?;
                lagged_records.insert(k, pf.inner.clone());
            }
        }
        if !needed_ext.is_empty() {
            let mask_mat = match eff_mask_str.as_deref() {
                Some(m) if !m.is_empty() => Some(eval_universe_mask_raw_direct(py, lab, m)?),
                _ => None,
            };
            let cutoff_iso = cutoff.and_then(|ts| {
                let last_micros = ts.micros().saturating_sub(1);
                chrono::DateTime::from_timestamp_micros(last_micros as i64)
                    .map(|dt| dt.date_naive().format("%Y-%m-%d").to_string())
            });
            let py_lab_ref = lab.extract::<PyRef<'_, PyLab>>()?;
            for nm in &needed_ext {
                if let Some(entry) = external_factors.get(nm) {
                    let aligned = align_external_factor_to_lab(
                        &py_lab_ref,
                        entry,
                        nm,
                        &date_strs,
                        &codes,
                        mask_mat.as_ref(),
                        cutoff_iso.as_deref(),
                    )?;
                    lagged_records.insert(nm.clone(), aligned.inner);
                }
            }
        }
    }

    Ok(HoistedLiveContext {
        inner_arc,
        pipe_factors,
        is_alpha_free,
        external_factors,
        pipe_models,
        pipe_blend,
        eff_mask_str,
        eff_opt,
        dates,
        date_strs,
        codes,
        instruments,
        cutoff,
        dsl_values,
        masks_bool,
        close_aligned,
        returns_history,
        opt_panels,
        lagged_records,
        has_fitted_models,
        max_threads,
    })
}

struct HoistedLiveStepOutput {
    pred: alfars_lab::live_predict::LivePredictionResult,
    eligible_mask: Option<Vec<bool>>,
    eff_mask_row: Option<Vec<bool>>,
}

fn canonicalize_bool_vec_by_symbols(
    symbols: &[String],
    vec: Option<Vec<bool>>,
) -> Option<Vec<bool>> {
    let v = vec?;
    let n = symbols.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| symbols.get(a).cmp(&symbols.get(b)));
    if order.iter().enumerate().all(|(i, &p)| i == p) {
        return Some(v);
    }
    Some(order.iter().filter_map(|&i| v.get(i).copied()).collect())
}

/// Evaluate a single causal live step at `as_of_idx` directly from a `HoistedLiveContext`,
/// strictly slicing history `..=as_of_idx` (`AF-125`, `AF-126`, `AF-128`, `AF-132`, `AF-133`, `AF-154`).
#[allow(clippy::too_many_arguments)]
fn evaluate_live_step_from_hoisted(
    ctx: &HoistedLiveContext,
    as_of_idx: usize,
    as_of_str: &str,
    fit_window_range: Option<alfars_core::temporal::DateRange>,
    cur_w_raw_order: Option<&[f64]>,
    parsed_refit_mode: alfars_lab::live_predict::LiveRefitMode,
    skip_model_on_hold: bool,
) -> PyResult<HoistedLiveStepOutput> {
    use alfars_lab::live_predict::{
        LiveOptExtras, LivePredictionResult, blend_live_rows, canonicalize_live_prediction,
        compute_live_max_weight_caps, score_linear_live_row, solve_live_opt_step_with_extras,
    };

    let n_codes = ctx.codes.len();
    let row_off = as_of_idx * n_codes;

    // Extract unlagged boolean universe mask rows aligned to `ctx.codes` at `as_of_idx`.
    let mut live_mask_rows: BTreeMap<String, Vec<bool>> = BTreeMap::new();
    for (mname, flat_bools) in &ctx.masks_bool {
        if let Some(slice) = flat_bools.get(row_off..row_off + n_codes) {
            live_mask_rows.insert(mname.clone(), slice.to_vec());
        }
    }

    let ref_prices: Option<Vec<f64>> = ctx
        .close_aligned
        .as_ref()
        .and_then(|c| c.get(row_off..row_off + n_codes))
        .map(|s| s.to_vec());

    // Helper closures for optimizer constraint rows at `as_of_idx`.
    let extract_opt_panel_row = |key: &str| -> Option<Vec<f64>> {
        ctx.opt_panels
            .get(key)
            .and_then(|v| v.get(row_off..row_off + n_codes))
            .map(|s| s.to_vec())
    };

    // AF-125 hold-day fast path: when `rebalance_every > 1`, `!is_reb`, and `has_holdings`,
    // check daily hard-exit rules on the pre-evaluated `as_of_idx` row and skip model refits
    // and QP/KKT solves while preserving bit-exact target weights & solver status.
    let mut off_cadence_hold_outcome: Option<(Vec<f64>, String, Vec<f64>)> = None;
    if skip_model_on_hold
        && let Some(ref opt_spec) = ctx.eff_opt
        && opt_spec.inner.rebalance_every > 1
        && let Some(cur_w) = cur_w_raw_order
        && cur_w.len() == n_codes
        && cur_w.iter().any(|w| w.abs() > 1e-9)
    {
        let anchor_idx = resolve_rebalance_anchor_idx_live(&ctx.dates, &opt_spec.inner);
        let exec_idx = as_of_idx.saturating_add(1);
        let is_reb = match anchor_idx {
            Some(a) => exec_idx.abs_diff(a) % opt_spec.inner.rebalance_every == 0,
            None => true,
        };
        if !is_reb {
            let mask_row: Option<Vec<bool>> = opt_spec
                .extras
                .mask_plane
                .as_ref()
                .and_then(|p| {
                    extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments)
                })
                .map(|r| r.into_iter().map(|v| v.is_finite() && v != 0.0).collect())
                .or_else(|| {
                    opt_spec
                        .inner
                        .mask_expr
                        .as_deref()
                        .or(ctx.eff_mask_str.as_deref())
                        .and_then(|k| live_mask_rows.get(k).cloned())
                });
            let max_w_row = opt_spec
                .extras
                .max_weight_plane
                .as_ref()
                .and_then(|p| {
                    extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments)
                })
                .or_else(|| extract_opt_panel_row("__opt_max_w"));
            let adv_row = opt_spec
                .extras
                .adv_plane
                .as_ref()
                .and_then(|p| {
                    extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments)
                })
                .or_else(|| extract_opt_panel_row("__opt_adv"));
            let vol_ubs = compute_live_max_weight_caps(
                n_codes,
                max_w_row.as_deref(),
                adv_row.as_deref(),
                &opt_spec.inner,
            );
            let mut out_w = cur_w.to_vec();
            let mut changed = false;
            for (i, w) in out_w.iter_mut().enumerate() {
                if w.abs() <= 1e-12 {
                    continue;
                }
                let mask_ok = mask_row
                    .as_deref()
                    .is_none_or(|m| m.get(i).copied().unwrap_or(false));
                let hard_cap_zero = vol_ubs.get(i).copied().unwrap_or(f64::INFINITY) <= 1e-12;
                let force_exit_mask = !mask_ok
                    && opt_spec.inner.disqualified_policy
                        == alfars_lab::research_opt::DisqualifiedPolicy::ForceExit;
                if hard_cap_zero || force_exit_mask {
                    *w = 0.0;
                    changed = true;
                }
            }
            let st = if changed {
                "hard_exit_off_cadence".to_string()
            } else {
                "hold_off_cadence".to_string()
            };
            if ctx.has_fitted_models {
                let inst_ids: Vec<u64> = ctx.instruments.iter().map(|id| id.as_u64()).collect();
                let eff_mask_canon = canonicalize_bool_vec_by_symbols(&ctx.codes, mask_row);
                return Ok(HoistedLiveStepOutput {
                    pred: canonicalize_live_prediction(LivePredictionResult {
                        as_of_date: as_of_str.to_string(),
                        for_execution_session: "next_open".to_string(),
                        lag_sessions: 0,
                        symbols: ctx.codes.clone(),
                        instruments: inst_ids,
                        signal: vec![f64::NAN; n_codes],
                        target_weights: Some(out_w),
                        solver_status: Some(st),
                        is_rebalance_day: Some(false),
                        ref_prices,
                        universe_flags: live_mask_rows,
                        max_weight_caps: Some(vol_ubs),
                        factor_values: BTreeMap::new(),
                        model_scores: BTreeMap::new(),
                    }),
                    eligible_mask: None,
                    eff_mask_row: eff_mask_canon,
                });
            }
            off_cadence_hold_outcome = Some((out_w, st, vol_ubs));
        }
    }

    // Extract per-factor rows at `as_of_idx` (DSL unlagged at `as_of_idx`, external
    // `lag_sessions == 1` `Factor` at `t_exec = as_of_idx + 1`, AF-126).
    let eff_mask_row = ctx
        .eff_mask_str
        .as_deref()
        .and_then(|k| live_mask_rows.get(k).map(Vec::as_slice));
    let mut factor_values: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (name, _) in &ctx.pipe_factors {
        if let Some(ext) = ctx.external_factors.get(name) {
            let next_date_str = ctx.date_strs.get(as_of_idx + 1).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "predict_live(as_of={as_of_str}): external lag_sessions=1 Factor {name:?} \
                     has no T+1 row at the final date {as_of_str} (a lag_sessions=1 external \
                     Factor stores bar-T signal at row T+1)"
                ))
            })?;
            let ext_row_idx = ext
                .date_strs
                .iter()
                .position(|d| d == next_date_str)
                .ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "predict_live(as_of={as_of_str}): external lag_sessions=1 Factor {name:?} \
                         is missing execution-date row {next_date_str} (a lag_sessions=1 external \
                         Factor stores bar-T signal at row T+1)"
                    ))
                })?;
            let ext_c_map: HashMap<&str, usize> = ext
                .symbols
                .iter()
                .enumerate()
                .map(|(i, s)| (s.as_str(), i))
                .collect();
            let ext_off = ext_row_idx * ext.symbols.len();
            let mut row = vec![f64::NAN; n_codes];
            for (i, code) in ctx.codes.iter().enumerate() {
                if eff_mask_row.is_some_and(|m| !m.get(i).copied().unwrap_or(false)) {
                    continue;
                }
                if let Some(&ec) = ext_c_map.get(code.as_str())
                    && let Some(&v) = ext.values.get(ext_off + ec)
                    && let Some(slot) = row.get_mut(i)
                {
                    *slot = v;
                }
            }
            factor_values.insert(name.clone(), row);
        } else {
            let mat = ctx.dsl_values.get(name.as_str()).ok_or_else(|| {
                PyRuntimeError::new_err(format!("predict_live missing evaluated factor {name:?}"))
            })?;
            let row_slice = mat.get(row_off..row_off + n_codes).ok_or_else(|| {
                PyRuntimeError::new_err(format!(
                    "predict_live factor {name:?} row {as_of_idx} out of bounds"
                ))
            })?;
            factor_values.insert(name.clone(), row_slice.to_vec());
        }
    }

    // Score models (if any) on bar `as_of_idx` strictly using parameters fitted `<= as_of - purge_gap`.
    let mut model_scores: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut score_keys: Vec<String> = Vec::new();
    let mut score_rows: Vec<Vec<f64>> = Vec::new();
    let has_models = ctx.pipe_models.as_ref().is_some_and(|m| !m.is_empty());
    let as_of_trading_date = ctx.dates.get(as_of_idx).copied();

    if let Some(ref model_entries) = ctx.pipe_models
        && !model_entries.is_empty()
    {
        for (m_name, m_spec) in model_entries {
            let feat_names: Vec<String> =
                resolve_canonical_model_features(m_spec.features(), &ctx.pipe_factors);
            let raw_feats: Vec<Vec<f64>> = feat_names
                .iter()
                .map(|fnm| {
                    factor_values.get(fnm).cloned().ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "predict_live model {m_name:?} references unknown factor {fnm:?}"
                        ))
                    })
                })
                .collect::<PyResult<Vec<_>>>()?;

            let model_mask_name = m_spec.mask().or(ctx.eff_mask_str.as_deref());
            let model_mask_slice =
                model_mask_name.and_then(|k| live_mask_rows.get(k).map(Vec::as_slice));

            let scored = match m_spec {
                ModelSpec::Linear(ls) => {
                    let parsed_model = alfars_strat::LinearModelKind::parse(&ls.model)
                        .map_err(|e| PyValueError::new_err(format!("{e}")))?;
                    let parsed_transform =
                        alfars_strat::FeatureTransformKind::parse(&ls.feature_transform)
                            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
                    let parsed_impute = alfars_strat::ImputePolicy::parse(&ls.impute)
                        .map_err(|e| PyValueError::new_err(format!("{e}")))?;
                    let is_label_free = parsed_model.is_label_free() || ls.weights.is_some();

                    if is_label_free {
                        let p = feat_names.len();
                        let fixed_w = match &ls.weights {
                            Some(wm) => {
                                let mut wv = Vec::with_capacity(p);
                                for nm in &feat_names {
                                    wv.push(*wm.get(nm).ok_or_else(|| {
                                        PyValueError::new_err(format!(
                                            "predict_live LinearSpec.weights missing {nm:?}"
                                        ))
                                    })?);
                                }
                                Some(wv)
                            }
                            None => None,
                        };
                        let coefs: Vec<f64> = if let Some(ref fw) = fixed_w {
                            if ls.l1_normalize {
                                let s: f64 = fw.iter().map(|v| v.abs()).sum();
                                if s > 1e-12 {
                                    fw.iter().map(|v| v / s).collect()
                                } else {
                                    vec![0.0; p]
                                }
                            } else {
                                fw.clone()
                            }
                        } else {
                            vec![1.0 / (p as f64); p]
                        };
                        score_linear_live_row(
                            &raw_feats,
                            model_mask_slice,
                            &coefs,
                            0.0,
                            parsed_transform,
                            parsed_impute,
                            ls.post_zscore,
                        )
                        .map_err(lab_err)?
                    } else {
                        let parsed_fit_mode =
                            alfars_lab::FitMode::parse(&ls.fit_mode).map_err(lab_err)?;
                        let factor_refs: Vec<&alfars_lab::records::FactorValueRecord> = feat_names
                            .iter()
                            .map(|nm| {
                                ctx.lagged_records.get(nm).ok_or_else(|| {
                                    PyRuntimeError::new_err(format!(
                                        "predict_live missing lagged factor {nm:?}"
                                    ))
                                })
                            })
                            .collect::<PyResult<Vec<_>>>()?;
                        let factor_as_of_idx = as_of_trading_date
                            .and_then(|td| {
                                factor_refs
                                    .first()
                                    .and_then(|f| f.dates().iter().position(|d| *d == td))
                            })
                            .unwrap_or(as_of_idx);
                        let options = alfars_lab::ResearchLinearOptions {
                            model: parsed_model,
                            label: ls.label.clone(),
                            mask_expr: model_mask_name.map(ToString::to_string),
                            fit_mode: parsed_fit_mode,
                            rolling_window_days: ls
                                .rolling_window_days
                                .map(|v| usize::try_from(v).unwrap_or(0)),
                            purge_gap: ls.purge_gap.map(|v| usize::try_from(v).unwrap_or(0)),
                            alpha: ls.alpha,
                            alphas: ls.alphas.clone(),
                            l1_ratio: ls.l1_ratio,
                            cv_folds: ls.cv_folds.max(2) as usize,
                            positive: ls.positive,
                            fit_intercept: ls.fit_intercept,
                            l1_normalize: ls.l1_normalize,
                            feature_transform: parsed_transform,
                            impute: parsed_impute,
                            post_zscore: ls.post_zscore,
                            max_threads: ctx.max_threads,
                            feature_names: Some(feat_names.clone()),
                            fixed_weights: None,
                            min_feature_weight: ls.min_feature_weight,
                            max_feature_weight: ls.max_feature_weight,
                        };
                        let cadence = usize::try_from(ls.cadence_days).map_err(|_| {
                            PyValueError::new_err(format!(
                                "LinearSpec.cadence_days must be positive (got {})",
                                ls.cadence_days
                            ))
                        })?;
                        let mut lab_guard = checked_lab(&ctx.inner_arc)?;
                        let cap = lab_guard
                            .budget_max_bytes()
                            .map(|b| b as usize)
                            .unwrap_or(4 << 30);
                        lab_guard
                            .research_linear_live_row(
                                &factor_refs,
                                None,
                                &raw_feats,
                                model_mask_slice,
                                factor_as_of_idx,
                                fit_window_range,
                                cadence,
                                parsed_refit_mode,
                                options,
                                cap,
                            )
                            .map_err(lab_err)?
                    }
                }
                ModelSpec::Lgbm(lg) => {
                    let parsed_fit_mode =
                        alfars_lab::FitMode::parse(&lg.fit_mode).map_err(lab_err)?;
                    let parsed_transform =
                        alfars_strat::FeatureTransformKind::parse(&lg.feature_transform)
                            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
                    let factor_refs: Vec<&alfars_lab::records::FactorValueRecord> = feat_names
                        .iter()
                        .map(|nm| {
                            ctx.lagged_records.get(nm).ok_or_else(|| {
                                PyRuntimeError::new_err(format!(
                                    "predict_live missing lagged factor {nm:?}"
                                ))
                            })
                        })
                        .collect::<PyResult<Vec<_>>>()?;
                    let factor_as_of_idx = as_of_trading_date
                        .and_then(|td| {
                            factor_refs
                                .first()
                                .and_then(|f| f.dates().iter().position(|d| *d == td))
                        })
                        .unwrap_or(as_of_idx);
                    let cadence = usize::try_from(lg.cadence_days).map_err(|_| {
                        PyValueError::new_err(format!(
                            "LgbmSpec.cadence_days must be positive (got {})",
                            lg.cadence_days
                        ))
                    })?;
                    let n_est = usize::try_from(lg.n_estimators).map_err(|_| {
                        PyValueError::new_err(format!(
                            "LgbmSpec.n_estimators must be positive (got {})",
                            lg.n_estimators
                        ))
                    })?;
                    let (lgbm_params, monotone_constraints) = lgbm_spec_to_options_params(
                        lg,
                        &feat_names,
                        &format!("predict_live model {m_name:?}"),
                    )?;
                    let options = alfars_lab::ResearchLgbmOptions {
                        label: lg.label.clone(),
                        mask_expr: model_mask_name.map(ToString::to_string),
                        fit_mode: parsed_fit_mode,
                        rolling_window_days: lg
                            .rolling_window_days
                            .map(|v| usize::try_from(v).unwrap_or(0)),
                        purge_gap: lg.purge_gap.map(|v| usize::try_from(v).unwrap_or(0)),
                        lgbm_params,
                        feature_transform: parsed_transform,
                        post_zscore: lg.post_zscore,
                        include_model_text: false,
                        max_threads: ctx.max_threads,
                        feature_names: Some(feat_names.clone()),
                        monotone_constraints,
                    };
                    let mut lab_guard = checked_lab(&ctx.inner_arc)?;
                    let cap = lab_guard
                        .budget_max_bytes()
                        .map(|b| b as usize)
                        .unwrap_or(4 << 30);
                    lab_guard
                        .research_lgbm_live_row(
                            &factor_refs,
                            None,
                            &raw_feats,
                            model_mask_slice,
                            factor_as_of_idx,
                            fit_window_range,
                            cadence,
                            n_est,
                            parsed_refit_mode,
                            options,
                            cap,
                        )
                        .map_err(lab_err)?
                }
                ModelSpec::OnlineExpert(oe) => {
                    let parsed_method =
                        alfars_lab::parse_online_expert_method(&oe.method).map_err(lab_err)?;
                    let parsed_loss =
                        alfars_lab::parse_online_loss_kind(&oe.loss).map_err(lab_err)?;
                    let parsed_transform =
                        alfars_strat::FeatureTransformKind::parse(&oe.feature_transform)
                            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
                    let factor_refs: Vec<&alfars_lab::records::FactorValueRecord> = feat_names
                        .iter()
                        .map(|nm| {
                            ctx.lagged_records.get(nm).ok_or_else(|| {
                                PyRuntimeError::new_err(format!(
                                    "predict_live missing lagged factor {nm:?}"
                                ))
                            })
                        })
                        .collect::<PyResult<Vec<_>>>()?;
                    let factor_as_of_idx = as_of_trading_date
                        .and_then(|td| {
                            factor_refs
                                .first()
                                .and_then(|f| f.dates().iter().position(|d| *d == td))
                        })
                        .unwrap_or(as_of_idx);
                    let pg_opt: Option<usize> = match oe.purge_gap {
                        Some(pg) => Some(usize::try_from(pg).map_err(|_| {
                            PyValueError::new_err(format!(
                                "OnlineExpertSpec.purge_gap must be >= 1 (got {pg})"
                            ))
                        })?),
                        None => None,
                    };
                    let options = alfars_lab::OnlineExpertResearchOptions {
                        method: parsed_method,
                        eta: oe.eta,
                        alpha_share: oe.alpha_share,
                        discount: oe.discount,
                        loss: parsed_loss,
                        purge_gap: pg_opt,
                        min_obs: oe.min_obs,
                        label: oe.label.clone(),
                        mask_expr: model_mask_name.map(ToString::to_string),
                        feature_transform: parsed_transform,
                        post_zscore: oe.post_zscore,
                        max_threads: ctx.max_threads,
                        feature_names: Some(feat_names.clone()),
                    };
                    let mut lab_guard = checked_lab(&ctx.inner_arc)?;
                    let cap = lab_guard
                        .budget_max_bytes()
                        .map(|b| b as usize)
                        .unwrap_or(4 << 30);
                    let (live_scores, _w, _neff, _nupd) = lab_guard
                        .research_online_live_row(
                            &factor_refs,
                            None,
                            &raw_feats,
                            model_mask_slice,
                            factor_as_of_idx,
                            fit_window_range,
                            options,
                            cap,
                        )
                        .map_err(lab_err)?;
                    live_scores
                }
            };
            model_scores.insert(m_name.clone(), scored.clone());
            score_keys.push(m_name.clone());
            score_rows.push(scored);
        }
    } else {
        for (name, _) in &ctx.pipe_factors {
            score_keys.push(name.clone());
            if let Some(fv) = factor_values.get(name) {
                score_rows.push(fv.clone());
            }
        }
    }

    let final_signal = if score_rows.len() == 1
        && (ctx.pipe_blend.is_none() || ctx.is_alpha_free)
        && let Some(first_row) = score_rows.first()
    {
        first_row.clone()
    } else {
        let default_blend = if has_models {
            "zscore_average"
        } else {
            "rank_average"
        };
        let blend_method = ctx
            .pipe_blend
            .as_ref()
            .map(|b| b.method.as_str())
            .unwrap_or(default_blend);
        let blend_weights: Option<Vec<f64>> = ctx.pipe_blend.as_ref().and_then(|b| {
            b.weights.as_ref().map(|bw| match bw {
                BlendWeights::Positional(v) => v.clone(),
                BlendWeights::Named(wm) => score_keys
                    .iter()
                    .map(|k| wm.get(k).copied().unwrap_or(1.0))
                    .collect(),
            })
        });
        let blend_mask_slice = ctx
            .pipe_blend
            .as_ref()
            .and_then(|b| b.mask.as_deref())
            .or(ctx.eff_mask_str.as_deref())
            .and_then(|k| live_mask_rows.get(k).map(Vec::as_slice));
        blend_live_rows(
            &score_rows,
            blend_method,
            blend_weights.as_deref(),
            blend_mask_slice,
        )
        .map_err(lab_err)?
    };

    // Optional single-step live optimization for T+1 Open target weights with full parity
    // (`benchmark_weights`, `"equal_weight"`, `styles`, `risk_budgets`, `group_field`, AF-128, AF-154).
    let (
        target_weights,
        solver_status,
        is_rebalance_day,
        max_weight_caps,
        eligible_mask_raw,
        eff_mask_raw,
    ) = if let Some((hold_w, hold_st, hold_caps)) = off_cadence_hold_outcome {
        (
            Some(hold_w),
            Some(hold_st),
            Some(false),
            Some(hold_caps),
            None,
            None,
        )
    } else if let Some(ref opt_spec) = ctx.eff_opt {
        let mask_row: Option<Vec<bool>> = opt_spec
            .extras
            .mask_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .map(|r| r.into_iter().map(|v| v.is_finite() && v != 0.0).collect())
            .or_else(|| {
                opt_spec
                    .inner
                    .mask_expr
                    .as_deref()
                    .or(ctx.eff_mask_str.as_deref())
                    .and_then(|k| live_mask_rows.get(k).cloned())
            });
        let max_w_row = opt_spec
            .extras
            .max_weight_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_max_w"));
        let min_w_row = opt_spec
            .extras
            .min_weight_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_min_w"));
        let adv_row = opt_spec
            .extras
            .adv_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_adv"));
        let ts_override = opt_spec
            .extras
            .target_sum_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_target_sum"))
            .and_then(|v| {
                let fin: Vec<f64> = v.into_iter().filter(|x| x.is_finite()).collect();
                (!fin.is_empty()).then(|| fin.iter().sum::<f64>() / (fin.len() as f64))
            })
            .or_else(|| {
                opt_spec
                    .inner
                    .target_sum_by_date
                    .as_ref()
                    .and_then(|m| m.get(as_of_str).copied())
            })
            .or_else(|| {
                opt_spec
                    .inner
                    .target_sum_series
                    .as_ref()
                    .and_then(|s| s.get(as_of_idx).copied())
            });
        let gl_override = opt_spec
            .extras
            .gross_limit_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_gross_limit"))
            .and_then(|v| {
                let fin: Vec<f64> = v.into_iter().filter(|x| x.is_finite()).collect();
                (!fin.is_empty()).then(|| fin.iter().sum::<f64>() / (fin.len() as f64))
            })
            .or_else(|| {
                opt_spec
                    .inner
                    .gross_limit_by_date
                    .as_ref()
                    .and_then(|m| m.get(as_of_str).copied())
            })
            .or_else(|| {
                opt_spec
                    .inner
                    .gross_limit_series
                    .as_ref()
                    .and_then(|s| s.get(as_of_idx).copied())
            });

        let group_ids: Option<Vec<i64>> = if let Some(ref gm) = opt_spec.inner.group_map {
            Some(
                ctx.codes
                    .iter()
                    .map(|s| *gm.get(s).unwrap_or(&-1))
                    .collect(),
            )
        } else {
            extract_opt_panel_row("__opt_group").map(|row| {
                row.into_iter()
                    .map(|v| if v.is_finite() { v.round() as i64 } else { -1 })
                    .collect()
            })
        };

        let benchmark_row: Option<Vec<f64>> = opt_spec
            .extras
            .benchmark_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_benchmark"));

        let risk_budgets_row: Option<Vec<f64>> = opt_spec
            .extras
            .risk_budgets_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_risk_budgets"));

        let (styles_row_major, n_styles): (Option<Vec<f64>>, usize) =
            if !opt_spec.extras.style_planes.is_empty() {
                let ns = opt_spec.extras.style_planes.len();
                let mut rows = Vec::with_capacity(ns);
                for plane in &opt_spec.extras.style_planes {
                    let r =
                        extract_lagged_plane_row_at(plane, &ctx.dates, as_of_idx, &ctx.instruments)
                            .unwrap_or_else(|| vec![f64::NAN; n_codes]);
                    rows.push(r);
                }
                let mut packed = vec![0.0_f64; n_codes * ns];
                for i in 0..n_codes {
                    let dst_off = i * ns;
                    for (k, r) in rows.iter().enumerate() {
                        if let (Some(dst), Some(&v)) = (packed.get_mut(dst_off + k), r.get(i)) {
                            *dst = v;
                        }
                    }
                }
                (Some(packed), ns)
            } else if !opt_spec.inner.style_exprs.is_empty() {
                let ns = opt_spec.inner.style_exprs.len();
                let mut packed = vec![f64::NAN; n_codes * ns];
                for k in 0..ns {
                    if let Some(r) = extract_opt_panel_row(&format!("__opt_style_{k}")) {
                        for (i, &v) in r.iter().enumerate() {
                            if let Some(dst) = packed.get_mut(i * ns + k) {
                                *dst = v;
                            }
                        }
                    }
                }
                (Some(packed), ns)
            } else {
                (None, 0)
            };

        let style_bounds_vec: Option<Vec<f64>> = if n_styles > 0 && !opt_spec.inner.style_neutral {
            if let Some(ref bmap) = opt_spec.inner.style_bound_map {
                let style_names: Vec<String> = if !opt_spec.extras.style_planes.is_empty() {
                    opt_spec
                        .extras
                        .style_planes
                        .iter()
                        .map(|sp| sp.name.clone())
                        .collect()
                } else {
                    opt_spec.inner.style_exprs.clone()
                };
                let mut bv = Vec::with_capacity(n_styles);
                for name in &style_names {
                    if let Some(&b) = bmap.get(name) {
                        bv.push(b);
                    } else {
                        return Err(PyValueError::new_err(format!(
                            "style_bounds missing entry for style {name:?}"
                        )));
                    }
                }
                Some(bv)
            } else {
                opt_spec.inner.style_bound_scalar.map(|s| vec![s; n_styles])
            }
        } else {
            None
        };

        let extras = LiveOptExtras {
            benchmark_row: benchmark_row.as_deref(),
            risk_budgets_row: risk_budgets_row.as_deref(),
            symbols: Some(ctx.codes.as_slice()),
            styles_row_major: styles_row_major.as_deref(),
            n_styles,
            style_bounds: style_bounds_vec.as_deref(),
        };

        let caps = compute_live_max_weight_caps(
            n_codes,
            max_w_row.as_deref(),
            adv_row.as_deref(),
            &opt_spec.inner,
        );
        let outcome = solve_live_opt_step_with_extras(
            as_of_str,
            &ctx.dates,
            as_of_idx,
            &final_signal,
            mask_row.as_deref(),
            max_w_row.as_deref(),
            min_w_row.as_deref(),
            adv_row.as_deref(),
            group_ids.as_deref(),
            ts_override,
            gl_override,
            ctx.returns_history.as_deref(),
            &opt_spec.inner,
            cur_w_raw_order,
            &extras,
        )
        .map_err(lab_err)?;
        (
            Some(outcome.weights),
            Some(outcome.solver_status),
            Some(outcome.is_rebalance_day),
            Some(caps),
            Some(outcome.eligible_mask),
            mask_row,
        )
    } else {
        (None, None, None, None, None, None)
    };

    let inst_ids: Vec<u64> = ctx.instruments.iter().map(|id| id.as_u64()).collect();
    let eligible_mask = canonicalize_bool_vec_by_symbols(&ctx.codes, eligible_mask_raw);
    let eff_mask_row = canonicalize_bool_vec_by_symbols(&ctx.codes, eff_mask_raw);
    Ok(HoistedLiveStepOutput {
        pred: canonicalize_live_prediction(LivePredictionResult {
            as_of_date: as_of_str.to_string(),
            for_execution_session: "next_open".to_string(),
            lag_sessions: 0,
            symbols: ctx.codes.clone(),
            instruments: inst_ids,
            signal: final_signal,
            target_weights,
            solver_status,
            is_rebalance_day,
            ref_prices,
            universe_flags: live_mask_rows,
            max_weight_caps,
            factor_values: if ctx.is_alpha_free {
                BTreeMap::new()
            } else {
                factor_values
            },
            model_scores,
        }),
        eligible_mask,
        eff_mask_row,
    })
}

/// Evaluate an unlagged (`lag_sessions = 0`) bar-`as_of <= cutoff` live prediction
/// for `T+1 Open` order generation (`AF-058`, `AF-092`..`AF-095`, `AF-104`, `AF-126`, `AF-128`, `AF-132`, `AF-133`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_live_for_lab(
    py: Python<'_>,
    lab: &Bound<'_, PyAny>,
    pipeline: &Bound<'_, PyAny>,
    as_of: Option<&Bound<'_, PyAny>>,
    fit_window: Option<&Bound<'_, PyAny>>,
    current_weights: Option<&Bound<'_, PyAny>>,
    optimizer: Option<&Bound<'_, PyAny>>,
    mask: OptArg<Option<Py<PyAny>>>,
    refit_mode: &str,
    unknown_initial_policy: &str,
    max_threads: Option<usize>,
) -> PyResult<PyLivePrediction> {
    use alfars_lab::live_predict::{LiveRefitMode, UnknownInitialPolicy, resolve_live_as_of_index};

    let parsed_refit_mode =
        LiveRefitMode::parse(refit_mode).map_err(|e| PyValueError::new_err(format!("{e}")))?;
    let parsed_unknown_policy = UnknownInitialPolicy::parse(unknown_initial_policy)
        .map_err(|e| PyValueError::new_err(format!("{e}")))?;

    let as_of_core: Option<alfars_core::temporal::Date> = match as_of {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let nd = normalize_naive_date(obj, "as_of")?;
            Some(naive_date_to_temporal(nd)?)
        }
    };

    let fit_window_range: Option<alfars_core::temporal::DateRange> = match fit_window {
        Some(fw) if !fw.is_none() => {
            let (s, e) = parse_window_pair(fw, "fit_window")?;
            let sd = naive_date_to_temporal(s)?;
            let ed = naive_date_to_temporal(e)?;
            Some(
                alfars_core::temporal::DateRange::new(sd, ed)
                    .ok_or_else(|| PyValueError::new_err("fit_window start must be <= end"))?,
            )
        }
        _ => None,
    };

    let opt_override: Option<PyBookSpec> = match optimizer {
        Some(o) if !o.is_none() => Some(o.extract::<PyRef<'_, PyBookSpec>>()?.clone()),
        _ => None,
    };

    let ctx = build_hoisted_live_context(py, lab, pipeline, opt_override, mask, max_threads)?;
    let (as_of_idx, as_of_str) =
        resolve_live_as_of_index(&ctx.dates, as_of_core, ctx.cutoff).map_err(lab_err)?;

    let n_codes = ctx.codes.len();
    let cur_w_vec: Option<Vec<f64>> = match current_weights {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            if is_mapping(obj) {
                let mut wv = vec![0.0_f64; n_codes];
                let sym_to_idx: HashMap<&str, usize> = ctx
                    .codes
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.as_str(), i))
                    .collect();
                let mut unknown: Vec<String> = Vec::new();
                for (ks, v) in mapping_entries(obj, "current_weights")? {
                    let fv: f64 = v.extract()?;
                    if !fv.is_finite() {
                        return Err(PyValueError::new_err(format!(
                            "predict_live current_weights[{ks:?}] must be finite (got {fv})"
                        )));
                    }
                    if let Some(&idx) = sym_to_idx.get(ks.trim()) {
                        if let Some(slot) = wv.get_mut(idx) {
                            *slot = fv;
                        }
                    } else if fv.abs() > 1e-12 {
                        unknown.push(format!("{ks}={fv:.6}"));
                    }
                }
                if !unknown.is_empty() {
                    unknown.sort();
                    let msg = format!(
                        "predict_live current_weights contains non-zero weight(s) for unknown symbol(s) not in axis: {} (pass unknown_initial_policy='warn' or 'ignore' to drop them)",
                        unknown.join(", ")
                    );
                    match parsed_unknown_policy {
                        UnknownInitialPolicy::Error => {
                            return Err(PyValueError::new_err(msg));
                        }
                        UnknownInitialPolicy::Warn => {
                            let warnings = py.import("warnings")?;
                            warnings.call_method1("warn", (msg,))?;
                        }
                        UnknownInitialPolicy::Ignore => {}
                    }
                }
                Some(wv)
            } else {
                let mut wv = Vec::new();
                for item in obj.try_iter()? {
                    let fv: f64 = item?.extract()?;
                    if !fv.is_finite() {
                        return Err(PyValueError::new_err(format!(
                            "predict_live current_weights values must be finite (got {fv})"
                        )));
                    }
                    wv.push(fv);
                }
                // Map from canonical lexicographical symbol order back to ctx.codes order.
                if wv.len() == n_codes {
                    let mut sorted_order: Vec<usize> = (0..n_codes).collect();
                    sorted_order.sort_by(|&a, &b| ctx.codes.get(a).cmp(&ctx.codes.get(b)));
                    let mut mapped = vec![0.0_f64; n_codes];
                    for (&w_val, &raw_i) in wv.iter().zip(sorted_order.iter()) {
                        if let Some(slot) = mapped.get_mut(raw_i) {
                            *slot = w_val;
                        }
                    }
                    Some(mapped)
                } else {
                    Some(wv)
                }
            }
        }
    };

    let step = evaluate_live_step_from_hoisted(
        &ctx,
        as_of_idx,
        &as_of_str,
        fit_window_range,
        cur_w_vec.as_deref(),
        parsed_refit_mode,
        false,
    )?;
    Ok(PyLivePrediction { inner: step.pred })
}

// ---------------------------------------------------------------------------
// 8. PseudoProdResult, run_pseudo_prod_for_lab & audit_parity_for_lab (AF-102)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct PseudoProdSummaryData {
    total_return: f64,
    ann_return: f64,
    ann_vol: f64,
    sharpe: f64,
    max_drawdown: f64,
    avg_daily_turnover_1way: f64,
    final_nav: f64,
    avg_cash_ratio: f64,
    n_days: usize,
    intraday_attribution: Option<alfars_lab::pseudo_prod_intraday::IntradayExecutionAttribution>,
}

/// Chronological day-by-day pseudo-production replay result returned by
/// `lab.run_pseudo_prod(...)` (`AF-102`, `AF-108`).
///
/// Tracks per-session NAV, daily returns, cash, cash ratio, 1-way turnover, realized and
/// target weights, unlagged signals, solver statuses, summary KPIs (including intraday
/// fill-rate, unfilled-ratio, spread-cost, market-impact, and total-slippage bps
/// attribution when `matching` is `"snapshot"` or `"lob"`), and
/// `compare_matrix(...)` Matrix-vs-Pseudo-Prod parity diagnostics.
#[pyclass(name = "PseudoProdResult", frozen, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct PyPseudoProdResult {
    dates: Vec<String>,
    symbols: Vec<String>,
    matching: String,
    initial_cash: f64,
    nav: Vec<f64>,
    daily_returns: Vec<f64>,
    cash: Vec<f64>,
    cash_ratio: Vec<f64>,
    turnover_1way: Vec<f64>,
    realized_weights: Vec<f64>,
    target_weights: Vec<f64>,
    signals: Vec<f64>,
    solver_statuses: Vec<String>,
    summary_data: PseudoProdSummaryData,
}

impl PyPseudoProdResult {
    fn build_record_batch(&self) -> PyResult<RecordBatch> {
        let turnover_2way: Vec<f64> = self.turnover_1way.iter().map(|&v| 2.0 * v).collect();
        let schema = Arc::new(Schema::new(vec![
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("nav", DataType::Float64, false),
            Field::new("daily_return", DataType::Float64, false),
            Field::new("return", DataType::Float64, false),
            Field::new("cash", DataType::Float64, false),
            Field::new("cash_ratio", DataType::Float64, false),
            Field::new("turnover_1way", DataType::Float64, false),
            Field::new("turnover_2way", DataType::Float64, false),
            Field::new("solver_status", DataType::Utf8, false),
        ]));
        let cols: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter_values(
                self.dates.iter().map(String::as_str),
            )),
            Arc::new(Float64Array::from(self.nav.clone())),
            Arc::new(Float64Array::from(self.daily_returns.clone())),
            Arc::new(Float64Array::from(self.daily_returns.clone())),
            Arc::new(Float64Array::from(self.cash.clone())),
            Arc::new(Float64Array::from(self.cash_ratio.clone())),
            Arc::new(Float64Array::from(self.turnover_1way.clone())),
            Arc::new(Float64Array::from(turnover_2way)),
            Arc::new(StringArray::from_iter_values(
                self.solver_statuses.iter().map(String::as_str),
            )),
        ];
        RecordBatch::try_new(schema, cols).map_err(|e| {
            PyRuntimeError::new_err(format!("PseudoProdResult Arrow build failed: {e}"))
        })
    }
}

#[pymethods]
impl PyPseudoProdResult {
    #[getter]
    fn dates(&self) -> Vec<String> {
        self.dates.clone()
    }

    #[getter]
    fn symbols(&self) -> Vec<String> {
        self.symbols.clone()
    }

    #[getter]
    fn matching(&self) -> &str {
        &self.matching
    }

    #[getter]
    fn initial_cash(&self) -> f64 {
        self.initial_cash
    }

    #[getter]
    fn nav<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.nav)
    }

    #[getter]
    fn daily_returns<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.daily_returns)
    }

    #[getter]
    fn cash<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.cash)
    }

    #[getter]
    fn cash_ratio<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.cash_ratio)
    }

    #[getter]
    fn turnover_1way<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.turnover_1way)
    }

    #[getter]
    fn realized_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = Array2::from_shape_vec(
            (self.dates.len(), self.symbols.len()),
            self.realized_weights.clone(),
        )
        .map_err(|e| PyRuntimeError::new_err(format!("realized_weights shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn target_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = Array2::from_shape_vec(
            (self.dates.len(), self.symbols.len()),
            self.target_weights.clone(),
        )
        .map_err(|e| PyRuntimeError::new_err(format!("target_weights shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn signals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr =
            Array2::from_shape_vec((self.dates.len(), self.symbols.len()), self.signals.clone())
                .map_err(|e| PyRuntimeError::new_err(format!("signals shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn solver_statuses(&self) -> Vec<String> {
        self.solver_statuses.clone()
    }

    #[getter]
    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("total_return", self.summary_data.total_return)?;
        d.set_item("ann_return", self.summary_data.ann_return)?;
        d.set_item("ann_vol", self.summary_data.ann_vol)?;
        d.set_item("sharpe", self.summary_data.sharpe)?;
        d.set_item("max_drawdown", self.summary_data.max_drawdown)?;
        d.set_item(
            "avg_daily_turnover_1way",
            self.summary_data.avg_daily_turnover_1way,
        )?;
        d.set_item("final_nav", self.summary_data.final_nav)?;
        d.set_item("avg_cash_ratio", self.summary_data.avg_cash_ratio)?;
        d.set_item("n_days", self.summary_data.n_days)?;
        d.set_item("matching", self.matching.as_str())?;
        if let Some(ref attr) = self.summary_data.intraday_attribution {
            d.set_item("fill_rate", attr.fill_rate)?;
            d.set_item("unfilled_ratio", attr.unfilled_ratio)?;
            d.set_item("spread_cost_bps", attr.spread_cost_bps)?;
            d.set_item("market_impact_bps", attr.market_impact_bps)?;
            d.set_item("total_slippage_bps", attr.total_slippage_bps)?;
            d.set_item("total_orders", attr.total_orders)?;
            d.set_item("filled_orders", attr.filled_orders)?;
            d.set_item("partial_fill_orders", attr.partial_fill_orders)?;
            d.set_item("unfilled_orders", attr.unfilled_orders)?;
            d.set_item("matched_sessions", attr.matched_sessions)?;
        }
        Ok(d)
    }

    /// Convert per-day trajectory (`trade_date`, `nav`, `daily_return`, `return`, `cash`,
    /// `cash_ratio`, `turnover_1way`, `turnover_2way`, `solver_status`) to a Polars DataFrame
    /// (`AF-157`).
    ///
    /// Schema parity with `BacktestResult.to_polars()`: `return == daily_return` and
    /// `turnover_2way == 2.0 * turnover_1way`.
    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let batch = self.build_record_batch()?;
        record_batch_to_polars(py, batch)
    }

    /// Convert per-day trajectory (`trade_date`, `nav`, `daily_return`, `return`, `cash`,
    /// `cash_ratio`, `turnover_1way`, `turnover_2way`, `solver_status`) to a Pandas DataFrame
    /// (`AF-157`).
    ///
    /// Schema parity with `BacktestResult.to_pandas()`: `return == daily_return` and
    /// `turnover_2way == 2.0 * turnover_1way`.
    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let batch = self.build_record_batch()?;
        record_batch_to_pandas(py, batch)
    }

    /// Compare this chronological pseudo-production replay against a Matrix `PipelineRun`
    /// and return signal, weight, solver-status, and NAV parity diagnostics (`AF-102`).
    #[pyo3(signature = (matrix_run, *, signal_tol=1e-6, weight_tol=1e-3, tracking_error_tol=0.05))]
    fn compare_matrix(
        &self,
        py: Python<'_>,
        matrix_run: &Bound<'_, PyAny>,
        signal_tol: f64,
        weight_tol: f64,
        tracking_error_tol: f64,
    ) -> PyResult<Py<PyAny>> {
        if !signal_tol.is_finite() || signal_tol < 0.0 {
            return Err(PyValueError::new_err("signal_tol must be finite >= 0.0"));
        }
        if !weight_tol.is_finite() || weight_tol < 0.0 {
            return Err(PyValueError::new_err("weight_tol must be finite >= 0.0"));
        }
        if !tracking_error_tol.is_finite() || tracking_error_tol < 0.0 {
            return Err(PyValueError::new_err(
                "tracking_error_tol must be finite >= 0.0",
            ));
        }

        // Extract signal, opt, and backtest from PipelineRun (or compatible object/mapping).
        let (sig_obj_opt, opt_obj_opt, bt_obj_opt): (
            Option<Bound<'_, PyAny>>,
            Option<Bound<'_, PyAny>>,
            Option<Bound<'_, PyAny>>,
        ) = if let Ok(run) = matrix_run.extract::<PyRef<'_, PyPipelineRun>>() {
            let sig = run.signal.bind(py).clone();
            let opt = if !run.opt.is_none(py) {
                Some(run.opt.bind(py).clone())
            } else {
                None
            };
            let bt = if !run.backtest.is_none(py) {
                Some(run.backtest.bind(py).clone())
            } else {
                None
            };
            (Some(sig), opt, bt)
        } else if is_mapping(matrix_run) {
            (
                py_mapping_get(matrix_run, "signal")?,
                py_mapping_get(matrix_run, "opt")?,
                py_mapping_get(matrix_run, "backtest")?,
            )
        } else {
            let sig = matrix_run.getattr("signal").ok().filter(|v| !v.is_none());
            let opt = matrix_run.getattr("opt").ok().filter(|v| !v.is_none());
            let bt = matrix_run.getattr("backtest").ok().filter(|v| !v.is_none());
            (sig, opt, bt)
        };

        let mat_sig: Option<RawMatrix> = match &sig_obj_opt {
            Some(s) if !s.is_none() => Some(extract_matrix_with_axes(py, s)?),
            _ => None,
        };

        let mut mat_opt: Option<RawMatrix> = None;
        let mut mat_status_by_date: HashMap<String, String> = HashMap::new();
        if let Some(ref o) = opt_obj_opt
            && !o.is_none()
        {
            mat_opt = Some(extract_matrix_with_axes(py, o)?);
            if let Ok(py_opt) = o.extract::<PyRef<'_, PyOptResult>>() {
                for (d, st) in py_opt
                    .inner
                    .diagnostics
                    .dates
                    .iter()
                    .zip(py_opt.inner.diagnostics.solver_status.iter())
                {
                    mat_status_by_date.insert(d.clone(), st.clone());
                }
            } else if let Ok(diag) = o.getattr("diagnostics")
                && let (Some(ds), Some(sts)) = (
                    py_mapping_get(&diag, "dates")?,
                    py_mapping_get(&diag, "solver_status")?,
                )
            {
                let d_vec: Vec<String> = ds
                    .try_iter()?
                    .map(|x| x.and_then(|v| v.str().map(|s| s.to_string())))
                    .collect::<PyResult<Vec<_>>>()?;
                let s_vec: Vec<String> = sts
                    .try_iter()?
                    .map(|x| x.and_then(|v| v.str().map(|s| s.to_string())))
                    .collect::<PyResult<Vec<_>>>()?;
                for (d, st) in d_vec.into_iter().zip(s_vec.into_iter()) {
                    mat_status_by_date.insert(d, st);
                }
            }
        }

        let mut mat_ret_by_date: HashMap<String, f64> = HashMap::new();
        if let Some(ref bt) = bt_obj_opt
            && !bt.is_none()
            && let (Some(ds), Some(rs)) =
                (py_mapping_get(bt, "dates")?, py_mapping_get(bt, "returns")?)
        {
            let d_vec: Vec<String> = ds
                .try_iter()?
                .map(|x| x.and_then(|v| v.str().map(|s| s.to_string())))
                .collect::<PyResult<Vec<_>>>()?;
            let r_vec: Vec<f64> = rs
                .try_iter()?
                .map(|x| x.and_then(|v| v.extract::<f64>()))
                .collect::<PyResult<Vec<_>>>()?;
            for (d, r) in d_vec.into_iter().zip(r_vec.into_iter()) {
                mat_ret_by_date.insert(d, r);
            }
        }

        let n_syms = self.symbols.len();
        let sig_d_idx: HashMap<&str, usize> = mat_sig
            .as_ref()
            .map(|m| {
                m.dates
                    .iter()
                    .enumerate()
                    .map(|(i, d)| (d.as_str(), i))
                    .collect()
            })
            .unwrap_or_default();
        let sig_s_idx: HashMap<&str, usize> = mat_sig
            .as_ref()
            .map(|m| {
                m.symbols
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.as_str(), i))
                    .collect()
            })
            .unwrap_or_default();

        let opt_d_idx: HashMap<&str, usize> = mat_opt
            .as_ref()
            .map(|m| {
                m.dates
                    .iter()
                    .enumerate()
                    .map(|(i, d)| (d.as_str(), i))
                    .collect()
            })
            .unwrap_or_default();
        let opt_s_idx: HashMap<&str, usize> = mat_opt
            .as_ref()
            .map(|m| {
                m.symbols
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.as_str(), i))
                    .collect()
            })
            .unwrap_or_default();

        let mut signal_max_abs_diff = 0.0_f64;
        let mut weight_max_abs_diff = 0.0_f64;
        let mut status_matches: usize = 0;
        let mut status_total: usize = 0;
        let mut ret_diffs: Vec<f64> = Vec::with_capacity(self.dates.len());
        let mut pp_cum = 1.0_f64;
        let mut mat_cum = 1.0_f64;
        let mut has_mat_ret = false;
        let mut n_days: usize = 0;
        let per_day = PyList::empty(py);

        for (t, d) in self.dates.iter().enumerate() {
            let row_off = t * n_syms;
            let pp_st = self
                .solver_statuses
                .get(t)
                .map(String::as_str)
                .unwrap_or("");
            let is_skipped_hold_signal =
                matches!(pp_st, "hold_off_cadence" | "hard_exit_off_cadence")
                    && self
                        .signals
                        .get(row_off..row_off + n_syms)
                        .is_some_and(|row| row.iter().all(|v| v.is_nan()));
            let mut day_sig_diff = 0.0_f64;
            let mut aligned_any = false;

            if let Some(ref ms) = mat_sig
                && let Some(&mr) = sig_d_idx.get(d.as_str())
            {
                aligned_any = true;
                if !is_skipped_hold_signal {
                    let m_ncols = ms.symbols.len();
                    let m_off = mr * m_ncols;
                    for (j, sym) in self.symbols.iter().enumerate() {
                        if let Some(&mc) = sig_s_idx.get(sym.as_str()) {
                            let a = self.signals.get(row_off + j).copied().unwrap_or(f64::NAN);
                            let b = ms.values.get(m_off + mc).copied().unwrap_or(f64::NAN);
                            if a.is_nan() && b.is_nan() {
                                continue;
                            }
                            if a.is_nan() != b.is_nan() {
                                day_sig_diff = f64::INFINITY;
                                signal_max_abs_diff = f64::INFINITY;
                            } else {
                                let diff = (a - b).abs();
                                if diff > day_sig_diff {
                                    day_sig_diff = diff;
                                }
                                if diff > signal_max_abs_diff {
                                    signal_max_abs_diff = diff;
                                }
                            }
                        }
                    }
                }
            }

            let mat_st_opt = mat_status_by_date.get(d.as_str()).map(String::as_str);
            let is_agreed_hold_day =
                matches!(pp_st, "hold_off_cadence" | "no_eligible") && mat_st_opt == Some(pp_st);

            let mut day_w_diff = 0.0_f64;
            if let Some(ref mo) = mat_opt
                && let Some(&mr) = opt_d_idx.get(d.as_str())
            {
                aligned_any = true;
                if !is_agreed_hold_day {
                    let m_ncols = mo.symbols.len();
                    let m_off = mr * m_ncols;
                    for (j, sym) in self.symbols.iter().enumerate() {
                        if let Some(&mc) = opt_s_idx.get(sym.as_str()) {
                            let a = self.target_weights.get(row_off + j).copied().unwrap_or(0.0);
                            let b = mo.values.get(m_off + mc).copied().unwrap_or(0.0);
                            let a_eff = if a.is_finite() { a } else { 0.0 };
                            let b_eff = if b.is_finite() { b } else { 0.0 };
                            let diff = (a_eff - b_eff).abs();
                            if diff > day_w_diff {
                                day_w_diff = diff;
                            }
                            if diff > weight_max_abs_diff {
                                weight_max_abs_diff = diff;
                            }
                        }
                    }
                }
            }

            let st_match = match mat_st_opt {
                Some(mst) => {
                    aligned_any = true;
                    status_total += 1;
                    let ok = pp_st == mst;
                    if ok {
                        status_matches += 1;
                    }
                    ok
                }
                None => true,
            };

            let pp_r = self.daily_returns.get(t).copied().unwrap_or(0.0);
            let mat_r_opt = mat_ret_by_date.get(d.as_str()).copied();
            if mat_r_opt.is_some() {
                aligned_any = true;
            }
            if !aligned_any && mat_sig.is_some() {
                continue;
            }
            n_days += 1;
            if pp_r.is_finite() {
                pp_cum *= 1.0 + pp_r;
            }
            let (r_diff_opt, mat_cum_opt) = match mat_r_opt {
                Some(mr) if mr.is_finite() => {
                    has_mat_ret = true;
                    mat_cum *= 1.0 + mr;
                    let rd = pp_r - mr;
                    if rd.is_finite() {
                        ret_diffs.push(rd);
                    }
                    (Some(rd), Some(mat_cum))
                }
                _ => (None, None),
            };

            let row_d = PyDict::new(py);
            row_d.set_item("trade_date", d.as_str())?;
            row_d.set_item("signal_max_abs_diff", day_sig_diff)?;
            row_d.set_item("weight_max_abs_diff", day_w_diff)?;
            row_d.set_item("pp_solver_status", pp_st)?;
            row_d.set_item("matrix_solver_status", mat_st_opt)?;
            row_d.set_item("solver_status_match", st_match)?;
            row_d.set_item("pp_return", pp_r)?;
            row_d.set_item("matrix_return", mat_r_opt)?;
            row_d.set_item("return_diff", r_diff_opt)?;
            row_d.set_item("pp_nav_norm", pp_cum)?;
            row_d.set_item("matrix_nav_norm", mat_cum_opt)?;
            per_day.append(row_d)?;
        }

        let solver_status_match_rate = if status_total > 0 {
            (status_matches as f64) / (status_total as f64)
        } else {
            1.0
        };

        let nav_tracking_error = if ret_diffs.len() > 1 {
            let nf = ret_diffs.len() as f64;
            let mean = ret_diffs.iter().sum::<f64>() / nf;
            let var = ret_diffs.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (nf - 1.0);
            var.max(0.0).sqrt() * 252.0_f64.sqrt()
        } else {
            0.0
        };

        let final_nav_diff = if has_mat_ret {
            (pp_cum - mat_cum).abs()
        } else {
            0.0
        };

        let passed = n_days > 0
            && signal_max_abs_diff.is_finite()
            && signal_max_abs_diff <= signal_tol
            && weight_max_abs_diff.is_finite()
            && weight_max_abs_diff <= weight_tol
            && solver_status_match_rate >= 0.99
            && nav_tracking_error.is_finite()
            && nav_tracking_error <= tracking_error_tol
            && final_nav_diff.is_finite()
            && final_nav_diff <= tracking_error_tol;

        let out = PyDict::new(py);
        out.set_item("signal_max_abs_diff", signal_max_abs_diff)?;
        out.set_item("weight_max_abs_diff", weight_max_abs_diff)?;
        out.set_item("solver_status_match_rate", solver_status_match_rate)?;
        out.set_item("nav_tracking_error", nav_tracking_error)?;
        out.set_item("final_nav_diff", final_nav_diff)?;
        out.set_item("n_days", n_days)?;
        out.set_item("per_day", per_day)?;
        out.set_item("passed", passed)?;
        Ok(out.into_any().unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "PseudoProdResult(matching={:?}, n_days={}, symbols={}, final_nav={:.2}, total_return={:+.4}, sharpe={:.3}, avg_cash_ratio={:.4})",
            self.matching,
            self.summary_data.n_days,
            self.symbols.len(),
            self.summary_data.final_nav,
            self.summary_data.total_return,
            self.summary_data.sharpe,
            self.summary_data.avg_cash_ratio,
        )
    }
}

fn parse_lot_rounding_local(policy: &str) -> PyResult<alfars_executor::LotRoundingPolicy> {
    match policy {
        "floor" => Ok(alfars_executor::LotRoundingPolicy::Floor),
        "nearest" => Ok(alfars_executor::LotRoundingPolicy::Nearest),
        "greedy_topup" => Ok(alfars_executor::LotRoundingPolicy::GreedyTopup),
        other => Err(PyValueError::new_err(format!(
            "unknown lot_rounding {other:?} (expected 'floor', 'nearest', or 'greedy_topup')"
        ))),
    }
}

fn effective_pseudo_rate(
    base_rate: f64,
    trade_notional: f64,
    adv: Option<f64>,
    model: alfars_executor::NavSlippageModel,
) -> f64 {
    match model {
        alfars_executor::NavSlippageModel::Flat => base_rate,
        alfars_executor::NavSlippageModel::SqrtImpact {
            impact_bps,
            adv_floor,
        } => {
            if trade_notional <= 0.0 || impact_bps <= 0.0 {
                return base_rate;
            }
            let denom = adv
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(adv_floor)
                .max(adv_floor.max(1e-12));
            let part = (trade_notional / denom).clamp(0.0, 1.0);
            base_rate + impact_bps * 1e-4 * part.sqrt()
        }
    }
}

/// Buy-before-sell continuous settlement (when `sell_before_buy == false`),
/// funding buys strictly from pre-existing cash before sells settle.
#[allow(clippy::too_many_arguments)]
fn settle_continuous_buy_then_sell(
    old_vals: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    buy_rate: f64,
    sell_rate: f64,
    adv_row: Option<&[f64]>,
    slippage_model: alfars_executor::NavSlippageModel,
) -> (Vec<f64>, f64, f64) {
    let n = old_vals.len();
    let mut buy_vals = vec![0.0_f64; n];
    let mut buy_rates = vec![buy_rate; n];
    let mut need_cash = 0.0_f64;

    // Phase 1: Buys consume ONLY pre-existing cash.
    for i in 0..n {
        let old_v = old_vals.get(i).copied().unwrap_or(0.0);
        let tgt = target_vals.get(i).copied().unwrap_or(0.0).max(0.0);
        let cb = can_buy.get(i).copied().unwrap_or(false);
        if cb && tgt > old_v {
            let bv = tgt - old_v;
            let adv_i = adv_row.and_then(|r| r.get(i).copied());
            let r_b = effective_pseudo_rate(buy_rate, bv, adv_i, slippage_model);
            if let Some(slot) = buy_vals.get_mut(i) {
                *slot = bv;
            }
            if let Some(slot) = buy_rates.get_mut(i) {
                *slot = r_b;
            }
            need_cash += bv * (1.0 + r_b);
        }
    }
    if need_cash > cash && need_cash > 1e-12 {
        let scale = (cash / need_cash).max(0.0);
        for (i, (bv, br)) in buy_vals.iter_mut().zip(buy_rates.iter_mut()).enumerate() {
            if *bv > 0.0 {
                *bv *= scale;
                let adv_i = adv_row.and_then(|r| r.get(i).copied());
                *br = effective_pseudo_rate(buy_rate, *bv, adv_i, slippage_model);
            }
        }
        let need2: f64 = buy_vals
            .iter()
            .zip(buy_rates.iter())
            .map(|(&bv, &br)| bv * (1.0 + br))
            .sum();
        if need2 > cash && need2 > 1e-12 {
            let s2 = (cash / need2).max(0.0);
            for bv in &mut buy_vals {
                *bv *= s2;
            }
        }
    }

    let mut buy_val_sum = 0.0_f64;
    let mut buy_fee_sum = 0.0_f64;
    for (&bv, &br) in buy_vals.iter().zip(buy_rates.iter()) {
        buy_val_sum += bv;
        buy_fee_sum += bv * br;
    }
    let cash_after_buys = (cash - buy_val_sum - buy_fee_sum).max(0.0);

    // Phase 2: Sells settle into cash after buys complete.
    let mut sell_val_sum = 0.0_f64;
    let mut sell_fee_sum = 0.0_f64;
    let mut new_vals = vec![0.0_f64; n];
    for (i, nv_dst) in new_vals.iter_mut().enumerate() {
        let old_v = old_vals.get(i).copied().unwrap_or(0.0);
        let tgt = target_vals.get(i).copied().unwrap_or(0.0).max(0.0);
        let cs = can_sell.get(i).copied().unwrap_or(false);
        let bv = buy_vals.get(i).copied().unwrap_or(0.0);
        let sv = if cs && tgt < old_v { old_v - tgt } else { 0.0 };
        if sv > 0.0 {
            let adv_i = adv_row.and_then(|r| r.get(i).copied());
            let r_s = effective_pseudo_rate(sell_rate, sv, adv_i, slippage_model);
            sell_val_sum += sv;
            sell_fee_sum += sv * r_s;
        }
        *nv_dst = (old_v - sv + bv).max(0.0);
    }

    let mut new_cash = cash_after_buys + (sell_val_sum - sell_fee_sum);
    if new_cash.abs() < 1e-10 {
        new_cash = 0.0;
    }
    (new_vals, new_cash, sell_val_sum + buy_val_sum)
}

fn map_intraday_err(err: alfars_lab::LabError) -> PyErr {
    match err {
        alfars_lab::LabError::Lookahead { detail } => LookaheadError::new_err(detail),
        alfars_lab::LabError::Internal(detail) => PyValueError::new_err(detail),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn extract_single_intraday_table_source<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    ctx: &str,
) -> PyResult<alfars_data::dataspec::TableSource> {
    if obj.is_none() {
        return Err(PyValueError::new_err(format!(
            "{ctx}: matching_source cannot be None"
        )));
    }
    if let Ok(ts) = obj.extract::<PyRef<'_, super::dataspec::PyTableSource>>() {
        return Ok(ts.inner.clone());
    }
    let (src_ref, _) = super::dataspec::extract_source_ref(py, obj).map_err(|err| {
        if err.is_instance_of::<PyTypeError>(py) {
            PyValueError::new_err(format!(
                "{ctx}: unsupported matching_source type {} (expected TableSource, path, or DataFrame): {err}",
                py_type_name(obj)
            ))
        } else {
            err
        }
    })?;
    Ok(alfars_data::dataspec::TableSource::new(src_ref))
}

fn extract_intraday_matching_sources<'py>(
    py: Python<'py>,
    mode: alfars_lab::pseudo_prod_intraday::IntradayMatchMode,
    matching_source: Option<&Bound<'py, PyAny>>,
) -> PyResult<(
    alfars_data::dataspec::TableSource,
    Option<alfars_data::dataspec::TableSource>,
)> {
    let Some(ms) = matching_source.filter(|m| !m.is_none()) else {
        return Err(PyValueError::new_err(
            "matching='snapshot'/'lob' requires a matching_source TableSource with L1/L2 depth or MBO order columns",
        ));
    };

    match mode {
        alfars_lab::pseudo_prod_intraday::IntradayMatchMode::Snapshot => {
            if is_mapping(ms) {
                return Err(PyValueError::new_err(
                    "matching='snapshot' expects a single TableSource, path, or DataFrame (not a mapping)",
                ));
            }
            let primary = extract_single_intraday_table_source(py, ms, "matching_source")?;
            Ok((primary, None))
        }
        alfars_lab::pseudo_prod_intraday::IntradayMatchMode::Lob => {
            if is_mapping(ms) {
                let entries = mapping_entries(ms, "matching_source")?;
                let mut orders_obj: Option<Bound<'py, PyAny>> = None;
                let mut trades_obj: Option<Bound<'py, PyAny>> = None;
                for (k, v) in entries {
                    match k.as_str() {
                        "orders" | "order" => {
                            if orders_obj.is_some() {
                                return Err(PyValueError::new_err(
                                    "matching='lob' dict matching_source specifies both 'orders' and 'order'",
                                ));
                            }
                            orders_obj = Some(v);
                        }
                        "trades" | "trade" => {
                            if trades_obj.is_some() {
                                return Err(PyValueError::new_err(
                                    "matching='lob' dict matching_source specifies both 'trades' and 'trade'",
                                ));
                            }
                            trades_obj = Some(v);
                        }
                        other => {
                            return Err(PyValueError::new_err(format!(
                                "matching='lob' dict matching_source contains unsupported key {other:?} (expected 'orders' and optional 'trades')"
                            )));
                        }
                    }
                }
                let orders_val = orders_obj.filter(|v| !v.is_none()).ok_or_else(|| {
                    PyValueError::new_err(
                        "matching='lob' dict matching_source requires a non-None 'orders' entry",
                    )
                })?;
                let primary = extract_single_intraday_table_source(
                    py,
                    &orders_val,
                    "matching_source['orders']",
                )?;
                let trades = match trades_obj.filter(|v| !v.is_none()) {
                    Some(t_val) => Some(extract_single_intraday_table_source(
                        py,
                        &t_val,
                        "matching_source['trades']",
                    )?),
                    None => None,
                };
                return Ok((primary, trades));
            }
            if ms.is_instance_of::<PyTuple>() || ms.is_instance_of::<PyList>() {
                let items: Vec<Bound<'py, PyAny>> = ms.try_iter()?.collect::<PyResult<Vec<_>>>()?;
                if items.len() != 2 {
                    return Err(PyValueError::new_err(format!(
                        "matching='lob' tuple/list matching_source must have length 2: (orders_source, trades_source) (got length {})",
                        items.len()
                    )));
                }
                let orders_val = items.first().ok_or_else(|| {
                    PyValueError::new_err("matching='lob' tuple/list missing orders_source")
                })?;
                let trades_val = items.get(1).ok_or_else(|| {
                    PyValueError::new_err("matching='lob' tuple/list missing trades_source")
                })?;
                let primary = extract_single_intraday_table_source(
                    py,
                    orders_val,
                    "matching_source[0] (orders)",
                )?;
                let trades = if trades_val.is_none() {
                    None
                } else {
                    Some(extract_single_intraday_table_source(
                        py,
                        trades_val,
                        "matching_source[1] (trades)",
                    )?)
                };
                return Ok((primary, trades));
            }
            let primary = extract_single_intraday_table_source(py, ms, "matching_source")?;
            Ok((primary, None))
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PpFeeSplit {
    buy_comm: f64,
    sell_comm: f64,
    buy_extra: f64,
    sell_extra: f64,
    min_commission: f64,
    slippage_model: alfars_executor::NavSlippageModel,
}

impl PpFeeSplit {
    fn impact_rate(&self, notional: f64, adv: Option<f64>) -> f64 {
        match self.slippage_model {
            alfars_executor::NavSlippageModel::Flat => 0.0,
            alfars_executor::NavSlippageModel::SqrtImpact {
                impact_bps,
                adv_floor,
            } => {
                if !notional.is_finite() || notional <= 0.0 || impact_bps <= 0.0 {
                    return 0.0;
                }
                let denom = adv
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(adv_floor)
                    .max(adv_floor.max(1e-12));
                let part = (notional / denom).clamp(0.0, 1.0);
                impact_bps * 1e-4 * part.sqrt()
            }
        }
    }

    fn fill_cost(&self, notional: f64, is_buy: bool, adv: Option<f64>) -> f64 {
        let impact = self.impact_rate(notional, adv);
        if is_buy {
            alfars_executor::compute_fill_cost(
                notional,
                true,
                self.buy_comm,
                self.buy_extra + impact,
                self.min_commission,
            )
        } else {
            alfars_executor::compute_fill_cost(
                notional,
                false,
                self.sell_comm,
                self.sell_extra + impact,
                self.min_commission,
            )
        }
    }
}

/// Signed continuous rebalance for `run_pseudo_prod` (`AF-114`, `AF-119`, `AF-134`),
/// matching `alfars-executor/src/nav_account.rs::settle_signed_continuous_rebalance`.
#[allow(clippy::too_many_arguments)]
fn settle_signed_continuous_pp(
    shares: &mut [f64],
    unit_px: &[f64],
    old_vals: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    fee_split: PpFeeSplit,
    adv_row: Option<&[f64]>,
) -> (f64, f64) {
    let mut new_cash = cash;
    let mut total_traded = 0.0;
    for (i, (((((sh, &upx), &old_v), &tgt_raw), &cb), &cs)) in shares
        .iter_mut()
        .zip(unit_px.iter())
        .zip(old_vals.iter())
        .zip(target_vals.iter())
        .zip(can_buy.iter())
        .zip(can_sell.iter())
        .enumerate()
    {
        if !upx.is_finite() || upx <= 0.0 {
            continue;
        }
        let mut tgt = tgt_raw;
        if !cb {
            tgt = tgt.min(old_v);
        }
        if !cs {
            tgt = tgt.max(old_v);
        }
        let delta_val = tgt - old_v;
        if delta_val.abs() <= 1e-12 {
            continue;
        }
        let delta_shares = if tgt.abs() <= 1e-12 {
            -*sh
        } else {
            delta_val / upx
        };
        if delta_shares.abs() <= 1e-12 {
            continue;
        }
        let exec_delta_val = delta_shares * upx;
        let notional = exec_delta_val.abs();
        let is_buy = delta_shares > 0.0;
        let adv_i = adv_row.and_then(|r| r.get(i).copied());
        let fee = fee_split.fill_cost(notional, is_buy, adv_i);
        *sh += delta_shares;
        if sh.abs() < 1e-12 {
            *sh = 0.0;
        }
        new_cash -= exec_delta_val + fee;
        total_traded += notional;
    }
    if new_cash.abs() < 1e-10 {
        new_cash = 0.0;
    }
    (new_cash, total_traded)
}

/// Signed integer-lot rebalance for `run_pseudo_prod` (`AF-114`, `AF-119`, `AF-134`),
/// matching `alfars-executor/src/nav_account.rs::settle_signed_lot_rebalance_step`.
#[allow(clippy::too_many_arguments)]
fn settle_signed_lot_pp(
    shares: &mut [f64],
    unit_px: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    fee_split: PpFeeSplit,
    lot_size: usize,
    adv_row: Option<&[f64]>,
    lot_rounding: alfars_executor::LotRoundingPolicy,
) -> (f64, f64) {
    let lot = lot_size.max(1) as f64;
    let mut new_cash = cash;
    let mut total_traded = 0.0;
    for (i, ((((sh, &upx), &tgt_val), &cb), &cs)) in shares
        .iter_mut()
        .zip(unit_px.iter())
        .zip(target_vals.iter())
        .zip(can_buy.iter())
        .zip(can_sell.iter())
        .enumerate()
    {
        if !upx.is_finite() || upx <= 0.0 {
            continue;
        }
        let old_s = *sh;
        let desired_shares = if tgt_val.abs() <= 1e-12 {
            0.0
        } else {
            let raw_lots = tgt_val / (upx * lot);
            let rounded_lots = match lot_rounding {
                alfars_executor::LotRoundingPolicy::Floor
                | alfars_executor::LotRoundingPolicy::GreedyTopup => raw_lots.trunc(),
                alfars_executor::LotRoundingPolicy::Nearest => raw_lots.round(),
            };
            rounded_lots * lot
        };
        let mut delta_shares = desired_shares - old_s;
        if !cb && delta_shares > 0.0 {
            delta_shares = 0.0;
        }
        if !cs && delta_shares < 0.0 {
            delta_shares = 0.0;
        }
        if delta_shares.abs() <= 1e-12 {
            continue;
        }
        let exec_delta_val = delta_shares * upx;
        let notional = exec_delta_val.abs();
        let is_buy = delta_shares > 0.0;
        let adv_i = adv_row.and_then(|r| r.get(i).copied());
        let fee = fee_split.fill_cost(notional, is_buy, adv_i);
        *sh = old_s + delta_shares;
        if sh.abs() < 1e-12 {
            *sh = 0.0;
        }
        new_cash -= exec_delta_val + fee;
        total_traded += notional;
    }
    if new_cash.abs() < 1e-10 {
        new_cash = 0.0;
    }
    (new_cash, total_traded)
}

/// Long-only continuous settlement with brokerage-only minimum commission (`AF-134`).
#[allow(clippy::too_many_arguments)]
fn settle_long_only_continuous_with_min_comm(
    shares: &mut [f64],
    unit_px: &[f64],
    old_vals: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    fee_split: PpFeeSplit,
    adv_row: Option<&[f64]>,
    sell_before_buy: bool,
) -> (f64, f64) {
    let n = shares.len();
    let mut new_cash = cash;
    let mut total_traded = 0.0;
    let mut new_vals = old_vals.to_vec();

    let run_sells = |nv: &mut [f64], cur_cash: &mut f64, traded: &mut f64| {
        for (i, (((nv_slot, &old_raw), &tgt_raw), &cs)) in nv
            .iter_mut()
            .zip(old_vals.iter())
            .zip(target_vals.iter())
            .zip(can_sell.iter())
            .enumerate()
        {
            let old_v = old_raw.max(0.0);
            let tgt = tgt_raw.max(0.0);
            if cs && tgt < old_v {
                let sv = old_v - tgt;
                let adv_i = adv_row.and_then(|r| r.get(i).copied());
                let fee = fee_split.fill_cost(sv, false, adv_i);
                *cur_cash += sv - fee;
                *traded += sv;
                *nv_slot = tgt;
            }
        }
    };

    let run_buys = |nv: &mut [f64], cur_cash: &mut f64, traded: &mut f64| {
        let mut buy_vals = vec![0.0_f64; n];
        let mut need_cash = 0.0_f64;
        let mut n_active_buys = 0usize;
        for (i, (((bv_slot, &old_raw), &tgt_raw), &cb)) in buy_vals
            .iter_mut()
            .zip(old_vals.iter())
            .zip(target_vals.iter())
            .zip(can_buy.iter())
            .enumerate()
        {
            let old_v = old_raw.max(0.0);
            let tgt = tgt_raw.max(0.0);
            if cb && tgt > old_v {
                let bv = tgt - old_v;
                let adv_i = adv_row.and_then(|r| r.get(i).copied());
                let fee = fee_split.fill_cost(bv, true, adv_i);
                *bv_slot = bv;
                need_cash += bv + fee;
                n_active_buys += 1;
            }
        }
        let avail = cur_cash.max(0.0);
        if need_cash > avail && need_cash > 1e-12 && n_active_buys > 0 {
            // Iteratively shrink buy notionals so total outlay + min_commission fits in avail.
            for _ in 0..6 {
                let total_out: f64 = buy_vals
                    .iter()
                    .enumerate()
                    .filter(|&(_, &bv)| bv > 1e-12)
                    .map(|(i, &bv)| {
                        let adv_i = adv_row.and_then(|r| r.get(i).copied());
                        bv + fee_split.fill_cost(bv, true, adv_i)
                    })
                    .sum();
                if total_out <= avail + 1e-9 || total_out <= 1e-12 {
                    break;
                }
                let scale = (avail / total_out).clamp(0.0, 1.0) * 0.999999;
                for bv in &mut buy_vals {
                    *bv *= scale;
                }
            }
        }
        for (i, (&bv, nv_slot)) in buy_vals.iter().zip(nv.iter_mut()).enumerate() {
            if bv > 1e-12 {
                let adv_i = adv_row.and_then(|r| r.get(i).copied());
                let fee = fee_split.fill_cost(bv, true, adv_i);
                if bv + fee <= *cur_cash + 1e-6 {
                    *cur_cash = (*cur_cash - bv - fee).max(0.0);
                    *traded += bv;
                    *nv_slot += bv;
                }
            }
        }
    };

    if sell_before_buy {
        run_sells(&mut new_vals, &mut new_cash, &mut total_traded);
        run_buys(&mut new_vals, &mut new_cash, &mut total_traded);
    } else {
        run_buys(&mut new_vals, &mut new_cash, &mut total_traded);
        run_sells(&mut new_vals, &mut new_cash, &mut total_traded);
    }

    for ((sh, &upx), &nv) in shares.iter_mut().zip(unit_px.iter()).zip(new_vals.iter()) {
        if upx.is_finite() && upx > 0.0 {
            *sh = (nv / upx).max(0.0);
            if *sh < 1e-12 {
                *sh = 0.0;
            }
        }
    }
    if new_cash.abs() < 1e-10 {
        new_cash = 0.0;
    }
    (new_cash, total_traded)
}

fn max_lots_for_cap_pp(cur_shares: f64, px: f64, lot: f64, cap: Option<f64>) -> Option<f64> {
    let cap_val = cap?;
    if cap_val.is_infinite() && cap_val.is_sign_positive() {
        return None;
    }
    if !cap_val.is_finite() {
        return Some(0.0);
    }
    let headroom = cap_val + 1e-9 - cur_shares * px;
    if headroom <= 0.0 {
        return Some(0.0);
    }
    let mut max_lots = (headroom / (px * lot)).floor();
    if max_lots >= 1.0 && (cur_shares + max_lots * lot) * px > cap_val + 1e-9 {
        max_lots -= 1.0;
    }
    Some(max_lots.max(0.0))
}

/// Long-only integer-lot settlement with brokerage-only minimum commission (`AF-134`, `AF-152`),
/// matching `alfars-executor/src/nav_account.rs::settle_lot_rebalance_step_with_fees` across
/// `Floor`, `Nearest`, and `GreedyTopup` (Phase 1 sells + Phase 2 scaled buys + Phase 3
/// greedy 1-lot top-up).
#[allow(clippy::too_many_arguments)]
fn settle_long_only_lot_with_min_comm(
    shares: &mut [f64],
    unit_px: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    fee_split: PpFeeSplit,
    lot_size: usize,
    adv_row: Option<&[f64]>,
    lot_rounding: alfars_executor::LotRoundingPolicy,
    max_vals: Option<&[f64]>,
    sell_before_buy: bool,
) -> (f64, f64) {
    let n = shares
        .len()
        .min(unit_px.len())
        .min(target_vals.len())
        .min(can_buy.len())
        .min(can_sell.len());
    let lot = lot_size.max(1) as f64;
    let mut new_cash = cash;
    let mut total_traded = 0.0;

    let mut initial_pos_val = 0.0;
    for (&s_i, &px) in shares.iter().zip(unit_px.iter()).take(n) {
        if px.is_finite() && px > 0.0 && s_i > 1e-12 {
            initial_pos_val += s_i * px;
        }
    }
    let total_eq = (cash + initial_pos_val).max(1e-12);

    let track_phase1_sells = !matches!(lot_rounding, alfars_executor::LotRoundingPolicy::Floor);
    let mut sold_in_phase1 = if track_phase1_sells {
        vec![false; n]
    } else {
        Vec::new()
    };
    let mut bought_in_phase = if !sell_before_buy {
        vec![false; n]
    } else {
        Vec::new()
    };

    let run_sells = |sh: &mut [f64],
                     cur_cash: &mut f64,
                     traded: &mut f64,
                     sold_flags: &mut [bool],
                     skip_bought: &[bool]| {
        for (i, (((s_slot, &px), &tgt_raw), &sell_ok)) in sh
            .iter_mut()
            .zip(unit_px.iter())
            .zip(target_vals.iter())
            .zip(can_sell.iter())
            .enumerate()
            .take(n)
        {
            if skip_bought.get(i).copied().unwrap_or(false)
                || !sell_ok
                || !px.is_finite()
                || px <= 0.0
                || *s_slot <= 1e-12
            {
                continue;
            }
            let cur_val = *s_slot * px;
            let tgt_val = tgt_raw.max(0.0);
            if tgt_val >= cur_val {
                continue;
            }
            let desired_sell_shares = (cur_val - tgt_val) / px;
            let sell_shares = if tgt_val <= 1e-12 {
                // Full liquidation clears any odd-lot residual cleanly.
                *s_slot
            } else {
                ((desired_sell_shares / lot).round() * lot).min(*s_slot)
            };
            if sell_shares <= 1e-12 {
                continue;
            }
            let sv = sell_shares * px;
            let adv_i = adv_row.and_then(|r| r.get(i).copied());
            let fee = fee_split.fill_cost(sv, false, adv_i);
            *s_slot = (*s_slot - sell_shares).max(0.0);
            if *s_slot < 1e-12 {
                *s_slot = 0.0;
            }
            if let Some(sold_slot) = sold_flags.get_mut(i) {
                *sold_slot = true;
            }
            *cur_cash += sv - fee;
            *traded += sv;
        }
    };

    let run_buys = |sh: &mut [f64], cur_cash: &mut f64, traded: &mut f64, sold_flags: &[bool]| {
        // Phase 2: Buys in integer lots respecting proportional cash scaling & min_commission.
        let mut buy_intents: Vec<(usize, f64)> = Vec::new();
        let mut gross_need = 0.0;
        for (i, (((&s_i, &px), &tgt_raw), &buy_ok)) in sh
            .iter()
            .zip(unit_px.iter())
            .zip(target_vals.iter())
            .zip(can_buy.iter())
            .enumerate()
            .take(n)
        {
            if !buy_ok || !px.is_finite() || px <= 0.0 {
                continue;
            }
            if track_phase1_sells && sold_flags.get(i).copied().unwrap_or(false) {
                continue;
            }
            let cur_val = s_i * px;
            let tgt_val = tgt_raw.max(0.0);
            if tgt_val <= cur_val {
                continue;
            }
            let want_val = tgt_val - cur_val;
            let adv_i = adv_row.and_then(|r| r.get(i).copied());
            let want_fee = fee_split.fill_cost(want_val, true, adv_i);
            gross_need += want_val + want_fee;
            buy_intents.push((i, want_val));
        }
        let scale = if gross_need > *cur_cash && gross_need > 1e-12 {
            (*cur_cash / gross_need).max(0.0)
        } else {
            1.0
        };

        let track_buys = matches!(
            lot_rounding,
            alfars_executor::LotRoundingPolicy::GreedyTopup
        );
        let mut bought_val = if track_buys { vec![0.0; n] } else { Vec::new() };
        let mut bought_fee = if track_buys { vec![0.0; n] } else { Vec::new() };
        let buy_base_rate = fee_split.buy_comm + fee_split.buy_extra;

        for (i, want_val) in buy_intents {
            let Some(&px) = unit_px.get(i) else {
                continue;
            };
            let Some(s_slot) = sh.get_mut(i) else {
                continue;
            };
            let scaled_val = want_val * scale;
            let adv_i = adv_row.and_then(|r| r.get(i).copied());
            let r_b = buy_base_rate + fee_split.impact_rate(scaled_val, adv_i);

            let mut target_lots = match lot_rounding {
                alfars_executor::LotRoundingPolicy::Floor
                | alfars_executor::LotRoundingPolicy::GreedyTopup => {
                    (scaled_val / (px * lot)).floor()
                }
                alfars_executor::LotRoundingPolicy::Nearest => (scaled_val / (px * lot)).round(),
            };
            if let Some(caps) = max_vals
                && let Some(cap_lots) = max_lots_for_cap_pp(*s_slot, px, lot, caps.get(i).copied())
            {
                target_lots = target_lots.min(cap_lots);
            }

            let max_lots_by_cash = (*cur_cash / (px * lot * (1.0 + r_b))).floor();
            let mut lots = target_lots.min(max_lots_by_cash).max(0.0);
            if lots < 1.0 {
                continue;
            }

            while lots >= 1.0 {
                let buy_shares = lots * lot;
                let bv = buy_shares * px;
                let fee = fee_split.fill_cost(bv, true, adv_i);
                if bv + fee <= *cur_cash {
                    *s_slot += buy_shares;
                    *cur_cash -= bv + fee;
                    *traded += bv;
                    if track_buys {
                        if let Some(slot) = bought_val.get_mut(i) {
                            *slot = bv;
                        }
                        if let Some(slot) = bought_fee.get_mut(i) {
                            *slot = fee;
                        }
                    }
                    break;
                }
                lots -= 1.0;
            }
        }

        // Phase 3 (GreedyTopup): allocate 1-lot increments to buyable assets ordered by
        // descending positive weight deficit (tie-break: ascending asset index), strictly
        // enforcing per-asset ceiling and post-fee cash conservation.
        if matches!(
            lot_rounding,
            alfars_executor::LotRoundingPolicy::GreedyTopup
        ) && *cur_cash > 0.0
        {
            loop {
                let mut best: Option<(usize, f64, f64, f64, f64, f64)> = None;
                for (i, ((((&s_i, &px), &tgt_val), &buy_ok), (&sold, (&bv_prev, &bf_prev)))) in sh
                    .iter()
                    .zip(unit_px.iter())
                    .zip(target_vals.iter())
                    .zip(can_buy.iter())
                    .zip(
                        sold_flags
                            .iter()
                            .zip(bought_val.iter().zip(bought_fee.iter())),
                    )
                    .enumerate()
                    .take(n)
                {
                    if sold || !buy_ok {
                        continue;
                    }
                    if !px.is_finite() || px <= 0.0 {
                        continue;
                    }
                    if !tgt_val.is_finite() || tgt_val <= 0.0 {
                        continue;
                    }
                    let cur_val = s_i * px;
                    let deficit_w = tgt_val / total_eq - cur_val / total_eq;
                    if deficit_w <= 1e-12 {
                        continue;
                    }

                    let next_shares = s_i + lot;
                    if let Some(caps) = max_vals {
                        if let Some(cap) = caps.get(i).copied()
                            && (cap.is_nan() || next_shares * px > cap + 1e-9)
                        {
                            continue;
                        }
                    } else {
                        let max_shares = ((tgt_val / (px * lot)).floor() + 1.0) * lot;
                        if next_shares > max_shares + 1e-9 {
                            continue;
                        }
                    }

                    let lot_val = lot * px;
                    let adv_i = adv_row.and_then(|r| r.get(i).copied());
                    let new_bv = bv_prev + lot_val;
                    let new_fee = fee_split.fill_cost(new_bv, true, adv_i);
                    let inc_fee = (new_fee - bf_prev).max(0.0);
                    if lot_val + inc_fee > *cur_cash {
                        continue;
                    }

                    let is_better = match best {
                        None => true,
                        Some((_, best_def, _, _, _, _)) => deficit_w > best_def,
                    };
                    if is_better {
                        best = Some((i, deficit_w, lot_val, inc_fee, new_bv, new_fee));
                    }
                }

                let Some((i, _, lot_val, inc_fee, new_bv, new_fee)) = best else {
                    break;
                };
                if let Some(slot) = sh.get_mut(i) {
                    *slot += lot;
                }
                if let Some(slot) = bought_val.get_mut(i) {
                    *slot = new_bv;
                }
                if let Some(slot) = bought_fee.get_mut(i) {
                    *slot = new_fee;
                }
                *cur_cash -= lot_val + inc_fee;
                *traded += lot_val;
            }
        }
    };

    if sell_before_buy {
        run_sells(
            shares,
            &mut new_cash,
            &mut total_traded,
            &mut sold_in_phase1,
            &[],
        );
        run_buys(shares, &mut new_cash, &mut total_traded, &sold_in_phase1);
    } else {
        let pre_buy_shares = shares.to_vec();
        run_buys(shares, &mut new_cash, &mut total_traded, &sold_in_phase1);
        for (slot, (&before, &after)) in bought_in_phase
            .iter_mut()
            .zip(pre_buy_shares.iter().zip(shares.iter()))
        {
            if after > before + 1e-12 {
                *slot = true;
            }
        }
        run_sells(
            shares,
            &mut new_cash,
            &mut total_traded,
            &mut sold_in_phase1,
            &bought_in_phase,
        );
    }

    if new_cash.abs() < 1e-10 {
        new_cash = 0.0;
    }
    (new_cash, total_traded)
}

// ---------------------------------------------------------------------------
// AF-125: Bounded Session-Level Pseudo-Prod Target-Weight LRU Cache
// ---------------------------------------------------------------------------

const PSEUDO_PROD_CACHE_CAPACITY: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
struct PseudoProdCacheKey {
    lab_instance_id: u64,
    mem_table_gen: u64,
    cutoff_micros: Option<u64>,
    data_range: Option<(NaiveDate, NaiveDate)>,
    default_mask: Option<String>,
    univ_digest: String,
    signal_opt_fp: String,
    fit_win_iso: Option<(String, String)>,
    win_start_iso: String,
    win_end_iso: String,
    extra_lag: usize,
    refit_mode: String,
}

#[derive(Debug, Clone)]
struct PseudoProdTargetCacheEntry {
    symbols: Vec<String>,
    signals: Vec<f64>,
    target_weights: Vec<f64>,
    solver_statuses: Vec<String>,
    day_caps: Vec<Option<Vec<f64>>>,
}

static PSEUDO_PROD_TARGET_CACHE: OnceLock<
    Mutex<VecDeque<(PseudoProdCacheKey, Arc<PseudoProdTargetCacheEntry>)>>,
> = OnceLock::new();

fn pseudo_prod_cache_get(key: &PseudoProdCacheKey) -> Option<Arc<PseudoProdTargetCacheEntry>> {
    let lock = PSEUDO_PROD_TARGET_CACHE.get_or_init(|| Mutex::new(VecDeque::new()));
    let mut guard = lock.lock().ok()?;
    let pos = guard.iter().position(|(k, _)| k == key)?;
    let entry = guard.remove(pos)?;
    let val = Arc::clone(&entry.1);
    guard.push_back(entry);
    Some(val)
}

fn pseudo_prod_cache_put(key: PseudoProdCacheKey, val: Arc<PseudoProdTargetCacheEntry>) {
    let lock = PSEUDO_PROD_TARGET_CACHE.get_or_init(|| Mutex::new(VecDeque::new()));
    if let Ok(mut guard) = lock.lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
            guard.remove(pos);
        }
        while guard.len() >= PSEUDO_PROD_CACHE_CAPACITY {
            guard.pop_front();
        }
        guard.push_back((key, val));
    }
}

// ---------------------------------------------------------------------------
// AF-130: Dominant-Contract Routing Panel Extraction from Lab Table
// ---------------------------------------------------------------------------

fn resolve_table_string_column<'a>(
    mem_state: &'a InMemoryLabState,
    logical_name: &str,
) -> Option<&'a StringArray> {
    let table = &mem_state.table;
    if let Some(ColumnData::Str(arr)) = table.column(logical_name) {
        return Some(arr);
    }
    if let Some(ref aliases) = mem_state.env_opts.aliases {
        if let Some(target) = aliases.get(logical_name)
            && let Some(ColumnData::Str(arr)) = table.column(target)
        {
            return Some(arr);
        }
        for (phys, aliased) in aliases {
            if aliased == logical_name
                && let Some(ColumnData::Str(arr)) = table.column(phys)
            {
                return Some(arr);
            }
        }
    }
    if let Some(ref rename) = mem_state.env_opts.rename {
        for (phys, renamed) in rename {
            if renamed == logical_name
                && let Some(ColumnData::Str(arr)) = table.column(phys)
            {
                return Some(arr);
            }
        }
    }
    None
}

fn resolve_table_symbol_column<'a>(mem_state: &'a InMemoryLabState) -> Option<&'a StringArray> {
    if let Some(ref sym_col) = mem_state.physical_symbol_col
        && let Some(arr) = resolve_table_string_column(mem_state, sym_col)
    {
        return Some(arr);
    }
    for candidate in ["symbol", "ts_code", "code", "instrument", "ticker"] {
        if let Some(arr) = resolve_table_string_column(mem_state, candidate) {
            return Some(arr);
        }
    }
    None
}

fn extract_routing_symbol_panel_from_mem_state(
    mem_state: Option<&InMemoryLabState>,
    explicit_field: Option<&str>,
    all_dates: &[alfars_core::temporal::TradingDate],
    canon_symbols: &[String],
    cutoff_date: Option<NaiveDate>,
) -> PyResult<Option<Vec<Option<String>>>> {
    let field_name = explicit_field.unwrap_or("dominant_contract");
    let Some(state) = mem_state else {
        if let Some(explicit) = explicit_field {
            return Err(PyValueError::new_err(format!(
                "matching_symbol_field={explicit:?} requires a Lab with an in-memory panel table \
                 (from_dataframe / from_parquet / from_data_spec)"
            )));
        }
        return Ok(None);
    };
    let Some(val_arr) = resolve_table_string_column(state, field_name) else {
        if let Some(explicit) = explicit_field {
            return Err(PyValueError::new_err(format!(
                "matching_symbol_field={explicit:?} not found as a string column in lab data"
            )));
        }
        return Ok(None);
    };
    let Some(sym_arr) = resolve_table_symbol_column(state) else {
        return Err(PyValueError::new_err(format!(
            "matching_symbol_field={field_name:?}: could not locate symbol column in lab data"
        )));
    };
    let Some(date_col_data) = state.table.column(&state.physical_date_col) else {
        return Err(PyValueError::new_err(format!(
            "matching_symbol_field={field_name:?}: date column {:?} not found in lab data",
            state.physical_date_col
        )));
    };

    let (date_days, date_valid) = date_col_data.to_date32();
    let cutoff_days = cutoff_date.map(naive_date_to_epoch_days);
    let mut date_to_row: HashMap<i32, usize> = HashMap::with_capacity(all_dates.len());
    for (t, d) in all_dates.iter().enumerate() {
        let ed = naive_date_to_epoch_days(d.date().as_naive());
        if cutoff_days.is_none_or(|c| ed <= c) {
            date_to_row.insert(ed, t);
        }
    }
    let sym_to_col: HashMap<&str, usize> = canon_symbols
        .iter()
        .enumerate()
        .map(|(j, s)| (s.as_str(), j))
        .collect();
    let n_dates = all_dates.len();
    let n_syms = canon_symbols.len();
    let mut panel: Vec<Option<String>> = vec![None; n_dates * n_syms];
    let n_rows = state.table.num_rows();
    for r in 0..n_rows {
        if date_valid.get(r).copied().unwrap_or(0) == 0 {
            continue;
        }
        let Some(&ed) = date_days.get(r) else {
            continue;
        };
        let Some(&t) = date_to_row.get(&ed) else {
            continue;
        };
        if sym_arr.is_null(r) || val_arr.is_null(r) {
            continue;
        }
        let sym = sym_arr.value(r).trim();
        let routed = val_arr.value(r).trim();
        if routed.is_empty() {
            continue;
        }
        if let Some(&j) = sym_to_col.get(sym)
            && let Some(slot) = panel.get_mut(t * n_syms + j)
        {
            *slot = Some(routed.to_string());
        }
    }
    Ok(Some(panel))
}

/// Chronological day-by-day pseudo-production replay (`AF-102`, `AF-108`, `AF-114`,
/// `AF-119`, `AF-125`, `AF-126`, `AF-128`, `AF-130`, `AF-132`, `AF-133`, `AF-134`).
///
/// Supports the full three-tier `matching` enum contract (`"bar"` daily bar settlement,
/// `"snapshot"` multi-level L1/L2 depth-book sweep replay, and `"lob"` L2/L3 MBO
/// deterministic price-time FIFO queue replay), strictly enforces
/// `window[1] <= lab.cutoff` (`LookaheadError`), hoists cutoff-bounded panel evaluation
/// ONCE before the loop while slicing strictly `..=as_of_idx`, supports signed long/short
/// accounts, contract multipliers, brokerage-only `min_commission`, dominant-contract
/// routing with two-leg rolls, hold-day fast paths, and bounded target-weight caching.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_pseudo_prod_for_lab<'py>(
    py: Python<'py>,
    lab: &Bound<'py, PyAny>,
    pipeline: &Bound<'py, PyAny>,
    fit_window: Option<&Bound<'py, PyAny>>,
    window: Option<&Bound<'py, PyAny>>,
    initial_cash: f64,
    matching: &str,
    matching_source: Option<&Bound<'py, PyAny>>,
    lot_rounding: Option<&str>,
    sell_before_buy: bool,
    refit_mode: &str,
    execution: Option<&Bound<'py, PyAny>>,
    matching_symbol_field: Option<&str>,
) -> PyResult<PyPseudoProdResult> {
    // 1. Lock three-tier `matching` enum contract.
    let intraday_mode: Option<alfars_lab::pseudo_prod_intraday::IntradayMatchMode> = match matching
    {
        "bar" => None,
        "snapshot" => Some(alfars_lab::pseudo_prod_intraday::IntradayMatchMode::Snapshot),
        "lob" => Some(alfars_lab::pseudo_prod_intraday::IntradayMatchMode::Lob),
        _ => {
            return Err(PyValueError::new_err(
                "matching must be 'bar', 'snapshot', or 'lob'",
            ));
        }
    };
    let intraday_sources = if let Some(mode) = intraday_mode {
        Some(extract_intraday_matching_sources(
            py,
            mode,
            matching_source,
        )?)
    } else {
        None
    };

    if !initial_cash.is_finite() || initial_cash <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "initial_cash must be finite and > 0.0 (got {initial_cash})"
        )));
    }
    let parsed_refit_mode = alfars_lab::live_predict::LiveRefitMode::parse(refit_mode)
        .map_err(|e| PyValueError::new_err(format!("{e}")))?;

    // 2. Resolve ExecutionSpec and pipeline metadata.
    let (pipe_exec, pipe_opt, pipe_universes, signal_opt_fp): (
        Option<alfars_lab::reports::ExecutionSpec>,
        Option<PyBookSpec>,
        Vec<UniverseSpecDto>,
        Option<String>,
    ) = if let Ok(p) = pipeline.extract::<PyRef<'_, PyPipeline>>() {
        (
            p.spec.execution.clone(),
            p.optimizer.clone(),
            p.spec.universes.clone(),
            p.signal_opt_fingerprint(py).ok(),
        )
    } else if let Ok(expr) = pipeline.extract::<String>() {
        (None, None, Vec::new(), Some(format!("expr:{expr}")))
    } else {
        return Err(PyTypeError::new_err(format!(
            "run_pseudo_prod expects a Pipeline or factor Expr str (got {})",
            py_type_name(pipeline)
        )));
    };

    if !pipe_universes.is_empty() {
        let mut univ_args = Vec::with_capacity(pipe_universes.len());
        for dto in &pipe_universes {
            univ_args.push(universe_dto_to_py(py, dto)?);
        }
        let args_tuple = PyTuple::new(py, univ_args)?;
        lab.getattr("universe")?
            .getattr("register")?
            .call(args_tuple, None)?;
    }

    let exec_spec: alfars_lab::reports::ExecutionSpec = if let Some(e_obj) = execution
        && !e_obj.is_none()
    {
        let e = e_obj.extract::<PyRef<'_, PyExecutionSpec>>().map_err(|_| {
            PyTypeError::new_err(format!(
                "execution must be an ExecutionSpec or None (got {})",
                py_type_name(e_obj)
            ))
        })?;
        e.inner.clone()
    } else if let Some(pe) = pipe_exec {
        pe
    } else {
        alfars_lab::reports::ExecutionSpec {
            tier: "t2".to_string(),
            sizing: Some("nav".to_string()),
            execution: "open".to_string(),
            booksize: initial_cash,
            ..Default::default()
        }
    };

    let eff_lot_rounding_str = lot_rounding.unwrap_or(exec_spec.lot_rounding.as_str());
    let lot_rounding_policy = parse_lot_rounding_local(eff_lot_rounding_str)?;

    let exec_field: &str = match exec_spec.execution.as_str() {
        "open" => "open",
        "vwap" => "vwap",
        "close" => "close",
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown execution price {other:?} (expected 'open', 'vwap', or 'close')"
            )));
        }
    };

    let fee_schedule_val = parse_fee_schedule(exec_spec.fee_schedule.as_deref())?;
    let limit_rule_val = parse_limit_rule(&exec_spec.limit_rule)?;
    let eff_limit_rule = match limit_rule_val {
        alfars_lab::t2_weights::LimitRule::Auto => match fee_schedule_val {
            alfars_lab::t2_weights::FeeSchedule::CnCbPit => {
                alfars_lab::t2_weights::LimitRule::CnCbPit
            }
            alfars_lab::t2_weights::FeeSchedule::CnAsharePit => {
                alfars_lab::t2_weights::LimitRule::CnAsharePit
            }
            alfars_lab::t2_weights::FeeSchedule::Constant => {
                alfars_lab::t2_weights::LimitRule::ColumnsOnly
            }
        },
        other => other,
    };
    let slippage_model = match exec_spec.slippage_model.as_str() {
        "flat" => alfars_executor::NavSlippageModel::Flat,
        "sqrt_impact" => alfars_executor::NavSlippageModel::SqrtImpact {
            impact_bps: exec_spec.impact_bps,
            adv_floor: exec_spec.adv_floor,
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown slippage_model {other:?} (expected 'flat' or 'sqrt_impact')"
            )));
        }
    };

    // 3. Enforce strict cutoff boundary (`window[1] <= lab.cutoff`, zero OOS peek) and
    //    snapshot session metadata for AF-125 cache keying and AF-130 routing panel extraction.
    let py_lab = lab.extract::<PyRef<'_, PyLab>>()?;
    let lab_instance_id = py_lab.instance_id;
    let inner_arc = Arc::clone(&py_lab.inner);
    let in_memory_state = py_lab.clone_in_memory_state();
    let (sess_data_range, sess_default_mask, univ_digest) = {
        let sess = py_lab
            .session
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?;
        let dm = sess
            .default_mask
            .as_ref()
            .and_then(|m| m.bind(py).extract::<String>().ok());
        let mut u_parts: Vec<Value> = Vec::new();
        for (k, u) in &sess.universe_specs {
            u_parts.push(serde_json::json!([k, u.expr, u.parent]));
        }
        for (k, v) in &sess.field_universes {
            u_parts.push(serde_json::json!(["field", k, v]));
        }
        let ud = canonical_sha256_prefix16(&Value::Array(u_parts));
        (sess.data_range, dm, ud)
    };
    drop(py_lab);

    let (cutoff_date, cutoff_micros): (Option<NaiveDate>, Option<u64>) = {
        let g = checked_lab(&inner_arc)?;
        match g.epoch_snapshot() {
            Some((ts, _)) => {
                let last_micros = ts.micros().saturating_sub(1);
                let nd = chrono::DateTime::from_timestamp_micros(last_micros as i64)
                    .map(|dt| dt.date_naive());
                (nd, Some(ts.micros()))
            }
            None => (None, None),
        }
    };

    let parsed_window: Option<(NaiveDate, NaiveDate)> = match window {
        Some(w) if !w.is_none() => {
            let (ws, we) = parse_window_pair(w, "window")?;
            if ws > we {
                return Err(PyValueError::new_err("window start must be <= end"));
            }
            if let Some(c) = cutoff_date
                && we > c
            {
                return Err(LookaheadError::new_err(format!(
                    "run_pseudo_prod window end {} exceeds lab.cutoff ({})",
                    we.format("%Y-%m-%d"),
                    c.format("%Y-%m-%d")
                )));
            }
            Some((ws, we))
        }
        _ => None,
    };

    let (fit_window_range, fit_end_opt, fit_win_iso): (
        Option<alfars_core::temporal::DateRange>,
        Option<NaiveDate>,
        Option<(String, String)>,
    ) = match fit_window {
        Some(fw) if !fw.is_none() => {
            let (fs, fe) = parse_window_pair(fw, "fit_window")?;
            let sd = naive_date_to_temporal(fs)?;
            let ed = naive_date_to_temporal(fe)?;
            let dr = alfars_core::temporal::DateRange::new(sd, ed)
                .ok_or_else(|| PyValueError::new_err("fit_window start must be <= end"))?;
            (
                Some(dr),
                Some(fe),
                Some((
                    fs.format("%Y-%m-%d").to_string(),
                    fe.format("%Y-%m-%d").to_string(),
                )),
            )
        }
        _ => (None, None, None),
    };

    // 4. Load unmasked `close`, execution price (`open`/`vwap`/`close`), and optional
    //    `volume` / `adv` / tradability / limit / contract_multiplier panels once (`<= cutoff`).
    let want_adv = exec_spec.adv_field.is_some()
        || matches!(
            slippage_model,
            alfars_executor::NavSlippageModel::SqrtImpact { .. }
        );
    let adv_expr_str = exec_spec
        .adv_field
        .clone()
        .unwrap_or_else(|| "amount".to_string());
    let exec_field_owned = exec_field.to_string();
    let want_tradable = exec_spec.tradable;
    let want_limit_cols =
        want_tradable && eff_limit_rule != alfars_lab::t2_weights::LimitRule::None;
    let want_vwap_hl = want_tradable
        && exec_field_owned == "vwap"
        && matches!(
            eff_limit_rule,
            alfars_lab::t2_weights::LimitRule::CnCbPit
                | alfars_lab::t2_weights::LimitRule::CnAsharePit
        );
    let mult_field_opt: Option<String> = match &exec_spec.contract_multiplier {
        Some(alfars_lab::ContractMultiplierSpec::Field(f)) => Some(f.clone()),
        _ => None,
    };

    struct PseudoProdOptionalPanels {
        vol: Option<Vec<f64>>,
        adv: Option<Vec<f64>>,
        trad: Option<Vec<f64>>,
        susp: Option<Vec<f64>>,
        up_limit: Option<Vec<f64>>,
        down_limit: Option<Vec<f64>>,
        low: Option<Vec<f64>>,
        high: Option<Vec<f64>>,
        mult_field: Option<Vec<f64>>,
    }

    let (all_dates, canon_symbols, close_mat, exec_mat, opt_panels) = {
        let inner_for_detach = Arc::clone(&inner_arc);
        let mult_field_clone = mult_field_opt.clone();
        py.detach(move || {
            let mut lab_guard = checked_lab(&inner_for_detach)?;
            let cap = lab_guard.budget_max_bytes().unwrap_or(8_589_934_592);
            let eff_threads = lab_guard.budget_max_threads();
            let mut req_items: Vec<(String, String)> =
                vec![("__pp_close".to_string(), "close".to_string())];
            if exec_field_owned != "close" {
                req_items.push(("__pp_exec".to_string(), exec_field_owned.clone()));
            }
            let px_raw = alfars_lab::factor_matrix::eval_raw_factor_matrix_many(
                &mut lab_guard,
                &req_items,
                "long",
                None,
                None,
                "CN",
                cap,
                eff_threads,
            )
            .map_err(lab_err)?;
            if !px_raw.failures.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "run_pseudo_prod failed loading price panel(s): {:?}",
                    px_raw.failures
                )));
            }
            if px_raw.dates.is_empty() || px_raw.codes.is_empty() {
                return Err(PyValueError::new_err(
                    "run_pseudo_prod price panel is empty",
                ));
            }

            let n_dates = px_raw.dates.len();
            let n_syms = px_raw.codes.len();
            let mut sym_order: Vec<usize> = (0..n_syms).collect();
            sym_order.sort_by(|&a, &b| px_raw.codes.get(a).cmp(&px_raw.codes.get(b)));
            let canon_symbols: Vec<String> = sym_order
                .iter()
                .filter_map(|&i| px_raw.codes.get(i).cloned())
                .collect();

            let raw_close = px_raw
                .values
                .iter()
                .find(|(k, _)| k == "__pp_close")
                .map(|(_, v)| v.as_slice())
                .ok_or_else(|| {
                    PyRuntimeError::new_err("run_pseudo_prod missing evaluated close panel")
                })?;
            let raw_exec = if exec_field_owned == "close" {
                raw_close
            } else {
                px_raw
                    .values
                    .iter()
                    .find(|(k, _)| k == "__pp_exec")
                    .map(|(_, v)| v.as_slice())
                    .ok_or_else(|| {
                        PyRuntimeError::new_err(format!(
                            "run_pseudo_prod missing evaluated {exec_field_owned:?} panel"
                        ))
                    })?
            };

            let mut close_mat = vec![f64::NAN; n_dates * n_syms];
            let mut exec_mat = vec![f64::NAN; n_dates * n_syms];
            for (t, (dst_c, dst_e)) in close_mat
                .chunks_exact_mut(n_syms)
                .zip(exec_mat.chunks_exact_mut(n_syms))
                .enumerate()
            {
                let off = t * n_syms;
                for (cj, &orig_j) in sym_order.iter().enumerate() {
                    if let (Some(dc), Some(&rc)) = (dst_c.get_mut(cj), raw_close.get(off + orig_j))
                    {
                        *dc = rc;
                    }
                    if let (Some(de), Some(&re)) = (dst_e.get_mut(cj), raw_exec.get(off + orig_j)) {
                        *de = re;
                    }
                }
            }

            let load_optional_panel =
                |lg: &mut alfars_lab::AlfarsLab, key: &str, expr: &str| -> Option<Vec<f64>> {
                    let items = vec![(key.to_string(), expr.to_string())];
                    let raw_opt = alfars_lab::factor_matrix::eval_raw_factor_matrix_many(
                        lg,
                        &items,
                        "long",
                        None,
                        None,
                        "CN",
                        cap,
                        eff_threads,
                    )
                    .ok()?;
                    if raw_opt.dates.is_empty() || raw_opt.codes.is_empty() {
                        return None;
                    }
                    let (_, vals) = raw_opt.values.iter().find(|(k, _)| k == key)?;
                    Some(align_raw_batch_matrix(
                        &raw_opt.dates,
                        &raw_opt.codes,
                        vals,
                        &px_raw.dates,
                        &canon_symbols,
                    ))
                };

            let mult_field_panel = match mult_field_clone.as_deref() {
                Some(fname) => {
                    let loaded = load_optional_panel(&mut lab_guard, "__pp_mult", fname);
                    if loaded.is_none() {
                        return Err(PyValueError::new_err(format!(
                            "contract_multiplier field {fname:?} not found in panel"
                        )));
                    }
                    loaded
                }
                None => None,
            };

            let opt_panels = PseudoProdOptionalPanels {
                vol: want_tradable
                    .then(|| load_optional_panel(&mut lab_guard, "__pp_vol", "volume"))
                    .flatten(),
                adv: want_adv
                    .then(|| load_optional_panel(&mut lab_guard, "__pp_adv", &adv_expr_str))
                    .flatten(),
                trad: want_tradable
                    .then(|| load_optional_panel(&mut lab_guard, "__pp_trad", "tradable"))
                    .flatten(),
                susp: want_tradable
                    .then(|| load_optional_panel(&mut lab_guard, "__pp_susp", "suspended"))
                    .flatten(),
                up_limit: want_limit_cols
                    .then(|| load_optional_panel(&mut lab_guard, "__pp_up_lim", "up_limit"))
                    .flatten(),
                down_limit: want_limit_cols
                    .then(|| load_optional_panel(&mut lab_guard, "__pp_dn_lim", "down_limit"))
                    .flatten(),
                low: want_vwap_hl
                    .then(|| load_optional_panel(&mut lab_guard, "__pp_low", "low"))
                    .flatten(),
                high: want_vwap_hl
                    .then(|| load_optional_panel(&mut lab_guard, "__pp_high", "high"))
                    .flatten(),
                mult_field: mult_field_panel,
            };

            Ok::<_, PyErr>((px_raw.dates, canon_symbols, close_mat, exec_mat, opt_panels))
        })?
    };

    // Resolve per-asset contract multipliers (`AF-119`).
    let mult_vec: Option<Vec<f64>> = alfars_lab::resolve_contract_multipliers(
        &exec_spec.contract_multiplier,
        &canon_symbols,
        opt_panels.mult_field.as_deref(),
    )
    .map_err(PyValueError::new_err)?;
    let mult_at = |i: usize| -> f64 {
        mult_vec
            .as_ref()
            .and_then(|v| v.get(i).copied())
            .unwrap_or(1.0)
    };

    let n_all_dates = all_dates.len();
    let n_syms = canon_symbols.len();
    let extra_lag = exec_spec.extra_lag_sessions;
    let min_exec_idx = 1_usize.saturating_add(extra_lag);
    if n_all_dates <= min_exec_idx {
        return Err(PyValueError::new_err(format!(
            "run_pseudo_prod requires at least {} trading sessions (extra_lag_sessions={extra_lag})",
            min_exec_idx + 1
        )));
    }

    // Resolve `win_start_idx..=win_end_idx` within `all_dates`, strictly respecting cutoff.
    let mut win_start_idx: usize = match parsed_window {
        Some((ws, _)) => {
            let ws_core = naive_date_to_temporal(ws)?;
            all_dates
                .iter()
                .position(|d| d.date() >= ws_core)
                .ok_or_else(|| {
                    PyValueError::new_err("run_pseudo_prod window contains no trading sessions")
                })?
        }
        None => match fit_end_opt {
            Some(fe) => {
                let fe_core = naive_date_to_temporal(fe)?;
                all_dates
                    .iter()
                    .position(|d| d.date() > fe_core)
                    .ok_or_else(|| {
                        PyValueError::new_err(
                            "run_pseudo_prod has no trading sessions after fit_window end",
                        )
                    })?
            }
            None => min_exec_idx,
        },
    };
    let mut win_end_idx: usize = match parsed_window {
        Some((_, we)) => {
            let we_core = naive_date_to_temporal(we)?;
            all_dates
                .iter()
                .rposition(|d| d.date() <= we_core)
                .ok_or_else(|| {
                    PyValueError::new_err("run_pseudo_prod window contains no trading sessions")
                })?
        }
        None => n_all_dates - 1,
    };
    if let Some(c) = cutoff_date {
        let c_core = naive_date_to_temporal(c)?;
        if let Some(c_idx) = all_dates.iter().rposition(|d| d.date() <= c_core) {
            win_end_idx = win_end_idx.min(c_idx);
        } else {
            return Err(PyValueError::new_err(
                "run_pseudo_prod has no trading sessions <= lab.cutoff",
            ));
        }
    }
    if win_start_idx < min_exec_idx {
        if win_end_idx >= min_exec_idx {
            win_start_idx = min_exec_idx;
        } else {
            return Err(PyValueError::new_err(format!(
                "run_pseudo_prod requires at least {min_exec_idx} prior session(s) before window[0] for causal as_of (extra_lag_sessions={extra_lag})"
            )));
        }
    }
    if win_start_idx > win_end_idx {
        return Err(PyValueError::new_err(
            "run_pseudo_prod resolved empty execution window",
        ));
    }

    // 4a. Extract optional dominant-contract routing panel (`AF-130`) when intraday matching
    //     is active (auto-detecting `"dominant_contract"` or honoring explicit `matching_symbol_field`).
    let routing_panel: Option<Vec<Option<String>>> = if intraday_mode.is_some() {
        extract_routing_symbol_panel_from_mem_state(
            in_memory_state.as_ref(),
            matching_symbol_field,
            &all_dates,
            &canon_symbols,
            cutoff_date,
        )?
    } else {
        None
    };

    // 4b. Load & PIT-prune intraday matching index upfront before the daily replay loop.
    //     Include all routed contract symbols from `routing_panel` (`AF-130`) in `target_sym_set`.
    let intraday_index: Option<alfars_lab::pseudo_prod_intraday::IntradayMatchIndex> =
        if let (Some(mode), Some((primary_ts, trades_ts))) = (intraday_mode, intraday_sources) {
            let eff_cutoff_date: alfars_core::temporal::Date = match cutoff_date {
                Some(c) => naive_date_to_temporal(c)?,
                None => all_dates.last().map(|d| d.date()).ok_or_else(|| {
                    PyValueError::new_err("run_pseudo_prod has no trading sessions")
                })?,
            };
            let mut target_sym_set: std::collections::HashSet<String> =
                canon_symbols.iter().cloned().collect();
            if let Some(ref rpanel) = routing_panel {
                for sym in rpanel.iter().flatten() {
                    target_sym_set.insert(sym.clone());
                }
            }
            let idx = py
                .detach(move || {
                    alfars_lab::pseudo_prod_intraday::load_intraday_match_index(
                        mode,
                        &primary_ts,
                        trades_ts.as_ref(),
                        eff_cutoff_date,
                        Some(&target_sym_set),
                        None,
                    )
                })
                .map_err(map_intraday_err)?;
            Some(idx)
        } else {
            None
        };
    let mut intraday_attr: Option<alfars_lab::pseudo_prod_intraday::IntradayExecutionAttribution> =
        intraday_index.as_ref().map(|_| {
            alfars_lab::pseudo_prod_intraday::IntradayExecutionAttribution {
                fill_rate: 1.0,
                unfilled_ratio: 0.0,
                ..Default::default()
            }
        });

    // Match Matrix `research_opt`'s implicit cadence anchor on the first window date when
    // `rebalance_every > 1` and `rebalance_anchor` was omitted.
    let opt_allows_short = pipe_opt.as_ref().is_some_and(|o| {
        matches!(
            o.inner.mode,
            alfars_lab::research_opt::ResearchOptMode::MarketNeutral
                | alfars_lab::research_opt::ResearchOptMode::Signed
        )
    });
    // AF-125 / AF-154: Only stateless / execution-invariant optimizers may share cached target
    // weights across execution sweeps; any path-dependent optimizer (cadence hold, turnover
    // penalty/cap, disqualified Hold, ramp deployment, drift_band, or max_hold_days) depends on
    // realized holdings `cur_w` and must bypass the cache.
    let drift_band_opt = pipe_opt.as_ref().and_then(|o| o.inner.drift_band);
    let max_hold_days_opt = pipe_opt.as_ref().and_then(|o| o.inner.max_hold_days);
    let opt_disq_policy = pipe_opt
        .as_ref()
        .map(|o| o.inner.disqualified_policy)
        .unwrap_or(alfars_lab::research_opt::DisqualifiedPolicy::ForceExit);
    let use_drift_trigger =
        drift_band_opt.is_some_and(|db| db > 0.0) || max_hold_days_opt.is_some();
    let cache_eligible = pipe_opt.as_ref().is_none_or(|opt| {
        opt.inner.rebalance_every <= 1
            && opt.inner.turnover_l1 == 0.0
            && opt.inner.turnover_l2 == 0.0
            && opt.inner.max_turnover_1way.is_none()
            && opt.inner.disqualified_policy != alfars_lab::research_opt::DisqualifiedPolicy::Hold
            && opt.inner.ramp_daily_deploy >= 1.0
            && opt.inner.drift_band.is_none()
            && opt.inner.max_hold_days.is_none()
    });
    let anchored_opt_override: Option<PyBookSpec> = if let Some(mut opt_spec) = pipe_opt
        && opt_spec.inner.rebalance_every > 1
        && opt_spec.inner.rebalance_anchor.is_none()
    {
        let anchor_idx = win_start_idx.saturating_sub(extra_lag);
        let anchor_date = all_dates.get(anchor_idx).ok_or_else(|| {
            PyRuntimeError::new_err("run_pseudo_prod failed resolving cadence anchor date")
        })?;
        opt_spec.inner.rebalance_anchor =
            Some(alfars_lab::t2_weights::format_ymd(anchor_date.date()));
        Some(opt_spec)
    } else {
        None
    };

    // 4c. Check AF-125 bounded session-level target-weight cache before hoisting live context.
    let win_start_iso = all_dates
        .get(win_start_idx)
        .map(|d| alfars_lab::t2_weights::format_ymd(d.date()))
        .unwrap_or_default();
    let win_end_iso = all_dates
        .get(win_end_idx)
        .map(|d| alfars_lab::t2_weights::format_ymd(d.date()))
        .unwrap_or_default();
    let mem_table_gen = in_memory_state.as_ref().map_or(0, |s| s.table_generation);
    let cache_key: Option<PseudoProdCacheKey> = if cache_eligible {
        signal_opt_fp.map(|fp| PseudoProdCacheKey {
            lab_instance_id,
            mem_table_gen,
            cutoff_micros,
            data_range: sess_data_range,
            default_mask: sess_default_mask,
            univ_digest,
            signal_opt_fp: fp,
            fit_win_iso,
            win_start_iso,
            win_end_iso,
            extra_lag,
            refit_mode: refit_mode.to_string(),
        })
    } else {
        None
    };
    let cached_targets: Option<Arc<PseudoProdTargetCacheEntry>> = cache_key
        .as_ref()
        .and_then(pseudo_prod_cache_get)
        .filter(|e| e.symbols == canon_symbols);

    // Build hoisted live context ONCE only on a cache miss (AF-125).
    let hoisted_ctx: Option<HoistedLiveContext> = if cached_targets.is_none() {
        Some(build_hoisted_live_context(
            py,
            lab,
            pipeline,
            anchored_opt_override,
            OptArg::Unset,
            None,
        )?)
    } else {
        None
    };

    let sym_to_idx: HashMap<&str, usize> = canon_symbols
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let ctx_to_canon: Vec<Option<usize>> = hoisted_ctx
        .as_ref()
        .map(|ctx| {
            ctx.codes
                .iter()
                .map(|c| sym_to_idx.get(c.as_str()).copied())
                .collect()
        })
        .unwrap_or_default();
    let ctx_date_to_idx: HashMap<alfars_core::temporal::TradingDate, usize> = hoisted_ctx
        .as_ref()
        .map(|ctx| {
            ctx.dates
                .iter()
                .copied()
                .enumerate()
                .map(|(i, d)| (d, i))
                .collect()
        })
        .unwrap_or_default();

    // Resolve per-day statutory + brokerage cost schedule matching Matrix backtest.
    let def_fee = default_fee_for_schedule(exec_spec.fee_schedule.as_deref());
    let base_cost = alfars_executor::MatrixCostDecl {
        buy_fee: exec_spec.buy_fee.or(exec_spec.fee).unwrap_or(def_fee),
        sell_fee: exec_spec.sell_fee.or(exec_spec.fee).unwrap_or(def_fee),
        buy_slippage: exec_spec.buy_slippage.or(exec_spec.slippage).unwrap_or(0.0),
        sell_slippage: exec_spec
            .sell_slippage
            .or(exec_spec.slippage)
            .unwrap_or(0.0),
    };
    let daily_costs =
        alfars_lab::t2_weights::resolve_daily_costs(&all_dates, &base_cost, fee_schedule_val);

    let eff_lot_size: Option<usize> = exec_spec.lot_size.filter(|&l| l > 0).map(|l| l as usize);
    let n_window_days = win_end_idx - win_start_idx + 1;

    let mut out_dates: Vec<String> = Vec::with_capacity(n_window_days);
    let mut out_nav: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_daily_returns: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_cash: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_cash_ratio: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_turnover_1way: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_turnover_2way: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_realized_weights: Vec<f64> = Vec::with_capacity(n_window_days * n_syms);
    let mut out_target_weights: Vec<f64> = Vec::with_capacity(n_window_days * n_syms);
    let mut out_signals: Vec<f64> = Vec::with_capacity(n_window_days * n_syms);
    let mut out_solver_statuses: Vec<String> = Vec::with_capacity(n_window_days);
    let mut cache_day_caps: Vec<Option<Vec<f64>>> =
        if cached_targets.is_none() && cache_key.is_some() {
            Vec::with_capacity(n_window_days)
        } else {
            Vec::new()
        };

    let mut shares = vec![0.0_f64; n_syms];
    let mut held_contract: Vec<Option<String>> = vec![None; n_syms];
    let mut cash = initial_cash;
    let mut prev_nav = initial_cash;
    let mut bankrupt = false;
    let mut last_valid_close = vec![f64::NAN; n_syms];
    // Seed last_valid_close strictly from history `<= win_start_idx - 1` (zero lookahead).
    for t in 0..win_start_idx {
        if let Some(row) = close_mat.get(t * n_syms..(t + 1) * n_syms) {
            for (lvc, &p) in last_valid_close.iter_mut().zip(row.iter()) {
                if p.is_finite() && p > 0.0 {
                    *lvc = p;
                }
            }
        }
    }

    let ashare_limit_thresholds = |symbol: &str, ymd: i64| -> (f64, f64) {
        let code = symbol.split('.').next().unwrap_or(symbol);
        if code.starts_with("688")
            || code.starts_with("689")
            || ((code.starts_with("300") || code.starts_with("301")) && ymd >= 20_200_824)
        {
            (1.198, 0.802)
        } else if code.starts_with('8') || code.starts_with('4') || code.starts_with("920") {
            (1.298, 0.702)
        } else {
            (1.098, 0.902)
        }
    };

    // 5. Chronological day-by-day replay loop.
    let mut drift_has_rebalanced = false;
    let mut drift_days_since_rebalance: usize = 0;
    let mut drift_prev_eligible: Vec<bool> = vec![false; n_syms];
    for (day_step, t_exec) in (win_start_idx..=win_end_idx).enumerate() {
        let prev_idx = t_exec - 1;
        let as_of_idx = t_exec - 1 - extra_lag;
        let prev_off = prev_idx * n_syms;
        let exec_off = t_exec * n_syms;
        let as_of_date = all_dates
            .get(as_of_idx)
            .ok_or_else(|| PyRuntimeError::new_err("run_pseudo_prod as_of_idx out of bounds"))?;
        let exec_date = all_dates
            .get(t_exec)
            .ok_or_else(|| PyRuntimeError::new_err("run_pseudo_prod t_exec out of bounds"))?;
        let as_of_str = alfars_lab::t2_weights::format_ymd(as_of_date.date());
        let exec_date_str = alfars_lab::t2_weights::format_ymd(exec_date.date());
        let exec_ymd: i64 = exec_date_str.replace('-', "").parse::<i64>().unwrap_or(0);

        if use_drift_trigger && drift_has_rebalanced {
            drift_days_since_rebalance = drift_days_since_rebalance.saturating_add(1);
        }

        // Step 1: Compute current MTM weights at `prev_idx = t_exec - 1` close (with contract multipliers).
        let mut pos_val_prev = 0.0_f64;
        let mut px_prev = vec![0.0_f64; n_syms];
        let prev_close_slice = close_mat.get(prev_off..prev_off + n_syms).ok_or_else(|| {
            PyRuntimeError::new_err("run_pseudo_prod prev close row out of bounds")
        })?;
        for (i, (((&raw_c, lvc), px_dst), &sh)) in prev_close_slice
            .iter()
            .zip(last_valid_close.iter_mut())
            .zip(px_prev.iter_mut())
            .zip(shares.iter())
            .enumerate()
        {
            let p = if raw_c.is_finite() && raw_c > 0.0 {
                *lvc = raw_c;
                raw_c
            } else if lvc.is_finite() && *lvc > 0.0 {
                *lvc
            } else {
                0.0
            };
            *px_dst = p;
            if sh.abs() > 1e-12 && p > 0.0 {
                pos_val_prev += sh * p * mult_at(i);
            }
        }
        let tot_eq_prev = (cash + pos_val_prev).max(1e-12);
        let cur_w_canon: Vec<f64> = if use_drift_trigger {
            (0..n_syms)
                .map(|i| {
                    let sh = shares.get(i).copied().unwrap_or(0.0);
                    let p = px_prev.get(i).copied().unwrap_or(0.0);
                    if sh.abs() > 1e-12 && p > 0.0 {
                        (sh * p * mult_at(i)) / tot_eq_prev
                    } else {
                        0.0
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        // Step 2: Resolve daily signal, target weights, solver status, and caps (either from
        // AF-125 session target-weight cache or from hoisted causal live step).
        let (day_signal, day_target_w, day_caps, day_status) = if let Some(ref cached) =
            cached_targets
        {
            let c_off = day_step * n_syms;
            let sig = cached
                .signals
                .get(c_off..c_off + n_syms)
                .map(|s| s.to_vec())
                .unwrap_or_else(|| vec![f64::NAN; n_syms]);
            let tw = cached
                .target_weights
                .get(c_off..c_off + n_syms)
                .map(|s| s.to_vec())
                .unwrap_or_else(|| vec![0.0; n_syms]);
            let caps = cached.day_caps.get(day_step).cloned().flatten();
            let st = cached
                .solver_statuses
                .get(day_step)
                .cloned()
                .unwrap_or_else(|| "signal_only".to_string());
            (sig, tw, caps, st)
        } else {
            let ctx = hoisted_ctx.as_ref().ok_or_else(|| {
                PyRuntimeError::new_err("run_pseudo_prod missing hoisted live context")
            })?;
            let ctx_as_of_idx = ctx_date_to_idx
                .get(as_of_date)
                .copied()
                .unwrap_or(as_of_idx);
            let mut cur_w_raw = vec![0.0_f64; ctx.codes.len()];
            for (dst, &canon_opt) in cur_w_raw.iter_mut().zip(ctx_to_canon.iter()) {
                if let Some(ci) = canon_opt
                    && let (Some(&sh), Some(&p)) = (shares.get(ci), px_prev.get(ci))
                    && sh.abs() > 1e-12
                    && p > 0.0
                {
                    *dst = (sh * p * mult_at(ci)) / tot_eq_prev;
                }
            }
            let step = evaluate_live_step_from_hoisted(
                ctx,
                ctx_as_of_idx,
                &as_of_str,
                fit_window_range,
                Some(&cur_w_raw),
                parsed_refit_mode,
                true,
            )?;
            let live = step.pred;

            let mut day_signal = vec![f64::NAN; n_syms];
            let mut day_target_w = vec![0.0_f64; n_syms];
            let mut day_caps: Option<Vec<f64>> = live
                .max_weight_caps
                .as_ref()
                .map(|_| vec![f64::INFINITY; n_syms]);
            let mut day_eligible = vec![false; n_syms];
            let mut day_eff_mask: Option<Vec<bool>> =
                step.eff_mask_row.as_ref().map(|_| vec![false; n_syms]);

            for (li, sym) in live.symbols.iter().enumerate() {
                if let Some(&ci) = sym_to_idx.get(sym.as_str()) {
                    if let (Some(dst), Some(&sv)) = (day_signal.get_mut(ci), live.signal.get(li)) {
                        *dst = sv;
                    }
                    if let Some(ref tw) = live.target_weights
                        && let (Some(dst), Some(&w)) = (day_target_w.get_mut(ci), tw.get(li))
                    {
                        *dst = if w.is_finite() { w } else { 0.0 };
                    }
                    if let (Some(src_caps), Some(dst_caps)) =
                        (live.max_weight_caps.as_ref(), day_caps.as_mut())
                        && let (Some(dst), Some(&cv)) = (dst_caps.get_mut(ci), src_caps.get(li))
                    {
                        *dst = cv;
                    }
                    if let Some(ref em) = step.eligible_mask
                        && let (Some(dst), Some(&ev)) = (day_eligible.get_mut(ci), em.get(li))
                    {
                        *dst = ev;
                    }
                    if let (Some(src_m), Some(dst_m)) =
                        (step.eff_mask_row.as_ref(), day_eff_mask.as_mut())
                        && let (Some(dst), Some(&mv)) = (dst_m.get_mut(ci), src_m.get(li))
                    {
                        *dst = mv;
                    }
                }
            }
            if live.target_weights.is_none() {
                // Signal-only fallback: long-only proportional to positive signals (or equal-weight finite).
                let pos_sum: f64 = day_signal
                    .iter()
                    .filter(|v| v.is_finite() && **v > 0.0)
                    .sum();
                if pos_sum > 1e-12 {
                    for (&sig_v, tw_dst) in day_signal.iter().zip(day_target_w.iter_mut()) {
                        if sig_v.is_finite() && sig_v > 0.0 {
                            *tw_dst = sig_v / pos_sum;
                        }
                    }
                } else {
                    let n_fin = day_signal.iter().filter(|v| v.is_finite()).count();
                    if n_fin > 0 {
                        let w = 1.0 / (n_fin as f64);
                        for (&sig_v, tw_dst) in day_signal.iter().zip(day_target_w.iter_mut()) {
                            if sig_v.is_finite() {
                                *tw_dst = w;
                            }
                        }
                    }
                }
            }
            let day_status = live
                .solver_status
                .unwrap_or_else(|| "signal_only".to_string());
            let (day_target_w, day_status) = if use_drift_trigger
                && !matches!(
                    day_status.as_str(),
                    "warmup_cov"
                        | "no_eligible"
                        | "hold_off_cadence"
                        | "hard_exit_off_cadence"
                        | "skipped_no_signal"
                        | "skipped_empty"
                        | "empty"
                ) {
                let max_diff = day_target_w
                    .iter()
                    .zip(&cur_w_canon)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                let eligible_changed = drift_has_rebalanced && drift_prev_eligible != day_eligible;
                let drift_exceeded = drift_band_opt.is_some_and(|db| db > 0.0 && max_diff >= db);
                let hold_cap_hit =
                    max_hold_days_opt.is_some_and(|mhd| drift_days_since_rebalance >= mhd);
                let should_rebalance =
                    !drift_has_rebalanced || eligible_changed || drift_exceeded || hold_cap_hit;
                if should_rebalance {
                    drift_has_rebalanced = true;
                    drift_days_since_rebalance = 0;
                    drift_prev_eligible = day_eligible;
                    (day_target_w, day_status)
                } else {
                    let mut hold_w = cur_w_canon;
                    let mut hard_exit = false;
                    for (i, w) in hold_w.iter_mut().enumerate() {
                        if w.abs() <= 1e-12 {
                            continue;
                        }
                        let cap_zero = day_caps
                            .as_ref()
                            .and_then(|c| c.get(i).copied())
                            .is_some_and(|c| c <= 1e-12);
                        let mask_ok = day_eff_mask
                            .as_ref()
                            .is_none_or(|m| m.get(i).copied().unwrap_or(false));
                        let force_exit_mask = !mask_ok
                            && opt_disq_policy
                                == alfars_lab::research_opt::DisqualifiedPolicy::ForceExit;
                        if cap_zero || force_exit_mask {
                            *w = 0.0;
                            hard_exit = true;
                        }
                    }
                    let hold_status = if hard_exit {
                        "hard_exit_off_cadence".to_string()
                    } else {
                        "hold_off_cadence".to_string()
                    };
                    (hold_w, hold_status)
                }
            } else {
                (day_target_w, day_status)
            };
            if cache_key.is_some() {
                cache_day_caps.push(day_caps.clone());
            }
            (day_signal, day_target_w, day_caps, day_status)
        };

        let day_routing: Option<&[Option<String>]> = routing_panel
            .as_ref()
            .and_then(|rp| rp.get(exec_off..exec_off + n_syms));
        let has_contract_roll = day_routing.is_some_and(|day_r| {
            shares.iter().enumerate().any(|(i, &sh)| {
                sh.abs() > 1e-12
                    && held_contract.get(i).and_then(|h| h.as_deref())
                        != day_r.get(i).and_then(|r| r.as_deref())
            })
        });

        let day_allow_short = opt_allows_short
            || day_target_w.iter().any(|&w| w < -1e-12)
            || shares.iter().any(|&s| s < -1e-12);

        // Step 3: Settle trades at `t_exec` execution price.
        // Skip settlement completely if already bankrupt, or on off-cadence hold /
        // no-eligible sessions unless a held futures contract rolls on this session (`AF-130`).
        let skip_settlement = bankrupt
            || (!has_contract_roll
                && matches!(day_status.as_str(), "hold_off_cadence" | "no_eligible"));
        let traded_notional: f64 = if skip_settlement {
            0.0
        } else {
            let exec_px_slice = exec_mat
                .get(exec_off..exec_off + n_syms)
                .ok_or_else(|| PyRuntimeError::new_err("run_pseudo_prod exec row out of bounds"))?;
            let vol_row_opt = opt_panels
                .vol
                .as_ref()
                .and_then(|vm| vm.get(exec_off..exec_off + n_syms));
            let adv_row_opt = opt_panels
                .adv
                .as_ref()
                .and_then(|am| am.get(exec_off..exec_off + n_syms));
            let trad_row_opt = opt_panels
                .trad
                .as_ref()
                .and_then(|tm| tm.get(exec_off..exec_off + n_syms));
            let susp_row_opt = opt_panels
                .susp
                .as_ref()
                .and_then(|sm| sm.get(exec_off..exec_off + n_syms));
            let up_row_opt = opt_panels
                .up_limit
                .as_ref()
                .and_then(|um| um.get(exec_off..exec_off + n_syms));
            let dn_row_opt = opt_panels
                .down_limit
                .as_ref()
                .and_then(|dm| dm.get(exec_off..exec_off + n_syms));
            let low_row_opt = opt_panels
                .low
                .as_ref()
                .and_then(|lm| lm.get(exec_off..exec_off + n_syms));
            let high_row_opt = opt_panels
                .high
                .as_ref()
                .and_then(|hm| hm.get(exec_off..exec_off + n_syms));

            let mut can_buy = vec![false; n_syms];
            let mut can_sell = vec![false; n_syms];
            let mut exec_pos_val = 0.0_f64;
            for i in 0..n_syms {
                let px = exec_px_slice.get(i).copied().unwrap_or(f64::NAN);
                let px_ok = px.is_finite() && px > 0.0;
                let (cb, cs) = if !px_ok {
                    (false, false)
                } else if !exec_spec.tradable {
                    (true, true)
                } else {
                    let vol_ok = vol_row_opt
                        .and_then(|vr| vr.get(i).copied())
                        .is_none_or(|v| v.is_finite() && v > 0.0);
                    let trad_ok = trad_row_opt
                        .and_then(|tr| tr.get(i).copied())
                        .is_none_or(|v| !v.is_finite() || v != 0.0);
                    let susp_ok = susp_row_opt
                        .and_then(|sr| sr.get(i).copied())
                        .is_none_or(|v| !v.is_finite() || v == 0.0);
                    let base_ok = vol_ok && trad_ok && susp_ok;
                    if !base_ok {
                        (false, false)
                    } else if eff_limit_rule == alfars_lab::t2_weights::LimitRule::None {
                        (true, true)
                    } else {
                        let col_up = up_row_opt
                            .and_then(|ur| ur.get(i).copied())
                            .is_some_and(|u| u.is_finite() && u > 0.0 && px >= u - 1e-6);
                        let col_dn = dn_row_opt
                            .and_then(|dr| dr.get(i).copied())
                            .is_some_and(|d| d.is_finite() && d > 0.0 && px <= d + 1e-6);
                        let (pit_up, pit_dn) = if !col_up && !col_dn {
                            let pc = px_prev.get(i).copied().unwrap_or(0.0);
                            if pc.is_finite() && pc > 0.0 {
                                let thresholds = match eff_limit_rule {
                                    alfars_lab::t2_weights::LimitRule::CnCbPit => {
                                        if exec_ymd >= 20_220_801 {
                                            Some((1.198, 0.802))
                                        } else {
                                            None
                                        }
                                    }
                                    alfars_lab::t2_weights::LimitRule::CnAsharePit => {
                                        let sym =
                                            canon_symbols.get(i).map(String::as_str).unwrap_or("");
                                        Some(ashare_limit_thresholds(sym, exec_ymd))
                                    }
                                    _ => None,
                                };
                                if let Some((up_th, dn_th)) = thresholds {
                                    let is_up = if exec_field == "vwap" {
                                        low_row_opt
                                            .and_then(|lr| lr.get(i).copied())
                                            .filter(|v| v.is_finite() && *v > 0.0)
                                            .unwrap_or(px)
                                            >= pc * up_th
                                    } else {
                                        px >= pc * up_th
                                    };
                                    let is_dn = if exec_field == "vwap" {
                                        high_row_opt
                                            .and_then(|hr| hr.get(i).copied())
                                            .filter(|v| v.is_finite() && *v > 0.0)
                                            .unwrap_or(px)
                                            <= pc * dn_th
                                    } else {
                                        px <= pc * dn_th
                                    };
                                    (is_up, is_dn)
                                } else {
                                    (false, false)
                                }
                            } else {
                                (false, false)
                            }
                        } else {
                            (false, false)
                        };
                        (!(col_up || pit_up), !(col_dn || pit_dn))
                    }
                };
                if let Some(slot) = can_buy.get_mut(i) {
                    *slot = cb;
                }
                if let Some(slot) = can_sell.get_mut(i) {
                    *slot = cs;
                }
                let lvc = last_valid_close.get(i).copied().unwrap_or(f64::NAN);
                let mark_px = if px_ok {
                    px
                } else if lvc.is_finite() && lvc > 0.0 {
                    lvc
                } else {
                    0.0
                };
                let sh = shares.get(i).copied().unwrap_or(0.0);
                if sh.abs() > 1e-12 && mark_px > 0.0 {
                    exec_pos_val += sh * mark_px * mult_at(i);
                }
            }
            let exec_eq_raw = cash + exec_pos_val;
            if day_allow_short && exec_eq_raw <= 0.0 {
                // AF-114 bankruptcy / equity floor parity with `alfars-executor::nav_account`:
                // triggered intraday before rebalance.
                bankrupt = true;
                shares.fill(0.0);
                held_contract.fill(None);
                cash = 0.0;
                0.0
            } else {
                let exec_eq = exec_eq_raw.max(1e-12);

                let mut target_vals = vec![0.0_f64; n_syms];
                for (i, (((&px, &sh), &day_tw), tv_dst)) in exec_px_slice
                    .iter()
                    .zip(shares.iter())
                    .zip(day_target_w.iter())
                    .zip(target_vals.iter_mut())
                    .enumerate()
                {
                    let cur_val = if px.is_finite() && px > 0.0 {
                        sh * px * mult_at(i)
                    } else {
                        0.0
                    };
                    let cur_w = cur_val / exec_eq;
                    let tgt_w = if day_allow_short {
                        day_tw
                    } else {
                        day_tw.max(0.0)
                    };
                    if exec_spec.min_trade_delta > 0.0
                        && tgt_w.abs() > 1e-12
                        && (tgt_w - cur_w).abs() < exec_spec.min_trade_delta
                    {
                        *tv_dst = cur_val;
                    } else {
                        *tv_dst = tgt_w * exec_eq;
                    }
                }

                let max_vals: Option<Vec<f64>> = day_caps.as_ref().map(|caps| {
                    caps.iter()
                        .map(|&c| {
                            if c.is_finite() {
                                (c.max(0.0)) * exec_eq
                            } else {
                                f64::INFINITY
                            }
                        })
                        .collect()
                });

                let cost_t = daily_costs
                    .as_ref()
                    .and_then(|dc| dc.get(t_exec))
                    .copied()
                    .unwrap_or(base_cost);
                let buy_rate = cost_t.buy_fee + cost_t.buy_slippage;
                let sell_rate = cost_t.sell_fee + cost_t.sell_slippage;
                let split = alfars_lab::resolve_commission_and_extra_rates(
                    exec_date.date(),
                    &base_cost,
                    fee_schedule_val,
                    None,
                    None,
                );
                let fee_split = PpFeeSplit {
                    buy_comm: split.buy_commission_rate,
                    sell_comm: split.sell_commission_rate,
                    buy_extra: split.buy_extra_rate,
                    sell_extra: split.sell_extra_rate,
                    min_commission: exec_spec.min_commission,
                    slippage_model,
                };

                let unit_px: Vec<f64> = exec_px_slice
                    .iter()
                    .enumerate()
                    .map(|(i, &px)| px * mult_at(i))
                    .collect();

                if let Some(ref idx) = intraday_index {
                    let buy_stat_extra =
                        (split.buy_extra_rate - base_cost.buy_slippage.max(0.0)).max(0.0);
                    let sell_stat_extra =
                        (split.sell_extra_rate - base_cost.sell_slippage.max(0.0)).max(0.0);
                    let day_res =
                    alfars_lab::pseudo_prod_intraday::execute_intraday_rebalance_step_with_options(
                        idx,
                        alfars_lab::pseudo_prod_intraday::IntradayDayExecutionRequest {
                            exec_date: exec_date.date(),
                            symbols: &canon_symbols,
                            shares: &mut shares,
                            cash,
                            target_vals: &target_vals,
                            fallback_exec_px: exec_px_slice,
                            can_buy: &can_buy,
                            can_sell: &can_sell,
                            buy_fee_rate: cost_t.buy_fee,
                            sell_fee_rate: cost_t.sell_fee,
                            lot_size: eff_lot_size.map(|l| l as f64),
                            lot_rounding: lot_rounding_policy,
                            sell_before_buy,
                            max_vals: max_vals.as_deref(),
                            exec_field,
                        },
                        alfars_lab::pseudo_prod_intraday::IntradayStepOptions {
                            allow_short: day_allow_short,
                            contract_multipliers: mult_vec.as_deref(),
                            min_commission: exec_spec.min_commission,
                            buy_commission_rate: Some(split.buy_commission_rate),
                            sell_commission_rate: Some(split.sell_commission_rate),
                            buy_extra_rate: buy_stat_extra,
                            sell_extra_rate: sell_stat_extra,
                            routing_symbols: day_routing,
                            held_contract: day_routing.map(|_| held_contract.as_mut_slice()),
                        },
                    )
                    .map_err(map_intraday_err)?;
                    cash = day_res.new_cash;
                    if let Some(ref mut acc) = intraday_attr {
                        alfars_lab::pseudo_prod_intraday::merge_attribution(
                            acc,
                            &day_res.attribution,
                        );
                    }
                    day_res.total_traded_notional
                } else if day_allow_short {
                    if let Some(lot) = eff_lot_size {
                        let (new_cash, traded) = settle_signed_lot_pp(
                            &mut shares,
                            &unit_px,
                            &target_vals,
                            &can_buy,
                            &can_sell,
                            cash,
                            fee_split,
                            lot,
                            adv_row_opt,
                            lot_rounding_policy,
                        );
                        cash = new_cash;
                        traded
                    } else {
                        let mut old_vals = vec![0.0_f64; n_syms];
                        for ((&upx, &sh), ov_dst) in
                            unit_px.iter().zip(shares.iter()).zip(old_vals.iter_mut())
                        {
                            if upx.is_finite() && upx > 0.0 && sh.abs() > 1e-12 {
                                *ov_dst = sh * upx;
                            }
                        }
                        let (new_cash, traded) = settle_signed_continuous_pp(
                            &mut shares,
                            &unit_px,
                            &old_vals,
                            &target_vals,
                            &can_buy,
                            &can_sell,
                            cash,
                            fee_split,
                            adv_row_opt,
                        );
                        cash = new_cash;
                        traded
                    }
                } else if let Some(lot) = eff_lot_size {
                    if exec_spec.min_commission > 0.0 {
                        let (new_cash, traded) = settle_long_only_lot_with_min_comm(
                            &mut shares,
                            &unit_px,
                            &target_vals,
                            &can_buy,
                            &can_sell,
                            cash,
                            fee_split,
                            lot,
                            adv_row_opt,
                            lot_rounding_policy,
                            max_vals.as_deref(),
                            sell_before_buy,
                        );
                        cash = new_cash;
                        traded
                    } else if sell_before_buy {
                        let settled = alfars_executor::settle_lot_rebalance_step(
                            &mut shares,
                            &unit_px,
                            &target_vals,
                            &can_buy,
                            &can_sell,
                            cash,
                            buy_rate,
                            sell_rate,
                            lot,
                            adv_row_opt,
                            slippage_model,
                            lot_rounding_policy,
                            max_vals.as_deref(),
                        );
                        cash = settled.new_cash;
                        settled.total_traded
                    } else {
                        let no_flags = vec![false; n_syms];
                        let buy_phase = alfars_executor::settle_lot_rebalance_step(
                            &mut shares,
                            &unit_px,
                            &target_vals,
                            &can_buy,
                            &no_flags,
                            cash,
                            buy_rate,
                            sell_rate,
                            lot,
                            adv_row_opt,
                            slippage_model,
                            lot_rounding_policy,
                            max_vals.as_deref(),
                        );
                        let sell_phase = alfars_executor::settle_lot_rebalance_step(
                            &mut shares,
                            &unit_px,
                            &target_vals,
                            &no_flags,
                            &can_sell,
                            buy_phase.new_cash,
                            buy_rate,
                            sell_rate,
                            lot,
                            adv_row_opt,
                            slippage_model,
                            lot_rounding_policy,
                            max_vals.as_deref(),
                        );
                        cash = sell_phase.new_cash;
                        buy_phase.total_traded + sell_phase.total_traded
                    }
                } else {
                    let mut old_vals = vec![0.0_f64; n_syms];
                    for ((&upx, &sh), ov_dst) in
                        unit_px.iter().zip(shares.iter()).zip(old_vals.iter_mut())
                    {
                        if upx.is_finite() && upx > 0.0 && sh > 1e-12 {
                            *ov_dst = sh * upx;
                        }
                    }
                    if exec_spec.min_commission > 0.0 {
                        let (new_cash, traded) = settle_long_only_continuous_with_min_comm(
                            &mut shares,
                            &unit_px,
                            &old_vals,
                            &target_vals,
                            &can_buy,
                            &can_sell,
                            cash,
                            fee_split,
                            adv_row_opt,
                            sell_before_buy,
                        );
                        cash = new_cash;
                        traded
                    } else {
                        let (new_vals, new_cash, total_traded) = if sell_before_buy {
                            let settled = alfars_executor::settle_continuous_rebalance(
                                &old_vals,
                                &target_vals,
                                &can_buy,
                                &can_sell,
                                cash,
                                buy_rate,
                                sell_rate,
                                adv_row_opt,
                                slippage_model,
                            );
                            (settled.new_vals, settled.new_cash, settled.total_traded)
                        } else {
                            settle_continuous_buy_then_sell(
                                &old_vals,
                                &target_vals,
                                &can_buy,
                                &can_sell,
                                cash,
                                buy_rate,
                                sell_rate,
                                adv_row_opt,
                                slippage_model,
                            )
                        };
                        for ((&upx, &nv), sh_dst) in
                            unit_px.iter().zip(new_vals.iter()).zip(shares.iter_mut())
                        {
                            if upx.is_finite() && upx > 0.0 {
                                *sh_dst = (nv / upx).max(0.0);
                            }
                        }
                        cash = new_cash;
                        total_traded
                    }
                }
            }
        };

        let tv_2way = if prev_nav > 1e-12 {
            traded_notional / prev_nav
        } else {
            0.0
        };
        let tv_1way = 0.5 * tv_2way;

        // Step 4: Mark to market at `close[t_exec]` (preserving signed shares & contract multipliers).
        let close_t_slice = close_mat
            .get(exec_off..exec_off + n_syms)
            .ok_or_else(|| PyRuntimeError::new_err("run_pseudo_prod close row out of bounds"))?;
        let mut eod_pos_val = 0.0_f64;
        let mut mtm_px = vec![0.0_f64; n_syms];
        for (i, (((&c, lvc), mtm_dst), &sh)) in close_t_slice
            .iter()
            .zip(last_valid_close.iter_mut())
            .zip(mtm_px.iter_mut())
            .zip(shares.iter())
            .enumerate()
        {
            let p = if c.is_finite() && c > 0.0 {
                *lvc = c;
                c
            } else if lvc.is_finite() && *lvc > 0.0 {
                *lvc
            } else {
                0.0
            };
            *mtm_dst = p;
            if sh.abs() > 1e-12 && p > 0.0 {
                eod_pos_val += sh * p * mult_at(i);
            }
        }
        let mut eod_nav = if bankrupt { 0.0 } else { cash + eod_pos_val };
        if !bankrupt && day_allow_short && eod_nav <= 0.0 {
            // AF-114 bankruptcy / equity floor at EOD: freeze NAV at 0.0 and liquidate/halt.
            bankrupt = true;
            shares.fill(0.0);
            held_contract.fill(None);
            cash = 0.0;
            eod_nav = 0.0;
        }
        let daily_ret = if bankrupt {
            if prev_nav > 1e-12 { -1.0 } else { 0.0 }
        } else if prev_nav > 1e-12 {
            eod_nav / prev_nav - 1.0
        } else {
            0.0
        };
        let cash_ratio_t = if bankrupt {
            0.0
        } else if eod_nav.abs() > 1e-12 {
            cash / eod_nav
        } else {
            1.0
        };

        out_dates.push(exec_date_str);
        out_nav.push(eod_nav);
        out_daily_returns.push(daily_ret);
        out_cash.push(cash);
        out_cash_ratio.push(cash_ratio_t);
        out_turnover_1way.push(tv_1way);
        out_turnover_2way.push(tv_2way);
        for (i, (&sh, &p)) in shares.iter().zip(mtm_px.iter()).enumerate() {
            let rw = if !bankrupt && eod_nav.abs() > 1e-12 && sh.abs() > 1e-12 && p > 0.0 {
                (sh * p * mult_at(i)) / eod_nav
            } else {
                0.0
            };
            out_realized_weights.push(rw);
        }
        out_target_weights.extend_from_slice(&day_target_w);
        out_signals.extend_from_slice(&day_signal);
        out_solver_statuses.push(day_status);

        prev_nav = eod_nav;
    }

    // Populate AF-125 session-level target-weight cache on cache miss (only when eligible).
    if cached_targets.is_none()
        && let Some(key) = cache_key
    {
        pseudo_prod_cache_put(
            key,
            Arc::new(PseudoProdTargetCacheEntry {
                symbols: canon_symbols.clone(),
                signals: out_signals.clone(),
                target_weights: out_target_weights.clone(),
                solver_statuses: out_solver_statuses.clone(),
                day_caps: cache_day_caps,
            }),
        );
    }

    // 6. Summarize trajectory using single-source-of-truth backtest KPI engine.
    let n_days = out_dates.len();
    let bt_sum = alfars_lab::t2_weights::summarize_backtest_series(
        initial_cash,
        0,
        &out_daily_returns,
        &out_nav,
        &out_turnover_2way,
        true,
    );
    let avg_daily_turnover_1way = if n_days > 0 {
        out_turnover_1way.iter().sum::<f64>() / (n_days as f64)
    } else {
        0.0
    };
    let avg_cash_ratio = if n_days > 0 {
        out_cash_ratio.iter().sum::<f64>() / (n_days as f64)
    } else {
        0.0
    };
    let final_nav = out_nav.last().copied().unwrap_or(initial_cash);

    Ok(PyPseudoProdResult {
        dates: out_dates,
        symbols: canon_symbols,
        matching: matching.to_string(),
        initial_cash,
        nav: out_nav,
        daily_returns: out_daily_returns,
        cash: out_cash,
        cash_ratio: out_cash_ratio,
        turnover_1way: out_turnover_1way,
        realized_weights: out_realized_weights,
        target_weights: out_target_weights,
        signals: out_signals,
        solver_statuses: out_solver_statuses,
        summary_data: PseudoProdSummaryData {
            total_return: bt_sum.total_return,
            ann_return: bt_sum.ann_return,
            ann_vol: bt_sum.ann_vol,
            sharpe: bt_sum.sharpe,
            max_drawdown: bt_sum.max_drawdown,
            avg_daily_turnover_1way,
            final_nav,
            avg_cash_ratio,
            n_days,
            intraday_attribution: intraday_attr,
        },
    })
}

/// Matrix-vs-Pseudo-Prod parity auditor (`AF-102`).
///
/// Runs `run_pipeline_for_lab` (Matrix) over `fit_window` + `window` and
/// `run_pseudo_prod_for_lab` (`matching="bar"`) over the same windows, returning
/// `pp.compare_matrix(matrix_run)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn audit_parity_for_lab<'py>(
    py: Python<'py>,
    lab: &Bound<'py, PyAny>,
    pipeline: &Bound<'py, PyAny>,
    fit_window: Option<&Bound<'py, PyAny>>,
    window: Option<&Bound<'py, PyAny>>,
    initial_cash: f64,
    lot_rounding: Option<&str>,
    sell_before_buy: bool,
    refit_mode: &str,
    execution: Option<&Bound<'py, PyAny>>,
    max_threads: Option<usize>,
) -> PyResult<Py<PyAny>> {
    // If an execution or lot_rounding override was supplied on a Pipeline, align Matrix run
    // with the same ExecutionSpec / lot_rounding policy (`AF-152`).
    if let Some(lr) = lot_rounding {
        let _ = parse_lot_rounding_local(lr)?;
    }
    let aligned_pipe_bound: Option<Bound<'py, PyPipeline>> = if let Ok(p_ref) =
        pipeline.extract::<PyRef<'_, PyPipeline>>()
        && (execution.is_some_and(|e| !e.is_none()) || lot_rounding.is_some())
    {
        let mut p_clone = p_ref.clone();
        if let Some(e_obj) = execution
            && !e_obj.is_none()
        {
            let e_ref = e_obj.extract::<PyRef<'_, PyExecutionSpec>>().map_err(|_| {
                PyTypeError::new_err(format!(
                    "execution must be an ExecutionSpec or None (got {})",
                    py_type_name(e_obj)
                ))
            })?;
            p_clone.spec.execution = Some(e_ref.inner.clone());
        }
        if let Some(lr) = lot_rounding
            && let Some(ref mut ex) = p_clone.spec.execution
        {
            ex.lot_rounding = lr.to_string();
        }
        Some(Bound::new(py, p_clone)?)
    } else {
        None
    };

    let matrix_pipe_obj: &Bound<'py, PyAny> = match &aligned_pipe_bound {
        Some(b) => b.as_any(),
        None => pipeline,
    };

    let matrix_run = run_pipeline_for_lab(
        py,
        lab,
        matrix_pipe_obj,
        fit_window,
        window,
        max_threads,
        true,
    )?;
    let pp = run_pseudo_prod_for_lab(
        py,
        lab,
        pipeline,
        fit_window,
        window,
        initial_cash,
        "bar",
        None,
        lot_rounding,
        sell_before_buy,
        refit_mode,
        execution,
        None,
    )?;
    let matrix_run_py = Bound::new(py, matrix_run)?;
    pp.compare_matrix(py, matrix_run_py.as_any(), 1e-6, 1e-3, 0.05)
}
