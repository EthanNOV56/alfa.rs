//! Native Rust PyO3 surface for declarative research pipelines, physical
//! future-truncation PIT auditing, multi-pipeline batch comparisons, live
//! inference (`lag_sessions = 0`), and chronological pseudo-production replay
//! (`LinearSpec`, `LgbmSpec`, `OnlineExpertSpec`, `BlendSpec`, `Pipeline`,
//! `PipelineRun`, `PipelineComparison`, `LivePrediction`, `PseudoProdResult`,
//! `TruncationAuditReport`).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use arrow::array::{ArrayRef, Float64Array, StringArray};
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
use alfars_data::panel::dataspec::UniverseSpec;
use alfars_data::storage::parquet_filter::{
    filter_calendar_parquet_physically, filter_parquet_physically,
};
use alfars_lab::pipeline::runner::{
    ExternalFactorPanel, FunnelRow, LGBM_MONOTONE_KEY, PipelineBookConfig, PipelineLiveOptions,
    PipelineModelOutput, PipelineRunOptions, PipelineRunner, PipelineSignalOutput,
    PseudoProdCacheContext, PseudoProdOutcome, PseudoProdRequest, RawMatrix, RoutingTableInput,
    TruncationViolation, compare_aligned_matrices_detailed, compare_callback_matrices_strict,
    compare_universe_matrices_detailed, default_online_expert_pipeline_spec,
    effective_pipeline_factors, eval_lagged_factors_batch, eval_universe_mask_raw,
    extract_lgbm_spec_monotone, is_alpha_free_risk_solver, parse_lot_rounding, update_per_key_max,
    validate_lgbm_spec_monotone_af109, validate_online_expert_spec,
};
use alfars_lab::pipeline::{
    BlendSpec, BlendWeights, LgbmSpec, LinearSpec, ModelSpec, OnlineExpertPipelineSpec,
    PipelineSpec, TruncationAuditReport, TruncationAuditRow, UniverseSpecDto,
    canonical_json_string, canonical_sha256_prefix16,
};
use alfars_strat::{
    LiveRefitMode, ParsedMonotoneConstraints, monotone_to_json_value,
    parse_monotone_from_json_value,
};

use super::LookaheadError;
use super::arrow_bridge::{record_batch_to_pandas, record_batch_to_polars};
use super::conversions::{
    OptArg, explicit_report_to_py_dict, lab_err, normalize_naive_date,
    parse_monotone_constraints_arg, parse_window_pair, unwrap_eval_many_envelope,
};
use super::dataspec::PyUniverseSpec;
use super::factor::PyFactor;
use super::lab::{PyLab, checked_lab};
use super::lab_backtest::default_fee_for_schedule;
use super::lab_direct::{InMemoryLabState, clone_truncated_in_memory_impl};
use super::opt_spec::{PyBookSpec, PyOptResult};
use super::reports::{PyBacktestComparison, PyExecutionSpec, new_backtest_result_from_mapping};
use super::strat::{PyStratLgbmResearch, PyStratLinearResearch, PyStratPreview};
use super::trial_ledger::build_scope_key;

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
    #[getter]
    fn fingerprint(&self) -> String {
        self.inner.fingerprint()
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

fn parse_monotone_py(val: &Value) -> PyResult<Option<ParsedMonotoneConstraints>> {
    parse_monotone_from_json_value(val)
        .map_err(alfars_lab::LabError::Strat)
        .map_err(lab_err)
}

fn extract_lgbm_monotone_py(lg: &LgbmSpec) -> PyResult<Option<ParsedMonotoneConstraints>> {
    extract_lgbm_spec_monotone(lg).map_err(lab_err)
}

fn monotone_arg_to_parsed(
    mc_map: Option<BTreeMap<String, i8>>,
    mc_vec: Option<Vec<i8>>,
) -> Option<ParsedMonotoneConstraints> {
    if let Some(map) = mc_map {
        Some(ParsedMonotoneConstraints::Named(map))
    } else {
        mc_vec.map(ParsedMonotoneConstraints::Positional)
    }
}

fn validate_lgbm_monotone_py(lg: &LgbmSpec, context: &str) -> PyResult<()> {
    validate_lgbm_spec_monotone_af109(lg, context).map_err(lab_err)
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
                } else if let Some(parsed) = parse_monotone_py(&inner_mc)? {
                    next.insert(
                        LGBM_MONOTONE_KEY.to_string(),
                        monotone_to_json_value(&parsed),
                    );
                } else {
                    next.remove(LGBM_MONOTONE_KEY);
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
                if let Some(parsed) = monotone_arg_to_parsed(mm, mv) {
                    let mut map = spec.lgbm_params.take().unwrap_or_default();
                    if map.get(LGBM_MONOTONE_KEY).is_some_and(|v| !v.is_null()) {
                        return Err(PyValueError::new_err(
                            "pass monotone_constraints either via monotone_constraints= or lgbm_params['monotone_constraints'], not both",
                        ));
                    }
                    map.insert(
                        LGBM_MONOTONE_KEY.to_string(),
                        monotone_to_json_value(&parsed),
                    );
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
        let parsed_arg = monotone_arg_to_parsed(mc_map, mc_vec);
        if let Some(existing) = params_map.get(LGBM_MONOTONE_KEY).cloned() {
            if existing.is_null() {
                params_map.remove(LGBM_MONOTONE_KEY);
            } else if parsed_arg.is_some() {
                return Err(PyValueError::new_err(
                    "pass monotone_constraints either via monotone_constraints= or lgbm_params['monotone_constraints'], not both",
                ));
            } else if let Some(parsed) = parse_monotone_py(&existing)? {
                params_map.insert(
                    LGBM_MONOTONE_KEY.to_string(),
                    monotone_to_json_value(&parsed),
                );
            } else {
                params_map.remove(LGBM_MONOTONE_KEY);
            }
        }
        if let Some(parsed) = parsed_arg {
            params_map.insert(
                LGBM_MONOTONE_KEY.to_string(),
                monotone_to_json_value(&parsed),
            );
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
        match extract_lgbm_monotone_py(&self.inner)? {
            Some(ParsedMonotoneConstraints::Named(map)) => {
                let d = PyDict::new(py);
                for (k, v) in map {
                    d.set_item(k, v)?;
                }
                Ok(d.into_any())
            }
            Some(ParsedMonotoneConstraints::Positional(vec)) => {
                Ok(PyTuple::new(py, vec)?.into_any())
            }
            None => Ok(py.None().into_bound(py)),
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
        match extract_lgbm_monotone_py(&self.inner)? {
            Some(ParsedMonotoneConstraints::Named(map)) => {
                let md = PyDict::new(py);
                for (k, v) in map {
                    md.set_item(k, v)?;
                }
                d.set_item("monotone_constraints", md)?;
            }
            Some(ParsedMonotoneConstraints::Positional(vec)) => {
                d.set_item("monotone_constraints", PyList::new(py, vec)?)?;
            }
            None => {
                d.set_item("monotone_constraints", py.None())?;
            }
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

fn validate_online_expert_py(spec: &OnlineExpertPipelineSpec) -> PyResult<()> {
    validate_online_expert_spec(spec).map_err(lab_err)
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
        validate_online_expert_py(&inner)?;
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
        validate_online_expert_py(&spec)?;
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
    pub(crate) panel: ExternalFactorPanel,
}

fn build_external_factor_entry(pf: &PyFactor, name: &str) -> PyResult<ExternalFactorEntry> {
    let panel = ExternalFactorPanel::from_factor_record(pf.inner.clone(), pf.symbols.clone(), name)
        .map_err(lab_err)?;
    Ok(ExternalFactorEntry {
        factor: pf.clone(),
        panel,
    })
}

fn book_spec_to_config(opt: &PyBookSpec) -> PipelineBookConfig {
    PipelineBookConfig {
        spec: opt.inner.clone(),
        extras: opt.extras.clone(),
    }
}

fn external_factor_panels(
    entries: &BTreeMap<String, ExternalFactorEntry>,
) -> BTreeMap<String, ExternalFactorPanel> {
    entries
        .iter()
        .map(|(k, v)| (k.clone(), v.panel.clone()))
        .collect()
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
                    validate_lgbm_monotone_py(&lgb.inner, &format!("Pipeline models[{k:?}]"))?;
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
        let opt_cfg_check = opt_spec.as_ref().map(book_spec_to_config);
        let alpha_free_ok = !has_models && is_alpha_free_risk_solver(opt_cfg_check.as_ref());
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
                let placeholder = format!("__external_factor__:{}", entry.panel.digest);
                external_factor_hashes.insert(k.clone(), entry.panel.digest.clone());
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
        turnover_1way: avg_daily_turnover_1way,
        net_profit: total_return,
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
        turnover_1way: avg_daily_turnover_1way,
        net_profit: total_return,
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
        let run_bt =
            |spec: alfars_lab::execution::reports::ExecutionSpec| -> PyResult<Bound<'py, PyAny>> {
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
                rows.iter().map(|r| r.turnover_1way),
            )),
            Arc::new(Float64Array::from_iter(rows.iter().map(|r| r.net_profit))),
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

fn extract_matrix_with_axes(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<RawMatrix> {
    // Fast path: OptResult directly from Rust memory (zero NumPy copy).
    if let Ok(opt) = obj.extract::<PyRef<'_, PyOptResult>>() {
        let dates = opt
            .inner
            .dates
            .iter()
            .map(super::conversions::fmt_trading_day)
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
            .map(super::conversions::fmt_trading_day)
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

fn pipeline_lab_err(err: alfars_lab::LabError) -> PyErr {
    match err {
        alfars_lab::LabError::ResourceLimit { detail } => {
            pyo3::exceptions::PyMemoryError::new_err(detail)
        }
        other => lab_err(other),
    }
}

fn expr_to_pipeline_spec(expr: String) -> PipelineSpec {
    PipelineSpec {
        name: None,
        mask: None,
        universes: Vec::new(),
        factors: vec![("signal".to_string(), expr)],
        external_factor_hashes: BTreeMap::new(),
        models: None,
        blend: None,
        optimizer_json: None,
        execution: None,
    }
}

fn eval_universe_mask_raw_direct(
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
        let mut lab = checked_lab(&inner)?;
        eval_universe_mask_raw(&mut lab, &name_owned).map_err(pipeline_lab_err)
    })
}

fn opt_window_to_naive_pair(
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

fn opt_window_to_iso_pair(
    win: Option<&Bound<'_, PyAny>>,
    arg: &str,
) -> PyResult<Option<(String, String)>> {
    Ok(opt_window_to_naive_pair(win, arg)?.map(|(s, e)| {
        (
            s.format("%Y-%m-%d").to_string(),
            e.format("%Y-%m-%d").to_string(),
        )
    }))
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
    precomputed_factors: Option<&HashMap<(Option<String>, String), alfars_lab::FactorValueRecord>>,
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

    let fit_win_nd = opt_window_to_naive_pair(fit_window, "fit_window")?;
    let inf_win_nd = opt_window_to_naive_pair(inference_window, "inference_window")?;
    let fit_win_iso = fit_win_nd.map(|(s, e)| {
        (
            s.format("%Y-%m-%d").to_string(),
            e.format("%Y-%m-%d").to_string(),
        )
    });
    let inf_win_iso = inf_win_nd.map(|(s, e)| {
        (
            s.format("%Y-%m-%d").to_string(),
            e.format("%Y-%m-%d").to_string(),
        )
    });

    // 1. Register pipeline universes on the Python Lab wrapper so `PyLab.session.universe_specs`
    //    stays synchronized with the underlying `AlfarsLab` registry.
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

    // 2. Resolve effective mask & optional BookSpec mask propagation (supporting both str and
    //    Factor default masks on Python `PyLab`).
    let default_mask_py = lab.getattr("default_mask")?;
    let default_mask_str: Option<String> = default_mask_py
        .extract::<String>()
        .ok()
        .filter(|s| !s.is_empty());
    let eff_mask_py: Bound<'_, PyAny> = match &pipeline_clone.spec.mask {
        Some(m) => m.as_str().into_pyobject(py)?.into_any(),
        None => default_mask_py,
    };
    let opt_cfg: Option<PipelineBookConfig> = match &pipeline_clone.optimizer {
        Some(opt_spec) => {
            let has_mask =
                opt_spec.inner.mask_expr.is_some() || opt_spec.extras.mask_plane.is_some();
            let eff_opt = if !has_mask && !eff_mask_py.is_none() {
                opt_spec.with_mask(Some(&eff_mask_py))?
            } else {
                opt_spec.clone()
            };
            Some(book_spec_to_config(&eff_opt))
        }
        None => None,
    };

    let py_lab_ref = lab.extract::<PyRef<'_, PyLab>>()?;
    let inner_arc = Arc::clone(&py_lab_ref.inner);
    let record_ledger_active = checked_lab(&inner_arc)
        .map(|g| g.trial_ledger_mode() == alfars_lab::TrialLedgerMode::Record)
        .unwrap_or(false);
    drop(py_lab_ref);

    let fingerprint_override = if run_backtest && record_ledger_active {
        Some(pipeline_clone.fingerprint(py)?)
    } else {
        pipeline_clone.fingerprint(py).ok()
    };

    let run_opts = PipelineRunOptions {
        fit_window: fit_win_nd,
        inference_window: inf_win_nd,
        optimizer: opt_cfg,
        external_factors: external_factor_panels(&pipeline_clone.external_factors),
        default_mask: default_mask_str,
        max_threads,
        run_backtest,
        closed_loop_backtest: false,
        precomputed_factors: precomputed_factors.cloned(),
        strategy_name_override: strategy_name_override.map(ToString::to_string),
        record_trial_ledger: true,
        fingerprint_override,
    };

    // 3. Delegate complete multi-stage orchestration to pure-Rust `PipelineRunner::run` GIL-free.
    let spec_for_run = pipeline_clone.spec.clone();
    let (outcome, factor_syms, model_syms, signal_syms) = py.detach(move || {
        let mut guard = checked_lab(&inner_arc)?;
        let out =
            PipelineRunner::run(&mut guard, &spec_for_run, &run_opts).map_err(pipeline_lab_err)?;
        let f_syms: Vec<Option<Vec<String>>> = out
            .factors
            .iter()
            .map(|(_, rec)| {
                alfars_lab::execution::t2_weights::resolve_symbols(&guard, rec.instruments()).ok()
            })
            .collect();
        let m_syms: Vec<Option<Vec<String>>> = out
            .models
            .iter()
            .map(|(_, m)| match m {
                PipelineModelOutput::Linear(r) => {
                    alfars_lab::execution::t2_weights::resolve_symbols(
                        &guard,
                        &r.baseline().signal.instruments,
                    )
                    .ok()
                }
                PipelineModelOutput::Lgbm(r) => alfars_lab::execution::t2_weights::resolve_symbols(
                    &guard,
                    &r.baseline().signal.instruments,
                )
                .ok(),
                PipelineModelOutput::OnlineExpert(r) => {
                    alfars_lab::execution::t2_weights::resolve_symbols(&guard, r.instruments()).ok()
                }
            })
            .collect();
        let s_syms: Option<Vec<String>> = match &out.signal {
            PipelineSignalOutput::SingleModel(_) => None,
            PipelineSignalOutput::Factor(rec) => {
                alfars_lab::execution::t2_weights::resolve_symbols(&guard, rec.instruments()).ok()
            }
            PipelineSignalOutput::Preview(prev) => {
                alfars_lab::execution::t2_weights::resolve_symbols(&guard, &prev.signal.instruments)
                    .ok()
            }
        };
        Ok::<_, PyErr>((out, f_syms, m_syms, s_syms))
    })?;

    // 4. Wrap pure-Rust outputs into Python surface classes.
    let factors_dict = PyDict::new(py);
    for ((k, rec), syms) in outcome.factors.into_iter().zip(factor_syms) {
        factors_dict.set_item(
            k,
            Bound::new(
                py,
                PyFactor {
                    inner: rec,
                    symbols: syms,
                },
            )?,
        )?;
    }
    let n_factors = factors_dict.len();

    let models_out = PyDict::new(py);
    let mut model_py_objs: Vec<Py<PyAny>> = Vec::with_capacity(outcome.models.len());
    for ((m_name, m_out), syms) in outcome.models.into_iter().zip(model_syms) {
        let obj: Bound<'_, PyAny> = match m_out {
            PipelineModelOutput::Linear(r) => Bound::new(
                py,
                PyStratLinearResearch {
                    inner: *r,
                    symbols: syms,
                },
            )?
            .into_any(),
            PipelineModelOutput::Lgbm(r) => Bound::new(
                py,
                PyStratLgbmResearch {
                    inner: *r,
                    symbols: syms,
                },
            )?
            .into_any(),
            PipelineModelOutput::OnlineExpert(r) => Bound::new(
                py,
                super::ns::PyOnlineExpertResult {
                    inner: *r,
                    symbols: syms,
                },
            )?
            .into_any(),
        };
        models_out.set_item(m_name, &obj)?;
        model_py_objs.push(obj.unbind());
    }
    let n_models = models_out.len();

    let signal: Py<PyAny> = match outcome.signal {
        PipelineSignalOutput::SingleModel(idx) => model_py_objs
            .get(idx)
            .ok_or_else(|| PyRuntimeError::new_err("missing single model signal"))?
            .clone_ref(py),
        PipelineSignalOutput::Factor(rec) => Bound::new(
            py,
            PyFactor {
                inner: *rec,
                symbols: signal_syms,
            },
        )?
        .into_any()
        .unbind(),
        PipelineSignalOutput::Preview(prev) => Bound::new(
            py,
            PyStratPreview {
                inner: *prev,
                symbols: signal_syms,
            },
        )?
        .into_any()
        .unbind(),
    };

    let is_opt_long_only = outcome.opt.as_ref().is_some_and(|o| o.mode == "long_only");
    let has_opt = outcome.opt.is_some();
    let opt_py: Py<PyAny> = match outcome.opt {
        Some(opt) => Bound::new(py, PyOptResult { inner: opt })?
            .into_any()
            .unbind(),
        None => py.None(),
    };

    let has_backtest = outcome.backtest.is_some();
    let bt_py: Py<PyAny> = match (outcome.backtest, pipeline_clone.spec.execution.as_ref()) {
        (Some(report), Some(exec_spec)) => {
            let eff_lot_size = exec_spec.lot_size.filter(|&v| v > 0);
            let eff_sizing = exec_spec.sizing.as_deref().unwrap_or(
                if is_opt_long_only
                    || eff_lot_size.is_some()
                    || exec_spec.slippage_model != "flat"
                    || exec_spec.min_commission > 0.0
                {
                    "nav"
                } else {
                    "booksize"
                },
            );
            let compound = eff_sizing == "nav";
            let raw = explicit_report_to_py_dict(py, &report)?;
            new_backtest_result_from_mapping(py, raw.bind(py), None, exec_spec.booksize, compound)?
                .into_any()
                .unbind()
        }
        _ => py.None(),
    };

    let pipeline_py: Py<PyPipeline> = pipeline_obj.cast::<PyPipeline>()?.clone().unbind();
    Ok(PyPipelineRun {
        pipeline: pipeline_py,
        factors: factors_dict.into_any().unbind(),
        models: models_out.into_any().unbind(),
        signal,
        opt: opt_py,
        backtest: bt_py,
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
/// once in pure Rust (`eval_lagged_factors_batch`), executes each pipeline via `PipelineRunner::run`,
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

    let default_mask_str: Option<String> = lab
        .getattr("default_mask")?
        .extract::<String>()
        .ok()
        .filter(|s| !s.is_empty());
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
            .filter(|s| !s.is_empty())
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

    // Evaluate shared factor union once per unique effective mask in pure Rust (GIL-free).
    let inner_arc = {
        let py_lab_ref = lab.extract::<PyRef<'_, PyLab>>()?;
        Arc::clone(&py_lab_ref.inner)
    };
    let shared_cache: HashMap<(Option<String>, String), alfars_lab::FactorValueRecord> = py
        .detach(move || {
            let mut guard = checked_lab(&inner_arc)?;
            let mut cache: HashMap<(Option<String>, String), alfars_lab::FactorValueRecord> =
                HashMap::new();
            for (mask_opt, expr_set) in grouped_exprs {
                if expr_set.is_empty() {
                    continue;
                }
                let mut key_to_expr: Vec<(String, String)> = Vec::with_capacity(expr_set.len());
                for (idx, expr) in expr_set.into_iter().enumerate() {
                    key_to_expr.push((format!("__shared_f_{idx}"), expr));
                }
                let evaluated = eval_lagged_factors_batch(
                    &mut guard,
                    &key_to_expr,
                    mask_opt.as_deref(),
                    max_threads,
                )
                .map_err(pipeline_lab_err)?;
                for (key, expr) in key_to_expr {
                    if let Some(rec) = evaluated.get(&key) {
                        cache.insert((mask_opt.clone(), expr), rec.clone());
                    }
                }
            }
            Ok::<_, PyErr>(cache)
        })?;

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
        type NamedMatrices = Vec<(String, RawMatrix)>;
        let run_res: PyResult<(NamedMatrices, NamedMatrices)> = (|| {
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
    pub(crate) inner: alfars_lab::pipeline::live_predict::LivePredictionResult,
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
    use alfars_lab::pipeline::live_predict::UnknownInitialPolicy;

    let parsed_refit_mode = LiveRefitMode::parse(refit_mode)
        .map_err(alfars_lab::LabError::Strat)
        .map_err(lab_err)?;
    let parsed_unknown_policy = UnknownInitialPolicy::parse(unknown_initial_policy)
        .map_err(|e| PyValueError::new_err(format!("{e}")))?;

    let as_of_nd: Option<NaiveDate> = match as_of {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => Some(normalize_naive_date(obj, "as_of")?),
    };
    let fit_window_nd = opt_window_to_naive_pair(fit_window, "fit_window")?;

    let opt_override: Option<PipelineBookConfig> = match optimizer {
        Some(o) if !o.is_none() => {
            let b = o.extract::<PyRef<'_, PyBookSpec>>()?;
            Some(book_spec_to_config(&b))
        }
        _ => None,
    };

    let (spec, ext_factors, pipe_opt): (
        PipelineSpec,
        BTreeMap<String, ExternalFactorPanel>,
        Option<PipelineBookConfig>,
    ) = if let Ok(p) = pipeline.extract::<PyRef<'_, PyPipeline>>() {
        (
            p.spec.clone(),
            external_factor_panels(&p.external_factors),
            p.optimizer.as_ref().map(book_spec_to_config),
        )
    } else if let Ok(expr) = pipeline.extract::<String>() {
        (expr_to_pipeline_spec(expr), BTreeMap::new(), None)
    } else {
        return Err(PyTypeError::new_err(
            "predict_live expects a Pipeline or factor Expr str",
        ));
    };

    if !spec.universes.is_empty() {
        let mut univ_args = Vec::with_capacity(spec.universes.len());
        for dto in &spec.universes {
            univ_args.push(universe_dto_to_py(py, dto)?);
        }
        let args_tuple = PyTuple::new(py, univ_args)?;
        lab.getattr("universe")?
            .getattr("register")?
            .call(args_tuple, None)?;
    }

    // OptArg mask semantics (AF-104):
    // - OptArg::Set(None) => Some(None) clears both pipeline mask and lab.default_mask.
    // - OptArg::Set(Some(obj)) => explicit mask override ("" or None treated as None).
    // - OptArg::Unset => None (pipeline.mask falling back to lab.default_mask).
    let mask_override: Option<Option<String>> = match mask {
        OptArg::Set(None) => Some(None),
        OptArg::Set(Some(obj_py)) => {
            let obj = obj_py.bind(py);
            if obj.is_none() {
                Some(None)
            } else {
                let s: String = obj.extract()?;
                if s.is_empty() {
                    Some(None)
                } else {
                    Some(Some(s))
                }
            }
        }
        OptArg::Unset => None,
    };

    let default_mask: Option<String> = {
        let dm = lab.getattr("default_mask")?;
        if dm.is_none() {
            None
        } else {
            dm.extract::<String>().ok().filter(|s| !s.is_empty())
        }
    };

    let mut current_weights_by_symbol: Option<BTreeMap<String, f64>> = None;
    let mut current_weights_canonical: Option<Vec<f64>> = None;
    if let Some(obj) = current_weights
        && !obj.is_none()
    {
        if is_mapping(obj) {
            let mut wmap = BTreeMap::new();
            for (ks, v) in mapping_entries(obj, "current_weights")? {
                let fv: f64 = v.extract()?;
                wmap.insert(ks, fv);
            }
            current_weights_by_symbol = Some(wmap);
        } else {
            let mut wv = Vec::new();
            for item in obj.try_iter()? {
                wv.push(item?.extract::<f64>()?);
            }
            current_weights_canonical = Some(wv);
        }
    }

    let live_opts = PipelineLiveOptions {
        as_of: as_of_nd,
        fit_window: fit_window_nd,
        current_weights_by_symbol,
        current_weights_canonical,
        optimizer: opt_override.or(pipe_opt),
        external_factors: ext_factors,
        mask_override,
        default_mask,
        refit_mode: parsed_refit_mode,
        unknown_initial_policy: parsed_unknown_policy,
        max_threads,
    };

    let inner_arc = {
        let py_lab = lab.extract::<PyRef<'_, PyLab>>()?;
        Arc::clone(&py_lab.inner)
    };
    let (pred, warnings_out) = py.detach(move || {
        let mut guard = checked_lab(&inner_arc)?;
        PipelineRunner::predict_live(&mut guard, &spec, &live_opts).map_err(pipeline_lab_err)
    })?;

    if !warnings_out.is_empty() {
        let warnings_mod = py.import("warnings")?;
        for msg in warnings_out {
            warnings_mod.call_method1("warn", (msg,))?;
        }
    }

    Ok(PyLivePrediction { inner: pred })
}

// ---------------------------------------------------------------------------
// 8. PseudoProdResult, run_pseudo_prod_for_lab & audit_parity_for_lab (AF-102)
// ---------------------------------------------------------------------------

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
    pub(crate) inner: PseudoProdOutcome,
}

impl PyPseudoProdResult {
    fn build_record_batch(&self) -> PyResult<RecordBatch> {
        self.inner.build_record_batch().map_err(|e| {
            PyRuntimeError::new_err(format!("PseudoProdResult Arrow build failed: {e}"))
        })
    }
}

#[pymethods]
impl PyPseudoProdResult {
    #[getter]
    fn dates(&self) -> Vec<String> {
        self.inner.dates.clone()
    }

    #[getter]
    fn symbols(&self) -> Vec<String> {
        self.inner.symbols.clone()
    }

    #[getter]
    fn matching(&self) -> &str {
        &self.inner.matching
    }

    #[getter]
    fn initial_cash(&self) -> f64 {
        self.inner.initial_cash
    }

    #[getter]
    fn nav<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.nav)
    }

    #[getter]
    fn daily_returns<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.daily_returns)
    }

    #[getter]
    fn cash<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.cash)
    }

    #[getter]
    fn cash_ratio<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.cash_ratio)
    }

    #[getter]
    fn turnover_1way<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.turnover_1way)
    }

    #[getter]
    fn realized_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = Array2::from_shape_vec(
            (self.inner.dates.len(), self.inner.symbols.len()),
            self.inner.realized_weights.clone(),
        )
        .map_err(|e| PyRuntimeError::new_err(format!("realized_weights shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn target_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = Array2::from_shape_vec(
            (self.inner.dates.len(), self.inner.symbols.len()),
            self.inner.target_weights.clone(),
        )
        .map_err(|e| PyRuntimeError::new_err(format!("target_weights shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn signals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = Array2::from_shape_vec(
            (self.inner.dates.len(), self.inner.symbols.len()),
            self.inner.signals.clone(),
        )
        .map_err(|e| PyRuntimeError::new_err(format!("signals shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn solver_statuses(&self) -> Vec<String> {
        self.inner.solver_statuses.clone()
    }

    #[getter]
    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let sd = &self.inner.summary_data;
        d.set_item("total_return", sd.total_return)?;
        d.set_item("ann_return", sd.ann_return)?;
        d.set_item("ann_vol", sd.ann_vol)?;
        d.set_item("sharpe", sd.sharpe)?;
        d.set_item("max_drawdown", sd.max_drawdown)?;
        d.set_item("avg_daily_turnover_1way", sd.avg_daily_turnover_1way)?;
        d.set_item("final_nav", sd.final_nav)?;
        d.set_item("avg_cash_ratio", sd.avg_cash_ratio)?;
        d.set_item("n_days", sd.n_days)?;
        d.set_item("matching", self.inner.matching.as_str())?;
        if let Some(ref attr) = sd.intraday_attribution {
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
    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let batch = self.build_record_batch()?;
        record_batch_to_polars(py, batch)
    }

    /// Convert per-day trajectory (`trade_date`, `nav`, `daily_return`, `return`, `cash`,
    /// `cash_ratio`, `turnover_1way`, `turnover_2way`, `solver_status`) to a Pandas DataFrame
    /// (`AF-157`).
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
        type OptPyAny<'py> = Option<Bound<'py, PyAny>>;
        let (sig_obj_opt, opt_obj_opt, bt_obj_opt): (OptPyAny<'_>, OptPyAny<'_>, OptPyAny<'_>) =
            if let Ok(run) = matrix_run.extract::<PyRef<'_, PyPipelineRun>>() {
                let sig = run.signal.bind(py).clone();
                let opt = (!run.opt.is_none(py)).then(|| run.opt.bind(py).clone());
                let bt = (!run.backtest.is_none(py)).then(|| run.backtest.bind(py).clone());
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
                for (d, st) in d_vec.into_iter().zip(s_vec) {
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
            for (d, r) in d_vec.into_iter().zip(r_vec) {
                mat_ret_by_date.insert(d, r);
            }
        }

        let report = self
            .inner
            .compare_matrix_raw(
                mat_sig.as_ref(),
                mat_opt.as_ref(),
                &mat_status_by_date,
                &mat_ret_by_date,
                signal_tol,
                weight_tol,
                tracking_error_tol,
            )
            .map_err(lab_err)?;

        let per_day = PyList::empty(py);
        for row in &report.per_day {
            let row_d = PyDict::new(py);
            row_d.set_item("trade_date", row.trade_date.as_str())?;
            row_d.set_item("signal_max_abs_diff", row.signal_max_abs_diff)?;
            row_d.set_item("weight_max_abs_diff", row.weight_max_abs_diff)?;
            row_d.set_item("pp_solver_status", row.pp_solver_status.as_str())?;
            row_d.set_item("matrix_solver_status", row.matrix_solver_status.as_deref())?;
            row_d.set_item("solver_status_match", row.solver_status_match)?;
            row_d.set_item("pp_return", row.pp_return)?;
            row_d.set_item("matrix_return", row.matrix_return)?;
            row_d.set_item("return_diff", row.return_diff)?;
            row_d.set_item("pp_nav_norm", row.pp_nav_norm)?;
            row_d.set_item("matrix_nav_norm", row.matrix_nav_norm)?;
            per_day.append(row_d)?;
        }

        let out = PyDict::new(py);
        out.set_item("signal_max_abs_diff", report.signal_max_abs_diff)?;
        out.set_item("weight_max_abs_diff", report.weight_max_abs_diff)?;
        out.set_item("solver_status_match_rate", report.solver_status_match_rate)?;
        out.set_item("nav_tracking_error", report.nav_tracking_error)?;
        out.set_item("final_nav_diff", report.final_nav_diff)?;
        out.set_item("n_days", report.n_days)?;
        out.set_item("per_day", per_day)?;
        out.set_item("passed", report.passed)?;
        Ok(out.into_any().unbind())
    }

    fn __repr__(&self) -> String {
        let sd = &self.inner.summary_data;
        format!(
            "PseudoProdResult(matching={:?}, n_days={}, symbols={}, final_nav={:.2}, total_return={:+.4}, sharpe={:.3}, avg_cash_ratio={:.4})",
            self.inner.matching,
            sd.n_days,
            self.inner.symbols.len(),
            sd.final_nav,
            sd.total_return,
            sd.sharpe,
            sd.avg_cash_ratio,
        )
    }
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
) -> PyResult<alfars_data::panel::dataspec::TableSource> {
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
    Ok(alfars_data::panel::dataspec::TableSource::new(src_ref))
}

fn extract_intraday_matching_sources<'py>(
    py: Python<'py>,
    mode: alfars_executor::IntradayMatchMode,
    matching_source: Option<&Bound<'py, PyAny>>,
) -> PyResult<(
    alfars_data::panel::dataspec::TableSource,
    Option<alfars_data::panel::dataspec::TableSource>,
)> {
    let Some(ms) = matching_source.filter(|m| !m.is_none()) else {
        return Err(PyValueError::new_err(
            "matching='snapshot'/'lob' requires a matching_source TableSource with L1/L2 depth or MBO order columns",
        ));
    };

    match mode {
        alfars_executor::IntradayMatchMode::Snapshot => {
            if is_mapping(ms) {
                return Err(PyValueError::new_err(
                    "matching='snapshot' expects a single TableSource, path, or DataFrame (not a mapping)",
                ));
            }
            let primary = extract_single_intraday_table_source(py, ms, "matching_source")?;
            Ok((primary, None))
        }
        alfars_executor::IntradayMatchMode::Lob => {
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

/// Chronological day-by-day pseudo-production replay engine (`AF-102`, `AF-108`, `AF-120`..`AF-134`, `AF-157`).
///
/// Thin PyO3 shell extracting Python arguments and delegating the full hoisted chronological
/// replay, settlement, routing, intraday matching, and target-weight caching engine to pure-Rust
/// `PipelineRunner::run_pseudo_prod`.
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
    let intraday_mode: Option<alfars_executor::IntradayMatchMode> = match matching {
        "bar" => None,
        "snapshot" => Some(alfars_executor::IntradayMatchMode::Snapshot),
        "lob" => Some(alfars_executor::IntradayMatchMode::Lob),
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

    let parsed_refit_mode = LiveRefitMode::parse(refit_mode)
        .map_err(alfars_lab::LabError::Strat)
        .map_err(lab_err)?;

    let (spec, ext_factors, pipe_opt, signal_opt_fp): (
        PipelineSpec,
        BTreeMap<String, ExternalFactorPanel>,
        Option<PipelineBookConfig>,
        Option<String>,
    ) = if let Ok(p) = pipeline.extract::<PyRef<'_, PyPipeline>>() {
        (
            p.spec.clone(),
            external_factor_panels(&p.external_factors),
            p.optimizer.as_ref().map(book_spec_to_config),
            p.signal_opt_fingerprint(py).ok(),
        )
    } else if let Ok(expr) = pipeline.extract::<String>() {
        let fp = format!("expr:{expr}");
        (expr_to_pipeline_spec(expr), BTreeMap::new(), None, Some(fp))
    } else {
        return Err(PyTypeError::new_err(format!(
            "run_pseudo_prod expects a Pipeline or factor Expr str (got {})",
            py_type_name(pipeline)
        )));
    };

    if !spec.universes.is_empty() {
        let mut univ_args = Vec::with_capacity(spec.universes.len());
        for dto in &spec.universes {
            univ_args.push(universe_dto_to_py(py, dto)?);
        }
        let args_tuple = PyTuple::new(py, univ_args)?;
        lab.getattr("universe")?
            .getattr("register")?
            .call(args_tuple, None)?;
    }

    let exec_override: Option<alfars_lab::execution::reports::ExecutionSpec> = if let Some(e_obj) =
        execution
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

    let fit_window_nd = opt_window_to_naive_pair(fit_window, "fit_window")?;
    let window_nd = opt_window_to_naive_pair(window, "window")?;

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
            .and_then(|m| m.bind(py).extract::<String>().ok())
            .filter(|s| !s.is_empty());
        let mut u_parts: Vec<Value> = Vec::new();
        for (k, u) in &sess.universe_specs {
            u_parts.push(serde_json::json!([k, u.expr, u.parent]));
        }
        for (k, f) in &sess.field_universes {
            u_parts.push(serde_json::json!(["field", k, f]));
        }
        let digest = canonical_sha256_prefix16(&Value::Array(u_parts));
        (sess.data_range, dm, digest)
    };
    drop(py_lab);

    let mem_table_gen = in_memory_state.as_ref().map_or(0, |s| s.table_generation);
    let routing_table = in_memory_state.as_ref().map(|s| RoutingTableInput {
        table: Arc::clone(&s.table),
        env_opts: s.env_opts.clone(),
        physical_date_col: s.physical_date_col.clone(),
        physical_symbol_col: s.physical_symbol_col.clone(),
    });

    let req = PseudoProdRequest {
        fit_window: fit_window_nd,
        window: window_nd,
        initial_cash,
        matching: matching.to_string(),
        intraday_sources,
        lot_rounding: lot_rounding.map(ToString::to_string),
        sell_before_buy,
        refit_mode: parsed_refit_mode,
        execution: exec_override,
        matching_symbol_field: matching_symbol_field.map(ToString::to_string),
        optimizer: pipe_opt,
        external_factors: ext_factors,
        default_mask: sess_default_mask.clone(),
        max_threads: None,
        cache_context: Some(PseudoProdCacheContext {
            lab_instance_id,
            mem_table_gen,
            data_range: sess_data_range,
            default_mask: sess_default_mask,
            univ_digest,
            signal_opt_fp,
        }),
        routing_table,
    };

    let is_intraday = intraday_mode.is_some();
    let outcome = py.detach(move || {
        let mut guard = checked_lab(&inner_arc)?;
        PipelineRunner::run_pseudo_prod(&mut guard, &spec, &req).map_err(|err| {
            if is_intraday && matches!(err, alfars_lab::LabError::Internal(_)) {
                map_intraday_err(err)
            } else {
                pipeline_lab_err(err)
            }
        })
    })?;

    Ok(PyPseudoProdResult { inner: outcome })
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
        let _ = parse_lot_rounding(lr).map_err(lab_err)?;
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
