//! Declarative walk-forward linear and LightGBM pipeline model specifications
//! (`LinearSpec`, `LgbmSpec`).

use std::collections::{BTreeMap, BTreeSet};

use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple, PyType};
use serde_json::Value;

use alfars_lab::pipeline::neural_spec::parse_refit_cadence;
use alfars_lab::pipeline::runner::{
    LGBM_MONOTONE_KEY, extract_lgbm_spec_monotone, validate_lgbm_spec_monotone_af109,
};
use alfars_lab::pipeline::{LgbmSpec, LinearSpec, canonical_sha256_prefix16};
use alfars_strat::{
    FeatureTransformKind, FitMode, ImputePolicy, LinearModelKind, ModelOutputRole,
    ParsedMonotoneConstraints, monotone_to_json_value, parse_monotone_from_json_value,
};

use super::helpers::{
    extract_opt_f64_vec, extract_opt_lgbm_params, extract_opt_str_vec, json_value_to_py,
    mapping_entries,
};
use crate::conversions::{lab_err, parse_monotone_constraints_arg};

const LINEAR_SPEC_FIELDS: [&str; 22] = [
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
    "role",
];

fn validate_linear_spec_enums(spec: &LinearSpec) -> PyResult<()> {
    LinearModelKind::parse(&spec.model)
        .map_err(alfars_lab::LabError::from)
        .map_err(lab_err)?;
    FitMode::parse(&spec.fit_mode)
        .map_err(alfars_lab::LabError::from)
        .map_err(lab_err)?;
    FeatureTransformKind::parse(&spec.feature_transform)
        .map_err(alfars_lab::LabError::Strat)
        .map_err(lab_err)?;
    ImputePolicy::parse(&spec.impute)
        .map_err(alfars_lab::LabError::Strat)
        .map_err(lab_err)?;
    Ok(())
}

fn validate_lgbm_spec_enums(spec: &LgbmSpec) -> PyResult<()> {
    FitMode::parse(&spec.fit_mode)
        .map_err(alfars_lab::LabError::from)
        .map_err(lab_err)?;
    FeatureTransformKind::parse(&spec.feature_transform)
        .map_err(alfars_lab::LabError::Strat)
        .map_err(lab_err)?;
    let _ = parse_refit_cadence(spec.refit_cadence.as_deref()).map_err(lab_err)?;
    if spec.train_stride == 0 {
        return Err(PyValueError::new_err("LgbmSpec.train_stride must be >= 1"));
    }
    if let Some(ef) = spec.eval_frac
        && (!ef.is_finite() || !(0.0..1.0).contains(&ef))
    {
        return Err(PyValueError::new_err(format!(
            "LgbmSpec.eval_frac must be finite in [0.0, 1.0) (got {ef})"
        )));
    }
    Ok(())
}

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
        "role" => {
            let s: String = val.extract()?;
            spec.role = ModelOutputRole::parse(&s)
                .map_err(alfars_lab::LabError::Strat)
                .map_err(lab_err)?;
        }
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
pub(crate) struct PyLinearSpec {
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
        role="alpha_score",
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 pipeline constructor mirrors public Python LinearSpec keyword arguments"
    )]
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
        role: &str,
    ) -> PyResult<Self> {
        let parsed_role = ModelOutputRole::parse(role)
            .map_err(alfars_lab::LabError::Strat)
            .map_err(lab_err)?;
        let inner = LinearSpec {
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
            role: parsed_role,
        };
        validate_linear_spec_enums(&inner)?;
        Ok(Self { inner })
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
    fn role(&self) -> &str {
        self.inner.role.as_str()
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
        if self.inner.role != ModelOutputRole::AlphaScore {
            d.set_item("role", self.inner.role.as_str())?;
        }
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
        validate_linear_spec_enums(&spec)?;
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
        let label = match self.inner.label.as_deref() {
            Some(v) => format!("{v:?}"),
            None => "None".to_string(),
        };
        format!(
            "LinearSpec(model={:?}, label={}, cadence_days={}, fit_mode={:?}, feature_transform={:?}, post_zscore={})",
            self.inner.model,
            label,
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

const LGBM_SPEC_FIELDS: [&str; 20] = [
    "label",
    "mask",
    "cadence_days",
    "refit_cadence",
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
    "sample_weight_expr",
    "eval_frac",
    "early_stopping_rounds",
    "train_stride",
    "ndcg_truncation",
    "role",
];

fn parse_monotone_py(val: &Value) -> PyResult<Option<ParsedMonotoneConstraints>> {
    parse_monotone_from_json_value(val)
        .map_err(alfars_lab::LabError::from)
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

pub(super) fn validate_lgbm_monotone_py(lg: &LgbmSpec, context: &str) -> PyResult<()> {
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
        "refit_cadence" => spec.refit_cadence = val.extract()?,
        "sample_weight_expr" => spec.sample_weight_expr = val.extract()?,
        "eval_frac" => spec.eval_frac = val.extract()?,
        "early_stopping_rounds" => spec.early_stopping_rounds = val.extract()?,
        "train_stride" => spec.train_stride = val.extract()?,
        "ndcg_truncation" => spec.ndcg_truncation = val.extract()?,
        "role" => {
            let s: String = val.extract()?;
            spec.role = ModelOutputRole::parse(&s)
                .map_err(alfars_lab::LabError::Strat)
                .map_err(lab_err)?;
        }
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
pub(crate) struct PyLgbmSpec {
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
        refit_cadence=None,
        sample_weight_expr=None,
        eval_frac=None,
        early_stopping_rounds=None,
        train_stride=1,
        ndcg_truncation=None,
        role="alpha_score",
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 pipeline constructor mirrors public Python LgbmSpec keyword arguments"
    )]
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
        refit_cadence: Option<String>,
        sample_weight_expr: Option<String>,
        eval_frac: Option<f64>,
        early_stopping_rounds: Option<u32>,
        train_stride: usize,
        ndcg_truncation: Option<u32>,
        role: &str,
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
        let parsed_role = ModelOutputRole::parse(role)
            .map_err(alfars_lab::LabError::Strat)
            .map_err(lab_err)?;
        let inner = LgbmSpec {
            label,
            mask,
            cadence_days,
            refit_cadence,
            n_estimators,
            fit_mode: fit_mode.to_string(),
            rolling_window_days,
            purge_gap,
            lgbm_params: (!params_map.is_empty()).then_some(params_map),
            feature_transform: feature_transform.to_string(),
            post_zscore,
            include_model_text,
            features: extract_opt_str_vec(features)?,
            sample_weight_expr,
            eval_frac,
            early_stopping_rounds,
            train_stride,
            ndcg_truncation,
            role: parsed_role,
        };
        validate_lgbm_spec_enums(&inner)?;
        Ok(Self { inner })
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
    fn refit_cadence(&self) -> Option<&str> {
        self.inner.refit_cadence.as_deref()
    }
    #[getter]
    fn sample_weight_expr(&self) -> Option<&str> {
        self.inner.sample_weight_expr.as_deref()
    }
    #[getter]
    fn eval_frac(&self) -> Option<f64> {
        self.inner.eval_frac
    }
    #[getter]
    fn early_stopping_rounds(&self) -> Option<u32> {
        self.inner.early_stopping_rounds
    }
    #[getter]
    fn train_stride(&self) -> usize {
        self.inner.train_stride
    }
    #[getter]
    fn ndcg_truncation(&self) -> Option<u32> {
        self.inner.ndcg_truncation
    }
    #[getter]
    fn role(&self) -> &str {
        self.inner.role.as_str()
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
        if let Some(ref rc) = self.inner.refit_cadence {
            d.set_item("refit_cadence", rc.as_str())?;
        }
        if let Some(ref sw) = self.inner.sample_weight_expr {
            d.set_item("sample_weight_expr", sw.as_str())?;
        }
        if let Some(ef) = self.inner.eval_frac {
            d.set_item("eval_frac", ef)?;
        }
        if let Some(es) = self.inner.early_stopping_rounds {
            d.set_item("early_stopping_rounds", es)?;
        }
        if self.inner.train_stride != 1 {
            d.set_item("train_stride", self.inner.train_stride)?;
        }
        if let Some(k) = self.inner.ndcg_truncation {
            d.set_item("ndcg_truncation", k)?;
        }
        if self.inner.role != ModelOutputRole::AlphaScore {
            d.set_item("role", self.inner.role.as_str())?;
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
        validate_lgbm_spec_enums(&spec)?;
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
        let label = match self.inner.label.as_deref() {
            Some(v) => format!("{v:?}"),
            None => "None".to_string(),
        };
        format!(
            "LgbmSpec(label={}, cadence_days={}, n_estimators={}, fit_mode={:?}, post_zscore={})",
            label,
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
