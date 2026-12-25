//! Declarative online-expert stacking and signal-blending specifications
//! (`OnlineExpertSpec`, `BlendSpec`).

use std::collections::BTreeSet;

use pyo3::basic::CompareOp;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple, PyType};

use alfars_lab::pipeline::runner::{
    default_online_expert_pipeline_spec, validate_online_expert_spec,
};
use alfars_lab::pipeline::{BlendSpec, BlendWeights, OnlineExpertPipelineSpec};
use alfars_strat::{MissingPolicy, ModelOutputRole, PreviewMethod};

use super::helpers::{extract_opt_blend_weights, extract_opt_str_vec, mapping_entries};
use crate::conversions::lab_err;

const ONLINE_EXPERT_SPEC_FIELDS: [&str; 13] = [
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
    "role",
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

/// Declarative strictly causal PIT online expert stacking specification (`Fixed-Share` /
/// `Discounted-MWU`) for `lab.strat.research_online(...)` and `Pipeline(models=...)` (`AF-132`).
#[pyclass(name = "OnlineExpertSpec", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub(crate) struct PyOnlineExpertSpec {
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
        role="alpha_score",
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 pipeline constructor mirrors public Python OnlineExpertSpec keyword arguments"
    )]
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
        role: &str,
    ) -> PyResult<Self> {
        let parsed_role = ModelOutputRole::parse(role)
            .map_err(alfars_lab::LabError::Strat)
            .map_err(lab_err)?;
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
            role: parsed_role,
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
    fn role(&self) -> &str {
        self.inner.role.as_str()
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
        if self.inner.role != ModelOutputRole::AlphaScore {
            d.set_item("role", self.inner.role.as_str())?;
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

fn validate_blend_spec_enums(spec: &BlendSpec) -> PyResult<()> {
    PreviewMethod::parse(&spec.method)
        .map_err(alfars_lab::LabError::Strat)
        .map_err(lab_err)?;
    MissingPolicy::parse(&spec.missing_policy)
        .map_err(alfars_lab::LabError::Strat)
        .map_err(lab_err)?;
    Ok(())
}

/// Declarative signal blending specification for `lab.strat.preview(...)` and `Pipeline(blend=...)`.
///
/// Supports `equal_weight`, `rank_average`, `zscore_average`, and `rank_gauss_average` with positional or named weights.
#[pyclass(name = "BlendSpec", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub(crate) struct PyBlendSpec {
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
        let inner = BlendSpec {
            method: method.to_string(),
            weights: extract_opt_blend_weights(weights)?,
            mask,
            missing_policy: missing_policy.to_string(),
        };
        validate_blend_spec_enums(&inner)?;
        Ok(Self { inner })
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
        let inner = BlendSpec {
            method,
            weights,
            mask,
            missing_policy,
        };
        validate_blend_spec_enums(&inner)?;
        Ok(Self { inner })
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
        let weights = match &self.inner.weights {
            None => "None".to_string(),
            Some(BlendWeights::Positional(v)) => format!("{v:?}"),
            Some(BlendWeights::Named(m)) => {
                let items: Vec<String> = m.iter().map(|(k, v)| format!("{k:?}: {v}")).collect();
                format!("{{{}}}", items.join(", "))
            }
        };
        let mask = match self.inner.mask.as_deref() {
            Some(v) => format!("{v:?}"),
            None => "None".to_string(),
        };
        format!(
            "BlendSpec(method={:?}, weights={}, mask={}, missing_policy={:?})",
            self.inner.method, weights, mask, self.inner.missing_policy,
        )
    }
}
