//! Composable multi-stage `Pipeline` specification, external factor entries,
//! and book-config conversion helpers.

use std::collections::{BTreeMap, BTreeSet};

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple, PyType};
use serde_json::Value;

use alfars_lab::pipeline::runner::{
    ExternalFactorPanel, PipelineBookConfig, is_alpha_free_risk_solver,
};
use alfars_lab::pipeline::{
    ModelSpec, PipelineSpec, UniverseSpecDto, canonical_json_string, canonical_sha256_prefix16,
    validate_pipeline_ecological_roles,
};

use super::ensemble_specs::{PyBlendSpec, PyOnlineExpertSpec};
use super::helpers::{
    extract_universe_spec_dto, is_mapping, json_value_to_py, mapping_entries, py_to_json_value,
    py_type_name, universe_dto_to_py, universe_spec_class,
};
use super::live_prediction::PyLivePrediction;
use super::model_specs::{PyLgbmSpec, PyLinearSpec, validate_lgbm_monotone_py};
use super::neural_specs::{PyDirectWeightsGuardrail, PyNeuralSpec};
use crate::LookaheadError;
use crate::conversions::lab_err;
use crate::factor::PyFactor;
use crate::opt_spec::PyBookSpec;
use crate::reports::PyExecutionSpec;

/// Pre-computed external `Factor` payload stored inside `Pipeline.factors` (`AF-126`).
#[derive(Clone)]
pub(crate) struct ExternalFactorEntry {
    pub(crate) factor: PyFactor,
    pub(crate) panel: ExternalFactorPanel,
}

fn build_external_factor_entry(pf: &PyFactor, name: &str) -> PyResult<ExternalFactorEntry> {
    let panel =
        ExternalFactorPanel::from_factor_record((*pf.inner).clone(), pf.symbols.clone(), name)
            .map_err(lab_err)?;
    Ok(ExternalFactorEntry {
        factor: pf.clone(),
        panel,
    })
}

pub(super) fn book_spec_to_config(opt: &PyBookSpec) -> PipelineBookConfig {
    PipelineBookConfig {
        spec: opt.inner.clone(),
        extras: opt.extras.clone(),
    }
}

pub(super) fn resolve_pipeline_book_config(
    py: Python<'_>,
    pipe: &PyPipeline,
    default_mask_py: &Bound<'_, PyAny>,
) -> PyResult<Option<PipelineBookConfig>> {
    let eff_mask_py: Bound<'_, PyAny> = match &pipe.spec.mask {
        Some(m) => m.as_str().into_pyobject(py)?.into_any(),
        None => default_mask_py.clone(),
    };
    match &pipe.optimizer {
        Some(opt_spec) => {
            let has_mask =
                opt_spec.inner.mask_expr.is_some() || opt_spec.extras.mask_plane.is_some();
            let eff_opt = if !has_mask && !eff_mask_py.is_none() {
                opt_spec.with_mask(Some(&eff_mask_py))?
            } else {
                opt_spec.clone()
            };
            Ok(Some(book_spec_to_config(&eff_opt)))
        }
        None => Ok(None),
    }
}

pub(super) fn external_factor_panels(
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
pub(crate) struct PyPipeline {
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

    fn to_fingerprint_json_value_py(&self, py: Python<'_>) -> PyResult<Value> {
        let mut spec = self.spec.clone();
        if let Some(ref opt) = self.optimizer {
            let opt_dict = opt.to_fingerprint_dict(py)?;
            spec.optimizer_json = Some(py_to_json_value(opt_dict.bind(py))?);
        } else {
            spec.optimizer_json = None;
        }
        Ok(spec.to_json_value())
    }

    /// Canonical fingerprint of the signal + model + blend + optimizer stages, excluding
    /// `execution` parameters so `run_pseudo_prod` target-weight caching hits across
    /// execution sweeps (`initial_cash`, `lot_rounding`, `matching`, `contract_multiplier`,
    /// `min_commission`).
    pub(super) fn signal_opt_fingerprint(&self, py: Python<'_>) -> PyResult<String> {
        let mut spec = self.spec.clone();
        spec.execution = None;
        if let Some(ref opt) = self.optimizer {
            let opt_dict = opt.to_fingerprint_dict(py)?;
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
        learned_features=None,
        models=None,
        blend=None,
        optimizer=None,
        direct_weights_guardrail=None,
        execution=None,
        name=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 pipeline constructor mirrors public Python Pipeline keyword arguments"
    )]
    fn new(
        py: Python<'_>,
        factors: Option<&Bound<'_, PyAny>>,
        mask: Option<String>,
        universe: Option<&Bound<'_, PyAny>>,
        universes: Option<&Bound<'_, PyAny>>,
        learned_features: Option<&Bound<'_, PyAny>>,
        models: Option<&Bound<'_, PyAny>>,
        blend: Option<&Bound<'_, PyAny>>,
        optimizer: Option<&Bound<'_, PyAny>>,
        direct_weights_guardrail: Option<&Bound<'_, PyAny>>,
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

        let extract_model_map = |obj_opt: Option<&Bound<'_, PyAny>>,
                                 label: &str|
         -> PyResult<Option<Vec<(String, ModelSpec)>>> {
            let Some(m_obj) = obj_opt.filter(|o| !o.is_none()) else {
                return Ok(None);
            };
            let entries = mapping_entries(m_obj, label)?;
            let mut m_vec = Vec::with_capacity(entries.len());
            for (k, v) in entries {
                if let Ok(lin) = v.extract::<PyRef<'_, PyLinearSpec>>() {
                    m_vec.push((k, ModelSpec::Linear(lin.inner.clone())));
                } else if let Ok(lgb) = v.extract::<PyRef<'_, PyLgbmSpec>>() {
                    validate_lgbm_monotone_py(&lgb.inner, &format!("Pipeline {label}[{k:?}]"))?;
                    m_vec.push((k, ModelSpec::Lgbm(lgb.inner.clone())));
                } else if let Ok(oe) = v.extract::<PyRef<'_, PyOnlineExpertSpec>>() {
                    m_vec.push((k, ModelSpec::OnlineExpert(oe.inner.clone())));
                } else if let Ok(nn) = v.extract::<PyRef<'_, PyNeuralSpec>>() {
                    m_vec.push((k, ModelSpec::Neural(nn.inner.clone())));
                } else {
                    return Err(PyTypeError::new_err(format!(
                        "Pipeline {label}[{k:?}] must be LinearSpec, LgbmSpec, OnlineExpertSpec, or NeuralSpec (got {})",
                        py_type_name(&v)
                    )));
                }
            }
            Ok(Some(m_vec))
        };
        let learned_features_vec = extract_model_map(learned_features, "learned_features")?;
        let models_vec = extract_model_map(models, "models")?;

        let guardrail_spec = if let Some(g_obj) = direct_weights_guardrail
            && !g_obj.is_none()
        {
            let g = g_obj
                .extract::<PyRef<'_, PyDirectWeightsGuardrail>>()
                .map_err(|_| {
                    PyTypeError::new_err(format!(
                        "direct_weights_guardrail must be a DirectWeightsGuardrail or None (got {})",
                        py_type_name(g_obj)
                    ))
                })?;
            Some(g.inner.clone())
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

        let spec = PipelineSpec {
            name,
            mask: eff_mask,
            universes: u_list,
            factors: factor_vec,
            external_factor_hashes,
            learned_features: learned_features_vec,
            models: models_vec,
            blend: blend_spec,
            direct_weights_guardrail: guardrail_spec,
            optimizer_json: None,
            execution: exec_spec,
        };
        let _ = validate_pipeline_ecological_roles(&spec, opt_spec.is_some()).map_err(lab_err)?;
        Ok(Self {
            spec,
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
    fn learned_features<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(ref lf) = self.spec.learned_features else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        for (k, v) in lf {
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
                ModelSpec::Neural(nn) => {
                    d.set_item(k, Bound::new(py, PyNeuralSpec { inner: nn.clone() })?)?;
                }
            }
        }
        Ok(Some(d))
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
                ModelSpec::Neural(nn) => {
                    d.set_item(k, Bound::new(py, PyNeuralSpec { inner: nn.clone() })?)?;
                }
            }
        }
        Ok(Some(d))
    }

    #[getter]
    fn direct_weights_guardrail(&self) -> Option<PyDirectWeightsGuardrail> {
        self.spec
            .direct_weights_guardrail
            .as_ref()
            .map(|g| PyDirectWeightsGuardrail { inner: g.clone() })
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
    pub(super) fn fingerprint(&self, py: Python<'_>) -> PyResult<String> {
        let val = self.to_fingerprint_json_value_py(py)?;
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

        if let Some(ref lf) = self.spec.learned_features {
            let lf_dict = PyDict::new(py);
            for (k, v) in lf {
                match v {
                    ModelSpec::Linear(lin) => {
                        let plin = PyLinearSpec { inner: lin.clone() };
                        lf_dict.set_item(k, plin.to_dict(py)?)?;
                    }
                    ModelSpec::Lgbm(lgb) => {
                        let plgb = PyLgbmSpec { inner: lgb.clone() };
                        lf_dict.set_item(k, plgb.to_dict(py)?)?;
                    }
                    ModelSpec::OnlineExpert(oe) => {
                        let poe = PyOnlineExpertSpec { inner: oe.clone() };
                        lf_dict.set_item(k, poe.to_dict(py)?)?;
                    }
                    ModelSpec::Neural(nn) => {
                        let pnn = PyNeuralSpec { inner: nn.clone() };
                        lf_dict.set_item(k, pnn.to_dict(py)?)?;
                    }
                }
            }
            d.set_item("learned_features", lf_dict)?;
        }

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
                        ModelSpec::Neural(nn) => {
                            let pnn = PyNeuralSpec { inner: nn.clone() };
                            m_dict.set_item(k, pnn.to_dict(py)?)?;
                        }
                    }
                }
                d.set_item("models", m_dict)?;
            }
        }

        if let Some(ref guard) = self.spec.direct_weights_guardrail {
            let pg = PyDirectWeightsGuardrail {
                inner: guard.clone(),
            };
            d.set_item("direct_weights_guardrail", pg.to_dict(py)?)?;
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

        let parse_model_dict = |raw_entry: Option<&Bound<'_, PyAny>>,
                                label: &str|
         -> PyResult<Option<Bound<'_, PyAny>>> {
            let Some(rm) = raw_entry.filter(|v| !v.is_none()) else {
                return Ok(None);
            };
            if !is_mapping(rm) {
                return Ok(None);
            }
            let m_entries = mapping_entries(rm, label)?;
            let md = PyDict::new(py);
            let lin_cls = py.get_type::<PyLinearSpec>();
            let lgb_cls = py.get_type::<PyLgbmSpec>();
            let oe_cls = py.get_type::<PyOnlineExpertSpec>();
            let nn_cls = py.get_type::<PyNeuralSpec>();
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
                    Some("neural") => {
                        let spec = PyNeuralSpec::from_dict(&nn_cls, &v)?;
                        md.set_item(k, Bound::new(py, spec)?)?;
                    }
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unknown model kind {other:?} for model {k:?}"
                        )));
                    }
                }
            }
            Ok(Some(md.into_any()))
        };

        let learned_features_py =
            parse_model_dict(raw.get("learned_features"), "learned_features")?;
        let models_py = parse_model_dict(raw.get("models"), "models")?;

        let guardrail_py: Option<Bound<'_, PyAny>> = if let Some(rg) =
            raw.get("direct_weights_guardrail")
            && !rg.is_none()
            && is_mapping(rg)
        {
            let g_cls = py.get_type::<PyDirectWeightsGuardrail>();
            Some(Bound::new(py, PyDirectWeightsGuardrail::from_dict(&g_cls, rg)?)?.into_any())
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
            learned_features_py.as_ref(),
            models_py.as_ref(),
            blend_py.as_ref(),
            opt_py.as_ref(),
            guardrail_py.as_ref(),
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
