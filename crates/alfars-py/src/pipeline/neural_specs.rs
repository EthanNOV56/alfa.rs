//! Declarative `NeuralSpec` and `DirectWeightsGuardrail` PyO3 specifications
//! for 3-slot (`Feature` / `AlphaScore` / `DirectWeights`) pipelines.

use std::collections::BTreeSet;

use numpy::IntoPyArray;
use numpy::ndarray::Array2;
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple, PyType};

use alfars_lab::pipeline::NeuralSpec;
use alfars_learn::nn_spec::NeuralLossKind;
use alfars_strat::roles::{
    DirectWeightsGuardrail, ModelOutputRole, validate_and_project_direct_weights,
};

use super::helpers::{extract_opt_str_vec, json_value_to_py, mapping_entries, py_to_json_value};
use crate::conversions::{extract_2d_bool, extract_2d_f64, lab_err, learn_err_to_py};

pub(crate) fn parse_neural_loss_arg(obj: &Bound<'_, PyAny>) -> PyResult<NeuralLossKind> {
    if let Ok(s) = obj.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "mse" => Ok(NeuralLossKind::Mse),
            "huber" => Ok(NeuralLossKind::Huber { delta: 1.0 }),
            "projected_sharpe" => Ok(NeuralLossKind::ProjectedSharpe {
                turnover_weight: 0.0,
                l2_weight: 1e-4,
            }),
            "net_sharpe" => Ok(NeuralLossKind::NetSharpe {
                turnover_cost: 0.001,
                short_cost: 0.0,
                smooth_eps: 1e-4,
            }),
            "moment_minimax" => Ok(NeuralLossKind::MomentMinimax {
                scale_norm: true,
                hj_gamma: 1.0,
                eps: 1e-4,
                l2_weight: 1e-4,
                adv_steps: 2,
                adv_lr: 1e-3,
                adv_hidden_dim: 16,
                adv_out_dim: 4,
            }),
            other => Err(PyValueError::new_err(format!(
                "unknown neural loss {other:?}; expected 'mse', 'huber', 'projected_sharpe', 'net_sharpe', 'moment_minimax', or a tagged dict"
            ))),
        };
    }
    let val = py_to_json_value(obj)?;
    serde_json::from_value::<NeuralLossKind>(val).map_err(|e| {
        PyValueError::new_err(format!(
            "invalid neural loss specification (expected str or tagged dict with 'kind'): {e}"
        ))
    })
}

const NEURAL_SPEC_FIELDS: [&str; 27] = [
    "model_kind",
    "projection",
    "basis_exprs",
    "macro_exprs",
    "loss",
    "hidden_dims",
    "macro_lstm_hidden",
    "d_model",
    "n_heads",
    "conv_kernel",
    "seq_len",
    "dropout",
    "epochs",
    "lr",
    "weight_decay",
    "seeds",
    "grad_clip_norm",
    "label",
    "mask",
    "cadence_days",
    "refit_cadence",
    "fit_mode",
    "rolling_window_days",
    "purge_gap",
    "feature_transform",
    "post_zscore",
    "features",
];

fn validate_neural_spec(spec: &NeuralSpec) -> PyResult<()> {
    let _ = spec
        .to_research_options(None, None, Vec::new())
        .map_err(lab_err)?;
    Ok(())
}

/// Declarative purged walk-forward neural model specification for `lab.strat.research_neural(...)`
/// and `Pipeline(models=..., learned_features=...)`.
///
/// Unconditionally available regardless of whether the `--features nn` Burn backend was compiled;
/// fails closed with a descriptive `RuntimeError` when executing without `--features nn`.
#[pyclass(name = "NeuralSpec", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub(crate) struct PyNeuralSpec {
    pub(crate) inner: NeuralSpec,
}

#[pymethods]
impl PyNeuralSpec {
    #[new]
    #[pyo3(signature = (
        *,
        model_kind = "conditioned_mlp",
        projection = "none",
        basis_exprs = None,
        macro_exprs = None,
        loss = None,
        hidden_dims = None,
        macro_lstm_hidden = 0,
        d_model = 16,
        n_heads = 2,
        conv_kernel = 3,
        seq_len = 8,
        dropout = 0.0,
        epochs = 20,
        lr = 1e-3,
        weight_decay = 1e-4,
        seeds = None,
        grad_clip_norm = Some(1.0),
        label = None,
        mask = None,
        cadence_days = 20,
        refit_cadence = None,
        fit_mode = "expanding",
        rolling_window_days = None,
        purge_gap = None,
        feature_transform = "cs_rank",
        post_zscore = false,
        features = None,
        role = "alpha_score",
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors full NeuralSpec declarative specification"
    )]
    fn new(
        model_kind: &str,
        projection: &str,
        basis_exprs: Option<&Bound<'_, PyAny>>,
        macro_exprs: Option<&Bound<'_, PyAny>>,
        loss: Option<&Bound<'_, PyAny>>,
        hidden_dims: Option<Vec<usize>>,
        macro_lstm_hidden: usize,
        d_model: usize,
        n_heads: usize,
        conv_kernel: usize,
        seq_len: usize,
        dropout: f64,
        epochs: usize,
        lr: f64,
        weight_decay: f64,
        seeds: Option<Vec<u64>>,
        grad_clip_norm: Option<f64>,
        label: Option<String>,
        mask: Option<String>,
        cadence_days: i64,
        refit_cadence: Option<String>,
        fit_mode: &str,
        rolling_window_days: Option<i64>,
        purge_gap: Option<i64>,
        feature_transform: &str,
        post_zscore: bool,
        features: Option<&Bound<'_, PyAny>>,
        role: &str,
    ) -> PyResult<Self> {
        let parsed_loss = match loss {
            None => NeuralLossKind::Mse,
            Some(obj) if obj.is_none() => NeuralLossKind::Mse,
            Some(obj) => parse_neural_loss_arg(obj)?,
        };
        let parsed_role = ModelOutputRole::parse(role)
            .map_err(alfars_lab::LabError::Strat)
            .map_err(lab_err)?;
        let inner = NeuralSpec {
            model_kind: model_kind.to_string(),
            projection: projection.to_string(),
            basis_exprs: extract_opt_str_vec(basis_exprs)?.unwrap_or_default(),
            macro_exprs: extract_opt_str_vec(macro_exprs)?.unwrap_or_default(),
            loss: parsed_loss,
            hidden_dims: hidden_dims.unwrap_or_else(|| vec![32, 16]),
            macro_lstm_hidden,
            d_model,
            n_heads,
            conv_kernel,
            seq_len,
            dropout,
            epochs,
            lr,
            weight_decay,
            seeds: seeds.unwrap_or_else(|| vec![17]),
            grad_clip_norm,
            label,
            mask,
            cadence_days,
            refit_cadence,
            fit_mode: fit_mode.to_string(),
            rolling_window_days,
            purge_gap,
            feature_transform: feature_transform.to_string(),
            post_zscore,
            features: extract_opt_str_vec(features)?,
            role: parsed_role,
        };
        validate_neural_spec(&inner)?;
        Ok(Self { inner })
    }

    #[getter]
    fn model_kind(&self) -> &str {
        &self.inner.model_kind
    }
    #[getter]
    fn projection(&self) -> &str {
        &self.inner.projection
    }
    #[getter]
    fn basis_exprs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.basis_exprs)
    }
    #[getter]
    fn macro_exprs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.macro_exprs)
    }
    #[getter]
    fn loss<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let val = serde_json::to_value(&self.inner.loss)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        json_value_to_py(py, &val)
    }
    #[getter]
    fn hidden_dims<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.hidden_dims)
    }
    #[getter]
    fn macro_lstm_hidden(&self) -> usize {
        self.inner.macro_lstm_hidden
    }
    #[getter]
    fn d_model(&self) -> usize {
        self.inner.d_model
    }
    #[getter]
    fn n_heads(&self) -> usize {
        self.inner.n_heads
    }
    #[getter]
    fn conv_kernel(&self) -> usize {
        self.inner.conv_kernel
    }
    #[getter]
    fn seq_len(&self) -> usize {
        self.inner.seq_len
    }
    #[getter]
    fn dropout(&self) -> f64 {
        self.inner.dropout
    }
    #[getter]
    fn epochs(&self) -> usize {
        self.inner.epochs
    }
    #[getter]
    fn lr(&self) -> f64 {
        self.inner.lr
    }
    #[getter]
    fn weight_decay(&self) -> f64 {
        self.inner.weight_decay
    }
    #[getter]
    fn seeds<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.seeds)
    }
    #[getter]
    fn grad_clip_norm(&self) -> Option<f64> {
        self.inner.grad_clip_norm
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
    fn refit_cadence(&self) -> Option<&str> {
        self.inner.refit_cadence.as_deref()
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
        let val = self.inner.to_json_value();
        let py_obj = json_value_to_py(py, &val)?;
        py_obj
            .cast_into::<PyDict>()
            .map_err(|_| PyRuntimeError::new_err("NeuralSpec.to_json_value did not produce a dict"))
    }

    #[classmethod]
    pub(crate) fn from_dict(_cls: &Bound<'_, PyType>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let entries = mapping_entries(data, "NeuralSpec.from_dict()")?;
        let mut spec = NeuralSpec::default();
        let mut unknown = BTreeSet::new();
        for (k, _) in &entries {
            if k != "kind" && k != "role" && !NEURAL_SPEC_FIELDS.contains(&k.as_str()) {
                unknown.insert(k.clone());
            }
        }
        if !unknown.is_empty() {
            let list: Vec<String> = unknown.into_iter().collect();
            return Err(PyTypeError::new_err(format!(
                "NeuralSpec.from_dict() got unexpected field(s): {list:?}"
            )));
        }
        for (k, v) in entries {
            match k.as_str() {
                "kind" => {}
                "model_kind" => spec.model_kind = v.extract()?,
                "projection" => spec.projection = v.extract()?,
                "basis_exprs" => {
                    spec.basis_exprs = extract_opt_str_vec(Some(&v))?.unwrap_or_default()
                }
                "macro_exprs" => {
                    spec.macro_exprs = extract_opt_str_vec(Some(&v))?.unwrap_or_default()
                }
                "loss" => spec.loss = parse_neural_loss_arg(&v)?,
                "hidden_dims" => spec.hidden_dims = v.extract()?,
                "macro_lstm_hidden" => spec.macro_lstm_hidden = v.extract()?,
                "d_model" => spec.d_model = v.extract()?,
                "n_heads" => spec.n_heads = v.extract()?,
                "conv_kernel" => spec.conv_kernel = v.extract()?,
                "seq_len" => spec.seq_len = v.extract()?,
                "dropout" => spec.dropout = v.extract()?,
                "epochs" => spec.epochs = v.extract()?,
                "lr" => spec.lr = v.extract()?,
                "weight_decay" => spec.weight_decay = v.extract()?,
                "seeds" => spec.seeds = v.extract()?,
                "grad_clip_norm" => spec.grad_clip_norm = v.extract()?,
                "label" => spec.label = v.extract()?,
                "mask" => spec.mask = v.extract()?,
                "cadence_days" => spec.cadence_days = v.extract()?,
                "refit_cadence" => spec.refit_cadence = v.extract()?,
                "fit_mode" => spec.fit_mode = v.extract()?,
                "rolling_window_days" => spec.rolling_window_days = v.extract()?,
                "purge_gap" => spec.purge_gap = v.extract()?,
                "feature_transform" => spec.feature_transform = v.extract()?,
                "post_zscore" => spec.post_zscore = v.extract()?,
                "features" => spec.features = extract_opt_str_vec(Some(&v))?,
                "role" => {
                    let s: String = v.extract()?;
                    spec.role = ModelOutputRole::parse(&s)
                        .map_err(alfars_lab::LabError::Strat)
                        .map_err(lab_err)?;
                }
                _ => {}
            }
        }
        validate_neural_spec(&spec)?;
        Ok(Self { inner: spec })
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(rhs) = other.extract::<PyRef<'_, PyNeuralSpec>>() else {
            return Ok(py.NotImplemented());
        };
        match op {
            CompareOp::Eq => Ok((self.inner == rhs.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            CompareOp::Ne => Ok((self.inner != rhs.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "NeuralSpec(model_kind={:?}, projection={:?}, epochs={}, lr={}, role={:?})",
            self.inner.model_kind,
            self.inner.projection,
            self.inner.epochs,
            self.inner.lr,
            self.inner.role.as_str(),
        )
    }
}

/// Risk and tradability guardrails enforced on `role="direct_weights"` pipeline models.
///
/// Projects raw OOS model weights onto `{w : |w_i| <= max_abs_weight, sum |w_i| <= max_gross_exposure,
/// lo <= sum w_i <= hi}` with optional `long_only` and PIT `tradable_mask` zeroing.
#[pyclass(name = "DirectWeightsGuardrail", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub(crate) struct PyDirectWeightsGuardrail {
    pub(crate) inner: DirectWeightsGuardrail,
}

fn extract_bounds_pair(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<(f64, f64)> {
    if let Ok(pair) = obj.extract::<(f64, f64)>() {
        return Ok(pair);
    }
    if let Ok(vec) = obj.extract::<Vec<f64>>()
        && vec.len() == 2
    {
        return Ok((vec[0], vec[1]));
    }
    Err(PyTypeError::new_err(format!(
        "{field} must be a (lo, hi) 2-tuple or 2-element sequence of floats"
    )))
}

#[pymethods]
impl PyDirectWeightsGuardrail {
    #[new]
    #[pyo3(signature = (
        *,
        max_abs_weight = 0.10,
        max_gross_exposure = 1.0,
        net_exposure_bounds = (-1.0, 1.0),
        long_only = false,
        zero_non_tradable = true,
        renormalize_after_mask = false,
    ))]
    fn new(
        max_abs_weight: f64,
        max_gross_exposure: f64,
        net_exposure_bounds: (f64, f64),
        long_only: bool,
        zero_non_tradable: bool,
        renormalize_after_mask: bool,
    ) -> PyResult<Self> {
        let inner = DirectWeightsGuardrail {
            max_abs_weight,
            max_gross_exposure,
            net_exposure_bounds,
            long_only,
            zero_non_tradable,
            renormalize_after_mask,
        };
        inner
            .validate()
            .map_err(alfars_lab::LabError::Strat)
            .map_err(lab_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn max_abs_weight(&self) -> f64 {
        self.inner.max_abs_weight
    }
    #[getter]
    fn max_gross_exposure(&self) -> f64 {
        self.inner.max_gross_exposure
    }
    #[getter]
    fn net_exposure_bounds(&self) -> (f64, f64) {
        self.inner.net_exposure_bounds
    }
    #[getter]
    fn long_only(&self) -> bool {
        self.inner.long_only
    }
    #[getter]
    fn zero_non_tradable(&self) -> bool {
        self.inner.zero_non_tradable
    }
    #[getter]
    fn renormalize_after_mask(&self) -> bool {
        self.inner.renormalize_after_mask
    }

    /// Validate and project a 2D `(T, N)` raw weight matrix against a `(T, N)` boolean tradability mask.
    fn project<'py>(
        &self,
        py: Python<'py>,
        raw_weights: &Bound<'py, PyAny>,
        tradable_mask: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        let (n_dates, n_assets, w_flat) = extract_2d_f64(raw_weights, "raw_weights")?;
        let (m_dates, m_assets, m_flat) = extract_2d_bool(tradable_mask, "tradable_mask")?;
        if (m_dates, m_assets) != (n_dates, n_assets) {
            return Err(PyValueError::new_err(format!(
                "tradable_mask shape ({m_dates}, {m_assets}) does not match raw_weights shape ({n_dates}, {n_assets})"
            )));
        }
        let proj =
            validate_and_project_direct_weights(&w_flat, &m_flat, n_dates, n_assets, &self.inner)
                .map_err(alfars_lab::LabError::Strat)
                .map_err(lab_err)?;
        Array2::from_shape_vec((n_dates, n_assets), proj)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
            .map(|a| a.into_pyarray(py))
    }

    pub(crate) fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("max_abs_weight", self.inner.max_abs_weight)?;
        d.set_item("max_gross_exposure", self.inner.max_gross_exposure)?;
        d.set_item(
            "net_exposure_bounds",
            PyList::new(
                py,
                [
                    self.inner.net_exposure_bounds.0,
                    self.inner.net_exposure_bounds.1,
                ],
            )?,
        )?;
        d.set_item("long_only", self.inner.long_only)?;
        d.set_item("zero_non_tradable", self.inner.zero_non_tradable)?;
        d.set_item("renormalize_after_mask", self.inner.renormalize_after_mask)?;
        Ok(d)
    }

    #[classmethod]
    pub(crate) fn from_dict(_cls: &Bound<'_, PyType>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let entries = mapping_entries(data, "DirectWeightsGuardrail.from_dict()")?;
        let mut inner = DirectWeightsGuardrail::default();
        for (k, v) in entries {
            match k.as_str() {
                "max_abs_weight" => inner.max_abs_weight = v.extract()?,
                "max_gross_exposure" => inner.max_gross_exposure = v.extract()?,
                "net_exposure_bounds" => {
                    inner.net_exposure_bounds =
                        extract_bounds_pair(&v, "DirectWeightsGuardrail.net_exposure_bounds")?;
                }
                "long_only" => inner.long_only = v.extract()?,
                "zero_non_tradable" => inner.zero_non_tradable = v.extract()?,
                "renormalize_after_mask" => inner.renormalize_after_mask = v.extract()?,
                other => {
                    return Err(PyTypeError::new_err(format!(
                        "DirectWeightsGuardrail.from_dict() got unexpected field {other:?}"
                    )));
                }
            }
        }
        inner
            .validate()
            .map_err(alfars_lab::LabError::Strat)
            .map_err(lab_err)?;
        Ok(Self { inner })
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(rhs) = other.extract::<PyRef<'_, PyDirectWeightsGuardrail>>() else {
            return Ok(py.NotImplemented());
        };
        match op {
            CompareOp::Eq => Ok((self.inner == rhs.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            CompareOp::Ne => Ok((self.inner != rhs.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "DirectWeightsGuardrail(max_abs_weight={}, max_gross_exposure={}, net_exposure_bounds={:?}, long_only={})",
            self.inner.max_abs_weight,
            self.inner.max_gross_exposure,
            self.inner.net_exposure_bounds,
            if self.inner.long_only {
                "True"
            } else {
                "False"
            },
        )
    }
}

#[allow(
    dead_code,
    reason = "retain direct alfars_learn error helper link for future direct learn entrypoints"
)]
fn _use_learn_err(err: alfars_learn::LearnError) -> PyErr {
    learn_err_to_py(err)
}
