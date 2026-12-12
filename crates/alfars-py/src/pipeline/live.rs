//! Live close-of-day prediction bridge (`lag_sessions = 0`) backing
//! `AlfarsLab.predict_live(...)`.

use std::collections::BTreeMap;
use std::sync::Arc;

use chrono::NaiveDate;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use alfars_lab::pipeline::PipelineSpec;
use alfars_lab::pipeline::live_predict::UnknownInitialPolicy;
use alfars_lab::pipeline::runner::{
    ExternalFactorPanel, PipelineBookConfig, PipelineLiveOptions, PipelineRunner,
};
use alfars_strat::LiveRefitMode;

use super::helpers::{
    expr_to_pipeline_spec, is_mapping, mapping_entries, opt_window_to_naive_pair, pipeline_lab_err,
    universe_dto_to_py,
};
use super::live_prediction::PyLivePrediction;
use super::spec::{PyPipeline, book_spec_to_config, external_factor_panels};
use crate::conversions::{OptArg, lab_err, normalize_naive_date};
use crate::lab::{DetachedLabError, PyLab, checked_lab_detached};
use crate::opt_spec::PyBookSpec;

/// Typed internal argument bundle for `predict_live_for_lab`.
pub(crate) struct PredictLiveArgs<'py, 'a> {
    pub(crate) pipeline: &'a Bound<'py, PyAny>,
    pub(crate) as_of: Option<&'a Bound<'py, PyAny>>,
    pub(crate) fit_window: Option<&'a Bound<'py, PyAny>>,
    pub(crate) current_weights: Option<&'a Bound<'py, PyAny>>,
    pub(crate) optimizer: Option<&'a Bound<'py, PyAny>>,
    pub(crate) mask: OptArg<Option<Py<PyAny>>>,
    pub(crate) refit_mode: &'a str,
    pub(crate) unknown_initial_policy: &'a str,
    pub(crate) max_threads: Option<usize>,
}

/// Evaluate an unlagged (`lag_sessions = 0`) bar-`as_of <= cutoff` live prediction
/// for `T+1 Open` order generation (`AF-058`, `AF-092`..`AF-095`, `AF-104`, `AF-126`, `AF-128`, `AF-132`, `AF-133`).
pub(crate) fn predict_live_for_lab(
    py: Python<'_>,
    lab: &Bound<'_, PyAny>,
    args: PredictLiveArgs<'_, '_>,
) -> PyResult<PyLivePrediction> {
    let PredictLiveArgs {
        pipeline,
        as_of,
        fit_window,
        current_weights,
        optimizer,
        mask,
        refit_mode,
        unknown_initial_policy,
        max_threads,
    } = args;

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
    let (pred, warnings_out) = py
        .detach(move || {
            let mut guard = checked_lab_detached(&inner_arc)?;
            PipelineRunner::predict_live(&mut guard, &spec, &live_opts)
                .map_err(DetachedLabError::Lab)
        })
        .map_err(|err| err.into_py_err(pipeline_lab_err))?;

    if !warnings_out.is_empty() {
        let warnings_mod = py.import("warnings")?;
        for msg in warnings_out {
            warnings_mod.call_method1("warn", (msg,))?;
        }
    }

    Ok(PyLivePrediction { inner: pred })
}
