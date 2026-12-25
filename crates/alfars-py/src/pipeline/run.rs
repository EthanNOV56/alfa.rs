//! Single-pipeline and batch multi-pipeline orchestration bridges backing
//! `AlfarsLab.run_pipeline(...)` and `AlfarsLab.run_pipelines(...)`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use alfars_lab::pipeline::runner::{
    ExternalFactorPanel, PipelineBatchEntry, PipelineBatchOptions, PipelineBatchOutcome,
    PipelineBookConfig, PipelineModelOutput, PipelineRunOptions, PipelineRunOutcome,
    PipelineRunner, PipelineSignalOutput,
};
use alfars_lab::pipeline::{PipelineSpec, UniverseSpecDto};

use super::helpers::{
    mapping_entries, opt_window_to_naive_pair, pipeline_lab_err, py_type_name, universe_dto_to_py,
};
use super::results::{PyPipelineComparison, PyPipelineRun};
use super::spec::{PyPipeline, external_factor_panels, resolve_pipeline_book_config};
use crate::conversions::explicit_report_to_py_dict;
use crate::factor::PyFactor;
use crate::lab::{DetachedLabError, PyLab, checked_lab, checked_lab_detached};
use crate::ns::PyOnlineExpertResult;
use crate::opt_spec::PyOptResult;
use crate::reports::{PyBacktestComparison, new_backtest_result_from_mapping};
use crate::strat::{
    PyStratLgbmResearch, PyStratLinearResearch, PyStratNeuralResearch, PyStratPreview,
};

struct ResolvedRunSymbols {
    factor_syms: Vec<Option<Vec<String>>>,
    model_syms: Vec<Option<Vec<String>>>,
    signal_syms: Option<Vec<String>>,
}

fn resolve_pipeline_run_symbols(
    guard: &alfars_lab::AlfarsLab,
    out: &PipelineRunOutcome,
) -> ResolvedRunSymbols {
    let factor_syms: Vec<Option<Vec<String>>> = out
        .factors
        .iter()
        .map(|(_, rec)| {
            alfars_lab::execution::t2_weights::resolve_symbols(guard, rec.instruments()).ok()
        })
        .collect();
    let model_syms: Vec<Option<Vec<String>>> = out
        .models
        .iter()
        .map(|(_, m)| match m {
            PipelineModelOutput::Linear(r) => alfars_lab::execution::t2_weights::resolve_symbols(
                guard,
                &r.baseline().signal.instruments,
            )
            .ok(),
            PipelineModelOutput::Lgbm(r) => alfars_lab::execution::t2_weights::resolve_symbols(
                guard,
                &r.baseline().signal.instruments,
            )
            .ok(),
            PipelineModelOutput::OnlineExpert(r) => {
                alfars_lab::execution::t2_weights::resolve_symbols(guard, r.instruments()).ok()
            }
            PipelineModelOutput::Neural(_) => None,
        })
        .collect();
    let signal_syms: Option<Vec<String>> = match &out.signal {
        PipelineSignalOutput::SingleModel(_) => None,
        PipelineSignalOutput::Factor(rec) => {
            alfars_lab::execution::t2_weights::resolve_symbols(guard, rec.instruments()).ok()
        }
        PipelineSignalOutput::Preview(prev) => {
            alfars_lab::execution::t2_weights::resolve_symbols(guard, &prev.signal.instruments).ok()
        }
    };
    ResolvedRunSymbols {
        factor_syms,
        model_syms,
        signal_syms,
    }
}

struct WrapPipelineRunArgs<'py, 'a> {
    lab: &'a Bound<'py, PyAny>,
    pipeline_obj: &'a Bound<'py, PyAny>,
    spec: &'a PipelineSpec,
    outcome: PipelineRunOutcome,
    syms: ResolvedRunSymbols,
    fit_win_iso: Option<(String, String)>,
    inf_win_iso: Option<(String, String)>,
    store_lab_ref: bool,
}

fn wrap_pipeline_run_outcome(
    py: Python<'_>,
    args: WrapPipelineRunArgs<'_, '_>,
) -> PyResult<PyPipelineRun> {
    let WrapPipelineRunArgs {
        lab,
        pipeline_obj,
        spec,
        outcome,
        syms,
        fit_win_iso,
        inf_win_iso,
        store_lab_ref,
    } = args;

    let factors_dict = PyDict::new(py);
    for ((k, rec), f_syms) in outcome.factors.into_iter().zip(syms.factor_syms) {
        factors_dict.set_item(k, Bound::new(py, PyFactor::new(rec, f_syms))?)?;
    }
    let n_factors = factors_dict.len();

    let models_out = PyDict::new(py);
    let mut model_py_objs: Vec<Py<PyAny>> = Vec::with_capacity(outcome.models.len());
    for ((m_name, m_out), m_syms) in outcome.models.into_iter().zip(syms.model_syms) {
        let obj: Bound<'_, PyAny> = match m_out {
            PipelineModelOutput::Linear(r) => Bound::new(
                py,
                PyStratLinearResearch {
                    inner: *r,
                    symbols: m_syms,
                },
            )?
            .into_any(),
            PipelineModelOutput::Lgbm(r) => Bound::new(
                py,
                PyStratLgbmResearch {
                    inner: *r,
                    symbols: m_syms,
                },
            )?
            .into_any(),
            PipelineModelOutput::OnlineExpert(r) => Bound::new(
                py,
                PyOnlineExpertResult {
                    inner: *r,
                    symbols: m_syms,
                },
            )?
            .into_any(),
            PipelineModelOutput::Neural(r) => Bound::new(
                py,
                PyStratNeuralResearch {
                    inner: *r,
                    symbols: m_syms,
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
        PipelineSignalOutput::Factor(rec) => Bound::new(py, PyFactor::new(*rec, syms.signal_syms))?
            .into_any()
            .unbind(),
        PipelineSignalOutput::Preview(prev) => Bound::new(
            py,
            PyStratPreview {
                inner: *prev,
                symbols: syms.signal_syms,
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
    let bt_py: Py<PyAny> = match (outcome.backtest, spec.execution.as_ref()) {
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
    pipeline_obj: &Bound<'_, PyAny>,
    fit_window: Option<&Bound<'_, PyAny>>,
    inference_window: Option<&Bound<'_, PyAny>>,
    max_threads: Option<usize>,
    run_backtest: bool,
) -> PyResult<PyPipelineRun> {
    let pipeline_ref = pipeline_obj
        .extract::<PyRef<'_, PyPipeline>>()
        .map_err(|_| {
            PyTypeError::new_err(format!(
                "pipeline must be a Pipeline (got {})",
                py_type_name(pipeline_obj)
            ))
        })?;
    let mut pipeline_clone = pipeline_ref.clone();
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

    let default_mask_py = lab.getattr("default_mask")?;
    let default_mask_str: Option<String> = default_mask_py
        .extract::<String>()
        .ok()
        .filter(|s| !s.is_empty());
    let opt_cfg = resolve_pipeline_book_config(py, &pipeline_clone, &default_mask_py)?;

    let py_lab_ref = lab.extract::<PyRef<'_, PyLab>>()?;
    let inner_arc = Arc::clone(&py_lab_ref.inner);
    let default_execution = py_lab_ref
        .session
        .lock()
        .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?
        .default_execution
        .clone();
    let record_ledger_active = checked_lab(&inner_arc)
        .map(|g| g.trial_ledger_mode() == alfars_lab::TrialLedgerMode::Record)
        .unwrap_or(false);
    drop(py_lab_ref);

    if pipeline_clone.spec.execution.is_none()
        && let Some(def_exec) = default_execution
    {
        pipeline_clone.spec.execution = Some(def_exec);
    }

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
        precomputed_factors: None,
        strategy_name_override: None,
        record_trial_ledger: true,
        fingerprint_override,
    };

    let spec_for_run = pipeline_clone.spec.clone();
    let (outcome, syms) = py
        .detach(move || {
            let mut guard = checked_lab_detached(&inner_arc)?;
            let out = PipelineRunner::run(&mut guard, &spec_for_run, &run_opts)
                .map_err(DetachedLabError::Lab)?;
            let syms = resolve_pipeline_run_symbols(&guard, &out);
            Ok((out, syms))
        })
        .map_err(|err: DetachedLabError| err.into_py_err(pipeline_lab_err))?;

    wrap_pipeline_run_outcome(
        py,
        WrapPipelineRunArgs {
            lab,
            pipeline_obj,
            spec: &pipeline_clone.spec,
            outcome,
            syms,
            fit_win_iso,
            inf_win_iso,
            store_lab_ref: true,
        },
    )
}

/// Typed internal argument bundle for `run_pipelines_for_lab`.
pub(crate) struct RunPipelinesArgs<'py, 'a> {
    pub(crate) pipelines: &'a Bound<'py, PyAny>,
    pub(crate) fit_window: Option<&'a Bound<'py, PyAny>>,
    pub(crate) inference_window: Option<&'a Bound<'py, PyAny>>,
    pub(crate) benchmark: Option<&'a Bound<'py, PyAny>>,
    pub(crate) benchmark_name: &'a str,
    pub(crate) max_threads: Option<usize>,
    pub(crate) run_backtest: bool,
}

/// Internal Rust orchestration entry point backing `AlfarsLab.run_pipelines(...)` (`AF-101`).
///
/// Thin PyO3 bridge delegating shared-factor deduplication, batch execution, and
/// `TrialLedger` `n_eff` / `dsr_cum` accounting to `PipelineRunner::run_pipelines_batch`.
pub(crate) fn run_pipelines_for_lab(
    py: Python<'_>,
    lab: &Bound<'_, PyAny>,
    args: RunPipelinesArgs<'_, '_>,
) -> PyResult<PyPipelineComparison> {
    let RunPipelinesArgs {
        pipelines,
        fit_window,
        inference_window,
        benchmark,
        benchmark_name,
        max_threads,
        run_backtest,
    } = args;

    let entries = mapping_entries(pipelines, "run_pipelines(pipelines)")?;
    if entries.is_empty() {
        return Err(PyValueError::new_err(
            "run_pipelines requires a non-empty {name: Pipeline} mapping",
        ));
    }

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

    let default_mask_py = lab.getattr("default_mask")?;
    let default_mask_str: Option<String> = default_mask_py
        .extract::<String>()
        .ok()
        .filter(|s| !s.is_empty());

    let py_lab_ref = lab.extract::<PyRef<'_, PyLab>>()?;
    let inner_arc = Arc::clone(&py_lab_ref.inner);
    let default_execution = py_lab_ref
        .session
        .lock()
        .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?
        .default_execution
        .clone();
    let record_ledger_active = checked_lab(&inner_arc)
        .map(|g| g.trial_ledger_mode() == alfars_lab::TrialLedgerMode::Record)
        .unwrap_or(false);
    drop(py_lab_ref);

    struct ParsedBatchPipe<'py> {
        name: String,
        obj: Bound<'py, PyAny>,
        pipe: PyPipeline,
        opt_cfg: Option<PipelineBookConfig>,
        ext_panels: BTreeMap<String, ExternalFactorPanel>,
        fp_override: Option<String>,
    }
    struct OwnedBatchInput {
        name: String,
        spec: PipelineSpec,
        opt_cfg: Option<PipelineBookConfig>,
        ext_panels: BTreeMap<String, ExternalFactorPanel>,
        fp_override: Option<String>,
    }

    let mut parsed_pipes: Vec<ParsedBatchPipe<'_>> = Vec::with_capacity(entries.len());
    let mut seen_univs: BTreeSet<String> = BTreeSet::new();
    let mut all_univ_dtos: Vec<UniverseSpecDto> = Vec::new();

    for (name, obj) in entries {
        let p_ref = obj.extract::<PyRef<'_, PyPipeline>>().map_err(|_| {
            PyTypeError::new_err(format!(
                "run_pipelines pipelines[{name:?}] must be a Pipeline (got {})",
                py_type_name(&obj)
            ))
        })?;
        let mut p_clone = p_ref.clone();
        drop(p_ref);
        if p_clone.spec.execution.is_none()
            && let Some(ref def_exec) = default_execution
        {
            p_clone.spec.execution = Some(def_exec.clone());
        }
        for dto in &p_clone.spec.universes {
            if seen_univs.insert(dto.name.clone()) {
                all_univ_dtos.push(dto.clone());
            }
        }
        let opt_cfg = resolve_pipeline_book_config(py, &p_clone, &default_mask_py)?;
        let ext_panels = external_factor_panels(&p_clone.external_factors);
        let fp_override = if run_backtest && record_ledger_active {
            Some(p_clone.fingerprint(py)?)
        } else {
            p_clone.fingerprint(py).ok()
        };
        parsed_pipes.push(ParsedBatchPipe {
            name,
            obj,
            pipe: p_clone,
            opt_cfg,
            ext_panels,
            fp_override,
        });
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

    let batch_opts = PipelineBatchOptions {
        fit_window: fit_win_nd,
        inference_window: inf_win_nd,
        default_mask: default_mask_str,
        max_threads,
        run_backtest,
        record_trial_ledger: true,
    };
    let owned_entries: Vec<OwnedBatchInput> = parsed_pipes
        .iter()
        .map(|entry| OwnedBatchInput {
            name: entry.name.clone(),
            spec: entry.pipe.spec.clone(),
            opt_cfg: entry.opt_cfg.clone(),
            ext_panels: entry.ext_panels.clone(),
            fp_override: entry.fp_override.clone(),
        })
        .collect();

    let (batch_outcome, sym_list): (PipelineBatchOutcome, Vec<ResolvedRunSymbols>) = py
        .detach(move || {
            let mut guard = checked_lab_detached(&inner_arc)?;
            let batch_entries: Vec<PipelineBatchEntry<'_>> = owned_entries
                .iter()
                .map(|entry| PipelineBatchEntry {
                    name: entry.name.clone(),
                    spec: &entry.spec,
                    optimizer: entry.opt_cfg.clone(),
                    external_factors: entry.ext_panels.clone(),
                    fingerprint_override: entry.fp_override.clone(),
                })
                .collect();
            let outcome =
                PipelineRunner::run_pipelines_batch(&mut guard, &batch_entries, &batch_opts)
                    .map_err(DetachedLabError::Lab)?;
            let syms: Vec<ResolvedRunSymbols> = outcome
                .runs
                .iter()
                .map(|(_, out)| resolve_pipeline_run_symbols(&guard, out))
                .collect();
            Ok((outcome, syms))
        })
        .map_err(|err: DetachedLabError| err.into_py_err(pipeline_lab_err))?;

    let runs_dict = PyDict::new(py);
    let bt_dict = PyDict::new(py);
    for (((name, outcome), syms), parsed) in batch_outcome
        .runs
        .into_iter()
        .zip(sym_list)
        .zip(parsed_pipes.iter())
    {
        let run = wrap_pipeline_run_outcome(
            py,
            WrapPipelineRunArgs {
                lab,
                pipeline_obj: &parsed.obj,
                spec: &parsed.pipe.spec,
                outcome,
                syms,
                fit_win_iso: fit_win_iso.clone(),
                inf_win_iso: inf_win_iso.clone(),
                store_lab_ref: true,
            },
        )?;
        if run.has_backtest {
            bt_dict.set_item(name.as_str(), run.backtest.bind(py))?;
        }
        runs_dict.set_item(name.as_str(), Bound::new(py, run)?)?;
    }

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

    Ok(PyPipelineComparison {
        runs: runs_dict.unbind(),
        comparison: cmp_obj.unbind(),
        n_eff: batch_outcome.n_eff,
        dsr_cum: batch_outcome.dsr_cum,
    })
}
