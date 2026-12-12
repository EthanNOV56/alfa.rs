//! Equal-weight benchmark (`benchmark_impl`) and multi-target comparison
//! (`backtest_many_impl`).

use std::collections::BTreeMap;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyModule, PyTuple};

use alfars_lab::StrategyBatchTrialInput;
use alfars_lab::governance::trial_ledger::TrialLedgerMode;

use super::parse::{BacktestArgs, BenchmarkArgs, extract_execution_spec};
use super::single::backtest_impl;
use crate::conversions::{OptArg, normalize_naive_date};
use crate::factor::PyFactor;
use crate::lab::{PyLab, checked_lab};
use crate::ns::factor_ops::{EvalFactorArgs, eval_factor_inner};
use crate::opt_spec::PyBookSpec;
use crate::reports::{
    PyBacktestComparison, PyBacktestResult, PyBacktestSpec, apply_execution_spec_overrides,
    extract_f64_vec, extract_string_vec, new_backtest_comparison,
};
use crate::trial_ledger::map_ledger_err;

/// Frictionless equal-weight benchmark (`lab.benchmark`).
pub(crate) fn benchmark_impl<'py>(
    py: Python<'py>,
    args: BenchmarkArgs<'_, 'py>,
) -> PyResult<Bound<'py, PyBacktestResult>> {
    let BenchmarkArgs {
        lab_ref,
        mask,
        method,
        window,
        execution,
        tradable,
        cutoff,
    } = args;
    if method != "equal_weight" {
        return Err(PyValueError::new_err(format!(
            "unsupported benchmark method {method:?} (expected 'equal_weight')"
        )));
    }
    let eff_mask = lab_ref.resolve_mask_any(py, &mask)?;
    let (bm_sig, bm_name): (Bound<'py, PyAny>, String) = match eff_mask {
        Some(m_py) => {
            let m = m_py.bind(py);
            if m.extract::<PyRef<'_, PyFactor>>().is_ok() {
                (m.clone(), "Benchmark".to_string())
            } else if let Ok(s) = m.extract::<String>() {
                // AF-043: evaluate constant 1.0 inside mask=s so registered DataSpec UniverseSpec
                // names resolve through the universe mask chain rather than as panel field names.
                let fac = eval_factor_inner(EvalFactorArgs {
                    lab_ref,
                    expression: "where(is_finite(close), 1.0, nan)".to_string(),
                    direction: "long",
                    universe: None,
                    mask: Some(s.clone()),
                    market: "CN",
                    max_bytes: None,
                    max_threads: None,
                    cache_dir: None,
                })?;
                (Bound::new(py, fac)?.into_any(), format!("EW({s})"))
            } else {
                return Err(PyTypeError::new_err(
                    "benchmark mask must be a str, Factor, or None",
                ));
            }
        }
        None => {
            let fac = eval_factor_inner(EvalFactorArgs {
                lab_ref,
                expression: "gt(close, 0)".to_string(),
                direction: "long",
                universe: None,
                mask: None,
                market: "CN",
                max_bytes: None,
                max_threads: None,
                cache_dir: None,
            })?;
            (Bound::new(py, fac)?.into_any(), "Benchmark".to_string())
        }
    };
    let n_syms: usize = if let Ok(f) = bm_sig.extract::<PyRef<'_, PyFactor>>() {
        f.inner.instruments().len()
    } else {
        0
    };
    let res = backtest_impl(
        py,
        BacktestArgs {
            lab_ref,
            target: &bm_sig,
            dates: None,
            codes: None,
            optimizer: None,
            exec: None,
            window,
            top_k: Some(n_syms.max(100_000)),
            top_hold: None,
            rebalance_every: 1,
            warmup: 1,
            min_score: None,
            fallback: None,
            tier: OptArg::Unset,
            mode: "auto",
            execution: OptArg::Set(execution.to_string()),
            fee: OptArg::Set(Some(0.0)),
            slippage: OptArg::Set(Some(0.0)),
            buy_fee: OptArg::Set(Some(0.0)),
            sell_fee: OptArg::Set(Some(0.0)),
            buy_slippage: OptArg::Set(Some(0.0)),
            sell_slippage: OptArg::Set(Some(0.0)),
            fee_schedule: OptArg::Set(None),
            booksize: OptArg::Unset,
            sizing: OptArg::Set(Some("nav".to_string())),
            allow_cash: OptArg::Set(true),
            tradable: OptArg::Set(tradable),
            limit_rule: OptArg::Set("none".to_string()),
            lot_size: OptArg::Set(None),
            slippage_model: OptArg::Set("flat".to_string()),
            impact_bps: OptArg::Unset,
            adv_floor: OptArg::Unset,
            adv_field: OptArg::Unset,
            min_trade_delta: OptArg::Unset,
            outside_participation: None,
            universe: None,
            cutoff,
            max_bytes: None,
            max_threads: None,
            cache_dir: None,
            lot_rounding: OptArg::Set("floor".to_string()),
            extra_lag_sessions: OptArg::Set(0),
            contract_multiplier: OptArg::Set(None),
            min_commission: OptArg::Set(0.0),
        },
    )?;
    PyBacktestResult::set_name(&res, Some(bm_name));
    Ok(res)
}

/// Heterogeneous multi-target backtest comparison (`lab.backtest_many`).
pub(crate) fn backtest_many_impl<'py>(
    py: Python<'py>,
    lab_bound: &Bound<'py, PyLab>,
    targets: &Bound<'py, PyAny>,
    exec: Option<&Bound<'py, PyAny>>,
    window: Option<&Bound<'py, PyAny>>,
    benchmark: Option<&Bound<'py, PyAny>>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyBacktestComparison>> {
    let is_map = if targets.cast::<PyDict>().is_ok() {
        true
    } else if let Ok(abc) = PyModule::import(py, "collections.abc")
        && let Ok(mc) = abc.getattr("Mapping")
    {
        targets.is_instance(&mc).unwrap_or(false)
    } else {
        false
    };
    if !is_map {
        let ty = targets
            .get_type()
            .name()
            .map(|n| n.to_string())
            .unwrap_or_else(|_| "unknown".to_string());
        return Err(PyTypeError::new_err(format!(
            "targets must be a Mapping[str, target] (got {ty})"
        )));
    }
    let bm_opt: Option<Py<PyBacktestResult>> = match benchmark {
        None => None,
        Some(b) if b.is_none() => None,
        Some(b) => Some(b.cast::<PyBacktestResult>()?.clone().unbind()),
    };
    let bm_name = bm_opt
        .as_ref()
        .and_then(|b| b.bind(py).borrow().getattr_name())
        .unwrap_or_else(|| "Benchmark".to_string());

    let default_base_exec = {
        let lab_ref = lab_bound.borrow();
        extract_execution_spec(exec, &lab_ref)?
    };
    let mut shared_eff_exec = default_base_exec.clone();
    if let Some(kw) = kwargs {
        apply_execution_spec_overrides(&mut shared_eff_exec, kw)?;
    }
    let shared_exec_fp = shared_eff_exec.fingerprint();

    let (win_bounds, window_iso) = match window {
        Some(w) if !w.is_none() => {
            let items: Vec<Bound<'py, PyAny>> = w.try_iter()?.collect::<PyResult<Vec<_>>>()?;
            let [s_obj, e_obj] = items.as_slice() else {
                return Err(PyValueError::new_err("window must be a (start, end) pair"));
            };
            let s_nd = normalize_naive_date(s_obj, "window[0]")?;
            let e_nd = normalize_naive_date(e_obj, "window[1]")?;
            (
                Some((s_obj.clone(), e_obj.clone())),
                Some((
                    s_nd.format("%Y-%m-%d").to_string(),
                    e_nd.format("%Y-%m-%d").to_string(),
                )),
            )
        }
        _ => (None, None),
    };

    let mut results: Vec<(String, Bound<'py, PyBacktestResult>)> = Vec::new();
    let mut exec_fps: Vec<String> = Vec::new();
    for entry in targets.call_method0("items")?.try_iter()? {
        let (name_obj, item): (Bound<'py, PyAny>, Bound<'py, PyAny>) = entry?.extract()?;
        let key = name_obj.str()?.to_string();
        let (res, exec_fp): (Bound<'py, PyBacktestResult>, String) =
            if let Ok(existing) = item.cast::<PyBacktestResult>() {
                let sliced = if let Some((ref s, ref e)) = win_bounds {
                    PyBacktestResult::slice_inner(existing, py, s, Some(e))?
                } else {
                    existing.clone()
                };
                (sliced, shared_exec_fp.clone())
            } else if let Ok(spec_ref) = item.extract::<PyRef<'_, PyBacktestSpec>>() {
                let merged = PyDict::new(py);
                if let Some(kw) = kwargs {
                    merged.update(kw.as_mapping())?;
                }
                merged.update(spec_ref.kwargs.bind(py).as_mapping())?;
                let mut item_exec = match spec_ref.exec.as_ref().map(|e| e.bind(py)) {
                    Some(e) if !e.is_none() => {
                        let lab_ref = lab_bound.borrow();
                        extract_execution_spec(Some(e), &lab_ref)?
                    }
                    _ => default_base_exec.clone(),
                };
                apply_execution_spec_overrides(&mut item_exec, &merged)?;
                let item_exec_fp = item_exec.fingerprint();
                if let Some(ref opt_py) = spec_ref.optimizer {
                    merged.set_item("optimizer", opt_py.bind(py))?;
                }
                if let Some(ref ex_py) = spec_ref.exec {
                    merged.set_item("exec", ex_py.bind(py))?;
                } else if let Some(ex) = exec
                    && !ex.is_none()
                {
                    merged.set_item("exec", ex)?;
                }
                if !merged.contains("window")?
                    && let Some(w) = window
                    && !w.is_none()
                {
                    merged.set_item("window", w)?;
                }
                let tgt = spec_ref.target.clone_ref(py);
                drop(spec_ref);
                let out = lab_bound.call_method("backtest", (tgt.bind(py),), Some(&merged))?;
                (out.cast_into::<PyBacktestResult>()?, item_exec_fp)
            } else if let Ok(tup) = item.cast::<PyTuple>()
                && tup.len() == 2
                && tup.get_item(1)?.extract::<PyRef<'_, PyBookSpec>>().is_ok()
            {
                let merged = PyDict::new(py);
                if let Some(kw) = kwargs {
                    merged.update(kw.as_mapping())?;
                }
                merged.set_item("optimizer", tup.get_item(1)?)?;
                if let Some(ex) = exec
                    && !ex.is_none()
                {
                    merged.set_item("exec", ex)?;
                }
                if let Some(w) = window
                    && !w.is_none()
                {
                    merged.set_item("window", w)?;
                }
                let out = lab_bound.call_method("backtest", (tup.get_item(0)?,), Some(&merged))?;
                (out.cast_into::<PyBacktestResult>()?, shared_exec_fp.clone())
            } else {
                let merged = PyDict::new(py);
                if let Some(kw) = kwargs {
                    merged.update(kw.as_mapping())?;
                }
                if let Some(ex) = exec
                    && !ex.is_none()
                {
                    merged.set_item("exec", ex)?;
                }
                if let Some(w) = window
                    && !w.is_none()
                {
                    merged.set_item("window", w)?;
                }
                let out = lab_bound.call_method("backtest", (&item,), Some(&merged))?;
                (out.cast_into::<PyBacktestResult>()?, shared_exec_fp.clone())
            };
        PyBacktestResult::set_name(&res, Some(key.clone()));
        exec_fps.push(exec_fp);
        results.push((key, res));
    }

    // AF-099: Auto-record strategy trials and enrich comparison with cumulative (n_eff, dsr_cum)
    // when TrialLedgerMode::Record is active on `lab`.
    let is_record_mode = {
        let lab_ref = lab_bound.borrow();
        let guard = checked_lab(&lab_ref.inner)?;
        guard.trial_ledger_mode() == TrialLedgerMode::Record
    };
    let ledger_dsr: BTreeMap<String, (f64, f64)> = if is_record_mode {
        let mut trial_inputs: Vec<StrategyBatchTrialInput> = Vec::with_capacity(results.len());
        for ((name, res), exec_fp) in results.iter().zip(exec_fps.iter()) {
            let res_ref = res.borrow();
            let dict = res_ref.as_dict(py);
            let dates = extract_string_vec(dict, "dates")?;
            let returns = extract_f64_vec(dict, "returns")?;
            if dates.is_empty() || dates.len() != returns.len() {
                continue;
            }
            let sharpe_ann = dict
                .get_item("summary")?
                .and_then(|s| {
                    if let Ok(sd) = s.cast::<PyDict>() {
                        sd.get_item("sharpe").ok().flatten()
                    } else {
                        s.call_method1("get", ("sharpe",)).ok()
                    }
                })
                .and_then(|v| {
                    if v.is_none() || v.is_instance_of::<PyBool>() {
                        None
                    } else {
                        v.extract::<f64>().ok().filter(|f| f.is_finite())
                    }
                })
                .unwrap_or(f64::NAN);
            let eval_window = window_iso.clone().unwrap_or_else(|| {
                let first = dates.first().cloned().unwrap_or_default();
                let last = dates.last().cloned().unwrap_or_default();
                (first, last)
            });
            trial_inputs.push(StrategyBatchTrialInput {
                strategy_name: name.clone(),
                pipeline_fingerprint: format!("backtest_many:{name}"),
                exec_fingerprint: exec_fp.clone(),
                eval_window,
                sharpe_ann,
                daily_dates: dates,
                daily_returns: returns,
            });
        }
        let lab_ref = lab_bound.borrow();
        let guard = checked_lab(&lab_ref.inner)?;
        guard
            .record_and_query_strategy_batch_trials(&trial_inputs)
            .map_err(map_ledger_err)?
    } else {
        BTreeMap::new()
    };

    new_backtest_comparison(py, results, bm_opt, bm_name, ledger_dsr)
}
