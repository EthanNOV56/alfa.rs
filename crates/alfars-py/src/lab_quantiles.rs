//! Quantile (`Q1..Q{groups}`) single and batch backtest implementations
//! backing `PyLab::backtest_quantiles` and `PyLab::backtest_quantiles_many`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

use alfars_lab::governance::trial_ledger::TrialLedgerMode;
use alfars_lab::{FactorBatchTrialOutcome, LabError, canonical_expr_hash};

use crate::conversions::{
    expand_tilde, extract_signal_matrix, lab_err, naive_date_to_temporal, normalize_naive_date,
    parse_fee_schedule, parse_role_thresholds, parse_warmup_arg, quantile_report_to_py_dict,
    unwrap_eval_many_envelope,
};
use crate::factor::PyFactor;
use crate::lab::{PyLab, checked_lab};
use crate::lab_backtest::{
    default_fee_for_schedule, parse_execution, parse_opt_cutoff, resolve_parsed_cutoff,
};
use crate::reports::{
    PyQuantileReport, PyQuantileReportCollection, new_quantile_collection_from_map,
    new_quantile_report_from_dict,
};
use crate::trial_ledger::{extract_scope_window, map_ledger_err};

pub(crate) fn parse_min_obs_policy(
    raw: &str,
) -> PyResult<alfars_lab::execution::t2_weights::QuantileMinObsPolicy> {
    match raw {
        "raise" => Ok(alfars_lab::execution::t2_weights::QuantileMinObsPolicy::Raise),
        "skip_day" => Ok(alfars_lab::execution::t2_weights::QuantileMinObsPolicy::SkipDay),
        other => Err(PyValueError::new_err(format!(
            "unknown min_obs_policy {other:?} (expected 'raise' or 'skip_day')"
        ))),
    }
}

fn canonical_expr_hash_for_signal(name: &str, sig: &Bound<'_, PyAny>) -> String {
    let fallback = format!("signal:{name}");
    if let Ok(factor) = sig.extract::<PyRef<'_, PyFactor>>() {
        return canonical_expr_hash(
            Some(factor.inner.expression()),
            Some(factor.inner.deterministic_fingerprint()),
            &fallback,
        );
    }
    canonical_expr_hash(None, None, &fallback)
}

/// Typed argument bundle for `backtest_quantiles_impl`.
pub(crate) struct BacktestQuantilesArgs<'a, 'py> {
    pub(crate) lab_ref: &'a PyLab,
    pub(crate) signal: &'a Bound<'py, PyAny>,
    pub(crate) groups: usize,
    pub(crate) rebalance_every: usize,
    pub(crate) warmup: Option<&'a Bound<'py, PyAny>>,
    pub(crate) active_start: Option<&'a Bound<'py, PyAny>>,
    pub(crate) oos_start: Option<&'a Bound<'py, PyAny>>,
    pub(crate) include_reverse_ls: bool,
    pub(crate) ic_horizon: usize,
    pub(crate) ic_horizons: Option<Vec<usize>>,
    pub(crate) ic_only: bool,
    pub(crate) return_series: bool,
    pub(crate) execution: &'a str,
    pub(crate) fee: Option<f64>,
    pub(crate) slippage: Option<f64>,
    pub(crate) buy_fee: Option<f64>,
    pub(crate) sell_fee: Option<f64>,
    pub(crate) buy_slippage: Option<f64>,
    pub(crate) sell_slippage: Option<f64>,
    pub(crate) fee_schedule: Option<&'a str>,
    pub(crate) booksize: f64,
    pub(crate) tradable: bool,
    pub(crate) cutoff: Option<&'a Bound<'py, PyAny>>,
    pub(crate) max_bytes: Option<u64>,
    pub(crate) max_threads: Option<usize>,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) role_thresholds: Option<&'a Bound<'py, PyAny>>,
    pub(crate) mr_bootstrap_reps: usize,
    pub(crate) mr_block_len: f64,
    pub(crate) mr_seed: u64,
    pub(crate) min_obs_policy: &'a str,
}

/// Native Rust quantile (`Q1..Q{groups}`) backtest returning `QuantileReport`.
pub(crate) fn backtest_quantiles_impl<'py>(
    py: Python<'py>,
    args: BacktestQuantilesArgs<'_, 'py>,
) -> PyResult<Bound<'py, PyQuantileReport>> {
    let BacktestQuantilesArgs {
        lab_ref,
        signal,
        groups,
        rebalance_every,
        warmup,
        active_start,
        oos_start,
        include_reverse_ls,
        ic_horizon,
        ic_horizons,
        ic_only,
        return_series,
        execution,
        fee,
        slippage,
        buy_fee,
        sell_fee,
        buy_slippage,
        sell_slippage,
        fee_schedule,
        booksize,
        tradable,
        cutoff,
        max_bytes,
        max_threads,
        cache_dir,
        role_thresholds,
        mr_bootstrap_reps,
        mr_block_len,
        mr_seed,
        min_obs_policy,
    } = args;
    // AF-058: structurally reject unlagged LivePrediction with LookaheadError
    if signal
        .extract::<PyRef<'_, super::pipeline::PyLivePrediction>>()
        .is_ok()
    {
        return Err(crate::LookaheadError::new_err(
            "lab.backtest_quantiles cannot accept an unlagged LivePrediction (lag_sessions=0)",
        ));
    }
    let (dates, instruments, values, valid_mask, outside_participation, lag_sessions) =
        extract_signal_matrix(signal, "backtest_quantiles")?;
    if lag_sessions != 1 {
        return Err(crate::LookaheadError::new_err(format!(
            "quantile backtest requires lag_sessions == 1, got {lag_sessions}"
        )));
    }
    let (min_warmup, auto_warmup) = parse_warmup_arg(warmup)?;
    let eff_warmup = match active_start {
        Some(a) if !a.is_none() => {
            let start_nd = normalize_naive_date(a, "active_start")?;
            let start_date = naive_date_to_temporal(start_nd)?;
            let start_td = alfars_core::time::TradingDate::from(start_date);
            let idx = dates.iter().position(|&d| d >= start_td).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "active_start {} is after the last signal date",
                    start_nd.format("%Y-%m-%d")
                ))
            })?;
            idx.max(min_warmup).max(1)
        }
        _ => min_warmup.max(1),
    };
    let exec_val = parse_execution(execution)?;
    let default_fee = default_fee_for_schedule(fee_schedule);
    let bf = buy_fee.unwrap_or_else(|| fee.unwrap_or(default_fee));
    let sf = sell_fee.unwrap_or_else(|| fee.unwrap_or(default_fee));
    let bs = buy_slippage.unwrap_or_else(|| slippage.unwrap_or(0.0));
    let ss = sell_slippage.unwrap_or_else(|| slippage.unwrap_or(0.0));
    let fee_schedule_val = parse_fee_schedule(fee_schedule)?;
    let parsed_role_thresholds = parse_role_thresholds(role_thresholds)?;
    let parsed_min_obs_policy = parse_min_obs_policy(min_obs_policy)?;
    if !mr_block_len.is_finite() || mr_block_len <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "mr_block_len must be finite positive (got {mr_block_len})"
        )));
    }
    let parsed_cutoff = parse_opt_cutoff(cutoff)?;
    let (oos_start_date, oos_str) = match oos_start {
        Some(o) if !o.is_none() => {
            let nd = normalize_naive_date(o, "oos_start")?;
            (
                Some(naive_date_to_temporal(nd)?),
                Some(nd.format("%Y-%m-%d").to_string()),
            )
        }
        _ => (None, None),
    };

    let mut lab = checked_lab(&lab_ref.inner)?;
    let research_cutoff = resolve_parsed_cutoff(&lab, parsed_cutoff, "backtest_quantiles")?;
    let symbols =
        alfars_lab::execution::t2_weights::resolve_symbols(&lab, &instruments).map_err(lab_err)?;
    let eff_bytes = max_bytes
        .or_else(|| lab.budget_max_bytes())
        .unwrap_or(8_589_934_592);
    let eff_threads = max_threads.or_else(|| lab.budget_max_threads());

    let request = alfars_lab::execution::t2_weights::QuantileBacktestRequest {
        dates,
        instruments,
        symbols,
        values,
        valid_mask,
        groups,
        rebalance_every,
        warmup: eff_warmup,
        auto_warmup,
        research_cutoff,
        booksize,
        cost: alfars_executor::MatrixCostDecl {
            buy_fee: bf,
            sell_fee: sf,
            buy_slippage: bs,
            sell_slippage: ss,
        },
        fee_schedule: fee_schedule_val,
        max_task_allocation_bytes: eff_bytes,
        max_threads: eff_threads,
        cache_dir: cache_dir.map(expand_tilde),
        ignore_tradability: !tradable,
        execution: exec_val,
        rebalance: alfars_lab::execution::t2_weights::ExplicitRebalance::Daily,
        outside_participation,
        include_reverse_ls,
        oos_start: oos_start_date,
        ic_horizon,
        ic_horizons,
        ic_only,
        return_series,
        role_thresholds: parsed_role_thresholds,
        mr_bootstrap_reps,
        mr_block_len,
        mr_seed,
        factor_name: None,
        min_obs_policy: parsed_min_obs_policy,
    };
    let report = alfars_lab::execution::t2_weights::run_quantile_backtest(&mut lab, &request)
        .map_err(|error| match error {
            LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
            other => lab_err(other),
        })?;
    drop(lab);
    let raw = quantile_report_to_py_dict(py, &report)?;
    new_quantile_report_from_dict(py, raw.bind(py), oos_str)
}

/// Typed argument bundle for `backtest_quantiles_many_impl`.
pub(crate) struct BacktestQuantilesManyArgs<'a, 'py> {
    pub(crate) lab_ref: &'a PyLab,
    pub(crate) factors: &'a Bound<'py, PyAny>,
    pub(crate) groups: usize,
    pub(crate) rebalance_every: usize,
    pub(crate) warmup: Option<&'a Bound<'py, PyAny>>,
    pub(crate) active_start: Option<&'a Bound<'py, PyAny>>,
    pub(crate) oos_start: Option<&'a Bound<'py, PyAny>>,
    pub(crate) include_reverse_ls: bool,
    pub(crate) ic_horizon: usize,
    pub(crate) ic_horizons: Option<Vec<usize>>,
    pub(crate) ic_only: bool,
    pub(crate) return_series: bool,
    pub(crate) execution: &'a str,
    pub(crate) fee: Option<f64>,
    pub(crate) slippage: Option<f64>,
    pub(crate) buy_fee: Option<f64>,
    pub(crate) sell_fee: Option<f64>,
    pub(crate) buy_slippage: Option<f64>,
    pub(crate) sell_slippage: Option<f64>,
    pub(crate) fee_schedule: Option<&'a str>,
    pub(crate) booksize: f64,
    pub(crate) tradable: bool,
    pub(crate) cutoff: Option<&'a Bound<'py, PyAny>>,
    pub(crate) max_bytes: Option<u64>,
    pub(crate) max_threads: Option<usize>,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) role_thresholds: Option<&'a Bound<'py, PyAny>>,
    pub(crate) mr_bootstrap_reps: usize,
    pub(crate) mr_block_len: f64,
    pub(crate) mr_seed: u64,
    pub(crate) ignore_failures: bool,
    pub(crate) min_obs_policy: &'a str,
    pub(crate) ledger_scope: Option<&'a Bound<'py, PyAny>>,
    pub(crate) ledger_horizon: Option<usize>,
}

/// Parallel batch quantile evaluation returning `QuantileReportCollection`.
pub(crate) fn backtest_quantiles_many_impl<'py>(
    py: Python<'py>,
    args: BacktestQuantilesManyArgs<'_, 'py>,
) -> PyResult<Bound<'py, PyQuantileReportCollection>> {
    let BacktestQuantilesManyArgs {
        lab_ref,
        factors,
        groups,
        rebalance_every,
        warmup,
        active_start,
        oos_start,
        include_reverse_ls,
        ic_horizon,
        ic_horizons,
        ic_only,
        return_series,
        execution,
        fee,
        slippage,
        buy_fee,
        sell_fee,
        buy_slippage,
        sell_slippage,
        fee_schedule,
        booksize,
        tradable,
        cutoff,
        max_bytes,
        max_threads,
        cache_dir,
        role_thresholds,
        mr_bootstrap_reps,
        mr_block_len,
        mr_seed,
        ignore_failures,
        min_obs_policy,
        ledger_scope,
        ledger_horizon,
    } = args;
    // AF-045 / AF-097 / AF-139: auto-unwrap dict returned by `lab.factor.eval_many(...)`
    // (`{'factors': ..., 'failed': ..., 'failures': ...}`), failing loudly on `failed > 0`
    // unless `ignore_failures=True` explicitly opts into isolating failed factors.
    let mut unwrapped_factors: Option<Bound<'py, PyAny>> = None;
    let mut failures_map: BTreeMap<String, String> = BTreeMap::new();
    if !ignore_failures {
        if let Some(factors_dict) = unwrap_eval_many_envelope(factors, "backtest_quantiles_many")? {
            unwrapped_factors = Some(factors_dict.into_any());
        }
    } else if let Ok(dict) = factors.cast::<pyo3::types::PyDict>()
        && let Some(inner_facs) = dict.get_item("factors")?
        && inner_facs.is_instance_of::<pyo3::types::PyDict>()
    {
        if let Some(fails_obj) = dict.get_item("failures")?
            && let Ok(items) = fails_obj.call_method0("items")
        {
            for entry in items.try_iter()? {
                let (k, v): (Bound<'py, PyAny>, Bound<'py, PyAny>) = entry?.extract()?;
                let ks = k
                    .extract::<String>()
                    .unwrap_or_else(|_| k.str().map(|s| s.to_string()).unwrap_or_default());
                let vs = v
                    .extract::<String>()
                    .unwrap_or_else(|_| v.str().map(|s| s.to_string()).unwrap_or_default());
                failures_map.insert(ks, vs);
            }
        }
        unwrapped_factors = Some(inner_facs);
    }
    let eff_factors = unwrapped_factors.as_ref().unwrap_or(factors);

    let mut named_signals: Vec<(String, Bound<'py, PyAny>)> = Vec::new();
    if let Ok(items) = eff_factors.call_method0("items") {
        for entry in items.try_iter()? {
            let (k, v): (String, Bound<'py, PyAny>) = entry?.extract()?;
            named_signals.push((k, v));
        }
    } else {
        for entry in eff_factors.try_iter()? {
            let (k, v): (String, Bound<'py, PyAny>) = entry?.extract()?;
            named_signals.push((k, v));
        }
    }

    let (min_warmup, auto_warmup) = parse_warmup_arg(warmup)?;
    let exec_val = parse_execution(execution)?;
    let default_fee = default_fee_for_schedule(fee_schedule);
    let bf = buy_fee.unwrap_or_else(|| fee.unwrap_or(default_fee));
    let sf = sell_fee.unwrap_or_else(|| fee.unwrap_or(default_fee));
    let bs = buy_slippage.unwrap_or_else(|| slippage.unwrap_or(0.0));
    let ss = sell_slippage.unwrap_or_else(|| slippage.unwrap_or(0.0));
    let fee_schedule_val = parse_fee_schedule(fee_schedule)?;
    let parsed_role_thresholds = parse_role_thresholds(role_thresholds)?;
    let parsed_min_obs_policy = parse_min_obs_policy(min_obs_policy)?;
    if let Some(h) = ledger_horizon
        && h == 0
    {
        return Err(PyValueError::new_err("ledger_horizon must be >= 1 (got 0)"));
    }
    let explicit_ledger_scope: Option<(String, String)> = match ledger_scope {
        Some(s) if !s.is_none() => Some(extract_scope_window(s, "ledger_scope")?),
        _ => None,
    };
    if !mr_block_len.is_finite() || mr_block_len <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "mr_block_len must be finite positive (got {mr_block_len})"
        )));
    }
    let active_start_date = match active_start {
        Some(a) if !a.is_none() => Some(naive_date_to_temporal(normalize_naive_date(
            a,
            "active_start",
        )?)?),
        _ => None,
    };
    let (oos_start_date, oos_str) = match oos_start {
        Some(o) if !o.is_none() => {
            let nd = normalize_naive_date(o, "oos_start")?;
            (
                Some(naive_date_to_temporal(nd)?),
                Some(nd.format("%Y-%m-%d").to_string()),
            )
        }
        _ => (None, None),
    };

    let parsed_cutoff = parse_opt_cutoff(cutoff)?;
    let cache_path = cache_dir.map(expand_tilde);

    // Extract all Python signal inputs BEFORE acquiring `Mutex<AlfarsLab>` so
    // arbitrary Python getters/iterators never execute with the lab mutex held.
    struct ExtractedQuantileSignal {
        name: String,
        dates: Vec<alfars_core::time::TradingDate>,
        instruments: Vec<alfars_core::ids::InstrumentId>,
        values: Vec<f64>,
        valid_mask: Vec<bool>,
        outside_participation: Option<Vec<bool>>,
        eff_warmup: usize,
    }
    let mut extracted_signals = Vec::with_capacity(named_signals.len());
    let mut expr_hashes: BTreeMap<String, String> = BTreeMap::new();
    let mut fallback_window: Option<(String, String)> = None;
    for (name, sig) in named_signals {
        if sig
            .extract::<PyRef<'_, super::pipeline::PyLivePrediction>>()
            .is_ok()
        {
            return Err(crate::LookaheadError::new_err(format!(
                "quantile backtest for {name:?} cannot accept an unlagged LivePrediction (lag_sessions=0)"
            )));
        }
        let expr_hash = canonical_expr_hash_for_signal(&name, &sig);
        expr_hashes.insert(name.clone(), expr_hash);
        let (dates, instruments, values, valid_mask, outside_participation, lag_sessions) =
            extract_signal_matrix(&sig, "backtest_quantiles_many")?;
        if lag_sessions != 1 {
            return Err(crate::LookaheadError::new_err(format!(
                "quantile backtest for {name:?} requires lag_sessions == 1, got {lag_sessions}"
            )));
        }
        let eff_warmup = if let Some(start_date) = active_start_date {
            let start_td = alfars_core::time::TradingDate::from(start_date);
            let idx = dates.iter().position(|&d| d >= start_td).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "active_start is after the last signal date for {name:?}"
                ))
            })?;
            idx.max(min_warmup).max(1)
        } else {
            min_warmup.max(1)
        };
        if fallback_window.is_none()
            && let (Some(start_d), Some(end_d)) = (
                dates.get(eff_warmup).or_else(|| dates.first()),
                dates.last(),
            )
        {
            fallback_window = Some((
                crate::conversions::fmt_trading_day(start_d),
                crate::conversions::fmt_trading_day(end_d),
            ));
        }
        extracted_signals.push(ExtractedQuantileSignal {
            name,
            dates,
            instruments,
            values,
            valid_mask,
            outside_participation,
            eff_warmup,
        });
    }

    let mut lab = checked_lab(&lab_ref.inner)?;
    let research_cutoff = resolve_parsed_cutoff(&lab, parsed_cutoff, "backtest_quantiles_many")?;
    let eff_bytes = max_bytes
        .or_else(|| lab.budget_max_bytes())
        .unwrap_or(8_589_934_592);
    let eff_threads = max_threads.or_else(|| lab.budget_max_threads());

    let mut batch_items = Vec::with_capacity(extracted_signals.len());
    for sig in extracted_signals {
        let symbols = alfars_lab::execution::t2_weights::resolve_symbols(&lab, &sig.instruments)
            .map_err(lab_err)?;
        let factor_name = Some(sig.name.clone());
        batch_items.push((
            sig.name,
            alfars_lab::execution::t2_weights::QuantileBacktestRequest {
                dates: sig.dates,
                instruments: sig.instruments,
                symbols,
                values: sig.values,
                valid_mask: sig.valid_mask,
                groups,
                rebalance_every,
                warmup: sig.eff_warmup,
                auto_warmup,
                research_cutoff,
                booksize,
                cost: alfars_executor::MatrixCostDecl {
                    buy_fee: bf,
                    sell_fee: sf,
                    buy_slippage: bs,
                    sell_slippage: ss,
                },
                fee_schedule: fee_schedule_val,
                max_task_allocation_bytes: eff_bytes,
                max_threads: eff_threads,
                cache_dir: cache_path.clone(),
                ignore_tradability: !tradable,
                execution: exec_val,
                rebalance: alfars_lab::execution::t2_weights::ExplicitRebalance::Daily,
                outside_participation: sig.outside_participation,
                include_reverse_ls,
                oos_start: oos_start_date,
                ic_horizon,
                ic_horizons: ic_horizons.clone(),
                ic_only,
                return_series,
                role_thresholds: parsed_role_thresholds,
                mr_bootstrap_reps,
                mr_block_len,
                mr_seed,
                factor_name,
                min_obs_policy: parsed_min_obs_policy,
            },
        ));
    }

    let (reports, batch_failures) =
        alfars_lab::execution::t2_weights::run_quantile_backtest_many_ext(
            &mut lab,
            batch_items,
            eff_threads,
            ignore_failures,
        )
        .map_err(|error| match error {
            LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
            other => lab_err(other),
        })?;
    for (k, v) in batch_failures {
        failures_map.insert(k, v);
    }

    // AF-099: Auto-record every evaluated factor (including failed/sparse trials) when TrialLedgerMode::Record is active.
    let mut cum_fdr: BTreeMap<String, (f64, f64)> = BTreeMap::new();
    if lab.trial_ledger_mode() == TrialLedgerMode::Record {
        let scope_window = if let Some(sw) = explicit_ledger_scope {
            sw
        } else if let Some((_, first_rep)) = reports.first() {
            (
                first_rep.window_active[0].clone(),
                first_rep.window_active[1].clone(),
            )
        } else {
            fallback_window.unwrap_or_default()
        };
        let target_h = ledger_horizon.unwrap_or(ic_horizon);
        let exec_str = match exec_val {
            alfars_lab::execution::t2_weights::ExplicitExecution::Open => "open",
            alfars_lab::execution::t2_weights::ExplicitExecution::Vwap => "vwap",
            alfars_lab::execution::t2_weights::ExplicitExecution::Close => "close",
        };
        let label_spec = format!("rank_ic_{exec_str}_h{target_h}");

        let mut outcomes: Vec<FactorBatchTrialOutcome> =
            Vec::with_capacity(reports.len() + failures_map.len());
        for (name, rep) in &reports {
            let ic_summary = if let Some(decay_entry) =
                rep.ic_decay.as_ref().and_then(|m| m.get(&target_h))
            {
                match exec_val {
                    alfars_lab::execution::t2_weights::ExplicitExecution::Open => &decay_entry.open,
                    alfars_lab::execution::t2_weights::ExplicitExecution::Vwap => &decay_entry.vwap,
                    alfars_lab::execution::t2_weights::ExplicitExecution::Close => {
                        &decay_entry.close
                    }
                }
            } else {
                match exec_val {
                    alfars_lab::execution::t2_weights::ExplicitExecution::Open => &rep.rank_ic_open,
                    alfars_lab::execution::t2_weights::ExplicitExecution::Vwap => &rep.rank_ic_vwap,
                    alfars_lab::execution::t2_weights::ExplicitExecution::Close => {
                        &rep.rank_ic_close
                    }
                }
            };
            let expr_hash = expr_hashes
                .get(name)
                .cloned()
                .unwrap_or_else(|| canonical_expr_hash(None, None, &format!("signal:{name}")));
            outcomes.push(FactorBatchTrialOutcome {
                factor_name: name.clone(),
                expr_hash,
                mean_ic: ic_summary.mean_rank_ic,
                hac_t: ic_summary.t_stat_hac,
                p_value: ic_summary.p_value,
            });
        }

        for name in failures_map.keys() {
            let expr_hash = expr_hashes
                .get(name)
                .cloned()
                .unwrap_or_else(|| canonical_expr_hash(None, None, &format!("failed:{name}")));
            outcomes.push(FactorBatchTrialOutcome {
                factor_name: name.clone(),
                expr_hash,
                mean_ic: 0.0,
                hac_t: 0.0,
                p_value: 1.0,
            });
        }

        let mut all_fdr = lab
            .record_and_query_factor_batch_trials(scope_window, &label_spec, &outcomes)
            .map_err(map_ledger_err)?;
        for (name, _) in &reports {
            if let Some(pair) = all_fdr.remove(name) {
                cum_fdr.insert(name.clone(), pair);
            }
        }
    }
    drop(lab);

    let mut wrapped = Vec::with_capacity(reports.len());
    for (name, report) in reports {
        let raw = quantile_report_to_py_dict(py, &report)?;
        let qr = new_quantile_report_from_dict(py, raw.bind(py), oos_str.clone())?;
        wrapped.push((name, qr));
    }
    new_quantile_collection_from_map(py, wrapped, failures_map, cum_fdr)
}
