//! Quantile (`Q1..Q{groups}`) single and batch backtest implementations
//! backing `PyLab::backtest_quantiles` and `PyLab::backtest_quantiles_many`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use sha2::{Digest, Sha256};

use alfars_lab::LabError;
use alfars_lab::governance::trial_ledger::{TrialLedgerMode, TrialSplitRole};

use crate::conversions::{
    expand_tilde, extract_signal_matrix, lab_err, naive_date_to_temporal, normalize_naive_date,
    parse_fee_schedule, parse_role_thresholds, parse_warmup_arg, quantile_report_to_py_dict,
    unwrap_eval_many_envelope,
};
use crate::factor::PyFactor;
use crate::lab::{PyLab, checked_lab};
use crate::lab_backtest::{default_fee_for_schedule, parse_execution, resolve_cutoff};
use crate::reports::{
    PyQuantileReport, PyQuantileReportCollection, new_quantile_collection_from_map,
    new_quantile_report_from_dict,
};
use crate::trial_ledger::{
    build_factor_trial_record, build_scope_key, extract_scope_window, map_ledger_err,
};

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

fn sha256_hex(input: &str) -> String {
    let digest = Sha256::digest(input.as_bytes());
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn canonical_expr_hash_for_signal(name: &str, sig: &Bound<'_, PyAny>) -> String {
    if let Ok(factor) = sig.extract::<PyRef<'_, PyFactor>>() {
        let expr = factor.inner.expression().trim();
        if !expr.is_empty() {
            let operators = alfars_expr::OperatorRegistry::platform();
            if let Ok(checked) = alfars_expr::parse_checked_program(expr, &operators) {
                return checked.normalized().key().0.clone();
            }
            return sha256_hex(expr);
        }
        let fp = factor.inner.deterministic_fingerprint();
        if !fp.is_empty() {
            return sha256_hex(fp);
        }
    }
    sha256_hex(&format!("signal:{name}"))
}

/// Native Rust quantile (`Q1..Q{groups}`) backtest returning `QuantileReport`.
#[allow(
    clippy::too_many_arguments,
    reason = "PyO3 quantile backtest bridge mirrors public Python AlfarsLab.backtest_quantiles* keyword arguments"
)]
pub(crate) fn backtest_quantiles_impl<'py>(
    py: Python<'py>,
    lab_ref: &PyLab,
    signal: &Bound<'py, PyAny>,
    groups: usize,
    rebalance_every: usize,
    warmup: Option<&Bound<'py, PyAny>>,
    active_start: Option<&Bound<'py, PyAny>>,
    oos_start: Option<&Bound<'py, PyAny>>,
    include_reverse_ls: bool,
    ic_horizon: usize,
    ic_horizons: Option<Vec<usize>>,
    ic_only: bool,
    return_series: bool,
    execution: &str,
    fee: Option<f64>,
    slippage: Option<f64>,
    buy_fee: Option<f64>,
    sell_fee: Option<f64>,
    buy_slippage: Option<f64>,
    sell_slippage: Option<f64>,
    fee_schedule: Option<&str>,
    booksize: f64,
    tradable: bool,
    cutoff: Option<&Bound<'py, PyAny>>,
    max_bytes: Option<u64>,
    max_threads: Option<usize>,
    cache_dir: Option<PathBuf>,
    role_thresholds: Option<&Bound<'py, PyAny>>,
    mr_bootstrap_reps: usize,
    mr_block_len: f64,
    mr_seed: u64,
    min_obs_policy: &str,
) -> PyResult<Bound<'py, PyQuantileReport>> {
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
    let research_cutoff = resolve_cutoff(&lab, cutoff, "backtest_quantiles")?;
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
    let raw = quantile_report_to_py_dict(py, &report)?;
    new_quantile_report_from_dict(py, raw.bind(py), oos_str)
}

/// Parallel batch quantile evaluation returning `QuantileReportCollection`.
#[allow(
    clippy::too_many_arguments,
    reason = "PyO3 quantile backtest bridge mirrors public Python AlfarsLab.backtest_quantiles* keyword arguments"
)]
pub(crate) fn backtest_quantiles_many_impl<'py>(
    py: Python<'py>,
    lab_ref: &PyLab,
    factors: &Bound<'py, PyAny>,
    groups: usize,
    rebalance_every: usize,
    warmup: Option<&Bound<'py, PyAny>>,
    active_start: Option<&Bound<'py, PyAny>>,
    oos_start: Option<&Bound<'py, PyAny>>,
    include_reverse_ls: bool,
    ic_horizon: usize,
    ic_horizons: Option<Vec<usize>>,
    ic_only: bool,
    return_series: bool,
    execution: &str,
    fee: Option<f64>,
    slippage: Option<f64>,
    buy_fee: Option<f64>,
    sell_fee: Option<f64>,
    buy_slippage: Option<f64>,
    sell_slippage: Option<f64>,
    fee_schedule: Option<&str>,
    booksize: f64,
    tradable: bool,
    cutoff: Option<&Bound<'py, PyAny>>,
    max_bytes: Option<u64>,
    max_threads: Option<usize>,
    cache_dir: Option<PathBuf>,
    role_thresholds: Option<&Bound<'py, PyAny>>,
    mr_bootstrap_reps: usize,
    mr_block_len: f64,
    mr_seed: u64,
    ignore_failures: bool,
    min_obs_policy: &str,
    ledger_scope: Option<&Bound<'py, PyAny>>,
    ledger_horizon: Option<usize>,
) -> PyResult<Bound<'py, PyQuantileReportCollection>> {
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

    let mut lab = checked_lab(&lab_ref.inner)?;
    let research_cutoff = resolve_cutoff(&lab, cutoff, "backtest_quantiles_many")?;
    let eff_bytes = max_bytes
        .or_else(|| lab.budget_max_bytes())
        .unwrap_or(8_589_934_592);
    let eff_threads = max_threads.or_else(|| lab.budget_max_threads());
    let cache_path = cache_dir.map(expand_tilde);

    let mut batch_items = Vec::with_capacity(named_signals.len());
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
        let symbols = alfars_lab::execution::t2_weights::resolve_symbols(&lab, &instruments)
            .map_err(lab_err)?;
        let factor_name = Some(name.clone());
        batch_items.push((
            name,
            alfars_lab::execution::t2_weights::QuantileBacktestRequest {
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
                cache_dir: cache_path.clone(),
                ignore_tradability: !tradable,
                execution: exec_val,
                rebalance: alfars_lab::execution::t2_weights::ExplicitRebalance::Daily,
                outside_participation,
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
                .unwrap_or_else(|| sha256_hex(&format!("signal:{name}")));
            let rec = build_factor_trial_record(
                scope_window.clone(),
                label_spec.clone(),
                expr_hash,
                name.clone(),
                ic_summary.mean_rank_ic,
                ic_summary.t_stat_hac,
                ic_summary.p_value,
                None,
            );
            let _ = lab.record_factor_trial(rec).map_err(map_ledger_err)?;
        }

        for name in failures_map.keys() {
            let expr_hash = expr_hashes
                .get(name)
                .cloned()
                .unwrap_or_else(|| sha256_hex(&format!("failed:{name}")));
            let rec = build_factor_trial_record(
                scope_window.clone(),
                label_spec.clone(),
                expr_hash,
                name.clone(),
                0.0,
                0.0,
                1.0,
                None,
            );
            let _ = lab.record_factor_trial(rec).map_err(map_ledger_err)?;
        }

        let asset_class = lab
            .trial_ledger()
            .map_or("default", |l| l.config().asset_class.as_str())
            .to_string();
        let scope = build_scope_key(&asset_class, TrialSplitRole::Train, scope_window);
        let summary = lab.query_factor_ledger(&scope).map_err(map_ledger_err)?;
        for (name, _) in &reports {
            let want_hash = expr_hashes.get(name).map(String::as_str);
            let matched = want_hash
                .and_then(|h| {
                    summary.entries.iter().find(|e| {
                        e.record.canonical_expr_ast_hash == h && e.record.label_spec == label_spec
                    })
                })
                .or_else(|| {
                    summary
                        .entries
                        .iter()
                        .find(|e| e.record.factor_name == *name)
                });
            if let Some(entry) = matched {
                cum_fdr.insert(name.clone(), (entry.bh_q, entry.by_q));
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
