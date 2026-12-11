//! Backtest, benchmark, multi-target comparison, and quantile backtest dispatch
//! implementations backing `PyLab` (`backtest`, `benchmark`, `backtest_many`,
//! `backtest_quantiles`, `backtest_quantiles_many`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use ndarray::Array2;
use numpy::{IntoPyArray, PyReadonlyArray2};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyModule, PyTuple};

use alfars_core::time::{DateRange, Timestamp};
use alfars_lab::LabError;
use alfars_lab::reports::ExecutionSpec;
use alfars_lab::trial_ledger::{StrategyTrialRecord, TrialLedgerMode, TrialSplitRole};

use crate::conversions::{
    OptArg, expand_tilde, explicit_report_to_py_dict, extract_signal_matrix, lab_err,
    naive_date_to_temporal, normalize_naive_date, parse_explicit_sizing, parse_fee_schedule,
    parse_limit_rule, parse_slippage_model, parse_window_pair, resolve_backtest_window,
    serde_to_py_dict,
};
use crate::factor::PyFactor;
use crate::lab::{PyLab, checked_lab};
use crate::ns::PyOnlineExpertResult;
use crate::ns::factor::eval_factor_inner;
use crate::opt_spec::{PyBookSpec, PyOptResult};
use crate::reports::{
    PyBacktestComparison, PyBacktestResult, PyBacktestSpec, PyExecutionSpec,
    apply_execution_spec_overrides, extract_f64_vec, extract_string_vec, new_backtest_comparison,
    new_backtest_result_from_mapping,
};
use crate::strat::{PyStratLgbmResearch, PyStratLinearResearch, PyStratPreview};
use crate::trial_ledger::{build_scope_key, map_ledger_err, now_rfc3339};

pub(crate) fn default_fee_for_schedule(fee_schedule: Option<&str>) -> f64 {
    match fee_schedule {
        Some("cn_ashare_pit") => 0.0001,
        Some("cn_cb_pit") => 0.00005,
        _ => 0.0,
    }
}

pub(crate) fn parse_execution(
    execution: &str,
) -> PyResult<alfars_lab::t2_weights::ExplicitExecution> {
    match execution {
        "vwap" => Ok(alfars_lab::t2_weights::ExplicitExecution::Vwap),
        "open" => Ok(alfars_lab::t2_weights::ExplicitExecution::Open),
        "close" => Ok(alfars_lab::t2_weights::ExplicitExecution::Close),
        other => Err(PyValueError::new_err(format!(
            "unknown execution {other:?} (expected 'vwap', 'open', or 'close')"
        ))),
    }
}

fn resolve_req_contract_multipliers(
    lab: &mut alfars_lab::AlfarsLab,
    spec: &Option<alfars_lab::ContractMultiplierSpec>,
    dates: &[alfars_core::time::TradingDate],
    symbols: &[String],
    research_cutoff: Timestamp,
    max_bytes: u64,
    max_threads: Option<usize>,
) -> PyResult<Option<Vec<f64>>> {
    let Some(spec_ref) = spec.as_ref() else {
        return Ok(None);
    };
    let field_values: Option<Vec<f64>> = match spec_ref {
        alfars_lab::ContractMultiplierSpec::Field(field_name) => {
            let (Some(first_d), Some(last_d)) = (dates.first(), dates.last()) else {
                return Ok(Some(Vec::new()));
            };
            if symbols.is_empty() {
                return Ok(Some(Vec::new()));
            }
            let first_civil = alfars_core::time::Date::try_from(*first_d).map_err(|e| {
                PyValueError::new_err(format!("contract_multiplier start date invalid: {e}"))
            })?;
            let last_civil = alfars_core::time::Date::try_from(*last_d).map_err(|e| {
                PyValueError::new_err(format!("contract_multiplier end date invalid: {e}"))
            })?;
            let window = DateRange::new(first_civil, last_civil)
                .ok_or_else(|| PyValueError::new_err("contract_multiplier window invalid"))?;
            let panel = alfars_lab::t2_weights::load_market_panel(
                lab,
                &alfars_lab::t2_weights::MarketPanelRequest {
                    symbols: Some(symbols.to_vec()),
                    fields: vec![field_name.clone()],
                    window: Some(window),
                    research_cutoff: Some(research_cutoff),
                    adjusted: false,
                    max_task_allocation_bytes: max_bytes,
                    max_threads,
                },
            )
            .map_err(lab_err)?;
            let vals = panel
                .fields
                .into_iter()
                .next()
                .map(|(_, v)| v)
                .ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "contract_multiplier field {field_name:?} not found in panel"
                    ))
                })?;
            Some(vals)
        }
        _ => None,
    };
    alfars_lab::resolve_contract_multipliers(spec, symbols, field_values.as_deref())
        .map_err(PyValueError::new_err)
}

fn parse_tier(tier: &str) -> PyResult<alfars_lab::t2_weights::ExplicitTier> {
    match tier {
        "t1" | "T1" => Ok(alfars_lab::t2_weights::ExplicitTier::T1),
        "t2" | "T2" => Ok(alfars_lab::t2_weights::ExplicitTier::T2),
        other => Err(PyValueError::new_err(format!(
            "unknown tier {other:?} (expected 't1' or 't2')"
        ))),
    }
}

fn parse_mode(mode: &str) -> PyResult<alfars_lab::t2_weights::ExplicitMode> {
    match mode {
        "auto" => Ok(alfars_lab::t2_weights::ExplicitMode::Auto),
        "long_only" => Ok(alfars_lab::t2_weights::ExplicitMode::LongOnly),
        "signed" => Ok(alfars_lab::t2_weights::ExplicitMode::Signed),
        other => Err(PyValueError::new_err(format!(
            "unknown mode {other:?} (expected 'auto', 'long_only', or 'signed')"
        ))),
    }
}

pub(crate) fn resolve_cutoff(
    lab: &alfars_lab::AlfarsLab,
    cutoff: Option<&Bound<'_, PyAny>>,
    ctx: &str,
) -> PyResult<Timestamp> {
    match cutoff {
        Some(c) if !c.is_none() => {
            let d = naive_date_to_temporal(normalize_naive_date(c, "cutoff")?)?;
            let micros = u64::from(d.days() + 1)
                .checked_mul(86_400_000_000)
                .ok_or_else(|| PyValueError::new_err("cutoff overflow"))?;
            Ok(Timestamp::from_micros(micros))
        }
        _ => lab.epoch_snapshot().map(|(ts, _)| ts).ok_or_else(|| {
            PyValueError::new_err(format!(
                "{ctx} requires cutoff (call lab.set_cutoff(...) or pass cutoff=)"
            ))
        }),
    }
}

pub(crate) fn parse_lot_rounding(raw: &str) -> PyResult<alfars_executor::LotRoundingPolicy> {
    match raw {
        "floor" => Ok(alfars_executor::LotRoundingPolicy::Floor),
        "nearest" => Ok(alfars_executor::LotRoundingPolicy::Nearest),
        "greedy_topup" => Ok(alfars_executor::LotRoundingPolicy::GreedyTopup),
        other => Err(PyValueError::new_err(format!(
            "unknown lot_rounding {other:?} (expected 'floor', 'nearest', or 'greedy_topup')"
        ))),
    }
}

pub(crate) fn parse_extra_lag_sessions(raw: i64) -> PyResult<usize> {
    if raw < 0 {
        return Err(PyValueError::new_err(format!(
            "extra_lag_sessions must be >= 0 (got {raw})"
        )));
    }
    usize::try_from(raw)
        .map_err(|_| PyValueError::new_err(format!("extra_lag_sessions out of range: {raw}")))
}

fn extract_execution_spec(
    exec: Option<&Bound<'_, PyAny>>,
    lab_ref: &PyLab,
) -> PyResult<ExecutionSpec> {
    match exec {
        Some(e) if !e.is_none() => {
            let er = e.extract::<PyRef<'_, PyExecutionSpec>>().map_err(|_| {
                let ty = e
                    .get_type()
                    .name()
                    .map(|n| n.to_string())
                    .unwrap_or_else(|_| "unknown".to_string());
                PyTypeError::new_err(format!("exec must be an ExecutionSpec or None (got {ty})"))
            })?;
            Ok(er.inner.clone())
        }
        _ => Ok(lab_ref
            .session
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?
            .default_execution
            .clone()
            .unwrap_or_default()),
    }
}

fn compute_return_moments(rets: &[f64]) -> (f64, f64) {
    let finite: Vec<f64> = rets.iter().copied().filter(|v| v.is_finite()).collect();
    let n = finite.len();
    if n < 4 {
        return (0.0, 0.0);
    }
    let nf = n as f64;
    let mean = finite.iter().sum::<f64>() / nf;
    let mut m2 = 0.0_f64;
    let mut m3 = 0.0_f64;
    let mut m4 = 0.0_f64;
    for &x in &finite {
        let d = x - mean;
        let d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    let var = m2 / nf;
    if !var.is_finite() || var <= 1e-24 {
        return (0.0, 0.0);
    }
    let sd = var.sqrt();
    let skew = (m3 / nf) / (sd * sd * sd);
    let ex_kurt = (m4 / nf) / (var * var) - 3.0;
    (
        if skew.is_finite() { skew } else { 0.0 },
        if ex_kurt.is_finite() { ex_kurt } else { 0.0 },
    )
}

fn pick<T>(val: OptArg<T>, default: T) -> T {
    match val {
        OptArg::Unset => default,
        OptArg::Set(v) => v,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_closed_loop_opt_dict(
    py: Python<'_>,
    lab_ref: &PyLab,
    signal: &Bound<'_, PyAny>,
    spec: &PyBookSpec,
    window: Option<(String, String)>,
    cutoff: Option<&Bound<'_, PyAny>>,
    execution: &str,
    booksize: f64,
    buy_fee: f64,
    sell_fee: f64,
    buy_slippage: f64,
    sell_slippage: f64,
    fee_schedule: Option<&str>,
    tradable: bool,
    limit_rule: &str,
    lot_size: Option<usize>,
    lot_rounding: &str,
    extra_lag_sessions: usize,
    slippage_model: &str,
    impact_bps: f64,
    adv_floor: f64,
    adv_field: Option<String>,
    min_trade_delta: f64,
    contract_multiplier: Option<alfars_lab::ContractMultiplierSpec>,
    min_commission: f64,
    max_bytes: Option<u64>,
    max_threads: Option<usize>,
    cache_dir: Option<PathBuf>,
) -> PyResult<Py<PyAny>> {
    let (dates, instruments, values, valid_mask, outside_participation, lag_sessions) =
        extract_signal_matrix(signal, "opt.backtest")?;
    let mut lab = checked_lab(&lab_ref.inner)?;
    let symbols = alfars_lab::t2_weights::resolve_symbols(&lab, &instruments).map_err(lab_err)?;
    let research_cutoff = resolve_cutoff(&lab, cutoff, "opt.backtest")?;
    let eff_bytes = max_bytes
        .or_else(|| lab.budget_max_bytes())
        .unwrap_or(4_294_967_296);
    let eff_threads = max_threads.or_else(|| lab.budget_max_threads());
    let exec_val = parse_execution(execution)?;
    let fee_schedule_val = parse_fee_schedule(fee_schedule)?;
    let limit_rule_val = parse_limit_rule(limit_rule)?;
    let lot_rounding_val = parse_lot_rounding(lot_rounding)?;
    let slippage_val = parse_slippage_model(slippage_model, impact_bps, adv_floor)?;
    let win_range = match window {
        Some((s, e)) => {
            let sd = alfars_lab::scheduler::parse_date(&s)
                .map_err(|err| PyValueError::new_err(format!("{err:?}")))?;
            let ed = alfars_lab::scheduler::parse_date(&e)
                .map_err(|err| PyValueError::new_err(format!("{err:?}")))?;
            Some(
                DateRange::new(sd, ed)
                    .ok_or_else(|| PyValueError::new_err("window start must be <= end"))?,
            )
        }
        None => None,
    };
    let mult_dates: Vec<alfars_core::time::TradingDate> = if let Some(wr) = win_range {
        let start_td = alfars_core::time::TradingDate::from(wr.start());
        let end_td = alfars_core::time::TradingDate::from(wr.end());
        dates
            .iter()
            .copied()
            .filter(|&d| d >= start_td && d <= end_td)
            .collect()
    } else {
        dates.clone()
    };
    let contract_multipliers = resolve_req_contract_multipliers(
        &mut lab,
        &contract_multiplier,
        &mult_dates,
        &symbols,
        research_cutoff,
        eff_bytes,
        eff_threads,
    )?;
    let base_request = alfars_lab::t2_weights::ExplicitWeightsRequest {
        dates: Vec::new(),
        instruments: Vec::new(),
        symbols: Vec::new(),
        weights: Vec::new(),
        research_cutoff,
        booksize,
        cost: alfars_executor::MatrixCostDecl {
            buy_fee,
            sell_fee,
            buy_slippage,
            sell_slippage,
        },
        fee_schedule: fee_schedule_val,
        max_task_allocation_bytes: eff_bytes,
        max_threads: eff_threads,
        cache_dir,
        ignore_tradability: !tradable,
        tier: alfars_lab::t2_weights::ExplicitTier::T2,
        mode: alfars_lab::t2_weights::ExplicitMode::LongOnly,
        execution: exec_val,
        rebalance: alfars_lab::t2_weights::ExplicitRebalance::Daily,
        allow_cash: true,
        outside_participation: None,
        sizing: alfars_lab::t2_weights::ExplicitSizing::Nav,
        limit_rule: limit_rule_val,
        lot_size,
        lot_rounding: lot_rounding_val,
        extra_lag_sessions,
        slippage_model: slippage_val,
        adv_field,
        pre_lagged: false,
        skip_rebalance: None,
        contract_multipliers,
        min_commission,
        buy_commission_rate: Some(buy_fee),
        sell_commission_rate: Some(sell_fee),
    };
    let sig_in = alfars_lab::research_opt::ResearchSignalInput {
        dates,
        instruments,
        symbols,
        values,
        valid_mask,
        outside_participation,
        lag_sessions,
    };
    let out = alfars_lab::research_opt::run_closed_loop_opt_backtest(
        &mut lab,
        &sig_in,
        &spec.inner,
        &spec.extras,
        win_range,
        base_request,
        min_trade_delta,
    )
    .map_err(|error| match error {
        LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
        other => lab_err(other),
    })?;
    let py_obj = explicit_report_to_py_dict(py, &out.report)?;
    let dict = py_obj.bind(py).cast::<PyDict>()?;
    let n_d = out.report.dates.len();
    let n_a = out.symbols.len();
    let w_arr = Array2::from_shape_vec((n_d, n_a), out.weights)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py);
    dict.set_item("symbols", out.symbols)?;
    dict.set_item("weights", w_arr)?;
    dict.set_item(
        "opt_diagnostics",
        serde_to_py_dict(py, &out.opt_diagnostics)?,
    )?;
    dict.set_item("opt_summary", serde_to_py_dict(py, &out.opt_summary)?)?;
    Ok(dict.clone().into_any().unbind())
}

#[allow(clippy::too_many_arguments)]
fn run_signal_backtest_dict(
    py: Python<'_>,
    lab_ref: &PyLab,
    signal: &Bound<'_, PyAny>,
    top_k: Option<usize>,
    top_hold: Option<usize>,
    rebalance_every: usize,
    warmup: usize,
    min_score: Option<f64>,
    fallback: Option<String>,
    cutoff: Option<&Bound<'_, PyAny>>,
    tier: &str,
    execution: &str,
    booksize: f64,
    buy_fee: f64,
    sell_fee: f64,
    buy_slippage: f64,
    sell_slippage: f64,
    fee_schedule: Option<&str>,
    allow_cash: bool,
    tradable: bool,
    max_bytes: Option<u64>,
    max_threads: Option<usize>,
    cache_dir: Option<PathBuf>,
    sizing: &str,
    limit_rule: &str,
    lot_size: Option<usize>,
    lot_rounding: &str,
    extra_lag_sessions: usize,
    slippage_model: &str,
    impact_bps: f64,
    adv_floor: f64,
    adv_field: Option<String>,
    contract_multiplier: Option<alfars_lab::ContractMultiplierSpec>,
    min_commission: f64,
    window: Option<(String, String)>,
) -> PyResult<Py<PyAny>> {
    let (dates, instruments, values, valid_mask, outside_participation, lag_sessions) =
        extract_signal_matrix(signal, "backtest_signal")?;
    if lag_sessions != 1 {
        return Err(crate::LookaheadError::new_err(format!(
            "signal backtest requires lag_sessions == 1, got {lag_sessions}"
        )));
    }
    let mut lab = checked_lab(&lab_ref.inner)?;
    let symbols = alfars_lab::t2_weights::resolve_symbols(&lab, &instruments).map_err(lab_err)?;
    let alloc = alfars_book::heuristic::SignalAllocation {
        top_k,
        top_hold,
        rebalance_every,
        warmup,
        min_score,
        fallback,
    };
    let tier_val = parse_tier(tier)?;
    let exec_val = parse_execution(execution)?;
    let research_cutoff = resolve_cutoff(&lab, cutoff, "backtest")?;
    let (dates, values, valid_mask, outside_participation) = if let Some((i0, i1)) =
        resolve_backtest_window(&dates, window.as_ref(), research_cutoff)?
    {
        let n_assets = instruments.len();
        let sub_dates = dates.get(i0..=i1).unwrap_or_default().to_vec();
        let cell_range = i0 * n_assets..(i1 + 1) * n_assets;
        let sub_vals = values.get(cell_range.clone()).unwrap_or_default().to_vec();
        let sub_mask = valid_mask
            .get(cell_range.clone())
            .unwrap_or_default()
            .to_vec();
        let sub_out = outside_participation.map(|v| v.get(cell_range).unwrap_or_default().to_vec());
        (sub_dates, sub_vals, sub_mask, sub_out)
    } else {
        (dates, values, valid_mask, outside_participation)
    };
    let fee_schedule_val = parse_fee_schedule(fee_schedule)?;
    let eff_bytes = max_bytes
        .or_else(|| lab.budget_max_bytes())
        .unwrap_or(4_294_967_296);
    let eff_threads = max_threads.or_else(|| lab.budget_max_threads());
    let sizing_val = parse_explicit_sizing(sizing)?;
    let limit_rule_val = parse_limit_rule(limit_rule)?;
    let lot_rounding_val = parse_lot_rounding(lot_rounding)?;
    let slippage_val = parse_slippage_model(slippage_model, impact_bps, adv_floor)?;
    let contract_multipliers = resolve_req_contract_multipliers(
        &mut lab,
        &contract_multiplier,
        &dates,
        &symbols,
        research_cutoff,
        eff_bytes,
        eff_threads,
    )?;
    let base_request = alfars_lab::t2_weights::ExplicitWeightsRequest {
        dates: Vec::new(),
        instruments: Vec::new(),
        symbols: Vec::new(),
        weights: Vec::new(),
        research_cutoff,
        booksize,
        cost: alfars_executor::MatrixCostDecl {
            buy_fee,
            sell_fee,
            buy_slippage,
            sell_slippage,
        },
        fee_schedule: fee_schedule_val,
        max_task_allocation_bytes: eff_bytes,
        max_threads: eff_threads,
        cache_dir,
        ignore_tradability: !tradable,
        tier: tier_val,
        mode: if top_k.is_some() {
            alfars_lab::t2_weights::ExplicitMode::LongOnly
        } else {
            alfars_lab::t2_weights::ExplicitMode::Signed
        },
        execution: exec_val,
        rebalance: alfars_lab::t2_weights::ExplicitRebalance::Daily,
        allow_cash,
        outside_participation,
        sizing: sizing_val,
        limit_rule: limit_rule_val,
        lot_size,
        lot_rounding: lot_rounding_val,
        extra_lag_sessions,
        slippage_model: slippage_val,
        adv_field,
        pre_lagged: false,
        skip_rebalance: None,
        contract_multipliers,
        min_commission,
        buy_commission_rate: Some(buy_fee),
        sell_commission_rate: Some(sell_fee),
    };
    let report = alfars_lab::t2_weights::run_signal_backtest(
        &mut lab,
        dates,
        instruments,
        symbols,
        &values,
        &valid_mask,
        &alloc,
        base_request,
    )
    .map_err(|error| match error {
        LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
        other => lab_err(other),
    })?;
    explicit_report_to_py_dict(py, &report)
}

#[allow(clippy::too_many_arguments)]
fn run_explicit_weights_dict(
    py: Python<'_>,
    lab_ref: &PyLab,
    dates: Vec<String>,
    codes: Vec<String>,
    weights_flat: Vec<f64>,
    cutoff: Option<&Bound<'_, PyAny>>,
    tier: &str,
    mode: &str,
    execution: &str,
    booksize: f64,
    buy_fee: f64,
    sell_fee: f64,
    buy_slippage: f64,
    sell_slippage: f64,
    fee_schedule: Option<&str>,
    allow_cash: bool,
    tradable: bool,
    outside_flat: Option<Vec<bool>>,
    universe: Option<&str>,
    max_bytes: Option<u64>,
    max_threads: Option<usize>,
    cache_dir: Option<PathBuf>,
    sizing: &str,
    limit_rule: &str,
    lot_size: Option<usize>,
    lot_rounding: &str,
    extra_lag_sessions: usize,
    slippage_model: &str,
    impact_bps: f64,
    adv_floor: f64,
    adv_field: Option<String>,
    pre_lagged: bool,
    skip_rebalance: Option<Vec<bool>>,
    contract_multiplier: Option<alfars_lab::ContractMultiplierSpec>,
    min_commission: f64,
    window: Option<(String, String)>,
) -> PyResult<Py<PyAny>> {
    let mut lab = checked_lab(&lab_ref.inner)?;
    let eff_bytes = max_bytes
        .or_else(|| lab.budget_max_bytes())
        .unwrap_or(4_294_967_296);
    let eff_threads = max_threads.or_else(|| lab.budget_max_threads());
    let tier_val = parse_tier(tier)?;
    let mode_val = parse_mode(mode)?;
    let exec_val = parse_execution(execution)?;
    let fee_schedule_val = parse_fee_schedule(fee_schedule)?;
    let research_cutoff = resolve_cutoff(&lab, cutoff, "backtest")?;

    let mut code_ids = Vec::with_capacity(codes.len());
    for code in &codes {
        code_ids.push(alfars_data::storage::sources::stable_instrument_id(
            code.trim(),
        ));
    }
    let mut order: Vec<usize> = (0..codes.len()).collect();
    order.sort_by_key(|index| code_ids.get(*index).copied());
    let mut instruments = Vec::with_capacity(codes.len());
    let mut symbols = Vec::with_capacity(codes.len());
    let mut seen = std::collections::BTreeSet::new();
    for &index in &order {
        let Some(&id) = code_ids.get(index) else {
            continue;
        };
        if !seen.insert(id) {
            return Err(PyValueError::new_err("codes must be unique"));
        }
        instruments.push(id);
        let code_str = codes.get(index).map(String::as_str).unwrap_or("");
        symbols.push(code_str.trim().to_string());
    }
    let mut parsed_dates = Vec::with_capacity(dates.len());
    for date in &dates {
        let parsed = alfars_lab::scheduler::parse_date(date)
            .map_err(|error| PyValueError::new_err(format!("{error:?}")))?;
        parsed_dates.push(alfars_core::time::TradingDate::from_days(u64::from(
            parsed.days(),
        )));
    }
    if !parsed_dates
        .windows(2)
        .all(|pair| matches!(pair, [a, b] if a < b))
    {
        return Err(PyValueError::new_err("dates must be strictly increasing"));
    }
    let n_dates = parsed_dates.len();
    let n_codes = codes.len();
    if weights_flat.len() != n_dates * n_codes {
        return Err(PyValueError::new_err(
            "weights must be dates × codes (row-major)",
        ));
    }
    if let Some(ref skip) = skip_rebalance
        && skip.len() != n_dates
    {
        return Err(PyValueError::new_err(format!(
            "skip_rebalance length {} != dates ({n_dates})",
            skip.len()
        )));
    }
    let identity_order = order.iter().enumerate().all(|(i, &idx)| i == idx);
    let aligned = if identity_order {
        weights_flat
    } else {
        let mut out = Vec::with_capacity(n_dates * n_codes);
        for t in 0..n_dates {
            let off = t * n_codes;
            for &idx in &order {
                out.push(weights_flat.get(off + idx).copied().unwrap_or(f64::NAN));
            }
        }
        out
    };
    if outside_flat.is_some() && universe.is_some() {
        return Err(PyValueError::new_err(
            "pass at most one of outside_participation or universe",
        ));
    }
    let aligned_outside: Option<Vec<bool>> = if let Some(raw_out) = outside_flat {
        if raw_out.len() != n_dates * n_codes {
            return Err(PyValueError::new_err(
                "outside_participation must be dates × codes (row-major)",
            ));
        }
        if identity_order {
            Some(raw_out)
        } else {
            let mut out = Vec::with_capacity(n_dates * n_codes);
            for t in 0..n_dates {
                let off = t * n_codes;
                for &idx in &order {
                    out.push(raw_out.get(off + idx).copied().unwrap_or(false));
                }
            }
            Some(out)
        }
    } else if let Some(univ_name) = universe {
        Some(
            lab.resolve_outside_participation(univ_name, &parsed_dates, &symbols, research_cutoff)
                .map_err(lab_err)?,
        )
    } else {
        None
    };

    let mut eff_pre_lagged = pre_lagged;
    let (parsed_dates, aligned, aligned_outside, skip_rebalance) = if let Some((i0, i1)) =
        resolve_backtest_window(&parsed_dates, window.as_ref(), research_cutoff)?
    {
        // AF-136: validate 1-session execution lag on the full unsliced matrix BEFORE
        // slicing to [i0..=i1], then mark pre_lagged = true when i0 > 0 so the sliced
        // window executes cleanly from 100% cash starting on window[0].
        if !pre_lagged
            && n_dates > 0
            && aligned
                .get(..n_codes)
                .is_some_and(|row0| row0.iter().any(|v| v.is_finite() && *v != 0.0))
        {
            return Err(crate::LookaheadError::new_err(
                "backtest weights row 0 must be exact zero (1-session execution lag)",
            ));
        }
        if i0 > 0 {
            eff_pre_lagged = true;
        }
        let sub_dates = parsed_dates.get(i0..=i1).unwrap_or_default().to_vec();
        let cell_range = i0 * n_codes..(i1 + 1) * n_codes;
        let sub_weights = aligned.get(cell_range.clone()).unwrap_or_default().to_vec();
        let sub_out = aligned_outside.map(|v| v.get(cell_range).unwrap_or_default().to_vec());
        let sub_skip = skip_rebalance.map(|v| v.get(i0..=i1).unwrap_or_default().to_vec());
        (sub_dates, sub_weights, sub_out, sub_skip)
    } else {
        (parsed_dates, aligned, aligned_outside, skip_rebalance)
    };
    let sizing_val = parse_explicit_sizing(sizing)?;
    let limit_rule_val = parse_limit_rule(limit_rule)?;
    let lot_rounding_val = parse_lot_rounding(lot_rounding)?;
    let slippage_val = parse_slippage_model(slippage_model, impact_bps, adv_floor)?;
    let contract_multipliers = resolve_req_contract_multipliers(
        &mut lab,
        &contract_multiplier,
        &parsed_dates,
        &symbols,
        research_cutoff,
        eff_bytes,
        eff_threads,
    )?;
    let request = alfars_lab::t2_weights::ExplicitWeightsRequest {
        dates: parsed_dates,
        instruments,
        symbols,
        weights: aligned,
        research_cutoff,
        booksize,
        cost: alfars_executor::MatrixCostDecl {
            buy_fee,
            sell_fee,
            buy_slippage,
            sell_slippage,
        },
        fee_schedule: fee_schedule_val,
        max_task_allocation_bytes: eff_bytes,
        max_threads: eff_threads,
        cache_dir,
        ignore_tradability: !tradable,
        tier: tier_val,
        mode: mode_val,
        execution: exec_val,
        rebalance: alfars_lab::t2_weights::ExplicitRebalance::Daily,
        allow_cash,
        outside_participation: aligned_outside,
        sizing: sizing_val,
        limit_rule: limit_rule_val,
        lot_size,
        lot_rounding: lot_rounding_val,
        extra_lag_sessions,
        slippage_model: slippage_val,
        adv_field,
        pre_lagged: eff_pre_lagged,
        skip_rebalance,
        contract_multipliers,
        min_commission,
        buy_commission_rate: Some(buy_fee),
        sell_commission_rate: Some(sell_fee),
    };
    let report =
        alfars_lab::t2_weights::run_explicit_weights(&mut lab, &request).map_err(|error| {
            match error {
                LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
                other => lab_err(other),
            }
        })?;
    explicit_report_to_py_dict(py, &report)
}

/// Polymorphic `lab.backtest(...)` implementation returning a native `BacktestResult`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn backtest_impl<'py>(
    py: Python<'py>,
    lab_ref: &PyLab,
    target: &Bound<'py, PyAny>,
    dates: Option<&Bound<'py, PyAny>>,
    codes: Option<&Bound<'py, PyAny>>,
    optimizer: Option<&Bound<'py, PyAny>>,
    exec: Option<&Bound<'py, PyAny>>,
    window: Option<&Bound<'py, PyAny>>,
    top_k: Option<usize>,
    top_hold: Option<usize>,
    rebalance_every: usize,
    warmup: usize,
    min_score: Option<f64>,
    fallback: Option<String>,
    tier: OptArg<String>,
    mode: &str,
    execution: OptArg<String>,
    fee: OptArg<Option<f64>>,
    slippage: OptArg<Option<f64>>,
    buy_fee: OptArg<Option<f64>>,
    sell_fee: OptArg<Option<f64>>,
    buy_slippage: OptArg<Option<f64>>,
    sell_slippage: OptArg<Option<f64>>,
    fee_schedule: OptArg<Option<String>>,
    booksize: OptArg<f64>,
    sizing: OptArg<Option<String>>,
    allow_cash: OptArg<bool>,
    tradable: OptArg<bool>,
    limit_rule: OptArg<String>,
    lot_size: OptArg<Option<usize>>,
    slippage_model: OptArg<String>,
    impact_bps: OptArg<f64>,
    adv_floor: OptArg<f64>,
    adv_field: OptArg<Option<String>>,
    min_trade_delta: OptArg<f64>,
    outside_participation: Option<&Bound<'py, PyAny>>,
    universe: Option<&str>,
    cutoff: Option<&Bound<'py, PyAny>>,
    max_bytes: Option<u64>,
    max_threads: Option<usize>,
    cache_dir: Option<PathBuf>,
    lot_rounding: OptArg<String>,
    extra_lag_sessions: OptArg<i64>,
    contract_multiplier: OptArg<Option<alfars_lab::ContractMultiplierSpec>>,
    min_commission: OptArg<f64>,
) -> PyResult<Bound<'py, PyBacktestResult>> {
    let base_exec = extract_execution_spec(exec, lab_ref)?;

    let eff_tier = pick(tier, base_exec.tier);
    let eff_execution = pick(execution, base_exec.execution);
    let eff_fee = pick(fee, base_exec.fee);
    let eff_slippage = pick(slippage, base_exec.slippage);
    let eff_buy_fee = pick(buy_fee, base_exec.buy_fee);
    let eff_sell_fee = pick(sell_fee, base_exec.sell_fee);
    let eff_buy_slippage = pick(buy_slippage, base_exec.buy_slippage);
    let eff_sell_slippage = pick(sell_slippage, base_exec.sell_slippage);
    let eff_fee_schedule = pick(fee_schedule, base_exec.fee_schedule);
    let eff_booksize = pick(booksize, base_exec.booksize);
    let eff_sizing_opt = pick(sizing, base_exec.sizing);
    let eff_allow_cash_raw = pick(allow_cash, base_exec.allow_cash);
    let eff_tradable = pick(tradable, base_exec.tradable);
    let eff_limit_rule = pick(limit_rule, base_exec.limit_rule);
    let eff_lot_size = pick(lot_size, base_exec.lot_size.map(|v| v as usize));
    let eff_lot_rounding = pick(lot_rounding, base_exec.lot_rounding);
    parse_lot_rounding(&eff_lot_rounding)?;
    let eff_extra_lag_sessions = match extra_lag_sessions {
        OptArg::Unset => base_exec.extra_lag_sessions,
        OptArg::Set(v) => parse_extra_lag_sessions(v)?,
    };
    let eff_slippage_model = pick(slippage_model, base_exec.slippage_model);
    let eff_impact_bps = pick(impact_bps, base_exec.impact_bps);
    let eff_adv_floor = pick(adv_floor, base_exec.adv_floor);
    let eff_adv_field = pick(adv_field, base_exec.adv_field);
    let eff_min_trade_delta = pick(min_trade_delta, base_exec.min_trade_delta);
    let eff_contract_multiplier = pick(contract_multiplier, base_exec.contract_multiplier);
    let eff_min_commission = pick(min_commission, base_exec.min_commission);
    if !eff_min_commission.is_finite() || eff_min_commission < 0.0 {
        return Err(PyValueError::new_err(format!(
            "min_commission must be finite >= 0.0 (got {eff_min_commission})"
        )));
    }

    if let Some(h) = top_hold {
        let Some(k) = top_k else {
            return Err(PyValueError::new_err(
                "top_hold requires top_k to be specified",
            ));
        };
        if h < k {
            return Err(PyValueError::new_err(format!(
                "top_hold ({h}) must be >= top_k ({k})"
            )));
        }
    }

    let default_fee = default_fee_for_schedule(eff_fee_schedule.as_deref());
    let bf = eff_buy_fee.unwrap_or_else(|| eff_fee.unwrap_or(default_fee));
    let sf = eff_sell_fee.unwrap_or_else(|| eff_fee.unwrap_or(default_fee));
    let bs = eff_buy_slippage.unwrap_or_else(|| eff_slippage.unwrap_or(0.0));
    let ss = eff_sell_slippage.unwrap_or_else(|| eff_slippage.unwrap_or(0.0));
    let cache_path = cache_dir.map(expand_tilde);

    let win_pair = match window {
        Some(w) if !w.is_none() => {
            let (s, e) = parse_window_pair(w, "window")?;
            Some((
                s.format("%Y-%m-%d").to_string(),
                e.format("%Y-%m-%d").to_string(),
            ))
        }
        _ => None,
    };

    // 1) Closed-loop portfolio optimization + explicit compounding account execution
    if let Some(opt_obj) = optimizer
        && !opt_obj.is_none()
    {
        let opt_ref = opt_obj.extract::<PyRef<'_, PyBookSpec>>().map_err(|_| {
            let ty = opt_obj
                .get_type()
                .name()
                .map(|n| n.to_string())
                .unwrap_or_else(|_| "unknown".to_string());
            PyTypeError::new_err(format!("optimizer must be a BookSpec (got {ty})"))
        })?;
        let mut eff_opt = if !opt_ref._has_mask() {
            let dm = lab_ref.clone_default_mask(py)?;
            if let Some(m) = dm {
                opt_ref.with_mask(Some(m.bind(py)))?
            } else {
                opt_ref.clone()
            }
        } else {
            opt_ref.clone()
        };
        // AF-060: honor lab.backtest(..., optimizer=opt, rebalance_every=k) when BookSpec didn't override cadence
        if rebalance_every > 1 && eff_opt.inner.rebalance_every == 1 {
            eff_opt.inner.rebalance_every = rebalance_every;
        }
        // AF-058: reject unlagged LivePrediction with LookaheadError
        if target
            .extract::<PyRef<'_, super::pipeline::PyLivePrediction>>()
            .is_ok()
        {
            return Err(crate::LookaheadError::new_err(
                "lab.backtest cannot accept an unlagged LivePrediction (lag_sessions=0, for_execution_session='next_open')",
            ));
        }
        let sig_bound: Bound<'py, PyAny> = if let Ok(expr_str) = target.extract::<String>() {
            let eff_mask = lab_ref.resolve_mask_str(py, &OptArg::Unset)?;
            let fac = eval_factor_inner(
                lab_ref, expr_str, "long", None, eff_mask, "CN", None, None, None,
            )?;
            Bound::new(py, fac)?.into_any()
        } else {
            target.clone()
        };
        let raw = run_closed_loop_opt_dict(
            py,
            lab_ref,
            &sig_bound,
            &eff_opt,
            win_pair,
            cutoff,
            &eff_execution,
            eff_booksize,
            bf,
            sf,
            bs,
            ss,
            eff_fee_schedule.as_deref(),
            eff_tradable,
            &eff_limit_rule,
            eff_lot_size,
            &eff_lot_rounding,
            eff_extra_lag_sessions,
            &eff_slippage_model,
            eff_impact_bps,
            eff_adv_floor,
            eff_adv_field,
            eff_min_trade_delta,
            eff_contract_multiplier,
            eff_min_commission,
            max_bytes,
            max_threads,
            cache_path,
        )?;
        return new_backtest_result_from_mapping(py, raw.bind(py), None, eff_booksize, true);
    }

    // AF-058: structurally reject unlagged LivePrediction before any backtest dispatch
    if target
        .extract::<PyRef<'_, super::pipeline::PyLivePrediction>>()
        .is_ok()
    {
        return Err(crate::LookaheadError::new_err(
            "lab.backtest cannot accept an unlagged LivePrediction (lag_sessions=0, for_execution_session='next_open')",
        ));
    }

    // 2) Direct OptResult interop (explicitly enforce lag_sessions == 1 — AF-058)
    if let Ok(opt_res) = target.extract::<PyRef<'_, PyOptResult>>() {
        if opt_res.inner.lag_sessions != 1 {
            return Err(crate::LookaheadError::new_err(format!(
                "lab.backtest(OptResult) requires lag_sessions == 1, got {}",
                opt_res.inner.lag_sessions
            )));
        }
        let is_long_only = opt_res.inner.mode == "long_only";
        let eff_sizing = eff_sizing_opt.unwrap_or_else(|| {
            if is_long_only
                || eff_lot_size.is_some()
                || eff_slippage_model != "flat"
                || eff_min_commission > 0.0
            {
                "nav".to_string()
            } else {
                "booksize".to_string()
            }
        });
        let eff_allow_cash = if is_long_only {
            true
        } else {
            eff_allow_cash_raw
        };
        let eff_mode = if is_long_only { "long_only" } else { "signed" };
        let call_mode = if mode == "auto" { eff_mode } else { mode };
        let date_strs: Vec<String> = opt_res
            .inner
            .dates
            .iter()
            .map(crate::conversions::fmt_trading_day)
            .collect();
        let syms = opt_res.inner.symbols.clone();
        let vals = opt_res.inner.values.clone();
        // AF-118: propagate optimizer off-cadence / no-eligible hold days via skip_rebalance
        let skip_vec: Vec<bool> = opt_res
            .inner
            .diagnostics
            .solver_status
            .iter()
            .map(|status| status == "hold_off_cadence" || status == "no_eligible")
            .collect();
        let skip_rebalance =
            if skip_vec.len() == opt_res.inner.dates.len() && skip_vec.iter().any(|&b| b) {
                Some(skip_vec)
            } else {
                None
            };
        drop(opt_res);
        let raw = run_explicit_weights_dict(
            py,
            lab_ref,
            date_strs,
            syms,
            vals,
            cutoff,
            &eff_tier,
            call_mode,
            &eff_execution,
            eff_booksize,
            bf,
            sf,
            bs,
            ss,
            eff_fee_schedule.as_deref(),
            eff_allow_cash,
            eff_tradable,
            None,
            None,
            max_bytes,
            max_threads,
            cache_path,
            &eff_sizing,
            &eff_limit_rule,
            eff_lot_size,
            &eff_lot_rounding,
            eff_extra_lag_sessions,
            &eff_slippage_model,
            eff_impact_bps,
            eff_adv_floor,
            eff_adv_field,
            true,
            skip_rebalance,
            eff_contract_multiplier,
            eff_min_commission,
            win_pair,
        )?;
        let compound = eff_sizing == "nav" || (eff_mode == "long_only" && !eff_allow_cash);
        return new_backtest_result_from_mapping(py, raw.bind(py), None, eff_booksize, compound);
    }

    let eff_sizing = eff_sizing_opt.unwrap_or_else(|| {
        if eff_lot_size.is_some() || eff_slippage_model != "flat" || eff_min_commission > 0.0 {
            "nav".to_string()
        } else {
            "booksize".to_string()
        }
    });

    // 3) Research signal object
    let is_signal = target.extract::<PyRef<'_, PyStratPreview>>().is_ok()
        || target.extract::<PyRef<'_, PyFactor>>().is_ok()
        || target.extract::<PyRef<'_, PyStratLgbmResearch>>().is_ok()
        || target.extract::<PyRef<'_, PyStratLinearResearch>>().is_ok()
        || target.extract::<PyRef<'_, PyOnlineExpertResult>>().is_ok();
    if is_signal {
        if outside_participation.is_some_and(|o| !o.is_none()) || universe.is_some() {
            return Err(PyValueError::new_err(
                "outside_participation and universe are derived automatically for \
                 Factor/StratPreview/StratLgbmResearch/StratLinearResearch/OnlineExpertResult targets",
            ));
        }
        let raw = run_signal_backtest_dict(
            py,
            lab_ref,
            target,
            top_k,
            top_hold,
            rebalance_every,
            warmup,
            min_score,
            fallback,
            cutoff,
            &eff_tier,
            &eff_execution,
            eff_booksize,
            bf,
            sf,
            bs,
            ss,
            eff_fee_schedule.as_deref(),
            eff_allow_cash_raw,
            eff_tradable,
            max_bytes,
            max_threads,
            cache_path,
            &eff_sizing,
            &eff_limit_rule,
            eff_lot_size,
            &eff_lot_rounding,
            eff_extra_lag_sessions,
            &eff_slippage_model,
            eff_impact_bps,
            eff_adv_floor,
            eff_adv_field,
            eff_contract_multiplier,
            eff_min_commission,
            win_pair,
        )?;
        let compound = eff_sizing == "nav" || (top_k.is_some() && !eff_allow_cash_raw);
        return new_backtest_result_from_mapping(py, raw.bind(py), None, eff_booksize, compound);
    }

    // 4) Explicit weight matrix (DataFrame / ndarray / nested sequence)
    if outside_participation.is_some_and(|o| !o.is_none()) && universe.is_some() {
        return Err(PyValueError::new_err(
            "pass at most one of outside_participation or universe",
        ));
    }

    let is_df =
        target.hasattr("index")? && target.hasattr("columns")? && target.hasattr("to_numpy")?;
    let mut eff_dates_obj: Option<Bound<'py, PyAny>> = dates.filter(|d| !d.is_none()).cloned();
    let mut eff_codes_obj: Option<Bound<'py, PyAny>> = codes.filter(|c| !c.is_none()).cloned();
    let weights_flat: Vec<f64> = if is_df {
        if eff_dates_obj.is_none() {
            eff_dates_obj = Some(target.getattr("index")?);
        }
        if eff_codes_obj.is_none() {
            eff_codes_obj = Some(target.getattr("columns")?);
        }
        let np = PyModule::import(py, "numpy")?;
        let kw = PyDict::new(py);
        kw.set_item("dtype", np.getattr("float64")?)?;
        let arr_any = target.call_method("to_numpy", (), Some(&kw))?;
        let arr = arr_any.extract::<PyReadonlyArray2<f64>>()?;
        arr.as_array().iter().copied().collect()
    } else if let Ok(arr) = target.extract::<PyReadonlyArray2<f64>>() {
        arr.as_array().iter().copied().collect()
    } else if let Ok(rows) = target.extract::<Vec<Vec<f64>>>() {
        rows.into_iter().flatten().collect()
    } else {
        let np = PyModule::import(py, "numpy")?;
        let kw = PyDict::new(py);
        kw.set_item("dtype", np.getattr("float64")?)?;
        let arr_any = np.call_method("ascontiguousarray", (target,), Some(&kw))?;
        let arr = arr_any.extract::<PyReadonlyArray2<f64>>()?;
        arr.as_array().iter().copied().collect()
    };

    let (Some(d_obj), Some(c_obj)) = (eff_dates_obj, eff_codes_obj) else {
        return Err(PyValueError::new_err(
            "dates and codes are required unless target is a Signal, OptResult, or DataFrame",
        ));
    };

    let mut date_strs = Vec::new();
    for raw_d_res in d_obj.try_iter()? {
        let raw_d = raw_d_res?;
        if raw_d.hasattr("date")? && raw_d.getattr("date")?.is_callable() {
            let d_only = raw_d.call_method0("date")?;
            let iso: String = d_only.call_method0("isoformat")?.extract()?;
            date_strs.push(iso);
        } else {
            date_strs.push(
                normalize_naive_date(&raw_d, "dates")?
                    .format("%Y-%m-%d")
                    .to_string(),
            );
        }
    }
    let mut code_strs = Vec::new();
    for c in c_obj.try_iter()? {
        code_strs.push(c?.str()?.to_string());
    }

    let outside_flat: Option<Vec<bool>> = match outside_participation {
        Some(o) if !o.is_none() => {
            if o.hasattr("to_numpy")? {
                let np = PyModule::import(py, "numpy")?;
                let kw = PyDict::new(py);
                kw.set_item("dtype", np.getattr("bool_")?)?;
                let arr_any = o.call_method("to_numpy", (), Some(&kw))?;
                let arr = arr_any.extract::<PyReadonlyArray2<bool>>()?;
                Some(arr.as_array().iter().copied().collect())
            } else if let Ok(arr) = o.extract::<PyReadonlyArray2<bool>>() {
                Some(arr.as_array().iter().copied().collect())
            } else {
                let rows: Vec<Vec<bool>> = o.extract()?;
                Some(rows.into_iter().flatten().collect())
            }
        }
        _ => None,
    };

    let raw = run_explicit_weights_dict(
        py,
        lab_ref,
        date_strs,
        code_strs,
        weights_flat,
        cutoff,
        &eff_tier,
        mode,
        &eff_execution,
        eff_booksize,
        bf,
        sf,
        bs,
        ss,
        eff_fee_schedule.as_deref(),
        eff_allow_cash_raw,
        eff_tradable,
        outside_flat,
        universe,
        max_bytes,
        max_threads,
        cache_path,
        &eff_sizing,
        &eff_limit_rule,
        eff_lot_size,
        &eff_lot_rounding,
        eff_extra_lag_sessions,
        &eff_slippage_model,
        eff_impact_bps,
        eff_adv_floor,
        eff_adv_field,
        false,
        None,
        eff_contract_multiplier,
        eff_min_commission,
        win_pair,
    )?;
    new_backtest_result_from_mapping(py, raw.bind(py), None, eff_booksize, eff_sizing == "nav")
}

/// Frictionless equal-weight benchmark (`lab.benchmark`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn benchmark_impl<'py>(
    py: Python<'py>,
    lab_ref: &PyLab,
    mask: OptArg<Option<Py<PyAny>>>,
    method: &str,
    window: Option<&Bound<'py, PyAny>>,
    execution: &str,
    tradable: bool,
    cutoff: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyBacktestResult>> {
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
                let fac = eval_factor_inner(
                    lab_ref,
                    "where(is_finite(close), 1.0, nan)".to_string(),
                    "long",
                    None,
                    Some(s.clone()),
                    "CN",
                    None,
                    None,
                    None,
                )?;
                (Bound::new(py, fac)?.into_any(), format!("EW({s})"))
            } else {
                return Err(PyTypeError::new_err(
                    "benchmark mask must be a str, Factor, or None",
                ));
            }
        }
        None => {
            let fac = eval_factor_inner(
                lab_ref,
                "gt(close, 0)".to_string(),
                "long",
                None,
                None,
                "CN",
                None,
                None,
                None,
            )?;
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
        lab_ref,
        &bm_sig,
        None,
        None,
        None,
        None,
        window,
        Some(n_syms.max(100_000)),
        None,
        1,
        1,
        None,
        None,
        OptArg::Unset,
        "auto",
        OptArg::Set(execution.to_string()),
        OptArg::Set(Some(0.0)),
        OptArg::Set(Some(0.0)),
        OptArg::Set(Some(0.0)),
        OptArg::Set(Some(0.0)),
        OptArg::Set(Some(0.0)),
        OptArg::Set(Some(0.0)),
        OptArg::Set(None),
        OptArg::Unset,
        OptArg::Set(Some("nav".to_string())),
        OptArg::Set(true),
        OptArg::Set(tradable),
        OptArg::Set("none".to_string()),
        OptArg::Set(None),
        OptArg::Set("flat".to_string()),
        OptArg::Unset,
        OptArg::Unset,
        OptArg::Unset,
        OptArg::Unset,
        None,
        None,
        cutoff,
        None,
        None,
        None,
        OptArg::Set("floor".to_string()),
        OptArg::Set(0),
        OptArg::Set(None),
        OptArg::Set(0.0),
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
    let mut ledger_dsr: BTreeMap<String, (f64, f64)> = BTreeMap::new();
    let is_record_mode = {
        let lab_ref = lab_bound.borrow();
        let guard = checked_lab(&lab_ref.inner)?;
        guard.trial_ledger_mode() == TrialLedgerMode::Record
    };
    if is_record_mode {
        struct RecordedStrategyMeta {
            name: String,
            pipe_fp: String,
            exec_fp: String,
            eval_window: (String, String),
        }
        let mut recorded_meta: Vec<RecordedStrategyMeta> = Vec::new();
        let mut unique_windows: BTreeSet<(String, String)> = BTreeSet::new();

        for ((name, res), exec_fp) in results.iter().zip(exec_fps.iter()) {
            let dict = res.cast::<PyDict>()?;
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
            let (skewness, excess_kurtosis) = compute_return_moments(&returns);
            let n_obs = returns.iter().filter(|v| v.is_finite()).count();
            let pipe_fp = format!("backtest_many:{name}");
            let record = StrategyTrialRecord {
                dataset_fingerprint: "default".to_string(),
                eval_window: eval_window.clone(),
                pipeline_fingerprint: pipe_fp.clone(),
                exec_fingerprint: exec_fp.clone(),
                strategy_name: name.clone(),
                sharpe_ann,
                skewness,
                excess_kurtosis,
                n_obs,
                daily_dates: dates,
                daily_returns: returns,
                recorded_at: now_rfc3339(),
            };
            {
                let lab_ref = lab_bound.borrow();
                let guard = checked_lab(&lab_ref.inner)?;
                let _ = guard
                    .record_strategy_trial(record)
                    .map_err(map_ledger_err)?;
            }
            unique_windows.insert(eval_window.clone());
            recorded_meta.push(RecordedStrategyMeta {
                name: name.clone(),
                pipe_fp,
                exec_fp: exec_fp.clone(),
                eval_window,
            });
        }

        if !unique_windows.is_empty() {
            let lab_ref = lab_bound.borrow();
            let guard = checked_lab(&lab_ref.inner)?;
            let asset_class = guard
                .trial_ledger()
                .map_or("default", |l| l.config().asset_class.as_str())
                .to_string();
            for win in unique_windows {
                let scope = build_scope_key(&asset_class, TrialSplitRole::Val, win.clone());
                let summary = guard
                    .query_strategy_ledger(&scope)
                    .map_err(map_ledger_err)?;
                if summary.n_strategies == 0 {
                    continue;
                }
                for meta in &recorded_meta {
                    if meta.eval_window != win {
                        continue;
                    }
                    let matched = summary
                        .entries
                        .iter()
                        .find(|e| {
                            e.record.pipeline_fingerprint == meta.pipe_fp
                                && e.record.exec_fingerprint == meta.exec_fp
                        })
                        .or_else(|| {
                            summary
                                .entries
                                .iter()
                                .find(|e| e.record.strategy_name == meta.name)
                        });
                    if let Some(entry) = matched {
                        ledger_dsr.insert(meta.name.clone(), (summary.n_eff, entry.cumulative_dsr));
                    }
                }
            }
        }
    }

    new_backtest_comparison(py, results, bm_opt, bm_name, ledger_dsr)
}
