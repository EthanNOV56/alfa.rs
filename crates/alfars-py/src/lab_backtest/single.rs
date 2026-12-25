//! Single-target backtest execution paths: closed-loop optimization, signal
//! heuristic backtest, explicit weights matrix, and polymorphic `backtest_impl`.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyReadonlyArray2};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};

use alfars_core::time::DateRange;
use alfars_lab::LabError;

use super::parse::{
    BacktestArgs, ResolvedBacktestExec, default_fee_for_schedule, extract_execution_spec,
    parse_execution, parse_extra_lag_sessions, parse_lot_rounding, parse_mode, parse_opt_cutoff,
    parse_tier, pick, resolve_parsed_cutoff,
};
use crate::conversions::{
    OptArg, expand_tilde, explicit_report_to_py_dict, extract_signal_matrix, lab_err,
    normalize_naive_date, parse_explicit_sizing, parse_fee_schedule, parse_limit_rule,
    parse_slippage_model, parse_window_pair, resolve_backtest_window, serde_to_py_dict,
};
use crate::factor::PyFactor;
use crate::lab::{PyLab, checked_lab};
use crate::ns::PyOnlineExpertResult;
use crate::ns::factor_ops::{EvalFactorArgs, eval_factor_inner};
use crate::opt_spec::{PyBookSpec, PyOptResult};
use crate::reports::{PyBacktestResult, new_backtest_result_from_mapping};
use crate::strat::{
    PyStratLgbmResearch, PyStratLinearResearch, PyStratNeuralResearch, PyStratPreview,
};

struct ClosedLoopOptArgs<'a, 'py> {
    lab_ref: &'a PyLab,
    signal: &'a Bound<'py, PyAny>,
    spec: &'a PyBookSpec,
    min_trade_delta: f64,
    exec: ResolvedBacktestExec<'a, 'py>,
}

fn run_closed_loop_opt_dict(
    py: Python<'_>,
    args: ClosedLoopOptArgs<'_, '_>,
) -> PyResult<Py<PyAny>> {
    let ClosedLoopOptArgs {
        lab_ref,
        signal,
        spec,
        min_trade_delta,
        exec,
    } = args;
    let (dates, instruments, values, valid_mask, outside_participation, lag_sessions) =
        extract_signal_matrix(signal, "opt.backtest")?;
    let parsed_cutoff = parse_opt_cutoff(exec.cutoff)?;
    let exec_val = parse_execution(exec.execution)?;
    let fee_schedule_val = parse_fee_schedule(exec.fee_schedule)?;
    let limit_rule_val = parse_limit_rule(exec.limit_rule)?;
    let lot_rounding_val = parse_lot_rounding(exec.lot_rounding)?;
    let slippage_val = parse_slippage_model(exec.slippage_model, exec.impact_bps, exec.adv_floor)?;
    let win_range = match exec.window {
        Some((s, e)) => {
            let sd = alfars_lab::data::parse_date(&s)
                .map_err(|err| PyValueError::new_err(format!("{err:?}")))?;
            let ed = alfars_lab::data::parse_date(&e)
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
    let mut lab = checked_lab(&lab_ref.inner)?;
    let symbols =
        alfars_lab::execution::t2_weights::resolve_symbols(&lab, &instruments).map_err(lab_err)?;
    let research_cutoff = resolve_parsed_cutoff(&lab, parsed_cutoff, "opt.backtest")?;
    let eff_bytes = exec
        .max_bytes
        .or_else(|| lab.budget_max_bytes())
        .unwrap_or(4_294_967_296);
    let eff_threads = exec.max_threads.or_else(|| lab.budget_max_threads());
    let contract_multipliers = lab
        .resolve_contract_multipliers_for_request(
            &exec.contract_multiplier,
            &mult_dates,
            &symbols,
            research_cutoff,
            eff_bytes,
            eff_threads,
        )
        .map_err(lab_err)?;
    let base_request = alfars_lab::execution::t2_weights::ExplicitWeightsRequest {
        dates: Vec::new(),
        instruments: Vec::new(),
        symbols: Vec::new(),
        weights: Vec::new(),
        research_cutoff,
        booksize: exec.booksize,
        cost: alfars_executor::MatrixCostDecl {
            buy_fee: exec.buy_fee,
            sell_fee: exec.sell_fee,
            buy_slippage: exec.buy_slippage,
            sell_slippage: exec.sell_slippage,
        },
        fee_schedule: fee_schedule_val,
        max_task_allocation_bytes: eff_bytes,
        max_threads: eff_threads,
        cache_dir: exec.cache_dir,
        ignore_tradability: !exec.tradable,
        tier: alfars_lab::execution::t2_weights::ExplicitTier::T2,
        mode: alfars_lab::execution::t2_weights::ExplicitMode::LongOnly,
        execution: exec_val,
        rebalance: alfars_lab::execution::t2_weights::ExplicitRebalance::Daily,
        allow_cash: true,
        outside_participation: None,
        sizing: alfars_lab::execution::t2_weights::ExplicitSizing::Nav,
        limit_rule: limit_rule_val,
        lot_size: exec.lot_size,
        lot_rounding: lot_rounding_val,
        extra_lag_sessions: exec.extra_lag_sessions,
        slippage_model: slippage_val,
        adv_field: exec.adv_field,
        pre_lagged: false,
        skip_rebalance: None,
        contract_multipliers,
        min_commission: exec.min_commission,
        buy_commission_rate: Some(exec.buy_fee),
        sell_commission_rate: Some(exec.sell_fee),
    };
    let sig_in = alfars_lab::modeling::research_opt::ResearchSignalInput {
        dates,
        instruments,
        symbols,
        values,
        valid_mask,
        outside_participation,
        lag_sessions,
    };
    let out = alfars_lab::modeling::research_opt::run_closed_loop_opt_backtest(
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
    drop(lab);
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

struct SignalBacktestArgs<'a, 'py> {
    lab_ref: &'a PyLab,
    signal: &'a Bound<'py, PyAny>,
    top_k: Option<usize>,
    top_hold: Option<usize>,
    rebalance_every: usize,
    warmup: usize,
    min_score: Option<f64>,
    fallback: Option<String>,
    tier: &'a str,
    allow_cash: bool,
    sizing: &'a str,
    exec: ResolvedBacktestExec<'a, 'py>,
}

fn run_signal_backtest_dict(
    py: Python<'_>,
    args: SignalBacktestArgs<'_, '_>,
) -> PyResult<Py<PyAny>> {
    let SignalBacktestArgs {
        lab_ref,
        signal,
        top_k,
        top_hold,
        rebalance_every,
        warmup,
        min_score,
        fallback,
        tier,
        allow_cash,
        sizing,
        exec,
    } = args;
    let (dates, instruments, values, valid_mask, outside_participation, lag_sessions) =
        extract_signal_matrix(signal, "backtest_signal")?;
    if lag_sessions != 1 {
        return Err(crate::LookaheadError::new_err(format!(
            "signal backtest requires lag_sessions == 1, got {lag_sessions}"
        )));
    }
    let parsed_cutoff = parse_opt_cutoff(exec.cutoff)?;
    let tier_val = parse_tier(tier)?;
    let exec_val = parse_execution(exec.execution)?;
    let fee_schedule_val = parse_fee_schedule(exec.fee_schedule)?;
    let sizing_val = parse_explicit_sizing(sizing)?;
    let limit_rule_val = parse_limit_rule(exec.limit_rule)?;
    let lot_rounding_val = parse_lot_rounding(exec.lot_rounding)?;
    let slippage_val = parse_slippage_model(exec.slippage_model, exec.impact_bps, exec.adv_floor)?;
    let mut lab = checked_lab(&lab_ref.inner)?;
    let symbols =
        alfars_lab::execution::t2_weights::resolve_symbols(&lab, &instruments).map_err(lab_err)?;
    let alloc = alfars_book::heuristic::SignalAllocation {
        top_k,
        top_hold,
        rebalance_every,
        warmup,
        min_score,
        fallback,
    };
    let research_cutoff = resolve_parsed_cutoff(&lab, parsed_cutoff, "backtest")?;
    let (dates, values, valid_mask, outside_participation) = if let Some((i0, i1)) =
        resolve_backtest_window(&dates, exec.window.as_ref(), research_cutoff)?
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
    let eff_bytes = exec
        .max_bytes
        .or_else(|| lab.budget_max_bytes())
        .unwrap_or(4_294_967_296);
    let eff_threads = exec.max_threads.or_else(|| lab.budget_max_threads());
    let contract_multipliers = lab
        .resolve_contract_multipliers_for_request(
            &exec.contract_multiplier,
            &dates,
            &symbols,
            research_cutoff,
            eff_bytes,
            eff_threads,
        )
        .map_err(lab_err)?;
    let base_request = alfars_lab::execution::t2_weights::ExplicitWeightsRequest {
        dates: Vec::new(),
        instruments: Vec::new(),
        symbols: Vec::new(),
        weights: Vec::new(),
        research_cutoff,
        booksize: exec.booksize,
        cost: alfars_executor::MatrixCostDecl {
            buy_fee: exec.buy_fee,
            sell_fee: exec.sell_fee,
            buy_slippage: exec.buy_slippage,
            sell_slippage: exec.sell_slippage,
        },
        fee_schedule: fee_schedule_val,
        max_task_allocation_bytes: eff_bytes,
        max_threads: eff_threads,
        cache_dir: exec.cache_dir,
        ignore_tradability: !exec.tradable,
        tier: tier_val,
        mode: if top_k.is_some() {
            alfars_lab::execution::t2_weights::ExplicitMode::LongOnly
        } else {
            alfars_lab::execution::t2_weights::ExplicitMode::Signed
        },
        execution: exec_val,
        rebalance: alfars_lab::execution::t2_weights::ExplicitRebalance::Daily,
        allow_cash,
        outside_participation,
        sizing: sizing_val,
        limit_rule: limit_rule_val,
        lot_size: exec.lot_size,
        lot_rounding: lot_rounding_val,
        extra_lag_sessions: exec.extra_lag_sessions,
        slippage_model: slippage_val,
        adv_field: exec.adv_field,
        pre_lagged: false,
        skip_rebalance: None,
        contract_multipliers,
        min_commission: exec.min_commission,
        buy_commission_rate: Some(exec.buy_fee),
        sell_commission_rate: Some(exec.sell_fee),
    };
    let report = alfars_lab::execution::t2_weights::run_signal_backtest(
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
    drop(lab);
    explicit_report_to_py_dict(py, &report)
}

struct ExplicitWeightsArgs<'a, 'py> {
    lab_ref: &'a PyLab,
    dates: Vec<String>,
    codes: Vec<String>,
    weights_flat: Vec<f64>,
    tier: &'a str,
    mode: &'a str,
    allow_cash: bool,
    outside_flat: Option<Vec<bool>>,
    universe: Option<&'a str>,
    sizing: &'a str,
    pre_lagged: bool,
    skip_rebalance: Option<Vec<bool>>,
    exec: ResolvedBacktestExec<'a, 'py>,
}

fn run_explicit_weights_dict(
    py: Python<'_>,
    args: ExplicitWeightsArgs<'_, '_>,
) -> PyResult<Py<PyAny>> {
    let ExplicitWeightsArgs {
        lab_ref,
        dates,
        codes,
        weights_flat,
        tier,
        mode,
        allow_cash,
        outside_flat,
        universe,
        sizing,
        pre_lagged,
        skip_rebalance,
        exec,
    } = args;
    let parsed_cutoff = parse_opt_cutoff(exec.cutoff)?;
    let tier_val = parse_tier(tier)?;
    let mode_val = parse_mode(mode)?;
    let exec_val = parse_execution(exec.execution)?;
    let fee_schedule_val = parse_fee_schedule(exec.fee_schedule)?;
    let mut lab = checked_lab(&lab_ref.inner)?;
    let eff_bytes = exec
        .max_bytes
        .or_else(|| lab.budget_max_bytes())
        .unwrap_or(4_294_967_296);
    let eff_threads = exec.max_threads.or_else(|| lab.budget_max_threads());
    let research_cutoff = resolve_parsed_cutoff(&lab, parsed_cutoff, "backtest")?;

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
        let parsed = alfars_lab::data::parse_date(date)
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
    let cells = n_dates.checked_mul(n_codes).ok_or_else(|| {
        PyMemoryError::new_err("weights matrix dimensions overflow address space")
    })?;
    if weights_flat.len() != cells {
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
        let mut out = Vec::new();
        out.try_reserve_exact(cells).map_err(|_| {
            PyMemoryError::new_err(format!(
                "failed to allocate aligned weights buffer ({n_dates} x {n_codes})"
            ))
        })?;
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
        if raw_out.len() != cells {
            return Err(PyValueError::new_err(
                "outside_participation must be dates × codes (row-major)",
            ));
        }
        if identity_order {
            Some(raw_out)
        } else {
            let mut out = Vec::new();
            out.try_reserve_exact(cells).map_err(|_| {
                PyMemoryError::new_err(format!(
                    "failed to allocate aligned outside_participation buffer ({n_dates} x {n_codes})"
                ))
            })?;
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
        resolve_backtest_window(&parsed_dates, exec.window.as_ref(), research_cutoff)?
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
    let limit_rule_val = parse_limit_rule(exec.limit_rule)?;
    let lot_rounding_val = parse_lot_rounding(exec.lot_rounding)?;
    let slippage_val = parse_slippage_model(exec.slippage_model, exec.impact_bps, exec.adv_floor)?;
    let contract_multipliers = lab
        .resolve_contract_multipliers_for_request(
            &exec.contract_multiplier,
            &parsed_dates,
            &symbols,
            research_cutoff,
            eff_bytes,
            eff_threads,
        )
        .map_err(lab_err)?;
    let request = alfars_lab::execution::t2_weights::ExplicitWeightsRequest {
        dates: parsed_dates,
        instruments,
        symbols,
        weights: aligned,
        research_cutoff,
        booksize: exec.booksize,
        cost: alfars_executor::MatrixCostDecl {
            buy_fee: exec.buy_fee,
            sell_fee: exec.sell_fee,
            buy_slippage: exec.buy_slippage,
            sell_slippage: exec.sell_slippage,
        },
        fee_schedule: fee_schedule_val,
        max_task_allocation_bytes: eff_bytes,
        max_threads: eff_threads,
        cache_dir: exec.cache_dir,
        ignore_tradability: !exec.tradable,
        tier: tier_val,
        mode: mode_val,
        execution: exec_val,
        rebalance: alfars_lab::execution::t2_weights::ExplicitRebalance::Daily,
        allow_cash,
        outside_participation: aligned_outside,
        sizing: sizing_val,
        limit_rule: limit_rule_val,
        lot_size: exec.lot_size,
        lot_rounding: lot_rounding_val,
        extra_lag_sessions: exec.extra_lag_sessions,
        slippage_model: slippage_val,
        adv_field: exec.adv_field,
        pre_lagged: eff_pre_lagged,
        skip_rebalance,
        contract_multipliers,
        min_commission: exec.min_commission,
        buy_commission_rate: Some(exec.buy_fee),
        sell_commission_rate: Some(exec.sell_fee),
    };
    let report = alfars_lab::execution::t2_weights::run_explicit_weights(&mut lab, &request)
        .map_err(|error| match error {
            LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
            other => lab_err(other),
        })?;
    drop(lab);
    explicit_report_to_py_dict(py, &report)
}

/// Polymorphic `lab.backtest(...)` implementation returning a native `BacktestResult`.
pub(crate) fn backtest_impl<'py>(
    py: Python<'py>,
    args: BacktestArgs<'_, 'py>,
) -> PyResult<Bound<'py, PyBacktestResult>> {
    let BacktestArgs {
        lab_ref,
        target,
        dates,
        codes,
        optimizer,
        exec,
        window,
        top_k,
        top_hold,
        rebalance_every,
        warmup,
        min_score,
        fallback,
        tier,
        mode,
        execution,
        fee,
        slippage,
        buy_fee,
        sell_fee,
        buy_slippage,
        sell_slippage,
        fee_schedule,
        booksize,
        sizing,
        allow_cash,
        tradable,
        limit_rule,
        lot_size,
        slippage_model,
        impact_bps,
        adv_floor,
        adv_field,
        min_trade_delta,
        outside_participation,
        universe,
        cutoff,
        max_bytes,
        max_threads,
        cache_dir,
        lot_rounding,
        extra_lag_sessions,
        contract_multiplier,
        min_commission,
    } = args;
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

    let resolved_exec = ResolvedBacktestExec {
        cutoff,
        execution: &eff_execution,
        booksize: eff_booksize,
        buy_fee: bf,
        sell_fee: sf,
        buy_slippage: bs,
        sell_slippage: ss,
        fee_schedule: eff_fee_schedule.as_deref(),
        tradable: eff_tradable,
        limit_rule: &eff_limit_rule,
        lot_size: eff_lot_size,
        lot_rounding: &eff_lot_rounding,
        extra_lag_sessions: eff_extra_lag_sessions,
        slippage_model: &eff_slippage_model,
        impact_bps: eff_impact_bps,
        adv_floor: eff_adv_floor,
        adv_field: eff_adv_field,
        contract_multiplier: eff_contract_multiplier,
        min_commission: eff_min_commission,
        max_bytes,
        max_threads,
        cache_dir: cache_path,
        window: win_pair,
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
            .extract::<PyRef<'_, crate::pipeline::PyLivePrediction>>()
            .is_ok()
        {
            return Err(crate::LookaheadError::new_err(
                "lab.backtest cannot accept an unlagged LivePrediction (lag_sessions=0, for_execution_session='next_open')",
            ));
        }
        let sig_bound: Bound<'py, PyAny> = if let Ok(expr_str) = target.extract::<String>() {
            let eff_mask = lab_ref.resolve_mask_str(py, &OptArg::Unset)?;
            let fac = eval_factor_inner(EvalFactorArgs {
                lab_ref,
                expression: expr_str,
                direction: "long",
                universe: None,
                mask: eff_mask,
                market: "CN",
                max_bytes: None,
                max_threads: None,
                cache_dir: None,
            })?;
            Bound::new(py, fac)?.into_any()
        } else {
            target.clone()
        };
        let raw = run_closed_loop_opt_dict(
            py,
            ClosedLoopOptArgs {
                lab_ref,
                signal: &sig_bound,
                spec: &eff_opt,
                min_trade_delta: eff_min_trade_delta,
                exec: resolved_exec,
            },
        )?;
        return new_backtest_result_from_mapping(py, raw.bind(py), None, eff_booksize, true);
    }

    // AF-058: structurally reject unlagged LivePrediction before any backtest dispatch
    if target
        .extract::<PyRef<'_, crate::pipeline::PyLivePrediction>>()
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
            ExplicitWeightsArgs {
                lab_ref,
                dates: date_strs,
                codes: syms,
                weights_flat: vals,
                tier: &eff_tier,
                mode: call_mode,
                allow_cash: eff_allow_cash,
                outside_flat: None,
                universe: None,
                sizing: &eff_sizing,
                pre_lagged: true,
                skip_rebalance,
                exec: resolved_exec,
            },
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
        || target.extract::<PyRef<'_, PyStratNeuralResearch>>().is_ok()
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
            SignalBacktestArgs {
                lab_ref,
                signal: target,
                top_k,
                top_hold,
                rebalance_every,
                warmup,
                min_score,
                fallback,
                tier: &eff_tier,
                allow_cash: eff_allow_cash_raw,
                sizing: &eff_sizing,
                exec: resolved_exec,
            },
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
        ExplicitWeightsArgs {
            lab_ref,
            dates: date_strs,
            codes: code_strs,
            weights_flat,
            tier: &eff_tier,
            mode,
            allow_cash: eff_allow_cash_raw,
            outside_flat,
            universe,
            sizing: &eff_sizing,
            pre_lagged: false,
            skip_rebalance: None,
            exec: resolved_exec,
        },
    )?;
    new_backtest_result_from_mapping(py, raw.bind(py), None, eff_booksize, eff_sizing == "nav")
}
