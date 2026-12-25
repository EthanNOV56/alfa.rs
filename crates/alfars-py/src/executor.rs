//! Stateless pure-compute Python entrypoints for L2 `alfars-executor` (ADR-015 Stage 3).

use numpy::IntoPyArray;
use numpy::ndarray::Array2;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList};

use alfars_executor::intraday::exec_skew::{
    IntradayTakerConfig, PassiveExecSkewConfig,
    simulate_intraday_taker_bars as exec_simulate_intraday_taker_bars,
    simulate_passive_exec_skew as exec_simulate_passive_exec_skew,
};
use alfars_executor::{
    LotRoundingPolicy, MatrixCostDecl, NavAccountConfig, NavMode, NavSlippageModel,
    RebalanceSchedule, T1CostDecl, TradableState, compute_t1_executed_turnover,
    run_nav_account_weights, t1_nav_flat_core,
};

use super::conversions::{
    exec_err_to_py, extract_1d_bool, extract_1d_f64, extract_2d_bool, extract_2d_f64,
};
use super::intraday::{PyIntradayBarAxis, passive_skew_result_to_py, taker_result_to_py};

/// Evaluate stateless T+1 two-leg matrix NAV with suspension-freeze carry and sided costs.
///
/// Accepts 2D `(T, N)` float64 NumPy arrays or nested sequences for `weights`, `exec_prices`,
/// and `close_prices`, delegates directly to `alfars_executor::t1_nav_flat_core`, and returns
/// a dict with keys:
/// - `ret`: 1D `np.ndarray[float64]` shape `(T,)` daily strategy returns
/// - `nav`: 1D `np.ndarray[float64]` shape `(T + 1,)` equity curve (`nav[0] == capital`)
/// - `turnover`: 1D `np.ndarray[float64]` shape `(T,)` two-sided executed weight turnover
/// - `freeze_events`: `list[dict[str, int | None]]` suspension-freeze spans
#[pyfunction]
#[pyo3(signature = (
    weights,
    exec_prices,
    close_prices,
    *,
    nav_mode = "compound",
    capital = 1.0,
    buy_fee = 0.0005,
    sell_fee = 0.0015,
    buy_slippage = 0.001,
    sell_slippage = 0.001,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Top-level stateless PyO3 entrypoint mirrors t1_nav_flat_core and T1CostDecl parameters"
)]
pub(crate) fn evaluate_t1_nav<'py>(
    py: Python<'py>,
    weights: &Bound<'py, PyAny>,
    exec_prices: &Bound<'py, PyAny>,
    close_prices: &Bound<'py, PyAny>,
    nav_mode: &str,
    capital: f64,
    buy_fee: f64,
    sell_fee: f64,
    buy_slippage: f64,
    sell_slippage: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let (n_dates, n_assets, w_flat) = extract_2d_f64(weights, "weights")?;
    if n_dates == 0 || n_assets == 0 {
        return Err(PyValueError::new_err(
            "weights must have positive 2D shape (T >= 1, N >= 1)",
        ));
    }
    let (x_rows, x_cols, x_flat) = extract_2d_f64(exec_prices, "exec_prices")?;
    if (x_rows, x_cols) != (n_dates, n_assets) {
        return Err(PyValueError::new_err(format!(
            "exec_prices shape ({x_rows}, {x_cols}) does not match weights shape ({n_dates}, {n_assets})"
        )));
    }
    let (c_rows, c_cols, c_flat) = extract_2d_f64(close_prices, "close_prices")?;
    if (c_rows, c_cols) != (n_dates, n_assets) {
        return Err(PyValueError::new_err(format!(
            "close_prices shape ({c_rows}, {c_cols}) does not match weights shape ({n_dates}, {n_assets})"
        )));
    }
    if w_flat.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(
            "weights must contain only finite values",
        ));
    }
    if !capital.is_finite() || capital <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "capital must be finite > 0.0 (got {capital})"
        )));
    }
    let mode = match nav_mode {
        "compound" => NavMode::Compound,
        "additive" => NavMode::Additive,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown nav_mode {other:?} (expected 'compound' or 'additive')"
            )));
        }
    };
    let cost = T1CostDecl {
        buy_fee,
        sell_fee,
        buy_slippage,
        sell_slippage,
    };
    cost.validate().map_err(exec_err_to_py)?;

    let res = t1_nav_flat_core(
        &w_flat, &c_flat, &x_flat, n_dates, n_assets, &cost, capital, mode, None, None,
    )
    .map_err(exec_err_to_py)?;
    let turnover = compute_t1_executed_turnover(&w_flat, &x_flat, n_dates, n_assets)
        .map_err(exec_err_to_py)?;

    let py_freezes = PyList::empty(py);
    for ev in &res.freeze_events {
        let entry = PyDict::new(py);
        entry.set_item("instrument", ev.instrument)?;
        entry.set_item("start", ev.start)?;
        entry.set_item("end", ev.end)?;
        entry.set_item("days", ev.days)?;
        py_freezes.append(entry)?;
    }

    let out = PyDict::new(py);
    out.set_item("ret", res.ret.into_pyarray(py))?;
    out.set_item("nav", res.nav.into_pyarray(py))?;
    out.set_item("turnover", turnover.into_pyarray(py))?;
    out.set_item("freeze_events", py_freezes)?;
    Ok(out)
}

/// Simulate a stateless compounding NAV account backtest directly via `run_nav_account_weights`.
///
/// Accepts 2D `(T, N)` float64 NumPy arrays or nested sequences for `weights`, `exec_prices`,
/// and `close_prices` plus optional tradability masks (`can_buy`, `can_sell`), `adv`,
/// `contract_multipliers`, and `skip_rebalance`. Supports continuous and integer-lot settlement
/// (`"floor"`, `"nearest"`, `"greedy_topup"`), `"flat"` and `"sqrt_impact"` slippage,
/// brokerage-only `min_commission`, `sell_before_buy`, and signed `allow_short` execution.
///
/// Returns a dict with keys `nav`, `ret`, `pnl`, `turnover`, `cost`, `cash_ratio`,
/// `realized_weights` (2D `(T, N)`), and `active_holdings` (1D int64 `(T,)`).
#[pyfunction]
#[pyo3(signature = (
    weights,
    exec_prices,
    close_prices,
    *,
    booksize = 1.0,
    buy_fee = 0.0005,
    sell_fee = 0.0015,
    buy_slippage = 0.001,
    sell_slippage = 0.001,
    lot_size = None,
    lot_rounding = "floor",
    slippage_model = "flat",
    impact_bps = 0.0,
    adv_floor = 1e6,
    adv = None,
    min_trade_delta = 0.0,
    min_commission = 0.0,
    allow_short = false,
    allow_cash = true,
    sell_before_buy = true,
    contract_multipliers = None,
    can_buy = None,
    can_sell = None,
    skip_rebalance = None,
    warmup_days = 0,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Top-level stateless PyO3 entrypoint mirrors NavAccountConfig and market-plane inputs"
)]
pub(crate) fn simulate_nav_backtest<'py>(
    py: Python<'py>,
    weights: &Bound<'py, PyAny>,
    exec_prices: &Bound<'py, PyAny>,
    close_prices: &Bound<'py, PyAny>,
    booksize: f64,
    buy_fee: f64,
    sell_fee: f64,
    buy_slippage: f64,
    sell_slippage: f64,
    lot_size: Option<&Bound<'py, PyAny>>,
    lot_rounding: &str,
    slippage_model: &str,
    impact_bps: f64,
    adv_floor: f64,
    adv: Option<&Bound<'py, PyAny>>,
    min_trade_delta: f64,
    min_commission: f64,
    allow_short: bool,
    allow_cash: bool,
    sell_before_buy: bool,
    contract_multipliers: Option<&Bound<'py, PyAny>>,
    can_buy: Option<&Bound<'py, PyAny>>,
    can_sell: Option<&Bound<'py, PyAny>>,
    skip_rebalance: Option<&Bound<'py, PyAny>>,
    warmup_days: i64,
) -> PyResult<Bound<'py, PyDict>> {
    let (n_dates, n_assets, w_flat) = extract_2d_f64(weights, "weights")?;
    if n_dates == 0 || n_assets == 0 {
        return Err(PyValueError::new_err(
            "weights must have positive 2D shape (T >= 1, N >= 1)",
        ));
    }
    let (x_rows, x_cols, x_flat) = extract_2d_f64(exec_prices, "exec_prices")?;
    if (x_rows, x_cols) != (n_dates, n_assets) {
        return Err(PyValueError::new_err(format!(
            "exec_prices shape ({x_rows}, {x_cols}) does not match weights shape ({n_dates}, {n_assets})"
        )));
    }
    let (c_rows, c_cols, c_flat) = extract_2d_f64(close_prices, "close_prices")?;
    if (c_rows, c_cols) != (n_dates, n_assets) {
        return Err(PyValueError::new_err(format!(
            "close_prices shape ({c_rows}, {c_cols}) does not match weights shape ({n_dates}, {n_assets})"
        )));
    }
    if w_flat.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(
            "weights must contain only finite values",
        ));
    }
    if !booksize.is_finite() || booksize <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "booksize must be finite > 0.0 (got {booksize})"
        )));
    }
    let cost = MatrixCostDecl {
        buy_fee,
        sell_fee,
        buy_slippage,
        sell_slippage,
    };
    cost.validate().map_err(exec_err_to_py)?;

    let parsed_lot_size = match lot_size {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            if obj.is_instance_of::<PyBool>() || obj.cast::<PyInt>().is_err() {
                return Err(PyTypeError::new_err(
                    "lot_size must be a positive integer or None",
                ));
            }
            let raw: i64 = obj.extract().map_err(|_| {
                PyValueError::new_err("lot_size must be a positive integer within platform range")
            })?;
            if raw <= 0 {
                return Err(PyValueError::new_err(format!(
                    "lot_size must be > 0 (got {raw})"
                )));
            }
            Some(
                usize::try_from(raw)
                    .map_err(|_| PyValueError::new_err("lot_size must fit platform usize"))?,
            )
        }
    };

    let parsed_rounding = match lot_rounding {
        "floor" => LotRoundingPolicy::Floor,
        "nearest" => LotRoundingPolicy::Nearest,
        "greedy_topup" => LotRoundingPolicy::GreedyTopup,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown lot_rounding {other:?} (expected 'floor', 'nearest', or 'greedy_topup')"
            )));
        }
    };

    if !impact_bps.is_finite() || impact_bps < 0.0 {
        return Err(PyValueError::new_err(format!(
            "impact_bps must be finite >= 0.0 (got {impact_bps})"
        )));
    }
    if !adv_floor.is_finite() || adv_floor <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "adv_floor must be finite > 0.0 (got {adv_floor})"
        )));
    }
    let parsed_slippage = match slippage_model {
        "flat" => NavSlippageModel::Flat,
        "sqrt_impact" => NavSlippageModel::SqrtImpact {
            impact_bps,
            adv_floor,
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown slippage_model {other:?} (expected 'flat' or 'sqrt_impact')"
            )));
        }
    };

    if !min_trade_delta.is_finite() || min_trade_delta < 0.0 {
        return Err(PyValueError::new_err(format!(
            "min_trade_delta must be finite >= 0.0 (got {min_trade_delta})"
        )));
    }
    if !min_commission.is_finite() || min_commission < 0.0 {
        return Err(PyValueError::new_err(format!(
            "min_commission must be finite >= 0.0 (got {min_commission})"
        )));
    }
    if warmup_days < 0 {
        return Err(PyValueError::new_err(format!(
            "warmup_days must be >= 0 (got {warmup_days})"
        )));
    }
    let parsed_warmup = usize::try_from(warmup_days)
        .map_err(|_| PyValueError::new_err("warmup_days out of range"))?;

    let adv_flat = match adv {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let (a_rows, a_cols, flat) = extract_2d_f64(obj, "adv")?;
            if (a_rows, a_cols) != (n_dates, n_assets) {
                return Err(PyValueError::new_err(format!(
                    "adv shape ({a_rows}, {a_cols}) does not match weights shape ({n_dates}, {n_assets})"
                )));
            }
            Some(flat)
        }
    };

    let mults_vec = match contract_multipliers {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let v = extract_1d_f64(obj, "contract_multipliers")?;
            if v.len() != n_assets {
                return Err(PyValueError::new_err(format!(
                    "contract_multipliers length {} != n_assets ({n_assets})",
                    v.len()
                )));
            }
            if v.iter().any(|m| !m.is_finite() || *m <= 0.0) {
                return Err(PyValueError::new_err(
                    "contract_multipliers entries must be finite > 0.0",
                ));
            }
            Some(v)
        }
    };

    let buy_mask = match can_buy {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let (b_rows, b_cols, flat) = extract_2d_bool(obj, "can_buy")?;
            if (b_rows, b_cols) != (n_dates, n_assets) {
                return Err(PyValueError::new_err(format!(
                    "can_buy shape ({b_rows}, {b_cols}) does not match weights shape ({n_dates}, {n_assets})"
                )));
            }
            Some(flat)
        }
    };
    let sell_mask = match can_sell {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let (s_rows, s_cols, flat) = extract_2d_bool(obj, "can_sell")?;
            if (s_rows, s_cols) != (n_dates, n_assets) {
                return Err(PyValueError::new_err(format!(
                    "can_sell shape ({s_rows}, {s_cols}) does not match weights shape ({n_dates}, {n_assets})"
                )));
            }
            Some(flat)
        }
    };

    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| PyValueError::new_err("weights shape overflows allocation size"))?;
    let mut states = Vec::with_capacity(cells);
    for idx in 0..cells {
        let cb = buy_mask.as_ref().is_none_or(|m| m[idx]);
        let cs = sell_mask.as_ref().is_none_or(|m| m[idx]);
        let st = match (cb, cs) {
            (true, true) => TradableState::Normal,
            (false, true) => TradableState::LimitUp,
            (true, false) => TradableState::LimitDown,
            (false, false) => TradableState::Suspended,
        };
        states.push(st);
    }

    let skip_vec = match skip_rebalance {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let v = extract_1d_bool(obj, "skip_rebalance")?;
            if v.len() != n_dates {
                return Err(PyValueError::new_err(format!(
                    "skip_rebalance length {} != n_dates ({n_dates})",
                    v.len()
                )));
            }
            Some(v)
        }
    };

    let cfg = NavAccountConfig {
        booksize,
        schedule: RebalanceSchedule::Daily,
        warmup_days: parsed_warmup,
        allow_cash,
        lot_size: parsed_lot_size,
        lot_rounding: parsed_rounding,
        slippage_model: parsed_slippage,
        min_trade_delta,
        skip_rebalance: skip_vec,
        allow_short,
        sell_before_buy,
        contract_multipliers: mults_vec,
        min_commission,
        buy_commission_rate: None,
        sell_commission_rate: None,
    };

    let res = run_nav_account_weights(
        &w_flat,
        &c_flat,
        &x_flat,
        &states,
        adv_flat.as_deref(),
        n_dates,
        n_assets,
        &cost,
        None,
        &cfg,
    )
    .map_err(exec_err_to_py)?;

    let rw_arr = Array2::from_shape_vec((n_dates, n_assets), res.realized_weights)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py);
    let holdings_i64: Vec<i64> = res
        .n_holdings
        .into_iter()
        .map(|cnt| {
            i64::try_from(cnt)
                .map_err(|_| PyRuntimeError::new_err("active_holdings count exceeds i64"))
        })
        .collect::<PyResult<Vec<_>>>()?;

    let out = PyDict::new(py);
    out.set_item("nav", res.nav.into_pyarray(py))?;
    out.set_item("ret", res.ret.into_pyarray(py))?;
    out.set_item("pnl", res.pnl.into_pyarray(py))?;
    out.set_item("turnover", res.turnover.into_pyarray(py))?;
    out.set_item("cost", res.cost.into_pyarray(py))?;
    out.set_item("cash_ratio", res.cash_ratio.into_pyarray(py))?;
    out.set_item("realized_weights", rw_arr)?;
    out.set_item("active_holdings", holdings_i64.into_pyarray(py))?;
    Ok(out)
}

/// Simulate a non-overlapping causal intraday taker bar strategy across `IntradayBarAxis`
/// continuous sessions with half-spread and proportional fee costs.
#[pyfunction]
#[pyo3(signature = (
    axis,
    signals,
    bar_returns_bps,
    spread_bps,
    *,
    horizon_bars = 1,
    latency_bars = 0,
    skip_session_open_bars = 1,
    dollar_neutral = true,
    fee_bps = 0.0,
    charge_session_close_cost = false,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Top-level stateless PyO3 entrypoint mirrors IntradayTakerConfig parameters"
)]
pub(crate) fn simulate_intraday_taker_bars<'py>(
    py: Python<'py>,
    axis: &PyIntradayBarAxis,
    signals: &Bound<'py, PyAny>,
    bar_returns_bps: &Bound<'py, PyAny>,
    spread_bps: &Bound<'py, PyAny>,
    horizon_bars: usize,
    latency_bars: usize,
    skip_session_open_bars: usize,
    dollar_neutral: bool,
    fee_bps: f64,
    charge_session_close_cost: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (s_bars, n_assets, s_flat) = extract_2d_f64(signals, "signals")?;
    let (r_bars, r_assets, r_flat) = extract_2d_f64(bar_returns_bps, "bar_returns_bps")?;
    let (p_bars, p_assets, p_flat) = extract_2d_f64(spread_bps, "spread_bps")?;
    if (s_bars, n_assets) != (r_bars, r_assets) || (s_bars, n_assets) != (p_bars, p_assets) {
        return Err(PyValueError::new_err(format!(
            "shape mismatch: signals=({s_bars},{n_assets}), bar_returns_bps=({r_bars},{r_assets}), spread_bps=({p_bars},{p_assets})"
        )));
    }
    let cfg = IntradayTakerConfig {
        horizon_bars,
        latency_bars,
        skip_session_open_bars,
        dollar_neutral,
        fee_bps,
        charge_session_close_cost,
    };
    let res =
        exec_simulate_intraday_taker_bars(&axis.inner, &s_flat, &r_flat, &p_flat, n_assets, &cfg)
            .map_err(exec_err_to_py)?;
    taker_result_to_py(py, res)
}

/// Evaluate causal signal-driven TWAP child-order deferral skew on L1 `bid1`/`ask1` prices
/// strictly within continuous `IntradayBarAxis` sessions.
#[pyfunction]
#[pyo3(signature = (
    axis,
    signals,
    bid1_prices,
    ask1_prices,
    *,
    defer_bars = 1,
    latency_bars = 0,
    step_bars = 1,
    skip_session_open_bars = 1,
    signal_threshold = 0.0,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Top-level stateless PyO3 entrypoint mirrors PassiveExecSkewConfig parameters"
)]
pub(crate) fn simulate_passive_exec_skew<'py>(
    py: Python<'py>,
    axis: &PyIntradayBarAxis,
    signals: &Bound<'py, PyAny>,
    bid1_prices: &Bound<'py, PyAny>,
    ask1_prices: &Bound<'py, PyAny>,
    defer_bars: usize,
    latency_bars: usize,
    step_bars: usize,
    skip_session_open_bars: usize,
    signal_threshold: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let (s_bars, n_assets, s_flat) = extract_2d_f64(signals, "signals")?;
    let (b_bars, b_assets, b_flat) = extract_2d_f64(bid1_prices, "bid1_prices")?;
    let (a_bars, a_assets, a_flat) = extract_2d_f64(ask1_prices, "ask1_prices")?;
    if (s_bars, n_assets) != (b_bars, b_assets) || (s_bars, n_assets) != (a_bars, a_assets) {
        return Err(PyValueError::new_err(format!(
            "shape mismatch: signals=({s_bars},{n_assets}), bid1_prices=({b_bars},{b_assets}), ask1_prices=({a_bars},{a_assets})"
        )));
    }
    let cfg = PassiveExecSkewConfig {
        defer_bars,
        latency_bars,
        step_bars,
        skip_session_open_bars,
        signal_threshold,
    };
    let res =
        exec_simulate_passive_exec_skew(&axis.inner, &s_flat, &b_flat, &a_flat, n_assets, &cfg)
            .map_err(exec_err_to_py)?;
    passive_skew_result_to_py(py, res)
}
