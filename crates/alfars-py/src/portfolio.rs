use numpy::IntoPyArray;
use numpy::ndarray::Array2;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString};

use alfars_core::ids::InstrumentId;
use alfars_core::time::{DateRange, Timestamp};

use super::conversions::{
    core_portfolio_err, date_from_py, extract_1d_f64, extract_1d_u64, timestamp_to_py, ts_from_py,
};
use super::opt::parse_market_tz;

fn portfolio_side_name(side: alfars_portfolio::OrderSide) -> &'static str {
    match side {
        alfars_portfolio::OrderSide::Buy => "buy",
        alfars_portfolio::OrderSide::Sell => "sell",
    }
}

struct OwnedBookSlice {
    rebalance_at: Timestamp,
    instruments: Vec<InstrumentId>,
    weights: Vec<f64>,
}

/// Blend multiple chronological long-only sleeve books onto their sorted union instrument axis.
///
/// Each sleeve is a chronological sequence of `(rebalance_at, instruments, weights)` tuples.
/// Step-hold carry-forward cursors select each sleeve's latest book at or before each emitted
/// timestamp (strictly causal, zero look-ahead), optionally filtered by civil-date `window`
/// evaluated in `market_tz` (`"UTC"`, `"Asia/Shanghai"`, or fixed offset `"±HH:MM"`).
#[pyfunction]
#[pyo3(signature = (
    sleeves,
    *,
    allocation = None,
    market_tz = "UTC",
    window = None,
    max_rebalance_dates = None,
    max_assets = None,
    max_target_cells = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Top-level stateless PyO3 entry point mirrors SleeveBlendConfig parameters"
)]
pub(crate) fn blend_sleeves<'py>(
    py: Python<'py>,
    sleeves: &Bound<'py, PyAny>,
    allocation: Option<&Bound<'py, PyAny>>,
    market_tz: &str,
    window: Option<&Bound<'py, PyAny>>,
    max_rebalance_dates: Option<usize>,
    max_assets: Option<usize>,
    max_target_cells: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    if sleeves.is_instance_of::<PyString>() || sleeves.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "sleeves must be a sequence of chronological sleeve book sequences",
        ));
    }
    let parsed_tz = parse_market_tz(market_tz)?;
    let parsed_alloc = match allocation {
        None => alfars_portfolio::SleeveAllocation::Equal,
        Some(obj) if obj.is_none() => alfars_portfolio::SleeveAllocation::Equal,
        Some(obj) => {
            if let Ok(name) = obj.extract::<String>() {
                if name == "equal" {
                    alfars_portfolio::SleeveAllocation::Equal
                } else {
                    return Err(PyValueError::new_err(format!(
                        "allocation string must be 'equal', got {name:?}"
                    )));
                }
            } else {
                let weights = extract_1d_f64(obj, "allocation").map_err(|_| {
                    PyTypeError::new_err("allocation must be 'equal' or a 1D sequence of floats")
                })?;
                alfars_portfolio::SleeveAllocation::Fixed(weights)
            }
        }
    };
    let parsed_window = match window {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
                return Err(PyTypeError::new_err(
                    "window must be a 2-tuple of (start, end) dates",
                ));
            }
            let items: Vec<Bound<'_, PyAny>> = obj.try_iter()?.collect::<PyResult<Vec<_>>>()?;
            let [start_obj, end_obj] = items.as_slice() else {
                return Err(PyValueError::new_err(
                    "window must contain exactly two endpoints",
                ));
            };
            let range = DateRange::new(date_from_py(start_obj)?, date_from_py(end_obj)?)
                .ok_or_else(|| PyValueError::new_err("window start must not exceed end"))?;
            Some(range)
        }
    };

    let mut owned_sleeves: Vec<Vec<OwnedBookSlice>> = Vec::new();
    for (s_idx, sleeve_item) in sleeves.try_iter()?.enumerate() {
        let sleeve_obj = sleeve_item?;
        if sleeve_obj.is_instance_of::<PyString>() || sleeve_obj.is_instance_of::<PyBytes>() {
            return Err(PyTypeError::new_err(format!(
                "sleeves[{s_idx}] must be a sequence of (rebalance_at, instruments, weights) tuples"
            )));
        }
        let mut owned_books = Vec::new();
        for (b_idx, book_item) in sleeve_obj.try_iter()?.enumerate() {
            let book_obj = book_item?;
            if book_obj.is_instance_of::<PyString>() || book_obj.is_instance_of::<PyBytes>() {
                return Err(PyTypeError::new_err(format!(
                    "sleeves[{s_idx}][{b_idx}] must be a 3-tuple (rebalance_at, instruments, weights)"
                )));
            }
            let fields: Vec<Bound<'_, PyAny>> =
                book_obj.try_iter()?.collect::<PyResult<Vec<_>>>()?;
            let [at_obj, inst_obj, weight_obj] = fields.as_slice() else {
                return Err(PyValueError::new_err(format!(
                    "sleeves[{s_idx}][{b_idx}] must be a 3-tuple (rebalance_at, instruments, weights)"
                )));
            };
            let rebalance_at = ts_from_py(at_obj)?;
            let raw_ids =
                extract_1d_u64(inst_obj, &format!("sleeves[{s_idx}][{b_idx}].instruments"))?;
            let instruments = raw_ids.into_iter().map(InstrumentId::new).collect();
            let weights =
                extract_1d_f64(weight_obj, &format!("sleeves[{s_idx}][{b_idx}].weights"))?;
            owned_books.push(OwnedBookSlice {
                rebalance_at,
                instruments,
                weights,
            });
        }
        owned_sleeves.push(owned_books);
    }

    let borrowed_books: Vec<Vec<alfars_portfolio::SleeveBookSlice<'_>>> = owned_sleeves
        .iter()
        .map(|books| {
            books
                .iter()
                .map(|b| alfars_portfolio::SleeveBookSlice {
                    rebalance_at: b.rebalance_at,
                    instruments: &b.instruments,
                    weights: &b.weights,
                })
                .collect()
        })
        .collect();
    let sleeve_slices: Vec<&[alfars_portfolio::SleeveBookSlice<'_>]> =
        borrowed_books.iter().map(Vec::as_slice).collect();

    let cfg = alfars_portfolio::SleeveBlendConfig {
        allocation: parsed_alloc,
        market_tz: parsed_tz,
        window: parsed_window,
        max_rebalance_dates,
        max_assets,
        max_target_cells,
    };
    let blended =
        alfars_portfolio::blend_sleeves(&sleeve_slices, &cfg).map_err(core_portfolio_err)?;

    let n_dates = blended.dates.len();
    let n_inst = blended.instruments.len();
    let n_sleeves = blended.allocation_weights.len();

    let py_dates = PyList::empty(py);
    for ts in &blended.dates {
        py_dates.append(timestamp_to_py(py, *ts)?)?;
    }
    let inst_u64: Vec<u64> = blended
        .instruments
        .iter()
        .copied()
        .map(InstrumentId::as_u64)
        .collect();
    let weights_arr = Array2::from_shape_vec((n_dates, n_inst), blended.weights)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py);
    let active_i64: Vec<i64> = blended
        .active_book_indices
        .into_iter()
        .map(|idx| {
            i64::try_from(idx).map_err(|_| PyRuntimeError::new_err("active book index exceeds i64"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let active_arr = Array2::from_shape_vec((n_dates, n_sleeves), active_i64)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py);

    let out = PyDict::new(py);
    out.set_item("dates", py_dates)?;
    out.set_item("instruments", inst_u64.into_pyarray(py))?;
    out.set_item("weights", weights_arr)?;
    out.set_item(
        "allocation_weights",
        blended.allocation_weights.into_pyarray(py),
    )?;
    out.set_item("active_book_indices", active_arr)?;
    Ok(out)
}

/// Plan a stateless dense portfolio rebalance (`mark_to_market` -> `apply_weight_deadzone` ->
/// `plan_order_intent`, ordered sells-first then buys by ascending `asset_index`).
///
/// Accepts Python sequences or 1D NumPy arrays and returns a dict with keys:
/// `nav`, `holdings_value`, `cash_ratio`, `active_holdings`, `position_values`,
/// `drifted_weights`, `target_values`, `any_trade`, `suppressed_count`, `full_exit_count`,
/// and `intents`.
#[pyfunction]
#[pyo3(signature = (
    cash,
    current_shares,
    target_weights,
    valuation_prices,
    *,
    exec_prices = None,
    fallback_prices = None,
    contract_multipliers = None,
    min_trade_delta = 0.0,
    lot_size = None,
    lot_rounding = "floor",
    max_position_values = None,
    min_trade_notional = 0.0,
    allow_short = false,
    allow_odd_lot_full_exit = true,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Top-level stateless PyO3 entry point mirrors PortfolioRebalanceConfig and dense market inputs"
)]
pub(crate) fn plan_portfolio_rebalance<'py>(
    py: Python<'py>,
    cash: f64,
    current_shares: &Bound<'py, PyAny>,
    target_weights: &Bound<'py, PyAny>,
    valuation_prices: &Bound<'py, PyAny>,
    exec_prices: Option<&Bound<'py, PyAny>>,
    fallback_prices: Option<&Bound<'py, PyAny>>,
    contract_multipliers: Option<&Bound<'py, PyAny>>,
    min_trade_delta: f64,
    lot_size: Option<f64>,
    lot_rounding: &str,
    max_position_values: Option<&Bound<'py, PyAny>>,
    min_trade_notional: f64,
    allow_short: bool,
    allow_odd_lot_full_exit: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let policy = match lot_rounding {
        "floor" => alfars_portfolio::LotRoundingPolicy::Floor,
        "nearest" => alfars_portfolio::LotRoundingPolicy::Nearest,
        "greedy_topup" => alfars_portfolio::LotRoundingPolicy::GreedyTopup,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown lot_rounding {other:?} (expected 'floor', 'nearest', or 'greedy_topup')"
            )));
        }
    };
    let shares_v = extract_1d_f64(current_shares, "current_shares")?;
    let weights_v = extract_1d_f64(target_weights, "target_weights")?;
    let val_px_v = extract_1d_f64(valuation_prices, "valuation_prices")?;
    let exec_px_v = match exec_prices {
        Some(obj) if !obj.is_none() => Some(extract_1d_f64(obj, "exec_prices")?),
        _ => None,
    };
    let fb_px_v = match fallback_prices {
        Some(obj) if !obj.is_none() => Some(extract_1d_f64(obj, "fallback_prices")?),
        _ => None,
    };
    let mults_v = match contract_multipliers {
        Some(obj) if !obj.is_none() => Some(extract_1d_f64(obj, "contract_multipliers")?),
        _ => None,
    };
    let caps_v = match max_position_values {
        Some(obj) if !obj.is_none() => Some(extract_1d_f64(obj, "max_position_values")?),
        _ => None,
    };

    let cfg = alfars_portfolio::PortfolioRebalanceConfig {
        min_trade_delta,
        lot_size,
        lot_rounding: policy,
        min_trade_notional,
        allow_short,
        allow_odd_lot_full_exit,
    };
    let res: alfars_portfolio::PortfolioRebalanceOutput =
        alfars_portfolio::plan_portfolio_rebalance(
            cash,
            &shares_v,
            &weights_v,
            &val_px_v,
            exec_px_v.as_deref(),
            fb_px_v.as_deref(),
            mults_v.as_deref(),
            caps_v.as_deref(),
            None,
            None,
            &cfg,
        )
        .map_err(core_portfolio_err)?;

    let py_intents = PyList::empty(py);
    for intent in &res.intents {
        let row = PyDict::new(py);
        row.set_item("asset_index", intent.asset_index)?;
        row.set_item("side", portfolio_side_name(intent.side))?;
        row.set_item("quantity", intent.quantity)?;
        row.set_item("effective_target_value", intent.effective_target_value)?;
        row.set_item("current_value", intent.current_value)?;
        row.set_item("is_full_close", intent.is_full_close)?;
        py_intents.append(row)?;
    }

    let out = PyDict::new(py);
    out.set_item("nav", res.valuation.nav)?;
    out.set_item("holdings_value", res.valuation.holdings_value)?;
    out.set_item("cash_ratio", res.valuation.cash_ratio)?;
    out.set_item("active_holdings", res.valuation.active_holdings)?;
    out.set_item("position_values", res.position_values.into_pyarray(py))?;
    out.set_item("drifted_weights", res.drifted_weights.into_pyarray(py))?;
    out.set_item("target_values", res.target_values.into_pyarray(py))?;
    out.set_item("any_trade", res.deadzone.any_trade)?;
    out.set_item("suppressed_count", res.deadzone.suppressed_count)?;
    out.set_item("full_exit_count", res.deadzone.full_exit_count)?;
    out.set_item("intents", py_intents)?;
    Ok(out)
}
