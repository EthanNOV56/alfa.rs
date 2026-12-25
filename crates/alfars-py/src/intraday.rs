//! Intraday session-axis contracts, Parquet v2 RowGroup-pruned zero-copy Arrow readers,
//! and the `IntradayResearchLab` microstructure orchestrator (`intraday`).

use std::path::PathBuf;
use std::sync::Arc;

use arrow::datatypes::Schema;
use numpy::IntoPyArray;
use numpy::ndarray::Array2;
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple, PyType};

use alfars_contracts::{IntradayBarAxis, SessionSegment};
use alfars_data::panel::intraday_panel::IntradayBarPanel;
use alfars_data::storage::{
    inspect_parquet_row_group_keys as data_inspect_rg_keys,
    read_parquet_row_groups_by_keys as data_read_rg_by_keys,
};
use alfars_executor::intraday::exec_skew::{
    IntradayTakerConfig, IntradayTakerResult, PassiveExecSkewConfig, PassiveExecSkewResult,
};
use alfars_expr::kernels::lob_ofi::{LobOfiConfig, LobOfiOutput, TradeImbalanceOutput, TradeSide};
use alfars_lab::{IntradayDayOfiReport, IntradayResearchLab, IntradaySymbolOfiReport};
use alfars_learn::cross_impact::{CrossImpactConfig, CrossImpactPenalty};
use alfars_strat::cross_impact::CrossImpactDayPanel;

use super::arrow_bridge::record_batches_to_format;
use super::conversions::{expand_tilde, extract_1d_f64, extract_2d_f64, lab_err};

/// Half-open continuous intraday trading session segment `[start_ms, end_ms)` in ms since midnight.
#[pyclass(name = "SessionSegment", from_py_object, frozen)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PySessionSegment {
    pub(crate) inner: SessionSegment,
}

#[pymethods]
impl PySessionSegment {
    #[new]
    fn new(session_id: u16, start_ms: u32, end_ms: u32) -> PyResult<Self> {
        let inner =
            SessionSegment::new(session_id, start_ms, end_ms).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn session_id(&self) -> u16 {
        self.inner.session_id
    }

    #[getter]
    fn start_ms(&self) -> u32 {
        self.inner.start_ms
    }

    #[getter]
    fn end_ms(&self) -> u32 {
        self.inner.end_ms
    }

    #[getter]
    fn duration_ms(&self) -> u32 {
        self.inner.duration_ms()
    }

    /// Return `True` iff `ts_ms` falls within `[start_ms, end_ms)`.
    fn contains_ms(&self, ts_ms: u32) -> bool {
        self.inner.contains_ms(ts_ms)
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(rhs) = other.extract::<PyRef<'_, PySessionSegment>>() else {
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
            "SessionSegment(session_id={}, start_ms={}, end_ms={})",
            self.inner.session_id, self.inner.start_ms, self.inner.end_ms
        )
    }
}

/// Ordered, session-segmented intraday bar time axis with explicit continuous session boundaries.
#[pyclass(name = "IntradayBarAxis", from_py_object, frozen)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PyIntradayBarAxis {
    pub(crate) inner: IntradayBarAxis,
}

pub(crate) fn extract_segments(obj: &Bound<'_, PyAny>) -> PyResult<Vec<SessionSegment>> {
    let mut out = Vec::new();
    for item in obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err("segments must be an iterable of SessionSegment"))?
    {
        let seg = item?
            .extract::<PyRef<'_, PySessionSegment>>()
            .map_err(|_| PyTypeError::new_err("segments items must be SessionSegment instances"))?;
        out.push(seg.inner);
    }
    Ok(out)
}

#[pymethods]
impl PyIntradayBarAxis {
    #[new]
    fn new(
        bar_interval_ms: u32,
        segments: &Bound<'_, PyAny>,
        bar_ts_ms: Vec<u32>,
        session_ids: Vec<u16>,
    ) -> PyResult<Self> {
        let segs = extract_segments(segments)?;
        let inner = IntradayBarAxis::try_new(bar_interval_ms, segs, bar_ts_ms, session_ids)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Construct a regular bar axis partitioning each `SessionSegment` at fixed `bar_interval_ms`.
    #[classmethod]
    fn from_segments(
        _cls: &Bound<'_, PyType>,
        bar_interval_ms: u32,
        segments: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let segs = extract_segments(segments)?;
        let inner = IntradayBarAxis::from_segments(bar_interval_ms, segs)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[getter]
    fn bar_interval_ms(&self) -> u32 {
        self.inner.bar_interval_ms
    }

    #[getter]
    fn segments(&self) -> Vec<PySessionSegment> {
        self.inner
            .segments
            .iter()
            .copied()
            .map(|inner| PySessionSegment { inner })
            .collect()
    }

    #[getter]
    fn bar_ts_ms<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<u32>> {
        self.inner.bar_ts_ms.clone().into_pyarray(py)
    }

    #[getter]
    fn session_ids<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<u16>> {
        self.inner.session_ids.clone().into_pyarray(py)
    }

    #[getter]
    fn n_bars(&self) -> usize {
        self.inner.n_bars()
    }

    /// Return contiguous `(session_id, start_bar, end_bar)` ranges grouped by `session_id`.
    fn session_ranges(&self) -> Vec<(u16, usize, usize)> {
        self.inner.session_ranges()
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(rhs) = other.extract::<PyRef<'_, PyIntradayBarAxis>>() else {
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
            "IntradayBarAxis(bar_interval_ms={}, n_bars={}, n_segments={})",
            self.inner.bar_interval_ms,
            self.inner.n_bars(),
            self.inner.segments.len()
        )
    }
}

/// Internal opaque handle to a RowGroup-pruned loaded multi-symbol L2 bar panel.
#[pyclass(name = "_IntradayBarPanel", frozen)]
pub(crate) struct PyIntradayBarPanel {
    pub(crate) inner: IntradayBarPanel,
}

#[pymethods]
impl PyIntradayBarPanel {
    #[getter]
    fn axis(&self) -> PyIntradayBarAxis {
        PyIntradayBarAxis {
            inner: self.inner.axis().clone(),
        }
    }

    #[getter]
    fn symbols(&self) -> Vec<String> {
        self.inner.symbols().to_vec()
    }

    #[getter]
    fn n_symbols(&self) -> usize {
        self.inner.n_symbols()
    }

    #[getter]
    fn n_bars(&self) -> usize {
        self.inner.axis().n_bars()
    }

    #[getter]
    fn n_levels(&self) -> usize {
        self.inner.n_levels()
    }

    fn __repr__(&self) -> String {
        format!(
            "_IntradayBarPanel(n_symbols={}, n_bars={}, n_levels={})",
            self.inner.n_symbols(),
            self.inner.axis().n_bars(),
            self.inner.n_levels()
        )
    }
}

fn lob_ofi_output_to_py<'py>(py: Python<'py>, ofi: LobOfiOutput) -> PyResult<Bound<'py, PyDict>> {
    let n_bars = ofi.axis.n_bars();
    let m = ofi.n_levels;
    let d = PyDict::new(py);
    d.set_item("axis", PyIntradayBarAxis { inner: ofi.axis })?;
    d.set_item("n_levels", m)?;
    d.set_item(
        "ofi",
        Array2::from_shape_vec((n_bars, m), ofi.ofi)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py),
    )?;
    d.set_item(
        "avg_depth",
        Array2::from_shape_vec((n_bars, m), ofi.avg_depth)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py),
    )?;
    d.set_item("mid", ofi.mid.into_pyarray(py))?;
    d.set_item("dp", ofi.dp.into_pyarray(py))?;
    d.set_item("ret_bps", ofi.ret_bps.into_pyarray(py))?;
    d.set_item("spread", ofi.spread.into_pyarray(py))?;
    d.set_item("snap_counts", ofi.snap_counts.into_pyarray(py))?;
    d.set_item("valid_frac", ofi.valid_frac)?;
    Ok(d)
}

fn symbol_ofi_report_to_py<'py>(
    py: Python<'py>,
    rep: IntradaySymbolOfiReport,
) -> PyResult<Bound<'py, PyDict>> {
    let n_bars = rep.ofi.axis.n_bars();
    let n_use = rep.n_levels_use;
    let d = lob_ofi_output_to_py(py, rep.ofi)?;
    d.set_item("symbol", rep.symbol)?;
    d.set_item("n_levels_use", n_use)?;
    d.set_item(
        "mlofi",
        Array2::from_shape_vec((n_bars, n_use), rep.mlofi)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py),
    )?;
    Ok(d)
}

fn day_ofi_report_to_py<'py>(
    py: Python<'py>,
    rep: IntradayDayOfiReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("axis", PyIntradayBarAxis { inner: rep.axis })?;
    d.set_item("symbols", rep.symbols)?;
    let per_sym = PyDict::new(py);
    for item in rep.per_symbol {
        let sym = item.symbol.clone();
        per_sym.set_item(sym, symbol_ofi_report_to_py(py, item)?)?;
    }
    d.set_item("per_symbol", per_sym)?;
    Ok(d)
}

fn trade_imbalance_to_py<'py>(
    py: Python<'py>,
    out: TradeImbalanceOutput,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("axis", PyIntradayBarAxis { inner: out.axis })?;
    d.set_item("ti", out.ti.into_pyarray(py))?;
    d.set_item("trade_vol", out.trade_vol.into_pyarray(py))?;
    d.set_item("buy_vol", out.buy_vol.into_pyarray(py))?;
    d.set_item("sell_vol", out.sell_vol.into_pyarray(py))?;
    d.set_item("trade_notional", out.trade_notional.into_pyarray(py))?;
    d.set_item("n_valid_trades", out.n_valid_trades)?;
    d.set_item("n_dropped_trades", out.n_dropped_trades)?;
    Ok(d)
}

pub(crate) fn taker_result_to_py<'py>(
    py: Python<'py>,
    res: IntradayTakerResult,
) -> PyResult<Bound<'py, PyDict>> {
    let dec_i64: Vec<i64> = res
        .decision_bars
        .into_iter()
        .map(|v| i64::try_from(v).unwrap_or(i64::MAX))
        .collect();
    let exec_i64: Vec<i64> = res
        .exec_bars
        .into_iter()
        .map(|v| i64::try_from(v).unwrap_or(i64::MAX))
        .collect();
    let d = PyDict::new(py);
    d.set_item("n_steps", res.n_steps)?;
    d.set_item("decision_bars", dec_i64.into_pyarray(py))?;
    d.set_item("exec_bars", exec_i64.into_pyarray(py))?;
    d.set_item("gross_returns_bps", res.gross_returns_bps.into_pyarray(py))?;
    d.set_item("cost_bps", res.cost_bps.into_pyarray(py))?;
    d.set_item("net_returns_bps", res.net_returns_bps.into_pyarray(py))?;
    d.set_item("turnover_1way", res.turnover_1way.into_pyarray(py))?;
    d.set_item("mean_gross_bps", res.mean_gross_bps)?;
    d.set_item("mean_cost_bps", res.mean_cost_bps)?;
    d.set_item("mean_net_bps", res.mean_net_bps)?;
    d.set_item("total_gross_bps", res.total_gross_bps)?;
    d.set_item("total_net_bps", res.total_net_bps)?;
    Ok(d)
}

pub(crate) fn passive_skew_result_to_py<'py>(
    py: Python<'py>,
    res: PassiveExecSkewResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("n_arrival_bars", res.n_arrival_bars)?;
    d.set_item("valid_buy_orders", res.valid_buy_orders)?;
    d.set_item("valid_sell_orders", res.valid_sell_orders)?;
    d.set_item("deferred_buy_orders", res.deferred_buy_orders)?;
    d.set_item("deferred_sell_orders", res.deferred_sell_orders)?;
    d.set_item("buy_defer_rate", res.buy_defer_rate)?;
    d.set_item("sell_defer_rate", res.sell_defer_rate)?;
    d.set_item(
        "baseline_buy_twap_px",
        res.baseline_buy_twap_px.into_pyarray(py),
    )?;
    d.set_item(
        "skewed_buy_twap_px",
        res.skewed_buy_twap_px.into_pyarray(py),
    )?;
    d.set_item(
        "baseline_sell_twap_px",
        res.baseline_sell_twap_px.into_pyarray(py),
    )?;
    d.set_item(
        "skewed_sell_twap_px",
        res.skewed_sell_twap_px.into_pyarray(py),
    )?;
    d.set_item(
        "per_asset_buy_savings_bps",
        res.per_asset_buy_savings_bps.into_pyarray(py),
    )?;
    d.set_item(
        "per_asset_sell_savings_bps",
        res.per_asset_sell_savings_bps.into_pyarray(py),
    )?;
    d.set_item("mean_buy_savings_bps", res.mean_buy_savings_bps)?;
    d.set_item("mean_sell_savings_bps", res.mean_sell_savings_bps)?;
    d.set_item("mean_symmetric_savings_bps", res.mean_symmetric_savings_bps)?;
    Ok(d)
}

fn extract_1d_u32(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u32>> {
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<u32>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i64>>() {
        return arr
            .as_array()
            .iter()
            .map(|&v| {
                u32::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("{name} entry {v} out of u32 range"))
                })
            })
            .collect();
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i32>>() {
        return arr
            .as_array()
            .iter()
            .map(|&v| {
                u32::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("{name} entry {v} out of u32 range"))
                })
            })
            .collect();
    }
    obj.extract::<Vec<u32>>()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a 1D uint32/int sequence")))
}

fn extract_trade_sides(obj: &Bound<'_, PyAny>) -> PyResult<Vec<TradeSide>> {
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i8>>() {
        return Ok(arr
            .as_array()
            .iter()
            .map(|&v| match v.cmp(&0) {
                std::cmp::Ordering::Greater => TradeSide::Buy,
                std::cmp::Ordering::Less => TradeSide::Sell,
                std::cmp::Ordering::Equal => TradeSide::Neutral,
            })
            .collect());
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i64>>() {
        return Ok(arr
            .as_array()
            .iter()
            .map(|&v| match v.cmp(&0) {
                std::cmp::Ordering::Greater => TradeSide::Buy,
                std::cmp::Ordering::Less => TradeSide::Sell,
                std::cmp::Ordering::Equal => TradeSide::Neutral,
            })
            .collect());
    }
    let mut out = Vec::new();
    for item in obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err("sides must be a 1D sequence of ints or strings"))?
    {
        let elem = item?;
        if let Ok(v) = elem.extract::<i64>() {
            out.push(match v.cmp(&0) {
                std::cmp::Ordering::Greater => TradeSide::Buy,
                std::cmp::Ordering::Less => TradeSide::Sell,
                std::cmp::Ordering::Equal => TradeSide::Neutral,
            });
        } else if let Ok(s) = elem.extract::<String>() {
            let side = match s.trim().to_ascii_lowercase().as_str() {
                "b" | "buy" | "1" | "+1" => TradeSide::Buy,
                "s" | "sell" | "-1" => TradeSide::Sell,
                "n" | "neutral" | "0" => TradeSide::Neutral,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown trade side {other:?} (expected 'buy'/'B'/1, 'sell'/'S'/-1, or 'neutral'/0)"
                    )));
                }
            };
            out.push(side);
        } else {
            return Err(PyTypeError::new_err(
                "sides entries must be ints (+1/-1/0) or strings ('buy'/'sell'/'neutral')",
            ));
        }
    }
    Ok(out)
}

fn extract_3d_f64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<(usize, usize, usize, Vec<f64>)> {
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray3<f64>>() {
        let view = arr.as_array();
        let (d0, d1, d2) = view.dim();
        return Ok((d0, d1, d2, view.iter().copied().collect()));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray3<f32>>() {
        let view = arr.as_array();
        let (d0, d1, d2) = view.dim();
        return Ok((d0, d1, d2, view.iter().map(|&v| f64::from(v)).collect()));
    }
    let np = PyModule::import(obj.py(), "numpy")?;
    let kwargs = PyDict::new(obj.py());
    kwargs.set_item("dtype", np.getattr("float64")?)?;
    let contig = np
        .getattr("ascontiguousarray")?
        .call((obj,), Some(&kwargs))?;
    let arr: numpy::PyReadonlyArray3<f64> = contig.extract().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a 3D float array (n_bars, n_assets, n_features)"
        ))
    })?;
    let view = arr.as_array();
    let (d0, d1, d2) = view.dim();
    Ok((d0, d1, d2, view.iter().copied().collect()))
}

/// Exchange-agnostic intraday microstructure research session (`IntradayResearchLab`).
///
/// Orchestrates RowGroup-pruned Parquet L2 panel loading, multi-level OFI / MLOFI / trade
/// imbalance computation, rolling multi-day cross-impact regression, and causal taker /
/// passive TWAP execution-skew simulation.
#[pyclass(name = "IntradayResearchLab", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub(crate) struct PyIntradayResearchLab {
    pub(crate) inner: IntradayResearchLab,
}

#[pymethods]
impl PyIntradayResearchLab {
    #[new]
    #[pyo3(signature = (key_column="symbol", *, default_depth_eps=1e-6))]
    fn new(key_column: &str, default_depth_eps: f64) -> PyResult<Self> {
        let inner = IntradayResearchLab::try_new(key_column, default_depth_eps).map_err(lab_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn key_column(&self) -> &str {
        &self.inner.key_column
    }

    #[getter]
    fn default_depth_eps(&self) -> f64 {
        self.inner.default_depth_eps
    }

    /// Load a single day's multi-symbol L2 bar panel using Parquet Footer RowGroup pruning.
    #[pyo3(signature = (path, *, symbols=None, axis_override=None))]
    fn load_day(
        &self,
        path: PathBuf,
        symbols: Option<Vec<String>>,
        axis_override: Option<PyIntradayBarAxis>,
    ) -> PyResult<PyIntradayBarPanel> {
        let expanded = expand_tilde(path);
        let sym_refs: Option<Vec<&str>> = symbols
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let panel = self
            .inner
            .load_day(
                &expanded,
                sym_refs.as_deref(),
                axis_override.map(|a| a.inner),
            )
            .map_err(lab_err)?;
        Ok(PyIntradayBarPanel { inner: panel })
    }

    /// Lookup a symbol's ordinal column index in a loaded intraday bar panel.
    fn symbol_index(&self, panel: &PyIntradayBarPanel, symbol: &str) -> Option<usize> {
        self.inner.symbol_index(&panel.inner, symbol)
    }

    /// Compute multi-level OFI and normalized MLOFI across all symbols in `panel`.
    #[pyo3(signature = (panel, *, n_levels_use=5, depth_eps=None, causal_mean_depth=None))]
    fn compute_ofi_day<'py>(
        &self,
        py: Python<'py>,
        panel: &PyIntradayBarPanel,
        n_levels_use: usize,
        depth_eps: Option<f64>,
        causal_mean_depth: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cmd = match causal_mean_depth {
            None => None,
            Some(obj) if obj.is_none() => None,
            Some(obj) => Some(extract_1d_f64(obj, "causal_mean_depth")?),
        };
        let rep = self
            .inner
            .compute_ofi_day(&panel.inner, n_levels_use, depth_eps, cmd.as_deref())
            .map_err(lab_err)?;
        day_ofi_report_to_py(py, rep)
    }

    /// Compute multi-level OFI and normalized MLOFI for one symbol looked up by name.
    #[pyo3(signature = (panel, symbol, *, n_levels_use=5, depth_eps=None, causal_mean_depth=None))]
    fn compute_ofi_symbol<'py>(
        &self,
        py: Python<'py>,
        panel: &PyIntradayBarPanel,
        symbol: &str,
        n_levels_use: usize,
        depth_eps: Option<f64>,
        causal_mean_depth: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cmd = match causal_mean_depth {
            None => None,
            Some(obj) if obj.is_none() => None,
            Some(obj) => Some(extract_1d_f64(obj, "causal_mean_depth")?),
        };
        let rep = self
            .inner
            .compute_ofi_symbol(
                &panel.inner,
                symbol,
                n_levels_use,
                depth_eps,
                cmd.as_deref(),
            )
            .map_err(lab_err)?;
        symbol_ofi_report_to_py(py, rep)
    }

    /// Stream a RowGroup-per-key Parquet day file in bounded symbol chunks, computing OFI + MLOFI.
    #[pyo3(signature = (path, *, symbols=None, chunk_size=32, n_levels_use=5, depth_eps=None, axis_override=None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 method mirrors IntradayResearchLab::stream_day_ofi_chunks arguments"
    )]
    fn stream_day_ofi_chunks<'py>(
        &self,
        py: Python<'py>,
        path: PathBuf,
        symbols: Option<Vec<String>>,
        chunk_size: usize,
        n_levels_use: usize,
        depth_eps: Option<f64>,
        axis_override: Option<PyIntradayBarAxis>,
    ) -> PyResult<Bound<'py, PyList>> {
        let expanded = expand_tilde(path);
        let sym_refs: Option<Vec<&str>> = symbols
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let reports = self
            .inner
            .stream_day_ofi_chunks(
                &expanded,
                sym_refs.as_deref(),
                chunk_size,
                n_levels_use,
                depth_eps,
                axis_override.map(|a| a.inner),
            )
            .map_err(lab_err)?;
        let out = PyList::empty(py);
        for rep in reports {
            out.append(symbol_ofi_report_to_py(py, rep)?)?;
        }
        Ok(out)
    }

    /// Compute multi-level OFI directly from raw L2 order-book tick arrays partitioned by `segments`.
    #[pyo3(signature = (
        ts_ms,
        bid_prices,
        bid_vols,
        ask_prices,
        ask_vols,
        *,
        bar_interval_ms,
        segments,
        n_levels,
        depth_eps = 1e-6,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Raw tick OFI computation takes 5 parallel L2 arrays plus session axis configuration"
    )]
    fn compute_ofi_raw_ticks<'py>(
        &self,
        py: Python<'py>,
        ts_ms: &Bound<'py, PyAny>,
        bid_prices: &Bound<'py, PyAny>,
        bid_vols: &Bound<'py, PyAny>,
        ask_prices: &Bound<'py, PyAny>,
        ask_vols: &Bound<'py, PyAny>,
        bar_interval_ms: u32,
        segments: &Bound<'py, PyAny>,
        n_levels: usize,
        depth_eps: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ts = extract_1d_u32(ts_ms, "ts_ms")?;
        let bp = extract_2d_f64(bid_prices, "bid_prices")?.2;
        let bv = extract_2d_f64(bid_vols, "bid_vols")?.2;
        let ap = extract_2d_f64(ask_prices, "ask_prices")?.2;
        let av = extract_2d_f64(ask_vols, "ask_vols")?.2;
        let segs = extract_segments(segments)?;
        let cfg = LobOfiConfig {
            bar_interval_ms,
            segments: segs,
            n_levels,
            depth_eps,
        };
        let out = self
            .inner
            .compute_ofi_raw_ticks(&ts, &bp, &bv, &ap, &av, &cfg)
            .map_err(lab_err)?;
        lob_ofi_output_to_py(py, out)
    }

    /// Compute session-segmented Trade Imbalance (`TI`) and volume from raw trade ticks.
    #[pyo3(signature = (ts_ms, prices, qtys, sides, *, bar_interval_ms, segments))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Raw tick trade imbalance takes parallel timestamp, price, qty, side arrays plus axis"
    )]
    fn compute_trade_imbalance<'py>(
        &self,
        py: Python<'py>,
        ts_ms: &Bound<'py, PyAny>,
        prices: &Bound<'py, PyAny>,
        qtys: &Bound<'py, PyAny>,
        sides: &Bound<'py, PyAny>,
        bar_interval_ms: u32,
        segments: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ts = extract_1d_u32(ts_ms, "ts_ms")?;
        let px = extract_1d_f64(prices, "prices")?;
        let q = extract_1d_f64(qtys, "qtys")?;
        let s = extract_trade_sides(sides)?;
        let segs = extract_segments(segments)?;
        let out = self
            .inner
            .compute_trade_imbalance(&ts, &px, &q, &s, bar_interval_ms, &segs)
            .map_err(lab_err)?;
        trade_imbalance_to_py(py, out)
    }

    /// Run multi-day causal walk-forward cross-impact regression paired with pooled `r2_oos`.
    ///
    /// Each entry in `days` is a `(axis, features, targets)` 3-tuple where `features` has shape
    /// `(n_bars, n_assets, n_features)` and `targets` has shape `(n_bars, n_assets)`.
    #[pyo3(signature = (
        days,
        *,
        penalty = "ridge",
        alphas = None,
        n_alphas = 20,
        tol = 1e-6,
        max_iter = 1000,
        horizon_bars = 1,
        latency_bars = 0,
        val_frac = 0.25,
        train_days = 5,
        stability_lag_days = None,
        self_feature_count = 0,
        zero_benchmark_r2 = true,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Walk-forward cross-impact entrypoint mirrors CrossImpactConfig fields"
    )]
    fn run_cross_impact<'py>(
        &self,
        py: Python<'py>,
        days: &Bound<'py, PyAny>,
        penalty: &str,
        alphas: Option<Vec<f64>>,
        n_alphas: usize,
        tol: f64,
        max_iter: usize,
        horizon_bars: usize,
        latency_bars: usize,
        val_frac: f64,
        train_days: usize,
        stability_lag_days: Option<usize>,
        self_feature_count: usize,
        zero_benchmark_r2: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let pen = match penalty.trim().to_ascii_lowercase().as_str() {
            "ridge" => CrossImpactPenalty::Ridge {
                alphas: alphas.unwrap_or_else(|| vec![1e-1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0]),
            },
            "lasso" => CrossImpactPenalty::Lasso {
                alphas,
                n_alphas,
                tol,
                max_iter,
            },
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown penalty {other:?} (expected 'ridge' or 'lasso')"
                )));
            }
        };
        let cfg = CrossImpactConfig {
            penalty: pen,
            horizon_bars,
            latency_bars,
            val_frac,
            train_days,
            stability_lag_days,
            self_feature_count,
        };

        struct OwnedDay {
            axis: IntradayBarAxis,
            features: Vec<f64>,
            targets: Vec<f64>,
            n_assets: usize,
            n_features: usize,
        }
        let mut owned_days: Vec<OwnedDay> = Vec::new();
        for (idx, item) in days
            .try_iter()
            .map_err(|_| {
                PyTypeError::new_err("days must be a sequence of (axis, features, targets)")
            })?
            .enumerate()
        {
            let elem = item?;
            let tup = elem.cast::<PyTuple>().map_err(|_| {
                PyTypeError::new_err(format!(
                    "days[{idx}] must be a (IntradayBarAxis, features, targets) 3-tuple"
                ))
            })?;
            if tup.len() != 3 {
                return Err(PyValueError::new_err(format!(
                    "days[{idx}] must be a 3-tuple (axis, features, targets), got len {}",
                    tup.len()
                )));
            }
            let axis_ref = tup.get_item(0)?.extract::<PyRef<'_, PyIntradayBarAxis>>()?;
            let (f_bars, f_assets, f_feats, f_flat) =
                extract_3d_f64(&tup.get_item(1)?, "features")?;
            let (t_bars, t_assets, t_flat) = extract_2d_f64(&tup.get_item(2)?, "targets")?;
            if f_bars != axis_ref.inner.n_bars()
                || t_bars != axis_ref.inner.n_bars()
                || f_assets != t_assets
            {
                return Err(PyValueError::new_err(format!(
                    "days[{idx}] shape mismatch: axis={}, features=({f_bars},{f_assets},{f_feats}), targets=({t_bars},{t_assets})",
                    axis_ref.inner.n_bars()
                )));
            }
            owned_days.push(OwnedDay {
                axis: axis_ref.inner.clone(),
                features: f_flat,
                targets: t_flat,
                n_assets: f_assets,
                n_features: f_feats,
            });
        }

        let panels: Vec<CrossImpactDayPanel<'_>> = owned_days
            .iter()
            .map(|d| CrossImpactDayPanel {
                axis: &d.axis,
                features: &d.features,
                targets: &d.targets,
                n_assets: d.n_assets,
                n_features: d.n_features,
            })
            .collect();

        let report = self
            .inner
            .run_cross_impact(&panels, &cfg, zero_benchmark_r2)
            .map_err(lab_err)?;

        let py_fits = PyList::empty(py);
        for (fit, day) in report
            .walkforward
            .day_fits
            .into_iter()
            .zip(owned_days.iter().skip(train_days))
        {
            let n_a = day.n_assets;
            let n_f = day.n_features;
            let n_t = fit.n_test_bars;
            let fd = PyDict::new(py);
            fd.set_item(
                "predictions",
                Array2::from_shape_vec((n_t, n_a), fit.predictions)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                    .into_pyarray(py),
            )?;
            fd.set_item(
                "targets",
                Array2::from_shape_vec((n_t, n_a), fit.targets)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                    .into_pyarray(py),
            )?;
            fd.set_item(
                "coefficients",
                Array2::from_shape_vec((n_a, n_f), fit.coefficients)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                    .into_pyarray(py),
            )?;
            fd.set_item("intercepts", fit.intercepts.into_pyarray(py))?;
            fd.set_item("selected_alphas", fit.selected_alphas.into_pyarray(py))?;
            if fit.cross_matrix.len() == n_a * n_a {
                fd.set_item(
                    "cross_matrix",
                    Array2::from_shape_vec((n_a, n_a), fit.cross_matrix)
                        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                        .into_pyarray(py),
                )?;
            } else {
                fd.set_item("cross_matrix", fit.cross_matrix.into_pyarray(py))?;
            }
            fd.set_item("n_train_bars", fit.n_train_bars)?;
            fd.set_item("n_test_bars", fit.n_test_bars)?;
            py_fits.append(fd)?;
        }

        let out = PyDict::new(py);
        out.set_item("day_fits", py_fits)?;
        out.set_item(
            "lag_l_stability_corr",
            report.walkforward.lag_l_stability_corr,
        )?;
        out.set_item(
            "stability_pairs_used",
            report.walkforward.stability_pairs_used,
        )?;
        out.set_item("oos_r2", report.walkforward.oos_r2)?;
        out.set_item("pooled_r2_oos", report.pooled_r2_oos)?;
        out.set_item("n_oos_obs", report.n_oos_obs)?;
        Ok(out)
    }

    /// Run causal session-segmented intraday taker bar simulation (`simulate_taker`).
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
        reason = "Intraday taker simulator mirrors IntradayTakerConfig parameters"
    )]
    fn simulate_taker<'py>(
        &self,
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
        let res = self
            .inner
            .simulate_taker(&axis.inner, &s_flat, &r_flat, &p_flat, n_assets, &cfg)
            .map_err(lab_err)?;
        taker_result_to_py(py, res)
    }

    /// Run causal passive TWAP execution-skew simulation (`simulate_passive_skew`).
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
        reason = "Passive TWAP skew simulator mirrors PassiveExecSkewConfig parameters"
    )]
    fn simulate_passive_skew<'py>(
        &self,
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
        let res = self
            .inner
            .simulate_passive_skew(&axis.inner, &s_flat, &b_flat, &a_flat, n_assets, &cfg)
            .map_err(lab_err)?;
        passive_skew_result_to_py(py, res)
    }

    fn __repr__(&self) -> String {
        format!(
            "IntradayResearchLab(key_column={:?}, default_depth_eps={})",
            self.inner.key_column, self.inner.default_depth_eps
        )
    }
}

/// Inspect Parquet Footer RowGroup key statistics without touching any data pages.
///
/// Returns a list of dicts containing `row_group_idx`, `num_rows`, `compressed_bytes`,
/// `min_key`, `max_key`, and `is_exact_key` for every RowGroup in `path`.
#[pyfunction]
#[pyo3(signature = (path, key_column="symbol"))]
pub(crate) fn inspect_parquet_row_group_keys<'py>(
    py: Python<'py>,
    path: PathBuf,
    key_column: &str,
) -> PyResult<Bound<'py, PyList>> {
    let expanded = expand_tilde(path);
    let infos = data_inspect_rg_keys(&expanded, key_column)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let out = PyList::empty(py);
    for info in infos {
        let d = PyDict::new(py);
        d.set_item("row_group_idx", info.row_group_idx)?;
        d.set_item("num_rows", info.num_rows)?;
        d.set_item("compressed_bytes", info.compressed_bytes)?;
        d.set_item("min_key", info.min_key)?;
        d.set_item("max_key", info.max_key)?;
        d.set_item("is_exact_key", info.is_exact_key)?;
        out.append(d)?;
    }
    Ok(out)
}

/// Read only Parquet RowGroups matching `keys` via Footer pruning and export zero-copy
/// through the Arrow C Stream PyCapsule Interface (`"pyarrow"`, `"polars"`, or `"pandas"`).
#[pyfunction]
#[pyo3(signature = (path, key_column, keys, *, columns=None, as_format="pyarrow"))]
pub(crate) fn read_parquet_row_groups_by_keys<'py>(
    py: Python<'py>,
    path: PathBuf,
    key_column: &str,
    keys: Vec<String>,
    columns: Option<Vec<String>>,
    as_format: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let expanded = expand_tilde(path);
    let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
    let col_refs: Option<Vec<&str>> = columns
        .as_ref()
        .map(|v| v.iter().map(String::as_str).collect());
    let batches = data_read_rg_by_keys(&expanded, key_column, &key_refs, col_refs.as_deref())
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let schema = batches
        .first()
        .map(|b| b.schema())
        .unwrap_or_else(|| Arc::new(Schema::empty()));
    record_batches_to_format(py, schema, batches, as_format)
}
