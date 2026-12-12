//! Decoupled `OptResult` PyO3 class for multi-date or single-date optimization outputs.

use std::collections::BTreeMap;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use alfars_core::time::TradingDate;

use crate::conversions::{fmt_trading_day, parse_py_date_like, serde_to_py_dict};

/// Multi-date or single-date decoupled optimization result with NumPy/Polars/Pandas conversions,
/// daily diagnostics, summary statistics, and direct `lab.backtest(opt_res, ...)` interop.
#[pyclass(name = "OptResult", frozen)]
pub(crate) struct PyOptResult {
    pub(crate) inner: alfars_lab::modeling::research_opt::ResearchOptResult,
}

#[pymethods]
impl PyOptResult {
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let t = self.inner.dates.len();
        let n = self.inner.instruments.len();
        Ok(Array2::from_shape_vec((t, n), self.inner.values.clone())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py))
    }
    #[getter]
    fn dates(&self) -> Vec<u64> {
        self.inner
            .dates
            .iter()
            .copied()
            .map(TradingDate::days)
            .collect()
    }
    #[getter]
    fn date_strs(&self) -> Vec<String> {
        self.inner.dates.iter().map(fmt_trading_day).collect()
    }
    #[getter]
    fn instruments(&self) -> Vec<u64> {
        self.inner
            .instruments
            .iter()
            .map(|id| id.as_u64())
            .collect()
    }
    #[getter]
    fn symbols(&self) -> Vec<String> {
        self.inner.symbols.clone()
    }
    #[getter]
    fn lag_sessions(&self) -> u8 {
        self.inner.lag_sessions
    }
    #[getter]
    fn solver(&self) -> &str {
        &self.inner.solver
    }
    #[getter]
    fn mode(&self) -> &str {
        &self.inner.mode
    }
    #[getter]
    fn fingerprint(&self) -> &str {
        &self.inner.fingerprint
    }
    #[getter]
    fn diagnostics(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, &self.inner.diagnostics)
    }
    #[getter]
    fn summary(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, &self.inner.summary)
    }

    #[pyo3(signature = (*, non_zero_only=false))]
    fn to_polars(&self, py: Python<'_>, non_zero_only: bool) -> PyResult<Py<PyAny>> {
        let pl = py.import("polars")?;
        let dict = self.to_long_frame_dict(py, non_zero_only)?;
        let df = pl.call_method1("DataFrame", (dict,))?;
        Ok(df.into_any().unbind())
    }

    #[pyo3(signature = (*, non_zero_only=false))]
    fn to_pandas(&self, py: Python<'_>, non_zero_only: bool) -> PyResult<Py<PyAny>> {
        let pd = py.import("pandas")?;
        let dict = self.to_long_frame_dict(py, non_zero_only)?;
        let df = pd.call_method1("DataFrame", (dict,))?;
        Ok(df.into_any().unbind())
    }

    /// Return `{symbol: weight}` for `day` (defaults to the last date in this `OptResult`).
    #[pyo3(signature = (day=None, *, non_zero_only=true))]
    fn weights_at(
        &self,
        py: Python<'_>,
        day: Option<&Bound<'_, PyAny>>,
        non_zero_only: bool,
    ) -> PyResult<Py<PyAny>> {
        let row_idx = self.resolve_row_index(day, "day")?;
        let n_assets = self.inner.symbols.len();
        let off = row_idx * n_assets;
        let out = PyDict::new(py);
        for (a, sym) in self.inner.symbols.iter().enumerate() {
            let w = self.inner.values.get(off + a).copied().unwrap_or(0.0);
            if non_zero_only && w.abs() <= 1e-12 {
                continue;
            }
            out.set_item(sym, w)?;
        }
        Ok(out.into_any().unbind())
    }

    /// Return top-`n` holdings on `at` (defaults to last date) sorted by descending `abs(weight)`.
    #[pyo3(signature = (n=10, *, at=None, as_polars=true))]
    fn top_holdings(
        &self,
        py: Python<'_>,
        n: usize,
        at: Option<&Bound<'_, PyAny>>,
        as_polars: bool,
    ) -> PyResult<Py<PyAny>> {
        let row_idx = self.resolve_row_index(at, "at")?;
        let n_assets = self.inner.symbols.len();
        let off = row_idx * n_assets;
        let row_date = self
            .inner
            .dates
            .get(row_idx)
            .ok_or_else(|| PyRuntimeError::new_err("OptResult row_idx out of bounds"))?;
        let date_str = fmt_trading_day(row_date);
        let mut entries: Vec<(&str, f64)> = self
            .inner
            .symbols
            .iter()
            .enumerate()
            .filter_map(|(a, sym)| {
                let w = self.inner.values.get(off + a).copied().unwrap_or(0.0);
                (w.abs() > 1e-12).then_some((sym.as_str(), w))
            })
            .collect();
        entries.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(b.0)));
        entries.truncate(n);
        let col_dates: Vec<&str> = vec![date_str.as_str(); entries.len()];
        let col_syms: Vec<&str> = entries.iter().map(|(s, _)| *s).collect();
        let col_weights: Vec<f64> = entries.iter().map(|(_, w)| *w).collect();
        let dict = PyDict::new(py);
        dict.set_item("date", col_dates)?;
        dict.set_item("symbol", col_syms)?;
        dict.set_item("weight", col_weights)?;
        let lib = if as_polars {
            py.import("polars")?
        } else {
            py.import("pandas")?
        };
        Ok(lib.call_method1("DataFrame", (dict,))?.into_any().unbind())
    }

    /// Compute symbol-aligned rebalance trades from `prev_weights` (`Mapping[str, float]`, `pd.Series`, or `OptResult`).
    #[pyo3(signature = (prev_weights, *, at=None, min_delta=1e-6, as_polars=true))]
    fn trades_from(
        &self,
        py: Python<'_>,
        prev_weights: &Bound<'_, PyAny>,
        at: Option<&Bound<'_, PyAny>>,
        min_delta: f64,
        as_polars: bool,
    ) -> PyResult<Py<PyAny>> {
        let row_idx = self.resolve_row_index(at, "at")?;
        let target_date = *self
            .inner
            .dates
            .get(row_idx)
            .ok_or_else(|| PyRuntimeError::new_err("OptResult row_idx out of bounds"))?;

        let prev_map: BTreeMap<String, f64> =
            if let Ok(prev_opt) = prev_weights.extract::<PyRef<'_, PyOptResult>>() {
                prev_opt
                    .inner
                    .prev_weights_map_at(target_date)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?
            } else if let Ok(dict) = prev_weights.cast::<PyDict>() {
                let mut map = BTreeMap::new();
                for (k, v) in dict.iter() {
                    let ks: String = k.extract()?;
                    let val: f64 = v.extract()?;
                    if !val.is_finite() {
                        return Err(PyValueError::new_err(format!(
                            "prev_weights[{ks:?}] must be finite (got {val})"
                        )));
                    }
                    map.insert(ks, val);
                }
                map
            } else if prev_weights.hasattr("items")? {
                let mut map = BTreeMap::new();
                let items = prev_weights.call_method0("items")?;
                for pair_res in items.try_iter()? {
                    let pair = pair_res?;
                    let (ks, val): (String, f64) = pair.extract()?;
                    if !val.is_finite() {
                        return Err(PyValueError::new_err(format!(
                            "prev_weights[{ks:?}] must be finite (got {val})"
                        )));
                    }
                    map.insert(ks, val);
                }
                map
            } else {
                return Err(PyTypeError::new_err(
                    "prev_weights must be a Mapping[str, float], pandas.Series, or OptResult",
                ));
            };

        let (resolved_date, rows): (TradingDate, Vec<alfars_lab::OptTradeRow>) = self
            .inner
            .trades_from_map(row_idx, &prev_map, min_delta)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let date_str = fmt_trading_day(&resolved_date);

        let col_dates: Vec<&str> = vec![date_str.as_str(); rows.len()];
        let col_syms: Vec<&str> = rows.iter().map(|r| r.symbol.as_str()).collect();
        let col_prev: Vec<f64> = rows.iter().map(|r| r.prev_weight).collect();
        let col_target: Vec<f64> = rows.iter().map(|r| r.target_weight).collect();
        let col_delta: Vec<f64> = rows.iter().map(|r| r.delta_weight).collect();
        let col_side: Vec<&str> = rows.iter().map(|r| r.side).collect();
        let col_to: Vec<f64> = rows.iter().map(|r| r.turnover_1way).collect();

        let dict = PyDict::new(py);
        dict.set_item("date", col_dates)?;
        dict.set_item("symbol", col_syms)?;
        dict.set_item("prev_weight", col_prev)?;
        dict.set_item("target_weight", col_target)?;
        dict.set_item("delta_weight", col_delta)?;
        dict.set_item("side", col_side)?;
        dict.set_item("turnover_1way", col_to)?;
        let lib = if as_polars {
            py.import("polars")?
        } else {
            py.import("pandas")?
        };
        Ok(lib.call_method1("DataFrame", (dict,))?.into_any().unbind())
    }

    /// Return a 2D NumPy execution-weight matrix guaranteed to have exact-zero row 0
    /// (1-session execution lag) for direct `lab.backtest(weights, ...)` interop (AF-045).
    ///
    /// - `shift=None` (default): if row 0 is already all zero (standard full-panel
    ///   `lag_sessions == 1` output), returns a copy without double-shifting; otherwise
    ///   shifts rows down by 1 session with exact-zero row 0.
    /// - `shift=True`: always shifts rows down by 1 session with exact-zero row 0.
    /// - `shift=False`: returns a copy with row 0 zeroed without shifting.
    #[pyo3(signature = (*, shift=None))]
    fn to_execution_weights<'py>(
        &self,
        py: Python<'py>,
        shift: Option<bool>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let t = self.inner.dates.len();
        let n = self.inner.instruments.len();
        let out = self.inner.to_execution_weights(shift);
        Ok(Array2::from_shape_vec((t, n), out)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!(
            "OptResult(solver={:?}, mode={:?}, shape=({}, {}), avg_holdings={:.1})",
            self.inner.solver,
            self.inner.mode,
            self.inner.dates.len(),
            self.inner.symbols.len(),
            self.inner.summary.avg_holdings,
        )
    }
}

impl PyOptResult {
    fn to_long_frame_dict<'py>(
        &self,
        py: Python<'py>,
        non_zero_only: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let n_dates = self.inner.dates.len();
        let n_assets = self.inner.symbols.len();
        let date_strs = self.date_strs();
        let cap = if non_zero_only {
            n_dates * 32
        } else {
            n_dates * n_assets
        };
        let mut col_dates = Vec::with_capacity(cap);
        let mut col_codes = Vec::with_capacity(cap);
        let mut col_weights = Vec::with_capacity(cap);
        for (t, d_str) in date_strs.iter().enumerate() {
            let off = t * n_assets;
            for (a, sym) in self.inner.symbols.iter().enumerate() {
                let w = self.inner.values.get(off + a).copied().unwrap_or(0.0);
                if non_zero_only && w.abs() <= 1e-12 {
                    continue;
                }
                col_dates.push(d_str.as_str());
                col_codes.push(sym.as_str());
                col_weights.push(w);
            }
        }
        let dict = PyDict::new(py);
        dict.set_item("trade_date", col_dates)?;
        dict.set_item("ts_code", col_codes)?;
        dict.set_item("weight", col_weights)?;
        Ok(dict)
    }

    fn resolve_row_index(&self, day: Option<&Bound<'_, PyAny>>, arg: &str) -> PyResult<usize> {
        if self.inner.dates.is_empty() {
            return Err(PyValueError::new_err("OptResult has no dates"));
        }
        match day {
            None => Ok(self.inner.dates.len() - 1),
            Some(obj) => {
                let d = parse_py_date_like(obj, arg)?;
                let target_td = TradingDate::from(d);
                self.inner
                    .dates
                    .iter()
                    .position(|&td| td == target_td)
                    .ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "{arg} {} not found in OptResult dates",
                            alfars_lab::execution::t2_weights::format_ymd(d)
                        ))
                    })
            }
        }
    }
}
