//! Type-isolated close-of-day live prediction container (`LivePrediction`,
//! `lag_sessions = 0`, `for_execution_session = "next_open"`).

use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Type-isolated close-of-day live prediction (`lag_sessions = 0`, `for_execution_session = "next_open"`).
///
/// Structurally incompatible with `lab.backtest(...)`, `lab.backtest_quantiles(...)`,
/// and historical `lab.opt.optimize(...)`, all of which raise `LookaheadError`.
/// Exposes `signal`, optional `target_weights`, `solver_status`, `is_rebalance_day`,
/// `ref_prices`, `universe_flags`, `max_weight_caps`, `factor_values`, and `model_scores`.
#[pyclass(name = "LivePrediction", frozen)]
pub(crate) struct PyLivePrediction {
    pub(crate) inner: alfars_lab::pipeline::live_predict::LivePredictionResult,
}

#[pymethods]
impl PyLivePrediction {
    #[getter]
    fn as_of_date(&self) -> &str {
        &self.inner.as_of_date
    }

    #[getter]
    fn for_execution_session(&self) -> &str {
        &self.inner.for_execution_session
    }

    #[getter]
    fn lag_sessions(&self) -> u8 {
        self.inner.lag_sessions
    }

    #[getter]
    fn symbols(&self) -> Vec<String> {
        self.inner.symbols.clone()
    }

    #[getter]
    fn instruments(&self) -> Vec<u64> {
        self.inner.instruments.clone()
    }

    #[getter]
    fn signal<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.signal)
    }

    #[getter]
    fn target_weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .target_weights
            .as_ref()
            .map(|w| PyArray1::from_slice(py, w))
    }

    #[getter]
    fn solver_status(&self) -> Option<&str> {
        self.inner.solver_status.as_deref()
    }

    #[getter]
    fn is_rebalance_day(&self) -> Option<bool> {
        self.inner.is_rebalance_day
    }

    #[getter]
    fn ref_prices<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .ref_prices
            .as_ref()
            .map(|p| PyArray1::from_slice(py, p))
    }

    #[getter]
    fn universe_flags<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.inner.universe_flags {
            d.set_item(k, PyArray1::from_slice(py, v))?;
        }
        Ok(d)
    }

    #[getter]
    fn max_weight_caps<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .max_weight_caps
            .as_ref()
            .map(|c| PyArray1::from_slice(py, c))
    }

    #[getter]
    fn factor_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.inner.factor_values {
            d.set_item(k, PyArray1::from_slice(py, v))?;
        }
        Ok(d)
    }

    #[getter]
    fn model_scores<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.inner.model_scores {
            d.set_item(k, PyArray1::from_slice(py, v))?;
        }
        Ok(d)
    }

    fn to_polars(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let pl = py.import("polars")?;
        let d = PyDict::new(py);
        d.set_item("symbol", self.inner.symbols.clone())?;
        d.set_item("signal", self.inner.signal.clone())?;
        if let Some(ref w) = self.inner.target_weights {
            d.set_item("target_weight", w.clone())?;
        }
        if let Some(ref p) = self.inner.ref_prices {
            d.set_item("ref_price", p.clone())?;
        }
        if let Some(ref c) = self.inner.max_weight_caps {
            d.set_item("max_weight_cap", c.clone())?;
        }
        Ok(pl.call_method1("DataFrame", (d,))?.into_any().unbind())
    }

    fn to_pandas(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let pd = py.import("pandas")?;
        let d = PyDict::new(py);
        d.set_item("symbol", self.inner.symbols.clone())?;
        d.set_item("signal", self.inner.signal.clone())?;
        if let Some(ref w) = self.inner.target_weights {
            d.set_item("target_weight", w.clone())?;
        }
        if let Some(ref p) = self.inner.ref_prices {
            d.set_item("ref_price", p.clone())?;
        }
        if let Some(ref c) = self.inner.max_weight_caps {
            d.set_item("max_weight_cap", c.clone())?;
        }
        Ok(pd.call_method1("DataFrame", (d,))?.into_any().unbind())
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("as_of_date", self.inner.as_of_date.as_str())?;
        d.set_item(
            "for_execution_session",
            self.inner.for_execution_session.as_str(),
        )?;
        d.set_item("lag_sessions", self.inner.lag_sessions)?;
        d.set_item("symbols", self.inner.symbols.clone())?;
        d.set_item("signal", self.inner.signal.clone())?;
        d.set_item("target_weights", self.inner.target_weights.clone())?;
        d.set_item("solver_status", self.inner.solver_status.as_deref())?;
        d.set_item("is_rebalance_day", self.inner.is_rebalance_day)?;
        d.set_item("ref_prices", self.inner.ref_prices.clone())?;
        let uf = PyDict::new(py);
        for (k, v) in &self.inner.universe_flags {
            uf.set_item(k, v.clone())?;
        }
        d.set_item("universe_flags", uf)?;
        d.set_item("max_weight_caps", self.inner.max_weight_caps.clone())?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        let n_fin = self.inner.signal.iter().filter(|v| v.is_finite()).count();
        let has_weights = if self.inner.target_weights.is_some() {
            "True"
        } else {
            "False"
        };
        let solver_status = match self.inner.solver_status.as_deref() {
            Some(v) => format!("{v:?}"),
            None => "None".to_string(),
        };
        let is_rebalance = match self.inner.is_rebalance_day {
            Some(true) => "True",
            Some(false) => "False",
            None => "None",
        };
        format!(
            "LivePrediction(as_of_date={:?}, for_execution_session={:?}, lag_sessions={}, symbols={}, finite_signals={}, has_weights={}, solver_status={}, is_rebalance_day={})",
            self.inner.as_of_date,
            self.inner.for_execution_session,
            self.inner.lag_sessions,
            self.inner.symbols.len(),
            n_fin,
            has_weights,
            solver_status,
            is_rebalance,
        )
    }
}
