//! Chronological pseudo-production replay (`PseudoProdResult`) and
//! Matrix-vs-Pseudo-Prod parity auditor backing `AlfarsLab.run_pseudo_prod(...)`
//! and `AlfarsLab.audit_parity(...)`.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use arrow::record_batch::RecordBatch;
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use serde_json::Value;

use alfars_lab::pipeline::runner::{
    ExternalFactorPanel, ParityAuditOptions, ParityAuditOutcome, PipelineBookConfig,
    PipelineRunner, PseudoProdCacheContext, PseudoProdOutcome, PseudoProdParityReport,
    PseudoProdRequest, RawMatrix, RoutingTableInput, parse_lot_rounding,
};
use alfars_lab::pipeline::{PipelineSpec, canonical_sha256_prefix16};
use alfars_strat::LiveRefitMode;

use super::helpers::{
    expr_to_pipeline_spec, extract_matrix_with_axes, is_mapping, mapping_entries,
    opt_window_to_naive_pair, pipeline_lab_err, py_mapping_get, py_type_name, universe_dto_to_py,
};
use super::results::PyPipelineRun;
use super::spec::{
    PyPipeline, book_spec_to_config, external_factor_panels, resolve_pipeline_book_config,
};
use crate::LookaheadError;
use crate::arrow_bridge::{record_batch_to_pandas, record_batch_to_polars};
use crate::conversions::lab_err;
use crate::dataspec::{PyTableSource, extract_source_ref};
use crate::lab::{DetachedLabError, PyLab, checked_lab, checked_lab_detached};
use crate::opt_spec::PyOptResult;
use crate::reports::PyExecutionSpec;

/// Chronological day-by-day pseudo-production replay result returned by
/// `lab.run_pseudo_prod(...)` (`AF-102`, `AF-108`).
///
/// Tracks per-session NAV, daily returns, cash, cash ratio, 1-way turnover, realized and
/// target weights, unlagged signals, solver statuses, summary KPIs (including intraday
/// fill-rate, unfilled-ratio, spread-cost, market-impact, and total-slippage bps
/// attribution when `matching` is `"snapshot"` or `"lob"`), and
/// `compare_matrix(...)` Matrix-vs-Pseudo-Prod parity diagnostics.
#[pyclass(name = "PseudoProdResult", frozen)]
#[derive(Debug, Clone)]
pub(crate) struct PyPseudoProdResult {
    pub(crate) inner: PseudoProdOutcome,
}

impl PyPseudoProdResult {
    fn build_record_batch(&self) -> PyResult<RecordBatch> {
        self.inner.build_record_batch().map_err(|e| {
            PyRuntimeError::new_err(format!("PseudoProdResult Arrow build failed: {e}"))
        })
    }
}

#[pymethods]
impl PyPseudoProdResult {
    #[getter]
    fn dates(&self) -> Vec<String> {
        self.inner.dates.clone()
    }

    #[getter]
    fn symbols(&self) -> Vec<String> {
        self.inner.symbols.clone()
    }

    #[getter]
    fn matching(&self) -> &str {
        &self.inner.matching
    }

    #[getter]
    fn initial_cash(&self) -> f64 {
        self.inner.initial_cash
    }

    #[getter]
    fn nav<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.nav)
    }

    #[getter]
    fn daily_returns<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.daily_returns)
    }

    #[getter]
    fn cash<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.cash)
    }

    #[getter]
    fn cash_ratio<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.cash_ratio)
    }

    #[getter]
    fn turnover_1way<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.turnover_1way)
    }

    #[getter]
    fn realized_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = Array2::from_shape_vec(
            (self.inner.dates.len(), self.inner.symbols.len()),
            self.inner.realized_weights.clone(),
        )
        .map_err(|e| PyRuntimeError::new_err(format!("realized_weights shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn target_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = Array2::from_shape_vec(
            (self.inner.dates.len(), self.inner.symbols.len()),
            self.inner.target_weights.clone(),
        )
        .map_err(|e| PyRuntimeError::new_err(format!("target_weights shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn signals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = Array2::from_shape_vec(
            (self.inner.dates.len(), self.inner.symbols.len()),
            self.inner.signals.clone(),
        )
        .map_err(|e| PyRuntimeError::new_err(format!("signals shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn solver_statuses(&self) -> Vec<String> {
        self.inner.solver_statuses.clone()
    }

    #[getter]
    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let sd = &self.inner.summary_data;
        d.set_item("total_return", sd.total_return)?;
        d.set_item("ann_return", sd.ann_return)?;
        d.set_item("ann_vol", sd.ann_vol)?;
        d.set_item("sharpe", sd.sharpe)?;
        d.set_item("max_drawdown", sd.max_drawdown)?;
        d.set_item("avg_daily_turnover_1way", sd.avg_daily_turnover_1way)?;
        d.set_item("final_nav", sd.final_nav)?;
        d.set_item("avg_cash_ratio", sd.avg_cash_ratio)?;
        d.set_item("n_days", sd.n_days)?;
        d.set_item("matching", self.inner.matching.as_str())?;
        if let Some(ref attr) = sd.intraday_attribution {
            d.set_item("fill_rate", attr.fill_rate)?;
            d.set_item("unfilled_ratio", attr.unfilled_ratio)?;
            d.set_item("spread_cost_bps", attr.spread_cost_bps)?;
            d.set_item("market_impact_bps", attr.market_impact_bps)?;
            d.set_item("total_slippage_bps", attr.total_slippage_bps)?;
            d.set_item("total_orders", attr.total_orders)?;
            d.set_item("filled_orders", attr.filled_orders)?;
            d.set_item("partial_fill_orders", attr.partial_fill_orders)?;
            d.set_item("unfilled_orders", attr.unfilled_orders)?;
            d.set_item("matched_sessions", attr.matched_sessions)?;
        }
        Ok(d)
    }

    /// Convert per-day trajectory (`trade_date`, `nav`, `daily_return`, `return`, `cash`,
    /// `cash_ratio`, `turnover_1way`, `turnover_2way`, `solver_status`) to a Polars DataFrame
    /// (`AF-157`).
    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let batch = self.build_record_batch()?;
        record_batch_to_polars(py, batch)
    }

    /// Convert per-day trajectory (`trade_date`, `nav`, `daily_return`, `return`, `cash`,
    /// `cash_ratio`, `turnover_1way`, `turnover_2way`, `solver_status`) to a Pandas DataFrame
    /// (`AF-157`).
    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let batch = self.build_record_batch()?;
        record_batch_to_pandas(py, batch)
    }

    /// Compare this chronological pseudo-production replay against a Matrix `PipelineRun`
    /// and return signal, weight, solver-status, and NAV parity diagnostics (`AF-102`).
    #[pyo3(signature = (matrix_run, *, signal_tol=1e-6, weight_tol=1e-3, tracking_error_tol=0.05))]
    fn compare_matrix(
        &self,
        py: Python<'_>,
        matrix_run: &Bound<'_, PyAny>,
        signal_tol: f64,
        weight_tol: f64,
        tracking_error_tol: f64,
    ) -> PyResult<Py<PyAny>> {
        type OptPyAny<'py> = Option<Bound<'py, PyAny>>;
        let (sig_obj_opt, opt_obj_opt, bt_obj_opt): (OptPyAny<'_>, OptPyAny<'_>, OptPyAny<'_>) =
            if let Ok(run) = matrix_run.extract::<PyRef<'_, PyPipelineRun>>() {
                let sig = run.signal.bind(py).clone();
                let opt = (!run.opt.is_none(py)).then(|| run.opt.bind(py).clone());
                let bt = (!run.backtest.is_none(py)).then(|| run.backtest.bind(py).clone());
                (Some(sig), opt, bt)
            } else if is_mapping(matrix_run) {
                (
                    py_mapping_get(matrix_run, "signal")?,
                    py_mapping_get(matrix_run, "opt")?,
                    py_mapping_get(matrix_run, "backtest")?,
                )
            } else {
                let sig = matrix_run.getattr("signal").ok().filter(|v| !v.is_none());
                let opt = matrix_run.getattr("opt").ok().filter(|v| !v.is_none());
                let bt = matrix_run.getattr("backtest").ok().filter(|v| !v.is_none());
                (sig, opt, bt)
            };

        let mat_sig: Option<RawMatrix> = match &sig_obj_opt {
            Some(s) if !s.is_none() => Some(extract_matrix_with_axes(py, s)?),
            _ => None,
        };

        let mut mat_opt: Option<RawMatrix> = None;
        let mut mat_status_by_date: HashMap<String, String> = HashMap::new();
        if let Some(ref o) = opt_obj_opt
            && !o.is_none()
        {
            mat_opt = Some(extract_matrix_with_axes(py, o)?);
            if let Ok(py_opt) = o.extract::<PyRef<'_, PyOptResult>>() {
                for (d, st) in py_opt
                    .inner
                    .diagnostics
                    .dates
                    .iter()
                    .zip(py_opt.inner.diagnostics.solver_status.iter())
                {
                    mat_status_by_date.insert(d.clone(), st.clone());
                }
            } else if let Ok(diag) = o.getattr("diagnostics")
                && let (Some(ds), Some(sts)) = (
                    py_mapping_get(&diag, "dates")?,
                    py_mapping_get(&diag, "solver_status")?,
                )
            {
                let d_vec: Vec<String> = ds
                    .try_iter()?
                    .map(|x| x.and_then(|v| v.str().map(|s| s.to_string())))
                    .collect::<PyResult<Vec<_>>>()?;
                let s_vec: Vec<String> = sts
                    .try_iter()?
                    .map(|x| x.and_then(|v| v.str().map(|s| s.to_string())))
                    .collect::<PyResult<Vec<_>>>()?;
                for (d, st) in d_vec.into_iter().zip(s_vec) {
                    mat_status_by_date.insert(d, st);
                }
            }
        }

        let mut mat_ret_by_date: HashMap<String, f64> = HashMap::new();
        if let Some(ref bt) = bt_obj_opt
            && !bt.is_none()
            && let (Some(ds), Some(rs)) =
                (py_mapping_get(bt, "dates")?, py_mapping_get(bt, "returns")?)
        {
            let d_vec: Vec<String> = ds
                .try_iter()?
                .map(|x| x.and_then(|v| v.str().map(|s| s.to_string())))
                .collect::<PyResult<Vec<_>>>()?;
            let r_vec: Vec<f64> = rs
                .try_iter()?
                .map(|x| x.and_then(|v| v.extract::<f64>()))
                .collect::<PyResult<Vec<_>>>()?;
            for (d, r) in d_vec.into_iter().zip(r_vec) {
                mat_ret_by_date.insert(d, r);
            }
        }

        let report = self
            .inner
            .compare_matrix_raw(
                mat_sig.as_ref(),
                mat_opt.as_ref(),
                &mat_status_by_date,
                &mat_ret_by_date,
                signal_tol,
                weight_tol,
                tracking_error_tol,
            )
            .map_err(lab_err)?;

        parity_report_to_py_dict(py, &report)
    }

    fn __repr__(&self) -> String {
        let sd = &self.inner.summary_data;
        format!(
            "PseudoProdResult(matching={:?}, n_days={}, symbols={}, final_nav={:.2}, total_return={:+.4}, sharpe={:.3}, avg_cash_ratio={:.4})",
            self.inner.matching,
            sd.n_days,
            self.inner.symbols.len(),
            sd.final_nav,
            sd.total_return,
            sd.sharpe,
            sd.avg_cash_ratio,
        )
    }
}

fn map_intraday_err(err: alfars_lab::LabError) -> PyErr {
    match err {
        alfars_lab::LabError::Lookahead { detail } => LookaheadError::new_err(detail),
        alfars_lab::LabError::Internal(detail) => PyValueError::new_err(detail),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn extract_single_intraday_table_source<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    ctx: &str,
) -> PyResult<alfars_data::panel::dataspec::TableSource> {
    if obj.is_none() {
        return Err(PyValueError::new_err(format!(
            "{ctx}: matching_source cannot be None"
        )));
    }
    if let Ok(ts) = obj.extract::<PyRef<'_, PyTableSource>>() {
        return Ok(ts.inner.clone());
    }
    let (src_ref, _) = extract_source_ref(py, obj).map_err(|err| {
        if err.is_instance_of::<PyTypeError>(py) {
            PyValueError::new_err(format!(
                "{ctx}: unsupported matching_source type {} (expected TableSource, path, or DataFrame): {err}",
                py_type_name(obj)
            ))
        } else {
            err
        }
    })?;
    Ok(alfars_data::panel::dataspec::TableSource::new(src_ref))
}

fn extract_intraday_matching_sources<'py>(
    py: Python<'py>,
    mode: alfars_executor::IntradayMatchMode,
    matching_source: Option<&Bound<'py, PyAny>>,
) -> PyResult<(
    alfars_data::panel::dataspec::TableSource,
    Option<alfars_data::panel::dataspec::TableSource>,
)> {
    let Some(ms) = matching_source.filter(|m| !m.is_none()) else {
        return Err(PyValueError::new_err(
            "matching='snapshot'/'lob' requires a matching_source TableSource with L1/L2 depth or MBO order columns",
        ));
    };

    match mode {
        alfars_executor::IntradayMatchMode::Snapshot => {
            if is_mapping(ms) {
                return Err(PyValueError::new_err(
                    "matching='snapshot' expects a single TableSource, path, or DataFrame (not a mapping)",
                ));
            }
            let primary = extract_single_intraday_table_source(py, ms, "matching_source")?;
            Ok((primary, None))
        }
        alfars_executor::IntradayMatchMode::Lob => {
            if is_mapping(ms) {
                let entries = mapping_entries(ms, "matching_source")?;
                let mut orders_obj: Option<Bound<'py, PyAny>> = None;
                let mut trades_obj: Option<Bound<'py, PyAny>> = None;
                for (k, v) in entries {
                    match k.as_str() {
                        "orders" | "order" => {
                            if orders_obj.is_some() {
                                return Err(PyValueError::new_err(
                                    "matching='lob' dict matching_source specifies both 'orders' and 'order'",
                                ));
                            }
                            orders_obj = Some(v);
                        }
                        "trades" | "trade" => {
                            if trades_obj.is_some() {
                                return Err(PyValueError::new_err(
                                    "matching='lob' dict matching_source specifies both 'trades' and 'trade'",
                                ));
                            }
                            trades_obj = Some(v);
                        }
                        other => {
                            return Err(PyValueError::new_err(format!(
                                "matching='lob' dict matching_source contains unsupported key {other:?} (expected 'orders' and optional 'trades')"
                            )));
                        }
                    }
                }
                let orders_val = orders_obj.filter(|v| !v.is_none()).ok_or_else(|| {
                    PyValueError::new_err(
                        "matching='lob' dict matching_source requires a non-None 'orders' entry",
                    )
                })?;
                let primary = extract_single_intraday_table_source(
                    py,
                    &orders_val,
                    "matching_source['orders']",
                )?;
                let trades = match trades_obj.filter(|v| !v.is_none()) {
                    Some(t_val) => Some(extract_single_intraday_table_source(
                        py,
                        &t_val,
                        "matching_source['trades']",
                    )?),
                    None => None,
                };
                return Ok((primary, trades));
            }
            if ms.is_instance_of::<PyTuple>() || ms.is_instance_of::<PyList>() {
                let items: Vec<Bound<'py, PyAny>> = ms.try_iter()?.collect::<PyResult<Vec<_>>>()?;
                if items.len() != 2 {
                    return Err(PyValueError::new_err(format!(
                        "matching='lob' tuple/list matching_source must have length 2: (orders_source, trades_source) (got length {})",
                        items.len()
                    )));
                }
                let orders_val = items.first().ok_or_else(|| {
                    PyValueError::new_err("matching='lob' tuple/list missing orders_source")
                })?;
                let trades_val = items.get(1).ok_or_else(|| {
                    PyValueError::new_err("matching='lob' tuple/list missing trades_source")
                })?;
                let primary = extract_single_intraday_table_source(
                    py,
                    orders_val,
                    "matching_source[0] (orders)",
                )?;
                let trades = if trades_val.is_none() {
                    None
                } else {
                    Some(extract_single_intraday_table_source(
                        py,
                        trades_val,
                        "matching_source[1] (trades)",
                    )?)
                };
                return Ok((primary, trades));
            }
            let primary = extract_single_intraday_table_source(py, ms, "matching_source")?;
            Ok((primary, None))
        }
    }
}

/// Typed internal argument bundle for `run_pseudo_prod_for_lab`.
pub(crate) struct PseudoProdArgs<'py, 'a> {
    pub(crate) pipeline: &'a Bound<'py, PyAny>,
    pub(crate) fit_window: Option<&'a Bound<'py, PyAny>>,
    pub(crate) window: Option<&'a Bound<'py, PyAny>>,
    pub(crate) initial_cash: f64,
    pub(crate) matching: &'a str,
    pub(crate) matching_source: Option<&'a Bound<'py, PyAny>>,
    pub(crate) lot_rounding: Option<&'a str>,
    pub(crate) sell_before_buy: bool,
    pub(crate) refit_mode: &'a str,
    pub(crate) execution: Option<&'a Bound<'py, PyAny>>,
    pub(crate) matching_symbol_field: Option<&'a str>,
}

/// Chronological day-by-day pseudo-production replay engine (`AF-102`, `AF-108`, `AF-120`..`AF-134`, `AF-157`).
///
/// Thin PyO3 shell extracting Python arguments and delegating the full hoisted chronological
/// replay, settlement, routing, intraday matching, and target-weight caching engine to pure-Rust
/// `PipelineRunner::run_pseudo_prod`.
pub(crate) fn run_pseudo_prod_for_lab<'py>(
    py: Python<'py>,
    lab: &Bound<'py, PyAny>,
    args: PseudoProdArgs<'py, '_>,
) -> PyResult<PyPseudoProdResult> {
    let PseudoProdArgs {
        pipeline,
        fit_window,
        window,
        initial_cash,
        matching,
        matching_source,
        lot_rounding,
        sell_before_buy,
        refit_mode,
        execution,
        matching_symbol_field,
    } = args;

    let intraday_mode: Option<alfars_executor::IntradayMatchMode> = match matching {
        "bar" => None,
        "snapshot" => Some(alfars_executor::IntradayMatchMode::Snapshot),
        "lob" => Some(alfars_executor::IntradayMatchMode::Lob),
        _ => {
            return Err(PyValueError::new_err(
                "matching must be 'bar', 'snapshot', or 'lob'",
            ));
        }
    };
    let intraday_sources = if let Some(mode) = intraday_mode {
        Some(extract_intraday_matching_sources(
            py,
            mode,
            matching_source,
        )?)
    } else {
        None
    };

    let parsed_refit_mode = LiveRefitMode::parse(refit_mode)
        .map_err(alfars_lab::LabError::Strat)
        .map_err(lab_err)?;

    let (spec, ext_factors, pipe_opt, signal_opt_fp): (
        PipelineSpec,
        BTreeMap<String, ExternalFactorPanel>,
        Option<PipelineBookConfig>,
        Option<String>,
    ) = if let Ok(p) = pipeline.extract::<PyRef<'_, PyPipeline>>() {
        (
            p.spec.clone(),
            external_factor_panels(&p.external_factors),
            p.optimizer.as_ref().map(book_spec_to_config),
            p.signal_opt_fingerprint(py).ok(),
        )
    } else if let Ok(expr) = pipeline.extract::<String>() {
        let fp = format!("expr:{expr}");
        (expr_to_pipeline_spec(expr), BTreeMap::new(), None, Some(fp))
    } else {
        return Err(PyTypeError::new_err(format!(
            "run_pseudo_prod expects a Pipeline or factor Expr str (got {})",
            py_type_name(pipeline)
        )));
    };

    if !spec.universes.is_empty() {
        let mut univ_args = Vec::with_capacity(spec.universes.len());
        for dto in &spec.universes {
            univ_args.push(universe_dto_to_py(py, dto)?);
        }
        let args_tuple = PyTuple::new(py, univ_args)?;
        lab.getattr("universe")?
            .getattr("register")?
            .call(args_tuple, None)?;
    }

    let exec_override: Option<alfars_lab::execution::reports::ExecutionSpec> = if let Some(e_obj) =
        execution
        && !e_obj.is_none()
    {
        let e = e_obj.extract::<PyRef<'_, PyExecutionSpec>>().map_err(|_| {
            PyTypeError::new_err(format!(
                "execution must be an ExecutionSpec or None (got {})",
                py_type_name(e_obj)
            ))
        })?;
        Some(e.inner.clone())
    } else {
        None
    };

    let fit_window_nd = opt_window_to_naive_pair(fit_window, "fit_window")?;
    let window_nd = opt_window_to_naive_pair(window, "window")?;

    let py_lab = lab.extract::<PyRef<'_, PyLab>>()?;
    let lab_instance_id = py_lab.instance_id;
    let inner_arc = Arc::clone(&py_lab.inner);
    let in_memory_state = py_lab.clone_in_memory_state();
    let (sess_data_range, sess_default_mask, sess_default_execution, univ_digest) = {
        let sess = py_lab
            .session
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?;
        let dm = sess
            .default_mask
            .as_ref()
            .and_then(|m| m.bind(py).extract::<String>().ok())
            .filter(|s| !s.is_empty());
        let mut u_parts: Vec<Value> = Vec::new();
        for (k, u) in &sess.universe_specs {
            u_parts.push(serde_json::json!([k, u.expr, u.parent]));
        }
        for (k, f) in &sess.field_universes {
            u_parts.push(serde_json::json!(["field", k, f]));
        }
        let digest = canonical_sha256_prefix16(&Value::Array(u_parts));
        (sess.data_range, dm, sess.default_execution.clone(), digest)
    };
    drop(py_lab);

    let eff_exec_override = exec_override.or_else(|| {
        if spec.execution.is_none() {
            sess_default_execution
        } else {
            None
        }
    });

    let mem_table_gen = in_memory_state.as_ref().map_or(0, |s| s.table_generation);
    let routing_table = in_memory_state.as_ref().map(|s| RoutingTableInput {
        table: Arc::clone(&s.table),
        env_opts: s.env_opts.clone(),
        physical_date_col: s.physical_date_col.clone(),
        physical_symbol_col: s.physical_symbol_col.clone(),
    });

    let req = PseudoProdRequest {
        fit_window: fit_window_nd,
        window: window_nd,
        initial_cash,
        matching: matching.to_string(),
        intraday_sources,
        lot_rounding: lot_rounding.map(ToString::to_string),
        sell_before_buy,
        refit_mode: parsed_refit_mode,
        execution: eff_exec_override,
        matching_symbol_field: matching_symbol_field.map(ToString::to_string),
        optimizer: pipe_opt,
        external_factors: ext_factors,
        default_mask: sess_default_mask.clone(),
        max_threads: None,
        cache_context: Some(PseudoProdCacheContext {
            lab_instance_id,
            mem_table_gen,
            data_range: sess_data_range,
            default_mask: sess_default_mask,
            univ_digest,
            signal_opt_fp,
        }),
        routing_table,
    };

    let is_intraday = intraday_mode.is_some();
    let outcome = py
        .detach(move || {
            let mut guard = checked_lab_detached(&inner_arc)?;
            PipelineRunner::run_pseudo_prod(&mut guard, &spec, &req).map_err(DetachedLabError::Lab)
        })
        .map_err(|err| {
            err.into_py_err(|lab_error| {
                if is_intraday && matches!(lab_error, alfars_lab::LabError::Internal(_)) {
                    map_intraday_err(lab_error)
                } else {
                    pipeline_lab_err(lab_error)
                }
            })
        })?;

    Ok(PyPseudoProdResult { inner: outcome })
}

fn parity_report_to_py_dict(
    py: Python<'_>,
    report: &PseudoProdParityReport,
) -> PyResult<Py<PyAny>> {
    let per_day = PyList::empty(py);
    for row in &report.per_day {
        let row_d = PyDict::new(py);
        row_d.set_item("trade_date", row.trade_date.as_str())?;
        row_d.set_item("signal_max_abs_diff", row.signal_max_abs_diff)?;
        row_d.set_item("weight_max_abs_diff", row.weight_max_abs_diff)?;
        row_d.set_item("pp_solver_status", row.pp_solver_status.as_str())?;
        row_d.set_item("matrix_solver_status", row.matrix_solver_status.as_deref())?;
        row_d.set_item("solver_status_match", row.solver_status_match)?;
        row_d.set_item("pp_return", row.pp_return)?;
        row_d.set_item("matrix_return", row.matrix_return)?;
        row_d.set_item("return_diff", row.return_diff)?;
        row_d.set_item("pp_nav_norm", row.pp_nav_norm)?;
        row_d.set_item("matrix_nav_norm", row.matrix_nav_norm)?;
        per_day.append(row_d)?;
    }

    let out = PyDict::new(py);
    out.set_item("signal_max_abs_diff", report.signal_max_abs_diff)?;
    out.set_item("weight_max_abs_diff", report.weight_max_abs_diff)?;
    out.set_item("solver_status_match_rate", report.solver_status_match_rate)?;
    out.set_item("nav_tracking_error", report.nav_tracking_error)?;
    out.set_item("final_nav_diff", report.final_nav_diff)?;
    out.set_item("n_days", report.n_days)?;
    out.set_item("per_day", per_day)?;
    out.set_item("passed", report.passed)?;
    Ok(out.into_any().unbind())
}

/// Typed internal argument bundle for `audit_parity_for_lab`.
pub(crate) struct AuditParityArgs<'py, 'a> {
    pub(crate) pipeline: &'a Bound<'py, PyAny>,
    pub(crate) fit_window: Option<&'a Bound<'py, PyAny>>,
    pub(crate) window: Option<&'a Bound<'py, PyAny>>,
    pub(crate) initial_cash: f64,
    pub(crate) lot_rounding: Option<&'a str>,
    pub(crate) sell_before_buy: bool,
    pub(crate) refit_mode: &'a str,
    pub(crate) execution: Option<&'a Bound<'py, PyAny>>,
    pub(crate) max_threads: Option<usize>,
}

/// Matrix-vs-Pseudo-Prod parity auditor (`AF-102`, `AF-152`).
///
/// Thin PyO3 bridge delegating Matrix + bar-mode Pseudo-Prod alignment and parity
/// diagnostics to pure-Rust `PipelineRunner::audit_parity_for_lab`.
pub(crate) fn audit_parity_for_lab<'py>(
    py: Python<'py>,
    lab: &Bound<'py, PyAny>,
    args: AuditParityArgs<'py, '_>,
) -> PyResult<Py<PyAny>> {
    let AuditParityArgs {
        pipeline,
        fit_window,
        window,
        initial_cash,
        lot_rounding,
        sell_before_buy,
        refit_mode,
        execution,
        max_threads,
    } = args;

    let parsed_lot_rounding = lot_rounding
        .map(|lr| parse_lot_rounding(lr).map_err(lab_err))
        .transpose()?;
    let parsed_refit_mode = LiveRefitMode::parse(refit_mode)
        .map_err(alfars_lab::LabError::Strat)
        .map_err(lab_err)?;
    let exec_override = if let Some(e_obj) = execution
        && !e_obj.is_none()
    {
        let e_ref = e_obj.extract::<PyRef<'_, PyExecutionSpec>>().map_err(|_| {
            PyTypeError::new_err(format!(
                "execution must be an ExecutionSpec or None (got {})",
                py_type_name(e_obj)
            ))
        })?;
        Some(e_ref.inner.clone())
    } else {
        None
    };

    let pipe_ref = pipeline.extract::<PyRef<'_, PyPipeline>>().map_err(|_| {
        PyTypeError::new_err(format!(
            "pipeline must be a Pipeline (got {})",
            py_type_name(pipeline)
        ))
    })?;
    let pipe_clone = pipe_ref.clone();
    drop(pipe_ref);

    if !pipe_clone.spec.universes.is_empty() {
        let mut univ_args = Vec::with_capacity(pipe_clone.spec.universes.len());
        for dto in &pipe_clone.spec.universes {
            univ_args.push(universe_dto_to_py(py, dto)?);
        }
        let args_tuple = PyTuple::new(py, univ_args)?;
        lab.getattr("universe")?
            .getattr("register")?
            .call(args_tuple, None)?;
    }

    let fit_window_nd = opt_window_to_naive_pair(fit_window, "fit_window")?;
    let window_nd = opt_window_to_naive_pair(window, "window")?;
    let default_mask_py = lab.getattr("default_mask")?;
    let opt_cfg = resolve_pipeline_book_config(py, &pipe_clone, &default_mask_py)?;
    let ext_factors = external_factor_panels(&pipe_clone.external_factors);
    let signal_opt_fp = pipe_clone.signal_opt_fingerprint(py).ok();

    let py_lab = lab.extract::<PyRef<'_, PyLab>>()?;
    let lab_instance_id = py_lab.instance_id;
    let inner_arc = Arc::clone(&py_lab.inner);
    let (record_ledger_active, mem_table_gen) = {
        let g = checked_lab(&inner_arc)?;
        (
            g.trial_ledger_mode() == alfars_lab::TrialLedgerMode::Record,
            g.in_memory_state().map_or(0, |s| s.table_generation),
        )
    };
    let (sess_data_range, sess_default_mask, sess_default_execution, univ_digest) = {
        let sess = py_lab
            .session
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?;
        let dm = sess
            .default_mask
            .as_ref()
            .and_then(|m| m.bind(py).extract::<String>().ok())
            .filter(|s| !s.is_empty());
        let mut u_parts: Vec<Value> = Vec::new();
        for (k, u) in &sess.universe_specs {
            u_parts.push(serde_json::json!([k, u.expr, u.parent]));
        }
        for (k, f) in &sess.field_universes {
            u_parts.push(serde_json::json!(["field", k, f]));
        }
        let digest = canonical_sha256_prefix16(&Value::Array(u_parts));
        (sess.data_range, dm, sess.default_execution.clone(), digest)
    };
    drop(py_lab);

    let eff_exec_override = exec_override.or_else(|| {
        if pipe_clone.spec.execution.is_none() {
            sess_default_execution
        } else {
            None
        }
    });

    let fingerprint_override = if record_ledger_active {
        Some(pipe_clone.fingerprint(py)?)
    } else {
        pipe_clone.fingerprint(py).ok()
    };

    let parity_opts = ParityAuditOptions {
        fit_window: fit_window_nd,
        window: window_nd,
        initial_cash,
        lot_rounding: parsed_lot_rounding,
        sell_before_buy,
        refit_mode: parsed_refit_mode,
        execution_override: eff_exec_override,
        max_threads,
        default_mask: sess_default_mask.clone(),
        optimizer: opt_cfg,
        external_factors: ext_factors,
        cache_context: Some(PseudoProdCacheContext {
            lab_instance_id,
            mem_table_gen,
            data_range: sess_data_range,
            default_mask: sess_default_mask,
            univ_digest,
            signal_opt_fp,
        }),
        fingerprint_override,
    };

    let spec = pipe_clone.spec;
    let ParityAuditOutcome { parity, .. } = py
        .detach(move || {
            let mut guard = checked_lab_detached(&inner_arc)?;
            PipelineRunner::audit_parity_for_lab(&mut guard, &spec, &parity_opts)
                .map_err(DetachedLabError::Lab)
        })
        .map_err(|err| err.into_py_err(pipeline_lab_err))?;
    parity_report_to_py_dict(py, &parity)
}
