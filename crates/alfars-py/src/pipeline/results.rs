//! PyO3 result wrappers for declarative pipeline runs (`PipelineRun`,
//! `PipelineComparison`, and `TruncationAuditReport`).

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use alfars_lab::pipeline::TruncationAuditReport;
use alfars_lab::pipeline::runner::{FunnelRow, TruncationViolation};

use super::helpers::{opt_finite_f64, py_mapping_get};
use super::spec::PyPipeline;
use crate::arrow_bridge::{record_batch_to_pandas, record_batch_to_polars};
use crate::lab_backtest::default_fee_for_schedule;
use crate::reports::PyExecutionSpec;

fn funnel_row_from_backtest(stage: String, bt: &Bound<'_, PyAny>) -> PyResult<FunnelRow> {
    let summary = py_mapping_get(bt, "summary")?;
    let (ann_return, sharpe, max_drawdown, avg_daily_turnover_1way, total_return) = match &summary {
        Some(s) => {
            let tv2 = opt_finite_f64(py_mapping_get(s, "avg_daily_turnover_2way")?)
                .or_else(|| opt_finite_f64(py_mapping_get(s, "avg_daily_turnover").ok().flatten()));
            let tv1 = opt_finite_f64(py_mapping_get(s, "avg_daily_turnover_1way")?)
                .or_else(|| tv2.map(|v| 0.5 * v));
            (
                opt_finite_f64(py_mapping_get(s, "ann_return")?),
                opt_finite_f64(py_mapping_get(s, "sharpe")?),
                opt_finite_f64(py_mapping_get(s, "max_drawdown")?),
                tv1,
                opt_finite_f64(py_mapping_get(s, "total_return")?),
            )
        }
        None => (None, None, None, None, None),
    };
    Ok(FunnelRow {
        stage,
        ann_return,
        sharpe,
        max_drawdown,
        turnover_1way: avg_daily_turnover_1way,
        net_profit: total_return,
    })
}

fn funnel_row_from_quantile_top(
    stage: String,
    qrep: &Bound<'_, PyAny>,
    groups: usize,
    use_gross: bool,
) -> PyResult<FunnelRow> {
    let decs = py_mapping_get(qrep, "deciles")?.or(py_mapping_get(qrep, "groups")?);
    let q_key = format!("Q{groups}");
    let top_opt = match &decs {
        Some(d) => py_mapping_get(d, &q_key)?,
        None => None,
    };
    let (ann_return, sharpe, max_drawdown, avg_daily_turnover_1way, total_return) = match top_opt {
        Some(top_v) => {
            let leg = if use_gross {
                py_mapping_get(&top_v, "gross")?
                    .or(py_mapping_get(&top_v, "net")?)
                    .unwrap_or(top_v)
            } else {
                py_mapping_get(&top_v, "net")?.unwrap_or(top_v)
            };
            let tv2 =
                opt_finite_f64(py_mapping_get(&leg, "avg_daily_turnover_2way")?).or_else(|| {
                    opt_finite_f64(py_mapping_get(&leg, "avg_daily_turnover").ok().flatten())
                });
            let tv1 = opt_finite_f64(py_mapping_get(&leg, "avg_daily_turnover_1way")?)
                .or_else(|| tv2.map(|v| 0.5 * v));
            (
                opt_finite_f64(py_mapping_get(&leg, "ann_return")?),
                opt_finite_f64(py_mapping_get(&leg, "sharpe")?),
                opt_finite_f64(py_mapping_get(&leg, "max_drawdown")?),
                tv1,
                opt_finite_f64(py_mapping_get(&leg, "total_return")?),
            )
        }
        None => (None, None, None, None, None),
    };
    Ok(FunnelRow {
        stage,
        ann_return,
        sharpe,
        max_drawdown,
        turnover_1way: avg_daily_turnover_1way,
        net_profit: total_return,
    })
}

/// Outputs of a single `lab.run_pipeline(...)` execution, holding evaluated factors,
/// walk-forward model results, blended signal, optimizer weights, backtest report,
/// and `conversion_funnel(...)` attribution diagnostics.
#[pyclass(name = "PipelineRun", from_py_object, frozen)]
pub(crate) struct PyPipelineRun {
    pub(super) pipeline: Py<PyPipeline>,
    pub(super) factors: Py<PyAny>,
    pub(super) models: Py<PyAny>,
    pub(super) signal: Py<PyAny>,
    pub(super) opt: Py<PyAny>,
    pub(super) backtest: Py<PyAny>,
    pub(super) lab: Option<Py<PyAny>>,
    pub(super) fit_window: Option<(String, String)>,
    pub(super) inference_window: Option<(String, String)>,
    pub(super) n_factors: usize,
    pub(super) n_models: usize,
    pub(super) has_opt: bool,
    pub(super) has_backtest: bool,
}

impl Clone for PyPipelineRun {
    fn clone(&self) -> Self {
        Python::attach(|py| Self {
            pipeline: self.pipeline.clone_ref(py),
            factors: self.factors.clone_ref(py),
            models: self.models.clone_ref(py),
            signal: self.signal.clone_ref(py),
            opt: self.opt.clone_ref(py),
            backtest: self.backtest.clone_ref(py),
            lab: self.lab.as_ref().map(|l| l.clone_ref(py)),
            fit_window: self.fit_window.clone(),
            inference_window: self.inference_window.clone(),
            n_factors: self.n_factors,
            n_models: self.n_models,
            has_opt: self.has_opt,
            has_backtest: self.has_backtest,
        })
    }
}

#[pymethods]
impl PyPipelineRun {
    #[new]
    #[pyo3(signature = (*, pipeline, factors, models, signal, opt=None, backtest=None))]
    fn new(
        py: Python<'_>,
        pipeline: Py<PyPipeline>,
        factors: &Bound<'_, PyAny>,
        models: &Bound<'_, PyAny>,
        signal: Py<PyAny>,
        opt: Option<Py<PyAny>>,
        backtest: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let n_factors = factors.len().unwrap_or(0);
        let n_models = models.len().unwrap_or(0);
        let opt_obj = opt.unwrap_or_else(|| py.None());
        let bt_obj = backtest.unwrap_or_else(|| py.None());
        let has_opt = !opt_obj.is_none(py);
        let has_backtest = !bt_obj.is_none(py);
        Ok(Self {
            pipeline,
            factors: factors.clone().unbind(),
            models: models.clone().unbind(),
            signal,
            opt: opt_obj,
            backtest: bt_obj,
            lab: None,
            fit_window: None,
            inference_window: None,
            n_factors,
            n_models,
            has_opt,
            has_backtest,
        })
    }

    #[getter]
    fn pipeline(&self, py: Python<'_>) -> Py<PyPipeline> {
        self.pipeline.clone_ref(py)
    }
    #[getter]
    fn factors(&self, py: Python<'_>) -> Py<PyAny> {
        self.factors.clone_ref(py)
    }
    #[getter]
    fn models(&self, py: Python<'_>) -> Py<PyAny> {
        self.models.clone_ref(py)
    }
    #[getter]
    fn signal(&self, py: Python<'_>) -> Py<PyAny> {
        self.signal.clone_ref(py)
    }
    #[getter]
    fn opt(&self, py: Python<'_>) -> Py<PyAny> {
        self.opt.clone_ref(py)
    }
    #[getter]
    fn backtest(&self, py: Python<'_>) -> Py<PyAny> {
        self.backtest.clone_ref(py)
    }

    /// Build a multi-stage signal-to-execution conversion funnel comparing Benchmark,
    /// Broad Top-Q (Paper & Live), Zero-Cost Opt Target, Base Friction (No Lot / With Lot),
    /// and friction stress multipliers (`AF-101`).
    #[pyo3(signature = (*, groups=5, benchmark=None, friction_mults=vec![0.0, 1.0, 2.0], as_polars=true))]
    fn conversion_funnel<'py>(
        &self,
        py: Python<'py>,
        groups: usize,
        benchmark: Option<&Bound<'py, PyAny>>,
        friction_mults: Vec<f64>,
        as_polars: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let Some(ref lab_py) = self.lab else {
            return Err(PyRuntimeError::new_err(
                "PipelineRun.conversion_funnel() requires a run produced by lab.run_pipeline(...)",
            ));
        };
        if groups < 2 {
            return Err(PyValueError::new_err(format!(
                "conversion_funnel groups must be >= 2 (got {groups})"
            )));
        }
        let lab = lab_py.bind(py);
        let pipe_ref = self.pipeline.bind(py).borrow();
        let base_exec = pipe_ref.spec.execution.clone().unwrap_or_default();
        drop(pipe_ref);

        let inf_win_py: Option<Bound<'py, PyTuple>> = match &self.inference_window {
            Some((s, e)) => Some(PyTuple::new(py, [s.as_str(), e.as_str()])?),
            None => None,
        };
        let inf_start_str: Option<&str> = self.inference_window.as_ref().map(|(s, _)| s.as_str());

        let mut rows: Vec<FunnelRow> = Vec::new();

        // 1. Optional Benchmark
        if let Some(bm_obj) = benchmark
            && !bm_obj.is_none()
        {
            let bm_res = if let Ok(bm_str) = bm_obj.extract::<String>() {
                let kw = PyDict::new(py);
                if let Some(ref w) = inf_win_py {
                    kw.set_item("window", w)?;
                }
                lab.getattr("benchmark")?.call((bm_str,), Some(&kw))?
            } else {
                bm_obj.clone()
            };
            rows.push(funnel_row_from_backtest("Benchmark".to_string(), &bm_res)?);
        }

        // 2. Broad Top-Q (Paper)
        {
            let kw = PyDict::new(py);
            kw.set_item("groups", groups)?;
            kw.set_item("tradable", false)?;
            kw.set_item("fee", 0.0_f64)?;
            kw.set_item("slippage", 0.0_f64)?;
            kw.set_item("execution", base_exec.execution.as_str())?;
            if let Some(s) = inf_start_str {
                kw.set_item("active_start", s)?;
            }
            let q_paper = lab
                .getattr("backtest_quantiles")?
                .call((self.signal.bind(py),), Some(&kw))?;
            rows.push(funnel_row_from_quantile_top(
                "Broad Top-Q (Paper)".to_string(),
                &q_paper,
                groups,
                true,
            )?);
        }

        // 3. Broad Top-Q (Live)
        {
            let kw = PyDict::new(py);
            kw.set_item("groups", groups)?;
            kw.set_item("tradable", base_exec.tradable)?;
            kw.set_item("execution", base_exec.execution.as_str())?;
            kw.set_item("fee", base_exec.fee)?;
            kw.set_item("slippage", base_exec.slippage)?;
            kw.set_item("buy_fee", base_exec.buy_fee)?;
            kw.set_item("sell_fee", base_exec.sell_fee)?;
            kw.set_item("buy_slippage", base_exec.buy_slippage)?;
            kw.set_item("sell_slippage", base_exec.sell_slippage)?;
            kw.set_item("fee_schedule", base_exec.fee_schedule.as_deref())?;
            if let Some(s) = inf_start_str {
                kw.set_item("active_start", s)?;
            }
            let q_live = lab
                .getattr("backtest_quantiles")?
                .call((self.signal.bind(py),), Some(&kw))?;
            rows.push(funnel_row_from_quantile_top(
                "Broad Top-Q (Live)".to_string(),
                &q_live,
                groups,
                false,
            )?);
        }

        let bt_target = if self.has_opt {
            self.opt.bind(py)
        } else {
            self.signal.bind(py)
        };
        let run_bt =
            |spec: alfars_lab::execution::reports::ExecutionSpec| -> PyResult<Bound<'py, PyAny>> {
                let kw = PyDict::new(py);
                kw.set_item("exec", Bound::new(py, PyExecutionSpec { inner: spec })?)?;
                if let Some(ref w) = inf_win_py {
                    kw.set_item("window", w)?;
                }
                lab.getattr("backtest")?.call((bt_target,), Some(&kw))
            };

        // 4. Zero-Cost Opt Target (if opt present)
        if self.has_opt {
            let mut zero_spec = base_exec.clone();
            zero_spec.fee = Some(0.0);
            zero_spec.slippage = Some(0.0);
            zero_spec.buy_fee = Some(0.0);
            zero_spec.sell_fee = Some(0.0);
            zero_spec.buy_slippage = Some(0.0);
            zero_spec.sell_slippage = Some(0.0);
            zero_spec.fee_schedule = None;
            zero_spec.lot_size = None;
            zero_spec.slippage_model = "flat".to_string();
            zero_spec.impact_bps = 0.0;
            zero_spec.min_commission = 0.0;
            let bt_zero = run_bt(zero_spec)?;
            rows.push(funnel_row_from_backtest(
                "Zero-Cost Opt Target".to_string(),
                &bt_zero,
            )?);
        }

        // 5. Base Friction (No Lot)
        {
            let mut no_lot_spec = base_exec.clone();
            no_lot_spec.lot_size = None;
            let bt_no_lot = if self.has_backtest && base_exec.lot_size.is_none() {
                self.backtest.bind(py).clone()
            } else {
                run_bt(no_lot_spec)?
            };
            rows.push(funnel_row_from_backtest(
                "Base Friction (No Lot)".to_string(),
                &bt_no_lot,
            )?);
        }

        // 6. Base Friction (With Lot)
        {
            let bt_base = if self.has_backtest {
                self.backtest.bind(py).clone()
            } else {
                run_bt(base_exec.clone())?
            };
            rows.push(funnel_row_from_backtest(
                "Base Friction (With Lot)".to_string(),
                &bt_base,
            )?);
        }

        // 7. Friction Stress Multipliers (excluding 0.0 and 1.0)
        for m in friction_mults {
            if !m.is_finite() || m < 0.0 || (m - 0.0).abs() <= 1e-12 || (m - 1.0).abs() <= 1e-12 {
                continue;
            }
            let mut stress_spec = base_exec.clone();
            let def_fee = default_fee_for_schedule(base_exec.fee_schedule.as_deref());
            let eff_bf = base_exec.buy_fee.or(base_exec.fee).unwrap_or(def_fee);
            let eff_sf = base_exec.sell_fee.or(base_exec.fee).unwrap_or(def_fee);
            let eff_bs = base_exec.buy_slippage.or(base_exec.slippage).unwrap_or(0.0);
            let eff_ss = base_exec
                .sell_slippage
                .or(base_exec.slippage)
                .unwrap_or(0.0);
            stress_spec.fee = None;
            stress_spec.slippage = None;
            stress_spec.buy_fee = Some(eff_bf * m);
            stress_spec.sell_fee = Some(eff_sf * m);
            stress_spec.buy_slippage = Some(eff_bs * m);
            stress_spec.sell_slippage = Some(eff_ss * m);
            stress_spec.impact_bps = base_exec.impact_bps * m;
            let bt_stress = run_bt(stress_spec)?;
            let label = if (m - m.round()).abs() < 1e-9 {
                format!("{}x Friction Stress", m.round() as i64)
            } else {
                format!("{m}x Friction Stress")
            };
            rows.push(funnel_row_from_backtest(label, &bt_stress)?);
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("stage", DataType::Utf8, false),
            Field::new("ann_return", DataType::Float64, true),
            Field::new("sharpe", DataType::Float64, true),
            Field::new("max_drawdown", DataType::Float64, true),
            Field::new("avg_daily_turnover_1way", DataType::Float64, true),
            Field::new("total_return", DataType::Float64, true),
        ]));
        let cols: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.stage.as_str()),
            )),
            Arc::new(Float64Array::from_iter(rows.iter().map(|r| r.ann_return))),
            Arc::new(Float64Array::from_iter(rows.iter().map(|r| r.sharpe))),
            Arc::new(Float64Array::from_iter(rows.iter().map(|r| r.max_drawdown))),
            Arc::new(Float64Array::from_iter(
                rows.iter().map(|r| r.turnover_1way),
            )),
            Arc::new(Float64Array::from_iter(rows.iter().map(|r| r.net_profit))),
        ];
        let batch = RecordBatch::try_new(schema, cols).map_err(|e| {
            PyRuntimeError::new_err(format!("conversion_funnel Arrow build failed: {e}"))
        })?;
        if as_polars {
            record_batch_to_polars(py, batch)
        } else {
            record_batch_to_pandas(py, batch)
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "PipelineRun(factors={}, models={}, opt={}, backtest={})",
            self.n_factors,
            self.n_models,
            if self.has_opt { "True" } else { "False" },
            if self.has_backtest { "True" } else { "False" },
        )
    }
}

/// Multi-pipeline batch execution and side-by-side comparison container returned by
/// `lab.run_pipelines(...)` (`AF-101`), sharing evaluated factors across pipelines and
/// exposing `.runs`, `.comparison`, `.summary_table(...)`, `.to_polars(...)`,
/// `.to_pandas(...)`, and `.pbo(...)`.
#[pyclass(name = "PipelineComparison", frozen)]
pub(crate) struct PyPipelineComparison {
    pub(super) runs: Py<PyDict>,
    pub(super) comparison: Py<PyAny>,
    pub(super) n_eff: Option<f64>,
    pub(super) dsr_cum: BTreeMap<String, f64>,
}

#[pymethods]
impl PyPipelineComparison {
    #[getter]
    fn runs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(self.runs.bind(py).copy()?.into_any().unbind())
    }

    #[getter]
    fn comparison(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(self.comparison.clone_ref(py))
    }

    /// Build a Polars or Pandas KPI comparison table across all executed pipelines.
    #[pyo3(signature = (*, detail="compact", n_trials=None, rf=0.0, as_polars=true))]
    fn summary_table<'py>(
        &self,
        py: Python<'py>,
        detail: &str,
        n_trials: Option<usize>,
        rf: f64,
        as_polars: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let eff_n_trials = n_trials.or_else(|| {
            self.n_eff
                .filter(|v| v.is_finite() && *v >= 1.0)
                .map(|v| v.round().max(1.0) as usize)
        });
        let kw = PyDict::new(py);
        kw.set_item("detail", detail)?;
        kw.set_item("n_trials", eff_n_trials)?;
        kw.set_item("rf", rf)?;
        kw.set_item("as_polars", as_polars)?;
        let df = self
            .comparison
            .bind(py)
            .call_method("summary_table", (), Some(&kw))?;

        if self.n_eff.is_none() && self.dsr_cum.is_empty() {
            return Ok(df);
        }

        // Enrich with ledger n_eff and dsr_cum when TrialLedger is active.
        let strat_col = df.get_item("strategy")?;
        let mut strat_names: Vec<String> = Vec::new();
        for item in strat_col.try_iter()? {
            strat_names.push(item?.str()?.to_string());
        }
        let runs_dict = self.runs.bind(py);
        let mut n_eff_vals: Vec<Option<f64>> = Vec::with_capacity(strat_names.len());
        let mut dsr_vals: Vec<Option<f64>> = Vec::with_capacity(strat_names.len());
        for s in &strat_names {
            let is_run = runs_dict.contains(s.as_str()).unwrap_or(false);
            n_eff_vals.push(if is_run { self.n_eff } else { None });
            dsr_vals.push(self.dsr_cum.get(s).copied());
        }

        if as_polars {
            let pl = py.import("polars")?;
            let cols: Vec<String> = df.getattr("columns")?.extract()?;
            let mut add_cols = Vec::new();
            if !cols.iter().any(|c| c == "n_eff") {
                add_cols.push(pl.call_method1("Series", ("n_eff", n_eff_vals))?);
            }
            if !cols.iter().any(|c| c == "dsr_cum") {
                add_cols.push(pl.call_method1("Series", ("dsr_cum", dsr_vals))?);
            }
            if !add_cols.is_empty() {
                return df.call_method1("with_columns", (PyList::new(py, add_cols)?,));
            }
            Ok(df)
        } else {
            let cols: Vec<String> = df
                .getattr("columns")?
                .try_iter()?
                .map(|c| c.and_then(|v| v.str().map(|s| s.to_string())))
                .collect::<PyResult<Vec<_>>>()?;
            if !cols.iter().any(|c| c == "n_eff") {
                df.set_item("n_eff", n_eff_vals)?;
            }
            if !cols.iter().any(|c| c == "dsr_cum") {
                df.set_item("dsr_cum", dsr_vals)?;
            }
            Ok(df)
        }
    }

    /// Return the KPI comparison table as a Polars DataFrame.
    #[pyo3(signature = (*, detail="compact", n_trials=None, rf=0.0))]
    fn to_polars<'py>(
        &self,
        py: Python<'py>,
        detail: &str,
        n_trials: Option<usize>,
        rf: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.summary_table(py, detail, n_trials, rf, true)
    }

    /// Return the KPI comparison table as a Pandas DataFrame.
    #[pyo3(signature = (*, detail="compact", n_trials=None, rf=0.0))]
    fn to_pandas<'py>(
        &self,
        py: Python<'py>,
        detail: &str,
        n_trials: Option<usize>,
        rf: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.summary_table(py, detail, n_trials, rf, false)
    }

    /// Compute CSCV Probability of Backtest Overfitting (PBO) across the compared pipelines.
    #[pyo3(signature = (*, n_subperiods=16, max_combos=4096, seed=42, rf=0.0))]
    fn pbo<'py>(
        &self,
        py: Python<'py>,
        n_subperiods: usize,
        max_combos: usize,
        seed: u64,
        rf: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let kw = PyDict::new(py);
        kw.set_item("n_subperiods", n_subperiods)?;
        kw.set_item("max_combos", max_combos)?;
        kw.set_item("seed", seed)?;
        kw.set_item("rf", rf)?;
        self.comparison.bind(py).call_method("pbo", (), Some(&kw))
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.runs.bind(py).len()
    }

    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        match self.runs.bind(py).get_item(key)? {
            Some(v) => Ok(v.unbind()),
            None => Err(PyKeyError::new_err(format!("pipeline {key:?} not found"))),
        }
    }

    fn __contains__(&self, py: Python<'_>, key: &str) -> PyResult<bool> {
        self.runs.bind(py).contains(key)
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let keys: Vec<String> = self
            .runs
            .bind(py)
            .keys()
            .iter()
            .filter_map(|k| k.extract::<String>().ok())
            .collect();
        let n_eff = match self.n_eff {
            Some(v) => format!("{v:.2}"),
            None => "None".to_string(),
        };
        format!(
            "PipelineComparison(n_pipelines={}, names={keys:?}, n_eff={n_eff})",
            keys.len(),
        )
    }
}

/// Multi-date physical future-truncation zero-lookahead certification report (`AF-100`).
///
/// Exposes aggregate pass/fail status, `max_abs_diff`, per-date breakdown (`per_date`),
/// per-key maximum diffs (`per_key_max_diff`), and pinpoint coordinates of the first
/// failing cell (`first_violation`) when `passed == False`.
#[pyclass(name = "TruncationAuditReport", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub(crate) struct PyTruncationAuditReport {
    pub(crate) inner: TruncationAuditReport,
    pub(crate) per_key_max_diff: BTreeMap<String, f64>,
    pub(crate) first_violation: Option<TruncationViolation>,
}

#[pymethods]
impl PyTruncationAuditReport {
    #[getter]
    fn passed(&self) -> bool {
        self.inner.passed
    }
    #[getter]
    fn max_abs_diff(&self) -> f64 {
        self.inner.max_abs_diff
    }
    #[getter]
    fn tol(&self) -> f64 {
        self.inner.tol
    }
    #[getter]
    fn fingerprint(&self) -> &str {
        &self.inner.fingerprint
    }
    #[getter]
    fn universe_mismatch_cells(&self) -> usize {
        self.inner.universe_mismatch_cells
    }
    #[getter]
    fn elapsed_ms(&self) -> f64 {
        self.inner.elapsed_ms
    }
    #[getter]
    fn per_key_max_diff<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.per_key_max_diff {
            d.set_item(k, *v)?;
        }
        Ok(d)
    }
    #[getter]
    fn first_violation<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(ref v) = self.first_violation else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("trunc_date", v.trunc_date.as_str())?;
        d.set_item("key", v.key.as_str())?;
        d.set_item("trade_date", v.trade_date.as_str())?;
        d.set_item("symbol", v.symbol.as_str())?;
        d.set_item("full_val", v.full_val)?;
        d.set_item("trunc_val", v.trunc_val)?;
        d.set_item("abs_diff", v.abs_diff)?;
        Ok(Some(d))
    }
    #[getter]
    fn per_date<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for row in &self.inner.per_date {
            let d = PyDict::new(py);
            d.set_item("trunc_date", row.trunc_date.as_str())?;
            d.set_item("n_dates", row.n_dates)?;
            d.set_item("n_symbols", row.n_symbols)?;
            d.set_item("universe_mismatch_cells", row.universe_mismatch_cells)?;
            d.set_item("signal_max_abs_diff", row.signal_max_abs_diff)?;
            d.set_item("weight_max_abs_diff", row.weight_max_abs_diff)?;
            d.set_item("max_abs_diff", row.max_abs_diff)?;
            d.set_item("passed", row.passed)?;
            d.set_item("elapsed_ms", row.elapsed_ms)?;
            list.append(d)?;
        }
        Ok(list)
    }

    #[pyo3(signature = (*, as_polars=false))]
    fn summary_table<'py>(&self, py: Python<'py>, as_polars: bool) -> PyResult<Bound<'py, PyAny>> {
        let batch = self.inner.summary_record_batch().map_err(|e| {
            PyRuntimeError::new_err(format!("summary_table Arrow build failed: {e}"))
        })?;
        if as_polars {
            record_batch_to_polars(py, batch)
        } else {
            record_batch_to_pandas(py, batch)
        }
    }

    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.summary_table(py, true)
    }

    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.summary_table(py, false)
    }

    fn _repr_html_(&self) -> String {
        self.inner.render_html()
    }

    fn __repr__(&self) -> String {
        let base = self.inner.repr_string();
        if self.inner.passed {
            return base;
        }
        let failing_keys: Vec<String> = self
            .per_key_max_diff
            .iter()
            .filter(|(_, d)| !d.is_finite() || **d > self.inner.tol)
            .map(|(k, d)| format!("{k}={d:.3e}"))
            .collect();
        let fv_str = match &self.first_violation {
            Some(v) => format!(
                ", first_violation=(trunc={}, key={:?}, date={}, sym={:?}, full={}, trunc={}, diff={:.3e})",
                v.trunc_date, v.key, v.trade_date, v.symbol, v.full_val, v.trunc_val, v.abs_diff
            ),
            None => String::new(),
        };
        if let Some(stripped) = base.strip_suffix(')') {
            format!(
                "{stripped}, failing_keys=[{}]{fv_str})",
                failing_keys.join(", ")
            )
        } else {
            format!("{base} failing_keys={failing_keys:?}{fv_str}")
        }
    }
}
