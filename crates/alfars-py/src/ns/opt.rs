//! Native Rust `OptNS` (`lab.opt`).

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule, PyString, PyTuple};

use alfars_core::time::{DateRange, Timestamp};
use alfars_lab::LabError;

use crate::conversions::{
    OptArg, extract_initial_weights, extract_signal_matrix, lab_err, naive_date_to_temporal,
    normalize_at_timestamp, normalize_naive_date, parse_window_pair,
};
use crate::factor::PyFactor;
use crate::lab::{PyLab, checked_lab};
use crate::lab_backtest::{BacktestArgs, backtest_impl};
use crate::ns::PyOnlineExpertResult;
use crate::ns::factor_ops::{EvalFactorArgs, eval_factor_inner};
use crate::opt::{
    PyDailyStyleDeclaration, PyDailyStyleReport, PyPureStylePortfolioReport, SolveKktArgs,
};
use crate::opt_spec::{PyBookSpec, PyOptResult};
use crate::strat::{
    PyStratLgbmResearch, PyStratLinearResearch, PyStratNeuralResearch, PyStratPreview,
};

fn resolve_budget_bytes(lab: &alfars_lab::AlfarsLab, explicit: Option<usize>) -> usize {
    explicit
        .or_else(|| {
            lab.budget_max_bytes()
                .map(|b| usize::try_from(b).unwrap_or(usize::MAX))
        })
        .unwrap_or(4 << 30)
}

fn is_mapping_or_series(obj: &Bound<'_, PyAny>) -> bool {
    if obj.cast::<PyDict>().is_ok() {
        return true;
    }
    if let Ok(abc) = PyModule::import(obj.py(), "collections.abc")
        && let Ok(mapping_cls) = abc.getattr("Mapping")
        && obj.is_instance(&mapping_cls).unwrap_or(false)
    {
        return true;
    }
    obj.hasattr("index").unwrap_or(false)
        && obj.hasattr("items").unwrap_or(false)
        && !obj.hasattr("columns").unwrap_or(false)
}

/// Decoupled portfolio optimization (KKT & Clarabel QP), closed-loop account
/// backtesting, and daily style diagnostics (`lab.opt`).
#[pyclass(name = "OptNS")]
pub(crate) struct PyOptNS {
    pub(crate) lab: Py<PyLab>,
}

#[pymethods]
impl PyOptNS {
    #[pyo3(signature = (universe, rebalance_at, declaration=None, max_task_allocation_bytes=None))]
    fn daily_styles(
        &self,
        py: Python<'_>,
        universe: String,
        rebalance_at: &Bound<'_, PyAny>,
        declaration: Option<PyDailyStyleDeclaration>,
        max_task_allocation_bytes: Option<usize>,
    ) -> PyResult<PyDailyStyleReport> {
        let at = normalize_at_timestamp(rebalance_at, "rebalance_at")?;
        let decl = declaration.map(|d| d.inner).unwrap_or_default();
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let cap = resolve_budget_bytes(&lab, max_task_allocation_bytes);
        Ok(PyDailyStyleReport {
            inner: Arc::new(
                lab.daily_style_exposures(&universe, at, &decl, cap)
                    .map_err(lab_err)?,
            ),
        })
    }

    #[pyo3(signature = (universe, rebalance_at, declaration=None, max_task_allocation_bytes=None))]
    fn daily_styles_many(
        &self,
        py: Python<'_>,
        universe: String,
        rebalance_at: &Bound<'_, PyAny>,
        declaration: Option<PyDailyStyleDeclaration>,
        max_task_allocation_bytes: Option<usize>,
    ) -> PyResult<Vec<PyDailyStyleReport>> {
        let mut times = Vec::new();
        for item in rebalance_at.try_iter()?.take(5001) {
            times.push(normalize_at_timestamp(&item?, "rebalance_at")?);
        }
        if times.len() > 5000 {
            return Err(PyValueError::new_err(
                "at most 5000 style decision dates are supported",
            ));
        }
        let decl = declaration.map(|d| d.inner).unwrap_or_default();
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let cap = resolve_budget_bytes(&lab, max_task_allocation_bytes);
        let reports = lab
            .daily_style_exposures_many(&universe, &times, &decl, cap)
            .map_err(lab_err)?;
        Ok(reports
            .into_iter()
            .map(|report| PyDailyStyleReport {
                inner: Arc::new(report),
            })
            .collect())
    }

    #[pyo3(signature = (universe, at, declaration=None, max_task_allocation_bytes=None))]
    fn pure_style_portfolios(
        &self,
        py: Python<'_>,
        universe: String,
        at: &Bound<'_, PyAny>,
        declaration: Option<PyDailyStyleDeclaration>,
        max_task_allocation_bytes: Option<usize>,
    ) -> PyResult<PyPureStylePortfolioReport> {
        let ts = normalize_at_timestamp(at, "at")?;
        let decl = declaration.map(|d| d.inner).unwrap_or_default();
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let cap = resolve_budget_bytes(&lab, max_task_allocation_bytes);
        Ok(PyPureStylePortfolioReport {
            inner: Arc::new(
                lab.pure_style_portfolios(&universe, ts, &decl, cap)
                    .map_err(lab_err)?,
            ),
        })
    }

    #[pyo3(signature = (
        alpha,
        h_prev,
        lb,
        ub,
        *,
        gamma=10.0,
        turnover_l1=0.45,
        group_ids=None,
        max_group_weight=None,
        max_turnover_1way=None,
        min_pos_weight=0.0,
        target_sum=1.0,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors top-level alfars.solve_kkt and KktSolveParams"
    )]
    fn solve_kkt<'py>(
        &self,
        py: Python<'py>,
        alpha: &Bound<'_, PyAny>,
        h_prev: &Bound<'_, PyAny>,
        lb: &Bound<'_, PyAny>,
        ub: &Bound<'_, PyAny>,
        gamma: f64,
        turnover_l1: f64,
        group_ids: Option<&Bound<'_, PyAny>>,
        max_group_weight: Option<f64>,
        max_turnover_1way: Option<f64>,
        min_pos_weight: f64,
        target_sum: f64,
    ) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        drop(checked_lab(&self.lab.borrow(py).inner)?);
        crate::opt::solve_kkt_py_impl(
            py,
            SolveKktArgs {
                alpha,
                h_prev,
                lb,
                ub,
                gamma,
                turnover_l1,
                group_ids,
                max_group_weight,
                max_turnover_1way,
                min_pos_weight,
                target_sum,
            },
        )
    }

    #[pyo3(signature = (
        target,
        *,
        spec=None,
        optimizer=None,
        window=None,
        at=None,
        initial_weights=None,
        unknown_initial_policy="error",
        solver="kkt",
        mode="long_only",
        mask=OptArg::Unset,
        alpha_transform="none",
        gamma=10.0,
        covariance="none",
        cov_lookback=60,
        cov_min_obs=20,
        cov_halflife=60.0,
        cov_diag_shrink=0.10,
        risk_aversion=1.0,
        regularization_l2=1e-4,
        turnover_l1=0.0,
        turnover_l2=0.0,
        max_weight=None,
        min_weight=None,
        gross_limit=None,
        adv=None,
        aum=None,
        adv_cap_frac=0.10,
        group=None,
        group_neutral=false,
        max_group_weight=None,
        styles=None,
        style_neutral=false,
        style_bounds=None,
        benchmark_weights=None,
        active_risk=None,
        max_active_weight=None,
        group_active_bound=None,
        max_off_benchmark_weight=None,
        max_ex_ante_te=None,
        factor_ridge_lambda=None,
        factor_shrinkage=None,
        admm_rho=None,
        admm_omega=None,
        admm_fallback_clarabel=None,
        net_bounds=None,
        risk_budgets=None,
        group_risk_budgets=None,
        max_turnover_1way=None,
        min_pos_weight=0.0,
        target_sum=None,
        rebalance_every=1,
        rebalance_anchor=None,
        drift_band=None,
        max_hold_days=None,
        ramp_daily_deploy=1.0,
        disqualified_policy="force_exit",
        solver_tol=1e-9,
        solver_max_iter=200,
        cutoff=None,
        max_threads=None,
        max_task_allocation_bytes=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors the full BookSpec and research_opt execution surface"
    )]
    fn optimize(
        &self,
        py: Python<'_>,
        target: &Bound<'_, PyAny>,
        spec: Option<&Bound<'_, PyAny>>,
        optimizer: Option<&Bound<'_, PyAny>>,
        window: Option<&Bound<'_, PyAny>>,
        at: Option<&Bound<'_, PyAny>>,
        initial_weights: Option<&Bound<'_, PyAny>>,
        unknown_initial_policy: &str,
        solver: &str,
        mode: &str,
        mask: OptArg<Option<Py<PyAny>>>,
        alpha_transform: &str,
        gamma: f64,
        covariance: &str,
        cov_lookback: usize,
        cov_min_obs: usize,
        cov_halflife: f64,
        cov_diag_shrink: f64,
        risk_aversion: f64,
        regularization_l2: f64,
        turnover_l1: f64,
        turnover_l2: f64,
        max_weight: Option<&Bound<'_, PyAny>>,
        min_weight: Option<&Bound<'_, PyAny>>,
        gross_limit: Option<&Bound<'_, PyAny>>,
        adv: Option<&Bound<'_, PyAny>>,
        aum: Option<f64>,
        adv_cap_frac: f64,
        group: Option<&Bound<'_, PyAny>>,
        group_neutral: bool,
        max_group_weight: Option<f64>,
        styles: Option<&Bound<'_, PyAny>>,
        style_neutral: bool,
        style_bounds: Option<&Bound<'_, PyAny>>,
        benchmark_weights: Option<&Bound<'_, PyAny>>,
        active_risk: Option<bool>,
        max_active_weight: Option<f64>,
        group_active_bound: Option<f64>,
        max_off_benchmark_weight: Option<f64>,
        max_ex_ante_te: Option<f64>,
        factor_ridge_lambda: Option<f64>,
        factor_shrinkage: Option<f64>,
        admm_rho: Option<f64>,
        admm_omega: Option<f64>,
        admm_fallback_clarabel: Option<bool>,
        net_bounds: Option<&Bound<'_, PyAny>>,
        risk_budgets: Option<&Bound<'_, PyAny>>,
        group_risk_budgets: Option<&Bound<'_, PyAny>>,
        max_turnover_1way: Option<f64>,
        min_pos_weight: f64,
        target_sum: Option<&Bound<'_, PyAny>>,
        rebalance_every: usize,
        rebalance_anchor: Option<&Bound<'_, PyAny>>,
        drift_band: Option<f64>,
        max_hold_days: Option<usize>,
        ramp_daily_deploy: f64,
        disqualified_policy: &str,
        solver_tol: f64,
        solver_max_iter: usize,
        cutoff: Option<&Bound<'_, PyAny>>,
        max_threads: Option<usize>,
        max_task_allocation_bytes: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        // AF-058: structurally block unlagged LivePrediction from historical lab.opt.optimize
        if target
            .extract::<PyRef<'_, super::super::pipeline::PyLivePrediction>>()
            .is_ok()
        {
            return Err(crate::LookaheadError::new_err(
                "lab.opt.optimize cannot accept an unlagged LivePrediction (lag_sessions=0, for_execution_session='next_open'); pass a lagged Factor/Strat signal or use lab.predict_live(..., optimizer=...) for T+1 Open weights",
            ));
        }

        // AF-045: support optimizer= ergonomic alias alongside spec=
        let spec_present = spec.is_some_and(|s| !s.is_none());
        let opt_present = optimizer.is_some_and(|o| !o.is_none());
        if spec_present && opt_present {
            return Err(PyValueError::new_err(
                "lab.opt.optimize: pass either spec= or optimizer=, not both",
            ));
        }
        let eff_spec_arg = if opt_present { optimizer } else { spec };

        let mask_was_set = matches!(mask, OptArg::Set(_));
        let eff_mask = {
            let lab_ref = self.lab.borrow(py);
            lab_ref.resolve_mask_any(py, &mask)?
        };
        let eff_spec: PyBookSpec = match eff_spec_arg.filter(|s| !s.is_none()) {
            None => PyBookSpec::new(
                solver,
                mode,
                eff_mask.as_ref().map(|m| m.bind(py)),
                alpha_transform,
                gamma,
                covariance,
                cov_lookback,
                cov_min_obs,
                cov_halflife,
                cov_diag_shrink,
                risk_aversion,
                regularization_l2,
                turnover_l1,
                turnover_l2,
                max_weight,
                min_weight,
                gross_limit,
                adv,
                aum,
                adv_cap_frac,
                group,
                group_neutral,
                max_group_weight,
                styles,
                style_neutral,
                style_bounds,
                benchmark_weights,
                active_risk,
                max_active_weight,
                group_active_bound,
                max_off_benchmark_weight,
                max_ex_ante_te,
                factor_ridge_lambda,
                factor_shrinkage,
                admm_rho,
                admm_omega,
                admm_fallback_clarabel,
                net_bounds,
                risk_budgets,
                group_risk_budgets,
                max_turnover_1way,
                min_pos_weight,
                target_sum,
                rebalance_every,
                rebalance_anchor,
                drift_band,
                max_hold_days,
                ramp_daily_deploy,
                disqualified_policy,
                solver_tol,
                solver_max_iter,
            )?,
            Some(s_obj) => {
                let s_ref = s_obj.extract::<PyRef<'_, PyBookSpec>>().map_err(|_| {
                    let ty = s_obj
                        .get_type()
                        .name()
                        .map(|n| n.to_string())
                        .unwrap_or_else(|_| "unknown".to_string());
                    PyTypeError::new_err(format!("spec must be a BookSpec (got {ty})"))
                })?;
                if mask_was_set || (!s_ref._has_mask() && eff_mask.is_some()) {
                    s_ref.with_mask(eff_mask.as_ref().map(|m| m.bind(py)))?
                } else {
                    s_ref.clone()
                }
            }
        };

        let sig_bound: Bound<'_, PyAny> = if let Ok(expr_str) = target.extract::<String>() {
            let mask_str = eff_mask
                .as_ref()
                .and_then(|m| m.bind(py).extract::<String>().ok());
            let lab_ref = self.lab.borrow(py);
            let fac = eval_factor_inner(EvalFactorArgs {
                lab_ref: &lab_ref,
                expression: expr_str,
                direction: "long",
                universe: None,
                mask: mask_str,
                market: "CN",
                max_bytes: None,
                max_threads,
                cache_dir: None,
            })?;
            Bound::new(py, fac)?.into_any()
        } else {
            target.clone()
        };

        let win_range = match window {
            Some(w) if !w.is_none() => {
                let (s, e) = parse_window_pair(w, "window")?;
                Some(
                    DateRange::new(naive_date_to_temporal(s)?, naive_date_to_temporal(e)?)
                        .ok_or_else(|| PyValueError::new_err("window start must be <= end"))?,
                )
            }
            _ => None,
        };
        let at_date = match at {
            Some(a) if !a.is_none() => {
                Some(naive_date_to_temporal(normalize_naive_date(a, "at")?)?)
            }
            _ => None,
        };
        let cutoff_override = match cutoff {
            Some(c) if !c.is_none() => {
                let d = naive_date_to_temporal(normalize_naive_date(c, "cutoff")?)?;
                Some(Timestamp::from_micros(
                    u64::from(d.days() + 1) * 86_400_000_000,
                ))
            }
            _ => None,
        };

        let (dates, instruments, values, valid_mask, outside_participation, lag_sessions) =
            extract_signal_matrix(&sig_bound, "opt.optimize")?;

        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let symbols = alfars_lab::execution::t2_weights::resolve_symbols(&lab, &instruments)
            .map_err(lab_err)?;
        let research_cutoff = match cutoff_override {
            Some(ts) => ts,
            None => lab.epoch_snapshot().map(|(ts, _)| ts).ok_or_else(|| {
                PyValueError::new_err(
                    "opt.optimize requires cutoff (call lab.set_cutoff(...) or pass cutoff=)",
                )
            })?,
        };
        let eff_bytes = resolve_budget_bytes(&lab, max_task_allocation_bytes) as u64;
        let eff_threads = max_threads.or_else(|| lab.budget_max_threads());

        let init_w: Option<Vec<f64>> = match initial_weights {
            Some(obj) if !obj.is_none() => {
                if is_mapping_or_series(obj) && obj.cast::<PyDict>().is_err() {
                    let d = PyDict::new(py);
                    for entry in obj.call_method0("items")?.try_iter()? {
                        let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
                        d.set_item(k.str()?.to_string(), v.extract::<f64>()?)?;
                    }
                    Some(extract_initial_weights(
                        d.as_any(),
                        &symbols,
                        unknown_initial_policy,
                    )?)
                } else {
                    Some(extract_initial_weights(
                        obj,
                        &symbols,
                        unknown_initial_policy,
                    )?)
                }
            }
            _ => None,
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
        let res = alfars_lab::modeling::research_opt::run_research_opt(
            &mut lab,
            &sig_in,
            &eff_spec.inner,
            &eff_spec.extras,
            win_range,
            at_date,
            init_w.as_deref(),
            research_cutoff,
            eff_bytes,
            eff_threads,
        )
        .map_err(|error| match error {
            LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
            other => lab_err(other),
        })?;
        Ok(Bound::new(py, PyOptResult { inner: res })?
            .into_any()
            .unbind())
    }

    /// Closed-loop optimizer backtest or sealed controlled replay (`lab.opt.backtest`).
    ///
    /// Supports `lot_rounding="floor"|"nearest"|"greedy_topup"` and causal publish-delay stress
    /// (`extra_lag_sessions >= 0`) forwarded directly to the backtest engine (`AF-103`).
    #[pyo3(signature = (
        research,
        start=None,
        end=None,
        max_task_allocation_bytes=None,
        *,
        spec=None,
        execution="vwap",
        fee=None,
        slippage=None,
        buy_fee=None,
        sell_fee=None,
        buy_slippage=None,
        sell_slippage=None,
        fee_schedule=None,
        booksize=1.0,
        tradable=true,
        limit_rule="auto",
        lot_size=None,
        slippage_model="flat",
        impact_bps=0.0,
        adv_floor=100.0,
        adv_field=None,
        min_trade_delta=0.0,
        cutoff=None,
        max_threads=None,
        cache_dir=None,
        lot_rounding=OptArg::Unset,
        extra_lag_sessions=OptArg::Unset,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method exposes closed-loop backtest and controlled replay parameters"
    )]
    fn backtest(
        &self,
        py: Python<'_>,
        research: &Bound<'_, PyAny>,
        start: Option<&Bound<'_, PyAny>>,
        end: Option<&Bound<'_, PyAny>>,
        max_task_allocation_bytes: Option<usize>,
        spec: Option<&Bound<'_, PyAny>>,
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
        limit_rule: &str,
        lot_size: Option<usize>,
        slippage_model: &str,
        impact_bps: f64,
        adv_floor: f64,
        adv_field: Option<String>,
        min_trade_delta: f64,
        cutoff: Option<&Bound<'_, PyAny>>,
        max_threads: Option<usize>,
        cache_dir: Option<PathBuf>,
        lot_rounding: OptArg<Option<String>>,
        extra_lag_sessions: OptArg<i64>,
    ) -> PyResult<Py<PyAny>> {
        let has_spec = spec.is_some_and(|s| !s.is_none());

        if research
            .extract::<PyRef<'_, crate::pipeline::PyLivePrediction>>()
            .is_ok()
        {
            return Err(crate::LookaheadError::new_err(
                "lab.opt.backtest rejects LivePrediction (lag_sessions == 0); live next-session predictions cannot be used for historical backtesting (AF-058)",
            ));
        }

        let eff_bytes = {
            let lab_ref = self.lab.borrow(py);
            let lab = checked_lab(&lab_ref.inner)?;
            resolve_budget_bytes(&lab, max_task_allocation_bytes) as u64
        };

        let win_tuple: Option<Bound<'_, PyTuple>> = match (start, end) {
            (Some(s), Some(e)) if !s.is_none() && !e.is_none() => Some(PyTuple::new(py, [s, e])?),
            (None, None) => None,
            (Some(s), None) if s.is_none() => None,
            (None, Some(e)) if e.is_none() => None,
            (Some(s), Some(e)) if s.is_none() && e.is_none() => None,
            _ => {
                return Err(PyValueError::new_err(
                    "pass both start and end (or omit both)",
                ));
            }
        };

        let eff_lot_rounding: OptArg<String> = match lot_rounding {
            OptArg::Set(Some(s)) => OptArg::Set(s),
            _ => OptArg::Unset,
        };

        let lab_ref = self.lab.borrow(py);
        if research.extract::<PyRef<'_, PyOptResult>>().is_ok() {
            let res = backtest_impl(
                py,
                BacktestArgs {
                    lab_ref: &lab_ref,
                    target: research,
                    dates: None,
                    codes: None,
                    optimizer: None,
                    exec: None,
                    window: win_tuple.as_ref().map(|t| t.as_any()),
                    top_k: None,
                    top_hold: None,
                    rebalance_every: 1,
                    warmup: 1,
                    min_score: None,
                    fallback: None,
                    tier: OptArg::Unset,
                    mode: "auto",
                    execution: OptArg::Set(execution.to_string()),
                    fee: OptArg::Set(fee),
                    slippage: OptArg::Set(slippage),
                    buy_fee: OptArg::Set(buy_fee),
                    sell_fee: OptArg::Set(sell_fee),
                    buy_slippage: OptArg::Set(buy_slippage),
                    sell_slippage: OptArg::Set(sell_slippage),
                    fee_schedule: OptArg::Set(fee_schedule.map(str::to_string)),
                    booksize: OptArg::Set(booksize),
                    sizing: OptArg::Set(Some("nav".to_string())),
                    allow_cash: OptArg::Set(true),
                    tradable: OptArg::Set(tradable),
                    limit_rule: OptArg::Set(limit_rule.to_string()),
                    lot_size: OptArg::Set(lot_size),
                    slippage_model: OptArg::Set(slippage_model.to_string()),
                    impact_bps: OptArg::Set(impact_bps),
                    adv_floor: OptArg::Set(adv_floor),
                    adv_field: OptArg::Set(adv_field),
                    min_trade_delta: OptArg::Unset,
                    outside_participation: None,
                    universe: None,
                    cutoff,
                    max_bytes: Some(eff_bytes),
                    max_threads,
                    cache_dir,
                    lot_rounding: eff_lot_rounding,
                    extra_lag_sessions,
                    contract_multiplier: OptArg::Unset,
                    min_commission: OptArg::Unset,
                },
            )?;
            return Ok(res.into_any().unbind());
        }

        let is_signal = research.extract::<PyRef<'_, PyFactor>>().is_ok()
            || research.extract::<PyRef<'_, PyStratPreview>>().is_ok()
            || research
                .extract::<PyRef<'_, PyStratLinearResearch>>()
                .is_ok()
            || research.extract::<PyRef<'_, PyStratLgbmResearch>>().is_ok()
            || research
                .extract::<PyRef<'_, PyStratNeuralResearch>>()
                .is_ok()
            || research
                .extract::<PyRef<'_, PyOnlineExpertResult>>()
                .is_ok()
            || research.is_instance_of::<PyString>();
        if !is_signal {
            return Err(PyTypeError::new_err(
                "Opt replay requires a Factor, StratPreview, StratLinearResearch, \
                 StratLgbmResearch, OnlineExpertResult, OptResult, or Expr str",
            ));
        }

        let default_opt_spec: Option<Bound<'_, PyAny>> = if !has_spec {
            let max_w = 0.10f64.into_pyobject(py)?.into_any();
            let sp = PyBookSpec::new(
                "kkt",
                "long_only",
                None,
                "none",
                10.0,
                "none",
                60,
                20,
                60.0,
                0.10,
                1.0,
                1e-4,
                0.0,
                0.0,
                Some(&max_w),
                None,
                None,
                None,
                None,
                0.10,
                None,
                false,
                None,
                None,
                false,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                0.0,
                None,
                1,
                None,
                None,
                None,
                1.0,
                "force_exit",
                1e-9,
                200,
            )?;
            Some(Bound::new(py, sp)?.into_any())
        } else {
            None
        };
        let opt_arg = if has_spec {
            spec
        } else {
            default_opt_spec.as_ref()
        };

        let res = backtest_impl(
            py,
            BacktestArgs {
                lab_ref: &lab_ref,
                target: research,
                dates: None,
                codes: None,
                optimizer: opt_arg,
                exec: None,
                window: win_tuple.as_ref().map(|t| t.as_any()),
                top_k: None,
                top_hold: None,
                rebalance_every: 1,
                warmup: 1,
                min_score: None,
                fallback: None,
                tier: OptArg::Unset,
                mode: "auto",
                execution: OptArg::Set(execution.to_string()),
                fee: OptArg::Set(fee),
                slippage: OptArg::Set(slippage),
                buy_fee: OptArg::Set(buy_fee),
                sell_fee: OptArg::Set(sell_fee),
                buy_slippage: OptArg::Set(buy_slippage),
                sell_slippage: OptArg::Set(sell_slippage),
                fee_schedule: OptArg::Set(fee_schedule.map(str::to_string)),
                booksize: OptArg::Set(booksize),
                sizing: OptArg::Set(Some("nav".to_string())),
                allow_cash: OptArg::Unset,
                tradable: OptArg::Set(tradable),
                limit_rule: OptArg::Set(limit_rule.to_string()),
                lot_size: OptArg::Set(lot_size),
                slippage_model: OptArg::Set(slippage_model.to_string()),
                impact_bps: OptArg::Set(impact_bps),
                adv_floor: OptArg::Set(adv_floor),
                adv_field: OptArg::Set(adv_field),
                min_trade_delta: OptArg::Set(min_trade_delta),
                outside_participation: None,
                universe: None,
                cutoff,
                max_bytes: Some(eff_bytes),
                max_threads,
                cache_dir,
                lot_rounding: eff_lot_rounding,
                extra_lag_sessions,
                contract_multiplier: OptArg::Unset,
                min_commission: OptArg::Unset,
            },
        )?;
        Ok(res.into_any().unbind())
    }

    fn __repr__(_slf: &Bound<'_, Self>) -> &'static str {
        "OptNS()"
    }
}
