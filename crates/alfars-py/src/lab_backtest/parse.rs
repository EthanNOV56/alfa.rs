//! Execution, fee, cutoff, lot-rounding, and lag parsers plus typed parameter
//! structs for `lab_backtest`.

use std::path::PathBuf;

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use alfars_core::time::Timestamp;
use alfars_lab::execution::reports::ExecutionSpec;

use crate::conversions::{OptArg, naive_date_to_temporal, normalize_naive_date};
use crate::lab::PyLab;
use crate::reports::PyExecutionSpec;

pub(crate) fn default_fee_for_schedule(fee_schedule: Option<&str>) -> f64 {
    match fee_schedule {
        Some("cn_ashare_pit") => 0.0001,
        Some("cn_cb_pit") => 0.00005,
        _ => 0.0,
    }
}

pub(crate) fn parse_execution(
    execution: &str,
) -> PyResult<alfars_lab::execution::t2_weights::ExplicitExecution> {
    match execution {
        "vwap" => Ok(alfars_lab::execution::t2_weights::ExplicitExecution::Vwap),
        "open" => Ok(alfars_lab::execution::t2_weights::ExplicitExecution::Open),
        "close" => Ok(alfars_lab::execution::t2_weights::ExplicitExecution::Close),
        other => Err(PyValueError::new_err(format!(
            "unknown execution {other:?} (expected 'vwap', 'open', or 'close')"
        ))),
    }
}

pub(super) fn parse_tier(tier: &str) -> PyResult<alfars_lab::execution::t2_weights::ExplicitTier> {
    match tier {
        "t1" | "T1" => Ok(alfars_lab::execution::t2_weights::ExplicitTier::T1),
        "t2" | "T2" => Ok(alfars_lab::execution::t2_weights::ExplicitTier::T2),
        other => Err(PyValueError::new_err(format!(
            "unknown tier {other:?} (expected 't1' or 't2')"
        ))),
    }
}

pub(super) fn parse_mode(mode: &str) -> PyResult<alfars_lab::execution::t2_weights::ExplicitMode> {
    match mode {
        "auto" => Ok(alfars_lab::execution::t2_weights::ExplicitMode::Auto),
        "long_only" => Ok(alfars_lab::execution::t2_weights::ExplicitMode::LongOnly),
        "signed" => Ok(alfars_lab::execution::t2_weights::ExplicitMode::Signed),
        other => Err(PyValueError::new_err(format!(
            "unknown mode {other:?} (expected 'auto', 'long_only', or 'signed')"
        ))),
    }
}

pub(crate) fn parse_opt_cutoff(cutoff: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Timestamp>> {
    match cutoff {
        Some(c) if !c.is_none() => {
            let d = naive_date_to_temporal(normalize_naive_date(c, "cutoff")?)?;
            let micros = u64::from(d.days() + 1)
                .checked_mul(86_400_000_000)
                .ok_or_else(|| PyValueError::new_err("cutoff overflow"))?;
            Ok(Some(Timestamp::from_micros(micros)))
        }
        _ => Ok(None),
    }
}

pub(crate) fn resolve_parsed_cutoff(
    lab: &alfars_lab::AlfarsLab,
    parsed: Option<Timestamp>,
    ctx: &str,
) -> PyResult<Timestamp> {
    match parsed {
        Some(ts) => Ok(ts),
        None => lab.epoch_snapshot().map(|(ts, _)| ts).ok_or_else(|| {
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

pub(super) fn extract_execution_spec(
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

pub(super) fn pick<T>(val: OptArg<T>, default: T) -> T {
    match val {
        OptArg::Unset => default,
        OptArg::Set(v) => v,
    }
}

/// Shared execution, cost, and budget options resolved from `ExecutionSpec` + kwargs.
pub(super) struct ResolvedBacktestExec<'a, 'py> {
    pub(super) cutoff: Option<&'a Bound<'py, PyAny>>,
    pub(super) execution: &'a str,
    pub(super) booksize: f64,
    pub(super) buy_fee: f64,
    pub(super) sell_fee: f64,
    pub(super) buy_slippage: f64,
    pub(super) sell_slippage: f64,
    pub(super) fee_schedule: Option<&'a str>,
    pub(super) tradable: bool,
    pub(super) limit_rule: &'a str,
    pub(super) lot_size: Option<usize>,
    pub(super) lot_rounding: &'a str,
    pub(super) extra_lag_sessions: usize,
    pub(super) slippage_model: &'a str,
    pub(super) impact_bps: f64,
    pub(super) adv_floor: f64,
    pub(super) adv_field: Option<String>,
    pub(super) contract_multiplier: Option<alfars_lab::ContractMultiplierSpec>,
    pub(super) min_commission: f64,
    pub(super) max_bytes: Option<u64>,
    pub(super) max_threads: Option<usize>,
    pub(super) cache_dir: Option<PathBuf>,
    pub(super) window: Option<(String, String)>,
}

/// Typed argument bundle for `backtest_impl`.
pub(crate) struct BacktestArgs<'a, 'py> {
    pub(crate) lab_ref: &'a PyLab,
    pub(crate) target: &'a Bound<'py, PyAny>,
    pub(crate) dates: Option<&'a Bound<'py, PyAny>>,
    pub(crate) codes: Option<&'a Bound<'py, PyAny>>,
    pub(crate) optimizer: Option<&'a Bound<'py, PyAny>>,
    pub(crate) exec: Option<&'a Bound<'py, PyAny>>,
    pub(crate) window: Option<&'a Bound<'py, PyAny>>,
    pub(crate) top_k: Option<usize>,
    pub(crate) top_hold: Option<usize>,
    pub(crate) rebalance_every: usize,
    pub(crate) warmup: usize,
    pub(crate) min_score: Option<f64>,
    pub(crate) fallback: Option<String>,
    pub(crate) tier: OptArg<String>,
    pub(crate) mode: &'a str,
    pub(crate) execution: OptArg<String>,
    pub(crate) fee: OptArg<Option<f64>>,
    pub(crate) slippage: OptArg<Option<f64>>,
    pub(crate) buy_fee: OptArg<Option<f64>>,
    pub(crate) sell_fee: OptArg<Option<f64>>,
    pub(crate) buy_slippage: OptArg<Option<f64>>,
    pub(crate) sell_slippage: OptArg<Option<f64>>,
    pub(crate) fee_schedule: OptArg<Option<String>>,
    pub(crate) booksize: OptArg<f64>,
    pub(crate) sizing: OptArg<Option<String>>,
    pub(crate) allow_cash: OptArg<bool>,
    pub(crate) tradable: OptArg<bool>,
    pub(crate) limit_rule: OptArg<String>,
    pub(crate) lot_size: OptArg<Option<usize>>,
    pub(crate) slippage_model: OptArg<String>,
    pub(crate) impact_bps: OptArg<f64>,
    pub(crate) adv_floor: OptArg<f64>,
    pub(crate) adv_field: OptArg<Option<String>>,
    pub(crate) min_trade_delta: OptArg<f64>,
    pub(crate) outside_participation: Option<&'a Bound<'py, PyAny>>,
    pub(crate) universe: Option<&'a str>,
    pub(crate) cutoff: Option<&'a Bound<'py, PyAny>>,
    pub(crate) max_bytes: Option<u64>,
    pub(crate) max_threads: Option<usize>,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) lot_rounding: OptArg<String>,
    pub(crate) extra_lag_sessions: OptArg<i64>,
    pub(crate) contract_multiplier: OptArg<Option<alfars_lab::ContractMultiplierSpec>>,
    pub(crate) min_commission: OptArg<f64>,
}

/// Typed argument bundle for `benchmark_impl`.
pub(crate) struct BenchmarkArgs<'a, 'py> {
    pub(crate) lab_ref: &'a PyLab,
    pub(crate) mask: OptArg<Option<Py<PyAny>>>,
    pub(crate) method: &'a str,
    pub(crate) weights: Option<&'a Bound<'py, PyAny>>,
    pub(crate) window: Option<&'a Bound<'py, PyAny>>,
    pub(crate) execution: &'a str,
    pub(crate) tradable: bool,
    pub(crate) cutoff: Option<&'a Bound<'py, PyAny>>,
}
