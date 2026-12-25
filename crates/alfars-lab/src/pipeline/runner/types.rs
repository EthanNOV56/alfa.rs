//! Pipeline model/signal output enums, run/live/truncation options & outcomes,
//! Arrow table date-bounds filtering, and backtest window/multiplier helpers.

use std::collections::{BTreeMap, HashMap};

use chrono::NaiveDate;

use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::{Timestamp, TradingDate};
use alfars_strat::LiveRefitMode;

use super::helpers::{
    ExternalFactorPanel, FunnelRow, PipelineBookConfig, RawMatrix, TruncationViolation,
    format_trading_ymd, invalid_arg, naive_date_to_temporal,
};
use crate::data::factor_record::FactorValueRecord;
use crate::error::LabError;
use crate::execution::t2_weights::{ExplicitWeightsReport, resolve_symbols};
use crate::modeling::research_opt::{ResearchOptResult, ResearchSignalInput};
use crate::modeling::{
    OnlineExpertResearchResult, StratLgbmResearch, StratLinearResearch, StratNeuralResearch,
    StratPreview,
};
use crate::pipeline::live_predict::UnknownInitialPolicy;
use crate::pipeline::spec::{BlendSpec, BlendWeights, TruncationAuditReport};
use crate::session::AlfarsLab;

// ---------------------------------------------------------------------------
// 7. Public Pure-Rust `PipelineRunner` Orchestrator (Zero PyO3)
// ---------------------------------------------------------------------------

/// Typed model output produced by `PipelineRunner::run`.
#[derive(Debug)]
pub enum PipelineModelOutput {
    Linear(Box<StratLinearResearch>),
    Lgbm(Box<StratLgbmResearch>),
    OnlineExpert(Box<OnlineExpertResearchResult>),
    Neural(Box<StratNeuralResearch>),
}

impl PipelineModelOutput {
    /// Convert any model output into a lagged (`lag_sessions == 1`) `FactorValueRecord`
    /// carrying strictly OOS inference scores (`include_fitted = false`).
    pub fn to_factor_record(&self, name: Option<&str>) -> Result<FactorValueRecord, LabError> {
        match self {
            Self::Linear(r) => r.to_factor_record(name, false),
            Self::Lgbm(r) => r.to_factor_record(name, false),
            Self::OnlineExpert(r) => r.to_factor_record(name),
            Self::Neural(r) => r.to_factor_record(name, false),
        }
    }

    /// Extract a `ResearchSignalInput` matching `alfars-py::conversions::extract_signal_matrix`.
    pub fn to_research_signal_input(
        &self,
        lab: &AlfarsLab,
    ) -> Result<ResearchSignalInput, LabError> {
        match self {
            Self::Linear(linear) => {
                let s = &linear.baseline().signal;
                let vals = linear.values().to_vec();
                let miss = linear.missing();
                let mask: Vec<bool> = vals
                    .iter()
                    .zip(miss)
                    .map(|(v, m)| m.is_none() && v.is_finite())
                    .collect();
                let outside: Vec<bool> = miss
                    .iter()
                    .map(|m| matches!(m, Some(MissingReason::NotInUniverse)))
                    .collect();
                let symbols = resolve_symbols(lab, &s.instruments).unwrap_or_else(|_| {
                    s.instruments
                        .iter()
                        .map(|id| id.as_u64().to_string())
                        .collect()
                });
                Ok(ResearchSignalInput {
                    dates: s.rows.clone(),
                    instruments: s.instruments.clone(),
                    symbols,
                    values: vals,
                    valid_mask: mask,
                    outside_participation: Some(outside),
                    lag_sessions: linear.baseline().lag_sessions,
                })
            }
            Self::Lgbm(lgbm) => {
                let s = &lgbm.baseline().signal;
                let vals = lgbm.values().to_vec();
                let miss = lgbm.missing();
                let mask: Vec<bool> = vals
                    .iter()
                    .zip(miss)
                    .map(|(v, m)| m.is_none() && v.is_finite())
                    .collect();
                let outside: Vec<bool> = miss
                    .iter()
                    .map(|m| matches!(m, Some(MissingReason::NotInUniverse)))
                    .collect();
                let symbols = resolve_symbols(lab, &s.instruments).unwrap_or_else(|_| {
                    s.instruments
                        .iter()
                        .map(|id| id.as_u64().to_string())
                        .collect()
                });
                Ok(ResearchSignalInput {
                    dates: s.rows.clone(),
                    instruments: s.instruments.clone(),
                    symbols,
                    values: vals,
                    valid_mask: mask,
                    outside_participation: Some(outside),
                    lag_sessions: lgbm.baseline().lag_sessions,
                })
            }
            Self::OnlineExpert(oe) => {
                let rec = oe.to_factor_record(None)?;
                factor_record_to_research_signal_input(lab, &rec)
            }
            Self::Neural(neural) => {
                let s = &neural.baseline().signal;
                let vals = neural.values().to_vec();
                let miss = neural.missing();
                let mask: Vec<bool> = vals
                    .iter()
                    .zip(miss)
                    .map(|(v, m)| m.is_none() && v.is_finite())
                    .collect();
                let outside: Vec<bool> = miss
                    .iter()
                    .map(|m| matches!(m, Some(MissingReason::NotInUniverse)))
                    .collect();
                let symbols = resolve_symbols(lab, &s.instruments).unwrap_or_else(|_| {
                    s.instruments
                        .iter()
                        .map(|id| id.as_u64().to_string())
                        .collect()
                });
                Ok(ResearchSignalInput {
                    dates: s.rows.clone(),
                    instruments: s.instruments.clone(),
                    symbols,
                    values: vals,
                    valid_mask: mask,
                    outside_participation: Some(outside),
                    lag_sessions: neural.baseline().lag_sessions,
                })
            }
        }
    }
}

pub(super) fn factor_record_to_research_signal_input(
    lab: &AlfarsLab,
    factor: &FactorValueRecord,
) -> Result<ResearchSignalInput, LabError> {
    let panel = factor.panel();
    let mut vals = Vec::with_capacity(panel.values.len());
    let mut mask = Vec::with_capacity(panel.values.len());
    let mut outside = Vec::with_capacity(panel.values.len());
    for (v, m) in panel.values.iter().zip(&panel.missing) {
        outside.push(matches!(m, Some(MissingReason::NotInUniverse)));
        match (v, m) {
            (Some(x), None) if x.is_finite() => {
                vals.push(*x);
                mask.push(true);
            }
            _ => {
                vals.push(f64::NAN);
                mask.push(false);
            }
        }
    }
    let symbols = resolve_symbols(lab, factor.instruments()).unwrap_or_else(|_| {
        factor
            .instruments()
            .iter()
            .map(|id| id.as_u64().to_string())
            .collect()
    });
    Ok(ResearchSignalInput {
        dates: factor.dates().to_vec(),
        instruments: factor.instruments().to_vec(),
        symbols,
        values: vals,
        valid_mask: mask,
        outside_participation: Some(outside),
        lag_sessions: factor.lag_sessions(),
    })
}

/// Typed blended/final signal output produced by `PipelineRunner::run`.
#[derive(Debug)]
pub enum PipelineSignalOutput {
    Factor(Box<FactorValueRecord>),
    /// References a single model in `PipelineRunOutcome::models[idx]` without cloning.
    SingleModel(usize),
    Preview(Box<StratPreview>),
}

impl PipelineSignalOutput {
    /// Convert the signal stage into a lagged (`lag_sessions == 1`) `FactorValueRecord`.
    pub fn to_factor_record(
        &self,
        models: &[(String, PipelineModelOutput)],
        name: Option<&str>,
    ) -> Result<FactorValueRecord, LabError> {
        match self {
            Self::Factor(r) => Ok((**r).clone()),
            Self::SingleModel(idx) => {
                let (m_name, m_out) = models
                    .get(*idx)
                    .ok_or_else(|| LabError::Internal("signal model index out of bounds".into()))?;
                m_out.to_factor_record(name.or(Some(m_name.as_str())))
            }
            Self::Preview(r) => r.to_factor_record(name),
        }
    }

    /// Extract a `ResearchSignalInput` matching `alfars-py::conversions::extract_signal_matrix`.
    pub fn to_research_signal_input(
        &self,
        lab: &AlfarsLab,
        models: &[(String, PipelineModelOutput)],
    ) -> Result<ResearchSignalInput, LabError> {
        match self {
            Self::Preview(preview) => {
                let s = &preview.signal;
                let mask: Vec<bool> = s.missing.iter().map(Option::is_none).collect();
                let outside: Vec<bool> = s
                    .missing
                    .iter()
                    .map(|m| matches!(m, Some(MissingReason::NotInUniverse)))
                    .collect();
                let symbols = resolve_symbols(lab, &s.instruments).unwrap_or_else(|_| {
                    s.instruments
                        .iter()
                        .map(|id| id.as_u64().to_string())
                        .collect()
                });
                Ok(ResearchSignalInput {
                    dates: s.rows.clone(),
                    instruments: s.instruments.clone(),
                    symbols,
                    values: s.values.clone(),
                    valid_mask: mask,
                    outside_participation: Some(outside),
                    lag_sessions: preview.lag_sessions,
                })
            }
            Self::SingleModel(idx) => {
                let (_, m_out) = models
                    .get(*idx)
                    .ok_or_else(|| LabError::Internal("signal model index out of bounds".into()))?;
                m_out.to_research_signal_input(lab)
            }
            Self::Factor(factor) => factor_record_to_research_signal_input(lab, factor),
        }
    }

    /// Extract a canonical `RawMatrix` for truncation comparison and parity diagnostics.
    pub fn to_raw_matrix(
        &self,
        lab: &AlfarsLab,
        models: &[(String, PipelineModelOutput)],
    ) -> Result<RawMatrix, LabError> {
        let sig = self.to_research_signal_input(lab, models)?;
        let dates: Vec<String> = sig.dates.iter().map(|d| format_trading_ymd(*d)).collect();
        Ok(RawMatrix {
            dates,
            symbols: sig.symbols,
            values: sig.values,
        })
    }
}

/// Execution options for `PipelineRunner::run`.
#[derive(Clone, Default)]
pub struct PipelineRunOptions {
    pub fit_window: Option<(NaiveDate, NaiveDate)>,
    pub inference_window: Option<(NaiveDate, NaiveDate)>,
    pub optimizer: Option<PipelineBookConfig>,
    pub external_factors: BTreeMap<String, ExternalFactorPanel>,
    pub default_mask: Option<String>,
    pub max_threads: Option<usize>,
    pub run_backtest: bool,
    pub closed_loop_backtest: bool,
    pub precomputed_factors: Option<HashMap<(Option<String>, String), FactorValueRecord>>,
    pub strategy_name_override: Option<String>,
    pub record_trial_ledger: bool,
    pub fingerprint_override: Option<String>,
}

/// Complete pure-Rust output of `PipelineRunner::run`.
#[derive(Debug)]
pub struct PipelineRunOutcome {
    pub factors: Vec<(String, FactorValueRecord)>,
    pub models: Vec<(String, PipelineModelOutput)>,
    pub signal: PipelineSignalOutput,
    pub signal_record: FactorValueRecord,
    pub opt: Option<ResearchOptResult>,
    pub backtest: Option<ExplicitWeightsReport>,
    pub funnel: Vec<FunnelRow>,
    pub fingerprint: String,
    pub elapsed_ms: f64,
}

/// Options for `PipelineRunner::predict_live`.
#[derive(Clone)]
pub struct PipelineLiveOptions {
    pub as_of: Option<NaiveDate>,
    pub fit_window: Option<(NaiveDate, NaiveDate)>,
    pub current_weights_by_symbol: Option<BTreeMap<String, f64>>,
    pub current_weights_canonical: Option<Vec<f64>>,
    pub optimizer: Option<PipelineBookConfig>,
    pub external_factors: BTreeMap<String, ExternalFactorPanel>,
    /// `None` => use `spec.mask` / `default_mask`; `Some(None)` => explicit clear;
    /// `Some(Some(m))` => explicit override.
    pub mask_override: Option<Option<String>>,
    pub default_mask: Option<String>,
    pub refit_mode: LiveRefitMode,
    pub unknown_initial_policy: UnknownInitialPolicy,
    pub max_threads: Option<usize>,
}

impl Default for PipelineLiveOptions {
    fn default() -> Self {
        Self {
            as_of: None,
            fit_window: None,
            current_weights_by_symbol: None,
            current_weights_canonical: None,
            optimizer: None,
            external_factors: BTreeMap::new(),
            mask_override: None,
            default_mask: None,
            refit_mode: LiveRefitMode::AnchoredCadence,
            unknown_initial_policy: UnknownInitialPolicy::Error,
            max_threads: None,
        }
    }
}

/// Options for `PipelineRunner::audit_truncation_table`.
#[derive(Clone, Default)]
pub struct TruncationTableAuditOptions {
    pub fit_window: Option<(NaiveDate, NaiveDate)>,
    pub inference_window: Option<(NaiveDate, NaiveDate)>,
    pub optimizer: Option<PipelineBookConfig>,
    pub external_factors: BTreeMap<String, ExternalFactorPanel>,
    pub default_mask: Option<String>,
    pub extra_universes: Vec<String>,
    pub max_threads: Option<usize>,
    pub physical_date_col: Option<String>,
    pub fingerprint_override: Option<String>,
}

/// Outcome of `PipelineRunner::audit_truncation_table`.
#[derive(Debug, Clone)]
pub struct TruncationAuditOutcome {
    pub report: TruncationAuditReport,
    pub per_key_max_diff: BTreeMap<String, f64>,
    pub first_violation: Option<TruncationViolation>,
}

pub use crate::session::state::filter_table_by_date_bounds;

pub(super) fn resolve_backtest_window_pure(
    dates: &[TradingDate],
    window: Option<(NaiveDate, NaiveDate)>,
    research_cutoff: Timestamp,
) -> Result<Option<(usize, usize)>, LabError> {
    let Some((start_nd, end_nd)) = window else {
        return Ok(None);
    };
    let start_d = naive_date_to_temporal(start_nd)?;
    let end_d = naive_date_to_temporal(end_nd)?;
    if start_d > end_d {
        return Err(invalid_arg(format!(
            "window start ({}) must be <= end ({})",
            start_nd.format("%Y-%m-%d"),
            end_nd.format("%Y-%m-%d")
        )));
    }
    let end_micros = u64::from(end_d.days())
        .checked_mul(86_400_000_000)
        .ok_or_else(|| invalid_arg("window end date overflow"))?;
    if end_micros >= research_cutoff.micros() {
        return Err(LabError::Lookahead {
            detail: format!(
                "backtest window end {} exceeds research cutoff",
                end_nd.format("%Y-%m-%d")
            ),
        });
    }
    let i0 = dates.iter().position(|d| *d >= TradingDate::from(start_d));
    let i1 = dates.iter().rposition(|d| *d <= TradingDate::from(end_d));
    match (i0, i1) {
        (Some(a), Some(b)) if b > a => Ok(Some((a, b))),
        _ => Err(invalid_arg(format!(
            "backtest window ({}, {}) contains fewer than 2 trading dates",
            start_nd.format("%Y-%m-%d"),
            end_nd.format("%Y-%m-%d")
        ))),
    }
}

pub(super) fn resolve_blend_weights_vec(
    blend: &BlendSpec,
    keys: &[String],
) -> Result<Option<Vec<f64>>, LabError> {
    match &blend.weights {
        None => Ok(None),
        Some(BlendWeights::Positional(v)) => Ok(Some(v.clone())),
        Some(BlendWeights::Named(w_map)) => {
            let missing_keys: Vec<&String> = keys
                .iter()
                .filter(|n| !w_map.contains_key(n.as_str()))
                .collect();
            let extra_keys: Vec<&String> = w_map.keys().filter(|k| !keys.contains(*k)).collect();
            if !missing_keys.is_empty() || !extra_keys.is_empty() {
                return Err(invalid_arg(format!(
                    "weights keys must match factor names (missing={missing_keys:?}, extra={extra_keys:?})"
                )));
            }
            Ok(Some(
                keys.iter().filter_map(|n| w_map.get(n).copied()).collect(),
            ))
        }
    }
}

pub(super) fn funnel_row_from_report(stage: String, report: &ExplicitWeightsReport) -> FunnelRow {
    let fin = |v: f64| v.is_finite().then_some(v);
    let net_profit = report
        .nav
        .first()
        .zip(report.nav.last())
        .map(|(&first, &last)| last - first)
        .filter(|v| v.is_finite());
    FunnelRow {
        stage,
        sharpe: fin(report.summary.sharpe),
        ann_return: fin(report.summary.ann_return),
        max_drawdown: fin(report.summary.max_drawdown),
        turnover_1way: fin(report.summary.avg_daily_turnover * 0.5),
        net_profit,
    }
}

pub(super) fn now_rfc3339_utc() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}
