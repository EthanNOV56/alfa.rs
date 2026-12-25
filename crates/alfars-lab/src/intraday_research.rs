//! Exchange-agnostic pure-Rust intraday L2/OFI, cross-impact, and execution-skew
//! research orchestrator (`L3`, zero PyO3, zero hardcoded exchange/vendor schemas).

use std::path::Path;

use alfars_contracts::{IntradayBarAxis, SessionSegment};
use alfars_data::panel::intraday_panel::IntradayBarPanel;
use alfars_diag::regression::r2_oos;
use alfars_executor::intraday::exec_skew::{
    IntradayTakerConfig, IntradayTakerResult, PassiveExecSkewConfig, PassiveExecSkewResult,
    simulate_intraday_taker_bars, simulate_passive_exec_skew,
};
use alfars_expr::kernels::lob_ofi::{
    LobOfiConfig, LobOfiOutput, TradeImbalanceOutput, TradeSide, compute_mlofi_normalized,
    compute_multilevel_ofi_from_view, compute_multilevel_ofi_session,
    compute_trade_imbalance_session,
};
use alfars_strat::cross_impact::{
    CrossImpactConfig, CrossImpactDayPanel, CrossImpactWalkForwardResult,
    run_cross_impact_walkforward,
};
use serde::{Deserialize, Serialize};

use crate::error::LabError;

fn invalid(detail: impl Into<String>) -> LabError {
    LabError::Strat(alfars_strat::StratError::InvalidRequest {
        detail: detail.into(),
    })
}

/// Multi-level OFI and normalized MLOFI output for one symbol on a single trading day.
#[derive(Debug, Clone, PartialEq)]
pub struct IntradaySymbolOfiReport {
    pub symbol: String,
    pub ofi: LobOfiOutput,
    /// Row-major `(n_bars, n_levels_use)` depth-normalized MLOFI matrix.
    pub mlofi: Vec<f64>,
    pub n_levels_use: usize,
}

/// Multi-symbol single-day multi-level OFI + MLOFI report.
#[derive(Debug, Clone, PartialEq)]
pub struct IntradayDayOfiReport {
    pub axis: IntradayBarAxis,
    pub symbols: Vec<String>,
    pub per_symbol: Vec<IntradaySymbolOfiReport>,
}

/// Aggregated walk-forward cross-impact research report paired with pooled `r2_oos`.
#[derive(Debug, Clone)]
pub struct CrossImpactResearchReport {
    pub walkforward: CrossImpactWalkForwardResult,
    /// Pooled out-of-sample `R^2` evaluated via `alfars_diag::regression::r2_oos`
    /// (`zero_benchmark = true` uses zero-return denominator; `false` uses sample mean).
    pub pooled_r2_oos: Option<f64>,
    pub n_oos_obs: usize,
}

/// Exchange-agnostic intraday microstructure research session (`L3`).
///
/// Orchestrates RowGroup-pruned Parquet L2 panel reads (`alfars-data`), session-safe
/// multi-level OFI / MLOFI / trade imbalance kernels (`alfars-expr`), rolling multi-day
/// cross-impact regressions (`alfars-strat` / `alfars-learn`), pooled `r2_oos` evaluation
/// (`alfars-diag`), and causal taker / passive TWAP execution-skew simulations
/// (`alfars-executor`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntradayResearchLab {
    /// Default Parquet RowGroup key column name (e.g. `"symbol"` or `"ts_code"`).
    pub key_column: String,
    /// Default numerical stability floor added to average depth during MLOFI normalization.
    pub default_depth_eps: f64,
}

impl Default for IntradayResearchLab {
    fn default() -> Self {
        Self {
            key_column: "symbol".to_string(),
            default_depth_eps: 1e-6,
        }
    }
}

impl IntradayResearchLab {
    /// Construct a validated [`IntradayResearchLab`].
    pub fn try_new(
        key_column: impl Into<String>,
        default_depth_eps: f64,
    ) -> Result<Self, LabError> {
        let key_column = key_column.into();
        if key_column.trim().is_empty() {
            return Err(invalid("IntradayResearchLab.key_column must be non-empty"));
        }
        if !default_depth_eps.is_finite() || default_depth_eps <= 0.0 {
            return Err(invalid(format!(
                "IntradayResearchLab.default_depth_eps must be finite > 0 (got {default_depth_eps})"
            )));
        }
        Ok(Self {
            key_column,
            default_depth_eps,
        })
    }

    /// Load a single day's multi-symbol L2 bar panel using Footer RowGroup pruning.
    pub fn load_day(
        &self,
        path: &Path,
        symbols: Option<&[&str]>,
        axis_override: Option<IntradayBarAxis>,
    ) -> Result<IntradayBarPanel, LabError> {
        IntradayBarPanel::from_parquet_rg(path, &self.key_column, symbols, axis_override)
            .map_err(|e| LabError::Internal(format!("IntradayResearchLab::load_day: {e}")))
    }

    /// Lookup a symbol's ordinal column index in a loaded [`IntradayBarPanel`].
    #[must_use]
    pub fn symbol_index(&self, panel: &IntradayBarPanel, symbol: &str) -> Option<usize> {
        let _ = &self.key_column;
        panel.symbol_index(symbol)
    }

    /// Compute multi-level OFI and normalized MLOFI across all symbols in `panel`.
    pub fn compute_ofi_day(
        &self,
        panel: &IntradayBarPanel,
        n_levels_use: usize,
        depth_eps: Option<f64>,
        causal_mean_depth: Option<&[f64]>,
    ) -> Result<IntradayDayOfiReport, LabError> {
        let eps = depth_eps.unwrap_or(self.default_depth_eps);
        let n_syms = panel.n_symbols();
        let mut per_symbol = Vec::with_capacity(n_syms);
        for s_idx in 0..n_syms {
            let view = panel.symbol_view(s_idx).ok_or_else(|| {
                LabError::Internal(format!(
                    "IntradayResearchLab::compute_ofi_day missing symbol index {s_idx}"
                ))
            })?;
            let ofi = compute_multilevel_ofi_from_view(&view, eps).map_err(|e| {
                LabError::Internal(format!(
                    "compute_multilevel_ofi_from_view({:?}): {e:?}",
                    panel.symbols()[s_idx]
                ))
            })?;
            let mlofi = compute_mlofi_normalized(
                &ofi.ofi,
                &ofi.avg_depth,
                ofi.axis.n_bars(),
                ofi.n_levels,
                n_levels_use,
                eps,
                causal_mean_depth,
            )
            .map_err(|e| {
                LabError::Internal(format!(
                    "compute_mlofi_normalized({:?}): {e:?}",
                    panel.symbols()[s_idx]
                ))
            })?;
            per_symbol.push(IntradaySymbolOfiReport {
                symbol: panel.symbols()[s_idx].clone(),
                ofi,
                mlofi,
                n_levels_use,
            });
        }
        Ok(IntradayDayOfiReport {
            axis: panel.axis().clone(),
            symbols: panel.symbols().to_vec(),
            per_symbol,
        })
    }

    /// Compute multi-level OFI and normalized MLOFI for one symbol looked up by name.
    pub fn compute_ofi_symbol(
        &self,
        panel: &IntradayBarPanel,
        symbol: &str,
        n_levels_use: usize,
        depth_eps: Option<f64>,
        causal_mean_depth: Option<&[f64]>,
    ) -> Result<IntradaySymbolOfiReport, LabError> {
        let eps = depth_eps.unwrap_or(self.default_depth_eps);
        let view = panel
            .symbol_view_by_name(symbol)
            .ok_or_else(|| invalid(format!("symbol {symbol:?} not found in IntradayBarPanel")))?;
        let ofi = compute_multilevel_ofi_from_view(&view, eps)
            .map_err(|e| LabError::Internal(format!("compute_multilevel_ofi_from_view: {e:?}")))?;
        let mlofi = compute_mlofi_normalized(
            &ofi.ofi,
            &ofi.avg_depth,
            ofi.axis.n_bars(),
            ofi.n_levels,
            n_levels_use,
            eps,
            causal_mean_depth,
        )
        .map_err(|e| LabError::Internal(format!("compute_mlofi_normalized: {e:?}")))?;
        Ok(IntradaySymbolOfiReport {
            symbol: symbol.to_string(),
            ofi,
            mlofi,
            n_levels_use,
        })
    }

    /// Stream a day's RowGroup-per-key Parquet file in bounded symbol chunks, computing
    /// multi-level OFI and MLOFI per symbol without holding the full day in RAM.
    #[allow(
        clippy::too_many_arguments,
        reason = "bounded streaming OFI helper takes file path, symbol filter, chunk size, level count, epsilon, and optional axis override"
    )]
    pub fn stream_day_ofi_chunks(
        &self,
        path: &Path,
        symbols: Option<&[&str]>,
        chunk_size: usize,
        n_levels_use: usize,
        depth_eps: Option<f64>,
        axis_override: Option<IntradayBarAxis>,
    ) -> Result<Vec<IntradaySymbolOfiReport>, LabError> {
        let mut all_reports = Vec::new();
        let mut inner_err: Option<LabError> = None;
        let stream_res = IntradayBarPanel::stream_symbol_chunks(
            path,
            &self.key_column,
            symbols,
            chunk_size,
            axis_override,
            |chunk_panel| match self.compute_ofi_day(&chunk_panel, n_levels_use, depth_eps, None) {
                Ok(day_rep) => {
                    all_reports.extend(day_rep.per_symbol);
                    Ok(())
                }
                Err(err) => {
                    inner_err = Some(err);
                    Err(alfars_data::DataError::Contract {
                        detail: "stream_day_ofi_chunks callback error".into(),
                    })
                }
            },
        );
        if let Some(err) = inner_err {
            return Err(err);
        }
        stream_res.map_err(|e| {
            LabError::Internal(format!("IntradayResearchLab::stream_day_ofi_chunks: {e}"))
        })?;
        Ok(all_reports)
    }

    /// Compute multi-level OFI directly from raw order-book tick slices partitioned by `cfg.segments`.
    pub fn compute_ofi_raw_ticks(
        &self,
        ts_ms: &[u32],
        bid_prices: &[f64],
        bid_vols: &[f64],
        ask_prices: &[f64],
        ask_vols: &[f64],
        cfg: &LobOfiConfig,
    ) -> Result<LobOfiOutput, LabError> {
        let _ = self.default_depth_eps;
        compute_multilevel_ofi_session(ts_ms, bid_prices, bid_vols, ask_prices, ask_vols, cfg)
            .map_err(|e| LabError::Internal(format!("compute_ofi_raw_ticks: {e:?}")))
    }

    /// Compute session-segmented Trade Imbalance (`TI`) and volume from raw trade ticks.
    #[allow(
        clippy::too_many_arguments,
        reason = "raw tick trade imbalance requires parallel timestamp, price, quantity, side slices and session axis parameters"
    )]
    pub fn compute_trade_imbalance(
        &self,
        ts_ms: &[u32],
        prices: &[f64],
        qtys: &[f64],
        sides: &[TradeSide],
        bar_interval_ms: u32,
        segments: &[SessionSegment],
    ) -> Result<TradeImbalanceOutput, LabError> {
        let _ = self.default_depth_eps;
        compute_trade_imbalance_session(ts_ms, prices, qtys, sides, bar_interval_ms, segments)
            .map_err(|e| LabError::Internal(format!("compute_trade_imbalance: {e:?}")))
    }

    /// Run multi-day causal walk-forward cross-impact estimation and evaluate pooled `r2_oos`.
    pub fn run_cross_impact(
        &self,
        days: &[CrossImpactDayPanel<'_>],
        cfg: &CrossImpactConfig,
        zero_benchmark_r2: bool,
    ) -> Result<CrossImpactResearchReport, LabError> {
        let _ = self.default_depth_eps;
        let walkforward = run_cross_impact_walkforward(days, cfg).map_err(LabError::Strat)?;
        let mut y_true = Vec::new();
        let mut y_pred = Vec::new();
        for fit in &walkforward.day_fits {
            for (&yt, &yp) in fit.targets.iter().zip(&fit.predictions) {
                if yt.is_finite() && yp.is_finite() {
                    y_true.push(yt);
                    y_pred.push(yp);
                }
            }
        }
        let n_oos_obs = y_true.len();
        let pooled_r2_oos = if n_oos_obs >= 2 {
            Some(
                r2_oos(&y_true, &y_pred, zero_benchmark_r2)
                    .map_err(|e| LabError::Internal(format!("run_cross_impact r2_oos: {e}")))?,
            )
        } else {
            None
        };
        Ok(CrossImpactResearchReport {
            walkforward,
            pooled_r2_oos,
            n_oos_obs,
        })
    }

    /// Run causal session-segmented intraday taker bar simulation (`alfars-executor`).
    pub fn simulate_taker(
        &self,
        axis: &IntradayBarAxis,
        signals: &[f64],
        bar_returns_bps: &[f64],
        spread_bps: &[f64],
        n_assets: usize,
        cfg: &IntradayTakerConfig,
    ) -> Result<IntradayTakerResult, LabError> {
        let _ = self.default_depth_eps;
        simulate_intraday_taker_bars(axis, signals, bar_returns_bps, spread_bps, n_assets, cfg)
            .map_err(|e| LabError::Internal(format!("simulate_taker: {e}")))
    }

    /// Run causal passive TWAP execution-skew simulation (`alfars-executor`).
    pub fn simulate_passive_skew(
        &self,
        axis: &IntradayBarAxis,
        signals: &[f64],
        bid1_prices: &[f64],
        ask1_prices: &[f64],
        n_assets: usize,
        cfg: &PassiveExecSkewConfig,
    ) -> Result<PassiveExecSkewResult, LabError> {
        let _ = self.default_depth_eps;
        simulate_passive_exec_skew(axis, signals, bid1_prices, ask1_prices, n_assets, cfg)
            .map_err(|e| LabError::Internal(format!("simulate_passive_skew: {e}")))
    }
}
