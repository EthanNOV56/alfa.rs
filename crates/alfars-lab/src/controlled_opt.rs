//! CR-150: sealed-score controlled T2 replay, Strat A-30.
use super::*;
use alfars_book::{ClarabelSolverDeclaration, LongOnlyControls};
#[cfg(test)]
use alfars_book::{
    LongOnlyControlInput, NeutralityInputs, solve_long_only_controls,
    solve_long_only_controls_with_pins,
};
use alfars_core::time::{ResearchCtx, Timestamp, VisibilityCtx};
#[cfg(test)]
use alfars_data::legacy::research::{BenchmarkUniverseSnapshot, DailyReturnSnapshot};
use alfars_executor::serial_matrix::{
    ControlledChunkBudget, ControlledChunkInput, ControlledMatrixSession,
};
#[cfg(test)]
use alfars_executor::serial_matrix::{ControlledMatrixTrace, SerialMatrixOutput};
#[cfg(test)]
use alfars_risk::{CovarianceView, PureStylePortfolioReport};
use alfars_risk::{DailyStyleDeclaration, LedoitWolfDeclaration, RiskService};

#[cfg(test)]
#[path = "controlled_opt_tests.rs"]
mod tests;

#[path = "controlled_opt_full_period.rs"]
pub(super) mod full_period;
#[path = "controlled_opt_stream.rs"]
#[cfg(test)]
mod stream;

#[cfg(test)]
struct RiskDay<C = CovarianceView> {
    benchmark_pins: bool,
    universe: BenchmarkUniverseSnapshot,
    pure: PureStylePortfolioReport,
    returns: DailyReturnSnapshot,
    covariance: C,
}

fn controls() -> LongOnlyControls {
    LongOnlyControls {
        max_position: 0.05,
        one_way_turnover_limit: 0.10,
        industry_active_bound: 0.02,
        style_active_bound: 0.10,
        risk_aversion: 1.0,
        position_tracking_penalty: 0.1,
        turnover_penalty: 0.0,
        solver: ClarabelSolverDeclaration {
            tolerance: 1e-8,
            max_iterations: 500,
        },
    }
}

#[cfg(test)]
fn risk_days(
    env: &mut crate::scheduler::LabDataEnv,
    context: ResearchCtx,
    universe: &alfars_data::legacy::research::universe::UniverseDefinition,
    dates: &[TradingDate],
    axis: &[u64],
    cap: usize,
) -> Result<(Vec<RiskDay>, usize), LabError> {
    let times: Vec<_> = dates
        .iter()
        .map(|d| Timestamp::from_micros(d.days() * 86_400_000_000 + 3_600_000_000))
        .collect();
    let declaration = DailyStyleDeclaration {
        verified_suspensions: true,
        ..Default::default()
    };
    // Covariance, return masks, pure holdings, cloned universe and serialization
    // reserve coexist with the leased history, one projected input and solver.
    let reserve = dates
        .len()
        .checked_mul(axis.len() * axis.len() * 16 + axis.len() * 60 * 24 + axis.len() * 8192 + 64)
        .ok_or_else(|| resource("Opt Risk reserve overflow"))?;
    let grant = cap
        .checked_sub(reserve)
        .ok_or_else(|| resource("Opt Risk owners exceed cap"))?;
    let history = env
        .env
        .daily_style_history(
            &env.pool,
            &VisibilityCtx::Research(context),
            universe,
            &times,
            declaration
                .history_sessions()
                .map_err(|e| invalid(e.to_string()))?,
            true,
            grant,
        )
        .map_err(|e| invalid(e.to_string()))?;
    let slice_grant = grant
        .checked_sub(history.retained_budget())
        .ok_or_else(|| resource("Opt history exceeds cap"))?;
    let mut days = Vec::with_capacity(dates.len());
    for (row, date) in dates.iter().enumerate() {
        let input = history
            .input(row, slice_grant)
            .map_err(|e| invalid(e.to_string()))?;
        if input.benchmark_universe().benchmark().asset_keys() != axis {
            return Err(invalid(format!("Opt Risk membership differs on {date:?}")));
        }
        let returns = input
            .daily_returns(60, 60, slice_grant)
            .map_err(|e| invalid(e.to_string()))?;
        let covariance = RiskService::new()
            .ledoit_wolf_covariance(
                &LedoitWolfDeclaration {
                    lookback_sessions: 60,
                    minimum_observations: 60,
                },
                &returns,
                input.at(),
            )
            .map_err(|e| invalid(e.to_string()))?;
        let pure = RiskService::new()
            .pure_style_portfolios(&input, &declaration, slice_grant)
            .map_err(|e| invalid(e.to_string()))?;
        days.push(RiskDay {
            benchmark_pins: false,
            universe: input.benchmark_universe().clone(),
            pure,
            returns,
            covariance,
        });
        if (row + 1) % 10 == 0 || row + 1 == dates.len() {
            eprintln!("OPT_RISK_PREPARED {}/{}", row + 1, dates.len());
        }
    }
    Ok((days, grant))
}

#[cfg(test)]
fn effective_prices(
    close: &VersionedPanelInput,
    execution: &VersionedPanelInput,
    whole_day: &[bool],
    assets: usize,
    first: usize,
) -> Result<(Vec<f64>, Vec<f64>), LabError> {
    let raw_close = close
        .core
        .channel_values(0)
        .map_err(|e| invalid(e.to_string()))?;
    let raw_execution = execution
        .core
        .channel_values(0)
        .map_err(|e| invalid(e.to_string()))?;
    let cm = close
        .core
        .channel_missing(0)
        .map_err(|e| invalid(e.to_string()))?;
    let xm = execution
        .core
        .channel_missing(0)
        .map_err(|e| invalid(e.to_string()))?;
    let mut c = raw_close.to_vec();
    let mut x = raw_execution.to_vec();
    if whole_day.len() != c.len() {
        return Err(invalid("execution suspension axes differ"));
    }
    for j in 0..c.len() {
        if cm[j].is_some() {
            c[j] = if whole_day[j] && j >= assets {
                c[j - assets]
            } else {
                f64::NAN
            };
        }
        if xm[j].is_some() {
            x[j] = if whole_day[j] && j >= assets {
                c[j - assets]
            } else {
                f64::NAN
            };
        }
        if j >= first * assets
            && (!c[j].is_finite() || c[j] <= 0.0 || !x[j].is_finite() || x[j] <= 0.0)
        {
            return Err(invalid(format!(
                "nonpositive/nonfinite execution price at cell {j}"
            )));
        }
    }
    Ok((c[first * assets..].to_vec(), x[first * assets..].to_vec()))
}

#[cfg(test)]
fn pure_style_pnl(days: &[RiskDay], close: &[f64], assets: usize) -> (Vec<f64>, Vec<f64>) {
    let mut pnl = vec![0.0; (days.len() + 1) * 7];
    let mut cumulative = pnl.clone();
    for (row, day) in days.iter().enumerate() {
        let t = row + 1;
        for k in 0..7 {
            pnl[t * 7 + k] = (0..assets)
                .map(|i| {
                    day.pure.weights()[i * 7 + k]
                        * (close[t * assets + i] / close[(t - 1) * assets + i] - 1.0)
                })
                .sum();
            cumulative[t * 7 + k] = cumulative[(t - 1) * 7 + k] + pnl[t * 7 + k];
        }
    }
    (pnl, cumulative)
}

// The arguments are the already validated native origin, exact market axes and
// Data owners; no external arrays can reach this crate-private boundary.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn replay(
    env: &mut crate::scheduler::LabDataEnv,
    context: ResearchCtx,
    research: &ResearchScoreView<'_>,
    first: usize,
    dates: &[TradingDate],
    instruments: &[alfars_core::ids::InstrumentId],
    columns: &[Option<usize>],
    close: &VersionedPanelInput,
    execution: &VersionedPanelInput,
    tradable: &[TradableState],
    benchmark: &alfars_data::legacy::research::ResearchIndexClose,
    cost: &alfars_executor::MatrixCostDecl,
    selection: &serde_json::Value,
    cap: usize,
    retained: usize,
) -> Result<StratResearchBacktest, LabError> {
    let n = dates.len();
    let m = instruments.len();
    let axis: Vec<_> = instruments.iter().map(|v| v.as_u64()).collect();
    let source = &research.origin.coverage.source;
    let (as_of, _) = crate::scheduler::research_panel_query(context)?;
    let grant = cap
        .checked_sub(retained)
        .ok_or_else(|| resource("Opt score/market owners exceed cap"))?;
    let symbols = instruments
        .iter()
        .map(|id| {
            env.env
                .symbol_ids
                .get(&id.as_u64())
                .cloned()
                .ok_or_else(|| invalid("Opt instrument has no authentic symbol"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let support = env
        .env
        .daily_style_suspensions(source, close.core.dates(), &symbols, as_of, grant)
        .map_err(|e| invalid(e.to_string()))?;
    let grant = grant
        .checked_sub(support.retained_bytes())
        .ok_or_else(|| resource("retained execution suspension owner exceeds cap"))?;
    // Additional effective price planes, ranks, aggregate traces and report
    // assembly coexist with Risk. Bound these at the unchanged public axes.
    if n > 253 || m > 500 {
        return Err(resource("bounded controlled Opt axes exceeded"));
    }
    let price_workspace = close
        .core
        .dates()
        .len()
        .checked_mul(m)
        .and_then(|v| v.checked_mul(4 * size_of::<f64>()))
        .and_then(|v| v.checked_add(64 * 1024 * 1024))
        .ok_or_else(|| resource("Opt price workspace overflow"))?;
    let grant = grant
        .checked_sub(price_workspace)
        .ok_or_else(|| resource("Opt replay/report workspace exceeds cap"))?;
    let price_first = close
        .core
        .dates()
        .iter()
        .position(|d| *d == dates[0])
        .ok_or_else(|| invalid("Opt anchor absent from seeded prices"))?;
    let (close_values, execution_values) =
        effective_prices(close, execution, &support.whole_day, m, price_first)?;
    let mut target_positions = Vec::with_capacity((n - 1) * m);
    for row in first..first + n - 1 {
        let scores = columns
            .iter()
            .map(|column| {
                let i = column.ok_or_else(|| invalid("Opt member absent from model columns"))?;
                let cell = row * research.signal.instruments.len() + i;
                if research.missing[cell].is_some() {
                    return Err(invalid(format!("Opt missing score at {row}/{i}")));
                }
                Ok(research.values[cell])
            })
            .collect::<Result<Vec<_>, LabError>>()?;
        target_positions.extend(score_positions(&scores)?);
    }
    let grant = grant
        .checked_sub(stream::report_reserve(n - 1, m)?)
        .ok_or_else(|| resource("Opt result and staged report owners exceed cap"))?;
    let times: Vec<_> = dates[1..]
        .iter()
        .map(|d| Timestamp::from_micros(d.days() * 86_400_000_000 + 3_600_000_000))
        .collect();
    let declaration = DailyStyleDeclaration {
        verified_suspensions: true,
        ..Default::default()
    };
    let history = env
        .env
        .daily_style_history(
            &env.pool,
            &VisibilityCtx::Research(context),
            &research.origin.coverage.universe,
            &times,
            declaration
                .history_sessions()
                .map_err(|e| invalid(e.to_string()))?,
            true,
            grant,
        )
        .map_err(|e| invalid(e.to_string()))?;
    let solve_grant = grant
        .checked_sub(history.retained_budget())
        .ok_or_else(|| resource("Opt leased history exceeds cap"))?;
    let price_owner = format!(
        "{}:{}",
        close.version.fingerprint, execution.version.fingerprint
    );
    let stream::StreamOutput {
        kernel,
        trace,
        diagnostics,
        pure_pnl,
        pure_cumulative,
        style_names,
    } = stream::run_compact(
        ControlledChunkInput {
            dates,
            asset_keys: &axis,
            price_owner: &price_owner,
            close: &close_values,
            execution_price: &execution_values,
            tradable_state: tradable,
            share_exchange: None,
        },
        &target_positions,
        cost,
        solve_grant,
        &mut |t, row_grant| {
            let input_grant = row_grant
                .checked_sub(stream::compact_covariance_workspace(m)?)
                .ok_or_else(|| resource("Opt Risk projection exceeds cap"))?;
            let input = history
                .input(t - 1, input_grant)
                .map_err(|e| invalid(e.to_string()))?;
            stream::prepare_compact_with_pins(&input, &axis, &declaration, row_grant)
        },
    )?;
    let controls = controls();
    let mut nav = vec![1.0; n];
    let mut gross_nav = vec![1.0; n];
    let commission: Vec<_> = trace
        .buy_notional
        .iter()
        .zip(&trace.sell_notional)
        .map(|(b, s)| b * cost.buy_fee + s * cost.sell_fee)
        .collect();
    let slippage: Vec<_> = trace
        .buy_notional
        .iter()
        .zip(&trace.sell_notional)
        .map(|(b, s)| b * cost.buy_slippage + s * cost.sell_slippage)
        .collect();
    for t in 1..n {
        nav[t] = nav[t - 1] * (1.0 + kernel.ret[t]);
        let gross_return =
            if trace.opening_value[t] < alfars_executor::serial_matrix::DEFAULT_EPSILON {
                0.0
            } else {
                trace.gross_pnl[t] / trace.opening_value[t]
            };
        gross_nav[t] = gross_nav[t - 1] * (1.0 + gross_return);
    }
    if nav
        .iter()
        .chain(&gross_nav)
        .chain(&pure_pnl)
        .chain(&pure_cumulative)
        .any(|v| !v.is_finite())
    {
        return Err(invalid("nonfinite Opt report"));
    }
    let benchmark_nav: Vec<_> = benchmark
        .close
        .iter()
        .map(|v| v / benchmark.close[0])
        .collect();
    let excess: Vec<_> = nav.iter().zip(&benchmark_nav).map(|(s, b)| s - b).collect();
    let mut peak = 1.0_f64;
    let mut max_drawdown = 0.0_f64;
    for v in &nav {
        peak = peak.max(*v);
        max_drawdown = max_drawdown.min(v / peak - 1.0);
    }
    let summary = serde_json::json!({
        "scope":"bounded retrospective long-only controlled T2 research; not a funded account",
        "selection":selection, "selection_origin":research.origin.selection.origin_name(),
        "selected_factors":research.origin.selection.count(), "booksize":1.0,
        "return_convention":"compound daily T2 returns; costs excluded from sizing capital",
        "position_conversion":"same-date five-quantile top +1 / bottom -1 equal sleeves; no additional lag", "cost":cost,
        "missing_style_policy":"benchmark-pins-source-or-history-v1",
        "controls":{"max_position":controls.max_position,"one_way_turnover_limit":controls.one_way_turnover_limit,
            "industry_active_bound":controls.industry_active_bound,"style_active_bound":controls.style_active_bound,
            "risk_aversion":controls.risk_aversion,"position_tracking_penalty":controls.position_tracking_penalty,"turnover_penalty":controls.turnover_penalty},
        "benchmark":benchmark, "strategy_total_return":nav[n-1]-1.0,
        "benchmark_total_return":benchmark_nav[n-1]-1.0,"cumulative_excess":excess[n-1],"max_drawdown":max_drawdown,
        "symbols":symbols,"asset_keys":axis,"diagnostics":diagnostics,"trace":trace,
        "pure_style_daily_pnl":pure_pnl,"pure_style_cumulative_pnl":pure_cumulative,
        "pure_style_names":style_names,
        "pure_style_convention":"frictionless close-to-close unit-exposure additive PnL; no executable NAV",
        "model_refits":research.refit_count,"factor_benchmark":research.benchmark_summary,
        "close_source":close.version.fingerprint,"execution_source":execution.version.fingerprint,
        "suspension_source":support.fingerprint(),
        "price_parent_dates":close.core.dates().iter().map(|d| d.days()).collect::<Vec<_>>(),
        "price_slice_start":price_first,
    });
    Ok(StratResearchBacktest {
        dates: dates.to_vec(),
        net_pnl: kernel.pnl,
        gross_pnl: trace.gross_pnl,
        commission,
        slippage,
        turnover: kernel.turnover,
        nav,
        gross_nav,
        benchmark_nav,
        excess,
        summary,
    })
}
