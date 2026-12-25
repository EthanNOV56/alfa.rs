//! Date-slice resolution, causal rebalance scheduling, full-period research
//! optimization (`run_research_opt`), and closed-loop drifted-weight account
//! backtesting (`run_closed_loop_opt_backtest`).

use std::time::Instant;

use alfars_book::prep::{
    DisqualifiedPolicy, PortfolioMode, RebalanceHysteresisInput, apply_off_rebalance_hard_exits,
    drift_weights_causal, effective_max_weights, should_rebalance_hysteresis,
};
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, Timestamp, TradingDate};
use alfars_executor::{
    NavAccountConfig, RebalanceSchedule, resolve_daily_costs, run_nav_account_closed_loop,
};
use alfars_risk::cov::masked::count_finite_returns_in_window;
use rayon::prelude::*;

use super::cov_dispatch::SectionAdmmWarmStart;
use super::solve::{
    PreparedOptContext, SingleDateSolveOutput, compute_row_group_max, prepare_opt_context,
    solve_single_date,
};
use super::spec::{
    ClosedLoopBacktestResult, OptDiagnostics, OptSummary, ResearchCovModel, ResearchOptExtras,
    ResearchOptResult, ResearchOptSolver, ResearchOptSpec, ResearchSignalInput,
    parse_rebalance_anchor_date,
};
use crate::Sha256Hasher;
use crate::error::LabError;
use crate::execution::t2_weights::{
    ExplicitRebalance, ExplicitWeightsReport, ExplicitWeightsRequest, check_lookahead,
    decode_states, format_ymd, load_optional_adv_plane, load_or_build_market,
    select_execution_prices, summarize_backtest,
};
use crate::parallel::Workers;
use crate::session::AlfarsLab;

fn resolve_date_slice(
    dates: &[TradingDate],
    window: Option<DateRange>,
    at: Option<Date>,
) -> Result<(usize, usize), LabError> {
    if dates.is_empty() {
        return Err(LabError::Internal("Opt signal has no dates".into()));
    }
    if let Some(target_day) = at {
        let target_td = TradingDate::from(target_day);
        let idx = dates.iter().position(|&d| d == target_td).ok_or_else(|| {
            LabError::Internal(format!(
                "requested optimization date {} not found in signal dates",
                format_ymd(target_day)
            ))
        })?;
        return Ok((idx, idx));
    }
    if let Some(win) = window {
        let win_start = TradingDate::from(win.start());
        let win_end = TradingDate::from(win.end());
        let start = dates
            .iter()
            .position(|&d| d >= win_start)
            .ok_or_else(|| LabError::Internal("Opt window contains no trading sessions".into()))?;
        let end = dates
            .iter()
            .rposition(|&d| d <= win_end)
            .ok_or_else(|| LabError::Internal("Opt window contains no trading sessions".into()))?;
        if start > end {
            return Err(LabError::Internal(
                "Opt window contains no trading sessions".into(),
            ));
        }
        return Ok((start, end));
    }
    Ok((0, dates.len() - 1))
}

fn build_opt_summary(diag: &OptDiagnostics, n_instruments: usize, elapsed_ms: f64) -> OptSummary {
    let n_dates = diag.dates.len();
    let solved_indices: Vec<usize> = diag
        .solver_status
        .iter()
        .enumerate()
        .filter_map(|(i, s)| (s == "solved" || s == "almost_solved").then_some(i))
        .collect();
    let active_indices: Vec<usize> = diag
        .solver_status
        .iter()
        .enumerate()
        .filter_map(|(i, s)| (s != "warmup" && s != "failed").then_some(i))
        .collect();

    // AF-096: avg_daily_turnover_1way averages over all finite trading sessions in the
    // optimization window (matching np.nanmean(diagnostics["turnover_1way"]) and BacktestResult),
    // while avg_rebalance_turnover_1way reports the solved-rebalance-day-only mean separately.
    let mut all_to_sum = 0.0_f64;
    let mut all_to_cnt = 0usize;
    let mut max_to = 0.0_f64;
    for &t in &diag.turnover_1way {
        if t.is_finite() {
            all_to_sum += t;
            all_to_cnt += 1;
            if t > max_to {
                max_to = t;
            }
        }
    }
    let avg_to = if all_to_cnt > 0 {
        all_to_sum / (all_to_cnt as f64)
    } else {
        0.0
    };
    let avg_reb_to = if !solved_indices.is_empty() {
        solved_indices
            .iter()
            .filter_map(|&i| diag.turnover_1way.get(i).copied())
            .filter(|v| v.is_finite())
            .sum::<f64>()
            / (solved_indices.len() as f64)
    } else {
        0.0
    };
    let hold_indices = if active_indices.is_empty() {
        &solved_indices
    } else {
        &active_indices
    };
    let avg_hold = if !hold_indices.is_empty() {
        hold_indices
            .iter()
            .filter_map(|&i| diag.n_holdings.get(i).copied())
            .map(|h| h as f64)
            .sum::<f64>()
            / (hold_indices.len() as f64)
    } else {
        0.0
    };
    let max_grp = diag
        .max_group_weight
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let infeasible_days = diag
        .solver_status
        .iter()
        .filter(|s| s.as_str() == "failed")
        .count();
    OptSummary {
        avg_daily_turnover_1way: avg_to,
        avg_rebalance_turnover_1way: avg_reb_to,
        max_daily_turnover_1way: max_to,
        avg_holdings: avg_hold,
        max_group_weight: max_grp,
        infeasible_days,
        elapsed_ms,
        n_dates,
        n_instruments,
    }
}

fn opt_result_fingerprint(
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    values: &[f64],
    spec: &ResearchOptSpec,
) -> String {
    let mut h = Sha256Hasher::new();
    h.update(b"alfars.research-opt-result.v1\0");
    if let Ok(spec_json) = serde_json::to_vec(spec) {
        h.update((spec_json.len() as u64).to_le_bytes());
        h.update(spec_json);
    }
    for d in dates {
        h.update(d.days().to_le_bytes());
    }
    for id in instruments {
        h.update(id.as_u64().to_le_bytes());
    }
    for v in values {
        h.update(v.to_bits().to_le_bytes());
    }
    h.finalize_hex()
}

pub(crate) fn resolve_rebalance_anchor_from_dates(
    dates: &[TradingDate],
    spec: &ResearchOptSpec,
) -> Option<usize> {
    if spec.rebalance_every <= 1 {
        return None;
    }
    if let Some(ref anchor_str) = spec.rebalance_anchor
        && let Ok(nd) = parse_rebalance_anchor_date(anchor_str)
    {
        let epoch_days = (nd - chrono::DateTime::UNIX_EPOCH.date_naive()).num_days();
        if let Ok(days_u32) = u32::try_from(epoch_days) {
            let anchor_td = TradingDate::from(Date::from_days(days_u32));
            if let Some(idx) = dates.iter().position(|&d| d >= anchor_td) {
                return Some(idx);
            }
        }
    }
    None
}

fn resolve_rebalance_anchor_idx(
    dates: &[TradingDate],
    signal: &ResearchSignalInput,
    start_idx: usize,
    end_idx: usize,
    spec: &ResearchOptSpec,
) -> Option<usize> {
    if spec.rebalance_every <= 1 {
        return None;
    }
    if let Some(idx) = resolve_rebalance_anchor_from_dates(dates, spec) {
        return Some(idx);
    }
    let n = signal.instruments.len();
    for t in start_idx..=end_idx {
        let off = t * n;
        let has_sig =
            (0..n).any(|i| signal.valid_mask[off + i] && signal.values[off + i].is_finite());
        if has_sig {
            return Some(t);
        }
    }
    Some(start_idx)
}

#[inline]
pub(crate) fn is_rebalance_day(
    t: usize,
    anchor_idx: Option<usize>,
    spec: &ResearchOptSpec,
) -> bool {
    if spec.rebalance_every <= 1 {
        return true;
    }
    let Some(anchor) = anchor_idx else {
        return true;
    };
    t.abs_diff(anchor) % spec.rebalance_every == 0
}

fn drift_ctx_weights_causal(
    h_prev: &[f64],
    t: usize,
    n: usize,
    ctx: &PreparedOptContext,
    mode: PortfolioMode,
) -> Vec<f64> {
    let prev_ret_row = if t > 0 {
        let off = (t - 1) * n;
        ctx.returns_plane
            .as_deref()
            .and_then(|rets| rets.get(off..off + n))
    } else {
        None
    };
    drift_weights_causal(h_prev, prev_ret_row, mode)
}

fn apply_ctx_off_rebalance_hard_exits(
    t: usize,
    n: usize,
    ctx: &PreparedOptContext,
    spec: &ResearchOptSpec,
    h_prev: &[f64],
    can_sell: Option<&[bool]>,
) -> (Vec<f64>, bool) {
    let row_off = t * n;
    let vol_ubs = effective_max_weights(
        n,
        spec.max_weight,
        ctx.max_w_plane
            .as_deref()
            .and_then(|p| p.get(row_off..row_off + n)),
        ctx.adv_plane
            .as_deref()
            .and_then(|p| p.get(row_off..row_off + n)),
        spec.aum,
        spec.adv_cap_frac,
    );
    let mask_row = ctx
        .mask
        .as_deref()
        .and_then(|m| m.get(row_off..row_off + n));
    apply_off_rebalance_hard_exits(
        h_prev,
        &vol_ubs,
        mask_row,
        spec.disqualified_policy,
        can_sell,
    )
}

fn canonicalize_symbol_order_2d(
    instruments: &[InstrumentId],
    symbols: &[String],
    values: &[f64],
    n_dates: usize,
) -> (Vec<InstrumentId>, Vec<String>, Vec<f64>) {
    let n = symbols.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| symbols[a].cmp(&symbols[b]));
    if order.iter().enumerate().all(|(idx, &pos)| idx == pos) {
        return (instruments.to_vec(), symbols.to_vec(), values.to_vec());
    }
    let sorted_insts: Vec<InstrumentId> = order.iter().map(|&i| instruments[i]).collect();
    let sorted_syms: Vec<String> = order.iter().map(|&i| symbols[i].clone()).collect();
    let mut sorted_vals = vec![0.0_f64; n_dates * n];
    for t in 0..n_dates {
        let src_off = t * n;
        let dst_off = t * n;
        for (new_j, &old_j) in order.iter().enumerate() {
            sorted_vals[dst_off + new_j] = values[src_off + old_j];
        }
    }
    (sorted_insts, sorted_syms, sorted_vals)
}

/// Check whether no previously eligible asset becomes ineligible on a later solved rebalance day.
/// When true (together with zero initial holdings, zero turnover coupling, and `ForceExit`),
/// `prepare_section` produces the exact same active/pinned split under `h_prev = 0` as serial
/// execution, so all rebalance dates are provably independent and bit-for-bit parallelizable.
fn rebalance_eligibility_never_drops(
    rebalance_dates: &[usize],
    signal: &ResearchSignalInput,
    ctx: &PreparedOptContext,
    spec: &ResearchOptSpec,
    n: usize,
) -> bool {
    let eff_min_obs = spec.cov_min_obs.max(2);
    let mut ever_eligible = vec![false; n];
    let mut cur_elig = vec![false; n];
    for &t in rebalance_dates {
        let row_off = t * n;
        let Some(sig_row) = signal.values.get(row_off..row_off + n) else {
            return false;
        };
        let Some(val_row) = signal.valid_mask.get(row_off..row_off + n) else {
            return false;
        };
        let mut any_elig = false;
        for i in 0..n {
            let mask_ok = ctx
                .mask
                .as_ref()
                .is_none_or(|m| m.get(row_off + i).copied().unwrap_or(false));
            let ok = mask_ok && val_row[i] && sig_row[i].is_finite();
            cur_elig[i] = ok;
            if ok {
                any_elig = true;
            }
        }
        if !any_elig {
            continue;
        }
        if spec.covariance != ResearchCovModel::None {
            let Some(rets) = ctx.returns_plane.as_ref() else {
                return false;
            };
            let cov_win_end = t;
            let cov_win_start = t.saturating_sub(spec.cov_lookback).max(1).min(cov_win_end);
            let counts = count_finite_returns_in_window(rets, n, cov_win_start..cov_win_end);
            any_elig = false;
            for (e, &cnt) in cur_elig.iter_mut().zip(&counts) {
                if cnt < eff_min_obs {
                    *e = false;
                } else if *e {
                    any_elig = true;
                }
            }
            if !any_elig {
                continue;
            }
        }
        for (prev, &cur) in ever_eligible.iter_mut().zip(&cur_elig) {
            if *prev && !cur {
                return false;
            }
            *prev |= cur;
        }
    }
    true
}

/// Standalone decoupled multi-date or single-date research optimization (`lab.opt.optimize`).
#[allow(
    clippy::too_many_arguments,
    reason = "research optimization and closed-loop backtest runner bind session, signal, spec, extras, and date window"
)]
pub fn run_research_opt(
    lab: &mut AlfarsLab,
    signal: &ResearchSignalInput,
    spec: &ResearchOptSpec,
    extras: &ResearchOptExtras,
    window: Option<DateRange>,
    at: Option<Date>,
    initial_weights: Option<&[f64]>,
    cutoff: Timestamp,
    max_bytes: u64,
    max_threads: Option<usize>,
) -> Result<ResearchOptResult, LabError> {
    let t0 = Instant::now();
    spec.validate_with_extras(extras)?;
    if signal.lag_sessions != 1 {
        return Err(LabError::Lookahead {
            detail: format!(
                "lab.opt.optimize requires lag_sessions == 1, got {}",
                signal.lag_sessions
            ),
        });
    }
    let (start_idx, end_idx) = resolve_date_slice(&signal.dates, window, at)?;
    let end_civil = Date::try_from(signal.dates[end_idx])
        .map_err(|e| LabError::Internal(format!("opt end date out of range: {e}")))?;
    check_lookahead(end_civil, cutoff)?;

    let n = signal.instruments.len();
    if let Some(iw) = initial_weights
        && iw.len() != n
    {
        return Err(LabError::Internal(format!(
            "initial_weights length {} != n_instruments ({n})",
            iw.len()
        )));
    }

    let ctx = prepare_opt_context(lab, signal, spec, extras, cutoff, max_bytes, max_threads)?;

    let out_len = end_idx - start_idx + 1;
    let allow_cov_warmup = at.is_none() && out_len > 1;
    let mut out_dates = Vec::with_capacity(out_len);
    let mut out_values = Vec::with_capacity(out_len * n);
    let mut diag = OptDiagnostics {
        dates: Vec::with_capacity(out_len),
        n_holdings: Vec::with_capacity(out_len),
        turnover_1way: Vec::with_capacity(out_len),
        turnover_2way: Vec::with_capacity(out_len),
        cash_weight: Vec::with_capacity(out_len),
        max_weight: Vec::with_capacity(out_len),
        min_pos_weight: Vec::with_capacity(out_len),
        max_group_weight: Vec::with_capacity(out_len),
        solver_status: Vec::with_capacity(out_len),
        max_constraint_residual: Vec::with_capacity(out_len),
    };

    let mut h_prev = initial_weights.map_or_else(|| vec![0.0_f64; n], |w| w.to_vec());
    let anchor_idx = resolve_rebalance_anchor_idx(&signal.dates, signal, start_idx, end_idx, spec);
    let use_drift_trigger =
        spec.drift_band.is_some_and(|db| db > 0.0) || spec.max_hold_days.is_some();
    let mut has_rebalanced = false;
    let mut days_since_rebalance: usize = 0;
    let mut prev_eligible = vec![false; n];

    // When rebalance dates have zero path-dependent coupling (no turnover penalty/cap, no drift
    // hysteresis, no deployment ramp, ForceExit, and no held asset dropping out of eligibility),
    // solve all rebalance dates in parallel across Rayon workers respecting `max_threads`.
    let rebalance_dates: Vec<usize> = if !use_drift_trigger {
        (start_idx..=end_idx)
            .filter(|&t| is_rebalance_day(t, anchor_idx, spec))
            .collect()
    } else {
        Vec::new()
    };
    let can_parallelize_rebalances = !use_drift_trigger
        && spec.solver != ResearchOptSolver::Admm
        && rebalance_dates.len() >= 2
        && spec.turnover_l1 == 0.0
        && spec.turnover_l2 == 0.0
        && spec.max_turnover_1way.is_none()
        && spec.disqualified_policy == DisqualifiedPolicy::ForceExit
        && (spec.mode != PortfolioMode::LongOnly
            || (ctx.target_sum_by_t.is_none()
                && spec.ramp_daily_deploy >= spec.effective_target_sum()))
        && h_prev.iter().all(|v| v.abs() <= 1e-9)
        && (spec.covariance == ResearchCovModel::None || ctx.returns_plane.is_some())
        && rebalance_eligibility_never_drops(&rebalance_dates, signal, &ctx, spec, n);

    let mut precomputed_rebalances: Vec<Option<SingleDateSolveOutput>> =
        if can_parallelize_rebalances {
            let eff_threads = max_threads.or_else(|| lab.budget_max_threads());
            let workers = Workers::resolve(eff_threads, true)?.capped(rebalance_dates.len());
            if workers.count() > 1 {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(workers.count())
                    .build()
                    .map_err(|e| LabError::ResourceLimit {
                        detail: format!("research_opt thread pool: {e}"),
                    })?;
                let zero_h = vec![0.0_f64; n];
                let solved: Vec<(usize, SingleDateSolveOutput)> = pool.install(|| {
                    rebalance_dates
                        .par_iter()
                        .map(|&t| {
                            let d = signal.dates.get(t).copied().ok_or_else(|| {
                                LabError::Internal("opt date index out of bounds".into())
                            })?;
                            let d_str = Date::try_from(d)
                                .map(format_ymd)
                                .unwrap_or_else(|_| format!("day-{}", d.days()));
                            let sol = solve_single_date(
                                t,
                                &d_str,
                                signal,
                                &ctx,
                                spec,
                                &zero_h,
                                None,
                                None,
                                allow_cov_warmup,
                                None,
                            )?;
                            Ok((t, sol))
                        })
                        .collect::<Result<Vec<_>, LabError>>()
                })?;
                let mut slots: Vec<Option<SingleDateSolveOutput>> =
                    (0..out_len).map(|_| None).collect();
                for (t, sol) in solved {
                    slots[t - start_idx] = Some(sol);
                }
                slots
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

    let mut admm_ws = SectionAdmmWarmStart::default();
    for t in start_idx..=end_idx {
        let d = signal
            .dates
            .get(t)
            .copied()
            .ok_or_else(|| LabError::Internal("opt date index out of bounds".into()))?;
        let d_str = Date::try_from(d)
            .map(format_ymd)
            .unwrap_or_else(|_| format!("day-{}", d.days()));
        let (w_t, status, max_res) = if !use_drift_trigger {
            if is_rebalance_day(t, anchor_idx, spec) {
                let sol = if let Some(pre) = precomputed_rebalances
                    .get_mut(t - start_idx)
                    .and_then(Option::take)
                {
                    pre
                } else {
                    solve_single_date(
                        t,
                        &d_str,
                        signal,
                        &ctx,
                        spec,
                        &h_prev,
                        None,
                        None,
                        allow_cov_warmup,
                        (spec.solver == ResearchOptSolver::Admm).then_some(&mut admm_ws),
                    )?
                };
                if matches!(sol.status.as_str(), "skipped_no_signal" | "warmup_cov") {
                    (h_prev.clone(), sol.status, sol.max_residual)
                } else {
                    (sol.weights, sol.status, sol.max_residual)
                }
            } else {
                let drifted = if t > start_idx {
                    drift_ctx_weights_causal(&h_prev, t, n, &ctx, spec.mode)
                } else {
                    h_prev.clone()
                };
                let (w_off, changed) =
                    apply_ctx_off_rebalance_hard_exits(t, n, &ctx, spec, &drifted, None);
                let st = if changed {
                    "hard_exit_off_cadence".to_string()
                } else {
                    "hold_off_cadence".to_string()
                };
                (w_off, st, 0.0)
            }
        } else {
            if has_rebalanced {
                days_since_rebalance = days_since_rebalance.saturating_add(1);
            }
            let drifted = if t > start_idx {
                drift_ctx_weights_causal(&h_prev, t, n, &ctx, spec.mode)
            } else {
                h_prev.clone()
            };
            if !is_rebalance_day(t, anchor_idx, spec) {
                let (w_off, changed) =
                    apply_ctx_off_rebalance_hard_exits(t, n, &ctx, spec, &drifted, None);
                let st = if changed {
                    "hard_exit_off_cadence".to_string()
                } else {
                    "hold_off_cadence".to_string()
                };
                (w_off, st, 0.0)
            } else {
                let sol = solve_single_date(
                    t,
                    &d_str,
                    signal,
                    &ctx,
                    spec,
                    &drifted,
                    None,
                    None,
                    allow_cov_warmup,
                    (spec.solver == ResearchOptSolver::Admm).then_some(&mut admm_ws),
                )?;
                if matches!(
                    sol.status.as_str(),
                    "warmup_cov" | "no_eligible" | "skipped_no_signal" | "skipped_empty"
                ) {
                    (sol.weights, sol.status, sol.max_residual)
                } else {
                    let should_rebalance = should_rebalance_hysteresis(&RebalanceHysteresisInput {
                        candidate_weights: &sol.weights,
                        reference_weights: &drifted,
                        has_rebalanced,
                        prev_eligible: &prev_eligible,
                        cur_eligible: &sol.eligible_mask,
                        drift_band: spec.drift_band,
                        max_hold_days: spec.max_hold_days,
                        days_since_rebalance,
                    });
                    if should_rebalance {
                        has_rebalanced = true;
                        days_since_rebalance = 0;
                        prev_eligible = sol.eligible_mask;
                        (sol.weights, sol.status, sol.max_residual)
                    } else {
                        let (w_off, changed) =
                            apply_ctx_off_rebalance_hard_exits(t, n, &ctx, spec, &drifted, None);
                        let st = if changed {
                            "hard_exit_off_cadence".to_string()
                        } else {
                            "hold_off_cadence".to_string()
                        };
                        (w_off, st, 0.0)
                    }
                }
            }
        };

        let to2: f64 = w_t.iter().zip(&h_prev).map(|(a, b)| (a - b).abs()).sum();
        let to1 = 0.5 * to2;
        let mut n_hold = 0usize;
        let mut max_w = 0.0_f64;
        let mut min_pos = f64::INFINITY;
        let mut sum_w = 0.0_f64;
        for &wt in &w_t {
            sum_w += wt;
            if wt.abs() > 1e-8 {
                n_hold += 1;
                max_w = max_w.max(wt.abs());
                min_pos = min_pos.min(wt.abs());
            }
        }
        let cash_w = match spec.mode {
            PortfolioMode::LongOnly => (1.0 - sum_w).max(0.0),
            PortfolioMode::MarketNeutral | PortfolioMode::Signed => 0.0,
        };
        let max_grp = compute_row_group_max(&w_t, t, n, &ctx);

        out_dates.push(d);
        out_values.extend_from_slice(&w_t);
        diag.dates.push(d_str);
        diag.n_holdings.push(n_hold);
        diag.turnover_1way.push(to1);
        diag.turnover_2way.push(to2);
        diag.cash_weight.push(cash_w);
        diag.max_weight.push(max_w);
        diag.min_pos_weight
            .push(if n_hold > 0 { min_pos } else { f64::NAN });
        diag.max_group_weight.push(max_grp);
        diag.solver_status.push(status);
        diag.max_constraint_residual.push(max_res);

        h_prev = w_t;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let summary = build_opt_summary(&diag, n, elapsed_ms);
    let (canon_insts, canon_syms, canon_vals) = canonicalize_symbol_order_2d(
        &signal.instruments,
        &signal.symbols,
        &out_values,
        out_dates.len(),
    );
    let fingerprint = opt_result_fingerprint(&out_dates, &canon_insts, &canon_vals, spec);

    Ok(ResearchOptResult {
        dates: out_dates,
        instruments: canon_insts,
        symbols: canon_syms,
        values: canon_vals,
        lag_sessions: 1,
        solver: spec.solver.as_str().into(),
        mode: spec.mode.as_str().into(),
        fingerprint,
        diagnostics: diag,
        summary,
    })
}

/// Closed-loop drifted-weight optimization + explicit account execution (`lab.backtest(sig, optimizer=spec)`
/// and `lab.opt.backtest(sig, ...)`).
#[allow(
    clippy::too_many_arguments,
    reason = "research optimization and closed-loop backtest runner bind session, signal, spec, extras, and date window"
)]
pub fn run_closed_loop_opt_backtest(
    lab: &mut AlfarsLab,
    signal: &ResearchSignalInput,
    spec: &ResearchOptSpec,
    extras: &ResearchOptExtras,
    window: Option<DateRange>,
    mut base_req: ExplicitWeightsRequest,
    min_trade_delta: f64,
) -> Result<ClosedLoopBacktestResult, LabError> {
    let t0 = Instant::now();
    spec.validate_with_extras(extras)?;
    if spec.mode != PortfolioMode::LongOnly {
        return Err(LabError::Internal(
            "closed-loop account backtest currently supports mode='long_only'; use standalone lab.opt.optimize(..., mode='market_neutral'|'signed') -> lab.backtest(opt_res) for signed portfolios"
                .into(),
        ));
    }
    if signal.lag_sessions != 1 {
        return Err(LabError::Lookahead {
            detail: format!(
                "closed-loop opt backtest requires lag_sessions == 1, got {}",
                signal.lag_sessions
            ),
        });
    }
    let (start_idx, end_idx) = resolve_date_slice(&signal.dates, window, None)?;
    let end_date = signal
        .dates
        .get(end_idx)
        .ok_or_else(|| LabError::Internal("end_idx out of bounds".into()))?;
    let end_civil = Date::try_from(*end_date)
        .map_err(|e| LabError::Internal(format!("opt backtest end date out of range: {e}")))?;
    check_lookahead(end_civil, base_req.research_cutoff)?;

    let n_assets = signal.instruments.len();
    let slice_dates = signal
        .dates
        .get(start_idx..=end_idx)
        .ok_or_else(|| LabError::Internal("date slice out of bounds".into()))?
        .to_vec();
    let n_dates = slice_dates.len();
    if n_dates < 2 {
        return Err(LabError::Internal(
            "closed-loop opt backtest requires at least 2 trading sessions".into(),
        ));
    }

    // Prepare strictly t-1 lagged opt context over full signal history (preserves lookback!).
    let ctx = prepare_opt_context(
        lab,
        signal,
        spec,
        extras,
        base_req.research_cutoff,
        base_req.max_task_allocation_bytes,
        base_req.max_threads,
    )?;

    // Build/load market panel over the backtest window using the exact same market loader as t2_weights.
    base_req.dates = slice_dates.clone();
    base_req.instruments = signal.instruments.clone();
    base_req.symbols = signal.symbols.clone();
    if let Some(ref out_p) = signal.outside_participation {
        let start_cell = start_idx.saturating_mul(n_assets);
        let end_cell = (end_idx + 1).saturating_mul(n_assets);
        base_req.outside_participation = Some(
            out_p
                .get(start_cell..end_cell)
                .ok_or_else(|| {
                    LabError::Internal("outside_participation slice out of bounds".into())
                })?
                .to_vec(),
        );
    }
    let caller_bytes = (signal.values.len() as u64) * 8;
    let (_mk, market, _hit) = load_or_build_market(lab, &base_req, caller_bytes)?;
    let adv_plane = load_optional_adv_plane(lab, &base_req)?;
    let states = decode_states(&market.states)?;
    let exec_prices = select_execution_prices(&market, base_req.execution);
    let daily_costs = resolve_daily_costs(&slice_dates, &base_req.cost, base_req.fee_schedule);

    let extra_lag = base_req.extra_lag_sessions;
    let warmup_days: usize = if start_idx == 0 { 1 } else { 0 };
    let eff_warmup_days = warmup_days.saturating_add(extra_lag).min(n_dates);
    let schedule = match base_req.rebalance {
        ExplicitRebalance::Daily => RebalanceSchedule::Daily,
        ExplicitRebalance::Sparse { threshold } => RebalanceSchedule::Sparse { threshold },
    };
    let nav_cfg = NavAccountConfig {
        booksize: base_req.booksize,
        schedule,
        warmup_days: eff_warmup_days,
        allow_cash: true,
        allow_short: matches!(
            spec.mode,
            PortfolioMode::MarketNeutral | PortfolioMode::Signed
        ),
        lot_size: base_req.lot_size,
        lot_rounding: base_req.lot_rounding,
        slippage_model: base_req.slippage_model,
        min_trade_delta,
        contract_multipliers: base_req.contract_multipliers.clone(),
        min_commission: base_req.min_commission,
        buy_commission_rate: base_req.buy_commission_rate,
        sell_commission_rate: base_req.sell_commission_rate,
        ..Default::default()
    };

    let mut diag = OptDiagnostics {
        dates: slice_dates
            .iter()
            .map(|&d| {
                Date::try_from(d)
                    .map(format_ymd)
                    .unwrap_or_else(|_| format!("day-{}", d.days()))
            })
            .collect(),
        n_holdings: vec![0; n_dates],
        turnover_1way: vec![0.0; n_dates],
        turnover_2way: vec![0.0; n_dates],
        cash_weight: vec![1.0; n_dates],
        max_weight: vec![0.0; n_dates],
        min_pos_weight: vec![f64::NAN; n_dates],
        max_group_weight: vec![0.0; n_dates],
        solver_status: vec!["warmup".into(); n_dates],
        max_constraint_residual: vec![0.0; n_dates],
    };

    let anchor_idx = resolve_rebalance_anchor_idx(&signal.dates, signal, start_idx, end_idx, spec);
    let use_drift_trigger =
        spec.drift_band.is_some_and(|db| db > 0.0) || spec.max_hold_days.is_some();
    let mut has_rebalanced = false;
    let mut days_since_rebalance: usize = 0;
    let mut prev_eligible = vec![false; n_assets];
    let mut cl_admm_ws = SectionAdmmWarmStart::default();

    let mut decide = |local_t: usize,
                      h_prev: &[f64],
                      can_buy: &[bool],
                      can_sell: &[bool],
                      _tot_eq: f64|
     -> Result<Option<Vec<f64>>, alfars_executor::ExecError> {
        let full_t = start_idx + local_t;
        let Some(sig_t) = full_t.checked_sub(extra_lag) else {
            return Ok(None);
        };
        if use_drift_trigger && has_rebalanced {
            days_since_rebalance = days_since_rebalance.saturating_add(1);
        }
        if !is_rebalance_day(sig_t, anchor_idx, spec) {
            let (w_off, changed) = apply_ctx_off_rebalance_hard_exits(
                sig_t,
                n_assets,
                &ctx,
                spec,
                h_prev,
                Some(can_sell),
            );
            if changed {
                if let Some(slot) = diag.solver_status.get_mut(local_t) {
                    *slot = "hard_exit_off_cadence".to_string();
                }
                if let Some(slot) = diag.max_constraint_residual.get_mut(local_t) {
                    *slot = 0.0;
                }
                return Ok(Some(w_off));
            }
            if let Some(slot) = diag.solver_status.get_mut(local_t) {
                *slot = "hold_off_cadence".to_string();
            }
            if let Some(slot) = diag.max_constraint_residual.get_mut(local_t) {
                *slot = 0.0;
            }
            return Ok(None);
        }
        let d_str = diag.dates.get(local_t).map_or("", String::as_str);
        let sol = solve_single_date(
            sig_t,
            d_str,
            signal,
            &ctx,
            spec,
            h_prev,
            Some(can_buy),
            Some(can_sell),
            true,
            (spec.solver == ResearchOptSolver::Admm).then_some(&mut cl_admm_ws),
        )
        .map_err(|e| alfars_executor::ExecError::Internal(format!("{e:?}")))?;
        if !use_drift_trigger
            || matches!(
                sol.status.as_str(),
                "warmup_cov" | "no_eligible" | "skipped_no_signal" | "skipped_empty"
            )
        {
            if let Some(slot) = diag.solver_status.get_mut(local_t) {
                *slot = sol.status;
            }
            if let Some(slot) = diag.max_constraint_residual.get_mut(local_t) {
                *slot = sol.max_residual;
            }
            return Ok(Some(sol.weights));
        }

        let should_rebalance = should_rebalance_hysteresis(&RebalanceHysteresisInput {
            candidate_weights: &sol.weights,
            reference_weights: h_prev,
            has_rebalanced,
            prev_eligible: &prev_eligible,
            cur_eligible: &sol.eligible_mask,
            drift_band: spec.drift_band,
            max_hold_days: spec.max_hold_days,
            days_since_rebalance,
        });
        if should_rebalance {
            has_rebalanced = true;
            days_since_rebalance = 0;
            prev_eligible = sol.eligible_mask;
            if let Some(slot) = diag.solver_status.get_mut(local_t) {
                *slot = sol.status;
            }
            if let Some(slot) = diag.max_constraint_residual.get_mut(local_t) {
                *slot = sol.max_residual;
            }
            Ok(Some(sol.weights))
        } else {
            let (w_off, changed) = apply_ctx_off_rebalance_hard_exits(
                sig_t,
                n_assets,
                &ctx,
                spec,
                h_prev,
                Some(can_sell),
            );
            if changed {
                if let Some(slot) = diag.solver_status.get_mut(local_t) {
                    *slot = "hard_exit_off_cadence".to_string();
                }
                if let Some(slot) = diag.max_constraint_residual.get_mut(local_t) {
                    *slot = 0.0;
                }
                Ok(Some(w_off))
            } else {
                if let Some(slot) = diag.solver_status.get_mut(local_t) {
                    *slot = "hold_off_cadence".to_string();
                }
                if let Some(slot) = diag.max_constraint_residual.get_mut(local_t) {
                    *slot = 0.0;
                }
                Ok(None)
            }
        }
    };

    let nav_out = run_nav_account_closed_loop(
        &market.close,
        exec_prices,
        &states,
        adv_plane.as_deref(),
        n_dates,
        n_assets,
        &base_req.cost,
        daily_costs.as_deref(),
        &nav_cfg,
        &mut decide,
    )
    .map_err(|e| {
        let exec_field =
            crate::execution::t2_weights::explicit_execution_field_name(base_req.execution);
        let enriched = crate::execution::t2_weights::enrich_executor_coords(
            &e.to_string(),
            &slice_dates,
            &signal.symbols,
            exec_field,
        );
        LabError::Internal(format!("closed-loop opt account kernel: {enriched}"))
    })?;

    // Populate EOD realized diagnostics
    diag.n_holdings.copy_from_slice(&nav_out.n_holdings);
    diag.turnover_2way.copy_from_slice(&nav_out.turnover);
    for (dst, &to2) in diag.turnover_1way.iter_mut().zip(&nav_out.turnover) {
        *dst = 0.5 * to2;
    }
    diag.cash_weight.copy_from_slice(&nav_out.cash_ratio);
    for (local_t, w_row) in nav_out.realized_weights.chunks_exact(n_assets).enumerate() {
        let mut max_w = 0.0_f64;
        let mut min_pos = f64::INFINITY;
        for &wt in w_row {
            if wt > 1e-8 {
                max_w = max_w.max(wt);
                min_pos = min_pos.min(wt);
            }
        }
        if let Some(slot) = diag.max_weight.get_mut(local_t) {
            *slot = max_w;
        }
        let n_hold = nav_out.n_holdings.get(local_t).copied().unwrap_or(0);
        if let Some(slot) = diag.min_pos_weight.get_mut(local_t) {
            *slot = if n_hold > 0 { min_pos } else { f64::NAN };
        }
        if let Some(slot) = diag.max_group_weight.get_mut(local_t) {
            *slot = compute_row_group_max(w_row, start_idx + local_t, n_assets, &ctx);
        }
    }

    // Build BacktestSummary using realized weights
    base_req.weights = nav_out.realized_weights.clone();
    let summary = summarize_backtest(
        &base_req,
        eff_warmup_days,
        &nav_out.ret,
        &nav_out.nav,
        &nav_out.turnover,
        true,
    );
    let report = ExplicitWeightsReport {
        schema_version: "explicit-weights-result-v6".into(),
        dates: slice_dates,
        returns: nav_out.ret,
        nav: nav_out.nav,
        pnl: nav_out.pnl,
        turnover: nav_out.turnover,
        summary,
        cache_hit: false,
        turnover_convention: "two_sided".into(),
        cost: Some(nav_out.cost),
        n_holdings: Some(nav_out.n_holdings),
        cash_ratio: Some(nav_out.cash_ratio),
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let opt_summary = build_opt_summary(&diag, n_assets, elapsed_ms);

    Ok(ClosedLoopBacktestResult {
        report,
        symbols: signal.symbols.clone(),
        weights: nav_out.realized_weights,
        opt_diagnostics: diag,
        opt_summary,
    })
}

#[cfg(test)]
mod af153_154_156_tests {
    use std::collections::BTreeMap;

    use super::super::spec::{
        ResearchCovModel, ResearchOptSolver, ResearchOptSpec, RiskBudgetsSpec,
    };
    use super::*;
    use crate::pipeline::live_predict::{LiveOptExtras, solve_live_opt_step_with_extras};
    use alfars_book::{GroupRiskBudgetSpec, group_labels_row_from_ids, resolve_group_risk_budgets};

    #[test]
    fn af153_ewma_spec_parsing_and_validation() {
        assert_eq!(
            ResearchCovModel::parse("ewma").unwrap(),
            ResearchCovModel::Ewma
        );
        assert_eq!(ResearchCovModel::Ewma.as_str(), "ewma");

        let mut spec = ResearchOptSpec {
            solver: ResearchOptSolver::RiskBudget,
            covariance: ResearchCovModel::Ewma,
            ..Default::default()
        };
        assert_eq!(spec.cov_halflife, 60.0);
        assert_eq!(spec.cov_diag_shrink, 0.10);
        assert!(spec.validate().is_ok());

        spec.cov_halflife = 0.0;
        assert!(spec.validate().is_err());
        spec.cov_halflife = -5.0;
        assert!(spec.validate().is_err());
        spec.cov_halflife = f64::NAN;
        assert!(spec.validate().is_err());
        spec.cov_halflife = 30.0;

        spec.cov_diag_shrink = -0.01;
        assert!(spec.validate().is_err());
        spec.cov_diag_shrink = 1.01;
        assert!(spec.validate().is_err());
        spec.cov_diag_shrink = f64::INFINITY;
        assert!(spec.validate().is_err());
        spec.cov_diag_shrink = 0.0;
        assert!(spec.validate().is_ok());
        spec.cov_diag_shrink = 1.0;
        assert!(spec.validate().is_ok());
    }

    #[test]
    fn af154_drift_band_and_max_hold_days_validation() {
        let mut spec = ResearchOptSpec::default();
        spec.drift_band = Some(0.05);
        spec.max_hold_days = Some(20);
        assert!(spec.validate().is_ok());

        spec.drift_band = Some(0.0);
        assert!(spec.validate().is_ok());

        spec.drift_band = Some(-0.01);
        assert!(spec.validate().is_err());
        spec.drift_band = Some(f64::NAN);
        assert!(spec.validate().is_err());
        spec.drift_band = Some(0.05);

        spec.max_hold_days = Some(0);
        assert!(spec.validate().is_err());
    }

    #[test]
    fn af156_group_risk_budget_validation_and_resolution() {
        let mut spec = ResearchOptSpec {
            solver: ResearchOptSolver::RiskBudget,
            covariance: ResearchCovModel::Ewma,
            risk_budgets: Some(RiskBudgetsSpec::EqualGroup),
            ..Default::default()
        };
        // Requires group=
        let err = spec.validate().unwrap_err();
        assert!(
            err.to_string()
                .contains("risk_budgets='equal_group' / group_risk_budgets requires group=")
        );

        // Rejected for ERC / QP / KKT
        spec.group_field = Some("bucket_id".into());
        assert!(spec.validate().is_ok());
        spec.solver = ResearchOptSolver::Erc;
        assert!(spec.validate().is_err());
        spec.solver = ResearchOptSolver::Qp;
        assert!(spec.validate().is_err());
        spec.solver = ResearchOptSolver::Kkt;
        assert!(spec.validate().is_err());

        // GroupMap validation
        spec.solver = ResearchOptSolver::RiskBudget;
        spec.risk_budgets = Some(RiskBudgetsSpec::GroupMap(BTreeMap::from([
            ("1".into(), 0.4),
            ("2".into(), 0.6),
        ])));
        assert!(spec.validate().is_ok());
        spec.group_field = None;
        assert!(spec.validate().is_err());
        spec.group_field = Some("bucket_id".into());

        spec.risk_budgets = Some(RiskBudgetsSpec::GroupMap(BTreeMap::from([
            ("1".into(), -0.1),
            ("2".into(), 0.6),
        ])));
        assert!(spec.validate().is_err());
        spec.risk_budgets = Some(RiskBudgetsSpec::GroupMap(BTreeMap::from([
            ("1".into(), 0.0),
            ("2".into(), 0.0),
        ])));
        assert!(spec.validate().is_err());

        // Resolution: EqualGroup with 3 assets in group "eq", 1 in "bond", 1 missing (-1)
        let labels = vec![
            Some("eq".to_string()),
            Some("eq".to_string()),
            Some("eq".to_string()),
            Some("bond".to_string()),
            None,
        ];
        let b_eq =
            resolve_group_risk_budgets(GroupRiskBudgetSpec::EqualGroup, &[0, 1, 2, 3, 4], &labels)
                .unwrap();
        assert!((b_eq[0] - 1.0 / 6.0).abs() < 1e-12);
        assert!((b_eq[1] - 1.0 / 6.0).abs() < 1e-12);
        assert!((b_eq[2] - 1.0 / 6.0).abs() < 1e-12);
        assert!((b_eq[3] - 0.5).abs() < 1e-12);
        assert_eq!(b_eq[4], 0.0);

        // Resolution: GroupMap with numeric float key normalization & active group renormalization
        let gmap = BTreeMap::from([("1.0".into(), 0.4), ("2".into(), 0.4), ("3".into(), 0.2)]);
        let num_labels = group_labels_row_from_ids(&[1, 1, 2, -1], None, None);
        let b_gm = resolve_group_risk_budgets(
            GroupRiskBudgetSpec::GroupMap(&gmap),
            &[0, 1, 2, 3],
            &num_labels,
        )
        .unwrap();
        // Active groups: "1" (w=0.4) and "2" (w=0.4) -> total_w=0.8 -> 0.5 each -> [0.25, 0.25, 0.5, 0.0]
        assert!((b_gm[0] - 0.25).abs() < 1e-12);
        assert!((b_gm[1] - 0.25).abs() < 1e-12);
        assert!((b_gm[2] - 0.50).abs() < 1e-12);
        assert_eq!(b_gm[3], 0.0);
    }

    #[test]
    fn af153_af156_live_opt_ewma_equal_group_exact_risk_contributions() {
        let t_rows = 60;
        let n = 4; // 3 equities in "eq" + 1 bond in "bond"
        let mut state = 0xAF156_u64;
        let mut next_u = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        let mut rets = vec![0.0_f64; t_rows * n];
        for t in 0..t_rows {
            let mkt = next_u() * 0.02;
            for j in 0..3 {
                rets[t * n + j] = 0.6 * mkt + next_u() * 0.015;
            }
            rets[t * n + 3] = -0.1 * mkt + next_u() * 0.002;
        }
        let symbols = vec![
            "SPY".to_string(),
            "QQQ".to_string(),
            "IWM".to_string(),
            "TLT".to_string(),
        ];
        let group_map = BTreeMap::from([
            ("SPY".to_string(), 1),
            ("QQQ".to_string(), 1),
            ("IWM".to_string(), 1),
            ("TLT".to_string(), 0),
        ]);
        let group_labels = BTreeMap::from([(0, "bond".to_string()), (1, "eq".to_string())]);
        let spec = ResearchOptSpec {
            solver: ResearchOptSolver::RiskBudget,
            mode: PortfolioMode::LongOnly,
            covariance: ResearchCovModel::Ewma,
            cov_lookback: 60,
            cov_min_obs: 20,
            cov_halflife: 30.0,
            cov_diag_shrink: 0.10,
            group_map: Some(group_map),
            group_labels: Some(group_labels),
            risk_budgets: Some(RiskBudgetsSpec::EqualGroup),
            ..Default::default()
        };
        let signal_row = vec![1.0; n];
        let gids = vec![1, 1, 1, 0];
        let extras = LiveOptExtras {
            symbols: Some(symbols.as_slice()),
            ..Default::default()
        };
        let outcome = solve_live_opt_step_with_extras(
            "2025-03-31",
            &[],
            t_rows - 1,
            &signal_row,
            None,
            None,
            None,
            None,
            Some(&gids),
            None,
            None,
            Some(&rets),
            &spec,
            None,
            &extras,
        )
        .unwrap();

        assert_eq!(outcome.solver_status, "solved");
        assert_eq!(outcome.eligible_mask, vec![true; n]);
        assert!((outcome.weights.iter().sum::<f64>() - 1.0).abs() < 1e-8);

        // Verify exact group risk contributions under EWMA covariance: 50% eq, 50% bond!
        let cov =
            alfars_risk::ewma_covariance_pairwise_psd(&rets, t_rows, n, 20, 30.0, 0.10).unwrap();
        let mut sw = vec![0.0; n];
        for i in 0..n {
            for j in 0..n {
                sw[i] += cov[i * n + j] * outcome.weights[j];
            }
        }
        let port_var: f64 = outcome.weights.iter().zip(&sw).map(|(w, s)| w * s).sum();
        let rcs: Vec<f64> = outcome
            .weights
            .iter()
            .zip(&sw)
            .map(|(w, s)| (w * s) / port_var)
            .collect();
        let rc_eq = rcs[0] + rcs[1] + rcs[2];
        let rc_bond = rcs[3];
        assert!(
            (rc_eq - 0.5).abs() < 1e-6,
            "expected eq group RC = 0.5, got {rc_eq}"
        );
        assert!(
            (rc_bond - 0.5).abs() < 1e-6,
            "expected bond group RC = 0.5, got {rc_bond}"
        );
    }
}
