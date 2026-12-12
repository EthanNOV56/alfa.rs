//! Parallel quantile portfolio backtest orchestration (`run_quantile_backtest`,
//! `run_quantile_backtest_many`, `run_quantile_backtest_many_ext`).

use std::collections::BTreeMap;
use std::time::Instant;

use alfars_core::time::TradingDate;
use alfars_diag::ic::{RankIcSummary, summarize_rank_autocorr, summarize_rank_ic_streaming};
use alfars_diag::performance::TRADING_DAYS_PER_YEAR;
use alfars_diag::quantile::{
    DecileGeometryBlock, MR_SLICE_TAG_FULL, MR_SLICE_TAG_IS, MR_SLICE_TAG_OOS, MrBootstrapInput,
    QuantileCoverage, QuantileMinObsPolicy, build_long_only_excess, build_quantile_assignment,
    classify_decile_role, compute_decile_geometry,
};
use alfars_executor::{
    FixedBooksizeAdditive, MatrixCostDecl, NoExecutionReason, RebalanceSchedule, T2SizingMode,
    TradableState, WeightRowState, resolve_daily_costs,
    serial_matrix_signed_factor_writeoff_with_schedule_and_skip, serial_matrix_t2_slice_gross,
};

use super::explicit::{additive_nav, compound_nav};
use super::market::{
    MARKET_FIXED_SLACK_BYTES, decode_states, load_or_build_market, select_execution_prices,
};
use super::quantile_types::{
    CausalOosSummary, QuantileBacktestReport, QuantileBacktestRequest, QuantileBudgetTelemetry,
    QuantileGroupSummary, QuantileTimings, compute_ic_decay_map, empty_decile_geometry,
    empty_group_summary, prepare_shared_long_only_market, probe_market_request, round_secs,
    summarize_compact_group, validate_quantile_request,
};
use super::types::{
    ExplicitExecution, ExplicitRebalance, default_turnover_convention, enrich_executor_coords,
    explicit_execution_field_name, format_trading_ymd,
};
use crate::error::LabError;
use crate::session::{AlfarsLab, CachedMarket};

#[allow(
    clippy::too_many_arguments,
    reason = "quantile backtest runner threads market cache, timings, and thread/memory budgets across parallel decile jobs"
)]
fn run_quantile_backtest_with_market(
    req: &QuantileBacktestRequest,
    market: &CachedMarket,
    market_cache_hit: bool,
    market_load_s: f64,
    retained_pool_bytes: u64,
    max_threads_override: Option<usize>,
) -> Result<QuantileBacktestReport, LabError> {
    use crate::parallel::{ResearchPool, Workers};

    let t_total = Instant::now();
    let (n_dates, n_assets, cells) = validate_quantile_request(req)?;
    if market.open.len() != cells
        || market.close.len() != cells
        || market.vwap.len() != cells
        || market.states.len() != cells
    {
        return Err(LabError::Internal(
            "quantile backtest cached market shape mismatch".into(),
        ));
    }

    let caller_signal_bytes = (req.values.capacity() as u64)
        .saturating_mul(std::mem::size_of::<f64>() as u64)
        .saturating_add(req.valid_mask.capacity() as u64);

    let exec_prices = select_execution_prices(market, req.execution);
    let min_start_t = req.warmup.max(1);
    let eff_max_threads = max_threads_override.or(req.max_threads);
    let execution_str = explicit_execution_field_name(req.execution).to_string();

    // Fast IC-only screening path (AF-014 / AF-097): decoupled completely from quantile
    // `groups` count checks and skips all T2 portfolio jobs.
    if req.ic_only {
        let t_ic = Instant::now();
        let start_t = if req.auto_warmup {
            (min_start_t..n_dates)
                .find(|&t| {
                    let row_off = t * n_assets;
                    (0..n_assets)
                        .filter(|&i| {
                            req.valid_mask[row_off + i] && req.values[row_off + i].is_finite()
                        })
                        .count()
                        >= 2
                })
                .unwrap_or(min_start_t)
        } else {
            min_start_t
        };
        let mut valid_counts: Vec<usize> = (start_t..n_dates)
            .map(|t| {
                let row_off = t * n_assets;
                (0..n_assets)
                    .filter(|&i| req.valid_mask[row_off + i] && req.values[row_off + i].is_finite())
                    .count()
            })
            .collect();
        valid_counts.sort_unstable();
        let n_active = valid_counts.len();
        let median = if n_active == 0 {
            0.0
        } else if n_active % 2 == 1 {
            valid_counts[n_active / 2] as f64
        } else {
            0.5 * ((valid_counts[n_active / 2 - 1] + valid_counts[n_active / 2]) as f64)
        };
        let coverage = QuantileCoverage {
            active_days: n_active,
            valid_min: valid_counts.first().copied().unwrap_or(0),
            valid_median: median,
            valid_max: valid_counts.last().copied().unwrap_or(0),
        };
        let rank_ic_open = summarize_rank_ic_streaming(
            &req.dates,
            &req.values,
            &req.valid_mask,
            &market.open,
            true,
            req.ic_horizon,
            n_dates,
            n_assets,
            start_t,
            req.oos_start,
            req.return_series,
        );
        let rank_ic_vwap = summarize_rank_ic_streaming(
            &req.dates,
            &req.values,
            &req.valid_mask,
            &market.vwap,
            true,
            req.ic_horizon,
            n_dates,
            n_assets,
            start_t,
            req.oos_start,
            req.return_series,
        );
        let rank_ic_close = summarize_rank_ic_streaming(
            &req.dates,
            &req.values,
            &req.valid_mask,
            &market.close,
            false,
            req.ic_horizon,
            n_dates,
            n_assets,
            start_t,
            req.oos_start,
            req.return_series,
        );
        let rank_autocorr = summarize_rank_autocorr(
            &req.dates,
            &req.values,
            &req.valid_mask,
            n_dates,
            n_assets,
            start_t,
            req.rebalance_every,
            req.oos_start,
        );
        let ic_decay = compute_ic_decay_map(
            req,
            market,
            n_dates,
            n_assets,
            start_t,
            &rank_ic_open,
            &rank_ic_vwap,
            &rank_ic_close,
        );
        let rank_ic_s = round_secs(t_ic.elapsed());
        let total_s = round_secs(t_total.elapsed());
        let series_dates = if req.return_series {
            Some(
                req.dates[start_t..]
                    .iter()
                    .map(|d| format_trading_ymd(*d))
                    .collect(),
            )
        } else {
            None
        };
        return Ok(QuantileBacktestReport {
            n_dates_total: n_dates,
            n_instruments: n_assets,
            window_full: [
                format_trading_ymd(req.dates[0]),
                format_trading_ymd(req.dates[n_dates - 1]),
            ],
            window_active: [
                format_trading_ymd(req.dates[start_t]),
                format_trading_ymd(req.dates[n_dates - 1]),
            ],
            effective_warmup: start_t,
            groups: req.groups,
            ic_horizon: req.ic_horizon,
            ic_only: true,
            execution: execution_str,
            turnover_convention: default_turnover_convention(),
            coverage,
            timings: QuantileTimings {
                weights_s: 0.0,
                market_load_s,
                market_cache_hit,
                q1_t2_s: 0.0,
                q2_to_qn_t2_avg_s: 0.0,
                all_groups_t2_s: 0.0,
                ls_net_t2_s: 0.0,
                ls_gross_t2_s: 0.0,
                rank_ic_s,
                total_s,
            },
            budget: QuantileBudgetTelemetry {
                max_bytes: req.max_task_allocation_bytes,
                max_threads_requested: eff_max_threads,
                workers_admitted: 1,
                peak_active_workers: 1,
                retained_pool_bytes,
                shared_bytes: retained_pool_bytes
                    .saturating_add(caller_signal_bytes)
                    .saturating_add(market.bytes()),
                per_job_bytes: 0,
                peak_planned_bytes: retained_pool_bytes
                    .saturating_add(caller_signal_bytes)
                    .saturating_add(market.bytes()),
            },
            deciles: Vec::new(),
            deciles_gross: Vec::new(),
            ew_gross: empty_group_summary(),
            decile_geometry: empty_decile_geometry(req.groups),
            top_minus_bottom_net: empty_group_summary(),
            top_minus_bottom_gross: empty_group_summary(),
            bottom_minus_top_net: None,
            bottom_minus_top_gross: None,
            causal_summary: None,
            rank_ic_open,
            rank_ic_vwap,
            rank_ic_close,
            rank_autocorr,
            ic_decay,
            series_dates,
        });
    }

    let t_w = Instant::now();
    let (assign, coverage) = build_quantile_assignment(
        &req.dates,
        &req.values,
        &req.valid_mask,
        &req.symbols,
        n_dates,
        n_assets,
        req.groups,
        req.rebalance_every,
        min_start_t,
        req.auto_warmup,
        Some((&market.close, exec_prices)),
        req.factor_name.as_deref(),
        req.min_obs_policy,
    )
    .map_err(|e| LabError::Internal(e.to_string()))?;
    let start_t = assign.start_t;
    let weights_s = round_secs(t_w.elapsed());

    // Pre-prepare shared immutable long-only market + signed states ONCE.
    let shared_lo = prepare_shared_long_only_market(&assign, market, &req.symbols, req.execution)?;
    let signed_states = decode_states(&market.states)?;
    let daily_costs = resolve_daily_costs(&req.dates, &req.cost, req.fee_schedule);
    let exec_prices_signed = select_execution_prices(market, req.execution);

    // Exact simultaneous live-set model for the parallel T2 stage:
    //   shared_bytes = retained_pool + participation_cache + caller_signal + cached_market
    //                + shared_lo + signed_states + compact_assignment + fixed_slack
    //   per_job_bytes = 1 dense weight matrix (D*N*8) + T2 kernel scratch
    let cached_market_bytes = market.bytes();
    let shared_lo_bytes = ((shared_lo.close.capacity()
        + shared_lo.exec.capacity()
        + shared_lo.sizing.as_ref().map_or(0, Vec::capacity)) as u64)
        .saturating_mul(std::mem::size_of::<f64>() as u64)
        .saturating_add(
            (shared_lo.states.capacity() as u64)
                .saturating_mul(std::mem::size_of::<TradableState>() as u64),
        );
    let signed_states_bytes = (signed_states.capacity() as u64)
        .saturating_mul(std::mem::size_of::<TradableState>() as u64);
    let date_f64_bytes = (n_dates as u64)
        .checked_mul(std::mem::size_of::<f64>() as u64)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "quantile per-date f64 accounting overflow".into(),
        })?;
    let retained_returns_bytes = (req.groups as u64)
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .and_then(|v| v.checked_mul(date_f64_bytes))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "quantile retained daily returns accounting overflow".into(),
        })?;
    let return_series_nav_bytes = if req.return_series {
        (req.groups as u64)
            .checked_add(1)
            .and_then(|v| v.checked_mul(date_f64_bytes))
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "quantile return_series NAV accounting overflow".into(),
            })?
    } else {
        0
    };
    let mr_scratch_bytes = if req.mr_bootstrap_reps > 0 && req.groups >= 2 {
        (req.mr_bootstrap_reps as u64)
            .checked_add(n_dates as u64)
            .and_then(|v| v.checked_mul((req.groups - 1) as u64))
            .and_then(|v| v.checked_mul(std::mem::size_of::<f64>() as u64))
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "quantile MR bootstrap scratch accounting overflow".into(),
            })?
    } else {
        0
    };
    let shared_bytes = retained_pool_bytes
        .checked_add(caller_signal_bytes)
        .and_then(|v| v.checked_add(cached_market_bytes))
        .and_then(|v| v.checked_add(shared_lo_bytes))
        .and_then(|v| v.checked_add(signed_states_bytes))
        .and_then(|v| v.checked_add(assign.bytes()))
        .and_then(|v| v.checked_add(retained_returns_bytes))
        .and_then(|v| v.checked_add(return_series_nav_bytes))
        .and_then(|v| v.checked_add(mr_scratch_bytes))
        .and_then(|v| v.checked_add(MARKET_FIXED_SLACK_BYTES))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "quantile backtest shared memory accounting overflow".into(),
        })?;
    let weight_matrix_bytes = (cells as u64)
        .checked_mul(std::mem::size_of::<f64>() as u64)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "quantile weight matrix accounting overflow".into(),
        })?;
    let gross_job_scratch_bytes =
        date_f64_bytes
            .checked_mul(2)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "quantile gross per-job scratch accounting overflow".into(),
            })?;
    let kernel_scratch_bytes = (n_assets as u64)
        .saturating_mul(128)
        .saturating_add((n_dates as u64).saturating_mul(128))
        .saturating_add(gross_job_scratch_bytes)
        .saturating_add(16 * 1024 * 1024);
    let per_job_bytes = weight_matrix_bytes
        .checked_add(kernel_scratch_bytes)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "quantile per-job memory accounting overflow".into(),
        })?;

    // Jobs:
    //   0..groups     => Q1..Q{groups}
    //   groups        => Top - Bottom PIT-net
    //   groups + 1    => Top - Bottom Gross
    //   groups + 2    => Bottom - Top PIT-net (when include_reverse_ls)
    //   groups + 3    => Bottom - Top Gross   (when include_reverse_ls)
    let n_jobs = req.groups + if req.include_reverse_ls { 4 } else { 2 };
    let oos_t = req
        .oos_start
        .map(|split| req.dates.partition_point(|d| *d < TradingDate::from(split)));
    let mut workers = Workers::resolve(eff_max_threads, true)?.capped(n_jobs);
    // Gracefully reduce worker thread count if thread stacks alone would push
    // a single concurrent job over `max_task_allocation_bytes`.
    while workers.count() > 1 {
        let min_with_workers = shared_bytes
            .saturating_add(workers.overhead()?)
            .saturating_add(per_job_bytes);
        if min_with_workers <= req.max_task_allocation_bytes {
            break;
        }
        workers = workers.capped(workers.count() - 1);
    }
    let pool = ResearchPool::new(workers, shared_bytes, req.max_task_allocation_bytes)?;

    let (lo_sizing_mode, lo_sizing) = match req.execution {
        ExplicitExecution::Vwap => (T2SizingMode::ContinuousSizing, None),
        ExplicitExecution::Open | ExplicitExecution::Close => {
            (T2SizingMode::FixedAtDecision, shared_lo.sizing.as_deref())
        }
    };
    let lo_schedule = match req.rebalance {
        ExplicitRebalance::Daily => RebalanceSchedule::Daily,
        ExplicitRebalance::Sparse { threshold } => RebalanceSchedule::Sparse { threshold },
    };
    let mut signed_row_states = Vec::with_capacity(n_dates);
    signed_row_states.push(WeightRowState::NoExecution(NoExecutionReason::UpstreamLag));
    for t in 1..n_dates {
        let leading_unassigned = req.min_obs_policy == QuantileMinObsPolicy::SkipDay
            && assign.group_inv_size[t * req.groups] == 0.0;
        if t < start_t || leading_unassigned {
            signed_row_states.push(WeightRowState::NoExecution(
                NoExecutionReason::FormationWarmup,
            ));
        } else {
            signed_row_states.push(WeightRowState::Active);
        }
    }

    struct DecileJobOutput {
        net: QuantileGroupSummary,
        gross: QuantileGroupSummary,
        net_ret: Vec<f64>,
        gross_ret: Vec<f64>,
    }

    enum QuantileJobResult {
        Decile(Box<DecileJobOutput>),
        LongShort(Box<QuantileGroupSummary>),
    }

    let skip_mask: Option<&[bool]> = if assign.skip_rebalance.iter().any(|&s| s) {
        Some(assign.skip_rebalance.as_slice())
    } else {
        None
    };

    let job_costs: Vec<Result<u64, LabError>> = (0..n_jobs).map(|_| Ok(per_job_bytes)).collect();
    let mut job_results: Vec<Option<QuantileJobResult>> = (0..n_jobs).map(|_| None).collect();
    let t_t2_wall = Instant::now();
    pool.stream(
        &job_costs,
        |job_idx, _grant| {
            let t_j = Instant::now();
            if job_idx < req.groups {
                let weights = assign.materialize_group(job_idx);
                let kernel = serial_matrix_t2_slice_gross(
                    &weights,
                    &shared_lo.close,
                    lo_sizing,
                    &shared_lo.exec,
                    &shared_lo.states,
                    n_dates,
                    n_assets,
                    &req.cost,
                    daily_costs.as_deref(),
                    lo_sizing_mode,
                    &lo_schedule,
                    start_t,
                    1e-12,
                    req.min_obs_policy == QuantileMinObsPolicy::SkipDay,
                    false,
                    skip_mask,
                )
                .map_err(|e| {
                    let exec_field = explicit_execution_field_name(req.execution);
                    let enriched = enrich_executor_coords(
                        &e.to_string(),
                        &req.dates,
                        &req.symbols,
                        exec_field,
                    );
                    LabError::Internal(format!("T2 quantile Q{} kernel: {enriched}", job_idx + 1))
                })?;
                let nav_net = compound_nav(&kernel.net.ret, req.booksize);
                let nav_gross = compound_nav(&kernel.gross_ret, req.booksize);
                let elapsed = round_secs(t_j.elapsed());
                let net_summary = summarize_compact_group(
                    req.booksize,
                    start_t,
                    &kernel.net.ret,
                    &nav_net,
                    &kernel.net.turnover,
                    elapsed,
                    oos_t,
                    true,
                    req.return_series,
                );
                let gross_summary = summarize_compact_group(
                    req.booksize,
                    start_t,
                    &kernel.gross_ret,
                    &nav_gross,
                    &kernel.net.turnover,
                    elapsed,
                    oos_t,
                    true,
                    req.return_series,
                );
                Ok(QuantileJobResult::Decile(Box::new(DecileJobOutput {
                    net: net_summary,
                    gross: gross_summary,
                    net_ret: kernel.net.ret,
                    gross_ret: kernel.gross_ret,
                })))
            } else {
                let ls_slot = job_idx - req.groups;
                let is_gross = ls_slot == 1 || ls_slot == 3;
                let is_reverse = ls_slot >= 2;
                let weights = if is_reverse {
                    assign.materialize_ls_reverse()
                } else {
                    assign.materialize_ls()
                };
                let (cost, schedule_costs) = if is_gross {
                    (
                        MatrixCostDecl {
                            buy_fee: 0.0,
                            sell_fee: 0.0,
                            buy_slippage: 0.0,
                            sell_slippage: 0.0,
                        },
                        None,
                    )
                } else {
                    (req.cost, daily_costs.as_deref())
                };
                let kernel = serial_matrix_signed_factor_writeoff_with_schedule_and_skip(
                    &weights,
                    &signed_row_states,
                    &market.close,
                    exec_prices_signed,
                    &signed_states,
                    n_dates,
                    n_assets,
                    &cost,
                    schedule_costs,
                    &lo_schedule,
                    FixedBooksizeAdditive {
                        booksize: req.booksize,
                    },
                    skip_mask,
                )
                .map_err(|e| LabError::Internal(format!("T2 signed L/S kernel: {e}")))?;
                let nav = additive_nav(&kernel.returns, req.booksize);
                let elapsed = round_secs(t_j.elapsed());
                Ok(QuantileJobResult::LongShort(Box::new(
                    summarize_compact_group(
                        req.booksize,
                        start_t,
                        &kernel.returns,
                        &nav,
                        &kernel.executed_turnover,
                        elapsed,
                        oos_t,
                        false,
                        req.return_series,
                    ),
                )))
            }
        },
        |job_idx, summary| {
            job_results[job_idx] = Some(summary);
            Ok(())
        },
    )?;
    let _t2_wall_s = round_secs(t_t2_wall.elapsed());

    let mut deciles = Vec::with_capacity(req.groups);
    let mut deciles_gross = Vec::with_capacity(req.groups);
    let mut decile_net_daily: Vec<Vec<f64>> = Vec::with_capacity(req.groups);
    let mut decile_gross_daily: Vec<Vec<f64>> = Vec::with_capacity(req.groups);
    let mut group_secs = Vec::with_capacity(req.groups);
    for (g, slot) in job_results.iter_mut().take(req.groups).enumerate() {
        let Some(QuantileJobResult::Decile(out)) = slot.take() else {
            return Err(LabError::Internal(
                "decile job did not produce Decile result".into(),
            ));
        };
        let DecileJobOutput {
            net,
            gross,
            net_ret,
            gross_ret,
        } = *out;
        group_secs.push(net.wall_s);
        let label = format!("Q{}", g + 1);
        deciles.push((label.clone(), net));
        deciles_gross.push((label, gross));
        decile_net_daily.push(net_ret);
        decile_gross_daily.push(gross_ret);
    }
    let take_ls = |slot: Option<QuantileJobResult>| -> Result<QuantileGroupSummary, LabError> {
        match slot {
            Some(QuantileJobResult::LongShort(s)) => Ok(*s),
            _ => Err(LabError::Internal(
                "L/S job did not produce LongShort result".into(),
            )),
        }
    };
    let top_minus_bottom_net = take_ls(job_results[req.groups].take())?;
    let top_minus_bottom_gross = take_ls(job_results[req.groups + 1].take())?;
    let (bottom_minus_top_net, bottom_minus_top_gross) = if req.include_reverse_ls {
        (
            Some(take_ls(job_results[req.groups + 2].take())?),
            Some(take_ls(job_results[req.groups + 3].take())?),
        )
    } else {
        (None, None)
    };
    let ls_net_t2_s = top_minus_bottom_net.wall_s;
    let ls_gross_t2_s = top_minus_bottom_gross.wall_s;

    // Factor-domain zero-cost daily equal-weight decile-average gross benchmark (CR-206).
    let inv_g = 1.0 / (req.groups as f64);
    let mut ew_gross_ret = vec![0.0_f64; n_dates];
    for (t, dst) in ew_gross_ret.iter_mut().enumerate() {
        let mut s = 0.0_f64;
        for daily in &decile_gross_daily {
            s += daily[t];
        }
        *dst = s * inv_g;
    }
    let ew_gross_nav = compound_nav(&ew_gross_ret, req.booksize);
    let zero_turnover = vec![0.0_f64; n_dates];
    let ew_gross = summarize_compact_group(
        req.booksize,
        start_t,
        &ew_gross_ret,
        &ew_gross_nav,
        &zero_turnover,
        0.0,
        oos_t,
        true,
        req.return_series,
    );

    // Normalized active slice indices shared by decile_geometry, MR bootstrap, and Long-Only excess (CR-206 D-6).
    let active_start = start_t.min(n_dates);
    let split_clamped = oos_t.map(|s| s.clamp(active_start, n_dates));

    let full_gross_ann: Vec<f64> = deciles_gross.iter().map(|(_, s)| s.ann_return).collect();
    let full_gross_slices: Vec<&[f64]> = decile_gross_daily
        .iter()
        .map(|v| &v[active_start..n_dates])
        .collect();
    let geom_full = compute_decile_geometry(
        &full_gross_ann,
        Some(MrBootstrapInput {
            daily: &full_gross_slices,
            reps: req.mr_bootstrap_reps,
            block_len: req.mr_block_len,
            seed: req.mr_seed,
            slice_tag: MR_SLICE_TAG_FULL,
        }),
    )
    .map_err(|e| LabError::Internal(e.to_string()))?;
    let (geom_is, geom_oos) = if let Some(split) = split_clamped {
        let is_gross_ann: Vec<f64> = deciles_gross
            .iter()
            .map(|(_, s)| s.is_summary.as_ref().map_or(0.0, |x| x.ann_return))
            .collect();
        let oos_gross_ann: Vec<f64> = deciles_gross
            .iter()
            .map(|(_, s)| s.oos_summary.as_ref().map_or(0.0, |x| x.ann_return))
            .collect();
        let is_gross_slices: Vec<&[f64]> = decile_gross_daily
            .iter()
            .map(|v| &v[active_start..split])
            .collect();
        let oos_gross_slices: Vec<&[f64]> = decile_gross_daily
            .iter()
            .map(|v| &v[split..n_dates])
            .collect();
        (
            Some(
                compute_decile_geometry(
                    &is_gross_ann,
                    Some(MrBootstrapInput {
                        daily: &is_gross_slices,
                        reps: req.mr_bootstrap_reps,
                        block_len: req.mr_block_len,
                        seed: req.mr_seed,
                        slice_tag: MR_SLICE_TAG_IS,
                    }),
                )
                .map_err(|e| LabError::Internal(e.to_string()))?,
            ),
            Some(
                compute_decile_geometry(
                    &oos_gross_ann,
                    Some(MrBootstrapInput {
                        daily: &oos_gross_slices,
                        reps: req.mr_bootstrap_reps,
                        block_len: req.mr_block_len,
                        seed: req.mr_seed,
                        slice_tag: MR_SLICE_TAG_OOS,
                    }),
                )
                .map_err(|e| LabError::Internal(e.to_string()))?,
            ),
        )
    } else {
        (None, None)
    };
    let decile_geometry = DecileGeometryBlock {
        full: geom_full,
        is_summary: geom_is,
        oos_summary: geom_oos,
    };

    let budget = QuantileBudgetTelemetry {
        max_bytes: req.max_task_allocation_bytes,
        max_threads_requested: eff_max_threads,
        workers_admitted: pool.workers(),
        peak_active_workers: pool.peak_active(),
        retained_pool_bytes,
        shared_bytes,
        per_job_bytes,
        peak_planned_bytes: pool.peak_allocation(),
    };

    // Streaming O(N)-scratch cross-sectional RankIC (run Open, VWAP, and Close in parallel
    // through the admitted pool when workers >= 2; AF-098).
    let t_ic = Instant::now();
    let ic_scratch_bytes = (n_assets as u64).saturating_mul(64).max(1);
    let ic_costs = [
        Ok(ic_scratch_bytes),
        Ok(ic_scratch_bytes),
        Ok(ic_scratch_bytes),
    ];
    let mut ic_out: [Option<RankIcSummary>; 3] = [None, None, None];
    pool.stream(
        &ic_costs,
        |idx, _grant| {
            let summary = match idx {
                0 => summarize_rank_ic_streaming(
                    &req.dates,
                    &req.values,
                    &req.valid_mask,
                    &market.vwap,
                    true,
                    req.ic_horizon,
                    n_dates,
                    n_assets,
                    start_t,
                    req.oos_start,
                    req.return_series,
                ),
                1 => summarize_rank_ic_streaming(
                    &req.dates,
                    &req.values,
                    &req.valid_mask,
                    &market.close,
                    false,
                    req.ic_horizon,
                    n_dates,
                    n_assets,
                    start_t,
                    req.oos_start,
                    req.return_series,
                ),
                _ => summarize_rank_ic_streaming(
                    &req.dates,
                    &req.values,
                    &req.valid_mask,
                    &market.open,
                    true,
                    req.ic_horizon,
                    n_dates,
                    n_assets,
                    start_t,
                    req.oos_start,
                    req.return_series,
                ),
            };
            Ok(summary)
        },
        |idx, summary| {
            ic_out[idx] = Some(summary);
            Ok(())
        },
    )?;
    let rank_ic_vwap = ic_out[0]
        .take()
        .ok_or_else(|| LabError::Internal("vwap RankIC job did not populate output".into()))?;
    let rank_ic_close = ic_out[1]
        .take()
        .ok_or_else(|| LabError::Internal("close RankIC job did not populate output".into()))?;
    let rank_ic_open = ic_out[2]
        .take()
        .ok_or_else(|| LabError::Internal("open RankIC job did not populate output".into()))?;
    let rank_autocorr = summarize_rank_autocorr(
        &req.dates,
        &req.values,
        &req.valid_mask,
        n_dates,
        n_assets,
        start_t,
        req.rebalance_every,
        req.oos_start,
    );
    let ic_decay = compute_ic_decay_map(
        req,
        market,
        n_dates,
        n_assets,
        start_t,
        &rank_ic_open,
        &rank_ic_vwap,
        &rank_ic_close,
    );
    let rank_ic_s = round_secs(t_ic.elapsed());
    drop(pool);

    // Rust-owned causal IS-selected OOS summary (CR-205 / CR-206): direction frozen
    // strictly from exact IS VWAP RankIC (settled strictly before `oos_start`).
    // Fail-closed (D-6): when `is_v.days == 0`, return `None` rather than fabricating a direction.
    let causal_summary = if let (
        Some(is_v),
        Some(oos_v),
        Some(oos_c),
        Some(rev_net),
        Some(rev_gross),
        Some(split),
    ) = (
        rank_ic_vwap.is_summary.as_ref().filter(|s| s.days > 0),
        rank_ic_vwap.oos_summary.as_ref(),
        rank_ic_close.oos_summary.as_ref(),
        &bottom_minus_top_net,
        &bottom_minus_top_gross,
        split_clamped,
    ) {
        let is_positive = is_v.mean_rank_ic >= 0.0;
        let sign = if is_positive { 1.0 } else { -1.0 };
        let (net_leg, gross_leg, dir_label, top_idx, bot_idx, top_leg_label) = if is_positive {
            (
                &top_minus_bottom_net,
                &top_minus_bottom_gross,
                format!("Q{}-Q1", req.groups),
                req.groups - 1,
                0usize,
                format!("Q{}", req.groups),
            )
        } else {
            (
                rev_net,
                rev_gross,
                format!("Q1-Q{}", req.groups),
                0usize,
                req.groups - 1,
                "Q1".to_string(),
            )
        };
        if let (
            Some(oos_net),
            Some(oos_gross),
            Some(is_net),
            Some(is_gross),
            Some(top_is_net),
            Some(top_oos_net),
            Some(top_is_gross),
            Some(top_oos_gross),
            Some(bot_is_net),
            Some(bot_oos_net),
            Some(bot_is_gross),
            Some(bot_oos_gross),
            Some(ew_is_gross),
            Some(ew_oos_gross),
        ) = (
            net_leg.oos_summary.clone(),
            gross_leg.oos_summary.clone(),
            net_leg.is_summary.clone(),
            gross_leg.is_summary.clone(),
            deciles[top_idx].1.is_summary.as_ref(),
            deciles[top_idx].1.oos_summary.as_ref(),
            deciles_gross[top_idx].1.is_summary.as_ref(),
            deciles_gross[top_idx].1.oos_summary.as_ref(),
            deciles[bot_idx].1.is_summary.as_ref(),
            deciles[bot_idx].1.oos_summary.as_ref(),
            deciles_gross[bot_idx].1.is_summary.as_ref(),
            deciles_gross[bot_idx].1.oos_summary.as_ref(),
            ew_gross.is_summary.as_ref(),
            ew_gross.oos_summary.as_ref(),
        ) {
            let sqrt_252 = TRADING_DAYS_PER_YEAR.sqrt();
            let is_daily_icir_vwap = is_v.ann_icir / sqrt_252;
            let oos_ann_icir_vwap = sign * oos_v.ann_icir;
            let oos_daily_icir_vwap = oos_ann_icir_vwap / sqrt_252;

            let (is_decile_geometry, oos_decile_geometry) = if is_positive {
                (
                    decile_geometry.is_summary.clone().ok_or_else(|| {
                        LabError::Internal(
                            "decile geometry is_summary missing when split_clamped is Some".into(),
                        )
                    })?,
                    decile_geometry.oos_summary.clone().ok_or_else(|| {
                        LabError::Internal(
                            "decile geometry oos_summary missing when split_clamped is Some".into(),
                        )
                    })?,
                )
            } else {
                let is_rev_ann: Vec<f64> = deciles_gross
                    .iter()
                    .rev()
                    .map(|(_, s)| s.is_summary.as_ref().map_or(0.0, |x| x.ann_return))
                    .collect();
                let oos_rev_ann: Vec<f64> = deciles_gross
                    .iter()
                    .rev()
                    .map(|(_, s)| s.oos_summary.as_ref().map_or(0.0, |x| x.ann_return))
                    .collect();
                let is_rev_slices: Vec<&[f64]> = decile_gross_daily
                    .iter()
                    .rev()
                    .map(|v| &v[active_start..split])
                    .collect();
                let oos_rev_slices: Vec<&[f64]> = decile_gross_daily
                    .iter()
                    .rev()
                    .map(|v| &v[split..n_dates])
                    .collect();
                (
                    compute_decile_geometry(
                        &is_rev_ann,
                        Some(MrBootstrapInput {
                            daily: &is_rev_slices,
                            reps: req.mr_bootstrap_reps,
                            block_len: req.mr_block_len,
                            seed: req.mr_seed,
                            slice_tag: MR_SLICE_TAG_IS,
                        }),
                    )
                    .map_err(|e| LabError::Internal(e.to_string()))?,
                    compute_decile_geometry(
                        &oos_rev_ann,
                        Some(MrBootstrapInput {
                            daily: &oos_rev_slices,
                            reps: req.mr_bootstrap_reps,
                            block_len: req.mr_block_len,
                            seed: req.mr_seed,
                            slice_tag: MR_SLICE_TAG_OOS,
                        }),
                    )
                    .map_err(|e| LabError::Internal(e.to_string()))?,
                )
            };

            let is_role = classify_decile_role(
                sign * is_daily_icir_vwap,
                &is_decile_geometry,
                &req.role_thresholds,
            );
            let oos_role = classify_decile_role(
                oos_daily_icir_vwap,
                &oos_decile_geometry,
                &req.role_thresholds,
            );

            let is_long_only = build_long_only_excess(
                top_leg_label.clone(),
                top_is_net,
                top_is_gross,
                bot_is_net,
                bot_is_gross,
                ew_is_gross,
                &decile_net_daily[top_idx][active_start..split],
                &decile_gross_daily[top_idx][active_start..split],
                &ew_gross_ret[active_start..split],
            );
            let oos_long_only = build_long_only_excess(
                top_leg_label,
                top_oos_net,
                top_oos_gross,
                bot_oos_net,
                bot_oos_gross,
                ew_oos_gross,
                &decile_net_daily[top_idx][split..n_dates],
                &decile_gross_daily[top_idx][split..n_dates],
                &ew_gross_ret[split..n_dates],
            );

            Some(CausalOosSummary {
                direction: dir_label,
                is_mean_rank_ic_vwap: is_v.mean_rank_ic,
                is_ann_icir_vwap: is_v.ann_icir,
                is_daily_icir_vwap,
                oos_mean_rank_ic_vwap: sign * oos_v.mean_rank_ic,
                oos_ann_icir_vwap,
                oos_daily_icir_vwap,
                oos_mean_rank_ic_close: sign * oos_c.mean_rank_ic,
                oos_ann_icir_close: sign * oos_c.ann_icir,
                role_thresholds: req.role_thresholds,
                is_role,
                oos_role,
                oos_net,
                oos_gross,
                is_net,
                is_gross,
                is_long_only,
                oos_long_only,
                is_decile_geometry,
                oos_decile_geometry,
            })
        } else {
            None
        }
    } else {
        None
    };

    let q1_t2_s = group_secs[0];
    let q2_to_qn_t2_avg_s = if group_secs.len() > 1 {
        let sum: f64 = group_secs[1..].iter().sum();
        ((sum / ((group_secs.len() - 1) as f64)) * 1000.0).round() / 1000.0
    } else {
        q1_t2_s
    };
    let all_groups_t2_s = _t2_wall_s;
    let total_s = round_secs(t_total.elapsed());

    let series_dates = if req.return_series {
        Some(
            req.dates[start_t..]
                .iter()
                .map(|d| format_trading_ymd(*d))
                .collect(),
        )
    } else {
        None
    };

    Ok(QuantileBacktestReport {
        n_dates_total: n_dates,
        n_instruments: n_assets,
        window_full: [
            format_trading_ymd(req.dates[0]),
            format_trading_ymd(req.dates[n_dates - 1]),
        ],
        window_active: [
            format_trading_ymd(req.dates[start_t]),
            format_trading_ymd(req.dates[n_dates - 1]),
        ],
        effective_warmup: start_t,
        groups: req.groups,
        ic_horizon: req.ic_horizon,
        ic_only: false,
        execution: execution_str,
        turnover_convention: default_turnover_convention(),
        coverage,
        timings: QuantileTimings {
            weights_s,
            market_load_s,
            market_cache_hit,
            q1_t2_s,
            q2_to_qn_t2_avg_s,
            all_groups_t2_s,
            ls_net_t2_s,
            ls_gross_t2_s,
            rank_ic_s,
            total_s,
        },
        budget,
        deciles,
        deciles_gross,
        ew_gross,
        decile_geometry,
        top_minus_bottom_net,
        top_minus_bottom_gross,
        bottom_minus_top_net,
        bottom_minus_top_gross,
        causal_summary,
        rank_ic_open,
        rank_ic_vwap,
        rank_ic_close,
        rank_autocorr,
        ic_decay,
        series_dates,
    })
}

/// Native Rust quantile (`Q1..Q{groups}`) + `Top - Bottom` (`Q{groups} - Q1`) T2 backtest
/// and cross-sectional RankIC diagnostics sharing immutable in-memory market buffers and
/// scheduling concurrent T2 jobs through `ResearchPool::stream()` under `(max_bytes, max_threads)`.
pub fn run_quantile_backtest(
    lab: &mut AlfarsLab,
    req: &QuantileBacktestRequest,
) -> Result<QuantileBacktestReport, LabError> {
    let _ = validate_quantile_request(req)?;
    let caller_signal_bytes = (req.values.capacity() as u64)
        .saturating_mul(std::mem::size_of::<f64>() as u64)
        .saturating_add(req.valid_mask.capacity() as u64)
        .saturating_add(lab.retained_participation_cache_bytes());
    let probe = probe_market_request(req);
    let t_mkt = Instant::now();
    let (_mk, market, market_cache_hit) = load_or_build_market(lab, &probe, caller_signal_bytes)?;
    let market_load_s = round_secs(t_mkt.elapsed());
    let retained_pool_bytes = lab
        .data_env()
        .map(|env| env.pool.retained_data_bytes())
        .unwrap_or(0)
        .saturating_add(lab.retained_participation_cache_bytes());
    run_quantile_backtest_with_market(
        req,
        &market,
        market_cache_hit,
        market_load_s,
        retained_pool_bytes,
        None,
    )
}

/// Native Rust parallel batch quantile evaluation sharing one loaded `CachedMarket`
/// per unique `(dates, instruments, outside_participation)` axis across all factors.
pub fn run_quantile_backtest_many(
    lab: &mut AlfarsLab,
    items: Vec<(String, QuantileBacktestRequest)>,
    max_threads: Option<usize>,
) -> Result<Vec<(String, QuantileBacktestReport)>, LabError> {
    let (ok, _failures) = run_quantile_backtest_many_ext(lab, items, max_threads, false)?;
    Ok(ok)
}

/// Result of batch quantile screening with isolated per-factor errors (`AF-097`).
pub type QuantileBatchOutcome = (
    Vec<(String, QuantileBacktestReport)>,
    BTreeMap<String, String>,
);

/// Batch quantile backtest with optional per-factor failure isolation (`AF-097`).
pub fn run_quantile_backtest_many_ext(
    lab: &mut AlfarsLab,
    mut items: Vec<(String, QuantileBacktestRequest)>,
    max_threads: Option<usize>,
    ignore_failures: bool,
) -> Result<QuantileBatchOutcome, LabError> {
    use crate::parallel::Workers;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    if items.is_empty() {
        return Ok((Vec::new(), BTreeMap::new()));
    }
    let mut failures: BTreeMap<String, String> = BTreeMap::new();
    let mut valid_items: Vec<(String, QuantileBacktestRequest)> = Vec::with_capacity(items.len());
    for (name, mut req) in items.drain(..) {
        if req.factor_name.is_none() {
            req.factor_name = Some(name.clone());
        }
        match validate_quantile_request(&req) {
            Ok(_) => valid_items.push((name, req)),
            Err(e) if ignore_failures => {
                failures.insert(name, e.to_string());
            }
            Err(e) => return Err(e),
        }
    }
    if valid_items.is_empty() {
        return Ok((Vec::new(), failures));
    }

    // Phase 1 (sequential on `&mut AlfarsLab`): load/cache each unique market panel ONCE.
    let mut loaded_markets: Vec<(Arc<CachedMarket>, bool, f64)> =
        Vec::with_capacity(valid_items.len());
    let mut batch_cache: BTreeMap<String, Arc<CachedMarket>> = BTreeMap::new();
    for (_, req) in &valid_items {
        let caller_signal_bytes = (req.values.capacity() as u64)
            .saturating_mul(std::mem::size_of::<f64>() as u64)
            .saturating_add(req.valid_mask.capacity() as u64)
            .saturating_add(lab.retained_participation_cache_bytes());
        let probe = probe_market_request(req);
        let t_mkt = Instant::now();
        let (mk, market, hit) = load_or_build_market(lab, &probe, caller_signal_bytes)?;
        let load_s = round_secs(t_mkt.elapsed());
        let reused = if let Some(prev) = batch_cache.get(&mk) {
            (Arc::clone(prev), true, 0.0)
        } else {
            batch_cache.insert(mk, Arc::clone(&market));
            (market, hit, load_s)
        };
        loaded_markets.push(reused);
    }
    let retained_pool_bytes = lab
        .data_env()
        .map(|env| env.pool.retained_data_bytes())
        .unwrap_or(0)
        .saturating_add(lab.retained_participation_cache_bytes());

    // Phase 2 (parallel across Rust worker threads, zero `&mut AlfarsLab` contention).
    let n_items = valid_items.len();
    let total_workers = Workers::resolve(max_threads, true)?.count();
    let outer_workers = total_workers.min(n_items).max(1);
    let inner_threads = Some((total_workers / outer_workers).max(1));

    type QuantileSlot =
        std::sync::Mutex<Option<(String, Result<QuantileBacktestReport, LabError>)>>;
    let results_mutex: Vec<QuantileSlot> =
        (0..n_items).map(|_| std::sync::Mutex::new(None)).collect();
    let next_idx = AtomicUsize::new(0);

    std::thread::scope(|scope| {
        for _ in 0..outer_workers {
            let items_ref = &valid_items;
            let markets_ref = &loaded_markets;
            let out_ref = &results_mutex;
            let counter_ref = &next_idx;
            scope.spawn(move || {
                loop {
                    let idx = counter_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= n_items {
                        break;
                    }
                    let (name, req) = &items_ref[idx];
                    let (ref market, hit, load_s) = markets_ref[idx];
                    let res = run_quantile_backtest_with_market(
                        req,
                        market,
                        hit,
                        load_s,
                        retained_pool_bytes,
                        inner_threads,
                    );
                    if let Ok(mut guard) = out_ref[idx].lock() {
                        *guard = Some((name.clone(), res));
                    }
                }
            });
        }
    });

    let mut out = Vec::with_capacity(n_items);
    for slot in results_mutex {
        let (name, res) = slot
            .into_inner()
            .map_err(|_| LabError::Internal("batch quantile worker mutex poisoned".into()))?
            .ok_or_else(|| {
                LabError::Internal("batch quantile worker did not populate result slot".into())
            })?;
        match res {
            Ok(rep) => out.push((name, rep)),
            Err(e) if ignore_failures => {
                failures.insert(name, e.to_string());
            }
            Err(e) => return Err(e),
        }
    }
    Ok((out, failures))
}
