//! Train-only market-panel diagnostic computation helpers for
//! `DeclarativeFactorWarehouse` (`AF-111` & `AF-112`).
//!
//! Pure passive DTOs and snapshot filtering now live in core
//! `alfars_warehouse::declarative` (ADR-018 Stage 2). All helpers here operate
//! strictly on already-clamped Train-only `[win_start, win_end]` factor panels
//! and quantile backtest reports.

use std::collections::{BTreeMap, HashMap};

use chrono::Datelike;

use alfars_core::time::{Date, TradingDate};
use alfars_warehouse::declarative::{
    DeclarativeFactorRecord, DeclarativeLifecycle, DistributionSummaryPayload, FactorRole,
    IcDecayHorizonStats, NearestPeerEntry, PersistedCorrSnapshot, QuantileBucketStats,
    QuantileProfilePayload, YearlyIcStats,
};

use crate::data::factor_record::FactorValueRecord;
use crate::execution::t2_weights::{ExplicitExecution, QuantileBacktestReport, RankIcSummary};
use crate::factors::corr::FactorCorrMatrixReport;

fn round6(v: f64) -> f64 {
    if v.is_finite() {
        (v * 1_000_000.0).round() / 1_000_000.0
    } else {
        0.0
    }
}

fn round4(v: f64) -> f64 {
    if v.is_finite() {
        (v * 10_000.0).round() / 10_000.0
    } else {
        0.0
    }
}

/// Extract multi-horizon `ic_decay` stats from a Train-only `QuantileBacktestReport`.
pub(super) fn extract_ic_decay(
    q_rep: &QuantileBacktestReport,
    execution: ExplicitExecution,
) -> Option<BTreeMap<usize, IcDecayHorizonStats>> {
    let raw_decay = q_rep.ic_decay.as_ref()?;
    if raw_decay.is_empty() {
        return None;
    }
    let mut out = BTreeMap::new();
    for (&h, horizon_sum) in raw_decay {
        let s = match execution {
            ExplicitExecution::Open => &horizon_sum.open,
            ExplicitExecution::Vwap => &horizon_sum.vwap,
            ExplicitExecution::Close => &horizon_sum.close,
        };
        let stats = IcDecayHorizonStats {
            mean_ic: if s.scored_days > 0 && s.mean_rank_ic.is_finite() {
                s.mean_rank_ic
            } else {
                f64::NAN
            },
            ann_icir: if s.scored_days > 1 && s.ann_icir.is_finite() {
                s.ann_icir
            } else {
                f64::NAN
            },
            hac_t: if s.scored_days > 1 && s.t_stat_hac.is_finite() {
                s.t_stat_hac
            } else {
                f64::NAN
            },
            p_value: if s.scored_days > 1 && s.p_value.is_finite() {
                s.p_value.clamp(0.0, 1.0)
            } else {
                f64::NAN
            },
            win_rate: if s.scored_days > 0 && s.positive_ic_rate.is_finite() {
                s.positive_ic_rate
            } else {
                f64::NAN
            },
            days: s.scored_days,
        };
        out.insert(h, stats);
    }
    Some(out)
}

/// Extract calendar-year primary-horizon Rank IC breakdown strictly inside `eval_window`.
pub(super) fn extract_yearly_ic(
    ic_summary: &RankIcSummary,
) -> Option<BTreeMap<String, YearlyIcStats>> {
    if ic_summary.by_year.is_empty() {
        return None;
    }
    let map: BTreeMap<String, YearlyIcStats> = ic_summary
        .by_year
        .iter()
        .map(|(yr, y)| {
            (
                yr.clone(),
                YearlyIcStats {
                    days: y.days,
                    mean_ic: y.mean_rank_ic,
                    ann_icir: y.ann_icir,
                    win_rate: y.win_rate,
                },
            )
        })
        .collect();
    Some(map)
}

/// Extract per-bucket summary stats and Train-only cumulative curves strictly `<= eval_window_end`.
pub(super) fn extract_quantile_profile(
    q_rep: &QuantileBacktestReport,
    ic_summary: &RankIcSummary,
    eval_window_end: &str,
) -> Option<QuantileProfilePayload> {
    if q_rep.deciles.is_empty() {
        return None;
    }
    let buckets: Vec<QuantileBucketStats> = q_rep
        .deciles
        .iter()
        .enumerate()
        .map(|(idx, (_label, g))| QuantileBucketStats {
            bucket: idx + 1,
            ann_return: g.ann_return,
            sharpe: g.sharpe,
            max_drawdown: g.max_drawdown,
            avg_daily_turnover: g.avg_daily_turnover,
        })
        .collect();

    let raw_dates = q_rep.series_dates.as_deref().unwrap_or(&[]);
    let total_series_len = raw_dates.len();
    let keep_indices: Vec<usize> = raw_dates
        .iter()
        .enumerate()
        .filter(|(_, d)| d.as_str() <= eval_window_end)
        .map(|(idx, _)| idx)
        .collect();
    let dates: Vec<String> = keep_indices
        .iter()
        .filter_map(|&idx| raw_dates.get(idx).cloned())
        .collect();

    let mut cum_bucket_nav: Vec<Vec<f64>> = Vec::with_capacity(q_rep.deciles.len());
    for (_label, g) in &q_rep.deciles {
        let raw_nav = g.nav.as_deref().unwrap_or(&[]);
        // Align raw_nav onto `0..total_series_len` (left-padding with 1.0 if a bucket started late).
        let mut aligned = Vec::with_capacity(total_series_len);
        if raw_nav.len() == total_series_len {
            aligned.extend_from_slice(raw_nav);
        } else if raw_nav.len() < total_series_len {
            let pad = total_series_len - raw_nav.len();
            aligned.resize(pad, 1.0);
            aligned.extend_from_slice(raw_nav);
        } else {
            let skip = raw_nav.len() - total_series_len;
            if let Some(tail) = raw_nav.get(skip..) {
                aligned.extend_from_slice(tail);
            }
        }
        let mut last_valid = 1.0_f64;
        let mut curve = Vec::with_capacity(dates.len());
        for &idx in &keep_indices {
            let val = aligned.get(idx).copied().unwrap_or(last_valid);
            if val.is_finite() {
                last_valid = val;
            }
            curve.push(round6(last_valid));
        }
        cum_bucket_nav.push(curve);
    }

    let mut daily_ic_by_date: HashMap<&str, f64> = HashMap::new();
    if let (Some(ic_dates), Some(daily_ic)) =
        (ic_summary.dates.as_deref(), ic_summary.daily_ic.as_deref())
    {
        for (d, &ic) in ic_dates.iter().zip(daily_ic.iter()) {
            if d.as_str() <= eval_window_end && ic.is_finite() {
                daily_ic_by_date.insert(d.as_str(), ic);
            }
        }
    }
    let mut cum_rank_ic = Vec::with_capacity(dates.len());
    let mut running_ic = 0.0_f64;
    for d in &dates {
        if let Some(&ic) = daily_ic_by_date.get(d.as_str()) {
            running_ic += ic;
        }
        cum_rank_ic.push(round6(running_ic));
    }

    Some(QuantileProfilePayload {
        groups: q_rep.groups,
        buckets,
        dates,
        cum_bucket_nav,
        cum_rank_ic,
    })
}

/// Compute average 1-day cross-sectional Spearman rank autocorrelation strictly inside `[win_start, win_end]`.
pub(super) fn compute_window_rank_autocorr(
    rec: &FactorValueRecord,
    win_start: Date,
    win_end: Date,
) -> Option<f64> {
    let dates = rec.dates();
    let n_inst = rec.instruments().len();
    if dates.len() < 2 || n_inst < 2 {
        return None;
    }
    let values = rec.values();
    let missing = rec.missing();

    let win_start_td = TradingDate::from(win_start);
    let win_end_td = TradingDate::from(win_end);
    let window_rows: Vec<usize> = dates
        .iter()
        .enumerate()
        .filter(|(_, td)| **td >= win_start_td && **td <= win_end_td)
        .map(|(t, _)| t)
        .collect();
    if window_rows.len() < 2 {
        return None;
    }

    let mut prev_buf = Vec::with_capacity(n_inst);
    let mut curr_buf = Vec::with_capacity(n_inst);
    let mut sum = 0.0_f64;
    let mut count = 0usize;

    for pair in window_rows.windows(2) {
        let (Some(&prev_t), Some(&curr_t)) = (pair.first(), pair.get(1)) else {
            continue;
        };
        let prev_off = prev_t * n_inst;
        let curr_off = curr_t * n_inst;
        prev_buf.clear();
        curr_buf.clear();
        for i in 0..n_inst {
            let p_idx = prev_off + i;
            let c_idx = curr_off + i;
            let p_out = missing
                .get(p_idx)
                .and_then(|m| m.as_deref())
                .is_some_and(|s| s == "NotInUniverse");
            let c_out = missing
                .get(c_idx)
                .and_then(|m| m.as_deref())
                .is_some_and(|s| s == "NotInUniverse");
            if p_out || c_out {
                continue;
            }
            if let (Some(Some(vp)), Some(Some(vc))) = (values.get(p_idx), values.get(c_idx))
                && vp.is_finite()
                && vc.is_finite()
            {
                prev_buf.push(*vp);
                curr_buf.push(*vc);
            }
        }
        if prev_buf.len() < 2 {
            continue;
        }
        if let Some(rho) = alfars_diag::rank_ic(&prev_buf, &curr_buf)
            && rho.is_finite()
        {
            sum += rho;
            count += 1;
        }
    }

    if count > 0 {
        let mean = sum / (count as f64);
        if mean.is_finite() { Some(mean) } else { None }
    } else {
        None
    }
}

/// Compute pooled Train-only distribution summary & calendar-year coverage for `role = "context"`.
pub(super) fn compute_distribution_summary(
    rec: &FactorValueRecord,
    win_start: Date,
    win_end: Date,
) -> Option<DistributionSummaryPayload> {
    let dates = rec.dates();
    let n_inst = rec.instruments().len();
    if dates.is_empty() || n_inst == 0 {
        return None;
    }
    let values = rec.values();
    let missing = rec.missing();

    let mut all_vals: Vec<f64> = Vec::new();
    let mut year_counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut any_window_day = false;

    let win_start_td = TradingDate::from(win_start);
    let win_end_td = TradingDate::from(win_end);
    for (t, td) in dates.iter().enumerate() {
        if *td < win_start_td || *td > win_end_td {
            continue;
        }
        any_window_day = true;
        let d = Date::try_from(*td).ok()?;
        let naive = chrono::NaiveDate::try_from(d).ok()?;
        let yr = format!("{:04}", naive.year());
        let entry = year_counts.entry(yr).or_insert((0, 0));
        entry.0 += 1;

        let row_off = t * n_inst;
        let mut row_has_valid = false;
        for i in 0..n_inst {
            let idx = row_off + i;
            let is_out = missing
                .get(idx)
                .and_then(|m| m.as_deref())
                .is_some_and(|s| s == "NotInUniverse");
            if is_out {
                continue;
            }
            if let Some(Some(v)) = values.get(idx)
                && v.is_finite()
            {
                all_vals.push(*v);
                row_has_valid = true;
            }
        }
        if row_has_valid {
            entry.1 += 1;
        }
    }

    if !any_window_day {
        return None;
    }

    let yearly_coverage: BTreeMap<String, f64> = year_counts
        .into_iter()
        .filter(|(_, (total, _))| *total > 0)
        .map(|(yr, (total, covered))| (yr, round4((covered as f64) / (total as f64))))
        .collect();

    all_vals.sort_by(f64::total_cmp);
    let n = all_vals.len();
    let (p05, p25, p50, p75, p95, skew, kurtosis) = if n == 0 {
        (None, None, None, None, None, None, None)
    } else {
        let (raw_sk, raw_kt) = alfars_diag::return_moments(&all_vals);
        let sk = (n >= 3 && raw_sk.is_finite()).then_some(raw_sk);
        let kt = (n >= 4 && raw_kt.is_finite()).then_some(raw_kt);
        let q = |prob: f64| {
            let v = alfars_diag::linear_quantile_sorted(&all_vals, prob);
            v.is_finite().then_some(v)
        };
        (q(0.05), q(0.25), q(0.50), q(0.75), q(0.95), sk, kt)
    };

    Some(DistributionSummaryPayload {
        p05,
        p25,
        p50,
        p75,
        p95,
        skew,
        kurtosis,
        yearly_coverage,
    })
}

/// Build the durable `PersistedCorrSnapshot` from a Train-only `FactorCorrMatrixReport`
/// and the authoritative `state.current` metadata map.
pub(super) fn build_persisted_corr_snapshot(
    corr_rep: &FactorCorrMatrixReport,
    current: &BTreeMap<String, DeclarativeFactorRecord>,
    eval_window: &(String, String),
    updated_at_micros: u64,
) -> PersistedCorrSnapshot {
    let k = corr_rep.names.len();
    let mut release_ids = Vec::with_capacity(k);
    let mut display_names = Vec::with_capacity(k);
    let mut pillars = Vec::with_capacity(k);
    let mut roles = Vec::with_capacity(k);
    let mut statuses = Vec::with_capacity(k);

    for rel_id in &corr_rep.names {
        release_ids.push(rel_id.clone());
        if let Some(rec) = current.get(rel_id) {
            display_names.push(rec.display_name.clone());
            pillars.push(rec.pillar.clone());
            roles.push(rec.role);
            statuses.push(rec.lifecycle);
        } else {
            display_names.push(rel_id.clone());
            pillars.push(None);
            roles.push(FactorRole::Alpha);
            statuses.push(DeclarativeLifecycle::Candidate);
        }
    }

    let mut matrix = Vec::with_capacity(k);
    let mut n_obs = Vec::with_capacity(k);
    for i in 0..k {
        let mut row_v = Vec::with_capacity(k);
        let mut row_n = Vec::with_capacity(k);
        for j in 0..k {
            row_v.push(corr_rep.values.get(i * k + j).copied().unwrap_or(f64::NAN));
            row_n.push(corr_rep.valid_days.get(i * k + j).copied().unwrap_or(0));
        }
        matrix.push(row_v);
        n_obs.push(row_n);
    }

    PersistedCorrSnapshot {
        release_ids,
        display_names,
        pillars,
        roles,
        statuses,
        matrix,
        n_obs,
        computed_window: Some(eval_window.clone()),
        updated_at_micros,
    }
}

/// Compute top-`max_peers` nearest admitted (`Registered`) peers per evaluated release,
/// sorted by descending `|spearman_corr|`.
pub(super) fn build_nearest_peers_map(
    corr_rep: &FactorCorrMatrixReport,
    current: &BTreeMap<String, DeclarativeFactorRecord>,
    max_peers: usize,
) -> HashMap<String, Vec<NearestPeerEntry>> {
    let k = corr_rep.names.len();
    let mut out = HashMap::with_capacity(k);

    for (i, rel_i) in corr_rep.names.iter().enumerate() {
        let mut peers: Vec<NearestPeerEntry> = Vec::new();
        for (j, rel_j) in corr_rep.names.iter().enumerate() {
            if i == j {
                continue;
            }
            let Some(peer_rec) = current.get(rel_j) else {
                continue;
            };
            if peer_rec.lifecycle != DeclarativeLifecycle::Registered {
                continue;
            }
            let Some(&rho) = corr_rep.values.get(i * k + j) else {
                continue;
            };
            if !rho.is_finite() {
                continue;
            }
            peers.push(NearestPeerEntry {
                release_id: peer_rec.release_id.clone(),
                display_name: peer_rec.display_name.clone(),
                pillar: peer_rec.pillar.clone(),
                role: peer_rec.role,
                spearman_corr: rho,
            });
        }
        peers.sort_by(|a, b| {
            b.spearman_corr
                .abs()
                .total_cmp(&a.spearman_corr.abs())
                .then_with(|| a.release_id.cmp(&b.release_id))
        });
        peers.truncate(max_peers);
        out.insert(rel_i.clone(), peers);
    }
    out
}
