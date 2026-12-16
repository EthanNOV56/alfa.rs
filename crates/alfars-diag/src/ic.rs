//! Information coefficient, dual-convention Newey-West/Bartlett HAC inference,
//! streaming cross-sectional Rank IC, and rank autocorrelation (ADR-016).
//!
//! Strictly depends on `{stats, multiple_testing}`, L0a `alfars-core`, `chrono`,
//! and `serde` (orthogonal to `performance` and `quantile`; zero `statrs`).

use std::collections::BTreeMap;

use alfars_core::time::{Date, TradingDate};
use chrono::Datelike;
use serde::{Deserialize, Serialize};
use so_core::{HacKernel, SoError};
use so_infer::{HacBandwidth, HacSpec, InferenceRequest, InferenceStatus, InferenceVcov, Sample};

use crate::multiple_testing::two_sided_normal_p;
use crate::stats::rank_ic;

const TRADING_DAYS_PER_YEAR: f64 = 252.0;

fn format_trading_ymd(td: TradingDate) -> String {
    Date::try_from(td)
        .ok()
        .and_then(|d| chrono::NaiveDate::try_from(d).ok())
        .map(|nd| nd.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|| format!("day-{}", td.days()))
}

/// Failure reason when centered asymptotic Newey-West/Bartlett HAC cannot be evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HacFailureReason {
    /// Fewer than `2` observations, `lag >= values.len()`, or non-finite input present.
    InsufficientObservations,
    /// Non-finite variance/tolerance internal failure.
    InvalidInput,
    /// Long-run variance fell below `-64 * (lag + 1) * f64::EPSILON * scale`.
    MaterialNegativeLongRunVariance,
    /// Computed standard error equals `0.0` (constant series).
    ZeroStandardError,
}

/// Core output of centered asymptotic Newey-West/Bartlett HAC inference.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HacInferenceResult {
    pub effect: f64,
    pub standard_error: f64,
    pub statistic: f64,
    pub observation_count: usize,
    pub raw_two_sided_p_value: f64,
}

fn map_hac_so_error(err: SoError) -> HacFailureReason {
    match err {
        SoError::NumericalInstability(_) => HacFailureReason::MaterialNegativeLongRunVariance,
        _ => HacFailureReason::InvalidInput,
    }
}

/// Centered asymptotic Newey-West/Bartlett HAC inference over already-measured
/// observations (`newey-west-centered.v1`, matching `sandwich::NeweyWest(..., prewhite=FALSE,
/// adjust=FALSE)`).
///
/// Delegates compensated `1 / n` Bartlett HAC variance estimation and tail-accurate normal
/// inference to `so-infer` / `so-stats` (zero `statrs`).
pub fn hac_inference(values: &[f64], lag: usize) -> Result<HacInferenceResult, HacFailureReason> {
    if values.len() < 2 || lag >= values.len() || values.iter().any(|value| !value.is_finite()) {
        return Err(HacFailureReason::InsufficientObservations);
    }
    let n = values.len();
    let ids: Vec<i64> = (0..n).map(|i| i as i64).collect();
    let sample = Sample::new(&ids, None)
        .and_then(|s| s.with_time_axis(&ids))
        .map_err(|_| HacFailureReason::InvalidInput)?;
    let rows = sample.rows();
    let est = so_stats::mean_estimate(&rows, values).map_err(map_hac_so_error)?;
    let req = InferenceRequest::new(InferenceVcov::Hac(HacSpec {
        kernel: HacKernel::Bartlett,
        bandwidth: HacBandwidth::FixedLags(lag),
    }));
    let inf = est.infer(&req).map_err(map_hac_so_error)?;
    if inf.status == InferenceStatus::Degenerate {
        return Err(HacFailureReason::ZeroStandardError);
    }
    let standard_error = inf.std_error.ok_or(HacFailureReason::InvalidInput)?;
    if !standard_error.is_finite() || standard_error <= 0.0 {
        return Err(HacFailureReason::ZeroStandardError);
    }
    let statistic = inf.statistic.ok_or(HacFailureReason::InvalidInput)?;
    let raw_two_sided_p_value = if inf.p_value_underflow {
        0.0
    } else {
        inf.p_value.ok_or(HacFailureReason::InvalidInput)?
    };
    Ok(HacInferenceResult {
        effect: inf.estimate,
        standard_error,
        statistic,
        observation_count: n,
        raw_two_sided_p_value,
    })
}

/// Calendar-year or IS/OOS sub-slice Rank IC summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct YearlyRankIc {
    pub days: usize,
    pub mean_rank_ic: f64,
    pub ann_icir: f64,
    pub win_rate: f64,
}

/// Multi-horizon streaming cross-sectional Rank IC summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankIcSummary {
    pub horizon: usize,
    pub scored_days: usize,
    pub mean_rank_ic: f64,
    pub std_rank_ic: f64,
    pub ann_icir: f64,
    pub t_stat: f64,
    pub t_stat_hac: f64,
    pub p_value: f64,
    pub positive_ic_rate: f64,
    pub by_year: BTreeMap<String, YearlyRankIc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_summary: Option<YearlyRankIc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oos_summary: Option<YearlyRankIc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dates: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub daily_ic: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cum_ic: Option<Vec<f64>>,
}

/// Cross-sectional factor rank autocorrelation summary at primary `lag` and `lag = 1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankAutocorrSummary {
    pub lag: usize,
    pub mean: f64,
    pub lag_1_mean: f64,
    pub scored_days: usize,
    pub lag_1_scored_days: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_mean: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oos_mean: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_lag_1_mean: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oos_lag_1_mean: Option<f64>,
}

/// Compute IID sample-std t-statistic and small-sample DOF-adjusted (`n / (n - 1)`)
/// Newey-West/Bartlett HAC t-statistic `(t_stat, t_stat_hac)` with
/// `max_lag = horizon.saturating_sub(1).min(n - 1)`.
///
/// Distinct from asymptotic unadjusted [`hac_inference`]: guarantees `t_stat_hac == t_stat`
/// identically at `horizon <= 1` (`max_lag == 0`).
fn compute_t_stats(ics: &[f64], mean_ic: f64, std_ic: f64, horizon: usize) -> (f64, f64) {
    let n = ics.len();
    if n < 2 {
        return (0.0, 0.0);
    }
    let nf = n as f64;
    let t_stat = if std_ic > 1e-12 {
        mean_ic / (std_ic / nf.sqrt())
    } else {
        0.0
    };
    let max_lag = horizon.saturating_sub(1).min(n - 1);
    if max_lag == 0 {
        return (t_stat, t_stat);
    }
    let gamma0: f64 = ics.iter().map(|&x| (x - mean_ic).powi(2)).sum::<f64>() / nf;
    let mut lrv = gamma0;
    for lag in 1..=max_lag {
        let w = 1.0 - (lag as f64) / ((max_lag + 1) as f64);
        let mut cov = 0.0_f64;
        for t in lag..n {
            cov += (ics[t] - mean_ic) * (ics[t - lag] - mean_ic);
        }
        lrv += 2.0 * w * (cov / nf);
    }
    // Small-sample degrees-of-freedom factor n / (n - 1) so lag == 0 matches IID exactly.
    let lrv_dof = (lrv * (nf / (nf - 1.0))).max(0.0);
    let se_hac = (lrv_dof / nf).sqrt();
    let t_stat_hac = if se_hac > 1e-12 {
        mean_ic / se_hac
    } else {
        0.0
    };
    (t_stat, t_stat_hac)
}

/// Summarize an IC slice (`days`, `mean_rank_ic`, `ann_icir = mean / std * sqrt(252 / horizon)`,
/// `win_rate`).
#[must_use]
pub fn summarize_ic_slice(vals: &[f64], horizon: usize) -> YearlyRankIc {
    let k = vals.len();
    if k == 0 {
        return YearlyRankIc {
            days: 0,
            mean_rank_ic: 0.0,
            ann_icir: 0.0,
            win_rate: 0.0,
        };
    }
    let m = so_stats::mean(vals).unwrap_or_else(|_| vals.iter().sum::<f64>() / (k as f64));
    let sd = if k > 1 {
        so_stats::std_dev(vals, 1).unwrap_or(f64::NAN)
    } else {
        0.0
    };
    let ann_scale = (TRADING_DAYS_PER_YEAR / (horizon.max(1) as f64)).sqrt();
    let ir = if sd > 1e-12 { m / sd * ann_scale } else { 0.0 };
    let wr = (vals.iter().filter(|&&x| x > 0.0).count() as f64) / (k as f64);
    YearlyRankIc {
        days: k,
        mean_rank_ic: m,
        ann_icir: ir,
        win_rate: wr,
    }
}

/// Streaming `O(N)`-buffer cross-sectional Rank IC evaluator supporting arbitrary holding
/// horizons (`horizon >= 1`), forward-VWAP (`forward_step = true`: `p[t+h]/p[t] - 1`,
/// settled at `dates[t+h]`) and close (`forward_step = false`: `p[t+h-1]/p[t-1] - 1`,
/// settled at `dates[t+h-1]`) conventions, settlement-date-aligned IS/OOS splits, calendar
/// year breakdown, IID & Bartlett HAC t-statistics, and optional daily/cumulative IC series.
///
/// Bounds-safe: returns an empty [`RankIcSummary`] (`scored_days == 0`) instead of panicking
/// if `n_dates * n_assets` overflows or any input slice is shorter than required.
#[allow(
    clippy::too_many_arguments,
    reason = "Mirrors canonical streaming panel Rank IC evaluation contract across 9 production call sites"
)]
#[must_use]
pub fn summarize_rank_ic_streaming(
    dates: &[TradingDate],
    values: &[f64],
    valid_mask: &[bool],
    prices: &[f64],
    forward_step: bool,
    horizon: usize,
    n_dates: usize,
    n_assets: usize,
    start_t: usize,
    oos_start: Option<Date>,
    return_series: bool,
) -> RankIcSummary {
    let h = horizon.max(1);
    let cells = n_dates.checked_mul(n_assets);
    let shape_ok = cells.is_some_and(|c| {
        dates.len() >= n_dates && values.len() >= c && valid_mask.len() >= c && prices.len() >= c
    });
    if !shape_ok {
        return RankIcSummary {
            horizon: h,
            scored_days: 0,
            mean_rank_ic: 0.0,
            std_rank_ic: 0.0,
            ann_icir: 0.0,
            t_stat: 0.0,
            t_stat_hac: 0.0,
            p_value: 1.0,
            positive_ic_rate: 0.0,
            by_year: BTreeMap::new(),
            is_summary: oos_start.map(|_| summarize_ic_slice(&[], h)),
            oos_summary: oos_start.map(|_| summarize_ic_slice(&[], h)),
            dates: return_series.then(Vec::new),
            daily_ic: return_series.then(Vec::new),
            cum_ic: return_series.then(Vec::new),
        };
    }

    let min_ic_obs = if n_assets >= 20 { 20 } else { 2 };
    let cap = n_dates.saturating_sub(start_t);
    let mut ics = Vec::with_capacity(cap);
    let mut ic_dates: Vec<String> = if return_series {
        Vec::with_capacity(cap)
    } else {
        Vec::new()
    };
    let mut by_year_raw: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut is_ics: Vec<f64> = Vec::new();
    let mut oos_ics: Vec<f64> = Vec::new();
    let mut f_buf = Vec::with_capacity(n_assets);
    let mut r_buf = Vec::with_capacity(n_assets);

    for t in start_t..n_dates {
        let (p0_row, p1_row, settle_date) = if forward_step {
            let end_t = t.saturating_add(h);
            if end_t >= n_dates {
                continue;
            }
            (t * n_assets, end_t * n_assets, dates[end_t])
        } else {
            let end_t = t.saturating_add(h - 1);
            if t == 0 || end_t >= n_dates {
                continue;
            }
            ((t - 1) * n_assets, end_t * n_assets, dates[end_t])
        };
        let row_off = t * n_assets;
        f_buf.clear();
        r_buf.clear();
        for i in 0..n_assets {
            if !valid_mask[row_off + i] {
                continue;
            }
            let v = values[row_off + i];
            if !v.is_finite() {
                continue;
            }
            let p0 = prices[p0_row + i];
            let p1 = prices[p1_row + i];
            if p0.is_finite() && p0 > 0.0 && p1.is_finite() && p1 > 0.0 {
                let r = p1 / p0 - 1.0;
                if r.is_finite() {
                    f_buf.push(v);
                    r_buf.push(r);
                }
            }
        }
        if f_buf.len() < min_ic_obs {
            continue;
        }
        if let Some(ic) = rank_ic(&f_buf, &r_buf) {
            ics.push(ic);
            if return_series {
                ic_dates.push(format_trading_ymd(settle_date));
            }
            let yr = Date::try_from(settle_date)
                .ok()
                .and_then(|d| chrono::NaiveDate::try_from(d).ok())
                .map(|nd| format!("{:04}", nd.year()))
                .unwrap_or_else(|| "0000".to_string());
            by_year_raw.entry(yr).or_default().push(ic);
            if let Some(split) = oos_start {
                if settle_date < TradingDate::from(split) {
                    is_ics.push(ic);
                } else {
                    oos_ics.push(ic);
                }
            }
        }
    }

    let n = ics.len();
    let mean_ic = if n > 0 {
        so_stats::mean(&ics).unwrap_or(0.0)
    } else {
        0.0
    };
    let std_ic = if n > 1 {
        so_stats::std_dev(&ics, 1).unwrap_or(0.0)
    } else {
        0.0
    };
    let ann_scale = (TRADING_DAYS_PER_YEAR / (h as f64)).sqrt();
    let ann_icir = if std_ic > 1e-12 {
        mean_ic / std_ic * ann_scale
    } else {
        0.0
    };
    let (t_stat, t_stat_hac) = compute_t_stats(&ics, mean_ic, std_ic, h);
    let p_value = if n > 1 && t_stat_hac.is_finite() {
        two_sided_normal_p(t_stat_hac)
    } else {
        1.0
    };
    let positive_ic_rate = if n > 0 {
        (ics.iter().filter(|&&x| x > 0.0).count() as f64) / (n as f64)
    } else {
        0.0
    };

    let mut by_year = BTreeMap::new();
    for (yr, vals) in by_year_raw {
        let s = summarize_ic_slice(&vals, h);
        by_year.insert(
            yr,
            YearlyRankIc {
                days: s.days,
                mean_rank_ic: (s.mean_rank_ic * 100_000.0).round() / 100_000.0,
                ann_icir: (s.ann_icir * 1000.0).round() / 1000.0,
                win_rate: (s.win_rate * 10_000.0).round() / 10_000.0,
            },
        );
    }
    let (is_summary, oos_summary) = if oos_start.is_some() {
        (
            Some(summarize_ic_slice(&is_ics, h)),
            Some(summarize_ic_slice(&oos_ics, h)),
        )
    } else {
        (None, None)
    };

    let (dates_opt, daily_opt, cum_opt) = if return_series {
        let mut cum = Vec::with_capacity(ics.len());
        let mut acc = 0.0_f64;
        for &v in &ics {
            acc += v;
            cum.push(acc);
        }
        (Some(ic_dates), Some(ics), Some(cum))
    } else {
        (None, None, None)
    };

    RankIcSummary {
        horizon: h,
        scored_days: n,
        mean_rank_ic: mean_ic,
        std_rank_ic: std_ic,
        ann_icir,
        t_stat,
        t_stat_hac,
        p_value,
        positive_ic_rate,
        by_year,
        is_summary,
        oos_summary,
        dates: dates_opt,
        daily_ic: daily_opt,
        cum_ic: cum_opt,
    }
}

fn summarize_rank_autocorr_lag(
    dates: &[TradingDate],
    values: &[f64],
    valid_mask: &[bool],
    (n_dates, n_assets): (usize, usize),
    start_t: usize,
    lag: usize,
    oos_start: Option<Date>,
) -> (f64, usize, Option<f64>, Option<f64>) {
    let lag = lag.max(1);
    let cells = n_dates.checked_mul(n_assets);
    let shape_ok =
        cells.is_some_and(|c| dates.len() >= n_dates && values.len() >= c && valid_mask.len() >= c);
    if !shape_ok {
        return (0.0, 0, oos_start.map(|_| 0.0), oos_start.map(|_| 0.0));
    }

    let mut prev_buf = Vec::with_capacity(n_assets);
    let mut curr_buf = Vec::with_capacity(n_assets);
    let mut sum_all = 0.0_f64;
    let mut n_all = 0usize;
    let mut sum_is = 0.0_f64;
    let mut n_is = 0usize;
    let mut sum_oos = 0.0_f64;
    let mut n_oos = 0usize;

    for (t, date) in dates
        .iter()
        .enumerate()
        .take(n_dates)
        .skip(start_t.saturating_add(lag))
    {
        let prev_off = (t - lag) * n_assets;
        let curr_off = t * n_assets;
        prev_buf.clear();
        curr_buf.clear();
        for i in 0..n_assets {
            if valid_mask[prev_off + i] && valid_mask[curr_off + i] {
                let vp = values[prev_off + i];
                let vc = values[curr_off + i];
                if vp.is_finite() && vc.is_finite() {
                    prev_buf.push(vp);
                    curr_buf.push(vc);
                }
            }
        }
        if prev_buf.len() < 2 {
            continue;
        }
        if let Some(rho) = rank_ic(&prev_buf, &curr_buf) {
            sum_all += rho;
            n_all += 1;
            if let Some(split) = oos_start {
                if *date < TradingDate::from(split) {
                    sum_is += rho;
                    n_is += 1;
                } else {
                    sum_oos += rho;
                    n_oos += 1;
                }
            }
        }
    }
    let mean = if n_all > 0 {
        sum_all / (n_all as f64)
    } else {
        0.0
    };
    let (is_mean, oos_mean) = if oos_start.is_some() {
        (
            Some(if n_is > 0 {
                sum_is / (n_is as f64)
            } else {
                0.0
            }),
            Some(if n_oos > 0 {
                sum_oos / (n_oos as f64)
            } else {
                0.0
            }),
        )
    } else {
        (None, None)
    };
    (mean, n_all, is_mean, oos_mean)
}

/// Compute primary-lag (`rebalance_every.max(1)`) and 1-day (`lag = 1`) rank autocorrelation
/// summary (reusing primary results without redundant recomputation when `lag == 1`).
#[allow(
    clippy::too_many_arguments,
    reason = "Mirrors canonical rank autocorrelation summary contract from quantile backtests"
)]
#[must_use]
pub fn summarize_rank_autocorr(
    dates: &[TradingDate],
    values: &[f64],
    valid_mask: &[bool],
    n_dates: usize,
    n_assets: usize,
    start_t: usize,
    rebalance_every: usize,
    oos_start: Option<Date>,
) -> RankAutocorrSummary {
    let lag = rebalance_every.max(1);
    let (mean, scored_days, is_mean, oos_mean) = summarize_rank_autocorr_lag(
        dates,
        values,
        valid_mask,
        (n_dates, n_assets),
        start_t,
        lag,
        oos_start,
    );
    let (lag_1_mean, lag_1_scored_days, is_lag_1_mean, oos_lag_1_mean) = if lag == 1 {
        (mean, scored_days, is_mean, oos_mean)
    } else {
        summarize_rank_autocorr_lag(
            dates,
            values,
            valid_mask,
            (n_dates, n_assets),
            start_t,
            1,
            oos_start,
        )
    };
    RankAutocorrSummary {
        lag,
        mean,
        lag_1_mean,
        scored_days,
        lag_1_scored_days,
        is_mean,
        oos_mean,
        is_lag_1_mean,
        oos_lag_1_mean,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Closed-form rational reference for Newey-West/Bartlett (lag=1, prewhite=FALSE, adjust=FALSE)
    /// on the 14-point binary series `[1, 1, -1, 1, 1, 1, -1, 1, 1, 1, 1, -1, 1, -1]`:
    /// - mean   = 3 / 7
    /// - gamma0 = 40 / 49, gamma1 = -92 / 343 => lrv = 188 / 343
    /// - se     = sqrt(94) / 49
    /// - z      = 21 / sqrt(94)
    /// - p      = 2 * Phi(-|z|) = erfc(21 / sqrt(188))
    #[test]
    fn hac_inference_matches_exact_closed_form_rational_bartlett() {
        let series = [
            1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0,
        ];
        let res = hac_inference(&series, 1).expect("evaluated HAC");
        let exp_effect = 3.0 / 7.0;
        let exp_se = 94.0_f64.sqrt() / 49.0;
        let exp_z = 21.0 / 94.0_f64.sqrt();
        let exp_p = 0.030_312_362_447_326_924;

        assert_eq!(res.observation_count, 14);
        assert!((res.effect - exp_effect).abs() < 1e-15);
        assert!((res.standard_error - exp_se).abs() < 1e-15);
        assert!((res.statistic - exp_z).abs() < 1e-14);
        assert!((res.raw_two_sided_p_value - exp_p).abs() < 1e-14);
    }

    #[test]
    fn hac_inference_rejects_degenerate_and_negative_lrv_cases() {
        assert_eq!(
            hac_inference(&[0.5], 0),
            Err(HacFailureReason::InsufficientObservations)
        );
        assert_eq!(
            hac_inference(&[0.1, 0.2], 2),
            Err(HacFailureReason::InsufficientObservations)
        );
        assert_eq!(
            hac_inference(&[0.1, f64::NAN, 0.2], 1),
            Err(HacFailureReason::InsufficientObservations)
        );
        assert_eq!(
            hac_inference(&[0.05, 0.05, 0.05, 0.05], 1),
            Err(HacFailureReason::ZeroStandardError)
        );

        assert_eq!(
            map_hac_so_error(SoError::NumericalInstability("negative lrv".to_owned())),
            HacFailureReason::MaterialNegativeLongRunVariance
        );
        assert_eq!(
            map_hac_so_error(SoError::InvalidInput("invalid hac input".to_owned())),
            HacFailureReason::InvalidInput
        );
        // Extreme statistic triggers p-value underflow -> maps cleanly to 0.0.
        let extreme: Vec<f64> = (0..100)
            .map(|i| 100.0 + if i % 2 == 0 { 1e-3 } else { -1e-3 })
            .collect();
        let ext_res = hac_inference(&extreme, 1).expect("extreme HAC");
        assert_eq!(ext_res.raw_two_sided_p_value, 0.0);
    }

    #[test]
    fn streaming_rank_ic_hac_t_stats_and_rank_autocorr_contracts() {
        // Convention B compute_t_stats: horizon == 1 matches IID identically; horizon > 1 applies n/(n-1) Bartlett.
        let ics = [0.05, 0.04, 0.06, 0.03, 0.05, 0.07];
        let mean = ics.iter().sum::<f64>() / 6.0;
        let std = (ics.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 5.0).sqrt();
        let (t1, th1) = compute_t_stats(&ics, mean, std, 1);
        assert_eq!(t1.to_bits(), th1.to_bits());
        let (t3, th3) = compute_t_stats(&ics, mean, std, 3);
        assert_eq!(t3.to_bits(), t1.to_bits());
        assert!(th3.is_finite() && th3 > 0.0);
        assert_eq!(compute_t_stats(&[0.05], 0.05, 0.0, 2), (0.0, 0.0));

        // summarize_ic_slice contract.
        let slice = summarize_ic_slice(&ics, 5);
        assert_eq!(slice.days, 6);
        assert!((slice.mean_rank_ic - mean).abs() < 1e-15);
        let exp_icir = mean / std * (TRADING_DAYS_PER_YEAR / 5.0).sqrt();
        assert!((slice.ann_icir - exp_icir).abs() < 1e-14);
        assert_eq!(slice.win_rate, 1.0);
        assert_eq!(summarize_ic_slice(&[], 1).days, 0);

        // Streaming Rank IC (forward_step = true & false, multi-horizon, settlement-date OOS split, bounds safety).
        let n_dates = 6;
        let n_assets = 25;
        let dates: Vec<TradingDate> = (0..n_dates)
            .map(|d| TradingDate::from_days(19_500 + d as u64))
            .collect();
        let mut values = vec![f64::NAN; n_dates * n_assets];
        let mut valid_mask = vec![false; n_dates * n_assets];
        let mut prices = vec![10.0_f64; n_dates * n_assets];
        for t in 0..n_dates {
            for i in 0..n_assets {
                let idx = t * n_assets + i;
                prices[idx] = 10.0 + 0.25 * (t as f64) + 0.05 * (((t * i) % 13) as f64);
                if t >= 1 && (t + i) % 11 != 0 {
                    values[idx] = ((i * 7 + t * 3) % 19) as f64 - 9.0;
                    valid_mask[idx] = true;
                }
            }
        }
        let oos_cut = Date(dates[n_dates / 2].days() as u32);
        let ic_fwd = summarize_rank_ic_streaming(
            &dates,
            &values,
            &valid_mask,
            &prices,
            true,
            1,
            n_dates,
            n_assets,
            1,
            Some(oos_cut),
            true,
        );
        assert_eq!(ic_fwd.horizon, 1);
        assert_eq!(ic_fwd.scored_days, n_dates - 2);
        assert_eq!(
            ic_fwd.dates.as_ref().expect("dates").len(),
            ic_fwd.scored_days
        );
        assert_eq!(
            ic_fwd.is_summary.as_ref().expect("is").days
                + ic_fwd.oos_summary.as_ref().expect("oos").days,
            ic_fwd.scored_days
        );

        let ic_h3 = summarize_rank_ic_streaming(
            &dates,
            &values,
            &valid_mask,
            &prices,
            true,
            3,
            n_dates,
            n_assets,
            1,
            Some(oos_cut),
            true,
        );
        assert_eq!(ic_h3.horizon, 3);
        assert_eq!(ic_h3.scored_days, n_dates - 4);
        assert_eq!(
            ic_h3.dates.as_ref().expect("dates")[0],
            format_trading_ymd(dates[4])
        );

        // Bounds-safe on undersized slices (no panic).
        let empty = summarize_rank_ic_streaming(
            &dates[..2],
            &values,
            &valid_mask,
            &prices,
            true,
            1,
            n_dates,
            n_assets,
            1,
            None,
            false,
        );
        assert_eq!(empty.scored_days, 0);

        // Rank autocorrelation lag == 1 reuse and lag == 2 separation.
        let ac1 = summarize_rank_autocorr(
            &dates,
            &values,
            &valid_mask,
            n_dates,
            n_assets,
            1,
            1,
            Some(oos_cut),
        );
        assert_eq!(ac1.lag, 1);
        assert_eq!(ac1.scored_days, ac1.lag_1_scored_days);
        assert_eq!(ac1.mean.to_bits(), ac1.lag_1_mean.to_bits());
        let ac2 = summarize_rank_autocorr(
            &dates,
            &values,
            &valid_mask,
            n_dates,
            n_assets,
            1,
            2,
            Some(oos_cut),
        );
        assert_eq!(ac2.lag, 2);
        assert_eq!(ac2.lag_1_scored_days, ac1.scored_days);
        assert!(ac2.scored_days < ac2.lag_1_scored_days);
    }
}
