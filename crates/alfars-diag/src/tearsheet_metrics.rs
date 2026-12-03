//! Multi-granularity PM tearsheet and causal regime diagnostics (AF-061):
//! - Calendar-aggregated periodic tables (`compute_periodic_table`: Monthly / Weekly / Yearly)
//! - Year × Month return matrix with YTD (`compute_monthly_matrix`)
//! - Strictly backward-looking rolling metrics (`compute_rolling_metrics`)
//! - 4-layer PM tearsheet (`compute_pm_tearsheet`) with strictly causal expanding-quantile
//!   benchmark volatility regimes (zero full-sample lookahead).

use chrono::{Datelike, NaiveDate};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Aligned daily backtest time-series inputs for tearsheet diagnostics.
#[derive(Debug, Clone)]
pub struct BacktestSeriesInput<'a> {
    pub dates: &'a [NaiveDate],
    pub returns: &'a [f64],
    pub turnover_1way: Option<&'a [f64]>,
    pub cash_ratio: Option<&'a [f64]>,
    pub n_holdings: Option<&'a [f64]>,
}

/// Calendar aggregation frequency for `compute_periodic_table`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PeriodicFreq {
    Monthly,
    Weekly,
    Yearly,
}

/// One aggregated calendar period row in `compute_periodic_table`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeriodicRow {
    pub period: String,
    pub n_days: usize,
    pub ret: f64,
    pub vol_ann: f64,
    pub mdd: f64,
    pub to_1way_mean: f64,
    pub cash_mean: f64,
    pub bm_ret: f64,
    pub active_ret: f64,
    pub beat_bm: Option<bool>,
}

/// One calendar year row in `compute_monthly_matrix` (`months[0]` = Jan .. `months[11]` = Dec).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonthlyMatrixRow {
    pub year: i32,
    pub months: [f64; 12],
    pub ytd: f64,
}

/// One session row in `compute_rolling_metrics`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RollingMetricsRow {
    pub date: String,
    pub ret: f64,
    pub vol_ann: f64,
    pub sharpe: f64,
    pub mdd: f64,
    pub active_ret: f64,
    pub ir: f64,
    pub beta: f64,
}

/// One distinct peak-to-recovery (or unrecovered tail) drawdown episode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrawdownEpisode {
    pub peak_date: String,
    pub trough_date: String,
    pub recovery_date: Option<String>,
    pub depth: f64,
    pub duration_days: usize,
}

/// Annualized active return broken down by strictly causal benchmark volatility terciles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VolRegimeActiveRet {
    pub low: f64,
    pub mid: f64,
    pub high: f64,
    pub n_low: usize,
    pub n_mid: usize,
    pub n_high: usize,
}

/// 4-layer Portfolio Manager diagnostic tearsheet (AF-061).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PmTearsheet {
    // Layer 1 — Temporal Stability & Underwater Anatomy
    pub monthly_win_rate: f64,
    pub monthly_active_win_rate: f64,
    pub monthly_active_median: f64,
    pub worst_month: f64,
    pub max_losing_months_streak: usize,
    pub weekly_win_rate: f64,
    pub weekly_active_win_rate: f64,
    pub rolling_sharpe_p10: f64,
    pub rolling_sharpe_p25: f64,
    pub rolling_sharpe_median: f64,
    pub rolling_active_pos_pct: f64,
    pub max_underwater_days: usize,
    pub avg_drawdown: f64,
    pub ulcer_index: f64,
    pub top_drawdowns: Vec<DrawdownEpisode>,

    // Layer 2 — Daily Tail & Concentration Diagnostics
    pub ex_best_n_cagr: f64,
    pub ex_best_n_sharpe: f64,
    pub sortino: f64,
    pub skew: f64,
    pub excess_kurtosis: f64,
    pub cvar_95: f64,
    pub cvar_99: f64,
    pub worst_1d: f64,
    pub worst_5d: f64,
    pub tail_ratio: f64,
    pub gain_to_pain: f64,

    // Layer 3 — Benchmark & Causal Regime Decomposition
    pub corr: f64,
    pub beta: f64,
    pub jensen_alpha_ann: f64,
    pub active_cagr: f64,
    pub tracking_error_ann: f64,
    pub information_ratio: f64,
    pub up_capture_monthly: f64,
    pub down_capture_monthly: f64,
    pub up_capture_daily: f64,
    pub down_capture_daily: f64,
    pub vol_regime_active_ret: VolRegimeActiveRet,

    // Layer 4 — Portfolio & Execution Microstructure
    pub cash_mean: f64,
    pub cash_median: f64,
    pub cash_p90: f64,
    pub cash_max: f64,
    pub cash_pct_gt_20pct: f64,
    pub holdings_mean: f64,
    pub holdings_min: f64,
    pub holdings_max: f64,
    pub ret_per_turnover_bps: f64,
    pub active_ret_per_turnover_bps: f64,
}

/// Causal benchmark volatility tercile label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VolRegime {
    Low,
    Mid,
    High,
}

#[inline]
fn rf_at(rf: &[f64], idx: usize) -> f64 {
    if rf.is_empty() {
        0.0
    } else if rf.len() == 1 {
        rf[0]
    } else {
        rf.get(idx).copied().unwrap_or(f64::NAN)
    }
}

#[inline]
fn format_date(d: NaiveDate) -> String {
    format!("{:04}-{:02}-{:02}", d.year(), d.month(), d.day())
}

#[inline]
fn format_period(d: NaiveDate, freq: PeriodicFreq) -> String {
    match freq {
        PeriodicFreq::Monthly => format!("{:04}-{:02}", d.year(), d.month()),
        PeriodicFreq::Weekly => {
            let iw = d.iso_week();
            format!("{:04}-W{:02}", iw.year(), iw.week())
        }
        PeriodicFreq::Yearly => format!("{:04}", d.year()),
    }
}

fn compound_returns(rets: &[f64]) -> f64 {
    if rets.is_empty() {
        return f64::NAN;
    }
    let mut acc = 1.0_f64;
    for &r in rets {
        acc *= 1.0 + r;
    }
    let out = acc - 1.0;
    if out.is_finite() { out } else { f64::NAN }
}

fn cagr_from_returns(rets: &[f64], periods_per_year: f64) -> f64 {
    if rets.is_empty() || !periods_per_year.is_finite() || periods_per_year <= 0.0 {
        return f64::NAN;
    }
    let total = compound_returns(rets);
    if !total.is_finite() {
        return f64::NAN;
    }
    if total > -1.0 {
        let out = (1.0 + total).powf(periods_per_year / (rets.len() as f64)) - 1.0;
        if out.is_finite() { out } else { f64::NAN }
    } else {
        -1.0
    }
}

fn mean_slice(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return f64::NAN;
    }
    vals.iter().sum::<f64>() / (vals.len() as f64)
}

fn sample_std(vals: &[f64]) -> f64 {
    let n = vals.len();
    if n < 2 {
        return f64::NAN;
    }
    let m = mean_slice(vals);
    let ss: f64 = vals.iter().map(|&x| (x - m) * (x - m)).sum();
    (ss / ((n - 1) as f64)).max(0.0).sqrt()
}

fn max_drawdown_from_returns(rets: &[f64]) -> f64 {
    if rets.is_empty() {
        return f64::NAN;
    }
    let mut equity = 1.0_f64;
    let mut peak = 1.0_f64;
    let mut mdd = 0.0_f64;
    for &r in rets {
        equity *= 1.0 + r;
        if equity > peak {
            peak = equity;
        }
        let dd = if peak > 0.0 { equity / peak - 1.0 } else { 0.0 };
        if dd < mdd {
            mdd = dd;
        }
    }
    mdd
}

/// Linear-interpolation quantile on an already-sorted slice of finite values
/// (matching NumPy/Pandas `method="linear"`).
fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn quantile_unsorted(vals: &[f64], q: f64) -> f64 {
    let mut clean: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if clean.is_empty() {
        return f64::NAN;
    }
    clean.sort_by(f64::total_cmp);
    quantile_sorted(&clean, q)
}

fn slice_group_mean(opt_slice: Option<&[f64]>, idxs: &[usize]) -> f64 {
    let Some(s) = opt_slice else {
        return f64::NAN;
    };
    let mut sum = 0.0_f64;
    let mut cnt = 0_usize;
    for &i in idxs {
        if let Some(&v) = s.get(i)
            && v.is_finite()
        {
            sum += v;
            cnt += 1;
        }
    }
    if cnt > 0 {
        sum / (cnt as f64)
    } else {
        f64::NAN
    }
}

/// Aggregate daily simple returns into calendar Monthly, Weekly (ISO), or Yearly rows
/// via exact geometric compounding `prod(1 + r_t) - 1`.
pub fn compute_periodic_table(
    input: &BacktestSeriesInput,
    freq: PeriodicFreq,
    benchmark: Option<&[f64]>,
    periods_per_year: f64,
) -> Vec<PeriodicRow> {
    let n = input.dates.len().min(input.returns.len());
    if n == 0 {
        return Vec::new();
    }

    let valid_ppy = periods_per_year.is_finite() && periods_per_year > 0.0;
    let sqrt_p = if valid_ppy {
        periods_per_year.sqrt()
    } else {
        f64::NAN
    };

    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, &d) in input.dates.iter().enumerate().take(n) {
        let key = format_period(d, freq);
        groups.entry(key).or_default().push(i);
    }

    let mut rows = Vec::with_capacity(groups.len());
    for (period, idxs) in groups {
        let rets: Vec<f64> = idxs
            .iter()
            .filter_map(|&i| {
                let r = input.returns[i];
                if r.is_finite() { Some(r) } else { None }
            })
            .collect();
        let ret = compound_returns(&rets);
        let vol_ann = if valid_ppy && rets.len() >= 2 {
            sample_std(&rets) * sqrt_p
        } else {
            f64::NAN
        };
        let mdd = max_drawdown_from_returns(&rets);
        let to_1way_mean = slice_group_mean(input.turnover_1way, &idxs);
        let cash_mean = slice_group_mean(input.cash_ratio, &idxs);

        let (bm_ret, active_ret, beat_bm) = if let Some(bm) = benchmark {
            let bm_rets: Vec<f64> = idxs
                .iter()
                .filter_map(|&i| bm.get(i).copied().filter(|v| v.is_finite()))
                .collect();
            let b_ret = compound_returns(&bm_rets);
            let a_ret = if ret.is_finite() && b_ret.is_finite() {
                ret - b_ret
            } else {
                f64::NAN
            };
            let beat = if a_ret.is_finite() {
                Some(a_ret > 0.0)
            } else {
                None
            };
            (b_ret, a_ret, beat)
        } else {
            (f64::NAN, f64::NAN, None)
        };

        rows.push(PeriodicRow {
            period,
            n_days: idxs.len(),
            ret,
            vol_ann,
            mdd,
            to_1way_mean,
            cash_mean,
            bm_ret,
            active_ret,
            beat_bm,
        });
    }
    rows
}

/// Build a calendar Year × Month (`Jan..Dec` + `YTD`) compounded return matrix.
pub fn compute_monthly_matrix(input: &BacktestSeriesInput) -> Vec<MonthlyMatrixRow> {
    let n = input.dates.len().min(input.returns.len());
    if n == 0 {
        return Vec::new();
    }

    let mut by_year: BTreeMap<i32, [Vec<f64>; 12]> = BTreeMap::new();
    for i in 0..n {
        let r = input.returns[i];
        let d = input.dates[i];
        let entry = by_year
            .entry(d.year())
            .or_insert_with(|| std::array::from_fn(|_| Vec::new()));
        if r.is_finite() {
            entry[d.month0() as usize].push(r);
        }
    }

    let mut rows = Vec::with_capacity(by_year.len());
    for (year, month_buckets) in by_year {
        let mut months = [f64::NAN; 12];
        let mut ytd_acc = 1.0_f64;
        let mut has_any = false;
        for (m_idx, bucket) in month_buckets.iter().enumerate() {
            if !bucket.is_empty() {
                let m_ret = compound_returns(bucket);
                months[m_idx] = m_ret;
                if m_ret.is_finite() {
                    ytd_acc *= 1.0 + m_ret;
                    has_any = true;
                }
            }
        }
        let ytd = if has_any && ytd_acc.is_finite() {
            ytd_acc - 1.0
        } else {
            f64::NAN
        };
        rows.push(MonthlyMatrixRow { year, months, ytd });
    }
    rows
}

/// Compute strictly backward-looking rolling `window`-session metrics `[t - window + 1 ..= t]`.
///
/// Rows with `t + 1 < window` have `NaN` for all numeric metrics. `rf` is per-period
/// risk-free return (empty = `0.0`, length 1 = constant per-period rate, else date-aligned).
pub fn compute_rolling_metrics(
    input: &BacktestSeriesInput,
    window: usize,
    benchmark: Option<&[f64]>,
    rf: &[f64],
    periods_per_year: f64,
) -> Vec<RollingMetricsRow> {
    let n = input.dates.len().min(input.returns.len());
    if n == 0 {
        return Vec::new();
    }

    let valid_cfg = window > 0 && periods_per_year.is_finite() && periods_per_year > 0.0;
    let sqrt_p = if valid_cfg {
        periods_per_year.sqrt()
    } else {
        f64::NAN
    };

    let mut rows = Vec::with_capacity(n);
    for t in 0..n {
        let date = format_date(input.dates[t]);
        if !valid_cfg || t + 1 < window {
            rows.push(RollingMetricsRow {
                date,
                ret: f64::NAN,
                vol_ann: f64::NAN,
                sharpe: f64::NAN,
                mdd: f64::NAN,
                active_ret: f64::NAN,
                ir: f64::NAN,
                beta: f64::NAN,
            });
            continue;
        }

        let start = t + 1 - window;
        let mut rets = Vec::with_capacity(window);
        let mut ex_rets = Vec::with_capacity(window);
        for (i, &r) in input.returns.iter().enumerate().take(t + 1).skip(start) {
            if r.is_finite() {
                rets.push(r);
                let rf_i = rf_at(rf, i);
                if rf_i.is_finite() {
                    ex_rets.push(r - rf_i);
                }
            }
        }

        let ret = compound_returns(&rets);
        let vol_ann = if rets.len() >= 2 {
            sample_std(&rets) * sqrt_p
        } else {
            f64::NAN
        };
        let sharpe = if ex_rets.len() >= 2 {
            let sd = sample_std(&ex_rets);
            if sd > 1e-15 {
                (mean_slice(&ex_rets) / sd) * sqrt_p
            } else {
                f64::NAN
            }
        } else {
            f64::NAN
        };
        let mdd = max_drawdown_from_returns(&rets);

        let (active_ret, ir, beta) = if let Some(bm) = benchmark {
            let mut r_pair = Vec::with_capacity(window);
            let mut b_pair = Vec::with_capacity(window);
            let mut r_ex_pair = Vec::with_capacity(window);
            let mut b_ex_pair = Vec::with_capacity(window);
            let mut active = Vec::with_capacity(window);

            for (i, &r) in input.returns.iter().enumerate().take(t + 1).skip(start) {
                if let Some(&b) = bm.get(i)
                    && r.is_finite()
                    && b.is_finite()
                {
                    r_pair.push(r);
                    b_pair.push(b);
                    active.push(r - b);
                    let rf_i = rf_at(rf, i);
                    if rf_i.is_finite() {
                        r_ex_pair.push(r - rf_i);
                        b_ex_pair.push(b - rf_i);
                    }
                }
            }

            let a_ret = if !r_pair.is_empty() {
                let cr = compound_returns(&r_pair);
                let cb = compound_returns(&b_pair);
                if cr.is_finite() && cb.is_finite() {
                    cr - cb
                } else {
                    f64::NAN
                }
            } else {
                f64::NAN
            };

            let ir_val = if active.len() >= 2 {
                let te = sample_std(&active);
                if te > 1e-15 {
                    (mean_slice(&active) / te) * sqrt_p
                } else {
                    f64::NAN
                }
            } else {
                f64::NAN
            };

            let beta_val = compute_beta(&r_ex_pair, &b_ex_pair);
            (a_ret, ir_val, beta_val)
        } else {
            (f64::NAN, f64::NAN, f64::NAN)
        };

        rows.push(RollingMetricsRow {
            date,
            ret,
            vol_ann,
            sharpe,
            mdd,
            active_ret,
            ir,
            beta,
        });
    }
    rows
}

fn compute_beta(r: &[f64], bm: &[f64]) -> f64 {
    let n = r.len().min(bm.len());
    if n < 2 {
        return f64::NAN;
    }
    let mr = mean_slice(&r[..n]);
    let mb = mean_slice(&bm[..n]);
    let mut cov_ss = 0.0_f64;
    let mut bm_ss = 0.0_f64;
    for i in 0..n {
        let dr = r[i] - mr;
        let db = bm[i] - mb;
        cov_ss += dr * db;
        bm_ss += db * db;
    }
    let bm_std = (bm_ss / ((n - 1) as f64)).max(0.0).sqrt();
    if bm_std > 1e-15 && bm_ss > 0.0 {
        cov_ss / bm_ss
    } else {
        f64::NAN
    }
}

fn compute_corr(r: &[f64], bm: &[f64]) -> f64 {
    let n = r.len().min(bm.len());
    if n < 2 {
        return f64::NAN;
    }
    let mr = mean_slice(&r[..n]);
    let mb = mean_slice(&bm[..n]);
    let mut cov_ss = 0.0_f64;
    let mut r_ss = 0.0_f64;
    let mut b_ss = 0.0_f64;
    for i in 0..n {
        let dr = r[i] - mr;
        let db = bm[i] - mb;
        cov_ss += dr * db;
        r_ss += dr * dr;
        b_ss += db * db;
    }
    let r_std = (r_ss / ((n - 1) as f64)).max(0.0).sqrt();
    let b_std = (b_ss / ((n - 1) as f64)).max(0.0).sqrt();
    if r_std > 1e-15 && b_std > 1e-15 {
        (cov_ss / (r_ss * b_ss).sqrt()).clamp(-1.0, 1.0)
    } else {
        f64::NAN
    }
}

/// Strictly causal benchmark volatility regime classifier (PIT-safe):
/// - Computes trailing 20-session realized vol `rv20[t]` strictly from `bm[t-19..=t]` (`<= t`).
/// - Classifies day `t` into `Low`/`Mid`/`High` strictly using expanding 1/3 and 2/3
///   quantiles of `rv20[..=t]`, guaranteeing bit-exact truncation invariance.
pub fn classify_vol_regimes_causal(bm: &[f64]) -> Vec<Option<VolRegime>> {
    const RV_WINDOW: usize = 20;
    let n = bm.len();
    let mut labels = vec![None; n];
    let mut seen_rv_sorted: Vec<f64> = Vec::with_capacity(n);

    for t in 0..n {
        if t + 1 < RV_WINDOW || !bm[t].is_finite() {
            continue;
        }
        let start = t + 1 - RV_WINDOW;
        let mut win = Vec::with_capacity(RV_WINDOW);
        for &v in &bm[start..=t] {
            if v.is_finite() {
                win.push(v);
            }
        }
        if win.len() < 2 {
            continue;
        }
        let rv = sample_std(&win);
        if !rv.is_finite() {
            continue;
        }
        // Maintain sorted expanding history of rv20[..=t].
        let pos = seen_rv_sorted.partition_point(|&x| x < rv);
        seen_rv_sorted.insert(pos, rv);

        let q33 = quantile_sorted(&seen_rv_sorted, 1.0 / 3.0);
        let q67 = quantile_sorted(&seen_rv_sorted, 2.0 / 3.0);
        let regime = if rv <= q33 {
            VolRegime::Low
        } else if rv <= q67 {
            VolRegime::Mid
        } else {
            VolRegime::High
        };
        labels[t] = Some(regime);
    }
    labels
}

fn compute_capture_ratios(strat_rets: &[f64], bm_rets: &[f64]) -> (f64, f64) {
    let mut up_s = 1.0_f64;
    let mut up_b = 1.0_f64;
    let mut up_cnt = 0_usize;

    let mut dn_s = 1.0_f64;
    let mut dn_b = 1.0_f64;
    let mut dn_cnt = 0_usize;

    for (&s, &b) in strat_rets.iter().zip(bm_rets.iter()) {
        if !s.is_finite() || !b.is_finite() {
            continue;
        }
        if b > 0.0 {
            up_s *= 1.0 + s;
            up_b *= 1.0 + b;
            up_cnt += 1;
        } else if b < 0.0 {
            dn_s *= 1.0 + s;
            dn_b *= 1.0 + b;
            dn_cnt += 1;
        }
    }

    let up_cap = if up_cnt > 0 && up_s.is_finite() && up_b.is_finite() {
        let bm_comp = up_b - 1.0;
        if bm_comp.abs() > 1e-15 {
            (up_s - 1.0) / bm_comp
        } else {
            f64::NAN
        }
    } else {
        f64::NAN
    };

    let dn_cap = if dn_cnt > 0 && dn_s.is_finite() && dn_b.is_finite() {
        let bm_comp = dn_b - 1.0;
        if bm_comp.abs() > 1e-15 {
            (dn_s - 1.0) / bm_comp
        } else {
            f64::NAN
        }
    } else {
        f64::NAN
    };

    (up_cap, dn_cap)
}

fn analyze_underwater(
    dates: &[NaiveDate],
    rets: &[f64],
) -> (usize, f64, f64, Vec<DrawdownEpisode>) {
    let n = dates.len().min(rets.len());
    if n == 0 {
        return (0, f64::NAN, f64::NAN, Vec::new());
    }

    let mut equity = 1.0_f64;
    let mut peak = 1.0_f64;
    let mut peak_date = dates[0];

    let mut dd_sum = 0.0_f64;
    let mut dd_sq_sum = 0.0_f64;
    let mut dd_cnt = 0_usize;

    let mut cur_uw = 0_usize;
    let mut max_uw = 0_usize;

    let mut in_episode = false;
    let mut ep_peak_date = dates[0];
    let mut ep_trough_date = dates[0];
    let mut ep_depth = 0.0_f64;
    let mut episodes: Vec<DrawdownEpisode> = Vec::new();

    for i in 0..n {
        let r = rets[i];
        if !r.is_finite() {
            continue;
        }
        equity *= 1.0 + r;
        if equity >= peak * (1.0 - 1e-12) {
            if in_episode {
                episodes.push(DrawdownEpisode {
                    peak_date: format_date(ep_peak_date),
                    trough_date: format_date(ep_trough_date),
                    recovery_date: Some(format_date(dates[i])),
                    depth: ep_depth,
                    duration_days: cur_uw,
                });
                in_episode = false;
            }
            if equity > peak {
                peak = equity;
            }
            peak_date = dates[i];
            cur_uw = 0;
            dd_cnt += 1;
        } else {
            let dd = if peak > 0.0 { equity / peak - 1.0 } else { 0.0 };
            dd_sum += dd;
            dd_sq_sum += dd * dd;
            dd_cnt += 1;

            cur_uw += 1;
            if cur_uw > max_uw {
                max_uw = cur_uw;
            }

            if !in_episode {
                in_episode = true;
                ep_peak_date = peak_date;
                ep_trough_date = dates[i];
                ep_depth = dd;
            } else if dd < ep_depth {
                ep_depth = dd;
                ep_trough_date = dates[i];
            }
        }
    }

    // Unrecovered drawdown at window end: recovery_date = None, counted in max_underwater_days.
    if in_episode {
        episodes.push(DrawdownEpisode {
            peak_date: format_date(ep_peak_date),
            trough_date: format_date(ep_trough_date),
            recovery_date: None,
            depth: ep_depth,
            duration_days: cur_uw,
        });
    }

    episodes.sort_by(|a, b| {
        a.depth
            .total_cmp(&b.depth)
            .then_with(|| b.duration_days.cmp(&a.duration_days))
            .then_with(|| a.peak_date.cmp(&b.peak_date))
    });
    episodes.truncate(3);

    let (avg_drawdown, ulcer_index) = if dd_cnt > 0 {
        let c = dd_cnt as f64;
        (dd_sum / c, (dd_sq_sum / c).sqrt())
    } else {
        (f64::NAN, f64::NAN)
    };

    (max_uw, avg_drawdown, ulcer_index, episodes)
}

/// Compute the full 4-layer Portfolio Manager diagnostic tearsheet (AF-061).
pub fn compute_pm_tearsheet(
    input: &BacktestSeriesInput,
    benchmark: Option<&[f64]>,
    rf: &[f64],
    ex_best_days: usize,
    rolling_window: usize,
    periods_per_year: f64,
) -> PmTearsheet {
    let n = input.dates.len().min(input.returns.len());
    let valid_ppy = periods_per_year.is_finite() && periods_per_year > 0.0;
    let sqrt_p = if valid_ppy {
        periods_per_year.sqrt()
    } else {
        f64::NAN
    };

    // --- Layer 1: Temporal Stability & Underwater Anatomy ---
    let monthly = compute_periodic_table(input, PeriodicFreq::Monthly, benchmark, periods_per_year);
    let weekly = compute_periodic_table(input, PeriodicFreq::Weekly, benchmark, periods_per_year);
    let rolling = compute_rolling_metrics(input, rolling_window, benchmark, rf, periods_per_year);

    let m_rets: Vec<f64> = monthly
        .iter()
        .map(|r| r.ret)
        .filter(|v| v.is_finite())
        .collect();
    let monthly_win_rate = if !m_rets.is_empty() {
        m_rets.iter().filter(|&&r| r > 0.0).count() as f64 / (m_rets.len() as f64)
    } else {
        f64::NAN
    };
    let worst_month = m_rets.iter().copied().reduce(f64::min).unwrap_or(f64::NAN);

    let mut cur_loss_streak = 0_usize;
    let mut max_losing_months_streak = 0_usize;
    for row in &monthly {
        if row.ret.is_finite() && row.ret < 0.0 {
            cur_loss_streak += 1;
            if cur_loss_streak > max_losing_months_streak {
                max_losing_months_streak = cur_loss_streak;
            }
        } else if row.ret.is_finite() {
            cur_loss_streak = 0;
        }
    }

    let m_active: Vec<f64> = monthly
        .iter()
        .map(|r| r.active_ret)
        .filter(|v| v.is_finite())
        .collect();
    let monthly_active_win_rate = if !m_active.is_empty() {
        m_active.iter().filter(|&&r| r > 0.0).count() as f64 / (m_active.len() as f64)
    } else {
        f64::NAN
    };
    let monthly_active_median = quantile_unsorted(&m_active, 0.50);

    let w_rets: Vec<f64> = weekly
        .iter()
        .map(|r| r.ret)
        .filter(|v| v.is_finite())
        .collect();
    let weekly_win_rate = if !w_rets.is_empty() {
        w_rets.iter().filter(|&&r| r > 0.0).count() as f64 / (w_rets.len() as f64)
    } else {
        f64::NAN
    };
    let w_active: Vec<f64> = weekly
        .iter()
        .map(|r| r.active_ret)
        .filter(|v| v.is_finite())
        .collect();
    let weekly_active_win_rate = if !w_active.is_empty() {
        w_active.iter().filter(|&&r| r > 0.0).count() as f64 / (w_active.len() as f64)
    } else {
        f64::NAN
    };

    let mut roll_sharpes: Vec<f64> = rolling
        .iter()
        .map(|r| r.sharpe)
        .filter(|v| v.is_finite())
        .collect();
    roll_sharpes.sort_by(f64::total_cmp);
    let rolling_sharpe_p10 = quantile_sorted(&roll_sharpes, 0.10);
    let rolling_sharpe_p25 = quantile_sorted(&roll_sharpes, 0.25);
    let rolling_sharpe_median = quantile_sorted(&roll_sharpes, 0.50);

    let roll_active: Vec<f64> = rolling
        .iter()
        .map(|r| r.active_ret)
        .filter(|v| v.is_finite())
        .collect();
    let rolling_active_pos_pct = if !roll_active.is_empty() {
        roll_active.iter().filter(|&&r| r > 0.0).count() as f64 / (roll_active.len() as f64)
    } else {
        f64::NAN
    };

    let (max_underwater_days, avg_drawdown, ulcer_index, top_drawdowns) =
        analyze_underwater(&input.dates[..n], &input.returns[..n]);

    // --- Layer 2: Daily Tail & Concentration Diagnostics ---
    let mut clean_rets = Vec::with_capacity(n);
    let mut clean_rfs = Vec::with_capacity(n);
    let mut clean_ex = Vec::with_capacity(n);
    for (i, &r) in input.returns.iter().enumerate().take(n) {
        if r.is_finite() {
            clean_rets.push(r);
            let rf_i = rf_at(rf, i);
            clean_rfs.push(rf_i);
            if rf_i.is_finite() {
                clean_ex.push(r - rf_i);
            }
        }
    }

    // Ex-Best-N-Days: zero the top `ex_best_days` single-session returns.
    let (ex_best_n_cagr, ex_best_n_sharpe) = if !clean_rets.is_empty() && valid_ppy {
        let mut trimmed = clean_rets.clone();
        if ex_best_days > 0 {
            let mut order: Vec<usize> = (0..trimmed.len()).collect();
            order.sort_by(|&a, &b| trimmed[b].total_cmp(&trimmed[a]).then_with(|| a.cmp(&b)));
            for &idx in order.iter().take(ex_best_days.min(trimmed.len())) {
                trimmed[idx] = 0.0;
            }
        }
        let cagr = cagr_from_returns(&trimmed, periods_per_year);
        let trimmed_ex: Vec<f64> = trimmed
            .iter()
            .zip(clean_rfs.iter())
            .filter_map(|(&r, &rf_i)| {
                let x = r - rf_i;
                if x.is_finite() { Some(x) } else { None }
            })
            .collect();
        let sharpe = if trimmed_ex.len() >= 2 {
            let sd = sample_std(&trimmed_ex);
            if sd > 1e-15 {
                (mean_slice(&trimmed_ex) / sd) * sqrt_p
            } else {
                f64::NAN
            }
        } else {
            f64::NAN
        };
        (cagr, sharpe)
    } else {
        (f64::NAN, f64::NAN)
    };

    // Sortino ratio (full-sample target downside deviation relative to rf).
    let sortino = if valid_ppy && !clean_ex.is_empty() {
        let down_sq: f64 = clean_ex
            .iter()
            .map(|&x| if x < 0.0 { x * x } else { 0.0 })
            .sum();
        let down_dev = (down_sq / (clean_ex.len() as f64)).sqrt();
        if down_dev > 1e-15 {
            (mean_slice(&clean_ex) / down_dev) * sqrt_p
        } else {
            f64::NAN
        }
    } else {
        f64::NAN
    };

    // Population central moments (consistent with multiple_testing.rs).
    let (skew, excess_kurtosis) = if clean_rets.len() >= 3 {
        let t_f = clean_rets.len() as f64;
        let m = mean_slice(&clean_rets);
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let mut s4 = 0.0_f64;
        for &r in &clean_rets {
            let d = r - m;
            let d2 = d * d;
            s2 += d2;
            s3 += d2 * d;
            s4 += d2 * d2;
        }
        let m2 = s2 / t_f;
        if m2 > 1e-30 {
            let g3 = (s3 / t_f) / m2.powf(1.5);
            let k = (s4 / t_f) / (m2 * m2);
            (g3, k - 3.0)
        } else {
            (f64::NAN, f64::NAN)
        }
    } else {
        (f64::NAN, f64::NAN)
    };

    let mut sorted_rets = clean_rets.clone();
    sorted_rets.sort_by(f64::total_cmp);

    let p01 = quantile_sorted(&sorted_rets, 0.01);
    let p05 = quantile_sorted(&sorted_rets, 0.05);
    let p95 = quantile_sorted(&sorted_rets, 0.95);

    let cvar_95 = if p05.is_finite() {
        let tail: Vec<f64> = sorted_rets.iter().copied().filter(|&r| r <= p05).collect();
        mean_slice(&tail)
    } else {
        f64::NAN
    };
    let cvar_99 = if p01.is_finite() {
        let tail: Vec<f64> = sorted_rets.iter().copied().filter(|&r| r <= p01).collect();
        mean_slice(&tail)
    } else {
        f64::NAN
    };

    let worst_1d = sorted_rets.first().copied().unwrap_or(f64::NAN);
    let worst_5d = if clean_rets.len() >= 5 {
        let mut min_5d = f64::INFINITY;
        for w in clean_rets.windows(5) {
            let c5 = compound_returns(w);
            if c5.is_finite() && c5 < min_5d {
                min_5d = c5;
            }
        }
        if min_5d.is_finite() { min_5d } else { f64::NAN }
    } else {
        f64::NAN
    };

    let tail_ratio = if p95.is_finite() && p05.is_finite() && p05.abs() > 1e-15 {
        p95 / p05.abs()
    } else {
        f64::NAN
    };

    let gain_to_pain = if !clean_rets.is_empty() {
        let total_sum: f64 = clean_rets.iter().sum();
        let pain: f64 = clean_rets
            .iter()
            .filter(|&&r| r < 0.0)
            .map(|&r| r.abs())
            .sum();
        if pain > 1e-15 {
            total_sum / pain
        } else {
            f64::NAN
        }
    } else {
        f64::NAN
    };

    // --- Layer 3: Benchmark & Causal Regime Decomposition ---
    let (
        corr,
        beta,
        jensen_alpha_ann,
        active_cagr,
        tracking_error_ann,
        information_ratio,
        up_capture_monthly,
        down_capture_monthly,
        up_capture_daily,
        down_capture_daily,
        vol_regime_active_ret,
    ) = if let Some(bm) = benchmark {
        let aligned_n = n.min(bm.len());
        let mut r_al = Vec::with_capacity(aligned_n);
        let mut b_al = Vec::with_capacity(aligned_n);
        let mut r_ex_al = Vec::with_capacity(aligned_n);
        let mut b_ex_al = Vec::with_capacity(aligned_n);
        let mut active_al = Vec::with_capacity(aligned_n);

        for i in 0..aligned_n {
            let r = input.returns[i];
            let b = bm[i];
            if r.is_finite() && b.is_finite() {
                r_al.push(r);
                b_al.push(b);
                active_al.push(r - b);
                let rf_i = rf_at(rf, i);
                if rf_i.is_finite() {
                    r_ex_al.push(r - rf_i);
                    b_ex_al.push(b - rf_i);
                }
            }
        }

        let corr_val = compute_corr(&r_al, &b_al);
        let beta_val = compute_beta(&r_ex_al, &b_ex_al);
        let alpha_val = if valid_ppy && beta_val.is_finite() && !r_ex_al.is_empty() {
            (mean_slice(&r_ex_al) - beta_val * mean_slice(&b_ex_al)) * periods_per_year
        } else {
            f64::NAN
        };
        let active_cagr_val = if valid_ppy && !r_al.is_empty() {
            let c_r = cagr_from_returns(&r_al, periods_per_year);
            let c_b = cagr_from_returns(&b_al, periods_per_year);
            if c_r.is_finite() && c_b.is_finite() {
                c_r - c_b
            } else {
                f64::NAN
            }
        } else {
            f64::NAN
        };
        let te_val = if valid_ppy && active_al.len() >= 2 {
            sample_std(&active_al) * sqrt_p
        } else {
            f64::NAN
        };
        let ir_val = if valid_ppy && te_val.is_finite() && te_val > 1e-15 {
            (mean_slice(&active_al) * periods_per_year) / te_val
        } else {
            f64::NAN
        };

        let m_s: Vec<f64> = monthly.iter().map(|r| r.ret).collect();
        let m_b: Vec<f64> = monthly.iter().map(|r| r.bm_ret).collect();
        let (up_m, dn_m) = compute_capture_ratios(&m_s, &m_b);
        let (up_d, dn_d) = compute_capture_ratios(&r_al, &b_al);

        // Strictly causal expanding-quantile vol regimes.
        let regime_labels = classify_vol_regimes_causal(&bm[..aligned_n]);
        let mut low_sum = 0.0_f64;
        let mut mid_sum = 0.0_f64;
        let mut high_sum = 0.0_f64;
        let mut n_low = 0_usize;
        let mut n_mid = 0_usize;
        let mut n_high = 0_usize;

        for (t, label) in regime_labels.into_iter().enumerate() {
            let Some(reg) = label else { continue };
            let r = input.returns[t];
            let b = bm[t];
            if !r.is_finite() || !b.is_finite() {
                continue;
            }
            let act = r - b;
            match reg {
                VolRegime::Low => {
                    low_sum += act;
                    n_low += 1;
                }
                VolRegime::Mid => {
                    mid_sum += act;
                    n_mid += 1;
                }
                VolRegime::High => {
                    high_sum += act;
                    n_high += 1;
                }
            }
        }
        let ann_bucket = |sum: f64, cnt: usize| -> f64 {
            if valid_ppy && cnt > 0 {
                (sum / (cnt as f64)) * periods_per_year
            } else {
                f64::NAN
            }
        };
        let vol_reg = VolRegimeActiveRet {
            low: ann_bucket(low_sum, n_low),
            mid: ann_bucket(mid_sum, n_mid),
            high: ann_bucket(high_sum, n_high),
            n_low,
            n_mid,
            n_high,
        };

        (
            corr_val,
            beta_val,
            alpha_val,
            active_cagr_val,
            te_val,
            ir_val,
            up_m,
            dn_m,
            up_d,
            dn_d,
            vol_reg,
        )
    } else {
        (
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            VolRegimeActiveRet {
                low: f64::NAN,
                mid: f64::NAN,
                high: f64::NAN,
                n_low: 0,
                n_mid: 0,
                n_high: 0,
            },
        )
    };

    // --- Layer 4: Portfolio & Execution Microstructure ---
    let (cash_mean, cash_median, cash_p90, cash_max, cash_pct_gt_20pct) =
        if let Some(cash) = input.cash_ratio {
            let mut clean: Vec<f64> = cash
                .iter()
                .take(n)
                .copied()
                .filter(|v| v.is_finite())
                .collect();
            if clean.is_empty() {
                (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN)
            } else {
                clean.sort_by(f64::total_cmp);
                let mean = mean_slice(&clean);
                let med = quantile_sorted(&clean, 0.50);
                let p90 = quantile_sorted(&clean, 0.90);
                let max = *clean.last().expect("non-empty");
                let pct_gt_20 =
                    clean.iter().filter(|&&c| c > 0.20).count() as f64 / (clean.len() as f64);
                (mean, med, p90, max, pct_gt_20)
            }
        } else {
            (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN)
        };

    let (holdings_mean, holdings_min, holdings_max) = if let Some(h) = input.n_holdings {
        let clean: Vec<f64> = h
            .iter()
            .take(n)
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        if clean.is_empty() {
            (f64::NAN, f64::NAN, f64::NAN)
        } else {
            let mean = mean_slice(&clean);
            let min = clean.iter().copied().reduce(f64::min).unwrap_or(f64::NAN);
            let max = clean.iter().copied().reduce(f64::max).unwrap_or(f64::NAN);
            (mean, min, max)
        }
    } else {
        (f64::NAN, f64::NAN, f64::NAN)
    };

    let (ret_per_turnover_bps, active_ret_per_turnover_bps) = if let Some(to) = input.turnover_1way
    {
        let clean_to: Vec<f64> = to
            .iter()
            .take(n)
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        let ann_to = if valid_ppy && !clean_to.is_empty() {
            mean_slice(&clean_to) * periods_per_year
        } else {
            f64::NAN
        };
        if ann_to.is_finite() && ann_to > 1e-12 {
            let strat_cagr = cagr_from_returns(&clean_rets, periods_per_year);
            let r_bps = if strat_cagr.is_finite() {
                (strat_cagr / ann_to) * 1e4
            } else {
                f64::NAN
            };
            let a_bps = if active_cagr.is_finite() {
                (active_cagr / ann_to) * 1e4
            } else {
                f64::NAN
            };
            (r_bps, a_bps)
        } else {
            (f64::NAN, f64::NAN)
        }
    } else {
        (f64::NAN, f64::NAN)
    };

    PmTearsheet {
        monthly_win_rate,
        monthly_active_win_rate,
        monthly_active_median,
        worst_month,
        max_losing_months_streak,
        weekly_win_rate,
        weekly_active_win_rate,
        rolling_sharpe_p10,
        rolling_sharpe_p25,
        rolling_sharpe_median,
        rolling_active_pos_pct,
        max_underwater_days,
        avg_drawdown,
        ulcer_index,
        top_drawdowns,
        ex_best_n_cagr,
        ex_best_n_sharpe,
        sortino,
        skew,
        excess_kurtosis,
        cvar_95,
        cvar_99,
        worst_1d,
        worst_5d,
        tail_ratio,
        gain_to_pain,
        corr,
        beta,
        jensen_alpha_ann,
        active_cagr,
        tracking_error_ann,
        information_ratio,
        up_capture_monthly,
        down_capture_monthly,
        up_capture_daily,
        down_capture_daily,
        vol_regime_active_ret,
        cash_mean,
        cash_median,
        cash_p90,
        cash_max,
        cash_pct_gt_20pct,
        holdings_mean,
        holdings_min,
        holdings_max,
        ret_per_turnover_bps,
        active_ret_per_turnover_bps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    fn make_business_dates(start: NaiveDate, n: usize) -> Vec<NaiveDate> {
        let mut dates = Vec::with_capacity(n);
        let mut cur = start;
        while dates.len() < n {
            if cur.weekday().num_days_from_monday() < 5 {
                dates.push(cur);
            }
            cur += Duration::days(1);
        }
        dates
    }

    #[test]
    fn periodic_table_and_monthly_matrix_compound_geometrically() {
        let dates = vec![
            NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(),
            NaiveDate::from_ymd_opt(2024, 1, 3).unwrap(),
            NaiveDate::from_ymd_opt(2024, 2, 1).unwrap(),
            NaiveDate::from_ymd_opt(2024, 2, 2).unwrap(),
            NaiveDate::from_ymd_opt(2025, 1, 2).unwrap(),
        ];
        let rets = vec![0.10, -0.10, 0.05, 0.02, 0.03];
        let bm = vec![0.02, 0.01, -0.01, 0.02, 0.01];
        let to = vec![0.10, 0.20, 0.05, 0.05, 0.10];
        let cash = vec![0.0, 0.1, 0.2, 0.3, 0.05];

        let input = BacktestSeriesInput {
            dates: &dates,
            returns: &rets,
            turnover_1way: Some(&to),
            cash_ratio: Some(&cash),
            n_holdings: None,
        };

        let monthly = compute_periodic_table(&input, PeriodicFreq::Monthly, Some(&bm), 252.0);
        assert_eq!(monthly.len(), 3);
        assert_eq!(monthly[0].period, "2024-01");
        assert_eq!(monthly[0].n_days, 2);
        // (1 + 0.10) * (1 - 0.10) - 1 = -0.01
        assert!((monthly[0].ret - (-0.01)).abs() < 1e-15);
        // (1 + 0.02) * (1 + 0.01) - 1 = 0.0302
        assert!((monthly[0].bm_ret - 0.0302).abs() < 1e-15);
        assert!((monthly[0].active_ret - (-0.0402)).abs() < 1e-15);
        assert_eq!(monthly[0].beat_bm, Some(false));
        assert!((monthly[0].to_1way_mean - 0.15).abs() < 1e-15);
        assert!((monthly[0].cash_mean - 0.05).abs() < 1e-15);
        // Within 2024-01: equity 1.0 -> 1.10 -> 0.99 => mdd = 0.99 / 1.10 - 1 = -0.10.
        assert!((monthly[0].mdd - (-0.10)).abs() < 1e-15);

        assert_eq!(monthly[1].period, "2024-02");
        assert!((monthly[1].ret - (1.05 * 1.02 - 1.0)).abs() < 1e-15);
        assert_eq!(monthly[1].beat_bm, Some(true));

        let yearly = compute_periodic_table(&input, PeriodicFreq::Yearly, Some(&bm), 252.0);
        assert_eq!(yearly.len(), 2);
        assert_eq!(yearly[0].period, "2024");
        let expected_2024 = 1.10 * 0.90 * 1.05 * 1.02 - 1.0;
        assert!((yearly[0].ret - expected_2024).abs() < 1e-14);

        let weekly = compute_periodic_table(&input, PeriodicFreq::Weekly, None, 252.0);
        assert_eq!(weekly[0].period, "2024-W01");
        assert!(weekly[0].bm_ret.is_nan());
        assert_eq!(weekly[0].beat_bm, None);

        let mat = compute_monthly_matrix(&input);
        assert_eq!(mat.len(), 2);
        assert_eq!(mat[0].year, 2024);
        assert!((mat[0].months[0] - (-0.01)).abs() < 1e-15);
        assert!((mat[0].months[1] - (1.05 * 1.02 - 1.0)).abs() < 1e-15);
        assert!(mat[0].months[2].is_nan());
        assert!((mat[0].ytd - expected_2024).abs() < 1e-14);
        assert_eq!(mat[1].year, 2025);
        assert!((mat[1].months[0] - 0.03).abs() < 1e-15);
        assert!((mat[1].ytd - 0.03).abs() < 1e-15);
    }

    #[test]
    fn rolling_metrics_are_strictly_backward_looking() {
        let dates = make_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 10);
        let rets = vec![
            0.01, -0.02, 0.03, 0.01, -0.01, 0.02, 0.01, -0.03, 0.04, 0.01,
        ];
        let bm = vec![
            0.005, -0.01, 0.015, 0.005, -0.005, 0.01, 0.005, -0.015, 0.02, 0.005,
        ];
        let input = BacktestSeriesInput {
            dates: &dates,
            returns: &rets,
            turnover_1way: None,
            cash_ratio: None,
            n_holdings: None,
        };
        let roll_full = compute_rolling_metrics(&input, 4, Some(&bm), &[], 252.0);
        assert_eq!(roll_full.len(), 10);
        for row in &roll_full[..3] {
            assert!(row.ret.is_nan());
            assert!(row.sharpe.is_nan());
            assert!(row.beta.is_nan());
        }
        // Strategy returns are exact 2.0 * bm -> beta == 2.0 on every valid window.
        for row in &roll_full[3..] {
            assert!((row.beta - 2.0).abs() < 1e-12, "got beta {}", row.beta);
            assert!(row.vol_ann > 0.0);
        }

        // Strict causal truncation check: mutating days 6..10 must not alter rows 0..6.
        let mut rets_mut = rets.clone();
        rets_mut[6] = -0.50;
        rets_mut[9] = 0.80;
        let input_mut = BacktestSeriesInput {
            dates: &dates,
            returns: &rets_mut,
            turnover_1way: None,
            cash_ratio: None,
            n_holdings: None,
        };
        let roll_mut = compute_rolling_metrics(&input_mut, 4, Some(&bm), &[], 252.0);
        for t in 3..6 {
            assert_eq!(roll_full[t].ret.to_bits(), roll_mut[t].ret.to_bits());
            assert_eq!(roll_full[t].sharpe.to_bits(), roll_mut[t].sharpe.to_bits());
            assert_eq!(roll_full[t].beta.to_bits(), roll_mut[t].beta.to_bits());
        }
    }

    #[test]
    fn tearsheet_separates_steady_compounder_from_lucky_day_strategy() {
        let n = 504;
        let dates = make_business_dates(NaiveDate::from_ymd_opt(2023, 1, 3).unwrap(), n);

        // Benchmark: mild oscillating trend.
        let bm: Vec<f64> = (0..n)
            .map(|t| 0.0002 + 0.008 * ((t as f64) * 0.37).sin())
            .collect();

        // Steady strategy: consistent small positive edge every day over benchmark.
        let steady: Vec<f64> = (0..n)
            .map(|t| 0.0010 + 0.004 * ((t as f64) * 0.37).sin())
            .collect();

        // Lucky-day strategy: slightly negative drift on 499 days, carried by 5 huge event days.
        let mut lucky = vec![-0.0005; n];
        for (t, r) in lucky.iter_mut().enumerate() {
            *r += 0.005 * ((t as f64) * 0.41).cos();
        }
        for &spike_day in &[50, 150, 250, 350, 450] {
            lucky[spike_day] = 0.14;
        }

        let to = vec![0.02; n];
        let cash_low = vec![0.05; n];
        let cash_high: Vec<f64> = (0..n)
            .map(|t| if t % 2 == 0 { 0.35 } else { 0.10 })
            .collect();
        let holdings = vec![20.0; n];

        let ts_steady = compute_pm_tearsheet(
            &BacktestSeriesInput {
                dates: &dates,
                returns: &steady,
                turnover_1way: Some(&to),
                cash_ratio: Some(&cash_low),
                n_holdings: Some(&holdings),
            },
            Some(&bm),
            &[],
            5,
            63,
            252.0,
        );
        let ts_lucky = compute_pm_tearsheet(
            &BacktestSeriesInput {
                dates: &dates,
                returns: &lucky,
                turnover_1way: Some(&to),
                cash_ratio: Some(&cash_high),
                n_holdings: Some(&holdings),
            },
            Some(&bm),
            &[],
            5,
            63,
            252.0,
        );

        // Steady compounder must beat lucky-day strategy once top-5 days are removed!
        assert!(
            ts_steady.ex_best_n_sharpe > ts_lucky.ex_best_n_sharpe,
            "steady ex-best-5 sharpe ({}) should exceed lucky ({})",
            ts_steady.ex_best_n_sharpe,
            ts_lucky.ex_best_n_sharpe
        );
        assert!(ts_steady.ex_best_n_cagr > 0.0);
        assert!(ts_lucky.ex_best_n_cagr < 0.0);
        assert!(ts_steady.monthly_active_win_rate > ts_lucky.monthly_active_win_rate);
        assert!(ts_steady.max_underwater_days < ts_lucky.max_underwater_days);
        // Cash microstructure catches cash hoarding.
        assert_eq!(ts_steady.cash_pct_gt_20pct, 0.0);
        assert!((ts_lucky.cash_pct_gt_20pct - 0.5).abs() < 1e-12);
        assert!((ts_steady.holdings_mean - 20.0).abs() < 1e-12);
        assert!(ts_steady.ret_per_turnover_bps.is_finite() && ts_steady.ret_per_turnover_bps > 0.0);
        assert!(ts_steady.jensen_alpha_ann > 0.0);
        assert!((ts_steady.beta - 0.5).abs() < 0.05);
    }

    #[test]
    fn vol_regime_active_ret_is_strictly_causal_under_future_truncation_and_vol_shock() {
        let n_trunc = 120;
        let n_full = 240;
        let dates = make_business_dates(NaiveDate::from_ymd_opt(2023, 1, 3).unwrap(), n_full);

        // Construct benchmark with normal volatility in [0..n_trunc), then a massive 15x vol shock
        // in [n_trunc..n_full). Full-sample quantiles would shift historical labels; causal expanding
        // quantiles MUST leave every single historical day's label bit-identical!
        let mut bm_full = Vec::with_capacity(n_full);
        let mut strat_full = Vec::with_capacity(n_full);
        for t in 0..n_full {
            let vol = if t < 50 {
                0.005
            } else if t < 90 {
                0.012
            } else if t < n_trunc {
                0.025
            } else {
                0.15 // Huge future vol regime shock after truncation boundary!
            };
            let sign = if t % 2 == 0 { 1.0 } else { -1.0 };
            let wave = ((t as f64) * 0.73).sin() * 0.4 + sign * 0.6;
            let b = vol * wave;
            bm_full.push(b);
            strat_full.push(b + 0.0005);
        }

        let labels_trunc = classify_vol_regimes_causal(&bm_full[..n_trunc]);
        let labels_full = classify_vol_regimes_causal(&bm_full);
        assert_eq!(labels_trunc.len(), n_trunc);
        assert_eq!(&labels_full[..n_trunc], &labels_trunc[..]);

        // Also test via compute_pm_tearsheet on two series that share prefix [0..n_trunc)
        // vs truncated input: prefix-only tearsheet matches regardless of future data.
        let ts_trunc = compute_pm_tearsheet(
            &BacktestSeriesInput {
                dates: &dates[..n_trunc],
                returns: &strat_full[..n_trunc],
                turnover_1way: None,
                cash_ratio: None,
                n_holdings: None,
            },
            Some(&bm_full[..n_trunc]),
            &[],
            5,
            63,
            252.0,
        );
        // Verify all three buckets were populated in the truncated window and active ret == +0.0005*252.
        let vr = &ts_trunc.vol_regime_active_ret;
        assert!(vr.n_low > 0 && vr.n_mid > 0 && vr.n_high > 0);
        assert_eq!(vr.n_low + vr.n_mid + vr.n_high, n_trunc - 19);
        let expected_ann = 0.0005 * 252.0;
        assert!((vr.low - expected_ann).abs() < 1e-12);
        assert!((vr.mid - expected_ann).abs() < 1e-12);
        assert!((vr.high - expected_ann).abs() < 1e-12);
    }

    #[test]
    fn edge_cases_short_series_zero_vol_zero_turnover_missing_bm_and_unrecovered_dd() {
        // 1. Short series (< 2 months, < rolling_window) with unrecovered drawdown at tail.
        let dates = make_business_dates(NaiveDate::from_ymd_opt(2024, 3, 1).unwrap(), 6);
        let rets = vec![0.05, -0.02, -0.03, -0.04, 0.01, -0.01];
        let to_zero = vec![0.0; 6];
        let ts = compute_pm_tearsheet(
            &BacktestSeriesInput {
                dates: &dates,
                returns: &rets,
                turnover_1way: Some(&to_zero),
                cash_ratio: None,
                n_holdings: None,
            },
            None,
            &[],
            2,
            63,
            252.0,
        );
        // Rolling window 63 > 6 -> rolling sharpe quantiles are NaN cleanly.
        assert!(ts.rolling_sharpe_p10.is_nan());
        assert!(ts.rolling_sharpe_median.is_nan());
        // Missing benchmark -> all benchmark metrics NaN cleanly.
        assert!(ts.corr.is_nan());
        assert!(ts.beta.is_nan());
        assert!(ts.up_capture_monthly.is_nan());
        assert_eq!(ts.vol_regime_active_ret.n_low, 0);
        // Zero turnover -> ret_per_turnover_bps is NaN.
        assert!(ts.ret_per_turnover_bps.is_nan());
        assert!(ts.active_ret_per_turnover_bps.is_nan());
        // Unrecovered drawdown tail: peak on day 0 (+5%), underwater days 1..=5 (5 sessions).
        assert_eq!(ts.max_underwater_days, 5);
        assert_eq!(ts.top_drawdowns.len(), 1);
        assert_eq!(ts.top_drawdowns[0].recovery_date, None);
        assert_eq!(ts.top_drawdowns[0].duration_days, 5);
        assert!(ts.top_drawdowns[0].depth < -0.08);
        assert!(ts.avg_drawdown < 0.0);
        assert!(ts.ulcer_index > 0.0);

        // 2. All-cash / zero-volatility series.
        let flat_rets = vec![0.0; 30];
        let flat_dates = make_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 30);
        let ts_flat = compute_pm_tearsheet(
            &BacktestSeriesInput {
                dates: &flat_dates,
                returns: &flat_rets,
                turnover_1way: Some(&[0.0; 30]),
                cash_ratio: Some(&[1.0; 30]),
                n_holdings: Some(&[0.0; 30]),
            },
            None,
            &[],
            5,
            10,
            252.0,
        );
        assert_eq!(ts_flat.max_underwater_days, 0);
        assert!(ts_flat.top_drawdowns.is_empty());
        assert_eq!(ts_flat.avg_drawdown, 0.0);
        assert_eq!(ts_flat.ulcer_index, 0.0);
        assert!(ts_flat.sortino.is_nan());
        assert!(ts_flat.skew.is_nan());
        assert!(ts_flat.gain_to_pain.is_nan());
        assert_eq!(ts_flat.cash_mean, 1.0);
        assert_eq!(ts_flat.cash_pct_gt_20pct, 1.0);
        assert_eq!(ts_flat.holdings_max, 0.0);

        // 3. Empty input never panics.
        let empty = BacktestSeriesInput {
            dates: &[],
            returns: &[],
            turnover_1way: None,
            cash_ratio: None,
            n_holdings: None,
        };
        assert!(compute_periodic_table(&empty, PeriodicFreq::Monthly, None, 252.0).is_empty());
        assert!(compute_monthly_matrix(&empty).is_empty());
        assert!(compute_rolling_metrics(&empty, 20, None, &[], 252.0).is_empty());
        let ts_empty = compute_pm_tearsheet(&empty, None, &[], 5, 20, 252.0);
        assert_eq!(ts_empty.max_underwater_days, 0);
        assert!(ts_empty.worst_1d.is_nan());
    }
}
