//! Ex-post backtest performance KPIs, underwater drawdown, and excess returns (ADR-016).
//!
//! Pure-compute single source of truth for backtest KPI summarization
//! ([`summarize_backtest_series`]), underwater drawdown curves ([`compute_drawdown`]),
//! CR-058/CR-068 8-metric L0b [`BacktestReport`] projection ([`compute_backtest_report`]),
//! and benchmark excess-return KPIs ([`summarize_excess_returns`]).

use std::collections::BTreeMap;

use alfars_contracts::trading::exec::BacktestReport;
use alfars_core::time::TradingDate;
use serde::{Deserialize, Serialize};

/// Canonical annualization basis (trading sessions per calendar year).
pub const TRADING_DAYS_PER_YEAR: f64 = 252.0;

/// Canonical ex-post backtest KPI summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BacktestSummary {
    pub active_days: usize,
    pub total_return: f64,
    pub ann_return: f64,
    pub ann_vol: f64,
    pub sharpe: f64,
    pub max_drawdown: f64,
    pub calmar: f64,
    pub avg_daily_turnover: f64,
    pub ann_turnover: f64,
    pub holding_share: BTreeMap<String, f64>,
}

/// Annualized active/excess return, tracking error, information ratio, and cumulative
/// drawdown over a finite active-return series (`r_strategy - r_benchmark`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExcessReturnSummary {
    pub active_days: usize,
    pub excess_ann_return: f64,
    pub tracking_error: f64,
    pub info_ratio: f64,
    pub max_drawdown: f64,
}

/// Summarize a backtest return/NAV/turnover trajectory into canonical KPIs over the active
/// window `[warmup_days.min(n)..n]`.
///
/// Conventions:
/// - `compound == true`: geometric total return `end_nav / start_nav - 1.0`, CAGR
///   `(1 + total)^(252 / n) - 1.0` (`-1.0` if `total <= -1.0`), multiplicative drawdown
///   `level / peak - 1.0`.
/// - `compound == false` (fixed-booksize additive): arithmetic sum `sum(r)`, linear
///   annualization `mean(r) * 252.0`, additive drawdown `(level - peak) / booksize`.
/// - `ann_vol`: sample std (`n - 1`) scaled by `sqrt(252.0)` (`0.0` if `n <= 1`).
/// - `sharpe`: `mean(r) * 252.0 / ann_vol` if `ann_vol > 1e-12`, else `0.0`.
/// - `calmar`: `ann_return / max_drawdown.abs()` if `max_drawdown.abs() > 1e-12`, else `0.0`.
/// - Returns all-zero summary with empty `holding_share` when `active_days == 0`.
#[must_use]
pub fn summarize_backtest_series(
    booksize: f64,
    warmup_days: usize,
    returns: &[f64],
    nav: &[f64],
    turnover: &[f64],
    compound: bool,
) -> BacktestSummary {
    let n_dates = returns.len().min(nav.len()).min(turnover.len());
    let active_start = warmup_days.min(n_dates);
    let active_ret = &returns[active_start..n_dates];
    let active_nav = &nav[active_start..n_dates];
    let active_tv = &turnover[active_start..n_dates];
    let n = active_ret.len();
    if n == 0 {
        return BacktestSummary {
            active_days: 0,
            total_return: 0.0,
            ann_return: 0.0,
            ann_vol: 0.0,
            sharpe: 0.0,
            max_drawdown: 0.0,
            calmar: 0.0,
            avg_daily_turnover: 0.0,
            ann_turnover: 0.0,
            holding_share: BTreeMap::new(),
        };
    }

    let start_nav = if active_start > 0 {
        nav.get(active_start - 1).copied().unwrap_or(booksize)
    } else {
        booksize
    };
    let end_nav = active_nav.last().copied().unwrap_or(start_nav);
    let mean_ret =
        so_stats::mean(active_ret).unwrap_or_else(|_| active_ret.iter().sum::<f64>() / (n as f64));
    let (total_return, ann_return) = if compound {
        let total = if start_nav > 0.0 {
            end_nav / start_nav - 1.0
        } else {
            0.0
        };
        let ann = if total > -1.0 {
            (1.0 + total).powf(TRADING_DAYS_PER_YEAR / (n as f64)) - 1.0
        } else {
            -1.0
        };
        (total, ann)
    } else {
        let total = active_ret.iter().sum::<f64>();
        let ann = mean_ret * TRADING_DAYS_PER_YEAR;
        (total, ann)
    };
    let ann_vol = if n > 1 {
        let sd = so_stats::std_dev(active_ret, 1).unwrap_or_else(|_| {
            let var = active_ret
                .iter()
                .map(|r| (r - mean_ret).powi(2))
                .sum::<f64>()
                / ((n - 1) as f64);
            var.max(0.0).sqrt()
        });
        sd * TRADING_DAYS_PER_YEAR.sqrt()
    } else {
        0.0
    };
    let sharpe = if ann_vol > 1e-12 {
        mean_ret * TRADING_DAYS_PER_YEAR / ann_vol
    } else {
        0.0
    };
    let mut peak = start_nav;
    let mut max_drawdown = 0.0_f64;
    for &level in active_nav {
        if level > peak {
            peak = level;
        }
        let dd = if compound {
            if peak > 0.0 { level / peak - 1.0 } else { 0.0 }
        } else if booksize > 0.0 {
            (level - peak) / booksize
        } else {
            0.0
        };
        if dd < max_drawdown {
            max_drawdown = dd;
        }
    }
    let calmar = if max_drawdown.abs() > 1e-12 {
        ann_return / max_drawdown.abs()
    } else {
        0.0
    };
    let avg_daily_turnover =
        so_stats::mean(active_tv).unwrap_or_else(|_| active_tv.iter().sum::<f64>() / (n as f64));
    let ann_turnover = avg_daily_turnover * TRADING_DAYS_PER_YEAR;

    BacktestSummary {
        active_days: n,
        total_return,
        ann_return,
        ann_vol,
        sharpe,
        max_drawdown,
        calmar,
        avg_daily_turnover,
        ann_turnover,
        holding_share: BTreeMap::new(),
    }
}

/// Compute underwater drawdown series `nav[t] / running_peak[t] - 1.0` (`<= 0.0`) from a
/// NAV curve (`0.0` whenever `running_peak <= 0.0`).
#[must_use]
pub fn compute_drawdown(nav: &[f64]) -> Vec<f64> {
    let mut dd = Vec::with_capacity(nav.len());
    let mut peak = f64::NEG_INFINITY;
    for &v in nav {
        if v > peak {
            peak = v;
        }
        dd.push(if peak > 0.0 { v / peak - 1.0 } else { 0.0 });
    }
    dd
}

/// Compute the 8-metric L0b [`BacktestReport`] from a NAV curve (`nav.len() == returns.len() + 1`),
/// periodic return slice, weight schedule, annualization basis `periods_per_year`,
/// annualization convention (`arithmetic_annualize`), and trading dates.
///
/// Conventions (preserving CR-058 / CR-068 parity):
/// - `returns.is_empty()` => zero-initialized report with empty `dates` and `periods_per_year`.
/// - `annualized_return`: `mean(r) * ppy` if `arithmetic_annualize`, else
///   `(nav[n] / nav[0]).powf(ppy / n) - 1.0` (returns `f64::NAN` without panicking if
///   `nav.len() <= n` or `nav[0] == 0.0`).
/// - `sharpe_ratio`: population std (`1 / n`), `mean / sd * sqrt(ppy)` if `sd >= 1e-12`, else `0.0`.
/// - `max_drawdown`: non-negative peak-to-trough magnitude `max((peak - v) / peak)` in `[0, 1]`
///   (matching L0b `BacktestReport` sign convention).
/// - `turnover` & `weight_turnover`: single-sided average daily turnover `sum(|dw|) / (2 * n)`.
/// - `win_rate`: fraction of `r > 0.0`; `calmar_ratio`: `annualized / max_drawdown` if
///   `max_drawdown > 1e-12`, else `0.0`.
#[must_use]
pub fn compute_backtest_report(
    nav: &[f64],
    returns: &[f64],
    weights: &[Vec<f64>],
    periods_per_year: f64,
    arithmetic_annualize: bool,
    dates: &[TradingDate],
) -> BacktestReport {
    let n = returns.len();
    if n == 0 {
        return BacktestReport {
            dates: Vec::new(),
            annualized_return: 0.0,
            sharpe_ratio: 0.0,
            max_drawdown: 0.0,
            turnover: 0.0,
            weight_turnover: 0.0,
            win_rate: 0.0,
            calmar_ratio: 0.0,
            periods_per_year,
        };
    }

    let mean = so_stats::mean(returns).unwrap_or_else(|_| returns.iter().sum::<f64>() / n as f64);
    let annualized = if arithmetic_annualize {
        mean * periods_per_year
    } else {
        match (nav.first().copied(), nav.get(n).copied()) {
            (Some(start), Some(end)) if start != 0.0 => {
                (end / start).powf(periods_per_year / n as f64) - 1.0
            }
            _ => f64::NAN,
        }
    };

    let sd = so_stats::std_dev(returns, 0).unwrap_or_else(|_| {
        let var = returns.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64;
        var.sqrt()
    });
    let sharpe = if sd < 1e-12 {
        0.0
    } else {
        mean / sd * periods_per_year.sqrt()
    };

    let mut peak = nav.first().copied().unwrap_or(0.0);
    let mut max_dd = 0.0_f64;
    for &v in nav {
        if v > peak {
            peak = v;
        }
        if peak > 0.0 {
            max_dd = max_dd.max((peak - v) / peak);
        }
    }

    let mut turn_sum = 0.0_f64;
    for (t, w) in weights.iter().enumerate() {
        if let Some(prev) = t.checked_sub(1).and_then(|idx| weights.get(idx)) {
            for (&cur, &old) in w.iter().zip(prev.iter()) {
                turn_sum += (cur - old).abs();
            }
        } else {
            turn_sum += w.iter().map(|x| x.abs()).sum::<f64>();
        }
    }
    let turnover = turn_sum / 2.0 / n as f64;
    let wins = returns.iter().filter(|r| **r > 0.0).count();
    let calmar = if max_dd > 1e-12 {
        annualized / max_dd
    } else {
        0.0
    };

    BacktestReport {
        dates: dates.to_vec(),
        annualized_return: annualized,
        sharpe_ratio: sharpe,
        max_drawdown: max_dd,
        turnover,
        weight_turnover: turnover,
        win_rate: wins as f64 / n as f64,
        calmar_ratio: calmar,
        periods_per_year,
    }
}

/// Compute annualized excess return, sample-std tracking error (`n - 1`), information ratio,
/// and cumulative additive active drawdown over a finite active-return slice `excess_returns`.
///
/// Returns `None` if fewer than `2` finite observations exist or `periods_per_year` is
/// non-finite or `<= 0.0`.
#[must_use]
pub fn summarize_excess_returns(
    excess_returns: &[f64],
    periods_per_year: f64,
) -> Option<ExcessReturnSummary> {
    if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
        return None;
    }
    let mut clean = Vec::with_capacity(excess_returns.len());
    let mut cum = 0.0_f64;
    let mut peak = 0.0_f64;
    let mut max_dd = 0.0_f64;
    for &e in excess_returns {
        if e.is_finite() {
            clean.push(e);
            cum += e;
            if cum > peak {
                peak = cum;
            }
            let dd = cum - peak;
            if dd < max_dd {
                max_dd = dd;
            }
        }
    }
    let cnt = clean.len();
    if cnt < 2 {
        return None;
    }
    let mean_ex = so_stats::mean(&clean).ok()?;
    let sd_ex = so_stats::std_dev(&clean, 1).ok()?;
    let tracking_error = sd_ex * periods_per_year.sqrt();
    let excess_ann_return = mean_ex * periods_per_year;
    let info_ratio = if tracking_error > 1e-12 {
        excess_ann_return / tracking_error
    } else {
        0.0
    };
    Some(ExcessReturnSummary {
        active_days: cnt,
        excess_ann_return,
        tracking_error,
        info_ratio,
        max_drawdown: max_dd,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_backtest_report_matches_geometric_arithmetic_drawdown_and_edge_cases() {
        let dates = vec![
            TradingDate::from_days(1),
            TradingDate::from_days(2),
            TradingDate::from_days(3),
        ];
        let rets = [0.10, -0.05, 0.04];
        let nav = [1.0, 1.10, 1.045, 1.0868];
        let weights = vec![vec![0.5, 0.5], vec![0.6, 0.4], vec![0.6, 0.4]];

        let geo = compute_backtest_report(&nav, &rets, &weights, 252.0, false, &dates);
        assert_eq!(geo.dates, dates);
        let exp_geo = (1.0868_f64 / 1.0).powf(252.0 / 3.0) - 1.0;
        assert!((geo.annualized_return - exp_geo).abs() < 1e-12);
        let exp_dd = (1.10 - 1.045) / 1.10;
        assert!((geo.max_drawdown - exp_dd).abs() < 1e-15);
        // t=0: |0.5|+|0.5|=1.0; t=1: |0.1|+|-0.1|=0.2; t=2: 0.0 -> sum=1.2 / 2 / 3 = 0.2
        assert!((geo.turnover - 0.2).abs() < 1e-15);
        assert_eq!(geo.weight_turnover, geo.turnover);
        assert!((geo.win_rate - 2.0 / 3.0).abs() < 1e-15);
        assert!((geo.calmar_ratio - geo.annualized_return / exp_dd).abs() < 1e-12);

        let arith = compute_backtest_report(&nav, &rets, &[], 252.0, true, &dates);
        let exp_arith = (0.10 - 0.05 + 0.04) / 3.0 * 252.0;
        assert!((arith.annualized_return - exp_arith).abs() < 1e-15);

        // Empty returns => zero-initialized report without panicking.
        let empty = compute_backtest_report(&[1.0], &[], &[], 252.0, false, &[]);
        assert_eq!(empty.annualized_return, 0.0);
        assert_eq!(empty.sharpe_ratio, 0.0);
        assert_eq!(empty.max_drawdown, 0.0);

        // Undersized nav => NaN annualized_return without panicking.
        let short_nav = compute_backtest_report(&[1.0], &rets, &[], 252.0, false, &dates);
        assert!(short_nav.annualized_return.is_nan());
    }

    #[test]
    fn summarize_backtest_series_drawdown_and_excess_returns_contracts() {
        // Compound mode with 1 warmup day.
        let rets = [0.0, 0.10, -0.05, 0.04];
        let nav = [1.0, 1.10, 1.045, 1.0868];
        let tv = [0.0, 0.2, 0.1, 0.3];
        let comp = summarize_backtest_series(1.0, 1, &rets, &nav, &tv, true);
        assert_eq!(comp.active_days, 3);
        assert!((comp.total_return - 0.0868).abs() < 1e-12);
        let exp_cagr = 1.0868_f64.powf(TRADING_DAYS_PER_YEAR / 3.0) - 1.0;
        assert!((comp.ann_return - exp_cagr).abs() < 1e-12);
        let exp_mdd = 1.045 / 1.10 - 1.0;
        assert!((comp.max_drawdown - exp_mdd).abs() < 1e-15);
        assert!((comp.avg_daily_turnover - 0.2).abs() < 1e-15);
        assert!((comp.ann_turnover - 0.2 * TRADING_DAYS_PER_YEAR).abs() < 1e-12);

        // Additive fixed-booksize mode.
        let add_nav = [100.0, 110.0, 105.0, 109.0];
        let add = summarize_backtest_series(100.0, 1, &rets, &add_nav, &tv, false);
        assert!((add.total_return - 0.09).abs() < 1e-15);
        assert!((add.ann_return - 0.03 * TRADING_DAYS_PER_YEAR).abs() < 1e-12);
        assert!((add.max_drawdown - (-0.05)).abs() < 1e-15);

        // Empty active window => all zeros.
        let empty = summarize_backtest_series(1.0, 10, &rets, &nav, &tv, true);
        assert_eq!(empty.active_days, 0);
        assert_eq!(empty.total_return, 0.0);
        assert_eq!(empty.sharpe, 0.0);

        // Underwater drawdown curve.
        let dd = compute_drawdown(&[1.0, 1.2, 0.9, 1.1, 1.3]);
        assert_eq!(dd.len(), 5);
        assert_eq!(dd[0], 0.0);
        assert_eq!(dd[1], 0.0);
        assert!((dd[2] - (0.9 / 1.2 - 1.0)).abs() < 1e-15);
        assert!((dd[3] - (1.1 / 1.2 - 1.0)).abs() < 1e-15);
        assert_eq!(dd[4], 0.0);
        assert_eq!(compute_drawdown(&[0.0, -1.0]), vec![0.0, 0.0]);

        // Excess return summary: finite filtering, sample TE, IR, additive active drawdown.
        let ex = [0.05, f64::NAN, -0.03, -0.04, 0.02];
        let es = summarize_excess_returns(&ex, TRADING_DAYS_PER_YEAR).expect("excess summary");
        assert_eq!(es.active_days, 4);
        assert!(es.excess_ann_return.abs() < 1e-15);
        assert!(es.tracking_error > 0.0);
        assert!(es.info_ratio.abs() < 1e-15);
        assert!((es.max_drawdown + 0.07).abs() < 1e-15);
        assert!(summarize_excess_returns(&[0.01], TRADING_DAYS_PER_YEAR).is_none());
        assert!(summarize_excess_returns(&[0.01, 0.02], 0.0).is_none());
    }
}
