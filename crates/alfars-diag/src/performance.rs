//! Ex-post backtest performance KPIs (ADR-016).
//!
//! Stage 1 owns the CR-058/CR-068 8-metric L0b [`BacktestReport`] calculator so
//! `alfars-diag` exits `alfars_executor::legacy::research`. Stage 2 vertically absorbs
//! backtest KPI summarizers, underwater drawdown, and excess-return KPIs from `alfars-lab`.

use alfars_contracts::trading::exec::BacktestReport;
use alfars_core::time::TradingDate;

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

    let mean = returns.iter().sum::<f64>() / n as f64;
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

    let var = returns.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64;
    let sd = var.sqrt();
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
}
