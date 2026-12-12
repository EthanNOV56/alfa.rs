//! Date-serial T+1 two-leg matrix NAV kernels (ADR-015).

use crate::cost::T1CostDecl;
use crate::error::ExecError;

/// T1 NAV synthesis convention: explicit declaration, never inferred from weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavMode {
    /// Geometric compounding: `nav[t + 1] = nav[t] * (1.0 + ret[t])`.
    Compound,
    /// Fixed-capital additive accumulation: `nav[t + 1] = capital * (1.0 + sum_{s <= t} ret[s])`.
    Additive,
}

/// Maximal consecutive suspension-freeze span in `(instrument_index, day_index)` coordinates.
/// `end == None` marks an unclosed freeze lasting through the final day `n - 1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T1FreezeEvent {
    pub instrument: usize,
    pub start: usize,
    pub end: Option<usize>,
    pub days: usize,
}

/// Output of the T+1 matrix NAV kernel: `nav` has length `n + 1` (`nav[0] == capital`),
/// `ret` has length `n`, and `freeze_events` records every observed freeze span.
#[derive(Debug, Clone, PartialEq)]
pub struct T1Nav {
    pub nav: Vec<f64>,
    pub ret: Vec<f64>,
    pub freeze_events: Vec<T1FreezeEvent>,
}

/// Infallible nested-slice T+1 two-leg NAV kernel (zero suspension-freeze state machine;
/// participation-masked cells with `holding == 0.0 && dw == 0.0` touch no price).
#[allow(
    clippy::too_many_arguments,
    reason = "Matches A-01 two-leg T1 kernel inputs including slice continuation state"
)]
pub fn t1_nav(
    weights: &[Vec<f64>],
    closes: &[Vec<f64>],
    exec_prices: &[Vec<f64>],
    cost: &T1CostDecl,
    capital: f64,
    nav_mode: NavMode,
    prev_weights: Option<&[f64]>,
    prev_closes: Option<&[f64]>,
) -> T1Nav {
    let n = weights.len();
    let n_assets = weights.first().map(|w| w.len()).unwrap_or(0);
    let mut ret = vec![0.0; n];
    let mut nav = vec![capital; n + 1];
    let mut cum_ret = 0.0;
    let buy_rate = cost.buy_fee + cost.buy_slippage;
    let sell_rate = cost.sell_fee + cost.sell_slippage;
    for t in 0..n {
        let w = &weights[t];
        let dw: Vec<f64> = if t == 0 {
            match prev_weights {
                Some(prev) => w.iter().zip(prev.iter()).map(|(a, b)| a - b).collect(),
                None => w.clone(),
            }
        } else {
            w.iter()
                .zip(weights[t - 1].iter())
                .map(|(a, b)| a - b)
                .collect()
        };
        let mut r = 0.0;
        for i in 0..n_assets {
            let holding = if t == 0 {
                prev_weights.map(|p| p[i]).unwrap_or(0.0)
            } else {
                weights[t - 1][i]
            };
            let close_ret = if t == 0 {
                match prev_closes {
                    Some(prev) => closes[t][i] / prev[i] - 1.0,
                    None => 0.0,
                }
            } else {
                closes[t][i] / closes[t - 1][i] - 1.0
            };
            if holding == 0.0 && dw[i] == 0.0 {
                continue;
            }
            r += holding * close_ret;
            r += dw[i] * (closes[t][i] / exec_prices[t][i] - 1.0);
            r -= dw[i].max(0.0) * buy_rate + (-dw[i]).max(0.0) * sell_rate;
        }
        ret[t] = r;
        match nav_mode {
            NavMode::Compound => nav[t + 1] = nav[t] * (1.0 + r),
            NavMode::Additive => {
                cum_ret += r;
                nav[t + 1] = capital * (1.0 + cum_ret);
            }
        }
    }
    T1Nav {
        nav,
        ret,
        freeze_events: Vec::new(),
    }
}

/// Fallible, panic-free flat row-major (`n × n_assets`) T+1 two-leg NAV kernel with
/// suspension-freeze state machine (replaces `t1_nav_flat` and `.expect()`-bearing
/// `t1_nav_flat_bench`).
#[allow(
    clippy::too_many_arguments,
    reason = "Matches A-01 flat row-major T1 kernel inputs including slice continuation state"
)]
pub fn t1_nav_flat_core(
    weights: &[f64],
    closes: &[f64],
    exec_prices: &[f64],
    n: usize,
    n_assets: usize,
    cost: &T1CostDecl,
    capital: f64,
    nav_mode: NavMode,
    prev_weights: Option<&[f64]>,
    prev_closes: Option<&[f64]>,
) -> Result<T1Nav, ExecError> {
    if !capital.is_finite() || capital <= 0.0 {
        return Err(ExecError::Internal(format!(
            "t1 kernel: capital must be finite positive (got {capital})"
        )));
    }
    cost.validate()?;
    let cells = n
        .checked_mul(n_assets)
        .ok_or_else(|| ExecError::ResourceLimit("t1 kernel: n * n_assets overflow".into()))?;
    if weights.len() != cells || closes.len() != cells || exec_prices.len() != cells {
        return Err(ExecError::Internal(format!(
            "t1 kernel: panel slice lengths ({}, {}, {}) must equal n * n_assets ({cells})",
            weights.len(),
            closes.len(),
            exec_prices.len()
        )));
    }
    if let Some(prev) = prev_weights {
        if prev.len() != n_assets {
            return Err(ExecError::Internal(format!(
                "t1 kernel: prev_weights length {} != n_assets ({n_assets})",
                prev.len()
            )));
        }
        if prev.iter().any(|v| !v.is_finite()) {
            return Err(ExecError::InvalidTarget);
        }
    }
    if let Some(prev) = prev_closes
        && prev.len() != n_assets
    {
        return Err(ExecError::Internal(format!(
            "t1 kernel: prev_closes length {} != n_assets ({n_assets})",
            prev.len()
        )));
    }
    if weights.iter().any(|v| !v.is_finite()) {
        return Err(ExecError::InvalidTarget);
    }
    if n == 0 {
        return Ok(T1Nav {
            nav: vec![capital],
            ret: Vec::new(),
            freeze_events: Vec::new(),
        });
    }

    let mut ret = vec![0.0; n];
    let mut nav = vec![capital; n + 1];
    let mut cum_ret = 0.0;
    let mut effective: Vec<f64> = match prev_weights {
        Some(prev) => prev.to_vec(),
        None => vec![0.0; n_assets],
    };
    let mut last_close: Vec<Option<f64>> = match prev_closes {
        Some(prev) => prev
            .iter()
            .map(|value| (value.is_finite() && *value > 0.0).then_some(*value))
            .collect(),
        None => vec![None; n_assets],
    };
    let mut freeze_start: Vec<Option<usize>> = vec![None; n_assets];
    let mut freeze_events = Vec::new();
    let buy_rate = cost.buy_fee + cost.buy_slippage;
    let sell_rate = cost.sell_fee + cost.sell_slippage;
    for t in 0..n {
        let row_start = t * n_assets;
        let row_end = row_start + n_assets;
        let row = &weights[row_start..row_end];
        let mut r = 0.0;
        for i in 0..n_assets {
            let offset = row_start + i;
            let target = row[i];
            let holding = effective[i];
            let dw = target - holding;
            let exec = exec_prices[offset];
            let exec_ok = exec.is_finite() && exec > 0.0;
            if dw != 0.0 && !exec_ok {
                if freeze_start[i].is_none() {
                    freeze_start[i] = Some(t);
                }
                continue;
            }
            if let Some(start) = freeze_start[i].take() {
                freeze_events.push(T1FreezeEvent {
                    instrument: i,
                    start,
                    end: Some(t - 1),
                    days: t - start,
                });
            }
            let close = closes[offset];
            let close_ok = close.is_finite() && close > 0.0;
            if holding != 0.0 {
                if !close_ok {
                    return Err(ExecError::Internal(format!(
                        "t1 kernel: close must be finite positive when held (t={t}, i={i}, got {close})"
                    )));
                }
                if let Some(denominator) = last_close[i] {
                    r += holding * (close / denominator - 1.0);
                }
            }
            if dw != 0.0 {
                if !close_ok {
                    return Err(ExecError::Internal(format!(
                        "t1 kernel: close must be finite positive when traded (t={t}, i={i}, got {close})"
                    )));
                }
                r += dw * (close / exec - 1.0);
                r -= dw.max(0.0) * buy_rate + (-dw).max(0.0) * sell_rate;
            }
            if close_ok {
                last_close[i] = Some(close);
            }
            effective[i] = target;
        }
        ret[t] = r;
        match nav_mode {
            NavMode::Compound => nav[t + 1] = nav[t] * (1.0 + r),
            NavMode::Additive => {
                cum_ret += r;
                nav[t + 1] = capital * (1.0 + cum_ret);
            }
        }
    }
    for (i, start) in freeze_start.iter().enumerate() {
        if let Some(start) = start {
            freeze_events.push(T1FreezeEvent {
                instrument: i,
                start: *start,
                end: None,
                days: n - start,
            });
        }
    }
    Ok(T1Nav {
        nav,
        ret,
        freeze_events,
    })
}

/// Compute daily two-sided executed weight turnover matching [`t1_nav_flat_core`]'s
/// suspension-freeze carry rules, with checked panel dimensions and finite-weight validation.
pub fn compute_t1_executed_turnover(
    weights: &[f64],
    exec_prices: &[f64],
    n_dates: usize,
    n_assets: usize,
) -> Result<Vec<f64>, ExecError> {
    let cells = n_dates.checked_mul(n_assets).ok_or_else(|| {
        ExecError::ResourceLimit("t1 turnover: n_dates * n_assets overflow".into())
    })?;
    if weights.len() != cells || exec_prices.len() != cells {
        return Err(ExecError::Internal(format!(
            "t1 turnover: panel slice lengths ({}, {}) must equal n_dates * n_assets ({cells})",
            weights.len(),
            exec_prices.len()
        )));
    }
    if weights.iter().any(|v| !v.is_finite()) {
        return Err(ExecError::InvalidTarget);
    }
    let mut effective = vec![0.0_f64; n_assets];
    let mut turnover = vec![0.0_f64; n_dates];
    for (t, turn_out) in turnover.iter_mut().enumerate().take(n_dates) {
        let row_off = t * n_assets;
        let mut to = 0.0_f64;
        for (i, holding_slot) in effective.iter_mut().enumerate().take(n_assets) {
            let idx = row_off + i;
            let target = weights[idx];
            let holding = *holding_slot;
            let dw = target - holding;
            let exec = exec_prices[idx];
            let exec_ok = exec.is_finite() && exec > 0.0;
            if dw != 0.0 && !exec_ok {
                continue;
            }
            to += dw.abs();
            *holding_slot = target;
        }
        *turn_out = to;
    }
    Ok(turnover)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_t1_executed_turnover_respects_freeze_carry_and_validates_shapes() {
        // 3 days x 2 assets; asset 0 freezes on day 1 (NaN exec) then executes on day 2.
        let weights = vec![0.5, 0.5, 0.0, 1.0, 0.0, 1.0];
        let exec_prices = vec![10.0, 20.0, f64::NAN, 21.0, 11.0, 22.0];
        let turnover = compute_t1_executed_turnover(&weights, &exec_prices, 3, 2).unwrap();
        assert_eq!(turnover.len(), 3);
        assert!((turnover[0] - 1.0).abs() < 1e-12);
        // Day 1: asset 0 frozen (0), asset 1 buys +0.5 -> 0.5
        assert!((turnover[1] - 0.5).abs() < 1e-12);
        // Day 2: asset 0 unfreezes and sells -0.5, asset 1 holds -> 0.5
        assert!((turnover[2] - 0.5).abs() < 1e-12);

        assert!(matches!(
            compute_t1_executed_turnover(&weights[..5], &exec_prices, 3, 2),
            Err(ExecError::Internal(_))
        ));
        assert!(matches!(
            compute_t1_executed_turnover(&[f64::NAN, 0.0], &[10.0, 10.0], 1, 2),
            Err(ExecError::InvalidTarget)
        ));
    }
}
