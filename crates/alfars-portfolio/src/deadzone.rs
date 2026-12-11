//! Weight-level rebalance deadzone filter with unified mandatory full-exit bypass
//! (`alfars-portfolio`, ADR-014).
//!
//! Depends strictly on [`crate::error`]. Suppresses sub-threshold weight adjustments while
//! guaranteeing that explicit full liquidations (`|target_weight| <= FULL_EXIT_WEIGHT_EPS`)
//! always bypass `min_trade_delta`, and retains exact `current_values[i]` on held entries
//! with zero round-trip floating-point drift.

use crate::error::PortfolioError;

/// Unified weight-zero threshold (`1e-12`) governing mandatory full-exit liquidation bypass
/// and zero-deadzone dust suppression across daily and intraday runners.
pub const FULL_EXIT_WEIGHT_EPS: f64 = 1e-12;

/// Summary counts returned by [`apply_weight_deadzone_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeadzoneSummary {
    /// `true` if at least one asset passed the deadzone or triggered mandatory full exit.
    pub any_trade: bool,
    /// Number of assets held at `current_values[i]` due to deadzone suppression.
    pub suppressed_count: usize,
    /// Number of assets bypassing `min_trade_delta` via mandatory full liquidation.
    pub full_exit_count: usize,
}

fn invalid(detail: impl Into<String>) -> PortfolioError {
    PortfolioError::InvalidInput {
        detail: detail.into(),
    }
}

/// Apply the weight-level rebalance deadzone with mandatory full-exit bypass, writing
/// per-asset target notionals into `out_target_values` (zero inner-loop allocation).
#[allow(
    clippy::too_many_arguments,
    reason = "zero-allocation hot-path deadzone kernel writing directly into caller buffer"
)]
pub fn apply_weight_deadzone_into(
    nav: f64,
    current_values: &[f64],
    current_weights: &[f64],
    target_weights: &[f64],
    min_trade_delta: f64,
    allow_short: bool,
    exec_prices: Option<&[f64]>,
    out_target_values: &mut [f64],
) -> Result<DeadzoneSummary, PortfolioError> {
    apply_weight_deadzone_with_mask(
        nav,
        current_values,
        current_weights,
        target_weights,
        min_trade_delta,
        allow_short,
        exec_prices,
        out_target_values,
        None,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation deadzone kernel optionally recording per-asset trade mask for plan_portfolio_rebalance"
)]
pub(crate) fn apply_weight_deadzone_with_mask(
    nav: f64,
    current_values: &[f64],
    current_weights: &[f64],
    target_weights: &[f64],
    min_trade_delta: f64,
    allow_short: bool,
    exec_prices: Option<&[f64]>,
    out_target_values: &mut [f64],
    mut out_traded: Option<&mut [bool]>,
) -> Result<DeadzoneSummary, PortfolioError> {
    if !nav.is_finite() || nav < 0.0 {
        return Err(invalid(format!(
            "deadzone nav must be finite non-negative: {nav}"
        )));
    }
    if !min_trade_delta.is_finite() || min_trade_delta < 0.0 {
        return Err(invalid(format!(
            "deadzone min_trade_delta must be finite non-negative: {min_trade_delta}"
        )));
    }
    let n = current_values.len();
    if current_weights.len() != n || target_weights.len() != n || out_target_values.len() != n {
        return Err(invalid(format!(
            "deadzone slice length mismatch: current_values={n}, current_weights={}, target_weights={}, out_target_values={}",
            current_weights.len(),
            target_weights.len(),
            out_target_values.len()
        )));
    }
    if let Some(px) = exec_prices
        && px.len() != n
    {
        return Err(invalid(format!(
            "deadzone exec_prices length {} does not match current_values length {n}",
            px.len()
        )));
    }
    if let Some(mask) = out_traded.as_deref()
        && mask.len() != n
    {
        return Err(invalid(format!(
            "deadzone out_traded length {} does not match current_values length {n}",
            mask.len()
        )));
    }

    let mut any_trade = false;
    let mut suppressed_count = 0usize;
    let mut full_exit_count = 0usize;

    for (i, (((&cur_val, &raw_cur_w), &raw_tw), out_tv)) in current_values
        .iter()
        .zip(current_weights)
        .zip(target_weights)
        .zip(out_target_values.iter_mut())
        .enumerate()
    {
        let w_t = if !raw_tw.is_finite() {
            0.0
        } else if allow_short {
            raw_tw
        } else {
            raw_tw.max(0.0)
        };
        let has_exec = exec_prices
            .and_then(|px| px.get(i).copied())
            .is_none_or(|p| p.is_finite() && p > 0.0);
        if !has_exec {
            *out_tv = cur_val;
            if let Some(mask) = out_traded.as_deref_mut()
                && let Some(slot) = mask.get_mut(i)
            {
                *slot = false;
            }
            continue;
        }

        let cur_w = if raw_cur_w.is_finite() {
            raw_cur_w
        } else {
            0.0
        };
        let dw = (w_t - cur_w).abs();
        let must_exit = w_t.abs() <= FULL_EXIT_WEIGHT_EPS && cur_w.abs() > FULL_EXIT_WEIGHT_EPS;

        let traded = if min_trade_delta > 0.0 {
            if must_exit {
                *out_tv = w_t * nav;
                any_trade = true;
                full_exit_count += 1;
                true
            } else if dw >= min_trade_delta {
                *out_tv = w_t * nav;
                any_trade = true;
                true
            } else {
                *out_tv = cur_val;
                if dw > FULL_EXIT_WEIGHT_EPS {
                    suppressed_count += 1;
                }
                false
            }
        } else if dw > FULL_EXIT_WEIGHT_EPS || must_exit {
            *out_tv = w_t * nav;
            any_trade = true;
            if must_exit {
                full_exit_count += 1;
            }
            true
        } else {
            *out_tv = cur_val;
            false
        };
        if let Some(mask) = out_traded.as_deref_mut()
            && let Some(slot) = mask.get_mut(i)
        {
            *slot = traded;
        }
    }

    Ok(DeadzoneSummary {
        any_trade,
        suppressed_count,
        full_exit_count,
    })
}
