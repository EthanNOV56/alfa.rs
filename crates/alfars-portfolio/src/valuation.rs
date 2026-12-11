//! Mark-to-market NAV valuation and drifted-weight primitives (`alfars-portfolio`, ADR-014).
//!
//! Depends strictly on [`crate::error`]. Provides zero-allocation dense mark-to-market
//! valuation for hot daily/intraday replay loops ([`mark_to_market_into`]) and strict
//! fail-closed scalar valuation ([`strict_marked_nav`]).

use crate::error::PortfolioError;

/// Position-dust threshold (`1e-12`) below which a share balance is treated as flat during MTM.
pub(crate) const POSITION_EPS: f64 = 1e-12;

/// Scalar summary returned by zero-allocation [`mark_to_market_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValuationSummary {
    /// Net asset value: `cash + holdings_value`.
    pub nav: f64,
    /// Sum of marked position values: `sum_i (shares[i] * effective_price[i] * mult[i])`.
    pub holdings_value: f64,
    /// Count of assets with an active non-dust position and a positive finite mark price.
    pub active_holdings: usize,
    /// Cash share of NAV (`cash / nav` if `nav > 1e-12`, else `0.0`).
    pub cash_ratio: f64,
}

fn invalid(detail: impl Into<String>) -> PortfolioError {
    PortfolioError::InvalidInput {
        detail: detail.into(),
    }
}

/// Resolve the effective positive finite mark price (`primary`, else `fallback`, else `0.0`).
#[inline]
pub(crate) fn resolve_mark_price(primary: f64, fallback: f64) -> f64 {
    if primary.is_finite() && primary > 0.0 {
        primary
    } else if fallback.is_finite() && fallback > 0.0 {
        fallback
    } else {
        0.0
    }
}

/// Zero-allocation dense mark-to-market valuation and drifted-weight kernel.
///
/// Writes per-asset marked position values into `out_values` and drifted weights into
/// `out_weights`. Serves hot daily and intraday replay loops without per-day heap allocation.
#[allow(
    clippy::too_many_arguments,
    reason = "zero-allocation hot-path valuation kernel with explicit caller-owned output buffers"
)]
pub fn mark_to_market_into(
    cash: f64,
    shares: &[f64],
    prices: &[f64],
    fallback_prices: Option<&[f64]>,
    contract_multipliers: Option<&[f64]>,
    allow_short: bool,
    out_values: &mut [f64],
    out_weights: &mut [f64],
) -> Result<ValuationSummary, PortfolioError> {
    if !cash.is_finite() {
        return Err(invalid(format!("valuation cash must be finite: {cash}")));
    }
    let n = shares.len();
    if prices.len() != n || out_values.len() != n || out_weights.len() != n {
        return Err(invalid(format!(
            "valuation slice length mismatch: shares={n}, prices={}, out_values={}, out_weights={}",
            prices.len(),
            out_values.len(),
            out_weights.len()
        )));
    }
    if let Some(fb) = fallback_prices
        && fb.len() != n
    {
        return Err(invalid(format!(
            "valuation fallback_prices length {} does not match shares length {n}",
            fb.len()
        )));
    }
    if let Some(mults) = contract_multipliers {
        if mults.len() != n {
            return Err(invalid(format!(
                "valuation contract_multipliers length {} does not match shares length {n}",
                mults.len()
            )));
        }
        if let Some((idx, &m)) = mults
            .iter()
            .enumerate()
            .find(|(_, m)| !m.is_finite() || **m <= 0.0)
        {
            return Err(invalid(format!(
                "valuation contract_multipliers[{idx}] must be finite positive: {m}"
            )));
        }
    }
    if let Some((idx, &q)) = shares.iter().enumerate().find(|(_, q)| !q.is_finite()) {
        return Err(invalid(format!(
            "valuation shares[{idx}] must be finite: {q}"
        )));
    }

    let mut holdings_value = 0.0_f64;
    let mut active_holdings = 0usize;
    for (i, ((&q, &px), out_val)) in shares
        .iter()
        .zip(prices)
        .zip(out_values.iter_mut())
        .enumerate()
    {
        let fb = fallback_prices
            .and_then(|s| s.get(i).copied())
            .unwrap_or(f64::NAN);
        let mult = contract_multipliers
            .and_then(|s| s.get(i).copied())
            .unwrap_or(1.0);
        let active = if allow_short {
            q.abs() > POSITION_EPS
        } else {
            q > POSITION_EPS
        };
        let eff_px = resolve_mark_price(px, fb);
        if active && eff_px > 0.0 {
            let val = q * eff_px * mult;
            *out_val = val;
            holdings_value += val;
            active_holdings += 1;
        } else {
            *out_val = 0.0;
        }
    }

    let nav = cash + holdings_value;
    if !holdings_value.is_finite() || !nav.is_finite() {
        return Err(invalid(format!(
            "valuation produced non-finite holdings_value ({holdings_value}) or nav ({nav})"
        )));
    }

    let cash_ratio = if nav > POSITION_EPS {
        for (out_w, &val) in out_weights.iter_mut().zip(out_values.iter()) {
            *out_w = val / nav;
        }
        cash / nav
    } else {
        out_weights.fill(0.0);
        0.0
    };

    Ok(ValuationSummary {
        nav,
        holdings_value,
        active_holdings,
        cash_ratio,
    })
}

/// Strict fail-closed scalar mark-to-market NAV over explicit `(quantity, unit_price)` slices.
///
/// Rejects any non-finite cash, slice length mismatch, non-finite quantity, non-finite or
/// non-positive unit price ([`PortfolioError::PriceUnavailable`]), or non-finite / non-positive
/// resulting NAV ([`PortfolioError::InvalidInput`]).
pub fn strict_marked_nav(
    cash: f64,
    quantities: &[f64],
    unit_prices: &[f64],
) -> Result<f64, PortfolioError> {
    if !cash.is_finite() {
        return Err(invalid(format!(
            "strict_marked_nav cash must be finite: {cash}"
        )));
    }
    if quantities.len() != unit_prices.len() {
        return Err(invalid(format!(
            "strict_marked_nav length mismatch: quantities={}, unit_prices={}",
            quantities.len(),
            unit_prices.len()
        )));
    }

    let mut holdings_value = 0.0_f64;
    for (idx, (&qty, &unit_px)) in quantities.iter().zip(unit_prices).enumerate() {
        if !qty.is_finite() {
            return Err(invalid(format!(
                "strict_marked_nav quantities[{idx}] must be finite: {qty}"
            )));
        }
        if !unit_px.is_finite() || unit_px <= 0.0 {
            return Err(PortfolioError::PriceUnavailable {
                reason: format!(
                    "strict_marked_nav unit_prices[{idx}] must be finite positive: {unit_px}"
                ),
            });
        }
        holdings_value += qty * unit_px;
    }

    let nav = cash + holdings_value;
    if !holdings_value.is_finite() || !nav.is_finite() || nav <= 0.0 {
        return Err(invalid(format!(
            "strict_marked_nav produced invalid NAV: {nav}"
        )));
    }
    Ok(nav)
}
