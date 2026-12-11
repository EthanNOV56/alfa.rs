//! Canonical lot quantization, minimum+increment flooring, board-lot rounding, and
//! single-asset cap headroom (`alfars-portfolio`, ADR-014).
//!
//! Depends strictly on [`crate::error`], L0b [`OrderSide`], and `serde`.

use alfars_contracts::trading::exec::OrderSide;

use crate::error::PortfolioError;

const LOT_EPS: f64 = 1e-12;
const CAP_EPS: f64 = 1e-9;

/// Integer-lot rounding policy for order and position lot quantization.
///
/// Preserves the exact `snake_case` serde wire representation (`"floor"`, `"nearest"`,
/// `"greedy_topup"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LotRoundingPolicy {
    /// Floor non-negative order sizes (or truncate signed target positions toward zero)
    /// to integer multiples of `lot_size`.
    #[default]
    Floor,
    /// Round to the nearest integer multiple of `lot_size` (half away from zero).
    Nearest,
    /// Floor initial buy orders and signal downstream execution settlement to allocate
    /// residual cash in 1-lot increments by descending positive weight deficit.
    GreedyTopup,
}

/// Maximum additional buy lots permitted without breaching an optional single-asset notional cap.
///
/// - `cap == None` or `cap == Some(+inf)` returns `None` (unbounded).
/// - Non-finite `cap` (`NaN`, `-inf`), invalid `cur_shares` / `unit_price <= 0.0` /
///   `lot_size <= 0.0`, or non-positive headroom `cap + 1e-9 - cur_shares * unit_price <= 0.0`
///   returns `Some(0.0)`.
/// - Uses an additive `1e-9` exact-multiple tolerance paired with a post-floor overshoot
///   verification decrement so exact multiples never drop a lot and tight sub-multiples
///   never breach `cap + 1e-9`.
#[must_use]
pub fn max_lots_for_cap(
    cur_shares: f64,
    unit_price: f64,
    lot_size: f64,
    cap: Option<f64>,
) -> Option<f64> {
    let cap_val = cap?;
    if cap_val.is_infinite() && cap_val.is_sign_positive() {
        return None;
    }
    if !cap_val.is_finite()
        || !cur_shares.is_finite()
        || !unit_price.is_finite()
        || unit_price <= 0.0
        || !lot_size.is_finite()
        || lot_size <= 0.0
    {
        return Some(0.0);
    }
    let headroom = cap_val + CAP_EPS - cur_shares * unit_price;
    if !headroom.is_finite() || headroom <= 0.0 {
        return Some(0.0);
    }
    let lot_notional = unit_price * lot_size;
    if !lot_notional.is_finite() || lot_notional <= 0.0 {
        return Some(0.0);
    }
    let mut max_lots = (headroom / lot_notional).floor();
    if max_lots >= 1.0 && (cur_shares + max_lots * lot_size) * unit_price > cap_val + CAP_EPS {
        max_lots -= 1.0;
    }
    Some(max_lots.max(0.0))
}

/// Quantize a non-negative order quantity to an integer multiple of `lot_size`, clamped to
/// `[0.0, max_qty]`, with explicit odd-lot full-exit bypass.
#[must_use]
pub fn round_order_qty(
    raw_qty: f64,
    lot_size: Option<f64>,
    policy: LotRoundingPolicy,
    max_qty: f64,
    odd_lot_full_exit: bool,
) -> f64 {
    let max_bound = if max_qty.is_nan() {
        0.0
    } else {
        max_qty.max(0.0)
    };
    if odd_lot_full_exit {
        return if max_bound.is_finite() {
            max_bound
        } else {
            0.0
        };
    }
    let clamped = if raw_qty.is_nan() {
        0.0
    } else {
        raw_qty.clamp(0.0, max_bound)
    };
    if !clamped.is_finite() {
        return 0.0;
    }
    let Some(lot) = lot_size.filter(|l| l.is_finite() && *l > LOT_EPS) else {
        return clamped;
    };
    let lots = match policy {
        LotRoundingPolicy::Floor | LotRoundingPolicy::GreedyTopup => (clamped / lot).floor(),
        LotRoundingPolicy::Nearest => (clamped / lot).round(),
    };
    let max_lots = ((max_bound + CAP_EPS) / lot).floor();
    lots.clamp(0.0, max_lots) * lot
}

/// Quantize a signed target notional into a lot-aligned target share balance at `unit_price`.
///
/// Full exits (`|target_value| <= 1e-12`) return `0.0`, clearing odd-lot residuals cleanly
/// for both longs and shorts.
#[must_use]
pub fn round_target_shares(
    target_value: f64,
    unit_price: f64,
    lot_size: Option<f64>,
    policy: LotRoundingPolicy,
) -> f64 {
    if !target_value.is_finite()
        || target_value.abs() <= LOT_EPS
        || !unit_price.is_finite()
        || unit_price <= LOT_EPS
    {
        return 0.0;
    }
    let Some(lot) = lot_size.filter(|l| l.is_finite() && *l > LOT_EPS) else {
        return target_value / unit_price;
    };
    let raw_lots = target_value / (unit_price * lot);
    let rounded_lots = match policy {
        // Round toward zero so neither longs nor shorts overshoot target gross exposure.
        LotRoundingPolicy::Floor | LotRoundingPolicy::GreedyTopup => raw_lots.trunc(),
        LotRoundingPolicy::Nearest => raw_lots.round(),
    };
    let shares = rounded_lots * lot;
    if shares == 0.0 { 0.0 } else { shares }
}

/// Floor a non-negative share quantity to `minimum + k * increment` (`k >= 0`).
///
/// Covers venues where minimum initial order size differs from step increment (e.g., China
/// STAR Market `minimum = 200.0`, `increment = 1.0`, or Main Board `100.0` / `100.0`).
#[must_use]
pub fn floor_quantity(quantity: f64, minimum: f64, increment: f64) -> f64 {
    if !quantity.is_finite()
        || !minimum.is_finite()
        || !increment.is_finite()
        || minimum < 0.0
        || increment <= 0.0
        || quantity + LOT_EPS < minimum
    {
        0.0
    } else {
        minimum + ((quantity - minimum) / increment).floor().max(0.0) * increment
    }
}

/// Floor an unsigned integer share quantity to an exact multiple of `increment`
/// (`quantity / increment * increment`).
///
/// Rejects `increment == 0` with [`PortfolioError::InvalidInput`].
pub fn floor_integer_lots(quantity: u64, increment: u64) -> Result<u64, PortfolioError> {
    if increment == 0 {
        return Err(PortfolioError::InvalidInput {
            detail: "integer lot increment must be positive".into(),
        });
    }
    Ok((quantity / increment) * increment)
}

/// Round a non-negative share quantity to `board_lot` with side-aware direction:
/// [`OrderSide::Buy`] floors (conservative, no over-buy); [`OrderSide::Sell`] ceils
/// (full target reduction).
///
/// Returns `qty` unchanged when `!board_lot.is_finite() || board_lot <= 0.0 || !qty.is_finite()`.
#[must_use]
pub fn round_to_board_lot(qty: f64, board_lot: f64, side: OrderSide) -> f64 {
    if !board_lot.is_finite() || board_lot <= 0.0 || !qty.is_finite() {
        return qty;
    }
    let lots = qty / board_lot;
    match side {
        OrderSide::Buy => lots.floor() * board_lot,
        OrderSide::Sell => lots.ceil() * board_lot,
    }
}
