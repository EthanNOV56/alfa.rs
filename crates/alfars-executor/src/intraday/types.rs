//! Intraday execution request/result contracts, attribution, and fill-trimming accounting.

use serde::{Deserialize, Serialize};

use alfars_core::time::Date;
use alfars_portfolio::LotRoundingPolicy;

use crate::cost::compute_fill_cost;

use super::index::BookSide;

pub(super) const EPS: f64 = 1e-12;
pub(super) const PRICE_TOL: f64 = 1e-9;
pub(super) const MAX_VWAP_SLICES: usize = 8;
pub(super) const PRICE_TICK_SCALE: f64 = 10_000.0;
pub(super) const OUR_ORDER_ID: u64 = u64::MAX;

/// Realized intraday execution attribution aggregated over orders & sessions (`AF-108`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct IntradayExecutionAttribution {
    pub total_intended_notional: f64,
    pub total_filled_notional: f64,
    pub fill_rate: f64,
    pub unfilled_ratio: f64,
    pub spread_cost_bps: f64,
    pub market_impact_bps: f64,
    pub total_slippage_bps: f64,
    pub total_orders: usize,
    pub filled_orders: usize,
    pub partial_fill_orders: usize,
    pub unfilled_orders: usize,
    pub matched_sessions: usize,
}

/// Single-day intraday rebalance execution request.
pub struct IntradayDayExecutionRequest<'a> {
    pub exec_date: Date,
    pub symbols: &'a [String],
    pub shares: &'a mut [f64],
    pub cash: f64,
    pub target_vals: &'a [f64],
    pub fallback_exec_px: &'a [f64],
    pub can_buy: &'a [bool],
    pub can_sell: &'a [bool],
    pub buy_fee_rate: f64,
    pub sell_fee_rate: f64,
    pub lot_size: Option<f64>,
    pub lot_rounding: LotRoundingPolicy,
    pub sell_before_buy: bool,
    pub max_vals: Option<&'a [f64]>,
    pub exec_field: &'a str,
}

/// Single-day intraday rebalance settlement & attribution result.
#[derive(Debug, Clone, PartialEq)]
pub struct IntradayDayExecutionResult {
    pub new_cash: f64,
    pub total_traded_notional: f64,
    pub attribution: IntradayExecutionAttribution,
}

/// Extended per-day intraday execution options for AF-114 (signed long/short),
/// AF-119 (contract multipliers), AF-130 (dominant-contract routing & roll-day
/// two-leg execution), and AF-134 (brokerage-only minimum commission floor).
pub struct IntradayStepOptions<'a> {
    /// AF-114: Enable signed long/short intraday settlement (default `false`).
    pub allow_short: bool,
    /// AF-119: Optional per-asset contract multipliers (length `N`, finite `> 0.0`).
    pub contract_multipliers: Option<&'a [f64]>,
    /// AF-134: Per-fill brokerage-only minimum commission floor in account currency (default `0.0`).
    pub min_commission: f64,
    /// AF-134: Optional explicit buy-side brokerage commission rate (defaults to `req.buy_fee_rate`).
    pub buy_commission_rate: Option<f64>,
    /// AF-134: Optional explicit sell-side brokerage commission rate (defaults to `req.sell_fee_rate`).
    pub sell_commission_rate: Option<f64>,
    /// AF-134: Non-brokerage buy-side rate (statutory + extra; defaults to `0.0`).
    pub buy_extra_rate: f64,
    /// AF-134: Non-brokerage sell-side rate (stamp duty + statutory + extra; defaults to `0.0`).
    pub sell_extra_rate: f64,
    /// AF-130: Optional per-asset active routing contract symbols for this day (length `N`).
    pub routing_symbols: Option<&'a [Option<String>]>,
    /// AF-130: Optional mutable per-asset held contract tracker carried across trading days (length `N`).
    pub held_contract: Option<&'a mut [Option<String>]>,
}

impl Default for IntradayStepOptions<'_> {
    fn default() -> Self {
        Self {
            allow_short: false,
            contract_multipliers: None,
            min_commission: 0.0,
            buy_commission_rate: None,
            sell_commission_rate: None,
            buy_extra_rate: 0.0,
            sell_extra_rate: 0.0,
            routing_symbols: None,
            held_contract: None,
        }
    }
}

/// Multi-day intraday replay configuration supporting AF-114 (signed long/short +
/// equity floor), AF-119 (contract multipliers), AF-130 (`T * N` `routing_symbols`
/// + `held_contract` two-leg rolls), and AF-134 (`min_commission` + split rates).
pub struct IntradayReplayConfig<'a> {
    pub dates: &'a [Date],
    pub symbols: &'a [String],
    /// Row-major `T * N` daily close prices for EOD MTM.
    pub close: &'a [f64],
    /// Row-major `T * N` fallback reference prices when a session has no intraday book.
    pub fallback_exec_px: &'a [f64],
    /// Row-major `T * N` buy-tradability mask.
    pub can_buy: &'a [bool],
    /// Row-major `T * N` sell-tradability mask.
    pub can_sell: &'a [bool],
    /// Row-major `T * N` target weights (signed when `allow_short == true`).
    pub target_weights: &'a [f64],
    pub booksize: f64,
    pub warmup_days: usize,
    pub allow_short: bool,
    pub contract_multipliers: Option<&'a [f64]>,
    /// Optional row-major `T * N` active contract routing symbols (`AF-130`).
    pub routing_symbols: Option<&'a [Option<String>]>,
    /// Per-day (`T`) buy-side brokerage commission rates.
    pub buy_commission_rates: &'a [f64],
    /// Per-day (`T`) sell-side brokerage commission rates.
    pub sell_commission_rates: &'a [f64],
    /// Per-day (`T`) buy-side statutory/extra rates (exempt from `min_commission`).
    pub buy_extra_rates: &'a [f64],
    /// Per-day (`T`) sell-side statutory/extra rates (stamp duty + statutory; exempt from `min_commission`).
    pub sell_extra_rates: &'a [f64],
    pub min_commission: f64,
    pub lot_size: Option<f64>,
    pub lot_rounding: LotRoundingPolicy,
    pub sell_before_buy: bool,
    pub exec_field: &'a str,
    pub min_trade_delta: f64,
    pub skip_rebalance: Option<&'a [bool]>,
}

/// Multi-day intraday replay output with signed realized weights and held-contract state.
#[derive(Debug, Clone, PartialEq)]
pub struct IntradayReplayResult {
    pub nav: Vec<f64>,
    pub returns: Vec<f64>,
    pub pnl: Vec<f64>,
    pub turnover: Vec<f64>,
    pub cash_ratio: Vec<f64>,
    pub n_holdings: Vec<usize>,
    /// Row-major `T * N` EOD realized weights (`shares[i] * close[i] * mult[i] / equity`).
    pub realized_weights: Vec<f64>,
    /// Final per-asset held contract symbols (`AF-130`).
    pub held_contract: Vec<Option<String>>,
    pub attribution: IntradayExecutionAttribution,
}

/// Aggregate a single-day attribution record into a running multi-day accumulator using
/// filled-notional weighted averages for `spread_cost_bps`, `market_impact_bps`, and
/// `total_slippage_bps`.
pub fn merge_attribution(
    acc: &mut IntradayExecutionAttribution,
    day: &IntradayExecutionAttribution,
) {
    let day_filled = day.total_filled_notional.max(0.0);
    if day_filled > EPS {
        let prev_filled = acc.total_filled_notional.max(0.0);
        let new_filled = prev_filled + day_filled;
        if new_filled > EPS {
            acc.spread_cost_bps =
                (acc.spread_cost_bps * prev_filled + day.spread_cost_bps * day_filled) / new_filled;
            acc.market_impact_bps = (acc.market_impact_bps * prev_filled
                + day.market_impact_bps * day_filled)
                / new_filled;
            acc.total_slippage_bps = (acc.total_slippage_bps * prev_filled
                + day.total_slippage_bps * day_filled)
                / new_filled;
        }
        acc.total_filled_notional = new_filled;
    }
    acc.total_intended_notional += day.total_intended_notional.max(0.0);
    acc.fill_rate = if acc.total_intended_notional <= EPS {
        1.0
    } else {
        (acc.total_filled_notional / acc.total_intended_notional).clamp(0.0, 1.0)
    };
    acc.unfilled_ratio = (1.0 - acc.fill_rate).clamp(0.0, 1.0);
    acc.total_orders = acc.total_orders.saturating_add(day.total_orders);
    acc.filled_orders = acc.filled_orders.saturating_add(day.filled_orders);
    acc.partial_fill_orders = acc
        .partial_fill_orders
        .saturating_add(day.partial_fill_orders);
    acc.unfilled_orders = acc.unfilled_orders.saturating_add(day.unfilled_orders);
    acc.matched_sessions = acc.matched_sessions.saturating_add(day.matched_sessions);
}

// ---------------------------------------------------------------------------
// Intraday Order Execution & Accounting Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub(super) struct OrderFillResult {
    pub(super) filled_qty: f64,
    pub(super) filled_notional: f64,
    pub(super) spread_bps: f64,
    pub(super) impact_bps: f64,
    pub(super) total_bps: f64,
}

impl OrderFillResult {
    pub(super) fn unfilled() -> Self {
        Self {
            filled_qty: 0.0,
            filled_notional: 0.0,
            spread_bps: 0.0,
            impact_bps: 0.0,
            total_bps: 0.0,
        }
    }
}

pub(super) fn compute_bps_breakdown(
    side: BookSide,
    arrival_mid: f64,
    arrival_touch: f64,
    fill_vwap: f64,
) -> (f64, f64, f64) {
    if !arrival_mid.is_finite() || arrival_mid <= EPS {
        return (0.0, 0.0, 0.0);
    }
    match side {
        BookSide::Buy => {
            let spread = (arrival_touch - arrival_mid) / arrival_mid * 1e4;
            let impact = (fill_vwap - arrival_touch) / arrival_mid * 1e4;
            let total = (fill_vwap - arrival_mid) / arrival_mid * 1e4;
            (spread, impact, total)
        }
        BookSide::Sell => {
            let spread = (arrival_mid - arrival_touch) / arrival_mid * 1e4;
            let impact = (arrival_touch - fill_vwap) / arrival_mid * 1e4;
            let total = (arrival_mid - fill_vwap) / arrival_mid * 1e4;
            (spread, impact, total)
        }
    }
}

/// Trim executed `(price, qty)` fill segments down to a multiple of `lot_size` (removing from
/// the last/worst filled segments first so notional remains exact).
pub(super) fn trim_fills_to_lot(
    segments: &mut Vec<(f64, f64)>,
    lot_size: Option<f64>,
) -> (f64, f64) {
    let total_qty: f64 = segments.iter().map(|(_, q)| *q).sum();
    if total_qty <= EPS {
        segments.clear();
        return (0.0, 0.0);
    }
    if let Some(lot) = lot_size.filter(|l| l.is_finite() && *l > EPS) {
        let target_qty = ((total_qty + 1e-9) / lot).floor() * lot;
        let mut excess = total_qty - target_qty;
        while excess > EPS {
            let Some(last) = segments.last_mut() else {
                break;
            };
            if last.1 <= excess + EPS {
                excess -= last.1;
                segments.pop();
            } else {
                last.1 -= excess;
                excess = 0.0;
            }
        }
    }
    let mut final_qty = 0.0;
    let mut final_notional = 0.0;
    for &(px, q) in segments.iter() {
        final_qty += q;
        final_notional += px * q;
    }
    (final_qty, final_notional)
}

/// Trim buy fill segments to integer lots AND verify strict non-negative cash when
/// `avail_cash.is_finite()` and `min_commission > 0.0` (`AF-134`).
#[allow(
    clippy::too_many_arguments,
    reason = "Internal buy fill trimmer threads segment buffer, lot, multiplier, cash, and fee parameters directly"
)]
pub(super) fn trim_buy_fills_to_cash_and_lot(
    segments: &mut Vec<(f64, f64)>,
    lot_size: Option<f64>,
    contract_mult: f64,
    avail_cash: f64,
    buy_comm_rate: f64,
    buy_extra_rate: f64,
    min_commission: f64,
) -> (f64, f64) {
    let (mut qty, mut raw_notional) = trim_fills_to_lot(segments, lot_size);
    if qty <= EPS || !avail_cash.is_finite() || min_commission <= 0.0 {
        return (qty, raw_notional);
    }
    let mult = contract_mult.max(EPS);
    loop {
        if qty <= EPS || segments.is_empty() {
            segments.clear();
            return (0.0, 0.0);
        }
        let notional = raw_notional * mult;
        let fee = compute_fill_cost(
            notional,
            true,
            buy_comm_rate,
            buy_extra_rate,
            min_commission,
        );
        if notional + fee <= avail_cash + 1e-10 {
            return (qty, raw_notional);
        }
        let excess_cash = (notional + fee) - avail_cash;
        if let Some(lot) = lot_size.filter(|l| l.is_finite() && *l > EPS) {
            // Drop 1 lot at a time from the worst/last filled segment until affordable.
            let mut drop_qty = lot;
            while drop_qty > EPS {
                let Some(last) = segments.last_mut() else {
                    break;
                };
                if last.1 <= drop_qty + EPS {
                    drop_qty -= last.1;
                    segments.pop();
                } else {
                    last.1 -= drop_qty;
                    drop_qty = 0.0;
                }
            }
            let (q2, n2) = trim_fills_to_lot(segments, lot_size);
            qty = q2;
            raw_notional = n2;
        } else {
            let Some(&(last_px, last_q)) = segments.last() else {
                return (0.0, 0.0);
            };
            let unit_denom = (last_px * mult * (1.0 + buy_extra_rate.max(0.0))).max(EPS);
            let drop_qty = (excess_cash / unit_denom).max(EPS);
            if drop_qty >= last_q - EPS {
                segments.pop();
            } else if let Some(last) = segments.last_mut() {
                last.1 -= drop_qty;
            }
            qty = 0.0;
            raw_notional = 0.0;
            for &(px, q) in segments.iter() {
                qty += q;
                raw_notional += px * q;
            }
        }
    }
}
