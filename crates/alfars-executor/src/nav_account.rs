//! Compounding NAV-sized long-only account execution kernel (AF-024).
//!
//! Provides exact two-phase sell-then-buy settlement with strict non-negative
//! cash conservation, geometric compounding NAV, optional integer-lot execution,
//! optional square-root market-impact slippage, and closed-loop drifted-weight
//! optimizer replay.

use alfars_portfolio::{
    DeadzoneSummary, ValuationSummary, apply_weight_deadzone_into, mark_to_market_into,
    max_lots_for_cap, round_target_shares,
};

use crate::cost::{FeeSchedule, MatrixCostDecl, NavFeeParams, NavSlippageModel};
use crate::error::ExecError;
use crate::tradability::{
    LimitRule, TradableState, resolve_effective_limit_rule, tradable_state_can_buy,
    tradable_state_can_sell,
};

pub(crate) mod t2_slice;

pub use alfars_portfolio::LotRoundingPolicy;
pub use t2_slice::{
    FixedBooksizeAdditive, NoExecutionReason, SerialMatrixGrossNetOutput, SerialMatrixOutput,
    SignedFactorKernelOutput, T2SizingMode, WeightRowState,
    serial_matrix_signed_factor_writeoff_with_schedule_and_skip,
    serial_matrix_signed_general_writeoff, serial_matrix_t2_slice, serial_matrix_t2_slice_gross,
};

/// Weight-matrix reading schedule shared by compounding NAV and date-serial kernels:
/// - `Daily` (default): every row is a rebalance day, including day 0.
/// - `Sparse { threshold }`: rebalance only when the target weight row changes or the
///   estimated one-sided turnover reaches `threshold`; positions drift naturally in between.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub enum RebalanceSchedule {
    #[default]
    Daily,
    Sparse {
        threshold: f64,
    },
}

/// Configuration for the compounding NAV account kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct NavAccountConfig {
    pub booksize: f64,
    pub schedule: RebalanceSchedule,
    pub warmup_days: usize,
    pub allow_cash: bool,
    pub lot_size: Option<usize>,
    pub lot_rounding: LotRoundingPolicy,
    pub slippage_model: NavSlippageModel,
    pub min_trade_delta: f64,
    /// AF-118: Optional per-day skip mask (length `n_dates`). When `true`, hold existing
    /// shares/positions with `0.0` turnover and `0.0` transaction cost.
    pub skip_rebalance: Option<Vec<bool>>,
    /// AF-114/AF-123/AF-121: Enable signed (long/short) stateful NAV account execution.
    pub allow_short: bool,
    /// When `true` (default), Phase 1 executes sells so net sell proceeds fund Phase 2 buys.
    /// When `false`, buys are funded strictly from pre-existing cash before sells settle.
    pub sell_before_buy: bool,
    /// AF-119: Optional per-asset contract multipliers (length `n_assets`, finite `> 0.0`).
    /// `None` defaults to `1.0` for all assets.
    pub contract_multipliers: Option<Vec<f64>>,
    /// AF-134: Per-fill brokerage-only minimum commission floor in account currency (default `0.0`).
    pub min_commission: f64,
    /// AF-134: Optional explicit buy-side brokerage commission rate (separated from transfer/slippage).
    pub buy_commission_rate: Option<f64>,
    /// AF-134: Optional explicit sell-side brokerage commission rate (separated from stamp duty/slippage).
    pub sell_commission_rate: Option<f64>,
}

impl Default for NavAccountConfig {
    fn default() -> Self {
        Self {
            booksize: 1.0,
            schedule: RebalanceSchedule::Daily,
            warmup_days: 1,
            allow_cash: true,
            lot_size: None,
            lot_rounding: LotRoundingPolicy::Floor,
            slippage_model: NavSlippageModel::Flat,
            min_trade_delta: 0.0,
            skip_rebalance: None,
            allow_short: false,
            sell_before_buy: true,
            contract_multipliers: None,
            min_commission: 0.0,
            buy_commission_rate: None,
            sell_commission_rate: None,
        }
    }
}

/// Output of the compounding NAV account kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct NavAccountOutput {
    pub ret: Vec<f64>,
    pub nav: Vec<f64>,
    pub pnl: Vec<f64>,
    /// Two-sided daily turnover (`traded_notional / prev_nav`), consistent with `turnover_convention == "two_sided"`.
    pub turnover: Vec<f64>,
    /// Total daily fee/slippage cost divided by `prev_nav`.
    pub cost: Vec<f64>,
    /// Daily EOD active holding count.
    pub n_holdings: Vec<usize>,
    /// Daily EOD cash ratio (`cash / nav`).
    pub cash_ratio: Vec<f64>,
    /// Row-major `(n_dates, n_assets)` EOD realized weights.
    pub realized_weights: Vec<f64>,
}

/// Two-phase sell-then-buy settlement output for one rebalance event.
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuousSettlement {
    pub new_vals: Vec<f64>,
    pub new_cash: f64,
    pub total_traded: f64,
    pub total_fee: f64,
    pub sell_vals: Vec<f64>,
    pub buy_vals: Vec<f64>,
}

/// Resolve `LimitRule::Auto` against a [`FeeSchedule`] (`CnCbPit → CnCbPit`,
/// `CnAsharePit → CnAsharePit`, `Constant → ColumnsOnly`) while keeping
/// `tradability ⊥ cost` in the core module DAG.
pub const fn resolve_limit_rule_for_schedule(rule: LimitRule, schedule: FeeSchedule) -> LimitRule {
    let default_rule = match schedule {
        FeeSchedule::CnCbPit => LimitRule::CnCbPit,
        FeeSchedule::CnAsharePit => LimitRule::CnAsharePit,
        FeeSchedule::Constant => LimitRule::ColumnsOnly,
    };
    resolve_effective_limit_rule(rule, default_rule)
}

/// Two-phase sell-then-buy continuous rebalance with strict limit clamping & non-negative cash.
///
/// Thin wrapper over [`settle_continuous_rebalance_with_fees`] with `sell_before_buy = true`:
/// `sum(new_vals) + new_cash + total_fee == sum(old_vals) + cash`, `new_cash >= 0`.
#[allow(
    clippy::too_many_arguments,
    reason = "public settlement kernel preserves flat slice-based ABI for direct PyO3/L3 callers"
)]
pub fn settle_continuous_rebalance(
    old_vals: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    buy_rate: f64,
    sell_rate: f64,
    adv_row: Option<&[f64]>,
    slippage_model: NavSlippageModel,
) -> ContinuousSettlement {
    let fee_params = NavFeeParams::from_flat_rates(buy_rate, sell_rate, slippage_model);
    settle_continuous_rebalance_with_fees(
        old_vals,
        target_vals,
        can_buy,
        can_sell,
        cash,
        fee_params,
        adv_row,
        true,
    )
}

/// Unified long-only continuous settlement supporting `sell_before_buy: bool`, `SqrtImpact`,
/// and brokerage-only minimum commission floor via exact fixed-point cash scaling.
#[allow(
    clippy::too_many_arguments,
    reason = "Unified long-only continuous settlement contract across slices, fee split, and sequencing flag"
)]
pub fn settle_continuous_rebalance_with_fees(
    old_vals: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    fee_params: NavFeeParams,
    adv_row: Option<&[f64]>,
    sell_before_buy: bool,
) -> ContinuousSettlement {
    let n = old_vals
        .len()
        .min(target_vals.len())
        .min(can_buy.len())
        .min(can_sell.len());
    let mut sell_vals = vec![0.0; n];
    let mut buy_vals = vec![0.0; n];
    let mut clamped = vec![0.0; n];

    for (clamped_slot, (((&old_v, &tgt_v), &buy_ok), &sell_ok)) in clamped
        .iter_mut()
        .zip(old_vals.iter().zip(target_vals).zip(can_buy).zip(can_sell))
    {
        let mut tgt = tgt_v.max(0.0);
        if !buy_ok {
            tgt = tgt.min(old_v);
        }
        if !sell_ok {
            tgt = tgt.max(old_v);
        }
        *clamped_slot = tgt;
    }

    // Sells are disjoint from buys on every asset (`cl < old_v` vs `cl > old_v`).
    let mut sell_fee_sum = 0.0;
    let mut sell_val_sum = 0.0;
    for (i, ((&cl, &old_v), sv_slot)) in
        clamped.iter().zip(old_vals).zip(&mut sell_vals).enumerate()
    {
        if cl < old_v {
            let sv = old_v - cl;
            let adv_i = adv_row.and_then(|r| r.get(i).copied());
            let fee = fee_params.fill_cost(sv, false, adv_i);
            *sv_slot = sv;
            sell_val_sum += sv;
            sell_fee_sum += fee;
        }
    }
    let post_sell_cash = cash + (sell_val_sum - sell_fee_sum);
    let buy_budget = if sell_before_buy {
        post_sell_cash
    } else {
        cash.max(0.0)
    };

    // Buys consume strictly `buy_budget` (pro-rata scaled or exact fixed-vs-variable solved).
    if fee_params.min_commission <= 0.0 {
        let buy_rate = fee_params.buy_base_rate;
        let slippage_model = fee_params.slippage_model;
        let mut buy_rates = vec![buy_rate; n];
        let mut need_cash = 0.0;
        for (i, (((&cl, &old_v), bv_slot), br_slot)) in clamped
            .iter()
            .zip(old_vals)
            .zip(&mut buy_vals)
            .zip(&mut buy_rates)
            .enumerate()
        {
            if cl > old_v {
                let bv = cl - old_v;
                let adv_i = adv_row.and_then(|r| r.get(i).copied());
                let r_b = slippage_model.effective_rate(buy_rate, bv, adv_i);
                *bv_slot = bv;
                *br_slot = r_b;
                need_cash += bv * (1.0 + r_b);
            }
        }
        if need_cash > buy_budget && need_cash > 1e-12 {
            let buy_scale = (buy_budget / need_cash).max(0.0);
            for (i, (bv_slot, br_slot)) in buy_vals.iter_mut().zip(&mut buy_rates).enumerate() {
                if *bv_slot > 0.0 {
                    *bv_slot *= buy_scale;
                    if matches!(slippage_model, NavSlippageModel::SqrtImpact { .. }) {
                        let adv_i = adv_row.and_then(|r| r.get(i).copied());
                        *br_slot = slippage_model.effective_rate(buy_rate, *bv_slot, adv_i);
                    }
                }
            }
            // Re-check once under impact slippage so cash never goes negative.
            if matches!(slippage_model, NavSlippageModel::SqrtImpact { .. }) {
                let need2: f64 = buy_vals
                    .iter()
                    .zip(&buy_rates)
                    .map(|(&bv, &br)| bv * (1.0 + br))
                    .sum();
                if need2 > buy_budget && need2 > 1e-12 {
                    let s2 = (buy_budget / need2).max(0.0);
                    for bv in &mut buy_vals {
                        *bv *= s2;
                    }
                }
            }
        }

        let mut buy_val_sum = 0.0;
        let mut buy_fee_sum = 0.0;
        let mut new_vals = vec![0.0; n];
        for (nv_slot, (((&old_v, &sv), &bv), &br)) in new_vals.iter_mut().zip(
            old_vals
                .iter()
                .zip(&sell_vals)
                .zip(&buy_vals)
                .zip(&buy_rates),
        ) {
            let bf = bv * br;
            buy_val_sum += bv;
            buy_fee_sum += bf;
            *nv_slot = (old_v - sv + bv).max(0.0);
        }

        let mut new_cash = if sell_before_buy {
            post_sell_cash - (buy_val_sum + buy_fee_sum)
        } else {
            (cash - (buy_val_sum + buy_fee_sum)).max(0.0) + (sell_val_sum - sell_fee_sum)
        };
        if new_cash.abs() < 1e-10 {
            new_cash = 0.0;
        }

        return ContinuousSettlement {
            new_vals,
            new_cash,
            total_traded: sell_val_sum + buy_val_sum,
            total_fee: sell_fee_sum + buy_fee_sum,
            sell_vals,
            buy_vals,
        };
    }

    // Min-commission aware buy scaling preserving strict non-negative cash for both
    // `sell_before_buy == true` and `sell_before_buy == false`.
    for ((&cl, &old_v), bv_slot) in clamped.iter().zip(old_vals).zip(&mut buy_vals) {
        if cl > old_v {
            *bv_slot = cl - old_v;
        }
    }
    if buy_budget <= 0.0 {
        buy_vals.fill(0.0);
    } else {
        let mut scale_iters = 0usize;
        while scale_iters < 16 {
            let mut sum_need = 0.0;
            let mut sum_fixed_min = 0.0;
            let mut sum_var_need = 0.0;
            for (i, &bv) in buy_vals.iter().enumerate() {
                if bv > 1e-12 {
                    let adv_i = adv_row.and_then(|r| r.get(i).copied());
                    let fee_i = fee_params.fill_cost(bv, true, adv_i);
                    sum_need += bv + fee_i;
                    if bv * fee_params.buy_comm_rate < fee_params.min_commission {
                        sum_fixed_min += fee_params.min_commission;
                        let impact_r = fee_params.impact_rate(bv, adv_i);
                        sum_var_need += bv * (1.0 + fee_params.buy_extra_base + impact_r);
                    } else {
                        sum_var_need += bv + fee_i;
                    }
                }
            }
            if sum_need <= buy_budget + 1e-10 {
                break;
            }
            if buy_budget <= sum_fixed_min || sum_var_need <= 1e-12 {
                // Drop smallest buy order that cannot even cover its minimum commission floor.
                if let Some((min_idx, _)) = buy_vals
                    .iter()
                    .enumerate()
                    .filter(|&(_, &v)| v > 1e-12)
                    .min_by(|a, b| a.1.total_cmp(b.1))
                {
                    if let Some(slot) = buy_vals.get_mut(min_idx) {
                        *slot = 0.0;
                    }
                    continue;
                }
                break;
            }
            scale_iters += 1;
            let scale = ((buy_budget - sum_fixed_min) / sum_var_need).clamp(0.0, 1.0);
            for bv in &mut buy_vals {
                if *bv > 1e-12 {
                    *bv *= scale;
                    if *bv <= 1e-12 {
                        *bv = 0.0;
                    }
                }
            }
        }
    }

    let mut buy_val_sum = 0.0;
    let mut buy_fee_sum = 0.0;
    let mut new_vals = vec![0.0; n];
    for (i, ((nv_slot, bv_slot), (&old_v, &sv))) in new_vals
        .iter_mut()
        .zip(&mut buy_vals)
        .zip(old_vals.iter().zip(&sell_vals))
        .enumerate()
    {
        let bv = if *bv_slot > 1e-12 { *bv_slot } else { 0.0 };
        *bv_slot = bv;
        let adv_i = adv_row.and_then(|r| r.get(i).copied());
        let bf = fee_params.fill_cost(bv, true, adv_i);
        buy_val_sum += bv;
        buy_fee_sum += bf;
        *nv_slot = (old_v - sv + bv).max(0.0);
    }

    let mut new_cash = if sell_before_buy {
        post_sell_cash - (buy_val_sum + buy_fee_sum)
    } else {
        (cash - (buy_val_sum + buy_fee_sum)).max(0.0) + (sell_val_sum - sell_fee_sum)
    };
    if new_cash.abs() < 1e-10 {
        new_cash = 0.0;
    }

    ContinuousSettlement {
        new_vals,
        new_cash,
        total_traded: sell_val_sum + buy_val_sum,
        total_fee: sell_fee_sum + buy_fee_sum,
        sell_vals,
        buy_vals,
    }
}

/// Signed continuous rebalance supporting long/short positions, limit-lock symmetry,
/// brokerage-only minimum commission, contract multipliers (via `unit_px = exec_px * mult`),
/// and square-root market impact on `|delta_notional|`.
#[allow(
    clippy::too_many_arguments,
    reason = "Signed continuous settlement contract across shares, unit prices, valuations, tradability, and fees"
)]
pub fn settle_signed_continuous_rebalance(
    shares: &mut [f64],
    unit_px: &[f64],
    old_vals: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    fee_params: NavFeeParams,
    adv_row: Option<&[f64]>,
) -> LotSettlement {
    let n = shares
        .len()
        .min(unit_px.len())
        .min(old_vals.len())
        .min(target_vals.len())
        .min(can_buy.len())
        .min(can_sell.len());
    let mut new_cash = cash;
    let mut total_traded = 0.0;
    let mut total_fee = 0.0;

    for (i, ((((s_slot, &upx), &old_v), &tgt_v), (&buy_ok, &sell_ok))) in shares
        .iter_mut()
        .zip(unit_px)
        .zip(old_vals)
        .zip(target_vals)
        .zip(can_buy.iter().zip(can_sell))
        .enumerate()
        .take(n)
    {
        if !upx.is_finite() || upx <= 0.0 {
            continue;
        }
        let mut tgt = tgt_v;
        if !buy_ok {
            tgt = tgt.min(old_v);
        }
        if !sell_ok {
            tgt = tgt.max(old_v);
        }
        let delta_val = tgt - old_v;
        if delta_val.abs() <= 1e-12 {
            continue;
        }
        let delta_shares = if tgt.abs() <= 1e-12 {
            -*s_slot
        } else {
            delta_val / upx
        };
        if delta_shares.abs() <= 1e-12 {
            continue;
        }
        let exec_delta_val = delta_shares * upx;
        let notional = exec_delta_val.abs();
        let is_buy = delta_shares > 0.0;
        let adv_i = adv_row.and_then(|r| r.get(i).copied());
        let fee = fee_params.fill_cost(notional, is_buy, adv_i);
        *s_slot += delta_shares;
        if s_slot.abs() < 1e-12 {
            *s_slot = 0.0;
        }
        new_cash -= exec_delta_val + fee;
        total_traded += notional;
        total_fee += fee;
    }

    if new_cash.abs() < 1e-10 {
        new_cash = 0.0;
    }
    LotSettlement {
        new_cash,
        total_traded,
        total_fee,
    }
}

/// Signed integer-lot rebalance supporting long/short positions, limit-lock symmetry,
/// toward-zero floor (`trunc`) / nearest rounding, contract multipliers (`unit_px = exec_px * mult`),
/// brokerage-only minimum commission, and square-root impact on `|delta_notional|`.
#[allow(
    clippy::too_many_arguments,
    reason = "Signed lot settlement contract across shares, unit prices, targets, tradability, fees, and rounding"
)]
pub fn settle_signed_lot_rebalance_step(
    shares: &mut [f64],
    unit_px: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    fee_params: NavFeeParams,
    lot_size: usize,
    adv_row: Option<&[f64]>,
    lot_rounding: LotRoundingPolicy,
) -> LotSettlement {
    let n = shares
        .len()
        .min(unit_px.len())
        .min(target_vals.len())
        .min(can_buy.len())
        .min(can_sell.len());
    let lot = lot_size.max(1) as f64;
    let mut new_cash = cash;
    let mut total_traded = 0.0;
    let mut total_fee = 0.0;

    for (i, (((s_slot, &upx), &tgt_val), (&buy_ok, &sell_ok))) in shares
        .iter_mut()
        .zip(unit_px)
        .zip(target_vals)
        .zip(can_buy.iter().zip(can_sell))
        .enumerate()
        .take(n)
    {
        if !upx.is_finite() || upx <= 0.0 {
            continue;
        }
        let old_s = *s_slot;
        let desired_shares = round_target_shares(tgt_val, upx, Some(lot), lot_rounding);
        let mut delta_shares = desired_shares - old_s;
        if !buy_ok && delta_shares > 0.0 {
            delta_shares = 0.0;
        }
        if !sell_ok && delta_shares < 0.0 {
            delta_shares = 0.0;
        }
        if delta_shares.abs() <= 1e-12 {
            continue;
        }
        let exec_delta_val = delta_shares * upx;
        let notional = exec_delta_val.abs();
        let is_buy = delta_shares > 0.0;
        let adv_i = adv_row.and_then(|r| r.get(i).copied());
        let fee = fee_params.fill_cost(notional, is_buy, adv_i);
        *s_slot = old_s + delta_shares;
        if s_slot.abs() < 1e-12 {
            *s_slot = 0.0;
        }
        new_cash -= exec_delta_val + fee;
        total_traded += notional;
        total_fee += fee;
    }

    if new_cash.abs() < 1e-10 {
        new_cash = 0.0;
    }
    LotSettlement {
        new_cash,
        total_traded,
        total_fee,
    }
}

/// Output of a single two-phase sell-then-buy integer-lot rebalance step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LotSettlement {
    pub new_cash: f64,
    pub total_traded: f64,
    pub total_fee: f64,
}

/// Two-phase sell-then-buy settlement in integer multiples of `lot_size` shares,
/// with configurable [`LotRoundingPolicy`] and optional per-asset value ceilings `max_vals`.
///
/// Mutates `shares` in place and preserves strict non-negative post-fee cash conservation:
/// `sum(shares[i] * exec_px[i]) + new_cash + total_fee == initial_equity` and `new_cash >= 0`.
#[allow(
    clippy::too_many_arguments,
    reason = "public integer-lot settlement kernel preserves flat slice-based ABI for direct PyO3/L3 callers"
)]
pub fn settle_lot_rebalance_step(
    shares: &mut [f64],
    exec_px: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    buy_rate: f64,
    sell_rate: f64,
    lot_size: usize,
    adv_row: Option<&[f64]>,
    slippage_model: NavSlippageModel,
    lot_rounding: LotRoundingPolicy,
    max_vals: Option<&[f64]>,
) -> LotSettlement {
    let fee_params = NavFeeParams::from_flat_rates(buy_rate, sell_rate, slippage_model);
    settle_lot_rebalance_step_with_fees(
        shares,
        exec_px,
        target_vals,
        can_buy,
        can_sell,
        cash,
        fee_params,
        lot_size,
        adv_row,
        lot_rounding,
        max_vals,
        true,
    )
}

/// Unified long-only integer-lot settlement supporting `sell_before_buy: bool`,
/// `LotRoundingPolicy::{Floor, Nearest, GreedyTopup}`, `max_vals` ceilings, `SqrtImpact`,
/// and brokerage-only minimum commission floors.
#[allow(
    clippy::too_many_arguments,
    reason = "Unified long-only lot settlement contract across shares, prices, fee split, rounding, caps, and sequencing"
)]
pub fn settle_lot_rebalance_step_with_fees(
    shares: &mut [f64],
    exec_px: &[f64],
    target_vals: &[f64],
    can_buy: &[bool],
    can_sell: &[bool],
    cash: f64,
    fee_params: NavFeeParams,
    lot_size: usize,
    adv_row: Option<&[f64]>,
    lot_rounding: LotRoundingPolicy,
    max_vals: Option<&[f64]>,
    sell_before_buy: bool,
) -> LotSettlement {
    let n = shares
        .len()
        .min(exec_px.len())
        .min(target_vals.len())
        .min(can_buy.len())
        .min(can_sell.len());
    let lot = lot_size.max(1) as f64;
    let buy_rate = fee_params.buy_base_rate;
    let slippage_model = fee_params.slippage_model;
    let mut avail_cash = cash;
    let mut total_traded = 0.0;
    let mut total_fee = 0.0;

    let mut initial_pos_val = 0.0;
    for (&s_i, &px) in shares.iter().zip(exec_px).take(n) {
        if px.is_finite() && px > 0.0 && s_i > 1e-12 {
            initial_pos_val += s_i * px;
        }
    }
    let total_eq = (cash + initial_pos_val).max(1e-12);

    let track_phase1_sells = !matches!(lot_rounding, LotRoundingPolicy::Floor);
    let mut sold_in_phase1 = if track_phase1_sells {
        vec![false; n]
    } else {
        Vec::new()
    };
    let mut bought_in_phase = if !sell_before_buy {
        vec![false; n]
    } else {
        Vec::new()
    };

    let run_sells = |sh: &mut [f64],
                     cur_cash: &mut f64,
                     traded: &mut f64,
                     fees: &mut f64,
                     sold_flags: &mut [bool],
                     skip_bought: &[bool]| {
        for (i, (((s_slot, &px), &tgt_raw), &sell_ok)) in sh
            .iter_mut()
            .zip(exec_px)
            .zip(target_vals)
            .zip(can_sell)
            .enumerate()
            .take(n)
        {
            if skip_bought.get(i).copied().unwrap_or(false)
                || !sell_ok
                || !px.is_finite()
                || px <= 0.0
                || *s_slot <= 1e-12
            {
                continue;
            }
            let cur_val = *s_slot * px;
            let tgt_val = tgt_raw.max(0.0);
            if tgt_val >= cur_val {
                continue;
            }
            let desired_sell_shares = (cur_val - tgt_val) / px;
            let sell_shares = if tgt_val <= 1e-12 {
                // Full liquidation clears any odd-lot residual cleanly.
                *s_slot
            } else {
                ((desired_sell_shares / lot).round() * lot).min(*s_slot)
            };
            if sell_shares <= 1e-12 {
                continue;
            }
            let sv = sell_shares * px;
            let adv_i = adv_row.and_then(|r| r.get(i).copied());
            let fee = fee_params.fill_cost(sv, false, adv_i);
            *s_slot = (*s_slot - sell_shares).max(0.0);
            if *s_slot < 1e-12 {
                *s_slot = 0.0;
            }
            if let Some(sold_slot) = sold_flags.get_mut(i) {
                *sold_slot = true;
            }
            *cur_cash += sv - fee;
            *traded += sv;
            *fees += fee;
        }
    };

    let run_buys = |sh: &mut [f64],
                    cur_cash: &mut f64,
                    traded: &mut f64,
                    fees: &mut f64,
                    sold_flags: &[bool]| {
        let mut buy_intents: Vec<(usize, f64, f64)> = Vec::new();
        let mut gross_need = 0.0;
        for (i, (((&s_i, &px), &tgt_raw), &buy_ok)) in sh
            .iter()
            .zip(exec_px)
            .zip(target_vals)
            .zip(can_buy)
            .enumerate()
            .take(n)
        {
            if !buy_ok || !px.is_finite() || px <= 0.0 {
                continue;
            }
            if track_phase1_sells && sold_flags.get(i).copied().unwrap_or(false) {
                continue;
            }
            let cur_val = s_i * px;
            let tgt_val = tgt_raw.max(0.0);
            if tgt_val <= cur_val {
                continue;
            }
            let want_val = tgt_val - cur_val;
            let adv_i = adv_row.and_then(|r| r.get(i).copied());
            let r_b = slippage_model.effective_rate(buy_rate, want_val, adv_i);
            let want_fee = fee_params.fill_cost(want_val, true, adv_i);
            gross_need += want_val + want_fee;
            buy_intents.push((i, want_val, r_b));
        }
        let scale = if gross_need > *cur_cash && gross_need > 1e-12 {
            (*cur_cash / gross_need).max(0.0)
        } else {
            1.0
        };

        let track_buys = matches!(lot_rounding, LotRoundingPolicy::GreedyTopup);
        let mut bought_val = if track_buys { vec![0.0; n] } else { Vec::new() };
        let mut bought_fee = if track_buys { vec![0.0; n] } else { Vec::new() };

        for (i, want_val, _) in buy_intents {
            let Some(&px) = exec_px.get(i) else {
                continue;
            };
            let Some(s_slot) = sh.get_mut(i) else {
                continue;
            };
            let scaled_val = want_val * scale;
            let adv_i = adv_row.and_then(|r| r.get(i).copied());
            let r_b = slippage_model.effective_rate(buy_rate, scaled_val, adv_i);

            let mut target_lots = match lot_rounding {
                LotRoundingPolicy::Floor | LotRoundingPolicy::GreedyTopup => {
                    (scaled_val / (px * lot)).floor()
                }
                LotRoundingPolicy::Nearest => (scaled_val / (px * lot)).round(),
            };
            if let Some(caps) = max_vals
                && let Some(cap_lots) = max_lots_for_cap(*s_slot, px, lot, caps.get(i).copied())
            {
                target_lots = target_lots.min(cap_lots);
            }

            let max_lots_by_cash = (*cur_cash / (px * lot * (1.0 + r_b))).floor();
            let mut lots = target_lots.min(max_lots_by_cash).max(0.0);
            if lots < 1.0 {
                continue;
            }

            if matches!(lot_rounding, LotRoundingPolicy::Floor)
                && max_vals.is_none()
                && fee_params.min_commission <= 0.0
            {
                // Preserve bit-exact legacy Floor behavior.
                let buy_shares = lots * lot;
                let bv = buy_shares * px;
                let r_actual = slippage_model.effective_rate(buy_rate, bv, adv_i);
                let fee = bv * r_actual;
                if bv + fee > *cur_cash + 1e-10 {
                    continue;
                }
                *s_slot += buy_shares;
                *cur_cash -= bv + fee;
                *traded += bv;
                *fees += fee;
            } else {
                while lots >= 1.0 {
                    let buy_shares = lots * lot;
                    let bv = buy_shares * px;
                    let fee = fee_params.fill_cost(bv, true, adv_i);
                    if bv + fee <= *cur_cash {
                        *s_slot += buy_shares;
                        *cur_cash -= bv + fee;
                        *traded += bv;
                        *fees += fee;
                        if track_buys {
                            if let Some(slot) = bought_val.get_mut(i) {
                                *slot = bv;
                            }
                            if let Some(slot) = bought_fee.get_mut(i) {
                                *slot = fee;
                            }
                        }
                        break;
                    }
                    lots -= 1.0;
                }
            }
        }

        // Phase 3 (GreedyTopup): allocate 1-lot increments to buyable assets ordered by
        // descending positive weight deficit (tie-break: ascending asset index), strictly
        // enforcing per-asset ceiling and post-fee cash conservation.
        if matches!(lot_rounding, LotRoundingPolicy::GreedyTopup) && *cur_cash > 0.0 {
            loop {
                let mut best: Option<(usize, f64, f64, f64, f64, f64)> = None;
                for (i, ((((&s_i, &px), &tgt_val), &buy_ok), (&sold, (&bv_prev, &bf_prev)))) in sh
                    .iter()
                    .zip(exec_px)
                    .zip(target_vals)
                    .zip(can_buy)
                    .zip(
                        sold_flags
                            .iter()
                            .zip(bought_val.iter().zip(bought_fee.iter())),
                    )
                    .enumerate()
                    .take(n)
                {
                    if sold || !buy_ok {
                        continue;
                    }
                    if !px.is_finite() || px <= 0.0 {
                        continue;
                    }
                    if !tgt_val.is_finite() || tgt_val <= 0.0 {
                        continue;
                    }
                    let cur_val = s_i * px;
                    let deficit_w = tgt_val / total_eq - cur_val / total_eq;
                    if deficit_w <= 1e-12 {
                        continue;
                    }

                    let next_shares = s_i + lot;
                    if let Some(caps) = max_vals {
                        if let Some(cap) = caps.get(i).copied()
                            && (cap.is_nan() || next_shares * px > cap + 1e-9)
                        {
                            continue;
                        }
                    } else {
                        // Without explicit max_vals, positive deficit plus explicit 1-lot-above-floor
                        // ceiling bounds even odd-lot starting positions cleanly.
                        let max_shares = ((tgt_val / (px * lot)).floor() + 1.0) * lot;
                        if next_shares > max_shares + 1e-9 {
                            continue;
                        }
                    }

                    let lot_val = lot * px;
                    let adv_i = adv_row.and_then(|r| r.get(i).copied());
                    let new_bv = bv_prev + lot_val;
                    let new_fee = fee_params.fill_cost(new_bv, true, adv_i);
                    let inc_fee = (new_fee - bf_prev).max(0.0);
                    if lot_val + inc_fee > *cur_cash {
                        continue;
                    }

                    let is_better = match best {
                        None => true,
                        Some((_, best_def, _, _, _, _)) => deficit_w > best_def,
                    };
                    if is_better {
                        best = Some((i, deficit_w, lot_val, inc_fee, new_bv, new_fee));
                    }
                }

                let Some((i, _, lot_val, inc_fee, new_bv, new_fee)) = best else {
                    break;
                };
                if let Some(slot) = sh.get_mut(i) {
                    *slot += lot;
                }
                if let Some(slot) = bought_val.get_mut(i) {
                    *slot = new_bv;
                }
                if let Some(slot) = bought_fee.get_mut(i) {
                    *slot = new_fee;
                }
                *cur_cash -= lot_val + inc_fee;
                *traded += lot_val;
                *fees += inc_fee;
            }
        }
    };

    if sell_before_buy {
        run_sells(
            shares,
            &mut avail_cash,
            &mut total_traded,
            &mut total_fee,
            &mut sold_in_phase1,
            &[],
        );
        run_buys(
            shares,
            &mut avail_cash,
            &mut total_traded,
            &mut total_fee,
            &sold_in_phase1,
        );
    } else {
        let pre_buy_shares = shares[..n].to_vec();
        run_buys(
            shares,
            &mut avail_cash,
            &mut total_traded,
            &mut total_fee,
            &sold_in_phase1,
        );
        for (slot, (&before, &after)) in bought_in_phase
            .iter_mut()
            .zip(pre_buy_shares.iter().zip(shares.iter()))
        {
            if after > before + 1e-12 {
                *slot = true;
            }
        }
        run_sells(
            shares,
            &mut avail_cash,
            &mut total_traded,
            &mut total_fee,
            &mut sold_in_phase1,
            &bought_in_phase,
        );
    }

    if avail_cash.abs() < 1e-10 {
        avail_cash = 0.0;
    }
    LotSettlement {
        new_cash: avail_cash,
        total_traded,
        total_fee,
    }
}

/// Replay an explicit `(n_dates, n_assets)` weight matrix (long-only or signed when
/// `config.allow_short == true`) under compounding NAV sizing.
#[allow(
    clippy::too_many_arguments,
    reason = "public NAV weight-replay entrypoint exposes explicit flat matrix slices and cost/config parameters"
)]
pub fn run_nav_account_weights(
    w: &[f64],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    adv: Option<&[f64]>,
    n_dates: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    config: &NavAccountConfig,
) -> Result<NavAccountOutput, ExecError> {
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| ExecError::Internal("nav_account: D*N overflow".into()))?;
    if w.len() != cells {
        return Err(ExecError::Internal(
            "nav_account: weights length mismatch".into(),
        ));
    }
    let mut prev_target: Option<Vec<f64>> = None;
    let mut callback = |t: usize,
                        h_prev: &[f64],
                        _can_buy: &[bool],
                        _can_sell: &[bool],
                        _tot_eq: f64|
     -> Result<Option<Vec<f64>>, ExecError> {
        let row = w
            .get(t * n_assets..(t + 1) * n_assets)
            .ok_or_else(|| ExecError::Internal("nav_account: weight row out of bounds".into()))?;
        let act = match config.schedule {
            RebalanceSchedule::Daily => true,
            RebalanceSchedule::Sparse { threshold } => match &prev_target {
                None => true,
                Some(prev) => {
                    let row_changed = row
                        .iter()
                        .zip(prev)
                        .any(|(a, b)| a.to_bits() != b.to_bits());
                    let est_1way = 0.5
                        * row
                            .iter()
                            .zip(h_prev)
                            .map(|(a, b)| (a - b).abs())
                            .sum::<f64>();
                    row_changed || est_1way >= threshold
                }
            },
        };
        prev_target = Some(row.to_vec());
        if act {
            Ok(Some(row.to_vec()))
        } else {
            Ok(None)
        }
    };
    run_nav_account_closed_loop(
        close,
        execution_price,
        tradable_state,
        adv,
        n_dates,
        n_assets,
        cost,
        daily_costs,
        config,
        &mut callback,
    )
}

/// Closed-loop compounding NAV execution kernel.
///
/// On every active non-skipped day `t >= config.warmup_days`, computes the true drifted
/// pre-rebalance weight vector `h_prev` (at execution prices × contract multipliers) and live
/// `can_buy` / `can_sell` vectors, invokes `decide(t, h_prev, can_buy, can_sell, tot_eq)`
/// to obtain optional target weights `h_tgt`, and settles with strict equity conservation.
/// Supports both long-only (`allow_short == false`) and signed long/short (`allow_short == true`)
/// accounts, integer lots, contract multipliers (AF-119), cadence skip masks (AF-118),
/// square-root impact slippage, and brokerage-only minimum commission floors (AF-134).
#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "public closed-loop NAV kernel accepts flat market slices, optional daily costs, and generic rebalance callback"
)]
pub fn run_nav_account_closed_loop<F>(
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    adv: Option<&[f64]>,
    n_dates: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    config: &NavAccountConfig,
    decide: &mut F,
) -> Result<NavAccountOutput, ExecError>
where
    F: FnMut(usize, &[f64], &[bool], &[bool], f64) -> Result<Option<Vec<f64>>, ExecError>,
{
    if n_dates == 0 || n_assets == 0 {
        return Err(ExecError::Internal("nav_account: empty axes".into()));
    }
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| ExecError::Internal("nav_account: D*N overflow".into()))?;
    if close.len() != cells || execution_price.len() != cells || tradable_state.len() != cells {
        return Err(ExecError::Internal(
            "nav_account: market plane shape mismatch".into(),
        ));
    }
    if let Some(a) = adv
        && a.len() != cells
    {
        return Err(ExecError::Internal(
            "nav_account: adv plane shape mismatch".into(),
        ));
    }
    if let Some(dc) = daily_costs
        && dc.len() != n_dates
    {
        return Err(ExecError::Internal(
            "nav_account: daily_costs length mismatch".into(),
        ));
    }
    if !config.booksize.is_finite() || config.booksize <= 0.0 {
        return Err(ExecError::Internal(
            "nav_account: booksize must be finite positive".into(),
        ));
    }
    if let Some(ref skip) = config.skip_rebalance
        && skip.len() != n_dates
    {
        return Err(ExecError::Internal(
            "nav_account: skip_rebalance length mismatch".into(),
        ));
    }
    if let Some(ref mults) = config.contract_multipliers {
        if mults.len() != n_assets {
            return Err(ExecError::Internal(
                "nav_account: contract_multipliers length mismatch".into(),
            ));
        }
        if mults.iter().any(|m| !m.is_finite() || *m <= 0.0) {
            return Err(ExecError::Internal(
                "nav_account: contract_multipliers must be finite positive".into(),
            ));
        }
    }
    if !config.min_commission.is_finite() || config.min_commission < 0.0 {
        return Err(ExecError::Internal(
            "nav_account: min_commission must be finite non-negative".into(),
        ));
    }
    if let Some(c) = config.buy_commission_rate
        && (!c.is_finite() || c < 0.0)
    {
        return Err(ExecError::Internal(
            "nav_account: buy_commission_rate must be finite non-negative".into(),
        ));
    }
    if let Some(c) = config.sell_commission_rate
        && (!c.is_finite() || c < 0.0)
    {
        return Err(ExecError::Internal(
            "nav_account: sell_commission_rate must be finite non-negative".into(),
        ));
    }

    let mults_slice = config.contract_multipliers.as_deref();
    let mult_at = |i: usize| -> f64 { mults_slice.and_then(|m| m.get(i).copied()).unwrap_or(1.0) };
    let skip_slice = config.skip_rebalance.as_deref();

    let mut shares = vec![0.0_f64; n_assets];
    let mut last_px = vec![f64::NAN; n_assets];
    let mut cash = config.booksize;
    let mut bankrupt = false;
    let mut prev_nav = config.booksize;

    let mut ret = Vec::with_capacity(n_dates);
    let mut nav = Vec::with_capacity(n_dates);
    let mut pnl = Vec::with_capacity(n_dates);
    let mut turnover = Vec::with_capacity(n_dates);
    let mut cost_series = Vec::with_capacity(n_dates);
    let mut n_holdings = Vec::with_capacity(n_dates);
    let mut cash_ratio = Vec::with_capacity(n_dates);
    let mut realized_weights = vec![0.0_f64; cells];

    let mut can_buy = vec![false; n_assets];
    let mut can_sell = vec![false; n_assets];
    let mut eff_exec_px = vec![0.0_f64; n_assets];
    let mut cur_vals = vec![0.0_f64; n_assets];
    let mut h_prev = vec![0.0_f64; n_assets];
    let mut target_vals = vec![0.0_f64; n_assets];

    for t in 0..n_dates {
        let row_off = t * n_assets;
        let c_row = close
            .get(row_off..row_off + n_assets)
            .ok_or_else(|| ExecError::Internal("nav_account: close row out of bounds".into()))?;
        let x_row = execution_price
            .get(row_off..row_off + n_assets)
            .ok_or_else(|| ExecError::Internal("nav_account: exec row out of bounds".into()))?;
        let st_row = tradable_state
            .get(row_off..row_off + n_assets)
            .ok_or_else(|| ExecError::Internal("nav_account: state row out of bounds".into()))?;
        let adv_row = adv.and_then(|a| a.get(row_off..row_off + n_assets));

        for (i, (((&c_i, &x_i), &st_i), (lp_slot, ((cb_slot, cs_slot), ep_slot)))) in c_row
            .iter()
            .zip(x_row)
            .zip(st_row)
            .zip(
                last_px
                    .iter_mut()
                    .zip(can_buy.iter_mut().zip(&mut can_sell).zip(&mut eff_exec_px)),
            )
            .enumerate()
        {
            if c_i.is_finite() && c_i > 0.0 {
                *lp_slot = c_i;
            }
            let has_exec = x_i.is_finite() && x_i > 0.0;
            *cb_slot = has_exec && tradable_state_can_buy(st_i);
            *cs_slot = has_exec && tradable_state_can_sell(st_i);
            *ep_slot = if has_exec { x_i * mult_at(i) } else { x_i };
        }

        if bankrupt {
            nav.push(0.0);
            pnl.push(0.0);
            ret.push(0.0);
            turnover.push(0.0);
            cost_series.push(0.0);
            n_holdings.push(0);
            cash_ratio.push(0.0);
            prev_nav = 0.0;
            continue;
        }

        let mut traded_amt = 0.0;
        let mut fee_day = 0.0;
        let skip_today = skip_slice.and_then(|s| s.get(t).copied()).unwrap_or(false);

        if t >= config.warmup_days && !skip_today {
            let pre_val: ValuationSummary = mark_to_market_into(
                cash,
                &shares,
                x_row,
                Some(&last_px),
                mults_slice,
                config.allow_short,
                &mut cur_vals,
                &mut h_prev,
            )
            .map_err(|e| {
                ExecError::Internal(format!("nav_account: pre-trade valuation failed: {e}"))
            })?;
            let tot_eq = pre_val.nav;
            if config.allow_short && tot_eq <= 0.0 {
                // Bankruptcy / equity floor triggered intraday before rebalance.
                bankrupt = true;
                shares.fill(0.0);
                cash = 0.0;
                nav.push(0.0);
                pnl.push(-prev_nav);
                ret.push(if prev_nav > 1e-12 { -1.0 } else { 0.0 });
                turnover.push(0.0);
                cost_series.push(0.0);
                n_holdings.push(0);
                cash_ratio.push(0.0);
                prev_nav = 0.0;
                continue;
            }

            if let Some(h_tgt) = decide(t, &h_prev, &can_buy, &can_sell, tot_eq)? {
                if h_tgt.len() != n_assets {
                    return Err(ExecError::Internal(
                        "nav_account: target weights length mismatch".into(),
                    ));
                }
                let day_cost = daily_costs.and_then(|dc| dc.get(t)).unwrap_or(cost);
                let fee_params = NavFeeParams::from_day_cost(
                    day_cost,
                    config.min_commission,
                    config.buy_commission_rate,
                    config.sell_commission_rate,
                    config.slippage_model,
                );

                let dz: DeadzoneSummary = apply_weight_deadzone_into(
                    tot_eq.max(0.0),
                    &cur_vals,
                    &h_prev,
                    &h_tgt,
                    config.min_trade_delta,
                    config.allow_short,
                    Some(x_row),
                    &mut target_vals,
                )
                .map_err(|e| ExecError::Internal(format!("nav_account: deadzone failed: {e}")))?;

                if dz.any_trade {
                    let px_for_settle = if mults_slice.is_some() {
                        eff_exec_px.as_slice()
                    } else {
                        x_row
                    };
                    if config.allow_short {
                        if let Some(lot) = config.lot_size {
                            let settled = settle_signed_lot_rebalance_step(
                                &mut shares,
                                px_for_settle,
                                &target_vals,
                                &can_buy,
                                &can_sell,
                                cash,
                                fee_params,
                                lot,
                                adv_row,
                                config.lot_rounding,
                            );
                            cash = settled.new_cash;
                            traded_amt = settled.total_traded;
                            fee_day = settled.total_fee;
                        } else {
                            let settled = settle_signed_continuous_rebalance(
                                &mut shares,
                                px_for_settle,
                                &cur_vals,
                                &target_vals,
                                &can_buy,
                                &can_sell,
                                cash,
                                fee_params,
                                adv_row,
                            );
                            cash = settled.new_cash;
                            traded_amt = settled.total_traded;
                            fee_day = settled.total_fee;
                        }
                    } else if let Some(lot) = config.lot_size {
                        let settled = settle_lot_rebalance_step_with_fees(
                            &mut shares,
                            px_for_settle,
                            &target_vals,
                            &can_buy,
                            &can_sell,
                            cash,
                            fee_params,
                            lot,
                            adv_row,
                            config.lot_rounding,
                            None,
                            config.sell_before_buy,
                        );
                        cash = settled.new_cash;
                        traded_amt = settled.total_traded;
                        fee_day = settled.total_fee;
                    } else {
                        let settled = settle_continuous_rebalance_with_fees(
                            &cur_vals,
                            &target_vals,
                            &can_buy,
                            &can_sell,
                            cash,
                            fee_params,
                            adv_row,
                            config.sell_before_buy,
                        );
                        cash = settled.new_cash;
                        traded_amt = settled.total_traded;
                        fee_day = settled.total_fee;
                        for (s_slot, (((&sv, &bv), &nv), &px_s)) in shares.iter_mut().zip(
                            settled
                                .sell_vals
                                .iter()
                                .zip(&settled.buy_vals)
                                .zip(&settled.new_vals)
                                .zip(px_for_settle),
                        ) {
                            if (sv > 0.0 || bv > 0.0) && px_s.is_finite() && px_s > 0.0 {
                                *s_slot = if nv > 1e-12 { nv / px_s } else { 0.0 };
                            }
                        }
                    }
                }
            }
        }

        // EOD mark-to-market at close (fallback last_px).
        let rw_row = realized_weights
            .get_mut(row_off..row_off + n_assets)
            .ok_or_else(|| {
                ExecError::Internal("nav_account: realized_weights row out of bounds".into())
            })?;
        let eod_val: ValuationSummary = mark_to_market_into(
            cash,
            &shares,
            c_row,
            Some(&last_px),
            mults_slice,
            config.allow_short,
            &mut cur_vals,
            rw_row,
        )
        .map_err(|e| ExecError::Internal(format!("nav_account: EOD valuation failed: {e}")))?;
        let mut eq_eod = eod_val.nav;
        let mut active_cnt = eod_val.active_holdings;
        let mut cash_ratio_day = eod_val.cash_ratio;
        if config.allow_short && eq_eod <= 0.0 {
            // Bankruptcy / equity floor at EOD: freeze NAV at 0.0 and liquidate/halt.
            bankrupt = true;
            shares.fill(0.0);
            cash = 0.0;
            eq_eod = 0.0;
            active_cnt = 0;
            cash_ratio_day = 0.0;
            rw_row.fill(0.0);
        }
        nav.push(eq_eod);
        n_holdings.push(active_cnt);
        cash_ratio.push(cash_ratio_day);
        pnl.push(eq_eod - prev_nav);
        ret.push(if prev_nav > 1e-12 {
            eq_eod / prev_nav - 1.0
        } else {
            0.0
        });
        turnover.push(if prev_nav > 1e-12 {
            traded_amt / prev_nav
        } else {
            0.0
        });
        cost_series.push(if prev_nav > 1e-12 {
            fee_day / prev_nav
        } else {
            0.0
        });
        prev_nav = eq_eod;
    }

    Ok(NavAccountOutput {
        ret,
        nav,
        pnl,
        turnover,
        cost: cost_series,
        n_holdings,
        cash_ratio,
        realized_weights,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zero_cost() -> MatrixCostDecl {
        MatrixCostDecl {
            buy_fee: 0.0,
            sell_fee: 0.0,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        }
    }

    #[test]
    fn nav_sizing_compounds_without_artificial_profit_taking() {
        let pxs = [100.0, 100.0, 200.0, 400.0, 400.0];
        let w = [0.0, 1.0, 1.0, 1.0, 1.0];
        let states = vec![TradableState::Normal; 5];
        let out = run_nav_account_weights(
            &w,
            &pxs,
            &pxs,
            &states,
            None,
            5,
            1,
            &zero_cost(),
            None,
            &NavAccountConfig::default(),
        )
        .unwrap();
        let expected_nav = [1.0, 1.0, 2.0, 4.0, 4.0];
        let expected_to = [0.0, 1.0, 0.0, 0.0, 0.0];
        for t in 0..5 {
            assert!((out.nav[t] - expected_nav[t]).abs() < 1e-12);
            assert!((out.turnover[t] - expected_to[t]).abs() < 1e-12);
        }
    }

    #[test]
    fn nav_sizing_liquidates_all_zero_row_to_cash() {
        let close = [100.0, 100.0, 100.0, 100.0, 110.0, 110.0];
        let exec = [100.0; 6];
        let w = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let states = vec![TradableState::Normal; 6];
        // Liquidate at open=100 before close jumps to 110 -> avoids the +10% move and sits 100% in cash.
        let out = run_nav_account_weights(
            &w,
            &close,
            &exec,
            &states,
            None,
            3,
            2,
            &zero_cost(),
            None,
            &NavAccountConfig::default(),
        )
        .unwrap();
        assert!((out.turnover[1] - 1.0).abs() < 1e-12);
        assert!((out.turnover[2] - 1.0).abs() < 1e-12);
        assert!((out.nav[2] - 1.0).abs() < 1e-12);
        assert!((out.cash_ratio[2] - 1.0).abs() < 1e-12);
        assert_eq!(out.n_holdings[2], 0);

        // Liquidate at close=110 -> realizes the +10% gain before moving 100% to cash.
        let out_close = run_nav_account_weights(
            &w,
            &close,
            &close,
            &states,
            None,
            3,
            2,
            &zero_cost(),
            None,
            &NavAccountConfig::default(),
        )
        .unwrap();
        assert!((out_close.turnover[1] - 1.0).abs() < 1e-12);
        assert!((out_close.turnover[2] - 1.1).abs() < 1e-12);
        assert!((out_close.nav[2] - 1.1).abs() < 1e-12);
        assert!((out_close.cash_ratio[2] - 1.0).abs() < 1e-12);
        assert_eq!(out_close.n_holdings[2], 0);
    }

    #[test]
    fn continuous_rebalance_cash_conservation_and_limit_clamping() {
        let old_vals = [50.0, 50.0, 0.0];
        let target_vals = [70.0, 20.0, 80.0];
        let can_buy = [false, true, true];
        let can_sell = [true, false, true];
        let res = settle_continuous_rebalance(
            &old_vals,
            &target_vals,
            &can_buy,
            &can_sell,
            20.0,
            0.001,
            0.002,
            None,
            NavSlippageModel::Flat,
        );
        assert!(res.new_vals[0] <= old_vals[0] + 1e-12);
        assert!(res.new_vals[1] >= old_vals[1] - 1e-12);
        assert!(res.new_cash >= -1e-12);
        let lhs: f64 = res.new_vals.iter().sum::<f64>() + res.new_cash + res.total_fee;
        let rhs: f64 = old_vals.iter().sum::<f64>() + 20.0;
        assert!((lhs - rhs).abs() < 1e-10);
    }

    #[test]
    fn lot_size_and_sqrt_impact_slippage_conserve_cash() {
        let close = [100.0, 100.0, 100.0, 100.0, 105.0, 95.0];
        let adv = [100_000.0; 6];
        let w = [0.0, 0.0, 0.5, 0.5, 0.6, 0.4];
        let states = vec![TradableState::Normal; 6];
        let cfg = NavAccountConfig {
            booksize: 100_000.0,
            lot_size: Some(10),
            slippage_model: NavSlippageModel::SqrtImpact {
                impact_bps: 25.0,
                adv_floor: 100.0,
            },
            ..Default::default()
        };
        let cost = MatrixCostDecl {
            buy_fee: 1e-4,
            sell_fee: 1e-4,
            buy_slippage: 5e-4,
            sell_slippage: 5e-4,
        };
        let out = run_nav_account_weights(
            &w,
            &close,
            &close,
            &states,
            Some(&adv),
            3,
            2,
            &cost,
            None,
            &cfg,
        )
        .unwrap();
        assert!(out.cash_ratio.iter().all(|c| *c >= -1e-12));
        assert!(out.cost[1] > 6e-4, "sqrt impact should exceed base 6bps");
    }

    #[test]
    fn lot_rounding_floor_parity_and_default() {
        assert_eq!(
            NavAccountConfig::default().lot_rounding,
            LotRoundingPolicy::Floor
        );
        // 4 assets at px=120, lot=10 (lot_val=1200), cash=10_000, equal targets=2500.
        // Floor buys 2 lots (2400) per asset => 9600 invested, 400 idle cash (zero cost).
        let px = [120.0; 4];
        let target_vals = [2500.0; 4];
        let can_buy = [true; 4];
        let can_sell = [true; 4];
        let mut shares = [0.0; 4];
        let res = settle_lot_rebalance_step(
            &mut shares,
            &px,
            &target_vals,
            &can_buy,
            &can_sell,
            10_000.0,
            0.0,
            0.0,
            10,
            None,
            NavSlippageModel::Flat,
            LotRoundingPolicy::Floor,
            None,
        );
        assert_eq!(shares, [20.0, 20.0, 20.0, 20.0]);
        assert!((res.new_cash - 400.0).abs() < 1e-12);
        assert!((res.total_traded - 9600.0).abs() < 1e-12);
        assert!((res.total_fee - 0.0).abs() < 1e-12);

        // Also verify run_nav_account_weights default uses Floor identically.
        let close = [120.0; 8];
        let w = [0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25];
        let states = vec![TradableState::Normal; 8];
        let cfg = NavAccountConfig {
            booksize: 10_000.0,
            lot_size: Some(10),
            ..Default::default()
        };
        let out = run_nav_account_weights(
            &w,
            &close,
            &close,
            &states,
            None,
            2,
            4,
            &zero_cost(),
            None,
            &cfg,
        )
        .unwrap();
        assert!((out.cash_ratio[1] - 0.04).abs() < 1e-12);
    }

    #[test]
    fn greedy_topup_reduces_small_nav_cb_idle_cash_sharply() {
        // AF-103 scenario: ¥100,000 CN-CB account, 28 positions, lot_size=10,
        // varied bond prices ¥105..¥145.5, 6bps one-way cost.
        let n = 28usize;
        let cash0 = 100_000.0;
        let px: Vec<f64> = (0..n).map(|i| 105.0 + (i as f64) * 1.5).collect();
        let target_vals = vec![cash0 / (n as f64); n];
        let can_buy = vec![true; n];
        let can_sell = vec![true; n];
        let buy_rate = 6e-4;
        let sell_rate = 6e-4;

        let mut shares_floor = vec![0.0; n];
        let res_floor = settle_lot_rebalance_step(
            &mut shares_floor,
            &px,
            &target_vals,
            &can_buy,
            &can_sell,
            cash0,
            buy_rate,
            sell_rate,
            10,
            None,
            NavSlippageModel::Flat,
            LotRoundingPolicy::Floor,
            None,
        );

        let mut shares_topup = vec![0.0; n];
        let res_topup = settle_lot_rebalance_step(
            &mut shares_topup,
            &px,
            &target_vals,
            &can_buy,
            &can_sell,
            cash0,
            buy_rate,
            sell_rate,
            10,
            None,
            NavSlippageModel::Flat,
            LotRoundingPolicy::GreedyTopup,
            None,
        );

        let floor_cash_ratio = res_floor.new_cash / cash0;
        let topup_cash_ratio = res_topup.new_cash / cash0;
        assert!(
            floor_cash_ratio > 0.12,
            "expected >12% floor cash drag, got {floor_cash_ratio:.4}"
        );
        assert!(
            topup_cash_ratio < 0.02,
            "expected <2% greedy_topup idle cash, got {topup_cash_ratio:.4}"
        );
        assert!(res_topup.new_cash >= 0.0);

        // Strict post-fee cash conservation within 1e-10.
        let pos_val_topup: f64 = (0..n).map(|i| shares_topup[i] * px[i]).sum();
        let recon = pos_val_topup + res_topup.new_cash + res_topup.total_fee;
        assert!(
            (recon - cash0).abs() < 1e-10,
            "cash conservation violated: {recon} vs {cash0}"
        );

        // Every position is an exact multiple of lot_size=10 and <= floor + 1 lot.
        for i in 0..n {
            assert!((shares_topup[i] % 10.0).abs() < 1e-12);
            let floor_lots = (target_vals[i] / (px[i] * 10.0)).floor();
            assert!(
                shares_topup[i] <= (floor_lots + 1.0) * 10.0 + 1e-9,
                "asset {i} exceeded 1 lot above floor: {} vs {}",
                shares_topup[i],
                (floor_lots + 1.0) * 10.0
            );
        }

        // Verify parity through run_nav_account_weights as well.
        let mut close_mat = Vec::with_capacity(2 * n);
        close_mat.extend_from_slice(&px);
        close_mat.extend_from_slice(&px);
        let mut w_mat = vec![0.0; n];
        w_mat.extend(vec![1.0 / (n as f64); n]);
        let states = vec![TradableState::Normal; 2 * n];
        let cost = MatrixCostDecl {
            buy_fee: 1e-4,
            sell_fee: 1e-4,
            buy_slippage: 5e-4,
            sell_slippage: 5e-4,
        };
        let cfg = NavAccountConfig {
            booksize: cash0,
            lot_size: Some(10),
            lot_rounding: LotRoundingPolicy::GreedyTopup,
            ..Default::default()
        };
        let out = run_nav_account_weights(
            &w_mat, &close_mat, &close_mat, &states, None, 2, n, &cost, None, &cfg,
        )
        .unwrap();
        assert!(out.cash_ratio[1] < 0.02);
        assert!((out.cash_ratio[1] - res_topup.new_cash / out.nav[1]).abs() < 1e-12);
    }

    #[test]
    fn greedy_topup_respects_max_vals_cap_and_tradability() {
        // 4 assets, px=100, lot=10 (lot_val=1000).
        // Asset 0: cap=3500 (floor=3000, top-up to 4000 MUST be blocked by cap!)
        // Asset 1: can_buy=false (MUST stay at 0!)
        // Asset 2: target=0 (MUST stay at 0!)
        // Asset 3: cap=4500 (floor=3000, top-up to 4000 ALLOWED!)
        let px = [100.0; 4];
        let target_vals = [3600.0, 3600.0, 0.0, 3500.0];
        let max_vals = [3500.0, 5000.0, 5000.0, 4500.0];
        let can_buy = [true, false, true, true];
        let can_sell = [true; 4];
        let mut shares = [0.0; 4];
        let cash0 = 10_000.0;
        let res = settle_lot_rebalance_step(
            &mut shares,
            &px,
            &target_vals,
            &can_buy,
            &can_sell,
            cash0,
            0.001,
            0.001,
            10,
            None,
            NavSlippageModel::Flat,
            LotRoundingPolicy::GreedyTopup,
            Some(&max_vals),
        );
        assert_eq!(shares, [30.0, 0.0, 0.0, 40.0]);
        for i in 0..4 {
            assert!(shares[i] * px[i] <= max_vals[i] + 1e-9);
        }
        assert!(res.new_cash >= 0.0);
        let recon: f64 =
            (0..4).map(|i| shares[i] * px[i]).sum::<f64>() + res.new_cash + res.total_fee;
        assert!((recon - cash0).abs() < 1e-10);
    }

    #[test]
    fn greedy_topup_deterministic_tie_break_by_ascending_index() {
        // 5 identical assets, px=100, lot=10 (lot_val=1000), target=2500 each.
        // Floor buys 2 lots (2000) each = 10_000; remaining cash=2500 buys exactly 2 top-up lots.
        // All 5 have identical deficit (+500) -> indices 0 and 1 MUST win deterministically.
        let px = [100.0; 5];
        let target_vals = [2500.0; 5];
        let can_buy = [true; 5];
        let can_sell = [true; 5];
        let cash0 = 12_500.0;

        let mut shares1 = [0.0; 5];
        let r1 = settle_lot_rebalance_step(
            &mut shares1,
            &px,
            &target_vals,
            &can_buy,
            &can_sell,
            cash0,
            0.0,
            0.0,
            10,
            None,
            NavSlippageModel::Flat,
            LotRoundingPolicy::GreedyTopup,
            None,
        );
        assert_eq!(shares1, [30.0, 30.0, 20.0, 20.0, 20.0]);
        assert!((r1.new_cash - 500.0).abs() < 1e-12);

        let mut shares2 = [0.0; 5];
        let r2 = settle_lot_rebalance_step(
            &mut shares2,
            &px,
            &target_vals,
            &can_buy,
            &can_sell,
            cash0,
            0.0,
            0.0,
            10,
            None,
            NavSlippageModel::Flat,
            LotRoundingPolicy::GreedyTopup,
            None,
        );
        assert_eq!(shares1, shares2);
        assert_eq!(r1, r2);
    }

    #[test]
    fn nearest_lot_rounding_respects_cash_caps_and_no_wash_buyback() {
        // Asset 0: target=3600 (3.6 lots -> rounds to 4, capped at 3500 -> 3 lots)
        // Asset 1: target=3600 (3.6 lots -> rounds to 4, uncapped -> 4 lots)
        // Asset 2: target=2400 (2.4 lots -> rounds to 2 -> 2 lots)
        // Asset 3: starts at 50 shares (5000), target=3400 -> Phase 1 sells 2 lots to 3000;
        //          must NOT wash-buyback in Phase 2 even though cur_val < target_val.
        let px = [100.0; 4];
        let target_vals = [3600.0, 3600.0, 2400.0, 3400.0];
        let max_vals = [3500.0, 5000.0, 5000.0, 5000.0];
        let can_buy = [true; 4];
        let can_sell = [true; 4];
        let mut shares = [0.0, 0.0, 0.0, 50.0];
        let cash0 = 7_500.0;
        let initial_eq = cash0 + 50.0 * 100.0;

        let res = settle_lot_rebalance_step(
            &mut shares,
            &px,
            &target_vals,
            &can_buy,
            &can_sell,
            cash0,
            0.001,
            0.001,
            10,
            None,
            NavSlippageModel::Flat,
            LotRoundingPolicy::Nearest,
            Some(&max_vals),
        );
        assert_eq!(shares, [30.0, 40.0, 20.0, 30.0]);
        assert!(res.new_cash >= 0.0);
        let recon: f64 =
            (0..4).map(|i| shares[i] * px[i]).sum::<f64>() + res.new_cash + res.total_fee;
        assert!((recon - initial_eq).abs() < 1e-10);

        // Tight cash check: Nearest must never produce negative cash even when all assets round up.
        let mut shares_tight = [0.0; 3];
        let res_tight = settle_lot_rebalance_step(
            &mut shares_tight,
            &[100.0; 3],
            &[3600.0, 3600.0, 2800.0],
            &[true; 3],
            &[true; 3],
            10_000.0,
            0.002,
            0.002,
            10,
            None,
            NavSlippageModel::Flat,
            LotRoundingPolicy::Nearest,
            None,
        );
        assert!(res_tight.new_cash >= 0.0);
        let recon_tight: f64 =
            shares_tight.iter().sum::<f64>() * 100.0 + res_tight.new_cash + res_tight.total_fee;
        assert!((recon_tight - 10_000.0).abs() < 1e-10);
    }

    #[test]
    fn greedy_topup_with_sqrt_impact_exact_marginal_fee_and_conservation() {
        let n = 10usize;
        let cash0 = 35_000.0;
        let px: Vec<f64> = (0..n).map(|i| 110.0 + (i as f64) * 3.0).collect();
        let adv: Vec<f64> = (0..n).map(|i| 50_000.0 + (i as f64) * 10_000.0).collect();
        let target_vals = vec![cash0 / (n as f64); n];
        let can_buy = vec![true; n];
        let can_sell = vec![true; n];
        let buy_rate = 5e-4;
        let sell_rate = 5e-4;
        let slippage = NavSlippageModel::SqrtImpact {
            impact_bps: 30.0,
            adv_floor: 1_000.0,
        };

        let mut shares = vec![0.0; n];
        let res = settle_lot_rebalance_step(
            &mut shares,
            &px,
            &target_vals,
            &can_buy,
            &can_sell,
            cash0,
            buy_rate,
            sell_rate,
            10,
            Some(&adv),
            slippage,
            LotRoundingPolicy::GreedyTopup,
            None,
        );

        assert!(res.new_cash >= 0.0);
        assert!(
            res.new_cash / cash0 < 0.05,
            "idle cash should be small, got {}",
            res.new_cash / cash0
        );

        // Verify strict post-fee cash conservation.
        let pos_val: f64 = (0..n).map(|i| shares[i] * px[i]).sum();
        let recon = pos_val + res.new_cash + res.total_fee;
        assert!(
            (recon - cash0).abs() < 1e-10,
            "SqrtImpact conservation error: {recon} vs {cash0}"
        );

        // Verify exact telescoping marginal fee: total_fee equals sum of single-order
        // SqrtImpact fees for each asset's final bought notional.
        let expected_fee: f64 = (0..n)
            .map(|i| {
                let bv = shares[i] * px[i];
                bv * slippage.effective_rate(buy_rate, bv, Some(adv[i]))
            })
            .sum();
        assert!(
            (res.total_fee - expected_fee).abs() < 1e-10,
            "telescoping fee mismatch: {} vs {}",
            res.total_fee,
            expected_fee
        );
    }

    #[test]
    fn lot_rounding_policy_serde_roundtrip() {
        for (policy, expected_json) in [
            (LotRoundingPolicy::Floor, "\"floor\""),
            (LotRoundingPolicy::Nearest, "\"nearest\""),
            (LotRoundingPolicy::GreedyTopup, "\"greedy_topup\""),
        ] {
            let encoded = serde_json::to_string(&policy).unwrap();
            assert_eq!(encoded, expected_json);
            let decoded: LotRoundingPolicy = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, policy);
        }
    }

    #[test]
    fn resolve_limit_rule_for_schedule_bridge() {
        assert_eq!(
            resolve_limit_rule_for_schedule(LimitRule::Auto, FeeSchedule::CnCbPit),
            LimitRule::CnCbPit
        );
        assert_eq!(
            resolve_limit_rule_for_schedule(LimitRule::Auto, FeeSchedule::CnAsharePit),
            LimitRule::CnAsharePit
        );
        assert_eq!(
            resolve_limit_rule_for_schedule(LimitRule::Auto, FeeSchedule::Constant),
            LimitRule::ColumnsOnly
        );
        assert_eq!(
            resolve_limit_rule_for_schedule(LimitRule::None, FeeSchedule::CnAsharePit),
            LimitRule::None
        );
    }

    #[test]
    fn sell_before_buy_false_continuous_and_min_commission_conservation() {
        // Asset 0 wants to sell 5_000 -> 0; Asset 1 & 2 want to buy 0 -> 3_000 each.
        // Starting cash = 1_000. Under sell_before_buy = false, buys are capped strictly
        // to pre-existing cash (1_000) before sell proceeds arrive!
        let old_vals = [5_000.0, 0.0, 0.0];
        let target_vals = [0.0, 3_000.0, 3_000.0];
        let can_buy = [true; 3];
        let can_sell = [true; 3];
        let fee_params = NavFeeParams::from_day_cost(
            &MatrixCostDecl {
                buy_fee: 0.00025,
                sell_fee: 0.0008141,
                buy_slippage: 0.0005,
                sell_slippage: 0.0005,
            },
            5.0,
            Some(0.00025),
            Some(0.00025),
            NavSlippageModel::Flat,
        );
        let bbs = settle_continuous_rebalance_with_fees(
            &old_vals,
            &target_vals,
            &can_buy,
            &can_sell,
            1_000.0,
            fee_params,
            None,
            false,
        );
        let sbb = settle_continuous_rebalance_with_fees(
            &old_vals,
            &target_vals,
            &can_buy,
            &can_sell,
            1_000.0,
            fee_params,
            None,
            true,
        );
        // Buy-before-sell spends strictly <= 1_000 on buys (incl. 2 x ¥5 min_commission).
        let bbs_buys: f64 = bbs.buy_vals.iter().sum();
        assert!(bbs_buys < 1_000.0 && bbs_buys > 980.0);
        // Sell-before-buy uses sell proceeds to buy close to full 6_000 target.
        let sbb_buys: f64 = sbb.buy_vals.iter().sum();
        assert!(sbb_buys > 5_900.0);
        for res in [&bbs, &sbb] {
            let recon = res.new_vals.iter().sum::<f64>() + res.new_cash + res.total_fee;
            assert!((recon - 6_000.0).abs() < 1e-9);
            assert!(res.new_cash >= 0.0);
        }

        // Tight-cash multi-drop test (> 16 tiny orders with ¥5 min_commission and ¥20 cash).
        let old_many = vec![0.0; 25];
        let tgt_many: Vec<f64> = (1..=25).map(|k| (k as f64) * 2.0).collect();
        let cb_many = vec![true; 25];
        let cs_many = vec![true; 25];
        let tight = settle_continuous_rebalance_with_fees(
            &old_many, &tgt_many, &cb_many, &cs_many, 20.0, fee_params, None, false,
        );
        assert!(tight.new_cash >= 0.0);
        let recon_tight = tight.new_vals.iter().sum::<f64>() + tight.new_cash + tight.total_fee;
        assert!((recon_tight - 20.0).abs() < 1e-9);
    }

    #[test]
    fn sell_before_buy_false_lot_anti_wash_and_signed_steps() {
        // Lot buy-before-sell: cash=1_500, px=100, lot=10 (lot_val=1_000).
        // Asset 0 starts at 0, target=1_600 -> Nearest buys 2 lots? Capped to 1 lot (1_000).
        // Asset 1 starts at 30 shares (3_000), target=0 -> sold in Phase 2.
        // Asset 0 starts at 0, target=600 -> Nearest buys 1 lot (1_000 > target 600);
        // Phase 2 sells must NOT wash-sell Asset 0 back on the same bar!
        let px = [100.0, 100.0];
        let mut shares = [0.0, 30.0];
        let fee_params = NavFeeParams::from_flat_rates(0.001, 0.001, NavSlippageModel::Flat);
        let res = settle_lot_rebalance_step_with_fees(
            &mut shares,
            &px,
            &[600.0, 0.0],
            &[true, true],
            &[true, true],
            1_500.0,
            fee_params,
            10,
            None,
            LotRoundingPolicy::Nearest,
            None,
            false,
        );
        assert_eq!(shares, [10.0, 0.0]);
        let recon = shares[0] * 100.0 + shares[1] * 100.0 + res.new_cash + res.total_fee;
        assert!((recon - 4_500.0).abs() < 1e-9);

        // Signed continuous & signed lot direct calls.
        let mut s_cont = [0.0, 10.0];
        let sc = settle_signed_continuous_rebalance(
            &mut s_cont,
            &[100.0, 50.0],
            &[0.0, 500.0],
            &[-1_000.0, 0.0],
            &[true, true],
            &[true, true],
            5_000.0,
            fee_params,
            None,
        );
        assert!((s_cont[0] - (-10.0)).abs() < 1e-12);
        assert_eq!(s_cont[1], 0.0);
        assert!((sc.total_traded - 1_500.0).abs() < 1e-12);

        let mut s_lot = [0.0];
        let sl = settle_signed_lot_rebalance_step(
            &mut s_lot,
            &[100.0],
            &[-2_600.0],
            &[true],
            &[true],
            10_000.0,
            fee_params,
            10,
            None,
            LotRoundingPolicy::Nearest,
        );
        assert_eq!(s_lot[0], -30.0);
        assert!((sl.total_traded - 3_000.0).abs() < 1e-12);
    }
}
