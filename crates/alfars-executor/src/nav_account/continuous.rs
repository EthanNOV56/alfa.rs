//! Continuous (fractional-share) two-phase sell-then-buy and signed rebalance settlement.

use crate::cost::{NavFeeParams, NavSlippageModel};

use super::types::{ContinuousSettlement, LotSettlement};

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
