//! Pure-Rust scalar financial mathematics solvers shared identically across
//! Stage-1 DataSpec derived DSL (`alfars-data`) and Stage-2 Expr DSL (`alfars-expr`).
//!
//! All functions guarantee:
//! - strictly point-in-time, deterministic `f64` evaluation;
//! - zero `±Inf` outputs (invalid, arbitrage-violating, or non-convergent inputs return `f64::NAN`).

use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Standard normal CDF $\Phi(x)$ via `libm::erfc`.
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * FRAC_1_SQRT_2)
}

/// Standard normal PDF $\phi(x)$.
#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7; // 1 / sqrt(2 * pi)
    let _ = PI;
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Black-Scholes European call price and vega for positive `(spot, strike, tau, sigma)`.
#[inline]
pub fn bs_call_price_and_vega(spot: f64, strike: f64, rf: f64, tau: f64, sigma: f64) -> (f64, f64) {
    let sqrt_tau = tau.sqrt();
    let vol_sqrt_t = sigma * sqrt_tau;
    let d1 = ((spot / strike).ln() + (rf + 0.5 * sigma * sigma) * tau) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let df = (-rf * tau).exp();
    let price = spot * norm_cdf(d1) - strike * df * norm_cdf(d2);
    let vega = spot * norm_pdf(d1) * sqrt_tau;
    (price, vega)
}

/// Default minimum implied volatility bound for [`bs_implied_vol_scalar`].
pub const DEFAULT_BS_IV_MIN_VOL: f64 = 1e-4;
/// Default maximum implied volatility bound for [`bs_implied_vol_scalar`].
pub const DEFAULT_BS_IV_MAX_VOL: f64 = 5.0;

/// Invert the Black-Scholes European call pricing equation for implied volatility $\sigma$.
///
/// Uses safeguarded Newton-Raphson bracketed over `[min_vol, max_vol]` with
/// automatic bisection fallback whenever a Newton step exits the bracket or vega
/// vanishes. Returns `f64::NAN` for non-finite inputs, non-positive
/// `spot`/`strike`/`tau`/`min_vol`, `max_vol <= min_vol`, arbitrage-violating
/// prices, or prices strictly outside `[BS(min_vol), BS(max_vol)]`.
#[inline]
pub fn bs_implied_vol_scalar(
    option_price: f64,
    spot: f64,
    strike: f64,
    rf: f64,
    tau: f64,
    min_vol: f64,
    max_vol: f64,
) -> f64 {
    if !(option_price.is_finite()
        && spot.is_finite()
        && strike.is_finite()
        && rf.is_finite()
        && tau.is_finite()
        && min_vol.is_finite()
        && max_vol.is_finite())
    {
        return f64::NAN;
    }
    if spot <= 0.0
        || strike <= 0.0
        || tau <= 0.0
        || option_price <= 0.0
        || min_vol <= 0.0
        || max_vol <= min_vol
    {
        return f64::NAN;
    }

    let df = (-rf * tau).exp();
    if !df.is_finite() {
        return f64::NAN;
    }
    let intrinsic = (spot - strike * df).max(0.0);
    if option_price <= intrinsic || option_price >= spot {
        return f64::NAN;
    }

    let (p_lo, _) = bs_call_price_and_vega(spot, strike, rf, tau, min_vol);
    let f_lo = p_lo - option_price;
    if f_lo.abs() <= 1e-12 {
        return min_vol;
    }
    if f_lo > 0.0 || !f_lo.is_finite() {
        return f64::NAN;
    }

    let (p_hi, _) = bs_call_price_and_vega(spot, strike, rf, tau, max_vol);
    let f_hi = p_hi - option_price;
    if f_hi.abs() <= 1e-12 {
        return max_vol;
    }
    if f_hi < 0.0 || !f_hi.is_finite() {
        return f64::NAN;
    }

    let mut lo = min_vol;
    let mut hi = max_vol;
    // Reasonable initial guess clamped strictly inside (lo, hi)
    let guess = ((2.0 * PI / tau).sqrt() * (option_price / spot))
        .clamp(lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo));
    let mut sigma = if guess.is_finite() && guess > lo && guess < hi {
        guess
    } else {
        0.5 * (lo + hi)
    };

    for _ in 0..64 {
        let (p, vega) = bs_call_price_and_vega(spot, strike, rf, tau, sigma);
        let f = p - option_price;
        if !f.is_finite() {
            return f64::NAN;
        }
        if f.abs() <= 1e-11 || (hi - lo) <= 1e-10 {
            return if sigma.is_finite() { sigma } else { f64::NAN };
        }
        if f < 0.0 {
            lo = sigma;
        } else {
            hi = sigma;
        }
        let next = if vega.is_finite() && vega > 1e-14 {
            let cand = sigma - f / vega;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        sigma = next;
    }

    let mid = 0.5 * (lo + hi);
    if mid.is_finite() { mid } else { f64::NAN }
}

/// Black-Scholes-Merton European call/put price and vega with continuous dividend yield `q`
/// for positive `(spot, strike, tau, sigma)`.
#[inline]
fn bs_option_price_and_vega(
    spot: f64,
    strike: f64,
    rf: f64,
    q: f64,
    tau: f64,
    is_call: bool,
    sigma: f64,
) -> (f64, f64) {
    let sqrt_tau = tau.sqrt();
    let vol_sqrt_t = sigma * sqrt_tau;
    let d1 = ((spot / strike).ln() + (rf - q + 0.5 * sigma * sigma) * tau) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let df_q = (-q * tau).exp();
    let df_r = (-rf * tau).exp();
    let price = if is_call {
        spot * df_q * norm_cdf(d1) - strike * df_r * norm_cdf(d2)
    } else {
        strike * df_r * norm_cdf(-d2) - spot * df_q * norm_cdf(-d1)
    };
    let vega = spot * df_q * norm_pdf(d1) * sqrt_tau;
    (price, vega)
}

/// Invert the Black-Scholes-Merton European call/put pricing equation with continuous
/// dividend yield `q` for implied volatility $\sigma$.
///
/// Uses safeguarded Newton-Raphson bracketed over `[min_vol, max_vol]` with
/// automatic bisection fallback whenever a Newton step exits the bracket or vega
/// vanishes. Enforces strict European no-arbitrage bounds:
/// - Call: `(spot * e^{-q*tau} - strike * e^{-rf*tau}).max(0.0) < option_price < spot * e^{-q*tau}`
/// - Put: `(strike * e^{-rf*tau} - spot * e^{-q*tau}).max(0.0) < option_price < strike * e^{-rf*tau}`
///
/// Returns `f64::NAN` for non-finite inputs, non-positive `spot`/`strike`/`tau`/`min_vol`,
/// `max_vol <= min_vol`, arbitrage-violating prices, or prices strictly outside
/// `[BS(min_vol), BS(max_vol)]`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn bs_implied_vol_option_scalar(
    option_price: f64,
    spot: f64,
    strike: f64,
    rf: f64,
    q: f64,
    tau: f64,
    is_call: bool,
    min_vol: f64,
    max_vol: f64,
) -> f64 {
    if !(option_price.is_finite()
        && spot.is_finite()
        && strike.is_finite()
        && rf.is_finite()
        && q.is_finite()
        && tau.is_finite()
        && min_vol.is_finite()
        && max_vol.is_finite())
    {
        return f64::NAN;
    }
    if spot <= 0.0
        || strike <= 0.0
        || tau <= 0.0
        || option_price <= 0.0
        || min_vol <= 0.0
        || max_vol <= min_vol
    {
        return f64::NAN;
    }

    let df_r = (-rf * tau).exp();
    let df_q = (-q * tau).exp();
    if !df_r.is_finite() || df_r <= 0.0 || !df_q.is_finite() || df_q <= 0.0 {
        return f64::NAN;
    }
    let pv_spot = spot * df_q;
    let pv_strike = strike * df_r;
    if !pv_spot.is_finite() || !pv_strike.is_finite() {
        return f64::NAN;
    }

    let (intrinsic, upper) = if is_call {
        ((pv_spot - pv_strike).max(0.0), pv_spot)
    } else {
        ((pv_strike - pv_spot).max(0.0), pv_strike)
    };
    if option_price <= intrinsic || option_price >= upper {
        return f64::NAN;
    }

    let endpoint_tol = 1e-12 * option_price.min(1.0);
    let (p_lo, _) = bs_option_price_and_vega(spot, strike, rf, q, tau, is_call, min_vol);
    let f_lo = p_lo - option_price;
    if f_lo.abs() <= endpoint_tol {
        return min_vol;
    }
    if f_lo > 0.0 || !f_lo.is_finite() {
        return f64::NAN;
    }

    let (p_hi, _) = bs_option_price_and_vega(spot, strike, rf, q, tau, is_call, max_vol);
    let f_hi = p_hi - option_price;
    if f_hi.abs() <= endpoint_tol {
        return max_vol;
    }
    if f_hi < 0.0 || !f_hi.is_finite() {
        return f64::NAN;
    }

    let mut lo = min_vol;
    let mut hi = max_vol;
    let time_value = option_price - intrinsic;
    let guess = ((2.0 * PI / tau).sqrt() * (time_value / pv_spot))
        .clamp(lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo));
    let mut sigma = if guess.is_finite() && guess > lo && guess < hi {
        guess
    } else {
        0.5 * (lo + hi)
    };

    let price_tol = 1e-11 * option_price.min(1.0);
    for _ in 0..64 {
        let (p, vega) = bs_option_price_and_vega(spot, strike, rf, q, tau, is_call, sigma);
        let f = p - option_price;
        if !f.is_finite() {
            return f64::NAN;
        }
        if f.abs() <= price_tol || (hi - lo) <= 1e-10 {
            return if sigma.is_finite() { sigma } else { f64::NAN };
        }
        if f < 0.0 {
            lo = sigma;
        } else {
            hi = sigma;
        }
        sigma = if vega.is_finite() && vega > 1e-14 {
            let cand = sigma - f / vega;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
    }

    let mid = 0.5 * (lo + hi);
    if mid.is_finite() { mid } else { f64::NAN }
}

/// Evaluate present value and derivative $d(\text{PV})/dr$ under continuous discounting $r$:
///
/// $$\text{PV}(r) = R e^{-r T} + \sum_{j=0}^{n_c - 1} c e^{-r (t_0 + j)}$$
///
/// where annual coupon dates are the remaining anniversary dates $t_0 + j \le T$
/// ($m = \lceil T \rceil$, $t_0 = T - (m - 1) \in (0, 1]$).
/// When `redemption_inclusive` is `false`, $n_c = m$ (final coupon paid in addition to $R$);
/// when `redemption_inclusive` is `true`, $n_c = m - 1$ ($R$ already includes the final coupon).
#[inline]
fn bond_pv_and_deriv_cont(
    remain_years: f64,
    redemption: f64,
    avg_coupon: f64,
    r: f64,
    redemption_inclusive: bool,
) -> (f64, f64) {
    let e_t = (-r * remain_years).exp();
    let mut pv = redemption * e_t;
    let mut dpv = -remain_years * pv;

    if avg_coupon > 0.0 {
        let m_f = remain_years.ceil();
        let m = m_f as usize;
        let t0 = remain_years - ((m - 1) as f64);
        let n_coupons = if redemption_inclusive {
            m.saturating_sub(1)
        } else {
            m
        };
        if n_coupons == 0 {
            return (pv, dpv);
        }
        if n_coupons <= 256 {
            for j in 0..n_coupons {
                let tj = t0 + (j as f64);
                let disc = (-r * tj).exp();
                let term = avg_coupon * disc;
                pv += term;
                dpv -= tj * term;
            }
        } else {
            // Closed-form geometric series for extreme maturities (n_coupons > 256)
            if r.abs() < 1e-8 {
                let mf = n_coupons as f64;
                let sum_t = mf * t0 + 0.5 * mf * (mf - 1.0);
                let sum_t2 =
                    mf * t0 * t0 + t0 * mf * (mf - 1.0) + (mf - 1.0) * mf * (2.0 * mf - 1.0) / 6.0;
                pv += avg_coupon * (mf - r * sum_t);
                dpv += avg_coupon * (-sum_t + r * sum_t2);
            } else {
                let e_t0 = (-r * t0).exp();
                let q = (-r).exp();
                let q_m = (-r * (n_coupons as f64)).exp();
                let denom = 1.0 - q;
                let s = (1.0 - q_m) / denom;
                let ds_dr = ((n_coupons as f64) * q_m * denom - (1.0 - q_m) * q) / (denom * denom);
                let coup_pv = avg_coupon * e_t0 * s;
                let coup_dpv = avg_coupon * e_t0 * (-t0 * s + ds_dr);
                pv += coup_pv;
                dpv += coup_dpv;
            }
        }
    }

    (pv, dpv)
}

/// Solve annualized bond Yield-To-Maturity (YTM) in decimal (`0.05` = 5%/yr).
///
/// Backward-compatible wrapper (`redemption_inclusive = false`) around
/// [`bond_ytm_scalar_with_inclusive`].
#[inline]
pub fn bond_ytm_scalar(
    price: f64,
    remain_years: f64,
    redemption: f64,
    avg_coupon: f64,
    continuous: bool,
) -> f64 {
    bond_ytm_scalar_with_inclusive(
        price,
        remain_years,
        redemption,
        avg_coupon,
        continuous,
        false,
    )
}

/// Solve annualized bond Yield-To-Maturity (YTM) or Yield-To-Put (YTP) in decimal.
///
/// Internally solves the smooth continuous-rate root $r$ of:
/// $$P = R e^{-r T} + \sum_{j=0}^{n_c - 1} c \, e^{-r (t_0 + j)}$$
/// where $t_0 = T - (\lceil T \rceil - 1) \in (0, 1]$, and $n_c = \lceil T \rceil$ when
/// `redemption_inclusive == false` or $n_c = \lceil T \rceil - 1$ when
/// `redemption_inclusive == true` (e.g., China CB redemption/put prices that already
/// include the final period's coupon).
#[inline]
pub fn bond_ytm_scalar_with_inclusive(
    price: f64,
    remain_years: f64,
    redemption: f64,
    avg_coupon: f64,
    continuous: bool,
    redemption_inclusive: bool,
) -> f64 {
    if !(price.is_finite()
        && remain_years.is_finite()
        && redemption.is_finite()
        && avg_coupon.is_finite())
    {
        return f64::NAN;
    }
    if price <= 0.0 || remain_years <= 0.0 || redemption <= 0.0 || avg_coupon < 0.0 {
        return f64::NAN;
    }

    let m = remain_years.ceil() as usize;
    let has_coupons = avg_coupon > 0.0 && (!redemption_inclusive || m > 1);

    let r = if !has_coupons {
        (redemption / price).ln() / remain_years
    } else {
        // Guard initial lower bracket against exp(-lo * remain_years) overflow on extreme maturities (> 142y).
        let mut lo = (-5.0_f64).max(-500.0 / remain_years);
        let mut hi = 10.0_f64;

        let f_of = |x: f64| -> f64 {
            let (pv, _) = bond_pv_and_deriv_cont(
                remain_years,
                redemption,
                avg_coupon,
                x,
                redemption_inclusive,
            );
            pv - price
        };

        // Expand bracket gently if extreme distressed/short-maturity yields lie outside [-5, 10]
        let mut f_lo = f_of(lo);
        for _ in 0..8 {
            if f_lo.is_finite() && f_lo >= 0.0 {
                break;
            }
            lo *= 2.0;
            f_lo = f_of(lo);
        }
        let mut f_hi = f_of(hi);
        for _ in 0..8 {
            if f_hi.is_finite() && f_hi <= 0.0 {
                break;
            }
            hi *= 2.0;
            f_hi = f_of(hi);
        }

        if !(f_lo.is_finite() && f_hi.is_finite() && f_lo >= 0.0 && f_hi <= 0.0) {
            return f64::NAN;
        }
        if f_lo.abs() <= 1e-12 {
            lo
        } else if f_hi.abs() <= 1e-12 {
            hi
        } else {
            let eff_coupons = if redemption_inclusive {
                (remain_years - 1.0).max(0.0)
            } else {
                remain_years
            };
            // Smooth initial guess from zero-coupon + approximate coupon yield
            let init = (((redemption + avg_coupon * eff_coupons) / price).ln() / remain_years)
                .clamp(lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo));
            let mut x = if init.is_finite() && init > lo && init < hi {
                init
            } else {
                0.5 * (lo + hi)
            };

            for _ in 0..64 {
                let (pv, dpv) = bond_pv_and_deriv_cont(
                    remain_years,
                    redemption,
                    avg_coupon,
                    x,
                    redemption_inclusive,
                );
                let f = pv - price;
                if !f.is_finite() {
                    return f64::NAN;
                }
                if f.abs() <= 1e-11 || (hi - lo) <= 1e-11 {
                    break;
                }
                // PV(r) is strictly decreasing in r: f > 0 => root > x, f < 0 => root < x
                if f > 0.0 {
                    lo = x;
                } else {
                    hi = x;
                }
                let next = if dpv.is_finite() && dpv < -1e-14 {
                    let cand = x - f / dpv;
                    if cand > lo && cand < hi {
                        cand
                    } else {
                        0.5 * (lo + hi)
                    }
                } else {
                    0.5 * (lo + hi)
                };
                x = next;
            }
            x
        }
    };

    if !r.is_finite() {
        return f64::NAN;
    }
    let out = if continuous { r } else { r.exp_m1() };
    if out.is_finite() { out } else { f64::NAN }
}

/// Default lower yield bound for [`cashflow_irr_scalar`].
pub const DEFAULT_CASHFLOW_IRR_LOW: f64 = -0.95;
/// Default upper yield bound for [`cashflow_irr_scalar`].
pub const DEFAULT_CASHFLOW_IRR_HIGH: f64 = 5.0;

/// Solve annual effective IRR $y \in (\text{low}, \text{high})$ for an arbitrary
/// schedule of future cashflows $(CF_k, t_k)$:
/// $$\sum_{k=1}^{m} \frac{CF_k}{(1 + y)^{t_k}} = P_{\text{dirty}}$$
///
/// Unused trailing slots may be padded with `(NaN, NaN)`. Returns `f64::NAN` on:
/// - non-finite or non-positive `dirty_price`, invalid bounds (`low <= -1.0` or `high <= low`),
/// - mismatched lengths or half-finite `(cf_k, t_k)` slots,
/// - zero active cashflows, non-positive or non-strictly-increasing `t_k`,
/// - unbracketed root or residual `|PV(y) - P| / max(P, 1.0) >= 1e-9`.
pub fn cashflow_irr_scalar(
    dirty_price: f64,
    cashflows: &[f64],
    times_years: &[f64],
    low: f64,
    high: f64,
) -> f64 {
    if !(dirty_price.is_finite()
        && dirty_price > 0.0
        && low.is_finite()
        && high.is_finite()
        && low > -1.0
        && high > low)
    {
        return f64::NAN;
    }
    if cashflows.len() != times_years.len() || cashflows.is_empty() {
        return f64::NAN;
    }

    // Validate active pairs without heap allocation for typical bond schedules (up to 64 slots)
    let mut active_cf = [0.0_f64; 64];
    let mut active_t = [0.0_f64; 64];
    let mut overflow_pairs: Vec<(f64, f64)> = Vec::new();
    let mut count = 0usize;
    let mut prev_t = 0.0_f64;

    for (&cf, &t) in cashflows.iter().zip(times_years.iter()) {
        let cf_ok = cf.is_finite();
        let t_ok = t.is_finite();
        if !cf_ok && !t_ok {
            continue;
        }
        if cf_ok != t_ok {
            return f64::NAN;
        }
        if t <= 0.0 || (count > 0 && t <= prev_t) {
            return f64::NAN;
        }
        prev_t = t;
        if let (Some(cf_slot), Some(t_slot)) = (active_cf.get_mut(count), active_t.get_mut(count)) {
            *cf_slot = cf;
            *t_slot = t;
        } else {
            if count == 64 {
                overflow_pairs.reserve(cashflows.len());
                overflow_pairs.extend(active_cf.iter().copied().zip(active_t.iter().copied()));
            }
            overflow_pairs.push((cf, t));
        }
        count += 1;
    }

    if count == 0 {
        return f64::NAN;
    }

    let eval_pv = |y: f64| -> f64 {
        let ln1py = (1.0 + y).ln();
        if !ln1py.is_finite() {
            return f64::NAN;
        }
        let mut pv = 0.0_f64;
        if count <= 64 {
            for (&cf, &t) in active_cf.iter().zip(active_t.iter()).take(count) {
                let expo = (-t * ln1py).clamp(-700.0, 700.0);
                pv += cf * expo.exp();
            }
        } else {
            for &(cf, t) in &overflow_pairs {
                let expo = (-t * ln1py).clamp(-700.0, 700.0);
                pv += cf * expo.exp();
            }
        }
        pv
    };

    let pv_lo = eval_pv(low);
    let pv_hi = eval_pv(high);
    if !(pv_lo.is_finite() && pv_hi.is_finite()) {
        return f64::NAN;
    }
    if pv_lo < dirty_price || pv_hi > dirty_price {
        return f64::NAN;
    }

    let mut lo = low;
    let mut hi = high;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let pv_mid = eval_pv(mid);
        if !pv_mid.is_finite() {
            return f64::NAN;
        }
        if (pv_mid - dirty_price).abs() <= 1e-13 * dirty_price.max(1.0) || (hi - lo) <= 1e-13 {
            lo = mid;
            hi = mid;
            break;
        }
        if pv_mid > dirty_price {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let y = 0.5 * (lo + hi);
    if !y.is_finite() {
        return f64::NAN;
    }
    let final_pv = eval_pv(y);
    if !final_pv.is_finite() || (final_pv - dirty_price).abs() / dirty_price.max(1.0) >= 1e-9 {
        return f64::NAN;
    }
    y
}

/// Standard normal inverse CDF $\Phi^{-1}(p)$ using Acklam's rational approximation
/// refined with one Halley step to near machine precision (`< 1e-14`).
/// Returns `f64::NAN` for non-finite `p`, `p <= 0.0`, or `p >= 1.0`.
#[inline]
pub fn norm_inv_scalar(p: f64) -> f64 {
    if !(p.is_finite() && p > 0.0 && p < 1.0) {
        return f64::NAN;
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Single Halley refinement against libm::erfc-based norm_cdf
    let err = norm_cdf(x) - p;
    let pdf = norm_pdf(x);
    if pdf > 0.0 && err.is_finite() {
        let u = err / pdf;
        let denom = 1.0 + 0.5 * x * u;
        if denom.abs() > 1e-12 {
            let x1 = x - u / denom;
            if x1.is_finite() {
                x = x1;
            }
        }
    }
    if x.is_finite() { x } else { f64::NAN }
}

/// Lentz continued-fraction evaluation of incomplete beta $I_x(a, b)$ for $x \le (a + 1)/(a + b + 2)$.
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 200;
    const EPS: f64 = 3.0e-15;
    const FPMIN: f64 = 1.0e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function $I_x(a, b)$ given both $x$ and $1 - x$
/// to prevent catastrophic cancellation when $x \approx 1$.
fn reg_inc_beta_complement(x: f64, one_minus_x: f64, a: f64, b: f64) -> f64 {
    if !(x.is_finite()
        && one_minus_x.is_finite()
        && a.is_finite()
        && b.is_finite()
        && a > 0.0
        && b > 0.0)
    {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if one_minus_x <= 0.0 || x >= 1.0 {
        return 1.0;
    }
    let ln_bt =
        libm::lgamma(a + b) - libm::lgamma(a) - libm::lgamma(b) + a * x.ln() + b * one_minus_x.ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        (bt * betacf(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - bt * betacf(b, a, one_minus_x) / b).clamp(0.0, 1.0)
    }
}

/// Exact Student-$t$ cumulative distribution function $F_t(x; \nu)$ in `[0.0, 1.0]`.
/// Returns `f64::NAN` when `x` is non-finite or `df` is non-finite / `<= 0.0`.
#[inline]
pub fn student_t_cdf_scalar(x: f64, df: f64) -> f64 {
    if !(x.is_finite() && df.is_finite() && df > 0.0) {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.5;
    }
    if df > 1.0e8 {
        return norm_cdf(x);
    }
    let x2 = x * x;
    let denom = df + x2;
    let z = df / denom;
    let one_minus_z = x2 / denom;
    let ib = reg_inc_beta_complement(z, one_minus_z, 0.5 * df, 0.5);
    if !ib.is_finite() {
        return f64::NAN;
    }
    let out = if x > 0.0 { 1.0 - 0.5 * ib } else { 0.5 * ib };
    out.clamp(0.0, 1.0)
}

/// Analytical Black-Scholes European call price with continuous dividend yield `q`.
/// At exact expiry `tau == 0.0` (with valid positive `spot, strike, vol` and finite `rf, q`),
/// returns `max(spot - strike, 0.0)`.
#[inline]
pub fn bs_call_scalar(spot: f64, strike: f64, tau: f64, vol: f64, rf: f64, q: f64) -> f64 {
    if !(spot.is_finite()
        && strike.is_finite()
        && tau.is_finite()
        && vol.is_finite()
        && rf.is_finite()
        && q.is_finite())
    {
        return f64::NAN;
    }
    if spot <= 0.0 || strike <= 0.0 || vol <= 0.0 || tau < 0.0 {
        return f64::NAN;
    }
    if tau == 0.0 {
        return (spot - strike).max(0.0);
    }
    let sqrt_t = tau.sqrt();
    let v_sqrt_t = vol * sqrt_t;
    let d1 = ((spot / strike).ln() + (rf - q + 0.5 * vol * vol) * tau) / v_sqrt_t;
    let d2 = d1 - v_sqrt_t;
    let out = spot * (-q * tau).exp() * norm_cdf(d1) - strike * (-rf * tau).exp() * norm_cdf(d2);
    if out.is_finite() {
        out.max(0.0)
    } else {
        f64::NAN
    }
}

/// Analytical Black-Scholes European put price with continuous dividend yield `q`.
#[inline]
pub fn bs_put_scalar(spot: f64, strike: f64, tau: f64, vol: f64, rf: f64, q: f64) -> f64 {
    if !(spot.is_finite()
        && strike.is_finite()
        && tau.is_finite()
        && vol.is_finite()
        && rf.is_finite()
        && q.is_finite())
    {
        return f64::NAN;
    }
    if spot <= 0.0 || strike <= 0.0 || vol <= 0.0 || tau < 0.0 {
        return f64::NAN;
    }
    if tau == 0.0 {
        return (strike - spot).max(0.0);
    }
    let sqrt_t = tau.sqrt();
    let v_sqrt_t = vol * sqrt_t;
    let d1 = ((spot / strike).ln() + (rf - q + 0.5 * vol * vol) * tau) / v_sqrt_t;
    let d2 = d1 - v_sqrt_t;
    let out = strike * (-rf * tau).exp() * norm_cdf(-d2) - spot * (-q * tau).exp() * norm_cdf(-d1);
    if out.is_finite() {
        out.max(0.0)
    } else {
        f64::NAN
    }
}

/// Analytical Black-Scholes European call Delta $\partial C / \partial S$.
#[inline]
pub fn bs_delta_scalar(spot: f64, strike: f64, tau: f64, vol: f64, rf: f64, q: f64) -> f64 {
    if !(spot.is_finite()
        && strike.is_finite()
        && tau.is_finite()
        && vol.is_finite()
        && rf.is_finite()
        && q.is_finite())
        || spot <= 0.0
        || strike <= 0.0
        || vol <= 0.0
        || tau <= 0.0
    {
        return f64::NAN;
    }
    let v_sqrt_t = vol * tau.sqrt();
    let d1 = ((spot / strike).ln() + (rf - q + 0.5 * vol * vol) * tau) / v_sqrt_t;
    let out = (-q * tau).exp() * norm_cdf(d1);
    if out.is_finite() { out } else { f64::NAN }
}

/// Analytical Black-Scholes European option Delta $\partial V / \partial S$.
///
/// - Call (`is_call == true`): $e^{-q T} \Phi(d_1)$
/// - Put (`is_call == false`): $e^{-q T} (\Phi(d_1) - 1) = -e^{-q T} \Phi(-d_1)$
#[inline]
pub fn bs_option_delta_scalar(
    spot: f64,
    strike: f64,
    tau: f64,
    vol: f64,
    rf: f64,
    q: f64,
    is_call: bool,
) -> f64 {
    if !(spot.is_finite()
        && strike.is_finite()
        && tau.is_finite()
        && vol.is_finite()
        && rf.is_finite()
        && q.is_finite())
        || spot <= 0.0
        || strike <= 0.0
        || vol <= 0.0
        || tau <= 0.0
    {
        return f64::NAN;
    }
    let v_sqrt_t = vol * tau.sqrt();
    let d1 = ((spot / strike).ln() + (rf - q + 0.5 * vol * vol) * tau) / v_sqrt_t;
    let df_q = (-q * tau).exp();
    let out = if is_call {
        df_q * norm_cdf(d1)
    } else {
        -df_q * norm_cdf(-d1)
    };
    if out.is_finite() { out } else { f64::NAN }
}

/// Analytical Black-Scholes European put Delta $\partial P / \partial S = -e^{-q T} \Phi(-d_1)$.
#[inline]
pub fn bs_put_delta_scalar(spot: f64, strike: f64, tau: f64, vol: f64, rf: f64, q: f64) -> f64 {
    bs_option_delta_scalar(spot, strike, tau, vol, rf, q, false)
}

/// Analytical Black-Scholes European call/put Gamma $\partial^2 C / \partial S^2$.
#[inline]
pub fn bs_gamma_scalar(spot: f64, strike: f64, tau: f64, vol: f64, rf: f64, q: f64) -> f64 {
    if !(spot.is_finite()
        && strike.is_finite()
        && tau.is_finite()
        && vol.is_finite()
        && rf.is_finite()
        && q.is_finite())
        || spot <= 0.0
        || strike <= 0.0
        || vol <= 0.0
        || tau <= 0.0
    {
        return f64::NAN;
    }
    let v_sqrt_t = vol * tau.sqrt();
    let d1 = ((spot / strike).ln() + (rf - q + 0.5 * vol * vol) * tau) / v_sqrt_t;
    let out = (-q * tau).exp() * norm_pdf(d1) / (spot * v_sqrt_t);
    if out.is_finite() { out } else { f64::NAN }
}

/// Analytical Black-Scholes European call/put Vega $\partial C / \partial \sigma$.
#[inline]
pub fn bs_vega_scalar(spot: f64, strike: f64, tau: f64, vol: f64, rf: f64, q: f64) -> f64 {
    if !(spot.is_finite()
        && strike.is_finite()
        && tau.is_finite()
        && vol.is_finite()
        && rf.is_finite()
        && q.is_finite())
        || spot <= 0.0
        || strike <= 0.0
        || vol <= 0.0
        || tau <= 0.0
    {
        return f64::NAN;
    }
    let sqrt_t = tau.sqrt();
    let v_sqrt_t = vol * sqrt_t;
    let d1 = ((spot / strike).ln() + (rf - q + 0.5 * vol * vol) * tau) / v_sqrt_t;
    let out = spot * (-q * tau).exp() * norm_pdf(d1) * sqrt_t;
    if out.is_finite() { out } else { f64::NAN }
}

/// Analytical Black-Scholes European call Theta $-\partial C / \partial T$ (per year).
#[inline]
pub fn bs_theta_scalar(spot: f64, strike: f64, tau: f64, vol: f64, rf: f64, q: f64) -> f64 {
    if !(spot.is_finite()
        && strike.is_finite()
        && tau.is_finite()
        && vol.is_finite()
        && rf.is_finite()
        && q.is_finite())
        || spot <= 0.0
        || strike <= 0.0
        || vol <= 0.0
        || tau <= 0.0
    {
        return f64::NAN;
    }
    let sqrt_t = tau.sqrt();
    let v_sqrt_t = vol * sqrt_t;
    let d1 = ((spot / strike).ln() + (rf - q + 0.5 * vol * vol) * tau) / v_sqrt_t;
    let d2 = d1 - v_sqrt_t;
    let df_q = (-q * tau).exp();
    let df_r = (-rf * tau).exp();
    let out = -spot * df_q * norm_pdf(d1) * vol / (2.0 * sqrt_t)
        - rf * strike * df_r * norm_cdf(d2)
        + q * spot * df_q * norm_cdf(d1);
    if out.is_finite() { out } else { f64::NAN }
}

/// Tsiveriotis-Fernandes (1998) split-discounting convertible bond binomial pricer.
#[derive(Debug, Clone, Copy)]
pub struct TfBinomialCbParams {
    pub spot: f64,
    pub conv_price: f64,
    pub face: f64,
    pub redemp: f64,
    pub tau: f64,
    pub rf: f64,
    pub vol: f64,
    pub credit_spread: f64,
    pub n_steps: usize,
    pub call_trigger_cv: f64,
    pub call_start_time: f64,
    pub call_price: f64,
    pub put_start_time: f64,
    pub put_price: f64,
    pub coupon: f64,
    pub final_coupon_included: bool,
}

/// Evaluate Tsiveriotis-Fernandes (1998) split-discounting convertible bond value.
pub fn tf_binomial_cb_scalar(p: TfBinomialCbParams) -> f64 {
    if !(p.spot.is_finite()
        && p.conv_price.is_finite()
        && p.face.is_finite()
        && p.redemp.is_finite()
        && p.tau.is_finite()
        && p.rf.is_finite()
        && p.vol.is_finite()
        && p.credit_spread.is_finite()
        && p.coupon.is_finite())
    {
        return f64::NAN;
    }
    if p.spot <= 0.0
        || p.conv_price <= 0.0
        || p.face <= 0.0
        || p.redemp <= 0.0
        || p.tau < 0.0
        || p.vol <= 0.0
        || p.credit_spread < 0.0
        || p.coupon < 0.0
        || p.n_steps == 0
        || p.n_steps > 2000
    {
        return f64::NAN;
    }

    let conv_ratio = p.face / p.conv_price;
    if p.tau == 0.0 {
        let out = (conv_ratio * p.spot).max(p.redemp);
        return if out.is_finite() { out } else { f64::NAN };
    }

    let n = p.n_steps;
    let dt = p.tau / (n as f64);
    let sqrt_dt = dt.sqrt();
    let vol_sqrt_dt = p.vol * sqrt_dt;
    let u = vol_sqrt_dt.exp();
    let d = (-vol_sqrt_dt).exp();
    let er_dt = (p.rf * dt).exp();
    let prob = (er_dt - d) / (u - d);
    if !(prob.is_finite() && prob > 0.0 && prob < 1.0) {
        return f64::NAN;
    }

    let df_rf = (-p.rf * dt).exp();
    let df_cs = (-(p.rf + p.credit_spread) * dt).exp();
    if !(df_rf.is_finite() && df_cs.is_finite()) {
        return f64::NAN;
    }

    let has_call = p.call_price.is_finite() && p.call_price > 0.0;
    let call_trig = if p.call_trigger_cv.is_finite() {
        p.call_trigger_cv
    } else {
        0.0
    };
    let call_start = if p.call_start_time.is_finite() {
        p.call_start_time
    } else {
        0.0
    };
    let has_put = p.put_price.is_finite() && p.put_price > 0.0;
    let put_start = if p.put_start_time.is_finite() {
        p.put_start_time
    } else {
        0.0
    };

    let base_cv = conv_ratio * p.spot;
    let mut eq = vec![0.0_f64; n + 1];
    let mut bd = vec![0.0_f64; n + 1];

    // Terminal boundary i = n
    for (j, (eq_j, bd_j)) in eq.iter_mut().zip(bd.iter_mut()).enumerate() {
        let expo = (((2 * j) as isize - n as isize) as f64 * vol_sqrt_dt).clamp(-700.0, 700.0);
        let cv = base_cv * expo.exp();
        if cv >= p.redemp {
            *eq_j = cv;
            *bd_j = 0.0;
        } else {
            *eq_j = 0.0;
            *bd_j = p.redemp;
        }
    }

    let one_minus_p = 1.0 - prob;
    for i in (0..n).rev() {
        let t_i = (i as f64) * dt;
        let step_cpn = if p.final_coupon_included && t_i > p.tau - 1.0 {
            0.0
        } else {
            p.face * p.coupon * dt * df_cs
        };
        for j in 0..=i {
            let (Some(&eq_lo), Some(&eq_hi), Some(&bd_lo), Some(&bd_hi)) =
                (eq.get(j), eq.get(j + 1), bd.get(j), bd.get(j + 1))
            else {
                return f64::NAN;
            };
            let mut e = df_rf * (prob * eq_hi + one_minus_p * eq_lo);
            let mut b = df_cs * (prob * bd_hi + one_minus_p * bd_lo) + step_cpn;
            let expo = (((2 * j) as isize - i as isize) as f64 * vol_sqrt_dt).clamp(-700.0, 700.0);
            let cv = base_cv * expo.exp();

            // 1. Soft-trigger / windowed Call
            if has_call && t_i >= call_start && cv >= call_trig && (e + b) > p.call_price {
                if cv >= p.call_price {
                    e = cv;
                    b = 0.0;
                } else {
                    e = 0.0;
                    b = p.call_price;
                }
            }
            // 2. Windowed Put
            if has_put && t_i >= put_start && (e + b) < p.put_price && p.put_price >= cv {
                e = 0.0;
                b = p.put_price;
            }
            // 3. American Conversion
            if cv > (e + b) {
                e = cv;
                b = 0.0;
            }
            if let (Some(eq_slot), Some(bd_slot)) = (eq.get_mut(j), bd.get_mut(j)) {
                *eq_slot = e;
                *bd_slot = b;
            }
        }
    }

    let out = match (eq.first(), bd.first()) {
        (Some(&e0), Some(&b0)) => e0 + b0,
        _ => f64::NAN,
    };
    if out.is_finite() { out } else { f64::NAN }
}

/// Discounted Black (1976) forward option price and vega.
#[inline]
fn black76_price_and_vega(
    forward: f64,
    strike: f64,
    tau: f64,
    rf: f64,
    is_call: bool,
    sigma: f64,
) -> (f64, f64) {
    let sqrt_t = tau.sqrt();
    let v_sqrt_t = sigma * sqrt_t;
    let d1 = ((forward / strike).ln() + 0.5 * sigma * sigma * tau) / v_sqrt_t;
    let d2 = d1 - v_sqrt_t;
    let df = (-rf * tau).exp();
    let price = if is_call {
        df * (forward * norm_cdf(d1) - strike * norm_cdf(d2))
    } else {
        df * (strike * norm_cdf(-d2) - forward * norm_cdf(-d1))
    };
    let vega = df * forward * norm_pdf(d1) * sqrt_t;
    (price, vega)
}

/// Invert discounted Black (1976) lognormal forward option price for implied volatility.
#[allow(clippy::too_many_arguments)]
pub fn black76_iv_scalar(
    option_price: f64,
    forward: f64,
    strike: f64,
    tau: f64,
    rf: f64,
    is_call: bool,
    min_vol: f64,
    max_vol: f64,
) -> f64 {
    if !(option_price.is_finite()
        && forward.is_finite()
        && strike.is_finite()
        && tau.is_finite()
        && rf.is_finite()
        && min_vol.is_finite()
        && max_vol.is_finite())
    {
        return f64::NAN;
    }
    if forward <= 0.0
        || strike <= 0.0
        || tau <= 0.0
        || option_price <= 0.0
        || min_vol <= 0.0
        || max_vol <= min_vol
    {
        return f64::NAN;
    }
    let df = (-rf * tau).exp();
    if !df.is_finite() || df <= 0.0 {
        return f64::NAN;
    }
    let intrinsic = if is_call {
        df * (forward - strike).max(0.0)
    } else {
        df * (strike - forward).max(0.0)
    };
    let upper = if is_call { df * forward } else { df * strike };
    if option_price <= intrinsic || option_price >= upper {
        return f64::NAN;
    }

    let (p_lo, _) = black76_price_and_vega(forward, strike, tau, rf, is_call, min_vol);
    let f_lo = p_lo - option_price;
    if f_lo.abs() <= 1e-12 {
        return min_vol;
    }
    if f_lo > 0.0 || !f_lo.is_finite() {
        return f64::NAN;
    }

    let (p_hi, _) = black76_price_and_vega(forward, strike, tau, rf, is_call, max_vol);
    let f_hi = p_hi - option_price;
    if f_hi.abs() <= 1e-12 {
        return max_vol;
    }
    if f_hi < 0.0 || !f_hi.is_finite() {
        return f64::NAN;
    }

    let mut lo = min_vol;
    let mut hi = max_vol;
    let mut sigma = 0.5 * (lo + hi);
    for _ in 0..64 {
        let (p, vega) = black76_price_and_vega(forward, strike, tau, rf, is_call, sigma);
        let f = p - option_price;
        if !f.is_finite() {
            return f64::NAN;
        }
        if f.abs() <= 1e-11 || (hi - lo) <= 1e-10 {
            return if sigma.is_finite() { sigma } else { f64::NAN };
        }
        if f < 0.0 {
            lo = sigma;
        } else {
            hi = sigma;
        }
        sigma = if vega.is_finite() && vega > 1e-14 {
            let cand = sigma - f / vega;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
    }
    let mid = 0.5 * (lo + hi);
    if mid.is_finite() { mid } else { f64::NAN }
}

/// Discounted Bachelier (normal) forward option price and vega.
/// Supports zero or negative `forward` and `strike`.
#[inline]
fn bachelier_price_and_vega(
    forward: f64,
    strike: f64,
    tau: f64,
    rf: f64,
    is_call: bool,
    sigma_n: f64,
) -> (f64, f64) {
    let sqrt_t = tau.sqrt();
    let s = if is_call { 1.0 } else { -1.0 };
    let std_dev = sigma_n * sqrt_t;
    let d = (forward - strike) / std_dev;
    let df = (-rf * tau).exp();
    let price = df * (s * (forward - strike) * norm_cdf(s * d) + std_dev * norm_pdf(d));
    let vega = df * sqrt_t * norm_pdf(d);
    (price, vega)
}

/// Invert discounted Bachelier (normal) forward option price for normal implied volatility $\sigma_N$.
/// Supports zero or negative forwards and strikes.
pub fn bachelier_iv_scalar(
    option_price: f64,
    forward: f64,
    strike: f64,
    tau: f64,
    rf: f64,
    is_call: bool,
) -> f64 {
    if !(option_price.is_finite()
        && forward.is_finite()
        && strike.is_finite()
        && tau.is_finite()
        && rf.is_finite())
    {
        return f64::NAN;
    }
    if tau <= 0.0 || option_price <= 0.0 {
        return f64::NAN;
    }
    let df = (-rf * tau).exp();
    if !df.is_finite() || df <= 0.0 {
        return f64::NAN;
    }
    let s = if is_call { 1.0 } else { -1.0 };
    let intrinsic = df * (s * (forward - strike)).max(0.0);
    if option_price <= intrinsic {
        return f64::NAN;
    }

    let sqrt_t = tau.sqrt();
    let scale = (forward.abs().max(strike.abs()).max(option_price / df)).max(1.0);
    let mut lo = 1e-12 * scale;
    let mut hi = (2.0 * PI).sqrt() * (option_price - intrinsic) / (df * sqrt_t);
    if !(hi.is_finite() && hi > lo) {
        hi = scale;
    }

    for _ in 0..40 {
        let (p_hi, _) = bachelier_price_and_vega(forward, strike, tau, rf, is_call, hi);
        if p_hi.is_finite() && p_hi >= option_price {
            break;
        }
        hi *= 2.0;
        if !hi.is_finite() {
            return f64::NAN;
        }
    }
    let (p_lo, _) = bachelier_price_and_vega(forward, strike, tau, rf, is_call, lo);
    let (p_hi, _) = bachelier_price_and_vega(forward, strike, tau, rf, is_call, hi);
    if !(p_lo.is_finite() && p_hi.is_finite() && p_lo <= option_price && p_hi >= option_price) {
        return f64::NAN;
    }

    let mut sigma = 0.5 * (lo + hi);
    for _ in 0..80 {
        let (p, vega) = bachelier_price_and_vega(forward, strike, tau, rf, is_call, sigma);
        let f = p - option_price;
        if !f.is_finite() {
            return f64::NAN;
        }
        if f.abs() <= 1e-11 * option_price.max(1.0) || (hi - lo) <= 1e-11 * sigma.max(1.0) {
            return if sigma.is_finite() { sigma } else { f64::NAN };
        }
        if f < 0.0 {
            lo = sigma;
        } else {
            hi = sigma;
        }
        sigma = if vega.is_finite() && vega > 1e-14 {
            let cand = sigma - f / vega;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
    }
    let mid = 0.5 * (lo + hi);
    if mid.is_finite() { mid } else { f64::NAN }
}

/// Merton (1974) / KMV structural credit Distance-to-Default (DD).
///
/// Solves simultaneously:
/// $$E = V \Phi(d_1) - D e^{-rT} \Phi(d_2), \qquad \sigma_E E = \sigma_V V \Phi(d_1)$$
/// for asset value $V > E$ and asset volatility $\sigma_V > 0$, returning:
/// $$\text{DD} = \frac{\ln(V / D) + (r - \tfrac{1}{2}\sigma_V^2) T}{\sigma_V \sqrt{T}}$$
pub fn merton_dd_scalar(equity: f64, debt: f64, equity_vol: f64, rf: f64, horizon: f64) -> f64 {
    if !(equity.is_finite()
        && debt.is_finite()
        && equity_vol.is_finite()
        && rf.is_finite()
        && horizon.is_finite())
    {
        return f64::NAN;
    }
    if equity <= 0.0 || debt <= 0.0 || equity_vol <= 1e-6 || horizon <= 0.0 {
        return f64::NAN;
    }
    let df = (-rf * horizon).exp();
    if !df.is_finite() || df <= 0.0 {
        return f64::NAN;
    }
    let sqrt_t = horizon.sqrt();
    let pv_debt = debt * df;

    let mut v = equity + pv_debt;
    let mut sv = (equity_vol * equity / v).clamp(1e-5, 5.0);

    let mut converged = false;
    for _ in 0..100 {
        let s_sqrt_t = sv * sqrt_t;
        let d1 = ((v / debt).ln() + (rf + 0.5 * sv * sv) * horizon) / s_sqrt_t;
        let d2 = d1 - s_sqrt_t;
        let nd1 = norm_cdf(d1);
        let nd2 = norm_cdf(d2);
        let pd1 = norm_pdf(d1);

        let f1 = v * nd1 - pv_debt * nd2 - equity;
        let f2 = sv * v * nd1 - equity_vol * equity;
        if !(f1.is_finite() && f2.is_finite()) {
            return f64::NAN;
        }
        let rel_err = (f1.abs() / equity.max(1.0)).max(f2.abs() / (equity_vol * equity).max(1e-12));
        if rel_err < 1e-11 {
            converged = true;
            break;
        }

        // Exact 2x2 Jacobian for (V, sigma_V)
        let j11 = nd1;
        let j12 = v * pd1 * sqrt_t;
        let dd1_dv = 1.0 / (v * s_sqrt_t);
        let dd1_ds = sqrt_t - d1 / sv;
        let j21 = sv * (nd1 + v * pd1 * dd1_dv);
        let j22 = v * (nd1 + sv * pd1 * dd1_ds);

        let det = j11 * j22 - j12 * j21;
        let (dv, dsv) = if det.is_finite() && det.abs() > 1e-18 {
            ((f1 * j22 - f2 * j12) / det, (j11 * f2 - j21 * f1) / det)
        } else {
            // Safeguarded fixed-point fallback
            let v_next = (equity + pv_debt * nd2) / nd1.max(1e-8);
            let sv_next = equity_vol * equity / (v_next * nd1).max(1e-12);
            (v - v_next, sv - sv_next)
        };

        // Backtracking line search to keep V > equity and sv > 0
        let mut step = 1.0_f64;
        let mut accepted = false;
        for _ in 0..20 {
            let v_try = v - step * dv;
            let sv_try = sv - step * dsv;
            if v_try.is_finite() && sv_try.is_finite() && v_try > equity && sv_try > 1e-8 {
                v = v_try;
                sv = sv_try;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            return f64::NAN;
        }
    }

    if !converged {
        // Final residual verification
        let s_sqrt_t = sv * sqrt_t;
        let d1 = ((v / debt).ln() + (rf + 0.5 * sv * sv) * horizon) / s_sqrt_t;
        let d2 = d1 - s_sqrt_t;
        let f1 = (v * norm_cdf(d1) - pv_debt * norm_cdf(d2) - equity).abs() / equity.max(1.0);
        let f2 =
            (sv * v * norm_cdf(d1) - equity_vol * equity).abs() / (equity_vol * equity).max(1e-12);
        if !(f1 < 1e-10 && f2 < 1e-10) {
            return f64::NAN;
        }
    }

    let dd = ((v / debt).ln() + (rf - 0.5 * sv * sv) * horizon) / (sv * sqrt_t);
    if dd.is_finite() { dd } else { f64::NAN }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bs_iv_roundtrip_itm_atm_otm() {
        for &(spot, strike, rf, tau, true_vol) in &[
            (100.0, 100.0, 0.025, 3.0, 0.25),
            (100.0, 110.0, 0.025, 3.0, 0.35),
            (120.0, 100.0, 0.03, 0.5, 0.18),
            (80.0, 110.0, 0.02, 5.0, 0.65),
            (100.0, 100.0, 0.0, 0.05, 0.04),
            (100.0, 100.0, 0.02, 2.0, 1.85),
        ] {
            let (px, _) = bs_call_price_and_vega(spot, strike, rf, tau, true_vol);
            let solved = bs_implied_vol_scalar(
                px,
                spot,
                strike,
                rf,
                tau,
                DEFAULT_BS_IV_MIN_VOL,
                DEFAULT_BS_IV_MAX_VOL,
            );
            assert!(
                (solved - true_vol).abs() < 1e-8,
                "spot={spot} strike={strike} tau={tau} true={true_vol} solved={solved}"
            );
        }
    }

    #[test]
    fn bs_iv_rejects_invalid_and_arbitrage_bounds() {
        assert!(bs_implied_vol_scalar(10.0, 0.0, 100.0, 0.02, 1.0, 0.05, 2.0).is_nan());
        assert!(bs_implied_vol_scalar(10.0, 100.0, 100.0, 0.02, 0.0, 0.05, 2.0).is_nan());
        // Below intrinsic
        assert!(bs_implied_vol_scalar(15.0, 120.0, 100.0, 0.0, 1.0, 0.05, 2.0).is_nan());
        // Above spot
        assert!(bs_implied_vol_scalar(100.0, 100.0, 100.0, 0.02, 1.0, 0.05, 2.0).is_nan());
        // Strictly outside explicit [0.10, 0.50]
        let (px_hi, _) = bs_call_price_and_vega(100.0, 100.0, 0.02, 1.0, 0.80);
        assert!(bs_implied_vol_scalar(px_hi, 100.0, 100.0, 0.02, 1.0, 0.10, 0.50).is_nan());
    }

    #[test]
    fn bs_option_iv_roundtrip_and_put_call_parity_with_dividend_yield() {
        for &(spot, strike, rf, q, tau, true_vol) in &[
            (100.0, 100.0, 0.03, 0.02, 1.0, 0.25),
            (100.0, 115.0, 0.025, 0.015, 0.5, 0.35),
            (120.0, 100.0, 0.04, 0.03, 2.0, 0.20),
            (85.0, 100.0, 0.02, 0.045, 3.0, 0.55),
            (2.85, 3.00, 0.02, 0.018, 0.25, 0.22),
            (4000.0, 3800.0, 0.025, 0.02, 0.75, 0.19),
            (100.0, 100.0, 0.01, 0.0, 0.05, 0.04),
            (100.0, 100.0, 0.02, 0.01, 1.5, 1.85),
        ] {
            let call_px = bs_call_scalar(spot, strike, tau, true_vol, rf, q);
            let put_px = bs_put_scalar(spot, strike, tau, true_vol, rf, q);
            let parity_diff =
                (call_px - put_px) - (spot * (-q * tau).exp() - strike * (-rf * tau).exp());
            assert!(parity_diff.abs() < 1e-11, "parity_diff={parity_diff}");

            let iv_call = bs_implied_vol_option_scalar(
                call_px,
                spot,
                strike,
                rf,
                q,
                tau,
                true,
                DEFAULT_BS_IV_MIN_VOL,
                DEFAULT_BS_IV_MAX_VOL,
            );
            let iv_put = bs_implied_vol_option_scalar(
                put_px,
                spot,
                strike,
                rf,
                q,
                tau,
                false,
                DEFAULT_BS_IV_MIN_VOL,
                DEFAULT_BS_IV_MAX_VOL,
            );
            assert!(
                (iv_call - true_vol).abs() < 1e-9,
                "call spot={spot} K={strike} q={q} true={true_vol} iv={iv_call}"
            );
            assert!(
                (iv_put - true_vol).abs() < 1e-9,
                "put spot={spot} K={strike} q={q} true={true_vol} iv={iv_put}"
            );
            assert!(
                (iv_call - iv_put).abs() < 1e-9,
                "put-call IV mismatch: iv_call={iv_call} iv_put={iv_put}"
            );
        }

        // Backward compatibility with q=0 bs_implied_vol_scalar
        let c_q0 = bs_call_scalar(105.0, 100.0, 1.2, 0.31, 0.025, 0.0);
        let iv_old = bs_implied_vol_scalar(
            c_q0,
            105.0,
            100.0,
            0.025,
            1.2,
            DEFAULT_BS_IV_MIN_VOL,
            DEFAULT_BS_IV_MAX_VOL,
        );
        let iv_new = bs_implied_vol_option_scalar(
            c_q0,
            105.0,
            100.0,
            0.025,
            0.0,
            1.2,
            true,
            DEFAULT_BS_IV_MIN_VOL,
            DEFAULT_BS_IV_MAX_VOL,
        );
        assert!((iv_old - iv_new).abs() < 1e-10);
    }

    #[test]
    fn bs_option_iv_enforces_call_and_put_arbitrage_bounds() {
        let (spot, strike, rf, q, tau) = (100.0_f64, 100.0_f64, 0.05_f64, 0.08_f64, 1.0_f64);
        let pv_spot = spot * (-q * tau).exp();
        let pv_strike = strike * (-rf * tau).exp();

        // Call upper bound is spot * e^{-q*tau} (< spot when q > 0)
        assert!(
            bs_implied_vol_option_scalar(pv_spot, spot, strike, rf, q, tau, true, 1e-4, 5.0)
                .is_nan()
        );
        assert!(
            bs_implied_vol_option_scalar(pv_spot + 0.5, spot, strike, rf, q, tau, true, 1e-4, 5.0)
                .is_nan()
        );
        // Call lower bound for ITM call with dividend yield
        let call_intrinsic = (120.0 * (-q * tau).exp() - pv_strike).max(0.0);
        assert!(
            bs_implied_vol_option_scalar(
                call_intrinsic,
                120.0,
                strike,
                rf,
                q,
                tau,
                true,
                1e-4,
                5.0
            )
            .is_nan()
        );
        assert!(
            bs_implied_vol_option_scalar(
                call_intrinsic - 0.1,
                120.0,
                strike,
                rf,
                q,
                tau,
                true,
                1e-4,
                5.0
            )
            .is_nan()
        );

        // Put upper bound is strike * e^{-rf*tau} (< strike when rf > 0)
        assert!(
            bs_implied_vol_option_scalar(pv_strike, spot, strike, rf, q, tau, false, 1e-4, 5.0)
                .is_nan()
        );
        assert!(
            bs_implied_vol_option_scalar(
                pv_strike + 0.5,
                spot,
                strike,
                rf,
                q,
                tau,
                false,
                1e-4,
                5.0
            )
            .is_nan()
        );
        // Put lower bound is (strike * e^{-rf*tau} - spot * e^{-q*tau}).max(0.0)
        let put_intrinsic = (pv_strike - pv_spot).max(0.0);
        assert!(put_intrinsic > 0.0);
        assert!(
            bs_implied_vol_option_scalar(put_intrinsic, spot, strike, rf, q, tau, false, 1e-4, 5.0)
                .is_nan()
        );
        assert!(
            bs_implied_vol_option_scalar(
                put_intrinsic - 0.1,
                spot,
                strike,
                rf,
                q,
                tau,
                false,
                1e-4,
                5.0
            )
            .is_nan()
        );

        // Invalid domain / non-finite / out-of-bracket
        assert!(
            bs_implied_vol_option_scalar(5.0, 0.0, strike, rf, q, tau, false, 1e-4, 5.0).is_nan()
        );
        assert!(
            bs_implied_vol_option_scalar(5.0, spot, strike, rf, f64::NAN, tau, true, 1e-4, 5.0)
                .is_nan()
        );
        let p_hi = bs_put_scalar(spot, strike, tau, 0.80, rf, q);
        assert!(
            bs_implied_vol_option_scalar(p_hi, spot, strike, rf, q, tau, false, 0.10, 0.50)
                .is_nan()
        );
    }

    #[test]
    fn bs_option_delta_signs_parity_and_finite_difference() {
        for &(spot, strike, tau, vol, rf, q) in &[
            (100.0, 100.0, 1.0, 0.25, 0.03, 0.02),
            (120.0, 100.0, 0.5, 0.20, 0.025, 0.0),
            (80.0, 100.0, 2.0, 0.40, 0.04, 0.035),
            (250.0, 100.0, 0.25, 0.15, 0.02, 0.01),
            (40.0, 100.0, 0.25, 0.15, 0.02, 0.01),
        ] {
            let dc = bs_option_delta_scalar(spot, strike, tau, vol, rf, q, true);
            let dp = bs_option_delta_scalar(spot, strike, tau, vol, rf, q, false);
            let dc_legacy = bs_delta_scalar(spot, strike, tau, vol, rf, q);
            let dp_alias = bs_put_delta_scalar(spot, strike, tau, vol, rf, q);

            assert!((dc - dc_legacy).abs() < 1e-15);
            assert!((dp - dp_alias).abs() < 1e-15);
            assert!(dc > 0.0 && dc < 1.0, "call delta out of (0,1): dc={dc}");
            assert!(dp > -1.0 && dp < 0.0, "put delta out of (-1,0): dp={dp}");

            let expected_parity = (-q * tau).exp();
            assert!(
                ((dc - dp) - expected_parity).abs() < 1e-12,
                "delta parity failed: dc={dc} dp={dp} exp(-qT)={expected_parity}"
            );

            // Central finite-difference check against bs_call_scalar / bs_put_scalar
            let h = spot * 1e-5;
            let fd_c = (bs_call_scalar(spot + h, strike, tau, vol, rf, q)
                - bs_call_scalar(spot - h, strike, tau, vol, rf, q))
                / (2.0 * h);
            let fd_p = (bs_put_scalar(spot + h, strike, tau, vol, rf, q)
                - bs_put_scalar(spot - h, strike, tau, vol, rf, q))
                / (2.0 * h);
            assert!((dc - fd_c).abs() < 1e-6, "dc={dc} fd_c={fd_c}");
            assert!((dp - fd_p).abs() < 1e-6, "dp={dp} fd_p={fd_p}");
        }

        // Invalid inputs -> NaN
        assert!(bs_option_delta_scalar(100.0, 100.0, 0.0, 0.2, 0.02, 0.01, false).is_nan());
        assert!(bs_option_delta_scalar(100.0, 100.0, 1.0, 0.0, 0.02, 0.01, true).is_nan());
        assert!(bs_option_delta_scalar(-1.0, 100.0, 1.0, 0.2, 0.02, 0.01, false).is_nan());
        assert!(bs_option_delta_scalar(100.0, 100.0, 1.0, 0.2, 0.02, f64::NAN, true).is_nan());
    }

    #[test]
    fn bond_ytm_zero_coupon_and_par_bond() {
        // Zero-coupon continuous
        let y_cont = bond_ytm_scalar(95.0, 3.0, 110.0, 0.0, true);
        let expected_cont = (110.0_f64 / 95.0).ln() / 3.0;
        assert!((y_cont - expected_cont).abs() < 1e-12);

        // Zero-coupon discrete annual (default)
        let y_ann = bond_ytm_scalar(95.0, 3.0, 110.0, 0.0, false);
        let expected_ann = (110.0_f64 / 95.0).powf(1.0 / 3.0) - 1.0;
        assert!((y_ann - expected_ann).abs() < 1e-12);

        // Exact par bond identity under standard annual compounding
        let par_y = bond_ytm_scalar(100.0, 3.0, 100.0, 5.0, false);
        assert!((par_y - 0.05).abs() < 1e-10, "par_y={par_y}");

        // Fractional-year dirty price identity (T=2.5, y=5%)
        let dirty_px = 100.0 * 1.05_f64.powf(0.5);
        let frac_y = bond_ytm_scalar(dirty_px, 2.5, 100.0, 5.0, false);
        assert!((frac_y - 0.05).abs() < 1e-10, "frac_y={frac_y}");

        // Distressed CB (negative price vs high redemption) & high premium CB (negative YTM)
        let neg_y = bond_ytm_scalar(140.0, 3.0, 110.0, 1.0, false);
        assert!(neg_y.is_finite() && neg_y < 0.0, "neg_y={neg_y}");

        // Invalid inputs -> NaN
        assert!(bond_ytm_scalar(0.0, 3.0, 110.0, 1.0, false).is_nan());
        assert!(bond_ytm_scalar(100.0, 0.0, 110.0, 1.0, false).is_nan());
        assert!(bond_ytm_scalar(100.0, 3.0, 110.0, -1.0, false).is_nan());
    }

    #[test]
    fn bond_ytm_inclusive_and_cashflow_irr_match_af070_oracles() {
        // AF-070 Case 1: 2y coupon-inclusive put price 103.0, cpn=1.35, P=96.0 -> 0.042872
        let y_incl = bond_ytm_scalar_with_inclusive(96.0, 2.0, 103.0, 1.35, false, true);
        let irr_incl = cashflow_irr_scalar(
            96.0,
            &[1.35, 103.0, f64::NAN],
            &[1.0, 2.0, f64::NAN],
            DEFAULT_CASHFLOW_IRR_LOW,
            DEFAULT_CASHFLOW_IRR_HIGH,
        );
        assert!(
            (y_incl - irr_incl).abs() < 1e-11,
            "y_incl={y_incl} irr_incl={irr_incl}"
        );
        assert!((y_incl - 0.042872).abs() < 1e-5, "y_incl={y_incl}");

        // AF-070 Case 2: 6y stepped CB [0.3, 0.5, 1.0, 1.5, 2.0, 110.0] at P=98 -> 0.027955
        let irr_step6 = cashflow_irr_scalar(
            98.0,
            &[0.3, 0.5, 1.0, 1.5, 2.0, 110.0],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            DEFAULT_CASHFLOW_IRR_LOW,
            DEFAULT_CASHFLOW_IRR_HIGH,
        );
        assert!((irr_step6 - 0.027955).abs() < 1e-5, "irr_step6={irr_step6}");

        // Invalid / non-monotonic / half-finite / unbracketed -> NaN
        assert!(cashflow_irr_scalar(0.0, &[105.0], &[1.0], -0.95, 5.0).is_nan());
        assert!(cashflow_irr_scalar(100.0, &[2.0, 102.0], &[2.0, 1.0], -0.95, 5.0).is_nan());
        assert!(cashflow_irr_scalar(100.0, &[100.0, 5.0], &[1.0, f64::NAN], -0.95, 5.0).is_nan());
        assert!(cashflow_irr_scalar(500.0, &[10.0], &[1.0], -0.95, 5.0).is_nan());
    }

    #[test]
    fn tf_binomial_bs_greeks_black76_bachelier_and_merton_match_af071_oracles() {
        let tf_px = tf_binomial_cb_scalar(TfBinomialCbParams {
            spot: 12.0,
            conv_price: 10.0,
            face: 100.0,
            redemp: 110.0,
            tau: 3.0,
            rf: 0.025,
            vol: 0.35,
            credit_spread: 0.02,
            n_steps: 50,
            call_trigger_cv: 130.0,
            call_start_time: 0.0,
            call_price: 103.0,
            put_start_time: 1.0,
            put_price: 103.0,
            coupon: 0.015,
            final_coupon_included: true,
        });
        assert!((tf_px - 125.998000).abs() < 1e-4, "tf_px={tf_px}");

        let bs_c = bs_call_scalar(12.0, 10.0, 3.0, 0.35, 0.025, 0.0);
        let bs_p = bs_put_scalar(12.0, 10.0, 3.0, 0.35, 0.025, 0.0);
        let delta = bs_delta_scalar(12.0, 10.0, 3.0, 0.35, 0.025, 0.0);
        let gamma = bs_gamma_scalar(12.0, 10.0, 3.0, 0.35, 0.025, 0.0);
        let vega = bs_vega_scalar(12.0, 10.0, 3.0, 0.35, 0.025, 0.0);
        let theta = bs_theta_scalar(12.0, 10.0, 3.0, 0.35, 0.025, 0.0);
        assert!((bs_c - 4.111977).abs() < 1e-5, "bs_c={bs_c}");
        assert!((delta - 0.766564).abs() < 1e-5, "delta={delta}");
        // Put-call parity
        assert!(((bs_c - bs_p) - (12.0 - 10.0 * (-0.025 * 3.0_f64).exp())).abs() < 1e-12);
        assert!(gamma > 0.0 && vega > 0.0 && theta < 0.0);
        assert!((bs_call_scalar(12.0, 10.0, 0.0, 0.35, 0.025, 0.0) - 2.0).abs() < 1e-12);
        assert!(bs_delta_scalar(12.0, 10.0, 0.0, 0.35, 0.025, 0.0).is_nan());

        let b76_iv = black76_iv_scalar(2.5, 12.0, 10.0, 1.0, 0.025, true, 1e-4, 5.0);
        assert!(b76_iv.is_finite() && b76_iv > 0.0, "b76_iv={b76_iv}");
        let (reprice_b76, _) = black76_price_and_vega(12.0, 10.0, 1.0, 0.025, true, b76_iv);
        assert!((reprice_b76 - 2.5).abs() < 1e-9);

        // Bachelier including negative forward/strike
        let bach_iv = bachelier_iv_scalar(2.5, 12.0, 10.0, 1.0, 0.025, true);
        let (reprice_bach, _) = bachelier_price_and_vega(12.0, 10.0, 1.0, 0.025, true, bach_iv);
        assert!((reprice_bach - 2.5).abs() < 1e-9);
        let bach_neg = bachelier_iv_scalar(1.5, -2.0, -3.0, 1.0, 0.01, true);
        assert!(bach_neg.is_finite() && bach_neg > 0.0);

        // Merton DD
        let dd = merton_dd_scalar(100.0, 60.0, 0.35, 0.025, 1.0);
        assert!(dd.is_finite() && dd > 3.0 && dd < 6.0, "dd={dd}");
        assert!(merton_dd_scalar(0.0, 60.0, 0.35, 0.025, 1.0).is_nan());
    }

    #[test]
    fn norm_inv_and_student_t_cdf_match_scipy_precision() {
        for &p in &[1e-6, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0 - 1e-6] {
            let z = norm_inv_scalar(p);
            assert!((norm_cdf(z) - p).abs() < 1e-13, "p={p} z={z}");
        }
        assert!(norm_inv_scalar(0.0).is_nan());
        assert!(norm_inv_scalar(1.0).is_nan());
        assert!(norm_inv_scalar(f64::NAN).is_nan());

        // Student-t exact checks: df=1 (Cauchy): 0.5 + atan(x)/pi
        for &x in &[-3.0, -1.0, 0.0, 1.0, 3.0] {
            let got = student_t_cdf_scalar(x, 1.0);
            let expected = 0.5 + x.atan() / PI;
            assert!(
                (got - expected).abs() < 1e-12,
                "x={x} got={got} expected={expected}"
            );
        }
        // df=2 exact closed form: 0.5 + x / (2 * sqrt(2 + x^2))
        for &x in &[-2.5, -0.5, 0.0, 1.5, 4.0] {
            let got = student_t_cdf_scalar(x, 2.0);
            let expected = 0.5 + x / (2.0 * (2.0 + x * x).sqrt());
            assert!(
                (got - expected).abs() < 1e-12,
                "x={x} got={got} expected={expected}"
            );
        }
        assert!((student_t_cdf_scalar(0.0, 5.0) - 0.5).abs() < 1e-14);
        assert!(student_t_cdf_scalar(1.0, 0.0).is_nan());
        assert!(student_t_cdf_scalar(f64::NAN, 5.0).is_nan());
    }
}
