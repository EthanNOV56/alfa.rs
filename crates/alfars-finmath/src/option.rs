//! Option pricing, Greeks, and implied-volatility scalar solvers (Black-Scholes-Merton,
//! Black-76 lognormal forward, and Bachelier normal models).

use std::f64::consts::PI;

use crate::dist::{norm_cdf, norm_pdf};

/// Default minimum implied volatility bound for [`bs_implied_vol_scalar`].
pub const DEFAULT_BS_IV_MIN_VOL: f64 = 1e-4;
/// Default maximum implied volatility bound for [`bs_implied_vol_scalar`].
pub const DEFAULT_BS_IV_MAX_VOL: f64 = 5.0;

/// Input parameters for [`bs_implied_vol_option_scalar`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BsOptionIvParams {
    pub option_price: f64,
    pub spot: f64,
    pub strike: f64,
    pub rf: f64,
    pub q: f64,
    pub tau: f64,
    pub is_call: bool,
    pub min_vol: f64,
    pub max_vol: f64,
}

/// Input parameters for [`black76_iv_scalar`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Black76IvParams {
    pub option_price: f64,
    pub forward: f64,
    pub strike: f64,
    pub tau: f64,
    pub rf: f64,
    pub is_call: bool,
    pub min_vol: f64,
    pub max_vol: f64,
}

/// Black-Scholes European call price and vega for positive `(spot, strike, tau, sigma)`.
#[inline]
#[must_use]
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

/// Invert the Black-Scholes European call pricing equation for implied volatility $\sigma$.
///
/// Uses safeguarded Newton-Raphson bracketed over `[min_vol, max_vol]` with
/// automatic bisection fallback whenever a Newton step exits the bracket or vega
/// vanishes. Returns `f64::NAN` for non-finite inputs, non-positive
/// `spot`/`strike`/`tau`/`min_vol`, `max_vol <= min_vol`, arbitrage-violating
/// prices, or prices strictly outside `[BS(min_vol), BS(max_vol)]`.
#[inline]
#[must_use]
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
#[must_use]
pub fn bs_implied_vol_option_scalar(p: BsOptionIvParams) -> f64 {
    let BsOptionIvParams {
        option_price,
        spot,
        strike,
        rf,
        q,
        tau,
        is_call,
        min_vol,
        max_vol,
    } = p;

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
        let (px, vega) = bs_option_price_and_vega(spot, strike, rf, q, tau, is_call, sigma);
        let f = px - option_price;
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

/// Analytical Black-Scholes European call price with continuous dividend yield `q`.
/// At exact expiry `tau == 0.0` (with valid positive `spot, strike, vol` and finite `rf, q`),
/// returns `max(spot - strike, 0.0)`.
#[inline]
#[must_use]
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
#[must_use]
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
#[must_use]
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
#[must_use]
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

/// Analytical Black-Scholes European call/put Gamma $\partial^2 C / \partial S^2$.
#[inline]
#[must_use]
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
#[must_use]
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
#[must_use]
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

/// Discounted Black (1976) forward option price and vega.
#[inline]
pub(crate) fn black76_price_and_vega(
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
#[must_use]
pub fn black76_iv_scalar(p: Black76IvParams) -> f64 {
    let Black76IvParams {
        option_price,
        forward,
        strike,
        tau,
        rf,
        is_call,
        min_vol,
        max_vol,
    } = p;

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
        let (px, vega) = black76_price_and_vega(forward, strike, tau, rf, is_call, sigma);
        let f = px - option_price;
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
pub(crate) fn bachelier_price_and_vega(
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
#[must_use]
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
