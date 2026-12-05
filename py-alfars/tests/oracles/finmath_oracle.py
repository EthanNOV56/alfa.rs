"""Independent pure-Python / SciPy mathematical reference oracle for `alfars-finmath`.

Contract:
- Zero imports from `alfars` (pure stdlib + NumPy + SciPy).
- Explicitly labeled independent mathematical reference implementations derived
  from first-principles formulas and SciPy numerical solvers (`scipy.stats`,
  `scipy.optimize.brentq`, `scipy.optimize.root`).
- Acceptance tolerances match `docs/developer/reference/finmath-models.md`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy import optimize, stats

# Acceptance tolerances from docs/developer/reference/finmath-models.md
TOL_NORM_CDF = 1e-12
TOL_NORM_PDF = 1e-12
TOL_NORM_INV = 1e-13
TOL_STUDENT_T_CDF = 1e-11
TOL_BS_PRICE_GREEKS = 1e-12
TOL_IV = 1e-9
TOL_YIELD_IRR = 1e-9
TOL_TF_BINOMIAL_CB = 1e-6
TOL_MERTON_DD = 1e-8

DEFAULT_BS_IV_MIN_VOL = 1e-4
DEFAULT_BS_IV_MAX_VOL = 5.0
DEFAULT_CASHFLOW_IRR_LOW = -0.95
DEFAULT_CASHFLOW_IRR_HIGH = 5.0


# ---------------------------------------------------------------------------
# 1. Probability Distributions
# ---------------------------------------------------------------------------


def norm_cdf(x: float) -> float:
    """Standard normal CDF via `scipy.stats.norm.cdf`."""
    if math.isnan(x):
        return math.nan
    return float(stats.norm.cdf(x))


def norm_pdf(x: float) -> float:
    """Standard normal PDF via `scipy.stats.norm.pdf`."""
    if not math.isfinite(x):
        return math.nan
    return float(stats.norm.pdf(x))


def norm_inv(p: float) -> float:
    """Standard normal inverse CDF strictly on `0 < p < 1` via `scipy.stats.norm.ppf`."""
    if not (math.isfinite(p) and 0.0 < p < 1.0):
        return math.nan
    out = float(stats.norm.ppf(p))
    return out if math.isfinite(out) else math.nan


def student_t_cdf(x: float, df: float) -> float:
    """Student-t CDF via `scipy.stats.t.cdf`."""
    if not (math.isfinite(x) and math.isfinite(df) and df > 0.0):
        return math.nan
    out = float(stats.t.cdf(x, df))
    return out if math.isfinite(out) else math.nan


# ---------------------------------------------------------------------------
# 2. Option Pricing, Greeks & Implied Volatility
# ---------------------------------------------------------------------------


def _bs_d1_d2(spot: float, strike: float, tau: float, vol: float, rf: float, q: float) -> tuple[float, float]:
    v_sqrt_t = vol * math.sqrt(tau)
    d1 = (math.log(spot / strike) + (rf - q + 0.5 * vol * vol) * tau) / v_sqrt_t
    return d1, d1 - v_sqrt_t


def bs_call(spot: float, strike: float, tau: float, vol: float, rf: float, q: float = 0.0) -> float:
    """Black-Scholes-Merton European call price with continuous yield `q`."""
    if not all(math.isfinite(v) for v in (spot, strike, tau, vol, rf, q)):
        return math.nan
    if spot <= 0.0 or strike <= 0.0 or vol <= 0.0 or tau < 0.0:
        return math.nan
    if tau == 0.0:
        return max(spot - strike, 0.0)
    d1, d2 = _bs_d1_d2(spot, strike, tau, vol, rf, q)
    px = spot * math.exp(-q * tau) * norm_cdf(d1) - strike * math.exp(-rf * tau) * norm_cdf(d2)
    return max(px, 0.0) if math.isfinite(px) else math.nan


def bs_put(spot: float, strike: float, tau: float, vol: float, rf: float, q: float = 0.0) -> float:
    """Black-Scholes-Merton European put price with continuous yield `q`."""
    if not all(math.isfinite(v) for v in (spot, strike, tau, vol, rf, q)):
        return math.nan
    if spot <= 0.0 or strike <= 0.0 or vol <= 0.0 or tau < 0.0:
        return math.nan
    if tau == 0.0:
        return max(strike - spot, 0.0)
    d1, d2 = _bs_d1_d2(spot, strike, tau, vol, rf, q)
    px = strike * math.exp(-rf * tau) * norm_cdf(-d2) - spot * math.exp(-q * tau) * norm_cdf(-d1)
    return max(px, 0.0) if math.isfinite(px) else math.nan


def bs_greeks(
    spot: float,
    strike: float,
    tau: float,
    vol: float,
    rf: float,
    q: float = 0.0,
    *,
    is_call: bool = True,
) -> dict[str, float]:
    """Analytical Black-Scholes-Merton Greeks (`delta`, `gamma`, `vega`, `theta`).

    `theta` follows the call-theta convention (`-dC/dT` per year) matching `bs_theta_scalar`.
    """
    if not all(math.isfinite(v) for v in (spot, strike, tau, vol, rf, q)):
        return {"delta": math.nan, "gamma": math.nan, "vega": math.nan, "theta": math.nan}
    if spot <= 0.0 or strike <= 0.0 or vol <= 0.0 or tau <= 0.0:
        return {"delta": math.nan, "gamma": math.nan, "vega": math.nan, "theta": math.nan}
    sqrt_t = math.sqrt(tau)
    v_sqrt_t = vol * sqrt_t
    d1, d2 = _bs_d1_d2(spot, strike, tau, vol, rf, q)
    df_q = math.exp(-q * tau)
    df_r = math.exp(-rf * tau)
    delta = df_q * norm_cdf(d1) if is_call else -df_q * norm_cdf(-d1)
    gamma = df_q * norm_pdf(d1) / (spot * v_sqrt_t)
    vega = spot * df_q * norm_pdf(d1) * sqrt_t
    theta = (
        -spot * df_q * norm_pdf(d1) * vol / (2.0 * sqrt_t)
        - rf * strike * df_r * norm_cdf(d2)
        + q * spot * df_q * norm_cdf(d1)
    )
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


def bs_iv(
    option_price: float,
    spot: float,
    strike: float,
    rf: float,
    tau: float,
    q: float = 0.0,
    *,
    is_call: bool = True,
    min_vol: float = DEFAULT_BS_IV_MIN_VOL,
    max_vol: float = DEFAULT_BS_IV_MAX_VOL,
) -> float:
    """Black-Scholes-Merton implied volatility solved independently via `scipy.optimize.brentq`."""
    if not all(math.isfinite(v) for v in (option_price, spot, strike, rf, q, tau, min_vol, max_vol)):
        return math.nan
    if spot <= 0.0 or strike <= 0.0 or tau <= 0.0 or option_price <= 0.0 or min_vol <= 0.0 or max_vol <= min_vol:
        return math.nan
    pv_spot = spot * math.exp(-q * tau)
    pv_strike = strike * math.exp(-rf * tau)
    intrinsic = max(pv_spot - pv_strike, 0.0) if is_call else max(pv_strike - pv_spot, 0.0)
    upper = pv_spot if is_call else pv_strike
    if option_price <= intrinsic or option_price >= upper:
        return math.nan

    pricer = bs_call if is_call else bs_put
    f_lo = pricer(spot, strike, tau, min_vol, rf, q) - option_price
    f_hi = pricer(spot, strike, tau, max_vol, rf, q) - option_price
    if not (math.isfinite(f_lo) and math.isfinite(f_hi)) or f_lo > 0.0 or f_hi < 0.0:
        return math.nan
    return float(
        optimize.brentq(
            lambda sig: pricer(spot, strike, tau, sig, rf, q) - option_price,
            min_vol,
            max_vol,
            xtol=1e-13,
            rtol=1e-13,
        )
    )


def black76_price(
    forward: float,
    strike: float,
    tau: float,
    vol: float,
    rf: float,
    *,
    is_call: bool = True,
) -> float:
    """Discounted Black (1976) lognormal forward option price."""
    v_sqrt_t = vol * math.sqrt(tau)
    d1 = (math.log(forward / strike) + 0.5 * vol * vol * tau) / v_sqrt_t
    d2 = d1 - v_sqrt_t
    df = math.exp(-rf * tau)
    if is_call:
        return df * (forward * norm_cdf(d1) - strike * norm_cdf(d2))
    return df * (strike * norm_cdf(-d2) - forward * norm_cdf(-d1))


def black76_iv(
    option_price: float,
    forward: float,
    strike: float,
    tau: float,
    rf: float,
    *,
    is_call: bool = True,
    min_vol: float = DEFAULT_BS_IV_MIN_VOL,
    max_vol: float = DEFAULT_BS_IV_MAX_VOL,
) -> float:
    """Black-76 implied volatility solved independently via `scipy.optimize.brentq`."""
    if not all(math.isfinite(v) for v in (option_price, forward, strike, tau, rf, min_vol, max_vol)):
        return math.nan
    if forward <= 0.0 or strike <= 0.0 or tau <= 0.0 or option_price <= 0.0 or min_vol <= 0.0 or max_vol <= min_vol:
        return math.nan
    df = math.exp(-rf * tau)
    intrinsic = df * (max(forward - strike, 0.0) if is_call else max(strike - forward, 0.0))
    upper = df * (forward if is_call else strike)
    if option_price <= intrinsic or option_price >= upper:
        return math.nan

    f_lo = black76_price(forward, strike, tau, min_vol, rf, is_call=is_call) - option_price
    f_hi = black76_price(forward, strike, tau, max_vol, rf, is_call=is_call) - option_price
    if not (math.isfinite(f_lo) and math.isfinite(f_hi)) or f_lo > 0.0 or f_hi < 0.0:
        return math.nan
    return float(
        optimize.brentq(
            lambda sig: black76_price(forward, strike, tau, sig, rf, is_call=is_call) - option_price,
            min_vol,
            max_vol,
            xtol=1e-13,
            rtol=1e-13,
        )
    )


def bachelier_price(
    forward: float,
    strike: float,
    tau: float,
    sigma_n: float,
    rf: float,
    *,
    is_call: bool = True,
) -> float:
    """Discounted Bachelier (normal) forward option price (supports F, K <= 0)."""
    sign = 1.0 if is_call else -1.0
    std_dev = sigma_n * math.sqrt(tau)
    d = (forward - strike) / std_dev
    df = math.exp(-rf * tau)
    return df * (sign * (forward - strike) * norm_cdf(sign * d) + std_dev * norm_pdf(d))


def bachelier_iv(
    option_price: float,
    forward: float,
    strike: float,
    tau: float,
    rf: float,
    *,
    is_call: bool = True,
) -> float:
    """Bachelier normal implied volatility solved independently via `scipy.optimize.brentq`."""
    if not all(math.isfinite(v) for v in (option_price, forward, strike, tau, rf)):
        return math.nan
    if tau <= 0.0 or option_price <= 0.0:
        return math.nan
    df = math.exp(-rf * tau)
    sign = 1.0 if is_call else -1.0
    intrinsic = df * max(sign * (forward - strike), 0.0)
    if option_price <= intrinsic:
        return math.nan

    scale = max(abs(forward), abs(strike), option_price / df, 1.0)
    lo = 1e-12 * scale
    hi = max(math.sqrt(2.0 * math.pi) * (option_price - intrinsic) / (df * math.sqrt(tau)), scale)
    for _ in range(50):
        if bachelier_price(forward, strike, tau, hi, rf, is_call=is_call) >= option_price:
            break
        hi *= 2.0
    else:
        return math.nan
    return float(
        optimize.brentq(
            lambda sig: bachelier_price(forward, strike, tau, sig, rf, is_call=is_call) - option_price,
            lo,
            hi,
            xtol=1e-13,
            rtol=1e-13,
        )
    )


# ---------------------------------------------------------------------------
# 3. Fixed Income & Cashflows
# ---------------------------------------------------------------------------


def bond_ytm(
    price: float,
    remain_years: float,
    redemption: float,
    avg_coupon: float,
    *,
    continuous: bool = False,
    redemption_inclusive: bool = False,
) -> float:
    """Annualized bond YTM / YTP solved independently via `scipy.optimize.brentq`."""
    if not all(math.isfinite(v) for v in (price, remain_years, redemption, avg_coupon)):
        return math.nan
    if price <= 0.0 or remain_years <= 0.0 or redemption <= 0.0 or avg_coupon < 0.0:
        return math.nan

    m = math.ceil(remain_years)
    n_coupons = max(m - 1, 0) if redemption_inclusive else m
    if avg_coupon == 0.0 or n_coupons == 0:
        r = math.log(redemption / price) / remain_years
        return r if continuous else math.expm1(r)

    t0 = remain_years - (m - 1)
    coupon_times = [t0 + j for j in range(n_coupons)]

    def pv_minus_price(r: float) -> float:
        pv = redemption * math.exp(-r * remain_years)
        pv += sum(avg_coupon * math.exp(-r * tj) for tj in coupon_times)
        return pv - price

    lo = max(-5.0, -500.0 / remain_years)
    hi = 10.0
    for _ in range(10):
        if pv_minus_price(lo) >= 0.0:
            break
        lo *= 2.0
    for _ in range(10):
        if pv_minus_price(hi) <= 0.0:
            break
        hi *= 2.0
    if pv_minus_price(lo) < 0.0 or pv_minus_price(hi) > 0.0:
        return math.nan
    r = float(optimize.brentq(pv_minus_price, lo, hi, xtol=1e-13, rtol=1e-13))
    return r if continuous else math.expm1(r)


def cashflow_irr(
    dirty_price: float,
    cashflows: Sequence[float],
    times_years: Sequence[float],
    *,
    low: float = DEFAULT_CASHFLOW_IRR_LOW,
    high: float = DEFAULT_CASHFLOW_IRR_HIGH,
) -> float:
    """Annual effective IRR for an arbitrary cashflow schedule via `scipy.optimize.brentq`."""
    if not (math.isfinite(dirty_price) and dirty_price > 0.0 and math.isfinite(low) and math.isfinite(high)):
        return math.nan
    if low <= -1.0 or high <= low or len(cashflows) != len(times_years) or not cashflows:
        return math.nan

    active: list[tuple[float, float]] = []
    prev_t = 0.0
    for cf, t in zip(cashflows, times_years, strict=True):
        cf_ok, t_ok = math.isfinite(cf), math.isfinite(t)
        if not cf_ok and not t_ok:
            continue
        if cf_ok != t_ok or t <= 0.0 or (active and t <= prev_t):
            return math.nan
        prev_t = t
        active.append((cf, t))
    if not active:
        return math.nan

    def pv(y: float) -> float:
        return sum(cf * ((1.0 + y) ** (-t)) for cf, t in active)

    if pv(low) < dirty_price or pv(high) > dirty_price:
        return math.nan
    y = float(optimize.brentq(lambda r: pv(r) - dirty_price, low, high, xtol=1e-13, rtol=1e-13))
    if abs(pv(y) - dirty_price) / max(dirty_price, 1.0) >= 1e-9:
        return math.nan
    return y


# ---------------------------------------------------------------------------
# 4. Convertible Bond (Tsiveriotis-Fernandes Split-Discounting Tree)
# ---------------------------------------------------------------------------


def tf_binomial_cb(
    spot: float,
    conv_price: float,
    face: float,
    redemp: float,
    tau: float,
    rf: float,
    vol: float,
    credit_spread: float,
    *,
    n_steps: int = 50,
    call_trigger_cv: float = 0.0,
    call_start_time: float = 0.0,
    call_price: float = math.nan,
    put_start_time: float = 0.0,
    put_price: float = math.nan,
    coupon: float = 0.0,
    final_coupon_included: bool = False,
) -> float:
    """Pure-Python reference Tsiveriotis-Fernandes (1998) CRR convertible bond tree."""
    core = (spot, conv_price, face, redemp, tau, rf, vol, credit_spread, coupon)
    if not all(math.isfinite(v) for v in core):
        return math.nan
    if (
        spot <= 0.0
        or conv_price <= 0.0
        or face <= 0.0
        or redemp <= 0.0
        or tau < 0.0
        or vol <= 0.0
        or credit_spread < 0.0
        or coupon < 0.0
        or n_steps < 1
        or n_steps > 2000
    ):
        return math.nan

    conv_ratio = face / conv_price
    if tau == 0.0:
        return max(conv_ratio * spot, redemp)

    dt = tau / n_steps
    vol_sqrt_dt = vol * math.sqrt(dt)
    u = math.exp(vol_sqrt_dt)
    d = math.exp(-vol_sqrt_dt)
    prob = (math.exp(rf * dt) - d) / (u - d)
    if not (0.0 < prob < 1.0):
        return math.nan

    df_rf = math.exp(-rf * dt)
    df_cs = math.exp(-(rf + credit_spread) * dt)
    has_call = math.isfinite(call_price) and call_price > 0.0
    call_trig = call_trigger_cv if math.isfinite(call_trigger_cv) else 0.0
    call_start = call_start_time if math.isfinite(call_start_time) else 0.0
    has_put = math.isfinite(put_price) and put_price > 0.0
    put_start = put_start_time if math.isfinite(put_start_time) else 0.0

    base_cv = conv_ratio * spot
    eq = np.zeros(n_steps + 1, dtype=np.float64)
    bd = np.zeros(n_steps + 1, dtype=np.float64)

    for j in range(n_steps + 1):
        expo = max(-700.0, min(700.0, (2 * j - n_steps) * vol_sqrt_dt))
        cv = base_cv * math.exp(expo)
        if cv >= redemp:
            eq[j] = cv
            bd[j] = 0.0
        else:
            eq[j] = 0.0
            bd[j] = redemp

    for i in range(n_steps - 1, -1, -1):
        t_i = i * dt
        step_cpn = 0.0 if (final_coupon_included and t_i > tau - 1.0) else face * coupon * dt * df_cs
        for j in range(i + 1):
            e = df_rf * (prob * eq[j + 1] + (1.0 - prob) * eq[j])
            b = df_cs * (prob * bd[j + 1] + (1.0 - prob) * bd[j]) + step_cpn
            expo = max(-700.0, min(700.0, (2 * j - i) * vol_sqrt_dt))
            cv = base_cv * math.exp(expo)

            if has_call and t_i >= call_start and cv >= call_trig and (e + b) > call_price:
                if cv >= call_price:
                    e, b = cv, 0.0
                else:
                    e, b = 0.0, call_price
            if has_put and t_i >= put_start and (e + b) < put_price and put_price >= cv:
                e, b = 0.0, put_price
            if cv > (e + b):
                e, b = cv, 0.0
            eq[j] = e
            bd[j] = b

    return float(eq[0] + bd[0])


# ---------------------------------------------------------------------------
# 5. Structural Credit (Merton / KMV Distance-to-Default)
# ---------------------------------------------------------------------------


def merton_dd(
    equity: float,
    debt: float,
    equity_vol: float,
    rf: float,
    horizon: float = 1.0,
) -> float:
    """Merton (1974) / KMV Distance-to-Default solved independently via `scipy.optimize.root`."""
    if not all(math.isfinite(v) for v in (equity, debt, equity_vol, rf, horizon)):
        return math.nan
    if equity <= 0.0 or debt <= 0.0 or equity_vol <= 1e-6 or horizon <= 0.0:
        return math.nan

    df = math.exp(-rf * horizon)
    pv_debt = debt * df
    sqrt_t = math.sqrt(horizon)

    def residuals(vars_xy: np.ndarray) -> np.ndarray:
        log_v, log_sv = float(vars_xy[0]), float(vars_xy[1])
        v = math.exp(log_v)
        sv = math.exp(log_sv)
        s_sqrt_t = sv * sqrt_t
        d1 = (math.log(v / debt) + (rf + 0.5 * sv * sv) * horizon) / s_sqrt_t
        d2 = d1 - s_sqrt_t
        f1 = (v * norm_cdf(d1) - pv_debt * norm_cdf(d2) - equity) / max(equity, 1.0)
        f2 = (sv * v * norm_cdf(d1) - equity_vol * equity) / max(equity_vol * equity, 1e-12)
        return np.array([f1, f2], dtype=np.float64)

    v0 = equity + pv_debt
    sv0 = max(1e-5, min(5.0, equity_vol * equity / v0))
    sol = optimize.root(residuals, np.array([math.log(v0), math.log(sv0)]), method="hybr", tol=1e-13)
    if not sol.success or float(np.max(np.abs(residuals(sol.x)))) > 1e-10:
        return math.nan

    v_star = math.exp(float(sol.x[0]))
    sv_star = math.exp(float(sol.x[1]))
    dd = (math.log(v_star / debt) + (rf - 0.5 * sv_star * sv_star) * horizon) / (sv_star * sqrt_t)
    return dd if math.isfinite(dd) else math.nan
