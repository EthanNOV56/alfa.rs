//! Fixed-income bond yield (YTM/YTP) and arbitrary cashflow-schedule IRR scalar solvers.

/// Default lower yield bound for [`cashflow_irr_scalar`].
pub const DEFAULT_CASHFLOW_IRR_LOW: f64 = -0.95;
/// Default upper yield bound for [`cashflow_irr_scalar`].
pub const DEFAULT_CASHFLOW_IRR_HIGH: f64 = 5.0;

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
        let t0 = remain_years - (m_f - 1.0);
        let n_coupons_f = if redemption_inclusive {
            (m_f - 1.0).max(0.0)
        } else {
            m_f
        };
        if n_coupons_f <= 0.0 {
            return (pv, dpv);
        }
        if n_coupons_f <= 256.0 {
            let mut j = 0_u32;
            while f64::from(j) < n_coupons_f {
                let tj = t0 + f64::from(j);
                let disc = (-r * tj).exp();
                let term = avg_coupon * disc;
                pv += term;
                dpv -= tj * term;
                j += 1;
            }
        } else {
            // Closed-form geometric series for extreme maturities (n_coupons > 256)
            if r.abs() < 1e-8 {
                let mf = n_coupons_f;
                let sum_t = mf * t0 + 0.5 * mf * (mf - 1.0);
                let sum_t2 =
                    mf * t0 * t0 + t0 * mf * (mf - 1.0) + (mf - 1.0) * mf * (2.0 * mf - 1.0) / 6.0;
                pv += avg_coupon * (mf - r * sum_t);
                dpv += avg_coupon * (-sum_t + r * sum_t2);
            } else {
                let e_t0 = (-r * t0).exp();
                let q = (-r).exp();
                let q_m = (-r * n_coupons_f).exp();
                let denom = 1.0 - q;
                let s = (1.0 - q_m) / denom;
                let ds_dr = (n_coupons_f * q_m * denom - (1.0 - q_m) * q) / (denom * denom);
                let coup_pv = avg_coupon * e_t0 * s;
                let coup_dpv = avg_coupon * e_t0 * (-t0 * s + ds_dr);
                pv += coup_pv;
                dpv += coup_dpv;
            }
        }
    }

    (pv, dpv)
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
#[must_use]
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

    let has_coupons = avg_coupon > 0.0 && (!redemption_inclusive || remain_years.ceil() > 1.0);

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

/// Solve annual effective IRR $y \in (\text{low}, \text{high})$ for an arbitrary
/// schedule of future cashflows $(CF_k, t_k)$:
/// $$\sum_{k=1}^{m} \frac{CF_k}{(1 + y)^{t_k}} = P_{\text{dirty}}$$
///
/// Unused trailing slots may be padded with `(NaN, NaN)`. Returns `f64::NAN` on:
/// - non-finite or non-positive `dirty_price`, invalid bounds (`low <= -1.0` or `high <= low`),
/// - mismatched lengths or half-finite `(cf_k, t_k)` slots,
/// - zero active cashflows, non-positive or non-strictly-increasing `t_k`,
/// - unbracketed root or residual `|PV(y) - P| / max(P, 1.0) >= 1e-9`.
#[must_use]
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
