//! Structural credit-risk scalar solvers (Merton / KMV Distance-to-Default).

use crate::dist::{norm_cdf, norm_pdf};

/// Merton (1974) / KMV structural credit Distance-to-Default (DD).
///
/// Solves simultaneously:
/// $$E = V \Phi(d_1) - D e^{-rT} \Phi(d_2), \qquad \sigma_E E = \sigma_V V \Phi(d_1)$$
/// for asset value $V > E$ and asset volatility $\sigma_V > 0$, returning:
/// $$\text{DD} = \frac{\ln(V / D) + (r - \tfrac{1}{2}\sigma_V^2) T}{\sigma_V \sqrt{T}}$$
#[must_use]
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
