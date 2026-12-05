//! Standard probability distribution functions and inverses.

use std::f64::consts::FRAC_1_SQRT_2;

/// Standard normal CDF $\Phi(x)$ via `libm::erfc`.
#[inline]
#[must_use]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * FRAC_1_SQRT_2)
}

/// Standard normal PDF $\phi(x)$.
#[inline]
#[must_use]
pub fn norm_pdf(x: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7; // 1 / sqrt(2 * pi)
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Standard normal inverse CDF $\Phi^{-1}(p)$ using Acklam's rational approximation
/// refined with one Halley step to near machine precision (`< 1e-14`).
/// Returns `f64::NAN` for non-finite `p`, `p <= 0.0`, or `p >= 1.0`.
#[inline]
#[must_use]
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

    // Single Halley refinement using tail-accurate residual Phi(x) - p:
    // - For p <= 0.5: Phi(x) - p = norm_cdf(x) - p
    // - For p >  0.5: Phi(x) - p = (1 - p) - norm_cdf(-x)
    // Using the upper-tail complement avoids catastrophic cancellation near 1.0 when dividing by phi(x).
    let err = if p <= 0.5 {
        norm_cdf(x) - p
    } else {
        (1.0 - p) - norm_cdf(-x)
    };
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

/// Lentz continued-fraction evaluation of incomplete beta $I_x(a, b)$ for
/// $x \le (a + 1)/(a + b + 2)$.
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: u32 = 200;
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
        let mf = f64::from(m);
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
#[must_use]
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
