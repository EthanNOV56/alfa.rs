//! Standard probability distribution functions and inverses.

/// Standard normal CDF $\Phi(x)$ via `so_special::norm_cdf`.
#[inline]
#[must_use]
pub fn norm_cdf(x: f64) -> f64 {
    so_special::norm_cdf(x)
}

/// Standard normal PDF $\phi(x)$.
#[inline]
#[must_use]
pub fn norm_pdf(x: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7; // 1 / sqrt(2 * pi)
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Standard normal inverse CDF $\Phi^{-1}(p)$ via `so_special::norm_ppf`.
/// Returns `f64::NAN` for non-finite `p`, `p <= 0.0`, or `p >= 1.0`.
#[inline]
#[must_use]
pub fn norm_inv_scalar(p: f64) -> f64 {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return f64::NAN;
    }
    let x = so_special::norm_ppf(p);
    if x.is_finite() { x } else { f64::NAN }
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
    let ib = if x2 <= df {
        so_special::betaincc(0.5, 0.5 * df, x2 / denom)
    } else {
        so_special::betainc(0.5 * df, 0.5, df / denom)
    };
    if !ib.is_finite() {
        return f64::NAN;
    }
    let out = if x > 0.0 { 1.0 - 0.5 * ib } else { 0.5 * ib };
    out.clamp(0.0, 1.0)
}
