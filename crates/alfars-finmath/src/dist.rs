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
///
/// Delegates to `so-special 0.6.0` `betainc`/`betaincc` (TOMS 708 + Temme uniform
/// asymptotics, full-precision across `df` up to `1e200`).
#[inline]
#[must_use]
pub fn student_t_cdf_scalar(x: f64, df: f64) -> f64 {
    if !(x.is_finite() && df.is_finite() && df > 0.0) {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.5;
    }
    let x2 = x * x;
    let denom = df + x2;
    let out = if x2 <= df {
        let u = x2 / denom;
        if x < 0.0 {
            0.5 * so_special::betaincc(0.5, 0.5 * df, u)
        } else if u <= 1.5 / (0.5 * df + 2.5) {
            0.5 + 0.5 * so_special::betainc(0.5, 0.5 * df, u)
        } else {
            1.0 - 0.5 * so_special::betaincc(0.5, 0.5 * df, u)
        }
    } else {
        let ib = so_special::betainc(0.5 * df, 0.5, df / denom);
        if x > 0.0 { 1.0 - 0.5 * ib } else { 0.5 * ib }
    };
    if out.is_finite() {
        out.clamp(0.0, 1.0)
    } else {
        f64::NAN
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn student_t_cdf_large_df_matches_scipy_oracle() {
        // Verified SciPy 1.17.0 `scipy.stats.t.cdf(t, df)` reference values from StatOxide#1.
        let cases = [
            (1.0e6, -1.0e-4, 4.999_601_057_819_999e-1),
            (1.0e8, -1.0e-4, 4.999_601_057_721_261e-1),
            (1.0e9, -1.0e-4, 4.999_601_057_720_363e-1),
            (1.0e8, 1.70, 9.554_345_356_865_907e-1),
            (1.0e8, 1.75, 9.599_408_416_027_384e-1),
            (1.0e9, -2.25, 1.222_447_276_328_188e-2),
        ];
        for (df, t, expected) in cases {
            let got = student_t_cdf_scalar(t, df);
            assert!(
                (got - expected).abs() <= 1e-12,
                "student_t_cdf_scalar({t}, {df:.0e}) = {got:.16e}, expected {expected:.16e}"
            );
        }
        // Extreme df = 1e12 stays finite and accurate near Phi(x).
        let got_1e12 = student_t_cdf_scalar(1.96, 1.0e12);
        assert!((got_1e12 - norm_cdf(1.96)).abs() <= 1e-11);
    }
}
