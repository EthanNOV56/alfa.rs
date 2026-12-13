//! Certified 106-bit Double-Double (`f64 + f64`) arithmetic and single-window
//! exact `BigInt` fallback helpers (ADR-010).
//!
//! Correctness invariant: every fast-path output is mathematically certified
//! to round to the exact same IEEE-754 round-to-nearest-even `f64` bit pattern
//! as the exact `BigInt`/`ExactDyadicMoments` reference. Whenever a cell
//! approaches a half-ULP tie, experiences >40-bit cancellation, reaches
//! zero/subnormal, or nears overflow, that single window falls back to
//! `numerics::exact`.

use num_bigint::{BigInt, BigUint};
use num_traits::{Signed, Zero};

use super::exact::{
    ExactDyadicBivariateMoments, ExactDyadicMoments, finite_binary_integer,
    rounded_f64_from_big_ratio, rounded_f64_from_big_sqrt_ratio,
};

/// 106-bit Double-Double accumulator `(hi, lo)` with `hi + lo` exact to ~2^-104.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Dd {
    pub(crate) hi: f64,
    pub(crate) lo: f64,
}

pub(crate) const DD_UNIT: f64 = 1e-29; // Conservative upper bound >> 2^-104 (~5e-32)
pub(crate) const SAFE_MIN: f64 = 1e-140;
pub(crate) const SAFE_MAX: f64 = 1e140;

#[inline(always)]
pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

#[inline(always)]
pub(crate) fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let e = b - (s - a);
    (s, e)
}

#[cfg(not(target_feature = "fma"))]
#[inline(always)]
fn veltkamp_split(a: f64) -> (f64, f64) {
    // Veltkamp/Dekker exact 26-bit split (C = 2^27 + 1) for IEEE-754 binary64.
    const SPLITTER: f64 = 134_217_729.0;
    let c = SPLITTER * a;
    let abig = c - a;
    let ahi = c - abig;
    let alo = a - ahi;
    (ahi, alo)
}

#[inline(always)]
pub(crate) fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    #[cfg(target_feature = "fma")]
    {
        let e = a.mul_add(b, -p);
        (p, e)
    }
    #[cfg(not(target_feature = "fma"))]
    {
        // Dekker's exact error-free product (Shewchuk 1997 Theorem 18): exact for all
        // |a|, |b| <= 2^995 (~6.7e299) without subnormal underflow; avoids 40-60 cycle
        // software-emulated `libm::fma` calls on baseline x86_64 builds. Overflow/underflow
        // produces NaN/subnormal caught fail-closed by `certify_f64` -> BigInt fallback.
        let (ahi, alo) = veltkamp_split(a);
        let (bhi, blo) = veltkamp_split(b);
        let err1 = p - (ahi * bhi);
        let err2 = err1 - (alo * bhi);
        let err3 = err2 - (ahi * blo);
        let e = (alo * blo) - err3;
        (p, e)
    }
}

#[inline(always)]
pub(crate) fn two_sqr(a: f64) -> (f64, f64) {
    let p = a * a;
    #[cfg(target_feature = "fma")]
    {
        let e = a.mul_add(a, -p);
        (p, e)
    }
    #[cfg(not(target_feature = "fma"))]
    {
        let (ahi, alo) = veltkamp_split(a);
        let err1 = p - (ahi * ahi);
        let err2 = err1 - (2.0 * ahi * alo);
        let e = (alo * alo) - err2;
        (p, e)
    }
}

#[inline(always)]
pub(crate) fn dd_from_i128(v: i128) -> Dd {
    let hi = v as f64;
    let lo = (v - hi as i128) as f64;
    Dd { hi, lo }
}

#[inline(always)]
pub(crate) fn dd_from_u128(v: u128) -> Dd {
    let hi = v as f64;
    let lo = (v as i128 - hi as i128) as f64;
    Dd { hi, lo }
}

impl Dd {
    #[inline(always)]
    pub(crate) const fn zero() -> Self {
        Self { hi: 0.0, lo: 0.0 }
    }

    #[inline(always)]
    pub(crate) const fn from_f64(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    #[inline(always)]
    pub(crate) fn add_f64(self, b: f64) -> Self {
        let (s, e) = two_sum(self.hi, b);
        let (hi, lo) = quick_two_sum(s, self.lo + e);
        Self { hi, lo }
    }

    #[inline(always)]
    pub(crate) fn add(self, other: Self) -> Self {
        let (s1, s2) = two_sum(self.hi, other.hi);
        let (t1, t2) = two_sum(self.lo, other.lo);
        let (hi, lo) = quick_two_sum(s1, s2 + t1);
        let (hi, lo) = quick_two_sum(hi, lo + t2);
        Self { hi, lo }
    }

    #[inline(always)]
    pub(crate) fn sub(self, other: Self) -> Self {
        self.add(Self {
            hi: -other.hi,
            lo: -other.lo,
        })
    }

    #[inline(always)]
    pub(crate) fn mul_f64(self, b: f64) -> Self {
        let (p, e) = two_prod(self.hi, b);
        let (hi, lo) = quick_two_sum(p, self.lo * b + e);
        Self { hi, lo }
    }

    #[inline(always)]
    pub(crate) fn mul(self, other: Self) -> Self {
        let (p, e) = two_prod(self.hi, other.hi);
        let c = self.hi * other.lo + (self.lo * other.hi + e);
        let (hi, lo) = quick_two_sum(p, c);
        Self { hi, lo }
    }

    #[inline(always)]
    pub(crate) fn div_f64(self, b: f64) -> Self {
        let q1 = self.hi / b;
        let (p_hi, p_lo) = two_prod(q1, b);
        let rem = (self.hi - p_hi) + (self.lo - p_lo);
        let q2 = rem / b;
        let (hi, lo) = quick_two_sum(q1, q2);
        Self { hi, lo }
    }

    #[inline(always)]
    pub(crate) fn div(self, other: Self) -> Self {
        let q1 = self.hi / other.hi;
        let r = self.sub(other.mul_f64(q1));
        let q2 = r.hi / other.hi;
        let r2 = r.sub(other.mul_f64(q2));
        let q3 = r2.hi / other.hi;
        let (hi, lo) = quick_two_sum(q1, q2);
        let (hi, lo) = quick_two_sum(hi, lo + q3);
        Self { hi, lo }
    }

    #[inline(always)]
    pub(crate) fn sqrt(self) -> Self {
        let s = self.hi.sqrt();
        let (s2_hi, s2_lo) = two_sqr(s);
        let rem = (self.hi - s2_hi) + (self.lo - s2_lo);
        let s_lo = rem / (2.0 * s);
        let (hi, lo) = two_sum(s, s_lo);
        Self { hi, lo }
    }
}

/// Certify that every real number in `[dd.hi + dd.lo - err, dd.hi + dd.lo + err]`
/// rounds to the exact same round-to-nearest-even `f64` value.
#[inline(always)]
pub(crate) fn certify_f64(dd: Dd, err: f64) -> Option<f64> {
    let abs_hi = dd.hi.abs();
    if !dd.hi.is_finite()
        || !dd.lo.is_finite()
        || !err.is_finite()
        || abs_hi < SAFE_MIN
        || abs_hi > SAFE_MAX
    {
        return None;
    }
    // Conservative upper bound avoiding software `libm::fma` on baseline x86_64:
    // `err * 2.0` is exact and `(1.0 + 1e-15)` dominates addition rounding.
    let margin = (err * 2.0 + abs_hi * DD_UNIT) * (1.0 + 1e-15);
    let ulp = f64::from_bits(abs_hi.to_bits() + 1) - abs_hi;
    if !margin.is_finite() || margin >= 0.25 * ulp {
        return None;
    }
    let lo_f64 = dd.hi + (dd.lo - margin);
    let hi_f64 = dd.hi + (dd.lo + margin);
    if lo_f64.is_finite() && lo_f64.to_bits() == hi_f64.to_bits() {
        Some(lo_f64)
    } else {
        None
    }
}

/// Exact 106-bit Double-Double table of `ln((16 + k) / 32)` for `k = 0..=48`,
/// covering `[0.5, 2.0]` with step `1/32` so `|t| = |(x - c)/(x + c)| <= 1/64`.
#[allow(
    clippy::excessive_precision,
    clippy::approx_constant,
    reason = "exact 106-bit Double-Double (hi, lo) lookup table for ln((16 + k) / 32)"
)]
const NEAR_ONE_LN_TABLE: [(f64, f64); 49] = [
    (-6.93147180559945286e-01, -2.31904681384629956e-17),
    (-6.32522558743510488e-01, 2.10852978788530662e-17),
    (-5.75364144903561803e-01, -5.21432123288512795e-17),
    (-5.21296923633286058e-01, -2.92129219594743645e-17),
    (-4.70003629245735577e-01, 2.32294124954700324e-17),
    (-4.21213465076303528e-01, -2.24071485007655527e-17),
    (-3.74693449441410698e-01, 3.92431122886323961e-18),
    (-3.30241686870576867e-01, 1.08283216374838579e-17),
    (-2.87682072451780901e-01, -2.60716061644256398e-17),
    (-2.46860077931525784e-01, -1.36174337174836802e-17),
    (-2.07639364778244490e-01, -1.20532432166861289e-17),
    (-1.69899036795397473e-01, 4.86800876443907079e-19),
    (-1.33531392624522627e-01, 3.66445766366008474e-18),
    (-9.84400728132525243e-02, 4.43900963367513588e-18),
    (-6.45385211375711781e-02, 6.47048666169293300e-18),
    (-3.17486983145802981e-02, -3.03822630846808579e-18),
    (0.00000000000000000e+00, 0.00000000000000000e+00),
    (3.07716586667536873e-02, 1.04317320290059678e-18),
    (6.06246218164348399e-02, 2.64240259387269342e-18),
    (8.96121586896871380e-02, -5.42681293366471353e-18),
    (1.17783035656383456e-01, -1.19716857475936773e-18),
    (1.45182009844497889e-01, 8.24241878302247539e-18),
    (1.71850256926659228e-01, -6.02245382101137048e-18),
    (1.97825743329919868e-01, 1.28211943729801419e-17),
    (2.23143551314209765e-01, -9.09127059732479905e-18),
    (2.47836163904581269e-01, -1.24322095787025232e-17),
    (2.71933715483641758e-01, 7.83319637697442012e-19),
    (2.95464212893835898e-01, -2.16461086040598997e-17),
    (3.18453731118534589e-01, 2.71147793673262360e-17),
    (3.40926586970593193e-01, 1.74671364435447471e-17),
    (3.62905493689368475e-01, -2.14923614553109720e-17),
    (3.84411698910332056e-01, -1.61214970076467292e-17),
    (4.05465108108164385e-01, -2.88113802596264264e-18),
    (4.26084395310900088e-01, -2.49917677654746604e-17),
    (4.46287102628419530e-01, -1.81825411946495981e-17),
    (4.66089729924599239e-01, -1.41165232399044064e-17),
    (4.85507815781700824e-01, -1.66183506938520484e-17),
    (5.04556010752395312e-01, -2.48885188735979048e-17),
    (5.23248143764547868e-01, -3.18338822163509250e-17),
    (5.41597282432744409e-01, -3.74876424612563901e-17),
    (5.59615787935422659e-01, 2.68549258021230796e-17),
    (5.77315365034823613e-01, -8.90359184697401311e-18),
    (5.94707107746692776e-01, 1.37516899643236755e-17),
    (6.11801541105992941e-01, -3.73977594487260014e-17),
    (6.28608659422374094e-01, 4.35387426079703869e-17),
    (6.45137961373584701e-01, 9.34696092012090559e-19),
    (6.61398482245365016e-01, -7.60333378563400294e-18),
    (6.77398823591806143e-01, -2.09781838826520053e-18),
    (6.93147180559945286e-01, 2.31904681384629956e-17),
];

#[allow(
    clippy::excessive_precision,
    reason = "exact 106-bit Double-Double (hi, lo) odd-reciprocal polynomial coefficients"
)]
const ODD_RECIP_DD: [(f64, f64); 9] = [
    (1.00000000000000000e+00, 0.00000000000000000e+00),
    (3.33333333333333315e-01, 1.85037170770859413e-17),
    (2.00000000000000011e-01, -1.11022302462515660e-17),
    (1.42857142857142849e-01, 7.93016446160826056e-18),
    (1.11111111111111105e-01, 6.16790569236198044e-18),
    (9.09090909090909116e-02, -2.52323414687535584e-18),
    (7.69230769230769273e-02, -4.27008855625060232e-18),
    (6.66666666666666657e-02, 9.25185853854297104e-19),
    (5.88235294117647051e-02, 8.16340459283203327e-19),
];

#[allow(
    clippy::excessive_precision,
    reason = "exact 106-bit Double-Double (hi, lo) inverse-factorial Taylor coefficients"
)]
const INV_FACT_DD: [(f64, f64); 16] = [
    (1.00000000000000000e+00, 0.00000000000000000e+00),
    (1.00000000000000000e+00, 0.00000000000000000e+00),
    (5.00000000000000000e-01, 0.00000000000000000e+00),
    (1.66666666666666657e-01, 9.25185853854297066e-18),
    (4.16666666666666644e-02, 2.31296463463574266e-18),
    (8.33333333333333322e-03, 1.15648231731787138e-19),
    (1.38888888888888894e-03, -5.30054395437357706e-20),
    (1.98412698412698413e-04, 1.72095582934207053e-22),
    (2.48015873015873016e-05, 2.15119478667758816e-23),
    (2.75573192239858925e-06, -1.85839327404647208e-22),
    (2.75573192239858883e-07, 2.37677146222502973e-23),
    (2.50521083854417202e-08, -1.44881407093591197e-24),
    (2.08767569878681002e-09, -1.20734505911325997e-25),
    (1.60590438368216133e-10, 1.25852945887520981e-26),
    (1.14707455977297245e-11, 2.06555127528307454e-28),
    (7.64716373181981641e-13, 7.03872877733453001e-30),
];

/// Zero-allocation 106-bit Double-Double fast path for `certified_small_exp`
/// on `|x| <= 1/16`. Returns `Some(exact_rounded_f64)` whenever both rounding
/// enclosure endpoints agree; callers fall back to `BigInt` only on the ~2^-45
/// rounding boundary.
#[inline]
pub(crate) fn certified_small_exp_dd(x: f64) -> Option<f64> {
    if !x.is_finite() || x.abs() > 1.0 / 16.0 {
        return None;
    }
    if x == 0.0 {
        return Some(1.0);
    }
    let xd = Dd::from_f64(x);
    let mut acc = Dd {
        hi: INV_FACT_DD[15].0,
        lo: INV_FACT_DD[15].1,
    };
    for &(hi, lo) in INV_FACT_DD[..15].iter().rev() {
        acc = acc.mul(xd).add(Dd { hi, lo });
    }
    certify_f64(acc, 1e-28)
}

/// Zero-allocation 106-bit Double-Double fast path for `certified_near_one_log`
/// on `x in [0.5, 2.0]`. Reduces around the nearest `c = (16 + k) / 32` so
/// `|t| <= 1/64`, giving `< 1e-35` series tail in 9 Horner steps.
#[inline]
pub(crate) fn certified_near_one_log_dd(x: f64) -> Option<f64> {
    if !(0.5..=2.0).contains(&x) {
        return None;
    }
    if x == 1.0 {
        return Some(0.0);
    }
    let idx = ((x * 32.0).round() as isize - 16).clamp(0, 48) as usize;
    let c = (16 + idx) as f64 * (1.0 / 32.0);
    let diff = Dd::from_f64(x).add_f64(-c);
    let sum = Dd::from_f64(x).add_f64(c);
    let t = diff.div(sum);
    let t2 = t.mul(t);
    let mut poly = Dd {
        hi: ODD_RECIP_DD[8].0,
        lo: ODD_RECIP_DD[8].1,
    };
    for &(hi, lo) in ODD_RECIP_DD[..8].iter().rev() {
        poly = poly.mul(t2).add(Dd { hi, lo });
    }
    let series = poly.mul(t).mul_f64(2.0);
    let (ln_hi, ln_lo) = NEAR_ONE_LN_TABLE[idx];
    let total = if idx == 16 {
        series
    } else {
        series.add(Dd {
            hi: ln_hi,
            lo: ln_lo,
        })
    };
    let err = if idx == 16 {
        total.hi.abs() * 1e-28
    } else {
        (total.hi.abs() * 1e-28).max(1e-29)
    };
    certify_f64(total, err)
}

#[inline]
pub(crate) fn exact_window_total(slice: &[f64], mean: bool) -> f64 {
    let mut sum = BigInt::zero();
    let mut count = 0_usize;
    for &v in slice {
        if !v.is_nan() {
            if v.is_infinite() {
                let mut raw = 0.0_f64;
                let mut total_n = 0_usize;
                for &x in slice {
                    if !x.is_nan() {
                        raw += x;
                        total_n += 1;
                    }
                }
                return if mean { raw / total_n as f64 } else { raw };
            }
            sum += finite_binary_integer(v);
            count += 1;
        }
    }
    if count == 0 {
        f64::NAN
    } else {
        rounded_f64_from_big_ratio(&sum, &BigUint::from(if mean { count } else { 1 }), -1074)
    }
}

#[inline]
pub(crate) fn exact_window_std(slice: &[f64]) -> f64 {
    let mut moments = ExactDyadicMoments::default();
    for &v in slice {
        if !v.is_nan() {
            if v.is_infinite() {
                return f64::NAN;
            }
            moments.push(&finite_binary_integer(v));
        }
    }
    if moments.count < 2 {
        f64::NAN
    } else {
        let denom = BigUint::from(moments.count) * BigUint::from(moments.count - 1);
        rounded_f64_from_big_sqrt_ratio(&moments.centered_numerator(), &denom, -2148, false)
    }
}

#[inline]
pub(crate) fn exact_window_cov(xs: &[f64], ys: &[f64]) -> f64 {
    let mut moments = ExactDyadicBivariateMoments::default();
    for (&x, &y) in xs.iter().zip(ys) {
        if !x.is_nan() && !y.is_nan() {
            if x.is_infinite() || y.is_infinite() {
                return f64::NAN;
            }
            moments.push(&finite_binary_integer(x), &finite_binary_integer(y));
        }
    }
    if moments.x.count < 2 {
        f64::NAN
    } else {
        let count = BigUint::from(moments.x.count);
        let denom = &count * BigUint::from(moments.x.count - 1);
        rounded_f64_from_big_ratio(&moments.cross_numerator(), &denom, -2148)
    }
}

#[inline]
pub(crate) fn exact_window_corr(xs: &[f64], ys: &[f64]) -> f64 {
    let mut moments = ExactDyadicBivariateMoments::default();
    for (&x, &y) in xs.iter().zip(ys) {
        if !x.is_nan() && !y.is_nan() {
            if x.is_infinite() || y.is_infinite() {
                return f64::NAN;
            }
            moments.push(&finite_binary_integer(x), &finite_binary_integer(y));
        }
    }
    if moments.x.count < 2 {
        return f64::NAN;
    }
    let dx = moments.x.centered_numerator();
    let dy = moments.y.centered_numerator();
    if dx.is_zero() || dy.is_zero() {
        return f64::NAN;
    }
    let cross = moments.cross_numerator();
    if cross.is_zero() {
        return 0.0;
    }
    let num = cross.magnitude() * cross.magnitude();
    let den = dx * dy;
    rounded_f64_from_big_sqrt_ratio(&num, &den, 0, cross.is_negative())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_certified_small_exp_dd_domain_and_accuracy() {
        assert_eq!(certified_small_exp_dd(0.0), Some(1.0));
        assert!(certified_small_exp_dd(0.1).is_none());
        assert!(certified_small_exp_dd(-0.1).is_none());
        assert!(certified_small_exp_dd(f64::NAN).is_none());
        assert!(certified_small_exp_dd(f64::INFINITY).is_none());

        let mut hits = 0usize;
        let samples = 256usize;
        for i in 0..samples {
            let x = -0.0625 + (0.125 * i as f64) / (samples - 1) as f64;
            if let Some(v) = certified_small_exp_dd(x) {
                hits += 1;
                let ref_v = x.exp();
                assert!((v - ref_v).abs() <= 2.0 * f64::EPSILON * ref_v.abs().max(1.0));
            }
        }
        assert!(hits * 100 >= samples * 99);
    }

    #[test]
    fn synthetic_certified_near_one_log_dd_domain_and_accuracy() {
        assert_eq!(certified_near_one_log_dd(1.0), Some(0.0));
        assert!(certified_near_one_log_dd(0.49).is_none());
        assert!(certified_near_one_log_dd(2.01).is_none());
        assert!(certified_near_one_log_dd(f64::NAN).is_none());

        let mut hits = 0usize;
        let samples = 256usize;
        for i in 0..samples {
            let x = 0.5 + (1.5 * i as f64) / (samples - 1) as f64;
            if let Some(v) = certified_near_one_log_dd(x) {
                hits += 1;
                let ref_v = x.ln();
                assert!((v - ref_v).abs() <= 2.0 * f64::EPSILON * ref_v.abs().max(1.0));
            }
        }
        assert!(hits * 100 >= samples * 99);
    }
}
