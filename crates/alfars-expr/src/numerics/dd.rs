//! Certified 106-bit Double-Double (`f64 + f64`) arithmetic and 1D rolling
//! accumulators with single-window exact `BigInt` fallback (ADR-010).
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

#[inline(always)]
pub(crate) fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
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
        let (hi, lo) = quick_two_sum(p, self.lo.mul_add(b, e));
        Self { hi, lo }
    }

    #[inline(always)]
    pub(crate) fn mul(self, other: Self) -> Self {
        let (p, e) = two_prod(self.hi, other.hi);
        let c = self.hi.mul_add(other.lo, self.lo.mul_add(other.hi, e));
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
        let (s2_hi, s2_lo) = two_prod(s, s);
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
    let margin = err.mul_add(2.0, abs_hi * DD_UNIT);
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
#[allow(clippy::excessive_precision, clippy::approx_constant)]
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

#[allow(clippy::excessive_precision)]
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

#[allow(clippy::excessive_precision)]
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

/// Certified Double-Double 1D rolling sum/mean with single-window exact BigInt fallback.
pub(crate) fn certified_rolling_total(x: &[f64], w: usize, mean: bool) -> Vec<f64> {
    let n = x.len();
    let w = w.max(1);
    let w_unit = (w.min(n) as f64 + 1.0) * DD_UNIT;
    let mut out = Vec::with_capacity(n);
    let mut sum = Dd::zero();
    let mut cum_abs = 0.0_f64;
    let mut count = 0_usize;

    for row in 0..n {
        if row >= w {
            let old = x[row - w];
            if !old.is_nan() {
                sum = sum.add_f64(-old);
                cum_abs += old.abs();
                count -= 1;
            }
        }
        let v = x[row];
        if !v.is_nan() {
            sum = sum.add_f64(v);
            cum_abs += v.abs();
            count += 1;
        }
        if count == 0 {
            sum = Dd::zero();
            cum_abs = 0.0;
            out.push(f64::NAN);
            continue;
        }
        if cum_abs == 0.0 {
            out.push(0.0);
            continue;
        }
        let err_sum = cum_abs * w_unit;
        let candidate = if mean {
            let m = sum.div_f64(count as f64);
            certify_f64(m, (err_sum + sum.hi.abs() * DD_UNIT) / (count as f64))
        } else {
            certify_f64(sum, err_sum)
        };
        if let Some(val) = candidate {
            out.push(val);
        } else {
            let start = row + 1 - w.min(row + 1);
            out.push(exact_window_total(&x[start..=row], mean));
        }
    }
    out
}

/// Certified Double-Double 1D rolling sample std (`ddof=1`) with exact fallback.
pub(crate) fn certified_rolling_std(x: &[f64], w: usize) -> Vec<f64> {
    let n = x.len();
    let w = w.max(1);
    let w_unit = (w.min(n) as f64 + 1.0) * DD_UNIT;
    let mut out = Vec::with_capacity(n);
    let mut sx = Dd::zero();
    let mut sxx = Dd::zero();
    let mut cum_abs_x = 0.0_f64;
    let mut cum_abs_xx = 0.0_f64;
    let mut count = 0_usize;

    for row in 0..n {
        if row >= w {
            let old = x[row - w];
            if !old.is_nan() {
                sx = sx.add_f64(-old);
                let (sq_hi, sq_lo) = two_prod(old, old);
                sxx = sxx.sub(Dd {
                    hi: sq_hi,
                    lo: sq_lo,
                });
                cum_abs_x += old.abs();
                cum_abs_xx += sq_hi.abs();
                count -= 1;
            }
        }
        let v = x[row];
        if !v.is_nan() {
            sx = sx.add_f64(v);
            let (sq_hi, sq_lo) = two_prod(v, v);
            sxx = sxx.add(Dd {
                hi: sq_hi,
                lo: sq_lo,
            });
            cum_abs_x += v.abs();
            cum_abs_xx += sq_hi.abs();
            count += 1;
        }
        if count < 2 {
            if count == 0 {
                sx = Dd::zero();
                sxx = Dd::zero();
                cum_abs_x = 0.0;
                cum_abs_xx = 0.0;
            }
            out.push(f64::NAN);
            continue;
        }
        let c = count as f64;
        let term1 = sxx.mul_f64(c);
        let term2 = sx.mul(sx);
        let centered = term1.sub(term2);
        let err_centered = (c * cum_abs_xx + 2.0 * sx.hi.abs() * cum_abs_x) * (8.0 * w_unit)
            + (term1.hi.abs() + term2.hi.abs()) * (8.0 * DD_UNIT);
        let denom = c * (c - 1.0);
        let certified = if centered.hi > err_centered && centered.hi > SAFE_MIN {
            let var = centered.div_f64(denom);
            let err_var = (err_centered + centered.hi * DD_UNIT) / denom;
            if var.hi > err_var && var.hi > SAFE_MIN && var.hi < SAFE_MAX {
                let sd = var.sqrt();
                let err_sd = err_var / (2.0 * sd.hi) + sd.hi * (4.0 * DD_UNIT);
                certify_f64(sd, err_sd)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(val) = certified {
            out.push(val);
        } else {
            let start = row + 1 - w.min(row + 1);
            out.push(exact_window_std(&x[start..=row]));
        }
    }
    out
}

/// Certified Double-Double 1D rolling sample covariance / Pearson correlation with exact fallback.
pub(crate) fn certified_rolling_bivariate(x: &[f64], y: &[f64], w: usize, corr: bool) -> Vec<f64> {
    let n = x.len().min(y.len());
    let w = w.max(1);
    let w_unit = (w.min(n) as f64 + 1.0) * DD_UNIT;
    let mut out = Vec::with_capacity(n);
    let mut sx = Dd::zero();
    let mut sy = Dd::zero();
    let mut sxx = Dd::zero();
    let mut syy = Dd::zero();
    let mut sxy = Dd::zero();
    let mut cum_ax = 0.0_f64;
    let mut cum_ay = 0.0_f64;
    let mut cum_axx = 0.0_f64;
    let mut cum_ayy = 0.0_f64;
    let mut cum_axy = 0.0_f64;
    let mut count = 0_usize;

    for row in 0..n {
        if row >= w {
            let ox = x[row - w];
            let oy = y[row - w];
            if !ox.is_nan() && !oy.is_nan() {
                sx = sx.add_f64(-ox);
                sy = sy.add_f64(-oy);
                let (p_xy, e_xy) = two_prod(ox, oy);
                sxy = sxy.sub(Dd { hi: p_xy, lo: e_xy });
                cum_ax += ox.abs();
                cum_ay += oy.abs();
                cum_axy += p_xy.abs();
                if corr {
                    let (p_xx, e_xx) = two_prod(ox, ox);
                    let (p_yy, e_yy) = two_prod(oy, oy);
                    sxx = sxx.sub(Dd { hi: p_xx, lo: e_xx });
                    syy = syy.sub(Dd { hi: p_yy, lo: e_yy });
                    cum_axx += p_xx.abs();
                    cum_ayy += p_yy.abs();
                }
                count -= 1;
            }
        }
        let vx = x[row];
        let vy = y[row];
        if !vx.is_nan() && !vy.is_nan() {
            sx = sx.add_f64(vx);
            sy = sy.add_f64(vy);
            let (p_xy, e_xy) = two_prod(vx, vy);
            sxy = sxy.add(Dd { hi: p_xy, lo: e_xy });
            cum_ax += vx.abs();
            cum_ay += vy.abs();
            cum_axy += p_xy.abs();
            if corr {
                let (p_xx, e_xx) = two_prod(vx, vx);
                let (p_yy, e_yy) = two_prod(vy, vy);
                sxx = sxx.add(Dd { hi: p_xx, lo: e_xx });
                syy = syy.add(Dd { hi: p_yy, lo: e_yy });
                cum_axx += p_xx.abs();
                cum_ayy += p_yy.abs();
            }
            count += 1;
        }
        if count < 2 {
            if count == 0 {
                sx = Dd::zero();
                sy = Dd::zero();
                sxx = Dd::zero();
                syy = Dd::zero();
                sxy = Dd::zero();
                cum_ax = 0.0;
                cum_ay = 0.0;
                cum_axx = 0.0;
                cum_ayy = 0.0;
                cum_axy = 0.0;
            }
            out.push(f64::NAN);
            continue;
        }
        let c = count as f64;
        let t_xy1 = sxy.mul_f64(c);
        let t_xy2 = sx.mul(sy);
        let cross = t_xy1.sub(t_xy2);
        let err_cross = (c * cum_axy + sx.hi.abs() * cum_ay + sy.hi.abs() * cum_ax)
            * (8.0 * w_unit)
            + (t_xy1.hi.abs() + t_xy2.hi.abs()) * (8.0 * DD_UNIT);

        let certified = if !corr {
            let denom = c * (c - 1.0);
            let cov = cross.div_f64(denom);
            let err_cov = (err_cross + cross.hi.abs() * DD_UNIT) / denom;
            certify_f64(cov, err_cov)
        } else {
            let t_xx1 = sxx.mul_f64(c);
            let t_xx2 = sx.mul(sx);
            let dx = t_xx1.sub(t_xx2);
            let err_dx = (c * cum_axx + 2.0 * sx.hi.abs() * cum_ax) * (8.0 * w_unit)
                + (t_xx1.hi.abs() + t_xx2.hi.abs()) * (8.0 * DD_UNIT);

            let t_yy1 = syy.mul_f64(c);
            let t_yy2 = sy.mul(sy);
            let dy = t_yy1.sub(t_yy2);
            let err_dy = (c * cum_ayy + 2.0 * sy.hi.abs() * cum_ay) * (8.0 * w_unit)
                + (t_yy1.hi.abs() + t_yy2.hi.abs()) * (8.0 * DD_UNIT);

            if dx.hi > err_dx * 4.0
                && dy.hi > err_dy * 4.0
                && dx.hi > SAFE_MIN
                && dy.hi > SAFE_MIN
                && dx.hi < SAFE_MAX
                && dy.hi < SAFE_MAX
            {
                let dxy = dx.mul(dy);
                let err_dxy = dx.hi * err_dy + dy.hi * err_dx + dxy.hi * (4.0 * DD_UNIT);
                if dxy.hi > err_dxy * 4.0 && dxy.hi > SAFE_MIN && dxy.hi < SAFE_MAX {
                    let denom = dxy.sqrt();
                    let err_denom = err_dxy / (2.0 * denom.hi) + denom.hi * (4.0 * DD_UNIT);
                    let r = cross.div(denom);
                    if r.hi.abs() < 1.0 - 1e-12 {
                        let err_r = (err_cross + r.hi.abs() * err_denom) / denom.hi
                            + r.hi.abs() * (8.0 * DD_UNIT);
                        certify_f64(r, err_r)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };

        if let Some(val) = certified {
            out.push(val);
        } else {
            let start = row + 1 - w.min(row + 1);
            if corr {
                out.push(exact_window_corr(&x[start..=row], &y[start..=row]));
            } else {
                out.push(exact_window_cov(&x[start..=row], &y[start..=row]));
            }
        }
    }
    out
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
