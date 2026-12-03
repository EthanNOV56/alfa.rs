//! Exact dyadic arithmetic shared by the numeric kernels (CR-202).
//!
//! Finite binary64 inputs are encoded as exact integer multiples of
//! 2^-1074. Fit statistics stay in that exact integer domain and each
//! published output is rounded once, ties-to-even, by the helpers below.
//! Nothing here allocates a frame or reads a panel: the module is pure and
//! deliberately independent of the other `expr` modules so the expansion
//! kernels can be unit-tested in isolation.
#![allow(clippy::needless_range_loop)]

use num_bigint::{BigInt, BigUint, Sign};
use num_integer::Integer;
use num_traits::{One, Signed, ToPrimitive, Zero};

/// Exact first and second moments for finite binary64 values represented as
/// integer multiples of 2^-1074. Keeping the common dyadic denominator out of
/// the accumulators makes centered moments exact even across the full finite
/// exponent range.
#[derive(Default)]
pub struct ExactDyadicMoments {
    pub count: usize,
    pub sum: BigInt,
    pub sum_squares: BigInt,
}

impl ExactDyadicMoments {
    pub fn push(&mut self, value: &BigInt) {
        self.count += 1;
        self.sum += value;
        self.sum_squares += value * value;
    }

    pub fn remove(&mut self, value: &BigInt) {
        debug_assert!(self.count > 0);
        self.count -= 1;
        self.sum -= value;
        self.sum_squares -= value * value;
    }

    pub fn centered_numerator(&self) -> BigUint {
        let count = BigInt::from(self.count);
        let centered = count * &self.sum_squares - &self.sum * &self.sum;
        debug_assert!(!centered.is_negative());
        centered.to_biguint().unwrap_or_else(BigUint::zero)
    }
}

/// Exact bivariate moments. Besides the two marginal centered numerators this
/// supplies C = n*sum(x*y) - sum(x)*sum(y), shared by covariance,
/// correlation, and time-index regression.
#[derive(Default)]
pub struct ExactDyadicBivariateMoments {
    pub x: ExactDyadicMoments,
    pub y: ExactDyadicMoments,
    pub sum_products: BigInt,
}

impl ExactDyadicBivariateMoments {
    pub fn push(&mut self, x: &BigInt, y: &BigInt) {
        debug_assert_eq!(self.x.count, self.y.count);
        self.sum_products += x * y;
        self.x.push(x);
        self.y.push(y);
    }

    pub fn remove(&mut self, x: &BigInt, y: &BigInt) {
        debug_assert_eq!(self.x.count, self.y.count);
        self.sum_products -= x * y;
        self.x.remove(x);
        self.y.remove(y);
    }

    pub fn cross_numerator(&self) -> BigInt {
        debug_assert_eq!(self.x.count, self.y.count);
        BigInt::from(self.x.count) * &self.sum_products - &self.x.sum * &self.y.sum
    }
}

pub fn finite_binary_integer(value: f64) -> BigInt {
    debug_assert!(value.is_finite());
    let bits = value.to_bits();
    let exponent_bits = ((bits >> 52) & 0x7ff) as usize;
    let fraction = bits & ((1_u64 << 52) - 1);
    let (significand, shift) = if exponent_bits == 0 {
        (fraction, 0)
    } else {
        ((1_u64 << 52) | fraction, exponent_bits - 1)
    };
    let sign = if bits >> 63 == 0 {
        Sign::Plus
    } else {
        Sign::Minus
    };
    BigInt::from_biguint(sign, BigUint::from(significand) << shift)
}

pub fn finite_moments(values: &[f64]) -> ExactDyadicMoments {
    debug_assert!(values.iter().all(|value| value.is_finite()));
    let mut moments = ExactDyadicMoments::default();
    for value in values {
        moments.push(&finite_binary_integer(*value));
    }
    moments
}

fn floor_log2_ratio(numerator: &BigUint, denominator: &BigUint, binary_exponent: i64) -> i64 {
    debug_assert!(!numerator.is_zero());
    debug_assert!(!denominator.is_zero());
    let bit_difference = numerator.bits() as i64 - denominator.bits() as i64;
    let reaches_candidate = if bit_difference >= 0 {
        numerator >= &(denominator << bit_difference as usize)
    } else {
        &(numerator << (-bit_difference) as usize) >= denominator
    };
    bit_difference - i64::from(!reaches_candidate) + binary_exponent
}

fn scaled_ratio_parts<'a>(
    numerator: &'a BigUint,
    denominator: &'a BigUint,
    binary_shift: i64,
) -> (std::borrow::Cow<'a, BigUint>, std::borrow::Cow<'a, BigUint>) {
    if binary_shift >= 0 {
        (
            std::borrow::Cow::Owned(numerator << binary_shift as usize),
            std::borrow::Cow::Borrowed(denominator),
        )
    } else {
        (
            std::borrow::Cow::Borrowed(numerator),
            std::borrow::Cow::Owned(denominator << (-binary_shift) as usize),
        )
    }
}

fn round_ratio_to_integer(
    numerator: &BigUint,
    denominator: &BigUint,
    binary_shift: i64,
) -> BigUint {
    let (scaled_numerator, scaled_denominator) =
        scaled_ratio_parts(numerator, denominator, binary_shift);
    let (mut quotient, remainder) = scaled_numerator.div_rem(&scaled_denominator);
    match (&remainder << 1_usize).cmp(&scaled_denominator) {
        std::cmp::Ordering::Greater => quotient += BigUint::one(),
        std::cmp::Ordering::Equal if quotient.is_odd() => quotient += BigUint::one(),
        _ => {}
    }
    quotient
}

fn round_sqrt_ratio_to_integer(
    numerator: &BigUint,
    denominator: &BigUint,
    binary_exponent: i64,
) -> BigUint {
    let (scaled_numerator, scaled_denominator) =
        scaled_ratio_parts(numerator, denominator, binary_exponent);
    let quotient = &*scaled_numerator / &*scaled_denominator;
    let mut root = quotient.sqrt();
    let doubled_root_plus_one = (&root << 1_usize) + BigUint::one();
    let midpoint_square = &doubled_root_plus_one * &doubled_root_plus_one;
    match (&*scaled_numerator << 2_usize).cmp(&(&*scaled_denominator * midpoint_square)) {
        std::cmp::Ordering::Greater => root += BigUint::one(),
        std::cmp::Ordering::Equal if root.is_odd() => root += BigUint::one(),
        _ => {}
    }
    root
}

fn f64_from_rounded_magnitude(
    magnitude: BigUint,
    mut unbiased_exponent: i64,
    negative: bool,
) -> f64 {
    let sign_bit = u64::from(negative) << 63;
    let Some(mut significand) = magnitude.to_u64() else {
        return f64::from_bits(sign_bit | (0x7ff_u64 << 52));
    };
    if unbiased_exponent < -1022 {
        debug_assert!(significand <= 1_u64 << 52);
        return f64::from_bits(sign_bit | significand);
    }
    if significand == 1_u64 << 53 {
        significand >>= 1;
        unbiased_exponent += 1;
    }
    if unbiased_exponent > 1023 {
        return f64::from_bits(sign_bit | (0x7ff_u64 << 52));
    }
    debug_assert!((1_u64 << 52..1_u64 << 53).contains(&significand));
    let exponent_bits = (unbiased_exponent + 1023) as u64;
    f64::from_bits(sign_bit | (exponent_bits << 52) | (significand - (1_u64 << 52)))
}

pub fn rounded_f64_from_big_ratio(
    numerator: &BigInt,
    denominator: &BigUint,
    binary_exponent: i64,
) -> f64 {
    debug_assert!(!denominator.is_zero());
    if numerator.is_zero() {
        return 0.0;
    }
    let negative = numerator.is_negative();
    let magnitude = numerator.magnitude();
    let exponent = floor_log2_ratio(magnitude, denominator, binary_exponent);
    if exponent >= 1024 {
        return f64::from_bits((u64::from(negative) << 63) | (0x7ff_u64 << 52));
    }
    if exponent < -1022 {
        return f64_from_rounded_magnitude(
            round_ratio_to_integer(magnitude, denominator, binary_exponent + 1074),
            exponent,
            negative,
        );
    }
    let unit_exponent = exponent - 52;
    f64_from_rounded_magnitude(
        round_ratio_to_integer(magnitude, denominator, binary_exponent - unit_exponent),
        exponent,
        negative,
    )
}

pub fn rounded_f64_from_big_sqrt_ratio(
    numerator: &BigUint,
    denominator: &BigUint,
    binary_exponent: i64,
    negative: bool,
) -> f64 {
    debug_assert!(!denominator.is_zero());
    if numerator.is_zero() {
        return f64::from_bits(u64::from(negative) << 63);
    }
    let radicand_exponent = floor_log2_ratio(numerator, denominator, binary_exponent);
    let root_exponent = Integer::div_floor(&radicand_exponent, &2);
    if root_exponent >= 1024 {
        return f64::from_bits((u64::from(negative) << 63) | (0x7ff_u64 << 52));
    }
    if root_exponent < -1022 {
        return f64_from_rounded_magnitude(
            round_sqrt_ratio_to_integer(numerator, denominator, binary_exponent + 2 * 1074),
            root_exponent,
            negative,
        );
    }
    let unit_exponent = root_exponent - 52;
    f64_from_rounded_magnitude(
        round_sqrt_ratio_to_integer(numerator, denominator, binary_exponent - 2 * unit_exponent),
        root_exponent,
        negative,
    )
}

/// One midpoint interpolation, matching the median/quantile convention.
pub fn interpolate_finite(lower: f64, upper: f64, fraction: f64) -> f64 {
    if fraction == 0.0 {
        return lower;
    }
    if fraction == 1.0 {
        return upper;
    }
    let delta = upper - lower;
    if delta.is_finite() {
        return fraction.mul_add(delta, lower);
    }
    let scale = lower.abs().max(upper.abs());
    let normalized_lower = lower / scale;
    let normalized_upper = upper / scale;
    fraction.mul_add(normalized_upper - normalized_lower, normalized_lower) * scale
}

/// Stable numeric order for non-NaN values.
///
/// Numeric comparison deliberately treats `-0.0` and `+0.0` as equal, so
/// Rust's stable slice sort preserves their input order. NaNs are filtered by
/// the callers; infinities and all other values retain deterministic numeric
/// order.
pub fn stable_numeric_sort(values: &mut [f64]) {
    values.sort_by(|left, right| {
        left.partial_cmp(right)
            .expect("stable numeric sort receives no NaN")
    });
}
