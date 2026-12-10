//! Exact dyadic arithmetic shared by the numeric kernels (CR-202).
//!
//! Finite binary64 inputs are encoded as exact integer multiples of
//! 2^-1074. Fit statistics stay in that exact integer domain and each
//! published output is rounded once, ties-to-even, by the helpers below.
//! Nothing here allocates a frame or reads a panel: the module is pure and
//! deliberately independent of the other `expr` modules so the expansion
//! kernels can be unit-tested in isolation.
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy fixed-limb superaccumulator arithmetic loops"
)]

use num_bigint::{BigInt, BigUint, Sign};
use num_integer::Integer;
use num_traits::{One, Signed, ToPrimitive, Zero};

/// Exact first and second moments for finite binary64 values represented as
/// integer multiples of 2^-1074. Keeping the common dyadic denominator out of
/// the accumulators makes centered moments exact even across the full finite
/// exponent range.
#[derive(Default)]
pub(crate) struct ExactDyadicMoments {
    pub(crate) count: usize,
    pub(crate) sum: BigInt,
    pub(crate) sum_squares: BigInt,
}

impl ExactDyadicMoments {
    pub(crate) fn push(&mut self, value: &BigInt) {
        self.count += 1;
        self.sum += value;
        self.sum_squares += value * value;
    }

    pub(crate) fn remove(&mut self, value: &BigInt) {
        debug_assert!(self.count > 0);
        self.count -= 1;
        self.sum -= value;
        self.sum_squares -= value * value;
    }

    pub(crate) fn centered_numerator(&self) -> BigUint {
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
pub(crate) struct ExactDyadicBivariateMoments {
    pub(crate) x: ExactDyadicMoments,
    pub(crate) y: ExactDyadicMoments,
    pub(crate) sum_products: BigInt,
}

impl ExactDyadicBivariateMoments {
    pub(crate) fn push(&mut self, x: &BigInt, y: &BigInt) {
        debug_assert_eq!(self.x.count, self.y.count);
        self.sum_products += x * y;
        self.x.push(x);
        self.y.push(y);
    }

    pub(crate) fn remove(&mut self, x: &BigInt, y: &BigInt) {
        debug_assert_eq!(self.x.count, self.y.count);
        self.sum_products -= x * y;
        self.x.remove(x);
        self.y.remove(y);
    }

    pub(crate) fn cross_numerator(&self) -> BigInt {
        debug_assert_eq!(self.x.count, self.y.count);
        BigInt::from(self.x.count) * &self.sum_products - &self.x.sum * &self.y.sum
    }
}

pub(crate) fn finite_binary_integer(value: f64) -> BigInt {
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

pub(crate) fn finite_moments(values: &[f64]) -> ExactDyadicMoments {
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

pub(crate) fn rounded_f64_from_big_ratio(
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

pub(crate) fn rounded_f64_from_big_sqrt_ratio(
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
pub(crate) fn interpolate_finite(lower: f64, upper: f64, fraction: f64) -> f64 {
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
pub(crate) fn stable_numeric_sort(values: &mut [f64]) {
    values.sort_by(|left, right| {
        left.partial_cmp(right)
            .unwrap_or_else(|| left.total_cmp(right))
    });
}

// ---------------------------------------------------------------------------
// Fixed-width 35-limb exact superaccumulator (covers full finite binary64 span)
// ---------------------------------------------------------------------------

const EXACT_SUM_LIMBS: usize = 35;

fn add_shifted_significand(
    accumulator: &mut [u64; EXACT_SUM_LIMBS],
    significand: u64,
    shift: usize,
) {
    if significand == 0 {
        return;
    }
    let mut chunk = (significand as u128) << (shift % 64);
    let mut limb = shift / 64;
    while chunk != 0 {
        debug_assert!(limb < EXACT_SUM_LIMBS);
        let (value, carry) = accumulator[limb].overflowing_add(chunk as u64);
        accumulator[limb] = value;
        chunk >>= 64;
        if carry {
            chunk += 1;
        }
        limb += 1;
    }
}

fn compare_limbs(
    left: &[u64; EXACT_SUM_LIMBS],
    right: &[u64; EXACT_SUM_LIMBS],
) -> std::cmp::Ordering {
    left.iter().rev().cmp(right.iter().rev())
}

fn subtract_limbs(
    larger: &[u64; EXACT_SUM_LIMBS],
    smaller: &[u64; EXACT_SUM_LIMBS],
) -> [u64; EXACT_SUM_LIMBS] {
    let mut difference = [0_u64; EXACT_SUM_LIMBS];
    let mut borrow = false;
    for index in 0..EXACT_SUM_LIMBS {
        let (without_smaller, first_borrow) = larger[index].overflowing_sub(smaller[index]);
        let (value, second_borrow) = without_smaller.overflowing_sub(u64::from(borrow));
        difference[index] = value;
        borrow = first_borrow || second_borrow;
    }
    debug_assert!(!borrow);
    difference
}

fn magnitude_bit(magnitude: &[u64; EXACT_SUM_LIMBS], bit: usize) -> bool {
    magnitude[bit / 64] & (1_u64 << (bit % 64)) != 0
}

fn any_magnitude_bit_below(magnitude: &[u64; EXACT_SUM_LIMBS], limit: usize) -> bool {
    let whole_limbs = limit / 64;
    if magnitude[..whole_limbs].iter().any(|limb| *limb != 0) {
        return true;
    }
    let remaining = limit % 64;
    remaining != 0 && magnitude[whole_limbs] & ((1_u64 << remaining) - 1) != 0
}

fn rounded_f64_from_exact_magnitude(magnitude: &[u64; EXACT_SUM_LIMBS], negative: bool) -> f64 {
    let Some(highest_limb) = magnitude.iter().rposition(|limb| *limb != 0) else {
        return 0.0;
    };
    let mut highest_bit =
        highest_limb * 64 + (u64::BITS - 1 - magnitude[highest_limb].leading_zeros()) as usize;
    let sign_bit = u64::from(negative) << 63;
    if highest_bit <= 51 {
        return f64::from_bits(sign_bit | magnitude[0]);
    }

    let shift = highest_bit - 52;
    let mut significand = 0_u64;
    for bit in (shift..=highest_bit).rev() {
        significand = (significand << 1) | u64::from(magnitude_bit(magnitude, bit));
    }
    if shift != 0 {
        let halfway = magnitude_bit(magnitude, shift - 1);
        let below_halfway = any_magnitude_bit_below(magnitude, shift - 1);
        if halfway && (below_halfway || significand & 1 != 0) {
            significand += 1;
            if significand == 1_u64 << 53 {
                significand >>= 1;
                highest_bit += 1;
            }
        }
    }

    let unbiased_exponent = highest_bit as i32 - 1074;
    let exponent_bits = unbiased_exponent + 1023;
    if exponent_bits >= 0x7ff {
        return f64::from_bits(sign_bit | (0x7ff_u64 << 52));
    }
    debug_assert!(exponent_bits > 0);
    let fraction = significand - (1_u64 << 52);
    f64::from_bits(sign_bit | (exponent_bits as u64) << 52 | fraction)
}

fn exact_finite_magnitude(values: &[f64]) -> ([u64; EXACT_SUM_LIMBS], bool) {
    let mut positive = [0_u64; EXACT_SUM_LIMBS];
    let mut negative = [0_u64; EXACT_SUM_LIMBS];
    for value in values {
        let bits = value.to_bits();
        let exponent_bits = ((bits >> 52) & 0x7ff) as usize;
        debug_assert!(exponent_bits != 0x7ff);
        let fraction = bits & ((1_u64 << 52) - 1);
        let (significand, shift) = if exponent_bits == 0 {
            (fraction, 0)
        } else {
            ((1_u64 << 52) | fraction, exponent_bits - 1)
        };
        let accumulator = if bits >> 63 == 0 {
            &mut positive
        } else {
            &mut negative
        };
        add_shifted_significand(accumulator, significand, shift);
    }
    match compare_limbs(&positive, &negative) {
        std::cmp::Ordering::Equal => ([0_u64; EXACT_SUM_LIMBS], false),
        std::cmp::Ordering::Greater => (subtract_limbs(&positive, &negative), false),
        std::cmp::Ordering::Less => (subtract_limbs(&negative, &positive), true),
    }
}

pub(crate) fn exact_finite_sum(values: &[f64]) -> f64 {
    let (magnitude, negative) = exact_finite_magnitude(values);
    rounded_f64_from_exact_magnitude(&magnitude, negative)
}

fn divide_limbs_by_u128(
    magnitude: &[u64; EXACT_SUM_LIMBS],
    divisor: u128,
) -> ([u64; EXACT_SUM_LIMBS], u128) {
    debug_assert_ne!(divisor, 0);
    let mut quotient = [0_u64; EXACT_SUM_LIMBS];
    let mut remainder = 0_u128;
    let half = divisor >> 1;
    let divisor_is_odd = divisor & 1 != 0;
    for bit_index in (0..EXACT_SUM_LIMBS * 64).rev() {
        let bit = u128::from(magnitude_bit(magnitude, bit_index));
        let subtract = if divisor_is_odd {
            remainder > half || (remainder == half && bit == 1)
        } else {
            remainder >= half
        };
        remainder = if subtract {
            if divisor_is_odd {
                if remainder == half {
                    0
                } else {
                    2 * (remainder - half) - 1 + bit
                }
            } else {
                2 * (remainder - half) + bit
            }
        } else {
            2 * remainder + bit
        };
        if subtract {
            quotient[bit_index / 64] |= 1_u64 << (bit_index % 64);
        }
    }
    (quotient, remainder)
}

fn compare_twice_remainder(remainder: u128, divisor: u128) -> std::cmp::Ordering {
    remainder.cmp(&(divisor - remainder))
}

fn rounded_f64_from_exact_ratio(
    magnitude: &[u64; EXACT_SUM_LIMBS],
    divisor: u128,
    negative: bool,
) -> f64 {
    let (quotient, remainder) = divide_limbs_by_u128(magnitude, divisor);
    let Some(highest_limb) = quotient.iter().rposition(|limb| *limb != 0) else {
        let rounded_unit =
            u64::from(compare_twice_remainder(remainder, divisor) == std::cmp::Ordering::Greater);
        return f64::from_bits((u64::from(negative) << 63) | rounded_unit);
    };
    let mut highest_bit =
        highest_limb * 64 + (u64::BITS - 1 - quotient[highest_limb].leading_zeros()) as usize;
    let sign_bit = u64::from(negative) << 63;

    if highest_bit <= 51 {
        let mut significand = quotient[0];
        let remainder_order = compare_twice_remainder(remainder, divisor);
        if remainder_order == std::cmp::Ordering::Greater
            || (remainder_order == std::cmp::Ordering::Equal && significand & 1 != 0)
        {
            significand += 1;
        }
        return f64::from_bits(sign_bit | significand);
    }

    let shift = highest_bit - 52;
    let mut significand = 0_u64;
    for bit in (shift..=highest_bit).rev() {
        significand = (significand << 1) | u64::from(magnitude_bit(&quotient, bit));
    }
    let round_up = if shift == 0 {
        let remainder_order = compare_twice_remainder(remainder, divisor);
        remainder_order == std::cmp::Ordering::Greater
            || (remainder_order == std::cmp::Ordering::Equal && significand & 1 != 0)
    } else {
        let halfway = magnitude_bit(&quotient, shift - 1);
        let below_halfway = any_magnitude_bit_below(&quotient, shift - 1) || remainder != 0;
        halfway && (below_halfway || significand & 1 != 0)
    };
    if round_up {
        significand += 1;
        if significand == 1_u64 << 53 {
            significand >>= 1;
            highest_bit += 1;
        }
    }

    let unbiased_exponent = highest_bit as i32 - 1074;
    let exponent_bits = unbiased_exponent + 1023;
    if exponent_bits >= 0x7ff {
        return f64::from_bits(sign_bit | (0x7ff_u64 << 52));
    }
    debug_assert!(exponent_bits > 0);
    let fraction = significand - (1_u64 << 52);
    f64::from_bits(sign_bit | (exponent_bits as u64) << 52 | fraction)
}

pub(crate) fn exact_finite_mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let divisor = values.len() as u128;
    let (magnitude, negative) = exact_finite_magnitude(values);
    rounded_f64_from_exact_ratio(&magnitude, divisor, negative)
}

fn add_weighted_finite(accumulator: &mut [u64; EXACT_SUM_LIMBS], value: f64, weight: u64) {
    let bits = value.abs().to_bits();
    let exponent_bits = ((bits >> 52) & 0x7ff) as usize;
    debug_assert!(exponent_bits != 0x7ff);
    let fraction = bits & ((1_u64 << 52) - 1);
    let (significand, shift) = if exponent_bits == 0 {
        (fraction, 0)
    } else {
        ((1_u64 << 52) | fraction, exponent_bits - 1)
    };
    let product = u128::from(significand) * u128::from(weight);
    add_shifted_significand(accumulator, product as u64, shift);
    add_shifted_significand(accumulator, (product >> 64) as u64, shift + 64);
}

pub(crate) fn exact_finite_weighted_mean(values: &[(f64, u64)]) -> f64 {
    let mut positive = [0_u64; EXACT_SUM_LIMBS];
    let mut negative = [0_u64; EXACT_SUM_LIMBS];
    let mut total_weight = 0_u128;
    for (value, weight) in values {
        let Some(next_total_weight) = total_weight.checked_add(u128::from(*weight)) else {
            return f64::NAN;
        };
        total_weight = next_total_weight;
        let accumulator = if value.is_sign_negative() {
            &mut negative
        } else {
            &mut positive
        };
        add_weighted_finite(accumulator, *value, *weight);
    }
    if total_weight == 0 {
        return f64::NAN;
    }
    let (magnitude, negative) = match compare_limbs(&positive, &negative) {
        std::cmp::Ordering::Equal => ([0_u64; EXACT_SUM_LIMBS], false),
        std::cmp::Ordering::Greater => (subtract_limbs(&positive, &negative), false),
        std::cmp::Ordering::Less => (subtract_limbs(&negative, &positive), true),
    };
    rounded_f64_from_exact_ratio(&magnitude, total_weight, negative)
}
