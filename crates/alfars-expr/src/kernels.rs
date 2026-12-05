//! Operator kernels (cr-l2-007 A-10..A-13): pure column / cross-section
//! functions. NaN = missing placeholder; Inf is rejected by the engine
//! hygiene layer (never produced by kernels except where noted).
#![allow(clippy::needless_range_loop)] // index-heavy numeric kernels

use super::exact::{
    ExactDyadicBivariateMoments, finite_binary_integer, finite_moments, interpolate_finite,
    rounded_f64_from_big_ratio, rounded_f64_from_big_sqrt_ratio, stable_numeric_sort,
};
use ndarray::{Array2, ArrayView2};
use num_bigint::{BigInt, BigUint, Sign};
use num_integer::Integer;
use num_traits::{One, Signed, Zero};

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

fn exact_finite_sum(values: &[f64]) -> f64 {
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

fn exact_finite_mean(values: &[f64]) -> f64 {
    debug_assert!(!values.is_empty());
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

fn exact_finite_weighted_mean(values: &[(f64, u64)]) -> f64 {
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
    let (magnitude, negative) = match compare_limbs(&positive, &negative) {
        std::cmp::Ordering::Equal => ([0_u64; EXACT_SUM_LIMBS], false),
        std::cmp::Ordering::Greater => (subtract_limbs(&positive, &negative), false),
        std::cmp::Ordering::Less => (subtract_limbs(&negative, &positive), true),
    };
    rounded_f64_from_exact_ratio(&magnitude, total_weight, negative)
}

/// Rolling window helper: output[i] = f(window of up to w entries ending at i).
/// Window is considered filled with `w` entries; entries before the series
/// start are absent. `min_periods` = minimum count of non-NaN entries inside
/// the window for the kernel to run (otherwise NaN).
pub fn windowed<F: Fn(&[f64]) -> f64>(x: &[f64], w: usize, min_periods: usize, f: F) -> Vec<f64> {
    let w = w.max(1);
    let n = x.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let start = i + 1 - w.min(i + 1);
        let window = &x[start..=i];
        let valid = window.iter().filter(|v| !v.is_nan()).count();
        if valid < min_periods {
            out.push(f64::NAN);
        } else {
            out.push(f(window));
        }
    }
    out
}

/// NaN-aware mean (numpy nanmean semantics); empty/all-NaN → NaN.
pub fn nanmean(x: &[f64]) -> f64 {
    let vals: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    if vals.is_empty() {
        f64::NAN
    } else if vals.iter().any(|value| !value.is_finite()) {
        vals.iter().sum::<f64>() / vals.len() as f64
    } else {
        exact_finite_mean(&vals)
    }
}

pub fn nansum(x: &[f64]) -> f64 {
    let vals: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    if vals.is_empty() {
        f64::NAN
    } else if vals.iter().any(|value| !value.is_finite()) {
        vals.iter().sum()
    } else {
        exact_finite_sum(&vals)
    }
}

pub fn nanmin(x: &[f64]) -> f64 {
    x.iter()
        .copied()
        .filter(|v| !v.is_nan())
        .fold(f64::NAN, |a, b| {
            if a.is_nan() || b < a || (a == 0.0 && b == 0.0) {
                b
            } else {
                a
            }
        })
}

pub fn nanmax(x: &[f64]) -> f64 {
    x.iter()
        .copied()
        .filter(|v| !v.is_nan())
        .fold(f64::NAN, |a, b| {
            if a.is_nan() || b > a || (a == 0.0 && b == 0.0) {
                b
            } else {
                a
            }
        })
}

fn normalized_centered(values: &[f64]) -> (Vec<f64>, f64, f64) {
    debug_assert!(!values.is_empty());
    let reference = values[0];
    let raw_differences = values
        .iter()
        .map(|value| value - reference)
        .collect::<Vec<_>>();
    let (differences, coordinate_scale) = if raw_differences.iter().all(|value| value.is_finite()) {
        (raw_differences, 1.0)
    } else {
        let scale = values.iter().map(|value| value.abs()).fold(0.0, f64::max);
        if !scale.is_finite() || scale == 0.0 {
            return (vec![f64::NAN; values.len()], f64::NAN, f64::NAN);
        }
        let normalized_reference = reference / scale;
        (
            values
                .iter()
                .map(|value| value / scale - normalized_reference)
                .collect(),
            scale,
        )
    };
    let difference_scale = differences
        .iter()
        .map(|value| value.abs())
        .fold(0.0, f64::max);
    if difference_scale == 0.0 {
        return (vec![0.0; values.len()], 0.0, coordinate_scale);
    }
    (
        differences
            .iter()
            .map(|value| value / difference_scale)
            .collect(),
        difference_scale,
        coordinate_scale,
    )
}

fn sample_covariance(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    debug_assert!(x.len() >= 2);
    let mut mean_x = x[0];
    let mut mean_y = y[0];
    let mut covariance_sum = 0.0;
    for index in 1..x.len() {
        let count = (index + 1) as f64;
        let delta_x = x[index] - mean_x;
        let delta_y = y[index] - mean_y;
        mean_x += delta_x / count;
        mean_y += delta_y / count;
        covariance_sum = delta_x.mul_add(y[index] - mean_y, covariance_sum);
        if !mean_x.is_finite() || !mean_y.is_finite() || !covariance_sum.is_finite() {
            return f64::NAN;
        }
    }
    covariance_sum / (x.len() as f64 - 1.0)
}

/// Sample standard deviation (ddof=1); n<2 → NaN.
pub fn nanstd(x: &[f64]) -> f64 {
    let vals: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    let n = vals.len();
    if n < 2 {
        return f64::NAN;
    }
    let direct = |values: &[f64]| {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let ss = values
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>();
        (ss / (values.len() as f64 - 1.0)).sqrt()
    };
    if vals.iter().any(|value| !value.is_finite()) {
        return direct(&vals);
    }
    let moments = finite_moments(&vals);
    let centered = moments.centered_numerator();
    if centered.is_zero() {
        0.0
    } else {
        let count = BigUint::from(n);
        let denominator = &count * BigUint::from(n - 1);
        // sqrt(A / [n(n-1)]) * 2^-1074. The exponent is doubled because
        // rounded_f64_from_big_sqrt_ratio receives the radicand's scale.
        rounded_f64_from_big_sqrt_ratio(&centered, &denominator, -2148, false)
    }
}

pub fn nanmedian(x: &[f64]) -> f64 {
    let mut vals: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    if vals.is_empty() {
        return f64::NAN;
    }
    stable_numeric_sort(&mut vals);
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        interpolate_finite(vals[n / 2 - 1], vals[n / 2], 0.5)
    }
}

/// Linear-interpolation quantile (numpy default); q∈[0,1].
pub fn nanquantile(x: &[f64], q: f64) -> f64 {
    if !q.is_finite() || !(0.0..=1.0).contains(&q) {
        return f64::NAN;
    }
    let mut vals: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    if vals.is_empty() {
        return f64::NAN;
    }
    stable_numeric_sort(&mut vals);
    if vals.len() == 1 {
        return vals[0];
    }
    let pos = q * (vals.len() as f64 - 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        vals[lo]
    } else {
        let frac = pos - lo as f64;
        interpolate_finite(vals[lo], vals[hi], frac)
    }
}

/// Average rank within the window for `x[i]` (TieRule::Average).
fn avg_rank_of_window(window: &[f64], value: f64) -> f64 {
    let less = window.iter().filter(|v| !v.is_nan() && **v < value).count() as f64;
    let equal = window
        .iter()
        .filter(|v| !v.is_nan() && **v == value)
        .count() as f64;
    if equal <= 0.0 {
        less + 1.0
    } else {
        less + (equal + 1.0) / 2.0
    }
}

// ---------------------------------------------------------------------------
// ts family
// ---------------------------------------------------------------------------

/// Complete-window mean absolute deviation around one current rounded mean.
/// Each subtraction rounds before its absolute value enters the exact mean.
pub fn ts_mad(x: &[f64], w: usize) -> Vec<f64> {
    windowed(x, w, w, |window| {
        let center = exact_finite_mean(window);
        let deviations = window
            .iter()
            .map(|value| (value - center).abs())
            .collect::<Vec<_>>();
        if deviations.iter().any(|value| value.is_infinite()) {
            // Preserve raw overflow for the engine's existing output hygiene.
            f64::INFINITY
        } else {
            exact_finite_mean(&deviations)
        }
    })
}

pub fn ts_mean(x: &[f64], w: usize) -> Vec<f64> {
    exact_rolling_total(x, w, true)
}
pub fn ts_sum(x: &[f64], w: usize) -> Vec<f64> {
    exact_rolling_total(x, w, false)
}

/// Expire exact dyadic values instead of rescanning each finite window.
fn exact_rolling_total(x: &[f64], w: usize, mean: bool) -> Vec<f64> {
    if x.iter().any(|value| value.is_infinite()) {
        return windowed(x, w, 1, if mean { nanmean } else { nansum });
    }
    super::fast_rolling::certified_rolling_total(x, w, mean)
}
pub fn ts_count(x: &[f64], w: usize) -> Vec<f64> {
    windowed(x, w, 0, |win| {
        win.iter().filter(|v| !v.is_nan()).count() as f64
    })
}
pub fn ts_std(x: &[f64], w: usize) -> Vec<f64> {
    if x.iter().any(|value| value.is_infinite()) {
        return windowed(x, w, 2, nanstd);
    }
    super::fast_rolling::certified_rolling_std(x, w)
}
pub fn ts_max(x: &[f64], w: usize) -> Vec<f64> {
    windowed(x, w, 1, nanmax)
}
pub fn ts_min(x: &[f64], w: usize) -> Vec<f64> {
    windowed(x, w, 1, nanmin)
}
pub fn ts_rank(x: &[f64], w: usize) -> Vec<f64> {
    windowed(x, w, 1, |win| {
        let n = win.iter().filter(|v| !v.is_nan()).count();
        if n == 0 {
            return f64::NAN;
        }
        let value = win[win.len() - 1];
        if value.is_nan() {
            return f64::NAN;
        }
        if n == 1 {
            return 0.5;
        }
        let rank = avg_rank_of_window(win, value);
        (rank - 1.0) / (n as f64 - 1.0)
    })
}
pub fn ts_argmax(x: &[f64], w: usize) -> Vec<f64> {
    windowed(x, w, 1, |win| {
        let n = win.len();
        let mut best = f64::NEG_INFINITY;
        let mut best_idx = 0usize;
        for (j, v) in win.iter().enumerate() {
            if v.is_nan() {
                continue;
            }
            // Ties: take the most recent (rightmost) extreme.
            if !v.is_nan() && (*v >= best || best.is_nan()) {
                best = *v;
                best_idx = j;
            }
        }
        if best.is_nan() || best == f64::NEG_INFINITY {
            return f64::NAN;
        }
        (n - 1 - best_idx) as f64
    })
}
pub fn ts_argmin(x: &[f64], w: usize) -> Vec<f64> {
    windowed(x, w, 1, |win| {
        let n = win.len();
        let mut best = f64::INFINITY;
        let mut best_idx = 0usize;
        for (j, v) in win.iter().enumerate() {
            if v.is_nan() {
                continue;
            }
            if *v <= best || best.is_infinite() {
                best = *v;
                best_idx = j;
            }
        }
        if best.is_nan() || best == f64::INFINITY {
            return f64::NAN;
        }
        (n - 1 - best_idx) as f64
    })
}
pub fn ts_delta(x: &[f64], w: usize) -> Vec<f64> {
    let w = w.max(1);
    let n = x.len();
    (0..n)
        .map(|i| {
            if i < w || x[i - w].is_nan() || x[i].is_nan() {
                f64::NAN
            } else {
                x[i] - x[i - w]
            }
        })
        .collect()
}
pub fn ts_delay(x: &[f64], w: usize) -> Vec<f64> {
    let w = w.max(1);
    let n = x.len();
    (0..n)
        .map(|i| if i < w { f64::NAN } else { x[i - w] })
        .collect()
}

fn multiply_dynamic_limbs(limbs: &mut Vec<u64>, factor: u64) {
    let mut carry = 0_u128;
    for limb in limbs.iter_mut() {
        let product = u128::from(*limb) * u128::from(factor) + carry;
        *limb = product as u64;
        carry = product >> 64;
    }
    if carry != 0 {
        limbs.push(carry as u64);
    }
}

fn divide_dynamic_limbs_exact(limbs: &mut Vec<u64>, divisor: u64) {
    let mut remainder = 0_u128;
    for limb in limbs.iter_mut().rev() {
        let numerator = (remainder << 64) | u128::from(*limb);
        *limb = (numerator / u128::from(divisor)) as u64;
        remainder = numerator % u128::from(divisor);
    }
    assert_eq!(remainder, 0, "expired product factor must divide exactly");
    while limbs.len() > 1 && limbs.last() == Some(&0) {
        limbs.pop();
    }
}

fn dynamic_bit_length(limbs: &[u64]) -> usize {
    let highest = limbs.iter().rposition(|limb| *limb != 0).unwrap_or(0);
    highest * 64 + (u64::BITS - limbs[highest].leading_zeros()) as usize
}

fn dynamic_bit(limbs: &[u64], bit: usize) -> bool {
    limbs
        .get(bit / 64)
        .is_some_and(|limb| limb & (1_u64 << (bit % 64)) != 0)
}

fn dynamic_any_bit_below(limbs: &[u64], limit: usize) -> bool {
    let whole_limbs = (limit / 64).min(limbs.len());
    if limbs[..whole_limbs].iter().any(|limb| *limb != 0) {
        return true;
    }
    let remaining = limit % 64;
    remaining != 0
        && limbs
            .get(whole_limbs)
            .is_some_and(|limb| limb & ((1_u64 << remaining) - 1) != 0)
}

fn rounded_dynamic_right_shift(limbs: &[u64], shift: usize) -> u64 {
    let bit_length = dynamic_bit_length(limbs);
    let retained = bit_length.saturating_sub(shift);
    debug_assert!(retained <= 53);
    let mut significand = 0_u64;
    for bit in (shift..bit_length).rev() {
        significand = (significand << 1) | u64::from(dynamic_bit(limbs, bit));
    }
    if shift != 0 {
        let halfway = dynamic_bit(limbs, shift - 1);
        let below_halfway = dynamic_any_bit_below(limbs, shift - 1);
        if halfway && (below_halfway || significand & 1 != 0) {
            significand += 1;
        }
    }
    significand
}

fn rounded_f64_from_exact_product(limbs: &[u64], binary_exponent: i64, negative: bool) -> f64 {
    let bit_length = dynamic_bit_length(limbs);
    let mut highest_exponent = bit_length as i64 - 1 + binary_exponent;
    let sign = u64::from(negative) << 63;
    if highest_exponent > 1023 {
        return f64::from_bits(sign | (0x7ff_u64 << 52));
    }
    if highest_exponent >= -1022 {
        let shift = bit_length.saturating_sub(53);
        let mut significand = rounded_dynamic_right_shift(limbs, shift);
        if significand == 1_u64 << 53 {
            significand >>= 1;
            highest_exponent += 1;
            if highest_exponent > 1023 {
                return f64::from_bits(sign | (0x7ff_u64 << 52));
            }
        }
        let exponent = (highest_exponent + 1023) as u64;
        return f64::from_bits(sign | exponent << 52 | (significand - (1_u64 << 52)));
    }

    let subnormal_shift = binary_exponent + 1074;
    let significand = if subnormal_shift >= 0 {
        debug_assert!(bit_length + subnormal_shift as usize <= 52);
        limbs[0] << subnormal_shift as usize
    } else {
        rounded_dynamic_right_shift(limbs, (-subnormal_shift) as usize)
    };
    f64::from_bits(sign | significand)
}

fn add_dynamic_shifted_value(accumulator: &mut Vec<u64>, value: u64, shift: usize) {
    if value == 0 {
        return;
    }
    let mut chunk = u128::from(value) << (shift % 64);
    let mut index = shift / 64;
    if accumulator.len() <= index {
        accumulator.resize(index + 1, 0);
    }
    while chunk != 0 {
        if accumulator.len() <= index {
            accumulator.push(0);
        }
        let (sum, carry) = accumulator[index].overflowing_add(chunk as u64);
        accumulator[index] = sum;
        chunk = (chunk >> 64) + u128::from(carry);
        index += 1;
    }
}

fn add_dynamic_shifted(accumulator: &mut Vec<u64>, magnitude: &[u64], shift: usize) {
    for (index, limb) in magnitude.iter().enumerate() {
        add_dynamic_shifted_value(accumulator, *limb, shift + index * 64);
    }
}

fn trim_dynamic(limbs: &mut Vec<u64>) {
    while limbs.len() > 1 && limbs.last() == Some(&0) {
        limbs.pop();
    }
}

fn compare_dynamic(left: &[u64], right: &[u64]) -> std::cmp::Ordering {
    let left_length = left
        .iter()
        .rposition(|limb| *limb != 0)
        .map_or(0, |i| i + 1);
    let right_length = right
        .iter()
        .rposition(|limb| *limb != 0)
        .map_or(0, |i| i + 1);
    left_length.cmp(&right_length).then_with(|| {
        left[..left_length]
            .iter()
            .rev()
            .cmp(right[..right_length].iter().rev())
    })
}

fn subtract_dynamic(larger: &[u64], smaller: &[u64]) -> Vec<u64> {
    let mut difference = vec![0_u64; larger.len()];
    let mut borrow = false;
    for index in 0..larger.len() {
        let rhs = smaller.get(index).copied().unwrap_or(0);
        let (without_rhs, first_borrow) = larger[index].overflowing_sub(rhs);
        let (value, second_borrow) = without_rhs.overflowing_sub(u64::from(borrow));
        difference[index] = value;
        borrow = first_borrow || second_borrow;
    }
    debug_assert!(!borrow);
    trim_dynamic(&mut difference);
    difference
}

fn exact_product_term(factors: &[f64], negate: bool) -> Option<(Vec<u64>, i64, bool)> {
    let mut magnitude = vec![1_u64];
    let mut exponent = 0_i64;
    let mut negative = negate;
    for factor in factors {
        negative ^= factor.is_sign_negative();
        let bits = factor.abs().to_bits();
        let exponent_bits = ((bits >> 52) & 0x7ff) as i64;
        let fraction = bits & ((1_u64 << 52) - 1);
        let (significand, factor_exponent) = if exponent_bits == 0 {
            (fraction, -1074)
        } else {
            ((1_u64 << 52) | fraction, exponent_bits - 1023 - 52)
        };
        if significand == 0 {
            return None;
        }
        multiply_dynamic_limbs(&mut magnitude, significand);
        exponent += factor_exponent;
    }
    Some((magnitude, exponent, negative))
}

fn exact_sma_step(alpha: f64, current: f64, previous: f64) -> f64 {
    let mut terms = Vec::with_capacity(3);
    if let Some(term) = exact_product_term(&[alpha, current], false) {
        terms.push(term);
    }
    if let Some(term) = exact_product_term(&[previous], false) {
        terms.push(term);
    }
    if let Some(term) = exact_product_term(&[alpha, previous], true) {
        terms.push(term);
    }
    if terms.is_empty() {
        return 0.0;
    }
    let base_exponent = terms
        .iter()
        .map(|(_, exponent, _)| *exponent)
        .min()
        .unwrap_or(0);
    let mut positive = vec![0_u64];
    let mut negative = vec![0_u64];
    for (magnitude, exponent, is_negative) in terms {
        let Ok(shift) = usize::try_from(exponent - base_exponent) else {
            return f64::NAN;
        };
        let accumulator = if is_negative {
            &mut negative
        } else {
            &mut positive
        };
        add_dynamic_shifted(accumulator, &magnitude, shift);
    }
    match compare_dynamic(&positive, &negative) {
        std::cmp::Ordering::Equal => 0.0,
        std::cmp::Ordering::Greater => rounded_f64_from_exact_product(
            &subtract_dynamic(&positive, &negative),
            base_exponent,
            false,
        ),
        std::cmp::Ordering::Less => rounded_f64_from_exact_product(
            &subtract_dynamic(&negative, &positive),
            base_exponent,
            true,
        ),
    }
}

fn finite_product(values: &[f64]) -> f64 {
    let negative = values
        .iter()
        .fold(false, |sign, value| sign ^ value.is_sign_negative());
    let has_zero = values.contains(&0.0);
    let has_infinite = values.iter().any(|value| value.is_infinite());
    if values.iter().any(|value| value.is_nan()) || (has_zero && has_infinite) {
        return f64::NAN;
    }
    if has_zero {
        return if negative { -0.0 } else { 0.0 };
    }
    if has_infinite {
        return if negative {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }

    let mut limbs = vec![1_u64];
    let mut binary_exponent = 0_i64;
    for value in values {
        let bits = value.abs().to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as i64;
        let fraction = bits & ((1_u64 << 52) - 1);
        let (significand, value_exponent) = if exponent == 0 {
            (fraction, -1074)
        } else {
            ((1_u64 << 52) | fraction, exponent - 1023 - 52)
        };
        multiply_dynamic_limbs(&mut limbs, significand);
        binary_exponent += value_exponent;
    }
    rounded_f64_from_exact_product(&limbs, binary_exponent, negative)
}

struct ExactSlidingProduct {
    limbs: Vec<u64>,
    binary_exponent: i64,
    negative: bool,
    present: usize,
    zeros: usize,
    infinities: usize,
}

impl ExactSlidingProduct {
    fn update(&mut self, value: f64, arriving: bool) {
        if value.is_nan() {
            return;
        }
        if arriving {
            self.present += 1;
        } else {
            self.present -= 1;
        }
        self.negative ^= value.is_sign_negative();
        if value == 0.0 || value.is_infinite() {
            let count = if value == 0.0 {
                &mut self.zeros
            } else {
                &mut self.infinities
            };
            if arriving {
                *count += 1;
            } else {
                *count -= 1;
            }
        } else {
            let bits = value.abs().to_bits();
            let exponent = ((bits >> 52) & 0x7ff) as i64;
            let fraction = bits & ((1_u64 << 52) - 1);
            let (significand, value_exponent) = if exponent == 0 {
                (fraction, -1074)
            } else {
                ((1_u64 << 52) | fraction, exponent - 1023 - 52)
            };
            // Keep finite factors current even while zero/infinity controls
            // the output: those exceptional factors can leave the window.
            if arriving {
                multiply_dynamic_limbs(&mut self.limbs, significand);
                self.binary_exponent += value_exponent;
            } else {
                divide_dynamic_limbs_exact(&mut self.limbs, significand);
                self.binary_exponent -= value_exponent;
            }
        }
    }

    fn value(&self) -> f64 {
        if self.present == 0 {
            return f64::NAN;
        }
        let magnitude = if self.zeros > 0 {
            0.0
        } else if self.infinities > 0 {
            f64::INFINITY
        } else {
            rounded_f64_from_exact_product(&self.limbs, self.binary_exponent, false)
        };
        if self.negative { -magnitude } else { magnitude }
    }
}

pub fn ts_product(x: &[f64], w: usize) -> Vec<f64> {
    if w >= x.len() {
        // Nothing expires in this query. Keep the exact significand product
        // across prefixes instead of rebuilding it for every output row.
        let mut limbs = vec![1_u64];
        let mut binary_exponent = 0_i64;
        let mut negative = false;
        let mut has_zero = false;
        let mut has_infinite = false;
        let mut output = Vec::with_capacity(x.len());
        for &value in x {
            if value.is_nan() {
                output.push(output.last().copied().unwrap_or(f64::NAN));
                continue;
            }
            negative ^= value.is_sign_negative();
            has_zero |= value == 0.0;
            has_infinite |= value.is_infinite();
            let magnitude = if has_zero {
                // Preserve ts_product's zero precedence even after infinity.
                0.0
            } else if has_infinite {
                f64::INFINITY
            } else {
                let bits = value.abs().to_bits();
                let exponent = ((bits >> 52) & 0x7ff) as i64;
                let fraction = bits & ((1_u64 << 52) - 1);
                let (significand, value_exponent) = if exponent == 0 {
                    (fraction, -1074)
                } else {
                    ((1_u64 << 52) | fraction, exponent - 1023 - 52)
                };
                multiply_dynamic_limbs(&mut limbs, significand);
                binary_exponent += value_exponent;
                rounded_f64_from_exact_product(&limbs, binary_exponent, false)
            };
            output.push(if negative { -magnitude } else { magnitude });
        }
        return output;
    }
    let w = w.max(1);
    let mut product = ExactSlidingProduct {
        limbs: vec![1],
        binary_exponent: 0,
        negative: false,
        present: 0,
        zeros: 0,
        infinities: 0,
    };
    let mut output = Vec::with_capacity(x.len());
    for row in 0..x.len() {
        if row >= w {
            product.update(x[row - w], false);
        }
        product.update(x[row], true);
        output.push(product.value());
    }
    output
}

#[cfg(test)]
pub fn ts_product_sliding_reference(x: &[f64], w: usize) -> Vec<f64> {
    // Retained pre-optimization implementation, used only by genuine-input
    // regression checks to detect changes in window or rounding behavior.
    windowed(x, w, 1, |win| {
        let vals: Vec<f64> = win.iter().copied().filter(|v| !v.is_nan()).collect();
        if vals.is_empty() {
            f64::NAN
        } else if vals.contains(&0.0) {
            // Multiplication order must not turn an exact zero product into
            // `Inf * 0 = NaN` after an earlier finite-factor overflow.
            if vals
                .iter()
                .fold(false, |negative, value| negative ^ value.is_sign_negative())
            {
                -0.0
            } else {
                0.0
            }
        } else {
            finite_product(&vals)
        }
    })
}

enum PairedOlsCoefficient {
    Slope,
    Intercept,
}

fn paired_ols(y: &[f64], x: &[f64], w: usize, coefficient: PairedOlsCoefficient) -> Vec<f64> {
    assert_eq!(
        y.len(),
        x.len(),
        "paired OLS requires identical input lengths"
    );
    assert!(w > 0, "paired OLS requires a positive window");
    assert!(
        y.iter()
            .chain(x)
            .all(|value| value.is_finite() || value.is_nan()),
        "paired OLS private inputs must be finite or Missing"
    );
    let mut moments = ExactDyadicBivariateMoments::default();
    let mut output = Vec::with_capacity(y.len());
    for row in 0..y.len() {
        if y[row].is_finite() && x[row].is_finite() {
            moments.push(
                &finite_binary_integer(x[row]),
                &finite_binary_integer(y[row]),
            );
        }
        if row >= w && y[row - w].is_finite() && x[row - w].is_finite() {
            moments.remove(
                &finite_binary_integer(x[row - w]),
                &finite_binary_integer(y[row - w]),
            );
        }
        if moments.x.count < 2 {
            output.push(f64::NAN);
            continue;
        }
        let denominator = moments.x.centered_numerator();
        if denominator.is_zero() {
            output.push(f64::NAN);
            continue;
        }
        let cross = moments.cross_numerator();
        let value = match coefficient {
            PairedOlsCoefficient::Slope => rounded_f64_from_big_ratio(&cross, &denominator, 0),
            PairedOlsCoefficient::Intercept => {
                // Round the complete intercept once, independently of slope overflow.
                let numerator =
                    &moments.y.sum * BigInt::from(denominator.clone()) - cross * &moments.x.sum;
                let denominator = BigUint::from(moments.x.count) * denominator;
                rounded_f64_from_big_ratio(&numerator, &denominator, -1074)
            }
        };
        output.push(value);
    }
    output
}

pub fn ts_ols_slope(y: &[f64], x: &[f64], w: usize) -> Vec<f64> {
    paired_ols(y, x, w, PairedOlsCoefficient::Slope)
}

pub fn ts_ols_intercept(y: &[f64], x: &[f64], w: usize) -> Vec<f64> {
    paired_ols(y, x, w, PairedOlsCoefficient::Intercept)
}

#[derive(Clone, Copy)]
pub enum CsOlsOutput {
    Slope,
    Intercept,
    Fitted,
    Residual,
}

/// Current paired OLS, rounding only the requested complete output (CR-108).
pub fn cs_paired_ols(y: &[f64], x: &[f64], selected: CsOlsOutput) -> Vec<f64> {
    assert_eq!(
        y.len(),
        x.len(),
        "paired OLS requires identical input lengths"
    );
    assert!(
        y.iter().chain(x).all(|v| v.is_finite() || v.is_nan()),
        "paired OLS private inputs must be finite or Missing"
    );
    let mut moments = ExactDyadicBivariateMoments::default();
    for (&y, &x) in y.iter().zip(x) {
        if y.is_finite() && x.is_finite() {
            moments.push(&finite_binary_integer(x), &finite_binary_integer(y));
        }
    }
    if moments.x.count < 2 {
        return vec![f64::NAN; y.len()];
    }
    let denominator = moments.x.centered_numerator();
    if denominator.is_zero() {
        return vec![f64::NAN; y.len()];
    }
    let cross = moments.cross_numerator();
    if matches!(selected, CsOlsOutput::Slope) {
        return vec![rounded_f64_from_big_ratio(&cross, &denominator, 0); y.len()];
    }
    let intercept_numerator =
        &moments.y.sum * BigInt::from(denominator.clone()) - &cross * &moments.x.sum;
    let count = BigUint::from(moments.x.count);
    let denominator = count * denominator;
    if matches!(selected, CsOlsOutput::Intercept) {
        return vec![
            rounded_f64_from_big_ratio(&intercept_numerator, &denominator, -1074);
            y.len()
        ];
    }
    let slope_numerator = BigInt::from(moments.x.count) * cross;
    let response_multiplier = BigInt::from(denominator.clone());
    y.iter()
        .zip(x)
        .map(|(&y, &x)| {
            if !x.is_finite() || (matches!(selected, CsOlsOutput::Residual) && !y.is_finite()) {
                return f64::NAN;
            }
            let fitted_numerator =
                &intercept_numerator + &slope_numerator * finite_binary_integer(x);
            let numerator = if matches!(selected, CsOlsOutput::Residual) {
                &response_multiplier * finite_binary_integer(y) - fitted_numerator
            } else {
                fitted_numerator
            };
            rounded_f64_from_big_ratio(&numerator, &denominator, -1074)
        })
        .collect()
}

pub fn ts_cov(x: &[f64], y: &[f64], w: usize) -> Vec<f64> {
    let w = w.max(1);
    let n = x.len().min(y.len());
    if x[..n]
        .iter()
        .zip(&y[..n])
        .all(|(x, y)| x.is_nan() || y.is_nan() || (x.is_finite() && y.is_finite()))
    {
        return super::fast_rolling::certified_rolling_bivariate(&x[..n], &y[..n], w, false);
    }
    (0..n)
        .map(|i| {
            let start = i + 1 - w.min(i + 1);
            let xs = &x[start..=i];
            let ys = &y[start..=i];
            let mut px = Vec::new();
            let mut py = Vec::new();
            for j in 0..xs.len() {
                if !xs[j].is_nan() && !ys[j].is_nan() {
                    px.push(xs[j]);
                    py.push(ys[j]);
                }
            }
            if px.len() < 2 {
                f64::NAN
            } else if px.iter().all(|value| value.is_finite())
                && py.iter().all(|value| value.is_finite())
            {
                let mut moments = ExactDyadicBivariateMoments::default();
                for (x, y) in px.iter().zip(&py) {
                    moments.push(&finite_binary_integer(*x), &finite_binary_integer(*y));
                }
                let count = BigUint::from(px.len());
                let denominator = &count * BigUint::from(px.len() - 1);
                rounded_f64_from_big_ratio(&moments.cross_numerator(), &denominator, -2148)
            } else {
                // Covariance is translation invariant. Always center before
                // scaling: a finite raw Welford result can still be badly
                // rounded when a large common offset hides the deviations.
                let (normalized_x, difference_x, coordinate_x) = normalized_centered(&px);
                let (normalized_y, difference_y, coordinate_y) = normalized_centered(&py);
                if difference_x == 0.0 || difference_y == 0.0 {
                    return 0.0;
                }
                let normalized = sample_covariance(&normalized_x, &normalized_y);
                if normalized == 0.0 {
                    0.0
                } else {
                    finite_product(&[
                        normalized,
                        difference_x,
                        coordinate_x,
                        difference_y,
                        coordinate_y,
                    ])
                }
            }
        })
        .collect()
}
pub fn ts_corr(x: &[f64], y: &[f64], w: usize) -> Vec<f64> {
    let w = w.max(1);
    let n = x.len().min(y.len());
    if x[..n]
        .iter()
        .zip(&y[..n])
        .all(|(x, y)| x.is_nan() || y.is_nan() || (x.is_finite() && y.is_finite()))
    {
        return super::fast_rolling::certified_rolling_bivariate(&x[..n], &y[..n], w, true);
    }
    (0..n)
        .map(|i| {
            let start = i + 1 - w.min(i + 1);
            let mut px = Vec::new();
            let mut py = Vec::new();
            for j in start..=i {
                if !x[j].is_nan() && !y[j].is_nan() {
                    px.push(x[j]);
                    py.push(y[j]);
                }
            }
            if px.len() < 2 {
                return f64::NAN;
            }
            if px.iter().all(|value| value.is_finite()) && py.iter().all(|value| value.is_finite())
            {
                let mut moments = ExactDyadicBivariateMoments::default();
                for (x, y) in px.iter().zip(&py) {
                    moments.push(&finite_binary_integer(*x), &finite_binary_integer(*y));
                }
                let dispersion_x = moments.x.centered_numerator();
                let dispersion_y = moments.y.centered_numerator();
                if dispersion_x.is_zero() || dispersion_y.is_zero() {
                    return f64::NAN;
                }
                let cross = moments.cross_numerator();
                if cross.is_zero() {
                    return 0.0;
                }
                let numerator = cross.magnitude() * cross.magnitude();
                let denominator = dispersion_x * dispersion_y;
                return rounded_f64_from_big_sqrt_ratio(
                    &numerator,
                    &denominator,
                    0,
                    cross.is_negative(),
                );
            }
            let (normalized_x, difference_x, _) = normalized_centered(&px);
            let (normalized_y, difference_y, _) = normalized_centered(&py);
            if difference_x == 0.0 || difference_y == 0.0 {
                return f64::NAN;
            }
            let mx = nanmean(&normalized_x);
            let my = nanmean(&normalized_y);
            let mut sxy = 0.0;
            let mut sxx = 0.0;
            let mut syy = 0.0;
            for (a, b) in normalized_x.iter().zip(&normalized_y) {
                let dx = a - mx;
                let dy = b - my;
                sxy += dx * dy;
                sxx += dx * dx;
                syy += dy * dy;
            }
            let den = sxx.sqrt() * syy.sqrt();
            if den == 0.0 {
                f64::NAN
            } else {
                let corr = sxy / den;
                if (corr.abs() - 1.0).abs() <= 4.0 * f64::EPSILON {
                    corr.signum()
                } else {
                    corr.clamp(-1.0, 1.0)
                }
            }
        })
        .collect()
}
/// Select inclusive descending-score prefixes by exact binary64 mass, then
/// return endpoint membership or an oldest-first rounded payload sum (A-25).
pub fn ts_mass_selection(
    score: &[f64],
    mass: &[f64],
    payload: Option<&[f64]>,
    window: usize,
    numerator: usize,
    denominator: usize,
) -> Vec<f64> {
    let mut result = vec![f64::NAN; score.len()];
    if window > score.len() {
        return result;
    }
    for end in window - 1..score.len() {
        let start = end + 1 - window;
        let scores = &score[start..=end];
        let masses = &mass[start..=end];
        let values = payload.map(|values| &values[start..=end]);
        if scores.iter().any(|value| !value.is_finite())
            || masses
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
            || values.is_some_and(|values| values.iter().any(|value| !value.is_finite()))
        {
            continue;
        }
        let exact: Vec<_> = masses
            .iter()
            .map(|value| finite_binary_integer(*value))
            .collect();
        let total: BigInt = exact.iter().sum();
        let cutoff = total * numerator;
        let mut order: Vec<_> = (0..window).collect();
        order.sort_by(|&left, &right| {
            scores[right]
                .partial_cmp(&scores[left])
                .unwrap_or_else(|| scores[right].total_cmp(&scores[left]))
        });
        let mut prefix = BigInt::zero();
        let mut selected = vec![false; window];
        for index in order {
            prefix += &exact[index];
            selected[index] = &prefix * denominator <= cutoff;
        }
        result[end] = match values {
            Some(values) => values.iter().zip(selected).fold(0.0, |sum, (value, keep)| {
                sum + if keep { *value } else { 0.0 }
            }),
            None => bool01(selected[window - 1]),
        };
    }
    result
}

pub fn ts_quantile(x: &[f64], w: usize, q: f64) -> Vec<f64> {
    windowed(x, w, 1, |win| nanquantile(win, q))
}
/// OLS slope / R² / current residual on window-relative time index.
pub fn ts_regression(x: &[f64], w: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let w = w.max(1);
    let n = x.len();
    let mut slope = vec![f64::NAN; n];
    let mut rsq = vec![f64::NAN; n];
    let mut resi = vec![f64::NAN; n];
    if x.iter().all(|value| value.is_nan() || value.is_finite()) {
        let encoded = x
            .iter()
            .map(|value| (!value.is_nan()).then(|| finite_binary_integer(*value)))
            .collect::<Vec<_>>();
        let mut moments = ExactDyadicBivariateMoments::default();
        for i in 0..n {
            if let Some(value) = &encoded[i] {
                moments.push(&BigInt::from(i), value);
            }
            if i >= w
                && let Some(value) = &encoded[i - w]
            {
                moments.remove(&BigInt::from(i - w), value);
            }
            if moments.y.count < 2 {
                continue;
            }
            let dispersion_time = moments.x.centered_numerator();
            if dispersion_time.is_zero() {
                continue;
            }
            let dispersion_response = moments.y.centered_numerator();
            let cross = moments.cross_numerator();
            slope[i] = rounded_f64_from_big_ratio(&cross, &dispersion_time, -1074);
            if !dispersion_response.is_zero() {
                let r_squared_numerator =
                    BigInt::from_biguint(Sign::Plus, cross.magnitude() * cross.magnitude());
                let r_squared_denominator = &dispersion_time * &dispersion_response;
                rsq[i] =
                    rounded_f64_from_big_ratio(&r_squared_numerator, &r_squared_denominator, 0);
            }
            if let Some(current) = &encoded[i] {
                let count = BigUint::from(moments.y.count);
                let count_integer = BigInt::from(moments.y.count);
                let dispersion_time_integer =
                    BigInt::from_biguint(Sign::Plus, dispersion_time.clone());
                let centered_current_time = &count_integer * BigInt::from(i) - &moments.x.sum;
                let residual_numerator = &count_integer * &dispersion_time_integer * current
                    - &dispersion_time_integer * &moments.y.sum
                    - &cross * centered_current_time;
                let residual_denominator = count * dispersion_time;
                resi[i] =
                    rounded_f64_from_big_ratio(&residual_numerator, &residual_denominator, -1074);
            }
        }
        return (slope, rsq, resi);
    }
    for i in 0..n {
        let start = i + 1 - w.min(i + 1);
        let win = &x[start..=i];
        let m = win.len();
        let mut xs = Vec::new();
        let mut positions = Vec::new();
        let mut ys = Vec::new();
        for (j, v) in win.iter().enumerate() {
            if !v.is_nan() {
                xs.push(j as f64);
                positions.push(j);
                ys.push(*v);
            }
        }
        if ys.len() < 2 {
            continue;
        }
        if ys.iter().all(|value| value.is_finite()) {
            let mut moments = ExactDyadicBivariateMoments::default();
            for (position, value) in positions.iter().zip(&ys) {
                moments.push(&BigInt::from(*position), &finite_binary_integer(*value));
            }
            let dispersion_time = moments.x.centered_numerator();
            if dispersion_time.is_zero() {
                continue;
            }
            let dispersion_response = moments.y.centered_numerator();
            let cross = moments.cross_numerator();
            slope[i] = rounded_f64_from_big_ratio(&cross, &dispersion_time, -1074);
            if !dispersion_response.is_zero() {
                let r_squared_numerator =
                    BigInt::from_biguint(Sign::Plus, cross.magnitude() * cross.magnitude());
                let r_squared_denominator = &dispersion_time * &dispersion_response;
                rsq[i] =
                    rounded_f64_from_big_ratio(&r_squared_numerator, &r_squared_denominator, 0);
            }
            if !win[m - 1].is_nan() {
                let count = BigUint::from(ys.len());
                let count_integer = BigInt::from(ys.len());
                let dispersion_time_integer =
                    BigInt::from_biguint(Sign::Plus, dispersion_time.clone());
                let current = finite_binary_integer(win[m - 1]);
                let centered_current_time = &count_integer * BigInt::from(m - 1) - &moments.x.sum;
                let residual_numerator = &count_integer * &dispersion_time_integer * current
                    - &dispersion_time_integer * &moments.y.sum
                    - &cross * centered_current_time;
                let residual_denominator = count * dispersion_time;
                resi[i] =
                    rounded_f64_from_big_ratio(&residual_numerator, &residual_denominator, -1074);
            }
            continue;
        }
        let mx = xs.iter().sum::<f64>() / xs.len() as f64;
        let calculate = |values: &[f64]| {
            let my = values.iter().sum::<f64>() / values.len() as f64;
            let mut sxy = 0.0;
            let mut sxx = 0.0;
            for (a, b) in xs.iter().zip(values) {
                sxy += (a - mx) * (b - my);
                sxx += (a - mx) * (a - mx);
            }
            if sxx == 0.0 {
                return None;
            }
            let beta = sxy / sxx;
            let alpha = my - beta * mx;
            let sst = values
                .iter()
                .map(|value| (value - my) * (value - my))
                .sum::<f64>();
            let sse = xs
                .iter()
                .zip(values)
                .map(|(j, value)| {
                    let error = value - (alpha + beta * j);
                    error * error
                })
                .sum::<f64>();
            Some((beta, alpha, sst, sse))
        };

        // OLS with an intercept is translation invariant in the response and
        // homogeneous under response scaling. Always calculate in centered
        // coordinates: finite raw arithmetic can still corrupt R²/residuals
        // when a large common offset hides the response deviations.
        let (normalized, difference_scale, coordinate_scale) = normalized_centered(&ys);
        let (beta, alpha, sst, sse, current, response_scale) = if difference_scale == 0.0 {
            (0.0, 0.0, 0.0, 0.0, 0.0, None)
        } else {
            let Some((beta, alpha, sst, sse)) = calculate(&normalized) else {
                continue;
            };
            (
                beta,
                alpha,
                sst,
                sse,
                normalized[normalized.len() - 1],
                Some((difference_scale, coordinate_scale)),
            )
        };

        slope[i] = response_scale.map_or(beta, |(difference_scale, coordinate_scale)| {
            if beta == 0.0 {
                0.0
            } else {
                finite_product(&[beta, difference_scale, coordinate_scale])
            }
        });
        if sst > 0.0 {
            rsq[i] = 1.0 - sse / sst;
        }
        if !win[m - 1].is_nan() {
            let cur = (m - 1) as f64;
            let residual = current - (alpha + beta * cur);
            resi[i] = response_scale.map_or(residual, |(difference_scale, coordinate_scale)| {
                if residual == 0.0 {
                    0.0
                } else {
                    finite_product(&[residual, difference_scale, coordinate_scale])
                }
            });
        }
    }
    (slope, rsq, resi)
}
pub fn ts_decay_linear(x: &[f64], w: usize) -> Vec<f64> {
    windowed(x, w, 1, |win| {
        let m = win.len();
        let mut weighted = Vec::with_capacity(m);
        for (j, v) in win.iter().enumerate() {
            if v.is_nan() {
                continue;
            }
            // A partial leading window occupies the newest `m` positions of
            // the declared length-w window, so current-period weight remains
            // exactly w instead of being silently renormalized to m.
            let Ok(weight) = u64::try_from(w - (m - 1 - j)) else {
                return f64::NAN;
            };
            weighted.push((*v, weight));
        }
        if weighted.is_empty() {
            return f64::NAN;
        }
        if weighted.iter().any(|(value, _)| !value.is_finite()) {
            let numerator = weighted
                .iter()
                .map(|(value, weight)| *value * *weight as f64)
                .sum::<f64>();
            let denominator = weighted
                .iter()
                .map(|(_, weight)| *weight as f64)
                .sum::<f64>();
            return numerator / denominator;
        }
        exact_finite_weighted_mean(&weighted)
    })
}
pub fn sma(x: &[f64], w: usize, alpha: f64) -> Vec<f64> {
    sma_with_min_samples(x, w, alpha, 1)
}

pub fn sma_with_min_samples(x: &[f64], w: usize, alpha: f64, min_samples: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 {
        return out;
    }
    let min_n = min_samples.max(1);
    let a = alpha;
    let mut s = f64::NAN;
    let mut seen = 0usize;
    for i in 0..n {
        if x[i].is_nan() {
            out[i] = f64::NAN;
        } else {
            seen += 1;
            s = if s.is_nan() {
                x[i]
            } else if a.is_finite() && x[i].is_finite() && s.is_finite() {
                exact_sma_step(a, x[i], s)
            } else {
                a * x[i] + (1.0 - a) * s
            };
            out[i] = if seen >= min_n { s } else { f64::NAN };
        }
    }
    let _ = w;
    out
}

/// Standard exponential moving average (`alpha = 2 / (span + 1)`, `adjust=False`,
/// skipping NaNs without resetting state), emitting `NaN` until `min_samples`
/// finite observations have been seen.
pub fn ema(x: &[f64], span: usize, min_samples: usize) -> Vec<f64> {
    let alpha = 2.0 / (span.max(1) as f64 + 1.0);
    sma_with_min_samples(x, span, alpha, min_samples)
}

/// Strictly causal per-instrument forward fill carrying the latest finite
/// observation forward, optionally bounded to at most `limit` consecutive
/// missing sessions.
pub fn ffill(x: &[f64], limit: Option<usize>) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    let mut last: Option<f64> = None;
    let mut gap = 0usize;
    for i in 0..n {
        if x[i].is_finite() {
            last = Some(x[i]);
            gap = 0;
            out[i] = x[i];
        } else if let Some(val) = last {
            gap += 1;
            if limit.is_none_or(|lim| gap <= lim) {
                out[i] = val;
            }
        }
    }
    out
}

/// Centered Float64 rolling OLS slope `cov(x, y) / var(x)` strictly over
/// joint finite `(x, y)` pairs in the trailing `w`-session window.
/// Returns `NaN` when joint count `< max(2, min_samples)` or `sxx <= 1e-18`.
pub fn ts_regbeta(y: &[f64], x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = y.len().min(x.len());
    let w = w.max(1);
    let min_n = min_samples.max(2);
    let mut out = vec![f64::NAN; n];
    for i in 0..n {
        let start = i + 1 - w.min(i + 1);
        let mut cnt = 0usize;
        let mut sum_x = 0.0_f64;
        let mut sum_y = 0.0_f64;
        for j in start..=i {
            let xj = x[j];
            let yj = y[j];
            if xj.is_finite() && yj.is_finite() {
                cnt += 1;
                sum_x += xj;
                sum_y += yj;
            }
        }
        if cnt < min_n {
            continue;
        }
        let inv_n = 1.0 / (cnt as f64);
        let mx = sum_x * inv_n;
        let my = sum_y * inv_n;
        let mut sxx = 0.0_f64;
        let mut sxy = 0.0_f64;
        for j in start..=i {
            let xj = x[j];
            let yj = y[j];
            if xj.is_finite() && yj.is_finite() {
                let dx = xj - mx;
                let dy = yj - my;
                sxx += dx * dx;
                sxy += dx * dy;
            }
        }
        if sxx > 1e-18 {
            let beta = sxy / sxx;
            if beta.is_finite() {
                out[i] = beta;
            }
        }
    }
    out
}

/// Centered unbiased Fisher-Pearson rolling sample skewness matching
/// `pandas.Series.rolling(w, min_periods).skew()`.
pub fn ts_skew(x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = x.len();
    let w = w.max(1);
    let min_n = min_samples.max(3);
    let mut out = vec![f64::NAN; n];
    for i in 0..n {
        let start = i + 1 - w.min(i + 1);
        let mut cnt = 0usize;
        let mut sum = 0.0_f64;
        for &v in &x[start..=i] {
            if v.is_finite() {
                cnt += 1;
                sum += v;
            }
        }
        if cnt < min_n {
            continue;
        }
        let nf = cnt as f64;
        let mean = sum / nf;
        let mut m2 = 0.0_f64;
        let mut m3 = 0.0_f64;
        for &v in &x[start..=i] {
            if v.is_finite() {
                let d = v - mean;
                let d2 = d * d;
                m2 += d2;
                m3 += d2 * d;
            }
        }
        if m2 > 1e-24 {
            let g1 = m3 / m2.powf(1.5);
            let val = (nf * (nf - 1.0).sqrt() / (nf - 2.0)) * g1;
            if val.is_finite() {
                out[i] = val;
            }
        }
    }
    out
}

/// Centered unbiased Fisher rolling excess kurtosis matching
/// `pandas.Series.rolling(w, min_periods).kurt()`.
pub fn ts_kurt(x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = x.len();
    let w = w.max(1);
    let min_n = min_samples.max(4);
    let mut out = vec![f64::NAN; n];
    for i in 0..n {
        let start = i + 1 - w.min(i + 1);
        let mut cnt = 0usize;
        let mut sum = 0.0_f64;
        for &v in &x[start..=i] {
            if v.is_finite() {
                cnt += 1;
                sum += v;
            }
        }
        if cnt < min_n {
            continue;
        }
        let nf = cnt as f64;
        let mean = sum / nf;
        let mut m2 = 0.0_f64;
        let mut m4 = 0.0_f64;
        for &v in &x[start..=i] {
            if v.is_finite() {
                let d = v - mean;
                let d2 = d * d;
                m2 += d2;
                m4 += d2 * d2;
            }
        }
        if m2 > 1e-24 {
            let denom = (nf - 2.0) * (nf - 3.0);
            let term1 = ((nf + 1.0) * nf * (nf - 1.0) / denom) * (m4 / (m2 * m2));
            let term2 = 3.0 * (nf - 1.0) * (nf - 1.0) / denom;
            let val = term1 - term2;
            if val.is_finite() {
                out[i] = val;
            }
        }
    }
    out
}

/// Per-date cross-sectional OLS residual with intercept over joint-finite rows
/// using centered Householder QR (exact `< 1e-12`, rank-deficiency safe).
pub fn cs_regresi_f64(y: &[f64], xs: &[&[f64]], min_obs: Option<usize>) -> Vec<f64> {
    let n = y.len();
    let k = xs.len();
    let mut out = vec![f64::NAN; n];
    if k == 0 || n == 0 {
        return out;
    }
    let min_n = min_obs.unwrap_or(k + 2).max(k + 2);
    let eligible: Vec<usize> = (0..n)
        .filter(|&i| y[i].is_finite() && xs.iter().all(|x| x[i].is_finite()))
        .collect();
    let m = eligible.len();
    if m < min_n {
        return out;
    }
    // Center y and each covariate column (FWL projection of the intercept) so
    // the design matrix is well-conditioned even for large-level covariates like `conv_val^2`.
    let mf = m as f64;
    let y_mean = eligible.iter().map(|&i| y[i]).sum::<f64>() / mf;
    let mut yc: Vec<f64> = eligible.iter().map(|&i| y[i] - y_mean).collect();
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    for &x in xs {
        let xm = eligible.iter().map(|&i| x[i]).sum::<f64>() / mf;
        let col: Vec<f64> = eligible.iter().map(|&i| x[i] - xm).collect();
        cols.push(col);
    }
    // Column-scale for numerical stability, then Modified Gram-Schmidt with
    // re-orthogonalization (equivalent accuracy to Householder QR, O(m * k^2)).
    let mut q: Vec<Vec<f64>> = Vec::with_capacity(k);
    for mut v in cols {
        let orig_norm2: f64 = v.iter().map(|&a| a * a).sum();
        if !(orig_norm2.is_finite() && orig_norm2 > 1e-24) {
            return out;
        }
        // Two passes of MGS for machine-precision orthogonality.
        for _ in 0..2 {
            for qj in &q {
                let dot: f64 = v.iter().zip(qj).map(|(&a, &b)| a * b).sum();
                for (a, &b) in v.iter_mut().zip(qj) {
                    *a -= dot * b;
                }
            }
        }
        let norm2: f64 = v.iter().map(|&a| a * a).sum();
        if !(norm2.is_finite() && norm2 > 1e-18 * orig_norm2) {
            // Rank-deficient covariate matrix -> emit NaN for the cross-section.
            return out;
        }
        let inv_norm = 1.0 / norm2.sqrt();
        for a in &mut v {
            *a *= inv_norm;
        }
        q.push(v);
    }
    // Project yc onto orthogonal complement of span(Q).
    for _ in 0..2 {
        for qj in &q {
            let dot: f64 = yc.iter().zip(qj).map(|(&a, &b)| a * b).sum();
            for (a, &b) in yc.iter_mut().zip(qj) {
                *a -= dot * b;
            }
        }
    }
    for (idx, &row) in eligible.iter().enumerate() {
        let r = yc[idx];
        if r.is_finite() {
            out[row] = r;
        }
    }
    out
}

/// Standard normal inverse CDF (`scipy.special.ndtri`) via Acklam rational
/// approximation + one Halley refinement step (`|err| < 1e-15`).
pub fn norm_ppf(p: f64) -> f64 {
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
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

    if !p.is_finite() {
        return f64::NAN;
    }
    let p = p.clamp(1e-15, 1.0 - 1e-15);
    let z = if p < P_LOW {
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
    // Single Halley refinement step for full IEEE-754 double precision (< 1e-15 vs scipy.special.ndtri).
    let cdf = alfars_finmath::norm_cdf(z);
    let pdf = INV_SQRT_2PI * (-0.5 * z * z).exp();
    if pdf > 0.0 {
        let u = (cdf - p) / pdf;
        z - u / (1.0 + 0.5 * z * u)
    } else {
        z
    }
}

/// Per-date cross-sectional Van der Waerden / Blom Rank-Gauss:
/// `ndtri((avg_rank - 0.5) / N)` where `avg_rank` is 1-based average rank.
pub fn cs_rank_gauss(panel: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows = panel.first().map(|s| s.len()).unwrap_or(0);
    let n_instr = panel.len();
    let mut out = vec![vec![f64::NAN; rows]; n_instr];
    for r in 0..rows {
        let mut order: Vec<(f64, usize)> = Vec::with_capacity(n_instr);
        for (i, col) in panel.iter().enumerate() {
            let v = col[r];
            if v.is_finite() {
                order.push((if v == 0.0 { 0.0 } else { v }, i));
            }
        }
        let m = order.len();
        if m == 0 {
            continue;
        }
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        let denom = m as f64;
        let mut i = 0usize;
        while i < m {
            let mut j = i + 1;
            while j < m && order[j].0.to_bits() == order[i].0.to_bits() {
                j += 1;
            }
            // 0-based avg_rank = 0.5 * (i + j - 1); (1-based avg_rank - 0.5) / m = (0-based avg_rank + 0.5) / m
            let p = (0.5 * ((i + j) as f64)) / denom;
            let z = norm_ppf(p);
            for &(_, asset) in &order[i..j] {
                out[asset][r] = z;
            }
            i = j;
        }
    }
    out
}

/// Linear-interpolated quantile on a pre-sorted non-empty slice (matching `numpy.quantile`).
fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    debug_assert!(n > 0);
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Per-date cross-sectional empirical quantile winsorization `[q(lo), q(hi)]`.
pub fn cs_winsorize_q(panel: &[Vec<f64>], lo_q: f64, hi_q: f64) -> Vec<Vec<f64>> {
    let rows = panel.first().map(|s| s.len()).unwrap_or(0);
    let n_instr = panel.len();
    let mut out = vec![vec![f64::NAN; rows]; n_instr];
    if !lo_q.is_finite()
        || !hi_q.is_finite()
        || !(0.0..=1.0).contains(&lo_q)
        || !(0.0..=1.0).contains(&hi_q)
        || lo_q >= hi_q
    {
        return out;
    }
    for r in 0..rows {
        let mut valid: Vec<f64> = Vec::with_capacity(n_instr);
        for col in panel {
            let v = col[r];
            if v.is_finite() {
                valid.push(v);
            }
        }
        if valid.is_empty() {
            continue;
        }
        valid.sort_by(f64::total_cmp);
        let lo = sorted_quantile(&valid, lo_q);
        let hi = sorted_quantile(&valid, hi_q);
        for (i, col) in panel.iter().enumerate() {
            let v = col[r];
            if v.is_finite() {
                out[i][r] = v.clamp(lo, hi);
            }
        }
    }
    out
}

/// Per-date cross-sectional scaled-MAD winsorization `[median - k * 1.4826 * MAD, median + k * 1.4826 * MAD]`.
pub fn cs_winsorize_mad(panel: &[Vec<f64>], k: f64) -> Vec<Vec<f64>> {
    const MAD_NORMAL_SCALE: f64 = 1.4826;
    let rows = panel.first().map(|s| s.len()).unwrap_or(0);
    let n_instr = panel.len();
    let mut out = vec![vec![f64::NAN; rows]; n_instr];
    if !k.is_finite() || k < 0.0 {
        return out;
    }
    for r in 0..rows {
        let mut valid: Vec<f64> = Vec::with_capacity(n_instr);
        for col in panel {
            let v = col[r];
            if v.is_finite() {
                valid.push(v);
            }
        }
        if valid.is_empty() {
            continue;
        }
        valid.sort_by(f64::total_cmp);
        let med = sorted_quantile(&valid, 0.5);
        let mut abs_dev: Vec<f64> = valid.iter().map(|&x| (x - med).abs()).collect();
        abs_dev.sort_by(f64::total_cmp);
        let mad = sorted_quantile(&abs_dev, 0.5);
        let half = k * MAD_NORMAL_SCALE * mad;
        let lo = med - half;
        let hi = med + half;
        for (i, col) in panel.iter().enumerate() {
            let v = col[r];
            if v.is_finite() {
                out[i][r] = if mad > 0.0 { v.clamp(lo, hi) } else { v };
            }
        }
    }
    out
}

/// Per-date cross-sectional demeaning `x - cs_mean(x)`.
pub fn cs_demean(panel: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows = panel.first().map(|s| s.len()).unwrap_or(0);
    let n_instr = panel.len();
    let mut out = vec![vec![f64::NAN; rows]; n_instr];
    for r in 0..rows {
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for col in panel {
            let v = col[r];
            if v.is_finite() {
                sum += v;
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let mean = sum / (count as f64);
        for (i, col) in panel.iter().enumerate() {
            let v = col[r];
            if v.is_finite() {
                out[i][r] = v - mean;
            }
        }
    }
    out
}

/// Per-date cross-sectional multi-covariate OLS/FWL residual of `y` on `[1, x1, ..., xk]`.
/// Skips zero-variance / collinear covariates gracefully instead of failing the cross-section.
pub fn cs_neutralize_f64(y: &[f64], xs: &[&[f64]]) -> Vec<f64> {
    let n = y.len();
    let k = xs.len();
    let mut out = vec![f64::NAN; n];
    if k == 0 || n == 0 {
        return out;
    }
    let eligible: Vec<usize> = (0..n)
        .filter(|&i| y[i].is_finite() && xs.iter().all(|x| x[i].is_finite()))
        .collect();
    let m = eligible.len();
    if m < 2 {
        return out;
    }
    let mf = m as f64;
    let y_mean = eligible.iter().map(|&i| y[i]).sum::<f64>() / mf;
    let mut yc: Vec<f64> = eligible.iter().map(|&i| y[i] - y_mean).collect();
    let mut q: Vec<Vec<f64>> = Vec::with_capacity(k);
    for &x in xs {
        let xm = eligible.iter().map(|&i| x[i]).sum::<f64>() / mf;
        let mut v: Vec<f64> = eligible.iter().map(|&i| x[i] - xm).collect();
        let orig_norm2: f64 = v.iter().map(|&a| a * a).sum();
        if !(orig_norm2.is_finite() && orig_norm2 > 1e-24) {
            continue;
        }
        for _ in 0..2 {
            for qj in &q {
                let dot: f64 = v.iter().zip(qj).map(|(&a, &b)| a * b).sum();
                for (a, &b) in v.iter_mut().zip(qj) {
                    *a -= dot * b;
                }
            }
        }
        let norm2: f64 = v.iter().map(|&a| a * a).sum();
        if !(norm2.is_finite() && norm2 > 1e-18 * orig_norm2.max(1.0)) {
            continue;
        }
        let inv_norm = 1.0 / norm2.sqrt();
        for a in &mut v {
            *a *= inv_norm;
        }
        q.push(v);
    }
    if m <= q.len() + 1 {
        // Zero degrees of freedom -> exact 0 residuals on eligible assets.
        for &row in &eligible {
            out[row] = 0.0;
        }
        return out;
    }
    for _ in 0..2 {
        for qj in &q {
            let dot: f64 = yc.iter().zip(qj).map(|(&a, &b)| a * b).sum();
            for (a, &b) in yc.iter_mut().zip(qj) {
                *a -= dot * b;
            }
        }
    }
    for (idx, &row) in eligible.iter().enumerate() {
        let r = yc[idx];
        if r.is_finite() {
            out[row] = r;
        }
    }
    out
}

/// Source EWM profile (A-22): each named operation rounds separately.
/// Do not fuse products, shortcut alpha endpoints, or reuse the old SMA kernel.
pub fn source_ewm_mean(
    x: &[f64],
    supplied_alpha: f64,
) -> Result<Vec<f64>, super::error::FactorError> {
    use super::error::FactorError;
    if !supplied_alpha.is_finite() || supplied_alpha <= 0.0 || supplied_alpha > 1.0 {
        return Err(FactorError::ContractViolation {
            detail: "operator 'ts_ewm_mean' alpha must be finite and in (0,1]".into(),
        });
    }
    let complement = 1.0 - supplied_alpha;
    let com = complement / supplied_alpha;
    // Tiny valid alpha may overflow these private coefficients to +Inf.
    let one_plus_com = 1.0 + com;
    let effective_alpha = 1.0 / one_plus_com;
    let old_factor = 1.0 - effective_alpha;
    let mut old_weight = 1.0;
    let mut new_weight = effective_alpha;
    let mut weighted = f64::NAN;
    let mut output = Vec::with_capacity(x.len());
    for (row, current) in x.iter().copied().enumerate() {
        let finite = |value: f64, stage: &str| {
            if value.is_finite() {
                Ok(value)
            } else {
                Err(FactorError::Numerical {
                    detail: format!("operator 'ts_ewm_mean' nonfinite {stage} at row {row}"),
                })
            }
        };
        if current.is_infinite() {
            return Err(FactorError::Numerical {
                detail: format!("operator 'ts_ewm_mean' nonfinite observation at row {row}"),
            });
        }
        if !weighted.is_nan() {
            old_weight = finite(old_weight * old_factor, "weight decay")?;
            if !current.is_nan() {
                if weighted != current {
                    if com == 1.0 {
                        new_weight = finite(1.0 - old_weight, "new weight")?;
                    }
                    let old_product = finite(old_weight * weighted, "old product")?;
                    let new_product = finite(new_weight * current, "new product")?;
                    let numerator = finite(old_product + new_product, "numerator")?;
                    let denominator = finite(old_weight + new_weight, "denominator")?;
                    weighted = finite(numerator / denominator, "quotient")?;
                }
                old_weight = 1.0;
            }
        } else if !current.is_nan() {
            weighted = current;
        }
        output.push(weighted);
    }
    Ok(output)
}

pub fn cumulative_sum(x: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; x.len()];
    let mut state = None;
    for (index, value) in x.iter().copied().enumerate() {
        if value.is_nan() {
            continue;
        }
        let next = state.map_or(value, |prior| prior + value);
        state = Some(next);
        out[index] = next;
    }
    out
}

// ---------------------------------------------------------------------------
// cs family (cross-section = one value per instrument at a fixed row)
// ---------------------------------------------------------------------------

fn cs_values(panel: &[Vec<f64>], row: usize) -> Vec<f64> {
    panel.iter().map(|s| s[row]).collect()
}

pub fn cs_rank(panel: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows = panel.first().map(|s| s.len()).unwrap_or(0);
    let n_instr = panel.len();
    let mut out = vec![vec![f64::NAN; rows]; n_instr];
    let mut ordered: Vec<(f64, usize)> = Vec::with_capacity(n_instr);
    for r in 0..rows {
        ordered.clear();
        for (i, col) in panel.iter().enumerate() {
            let v = col[r];
            if !v.is_nan() {
                ordered.push((v, i));
            }
        }
        let n = ordered.len();
        if n == 0 {
            continue;
        }
        if n == 1 {
            out[ordered[0].1][r] = 0.5;
            continue;
        }
        ordered.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .expect("cs_rank excludes NaN before sorting")
        });
        let denom = (n - 1) as f64;
        let mut start = 0;
        while start < n {
            let mut end = start + 1;
            while end < n && ordered[end].0 == ordered[start].0 {
                end += 1;
            }
            let less = start as f64;
            let equal = (end - start) as f64;
            let avg = less + (equal + 1.0) / 2.0;
            let rank = (avg - 1.0) / denom;
            for &(_, col) in &ordered[start..end] {
                out[col][r] = rank;
            }
            start = end;
        }
    }
    out
}

/// Average-tie cross-sectional percentile rank `rank_avg / N in (0, 1]` (AF-031),
/// matching Polars `rank(method="average") / count()` and Pandas `rank(pct=True)`.
/// Returns `1.0` when `N == 1` and `NaN` on missing cells.
pub fn cs_rank_pct(panel: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows = panel.first().map(|s| s.len()).unwrap_or(0);
    let n_instr = panel.len();
    let mut out = vec![vec![f64::NAN; rows]; n_instr];
    let mut ordered: Vec<(f64, usize)> = Vec::with_capacity(n_instr);
    for r in 0..rows {
        ordered.clear();
        for (i, col) in panel.iter().enumerate() {
            let v = col[r];
            if !v.is_nan() {
                ordered.push((v, i));
            }
        }
        let n = ordered.len();
        if n == 0 {
            continue;
        }
        ordered.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .expect("cs_rank_pct excludes NaN before sorting")
        });
        let n_f64 = n as f64;
        let mut start = 0;
        while start < n {
            let mut end = start + 1;
            while end < n && ordered[end].0 == ordered[start].0 {
                end += 1;
            }
            let less = start as f64;
            let equal = (end - start) as f64;
            let avg = less + (equal + 1.0) / 2.0;
            let rank = avg / n_f64;
            for &(_, col) in &ordered[start..end] {
                out[col][r] = rank;
            }
            start = end;
        }
    }
    out
}

/// Alpha191 minimum tied ordinal divided by the present row count (CR-105).
pub fn cs_rank_min_percentile(panel: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows = panel.first().map_or(0, Vec::len);
    let mut output = vec![vec![f64::NAN; rows]; panel.len()];
    let mut ordered = Vec::with_capacity(panel.len());
    for row in 0..rows {
        ordered.clear();
        ordered.extend(panel.iter().enumerate().filter_map(|(column, values)| {
            let value = values[row];
            (!value.is_nan()).then_some((value, column))
        }));
        ordered.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .expect("rank excludes NaN before sorting")
                .then_with(|| a.1.cmp(&b.1))
        });
        let n = ordered.len();
        let n_f64 = n as f64;
        let mut start = 0;
        while start < n {
            let mut end = start + 1;
            while end < n && ordered[end].0 == ordered[start].0 {
                end += 1;
            }
            // Both `start + 1` and `n` are exact integers < 2^53, so IEEE-754
            // division yields the exact round-to-nearest-even `f64` quotient.
            let rank = ((start + 1) as f64) / n_f64;
            for &(_, column) in &ordered[start..end] {
                output[column][row] = rank;
            }
            start = end;
        }
    }
    output
}

/// Cross-sectional count of finite values per date row (AF-145).
///
/// Emits the finite count as `f64` on cells where the input is finite and
/// `NaN` on non-finite cells so unlisted / masked cells stay `NaN`.
pub fn cs_count(panel: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows = panel.first().map_or(0, Vec::len);
    let n_instr = panel.len();
    let mut output = vec![vec![f64::NAN; rows]; n_instr];
    for row in 0..rows {
        let mut count = 0usize;
        for col in panel {
            if col.get(row).copied().is_some_and(f64::is_finite) {
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let count_f64 = count as f64;
        for (i, col) in panel.iter().enumerate() {
            if col.get(row).copied().is_some_and(f64::is_finite)
                && let Some(slot) = output.get_mut(i).and_then(|c| c.get_mut(row))
            {
                *slot = count_f64;
            }
        }
    }
    output
}

/// 1-based descending competition (`min`) cross-sectional rank among finite values (AF-145).
///
/// Example: `[100.0, 100.0, 90.0] -> [1.0, 1.0, 3.0]`, `NaN -> NaN`.
/// Deterministic and strictly symbol-order invariant.
pub fn cs_rank_desc(panel: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows = panel.first().map_or(0, Vec::len);
    let n_instr = panel.len();
    let mut output = vec![vec![f64::NAN; rows]; n_instr];
    let mut ordered: Vec<(f64, usize)> = Vec::with_capacity(n_instr);
    for row in 0..rows {
        ordered.clear();
        for (column, values) in panel.iter().enumerate() {
            if let Some(&v) = values.get(row)
                && v.is_finite()
            {
                let canon = if v == 0.0 { 0.0 } else { v };
                ordered.push((canon, column));
            }
        }
        ordered.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut start = 0usize;
        for group in ordered.chunk_by(|a, b| a.0 == b.0) {
            let rank = (start + 1) as f64;
            for &(_, column) in group {
                if let Some(slot) = output.get_mut(column).and_then(|c| c.get_mut(row)) {
                    *slot = rank;
                }
            }
            start += group.len();
        }
    }
    output
}

/// Cross-sectional descending competition rank band indicator (AF-145).
///
/// Emits `1.0` when `lo <= cs_rank_desc(x) <= hi`, `0.0` when `x` is finite and
/// outside `[lo, hi]`, and `NaN` when `x` is non-finite.
pub fn cs_rank_band(panel: &[Vec<f64>], lo: usize, hi: usize) -> Vec<Vec<f64>> {
    let rows = panel.first().map_or(0, Vec::len);
    let n_instr = panel.len();
    let mut output = vec![vec![f64::NAN; rows]; n_instr];
    if lo == 0 || lo > hi {
        return output;
    }
    let mut ordered: Vec<(f64, usize)> = Vec::with_capacity(n_instr);
    for row in 0..rows {
        ordered.clear();
        for (column, values) in panel.iter().enumerate() {
            if let Some(&v) = values.get(row)
                && v.is_finite()
            {
                let canon = if v == 0.0 { 0.0 } else { v };
                ordered.push((canon, column));
            }
        }
        ordered.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut start = 0usize;
        for group in ordered.chunk_by(|a, b| a.0 == b.0) {
            let rank = start + 1;
            let indicator = if rank >= lo && rank <= hi { 1.0 } else { 0.0 };
            for &(_, column) in group {
                if let Some(slot) = output.get_mut(column).and_then(|c| c.get_mut(row)) {
                    *slot = indicator;
                }
            }
            start += group.len();
        }
    }
    output
}

/// Cross-sectional top-`k` descending competition rank indicator (AF-145).
///
/// Equivalent to `cs_rank_band(x, 1, k)`.
pub fn cs_top_k(panel: &[Vec<f64>], k: usize) -> Vec<Vec<f64>> {
    cs_rank_band(panel, 1, k)
}

pub fn cs_scale(panel: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows = panel.first().map(|s| s.len()).unwrap_or(0);
    let n_instr = panel.len();
    let mut out = vec![vec![f64::NAN; rows]; n_instr];
    for r in 0..rows {
        let xs = cs_values(panel, r);
        let valid: Vec<f64> = xs.iter().copied().filter(|v| !v.is_nan()).collect();
        if valid.is_empty() {
            continue;
        }
        // The scale transform is affine-invariant, so do all arithmetic in
        // centered coordinates. This preserves adjacent subnormals and also
        // avoids overflowing a large absolute offset.
        let (normalized, difference_scale, _) = normalized_centered(&valid);
        let mean = normalized.iter().sum::<f64>() / normalized.len() as f64;
        let lo = normalized.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = normalized.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let range = hi - lo;
        let mut valid_index = 0;
        for i in 0..n_instr {
            if xs[i].is_nan() {
                continue;
            }
            out[i][r] = if difference_scale == 0.0 || range == 0.0 {
                0.0
            } else {
                (normalized[valid_index] - mean) / range
            };
            valid_index += 1;
        }
    }
    out
}

pub fn cs_zscore(panel: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows = panel.first().map(|s| s.len()).unwrap_or(0);
    let n_instr = panel.len();
    let mut out = vec![vec![f64::NAN; rows]; n_instr];
    for r in 0..rows {
        let xs = cs_values(panel, r);
        let valid: Vec<f64> = xs.iter().copied().filter(|v| !v.is_nan()).collect();
        if valid.len() < 2 {
            continue;
        }
        if valid.iter().all(|value| value.is_finite()) {
            let moments = finite_moments(&valid);
            let dispersion = moments.centered_numerator();
            if dispersion.is_zero() {
                continue;
            }
            let count = BigUint::from(valid.len());
            let denominator = &count * &dispersion;
            let count_integer = BigInt::from(valid.len());
            let mut valid_index = 0;
            for i in 0..n_instr {
                if xs[i].is_nan() {
                    continue;
                }
                let value = finite_binary_integer(valid[valid_index]);
                let centered = &count_integer * value - &moments.sum;
                if centered.is_zero() {
                    out[i][r] = 0.0;
                } else {
                    let numerator = centered.magnitude()
                        * centered.magnitude()
                        * BigUint::from(valid.len() - 1);
                    out[i][r] = rounded_f64_from_big_sqrt_ratio(
                        &numerator,
                        &denominator,
                        0,
                        centered.is_negative(),
                    );
                }
                valid_index += 1;
            }
            continue;
        }
        // Z-scores are translation/scale invariant. Always center before
        // scaling so adjacent subnormals and large offsets retain their
        // separation instead of being rounded onto the mean.
        let (normalized, difference_scale, _) = normalized_centered(&valid);
        if difference_scale == 0.0 {
            continue;
        }
        let mean = normalized.iter().sum::<f64>() / normalized.len() as f64;
        let sd = nanstd(&normalized);
        if sd.is_nan() || sd == 0.0 {
            continue;
        }
        let mut valid_index = 0;
        for i in 0..n_instr {
            if !xs[i].is_nan() {
                let value = normalized[valid_index];
                out[i][r] = (value - mean) / sd;
                valid_index += 1;
            }
        }
    }
    out
}

pub fn cs_winsor(panel: &[Vec<f64>], n_sigma: f64) -> Vec<Vec<f64>> {
    let rows = panel.first().map(|s| s.len()).unwrap_or(0);
    let n_instr = panel.len();
    let mut out = vec![vec![f64::NAN; rows]; n_instr];
    if !n_sigma.is_finite() || n_sigma < 0.0 {
        return out;
    }
    for r in 0..rows {
        let xs = cs_values(panel, r);
        let valid: Vec<f64> = xs.iter().copied().filter(|v| !v.is_nan()).collect();
        if valid.len() < 2 {
            continue;
        }
        // Winsorization is affine-equivariant. Compute its bounds in centered,
        // unit-scale coordinates so large offsets and adjacent subnormals do
        // not overflow or round the dispersion away. Preserve every
        // unclamped input bit-for-bit; reconstruct only a clamped boundary.
        let reference = valid[0];
        let (normalized, difference_scale, coordinate_scale) = normalized_centered(&valid);
        if normalized.iter().any(|value| !value.is_finite())
            || !difference_scale.is_finite()
            || !coordinate_scale.is_finite()
        {
            continue;
        }
        let mean = normalized.iter().sum::<f64>() / normalized.len() as f64;
        let sd = nanstd(&normalized);
        if sd.is_nan() {
            continue;
        }
        let lo = mean - n_sigma * sd;
        let hi = mean + n_sigma * sd;
        if lo.is_nan() || hi.is_nan() || lo > hi {
            continue;
        }
        let mut valid_index = 0;
        for i in 0..n_instr {
            if xs[i].is_nan() {
                continue;
            }
            let coordinate = normalized[valid_index];
            let clamped = coordinate.clamp(lo, hi);
            out[i][r] = if clamped == coordinate || difference_scale == 0.0 {
                xs[i]
            } else if coordinate_scale == 1.0 {
                clamped.mul_add(difference_scale, reference)
            } else {
                clamped.mul_add(difference_scale, reference / coordinate_scale) * coordinate_scale
            };
            valid_index += 1;
        }
    }
    out
}

pub fn cs_cap_neu(panel: &[Vec<f64>], cap: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows = panel.first().map(|s| s.len()).unwrap_or(0);
    let n_instr = panel.len();
    let mut out = vec![vec![f64::NAN; rows]; n_instr];
    for r in 0..rows {
        let xs = cs_values(panel, r);
        let caps = cs_values(cap, r);
        let mut lx = Vec::new();
        let mut ly = Vec::new();
        for i in 0..n_instr {
            if xs[i].is_finite() && caps[i].is_finite() && caps[i] > 0.0 {
                lx.push(caps[i].ln());
                ly.push(xs[i]);
            }
        }
        if ly.len() < 2 {
            continue;
        }
        let mx = lx.iter().sum::<f64>() / lx.len() as f64;
        let fit = |values: &[f64]| {
            let my = values.iter().sum::<f64>() / values.len() as f64;
            let mut sxy = 0.0;
            let mut sxx = 0.0;
            for (a, b) in lx.iter().zip(values) {
                sxy += (a - mx) * (b - my);
                sxx += (a - mx) * (a - mx);
            }
            let beta = if sxx == 0.0 { 0.0 } else { sxy / sxx };
            let alpha = my - beta * mx;
            (beta, alpha)
        };
        let (normalized, difference_scale, coordinate_scale) = normalized_centered(&ly);
        let (beta, alpha) = if difference_scale == 0.0 {
            (0.0, 0.0)
        } else {
            fit(&normalized)
        };
        let mut fit_index = 0;
        for i in 0..n_instr {
            if xs[i].is_finite() && caps[i].is_finite() && caps[i] > 0.0 {
                let pred = alpha + beta * caps[i].ln();
                let residual = normalized[fit_index] - pred;
                out[i][r] = if residual == 0.0 || difference_scale == 0.0 {
                    0.0
                } else {
                    finite_product(&[residual, difference_scale, coordinate_scale])
                };
                fit_index += 1;
            }
        }
    }
    out
}

pub fn cs_aggregate(panel: &[Vec<f64>], kind: CsAgg) -> Vec<Vec<f64>> {
    let rows = panel.first().map(|s| s.len()).unwrap_or(0);
    let n_instr = panel.len();
    let mut out = vec![vec![f64::NAN; rows]; n_instr];
    for r in 0..rows {
        let xs = cs_values(panel, r);
        let v = match kind {
            CsAgg::Mean => nanmean(&xs),
            CsAgg::Sum => nansum(&xs),
            CsAgg::Max => nanmax(&xs),
            CsAgg::Min => nanmin(&xs),
            CsAgg::Median => nanmedian(&xs),
            CsAgg::Quantile(q) => nanquantile(&xs, q),
        };
        for i in 0..n_instr {
            out[i][r] = v;
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CsAgg {
    Mean,
    Sum,
    Max,
    Min,
    Median,
    Quantile(f64),
}

pub fn cs_neighbor_agg_weights(
    panel: &[Vec<f64>],
    weights: &[(usize, usize, f64)],
) -> Vec<Vec<f64>> {
    // weights = (src_instrument, peer_instrument, weight) triples resolved
    // from the NeighborView for the evaluated instrument (v1: static view).
    let rows = panel.first().map(|s| s.len()).unwrap_or(0);
    let n_instr = panel.len();
    let mut out = vec![vec![f64::NAN; rows]; n_instr];
    for r in 0..rows {
        for i in 0..n_instr {
            let mut num = 0.0;
            let mut den = 0.0;
            for (src, j, w) in weights {
                if *src != i || *j == i {
                    continue;
                }
                let v = panel[*j][r];
                if !v.is_nan() {
                    num += w * v;
                    den += w;
                }
            }
            if den > 0.0 {
                out[i][r] = num / den;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// vector family (fixed-length vector per row; dim = rows × dim matrix)
// ---------------------------------------------------------------------------

pub fn vec_reduce(values: &[f64], op: super::ast::VecReduceOp) -> f64 {
    match op {
        super::ast::VecReduceOp::Std => nanstd(values),
        super::ast::VecReduceOp::Mean => nanmean(values),
        super::ast::VecReduceOp::Sum => nansum(values),
        super::ast::VecReduceOp::Min => nanmin(values),
        super::ast::VecReduceOp::Max => nanmax(values),
        super::ast::VecReduceOp::Count => values.iter().filter(|v| !v.is_nan()).count() as f64,
    }
}

pub fn vec_index(values: &[f64], index: usize) -> Result<f64, String> {
    values
        .get(index)
        .copied()
        .ok_or_else(|| format!("vec_index out of bounds: {index}"))
}

/// Elementwise binary/unary over matrices (rows × instruments).
pub fn elementwise_binary(
    a: ArrayView2<'_, f64>,
    b: ArrayView2<'_, f64>,
    op: &str,
) -> Result<Array2<f64>, String> {
    if a.dim() != b.dim() {
        return Err(format!(
            "binary operand shape mismatch: {:?} vs {:?}",
            a.dim(),
            b.dim()
        ));
    }
    let (rows, n) = a.dim();
    if let (Some(sa), Some(sb)) = (a.as_slice(), b.as_slice()) {
        let len = sa.len();
        let mut out = vec![0.0_f64; len];
        const PAR_THRESHOLD: usize = 131_072;
        const PAR_CHUNK: usize = 65_536;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            match op {
                "add" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = xa[i] + xb[i];
                        }
                    }),
                "sub" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = xa[i] - xb[i];
                        }
                    }),
                "mul" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = xa[i] * xb[i];
                        }
                    }),
                "div" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            let y = xb[i];
                            o[i] = if y == 0.0 { f64::NAN } else { xa[i] / y };
                        }
                    }),
                "pow" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = power_value(xa[i], xb[i]);
                        }
                    }),
                "gt" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = bool01(xa[i] > xb[i]);
                        }
                    }),
                "ge" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = bool01(xa[i] >= xb[i]);
                        }
                    }),
                "lt" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = bool01(xa[i] < xb[i]);
                        }
                    }),
                "le" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = bool01(xa[i] <= xb[i]);
                        }
                    }),
                "eq" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = bool01(xa[i] == xb[i]);
                        }
                    }),
                "ne" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = bool01(xa[i] != xb[i]);
                        }
                    }),
                "and" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = bool01(xa[i] != 0.0 && xb[i] != 0.0);
                        }
                    }),
                "or" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = bool01(xa[i] != 0.0 || xb[i] != 0.0);
                        }
                    }),
                "min" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            let (x, y) = (xa[i], xb[i]);
                            o[i] = if x.is_nan() || y.is_nan() {
                                f64::NAN
                            } else {
                                x.min(y)
                            };
                        }
                    }),
                "max" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            let (x, y) = (xa[i], xb[i]);
                            o[i] = if x.is_nan() || y.is_nan() {
                                f64::NAN
                            } else {
                                x.max(y)
                            };
                        }
                    }),
                other => return Err(format!("unknown binary op '{other}'")),
            }
            return Array2::from_shape_vec((rows, n), out)
                .map_err(|err| format!("binary output shape error: {err}"));
        }
        match op {
            "add" => {
                for idx in 0..len {
                    out[idx] = sa[idx] + sb[idx];
                }
            }
            "sub" => {
                for idx in 0..len {
                    out[idx] = sa[idx] - sb[idx];
                }
            }
            "mul" => {
                for idx in 0..len {
                    out[idx] = sa[idx] * sb[idx];
                }
            }
            "div" => {
                for idx in 0..len {
                    let y = sb[idx];
                    out[idx] = if y == 0.0 { f64::NAN } else { sa[idx] / y };
                }
            }
            "pow" => {
                for idx in 0..len {
                    out[idx] = power_value(sa[idx], sb[idx]);
                }
            }
            "gt" => {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] > sb[idx]);
                }
            }
            "ge" => {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] >= sb[idx]);
                }
            }
            "lt" => {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] < sb[idx]);
                }
            }
            "le" => {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] <= sb[idx]);
                }
            }
            "eq" => {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] == sb[idx]);
                }
            }
            "ne" => {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] != sb[idx]);
                }
            }
            "and" => {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] != 0.0 && sb[idx] != 0.0);
                }
            }
            "or" => {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] != 0.0 || sb[idx] != 0.0);
                }
            }
            "min" => {
                for idx in 0..len {
                    let (x, y) = (sa[idx], sb[idx]);
                    out[idx] = if x.is_nan() || y.is_nan() {
                        f64::NAN
                    } else {
                        x.min(y)
                    };
                }
            }
            "max" => {
                for idx in 0..len {
                    let (x, y) = (sa[idx], sb[idx]);
                    out[idx] = if x.is_nan() || y.is_nan() {
                        f64::NAN
                    } else {
                        x.max(y)
                    };
                }
            }
            other => return Err(format!("unknown binary op '{other}'")),
        }
        return Array2::from_shape_vec((rows, n), out)
            .map_err(|err| format!("binary output shape error: {err}"));
    }
    let mut out = Array2::from_elem((rows, n), f64::NAN);
    for r in 0..rows {
        for i in 0..n {
            let x = a[[r, i]];
            let y = b[[r, i]];
            out[[r, i]] = binary_value(x, y, op)?;
        }
    }
    Ok(out)
}

pub fn fma_value(a: f64, b: f64, c: f64) -> f64 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        f64::NAN
    } else {
        a.mul_add(b, c)
    }
}

pub fn elementwise_fma(
    a: ArrayView2<'_, f64>,
    b: ArrayView2<'_, f64>,
    c: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    if a.dim() != b.dim() || a.dim() != c.dim() {
        return Err(format!(
            "fma operand shape mismatch: {:?}, {:?}, {:?}",
            a.dim(),
            b.dim(),
            c.dim()
        ));
    }
    Ok(Array2::from_shape_fn(a.dim(), |index| {
        fma_value(a[index], b[index], c[index])
    }))
}

#[inline]
fn opt_contiguous_slice<'a>(view: Option<ArrayView2<'a, f64>>) -> Option<Option<&'a [f64]>> {
    match view {
        None => Some(None),
        Some(v) => v.to_slice().map(Some),
    }
}

/// Elementwise Black-Scholes European call implied volatility solver (AF-050).
///
/// Delegates to [`alfars_finmath::bs_implied_vol_scalar`] and guarantees
/// zero `±Inf` outputs (invalid, arbitrage-violating, out-of-bounds, or
/// non-convergent cells emit `f64::NAN`).
pub fn elementwise_bs_implied_vol(
    option_price: ArrayView2<'_, f64>,
    spot: ArrayView2<'_, f64>,
    strike: ArrayView2<'_, f64>,
    rf: ArrayView2<'_, f64>,
    tau: ArrayView2<'_, f64>,
    min_vol: Option<ArrayView2<'_, f64>>,
    max_vol: Option<ArrayView2<'_, f64>>,
) -> Result<Array2<f64>, String> {
    use alfars_finmath::{DEFAULT_BS_IV_MAX_VOL, DEFAULT_BS_IV_MIN_VOL, bs_implied_vol_scalar};

    let dim = option_price.dim();
    if spot.dim() != dim || strike.dim() != dim || rf.dim() != dim || tau.dim() != dim {
        return Err(format!(
            "bs_implied_vol operand shape mismatch: option_price={dim:?}, spot={:?}, strike={:?}, rf={:?}, tau={:?}",
            spot.dim(),
            strike.dim(),
            rf.dim(),
            tau.dim(),
        ));
    }
    if let Some(mv) = min_vol
        && mv.dim() != dim
    {
        return Err(format!(
            "bs_implied_vol min_vol shape mismatch: expected {dim:?}, got {:?}",
            mv.dim()
        ));
    }
    if let Some(xv) = max_vol
        && xv.dim() != dim
    {
        return Err(format!(
            "bs_implied_vol max_vol shape mismatch: expected {dim:?}, got {:?}",
            xv.dim()
        ));
    }

    let (rows, cols) = dim;
    if let (Some(sp), Some(ss), Some(sk), Some(sr), Some(st), Some(s_min), Some(s_max)) = (
        option_price.as_slice(),
        spot.as_slice(),
        strike.as_slice(),
        rf.as_slice(),
        tau.as_slice(),
        opt_contiguous_slice(min_vol),
        opt_contiguous_slice(max_vol),
    ) {
        let len = sp.len();
        let mut out = vec![f64::NAN; len];
        const PAR_THRESHOLD: usize = 4_096;
        const PAR_CHUNK: usize = 1_024;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * PAR_CHUNK;
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        let i = base + offset;
                        let lo = s_min.map_or(DEFAULT_BS_IV_MIN_VOL, |s| s[i]);
                        let hi = s_max.map_or(DEFAULT_BS_IV_MAX_VOL, |s| s[i]);
                        let v = bs_implied_vol_scalar(sp[i], ss[i], sk[i], sr[i], st[i], lo, hi);
                        *dst = if v.is_finite() { v } else { f64::NAN };
                    }
                });
        } else {
            for i in 0..len {
                let lo = s_min.map_or(DEFAULT_BS_IV_MIN_VOL, |s| s[i]);
                let hi = s_max.map_or(DEFAULT_BS_IV_MAX_VOL, |s| s[i]);
                let v = bs_implied_vol_scalar(sp[i], ss[i], sk[i], sr[i], st[i], lo, hi);
                out[i] = if v.is_finite() { v } else { f64::NAN };
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("bs_implied_vol output shape error: {err}"));
    }

    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        let lo = min_vol.map_or(DEFAULT_BS_IV_MIN_VOL, |v| v[idx]);
        let hi = max_vol.map_or(DEFAULT_BS_IV_MAX_VOL, |v| v[idx]);
        let v = bs_implied_vol_scalar(
            option_price[idx],
            spot[idx],
            strike[idx],
            rf[idx],
            tau[idx],
            lo,
            hi,
        );
        if v.is_finite() { v } else { f64::NAN }
    }))
}

/// Elementwise bond Yield-To-Maturity (YTM) solver (AF-051, backward-compatible 5-arg entry).
pub fn elementwise_bond_ytm(
    price: ArrayView2<'_, f64>,
    remain_years: ArrayView2<'_, f64>,
    redemption: ArrayView2<'_, f64>,
    avg_coupon: Option<ArrayView2<'_, f64>>,
    continuous: Option<ArrayView2<'_, f64>>,
) -> Result<Array2<f64>, String> {
    elementwise_bond_ytm_with_inclusive(
        price,
        remain_years,
        redemption,
        avg_coupon,
        continuous,
        None,
    )
}

/// Elementwise bond Yield-To-Maturity (YTM) solver with optional 6th argument
/// `redemption_inclusive` (AF-051 / AF-070).
///
/// Delegates to [`alfars_finmath::bond_ytm_scalar_with_inclusive`] with defaults
/// `avg_coupon = 1.0`, `continuous = false`, and `redemption_inclusive = false`.
/// Guarantees zero `±Inf` outputs (invalid or non-convergent cells emit `f64::NAN`).
pub fn elementwise_bond_ytm_with_inclusive(
    price: ArrayView2<'_, f64>,
    remain_years: ArrayView2<'_, f64>,
    redemption: ArrayView2<'_, f64>,
    avg_coupon: Option<ArrayView2<'_, f64>>,
    continuous: Option<ArrayView2<'_, f64>>,
    redemption_inclusive: Option<ArrayView2<'_, f64>>,
) -> Result<Array2<f64>, String> {
    use alfars_finmath::bond_ytm_scalar_with_inclusive;

    const DEFAULT_AVG_COUPON: f64 = 1.0;

    #[inline]
    fn eval_cell(
        p: f64,
        t: f64,
        r: f64,
        c: f64,
        cont_raw: Option<f64>,
        incl_raw: Option<f64>,
    ) -> f64 {
        let cont = match cont_raw {
            None => false,
            Some(v) => {
                if !v.is_finite() {
                    return f64::NAN;
                }
                v != 0.0
            }
        };
        let incl = match incl_raw {
            None => false,
            Some(v) => {
                if !v.is_finite() {
                    return f64::NAN;
                }
                v != 0.0
            }
        };
        let y = bond_ytm_scalar_with_inclusive(p, t, r, c, cont, incl);
        if y.is_finite() { y } else { f64::NAN }
    }

    let dim = price.dim();
    if remain_years.dim() != dim || redemption.dim() != dim {
        return Err(format!(
            "bond_ytm operand shape mismatch: price={dim:?}, remain_years={:?}, redemption={:?}",
            remain_years.dim(),
            redemption.dim(),
        ));
    }
    if let Some(c) = avg_coupon
        && c.dim() != dim
    {
        return Err(format!(
            "bond_ytm avg_coupon shape mismatch: expected {dim:?}, got {:?}",
            c.dim()
        ));
    }
    if let Some(cont) = continuous
        && cont.dim() != dim
    {
        return Err(format!(
            "bond_ytm continuous shape mismatch: expected {dim:?}, got {:?}",
            cont.dim()
        ));
    }
    if let Some(incl) = redemption_inclusive
        && incl.dim() != dim
    {
        return Err(format!(
            "bond_ytm redemption_inclusive shape mismatch: expected {dim:?}, got {:?}",
            incl.dim()
        ));
    }

    let (rows, cols) = dim;
    if let (Some(sp), Some(st), Some(sr), Some(sc), Some(scont), Some(sincl)) = (
        price.as_slice(),
        remain_years.as_slice(),
        redemption.as_slice(),
        opt_contiguous_slice(avg_coupon),
        opt_contiguous_slice(continuous),
        opt_contiguous_slice(redemption_inclusive),
    ) {
        let len = sp.len();
        let mut out = vec![f64::NAN; len];
        let eval_idx = |i: usize| -> f64 {
            let c = sc.map_or(DEFAULT_AVG_COUPON, |s| {
                s.get(i).copied().unwrap_or(f64::NAN)
            });
            let cont_raw = scont.and_then(|s| s.get(i).copied());
            let incl_raw = sincl.and_then(|s| s.get(i).copied());
            eval_cell(
                sp.get(i).copied().unwrap_or(f64::NAN),
                st.get(i).copied().unwrap_or(f64::NAN),
                sr.get(i).copied().unwrap_or(f64::NAN),
                c,
                cont_raw,
                incl_raw,
            )
        };
        const PAR_THRESHOLD: usize = 4_096;
        const PAR_CHUNK: usize = 1_024;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * PAR_CHUNK;
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        *dst = eval_idx(base + offset);
                    }
                });
        } else {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = eval_idx(i);
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("bond_ytm output shape error: {err}"));
    }

    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        let c = avg_coupon.map_or(DEFAULT_AVG_COUPON, |v| {
            v.get(idx).copied().unwrap_or(f64::NAN)
        });
        let cont_raw = continuous.and_then(|v| v.get(idx).copied());
        let incl_raw = redemption_inclusive.and_then(|v| v.get(idx).copied());
        eval_cell(
            price.get(idx).copied().unwrap_or(f64::NAN),
            remain_years.get(idx).copied().unwrap_or(f64::NAN),
            redemption.get(idx).copied().unwrap_or(f64::NAN),
            c,
            cont_raw,
            incl_raw,
        )
    }))
}

/// Elementwise variadic cashflow IRR solver (AF-070).
///
/// Expects `dirty_price` followed by `m >= 1` `(cf_k, t_k)` panel pairs.
/// Delegates to [`alfars_finmath::cashflow_irr_scalar`].
pub fn elementwise_cashflow_irr(
    dirty_price: ArrayView2<'_, f64>,
    pair_panels: &[ArrayView2<'_, f64>],
) -> Result<Array2<f64>, String> {
    use alfars_finmath::{
        DEFAULT_CASHFLOW_IRR_HIGH, DEFAULT_CASHFLOW_IRR_LOW, cashflow_irr_scalar,
    };

    if pair_panels.len() < 2 || !pair_panels.len().is_multiple_of(2) {
        return Err(format!(
            "cashflow_irr requires 1+ (cf_k, t_k) pairs, got {} pair operands",
            pair_panels.len()
        ));
    }
    let dim = dirty_price.dim();
    for (idx, p) in pair_panels.iter().enumerate() {
        if p.dim() != dim {
            return Err(format!(
                "cashflow_irr arg {} shape mismatch: expected {dim:?}, got {:?}",
                idx + 2,
                p.dim()
            ));
        }
    }
    let m = pair_panels.len() / 2;
    let (rows, cols) = dim;

    let all_slices: Option<Vec<&[f64]>> = pair_panels.iter().map(|p| p.as_slice()).collect();
    if let (Some(sp), Some(slices)) = (dirty_price.as_slice(), all_slices) {
        let len = sp.len();
        let mut out = vec![f64::NAN; len];
        let eval_idx = |i: usize, cfs: &mut [f64], ts: &mut [f64]| -> f64 {
            for (([cf_s, t_s], cf_dst), t_dst) in slices
                .as_chunks::<2>()
                .0
                .iter()
                .zip(cfs.iter_mut())
                .zip(ts.iter_mut())
            {
                *cf_dst = cf_s.get(i).copied().unwrap_or(f64::NAN);
                *t_dst = t_s.get(i).copied().unwrap_or(f64::NAN);
            }
            let y = cashflow_irr_scalar(
                sp.get(i).copied().unwrap_or(f64::NAN),
                cfs,
                ts,
                DEFAULT_CASHFLOW_IRR_LOW,
                DEFAULT_CASHFLOW_IRR_HIGH,
            );
            if y.is_finite() { y } else { f64::NAN }
        };
        const PAR_THRESHOLD: usize = 4_096;
        const PAR_CHUNK: usize = 1_024;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * PAR_CHUNK;
                    let mut cfs = vec![0.0_f64; m];
                    let mut ts = vec![0.0_f64; m];
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        *dst = eval_idx(base + offset, &mut cfs, &mut ts);
                    }
                });
        } else {
            let mut cfs = vec![0.0_f64; m];
            let mut ts = vec![0.0_f64; m];
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = eval_idx(i, &mut cfs, &mut ts);
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("cashflow_irr output shape error: {err}"));
    }

    let mut cfs = vec![0.0_f64; m];
    let mut ts = vec![0.0_f64; m];
    let mut out = Array2::from_elem((rows, cols), f64::NAN);
    for ((r, c), dst) in out.indexed_iter_mut() {
        for (([cf_p, t_p], cf_dst), t_dst) in pair_panels
            .as_chunks::<2>()
            .0
            .iter()
            .zip(cfs.iter_mut())
            .zip(ts.iter_mut())
        {
            *cf_dst = cf_p.get((r, c)).copied().unwrap_or(f64::NAN);
            *t_dst = t_p.get((r, c)).copied().unwrap_or(f64::NAN);
        }
        let y = cashflow_irr_scalar(
            dirty_price.get((r, c)).copied().unwrap_or(f64::NAN),
            &cfs,
            &ts,
            DEFAULT_CASHFLOW_IRR_LOW,
            DEFAULT_CASHFLOW_IRR_HIGH,
        );
        *dst = if y.is_finite() { y } else { f64::NAN };
    }
    Ok(out)
}

/// Elementwise Tsiveriotis-Fernandes (1998) CB binomial pricer (AF-071).
///
/// Expects 8 to 16 scalar panels matching:
/// `(S, K_conv, face, redemp, T, rf, vol, cs[, n_steps=50, call_trigger_cv=0.0,
///   call_start_time=0.0, call_price=NaN, put_start_time=0.0, put_price=NaN,
///   coupon=0.0, final_coupon_included=0.0])`.
pub fn elementwise_tf_binomial_cb(args: &[ArrayView2<'_, f64>]) -> Result<Array2<f64>, String> {
    use alfars_finmath::{TfBinomialCbParams, tf_binomial_cb_scalar};

    let Some(first_arg) = args.first() else {
        return Err("tf_binomial_cb expects 8 to 16 arguments, got 0".to_string());
    };
    if !(8..=16).contains(&args.len()) {
        return Err(format!(
            "tf_binomial_cb expects 8 to 16 arguments, got {}",
            args.len()
        ));
    }
    let dim = first_arg.dim();
    for (idx, p) in args.iter().enumerate().skip(1) {
        if p.dim() != dim {
            return Err(format!(
                "tf_binomial_cb arg {} shape mismatch: expected {dim:?}, got {:?}",
                idx + 1,
                p.dim()
            ));
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_cell(
        spot: f64,
        conv_price: f64,
        face: f64,
        redemp: f64,
        tau: f64,
        rf: f64,
        vol: f64,
        credit_spread: f64,
        n_steps_raw: Option<f64>,
        call_trigger_cv: f64,
        call_start_time: f64,
        call_price: f64,
        put_start_time: f64,
        put_price: f64,
        coupon: f64,
        final_coupon_raw: Option<f64>,
    ) -> f64 {
        let n_steps = match n_steps_raw {
            None => 50usize,
            Some(v) => {
                if !v.is_finite() || v < 1.0 || v > 2000.0 || v.fract() != 0.0 {
                    return f64::NAN;
                }
                v as usize
            }
        };
        let final_coupon_included = match final_coupon_raw {
            None => false,
            Some(v) => {
                if !v.is_finite() {
                    return f64::NAN;
                }
                v != 0.0
            }
        };
        let px = tf_binomial_cb_scalar(TfBinomialCbParams {
            spot,
            conv_price,
            face,
            redemp,
            tau,
            rf,
            vol,
            credit_spread,
            n_steps,
            call_trigger_cv,
            call_start_time,
            call_price,
            put_start_time,
            put_price,
            coupon,
            final_coupon_included,
        });
        if px.is_finite() { px } else { f64::NAN }
    }

    let (rows, cols) = dim;
    let all_slices: Option<Vec<&[f64]>> = args.iter().map(|p| p.as_slice()).collect();
    if let Some(slices) = all_slices {
        let len = slices.first().map_or(0, |s| s.len());
        let mut out = vec![f64::NAN; len];
        let s_at = |arg_idx: usize, i: usize| -> f64 {
            slices
                .get(arg_idx)
                .and_then(|s| s.get(i))
                .copied()
                .unwrap_or(f64::NAN)
        };
        let s_opt = |arg_idx: usize, i: usize| -> Option<f64> {
            slices.get(arg_idx).and_then(|s| s.get(i)).copied()
        };
        let eval_idx = |i: usize| -> f64 {
            eval_cell(
                s_at(0, i),
                s_at(1, i),
                s_at(2, i),
                s_at(3, i),
                s_at(4, i),
                s_at(5, i),
                s_at(6, i),
                s_at(7, i),
                s_opt(8, i),
                s_opt(9, i).unwrap_or(0.0),
                s_opt(10, i).unwrap_or(0.0),
                s_opt(11, i).unwrap_or(f64::NAN),
                s_opt(12, i).unwrap_or(0.0),
                s_opt(13, i).unwrap_or(f64::NAN),
                s_opt(14, i).unwrap_or(0.0),
                s_opt(15, i),
            )
        };
        const PAR_THRESHOLD: usize = 512;
        const PAR_CHUNK: usize = 256;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * PAR_CHUNK;
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        *dst = eval_idx(base + offset);
                    }
                });
        } else {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = eval_idx(i);
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("tf_binomial_cb output shape error: {err}"));
    }

    let p_at = |arg_idx: usize, idx: (usize, usize)| -> f64 {
        args.get(arg_idx)
            .and_then(|p| p.get(idx))
            .copied()
            .unwrap_or(f64::NAN)
    };
    let p_opt = |arg_idx: usize, idx: (usize, usize)| -> Option<f64> {
        args.get(arg_idx).and_then(|p| p.get(idx)).copied()
    };
    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        eval_cell(
            p_at(0, idx),
            p_at(1, idx),
            p_at(2, idx),
            p_at(3, idx),
            p_at(4, idx),
            p_at(5, idx),
            p_at(6, idx),
            p_at(7, idx),
            p_opt(8, idx),
            p_opt(9, idx).unwrap_or(0.0),
            p_opt(10, idx).unwrap_or(0.0),
            p_opt(11, idx).unwrap_or(f64::NAN),
            p_opt(12, idx).unwrap_or(0.0),
            p_opt(13, idx).unwrap_or(f64::NAN),
            p_opt(14, idx).unwrap_or(0.0),
            p_opt(15, idx),
        )
    }))
}

/// Elementwise analytical Black-Scholes European option prices & Greeks (AF-071):
/// `bs_call`, `bs_put`, `bs_delta`, `bs_gamma`, `bs_vega`, `bs_theta`.
pub fn elementwise_bs_metric(
    op: &str,
    spot: ArrayView2<'_, f64>,
    strike: ArrayView2<'_, f64>,
    tau: ArrayView2<'_, f64>,
    vol: ArrayView2<'_, f64>,
    rf: ArrayView2<'_, f64>,
    q: Option<ArrayView2<'_, f64>>,
) -> Result<Array2<f64>, String> {
    use alfars_finmath::{
        bs_call_scalar, bs_delta_scalar, bs_gamma_scalar, bs_put_scalar, bs_theta_scalar,
        bs_vega_scalar,
    };

    let func: fn(f64, f64, f64, f64, f64, f64) -> f64 = match op {
        "bs_call" => bs_call_scalar,
        "bs_put" => bs_put_scalar,
        "bs_delta" => bs_delta_scalar,
        "bs_gamma" => bs_gamma_scalar,
        "bs_vega" => bs_vega_scalar,
        "bs_theta" => bs_theta_scalar,
        _ => return Err(format!("unknown Black-Scholes metric '{op}'")),
    };

    let dim = spot.dim();
    if strike.dim() != dim || tau.dim() != dim || vol.dim() != dim || rf.dim() != dim {
        return Err(format!("{op} operand shape mismatch"));
    }
    if let Some(qv) = q
        && qv.dim() != dim
    {
        return Err(format!("{op} q shape mismatch"));
    }
    let (rows, cols) = dim;
    if let (Some(ss), Some(sk), Some(st), Some(sv), Some(sr), Some(sq)) = (
        spot.as_slice(),
        strike.as_slice(),
        tau.as_slice(),
        vol.as_slice(),
        rf.as_slice(),
        opt_contiguous_slice(q),
    ) {
        let len = ss.len();
        let mut out = vec![f64::NAN; len];
        let eval_idx = |i: usize| -> f64 {
            let qv = sq.map_or(0.0, |s| s.get(i).copied().unwrap_or(f64::NAN));
            let v = func(
                ss.get(i).copied().unwrap_or(f64::NAN),
                sk.get(i).copied().unwrap_or(f64::NAN),
                st.get(i).copied().unwrap_or(f64::NAN),
                sv.get(i).copied().unwrap_or(f64::NAN),
                sr.get(i).copied().unwrap_or(f64::NAN),
                qv,
            );
            if v.is_finite() { v } else { f64::NAN }
        };
        const PAR_THRESHOLD: usize = 8_192;
        const PAR_CHUNK: usize = 2_048;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * PAR_CHUNK;
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        *dst = eval_idx(base + offset);
                    }
                });
        } else {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = eval_idx(i);
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("{op} output shape error: {err}"));
    }

    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        let qv = q.map_or(0.0, |p| p.get(idx).copied().unwrap_or(f64::NAN));
        let v = func(
            spot.get(idx).copied().unwrap_or(f64::NAN),
            strike.get(idx).copied().unwrap_or(f64::NAN),
            tau.get(idx).copied().unwrap_or(f64::NAN),
            vol.get(idx).copied().unwrap_or(f64::NAN),
            rf.get(idx).copied().unwrap_or(f64::NAN),
            qv,
        );
        if v.is_finite() { v } else { f64::NAN }
    }))
}

/// Elementwise discounted Black (1976) forward option implied volatility (AF-071).
#[allow(clippy::too_many_arguments)]
pub fn elementwise_black76_iv(
    option_price: ArrayView2<'_, f64>,
    forward: ArrayView2<'_, f64>,
    strike: ArrayView2<'_, f64>,
    tau: ArrayView2<'_, f64>,
    rf: ArrayView2<'_, f64>,
    is_call: ArrayView2<'_, f64>,
    min_vol: Option<ArrayView2<'_, f64>>,
    max_vol: Option<ArrayView2<'_, f64>>,
) -> Result<Array2<f64>, String> {
    use alfars_finmath::{
        Black76IvParams, DEFAULT_BS_IV_MAX_VOL, DEFAULT_BS_IV_MIN_VOL, black76_iv_scalar,
    };

    let dim = option_price.dim();
    if forward.dim() != dim
        || strike.dim() != dim
        || tau.dim() != dim
        || rf.dim() != dim
        || is_call.dim() != dim
    {
        return Err("black76_iv operand shape mismatch".to_string());
    }
    if let Some(lo) = min_vol
        && lo.dim() != dim
    {
        return Err("black76_iv min_vol shape mismatch".to_string());
    }
    if let Some(hi) = max_vol
        && hi.dim() != dim
    {
        return Err("black76_iv max_vol shape mismatch".to_string());
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_cell(px: f64, f: f64, k: f64, t: f64, r: f64, call_flag: f64, lo: f64, hi: f64) -> f64 {
        if !call_flag.is_finite() {
            return f64::NAN;
        }
        let v = black76_iv_scalar(Black76IvParams {
            option_price: px,
            forward: f,
            strike: k,
            tau: t,
            rf: r,
            is_call: call_flag != 0.0,
            min_vol: lo,
            max_vol: hi,
        });
        if v.is_finite() { v } else { f64::NAN }
    }

    let (rows, cols) = dim;
    if let (Some(sp), Some(sf), Some(sk), Some(st), Some(sr), Some(sc), Some(slo), Some(shi)) = (
        option_price.as_slice(),
        forward.as_slice(),
        strike.as_slice(),
        tau.as_slice(),
        rf.as_slice(),
        is_call.as_slice(),
        opt_contiguous_slice(min_vol),
        opt_contiguous_slice(max_vol),
    ) {
        let len = sp.len();
        let mut out = vec![f64::NAN; len];
        let eval_idx = |i: usize| -> f64 {
            let lo = slo.map_or(DEFAULT_BS_IV_MIN_VOL, |s| {
                s.get(i).copied().unwrap_or(f64::NAN)
            });
            let hi = shi.map_or(DEFAULT_BS_IV_MAX_VOL, |s| {
                s.get(i).copied().unwrap_or(f64::NAN)
            });
            eval_cell(
                sp.get(i).copied().unwrap_or(f64::NAN),
                sf.get(i).copied().unwrap_or(f64::NAN),
                sk.get(i).copied().unwrap_or(f64::NAN),
                st.get(i).copied().unwrap_or(f64::NAN),
                sr.get(i).copied().unwrap_or(f64::NAN),
                sc.get(i).copied().unwrap_or(f64::NAN),
                lo,
                hi,
            )
        };
        const PAR_THRESHOLD: usize = 4_096;
        const PAR_CHUNK: usize = 1_024;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * PAR_CHUNK;
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        *dst = eval_idx(base + offset);
                    }
                });
        } else {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = eval_idx(i);
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("black76_iv output shape error: {err}"));
    }

    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        let lo = min_vol.map_or(DEFAULT_BS_IV_MIN_VOL, |p| {
            p.get(idx).copied().unwrap_or(f64::NAN)
        });
        let hi = max_vol.map_or(DEFAULT_BS_IV_MAX_VOL, |p| {
            p.get(idx).copied().unwrap_or(f64::NAN)
        });
        eval_cell(
            option_price.get(idx).copied().unwrap_or(f64::NAN),
            forward.get(idx).copied().unwrap_or(f64::NAN),
            strike.get(idx).copied().unwrap_or(f64::NAN),
            tau.get(idx).copied().unwrap_or(f64::NAN),
            rf.get(idx).copied().unwrap_or(f64::NAN),
            is_call.get(idx).copied().unwrap_or(f64::NAN),
            lo,
            hi,
        )
    }))
}

/// Elementwise discounted Bachelier (normal) forward option implied volatility (AF-071).
pub fn elementwise_bachelier_iv(
    option_price: ArrayView2<'_, f64>,
    forward: ArrayView2<'_, f64>,
    strike: ArrayView2<'_, f64>,
    tau: ArrayView2<'_, f64>,
    rf: ArrayView2<'_, f64>,
    is_call: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    use alfars_finmath::bachelier_iv_scalar;

    let dim = option_price.dim();
    if forward.dim() != dim
        || strike.dim() != dim
        || tau.dim() != dim
        || rf.dim() != dim
        || is_call.dim() != dim
    {
        return Err("bachelier_iv operand shape mismatch".to_string());
    }

    #[inline]
    fn eval_cell(px: f64, f: f64, k: f64, t: f64, r: f64, call_flag: f64) -> f64 {
        if !call_flag.is_finite() {
            return f64::NAN;
        }
        let v = bachelier_iv_scalar(px, f, k, t, r, call_flag != 0.0);
        if v.is_finite() { v } else { f64::NAN }
    }

    let (rows, cols) = dim;
    if let (Some(sp), Some(sf), Some(sk), Some(st), Some(sr), Some(sc)) = (
        option_price.as_slice(),
        forward.as_slice(),
        strike.as_slice(),
        tau.as_slice(),
        rf.as_slice(),
        is_call.as_slice(),
    ) {
        let len = sp.len();
        let mut out = vec![f64::NAN; len];
        let eval_idx = |i: usize| -> f64 {
            eval_cell(
                sp.get(i).copied().unwrap_or(f64::NAN),
                sf.get(i).copied().unwrap_or(f64::NAN),
                sk.get(i).copied().unwrap_or(f64::NAN),
                st.get(i).copied().unwrap_or(f64::NAN),
                sr.get(i).copied().unwrap_or(f64::NAN),
                sc.get(i).copied().unwrap_or(f64::NAN),
            )
        };
        const PAR_THRESHOLD: usize = 4_096;
        const PAR_CHUNK: usize = 1_024;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * PAR_CHUNK;
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        *dst = eval_idx(base + offset);
                    }
                });
        } else {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = eval_idx(i);
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("bachelier_iv output shape error: {err}"));
    }

    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        eval_cell(
            option_price.get(idx).copied().unwrap_or(f64::NAN),
            forward.get(idx).copied().unwrap_or(f64::NAN),
            strike.get(idx).copied().unwrap_or(f64::NAN),
            tau.get(idx).copied().unwrap_or(f64::NAN),
            rf.get(idx).copied().unwrap_or(f64::NAN),
            is_call.get(idx).copied().unwrap_or(f64::NAN),
        )
    }))
}

/// Elementwise Merton (1974) / KMV structural credit Distance-to-Default (AF-071).
pub fn elementwise_merton_dd(
    equity: ArrayView2<'_, f64>,
    debt: ArrayView2<'_, f64>,
    equity_vol: ArrayView2<'_, f64>,
    rf: ArrayView2<'_, f64>,
    horizon: Option<ArrayView2<'_, f64>>,
) -> Result<Array2<f64>, String> {
    use alfars_finmath::merton_dd_scalar;

    let dim = equity.dim();
    if debt.dim() != dim || equity_vol.dim() != dim || rf.dim() != dim {
        return Err("merton_dd operand shape mismatch".to_string());
    }
    if let Some(h) = horizon
        && h.dim() != dim
    {
        return Err("merton_dd horizon shape mismatch".to_string());
    }

    let (rows, cols) = dim;
    if let (Some(se), Some(sd), Some(sv), Some(sr), Some(sh)) = (
        equity.as_slice(),
        debt.as_slice(),
        equity_vol.as_slice(),
        rf.as_slice(),
        opt_contiguous_slice(horizon),
    ) {
        let len = se.len();
        let mut out = vec![f64::NAN; len];
        let eval_idx = |i: usize| -> f64 {
            let h = sh.map_or(1.0, |s| s.get(i).copied().unwrap_or(f64::NAN));
            let v = merton_dd_scalar(
                se.get(i).copied().unwrap_or(f64::NAN),
                sd.get(i).copied().unwrap_or(f64::NAN),
                sv.get(i).copied().unwrap_or(f64::NAN),
                sr.get(i).copied().unwrap_or(f64::NAN),
                h,
            );
            if v.is_finite() { v } else { f64::NAN }
        };
        const PAR_THRESHOLD: usize = 4_096;
        const PAR_CHUNK: usize = 1_024;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * PAR_CHUNK;
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        *dst = eval_idx(base + offset);
                    }
                });
        } else {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = eval_idx(i);
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("merton_dd output shape error: {err}"));
    }

    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        let h = horizon.map_or(1.0, |p| p.get(idx).copied().unwrap_or(f64::NAN));
        let v = merton_dd_scalar(
            equity.get(idx).copied().unwrap_or(f64::NAN),
            debt.get(idx).copied().unwrap_or(f64::NAN),
            equity_vol.get(idx).copied().unwrap_or(f64::NAN),
            rf.get(idx).copied().unwrap_or(f64::NAN),
            h,
        );
        if v.is_finite() { v } else { f64::NAN }
    }))
}

/// Elementwise Student-t cumulative distribution function `t_cdf(x, df)` (AF-072).
pub fn elementwise_t_cdf(
    x: ArrayView2<'_, f64>,
    df: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    use alfars_finmath::student_t_cdf_scalar;

    let dim = x.dim();
    if df.dim() != dim {
        return Err(format!(
            "t_cdf operand shape mismatch: x={dim:?}, df={:?}",
            df.dim()
        ));
    }
    let (rows, cols) = dim;
    if let (Some(sx), Some(sdf)) = (x.as_slice(), df.as_slice()) {
        let len = sx.len();
        let mut out = vec![f64::NAN; len];
        const PAR_THRESHOLD: usize = 8_192;
        const PAR_CHUNK: usize = 2_048;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .zip(sx.par_chunks(PAR_CHUNK))
                .zip(sdf.par_chunks(PAR_CHUNK))
                .for_each(|((chunk, cx), cdf)| {
                    for ((dst, &xv), &dfv) in chunk.iter_mut().zip(cx.iter()).zip(cdf.iter()) {
                        let v = student_t_cdf_scalar(xv, dfv);
                        *dst = if v.is_finite() { v } else { f64::NAN };
                    }
                });
        } else {
            for ((dst, &xv), &dfv) in out.iter_mut().zip(sx.iter()).zip(sdf.iter()) {
                let v = student_t_cdf_scalar(xv, dfv);
                *dst = if v.is_finite() { v } else { f64::NAN };
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("t_cdf output shape error: {err}"));
    }

    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        let v = student_t_cdf_scalar(
            x.get(idx).copied().unwrap_or(f64::NAN),
            df.get(idx).copied().unwrap_or(f64::NAN),
        );
        if v.is_finite() { v } else { f64::NAN }
    }))
}

/// Elementwise standard normal inverse CDF `norm_inv(p)` (AF-072).
pub fn elementwise_norm_inv(p: ArrayView2<'_, f64>) -> Result<Array2<f64>, String> {
    use alfars_finmath::norm_inv_scalar;

    let (rows, cols) = p.dim();
    if let Some(sp) = p.as_slice() {
        let len = sp.len();
        let mut out = vec![f64::NAN; len];
        const PAR_THRESHOLD: usize = 16_384;
        const PAR_CHUNK: usize = 4_096;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .zip(sp.par_chunks(PAR_CHUNK))
                .for_each(|(chunk, cp)| {
                    for (dst, &pv) in chunk.iter_mut().zip(cp.iter()) {
                        let v = norm_inv_scalar(pv);
                        *dst = if v.is_finite() { v } else { f64::NAN };
                    }
                });
        } else {
            for (dst, &pv) in out.iter_mut().zip(sp.iter()) {
                let v = norm_inv_scalar(pv);
                *dst = if v.is_finite() { v } else { f64::NAN };
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("norm_inv output shape error: {err}"));
    }

    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        let v = norm_inv_scalar(p.get(idx).copied().unwrap_or(f64::NAN));
        if v.is_finite() { v } else { f64::NAN }
    }))
}

pub fn elementwise_unary(a: ArrayView2<'_, f64>, op: &str) -> Result<Array2<f64>, String> {
    let (rows, n) = a.dim();
    if let Some(sa) = a.as_slice() {
        let len = sa.len();
        let mut out = vec![0.0_f64; len];
        const PAR_THRESHOLD: usize = 131_072;
        const PAR_CHUNK: usize = 65_536;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            match op {
                "neg" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = -x;
                        }
                    }),
                "abs" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = x.abs();
                        }
                    }),
                "sign" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = if x.is_nan() {
                                f64::NAN
                            } else if x == 0.0 {
                                0.0
                            } else {
                                x.signum()
                            };
                        }
                    }),
                "log" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = if !x.is_finite() || x <= 0.0 {
                                f64::NAN
                            } else {
                                certified_near_one_log(x).unwrap_or_else(|| x.ln())
                            };
                        }
                    }),
                "log10" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = if !x.is_finite() || x <= 0.0 {
                                f64::NAN
                            } else {
                                x.log10()
                            };
                        }
                    }),
                "exp" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = if !x.is_finite() {
                                f64::NAN
                            } else {
                                let v = certified_small_exp(x).unwrap_or_else(|| x.exp());
                                if v.is_finite() { v } else { f64::NAN }
                            };
                        }
                    }),
                "normal_cdf" | "norm_cdf" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = if x.is_nan() {
                                f64::NAN
                            } else {
                                alfars_finmath::norm_cdf(x)
                            };
                        }
                    }),
                "norm_pdf" => {
                    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
                    out.par_chunks_mut(PAR_CHUNK)
                        .zip(sa.par_chunks(PAR_CHUNK))
                        .for_each(|(o, xa)| {
                            for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                                *dst = if !x.is_finite() {
                                    f64::NAN
                                } else {
                                    (-0.5 * x * x).exp() * inv_sqrt_2pi
                                };
                            }
                        });
                }
                "isnan" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = bool01(x.is_nan());
                        }
                    }),
                "isfinite" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = bool01(x.is_finite());
                        }
                    }),
                "sqrt" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = if !x.is_finite() || x < 0.0 {
                                f64::NAN
                            } else {
                                x.sqrt()
                            };
                        }
                    }),
                "not" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = bool01(x == 0.0);
                        }
                    }),
                other => return Err(format!("unknown unary op '{other}'")),
            }
            return Array2::from_shape_vec((rows, n), out)
                .map_err(|err| format!("unary output shape error: {err}"));
        }
        match op {
            "neg" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = -x;
                }
            }
            "abs" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = x.abs();
                }
            }
            "sign" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = if x.is_nan() {
                        f64::NAN
                    } else if x == 0.0 {
                        0.0
                    } else {
                        x.signum()
                    };
                }
            }
            "log" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = if !x.is_finite() || x <= 0.0 {
                        f64::NAN
                    } else {
                        certified_near_one_log(x).unwrap_or_else(|| x.ln())
                    };
                }
            }
            "log10" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = if !x.is_finite() || x <= 0.0 {
                        f64::NAN
                    } else {
                        x.log10()
                    };
                }
            }
            "exp" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = if !x.is_finite() {
                        f64::NAN
                    } else {
                        let v = certified_small_exp(x).unwrap_or_else(|| x.exp());
                        if v.is_finite() { v } else { f64::NAN }
                    };
                }
            }
            "normal_cdf" | "norm_cdf" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = if x.is_nan() {
                        f64::NAN
                    } else {
                        alfars_finmath::norm_cdf(x)
                    };
                }
            }
            "norm_pdf" => {
                let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = if !x.is_finite() {
                        f64::NAN
                    } else {
                        (-0.5 * x * x).exp() * inv_sqrt_2pi
                    };
                }
            }
            "isnan" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = bool01(x.is_nan());
                }
            }
            "isfinite" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = bool01(x.is_finite());
                }
            }
            "sqrt" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = if !x.is_finite() || x < 0.0 {
                        f64::NAN
                    } else {
                        x.sqrt()
                    };
                }
            }
            "not" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = bool01(x == 0.0);
                }
            }
            other => return Err(format!("unknown unary op '{other}'")),
        }
        return Array2::from_shape_vec((rows, n), out)
            .map_err(|err| format!("unary output shape error: {err}"));
    }
    let mut out = Array2::from_elem((rows, n), f64::NAN);
    for (dst, &x) in out.iter_mut().zip(a.iter()) {
        *dst = unary_value(x, op)?;
    }
    Ok(out)
}

pub fn power_value(base: f64, exponent: f64) -> f64 {
    if exponent == 0.5 && base.is_finite() && base >= 0.0 {
        if base == 0.0 { 0.0 } else { base.sqrt() }
    } else {
        base.powf(exponent)
    }
}

pub fn binary_value(x: f64, y: f64, op: &str) -> Result<f64, String> {
    Ok(match op {
        "add" => x + y,
        "sub" => x - y,
        "mul" => x * y,
        "div" => {
            if y == 0.0 {
                f64::NAN
            } else {
                x / y
            }
        }
        "pow" => power_value(x, y),
        "gt" => bool01(x > y),
        "ge" => bool01(x >= y),
        "lt" => bool01(x < y),
        "le" => bool01(x <= y),
        "eq" => bool01(x == y),
        "ne" => bool01(x != y),
        "and" => bool01(x != 0.0 && y != 0.0),
        "or" => bool01(x != 0.0 || y != 0.0),
        "min" => {
            if x.is_nan() || y.is_nan() {
                f64::NAN
            } else {
                x.min(y)
            }
        }
        "max" => {
            if x.is_nan() || y.is_nan() {
                f64::NAN
            } else {
                x.max(y)
            }
        }
        other => return Err(format!("unknown binary op '{other}'")),
    })
}

/// Certify rounding near one, where a one-ulp platform exp error can be
/// amplified by later subtraction. DLMF 4.2.19 gives the exact series; after
/// term n, the absolute tail is below twice the absolute next term here.
/// Only matching rounded enclosure endpoints authorize a replacement value.
fn certified_small_exp(x: f64) -> Option<f64> {
    if !x.is_finite() || x.abs() > 1.0 / 16.0 {
        return None;
    }
    if x == 0.0 {
        return Some(1.0);
    }
    if let Some(fast) = super::fast_rolling::certified_small_exp_dd(x) {
        return Some(fast);
    }
    let bits = x.to_bits();
    let raw_exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1_u64 << 52) - 1);
    let (mut significand, mut exponent) = if raw_exponent == 0 {
        (fraction, -1074)
    } else {
        ((1_u64 << 52) | fraction, raw_exponent - 1075)
    };
    let zeros = significand.trailing_zeros();
    significand >>= zeros;
    exponent += zeros as i32;
    let magnitude = BigInt::from(significand);
    let m = if x.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    };
    let q = BigUint::one() << (-exponent) as usize;
    let mut numerator = BigInt::one();
    let mut denominator = BigUint::one();
    let mut power = BigInt::one();
    for n in 1_u32..=32 {
        let scale = &q * n;
        power *= &m;
        numerator = numerator * BigInt::from(scale.clone()) + &power;
        denominator *= scale;
        let next_scale = &q * (n + 1);
        let center = &numerator * BigInt::from(next_scale.clone());
        let next_power = &power * &m;
        let radius = BigInt::from(next_power.magnitude() << 1_usize);
        let interval_denominator = &denominator * next_scale;
        let lower = rounded_f64_from_big_ratio(&(&center - &radius), &interval_denominator, 0);
        let upper = rounded_f64_from_big_ratio(&(&center + &radius), &interval_denominator, 0);
        if lower.to_bits() == upper.to_bits() {
            return Some(lower);
        }
    }
    // The existing platform result remains the bounded-work fallback, without
    // claiming certified rounding outside the resolved small-argument domain.
    None
}

/// DLMF 4.6.4: log(x) = 2 * sum(t^(2k+1)/(2k+1)), t=(x-1)/(x+1).
/// In this fixed domain |t|<=1/3. Exact partial sums plus a geometric tail
/// enclosure certify a replacement only when both endpoints round identically.
fn certified_near_one_log(x: f64) -> Option<f64> {
    if !(0.5..=2.0).contains(&x) {
        return None;
    }
    if x == 1.0 {
        return Some(0.0);
    }
    if let Some(fast) = super::fast_rolling::certified_near_one_log_dd(x) {
        return Some(fast);
    }
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as usize;
    let significand = (1_u64 << 52) | (bits & ((1_u64 << 52) - 1));
    let denominator = 1_u64 << (1075 - exponent);
    let difference = significand as i64 - denominator as i64;
    let sum = significand + denominator;
    let divisor = difference.unsigned_abs().gcd(&sum);
    let a = BigInt::from(difference / divisor as i64);
    let b = BigUint::from(sum / divisor);
    let a_squared = &a * &a;
    let b_squared = &b * &b;
    let mut power = a.clone();
    let mut odd_product = BigUint::one();
    let mut sum_numerator = &a << 1_usize;
    let mut sum_denominator = b;
    for odd in (1_u32..=127).step_by(2) {
        let next_odd = odd + 2;
        let next_power = &power * &a_squared;
        let scale = &b_squared * next_odd;
        let center = &sum_numerator * BigInt::from(scale.clone());
        // Tail <= 4*|t|^(odd+2)/(odd+2); common denominator includes
        // the product of the already included odd term denominators.
        let radius = BigInt::from((next_power.magnitude() * &odd_product) << 2_usize);
        let interval_denominator = &sum_denominator * scale;
        let lower = rounded_f64_from_big_ratio(&(&center - &radius), &interval_denominator, 0);
        let upper = rounded_f64_from_big_ratio(&(&center + &radius), &interval_denominator, 0);
        if lower.to_bits() == upper.to_bits() {
            return Some(lower);
        }
        sum_numerator = center + &next_power * BigInt::from(&odd_product << 1_usize);
        sum_denominator = interval_denominator;
        odd_product *= next_odd;
        power = next_power;
    }
    None
}

pub fn unary_value(x: f64, op: &str) -> Result<f64, String> {
    Ok(match op {
        "neg" => -x,
        "abs" => x.abs(),
        "sign" => {
            if x.is_nan() {
                f64::NAN
            } else if x == 0.0 {
                0.0
            } else {
                x.signum()
            }
        }
        "log" => {
            if !x.is_finite() || x <= 0.0 {
                f64::NAN
            } else {
                certified_near_one_log(x).unwrap_or_else(|| x.ln())
            }
        }
        "log10" => {
            if !x.is_finite() || x <= 0.0 {
                f64::NAN
            } else {
                x.log10()
            }
        }
        "exp" => {
            if !x.is_finite() {
                f64::NAN
            } else {
                let v = certified_small_exp(x).unwrap_or_else(|| x.exp());
                if v.is_finite() { v } else { f64::NAN }
            }
        }
        "normal_cdf" | "norm_cdf" => {
            if x.is_nan() {
                f64::NAN
            } else {
                alfars_finmath::norm_cdf(x)
            }
        }
        "norm_pdf" => {
            if !x.is_finite() {
                f64::NAN
            } else {
                (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
            }
        }
        "isnan" => bool01(x.is_nan()),
        "isfinite" => bool01(x.is_finite()),
        "sqrt" => {
            if !x.is_finite() || x < 0.0 {
                f64::NAN
            } else {
                x.sqrt()
            }
        }
        "not" => bool01(x == 0.0),
        other => return Err(format!("unknown unary op '{other}'")),
    })
}

fn bool01(b: bool) -> f64 {
    if b { 1.0 } else { 0.0 }
}

/// returns(x) = x / ts_delay(x,1) − 1
pub fn returns(x: &[f64]) -> Vec<f64> {
    let d = ts_delay(x, 1);
    x.iter()
        .zip(d.iter())
        .map(|(a, b)| {
            if b.is_nan() || *b == 0.0 || a.is_nan() {
                f64::NAN
            } else {
                a / b - 1.0
            }
        })
        .collect()
}

/// quesval: c ≥ thr ? a : b ; quesval2: x ≥ y ? a : b
pub fn quesval(thr: &[f64], c: &[f64], a: &[f64], b: &[f64]) -> Vec<f64> {
    c.iter()
        .zip(thr.iter().zip(a.iter().zip(b.iter())))
        .map(|(c, (t, (a, b)))| {
            if c.is_nan() || t.is_nan() {
                f64::NAN
            } else if *c >= *t {
                *a
            } else {
                *b
            }
        })
        .collect()
}

pub fn quesval2(x: &[f64], y: &[f64], a: &[f64], b: &[f64]) -> Vec<f64> {
    x.iter()
        .zip(y.iter().zip(a.iter().zip(b.iter())))
        .map(|(x, (y, (a, b)))| {
            if x.is_nan() || y.is_nan() {
                f64::NAN
            } else if *x >= *y {
                *a
            } else {
                *b
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// v0.9.0 kernels (AF-065, AF-066, AF-069)
// ---------------------------------------------------------------------------

/// Multi-period simple return `x_t / x_{t-k} - 1` for `k >= 1`.
pub fn returns_lag(x: &[f64], k: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if k == 0 || k >= n {
        return out;
    }
    for (dst, (&cur, &prev)) in out.iter_mut().skip(k).zip(x.iter().skip(k).zip(x.iter())) {
        if cur.is_finite() && prev.is_finite() && prev != 0.0 {
            let r = cur / prev - 1.0;
            if r.is_finite() {
                *dst = r;
            }
        }
    }
    out
}

/// Partial-window Mean Absolute Deviation around the current window's finite mean
/// whenever `finite_count >= max(1, min_samples)`.
pub fn ts_mad_min_samples(x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 {
        return out;
    }
    let min_n = min_samples.max(1);
    for (t, dst) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        let win = x.get(start..=t).unwrap_or_default();
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for &v in win {
            if v.is_finite() {
                sum += v;
                cnt += 1;
            }
        }
        if cnt < min_n {
            continue;
        }
        let mean = sum / (cnt as f64);
        let mut dev_sum = 0.0_f64;
        for &v in win {
            if v.is_finite() {
                dev_sum += (v - mean).abs();
            }
        }
        let mad = dev_sum / (cnt as f64);
        if mad.is_finite() {
            *dst = mad;
        }
    }
    out
}

/// Causal rolling sample variance (`ddof=1`), clamped `>= 0.0`, requiring
/// `finite_count >= max(2, min_samples)`.
pub fn ts_var(x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 {
        return out;
    }
    let min_n = min_samples.max(2);
    for (t, dst) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        let win = x.get(start..=t).unwrap_or_default();
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for &v in win {
            if v.is_finite() {
                sum += v;
                cnt += 1;
            }
        }
        if cnt < min_n {
            continue;
        }
        let mean = sum / (cnt as f64);
        let mut m2 = 0.0_f64;
        for &v in win {
            if v.is_finite() {
                let d = v - mean;
                m2 += d * d;
            }
        }
        let var = (m2 / ((cnt - 1) as f64)).max(0.0);
        if var.is_finite() {
            *dst = var;
        }
    }
    out
}

/// Causal rolling z-score `(x_t - mu_w) / sd_w` (`ddof=1`) with scale-relative
/// variance floor `m2 > max(1e-30, n * (1e-12 * mean(|x|))^2)`.
pub fn ts_zscore(x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 {
        return out;
    }
    let min_n = min_samples.max(2);
    for (t, (dst, &xt)) in out.iter_mut().zip(x.iter()).enumerate() {
        if !xt.is_finite() {
            continue;
        }
        let start = t + 1 - w.min(t + 1);
        let win = x.get(start..=t).unwrap_or_default();
        let mut sum = 0.0_f64;
        let mut sum_abs = 0.0_f64;
        let mut cnt = 0usize;
        for &v in win {
            if v.is_finite() {
                sum += v;
                sum_abs += v.abs();
                cnt += 1;
            }
        }
        if cnt < min_n {
            continue;
        }
        let nf = cnt as f64;
        let mean = sum / nf;
        let floor = 1e-30_f64.max(nf * (1e-12 * (sum_abs / nf)).powi(2));
        let mut m2 = 0.0_f64;
        for &v in win {
            if v.is_finite() {
                let d = v - mean;
                m2 += d * d;
            }
        }
        if !m2.is_finite() || m2 <= floor {
            continue;
        }
        let sd = (m2 / ((cnt - 1) as f64)).sqrt();
        let z = (xt - mean) / sd;
        if z.is_finite() {
            *dst = z;
        }
    }
    out
}

fn average_ranks(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut order: Vec<(f64, usize)> = values
        .iter()
        .enumerate()
        .map(|(idx, &v)| (if v == 0.0 { 0.0 } else { v }, idx))
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut ranks = vec![0.0_f64; n];
    let mut start = 0;
    while start < n {
        let Some(&(start_val, _)) = order.get(start) else {
            break;
        };
        let mut end = start + 1;
        while order.get(end).is_some_and(|&(v, _)| v == start_val) {
            end += 1;
        }
        let avg = 0.5 * ((start + 1 + end) as f64);
        for &(_, orig_idx) in order.get(start..end).unwrap_or_default() {
            if let Some(slot) = ranks.get_mut(orig_idx) {
                *slot = avg;
            }
        }
        start = end;
    }
    ranks
}

/// Causal rolling Spearman rank correlation over jointly finite `(y, x)` pairs
/// using average ranks for ties, clamped to `[-1, 1]`.
pub fn ts_rankcorr(y: &[f64], x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = y.len().min(x.len());
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 {
        return out;
    }
    let min_n = min_samples.max(2);
    let mut ys = Vec::with_capacity(w);
    let mut xs = Vec::with_capacity(w);
    for (t, dst) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        ys.clear();
        xs.clear();
        for (&yv, &xv) in y
            .get(start..=t)
            .unwrap_or_default()
            .iter()
            .zip(x.get(start..=t).unwrap_or_default().iter())
        {
            if yv.is_finite() && xv.is_finite() {
                ys.push(yv);
                xs.push(xv);
            }
        }
        let cnt = ys.len();
        if cnt < min_n {
            continue;
        }
        let ry = average_ranks(&ys);
        let rx = average_ranks(&xs);
        let mean_r = 0.5 * ((cnt + 1) as f64);
        let mut syy = 0.0_f64;
        let mut sxx = 0.0_f64;
        let mut sxy = 0.0_f64;
        for (&ryi, &rxi) in ry.iter().zip(rx.iter()) {
            let dy = ryi - mean_r;
            let dx = rxi - mean_r;
            syy += dy * dy;
            sxx += dx * dx;
            sxy += dy * dx;
        }
        if syy > 1e-30 && sxx > 1e-30 {
            let rho = sxy / (sxx * syy).sqrt();
            if rho.is_finite() {
                *dst = rho.clamp(-1.0, 1.0);
            }
        }
    }
    out
}

/// Causal rolling linear time-trend slope over finite `(t_idx, x)` pairs
/// with `finite_count >= max(2, min_samples)`.
pub fn ts_slope_min_samples(x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 {
        return out;
    }
    let min_n = min_samples.max(2);
    for (t, dst) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        let win = x.get(start..=t).unwrap_or_default();
        let mut cnt = 0usize;
        let mut sum_idx = 0.0_f64;
        let mut sum_x = 0.0_f64;
        for (local, &v) in win.iter().enumerate() {
            if v.is_finite() {
                cnt += 1;
                sum_idx += local as f64;
                sum_x += v;
            }
        }
        if cnt < min_n {
            continue;
        }
        let nf = cnt as f64;
        let m_idx = sum_idx / nf;
        let m_x = sum_x / nf;
        let mut stt = 0.0_f64;
        let mut stx = 0.0_f64;
        for (local, &v) in win.iter().enumerate() {
            if v.is_finite() {
                let dt = (local as f64) - m_idx;
                let dx = v - m_x;
                stt += dt * dt;
                stx += dt * dx;
            }
        }
        let floor = 1e-30_f64.max(nf * (1e-12 * m_idx.abs()).powi(2));
        if stt > floor && stt.is_finite() {
            let slope = stx / stt;
            if slope.is_finite() {
                *dst = slope;
            }
        }
    }
    out
}

/// Causal bivariate rolling OLS residual `y_t - (alpha + beta * x_t)` with
/// `min_samples >= 2` and scale-relative `S_xx` floor.
pub fn ts_regresi_min_samples(y: &[f64], x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = y.len().min(x.len());
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 {
        return out;
    }
    let min_n = min_samples.max(2);
    for (t, (dst, (&yt, &xt))) in out.iter_mut().zip(y.iter().zip(x.iter())).enumerate() {
        if !yt.is_finite() || !xt.is_finite() {
            continue;
        }
        let start = t + 1 - w.min(t + 1);
        let yw = y.get(start..=t).unwrap_or_default();
        let xw = x.get(start..=t).unwrap_or_default();
        let mut cnt = 0usize;
        let mut sum_x = 0.0_f64;
        let mut sum_y = 0.0_f64;
        let mut sum_abs_x = 0.0_f64;
        for (&yv, &xv) in yw.iter().zip(xw.iter()) {
            if yv.is_finite() && xv.is_finite() {
                cnt += 1;
                sum_x += xv;
                sum_y += yv;
                sum_abs_x += xv.abs();
            }
        }
        if cnt < min_n {
            continue;
        }
        let nf = cnt as f64;
        let mx = sum_x / nf;
        let my = sum_y / nf;
        let floor_x = 1e-30_f64.max(nf * (1e-12 * (sum_abs_x / nf)).powi(2));
        let mut sxx = 0.0_f64;
        let mut sxy = 0.0_f64;
        for (&yv, &xv) in yw.iter().zip(xw.iter()) {
            if yv.is_finite() && xv.is_finite() {
                let dx = xv - mx;
                let dy = yv - my;
                sxx += dx * dx;
                sxy += dx * dy;
            }
        }
        if !sxx.is_finite() || sxx <= floor_x {
            continue;
        }
        let beta = sxy / sxx;
        let alpha = my - beta * mx;
        let resid = yt - (alpha + beta * xt);
        if resid.is_finite() {
            *dst = resid;
        }
    }
    out
}

/// Causal bivariate rolling OLS `R^2` in `[0, 1]` over jointly finite `(y, x)` pairs
/// with scale-relative variance floors on both `S_xx` and `S_yy`.
pub fn ts_rsquare_bivariate(y: &[f64], x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = y.len().min(x.len());
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 {
        return out;
    }
    let min_n = min_samples.max(2);
    for (t, dst) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        let yw = y.get(start..=t).unwrap_or_default();
        let xw = x.get(start..=t).unwrap_or_default();
        let mut cnt = 0usize;
        let mut sum_x = 0.0_f64;
        let mut sum_y = 0.0_f64;
        let mut sum_abs_x = 0.0_f64;
        let mut sum_abs_y = 0.0_f64;
        for (&yv, &xv) in yw.iter().zip(xw.iter()) {
            if yv.is_finite() && xv.is_finite() {
                cnt += 1;
                sum_x += xv;
                sum_y += yv;
                sum_abs_x += xv.abs();
                sum_abs_y += yv.abs();
            }
        }
        if cnt < min_n {
            continue;
        }
        let nf = cnt as f64;
        let mx = sum_x / nf;
        let my = sum_y / nf;
        let floor_x = 1e-30_f64.max(nf * (1e-12 * (sum_abs_x / nf)).powi(2));
        let floor_y = 1e-30_f64.max(nf * (1e-12 * (sum_abs_y / nf)).powi(2));
        let mut sxx = 0.0_f64;
        let mut syy = 0.0_f64;
        let mut sxy = 0.0_f64;
        for (&yv, &xv) in yw.iter().zip(xw.iter()) {
            if yv.is_finite() && xv.is_finite() {
                let dx = xv - mx;
                let dy = yv - my;
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
            }
        }
        if !sxx.is_finite() || !syy.is_finite() || sxx <= floor_x || syy <= floor_y {
            continue;
        }
        let r2 = (sxy * sxy) / (sxx * syy);
        if r2.is_finite() {
            *dst = r2.clamp(0.0, 1.0);
        }
    }
    out
}

/// Causal consecutive-True run length (`0.0` on `0.0` or non-finite, `+1.0` on finite nonzero).
pub fn ts_streak(cond: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(cond.len());
    let mut run = 0.0_f64;
    for &c in cond {
        if c.is_finite() && c != 0.0 {
            run += 1.0;
        } else {
            run = 0.0;
        }
        out.push(run);
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CondAggKind {
    Mean,
    Sum,
    Std,
    Count,
    Max,
    Min,
}

/// Causal conditional rolling aggregation over bars in `[t - w + 1, t]` where
/// `cond` is finite nonzero and `val` is finite.
pub fn ts_cond_agg(
    val: &[f64],
    cond: &[f64],
    w: usize,
    kind: CondAggKind,
    min_samples: Option<usize>,
) -> Vec<f64> {
    let n = val.len().min(cond.len());
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 {
        return out;
    }
    let min_n = match kind {
        CondAggKind::Std => min_samples.unwrap_or(2).max(2),
        CondAggKind::Count => min_samples.unwrap_or(0),
        _ => min_samples.unwrap_or(1).max(1),
    };
    let mut matched = Vec::with_capacity(w);
    for (t, dst) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        matched.clear();
        for (&c, &v) in cond
            .get(start..=t)
            .unwrap_or_default()
            .iter()
            .zip(val.get(start..=t).unwrap_or_default().iter())
        {
            if c.is_finite() && c != 0.0 && v.is_finite() {
                matched.push(v);
            }
        }
        let cnt = matched.len();
        if cnt < min_n {
            continue;
        }
        let res = match kind {
            CondAggKind::Count => cnt as f64,
            CondAggKind::Sum => matched.iter().copied().sum(),
            CondAggKind::Mean => matched.iter().copied().sum::<f64>() / (cnt as f64),
            CondAggKind::Std => {
                let mean = matched.iter().copied().sum::<f64>() / (cnt as f64);
                let m2: f64 = matched.iter().map(|&v| (v - mean).powi(2)).sum();
                (m2 / ((cnt - 1) as f64)).max(0.0).sqrt()
            }
            CondAggKind::Max => matched
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, |acc, v| acc.max(v)),
            CondAggKind::Min => matched
                .iter()
                .copied()
                .fold(f64::INFINITY, |acc, v| acc.min(v)),
        };
        if res.is_finite() {
            *dst = res;
        }
    }
    out
}

/// Causal rolling mean of top-`k` (`largest = true`) or bottom-`k` (`largest = false`)
/// finite values in `[t - w + 1, t]`.
pub fn ts_topk_mean(
    x: &[f64],
    w: usize,
    k: usize,
    largest: bool,
    min_samples: Option<usize>,
) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 || k == 0 || k > w {
        return out;
    }
    let min_n = k.max(min_samples.unwrap_or(k));
    let mut vals = Vec::with_capacity(w);
    for (t, dst) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        vals.clear();
        for &v in x.get(start..=t).unwrap_or_default() {
            if v.is_finite() {
                vals.push(v);
            }
        }
        if vals.len() < min_n {
            continue;
        }
        vals.sort_by(f64::total_cmp);
        let slice = if largest {
            vals.get(vals.len() - k..).unwrap_or_default()
        } else {
            vals.get(..k).unwrap_or_default()
        };
        let mean = slice.iter().copied().sum::<f64>() / (k as f64);
        if mean.is_finite() {
            *dst = mean;
        }
    }
    out
}

/// Causal cumulative product ignoring interior NaNs and guarding overflow to `NaN`.
pub fn ts_cumprod(x: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; x.len()];
    let mut state: Option<f64> = None;
    let mut overflowed = false;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        if !v.is_finite() || overflowed {
            continue;
        }
        let next = state.map_or(v, |prev| prev * v);
        if next.is_finite() {
            state = Some(next);
            *dst = next;
        } else {
            overflowed = true;
        }
    }
    out
}

/// Causal cumulative maximum ignoring interior NaNs without contaminating state.
pub fn ts_cummax(x: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; x.len()];
    let mut state: Option<f64> = None;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        if !v.is_finite() {
            continue;
        }
        let next = state.map_or(v, |prev| prev.max(v));
        state = Some(next);
        *dst = next;
    }
    out
}

/// Causal cumulative minimum ignoring interior NaNs without contaminating state.
pub fn ts_cummin(x: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; x.len()];
    let mut state: Option<f64> = None;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        if !v.is_finite() {
            continue;
        }
        let next = state.map_or(v, |prev| prev.min(v));
        state = Some(next);
        *dst = next;
    }
    out
}

/// Causal expanding mean (Welford) ignoring interior NaNs without contaminating state.
pub fn ts_expanding_mean(x: &[f64], min_samples: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; x.len()];
    let min_n = min_samples.max(1);
    let mut count = 0usize;
    let mut mean = 0.0_f64;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        if v.is_finite() {
            count += 1;
            mean += (v - mean) / (count as f64);
        }
        if count >= min_n && mean.is_finite() {
            *dst = mean;
        }
    }
    out
}

/// Causal expanding sample std (`ddof=1`, Welford) ignoring interior NaNs.
pub fn ts_expanding_std(x: &[f64], min_samples: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; x.len()];
    let min_n = min_samples.max(2);
    let mut count = 0usize;
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        if v.is_finite() {
            count += 1;
            let delta = v - mean;
            mean += delta / (count as f64);
            let delta2 = v - mean;
            m2 += delta * delta2;
        }
        if count >= min_n {
            let var = (m2 / ((count - 1) as f64)).max(0.0);
            if var.is_finite() {
                *dst = var.sqrt();
            }
        }
    }
    out
}

/// Elementwise `clip(x, lo, hi)` preserving `NaN` on any non-finite input or `lo > hi`.
pub fn elementwise_clip(
    x: ArrayView2<'_, f64>,
    lo: ArrayView2<'_, f64>,
    hi: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    if x.dim() != lo.dim() || x.dim() != hi.dim() {
        return Err(format!(
            "clip operand shape mismatch: {:?}, {:?}, {:?}",
            x.dim(),
            lo.dim(),
            hi.dim()
        ));
    }
    let (rows, cols) = x.dim();
    let mut out = Array2::from_elem((rows, cols), f64::NAN);
    ndarray::Zip::from(&mut out)
        .and(&x)
        .and(&lo)
        .and(&hi)
        .for_each(|dst, &xv, &lv, &hv| {
            if xv.is_finite() && lv.is_finite() && hv.is_finite() && lv <= hv {
                *dst = xv.clamp(lv, hv);
            }
        });
    Ok(out)
}

/// Elementwise `signed_power(x, p) = sign(x) * |x|^p` (`0 -> 0` for `p > 0`, `NaN` on `0^p` with `p <= 0` or non-finite/overflow).
pub fn elementwise_signed_power(
    x: ArrayView2<'_, f64>,
    p: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    if x.dim() != p.dim() {
        return Err(format!(
            "signed_power operand shape mismatch: {:?} vs {:?}",
            x.dim(),
            p.dim()
        ));
    }
    let (rows, cols) = x.dim();
    let mut out = Array2::from_elem((rows, cols), f64::NAN);
    ndarray::Zip::from(&mut out)
        .and(&x)
        .and(&p)
        .for_each(|dst, &xv, &pv| {
            if !xv.is_finite() || !pv.is_finite() {
                return;
            }
            if xv == 0.0 {
                if pv > 0.0 {
                    *dst = 0.0;
                }
                return;
            }
            let res = xv.signum() * xv.abs().powf(pv);
            if res.is_finite() {
                *dst = res;
            }
        });
    Ok(out)
}

/// Elementwise NaN-safe (`ne_safe`) and 3-valued comparison (`eq3`, `ne3`, `gt3`, `ge3`, `lt3`, `le3`).
pub fn elementwise_cmp_safe(
    a: ArrayView2<'_, f64>,
    b: ArrayView2<'_, f64>,
    op: &str,
) -> Result<Array2<f64>, String> {
    if a.dim() != b.dim() {
        return Err(format!(
            "{op} operand shape mismatch: {:?} vs {:?}",
            a.dim(),
            b.dim()
        ));
    }
    let cmp_fn: fn(f64, f64) -> bool = match op {
        "ne_safe" | "ne3" => |av, bv| av != bv,
        "eq3" => |av, bv| av == bv,
        "gt3" => |av, bv| av > bv,
        "ge3" => |av, bv| av >= bv,
        "lt3" => |av, bv| av < bv,
        "le3" => |av, bv| av <= bv,
        _ => return Err(op.to_string()),
    };
    let is_ne_safe = op == "ne_safe";
    let (rows, cols) = a.dim();
    let mut out = Array2::from_elem((rows, cols), f64::NAN);
    ndarray::Zip::from(&mut out)
        .and(&a)
        .and(&b)
        .for_each(|dst, &av, &bv| {
            if !av.is_finite() || !bv.is_finite() {
                if is_ne_safe {
                    *dst = 0.0;
                }
                return;
            }
            *dst = if cmp_fn(av, bv) { 1.0 } else { 0.0 };
        });
    Ok(out)
}

/// Daily cross-sectional standard deviation (`ddof` in `{0, 1}`), broadcast across date `r`.
pub fn cs_std_panel(panel: &[Vec<f64>], ddof: usize) -> Vec<Vec<f64>> {
    let rows = panel.first().map_or(0, Vec::len);
    let n_instr = panel.len();
    let mut out = vec![vec![f64::NAN; rows]; n_instr];
    if ddof > 1 {
        return out;
    }
    for r in 0..rows {
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for col in panel {
            if let Some(&v) = col.get(r)
                && v.is_finite()
            {
                sum += v;
                cnt += 1;
            }
        }
        if cnt <= ddof {
            continue;
        }
        let mean = sum / (cnt as f64);
        let mut m2 = 0.0_f64;
        for col in panel {
            if let Some(&v) = col.get(r)
                && v.is_finite()
            {
                let d = v - mean;
                m2 += d * d;
            }
        }
        let var = (m2 / ((cnt - ddof) as f64)).max(0.0);
        if var.is_finite() {
            let sd = var.sqrt();
            for col in &mut out {
                if let Some(slot) = col.get_mut(r) {
                    *slot = sd;
                }
            }
        }
    }
    out
}

/// Daily cross-sectional weighted mean over jointly finite pairs with `w > 0.0`.
pub fn cs_wmean_panel(x: &[Vec<f64>], w: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows = x.first().map_or(0, Vec::len);
    let n_instr = x.len();
    let mut out = vec![vec![f64::NAN; rows]; n_instr];
    if w.len() != n_instr {
        return out;
    }
    for r in 0..rows {
        let mut sum_w = 0.0_f64;
        let mut sum_wx = 0.0_f64;
        for (xc, wc) in x.iter().zip(w.iter()) {
            let xv = xc.get(r).copied().unwrap_or(f64::NAN);
            let wv = wc.get(r).copied().unwrap_or(f64::NAN);
            if xv.is_finite() && wv.is_finite() && wv > 0.0 {
                sum_w += wv;
                sum_wx += wv * xv;
            }
        }
        if sum_w > 0.0 && sum_w.is_finite() {
            let wm = sum_wx / sum_w;
            if wm.is_finite() {
                for col in &mut out {
                    if let Some(slot) = col.get_mut(r) {
                        *slot = wm;
                    }
                }
            }
        }
    }
    out
}

/// Equal-frequency cross-sectional bucket assignment in `1.0 ..= k as f64` (`k >= 2`).
pub fn cs_qbucket_panel(panel: &[Vec<f64>], k: usize) -> Vec<Vec<f64>> {
    let rows = panel.first().map_or(0, Vec::len);
    let n_instr = panel.len();
    let mut out = vec![vec![f64::NAN; rows]; n_instr];
    if k < 2 {
        return out;
    }
    let kf = k as f64;
    let max_b = (k - 1) as f64;
    let mut order: Vec<(f64, usize)> = Vec::with_capacity(n_instr);
    for r in 0..rows {
        order.clear();
        for (i, col) in panel.iter().enumerate() {
            if let Some(&v) = col.get(r)
                && v.is_finite()
            {
                order.push((if v == 0.0 { 0.0 } else { v }, i));
            }
        }
        let n = order.len();
        if n == 0 {
            continue;
        }
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let nf = n as f64;
        let mut start = 0;
        while start < n {
            let Some(&(start_val, _)) = order.get(start) else {
                break;
            };
            let mut end = start + 1;
            while order.get(end).is_some_and(|&(v, _)| v == start_val) {
                end += 1;
            }
            let rank_avg = 0.5 * ((start + 1 + end) as f64);
            let bucket = (((rank_avg - 1.0) * kf) / nf).floor().clamp(0.0, max_b) + 1.0;
            for &(_, idx) in order.get(start..end).unwrap_or_default() {
                if let Some(slot) = out.get_mut(idx).and_then(|c| c.get_mut(r)) {
                    *slot = bucket;
                }
            }
            start = end;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expr_kernel_near_one_log_matches_independent_real_operands() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let fixture: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join("tests/golden/expr_corpus/near_one_log_real.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(fixture["schema"], "expr-near-one-log-real-v1");
        let mut certified = 0;
        let mut fallback = 0;
        let mut platform_differences = 0;
        for case in fixture["cases"].as_array().unwrap() {
            let value = |key: &str| {
                f64::from_bits(u64::from_str_radix(case[key].as_str().unwrap(), 16).unwrap())
            };
            let input = value("input_bits");
            let expected = value("expected_bits");
            let actual = unary_value(input, "log").unwrap();
            if (0.5..=2.0).contains(&input) {
                assert_eq!(
                    certified_near_one_log(input).unwrap().to_bits(),
                    expected.to_bits(),
                    "input={input:?}"
                );
                assert_eq!(actual.to_bits(), expected.to_bits(), "input={input:?}");
                platform_differences += usize::from(input.ln().to_bits() != expected.to_bits());
                certified += 1;
            } else {
                assert!(certified_near_one_log(input).is_none());
                assert_eq!(actual.to_bits(), input.ln().to_bits());
                assert!(
                    (actual - expected).abs() <= 1e-12 * actual.abs().max(expected.abs()).max(1.0)
                );
                fallback += 1;
            }
        }
        assert!(certified > 0 && platform_differences > 0);
        assert_eq!(
            certified,
            fixture["counts"]["distinct_in_domain"].as_u64().unwrap()
        );
        assert_eq!(
            fallback,
            fixture["counts"]["distinct_outside_domain"]
                .as_u64()
                .unwrap()
        );
        for case in fixture["fallback_cases"].as_array().unwrap() {
            let value = |key: &str| {
                f64::from_bits(u64::from_str_radix(case[key].as_str().unwrap(), 16).unwrap())
            };
            let input = value("input_bits");
            let expected = value("expected_bits");
            assert!(!(0.5..=2.0).contains(&input));
            assert!(certified_near_one_log(input).is_none());
            let actual = unary_value(input, "log").unwrap();
            assert_eq!(actual.to_bits(), input.ln().to_bits());
            assert!((actual - expected).abs() <= 1e-12 * actual.abs().max(expected.abs()).max(1.0));
            fallback += 1;
        }
        assert!(fallback > 0);
        println!(
            "near-one log: {certified} genuine operands certified, {fallback} unchanged fallback operands, {platform_differences} platform rounding differences"
        );
    }

    #[test]
    fn expr_kernel_small_exp_matches_independent_real_operands() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let fixture: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join("tests/golden/expr_corpus/small_exp_real.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(fixture["schema"], "expr-small-exp-real-v1");
        let small = fixture["small"].as_array().unwrap();
        let fallback = fixture["fallback"].as_array().unwrap();
        assert_eq!(small.len(), 34_056);
        assert_eq!(fallback.len(), 141);
        let bits = |cell: &serde_json::Value, key: &str| {
            u64::from_str_radix(cell[key].as_str().unwrap(), 16).unwrap()
        };
        let mut platform_differences = 0;
        for cell in small {
            let input = f64::from_bits(bits(cell, "input_bits"));
            let expected = bits(cell, "expected_bits");
            assert_eq!(expected, bits(cell, "decimal_bits"));
            let certified =
                certified_small_exp(input).expect("real operand must resolve its enclosure");
            assert_eq!(certified.to_bits(), expected, "input={input:?}");
            assert_eq!(unary_value(input, "exp").unwrap().to_bits(), expected);
            platform_differences += usize::from(input.exp().to_bits() != expected);
        }
        for cell in fallback {
            let input = f64::from_bits(bits(cell, "input_bits"));
            assert!(input.abs() > 1.0 / 16.0);
            assert!(certified_small_exp(input).is_none());
            assert_eq!(
                unary_value(input, "exp").unwrap().to_bits(),
                bits(cell, "expected_bits")
            );
        }
        println!(
            "small exp: {} genuine operands certified; {} unchanged fallback operands; {platform_differences} platform rounding differences",
            small.len(),
            fallback.len()
        );
    }

    #[test]
    fn expr_kernel_pairwise_corr_and_missing_residual() {
        let corr = ts_corr(&[1.0, 2.0, 100.0], &[1.0, 2.0, f64::NAN], 3);
        assert_eq!(corr[2], 1.0);

        let (_, _, residual) = ts_regression(&[1.0, 2.0, f64::NAN], 3);
        assert!(residual[2].is_nan());
    }

    #[test]
    fn expr_kernel_sliding_exact_moments_match_window_rebuild_bits() {
        fn rebuilt_pairwise(x: &[f64], y: &[f64], w: usize) -> (Vec<f64>, Vec<f64>) {
            let n = x.len().min(y.len());
            let mut covariance = Vec::with_capacity(n);
            let mut correlation = Vec::with_capacity(n);
            for i in 0..n {
                let start = i + 1 - w.max(1).min(i + 1);
                let mut moments = ExactDyadicBivariateMoments::default();
                for j in start..=i {
                    if !x[j].is_nan() && !y[j].is_nan() {
                        moments.push(&finite_binary_integer(x[j]), &finite_binary_integer(y[j]));
                    }
                }
                if moments.x.count < 2 {
                    covariance.push(f64::NAN);
                    correlation.push(f64::NAN);
                    continue;
                }
                let count = BigUint::from(moments.x.count);
                covariance.push(rounded_f64_from_big_ratio(
                    &moments.cross_numerator(),
                    &(&count * BigUint::from(moments.x.count - 1)),
                    -2148,
                ));
                let dispersion_x = moments.x.centered_numerator();
                let dispersion_y = moments.y.centered_numerator();
                if dispersion_x.is_zero() || dispersion_y.is_zero() {
                    correlation.push(f64::NAN);
                    continue;
                }
                let cross = moments.cross_numerator();
                if cross.is_zero() {
                    correlation.push(0.0);
                    continue;
                }
                correlation.push(rounded_f64_from_big_sqrt_ratio(
                    &(cross.magnitude() * cross.magnitude()),
                    &(dispersion_x * dispersion_y),
                    0,
                    cross.is_negative(),
                ));
            }
            (covariance, correlation)
        }

        fn rebuilt_regression(x: &[f64], w: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
            let mut slope = vec![f64::NAN; x.len()];
            let mut rsq = vec![f64::NAN; x.len()];
            let mut residual = vec![f64::NAN; x.len()];
            for i in 0..x.len() {
                let start = i + 1 - w.max(1).min(i + 1);
                let window = &x[start..=i];
                let mut moments = ExactDyadicBivariateMoments::default();
                for (position, value) in window.iter().enumerate() {
                    if !value.is_nan() {
                        moments.push(&BigInt::from(position), &finite_binary_integer(*value));
                    }
                }
                if moments.y.count < 2 {
                    continue;
                }
                let dispersion_time = moments.x.centered_numerator();
                if dispersion_time.is_zero() {
                    continue;
                }
                let dispersion_response = moments.y.centered_numerator();
                let cross = moments.cross_numerator();
                slope[i] = rounded_f64_from_big_ratio(&cross, &dispersion_time, -1074);
                if !dispersion_response.is_zero() {
                    rsq[i] = rounded_f64_from_big_ratio(
                        &BigInt::from_biguint(Sign::Plus, cross.magnitude() * cross.magnitude()),
                        &(&dispersion_time * &dispersion_response),
                        0,
                    );
                }
                if let Some(current) = window.last().filter(|value| !value.is_nan()) {
                    let count = BigUint::from(moments.y.count);
                    let count_integer = BigInt::from(moments.y.count);
                    let dispersion_time_integer =
                        BigInt::from_biguint(Sign::Plus, dispersion_time.clone());
                    let centered_current_time =
                        &count_integer * BigInt::from(window.len() - 1) - &moments.x.sum;
                    let residual_numerator =
                        &count_integer * &dispersion_time_integer * finite_binary_integer(*current)
                            - &dispersion_time_integer * &moments.y.sum
                            - &cross * centered_current_time;
                    residual[i] = rounded_f64_from_big_ratio(
                        &residual_numerator,
                        &(count * dispersion_time),
                        -1074,
                    );
                }
            }
            (slope, rsq, residual)
        }

        let tiny = f64::from_bits(1);
        let x = [
            -0.0,
            1.0,
            f64::NAN,
            -3.5,
            tiny,
            1.0e16,
            1.0e16 - 2.0,
            -tiny,
            7.25,
        ];
        let y = [
            2.0,
            f64::NAN,
            4.0,
            -7.0,
            -tiny,
            1.0e16 - 4.0,
            1.0e16,
            tiny,
            -2.5,
        ];
        for w in 1..=x.len() + 1 {
            let (expected_covariance, expected_correlation) = rebuilt_pairwise(&x, &y, w);
            assert_eq!(
                ts_cov(&x, &y, w)
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected_covariance
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                ts_corr(&x, &y, w)
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected_correlation
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
            let actual_regression = ts_regression(&x, w);
            let expected_regression = rebuilt_regression(&x, w);
            for (actual, expected) in [
                (&actual_regression.0, &expected_regression.0),
                (&actual_regression.1, &expected_regression.1),
                (&actual_regression.2, &expected_regression.2),
            ] {
                assert_eq!(
                    actual
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    expected
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn expr_kernel_exact_dyadic_moments_match_oracle_bits() {
        assert_eq!(nanstd(&[-0.0, 0.0, -1.0]).to_bits(), 0x3fe2_79a7_4590_331c);
        assert_eq!(
            nanstd(&[2.0, -1.0, 3.0, 0.5]).to_bits(),
            0x3ffc_0000_0000_0000
        );

        let zscore = cs_zscore(&[vec![-1.0], vec![0.0], vec![1.0], vec![4.0]]);
        assert_eq!(zscore[0][0].to_bits(), 0xbfed_a051_7950_1504);
        assert_eq!(zscore[1][0].to_bits(), 0xbfdd_a051_7950_1504);

        let covariance = ts_cov(&[0.0, -1.0, 1.0], &[-1.0, -0.0, 0.0], 3);
        assert_eq!(covariance[2].to_bits(), 0x0000_0000_0000_0000);

        let correlation = ts_corr(&[-1.0, 0.0, 1.0, 4.0], &[0.5, 0.0, 0.0, 2.0], 3);
        assert_eq!(correlation[2].to_bits(), 0xbfeb_b67a_e858_4caa);
        assert_eq!(correlation[3].to_bits(), 0x3fef_102e_9868_d706);

        let underflow = [
            f64::from_bits(0x0000_0000_0000_0001),
            f64::from_bits(0x0000_0000_0000_0002),
            f64::from_bits(0x8000_0000_0000_0001),
            f64::from_bits(0x0010_0000_0000_0000),
        ];
        let (_, underflow_rsq, underflow_residual) = ts_regression(&underflow, 3);
        assert_eq!(underflow_rsq[2].to_bits(), 0x3fdb_6db6_db6d_b6db);
        assert_eq!(underflow_rsq[3].to_bits(), 0x3fe7_ffff_ffff_fffb);
        assert_eq!(underflow_residual[3].to_bits(), 0x0002_aaaa_aaaa_aaab);

        let (_, _, signed_zero_residual) = ts_regression(&[-0.0, 0.0, -1.0, 1.0], 3);
        assert_eq!(signed_zero_residual[2].to_bits(), 0xbfc5_5555_5555_5555);
        let (missing_position_slope, missing_position_rsq, missing_position_residual) =
            ts_regression(&[1.0, f64::NAN, 3.0], 3);
        assert_eq!(missing_position_slope[2], 1.0);
        assert_eq!(missing_position_rsq[2], 1.0);
        assert_eq!(missing_position_residual[2], 0.0);
        let (_, _, overflow_residual) =
            ts_regression(&[f64::MAX, f64::MAX, -f64::MAX, f64::MAX], 3);
        assert_eq!(overflow_residual[2].to_bits(), 0xffd5_5555_5555_5555);
        assert_eq!(overflow_residual[3].to_bits(), 0x7fe5_5555_5555_5555);
    }

    #[test]
    fn expr_kernel_exact_ratio_rounding_uses_ties_to_even() {
        let two = BigUint::from(2_u8);
        assert_eq!(
            rounded_f64_from_big_ratio(&BigInt::one(), &two, -1074).to_bits(),
            0x0000_0000_0000_0000
        );
        assert_eq!(
            rounded_f64_from_big_ratio(&-BigInt::one(), &two, -1074).to_bits(),
            0x8000_0000_0000_0000
        );
        assert_eq!(
            rounded_f64_from_big_ratio(&BigInt::from(3_u8), &two, -1074).to_bits(),
            0x0000_0000_0000_0002
        );

        let normal_denominator = BigUint::one() << 53_usize;
        let even_lower_midpoint = &normal_denominator + BigUint::one();
        let odd_lower_midpoint = &normal_denominator + BigUint::from(3_u8);
        assert_eq!(
            rounded_f64_from_big_ratio(
                &BigInt::from_biguint(Sign::Plus, even_lower_midpoint),
                &normal_denominator,
                0,
            )
            .to_bits(),
            0x3ff0_0000_0000_0000
        );
        assert_eq!(
            rounded_f64_from_big_ratio(
                &BigInt::from_biguint(Sign::Plus, odd_lower_midpoint),
                &normal_denominator,
                0,
            )
            .to_bits(),
            0x3ff0_0000_0000_0002
        );

        assert_eq!(
            rounded_f64_from_big_sqrt_ratio(&BigUint::one(), &BigUint::from(4_u8), -2148, false,)
                .to_bits(),
            0x0000_0000_0000_0000
        );
        assert_eq!(
            rounded_f64_from_big_sqrt_ratio(
                &BigUint::from(9_u8),
                &BigUint::from(4_u8),
                -2148,
                false,
            )
            .to_bits(),
            0x0000_0000_0000_0002
        );
        let root_midpoint = &normal_denominator + BigUint::one();
        assert_eq!(
            rounded_f64_from_big_sqrt_ratio(
                &(&root_midpoint * &root_midpoint),
                &(&normal_denominator * &normal_denominator),
                0,
                false,
            )
            .to_bits(),
            0x3ff0_0000_0000_0000
        );
    }

    #[test]
    fn expr_kernel_finite_extremes_are_overflow_safe() {
        assert_eq!(nanmean(&[f64::MAX, f64::MAX]), f64::MAX);
        assert_eq!(
            nanmean(&[1.0e16, 1.0, -1.0e16]).to_bits(),
            (1.0_f64 / 3.0).to_bits()
        );
        assert_eq!(
            nanmean(&[-f64::from_bits(1), 0.0]).to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(nansum(&[f64::MAX, f64::MAX, -f64::MAX]), f64::MAX);
        assert_eq!(nanstd(&[f64::MAX, f64::MAX]), 0.0);
        assert_eq!(nanmedian(&[f64::MAX, f64::MAX]), f64::MAX);
        assert_eq!(nanquantile(&[-f64::MAX, f64::MAX], 0.5), 0.0);
        assert_eq!(sma(&[f64::MAX, f64::MAX], 1, 2.0)[1], f64::MAX);

        let min_subnormal = f64::from_bits(1);
        let tiny = 1.0e-308_f64;
        let next_down = f64::from_bits(tiny.to_bits() - 1);
        let max_next_down = f64::from_bits(f64::MAX.to_bits() - 1);
        assert_eq!(
            nanmean(&[f64::MAX, max_next_down, max_next_down]),
            max_next_down
        );
        assert!(nansum(&[f64::MAX, f64::MAX, -max_next_down]).is_infinite());
        let finite_sum_left = f64::from_bits(f64::MAX.to_bits() - 3);
        let finite_sum_right = f64::from_bits(f64::MAX.to_bits() - 6);
        assert_eq!(
            nansum(&[finite_sum_left, finite_sum_left, -finite_sum_right]),
            f64::MAX
        );
        let cancellation_left = f64::from_bits(f64::MAX.to_bits() - 1);
        let cancellation_right = f64::from_bits(f64::MAX.to_bits() - 2);
        assert_eq!(
            nansum(&[
                cancellation_left,
                cancellation_left,
                -cancellation_left,
                -cancellation_right,
            ]),
            2.0_f64.powi(971)
        );
        assert_eq!(nanstd(&[tiny, next_down]), min_subnormal);
        let offset_std = nanstd(&[
            9_999_999_999_999_978.0,
            9_999_999_999_999_982.0,
            9_999_999_999_999_978.0,
        ]);
        let exact_offset_std = (16.0_f64 / 3.0).sqrt();
        assert!((offset_std - exact_offset_std).abs() <= exact_offset_std * 4.0 * f64::EPSILON);
        assert_eq!(
            nanmedian(&[min_subnormal, 2.0 * min_subnormal]),
            2.0 * min_subnormal
        );
        assert_eq!(
            nanmedian(&[-min_subnormal, 2.0 * min_subnormal]).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            nanquantile(&[min_subnormal, 2.0 * min_subnormal], 0.5),
            2.0 * min_subnormal
        );
        assert_eq!(
            nanquantile(&[-min_subnormal, 2.0 * min_subnormal], 0.5).to_bits(),
            0.0_f64.to_bits()
        );

        let corr = ts_corr(&[0.0, 1.0e154], &[0.0, 1.0e154], 2);
        assert!((corr[1] - 1.0).abs() <= 4.0 * f64::EPSILON);

        let covariance = ts_cov(&[f64::MAX, f64::MAX], &[1.0, 2.0], 2);
        assert_eq!(covariance[1], 0.0);

        let mixed_scale_covariance = ts_cov(&[tiny, next_down], &[f64::MAX, f64::MAX / 2.0], 2);
        let expected_covariance = 2.220_446_049_250_313e-16;
        assert!(mixed_scale_covariance[1] > 0.0);
        assert!(
            (mixed_scale_covariance[1] - expected_covariance).abs()
                <= expected_covariance * 8.0 * f64::EPSILON
        );
        let offset_covariance = ts_cov(
            &[9_999_999_999_999_992.0, 9_999_999_999_999_988.0, 1.0e16],
            &[
                9_999_999_999_999_990.0,
                10_000_000_000_000_014.0,
                10_000_000_000_000_012.0,
            ],
            3,
        );
        let exact_offset_covariance = 28.0 / 3.0;
        assert!(
            (offset_covariance[2] - exact_offset_covariance).abs()
                <= exact_offset_covariance * 8.0 * f64::EPSILON
        );

        let (slope, rsq, residual) = ts_regression(&[f64::MAX, f64::MAX], 2);
        assert_eq!(slope[1], 0.0);
        assert!(rsq[1].is_nan());
        assert_eq!(residual[1], 0.0);
        let (tiny_slope, tiny_rsq, tiny_residual) = ts_regression(&[tiny, next_down], 2);
        assert_eq!(tiny_slope[1], -min_subnormal);
        assert_eq!(tiny_rsq[1], 1.0);
        assert_eq!(tiny_residual[1], 0.0);
        let (offset_slope, offset_rsq, offset_residual) = ts_regression(
            &[
                9_999_999_999_999_980.0,
                9_999_999_999_999_976.0,
                9_999_999_999_999_982.0,
            ],
            3,
        );
        assert_eq!(offset_slope[2], 1.0);
        assert!((offset_rsq[2] - 3.0 / 28.0).abs() <= 4.0 * f64::EPSILON);
        assert!((offset_residual[2] - 5.0 / 3.0).abs() <= 4.0 * f64::EPSILON);

        let decay = ts_decay_linear(&[f64::MAX, f64::MAX, -f64::MAX], 3);
        assert_eq!(decay[2], 0.0);
        assert_eq!(
            ts_decay_linear(&[1.0e16, 1.0, -1.0e16], 3)[2].to_bits(),
            0xc327_af4c_4a80_aaaa
        );
        assert_eq!(ts_decay_linear(&[1.0, 2.0, 3.0], i64::MAX as usize)[2], 2.0);
        let precise_decay = ts_decay_linear(&[f64::MAX, max_next_down, max_next_down], 3);
        assert_eq!(precise_decay[2], max_next_down);

        let precise_sma = sma(&[f64::MAX, max_next_down], 2, 1.5);
        assert_eq!(precise_sma[1], max_next_down);
        let exact_sma = sma(
            &[
                f64::from_bits(0xd087_a48e_62e5_e202),
                f64::from_bits(0xd0a8_09bf_d749_7620),
            ],
            1,
            -0.25,
        );
        assert_eq!(exact_sma[1].to_bits(), 0xd066_0fc8_9157_918a);

        let product = ts_product(&[f64::MAX, f64::MAX, 0.0], 3);
        assert_eq!(product[2], 0.0);
        assert_eq!(
            ts_product(&[-0.0, 1.0], 2)[1].to_bits(),
            (-0.0_f64).to_bits()
        );
        let recovered_product = ts_product(&[f64::MAX, f64::MAX, min_subnormal], 3);
        let expected_product = (f64::MAX * min_subnormal) * f64::MAX;
        assert!(recovered_product[2].is_finite());
        assert!(
            (recovered_product[2] - expected_product).abs()
                <= expected_product * 8.0 * f64::EPSILON
        );
        let rounded_product = ts_product(&[min_subnormal, 0.75, f64::MAX], 3);
        let expected_rounded_product = (min_subnormal * f64::MAX) * 0.75;
        assert_eq!(rounded_product[2], expected_rounded_product);
        let midpoint_product = ts_product(&[min_subnormal, 0.5, 1.5], 3);
        assert_eq!(midpoint_product[2], min_subnormal);
        let exact_three_factor_product = ts_product(
            &[
                -f64::from_bits(0x44e8_2d25_6b17_1cae),
                -f64::from_bits(0x4675_b9aa_9414_06ca),
                f64::from_bits(0x4239_7aac_1baf_8c28),
            ],
            3,
        );
        assert_eq!(
            exact_three_factor_product[2].to_bits(),
            0x4dba_2350_183b_a60f
        );

        let scaled = cs_scale(&[vec![-1.0e308], vec![1.0e308]]);
        assert_eq!(scaled[0][0], -0.5);
        assert_eq!(scaled[1][0], 0.5);
        let tiny_scaled = cs_scale(&[vec![tiny], vec![next_down]]);
        assert_eq!(tiny_scaled[0][0], 0.5);
        assert_eq!(tiny_scaled[1][0], -0.5);

        let zscore = cs_zscore(&[vec![f64::MAX], vec![f64::MAX / 2.0]]);
        let expected = 1.0 / 2.0_f64.sqrt();
        assert!((zscore[0][0] - expected).abs() <= 4.0 * f64::EPSILON);
        assert!((zscore[1][0] + expected).abs() <= 4.0 * f64::EPSILON);
        let tiny_zscore = cs_zscore(&[vec![tiny], vec![next_down]]);
        assert!((tiny_zscore[0][0] - expected).abs() <= 4.0 * f64::EPSILON);
        assert!((tiny_zscore[1][0] + expected).abs() <= 4.0 * f64::EPSILON);

        let winsor = std::panic::catch_unwind(|| cs_winsor(&[vec![f64::MAX], vec![f64::MAX]], 3.0))
            .expect("finite winsor inputs must not panic");
        assert_eq!(winsor, vec![vec![f64::MAX], vec![f64::MAX]]);
        let tiny_winsor = cs_winsor(&[vec![tiny], vec![next_down]], 0.5);
        assert_eq!(tiny_winsor, vec![vec![tiny], vec![next_down]]);

        let residual = cs_cap_neu(
            &[vec![f64::MAX], vec![f64::MAX]],
            &[vec![1.0], vec![std::f64::consts::E]],
        );
        assert_eq!(residual, vec![vec![0.0], vec![0.0]]);
        let tiny_residual = cs_cap_neu(
            &[vec![tiny], vec![next_down]],
            &[vec![1.0], vec![std::f64::consts::E]],
        );
        assert_eq!(tiny_residual, vec![vec![0.0], vec![0.0]]);
    }

    #[test]
    fn expr_kernel_zero_window_is_defensively_non_panicking() {
        let x = [1.0, 2.0, 4.0];
        let y = [2.0, 3.0, 8.0];
        let same = |left: &[f64], right: &[f64]| {
            left.iter()
                .zip(right)
                .all(|(left, right)| (left.is_nan() && right.is_nan()) || left == right)
        };
        assert!(same(&ts_cov(&x, &y, 0), &ts_cov(&x, &y, 1)));
        assert!(same(&ts_corr(&x, &y, 0), &ts_corr(&x, &y, 1)));
        let zero = ts_regression(&x, 0);
        let one = ts_regression(&x, 1);
        assert!(same(&zero.0, &one.0));
        assert!(same(&zero.1, &one.1));
        assert!(same(&zero.2, &one.2));
    }

    #[test]
    fn expr_kernel_count_decay_and_sma_semantics() {
        assert_eq!(ts_count(&[f64::NAN, f64::NAN], 2), vec![0.0, 0.0]);
        assert_eq!(ts_decay_linear(&[1.0, 2.0], 3), vec![1.0, 1.6]);
        assert_eq!(sma(&[1.0, 2.0], 1, 2.0), vec![1.0, 3.0]);
        let cumulative = cumulative_sum(&[-0.0, f64::NAN, 2.0]);
        assert_eq!(cumulative[0].to_bits(), (-0.0_f64).to_bits());
        assert!(cumulative[1].is_nan());
        assert_eq!(cumulative[2], 2.0);
    }

    #[test]
    fn expr_kernel_elem_missing_and_signed_zero_semantics() {
        let sign = unary_value(-0.0, "sign").expect("registered unary operator");
        assert_eq!(sign.to_bits(), 0.0f64.to_bits());
        assert!(
            unary_value(f64::NAN, "sign")
                .expect("registered unary operator")
                .is_nan()
        );
        assert!(
            binary_value(f64::NAN, 2.0, "min")
                .expect("registered binary operator")
                .is_nan()
        );
        assert!(
            binary_value(2.0, f64::NAN, "max")
                .expect("registered binary operator")
                .is_nan()
        );
    }

    #[test]
    fn expr_kernel_quantile_domain_is_fail_closed() {
        assert!(nanquantile(&[1.0, 2.0], -0.1).is_nan());
        assert!(nanquantile(&[1.0, 2.0], 1.1).is_nan());
        assert!(nanquantile(&[1.0, 2.0], f64::NAN).is_nan());
    }

    #[test]
    fn expr_kernel_median_and_quantile_preserve_stable_numeric_zero_order() {
        let positive_zero_middle = [0.0, -0.0, -1.0];
        let negative_zero_middle = [0.0, -0.0, 1.0];

        assert_eq!(
            nanmedian(&positive_zero_middle).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            nanquantile(&positive_zero_middle, 0.5).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            nanmedian(&negative_zero_middle).to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            nanquantile(&negative_zero_middle, 0.5).to_bits(),
            (-0.0_f64).to_bits()
        );
    }

    #[test]
    fn expr_kernel_cap_neutralization_excludes_invalid_fit_observations() {
        let panel = vec![
            vec![1.0],
            vec![3.0],
            vec![5.0],
            vec![7.0],
            vec![8.0],
            vec![f64::INFINITY],
            vec![f64::NAN],
            vec![9.0],
            vec![10.0],
        ];
        let cap = vec![
            vec![2.0],
            vec![2.0],
            vec![2.0],
            vec![0.0],
            vec![-1.0],
            vec![2.0],
            vec![2.0],
            vec![f64::INFINITY],
            vec![f64::NAN],
        ];

        let residual = cs_cap_neu(&panel, &cap);
        assert_eq!(residual[0][0], -2.0);
        assert_eq!(residual[1][0], 0.0);
        assert_eq!(residual[2][0], 2.0);
        for excluded in &residual[3..] {
            assert!(excluded[0].is_nan());
        }
    }

    #[test]
    fn expr_kernel_cross_section_aggregates_broadcast_over_missing_cells() {
        let panel = vec![
            vec![1.0, f64::NAN],
            vec![f64::NAN, f64::NAN],
            vec![3.0, f64::NAN],
        ];
        let cases = [
            (CsAgg::Mean, 2.0),
            (CsAgg::Sum, 4.0),
            (CsAgg::Max, 3.0),
            (CsAgg::Min, 1.0),
            (CsAgg::Median, 2.0),
            (CsAgg::Quantile(0.25), 1.5),
        ];

        for (kind, expected) in cases {
            let aggregate = cs_aggregate(&panel, kind);
            for instrument in aggregate {
                assert_eq!(instrument[0], expected);
                assert!(instrument[1].is_nan());
            }
        }
    }

    /// Hand-computed anchors for the exact pairwise correlation/covariance
    /// class (differential refactor evidence 2026-11-15).
    ///
    /// Two complete pairs always give Pearson exactly +-1 and sample
    /// covariance exactly (x1-x2)(y1-y2)/2, independent of the offset
    /// magnitude; a constant input series has a zero denominator and yields
    /// NaN.  Pairwise-complete windows drop positions where either input is
    /// Missing.  These values are the mathematical definition, not a port of
    /// another implementation.
    #[test]
    fn expr_kernel_ts_corr_cov_pairwise_exact_hand_values() {
        assert_eq!(ts_corr(&[1.0, 2.0], &[3.0, 5.0], 2)[1], 1.0);
        assert_eq!(ts_corr(&[1.0, 2.0], &[5.0, 3.0], 2)[1], -1.0);
        // Near-constant two-point windows: the two centred deviations are
        // small but exactly representable differences of the inputs; the
        // canonical quotient is exactly -1.  A naive two-pass float64 means
        // loses them and returns -0.7071..., which is not the Pearson value.
        let near = ts_corr(&[25.9, 25.900_000_000_000_002], &[112.83, 112.11], 2);
        assert_eq!(near[1], -1.0);
        // Pairwise complete: x has a hole at row 1, leaving rows 2 and 3 as
        // the only usable pairs in the width-3 window.
        let pairs = ts_corr(&[1.0, f64::NAN, 3.0, 4.0], &[1.0, 2.0, 3.0, 4.0], 3);
        assert_eq!(pairs[2], 1.0);
        assert_eq!(pairs[3], 1.0);
        // Zero dispersion on either side -> NaN.
        assert!(ts_corr(&[2.0, 2.0, 2.0], &[1.0, 2.0, 3.0], 3)[2].is_nan());
        assert!(ts_corr(&[1.0, 2.0, 3.0], &[7.0, 7.0, 7.0], 3)[2].is_nan());
        // Covariance: (1,2),(2,4),(3,6) -> sum dx*dy = 4, ddof=1 -> 2.
        assert_eq!(ts_cov(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0], 3)[2], 2.0);
        // Pairwise (1,2),(3,6): centred products 2 and 2 -> 4/(2-1) = 4.
        assert_eq!(ts_cov(&[1.0, f64::NAN, 3.0], &[2.0, 4.0, 6.0], 3)[2], 4.0);
    }

    /// Hand-computed anchors for the A-20/A-22 recurrence class.
    ///
    /// sma/ts_ema_var round `alpha*x + (1-alpha)*state` once, carrying state
    /// across Missing rows; ts_ewm_mean uses the source Pandas weight
    /// recurrence (seed on first present, decay old_weight on every physical
    /// row, carry the prior mean on Missing, com==1 new weight).  The
    /// differential attributed long-horizon drift to this class; the actual
    /// source was a reference panel that started a year earlier, so these
    /// values pin the arithmetic itself.
    #[test]
    fn expr_kernel_sma_and_source_ewm_hand_values() {
        // alpha=1/2; row 1 Missing keeps state; row 2 = 0.5*2 + 0.5*1 = 1.5.
        let simple = sma(&[1.0, f64::NAN, 2.0], 2, 0.5);
        assert_eq!(simple.len(), 3);
        assert_eq!(simple[0], 1.0);
        assert!(simple[1].is_nan());
        assert_eq!(simple[2], 1.5);
        // alpha=1/2 on a present sequence: 1, 1.5, 2.25.
        assert_eq!(sma(&[1.0, 2.0, 3.0], 1, 0.5), vec![1.0, 1.5, 2.25]);
        // A-22 alpha=0.5: com=1, old_factor=0.5, eff=0.5.
        // seed 1; Missing row decays old_weight to 0.5 and carries 1;
        // next present: new_weight=1-0.25=0.75,
        // (0.25*1 + 0.75*2)/(0.25+0.75) = 1.75.
        let ewm = source_ewm_mean(&[1.0, f64::NAN, 2.0], 0.5).unwrap();
        assert_eq!(ewm, vec![1.0, 1.0, 1.75]);
        // Equal current preserves weighted bits and resets old_weight.
        assert_eq!(source_ewm_mean(&[2.0, 2.0], 0.5).unwrap(), vec![2.0, 2.0]);
    }

    /// Hand-computed anchors for A-23 exact paired OLS.
    ///
    /// An exactly constant predictor is Missing for both outputs.  A merely
    /// near-collinear predictor is not: the exact statistics define a finite
    /// (large) slope, and the intercept rounds the complete exact ratio, not
    /// `y_mean - rounded_slope * x_mean`.  No epsilon threshold is applied.
    #[test]
    fn expr_kernel_ts_ols_exact_constant_and_near_collinear() {
        assert!(ts_ols_slope(&[1.0, 2.0], &[5.0, 5.0], 2)[1].is_nan());
        assert!(ts_ols_intercept(&[1.0, 2.0], &[5.0, 5.0], 2)[1].is_nan());
        let slope = ts_ols_slope(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0], 3)[2];
        assert_eq!(slope, 1.0);
        assert_eq!(
            ts_ols_intercept(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0], 3)[2],
            0.0
        );
        // Witness from the Q1 differential: two predictor bits one ULP apart.
        let y1 = f64::from_bits(0x3ff8_c2a7_aadb_df19);
        let y2 = f64::from_bits(0x3ffa_a3b9_d023_5460);
        let x1 = f64::from_bits(0x3fe6_a09e_667f_3bbb);
        let x2 = f64::from_bits(0x3fe6_a09e_667f_3bcc);
        let slope = ts_ols_slope(&[y1, y2], &[x1, x2], 2)[1];
        let intercept = ts_ols_intercept(&[y1, y2], &[x1, x2], 2)[1];
        assert_eq!(slope.to_bits(), 0x42cc_4c5c_8bbb_9ac4);
        assert_eq!(intercept.to_bits(), 0xc2c4_0289_8278_8073);
        // The two input differences are exact (Sterbenz), so f64 division is
        // the correctly rounded slope.  The complete exact intercept rounds
        // one ULP away from y1 - rounded_slope*x1.
        let rounded_slope = (y2 - y1) / (x2 - x1);
        assert_eq!(slope, rounded_slope);
        let rounded_intercept = y1 - rounded_slope * x1;
        assert_ne!(intercept.to_bits(), rounded_intercept.to_bits());
    }

    /// Hand-computed anchors for the A-12 rank class: missing values do not
    /// participate in the denominator, ties share the average rank, and a
    /// one-name cross-section is 0.5.  The differential's rank mismatches were
    /// inputs that differed by one ULP, not a denominator rule.
    #[test]
    fn expr_kernel_cs_rank_ties_and_participation_hand_values() {
        let panel = vec![vec![1.0], vec![2.0], vec![2.0], vec![4.0]];
        let ranked = cs_rank(&panel);
        assert_eq!(ranked[0][0], 0.0);
        // Tied 2s average rank (2+3)/2 = 2.5 -> (2.5-1)/(4-1) = 0.5.
        assert_eq!(ranked[1][0], 0.5);
        assert_eq!(ranked[2][0], 0.5);
        assert_eq!(ranked[3][0], 1.0);
        let with_missing = vec![vec![1.0], vec![f64::NAN], vec![2.0], vec![2.0], vec![4.0]];
        let ranked = cs_rank(&with_missing);
        assert!(ranked[1][0].is_nan());
        assert_eq!(ranked[0][0], 0.0);
        // n = 4 valid: tied 2s average rank 2.5 -> (2.5-1)/(4-1) = 0.5.
        assert_eq!(ranked[2][0], 0.5);
        assert_eq!(ranked[3][0], 0.5);
        assert_eq!(ranked[4][0], 1.0);
        assert_eq!(cs_rank(&vec![vec![9.0]])[0][0], 0.5);
    }

    /// Exact rolling totals round the exact sum once, so cancellation order
    /// cannot flip a downstream rank tie.  Naive left-to-right addition of
    /// 1e16 + 1 - 1e16 gives 0; the exact sum is 1.
    #[test]
    fn expr_kernel_rolling_totals_round_exact_sum_once() {
        assert_eq!(ts_sum(&[1.0e16, 1.0, -1.0e16], 3)[2], 1.0);
        assert_eq!(ts_mean(&[1.0e16, 1.0, -1.0e16], 3)[2], 1.0 / 3.0);
    }
}
