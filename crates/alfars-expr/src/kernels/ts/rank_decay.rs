//! Rolling linear decay, exact dynamic-limb sliding product, SMA/EMA, rank, and rank correlation.
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy sliding-limb and decay window loops"
)]

use ndarray::{Array2, ArrayView2};
use num_bigint::BigInt;
use num_traits::{Signed, Zero};

use crate::kernels::contiguous_row_major;
use crate::numerics::dd::{DD_UNIT, Dd, SAFE_MAX, SAFE_MIN, certify_f64, two_prod};
use crate::numerics::exact::{exact_finite_weighted_mean, finite_binary_integer};

#[cfg(test)]
use super::rolling::{avg_rank_of_window, windowed};
use super::rolling::{bool01, eval_column_blocks, fill_col_window, shape_panel};

pub(super) fn exact_window_decay_linear(slice: &[f64], w: usize) -> f64 {
    let m = slice.len();
    let mut weighted = Vec::with_capacity(m);
    for (j, &v) in slice.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        let Ok(weight) = u64::try_from(w - (m - 1 - j)) else {
            return f64::NAN;
        };
        weighted.push((v, weight));
    }
    if weighted.is_empty() {
        return f64::NAN;
    }
    if weighted.iter().any(|(value, _)| !value.is_finite()) {
        let numerator: f64 = weighted
            .iter()
            .map(|(value, weight)| *value * (*weight as f64))
            .sum();
        let denominator: f64 = weighted.iter().map(|(_, weight)| *weight as f64).sum();
        return numerator / denominator;
    }
    exact_finite_weighted_mean(&weighted)
}

/// Unified row-major O(1)-sliding certified Double-Double `ts_decay_linear` / `ts_wma`.
///
/// Tracks inductive running error bounds `(err_s, err_ws)` across every update
/// (including `ws = ws - s` on zero/small rows, preventing unbounded O(r) drift
/// after an expired dynamic-range spike) and periodically re-anchors `(s, ws)`
/// from the active `w`-element window every `REANCHOR_INTERVAL` rows.
/// Windows exceeding `2^52` bypass DD weight rounding and invoke the exact 35-limb
/// superaccumulator directly.
pub(crate) fn panel_ts_decay_linear(x: ArrayView2<'_, f64>, w: usize) -> Array2<f64> {
    const MAX_EXACT_DD_WEIGHT: usize = 1_usize << 52;
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let w = w.max(1);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut col_win = Vec::with_capacity(w.min(n_rows));
    if w > MAX_EXACT_DD_WEIGHT {
        for r in 0..n_rows {
            let start = r + 1 - w.min(r + 1);
            let row_out = &mut out[r * n_instr..(r + 1) * n_instr];
            for i in 0..n_instr {
                fill_col_window(&mut col_win, &data, n_instr, i, start, r);
                row_out[i] = exact_window_decay_linear(&col_win, w);
            }
        }
        return shape_panel(n_rows, n_instr, out);
    }

    let w_f = w as f64;
    let w_u128 = w as u128;
    let reanchor_interval = w.saturating_mul(4).max(256);

    let mut s_hi = vec![0.0_f64; n_instr];
    let mut s_lo = vec![0.0_f64; n_instr];
    let mut w_hi = vec![0.0_f64; n_instr];
    let mut w_lo = vec![0.0_f64; n_instr];
    let mut err_s = vec![0.0_f64; n_instr];
    let mut err_ws = vec![0.0_f64; n_instr];
    let mut cum_abs = vec![0.0_f64; n_instr];
    let mut count = vec![0_u128; n_instr];
    let mut nz_count = vec![0_usize; n_instr];
    let mut den_sum = vec![0_u128; n_instr];
    let mut dirty = vec![false; n_instr];

    for r in 0..n_rows {
        let row_off = r * n_instr;
        let row_in = &data[row_off..row_off + n_instr];
        let row_out = &mut out[row_off..row_off + n_instr];
        let periodic_reanchor = r >= w && r % reanchor_interval == 0;
        let start = r + 1 - w.min(r + 1);
        if r >= w {
            let old_in = &data[(r - w) * n_instr..(r - w + 1) * n_instr];
            for i in 0..n_instr {
                let old = old_in[i];
                if !old.is_nan() {
                    if old != 0.0 {
                        let prev_s = Dd {
                            hi: s_hi[i],
                            lo: s_lo[i],
                        };
                        let ns = prev_s.add_f64(-old);
                        err_s[i] += (prev_s.hi.abs() + old.abs() + ns.hi.abs()) * (4.0 * DD_UNIT);
                        s_hi[i] = ns.hi;
                        s_lo[i] = ns.lo;

                        let prev_w = Dd {
                            hi: w_hi[i],
                            lo: w_lo[i],
                        };
                        let nw = prev_w.add_f64(-old);
                        err_ws[i] += (prev_w.hi.abs() + old.abs() + nw.hi.abs()) * (4.0 * DD_UNIT);
                        w_hi[i] = nw.hi;
                        w_lo[i] = nw.lo;

                        cum_abs[i] += old.abs();
                        nz_count[i] -= 1;
                        dirty[i] = true;
                    }
                    count[i] -= 1;
                    den_sum[i] -= 1;
                }
            }
        }
        for i in 0..n_instr {
            let mut s = Dd {
                hi: s_hi[i],
                lo: s_lo[i],
            };
            let prev_w = Dd {
                hi: w_hi[i],
                lo: w_lo[i],
            };
            let mut ws = prev_w.sub(s);
            let mut es = err_s[i];
            let mut ews =
                err_ws[i] + es + (prev_w.hi.abs() + s.hi.abs() + ws.hi.abs()) * (4.0 * DD_UNIT);
            let mut d = den_sum[i] - count[i];
            let v = row_in[i];
            if !v.is_nan() {
                if v != 0.0 {
                    let prev_s_abs = s.hi.abs();
                    s = s.add_f64(v);
                    es += (prev_s_abs + v.abs() + s.hi.abs()) * (4.0 * DD_UNIT);
                    let (p_hi, p_lo) = two_prod(v, w_f);
                    let prev_ws_abs = ws.hi.abs();
                    ws = ws.add(Dd { hi: p_hi, lo: p_lo });
                    ews += (prev_ws_abs + p_hi.abs() + ws.hi.abs()) * (4.0 * DD_UNIT);
                    cum_abs[i] += v.abs();
                    nz_count[i] += 1;
                }
                count[i] += 1;
                d += w_u128;
            }
            if d == 0 {
                s_hi[i] = 0.0;
                s_lo[i] = 0.0;
                w_hi[i] = 0.0;
                w_lo[i] = 0.0;
                err_s[i] = 0.0;
                err_ws[i] = 0.0;
                cum_abs[i] = 0.0;
                nz_count[i] = 0;
                den_sum[i] = 0;
                dirty[i] = false;
                row_out[i] = f64::NAN;
                continue;
            }
            // Exact O(1) fast path when every finite entry in the active window is 0.0
            // (eliminates 35-limb fallback cascade on sparse / binary 0-1 inputs).
            if nz_count[i] == 0 {
                s_hi[i] = 0.0;
                s_lo[i] = 0.0;
                w_hi[i] = 0.0;
                w_lo[i] = 0.0;
                err_s[i] = 0.0;
                err_ws[i] = 0.0;
                cum_abs[i] = 0.0;
                den_sum[i] = d;
                dirty[i] = false;
                row_out[i] = 0.0;
                continue;
            }
            if periodic_reanchor && dirty[i] {
                let m = r - start + 1;
                let mut rs = Dd::zero();
                let mut rws = Dd::zero();
                let mut res = 0.0_f64;
                let mut rews = 0.0_f64;
                let mut rc = 0.0_f64;
                for j in 0..m {
                    let val = data[(start + j) * n_instr + i];
                    if !val.is_nan() && val != 0.0 {
                        let wt = (w - (m - 1 - j)) as f64;
                        let ps = rs.hi.abs();
                        rs = rs.add_f64(val);
                        res += (ps + val.abs() + rs.hi.abs()) * (4.0 * DD_UNIT);
                        let (ph, pl) = two_prod(val, wt);
                        let pw = rws.hi.abs();
                        rws = rws.add(Dd { hi: ph, lo: pl });
                        rews += (pw + ph.abs() + rws.hi.abs()) * (4.0 * DD_UNIT);
                        rc += val.abs();
                    }
                }
                s = rs;
                ws = rws;
                es = res;
                ews = rews;
                cum_abs[i] = rc;
                dirty[i] = false;
            }
            s_hi[i] = s.hi;
            s_lo[i] = s.lo;
            w_hi[i] = ws.hi;
            w_lo[i] = ws.lo;
            err_s[i] = es;
            err_ws[i] = ews;
            den_sum[i] = d;
            let mut cert = if d <= (1_u128 << 53) {
                let d_f = d as f64;
                let q = ws.div_f64(d_f);
                let total_err = ews + ws.hi.abs() * (2.0 * DD_UNIT);
                certify_f64(q, total_err / d_f)
            } else {
                None
            };
            if cert.is_none() && dirty[i] && d <= (1_u128 << 53) {
                let m = r - start + 1;
                let mut rs = Dd::zero();
                let mut rws = Dd::zero();
                let mut res = 0.0_f64;
                let mut rews = 0.0_f64;
                let mut rc = 0.0_f64;
                for j in 0..m {
                    let val = data[(start + j) * n_instr + i];
                    if !val.is_nan() && val != 0.0 {
                        let wt = (w - (m - 1 - j)) as f64;
                        let ps = rs.hi.abs();
                        rs = rs.add_f64(val);
                        res += (ps + val.abs() + rs.hi.abs()) * (4.0 * DD_UNIT);
                        let (ph, pl) = two_prod(val, wt);
                        let pw = rws.hi.abs();
                        rws = rws.add(Dd { hi: ph, lo: pl });
                        rews += (pw + ph.abs() + rws.hi.abs()) * (4.0 * DD_UNIT);
                        rc += val.abs();
                    }
                }
                s_hi[i] = rs.hi;
                s_lo[i] = rs.lo;
                w_hi[i] = rws.hi;
                w_lo[i] = rws.lo;
                err_s[i] = res;
                err_ws[i] = rews;
                cum_abs[i] = rc;
                dirty[i] = false;
                let d_f = d as f64;
                let q = rws.div_f64(d_f);
                let total_err = rews + rws.hi.abs() * (2.0 * DD_UNIT);
                cert = certify_f64(q, total_err / d_f);
            }
            if let Some(val) = cert {
                row_out[i] = val;
            } else {
                fill_col_window(&mut col_win, &data, n_instr, i, start, r);
                row_out[i] = exact_window_decay_linear(&col_win, w);
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Column-blocked single-pass `ts_rank` (bit-exact with `avg_rank_of_window`).
pub(crate) fn panel_ts_rank(x: ArrayView2<'_, f64>, w: usize) -> Array2<f64> {
    let w = w.max(1);
    eval_column_blocks(x, |col, out| {
        let n_col = col.len();
        for r in 0..n_col {
            let value = col[r];
            if value.is_nan() {
                out[r] = f64::NAN;
                continue;
            }
            let start = r + 1 - w.min(r + 1);
            let mut n = 0_usize;
            let mut less = 0_usize;
            let mut equal = 0_usize;
            for &v in &col[start..=r] {
                if !v.is_nan() {
                    n += 1;
                    if v < value {
                        less += 1;
                    } else if v == value {
                        equal += 1;
                    }
                }
            }
            out[r] = if n <= 1 {
                0.5
            } else {
                let rank = (less as f64) + ((equal as f64) + 1.0) / 2.0;
                (rank - 1.0) / ((n as f64) - 1.0)
            };
        }
    })
}

/// Column-blocked exact sliding `ts_product` eliminating strided column copies.
pub(crate) fn panel_ts_product(x: ArrayView2<'_, f64>, w: usize) -> Array2<f64> {
    eval_column_blocks(x, |col, out| {
        let res = ts_product(col, w);
        out.copy_from_slice(&res);
    })
}

#[cfg(test)]
pub(crate) fn ts_rank(x: &[f64], w: usize) -> Vec<f64> {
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

fn divide_dynamic_limbs_exact(limbs: &mut Vec<u64>, divisor: u64) -> bool {
    if divisor == 0 {
        return false;
    }
    let mut remainder = 0_u128;
    for limb in limbs.iter_mut().rev() {
        let numerator = (remainder << 64) | u128::from(*limb);
        *limb = (numerator / u128::from(divisor)) as u64;
        remainder = numerator % u128::from(divisor);
    }
    while limbs.len() > 1 && limbs.last() == Some(&0) {
        limbs.pop();
    }
    remainder == 0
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

pub(crate) fn finite_product(values: &[f64]) -> f64 {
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
    corrupted: bool,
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
                if !divide_dynamic_limbs_exact(&mut self.limbs, significand) {
                    self.corrupted = true;
                }
                self.binary_exponent -= value_exponent;
            }
        }
    }

    fn value(&self) -> f64 {
        if self.present == 0 || self.corrupted {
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

pub(crate) fn ts_product(x: &[f64], w: usize) -> Vec<f64> {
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
        corrupted: false,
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
pub(crate) fn ts_product_sliding_reference(x: &[f64], w: usize) -> Vec<f64> {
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

/// Select inclusive descending-score prefixes by exact binary64 mass, then
/// return endpoint membership or an oldest-first rounded payload sum (A-25).
pub(crate) fn ts_mass_selection(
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

/// Certified zero-allocation 106-bit Double-Double single SMA recurrence step
/// `RN(alpha * current + previous - alpha * previous)`, bit-identical to
/// `exact_sma_step` via `certify_f64` with exact dynamic-limb fallback on
/// subnormal/overflow/half-ULP ties.
#[inline]
fn certified_sma_step(alpha: f64, current: f64, previous: f64) -> f64 {
    if current == previous {
        return if current == 0.0 { 0.0 } else { current };
    }
    if alpha == 0.0 {
        return if previous == 0.0 { 0.0 } else { previous };
    }
    if alpha == 1.0 {
        return if current == 0.0 { 0.0 } else { current };
    }
    if alpha.abs() <= SAFE_MAX && current.abs() <= SAFE_MAX && previous.abs() <= SAFE_MAX {
        let (ax_hi, ax_lo) = two_prod(alpha, current);
        let (as_hi, as_lo) = two_prod(alpha, previous);
        let ax_exact = current == 0.0 || (ax_hi.abs() >= SAFE_MIN && ax_hi.abs() <= SAFE_MAX);
        let as_exact = previous == 0.0 || (as_hi.abs() >= SAFE_MIN && as_hi.abs() <= SAFE_MAX);
        if ax_exact && as_exact {
            let diff = Dd {
                hi: ax_hi,
                lo: ax_lo,
            }
            .sub(Dd {
                hi: as_hi,
                lo: as_lo,
            });
            let res = Dd::from_f64(previous).add(diff);
            let err = (ax_hi.abs() + as_hi.abs() + previous.abs() + diff.hi.abs() + res.hi.abs())
                * (8.0 * DD_UNIT);
            if let Some(val) = certify_f64(res, err) {
                return val;
            }
        }
    }
    exact_sma_step(alpha, current, previous)
}

/// Unified row-major zero-allocation certified 106-bit DD `sma` / `ema` / `ts_ema_var` kernel.
///
/// Bit-for-bit identical to per-column `sma_with_min_samples` (`exact_sma_step`),
/// streaming across all instruments in unit-stride row-major order.
pub(crate) fn panel_ts_sma(x: ArrayView2<'_, f64>, alpha: f64, min_samples: usize) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut state = vec![f64::NAN; n_instr];
    let mut seen = vec![0_usize; n_instr];
    let min_n = min_samples.max(1);
    let alpha_finite = alpha.is_finite();

    for r in 0..n_rows {
        let row_off = r * n_instr;
        let row_in = &data[row_off..row_off + n_instr];
        let row_out = &mut out[row_off..row_off + n_instr];
        for i in 0..n_instr {
            let xi = row_in[i];
            if xi.is_nan() {
                row_out[i] = f64::NAN;
            } else {
                let cnt = seen[i] + 1;
                seen[i] = cnt;
                let prev = state[i];
                let next = if prev.is_nan() {
                    xi
                } else if alpha_finite && xi.is_finite() && prev.is_finite() {
                    certified_sma_step(alpha, xi, prev)
                } else {
                    alpha * xi + (1.0 - alpha) * prev
                };
                state[i] = next;
                row_out[i] = if cnt >= min_n { next } else { f64::NAN };
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

#[cfg(test)]
pub(crate) fn sma(x: &[f64], w: usize, alpha: f64) -> Vec<f64> {
    sma_with_min_samples(x, w, alpha, 1)
}

#[cfg(test)]
pub(crate) fn sma_with_min_samples(
    x: &[f64],
    w: usize,
    alpha: f64,
    min_samples: usize,
) -> Vec<f64> {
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
                certified_sma_step(a, x[i], s)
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
#[cfg(test)]
pub(crate) fn ema(x: &[f64], span: usize, min_samples: usize) -> Vec<f64> {
    let alpha = 2.0 / (span.max(1) as f64 + 1.0);
    sma_with_min_samples(x, span, alpha, min_samples)
}

/// Source EWM profile (A-22): each named operation rounds separately.
/// Do not fuse products, shortcut alpha endpoints, or reuse the old SMA kernel.
pub(crate) fn source_ewm_mean(
    x: &[f64],
    supplied_alpha: f64,
) -> Result<Vec<f64>, crate::error::FactorError> {
    use crate::error::FactorError;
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
pub(crate) fn ts_rankcorr(y: &[f64], x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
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

/// Row-major exponentially decayed moving average over trailing window `[t - w + 1 ..= t]`:
///
/// ```text
/// ts_decay_exp(x, w, d)_t = sum_{k=0}^{min(t, w-1)} d^k * x_{t-k} * 1_{finite(x_{t-k})}
///                         / sum_{k=0}^{min(t, w-1)} d^k * 1_{finite(x_{t-k})}
/// ```
///
/// With `d = 0.9` this matches Guotai Junan Alpha191 `WMA(A, n)` verbatim; with `d = 1.0`
/// it matches `ts_mean(x, w, min_samples)`. Zero per-cell heap allocations.
pub(crate) fn panel_ts_decay_exp(
    x: ArrayView2<'_, f64>,
    w: usize,
    decay: f64,
    min_samples: usize,
) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if !decay.is_finite() || decay <= 0.0 || decay > 1.0 || w == 0 {
        return shape_panel(n_rows, n_instr, out);
    }
    let data = contiguous_row_major(x);
    let eff_w = w.min(n_rows);
    let min_n = min_samples.max(1);

    let mut weights = Vec::with_capacity(eff_w);
    for k in 0..eff_w {
        let wk = match i32::try_from(k) {
            Ok(ki) => decay.powi(ki),
            Err(_) => decay.powf(k as f64),
        };
        weights.push(wk);
    }

    let mut num = vec![0.0_f64; n_instr];
    let mut den = vec![0.0_f64; n_instr];
    let mut cnt = vec![0_usize; n_instr];

    for r in 0..n_rows {
        num.fill(0.0);
        den.fill(0.0);
        cnt.fill(0);
        let m = eff_w.min(r + 1);
        for k in 0..m {
            let wk = weights[k];
            let src_row = &data[(r - k) * n_instr..(r - k + 1) * n_instr];
            for i in 0..n_instr {
                let v = src_row[i];
                if v.is_finite() {
                    num[i] += wk * v;
                    den[i] += wk;
                    cnt[i] += 1;
                }
            }
        }
        let dst_row = &mut out[r * n_instr..(r + 1) * n_instr];
        for i in 0..n_instr {
            if cnt[i] >= min_n && den[i] > 0.0 {
                let val = num[i] / den[i];
                if val.is_finite() {
                    dst_row[i] = val;
                }
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}
