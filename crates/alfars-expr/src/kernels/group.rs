//! Per-date grouped cross-sectional statistics (CR-202 L2).
//!
//! Group keys are ordinary numeric values with exact `f64` equality
//! (`-0.0 == +0.0`); a NaN key joins no group. Every member of a group shares
//! one key at one date; statistics are exact and rounded once.
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy grouped cross-sectional partition loops"
)]

use num_bigint::{BigInt, BigUint};
use num_traits::{Signed, Zero};

use crate::error::FactorError;
use crate::numerics::exact::{
    finite_binary_integer, finite_moments, interpolate_finite, rounded_f64_from_big_ratio,
    rounded_f64_from_big_sqrt_ratio, stable_numeric_sort,
};

/// Partition `members` (row indices) by exact key value.
///
/// Rows whose key is NaN join no group. Ties on the key share one group;
/// signed zeros are equal because the comparison is numeric. The returned
/// member lists are in stable input order within each group and the groups
/// themselves are ordered by their least member index, so callers never
/// depend on input permutation for group identity.
pub(crate) fn partition_by_key_rows(key: &[f64], members: &[usize]) -> Vec<Vec<usize>> {
    let mut ordered = members
        .iter()
        .copied()
        .filter(|&index| key.get(index).copied().is_some_and(|v| !v.is_nan()))
        .collect::<Vec<_>>();
    ordered.sort_by(|left, right| {
        let lk = key.get(*left).copied().unwrap_or(f64::NAN);
        let rk = key.get(*right).copied().unwrap_or(f64::NAN);
        lk.partial_cmp(&rk)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.cmp(right))
    });
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut start = 0;
    while start < ordered.len() {
        let Some(&first_idx) = ordered.get(start) else {
            break;
        };
        let first_key = key.get(first_idx).copied().unwrap_or(f64::NAN);
        let mut end = start + 1;
        while ordered
            .get(end)
            .and_then(|&idx| key.get(idx))
            .is_some_and(|&v| v == first_key)
        {
            end += 1;
        }
        let mut group = ordered.get(start..end).unwrap_or_default().to_vec();
        group.sort_unstable();
        groups.push(group);
        start = end;
    }
    groups.sort_by_key(|group| group.first().copied().unwrap_or(usize::MAX));
    groups
}

/// All row indices partitioned by key (NaN keys excluded).
pub(crate) fn partition_by_key(key: &[f64]) -> Vec<Vec<usize>> {
    let members = (0..key.len()).collect::<Vec<_>>();
    partition_by_key_rows(key, &members)
}

/// Partition all row indices by finite key value (non-finite / NaN keys excluded).
///
/// Exact `f64` equality (`-0.0 == +0.0`), stable input order within each group,
/// and groups ordered by their least member index.
pub(crate) fn partition_by_finite_key(key: &[f64]) -> Vec<Vec<usize>> {
    let mut ordered: Vec<usize> = key
        .iter()
        .enumerate()
        .filter_map(|(index, &v)| v.is_finite().then_some(index))
        .collect();
    ordered.sort_by(|left, right| {
        let lk = key.get(*left).copied().unwrap_or(f64::NAN);
        let rk = key.get(*right).copied().unwrap_or(f64::NAN);
        let a = if lk == 0.0 { 0.0 } else { lk };
        let b = if rk == 0.0 { 0.0 } else { rk };
        a.total_cmp(&b).then_with(|| left.cmp(right))
    });
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut start = 0;
    while start < ordered.len() {
        let Some(&first_idx) = ordered.get(start) else {
            break;
        };
        let first_key = key.get(first_idx).copied().unwrap_or(f64::NAN);
        let mut end = start + 1;
        while ordered
            .get(end)
            .and_then(|&idx| key.get(idx))
            .is_some_and(|&v| v == first_key)
        {
            end += 1;
        }
        let mut group = ordered.get(start..end).unwrap_or_default().to_vec();
        group.sort_unstable();
        groups.push(group);
        start = end;
    }
    groups.sort_by_key(|group| group.first().copied().unwrap_or(usize::MAX));
    groups
}

/// `group_mean`: within-group arithmetic mean of finite `x` values, broadcast
/// to all finite-key members of the group (`NaN` if group has zero finite values).
pub(crate) fn group_mean(x: &[f64], key: &[f64]) -> Vec<f64> {
    let mut output = vec![f64::NAN; x.len()];
    if x.len() != key.len() {
        return output;
    }
    for group in partition_by_finite_key(key) {
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for &idx in &group {
            let v = x.get(idx).copied().unwrap_or(f64::NAN);
            if v.is_finite() {
                sum += v;
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let mean = sum / (count as f64);
        if mean.is_finite() {
            for &idx in &group {
                if let Some(slot) = output.get_mut(idx) {
                    *slot = mean;
                }
            }
        }
    }
    output
}

/// `group_sum`: within-group sum of finite `x` values, broadcast to all finite-key
/// members. Strictly returns `NaN` (never `0.0`) when a group has zero finite values.
pub(crate) fn group_sum(x: &[f64], key: &[f64]) -> Vec<f64> {
    let mut output = vec![f64::NAN; x.len()];
    if x.len() != key.len() {
        return output;
    }
    for group in partition_by_finite_key(key) {
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for &idx in &group {
            let v = x.get(idx).copied().unwrap_or(f64::NAN);
            if v.is_finite() {
                sum += v;
                count += 1;
            }
        }
        if count == 0 || !sum.is_finite() {
            continue;
        }
        for &idx in &group {
            if let Some(slot) = output.get_mut(idx) {
                *slot = sum;
            }
        }
    }
    output
}

/// `group_std`: within-group standard deviation with `ddof` in `{0, 1}`.
/// Returns `NaN` when finite count `<= ddof`.
pub(crate) fn group_std(x: &[f64], key: &[f64], ddof: usize) -> Vec<f64> {
    let mut output = vec![f64::NAN; x.len()];
    if x.len() != key.len() || ddof > 1 {
        return output;
    }
    for group in partition_by_finite_key(key) {
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for &idx in &group {
            let v = x.get(idx).copied().unwrap_or(f64::NAN);
            if v.is_finite() {
                sum += v;
                count += 1;
            }
        }
        if count <= ddof {
            continue;
        }
        let mean = sum / (count as f64);
        let mut m2 = 0.0_f64;
        for &idx in &group {
            let v = x.get(idx).copied().unwrap_or(f64::NAN);
            if v.is_finite() {
                let d = v - mean;
                m2 += d * d;
            }
        }
        let var = (m2 / ((count - ddof) as f64)).max(0.0);
        if var.is_finite() {
            let sd = var.sqrt();
            for &idx in &group {
                if let Some(slot) = output.get_mut(idx) {
                    *slot = sd;
                }
            }
        }
    }
    output
}

/// `group_count`: within-group count of finite `x` observations as `f64`.
/// Emits `0.0` for finite-key groups with zero finite `x`; `NaN` for null/non-finite keys.
pub(crate) fn group_count(x: &[f64], key: &[f64]) -> Vec<f64> {
    let mut output = vec![f64::NAN; x.len()];
    if x.len() != key.len() {
        return output;
    }
    for group in partition_by_finite_key(key) {
        let count = group
            .iter()
            .filter(|&&idx| x.get(idx).copied().is_some_and(f64::is_finite))
            .count() as f64;
        for &idx in &group {
            if let Some(slot) = output.get_mut(idx) {
                *slot = count;
            }
        }
    }
    output
}

/// `group_rank` / `group_rank_desc`: within-group average-tie ordinal rank in `1..=n`.
/// Non-finite `x` or null/non-finite keys emit `NaN` and do not enter `n`.
pub(crate) fn group_rank(x: &[f64], key: &[f64], descending: bool) -> Vec<f64> {
    let mut output = vec![f64::NAN; x.len()];
    if x.len() != key.len() {
        return output;
    }
    for group in partition_by_finite_key(key) {
        let mut members: Vec<usize> = group
            .into_iter()
            .filter(|&idx| x.get(idx).copied().is_some_and(f64::is_finite))
            .collect();
        let n = members.len();
        if n == 0 {
            continue;
        }
        members.sort_by(|left, right| {
            let lx = x.get(*left).copied().unwrap_or(f64::NAN);
            let rx = x.get(*right).copied().unwrap_or(f64::NAN);
            let a = if lx == 0.0 { 0.0 } else { lx };
            let b = if rx == 0.0 { 0.0 } else { rx };
            let ord = if descending {
                b.total_cmp(&a)
            } else {
                a.total_cmp(&b)
            };
            ord.then_with(|| left.cmp(right))
        });
        let mut start = 0;
        while start < n {
            let Some(&first_idx) = members.get(start) else {
                break;
            };
            let first_val = x.get(first_idx).copied().unwrap_or(f64::NAN);
            let mut end = start + 1;
            while members
                .get(end)
                .and_then(|&idx| x.get(idx))
                .is_some_and(|&v| v == first_val)
            {
                end += 1;
            }
            let avg_rank = 0.5 * ((start + 1 + end) as f64);
            for &idx in members.get(start..end).unwrap_or_default() {
                if let Some(slot) = output.get_mut(idx) {
                    *slot = avg_rank;
                }
            }
            start = end;
        }
    }
    output
}

/// `group_demean` / `group_neutralize`: `x - group_mean(x, key)` (`NaN` if `x`
/// non-finite or `key` non-finite).
pub(crate) fn group_demean(x: &[f64], key: &[f64]) -> Vec<f64> {
    let mut output = vec![f64::NAN; x.len()];
    if x.len() != key.len() {
        return output;
    }
    for group in partition_by_finite_key(key) {
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for &idx in &group {
            let v = x.get(idx).copied().unwrap_or(f64::NAN);
            if v.is_finite() {
                sum += v;
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let mean = sum / (count as f64);
        if !mean.is_finite() {
            continue;
        }
        for &idx in &group {
            let v = x.get(idx).copied().unwrap_or(f64::NAN);
            if v.is_finite()
                && let Some(slot) = output.get_mut(idx)
            {
                *slot = v - mean;
            }
        }
    }
    output
}

fn validate_group_inputs(x: &[f64], key: &[f64], op: &str) -> Result<(), FactorError> {
    if x.len() != key.len() {
        return Err(FactorError::ContractViolation {
            detail: format!("{op} requires aligned inputs"),
        });
    }
    if x.iter().chain(key).any(|value| value.is_infinite()) {
        return Err(FactorError::Numerical {
            detail: format!("{op} private inputs must be finite or Missing"),
        });
    }
    Ok(())
}

/// `group_zscore`: sample-standard-deviation z-score within each exact-key
/// group. Groups with fewer than two finite values or zero dispersion are
/// Missing; the current value's sign is preserved on underflow.
pub(crate) fn group_zscore(x: &[f64], key: &[f64]) -> Result<Vec<f64>, FactorError> {
    validate_group_inputs(x, key, "group zscore")?;
    let mut output = vec![f64::NAN; x.len()];
    for group in partition_by_key(key) {
        let values = group
            .iter()
            .copied()
            .filter(|&index| x.get(index).copied().is_some_and(f64::is_finite))
            .collect::<Vec<_>>();
        if values.len() < 2 {
            continue;
        }
        let moments = finite_moments(
            values
                .iter()
                .filter_map(|&index| x.get(index).copied())
                .collect::<Vec<_>>()
                .as_slice(),
        );
        let dispersion = moments.centered_numerator();
        if dispersion.is_zero() {
            continue;
        }
        let count = BigUint::from(values.len());
        let denominator = &count * &dispersion;
        let count_integer = BigInt::from(values.len());
        for index in values {
            let value = finite_binary_integer(x.get(index).copied().unwrap_or(0.0));
            let centered = count_integer.clone() * value - &moments.sum;
            let res = if centered.is_zero() {
                0.0
            } else {
                let numerator =
                    centered.magnitude() * centered.magnitude() * BigUint::from(moments.count - 1);
                rounded_f64_from_big_sqrt_ratio(&numerator, &denominator, 0, centered.is_negative())
            };
            if let Some(slot) = output.get_mut(index) {
                *slot = res;
            }
        }
    }
    Ok(output)
}

/// `group_pct`: average-rank percentile `(average_rank - 1) / (n - 1)` in
/// `[0, 1]`; a one-member group is `0.5`. Average ties, stable order.
pub(crate) fn group_pct(x: &[f64], key: &[f64]) -> Result<Vec<f64>, FactorError> {
    validate_group_inputs(x, key, "group pct")?;
    let mut output = vec![f64::NAN; x.len()];
    for group in partition_by_key(key) {
        let mut members = group
            .into_iter()
            .filter(|&index| x.get(index).copied().is_some_and(f64::is_finite))
            .collect::<Vec<_>>();
        let count = members.len();
        if count == 0 {
            continue;
        }
        if count == 1 {
            if let Some(&first_idx) = members.first()
                && let Some(slot) = output.get_mut(first_idx)
            {
                *slot = 0.5;
            }
            continue;
        }
        members.sort_by(|left, right| {
            let lx = x.get(*left).copied().unwrap_or(f64::NAN);
            let rx = x.get(*right).copied().unwrap_or(f64::NAN);
            lx.partial_cmp(&rx)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.cmp(right))
        });
        let denominator = BigUint::from(2 * (count - 1));
        let mut start = 0;
        while start < members.len() {
            let Some(&first_idx) = members.get(start) else {
                break;
            };
            let first_val = x.get(first_idx).copied().unwrap_or(f64::NAN);
            let mut end = start + 1;
            while members
                .get(end)
                .and_then(|&idx| x.get(idx))
                .is_some_and(|&v| v == first_val)
            {
                end += 1;
            }
            let less = start as u64;
            let equal = (end - start) as u64;
            // (2*less + equal - 1) / (2*(n - 1))
            let numerator = BigInt::from(2 * less + equal - 1);
            let value = rounded_f64_from_big_ratio(&numerator, &denominator, 0);
            for &index in members.get(start..end).unwrap_or_default() {
                if let Some(slot) = output.get_mut(index) {
                    *slot = value;
                }
            }
            start = end;
        }
    }
    Ok(output)
}

/// `group_median`: exact median within each exact-key group, reusing the
/// existing median convention (odd: exact middle; even: one midpoint
/// interpolation). Broadcast to the group's finite members; empty → Missing.
pub(crate) fn group_median(x: &[f64], key: &[f64]) -> Result<Vec<f64>, FactorError> {
    validate_group_inputs(x, key, "group median")?;
    let mut output = vec![f64::NAN; x.len()];
    for group in partition_by_key(key) {
        let mut values = group
            .iter()
            .copied()
            .filter_map(|index| x.get(index).copied().filter(|v| v.is_finite()))
            .collect::<Vec<_>>();
        let median = median_of_sorted(&mut values);
        if median.is_nan() {
            continue;
        }
        for index in group {
            if x.get(index).copied().is_some_and(f64::is_finite)
                && let Some(slot) = output.get_mut(index)
            {
                *slot = median;
            }
        }
    }
    Ok(output)
}

fn median_of_sorted(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    stable_numeric_sort(values);
    let middle = values.len() / 2;
    if values.len() % 2 == 1 {
        values.get(middle).copied().unwrap_or(f64::NAN)
    } else {
        let lo = values.get(middle - 1).copied().unwrap_or(f64::NAN);
        let hi = values.get(middle).copied().unwrap_or(f64::NAN);
        interpolate_finite(lo, hi, 0.5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_bits(actual: f64, expected: &str) {
        let expected =
            u64::from_str_radix(expected.trim_start_matches("0x"), 16).expect("hex bits");
        assert_eq!(actual.to_bits(), expected, "got {actual:?}");
    }

    fn permute<T: Copy>(values: &[T], order: &[usize]) -> Vec<T> {
        order.iter().map(|index| values[*index]).collect()
    }

    #[test]
    fn cr202_group_zscore_uses_sample_std() {
        let x = [1.0, 2.0, 3.0, 10.0, 20.0, 99.0];
        let key = [1.0, 1.0, 1.0, 2.0, 2.0, f64::NAN];
        let z = group_zscore(&x, &key).expect("group_zscore");
        assert_eq!(z[0].to_bits(), (-1.0f64).to_bits());
        assert_eq!(z[1].to_bits(), 0.0f64.to_bits());
        assert_eq!(z[2].to_bits(), 1.0f64.to_bits());
        assert_bits(z[3], "0xbfe6a09e667f3bcd"); // -1/sqrt(2)
        assert_bits(z[4], "0x3fe6a09e667f3bcd");
        assert!(z[5].is_nan(), "NaN key joins no group");
    }

    #[test]
    fn cr202_group_zscore_constant_and_singleton_are_missing() {
        let constant = [2.0, 2.0, 2.0];
        assert!(
            group_zscore(&constant, &[1.0, 1.0, 1.0])
                .expect("constant group_zscore")
                .iter()
                .all(|value| value.is_nan())
        );
        let singleton = [7.0];
        assert!(group_zscore(&singleton, &[3.0]).expect("singleton")[0].is_nan());
        // Missing x is excluded from n but keeps a Missing output.
        let x = [1.0, 2.0, f64::NAN];
        let z = group_zscore(&x, &[1.0, 1.0, 1.0]).expect("missing x");
        assert_bits(z[0], "0xbfe6a09e667f3bcd"); // -1/sqrt(2)
        assert_bits(z[1], "0x3fe6a09e667f3bcd");
        assert!(z[2].is_nan());
    }

    #[test]
    fn cr202_group_pct_average_rank_and_one_member_group() {
        let x = [1.0, 1.0, 2.0];
        let pct = group_pct(&x, &[1.0, 1.0, 1.0]).expect("group_pct");
        assert_bits(pct[0], "0x3fd0000000000000"); // 1/4
        assert_eq!(pct[0].to_bits(), pct[1].to_bits());
        assert_bits(pct[2], "0x3ff0000000000000"); // 1

        let tied = [2.0, 2.0];
        let pct = group_pct(&tied, &[1.0, 1.0]).expect("tied group_pct");
        assert_bits(pct[0], "0x3fe0000000000000"); // 1/2
        assert_eq!(pct[0].to_bits(), pct[1].to_bits());

        let singleton = [4.0];
        assert_bits(
            group_pct(&singleton, &[1.0]).expect("singleton pct")[0],
            "0x3fe0000000000000",
        );

        // Independent groups rank separately; NaN keys and Missing x are NaN.
        let x = [1.0, 3.0, 2.0, 4.0, f64::NAN];
        let key = [7.0, 7.0, 7.0, 9.0, 9.0];
        let pct = group_pct(&x, &key).expect("multi group_pct");
        assert_eq!(pct[0].to_bits(), 0.0f64.to_bits());
        assert_bits(pct[1], "0x3ff0000000000000"); // max -> 1
        assert_bits(pct[2], "0x3fe0000000000000"); // middle -> 1/2
        assert_bits(pct[3], "0x3fe0000000000000"); // singleton group -> 1/2
    }

    #[test]
    fn cr202_group_median_convention_and_broadcast() {
        let odd = [3.0, 1.0, 2.0];
        assert_bits(
            group_median(&odd, &[1.0, 1.0, 1.0]).expect("odd median")[0],
            "0x4000000000000000", // 2
        );
        let even = [1.0, 2.0, 3.0, 4.0];
        let median = group_median(&even, &[1.0; 4]).expect("even median");
        assert_bits(median[2], "0x4004000000000000"); // 2.5
        assert_eq!(median[0].to_bits(), median[3].to_bits());
        let empty = [f64::NAN, f64::NAN];
        assert!(
            group_median(&empty, &[1.0, 1.0])
                .expect("empty median")
                .iter()
                .all(|value| value.is_nan())
        );
        let keyed = [1.0, 10.0, 3.0, f64::NAN];
        let key = [1.0, 1.0, 2.0, 2.0];
        let median = group_median(&keyed, &key).expect("keyed median");
        assert_bits(median[0], "0x4016000000000000"); // (1 + 10) / 2 = 5.5
        assert_eq!(median[0].to_bits(), median[1].to_bits());
        assert_bits(median[2], "0x4008000000000000"); // 3
        assert!(median[3].is_nan());
    }

    #[test]
    fn cr202_group_statistics_are_permutation_invariant() {
        let x = [1.0, 4.0, 2.0, 8.0, 3.0, 6.0];
        let key = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0];
        let order = [4, 0, 5, 2, 3, 1];
        for (plain, permuted) in [
            (
                group_zscore(&x, &key).expect("zscore"),
                group_zscore(&permute(&x, &order), &permute(&key, &order)).expect("perm zscore"),
            ),
            (
                group_pct(&x, &key).expect("pct"),
                group_pct(&permute(&x, &order), &permute(&key, &order)).expect("perm pct"),
            ),
            (
                group_median(&x, &key).expect("median"),
                group_median(&permute(&x, &order), &permute(&key, &order)).expect("perm median"),
            ),
        ] {
            for (index, original) in order.iter().enumerate() {
                assert_eq!(
                    plain[*original].to_bits(),
                    permuted[index].to_bits(),
                    "permutation changed member {original}"
                );
            }
        }
    }
}
