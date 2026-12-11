//! Crate-internal numerical projection and weight-cleanup primitives (ADR-013).

use crate::error::FeasibilityError;

/// Tolerance for tiny floating-point box-bound inversions (`lb[i] > ub[i]` by `<= 1e-12`).
/// Genuine inversions exceeding this tolerance return a structured `FeasibilityError`.
pub(crate) const BOX_BOUND_TOL: f64 = 1e-12;

#[inline]
fn canonical_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Panic-free floating-point clamp (AF-091).
///
/// Never panics on inverted bounds (`lo > hi`, e.g. `~1e-16` floating-point rounding drift)
/// or `NaN` inputs:
/// - When `lo <= hi` and finite `val`, behaves identically to `f64::clamp`.
/// - When `lo >= hi` (both non-NaN), collapses the interval cleanly to `lo`.
/// - When `val` is `NaN`, returns `lo` (or `hi` if `lo` is `NaN`, or `val` if both are `NaN`).
#[inline]
pub(crate) fn safe_clamp(val: f64, lo: f64, hi: f64) -> f64 {
    if lo.is_nan() && hi.is_nan() {
        return val;
    }
    if lo.is_nan() {
        return if val.is_nan() { hi } else { val.min(hi) };
    }
    if hi.is_nan() {
        return if val.is_nan() { lo } else { val.max(lo) };
    }
    if lo >= hi {
        return lo;
    }
    if val.is_nan() {
        return lo;
    }
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}

/// Unified exact Euclidean projection onto `{x : lb[i] <= x[i] <= ub[i], sum_i x[i] == target_sum}`
/// via KKT water-filling bisection on `x_i(nu) = safe_clamp(w_i - nu, lb_i, ub_i)`.
pub(crate) fn project_box_simplex(w: &mut [f64], lb: &[f64], ub: &[f64], target_sum: f64) {
    let n = w.len().min(lb.len()).min(ub.len());
    if n == 0 {
        return;
    }
    let w = &mut w[..n];
    let lb = &lb[..n];
    let ub = &ub[..n];

    let all_lb_neg_inf = lb.iter().all(|&l| l == f64::NEG_INFINITY);
    let all_ub_pos_inf = ub.iter().all(|&u| u == f64::INFINITY);
    let all_w_finite = w.iter().all(|x| x.is_finite());

    if !target_sum.is_finite() || !all_w_finite {
        for ((wi, &lbi), &ubi) in w.iter_mut().zip(lb).zip(ub) {
            *wi = canonical_zero(safe_clamp(*wi, lbi, ubi.max(lbi)));
        }
        return;
    }

    if all_lb_neg_inf && all_ub_pos_inf {
        let sum: f64 = w.iter().sum();
        let shift = (sum - target_sum) / (n as f64);
        for wi in w.iter_mut() {
            *wi = canonical_zero(*wi - shift);
        }
        return;
    }

    let all_lb_finite = lb.iter().all(|l| l.is_finite());
    let all_ub_finite = ub.iter().all(|u| u.is_finite());

    if all_lb_finite {
        let lb_sum: f64 = lb.iter().sum();
        if target_sum <= lb_sum {
            for (wi, &lbi) in w.iter_mut().zip(lb) {
                *wi = canonical_zero(lbi);
            }
            return;
        }
    }
    if all_ub_finite {
        let ub_sum: f64 = lb.iter().zip(ub).map(|(&l, &u)| u.max(l)).sum();
        if target_sum >= ub_sum {
            for ((wi, &lbi), &ubi) in w.iter_mut().zip(lb).zip(ub) {
                *wi = canonical_zero(ubi.max(lbi));
            }
            return;
        }
    }

    let mut w_min = f64::INFINITY;
    let mut w_max = f64::NEG_INFINITY;
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for ((&wi, &lbi), &ubi) in w.iter().zip(lb).zip(ub) {
        let u_eff = ubi.max(lbi);
        if wi < w_min {
            w_min = wi;
        }
        if wi > w_max {
            w_max = wi;
        }
        if u_eff.is_finite() {
            lo = lo.min(wi - u_eff);
        }
        if lbi.is_finite() {
            hi = hi.max(wi - lbi);
        }
    }
    let nf = n as f64;
    if !lo.is_finite() {
        lo = w_min - target_sum / nf - 1.0;
    } else {
        lo -= 1.0;
    }
    if !hi.is_finite() {
        hi = w_max - target_sum / nf + 1.0;
    } else {
        hi += 1.0;
    }
    if lo > hi {
        std::mem::swap(&mut lo, &mut hi);
    }

    let eval = |nu: f64| -> f64 {
        w.iter()
            .zip(lb)
            .zip(ub)
            .map(|((&wi, &lbi), &ubi)| safe_clamp(wi - nu, lbi, ubi.max(lbi)))
            .sum()
    };

    let mut step = (hi - lo).abs().max(1.0);
    for _ in 0..100 {
        if eval(lo) >= target_sum {
            break;
        }
        lo -= step;
        step *= 2.0;
    }
    let mut step = (hi - lo).abs().max(1.0);
    for _ in 0..100 {
        if eval(hi) <= target_sum {
            break;
        }
        hi += step;
        step *= 2.0;
    }

    let mut nu = lo + 0.5 * (hi - lo);
    for _ in 0..100 {
        let mid = lo + 0.5 * (hi - lo);
        let val = eval(mid);
        nu = mid;
        if (val - target_sum).abs() <= 1e-14 || (hi - lo) <= 1e-15 * (1.0 + lo.abs() + hi.abs()) {
            break;
        }
        if val > target_sum {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    for ((wi, &lbi), &ubi) in w.iter_mut().zip(lb).zip(ub) {
        *wi = canonical_zero(safe_clamp(*wi - nu, lbi, ubi.max(lbi)));
    }
}

/// Zero out tiny negative interior-point solver dust on long-only weights while rejecting
/// material negative weight mass exceeding `tolerance.min(1e-12)` before mutating `weights`.
pub(crate) fn clean_numerical_zero_weights(
    weights: &mut [f64],
    tolerance: f64,
) -> Result<(usize, f64), FeasibilityError> {
    let mut count = 0usize;
    let mut mass = 0.0_f64;
    for &weight in weights.iter() {
        if weight < 0.0 {
            count += 1;
            mass += -weight;
        }
    }
    if !mass.is_finite() || mass > tolerance.min(1e-12) {
        return Err(FeasibilityError::InfeasibleSet {
            reason: format!("controlled Opt negative weight mass {mass}"),
        });
    }
    for weight in weights {
        if *weight <= 0.0 {
            *weight = 0.0;
        }
    }
    Ok((count, mass))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_box_simplex_finite_heterogeneous_bounds() {
        let mut w = vec![0.9, 0.8, 0.7, 0.0];
        let lb = [0.1, 0.1, 0.1, 0.1];
        let ub = [0.35, 0.35, 0.35, 0.35];
        project_box_simplex(&mut w, &lb, &ub, 1.0);
        let expected = [0.35, 0.325, 0.225, 0.10];
        assert!((w.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
        for (a, e) in w.iter().zip(expected) {
            assert!((*a - e).abs() <= 1e-12, "actual={a}, expected={e}");
        }
    }

    #[test]
    fn project_box_simplex_unbounded_and_one_sided_infinite_bounds() {
        let mut w = vec![0.5, 0.5, 0.5];
        let lb = [f64::NEG_INFINITY; 3];
        let ub = [f64::INFINITY; 3];
        project_box_simplex(&mut w, &lb, &ub, 0.0);
        assert!(w.iter().all(|&x| x == 0.0 && !x.is_sign_negative()));

        let mut w_lo = vec![-0.2, 0.3, 0.5];
        let lb_zero = [0.0; 3];
        project_box_simplex(&mut w_lo, &lb_zero, &ub, 1.0);
        assert!((w_lo.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
        assert!(w_lo.iter().all(|&x| x >= 0.0));
    }

    #[test]
    fn clean_numerical_zero_weights_rejects_excess_mass_without_mutation() {
        let mut w = vec![0.5, -1e-14, -2e-14, 0.5 + 3e-14];
        let (cnt, mass) = clean_numerical_zero_weights(&mut w, 1e-8).unwrap();
        assert_eq!(cnt, 2);
        assert!((mass - 3e-14).abs() <= 1e-24);
        assert_eq!(w[1], 0.0);
        assert!(!w[1].is_sign_negative());
        assert_eq!(w[2], 0.0);

        let orig = vec![0.5, -1e-9, 0.5 + 1e-9];
        let mut untouched = orig.clone();
        assert!(clean_numerical_zero_weights(&mut untouched, 1e-8).is_err());
        assert_eq!(untouched, orig);
    }
}
