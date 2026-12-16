//! Pure-leaf non-parametric and distributional statistics kernels (ADR-016).
//!
//! Zero internal workspace module dependencies (`average_ranks` delegates to
//! `so-stats`; remaining kernels are `std`-only). Unifies exact tie-normalized
//! ranking (`-0.0` -> `+0.0`), scale-invariant Pearson correlation, cross-sectional
//! Spearman Rank IC, OLS trend slope, population central moments, and linear
//! quantile interpolation.

/// 1-based exact average ranks normalizing IEEE signed zero (`-0.0` -> `+0.0`).
///
/// Sorts finite observations via `f64::total_cmp` after canonicalizing `-0.0` to `+0.0`
/// so signed zeros tie identically. Values at sorted positions `i..=j` receive rank
/// `(i + j) as f64 / 2.0 + 1.0`. Scale-invariant (immune to small-magnitude quantization
/// such as `1e-14` Amihud ratios).
#[must_use]
pub fn average_ranks(values: &[f64]) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    if let Ok(ranks) = so_stats::rank_data(values, so_stats::TieMethod::Average) {
        return ranks;
    }
    let mut indexed: Vec<(usize, f64)> = values
        .iter()
        .copied()
        .enumerate()
        .map(|(idx, v)| (idx, if v == 0.0 { 0.0 } else { v }))
        .collect();
    indexed.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    let n = indexed.len();
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && indexed[j + 1].1.total_cmp(&indexed[i].1) == std::cmp::Ordering::Equal {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for &(orig_idx, _) in &indexed[i..=j] {
            ranks[orig_idx] = avg;
        }
        i = j + 1;
    }
    ranks
}

/// Scale-invariant, pairwise-finite Pearson correlation over `x[..n]` and `y[..n]`
/// (`n = x.len().min(y.len())`).
///
/// Drops any pair where either `x[i]` or `y[i]` is non-finite. Returns `None` if fewer
/// than `2` finite pairs remain, if either side has zero max-magnitude scale, or if either
/// side's population standard deviation fails the scale-relative dispersion guard
/// `sd <= 1e-12 * max(|v|)`. Performs zero heap allocations and clamps finite outputs to
/// `[-1.0, 1.0]`.
#[must_use]
pub fn pearson_corr(x: &[f64], y: &[f64]) -> Option<f64> {
    let n = x.len().min(y.len());
    if n < 2 {
        return None;
    }

    let mut cnt = 0_usize;
    let mut max_abs_x = 0.0_f64;
    let mut max_abs_y = 0.0_f64;
    for i in 0..n {
        let xi = x[i];
        let yi = y[i];
        if xi.is_finite() && yi.is_finite() {
            cnt += 1;
            max_abs_x = max_abs_x.max(xi.abs());
            max_abs_y = max_abs_y.max(yi.abs());
        }
    }
    if cnt < 2 || max_abs_x == 0.0 || max_abs_y == 0.0 {
        return None;
    }

    // Scale only outside well-conditioned magnitudes so integer ranks keep exact 1.0/-1.0
    // while extreme scales (1e-100..1e100) never overflow or underflow intermediate squares.
    let scale_x = if (1e-50..=1e50).contains(&max_abs_x) {
        1.0
    } else {
        max_abs_x
    };
    let scale_y = if (1e-50..=1e50).contains(&max_abs_y) {
        1.0
    } else {
        max_abs_y
    };

    let cnt_f = cnt as f64;
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    for i in 0..n {
        let xi = x[i];
        let yi = y[i];
        if xi.is_finite() && yi.is_finite() {
            sum_x += xi / scale_x;
            sum_y += yi / scale_y;
        }
    }
    let mx = sum_x / cnt_f;
    let my = sum_y / cnt_f;

    let mut cov = 0.0_f64;
    let mut sxx = 0.0_f64;
    let mut syy = 0.0_f64;
    for i in 0..n {
        let xi = x[i];
        let yi = y[i];
        if xi.is_finite() && yi.is_finite() {
            let dx = xi / scale_x - mx;
            let dy = yi / scale_y - my;
            cov += dx * dy;
            sxx += dx * dx;
            syy += dy * dy;
        }
    }

    let sd_x = (sxx / cnt_f).sqrt();
    let sd_y = (syy / cnt_f).sqrt();
    let guard_x = 1e-12 * (max_abs_x / scale_x);
    let guard_y = 1e-12 * (max_abs_y / scale_y);
    if !sd_x.is_finite() || !sd_y.is_finite() || sd_x <= guard_x || sd_y <= guard_y {
        return None;
    }

    let prod = sxx * syy;
    let denom = if prod.is_finite() && prod > 1e-250 {
        prod.sqrt()
    } else {
        sxx.sqrt() * syy.sqrt()
    };
    if !denom.is_finite() || denom <= 0.0 {
        return None;
    }
    let corr = cov / denom;
    corr.is_finite().then_some(corr.clamp(-1.0, 1.0))
}

/// Zero-allocation pairwise-finite Pearson correlation over optional slices
/// `(&[Option<f64>], &[Option<f64>])`.
///
/// Shares the exact scale-invariant dispersion guard (`sd <= 1e-12 * max(|v|)`) and
/// overflow-safe normalization of [`pearson_corr`] without materializing intermediate
/// `Vec<f64>` buffers.
#[must_use]
pub fn pearson_corr_opt(x: &[Option<f64>], y: &[Option<f64>]) -> Option<f64> {
    let n = x.len().min(y.len());
    if n < 2 {
        return None;
    }

    let mut cnt = 0_usize;
    let mut max_abs_x = 0.0_f64;
    let mut max_abs_y = 0.0_f64;
    for i in 0..n {
        if let (Some(xi), Some(yi)) = (x[i], y[i])
            && xi.is_finite()
            && yi.is_finite()
        {
            cnt += 1;
            max_abs_x = max_abs_x.max(xi.abs());
            max_abs_y = max_abs_y.max(yi.abs());
        }
    }
    if cnt < 2 || max_abs_x == 0.0 || max_abs_y == 0.0 {
        return None;
    }

    let scale_x = if (1e-50..=1e50).contains(&max_abs_x) {
        1.0
    } else {
        max_abs_x
    };
    let scale_y = if (1e-50..=1e50).contains(&max_abs_y) {
        1.0
    } else {
        max_abs_y
    };

    let cnt_f = cnt as f64;
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    for i in 0..n {
        if let (Some(xi), Some(yi)) = (x[i], y[i])
            && xi.is_finite()
            && yi.is_finite()
        {
            sum_x += xi / scale_x;
            sum_y += yi / scale_y;
        }
    }
    let mx = sum_x / cnt_f;
    let my = sum_y / cnt_f;

    let mut cov = 0.0_f64;
    let mut sxx = 0.0_f64;
    let mut syy = 0.0_f64;
    for i in 0..n {
        if let (Some(xi), Some(yi)) = (x[i], y[i])
            && xi.is_finite()
            && yi.is_finite()
        {
            let dx = xi / scale_x - mx;
            let dy = yi / scale_y - my;
            cov += dx * dy;
            sxx += dx * dx;
            syy += dy * dy;
        }
    }

    let sd_x = (sxx / cnt_f).sqrt();
    let sd_y = (syy / cnt_f).sqrt();
    let guard_x = 1e-12 * (max_abs_x / scale_x);
    let guard_y = 1e-12 * (max_abs_y / scale_y);
    if !sd_x.is_finite() || !sd_y.is_finite() || sd_x <= guard_x || sd_y <= guard_y {
        return None;
    }

    let prod = sxx * syy;
    let denom = if prod.is_finite() && prod > 1e-250 {
        prod.sqrt()
    } else {
        sxx.sqrt() * syy.sqrt()
    };
    if !denom.is_finite() || denom <= 0.0 {
        return None;
    }
    let corr = cov / denom;
    corr.is_finite().then_some(corr.clamp(-1.0, 1.0))
}

/// Cross-sectional Spearman rank correlation (Rank IC) with pairwise-complete finite
/// filtering and exact 1-based average-rank tie handling via [`average_ranks`] and
/// [`pearson_corr`].
///
/// Returns `None` when fewer than `2` finite pairs remain or either ranked vector is
/// constant.
#[must_use]
pub fn rank_ic(factor: &[f64], fwd: &[f64]) -> Option<f64> {
    let n = factor.len().min(fwd.len());
    let mut fx = Vec::with_capacity(n);
    let mut ry = Vec::with_capacity(n);
    for i in 0..n {
        let f = factor[i];
        let r = fwd[i];
        if f.is_finite() && r.is_finite() {
            fx.push(f);
            ry.push(r);
        }
    }
    if fx.len() < 2 {
        return None;
    }
    let rf = average_ranks(&fx);
    let rr = average_ranks(&ry);
    pearson_corr(&rf, &rr)
}

/// Ordinary least squares slope of `values` regressed on index positions `0..values.len()`.
///
/// Returns `None` when `values.len() < 2`, any entry is non-finite, or the index
/// variance denominator is `< 1e-12`. Performs zero heap allocations.
#[must_use]
pub fn ols_slope(values: &[f64]) -> Option<f64> {
    let n = values.len();
    if n < 2 || values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mx = (n - 1) as f64 / 2.0;
    let my = values.iter().sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut den = 0.0;
    for (i, &v) in values.iter().enumerate() {
        let dx = i as f64 - mx;
        num += dx * (v - my);
        den += dx * dx;
    }
    if den < 1e-12 {
        None
    } else {
        let slope = num / den;
        slope.is_finite().then_some(slope)
    }
}

/// Population central-moment skewness and excess kurtosis `(skew, excess_kurtosis)`
/// over finite entries of `values`.
///
/// Filters non-finite entries; returns `(f64::NAN, f64::NAN)` when fewer than `3`
/// finite observations remain or population variance `m2 <= 1e-30`. Otherwise computes
/// `skew = m3 / m2.powf(1.5)` and `excess_kurtosis = m4 / (m2 * m2) - 3.0`, returning
/// `f64::NAN` for any component that overflows non-finite.
#[must_use]
pub fn return_moments(values: &[f64]) -> (f64, f64) {
    let mut cnt = 0_usize;
    let mut sum = 0.0_f64;
    for &v in values {
        if v.is_finite() {
            cnt += 1;
            sum += v;
        }
    }
    if cnt < 3 {
        return (f64::NAN, f64::NAN);
    }
    let cnt_f = cnt as f64;
    let mean = sum / cnt_f;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut s4 = 0.0_f64;
    for &v in values {
        if v.is_finite() {
            let d = v - mean;
            let d2 = d * d;
            s2 += d2;
            s3 += d2 * d;
            s4 += d2 * d2;
        }
    }
    let m2 = s2 / cnt_f;
    if !m2.is_finite() || m2 <= 1e-30 {
        return (f64::NAN, f64::NAN);
    }
    let skew = (s3 / cnt_f) / m2.powf(1.5);
    let excess_kurtosis = (s4 / cnt_f) / (m2 * m2) - 3.0;
    (
        if skew.is_finite() { skew } else { f64::NAN },
        if excess_kurtosis.is_finite() {
            excess_kurtosis
        } else {
            f64::NAN
        },
    )
}

/// Linear-interpolation quantile on an ascending sorted slice of finite values
/// (matching NumPy/Pandas `method="linear"`).
///
/// Returns `f64::NAN` for empty slices, non-finite `q`, or non-finite interpolated
/// endpoints. Clamps `q` to `[0.0, 1.0]`; for `n == 1` returns `sorted[0]` (if finite).
/// Uses monotonic interpolation `v_lo + frac * (v_hi - v_lo)`. Performs zero heap allocations.
#[must_use]
pub fn linear_quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 || !q.is_finite() {
        return f64::NAN;
    }
    if n == 1 {
        let v = sorted[0];
        return if v.is_finite() { v } else { f64::NAN };
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let v_lo = sorted[lo];
    let v_hi = sorted[hi];
    if !v_lo.is_finite() || !v_hi.is_finite() {
        return f64::NAN;
    }
    let frac = pos - (lo as f64);
    let out = v_lo + frac * (v_hi - v_lo);
    if out.is_finite() { out } else { f64::NAN }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn average_ranks_handles_ties_small_scale_and_signed_zeros() {
        let base = vec![1.0, 2.0, 3.0, 3.0, 5.0, 8.0, 13.0];
        let tiny: Vec<f64> = base.iter().map(|v| v * 1e-14).collect();
        let ret = vec![-0.02, -0.01, 0.0, 0.005, 0.01, 0.02, 0.03];
        assert_eq!(average_ranks(&tiny), average_ranks(&base));
        let ic_base = rank_ic(&base, &ret).expect("base rank ic");
        let ic_tiny = rank_ic(&tiny, &ret).expect("tiny rank ic");
        assert_eq!(ic_base.to_bits(), ic_tiny.to_bits());

        let signed_zeros = vec![-1.0, -0.0, 0.0, 1.0];
        assert_eq!(average_ranks(&signed_zeros), vec![1.0, 2.5, 2.5, 4.0]);
    }

    #[test]
    fn pearson_and_rank_ic_exact_ties_scale_invariance_and_nan_filtering() {
        let factor = [1.0, 2.0, 2.0, 3.0];
        let fwd = [-1.0, -0.5, 0.5, 1.0];
        let ic = rank_ic(&factor, &fwd).expect("tied rank ic");
        assert!((ic - 4.5 / (4.5_f64 * 5.0).sqrt()).abs() < 1e-14);

        let mono_f = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(rank_ic(&mono_f, &fwd), Some(1.0));
        assert_eq!(rank_ic(&[4.0, 3.0, 2.0, 1.0], &fwd), Some(-1.0));

        let with_nan = [1.0, f64::NAN, 2.0, 3.0];
        assert_eq!(rank_ic(&with_nan, &fwd), Some(1.0));

        // Extreme-scale invariance for Pearson across 1e-100 and 1e100.
        let x = [1.0, 2.0, 4.0, 8.0];
        let y = [1.0, 3.0, 2.0, 5.0];
        let r_base = pearson_corr(&x, &y).expect("base pearson");
        let x_tiny: Vec<f64> = x.iter().map(|v| v * 1e-100).collect();
        let y_huge: Vec<f64> = y.iter().map(|v| v * 1e100).collect();
        let r_scaled = pearson_corr(&x_tiny, &y_huge).expect("scaled pearson");
        assert!((r_base - r_scaled).abs() < 1e-14);

        // Constant series rejected cleanly.
        assert_eq!(pearson_corr(&[5.0, 5.0, 5.0], &[1.0, 2.0, 3.0]), None);
        assert_eq!(pearson_corr(&[0.0, 0.0], &[1.0, 2.0]), None);

        // pearson_corr_opt: zero-alloc Option<f64> parity with pearson_corr + extreme scales.
        let ox = [
            Some(1.0),
            None,
            Some(f64::NAN),
            Some(2.0),
            Some(4.0),
            Some(8.0),
        ];
        let oy = [
            Some(1.0),
            Some(9.0),
            Some(5.0),
            Some(3.0),
            Some(2.0),
            Some(5.0),
        ];
        let ro = pearson_corr_opt(&ox, &oy).expect("opt pearson");
        assert_eq!(ro.to_bits(), r_base.to_bits());
        let ox_tiny: Vec<Option<f64>> = ox.iter().map(|v| v.map(|z| z * 1e-100)).collect();
        let oy_huge: Vec<Option<f64>> = oy.iter().map(|v| v.map(|z| z * 1e100)).collect();
        let ro_scaled = pearson_corr_opt(&ox_tiny, &oy_huge).expect("scaled opt pearson");
        assert!((ro - ro_scaled).abs() < 1e-14);
        assert_eq!(
            pearson_corr_opt(&[Some(1.0), None], &[Some(2.0), Some(3.0)]),
            None
        );
        assert_eq!(
            pearson_corr_opt(
                &[Some(5.0), Some(5.0), Some(5.0)],
                &[Some(1.0), Some(2.0), Some(3.0)]
            ),
            None
        );
    }

    #[test]
    fn ols_slope_return_moments_and_linear_quantile_edges() {
        assert_eq!(ols_slope(&[1.0]), None);
        assert_eq!(ols_slope(&[1.0, f64::NAN, 3.0]), None);
        let slope = ols_slope(&[2.0, 4.0, 6.0, 8.0]).expect("linear slope");
        assert!((slope - 2.0).abs() < 1e-15);

        let (s_short, k_short) = return_moments(&[0.01, 0.02]);
        assert!(s_short.is_nan() && k_short.is_nan());
        let (s_flat, k_flat) = return_moments(&[1.0, 1.0, 1.0, 1.0]);
        assert!(s_flat.is_nan() && k_flat.is_nan());
        // Symmetric binary [-1, -1, 1, 1]: skew = 0, kurtosis = 1 => excess_kurtosis = -2.
        let (s_sym, k_sym) = return_moments(&[-1.0, -1.0, 1.0, 1.0, f64::NAN]);
        assert!(s_sym.abs() < 1e-15);
        assert!((k_sym - (-2.0)).abs() < 1e-15);

        assert!(linear_quantile_sorted(&[], 0.5).is_nan());
        assert!(linear_quantile_sorted(&[1.0, 2.0], f64::NAN).is_nan());
        assert_eq!(linear_quantile_sorted(&[42.0], 0.5), 42.0);
        assert!((linear_quantile_sorted(&[10.0, 20.0, 30.0, 40.0], 0.25) - 17.5).abs() < 1e-15);
        assert_eq!(linear_quantile_sorted(&[5.0, 5.0, 5.0], 0.37), 5.0);
    }
}
