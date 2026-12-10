//! Causal rolling ARMA residuals and Extreme Value Theory / drawdown tail-risk
//! kernels (AF-072).
//!
//! All rolling estimators are strictly point-in-time over `[t - w + 1, t]` per
//! symbol, completely deterministic (zero RNG), and guarantee zero `±Inf` outputs.
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy rolling ARMA and EVT window loops"
)]

use crate::numerics::qr::qr_solve_full_rank;

/// Exact Schur-Cohn unit-circle stability check for polynomial
/// `P(z) = 1 + a_1 z + ... + a_d z^d`.
///
/// Returns `true` iff all roots lie strictly outside the closed unit disk
/// (`|z| > 1`). Used for both AR stationarity (`a_j = -phi_j`) and MA
/// invertibility (`a_k = +theta_k`).
fn schur_cohn_stable(poly_tail: &[f64]) -> bool {
    const BOUND: f64 = 1.0 - 1e-6;
    if poly_tail.is_empty() {
        return true;
    }
    if poly_tail.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let mut a = poly_tail.to_vec();
    let mut k = a.len();
    while k >= 1 {
        let Some(&kappa) = a.get(k - 1) else {
            return false;
        };
        if !kappa.is_finite() || kappa.abs() >= BOUND {
            return false;
        }
        if k == 1 {
            break;
        }
        let denom = 1.0 - kappa * kappa;
        if !denom.is_finite() || denom <= 1e-12 {
            return false;
        }
        let mut next = Vec::with_capacity(k - 1);
        let prefix = a.get(..(k - 1)).unwrap_or_default();
        for (&aj, &amirror) in prefix.iter().zip(prefix.iter().rev()) {
            let val = (aj - kappa * amirror) / denom;
            if !val.is_finite() {
                return false;
            }
            next.push(val);
        }
        a = next;
        k -= 1;
    }
    true
}

/// Check that a series has non-negligible variance relative to its magnitude.
#[inline]
fn passes_variance_floor(vals: &[f64]) -> bool {
    let n = vals.len();
    if n < 2 {
        return false;
    }
    let nf = n as f64;
    let mut sum = 0.0_f64;
    let mut abs_sum = 0.0_f64;
    for &v in vals {
        if !v.is_finite() {
            return false;
        }
        sum += v;
        abs_sum += v.abs();
    }
    let mean = sum / nf;
    let mean_abs = abs_sum / nf;
    let mut sst = 0.0_f64;
    for &v in vals {
        let d = v - mean;
        sst += d * d;
    }
    let sst_floor = 1e-30_f64.max(nf * (1e-12 * mean_abs).powi(2));
    sst.is_finite() && sst > sst_floor
}

/// Strictly causal rolling AR(`p`) / ARMA(`p`, `q`) innovation residual over `[t - w + 1, t]`.
///
/// - When `q == 0` (AR(`p`)): fits `x_s = c + sum_{j=1..p} phi_j * x_{s-j}` over
///   complete causal pairs inside `[t - w + 1, t]` via equilibrated Householder QR
///   and returns `x_t - x_hat_t`. Returns `NaN` if rank `< p + 1`, `x_t` or its
///   `p` lags are non-finite, scale-relative variance floor is violated, or `w < 2*p + 2`.
/// - When `q >= 1` (ARMA(`p`, `q`)): deterministic causal Hannan-Rissanen two-stage
///   estimator over `[t - w + 1, t]` (long AR(`m`) innovation proxies followed by
///   full-rank QR regression on `[1, x_{s-1}..x_{s-p}, e_tilde_{s-1}..e_tilde_{s-q}]`,
///   Schur-Cohn stationarity/invertibility guard, and forward causal innovation filter).
pub(crate) fn ts_arma_resi(
    x: &[f64],
    w: usize,
    p: usize,
    q: usize,
    min_samples: usize,
) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 || (p == 0 && q == 0) {
        return out;
    }

    if q == 0 {
        if w < 2 * p + 2 {
            return out;
        }
        let min_finite = min_samples.max(p + 2);
        let min_pairs = p + 2;
        let mut design: Vec<Vec<f64>> = vec![Vec::with_capacity(w); p + 1];
        let mut rhs: Vec<f64> = Vec::with_capacity(w);

        for (t, out_slot) in out.iter_mut().enumerate() {
            let start = t + 1 - w.min(t + 1);
            let Some(win) = x.get(start..=t) else {
                continue;
            };
            let win_len = win.len();
            if win_len <= p {
                continue;
            }
            // Current observation and its p lags must all be finite to form x_hat_t.
            if !(0..=p).all(|lag| {
                win.get(win_len - 1 - lag)
                    .copied()
                    .is_some_and(f64::is_finite)
            }) {
                continue;
            }
            let n_finite = win.iter().filter(|v| v.is_finite()).count();
            if n_finite < min_finite {
                continue;
            }

            for col in &mut design {
                col.clear();
            }
            rhs.clear();

            for s in p..win_len {
                if (0..=p).all(|lag| win.get(s - lag).copied().is_some_and(f64::is_finite)) {
                    rhs.push(win.get(s).copied().unwrap_or(f64::NAN));
                    if let Some(col0) = design.first_mut() {
                        col0.push(1.0);
                    }
                    for (j, col) in design.iter_mut().skip(1).enumerate() {
                        col.push(win.get(s - (j + 1)).copied().unwrap_or(f64::NAN));
                    }
                }
            }
            if rhs.len() < min_pairs || !passes_variance_floor(&rhs) {
                continue;
            }

            let Some(beta) = qr_solve_full_rank(&design, &rhs) else {
                continue;
            };
            let mut yhat = beta.first().copied().unwrap_or(0.0);
            for (j, &bj) in beta.iter().skip(1).take(p).enumerate() {
                yhat += bj * win.get(win_len - 1 - (j + 1)).copied().unwrap_or(f64::NAN);
            }
            let resid = win.last().copied().unwrap_or(f64::NAN) - yhat;
            if resid.is_finite() {
                *out_slot = resid;
            }
        }
        return out;
    }

    // Full ARMA(p, q) via deterministic causal Hannan-Rissanen two-stage estimator.
    let min_obs = min_samples.max(p + q + 3);
    let mut vals: Vec<f64> = Vec::with_capacity(w);

    for (t, out_slot) in out.iter_mut().enumerate() {
        if !x.get(t).copied().is_some_and(f64::is_finite) {
            continue;
        }
        let start = t + 1 - w.min(t + 1);
        vals.clear();
        for &v in x.get(start..=t).unwrap_or_default() {
            if v.is_finite() {
                vals.push(v);
            }
        }
        let n_valid = vals.len();
        if n_valid < min_obs || !passes_variance_floor(&vals) {
            continue;
        }

        let lo_m = p + q + 1;
        let hi_m = (n_valid / 2)
            .saturating_sub(1)
            .min(n_valid.saturating_sub(p + 2 * q + 2));
        if hi_m < lo_m {
            continue;
        }
        let sqrt_n = (n_valid as f64).sqrt().round() as usize;
        let m = (p + q + 2).max(sqrt_n).clamp(lo_m, hi_m);

        // Stage 1: fit long causal AR(m) on `vals`.
        let n1 = n_valid - m;
        if n1 < m + 2 {
            continue;
        }
        let mut design1: Vec<Vec<f64>> = vec![Vec::with_capacity(n1); m + 1];
        let mut rhs1: Vec<f64> = Vec::with_capacity(n1);
        for s in m..n_valid {
            rhs1.push(vals.get(s).copied().unwrap_or(f64::NAN));
            if let Some(col0) = design1.first_mut() {
                col0.push(1.0);
            }
            for (j, col) in design1.iter_mut().skip(1).enumerate() {
                col.push(vals.get(s - (j + 1)).copied().unwrap_or(f64::NAN));
            }
        }
        let Some(ar_beta) = qr_solve_full_rank(&design1, &rhs1) else {
            continue;
        };

        // Causal innovation proxies e_tilde[m..n_valid]
        let mut e_tilde = vec![0.0_f64; n_valid];
        let mut proxy_ok = true;
        let ar_c = ar_beta.first().copied().unwrap_or(0.0);
        for (offset, e_slot) in e_tilde.iter_mut().skip(m).enumerate() {
            let s = m + offset;
            let mut pred = ar_c;
            for (j, &bj) in ar_beta.iter().skip(1).take(m).enumerate() {
                pred += bj * vals.get(s - (j + 1)).copied().unwrap_or(f64::NAN);
            }
            let r = vals.get(s).copied().unwrap_or(f64::NAN) - pred;
            if !r.is_finite() {
                proxy_ok = false;
                break;
            }
            *e_slot = r;
        }
        if !proxy_ok {
            continue;
        }

        // Stage 2: OLS of x_s on [1, x_{s-1}..x_{s-p}, e_tilde_{s-1}..e_tilde_{s-q}]
        let s2_start = m + q;
        let n2 = n_valid.saturating_sub(s2_start);
        let n_params = 1 + p + q;
        if n2 < n_params + 1 {
            continue;
        }
        let mut design2: Vec<Vec<f64>> = vec![Vec::with_capacity(n2); n_params];
        let mut rhs2: Vec<f64> = Vec::with_capacity(n2);
        for s in s2_start..n_valid {
            rhs2.push(vals.get(s).copied().unwrap_or(f64::NAN));
            if let Some(col0) = design2.first_mut() {
                col0.push(1.0);
            }
            for (j, col) in design2.iter_mut().skip(1).take(p).enumerate() {
                col.push(vals.get(s - 1 - j).copied().unwrap_or(f64::NAN));
            }
            for (k, col) in design2.iter_mut().skip(1 + p).take(q).enumerate() {
                col.push(e_tilde.get(s - 1 - k).copied().unwrap_or(f64::NAN));
            }
        }
        let Some(beta) = qr_solve_full_rank(&design2, &rhs2) else {
            continue;
        };

        let Some(&c) = beta.first() else {
            continue;
        };
        let Some(phi) = beta.get(1..(1 + p)) else {
            continue;
        };
        let Some(theta) = beta.get((1 + p)..(1 + p + q)) else {
            continue;
        };
        let ar_poly: Vec<f64> = phi.iter().map(|&v| -v).collect();
        if !c.is_finite() || !schur_cohn_stable(&ar_poly) || !schur_cohn_stable(theta) {
            continue;
        }

        // Forward causal innovation filter over [0..n_valid]
        let scale_x = vals.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        let max_err = 1e6 * scale_x;
        let mut e = vec![0.0_f64; n_valid];
        let mut stable = true;
        for s in p..n_valid {
            let mut pred = c;
            for (j, &pj) in phi.iter().enumerate() {
                pred += pj * vals.get(s - 1 - j).copied().unwrap_or(f64::NAN);
            }
            for (k, &tk) in theta.iter().enumerate() {
                if s > k {
                    pred += tk * e.get(s - 1 - k).copied().unwrap_or(0.0);
                }
            }
            let err = vals.get(s).copied().unwrap_or(f64::NAN) - pred;
            if !err.is_finite() || err.abs() > max_err {
                stable = false;
                break;
            }
            if let Some(slot) = e.get_mut(s) {
                *slot = err;
            }
        }
        if stable
            && let Some(&last_e) = e.last()
            && last_e.is_finite()
        {
            *out_slot = last_e;
        }
    }

    out
}

/// Strictly causal rolling Hill upper-tail index $\hat{\gamma} > 0$ over `[t - w + 1, t]`.
///
/// Distinct from [`ts_gpd_gamma`]: `ts_hill` estimates the positive Hill heavy-tail
/// index $\hat{\gamma} = \frac{1}{k} \sum_{j=0}^{k-1} \ln(x_{(j)} / u)$ over strictly
/// positive upper order statistics `x_(0) >= ... >= x_(k-1) >= u = x_(k) > 0`, whereas
/// [`ts_gpd_gamma`] estimates the signed Generalized Pareto Distribution (GPD) Peaks-Over-Threshold
/// shape parameter $\hat{\xi} \in (-0.5, 0.99)$.
pub(crate) fn ts_hill(x: &[f64], w: usize, tail_frac: f64, min_samples: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || w < 4 || !(tail_frac.is_finite() && tail_frac > 0.0 && tail_frac < 1.0) {
        return out;
    }
    let min_obs = min_samples.max(4);
    let mut vals: Vec<f64> = Vec::with_capacity(w);

    for (t, out_slot) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        vals.clear();
        for &v in x.get(start..=t).unwrap_or_default() {
            if v.is_finite() {
                vals.push(v);
            }
        }
        let nw = vals.len();
        if nw < min_obs {
            continue;
        }
        vals.sort_by(|a, b| b.total_cmp(a));
        let k = ((tail_frac * nw as f64).floor() as usize).clamp(2, nw - 1);
        let Some(&u) = vals.get(k) else {
            continue;
        };
        if !u.is_finite() || u <= 0.0 {
            continue;
        }
        let mut sum = 0.0_f64;
        let mut ok = true;
        for &xj in vals.get(..k).unwrap_or_default() {
            if !xj.is_finite() || xj <= 0.0 {
                ok = false;
                break;
            }
            let lr = (xj / u).ln();
            if !lr.is_finite() {
                ok = false;
                break;
            }
            sum += lr;
        }
        if ok {
            let hill = sum / (k as f64);
            if hill.is_finite() {
                *out_slot = hill;
            }
        }
    }
    out
}

/// Strictly causal rolling Generalized Pareto Distribution (GPD) Peaks-Over-Threshold
/// shape estimator $\hat{\xi} \in (-0.5, 0.99)$ via method of moments over `[t - w + 1, t]`.
///
/// Distinct from [`ts_hill`]: `ts_hill` computes the positive Hill index $\hat{\gamma} > 0$
/// on positive upper order statistics, while `ts_gpd_gamma` computes the signed GPD POT
/// shape $\hat{\xi} = \frac{1}{2}(1 - \bar{y}^2 / s_y^2)$ on positive exceedances
/// `y_j = x_(j) - u > 0` above threshold `u = x_(k)` (requiring scale-relative variance
/// guard, scale $\hat{\beta} = \bar{y}(1 - \hat{\xi}) > 0$, and $\hat{\xi} \in (-0.5, 0.99)$).
pub(crate) fn ts_gpd_gamma(x: &[f64], w: usize, tail_frac: f64, min_samples: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || w < 4 || !(tail_frac.is_finite() && tail_frac > 0.0 && tail_frac < 1.0) {
        return out;
    }
    let min_obs = min_samples.max(4);
    let mut vals: Vec<f64> = Vec::with_capacity(w);
    let mut exceed: Vec<f64> = Vec::with_capacity(w);

    for (t, out_slot) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        vals.clear();
        for &v in x.get(start..=t).unwrap_or_default() {
            if v.is_finite() {
                vals.push(v);
            }
        }
        let nw = vals.len();
        if nw < min_obs {
            continue;
        }
        vals.sort_by(|a, b| b.total_cmp(a));
        let k = ((tail_frac * nw as f64).floor() as usize).clamp(2, nw - 1);
        let Some(&u) = vals.get(k) else {
            continue;
        };
        if !u.is_finite() {
            continue;
        }

        exceed.clear();
        for &xj in vals.get(..k).unwrap_or_default() {
            let yj = xj - u;
            if yj.is_finite() && yj > 0.0 {
                exceed.push(yj);
            }
        }
        if exceed.len() < 2 {
            continue;
        }

        let nf = exceed.len() as f64;
        let mean_y = exceed.iter().copied().sum::<f64>() / nf;
        if !mean_y.is_finite() || mean_y <= 0.0 {
            continue;
        }
        let mut m2 = 0.0_f64;
        for &yj in &exceed {
            let d = yj - mean_y;
            m2 += d * d;
        }
        let var_y = m2 / (nf - 1.0);
        let var_floor = 1e-30_f64.max((1e-12 * mean_y.abs()).powi(2));
        if !var_y.is_finite() || var_y <= var_floor {
            continue;
        }

        let xi = 0.5 * (1.0 - (mean_y * mean_y) / var_y);
        let beta = mean_y * (1.0 - xi);
        if xi.is_finite() && beta.is_finite() && beta > 0.0 && xi > -0.5 && xi < 0.99 {
            *out_slot = xi;
        }
    }
    out
}

/// Strictly causal rolling historical left-tail Expected Shortfall (CVaR) over `[t - w + 1, t]`.
///
/// Computes the arithmetic mean of the `k = max(1, floor(alpha * nw))` smallest finite
/// observations in `[t - w + 1, t]`. Returns `NaN` when finite count `< max(1, min_samples)`.
pub(crate) fn ts_es(x: &[f64], w: usize, alpha: f64, min_samples: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 || !(alpha.is_finite() && alpha > 0.0 && alpha < 1.0) {
        return out;
    }
    let min_obs = min_samples.max(1);
    let mut vals: Vec<f64> = Vec::with_capacity(w);

    for (t, out_slot) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        vals.clear();
        for &v in x.get(start..=t).unwrap_or_default() {
            if v.is_finite() {
                vals.push(v);
            }
        }
        let nw = vals.len();
        if nw < min_obs {
            continue;
        }
        vals.sort_by(f64::total_cmp);
        let k = ((alpha * nw as f64).floor() as usize).max(1).min(nw);
        let mean = vals.iter().take(k).copied().sum::<f64>() / (k as f64);
        if mean.is_finite() {
            *out_slot = mean;
        }
    }
    out
}

/// Strictly causal window-local Maximum Drawdown over `[t - w + 1, t]`.
///
/// For strictly positive `x > 0`, returns `max_{s in W} (1.0 - x_s / running_max_s)`
/// in `[0.0, 1.0]`. Returns `NaN` if any finite value in `[t - w + 1, t]` is `<= 0.0`
/// or the finite observation count is `< max(2, min_samples)`.
pub(crate) fn ts_mdd(x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || w < 2 {
        return out;
    }
    let min_obs = min_samples.max(2);

    for (t, out_slot) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        let mut count = 0usize;
        let mut running_max = f64::NEG_INFINITY;
        let mut mdd = 0.0_f64;
        let mut invalid = false;
        for &v in x.get(start..=t).unwrap_or_default() {
            if !v.is_finite() {
                continue;
            }
            if v <= 0.0 {
                invalid = true;
                break;
            }
            count += 1;
            if v > running_max {
                running_max = v;
            }
            let dd = (1.0 - v / running_max).clamp(0.0, 1.0);
            if dd > mdd {
                mdd = dd;
            }
        }
        if !invalid && count >= min_obs && mdd.is_finite() {
            *out_slot = mdd;
        }
    }
    out
}

/// Strictly causal window-local Maximum Drawdown Duration over `[t - w + 1, t]`.
///
/// Returns the longest consecutive run of finite bars inside `[t - w + 1, t]` where
/// `x_s < running_max_s`, in `[0.0, (w - 1) as f64]`. Returns `NaN` if the finite
/// observation count is `< max(2, min_samples)`.
pub(crate) fn ts_mdd_dur(x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || w < 2 {
        return out;
    }
    let min_obs = min_samples.max(2);

    for (t, out_slot) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        let mut count = 0usize;
        let mut running_max = f64::NEG_INFINITY;
        let mut cur_dur = 0usize;
        let mut max_dur = 0usize;
        for &v in x.get(start..=t).unwrap_or_default() {
            if !v.is_finite() {
                continue;
            }
            count += 1;
            if v < running_max {
                cur_dur += 1;
                if cur_dur > max_dur {
                    max_dur = cur_dur;
                }
            } else {
                running_max = v;
                cur_dur = 0;
            }
        }
        if count >= min_obs {
            *out_slot = max_dur as f64;
        }
    }
    out
}
