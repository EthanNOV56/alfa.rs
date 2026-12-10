//! Pure-`f64` equilibrated Householder QR least-squares solvers for rolling
//! multivariate OLS/WLS, rescaled rolling polynomial OLS, and cross-sectional
//! multivariate / industry+size regression (AF-068, AF-069).
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy Householder QR matrix factorization loops"
)]

/// Strict full-rank Householder QR least-squares solution for `min ||A beta - b||_2`.
///
/// `cols` is column-major (`p` columns of length `n`), `rhs` has length `n`.
/// Returns `None` if `n == 0`, `p == 0`, `n < p`, any column has negligible norm,
/// or the equilibrated `R` diagonal violates the strict full-rank guard
/// `|R[j, j]| <= 1e-10 * max_diag * sqrt(n)`.
pub(crate) fn qr_solve_full_rank(cols: &[Vec<f64>], rhs: &[f64]) -> Option<Vec<f64>> {
    let p = cols.len();
    let n = rhs.len();
    if p == 0 || n < p {
        return None;
    }
    let mut a: Vec<Vec<f64>> = Vec::with_capacity(p);
    let mut scales: Vec<f64> = Vec::with_capacity(p);
    for col in cols {
        if col.len() != n {
            return None;
        }
        let norm2: f64 = col.iter().map(|&v| v * v).sum();
        if !norm2.is_finite() || norm2 <= 1e-60 {
            return None;
        }
        let scale = norm2.sqrt();
        let inv = 1.0 / scale;
        a.push(col.iter().map(|&v| v * inv).collect());
        scales.push(scale);
    }
    let mut b = rhs.to_vec();
    let mut r_mat = vec![0.0_f64; p * p];

    for j in 0..p {
        let (col_j, rest_cols) = a.get_mut(j..)?.split_first_mut()?;
        let (&a_jj, col_j_tail) = col_j.get(j..)?.split_first()?;
        let mut norm2 = a_jj * a_jj;
        for &v in col_j_tail {
            norm2 += v * v;
        }
        if !norm2.is_finite() || norm2 == 0.0 {
            return None;
        }
        let norm = norm2.sqrt();
        let diag_sign = if a_jj >= 0.0 { 1.0 } else { -1.0 };
        let alpha = -diag_sign * norm;
        let v0 = a_jj - alpha;
        let mut v_norm2 = v0 * v0;
        for &v in col_j_tail {
            v_norm2 += v * v;
        }
        if !v_norm2.is_finite() {
            return None;
        }
        if let Some(slot) = r_mat.get_mut(j * p + j) {
            *slot = alpha;
        }
        if v_norm2 > 0.0 {
            let factor = 2.0 / v_norm2;
            for (offset, col_k) in rest_cols.iter_mut().enumerate() {
                let k = j + 1 + offset;
                let (col_k_j, col_k_tail) = col_k.get_mut(j..)?.split_first_mut()?;
                let mut dot = v0 * *col_k_j;
                for (&aj, &ak) in col_j_tail.iter().zip(col_k_tail.iter()) {
                    dot += aj * ak;
                }
                let coeff = factor * dot;
                *col_k_j -= coeff * v0;
                for (&aj, ak) in col_j_tail.iter().zip(col_k_tail.iter_mut()) {
                    *ak -= coeff * aj;
                }
                if let Some(slot) = r_mat.get_mut(j * p + k) {
                    *slot = *col_k_j;
                }
            }
            let (b_j, b_tail) = b.get_mut(j..)?.split_first_mut()?;
            let mut dot_b = v0 * *b_j;
            for (&aj, &bi) in col_j_tail.iter().zip(b_tail.iter()) {
                dot_b += aj * bi;
            }
            let coeff_b = factor * dot_b;
            *b_j -= coeff_b * v0;
            for (&aj, bi) in col_j_tail.iter().zip(b_tail.iter_mut()) {
                *bi -= coeff_b * aj;
            }
        } else {
            for (offset, col_k) in rest_cols.iter().enumerate() {
                let k = j + 1 + offset;
                if let (Some(slot), Some(&val)) = (r_mat.get_mut(j * p + k), col_k.get(j)) {
                    *slot = val;
                }
            }
        }
    }

    let mut max_diag = 0.0_f64;
    for j in 0..p {
        let d = r_mat.get(j * p + j).copied()?.abs();
        if !d.is_finite() {
            return None;
        }
        if d > max_diag {
            max_diag = d;
        }
    }
    let rank_tol = 1e-10_f64 * max_diag * (n as f64).sqrt();
    if max_diag <= 0.0 || !max_diag.is_finite() {
        return None;
    }
    for j in 0..p {
        if r_mat.get(j * p + j).copied()?.abs() <= rank_tol {
            return None;
        }
    }

    let mut beta_scaled = vec![0.0_f64; p];
    for j in (0..p).rev() {
        let mut sum = b.get(j).copied()?;
        let r_row = r_mat.get(j * p..(j + 1) * p)?;
        for (&r_jk, &bs_k) in r_row
            .get((j + 1)..)
            .unwrap_or_default()
            .iter()
            .zip(beta_scaled.get((j + 1)..).unwrap_or_default().iter())
        {
            sum -= r_jk * bs_k;
        }
        let val = sum / r_row.get(j).copied()?;
        if !val.is_finite() {
            return None;
        }
        if let Some(slot) = beta_scaled.get_mut(j) {
            *slot = val;
        }
    }

    let mut beta = Vec::with_capacity(p);
    for (&bs, &sc) in beta_scaled.iter().zip(scales.iter()) {
        let val = bs / sc;
        if !val.is_finite() {
            return None;
        }
        beta.push(val);
    }
    Some(beta)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MultiOlsOutput {
    Beta(usize),
    Resid,
    Rsquare,
}

/// Strictly causal rolling multivariate OLS / WLS over `[t - w + 1, t]`.
pub(crate) fn ts_multi_ols(
    y: &[f64],
    xs: &[&[f64]],
    weights: Option<&[f64]>,
    w: usize,
    min_samples: usize,
    add_intercept: bool,
    output: MultiOlsOutput,
) -> Vec<f64> {
    let n = y.len();
    let k = xs.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || k == 0 || w == 0 {
        return out;
    }
    let p = k + usize::from(add_intercept);
    let min_n = min_samples.max(p + 1);
    if let MultiOlsOutput::Beta(idx) = output
        && idx >= p
    {
        return out;
    }

    let mut eligible: Vec<usize> = Vec::with_capacity(w);
    let mut design: Vec<Vec<f64>> = vec![Vec::with_capacity(w); p];
    let mut rhs: Vec<f64> = Vec::with_capacity(w);

    for (t, out_slot) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        eligible.clear();
        for j in start..=t {
            let yj = y.get(j).copied().unwrap_or(f64::NAN);
            if !yj.is_finite() {
                continue;
            }
            if !xs
                .iter()
                .all(|x| x.get(j).copied().is_some_and(f64::is_finite))
            {
                continue;
            }
            if let Some(wgts) = weights {
                let wj = wgts.get(j).copied().unwrap_or(f64::NAN);
                if !wj.is_finite() || wj <= 0.0 {
                    continue;
                }
            }
            eligible.push(j);
        }
        let m = eligible.len();
        if m < min_n {
            continue;
        }
        if matches!(output, MultiOlsOutput::Resid) && eligible.last().copied() != Some(t) {
            continue;
        }

        for col in &mut design {
            col.clear();
        }
        rhs.clear();

        let col_offset = usize::from(add_intercept);
        for &j in &eligible {
            let sw = weights.map_or(1.0, |wgts| wgts.get(j).copied().unwrap_or(f64::NAN).sqrt());
            rhs.push(sw * y.get(j).copied().unwrap_or(f64::NAN));
            if add_intercept && let Some(col0) = design.first_mut() {
                col0.push(sw);
            }
            for (x, col) in xs.iter().zip(design.iter_mut().skip(col_offset)) {
                col.push(sw * x.get(j).copied().unwrap_or(f64::NAN));
            }
        }

        let Some(beta) = qr_solve_full_rank(&design, &rhs) else {
            continue;
        };

        match output {
            MultiOlsOutput::Beta(idx) => {
                if let Some(&b_idx) = beta.get(idx) {
                    *out_slot = b_idx;
                }
            }
            MultiOlsOutput::Resid => {
                let mut yhat = if add_intercept {
                    beta.first().copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                for (x, &bc) in xs.iter().zip(beta.iter().skip(col_offset)) {
                    yhat += bc * x.get(t).copied().unwrap_or(f64::NAN);
                }
                let r = y.get(t).copied().unwrap_or(f64::NAN) - yhat;
                if r.is_finite() {
                    *out_slot = r;
                }
            }
            MultiOlsOutput::Rsquare => {
                let mut sum_w = 0.0_f64;
                let mut sum_wy = 0.0_f64;
                let mut sum_wabs = 0.0_f64;
                for &j in &eligible {
                    let wj = weights.map_or(1.0, |wgts| wgts.get(j).copied().unwrap_or(f64::NAN));
                    let yj = y.get(j).copied().unwrap_or(f64::NAN);
                    sum_w += wj;
                    sum_wy += wj * yj;
                    sum_wabs += wj * yj.abs();
                }
                if !(sum_w > 0.0 && sum_w.is_finite()) {
                    continue;
                }
                let y_bar = if add_intercept { sum_wy / sum_w } else { 0.0 };
                let mean_abs_y = sum_wabs / sum_w;
                let sst_floor = 1e-30_f64.max(sum_w * (1e-12 * mean_abs_y).powi(2));
                let mut sse = 0.0_f64;
                let mut sst = 0.0_f64;
                let intercept = if add_intercept {
                    beta.first().copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                for &j in &eligible {
                    let wj = weights.map_or(1.0, |wgts| wgts.get(j).copied().unwrap_or(f64::NAN));
                    let yj = y.get(j).copied().unwrap_or(f64::NAN);
                    let mut yhat = intercept;
                    for (x, &bc) in xs.iter().zip(beta.iter().skip(col_offset)) {
                        yhat += bc * x.get(j).copied().unwrap_or(f64::NAN);
                    }
                    let err = yj - yhat;
                    let dev = yj - y_bar;
                    sse += wj * err * err;
                    sst += wj * dev * dev;
                }
                if sst.is_finite() && sse.is_finite() && sst > sst_floor {
                    *out_slot = (1.0 - sse / sst).clamp(0.0, 1.0);
                }
            }
        }
    }

    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PolyOlsOutput {
    Coef(usize),
    Resid,
    Rsquare,
    Fitted,
}

fn binomial_coeff(m: usize, k: usize) -> f64 {
    if k > m {
        return 0.0;
    }
    let k = k.min(m - k);
    let mut acc = 1.0_f64;
    for i in 1..=k {
        acc = acc * ((m - k + i) as f64) / (i as f64);
    }
    acc
}

/// Well-conditioned strictly causal rolling polynomial OLS over `[t - w + 1, t]`.
///
/// Rescales local window index `s in 0..win_len` onto `u = 2*s/(win_len - 1) - 1 in [-1, 1]`,
/// solves via equilibrated Householder QR in the `u`-basis, and maps coefficients back
/// to the canonical `[1, s, s^2, ..., s^d]` basis via the exact binomial transform.
pub(crate) fn ts_poly_ols(
    y: &[f64],
    w: usize,
    degree: usize,
    min_samples: usize,
    output: PolyOlsOutput,
) -> Vec<f64> {
    let n = y.len();
    let mut out = vec![f64::NAN; n];
    let p = degree + 1;
    if n == 0 || w < 2 {
        return out;
    }
    if let PolyOlsOutput::Coef(idx) = output
        && idx > degree
    {
        return out;
    }
    let min_n = min_samples.max(p + 1);

    let mut eligible_local: Vec<(usize, f64)> = Vec::with_capacity(w);
    let mut design: Vec<Vec<f64>> = vec![Vec::with_capacity(w); p];
    let mut rhs: Vec<f64> = Vec::with_capacity(w);

    for (t, out_slot) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        let win_len = t + 1 - start;
        if win_len < min_n {
            continue;
        }
        eligible_local.clear();
        for (local_idx, &val) in y.get(start..=t).unwrap_or_default().iter().enumerate() {
            if val.is_finite() {
                eligible_local.push((local_idx, val));
            }
        }
        let m = eligible_local.len();
        if m < min_n {
            continue;
        }
        if matches!(output, PolyOlsOutput::Resid) && !y.get(t).copied().is_some_and(f64::is_finite)
        {
            continue;
        }

        let denom = (win_len - 1) as f64;
        let a_scale = 2.0 / denom;

        for col in &mut design {
            col.clear();
        }
        rhs.clear();

        for &(local_idx, val) in &eligible_local {
            let u = a_scale * (local_idx as f64) - 1.0;
            rhs.push(val);
            let mut u_pow = 1.0_f64;
            for col in &mut design {
                col.push(u_pow);
                u_pow *= u;
            }
        }

        let Some(gamma) = qr_solve_full_rank(&design, &rhs) else {
            continue;
        };

        match output {
            PolyOlsOutput::Coef(k_idx) => {
                // c_k = a^k * sum_{m=k..=d} gamma_m * C(m, k) * (-1)^(m - k)
                let mut sum = 0.0_f64;
                for (offset, &gm) in gamma
                    .get(k_idx..=degree)
                    .unwrap_or_default()
                    .iter()
                    .enumerate()
                {
                    let m_deg = k_idx + offset;
                    let sign = if offset.is_multiple_of(2) { 1.0 } else { -1.0 };
                    sum += gm * binomial_coeff(m_deg, k_idx) * sign;
                }
                let ck = a_scale.powi(k_idx as i32) * sum;
                if ck.is_finite() {
                    *out_slot = ck;
                }
            }
            PolyOlsOutput::Fitted => {
                // At current bar local_idx == win_len - 1, u == 1.0.
                let yhat: f64 = gamma.iter().copied().sum();
                if yhat.is_finite() {
                    *out_slot = yhat;
                }
            }
            PolyOlsOutput::Resid => {
                let yhat: f64 = gamma.iter().copied().sum();
                let r = y.get(t).copied().unwrap_or(f64::NAN) - yhat;
                if r.is_finite() {
                    *out_slot = r;
                }
            }
            PolyOlsOutput::Rsquare => {
                let mf = m as f64;
                let y_mean = rhs.iter().copied().sum::<f64>() / mf;
                let mean_abs_y = rhs.iter().map(|v| v.abs()).sum::<f64>() / mf;
                let sst_floor = 1e-30_f64.max(mf * (1e-12 * mean_abs_y).powi(2));
                let mut sse = 0.0_f64;
                let mut sst = 0.0_f64;
                for (row_idx, &val) in rhs.iter().enumerate() {
                    let mut yhat = 0.0_f64;
                    for (&g_deg, col) in gamma.iter().zip(design.iter()) {
                        yhat += g_deg * col.get(row_idx).copied().unwrap_or(0.0);
                    }
                    let err = val - yhat;
                    let dev = val - y_mean;
                    sse += err * err;
                    sst += dev * dev;
                }
                if sst.is_finite() && sse.is_finite() && sst > sst_floor {
                    *out_slot = (1.0 - sse / sst).clamp(0.0, 1.0);
                }
            }
        }
    }

    out
}

/// Daily cross-sectional multivariate OLS fitted coefficient `coef_idx`, broadcast
/// across all cross-sectional entries on date `t` (caller applies universe mask).
pub(crate) fn cs_regbetas_row(
    y: &[f64],
    xs: &[&[f64]],
    coef_idx: usize,
    min_obs: usize,
    add_intercept: bool,
) -> Vec<f64> {
    let n = y.len();
    let k = xs.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || k == 0 {
        return out;
    }
    let p = k + usize::from(add_intercept);
    if coef_idx >= p {
        return out;
    }
    let min_n = min_obs.max(p + 1);
    let eligible: Vec<usize> = (0..n)
        .filter(|&i| {
            y.get(i).copied().is_some_and(f64::is_finite)
                && xs
                    .iter()
                    .all(|x| x.get(i).copied().is_some_and(f64::is_finite))
        })
        .collect();
    if eligible.len() < min_n {
        return out;
    }
    let mut design: Vec<Vec<f64>> = vec![Vec::with_capacity(eligible.len()); p];
    let mut rhs: Vec<f64> = Vec::with_capacity(eligible.len());
    let col_offset = usize::from(add_intercept);
    for &i in &eligible {
        rhs.push(y.get(i).copied().unwrap_or(f64::NAN));
        if add_intercept && let Some(col0) = design.first_mut() {
            col0.push(1.0);
        }
        for (x, col) in xs.iter().zip(design.iter_mut().skip(col_offset)) {
            col.push(x.get(i).copied().unwrap_or(f64::NAN));
        }
    }
    if let Some(beta) = qr_solve_full_rank(&design, &rhs)
        && let Some(&val) = beta.get(coef_idx)
        && val.is_finite()
    {
        out.fill(val);
    }
    out
}

/// Daily cross-sectional OLS neutralization of `y` on `[1, size, ind_dummies]`
/// with reference-dropped one-hot industry dummies and strict full-rank guard.
pub(crate) fn cs_ind_cap_neu_row(
    y: &[f64],
    cap: &[f64],
    ind: &[f64],
    log_cap: bool,
    min_obs: usize,
) -> Vec<f64> {
    let n = y.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || cap.len() != n || ind.len() != n {
        return out;
    }

    let mut eligible: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(n);
    for (i, ((&yi, &ci), &gi)) in y.iter().zip(cap.iter()).zip(ind.iter()).enumerate() {
        if !yi.is_finite() || !ci.is_finite() || !gi.is_finite() {
            continue;
        }
        let size = if log_cap {
            if ci <= 0.0 {
                continue;
            }
            ci.ln()
        } else {
            ci
        };
        if !size.is_finite() {
            continue;
        }
        let g_norm = if gi == 0.0 { 0.0 } else { gi };
        eligible.push((i, yi, size, g_norm));
    }

    if eligible.is_empty() {
        return out;
    }

    let mut cats: Vec<f64> = eligible.iter().map(|e| e.3).collect();
    cats.sort_by(f64::total_cmp);
    cats.dedup_by(|a, b| a.to_bits() == b.to_bits());

    let n_dummies = cats.len().saturating_sub(1);
    let p = 2 + n_dummies;
    let min_n = min_obs.max(p + 1);
    if eligible.len() < min_n {
        return out;
    }

    let m = eligible.len();
    let mut design: Vec<Vec<f64>> = vec![vec![0.0_f64; m]; p];
    let mut rhs: Vec<f64> = Vec::with_capacity(m);
    for (row_idx, &(_, yi, size, g_norm)) in eligible.iter().enumerate() {
        rhs.push(yi);
        if let Some(slot) = design.first_mut().and_then(|c| c.get_mut(row_idx)) {
            *slot = 1.0;
        }
        if let Some(slot) = design.get_mut(1).and_then(|c| c.get_mut(row_idx)) {
            *slot = size;
        }
        if let Ok(cat_idx) = cats.binary_search_by(|c| c.total_cmp(&g_norm))
            && cat_idx > 0
            && let Some(slot) = design.get_mut(1 + cat_idx).and_then(|c| c.get_mut(row_idx))
        {
            *slot = 1.0;
        }
    }

    let Some(beta) = qr_solve_full_rank(&design, &rhs) else {
        return out;
    };

    for (row_idx, &(orig_idx, yi, _, _)) in eligible.iter().enumerate() {
        let mut yhat = 0.0_f64;
        for (&bj, col) in beta.iter().zip(design.iter()) {
            yhat += bj * col.get(row_idx).copied().unwrap_or(0.0);
        }
        let resid = yi - yhat;
        if resid.is_finite()
            && let Some(slot) = out.get_mut(orig_idx)
        {
            *slot = if resid == 0.0 { 0.0 } else { resid };
        }
    }
    out
}
