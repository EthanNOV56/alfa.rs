//! Dense stateless covariance estimators (sealed Ledoit-Wolf view & NaN-safe slice kernels).

use std::borrow::Cow;

use alfars_contracts::market::data_views::DailyReturnView;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::time::Timestamp;
use rayon::prelude::*;
use so_linalg::{Par, SymEigSolver, mat_ref_row_major, mat_to_row_major};

use super::{
    COVARIANCE_DOMAIN, CovarianceMatrix, CovarianceView, LedoitWolfDeclaration,
    center_rows_row_major, digest_to_hex, finish_digest, hash_bytes, hash_str,
    is_isotropic_centered, model_id_from_digest, producer_code_hash, validate_lw_return_view,
};
use crate::error::RiskError;
use crate::spectral::project_psd_in_place;

/// Exact low-rank-plus-diagonal covariance factorization:
/// `Sigma = diag(diag) + B^T B`, where `factors_k_by_n` stores `B` row-major
/// with shape `(n_factors, n_assets)` (`n_factors <= T`).
#[derive(Debug, Clone, PartialEq)]
pub struct LowRankCovariance {
    pub diag: Vec<f64>,
    pub factors_k_by_n: Vec<f64>,
    pub n_factors: usize,
    pub n_assets: usize,
}

impl LowRankCovariance {
    /// Expand `diag(diag) + B^T B` into a dense row-major symmetric `n_assets x n_assets` matrix.
    pub fn to_dense(&self) -> Result<Vec<f64>, RiskError> {
        let expected_factors = self.n_factors.checked_mul(self.n_assets).ok_or_else(|| {
            RiskError::InvalidInput("LowRankCovariance factor dimensions overflow".into())
        })?;
        if self.diag.len() != self.n_assets || self.factors_k_by_n.len() != expected_factors {
            return Err(RiskError::InvalidInput(format!(
                "LowRankCovariance shape mismatch: diag={}, factors={}, expected=({} x {})",
                self.diag.len(),
                self.factors_k_by_n.len(),
                self.n_factors,
                self.n_assets
            )));
        }
        let _cov_len = self.n_assets.checked_mul(self.n_assets).ok_or_else(|| {
            RiskError::InvalidInput("LowRankCovariance dense dimension overflow".into())
        })?;
        Ok(syrk_plus_diag(
            &self.factors_k_by_n,
            self.n_factors,
            self.n_assets,
            &self.diag,
        ))
    }
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (chunks_a, rem_a) = a.as_chunks::<4>();
    let (chunks_b, rem_b) = b.as_chunks::<4>();
    for (ca, cb) in chunks_a.iter().zip(chunks_b) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }
    let mut tail = 0.0_f64;
    for (&va, &vb) in rem_a.iter().zip(rem_b) {
        tail += va * vb;
    }
    (s0 + s1) + (s2 + s3) + tail
}

/// Accumulate the upper triangle (`j >= i`) of `factors^T * factors` into a contiguous
/// strip of up to 4 rows starting at `i0`, using unit-stride FMA updates over `j`.
fn accumulate_upper_strip(strip: &mut [f64], i0: usize, factors: &[f64], k: usize, n: usize) {
    let rows_in_strip = strip.len() / n;
    if rows_in_strip == 4 {
        let (r0, rest) = strip.split_at_mut(n);
        let (r1, rest) = rest.split_at_mut(n);
        let (r2, r3) = rest.split_at_mut(n);
        let j_tail = i0 + 3;
        for f_row in factors.chunks_exact(n).take(k) {
            let f0 = f_row[i0];
            let f1 = f_row[i0 + 1];
            let f2 = f_row[i0 + 2];
            let f3 = f_row[i0 + 3];
            r0[i0] += f0 * f0;
            r0[i0 + 1] += f0 * f1;
            r0[i0 + 2] += f0 * f2;
            r1[i0 + 1] += f1 * f1;
            r1[i0 + 2] += f1 * f2;
            r2[i0 + 2] += f2 * f2;
            let tail = &f_row[j_tail..n];
            for ((((c0, c1), c2), c3), &fj) in r0[j_tail..n]
                .iter_mut()
                .zip(&mut r1[j_tail..n])
                .zip(&mut r2[j_tail..n])
                .zip(&mut r3[j_tail..n])
                .zip(tail)
            {
                *c0 += f0 * fj;
                *c1 += f1 * fj;
                *c2 += f2 * fj;
                *c3 += f3 * fj;
            }
        }
    } else {
        for f_row in factors.chunks_exact(n).take(k) {
            for (local_i, dst_row) in strip.chunks_exact_mut(n).enumerate() {
                let i = i0 + local_i;
                let fi = f_row[i];
                for (dst, &fj) in dst_row[i..n].iter_mut().zip(&f_row[i..n]) {
                    *dst += fi * fj;
                }
            }
        }
    }
}

/// Compute symmetric row-major `out = diag(diag) + factors^T * factors` (`n x n`)
/// from row-major `factors` (`k x n`) and `diag` (length `n`), with exact bitwise symmetry.
fn syrk_plus_diag(factors: &[f64], k: usize, n: usize, diag: &[f64]) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let mut out = syrk_upper(factors, k, n);
    for (i, &d_i) in diag.iter().enumerate().take(n) {
        out[i * n + i] += d_i;
    }
    for i in 0..n {
        for j in (i + 1)..n {
            out[j * n + i] = out[i * n + j];
        }
    }
    out
}

/// Compute symmetric upper-triangle-only `out = factors^T * factors` (`n x n`),
/// leaving lower triangle zeroed for callers that transform in-place before mirroring.
fn syrk_upper(factors: &[f64], k: usize, n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0_f64; n * n];
    if k > 0 {
        let strip_len = 4 * n;
        if n >= 192 && n.saturating_mul(n).saturating_mul(k) >= 2_000_000 {
            out.par_chunks_mut(strip_len)
                .enumerate()
                .for_each(|(blk, strip)| {
                    accumulate_upper_strip(strip, blk * 4, factors, k, n);
                });
        } else {
            for (blk, strip) in out.chunks_mut(strip_len).enumerate() {
                accumulate_upper_strip(strip, blk * 4, factors, k, n);
            }
        }
    }
    out
}

/// Center a complete finite `(t x n)` return matrix row-major and return
/// `(centered_t_by_n, row_norm_4_sum = sum_s ||d_s||_2^4)`.
fn center_complete_rows(returns: &[f64], t: usize, n: usize) -> (Vec<f64>, f64) {
    let mut means = vec![0.0_f64; n];
    for row in returns.chunks_exact(n) {
        for (m, &v) in means.iter_mut().zip(row) {
            *m += v;
        }
    }
    let inv_t = 1.0 / (t as f64);
    for m in &mut means {
        *m *= inv_t;
    }
    let mut centered = vec![0.0_f64; t * n];
    let mut row_norm_4_sum = 0.0_f64;
    for (dst_row, src_row) in centered.chunks_exact_mut(n).zip(returns.chunks_exact(n)) {
        let mut norm_sq = 0.0_f64;
        for ((d, &v), &m) in dst_row.iter_mut().zip(src_row).zip(&means) {
            let c = v - m;
            *d = c;
            norm_sq += c * c;
        }
        row_norm_4_sum += norm_sq * norm_sq;
    }
    (centered, row_norm_4_sum)
}

/// Exact `O(T^2 * N)` complete-case Ledoit-Wolf low-rank factorization
/// `Sigma = diag_shift * I + B^T B` (`B = sqrt((1 - shrinkage) / (T - 1)) * X_c`).
///
/// Returns `Ok(None)` when the input has any non-finite value, `t_rows * 2 >= n_assets`,
/// or `shrinkage * mu` does not analytically clear the PSD floor margin (so callers
/// fall back to dense `ledoit_wolf_pairwise_psd`).
pub(crate) fn ledoit_wolf_low_rank_complete_case(
    returns: &[f64],
    t_rows: usize,
    n_assets: usize,
    min_obs: usize,
) -> Result<Option<LowRankCovariance>, RiskError> {
    let eff_min = min_obs.max(2);
    if n_assets == 0 || t_rows < eff_min {
        return Err(RiskError::InvalidInput(format!(
            "ledoit_wolf_pairwise_psd requires n_assets >= 1 and t_rows >= {eff_min}, got n_assets={n_assets}, t_rows={t_rows}"
        )));
    }
    let expected_len = t_rows.checked_mul(n_assets).ok_or_else(|| {
        RiskError::InvalidInput("ledoit_wolf_pairwise_psd matrix size overflow".into())
    })?;
    if returns.len() != expected_len {
        return Err(RiskError::InvalidInput(format!(
            "ledoit_wolf_pairwise_psd length {} != t_rows*n_assets ({expected_len})",
            returns.len()
        )));
    }
    if t_rows.saturating_mul(2) >= n_assets || !returns.iter().all(|v| v.is_finite()) {
        return Ok(None);
    }

    let t = t_rows;
    let n = n_assets;
    let (mut centered, row_norm_4_sum) = center_complete_rows(returns, t, n);

    // Exact trace identity: tr((D^T D)^2) == tr((D D^T)^2) in O(T^2 * N), avoiding N x N assembly.
    let mut trace_dtd = 0.0_f64;
    let mut frob_g_sq = 0.0_f64;
    for r in 0..t {
        let row_r = &centered[r * n..(r + 1) * n];
        let g_rr = dot_f64(row_r, row_r);
        trace_dtd += g_rr;
        frob_g_sq += g_rr * g_rr;
        for s in (r + 1)..t {
            let row_s = &centered[s * n..(s + 1) * n];
            let g_rs = dot_f64(row_r, row_s);
            frob_g_sq += 2.0 * g_rs * g_rs;
        }
    }

    let t_f = t as f64;
    let tm1_f = (t - 1) as f64;
    let n_f = n as f64;
    let mu = (trace_dtd / tm1_f) / n_f;
    let s_frob_sq = frob_g_sq / (tm1_f * tm1_f);
    // For t < n / 2, Cauchy-Schwarz guarantees s_frob_sq >= (n / (t - 1)) * n * mu^2 > 2 * n * mu^2.
    let delta_sum = (s_frob_sq - n_f * mu * mu).max(0.0);
    let beta_sum = ((row_norm_4_sum - frob_g_sq / t_f) / (t_f * t_f)).max(0.0);
    let delta = (delta_sum / n_f).max(0.0);
    let beta = (beta_sum / n_f).max(0.0).min(delta);
    let shrinkage = if n == 1 || beta == 0.0 || delta <= 0.0 {
        0.0
    } else {
        (beta / delta).clamp(0.0, 1.0)
    };
    let eff_floor = (1e-10 * mu).max(1e-12);
    if !mu.is_finite() || !shrinkage.is_finite() || !eff_floor.is_finite() {
        return Ok(None);
    }
    if mu == 0.0 {
        return Ok(Some(LowRankCovariance {
            diag: vec![eff_floor; n],
            factors_k_by_n: Vec::new(),
            n_factors: 0,
            n_assets: n,
        }));
    }
    let one_minus = 1.0 - shrinkage;
    let diag_shift = shrinkage * mu;
    let eps_margin = n_f * 1e-12 * one_minus * mu;
    if diag_shift < eff_floor + eps_margin || diag_shift <= 0.0 {
        return Ok(None);
    }
    let factor_scale = (one_minus / tm1_f).sqrt();
    if !factor_scale.is_finite() {
        return Ok(None);
    }
    for v in &mut centered {
        *v *= factor_scale;
    }
    Ok(Some(LowRankCovariance {
        diag: vec![diag_shift; n],
        factors_k_by_n: centered,
        n_factors: t,
        n_assets: n,
    }))
}

/// Dense Ledoit-Wolf shrinkage covariance over a sealed L0b `DailyReturnView`.
pub fn ledoit_wolf_from_view(
    declaration: &LedoitWolfDeclaration,
    input: &dyn DailyReturnView,
    as_of: Timestamp,
) -> Result<CovarianceView, RiskError> {
    let (t, n) = validate_lw_return_view(declaration, input, as_of)?;
    let x_ref = mat_ref_row_major(input.values(), t, n).map_err(|err| {
        RiskError::ComputationFailed(format!("Ledoit-Wolf matrix view failed: {err}"))
    })?;
    let lw = so_multivar::ledoit_wolf_cov(x_ref).map_err(|err| {
        RiskError::ComputationFailed(format!("Ledoit-Wolf covariance failed: {err}"))
    })?;
    let shrinkage = if lw.shrinkage == 1.0
        && (n == 1
            || lw.target_scale == 0.0
            || is_isotropic_centered(
                &center_rows_row_major(input.values(), t, n),
                t,
                n,
                lw.target_scale,
            )) {
        0.0
    } else {
        lw.shrinkage
    };
    let covariance = mat_to_row_major(lw.covariance.as_ref());
    if !shrinkage.is_finite() || covariance.iter().any(|value| !value.is_finite()) {
        return Err(RiskError::ComputationFailed(
            "Ledoit-Wolf covariance is nonfinite".into(),
        ));
    }
    let producer_code_hash = producer_code_hash()?;
    let mut sink = Sha256Sink::new();
    hash_bytes(&mut sink, COVARIANCE_DOMAIN)?;
    hash_str(&mut sink, input.fingerprint())?;
    hash_bytes(&mut sink, &as_of.micros().to_be_bytes())?;
    hash_bytes(
        &mut sink,
        &(declaration.lookback_sessions as u64).to_be_bytes(),
    )?;
    hash_bytes(
        &mut sink,
        &(declaration.minimum_observations as u64).to_be_bytes(),
    )?;
    hash_bytes(&mut sink, &shrinkage.to_bits().to_be_bytes())?;
    hash_bytes(&mut sink, &(input.asset_keys().len() as u64).to_be_bytes())?;
    for asset_key in input.asset_keys() {
        hash_bytes(&mut sink, &asset_key.to_be_bytes())?;
    }
    for value in &covariance {
        hash_bytes(&mut sink, &value.to_bits().to_be_bytes())?;
    }
    hash_str(&mut sink, &producer_code_hash)?;
    let digest = finish_digest(sink);
    let version = digest_to_hex(digest);
    let model = model_id_from_digest(digest);
    let matrix = CovarianceMatrix::try_new(n, covariance)?;
    let owner = CovarianceView {
        model,
        at: as_of,
        covariance: matrix,
        version,
        asset_keys: input.asset_keys().to_vec(),
        declaration: declaration.clone(),
        input_fingerprint: input.fingerprint().to_string(),
        shrinkage,
        producer_code_hash,
    };
    owner.validate_owner()?;
    Ok(owner)
}

/// NaN-safe per-asset unbiased sample variance (`ddof = 1`) over finite entries of each
/// column (AF-115 / AF-144). Never zero-fills missing / unlisted observations.
///
/// Requires every asset column to have at least `min_obs.max(2)` finite observations.
pub fn diagonal_variance_masked(
    returns: &[f64],
    t_rows: usize,
    n_assets: usize,
    min_obs: usize,
) -> Result<Vec<f64>, RiskError> {
    let eff_min = min_obs.max(2);
    if n_assets == 0 || t_rows < eff_min {
        return Err(RiskError::InvalidInput(format!(
            "diagonal_variance_masked requires n_assets >= 1 and t_rows >= {eff_min}, got n_assets={n_assets}, t_rows={t_rows}"
        )));
    }
    let expected_len = t_rows.checked_mul(n_assets).ok_or_else(|| {
        RiskError::InvalidInput("diagonal_variance_masked matrix size overflow".into())
    })?;
    if returns.len() != expected_len {
        return Err(RiskError::InvalidInput(format!(
            "diagonal_variance_masked length {} != t_rows*n_assets ({expected_len})",
            returns.len()
        )));
    }

    let mut col_vals = Vec::with_capacity(t_rows);
    let mut vars = Vec::with_capacity(n_assets);
    for j in 0..n_assets {
        col_vals.clear();
        for row in returns.chunks_exact(n_assets) {
            let v = row[j];
            if v.is_finite() {
                col_vals.push(v);
            }
        }
        if col_vals.len() < eff_min {
            return Err(RiskError::InvalidInput(format!(
                "diagonal_variance_masked asset {j} has only {} finite observations (< {eff_min})",
                col_vals.len()
            )));
        }
        let raw_var = so_stats::variance(&col_vals, 1).map_err(|err| {
            RiskError::ComputationFailed(format!(
                "diagonal_variance_masked asset {j} failed: {err}"
            ))
        })?;
        if !raw_var.is_finite() {
            return Err(RiskError::ComputationFailed(format!(
                "diagonal_variance_masked asset {j} produced non-finite variance"
            )));
        }
        vars.push(raw_var.max(0.0));
    }
    Ok(vars)
}

/// Pairwise-complete Ledoit-Wolf shrinkage covariance estimator with symmetric
/// eigendecomposition PSD eigenvalue floor (AF-115 / AF-144).
///
/// - Diagonal `S[i, i]` uses all finite entries in column `i` (`ddof = 1`), requiring
///   `count_i >= min_obs.max(2)`.
/// - Off-diagonal `S[i, j]` uses jointly finite dates (`ddof = 1`) when overlap `m_ij >= 2`,
///   and `0.0` otherwise.
/// - Applies analytical Ledoit-Wolf shrinkage toward `mu * I` (`mu = trace(S) / n`) using
///   per-pair effective sample variances, followed by symmetric PSD projection with
///   eigenvalue floor `(1e-10 * mu).max(1e-12)`.
pub fn ledoit_wolf_pairwise_psd(
    returns: &[f64],
    t_rows: usize,
    n_assets: usize,
    min_obs: usize,
) -> Result<Vec<f64>, RiskError> {
    let eff_min = min_obs.max(2);
    if n_assets == 0 || t_rows < eff_min {
        return Err(RiskError::InvalidInput(format!(
            "ledoit_wolf_pairwise_psd requires n_assets >= 1 and t_rows >= {eff_min}, got n_assets={n_assets}, t_rows={t_rows}"
        )));
    }
    let expected_len = t_rows.checked_mul(n_assets).ok_or_else(|| {
        RiskError::InvalidInput("ledoit_wolf_pairwise_psd matrix size overflow".into())
    })?;
    if returns.len() != expected_len {
        return Err(RiskError::InvalidInput(format!(
            "ledoit_wolf_pairwise_psd length {} != t_rows*n_assets ({expected_len})",
            returns.len()
        )));
    }

    let n = n_assets;

    // Fast complete-case path (zero NaNs): single blocked/parallel SYRK + analytic SPD certificate.
    if returns.iter().all(|v| v.is_finite()) {
        let t = t_rows;
        let t_f = t as f64;
        let tm1_f = (t - 1) as f64;
        let n_f = n as f64;
        let (mut centered, row_norm_4_sum) = center_complete_rows(returns, t, n);
        let inv_sqrt_tm1 = 1.0 / tm1_f.sqrt();
        for v in &mut centered {
            *v *= inv_sqrt_tm1;
        }
        let mut cov = syrk_upper(&centered, t, n);
        let mut trace = 0.0_f64;
        for i in 0..n {
            let d = cov[i * n + i].max(0.0);
            cov[i * n + i] = d;
            trace += d;
        }
        let mu = trace / n_f;
        let mut s_frob_sq = 0.0_f64;
        let mut delta_sum = 0.0_f64;
        for i in 0..n {
            let s_ii = cov[i * n + i];
            s_frob_sq += s_ii * s_ii;
            let diff = s_ii - mu;
            delta_sum += diff * diff;
            let row_off = i * n;
            for j in (i + 1)..n {
                let s_ij = cov[row_off + j];
                let sq2 = 2.0 * s_ij * s_ij;
                s_frob_sq += sq2;
                delta_sum += sq2;
            }
        }
        let beta_sum =
            ((row_norm_4_sum - (tm1_f * tm1_f / t_f) * s_frob_sq) / (t_f * t_f)).max(0.0);
        let delta = (delta_sum / n_f).max(0.0);
        let beta_candidate = (beta_sum / n_f).max(0.0);
        let beta = beta_candidate.min(delta);
        let shrinkage = if n == 1 || beta == 0.0 || delta <= 0.0 {
            0.0
        } else {
            (beta / delta).clamp(0.0, 1.0)
        };

        let one_minus = 1.0 - shrinkage;
        let diag_shift = shrinkage * mu;
        for i in 0..n {
            cov[i * n + i] = one_minus * cov[i * n + i] + diag_shift;
            for j in (i + 1)..n {
                let val = one_minus * cov[i * n + j];
                cov[i * n + j] = val;
                cov[j * n + i] = val;
            }
        }

        let eff_floor = (1e-10 * mu).max(1e-12);
        if n == 1 {
            if !cov[0].is_finite() || !eff_floor.is_finite() {
                return Err(RiskError::ComputationFailed(
                    "ledoit_wolf_pairwise_psd produced non-finite variance".into(),
                ));
            }
            cov[0] = cov[0].max(eff_floor);
            return Ok(cov);
        }
        let eps_margin = n_f * 1e-12 * one_minus * mu;
        if diag_shift >= eff_floor + eps_margin
            && diag_shift > 0.0
            && cov.iter().all(|v| v.is_finite())
        {
            return Ok(cov);
        }
        project_psd_in_place(&mut cov, n, eff_floor, 0.0)?;
        return Ok(cov);
    }

    let mut cols: Vec<Vec<f64>> = vec![Vec::with_capacity(t_rows); n];
    for row in returns.chunks_exact(n) {
        for (col, &v) in cols.iter_mut().zip(row) {
            col.push(v);
        }
    }

    let mut empirical = vec![0.0_f64; n * n];
    let mut beta_sum = 0.0_f64;
    let mut scratch_z: Vec<f64> = Vec::with_capacity(t_rows);

    // Diagonal variances (ddof = 1) and diagonal Ledoit-Wolf variance contributions.
    for (i, col) in cols.iter().enumerate() {
        let mut count = 0usize;
        let mut sum = 0.0_f64;
        for &v in col {
            if v.is_finite() {
                count += 1;
                sum += v;
            }
        }
        if count < eff_min {
            return Err(RiskError::InvalidInput(format!(
                "ledoit_wolf_pairwise_psd asset {i} has only {count} finite observations (< {eff_min})"
            )));
        }
        let mean = sum / (count as f64);
        scratch_z.clear();
        let mut ss = 0.0_f64;
        for &v in col {
            if v.is_finite() {
                let d = v - mean;
                let z = d * d;
                ss += z;
                scratch_z.push(z);
            }
        }
        let s_mle = ss / (count as f64);
        let s_unbiased = (ss / ((count - 1) as f64)).max(0.0);
        if let Some(slot) = empirical.get_mut(i * n + i) {
            *slot = s_unbiased;
        }
        let mut var_z = 0.0_f64;
        for &z in &scratch_z {
            let dz = z - s_mle;
            var_z += dz * dz;
        }
        beta_sum += var_z / ((count as f64) * (count as f64));
    }

    // Off-diagonal pairwise-complete covariances (ddof = 1) and shrinkage variance terms.
    for (i, col_i) in cols.iter().enumerate() {
        let Some(rest) = cols.get(i + 1..) else {
            continue;
        };
        for (off, col_j) in rest.iter().enumerate() {
            let j = i + 1 + off;
            let mut m_ij = 0usize;
            let mut sum_i = 0.0_f64;
            let mut sum_j = 0.0_f64;
            for (&vi, &vj) in col_i.iter().zip(col_j.iter()) {
                if vi.is_finite() && vj.is_finite() {
                    m_ij += 1;
                    sum_i += vi;
                    sum_j += vj;
                }
            }
            if m_ij < 2 {
                continue;
            }
            let mu_i = sum_i / (m_ij as f64);
            let mu_j = sum_j / (m_ij as f64);
            scratch_z.clear();
            let mut cross = 0.0_f64;
            for (&vi, &vj) in col_i.iter().zip(col_j.iter()) {
                if vi.is_finite() && vj.is_finite() {
                    let z = (vi - mu_i) * (vj - mu_j);
                    cross += z;
                    scratch_z.push(z);
                }
            }
            let s_mle = cross / (m_ij as f64);
            let s_unbiased = cross / ((m_ij - 1) as f64);
            if let Some(slot) = empirical.get_mut(i * n + j) {
                *slot = s_unbiased;
            }
            if let Some(slot) = empirical.get_mut(j * n + i) {
                *slot = s_unbiased;
            }

            let mut var_z = 0.0_f64;
            for &z in &scratch_z {
                let dz = z - s_mle;
                var_z += dz * dz;
            }
            beta_sum += 2.0 * var_z / ((m_ij as f64) * (m_ij as f64));
        }
    }

    let trace: f64 = (0..n)
        .filter_map(|i| empirical.get(i * n + i).copied())
        .sum();
    let mu = trace / (n as f64);
    let mut delta_sum = 0.0_f64;
    for i in 0..n {
        let diag_diff = empirical.get(i * n + i).copied().unwrap_or(0.0) - mu;
        delta_sum += diag_diff * diag_diff;
        for j in (i + 1)..n {
            let cov = empirical.get(i * n + j).copied().unwrap_or(0.0);
            delta_sum += 2.0 * cov * cov;
        }
    }
    let delta = (delta_sum / (n as f64)).max(0.0);
    let beta_candidate = (beta_sum / (n as f64)).max(0.0);
    let beta = beta_candidate.min(delta);
    let shrinkage = if n == 1 || beta == 0.0 || delta <= 0.0 {
        0.0
    } else {
        (beta / delta).clamp(0.0, 1.0)
    };

    let mut covariance = vec![0.0_f64; n * n];
    for (i, (cov_row, emp_row)) in covariance
        .chunks_exact_mut(n)
        .zip(empirical.chunks_exact(n))
        .enumerate()
    {
        for (j, (dst, &emp_val)) in cov_row.iter_mut().zip(emp_row.iter()).enumerate() {
            let target = if i == j { mu } else { 0.0 };
            *dst = (1.0 - shrinkage) * emp_val + shrinkage * target;
        }
    }

    // Enforce strict symmetric positive-definiteness via shared spectral PSD projection.
    project_psd_in_place(&mut covariance, n, (1e-10 * mu).max(1e-12), 0.0)?;
    Ok(covariance)
}

/// Complete-case unbiased sample covariance (`ddof = 1`) over rows where all `n_assets`
/// have finite returns, symmetrized as `(S + S^T) / 2` (AF-115 / AF-144).
///
/// Matches `numpy.cov(X_complete, rowvar=False, ddof=1)` to machine precision.
pub fn sample_covariance_complete_case(
    returns: &[f64],
    t_rows: usize,
    n_assets: usize,
    min_obs: usize,
) -> Result<Vec<f64>, RiskError> {
    let eff_min = min_obs.max(2);
    if n_assets == 0 || t_rows < eff_min {
        return Err(RiskError::InvalidInput(format!(
            "sample_covariance_complete_case requires n_assets >= 1 and t_rows >= {eff_min}, got n_assets={n_assets}, t_rows={t_rows}"
        )));
    }
    let expected_len = t_rows.checked_mul(n_assets).ok_or_else(|| {
        RiskError::InvalidInput("sample_covariance_complete_case matrix size overflow".into())
    })?;
    if returns.len() != expected_len {
        return Err(RiskError::InvalidInput(format!(
            "sample_covariance_complete_case length {} != t_rows*n_assets ({expected_len})",
            returns.len()
        )));
    }

    let n = n_assets;
    let (complete_rows, complete_count): (Cow<'_, [f64]>, usize) =
        if returns.iter().all(|v| v.is_finite()) {
            (Cow::Borrowed(returns), t_rows)
        } else {
            let mut filtered = Vec::with_capacity(returns.len());
            let mut count = 0usize;
            for row in returns.chunks_exact(n) {
                if row.iter().all(|v| v.is_finite()) {
                    filtered.extend_from_slice(row);
                    count += 1;
                }
            }
            (Cow::Owned(filtered), count)
        };
    if complete_count < eff_min {
        return Err(RiskError::InvalidInput(format!(
            "sample_covariance_complete_case requires >= {eff_min} complete rows, got {complete_count}"
        )));
    }

    let view =
        so_linalg::view::mat_ref_row_major(&complete_rows, complete_count, n).map_err(|err| {
            RiskError::ComputationFailed(format!("sample_covariance_complete_case: {err}"))
        })?;
    let cov_mat = so_stats::cov_matrix(view, 1).map_err(|err| {
        RiskError::ComputationFailed(format!("sample_covariance_complete_case: {err}"))
    })?;
    let mut cov = so_linalg::view::mat_to_row_major(cov_mat.as_ref());
    if cov.iter().any(|v| !v.is_finite()) {
        return Err(RiskError::ComputationFailed(
            "sample_covariance_complete_case produced non-finite covariance".into(),
        ));
    }
    for i in 0..n {
        cov[i * n + i] = cov[i * n + i].max(0.0);
    }
    Ok(cov)
}

/// Exact complete-case unbiased sample covariance low-rank factorization
/// `Sigma = B^T B` (`B = (1 / sqrt(m - 1)) * X_c`) when complete rows `m * 2 < n_assets`.
pub(crate) fn sample_low_rank_complete_case(
    returns: &[f64],
    t_rows: usize,
    n_assets: usize,
    min_obs: usize,
) -> Result<Option<LowRankCovariance>, RiskError> {
    let eff_min = min_obs.max(2);
    if n_assets == 0 || t_rows < eff_min {
        return Err(RiskError::InvalidInput(format!(
            "sample_covariance_complete_case requires n_assets >= 1 and t_rows >= {eff_min}, got n_assets={n_assets}, t_rows={t_rows}"
        )));
    }
    let expected_len = t_rows.checked_mul(n_assets).ok_or_else(|| {
        RiskError::InvalidInput("sample_covariance_complete_case matrix size overflow".into())
    })?;
    if returns.len() != expected_len {
        return Err(RiskError::InvalidInput(format!(
            "sample_covariance_complete_case length {} != t_rows*n_assets ({expected_len})",
            returns.len()
        )));
    }
    let n = n_assets;
    let valid_rows: Vec<&[f64]> = returns
        .chunks_exact(n)
        .filter(|row| row.iter().all(|v| v.is_finite()))
        .collect();
    let m = valid_rows.len();
    if m < eff_min {
        return Err(RiskError::InvalidInput(format!(
            "sample_covariance_complete_case requires >= {eff_min} complete rows, got {m}"
        )));
    }
    if m.saturating_mul(2) >= n {
        return Ok(None);
    }

    let mut means = vec![0.0_f64; n];
    for row in &valid_rows {
        for (mean, &v) in means.iter_mut().zip(*row) {
            *mean += v;
        }
    }
    let inv_m = 1.0 / (m as f64);
    for mean in &mut means {
        *mean *= inv_m;
    }
    let inv_sqrt_denom = 1.0 / ((m - 1) as f64).sqrt();
    let mut factors = Vec::with_capacity(m * n);
    for row in &valid_rows {
        for (&v, &mean) in row.iter().zip(&means) {
            let scaled = (v - mean) * inv_sqrt_denom;
            if !scaled.is_finite() {
                return Err(RiskError::ComputationFailed(
                    "sample_covariance_complete_case produced non-finite factor".into(),
                ));
            }
            factors.push(scaled);
        }
    }
    Ok(Some(LowRankCovariance {
        diag: vec![0.0_f64; n],
        factors_k_by_n: factors,
        n_factors: m,
        n_assets: n,
    }))
}

/// Causal pairwise-complete EWMA covariance estimator with variance-preserving
/// diagonal shrinkage target and symmetric PSD eigenvalue floor (AF-153).
///
/// - Decay factor `lambda = 2^(-1 / halflife)` with chronological age weights
///   `w_s = lambda^(t - 1 - s)` (`w_{t-1} = 1.0` for the most recent row).
/// - Per-asset EWMA variance over all finite entries of column `i` uses the
///   reliability-weighted unbiased denominator `w1 - w2 / w1` (matching
///   `pandas.Series.ewm(halflife=halflife, adjust=True).var(bias=False)`),
///   floored at `1e-12`, requiring `count_i >= min_obs`.
/// - Pairwise EWMA correlation over jointly finite rows uses the exact
///   chronological weights `w_s`, recombined with each asset's full-history
///   EWMA standard deviation: `cov_ij = corr_ij * std_i * std_j`.
/// - Variance-preserving diagonal shrinkage keeps diagonal variances `var_i`
///   unchanged and scales off-diagonals by `(1.0 - diag_shrink)`.
/// - Enforces strict symmetric positive-definiteness via eigendecomposition
///   with floor `(max_eig * 1e-12).max(1e-12)`.
pub fn ewma_covariance_pairwise_psd(
    obs_mat: &[f64],
    t: usize,
    n: usize,
    min_obs: usize,
    halflife: f64,
    diag_shrink: f64,
) -> Result<Vec<f64>, RiskError> {
    if n == 0 || min_obs < 2 || t < min_obs {
        return Err(RiskError::InvalidInput(format!(
            "ewma_covariance_pairwise_psd requires n >= 1, min_obs >= 2, and t >= min_obs, got n={n}, min_obs={min_obs}, t={t}"
        )));
    }
    if !halflife.is_finite() || halflife <= 0.0 {
        return Err(RiskError::InvalidInput(format!(
            "ewma_covariance_pairwise_psd requires finite halflife > 0.0, got {halflife}"
        )));
    }
    if !diag_shrink.is_finite() || !(0.0..=1.0).contains(&diag_shrink) {
        return Err(RiskError::InvalidInput(format!(
            "ewma_covariance_pairwise_psd requires finite diag_shrink in [0.0, 1.0], got {diag_shrink}"
        )));
    }
    let expected_len = t.checked_mul(n).ok_or_else(|| {
        RiskError::InvalidInput("ewma_covariance_pairwise_psd matrix size overflow".into())
    })?;
    if obs_mat.len() != expected_len {
        return Err(RiskError::InvalidInput(format!(
            "ewma_covariance_pairwise_psd length {} != t*n ({expected_len})",
            obs_mat.len()
        )));
    }
    let cov_len = n.checked_mul(n).ok_or_else(|| {
        RiskError::InvalidInput("ewma_covariance_pairwise_psd covariance size overflow".into())
    })?;

    let lambda = 2.0_f64.powf(-1.0 / halflife);
    if !lambda.is_finite() || !(0.0..=1.0).contains(&lambda) {
        return Err(RiskError::InvalidInput(format!(
            "ewma_covariance_pairwise_psd produced invalid decay factor {lambda} for halflife={halflife}"
        )));
    }
    let mut weights = Vec::with_capacity(t);
    for s in 0..t {
        let age = t.saturating_sub(1).saturating_sub(s);
        let w = i32::try_from(age).map_or_else(|_| lambda.powf(age as f64), |exp| lambda.powi(exp));
        weights.push(w);
    }

    // Fast complete-case path (zero NaNs): vectorized factor construction + analytic SPD bypass
    // (or exact O(T^3) thin-SVD PSD projection when diag_shrink == 0 and t < n).
    if obs_mat.iter().all(|v| v.is_finite()) {
        return ewma_complete_case_dense(obs_mat, t, n, &weights, diag_shrink);
    }

    let mut cols: Vec<Vec<f64>> = vec![Vec::with_capacity(t); n];
    for row in obs_mat.chunks_exact(n) {
        for (col, &v) in cols.iter_mut().zip(row) {
            col.push(v);
        }
    }

    let mut vars = Vec::with_capacity(n);
    let mut stds = Vec::with_capacity(n);
    for (i, col) in cols.iter().enumerate() {
        let mut count = 0usize;
        let mut w1 = 0.0_f64;
        let mut w2 = 0.0_f64;
        let mut w_sum_r = 0.0_f64;
        for (&w, &r) in weights.iter().zip(col.iter()) {
            if r.is_finite() {
                count += 1;
                w1 += w;
                w2 += w * w;
                w_sum_r += w * r;
            }
        }
        if count < min_obs {
            return Err(RiskError::InvalidInput(format!(
                "ewma_covariance_pairwise_psd asset {i} has only {count} finite observations (< {min_obs})"
            )));
        }
        if !w1.is_finite() || w1 <= 0.0 {
            return Err(RiskError::ComputationFailed(format!(
                "ewma_covariance_pairwise_psd asset {i} has non-positive weight sum {w1}"
            )));
        }
        let denom = w1 - w2 / w1;
        if !denom.is_finite() || denom <= 0.0 {
            return Err(RiskError::ComputationFailed(format!(
                "ewma_covariance_pairwise_psd asset {i} has non-positive unbiased denominator {denom}"
            )));
        }
        let mean = w_sum_r / w1;
        let mut ss = 0.0_f64;
        for (&w, &r) in weights.iter().zip(col.iter()) {
            if r.is_finite() {
                let d = r - mean;
                ss += w * d * d;
            }
        }
        let var_i = (ss / denom).max(1e-12);
        if !var_i.is_finite() {
            return Err(RiskError::ComputationFailed(format!(
                "ewma_covariance_pairwise_psd asset {i} produced non-finite variance"
            )));
        }
        vars.push(var_i);
        stds.push(var_i.sqrt());
    }

    let mut covariance = vec![0.0_f64; cov_len];
    for (i, &var_i) in vars.iter().enumerate() {
        if let Some(slot) = covariance.get_mut(i * n + i) {
            *slot = var_i;
        }
    }

    let off_diag_scale = 1.0 - diag_shrink;
    if off_diag_scale > 0.0 {
        for (i, col_i) in cols.iter().enumerate() {
            let std_i = stds.get(i).copied().unwrap_or(0.0);
            let Some(rest) = cols.get(i + 1..) else {
                continue;
            };
            for (off, col_j) in rest.iter().enumerate() {
                let j = i + 1 + off;
                let std_j = stds.get(j).copied().unwrap_or(0.0);
                let mut overlap_count = 0usize;
                let mut w_sum = 0.0_f64;
                let mut sum_i = 0.0_f64;
                let mut sum_j = 0.0_f64;
                for ((&w, &ri), &rj) in weights.iter().zip(col_i.iter()).zip(col_j.iter()) {
                    if ri.is_finite() && rj.is_finite() {
                        overlap_count += 1;
                        w_sum += w;
                        sum_i += w * ri;
                        sum_j += w * rj;
                    }
                }
                if overlap_count < 2 || !w_sum.is_finite() || w_sum <= 0.0 {
                    continue;
                }
                let mu_i = sum_i / w_sum;
                let mu_j = sum_j / w_sum;
                let mut s_ii = 0.0_f64;
                let mut s_jj = 0.0_f64;
                let mut s_ij = 0.0_f64;
                for ((&w, &ri), &rj) in weights.iter().zip(col_i.iter()).zip(col_j.iter()) {
                    if ri.is_finite() && rj.is_finite() {
                        let di = ri - mu_i;
                        let dj = rj - mu_j;
                        s_ii += w * di * di;
                        s_jj += w * dj * dj;
                        s_ij += w * di * dj;
                    }
                }
                let corr_ij = if s_ii > 1e-24 && s_jj > 1e-24 {
                    (s_ij / (s_ii * s_jj).sqrt()).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let shrunk_cov = off_diag_scale * corr_ij * std_i * std_j;
                if let Some(slot) = covariance.get_mut(i * n + j) {
                    *slot = shrunk_cov;
                }
                if let Some(slot) = covariance.get_mut(j * n + i) {
                    *slot = shrunk_cov;
                }
            }
        }
    }

    project_psd_in_place(&mut covariance, n, 1e-12, 1e-12)?;
    Ok(covariance)
}

enum EwmaCompleteOutcome {
    /// Exact already-PSD low-rank factorization (no dense `project_psd_in_place` required).
    ExactLowRank(LowRankCovariance),
    /// Unprojected `diag + B^T B` requiring dense `project_psd_in_place`.
    NeedsDensePsd { diag: Vec<f64>, factors: Vec<f64> },
}

fn ewma_complete_case_core(
    obs_mat: &[f64],
    t: usize,
    n: usize,
    weights: &[f64],
    diag_shrink: f64,
) -> Result<EwmaCompleteOutcome, RiskError> {
    let mut w1 = 0.0_f64;
    let mut w2 = 0.0_f64;
    for &w in weights {
        w1 += w;
        w2 += w * w;
    }
    if !w1.is_finite() || w1 <= 0.0 {
        return Err(RiskError::ComputationFailed(format!(
            "ewma_covariance_pairwise_psd has non-positive weight sum {w1}"
        )));
    }
    let denom = w1 - w2 / w1;
    if !denom.is_finite() || denom <= 0.0 {
        return Err(RiskError::ComputationFailed(format!(
            "ewma_covariance_pairwise_psd has non-positive unbiased denominator {denom}"
        )));
    }

    let mut means = vec![0.0_f64; n];
    for (&w, row) in weights.iter().zip(obs_mat.chunks_exact(n)) {
        for (m, &r) in means.iter_mut().zip(row) {
            *m += w * r;
        }
    }
    let inv_w1 = 1.0 / w1;
    for m in &mut means {
        *m *= inv_w1;
    }

    let mut s_diag = vec![0.0_f64; n];
    for (&w, row) in weights.iter().zip(obs_mat.chunks_exact(n)) {
        for ((acc, &r), &m) in s_diag.iter_mut().zip(row).zip(&means) {
            let d = r - m;
            *acc += w * d * d;
        }
    }

    let mut vars = Vec::with_capacity(n);
    let mut stds = Vec::with_capacity(n);
    let mut has_zero_vol = false;
    for (i, &s_ii) in s_diag.iter().enumerate() {
        let var_i = (s_ii / denom).max(1e-12);
        if !var_i.is_finite() {
            return Err(RiskError::ComputationFailed(format!(
                "ewma_covariance_pairwise_psd asset {i} produced non-finite variance"
            )));
        }
        if s_ii <= 1e-24 {
            has_zero_vol = true;
        }
        vars.push(var_i);
        stds.push(var_i.sqrt());
    }

    let off_diag_scale = 1.0 - diag_shrink;
    if off_diag_scale <= 0.0 || n == 1 {
        let max_v = vars.iter().copied().fold(0.0_f64, f64::max);
        let eff_floor = (max_v * 1e-12).max(1e-12);
        for v in &mut vars {
            *v = v.max(eff_floor);
        }
        return Ok(EwmaCompleteOutcome::ExactLowRank(LowRankCovariance {
            diag: vars,
            factors_k_by_n: Vec::new(),
            n_factors: 0,
            n_assets: n,
        }));
    }

    let sqrt_off = off_diag_scale.sqrt();
    let mut col_scale = Vec::with_capacity(n);
    let mut diag = Vec::with_capacity(n);
    for i in 0..n {
        if s_diag[i] > 1e-24 {
            col_scale.push(sqrt_off * stds[i] / s_diag[i].sqrt());
            diag.push(diag_shrink * vars[i]);
        } else {
            col_scale.push(0.0);
            diag.push(vars[i]);
        }
    }

    let mut factors = vec![0.0_f64; t * n];
    for ((&w, src_row), dst_row) in weights
        .iter()
        .zip(obs_mat.chunks_exact(n))
        .zip(factors.chunks_exact_mut(n))
    {
        let sw = w.sqrt();
        for (((dst, &r), &m), &cs) in dst_row.iter_mut().zip(src_row).zip(&means).zip(&col_scale) {
            *dst = sw * cs * (r - m);
        }
    }

    if diag_shrink > 0.0 {
        let tr_sigma: f64 = vars.iter().sum();
        let conservative_floor = (tr_sigma * 1e-12).max(1e-12);
        let eps_margin = (n as f64) * 1e-12 * off_diag_scale * tr_sigma;
        let all_clear = diag.iter().zip(&s_diag).all(|(&d_i, &s_ii)| {
            if s_ii > 1e-24 {
                d_i >= conservative_floor + eps_margin
            } else {
                // Zero-vol asset has an identically zero column in `B`, so its exact
                // decoupled eigenvalue is `d_i` with zero `B^T B` roundoff.
                d_i >= conservative_floor
            }
        });
        if all_clear && tr_sigma.is_finite() && factors.iter().all(|v| v.is_finite()) {
            return Ok(EwmaCompleteOutcome::ExactLowRank(LowRankCovariance {
                diag,
                factors_k_by_n: factors,
                n_factors: t,
                n_assets: n,
            }));
        }
        return Ok(EwmaCompleteOutcome::NeedsDensePsd { diag, factors });
    }

    // diag_shrink == 0.0 and t < n: exact spectral PSD projection via O(T^2 * N + T^3)
    // thin eigendecomposition of the tiny (t x t) Gram matrix M = B B^T.
    if t < n {
        let mut gram = vec![0.0_f64; t * t];
        for r in 0..t {
            let row_r = &factors[r * n..(r + 1) * n];
            let g_rr = dot_f64(row_r, row_r);
            gram[r * t + r] = g_rr;
            for s in (r + 1)..t {
                let row_s = &factors[s * n..(s + 1) * n];
                let g_rs = dot_f64(row_r, row_s);
                gram[r * t + s] = g_rs;
                gram[s * t + r] = g_rs;
            }
        }
        if gram.iter().any(|v| !v.is_finite()) {
            return Err(RiskError::ComputationFailed(
                "ewma_covariance_pairwise_psd thin Gram matrix is non-finite".into(),
            ));
        }
        let gram_ref = mat_ref_row_major(&gram, t, t).map_err(|err| {
            RiskError::ComputationFailed(format!(
                "ewma_covariance_pairwise_psd thin Gram view failed: {err}"
            ))
        })?;
        let eig = SymEigSolver::factor_with_par(gram_ref, Par::Seq).map_err(|err| {
            RiskError::ComputationFailed(format!(
                "ewma_covariance_pairwise_psd thin eigendecomposition failed: {err}"
            ))
        })?;
        let mut max_eig = if has_zero_vol { 1e-12_f64 } else { 0.0_f64 };
        for &lam in eig.eigenvalues() {
            if !lam.is_finite() {
                return Err(RiskError::ComputationFailed(
                    "ewma_covariance_pairwise_psd thin eigendecomposition produced non-finite eigenvalue"
                        .into(),
                ));
            }
            if lam > max_eig {
                max_eig = lam;
            }
        }
        let eff_floor = (max_eig * 1e-12).max(1e-12);
        if !eff_floor.is_finite() {
            return Err(RiskError::ComputationFailed(
                "ewma_covariance_pairwise_psd produced non-finite PSD floor".into(),
            ));
        }
        let vecs = eig.eigenvectors();
        let mut proj_factors = Vec::new();
        let mut k_kept = 0usize;
        for (k, &lam) in eig.eigenvalues().iter().enumerate() {
            if lam > eff_floor {
                let scale = ((lam - eff_floor) / lam).sqrt();
                let start = proj_factors.len();
                proj_factors.resize(start + n, 0.0_f64);
                let out_row = &mut proj_factors[start..start + n];
                for (r, b_row) in factors.chunks_exact(n).enumerate() {
                    let coeff = scale * vecs[(r, k)];
                    if coeff != 0.0 {
                        for (dst, &bv) in out_row.iter_mut().zip(b_row) {
                            *dst += coeff * bv;
                        }
                    }
                }
                k_kept += 1;
            }
        }
        return Ok(EwmaCompleteOutcome::ExactLowRank(LowRankCovariance {
            diag: vec![eff_floor; n],
            factors_k_by_n: proj_factors,
            n_factors: k_kept,
            n_assets: n,
        }));
    }

    Ok(EwmaCompleteOutcome::NeedsDensePsd { diag, factors })
}

fn ewma_complete_case_dense(
    obs_mat: &[f64],
    t: usize,
    n: usize,
    weights: &[f64],
    diag_shrink: f64,
) -> Result<Vec<f64>, RiskError> {
    match ewma_complete_case_core(obs_mat, t, n, weights, diag_shrink)? {
        EwmaCompleteOutcome::ExactLowRank(lr) => lr.to_dense(),
        EwmaCompleteOutcome::NeedsDensePsd { diag, factors } => {
            let mut cov = syrk_plus_diag(&factors, t, n, &diag);
            project_psd_in_place(&mut cov, n, 1e-12, 1e-12)?;
            Ok(cov)
        }
    }
}

/// Exact complete-case EWMA low-rank factorization `Sigma = diag(d) + B^T B`
/// when all entries are finite and `t * 2 < n`.
pub(crate) fn ewma_low_rank_complete_case(
    obs_mat: &[f64],
    t: usize,
    n: usize,
    min_obs: usize,
    halflife: f64,
    diag_shrink: f64,
) -> Result<Option<LowRankCovariance>, RiskError> {
    if n == 0 || min_obs < 2 || t < min_obs {
        return Err(RiskError::InvalidInput(format!(
            "ewma_covariance_pairwise_psd requires n >= 1, min_obs >= 2, and t >= min_obs, got n={n}, min_obs={min_obs}, t={t}"
        )));
    }
    if !halflife.is_finite() || halflife <= 0.0 {
        return Err(RiskError::InvalidInput(format!(
            "ewma_covariance_pairwise_psd requires finite halflife > 0.0, got {halflife}"
        )));
    }
    if !diag_shrink.is_finite() || !(0.0..=1.0).contains(&diag_shrink) {
        return Err(RiskError::InvalidInput(format!(
            "ewma_covariance_pairwise_psd requires finite diag_shrink in [0.0, 1.0], got {diag_shrink}"
        )));
    }
    let expected_len = t.checked_mul(n).ok_or_else(|| {
        RiskError::InvalidInput("ewma_covariance_pairwise_psd matrix size overflow".into())
    })?;
    if obs_mat.len() != expected_len {
        return Err(RiskError::InvalidInput(format!(
            "ewma_covariance_pairwise_psd length {} != t*n ({expected_len})",
            obs_mat.len()
        )));
    }
    if t.saturating_mul(2) >= n || !obs_mat.iter().all(|v| v.is_finite()) {
        return Ok(None);
    }
    let lambda = 2.0_f64.powf(-1.0 / halflife);
    if !lambda.is_finite() || !(0.0..=1.0).contains(&lambda) {
        return Err(RiskError::InvalidInput(format!(
            "ewma_covariance_pairwise_psd produced invalid decay factor {lambda} for halflife={halflife}"
        )));
    }
    let mut weights = Vec::with_capacity(t);
    for s in 0..t {
        let age = t.saturating_sub(1).saturating_sub(s);
        let w = i32::try_from(age).map_or_else(|_| lambda.powf(age as f64), |exp| lambda.powi(exp));
        weights.push(w);
    }
    match ewma_complete_case_core(obs_mat, t, n, &weights, diag_shrink)? {
        EwmaCompleteOutcome::ExactLowRank(lr) => Ok(Some(lr)),
        EwmaCompleteOutcome::NeedsDensePsd { .. } => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cov::RiskModelId;
    use crate::tests::{SyntheticReturnView, synthetic_dates, synthetic_return_panel};

    #[test]
    fn covariance_matrix_validated_construction_and_checked_indexing() {
        let empty = CovarianceMatrix::try_new(0, vec![]).unwrap();
        assert_eq!(empty.dim(), 0);
        assert!(empty.as_slice().is_empty());
        assert_eq!(empty.get(0, 0), None);

        let mat = CovarianceMatrix::try_new(2, vec![1.0, 0.25, 0.25, 2.0]).unwrap();
        assert_eq!(mat.dim(), 2);
        assert_eq!(mat.as_slice(), &[1.0, 0.25, 0.25, 2.0]);
        assert_eq!(mat.get(0, 0), Some(1.0));
        assert_eq!(mat.get(0, 1), Some(0.25));
        assert_eq!(mat.get(1, 0), Some(0.25));
        assert_eq!(mat.get(1, 1), Some(2.0));
        assert_eq!(mat.get(2, 0), None);
        assert_eq!(mat.get(0, 2), None);

        assert!(CovarianceMatrix::try_new(2, vec![1.0, 2.0, 3.0]).is_err());
        assert!(CovarianceMatrix::try_new(usize::MAX, vec![]).is_err());
        assert!(CovarianceMatrix::try_new(2, vec![1.0, f64::NAN, 0.0, 1.0]).is_err());
        assert!(CovarianceMatrix::try_new(2, vec![1.0, f64::INFINITY, 0.0, 1.0]).is_err());
    }

    #[test]
    fn ledoit_wolf_declaration_validation_and_digest_model_id_parity() {
        assert!(
            LedoitWolfDeclaration {
                lookback_sessions: 60,
                minimum_observations: 20,
            }
            .validate()
            .is_ok()
        );
        assert!(
            LedoitWolfDeclaration {
                lookback_sessions: 2,
                minimum_observations: 1,
            }
            .validate()
            .is_err()
        );
        assert!(
            LedoitWolfDeclaration {
                lookback_sessions: 10,
                minimum_observations: 20,
            }
            .validate()
            .is_err()
        );

        let mut sink = Sha256Sink::new();
        hash_bytes(&mut sink, b"alfars.risk.test-prefix\0").unwrap();
        let digest = finish_digest(sink);
        let hex = digest_to_hex(digest);
        let parsed = RiskModelId::new(u64::from_str_radix(&hex[..16], 16).unwrap());
        assert_eq!(model_id_from_digest(digest), parsed);
    }

    /// Independent explicit outer-product Ledoit-Wolf reference:
    /// `beta_bar = (1 / (n * t^2)) * sum_t ||x_t x_t^T - S||_F^2`,
    /// `delta = (1 / n) * ||S - mu * I||_F^2`.
    fn independent_lw_reference(values: &[f64], t: usize, n: usize) -> (Vec<f64>, f64) {
        let mut means = vec![0.0; n];
        for row in values.chunks_exact(n) {
            for (m, &v) in means.iter_mut().zip(row) {
                *m += v / t as f64;
            }
        }
        let centered: Vec<f64> = values
            .chunks_exact(n)
            .flat_map(|row| row.iter().zip(&means).map(|(&v, &m)| v - m))
            .collect();
        let mut s = vec![0.0; n * n];
        for row in centered.chunks_exact(n) {
            for i in 0..n {
                for j in 0..n {
                    s[i * n + j] += row[i] * row[j] / t as f64;
                }
            }
        }
        let mu: f64 = (0..n).map(|i| s[i * n + i]).sum::<f64>() / n as f64;
        let mut delta_sq = 0.0;
        for i in 0..n {
            for j in 0..n {
                let target = if i == j { mu } else { 0.0 };
                let diff = s[i * n + j] - target;
                delta_sq += diff * diff;
            }
        }
        let delta = delta_sq / n as f64;
        let mut outer_diff_sq = 0.0;
        for row in centered.chunks_exact(n) {
            for i in 0..n {
                for j in 0..n {
                    let diff = row[i] * row[j] - s[i * n + j];
                    outer_diff_sq += diff * diff;
                }
            }
        }
        let beta_bar = outer_diff_sq / ((n * t * t) as f64);
        let beta = beta_bar.min(delta);
        let shrinkage = if n == 1 || beta == 0.0 || delta <= 0.0 {
            0.0
        } else {
            beta / delta
        };
        let mut cov = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let target = if i == j { mu } else { 0.0 };
                cov[i * n + j] = (1.0 - shrinkage) * s[i * n + j] + shrinkage * target;
            }
        }
        (cov, shrinkage)
    }

    #[test]
    fn ledoit_wolf_from_view_matches_outer_product_reference_and_tamper_guards() {
        let as_of = Timestamp::from_civil_utc(2025, 3, 1, 1, 0, 0, 0).unwrap();
        for (t, n, seed) in [(60, 5, 11), (6, 8, 22), (2, 3, 33)] {
            let input = synthetic_return_panel(t, n, as_of, seed);
            let declaration = LedoitWolfDeclaration {
                lookback_sessions: input.lookback_sessions(),
                minimum_observations: input.minimum_observations(),
            };
            let actual = ledoit_wolf_from_view(&declaration, &input, as_of).unwrap();
            let (expected_cov, expected_shrinkage) = independent_lw_reference(input.values(), t, n);
            assert!((actual.shrinkage - expected_shrinkage).abs() <= 1e-12);
            for (rust, ref_val) in actual.covariance.as_slice().iter().zip(&expected_cov) {
                assert!((rust - ref_val).abs() <= 1e-12, "{rust} != {ref_val}");
            }
            actual.validate_owner().unwrap();

            // Tamper checks on CovarianceView owner identity.
            let mut changed_decl = actual.clone();
            changed_decl.declaration.minimum_observations += 1;
            assert!(changed_decl.validate_owner().is_err());

            if n > 1 {
                let mut changed_axis = actual.clone();
                changed_axis.asset_keys.rotate_left(1);
                assert!(changed_axis.validate_owner().is_err());
            }

            let mut changed_model = actual.clone();
            changed_model.model = RiskModelId::new(actual.model.0.wrapping_add(1));
            assert!(changed_model.validate_owner().is_err());

            let mut changed_fp = actual.clone();
            changed_fp.input_fingerprint.push('0');
            assert!(changed_fp.validate_owner().is_err());

            let bad_time = Timestamp::from_micros(as_of.micros() + 1);
            assert!(ledoit_wolf_from_view(&declaration, &input, bad_time).is_err());
        }
    }

    #[test]
    fn ledoit_wolf_from_view_degenerate_branches_exact() {
        let as_of = Timestamp::from_civil_utc(2025, 3, 2, 1, 0, 0, 0).unwrap();
        let decl = LedoitWolfDeclaration {
            lookback_sessions: 20,
            minimum_observations: 20,
        };

        // N = 1 -> shrinkage == 0.0 and exact MLE variance.
        let one = synthetic_return_panel(20, 1, as_of, 701);
        let cov_one = ledoit_wolf_from_view(&decl, &one, as_of).unwrap();
        assert_eq!(cov_one.shrinkage, 0.0);
        assert_eq!(cov_one.covariance.dim(), 1);
        assert!(cov_one.covariance.get(0, 0).unwrap() > 0.0);

        // All-zero returns -> shrinkage == 0.0 and exact 0.0 matrix.
        let zero = SyntheticReturnView::new(
            as_of,
            vec![100, 200, 300],
            synthetic_dates(19_000, 20),
            vec![0.0; 20 * 3],
            20,
            20,
            "all-zero",
        );
        let cov_zero = ledoit_wolf_from_view(&decl, &zero, as_of).unwrap();
        assert_eq!(cov_zero.shrinkage, 0.0);
        assert!(
            cov_zero
                .covariance
                .as_slice()
                .iter()
                .all(|v| v.to_bits() == 0.0_f64.to_bits())
        );

        // Scaled-identity empirical covariance (delta == 0) -> shrinkage == 0.0.
        // Orthogonal +/-0.01 rows across 2 assets: S = 0.0001 * I.
        let ortho_vals = vec![0.01, 0.01, 0.01, -0.01, -0.01, 0.01, -0.01, -0.01];
        let ortho_decl = LedoitWolfDeclaration {
            lookback_sessions: 4,
            minimum_observations: 4,
        };
        let ortho = SyntheticReturnView::new(
            as_of,
            vec![100, 200],
            synthetic_dates(19_000, 4),
            ortho_vals,
            4,
            4,
            "scaled-identity",
        );
        let cov_ortho = ledoit_wolf_from_view(&ortho_decl, &ortho, as_of).unwrap();
        assert_eq!(cov_ortho.shrinkage, 0.0);
        assert!((cov_ortho.covariance.get(0, 0).unwrap() - 0.0001).abs() < 1e-15);
        assert!(cov_ortho.covariance.get(0, 1).unwrap().abs() < 1e-15);

        // Invalidated input owner fails closed.
        let mut bad_owner = one;
        bad_owner.valid_owner = false;
        assert!(ledoit_wolf_from_view(&decl, &bad_owner, as_of).is_err());
    }

    #[test]
    fn af115_staggered_listing_variance_no_collapse_and_min_obs_guard() {
        let t_rows = 250;
        let n_assets = 3;
        let mut returns = vec![f64::NAN; t_rows * n_assets];
        for t in 0..t_rows {
            let v = if t % 2 == 0 { 0.02 } else { -0.02 };
            returns[t * n_assets] = v;
            if t >= 230 {
                returns[t * n_assets + 1] = v;
            }
            if t >= 245 {
                returns[t * n_assets + 2] = v;
            }
        }

        assert!(diagonal_variance_masked(&returns, t_rows, n_assets, 10).is_err());
        assert!(ledoit_wolf_pairwise_psd(&returns, t_rows, n_assets, 10).is_err());

        let mut ret2 = vec![f64::NAN; t_rows * 2];
        for t in 0..t_rows {
            let v = if t % 2 == 0 { 0.02 } else { -0.02 };
            ret2[t * 2] = v;
            if t >= 230 {
                ret2[t * 2 + 1] = v;
            }
        }
        let vars = diagonal_variance_masked(&ret2, t_rows, 2, 20).unwrap();
        let expected_v0 = 250.0 * 0.0004 / 249.0;
        let expected_v1 = 20.0 * 0.0004 / 19.0;
        assert!((vars[0] - expected_v0).abs() <= 1e-14);
        assert!(
            (vars[1] - expected_v1).abs() <= 1e-14,
            "staggered asset variance must not collapse: got {}, expected {expected_v1}",
            vars[1]
        );
    }

    #[test]
    fn af115_ledoit_wolf_pairwise_psd_strictly_pd_under_non_psd_staggered_pattern() {
        let t_rows = 30;
        let n = 3;
        let mut returns = vec![f64::NAN; t_rows * n];
        for k in 0..10 {
            let x = (k as f64 - 4.5) * 0.01;
            returns[k * n] = x;
            returns[k * n + 1] = x;
            returns[(10 + k) * n + 1] = x;
            returns[(10 + k) * n + 2] = x;
            returns[(20 + k) * n] = x;
            returns[(20 + k) * n + 2] = -x;
        }

        let cov = ledoit_wolf_pairwise_psd(&returns, t_rows, n, 10).unwrap();
        assert_eq!(cov.len(), n * n);
        for i in 0..n {
            for j in 0..n {
                assert_eq!(cov[i * n + j], cov[j * n + i], "symmetry at ({i},{j})");
            }
        }
        let eig = SymEigSolver::factor_with_par(mat_ref_row_major(&cov, n, n).unwrap(), Par::Seq)
            .unwrap();
        for &lam in eig.eigenvalues() {
            assert!(
                lam > 0.0,
                "expected strictly positive eigenvalue, got {lam}"
            );
        }
        for test_v in [
            [1.0, -1.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, -0.8, 0.3],
        ] {
            let mut quad = 0.0;
            for i in 0..n {
                for j in 0..n {
                    quad += test_v[i] * cov[i * n + j] * test_v[j];
                }
            }
            assert!(quad > 0.0, "v^T Sigma v must be > 0, got {quad}");
        }
    }

    #[test]
    fn af144_sample_covariance_complete_case_matches_analytical_np_cov_ddof1() {
        let returns = vec![
            1.0,
            2.0,
            -1.0,
            f64::NAN,
            100.0,
            -50.0,
            3.0,
            5.0,
            1.0,
            2.0,
            4.0,
            0.0,
            99.0,
            f64::NAN,
            88.0,
            6.0,
            9.0,
            4.0,
        ];
        let cov = sample_covariance_complete_case(&returns, 6, 3, 4).unwrap();
        let expected = [
            14.0 / 3.0,
            19.0 / 3.0,
            14.0 / 3.0,
            19.0 / 3.0,
            26.0 / 3.0,
            19.0 / 3.0,
            14.0 / 3.0,
            19.0 / 3.0,
            14.0 / 3.0,
        ];
        for (idx, (&a, &e)) in cov.iter().zip(&expected).enumerate() {
            assert!(
                (a - e).abs() <= 1e-12,
                "complete-case cov mismatch at {idx}: got {a}, expected {e}"
            );
        }
        for i in 0..3 {
            for j in (i + 1)..3 {
                assert_eq!(cov[i * 3 + j], cov[j * 3 + i], "exact bitwise symmetry");
            }
        }
        assert!(sample_covariance_complete_case(&returns, 6, 3, 5).is_err());

        // Zero-copy all-finite path must match the NaN-filtered 4 complete rows and diagonal_variance_masked.
        let complete_only = vec![1.0, 2.0, -1.0, 3.0, 5.0, 1.0, 2.0, 4.0, 0.0, 6.0, 9.0, 4.0];
        let cov_complete = sample_covariance_complete_case(&complete_only, 4, 3, 4).unwrap();
        let diag_vars = diagonal_variance_masked(&complete_only, 4, 3, 4).unwrap();
        for (idx, (&a, &b)) in cov_complete.iter().zip(&cov).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "all-finite path mismatch at {idx}"
            );
        }
        for (i, &diag_var) in diag_vars.iter().enumerate() {
            assert!((cov_complete[i * 3 + i] - diag_var).abs() <= 1e-14);
        }
        // Constant zero-variance column stays non-negative and exact 0.0.
        let flat = vec![5.0, 1.0, 5.0, 3.0, 5.0, 5.0];
        let cov_flat = sample_covariance_complete_case(&flat, 3, 2, 2).unwrap();
        assert_eq!(cov_flat[0], 0.0);
        assert_eq!(cov_flat[1], 0.0);
        assert_eq!(cov_flat[2], 0.0);
        assert!((cov_flat[3] - 4.0).abs() <= 1e-14);
        let var_flat = diagonal_variance_masked(&flat, 3, 2, 2).unwrap();
        assert_eq!(var_flat[0], 0.0);
        assert!((var_flat[1] - 4.0).abs() <= 1e-14);
    }

    #[test]
    fn af153_ewma_complete_data_matches_exact_unbiased_ewma_formula() {
        let t_rows = 60;
        let n = 4;
        let halflife = 15.0;
        let mut state = 0xAF153_u64;
        let mut next_f = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 0.04
        };
        let mut obs = vec![0.0_f64; t_rows * n];
        for s in 0..t_rows {
            let market = next_f();
            for j in 0..n {
                obs[s * n + j] = (0.3 + 0.2 * (j as f64)) * market + next_f();
            }
        }

        let lambda = 2.0_f64.powf(-1.0 / halflife);
        let weights: Vec<f64> = (0..t_rows)
            .map(|s| lambda.powi((t_rows - 1 - s) as i32))
            .collect();
        let w1: f64 = weights.iter().sum();
        let w2: f64 = weights.iter().map(|w| w * w).sum();
        let denom = w1 - w2 / w1;

        let mut means = vec![0.0_f64; n];
        for (s, &w) in weights.iter().enumerate() {
            for j in 0..n {
                means[j] += w * obs[s * n + j];
            }
        }
        for m in &mut means {
            *m /= w1;
        }
        let mut expected = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for (s, &w) in weights.iter().enumerate() {
                    acc += w * (obs[s * n + i] - means[i]) * (obs[s * n + j] - means[j]);
                }
                expected[i * n + j] = acc / denom;
            }
        }

        let actual = ewma_covariance_pairwise_psd(&obs, t_rows, n, 10, halflife, 0.0).unwrap();
        assert_eq!(actual.len(), n * n);
        for i in 0..n {
            for j in 0..n {
                let a = actual[i * n + j];
                let e = expected[i * n + j];
                assert!(
                    (a - e).abs() < 1e-12,
                    "complete-data EWMA mismatch at ({i},{j}): actual={a}, expected={e}"
                );
            }
        }

        let col0: Vec<f64> = (0..t_rows).map(|s| obs[s * n]).collect();
        let single = ewma_covariance_pairwise_psd(&col0, t_rows, 1, 10, halflife, 0.0).unwrap();
        assert_eq!(single.len(), 1);
        assert!(
            (single[0] - expected[0]).abs() < 1e-12,
            "single-asset EWMA mismatch: actual={}, expected={}",
            single[0],
            expected[0]
        );
    }

    #[test]
    fn af153_ewma_variance_preserving_diagonal_shrinkage_100x_variance_ratio() {
        let t_rows = 120;
        let n = 2;
        let halflife = 20.0;
        let bond_vol = 0.02 / 252.0_f64.sqrt();
        let eq_vol = 0.20 / 252.0_f64.sqrt();

        let mut state = 0xB0AD_E001_u64;
        let mut next_unit = || -> f64 {
            let mut acc = 0.0_f64;
            for _ in 0..6 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                acc += ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
            }
            acc * 2.0_f64.sqrt()
        };

        let mut obs = vec![0.0_f64; t_rows * n];
        for s in 0..t_rows {
            let z0 = next_unit();
            let z1 = 0.35 * z0 + (1.0 - 0.35_f64 * 0.35).sqrt() * next_unit();
            obs[s * n] = bond_vol * z0;
            obs[s * n + 1] = eq_vol * z1;
        }

        let cov_raw = ewma_covariance_pairwise_psd(&obs, t_rows, n, 20, halflife, 0.0).unwrap();
        let cov_shrunk = ewma_covariance_pairwise_psd(&obs, t_rows, n, 20, halflife, 0.10).unwrap();
        let cov_diag = ewma_covariance_pairwise_psd(&obs, t_rows, n, 20, halflife, 1.0).unwrap();

        assert!(
            cov_raw[0] > 1e-7 && cov_raw[0] < 1e-5,
            "bond var={}",
            cov_raw[0]
        );
        assert!(
            cov_raw[3] / cov_raw[0] > 40.0,
            "expected ~100x variance ratio, got {}",
            cov_raw[3] / cov_raw[0]
        );

        assert!(
            (cov_shrunk[0] - cov_raw[0]).abs() < 1e-12,
            "bond variance must be preserved: raw={}, shrunk={}",
            cov_raw[0],
            cov_shrunk[0]
        );
        assert!(
            (cov_shrunk[3] - cov_raw[3]).abs() < 1e-12,
            "equity variance must be preserved: raw={}, shrunk={}",
            cov_raw[3],
            cov_shrunk[3]
        );
        assert!(
            (cov_shrunk[1] - 0.90 * cov_raw[1]).abs() < 1e-12,
            "off-diagonal must scale by 0.90: raw={}, shrunk={}",
            cov_raw[1],
            cov_shrunk[1]
        );
        assert_eq!(cov_shrunk[1], cov_shrunk[2], "exact symmetry");

        assert!((cov_diag[0] - cov_raw[0]).abs() < 1e-12);
        assert!((cov_diag[3] - cov_raw[3]).abs() < 1e-12);
        assert_eq!(cov_diag[1], 0.0);
        assert_eq!(cov_diag[2], 0.0);
    }

    #[test]
    fn af153_ewma_staggered_listing_preserves_mature_variance_and_enforces_psd() {
        let t_rows = 80;
        let halflife = 15.0;
        let mut state = 0x57A9_9E2Du64;
        let mut next_f = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 0.03
        };

        let mature_series: Vec<f64> = (0..t_rows).map(|_| next_f()).collect();
        let mut obs2 = vec![f64::NAN; t_rows * 2];
        for s in 0..t_rows {
            obs2[s * 2] = mature_series[s];
            if s >= 55 {
                obs2[s * 2 + 1] = 0.6 * mature_series[s] + next_f();
            }
        }

        let standalone =
            ewma_covariance_pairwise_psd(&mature_series, t_rows, 1, 20, halflife, 0.1).unwrap();
        let staggered = ewma_covariance_pairwise_psd(&obs2, t_rows, 2, 20, halflife, 0.1).unwrap();

        assert!(
            (staggered[0] - standalone[0]).abs() < 1e-15,
            "mature asset variance drifted under staggered listing: standalone={}, staggered={}",
            standalone[0],
            staggered[0]
        );
        assert_eq!(staggered[1], staggered[2], "symmetry");
        let eig2 =
            SymEigSolver::factor_with_par(mat_ref_row_major(&staggered, 2, 2).unwrap(), Par::Seq)
                .unwrap();
        for &lam in eig2.eigenvalues() {
            assert!(
                lam >= 0.0,
                "staggered 2x2 must be PSD, got eigenvalue {lam}"
            );
        }

        let t3 = 30;
        let n3 = 3;
        let mut obs3 = vec![f64::NAN; t3 * n3];
        for k in 0..10 {
            let x = (k as f64 - 4.5) * 0.01;
            obs3[k * n3] = x;
            obs3[k * n3 + 1] = x;
            obs3[(10 + k) * n3 + 1] = x;
            obs3[(10 + k) * n3 + 2] = x;
            obs3[(20 + k) * n3] = x;
            obs3[(20 + k) * n3 + 2] = -x;
        }
        let cov3 = ewma_covariance_pairwise_psd(&obs3, t3, n3, 10, 12.0, 0.0).unwrap();
        for i in 0..n3 {
            for j in 0..n3 {
                assert_eq!(cov3[i * n3 + j], cov3[j * n3 + i], "symmetry at ({i},{j})");
            }
        }
        let eig3 =
            SymEigSolver::factor_with_par(mat_ref_row_major(&cov3, n3, n3).unwrap(), Par::Seq)
                .unwrap();
        for &lam in eig3.eigenvalues() {
            assert!(
                lam > 0.0,
                "non-PSD staggered pattern must be projected to strict PD, got eigenvalue {lam}"
            );
        }
    }

    #[test]
    fn af153_ewma_invalid_parameters_rejected() {
        let valid = vec![0.01, -0.02, 0.03, -0.01, 0.02, 0.01, -0.02, 0.02];
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, 5.0, 0.1).is_ok());

        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, 0.0, 0.1).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, -5.0, 0.1).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, f64::NAN, 0.1).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, f64::INFINITY, 0.1).is_err());

        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, 5.0, -0.01).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, 5.0, 1.01).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, 5.0, f64::NAN).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, 5.0, f64::INFINITY).is_err());

        assert!(ewma_covariance_pairwise_psd(&[], 4, 0, 2, 5.0, 0.1).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 1, 5.0, 0.1).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 5, 5.0, 0.1).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid[..6], 4, 2, 2, 5.0, 0.1).is_err());

        let sparse = vec![0.01, f64::NAN, 0.02, f64::NAN, -0.01, f64::NAN, 0.03, 0.01];
        assert!(ewma_covariance_pairwise_psd(&sparse, 4, 2, 2, 5.0, 0.1).is_err());
    }

    fn synthetic_complete_returns(t_rows: usize, n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        let mut next_f = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 0.04
        };
        let mut out = vec![0.0_f64; t_rows * n];
        for s in 0..t_rows {
            let mkt = next_f();
            let style = next_f();
            for j in 0..n {
                let beta = 0.5 + ((j % 7) as f64) * 0.12;
                let tilt = if j % 2 == 0 { 0.4 } else { -0.4 };
                out[s * n + j] = beta * mkt + tilt * style + next_f();
            }
        }
        out
    }

    /// Independent scalar pairwise reference for complete-case Ledoit-Wolf + PSD projection.
    fn lw_pairwise_scalar_reference(returns: &[f64], t: usize, n: usize) -> Vec<f64> {
        let mut cols: Vec<Vec<f64>> = vec![Vec::with_capacity(t); n];
        for row in returns.chunks_exact(n) {
            for (c, &v) in cols.iter_mut().zip(row) {
                c.push(v);
            }
        }
        let mut emp = vec![0.0_f64; n * n];
        let mut beta_sum = 0.0_f64;
        for i in 0..n {
            for j in i..n {
                let mu_i: f64 = cols[i].iter().sum::<f64>() / (t as f64);
                let mu_j: f64 = cols[j].iter().sum::<f64>() / (t as f64);
                let zs: Vec<f64> = cols[i]
                    .iter()
                    .zip(&cols[j])
                    .map(|(&vi, &vj)| (vi - mu_i) * (vj - mu_j))
                    .collect();
                let cross: f64 = zs.iter().sum();
                let s_mle = cross / (t as f64);
                let s_unb = cross / ((t - 1) as f64);
                emp[i * n + j] = if i == j { s_unb.max(0.0) } else { s_unb };
                emp[j * n + i] = emp[i * n + j];
                let var_z: f64 = zs.iter().map(|&z| (z - s_mle).powi(2)).sum();
                beta_sum += (if i == j { 1.0 } else { 2.0 }) * var_z / ((t * t) as f64);
            }
        }
        let mu: f64 = (0..n).map(|i| emp[i * n + i]).sum::<f64>() / (n as f64);
        let mut delta_sum = 0.0_f64;
        for i in 0..n {
            delta_sum += (emp[i * n + i] - mu).powi(2);
            for j in (i + 1)..n {
                delta_sum += 2.0 * emp[i * n + j].powi(2);
            }
        }
        let delta = (delta_sum / (n as f64)).max(0.0);
        let beta = (beta_sum / (n as f64)).max(0.0).min(delta);
        let shrink = if n == 1 || beta == 0.0 || delta <= 0.0 {
            0.0
        } else {
            (beta / delta).clamp(0.0, 1.0)
        };
        let mut cov = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let target = if i == j { mu } else { 0.0 };
                cov[i * n + j] = (1.0 - shrink) * emp[i * n + j] + shrink * target;
            }
        }
        project_psd_in_place(&mut cov, n, (1e-10 * mu).max(1e-12), 0.0).unwrap();
        cov
    }

    /// Independent scalar pairwise reference for complete-case EWMA + PSD projection.
    fn ewma_pairwise_scalar_reference(
        obs_mat: &[f64],
        t: usize,
        n: usize,
        halflife: f64,
        diag_shrink: f64,
    ) -> Vec<f64> {
        let lambda = 2.0_f64.powf(-1.0 / halflife);
        let weights: Vec<f64> = (0..t).map(|s| lambda.powi((t - 1 - s) as i32)).collect();
        let w1: f64 = weights.iter().sum();
        let w2: f64 = weights.iter().map(|w| w * w).sum();
        let denom = w1 - w2 / w1;
        let mut cols: Vec<Vec<f64>> = vec![Vec::with_capacity(t); n];
        for row in obs_mat.chunks_exact(n) {
            for (c, &v) in cols.iter_mut().zip(row) {
                c.push(v);
            }
        }
        let mut means = vec![0.0_f64; n];
        let mut vars = vec![0.0_f64; n];
        let mut stds = vec![0.0_f64; n];
        for i in 0..n {
            let mean: f64 = weights
                .iter()
                .zip(&cols[i])
                .map(|(w, r)| w * r)
                .sum::<f64>()
                / w1;
            let ss: f64 = weights
                .iter()
                .zip(&cols[i])
                .map(|(w, r)| w * (r - mean).powi(2))
                .sum();
            means[i] = mean;
            vars[i] = (ss / denom).max(1e-12);
            stds[i] = vars[i].sqrt();
        }
        let mut cov = vec![0.0_f64; n * n];
        for i in 0..n {
            cov[i * n + i] = vars[i];
            for j in (i + 1)..n {
                let mut s_ii = 0.0_f64;
                let mut s_jj = 0.0_f64;
                let mut s_ij = 0.0_f64;
                for ((&w, &ri), &rj) in weights.iter().zip(&cols[i]).zip(&cols[j]) {
                    let di = ri - means[i];
                    let dj = rj - means[j];
                    s_ii += w * di * di;
                    s_jj += w * dj * dj;
                    s_ij += w * di * dj;
                }
                let corr = if s_ii > 1e-24 && s_jj > 1e-24 {
                    (s_ij / (s_ii * s_jj).sqrt()).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let val = (1.0 - diag_shrink) * corr * stds[i] * stds[j];
                cov[i * n + j] = val;
                cov[j * n + i] = val;
            }
        }
        project_psd_in_place(&mut cov, n, 1e-12, 1e-12).unwrap();
        cov
    }

    #[test]
    fn wave6b_complete_case_ledoit_wolf_fast_and_low_rank_match_pairwise_reference() {
        for (t, n, seed) in [(30, 80, 0x6B01), (40, 20, 0x6B02), (25, 70, 0x6B03)] {
            let rets = synthetic_complete_returns(t, n, seed);
            let fast = ledoit_wolf_pairwise_psd(&rets, t, n, 10).unwrap();
            let reference = lw_pairwise_scalar_reference(&rets, t, n);
            let max_diff = fast
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff <= 1e-12,
                "LW complete-case fast vs reference mismatch (t={t}, n={n}): max_diff={max_diff}"
            );
            for i in 0..n {
                for j in (i + 1)..n {
                    assert_eq!(fast[i * n + j], fast[j * n + i], "exact bitwise symmetry");
                }
            }
            if t * 2 < n {
                let lr = ledoit_wolf_low_rank_complete_case(&rets, t, n, 10)
                    .unwrap()
                    .expect("expected exact LowRankCovariance when t < n / 2");
                assert_eq!(lr.n_assets, n);
                assert_eq!(lr.n_factors, t);
                let expanded = lr.to_dense().unwrap();
                let lr_diff = expanded
                    .iter()
                    .zip(&fast)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    lr_diff <= 1e-14,
                    "LW LowRank::to_dense vs dense mismatch (t={t}, n={n}): lr_diff={lr_diff}"
                );
            }
        }
    }

    #[test]
    fn wave6b_complete_case_ewma_fast_and_low_rank_match_pairwise_reference() {
        for (t, n, diag_shrink, seed) in [
            (25, 70, 0.0, 0x6B10),
            (25, 70, 0.15, 0x6B11),
            (25, 70, 1.0, 0x6B12),
            (30, 15, 0.0, 0x6B13),
            (30, 15, 0.10, 0x6B14),
        ] {
            let mut rets = synthetic_complete_returns(t, n, seed);
            // Inject one constant zero-vol column to exercise zero-vol diagonal preservation.
            for s in 0..t {
                rets[s * n + (n - 1)] = 0.0;
            }
            let fast = ewma_covariance_pairwise_psd(&rets, t, n, 10, 15.0, diag_shrink).unwrap();
            let reference = ewma_pairwise_scalar_reference(&rets, t, n, 15.0, diag_shrink);
            let max_diff = fast
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff <= 1e-12,
                "EWMA fast vs reference mismatch (t={t}, n={n}, shrink={diag_shrink}): max_diff={max_diff}"
            );
            for i in 0..n {
                for j in (i + 1)..n {
                    assert_eq!(fast[i * n + j], fast[j * n + i], "exact bitwise symmetry");
                }
            }
            if t * 2 < n {
                let lr = ewma_low_rank_complete_case(&rets, t, n, 10, 15.0, diag_shrink)
                    .unwrap()
                    .expect("expected exact LowRankCovariance for complete-case EWMA");
                assert_eq!(lr.n_assets, n);
                assert!(lr.n_factors <= t);
                let expanded = lr.to_dense().unwrap();
                let lr_diff = expanded
                    .iter()
                    .zip(&fast)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    lr_diff <= 1e-14,
                    "EWMA LowRank::to_dense vs dense mismatch (t={t}, n={n}, shrink={diag_shrink}): lr_diff={lr_diff}"
                );
            }
        }
    }
}
