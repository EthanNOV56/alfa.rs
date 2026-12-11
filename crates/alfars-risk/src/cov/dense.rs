//! Dense stateless covariance estimators (sealed Ledoit-Wolf view & NaN-safe slice kernels).

use alfars_contracts::market::data_views::DailyReturnView;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::time::Timestamp;

use super::{
    COVARIANCE_DOMAIN, CovarianceMatrix, CovarianceView, LedoitWolfDeclaration, digest_to_hex,
    finish_digest, hash_bytes, hash_str, model_id_from_digest, producer_code_hash,
};
use crate::error::RiskError;

/// Dense Ledoit-Wolf shrinkage covariance over a sealed L0b `DailyReturnView`.
pub fn ledoit_wolf_from_view(
    declaration: &LedoitWolfDeclaration,
    input: &dyn DailyReturnView,
    as_of: Timestamp,
) -> Result<CovarianceView, RiskError> {
    input
        .validate_owner()
        .map_err(|error| RiskError::InvalidInput(error.to_string()))?;
    declaration.validate()?;
    if declaration.lookback_sessions != input.lookback_sessions()
        || declaration.minimum_observations != input.minimum_observations()
    {
        return Err(RiskError::InvalidInput(
            "lookback_sessions >= minimum_observations >= 2 required".into(),
        ));
    }
    if input.rebalance_at() != as_of {
        return Err(RiskError::InvalidInput(
            "covariance timestamp differs from Data return owner".into(),
        ));
    }
    let n = input.asset_keys().len();
    let t = input.dates().len();
    if n == 0
        || t < declaration.minimum_observations
        || t > declaration.lookback_sessions
        || input.values().len() != n.saturating_mul(t)
        || input.values().iter().any(|value| !value.is_finite())
    {
        return Err(RiskError::InvalidInput(
            "return owner does not satisfy the closed Ledoit-Wolf matrix".into(),
        ));
    }
    let mut means = vec![0.0; n];
    for row in input.values().chunks_exact(n) {
        for (mean, value) in means.iter_mut().zip(row) {
            *mean += *value;
        }
    }
    for mean in &mut means {
        *mean /= t as f64;
    }
    let mut centered = Vec::with_capacity(t * n);
    for row in input.values().chunks_exact(n) {
        for (value, mean) in row.iter().zip(&means) {
            centered.push(*value - *mean);
        }
    }
    let mut empirical = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut cross = 0.0;
            for row in centered.chunks_exact(n) {
                cross += row[i] * row[j];
            }
            empirical[i * n + j] = cross / t as f64;
        }
    }
    let mut e = vec![0.0; n];
    for (j, diag_slot) in e.iter_mut().enumerate() {
        let mut value = 0.0;
        for row in centered.chunks_exact(n) {
            value += row[j] * row[j];
        }
        *diag_slot = value / t as f64;
    }
    let e_sum = e.iter().sum::<f64>();
    let mu = e_sum / n as f64;
    let mut beta_raw = 0.0;
    for i in 0..n {
        for j in 0..n {
            for row in centered.chunks_exact(n) {
                beta_raw += row[i] * row[i] * row[j] * row[j];
            }
        }
    }
    let mut delta_raw = 0.0;
    for value in &empirical {
        delta_raw += value * value;
    }
    let delta = (delta_raw - 2.0 * mu * e_sum + n as f64 * mu * mu) / n as f64;
    let beta_candidate = (beta_raw / t as f64 - delta_raw) / (n * t) as f64;
    let beta = beta_candidate.min(delta);
    let shrinkage = if n == 1 || beta == 0.0 {
        0.0
    } else {
        if !delta.is_finite() || delta <= 0.0 {
            return Err(RiskError::ComputationFailed(
                "Ledoit-Wolf delta is not positive finite".into(),
            ));
        }
        let value = beta / delta;
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(RiskError::ComputationFailed(format!(
                "Ledoit-Wolf shrinkage {value} is outside [0,1]"
            )));
        }
        value
    };
    let mut covariance = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let target = if i == j { mu } else { 0.0 };
            covariance[i * n + j] = (1.0 - shrinkage) * empirical[i * n + j] + shrinkage * target;
        }
    }
    if covariance.iter().any(|value| !value.is_finite()) {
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

    let mut counts = vec![0usize; n_assets];
    let mut sums = vec![0.0_f64; n_assets];
    for row in returns.chunks_exact(n_assets) {
        for ((cnt, sum), &v) in counts.iter_mut().zip(sums.iter_mut()).zip(row) {
            if v.is_finite() {
                *cnt += 1;
                *sum += v;
            }
        }
    }
    let mut means = Vec::with_capacity(n_assets);
    for (j, (&count, &sum)) in counts.iter().zip(sums.iter()).enumerate() {
        if count < eff_min {
            return Err(RiskError::InvalidInput(format!(
                "diagonal_variance_masked asset {j} has only {count} finite observations (< {eff_min})"
            )));
        }
        means.push(sum / (count as f64));
    }
    let mut ss = vec![0.0_f64; n_assets];
    for row in returns.chunks_exact(n_assets) {
        for ((acc, &mean), &v) in ss.iter_mut().zip(means.iter()).zip(row) {
            if v.is_finite() {
                let d = v - mean;
                *acc += d * d;
            }
        }
    }
    let mut vars = Vec::with_capacity(n_assets);
    for (j, (&s, &count)) in ss.iter().zip(counts.iter()).enumerate() {
        let var = (s / ((count - 1) as f64)).max(0.0);
        if !var.is_finite() {
            return Err(RiskError::ComputationFailed(format!(
                "diagonal_variance_masked asset {j} produced non-finite variance"
            )));
        }
        vars.push(var);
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

    // Enforce strict symmetric positive-definiteness via eigendecomposition floor.
    let eig_floor = (1e-10 * mu).max(1e-12);
    if n == 1 {
        if let Some(c0) = covariance.first_mut() {
            *c0 = c0.max(eig_floor);
        }
    } else {
        let mat = nalgebra::DMatrix::from_row_slice(n, n, &covariance);
        let eig = mat.symmetric_eigen();
        let min_eig = eig
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        if min_eig < eig_floor {
            let clamped: Vec<f64> = eig
                .eigenvalues
                .iter()
                .map(|&lam| lam.max(eig_floor))
                .collect();
            let vecs = &eig.eigenvectors;
            for i in 0..n {
                for j in i..n {
                    let mut sum = 0.0_f64;
                    for (k, &lam) in clamped.iter().enumerate() {
                        sum += vecs[(i, k)] * lam * vecs[(j, k)];
                    }
                    if let Some(slot) = covariance.get_mut(i * n + j) {
                        *slot = sum;
                    }
                    if let Some(slot) = covariance.get_mut(j * n + i) {
                        *slot = sum;
                    }
                }
            }
        }
    }

    if covariance.iter().any(|v| !v.is_finite()) {
        return Err(RiskError::ComputationFailed(
            "ledoit_wolf_pairwise_psd produced non-finite covariance".into(),
        ));
    }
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

    let mut means = vec![0.0_f64; n];
    for row in &valid_rows {
        for (mean, &v) in means.iter_mut().zip(*row) {
            *mean += v;
        }
    }
    let m_f64 = m as f64;
    for mean in &mut means {
        *mean /= m_f64;
    }

    let mut cov = vec![0.0_f64; n * n];
    let mut centered_row = vec![0.0_f64; n];
    for row in &valid_rows {
        for ((dst, &v), &mean) in centered_row.iter_mut().zip(*row).zip(&means) {
            *dst = v - mean;
        }
        for (i, (&ri, cov_row)) in centered_row.iter().zip(cov.chunks_exact_mut(n)).enumerate() {
            if let (Some(c_tail), Some(dst_tail)) = (centered_row.get(i..), cov_row.get_mut(i..)) {
                for (dst, &rj) in dst_tail.iter_mut().zip(c_tail) {
                    *dst += ri * rj;
                }
            }
        }
    }

    let denom = (m - 1) as f64;
    for i in 0..n {
        if let Some(diag) = cov.get_mut(i * n + i) {
            *diag = (*diag / denom).max(0.0);
        }
        for j in (i + 1)..n {
            let val = cov.get(i * n + j).copied().unwrap_or(0.0) / denom;
            if let Some(slot) = cov.get_mut(i * n + j) {
                *slot = val;
            }
            if let Some(slot) = cov.get_mut(j * n + i) {
                *slot = val;
            }
        }
    }

    if cov.iter().any(|v| !v.is_finite()) {
        return Err(RiskError::ComputationFailed(
            "sample_covariance_complete_case produced non-finite covariance".into(),
        ));
    }
    Ok(cov)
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

    if n == 1 {
        if let Some(c0) = covariance.first_mut() {
            *c0 = c0.max(1e-12);
        }
    } else {
        let mat = nalgebra::DMatrix::from_row_slice(n, n, &covariance);
        let eig = mat.symmetric_eigen();
        let mut min_eig = f64::INFINITY;
        let mut max_eig = f64::NEG_INFINITY;
        for &lam in eig.eigenvalues.iter() {
            if !lam.is_finite() {
                return Err(RiskError::ComputationFailed(
                    "ewma_covariance_pairwise_psd eigendecomposition produced non-finite eigenvalue"
                        .into(),
                ));
            }
            min_eig = min_eig.min(lam);
            max_eig = max_eig.max(lam);
        }
        let eig_floor = (max_eig * 1e-12).max(1e-12);
        if min_eig < eig_floor {
            let clamped: Vec<f64> = eig
                .eigenvalues
                .iter()
                .map(|&lam| lam.max(eig_floor))
                .collect();
            let vecs = &eig.eigenvectors;
            for i in 0..n {
                for j in i..n {
                    let mut sum = 0.0_f64;
                    for (k, &lam) in clamped.iter().enumerate() {
                        let vik = vecs.get((i, k)).copied().unwrap_or(0.0);
                        let vjk = vecs.get((j, k)).copied().unwrap_or(0.0);
                        sum += vik * lam * vjk;
                    }
                    if let Some(slot) = covariance.get_mut(i * n + j) {
                        *slot = sum;
                    }
                    if let Some(slot) = covariance.get_mut(j * n + i) {
                        *slot = sum;
                    }
                }
            }
        }
    }

    if covariance.iter().any(|v| !v.is_finite()) {
        return Err(RiskError::ComputationFailed(
            "ewma_covariance_pairwise_psd produced non-finite covariance".into(),
        ));
    }
    Ok(covariance)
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
        let mat = nalgebra::DMatrix::from_row_slice(n, n, &cov);
        let eig = mat.symmetric_eigen();
        for &lam in eig.eigenvalues.iter() {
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
        assert!(sample_covariance_complete_case(&returns, 6, 3, 5).is_err());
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
        let eig2 = nalgebra::DMatrix::from_row_slice(2, 2, &staggered).symmetric_eigen();
        for &lam in eig2.eigenvalues.iter() {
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
        let eig3 = nalgebra::DMatrix::from_row_slice(n3, n3, &cov3).symmetric_eigen();
        for &lam in eig3.eigenvalues.iter() {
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
}
