//! Risk-owned covariance and style-exposure inputs for neutral optimization.

use sha2::{Digest, Sha256};

use alfars_contracts::market::data_views::DailyReturnView;
use alfars_core::time::{Timestamp, TradingDate};

use super::{CovarianceMatrix, CovarianceView, RiskError, RiskModelId, RiskService};

const STYLE_INPUT_DOMAIN: &[u8] = b"alfars.opt-style-input\0";
const STYLE_VIEW_DOMAIN: &[u8] = b"alfars.opt-style-view\0";
const COVARIANCE_DOMAIN: &[u8] = b"alfars.opt-covariance\0";

fn push_str(hash: &mut Sha256, value: &str) {
    hash.update((value.len() as u64).to_be_bytes());
    hash.update(value.as_bytes());
}

fn finish(hash: Sha256) -> String {
    use std::fmt::Write as _;
    hash.finalize()
        .iter()
        .fold(String::with_capacity(64), |mut output, byte| {
            write!(&mut output, "{byte:02x}").expect("write to String");
            output
        })
}

pub(super) fn producer_code_hash() -> String {
    let mut hash = Sha256::new();
    hash.update(b"alfars.risk-producer\0");
    hash.update(env!("CARGO_PKG_VERSION").as_bytes());
    hash.update(alfars_core::provenance::git_hash().as_bytes());
    finish(hash)
}

impl CovarianceView {
    fn computed_owner_fingerprint(&self) -> String {
        let mut hash = Sha256::new();
        hash.update(COVARIANCE_DOMAIN);
        push_str(&mut hash, &self.input_fingerprint);
        hash.update(self.at.micros().to_be_bytes());
        hash.update((self.declaration.lookback_sessions as u64).to_be_bytes());
        hash.update((self.declaration.minimum_observations as u64).to_be_bytes());
        hash.update(self.shrinkage.to_bits().to_be_bytes());
        hash.update((self.asset_keys.len() as u64).to_be_bytes());
        for asset_key in &self.asset_keys {
            hash.update(asset_key.to_be_bytes());
        }
        for value in &self.covariance.data {
            hash.update(value.to_bits().to_be_bytes());
        }
        push_str(&mut hash, &self.producer_code_hash);
        finish(hash)
    }

    pub fn validate_owner(&self) -> Result<(), RiskError> {
        let n = self.asset_keys.len();
        let derived_model = self
            .version
            .get(..16)
            .and_then(|prefix| u64::from_str_radix(prefix, 16).ok())
            .map(RiskModelId::new);
        if n == 0
            || self.covariance.dim != n
            || self.covariance.data.len() != n.saturating_mul(n)
            || self.covariance.data.iter().any(|value| !value.is_finite())
            || self.declaration.minimum_observations < 2
            || self.declaration.lookback_sessions < self.declaration.minimum_observations
            || self.input_fingerprint.is_empty()
            || self.producer_code_hash.is_empty()
            || !self.shrinkage.is_finite()
            || !(0.0..=1.0).contains(&self.shrinkage)
            || self.version != self.computed_owner_fingerprint()
            || derived_model != Some(self.model)
        {
            return Err(RiskError::InvalidInput(
                "covariance owner is incomplete or its fingerprint changed".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LedoitWolfDeclaration {
    pub lookback_sessions: usize,
    pub minimum_observations: usize,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExposurePreprocessDeclaration {
    pub winsorize_quantile: Option<f64>,
    pub standardize: bool,
}

/// Crate-private construction prevents callers from injecting a style matrix
/// without the exact Expr owner fingerprints that produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct StyleExposureInput {
    at: TradingDate,
    asset_keys: Vec<u64>,
    names: Vec<String>,
    row_major_values: Vec<f64>,
    participation: Vec<bool>,
    source_fingerprints: Vec<String>,
    preprocessing: Vec<ExposurePreprocessDeclaration>,
    fingerprint: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StyleExposureView {
    at: TradingDate,
    asset_keys: Vec<u64>,
    names: Vec<String>,
    row_major_values: Vec<f64>,
    preprocessing: Vec<ExposurePreprocessDeclaration>,
    source_fingerprints: Vec<String>,
    input_fingerprint: String,
    fingerprint: String,
}

impl StyleExposureInput {
    pub fn from_owner_values(
        at: TradingDate,
        asset_keys: Vec<u64>,
        names: Vec<String>,
        row_major_values: Vec<f64>,
        participation: Vec<bool>,
        source_fingerprints: Vec<String>,
        preprocessing: Vec<ExposurePreprocessDeclaration>,
    ) -> Result<Self, RiskError> {
        let cells = asset_keys
            .len()
            .checked_mul(names.len())
            .ok_or_else(|| RiskError::InvalidInput("style matrix shape overflow".into()))?;
        if asset_keys.is_empty()
            || names.is_empty()
            || row_major_values.len() != cells
            || participation.len() != cells
            || source_fingerprints.len() != names.len()
            || preprocessing.len() != names.len()
        {
            return Err(RiskError::InvalidInput(
                "style owner axes/value/mask/provenance shapes differ".into(),
            ));
        }
        if !asset_keys.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(RiskError::InvalidInput(
                "style asset keys must be strictly increasing".into(),
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for name in &names {
            if name.trim().is_empty() || !seen.insert(name.as_str()) {
                return Err(RiskError::InvalidInput(
                    "style names must be nonempty and duplicate-free in declaration order".into(),
                ));
            }
        }
        if source_fingerprints
            .iter()
            .any(|value| value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()))
        {
            return Err(RiskError::InvalidInput(
                "style source fingerprints must be 64 hex characters".into(),
            ));
        }
        if participation.iter().any(|active| !*active) {
            return Err(RiskError::InvalidInput(
                "closed neutral style profile requires every exact-axis cell active".into(),
            ));
        }
        for (value, active) in row_major_values.iter().zip(&participation) {
            if *active && !value.is_finite() {
                return Err(RiskError::InvalidInput(
                    "active style cell is missing or nonfinite".into(),
                ));
            }
        }
        for declaration in &preprocessing {
            if declaration
                .winsorize_quantile
                .is_some_and(|quantile| !quantile.is_finite() || quantile <= 0.0 || quantile >= 0.5)
            {
                return Err(RiskError::InvalidInput(
                    "winsorize_quantile must lie in (0, 0.5)".into(),
                ));
            }
        }
        let mut hash = Sha256::new();
        hash.update(STYLE_INPUT_DOMAIN);
        hash.update(at.days().to_be_bytes());
        for asset in &asset_keys {
            hash.update(asset.to_be_bytes());
        }
        for name in &names {
            push_str(&mut hash, name);
        }
        for value in &row_major_values {
            hash.update(value.to_bits().to_be_bytes());
        }
        for active in &participation {
            hash.update([u8::from(*active)]);
        }
        for source in &source_fingerprints {
            push_str(&mut hash, source);
        }
        for declaration in &preprocessing {
            hash.update(
                declaration
                    .winsorize_quantile
                    .map(f64::to_bits)
                    .unwrap_or(u64::MAX)
                    .to_be_bytes(),
            );
            hash.update([u8::from(declaration.standardize)]);
        }
        Ok(Self {
            at,
            asset_keys,
            names,
            row_major_values,
            participation,
            source_fingerprints,
            preprocessing,
            fingerprint: finish(hash),
        })
    }
}

impl StyleExposureView {
    pub fn at(&self) -> TradingDate {
        self.at
    }

    pub fn asset_keys(&self) -> &[u64] {
        &self.asset_keys
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }

    pub fn values(&self) -> &[f64] {
        &self.row_major_values
    }

    pub fn preprocessing(&self) -> &[ExposurePreprocessDeclaration] {
        &self.preprocessing
    }

    pub fn source_fingerprints(&self) -> &[String] {
        &self.source_fingerprints
    }

    pub fn input_fingerprint(&self) -> &str {
        &self.input_fingerprint
    }

    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
}

/// Fast dense Ledoit-Wolf shrinkage covariance estimator on a raw `(n_obs, n_assets)`
/// row-major return matrix (decoupled from warehouse `DailyReturnSnapshot`, AF-023).
///
/// Exact match with `RiskService::ledoit_wolf_covariance` and `sklearn.covariance.LedoitWolf`:
/// shrinks the MLE sample covariance `S = X_c^T X_c / T` toward `mu * I` where
/// `mu = tr(S) / N`, using the O(T * N) identity `sum_{i,j,t} x_{t,i}^2 x_{t,j}^2 = sum_t (||x_t||_2^2)^2`.
pub fn ledoit_wolf_dense(
    returns_row_major: &[f64],
    n_obs: usize,
    n_assets: usize,
) -> Result<(Vec<f64>, f64), RiskError> {
    if n_assets == 0 || n_obs < 2 {
        return Err(RiskError::InvalidInput(
            "Ledoit-Wolf requires n_assets >= 1 and n_obs >= 2".into(),
        ));
    }
    let expected_len = n_obs
        .checked_mul(n_assets)
        .ok_or_else(|| RiskError::InvalidInput("Ledoit-Wolf matrix size overflow".into()))?;
    if returns_row_major.len() != expected_len {
        return Err(RiskError::InvalidInput(format!(
            "Ledoit-Wolf returns length {} != n_obs*n_assets ({expected_len})",
            returns_row_major.len()
        )));
    }
    if returns_row_major.iter().any(|v| !v.is_finite()) {
        return Err(RiskError::InvalidInput(
            "Ledoit-Wolf returns contain non-finite values".into(),
        ));
    }
    let t = n_obs as f64;
    let n = n_assets;
    let mut means = vec![0.0_f64; n];
    for row in returns_row_major.chunks_exact(n) {
        for (m, &v) in means.iter_mut().zip(row) {
            *m += v;
        }
    }
    for m in &mut means {
        *m /= t;
    }
    let mut centered = vec![0.0_f64; expected_len];
    let mut beta_raw = 0.0_f64;
    for (r_idx, row) in returns_row_major.chunks_exact(n).enumerate() {
        let dst = &mut centered[r_idx * n..(r_idx + 1) * n];
        let mut row_sq_sum = 0.0_f64;
        for i in 0..n {
            let c = row[i] - means[i];
            dst[i] = c;
            row_sq_sum += c * c;
        }
        beta_raw += row_sq_sum * row_sq_sum;
    }
    let mut empirical = vec![0.0_f64; n * n];
    for row in centered.chunks_exact(n) {
        for i in 0..n {
            let ri = row[i];
            let emp_row = &mut empirical[i * n..(i + 1) * n];
            for j in i..n {
                emp_row[j] += ri * row[j];
            }
        }
    }
    let mut e_sum = 0.0_f64;
    let mut delta_raw = 0.0_f64;
    for i in 0..n {
        let diag = empirical[i * n + i] / t;
        empirical[i * n + i] = diag;
        e_sum += diag;
        delta_raw += diag * diag;
        for j in (i + 1)..n {
            let cov = empirical[i * n + j] / t;
            empirical[i * n + j] = cov;
            empirical[j * n + i] = cov;
            delta_raw += 2.0 * cov * cov;
        }
    }
    let mu = e_sum / (n as f64);
    let delta = ((delta_raw - 2.0 * mu * e_sum + (n as f64) * mu * mu) / (n as f64)).max(0.0);
    let beta_candidate = ((beta_raw / t - delta_raw) / ((n * n_obs) as f64)).max(0.0);
    let beta = beta_candidate.min(delta);
    let shrinkage = if n == 1 || beta == 0.0 || delta <= 0.0 {
        0.0
    } else {
        (beta / delta).clamp(0.0, 1.0)
    };
    let mut covariance = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let target = if i == j { mu } else { 0.0 };
            covariance[i * n + j] = (1.0 - shrinkage) * empirical[i * n + j] + shrinkage * target;
        }
    }
    Ok((covariance, shrinkage))
}

/// Fast diagonal variance estimator (`1/T` MLE variance per asset) on a `(n_obs, n_assets)` matrix.
pub fn diagonal_variance_dense(
    returns_row_major: &[f64],
    n_obs: usize,
    n_assets: usize,
) -> Result<Vec<f64>, RiskError> {
    if n_assets == 0 || n_obs < 2 {
        return Err(RiskError::InvalidInput(
            "diagonal variance requires n_assets >= 1 and n_obs >= 2".into(),
        ));
    }
    let expected_len = n_obs
        .checked_mul(n_assets)
        .ok_or_else(|| RiskError::InvalidInput("diagonal variance matrix size overflow".into()))?;
    if returns_row_major.len() != expected_len {
        return Err(RiskError::InvalidInput(
            "diagonal variance matrix length mismatch".into(),
        ));
    }
    let t = n_obs as f64;
    let mut means = vec![0.0_f64; n_assets];
    for row in returns_row_major.chunks_exact(n_assets) {
        for (m, &v) in means.iter_mut().zip(row) {
            *m += v;
        }
    }
    for m in &mut means {
        *m /= t;
    }
    let mut vars = vec![0.0_f64; n_assets];
    for row in returns_row_major.chunks_exact(n_assets) {
        for i in 0..n_assets {
            let d = row[i] - means[i];
            vars[i] += d * d;
        }
    }
    for v in &mut vars {
        *v /= t;
    }
    Ok(vars)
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

impl RiskService {
    pub fn ledoit_wolf_covariance(
        &self,
        declaration: &LedoitWolfDeclaration,
        input: &dyn DailyReturnView,
        as_of: Timestamp,
    ) -> Result<CovarianceView, RiskError> {
        input
            .validate_owner()
            .map_err(|error| RiskError::InvalidInput(error.to_string()))?;
        if declaration.minimum_observations < 2
            || declaration.lookback_sessions < declaration.minimum_observations
            || declaration.lookback_sessions != input.lookback_sessions()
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
        for j in 0..n {
            let mut value = 0.0;
            for row in centered.chunks_exact(n) {
                value += row[j] * row[j];
            }
            e[j] = value / t as f64;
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
                covariance[i * n + j] =
                    (1.0 - shrinkage) * empirical[i * n + j] + shrinkage * target;
            }
        }
        if covariance.iter().any(|value| !value.is_finite()) {
            return Err(RiskError::ComputationFailed(
                "Ledoit-Wolf covariance is nonfinite".into(),
            ));
        }
        let producer_code_hash = producer_code_hash();
        let mut hash = Sha256::new();
        hash.update(COVARIANCE_DOMAIN);
        push_str(&mut hash, input.fingerprint());
        hash.update(as_of.micros().to_be_bytes());
        hash.update((declaration.lookback_sessions as u64).to_be_bytes());
        hash.update((declaration.minimum_observations as u64).to_be_bytes());
        hash.update(shrinkage.to_bits().to_be_bytes());
        hash.update((input.asset_keys().len() as u64).to_be_bytes());
        for asset_key in input.asset_keys() {
            hash.update(asset_key.to_be_bytes());
        }
        for value in &covariance {
            hash.update(value.to_bits().to_be_bytes());
        }
        push_str(&mut hash, &producer_code_hash);
        let version = finish(hash);
        let model =
            RiskModelId::new(u64::from_str_radix(&version[..16], 16).expect("SHA-256 hex prefix"));
        let matrix = ndarray::Array2::from_shape_vec((n, n), covariance)
            .map_err(|error| RiskError::ComputationFailed(error.to_string()))?;
        let owner = CovarianceView {
            model,
            at: as_of,
            covariance: CovarianceMatrix::new(matrix),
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

    pub fn style_exposures(
        &self,
        input: StyleExposureInput,
        at: Timestamp,
    ) -> Result<StyleExposureView, RiskError> {
        let requested_day = at
            .trading_date_in(alfars_core::time::MarketTz::AsiaShanghai)
            .map_err(|error| RiskError::InvalidInput(error.to_string()))?;
        if input.at != requested_day {
            return Err(RiskError::InvalidInput(
                "style input date differs from requested Risk timestamp".into(),
            ));
        }
        let n = input.asset_keys.len();
        let k = input.names.len();
        let mut output = input.row_major_values.clone();
        for dimension in 0..k {
            let active_indices: Vec<usize> = (0..n)
                .filter(|asset| input.participation[asset * k + dimension])
                .collect();
            if active_indices.is_empty() {
                return Err(RiskError::InvalidInput(format!(
                    "style {:?} has no active cells",
                    input.names[dimension]
                )));
            }
            let declaration = &input.preprocessing[dimension];
            if let Some(quantile) = declaration.winsorize_quantile {
                let mut ordered: Vec<f64> = active_indices
                    .iter()
                    .map(|asset| output[asset * k + dimension])
                    .collect();
                ordered.sort_by(f64::total_cmp);
                let last = ordered.len() - 1;
                let lower = (quantile * last as f64).floor() as usize;
                let upper = ((1.0 - quantile) * last as f64).ceil() as usize;
                let (low, high) = (ordered[lower], ordered[upper]);
                for asset in &active_indices {
                    output[*asset * k + dimension] =
                        output[*asset * k + dimension].clamp(low, high);
                }
            }
            if declaration.standardize {
                if active_indices.len() < 2 {
                    return Err(RiskError::InvalidInput(format!(
                        "style {:?} needs at least two cells to standardize",
                        input.names[dimension]
                    )));
                }
                let mean = active_indices
                    .iter()
                    .map(|asset| output[asset * k + dimension])
                    .sum::<f64>()
                    / active_indices.len() as f64;
                let variance = active_indices
                    .iter()
                    .map(|asset| {
                        let difference = output[asset * k + dimension] - mean;
                        difference * difference
                    })
                    .sum::<f64>()
                    / (active_indices.len() - 1) as f64;
                let standard_deviation = variance.sqrt();
                if !standard_deviation.is_finite() || standard_deviation <= 0.0 {
                    return Err(RiskError::InvalidInput(format!(
                        "style {:?} has nonpositive sample standard deviation",
                        input.names[dimension]
                    )));
                }
                for asset in &active_indices {
                    output[*asset * k + dimension] =
                        (output[*asset * k + dimension] - mean) / standard_deviation;
                }
            }
        }
        let mut hash = Sha256::new();
        hash.update(STYLE_VIEW_DOMAIN);
        push_str(&mut hash, &input.fingerprint);
        for value in &output {
            hash.update(value.to_bits().to_be_bytes());
        }
        Ok(StyleExposureView {
            at: input.at,
            asset_keys: input.asset_keys,
            names: input.names,
            row_major_values: output,
            preprocessing: input.preprocessing,
            source_fingerprints: input.source_fingerprints,
            input_fingerprint: input.fingerprint,
            fingerprint: finish(hash),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    use super::*;

    #[test]
    fn risk_ledoit_wolf_sklearn_real_data() {
        let input = alfars_data::testkit::tushare_daily_two_symbols_returns(
            "risk_ledoit_wolf_sklearn_real_data",
        );
        let declaration = LedoitWolfDeclaration {
            lookback_sessions: input.dates().len(),
            minimum_observations: 20,
        };
        let actual = RiskService::new()
            .ledoit_wolf_covariance(&declaration, &input, input.rebalance_at())
            .expect("Rust Ledoit-Wolf over real Tushare returns");
        let request = serde_json::json!({
            "rows": input.dates().len(),
            "cols": input.asset_keys().len(),
            "values": input.values(),
        });
        let script = r#"
import json, sys
import numpy as np
from sklearn.covariance import LedoitWolf
p = json.load(sys.stdin)
x = np.asarray(p["values"], dtype=np.float64).reshape((p["rows"], p["cols"]))
fit = LedoitWolf(assume_centered=False).fit(x)
json.dump({"covariance": fit.covariance_.reshape(-1).tolist(), "shrinkage": float(fit.shrinkage_)}, sys.stdout)
"#;
        let mut child =
            Command::new(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".venv/bin/python"))
                .args(["-c", script])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("pinned scikit-learn oracle environment");
        child
            .stdin
            .take()
            .expect("oracle stdin")
            .write_all(request.to_string().as_bytes())
            .expect("oracle request write");
        let output = child.wait_with_output().expect("sklearn oracle exit");
        assert!(
            output.status.success(),
            "sklearn oracle failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let expected: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("sklearn oracle JSON");
        let expected_covariance: Vec<f64> = expected["covariance"]
            .as_array()
            .expect("covariance array")
            .iter()
            .map(|value| value.as_f64().expect("finite covariance cell"))
            .collect();
        assert_eq!(expected_covariance.len(), actual.covariance.data.len());
        for (rust, python) in actual.covariance.data.iter().zip(&expected_covariance) {
            assert!((rust - python).abs() <= 1e-10, "{rust} != {python}");
        }
        let expected_shrinkage = expected["shrinkage"].as_f64().expect("shrinkage");
        assert!((actual.shrinkage - expected_shrinkage).abs() <= 1e-10);
        actual
            .validate_owner()
            .expect("complete covariance owner identity");
        let mut changed_declaration = actual.clone();
        changed_declaration.declaration.minimum_observations += 1;
        assert!(
            changed_declaration.validate_owner().is_err(),
            "a changed Ledoit-Wolf declaration must invalidate the owner"
        );
        let mut changed_axis = actual.clone();
        changed_axis.asset_keys.rotate_left(1);
        assert!(
            changed_axis.validate_owner().is_err(),
            "an ordered-axis substitution must invalidate the covariance owner"
        );
        let mut changed_model = actual.clone();
        changed_model.model = RiskModelId::new(actual.model.0.wrapping_add(1));
        assert!(
            changed_model.validate_owner().is_err(),
            "the model id must be derived from the complete covariance identity"
        );
    }

    #[test]
    fn risk_ledoit_wolf_degenerate_coefficient_exact() {
        let input = alfars_data::testkit::tushare_daily_two_symbols_returns(
            "risk_ledoit_wolf_degenerate_coefficient_exact",
        );
        let declaration = LedoitWolfDeclaration {
            lookback_sessions: input.dates().len(),
            minimum_observations: 20,
        };
        let first_asset_values: Vec<f64> = input
            .values()
            .chunks_exact(input.asset_keys().len())
            .map(|row| row[0])
            .collect();
        let one = alfars_data::legacy::research::DailyReturnSnapshot::from_owner_values(
            input.dates().to_vec(),
            vec![input.asset_keys()[0]],
            first_asset_values,
            input.rebalance_at(),
            input.available_count(),
            declaration.lookback_sessions,
            declaration.minimum_observations,
            input.fingerprint(),
        )
        .expect("one-asset real return owner");
        let covariance = RiskService::new()
            .ledoit_wolf_covariance(&declaration, &one, one.rebalance_at())
            .expect("defined N=1 covariance");
        assert_eq!(covariance.shrinkage, 0.0);
        assert_eq!(covariance.covariance.dim, 1);
        assert!(covariance.covariance.at(0, 0).is_finite());

        let zero = alfars_data::legacy::research::DailyReturnSnapshot::from_owner_values(
            input.dates().to_vec(),
            input.asset_keys().to_vec(),
            vec![0.0; input.dates().len() * input.asset_keys().len()],
            input.rebalance_at(),
            input.available_count(),
            declaration.lookback_sessions,
            declaration.minimum_observations,
            input.fingerprint(),
        )
        .expect("all-zero real-axis return owner");
        let zero_covariance = RiskService::new()
            .ledoit_wolf_covariance(&declaration, &zero, zero.rebalance_at())
            .expect("all-zero covariance has exact shrinkage branch");
        assert_eq!(zero_covariance.shrinkage, 0.0);
        assert!(
            zero_covariance
                .covariance
                .data
                .iter()
                .all(|value| value.to_bits() == 0.0f64.to_bits())
        );
    }

    #[test]
    fn risk_expr_style_exposure_owner_join_real_data() {
        let returns = alfars_data::testkit::tushare_daily_two_symbols_returns(
            "risk_expr_style_exposure_owner_join_real_data",
        );
        let n = returns.asset_keys().len();
        let values = returns.values()[returns.values().len() - n..].to_vec();
        let declaration = ExposurePreprocessDeclaration {
            winsorize_quantile: None,
            standardize: true,
        };
        let at =
            alfars_data::legacy::research::universe::shanghai_trading_date(returns.rebalance_at())
                .expect("Asia/Shanghai owner date");
        let owner = StyleExposureInput::from_owner_values(
            at,
            returns.asset_keys().to_vec(),
            vec!["expr_style".into()],
            values.clone(),
            vec![true; n],
            vec![returns.fingerprint().to_string()],
            vec![declaration.clone()],
        )
        .expect("owner-derived style input");
        let view = RiskService::new()
            .style_exposures(owner, returns.rebalance_at())
            .expect("owner-derived style view");
        assert_eq!(view.asset_keys(), returns.asset_keys());
        assert_eq!(view.source_fingerprints(), &[returns.fingerprint()]);
        assert_eq!(view.values().len(), n);
        assert!(view.values().iter().all(|value| value.is_finite()));

        let missing = StyleExposureInput::from_owner_values(
            at,
            returns.asset_keys().to_vec(),
            vec!["expr_style".into()],
            vec![f64::NAN; n],
            vec![true; n],
            vec![returns.fingerprint().to_string()],
            vec![declaration],
        );
        assert!(missing.is_err(), "active missing owner cells must reject");

        let shrunk = StyleExposureInput::from_owner_values(
            at,
            returns.asset_keys().to_vec(),
            vec!["expr_style".into()],
            values,
            vec![false; n],
            vec![returns.fingerprint().to_string()],
            vec![ExposurePreprocessDeclaration {
                winsorize_quantile: None,
                standardize: true,
            }],
        );
        assert!(
            shrunk.is_err(),
            "exact benchmark axis cannot be mask-shrunk"
        );
    }

    #[test]
    fn af115_staggered_listing_variance_no_collapse_and_min_obs_guard() {
        // 250 sessions x 3 assets:
        // - Asset 0: full 250 sessions alternating +0.02 / -0.02
        // - Asset 1: unlisted (NaN) for first 230 sessions, active for last 20 sessions alternating +0.02 / -0.02
        // - Asset 2: unlisted (NaN) for first 245 sessions, only 5 active sessions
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

        // min_obs = 10 rejects asset 2 (only 5 finite obs)
        assert!(diagonal_variance_masked(&returns, t_rows, n_assets, 10).is_err());
        assert!(ledoit_wolf_pairwise_psd(&returns, t_rows, n_assets, 10).is_err());

        // With 2 assets (both >= 20 obs), variance matches exact ddof=1 without NaN-to-zero collapse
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
        // Construct a classic 3-asset staggered-overlap pattern whose raw pairwise
        // correlation matrix has a negative eigenvalue:
        // (0,1) corr = +1.0 on rows 0..10, (1,2) corr = +1.0 on rows 10..20,
        // (0,2) corr = -1.0 on rows 20..30 -> pairwise corr matrix [[1,1,-1],[1,1,1],[-1,1,1]]
        // has eigenvalue -1.0!
        let t_rows = 30;
        let n = 3;
        let mut returns = vec![f64::NAN; t_rows * n];
        for k in 0..10 {
            let x = (k as f64 - 4.5) * 0.01;
            // Overlap (0, 1): perfectly positively correlated
            returns[k * n] = x;
            returns[k * n + 1] = x;
            // Overlap (1, 2): perfectly positively correlated
            returns[(10 + k) * n + 1] = x;
            returns[(10 + k) * n + 2] = x;
            // Overlap (0, 2): perfectly negatively correlated
            returns[(20 + k) * n] = x;
            returns[(20 + k) * n + 2] = -x;
        }

        let cov = ledoit_wolf_pairwise_psd(&returns, t_rows, n, 10).unwrap();
        assert_eq!(cov.len(), n * n);
        // Exact symmetry
        for i in 0..n {
            for j in 0..n {
                assert_eq!(cov[i * n + j], cov[j * n + i], "symmetry at ({i},{j})");
            }
        }
        // Strictly positive definite: all eigenvalues > 0 and v^T Sigma v > 0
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
        // Complete rows:
        //   r0 = [1.0, 2.0, -1.0]
        //   r1 = [3.0, 5.0,  1.0]
        //   r2 = [2.0, 4.0,  0.0]
        //   r3 = [6.0, 9.0,  4.0]
        // Plus two incomplete rows with NaNs that must be dropped.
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
        // Means on complete rows: [3.0, 5.0, 1.0]
        // Centered:
        //   [-2, -3, -2]
        //   [ 0,  0,  0]
        //   [-1, -1, -1]
        //   [ 3,  4,  3]
        // Sum of outer products:
        //   (0,0): 4+0+1+9 = 14     -> /3 = 14/3
        //   (0,1): 6+0+1+12 = 19    -> /3 = 19/3
        //   (0,2): 4+0+1+9 = 14     -> /3 = 14/3
        //   (1,1): 9+0+1+16 = 26    -> /3 = 26/3
        //   (1,2): 6+0+1+12 = 19    -> /3 = 19/3
        //   (2,2): 4+0+1+9 = 14     -> /3 = 14/3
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
        // Requiring 5 complete rows fails cleanly when only 4 exist
        assert!(sample_covariance_complete_case(&returns, 6, 3, 5).is_err());
    }

    #[test]
    fn af115_dense_equivalence_masked_vs_dense_estimators() {
        let t_rows = 120;
        let n = 5;
        let mut state = 0xAF115u64;
        let mut next_f = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 0.04
        };
        let mut returns = vec![0.0_f64; t_rows * n];
        for t in 0..t_rows {
            let market = next_f();
            for j in 0..n {
                returns[t * n + j] = (0.4 + 0.1 * j as f64) * market + next_f();
            }
        }

        // diagonal_variance_masked (ddof=1) == diagonal_variance_dense (ddof=0) * T / (T - 1)
        let d_dense = diagonal_variance_dense(&returns, t_rows, n).unwrap();
        let d_masked = diagonal_variance_masked(&returns, t_rows, n, 20).unwrap();
        let scale = (t_rows as f64) / ((t_rows - 1) as f64);
        for j in 0..n {
            assert!(
                (d_masked[j] - d_dense[j] * scale).abs() <= 1e-14,
                "diag dense vs masked mismatch at {j}"
            );
        }

        // ledoit_wolf_pairwise_psd closely matches ledoit_wolf_dense when dense
        // (differences are purely O(1/T) from ddof=1 vs ddof=0 empirical scaling).
        let (lw_dense, _) = ledoit_wolf_dense(&returns, t_rows, n).unwrap();
        let lw_pair = ledoit_wolf_pairwise_psd(&returns, t_rows, n, 20).unwrap();
        let max_rel = lw_dense
            .iter()
            .zip(&lw_pair)
            .map(|(a, b)| (a * scale - b).abs())
            .fold(0.0_f64, f64::max);
        let max_entry = lw_dense.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(
            max_rel <= 0.02 * max_entry,
            "dense Ledoit-Wolf pairwise vs dense diverged: max_rel={max_rel}, max_entry={max_entry}"
        );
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

        // Exact manual unbiased EWMA covariance (pandas ewm(halflife=15, adjust=True).cov(bias=False))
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

        // N = 1 single-asset exact match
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
        // Asset 0: China Treasury ETF (~2% annual vol -> daily var ~ 1.59e-6)
        // Asset 1: Equity ETF (~20% annual vol -> daily var ~ 1.59e-4, 100x variance ratio)
        let t_rows = 120;
        let n = 2;
        let halflife = 20.0;
        let bond_vol = 0.02 / 252.0_f64.sqrt();
        let eq_vol = 0.20 / 252.0_f64.sqrt();

        let mut state = 0xB0AD_E001_u64;
        let mut next_unit = || -> f64 {
            // Sum of 6 uniforms centered to approximate unit-variance signal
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

        // Sanity check ~100x variance ratio (~1.59e-6 vs ~1.59e-4)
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

        // Diagonal variances 100% preserved under diag_shrink = 0.10 (NOT distorted by PSD floor or equity variance!)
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
        // Off-diagonal scaled by exact (1.0 - 0.10) = 0.90
        assert!(
            (cov_shrunk[1] - 0.90 * cov_raw[1]).abs() < 1e-12,
            "off-diagonal must scale by 0.90: raw={}, shrunk={}",
            cov_raw[1],
            cov_shrunk[1]
        );
        assert_eq!(cov_shrunk[1], cov_shrunk[2], "exact symmetry");

        // Pure diagonal target (diag_shrink = 1.0)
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

        // Asset 0: full 80 sessions; Asset 1: unlisted (NaN) for first 55 sessions, active on last 25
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

        // Mature asset variance is 100% invariant to newly listed asset's pre-listing NaNs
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

        // Classic 3-asset non-PSD staggered overlap (+1, +1, -1) -> PSD floor enforces strict PSD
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
        // Valid baseline succeeds
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, 5.0, 0.1).is_ok());

        // Invalid halflife
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, 0.0, 0.1).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, -5.0, 0.1).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, f64::NAN, 0.1).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, f64::INFINITY, 0.1).is_err());

        // Invalid diag_shrink
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, 5.0, -0.01).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, 5.0, 1.01).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 2, 5.0, f64::NAN).is_err());

        // Invalid shape / min_obs / insufficient observations
        assert!(ewma_covariance_pairwise_psd(&[], 4, 0, 2, 5.0, 0.1).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 1, 5.0, 0.1).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid, 4, 2, 5, 5.0, 0.1).is_err());
        assert!(ewma_covariance_pairwise_psd(&valid[..6], 4, 2, 2, 5.0, 0.1).is_err());

        let sparse = vec![0.01, f64::NAN, 0.02, f64::NAN, -0.01, f64::NAN, 0.03, 0.01];
        assert!(ewma_covariance_pairwise_psd(&sparse, 4, 2, 2, 5.0, 0.1).is_err());
    }
}
