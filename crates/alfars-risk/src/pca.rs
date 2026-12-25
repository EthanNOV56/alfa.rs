//! Principal Component Analysis and strictly causal rolling PCA residual projection (`pca`).
//!
//! Pure-compute kernels operating on flat row-major slices via `so-multivar` (`Pca`) and
//! `so-linalg` (`SvdSolver`). Depends strictly on `crate::error::RiskError`, `so-linalg`,
//! and `so-multivar`.

use so_linalg::{Mat, Par, SvdSolver, exact_pow2_scale};
use so_multivar::Pca;

use crate::error::RiskError;

const COL0_ANCHOR_TOL: f64 = 1e-12;
const EQUIL_LO: f64 = 1e-100;
const EQUIL_HI: f64 = 1e100;

#[inline]
fn canonicalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Overflow-safe two-pass compensated arithmetic mean of a non-empty finite iterator,
/// preserving full 53-bit precision on large-offset columns (e.g. `1e14 + O(1)`).
fn safe_column_mean(values: impl Iterator<Item = f64> + Clone, count: usize) -> f64 {
    let n = count as f64;
    let sum: f64 = values.clone().sum();
    let m0 = if sum.is_finite() {
        sum / n
    } else {
        values.clone().map(|v| v / n).sum()
    };
    let corr_sum: f64 = values.clone().map(|v| v - m0).sum();
    let corr = if corr_sum.is_finite() {
        corr_sum / n
    } else {
        values.map(|v| (v - m0) / n).sum()
    };
    canonicalize_zero(m0 + corr)
}

/// Apply deterministic sign anchoring to a single loading vector in place:
/// - If `anchor_col0_positive` and `|v[0]| > 1e-12`, flip iff `v[0] < 0.0`.
/// - Otherwise, find `p* = argmax_p |v[p]|` (smallest index tie-break) and flip iff `v[p*] < 0.0`.
/// - Canonicalizes `-0.0` to `+0.0`.
fn anchor_sign_in_place(v: &mut [f64], anchor_col0_positive: bool) {
    if v.is_empty() {
        return;
    }
    let flip = if anchor_col0_positive && v[0].abs() > COL0_ANCHOR_TOL {
        v[0] < 0.0
    } else {
        let mut best_idx = 0_usize;
        let mut best_abs = v[0].abs();
        for (idx, &val) in v.iter().enumerate().skip(1) {
            let a = val.abs();
            if a > best_abs {
                best_abs = a;
                best_idx = idx;
            }
        }
        v[best_idx] < 0.0
    };
    if flip {
        for val in v.iter_mut() {
            *val = -*val;
        }
    }
    for val in v.iter_mut() {
        *val = canonicalize_zero(*val);
    }
}

// UPSTREAM-CANDIDATE(StatOxide): Tracked in StatOxide#17 (`so-multivar::PcaConfig`:
// `center: bool`, `l1_normalize`, `anchor_col0_positive`, constant-column zeroing, and
// rank-deficient zero-padding).
/// Configuration for top-$k$ Principal Component Analysis ([`fit_pca_top_k`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcaConfig {
    /// Number of principal components to retain (`1 <= n_components <= n_features`).
    pub n_components: usize,
    /// Subtract column sample means prior to SVD when `true`; use uncentered SVD when `false`.
    pub center: bool,
    /// Normalize each active loading vector to unit $L_1$ norm ($\sum_p |w_{j,p}| = 1$) when `true`;
    /// preserve unit $L_2$ norm ($\|w_j\|_2 = 1$) when `false`.
    pub l1_normalize: bool,
    /// Orient each active component so entry `0` is positive whenever `|v[0]| > 1e-12`, falling
    /// back to max-abs positive orientation (smallest index tie-break) otherwise.
    pub anchor_col0_positive: bool,
}

/// Fitted top-$k$ Principal Component Analysis result.
#[derive(Debug, Clone, PartialEq)]
pub struct PcaFit {
    /// Number of input features $P$.
    pub n_features: usize,
    /// Number of requested components $k$.
    pub n_components: usize,
    /// Feature sample means $\hat{\mu} \in \mathbb{R}^P$ (all `0.0` when `center == false`).
    pub mean: Vec<f64>,
    /// Row-major `(n_components, n_features)` loading matrix $W$; rows `j >= r_eff` are identically `0.0`.
    pub components: Vec<f64>,
    /// Retained singular values $\sigma_0 \ge \dots \ge \sigma_{k-1} \ge 0$; `0.0` for `j >= r_eff`.
    pub singular_values: Vec<f64>,
    /// Fraction of total centered/uncentered energy $\sigma_j^2 / \sum_{i=0}^{d-1} \sigma_i^2$;
    /// `0.0` for `j >= r_eff`.
    pub explained_variance_ratio: Vec<f64>,
}

impl PcaFit {
    /// Project new observations `x` (row-major `(n_rows, n_features)`) onto the fitted
    /// principal axes: `scores[r, j] = sum_p (x[r, p] - mean[p]) * components[j, p]`.
    ///
    /// Fails closed on dimension mismatch or non-finite entries in `x`.
    pub fn transform(&self, x: &[f64], n_rows: usize) -> Result<Vec<f64>, RiskError> {
        if self.n_features == 0 || self.n_components == 0 {
            return Err(RiskError::InvalidInput(
                "PcaFit::transform requires non-zero n_features and n_components".into(),
            ));
        }
        if self.mean.len() != self.n_features {
            return Err(RiskError::InvalidInput(format!(
                "PcaFit::transform mean length {} != n_features {}",
                self.mean.len(),
                self.n_features
            )));
        }
        let expected_comp = self
            .n_components
            .checked_mul(self.n_features)
            .ok_or_else(|| {
                RiskError::InvalidInput("PcaFit::transform component size overflow".into())
            })?;
        if self.components.len() != expected_comp {
            return Err(RiskError::InvalidInput(format!(
                "PcaFit::transform components length {} != n_components*n_features ({expected_comp})",
                self.components.len()
            )));
        }
        let expected_x = n_rows.checked_mul(self.n_features).ok_or_else(|| {
            RiskError::InvalidInput(format!(
                "PcaFit::transform input size overflow: n_rows={n_rows}, n_features={}",
                self.n_features
            ))
        })?;
        if x.len() != expected_x {
            return Err(RiskError::InvalidInput(format!(
                "PcaFit::transform input length {} != n_rows*n_features ({expected_x})",
                x.len()
            )));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(RiskError::InvalidInput(
                "PcaFit::transform input contains non-finite entries".into(),
            ));
        }
        if n_rows == 0 {
            return Ok(Vec::new());
        }
        let out_len = n_rows.checked_mul(self.n_components).ok_or_else(|| {
            RiskError::InvalidInput("PcaFit::transform output size overflow".into())
        })?;
        let mut out = vec![0.0_f64; out_len];
        let p = self.n_features;
        let k = self.n_components;
        for r in 0..n_rows {
            let x_row = &x[r * p..(r + 1) * p];
            let out_row = &mut out[r * k..(r + 1) * k];
            for j in 0..k {
                let comp = &self.components[j * p..(j + 1) * p];
                let mut acc = 0.0_f64;
                for col in 0..p {
                    acc += (x_row[col] - self.mean[col]) * comp[col];
                }
                if !acc.is_finite() {
                    return Err(RiskError::ComputationFailed(
                        "PcaFit::transform produced non-finite score".into(),
                    ));
                }
                out_row[j] = canonicalize_zero(acc);
            }
        }
        Ok(out)
    }
}

/// Fit top-$k$ PCA on row-major matrix `x` of shape `(n_obs, n_features)`.
///
/// - **Fail-closed**: rejects `n_obs < 2`, `n_features == 0`, `cfg.n_components` outside
///   `1..=n_features`, length mismatch, or any non-finite (`NaN`/`±Inf`) entry.
/// - **Constant-column zeroing**: columns with `max_t |X_{t,p} - X_{0,p}| == 0.0` (when
///   `cfg.center == true`) or all-zero entries (when `cfg.center == false`) are zeroed
///   identically so rounding dust cannot create spurious singular vectors.
/// - **Delegation**: centered fits delegate to `so_multivar::Pca::fit`; uncentered fits
///   delegate to `so_linalg::SvdSolver::factor_thin_with_par(..., Par::Seq)`.
/// - **Rank cutoff & zero-padding**: effective rank `r_eff = #{j < d : sigma_j > max(T, P) * EPS * sigma_0}`.
///   Rows `j >= r_eff` (including `min(T, P)..k` when `T < k <= P`) are set identically to `0.0`.
pub fn fit_pca_top_k(
    x: &[f64],
    n_obs: usize,
    n_features: usize,
    cfg: &PcaConfig,
) -> Result<PcaFit, RiskError> {
    if n_obs < 2 {
        return Err(RiskError::InvalidInput(format!(
            "fit_pca_top_k requires n_obs >= 2, got {n_obs}"
        )));
    }
    if n_features == 0 {
        return Err(RiskError::InvalidInput(
            "fit_pca_top_k requires n_features >= 1".into(),
        ));
    }
    if cfg.n_components == 0 || cfg.n_components > n_features {
        return Err(RiskError::InvalidInput(format!(
            "fit_pca_top_k requires 1 <= n_components <= {n_features}, got {}",
            cfg.n_components
        )));
    }
    let expected = n_obs.checked_mul(n_features).ok_or_else(|| {
        RiskError::InvalidInput(format!(
            "fit_pca_top_k dimension overflow: n_obs={n_obs}, n_features={n_features}"
        ))
    })?;
    if x.len() != expected {
        return Err(RiskError::InvalidInput(format!(
            "fit_pca_top_k input length {} != n_obs*n_features ({expected})",
            x.len()
        )));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(RiskError::InvalidInput(
            "fit_pca_top_k input contains non-finite entries".into(),
        ));
    }

    let k = cfg.n_components;
    let mut mean = vec![0.0_f64; n_features];
    let mut zero_col = vec![false; n_features];

    if cfg.center {
        for p in 0..n_features {
            let first = x[p];
            let is_const = (1..n_obs).all(|t| (x[t * n_features + p] - first).abs() == 0.0);
            if is_const {
                mean[p] = canonicalize_zero(first);
                zero_col[p] = true;
            } else {
                mean[p] = safe_column_mean((0..n_obs).map(|t| x[t * n_features + p]), n_obs);
            }
        }
    } else {
        for p in 0..n_features {
            zero_col[p] = (0..n_obs).all(|t| x[t * n_features + p] == 0.0);
        }
    }

    let mut components = vec![0.0_f64; k * n_features];
    let mut singular_values = vec![0.0_f64; k];
    let mut explained_variance_ratio = vec![0.0_f64; k];

    if zero_col.iter().all(|&z| z) {
        return Ok(PcaFit {
            n_features,
            n_components: k,
            mean,
            components,
            singular_values,
            explained_variance_ratio,
        });
    }

    // Measure max centered/uncentered magnitude to decide whether power-of-two equilibration
    // is needed for extreme scales (< 1e-100 or > 1e100).
    let mut max_abs = 0.0_f64;
    for t in 0..n_obs {
        for p in 0..n_features {
            if zero_col[p] {
                continue;
            }
            let centered = if cfg.center {
                x[t * n_features + p] - mean[p]
            } else {
                x[t * n_features + p]
            };
            if !centered.is_finite() {
                return Err(RiskError::ComputationFailed(
                    "fit_pca_top_k centering produced non-finite value".into(),
                ));
            }
            max_abs = max_abs.max(centered.abs());
        }
    }
    if max_abs == 0.0 {
        return Ok(PcaFit {
            n_features,
            n_components: k,
            mean,
            components,
            singular_values,
            explained_variance_ratio,
        });
    }

    let scale = if !(EQUIL_LO..=EQUIL_HI).contains(&max_abs) {
        exact_pow2_scale(max_abs)
    } else {
        1.0
    };

    let d = n_obs.min(n_features);
    let k_fit = k.min(d);

    let (raw_sv, raw_evr, raw_v) = if cfg.center {
        // Delegate centered PCA directly to `so_multivar::Pca::fit` on exact-zeroed constant cols.
        let x_clean = Mat::from_fn(n_obs, n_features, |t, p| {
            if zero_col[p] {
                0.0
            } else if scale == 1.0 {
                x[t * n_features + p]
            } else {
                (x[t * n_features + p] - mean[p]) / scale
            }
        });
        let pca = Pca::fit(x_clean.as_ref(), k_fit, false).map_err(|err| {
            RiskError::ComputationFailed(format!("fit_pca_top_k Pca::fit failed: {err}"))
        })?;
        // For unscaled non-constant columns, sync `mean` directly with `Pca::fit`.
        if scale == 1.0 {
            for p in 0..n_features {
                if !zero_col[p] {
                    mean[p] = canonicalize_zero(pca.mean[p]);
                }
            }
        }
        let sv: Vec<f64> = pca.singular_values.iter().map(|&s| s * scale).collect();
        (sv, pca.explained_variance_ratio, pca.components)
    } else {
        // Uncentered thin SVD via `so_linalg::SvdSolver::factor_thin_with_par`.
        let x_mat = Mat::from_fn(n_obs, n_features, |t, p| {
            if zero_col[p] {
                0.0
            } else {
                x[t * n_features + p] / scale
            }
        });
        let svd = SvdSolver::factor_thin_with_par(x_mat.as_ref(), Par::Seq).map_err(|err| {
            RiskError::ComputationFailed(format!("fit_pca_top_k thin SVD failed: {err}"))
        })?;
        let sv_all = svd.singular_values();
        let sigma0_scaled = sv_all[0];
        let rel_energy: f64 = if sigma0_scaled > 0.0 {
            sv_all
                .iter()
                .take(d)
                .map(|&s| {
                    let r = s / sigma0_scaled;
                    r * r
                })
                .sum()
        } else {
            0.0
        };
        let sv: Vec<f64> = sv_all.iter().take(k_fit).map(|&s| s * scale).collect();
        let evr: Vec<f64> = sv_all
            .iter()
            .take(k_fit)
            .map(|&s| {
                if rel_energy > 0.0 {
                    let r = s / sigma0_scaled;
                    (r * r) / rel_energy
                } else {
                    0.0
                }
            })
            .collect();
        let v_full = svd.v();
        let v_k = Mat::from_fn(n_features, k_fit, |p, j| v_full[(p, j)]);
        (sv, evr, v_k)
    };

    let sigma_0 = raw_sv[0];
    if !sigma_0.is_finite() || sigma_0 < 0.0 {
        return Err(RiskError::ComputationFailed(
            "fit_pca_top_k produced non-finite singular value".into(),
        ));
    }
    let tau_sigma = (n_obs.max(n_features) as f64) * f64::EPSILON * sigma_0;
    let r_eff = if sigma_0 > 0.0 {
        raw_sv.iter().filter(|&&s| s > tau_sigma).count()
    } else {
        0
    };
    let n_active = k_fit.min(r_eff);

    let mut v_buf = vec![0.0_f64; n_features];
    for j in 0..n_active {
        for p in 0..n_features {
            v_buf[p] = if zero_col[p] { 0.0 } else { raw_v[(p, j)] };
        }
        anchor_sign_in_place(&mut v_buf, cfg.anchor_col0_positive);
        if cfg.l1_normalize {
            let s1: f64 = v_buf.iter().map(|v| v.abs()).sum();
            if s1 > 0.0 {
                for val in &mut v_buf {
                    *val = canonicalize_zero(*val / s1);
                }
            }
        }
        components[j * n_features..(j + 1) * n_features].copy_from_slice(&v_buf);
        singular_values[j] = canonicalize_zero(raw_sv[j]);
        explained_variance_ratio[j] = canonicalize_zero(raw_evr[j]);
    }

    Ok(PcaFit {
        n_features,
        n_components: k,
        mean,
        components,
        singular_values,
        explained_variance_ratio,
    })
}

/// Strictly causal rolling PCA residual projection output across `(n_dates, n_assets)`.
///
/// Indexing invariant ($O(1)$ per-date basis slicing):
/// - `basis_offsets` has length `n_dates + 1`.
/// - Date `t`'s active asset indices are `basis_active_assets[basis_offsets[t]..basis_offsets[t + 1]]`
///   of length `n_act_t`.
/// - Date `t`'s orthonormal basis block `Q_t` is stored in row-major `(n_act_t, n_components)`
///   layout at `basis_q[(basis_offsets[t] * n_components)..(basis_offsets[t + 1] * n_components)]`,
///   with active columns `0..basis_ranks[t]` and zero-padded columns `basis_ranks[t]..n_components`,
///   preserving `Q_pad Q_pad^T == Q_t Q_t^T` identically.
#[derive(Debug, Clone, PartialEq)]
pub struct RollingPcaResiduals {
    /// Number of dates `T`.
    pub n_dates: usize,
    /// Number of assets `N`.
    pub n_assets: usize,
    /// Requested maximum PCA rank `k` (fixed row stride of `basis_q`).
    pub n_components: usize,
    /// Row-major `(n_dates, n_assets)` residual returns; `f64::NAN` on warmup or inactive cells.
    pub residuals: Vec<f64>,
    /// Prefix offsets (len `n_dates + 1`) into `basis_active_assets` (and `* n_components` into `basis_q`).
    pub basis_offsets: Vec<usize>,
    /// Concatenated sorted active asset indices for each date `t`.
    pub basis_active_assets: Vec<usize>,
    /// Effective retained PCA rank `k_t <= min(k, window, n_act_t)` per date (len `n_dates`).
    pub basis_ranks: Vec<usize>,
    /// Concatenated row-major `(n_act_t, n_components)` orthonormal `Q_t` blocks (columns `k_t..k` zero-padded).
    pub basis_q: Vec<f64>,
}

/// Compute strictly causal rolling PCA factor-neutralized residuals over `(n_dates, n_assets)` returns.
///
/// - For `t < window`: warmup rows emit `f64::NAN` residuals, `basis_ranks[t] = 0`, `n_act_t = 0`.
/// - For `t >= window`: trailing estimation window is strictly half-open `[t - window .. t)`
///   (row `t` NEVER enters window means or thin SVD — guaranteeing `tol = 0.0` truncation causality).
/// - Asset `i` enters active set `I_t` iff `active_mask[t, i]` (if provided), `returns[t, i]` is finite,
///   and the count of finite returns in `[t - window .. t)` is `>= min(max(min_obs, 2), window)`.
/// - Uses $O(W^2 n_{\text{act}, t})$ thin SVD on `(window, n_act_t)` and projects uncentered date-`t`
///   returns: `eps_{t, I_t} = R_{t, I_t} - Q_t (Q_t^T R_{t, I_t})`.
pub fn rolling_pca_residuals(
    returns: &[f64],
    active_mask: Option<&[bool]>,
    n_dates: usize,
    n_assets: usize,
    window: usize,
    k: usize,
    min_obs: usize,
) -> Result<RollingPcaResiduals, RiskError> {
    if n_assets == 0 {
        return Err(RiskError::InvalidInput(
            "rolling_pca_residuals requires n_assets >= 1".into(),
        ));
    }
    if window < 2 {
        return Err(RiskError::InvalidInput(format!(
            "rolling_pca_residuals requires window >= 2, got {window}"
        )));
    }
    let expected = n_dates.checked_mul(n_assets).ok_or_else(|| {
        RiskError::InvalidInput(format!(
            "rolling_pca_residuals dimension overflow: n_dates={n_dates}, n_assets={n_assets}"
        ))
    })?;
    if returns.len() != expected {
        return Err(RiskError::InvalidInput(format!(
            "rolling_pca_residuals returns length {} != n_dates*n_assets ({expected})",
            returns.len()
        )));
    }
    if let Some(mask) = active_mask
        && mask.len() != expected
    {
        return Err(RiskError::InvalidInput(format!(
            "rolling_pca_residuals active_mask length {} != n_dates*n_assets ({expected})",
            mask.len()
        )));
    }
    if returns.iter().any(|v| v.is_infinite()) {
        return Err(RiskError::InvalidInput(
            "rolling_pca_residuals returns contains infinite entries".into(),
        ));
    }

    let eff_min_obs = min_obs.max(2).min(window);
    let mut residuals = vec![f64::NAN; expected];
    let mut basis_offsets = Vec::with_capacity(n_dates.saturating_add(1));
    basis_offsets.push(0);
    let mut basis_active_assets = Vec::new();
    let mut basis_ranks = vec![0_usize; n_dates];
    let mut basis_q = Vec::new();

    // Reusable per-date scratch buffers.
    let mut active_meta: Vec<(usize, f64, bool)> = Vec::with_capacity(n_assets);

    for (t, basis_rank_t) in basis_ranks.iter_mut().enumerate() {
        if t < window {
            basis_offsets.push(basis_active_assets.len());
            continue;
        }
        let w_start = t - window;
        let row_t = t * n_assets;
        active_meta.clear();

        for i in 0..n_assets {
            if let Some(mask) = active_mask
                && !mask[row_t + i]
            {
                continue;
            }
            if !returns[row_t + i].is_finite() {
                continue;
            }

            let mut cnt = 0_usize;
            let mut sum = 0.0_f64;
            let mut first = 0.0_f64;
            let mut is_const = true;
            for s in w_start..t {
                let v = returns[s * n_assets + i];
                if v.is_finite() {
                    if cnt == 0 {
                        first = v;
                    } else if (v - first).abs() != 0.0 {
                        is_const = false;
                    }
                    sum += v;
                    cnt += 1;
                }
            }
            if cnt < eff_min_obs {
                continue;
            }
            let mean_i = if is_const {
                canonicalize_zero(first)
            } else {
                let cnt_f = cnt as f64;
                let m0 = if sum.is_finite() {
                    sum / cnt_f
                } else {
                    let mut acc = 0.0_f64;
                    for s in w_start..t {
                        let v = returns[s * n_assets + i];
                        if v.is_finite() {
                            acc += v / cnt_f;
                        }
                    }
                    acc
                };
                // Second pass compensates rounding loss on large-offset series (`1e14 + O(1)`).
                let mut corr_sum = 0.0_f64;
                for s in w_start..t {
                    let v = returns[s * n_assets + i];
                    if v.is_finite() {
                        corr_sum += v - m0;
                    }
                }
                let corr = if corr_sum.is_finite() {
                    corr_sum / cnt_f
                } else {
                    let mut acc = 0.0_f64;
                    for s in w_start..t {
                        let v = returns[s * n_assets + i];
                        if v.is_finite() {
                            acc += (v - m0) / cnt_f;
                        }
                    }
                    acc
                };
                canonicalize_zero(m0 + corr)
            };
            active_meta.push((i, mean_i, is_const));
        }

        let n_act = active_meta.len();
        for &(i, _, _) in &active_meta {
            basis_active_assets.push(i);
        }
        basis_offsets.push(basis_active_assets.len());

        if n_act == 0 {
            continue;
        }
        if k == 0 {
            for &(i, _, _) in &active_meta {
                residuals[row_t + i] = returns[row_t + i];
            }
            continue;
        }

        let q_block_len = n_act.checked_mul(k).ok_or_else(|| {
            RiskError::InvalidInput("rolling_pca_residuals basis_q size overflow".into())
        })?;

        // Build centered window matrix R_tilde of shape (window, n_act) with causal window-mean
        // imputation (`0.0` centered) for missing window entries and exact `0.0` for constant cols.
        let mut max_abs = 0.0_f64;
        let mut r_tilde = Mat::<f64>::zeros(window, n_act);
        for (a, &(i, mean_i, is_const)) in active_meta.iter().enumerate() {
            if is_const {
                continue;
            }
            for s_off in 0..window {
                let v = returns[(w_start + s_off) * n_assets + i];
                if v.is_finite() {
                    let centered = v - mean_i;
                    if !centered.is_finite() {
                        return Err(RiskError::ComputationFailed(
                            "rolling_pca_residuals centering produced non-finite value".into(),
                        ));
                    }
                    r_tilde[(s_off, a)] = centered;
                    max_abs = max_abs.max(centered.abs());
                }
            }
        }

        if max_abs == 0.0 {
            *basis_rank_t = 0;
            basis_q.resize(basis_q.len() + q_block_len, 0.0);
            for &(i, _, _) in &active_meta {
                residuals[row_t + i] = returns[row_t + i];
            }
            continue;
        }

        if !(EQUIL_LO..=EQUIL_HI).contains(&max_abs) {
            let scale = exact_pow2_scale(max_abs);
            for s_off in 0..window {
                for a in 0..n_act {
                    r_tilde[(s_off, a)] /= scale;
                }
            }
        }

        let svd = SvdSolver::factor_thin_with_par(r_tilde.as_ref(), Par::Seq).map_err(|err| {
            RiskError::ComputationFailed(format!(
                "rolling_pca_residuals thin SVD failed at date {t}: {err}"
            ))
        })?;
        let d_t = window.min(n_act);
        let sv = svd.singular_values();
        let sigma_0 = sv[0];
        let tau = (window.max(n_act) as f64) * f64::EPSILON * sigma_0;
        let r_eff = if sigma_0 > 0.0 {
            sv.iter().take(d_t).filter(|&&s| s > tau).count()
        } else {
            0
        };
        let k_t = k.min(r_eff);
        *basis_rank_t = k_t;

        // Extract sign-anchored orthonormal basis Q_t of shape (n_act, k_t) in column-major temp
        // then append row-major (n_act, k) with columns k_t..k zero-padded into basis_q.
        let v_mat = svd.v();
        let mut q_cols = vec![0.0_f64; k_t * n_act];
        for j in 0..k_t {
            let col = &mut q_cols[j * n_act..(j + 1) * n_act];
            for (a, &(_, _, is_const)) in active_meta.iter().enumerate() {
                col[a] = if is_const { 0.0 } else { v_mat[(a, j)] };
            }
            anchor_sign_in_place(col, false);
        }

        let base_q = basis_q.len();
        basis_q.resize(base_q + q_block_len, 0.0);
        for a in 0..n_act {
            let row_slice = &mut basis_q[base_q + a * k..base_q + (a + 1) * k];
            for j in 0..k_t {
                row_slice[j] = q_cols[j * n_act + a];
            }
        }

        // Uncentered date-t residual projection: eps_{t, I_t} = R_{t, I_t} - Q_t (Q_t^T R_{t, I_t}).
        if k_t == n_act {
            for &(i, _, _) in &active_meta {
                residuals[row_t + i] = 0.0;
            }
        } else if k_t == 0 {
            for &(i, _, _) in &active_meta {
                residuals[row_t + i] = returns[row_t + i];
            }
        } else {
            let mut proj = vec![0.0_f64; k_t];
            for j in 0..k_t {
                let col = &q_cols[j * n_act..(j + 1) * n_act];
                let mut dot = 0.0_f64;
                for (a, &(i, _, _)) in active_meta.iter().enumerate() {
                    dot += col[a] * returns[row_t + i];
                }
                proj[j] = dot;
            }
            for (a, &(i, _, _)) in active_meta.iter().enumerate() {
                let mut fitted = 0.0_f64;
                for j in 0..k_t {
                    fitted += q_cols[j * n_act + a] * proj[j];
                }
                residuals[row_t + i] = returns[row_t + i] - fitted;
            }
        }
    }

    Ok(RollingPcaResiduals {
        n_dates,
        n_assets,
        n_components: k,
        residuals,
        basis_offsets,
        basis_active_assets,
        basis_ranks,
        basis_q,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_pca_top_k_closed_form_diagonal_and_transform() {
        // Exact centered pairwise-orthogonal columns (all zero-mean and mutually orthogonal):
        // col 0: [-6, -2,  2, 6] => ||col0||_2 = sqrt(80)
        // col 1: [-1,  3, -3, 1] => ||col1||_2 = sqrt(20)
        // col 2: [ 1, -1, -1, 1] => ||col2||_2 = 2
        #[rustfmt::skip]
        let x = [
            -6.0, -1.0,  1.0,
            -2.0,  3.0, -1.0,
             2.0, -3.0, -1.0,
             6.0,  1.0,  1.0,
        ];
        // Add non-zero column shifts to test centering.
        let shift = [10.0, -5.0, 3.5];
        let mut x_shifted = x.to_vec();
        for t in 0..4 {
            for p in 0..3 {
                x_shifted[t * 3 + p] += shift[p];
            }
        }
        let cfg = PcaConfig {
            n_components: 3,
            center: true,
            l1_normalize: false,
            anchor_col0_positive: false,
        };
        let fit = fit_pca_top_k(&x_shifted, 4, 3, &cfg).expect("closed-form PCA");
        for p in 0..3 {
            assert!((fit.mean[p] - shift[p]).abs() < 1e-13);
        }
        let expected_sv = [80.0_f64.sqrt(), 20.0_f64.sqrt(), 2.0];
        let total_e = 80.0 + 20.0 + 4.0;
        for j in 0..3 {
            assert!((fit.singular_values[j] - expected_sv[j]).abs() < 1e-12);
            assert!(
                (fit.explained_variance_ratio[j] - expected_sv[j].powi(2) / total_e).abs() < 1e-12
            );
        }
        // Identity basis up to sign (max-abs anchored positive => exact I_3).
        for j in 0..3 {
            for p in 0..3 {
                let want = if j == p { 1.0 } else { 0.0 };
                assert!((fit.components[j * 3 + p] - want).abs() < 1e-12);
            }
        }
        let scores = fit.transform(&x_shifted, 4).expect("transform");
        for i in 0..12 {
            assert!((scores[i] - x[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn fit_pca_and_rolling_residuals_match_numpy_svd_oracle() {
        // Synthetic 8 x 4 correlated matrix cross-checked against NumPy `np.linalg.svd`.
        #[rustfmt::skip]
        let x = [
             1.2, -0.5,  2.1,  0.3,
             2.5,  0.4,  3.8, -0.7,
            -0.8,  1.1, -1.5,  1.4,
             0.4, -1.3,  0.9, -0.2,
             3.1,  0.9,  4.4, -1.1,
            -1.7,  0.2, -2.9,  0.8,
             0.9, -0.8,  1.6,  0.5,
             1.6,  0.6,  2.2, -0.4,
        ];
        let fit = fit_pca_top_k(
            &x,
            8,
            4,
            &PcaConfig {
                n_components: 3,
                center: true,
                l1_normalize: false,
                anchor_col0_positive: true,
            },
        )
        .expect("oracle PCA");

        let ref_mean = [
            0.900_000_000_000_000_1,
            0.075,
            1.325_000_000_000_000_2,
            0.075,
        ];
        let ref_sv = [
            8.026_655_597_232_361,
            2.287_933_212_671_764,
            1.075_435_129_288_143_2,
        ];
        let ref_evr = [
            0.909_667_491_374_254_1,
            0.073_909_472_441_179_46,
            0.016_329_837_166_353_75,
        ];
        let ref_comps = [
            [
                0.525_468_495_573_080_3,
                0.014_559_260_293_587_784,
                0.816_054_600_469_772_5,
                -0.240_261_892_841_929_45,
            ],
            [
                0.127_277_659_737_856_5,
                0.987_162_431_583_405_8,
                -0.095_495_773_653_033_52,
                0.013_830_698_333_821_223,
            ],
            [
                0.030_580_931_554_394_137,
                0.008_088_239_234_012_65,
                0.263_986_274_139_281_94,
                0.964_007_590_259_236,
            ],
        ];
        for p in 0..4 {
            assert!((fit.mean[p] - ref_mean[p]).abs() < 1e-13);
        }
        for j in 0..3 {
            assert!((fit.singular_values[j] - ref_sv[j]).abs() < 1e-12);
            assert!((fit.explained_variance_ratio[j] - ref_evr[j]).abs() < 1e-12);
            for p in 0..4 {
                assert!((fit.components[j * 4 + p] - ref_comps[j][p]).abs() < 1e-11);
            }
        }
        let scores = fit.transform(&x, 8).expect("oracle transform");
        let ref_s0 = [
            0.727_652_363_477_750_4,
            -0.600_332_417_695_092_5,
            0.426_014_612_173_032_55,
        ];
        let ref_s7 = [
            1.203_643_733_066_257_3,
            0.517_226_254_742_818_2,
            -0.201_262_637_815_332_88,
        ];
        for j in 0..3 {
            assert!((scores[j] - ref_s0[j]).abs() < 1e-11);
            assert!((scores[7 * 3 + j] - ref_s7[j]).abs() < 1e-11);
        }

        // Rolling PCA residuals oracle (7 dates x 4 assets, window = 4, k = 2, min_obs = 3, with interior NaN).
        #[rustfmt::skip]
        let r_panel = [
             0.012, -0.005,  0.021,  0.003,
             0.025,  0.004,  0.038, -0.007,
            -0.008, f64::NAN, -0.015, 0.014,
             0.004, -0.013,  0.009, -0.002,
             0.031,  0.009,  0.044, -0.011,
            -0.017,  0.002, -0.029,  0.008,
             0.009, -0.008,  0.016,  0.005,
        ];
        let roll =
            rolling_pca_residuals(&r_panel, None, 7, 4, 4, 2, 3).expect("oracle rolling PCA");
        let ref_eps = [
            [
                0.002_698_237_779_413_935_3,
                -0.002_312_819_326_667_185_3,
                -0.000_167_035_524_308_710_44,
                0.003_048_269_587_103_762_5,
            ],
            [
                -0.000_302_233_491_176_202_85,
                0.001_701_542_130_528_322_9,
                -0.001_861_713_813_021_772_4,
                -0.004_489_887_229_047_054,
            ],
            [
                0.001_735_789_104_626_790_5,
                -0.001_371_996_430_600_900_7,
                0.002_212_324_876_974_288,
                0.010_145_623_063_912_782,
            ],
        ];
        for (idx, t) in (4..7).enumerate() {
            for a in 0..4 {
                assert!(
                    (roll.residuals[t * 4 + a] - ref_eps[idx][a]).abs() < 1e-11,
                    "t={t} a={a} got {} want {}",
                    roll.residuals[t * 4 + a],
                    ref_eps[idx][a]
                );
            }
        }
    }

    #[test]
    fn fit_pca_top_k_constant_column_dust_guard_and_rank_zero_padding() {
        // Constant column with value 1.0/3.0 + 1e7 (would leave ~1e-9 rounding dust if naively centered).
        let c_val = 1.0e7 + 1.0 / 3.0;
        #[rustfmt::skip]
        let x = [
            c_val,  1.0,  2.0,
            c_val,  2.0,  4.0,
            c_val,  3.0,  6.0,
            c_val,  4.0,  8.0,
            c_val,  5.0, 10.0,
        ];
        let cfg = PcaConfig {
            n_components: 3,
            center: true,
            l1_normalize: false,
            anchor_col0_positive: true,
        };
        let fit = fit_pca_top_k(&x, 5, 3, &cfg).expect("constant col + rank-1");
        assert_eq!(fit.mean[0], c_val);
        // True rank is 1 (col 2 == 2 * col 1, col 0 constant).
        // Component 0: [0, 1/sqrt(5), 2/sqrt(5)] (col 0 is 0 <= 1e-12 so falls back to max-abs positive).
        assert_eq!(fit.components[0], 0.0);
        assert!((fit.components[1] - 1.0 / 5.0_f64.sqrt()).abs() < 1e-12);
        assert!((fit.components[2] - 2.0 / 5.0_f64.sqrt()).abs() < 1e-12);
        assert!((fit.explained_variance_ratio[0] - 1.0).abs() < 1e-12);
        // Components 1 and 2 must be identically zero (zero nullspace noise).
        for j in 1..3 {
            assert_eq!(fit.singular_values[j], 0.0);
            assert_eq!(fit.explained_variance_ratio[j], 0.0);
            for p in 0..3 {
                assert_eq!(fit.components[j * 3 + p], 0.0);
            }
        }
    }

    #[test]
    fn fit_pca_top_k_tall_vs_wide_t_less_than_p_and_k_gt_rank() {
        // T = 2 < P = 4, centered matrix has rank 1, request k = 4.
        #[rustfmt::skip]
        let x = [
            1.0, 2.0, 3.0, 4.0,
            3.0, 6.0, 9.0, 12.0,
        ];
        let cfg = PcaConfig {
            n_components: 4,
            center: true,
            l1_normalize: false,
            anchor_col0_positive: true,
        };
        let fit = fit_pca_top_k(&x, 2, 4, &cfg).expect("T < P PCA");
        let norm = (1.0_f64 + 4.0 + 9.0 + 16.0).sqrt();
        for (p, &comp) in fit.components.iter().enumerate().take(4) {
            assert!((comp - ((p + 1) as f64) / norm).abs() < 1e-12);
        }
        assert!((fit.singular_values[0] - (2.0 * 30.0_f64).sqrt()).abs() < 1e-12);
        assert!((fit.explained_variance_ratio[0] - 1.0).abs() < 1e-12);
        for j in 1..4 {
            assert_eq!(fit.singular_values[j], 0.0);
            assert_eq!(fit.explained_variance_ratio[j], 0.0);
            for p in 0..4 {
                assert_eq!(fit.components[j * 4 + p], 0.0);
            }
        }
    }

    #[test]
    fn fit_pca_top_k_sign_anchor_tie_break_l1_norm_and_uncentered() {
        // Equal-magnitude loading vector [-1/sqrt(2), +1/sqrt(2)] on col 0 and col 1:
        // - With anchor_col0_positive = true: v[0] = +1/sqrt(2), v[1] = -1/sqrt(2).
        // - With anchor_col0_positive = false: tie at |v[0]| == |v[1]| breaks toward smallest idx 0 => v[0] > 0!
        #[rustfmt::skip]
        let x = [
             1.0, -1.0, 0.0,
            -1.0,  1.0, 0.0,
             2.0, -2.0, 0.0,
            -2.0,  2.0, 0.0,
        ];
        let fit_l1 = fit_pca_top_k(
            &x,
            4,
            3,
            &PcaConfig {
                n_components: 1,
                center: false,
                l1_normalize: true,
                anchor_col0_positive: true,
            },
        )
        .expect("uncentered L1 PCA");
        assert_eq!(fit_l1.mean, vec![0.0, 0.0, 0.0]);
        assert!((fit_l1.components[0] - 0.5).abs() < 1e-12);
        assert!((fit_l1.components[1] + 0.5).abs() < 1e-12);
        assert_eq!(fit_l1.components[2], 0.0);
        let l1_sum: f64 = fit_l1.components.iter().map(|v| v.abs()).sum();
        assert!((l1_sum - 1.0).abs() < 1e-12);
        // Verify -0.0 canonicalization.
        assert!(!fit_l1.components[2].is_sign_negative());

        // Anchor col0 positive when col0 is non-max-abs (|v[0]| = 0.2 > 1e-12, |v[1]| = 0.98)
        // and opposite sign from col1.
        #[rustfmt::skip]
        let x2 = [
            -0.2,  0.98,
             0.2, -0.98,
            -0.4,  1.96,
             0.4, -1.96,
        ];
        let f_col0 = fit_pca_top_k(
            &x2,
            4,
            2,
            &PcaConfig {
                n_components: 1,
                center: false,
                l1_normalize: false,
                anchor_col0_positive: true,
            },
        )
        .expect("col0 anchor");
        assert!(f_col0.components[0] > 0.0);
        assert!(f_col0.components[1] < 0.0);

        let f_max = fit_pca_top_k(
            &x2,
            4,
            2,
            &PcaConfig {
                n_components: 1,
                center: false,
                l1_normalize: false,
                anchor_col0_positive: false,
            },
        )
        .expect("max-abs anchor");
        assert!(f_max.components[0] < 0.0);
        assert!(f_max.components[1] > 0.0);
    }

    #[test]
    fn fit_pca_top_k_rejects_invalid_and_non_finite_inputs() {
        let cfg = PcaConfig {
            n_components: 1,
            center: true,
            l1_normalize: false,
            anchor_col0_positive: true,
        };
        assert!(matches!(
            fit_pca_top_k(&[1.0, 2.0], 1, 2, &cfg),
            Err(RiskError::InvalidInput(_))
        ));
        assert!(matches!(
            fit_pca_top_k(&[1.0, f64::NAN, 2.0, 3.0], 2, 2, &cfg),
            Err(RiskError::InvalidInput(_))
        ));
        assert!(matches!(
            fit_pca_top_k(&[1.0, f64::INFINITY, 2.0, 3.0], 2, 2, &cfg),
            Err(RiskError::InvalidInput(_))
        ));
        assert!(matches!(
            fit_pca_top_k(
                &[1.0, 2.0, 3.0, 4.0],
                2,
                2,
                &PcaConfig {
                    n_components: 3,
                    ..cfg
                }
            ),
            Err(RiskError::InvalidInput(_))
        ));
        let fit = fit_pca_top_k(&[1.0, 2.0, 3.0, 5.0], 2, 2, &cfg).expect("valid fit");
        assert!(matches!(
            fit.transform(&[1.0, f64::NAN], 1),
            Err(RiskError::InvalidInput(_))
        ));
    }

    #[test]
    fn rolling_pca_residuals_strict_causality_tol_zero_and_layout_invariants() {
        // Synthetic 14 dates x 5 assets panel with deterministic non-collinear returns + partial NaNs.
        let n_dates = 14_usize;
        let n_assets = 5_usize;
        let window = 5_usize;
        let k = 2_usize;
        let min_obs = 4_usize;

        let mut returns = vec![0.0_f64; n_dates * n_assets];
        for t in 0..n_dates {
            let tf = t as f64;
            for i in 0..n_assets {
                let af = (i + 1) as f64;
                returns[t * n_assets + i] = 0.01 * (0.37 * tf + 0.53 * af).sin()
                    + 0.005 * (1.13 * tf * af).cos()
                    + 0.002 * ((t * 7 + i * 3) % 5) as f64;
            }
        }
        // Inject a missing entry and an inactive asset mask.
        returns[2 * n_assets + 4] = f64::NAN;
        returns[9 * n_assets + 1] = f64::NAN;
        let mut mask = vec![true; n_dates * n_assets];
        mask[8 * n_assets] = false;

        let full =
            rolling_pca_residuals(&returns, Some(&mask), n_dates, n_assets, window, k, min_obs)
                .expect("full rolling PCA");

        // 1. Warmup rows [0..window) are all NaN with rank 0 and 0 active assets.
        for t in 0..window {
            assert_eq!(full.basis_ranks[t], 0);
            assert_eq!(full.basis_offsets[t], full.basis_offsets[t + 1]);
            for i in 0..n_assets {
                assert!(full.residuals[t * n_assets + i].is_nan());
            }
        }

        // 2. O(1) layout & orthonormality invariant: Q_t^T Q_t = I_{k_t} and Q_t^T eps_t = 0.
        assert_eq!(full.basis_offsets.len(), n_dates + 1);
        assert_eq!(full.basis_q.len(), full.basis_active_assets.len() * k);
        for t in window..n_dates {
            let s = full.basis_offsets[t];
            let e = full.basis_offsets[t + 1];
            let n_act = e - s;
            let k_t = full.basis_ranks[t];
            let assets = &full.basis_active_assets[s..e];
            let q_slice = &full.basis_q[s * k..e * k];

            // Orthonormality on active columns 0..k_t, zero padding on k_t..k.
            for c1 in 0..k_t {
                for c2 in 0..k_t {
                    let dot: f64 = (0..n_act)
                        .map(|a| q_slice[a * k + c1] * q_slice[a * k + c2])
                        .sum();
                    let want = if c1 == c2 { 1.0 } else { 0.0 };
                    assert!(
                        (dot - want).abs() < 1e-12,
                        "date {t} Q^T Q[{c1},{c2}]={dot}"
                    );
                }
            }
            for c in k_t..k {
                for a in 0..n_act {
                    assert_eq!(q_slice[a * k + c], 0.0);
                }
            }

            // Residual orthogonality: Q_t^T eps_{t, I_t} == 0.
            for c in 0..k_t {
                let ortho: f64 = (0..n_act)
                    .map(|a| q_slice[a * k + c] * full.residuals[t * n_assets + assets[a]])
                    .sum();
                assert!(ortho.abs() < 1e-12, "date {t} col {c} ortho={ortho}");
            }
        }

        // 3. Strict causality (tol = 0.0): truncating at t_cut + 1 AND mutating row t_cut itself
        // MUST NOT alter basis_q[t_cut] or any prior residuals/bases (0-ULP bit equality!).
        for t_cut in window..n_dates {
            let mut mutated = returns.clone();
            // Perturb date t_cut itself + all future dates > t_cut drastically.
            for i in 0..n_assets {
                mutated[t_cut * n_assets + i] = if mutated[t_cut * n_assets + i].is_finite() {
                    mutated[t_cut * n_assets + i] + 100.0
                } else {
                    f64::NAN
                };
            }
            for t_fut in (t_cut + 1)..n_dates {
                for i in 0..n_assets {
                    mutated[t_fut * n_assets + i] = -999.0;
                }
            }
            let res_mut =
                rolling_pca_residuals(&mutated, Some(&mask), n_dates, n_assets, window, k, min_obs)
                    .expect("mutated rolling PCA");

            // Basis at t_cut uses strictly [t_cut - window .. t_cut), so Q_{t_cut} is 0-ULP identical!
            let s = full.basis_offsets[t_cut];
            let e = full.basis_offsets[t_cut + 1];
            assert_eq!(full.basis_ranks[t_cut], res_mut.basis_ranks[t_cut]);
            assert_eq!(
                &full.basis_active_assets[s..e],
                &res_mut.basis_active_assets
                    [res_mut.basis_offsets[t_cut]..res_mut.basis_offsets[t_cut + 1]]
            );
            assert_eq!(
                &full.basis_q[s * k..e * k],
                &res_mut.basis_q
                    [res_mut.basis_offsets[t_cut] * k..res_mut.basis_offsets[t_cut + 1] * k]
            );

            // Prefix truncation to length t_cut + 1 reproduces rows 0..=t_cut bit-for-bit.
            let prefix_len = t_cut + 1;
            let trunc = rolling_pca_residuals(
                &returns[..prefix_len * n_assets],
                Some(&mask[..prefix_len * n_assets]),
                prefix_len,
                n_assets,
                window,
                k,
                min_obs,
            )
            .expect("truncated rolling PCA");
            for idx in 0..(prefix_len * n_assets) {
                let a = full.residuals[idx];
                let b = trunc.residuals[idx];
                if a.is_nan() {
                    assert!(b.is_nan());
                } else {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
    }

    #[test]
    fn rolling_pca_residuals_edge_cases_k0_full_rank_and_infinite_rejection() {
        let returns = [0.01, -0.02, 0.03, 0.04, -0.01, 0.02]; // 3 dates x 2 assets
        // k == 0 passes active returns through unchanged.
        let r0 = rolling_pca_residuals(&returns, None, 3, 2, 2, 0, 2).expect("k=0");
        assert!(r0.residuals[0].is_nan() && r0.residuals[1].is_nan());
        assert!(r0.residuals[2].is_nan() && r0.residuals[3].is_nan());
        assert_eq!(r0.residuals[4], -0.01);
        assert_eq!(r0.residuals[5], 0.02);
        assert!(r0.basis_q.is_empty());

        // k >= n_assets (full-rank basis) projects residual to exact 0.0 and zero-pads extra cols.
        let r_full = rolling_pca_residuals(
            &[1.0, 0.0, 0.0, 1.0, 2.0, 3.0, 5.0, -7.0],
            None,
            4,
            2,
            3,
            4,
            2,
        )
        .expect("k > n_assets");
        assert_eq!(r_full.basis_ranks[3], 2);
        assert_eq!(r_full.residuals[6], 0.0);
        assert_eq!(r_full.residuals[7], 0.0);
        assert_eq!(r_full.basis_q.len(), 2 * 4);
        assert_eq!(r_full.basis_q[2], 0.0);
        assert_eq!(r_full.basis_q[3], 0.0);
        assert_eq!(r_full.basis_q[6], 0.0);
        assert_eq!(r_full.basis_q[7], 0.0);

        // Infinite input is rejected fail-closed.
        assert!(matches!(
            rolling_pca_residuals(&[0.01, f64::INFINITY, 0.02, 0.03], None, 2, 2, 2, 1, 2),
            Err(RiskError::InvalidInput(_))
        ));
    }

    #[test]
    fn two_pass_mean_preserves_precision_on_large_offset_windows() {
        // 100-row window with 1e14 offset + O(1) alternating signal: two-pass mean recovers
        // exact offset + 0.0 without catastrophic cancellation.
        let n_obs = 100_usize;
        let offset = 1.0e14_f64;
        let mut x = vec![0.0_f64; n_obs * 2];
        for t in 0..n_obs {
            let sig = if t % 2 == 0 { 1.0 } else { -1.0 };
            x[t * 2] = offset + sig;
            x[t * 2 + 1] = -offset + 2.0 * sig;
        }
        let fit = fit_pca_top_k(
            &x,
            n_obs,
            2,
            &PcaConfig {
                n_components: 1,
                center: true,
                l1_normalize: false,
                anchor_col0_positive: true,
            },
        )
        .expect("large offset PCA");
        assert!((fit.mean[0] - offset).abs() <= 1e-2);
        assert!((fit.mean[1] + offset).abs() <= 1e-2);
        assert!((fit.components[0] - 1.0 / 5.0_f64.sqrt()).abs() < 1e-11);
        assert!((fit.components[1] - 2.0 / 5.0_f64.sqrt()).abs() < 1e-11);

        // Rolling PCA over window = 100 on the same large-offset 2-asset panel:
        // date 100 has exact rank-1 basis [1, 2]/sqrt(5) matching unshifted basis.
        let mut r = x;
        r.extend_from_slice(&[1.0, 2.0]);
        let roll = rolling_pca_residuals(&r, None, n_obs + 1, 2, n_obs, 1, n_obs)
            .expect("large offset rolling PCA");
        assert_eq!(roll.basis_ranks[n_obs], 1);
        assert!(roll.residuals[n_obs * 2].abs() < 1e-11);
        assert!(roll.residuals[n_obs * 2 + 1].abs() < 1e-11);
    }
}
