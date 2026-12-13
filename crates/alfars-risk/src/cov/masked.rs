//! Masked trailing-window covariance slicing, finite-observation counting, and unified dispatch
//! (`cov::masked`; ADR-012).
//!
//! Absorbed from `alfars-lab` (`research_opt` / `live_predict`) to serve as the single
//! authoritative NaN-preserving window slicer and covariance estimator dispatcher.

use std::ops::Range;

use super::dense::{
    LowRankCovariance, diagonal_variance_masked, ewma_covariance_pairwise_psd,
    ewma_low_rank_complete_case, ledoit_wolf_low_rank_complete_case, ledoit_wolf_pairwise_psd,
    sample_covariance_complete_case, sample_low_rank_complete_case,
};
use crate::error::RiskError;

/// Masked trailing-window covariance estimator configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MaskedCovarianceMethod {
    Diagonal,
    LedoitWolf,
    Sample,
    Ewma { halflife: f64, diag_shrink: f64 },
}

/// Outcome of NaN-preserving masked trailing-window covariance estimation.
#[derive(Debug, Clone, PartialEq)]
pub enum MaskedCovarianceEstimate {
    /// Insufficient trailing history or complete-case overlap; callers emit `"warmup_cov"`
    /// rather than silently degrading to an unhedged/identity risk model.
    Warmup(String),
    /// Per-asset unbiased variances of length `active_indices.len()`.
    Diagonal(Vec<f64>),
    /// Row-major dense symmetric `m x m` covariance matrix (`m = active_indices.len()`).
    Dense(Vec<f64>),
    /// Exact low-rank-plus-diagonal factorization `diag(d) + B^T B` (`k < m / 2`).
    LowRank(LowRankCovariance),
}

/// Count finite trailing return observations per asset across half-open rows `window` (`[start..end)`).
pub fn count_finite_returns_in_window(
    returns: &[f64],
    n_assets: usize,
    window: Range<usize>,
) -> Vec<usize> {
    let mut counts = vec![0usize; n_assets];
    if n_assets == 0 || window.start >= window.end {
        return counts;
    }
    let max_rows = returns.len() / n_assets;
    let hi = window.end.min(max_rows);
    if window.start >= hi {
        return counts;
    }
    for s in window.start..hi {
        let row = &returns[s * n_assets..(s + 1) * n_assets];
        for (cnt, &v) in counts.iter_mut().zip(row) {
            if v.is_finite() {
                *cnt += 1;
            }
        }
    }
    counts
}

/// Slice a NaN-preserving `(win_len x active_indices.len())` submatrix over `window`
/// and dispatch to the requested `cov::dense` estimator.
pub fn estimate_masked_covariance(
    method: MaskedCovarianceMethod,
    returns: &[f64],
    n_assets: usize,
    window: Range<usize>,
    active_indices: &[usize],
    min_obs: usize,
) -> Result<MaskedCovarianceEstimate, RiskError> {
    estimate_masked_covariance_impl(
        method,
        returns,
        n_assets,
        window,
        active_indices,
        min_obs,
        false,
    )
}

/// Same as [`estimate_masked_covariance`], but emits an exact [`MaskedCovarianceEstimate::LowRank`]
/// factorization (`Sigma = diag(d) + B^T B`) whenever the active window is complete-case
/// and `k < active_indices.len() / 2` — avoiding both `O(N^2 * T)` dense assembly and
/// `O(N^3)` dense QP KKT factorizations with exact mathematical parity.
pub fn estimate_masked_covariance_factorized(
    method: MaskedCovarianceMethod,
    returns: &[f64],
    n_assets: usize,
    window: Range<usize>,
    active_indices: &[usize],
    min_obs: usize,
) -> Result<MaskedCovarianceEstimate, RiskError> {
    estimate_masked_covariance_impl(
        method,
        returns,
        n_assets,
        window,
        active_indices,
        min_obs,
        true,
    )
}

fn estimate_masked_covariance_impl(
    method: MaskedCovarianceMethod,
    returns: &[f64],
    n_assets: usize,
    window: Range<usize>,
    active_indices: &[usize],
    min_obs: usize,
    allow_low_rank: bool,
) -> Result<MaskedCovarianceEstimate, RiskError> {
    if let Some(&bad_idx) = active_indices.iter().find(|&&idx| idx >= n_assets) {
        return Err(RiskError::InvalidInput(format!(
            "active asset index {bad_idx} out of bounds for n_assets={n_assets}"
        )));
    }
    let eff_min = min_obs.max(2);
    let m = active_indices.len();
    let max_rows = returns.len().checked_div(n_assets).unwrap_or(0);
    let hi = window.end.min(max_rows);
    let win_len = hi.saturating_sub(window.start);
    if m == 0 || win_len < eff_min {
        return Ok(MaskedCovarianceEstimate::Warmup(format!(
            "only {win_len} prior return rows available (< min_obs={eff_min})"
        )));
    }

    let obs_len = win_len.checked_mul(m).ok_or_else(|| {
        RiskError::InvalidInput("masked covariance submatrix size overflow".into())
    })?;
    let mut obs_mat = Vec::with_capacity(obs_len);
    for s in window.start..hi {
        let row = &returns[s * n_assets..(s + 1) * n_assets];
        for &idx in active_indices {
            let r = row[idx];
            obs_mat.push(if r.is_finite() { r } else { f64::NAN });
        }
    }

    match method {
        MaskedCovarianceMethod::Diagonal => {
            let vars = diagonal_variance_masked(&obs_mat, win_len, m, eff_min)?;
            Ok(MaskedCovarianceEstimate::Diagonal(vars))
        }
        MaskedCovarianceMethod::LedoitWolf => {
            if allow_low_rank
                && let Some(lr) = ledoit_wolf_low_rank_complete_case(&obs_mat, win_len, m, eff_min)?
            {
                return Ok(MaskedCovarianceEstimate::LowRank(lr));
            }
            let sigma = ledoit_wolf_pairwise_psd(&obs_mat, win_len, m, eff_min)?;
            Ok(MaskedCovarianceEstimate::Dense(sigma))
        }
        MaskedCovarianceMethod::Sample => {
            let complete_rows = obs_mat
                .chunks_exact(m)
                .filter(|row| row.iter().all(|v| v.is_finite()))
                .count();
            if complete_rows < eff_min {
                return Ok(MaskedCovarianceEstimate::Warmup(format!(
                    "only {complete_rows} complete-case return dates across {m} eligible assets (< min_obs={eff_min})"
                )));
            }
            if allow_low_rank
                && let Some(lr) = sample_low_rank_complete_case(&obs_mat, win_len, m, eff_min)?
            {
                return Ok(MaskedCovarianceEstimate::LowRank(lr));
            }
            let sigma = sample_covariance_complete_case(&obs_mat, win_len, m, eff_min)?;
            Ok(MaskedCovarianceEstimate::Dense(sigma))
        }
        MaskedCovarianceMethod::Ewma {
            halflife,
            diag_shrink,
        } => {
            if allow_low_rank
                && let Some(lr) = ewma_low_rank_complete_case(
                    &obs_mat,
                    win_len,
                    m,
                    eff_min,
                    halflife,
                    diag_shrink,
                )?
            {
                return Ok(MaskedCovarianceEstimate::LowRank(lr));
            }
            let sigma =
                ewma_covariance_pairwise_psd(&obs_mat, win_len, m, eff_min, halflife, diag_shrink)?;
            Ok(MaskedCovarianceEstimate::Dense(sigma))
        }
    }
}

/// Expand a `MaskedCovarianceEstimate` (`Diagonal`, `Dense`, or `LowRank`) into a flat row-major
/// `dim x dim` covariance matrix.
///
/// Returns `Err(RiskError::InvalidInput)` on `Warmup(msg)` (preserving the warmup diagnostic)
/// or if payload length disagrees with `dim` / `dim * dim`.
pub fn expand_to_dense(
    estimate: MaskedCovarianceEstimate,
    dim: usize,
) -> Result<Vec<f64>, RiskError> {
    let expected_dense = dim
        .checked_mul(dim)
        .ok_or_else(|| RiskError::InvalidInput("expand_to_dense dimension overflow".into()))?;
    match estimate {
        MaskedCovarianceEstimate::Warmup(msg) => Err(RiskError::InvalidInput(msg)),
        MaskedCovarianceEstimate::Dense(sigma) => {
            if sigma.len() != expected_dense {
                return Err(RiskError::InvalidInput(format!(
                    "expand_to_dense dense length {} != dim*dim ({expected_dense})",
                    sigma.len()
                )));
            }
            Ok(sigma)
        }
        MaskedCovarianceEstimate::Diagonal(vars) => {
            if vars.len() != dim {
                return Err(RiskError::InvalidInput(format!(
                    "expand_to_dense diagonal length {} != dim ({dim})",
                    vars.len()
                )));
            }
            let mut dense = vec![0.0_f64; expected_dense];
            for (k, &v) in vars.iter().enumerate() {
                dense[k * dim + k] = v;
            }
            Ok(dense)
        }
        MaskedCovarianceEstimate::LowRank(lr) => {
            if lr.n_assets != dim {
                return Err(RiskError::InvalidInput(format!(
                    "expand_to_dense low-rank asset count {} != dim ({dim})",
                    lr.n_assets
                )));
            }
            lr.to_dense()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_finite_returns_clamps_window_and_handles_empty_edges() {
        assert!(count_finite_returns_in_window(&[], 0, 0..5).is_empty());
        assert_eq!(
            count_finite_returns_in_window(&[0.01, 0.02, 0.03, 0.04], 2, 2..2),
            vec![0, 0]
        );
        // 4 rows x 3 assets with NaNs and +/-Inf.
        let panel = [
            0.01,
            f64::NAN,
            0.02, // row 0
            0.03,
            -0.01,
            f64::INFINITY, // row 1
            f64::NEG_INFINITY,
            0.02,
            0.04, // row 2
            -0.02,
            0.01,
            -0.03, // row 3
        ];
        assert_eq!(
            count_finite_returns_in_window(&panel, 3, 1..4),
            vec![2, 3, 2]
        );
        // Window end past panel length clamps safely.
        assert_eq!(
            count_finite_returns_in_window(&panel, 3, 0..100),
            vec![3, 3, 3]
        );
    }

    #[test]
    fn estimate_masked_covariance_dispatches_all_methods_and_warmup_guards() {
        // 6 rows x 3 assets; asset 1 has one NaN at row 0.
        let panel = [
            0.01,
            f64::NAN,
            -0.01, // 0
            0.02,
            0.01,
            0.00, // 1
            -0.01,
            0.02,
            0.01, // 2
            0.03,
            -0.01,
            0.02, // 3
            -0.02,
            0.015,
            -0.005, // 4
            0.015,
            -0.02,
            0.01, // 5
        ];
        let active = [0, 2];

        // Warmup when window is shorter than eff_min or active_indices empty.
        assert!(matches!(
            estimate_masked_covariance(
                MaskedCovarianceMethod::LedoitWolf,
                &panel,
                3,
                0..2,
                &active,
                4
            )
            .unwrap(),
            MaskedCovarianceEstimate::Warmup(_)
        ));
        assert!(matches!(
            estimate_masked_covariance(MaskedCovarianceMethod::Diagonal, &panel, 3, 0..6, &[], 2)
                .unwrap(),
            MaskedCovarianceEstimate::Warmup(_)
        ));
        assert!(matches!(
            estimate_masked_covariance(MaskedCovarianceMethod::Diagonal, &[], 0, 0..0, &[], 2)
                .unwrap(),
            MaskedCovarianceEstimate::Warmup(_)
        ));

        // Fail-closed on out-of-bounds active index.
        assert!(
            estimate_masked_covariance(MaskedCovarianceMethod::Diagonal, &panel, 3, 0..6, &[3], 2)
                .is_err()
        );
        assert!(
            estimate_masked_covariance(MaskedCovarianceMethod::Diagonal, &[], 0, 0..1, &[0], 2)
                .is_err()
        );

        // Diagonal dispatch + dense expansion.
        let diag = estimate_masked_covariance(
            MaskedCovarianceMethod::Diagonal,
            &panel,
            3,
            0..6,
            &active,
            3,
        )
        .unwrap();
        let MaskedCovarianceEstimate::Diagonal(ref vars) = diag else {
            panic!("expected Diagonal variant");
        };
        assert_eq!(vars.len(), 2);
        let dense_from_diag = expand_to_dense(diag.clone(), 2).unwrap();
        assert_eq!(dense_from_diag.len(), 4);
        assert_eq!(dense_from_diag[0], vars[0]);
        assert_eq!(dense_from_diag[1], 0.0);
        assert_eq!(dense_from_diag[2], 0.0);
        assert_eq!(dense_from_diag[3], vars[1]);

        // LedoitWolf dispatch.
        let lw = estimate_masked_covariance(
            MaskedCovarianceMethod::LedoitWolf,
            &panel,
            3,
            0..6,
            &[0, 1, 2],
            4,
        )
        .unwrap();
        assert!(matches!(lw, MaskedCovarianceEstimate::Dense(ref v) if v.len() == 9));

        // Sample dispatch: 5 complete rows across [0, 1, 2]; min_obs=6 yields Warmup, min_obs=5 yields Dense.
        let sample_warmup = estimate_masked_covariance(
            MaskedCovarianceMethod::Sample,
            &panel,
            3,
            0..6,
            &[0, 1, 2],
            6,
        )
        .unwrap();
        assert!(matches!(sample_warmup, MaskedCovarianceEstimate::Warmup(_)));
        assert!(expand_to_dense(sample_warmup, 3).is_err());

        let sample_ok = estimate_masked_covariance(
            MaskedCovarianceMethod::Sample,
            &panel,
            3,
            0..6,
            &[0, 1, 2],
            5,
        )
        .unwrap();
        let expanded = expand_to_dense(sample_ok, 3).unwrap();
        assert_eq!(expanded.len(), 9);

        // Ewma dispatch + invalid parameter propagation.
        let ewma = estimate_masked_covariance(
            MaskedCovarianceMethod::Ewma {
                halflife: 10.0,
                diag_shrink: 0.1,
            },
            &panel,
            3,
            0..6,
            &[0, 1, 2],
            4,
        )
        .unwrap();
        assert!(matches!(ewma, MaskedCovarianceEstimate::Dense(ref v) if v.len() == 9));
        assert!(
            estimate_masked_covariance(
                MaskedCovarianceMethod::Ewma {
                    halflife: -1.0,
                    diag_shrink: 0.1,
                },
                &panel,
                3,
                0..6,
                &active,
                3
            )
            .is_err()
        );

        // expand_to_dense dimension mismatch errors.
        assert!(expand_to_dense(MaskedCovarianceEstimate::Diagonal(vec![1.0]), 2).is_err());
        assert!(expand_to_dense(MaskedCovarianceEstimate::Dense(vec![1.0; 4]), 3).is_err());
    }

    #[test]
    fn estimate_masked_covariance_factorized_emits_exact_low_rank_for_wide_complete_windows() {
        let t = 20;
        let n = 60;
        let mut state = 0xFA07_0123_u64;
        let mut next_f = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 0.03
        };
        let mut panel = vec![0.0_f64; t * n];
        for s in 0..t {
            let mkt = next_f();
            for j in 0..n {
                panel[s * n + j] = 0.5 * mkt + next_f();
            }
        }
        let active: Vec<usize> = (0..n).collect();
        for method in [
            MaskedCovarianceMethod::LedoitWolf,
            MaskedCovarianceMethod::Sample,
            MaskedCovarianceMethod::Ewma {
                halflife: 15.0,
                diag_shrink: 0.1,
            },
            MaskedCovarianceMethod::Ewma {
                halflife: 15.0,
                diag_shrink: 0.0,
            },
        ] {
            let fac = estimate_masked_covariance_factorized(method, &panel, n, 0..t, &active, 10)
                .unwrap();
            assert!(
                matches!(fac, MaskedCovarianceEstimate::LowRank(_)),
                "expected LowRank for {method:?} with t={t}, n={n}"
            );
            let dense_ref =
                estimate_masked_covariance(method, &panel, n, 0..t, &active, 10).unwrap();
            let a = expand_to_dense(fac, n).unwrap();
            let b = expand_to_dense(dense_ref, n).unwrap();
            let max_diff = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff <= 1e-12,
                "factorized vs dense mismatch for {method:?}: max_diff={max_diff}"
            );
        }

        // Injecting one NaN falls back cleanly to Dense for LedoitWolf and Ewma.
        let mut with_nan = panel;
        with_nan[0] = f64::NAN;
        let lw_nan = estimate_masked_covariance_factorized(
            MaskedCovarianceMethod::LedoitWolf,
            &with_nan,
            n,
            0..t,
            &active,
            10,
        )
        .unwrap();
        assert!(matches!(lw_nan, MaskedCovarianceEstimate::Dense(_)));
    }
}
