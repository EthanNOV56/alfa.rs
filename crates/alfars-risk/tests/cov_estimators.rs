use alfars_risk::{
    diagonal_variance_dense, diagonal_variance_masked, ewma_covariance_pairwise_psd,
    ledoit_wolf_dense, ledoit_wolf_pairwise_psd, sample_covariance_complete_case,
};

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
        "staggered listing variance must not collapse: got {}, expected {expected_v1}",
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
            assert_eq!(cov[i * n + j], cov[j * n + i]);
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
    for v in [
        [1.0, -1.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, -0.8, 0.3],
    ] {
        let mut quad = 0.0;
        for i in 0..n {
            for j in 0..n {
                quad += v[i] * cov[i * n + j] * v[j];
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
        assert!((a - e).abs() <= 1e-12, "mismatch at {idx}: {a} != {e}");
    }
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

    let d_dense = diagonal_variance_dense(&returns, t_rows, n).unwrap();
    let d_masked = diagonal_variance_masked(&returns, t_rows, n, 20).unwrap();
    let scale = (t_rows as f64) / ((t_rows - 1) as f64);
    for j in 0..n {
        assert!((d_masked[j] - d_dense[j] * scale).abs() <= 1e-14);
    }

    let (lw_dense, _) = ledoit_wolf_dense(&returns, t_rows, n).unwrap();
    let lw_pair = ledoit_wolf_pairwise_psd(&returns, t_rows, n, 20).unwrap();
    let max_rel = lw_dense
        .iter()
        .zip(&lw_pair)
        .map(|(a, b)| (a * scale - b).abs())
        .fold(0.0_f64, f64::max);
    let max_entry = lw_dense.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    assert!(max_rel <= 0.02 * max_entry);
}

#[test]
fn af153_ewma_complete_data_parity_against_manual_unbiased_formula() {
    let t_rows = 80;
    let n = 4;
    let halflife = 20.0;
    let mut state = 0xAF153_u64;
    let mut next_f = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 0.04
    };
    let mut returns = vec![0.0_f64; t_rows * n];
    for t in 0..t_rows {
        let factor = next_f();
        for j in 0..n {
            returns[t * n + j] = (0.3 + 0.15 * j as f64) * factor + next_f();
        }
    }

    let got = ewma_covariance_pairwise_psd(&returns, t_rows, n, 10, halflife, 0.0).unwrap();
    assert_eq!(got.len(), n * n);

    let lambda = 2.0_f64.powf(-1.0 / halflife);
    let weights: Vec<f64> = (0..t_rows)
        .map(|s| lambda.powi((t_rows - 1 - s) as i32))
        .collect();
    let w1: f64 = weights.iter().sum();
    let w2: f64 = weights.iter().map(|w| w * w).sum();
    let denom = w1 - w2 / w1;

    let mut means = vec![0.0_f64; n];
    for (j, mean) in means.iter_mut().enumerate() {
        let num: f64 = (0..t_rows).map(|s| weights[s] * returns[s * n + j]).sum();
        *mean = num / w1;
    }

    for i in 0..n {
        for j in 0..n {
            let num: f64 = (0..t_rows)
                .map(|s| {
                    weights[s] * (returns[s * n + i] - means[i]) * (returns[s * n + j] - means[j])
                })
                .sum();
            let expected = num / denom;
            let actual = got[i * n + j];
            assert!(
                (actual - expected).abs() <= 1e-12,
                "EWMA parity mismatch at ({i}, {j}): actual={actual}, expected={expected}"
            );
        }
    }
}

#[test]
fn af153_ewma_variance_preserving_diagonal_shrinkage_under_100x_ratio() {
    let t_rows = 120;
    let n = 2;
    let halflife = 30.0;
    let mut state = 0xAF153B04D_u64;
    let mut next_u = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    };
    let bond_scale = 0.02 / 252.0_f64.sqrt();
    let eq_scale = 0.20 / 252.0_f64.sqrt();
    let mut returns = vec![0.0_f64; t_rows * n];
    for t in 0..t_rows {
        let common = next_u();
        let bond_idio = next_u();
        let eq_idio = next_u();
        // Treasury bond (~2% ann vol) vs Equity (~20% ann vol): ~100x variance ratio
        returns[t * n] = bond_scale * (0.4 * common + 0.9 * bond_idio);
        returns[t * n + 1] = eq_scale * (0.4 * common + 0.9 * eq_idio);
    }

    let cov_unshrunk =
        ewma_covariance_pairwise_psd(&returns, t_rows, n, 20, halflife, 0.0).unwrap();
    let cov_shrunk = ewma_covariance_pairwise_psd(&returns, t_rows, n, 20, halflife, 0.10).unwrap();
    let cov_diag = ewma_covariance_pairwise_psd(&returns, t_rows, n, 20, halflife, 1.0).unwrap();

    let var_ratio = cov_unshrunk[3] / cov_unshrunk[0];
    assert!(
        var_ratio > 50.0 && var_ratio < 200.0,
        "expected ~100x variance ratio, got {var_ratio}"
    );
    assert!(
        (cov_shrunk[0] - cov_unshrunk[0]).abs() < 1e-12,
        "bond variance must be preserved: {} vs {}",
        cov_shrunk[0],
        cov_unshrunk[0]
    );
    assert!(
        (cov_shrunk[3] - cov_unshrunk[3]).abs() < 1e-12,
        "equity variance must be preserved: {} vs {}",
        cov_shrunk[3],
        cov_unshrunk[3]
    );
    let expected_off = 0.90 * cov_unshrunk[1];
    assert!(
        (cov_shrunk[1] - expected_off).abs() < 1e-12,
        "off-diagonal should shrink by 0.90: got {}, expected {expected_off}",
        cov_shrunk[1]
    );
    assert_eq!(cov_shrunk[1], cov_shrunk[2]);

    assert!((cov_diag[0] - cov_unshrunk[0]).abs() < 1e-12);
    assert!((cov_diag[3] - cov_unshrunk[3]).abs() < 1e-12);
    assert_eq!(cov_diag[1], 0.0);
    assert_eq!(cov_diag[2], 0.0);
}

#[test]
fn af153_ewma_staggered_listings_invariant_variance_and_symmetric_psd() {
    let t_rows = 120;
    let n = 3;
    let halflife = 30.0;
    let mut state = 0x57A66E2_u64;
    let mut next_f = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 0.04
    };

    let mut ret_all = vec![f64::NAN; t_rows * n];
    let mut ret_asset0 = vec![0.0_f64; t_rows];
    for t in 0..t_rows {
        let mkt = next_f();
        let r0 = 0.5 * mkt + next_f();
        ret_all[t * n] = r0;
        ret_asset0[t] = r0;
        if t >= 60 {
            ret_all[t * n + 1] = 0.6 * mkt + next_f();
        }
        if t >= 90 {
            ret_all[t * n + 2] = -0.4 * mkt + next_f();
        }
    }

    let cov_multi = ewma_covariance_pairwise_psd(&ret_all, t_rows, n, 20, halflife, 0.10).unwrap();
    let cov_single =
        ewma_covariance_pairwise_psd(&ret_asset0, t_rows, 1, 20, halflife, 0.10).unwrap();

    assert!(
        (cov_multi[0] - cov_single[0]).abs() <= 1e-14,
        "mature asset variance must be invariant to pre-listing NaNs: {} vs {}",
        cov_multi[0],
        cov_single[0]
    );
    for i in 0..n {
        for j in 0..n {
            assert_eq!(cov_multi[i * n + j], cov_multi[j * n + i]);
        }
    }
    let mat = nalgebra::DMatrix::from_row_slice(n, n, &cov_multi);
    let eig = mat.symmetric_eigen();
    for &lam in eig.eigenvalues.iter() {
        assert!(
            lam > 0.0,
            "expected strictly positive eigenvalue, got {lam}"
        );
    }

    // Non-PSD staggered pairwise pattern must still project to strictly symmetric PSD.
    let mut non_psd = vec![f64::NAN; 30 * 3];
    for k in 0..10 {
        let x = (k as f64 - 4.5) * 0.01;
        non_psd[k * 3] = x;
        non_psd[k * 3 + 1] = x;
        non_psd[(10 + k) * 3 + 1] = x;
        non_psd[(10 + k) * 3 + 2] = x;
        non_psd[(20 + k) * 3] = x;
        non_psd[(20 + k) * 3 + 2] = -x;
    }
    let cov_psd = ewma_covariance_pairwise_psd(&non_psd, 30, 3, 10, 15.0, 0.0).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(cov_psd[i * 3 + j], cov_psd[j * 3 + i]);
        }
    }
    let eig_psd = nalgebra::DMatrix::from_row_slice(3, 3, &cov_psd).symmetric_eigen();
    for &lam in eig_psd.eigenvalues.iter() {
        assert!(lam > 0.0, "projected eigenvalue must be > 0, got {lam}");
    }
}

#[test]
fn af153_ewma_invalid_parameters_fail_closed() {
    let returns: Vec<f64> = (0..40)
        .map(|i| if i % 2 == 0 { 0.01 } else { -0.01 })
        .collect();

    // Invalid halflife
    assert!(ewma_covariance_pairwise_psd(&returns, 20, 2, 5, 0.0, 0.1).is_err());
    assert!(ewma_covariance_pairwise_psd(&returns, 20, 2, 5, -5.0, 0.1).is_err());
    assert!(ewma_covariance_pairwise_psd(&returns, 20, 2, 5, f64::NAN, 0.1).is_err());
    assert!(ewma_covariance_pairwise_psd(&returns, 20, 2, 5, f64::INFINITY, 0.1).is_err());

    // Invalid diag_shrink
    assert!(ewma_covariance_pairwise_psd(&returns, 20, 2, 5, 20.0, -0.01).is_err());
    assert!(ewma_covariance_pairwise_psd(&returns, 20, 2, 5, 20.0, 1.01).is_err());
    assert!(ewma_covariance_pairwise_psd(&returns, 20, 2, 5, 20.0, f64::NAN).is_err());
    assert!(ewma_covariance_pairwise_psd(&returns, 20, 2, 5, 20.0, f64::INFINITY).is_err());

    // Insufficient observations / bad shape
    assert!(ewma_covariance_pairwise_psd(&returns, 20, 2, 25, 20.0, 0.1).is_err());
    assert!(ewma_covariance_pairwise_psd(&returns, 20, 2, 1, 20.0, 0.1).is_err());
    assert!(ewma_covariance_pairwise_psd(&returns, 20, 0, 5, 20.0, 0.1).is_err());
    assert!(ewma_covariance_pairwise_psd(&returns[..10], 20, 2, 5, 20.0, 0.1).is_err());

    let mut sparse = returns;
    for t in 0..16 {
        sparse[t * 2 + 1] = f64::NAN;
    }
    // Asset 1 has only 4 finite observations (< min_obs=10)
    assert!(ewma_covariance_pairwise_psd(&sparse, 20, 2, 10, 20.0, 0.1).is_err());
}
