//! Symmetric matrix spectral regularization, conditioning, and effective rank (`spectral`; ADR-012).
//!
//! Pure-compute kernels operating on flat row-major square `dim x dim` slices via
//! `so-linalg` (`SymEigSolver` and `CholeskySolver`). Depends strictly on
//! `crate::error::RiskError` and `so-linalg`.

use so_linalg::{CholeskySolver, Mat, Par, SymEigSolver, mat_from_row_major};

use crate::error::RiskError;

#[inline]
fn exact_pow2_scale(v: f64) -> f64 {
    if v >= f64::MIN_POSITIVE {
        f64::from_bits(v.to_bits() & 0x7ff0_0000_0000_0000)
    } else {
        let highest_bit = 63 - v.to_bits().leading_zeros();
        f64::from_bits(1_u64 << highest_bit)
    }
}

/// Power-of-two equilibrated sequential symmetric eigendecomposition returning
/// `(scale, SymEigSolver)` where true eigenvalues equal `scale * solver.eigenvalues()[k]`.
fn sym_eig_seq_scaled(
    matrix: &[f64],
    dim: usize,
    op: &str,
) -> Result<(f64, SymEigSolver), RiskError> {
    let mut max_abs = 0.0_f64;
    for &v in matrix {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let scale = if max_abs > 0.0 && !(1e-150..=1e150).contains(&max_abs) {
        exact_pow2_scale(max_abs)
    } else {
        1.0
    };
    let mat = if scale == 1.0 {
        mat_from_row_major(matrix, dim, dim).map_err(|err| {
            RiskError::ComputationFailed(format!("{op} matrix build failed: {err}"))
        })?
    } else {
        Mat::from_fn(dim, dim, |i, j| matrix[i * dim + j] / scale)
    };
    let eig = SymEigSolver::factor_with_par(mat.as_ref(), Par::Seq).map_err(|err| {
        RiskError::ComputationFailed(format!("{op} eigendecomposition failed: {err}"))
    })?;
    Ok((scale, eig))
}

fn validate_square(matrix: &[f64], dim: usize, op: &str) -> Result<(), RiskError> {
    let expected = dim
        .checked_mul(dim)
        .ok_or_else(|| RiskError::InvalidInput(format!("{op} dimension overflow: dim={dim}")))?;
    if matrix.len() != expected {
        return Err(RiskError::InvalidInput(format!(
            "{op} length {} != dim*dim ({expected})",
            matrix.len()
        )));
    }
    if matrix.iter().any(|v| !v.is_finite()) {
        return Err(RiskError::InvalidInput(format!(
            "{op} matrix contains non-finite entries"
        )));
    }
    Ok(())
}

fn symmetric_avg(a: f64, b: f64) -> f64 {
    let sum = a + b;
    if sum.is_finite() {
        0.5 * sum
    } else {
        0.5 * a + 0.5 * b
    }
}

fn symmetrize_in_place(matrix: &mut [f64], dim: usize) {
    for i in 0..dim {
        for j in (i + 1)..dim {
            let avg = symmetric_avg(matrix[i * dim + j], matrix[j * dim + i]);
            matrix[i * dim + j] = avg;
            matrix[j * dim + i] = avg;
        }
    }
}

fn symmetrized_copy(matrix: &[f64], dim: usize) -> Vec<f64> {
    let mut sym = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        sym[i * dim + i] = matrix[i * dim + i];
        for j in (i + 1)..dim {
            let avg = symmetric_avg(matrix[i * dim + j], matrix[j * dim + i]);
            sym[i * dim + j] = avg;
            sym[j * dim + i] = avg;
        }
    }
    sym
}

/// Project a `dim x dim` row-major symmetric matrix onto the positive semidefinite cone
/// in place by clamping eigenvalues to `eff_floor = (max_eig * rel_floor).max(abs_floor)`.
///
/// Explicitly symmetrizes the matrix as `0.5 * (A + A^T)` prior to eigendecomposition.
/// When `dim >= 2` and every eigenvalue already satisfies `lam >= eff_floor`, preserves
/// the symmetrized matrix without eigenvector reconstruction roundoff.
pub fn project_psd_in_place(
    matrix: &mut [f64],
    dim: usize,
    abs_floor: f64,
    rel_floor: f64,
) -> Result<(), RiskError> {
    validate_square(matrix, dim, "project_psd_in_place")?;
    if !abs_floor.is_finite() || abs_floor < 0.0 {
        return Err(RiskError::InvalidInput(format!(
            "project_psd_in_place requires finite abs_floor >= 0.0, got {abs_floor}"
        )));
    }
    if !rel_floor.is_finite() || rel_floor < 0.0 {
        return Err(RiskError::InvalidInput(format!(
            "project_psd_in_place requires finite rel_floor >= 0.0, got {rel_floor}"
        )));
    }
    if dim == 0 {
        return Ok(());
    }
    if dim == 1 {
        let rel_term = matrix[0] * rel_floor;
        if !rel_term.is_finite() {
            return Err(RiskError::ComputationFailed(
                "project_psd_in_place produced non-finite relative floor".into(),
            ));
        }
        let eff_floor = rel_term.max(abs_floor);
        matrix[0] = matrix[0].max(eff_floor);
        return Ok(());
    }

    symmetrize_in_place(matrix, dim);

    // Fast O(N^3 / 6) Cholesky certificate: if `A - (conservative_floor + margin) * I`
    // is strictly positive definite, then every eigenvalue of `A` already exceeds
    // `eff_floor`, so `SymmetricEigen` is a provable no-op and can be skipped.
    if dim >= 16 {
        let mut gershgorin_max = 0.0_f64;
        for row in matrix.chunks_exact(dim) {
            let row_abs_sum: f64 = row.iter().map(|v| v.abs()).sum();
            gershgorin_max = gershgorin_max.max(row_abs_sum);
        }
        let rel_upper = gershgorin_max * rel_floor;
        if rel_upper.is_finite() {
            let conservative_floor = rel_upper.max(abs_floor);
            let margin = 1e-12 * gershgorin_max.max(1.0);
            let shift = conservative_floor + margin;
            if shift.is_finite()
                && let Ok(mut shifted) = mat_from_row_major(matrix, dim, dim)
            {
                for i in 0..dim {
                    shifted[(i, i)] -= shift;
                }
                if CholeskySolver::factor_with_par(shifted.as_ref(), Par::Seq).is_ok() {
                    return Ok(());
                }
            }
        }
    }

    let (scale, eig) = sym_eig_seq_scaled(matrix, dim, "project_psd_in_place")?;
    let mut min_eig = f64::INFINITY;
    let mut max_eig = f64::NEG_INFINITY;
    for &raw_lam in eig.eigenvalues() {
        let lam = raw_lam * scale;
        if !lam.is_finite() {
            return Err(RiskError::ComputationFailed(
                "project_psd_in_place eigendecomposition produced non-finite eigenvalue".into(),
            ));
        }
        min_eig = min_eig.min(lam);
        max_eig = max_eig.max(lam);
    }
    let rel_term = max_eig * rel_floor;
    if !rel_term.is_finite() {
        return Err(RiskError::ComputationFailed(
            "project_psd_in_place produced non-finite relative floor".into(),
        ));
    }
    let eff_floor = rel_term.max(abs_floor);
    if min_eig >= eff_floor {
        return Ok(());
    }

    // Build row-major scaled eigenvector rows `w[k, i] = sqrt(max(lam_k, eff_floor)) * V[i, k]`
    // so reconstruction `W^T W` executes as contiguous unit-stride FMA updates.
    let vecs = eig.eigenvectors();
    let mut scaled_vecs = vec![0.0_f64; dim * dim];
    for (k, (&raw_lam, row_dst)) in eig
        .eigenvalues()
        .iter()
        .zip(scaled_vecs.chunks_exact_mut(dim))
        .enumerate()
    {
        let root = (raw_lam * scale).max(eff_floor).sqrt();
        for (i, slot) in row_dst.iter_mut().enumerate() {
            *slot = vecs[(i, k)] * root;
        }
    }
    matrix.fill(0.0);
    for w_row in scaled_vecs.chunks_exact(dim) {
        for (i, dst_row) in matrix.chunks_exact_mut(dim).enumerate() {
            let wi = w_row[i];
            for (dst, &wj) in dst_row[i..dim].iter_mut().zip(&w_row[i..dim]) {
                *dst += wi * wj;
            }
        }
    }
    for i in 0..dim {
        if !matrix[i * dim + i].is_finite() {
            return Err(RiskError::ComputationFailed(
                "project_psd_in_place reconstruction produced non-finite entry".into(),
            ));
        }
        for j in (i + 1)..dim {
            let val = matrix[i * dim + j];
            if !val.is_finite() {
                return Err(RiskError::ComputationFailed(
                    "project_psd_in_place reconstruction produced non-finite entry".into(),
                ));
            }
            matrix[j * dim + i] = val;
        }
    }
    Ok(())
}

/// Compute the spectral 2-norm condition number `max_i |lam_i| / min_i |lam_i|` of a
/// `dim x dim` row-major symmetric matrix.
///
/// Returns `Ok(None)` when `dim == 0`, the matrix is identically zero, or `min_i |lam_i| < 1e-300`.
pub fn condition_number(matrix: &[f64], dim: usize) -> Result<Option<f64>, RiskError> {
    validate_square(matrix, dim, "condition_number")?;
    if dim == 0 {
        return Ok(None);
    }
    if dim == 1 {
        return Ok((matrix[0].abs() >= 1e-300).then_some(1.0));
    }

    let sym = symmetrized_copy(matrix, dim);
    let (scale, eig) = sym_eig_seq_scaled(&sym, dim, "condition_number")?;
    let mut max_abs = 0.0_f64;
    let mut min_abs = f64::INFINITY;
    for &raw_lam in eig.eigenvalues() {
        let lam = raw_lam * scale;
        if !lam.is_finite() {
            return Err(RiskError::ComputationFailed(
                "condition_number eigendecomposition produced non-finite eigenvalue".into(),
            ));
        }
        let abs_lam = lam.abs();
        max_abs = max_abs.max(abs_lam);
        min_abs = min_abs.min(abs_lam);
    }
    if min_abs < 1e-300 || max_abs <= 0.0 {
        return Ok(None);
    }
    let ratio = max_abs / min_abs;
    Ok(ratio.is_finite().then_some(ratio))
}

/// Apply variance-preserving off-diagonal shrinkage in place on a `dim x dim` row-major matrix:
/// diagonal entries are preserved identically; off-diagonal entries are multiplied by `1.0 - intensity`.
pub fn shrink_off_diagonal(
    matrix: &mut [f64],
    dim: usize,
    intensity: f64,
) -> Result<(), RiskError> {
    validate_square(matrix, dim, "shrink_off_diagonal")?;
    if !intensity.is_finite() || !(0.0..=1.0).contains(&intensity) {
        return Err(RiskError::InvalidInput(format!(
            "shrink_off_diagonal requires finite intensity in [0.0, 1.0], got {intensity}"
        )));
    }
    if dim <= 1 || intensity == 0.0 {
        return Ok(());
    }
    let scale = 1.0 - intensity;
    for i in 0..dim {
        for j in 0..dim {
            if i != j {
                let slot = &mut matrix[i * dim + j];
                *slot = if intensity == 1.0 { 0.0 } else { *slot * scale };
            }
        }
    }
    Ok(())
}

/// Compute the eigenvalue participation ratio (effective rank / effective number of independent bets)
/// of a `dim x dim` row-major symmetric correlation or covariance matrix:
/// `N_eff = (sum_i max(lam_i, 0))^2 / sum_i max(lam_i, 0)^2`, clamped to `[1.0, dim]` for `dim >= 1`.
pub fn effective_rank_eigen(matrix: &[f64], dim: usize) -> Result<f64, RiskError> {
    validate_square(matrix, dim, "effective_rank_eigen")?;
    if dim == 0 {
        return Ok(0.0);
    }
    if dim == 1 {
        return Ok(1.0);
    }

    let sym = symmetrized_copy(matrix, dim);
    let (_scale, eig) = sym_eig_seq_scaled(&sym, dim, "effective_rank_eigen")?;
    let mut max_pos = 0.0_f64;
    for &lam in eig.eigenvalues() {
        if !lam.is_finite() {
            return Err(RiskError::ComputationFailed(
                "effective_rank_eigen eigendecomposition produced non-finite eigenvalue".into(),
            ));
        }
        if lam > max_pos {
            max_pos = lam;
        }
    }
    if max_pos <= 0.0 {
        return Ok(1.0);
    }

    let mut sum_u = 0.0_f64;
    let mut sum_u2 = 0.0_f64;
    for &lam in eig.eigenvalues() {
        if lam > 0.0 {
            let u = lam / max_pos;
            sum_u += u;
            sum_u2 += u * u;
        }
    }
    if sum_u2 > 0.0 && sum_u.is_finite() && sum_u2.is_finite() {
        Ok(((sum_u * sum_u) / sum_u2).clamp(1.0, dim as f64))
    } else {
        Ok(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_psd_handles_indefinite_asymmetric_fast_path_and_edge_dims() {
        // Empty and 1x1 edge cases.
        let mut empty = Vec::new();
        project_psd_in_place(&mut empty, 0, 1e-12, 0.0).unwrap();

        let mut one = vec![-0.5];
        project_psd_in_place(&mut one, 1, 1e-6, 1e-12).unwrap();
        assert_eq!(one[0], 1e-6);

        let mut one_pd = vec![2.0];
        project_psd_in_place(&mut one_pd, 1, 1e-6, 1e-3).unwrap();
        assert_eq!(one_pd[0], 2.0);

        // Already-PD slightly asymmetric matrix: fast path preserves exact symmetrized entries.
        let mut pd = vec![2.0, 0.4, 0.6, 3.0];
        project_psd_in_place(&mut pd, 2, 1e-12, 1e-12).unwrap();
        assert_eq!(pd, vec![2.0, 0.5, 0.5, 3.0]);

        // Indefinite 3x3 matrix with correlations (+1, +1, -1) -> raw eigenvalue -1.
        let mut indef = vec![1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0];
        let floor = 1e-4;
        project_psd_in_place(&mut indef, 3, floor, 0.0).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(indef[i * 3 + j], indef[j * 3 + i], "bitwise symmetry");
            }
        }
        let eig = SymEigSolver::factor_with_par(
            mat_from_row_major(&indef, 3, 3).unwrap().as_ref(),
            Par::Seq,
        )
        .unwrap();
        let min_lam = eig
            .eigenvalues()
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_lam >= floor - 1e-12,
            "min eigenvalue {min_lam} < floor {floor}"
        );

        // Relative floor dominates when max_eig * rel_floor > abs_floor.
        let mut rel = vec![100.0, 0.0, 0.0, 0.0];
        project_psd_in_place(&mut rel, 2, 1e-12, 1e-2).unwrap();
        assert!((rel[0] - 100.0).abs() <= 1e-12);
        assert!((rel[3] - 1.0).abs() <= 1e-12);

        // Invalid inputs rejected.
        assert!(project_psd_in_place(&mut [1.0, 2.0], 2, 0.0, 0.0).is_err());
        assert!(project_psd_in_place(&mut [f64::NAN], 1, 0.0, 0.0).is_err());
        assert!(project_psd_in_place(&mut [1.0], 1, -1.0, 0.0).is_err());
        assert!(project_psd_in_place(&mut [1.0], 1, 0.0, f64::NAN).is_err());
    }

    #[test]
    fn condition_number_matches_analytical_spectrum_and_singular_none() {
        assert_eq!(condition_number(&[], 0).unwrap(), None);
        assert_eq!(condition_number(&[0.0], 1).unwrap(), None);
        assert_eq!(condition_number(&[0.05], 1).unwrap(), Some(1.0));

        // Diagonal matrix with eigenvalues 10 and 0.5 -> kappa = 20.
        let diag = [10.0, 0.0, 0.0, 0.5];
        let cond = condition_number(&diag, 2).unwrap().unwrap();
        assert!((cond - 20.0).abs() <= 1e-12);

        // Singular rank-1 matrix -> None.
        let singular = [1.0, 1.0, 1.0, 1.0];
        assert_eq!(condition_number(&singular, 2).unwrap(), None);

        // Zero matrix -> None.
        assert_eq!(condition_number(&[0.0; 9], 3).unwrap(), None);

        // Non-finite / shape mismatch -> Err.
        assert!(condition_number(&[1.0, f64::INFINITY, 0.0, 1.0], 2).is_err());
        assert!(condition_number(&[1.0, 0.0, 0.0], 2).is_err());
    }

    #[test]
    fn shrink_off_diagonal_preserves_diagonal_and_validates_intensity() {
        let orig = [0.04, 0.02, -0.01, 0.02, 0.09, 0.03, -0.01, 0.03, 0.16];

        // intensity == 0.0 is a bitwise identity.
        let mut m0 = orig;
        shrink_off_diagonal(&mut m0, 3, 0.0).unwrap();
        assert_eq!(m0, orig);

        // intensity == 0.25 scales off-diagonals by 0.75, diagonals bitwise unchanged.
        let mut m25 = orig;
        shrink_off_diagonal(&mut m25, 3, 0.25).unwrap();
        for i in 0..3 {
            assert_eq!(m25[i * 3 + i].to_bits(), orig[i * 3 + i].to_bits());
            for j in 0..3 {
                if i != j {
                    assert!((m25[i * 3 + j] - 0.75 * orig[i * 3 + j]).abs() <= 1e-15);
                }
            }
        }

        // intensity == 1.0 zeroes off-diagonals cleanly (+0.0, no -0.0).
        let mut m1 = orig;
        shrink_off_diagonal(&mut m1, 3, 1.0).unwrap();
        for i in 0..3 {
            assert_eq!(m1[i * 3 + i].to_bits(), orig[i * 3 + i].to_bits());
            for j in 0..3 {
                if i != j {
                    assert_eq!(m1[i * 3 + j].to_bits(), 0.0_f64.to_bits());
                }
            }
        }

        // Invalid intensity / shape rejected.
        assert!(shrink_off_diagonal(&mut m1, 3, -0.01).is_err());
        assert!(shrink_off_diagonal(&mut m1, 3, 1.01).is_err());
        assert!(shrink_off_diagonal(&mut m1, 3, f64::NAN).is_err());
        assert!(shrink_off_diagonal(&mut [1.0, 2.0], 2, 0.5).is_err());
    }

    #[test]
    fn effective_rank_eigen_matches_analytical_anchors_and_equicorrelated_formula() {
        assert_eq!(effective_rank_eigen(&[], 0).unwrap(), 0.0);
        assert_eq!(effective_rank_eigen(&[1.0], 1).unwrap(), 1.0);
        assert_eq!(effective_rank_eigen(&[0.0; 4], 2).unwrap(), 1.0);

        // Identity I_k -> exact k.
        let k = 5;
        let mut eye = vec![0.0; k * k];
        for i in 0..k {
            eye[i * k + i] = 1.0;
        }
        assert!((effective_rank_eigen(&eye, k).unwrap() - k as f64).abs() <= 1e-12);

        // Rank-1 all-ones matrix -> exact 1.0.
        let ones = vec![1.0; k * k];
        assert!((effective_rank_eigen(&ones, k).unwrap() - 1.0).abs() <= 1e-12);

        // Equicorrelated C(rho) -> exact closed form k / (1 + (k - 1) * rho^2).
        for rho in [0.0, 0.25, 0.5, 0.85, 1.0] {
            let mut c = vec![rho; k * k];
            for i in 0..k {
                c[i * k + i] = 1.0;
            }
            let expected = (k as f64) / (1.0 + ((k - 1) as f64) * rho * rho);
            let actual = effective_rank_eigen(&c, k).unwrap();
            assert!(
                (actual - expected).abs() <= 1e-12,
                "rho={rho}: actual={actual}, expected={expected}"
            );

            // Scale invariance under huge/tiny scalar factors.
            let scaled_huge: Vec<f64> = c.iter().map(|v| v * 1e160).collect();
            let scaled_tiny: Vec<f64> = c.iter().map(|v| v * 1e-160).collect();
            assert!((effective_rank_eigen(&scaled_huge, k).unwrap() - expected).abs() <= 1e-11);
            assert!((effective_rank_eigen(&scaled_tiny, k).unwrap() - expected).abs() <= 1e-11);
        }

        // Invalid inputs rejected.
        assert!(effective_rank_eigen(&[1.0, f64::NAN, 0.0, 1.0], 2).is_err());
        assert!(effective_rank_eigen(&[1.0, 0.0], 2).is_err());
    }
}
