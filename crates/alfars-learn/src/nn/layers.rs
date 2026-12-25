//! Differentiable orthogonal subspace projection layer (`P_t = I - Q_t Q_t^T`) in Burn `0.22.1`.

use burn::tensor::Tensor;

/// Stateless self-adjoint idempotent orthogonal subspace projection (`P_t = I - Q_t Q_t^T`).
///
/// Precomputed orthonormal bases `Q_t` (obtained via rank-revealing thin SVD in `f64` outside
/// the training loop) are zero-padded to `(T, N, R)` so batched projection executes in a single
/// differentiable `matmul` preserving `Q_pad Q_pad^T == Q_t Q_t^T` identically.
#[derive(Debug, Clone, Copy, Default)]
pub struct SubspaceProjectionLayer;

impl SubspaceProjectionLayer {
    /// Project a masked `(T, N)` matrix: `W_p = (W_m - (W_m Q) Q^T) * M`, where `W_m = W_raw * M`.
    #[must_use]
    pub fn project_dense_masked(
        w_raw: Tensor<2>,
        q_basis: Option<&Tensor<3>>,
        mask: &Tensor<2>,
    ) -> Tensor<2> {
        let w_m = w_raw.mul(mask.clone());
        let Some(q) = q_basis else {
            return w_m;
        };
        let [t, n, r] = q.dims();
        if r == 0 {
            return w_m;
        }
        // w_m_row: [T, 1, N], q: [T, N, R] -> coef: [T, 1, R] -> recon: [T, 1, N]
        let w_row = w_m.clone().reshape([t, 1, n]);
        let coef = w_row.matmul(q.clone());
        let recon = coef.matmul(q.clone().swap_dims(1, 2)).reshape([t, n]);
        w_m.sub(recon).mul(mask.clone())
    }

    /// Project a batched `(T, N, D)` tensor along the asset axis `N` per date `t`.
    #[must_use]
    pub fn project_batched_3d(
        x_raw: Tensor<3>,
        q_basis: Option<&Tensor<3>>,
        mask: &Tensor<2>,
    ) -> Tensor<3> {
        let [t, n, _d] = x_raw.dims();
        let m3 = mask.clone().reshape([t, n, 1]);
        let x_m = x_raw.mul(m3.clone());
        let Some(q) = q_basis else {
            return x_m;
        };
        let [_, _, r] = q.dims();
        if r == 0 {
            return x_m;
        }
        // q^T: [T, R, N], x_m: [T, N, D] -> qt_x: [T, R, D] -> recon: [T, N, D]
        let qt_x = q.clone().swap_dims(1, 2).matmul(x_m.clone());
        let recon = q.clone().matmul(qt_x);
        x_m.sub(recon).mul(m3)
    }

    /// Project a single-date packed `(n_t, D)` matrix against its `(n_t, r_t)` orthonormal basis `Q_t`.
    #[must_use]
    #[allow(
        dead_code,
        reason = "internal helper retained for packed single-date projection tests"
    )]
    pub(crate) fn project_packed_2d(x: Tensor<2>, q_t: &Tensor<2>) -> Tensor<2> {
        let [_, r] = q_t.dims();
        if r == 0 {
            return x;
        }
        let qt_x = q_t.clone().swap_dims(0, 1).matmul(x.clone());
        let recon = q_t.clone().matmul(qt_x);
        x.sub(recon)
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{DType, Device, Tensor, TensorCreationOptions, TensorData};

    use super::*;
    use crate::nn::panel::orthonormal_basis_svd_f64;

    #[test]
    fn rank_deficient_basis_matrix_svd_projects_idempotently_and_passes_two_tier_grad_check() {
        // Rank-deficient basis: intercept (all 1s) + 2 exhaustive group dummies (sum = intercept!)
        // True rank = 2 (not 3). Rank-revealing thin SVD must discard the 3rd singular direction cleanly.
        let n = 6usize;
        let raw_a: Vec<f64> = vec![
            1.0, 1.0, 0.0, //
            1.0, 1.0, 0.0, //
            1.0, 1.0, 0.0, //
            1.0, 0.0, 1.0, //
            1.0, 0.0, 1.0, //
            1.0, 0.0, 1.0, //
        ];
        let (q_vec, rank) = orthonormal_basis_svd_f64(&raw_a, n, 3).unwrap();
        assert_eq!(rank, 2);

        let dev = Device::flex().autodiff();
        let opt64 = TensorCreationOptions::new(dev.clone()).with_dtype(DType::F64);
        let opt32 = TensorCreationOptions::new(dev.clone()).with_dtype(DType::F32);

        let w_vals = vec![0.4, -1.2, 0.7, 0.3, -0.5, 1.1];
        let target_vals = vec![0.2, 0.5, -0.3, 0.8, -0.1, 0.4];
        let mask_vals = vec![1.0; n];

        let q64 =
            Tensor::<3>::from_data(TensorData::new(q_vec.clone(), [1, n, rank]), opt64.clone());
        let m64 = Tensor::<2>::from_data(TensorData::new(mask_vals.clone(), [1, n]), opt64.clone());
        let t64 =
            Tensor::<2>::from_data(TensorData::new(target_vals.clone(), [1, n]), opt64.clone());

        // Forward idempotence & exact orthogonality (P^2 w == P w, A^T P w == 0)
        let w_t = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [1, n]), opt64.clone());
        let wp1 = SubspaceProjectionLayer::project_dense_masked(w_t, Some(&q64), &m64);
        let wp2 = SubspaceProjectionLayer::project_dense_masked(wp1.clone(), Some(&q64), &m64);
        let wp1_v: Vec<f64> = wp1.into_data().try_to_vec().unwrap();
        let wp2_v: Vec<f64> = wp2.into_data().try_to_vec().unwrap();
        for (a, b) in wp1_v.iter().zip(&wp2_v) {
            assert!((a - b).abs() < 1e-13);
        }
        // Group sums must both be 0 (orthogonal to intercept + exhaustive group dummies)
        assert!(wp1_v[0..3].iter().sum::<f64>().abs() < 1e-13);
        assert!(wp1_v[3..6].iter().sum::<f64>().abs() < 1e-13);

        // Tier 1: f64 exact central FD check < 1e-10
        let eval_f64 = |wv: &[f64]| -> f64 {
            let wt = Tensor::<2>::from_data(TensorData::new(wv.to_vec(), [1, n]), opt64.clone());
            let wp = SubspaceProjectionLayer::project_dense_masked(wt, Some(&q64), &m64);
            let loss = wp.mul(t64.clone()).powi_scalar(2).sum();
            loss.into_data().try_to_vec::<f64>().unwrap()[0]
        };
        let w_leaf = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [1, n]), opt64.clone())
            .require_grad();
        let wp = SubspaceProjectionLayer::project_dense_masked(w_leaf.clone(), Some(&q64), &m64);
        let loss = wp.mul(t64.clone()).powi_scalar(2).sum();
        let grads = loss.backward();
        let g64: Vec<f64> = w_leaf
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_to_vec()
            .unwrap();

        let h = 3e-6;
        let mut max_rel_f64 = 0.0_f64;
        for i in 0..n {
            let mut wp_hi = w_vals.clone();
            let mut wp_lo = w_vals.clone();
            wp_hi[i] += h;
            wp_lo[i] -= h;
            let fd = (eval_f64(&wp_hi) - eval_f64(&wp_lo)) / (2.0 * h);
            let denom = 1.0_f64.max(fd.abs()).max(g64[i].abs());
            max_rel_f64 = max_rel_f64.max((g64[i] - fd).abs() / denom);
        }
        assert!(
            max_rel_f64 < 1e-10,
            "Tier-1 f64 FD check failed: max_rel={max_rel_f64}"
        );

        // Tier 2: f32 autodiff vs certified f64 autodiff < 1e-6
        let q32 = Tensor::<3>::from_data(
            TensorData::new(
                q_vec.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                [1, n, rank],
            ),
            opt32.clone(),
        );
        let m32 = Tensor::<2>::from_data(
            TensorData::new(
                mask_vals.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                [1, n],
            ),
            opt32.clone(),
        );
        let t32 = Tensor::<2>::from_data(
            TensorData::new(
                target_vals.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                [1, n],
            ),
            opt32.clone(),
        );
        let w32 = Tensor::<2>::from_data(
            TensorData::new(w_vals.iter().map(|&v| v as f32).collect::<Vec<_>>(), [1, n]),
            opt32,
        )
        .require_grad();
        let wp32 = SubspaceProjectionLayer::project_dense_masked(w32.clone(), Some(&q32), &m32);
        let l32 = wp32.mul(t32).powi_scalar(2).sum();
        let grads32 = l32.backward();
        let g32: Vec<f32> = w32
            .grad(&grads32)
            .unwrap()
            .into_data()
            .try_to_vec()
            .unwrap();

        let g64_inf = g64.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
        let max_diff_32 = g32
            .iter()
            .zip(&g64)
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0_f64, f64::max)
            / g64_inf;
        assert!(
            max_diff_32 < 1e-6,
            "Tier-2 f32 vs f64 autodiff parity failed: rel_inf={max_diff_32}"
        );
    }
}
