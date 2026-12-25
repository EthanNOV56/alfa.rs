//! Differentiable Burn `0.22.1` (`burn-flex`) loss functions strictly obeying the universal
//! interior-sqrt smoothness rule `(sq_sum + eps).sqrt()` and mask-outside-sqrt rule.

use burn::tensor::{Tensor, TensorCreationOptions};

use crate::nn::layers::SubspaceProjectionLayer;

/// Masked mean squared error over active cells `(T, N)`.
#[must_use]
pub fn mse_loss_masked(preds: Tensor<2>, targets: &Tensor<2>, mask: &Tensor<2>) -> Tensor<1> {
    let diff = preds.sub(targets.clone()).mul(mask.clone());
    let m_act = mask.clone().sum().clamp_min(1.0);
    diff.powi_scalar(2).sum().div(m_act)
}

/// Masked smooth Huber loss with threshold `delta > 0`.
#[must_use]
pub fn huber_loss_masked(
    preds: Tensor<2>,
    targets: &Tensor<2>,
    mask: &Tensor<2>,
    delta: f64,
) -> Tensor<1> {
    let diff = preds.sub(targets.clone()).mul(mask.clone());
    let abs_d = diff.clone().abs();
    let quad = diff.powi_scalar(2).mul_scalar(0.5);
    let lin = abs_d
        .clone()
        .mul_scalar(delta)
        .sub_scalar(0.5 * delta * delta);
    let is_small = abs_d.lower_equal_elem(delta);
    let elem = lin.mask_where(is_small, quad).mul(mask.clone());
    let m_act = mask.clone().sum().clamp_min(1.0);
    elem.sum().div(m_act)
}

/// Compute the core moment-condition pricing error `mean_d ( (1/T) sum_t (1 - F_t) P_{t,d} )^2`
/// along with the projected weights `w_p` for L2 regularization.
#[allow(
    clippy::too_many_arguments,
    reason = "moment minimax kernel takes explicit SDF weights, adversary outputs, returns, basis, mask, and numerical hyperparameters"
)]
fn moment_minimax_core(
    w_raw: Tensor<2>,
    g_raw: Tensor<3>,
    returns: &Tensor<2>,
    q_basis: Option<&Tensor<3>>,
    mask: &Tensor<2>,
    scale_norm: bool,
    hj_gamma: f64,
    eps: f64,
) -> (Tensor<1>, Tensor<2>) {
    let [t, n, d] = g_raw.dims();
    let w_p = SubspaceProjectionLayer::project_dense_masked(w_raw, q_basis, mask);
    let g_tanh = g_raw.tanh();
    let g_p = SubspaceProjectionLayer::project_batched_3d(g_tanh, q_basis, mask);

    let (u_w, u_g) = if scale_norm {
        // Interior-sqrt rule: NEVER `.sqrt() + eps`!
        let w_norm = w_p.clone().powi_scalar(2).sum_dim(1).add_scalar(eps).sqrt();
        let g_norm = g_p.clone().powi_scalar(2).sum_dim(1).add_scalar(eps).sqrt();
        (w_p.clone().div(w_norm), g_p.div(g_norm))
    } else {
        (w_p.clone(), g_p)
    };

    // F_t = hj_gamma * (u_w_t . R_t) -> [T, 1]
    let f_t = u_w.mul(returns.clone()).sum_dim(1).mul_scalar(hj_gamma);
    let sdf = f_t.neg().add_scalar(1.0); // [T, 1]

    // P_{t,d} = sum_i u_g_{t,i,d} * R_{t,i} -> [T, D]
    let r_3d = returns.clone().reshape([t, n, 1]);
    let p_td = u_g.mul(r_3d).sum_dim(1).reshape([t, d]);

    // e_d = (1/T) sum_t (1 - F_t) P_{t,d} -> [1, D]
    let e_d = sdf.mul(p_td).mean_dim(0);
    let moment_sq = e_d.powi_scalar(2).mean();
    (moment_sq, w_p)
}

/// SDF-step minimax loss: `mean_d(e_d^2) + (l2_weight / max(M_act, 1)) * ||w_p||_2^2`.
///
/// Pass `g_raw.detach()` on the SDF optimization step so gradients update only the SDF network.
#[allow(
    clippy::too_many_arguments,
    reason = "moment minimax SDF loss takes explicit SDF weights, detached adversary outputs, returns, basis, mask, and loss hyperparameters"
)]
#[must_use]
pub fn moment_minimax_loss(
    w_raw: Tensor<2>,
    g_raw: Tensor<3>,
    returns: &Tensor<2>,
    q_basis: Option<&Tensor<3>>,
    mask: &Tensor<2>,
    scale_norm: bool,
    hj_gamma: f64,
    eps: f64,
    l2_weight: f64,
) -> Tensor<1> {
    let (moment_sq, w_p) = moment_minimax_core(
        w_raw, g_raw, returns, q_basis, mask, scale_norm, hj_gamma, eps,
    );
    let m_act = mask.clone().sum().clamp_min(1.0);
    let l2_pen = w_p.powi_scalar(2).sum().div(m_act).mul_scalar(l2_weight);
    moment_sq.add(l2_pen)
}

/// Adversary-step minimax loss: `-mean_d(e_d^2)` evaluated with `w_raw.detach()`.
///
/// Minimizing `-mean_d(e_d^2)` via standard `AdamW` ensures decoupled weight decay shrinks
/// adversary parameters toward `0` while ascending the moment pricing error!
#[allow(
    clippy::too_many_arguments,
    reason = "moment minimax adversary loss takes explicit detached SDF weights, adversary outputs, returns, basis, mask, and scaling parameters"
)]
#[must_use]
pub fn moment_minimax_adv_loss(
    w_raw_detached: Tensor<2>,
    g_raw: Tensor<3>,
    returns: &Tensor<2>,
    q_basis: Option<&Tensor<3>>,
    mask: &Tensor<2>,
    scale_norm: bool,
    hj_gamma: f64,
    eps: f64,
) -> Tensor<1> {
    let (moment_sq, _w_p) = moment_minimax_core(
        w_raw_detached.detach(),
        g_raw,
        returns,
        q_basis,
        mask,
        scale_norm,
        hj_gamma,
        eps,
    );
    moment_sq.neg()
}

/// Projected Sharpe ratio maximization with consecutive-period overlap smooth turnover and L2 penalty.
#[allow(
    clippy::too_many_arguments,
    reason = "projected Sharpe turnover loss takes explicit raw weights, returns, basis, mask, and penalty hyperparameters"
)]
#[must_use]
pub fn projected_sharpe_turnover_loss(
    w_raw: Tensor<2>,
    returns: &Tensor<2>,
    q_basis: Option<&Tensor<3>>,
    mask: &Tensor<2>,
    turnover_weight: f64,
    l2_weight: f64,
    eps: f64,
) -> Tensor<1> {
    let [t, n] = w_raw.dims();
    let w_p = SubspaceProjectionLayer::project_dense_masked(w_raw, q_basis, mask);
    let w_norm = w_p.clone().powi_scalar(2).sum_dim(1).add_scalar(eps).sqrt();
    let u_w = w_p.clone().div(w_norm);

    let f_t = u_w.clone().mul(returns.clone()).sum_dim(1).reshape([t]);
    let mu_f = f_t.clone().mean();
    let var_f = f_t.sub(mu_f.clone()).powi_scalar(2).mean();
    let sigma_f = var_f.add_scalar(eps).sqrt();
    let neg_sharpe = mu_f.div(sigma_f).neg();

    let to_pen = if t >= 2 && turnover_weight > 0.0 {
        let u_curr = u_w.clone().slice([1..t, 0..n]);
        let u_prev = u_w.slice([0..(t - 1), 0..n]);
        let m_curr = mask.clone().slice([1..t, 0..n]);
        let m_prev = mask.clone().slice([0..(t - 1), 0..n]);
        let overlap = m_curr.mul(m_prev);
        let du = u_curr.sub(u_prev).mul(overlap);
        let scale = turnover_weight / (2.0 * ((t - 1) as f64));
        du.powi_scalar(2).sum().mul_scalar(scale)
    } else {
        let opt = TensorCreationOptions::new(w_p.device()).with_dtype(w_p.dtype());
        Tensor::<1>::zeros([1], opt)
    };

    let m_act = mask.clone().sum().clamp_min(1.0);
    let l2_pen = w_p.powi_scalar(2).sum().div(m_act).mul_scalar(l2_weight);
    neg_sharpe.add(to_pen).add(l2_pen)
}

/// Net-of-cost Sharpe ratio loss obeying the strict mask-outside-sqrt rule:
/// - `a_{t,i} = M_{t,i} * sqrt(W_{s,t,i}^2 + eps_s^2)`
/// - `W_{t,i} = W_{s,t,i} / (sum_j a_{t,j} + 1e-12)`
/// - `TC_t = c_to * sum_i max(M_t, M_{t-1}) * sqrt((W_t - W_{t-1})^2 + eps_s^2)`
/// - `SC_t = (c_sh / 2) * sum_i M_{t,i} * (sqrt(W_{t,i}^2 + eps_s^2) - W_{t,i})`
/// - `r_t = sum_i W_{t,i} R_{t,i} - TC_t - SC_t`
/// - `L = -mu_r / sqrt(mean((r_t - mu_r)^2) + 1e-8)`
#[allow(
    clippy::too_many_arguments,
    reason = "net Sharpe turnover loss takes explicit raw weights, returns, basis, mask, turnover cost, short cost, and smoothing epsilon"
)]
#[must_use]
pub fn net_sharpe_turnover_loss(
    w_raw: Tensor<2>,
    returns: &Tensor<2>,
    q_basis: Option<&Tensor<3>>,
    mask: &Tensor<2>,
    turnover_cost: f64,
    short_cost: f64,
    smooth_eps: f64,
) -> Tensor<1> {
    let [t, n] = w_raw.dims();
    let eps2 = smooth_eps * smooth_eps;
    let w_s = SubspaceProjectionLayer::project_dense_masked(w_raw, q_basis, mask);

    // Mask-Outside-Sqrt Rule: inactive cells contribute EXACTLY 0.0 (not eps_s)
    let a = mask
        .clone()
        .mul(w_s.clone().powi_scalar(2).add_scalar(eps2).sqrt());
    let denom = a.sum_dim(1).add_scalar(1e-12);
    let w = w_s.div(denom);

    let opt = TensorCreationOptions::new(w.device()).with_dtype(w.dtype());
    let zero_row = Tensor::<2>::zeros([1, n], opt);
    let (w_prev, m_prev) = if t > 1 {
        (
            Tensor::cat(
                vec![zero_row.clone(), w.clone().slice([0..(t - 1), 0..n])],
                0,
            ),
            Tensor::cat(vec![zero_row, mask.clone().slice([0..(t - 1), 0..n])], 0),
        )
    } else {
        (zero_row.clone(), zero_row)
    };

    let dw = w.clone().sub(w_prev);
    let u_mask = mask.clone().max_pair(m_prev);
    let tc = u_mask
        .mul(dw.powi_scalar(2).add_scalar(eps2).sqrt())
        .sum_dim(1)
        .mul_scalar(turnover_cost);
    let sc = mask
        .clone()
        .mul(
            w.clone()
                .powi_scalar(2)
                .add_scalar(eps2)
                .sqrt()
                .sub(w.clone()),
        )
        .sum_dim(1)
        .mul_scalar(0.5 * short_cost);

    let r_t = w
        .mul(returns.clone())
        .sum_dim(1)
        .sub(tc)
        .sub(sc)
        .reshape([t]);
    let mu_r = r_t.clone().mean();
    let var_r = r_t.sub(mu_r.clone()).powi_scalar(2).mean();
    let sigma_r = var_r.add_scalar(1e-8).sqrt();
    mu_r.div(sigma_r).neg()
}

#[cfg(test)]
mod tests {
    use burn::tensor::{DType, Device, Tensor, TensorCreationOptions, TensorData};

    use super::*;
    use crate::nn::panel::orthonormal_basis_svd_f64;

    struct Fixture {
        t: usize,
        n: usize,
        d: usize,
        r: usize,
        w: Vec<f64>,
        g: Vec<f64>,
        ret: Vec<f64>,
        mask: Vec<f64>,
        q: Vec<f64>,
    }

    fn make_fixture(zero_w_row: bool) -> Fixture {
        let (t, n, d) = (4usize, 5usize, 3usize);
        // Include inactive cells on dates 0 and 2 so mask-outside-sqrt & overlap pairs are exercised
        let mask = vec![
            1.0, 1.0, 1.0, 1.0, 0.0, //
            1.0, 1.0, 1.0, 1.0, 1.0, //
            1.0, 0.0, 1.0, 1.0, 1.0, //
            1.0, 1.0, 1.0, 1.0, 1.0, //
        ];
        let mut w = Vec::with_capacity(t * n);
        let mut ret = Vec::with_capacity(t * n);
        for ti in 0..t {
            for ni in 0..n {
                let idx = ti * n + ni;
                let wv = if zero_w_row && ti == 1 {
                    0.0
                } else {
                    let alt = if (ni + ti) % 2 == 0 { 1.1 } else { -1.1 };
                    alt + 0.6 * ((idx as f64) * 0.91 - 0.5).sin()
                };
                w.push(wv);
                ret.push(0.12 * ((idx as f64) * 1.1 + 0.4).cos() + 0.05 * ((ti as f64) - 1.5));
            }
        }
        let mut g = Vec::with_capacity(t * n * d);
        for k in 0..(t * n * d) {
            g.push(0.4 * ((k as f64) * 0.53 + 0.2).sin());
        }
        // Build intercept + 1 continuous exposure basis per date via SVD in f64
        let r = 2usize;
        let mut q = vec![0.0; t * n * r];
        for ti in 0..t {
            let active: Vec<usize> = (0..n).filter(|&ni| mask[ti * n + ni] > 0.5).collect();
            let mut a_t = Vec::with_capacity(active.len() * 2);
            for &ni in &active {
                a_t.push(1.0);
                a_t.push((ni as f64) - 2.0);
            }
            let (q_t, rank) = orthonormal_basis_svd_f64(&a_t, active.len(), 2).unwrap();
            for (row_i, &ni) in active.iter().enumerate() {
                for c in 0..rank {
                    q[(ti * n + ni) * r + c] = q_t[row_i * rank + c];
                }
            }
        }
        Fixture {
            t,
            n,
            d,
            r,
            w,
            g,
            ret,
            mask,
            q,
        }
    }

    fn verify_two_tier_grad_w<F64, F32>(
        f: &Fixture,
        label: &str,
        h64: f64,
        tol64: f64,
        check_f32_fd: bool,
        eval_64: F64,
        eval_32: F32,
    ) where
        F64: Fn(Tensor<2>) -> Tensor<1>,
        F32: Fn(Tensor<2>) -> Tensor<1>,
    {
        let dev = Device::flex().autodiff();
        let opt64 = TensorCreationOptions::new(dev.clone()).with_dtype(DType::F64);
        let opt32 = TensorCreationOptions::new(dev).with_dtype(DType::F32);

        // Tier 1: f64 autodiff vs central FD
        let w_leaf =
            Tensor::<2>::from_data(TensorData::new(f.w.clone(), [f.t, f.n]), opt64.clone())
                .require_grad();
        let loss64 = eval_64(w_leaf.clone());
        let grads64 = loss64.backward();
        let g64: Vec<f64> = w_leaf
            .grad(&grads64)
            .unwrap()
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(
            g64.iter().all(|v| v.is_finite()),
            "{label}: f64 gradient contains non-finite value"
        );

        let mut max_rel_64 = 0.0_f64;
        for idx in 0..(f.t * f.n) {
            let mut w_hi = f.w.clone();
            let mut w_lo = f.w.clone();
            w_hi[idx] += h64;
            w_lo[idx] -= h64;
            let l_hi = eval_64(Tensor::<2>::from_data(
                TensorData::new(w_hi, [f.t, f.n]),
                opt64.clone(),
            ))
            .into_data()
            .try_to_vec::<f64>()
            .unwrap()[0];
            let l_lo = eval_64(Tensor::<2>::from_data(
                TensorData::new(w_lo, [f.t, f.n]),
                opt64.clone(),
            ))
            .into_data()
            .try_to_vec::<f64>()
            .unwrap()[0];
            let fd = (l_hi - l_lo) / (2.0 * h64);
            let denom = 1.0_f64.max(fd.abs()).max(g64[idx].abs());
            max_rel_64 = max_rel_64.max((g64[idx] - fd).abs() / denom);
        }
        assert!(
            max_rel_64 < tol64,
            "{label}: Tier-1 f64 FD check failed: max_rel={max_rel_64:.3e} >= {tol64:.1e}"
        );

        // Tier 2: f32 autodiff vs certified f64 autodiff < 1e-6 (+ optional direct f32 FD h=2e-3 < 5e-4)
        let w32_vec: Vec<f32> = f.w.iter().map(|&v| v as f32).collect();
        let w_leaf32 =
            Tensor::<2>::from_data(TensorData::new(w32_vec.clone(), [f.t, f.n]), opt32.clone())
                .require_grad();
        let loss32 = eval_32(w_leaf32.clone());
        let grads32 = loss32.backward();
        let g32: Vec<f32> = w_leaf32
            .grad(&grads32)
            .unwrap()
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(
            g32.iter().all(|v| v.is_finite()),
            "{label}: f32 gradient contains non-finite value"
        );
        let g64_inf = g64.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
        let rel_inf_32 = g32
            .iter()
            .zip(&g64)
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0_f64, f64::max)
            / g64_inf;
        assert!(
            rel_inf_32 < 1e-6,
            "{label}: Tier-2 f32 vs f64 parity failed: rel_inf={rel_inf_32:.3e}"
        );

        if check_f32_fd {
            let h32 = 2e-3_f32;
            let mut max_rel_fd32 = 0.0_f64;
            for idx in 0..(f.t * f.n) {
                let mut w_hi = w32_vec.clone();
                let mut w_lo = w32_vec.clone();
                w_hi[idx] += h32;
                w_lo[idx] -= h32;
                let l_hi = eval_32(Tensor::<2>::from_data(
                    TensorData::new(w_hi, [f.t, f.n]),
                    opt32.clone(),
                ))
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()[0];
                let l_lo = eval_32(Tensor::<2>::from_data(
                    TensorData::new(w_lo, [f.t, f.n]),
                    opt32.clone(),
                ))
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()[0];
                let fd = f64::from(l_hi - l_lo) / (2.0 * f64::from(h32));
                let denom = 1.0_f64.max(fd.abs()).max(f64::from(g32[idx]).abs());
                max_rel_fd32 = max_rel_fd32.max((f64::from(g32[idx]) - fd).abs() / denom);
            }
            assert!(
                max_rel_fd32 < 5e-4,
                "{label}: Tier-2 direct f32 FD check failed: max_rel={max_rel_fd32:.3e}"
            );
        }
    }

    #[test]
    fn two_tier_grad_check_projected_sharpe_net_sharpe_and_moment_minimax() {
        for zero_w_row in [false, true] {
            let f = make_fixture(zero_w_row);
            // At w_t = 0 with eps = 1e-6, third derivative scales as eps^(-3/2) = 1e9, so central
            // FD step must satisfy h << sqrt(eps) = 1e-3 (h = 1e-8 certifies < 1e-7 cleanly).
            let (h64, tol64, check_f32_fd) = if zero_w_row {
                (1e-8, 1e-7, false)
            } else {
                (3e-6, 1e-10, true)
            };
            let dev = Device::flex().autodiff();
            let opt64 = TensorCreationOptions::new(dev.clone()).with_dtype(DType::F64);
            let opt32 = TensorCreationOptions::new(dev.clone()).with_dtype(DType::F32);

            let r64 =
                Tensor::<2>::from_data(TensorData::new(f.ret.clone(), [f.t, f.n]), opt64.clone());
            let m64 =
                Tensor::<2>::from_data(TensorData::new(f.mask.clone(), [f.t, f.n]), opt64.clone());
            let q64 = Tensor::<3>::from_data(
                TensorData::new(f.q.clone(), [f.t, f.n, f.r]),
                opt64.clone(),
            );
            let g64_t = Tensor::<3>::from_data(
                TensorData::new(f.g.clone(), [f.t, f.n, f.d]),
                opt64.clone(),
            );

            let r32 = Tensor::<2>::from_data(
                TensorData::new(
                    f.ret.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                    [f.t, f.n],
                ),
                opt32.clone(),
            );
            let m32 = Tensor::<2>::from_data(
                TensorData::new(
                    f.mask.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                    [f.t, f.n],
                ),
                opt32.clone(),
            );
            let q32 = Tensor::<3>::from_data(
                TensorData::new(
                    f.q.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                    [f.t, f.n, f.r],
                ),
                opt32.clone(),
            );
            let g32_t = Tensor::<3>::from_data(
                TensorData::new(
                    f.g.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                    [f.t, f.n, f.d],
                ),
                opt32.clone(),
            );

            verify_two_tier_grad_w(
                &f,
                if zero_w_row {
                    "projected_sharpe(zero_row)"
                } else {
                    "projected_sharpe"
                },
                h64,
                tol64,
                check_f32_fd,
                |w| projected_sharpe_turnover_loss(w, &r64, Some(&q64), &m64, 0.2, 0.05, 1e-6),
                |w| projected_sharpe_turnover_loss(w, &r32, Some(&q32), &m32, 0.2, 0.05, 1e-6),
            );

            verify_two_tier_grad_w(
                &f,
                if zero_w_row {
                    "net_sharpe(zero_row)"
                } else {
                    "net_sharpe"
                },
                h64,
                tol64,
                check_f32_fd,
                |w| net_sharpe_turnover_loss(w, &r64, Some(&q64), &m64, 0.001, 0.002, 1e-4),
                |w| net_sharpe_turnover_loss(w, &r32, Some(&q32), &m32, 0.001, 0.002, 1e-4),
            );

            verify_two_tier_grad_w(
                &f,
                if zero_w_row {
                    "moment_minimax_sdf(zero_row)"
                } else {
                    "moment_minimax_sdf"
                },
                h64,
                tol64,
                check_f32_fd,
                |w| {
                    moment_minimax_loss(
                        w,
                        g64_t.clone().detach(),
                        &r64,
                        Some(&q64),
                        &m64,
                        true,
                        6.0,
                        1e-6,
                        0.05,
                    )
                },
                |w| {
                    moment_minimax_loss(
                        w,
                        g32_t.clone().detach(),
                        &r32,
                        Some(&q32),
                        &m32,
                        true,
                        6.0,
                        1e-6,
                        0.05,
                    )
                },
            );
        }

        // Also certify adversary gradient w.r.t. g_raw (with w.detach()) in f64 (< 1e-10) & f32 (< 1e-6)
        let f = make_fixture(false);
        let dev = Device::flex().autodiff();
        let opt64 = TensorCreationOptions::new(dev.clone()).with_dtype(DType::F64);
        let opt32 = TensorCreationOptions::new(dev).with_dtype(DType::F32);
        let w64 = Tensor::<2>::from_data(TensorData::new(f.w.clone(), [f.t, f.n]), opt64.clone());
        let r64 = Tensor::<2>::from_data(TensorData::new(f.ret.clone(), [f.t, f.n]), opt64.clone());
        let m64 =
            Tensor::<2>::from_data(TensorData::new(f.mask.clone(), [f.t, f.n]), opt64.clone());
        let q64 =
            Tensor::<3>::from_data(TensorData::new(f.q.clone(), [f.t, f.n, f.r]), opt64.clone());

        let g_leaf64 =
            Tensor::<3>::from_data(TensorData::new(f.g.clone(), [f.t, f.n, f.d]), opt64.clone())
                .require_grad();
        let adv_loss64 = moment_minimax_adv_loss(
            w64.clone(),
            g_leaf64.clone(),
            &r64,
            Some(&q64),
            &m64,
            true,
            6.0,
            1e-6,
        );
        let grads_adv64 = adv_loss64.backward();
        let gg64: Vec<f64> = g_leaf64
            .grad(&grads_adv64)
            .unwrap()
            .into_data()
            .try_to_vec()
            .unwrap();
        let h64 = 3e-6;
        let mut max_rel_adv = 0.0_f64;
        for idx in 0..f.g.len() {
            let mut g_hi = f.g.clone();
            let mut g_lo = f.g.clone();
            g_hi[idx] += h64;
            g_lo[idx] -= h64;
            let l_hi = moment_minimax_adv_loss(
                w64.clone(),
                Tensor::<3>::from_data(TensorData::new(g_hi, [f.t, f.n, f.d]), opt64.clone()),
                &r64,
                Some(&q64),
                &m64,
                true,
                6.0,
                1e-6,
            )
            .into_data()
            .try_to_vec::<f64>()
            .unwrap()[0];
            let l_lo = moment_minimax_adv_loss(
                w64.clone(),
                Tensor::<3>::from_data(TensorData::new(g_lo, [f.t, f.n, f.d]), opt64.clone()),
                &r64,
                Some(&q64),
                &m64,
                true,
                6.0,
                1e-6,
            )
            .into_data()
            .try_to_vec::<f64>()
            .unwrap()[0];
            let fd = (l_hi - l_lo) / (2.0 * h64);
            let denom = 1.0_f64.max(fd.abs()).max(gg64[idx].abs());
            max_rel_adv = max_rel_adv.max((gg64[idx] - fd).abs() / denom);
        }
        assert!(
            max_rel_adv < 1e-10,
            "moment_minimax_adv Tier-1 f64 FD check failed: max_rel={max_rel_adv:.3e}"
        );

        let w32 = Tensor::<2>::from_data(
            TensorData::new(
                f.w.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                [f.t, f.n],
            ),
            opt32.clone(),
        );
        let r32 = Tensor::<2>::from_data(
            TensorData::new(
                f.ret.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                [f.t, f.n],
            ),
            opt32.clone(),
        );
        let m32 = Tensor::<2>::from_data(
            TensorData::new(
                f.mask.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                [f.t, f.n],
            ),
            opt32.clone(),
        );
        let q32 = Tensor::<3>::from_data(
            TensorData::new(
                f.q.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                [f.t, f.n, f.r],
            ),
            opt32.clone(),
        );
        let g_leaf32 = Tensor::<3>::from_data(
            TensorData::new(
                f.g.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                [f.t, f.n, f.d],
            ),
            opt32,
        )
        .require_grad();
        let adv_loss32 = moment_minimax_adv_loss(
            w32,
            g_leaf32.clone(),
            &r32,
            Some(&q32),
            &m32,
            true,
            6.0,
            1e-6,
        );
        let grads_adv32 = adv_loss32.backward();
        let gg32: Vec<f32> = g_leaf32
            .grad(&grads_adv32)
            .unwrap()
            .into_data()
            .try_to_vec()
            .unwrap();
        let gg64_inf = gg64
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1.0);
        let rel_inf_adv32 = gg32
            .iter()
            .zip(&gg64)
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0_f64, f64::max)
            / gg64_inf;
        assert!(
            rel_inf_adv32 < 1e-6,
            "moment_minimax_adv Tier-2 f32 vs f64 parity failed: rel_inf={rel_inf_adv32:.3e}"
        );
    }
}
