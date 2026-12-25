//! Deterministic multi-seed walk-forward Burn `0.22.1` (`Device::flex().autodiff()`) trainer (`L2a`).

use std::sync::Mutex;

use burn::optim::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::{Device, Tensor, TensorData};

/// Process-global guard serializing access to `burn-flex`'s global RNG (`SEED` mutex)
/// during seeded parameter initialization (and stochastic dropout epochs), guaranteeing
/// bit-exact multi-seed determinism even under concurrent multi-threaded callers.
static BURN_RNG_LOCK: Mutex<()> = Mutex::new(());

use crate::error::LearnError;
use crate::nn::losses::{
    huber_loss_masked, moment_minimax_adv_loss, moment_minimax_loss, mse_loss_masked,
    net_sharpe_turnover_loss, projected_sharpe_turnover_loss,
};
use crate::nn::models::{CausalConvTransformerNet, ConditionedMlpNet, MomentAdversaryNet};
use crate::nn::panel::{
    FeatureStandardizer, PackedActiveTensor, build_causal_sequences_with_history,
};
use crate::nn_spec::{
    NeuralLossKind, NeuralModelKind, NeuralPanelInput, NeuralTrainConfig, NeuralWindowFit,
};

fn f64_to_f32_vec(src: &[f64]) -> Vec<f32> {
    src.iter().map(|&v| v as f32).collect()
}

fn build_adamw(weight_decay: f64, grad_clip_norm: Option<f64>) -> burn::optim::ModuleOptimizer {
    let mut cfg = AdamWConfig::new().with_weight_decay(weight_decay as f32);
    if let Some(clip) = grad_clip_norm {
        cfg = cfg.with_grad_clipping(Some(GradientClippingConfig::Norm(clip as f32)));
    }
    cfg.init()
}

fn compute_primary_loss(
    cfg: &NeuralTrainConfig,
    w_raw: Tensor<2>,
    targets: &Tensor<2>,
    q_basis: Option<&Tensor<3>>,
    mask: &Tensor<2>,
) -> Tensor<1> {
    match cfg.loss {
        NeuralLossKind::Mse => mse_loss_masked(w_raw, targets, mask),
        NeuralLossKind::Huber { delta } => huber_loss_masked(w_raw, targets, mask, delta),
        NeuralLossKind::ProjectedSharpe {
            turnover_weight,
            l2_weight,
        } => projected_sharpe_turnover_loss(
            w_raw,
            targets,
            q_basis,
            mask,
            turnover_weight,
            l2_weight,
            1e-6,
        ),
        NeuralLossKind::NetSharpe {
            turnover_cost,
            short_cost,
            smooth_eps,
        } => net_sharpe_turnover_loss(
            w_raw,
            targets,
            q_basis,
            mask,
            turnover_cost,
            short_cost,
            smooth_eps,
        ),
        NeuralLossKind::MomentMinimax { .. } => mse_loss_masked(w_raw, targets, mask),
    }
}

/// Apply exact `f64` orthogonal subspace projection `P_t = I - Q_t Q_t^T` and objective-matched
/// per-date normalization to raw OOS predictions before equal-weight seed averaging.
fn project_and_normalize_eval_f64(
    cfg: &NeuralTrainConfig,
    raw_f32: &[f32],
    eval_pack: &PackedActiveTensor,
) -> Result<Vec<f64>, LearnError> {
    let t_ev = eval_pack.n_dates;
    let n = eval_pack.n_assets;
    let r = eval_pack.max_basis_rank;
    let mut out = vec![0.0_f64; t_ev * n];

    for t in 0..t_ev {
        let base = t * n;
        let mut w_m = vec![0.0_f64; n];
        for i in 0..n {
            if eval_pack.dense_mask[base + i] > 0.5 {
                let v = f64::from(raw_f32[base + i]);
                if !v.is_finite() {
                    return Err(LearnError::Model {
                        detail: format!(
                            "neural inference produced non-finite prediction at date {t} asset {i}"
                        ),
                    });
                }
                w_m[i] = v;
            }
        }
        let mut w_p = w_m.clone();
        if r > 0 {
            let mut coef = vec![0.0_f64; r];
            for i in 0..n {
                if eval_pack.dense_mask[base + i] <= 0.5 {
                    continue;
                }
                let q_off = (base + i) * r;
                for c in 0..r {
                    coef[c] += w_m[i] * eval_pack.basis_q_dense[q_off + c];
                }
            }
            for i in 0..n {
                if eval_pack.dense_mask[base + i] <= 0.5 {
                    w_p[i] = 0.0;
                    continue;
                }
                let q_off = (base + i) * r;
                let mut recon = 0.0;
                for c in 0..r {
                    recon += coef[c] * eval_pack.basis_q_dense[q_off + c];
                }
                w_p[i] = w_m[i] - recon;
            }
        }

        match cfg.loss {
            NeuralLossKind::Mse
            | NeuralLossKind::Huber { .. }
            | NeuralLossKind::MomentMinimax {
                scale_norm: false, ..
            } => {
                out[base..base + n].copy_from_slice(&w_p);
            }
            NeuralLossKind::ProjectedSharpe { .. } => {
                let sq_sum: f64 = w_p.iter().map(|&v| v * v).sum();
                let inv_norm = 1.0 / (sq_sum + 1e-6).sqrt();
                for i in 0..n {
                    out[base + i] = w_p[i] * inv_norm;
                }
            }
            NeuralLossKind::MomentMinimax {
                scale_norm: true,
                eps,
                ..
            } => {
                let sq_sum: f64 = w_p.iter().map(|&v| v * v).sum();
                let inv_norm = 1.0 / (sq_sum + eps).sqrt();
                for i in 0..n {
                    out[base + i] = w_p[i] * inv_norm;
                }
            }
            NeuralLossKind::NetSharpe { smooth_eps, .. } => {
                let eps2 = smooth_eps * smooth_eps;
                let mut denom = 1e-12_f64;
                for i in 0..n {
                    if eval_pack.dense_mask[base + i] > 0.5 {
                        denom += (w_p[i] * w_p[i] + eps2).sqrt();
                    }
                }
                let inv_denom = 1.0 / denom;
                for i in 0..n {
                    out[base + i] = w_p[i] * inv_denom;
                }
            }
        }
    }

    Ok(out)
}

/// Fit and predict one causal walk-forward neural window across all configured deterministic seeds.
pub fn fit_predict_neural_window_burn(
    cfg: &NeuralTrainConfig,
    input: &NeuralPanelInput<'_>,
) -> Result<NeuralWindowFit, LearnError> {
    input.validate(cfg)?;

    let stdz = FeatureStandardizer::fit(
        input.train_features,
        input.train_active_mask,
        input.n_train_dates,
        input.n_assets,
        input.n_features,
    )?;
    let train_x_std = stdz.transform_dense(
        input.train_features,
        input.train_active_mask,
        input.n_train_dates,
        input.n_assets,
        input.n_features,
    );
    let eval_x_std = stdz.transform_dense(
        input.eval_features,
        input.eval_active_mask,
        input.n_eval_dates,
        input.n_assets,
        input.n_features,
    );

    let train_pack = PackedActiveTensor::build(
        train_x_std,
        Some(input.train_targets),
        input.train_active_mask,
        input.train_basis,
        input.n_train_dates,
        input.n_assets,
        input.n_features,
        input.basis_cols,
        cfg.projection,
    )?;
    let eval_pack = PackedActiveTensor::build(
        eval_x_std,
        None,
        input.eval_active_mask,
        input.eval_basis,
        input.n_eval_dates,
        input.n_assets,
        input.n_features,
        input.basis_cols,
        cfg.projection,
    )?;

    if train_pack.n_active() == 0 {
        return Err(LearnError::invalid(
            "neural training window has zero active finite target cells",
        ));
    }

    let (t_tr, t_ev, n, f) = (
        input.n_train_dates,
        input.n_eval_dates,
        input.n_assets,
        input.n_features,
    );

    // Optional standardized macro sequence (standardized strictly on train dates)
    let (train_macro_f32, eval_macro_f32) =
        if let (Some(tm), Some(em)) = (input.train_macro, input.eval_macro) {
            let m = input.macro_dim;
            let nf = t_tr as f64;
            let mut mean_m = vec![0.0; m];
            for row in tm.chunks_exact(m) {
                for j in 0..m {
                    mean_m[j] += if row[j].is_finite() { row[j] } else { 0.0 };
                }
            }
            for v in &mut mean_m {
                *v /= nf;
            }
            let mut var_m = vec![0.0; m];
            for row in tm.chunks_exact(m) {
                for j in 0..m {
                    let x = if row[j].is_finite() {
                        row[j]
                    } else {
                        mean_m[j]
                    };
                    let d = x - mean_m[j];
                    var_m[j] += d * d;
                }
            }
            let inv_m: Vec<f64> = (0..m)
                .map(|j| {
                    let sd = (var_m[j] / nf).sqrt();
                    if sd <= 1e-12 { 0.0 } else { 1.0 / (sd + 1e-8) }
                })
                .collect();
            let tr_std: Vec<f32> = tm
                .chunks_exact(m)
                .flat_map(|row| {
                    (0..m).map(|j| {
                        let x = if row[j].is_finite() {
                            row[j]
                        } else {
                            mean_m[j]
                        };
                        ((x - mean_m[j]) * inv_m[j]) as f32
                    })
                })
                .collect();
            let ev_std: Vec<f32> = em
                .chunks_exact(m)
                .flat_map(|row| {
                    (0..m).map(|j| {
                        let x = if row[j].is_finite() {
                            row[j]
                        } else {
                            mean_m[j]
                        };
                        ((x - mean_m[j]) * inv_m[j]) as f32
                    })
                })
                .collect();
            (Some(tr_std), Some(ev_std))
        } else {
            (None, None)
        };

    // Precompute causal sequences for CausalConvTransformer, warming the first `seq_len - 1`
    // eval dates strictly causally from trailing standardized training history (no cold zero-reset).
    let (train_seqs_f32, eval_seqs_f32) =
        if cfg.model_kind == NeuralModelKind::CausalConvTransformer {
            let tr_s = build_causal_sequences_with_history(
                None,
                &train_pack.dense_features,
                t_tr,
                n,
                f,
                cfg.seq_len,
            );
            let ev_s = build_causal_sequences_with_history(
                Some((&train_pack.dense_features, t_tr)),
                &eval_pack.dense_features,
                t_ev,
                n,
                f,
                cfg.seq_len,
            );
            (Some(f64_to_f32_vec(&tr_s)), Some(f64_to_f32_vec(&ev_s)))
        } else {
            (None, None)
        };

    let train_x_f32 = f64_to_f32_vec(&train_pack.dense_features);
    let eval_x_f32 = f64_to_f32_vec(&eval_pack.dense_features);
    let train_y_f32 = f64_to_f32_vec(&train_pack.dense_targets);
    let train_m_f32 = f64_to_f32_vec(&train_pack.dense_mask);
    let train_q_f32 = f64_to_f32_vec(&train_pack.basis_q_dense);

    let mut pred_accum = vec![0.0_f64; t_ev * n];
    let mut seed_final_losses = Vec::with_capacity(cfg.seeds.len());

    for &seed in &cfg.seeds {
        let dev = Device::flex().autodiff();
        // Serialize access to `burn-flex`'s process-global `SEED` RNG mutex across the seed run
        // because Burn `0.22.1` lazily initializes `Param::uninitialized` on the first `forward()`
        // pass and draws from `SEED` on stochastic dropout epochs.
        let _rng_guard = BURN_RNG_LOCK.lock().map_err(|_| LearnError::Internal {
            detail: "burn RNG serialization lock poisoned".into(),
        })?;
        dev.seed(seed);

        let tr_y = Tensor::<2>::from_data(TensorData::new(train_y_f32.clone(), [t_tr, n]), &dev);
        let tr_m = Tensor::<2>::from_data(TensorData::new(train_m_f32.clone(), [t_tr, n]), &dev);
        let tr_q = if train_pack.max_basis_rank > 0 {
            Some(Tensor::<3>::from_data(
                TensorData::new(train_q_f32.clone(), [t_tr, n, train_pack.max_basis_rank]),
                &dev,
            ))
        } else {
            None
        };
        let tr_x = Tensor::<3>::from_data(TensorData::new(train_x_f32.clone(), [t_tr, n, f]), &dev);
        let ev_x = Tensor::<3>::from_data(TensorData::new(eval_x_f32.clone(), [t_ev, n, f]), &dev);
        let tr_macro = train_macro_f32.as_ref().map(|v| {
            Tensor::<3>::from_data(TensorData::new(v.clone(), [1, t_tr, input.macro_dim]), &dev)
        });
        // Warm macro LSTM causally through [tr_macro, ev_macro] and slice trailing `t_ev` states
        // so evaluation does not cold-reset `(h_0, c_0) = (0, 0)` at the train -> eval boundary.
        let ev_macro_warmed = match (train_macro_f32.as_ref(), eval_macro_f32.as_ref()) {
            (Some(tr_v), Some(ev_v)) => {
                let mut combined = Vec::with_capacity(tr_v.len() + ev_v.len());
                combined.extend_from_slice(tr_v);
                combined.extend_from_slice(ev_v);
                Some(Tensor::<3>::from_data(
                    TensorData::new(combined, [1, t_tr + t_ev, input.macro_dim]),
                    &dev,
                ))
            }
            _ => None,
        };

        let mut optim = build_adamw(cfg.weight_decay, cfg.grad_clip_norm);
        let mut final_loss = f64::NAN;

        let seed_preds_f32: Vec<f32> = match cfg.model_kind {
            NeuralModelKind::ConditionedMlp => {
                let mut model = ConditionedMlpNet::new(
                    f,
                    input.macro_dim,
                    cfg.macro_lstm_hidden,
                    &cfg.hidden_dims,
                    cfg.dropout,
                    &dev,
                );
                if let NeuralLossKind::MomentMinimax {
                    scale_norm,
                    hj_gamma,
                    eps,
                    l2_weight,
                    adv_steps,
                    adv_lr,
                    adv_hidden_dim,
                    adv_out_dim,
                } = cfg.loss
                {
                    let adv_in_dim = f + if tr_macro.is_some() {
                        input.macro_dim
                    } else {
                        0
                    };
                    let mut adv =
                        MomentAdversaryNet::new(adv_in_dim, adv_hidden_dim, adv_out_dim, &dev);
                    let mut adv_optim = build_adamw(cfg.weight_decay, cfg.grad_clip_norm);
                    for _epoch in 0..cfg.epochs {
                        let w_det = model.forward(tr_x.clone(), tr_macro.clone(), true).detach();
                        for _step in 0..adv_steps {
                            let g_raw = adv.forward(tr_x.clone(), tr_macro.clone());
                            let adv_loss = moment_minimax_adv_loss(
                                w_det.clone(),
                                g_raw,
                                &tr_y,
                                tr_q.as_ref(),
                                &tr_m,
                                scale_norm,
                                hj_gamma,
                                eps,
                            );
                            let grads = adv_loss.backward();
                            let gp = GradientsParams::from_grads(grads, &adv);
                            adv = adv_optim.step(adv_lr, adv, gp);
                        }
                        let g_det = adv.forward(tr_x.clone(), tr_macro.clone()).detach();
                        let w_raw = model.forward(tr_x.clone(), tr_macro.clone(), true);
                        let sdf_loss = moment_minimax_loss(
                            w_raw,
                            g_det,
                            &tr_y,
                            tr_q.as_ref(),
                            &tr_m,
                            scale_norm,
                            hj_gamma,
                            eps,
                            l2_weight,
                        );
                        final_loss =
                            f64::from(
                                sdf_loss.clone().into_data().try_to_vec::<f32>().map_err(
                                    |err| LearnError::Model {
                                        detail: format!("failed to read scalar loss: {err:?}"),
                                    },
                                )?[0],
                            );
                        let grads = sdf_loss.backward();
                        let gp = GradientsParams::from_grads(grads, &model);
                        model = optim.step(cfg.lr, model, gp);
                    }
                } else {
                    for _epoch in 0..cfg.epochs {
                        let w_raw = model.forward(tr_x.clone(), tr_macro.clone(), true);
                        let loss = compute_primary_loss(cfg, w_raw, &tr_y, tr_q.as_ref(), &tr_m);
                        final_loss = f64::from(
                            loss.clone()
                                .into_data()
                                .try_to_vec::<f32>()
                                .map_err(|err| LearnError::Model {
                                    detail: format!("failed to read scalar loss: {err:?}"),
                                })?[0],
                        );
                        let grads = loss.backward();
                        let gp = GradientsParams::from_grads(grads, &model);
                        model = optim.step(cfg.lr, model, gp);
                    }
                }
                let ev_raw = model
                    .forward_with_offset(ev_x, ev_macro_warmed, t_tr, false)
                    .detach();
                ev_raw
                    .into_data()
                    .try_to_vec::<f32>()
                    .map_err(|err| LearnError::Model {
                        detail: format!("failed to read eval predictions: {err:?}"),
                    })?
            }
            NeuralModelKind::CausalConvTransformer => {
                let mut model = CausalConvTransformerNet::new(
                    f,
                    cfg.d_model,
                    cfg.n_heads,
                    cfg.conv_kernel,
                    cfg.dropout,
                    &dev,
                );
                let tr_seq_t = Tensor::<3>::from_data(
                    TensorData::new(
                        train_seqs_f32.clone().ok_or_else(|| LearnError::Internal {
                            detail: "missing causal train sequences".into(),
                        })?,
                        [t_tr * n, cfg.seq_len, f],
                    ),
                    &dev,
                );
                let ev_seq_t = Tensor::<3>::from_data(
                    TensorData::new(
                        eval_seqs_f32.clone().ok_or_else(|| LearnError::Internal {
                            detail: "missing causal eval sequences".into(),
                        })?,
                        [t_ev * n, cfg.seq_len, f],
                    ),
                    &dev,
                );
                if let NeuralLossKind::MomentMinimax {
                    scale_norm,
                    hj_gamma,
                    eps,
                    l2_weight,
                    adv_steps,
                    adv_lr,
                    adv_hidden_dim,
                    adv_out_dim,
                } = cfg.loss
                {
                    let mut adv = MomentAdversaryNet::new(f, adv_hidden_dim, adv_out_dim, &dev);
                    let mut adv_optim = build_adamw(cfg.weight_decay, cfg.grad_clip_norm);
                    for _epoch in 0..cfg.epochs {
                        let w_det = model
                            .forward(tr_seq_t.clone(), true)
                            .reshape([t_tr, n])
                            .detach();
                        for _step in 0..adv_steps {
                            let g_raw = adv.forward(tr_x.clone(), None);
                            let adv_loss = moment_minimax_adv_loss(
                                w_det.clone(),
                                g_raw,
                                &tr_y,
                                tr_q.as_ref(),
                                &tr_m,
                                scale_norm,
                                hj_gamma,
                                eps,
                            );
                            let grads = adv_loss.backward();
                            let gp = GradientsParams::from_grads(grads, &adv);
                            adv = adv_optim.step(adv_lr, adv, gp);
                        }
                        let g_det = adv.forward(tr_x.clone(), None).detach();
                        let w_raw = model.forward(tr_seq_t.clone(), true).reshape([t_tr, n]);
                        let sdf_loss = moment_minimax_loss(
                            w_raw,
                            g_det,
                            &tr_y,
                            tr_q.as_ref(),
                            &tr_m,
                            scale_norm,
                            hj_gamma,
                            eps,
                            l2_weight,
                        );
                        final_loss =
                            f64::from(
                                sdf_loss.clone().into_data().try_to_vec::<f32>().map_err(
                                    |err| LearnError::Model {
                                        detail: format!("failed to read scalar loss: {err:?}"),
                                    },
                                )?[0],
                            );
                        let grads = sdf_loss.backward();
                        let gp = GradientsParams::from_grads(grads, &model);
                        model = optim.step(cfg.lr, model, gp);
                    }
                } else {
                    for _epoch in 0..cfg.epochs {
                        let w_raw = model.forward(tr_seq_t.clone(), true).reshape([t_tr, n]);
                        let loss = compute_primary_loss(cfg, w_raw, &tr_y, tr_q.as_ref(), &tr_m);
                        final_loss = f64::from(
                            loss.clone()
                                .into_data()
                                .try_to_vec::<f32>()
                                .map_err(|err| LearnError::Model {
                                    detail: format!("failed to read scalar loss: {err:?}"),
                                })?[0],
                        );
                        let grads = loss.backward();
                        let gp = GradientsParams::from_grads(grads, &model);
                        model = optim.step(cfg.lr, model, gp);
                    }
                }
                let ev_raw = model.forward(ev_seq_t, false).reshape([t_ev, n]).detach();
                ev_raw
                    .into_data()
                    .try_to_vec::<f32>()
                    .map_err(|err| LearnError::Model {
                        detail: format!("failed to read eval predictions: {err:?}"),
                    })?
            }
        };

        if !final_loss.is_finite() {
            return Err(LearnError::Model {
                detail: format!("neural training diverged to non-finite loss for seed {seed}"),
            });
        }
        seed_final_losses.push(final_loss);
        let seed_preds_f64 = project_and_normalize_eval_f64(cfg, &seed_preds_f32, &eval_pack)?;
        for (dst, &v64) in pred_accum.iter_mut().zip(&seed_preds_f64) {
            if !v64.is_finite() {
                return Err(LearnError::Model {
                    detail: format!(
                        "neural inference produced non-finite prediction for seed {seed}"
                    ),
                });
            }
            *dst += v64;
        }
    }

    let inv_seeds = 1.0 / (cfg.seeds.len() as f64);
    let mut predictions = vec![f64::NAN; t_ev * n];
    for idx in 0..(t_ev * n) {
        if eval_pack.dense_mask[idx] > 0.5 {
            predictions[idx] = pred_accum[idx] * inv_seeds;
        }
    }

    Ok(NeuralWindowFit {
        predictions,
        seed_final_losses,
        seeds_used: cfg.seeds.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn_spec::{SubspaceProjectionKind, fit_predict_neural_window};

    struct SyntheticPanel {
        tr_x: Vec<f64>,
        tr_y: Vec<f64>,
        tr_m: Vec<bool>,
        tr_b: Vec<f64>,
        tr_macro: Vec<f64>,
        ev_x: Vec<f64>,
        ev_m: Vec<bool>,
        ev_b: Vec<f64>,
        ev_macro: Vec<f64>,
    }

    fn make_synthetic_panel(
        n_train: usize,
        n_eval: usize,
        n_assets: usize,
        n_features: usize,
    ) -> SyntheticPanel {
        let mut tr_x = Vec::with_capacity(n_train * n_assets * n_features);
        let mut tr_y = Vec::with_capacity(n_train * n_assets);
        let mut tr_m = vec![true; n_train * n_assets];
        let mut tr_b = Vec::with_capacity(n_train * n_assets * 2);
        let mut tr_macro = Vec::with_capacity(n_train * 2);

        for t in 0..n_train {
            tr_macro.push(((t as f64) * 0.25).sin());
            tr_macro.push(((t as f64) * 0.13).cos());
            for a in 0..n_assets {
                let f0 = ((a as f64) - 2.0) / 2.0 + 0.1 * ((t as f64) * 0.4).sin();
                let f1 = (((t * 3 + a * 5) % 11) as f64) / 11.0 - 0.5;
                let f2 = ((a as f64) * 0.7 - (t as f64) * 0.2).cos();
                tr_x.extend_from_slice(&[f0, f1, f2][..n_features]);
                tr_y.push(0.03 * f0 - 0.015 * f1 + 0.005 * ((t as f64) * 0.25).sin());
                tr_b.push(1.0);
                tr_b.push((a as f64) - 2.0);
            }
        }
        tr_m[0] = false;

        let mut ev_x = Vec::with_capacity(n_eval * n_assets * n_features);
        let mut ev_m = vec![true; n_eval * n_assets];
        let mut ev_b = Vec::with_capacity(n_eval * n_assets * 2);
        let mut ev_macro = Vec::with_capacity(n_eval * 2);
        for t in 0..n_eval {
            let gt = n_train + t;
            ev_macro.push(((gt as f64) * 0.25).sin());
            ev_macro.push(((gt as f64) * 0.13).cos());
            for a in 0..n_assets {
                let f0 = ((a as f64) - 2.0) / 2.0 + 0.1 * ((gt as f64) * 0.4).sin();
                let f1 = (((gt * 3 + a * 5) % 11) as f64) / 11.0 - 0.5;
                let f2 = ((a as f64) * 0.7 - (gt as f64) * 0.2).cos();
                ev_x.extend_from_slice(&[f0, f1, f2][..n_features]);
                ev_b.push(1.0);
                ev_b.push((a as f64) - 2.0);
            }
        }
        ev_m[n_assets - 1] = false;

        SyntheticPanel {
            tr_x,
            tr_y,
            tr_m,
            tr_b,
            tr_macro,
            ev_x,
            ev_m,
            ev_b,
            ev_macro,
        }
    }

    #[test]
    fn conditioned_mlp_multi_seed_determinism_and_all_losses() {
        let SyntheticPanel {
            tr_x,
            tr_y,
            tr_m,
            tr_b,
            tr_macro: tr_mac,
            ev_x,
            ev_m,
            ev_b,
            ev_macro: ev_mac,
        } = make_synthetic_panel(10, 4, 5, 3);
        let input = NeuralPanelInput {
            train_features: &tr_x,
            train_targets: &tr_y,
            train_active_mask: &tr_m,
            train_basis: Some(&tr_b),
            train_macro: Some(&tr_mac),
            eval_features: &ev_x,
            eval_active_mask: &ev_m,
            eval_basis: Some(&ev_b),
            eval_macro: Some(&ev_mac),
            n_train_dates: 10,
            n_eval_dates: 4,
            n_assets: 5,
            n_features: 3,
            basis_cols: 2,
            macro_dim: 2,
        };

        for (loss, proj, lstm_h) in [
            (NeuralLossKind::Mse, SubspaceProjectionKind::None, 0),
            (
                NeuralLossKind::Huber { delta: 0.02 },
                SubspaceProjectionKind::InterceptOnly,
                0,
            ),
            (
                NeuralLossKind::ProjectedSharpe {
                    turnover_weight: 0.1,
                    l2_weight: 1e-3,
                },
                SubspaceProjectionKind::BasisMatrix,
                0,
            ),
            (
                NeuralLossKind::NetSharpe {
                    turnover_cost: 0.001,
                    short_cost: 0.002,
                    smooth_eps: 1e-4,
                },
                SubspaceProjectionKind::InterceptOnly,
                0,
            ),
            (
                NeuralLossKind::MomentMinimax {
                    scale_norm: true,
                    hj_gamma: 6.0,
                    eps: 1e-6,
                    l2_weight: 1e-3,
                    adv_steps: 2,
                    adv_lr: 1e-3,
                    adv_hidden_dim: 8,
                    adv_out_dim: 4,
                },
                SubspaceProjectionKind::BasisMatrix,
                4,
            ),
        ] {
            let cfg = NeuralTrainConfig {
                model_kind: NeuralModelKind::ConditionedMlp,
                projection: proj,
                loss,
                hidden_dims: vec![12, 6],
                macro_lstm_hidden: lstm_h,
                epochs: 5,
                lr: 5e-3,
                seeds: vec![11, 29],
                ..Default::default()
            };
            let fit1 = fit_predict_neural_window(&cfg, &input).unwrap();
            let fit2 = fit_predict_neural_window(&cfg, &input).unwrap();
            assert_eq!(fit1.seed_final_losses.len(), 2);
            assert!(fit1.predictions[4].is_nan()); // masked inactive eval cell
            for idx in 0..fit1.predictions.len() {
                if ev_m[idx] {
                    assert!(fit1.predictions[idx].is_finite());
                    assert_eq!(
                        fit1.predictions[idx].to_bits(),
                        fit2.predictions[idx].to_bits(),
                        "multi-seed determinism violated at cell {idx}"
                    );
                }
            }
            // Verify OOS subspace projection Q_t^T pred_t == 0 (< 1e-6) and NetSharpe L1 <= 1.0
            for t in 0..4 {
                let row = &fit1.predictions[t * 5..(t + 1) * 5];
                let mrow = &ev_m[t * 5..(t + 1) * 5];
                if matches!(
                    proj,
                    SubspaceProjectionKind::InterceptOnly | SubspaceProjectionKind::BasisMatrix
                ) {
                    let sum_active: f64 = row
                        .iter()
                        .zip(mrow)
                        .filter_map(|(&v, &m)| m.then_some(v))
                        .sum();
                    assert!(
                        sum_active.abs() < 1e-6,
                        "OOS intercept orthogonality violated at t={t}: sum={sum_active:.3e}"
                    );
                }
                if proj == SubspaceProjectionKind::BasisMatrix {
                    let slope_dot: f64 = (0..5)
                        .filter(|&a| mrow[a])
                        .map(|a| row[a] * ((a as f64) - 2.0))
                        .sum();
                    assert!(
                        slope_dot.abs() < 1e-6,
                        "OOS BasisMatrix orthogonality violated at t={t}: dot={slope_dot:.3e}"
                    );
                }
                if matches!(cfg.loss, NeuralLossKind::NetSharpe { .. }) {
                    let l1: f64 = row
                        .iter()
                        .zip(mrow)
                        .filter_map(|(&v, &m)| m.then_some(v.abs()))
                        .sum();
                    assert!(
                        l1 <= 1.0 + 1e-5,
                        "OOS NetSharpe L1 bound violated at t={t}: l1={l1:.6}"
                    );
                }
            }
        }

        // Verify macro LSTM warmed causally from [tr_macro, ev_macro] preserves 0-ULP future-eval truncation
        let lstm_cfg = NeuralTrainConfig {
            model_kind: NeuralModelKind::ConditionedMlp,
            projection: SubspaceProjectionKind::InterceptOnly,
            loss: NeuralLossKind::ProjectedSharpe {
                turnover_weight: 0.1,
                l2_weight: 1e-3,
            },
            hidden_dims: vec![10],
            macro_lstm_hidden: 4,
            epochs: 4,
            lr: 5e-3,
            seeds: vec![13],
            ..Default::default()
        };
        let trunc_input = NeuralPanelInput {
            eval_features: &ev_x[..2 * 5 * 3],
            eval_active_mask: &ev_m[..2 * 5],
            eval_basis: Some(&ev_b[..2 * 5 * 2]),
            eval_macro: Some(&ev_mac[..2 * 2]),
            n_eval_dates: 2,
            ..input
        };
        let full_lstm = fit_predict_neural_window(&lstm_cfg, &input).unwrap();
        let trunc_lstm = fit_predict_neural_window(&lstm_cfg, &trunc_input).unwrap();
        for idx in 0..(2 * 5) {
            if ev_m[idx] {
                assert_eq!(
                    full_lstm.predictions[idx].to_bits(),
                    trunc_lstm.predictions[idx].to_bits(),
                    "ConditionedMlp macro LSTM future-eval truncation leaked at cell {idx}"
                );
            }
        }
    }

    #[test]
    fn causal_conv_transformer_is_strictly_causal_and_deterministic() {
        let SyntheticPanel {
            tr_x,
            tr_y,
            tr_m,
            ev_x,
            ev_m,
            ..
        } = make_synthetic_panel(8, 5, 4, 3);
        let cfg = NeuralTrainConfig {
            model_kind: NeuralModelKind::CausalConvTransformer,
            projection: SubspaceProjectionKind::InterceptOnly,
            loss: NeuralLossKind::NetSharpe {
                turnover_cost: 0.001,
                short_cost: 0.001,
                smooth_eps: 1e-4,
            },
            d_model: 8,
            n_heads: 2,
            conv_kernel: 3,
            seq_len: 4,
            epochs: 4,
            lr: 5e-3,
            seeds: vec![7],
            ..Default::default()
        };
        let full_in = NeuralPanelInput {
            train_features: &tr_x,
            train_targets: &tr_y,
            train_active_mask: &tr_m,
            train_basis: None,
            train_macro: None,
            eval_features: &ev_x,
            eval_active_mask: &ev_m,
            eval_basis: None,
            eval_macro: None,
            n_train_dates: 8,
            n_eval_dates: 5,
            n_assets: 4,
            n_features: 3,
            basis_cols: 0,
            macro_dim: 0,
        };
        let trunc_in = NeuralPanelInput {
            eval_features: &ev_x[..3 * 4 * 3],
            eval_active_mask: &ev_m[..3 * 4],
            n_eval_dates: 3,
            ..full_in
        };
        let full_fit = fit_predict_neural_window(&cfg, &full_in).unwrap();
        let trunc_fit = fit_predict_neural_window(&cfg, &trunc_in).unwrap();
        for idx in 0..(3 * 4) {
            if ev_m[idx] {
                assert_eq!(
                    full_fit.predictions[idx].to_bits(),
                    trunc_fit.predictions[idx].to_bits(),
                    "CausalConvTransformer future-eval truncation leaked at cell {idx}"
                );
            }
        }
    }
}
