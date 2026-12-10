//! Strictly causal PIT Online Expert Stacking kernel (AF-132).
//!
//! Combines `K` cross-sectional factor / model score panels online using either:
//! - **Fixed-Share** (Herbster & Warmuth 1998) for fast regime-switching adaptation
//! - **Discounted Multiplicative Weights Updates (Discounted-MWU)** for smooth exponential forgetting
//!
//! Causality / PIT invariant:
//! On scoring day `t >= start_idx`, only realized cross-sectional Spearman Rank-IC losses
//! from dates `s` satisfying `start_idx <= s` and `s + purge_gap <= t` are incorporated.
//! Truncating the panel at any intermediate date `T_cut` produces bit-identical weights,
//! `n_eff`, and scores on all dates `t < T_cut`.

use serde::{Deserialize, Serialize};

use crate::error::StratError;
use crate::preprocess::{FeatureTransformKind, transform_cs_row_in_place};

fn invalid(detail: impl Into<String>) -> StratError {
    StratError::InvalidRequest {
        detail: detail.into(),
    }
}

/// Online expert weighting algorithm (AF-132).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnlineExpertMethod {
    /// Fixed-Share (Herbster-Warmuth): exponential-weights update in log-space followed by
    /// uniform share mixing `w'_k = (1 - alpha_share) * v_k + alpha_share / K`.
    #[default]
    FixedShare,
    /// Discounted Multiplicative Weights Updates: exponential forgetting of cumulative losses
    /// `cum_loss[k] = discount * cum_loss[k] + l_{s,k}`, `w'_k = softmax(-eta * cum_loss)[k]`.
    DiscountedMwu,
}

/// Cross-sectional realized loss function for online expert updates (AF-132).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnlineLossKind {
    /// Bounded continuous Rank-IC loss: `l_{s,k} = 0.5 * (1 - SpearmanRankIC(expert_k[s], y[s])) in [0, 1]`.
    #[default]
    RankIc,
}

/// Configuration for the strictly causal PIT online expert stacking kernel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnlineExpertConfig {
    pub method: OnlineExpertMethod,
    pub eta: f64,
    pub alpha_share: f64,
    pub discount: f64,
    pub loss: OnlineLossKind,
    pub purge_gap: usize,
    pub min_obs: usize,
    pub post_zscore: bool,
}

impl Default for OnlineExpertConfig {
    fn default() -> Self {
        Self {
            method: OnlineExpertMethod::FixedShare,
            eta: 2.0,
            alpha_share: 0.05,
            discount: 0.95,
            loss: OnlineLossKind::RankIc,
            purge_gap: 1,
            min_obs: 5,
            post_zscore: false,
        }
    }
}

impl OnlineExpertConfig {
    pub fn validate(&self) -> Result<(), StratError> {
        if !self.eta.is_finite() || self.eta <= 0.0 {
            return Err(invalid(format!(
                "online_expert: eta must be finite and > 0 (got {})",
                self.eta
            )));
        }
        if !self.alpha_share.is_finite() || !(0.0..=1.0).contains(&self.alpha_share) {
            return Err(invalid(format!(
                "online_expert: alpha_share must be in [0, 1] (got {})",
                self.alpha_share
            )));
        }
        if !self.discount.is_finite() || !(self.discount > 0.0 && self.discount <= 1.0) {
            return Err(invalid(format!(
                "online_expert: discount must be in (0, 1] (got {})",
                self.discount
            )));
        }
        if self.purge_gap == 0 {
            return Err(invalid("online_expert: purge_gap must be >= 1"));
        }
        if self.min_obs < 2 {
            return Err(invalid(format!(
                "online_expert: min_obs must be >= 2 (got {})",
                self.min_obs
            )));
        }
        Ok(())
    }
}

/// Output of the causal online expert stacking kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct OnlineExpertOutput {
    /// Row-major `(n_dates, n_assets)` combined OOS score plane.
    pub scores: Vec<f64>,
    /// Row-major `(n_dates, n_experts)` PIT causal expert weight trajectory.
    pub weights: Vec<f64>,
    /// Length `n_dates` effective number of experts `1 / sum_k(w_k^2)`.
    pub n_eff: Vec<f64>,
    /// Number of valid realized PIT dates applied as updates.
    pub n_updates: usize,
}

fn average_ranks(values: &[f64]) -> Vec<f64> {
    let m = values.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        let va = values.get(a).copied().unwrap_or(f64::NAN);
        let vb = values.get(b).copied().unwrap_or(f64::NAN);
        va.total_cmp(&vb)
    });
    let mut ranks = vec![0.0_f64; m];
    let mut i = 0;
    while let Some(&oi) = order.get(i) {
        let vi = values.get(oi).copied().unwrap_or(f64::NAN);
        let mut j = i + 1;
        while j < m
            && order
                .get(j)
                .and_then(|&oj| values.get(oj))
                .is_some_and(|&vj| vj == vi)
        {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for &idx in order.get(i..j).unwrap_or_default() {
            if let Some(slot) = ranks.get_mut(idx) {
                *slot = avg_rank;
            }
        }
        i = j;
    }
    ranks
}

fn spearman_rank_ic(xs: &[f64], ys: &[f64]) -> Option<f64> {
    let m = xs.len();
    if m < 2 || ys.len() != m {
        return None;
    }
    let rx = average_ranks(xs);
    let ry = average_ranks(ys);
    let mf = m as f64;
    let mx = rx.iter().sum::<f64>() / mf;
    let my = ry.iter().sum::<f64>() / mf;
    let mut cov = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for (&a, &b) in rx.iter().zip(&ry) {
        let da = a - mx;
        let db = b - my;
        cov += da * db;
        vx += da * da;
        vy += db * db;
    }
    if vx <= 1e-18 || vy <= 1e-18 {
        return None;
    }
    Some((cov / (vx * vy).sqrt()).clamp(-1.0, 1.0))
}

fn softmax_in_place(logits: &[f64], out: &mut [f64]) {
    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for (o, &l) in out.iter_mut().zip(logits) {
        let e = (l - max_l).exp();
        *o = e;
        sum += e;
    }
    if sum > 0.0 && sum.is_finite() {
        for o in out.iter_mut() {
            *o /= sum;
        }
    } else {
        let k = out.len().max(1) as f64;
        for o in out.iter_mut() {
            *o = 1.0 / k;
        }
    }
}

struct OnlineExpertState {
    weights: Vec<f64>,
    cum_loss: Vec<f64>,
    scratch_logits: Vec<f64>,
    scratch_v: Vec<f64>,
    n_updates: usize,
}

impl OnlineExpertState {
    fn new(n_experts: usize) -> Self {
        let uniform = 1.0 / (n_experts as f64);
        Self {
            weights: vec![uniform; n_experts],
            cum_loss: vec![0.0; n_experts],
            scratch_logits: vec![0.0; n_experts],
            scratch_v: vec![0.0; n_experts],
            n_updates: 0,
        }
    }

    fn n_eff(&self) -> f64 {
        let sum_sq: f64 = self.weights.iter().map(|w| w * w).sum();
        if sum_sq > 0.0 { 1.0 / sum_sq } else { 0.0 }
    }

    fn update_for_date(
        &mut self,
        experts: &[&[f64]],
        labels: &[f64],
        mask: Option<&[bool]>,
        date_idx: usize,
        n_assets: usize,
        config: &OnlineExpertConfig,
    ) {
        let n_experts = experts.len();
        let row_off = date_idx * n_assets;
        let Some(y_row) = labels.get(row_off..row_off + n_assets) else {
            return;
        };
        let m_row = mask.and_then(|m| m.get(row_off..row_off + n_assets));

        // Check label validity on masked eligible assets.
        let mut valid_indices: Vec<usize> = Vec::new();
        let mut valid_y: Vec<f64> = Vec::new();
        for (i, &y_val) in y_row.iter().enumerate() {
            if m_row.is_none_or(|m| m.get(i).copied().unwrap_or(false)) && y_val.is_finite() {
                valid_indices.push(i);
                valid_y.push(y_val);
            }
        }
        if valid_indices.len() < config.min_obs {
            return;
        }
        // Check if label vector itself is degenerate (constant).
        let Some(&first_y) = valid_y.first() else {
            return;
        };
        if valid_y.iter().all(|&v| v == first_y) {
            return;
        }

        let mut losses = vec![0.5_f64; n_experts];
        let mut any_valid_expert = false;
        let mut xs = Vec::with_capacity(valid_indices.len());
        let mut ys = Vec::with_capacity(valid_indices.len());

        for (loss_slot, expert_plane) in losses.iter_mut().zip(experts) {
            let Some(e_row) = expert_plane.get(row_off..row_off + n_assets) else {
                *loss_slot = 0.5;
                continue;
            };
            xs.clear();
            ys.clear();
            for (&i, &yv) in valid_indices.iter().zip(&valid_y) {
                let xv = e_row.get(i).copied().unwrap_or(f64::NAN);
                if xv.is_finite() {
                    xs.push(xv);
                    ys.push(yv);
                }
            }
            if xs.len() < config.min_obs {
                *loss_slot = 0.5;
                continue;
            }
            let ic = match config.loss {
                OnlineLossKind::RankIc => spearman_rank_ic(&xs, &ys),
            };
            if let Some(val) = ic {
                any_valid_expert = true;
                *loss_slot = (0.5 * (1.0 - val)).clamp(0.0, 1.0);
            } else {
                *loss_slot = 0.5;
            }
        }

        if !any_valid_expert {
            return;
        }

        match config.method {
            OnlineExpertMethod::FixedShare => {
                for ((&w, &loss), logit_slot) in self
                    .weights
                    .iter()
                    .zip(&losses)
                    .zip(&mut self.scratch_logits)
                {
                    let w_clamped = w.max(1e-300);
                    *logit_slot = w_clamped.ln() - config.eta * loss;
                }
                softmax_in_place(&self.scratch_logits, &mut self.scratch_v);
                let uniform_share = config.alpha_share / (n_experts as f64);
                let keep = 1.0 - config.alpha_share;
                for (w_slot, &v) in self.weights.iter_mut().zip(&self.scratch_v) {
                    *w_slot = keep * v + uniform_share;
                }
            }
            OnlineExpertMethod::DiscountedMwu => {
                for ((cum_slot, &loss), logit_slot) in self
                    .cum_loss
                    .iter_mut()
                    .zip(&losses)
                    .zip(&mut self.scratch_logits)
                {
                    *cum_slot = config.discount * *cum_slot + loss;
                    *logit_slot = -config.eta * *cum_slot;
                }
                softmax_in_place(&self.scratch_logits, &mut self.weights);
            }
        }
        self.n_updates += 1;
    }
}

fn validate_panel_inputs(
    experts: &[&[f64]],
    labels: &[f64],
    mask: Option<&[bool]>,
    n_dates: usize,
    n_assets: usize,
    config: &OnlineExpertConfig,
) -> Result<usize, StratError> {
    config.validate()?;
    if experts.is_empty() {
        return Err(invalid("online_expert: at least one expert is required"));
    }
    if n_dates == 0 || n_assets == 0 {
        return Err(invalid("online_expert: n_dates and n_assets must be > 0"));
    }
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| invalid("online_expert: n_dates * n_assets overflow"))?;
    if labels.len() != cells {
        return Err(invalid(format!(
            "online_expert: labels length {} != expected {cells}",
            labels.len()
        )));
    }
    for (k, plane) in experts.iter().enumerate() {
        if plane.len() != cells {
            return Err(invalid(format!(
                "online_expert: expert[{k}] length {} != expected {cells}",
                plane.len()
            )));
        }
    }
    if let Some(m) = mask
        && m.len() != cells
    {
        return Err(invalid(format!(
            "online_expert: mask length {} != expected {cells}",
            m.len()
        )));
    }
    Ok(cells)
}

fn score_row_into(
    expert_rows: &[&[f64]],
    weights: &[f64],
    mask_row: Option<&[bool]>,
    post_zscore: bool,
    out: &mut [f64],
) {
    let n_assets = out.len();
    for (i, slot) in out.iter_mut().enumerate().take(n_assets) {
        if mask_row.is_some_and(|m| !m.get(i).copied().unwrap_or(false)) {
            *slot = f64::NAN;
            continue;
        }
        let mut num = 0.0;
        let mut den = 0.0;
        for (&w_k, e_row) in weights.iter().zip(expert_rows) {
            let v = e_row.get(i).copied().unwrap_or(f64::NAN);
            if v.is_finite() {
                num += w_k * v;
                den += w_k;
            }
        }
        *slot = if den > 0.0 { num / den } else { f64::NAN };
    }
    if post_zscore {
        transform_cs_row_in_place(out, FeatureTransformKind::CsZScore);
    }
}

/// Strictly causal PIT online expert stacking over `[n_dates, n_assets]` expert panels (AF-132).
pub fn run_online_expert(
    experts: &[&[f64]],
    labels: &[f64],
    mask: Option<&[bool]>,
    n_dates: usize,
    n_assets: usize,
    start_idx: usize,
    config: &OnlineExpertConfig,
) -> Result<OnlineExpertOutput, StratError> {
    let cells = validate_panel_inputs(experts, labels, mask, n_dates, n_assets, config)?;
    let n_experts = experts.len();
    let mut scores = vec![f64::NAN; cells];
    let mut weights_out = vec![f64::NAN; n_dates * n_experts];
    let mut n_eff = vec![f64::NAN; n_dates];

    if start_idx >= n_dates {
        return Ok(OnlineExpertOutput {
            scores,
            weights: weights_out,
            n_eff,
            n_updates: 0,
        });
    }

    let mut state = OnlineExpertState::new(n_experts);
    let mut next_update_s = start_idx;
    let mut expert_row_slices: Vec<&[f64]> = Vec::with_capacity(n_experts);

    for (t, neff_slot) in n_eff.iter_mut().enumerate().take(n_dates).skip(start_idx) {
        while next_update_s + config.purge_gap <= t {
            state.update_for_date(experts, labels, mask, next_update_s, n_assets, config);
            next_update_s += 1;
        }

        let w_off = t * n_experts;
        if let Some(w_dst) = weights_out.get_mut(w_off..w_off + n_experts) {
            w_dst.copy_from_slice(&state.weights);
        }
        *neff_slot = state.n_eff();

        let row_off = t * n_assets;
        expert_row_slices.clear();
        for plane in experts {
            expert_row_slices.push(plane.get(row_off..row_off + n_assets).unwrap_or_default());
        }
        let m_row = mask.and_then(|m| m.get(row_off..row_off + n_assets));
        if let Some(score_row) = scores.get_mut(row_off..row_off + n_assets) {
            score_row_into(
                &expert_row_slices,
                &state.weights,
                m_row,
                config.post_zscore,
                score_row,
            );
        }
    }

    Ok(OnlineExpertOutput {
        scores,
        weights: weights_out,
        n_eff,
        n_updates: state.n_updates,
    })
}

/// Compute the exact PIT causal expert weights, `n_eff`, and `n_updates` available as of
/// date index `as_of_idx` (applying all valid realized dates `s in start_idx..n_dates`
/// satisfying `s + config.purge_gap <= as_of_idx`).
///
/// Bit-exact with `run_online_expert` at every `as_of_idx < n_dates`, and also supports
/// `as_of_idx >= n_dates` for live next-day scoring in `predict_live` / `run_pseudo_prod`.
#[allow(
    clippy::too_many_arguments,
    reason = "causal PIT online expert evaluation takes explicit panels, labels, mask, shape, start/as-of indices, and config"
)]
pub fn live_weights_as_of(
    experts: &[&[f64]],
    labels: &[f64],
    mask: Option<&[bool]>,
    n_dates: usize,
    n_assets: usize,
    start_idx: usize,
    as_of_idx: usize,
    config: &OnlineExpertConfig,
) -> Result<(Vec<f64>, f64, usize), StratError> {
    validate_panel_inputs(experts, labels, mask, n_dates, n_assets, config)?;
    let mut state = OnlineExpertState::new(experts.len());
    let mut s = start_idx;
    while s < n_dates && s + config.purge_gap <= as_of_idx {
        state.update_for_date(experts, labels, mask, s, n_assets, config);
        s += 1;
    }
    let n_eff = state.n_eff();
    let n_updates = state.n_updates;
    Ok((state.weights, n_eff, n_updates))
}

/// Score a single cross-sectional live row using PIT causal expert `weights`.
///
/// Bit-exact with `run_online_expert(...).scores[t, :]`.
pub fn predict_online_live_row(
    expert_rows: &[&[f64]],
    weights: &[f64],
    mask_row: Option<&[bool]>,
    post_zscore: bool,
) -> Result<Vec<f64>, StratError> {
    let Some(first_row) = expert_rows.first() else {
        return Err(invalid(
            "online_expert: at least one expert row is required",
        ));
    };
    if expert_rows.len() != weights.len() {
        return Err(invalid(format!(
            "online_expert: weights length {} != expert count {}",
            weights.len(),
            expert_rows.len()
        )));
    }
    let n_assets = first_row.len();
    if n_assets == 0 {
        return Err(invalid("online_expert: empty asset row"));
    }
    for (k, row) in expert_rows.iter().enumerate() {
        if row.len() != n_assets {
            return Err(invalid(format!(
                "online_expert: expert_rows[{k}] length {} != expected {n_assets}",
                row.len()
            )));
        }
    }
    if let Some(m) = mask_row
        && m.len() != n_assets
    {
        return Err(invalid(format!(
            "online_expert: mask_row length {} != expected {n_assets}",
            m.len()
        )));
    }
    let mut out = vec![f64::NAN; n_assets];
    score_row_into(expert_rows, weights, mask_row, post_zscore, &mut out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_fixed_share_and_discounted_mwu_exact_oracle() {
        // 4 dates, 6 assets, 2 experts, purge_gap = 1, start_idx = 0.
        // Date 0: expert 0 has perfect +1 Rank-IC (loss=0.0), expert 1 has -1 Rank-IC (loss=1.0).
        // Date 1: expert 0 has -1 Rank-IC (loss=1.0), expert 1 has +1 Rank-IC (loss=0.0).
        // Date 2: expert 0 has +1 Rank-IC (loss=0.0), expert 1 is all NaN (neutral loss=0.5).
        let n_dates = 4;
        let n_assets = 6;
        let mut e0 = vec![0.0; n_dates * n_assets];
        let mut e1 = vec![0.0; n_dates * n_assets];
        let mut y = vec![0.0; n_dates * n_assets];

        for a in 0..n_assets {
            let v = a as f64;
            // t=0: e0 = +v, e1 = -v, y = +v
            e0[a] = v;
            e1[a] = -v;
            y[a] = v;
            // t=1: e0 = -v, e1 = +v, y = +v
            e0[n_assets + a] = -v;
            e1[n_assets + a] = v;
            y[n_assets + a] = v;
            // t=2: e0 = +v, e1 = NaN, y = +v
            e0[2 * n_assets + a] = v;
            e1[2 * n_assets + a] = f64::NAN;
            y[2 * n_assets + a] = v;
            // t=3: scoring row
            e0[3 * n_assets + a] = 2.0 * v;
            e1[3 * n_assets + a] = -v;
            y[3 * n_assets + a] = v;
        }

        let eta = 2.0;
        let alpha = 0.1;
        let cfg_fs = OnlineExpertConfig {
            method: OnlineExpertMethod::FixedShare,
            eta,
            alpha_share: alpha,
            discount: 1.0,
            loss: OnlineLossKind::RankIc,
            purge_gap: 1,
            min_obs: 5,
            post_zscore: false,
        };
        let out_fs =
            run_online_expert(&[&e0, &e1], &y, None, n_dates, n_assets, 0, &cfg_fs).unwrap();
        assert_eq!(out_fs.n_updates, 3);

        // Manual analytical Fixed-Share step-by-step oracle:
        let losses = [[0.0_f64, 1.0], [1.0, 0.0], [0.0, 0.5]];
        let mut w = [0.5_f64, 0.5];
        for t in 0..n_dates {
            if t > 0 {
                let l = losses[t - 1];
                let lv0 = w[0].ln() - eta * l[0];
                let lv1 = w[1].ln() - eta * l[1];
                let m = lv0.max(lv1);
                let ev0 = (lv0 - m).exp();
                let ev1 = (lv1 - m).exp();
                let v0 = ev0 / (ev0 + ev1);
                let v1 = ev1 / (ev0 + ev1);
                w = [
                    (1.0 - alpha) * v0 + alpha / 2.0,
                    (1.0 - alpha) * v1 + alpha / 2.0,
                ];
            }
            assert!((out_fs.weights[t * 2] - w[0]).abs() < 1e-12);
            assert!((out_fs.weights[t * 2 + 1] - w[1]).abs() < 1e-12);
            let expected_neff = 1.0 / (w[0] * w[0] + w[1] * w[1]);
            assert!((out_fs.n_eff[t] - expected_neff).abs() < 1e-12);
        }

        // Manual analytical Discounted-MWU step-by-step oracle:
        let discount = 0.8;
        let cfg_dmwu = OnlineExpertConfig {
            method: OnlineExpertMethod::DiscountedMwu,
            eta,
            alpha_share: 0.0,
            discount,
            loss: OnlineLossKind::RankIc,
            purge_gap: 1,
            min_obs: 5,
            post_zscore: false,
        };
        let out_dmwu =
            run_online_expert(&[&e0, &e1], &y, None, n_dates, n_assets, 0, &cfg_dmwu).unwrap();
        assert_eq!(out_dmwu.n_updates, 3);

        let mut cum = [0.0_f64, 0.0];
        for t in 0..n_dates {
            if t > 0 {
                let l = losses[t - 1];
                cum[0] = discount * cum[0] + l[0];
                cum[1] = discount * cum[1] + l[1];
            }
            let z0 = -eta * cum[0];
            let z1 = -eta * cum[1];
            let m = z0.max(z1);
            let e_0 = (z0 - m).exp();
            let e_1 = (z1 - m).exp();
            let w0 = e_0 / (e_0 + e_1);
            let w1 = e_1 / (e_0 + e_1);
            assert!((out_dmwu.weights[t * 2] - w0).abs() < 1e-12);
            assert!((out_dmwu.weights[t * 2 + 1] - w1).abs() < 1e-12);
        }
    }

    #[test]
    fn truncation_invariance_and_purge_gap_isolation_bit_exact() {
        let n_dates = 25;
        let n_assets = 12;
        let mut e0 = vec![0.0; n_dates * n_assets];
        let mut e1 = vec![0.0; n_dates * n_assets];
        let mut e2 = vec![0.0; n_dates * n_assets];
        let mut y = vec![0.0; n_dates * n_assets];
        let mut mask = vec![true; n_dates * n_assets];

        for t in 0..n_dates {
            for a in 0..n_assets {
                let idx = t * n_assets + a;
                let base = ((a as f64) - 5.5) + 0.1 * ((t % 5) as f64);
                e0[idx] = base;
                e1[idx] = -base + 0.3 * ((a * 7 + t) % 11) as f64;
                e2[idx] = ((a * 3 + t * 2) % 13) as f64;
                y[idx] = if t < 12 { base } else { -base };
                if a == 0 && t % 4 == 0 {
                    mask[idx] = false;
                }
            }
        }

        let cfg = OnlineExpertConfig {
            method: OnlineExpertMethod::FixedShare,
            eta: 3.0,
            alpha_share: 0.05,
            discount: 0.9,
            loss: OnlineLossKind::RankIc,
            purge_gap: 4,
            min_obs: 5,
            post_zscore: true,
        };
        let full = run_online_expert(
            &[&e0, &e1, &e2],
            &y,
            Some(&mask),
            n_dates,
            n_assets,
            2,
            &cfg,
        )
        .unwrap();

        // 1. Truncation invariance (tol = 0.0, bit-exact) at every intermediate cut.
        for t_cut in [5usize, 10, 15, 20] {
            let cut_cells = t_cut * n_assets;
            let trunc = run_online_expert(
                &[&e0[..cut_cells], &e1[..cut_cells], &e2[..cut_cells]],
                &y[..cut_cells],
                Some(&mask[..cut_cells]),
                t_cut,
                n_assets,
                2,
                &cfg,
            )
            .unwrap();
            for i in 0..cut_cells {
                assert_eq!(
                    full.scores[i].to_bits(),
                    trunc.scores[i].to_bits(),
                    "score mismatch at t_cut={t_cut}, cell={i}"
                );
            }
            for i in 0..(t_cut * 3) {
                assert_eq!(
                    full.weights[i].to_bits(),
                    trunc.weights[i].to_bits(),
                    "weight mismatch at t_cut={t_cut}, cell={i}"
                );
            }
            for t in 0..t_cut {
                assert_eq!(full.n_eff[t].to_bits(), trunc.n_eff[t].to_bits());
            }
        }

        // 2. Purge-gap isolation: perturb ALL labels for s > t_probe - purge_gap;
        //    weights, n_eff, and scores at t_probe MUST have 0.0 diff!
        let t_probe = 14;
        let mut y_perturbed = y.clone();
        for s in (t_probe - cfg.purge_gap + 1)..n_dates {
            for a in 0..n_assets {
                y_perturbed[s * n_assets + a] = -1000.0 * ((a + 1) as f64);
            }
        }
        let pert = run_online_expert(
            &[&e0, &e1, &e2],
            &y_perturbed,
            Some(&mask),
            n_dates,
            n_assets,
            2,
            &cfg,
        )
        .unwrap();
        for t in 0..=t_probe {
            for k in 0..3 {
                assert_eq!(
                    full.weights[t * 3 + k].to_bits(),
                    pert.weights[t * 3 + k].to_bits(),
                    "purge gap leaked into weights at t={t}"
                );
            }
            for a in 0..n_assets {
                let idx = t * n_assets + a;
                assert_eq!(
                    full.scores[idx].to_bits(),
                    pert.scores[idx].to_bits(),
                    "purge gap leaked into scores at t={t}, a={a}"
                );
            }
        }

        // 3. Bit-exact parity between live_weights_as_of + predict_online_live_row and run_online_expert.
        for t in 2..n_dates {
            let (lw, lneff, _) = live_weights_as_of(
                &[&e0, &e1, &e2],
                &y,
                Some(&mask),
                n_dates,
                n_assets,
                2,
                t,
                &cfg,
            )
            .unwrap();
            for k in 0..3 {
                assert_eq!(lw[k].to_bits(), full.weights[t * 3 + k].to_bits());
            }
            assert_eq!(lneff.to_bits(), full.n_eff[t].to_bits());

            let off = t * n_assets;
            let live_row = predict_online_live_row(
                &[
                    &e0[off..off + n_assets],
                    &e1[off..off + n_assets],
                    &e2[off..off + n_assets],
                ],
                &lw,
                Some(&mask[off..off + n_assets]),
                cfg.post_zscore,
            )
            .unwrap();
            for a in 0..n_assets {
                assert_eq!(live_row[a].to_bits(), full.scores[off + a].to_bits());
            }
        }
    }

    #[test]
    fn fast_regime_switch_adaptation_and_neff_tracking() {
        // Regime 1 (t=0..20): expert 0 aligns with label (+1 IC), expert 1 anti-aligns (-1 IC).
        // Regime 2 (t=20..40): expert 1 aligns with label (+1 IC), expert 0 anti-aligns (-1 IC).
        let n_dates = 40;
        let n_assets = 10;
        let mut e0 = vec![0.0; n_dates * n_assets];
        let mut e1 = vec![0.0; n_dates * n_assets];
        let mut y = vec![0.0; n_dates * n_assets];

        for t in 0..n_dates {
            for a in 0..n_assets {
                let idx = t * n_assets + a;
                let v = a as f64;
                e0[idx] = v;
                e1[idx] = -v;
                y[idx] = if t < 20 { v } else { -v };
            }
        }

        let cfg = OnlineExpertConfig {
            method: OnlineExpertMethod::FixedShare,
            eta: 2.0,
            alpha_share: 0.05,
            discount: 0.9,
            loss: OnlineLossKind::RankIc,
            purge_gap: 1,
            min_obs: 5,
            post_zscore: false,
        };
        let out = run_online_expert(&[&e0, &e1], &y, None, n_dates, n_assets, 0, &cfg).unwrap();

        // Day 0: uniform -> N_eff == 2.0
        assert!((out.n_eff[0] - 2.0).abs() < 1e-12);
        // End of Regime 1 (t=19): expert 0 dominates (> 0.95), N_eff concentrated near 1.0
        assert!(
            out.weights[19 * 2] > 0.95,
            "w0 at t=19 was {}",
            out.weights[19 * 2]
        );
        assert!(out.n_eff[19] < 1.15, "n_eff at t=19 was {}", out.n_eff[19]);
        // Fast switch in Regime 2 (within 5 days after switch, t=25): expert 1 already dominates (> 0.90)
        assert!(
            out.weights[25 * 2 + 1] > 0.90,
            "w1 at t=25 should dominate quickly, got {}",
            out.weights[25 * 2 + 1]
        );
        // End of Regime 2 (t=39): expert 1 dominates (> 0.95) and N_eff concentrated near 1.0
        assert!(out.weights[39 * 2 + 1] > 0.95);
        assert!(out.n_eff[39] < 1.15);
    }
}
