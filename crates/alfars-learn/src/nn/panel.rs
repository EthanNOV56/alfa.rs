//! Packed active-panel tensor layout, strictly causal training-fold feature standardization,
//! and rank-revealing thin-SVD orthonormal basis `Q_t` precomputation in `f64`.

use so_linalg::{Mat, Par, SvdSolver};

use crate::error::LearnError;
use crate::nn_spec::SubspaceProjectionKind;

const ZERO_VAR_REL_TOL: f64 = 1e-12;
const STD_EPS: f64 = 1e-8;
const SVD_RANK_REL_TOL: f64 = 1e-8;

/// Strictly causal feature standardizer fit on active training cells only (`ddof = 0`).
#[derive(Debug, Clone)]
pub(crate) struct FeatureStandardizer {
    mean: Vec<f64>,
    inv_scale: Vec<f64>,
    zero_col: Vec<bool>,
}

impl FeatureStandardizer {
    pub(crate) fn fit(
        features: &[f64],
        active_mask: &[bool],
        n_dates: usize,
        n_assets: usize,
        n_features: usize,
    ) -> Result<Self, LearnError> {
        let mut count = 0usize;
        let mut mean = vec![0.0; n_features];
        for cell in 0..(n_dates * n_assets) {
            if !active_mask[cell] {
                continue;
            }
            let row = &features[cell * n_features..(cell + 1) * n_features];
            if row.iter().all(|v| v.is_finite()) {
                count += 1;
                for j in 0..n_features {
                    mean[j] += row[j];
                }
            }
        }
        if count == 0 {
            return Err(LearnError::invalid(
                "neural feature standardizer found zero finite active training cells",
            ));
        }
        let nf = count as f64;
        for m in &mut mean {
            *m /= nf;
        }
        let mut corr = vec![0.0; n_features];
        for cell in 0..(n_dates * n_assets) {
            if !active_mask[cell] {
                continue;
            }
            let row = &features[cell * n_features..(cell + 1) * n_features];
            if row.iter().all(|v| v.is_finite()) {
                for j in 0..n_features {
                    corr[j] += row[j] - mean[j];
                }
            }
        }
        for j in 0..n_features {
            mean[j] += corr[j] / nf;
        }
        let mut var = vec![0.0; n_features];
        for cell in 0..(n_dates * n_assets) {
            if !active_mask[cell] {
                continue;
            }
            let row = &features[cell * n_features..(cell + 1) * n_features];
            if row.iter().all(|v| v.is_finite()) {
                for j in 0..n_features {
                    let d = row[j] - mean[j];
                    var[j] += d * d;
                }
            }
        }
        let mut inv_scale = vec![0.0; n_features];
        let mut zero_col = vec![false; n_features];
        for j in 0..n_features {
            let sd = (var[j] / nf).sqrt();
            if sd <= ZERO_VAR_REL_TOL * mean[j].abs().max(1.0) {
                zero_col[j] = true;
            } else {
                inv_scale[j] = 1.0 / (sd + STD_EPS);
            }
        }
        Ok(Self {
            mean,
            inv_scale,
            zero_col,
        })
    }

    pub(crate) fn transform_dense(
        &self,
        features: &[f64],
        active_mask: &[bool],
        n_dates: usize,
        n_assets: usize,
        n_features: usize,
    ) -> Vec<f64> {
        let mut out = vec![0.0; n_dates * n_assets * n_features];
        for cell in 0..(n_dates * n_assets) {
            if !active_mask[cell] {
                continue;
            }
            let src = &features[cell * n_features..(cell + 1) * n_features];
            let dst = &mut out[cell * n_features..(cell + 1) * n_features];
            for j in 0..n_features {
                let v = src[j];
                dst[j] = if self.zero_col[j] || !v.is_finite() {
                    0.0
                } else {
                    (v - self.mean[j]) * self.inv_scale[j]
                };
            }
        }
        out
    }
}

/// Packed active-cell panel with overlap pairs and precomputed `f64` orthonormal projection basis `Q_t`.
#[derive(Debug, Clone)]
pub struct PackedActiveTensor {
    pub n_dates: usize,
    pub n_assets: usize,
    pub n_features: usize,
    /// Packed active feature rows `(n_active_cells, n_features)`.
    pub active_features: Vec<f64>,
    /// Per-date start/end offsets into `active_features` / `active_assets` (length `n_dates + 1`).
    pub date_offsets: Vec<usize>,
    /// Asset index for each packed active entry (length `n_active_cells`).
    pub active_assets: Vec<usize>,
    /// Consecutive-period same-asset overlap pairs `(prev_packed_idx, curr_packed_idx)`.
    pub overlap_pairs: Vec<(usize, usize)>,
    /// Dense `(n_dates, n_assets)` active mask (`0.0` / `1.0`) sanitized for finite features/targets.
    pub dense_mask: Vec<f64>,
    /// Dense `(n_dates, n_assets, n_features)` standardized features (`0.0` on inactive cells).
    pub dense_features: Vec<f64>,
    /// Dense `(n_dates, n_assets)` targets (`0.0` on inactive cells).
    pub dense_targets: Vec<f64>,
    /// Padded maximum projection rank `r_max` across dates (`0` when `SubspaceProjectionKind::None`).
    pub max_basis_rank: usize,
    /// Precomputed `f64` orthonormal basis `Q_t` stored densely as `(n_dates, n_assets, max_basis_rank)`
    /// with zeros on inactive cells and padded rank columns (`Q_pad Q_pad^T == Q_t Q_t^T` identically).
    pub basis_q_dense: Vec<f64>,
    /// Effective retained rank `r_t` per date.
    pub date_ranks: Vec<usize>,
}

/// Compute rank-revealing orthonormal column basis `Q_t` (`n_act x r_t`) in `f64` via thin SVD.
pub(crate) fn orthonormal_basis_svd_f64(
    raw_basis: &[f64],
    n_act: usize,
    basis_cols: usize,
) -> Result<(Vec<f64>, usize), LearnError> {
    if n_act == 0 || basis_cols == 0 {
        return Ok((Vec::new(), 0));
    }
    let mut mat = Mat::<f64>::zeros(n_act, basis_cols);
    for r in 0..n_act {
        for c in 0..basis_cols {
            let v = raw_basis[r * basis_cols + c];
            if !v.is_finite() {
                return Err(LearnError::invalid(format!(
                    "SubspaceProjectionKind::BasisMatrix contains non-finite entry at ({r}, {c})"
                )));
            }
            mat[(r, c)] = v;
        }
    }
    let svd = SvdSolver::factor_thin_with_par(mat.as_ref(), Par::Seq).map_err(|err| {
        LearnError::Model {
            detail: format!("rank-revealing thin SVD for SubspaceProjectionLayer failed: {err}"),
        }
    })?;
    let s = svd.singular_values();
    let d = s.len().min(n_act).min(basis_cols);
    if d == 0 || s[0] <= 0.0 || !s[0].is_finite() {
        return Ok((Vec::new(), 0));
    }
    let tol = SVD_RANK_REL_TOL * s[0];
    let rank = s.iter().take(d).filter(|&&sv| sv > tol).count();
    if rank == 0 {
        return Ok((Vec::new(), 0));
    }
    let u = svd.u();
    let mut q = vec![0.0; n_act * rank];
    for col in 0..rank {
        // Deterministic max-abs positive sign anchor
        let mut max_abs = 0.0;
        let mut sign = 1.0;
        for row in 0..n_act {
            let v = u[(row, col)];
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
                sign = if v < 0.0 { -1.0 } else { 1.0 };
            }
        }
        for row in 0..n_act {
            let v = u[(row, col)] * sign;
            q[row * rank + col] = if v == 0.0 { 0.0 } else { v };
        }
    }
    Ok((q, rank))
}

impl PackedActiveTensor {
    /// Pack a dense panel and precompute its `f64` orthonormal projection bases `Q_t`.
    #[allow(
        clippy::too_many_arguments,
        reason = "packing active neural panel requires explicit standardized features, optional targets, mask, optional raw basis, dimensions, and projection mode"
    )]
    pub fn build(
        std_features: Vec<f64>,
        raw_targets: Option<&[f64]>,
        raw_mask: &[bool],
        raw_basis: Option<&[f64]>,
        n_dates: usize,
        n_assets: usize,
        n_features: usize,
        basis_cols: usize,
        projection: SubspaceProjectionKind,
    ) -> Result<Self, LearnError> {
        let cells = n_dates * n_assets;
        let mut dense_mask = vec![0.0; cells];
        let mut dense_targets = vec![0.0; cells];
        let mut date_offsets = Vec::with_capacity(n_dates + 1);
        date_offsets.push(0);
        let mut active_assets = Vec::new();
        let mut active_features = Vec::new();
        let mut overlap_pairs = Vec::new();

        let mut prev_pos: Vec<Option<usize>> = vec![None; n_assets];
        let mut curr_pos: Vec<Option<usize>> = vec![None; n_assets];

        for t in 0..n_dates {
            curr_pos.fill(None);
            let base = t * n_assets;
            for a in 0..n_assets {
                let cell = base + a;
                let target_ok = raw_targets.is_none_or(|rt| rt[cell].is_finite());
                if raw_mask[cell] && target_ok {
                    dense_mask[cell] = 1.0;
                    if let Some(rt) = raw_targets {
                        dense_targets[cell] = rt[cell];
                    }
                    let packed_idx = active_assets.len();
                    active_assets.push(a);
                    active_features.extend_from_slice(
                        &std_features[cell * n_features..(cell + 1) * n_features],
                    );
                    curr_pos[a] = Some(packed_idx);
                    if let Some(prev_idx) = prev_pos[a] {
                        overlap_pairs.push((prev_idx, packed_idx));
                    }
                }
            }
            date_offsets.push(active_assets.len());
            std::mem::swap(&mut prev_pos, &mut curr_pos);
        }

        let mut date_ranks = vec![0usize; n_dates];
        let mut per_date_q: Vec<Vec<f64>> = Vec::with_capacity(n_dates);
        let mut max_basis_rank = 0usize;

        match projection {
            SubspaceProjectionKind::None => {
                per_date_q.resize_with(n_dates, Vec::new);
            }
            SubspaceProjectionKind::InterceptOnly => {
                max_basis_rank = 1;
                for t in 0..n_dates {
                    let n_act = date_offsets[t + 1] - date_offsets[t];
                    if n_act > 0 {
                        let inv_sqrt = 1.0 / (n_act as f64).sqrt();
                        per_date_q.push(vec![inv_sqrt; n_act]);
                        date_ranks[t] = 1;
                    } else {
                        per_date_q.push(Vec::new());
                    }
                }
            }
            SubspaceProjectionKind::BasisMatrix => {
                let basis = raw_basis.ok_or_else(|| {
                    LearnError::invalid("BasisMatrix projection requires basis slice")
                })?;
                for t in 0..n_dates {
                    let lo = date_offsets[t];
                    let hi = date_offsets[t + 1];
                    let n_act = hi - lo;
                    if n_act == 0 {
                        per_date_q.push(Vec::new());
                        continue;
                    }
                    let mut a_t = Vec::with_capacity(n_act * basis_cols);
                    for &asset in &active_assets[lo..hi] {
                        let b_off = (t * n_assets + asset) * basis_cols;
                        a_t.extend_from_slice(&basis[b_off..b_off + basis_cols]);
                    }
                    let (q_t, rank) = orthonormal_basis_svd_f64(&a_t, n_act, basis_cols)?;
                    date_ranks[t] = rank;
                    max_basis_rank = max_basis_rank.max(rank);
                    per_date_q.push(q_t);
                }
            }
        }

        let mut basis_q_dense = vec![0.0; cells * max_basis_rank];
        if max_basis_rank > 0 {
            for t in 0..n_dates {
                let rank = date_ranks[t];
                if rank == 0 {
                    continue;
                }
                let lo = date_offsets[t];
                let hi = date_offsets[t + 1];
                let q_t = &per_date_q[t];
                for (row_idx, &asset) in active_assets[lo..hi].iter().enumerate() {
                    let dst_off = (t * n_assets + asset) * max_basis_rank;
                    let src_off = row_idx * rank;
                    basis_q_dense[dst_off..dst_off + rank]
                        .copy_from_slice(&q_t[src_off..src_off + rank]);
                }
            }
        }

        Ok(Self {
            n_dates,
            n_assets,
            n_features,
            active_features,
            date_offsets,
            active_assets,
            overlap_pairs,
            dense_mask,
            dense_features: std_features,
            dense_targets,
            max_basis_rank,
            basis_q_dense,
            date_ranks,
        })
    }

    #[must_use]
    pub const fn n_active(&self) -> usize {
        self.active_assets.len()
    }
}

/// Build strictly causal sliding sequences of shape `(n_dates * n_assets, seq_len, n_features)`
/// where sequence `(t, i)` reads only dates `<= t`, warming the first `seq_len - 1` dates from
/// the trailing standardized `prefix_features` rows (if any) rather than zero-resetting across
/// a `train -> eval` boundary.
#[allow(
    clippy::too_many_arguments,
    reason = "causal sequence builder takes explicit optional prefix history, eval features, and panel/sequence dimensions"
)]
pub(crate) fn build_causal_sequences_with_history(
    prefix_features: Option<(&[f64], usize)>,
    dense_features: &[f64],
    n_dates: usize,
    n_assets: usize,
    n_features: usize,
    seq_len: usize,
) -> Vec<f64> {
    let hist_len = prefix_features.map_or(0, |(_, n_pre)| n_pre.min(seq_len.saturating_sub(1)));
    let hist_start = prefix_features.map_or(0, |(_, n_pre)| n_pre.saturating_sub(hist_len));
    let mut seqs = vec![0.0; n_dates * n_assets * seq_len * n_features];
    for t in 0..n_dates {
        let vt = hist_len + t;
        let valid_len = (vt + 1).min(seq_len);
        let pad = seq_len - valid_len;
        let first_vt = vt + 1 - valid_len;
        for a in 0..n_assets {
            let batch_idx = t * n_assets + a;
            for step in 0..valid_len {
                let src_vt = first_vt + step;
                let dst_off = (batch_idx * seq_len + (pad + step)) * n_features;
                if src_vt < hist_len {
                    if let Some((pre_feats, _)) = prefix_features {
                        let src_t = hist_start + src_vt;
                        let src_off = (src_t * n_assets + a) * n_features;
                        seqs[dst_off..dst_off + n_features]
                            .copy_from_slice(&pre_feats[src_off..src_off + n_features]);
                    }
                } else {
                    let src_t = src_vt - hist_len;
                    let src_off = (src_t * n_assets + a) * n_features;
                    seqs[dst_off..dst_off + n_features]
                        .copy_from_slice(&dense_features[src_off..src_off + n_features]);
                }
            }
        }
    }
    seqs
}
