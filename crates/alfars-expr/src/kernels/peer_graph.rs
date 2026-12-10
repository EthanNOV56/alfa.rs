//! Cross-sectional peer weighted averages and causal rolling correlation-graph
//! operators (`cs_peer_wmean`, `cs_mean_abs_tscorr`, `cs_topk_corr_mean`,
//! `cs_topk_corr_csad`) (AF-069).
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy pairwise correlation-graph matrix loops"
)]

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use super::group::partition_by_finite_key;

/// Within-`(t, grp)` weighted mean with optional leave-one-out (`exclude_self`).
///
/// Assumes caller has already applied active-universe masking (non-members have
/// `NaN` in `val`/`grp`/`w`). Null/non-finite `grp` rows receive `NaN` and never
/// form a synthetic null group.
pub(crate) fn cs_peer_wmean_row(
    val: &[f64],
    grp: &[f64],
    w: Option<&[f64]>,
    exclude_self: bool,
) -> Vec<f64> {
    let n = val.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || grp.len() != n || w.is_some_and(|wgts| wgts.len() != n) {
        return out;
    }

    for group in partition_by_finite_key(grp) {
        let mut sum_w = 0.0_f64;
        let mut sum_wv = 0.0_f64;
        let mut valid_count = 0usize;
        for &idx in &group {
            let v = val.get(idx).copied().unwrap_or(f64::NAN);
            let wi = w.map_or(1.0, |wgts| wgts.get(idx).copied().unwrap_or(f64::NAN));
            if v.is_finite() && wi.is_finite() && wi > 0.0 {
                sum_w += wi;
                sum_wv += wi * v;
                valid_count += 1;
            }
        }
        if valid_count == 0 || !(sum_w > 0.0 && sum_w.is_finite()) {
            continue;
        }

        for &idx in &group {
            let v = val.get(idx).copied().unwrap_or(f64::NAN);
            let wi = w.map_or(1.0, |wgts| wgts.get(idx).copied().unwrap_or(f64::NAN));
            let self_valid = v.is_finite() && wi.is_finite() && wi > 0.0;
            let res = if !exclude_self || !self_valid {
                sum_wv / sum_w
            } else if valid_count <= 1 {
                f64::NAN
            } else {
                let rem_w = sum_w - wi;
                if rem_w > 1e-12 * sum_w && rem_w > 0.0 {
                    (sum_wv - wi * v) / rem_w
                } else {
                    // Exact peer recomputation avoids cancellation when self weight dominates.
                    let mut pw = 0.0_f64;
                    let mut pwv = 0.0_f64;
                    for &other in &group {
                        if other == idx {
                            continue;
                        }
                        let ov = val.get(other).copied().unwrap_or(f64::NAN);
                        let ow = w.map_or(1.0, |wgts| wgts.get(other).copied().unwrap_or(f64::NAN));
                        if ov.is_finite() && ow.is_finite() && ow > 0.0 {
                            pw += ow;
                            pwv += ow * ov;
                        }
                    }
                    if pw > 0.0 { pwv / pw } else { f64::NAN }
                }
            };
            if res.is_finite()
                && let Some(slot) = out.get_mut(idx)
            {
                *slot = res;
            }
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CorrGraphKind {
    MeanAbsCorr,
    TopKMean { k: usize },
    TopKCsad { k: usize },
}

/// Pairwise Pearson correlation over jointly finite `(a[s], b[s])` with scale-relative
/// variance floors. Returns `None` when joint count `< min_n` or either series is constant.
#[inline]
fn pairwise_pearson_joint(a: &[f64], b: &[f64], min_n: usize) -> Option<f64> {
    let mut cnt = 0usize;
    let mut sum_a = 0.0_f64;
    let mut sum_b = 0.0_f64;
    let mut sum_abs_a = 0.0_f64;
    let mut sum_abs_b = 0.0_f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        if va.is_finite() && vb.is_finite() {
            cnt += 1;
            sum_a += va;
            sum_b += vb;
            sum_abs_a += va.abs();
            sum_abs_b += vb.abs();
        }
    }
    if cnt < min_n {
        return None;
    }
    let nf = cnt as f64;
    let ma = sum_a / nf;
    let mb = sum_b / nf;
    let floor_a = 1e-30_f64.max(nf * (1e-12 * (sum_abs_a / nf)).powi(2));
    let floor_b = 1e-30_f64.max(nf * (1e-12 * (sum_abs_b / nf)).powi(2));
    let mut saa = 0.0_f64;
    let mut sbb = 0.0_f64;
    let mut sab = 0.0_f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        if va.is_finite() && vb.is_finite() {
            let da = va - ma;
            let db = vb - mb;
            saa += da * da;
            sbb += db * db;
            sab += da * db;
        }
    }
    if !saa.is_finite() || !sbb.is_finite() || saa <= floor_a || sbb <= floor_b {
        return None;
    }
    let rho = sab / (saa * sbb).sqrt();
    if rho.is_finite() {
        Some(rho.clamp(-1.0, 1.0))
    } else {
        None
    }
}

/// Strictly causal panel-level dynamic correlation-graph computation parallelized
/// across dates `t in 0..n_rows`.
///
/// `active_mask`: optional row-major `(n_rows * n_instr)` boolean mask (`1` = active
/// member on date `t`, `0` = excluded).
pub(crate) fn panel_corr_graph(
    ret: ArrayView2<'_, f64>,
    w: usize,
    min_samples: usize,
    kind: CorrGraphKind,
    active_mask: Option<&[u8]>,
) -> Array2<f64> {
    let (n_rows, n_instr) = ret.dim();
    let mut out_flat = vec![f64::NAN; n_rows * n_instr];
    if n_rows == 0 || n_instr < 2 || w < 2 {
        return Array2::from_shape_vec((n_rows, n_instr), out_flat)
            .unwrap_or_else(|_| Array2::from_elem((n_rows, n_instr), f64::NAN));
    }
    let min_n = min_samples.max(2);
    let require_current_finite = !matches!(kind, CorrGraphKind::MeanAbsCorr);

    // Column-major copy of returns so each asset's rolling slice `[start..=t]` is contiguous.
    let cols: Vec<Vec<f64>> = (0..n_instr).map(|c| ret.column(c).to_vec()).collect();

    out_flat
        .par_chunks_mut(n_instr)
        .enumerate()
        .for_each(|(t, out_row)| {
            let start = t + 1 - w.min(t + 1);
            let win_len = t + 1 - start;
            if win_len < min_n {
                return;
            }
            let mask_row = active_mask.and_then(|m| m.get(t * n_instr..(t + 1) * n_instr));

            // Gather active assets on date `t` with >= min_n finite observations in `[start..=t]`.
            struct AssetSeries<'a> {
                col: usize,
                slice: &'a [f64],
                full_unit: Option<Vec<f64>>,
            }

            let mut assets: Vec<AssetSeries<'_>> = Vec::with_capacity(n_instr);
            for (c, col_vec) in cols.iter().enumerate() {
                if let Some(mr) = mask_row
                    && mr.get(c).copied() == Some(0)
                {
                    continue;
                }
                if require_current_finite && !col_vec.get(t).copied().is_some_and(f64::is_finite) {
                    continue;
                }
                let Some(slice) = col_vec.get(start..=t) else {
                    continue;
                };
                let mut finite_cnt = 0usize;
                let mut sum = 0.0_f64;
                let mut sum_abs = 0.0_f64;
                for &v in slice {
                    if v.is_finite() {
                        finite_cnt += 1;
                        sum += v;
                        sum_abs += v.abs();
                    }
                }
                if finite_cnt < min_n {
                    continue;
                }
                let full_unit = if finite_cnt == win_len {
                    let nf = win_len as f64;
                    let mean = sum / nf;
                    let floor = 1e-30_f64.max(nf * (1e-12 * (sum_abs / nf)).powi(2));
                    let mut centered = Vec::with_capacity(win_len);
                    let mut ss = 0.0_f64;
                    for &v in slice {
                        let d = v - mean;
                        ss += d * d;
                        centered.push(d);
                    }
                    if ss.is_finite() && ss > floor {
                        let inv = 1.0 / ss.sqrt();
                        for d in &mut centered {
                            *d *= inv;
                        }
                        Some(centered)
                    } else {
                        // Constant full series has undefined correlation with every peer.
                        continue;
                    }
                } else {
                    None
                };
                assets.push(AssetSeries {
                    col: c,
                    slice,
                    full_unit,
                });
            }

            let m = assets.len();
            if m < 2 {
                return;
            }

            match kind {
                CorrGraphKind::MeanAbsCorr => {
                    let mut sum_abs_rho = vec![0.0_f64; m];
                    let mut peer_cnt = vec![0usize; m];
                    for (i, asset_i) in assets.iter().enumerate() {
                        for (offset, asset_j) in assets.iter().skip(i + 1).enumerate() {
                            let j = i + 1 + offset;
                            let rho = match (&asset_i.full_unit, &asset_j.full_unit) {
                                (Some(ui), Some(uj)) => {
                                    let dot: f64 =
                                        ui.iter().zip(uj.iter()).map(|(&a, &b)| a * b).sum();
                                    dot.is_finite().then(|| dot.clamp(-1.0, 1.0))
                                }
                                _ => pairwise_pearson_joint(asset_i.slice, asset_j.slice, min_n),
                            };
                            if let Some(r) = rho {
                                let ar = r.abs();
                                if let Some(s) = sum_abs_rho.get_mut(i) {
                                    *s += ar;
                                }
                                if let Some(cnt) = peer_cnt.get_mut(i) {
                                    *cnt += 1;
                                }
                                if let Some(s) = sum_abs_rho.get_mut(j) {
                                    *s += ar;
                                }
                                if let Some(cnt) = peer_cnt.get_mut(j) {
                                    *cnt += 1;
                                }
                            }
                        }
                    }
                    for ((asset, &sum_r), &cnt) in
                        assets.iter().zip(sum_abs_rho.iter()).zip(peer_cnt.iter())
                    {
                        if cnt > 0
                            && let Some(slot) = out_row.get_mut(asset.col)
                        {
                            *slot = sum_r / (cnt as f64);
                        }
                    }
                }
                CorrGraphKind::TopKMean { k } | CorrGraphKind::TopKCsad { k } => {
                    let mut adj: Vec<Vec<(f64, usize)>> = vec![Vec::new(); m];
                    for (i, asset_i) in assets.iter().enumerate() {
                        for (offset, asset_j) in assets.iter().skip(i + 1).enumerate() {
                            let j = i + 1 + offset;
                            let rho = match (&asset_i.full_unit, &asset_j.full_unit) {
                                (Some(ui), Some(uj)) => {
                                    let dot: f64 =
                                        ui.iter().zip(uj.iter()).map(|(&a, &b)| a * b).sum();
                                    dot.is_finite().then(|| dot.clamp(-1.0, 1.0))
                                }
                                _ => pairwise_pearson_joint(asset_i.slice, asset_j.slice, min_n),
                            };
                            if let Some(r) = rho {
                                if let Some(list) = adj.get_mut(i) {
                                    list.push((r, asset_j.col));
                                }
                                if let Some(list) = adj.get_mut(j) {
                                    list.push((r, asset_i.col));
                                }
                            }
                        }
                    }
                    let is_csad = matches!(kind, CorrGraphKind::TopKCsad { .. });
                    for (asset, peers) in assets.iter().zip(adj.iter_mut()) {
                        if peers.is_empty() {
                            continue;
                        }
                        peers.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                        let k_eff = k.min(peers.len());
                        let top_peers = peers.get(..k_eff).unwrap_or_default();
                        if !is_csad {
                            let sum: f64 = top_peers
                                .iter()
                                .map(|&(_, peer_col)| {
                                    cols.get(peer_col)
                                        .and_then(|col| col.get(t))
                                        .copied()
                                        .unwrap_or(f64::NAN)
                                })
                                .sum();
                            if let Some(slot) = out_row.get_mut(asset.col) {
                                *slot = sum / (k_eff as f64);
                            }
                        } else {
                            let g_size = (k_eff + 1) as f64;
                            let self_ret = cols
                                .get(asset.col)
                                .and_then(|col| col.get(t))
                                .copied()
                                .unwrap_or(f64::NAN);
                            let mut sum = self_ret;
                            for &(_, peer_col) in top_peers {
                                sum += cols
                                    .get(peer_col)
                                    .and_then(|col| col.get(t))
                                    .copied()
                                    .unwrap_or(f64::NAN);
                            }
                            let mean_g = sum / g_size;
                            let mut csad = (self_ret - mean_g).abs();
                            for &(_, peer_col) in top_peers {
                                let pr = cols
                                    .get(peer_col)
                                    .and_then(|col| col.get(t))
                                    .copied()
                                    .unwrap_or(f64::NAN);
                                csad += (pr - mean_g).abs();
                            }
                            if let Some(slot) = out_row.get_mut(asset.col) {
                                *slot = csad / g_size;
                            }
                        }
                    }
                }
            }
        });

    Array2::from_shape_vec((n_rows, n_instr), out_flat)
        .unwrap_or_else(|_| Array2::from_elem((n_rows, n_instr), f64::NAN))
}
