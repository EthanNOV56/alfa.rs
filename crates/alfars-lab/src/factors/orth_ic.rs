//! Batch orthogonalized cross-sectional Rank IC evaluation (`orth_ic`).
//!
//! Computes a shared per-date Frisch-Waugh-Lovell (FWL) orthonormal basis $Q_t$ over
//! conditioning basis factors (plus optional cross-sectional intercept), projects candidate
//! factors onto the orthogonal complement $(I - Q_t Q_t^\top)$ strictly on active masked
//! assets (re-orthonormalizing on the exact observed subset $S_{t,k}$ whenever a candidate
//! has partial missingness), and evaluates Rayon-parallel multi-horizon Rank IC, Newey-West
//! HAC inference, and Benjamini-Hochberg FDR q-values under strict `effective_cutoff <= lab.cutoff`.

use std::collections::HashMap;
use std::time::Instant;

use alfars_core::ids::InstrumentId;
use alfars_core::time::{ResearchCutoff, TradingDate};
use alfars_diag::{bh_fdr_nan_safe, hac_inference, rank_ic, two_sided_normal_p};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::matrix::eval_raw_factor_matrix;
use super::postprocess::PostprocessMask;
use crate::data::factor_record::FactorValueRecord;
use crate::error::LabError;
use crate::parallel::Workers;
use crate::session::AlfarsLab;

const BASIS_RANK_TOL: f64 = 1e-12;

/// Request configuration for [`evaluate_batch_orthogonal_ic`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchOrthIcRequest {
    /// Forward return horizons in trading sessions (each `>= 1`).
    pub horizons: Vec<usize>,
    /// Optional inclusive `[start, end]` research evaluation window (must be `<= cutoff`).
    pub window: Option<(TradingDate, TradingDate)>,
    /// Optional explicit OOS cutoff date (must be `<= lab.cutoff`).
    pub cutoff: Option<TradingDate>,
    /// Minimum active cross-sectional assets per date (`>= 3`).
    pub min_obs: usize,
    /// Minimum valid scored days required to report summary statistics (`>= 2`).
    pub min_days: usize,
    /// Optional explicit Newey-West/Bartlett HAC lag override (`None` defaults to `horizon - 1`).
    pub hac_lags: Option<usize>,
    /// Prepend a constant cross-sectional intercept column to the FWL conditioning basis (default `true`).
    pub include_intercept: bool,
    /// Also orthogonalize forward returns against the same basis before ranking (default `false`).
    pub orthogonalize_returns: bool,
    /// Price field used to compute forward returns (`P[t + h] / P[t] - 1.0`, default `"close"`).
    pub price_field: String,
}

impl Default for BatchOrthIcRequest {
    fn default() -> Self {
        Self {
            horizons: vec![1, 5, 20],
            window: None,
            cutoff: None,
            min_obs: 10,
            min_days: 5,
            hac_lags: None,
            include_intercept: true,
            orthogonalize_returns: false,
            price_field: "close".to_string(),
        }
    }
}

/// One `(factor_name, horizon)` summary row inside [`BatchOrthIcReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchOrthIcRow {
    pub factor_name: String,
    pub horizon: usize,
    pub n_days: usize,
    pub mean_ic: f64,
    pub ic_std: f64,
    pub ic_ir: f64,
    pub t_stat_hac: f64,
    pub p_value_hac: f64,
    pub q_value_bh: f64,
}

/// Multi-factor, multi-horizon orthogonalized Rank IC report with BH-FDR q-values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchOrthIcReport {
    pub rows: Vec<BatchOrthIcRow>,
    pub basis_names: Vec<String>,
    pub horizons: Vec<usize>,
    pub n_factors: usize,
    pub elapsed_ms: f64,
}

/// Pre-aligned factor slice view onto the common `(admitted_dates, ref_instruments)` grid.
struct AlignedGridView<'a> {
    n_src_assets: usize,
    row_map: Vec<Option<usize>>,
    col_map: Vec<Option<usize>>,
    values: &'a [Option<f64>],
    missing: &'a [Option<alfars_contracts::market::missing::MissingReason>],
}

impl<'a> AlignedGridView<'a> {
    fn build(
        rec: &'a FactorValueRecord,
        ref_dates: &[TradingDate],
        admitted_ref_rows: &[usize],
        ref_instruments: &[InstrumentId],
    ) -> Self {
        let panel = rec.panel();
        let row_map = if rec.dates() == ref_dates {
            admitted_ref_rows.iter().copied().map(Some).collect()
        } else {
            let d_idx: HashMap<TradingDate, usize> = rec
                .dates()
                .iter()
                .copied()
                .enumerate()
                .map(|(i, d)| (d, i))
                .collect();
            admitted_ref_rows
                .iter()
                .map(|&r| ref_dates.get(r).and_then(|d| d_idx.get(d).copied()))
                .collect()
        };
        let col_map = if rec.instruments() == ref_instruments {
            (0..ref_instruments.len()).map(Some).collect()
        } else {
            let i_idx: HashMap<InstrumentId, usize> = rec
                .instruments()
                .iter()
                .copied()
                .enumerate()
                .map(|(i, id)| (id, i))
                .collect();
            ref_instruments
                .iter()
                .map(|id| i_idx.get(id).copied())
                .collect()
        };
        Self {
            n_src_assets: rec.instruments().len(),
            row_map,
            col_map,
            values: &panel.values,
            missing: &panel.missing,
        }
    }

    #[inline]
    fn get(&self, t_idx: usize, a: usize) -> Option<f64> {
        let sr = (*self.row_map.get(t_idx)?)?;
        let sc = (*self.col_map.get(a)?)?;
        let idx = sr * self.n_src_assets + sc;
        if self.missing.get(idx)?.is_some() {
            return None;
        }
        let v = (*self.values.get(idx)?)?;
        v.is_finite().then_some(v)
    }
}

/// Rank-revealing orthonormal basis columns via two-pass Modified Gram-Schmidt (MGS2) in `f64`.
///
/// `raw_cols` contains column vectors of identical length `m`. Returns orthonormal columns `Q`
/// (`Q^T Q = I_r` to machine precision) discarding near-collinear directions cleanly.
fn orthonormalize_columns_mgs2(raw_cols: &[Vec<f64>], m: usize) -> Vec<Vec<f64>> {
    if m == 0 || raw_cols.is_empty() {
        return Vec::new();
    }
    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(raw_cols.len());
    for col in raw_cols {
        if col.len() != m {
            continue;
        }
        let init_norm = col.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if !init_norm.is_finite() || init_norm <= BASIS_RANK_TOL {
            continue;
        }
        let mut v = col.clone();
        // Two-pass Modified Gram-Schmidt for full numerical orthogonality.
        for _ in 0..2 {
            for q in &q_cols {
                let dot: f64 = v.iter().zip(q).map(|(&a, &b)| a * b).sum();
                for (vi, &qi) in v.iter_mut().zip(q) {
                    *vi -= dot * qi;
                }
            }
        }
        let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm.is_finite() && norm > BASIS_RANK_TOL * init_norm.max(1.0) {
            let inv = 1.0 / norm;
            for vi in &mut v {
                *vi *= inv;
            }
            q_cols.push(v);
        }
    }
    q_cols
}

/// Two-pass projection of `vec` onto the orthogonal complement `(I - Q Q^T) vec` in `O(m * r)`.
///
/// Returns `None` if `vec` lies inside `span(Q)` up to floating-point roundoff
/// (`||vec_orth||_2 <= 1e-11 * ||vec||_2`), preventing rank-IC ranking of `1e-15` IEEE-754 noise.
fn project_orthogonal_checked(vec: &[f64], q_cols: &[Vec<f64>]) -> Option<Vec<f64>> {
    let raw_norm = vec.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if !raw_norm.is_finite() || raw_norm <= 1e-15 {
        return None;
    }
    let mut out = vec.to_vec();
    for _ in 0..2 {
        for q in q_cols {
            let dot: f64 = out.iter().zip(q).map(|(&a, &b)| a * b).sum();
            for (oi, &qi) in out.iter_mut().zip(q) {
                *oi -= dot * qi;
            }
        }
    }
    let orth_norm = out.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if !orth_norm.is_finite() || orth_norm <= 1e-11 * raw_norm {
        return None;
    }
    Some(out)
}

fn has_dispersion(vals: &[f64]) -> bool {
    let m = vals.len();
    if m < 2 {
        return false;
    }
    let scale = vals.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if !scale.is_finite() || scale <= 1e-15 {
        return false;
    }
    let mean = vals.iter().sum::<f64>() / (m as f64);
    let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (m as f64);
    var.sqrt() > 1e-12 * scale
}

/// Evaluate orthogonalized cross-sectional Rank IC across `K` candidate factors and
/// `H` forward horizons sharing a single per-date FWL basis orthogonalization pass.
pub fn evaluate_batch_orthogonal_ic(
    lab: &mut AlfarsLab,
    factors: &[(String, &FactorValueRecord)],
    basis: &[(String, &FactorValueRecord)],
    mask: Option<&PostprocessMask>,
    req: &BatchOrthIcRequest,
    max_threads: Option<usize>,
) -> Result<BatchOrthIcReport, LabError> {
    let t0 = Instant::now();
    lab.ensure_open()?;

    if req.horizons.is_empty() || req.horizons.contains(&0) {
        return Err(LabError::Internal(
            "BatchOrthIcRequest.horizons must be non-empty with entries >= 1".into(),
        ));
    }
    if req.price_field.trim().is_empty() {
        return Err(LabError::Internal(
            "BatchOrthIcRequest.price_field must be non-empty".into(),
        ));
    }

    let (lab_cutoff_ts, _) = lab.epoch_snapshot().ok_or_else(|| LabError::Lookahead {
        detail: "evaluate_batch_orthogonal_ic requires cutoff (call lab.set_cutoff(...))".into(),
    })?;
    let lab_rc = ResearchCutoff::at(lab_cutoff_ts);

    if let Some(req_cutoff) = req.cutoff
        && !lab_rc.admits_research_date(req_cutoff)
    {
        return Err(LabError::Lookahead {
            detail: "evaluate_batch_orthogonal_ic cutoff exceeds lab.cutoff".into(),
        });
    }
    if let Some((w_start, w_end)) = req.window {
        if w_start > w_end {
            return Err(LabError::Internal(
                "evaluate_batch_orthogonal_ic window start > end".into(),
            ));
        }
        if !lab_rc.admits_research_date(w_end) {
            return Err(LabError::Lookahead {
                detail: "evaluate_batch_orthogonal_ic window end exceeds lab.cutoff".into(),
            });
        }
        if let Some(req_cutoff) = req.cutoff
            && w_end > req_cutoff
        {
            return Err(LabError::Lookahead {
                detail: "evaluate_batch_orthogonal_ic window end exceeds requested cutoff".into(),
            });
        }
    }

    let basis_names: Vec<String> = basis.iter().map(|(n, _)| n.clone()).collect();
    for (name, rec) in factors {
        if rec.lag_sessions() != 1 {
            return Err(LabError::Lookahead {
                detail: format!(
                    "evaluate_batch_orthogonal_ic factor {name:?} requires lag_sessions == 1, got {}",
                    rec.lag_sessions()
                ),
            });
        }
    }
    for (name, rec) in basis {
        if rec.lag_sessions() != 1 {
            return Err(LabError::Lookahead {
                detail: format!(
                    "evaluate_batch_orthogonal_ic basis factor {name:?} requires lag_sessions == 1, got {}",
                    rec.lag_sessions()
                ),
            });
        }
    }
    let k_factors = factors.len();
    let n_horizons = req.horizons.len();

    let Some((_, first_rec)) = factors.first() else {
        return Ok(BatchOrthIcReport {
            rows: Vec::new(),
            basis_names,
            horizons: req.horizons.clone(),
            n_factors: 0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    };

    let ref_dates = first_rec.dates().to_vec();
    let ref_instruments = first_rec.instruments().to_vec();
    let n_ref_dates = ref_dates.len();
    let n_assets = ref_instruments.len();
    let ref_cells = n_ref_dates
        .checked_mul(n_assets)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "evaluate_batch_orthogonal_ic D*N overflow".into(),
        })?;
    if let Some(m) = mask
        && m.lagged_active.len() != ref_cells
    {
        return Err(LabError::Internal(format!(
            "orth_ic mask {:?} length {} != D*N ({ref_cells})",
            m.label,
            m.lagged_active.len()
        )));
    }

    // Admitted evaluation dates strictly <= effective_cutoff.
    let admitted_ref_rows: Vec<usize> = ref_dates
        .iter()
        .enumerate()
        .filter_map(|(r, &d)| {
            if !lab_rc.admits_research_date(d) {
                return None;
            }
            if let Some(c) = req.cutoff
                && d > c
            {
                return None;
            }
            if let Some((ws, we)) = req.window
                && (d < ws || d > we)
            {
                return None;
            }
            Some(r)
        })
        .collect();

    // Load unlagged prices strictly <= effective_cutoff for forward return construction.
    let eff_bytes = lab.budget_max_bytes().unwrap_or(4_294_967_296);
    let eff_threads = max_threads.or_else(|| lab.budget_max_threads());
    let raw_px = eval_raw_factor_matrix(
        lab,
        &req.price_field,
        "long",
        None,
        None,
        first_rec.market(),
        eff_bytes,
        eff_threads,
    )?;
    let px_d_map: HashMap<TradingDate, usize> = raw_px
        .dates
        .iter()
        .copied()
        .enumerate()
        .map(|(i, d)| (d, i))
        .collect();
    let px_i_map: HashMap<InstrumentId, usize> = raw_px
        .instruments
        .iter()
        .copied()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let px_cols = raw_px.instruments.len();
    let mut prices = vec![f64::NAN; ref_cells];
    for (r, &d) in ref_dates.iter().enumerate() {
        // Strictly block any price beyond effective cutoff.
        if !lab_rc.admits_research_date(d) || req.cutoff.is_some_and(|c| d > c) {
            continue;
        }
        let Some(&pr) = px_d_map.get(&d) else {
            continue;
        };
        for (a, &id) in ref_instruments.iter().enumerate() {
            if let Some(&pc) = px_i_map.get(&id) {
                let v = raw_px.values[pr * px_cols + pc];
                if v.is_finite() && v > 0.0 {
                    prices[r * n_assets + a] = v;
                }
            }
        }
    }

    let factor_views: Vec<AlignedGridView<'_>> = factors
        .iter()
        .map(|(_, rec)| {
            AlignedGridView::build(rec, &ref_dates, &admitted_ref_rows, &ref_instruments)
        })
        .collect();
    let basis_views: Vec<AlignedGridView<'_>> = basis
        .iter()
        .map(|(_, rec)| {
            AlignedGridView::build(rec, &ref_dates, &admitted_ref_rows, &ref_instruments)
        })
        .collect();

    let n_admitted = admitted_ref_rows.len();
    let eff_min_obs = req.min_obs.max(3);
    let eff_min_days = req.min_days.max(2);
    let include_intercept = req.include_intercept;
    let orth_returns = req.orthogonalize_returns;
    let forward_step = req.price_field.trim() != "close";
    let horizons = &req.horizons;

    // Per-date parallel evaluation: builds shared basis Q_t ONCE per date and evaluates
    // all (factor, horizon) pairs deterministically in chronological order.
    let eval_date = |t_idx: usize| -> Vec<Option<f64>> {
        let mut date_ics = vec![None; k_factors * n_horizons];
        let Some(&ref_r) = admitted_ref_rows.get(t_idx) else {
            return date_ics;
        };
        let mask_row = mask.and_then(|m| {
            m.lagged_active
                .get(ref_r * n_assets..(ref_r + 1) * n_assets)
        });

        // 1. Identify base active assets where mask == true and all basis factors are finite.
        let mut base_assets: Vec<usize> = Vec::with_capacity(n_assets);
        let n_basis = basis_views.len();
        let mut basis_vals_by_col: Vec<Vec<f64>> =
            (0..n_basis).map(|_| Vec::with_capacity(n_assets)).collect();
        for a in 0..n_assets {
            if let Some(mr) = mask_row
                && !mr.get(a).copied().unwrap_or(false)
            {
                continue;
            }
            let mut all_b_ok = true;
            for bv in &basis_views {
                if bv.get(t_idx, a).is_none() {
                    all_b_ok = false;
                    break;
                }
            }
            if !all_b_ok {
                continue;
            }
            base_assets.push(a);
            for (j, bv) in basis_views.iter().enumerate() {
                basis_vals_by_col[j].push(bv.get(t_idx, a).unwrap_or(0.0));
            }
        }
        let m_base = base_assets.len();
        if m_base < eff_min_obs {
            return date_ics;
        }

        // Build shared orthonormal basis Q_t once on `base_assets`.
        let mut raw_basis_cols: Vec<Vec<f64>> =
            Vec::with_capacity(n_basis + usize::from(include_intercept));
        if include_intercept {
            raw_basis_cols.push(vec![1.0_f64; m_base]);
        }
        raw_basis_cols.extend(basis_vals_by_col);
        let q_shared = orthonormalize_columns_mgs2(&raw_basis_cols, m_base);

        // Precompute per-horizon forward return vectors over `base_assets`.
        // Matching `alfars_diag::ic::summarize_rank_ic_streaming`:
        // - For `"close"` (`forward_step == false`), a `lag_sessions == 1` factor at `ref_r` is
        //   formed at `close[ref_r - 1]`, so horizon-`h` return is `close[ref_r - 1 + h] / close[ref_r - 1] - 1`.
        // - For post-decision execution fields (`"open"`, `"vwap"`, etc., `forward_step == true`),
        //   the earliest causal entry is day `ref_r`, so horizon-`h` return is `P[ref_r + h] / P[ref_r] - 1`.
        let mut fwd_rets_per_h: Vec<Option<Vec<Option<f64>>>> = Vec::with_capacity(n_horizons);
        for &h in horizons {
            let p0_row = if forward_step {
                Some(ref_r)
            } else {
                ref_r.checked_sub(1)
            };
            let p1_row = p0_row.and_then(|r0| r0.checked_add(h));
            let Some((r0, r1)) = p0_row.zip(p1_row).filter(|&(_, r1)| r1 < n_ref_dates) else {
                fwd_rets_per_h.push(None);
                continue;
            };
            let mut ret_vec = Vec::with_capacity(m_base);
            let mut finite_cnt = 0usize;
            for &a in &base_assets {
                let p0 = prices[r0 * n_assets + a];
                let p1 = prices[r1 * n_assets + a];
                if p0.is_finite() && p0 > 0.0 && p1.is_finite() && p1 > 0.0 {
                    ret_vec.push(Some(p1 / p0 - 1.0));
                    finite_cnt += 1;
                } else {
                    ret_vec.push(None);
                }
            }
            if finite_cnt >= eff_min_obs {
                fwd_rets_per_h.push(Some(ret_vec));
            } else {
                fwd_rets_per_h.push(None);
            }
        }

        // 2. Evaluate all K candidate factors against all H horizons.
        for (f_idx, fview) in factor_views.iter().enumerate() {
            let mut f_base = Vec::with_capacity(m_base);
            let mut f_all_present = true;
            for &a in &base_assets {
                let val = fview.get(t_idx, a);
                if val.is_none() {
                    f_all_present = false;
                }
                f_base.push(val);
            }

            // Fast path: factor is complete across `base_assets` -> project once with shared Q_t!
            let f_orth_full: Option<Option<Vec<f64>>> = if f_all_present {
                let raw_f: Vec<f64> = f_base.iter().map(|v| v.unwrap_or(0.0)).collect();
                Some(project_orthogonal_checked(&raw_f, &q_shared))
            } else {
                None
            };

            for (h_idx, ret_opt) in fwd_rets_per_h.iter().enumerate() {
                let Some(ret_vec) = ret_opt.as_ref() else {
                    continue;
                };
                // Check if both factor and forward return are complete on `base_assets`.
                let ret_all_present = ret_vec.iter().all(Option::is_some);
                let ic_opt = if let Some(ref f_orth_opt) = f_orth_full
                    && ret_all_present
                {
                    if let Some(f_orth) = f_orth_opt {
                        let raw_r: Vec<f64> = ret_vec.iter().map(|v| v.unwrap_or(0.0)).collect();
                        let r_eval_opt = if orth_returns {
                            project_orthogonal_checked(&raw_r, &q_shared)
                        } else {
                            Some(raw_r)
                        };
                        r_eval_opt.and_then(|r_eval| {
                            if has_dispersion(f_orth) && has_dispersion(&r_eval) {
                                rank_ic(f_orth, &r_eval)
                            } else {
                                None
                            }
                        })
                    } else {
                        None
                    }
                } else {
                    // Exact FWL on the strict observed intersection subset S_{t,k,h}.
                    let mut sub_pos = Vec::with_capacity(m_base);
                    let mut sub_f = Vec::with_capacity(m_base);
                    let mut sub_r = Vec::with_capacity(m_base);
                    for pos in 0..m_base {
                        if let (Some(fv), Some(rv)) = (f_base[pos], ret_vec[pos]) {
                            sub_pos.push(pos);
                            sub_f.push(fv);
                            sub_r.push(rv);
                        }
                    }
                    let m_sub = sub_pos.len();
                    if m_sub < eff_min_obs {
                        None
                    } else {
                        let sub_basis_cols: Vec<Vec<f64>> = raw_basis_cols
                            .iter()
                            .map(|col| sub_pos.iter().map(|&p| col[p]).collect())
                            .collect();
                        let q_sub = orthonormalize_columns_mgs2(&sub_basis_cols, m_sub);
                        let f_orth_opt = project_orthogonal_checked(&sub_f, &q_sub);
                        let r_eval_opt = if orth_returns {
                            project_orthogonal_checked(&sub_r, &q_sub)
                        } else {
                            Some(sub_r)
                        };
                        f_orth_opt.zip(r_eval_opt).and_then(|(f_orth, r_eval)| {
                            if has_dispersion(&f_orth) && has_dispersion(&r_eval) {
                                rank_ic(&f_orth, &r_eval)
                            } else {
                                None
                            }
                        })
                    }
                };
                date_ics[f_idx * n_horizons + h_idx] = ic_opt;
            }
        }
        date_ics
    };

    let workers = Workers::resolve(eff_threads, true)?
        .capped(n_admitted.max(1))
        .count();
    let per_date: Vec<Vec<Option<f64>>> = if workers <= 1 || n_admitted < 2 {
        (0..n_admitted).map(eval_date).collect()
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(|e| LabError::Internal(format!("evaluate_batch_orthogonal_ic pool: {e}")))?;
        pool.install(|| (0..n_admitted).into_par_iter().map(eval_date).collect())
    };

    // Chronological aggregation + Newey-West HAC inference + BH-FDR q-values.
    let mut rows = Vec::with_capacity(k_factors * n_horizons);
    let mut p_values = Vec::with_capacity(k_factors * n_horizons);

    for (f_idx, (f_name, _)) in factors.iter().enumerate() {
        for (h_idx, &horizon) in horizons.iter().enumerate() {
            let slot = f_idx * n_horizons + h_idx;
            let series: Vec<f64> = per_date
                .iter()
                .filter_map(|row| row.get(slot).copied().flatten())
                .filter(|v| v.is_finite())
                .collect();
            let n_days = series.len();
            if n_days < eff_min_days {
                rows.push(BatchOrthIcRow {
                    factor_name: f_name.clone(),
                    horizon,
                    n_days,
                    mean_ic: f64::NAN,
                    ic_std: f64::NAN,
                    ic_ir: f64::NAN,
                    t_stat_hac: f64::NAN,
                    p_value_hac: f64::NAN,
                    q_value_bh: f64::NAN,
                });
                p_values.push(f64::NAN);
                continue;
            }
            let nf = n_days as f64;
            let mean_ic = series.iter().sum::<f64>() / nf;
            let var = series.iter().map(|&v| (v - mean_ic).powi(2)).sum::<f64>() / (nf - 1.0);
            let ic_std = var.max(0.0).sqrt();
            let ic_ir = if ic_std > 1e-12 {
                mean_ic / ic_std
            } else {
                0.0
            };
            let lag = req
                .hac_lags
                .unwrap_or_else(|| horizon.saturating_sub(1))
                .min(n_days.saturating_sub(1));
            let (t_stat_hac, p_value_hac) = match hac_inference(&series, lag) {
                Ok(h_res) => (h_res.statistic, h_res.raw_two_sided_p_value),
                Err(_) => {
                    let t_iid = if ic_std > 1e-12 {
                        mean_ic / (ic_std / nf.sqrt())
                    } else {
                        0.0
                    };
                    (t_iid, two_sided_normal_p(t_iid))
                }
            };
            p_values.push(p_value_hac);
            rows.push(BatchOrthIcRow {
                factor_name: f_name.clone(),
                horizon,
                n_days,
                mean_ic,
                ic_std,
                ic_ir,
                t_stat_hac,
                p_value_hac,
                q_value_bh: f64::NAN,
            });
        }
    }

    let q_values = bh_fdr_nan_safe(&p_values);
    for (row, &q) in rows.iter_mut().zip(&q_values) {
        row.q_value_bh = q;
    }

    Ok(BatchOrthIcReport {
        rows,
        basis_names,
        horizons: req.horizons.clone(),
        n_factors: k_factors,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}
