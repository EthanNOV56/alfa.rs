//! Cross-sectional pairwise factor correlation matrix (`AF-074`).
//!
//! Computes exact daily cross-sectional Spearman (tie-averaged rank) or Pearson
//! correlation matrices across `K` factors over active in-mask assets within a
//! strict `effective_cutoff <= lab.cutoff` OOS boundary.

use std::collections::HashMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use alfars_core::ids::InstrumentId;
use alfars_core::time::{ResearchCutoff, TradingDate};

use super::AlfarsLab;
use super::error::LabError;
use super::factor_postprocess::PostprocessMask;
use super::records::FactorValueRecord;
use super::strat_lgbm_research::parallel::Workers;

/// Correlation estimator used per cross-sectional trade date.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FactorCorrMethod {
    /// Tie-handled average-rank Pearson correlation (Spearman's rho).
    #[default]
    Spearman,
    /// Linear cross-sectional Pearson correlation.
    Pearson,
}

/// Request parameters for [`compute_factor_corr_matrix`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactorCorrRequest {
    pub method: FactorCorrMethod,
    pub window: Option<(TradingDate, TradingDate)>,
    pub min_obs: usize,
    pub min_days: usize,
    pub cutoff: Option<TradingDate>,
}

impl Default for FactorCorrRequest {
    fn default() -> Self {
        Self {
            method: FactorCorrMethod::Spearman,
            window: None,
            min_obs: 30,
            min_days: 20,
            cutoff: None,
        }
    }
}

/// Symmetric `K x K` row-major factor correlation matrix report.
#[derive(Debug, Clone, PartialEq)]
pub struct FactorCorrMatrixReport {
    pub names: Vec<String>,
    /// Row-major `K x K` mean daily cross-sectional correlations (`NaN` if `< min_days`).
    pub values: Vec<f64>,
    /// Row-major `K x K` count of valid trade dates per pair / diagonal.
    pub valid_days: Vec<usize>,
    pub method: FactorCorrMethod,
    /// Maximum `|values[i*K + j]|` across finite off-diagonal pairs (`i != j`), or `NaN` if none.
    pub max_abs_offdiag: f64,
}

/// Returns `true` when `vals` has non-degenerate dispersion above the
/// scale-relative IEEE-754 floor (`1e-12 * max(|x|)`).
fn has_nondegenerate_dispersion(vals: &[f64]) -> bool {
    let m = vals.len();
    if m < 2 {
        return false;
    }
    let scale = vals.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if !scale.is_finite() || scale == 0.0 {
        return false;
    }
    let mean = vals.iter().sum::<f64>() / (m as f64);
    let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (m as f64);
    let sd = var.sqrt();
    sd.is_finite() && sd > 1e-12 * scale
}

/// Compute Pearson correlation with scale-relative variance floor.
fn pearson_corr(xs: &[f64], ys: &[f64]) -> Option<f64> {
    let m = xs.len();
    if m < 2 || ys.len() != m {
        return None;
    }
    let x_scale = xs.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let y_scale = ys.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if !x_scale.is_finite() || !y_scale.is_finite() || x_scale == 0.0 || y_scale == 0.0 {
        return None;
    }
    let m_f = m as f64;
    let mean_x = xs.iter().sum::<f64>() / m_f;
    let mean_y = ys.iter().sum::<f64>() / m_f;

    let mut sxx = 0.0_f64;
    let mut syy = 0.0_f64;
    let mut sxy = 0.0_f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mean_x;
        let dy = y - mean_y;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    let sd_x = (sxx / m_f).sqrt();
    let sd_y = (syy / m_f).sqrt();
    if !sd_x.is_finite() || !sd_y.is_finite() || sd_x <= 1e-12 * x_scale || sd_y <= 1e-12 * y_scale
    {
        return None;
    }
    let denom = (sxx * syy).sqrt();
    if !denom.is_finite() || denom <= 0.0 {
        return None;
    }
    let r = (sxy / denom).clamp(-1.0, 1.0);
    if r.is_finite() { Some(r) } else { None }
}

/// Average-rank transformation canonicalizing `-0.0 -> +0.0` before sorting.
fn average_ranks(vals: &[f64]) -> Vec<f64> {
    let m = vals.len();
    let mut order: Vec<(f64, usize)> = vals
        .iter()
        .enumerate()
        .map(|(k, &v)| (if v == 0.0 { 0.0 } else { v }, k))
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut ranks = vec![0.0_f64; m];
    let mut i = 0usize;
    while let Some(&(val_i, _)) = order.get(i) {
        let bits_i = val_i.to_bits();
        let mut j = i + 1;
        while let Some(&(val_j, _)) = order.get(j) {
            if val_j.to_bits() != bits_i {
                break;
            }
            j += 1;
        }
        let avg = 0.5 * ((i + j - 1) as f64);
        if let Some(group) = order.get(i..j) {
            for &(_, orig_idx) in group {
                if let Some(slot) = ranks.get_mut(orig_idx) {
                    *slot = avg;
                }
            }
        }
        i = j;
    }
    ranks
}

/// Compute Spearman rank correlation with exact average-rank tie handling and
/// scale-relative pre-rank dispersion guard.
fn spearman_corr(xs: &[f64], ys: &[f64]) -> Option<f64> {
    if !has_nondegenerate_dispersion(xs) || !has_nondegenerate_dispersion(ys) {
        return None;
    }
    let rx = average_ranks(xs);
    let ry = average_ranks(ys);
    pearson_corr(&rx, &ry)
}

/// Pre-aligned index mapping for a single factor onto the common `(dates, instruments)` grid.
struct AlignedFactorView<'a> {
    n_src_assets: usize,
    /// `row_map[t]` gives the source row index for admitted common date `t` (or `None`).
    row_map: Vec<Option<usize>>,
    /// `col_map[a]` gives the source asset column index for common asset `a` (or `None`).
    col_map: Vec<Option<usize>>,
    values: &'a [Option<f64>],
    missing: &'a [Option<alfars_contracts::market::missing::MissingReason>],
}

impl<'a> AlignedFactorView<'a> {
    #[inline]
    fn get(&self, row_t: usize, col_a: usize) -> Option<f64> {
        let sr = (*self.row_map.get(row_t)?)?;
        let sc = (*self.col_map.get(col_a)?)?;
        let idx = sr * self.n_src_assets + sc;
        if self.missing.get(idx)?.is_some() {
            return None;
        }
        let v = (*self.values.get(idx)?)?;
        if v.is_finite() { Some(v) } else { None }
    }
}

/// Compute the symmetric `K x K` cross-sectional correlation matrix across
/// `factors` (`AF-074`), strictly enforcing `effective_cutoff <= lab.cutoff`.
pub fn compute_factor_corr_matrix(
    lab: &AlfarsLab,
    factors: &[(String, &FactorValueRecord)],
    mask: Option<&PostprocessMask>,
    req: &FactorCorrRequest,
    max_threads: Option<usize>,
) -> Result<FactorCorrMatrixReport, LabError> {
    lab.ensure_open()?;

    // Strict OOS firewall: require lab.cutoff and reject any requested cutoff or
    // window end date beyond lab.cutoff.
    let (lab_cutoff_ts, _) = lab.epoch_snapshot().ok_or_else(|| LabError::Lookahead {
        detail: "compute_factor_corr_matrix requires cutoff (call lab.set_cutoff(...))".into(),
    })?;
    let lab_rc = ResearchCutoff::at(lab_cutoff_ts);

    let fmt_td = |td: alfars_core::time::TradingDate| {
        alfars_core::time::Date::try_from(td)
            .and_then(chrono::NaiveDate::try_from)
            .map_or_else(|_| format!("day({})", td.days()), |nd| nd.to_string())
    };
    if let Some(req_cutoff) = req.cutoff
        && !lab_rc.admits_research_date(req_cutoff)
    {
        return Err(LabError::Lookahead {
            detail: format!(
                "compute_factor_corr_matrix cutoff ({}) exceeds lab.cutoff",
                fmt_td(req_cutoff)
            ),
        });
    }
    if let Some((w_start, w_end)) = req.window {
        if w_start > w_end {
            return Err(LabError::Internal(format!(
                "compute_factor_corr_matrix window start ({}) > end ({})",
                fmt_td(w_start),
                fmt_td(w_end)
            )));
        }
        if !lab_rc.admits_research_date(w_end) {
            return Err(LabError::Lookahead {
                detail: format!(
                    "compute_factor_corr_matrix window end ({}) exceeds lab.cutoff",
                    fmt_td(w_end)
                ),
            });
        }
        if let Some(req_cutoff) = req.cutoff
            && w_end > req_cutoff
        {
            return Err(LabError::Lookahead {
                detail: format!(
                    "compute_factor_corr_matrix window end ({}) exceeds requested cutoff ({})",
                    fmt_td(w_end),
                    fmt_td(req_cutoff)
                ),
            });
        }
    }

    let k = factors.len();
    let names: Vec<String> = factors.iter().map(|(n, _)| n.clone()).collect();
    let Some((_, first_rec)) = factors.first() else {
        return Ok(FactorCorrMatrixReport {
            names,
            values: Vec::new(),
            valid_days: Vec::new(),
            method: req.method,
            max_abs_offdiag: f64::NAN,
        });
    };

    // Use the first factor's (dates, instruments) as the reference axis (required if
    // `mask` is supplied; other factors are aligned onto this grid cleanly).
    let ref_dates = first_rec.dates();
    let ref_instruments = first_rec.instruments();
    let n_ref_dates = ref_dates.len();
    let n_assets = ref_instruments.len();
    let ref_cells = n_ref_dates
        .checked_mul(n_assets)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "factor_corr D*N overflow".into(),
        })?;
    if let Some(m) = mask
        && m.lagged_active.len() != ref_cells
    {
        return Err(LabError::Internal(format!(
            "factor_corr mask {:?} length {} != D*N ({ref_cells})",
            m.label,
            m.lagged_active.len()
        )));
    }

    // Determine admitted date indices on `ref_dates`.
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
            if let Some((w_start, w_end)) = req.window
                && (d < w_start || d > w_end)
            {
                return None;
            }
            Some(r)
        })
        .collect();

    let n_admitted = admitted_ref_rows.len();
    let eff_min_obs = req.min_obs.max(2);
    let eff_min_days = req.min_days.max(1);

    if n_admitted == 0 || n_assets < eff_min_obs {
        return Ok(FactorCorrMatrixReport {
            names,
            values: vec![f64::NAN; k * k],
            valid_days: vec![0; k * k],
            method: req.method,
            max_abs_offdiag: f64::NAN,
        });
    }

    // Build aligned views for all K factors.
    let views: Vec<AlignedFactorView<'_>> = factors
        .iter()
        .map(|(_, rec)| {
            let panel = rec.panel();
            let same_dates = rec.dates() == ref_dates;
            let same_insts = rec.instruments() == ref_instruments;
            let row_map: Vec<Option<usize>> = if same_dates {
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
            let col_map: Vec<Option<usize>> = if same_insts {
                (0..n_assets).map(Some).collect()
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
            AlignedFactorView {
                n_src_assets: rec.instruments().len(),
                row_map,
                col_map,
                values: &panel.values,
                missing: &panel.missing,
            }
        })
        .collect();

    let n_pairs = k * k.saturating_sub(1) / 2;
    let method = req.method;

    // Evaluate each admitted date independently in parallel and aggregate in
    // chronological order for bit-for-bit determinism across thread counts.
    struct DateCorrSlice {
        diag_valid: Vec<bool>,
        pair_corrs: Vec<Option<f64>>,
    }

    let eval_date = |t_idx: usize| -> DateCorrSlice {
        let mask_row = admitted_ref_rows.get(t_idx).and_then(|&ref_r| {
            mask.and_then(|m| {
                m.lagged_active
                    .get(ref_r * n_assets..(ref_r + 1) * n_assets)
            })
        });

        // Pre-extract each factor's masked values for this date once.
        let mut factor_rows: Vec<Vec<Option<f64>>> = Vec::with_capacity(k);
        let mut diag_valid = vec![false; k];
        let mut scratch_vals: Vec<f64> = Vec::with_capacity(n_assets);

        for (view, diag_slot) in views.iter().zip(diag_valid.iter_mut()) {
            let mut row = vec![None; n_assets];
            scratch_vals.clear();
            for (a, cell) in row.iter_mut().enumerate() {
                if let Some(mr) = mask_row
                    && !mr.get(a).copied().unwrap_or(false)
                {
                    continue;
                }
                if let Some(v) = view.get(t_idx, a) {
                    *cell = Some(v);
                    scratch_vals.push(v);
                }
            }
            if scratch_vals.len() >= eff_min_obs && has_nondegenerate_dispersion(&scratch_vals) {
                *diag_slot = true;
            }
            factor_rows.push(row);
        }

        let mut pair_corrs = vec![None; n_pairs];
        let mut xs: Vec<f64> = Vec::with_capacity(n_assets);
        let mut ys: Vec<f64> = Vec::with_capacity(n_assets);
        let mut p_idx = 0usize;
        for (i, ri) in factor_rows.iter().enumerate() {
            if let Some(rest) = factor_rows.get((i + 1)..) {
                for rj in rest {
                    xs.clear();
                    ys.clear();
                    for (&vx_opt, &vy_opt) in ri.iter().zip(rj.iter()) {
                        if let (Some(vx), Some(vy)) = (vx_opt, vy_opt) {
                            xs.push(vx);
                            ys.push(vy);
                        }
                    }
                    if xs.len() >= eff_min_obs
                        && let Some(slot) = pair_corrs.get_mut(p_idx)
                    {
                        *slot = match method {
                            FactorCorrMethod::Spearman => spearman_corr(&xs, &ys),
                            FactorCorrMethod::Pearson => pearson_corr(&xs, &ys),
                        };
                    }
                    p_idx += 1;
                }
            }
        }

        DateCorrSlice {
            diag_valid,
            pair_corrs,
        }
    };

    let workers = Workers::resolve(max_threads, true)?
        .capped(n_admitted.max(1))
        .count();
    let per_date: Vec<DateCorrSlice> = if workers <= 1 || n_admitted < 2 {
        (0..n_admitted).map(eval_date).collect()
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(|e| LabError::Internal(format!("compute_factor_corr_matrix pool: {e}")))?;
        pool.install(|| (0..n_admitted).into_par_iter().map(eval_date).collect())
    };

    let mut diag_counts = vec![0usize; k];
    let mut pair_sums = vec![0.0_f64; n_pairs];
    let mut pair_counts = vec![0usize; n_pairs];

    for slice in &per_date {
        for (&valid, count) in slice.diag_valid.iter().zip(diag_counts.iter_mut()) {
            if valid {
                *count += 1;
            }
        }
        for ((&corr_opt, sum_slot), count_slot) in slice
            .pair_corrs
            .iter()
            .zip(pair_sums.iter_mut())
            .zip(pair_counts.iter_mut())
        {
            if let Some(r) = corr_opt {
                *sum_slot += r;
                *count_slot += 1;
            }
        }
    }

    let mut values = vec![f64::NAN; k * k];
    let mut valid_days = vec![0usize; k * k];
    let mut max_abs_offdiag = f64::NAN;

    for (i, &cnt) in diag_counts.iter().enumerate() {
        let diag_idx = i * k + i;
        if let Some(slot) = valid_days.get_mut(diag_idx) {
            *slot = cnt;
        }
        if cnt >= eff_min_days
            && let Some(slot) = values.get_mut(diag_idx)
        {
            *slot = 1.0;
        }
    }

    let mut p_idx = 0usize;
    for i in 0..k {
        for j in (i + 1)..k {
            let cnt = pair_counts.get(p_idx).copied().unwrap_or(0);
            if let Some(slot) = valid_days.get_mut(i * k + j) {
                *slot = cnt;
            }
            if let Some(slot) = valid_days.get_mut(j * k + i) {
                *slot = cnt;
            }
            if cnt >= eff_min_days
                && let Some(&pair_sum) = pair_sums.get(p_idx)
            {
                let avg = (pair_sum / (cnt as f64)).clamp(-1.0, 1.0);
                if let Some(slot) = values.get_mut(i * k + j) {
                    *slot = avg;
                }
                if let Some(slot) = values.get_mut(j * k + i) {
                    *slot = avg;
                }
                let abs_val = avg.abs();
                if max_abs_offdiag.is_nan() || abs_val > max_abs_offdiag {
                    max_abs_offdiag = abs_val;
                }
            }
            p_idx += 1;
        }
    }

    Ok(FactorCorrMatrixReport {
        names,
        values,
        valid_days,
        method,
        max_abs_offdiag,
    })
}
