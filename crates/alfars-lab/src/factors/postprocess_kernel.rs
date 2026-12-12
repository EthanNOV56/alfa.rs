//! Pure stateless cross-sectional postprocessing configuration specs, $O(N)$
//! FWL neutralization row kernels, and daily-style precondition checks.

use std::collections::HashMap;

use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::{DateRange, ResearchCtx};
use alfars_expr::kernels::cs::{
    CsStandardizeMode, CsWinsorizeMode, FwlRowBasis, standardize_row_in_place,
    winsorize_row_in_place,
};

use crate::error::LabError;
use crate::session::state::IndustrySpec;

// ---------------------------------------------------------------------------
// Postprocess configuration specifications
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WinsorizeSpec {
    /// Scaled MAD: clamp to `[median - k * 1.4826 * MAD, median + k * 1.4826 * MAD]`.
    Mad(f64),
    /// Standard deviation: clamp to `[mean - k * std, mean + k * std]`.
    Sigma(f64),
    /// Cross-sectional empirical quantile clipping `[q_lo, q_hi]`.
    Quantile(f64, f64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizeSpec {
    CircMv,
    TotalMv,
    CircMvNl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegressWeightSpec {
    Ols,
    SqrtMv,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingIndustryPolicy {
    Drop,
    OtherBucket,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StandardizeSpec {
    ZScore,
    Rank,
    RankGauss,
}

#[derive(Debug, Clone)]
pub struct PostprocessConfig {
    pub winsorize: Option<WinsorizeSpec>,
    pub industry: Option<IndustrySpec>,
    pub size: Option<SizeSpec>,
    pub weights: RegressWeightSpec,
    pub missing_industry: MissingIndustryPolicy,
    pub standardize: Option<StandardizeSpec>,
}

impl Default for PostprocessConfig {
    fn default() -> Self {
        Self {
            winsorize: Some(WinsorizeSpec::Mad(5.0)),
            industry: Some(IndustrySpec::SwL1),
            size: Some(SizeSpec::CircMv),
            weights: RegressWeightSpec::Ols,
            missing_industry: MissingIndustryPolicy::Drop,
            standardize: Some(StandardizeSpec::ZScore),
        }
    }
}

impl PostprocessConfig {
    pub fn validate(&self) -> Result<(), LabError> {
        if let Some(w) = self.winsorize {
            match w {
                WinsorizeSpec::Mad(k) | WinsorizeSpec::Sigma(k) => {
                    if !k.is_finite() || k <= 0.0 {
                        return Err(LabError::Internal(format!(
                            "winsorize threshold must be finite positive (got {k})"
                        )));
                    }
                }
                WinsorizeSpec::Quantile(lo, hi) => {
                    if !lo.is_finite()
                        || !hi.is_finite()
                        || !(0.0..=1.0).contains(&lo)
                        || !(0.0..=1.0).contains(&hi)
                        || lo >= hi
                    {
                        return Err(LabError::Internal(format!(
                            "winsorize quantile bounds must satisfy 0 <= lo < hi <= 1 (got {lo}, {hi})"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn canonical_label(&self) -> String {
        let w = match self.winsorize {
            None => "none".to_string(),
            Some(WinsorizeSpec::Mad(k)) => format!("mad({k:.3})"),
            Some(WinsorizeSpec::Sigma(k)) => format!("sigma({k:.3})"),
            Some(WinsorizeSpec::Quantile(lo, hi)) => format!("quantile({lo:.4},{hi:.4})"),
        };
        let ind = match self.industry {
            None => "none",
            Some(IndustrySpec::SwL1) => "sw_l1",
            Some(IndustrySpec::SwL2) => "sw_l2",
        };
        let sz = match self.size {
            None => "none",
            Some(SizeSpec::CircMv) => "log_circ_mv",
            Some(SizeSpec::TotalMv) => "log_total_mv",
            Some(SizeSpec::CircMvNl) => "log_circ_mv_nl",
        };
        let wt = match self.weights {
            RegressWeightSpec::Ols => "ols",
            RegressWeightSpec::SqrtMv => "sqrt_mv",
        };
        let miss = match self.missing_industry {
            MissingIndustryPolicy::Drop => "drop",
            MissingIndustryPolicy::OtherBucket => "other",
        };
        let std_s = match self.standardize {
            None => "none",
            Some(StandardizeSpec::ZScore) => "zscore",
            Some(StandardizeSpec::Rank) => "rank",
            Some(StandardizeSpec::RankGauss) => "rank_gauss",
        };
        format!("postprocess(w={w},ind={ind},size={sz},wt={wt},miss={miss},std={std_s})")
    }

    pub(crate) fn mv_field(&self) -> Option<&'static str> {
        match self.size {
            Some(SizeSpec::CircMv | SizeSpec::CircMvNl) => Some("circ_mv"),
            Some(SizeSpec::TotalMv) => Some("total_mv"),
            None => match self.weights {
                RegressWeightSpec::SqrtMv => Some("circ_mv"),
                RegressWeightSpec::Ols => None,
            },
        }
    }

    pub(crate) fn size_term_count(&self) -> usize {
        match self.size {
            None => 0,
            Some(SizeSpec::CircMv | SizeSpec::TotalMv) => 1,
            Some(SizeSpec::CircMvNl) => 2,
        }
    }
}

// ---------------------------------------------------------------------------
// Stateless cross-sectional row postprocessing kernels
// ---------------------------------------------------------------------------

/// Custom continuous neutralization covariate (strictly 1-session lagged so
/// row `t` holds `cov[t - 1]`, matching `Factor.lag_sessions == 1`).
#[derive(Debug, Clone)]
pub struct PostprocessCovariate {
    pub label: String,
    pub lagged_values: Vec<f64>,
}

/// Custom per-(date, instrument) dynamic PIT mask for post-processing
/// (strictly 1-session lagged so row `t` holds `mask[t - 1]`).
#[derive(Debug, Clone)]
pub struct PostprocessMask {
    pub label: String,
    pub lagged_active: Vec<bool>,
}

/// Process a single cross-sectional row `t >= 1` purely in memory.
///
/// Writes `out_val[i] = Some(v)` / `out_miss[i] = None` for surviving cells,
/// preserves `MissingReason::NotInUniverse` (and any original missing reason)
/// for inactive cells, and emits `MissingReason::Missing` for active cells
/// dropped by missing industry / size / covariate / singleton bucket (`grp_counts[g] < 2`).
#[allow(
    clippy::too_many_arguments,
    reason = "cross-sectional postprocessing kernel binds row values, masks, covariates, and FWL basis"
)]
pub fn postprocess_cross_section_row(
    in_values: &[Option<f64>],
    in_missing: &[Option<MissingReason>],
    lagged_mv_row: Option<&[f64]>,
    lagged_ind_row: Option<&[i16]>,
    n_industries: usize,
    cfg: &PostprocessConfig,
    out_values: &mut [Option<f64>],
    out_missing: &mut [Option<MissingReason>],
) {
    postprocess_cross_section_row_ext(
        in_values,
        in_missing,
        lagged_mv_row,
        lagged_ind_row,
        n_industries,
        &[],
        None,
        cfg,
        out_values,
        out_missing,
    );
}

pub(super) fn build_fwl_row_basis(
    active_idx: &[usize],
    lagged_mv_row: Option<&[f64]>,
    lagged_ind_row: Option<&[i16]>,
    n_industries: usize,
    extra_cov_rows: &[&[f64]],
    cfg: &PostprocessConfig,
) -> FwlRowBasis {
    let n_assets = active_idx.iter().copied().max().map_or(0, |m| m + 1);
    let total_buckets = if cfg.industry.is_some() {
        n_industries + usize::from(cfg.missing_industry == MissingIndustryPolicy::OtherBucket)
    } else {
        1
    };

    let group_ids: Option<Vec<Option<usize>>> = cfg.industry.map(|_| {
        let mut gids = vec![None; n_assets];
        for &asset_i in active_idx {
            let raw_code = lagged_ind_row
                .and_then(|row| row.get(asset_i).copied())
                .unwrap_or(-1_i16);
            gids[asset_i] = if raw_code >= 0 && (raw_code as usize) < n_industries {
                Some(raw_code as usize)
            } else {
                match cfg.missing_industry {
                    MissingIndustryPolicy::Drop => None,
                    MissingIndustryPolicy::OtherBucket => Some(n_industries),
                }
            };
        }
        gids
    });

    let weights: Option<Vec<f64>> = (cfg.weights == RegressWeightSpec::SqrtMv).then(|| {
        let mut w_vec = vec![f64::NAN; n_assets];
        for &asset_i in active_idx {
            let mv = lagged_mv_row
                .and_then(|row| row.get(asset_i).copied())
                .unwrap_or(f64::NAN);
            if mv.is_finite() && mv > 0.0 {
                w_vec[asset_i] = mv.sqrt();
            }
        }
        w_vec
    });

    let log_mv: Option<Vec<f64>> = cfg.size.map(|_| {
        let mut lmv = vec![f64::NAN; n_assets];
        for &asset_i in active_idx {
            let mv = lagged_mv_row
                .and_then(|row| row.get(asset_i).copied())
                .unwrap_or(f64::NAN);
            if mv.is_finite() && mv > 0.0 {
                lmv[asset_i] = mv.ln();
            }
        }
        lmv
    });

    let nl_cubic: Option<Vec<f64>> = matches!(cfg.size, Some(SizeSpec::CircMvNl)).then(|| {
        let mut cubic = vec![f64::NAN; n_assets];
        if let Some(lmv) = log_mv.as_deref() {
            let mut grp_counts = vec![0usize; total_buckets.max(1)];
            let mut cand: Vec<(usize, usize, f64, f64)> = Vec::with_capacity(active_idx.len());
            for &asset_i in active_idx {
                let x1 = lmv[asset_i];
                if !x1.is_finite() {
                    continue;
                }
                let w = if let Some(w_row) = weights.as_deref() {
                    let wv = w_row[asset_i];
                    if !wv.is_finite() || wv <= 0.0 {
                        continue;
                    }
                    wv
                } else {
                    1.0
                };
                if extra_cov_rows
                    .iter()
                    .any(|row| !row.get(asset_i).copied().unwrap_or(f64::NAN).is_finite())
                {
                    continue;
                }
                let grp = if let Some(g_row) = group_ids.as_deref() {
                    match g_row[asset_i] {
                        Some(g) if g < total_buckets => g,
                        _ => continue,
                    }
                } else {
                    0
                };
                if let Some(cnt) = grp_counts.get_mut(grp) {
                    *cnt += 1;
                }
                cand.push((asset_i, grp, x1, w));
            }
            let drop_singletons = cfg.industry.is_some();
            let surv: Vec<(usize, f64, f64)> = cand
                .into_iter()
                .filter(|&(_, g, _, _)| {
                    !drop_singletons || grp_counts.get(g).copied().unwrap_or(0) >= 2
                })
                .map(|(asset_i, _, x1, w)| (asset_i, x1, w))
                .collect();
            if !surv.is_empty() {
                let sum_w_total: f64 = surv.iter().map(|&(_, _, w)| w).sum();
                let denom = sum_w_total.max(1e-18);
                let mean_x1 = surv.iter().map(|&(_, x, w)| w * x).sum::<f64>() / denom;
                let var_x1 = surv
                    .iter()
                    .map(|&(_, x, w)| w * (x - mean_x1).powi(2))
                    .sum::<f64>()
                    / denom;
                let sd_x1 = var_x1.sqrt();
                for (asset_i, x1, _) in surv {
                    cubic[asset_i] = if sd_x1 > 1e-12 {
                        let z = (x1 - mean_x1) / sd_x1;
                        z * z * z
                    } else {
                        0.0
                    };
                }
            }
        }
        cubic
    });

    let mut covariates: Vec<&[f64]> =
        Vec::with_capacity(cfg.size_term_count().saturating_add(extra_cov_rows.len()));
    if let Some(lmv) = log_mv.as_deref() {
        covariates.push(lmv);
    }
    if let Some(cubic) = nl_cubic.as_deref() {
        covariates.push(cubic);
    }
    covariates.extend_from_slice(extra_cov_rows);

    FwlRowBasis::build(
        active_idx,
        group_ids.as_deref(),
        total_buckets,
        cfg.industry.is_some(),
        weights.as_deref(),
        &covariates,
    )
}

fn standardize_and_write_row(
    keep_idx: &[usize],
    mut keep_val: Vec<f64>,
    y_scale: f64,
    zero_dof: bool,
    cfg: &PostprocessConfig,
    out_values: &mut [Option<f64>],
    out_missing: &mut [Option<MissingReason>],
) {
    if keep_idx.is_empty() {
        return;
    }
    if zero_dof {
        keep_val.fill(0.0);
    } else if let Some(std_spec) = cfg.standardize {
        let mode = match std_spec {
            StandardizeSpec::ZScore => CsStandardizeMode::ZScore {
                relative_floor: Some(1e-12),
                singleton_zero: true,
            },
            StandardizeSpec::Rank => CsStandardizeMode::Rank {
                lo: -1.0,
                hi: 1.0,
                singleton_zero: true,
            },
            StandardizeSpec::RankGauss => CsStandardizeMode::RankGauss {
                singleton_zero: true,
            },
        };
        standardize_row_in_place(&mut keep_val, mode, Some(y_scale));
    }

    for (k, &asset_i) in keep_idx.iter().enumerate() {
        let v = keep_val[k];
        if v.is_finite() {
            out_values[asset_i] = Some(v);
            out_missing[asset_i] = None;
        } else {
            out_values[asset_i] = None;
            out_missing[asset_i] = Some(MissingReason::Missing);
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "cross-sectional postprocessing kernel binds row values, masks, covariates, and FWL basis"
)]
pub(super) fn postprocess_cross_section_row_cached(
    in_values: &[Option<f64>],
    in_missing: &[Option<MissingReason>],
    lagged_mv_row: Option<&[f64]>,
    lagged_ind_row: Option<&[i16]>,
    n_industries: usize,
    extra_cov_rows: &[&[f64]],
    mask_row: Option<&[bool]>,
    cfg: &PostprocessConfig,
    basis_cache: Option<&mut HashMap<Vec<usize>, FwlRowBasis>>,
    out_values: &mut [Option<f64>],
    out_missing: &mut [Option<MissingReason>],
) {
    let n = in_values.len();
    debug_assert_eq!(in_missing.len(), n);
    debug_assert_eq!(out_values.len(), n);
    debug_assert_eq!(out_missing.len(), n);

    for i in 0..n {
        out_values[i] = None;
        if let Some(m) = mask_row
            && !m[i]
        {
            out_missing[i] = Some(MissingReason::NotInUniverse);
        } else {
            out_missing[i] = in_missing[i].clone();
        }
    }

    let mut active_idx: Vec<usize> = Vec::with_capacity(n);
    let mut vals: Vec<f64> = Vec::with_capacity(n);
    for i in 0..n {
        if let Some(m) = mask_row
            && !m[i]
        {
            continue;
        }
        if in_missing[i].is_none()
            && let Some(v) = in_values[i]
            && v.is_finite()
        {
            active_idx.push(i);
            vals.push(v);
        }
    }
    if active_idx.is_empty() {
        return;
    }

    if let Some(w_spec) = cfg.winsorize {
        let mode = match w_spec {
            WinsorizeSpec::Mad(k) => CsWinsorizeMode::Mad(k),
            WinsorizeSpec::Sigma(k) => CsWinsorizeMode::Sigma(k),
            WinsorizeSpec::Quantile(q_lo, q_hi) => CsWinsorizeMode::Quantile(q_lo, q_hi),
        };
        winsorize_row_in_place(&mut vals, mode);
    }

    let has_neutralization =
        cfg.industry.is_some() || cfg.size.is_some() || !extra_cov_rows.is_empty();
    if has_neutralization {
        let local_basis: FwlRowBasis;
        let basis: &FwlRowBasis = if let Some(cache) = basis_cache {
            cache.entry(active_idx).or_insert_with_key(|key| {
                build_fwl_row_basis(
                    key,
                    lagged_mv_row,
                    lagged_ind_row,
                    n_industries,
                    extra_cov_rows,
                    cfg,
                )
            })
        } else {
            local_basis = build_fwl_row_basis(
                &active_idx,
                lagged_mv_row,
                lagged_ind_row,
                n_industries,
                extra_cov_rows,
                cfg,
            );
            &local_basis
        };
        for &asset_i in basis.dropped_assets() {
            out_missing[asset_i] = Some(MissingReason::Missing);
        }
        if basis.reg_assets().is_empty() {
            return;
        }
        let (keep_val, y_scale) = basis.project(&vals);
        standardize_and_write_row(
            basis.reg_assets(),
            keep_val,
            y_scale,
            basis.zero_dof(),
            cfg,
            out_values,
            out_missing,
        );
    } else {
        let y_scale = vals.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        standardize_and_write_row(
            &active_idx,
            vals,
            y_scale,
            false,
            cfg,
            out_values,
            out_missing,
        );
    }
}

/// Extended cross-sectional post-processing supporting arbitrary custom
/// continuous covariates (`extra_cov_rows`) and an optional per-cell boolean
/// PIT universe mask (`mask_row`).
#[allow(
    clippy::too_many_arguments,
    reason = "cross-sectional postprocessing kernel binds row values, masks, covariates, and FWL basis"
)]
pub fn postprocess_cross_section_row_ext(
    in_values: &[Option<f64>],
    in_missing: &[Option<MissingReason>],
    lagged_mv_row: Option<&[f64]>,
    lagged_ind_row: Option<&[i16]>,
    n_industries: usize,
    extra_cov_rows: &[&[f64]],
    mask_row: Option<&[bool]>,
    cfg: &PostprocessConfig,
    out_values: &mut [Option<f64>],
    out_missing: &mut [Option<MissingReason>],
) {
    postprocess_cross_section_row_cached(
        in_values,
        in_missing,
        lagged_mv_row,
        lagged_ind_row,
        n_industries,
        extra_cov_rows,
        mask_row,
        cfg,
        None,
        out_values,
        out_missing,
    );
}

// ---------------------------------------------------------------------------
// Daily style precondition checks (folded from legacy-free daily_styles)
// ---------------------------------------------------------------------------

pub(crate) fn check_daily_styles_preconditions(
    epoch_load_error: Option<&str>,
    prod_window: Option<DateRange>,
    research_ctx: Option<ResearchCtx>,
) -> Result<ResearchCtx, LabError> {
    if let Some(error) = epoch_load_error {
        return Err(LabError::Lookahead {
            detail: format!("cannot load research epoch: {error}"),
        });
    }
    if prod_window.is_some() {
        return Err(LabError::Lookahead {
            detail: "daily styles require Research mode".into(),
        });
    }
    research_ctx.ok_or_else(|| LabError::Lookahead {
        detail: "set an explicit Research cutoff first".into(),
    })
}
