//! Causal covariance dispatch (including structural factor risk via `alfars-risk`)
//! and QP / Over-Relaxed Woodbury-ADMM section solver dispatch (`alfars-book`).

use std::ops::Range;

use alfars_book::admm::{AdmmConfig, AdmmSolution, AdmmWarmStart, solve_admm_qp};
use alfars_book::{ResearchQpCovariance, ResearchQpProblem, solve_research_qp};
use alfars_risk::cov::LowRankCovariance;
use alfars_risk::cov::masked::{
    MaskedCovarianceEstimate, estimate_masked_covariance, estimate_masked_covariance_factorized,
    expand_to_dense,
};
use alfars_risk::factor_model::{
    StructuralFactorRiskConfig, StructuralFactorRiskEstimate, estimate_structural_factor_risk,
};

use super::spec::{ResearchCovModel, ResearchOptSolver, ResearchOptSpec};
use crate::error::LabError;

/// Unified causal covariance estimate returned by [`estimate_opt_covariance_for_date`].
pub(crate) enum OptCovEstimate {
    None,
    Diagonal(Vec<f64>),
    Dense(Vec<f64>),
    LowRank(LowRankCovariance),
    Warmup(String),
}

impl OptCovEstimate {
    pub(crate) fn as_qp_covariance(&self) -> ResearchQpCovariance<'_> {
        match self {
            Self::None | Self::Warmup(_) => ResearchQpCovariance::None,
            Self::Diagonal(v) => ResearchQpCovariance::Diagonal(v.as_slice()),
            Self::Dense(d) => ResearchQpCovariance::Dense(d.as_slice()),
            Self::LowRank(lr) => ResearchQpCovariance::LowRank {
                diag: lr.diag.as_slice(),
                factors_k_by_n: lr.factors_k_by_n.as_slice(),
                k: lr.n_factors,
            },
        }
    }
}

/// Extract the `(t_rows, m)` causal trailing return submatrix strictly over `cov_window` (`< t`)
/// for active asset indices `act_idx`.
fn extract_trailing_returns_submatrix(
    returns_plane: &[f64],
    n_total_assets: usize,
    cov_window: Range<usize>,
    act_idx: &[usize],
) -> (Vec<f64>, usize) {
    let t_rows = cov_window.end.saturating_sub(cov_window.start);
    let m = act_idx.len();
    let mut sub = Vec::with_capacity(t_rows.saturating_mul(m));
    for r in cov_window {
        let base = r * n_total_assets;
        for &a in act_idx {
            let v = returns_plane.get(base + a).copied().unwrap_or(f64::NAN);
            sub.push(if v.is_finite() { v } else { f64::NAN });
        }
    }
    (sub, t_rows)
}

/// Build the causal structural factor risk model (`Sigma = B F B^T + diag(D)`) strictly
/// from trailing returns (`< t`) and lagged active style/group exposures.
#[allow(
    clippy::too_many_arguments,
    reason = "causal structural factor risk helper takes spec, returns, window, active indices, and lagged style/group slices"
)]
fn estimate_factor_model_covariance(
    spec: &ResearchOptSpec,
    returns_plane: &[f64],
    n_total_assets: usize,
    cov_window: Range<usize>,
    act_idx: &[usize],
    eff_min_obs: usize,
    styles_act: Option<&[f64]>,
    n_styles: usize,
    group_act: Option<&[i64]>,
) -> Result<OptCovEstimate, LabError> {
    let m = act_idx.len();
    let (sub_rets, t_rows) =
        extract_trailing_returns_submatrix(returns_plane, n_total_assets, cov_window, act_idx);
    let min_cs_obs = m.clamp(2, 5);
    if t_rows < eff_min_obs || m < min_cs_obs {
        return Ok(OptCovEstimate::Warmup(format!(
            "factor_model warmup: t_rows={t_rows} (min_obs={eff_min_obs}), m={m} (min_cs_obs={min_cs_obs})"
        )));
    }
    let valid_dates = (0..t_rows)
        .filter(|&row| {
            let row_slice = &sub_rets[row * m..(row + 1) * m];
            row_slice.iter().filter(|v| v.is_finite()).count() >= min_cs_obs
        })
        .count();
    if valid_dates < eff_min_obs {
        return Ok(OptCovEstimate::Warmup(format!(
            "factor_model warmup: valid_dates={valid_dates} < min_obs={eff_min_obs}"
        )));
    }

    // Daily unannualized return covariance matching `LedoitWolf` / `Sample` / `Ewma` scale.
    let cfg = StructuralFactorRiskConfig {
        min_obs: eff_min_obs,
        min_cs_obs,
        min_group_members: 2,
        include_intercept: true,
        ridge_lambda: spec.factor_ridge_lambda.unwrap_or(1e-2),
        annualization: 1.0,
        factor_cov_shrinkage: spec.factor_shrinkage.unwrap_or(0.15),
        factor_cov_ridge: 1e-8,
        idio_winsor_quantiles: None,
        idio_var_floor: 1e-7,
        idio_var_ceil: 1.0,
    };

    let est: StructuralFactorRiskEstimate = estimate_structural_factor_risk(
        &sub_rets, t_rows, m, styles_act, n_styles, group_act, None, &cfg,
    )
    .map_err(|e| LabError::Internal(format!("FactorModel covariance failed: {e}")))?;

    Ok(OptCovEstimate::LowRank(est.low_rank))
}

/// Estimate causal covariance for day `t` over strictly prior rows `cov_window` (`< t`).
#[allow(
    clippy::too_many_arguments,
    reason = "causal covariance dispatch binds spec, trailing returns, active subset, and lagged style/group exposures"
)]
pub(crate) fn estimate_opt_covariance_for_date(
    spec: &ResearchOptSpec,
    returns_plane: Option<&[f64]>,
    n_total_assets: usize,
    cov_window: Range<usize>,
    act_idx: &[usize],
    eff_min_obs: usize,
    styles_act: Option<&[f64]>,
    n_styles: usize,
    group_act: Option<&[i64]>,
    prefer_factorized: bool,
) -> Result<OptCovEstimate, LabError> {
    match spec.covariance {
        ResearchCovModel::None => Ok(OptCovEstimate::None),
        ResearchCovModel::FactorModel => {
            let Some(rets) = returns_plane else {
                return Ok(OptCovEstimate::Warmup(
                    "FactorModel covariance requires returns plane".into(),
                ));
            };
            estimate_factor_model_covariance(
                spec,
                rets,
                n_total_assets,
                cov_window,
                act_idx,
                eff_min_obs,
                styles_act,
                n_styles,
                group_act,
            )
        }
        other => {
            let Some(method) = other.to_masked_method(spec.cov_halflife, spec.cov_diag_shrink)
            else {
                return Ok(OptCovEstimate::None);
            };
            let Some(rets) = returns_plane else {
                return Ok(OptCovEstimate::Warmup(
                    "covariance estimation requires returns plane".into(),
                ));
            };
            let masked = if prefer_factorized {
                estimate_masked_covariance_factorized(
                    method,
                    rets,
                    n_total_assets,
                    cov_window,
                    act_idx,
                    eff_min_obs,
                )
            } else {
                estimate_masked_covariance(
                    method,
                    rets,
                    n_total_assets,
                    cov_window,
                    act_idx,
                    eff_min_obs,
                )
            }
            .map_err(|e| LabError::Internal(format!("covariance estimation: {e}")))?;

            Ok(match masked {
                MaskedCovarianceEstimate::Warmup(msg) => OptCovEstimate::Warmup(msg),
                MaskedCovarianceEstimate::Diagonal(v) => OptCovEstimate::Diagonal(v),
                MaskedCovarianceEstimate::Dense(d) => OptCovEstimate::Dense(d),
                MaskedCovarianceEstimate::LowRank(lr) => OptCovEstimate::LowRank(lr),
            })
        }
    }
}

/// Expand a non-warmup [`OptCovEstimate`] to a dense row-major `(m, m)` covariance matrix
/// (used by ERC / RiskBudget solvers).
pub(crate) fn expand_opt_cov_to_dense(
    est: OptCovEstimate,
    n_assets: usize,
) -> Result<Option<Vec<f64>>, LabError> {
    let masked = match est {
        OptCovEstimate::None | OptCovEstimate::Warmup(_) => return Ok(None),
        OptCovEstimate::Diagonal(v) => MaskedCovarianceEstimate::Diagonal(v),
        OptCovEstimate::Dense(d) => MaskedCovarianceEstimate::Dense(d),
        OptCovEstimate::LowRank(lr) => MaskedCovarianceEstimate::LowRank(lr),
    };
    let dense = expand_to_dense(masked, n_assets)
        .map_err(|e| LabError::Internal(format!("covariance dense expand: {e}")))?;
    Ok(Some(dense))
}

/// Active-index-guarded ADMM warm-start state preventing cross-asset primal/dual
/// aliasing when the eligible asset set changes with identical cardinality.
#[derive(Debug, Default)]
pub(crate) struct SectionAdmmWarmStart {
    prev_act_idx: Vec<usize>,
    state: AdmmWarmStart,
}

/// Dispatch a single-section [`ResearchQpProblem`] to either Clarabel [`solve_research_qp`]
/// or Over-Relaxed Woodbury-ADMM [`solve_admm_qp`] (carrying optional index-guarded causal
/// [`SectionAdmmWarmStart`]).
pub(crate) fn solve_qp_or_admm_section(
    prob: &ResearchQpProblem<'_>,
    spec: &ResearchOptSpec,
    date_label: &str,
    act_idx: &[usize],
    warm_start: Option<&mut SectionAdmmWarmStart>,
) -> Result<(Vec<f64>, String, f64), LabError> {
    match spec.solver {
        ResearchOptSolver::Qp => {
            let sol = solve_research_qp(prob)
                .map_err(|e| LabError::Internal(format!("QP solve failed on {date_label}: {e}")))?;
            Ok((sol.weights, sol.status, sol.max_constraint_residual))
        }
        ResearchOptSolver::Admm => {
            let admm_max_iter = if spec.solver_max_iter == 200 {
                1200
            } else {
                spec.solver_max_iter.max(1)
            };
            let admm_tol = if (spec.solver_tol - 1e-9).abs() < 1e-15 {
                1e-7
            } else {
                spec.solver_tol.clamp(1e-12, 1e-2)
            };
            let cfg = AdmmConfig {
                max_iter: admm_max_iter,
                tol: admm_tol,
                over_relaxation: spec.admm_omega.unwrap_or(1.6),
                adapt_interval: 25,
                target_ex_ante_te: None,
                te_tol: 1e-3,
                max_te_bisection_steps: 10,
                fallback_to_clarabel: spec.admm_fallback_clarabel.unwrap_or(true),
                initial_rho: spec.admm_rho,
            };
            let ws_state = match warm_start {
                Some(ws) => {
                    if ws.prev_act_idx != act_idx {
                        ws.state = AdmmWarmStart::default();
                        ws.prev_act_idx.clear();
                        ws.prev_act_idx.extend_from_slice(act_idx);
                    }
                    Some(&mut ws.state)
                }
                None => None,
            };
            let sol: AdmmSolution = solve_admm_qp(prob, &cfg, ws_state).map_err(|e| {
                LabError::Internal(format!("ADMM solve failed on {date_label}: {e}"))
            })?;
            Ok((sol.weights, sol.status, sol.max_constraint_residual))
        }
        other => Err(LabError::Internal(format!(
            "solve_qp_or_admm_section called with unsupported solver '{}'",
            other.as_str()
        ))),
    }
}
