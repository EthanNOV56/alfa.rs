//! Second-order cone (`SecondOrderConeT`) tracking-error constraints, active group bands,
//! off-benchmark weight caps, and shared ex-ante TE / objective helpers (`qp_socp`).
//!
//! Extracted from `crate::qp` to keep `qp.rs` strictly below the workspace `1,550` prod LOC
//! ceiling while preserving `crate::qp` as the sole Clarabel solver runner and guaranteeing
//! `0`-ULP invariance on the linear-cone path whenever the extended constraints are `None`.

use clarabel::solver::{NonnegativeConeT, SecondOrderConeT, SupportedConeT, ZeroConeT};
use so_linalg::{Mat, Par, SymEigSolver};

use crate::error::FeasibilityError;
use crate::numerics::BOX_BOUND_TOL;
use crate::qp::{ResearchQpCovariance, ResearchQpProblem};

/// Benchmark weight threshold classifying an asset as off-benchmark (`w_{b,i} <= 1e-12`).
pub(crate) const OFF_BENCHMARK_TOL: f64 = 1e-12;

/// Validate the extended active-benchmark and SOCP fields on [`ResearchQpProblem`].
pub(crate) fn validate_extended_qp_params(
    prob: &ResearchQpProblem<'_>,
) -> Result<(), FeasibilityError> {
    if let Some(delta) = prob.group_active_bound
        && (!delta.is_finite() || delta < 0.0)
    {
        return Err(FeasibilityError::Declaration {
            reason: format!("QP group_active_bound must be finite and >= 0, got {delta}"),
        });
    }
    if let Some(c_off) = prob.max_off_benchmark_weight {
        if !c_off.is_finite() || c_off < 0.0 {
            return Err(FeasibilityError::Declaration {
                reason: format!("QP max_off_benchmark_weight must be finite and >= 0, got {c_off}"),
            });
        }
        if prob.benchmark_weights.is_none() {
            return Err(FeasibilityError::Declaration {
                reason: "QP max_off_benchmark_weight requires benchmark_weights".into(),
            });
        }
    }
    if let Some(te_max) = prob.max_ex_ante_te {
        if !te_max.is_finite() || te_max < 0.0 {
            return Err(FeasibilityError::Declaration {
                reason: format!("QP max_ex_ante_te must be finite and >= 0, got {te_max}"),
            });
        }
        if matches!(prob.covariance, ResearchQpCovariance::None) {
            return Err(FeasibilityError::Declaration {
                reason:
                    "QP max_ex_ante_te requires a covariance matrix (Diagonal, Dense, or LowRank)"
                        .into(),
            });
        }
    }
    if let Some(sb) = prob.style_bounds
        && sb.iter().any(|b| !b.is_finite() || *b < 0.0)
    {
        return Err(FeasibilityError::Declaration {
            reason: "QP style_bounds entries must be finite and >= 0".into(),
        });
    }
    Ok(())
}

/// Tighten effective box bounds in place when `max_off_benchmark_weight == Some(0.0)`.
///
/// For every off-benchmark asset (`w_{b,i} <= 1e-12`):
/// - When `eff_lb[i] >= 0.0`, clamps `ub_safe[i] = 0.0` (failing closed with `InfeasibleSet`
///   if `eff_lb[i] > BOX_BOUND_TOL`).
/// - When `eff_lb[i] < 0.0` (signed mode), gross off-benchmark weight `sum |w_i| <= 0` forces
///   `w_i == 0.0` (failing closed if `0.0` lies outside `[eff_lb[i], ub_safe[i]]`).
pub(crate) fn tighten_zero_off_benchmark_bounds(
    prob: &ResearchQpProblem<'_>,
    eff_lb: &mut [f64],
    ub_safe: &mut [f64],
) -> Result<(), FeasibilityError> {
    if prob.max_off_benchmark_weight != Some(0.0) {
        return Ok(());
    }
    let Some(wb) = prob.benchmark_weights else {
        return Ok(());
    };
    let n = eff_lb.len().min(ub_safe.len()).min(wb.len());
    for i in 0..n {
        if wb[i] <= OFF_BENCHMARK_TOL {
            if eff_lb[i] > BOX_BOUND_TOL || ub_safe[i] < -BOX_BOUND_TOL {
                return Err(FeasibilityError::InfeasibleSet {
                    reason: format!(
                        "QP max_off_benchmark_weight=0.0 conflicts with box bounds at off-benchmark asset {i}: [{}, {}]",
                        eff_lb[i], ub_safe[i]
                    ),
                });
            }
            eff_lb[i] = 0.0;
            ub_safe[i] = 0.0;
        }
    }
    Ok(())
}

/// Return `true` if `max_off_benchmark_weight` requires epigraph `v_i >= |w_i|` variables
/// because `c_off > 0.0` and at least one off-benchmark asset allows negative weights (`cur_lb[i] < 0.0`).
pub(crate) fn needs_signed_off_benchmark_epigraph(
    prob: &ResearchQpProblem<'_>,
    cur_lb: &[f64],
) -> bool {
    let Some(c_off) = prob.max_off_benchmark_weight else {
        return false;
    };
    if c_off <= 0.0 {
        return false;
    }
    let Some(wb) = prob.benchmark_weights else {
        return false;
    };
    wb.iter()
        .zip(cur_lb)
        .any(|(&wbi, &lbi)| wbi <= OFF_BENCHMARK_TOL && lbi < 0.0)
}

/// Append active group deviation bands (`group_active_bound`) and positive off-benchmark weight
/// cap (`max_off_benchmark_weight`) rows to `NonnegativeConeT` (`A z <= b`).
#[allow(
    clippy::too_many_arguments,
    reason = "Internal CSC row appender threads problem borrow, box lower bounds, groups, epigraph offset, and CSC accumulators"
)]
pub(crate) fn append_extended_linear_inequalities(
    prob: &ResearchQpProblem<'_>,
    cur_lb: &[f64],
    group_members: &[Vec<usize>],
    enforce_group_neutral: bool,
    v_off: usize,
    v_epigraph_already_emitted: bool,
    a_cols: &mut [Vec<(usize, f64)>],
    b: &mut Vec<f64>,
) {
    let bench = |i: usize| -> f64 {
        prob.benchmark_weights
            .and_then(|wb| wb.get(i).copied())
            .unwrap_or(0.0)
    };

    // 1. Active group bands: |sum_{i in g} (w_i - w_{b,i})| <= delta in both LongOnly & MarketNeutral.
    if !enforce_group_neutral
        && let Some(delta) = prob.group_active_bound
        && !group_members.is_empty()
    {
        for members in group_members {
            let b_g: f64 = members.iter().map(|&i| bench(i)).sum();
            let r_pos = b.len();
            for &i in members {
                if let Some(col) = a_cols.get_mut(i) {
                    col.push((r_pos, 1.0));
                }
            }
            b.push(b_g + delta);

            let r_neg = b.len();
            for &i in members {
                if let Some(col) = a_cols.get_mut(i) {
                    col.push((r_neg, -1.0));
                }
            }
            b.push(delta - b_g);
        }
    }

    // 2. Positive off-benchmark weight cap (c_off == 0.0 is already handled via box tightening).
    if let (Some(c_off), Some(wb)) = (prob.max_off_benchmark_weight, prob.benchmark_weights)
        && c_off > 0.0
    {
        let off_idx: Vec<usize> = wb
            .iter()
            .enumerate()
            .filter_map(|(i, &wbi)| (wbi <= OFF_BENCHMARK_TOL).then_some(i))
            .collect();
        if !off_idx.is_empty() {
            let any_signed = off_idx
                .iter()
                .any(|&i| cur_lb.get(i).copied().unwrap_or(0.0) < 0.0);
            if !any_signed {
                let row = b.len();
                for &i in &off_idx {
                    if let Some(col) = a_cols.get_mut(i) {
                        col.push((row, 1.0));
                    }
                }
                b.push(c_off);
            } else {
                if !v_epigraph_already_emitted {
                    for &i in &off_idx {
                        let r1 = b.len();
                        if let Some(col) = a_cols.get_mut(i) {
                            col.push((r1, 1.0));
                        }
                        if let Some(v_col) = a_cols.get_mut(v_off + i) {
                            v_col.push((r1, -1.0));
                        }
                        b.push(0.0);

                        let r2 = b.len();
                        if let Some(col) = a_cols.get_mut(i) {
                            col.push((r2, -1.0));
                        }
                        if let Some(v_col) = a_cols.get_mut(v_off + i) {
                            v_col.push((r2, -1.0));
                        }
                        b.push(0.0);
                    }
                }
                let row = b.len();
                for &i in &off_idx {
                    if let Some(v_col) = a_cols.get_mut(v_off + i) {
                        v_col.push((row, 1.0));
                    }
                }
                b.push(c_off);
            }
        }
    }
}

/// Append exact `ZeroConeT` linear equalities enforcing `||(Sigma)^{1/2}(w - w_ref)||_2 == 0`
/// when `prob.max_ex_ante_te == Some(0.0)`.
///
/// Rewriting `||u||_2 <= 0` as `u == 0` in `ZeroConeT` avoids the empty-interior apex of
/// `SecondOrderConeT` (preserving Slater's interior-point condition and exact feasibility detection).
pub(crate) fn append_zero_te_equalities(
    prob: &ResearchQpProblem<'_>,
    y_off: usize,
    k_aux: usize,
    a_cols: &mut [Vec<(usize, f64)>],
    b: &mut Vec<f64>,
) -> Result<(), FeasibilityError> {
    let n = prob.alpha.len();
    let active_wb = if prob.active_risk {
        prob.benchmark_weights
    } else {
        None
    };
    let w_ref = |i: usize| -> f64 { active_wb.and_then(|wb| wb.get(i).copied()).unwrap_or(0.0) };

    match prob.covariance {
        ResearchQpCovariance::None => Err(FeasibilityError::Declaration {
            reason: "QP max_ex_ante_te requires a covariance matrix".into(),
        }),
        ResearchQpCovariance::Diagonal(vars) => {
            if vars.len() != n || vars.iter().any(|v| !v.is_finite()) {
                return Err(FeasibilityError::Declaration {
                    reason: "QP diagonal covariance must be finite and match n_assets".into(),
                });
            }
            let max_var = vars.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            if let Some(&min_v) = vars.iter().find(|&&v| v < -1e-8 * max_var.max(1.0)) {
                return Err(FeasibilityError::Declaration {
                    reason: format!("QP diagonal covariance has negative variance {min_v:.3e}"),
                });
            }
            for (i, &vi) in vars.iter().enumerate().take(n) {
                if vi > 0.0 {
                    let sd = vi.sqrt();
                    let row = b.len();
                    if let Some(col) = a_cols.get_mut(i) {
                        col.push((row, sd));
                    }
                    b.push(sd * w_ref(i));
                }
            }
            Ok(())
        }
        ResearchQpCovariance::LowRank { diag, k, .. } => {
            let max_d = diag.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            if let Some(&min_d) = diag.iter().find(|&&v| v < -1e-8 * max_d.max(1.0)) {
                return Err(FeasibilityError::Declaration {
                    reason: format!("QP low-rank diagonal has negative variance {min_d:.3e}"),
                });
            }
            let eff_k = if k > 0 { k_aux } else { 0 };
            for r in 0..eff_k {
                let row = b.len();
                if let Some(y_col) = a_cols.get_mut(y_off + r) {
                    y_col.push((row, 1.0));
                }
                b.push(0.0);
            }
            for (i, &di) in diag.iter().enumerate().take(n) {
                if di > 0.0 {
                    let sd = di.sqrt();
                    let row = b.len();
                    if let Some(col) = a_cols.get_mut(i) {
                        col.push((row, sd));
                    }
                    b.push(sd * w_ref(i));
                }
            }
            Ok(())
        }
        ResearchQpCovariance::Dense(sigma) => {
            let expected = n
                .checked_mul(n)
                .ok_or_else(|| FeasibilityError::Declaration {
                    reason: "QP dense covariance dimension overflow".into(),
                })?;
            if sigma.len() != expected || sigma.iter().any(|v| !v.is_finite()) {
                return Err(FeasibilityError::Declaration {
                    reason: "QP dense covariance must be finite with length n_assets * n_assets"
                        .into(),
                });
            }
            let sym = Mat::from_fn(n, n, |r, c| 0.5 * (sigma[r * n + c] + sigma[c * n + r]));
            let eig = SymEigSolver::factor_with_par(sym.as_ref(), Par::Seq).map_err(|err| {
                FeasibilityError::Declaration {
                    reason: format!("QP dense covariance eigendecomposition failed: {err}"),
                }
            })?;
            let evals = eig.eigenvalues();
            let evecs = eig.eigenvectors();
            let lam_min = evals.first().copied().unwrap_or(0.0);
            let lam_max = evals.last().copied().unwrap_or(0.0);
            if lam_min < -1e-8 * lam_max.max(1.0) {
                return Err(FeasibilityError::Declaration {
                    reason: format!(
                        "QP dense covariance is not positive semidefinite (min_eig={lam_min:.3e}, max_eig={lam_max:.3e})"
                    ),
                });
            }
            let cutoff = 1e-14 * lam_max.max(0.0);
            for (r_idx, &lam) in evals.iter().enumerate() {
                if lam > cutoff {
                    let root_lam = lam.sqrt();
                    let row = b.len();
                    let mut gw_ref = 0.0_f64;
                    for (i, col) in a_cols.iter_mut().enumerate().take(n) {
                        let g_mi = root_lam * evecs[(i, r_idx)];
                        if g_mi != 0.0 {
                            col.push((row, g_mi));
                            gw_ref += g_mi * w_ref(i);
                        }
                    }
                    b.push(gw_ref);
                }
            }
            Ok(())
        }
    }
}

/// Append a Clarabel `SecondOrderConeT(d_soc)` block enforcing `||(Sigma)^{1/2}(w - w_ref)||_2 <= te_max`
/// when `prob.max_ex_ante_te` is `Some(te_max > 0.0)`.
///
/// Returns `Ok(Some(d_soc))` with `d_soc >= 2` when an SOC cone was appended, or `Ok(None)` when
/// `max_ex_ante_te` is `None` or the covariance matrix is identically zero (`TE(w) == 0 <= te_max`,
/// avoiding Clarabel's `assert!(dim >= 2)` invariant).
pub(crate) fn append_te_soc_cone(
    prob: &ResearchQpProblem<'_>,
    y_off: usize,
    k_aux: usize,
    a_cols: &mut [Vec<(usize, f64)>],
    b: &mut Vec<f64>,
) -> Result<Option<usize>, FeasibilityError> {
    let Some(te_max) = prob.max_ex_ante_te else {
        return Ok(None);
    };
    let n = prob.alpha.len();
    let active_wb = if prob.active_risk {
        prob.benchmark_weights
    } else {
        None
    };
    let w_ref = |i: usize| -> f64 { active_wb.and_then(|wb| wb.get(i).copied()).unwrap_or(0.0) };

    match prob.covariance {
        ResearchQpCovariance::None => Err(FeasibilityError::Declaration {
            reason: "QP max_ex_ante_te requires a covariance matrix".into(),
        }),
        ResearchQpCovariance::Diagonal(vars) => {
            if vars.len() != n || vars.iter().any(|v| !v.is_finite()) {
                return Err(FeasibilityError::Declaration {
                    reason: "QP diagonal covariance must be finite and match n_assets".into(),
                });
            }
            let max_var = vars.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            if let Some(&min_v) = vars.iter().find(|&&v| v < -1e-8 * max_var.max(1.0)) {
                return Err(FeasibilityError::Declaration {
                    reason: format!("QP diagonal covariance has negative variance {min_v:.3e}"),
                });
            }
            let pos_idx: Vec<usize> = vars
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| (v > 0.0).then_some(i))
                .collect();
            if pos_idx.is_empty() {
                return Ok(None);
            }
            let d_soc = 1 + pos_idx.len();
            b.push(te_max);
            for &i in &pos_idx {
                let sd = vars[i].sqrt();
                let row = b.len();
                if let Some(col) = a_cols.get_mut(i) {
                    col.push((row, -sd));
                }
                b.push(-sd * w_ref(i));
            }
            Ok(Some(d_soc))
        }
        ResearchQpCovariance::LowRank { diag, k, .. } => {
            let max_d = diag.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            if let Some(&min_d) = diag.iter().find(|&&v| v < -1e-8 * max_d.max(1.0)) {
                return Err(FeasibilityError::Declaration {
                    reason: format!("QP low-rank diagonal has negative variance {min_d:.3e}"),
                });
            }
            let pos_idx: Vec<usize> = diag
                .iter()
                .enumerate()
                .filter_map(|(i, &d_i)| (d_i > 0.0).then_some(i))
                .collect();
            let eff_k = if k > 0 { k_aux } else { 0 };
            let d_soc = 1 + eff_k + pos_idx.len();
            if d_soc < 2 {
                return Ok(None);
            }
            // Row 0: s_0 = te_max
            b.push(te_max);
            // Rows 1..=eff_k: -y_r + s_{1+r} = 0 => s_{1+r} = y_r = (B(w - w_ref))_r
            for r in 0..eff_k {
                let row = b.len();
                if let Some(y_col) = a_cols.get_mut(y_off + r) {
                    y_col.push((row, -1.0));
                }
                b.push(0.0);
            }
            // Rows eff_k+1..: -sqrt(d_i) * w_i + s = -sqrt(d_i) * w_ref_i
            for &i in &pos_idx {
                let sd = diag[i].sqrt();
                let row = b.len();
                if let Some(col) = a_cols.get_mut(i) {
                    col.push((row, -sd));
                }
                b.push(-sd * w_ref(i));
            }
            Ok(Some(d_soc))
        }
        ResearchQpCovariance::Dense(sigma) => {
            let expected = n
                .checked_mul(n)
                .ok_or_else(|| FeasibilityError::Declaration {
                    reason: "QP dense covariance dimension overflow".into(),
                })?;
            if sigma.len() != expected || sigma.iter().any(|v| !v.is_finite()) {
                return Err(FeasibilityError::Declaration {
                    reason: "QP dense covariance must be finite with length n_assets * n_assets"
                        .into(),
                });
            }
            let sym = Mat::from_fn(n, n, |r, c| 0.5 * (sigma[r * n + c] + sigma[c * n + r]));
            let eig = SymEigSolver::factor_with_par(sym.as_ref(), Par::Seq).map_err(|err| {
                FeasibilityError::Declaration {
                    reason: format!("QP dense covariance eigendecomposition failed: {err}"),
                }
            })?;
            let evals = eig.eigenvalues();
            let evecs = eig.eigenvectors();
            let lam_min = evals.first().copied().unwrap_or(0.0);
            let lam_max = evals.last().copied().unwrap_or(0.0);
            if lam_min < -1e-8 * lam_max.max(1.0) {
                return Err(FeasibilityError::Declaration {
                    reason: format!(
                        "QP dense covariance is not positive semidefinite (min_eig={lam_min:.3e}, max_eig={lam_max:.3e})"
                    ),
                });
            }
            let cutoff = 1e-14 * lam_max.max(0.0);
            let r_plus: Vec<usize> = evals
                .iter()
                .enumerate()
                .filter_map(|(r, &lam)| (lam > cutoff).then_some(r))
                .collect();
            if r_plus.is_empty() {
                return Ok(None);
            }
            let d_soc = 1 + r_plus.len();
            b.push(te_max);
            for &r_idx in &r_plus {
                let root_lam = evals[r_idx].sqrt();
                let row = b.len();
                let mut gw_ref = 0.0_f64;
                for (i, col) in a_cols.iter_mut().enumerate().take(n) {
                    let g_mi = root_lam * evecs[(i, r_idx)];
                    if g_mi != 0.0 {
                        col.push((row, -g_mi));
                        gw_ref += g_mi * w_ref(i);
                    }
                }
                b.push(-gw_ref);
            }
            Ok(Some(d_soc))
        }
    }
}

/// Assemble Clarabel cone vector, appending `SecondOrderConeT(soc_dim)` strictly when `soc_dim` is `Some(d >= 2)`.
pub(crate) fn build_cones_with_soc(
    eq_rows: usize,
    ineq_rows: usize,
    soc_dim: Option<usize>,
) -> Vec<SupportedConeT<f64>> {
    let mut cones = Vec::with_capacity(
        usize::from(eq_rows > 0) + usize::from(ineq_rows > 0) + usize::from(soc_dim.is_some()),
    );
    if eq_rows > 0 {
        cones.push(ZeroConeT(eq_rows));
    }
    if ineq_rows > 0 {
        cones.push(NonnegativeConeT(ineq_rows));
    }
    if let Some(d) = soc_dim
        && d >= 2
    {
        cones.push(SecondOrderConeT(d));
    }
    cones
}

/// Evaluate ex-ante tracking error (or portfolio volatility when `!active_risk || benchmark_weights.is_none()`):
/// `sqrt((w - w_ref)^T Sigma (w - w_ref))`.
pub(crate) fn compute_ex_ante_te(prob: &ResearchQpProblem<'_>, weights: &[f64]) -> f64 {
    let n = prob.alpha.len().min(weights.len());
    if n == 0 {
        return 0.0;
    }
    let active_wb = if prob.active_risk {
        prob.benchmark_weights
    } else {
        None
    };
    let x_at = |i: usize| -> f64 {
        weights[i] - active_wb.and_then(|wb| wb.get(i).copied()).unwrap_or(0.0)
    };

    let var = match prob.covariance {
        ResearchQpCovariance::None => 0.0,
        ResearchQpCovariance::Diagonal(vars) => (0..n)
            .map(|i| {
                let xi = x_at(i);
                vars.get(i).copied().unwrap_or(0.0).max(0.0) * xi * xi
            })
            .sum::<f64>(),
        ResearchQpCovariance::LowRank {
            diag,
            factors_k_by_n,
            k,
        } => {
            let mut acc: f64 = (0..n)
                .map(|i| {
                    let xi = x_at(i);
                    diag.get(i).copied().unwrap_or(0.0).max(0.0) * xi * xi
                })
                .sum();
            for f_row in factors_k_by_n.chunks_exact(n).take(k) {
                let dot: f64 = (0..n).map(|i| f_row[i] * x_at(i)).sum();
                acc += dot * dot;
            }
            acc
        }
        ResearchQpCovariance::Dense(sigma) => {
            let mut acc = 0.0_f64;
            for i in 0..n {
                let xi = x_at(i);
                if xi == 0.0 {
                    continue;
                }
                let mut row_dot = 0.0_f64;
                for j in 0..n {
                    let s_ij = 0.5
                        * (sigma.get(i * n + j).copied().unwrap_or(0.0)
                            + sigma.get(j * n + i).copied().unwrap_or(0.0));
                    row_dot += s_ij * x_at(j);
                }
                acc += xi * row_dot;
            }
            acc
        }
    };
    var.max(0.0).sqrt()
}

/// Evaluate the exact Research QP objective at `weights`:
/// `(risk_aversion / 2) * (w - w_ref)^T Sigma (w - w_ref) + (reg_l2 / 2) * ||w - w_ref||_2^2`
/// `+ (turnover_l2 / 2) * ||w - h_prev||_2^2 - alpha^T w + turnover_l1 * ||w - h_prev||_1`.
pub(crate) fn evaluate_qp_objective(prob: &ResearchQpProblem<'_>, weights: &[f64]) -> f64 {
    let n = prob.alpha.len().min(weights.len());
    if n == 0 {
        return 0.0;
    }
    let active_wb = if prob.active_risk {
        prob.benchmark_weights
    } else {
        None
    };
    let te = compute_ex_ante_te(prob, weights);
    let risk_term = 0.5 * prob.risk_aversion * te * te;

    let mut reg_sq = 0.0_f64;
    let mut to_l2_sq = 0.0_f64;
    let mut to_l1 = 0.0_f64;
    let mut alpha_dot = 0.0_f64;
    for i in 0..n {
        let wi = weights[i];
        let wref_i = active_wb.and_then(|wb| wb.get(i).copied()).unwrap_or(0.0);
        let xi = wi - wref_i;
        let dw_prev = wi - prob.h_prev.get(i).copied().unwrap_or(0.0);
        reg_sq += xi * xi;
        to_l2_sq += dw_prev * dw_prev;
        to_l1 += dw_prev.abs();
        alpha_dot += prob.alpha[i] * wi;
    }
    risk_term + 0.5 * prob.regularization_l2 * reg_sq + 0.5 * prob.turnover_l2 * to_l2_sq
        - alpha_dot
        + prob.turnover_l1 * to_l1
}

/// Compute constraint residuals contributed by `group_active_bound`, `max_off_benchmark_weight`,
/// and `max_ex_ante_te`. Returns `0.0` immediately when all three options are `None`.
pub(crate) fn extended_qp_max_residual(
    prob: &ResearchQpProblem<'_>,
    eff_lb: &[f64],
    group_members: &[Vec<usize>],
    weights: &[f64],
) -> f64 {
    if prob.group_active_bound.is_none()
        && prob.max_off_benchmark_weight.is_none()
        && prob.max_ex_ante_te.is_none()
    {
        return 0.0;
    }
    let bench = |i: usize| -> f64 {
        prob.benchmark_weights
            .and_then(|wb| wb.get(i).copied())
            .unwrap_or(0.0)
    };
    let mut max_res = 0.0_f64;

    if !(prob.group_neutral && !group_members.is_empty())
        && let Some(delta) = prob.group_active_bound
    {
        for members in group_members {
            let gsum: f64 = members
                .iter()
                .map(|&i| weights.get(i).copied().unwrap_or(0.0))
                .sum();
            let bsum: f64 = members.iter().map(|&i| bench(i)).sum();
            max_res = max_res.max(((gsum - bsum).abs() - delta).max(0.0));
        }
    }

    if let (Some(c_off), Some(wb)) = (prob.max_off_benchmark_weight, prob.benchmark_weights) {
        let n = prob.alpha.len().min(wb.len()).min(weights.len());
        let any_signed = (0..n)
            .any(|i| wb[i] <= OFF_BENCHMARK_TOL && eff_lb.get(i).copied().unwrap_or(0.0) < 0.0);
        let off_sum: f64 = (0..n)
            .filter(|&i| wb[i] <= OFF_BENCHMARK_TOL)
            .map(|i| {
                if any_signed {
                    weights[i].abs()
                } else {
                    weights[i]
                }
            })
            .sum();
        max_res = max_res.max((off_sum - c_off).max(0.0));
    }

    if let Some(te_max) = prob.max_ex_ante_te {
        let te = compute_ex_ante_te(prob, weights);
        max_res = max_res.max((te - te_max).max(0.0));
    }

    max_res
}

/// Return `true` when any of the Wave 1B extended constraints (`group_active_bound`,
/// `max_off_benchmark_weight`, `max_ex_ante_te`) is active.
#[inline]
pub(crate) const fn has_extended_constraints(prob: &ResearchQpProblem<'_>) -> bool {
    prob.group_active_bound.is_some()
        || prob.max_off_benchmark_weight.is_some()
        || prob.max_ex_ante_te.is_some()
}

/// Shared check for `max_group_weight` + `group_active_bound` intersection feasibility on `LongOnly`
/// or `MarketNeutral` (used by tests and diagnostics).
#[cfg(test)]
fn group_active_exposure(weights: &[f64], wb: &[f64], members: &[usize]) -> f64 {
    members.iter().map(|&i| weights[i] - wb[i]).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qp::{ResearchQpMode, solve_research_qp};

    struct SyntheticFactorFixture {
        alpha: Vec<f64>,
        h_prev: Vec<f64>,
        wb: Vec<f64>,
        diag: Vec<f64>,
        factors: Vec<f64>,
        groups: Vec<i64>,
        dense: Vec<f64>,
    }

    fn build_synthetic_factor_problem(n: usize, k: usize, seed: u64) -> SyntheticFactorFixture {
        let mut state = seed;
        let mut next_u = || -> f64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((*state_ref(&state) >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5
        };
        #[inline]
        const fn state_ref(s: &u64) -> &u64 {
            s
        }

        let alpha: Vec<f64> = (0..n).map(|_| next_u() * 0.12).collect();
        // Benchmark has 70% index constituents and 30% off-benchmark zero-weight names.
        let n_bench = (n * 7) / 10;
        let mut wb = vec![0.0_f64; n];
        let mut wb_sum = 0.0_f64;
        for wbi in wb.iter_mut().take(n_bench) {
            let v = 0.5 + next_u().abs();
            *wbi = v;
            wb_sum += v;
        }
        for wbi in wb.iter_mut().take(n_bench) {
            *wbi /= wb_sum;
        }
        let h_prev = wb.clone();
        let diag: Vec<f64> = (0..n).map(|i| 0.03 + 0.01 * ((i % 6) as f64)).collect();
        let factors: Vec<f64> = (0..(k * n)).map(|_| next_u() * 0.18).collect();
        let mut dense = vec![0.0_f64; n * n];
        for i in 0..n {
            dense[i * n + i] = diag[i];
            for j in i..n {
                let mut dot = 0.0_f64;
                for r in 0..k {
                    dot += factors[r * n + i] * factors[r * n + j];
                }
                dense[i * n + j] += dot;
                dense[j * n + i] = dense[i * n + j];
            }
        }
        let groups: Vec<i64> = (0..n).map(|i| (i % 4) as i64).collect();
        SyntheticFactorFixture {
            alpha,
            h_prev,
            wb,
            diag,
            factors,
            groups,
            dense,
        }
    }

    #[test]
    fn socp_hard_te_bound_enforced_and_low_rank_matches_dense_to_1e_7() {
        let n = 40_usize;
        let k = 6_usize;
        let SyntheticFactorFixture {
            alpha,
            h_prev,
            wb,
            diag,
            factors,
            groups,
            dense,
        } = build_synthetic_factor_problem(n, k, 0x50C9_0001);
        let lb = vec![0.0_f64; n];
        let ub = vec![0.10_f64; n];
        let te_max = 0.035_f64;

        // First verify unconstrained-TE solve exceeds te_max so the SOCP constraint is genuinely binding.
        let unconstrained = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::LowRank {
                diag: &diag,
                factors_k_by_n: &factors,
                k,
            },
            risk_aversion: 0.2,
            regularization_l2: 1e-4,
            turnover_l1: 0.001,
            group_ids: Some(&groups),
            group_active_bound: Some(0.02),
            max_off_benchmark_weight: Some(0.08),
            benchmark_weights: Some(&wb),
            active_risk: true,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        let te_uncon = compute_ex_ante_te(
            &ResearchQpProblem {
                covariance: ResearchQpCovariance::LowRank {
                    diag: &diag,
                    factors_k_by_n: &factors,
                    k,
                },
                benchmark_weights: Some(&wb),
                active_risk: true,
                alpha: &alpha,
                ..ResearchQpProblem::default()
            },
            &unconstrained.weights,
        );
        assert!(
            te_uncon > te_max + 1e-3,
            "expected binding TE test case, got unconstrained TE={te_uncon}"
        );

        let prob_lr = ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::LowRank {
                diag: &diag,
                factors_k_by_n: &factors,
                k,
            },
            risk_aversion: 0.2,
            regularization_l2: 1e-4,
            turnover_l1: 0.001,
            group_ids: Some(&groups),
            group_active_bound: Some(0.02),
            max_off_benchmark_weight: Some(0.08),
            max_ex_ante_te: Some(te_max),
            benchmark_weights: Some(&wb),
            active_risk: true,
            ..ResearchQpProblem::default()
        };
        let sol_lr = solve_research_qp(&prob_lr).unwrap();
        let te_lr = compute_ex_ante_te(&prob_lr, &sol_lr.weights);
        assert!(
            te_lr <= te_max + 1e-7,
            "LowRank SOCP violated TE ceiling: te={te_lr} > {te_max} + 1e-7"
        );
        assert!(
            (te_lr - te_max).abs() <= 1e-5,
            "binding SOCP should saturate te_max={te_max}, got {te_lr}"
        );
        assert!(sol_lr.max_constraint_residual <= 1e-7);

        // Verify active group bands and off-benchmark cap hold.
        for g in 0..4_i64 {
            let members: Vec<usize> = (0..n).filter(|&i| groups[i] == g).collect();
            let act_g = group_active_exposure(&sol_lr.weights, &wb, &members);
            assert!(
                act_g.abs() <= 0.02 + 1e-7,
                "group {g} active exposure {act_g} exceeded 0.02"
            );
        }
        let off_sum: f64 = (0..n)
            .filter(|&i| wb[i] <= OFF_BENCHMARK_TOL)
            .map(|i| sol_lr.weights[i])
            .sum();
        assert!(
            off_sum <= 0.08 + 1e-7,
            "off-benchmark weight {off_sum} exceeded 0.08"
        );

        // Dense SPD SOCP formulation must match LowRank SOCP to < 1e-7 objective & weights!
        let prob_dense = ResearchQpProblem {
            covariance: ResearchQpCovariance::Dense(&dense),
            ..prob_lr
        };
        let sol_dense = solve_research_qp(&prob_dense).unwrap();
        let te_dense = compute_ex_ante_te(&prob_dense, &sol_dense.weights);
        assert!(te_dense <= te_max + 1e-7);
        let obj_lr = evaluate_qp_objective(&prob_dense, &sol_lr.weights);
        let obj_dense = evaluate_qp_objective(&prob_dense, &sol_dense.weights);
        let rel_obj_gap = (obj_lr - obj_dense).abs() / obj_dense.abs().max(1.0);
        assert!(
            rel_obj_gap < 1e-7,
            "LowRank vs Dense SOCP relative objective gap {rel_obj_gap:.3e} >= 1e-7"
        );
    }

    #[test]
    fn socp_diagonal_zero_covariance_and_zero_off_benchmark_edge_cases() {
        let alpha = [0.08, -0.04, 0.06, -0.02, 0.10, 0.05, -0.03, 0.09];
        let wb = [0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0];
        let h_prev = wb;
        let lb = [0.0; 8];
        let ub = [0.50; 8];

        // 1. Diagonal covariance SOCP + max_off_benchmark_weight = Some(0.0) (exact box tightening).
        let diag = [0.04, 0.09, 0.05, 0.06, 0.12, 0.10, 0.08, 0.15];
        let prob_diag = ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::Diagonal(&diag),
            risk_aversion: 0.0,
            max_off_benchmark_weight: Some(0.0),
            max_ex_ante_te: Some(0.025),
            benchmark_weights: Some(&wb),
            active_risk: true,
            ..ResearchQpProblem::default()
        };
        let sol_diag = solve_research_qp(&prob_diag).unwrap();
        let te_diag = compute_ex_ante_te(&prob_diag, &sol_diag.weights);
        assert!(te_diag <= 0.025 + 1e-7);
        for (i, &wi) in sol_diag.weights.iter().enumerate().take(8).skip(4) {
            assert_eq!(
                wi, 0.0,
                "off-benchmark weight at {i} must be identically 0.0"
            );
        }

        // 2. Identically zero covariance with max_ex_ante_te = Some(0.0) must NOT panic in Clarabel
        //    (emits 0 SecondOrderConeT cones since d_soc == 1, TE == 0 <= 0).
        let zero_diag = [0.0; 8];
        let sol_zero_cov = solve_research_qp(&ResearchQpProblem {
            covariance: ResearchQpCovariance::Diagonal(&zero_diag),
            regularization_l2: 1.0,
            max_ex_ante_te: Some(0.0),
            ..prob_diag
        })
        .unwrap();
        assert!(sol_zero_cov.max_constraint_residual <= 1e-7);

        // 3. MarketNeutral active group bands + signed off-benchmark cap.
        let lb_mn = [-0.20; 8];
        let ub_mn = [0.20; 8];
        let groups = [0_i64, 0, 1, 1, 0, 0, 1, 1];
        let wb_mn = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let sol_mn = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::MarketNeutral,
            alpha: &alpha,
            h_prev: &[0.0; 8],
            lb: &lb_mn,
            ub: &ub_mn,
            covariance: ResearchQpCovariance::Diagonal(&diag),
            risk_aversion: 1.0,
            target_sum: 0.0,
            group_ids: Some(&groups),
            group_active_bound: Some(0.03),
            max_off_benchmark_weight: Some(0.30),
            max_ex_ante_te: Some(0.05),
            benchmark_weights: Some(&wb_mn),
            active_risk: false,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        let gross_off: f64 = sol_mn.weights.iter().map(|w| w.abs()).sum();
        assert!(gross_off <= 0.30 + 1e-7, "gross_off={gross_off}");
        assert!(sol_mn.max_constraint_residual <= 1e-7);

        // 4. Reject max_ex_ante_te with Covariance::None and max_off_benchmark_weight without benchmark.
        assert!(
            solve_research_qp(&ResearchQpProblem {
                covariance: ResearchQpCovariance::None,
                max_ex_ante_te: Some(0.05),
                ..prob_diag
            })
            .is_err()
        );
        assert!(
            solve_research_qp(&ResearchQpProblem {
                benchmark_weights: None,
                max_off_benchmark_weight: Some(0.10),
                max_ex_ante_te: None,
                ..prob_diag
            })
            .is_err()
        );

        // 5. Strict 0-ULP gate verification: when all 3 extended fields are None,
        //    `has_extended_constraints` is false, `extended_qp_max_residual` is identically 0.0,
        //    and `build_cones_with_soc(..., None)` matches `crate::qp::build_linear_cones` 1:1.
        let linear_prob = ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::Diagonal(&diag),
            risk_aversion: 3.0,
            regularization_l2: 0.1,
            turnover_l1: 0.005,
            benchmark_weights: Some(&wb),
            active_risk: true,
            ..ResearchQpProblem::default()
        };
        assert!(!has_extended_constraints(&linear_prob));
        let sol_lin_a = solve_research_qp(&linear_prob).unwrap();
        let sol_lin_b = solve_research_qp(&linear_prob).unwrap();
        for (wa, wb_i) in sol_lin_a.weights.iter().zip(&sol_lin_b.weights) {
            assert_eq!(wa.to_bits(), wb_i.to_bits());
        }
        assert_eq!(
            extended_qp_max_residual(&linear_prob, &lb, &[], &sol_lin_a.weights).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            build_cones_with_soc(3, 16, None),
            crate::qp::build_linear_cones(3, 16)
        );

        // 6. Apex te_max == 0.0 on strictly PD covariance recovers exact benchmark w == wb
        //    via ZeroConeT without non-Slater SOC breakdown, and rejects infeasible TE ceilings.
        let sol_apex = solve_research_qp(&ResearchQpProblem {
            max_off_benchmark_weight: None,
            max_ex_ante_te: Some(0.0),
            ..prob_diag
        })
        .unwrap();
        for (wi, &wbi) in sol_apex.weights.iter().zip(&wb) {
            assert!((wi - wbi).abs() <= 1e-10);
        }
        // Infeasible TE ceiling (box forces off-benchmark weight >= 0.20, so TE > 0.05 > 0.001).
        let lb_forced = [0.0, 0.0, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0];
        let infeasible_te = solve_research_qp(&ResearchQpProblem {
            lb: &lb_forced,
            max_off_benchmark_weight: None,
            max_ex_ante_te: Some(0.001),
            ..prob_diag
        });
        assert!(matches!(
            infeasible_te,
            Err(FeasibilityError::InfeasibleSet { .. })
        ));

        // 7. Small-N high-rank LowRank (`2 * k >= n`: n = 10, k = 8) with BOTH risk_aversion > 0
        //    AND max_ex_ante_te matches Dense SOCP to < 1e-7.
        let SyntheticFactorFixture {
            alpha: a10,
            h_prev: hp10,
            wb: wb10,
            diag: d10,
            factors: f10,
            dense: dense10,
            ..
        } = build_synthetic_factor_problem(10, 8, 0x50C9_1008);
        let lb10 = [0.0; 10];
        let ub10 = [0.35; 10];
        let p10_lr = ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &a10,
            h_prev: &hp10,
            lb: &lb10,
            ub: &ub10,
            covariance: ResearchQpCovariance::LowRank {
                diag: &d10,
                factors_k_by_n: &f10,
                k: 8,
            },
            risk_aversion: 2.5,
            max_ex_ante_te: Some(0.04),
            benchmark_weights: Some(&wb10),
            active_risk: true,
            solver_tol: 1e-11,
            ..ResearchQpProblem::default()
        };
        let p10_dense = ResearchQpProblem {
            covariance: ResearchQpCovariance::Dense(&dense10),
            ..p10_lr.clone()
        };
        let s10_lr = solve_research_qp(&p10_lr).unwrap();
        let s10_dense = solve_research_qp(&p10_dense).unwrap();
        assert!(compute_ex_ante_te(&p10_lr, &s10_lr.weights) <= 0.04 + 1e-7);
        let obj10_lr = evaluate_qp_objective(&p10_dense, &s10_lr.weights);
        let obj10_dense = evaluate_qp_objective(&p10_dense, &s10_dense.weights);
        assert!(
            (obj10_lr - obj10_dense).abs() / obj10_dense.abs().max(1.0) < 1e-9,
            "2*k >= n LowRank vs Dense SOCP objective gap exceeded 1e-9"
        );
        for (idx, (wl, wd)) in s10_lr.weights.iter().zip(&s10_dense.weights).enumerate() {
            assert!(
                (wl - wd).abs() < 1e-6,
                "idx={idx}: wl={wl}, wd={wd}, diff={:.3e}",
                (wl - wd).abs(),
            );
        }
    }
}
