//! Pure-Rust Over-Relaxed Woodbury-ADMM Constrained Convex QP Solver (`admm`).
//!
//! Solves low-rank-plus-diagonal, diagonal, or zero-covariance single-section portfolio QPs
//! with $L_1$/$L_2$ turnover, box bounds, and two-sided linear constraints (budget / net bounds,
//! group neutrality / active bands / concentration caps, style neutrality / bands, and
//! long-only off-benchmark weight caps) in $O(N (K + M) + (K + M)^2)$ work per iteration using
//! a single $(K + M) \times (K + M)$ `so_linalg::CholeskySolver` factorization per $\rho$-epoch.
//!
//! Supports warm-starting across consecutive rebalance dates, optional causal $\lambda_{\text{TE}}$
//! geometric bisection on day-$t$ covariance (`target_ex_ante_te`), and automatic fail-safe
//! fallback to Clarabel [`solve_research_qp`] on unsupported problem classes or non-convergence.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use so_linalg::{CholeskySolver, Mat, Par, col_ref_from_slice};

use crate::error::FeasibilityError;
use crate::numerics::{BOX_BOUND_TOL, safe_clamp};
use crate::qp::{
    ResearchQpCovariance, ResearchQpMode, ResearchQpProblem, ResearchQpSolution,
    compute_qp_max_residual, solve_research_qp,
};
use crate::qp_socp::{
    OFF_BENCHMARK_TOL, compute_ex_ante_te, evaluate_qp_objective, has_extended_constraints,
    needs_signed_off_benchmark_epigraph, tighten_zero_off_benchmark_bounds,
    validate_extended_qp_params,
};

#[inline]
fn canonicalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn l2_norm_slice(v: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for &x in v {
        sum += x * x;
    }
    sum.sqrt()
}

/// Configuration for [`solve_admm_qp`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdmmConfig {
    /// Maximum ADMM iterations per solve before checking fallback / convergence (default `1200`).
    pub max_iter: usize,
    /// Relative/absolute primal and dual residual stopping tolerance (default `1e-7`).
    pub tol: f64,
    /// Over-relaxation factor $\omega \in [1.0, 1.95]$ (recommended `[1.5, 1.8]`, default `1.6`).
    pub over_relaxation: f64,
    /// Cadence in iterations for residual checks and bounded $\rho$-adaptation (default `25`).
    pub adapt_interval: usize,
    /// Optional causal ex-ante tracking-error target (`||(Sigma)^{1/2}(w - w_ref)||_2`)
    /// tracked via warm-started geometric bisection on `risk_aversion` using day-`t` `Sigma` only.
    pub target_ex_ante_te: Option<f64>,
    /// Absolute ex-ante tracking-error convergence band for `target_ex_ante_te` bisection (default `1e-3`).
    pub te_tol: f64,
    /// Maximum outer geometric bisection steps when `target_ex_ante_te` is set (default `10`).
    pub max_te_bisection_steps: usize,
    /// Delegate automatically to Clarabel [`solve_research_qp`] when the problem uses unsupported
    /// cones/constraints or when ADMM residuals exceed tolerance at `max_iter` (default `true`).
    pub fallback_to_clarabel: bool,
    /// Optional initial penalty parameter $\rho_1 > 0$ overriding the diagonal-median heuristic.
    #[serde(default)]
    pub initial_rho: Option<f64>,
}

impl Default for AdmmConfig {
    fn default() -> Self {
        Self {
            max_iter: 1200,
            tol: 1e-7,
            over_relaxation: 1.6,
            adapt_interval: 25,
            target_ex_ante_te: None,
            te_tol: 1e-3,
            max_te_bisection_steps: 10,
            fallback_to_clarabel: true,
            initial_rho: None,
        }
    }
}

impl AdmmConfig {
    /// Validate ADMM solver configuration parameters fail-closed.
    pub fn validate(&self) -> Result<(), FeasibilityError> {
        if self.max_iter == 0 {
            return Err(FeasibilityError::Declaration {
                reason: "AdmmConfig max_iter must be >= 1".into(),
            });
        }
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(FeasibilityError::Declaration {
                reason: format!("AdmmConfig tol must be finite and > 0, got {}", self.tol),
            });
        }
        if !self.over_relaxation.is_finite() || !(1.0..=1.95).contains(&self.over_relaxation) {
            return Err(FeasibilityError::Declaration {
                reason: format!(
                    "AdmmConfig over_relaxation must lie in [1.0, 1.95], got {}",
                    self.over_relaxation
                ),
            });
        }
        if self.adapt_interval == 0 {
            return Err(FeasibilityError::Declaration {
                reason: "AdmmConfig adapt_interval must be >= 1".into(),
            });
        }
        if let Some(target_te) = self.target_ex_ante_te {
            if !target_te.is_finite() || target_te <= 0.0 {
                return Err(FeasibilityError::Declaration {
                    reason: format!(
                        "AdmmConfig target_ex_ante_te must be finite and > 0, got {target_te}"
                    ),
                });
            }
            if !self.te_tol.is_finite() || self.te_tol <= 0.0 {
                return Err(FeasibilityError::Declaration {
                    reason: format!(
                        "AdmmConfig te_tol must be finite and > 0, got {}",
                        self.te_tol
                    ),
                });
            }
            if self.max_te_bisection_steps == 0 {
                return Err(FeasibilityError::Declaration {
                    reason: "AdmmConfig max_te_bisection_steps must be >= 1".into(),
                });
            }
        }
        if let Some(rho) = self.initial_rho
            && (!rho.is_finite() || rho <= 0.0)
        {
            return Err(FeasibilityError::Declaration {
                reason: format!("AdmmConfig initial_rho must be finite and > 0, got {rho}"),
            });
        }
        Ok(())
    }
}

/// Reusable primal, consensus, and unscaled dual multiplier state for warm-starting
/// consecutive rebalance solves or outer $\lambda_{\text{TE}}$ bisection steps.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AdmmWarmStart {
    /// Active-weight primal vector `x = w - w_ref` (length `n_assets`).
    pub x: Vec<f64>,
    /// Box-projected consensus vector `z_1` (length `n_assets`).
    pub z1: Vec<f64>,
    /// Normalized linear-band consensus vector `z_2` (length `m_rows`).
    pub z2: Vec<f64>,
    /// $L_1$ turnover-delta consensus vector `z_3` (length `n_assets` when `turnover_l1 > 0`, else `0`).
    pub z3: Vec<f64>,
    /// Unscaled dual vector `u_1 = rho_1 * y_1` (length `n_assets`).
    pub dual1: Vec<f64>,
    /// Unscaled dual vector `u_2 = rho_2 * y_2` (length `m_rows`).
    pub dual2: Vec<f64>,
    /// Unscaled dual vector `u_3 = rho_3 * y_3` (length `n_assets` or `0`).
    pub dual3: Vec<f64>,
    /// Last effective `risk_aversion` ($\lambda_{\text{TE}}$) used by causal TE bisection.
    pub last_risk_aversion: Option<f64>,
}

/// Solution and convergence diagnostics returned by [`solve_admm_qp`].
#[derive(Debug, Clone, PartialEq)]
pub struct AdmmSolution {
    pub weights: Vec<f64>,
    pub status: String,
    pub iterations: usize,
    pub primal_residual: f64,
    pub dual_residual: f64,
    pub max_constraint_residual: f64,
    pub objective: f64,
    pub ex_ante_te: f64,
    pub effective_risk_aversion: f64,
    pub used_fallback: bool,
}

impl AdmmSolution {
    fn from_clarabel(
        prob: &ResearchQpProblem<'_>,
        sol: ResearchQpSolution,
        effective_risk_aversion: f64,
        extra_iters: usize,
    ) -> Self {
        let objective = evaluate_qp_objective(prob, &sol.weights);
        let ex_ante_te = compute_ex_ante_te(prob, &sol.weights);
        Self {
            weights: sol.weights,
            status: sol.status,
            iterations: extra_iters.saturating_add(sol.iterations),
            primal_residual: 0.0,
            dual_residual: 0.0,
            max_constraint_residual: sol.max_constraint_residual,
            objective,
            ex_ante_te,
            effective_risk_aversion,
            used_fallback: true,
        }
    }
}

/// Pre-validated active-coordinate problem representation shared across $\lambda_{\text{TE}}$ steps.
struct PreparedAdmmProblem<'a> {
    n: usize,
    w_ref: Vec<f64>,
    eff_lb: Vec<f64>,
    ub_safe: Vec<f64>,
    x_l: Vec<f64>,
    x_u: Vec<f64>,
    x_prev: Vec<f64>,
    c_vec: Vec<f64>,
    c_norm: f64,
    cov_diag: Vec<f64>,
    factors_k_by_n: &'a [f64],
    k_lr: usize,
    a_hat: Vec<f64>,
    la_hat: Vec<f64>,
    ua_hat: Vec<f64>,
    m_rows: usize,
    max_row_norm: f64,
    group_members: Vec<Vec<usize>>,
}

// UPSTREAM-CANDIDATE(StatOxide#16, LinearSpan#35): Reusable factored (K + M) x (K + M)
// Cholesky Woodbury solver `(D_0 + V^T V) x = r` for vector-diagonal `D_0`.
struct WoodburyFactor {
    d0_inv: Vec<f64>,
    v_rows: Vec<f64>,
    p_dim: usize,
    n_dim: usize,
    chol: Option<CholeskySolver>,
}

impl WoodburyFactor {
    fn build(
        d_q: &[f64],
        rhos: [f64; 3],
        gamma: f64,
        factors_k_by_n: &[f64],
        k_eff: usize,
        a_hat: &[f64],
        m_rows: usize,
    ) -> Result<Self, FeasibilityError> {
        let [rho1, rho2, rho3] = rhos;
        let n = d_q.len();
        let mut d0_inv = Vec::with_capacity(n);
        for &dqi in d_q {
            let d0 = dqi + rho1 + rho3;
            if !d0.is_finite() || d0 <= 0.0 {
                return Err(FeasibilityError::InfeasibleSet {
                    reason: "ADMM Woodbury diagonal d0 is non-positive or non-finite".into(),
                });
            }
            d0_inv.push(1.0 / d0);
        }

        let p_dim = k_eff + m_rows;
        if p_dim == 0 {
            return Ok(Self {
                d0_inv,
                v_rows: Vec::new(),
                p_dim: 0,
                n_dim: n,
                chol: None,
            });
        }

        let mut v_rows = vec![0.0_f64; p_dim * n];
        if k_eff > 0 {
            let root_gamma = gamma.max(0.0).sqrt();
            for r in 0..k_eff {
                let src = &factors_k_by_n[r * n..(r + 1) * n];
                let dst = &mut v_rows[r * n..(r + 1) * n];
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = root_gamma * s;
                }
            }
        }
        if m_rows > 0 {
            let root_rho2 = rho2.max(0.0).sqrt();
            for r in 0..m_rows {
                let src = &a_hat[r * n..(r + 1) * n];
                let dst = &mut v_rows[(k_eff + r) * n..(k_eff + r + 1) * n];
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = root_rho2 * s;
                }
            }
        }

        let mut s_mat = Mat::<f64>::zeros(p_dim, p_dim);
        for p in 0..p_dim {
            let vp = &v_rows[p * n..(p + 1) * n];
            for q in p..p_dim {
                let vq = &v_rows[q * n..(q + 1) * n];
                let mut acc = if p == q { 1.0 } else { 0.0 };
                for i in 0..n {
                    acc += vp[i] * vq[i] * d0_inv[i];
                }
                if !acc.is_finite() {
                    return Err(FeasibilityError::InfeasibleSet {
                        reason: "ADMM Woodbury capacitance matrix overflowed finite f64".into(),
                    });
                }
                s_mat[(p, q)] = acc;
                s_mat[(q, p)] = acc;
            }
        }

        let chol = CholeskySolver::factor_with_par(s_mat.as_ref(), Par::Seq).map_err(|err| {
            FeasibilityError::InfeasibleSet {
                reason: format!("ADMM Woodbury Cholesky factorization failed: {err}"),
            }
        })?;

        Ok(Self {
            d0_inv,
            v_rows,
            p_dim,
            n_dim: n,
            chol: Some(chol),
        })
    }

    fn solve_into(
        &self,
        rhs: &[f64],
        out_x: &mut [f64],
        v_buf: &mut [f64],
        u_buf: &mut [f64],
        vt_s_buf: &mut [f64],
    ) -> Result<(), FeasibilityError> {
        let n = self.n_dim;
        for i in 0..n {
            v_buf[i] = self.d0_inv[i] * rhs[i];
        }
        let Some(ref chol) = self.chol else {
            out_x.copy_from_slice(v_buf);
            return Ok(());
        };
        for (p, u_slot) in u_buf.iter_mut().enumerate().take(self.p_dim) {
            let vp = &self.v_rows[p * n..(p + 1) * n];
            let mut dot = 0.0_f64;
            for i in 0..n {
                dot += vp[i] * v_buf[i];
            }
            *u_slot = dot;
        }
        let s_col = chol
            .solve(col_ref_from_slice(&u_buf[..self.p_dim]))
            .map_err(|err| FeasibilityError::InfeasibleSet {
                reason: format!("ADMM Woodbury triangular solve failed: {err}"),
            })?;
        vt_s_buf.fill(0.0);
        for p in 0..self.p_dim {
            let sp = s_col[p];
            if sp != 0.0 {
                let vp = &self.v_rows[p * n..(p + 1) * n];
                for i in 0..n {
                    vt_s_buf[i] += sp * vp[i];
                }
            }
        }
        for i in 0..n {
            out_x[i] = v_buf[i] - self.d0_inv[i] * vt_s_buf[i];
        }
        Ok(())
    }
}

struct SingleAdmmOutcome {
    weights: Vec<f64>,
    iterations: usize,
    r_prim: f64,
    r_dual: f64,
    max_con_res: f64,
    converged: bool,
}

fn median_positive(values: &[f64]) -> Option<f64> {
    let mut pos: Vec<f64> = values
        .iter()
        .copied()
        .filter(|&v| v.is_finite() && v > 0.0)
        .collect();
    if pos.is_empty() {
        return None;
    }
    pos.sort_by(f64::total_cmp);
    let mid = pos.len() / 2;
    if pos.len() % 2 == 1 {
        Some(pos[mid])
    } else {
        Some(0.5 * (pos[mid - 1] + pos[mid]))
    }
}

// UPSTREAM-CANDIDATE(StatOxide#16, LinearSpan#35): Core 3-block Over-Relaxed Woodbury-ADMM
// constrained convex QP kernel with bounded residual-balancing penalty adaptation.
fn run_woodbury_admm_core(
    prob: &ResearchQpProblem<'_>,
    prep: &PreparedAdmmProblem<'_>,
    gamma: f64,
    cfg: &AdmmConfig,
    ws: &mut AdmmWarmStart,
) -> Result<SingleAdmmOutcome, FeasibilityError> {
    let n = prep.n;
    let m = prep.m_rows;
    let has_l1 = prob.turnover_l1 > 0.0;
    let diag_extra = prob.regularization_l2 + prob.turnover_l2;
    let raw_d_q: Vec<f64> = prep
        .cov_diag
        .iter()
        .map(|&di| gamma * di.max(0.0) + diag_extra)
        .collect();
    let c_inf_raw = prep.c_vec.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    // Equilibrate objective by s_obj = max(median(d_Q > 0), ||c||_inf) so ADMM iterates are
    // strictly invariant to positive objective rescaling J(w) -> s * J(w) across all unit systems.
    let s_obj_raw = median_positive(&raw_d_q).unwrap_or(0.0).max(c_inf_raw);
    let s_obj = if s_obj_raw.is_finite() && s_obj_raw > 0.0 {
        s_obj_raw
    } else {
        1.0
    };
    let inv_s_obj = 1.0 / s_obj;

    let d_q: Vec<f64> = raw_d_q.iter().map(|&d| d * inv_s_obj).collect();
    let c_scaled: Vec<f64> = prep.c_vec.iter().map(|&c| c * inv_s_obj).collect();
    let c_scaled_norm = prep.c_norm * inv_s_obj;
    let gamma_scaled = gamma * inv_s_obj;
    let tau1_scaled = prob.turnover_l1 * inv_s_obj;
    let k_eff = if gamma_scaled > 0.0 { prep.k_lr } else { 0 };

    let valid_ws = ws.x.len() == n
        && ws.z1.len() == n
        && ws.z2.len() == m
        && ws.dual1.len() == n
        && ws.dual2.len() == m
        && (!has_l1 || (ws.z3.len() == n && ws.dual3.len() == n))
        && ws.x.iter().all(|v| v.is_finite())
        && ws.z1.iter().all(|v| v.is_finite())
        && ws.z2.iter().all(|v| v.is_finite())
        && ws.dual1.iter().all(|v| v.is_finite())
        && ws.dual2.iter().all(|v| v.is_finite())
        && ws.z3.iter().all(|v| v.is_finite())
        && ws.dual3.iter().all(|v| v.is_finite());

    let mut rho1 = cfg
        .initial_rho
        .map(|r| r.clamp(1e-4, 1e6))
        .unwrap_or_else(|| {
            if let Some(med) = median_positive(&d_q) {
                (2.0 * med).clamp(1e-2, 1e4)
            } else {
                (c_inf_raw * inv_s_obj).max(1.0).clamp(1e-2, 1e4)
            }
        });
    let mut rho3 = if has_l1 { rho1 } else { 0.0 };
    let mut rho2 = if m > 0 { 25.0 * rho1 } else { 0.0 };

    let mut factor = WoodburyFactor::build(
        &d_q,
        [rho1, rho2, rho3],
        gamma_scaled,
        prep.factors_k_by_n,
        k_eff,
        &prep.a_hat,
        m,
    )?;

    let mut x = vec![0.0_f64; n];
    let mut z1 = vec![0.0_f64; n];
    let mut z2 = vec![0.0_f64; m];
    let mut z3 = if has_l1 { vec![0.0_f64; n] } else { Vec::new() };
    let mut y1 = vec![0.0_f64; n];
    let mut y2 = vec![0.0_f64; m];
    let mut y3 = if has_l1 { vec![0.0_f64; n] } else { Vec::new() };

    if valid_ws {
        x.copy_from_slice(&ws.x);
        for i in 0..n {
            z1[i] = safe_clamp(ws.z1[i], prep.x_l[i], prep.x_u[i]);
            y1[i] = (ws.dual1[i] * inv_s_obj) / rho1;
        }
        for r in 0..m {
            z2[r] = safe_clamp(ws.z2[r], prep.la_hat[r], prep.ua_hat[r]);
            y2[r] = (ws.dual2[r] * inv_s_obj) / rho2;
        }
        if has_l1 {
            z3.copy_from_slice(&ws.z3);
            for i in 0..n {
                y3[i] = (ws.dual3[i] * inv_s_obj) / rho3;
            }
        }
    } else {
        for i in 0..n {
            let x0 = safe_clamp(0.0, prep.x_l[i], prep.x_u[i]);
            x[i] = x0;
            z1[i] = x0;
        }
        for r in 0..m {
            let row = &prep.a_hat[r * n..(r + 1) * n];
            let ax: f64 = row.iter().zip(&x).map(|(&a, &xi)| a * xi).sum();
            z2[r] = safe_clamp(ax, prep.la_hat[r], prep.ua_hat[r]);
        }
        if has_l1 {
            for i in 0..n {
                z3[i] = x[i] - prep.x_prev[i];
            }
        }
    }

    let omega = cfg.over_relaxation;
    let om_1 = 1.0 - omega;
    let eps_base = cfg.tol.min(1e-7);
    let eps_scaled = (eps_base / prep.max_row_norm.sqrt()).max(1e-9);
    let freeze_after = cfg.max_iter / 2;
    let mut n_adapt = 0_usize;

    let mut rhs = vec![0.0_f64; n];
    let mut v_buf = vec![0.0_f64; n];
    let mut u_buf = vec![0.0_f64; k_eff + m];
    let mut vt_s_buf = vec![0.0_f64; n];
    let mut ax_buf = vec![0.0_f64; m];
    let mut z1_new = vec![0.0_f64; n];
    let mut z2_new = vec![0.0_f64; m];
    let mut z3_new = if has_l1 { vec![0.0_f64; n] } else { Vec::new() };
    let mut dual_vec = vec![0.0_f64; n];
    let mut w_cand = vec![0.0_f64; n];

    let mut r_prim = f64::INFINITY;
    let mut r_dual = f64::INFINITY;
    let mut s_p = 1.0_f64;
    let mut s_d = 1.0_f64;
    let mut converged = false;
    let mut final_iter = 0_usize;

    for iter in 1..=cfg.max_iter {
        final_iter = iter;
        // 1. Assemble x-subproblem RHS.
        for i in 0..n {
            let mut ri = c_scaled[i] + rho1 * (z1[i] - y1[i]);
            if has_l1 {
                ri += rho3 * (prep.x_prev[i] + z3[i] - y3[i]);
            }
            rhs[i] = ri;
        }
        for r in 0..m {
            let scale = rho2 * (z2[r] - y2[r]);
            if scale != 0.0 {
                let a_row = &prep.a_hat[r * n..(r + 1) * n];
                for i in 0..n {
                    rhs[i] += scale * a_row[i];
                }
            }
        }

        // 2. Woodbury O(N * (K + M)) linear solve.
        factor.solve_into(&rhs, &mut x, &mut v_buf, &mut u_buf, &mut vt_s_buf)?;

        // 3. Over-relaxed proximal & scaled dual updates.
        for i in 0..n {
            let x_hat1 = omega * x[i] + om_1 * z1[i];
            let z1_i = safe_clamp(x_hat1 + y1[i], prep.x_l[i], prep.x_u[i]);
            z1_new[i] = z1_i;
            y1[i] += x_hat1 - z1_i;
        }
        for r in 0..m {
            let a_row = &prep.a_hat[r * n..(r + 1) * n];
            let mut dot = 0.0_f64;
            for i in 0..n {
                dot += a_row[i] * x[i];
            }
            ax_buf[r] = dot;
            let ax_hat = omega * dot + om_1 * z2[r];
            let z2_r = safe_clamp(ax_hat + y2[r], prep.la_hat[r], prep.ua_hat[r]);
            z2_new[r] = z2_r;
            y2[r] += ax_hat - z2_r;
        }
        if has_l1 {
            let thresh = tau1_scaled / rho3;
            for i in 0..n {
                let dx = x[i] - prep.x_prev[i];
                let dx_hat = omega * dx + om_1 * z3[i];
                let t3 = dx_hat + y3[i];
                let z3_i = if t3 > thresh {
                    t3 - thresh
                } else if t3 < -thresh {
                    t3 + thresh
                } else {
                    0.0
                };
                z3_new[i] = z3_i;
                y3[i] += dx_hat - z3_i;
            }
        }

        let check_now =
            (valid_ws && iter == 1) || iter % cfg.adapt_interval == 0 || iter == cfg.max_iter;
        if check_now {
            let mut rp1_sq = 0.0_f64;
            let mut rp3_sq = 0.0_f64;
            for i in 0..n {
                let d1 = x[i] - z1_new[i];
                rp1_sq += d1 * d1;
                dual_vec[i] = rho1 * (z1_new[i] - z1[i]);
                if has_l1 {
                    let d3 = (x[i] - prep.x_prev[i]) - z3_new[i];
                    rp3_sq += d3 * d3;
                    dual_vec[i] += rho3 * (z3_new[i] - z3[i]);
                }
            }
            let mut rp2_sq = 0.0_f64;
            for r in 0..m {
                let d2 = ax_buf[r] - z2_new[r];
                rp2_sq += d2 * d2;
                let dz2 = rho2 * (z2_new[r] - z2[r]);
                if dz2 != 0.0 {
                    let a_row = &prep.a_hat[r * n..(r + 1) * n];
                    for i in 0..n {
                        dual_vec[i] += dz2 * a_row[i];
                    }
                }
            }
            r_prim = rp1_sq.sqrt().max(rp2_sq.sqrt()).max(rp3_sq.sqrt());
            r_dual = l2_norm_slice(&dual_vec);
            if !r_prim.is_finite() || !r_dual.is_finite() {
                return Err(FeasibilityError::InfeasibleSet {
                    reason: "ADMM encountered non-finite primal/dual residuals".into(),
                });
            }

            s_p = 1.0_f64
                .max(l2_norm_slice(&x))
                .max(l2_norm_slice(&z1_new))
                .max(l2_norm_slice(&z2_new));
            for i in 0..n {
                dual_vec[i] = rho1 * y1[i] + if has_l1 { rho3 * y3[i] } else { 0.0 };
            }
            for r in 0..m {
                let u2_r = rho2 * y2[r];
                if u2_r != 0.0 {
                    let a_row = &prep.a_hat[r * n..(r + 1) * n];
                    for i in 0..n {
                        dual_vec[i] += u2_r * a_row[i];
                    }
                }
            }
            s_d = 1.0_f64.max(c_scaled_norm).max(l2_norm_slice(&dual_vec));

            z1.copy_from_slice(&z1_new);
            z2.copy_from_slice(&z2_new);
            if has_l1 {
                z3.copy_from_slice(&z3_new);
            }

            if r_prim <= eps_scaled * s_p && r_dual <= eps_scaled * s_d {
                extract_candidate_weights(prob, prep, &z1, &mut w_cand);
                let con_res = compute_qp_max_residual(
                    prob,
                    &prep.eff_lb,
                    &prep.ub_safe,
                    &prep.group_members,
                    &w_cand,
                );
                if con_res <= 5e-7 {
                    converged = true;
                    break;
                }
            }

            if iter <= freeze_after && n_adapt < 6 && iter % cfg.adapt_interval == 0 {
                let scale = if r_prim > 10.0 * r_dual && rho1 < 1e6 {
                    Some(2.0_f64)
                } else if r_dual > 10.0 * r_prim && rho1 > 1e-5 {
                    Some(0.5_f64)
                } else {
                    None
                };
                if let Some(mult) = scale {
                    let inv_mult = 1.0 / mult;
                    rho1 *= mult;
                    rho2 *= mult;
                    rho3 *= mult;
                    for v in &mut y1 {
                        *v *= inv_mult;
                    }
                    for v in &mut y2 {
                        *v *= inv_mult;
                    }
                    for v in &mut y3 {
                        *v *= inv_mult;
                    }
                    factor = WoodburyFactor::build(
                        &d_q,
                        [rho1, rho2, rho3],
                        gamma_scaled,
                        prep.factors_k_by_n,
                        k_eff,
                        &prep.a_hat,
                        m,
                    )?;
                    n_adapt += 1;
                }
            }
        } else {
            z1.copy_from_slice(&z1_new);
            z2.copy_from_slice(&z2_new);
            if has_l1 {
                z3.copy_from_slice(&z3_new);
            }
        }
    }

    if !converged {
        extract_candidate_weights(prob, prep, &z1, &mut w_cand);
    }
    let max_con_res = compute_qp_max_residual(
        prob,
        &prep.eff_lb,
        &prep.ub_safe,
        &prep.group_members,
        &w_cand,
    );
    let acceptable_at_end = converged
        || (w_cand.iter().all(|v| v.is_finite())
            && max_con_res <= 1e-6
            && r_prim <= 10.0 * eps_base * s_p
            && r_dual <= 10.0 * eps_base * s_d);

    ws.x = x;
    ws.z1 = z1;
    ws.z2 = z2;
    ws.z3 = z3;
    ws.dual1 = y1.into_iter().map(|v| (rho1 * s_obj) * v).collect();
    ws.dual2 = y2.into_iter().map(|v| (rho2 * s_obj) * v).collect();
    ws.dual3 = y3.into_iter().map(|v| (rho3 * s_obj) * v).collect();
    ws.last_risk_aversion = Some(gamma);

    Ok(SingleAdmmOutcome {
        weights: w_cand,
        iterations: final_iter,
        r_prim,
        r_dual: r_dual * s_obj,
        max_con_res,
        converged: acceptable_at_end,
    })
}

fn extract_candidate_weights(
    prob: &ResearchQpProblem<'_>,
    prep: &PreparedAdmmProblem<'_>,
    z1: &[f64],
    out_w: &mut [f64],
) {
    let n = prep.n;
    for i in 0..n {
        out_w[i] = canonicalize_zero(safe_clamp(
            prep.w_ref[i] + z1[i],
            prep.eff_lb[i],
            prep.ub_safe[i],
        ));
    }
    // Optional non-degrading budget polish within box bounds when small O(1e-8) sum drift exists.
    if prob.enforce_target_sum {
        let sum_w: f64 = out_w.iter().sum();
        let diff = prob.target_sum - sum_w;
        if diff.abs() > 1e-12 {
            let mut tot_room = 0.0_f64;
            for i in 0..n {
                let room = if diff > 0.0 {
                    (prep.ub_safe[i] - out_w[i]).max(0.0)
                } else {
                    (out_w[i] - prep.eff_lb[i]).max(0.0)
                };
                tot_room += room;
            }
            if tot_room > diff.abs() {
                let raw_res = compute_qp_max_residual(
                    prob,
                    &prep.eff_lb,
                    &prep.ub_safe,
                    &prep.group_members,
                    out_w,
                );
                let mut polished = out_w.to_vec();
                for i in 0..n {
                    let room = if diff > 0.0 {
                        (prep.ub_safe[i] - out_w[i]).max(0.0)
                    } else {
                        (out_w[i] - prep.eff_lb[i]).max(0.0)
                    };
                    polished[i] = canonicalize_zero(safe_clamp(
                        out_w[i] + diff * (room / tot_room),
                        prep.eff_lb[i],
                        prep.ub_safe[i],
                    ));
                }
                let pol_res = compute_qp_max_residual(
                    prob,
                    &prep.eff_lb,
                    &prep.ub_safe,
                    &prep.group_members,
                    &polished,
                );
                if pol_res < raw_res {
                    out_w.copy_from_slice(&polished);
                }
            }
        }
    }
}

/// Prepare and validate [`ResearchQpProblem`], returning `Ok(Err(early_or_fallback_sol))`
/// when an exact short-circuit or upfront Clarabel fallback handles the solve immediately.
fn prepare_admm_problem<'a>(
    prob: &'a ResearchQpProblem<'a>,
    cfg: &AdmmConfig,
) -> Result<Result<PreparedAdmmProblem<'a>, AdmmSolution>, FeasibilityError> {
    let n = prob.alpha.len();
    if n == 0 {
        return Ok(Err(AdmmSolution {
            weights: Vec::new(),
            status: "solved".into(),
            iterations: 0,
            primal_residual: 0.0,
            dual_residual: 0.0,
            max_constraint_residual: 0.0,
            objective: 0.0,
            ex_ante_te: 0.0,
            effective_risk_aversion: prob.risk_aversion,
            used_fallback: false,
        }));
    }
    if prob.h_prev.len() != n || prob.lb.len() != n || prob.ub.len() != n {
        return Err(FeasibilityError::Declaration {
            reason: "QP input lengths (alpha/h_prev/lb/ub) must match".into(),
        });
    }
    if !prob.risk_aversion.is_finite()
        || prob.risk_aversion < 0.0
        || !prob.regularization_l2.is_finite()
        || prob.regularization_l2 < 0.0
        || !prob.turnover_l1.is_finite()
        || prob.turnover_l1 < 0.0
        || !prob.turnover_l2.is_finite()
        || prob.turnover_l2 < 0.0
        || !prob.min_pos_weight.is_finite()
        || prob.min_pos_weight < 0.0
        || !prob.target_sum.is_finite()
    {
        return Err(FeasibilityError::Declaration {
            reason: "QP objective parameters must be finite and non-negative".into(),
        });
    }
    if let Some(g) = prob.group_ids
        && g.len() != n
    {
        return Err(FeasibilityError::Declaration {
            reason: "QP group_ids length must match n_assets".into(),
        });
    }
    if let Some(bw) = prob.benchmark_weights
        && (bw.len() != n || bw.iter().any(|v| !v.is_finite()))
    {
        return Err(FeasibilityError::Declaration {
            reason: "QP benchmark_weights must be finite and match n_assets".into(),
        });
    }
    if let Some(delta) = prob.max_active_weight
        && (!delta.is_finite() || delta < 0.0)
    {
        return Err(FeasibilityError::Declaration {
            reason: format!("QP max_active_weight must be finite and >= 0, got {delta}"),
        });
    }
    if let Some((lo, hi)) = prob.net_bounds
        && (!lo.is_finite() || !hi.is_finite() || lo > hi + BOX_BOUND_TOL)
    {
        return Err(FeasibilityError::Declaration {
            reason: format!("QP invalid or infeasible net_bounds: ({lo}, {hi})"),
        });
    }
    if prob.n_styles > 0 {
        let Some(st) = prob.styles else {
            return Err(FeasibilityError::Declaration {
                reason: "QP styles matrix missing when n_styles > 0".into(),
            });
        };
        if st.len() != n * prob.n_styles {
            return Err(FeasibilityError::Declaration {
                reason: "QP styles matrix length must equal n_assets * n_styles".into(),
            });
        }
    }
    if let Some(sb) = prob.style_bounds
        && sb.len() != prob.n_styles
    {
        return Err(FeasibilityError::Declaration {
            reason: "QP style_bounds length must match n_styles".into(),
        });
    }
    validate_extended_qp_params(prob)?;
    if cfg.target_ex_ante_te.is_some() && matches!(prob.covariance, ResearchQpCovariance::None) {
        return Err(FeasibilityError::Declaration {
            reason: "ADMM target_ex_ante_te requires a covariance matrix".into(),
        });
    }

    let mut eff_lb = Vec::with_capacity(n);
    let mut ub_safe = Vec::with_capacity(n);
    let mut max_abs_alpha = 0.0_f64;
    let mut max_abs_h_prev = 0.0_f64;
    for i in 0..n {
        let (ai, hi, lbi, ubi) = (prob.alpha[i], prob.h_prev[i], prob.lb[i], prob.ub[i]);
        if !ai.is_finite() || !hi.is_finite() || !lbi.is_finite() || !ubi.is_finite() {
            return Err(FeasibilityError::Declaration {
                reason: format!("QP non-finite input at index {i}"),
            });
        }
        if lbi > ubi + BOX_BOUND_TOL {
            return Err(FeasibilityError::Declaration {
                reason: format!("QP infeasible box bounds at index {i}: lb={lbi} > ub={ubi}"),
            });
        }
        max_abs_alpha = max_abs_alpha.max(ai.abs());
        max_abs_h_prev = max_abs_h_prev.max(hi.abs());
        eff_lb.push(lbi);
        ub_safe.push(ubi.max(lbi));
    }

    if let (Some(delta), Some(wb)) = (prob.max_active_weight, prob.benchmark_weights) {
        for i in 0..n {
            let lo = eff_lb[i].max(wb[i] - delta);
            let hi = ub_safe[i].min(wb[i] + delta);
            if lo > hi + BOX_BOUND_TOL {
                return Err(FeasibilityError::InfeasibleSet {
                    reason: format!(
                        "QP infeasible active weight bounds at index {i}: eff_lb={lo} > eff_ub={hi}"
                    ),
                });
            }
            eff_lb[i] = lo;
            ub_safe[i] = hi.max(lo);
        }
    }
    tighten_zero_off_benchmark_bounds(prob, &mut eff_lb, &mut ub_safe)?;

    let mut group_members: Vec<Vec<usize>> = Vec::new();
    if let Some(gids) = prob.group_ids {
        let mut gmap: BTreeMap<i64, usize> = BTreeMap::new();
        for (i, &gid) in gids.iter().enumerate() {
            let next = group_members.len();
            let idx = *gmap.entry(gid).or_insert_with(|| {
                group_members.push(Vec::new());
                next
            });
            group_members[idx].push(i);
        }
    }

    let all_lb_zero = eff_lb.iter().all(|v| v.abs() <= 1e-12);
    let all_ub_nonneg = ub_safe.iter().all(|v| *v >= -1e-12);
    let all_zero_in_box = eff_lb
        .iter()
        .zip(&ub_safe)
        .all(|(&lo, &hi)| lo <= 0.0 && hi >= 0.0);

    // AF-042 all-cash short-circuit
    if prob.mode == ResearchQpMode::LongOnly
        && prob.enforce_target_sum
        && prob.target_sum.abs() <= 1e-12
        && all_lb_zero
        && all_ub_nonneg
        && !(prob.group_neutral && !group_members.is_empty())
        && !(prob.style_neutral && prob.n_styles > 0)
        && !has_extended_constraints(prob)
    {
        let zeros = vec![0.0; n];
        return Ok(Err(AdmmSolution {
            objective: evaluate_qp_objective(prob, &zeros),
            ex_ante_te: compute_ex_ante_te(prob, &zeros),
            weights: zeros,
            status: "solved".into(),
            iterations: 0,
            primal_residual: 0.0,
            dual_residual: 0.0,
            max_constraint_residual: 0.0,
            effective_risk_aversion: prob.risk_aversion,
            used_fallback: false,
        }));
    }

    // AF-117 zero-optimal short-circuit
    let no_active_risk_pull = !prob.active_risk
        || prob
            .benchmark_weights
            .is_none_or(|wb| wb.iter().all(|v| v.abs() <= 1e-12))
        || (prob.risk_aversion == 0.0 && prob.regularization_l2 == 0.0);
    let net_allows_zero = if prob.enforce_target_sum {
        prob.target_sum.abs() <= 1e-12
    } else if let Some((lo, hi)) = prob.net_bounds {
        lo <= 1e-12 && hi >= -1e-12
    } else {
        true
    };
    if max_abs_alpha <= 1e-12
        && max_abs_h_prev <= 1e-12
        && no_active_risk_pull
        && net_allows_zero
        && all_zero_in_box
    {
        let zeros = vec![0.0; n];
        if compute_qp_max_residual(prob, &eff_lb, &ub_safe, &group_members, &zeros) <= 1e-12 {
            return Ok(Err(AdmmSolution {
                objective: evaluate_qp_objective(prob, &zeros),
                ex_ante_te: compute_ex_ante_te(prob, &zeros),
                weights: zeros,
                status: "solved".into(),
                iterations: 0,
                primal_residual: 0.0,
                dual_residual: 0.0,
                max_constraint_residual: 0.0,
                effective_risk_aversion: prob.risk_aversion,
                used_fallback: false,
            }));
        }
    }

    // Check upfront fallback conditions (#8 §3.3).
    let need_gross_epigraph = prob.gross_limit.is_some()
        && (prob.mode == ResearchQpMode::MarketNeutral
            || !prob.enforce_target_sum
            || eff_lb.iter().any(|&l| l < 0.0));
    let unsupported_by_admm = matches!(prob.covariance, ResearchQpCovariance::Dense(_))
        || prob.max_ex_ante_te.is_some()
        || prob.max_turnover_1way.is_some()
        || need_gross_epigraph
        || prob.min_pos_weight > 0.0
        || needs_signed_off_benchmark_epigraph(prob, &eff_lb);

    if unsupported_by_admm {
        if !cfg.fallback_to_clarabel {
            return Err(FeasibilityError::Declaration {
                reason: "ADMM solver received unsupported Dense/SOCP/hard-turnover/gross-limit/min-pos-weight constraint with fallback_to_clarabel=false"
                    .into(),
            });
        }
        let sol = solve_research_qp(prob)?;
        return Ok(Err(AdmmSolution::from_clarabel(
            prob,
            sol,
            prob.risk_aversion,
            0,
        )));
    }

    // Validate covariance slices.
    let (cov_diag, factors_k_by_n, k_lr): (Vec<f64>, &'a [f64], usize) = match prob.covariance {
        ResearchQpCovariance::None => (vec![0.0_f64; n], &[], 0),
        ResearchQpCovariance::Diagonal(vars) => {
            if vars.len() != n || vars.iter().any(|v| !v.is_finite()) {
                return Err(FeasibilityError::Declaration {
                    reason: "QP diagonal covariance must be finite and match n_assets".into(),
                });
            }
            (vars.to_vec(), &[], 0)
        }
        ResearchQpCovariance::LowRank {
            diag,
            factors_k_by_n,
            k,
        } => {
            let expected = k
                .checked_mul(n)
                .ok_or_else(|| FeasibilityError::Declaration {
                    reason: "QP low-rank covariance dimensions overflow".into(),
                })?;
            if diag.len() != n
                || factors_k_by_n.len() != expected
                || diag.iter().any(|v| !v.is_finite())
                || factors_k_by_n.iter().any(|v| !v.is_finite())
            {
                return Err(FeasibilityError::Declaration {
                    reason: "QP low-rank covariance must be finite and match dimensions".into(),
                });
            }
            (diag.to_vec(), factors_k_by_n, k)
        }
        ResearchQpCovariance::Dense(_) => {
            return Err(FeasibilityError::Declaration {
                reason: "Dense covariance should have routed to Clarabel fallback".into(),
            });
        }
    };

    // LongOnly gross_limit compatibility check when all eff_lb >= 0 and enforce_target_sum.
    if let Some(gl) = prob.gross_limit {
        if !gl.is_finite() || gl < 0.0 {
            return Err(FeasibilityError::Declaration {
                reason: format!("QP gross_limit must be finite and >= 0, got {gl}"),
            });
        }
        if prob.enforce_target_sum && prob.target_sum > gl + BOX_BOUND_TOL {
            return Err(FeasibilityError::InfeasibleSet {
                reason: format!(
                    "QP target_sum={} exceeds LongOnly gross_limit={gl}",
                    prob.target_sum
                ),
            });
        }
    }

    // Fast box + budget feasibility check.
    let sum_lb: f64 = eff_lb.iter().sum();
    let sum_ub: f64 = ub_safe.iter().sum();
    if prob.enforce_target_sum
        && (prob.target_sum < sum_lb - 1e-9 || prob.target_sum > sum_ub + 1e-9)
    {
        return Err(FeasibilityError::InfeasibleSet {
            reason: format!(
                "QP target_sum={} outside box sum interval [{sum_lb}, {sum_ub}]",
                prob.target_sum
            ),
        });
    }
    if !prob.enforce_target_sum
        && let Some((net_lo, net_hi)) = prob.net_bounds
        && (sum_ub < net_lo - 1e-9 || sum_lb > net_hi.max(net_lo) + 1e-9)
    {
        return Err(FeasibilityError::InfeasibleSet {
            reason: format!(
                "QP net_bounds=({net_lo}, {net_hi}) outside box sum interval [{sum_lb}, {sum_ub}]"
            ),
        });
    }

    let w_ref: Vec<f64> = if prob.active_risk
        && let Some(wb) = prob.benchmark_weights
    {
        wb.to_vec()
    } else {
        vec![0.0_f64; n]
    };
    let x_l: Vec<f64> = eff_lb.iter().zip(&w_ref).map(|(&l, &r)| l - r).collect();
    let x_u: Vec<f64> = ub_safe.iter().zip(&w_ref).map(|(&u, &r)| u - r).collect();
    let x_prev: Vec<f64> = prob
        .h_prev
        .iter()
        .zip(&w_ref)
        .map(|(&h, &r)| h - r)
        .collect();
    let c_vec: Vec<f64> = prob
        .alpha
        .iter()
        .zip(&x_prev)
        .map(|(&a, &xp)| a + prob.turnover_l2 * xp)
        .collect();
    let c_norm = l2_norm_slice(&c_vec);

    let bench = |i: usize| -> f64 {
        prob.benchmark_weights
            .and_then(|wb| wb.get(i).copied())
            .unwrap_or(0.0)
    };

    // Assemble row-normalized linear constraints L_A_hat <= A_hat x <= U_A_hat.
    let mut a_hat: Vec<f64> = Vec::new();
    let mut la_hat: Vec<f64> = Vec::new();
    let mut ua_hat: Vec<f64> = Vec::new();
    let mut max_row_norm = 1.0_f64;

    let mut push_row = |row: &[f64], l_w: f64, u_w: f64| -> Result<(), FeasibilityError> {
        if l_w > u_w + BOX_BOUND_TOL {
            return Err(FeasibilityError::InfeasibleSet {
                reason: format!("ADMM linear constraint lower bound {l_w} > upper bound {u_w}"),
            });
        }
        let shift: f64 = row.iter().zip(&w_ref).map(|(&a, &wr)| a * wr).sum();
        let l_x = l_w - shift;
        let u_x = u_w.max(l_w) - shift;
        let nrm = l2_norm_slice(row);
        if nrm <= 1e-12 {
            if l_x > 1e-9 || u_x < -1e-9 {
                return Err(FeasibilityError::InfeasibleSet {
                    reason: format!(
                        "ADMM infeasible zero-norm linear constraint: 0 not in [{l_x}, {u_x}]"
                    ),
                });
            }
            return Ok(());
        }
        max_row_norm = max_row_norm.max(nrm);
        let inv_nrm = 1.0 / nrm;
        for &ai in row {
            a_hat.push(ai * inv_nrm);
        }
        la_hat.push(l_x * inv_nrm);
        ua_hat.push(u_x * inv_nrm);
        Ok(())
    };

    // 1. Budget / directional net bounds (plus LongOnly gross_limit if !enforce_target_sum).
    if prob.enforce_target_sum {
        let ones = vec![1.0_f64; n];
        push_row(&ones, prob.target_sum, prob.target_sum)?;
    } else {
        let mut net_lo = f64::NEG_INFINITY;
        let mut net_hi = f64::INFINITY;
        if let Some((lo, hi)) = prob.net_bounds {
            net_lo = net_lo.max(lo);
            net_hi = net_hi.min(hi.max(lo));
        }
        if let Some(gl) = prob.gross_limit {
            net_lo = net_lo.max(sum_lb);
            net_hi = net_hi.min(gl);
        }
        if net_lo.is_finite() || net_hi.is_finite() {
            let ones = vec![1.0_f64; n];
            push_row(&ones, net_lo, net_hi)?;
        }
    }

    // 2. Group neutrality or intersected group concentration / active bands.
    let enforce_group_neutral = prob.group_neutral && !group_members.is_empty();
    if !group_members.is_empty() {
        let mut row = vec![0.0_f64; n];
        for members in &group_members {
            row.fill(0.0);
            let mut b_g = 0.0_f64;
            let mut lb_g = 0.0_f64;
            for &i in members {
                row[i] = 1.0;
                b_g += bench(i);
                lb_g += eff_lb[i];
            }
            if enforce_group_neutral {
                push_row(&row, b_g, b_g)?;
            } else if prob.max_group_weight.is_some() || prob.group_active_bound.is_some() {
                let mut l_w = f64::NEG_INFINITY;
                let mut u_w = f64::INFINITY;
                if let Some(cap) = prob.max_group_weight {
                    match prob.mode {
                        ResearchQpMode::LongOnly => {
                            l_w = l_w.max(lb_g);
                            u_w = u_w.min(cap.max(lb_g));
                        }
                        ResearchQpMode::MarketNeutral => {
                            l_w = l_w.max(b_g - cap);
                            u_w = u_w.min(b_g + cap);
                        }
                    }
                }
                if let Some(delta) = prob.group_active_bound {
                    l_w = l_w.max(b_g - delta);
                    u_w = u_w.min(b_g + delta);
                }
                push_row(&row, l_w, u_w)?;
            }
        }
    }

    // 3. Style neutrality or symmetric style bounds.
    let enforce_style_neutral = prob.style_neutral && prob.n_styles > 0;
    if prob.n_styles > 0
        && let Some(st) = prob.styles
        && (enforce_style_neutral || prob.style_bounds.is_some())
    {
        let mut row = vec![0.0_f64; n];
        for k in 0..prob.n_styles {
            let mut b_k = 0.0_f64;
            for i in 0..n {
                let raw = st[i * prob.n_styles + k];
                let x_ik = if raw.is_finite() { raw } else { 0.0 };
                row[i] = x_ik;
                b_k += x_ik * bench(i);
            }
            if enforce_style_neutral {
                push_row(&row, b_k, b_k)?;
            } else if let Some(bound_k) = prob.style_bounds.and_then(|sb| sb.get(k).copied()) {
                push_row(&row, b_k - bound_k, b_k + bound_k)?;
            }
        }
    }

    // 4. Positive long-only off-benchmark weight cap (`c_off == 0.0` handled via box tightening).
    if let (Some(c_off), Some(wb)) = (prob.max_off_benchmark_weight, prob.benchmark_weights)
        && c_off > 0.0
    {
        let mut row = vec![0.0_f64; n];
        let mut any_off = false;
        for (i, &wbi) in wb.iter().enumerate().take(n) {
            if wbi <= OFF_BENCHMARK_TOL {
                row[i] = 1.0;
                any_off = true;
            }
        }
        if any_off {
            push_row(&row, 0.0, c_off)?;
        }
    }

    let m_rows = la_hat.len();
    Ok(Ok(PreparedAdmmProblem {
        n,
        w_ref,
        eff_lb,
        ub_safe,
        x_l,
        x_u,
        x_prev,
        c_vec,
        c_norm,
        cov_diag,
        factors_k_by_n,
        k_lr,
        a_hat,
        la_hat,
        ua_hat,
        m_rows,
        max_row_norm,
        group_members,
    }))
}

/// Solve a single-section [`ResearchQpProblem`] via Over-Relaxed Woodbury-ADMM, with optional
/// warm-starting, optional causal $\lambda_{\text{TE}}$ geometric bisection, and configurable
/// Clarabel [`solve_research_qp`] fallback.
pub fn solve_admm_qp(
    prob: &ResearchQpProblem<'_>,
    cfg: &AdmmConfig,
    warm_start: Option<&mut AdmmWarmStart>,
) -> Result<AdmmSolution, FeasibilityError> {
    cfg.validate()?;
    let prep = match prepare_admm_problem(prob, cfg)? {
        Ok(p) => p,
        Err(early_sol) => return Ok(early_sol),
    };

    let mut local_ws = warm_start
        .as_deref()
        .cloned()
        .unwrap_or_else(AdmmWarmStart::default);

    let fallback_with_gamma =
        |gamma: f64, extra_iters: usize| -> Result<AdmmSolution, FeasibilityError> {
            let prob_gamma = ResearchQpProblem {
                risk_aversion: gamma,
                ..*prob
            };
            let sol = solve_research_qp(&prob_gamma)?;
            Ok(AdmmSolution::from_clarabel(
                &prob_gamma,
                sol,
                gamma,
                extra_iters,
            ))
        };

    let Some(target_te) = cfg.target_ex_ante_te else {
        let gamma = prob.risk_aversion;
        match run_woodbury_admm_core(prob, &prep, gamma, cfg, &mut local_ws) {
            Ok(out) if out.converged => {
                if let Some(ws_out) = warm_start {
                    *ws_out = local_ws;
                }
                let objective = evaluate_qp_objective(prob, &out.weights);
                let ex_ante_te = compute_ex_ante_te(prob, &out.weights);
                return Ok(AdmmSolution {
                    weights: out.weights,
                    status: "solved".into(),
                    iterations: out.iterations,
                    primal_residual: out.r_prim,
                    dual_residual: out.r_dual,
                    max_constraint_residual: out.max_con_res,
                    objective,
                    ex_ante_te,
                    effective_risk_aversion: gamma,
                    used_fallback: false,
                });
            }
            Ok(out) => {
                if cfg.fallback_to_clarabel {
                    return fallback_with_gamma(gamma, out.iterations);
                }
                return Err(FeasibilityError::InfeasibleSet {
                    reason: format!(
                        "ADMM did not converge within {} iterations (r_prim={:.3e}, r_dual={:.3e}, max_con_res={:.3e})",
                        cfg.max_iter, out.r_prim, out.r_dual, out.max_con_res
                    ),
                });
            }
            Err(err) => {
                if cfg.fallback_to_clarabel {
                    return fallback_with_gamma(gamma, 0);
                }
                return Err(err);
            }
        }
    };

    // Optional causal lambda_TE geometric bisection using ONLY day-t `prob.covariance` (#8 §3.3).
    const LAM_MIN: f64 = 1e-4;
    const LAM_MAX: f64 = 1e6;
    let mut lam = local_ws
        .last_risk_aversion
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(if prob.risk_aversion > 0.0 {
            prob.risk_aversion
        } else {
            10.0
        })
        .clamp(LAM_MIN, LAM_MAX);

    let mut lam_lo: Option<f64> = None;
    let mut lam_hi: Option<f64> = None;
    let mut total_iters = 0_usize;
    let mut best_sol: Option<AdmmSolution> = None;
    let mut best_te_gap = f64::INFINITY;
    let mut best_ws: Option<AdmmWarmStart> = None;

    for step in 0..=cfg.max_te_bisection_steps {
        let prob_lam = ResearchQpProblem {
            risk_aversion: lam,
            ..*prob
        };
        let step_sol = match run_woodbury_admm_core(&prob_lam, &prep, lam, cfg, &mut local_ws) {
            Ok(out) if out.converged => {
                total_iters = total_iters.saturating_add(out.iterations);
                let te = compute_ex_ante_te(&prob_lam, &out.weights);
                let obj = evaluate_qp_objective(&prob_lam, &out.weights);
                AdmmSolution {
                    weights: out.weights,
                    status: "solved".into(),
                    iterations: total_iters,
                    primal_residual: out.r_prim,
                    dual_residual: out.r_dual,
                    max_constraint_residual: out.max_con_res,
                    objective: obj,
                    ex_ante_te: te,
                    effective_risk_aversion: lam,
                    used_fallback: false,
                }
            }
            Ok(out) => {
                total_iters = total_iters.saturating_add(out.iterations);
                if cfg.fallback_to_clarabel {
                    let fb = fallback_with_gamma(lam, total_iters)?;
                    total_iters = fb.iterations;
                    fb
                } else {
                    return Err(FeasibilityError::InfeasibleSet {
                        reason: format!(
                            "ADMM TE-bisection step {step} did not converge at risk_aversion={lam}"
                        ),
                    });
                }
            }
            Err(err) => {
                if cfg.fallback_to_clarabel {
                    let fb = fallback_with_gamma(lam, total_iters)?;
                    total_iters = fb.iterations;
                    fb
                } else {
                    return Err(err);
                }
            }
        };

        let te_gap = (step_sol.ex_ante_te - target_te).abs();
        if te_gap < best_te_gap {
            best_te_gap = te_gap;
            best_sol = Some(step_sol.clone());
            let mut snap = local_ws.clone();
            snap.last_risk_aversion = Some(lam);
            best_ws = Some(snap);
        }
        if te_gap <= cfg.te_tol || step == cfg.max_te_bisection_steps {
            break;
        }

        // TE(lambda) is monotonically non-increasing in lambda:
        // TE > target => need larger lambda; TE < target => need smaller lambda.
        let next_lam = if step_sol.ex_ante_te > target_te {
            lam_lo = Some(lam);
            match lam_hi {
                Some(hi) => (lam * hi).sqrt(),
                None => {
                    let grow = (step_sol.ex_ante_te / target_te).powi(2).clamp(4.0, 16.0);
                    (lam * grow).min(LAM_MAX)
                }
            }
        } else {
            lam_hi = Some(lam);
            match lam_lo {
                Some(lo) => (lo * lam).sqrt(),
                None => {
                    let shrink = if step_sol.ex_ante_te > 1e-12 {
                        (target_te / step_sol.ex_ante_te).powi(2).clamp(4.0, 16.0)
                    } else {
                        16.0
                    };
                    (lam / shrink).max(LAM_MIN)
                }
            }
        };
        if (next_lam - lam).abs() <= 1e-12 * lam.max(1.0) {
            break;
        }
        lam = next_lam;
    }

    if let (Some(ws_out), Some(saved_ws)) = (warm_start, best_ws) {
        *ws_out = saved_ws;
    }
    let mut final_sol = best_sol.ok_or_else(|| FeasibilityError::InfeasibleSet {
        reason: "ADMM TE bisection produced no candidate solution".into(),
    })?;
    final_sol.iterations = total_iters;
    Ok(final_sol)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct AdmmTestFixture {
        alpha: Vec<f64>,
        h_prev: Vec<f64>,
        wb: Vec<f64>,
        diag: Vec<f64>,
        factors: Vec<f64>,
        groups: Vec<i64>,
        styles: Vec<f64>,
    }

    fn synthetic_index_enhancement_fixture(n: usize, k: usize, seed: u64) -> AdmmTestFixture {
        let mut state = seed;
        let mut next_u = || -> f64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5
        };

        let alpha: Vec<f64> = (0..n).map(|_| next_u() * 0.14).collect();
        let n_bench = (n * 3) / 4;
        let mut wb = vec![0.0_f64; n];
        let mut wb_sum = 0.0_f64;
        for wbi in wb.iter_mut().take(n_bench) {
            let v = 0.4 + next_u().abs();
            *wbi = v;
            wb_sum += v;
        }
        for wbi in wb.iter_mut().take(n_bench) {
            *wbi /= wb_sum;
        }
        let mut h_prev: Vec<f64> = wb
            .iter()
            .map(|&w| (w + next_u() * 0.008).max(0.0))
            .collect();
        let hp_sum: f64 = h_prev.iter().sum();
        for h in &mut h_prev {
            *h /= hp_sum;
        }
        let diag: Vec<f64> = (0..n).map(|i| 0.02 + 0.015 * ((i % 7) as f64)).collect();
        let factors: Vec<f64> = (0..(k * n)).map(|_| next_u() * 0.20).collect();
        let groups: Vec<i64> = (0..n).map(|i| (i % 5) as i64).collect();
        let styles: Vec<f64> = (0..(n * 3)).map(|_| next_u() * 2.0).collect();
        AdmmTestFixture {
            alpha,
            h_prev,
            wb,
            diag,
            factors,
            groups,
            styles,
        }
    }

    #[test]
    fn admm_matches_clarabel_objective_within_1e_6_across_constrained_regimes() {
        let n = 80_usize;
        let k = 8_usize;
        let AdmmTestFixture {
            alpha,
            h_prev,
            wb,
            diag,
            factors,
            groups,
            styles,
        } = synthetic_index_enhancement_fixture(n, k, 0xAD44_2026);
        let lb_lo = vec![0.0_f64; n];
        let ub_lo = vec![0.06_f64; n];
        let style_bounds = [0.12_f64, 0.15, 0.10];

        // Case 1: Active index enhancement with LowRank cov, L1 + L2 turnover,
        //         max_active_weight, group_active_bound, style_bounds, and max_off_benchmark_weight.
        let prob1 = ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb_lo,
            ub: &ub_lo,
            covariance: ResearchQpCovariance::LowRank {
                diag: &diag,
                factors_k_by_n: &factors,
                k,
            },
            risk_aversion: 10.0,
            regularization_l2: 0.02,
            turnover_l1: 0.004,
            turnover_l2: 0.01,
            target_sum: 1.0,
            group_ids: Some(&groups),
            group_active_bound: Some(0.025),
            styles: Some(&styles),
            n_styles: 3,
            style_bounds: Some(&style_bounds),
            benchmark_weights: Some(&wb),
            active_risk: true,
            max_active_weight: Some(0.03),
            max_off_benchmark_weight: Some(0.07),
            solver_tol: 1e-9,
            solver_max_iter: 300,
            ..ResearchQpProblem::default()
        };
        let cfg_strict = AdmmConfig {
            fallback_to_clarabel: false,
            ..AdmmConfig::default()
        };
        let sol_admm1 = solve_admm_qp(&prob1, &cfg_strict, None).unwrap();
        assert!(!sol_admm1.used_fallback);
        assert!(
            sol_admm1.max_constraint_residual < 1e-6,
            "ADMM case 1 constraint violation {:.3e} >= 1e-6",
            sol_admm1.max_constraint_residual
        );
        let sol_clar1 = solve_research_qp(&prob1).unwrap();
        let obj_clar1 = evaluate_qp_objective(&prob1, &sol_clar1.weights);
        let rel_gap1 = (sol_admm1.objective - obj_clar1).abs() / obj_clar1.abs().max(1.0);
        assert!(
            rel_gap1 < 1e-6,
            "ADMM vs Clarabel case 1 rel_gap={rel_gap1:.3e} >= 1e-6 (admm={}, clarabel={obj_clar1})",
            sol_admm1.objective
        );

        // Case 2: Exact group_neutral + style_neutral MarketNeutral with Diagonal cov + L1 turnover.
        let lb_mn = vec![-0.05_f64; n];
        let ub_mn = vec![0.05_f64; n];
        let zeros = vec![0.0_f64; n];
        let prob2 = ResearchQpProblem {
            mode: ResearchQpMode::MarketNeutral,
            alpha: &alpha,
            h_prev: &zeros,
            lb: &lb_mn,
            ub: &ub_mn,
            covariance: ResearchQpCovariance::Diagonal(&diag),
            risk_aversion: 6.0,
            regularization_l2: 0.01,
            turnover_l1: 0.003,
            target_sum: 0.0,
            group_ids: Some(&groups),
            group_neutral: true,
            styles: Some(&styles),
            n_styles: 3,
            style_neutral: true,
            solver_tol: 1e-9,
            solver_max_iter: 300,
            ..ResearchQpProblem::default()
        };
        let sol_admm2 = solve_admm_qp(&prob2, &cfg_strict, None).unwrap();
        assert!(!sol_admm2.used_fallback);
        assert!(sol_admm2.max_constraint_residual < 1e-6);
        let sol_clar2 = solve_research_qp(&prob2).unwrap();
        let obj_clar2 = evaluate_qp_objective(&prob2, &sol_clar2.weights);
        let rel_gap2 = (sol_admm2.objective - obj_clar2).abs() / obj_clar2.abs().max(1.0);
        assert!(
            rel_gap2 < 1e-6,
            "ADMM vs Clarabel case 2 rel_gap={rel_gap2:.3e} >= 1e-6"
        );

        // Case 3a: Covariance::None (`gamma = 0`) + L2 regularization + L1 turnover + group cap (native ADMM).
        let prob3a = ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb_lo,
            ub: &ub_lo,
            covariance: ResearchQpCovariance::None,
            risk_aversion: 0.0,
            regularization_l2: 2.0,
            turnover_l1: 0.005,
            target_sum: 1.0,
            group_ids: Some(&groups),
            max_group_weight: Some(0.26),
            solver_tol: 1e-9,
            solver_max_iter: 300,
            ..ResearchQpProblem::default()
        };
        let sol_admm3a = solve_admm_qp(&prob3a, &cfg_strict, None).unwrap();
        assert!(!sol_admm3a.used_fallback);
        assert!(sol_admm3a.max_constraint_residual < 1e-6);
        let sol_clar3a = solve_research_qp(&prob3a).unwrap();
        let obj_clar3a = evaluate_qp_objective(&prob3a, &sol_clar3a.weights);
        let rel_gap3a = (sol_admm3a.objective - obj_clar3a).abs() / obj_clar3a.abs().max(1.0);
        assert!(
            rel_gap3a < 1e-6,
            "ADMM vs Clarabel Covariance::None QP rel_gap={rel_gap3a:.3e} >= 1e-6"
        );

        // Case 3b: Pure zero-curvature LP (`d_Q == 0`: Covariance::None, reg_l2 = 0, turnover_l2 = 0):
        // (i) well-separated 10-asset LP converges natively without perturbing d_Q (`d_0 = rho_1 + rho_3 > 0`);
        // (ii) degenerate 80-asset L1-kinked LP achieves < 1e-6 parity under default config (native or fallback).
        let alpha_lp10 = [1.0, 0.8, 0.6, 0.4, 0.2, -0.1, -0.3, -0.5, -0.7, -0.9];
        let prob_lp10 = ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha_lp10,
            h_prev: &[0.1; 10],
            lb: &[0.0; 10],
            ub: &[0.25; 10],
            covariance: ResearchQpCovariance::None,
            risk_aversion: 0.0,
            regularization_l2: 0.0,
            turnover_l1: 0.02,
            target_sum: 1.0,
            solver_tol: 1e-9,
            solver_max_iter: 300,
            ..ResearchQpProblem::default()
        };
        let sol_lp10 = solve_admm_qp(&prob_lp10, &cfg_strict, None).unwrap();
        assert!(!sol_lp10.used_fallback);
        assert!(sol_lp10.max_constraint_residual < 1e-6);
        let clar_lp10 = solve_research_qp(&prob_lp10).unwrap();
        let obj_clar_lp10 = evaluate_qp_objective(&prob_lp10, &clar_lp10.weights);
        assert!((sol_lp10.objective - obj_clar_lp10).abs() / obj_clar_lp10.abs().max(1.0) < 1e-6);

        let prob3b = ResearchQpProblem {
            regularization_l2: 0.0,
            ..prob3a
        };
        let sol_admm3b = solve_admm_qp(&prob3b, &AdmmConfig::default(), None).unwrap();
        assert!(sol_admm3b.max_constraint_residual < 1e-6);
        let sol_clar3b = solve_research_qp(&prob3b).unwrap();
        let obj_clar3b = evaluate_qp_objective(&prob3b, &sol_clar3b.weights);
        let rel_gap3b = (sol_admm3b.objective - obj_clar3b).abs() / obj_clar3b.abs().max(1.0);
        assert!(
            rel_gap3b < 1e-6,
            "ADMM vs Clarabel d_Q=0 LP+L1 rel_gap={rel_gap3b:.3e} >= 1e-6"
        );
    }

    #[test]
    fn admm_warm_start_reduces_iterations_on_consecutive_rebalances() {
        let n = 60_usize;
        let k = 6_usize;
        let AdmmTestFixture {
            alpha: alpha1,
            h_prev,
            wb,
            diag,
            factors,
            groups,
            styles,
        } = synthetic_index_enhancement_fixture(n, k, 0x9988_1122);
        let lb = vec![0.0_f64; n];
        let ub = vec![0.07_f64; n];
        let style_bounds = [0.10_f64, 0.10, 0.10];

        let prob_day1 = ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha1,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::LowRank {
                diag: &diag,
                factors_k_by_n: &factors,
                k,
            },
            risk_aversion: 12.0,
            turnover_l1: 0.003,
            group_ids: Some(&groups),
            group_active_bound: Some(0.02),
            styles: Some(&styles),
            n_styles: 3,
            style_bounds: Some(&style_bounds),
            benchmark_weights: Some(&wb),
            active_risk: true,
            ..ResearchQpProblem::default()
        };
        let cfg = AdmmConfig {
            adapt_interval: 10,
            fallback_to_clarabel: false,
            ..AdmmConfig::default()
        };

        let mut ws = AdmmWarmStart::default();
        let sol_day1 = solve_admm_qp(&prob_day1, &cfg, Some(&mut ws)).unwrap();
        assert!(!sol_day1.used_fallback);

        // Day 2: mildly drifted alpha (95% persistence) and updated h_prev = sol_day1.weights.
        let alpha2: Vec<f64> = alpha1
            .iter()
            .enumerate()
            .map(|(i, &a)| 0.97 * a + 0.001 * (((i % 5) as f64) - 2.0))
            .collect();
        let prob_day2 = ResearchQpProblem {
            alpha: &alpha2,
            h_prev: &sol_day1.weights,
            ..prob_day1
        };

        let sol_cold = solve_admm_qp(&prob_day2, &cfg, None).unwrap();
        let sol_warm = solve_admm_qp(&prob_day2, &cfg, Some(&mut ws)).unwrap();
        assert!(
            sol_warm.iterations < sol_cold.iterations,
            "expected warm-start ({}) < cold-start ({}) iterations",
            sol_warm.iterations,
            sol_cold.iterations
        );
        let rel_gap =
            (sol_warm.objective - sol_cold.objective).abs() / sol_cold.objective.abs().max(1.0);
        assert!(rel_gap < 1e-6);
    }

    #[test]
    fn admm_causal_te_bisection_agrees_with_clarabel_socp_and_fallback_works() {
        let n = 50_usize;
        let k = 5_usize;
        let AdmmTestFixture {
            alpha,
            h_prev,
            wb,
            diag,
            factors,
            groups,
            ..
        } = synthetic_index_enhancement_fixture(n, k, 0x7E00_B15EC);
        let lb = vec![0.0_f64; n];
        let ub = vec![0.08_f64; n];
        let target_te = 0.030_f64;

        let base_prob = ResearchQpProblem {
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
            risk_aversion: 1.0,
            turnover_l1: 0.002,
            group_ids: Some(&groups),
            group_active_bound: Some(0.03),
            benchmark_weights: Some(&wb),
            active_risk: true,
            ..ResearchQpProblem::default()
        };

        // 1. Causal lambda_TE geometric bisection hits target_ex_ante_te within te_tol
        //    and agrees closely with Clarabel SOCP at `max_ex_ante_te = Some(sol_te.ex_ante_te)`.
        let cfg_te = AdmmConfig {
            target_ex_ante_te: Some(target_te),
            fallback_to_clarabel: false,
            ..AdmmConfig::default()
        };
        let mut ws = AdmmWarmStart::default();
        let sol_te = solve_admm_qp(&base_prob, &cfg_te, Some(&mut ws)).unwrap();
        assert!(!sol_te.used_fallback);
        assert!(
            (sol_te.ex_ante_te - target_te).abs() <= 1e-3,
            "bisected TE {} outside target {} +/- 1e-3",
            sol_te.ex_ante_te,
            target_te
        );
        assert!(ws.last_risk_aversion.is_some());

        // Cold-start z-score alpha scale (`|alpha_i| ~ 1.0`, `risk_aversion = 1.0`, lambda* ~ 250-500)
        // under `AdmmConfig::default()` (`max_te_bisection_steps = 10`) converges natively within te_tol.
        let alpha_z: Vec<f64> = alpha.iter().map(|&a| a * 15.0).collect();
        let prob_z = ResearchQpProblem {
            alpha: &alpha_z,
            risk_aversion: 1.0,
            ..base_prob
        };
        let sol_z = solve_admm_qp(
            &prob_z,
            &AdmmConfig {
                target_ex_ante_te: Some(0.030),
                fallback_to_clarabel: false,
                ..AdmmConfig::default()
            },
            None,
        )
        .unwrap();
        assert!(!sol_z.used_fallback);
        assert!(
            (sol_z.ex_ante_te - 0.030).abs() <= 1e-3,
            "z-score alpha cold-start bisected TE {} outside 0.030 +/- 1e-3 (lambda={})",
            sol_z.ex_ante_te,
            sol_z.effective_risk_aversion
        );

        // Compare utility (-alpha^T w + turnover_l1 ||w - h_prev||_1) at matched realized TE against Clarabel SOCP!
        let prob_socp = ResearchQpProblem {
            risk_aversion: 0.0,
            max_ex_ante_te: Some(sol_te.ex_ante_te),
            ..base_prob
        };
        let sol_socp = solve_research_qp(&prob_socp).unwrap();
        let util_admm = evaluate_qp_objective(&prob_socp, &sol_te.weights);
        let util_socp = evaluate_qp_objective(&prob_socp, &sol_socp.weights);
        let rel_util_gap = (util_admm - util_socp).abs() / util_socp.abs().max(1.0);
        assert!(
            rel_util_gap < 1e-5,
            "Lagrangian TE-bisected ADMM vs Clarabel SOCP utility gap={rel_util_gap:.3e}"
        );

        // 2. Automatic Clarabel fallback on `max_ex_ante_te` and `max_iter = 1` non-convergence.
        let sol_fb_socp = solve_admm_qp(&prob_socp, &AdmmConfig::default(), None).unwrap();
        assert!(sol_fb_socp.used_fallback);
        assert!(sol_fb_socp.ex_ante_te <= sol_te.ex_ante_te + 1e-7);

        let sol_fb_iter1 = solve_admm_qp(
            &base_prob,
            &AdmmConfig {
                max_iter: 1,
                fallback_to_clarabel: true,
                ..AdmmConfig::default()
            },
            None,
        )
        .unwrap();
        assert!(sol_fb_iter1.used_fallback);
        assert!(sol_fb_iter1.max_constraint_residual <= 1e-7);
    }

    #[test]
    fn admm_objective_scale_equivariance_from_daily_to_bps_units() {
        let n = 40_usize;
        let k = 5_usize;
        let AdmmTestFixture {
            alpha,
            h_prev,
            wb,
            diag,
            factors,
            groups,
            styles,
        } = synthetic_index_enhancement_fixture(n, k, 0x5CA1_E001);
        let lb = vec![0.0_f64; n];
        let ub = vec![0.08_f64; n];
        let style_bounds = [0.10_f64, 0.10, 0.10];

        let cfg_strict = AdmmConfig {
            fallback_to_clarabel: false,
            ..AdmmConfig::default()
        };
        let prob_unit = ResearchQpProblem {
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
            risk_aversion: 8.0,
            regularization_l2: 0.02,
            turnover_l1: 0.003,
            turnover_l2: 0.01,
            group_ids: Some(&groups),
            group_active_bound: Some(0.02),
            styles: Some(&styles),
            n_styles: 3,
            style_bounds: Some(&style_bounds),
            benchmark_weights: Some(&wb),
            active_risk: true,
            ..ResearchQpProblem::default()
        };
        let sol_unit = solve_admm_qp(&prob_unit, &cfg_strict, None).unwrap();

        // Multiply entire objective J(w) by s in {1e-4 (daily units), 1e4 (bps units)}:
        // argmin w* is invariant, and J_s(w*) == s * J_1(w*).
        for scale in [1e-4_f64, 1e4_f64] {
            let alpha_s: Vec<f64> = alpha.iter().map(|&a| a * scale).collect();
            let prob_s = ResearchQpProblem {
                alpha: &alpha_s,
                risk_aversion: prob_unit.risk_aversion * scale,
                regularization_l2: prob_unit.regularization_l2 * scale,
                turnover_l1: prob_unit.turnover_l1 * scale,
                turnover_l2: prob_unit.turnover_l2 * scale,
                ..prob_unit.clone()
            };
            let sol_s = solve_admm_qp(&prob_s, &cfg_strict, None).unwrap();
            assert!(!sol_s.used_fallback);
            assert!(sol_s.max_constraint_residual < 1e-6);
            let max_w_diff = sol_s
                .weights
                .iter()
                .zip(&sol_unit.weights)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_w_diff < 1e-6,
                "ADMM scale={scale:e} weight invariance drift {max_w_diff:.3e} >= 1e-6"
            );
            let sol_clar_s = solve_research_qp(&prob_s).unwrap();
            let obj_clar_s = evaluate_qp_objective(&prob_s, &sol_clar_s.weights);
            let rel_gap = (sol_s.objective - obj_clar_s).abs() / obj_clar_s.abs().max(1.0);
            assert!(
                rel_gap < 1e-6,
                "ADMM scale={scale:e} vs Clarabel rel_gap={rel_gap:.3e} >= 1e-6"
            );
        }
    }
}
