//! Shared convex conic QP layer (`clarabel`) and Research QP solver (ADR-013 / ADR-026).
//!
//! Sole workspace integration point for `clarabel` interior-point settings and solves.
//! Linear QPs use strictly `ZeroConeT` (equalities) and `NonnegativeConeT` (inequalities);
//! `SecondOrderConeT` is emitted strictly when `ResearchQpProblem::max_ex_ante_te` is `Some`
//! (delegated to `crate::qp_socp`, keeping the linear-cone path `0`-ULP unchanged).
//!
//! Research QP objective convention (exact 1/2 scaling, matching KKT when `covariance=None`):
//! ```text
//! min  (risk_aversion / 2) * (w - w_b)^T Sigma (w - w_b)
//!    + (regularization_l2 / 2) * ||w - w_b||_2^2
//!    + (turnover_l2 / 2) * ||w - w_prev||_2^2
//!    - alpha^T w
//!    + turnover_l1 * ||w - w_prev||_1
//! ```

use std::collections::BTreeMap;

use clarabel::algebra::CscMatrix;
use clarabel::solver::{
    DefaultSettings, DefaultSettingsBuilder, DefaultSolver, IPSolver, NonnegativeConeT,
    SolverStatus, SupportedConeT, ZeroConeT,
};
use serde::{Deserialize, Serialize};

use crate::error::FeasibilityError;
use crate::kkt::{DustEnforcementContext, enforce_min_pos_weight_active_set};
use crate::numerics::{BOX_BOUND_TOL, project_box_simplex};

/// Validated Clarabel interior-point linearly constrained convex QP solver settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClarabelSolverDeclaration {
    pub tolerance: f64,
    pub max_iterations: usize,
}

impl ClarabelSolverDeclaration {
    /// Reject non-finite `tolerance`, `tolerance <= 0.0`, `tolerance > 1e-4`,
    /// `max_iterations == 0`, or `max_iterations > 1_000_000`.
    pub fn validate(&self) -> Result<(), FeasibilityError> {
        if !self.tolerance.is_finite()
            || self.tolerance <= 0.0
            || self.tolerance > 1e-4
            || self.max_iterations == 0
            || self.max_iterations > 1_000_000
        {
            return Err(FeasibilityError::Declaration {
                reason: "Clarabel tolerance/iteration declaration is outside the closed range"
                    .into(),
            });
        }
        Ok(())
    }
}

/// Optional pre-solve symbolic KKT/factorization fill-bound assertion (used by `controls`
/// after `amd::order` preflight to verify Clarabel's QDLDL pattern before interior-point iterations).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SparseFactorCheck {
    pub(crate) expected_kkt_entries: usize,
    pub(crate) max_factor_entries: usize,
}

/// Unified settings builder parameters for single-threaded deterministic QDLDL Clarabel solves.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LinearQpSettings {
    pub(crate) max_iterations: u32,
    pub(crate) tol_feas: f64,
    pub(crate) tol_gap_abs: f64,
    pub(crate) tol_gap_rel: f64,
    pub(crate) presolve_enable: Option<bool>,
    pub(crate) input_sparse_dropzeros: Option<bool>,
    pub(crate) static_regularization_constant: Option<f64>,
}

impl LinearQpSettings {
    /// Standard deterministic single-threaded QDLDL profile (`solve_research_qp` and `legacy::neutral_qp`).
    pub(crate) fn standard(tolerance: f64, max_iterations: usize) -> Self {
        Self {
            max_iterations: max_iterations as u32,
            tol_feas: tolerance,
            tol_gap_abs: tolerance,
            tol_gap_rel: tolerance,
            presolve_enable: None,
            input_sparse_dropzeros: None,
            static_regularization_constant: None,
        }
    }

    /// Build a validated `DefaultSettings<f64>` (`verbose = false`, `max_threads = 1`, `qdldl`).
    pub(crate) fn build(self) -> Result<DefaultSettings<f64>, FeasibilityError> {
        let mut builder = DefaultSettingsBuilder::<f64>::default();
        builder
            .max_iter(self.max_iterations)
            .verbose(false)
            .tol_feas(self.tol_feas)
            .tol_gap_abs(self.tol_gap_abs)
            .tol_gap_rel(self.tol_gap_rel)
            .max_threads(1)
            .direct_solve_method("qdldl".to_string());
        if let Some(presolve) = self.presolve_enable {
            builder.presolve_enable(presolve);
        }
        if let Some(dropzeros) = self.input_sparse_dropzeros {
            builder.input_sparse_dropzeros(dropzeros);
        }
        if let Some(reg) = self.static_regularization_constant {
            builder.static_regularization_constant(reg);
        }
        builder
            .build()
            .map_err(|error| FeasibilityError::Declaration {
                reason: format!("Clarabel settings rejected: {error}"),
            })
    }
}

/// Assemble a column-sorted Clarabel CSC matrix from column-wise `(row, val)` entries,
/// dropping exact `0.0` entries.
pub(crate) fn build_csc(
    nrows: usize,
    ncols: usize,
    cols: Vec<Vec<(usize, f64)>>,
) -> CscMatrix<f64> {
    let mut colptr = Vec::with_capacity(ncols + 1);
    let total_nnz: usize = cols.iter().map(Vec::len).sum();
    let mut rowval = Vec::with_capacity(total_nnz);
    let mut nzval = Vec::with_capacity(total_nnz);
    colptr.push(0);
    for mut entries in cols {
        if !entries.windows(2).all(|w| w[0].0 < w[1].0) {
            entries.sort_by_key(|(r, _)| *r);
        }
        for (r, v) in entries {
            if v != 0.0 {
                rowval.push(r);
                nzval.push(v);
            }
        }
        colptr.push(rowval.len());
    }
    CscMatrix::new(nrows, ncols, colptr, rowval, nzval)
}

/// Construct linear cone list strictly from `ZeroConeT` (equalities) and `NonnegativeConeT`
/// (inequalities). Never emits `SecondOrderConeT`.
pub(crate) fn build_linear_cones(eq_rows: usize, ineq_rows: usize) -> Vec<SupportedConeT<f64>> {
    let mut cones = Vec::with_capacity(usize::from(eq_rows > 0) + usize::from(ineq_rows > 0));
    if eq_rows > 0 {
        cones.push(ZeroConeT(eq_rows));
    }
    if ineq_rows > 0 {
        cones.push(NonnegativeConeT(ineq_rows));
    }
    cones
}

/// Raw Clarabel interior-point outcome returned by `solve_linear_qp`.
pub(crate) struct LinearQpSolveOutput {
    pub(crate) x: Vec<f64>,
    pub(crate) status: SolverStatus,
    pub(crate) iterations: usize,
    pub(crate) r_prim: f64,
    pub(crate) r_dual: f64,
}

/// Construct `DefaultSolver`, enforce optional `SparseFactorCheck` against `solver.info.linsolver`,
/// run `solver.solve()`, and return the raw primal solution and diagnostics.
pub(crate) fn solve_linear_qp(
    p: &CscMatrix<f64>,
    q: &[f64],
    a: &CscMatrix<f64>,
    b: &[f64],
    cones: &[SupportedConeT<f64>],
    settings: DefaultSettings<f64>,
    factor_check: Option<SparseFactorCheck>,
) -> Result<LinearQpSolveOutput, FeasibilityError> {
    let mut solver = DefaultSolver::new(p, q, a, b, cones, settings).map_err(|error| {
        FeasibilityError::InfeasibleSet {
            reason: format!("Clarabel construction failed: {error}"),
        }
    })?;
    if let Some(check) = factor_check
        && (solver.info.linsolver.nnzA != check.expected_kkt_entries
            || solver.info.linsolver.nnzL > check.max_factor_entries)
    {
        return Err(FeasibilityError::Declaration {
            reason: "projected Opt factorization disagrees with compact preflight".into(),
        });
    }
    solver.solve();
    Ok(LinearQpSolveOutput {
        x: solver.solution.x,
        status: solver.solution.status,
        iterations: solver.solution.iterations as usize,
        r_prim: solver.solution.r_prim,
        r_dual: solver.solution.r_dual,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResearchQpMode {
    LongOnly,
    MarketNeutral,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResearchQpCovariance<'a> {
    None,
    /// Per-asset variances (length `n`).
    Diagonal(&'a [f64]),
    /// Row-major symmetric PSD covariance matrix (length `n * n`).
    Dense(&'a [f64]),
    /// Exact low-rank-plus-diagonal covariance `Sigma = diag(diag) + B^T B`,
    /// where `diag` has length `n` and `factors_k_by_n` stores row-major `(k, n)` matrix `B`.
    LowRank {
        diag: &'a [f64],
        factors_k_by_n: &'a [f64],
        k: usize,
    },
}

/// Complete single-section QP specification.
#[derive(Debug, Clone)]
pub struct ResearchQpProblem<'a> {
    pub mode: ResearchQpMode,
    pub alpha: &'a [f64],
    pub h_prev: &'a [f64],
    pub lb: &'a [f64],
    pub ub: &'a [f64],
    pub covariance: ResearchQpCovariance<'a>,
    pub risk_aversion: f64,
    pub regularization_l2: f64,
    pub turnover_l1: f64,
    pub turnover_l2: f64,
    pub max_turnover_1way: Option<f64>,
    /// Minimum non-zero position weight for long-only dust elimination (`0.0` disables).
    pub min_pos_weight: f64,
    pub target_sum: f64,
    pub gross_limit: Option<f64>,
    pub group_ids: Option<&'a [i64]>,
    pub group_neutral: bool,
    pub max_group_weight: Option<f64>,
    /// Row-major `(n_assets, n_styles)` style exposure matrix.
    pub styles: Option<&'a [f64]>,
    pub n_styles: usize,
    pub style_neutral: bool,
    /// Per-style symmetric bound `|x_k^T (w - w_b)| <= style_bounds[k]` (length `n_styles`).
    pub style_bounds: Option<&'a [f64]>,
    /// Optional benchmark weights `w_b` for active-exposure neutrality and active risk (length `n`).
    pub benchmark_weights: Option<&'a [f64]>,
    /// Whether quadratic risk & L2 regularization penalize active weights `(w - w_b)`
    /// when `benchmark_weights` is `Some(w_b)` (AF-128).
    pub active_risk: bool,
    /// Optional per-asset active weight deviation cap `|w_i - w_{b,i}| <= delta` (AF-128).
    pub max_active_weight: Option<f64>,
    /// Optional symmetric active group weight deviation cap `|sum_{i in g} (w_i - w_{b,i})| <= delta`
    /// enforced in both `LongOnly` and `MarketNeutral` when `!group_neutral`.
    pub group_active_bound: Option<f64>,
    /// Optional cap on total weight allocated to off-benchmark assets (`w_{b,i} <= 1e-12`).
    pub max_off_benchmark_weight: Option<f64>,
    /// Optional hard ex-ante tracking-error (or volatility) ceiling `||(Sigma)^{1/2}(w - w_ref)||_2 <= te_max`
    /// enforced via Clarabel `SecondOrderConeT` (strictly gated on `is_some()`).
    pub max_ex_ante_te: Option<f64>,
    /// Whether to enforce the equality `sum(w) == target_sum` (default `true`).
    /// When `false` (directional `Signed` mode, AF-129), `net_bounds` optionally bounds
    /// `lo <= sum(w) <= hi` instead.
    pub enforce_target_sum: bool,
    /// Optional net exposure inequality bounds `(lo, hi)` when `enforce_target_sum == false` (AF-129).
    pub net_bounds: Option<(f64, f64)>,
    pub solver_tol: f64,
    pub solver_max_iter: usize,
}

impl Default for ResearchQpProblem<'_> {
    fn default() -> Self {
        Self {
            mode: ResearchQpMode::LongOnly,
            alpha: &[],
            h_prev: &[],
            lb: &[],
            ub: &[],
            covariance: ResearchQpCovariance::None,
            risk_aversion: 0.0,
            regularization_l2: 0.0,
            turnover_l1: 0.0,
            turnover_l2: 0.0,
            max_turnover_1way: None,
            min_pos_weight: 0.0,
            target_sum: 1.0,
            gross_limit: None,
            group_ids: None,
            group_neutral: false,
            max_group_weight: None,
            styles: None,
            n_styles: 0,
            style_neutral: false,
            style_bounds: None,
            benchmark_weights: None,
            active_risk: false,
            max_active_weight: None,
            group_active_bound: None,
            max_off_benchmark_weight: None,
            max_ex_ante_te: None,
            enforce_target_sum: true,
            net_bounds: None,
            solver_tol: 1e-8,
            solver_max_iter: 200,
        }
    }
}

/// Solution and residual diagnostics for a single Clarabel QP section.
#[derive(Debug, Clone, PartialEq)]
pub struct ResearchQpSolution {
    pub weights: Vec<f64>,
    pub status: String,
    pub iterations: usize,
    pub max_constraint_residual: f64,
}

pub(crate) fn compute_qp_max_residual(
    prob: &ResearchQpProblem<'_>,
    eff_lb: &[f64],
    eff_ub_safe: &[f64],
    group_members: &[Vec<usize>],
    weights: &[f64],
) -> f64 {
    let n = prob.alpha.len();
    let bench = |i: usize| -> f64 {
        prob.benchmark_weights
            .and_then(|b| b.get(i).copied())
            .unwrap_or(0.0)
    };
    let enforce_group_neutral = prob.group_neutral && !group_members.is_empty();
    let enforce_style_neutral = prob.style_neutral && prob.n_styles > 0;
    let need_v = prob.gross_limit.is_some()
        && (prob.mode == ResearchQpMode::MarketNeutral || !prob.enforce_target_sum);

    let sum_w: f64 = weights.iter().sum();
    let mut max_res = if prob.enforce_target_sum {
        (sum_w - prob.target_sum).abs()
    } else if let Some((lo, hi)) = prob.net_bounds {
        (lo - sum_w).max(0.0).max((sum_w - hi.max(lo)).max(0.0))
    } else {
        0.0
    };
    for ((&wi, &lbi), &ubi) in weights.iter().zip(eff_lb).zip(eff_ub_safe).take(n) {
        max_res = max_res.max((lbi - wi).max(0.0));
        max_res = max_res.max((wi - ubi).max(0.0));
    }
    if enforce_group_neutral {
        for members in group_members {
            let diff: f64 = members
                .iter()
                .map(|&i| weights.get(i).copied().unwrap_or(0.0) - bench(i))
                .sum();
            max_res = max_res.max(diff.abs());
        }
    } else if let Some(cap) = prob.max_group_weight {
        for members in group_members {
            let gsum: f64 = members
                .iter()
                .map(|&i| weights.get(i).copied().unwrap_or(0.0))
                .sum();
            let lb_sum: f64 = members
                .iter()
                .map(|&i| eff_lb.get(i).copied().unwrap_or(0.0))
                .sum();
            match prob.mode {
                ResearchQpMode::LongOnly => {
                    max_res = max_res.max((gsum - cap.max(lb_sum)).max(0.0));
                }
                ResearchQpMode::MarketNeutral => {
                    let bsum: f64 = members.iter().map(|&i| bench(i)).sum();
                    max_res = max_res.max(((gsum - bsum).abs() - cap).max(0.0));
                }
            }
        }
    }
    if prob.n_styles > 0
        && let Some(st) = prob.styles
    {
        for k in 0..prob.n_styles {
            let exp: f64 = (0..n)
                .map(|i| {
                    st.get(i * prob.n_styles + k).copied().unwrap_or(0.0)
                        * (weights.get(i).copied().unwrap_or(0.0) - bench(i))
                })
                .sum();
            if enforce_style_neutral {
                max_res = max_res.max(exp.abs());
            } else if let Some(bound_k) = prob.style_bounds.and_then(|b| b.get(k).copied()) {
                max_res = max_res.max((exp.abs() - bound_k).max(0.0));
            }
        }
    }
    if let Some(max_to) = prob.max_turnover_1way {
        let to = 0.5
            * weights
                .iter()
                .zip(prob.h_prev)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>();
        max_res = max_res.max((to - max_to).max(0.0));
    }
    if need_v && let Some(gl) = prob.gross_limit {
        let gross: f64 = weights.iter().map(|w| w.abs()).sum();
        max_res = max_res.max((gross - gl).max(0.0));
    }
    max_res.max(crate::qp_socp::extended_qp_max_residual(
        prob,
        eff_lb,
        group_members,
        weights,
    ))
}

fn solve_research_qp_once(
    prob: &ResearchQpProblem<'_>,
    cur_lb: &[f64],
    cur_ub: &[f64],
    group_members: &[Vec<usize>],
) -> Result<(Vec<f64>, SolverStatus, usize), FeasibilityError> {
    let n = prob.alpha.len();
    let mut ub_safe = Vec::with_capacity(n);
    for (i, (&lb_i, &ub_i)) in cur_lb.iter().zip(cur_ub).enumerate().take(n) {
        if !lb_i.is_finite() || !ub_i.is_finite() {
            return Err(FeasibilityError::Declaration {
                reason: format!("QP non-finite box bounds at index {i}: lb={lb_i}, ub={ub_i}"),
            });
        }
        if lb_i > ub_i + BOX_BOUND_TOL {
            return Err(FeasibilityError::Declaration {
                reason: format!("QP infeasible box bounds at index {i}: lb={lb_i} > ub={ub_i}"),
            });
        }
        ub_safe.push(ub_i.max(lb_i));
    }

    // Validate low-rank covariance and decide whether to use auxiliary variables `y = B (w - w_b)`
    // (purely diagonal P, O(N * K^2) QDLDL complexity when k < n / 2).
    let low_rank_aux: Option<(&[f64], &[f64], usize)> = match prob.covariance {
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
            if diag.len() != n || factors_k_by_n.len() != expected {
                return Err(FeasibilityError::Declaration {
                    reason:
                        "QP low-rank covariance dimensions must match n_assets and k * n_assets"
                            .into(),
                });
            }
            if diag.iter().any(|v| !v.is_finite()) || factors_k_by_n.iter().any(|v| !v.is_finite())
            {
                return Err(FeasibilityError::Declaration {
                    reason: "QP low-rank covariance contains non-finite entries".into(),
                });
            }
            if k > 0
                && ((prob.risk_aversion > 0.0 && k.saturating_mul(2) < n)
                    || prob.max_ex_ante_te.is_some())
            {
                Some((diag, factors_k_by_n, k))
            } else {
                None
            }
        }
        _ => None,
    };

    // Variable layout:
    //   [0..n)             : w
    //   [u_off..u_off+n)   : u >= |w - h_prev|  (if turnover_l1 > 0 or max_turnover_1way.is_some())
    //   [v_off..v_off+n)   : v >= |w|           (if gross_limit.is_some() and (MarketNeutral or !enforce_target_sum))
    //   [y_off..y_off+k)   : y = B (w - w_b)    (if low_rank_aux is Some)
    let need_u = prob.turnover_l1 > 0.0 || prob.max_turnover_1way.is_some();
    let need_v_gross = prob.gross_limit.is_some()
        && (prob.mode == ResearchQpMode::MarketNeutral || !prob.enforce_target_sum);
    let need_v_off = crate::qp_socp::needs_signed_off_benchmark_epigraph(prob, cur_lb);
    let need_v = need_v_gross || need_v_off;
    let u_off = n;
    let v_off = if need_u { 2 * n } else { n };
    let y_off = v_off + if need_v { n } else { 0 };
    let k_aux = low_rank_aux.map_or(0, |(_, _, k)| k);
    let n_vars = y_off + k_aux;

    // Build upper-triangular P in CSC (Clarabel minimizes 0.5 * z^T P z + q^T z).
    let diag_extra = prob.regularization_l2 + prob.turnover_l2;
    let mut p_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_vars];
    match prob.covariance {
        ResearchQpCovariance::None => {
            if diag_extra > 0.0 {
                for (i, col) in p_cols.iter_mut().enumerate().take(n) {
                    col.push((i, diag_extra));
                }
            }
        }
        ResearchQpCovariance::Diagonal(vars) => {
            if vars.len() != n {
                return Err(FeasibilityError::Declaration {
                    reason: "QP diagonal covariance length must match n_assets".into(),
                });
            }
            for (i, (col, &var)) in p_cols.iter_mut().zip(vars).enumerate().take(n) {
                let d = prob.risk_aversion * var.max(0.0) + diag_extra;
                if d > 0.0 {
                    col.push((i, d));
                }
            }
        }
        ResearchQpCovariance::Dense(sigma) => {
            if sigma.len() != n * n {
                return Err(FeasibilityError::Declaration {
                    reason: "QP dense covariance length must equal n_assets * n_assets".into(),
                });
            }
            for (col, col_vec) in p_cols.iter_mut().enumerate().take(n) {
                col_vec.reserve(col + 1);
                for row in 0..=col {
                    let s_rc = sigma.get(row * n + col).copied().unwrap_or(0.0);
                    let s_cr = sigma.get(col * n + row).copied().unwrap_or(0.0);
                    let s_ij = 0.5 * (s_rc + s_cr);
                    let mut val = prob.risk_aversion * s_ij;
                    if row == col {
                        val += diag_extra;
                    }
                    if val != 0.0 {
                        col_vec.push((row, val));
                    }
                }
            }
        }
        ResearchQpCovariance::LowRank {
            diag,
            factors_k_by_n,
            k,
        } => {
            if low_rank_aux.is_some() {
                for (i, (col, &d_i)) in p_cols.iter_mut().zip(diag).enumerate().take(n) {
                    let d = prob.risk_aversion * d_i.max(0.0) + diag_extra;
                    if d > 0.0 {
                        col.push((i, d));
                    }
                }
                for r in 0..k_aux {
                    if let Some(col) = p_cols.get_mut(y_off + r) {
                        col.push((y_off + r, prob.risk_aversion));
                    }
                }
            } else if prob.risk_aversion == 0.0 || k == 0 {
                for (i, (col, &d_i)) in p_cols.iter_mut().zip(diag).enumerate().take(n) {
                    let d = prob.risk_aversion * d_i.max(0.0) + diag_extra;
                    if d > 0.0 {
                        col.push((i, d));
                    }
                }
            } else {
                // Small-N fallback (2 * k >= n): expand diag + B^T B directly into upper-triangular P.
                for (col, col_vec) in p_cols.iter_mut().enumerate().take(n) {
                    col_vec.reserve(col + 1);
                    for row in 0..=col {
                        let mut dot = 0.0_f64;
                        for f_row in factors_k_by_n.chunks_exact(n).take(k) {
                            dot += f_row[row] * f_row[col];
                        }
                        let mut val = prob.risk_aversion * dot;
                        if row == col {
                            val += prob.risk_aversion * diag[col].max(0.0) + diag_extra;
                        }
                        if val != 0.0 {
                            col_vec.push((row, val));
                        }
                    }
                }
            }
        }
    }
    let p_mat = build_csc(n_vars, n_vars, p_cols);

    // Linear objective q
    let mut q = vec![0.0_f64; n_vars];
    for ((qi, &ai), &hi) in q.iter_mut().zip(prob.alpha).zip(prob.h_prev).take(n) {
        *qi = -ai - prob.turnover_l2 * hi;
    }
    // AF-128: active risk & L2 regularization around benchmark w_b:
    // 0.5 * risk_aversion * (w - w_b)^T Sigma (w - w_b) + 0.5 * reg_l2 * ||w - w_b||_2^2
    // shifts q[i] by -(risk_aversion * (Sigma * w_b)[i] + reg_l2 * w_b[i]).
    if prob.active_risk
        && let Some(wb) = prob.benchmark_weights
    {
        for (qi, &wbi) in q.iter_mut().zip(wb).take(n) {
            *qi -= prob.regularization_l2 * wbi;
        }
        if prob.risk_aversion > 0.0 {
            match prob.covariance {
                ResearchQpCovariance::None => {}
                ResearchQpCovariance::Diagonal(vars) => {
                    for ((qi, &vi), &wbi) in q.iter_mut().zip(vars).zip(wb).take(n) {
                        *qi -= prob.risk_aversion * vi.max(0.0) * wbi;
                    }
                }
                ResearchQpCovariance::Dense(sigma) => {
                    for (i, qi) in q.iter_mut().enumerate().take(n) {
                        let mut swb = 0.0_f64;
                        for (j, &wbj) in wb.iter().enumerate().take(n) {
                            let s_ij = 0.5
                                * (sigma.get(i * n + j).copied().unwrap_or(0.0)
                                    + sigma.get(j * n + i).copied().unwrap_or(0.0));
                            swb += s_ij * wbj;
                        }
                        *qi -= prob.risk_aversion * swb;
                    }
                }
                ResearchQpCovariance::LowRank {
                    diag,
                    factors_k_by_n,
                    k,
                } => {
                    for ((qi, &di), &wbi) in q.iter_mut().zip(diag).zip(wb).take(n) {
                        *qi -= prob.risk_aversion * di.max(0.0) * wbi;
                    }
                    // When using auxiliary `y = B (w - w_b)`, the low-rank cross term is
                    // absorbed into the equality RHS `B w - y = B w_b`. In the dense fallback
                    // (`low_rank_aux.is_none()`), shift `q` by `-risk_aversion * B^T (B w_b)`.
                    if low_rank_aux.is_none() && k > 0 {
                        for f_row in factors_k_by_n.chunks_exact(n).take(k) {
                            let b_wb: f64 = f_row.iter().zip(wb).map(|(f, w)| f * w).sum();
                            let scaled = prob.risk_aversion * b_wb;
                            if scaled != 0.0 {
                                for (qi, &f_ri) in q.iter_mut().zip(f_row).take(n) {
                                    *qi -= scaled * f_ri;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if need_u
        && prob.turnover_l1 > 0.0
        && let Some(q_u) = q.get_mut(u_off..u_off + n)
    {
        q_u.fill(prob.turnover_l1);
    }

    let bench = |i: usize| -> f64 {
        prob.benchmark_weights
            .and_then(|b| b.get(i).copied())
            .unwrap_or(0.0)
    };

    // Assemble constraints A z + s = b (equalities first in ZeroConeT, inequalities in NonnegativeConeT).
    let mut a_cols: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n_vars);
    let w_col_cap = k_aux + 8 + 2 * prob.n_styles;
    for _ in 0..n {
        a_cols.push(Vec::with_capacity(w_col_cap));
    }
    if need_u {
        for _ in 0..n {
            a_cols.push(Vec::with_capacity(3));
        }
    }
    if need_v {
        for _ in 0..n {
            a_cols.push(Vec::with_capacity(3));
        }
    }
    for _ in 0..k_aux {
        a_cols.push(Vec::with_capacity(1));
    }
    let mut b: Vec<f64> = Vec::new();

    // --- Equality constraints (ZeroConeT) ---
    // 1. Net exposure: sum_i w_i = target_sum (when enforce_target_sum == true)
    if prob.enforce_target_sum {
        let row = b.len();
        for col in a_cols.iter_mut().take(n) {
            col.push((row, 1.0));
        }
        b.push(prob.target_sum);
    }

    // 2. Group neutrality: sum_{i in g} (w_i - w_b_i) = 0
    let enforce_group_neutral = prob.group_neutral && !group_members.is_empty();
    if enforce_group_neutral {
        for members in group_members {
            let row = b.len();
            let mut rhs = 0.0;
            for &i in members {
                if let Some(col) = a_cols.get_mut(i) {
                    col.push((row, 1.0));
                }
                rhs += bench(i);
            }
            b.push(rhs);
        }
    }

    // 3. Style neutrality: sum_i X_{i,k} (w_i - w_b_i) = 0
    let enforce_style_neutral = prob.style_neutral && prob.n_styles > 0;
    if enforce_style_neutral && let Some(st) = prob.styles {
        for k in 0..prob.n_styles {
            let row = b.len();
            let mut rhs = 0.0;
            for (i, col) in a_cols.iter_mut().enumerate().take(n) {
                let x_ik = st.get(i * prob.n_styles + k).copied().unwrap_or(0.0);
                if x_ik.is_finite() && x_ik != 0.0 {
                    col.push((row, x_ik));
                    rhs += x_ik * bench(i);
                }
            }
            b.push(rhs);
        }
    }
    // 3b. Low-rank covariance auxiliary equalities: (B w)_r - y_r = (B w_b)_r
    if let Some((_, factors_k_by_n, k)) = low_rank_aux {
        let active_wb = if prob.active_risk {
            prob.benchmark_weights
        } else {
            None
        };
        for (r, f_row) in factors_k_by_n.chunks_exact(n).take(k).enumerate() {
            let row = b.len();
            let mut rhs = 0.0_f64;
            for (i, (col, &f_ri)) in a_cols.iter_mut().take(n).zip(f_row).enumerate() {
                if f_ri != 0.0 {
                    col.push((row, f_ri));
                    if let Some(wb) = active_wb {
                        rhs += f_ri * wb[i];
                    }
                }
            }
            if let Some(y_col) = a_cols.get_mut(y_off + r) {
                y_col.push((row, -1.0));
            }
            b.push(rhs);
        }
    }
    if prob.max_ex_ante_te == Some(0.0) {
        crate::qp_socp::append_zero_te_equalities(prob, y_off, k_aux, &mut a_cols, &mut b)?;
    }
    let eq_rows = b.len();

    // --- Inequality constraints (NonnegativeConeT: A z <= b) ---
    // 4. Box bounds: -w_i <= -lb_i  and  w_i <= ub_i
    for ((col, &lbi), &ubi) in a_cols.iter_mut().zip(cur_lb).zip(&ub_safe).take(n) {
        let r_lo = b.len();
        col.push((r_lo, -1.0));
        b.push(-lbi);
        let r_hi = b.len();
        col.push((r_hi, 1.0));
        b.push(ubi);
    }

    // 4b. AF-129: Directional net bounds lo <= sum(w) <= hi when !enforce_target_sum
    if !prob.enforce_target_sum
        && let Some((net_lo, net_hi)) = prob.net_bounds
    {
        let r_lo = b.len();
        for col in a_cols.iter_mut().take(n) {
            col.push((r_lo, -1.0));
        }
        b.push(-net_lo);

        let r_hi = b.len();
        for col in a_cols.iter_mut().take(n) {
            col.push((r_hi, 1.0));
        }
        b.push(net_hi.max(net_lo));
    }

    // 5. Group concentration caps (when !group_neutral and max_group_weight is set)
    if !enforce_group_neutral
        && let Some(cap) = prob.max_group_weight
        && !group_members.is_empty()
    {
        for members in group_members {
            let lb_sum: f64 = members
                .iter()
                .map(|&i| cur_lb.get(i).copied().unwrap_or(0.0))
                .sum();
            let bench_sum: f64 = members.iter().map(|&i| bench(i)).sum();
            match prob.mode {
                ResearchQpMode::LongOnly => {
                    let eff_cap = cap.max(lb_sum);
                    let row = b.len();
                    for &i in members {
                        if let Some(col) = a_cols.get_mut(i) {
                            col.push((row, 1.0));
                        }
                    }
                    b.push(eff_cap);
                }
                ResearchQpMode::MarketNeutral => {
                    let r_pos = b.len();
                    for &i in members {
                        if let Some(col) = a_cols.get_mut(i) {
                            col.push((r_pos, 1.0));
                        }
                    }
                    b.push(bench_sum + cap);
                    let r_neg = b.len();
                    for &i in members {
                        if let Some(col) = a_cols.get_mut(i) {
                            col.push((r_neg, -1.0));
                        }
                    }
                    b.push(cap - bench_sum);
                }
            }
        }
    }

    // 6. Style bounds: |x_k^T (w - w_b)| <= bound_k
    if !enforce_style_neutral
        && prob.n_styles > 0
        && let (Some(st), Some(bounds)) = (prob.styles, prob.style_bounds)
    {
        for (k, &bound) in bounds.iter().enumerate() {
            let mut rhs_b = 0.0;
            let r_pos = b.len();
            for (i, col) in a_cols.iter_mut().enumerate().take(n) {
                let x_ik = st.get(i * prob.n_styles + k).copied().unwrap_or(0.0);
                if x_ik.is_finite() && x_ik != 0.0 {
                    col.push((r_pos, x_ik));
                    rhs_b += x_ik * bench(i);
                }
            }
            b.push(rhs_b + bound);

            let r_neg = b.len();
            for (i, col) in a_cols.iter_mut().enumerate().take(n) {
                let x_ik = st.get(i * prob.n_styles + k).copied().unwrap_or(0.0);
                if x_ik.is_finite() && x_ik != 0.0 {
                    col.push((r_neg, -x_ik));
                }
            }
            b.push(bound - rhs_b);
        }
    }

    // 7. Epigraph L1 turnover: w_i - u_i <= h_prev_i, -w_i - u_i <= -h_prev_i
    if need_u {
        for (i, &h_prev_i) in prob.h_prev.iter().enumerate().take(n) {
            let r1 = b.len();
            if let Some(col) = a_cols.get_mut(i) {
                col.push((r1, 1.0));
            }
            if let Some(u_col) = a_cols.get_mut(u_off + i) {
                u_col.push((r1, -1.0));
            }
            b.push(h_prev_i);

            let r2 = b.len();
            if let Some(col) = a_cols.get_mut(i) {
                col.push((r2, -1.0));
            }
            if let Some(u_col) = a_cols.get_mut(u_off + i) {
                u_col.push((r2, -1.0));
            }
            b.push(-h_prev_i);
        }
        if let Some(max_to) = prob.max_turnover_1way {
            let r_to = b.len();
            if let Some(u_cols) = a_cols.get_mut(u_off..u_off + n) {
                for u_col in u_cols {
                    u_col.push((r_to, 1.0));
                }
            }
            b.push(2.0 * max_to);
        }
    }

    // 8. Gross limit for market-neutral: w_i - v_i <= 0, -w_i - v_i <= 0, sum v_i <= gross_limit
    if need_v_gross && let Some(gross_lim) = prob.gross_limit {
        for i in 0..n {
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
        let r_g = b.len();
        if let Some(v_cols) = a_cols.get_mut(v_off..v_off + n) {
            for v_col in v_cols {
                v_col.push((r_g, 1.0));
            }
        }
        b.push(gross_lim);
    }

    // 8b. Extended active group bands & off-benchmark weight caps (no-op when both are None).
    if prob.group_active_bound.is_some() || prob.max_off_benchmark_weight.is_some() {
        crate::qp_socp::append_extended_linear_inequalities(
            prob,
            cur_lb,
            group_members,
            enforce_group_neutral,
            v_off,
            need_v_gross,
            &mut a_cols,
            &mut b,
        );
    }

    let ineq_rows = b.len() - eq_rows;

    // 9. Optional SecondOrderConeT hard ex-ante TE bound (strictly gated on max_ex_ante_te > 0;
    //    te_max == 0.0 is handled exactly in ZeroConeT above).
    let soc_dim = if prob.max_ex_ante_te.is_some_and(|te| te > 0.0) {
        crate::qp_socp::append_te_soc_cone(prob, y_off, k_aux, &mut a_cols, &mut b)?
    } else {
        None
    };

    let total_rows = b.len();
    let a_mat = build_csc(total_rows, n_vars, a_cols);
    let (cones, eff_tol) = if soc_dim.is_some() {
        (
            crate::qp_socp::build_cones_with_soc(eq_rows, ineq_rows, soc_dim),
            prob.solver_tol.min(1e-9),
        )
    } else {
        (build_linear_cones(eq_rows, ineq_rows), prob.solver_tol)
    };
    let settings = LinearQpSettings::standard(eff_tol, prob.solver_max_iter).build()?;

    let solved = solve_linear_qp(&p_mat, &q, &a_mat, &b, &cones, settings, None)?;
    let status = solved.status;
    let acceptable = matches!(status, SolverStatus::Solved | SolverStatus::AlmostSolved);
    if !acceptable {
        return Err(FeasibilityError::InfeasibleSet {
            reason: format!(
                "Clarabel QP failed with status={status} (n_assets={n}, mode={:?}, eq_rows={eq_rows}, ineq_rows={ineq_rows}, target_sum={})",
                prob.mode, prob.target_sum
            ),
        });
    }

    let weights = solved
        .x
        .get(..n)
        .ok_or_else(|| FeasibilityError::InfeasibleSet {
            reason: "Clarabel QP returned truncated solution vector".into(),
        })?
        .to_vec();
    if weights.iter().any(|w| !w.is_finite()) {
        return Err(FeasibilityError::InfeasibleSet {
            reason: "Clarabel QP returned non-finite weights".into(),
        });
    }
    Ok((weights, status, solved.iterations))
}

pub fn solve_research_qp(
    prob: &ResearchQpProblem<'_>,
) -> Result<ResearchQpSolution, FeasibilityError> {
    let n = prob.alpha.len();
    if n == 0 {
        return Ok(ResearchQpSolution {
            weights: Vec::new(),
            status: "solved".into(),
            iterations: 0,
            max_constraint_residual: 0.0,
        });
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
    if !prob.solver_tol.is_finite() || prob.solver_tol <= 0.0 || prob.solver_max_iter == 0 {
        return Err(FeasibilityError::Declaration {
            reason: "QP solver_tol must be > 0 and solver_max_iter > 0".into(),
        });
    }
    if let Some(g) = prob.group_ids
        && g.len() != n
    {
        return Err(FeasibilityError::Declaration {
            reason: "QP group_ids length must match n_assets".into(),
        });
    }
    if let Some(bw) = prob.benchmark_weights {
        if bw.len() != n {
            return Err(FeasibilityError::Declaration {
                reason: "QP benchmark_weights length must match n_assets".into(),
            });
        }
        if bw.iter().any(|v| !v.is_finite()) {
            return Err(FeasibilityError::Declaration {
                reason: "QP benchmark_weights must be finite".into(),
            });
        }
    }
    if let Some(delta) = prob.max_active_weight
        && (!delta.is_finite() || delta < 0.0)
    {
        return Err(FeasibilityError::Declaration {
            reason: format!("QP max_active_weight must be finite and >= 0, got {delta}"),
        });
    }
    if let Some((lo, hi)) = prob.net_bounds {
        if !lo.is_finite() || !hi.is_finite() {
            return Err(FeasibilityError::Declaration {
                reason: format!("QP net_bounds must be finite, got ({lo}, {hi})"),
            });
        }
        if lo > hi + BOX_BOUND_TOL {
            return Err(FeasibilityError::Declaration {
                reason: format!("QP infeasible net_bounds: lo={lo} > hi={hi}"),
            });
        }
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
    crate::qp_socp::validate_extended_qp_params(prob)?;

    let mut eff_lb = Vec::with_capacity(n);
    let mut ub_safe = Vec::with_capacity(n);
    let mut max_abs_alpha = 0.0_f64;
    let mut max_abs_h_prev = 0.0_f64;
    for (i, ((&alpha_i, &h_prev_i), (&lb_i, &ub_i))) in prob
        .alpha
        .iter()
        .zip(prob.h_prev)
        .zip(prob.lb.iter().zip(prob.ub))
        .enumerate()
        .take(n)
    {
        if !alpha_i.is_finite() || !h_prev_i.is_finite() || !lb_i.is_finite() || !ub_i.is_finite() {
            return Err(FeasibilityError::Declaration {
                reason: format!("QP non-finite input at index {i}"),
            });
        }
        if lb_i > ub_i + BOX_BOUND_TOL {
            return Err(FeasibilityError::Declaration {
                reason: format!("QP infeasible box bounds at index {i}: lb={lb_i} > ub={ub_i}"),
            });
        }
        max_abs_alpha = max_abs_alpha.max(alpha_i.abs());
        max_abs_h_prev = max_abs_h_prev.max(h_prev_i.abs());
        eff_lb.push(lb_i);
        ub_safe.push(ub_i.max(lb_i));
    }

    // AF-128: Tighten effective box bounds by max_active_weight around benchmark_weights.
    if let (Some(delta), Some(wb)) = (prob.max_active_weight, prob.benchmark_weights) {
        for (i, ((lb_i, ub_i), &wb_i)) in eff_lb
            .iter_mut()
            .zip(ub_safe.iter_mut())
            .zip(wb)
            .enumerate()
            .take(n)
        {
            let lo = lb_i.max(wb_i - delta);
            let hi = ub_i.min(wb_i + delta);
            if lo > hi + BOX_BOUND_TOL {
                return Err(FeasibilityError::InfeasibleSet {
                    reason: format!(
                        "QP infeasible active weight bounds at index {i}: eff_lb={lo} > eff_ub={hi} (wb={wb_i}, max_active_weight={delta})"
                    ),
                });
            }
            *lb_i = lo;
            *ub_i = hi.max(lo);
        }
    }
    crate::qp_socp::tighten_zero_off_benchmark_bounds(prob, &mut eff_lb, &mut ub_safe)?;

    let all_lb_zero = eff_lb.iter().all(|v| v.abs() <= 1e-12);
    let all_ub_nonneg = ub_safe.iter().all(|v| *v >= -1e-12);
    let all_zero_in_box = eff_lb
        .iter()
        .zip(&ub_safe)
        .all(|(&lo, &hi)| lo <= 0.0 && hi >= 0.0);

    // Group mapping
    let mut group_members: Vec<Vec<usize>> = Vec::new();
    let mut g_pos: Vec<usize> = vec![0; n];
    if let Some(gids) = prob.group_ids {
        let mut gmap: BTreeMap<i64, usize> = BTreeMap::new();
        for (i, &gid) in gids.iter().enumerate() {
            let next = group_members.len();
            let idx = *gmap.entry(gid).or_insert_with(|| {
                group_members.push(Vec::new());
                next
            });
            if let Some(gm) = group_members.get_mut(idx) {
                gm.push(i);
            }
            if let Some(gp) = g_pos.get_mut(i) {
                *gp = idx;
            }
        }
    }

    // AF-042: Long-only all-cash vol-overlay day (`target_sum == 0`, all `lb == 0`, `ub >= 0`).
    if prob.mode == ResearchQpMode::LongOnly
        && prob.enforce_target_sum
        && prob.target_sum <= 1e-12
        && prob.target_sum >= -1e-12
        && all_lb_zero
        && all_ub_nonneg
        && !(prob.group_neutral && !group_members.is_empty())
        && !(prob.style_neutral && prob.n_styles > 0)
        && !crate::qp_socp::has_extended_constraints(prob)
    {
        return Ok(ResearchQpSolution {
            weights: vec![0.0; n],
            status: "solved".into(),
            iterations: 0,
            max_constraint_residual: 0.0,
        });
    }

    // AF-117: Short-circuit provably zero-optimal QP rows without invoking Clarabel.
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
            return Ok(ResearchQpSolution {
                weights: zeros,
                status: "solved".into(),
                iterations: 0,
                max_constraint_residual: 0.0,
            });
        }
    }

    let (mut weights, mut status, mut total_iters) =
        solve_research_qp_once(prob, &eff_lb, &ub_safe, &group_members)?;

    // AF-059: Iterative active-set dust elimination + discrete turnover-budgeted fallback
    // for long-only QPs when `min_pos_weight > 0.0`.
    if prob.mode == ResearchQpMode::LongOnly
        && prob.enforce_target_sum
        && prob.min_pos_weight > 0.0
        && prob.target_sum > 1e-9
    {
        let enforce_group_neutral = prob.group_neutral && !group_members.is_empty();
        let group_caps: Option<Vec<f64>> = if !enforce_group_neutral && !group_members.is_empty() {
            prob.max_group_weight.map(|cap| {
                group_members
                    .iter()
                    .map(|members| {
                        let lb_sum: f64 = members
                            .iter()
                            .map(|&i| eff_lb.get(i).copied().unwrap_or(0.0))
                            .sum();
                        cap.max(lb_sum)
                    })
                    .collect()
            })
        } else {
            None
        };
        let group_ctx = group_caps.as_deref().map(|caps| (g_pos.as_slice(), caps));
        let dust_ctx = DustEnforcementContext {
            alpha: prob.alpha,
            h_prev: prob.h_prev,
            orig_lb: &eff_lb,
            orig_ub: &ub_safe,
            group_ctx,
            gamma: prob.regularization_l2 + prob.turnover_l2,
            lam_tc: prob.turnover_l1,
            min_pos_weight: prob.min_pos_weight,
            target_sum: prob.target_sum,
            max_turnover_1way: prob.max_turnover_1way,
        };

        weights = enforce_min_pos_weight_active_set(weights, &dust_ctx, &mut |cur_lb, cur_ub| {
            let (w_next, st_next, iters_next) =
                solve_research_qp_once(prob, cur_lb, cur_ub, &group_members)?;
            status = st_next;
            total_iters += iters_next;
            Ok(w_next)
        });
    }

    let clamp_tol = (10.0 * prob.solver_tol).max(1e-9);

    // AF-116: Clamp negative epsilon interior-point dust when eff_lb[i] >= 0.0 and
    // re-project onto the bounded simplex when sum(w) == target_sum is active.
    // When extended constraints (SOCP TE, group_active_bound, max_off_benchmark_weight) are
    // present, retain pre-projection weights if simplex re-projection would degrade feasibility.
    let pre_af116_snapshot = crate::qp_socp::has_extended_constraints(prob).then(|| {
        let res = compute_qp_max_residual(prob, &eff_lb, &ub_safe, &group_members, &weights);
        (weights.clone(), res)
    });
    let mut clamped_neg = false;
    for (wi, &lbi) in weights.iter_mut().zip(&eff_lb) {
        if lbi >= 0.0 && *wi < 0.0 && *wi >= -clamp_tol {
            *wi = 0.0;
            clamped_neg = true;
        }
        if *wi == 0.0 {
            *wi = 0.0;
        }
    }
    if clamped_neg && prob.enforce_target_sum {
        let proj_ub: Vec<f64> =
            if prob.mode == ResearchQpMode::LongOnly && prob.min_pos_weight > 0.0 {
                weights
                    .iter()
                    .zip(&eff_lb)
                    .zip(&ub_safe)
                    .map(|((&wi, &lbi), &ubi)| if wi == 0.0 && lbi == 0.0 { 0.0 } else { ubi })
                    .collect()
            } else {
                ub_safe.clone()
            };
        let enforce_group_neutral = prob.group_neutral && !group_members.is_empty();
        let enforce_style_neutral = prob.style_neutral && prob.n_styles > 0;
        if enforce_group_neutral && !enforce_style_neutral {
            for members in &group_members {
                let g_target: f64 = members
                    .iter()
                    .map(|&i| {
                        prob.benchmark_weights
                            .and_then(|b| b.get(i).copied())
                            .unwrap_or(0.0)
                    })
                    .sum();
                let mut gw: Vec<f64> = members
                    .iter()
                    .map(|&i| weights.get(i).copied().unwrap_or(0.0))
                    .collect();
                let glb: Vec<f64> = members
                    .iter()
                    .map(|&i| eff_lb.get(i).copied().unwrap_or(0.0))
                    .collect();
                let gub: Vec<f64> = members
                    .iter()
                    .map(|&i| proj_ub.get(i).copied().unwrap_or(0.0))
                    .collect();
                project_box_simplex(&mut gw, &glb, &gub, g_target);
                for (&i, wv) in members.iter().zip(gw) {
                    if let Some(slot) = weights.get_mut(i) {
                        *slot = wv;
                    }
                }
            }
        } else {
            project_box_simplex(&mut weights, &eff_lb, &proj_ub, prob.target_sum);
        }
    }
    if let Some((pre_w, pre_res)) = pre_af116_snapshot
        && clamped_neg
    {
        let post_res = compute_qp_max_residual(prob, &eff_lb, &ub_safe, &group_members, &weights);
        if post_res > pre_res.max(clamp_tol) {
            weights = pre_w;
        }
    }

    // AF-117: Post-solve dust clamping for all-dust solutions or isolated zero-dust cells.
    if all_zero_in_box && weights.iter().all(|w| w.abs() < clamp_tol) {
        let zeros = vec![0.0; n];
        if compute_qp_max_residual(prob, &eff_lb, &ub_safe, &group_members, &zeros) <= clamp_tol {
            weights = zeros;
        }
    } else {
        let dust_cell_tol = prob.solver_tol.min(1e-9);
        let mut candidate = weights.clone();
        let mut changed = false;
        for ((ci, &lbi), &ubi) in candidate.iter_mut().zip(&eff_lb).zip(&ub_safe) {
            if *ci != 0.0 && ci.abs() < dust_cell_tol && lbi <= 0.0 && ubi >= 0.0 {
                *ci = 0.0;
                changed = true;
            }
        }
        if changed {
            let cur_res =
                compute_qp_max_residual(prob, &eff_lb, &ub_safe, &group_members, &weights);
            let new_res =
                compute_qp_max_residual(prob, &eff_lb, &ub_safe, &group_members, &candidate);
            if new_res <= cur_res.max(clamp_tol) {
                weights = candidate;
            }
        }
    }

    let max_res = compute_qp_max_residual(prob, &eff_lb, &ub_safe, &group_members, &weights);

    let status_str = match status {
        SolverStatus::Solved => "solved",
        SolverStatus::AlmostSolved => "almost_solved",
        _ => "failed",
    };

    Ok(ResearchQpSolution {
        weights,
        status: status_str.into(),
        iterations: total_iters,
        max_constraint_residual: max_res,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kkt::{KktSolveParams, solve_kkt_section, solve_l1_capped_simplex};

    #[test]
    fn clarabel_solver_declaration_validation() {
        assert!(
            ClarabelSolverDeclaration {
                tolerance: 1e-8,
                max_iterations: 500,
            }
            .validate()
            .is_ok()
        );
        assert!(
            ClarabelSolverDeclaration {
                tolerance: 0.0,
                max_iterations: 500,
            }
            .validate()
            .is_err()
        );
        assert!(
            ClarabelSolverDeclaration {
                tolerance: 1e-3,
                max_iterations: 500,
            }
            .validate()
            .is_err()
        );
        assert!(
            ClarabelSolverDeclaration {
                tolerance: 1e-8,
                max_iterations: 0,
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn qp_and_kkt_solve_exact_same_convex_program() {
        let n = 30;
        let alpha: Vec<f64> = (0..n).map(|i| ((i * 11) % 17) as f64 * 0.2 - 1.5).collect();
        let h_prev = vec![1.0 / n as f64; n];
        let lb = vec![0.0; n];
        let ub = vec![0.08; n];
        let gamma = 10.0;
        let lam_tc = 0.45;

        let w_kkt = solve_l1_capped_simplex(&alpha, &h_prev, &lb, &ub, gamma, lam_tc, 1.0).unwrap();
        let sol_qp = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::None,
            risk_aversion: 0.0,
            regularization_l2: gamma,
            turnover_l1: lam_tc,
            turnover_l2: 0.0,
            max_turnover_1way: None,
            min_pos_weight: 0.0,
            target_sum: 1.0,
            gross_limit: None,
            group_ids: None,
            group_neutral: false,
            max_group_weight: None,
            styles: None,
            n_styles: 0,
            style_neutral: false,
            style_bounds: None,
            benchmark_weights: None,
            solver_tol: 1e-8,
            solver_max_iter: 200,
            ..ResearchQpProblem::default()
        })
        .unwrap();

        let max_diff = w_kkt
            .iter()
            .zip(&sol_qp.weights)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff <= 1e-5, "KKT vs QP max_diff={max_diff}");

        // Also check with group cap + hard turnover cap
        let gids: Vec<i64> = (0..n).map(|i| (i % 5) as i64).collect();
        let w_kkt2 = solve_kkt_section(
            &alpha,
            &h_prev,
            &lb,
            &ub,
            Some(&gids),
            &KktSolveParams {
                gamma,
                lam_tc,
                max_group_weight: Some(0.25),
                max_turnover_1way: Some(0.15),
                min_pos_weight: 0.0,
                target_sum: 1.0,
            },
        )
        .unwrap();
        let sol_qp2 = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::None,
            risk_aversion: 0.0,
            regularization_l2: gamma,
            turnover_l1: lam_tc,
            turnover_l2: 0.0,
            max_turnover_1way: Some(0.15),
            min_pos_weight: 0.0,
            target_sum: 1.0,
            gross_limit: None,
            group_ids: Some(&gids),
            group_neutral: false,
            max_group_weight: Some(0.25),
            styles: None,
            n_styles: 0,
            style_neutral: false,
            style_bounds: None,
            benchmark_weights: None,
            solver_tol: 1e-8,
            solver_max_iter: 200,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        assert!(sol_qp2.max_constraint_residual <= 1e-6);
        let max_diff2 = w_kkt2
            .iter()
            .zip(&sol_qp2.weights)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff2 <= 1e-3,
            "KKT vs QP constrained max_diff={max_diff2}"
        );
    }

    #[test]
    fn qp_market_neutral_with_styles_groups_and_gross_limit() {
        let n = 20;
        let alpha: Vec<f64> = (0..n).map(|i| (i as f64 - 9.5) / 5.0).collect();
        let h_prev = vec![0.0; n];
        let lb = vec![-0.10; n];
        let ub = vec![0.10; n];
        let gids: Vec<i64> = (0..n).map(|i| (i % 4) as i64).collect();
        let styles: Vec<f64> = (0..n).map(|i| ((i / 4) as f64) - 2.0).collect();
        let diag = vec![0.04; n];

        let sol = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::MarketNeutral,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::Diagonal(&diag),
            risk_aversion: 2.0,
            regularization_l2: 1e-4,
            turnover_l1: 0.0,
            turnover_l2: 0.0,
            max_turnover_1way: None,
            min_pos_weight: 0.0,
            target_sum: 0.0,
            gross_limit: Some(1.0),
            group_ids: Some(&gids),
            group_neutral: true,
            max_group_weight: None,
            styles: Some(&styles),
            n_styles: 1,
            style_neutral: true,
            style_bounds: None,
            benchmark_weights: None,
            solver_tol: 1e-8,
            solver_max_iter: 200,
            ..ResearchQpProblem::default()
        })
        .unwrap();

        assert!(sol.weights.iter().sum::<f64>().abs() <= 1e-6);
        let gross: f64 = sol.weights.iter().map(|w| w.abs()).sum();
        assert!(gross <= 1.0 + 1e-6);
        let style_exp: f64 = sol.weights.iter().zip(&styles).map(|(w, s)| w * s).sum();
        assert!(style_exp.abs() <= 1e-6);
        for g in 0..4 {
            let gsum: f64 = (0..n)
                .filter(|&i| gids[i] == g)
                .map(|i| sol.weights[i])
                .sum();
            assert!(gsum.abs() <= 1e-6);
        }
    }

    #[test]
    fn qp_af059_25_asset_10_day_signal_flip_zero_dust_and_turnover_bound() {
        let n = 25;
        let lb = vec![0.0; n];
        let ub = vec![0.08; n];
        let mut h_prev = vec![1.0 / (n as f64); n];

        let mut state = 0xAF059u64;
        let mut next_f = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        };

        for day in 0..10 {
            let alpha: Vec<f64> = (0..n)
                .map(|i| {
                    let base = if (i + day) % 2 == 0 { 1.8 } else { -1.5 };
                    let ramp = ((i as f64) - 12.0) * if day % 2 == 0 { 0.18 } else { -0.18 };
                    base + ramp + (next_f() - 0.5) * 0.4
                })
                .collect();

            let sol = solve_research_qp(&ResearchQpProblem {
                mode: ResearchQpMode::LongOnly,
                alpha: &alpha,
                h_prev: &h_prev,
                lb: &lb,
                ub: &ub,
                covariance: ResearchQpCovariance::None,
                risk_aversion: 0.0,
                regularization_l2: 4.0,
                turnover_l1: 0.2,
                turnover_l2: 0.0,
                max_turnover_1way: Some(0.20),
                min_pos_weight: 0.04,
                target_sum: 1.0,
                gross_limit: None,
                group_ids: None,
                group_neutral: false,
                max_group_weight: None,
                styles: None,
                n_styles: 0,
                style_neutral: false,
                style_bounds: None,
                benchmark_weights: None,
                solver_tol: 1e-8,
                solver_max_iter: 200,
                ..ResearchQpProblem::default()
            })
            .unwrap();

            let sum_w: f64 = sol.weights.iter().sum();
            assert!(
                (sum_w - 1.0).abs() <= 1e-4,
                "QP day {day}: sum_w={sum_w} drifted from 1.0"
            );
            let to_1way: f64 = 0.5
                * sol
                    .weights
                    .iter()
                    .zip(&h_prev)
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f64>();
            assert!(
                to_1way <= 0.20 + 1e-4,
                "QP day {day}: to_1way={to_1way} exceeded 0.20"
            );
            let mut min_nz = f64::INFINITY;
            for (i, &w) in sol.weights.iter().enumerate() {
                assert!(
                    (-1e-9..=0.08 + 1e-6).contains(&w),
                    "QP day {day} asset {i}: w={w}"
                );
                if w > 1e-9 {
                    min_nz = min_nz.min(w);
                }
            }
            assert!(
                min_nz >= 0.04 - 1e-6,
                "QP day {day}: dust detected! min_nz={min_nz}, weights={:?}",
                sol.weights
            );
            h_prev = sol.weights;
        }
    }

    #[test]
    fn qp_af042_target_sum_zero_and_half() {
        let n = 25;
        let alpha: Vec<f64> = (0..n).map(|i| (i as f64 - 12.0) * 0.2).collect();
        let h_prev = vec![1.0 / (n as f64); n];
        let lb = vec![0.0; n];
        let ub = vec![0.08; n];

        let sol_cash = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::None,
            risk_aversion: 0.0,
            regularization_l2: 4.0,
            turnover_l1: 0.2,
            turnover_l2: 0.0,
            max_turnover_1way: Some(0.20),
            min_pos_weight: 0.04,
            target_sum: 0.0,
            gross_limit: None,
            group_ids: None,
            group_neutral: false,
            max_group_weight: None,
            styles: None,
            n_styles: 0,
            style_neutral: false,
            style_bounds: None,
            benchmark_weights: None,
            solver_tol: 1e-8,
            solver_max_iter: 200,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        assert_eq!(sol_cash.weights, vec![0.0; n]);

        let sol_half = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::None,
            risk_aversion: 0.0,
            regularization_l2: 4.0,
            turnover_l1: 0.2,
            turnover_l2: 0.0,
            max_turnover_1way: Some(0.30),
            min_pos_weight: 0.04,
            target_sum: 0.5,
            gross_limit: None,
            group_ids: None,
            group_neutral: false,
            max_group_weight: None,
            styles: None,
            n_styles: 0,
            style_neutral: false,
            style_bounds: None,
            benchmark_weights: None,
            solver_tol: 1e-8,
            solver_max_iter: 200,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        let sum_half: f64 = sol_half.weights.iter().sum();
        assert!((sum_half - 0.5).abs() <= 1e-4, "sum_half={sum_half}");
        let min_nz = sol_half
            .weights
            .iter()
            .copied()
            .filter(|&w| w > 1e-9)
            .fold(f64::INFINITY, f64::min);
        assert!(min_nz >= 0.04 - 1e-6, "min_nz={min_nz}");
    }

    #[test]
    fn qp_af116_long_only_strictly_nonnegative_and_simplex_respects_ub() {
        let n = 40;
        let alpha: Vec<f64> = (0..n)
            .map(|i| if i < 10 { 3.0 + 0.1 * (i as f64) } else { -5.0 })
            .collect();
        let h_prev = vec![0.0; n];
        let lb = vec![0.0; n];
        let ub = vec![0.12; n];
        let diag = vec![0.04; n];

        let sol = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::Diagonal(&diag),
            risk_aversion: 2.0,
            regularization_l2: 0.5,
            target_sum: 1.0,
            ..ResearchQpProblem::default()
        })
        .unwrap();

        let sum_w: f64 = sol.weights.iter().sum();
        assert!((sum_w - 1.0).abs() <= 1e-10, "sum_w={sum_w}");
        for (i, &w) in sol.weights.iter().enumerate() {
            assert!(w >= 0.0, "asset {i} has negative dust weight {w}");
            assert!(!w.is_sign_negative(), "asset {i} has -0.0");
            assert!(w <= ub[i] + 1e-10, "asset {i} exceeded ub: w={w}");
        }
    }

    #[test]
    fn qp_af117_zero_signal_market_neutral_exact_zero_short_circuit_and_post_clamp() {
        let n = 15;
        let alpha = vec![0.0; n];
        let h_prev = vec![0.0; n];
        let lb = vec![-0.2; n];
        let ub = vec![0.2; n];
        let diag = vec![0.04; n];

        let sol = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::MarketNeutral,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::Diagonal(&diag),
            risk_aversion: 2.0,
            regularization_l2: 1.0,
            target_sum: 0.0,
            gross_limit: Some(1.0),
            ..ResearchQpProblem::default()
        })
        .unwrap();
        assert_eq!(sol.iterations, 0);
        assert_eq!(sol.weights, vec![0.0; n]);
        assert_eq!(sol.max_constraint_residual, 0.0);

        let h_prev_nz: Vec<f64> = (0..n)
            .map(|i| if i % 2 == 0 { 0.05 } else { -0.05 })
            .collect();
        let sol2 = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::MarketNeutral,
            alpha: &alpha,
            h_prev: &h_prev_nz,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::Diagonal(&diag),
            risk_aversion: 2.0,
            regularization_l2: 1.0,
            turnover_l1: 0.0,
            turnover_l2: 0.0,
            target_sum: 0.0,
            gross_limit: Some(1.0),
            ..ResearchQpProblem::default()
        })
        .unwrap();
        assert_eq!(sol2.weights, vec![0.0; n]);
    }

    #[test]
    fn qp_af128_active_risk_and_max_active_weight() {
        let n = 5;
        let wb = [0.35, 0.25, 0.20, 0.12, 0.08];
        let alpha_zero = [0.0; 5];
        let h_prev = [0.0; 5];
        let lb = [0.0; 5];
        let ub = [0.5; 5];
        let mut sigma = vec![0.01; n * n];
        for i in 0..n {
            sigma[i * n + i] = 0.04 + 0.01 * (i as f64);
        }

        let sol_dense = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha_zero,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::Dense(&sigma),
            risk_aversion: 3.0,
            regularization_l2: 0.5,
            target_sum: 1.0,
            benchmark_weights: Some(&wb),
            active_risk: true,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        for i in 0..n {
            assert!(
                (sol_dense.weights[i] - wb[i]).abs() < 1e-6,
                "active risk dense zero-alpha must recover wb at {i}: got {}, expected {}",
                sol_dense.weights[i],
                wb[i]
            );
        }

        let diag = [0.04, 0.05, 0.06, 0.07, 0.08];
        let sol_diag = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha_zero,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::Diagonal(&diag),
            risk_aversion: 3.0,
            regularization_l2: 0.5,
            target_sum: 1.0,
            benchmark_weights: Some(&wb),
            active_risk: true,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        for i in 0..n {
            assert!((sol_diag.weights[i] - wb[i]).abs() < 1e-6);
        }

        let sol_none = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha_zero,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::None,
            risk_aversion: 0.0,
            regularization_l2: 2.0,
            target_sum: 1.0,
            benchmark_weights: Some(&wb),
            active_risk: true,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        for i in 0..n {
            assert!((sol_none.weights[i] - wb[i]).abs() < 1e-6);
        }

        let alpha_strong = [5.0, -5.0, 4.0, -4.0, 2.0];
        let sol_capped = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha_strong,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::Dense(&sigma),
            risk_aversion: 1.0,
            regularization_l2: 0.1,
            target_sum: 1.0,
            benchmark_weights: Some(&wb),
            active_risk: true,
            max_active_weight: Some(0.05),
            ..ResearchQpProblem::default()
        })
        .unwrap();
        for i in 0..n {
            assert!(
                (sol_capped.weights[i] - wb[i]).abs() <= 0.05 + 1e-6,
                "max_active_weight violated at {i}: w={}, wb={}",
                sol_capped.weights[i],
                wb[i]
            );
        }

        let tight_ub = [0.20, 0.5, 0.5, 0.5, 0.5];
        let err = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha_strong,
            h_prev: &h_prev,
            lb: &lb,
            ub: &tight_ub,
            covariance: ResearchQpCovariance::None,
            regularization_l2: 1.0,
            target_sum: 1.0,
            benchmark_weights: Some(&wb),
            active_risk: true,
            max_active_weight: Some(0.05),
            ..ResearchQpProblem::default()
        });
        assert!(matches!(err, Err(FeasibilityError::InfeasibleSet { .. })));
    }

    #[test]
    fn qp_af129_signed_directional_unconstrained_and_net_bounds() {
        let sol_long = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::MarketNeutral,
            alpha: &[10.0],
            h_prev: &[0.0],
            lb: &[-1.0],
            ub: &[1.0],
            covariance: ResearchQpCovariance::Diagonal(&[0.04]),
            risk_aversion: 1.0,
            regularization_l2: 0.1,
            gross_limit: Some(1.0),
            enforce_target_sum: false,
            net_bounds: None,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        assert!((sol_long.weights[0] - 1.0).abs() < 1e-6);

        let sol_short = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::MarketNeutral,
            alpha: &[-10.0],
            h_prev: &[0.0],
            lb: &[-1.0],
            ub: &[1.0],
            covariance: ResearchQpCovariance::Diagonal(&[0.04]),
            risk_aversion: 1.0,
            regularization_l2: 0.1,
            gross_limit: Some(1.0),
            enforce_target_sum: false,
            net_bounds: None,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        assert!((sol_short.weights[0] + 1.0).abs() < 1e-6);

        let n = 6;
        let alpha = vec![4.0; n];
        let h_prev = vec![0.0; n];
        let lb = vec![-0.5; n];
        let ub = vec![0.5; n];
        let diag = vec![0.04; n];
        let sol_bounded = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::MarketNeutral,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::Diagonal(&diag),
            risk_aversion: 1.0,
            regularization_l2: 0.5,
            gross_limit: Some(1.0),
            enforce_target_sum: false,
            net_bounds: Some((-0.3, 0.4)),
            ..ResearchQpProblem::default()
        })
        .unwrap();
        let net: f64 = sol_bounded.weights.iter().sum();
        let gross: f64 = sol_bounded.weights.iter().map(|w| w.abs()).sum();
        assert!((-0.3 - 1e-6..=0.4 + 1e-6).contains(&net), "net={net}");
        assert!(
            (net - 0.4).abs() < 1e-4,
            "all-positive alpha should saturate upper net_bound=0.4, got {net}"
        );
        assert!(gross <= 1.0 + 1e-6, "gross={gross}");
    }

    #[test]
    fn wave6b_qp_low_rank_covariance_matches_dense_across_modes_and_active_risk() {
        let build_problem_data = |n: usize, k: usize, seed: u64| {
            let mut state = seed;
            let mut next_u = || -> f64 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
            };
            let alpha: Vec<f64> = (0..n).map(|_| next_u() * 2.0).collect();
            let h_prev: Vec<f64> = (0..n).map(|_| 1.0 / (n as f64)).collect();
            let diag: Vec<f64> = (0..n)
                .map(|i| 0.0001 + 0.00005 * ((i % 5) as f64))
                .collect();
            let factors: Vec<f64> = (0..k * n).map(|_| next_u() * 0.015).collect();
            let mut dense = vec![0.0_f64; n * n];
            for i in 0..n {
                dense[i * n + i] = diag[i];
                for j in i..n {
                    let mut dot = 0.0_f64;
                    for r in 0..k {
                        dot += factors[r * n + i] * factors[r * n + j];
                    }
                    dense[i * n + j] += dot;
                    if i != j {
                        dense[j * n + i] = dense[i * n + j];
                    }
                }
            }
            let groups: Vec<i64> = (0..n).map(|i| (i % 5) as i64).collect();
            let styles: Vec<f64> = (0..n * 2).map(|_| next_u()).collect();
            let wb: Vec<f64> = (0..n).map(|_| 1.0 / (n as f64)).collect();
            (alpha, h_prev, diag, factors, dense, groups, styles, wb)
        };

        // 1. Wide regime (N=120, K=25 -> 2*K < N, auxiliary-y diagonal-P formulation):
        //    (a) LongOnly + L1/L2 turnover + group cap + style bounds
        //    (b) LongOnly + active_risk + benchmark + max_active_weight + group_neutral
        //    (c) MarketNeutral + gross_limit + style_neutral
        let (alpha, h_prev, diag, factors, dense, groups, styles, wb) =
            build_problem_data(120, 25, 0x6B_0001);
        let lb_lo = vec![0.0_f64; 120];
        let ub_lo = vec![0.05_f64; 120];
        let lb_mn = vec![-0.04_f64; 120];
        let ub_mn = vec![0.04_f64; 120];
        let style_bounds = [0.15_f64, 0.15];

        let sol_lo_lr = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb_lo,
            ub: &ub_lo,
            covariance: ResearchQpCovariance::LowRank {
                diag: &diag,
                factors_k_by_n: &factors,
                k: 25,
            },
            risk_aversion: 4.0,
            regularization_l2: 0.05,
            turnover_l1: 0.002,
            turnover_l2: 0.01,
            max_group_weight: Some(0.30),
            group_ids: Some(&groups),
            styles: Some(&styles),
            n_styles: 2,
            style_bounds: Some(&style_bounds),
            solver_tol: 1e-9,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        let sol_lo_dense = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb_lo,
            ub: &ub_lo,
            covariance: ResearchQpCovariance::Dense(&dense),
            risk_aversion: 4.0,
            regularization_l2: 0.05,
            turnover_l1: 0.002,
            turnover_l2: 0.01,
            max_group_weight: Some(0.30),
            group_ids: Some(&groups),
            styles: Some(&styles),
            n_styles: 2,
            style_bounds: Some(&style_bounds),
            solver_tol: 1e-9,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        let max_diff_lo = sol_lo_lr
            .weights
            .iter()
            .zip(&sol_lo_dense.weights)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff_lo <= 1e-7,
            "LongOnly LowRank vs Dense QP weight diff {max_diff_lo} > 1e-7"
        );

        // (b) Active risk around benchmark + group_neutral + max_active_weight
        let sol_act_lr = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb_lo,
            ub: &ub_lo,
            covariance: ResearchQpCovariance::LowRank {
                diag: &diag,
                factors_k_by_n: &factors,
                k: 25,
            },
            risk_aversion: 5.0,
            regularization_l2: 0.02,
            group_ids: Some(&groups),
            group_neutral: true,
            benchmark_weights: Some(&wb),
            active_risk: true,
            max_active_weight: Some(0.025),
            solver_tol: 1e-9,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        let sol_act_dense = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb_lo,
            ub: &ub_lo,
            covariance: ResearchQpCovariance::Dense(&dense),
            risk_aversion: 5.0,
            regularization_l2: 0.02,
            group_ids: Some(&groups),
            group_neutral: true,
            benchmark_weights: Some(&wb),
            active_risk: true,
            max_active_weight: Some(0.025),
            solver_tol: 1e-9,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        let max_diff_act = sol_act_lr
            .weights
            .iter()
            .zip(&sol_act_dense.weights)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff_act <= 1e-7,
            "ActiveRisk LowRank vs Dense QP weight diff {max_diff_act} > 1e-7"
        );

        // (c) MarketNeutral + gross_limit + style_neutral
        let zeros = vec![0.0_f64; 120];
        let sol_mn_lr = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::MarketNeutral,
            alpha: &alpha,
            h_prev: &zeros,
            lb: &lb_mn,
            ub: &ub_mn,
            covariance: ResearchQpCovariance::LowRank {
                diag: &diag,
                factors_k_by_n: &factors,
                k: 25,
            },
            risk_aversion: 3.0,
            regularization_l2: 0.05,
            target_sum: 0.0,
            gross_limit: Some(1.0),
            styles: Some(&styles),
            n_styles: 2,
            style_neutral: true,
            solver_tol: 1e-9,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        let sol_mn_dense = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::MarketNeutral,
            alpha: &alpha,
            h_prev: &zeros,
            lb: &lb_mn,
            ub: &ub_mn,
            covariance: ResearchQpCovariance::Dense(&dense),
            risk_aversion: 3.0,
            regularization_l2: 0.05,
            target_sum: 0.0,
            gross_limit: Some(1.0),
            styles: Some(&styles),
            n_styles: 2,
            style_neutral: true,
            solver_tol: 1e-9,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        let max_diff_mn = sol_mn_lr
            .weights
            .iter()
            .zip(&sol_mn_dense.weights)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff_mn <= 1e-7,
            "MarketNeutral LowRank vs Dense QP weight diff {max_diff_mn} > 1e-7"
        );

        // 2. Small-N fallback (N=20, K=15 -> 2*K >= N) + active_risk
        let (a_s, hp_s, d_s, f_s, dense_s, _, _, wb_s) = build_problem_data(20, 15, 0x6B_0002);
        let lb_s = vec![0.0_f64; 20];
        let ub_s = vec![0.20_f64; 20];
        let sol_s_lr = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &a_s,
            h_prev: &hp_s,
            lb: &lb_s,
            ub: &ub_s,
            covariance: ResearchQpCovariance::LowRank {
                diag: &d_s,
                factors_k_by_n: &f_s,
                k: 15,
            },
            risk_aversion: 2.0,
            regularization_l2: 0.05,
            benchmark_weights: Some(&wb_s),
            active_risk: true,
            solver_tol: 1e-9,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        let sol_s_dense = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &a_s,
            h_prev: &hp_s,
            lb: &lb_s,
            ub: &ub_s,
            covariance: ResearchQpCovariance::Dense(&dense_s),
            risk_aversion: 2.0,
            regularization_l2: 0.05,
            benchmark_weights: Some(&wb_s),
            active_risk: true,
            solver_tol: 1e-9,
            ..ResearchQpProblem::default()
        })
        .unwrap();
        let max_diff_s = sol_s_lr
            .weights
            .iter()
            .zip(&sol_s_dense.weights)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff_s <= 1e-7,
            "Small-N LowRank fallback vs Dense QP weight diff {max_diff_s} > 1e-7"
        );
    }
}
