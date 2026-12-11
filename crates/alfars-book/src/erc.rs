//! Convex Equal Risk Contribution (ERC) and Risk Budgeting solver (AF-127).
//!
//! Solves the Spinu (2013) strictly convex formulation over `y > 0`:
//! ```text
//! min_{y > 0}  0.5 * y^T Sigma y - sum_i b_i * ln(y_i)
//! ```
//! via damped Newton with Armijo backtracking line search and Cholesky Hessian solve,
//! with automatic fallback to Roncalli (2013) Cyclical Coordinate Descent (CCD) if
//! the Hessian is ill-conditioned or Newton fails to converge.
//!
//! The optimal normalized portfolio weights `w_i = target_sum * y_i / sum(y)` satisfy
//! exact relative risk contributions `RC_i / sigma_p = w_i (Sigma w)_i / (w^T Sigma w) = b_i`.

use alfars_risk::{portfolio_variance, portfolio_vol, risk_contributions};
use nalgebra::{DMatrix, DVector};

use crate::error::FeasibilityError;

/// Solution and diagnostics for a convex Risk Budgeting / ERC solve.
#[derive(Debug, Clone, PartialEq)]
pub struct RiskBudgetSolution {
    /// Optimal non-negative portfolio weights summing to `target_sum` (length `n`).
    pub weights: Vec<f64>,
    /// Fractional risk contribution `RC_i / sigma_p = w_i (Sigma w)_i / (w^T Sigma w)` (length `n`).
    pub risk_contributions: Vec<f64>,
    /// Portfolio volatility `sqrt(w^T Sigma w)`.
    pub portfolio_vol: f64,
    /// Maximum absolute budget error `max_{i in active} |RC_i / sigma_p - b_norm_i|`.
    pub max_budget_error: f64,
    /// Total Newton + CCD iterations executed.
    pub iterations: usize,
    /// Whether `max_budget_error <= tol` was achieved.
    pub converged: bool,
    /// Solver method used (`"spinu_newton"`, `"roncalli_ccd"`, `"closed_form"`, etc.).
    pub method: String,
}

fn matvec(s: &[f64], m: usize, y: &[f64], out: &mut [f64]) {
    if m == 0 {
        return;
    }
    for (row, dst) in s.chunks_exact(m).zip(out.iter_mut()) {
        *dst = row.iter().zip(y).map(|(&a, &b)| a * b).sum();
    }
}

fn spinu_objective(s: &[f64], m: usize, b: &[f64], y: &[f64], sy: &mut [f64]) -> Option<f64> {
    if y.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return None;
    }
    matvec(s, m, y, sy);
    let mut quad = 0.0_f64;
    let mut log_term = 0.0_f64;
    for ((&yi, &syi), &bi) in y.iter().zip(sy.iter()).zip(b.iter()).take(m) {
        quad += yi * syi;
        log_term += bi * yi.ln();
    }
    let val = 0.5 * quad - log_term;
    val.is_finite().then_some(val)
}

fn budget_error(y: &[f64], sy: &[f64], b: &[f64]) -> f64 {
    let y_sy: f64 = y.iter().zip(sy).map(|(yi, syi)| yi * syi).sum();
    if !y_sy.is_finite() || y_sy <= 0.0 {
        return f64::INFINITY;
    }
    let mut max_err = 0.0_f64;
    for ((&yi, &syi), &bi) in y.iter().zip(sy.iter()).zip(b.iter()) {
        let rc = (yi * syi) / y_sy;
        max_err = max_err.max((rc - bi).abs());
    }
    max_err
}

/// Solve the convex risk budgeting problem using Spinu (2013) damped Newton with
/// Roncalli (2013) cyclical coordinate descent fallback.
///
/// Assets with `budgets[i] <= 0.0` or `!budgets[i].is_finite()` are excluded
/// (`w[i] = 0.0`) and the remaining positive budgets are renormalized to sum to 1.
pub fn solve_risk_budget(
    cov: &[f64],
    n: usize,
    budgets: &[f64],
    target_sum: f64,
    tol: f64,
    max_iter: usize,
) -> Result<RiskBudgetSolution, FeasibilityError> {
    if n == 0 {
        return Ok(RiskBudgetSolution {
            weights: Vec::new(),
            risk_contributions: Vec::new(),
            portfolio_vol: 0.0,
            max_budget_error: 0.0,
            iterations: 0,
            converged: true,
            method: "empty".into(),
        });
    }
    let expected_cov = n
        .checked_mul(n)
        .ok_or_else(|| FeasibilityError::Declaration {
            reason: "ERC covariance dimension overflow".into(),
        })?;
    if cov.len() != expected_cov {
        return Err(FeasibilityError::Declaration {
            reason: format!(
                "ERC covariance length {} != n*n ({expected_cov})",
                cov.len()
            ),
        });
    }
    if budgets.len() != n {
        return Err(FeasibilityError::Declaration {
            reason: format!("ERC budgets length {} != n ({n})", budgets.len()),
        });
    }
    if !target_sum.is_finite() || target_sum < 0.0 {
        return Err(FeasibilityError::Declaration {
            reason: format!("ERC target_sum must be finite and >= 0, got {target_sum}"),
        });
    }
    if !tol.is_finite() || tol <= 0.0 || max_iter == 0 {
        return Err(FeasibilityError::Declaration {
            reason: "ERC tol must be > 0 and max_iter > 0".into(),
        });
    }

    if target_sum == 0.0 {
        return Ok(RiskBudgetSolution {
            weights: vec![0.0; n],
            risk_contributions: vec![0.0; n],
            portfolio_vol: 0.0,
            max_budget_error: 0.0,
            iterations: 0,
            converged: true,
            method: "zero_target".into(),
        });
    }

    // Exclude zero, negative, or non-finite budgets.
    let active: Vec<(usize, f64)> = budgets
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, v)| v.is_finite() && v > 0.0)
        .collect();
    if active.is_empty() {
        return Err(FeasibilityError::Declaration {
            reason: "ERC requires at least one finite positive risk budget".into(),
        });
    }

    let m = active.len();
    let mut s = vec![0.0_f64; m * m];
    for (a, &(orig_a, _)) in active.iter().enumerate() {
        let diag = cov.get(orig_a * n + orig_a).copied().unwrap_or(f64::NAN);
        if !diag.is_finite() || diag <= 0.0 {
            return Err(FeasibilityError::InfeasibleSet {
                reason: format!(
                    "ERC active asset {orig_a} has non-positive or non-finite variance {diag}"
                ),
            });
        }
        if let Some(slot) = s.get_mut(a * m + a) {
            *slot = diag;
        }
        if let Some(rest) = active.get(a + 1..) {
            for (off, &(orig_b, _)) in rest.iter().enumerate() {
                let b_idx = a + 1 + off;
                let v1 = cov.get(orig_a * n + orig_b).copied().unwrap_or(f64::NAN);
                let v2 = cov.get(orig_b * n + orig_a).copied().unwrap_or(f64::NAN);
                if !v1.is_finite() || !v2.is_finite() {
                    return Err(FeasibilityError::Declaration {
                        reason: format!("ERC covariance entry ({orig_a}, {orig_b}) is non-finite"),
                    });
                }
                let sym = 0.5 * (v1 + v2);
                if let Some(slot) = s.get_mut(a * m + b_idx) {
                    *slot = sym;
                }
                if let Some(slot) = s.get_mut(b_idx * m + a) {
                    *slot = sym;
                }
            }
        }
    }

    let b_sum: f64 = active.iter().map(|&(_, bv)| bv).sum();
    if !b_sum.is_finite() || b_sum <= 0.0 {
        return Err(FeasibilityError::Declaration {
            reason: "ERC positive budget sum is not finite positive".into(),
        });
    }
    let b: Vec<f64> = active.iter().map(|&(_, bv)| bv / b_sum).collect();

    // Trivial single active asset closed form.
    if m == 1 {
        let mut weights = vec![0.0; n];
        let mut rc = vec![0.0; n];
        if let Some(&(orig_idx, _)) = active.first() {
            if let Some(w_slot) = weights.get_mut(orig_idx) {
                *w_slot = target_sum;
            }
            if let Some(rc_slot) = rc.get_mut(orig_idx) {
                *rc_slot = 1.0;
            }
        }
        let s0 = s.first().copied().unwrap_or(0.0);
        return Ok(RiskBudgetSolution {
            weights,
            risk_contributions: rc,
            portfolio_vol: target_sum * s0.sqrt(),
            max_budget_error: 0.0,
            iterations: 0,
            converged: true,
            method: "closed_form".into(),
        });
    }

    // Initialization: exact closed-form for diagonal covariance, normalized to y^T S y = 1.
    let mut y: Vec<f64> = b
        .iter()
        .enumerate()
        .map(|(i, &bi)| {
            let diag = s.get(i * m + i).copied().unwrap_or(1.0);
            (bi / diag).sqrt()
        })
        .collect();
    let init_quad = portfolio_variance(&s, &y).unwrap_or(0.0);
    let mut sy = vec![0.0_f64; m];
    matvec(&s, m, &y, &mut sy);
    if init_quad.is_finite() && init_quad > 0.0 {
        let inv_vol = 1.0 / init_quad.sqrt();
        for yi in &mut y {
            *yi *= inv_vol;
        }
        for syi in &mut sy {
            *syi *= inv_vol;
        }
    }

    // Phase 1: Spinu (2013) damped Newton with Cholesky solve and Armijo backtracking.
    let mut total_iters = 0usize;
    let mut converged = false;
    let mut newton_failed = false;
    let mut y_trial = vec![0.0_f64; m];
    let mut sy_trial = vec![0.0_f64; m];

    for iter in 0..max_iter {
        let err = budget_error(&y, &sy, &b);
        let grad_max = sy
            .iter()
            .zip(&b)
            .zip(&y)
            .map(|((&syi, &bi), &yi)| (syi - bi / yi).abs())
            .fold(0.0_f64, f64::max);
        if err <= tol && grad_max <= tol.max(1e-9) {
            converged = true;
            total_iters = iter;
            break;
        }

        // Build Hessian H = S + diag(b_i / y_i^2) and rhs = -g = b / y - S y.
        let mut h_data = s.clone();
        let mut neg_g = Vec::with_capacity(m);
        for (i, ((&bi, &yi), &syi)) in b.iter().zip(&y).zip(&sy).enumerate() {
            if let Some(diag) = h_data.get_mut(i * m + i) {
                *diag += bi / (yi * yi);
            }
            neg_g.push(bi / yi - syi);
        }
        let h_mat = DMatrix::from_row_slice(m, m, &h_data);
        let Some(chol) = h_mat.cholesky() else {
            newton_failed = true;
            total_iters = iter;
            break;
        };
        let rhs = DVector::from_column_slice(&neg_g);
        let dy = chol.solve(&rhs);
        if dy.iter().any(|v| !v.is_finite()) {
            newton_failed = true;
            total_iters = iter;
            break;
        }

        // Directional derivative g^T dy = -neg_g^T dy (must be < 0).
        let g_dot_dy: f64 = neg_g.iter().zip(dy.iter()).map(|(ng, d)| -ng * d).sum();
        if !g_dot_dy.is_finite() || g_dot_dy >= 0.0 {
            newton_failed = true;
            total_iters = iter;
            break;
        }

        // Current objective value.
        let Some(f_cur) = spinu_objective(&s, m, &b, &y, &mut sy_trial) else {
            newton_failed = true;
            total_iters = iter;
            break;
        };

        // Maintain strict positivity y + alpha * dy > 0.
        let mut alpha = 1.0_f64;
        for (&yi, &dyi) in y.iter().zip(dy.iter()) {
            if dyi < 0.0 {
                let max_step = 0.99 * (-yi / dyi);
                if max_step < alpha {
                    alpha = max_step;
                }
            }
        }

        // Armijo backtracking line search.
        let mut accepted = false;
        for _ in 0..50 {
            for ((dst, &yi), &dyi) in y_trial.iter_mut().zip(&y).zip(dy.iter()) {
                *dst = yi + alpha * dyi;
            }
            if let Some(f_new) = spinu_objective(&s, m, &b, &y_trial, &mut sy_trial)
                && f_new <= f_cur + 1e-4 * alpha * g_dot_dy
            {
                y.copy_from_slice(&y_trial);
                sy.copy_from_slice(&sy_trial);
                accepted = true;
                break;
            }
            alpha *= 0.5;
            if alpha < 1e-16 {
                break;
            }
        }
        total_iters = iter + 1;
        if !accepted {
            newton_failed = true;
            break;
        }
    }

    // Final convergence check right after last Newton step.
    if !converged && !newton_failed {
        let err = budget_error(&y, &sy, &b);
        if err <= tol {
            converged = true;
        }
    }

    let mut method = "spinu_newton";

    // Phase 2: Roncalli (2013) Cyclical Coordinate Descent fallback when Newton fails
    // (e.g. ill-conditioned or mildly non-PSD Hessian) or did not finish converging.
    if !converged {
        method = "roncalli_ccd";
        let ccd_iters = max_iter.max(500);
        // Ensure strictly positive finite starting vector.
        if y.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            for (i, (yi, &bi)) in y.iter_mut().zip(&b).enumerate() {
                if let Some(&diag) = s.get(i * m + i) {
                    *yi = (bi / diag).sqrt();
                }
            }
        }
        matvec(&s, m, &y, &mut sy);
        for _ in 0..ccd_iters {
            total_iters += 1;
            for i in 0..m {
                let Some(&a_i) = s.get(i * m + i) else {
                    continue;
                };
                let Some(&sy_i) = sy.get(i) else {
                    continue;
                };
                let Some(&y_i) = y.get(i) else {
                    continue;
                };
                let Some(&b_i) = b.get(i) else {
                    continue;
                };
                let c_i = sy_i - a_i * y_i;
                let disc = (c_i * c_i + 4.0 * a_i * b_i).max(0.0).sqrt();
                let y_new = if c_i >= 0.0 {
                    (2.0 * b_i) / (c_i + disc)
                } else {
                    (-c_i + disc) / (2.0 * a_i)
                };
                if y_new.is_finite() && y_new > 0.0 {
                    let delta = y_new - y_i;
                    if let Some(y_slot) = y.get_mut(i) {
                        *y_slot = y_new;
                    }
                    for (j, sy_j) in sy.iter_mut().enumerate() {
                        if let Some(&s_ji) = s.get(j * m + i) {
                            *sy_j += s_ji * delta;
                        }
                    }
                }
            }
            // Refresh sy periodically to prevent incremental floating-point drift.
            if total_iters.is_multiple_of(25) {
                matvec(&s, m, &y, &mut sy);
            }
            if budget_error(&y, &sy, &b) <= tol {
                converged = true;
                break;
            }
        }
        matvec(&s, m, &y, &mut sy);
    }

    let y_sum: f64 = y.iter().sum();
    if !y_sum.is_finite() || y_sum <= 0.0 {
        return Err(FeasibilityError::InfeasibleSet {
            reason: "ERC solver produced non-positive or non-finite weight sum".into(),
        });
    }

    let mut weights = vec![0.0_f64; n];
    let mut w_active = Vec::with_capacity(m);
    for (&(orig_idx, _), &yk) in active.iter().zip(&y) {
        let w = (target_sum * yk / y_sum).max(0.0);
        if let Some(w_slot) = weights.get_mut(orig_idx) {
            *w_slot = w;
        }
        w_active.push(w);
    }

    let port_var =
        portfolio_variance(&s, &w_active).map_err(|e| FeasibilityError::InfeasibleSet {
            reason: format!("ERC portfolio variance failed: {e}"),
        })?;
    if !port_var.is_finite() || port_var <= 0.0 {
        return Err(FeasibilityError::InfeasibleSet {
            reason: format!("ERC portfolio variance is non-positive ({port_var})"),
        });
    }
    let portfolio_vol =
        portfolio_vol(&s, &w_active).map_err(|e| FeasibilityError::InfeasibleSet {
            reason: format!("ERC portfolio volatility failed: {e}"),
        })?;
    let active_rc =
        risk_contributions(&s, &w_active).map_err(|e| FeasibilityError::InfeasibleSet {
            reason: format!("ERC risk contributions failed: {e}"),
        })?;
    let mut risk_contributions = vec![0.0_f64; n];
    let mut max_budget_error = 0.0_f64;
    for ((&(orig_idx, _), &rc_share), &bk) in active.iter().zip(&active_rc).zip(&b) {
        if let Some(rc_slot) = risk_contributions.get_mut(orig_idx) {
            *rc_slot = rc_share;
        }
        max_budget_error = max_budget_error.max((rc_share - bk).abs());
    }
    if max_budget_error <= tol {
        converged = true;
    }

    Ok(RiskBudgetSolution {
        weights,
        risk_contributions,
        portfolio_vol,
        max_budget_error,
        iterations: total_iters,
        converged,
        method: method.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_correlated_cov(n: usize) -> Vec<f64> {
        // Construct strictly PD realistic covariance: Sigma = F F^T + diag(d)
        let mut cov = vec![0.0_f64; n * n];
        for i in 0..n {
            let vol_i = 0.12 + 0.02 * ((i % 5) as f64);
            let beta_i = 0.5 + 0.1 * ((i % 4) as f64);
            let sec_i = if i % 2 == 0 { 0.3 } else { -0.2 };
            for j in 0..n {
                let vol_j = 0.12 + 0.02 * ((j % 5) as f64);
                let beta_j = 0.5 + 0.1 * ((j % 4) as f64);
                let sec_j = if j % 2 == 0 { 0.3 } else { -0.2 };
                let mut val = vol_i * vol_j * (0.4 * beta_i * beta_j + 0.2 * sec_i * sec_j);
                if i == j {
                    val += vol_i * vol_i * 0.5;
                }
                cov[i * n + j] = val;
            }
        }
        cov
    }

    #[test]
    fn erc_diagonal_matches_analytical_closed_form() {
        let sigmas = [0.10, 0.20, 0.40, 0.15];
        let budgets = [0.40, 0.30, 0.20, 0.10];
        let n = sigmas.len();
        let mut cov = vec![0.0; n * n];
        for i in 0..n {
            cov[i * n + i] = sigmas[i] * sigmas[i];
        }
        let target_sum = 1.0;
        let sol = solve_risk_budget(&cov, n, &budgets, target_sum, 1e-10, 100).unwrap();
        assert!(sol.converged);
        assert!(sol.max_budget_error < 1e-10);

        // Closed form: w_i proportional to sqrt(b_i) / sigma_i
        let raw: Vec<f64> = budgets
            .iter()
            .zip(&sigmas)
            .map(|(b, s)| b.sqrt() / s)
            .collect();
        let raw_sum: f64 = raw.iter().sum();
        for i in 0..n {
            let expected = target_sum * raw[i] / raw_sum;
            assert!(
                (sol.weights[i] - expected).abs() < 1e-8,
                "asset {i}: got {}, expected {expected}",
                sol.weights[i]
            );
            assert!(sol.weights[i] >= 0.0);
        }
        let w_sum: f64 = sol.weights.iter().sum();
        assert!((w_sum - target_sum).abs() < 1e-12);
    }

    #[test]
    fn erc_correlated_3_to_20_assets_equal_risk_contribution() {
        for n in [3usize, 5, 10, 20] {
            let cov = make_correlated_cov(n);
            let budgets = vec![1.0 / (n as f64); n];
            let target_sum = 0.85;
            let sol = solve_risk_budget(&cov, n, &budgets, target_sum, 1e-9, 100).unwrap();
            assert!(sol.converged, "n={n} did not converge");
            assert!(
                sol.max_budget_error < 1e-7,
                "n={n}: max_budget_error={}",
                sol.max_budget_error
            );
            let sum_w: f64 = sol.weights.iter().sum();
            assert!((sum_w - target_sum).abs() < 1e-12);
            for (i, &w) in sol.weights.iter().enumerate() {
                assert!(w >= 0.0, "n={n} asset {i}: negative weight {w}");
            }
            for (i, &rc) in sol.risk_contributions.iter().enumerate() {
                assert!(
                    (rc - 1.0 / (n as f64)).abs() < 1e-7,
                    "n={n} asset {i}: rc={rc}"
                );
            }
        }
    }

    #[test]
    fn erc_asymmetric_risk_budgets_exact() {
        let cov = make_correlated_cov(3);
        let budgets = [0.5, 0.3, 0.2];
        let sol = solve_risk_budget(&cov, 3, &budgets, 1.0, 1e-10, 100).unwrap();
        assert!(sol.converged);
        assert!(sol.max_budget_error < 1e-7);
        for i in 0..3 {
            assert!(
                (sol.risk_contributions[i] - budgets[i]).abs() < 1e-7,
                "asset {i}: rc={}, expected {}",
                sol.risk_contributions[i],
                budgets[i]
            );
        }
        assert!((sol.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(sol.weights.iter().all(|&w| w >= 0.0));
    }

    #[test]
    fn erc_zero_and_nan_budget_exclusion() {
        let cov = make_correlated_cov(5);
        // Assets 1, 2, 4 excluded (0.0, NaN, negative); active assets 0 and 3 get 0.6 / 0.4 -> 0.6, 0.4
        let budgets = [0.6, 0.0, f64::NAN, 0.4, -0.2];
        let sol = solve_risk_budget(&cov, 5, &budgets, 1.0, 1e-10, 100).unwrap();
        assert!(sol.converged);
        assert_eq!(sol.weights[1], 0.0);
        assert_eq!(sol.weights[2], 0.0);
        assert_eq!(sol.weights[4], 0.0);
        assert_eq!(sol.risk_contributions[1], 0.0);
        assert_eq!(sol.risk_contributions[2], 0.0);
        assert_eq!(sol.risk_contributions[4], 0.0);
        assert!((sol.risk_contributions[0] - 0.6).abs() < 1e-7);
        assert!((sol.risk_contributions[3] - 0.4).abs() < 1e-7);
        assert!((sol.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn erc_ill_conditioned_triggers_ccd_fallback_and_converges() {
        // Nearly collinear assets (corr = 0.9999999) + tiny perturbation
        let cov = vec![
            0.04,
            0.039999996,
            0.01,
            0.039999996,
            0.04,
            0.01,
            0.01,
            0.01,
            0.09,
        ];
        let budgets = [0.3, 0.5, 0.2];
        let sol = solve_risk_budget(&cov, 3, &budgets, 1.0, 1e-8, 50).unwrap();
        assert!(sol.converged);
        assert!(sol.max_budget_error < 1e-7);
        assert!((sol.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(sol.weights.iter().all(|&w| w >= 0.0));
    }
}
