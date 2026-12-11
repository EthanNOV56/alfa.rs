//! Portfolio optimization solver kernels: mean-variance PGD, MaxSharpe lambda
//! grid, RiskParity CCD, Black-Litterman, and MaxDiversification PGD.

use crate::book::{ConstraintViolation, SolveStatus};
use crate::constraints::{ConstraintSource, OptimizerConstraints};
use crate::error::FeasibilityError;
use crate::numerics::{CovTreatment, SolverDecl, safe_clamp};
use crate::objective::{ObjectiveForm, ObjectiveFunction, ObjectiveParamKey};
use alfars_risk::CovarianceView;
use ndarray::Array2;
use std::collections::HashMap;

pub struct SolveOutcome {
    pub weights: Vec<f64>,
    pub status: SolveStatus,
    pub violations: Vec<ConstraintViolation>,
    pub condition_number: Option<f64>,
}

fn param(params: &[crate::objective::ObjectiveParam], key: ObjectiveParamKey) -> f64 {
    params
        .iter()
        .find(|p| p.key == key)
        .map(|p| p.value)
        .unwrap_or(match key {
            ObjectiveParamKey::RiskAversion => 1.0,
            ObjectiveParamKey::CostPenalty => 0.0,
            ObjectiveParamKey::TurnoverPenalty => 0.0,
            ObjectiveParamKey::Tau => 0.05,
            ObjectiveParamKey::Delta => 2.5,
            ObjectiveParamKey::ViewConfidence => 1.0,
        })
}

pub fn condition_number(mat: &Array2<f64>) -> Option<f64> {
    let n = mat.nrows();
    if n == 0 {
        return None;
    }
    let (s, _) = mat.clone().into_raw_vec_and_offset();
    let m = nalgebra::DMatrix::from_vec(n, n, s);
    let eigen = nalgebra::linalg::SymmetricEigen::new(m);
    let max_abs = eigen
        .eigenvalues
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    let min_abs = eigen
        .eigenvalues
        .iter()
        .map(|v| v.abs())
        .fold(f64::INFINITY, f64::min);
    if min_abs < 1e-300 || max_abs <= 0.0 {
        None
    } else {
        Some(max_abs / min_abs)
    }
}

/// Exact Euclidean projection onto the box-constrained hyperplane
/// `{x : lb <= x_i <= ub, sum_i x_i == target}`.
///
/// Minimizes `0.5 * ||x - w||_2^2` via KKT optimality:
/// `x_i(theta) = clamp(w_i - theta, lb, ub)` where `f(theta) = sum_i x_i(theta) == target`.
fn project_box_hyperplane(w: &mut [f64], lb: f64, ub: f64, target: f64) {
    if w.is_empty() {
        return;
    }
    if lb >= ub {
        for x in w.iter_mut() {
            *x = lb;
        }
        return;
    }
    let n = w.len() as f64;
    if lb.is_finite() && target <= n * lb {
        for x in w.iter_mut() {
            *x = lb;
        }
        return;
    }
    if ub.is_finite() && target >= n * ub {
        for x in w.iter_mut() {
            *x = ub;
        }
        return;
    }
    if !target.is_finite() || w.iter().any(|x| !x.is_finite()) {
        for x in w.iter_mut() {
            *x = safe_clamp(*x, lb, ub);
        }
        return;
    }
    if lb == f64::NEG_INFINITY && ub == f64::INFINITY {
        let sum: f64 = w.iter().sum();
        let shift = (sum - target) / n;
        for x in w.iter_mut() {
            *x -= shift;
        }
        return;
    }

    let mut w_min = f64::INFINITY;
    let mut w_max = f64::NEG_INFINITY;
    for &x in w.iter() {
        if x < w_min {
            w_min = x;
        }
        if x > w_max {
            w_max = x;
        }
    }
    if !w_min.is_finite() || !w_max.is_finite() {
        for x in w.iter_mut() {
            *x = safe_clamp(*x, lb, ub);
        }
        return;
    }

    let eval = |theta: f64| -> f64 { w.iter().map(|&x| safe_clamp(x - theta, lb, ub)).sum() };

    let mut lo = if ub.is_finite() {
        w_min - ub
    } else {
        w_min - target / n - 1.0
    };
    let mut hi = if lb.is_finite() {
        w_max - lb
    } else {
        w_max - target / n + 1.0
    };

    let mut step = (hi - lo).abs().max(1.0);
    for _ in 0..100 {
        if eval(lo) >= target {
            break;
        }
        lo -= step;
        step *= 2.0;
    }
    let mut step = (hi - lo).abs().max(1.0);
    for _ in 0..100 {
        if eval(hi) <= target {
            break;
        }
        hi += step;
        step *= 2.0;
    }

    let mut theta = lo + 0.5 * (hi - lo);
    for _ in 0..100 {
        let mid = lo + 0.5 * (hi - lo);
        let val = eval(mid);
        theta = mid;
        if (val - target).abs() <= 1e-14 || (hi - lo) <= 1e-15 * (1.0 + lo.abs() + hi.abs()) {
            break;
        }
        if val > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    for x in w.iter_mut() {
        *x = safe_clamp(*x - theta, lb, ub);
    }
}

fn project(w: &mut [f64], cons: &OptimizerConstraints) {
    let mut lb = cons.min_position.unwrap_or(f64::NEG_INFINITY);
    if cons.long_only {
        lb = lb.max(0.0);
    }
    let ub = cons.max_position.unwrap_or(f64::INFINITY);
    let sum_target = if cons.market_neutral {
        Some(0.0)
    } else if cons.full_investment {
        Some(1.0)
    } else {
        None
    };
    if let Some(target) = sum_target {
        project_box_hyperplane(w, lb, ub, target);
    } else {
        for x in w.iter_mut() {
            *x = safe_clamp(*x, lb, ub);
        }
    }
}

pub fn check_violations(
    w: &[f64],
    prev: &[f64],
    cons: &OptimizerConstraints,
    assets: &[alfars_core::ids::InstrumentId],
    tol: f64,
) -> Vec<ConstraintViolation> {
    let mut out = Vec::new();
    // cr-047: built-in constraints have no external declaration source (formal channel follows the global-seam CR; transfer registered,
    // no silence (transfer registered).
    let dummy = ConstraintSource {
        name: "synthetic".into(),
        declaration: alfars_risk::legacy::book_compat::ConstraintDeclId::new(0),
        version: "0".into(),
    };
    if cons.long_only {
        for (i, x) in w.iter().enumerate() {
            if *x < -1e-12 {
                out.push(ConstraintViolation {
                    constraint: ConstraintSource {
                        name: format!("long_only[{i}]"),
                        ..dummy.clone()
                    },
                    amount: *x,
                    threshold: 0.0,
                });
            }
        }
    }
    if cons.full_investment {
        let sum: f64 = w.iter().sum();
        if (sum - 1.0).abs() > 1e-8 {
            out.push(ConstraintViolation {
                constraint: ConstraintSource {
                    name: "full_investment".into(),
                    ..dummy.clone()
                },
                amount: sum,
                threshold: 1.0,
            });
        }
    }
    if let Some(maxp) = cons.max_position {
        for (i, x) in w.iter().enumerate() {
            if *x > maxp + tol {
                out.push(ConstraintViolation {
                    constraint: ConstraintSource {
                        name: format!("max_position[{i}]"),
                        ..dummy.clone()
                    },
                    amount: *x,
                    threshold: maxp,
                });
            }
        }
    }
    if let Some(maxa) = cons.max_assets {
        let active = w.iter().filter(|x| x.abs() > 1e-8).count();
        if active > maxa {
            out.push(ConstraintViolation {
                constraint: ConstraintSource {
                    name: "max_assets".into(),
                    ..dummy.clone()
                },
                amount: active as f64,
                threshold: maxa as f64,
            });
        }
    }
    let index = asset_index_map(assets);
    for g in &cons.group_constraints {
        let sum: f64 = g
            .members
            .iter()
            .filter_map(|m| index.get(&m.0).copied().map(|i| w[i]))
            .sum();
        if let Some(mn) = g.min_weight
            && sum < mn - tol
        {
            out.push(ConstraintViolation {
                constraint: ConstraintSource {
                    name: format!("group_min[{}]", g.name),
                    ..dummy.clone()
                },
                amount: sum,
                threshold: mn,
            });
        }
        if let Some(mx) = g.max_weight
            && sum > mx + tol
        {
            out.push(ConstraintViolation {
                constraint: ConstraintSource {
                    name: format!("group_max[{}]", g.name),
                    ..dummy.clone()
                },
                amount: sum,
                threshold: mx,
            });
        }
    }
    if let Some(tl) = cons.turnover_limit {
        let turn: f64 = w.iter().zip(prev.iter()).map(|(a, b)| (a - b).abs()).sum();
        if turn > tl + tol {
            out.push(ConstraintViolation {
                constraint: ConstraintSource {
                    name: "turnover_limit".into(),
                    ..dummy.clone()
                },
                amount: turn,
                threshold: tl,
            });
        }
    }
    if let Some(ll) = cons.leverage_limit {
        let lev: f64 = w.iter().map(|x| x.abs()).sum();
        if lev > ll + tol {
            out.push(ConstraintViolation {
                constraint: ConstraintSource {
                    name: "leverage_limit".into(),
                    ..dummy.clone()
                },
                amount: lev,
                threshold: ll,
            });
        }
    }
    out
}

/// Asset-axis index map for group constraint members (cr-042: DEBT-041-3
/// placeholder replaced). Members resolve against the optimization axis;
/// unknown members (not in the axis) are skipped.
fn asset_index_map(assets: &[alfars_core::ids::InstrumentId]) -> HashMap<u64, usize> {
    assets.iter().enumerate().map(|(i, a)| (a.0, i)).collect()
}

pub struct MvPenalties {
    pub risk_aversion: f64,
    pub turnover_penalty: f64,
    pub cost_penalty: f64,
}

fn solve_mv(
    mu: &[f64],
    sigma: &Array2<f64>,
    prev: &[f64],
    cons: &OptimizerConstraints,
    decl: &SolverDecl,
    p: &MvPenalties,
) -> Vec<f64> {
    let n = mu.len();
    let mut w = prev.to_vec();
    if w.len() != n || w.iter().all(|x| *x == 0.0) {
        w = vec![1.0 / n as f64; n];
    }
    let trace = sigma.diag().iter().map(|x| x.abs()).sum::<f64>() / n as f64;
    let eta = 1.0 / (trace + 2.0 * p.turnover_penalty + 2.0 * decl.regularization.l2 + 1e-9);
    for _ in 0..decl.max_iterations {
        let mut sigma_w = vec![0.0; n];
        for i in 0..n {
            for j in 0..n {
                sigma_w[i] += sigma[[i, j]] * w[j];
            }
        }
        let mut grad = vec![0.0; n];
        for i in 0..n {
            grad[i] = sigma_w[i] - p.risk_aversion * mu[i]
                + 2.0 * p.turnover_penalty * (w[i] - prev[i])
                + p.cost_penalty * (w[i] - prev[i]).signum()
                + decl.regularization.l1 * w[i].signum()
                + 2.0 * decl.regularization.l2 * w[i];
        }
        let mut w_new = vec![0.0; n];
        for i in 0..n {
            w_new[i] = w[i] - eta * grad[i];
        }
        project(&mut w_new, cons);
        let max_delta = w
            .iter()
            .zip(w_new.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        w = w_new;
        if max_delta < decl.tolerance {
            break;
        }
    }
    w
}

fn solve_risk_parity_ccd(
    sigma: &Array2<f64>,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, FeasibilityError> {
    let n = sigma.nrows();
    if n < 2 {
        return Err(FeasibilityError::InfeasibleSet {
            reason: "RiskParity requires at least 2 assets".into(),
        });
    }
    let (s, _) = sigma.clone().into_raw_vec_and_offset();
    let sm = nalgebra::DMatrix::from_vec(n, n, s);
    let mut w = nalgebra::DVector::from_element(n, 1.0 / n as f64);
    for _ in 0..max_iter {
        let sigma_w = &sm * &w;
        let port_var = w.dot(&sigma_w);
        if port_var.abs() < 1e-12 {
            break;
        }
        let target_risk = port_var / n as f64;
        let mut w_new = w.clone();
        let mut max_delta = 0.0_f64;
        for i in 0..n {
            let grad_i = sigma_w[i];
            if grad_i.abs() < 1e-12 {
                continue;
            }
            w_new[i] = (target_risk / grad_i).sqrt();
            max_delta = max_delta.max((w_new[i] - w[i]).abs());
        }
        w = w_new;
        let s_sum: f64 = w.sum();
        if s_sum > 1e-12 {
            w /= s_sum;
        }
        if max_delta < tol {
            break;
        }
    }
    Ok(w.as_slice().to_vec())
}

fn solve_max_div(
    sigma: &Array2<f64>,
    cons: &OptimizerConstraints,
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    let n = sigma.nrows();
    let vols: Vec<f64> = sigma.diag().iter().map(|v| v.sqrt()).collect();
    let mut w = vec![1.0 / n as f64; n];
    let lr = 0.001;
    for _ in 0..max_iter {
        let mut sigma_w = vec![0.0; n];
        for i in 0..n {
            for j in 0..n {
                sigma_w[i] += sigma[[i, j]] * w[j];
            }
        }
        let port_vol: f64 = w
            .iter()
            .zip(sigma_w.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>()
            .sqrt();
        if port_vol < 1e-12 {
            break;
        }
        let vol_sum: f64 = w.iter().zip(vols.iter()).map(|(a, b)| a * b).sum();
        let dr = vol_sum / port_vol;
        let mut grad = vec![0.0; n];
        for i in 0..n {
            grad[i] = vols[i] / port_vol - sigma_w[i] * (dr / (port_vol * port_vol));
        }
        for i in 0..n {
            w[i] += lr * grad[i];
        }
        project(&mut w, cons);
        let grad_norm: f64 = grad.iter().map(|x| x * x).sum::<f64>().sqrt();
        if grad_norm < tol {
            break;
        }
    }
    w
}

/// BL posterior with explicit views (cr-042 A-12): mu = pi + τΣPᵀ(PτΣPᵀ+Ω)⁻¹(q−Pπ).
fn bl_posterior_with_views(
    pi: &[f64],
    tau: f64,
    sigma: &Array2<f64>,
    views: &crate::BlackLittermanViews,
) -> Result<Vec<f64>, FeasibilityError> {
    use nalgebra::{DMatrix, DVector};
    let n = pi.len();
    let k = views.views;
    if views.p.len() != k * n || views.q.len() != k || views.omega.len() != k * k {
        return Err(FeasibilityError::Declaration {
            reason: "BL views dimension mismatch".into(),
        });
    }
    let p = DMatrix::from_row_slice(k, n, &views.p);
    let q = DVector::from_column_slice(&views.q);
    let omega = DMatrix::from_row_slice(k, k, &views.omega);
    let sigma_flat: Vec<f64> = sigma.iter().copied().collect();
    let sigma_n = DMatrix::from_row_slice(n, n, &sigma_flat);
    let pi_v = DVector::from_column_slice(pi);
    let tau_sigma = &sigma_n * tau;
    let a = &p * &tau_sigma * p.transpose() + omega;
    let inv = a
        .try_inverse()
        .ok_or_else(|| FeasibilityError::Declaration {
            reason: "BL omega matrix singular".into(),
        })?;
    let rhs = &tau_sigma * p.transpose() * inv * (q - p * &pi_v);
    let mu = pi_v + rhs;
    Ok(mu.iter().copied().collect())
}

// cr-042: the 8 parameters are domain inputs to the internal solver entry; parameter aggregation refactor follows the T4 global-seam CR.
#[allow(clippy::too_many_arguments)]
pub fn solve(
    objective: &ObjectiveFunction,
    mu: &[f64],
    view: &CovarianceView,
    prev: &[f64],
    cons: &OptimizerConstraints,
    decl: &SolverDecl,
    assets: &[alfars_core::ids::InstrumentId],
    views: Option<&crate::BlackLittermanViews>,
    sigma_override: Option<&Array2<f64>>,
) -> Result<SolveOutcome, FeasibilityError> {
    let n = mu.len();
    let mut sigma = match sigma_override {
        Some(ov) => ov.clone(),
        None => {
            let dim = view.covariance.dim();
            Array2::from_shape_vec((dim, dim), view.covariance.as_slice().to_vec()).map_err(
                |e| FeasibilityError::Declaration {
                    reason: format!("invalid covariance shape: {e}"),
                },
            )?
        }
    };
    // CovTreatment (A-07).
    match decl.covariance_treatment {
        CovTreatment::Shrinkage { intensity } => {
            let mut s = sigma.clone();
            for i in 0..n {
                for j in 0..n {
                    if i != j {
                        s[[i, j]] *= 1.0 - intensity;
                    }
                }
            }
            sigma = s;
        }
        CovTreatment::PseudoInverse { floor } => {
            let (sv, _) = sigma.clone().into_raw_vec_and_offset();
            let sm = nalgebra::DMatrix::from_vec(n, n, sv);
            let eigen = nalgebra::linalg::SymmetricEigen::new(sm);
            let mut vals = eigen.eigenvalues;
            for v in vals.iter_mut() {
                if *v < floor {
                    *v = floor;
                }
            }
            let ev = eigen.eigenvectors;
            sigma = Array2::from_shape_fn((n, n), |(i, j)| {
                (0..n).map(|k| ev[(i, k)] * vals[k] * ev[(j, k)]).sum()
            });
        }
        CovTreatment::Shared | CovTreatment::Window { .. } => {}
    }
    let cond = condition_number(&sigma);
    let params_map: HashMap<ObjectiveParamKey, f64> =
        objective.params.iter().map(|p| (p.key, p.value)).collect();
    let _ = &params_map;
    let ra = param(&objective.params, ObjectiveParamKey::RiskAversion);
    let tp = param(&objective.params, ObjectiveParamKey::TurnoverPenalty);
    let cp = param(&objective.params, ObjectiveParamKey::CostPenalty);
    let tau = param(&objective.params, ObjectiveParamKey::Tau);
    let delta = param(&objective.params, ObjectiveParamKey::Delta);

    let weights: Vec<f64> = match objective.form {
        ObjectiveForm::MeanVariance => solve_mv(
            mu,
            &sigma,
            prev,
            cons,
            decl,
            &MvPenalties {
                risk_aversion: ra,
                turnover_penalty: tp,
                cost_penalty: cp,
            },
        ),
        ObjectiveForm::MaxSharpe => {
            let grid = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
            let mut best: Option<(f64, Vec<f64>)> = None;
            for lam in grid {
                let w = solve_mv(
                    mu,
                    &sigma,
                    prev,
                    cons,
                    decl,
                    &MvPenalties {
                        risk_aversion: lam,
                        turnover_penalty: tp,
                        cost_penalty: cp,
                    },
                );
                let vol: f64 = {
                    let mut sv = 0.0;
                    for i in 0..n {
                        for j in 0..n {
                            sv += w[i] * sigma[[i, j]] * w[j];
                        }
                    }
                    sv.sqrt()
                };
                let mu_w: f64 = w.iter().zip(mu.iter()).map(|(a, b)| a * b).sum();
                let sharpe = if vol > 1e-12 {
                    mu_w / vol
                } else {
                    f64::NEG_INFINITY
                };
                if best.as_ref().map(|(s, _)| sharpe > *s).unwrap_or(true) {
                    best = Some((sharpe, w));
                }
            }
            best.map(|(_, w)| w).unwrap_or_else(|| vec![0.0; n])
        }
        ObjectiveForm::RiskParity => solve_risk_parity_ccd(&sigma, decl.max_iterations, 1e-9)?,
        ObjectiveForm::MaxDiversification => solve_max_div(&sigma, cons, decl.max_iterations, 1e-8),
        ObjectiveForm::BlackLitterman => {
            // cr-042 A-12: views are required and dimension-validated at
            // declare_objective; the posterior uses the views (P/q/Ω).
            let bl_views = views.ok_or_else(|| FeasibilityError::Declaration {
                reason: "BlackLitterman objective requires views".into(),
            })?;
            let w_mkt = vec![1.0 / n as f64; n];
            let pi = {
                let mut sv = vec![0.0; n];
                for i in 0..n {
                    for j in 0..n {
                        sv[i] += sigma[[i, j]] * w_mkt[j];
                    }
                }
                sv.iter().map(|x| delta * x).collect::<Vec<f64>>()
            };
            let pi = bl_posterior_with_views(&pi, tau, &sigma, bl_views)?;
            solve_mv(
                &pi,
                &sigma,
                prev,
                cons,
                decl,
                &MvPenalties {
                    risk_aversion: ra,
                    turnover_penalty: tp,
                    cost_penalty: cp,
                },
            )
        }
    };

    let mut w = weights;
    // Final projection pass for hard invariants (A-04/A-09).
    project(&mut w, cons);
    let violations = check_violations(&w, prev, cons, assets, decl.tolerance);
    let status = if cond.map(|c| c > 1e12).unwrap_or(false) {
        SolveStatus::Degenerate
    } else if violations.is_empty() {
        SolveStatus::Converged
    } else {
        SolveStatus::Infeasible
    };
    if !violations.is_empty() {
        return Err(FeasibilityError::ConstraintViolation {
            violation: violations[0].clone(),
        });
    }
    Ok(SolveOutcome {
        weights: w,
        status,
        violations,
        condition_number: cond,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerics::Regularization;
    use crate::objective::{ObjectiveParam, ParamClass};
    use alfars_core::ids::InstrumentId;
    use alfars_core::time::Timestamp;
    use alfars_risk::{CovarianceMatrix, LedoitWolfDeclaration, RiskModelId};

    fn base_constraints() -> OptimizerConstraints {
        OptimizerConstraints {
            sources: Vec::new(),
            long_only: false,
            market_neutral: false,
            full_investment: false,
            leverage_limit: None,
            max_assets: None,
            min_position: None,
            max_position: None,
            group_constraints: Vec::new(),
            factor_exposure_constraints: Vec::new(),
            turnover_limit: None,
            cash_buffer: None,
            maintenance_margin: None,
        }
    }

    #[test]
    fn capped_simplex_long_only_respects_max_position_when_theta_negative() {
        let mut cons = base_constraints();
        cons.long_only = true;
        cons.full_investment = true;
        cons.max_position = Some(0.4);

        // Exact KKT projection of [0.6, 0.2, 0.0] onto {0 <= x_i <= 0.4, sum(x) = 1}:
        // theta = -0.2 -> clamp([0.8, 0.4, 0.2], 0.0, 0.4) = [0.4, 0.4, 0.2].
        let mut w = vec![0.6, 0.2, 0.0];
        project(&mut w, &cons);
        let expected = [0.4, 0.4, 0.2];
        let sum: f64 = w.iter().sum();
        assert!((sum - 1.0).abs() <= 1e-12, "sum={sum}");
        for (actual, exp) in w.iter().zip(expected.iter()) {
            assert!(
                (*actual - *exp).abs() <= 1e-12,
                "actual={actual}, expected={exp}, w={w:?}"
            );
            assert!((-1e-12..=0.4 + 1e-12).contains(actual));
        }

        // Exact KKT projection of [0.6, 0.0, 0.0] onto {0 <= x_i <= 0.4, sum(x) = 1}:
        // theta = -0.3 -> clamp([0.9, 0.3, 0.3], 0.0, 0.4) = [0.4, 0.3, 0.3].
        let mut w_sym = vec![0.6, 0.0, 0.0];
        project(&mut w_sym, &cons);
        let expected_sym = [0.4, 0.3, 0.3];
        let sum_sym: f64 = w_sym.iter().sum();
        assert!((sum_sym - 1.0).abs() <= 1e-12, "sum={sum_sym}");
        for (actual, exp) in w_sym.iter().zip(expected_sym.iter()) {
            assert!(
                (*actual - *exp).abs() <= 1e-12,
                "actual={actual}, expected={exp}, w={w_sym:?}"
            );
            assert!((-1e-12..=0.4 + 1e-12).contains(actual));
        }
    }

    #[test]
    fn capped_simplex_respects_min_and_max_position() {
        let mut cons = base_constraints();
        cons.long_only = true;
        cons.full_investment = true;
        cons.min_position = Some(0.1);
        cons.max_position = Some(0.35);

        let mut w = vec![0.9, 0.0, 0.0, 0.0];
        project(&mut w, &cons);
        let sum: f64 = w.iter().sum();
        assert!((sum - 1.0).abs() <= 1e-12, "sum={sum}");
        for &x in &w {
            assert!((0.1 - 1e-12..=0.35 + 1e-12).contains(&x), "x={x}, w={w:?}");
        }

        // Both min_position (0.1) and max_position (0.35) simultaneously active:
        // theta = 0.475 -> [0.35, 0.325, 0.225, 0.10].
        let mut w_both = vec![0.9, 0.8, 0.7, 0.0];
        project(&mut w_both, &cons);
        let expected = [0.35, 0.325, 0.225, 0.10];
        let sum_both: f64 = w_both.iter().sum();
        assert!((sum_both - 1.0).abs() <= 1e-12, "sum={sum_both}");
        for (actual, exp) in w_both.iter().zip(expected.iter()) {
            assert!(
                (*actual - *exp).abs() <= 1e-12,
                "actual={actual}, expected={exp}, w={w_both:?}"
            );
            assert!((0.1 - 1e-12..=0.35 + 1e-12).contains(actual));
        }
    }

    #[test]
    fn market_neutral_with_box_bounds_preserves_bounds_and_zero_sum() {
        let mut cons = base_constraints();
        cons.long_only = false;
        cons.market_neutral = true;
        cons.min_position = Some(-0.3);
        cons.max_position = Some(0.3);

        let mut w = vec![0.8, 0.5, -0.1, -0.1];
        project(&mut w, &cons);
        let sum: f64 = w.iter().sum();
        assert!(sum.abs() <= 1e-12, "sum={sum}, w={w:?}");
        for &x in &w {
            assert!((-0.3 - 1e-12..=0.3 + 1e-12).contains(&x), "x={x}, w={w:?}");
        }
    }

    #[test]
    fn solve_mv_with_tight_max_position_converges_without_violation() {
        let mut cons = base_constraints();
        cons.long_only = true;
        cons.full_investment = true;
        cons.max_position = Some(0.4);

        let objective = ObjectiveFunction {
            form: ObjectiveForm::MeanVariance,
            params: vec![ObjectiveParam {
                key: ObjectiveParamKey::RiskAversion,
                semantics: "risk aversion".into(),
                value: 1.0,
                range: (0.0, 10.0),
                calibration_basis: None,
                class: ParamClass::Strategy,
            }],
        };
        let decl = SolverDecl {
            tolerance: 1e-8,
            max_iterations: 500,
            covariance_treatment: CovTreatment::Shared,
            regularization: Regularization { l1: 0.0, l2: 0.0 },
        };
        let view = CovarianceView {
            model: RiskModelId::new(1),
            at: Timestamp::from_micros(0),
            covariance: CovarianceMatrix::try_new(
                3,
                vec![0.04, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.04],
            )
            .unwrap(),
            version: "v1".into(),
            asset_keys: Vec::new(),
            declaration: LedoitWolfDeclaration {
                lookback_sessions: 2,
                minimum_observations: 2,
            },
            input_fingerprint: String::new(),
            shrinkage: 0.0,
            producer_code_hash: String::new(),
        };
        let mu = [10.0, 0.1, 0.0];
        let prev = [0.0, 0.0, 0.0];
        let assets = [
            InstrumentId::new(0),
            InstrumentId::new(1),
            InstrumentId::new(2),
        ];

        let outcome = solve(
            &objective, &mu, &view, &prev, &cons, &decl, &assets, None, None,
        )
        .expect("mean-variance solve with tight max_position must converge without violation");

        assert!(
            outcome.violations.is_empty(),
            "violations={:?}",
            outcome.violations
        );
        let sum: f64 = outcome.weights.iter().sum();
        assert!((sum - 1.0).abs() <= 1e-8, "sum={sum}");
        for &x in &outcome.weights {
            assert!(
                (-1e-12..=0.4 + 1e-9).contains(&x),
                "weight out of [0, 0.4]: x={x}, weights={:?}",
                outcome.weights
            );
        }
    }
}
