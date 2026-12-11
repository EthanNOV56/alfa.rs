//! Temporary policy-quarantined legacy stateful `Optimizer`, PGD/CCD solver, and absorbed
//! `DEBT-081` constraint DTOs (ADR-013).
//!
//! Retained strictly for `alfars-lab/src/scheduler.rs::run_book` until L3 `alfars-lab`
//! migrates onto stateless core solvers (`kkt`, `qp`, `erc`).
//!
//! Known legacy limitations preserved verbatim during quarantine:
//! - `Optimizer` holds an internal `RefCell<Vec<RelaxEvent>>` (`!Sync`).
//! - `RelaxLadder` relaxes `PositionCap`, `Turnover`, and `Leverage` only;
//!   `RelaxCategory::GroupCap | RelaxCategory::FactorExposure` remain no-ops.

use std::cell::RefCell;
use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use alfars_contracts::alpha::signal::{
    MappingShape, SignConvention, Signal, SignalCtx, SignalMapping, SignalValues,
};
use alfars_core::ids::InstrumentId;
use alfars_core::time::Timestamp;
use alfars_risk::{
    CovarianceView, condition_number, marginal_risk_contribution, portfolio_variance,
    portfolio_vol, project_psd_in_place, shrink_off_diagonal,
};

use crate::book::{
    Book, BookSource, ConstraintDeclId, ConstraintSource, ConstraintViolation,
    NumericalQualityMarkers, RelaxCategory, RelaxEvent, RelaxStep, SolveStatus,
};
use crate::error::FeasibilityError;
use crate::numerics::{project_box_simplex, safe_clamp};

// ---------------------------------------------------------------------------
// Absorbed DEBT-081 Constraint DTOs (moved from alfars_risk::legacy::book_compat)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintKind {
    MaxPosition,
    MinPosition,
    MaxLeverage,
    MaxTurnover,
    CashFloor,
    MarginFloor,
    FactorExposure,
    Group,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GroupDecl {
    pub members: Vec<InstrumentId>,
    pub min_weight: Option<f64>,
    pub max_weight: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConstraintDecl {
    pub id: ConstraintDeclId,
    pub name: String,
    pub kind: ConstraintKind,
    pub target: f64,
    pub tolerance: Option<f64>,
    pub version: String,
    pub source: String,
    pub group: Option<GroupDecl>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PortfolioBudget {
    pub total: f64,
    pub allocations: Vec<(String, f64)>,
    pub leverage_limit: Option<f64>,
    pub turnover_limit: Option<f64>,
    pub version: String,
}

/// Book-local factor exposure dimension spec (replaces dummy `alfars_risk::legacy::book_compat::Exposure`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactorExposureSpec {
    pub dimension: String,
}

// ---------------------------------------------------------------------------
// Assembled Constraints
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupConstraint {
    pub name: String,
    pub members: Vec<InstrumentId>,
    pub min_weight: Option<f64>,
    pub max_weight: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactorExposureConstraint {
    pub name: String,
    pub target: f64,
    pub tolerance: f64,
    pub dimension: FactorExposureSpec,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CashBufferConstraint {
    pub cash_floor: f64,
    pub upper_idle: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaintenanceMarginConstraint {
    pub margin_floor: f64,
    pub warning_margin: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizerConstraints {
    pub sources: Vec<ConstraintSource>,
    pub long_only: bool,
    pub market_neutral: bool,
    pub full_investment: bool,
    pub leverage_limit: Option<f64>,
    pub max_assets: Option<usize>,
    pub min_position: Option<f64>,
    pub max_position: Option<f64>,
    pub group_constraints: Vec<GroupConstraint>,
    pub factor_exposure_constraints: Vec<FactorExposureConstraint>,
    pub turnover_limit: Option<f64>,
    pub cash_buffer: Option<CashBufferConstraint>,
    pub maintenance_margin: Option<MaintenanceMarginConstraint>,
}

pub fn assemble(
    declarations: &[ConstraintDecl],
    budget: &PortfolioBudget,
) -> Result<OptimizerConstraints, FeasibilityError> {
    let mut sources = Vec::new();
    let mut long_only = false;
    let mut market_neutral = false;
    let full_investment = (budget.total - 1.0).abs() < 1e-9;
    let mut leverage_limit = budget.leverage_limit;
    let mut turnover_limit = budget.turnover_limit;
    let mut min_position = None;
    let mut max_position = None;
    let mut group_constraints = Vec::new();
    let mut factor_exposure_constraints = Vec::new();
    let mut cash_buffer = None;
    let mut maintenance_margin = None;
    let max_assets = None;
    for d in declarations {
        sources.push(ConstraintSource {
            name: d.name.clone(),
            declaration: d.id,
            version: d.version.clone(),
        });
        match d.kind {
            ConstraintKind::MaxPosition => {
                long_only = true;
                max_position = Some(d.target);
            }
            ConstraintKind::MinPosition => {
                min_position = Some(d.target);
                if d.target < 0.0 {
                    market_neutral = true;
                }
            }
            ConstraintKind::MaxLeverage => leverage_limit = Some(d.target),
            ConstraintKind::MaxTurnover => turnover_limit = Some(d.target),
            ConstraintKind::CashFloor => {
                cash_buffer = Some(CashBufferConstraint {
                    cash_floor: d.target,
                    upper_idle: None,
                })
            }
            ConstraintKind::MarginFloor => {
                maintenance_margin = Some(MaintenanceMarginConstraint {
                    margin_floor: d.target,
                    warning_margin: 0.0,
                })
            }
            ConstraintKind::Group => {
                if let Some(g) = &d.group {
                    group_constraints.push(GroupConstraint {
                        name: d.name.clone(),
                        members: g.members.clone(),
                        min_weight: g.min_weight,
                        max_weight: g.max_weight,
                    });
                }
            }
            ConstraintKind::FactorExposure => {
                factor_exposure_constraints.push(FactorExposureConstraint {
                    name: d.name.clone(),
                    target: d.target,
                    tolerance: d.tolerance.unwrap_or(0.0),
                    dimension: FactorExposureSpec {
                        dimension: d.source.clone(),
                    },
                });
            }
        }
    }
    if long_only && market_neutral {
        return Err(FeasibilityError::ConstraintConflict {
            name: "long_only_market_neutral".into(),
            version: "0".into(),
        });
    }
    Ok(OptimizerConstraints {
        sources,
        long_only,
        market_neutral,
        full_investment,
        leverage_limit,
        max_assets,
        min_position,
        max_position,
        group_constraints,
        factor_exposure_constraints,
        turnover_limit,
        cash_buffer,
        maintenance_margin,
    })
}

/// Group-sum feasibility: min-weight sum > 1 or, under `full_investment`, max-weight sum < 1.
fn check_group_feasibility(cons: &OptimizerConstraints) -> Result<(), FeasibilityError> {
    if cons.group_constraints.is_empty() {
        return Ok(());
    }
    let min_sum: f64 = cons
        .group_constraints
        .iter()
        .filter_map(|g| g.min_weight)
        .sum();
    if min_sum > 1.0 {
        return Err(FeasibilityError::InfeasibleSet {
            reason: "group min weight sum > 1".into(),
        });
    }
    let max_sum: f64 = cons
        .group_constraints
        .iter()
        .filter_map(|g| g.max_weight)
        .sum();
    if cons.full_investment && max_sum < 1.0 {
        return Err(FeasibilityError::InfeasibleSet {
            reason: "full_investment group max weight sum < 1".into(),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Objective, Solver & Relaxation Ladder Declarations
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectiveFunction {
    pub form: ObjectiveForm,
    pub params: Vec<ObjectiveParam>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveForm {
    MeanVariance,
    MaxSharpe,
    RiskParity,
    MaxDiversification,
    BlackLitterman,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectiveParam {
    pub key: ObjectiveParamKey,
    pub semantics: String,
    pub value: f64,
    pub range: (f64, f64),
    pub calibration_basis: Option<String>,
    pub class: ParamClass,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveParamKey {
    RiskAversion,
    CostPenalty,
    TurnoverPenalty,
    Tau,
    Delta,
    ViewConfidence,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamClass {
    Strategy,
    RiskControl,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolverDecl {
    pub tolerance: f64,
    pub max_iterations: usize,
    pub covariance_treatment: CovTreatment,
    pub regularization: Regularization,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CovTreatment {
    Shared,
    Shrinkage { intensity: f64 },
    Window { lookback: usize },
    PseudoInverse { floor: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Regularization {
    pub l1: f64,
    pub l2: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelaxLadder {
    pub steps: Vec<RelaxStep>,
    pub max_levels: usize,
}

// ---------------------------------------------------------------------------
// Internal Legacy Solver (flat row-major slices, zero `ndarray`, unified projection)
// ---------------------------------------------------------------------------

struct SolveOutcome {
    weights: Vec<f64>,
    status: SolveStatus,
    violations: Vec<ConstraintViolation>,
    condition_number: Option<f64>,
}

struct MvPenalties {
    risk_aversion: f64,
    turnover_penalty: f64,
    cost_penalty: f64,
}

struct LegacySolveRequest<'a> {
    objective: &'a ObjectiveFunction,
    mu: &'a [f64],
    view: &'a CovarianceView,
    prev: &'a [f64],
    cons: &'a OptimizerConstraints,
    decl: &'a SolverDecl,
    assets: &'a [InstrumentId],
}

fn param(params: &[ObjectiveParam], key: ObjectiveParamKey) -> f64 {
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
        let lb_vec = vec![lb; w.len()];
        let ub_vec = vec![ub; w.len()];
        project_box_simplex(w, &lb_vec, &ub_vec, target);
    } else {
        for x in w.iter_mut() {
            *x = safe_clamp(*x, lb, ub);
        }
    }
}

fn asset_index_map(assets: &[InstrumentId]) -> HashMap<u64, usize> {
    assets.iter().enumerate().map(|(i, a)| (a.0, i)).collect()
}

fn check_violations(
    w: &[f64],
    prev: &[f64],
    cons: &OptimizerConstraints,
    assets: &[InstrumentId],
    tol: f64,
) -> Vec<ConstraintViolation> {
    let mut out = Vec::new();
    let dummy = ConstraintSource {
        name: "synthetic".into(),
        declaration: ConstraintDeclId::new(0),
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

fn solve_mv(
    mu: &[f64],
    sigma_flat: &[f64],
    prev: &[f64],
    cons: &OptimizerConstraints,
    decl: &SolverDecl,
    p: &MvPenalties,
) -> Vec<f64> {
    let n = mu.len();
    if n == 0 {
        return Vec::new();
    }
    let mut w = prev.to_vec();
    if w.len() != n || w.iter().all(|x| *x == 0.0) {
        w = vec![1.0 / n as f64; n];
    }
    let trace = (0..n).map(|i| sigma_flat[i * n + i].abs()).sum::<f64>() / n as f64;
    let eta = 1.0 / (trace + 2.0 * p.turnover_penalty + 2.0 * decl.regularization.l2 + 1e-9);
    for _ in 0..decl.max_iterations {
        let mut sigma_w = vec![0.0; n];
        for (row, dst) in sigma_flat.chunks_exact(n).zip(&mut sigma_w) {
            *dst = row.iter().zip(&w).map(|(c, wj)| c * wj).sum();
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
    sigma_flat: &[f64],
    n: usize,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, FeasibilityError> {
    if n < 2 {
        return Err(FeasibilityError::InfeasibleSet {
            reason: "RiskParity requires at least 2 assets".into(),
        });
    }
    let mut w = vec![1.0 / n as f64; n];
    for _ in 0..max_iter {
        let port_var =
            portfolio_variance(sigma_flat, &w).map_err(|e| FeasibilityError::Declaration {
                reason: e.to_string(),
            })?;
        if port_var.abs() < 1e-12 {
            break;
        }
        let mut sigma_w = vec![0.0_f64; n];
        for (row, dst) in sigma_flat.chunks_exact(n).zip(&mut sigma_w) {
            *dst = row.iter().zip(&w).map(|(c, wi)| c * wi).sum();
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
        let s_sum: f64 = w.iter().sum();
        if s_sum > 1e-12 {
            for wi in &mut w {
                *wi /= s_sum;
            }
        }
        if max_delta < tol {
            break;
        }
    }
    Ok(w)
}

fn solve_max_div(
    sigma_flat: &[f64],
    n: usize,
    cons: &OptimizerConstraints,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, FeasibilityError> {
    let vols: Vec<f64> = (0..n).map(|i| sigma_flat[i * n + i].sqrt()).collect();
    let mut w = vec![1.0 / n as f64; n];
    let lr = 0.001;
    for _ in 0..max_iter {
        let port_vol =
            portfolio_vol(sigma_flat, &w).map_err(|e| FeasibilityError::Declaration {
                reason: e.to_string(),
            })?;
        if port_vol < 1e-12 {
            break;
        }
        let mrc = marginal_risk_contribution(sigma_flat, &w).map_err(|e| {
            FeasibilityError::Declaration {
                reason: e.to_string(),
            }
        })?;
        let vol_sum: f64 = w.iter().zip(vols.iter()).map(|(a, b)| a * b).sum();
        let dr = vol_sum / port_vol;
        let mut grad = vec![0.0; n];
        for i in 0..n {
            grad[i] = (vols[i] - mrc[i] * dr) / port_vol;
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
    Ok(w)
}

fn solve(req: &LegacySolveRequest<'_>) -> Result<SolveOutcome, FeasibilityError> {
    let LegacySolveRequest {
        objective,
        mu,
        view,
        prev,
        cons,
        decl,
        assets,
    } = *req;
    let n = mu.len();
    let expected = n
        .checked_mul(n)
        .ok_or_else(|| FeasibilityError::Declaration {
            reason: "covariance dimension overflow".into(),
        })?;
    let mut sigma_flat = view.covariance.as_slice().to_vec();
    if sigma_flat.len() != expected {
        return Err(FeasibilityError::Declaration {
            reason: format!(
                "invalid covariance shape: expected {expected} elements for {n} assets, got {}",
                sigma_flat.len()
            ),
        });
    }
    match decl.covariance_treatment {
        CovTreatment::Shrinkage { intensity } => {
            shrink_off_diagonal(&mut sigma_flat, n, intensity).map_err(|e| {
                FeasibilityError::Declaration {
                    reason: e.to_string(),
                }
            })?;
        }
        CovTreatment::PseudoInverse { floor } => {
            project_psd_in_place(&mut sigma_flat, n, floor, 0.0).map_err(|e| {
                FeasibilityError::Declaration {
                    reason: e.to_string(),
                }
            })?;
        }
        CovTreatment::Shared | CovTreatment::Window { .. } => {}
    }
    let cond = condition_number(&sigma_flat, n).map_err(|e| FeasibilityError::Declaration {
        reason: e.to_string(),
    })?;
    let ra = param(&objective.params, ObjectiveParamKey::RiskAversion);
    let tp = param(&objective.params, ObjectiveParamKey::TurnoverPenalty);
    let cp = param(&objective.params, ObjectiveParamKey::CostPenalty);

    let weights: Vec<f64> = match objective.form {
        ObjectiveForm::MeanVariance => solve_mv(
            mu,
            &sigma_flat,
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
                    &sigma_flat,
                    prev,
                    cons,
                    decl,
                    &MvPenalties {
                        risk_aversion: lam,
                        turnover_penalty: tp,
                        cost_penalty: cp,
                    },
                );
                let vol =
                    portfolio_vol(&sigma_flat, &w).map_err(|e| FeasibilityError::Declaration {
                        reason: e.to_string(),
                    })?;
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
        ObjectiveForm::RiskParity => {
            solve_risk_parity_ccd(&sigma_flat, n, decl.max_iterations, 1e-9)?
        }
        ObjectiveForm::MaxDiversification => {
            solve_max_div(&sigma_flat, n, cons, decl.max_iterations, 1e-8)?
        }
        ObjectiveForm::BlackLitterman => {
            return Err(FeasibilityError::Declaration {
                reason: "BlackLitterman views removed in ADR-013".into(),
            });
        }
    };

    let mut w = weights;
    project(&mut w, cons);
    let violations = check_violations(&w, prev, cons, assets, decl.tolerance);
    let status = if cond.map(|c| c > 1e12).unwrap_or(false) {
        SolveStatus::Degenerate
    } else if violations.is_empty() {
        SolveStatus::Converged
    } else {
        SolveStatus::Infeasible
    };
    if let Some(first) = violations.first() {
        return Err(FeasibilityError::ConstraintViolation {
            name: first.constraint.name.clone(),
            amount: first.amount,
            threshold: first.threshold,
        });
    }
    Ok(SolveOutcome {
        weights: w,
        status,
        violations,
        condition_number: cond,
    })
}

fn map_positions(signal: &SignalValues, mapping: &SignalMapping) -> Vec<Vec<f64>> {
    let n_dates = signal.rows.len();
    let n_assets = signal.instruments.len();
    let mut out = vec![vec![0.0; n_assets]; n_dates];
    for (d, out_row) in out.iter_mut().enumerate() {
        for (a, cell) in out_row.iter_mut().enumerate() {
            let i = d * n_assets + a;
            let v = if signal.values[i].is_nan() {
                0.0
            } else {
                signal.values[i]
            };
            let mut p = match &mapping.shape {
                MappingShape::Linear { slope, intercept } => slope * v + intercept,
                MappingShape::QuantileBuckets { breaks, positions } => {
                    let mut idx = 0usize;
                    for (k, b) in breaks.iter().enumerate() {
                        if v >= *b {
                            idx = k.min(positions.len().saturating_sub(1));
                        }
                    }
                    positions[idx.min(positions.len().saturating_sub(1))]
                }
                MappingShape::SignAndSize { long, short } => {
                    if v > 0.0 {
                        *long
                    } else if v < 0.0 {
                        *short
                    } else {
                        0.0
                    }
                }
                MappingShape::Rank => {
                    let mut pairs: Vec<(f64, usize)> = (0..n_assets)
                        .filter_map(|a2| {
                            let v2 = signal.values[d * n_assets + a2];
                            (!v2.is_nan()).then_some((v2, a2))
                        })
                        .collect();
                    pairs.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
                    let n = pairs.len();
                    pairs
                        .iter()
                        .position(|(_, a2)| *a2 == a)
                        .map(|r| {
                            if n > 1 {
                                r as f64 / (n - 1) as f64
                            } else {
                                0.5
                            }
                        })
                        .unwrap_or(0.0)
                }
                MappingShape::ZScore => {
                    let vals: Vec<f64> = (0..n_assets)
                        .filter_map(|a2| {
                            let v2 = signal.values[d * n_assets + a2];
                            (!v2.is_nan()).then_some(v2)
                        })
                        .collect();
                    let n = vals.len();
                    let mean = vals.iter().sum::<f64>() / n.max(1) as f64;
                    let var =
                        vals.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n.max(1) as f64;
                    let std = var.sqrt();
                    if std > 1e-12 { (v - mean) / std } else { 0.0 }
                }
                MappingShape::BoxCox { lambda } => {
                    if v <= 0.0 {
                        0.0
                    } else if lambda.abs() < 1e-12 {
                        v.ln()
                    } else {
                        (v.powf(*lambda) - 1.0) / lambda
                    }
                }
            };
            if let Some((lo, hi)) = mapping.clip {
                p = safe_clamp(p, lo, hi);
            }
            if mapping.sign == SignConvention::FlipFitted {
                p = -p;
            }
            *cell = p;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Legacy Stateful Optimizer Shell
// ---------------------------------------------------------------------------

/// Legacy signal -> book stateful workstation (`!Sync` via internal `RefCell`).
pub struct Optimizer {
    objective: Option<ObjectiveFunction>,
    ladder: Option<RelaxLadder>,
    solver: Option<SolverDecl>,
    pending_relax_events: RefCell<Vec<RelaxEvent>>,
}

impl Optimizer {
    pub fn new() -> Self {
        Self {
            objective: None,
            ladder: None,
            solver: None,
            pending_relax_events: RefCell::new(Vec::new()),
        }
    }

    pub fn declare_objective(
        &mut self,
        objective: &ObjectiveFunction,
    ) -> Result<(), FeasibilityError> {
        if objective.params.is_empty() {
            return Err(FeasibilityError::Declaration {
                reason: "objective params must be non-empty".into(),
            });
        }
        for p in &objective.params {
            if p.value < p.range.0 || p.value > p.range.1 {
                return Err(FeasibilityError::Declaration {
                    reason: format!(
                        "param {:?} value {} out of range {:?}",
                        p.key, p.value, p.range
                    ),
                });
            }
            if p.class == ParamClass::RiskControl && p.calibration_basis.is_none() {
                return Err(FeasibilityError::Declaration {
                    reason: format!("risk-control param {:?} lacks calibration basis", p.key),
                });
            }
        }
        if objective.form == ObjectiveForm::BlackLitterman {
            return Err(FeasibilityError::Declaration {
                reason: "BlackLitterman views removed in ADR-013".into(),
            });
        }
        self.objective = Some(objective.clone());
        Ok(())
    }

    pub fn declare_relax_ladder(&mut self, ladder: &RelaxLadder) -> Result<(), FeasibilityError> {
        if ladder.steps.is_empty() {
            return Err(FeasibilityError::Declaration {
                reason: "relax ladder steps must be non-empty".into(),
            });
        }
        if ladder.steps.iter().any(|s| s.upper_limit < 0.0) {
            return Err(FeasibilityError::Declaration {
                reason: "relax step upper_limit must be >= 0".into(),
            });
        }
        if ladder.max_levels < ladder.steps.len() {
            return Err(FeasibilityError::Declaration {
                reason: "relax max_levels < steps.len()".into(),
            });
        }
        self.ladder = Some(ladder.clone());
        Ok(())
    }

    pub fn declare_solver(&mut self, decl: &SolverDecl) -> Result<(), FeasibilityError> {
        if decl.tolerance <= 0.0 || decl.max_iterations == 0 {
            return Err(FeasibilityError::Declaration {
                reason: "solver tolerance > 0 and max_iterations > 0 required".into(),
            });
        }
        self.solver = Some(decl.clone());
        Ok(())
    }

    pub fn optimize(
        &mut self,
        signals: &dyn Signal,
        mapping: &SignalMapping,
        constraints: &OptimizerConstraints,
        cov: &CovarianceView,
    ) -> Result<(Book, Vec<Vec<f64>>), FeasibilityError> {
        check_group_feasibility(constraints)?;
        let objective = self
            .objective
            .clone()
            .ok_or_else(|| FeasibilityError::Declaration {
                reason: "objective not declared".into(),
            })?;
        let ladder = self
            .ladder
            .clone()
            .ok_or_else(|| FeasibilityError::Declaration {
                reason: "relax ladder not declared".into(),
            })?;
        let decl = self
            .solver
            .clone()
            .ok_or_else(|| FeasibilityError::Declaration {
                reason: "solver not declared".into(),
            })?;

        let at = Timestamp::from_micros(0);
        let signal =
            signals
                .evaluate(&SignalCtx::new(at))
                .map_err(|e| FeasibilityError::Declaration {
                    reason: format!("signal evaluate failed: {e}"),
                })?;
        let positions = map_positions(&signal, mapping);
        let signal_version = signals.version();
        if signal_version.trim().is_empty() {
            return Err(FeasibilityError::Declaration {
                reason: "signal version required for Book fingerprint (cr-042 A-14)".into(),
            });
        }

        let n_dates = signal.rows.len();
        let n_assets = signal.instruments.len();
        let mut weights = Vec::with_capacity(n_dates);
        let mut markers = Vec::with_capacity(n_dates);
        let mut prev = vec![0.0; n_assets];
        self.pending_relax_events.borrow_mut().clear();

        for mu in &positions {
            let mut outcome = solve(&LegacySolveRequest {
                objective: &objective,
                mu,
                view: cov,
                prev: &prev,
                cons: constraints,
                decl: &decl,
                assets: &signal.instruments,
            });
            let mut used_levels = 0usize;
            while outcome.is_err() && used_levels < ladder.steps.len() {
                let step = ladder.steps[used_levels].clone();
                let mut relaxed = constraints.clone();
                match step.category {
                    RelaxCategory::PositionCap => relaxed.max_position = Some(step.upper_limit),
                    RelaxCategory::Turnover => relaxed.turnover_limit = Some(step.upper_limit),
                    RelaxCategory::Leverage => relaxed.leverage_limit = Some(step.upper_limit),
                    RelaxCategory::GroupCap | RelaxCategory::FactorExposure => {}
                }
                self.pending_relax_events.borrow_mut().push(RelaxEvent {
                    at,
                    level: used_levels + 1,
                    step: step.clone(),
                    reason: format!(
                        "infeasible at level {}; relaxed {:?}",
                        used_levels + 1,
                        step.category
                    ),
                    approval: None,
                });
                used_levels += 1;
                outcome = solve(&LegacySolveRequest {
                    objective: &objective,
                    mu,
                    view: cov,
                    prev: &prev,
                    cons: &relaxed,
                    decl: &decl,
                    assets: &signal.instruments,
                });
            }
            let outcome = outcome?;
            if constraints.long_only && constraints.full_investment {
                let sum: f64 = outcome.weights.iter().sum();
                if (sum - 1.0).abs() > 1e-8 || outcome.weights.iter().any(|w| *w < -1e-12) {
                    return Err(FeasibilityError::InfeasibleSet {
                        reason: "weight budget violated (I-04)".into(),
                    });
                }
            }
            prev = outcome.weights.clone();
            weights.push(outcome.weights);
            markers.push(NumericalQualityMarkers {
                condition_number: outcome.condition_number,
                solve_status: outcome.status,
                constraint_violations: outcome.violations,
            });
        }

        let relax_events = std::mem::take(&mut *self.pending_relax_events.borrow_mut());
        let book = Book::metadata(
            signal.rows.clone(),
            signal.instruments.clone(),
            markers,
            relax_events,
            BookSource::Optimized,
            String::new(),
            &signal_version,
        )?;
        Ok((book, weights))
    }
}

impl Default for Optimizer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_contracts::alpha::signal::{InfoSet, SignalError, SignalHealth};
    use alfars_core::time::TradingDate;
    use alfars_risk::{CovarianceMatrix, LedoitWolfDeclaration, RiskModelId};

    struct TestSignal {
        values: SignalValues,
    }

    impl Signal for TestSignal {
        fn evaluate(&self, _ctx: &SignalCtx) -> Result<SignalValues, SignalError> {
            Ok(self.values.clone())
        }
        fn info_set(&self) -> InfoSet {
            InfoSet::All
        }
        fn health(&self) -> SignalHealth {
            SignalHealth::new(Some(Timestamp::from_micros(0)), 0.0)
        }
        fn version(&self) -> String {
            "test-v1".into()
        }
    }

    fn signal(rows: usize, assets: usize, values: &[f64]) -> TestSignal {
        let dates: Vec<TradingDate> = (0..rows)
            .map(|i| TradingDate::from_days(i as u64))
            .collect();
        let instruments: Vec<InstrumentId> =
            (0..assets).map(|i| InstrumentId::new(i as u64)).collect();
        let missing = vec![None; rows * assets];
        let sv = SignalValues::new(dates, instruments, values.to_vec(), missing).unwrap();
        TestSignal { values: sv }
    }

    fn cov(diag: &[f64], off: f64) -> CovarianceView {
        let n = diag.len();
        let mut data = vec![0.0; n * n];
        for i in 0..n {
            data[i * n + i] = diag[i];
            for j in 0..n {
                if i != j {
                    data[i * n + j] = off;
                }
            }
        }
        CovarianceView {
            model: RiskModelId::new(1),
            at: Timestamp::from_micros(0),
            covariance: CovarianceMatrix::try_new(n, data).unwrap(),
            version: "v1".into(),
            asset_keys: Vec::new(),
            declaration: LedoitWolfDeclaration {
                lookback_sessions: 2,
                minimum_observations: 2,
            },
            input_fingerprint: String::new(),
            shrinkage: 0.0,
            producer_code_hash: String::new(),
        }
    }

    fn mapping() -> SignalMapping {
        SignalMapping::new(
            MappingShape::Linear {
                slope: 1.0,
                intercept: 0.0,
            },
            None,
            SignConvention::AsIs,
        )
    }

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

    fn long_only_full() -> OptimizerConstraints {
        OptimizerConstraints {
            long_only: true,
            full_investment: true,
            ..base_constraints()
        }
    }

    fn base_opt() -> (Optimizer, ObjectiveFunction, RelaxLadder, SolverDecl) {
        let mut opt = Optimizer::new();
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
        let ladder = RelaxLadder {
            steps: vec![RelaxStep {
                category: RelaxCategory::PositionCap,
                upper_limit: 0.9,
                requires_approval: false,
            }],
            max_levels: 1,
        };
        let decl = SolverDecl {
            tolerance: 1e-6,
            max_iterations: 1000,
            covariance_treatment: CovTreatment::Shared,
            regularization: Regularization { l1: 0.0, l2: 1e-4 },
        };
        opt.declare_objective(&objective).unwrap();
        opt.declare_relax_ladder(&ladder).unwrap();
        opt.declare_solver(&decl).unwrap();
        (opt, objective, ladder, decl)
    }

    #[test]
    fn capped_simplex_long_only_respects_max_position_when_theta_negative() {
        let mut cons = long_only_full();
        cons.max_position = Some(0.4);

        let mut w = vec![0.6, 0.2, 0.0];
        project(&mut w, &cons);
        let expected = [0.4, 0.4, 0.2];
        assert!((w.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
        for (actual, exp) in w.iter().zip(expected) {
            assert!((*actual - exp).abs() <= 1e-12);
        }

        let mut w_sym = vec![0.6, 0.0, 0.0];
        project(&mut w_sym, &cons);
        let expected_sym = [0.4, 0.3, 0.3];
        assert!((w_sym.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
        for (actual, exp) in w_sym.iter().zip(expected_sym) {
            assert!((*actual - exp).abs() <= 1e-12);
        }
    }

    #[test]
    fn capped_simplex_respects_min_and_max_position() {
        let mut cons = long_only_full();
        cons.min_position = Some(0.1);
        cons.max_position = Some(0.35);

        let mut w_both = vec![0.9, 0.8, 0.7, 0.0];
        project(&mut w_both, &cons);
        let expected = [0.35, 0.325, 0.225, 0.10];
        assert!((w_both.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
        for (actual, exp) in w_both.iter().zip(expected) {
            assert!((*actual - exp).abs() <= 1e-12);
        }
    }

    #[test]
    fn market_neutral_with_box_bounds_preserves_bounds_and_zero_sum() {
        let mut cons = base_constraints();
        cons.market_neutral = true;
        cons.min_position = Some(-0.3);
        cons.max_position = Some(0.3);

        let mut w = vec![0.8, 0.5, -0.1, -0.1];
        project(&mut w, &cons);
        assert!(w.iter().sum::<f64>().abs() <= 1e-12);
        for &x in &w {
            assert!((-0.3 - 1e-12..=0.3 + 1e-12).contains(&x));
        }
    }

    #[test]
    fn solve_mv_with_tight_max_position_converges_without_violation() {
        let mut cons = long_only_full();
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
        let view = cov(&[0.04, 0.04, 0.04], 0.0);
        let mu = [10.0, 0.1, 0.0];
        let prev = [0.0, 0.0, 0.0];
        let assets = [
            InstrumentId::new(0),
            InstrumentId::new(1),
            InstrumentId::new(2),
        ];

        let outcome = solve(&LegacySolveRequest {
            objective: &objective,
            mu: &mu,
            view: &view,
            prev: &prev,
            cons: &cons,
            decl: &decl,
            assets: &assets,
        })
        .expect("mean-variance solve with tight max_position must converge");

        assert!(outcome.violations.is_empty());
        assert!((outcome.weights.iter().sum::<f64>() - 1.0).abs() <= 1e-8);
        assert!(
            outcome
                .weights
                .iter()
                .all(|x| (-1e-12..=0.4 + 1e-9).contains(x))
        );
    }

    #[test]
    fn relax_ladder_and_determinism() {
        let (mut opt, _, _, _) = base_opt();
        let view = cov(&[1.0, 1.0], 0.0);
        let mut cons = long_only_full();
        cons.turnover_limit = Some(0.2);
        let s = signal(1, 2, &[3.0, 1.0]);
        assert!(matches!(
            opt.optimize(&s, &mapping(), &cons, &view),
            Err(FeasibilityError::ConstraintViolation { .. })
        ));

        let ladder = RelaxLadder {
            steps: vec![RelaxStep {
                category: RelaxCategory::Turnover,
                upper_limit: 1.0,
                requires_approval: false,
            }],
            max_levels: 1,
        };
        opt.declare_relax_ladder(&ladder).unwrap();
        let (book, weights) = opt.optimize(&s, &mapping(), &cons, &view).unwrap();
        assert_eq!(weights.len(), 1);
        assert_eq!(book.relax_events().len(), 1);
        assert_eq!(book.relax_events()[0].level, 1);
        assert_eq!(
            book.relax_events()[0].step.category,
            RelaxCategory::Turnover
        );

        let (book2, weights2) = opt.optimize(&s, &mapping(), &cons, &view).unwrap();
        assert_eq!(weights, weights2);
        assert_eq!(book.fingerprint(), book2.fingerprint());
    }

    #[test]
    fn assemble_conflicts_group_feasibility_and_declarations() {
        let decls = vec![
            ConstraintDecl {
                id: ConstraintDeclId::new(1),
                name: "long".into(),
                kind: ConstraintKind::MaxPosition,
                target: 0.1,
                tolerance: None,
                version: "1".into(),
                source: "risk".into(),
                group: None,
            },
            ConstraintDecl {
                id: ConstraintDeclId::new(2),
                name: "neutral".into(),
                kind: ConstraintKind::MinPosition,
                target: -0.1,
                tolerance: None,
                version: "1".into(),
                source: "risk".into(),
                group: None,
            },
        ];
        let budget = PortfolioBudget {
            total: 1.0,
            allocations: vec![],
            leverage_limit: None,
            turnover_limit: None,
            version: "1".into(),
        };
        assert!(matches!(
            assemble(&decls, &budget),
            Err(FeasibilityError::ConstraintConflict { .. })
        ));
        assert!(assemble(&[], &budget).unwrap().full_investment);
        assert!(
            !assemble(
                &[],
                &PortfolioBudget {
                    total: 0.8,
                    ..budget
                }
            )
            .unwrap()
            .full_investment
        );

        let mut cons = long_only_full();
        cons.group_constraints = vec![GroupConstraint {
            name: "g1".into(),
            members: vec![InstrumentId::new(1), InstrumentId::new(2)],
            min_weight: None,
            max_weight: Some(0.4),
        }];
        assert!(matches!(
            check_group_feasibility(&cons),
            Err(FeasibilityError::InfeasibleSet { .. })
        ));

        let mut opt = Optimizer::new();
        let bl = ObjectiveFunction {
            form: ObjectiveForm::BlackLitterman,
            params: vec![ObjectiveParam {
                key: ObjectiveParamKey::RiskAversion,
                semantics: "ra".into(),
                value: 1.0,
                range: (0.0, 10.0),
                calibration_basis: None,
                class: ParamClass::Strategy,
            }],
        };
        assert!(matches!(
            opt.declare_objective(&bl),
            Err(FeasibilityError::Declaration { .. })
        ));
    }

    #[test]
    fn mapping_rank_zscore_boxcox_and_group_violations() {
        let rows = vec![TradingDate::from_days(1)];
        let inst = vec![
            InstrumentId::new(1),
            InstrumentId::new(2),
            InstrumentId::new(3),
        ];
        let s = SignalValues::new(rows, inst.clone(), vec![1.0, 2.0, 4.0], vec![None; 3]).unwrap();

        let rank = map_positions(
            &s,
            &SignalMapping::new(MappingShape::Rank, None, SignConvention::AsIs),
        );
        assert_eq!(rank[0], vec![0.0, 0.5, 1.0]);

        let z = map_positions(
            &s,
            &SignalMapping::new(MappingShape::ZScore, None, SignConvention::AsIs),
        );
        assert!((z[0].iter().sum::<f64>() / 3.0).abs() < 1e-9);
        assert!(z[0][2] > z[0][0]);

        let b = map_positions(
            &s,
            &SignalMapping::new(
                MappingShape::BoxCox { lambda: 0.5 },
                None,
                SignConvention::AsIs,
            ),
        );
        assert!((b[0][0] - 0.0).abs() < 1e-9);
        assert!((b[0][1] - (2.0f64.sqrt() * 2.0 - 2.0)).abs() < 1e-9);

        let w = vec![0.1, 0.4, 0.5];
        let prev = vec![0.0, 0.0, 0.0];
        let mut cons = base_constraints();
        cons.long_only = true;
        cons.group_constraints = vec![GroupConstraint {
            name: "g1".into(),
            members: vec![InstrumentId::new(1), InstrumentId::new(3)],
            min_weight: None,
            max_weight: Some(0.5),
        }];
        let v = check_violations(&w, &prev, &cons, &inst, 1e-9);
        assert!(v.iter().any(|x| x.constraint.name.contains("group_max")));
    }
}
