//! Portfolio optimizer: signal → target weights/book via Clarabel conic QP/SOCP
//! and exact dual-bisection KKT solvers. Covariance is supplied explicitly by
//! the caller (`alfars-risk`); no hidden global binding table.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::panic))]

mod book;
pub mod constraints;
mod controls;
pub use controls::projected::{ProjectedLongOnlyControlInput, solve_projected_long_only_controls};
#[cfg(test)]
pub use controls::projected_pattern_allocation;
pub use controls::{
    CompactLongOnlyControlInput, LongOnlyControlInput, LongOnlyControlOutput, LongOnlyControls,
    solve_compact_long_only_controls, solve_long_only_controls, solve_long_only_controls_with_pins,
};
#[cfg(test)]
pub use controls::{test_finalize_controlled_weights, test_numerical_zero};
pub mod benchmark_neutral_qp;
pub mod erc;
mod error;
pub mod kkt;
mod numerics;
mod objective;
mod relax;
pub mod research_qp;
mod risk_model;
mod solver;

#[cfg(test)]
pub use benchmark_neutral_qp::tests::{
    direct_resource_plan as test_real_neutral_resource_plan,
    real_inputs as test_real_neutral_inputs,
};
pub use benchmark_neutral_qp::{
    ChinaStyleExposureDimension, ChinaStyleExposureSet, ClarabelSolverDeclaration,
    NeutralConstraintDeclaration, NeutralObjectiveDeclaration, NeutralOptInput, NeutralityInputs,
    OptIdError, OptProblemArtifact, OptResourcePlan, OptRunId, OptRunRequest, OptSolveEvidence,
    OptSolveOutput, WeightArtifactId,
};
pub use benchmark_neutral_qp::{OptResourceUsage, preflight_neutral_resource_plan};
pub use book::{
    Book, BookId, BookSource, ConstraintViolation, NumericalQualityMarkers, SolveStatus,
};
pub use constraints::{
    CashBufferConstraint, ConstraintSource, FactorExposureConstraint, GroupConstraint,
    MaintenanceMarginConstraint, OptimizerConstraints, SecurityFilter, SecurityFilterRule,
};
pub use erc::{RiskBudgetSolution, solve_risk_budget};
pub use error::FeasibilityError;
pub use kkt::{KktSolveParams, solve_kkt_section, solve_l1_capped_simplex};
pub use numerics::{CovTreatment, Regularization, SolverDecl};
pub use objective::{
    ObjectiveForm, ObjectiveFunction, ObjectiveParam, ObjectiveParamKey, ParamClass,
};
pub use relax::{RelaxCategory, RelaxEvent, RelaxEventId, RelaxLadder, RelaxStep};
pub use research_qp::{
    ResearchQpCovariance, ResearchQpMode, ResearchQpProblem, ResearchQpSolution, solve_research_qp,
};
pub use risk_model::SharedRiskModelId;

use alfars_contracts::alpha::signal::{
    MappingShape, SignConvention, Signal, SignalCtx, SignalMapping, SignalValues,
};
use alfars_contracts::governance::decision_facts::{DecisionFact, RelaxDecisionFact};
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Timestamp, TradingDate};
use alfars_risk::legacy::book_compat::{ConstraintDecl, PortfolioBudget};
use alfars_risk::{CovarianceView, RiskModelId};
use std::cell::RefCell;

/// BlackLitterman view input surface (cr-042 F-5e'): k views × n assets.
/// Vec carriers (row-major) keep the parameter whitelist unchanged.
#[derive(Debug, Clone, PartialEq)]
pub struct BlackLittermanViews {
    pub p: Vec<f64>,
    pub q: Vec<f64>,
    pub omega: Vec<f64>,
    pub views: usize,
    pub assets: usize,
}

impl BlackLittermanViews {
    pub fn validate(&self) -> Result<(), FeasibilityError> {
        if self.views == 0
            || self.assets == 0
            || self.p.len() != self.views * self.assets
            || self.q.len() != self.views
            || self.omega.len() != self.views * self.views
        {
            return Err(FeasibilityError::Declaration {
                reason: "BL views dimension mismatch (p k×n / q k / omega k×k, k>=1)".into(),
            });
        }
        Ok(())
    }
}

/// Signal → book workstation (one per portfolio segment).
pub struct Optimizer {
    objective: Option<ObjectiveFunction>,
    ladder: Option<RelaxLadder>,
    solver: Option<SolverDecl>,
    views: Option<BlackLittermanViews>,
    pending_relax_events: RefCell<Vec<RelaxEvent>>,
}

impl Optimizer {
    pub fn new() -> Self {
        Self {
            objective: None,
            ladder: None,
            solver: None,
            views: None,
            pending_relax_events: RefCell::new(Vec::new()),
        }
    }

    // cr-042: consumed by lab audit wiring (record_relax_event peer); explicit transitional note.
    #[allow(dead_code)]
    pub fn take_pending_relax_events(&self) -> Vec<RelaxEvent> {
        std::mem::take(&mut *self.pending_relax_events.borrow_mut())
    }

    pub fn declare_objective(
        &mut self,
        objective: &ObjectiveFunction,
        views: Option<&BlackLittermanViews>,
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
        // cr-042 A-12: BL form ↔ views required (validated); non-BL → None.
        match (&objective.form, views) {
            (ObjectiveForm::BlackLitterman, Some(v)) => v.validate()?,
            (ObjectiveForm::BlackLitterman, None) => {
                return Err(FeasibilityError::Declaration {
                    reason: "BlackLitterman requires views".into(),
                });
            }
            (_, Some(_)) => {
                return Err(FeasibilityError::Declaration {
                    reason: "views only valid for BlackLitterman objective".into(),
                });
            }
            (_, None) => {}
        }
        self.views = views.cloned();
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

    pub fn assemble_constraints(
        &mut self,
        declarations: &[ConstraintDecl],
        budget: &PortfolioBudget,
    ) -> Result<OptimizerConstraints, FeasibilityError> {
        constraints::assemble(declarations, budget)
    }

    pub fn optimize(
        &mut self,
        signals: &dyn Signal,
        mapping: &SignalMapping,
        constraints: &OptimizerConstraints,
        cov: &CovarianceView,
    ) -> Result<(Book, Vec<Vec<f64>>), FeasibilityError> {
        constraints::check_group_feasibility(constraints)?;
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

        // cr-047: evaluation timestamp = 0 placeholder (lab assembly has not injected a real at; transfer registered,
        // injected with the execution-plane parameter-wiring CR; no silence (transfer registered).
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

        for mu in &positions {
            let mu = mu.clone();
            let mut outcome = solver::solve(
                &objective,
                &mu,
                cov,
                &prev,
                constraints,
                &decl,
                &signal.instruments,
                self.views.as_ref(),
                None,
            );
            // Relax ladder (A-06): walk steps in order; record events.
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
                outcome = solver::solve(
                    &objective,
                    &mu,
                    cov,
                    &prev,
                    &relaxed,
                    &decl,
                    &signal.instruments,
                    self.views.as_ref(),
                    None,
                );
            }
            let outcome = outcome?;
            // I-04 budget check (long_only + full_investment).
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

        let book = Book::metadata(
            signal.rows.clone(),
            signal.instruments.clone(),
            markers,
            Vec::new(),
            BookSource::Optimized,
            String::new(),
            &signal_version,
        )?;
        Ok((book, weights))
    }

    /// Drain pending relaxation events as validated, strongly-typed L0 `DecisionFact`s
    /// for L3 orchestrators to persist into `alfars-audit`.
    pub fn take_pending_relax_facts(&self) -> Result<Vec<DecisionFact>, FeasibilityError> {
        let events = self.take_pending_relax_events();
        events
            .iter()
            .map(|event| self.build_relax_decision_fact(event))
            .collect()
    }

    /// Validate a relaxation event and return a pure, strongly-typed L0 `DecisionFact`
    /// with zero audit side effects.
    pub fn build_relax_decision_fact(
        &self,
        event: &RelaxEvent,
    ) -> Result<DecisionFact, FeasibilityError> {
        if event.reason.trim().is_empty() {
            return Err(FeasibilityError::Declaration {
                reason: "relax event reason must be non-empty".into(),
            });
        }
        if event.step.requires_approval && event.approval.is_none() {
            return Err(FeasibilityError::Declaration {
                reason: "relax step requires approval but no approval id provided".into(),
            });
        }
        Ok(DecisionFact::RelaxDecision(RelaxDecisionFact {
            actor: "opt".into(),
            event_id: None,
            at: event.at,
            level: event.level,
            category: event.step.category,
            upper_limit: event.step.upper_limit,
            requires_approval: event.step.requires_approval,
            reason: event.reason.clone(),
            approval: event.approval.clone(),
        }))
    }

    pub fn to_book(
        &self,
        weights: Vec<Vec<f64>>,
        dates: Vec<TradingDate>,
        assets: Vec<InstrumentId>,
        markers: Vec<NumericalQualityMarkers>,
        signal_version: &str,
    ) -> Result<(Book, Vec<Vec<f64>>), FeasibilityError> {
        if markers.is_empty() && !weights.is_empty() {
            return Err(FeasibilityError::Declaration {
                reason: "Optimized book requires quality markers (I-08)".into(),
            });
        }
        let book = Book::metadata(
            dates,
            assets,
            markers,
            Vec::new(),
            BookSource::Optimized,
            String::new(),
            signal_version,
        )?;
        Ok((book, weights))
    }
}

impl Default for Optimizer {
    fn default() -> Self {
        Self::new()
    }
}

/// B25 mapping execution (A-01).
pub fn map_positions(signal: &SignalValues, mapping: &SignalMapping) -> Vec<Vec<f64>> {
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
                    // Cross-sectional fractional rank in [0,1] (cr-042).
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
                    // Cross-sectional z-score (mean/std) per date (cr-042).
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
                    // Positive-domain Box-Cox; non-positive -> 0 (cr-042).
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
                p = numerics::safe_clamp(p, lo, hi);
            }
            if mapping.sign == SignConvention::FlipFitted {
                p = -p;
            }
            *cell = p;
        }
    }
    out
}

/// Direct (non-optimized) weight construction — SignalProportional
/// Linear scaling: w_i = s_i / Σ|s| per date;
/// all-zero date -> zeros. Lab pass-through weight construction (Book is metadata; weights are referenced via artifact).
pub fn signal_proportional_weights(signal: &SignalValues) -> Vec<Vec<f64>> {
    let n_dates = signal.rows.len();
    let n_assets = signal.instruments.len();
    let mut out = vec![vec![0.0; n_assets]; n_dates];
    for (d, row) in out.iter_mut().enumerate() {
        let mut abs_sum = 0.0f64;
        for a in 0..n_assets {
            let v = signal.values[d * n_assets + a];
            if !v.is_nan() {
                abs_sum += v.abs();
            }
        }
        if abs_sum > 1e-12 {
            for (a, cell) in row.iter_mut().enumerate() {
                let v = signal.values[d * n_assets + a];
                *cell = if v.is_nan() { 0.0 } else { v / abs_sum };
            }
        }
    }
    out
}

/// Direct (non-optimized) weight construction — VolatilityInverse
/// (cr-042): w_i = (s_i/vol_i) / Σ|s_j/vol_j|; vol_i <= 0/NaN -> 0.
pub fn volatility_inverse_weights(signal: &SignalValues, vol: &[f64]) -> Vec<Vec<f64>> {
    let n_dates = signal.rows.len();
    let n_assets = signal.instruments.len();
    assert_eq!(vol.len(), n_assets, "vol axis must match signal assets");
    let mut out = vec![vec![0.0; n_assets]; n_dates];
    for (d, row) in out.iter_mut().enumerate() {
        let mut abs_sum = 0.0f64;
        for (a, vol_a) in vol.iter().enumerate().take(n_assets) {
            let v = signal.values[d * n_assets + a];
            let w = if v.is_nan() || *vol_a <= 0.0 || !vol_a.is_finite() {
                0.0
            } else {
                v / vol_a
            };
            abs_sum += w.abs();
        }
        if abs_sum > 1e-12 {
            for (a, cell) in row.iter_mut().enumerate() {
                let v = signal.values[d * n_assets + a];
                *cell = if v.is_nan() || vol[a] <= 0.0 || !vol[a].is_finite() {
                    0.0
                } else {
                    (v / vol[a]) / abs_sum
                };
            }
        }
    }
    out
}

pub fn _unused(_r: RiskModelId) {}

#[cfg(test)]
mod tests;
