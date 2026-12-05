//! Risk controller (risk-surface; algo constraints-pretrade-breaker-capacity /
//! stress-governance / risk-model). Pure value-returning L2 engine: returns
//! structured L0 `DecisionFact` values for L3 audit persistence.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod breaker;
pub mod capacity;
mod compact_covariance;
pub mod constraints;
pub use compact_covariance::CompactCovarianceView;
mod daily_styles;
pub use daily_styles::{DailyStyleDeclaration, DailyStyleMissingReason, DailyStyleReport};
pub mod error;
pub mod governance;
pub mod layered;
pub mod model;
mod pure_styles;
mod style_neutral_risk;
pub use pure_styles::PureStylePortfolioReport;
#[cfg(test)]
pub use pure_styles::pinning_reference;
pub mod pretrade;
pub mod report;
pub mod service;
pub mod stress;

pub use breaker::{
    BreakerSignal, BreakerState, CircuitBreakerEvent, DisposalLadder, DisposalStep,
    MarginCallState, RecoveryRitual, RecoveryStatus, RecoveryStep,
};
pub use capacity::{CapacityCheck, CapacityReportId, CapacityVerdict};
pub use constraints::{
    ConstraintDecl, ConstraintDeclId, ConstraintEvaluation, ConstraintKind, ConstraintResult,
    ConstraintStatus, ConstraintViolation, GroupDecl, PortfolioBudget,
};
pub use error::RiskError;
pub use governance::{GovernanceRule, ParamChangeRequest, ParamChangeStatus};
pub use layered::{InterventionMode, InterventionPlan, InterventionRecord, InterventionTrigger};
pub use model::{
    CovarianceMatrix, CovarianceView, Exposure, RiskModel, RiskModelCapability,
    RiskModelDeclaration, RiskModelId,
};
pub use pretrade::{
    ComplianceWindow, PreTradeCheck, PreTradeRule, PreTradeVerdict, SelfCrossGuard,
    SelfCrossMechanism, SelfCrossScope,
};
pub use report::{PredictedRealizedDiff, RiskAssessment};
pub use service::RiskService;
pub use stress::{
    CreditEvent, CreditEventChannel, CreditEventKind, CreditSeverity, EventRiskCalendar,
    EventRiskKind, RiskCalendarEvent, ScenarioLibrary, StressScenario, StressTestResult,
};
pub use style_neutral_risk::{
    ExposurePreprocessDeclaration, LedoitWolfDeclaration, StyleExposureInput, StyleExposureView,
    diagonal_variance_dense, diagonal_variance_masked, ewma_covariance_pairwise_psd,
    ledoit_wolf_dense, ledoit_wolf_pairwise_psd, sample_covariance_complete_case,
};

use alfars_contracts::domain_ids::audit::ApprovalId;
use alfars_contracts::domain_ids::strat_risk::NetPositionView;
use alfars_contracts::governance::decision_facts::{DecisionFact, RiskInterventionFact};
use alfars_core::time::{Clock, Timestamp};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub use alfars_contracts::governance::risk_exec_facts::RiskDecision;

/// Pure value-returning outcome of `RiskController::intervene`.
#[derive(Debug, Clone, PartialEq)]
pub struct InterventionOutcome {
    pub record: InterventionRecord,
    pub facts: Vec<DecisionFact>,
}

pub struct RiskState {
    pub breaker: BreakerState,
    pub params: HashMap<String, ParamChangeStatus>,
    pub interventions: Vec<InterventionRecord>,
    pub now: u64,
}

pub struct RiskController {
    pub state: Arc<Mutex<RiskState>>,
    constraints: Vec<constraints::ConstraintDecl>,
}

impl RiskController {
    pub fn new(clock: &dyn Clock) -> Self {
        let seed = clock.now().0;
        Self {
            state: Arc::new(Mutex::new(RiskState {
                breaker: BreakerState::Normal,
                params: HashMap::new(),
                interventions: Vec::new(),
                now: seed,
            })),
            constraints: Vec::new(),
        }
    }

    /// Inject constraint declarations at assembly time (cr-049; the only
    /// entry point for constraint values — I-05. Builder is an assembly
    /// entry, not a runtime setter).
    pub fn with_constraints(mut self, decls: Vec<constraints::ConstraintDecl>) -> Self {
        self.constraints = decls;
        self
    }

    fn lock_state(&self) -> Result<std::sync::MutexGuard<'_, RiskState>, RiskError> {
        self.state
            .lock()
            .map_err(|_| RiskError::ComputationFailed("risk controller state lock poisoned".into()))
    }

    fn lock_state_recover(&self) -> std::sync::MutexGuard<'_, RiskState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) // prod-check: allow-poison-recover
    }

    fn next_ts(&self) -> Timestamp {
        let mut st = self.lock_state_recover();
        st.now += 1;
        Timestamp(st.now)
    }

    pub fn evaluate_constraints(
        &self,
        budget: &PortfolioBudget,
        view: &NetPositionView,
        at: Timestamp,
    ) -> ConstraintEvaluation {
        constraints::evaluate(&self.constraints, budget, view, at)
    }

    pub fn pretrade(&self, check: &PreTradeCheck) -> PreTradeVerdict {
        let banned: Vec<PreTradeRule> = vec![PreTradeRule::RestrictedList, PreTradeRule::Margin];
        pretrade::run(check, &banned)
    }

    pub fn apply_breaker(&mut self, signal: &BreakerSignal) -> CircuitBreakerEvent {
        let at = self.next_ts();
        let mut st = self.lock_state_recover();
        let target = match signal {
            BreakerSignal::DiagTrigger { .. } => BreakerState::AdaptiveDefense,
            BreakerSignal::Drawdown { .. } => BreakerState::CircuitBreaker,
            BreakerSignal::MarginCall => BreakerState::ForcedDerisk,
            BreakerSignal::CapacityExceeded => BreakerState::ForcedDerisk,
            BreakerSignal::Manual { .. } => BreakerState::CircuitBreaker,
        };
        let from = st.breaker;
        let valid = breaker::transition(from, target);
        let (to, instruction) = if valid {
            st.breaker = target;
            (target, RiskDecision::Stop)
        } else {
            (from, RiskDecision::Pass)
        };
        CircuitBreakerEvent {
            at,
            from,
            to,
            signal: signal.clone(),
            instruction,
        }
    }

    pub fn run_stress(
        &self,
        scenario: &StressScenario,
        view: &NetPositionView,
        nav: f64,
    ) -> StressTestResult {
        let _ = view;
        stress::run(scenario, nav, self.next_ts())
    }

    pub fn intervene(&mut self, plan: &InterventionPlan) -> InterventionOutcome {
        let at = self.next_ts();
        let mut st = self.lock_state_recover();
        let record = InterventionRecord {
            plan: plan.clone(),
            at,
            executed: plan.actions.clone(),
            archive_id: None,
        };
        let facts = plan
            .actions
            .iter()
            .map(|action| {
                DecisionFact::RiskIntervention(RiskInterventionFact {
                    actor: "risk".into(),
                    at,
                    mode: plan.mode,
                    action: action.clone(),
                    approval: plan.approval.clone(),
                })
            })
            .collect();
        st.interventions.push(record.clone());
        InterventionOutcome { record, facts }
    }

    pub fn request_param_change(
        &mut self,
        req: &ParamChangeRequest,
    ) -> Result<ApprovalId, RiskError> {
        if req.approval.is_none() {
            return Err(RiskError::ApprovalRequired);
        }
        if req.relax_event.is_none() {
            return Err(RiskError::ApprovalRequired);
        }
        let mut st = self.lock_state()?;
        st.params
            .insert(req.param.clone(), ParamChangeStatus::Approved);
        req.approval.clone().ok_or(RiskError::ApprovalRequired)
    }

    pub fn check_capacity(&self, check: &CapacityCheck) -> CapacityVerdict {
        capacity::check(check)
    }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use alfars_contracts::domain_ids::strat_risk::RelaxEventId;
    use alfars_contracts::governance::risk_exec_facts::AccountId;
    use alfars_contracts::trading::exec::OrderId;
    use alfars_core::ids::InstrumentId;
    use alfars_core::time::{FrozenClock, Timestamp};

    fn controller() -> RiskController {
        RiskController::new(&FrozenClock::new(Timestamp(1)))
    }

    fn check() -> PreTradeCheck {
        PreTradeCheck {
            order: OrderId(1),
            account: AccountId(1),
            at: Timestamp(1),
            checks: vec![PreTradeRule::Misorder, PreTradeRule::RestrictedList],
        }
    }

    fn view_with(net: &[(u64, f64)]) -> NetPositionView {
        use alfars_contracts::domain_ids::strat_risk::{MergeMode, NetInstruction, aggregate};
        let insts: Vec<NetInstruction> = net
            .iter()
            .map(|(id, q)| NetInstruction {
                instrument: InstrumentId::new(*id),
                net_quantity: *q,
                contributors: vec![format!("book{id}")],
                structure: vec![(format!("book{id}"), *q)],
                mode: MergeMode::Net,
            })
            .collect();
        aggregate(&insts, Timestamp(1))
    }

    fn budget() -> PortfolioBudget {
        PortfolioBudget {
            total: 1000.0,
            allocations: Vec::new(),
            leverage_limit: None,
            turnover_limit: None,
            version: "v1".into(),
        }
    }

    fn decl(id: u64, kind: ConstraintKind, target: f64) -> ConstraintDecl {
        ConstraintDecl {
            id: ConstraintDeclId::new(id),
            name: format!("c{id}"),
            kind,
            target,
            tolerance: None,
            version: "v1".into(),
            source: "test".into(),
            group: None,
        }
    }

    #[test]
    fn risk_research_live_same_code() {
        let c = controller();
        let v1 = c.pretrade(&check());
        let v2 = c.pretrade(&check());
        assert_eq!(v1, v2, "same code path must give same verdict");
    }

    #[test]
    fn risk_consumes_diag_never_produces() {
        // Structural: no estimate/compute/measure verbs on RiskController.
        let c = controller();
        let _ = c.check_capacity(&CapacityCheck {
            strategy: alfars_contracts::domain_ids::strat_risk::StratId(0),
            capacity_report: CapacityReportId(1),
            aum: 1e8,
            market_adv: 1e7,
            position_vs_adv: 0.1,
            impact_alpha_ratio: None,
            at: Timestamp(1),
        });
    }

    #[test]
    fn risk_pretrade_unbypassable() {
        let c = controller();
        let v = c.pretrade(&check());
        assert!(matches!(
            v,
            PreTradeVerdict::Block {
                rule: PreTradeRule::RestrictedList,
                ..
            }
        ));
    }

    #[test]
    fn risk_interventions_all_audited() {
        let mut c = controller();
        let plan = InterventionPlan {
            mode: InterventionMode::PostClose,
            triggers: vec![],
            actions: vec![RiskDecision::Stop],
            approval: None,
        };
        let outcome = c.intervene(&plan);
        assert_eq!(c.state.lock().unwrap().interventions.len(), 1);
        assert_eq!(
            outcome.facts,
            vec![DecisionFact::RiskIntervention(RiskInterventionFact {
                actor: "risk".into(),
                at: outcome.record.at,
                mode: InterventionMode::PostClose,
                action: RiskDecision::Stop,
                approval: None,
            })],
            "intervention must emit structured DecisionFact"
        );
    }

    #[test]
    fn breaker_state_machine_valid() {
        assert!(breaker::transition(
            BreakerState::Normal,
            BreakerState::AdaptiveDefense
        ));
        assert!(breaker::transition(
            BreakerState::CircuitBreaker,
            BreakerState::Recovering
        ));
        assert!(breaker::transition(
            BreakerState::Recovering,
            BreakerState::Normal
        ));
        assert!(!breaker::transition(
            BreakerState::AdaptiveDefense,
            BreakerState::Normal
        ));
    }

    #[test]
    fn constraint_values_from_declarations_only() {
        // I-05: constraint values come from declarations/view only — risk
        // never hard-codes. value = Σ|q| for MaxLeverage, max|q| for
        // MaxPosition; threshold/tolerance from the declaration.
        let view = view_with(&[(1, 100.0), (2, -50.0)]);
        let b = budget();

        let c = controller().with_constraints(vec![decl(1, ConstraintKind::MaxLeverage, 150.0)]);
        let ev = c.evaluate_constraints(&b, &view, Timestamp(1));
        assert_eq!(ev.results.len(), 1);
        assert_eq!(ev.results[0].value, 150.0, "Σ|q| = 100 + 50");
        assert_eq!(ev.results[0].status, ConstraintStatus::Within);
        assert_eq!(ev.decision, RiskDecision::Pass);

        let c2 = controller().with_constraints(vec![decl(1, ConstraintKind::MaxLeverage, 100.0)]);
        let ev2 = c2.evaluate_constraints(&b, &view, Timestamp(1));
        assert_eq!(ev2.results[0].value, 150.0, "value stays view-derived");
        assert_eq!(ev2.results[0].status, ConstraintStatus::Violated);
        assert!(matches!(ev2.decision, RiskDecision::Block { .. }));

        let c3 = controller().with_constraints(vec![decl(2, ConstraintKind::MaxPosition, 60.0)]);
        let ev3 = c3.evaluate_constraints(&b, &view, Timestamp(1));
        assert_eq!(ev3.results[0].value, 100.0, "max|q| over instruments");
        assert_eq!(ev3.results[0].status, ConstraintStatus::Violated);
    }

    #[test]
    fn shared_risk_model_single_source() {
        let m = model::FixedRiskModel {
            id: RiskModelId(1),
            declaration: RiskModelDeclaration {
                name: "fixed".into(),
                version: "1".into(),
                capabilities: vec![RiskModelCapability::Covariance],
            },
            cov: CovarianceMatrix {
                dim: 2,
                data: vec![1.0, 0.0, 0.0, 1.0],
            },
            weights: vec![0.5, 0.5],
        };
        let a = m.estimate_cov(Timestamp(1)).unwrap();
        let b = m.estimate_cov(Timestamp(1)).unwrap();
        assert_eq!(a.covariance.data, b.covariance.data);
    }

    #[test]
    fn stress_not_self_validated() {
        // I-08: stress output is scenario-driven numbers only; risk never
        // produces its own validation verdict (validation belongs to diag).
        let c = controller();
        let view = view_with(&[]);
        let sc = crate::stress::StressScenario {
            name: "manual".into(),
            description: "manual shock".into(),
            factor_shocks: vec![("Beta".into(), -0.2)],
            volatility_multiplier: None,
            correlation_multiplier: None,
            event_calendar: None,
            credit_channel: None,
            source: "test".into(),
        };
        let r = c.run_stress(&sc, &view, 1000.0);
        assert_eq!(r.pre_shock_nav, 1000.0);
        assert_eq!(r.loss_amount, 200.0, "nav × |shock|");
        assert_eq!(r.post_shock_nav, 800.0);
        // Structural (compile-level): StressTestResult carries no
        // self-validation verdict field — only scenario/factor/loss/at.
        let _ = r.factor_losses.len();
    }

    #[test]
    fn capacity_gate_unbypassable() {
        let c = controller();
        let chk = CapacityCheck {
            strategy: alfars_contracts::domain_ids::strat_risk::StratId(0),
            capacity_report: CapacityReportId(1),
            aum: 1e8,
            market_adv: 1e7,
            position_vs_adv: 1.5,
            impact_alpha_ratio: None,
            at: Timestamp(1),
        };
        assert!(matches!(
            c.check_capacity(&chk),
            CapacityVerdict::Block { .. }
        ));
    }

    #[test]
    fn risk_multi_instance_isolated() {
        let mut c = controller();
        let d = controller();
        let plan = InterventionPlan {
            mode: InterventionMode::Intraday,
            triggers: vec![],
            actions: vec![RiskDecision::Stop],
            approval: None,
        };
        c.intervene(&plan);
        assert_eq!(
            d.state.lock().unwrap().interventions.len(),
            0,
            "controllers must not share state"
        );
    }

    #[test]
    fn risk_decisions_timestamped() {
        // I-11: every risk decision carries a Timestamp.
        let c = controller();
        let view = view_with(&[(1, 100.0)]);
        let b = budget();
        let ev = c.evaluate_constraints(&b, &view, Timestamp(7));
        assert_eq!(ev.at, Timestamp(7));

        let sc = crate::stress::StressScenario {
            name: "manual".into(),
            description: "d".into(),
            factor_shocks: vec![("Beta".into(), -0.1)],
            volatility_multiplier: None,
            correlation_multiplier: None,
            event_calendar: None,
            credit_channel: None,
            source: "test".into(),
        };
        let r = c.run_stress(&sc, &view, 100.0);
        assert!(r.at.0 > 0, "stress result timestamped");
    }

    #[test]
    fn param_change_requires_approval() {
        let mut c = controller();
        let req = ParamChangeRequest {
            param: "p".into(),
            old_value: "1".into(),
            new_value: "2".into(),
            requester: "u".into(),
            reason: "r".into(),
            relax_event: Some(RelaxEventId(1)),
            approval: None,
            status: ParamChangeStatus::Draft,
        };
        assert_eq!(
            c.request_param_change(&req),
            Err(RiskError::ApprovalRequired)
        );
    }

    #[test]
    fn stress_event_inputs_explicit() {
        // Options make absence explicit; no silent defaulting.
        let s = StressScenario {
            name: "x".into(),
            description: "d".into(),
            factor_shocks: vec![],
            volatility_multiplier: None,
            correlation_multiplier: None,
            event_calendar: None,
            credit_channel: None,
            source: "t".into(),
        };
        assert!(s.event_calendar.is_none() && s.credit_channel.is_none());
    }

    #[test]
    fn relax_approval_requires_opt_event() {
        let mut c = controller();
        let req = ParamChangeRequest {
            param: "p".into(),
            old_value: "1".into(),
            new_value: "2".into(),
            requester: "u".into(),
            reason: "r".into(),
            relax_event: None,
            approval: Some(ApprovalId(9)),
            status: ParamChangeStatus::Draft,
        };
        assert_eq!(
            c.request_param_change(&req),
            Err(RiskError::ApprovalRequired)
        );
    }

    #[test]
    fn capacity_input_from_executor_research() {
        let c = controller();
        let chk = CapacityCheck {
            strategy: alfars_contracts::domain_ids::strat_risk::StratId(0),
            capacity_report: CapacityReportId(3),
            aum: 1e8,
            market_adv: 1e7,
            position_vs_adv: 0.1,
            impact_alpha_ratio: None,
            at: Timestamp(1),
        };
        assert!(matches!(c.check_capacity(&chk), CapacityVerdict::Pass));
    }

    #[test]
    fn risk_readonly_interruption_idempotent() {
        // I-16: read-only methods rerun to the same numeric result.
        let c = controller();
        let view = view_with(&[(1, 100.0), (2, -50.0)]);
        let b = budget();
        let c = c.with_constraints(vec![decl(1, ConstraintKind::MaxLeverage, 150.0)]);
        let ev1 = c.evaluate_constraints(&b, &view, Timestamp(1));
        let ev2 = c.evaluate_constraints(&b, &view, Timestamp(1));
        assert_eq!(ev1, ev2, "evaluate rerun identical");

        let sc = crate::stress::StressScenario {
            name: "manual".into(),
            description: "d".into(),
            factor_shocks: vec![("Beta".into(), -0.2)],
            volatility_multiplier: None,
            correlation_multiplier: None,
            event_calendar: None,
            credit_channel: None,
            source: "test".into(),
        };
        let r1 = c.run_stress(&sc, &view, 1000.0);
        let r2 = c.run_stress(&sc, &view, 1000.0);
        assert_eq!(r1.pre_shock_nav, r2.pre_shock_nav);
        assert_eq!(r1.loss_amount, r2.loss_amount);
        assert_eq!(r1.post_shock_nav, r2.post_shock_nav);
    }

    #[test]
    fn constraint_not_computable_blocks() {
        // F-6: an undeclared-computable constraint must never pass silently.
        let c = controller();
        let view = view_with(&[]);
        let b = budget();
        let c = c.with_constraints(vec![decl(9, ConstraintKind::MaxTurnover, 0.1)]);
        let ev = c.evaluate_constraints(&b, &view, Timestamp(1));
        assert_eq!(ev.results[0].status, ConstraintStatus::NotComputable);
        assert!(ev.results[0].value.is_nan());
        assert!(matches!(
            ev.decision,
            RiskDecision::Block { ref reason } if reason.contains("not computable")
        ));
    }

    #[test]
    fn view_total_hand_locked_golden() {
        // Hand-locked golden: Σ|q| over net positions (100 + 50 + 25).
        let view = view_with(&[(1, 100.0), (2, -50.0), (3, 25.0)]);
        assert_eq!(crate::constraints::view_total(&view), 175.0);
        assert_eq!(
            crate::constraints::view_total(&view_with(&[])),
            0.0,
            "empty view totals zero"
        );
    }
}
