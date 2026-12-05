//! ADR-006 Wave 2: pure value-returning `DecisionFact` verification for `alfars-risk`.

use alfars_contracts::domain_ids::audit::ApprovalId;
use alfars_contracts::governance::decision_facts::{
    BreakerVerdictFact, DecisionFact, RiskInterventionFact,
};
use alfars_core::time::{FrozenClock, Timestamp};
use alfars_risk::{
    BreakerSignal, InterventionMode, InterventionPlan, RiskController, RiskDecision,
};

#[test]
fn risk_intervene_returns_structured_decision_facts_without_sink() {
    let mut ctrl = RiskController::new(&FrozenClock::new(Timestamp(10)));
    let plan = InterventionPlan {
        mode: InterventionMode::PostClose,
        triggers: vec![],
        actions: vec![
            RiskDecision::Stop,
            RiskDecision::Block {
                reason: "drawdown limit".into(),
            },
        ],
        approval: Some(ApprovalId::new(42)),
    };

    let outcome = ctrl.intervene(&plan);
    assert_eq!(outcome.record.at, Timestamp(11));
    assert_eq!(outcome.facts.len(), 2);
    assert_eq!(
        outcome.facts[0],
        DecisionFact::RiskIntervention(RiskInterventionFact {
            actor: "risk".into(),
            at: Timestamp(11),
            mode: InterventionMode::PostClose,
            action: RiskDecision::Stop,
            approval: Some(ApprovalId::new(42)),
        })
    );
    assert_eq!(
        outcome.facts[1],
        DecisionFact::RiskIntervention(RiskInterventionFact {
            actor: "risk".into(),
            at: Timestamp(11),
            mode: InterventionMode::PostClose,
            action: RiskDecision::Block {
                reason: "drawdown limit".into(),
            },
            approval: Some(ApprovalId::new(42)),
        })
    );
}

#[test]
fn breaker_event_converts_to_structured_decision_fact() {
    let mut ctrl = RiskController::new(&FrozenClock::new(Timestamp(20)));
    let event = ctrl.apply_breaker(&BreakerSignal::Manual {
        approval_id: ApprovalId::new(9),
    });
    assert_eq!(
        event.to_decision_fact(),
        DecisionFact::BreakerVerdict(BreakerVerdictFact {
            actor: "risk".into(),
            at: Timestamp(21),
            from_state: "normal".into(),
            to_state: "circuit_breaker".into(),
            transitioned: true,
            instruction: RiskDecision::Stop,
            approval: Some(ApprovalId::new(9)),
        })
    );
}
