//! ADR-006 Wave 2: pure value-returning `DecisionFact` verification for `alfars-book`.

use alfars_book::{FeasibilityError, Optimizer, RelaxCategory, RelaxEvent, RelaxStep};
use alfars_contracts::domain_ids::audit::ApprovalId;
use alfars_contracts::governance::decision_facts::{DecisionFact, RelaxDecisionFact};
use alfars_core::time::Timestamp;

#[test]
fn book_relax_event_returns_structured_decision_fact_without_sink() {
    let opt = Optimizer::new();
    let base = RelaxEvent {
        at: Timestamp::from_micros(100),
        level: 1,
        step: RelaxStep {
            category: RelaxCategory::PositionCap,
            upper_limit: 0.9,
            requires_approval: true,
        },
        reason: "infeasible cap".into(),
        approval: None,
    };

    assert!(matches!(
        opt.build_relax_decision_fact(&base),
        Err(FeasibilityError::Declaration { .. })
    ));

    let approved = RelaxEvent {
        approval: Some(ApprovalId::new(7)),
        ..base
    };
    let fact = opt
        .build_relax_decision_fact(&approved)
        .expect("approved relax event builds DecisionFact");
    assert_eq!(
        fact,
        DecisionFact::RelaxDecision(RelaxDecisionFact {
            actor: "opt".into(),
            event_id: None,
            at: Timestamp::from_micros(100),
            level: 1,
            category: RelaxCategory::PositionCap,
            upper_limit: 0.9,
            requires_approval: true,
            reason: "infeasible cap".into(),
            approval: Some(ApprovalId::new(7)),
        })
    );

    let blank_reason = RelaxEvent {
        reason: "   ".into(),
        ..approved
    };
    assert!(matches!(
        opt.build_relax_decision_fact(&blank_reason),
        Err(FeasibilityError::Declaration { .. })
    ));
}
