//! Strongly-typed L0 decision facts returned by pure L2 engines (`alfars-risk`,
//! `alfars-book`) and persisted by L3 orchestrators (`alfars-lab`) into `alfars-audit`.

use serde::{Deserialize, Serialize};

use crate::domain_ids::audit::ApprovalId;
use crate::domain_ids::strat_risk::RelaxEventId;
use crate::governance::risk_exec_facts::{InterventionMode, RiskDecision};
use alfars_core::time::Timestamp;

/// Relaxation ladder category shared between `alfars-book` and L0 `DecisionFact`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelaxCategory {
    PositionCap,
    GroupCap,
    FactorExposure,
    Turnover,
    Leverage,
}

/// Structured fact emitted by `alfars-risk` for each executed intervention action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiskInterventionFact {
    pub actor: String,
    pub at: Timestamp,
    pub mode: InterventionMode,
    pub action: RiskDecision,
    pub approval: Option<ApprovalId>,
}

/// Structured fact emitted by `alfars-book` when a constraint-relaxation ladder step triggers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelaxDecisionFact {
    pub actor: String,
    pub event_id: Option<RelaxEventId>,
    pub at: Timestamp,
    pub level: usize,
    pub category: RelaxCategory,
    pub upper_limit: f64,
    pub requires_approval: bool,
    pub reason: String,
    pub approval: Option<ApprovalId>,
}

/// Structured fact emitted by `alfars-risk` when a circuit-breaker verdict is evaluated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BreakerVerdictFact {
    pub actor: String,
    pub at: Timestamp,
    pub from_state: String,
    pub to_state: String,
    pub transitioned: bool,
    pub instruction: RiskDecision,
    pub approval: Option<ApprovalId>,
}

/// Pure value-returning decision fact emitted by L2 engines for L3 audit persistence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DecisionFact {
    RiskIntervention(RiskInterventionFact),
    RelaxDecision(RelaxDecisionFact),
    BreakerVerdict(BreakerVerdictFact),
}

impl DecisionFact {
    #[must_use]
    pub fn actor(&self) -> &str {
        match self {
            Self::RiskIntervention(f) => &f.actor,
            Self::RelaxDecision(f) => &f.actor,
            Self::BreakerVerdict(f) => &f.actor,
        }
    }

    #[must_use]
    pub const fn at(&self) -> Timestamp {
        match self {
            Self::RiskIntervention(f) => f.at,
            Self::RelaxDecision(f) => f.at,
            Self::BreakerVerdict(f) => f.at,
        }
    }

    #[must_use]
    pub const fn approval(&self) -> Option<&ApprovalId> {
        match self {
            Self::RiskIntervention(f) => f.approval.as_ref(),
            Self::RelaxDecision(f) => f.approval.as_ref(),
            Self::BreakerVerdict(f) => f.approval.as_ref(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decision_fact_json_roundtrip() {
        let fact = DecisionFact::RelaxDecision(RelaxDecisionFact {
            actor: "opt".into(),
            event_id: Some(RelaxEventId(7)),
            at: Timestamp(42),
            level: 1,
            category: RelaxCategory::PositionCap,
            upper_limit: 0.9,
            requires_approval: true,
            reason: "infeasible".into(),
            approval: Some(ApprovalId::new(9)),
        });
        let encoded = serde_json::to_string(&fact).expect("serialize");
        let decoded: DecisionFact = serde_json::from_str(&encoded).expect("deserialize");
        assert_eq!(decoded, fact);
        assert_eq!(decoded.actor(), "opt");
        assert_eq!(decoded.at(), Timestamp(42));
        assert_eq!(decoded.approval(), Some(&ApprovalId::new(9)));
    }
}
