//! Breaker state machine (risk-surface §1.4; algo constraints A-03).

use alfars_contracts::domain_ids::audit::ApprovalId;
use alfars_contracts::governance::decision_facts::{BreakerVerdictFact, DecisionFact};
use alfars_core::time::Timestamp;

use super::RiskDecision;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakerState {
    Normal,
    AdaptiveDefense,
    ForcedDerisk,
    CircuitBreaker,
    Recovering,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DisposalLadder {
    pub steps: Vec<DisposalStep>,
    pub version: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum DisposalStep {
    Warn,
    Reduce {
        ratio: f64,
    },
    Suspend {
        duration: alfars_core::time::Duration,
    },
    Close,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BreakerSignal {
    // DEBT-081: risk->diag cycle — DiagReportId sinks below both at the cycle-breaking batch.
    DiagTrigger {
        report_id: alfars_contracts::domain_ids::diag::DiagReportId,
        ladder: Option<DisposalLadder>,
    },
    Drawdown {
        value: f64,
    },
    MarginCall,
    CapacityExceeded,
    Manual {
        approval_id: ApprovalId,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct CircuitBreakerEvent {
    pub at: Timestamp,
    pub from: BreakerState,
    pub to: BreakerState,
    pub signal: BreakerSignal,
    pub instruction: RiskDecision,
}

impl CircuitBreakerEvent {
    /// Convert this breaker transition verdict into a strongly-typed L0 `DecisionFact`.
    pub fn to_decision_fact(&self) -> DecisionFact {
        let approval = match &self.signal {
            BreakerSignal::Manual { approval_id } => Some(approval_id.clone()),
            _ => None,
        };
        DecisionFact::BreakerVerdict(BreakerVerdictFact {
            actor: "risk".into(),
            at: self.at,
            from_state: breaker_state_label(self.from).into(),
            to_state: breaker_state_label(self.to).into(),
            transitioned: self.from != self.to,
            instruction: self.instruction.clone(),
            approval,
        })
    }
}

fn breaker_state_label(state: BreakerState) -> &'static str {
    match state {
        BreakerState::Normal => "normal",
        BreakerState::AdaptiveDefense => "adaptive_defense",
        BreakerState::ForcedDerisk => "forced_derisk",
        BreakerState::CircuitBreaker => "circuit_breaker",
        BreakerState::Recovering => "recovering",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryStep {
    ReviewDiag,
    ReviewPositions,
    ReduceExposure,
    Resume,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryStatus {
    Open,
    InProgress,
    Complete,
    Failed,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecoveryRitual {
    pub required_steps: Vec<RecoveryStep>,
    pub approval: ApprovalId,
    pub status: RecoveryStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarginCallState {
    Monitor,
    Warning,
    MarginCall,
    ForcedClose,
    Resolved,
}

/// Valid transitions only; recovery requires Recovering + ritual (I-04).
pub fn transition(from: BreakerState, to: BreakerState) -> bool {
    matches!(
        (from, to),
        (BreakerState::Normal, BreakerState::AdaptiveDefense)
            | (BreakerState::AdaptiveDefense, BreakerState::ForcedDerisk)
            | (BreakerState::ForcedDerisk, BreakerState::CircuitBreaker)
            | (BreakerState::CircuitBreaker, BreakerState::Recovering)
            | (BreakerState::Recovering, BreakerState::Normal)
            | (BreakerState::Normal, BreakerState::ForcedDerisk)
            | (BreakerState::Normal, BreakerState::CircuitBreaker)
    )
}
