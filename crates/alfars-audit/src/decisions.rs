//! Human decisions (audit-surface §1.4; algo A-05).

use alfars_core::time::Timestamp;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DecisionType {
    DeployToProduction,
    OverrideDiagnosticFlag,
    ExtendPaperPeriod,
    EmergencyDeactivation,
    ReactivateFromInactive,
    ManualArchive,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DecisionStatement {
    pub decision_id: String,
    pub subject: String,
    pub at: Timestamp,
    pub user: String,
    pub decision_type: DecisionType,
    pub rationale: String,
    pub risk_acknowledgment: String,
    pub mitigation_plan: Option<String>,
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::{AuditEngine, AuditError, SignerHandle};
    use alfars_core::ids::StorageHandle;
    use alfars_core::time::FrozenClock;

    #[test]
    fn decision_validation_rules() {
        let mut e = AuditEngine::new(
            &FrozenClock::new(Timestamp(1)),
            SignerHandle::new(),
            StorageHandle(1),
        );
        let short = DecisionStatement {
            decision_id: "d1".into(),
            subject: "f".into(),
            at: Timestamp(1),
            user: "u".into(),
            decision_type: DecisionType::ManualArchive,
            rationale: "too short".into(),
            risk_acknowledgment: "a".into(),
            mitigation_plan: None,
        };
        assert_eq!(
            e.register_decision(&short),
            Err(AuditError::ValidationFailed)
        );
        let ok = DecisionStatement {
            rationale: "this rationale is definitely long enough to pass validation".into(),
            ..short
        };
        assert!(e.register_decision(&ok).is_ok());
    }
}
