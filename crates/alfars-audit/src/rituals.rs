//! Rituals: tickets, incidents and false-positive closure (audit-surface §1.7;
//! algo A-07).

use alfars_core::temporal::Timestamp;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RitualKind {
    AlertResponse,
    IncidentReview,
    RecoveryDrill,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RitualStatus {
    Open,
    Confirmed,
    Resolved,
    FalsePositive,
    Escalated,
    Closed,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RitualTicket {
    pub ticket_id: String,
    pub kind: RitualKind,
    pub status: RitualStatus,
    pub owner: String,
    pub at: Timestamp,
    pub timeline: Vec<Timestamp>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IncidentEvent {
    pub at: Timestamp,
    pub kind: String,
    pub detail: String,
    pub source_id: Option<super::ArchiveId>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IncidentReview {
    pub review_id: String,
    pub incident: String,
    pub timeline: Vec<IncidentEvent>,
    pub root_causes: Vec<String>,
    pub actions: Vec<String>,
    pub owner: String,
    pub status: RitualStatus,
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::{AuditEngine, SignerHandle};
    use alfars_core::ids::StorageHandle;
    use alfars_core::temporal::FrozenClock;

    #[test]
    fn ritual_false_positive_closed() {
        let mut e = AuditEngine::new(
            &FrozenClock::new(Timestamp(1)),
            SignerHandle::new(),
            StorageHandle(1),
        );
        let ticket = RitualTicket {
            ticket_id: "t1".into(),
            kind: RitualKind::AlertResponse,
            status: RitualStatus::FalsePositive,
            owner: "ops".into(),
            at: Timestamp(1),
            timeline: vec![],
        };
        e.record_ritual(&ticket).unwrap();
        let history = e.state.lock().unwrap();
        assert!(history.rituals["t1"].contains(&RitualStatus::FalsePositive));
    }
}
