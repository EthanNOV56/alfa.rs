//! Audit query surface (audit-surface §1.3; algo A-03).

use alfars_core::time::Timestamp;
use std::sync::{Arc, Mutex};

use super::AuditState;
use super::event::{AuditEventKind, EventId, SignedAuditEvent};

#[derive(Debug, Clone, PartialEq)]
pub struct AuditQuery {
    pub period: Option<alfars_core::time::DateRange>,
    pub kinds: Vec<AuditEventKind>,
    pub actor: Option<String>,
    pub subject: Option<String>,
    pub consumer: Option<String>,
    pub archive_id: Option<super::archive::ArchiveId>,
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AuditResult {
    pub events: Vec<SignedAuditEvent>,
    pub total: usize,
    pub query_at: Timestamp,
    pub consumer_progress: Option<ConsumerProgress>,
    pub degraded: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConsumerProgress {
    pub consumer: String,
    pub last_processed: Option<EventId>,
    pub lag: Option<usize>,
    pub at: Timestamp,
}

pub fn run_query(state: &Arc<Mutex<AuditState>>, query: &AuditQuery) -> AuditResult {
    let (st, lock_poisoned) = super::lock_state_recover(state);
    let source: Vec<SignedAuditEvent> = match query.archive_id {
        Some(id) => st
            .archives
            .get(&id.0)
            .map(|(_, _, evs)| evs.clone())
            .unwrap_or_default(),
        None => st.events.clone(),
    };
    let mut filtered: Vec<SignedAuditEvent> = source
        .into_iter()
        .filter(|e| {
            if !query.kinds.is_empty() && !query.kinds.contains(&e.kind) {
                return false;
            }
            match &query.actor {
                Some(actor) if &e.actor != actor => return false,
                _ => {}
            }
            match &query.period {
                Some(period) if !super::covers(period, e.at) => return false,
                _ => {}
            }
            match &query.subject {
                Some(subject)
                    if !payload_subject(&e.payload).contains(subject)
                        && !e.actor.contains(subject) =>
                {
                    return false;
                }
                _ => {}
            }
            true
        })
        .collect();
    let total = filtered.len();
    if let Some(limit) = query.limit {
        filtered.truncate(limit);
    }
    let consumer_progress = query.consumer.as_ref().map(|c| {
        let last = st.consumers.get(c).copied();
        let lag = last.map(|id| {
            let idx = st.events.iter().position(|e| e.event_id == id).unwrap_or(0) + 1;
            st.events.len().saturating_sub(idx)
        });
        ConsumerProgress {
            consumer: c.clone(),
            last_processed: last,
            lag,
            at: Timestamp(0),
        }
    });
    let degraded = match (st.index_degraded, lock_poisoned) {
        (true, true) => {
            Some("index lag detected and audit state lock poisoned; results recovered".to_string())
        }
        (true, false) => Some("index lag detected; results not silently lost".to_string()),
        (false, true) => Some("audit state lock poisoned; results recovered".to_string()),
        (false, false) => None,
    };
    AuditResult {
        events: filtered,
        total,
        query_at: Timestamp(0),
        consumer_progress,
        degraded,
    }
}

fn payload_subject(payload: &super::event::AuditPayload) -> String {
    match payload {
        super::event::AuditPayload::Human(d) => format!("{} {}", d.decision_id, d.subject),
        super::event::AuditPayload::Data(d) => d.dataset.0.to_string(),
        super::event::AuditPayload::DecisionFact(f) => match f {
            alfars_contracts::governance::decision_facts::DecisionFact::RiskIntervention(v) => {
                format!("risk-intervention {}", v.actor)
            }
            alfars_contracts::governance::decision_facts::DecisionFact::RelaxDecision(v) => {
                format!("relax-decision {} {}", v.level, v.reason)
            }
            alfars_contracts::governance::decision_facts::DecisionFact::BreakerVerdict(v) => {
                format!("breaker-verdict {}->{}", v.from_state, v.to_state)
            }
        },
        super::event::AuditPayload::Other(s) => s.clone(),
        super::event::AuditPayload::Recon(r) => r.entry_id.clone(),
        super::event::AuditPayload::Security(s) => format!("{:?}", s.kind),
        super::event::AuditPayload::ArtifactPromotion(b) => format!(
            "artifact-promotion {} {} {}->{}",
            b.kind.as_str(),
            b.closure_id,
            b.source_namespace,
            b.target_namespace
        ),
        _ => String::new(),
    }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::{AuditEngine, AuditEventKind, AuditPayload, AuditQuery, SignerHandle};
    use alfars_core::ids::StorageHandle;
    use alfars_core::time::FrozenClock;

    fn engine() -> AuditEngine {
        AuditEngine::new(
            &FrozenClock::new(Timestamp(1)),
            SignerHandle::new(),
            StorageHandle(1),
        )
    }

    #[test]
    fn audit_index_degradation_explicit() {
        let mut e = engine();
        e.append(
            &AuditEventKind::OrderSubmitted,
            "algo",
            &AuditPayload::Other("o1".into()),
        )
        .unwrap();
        e.state.lock().unwrap().index_degraded = true;
        let q = AuditQuery {
            period: None,
            kinds: vec![],
            actor: None,
            subject: None,
            consumer: None,
            archive_id: None,
            limit: None,
        };
        let res = e.query(&q);
        assert!(res.degraded.is_some(), "degradation must be explicit");
        assert_eq!(res.total, 1, "results must not be silently dropped");
    }

    #[test]
    fn audit_multi_instance_indexed() {
        let mut e = engine();
        e.append(
            &AuditEventKind::OrderSubmitted,
            "market-a",
            &AuditPayload::Other("a1".into()),
        )
        .unwrap();
        e.append(
            &AuditEventKind::OrderSubmitted,
            "market-b",
            &AuditPayload::Other("b1".into()),
        )
        .unwrap();
        let q = AuditQuery {
            period: None,
            kinds: vec![],
            actor: Some("market-a".into()),
            subject: None,
            consumer: None,
            archive_id: None,
            limit: None,
        };
        let res = e.query(&q);
        assert_eq!(res.total, 1);
        assert_eq!(res.events[0].actor, "market-a");
    }

    #[test]
    fn consumer_progress_queryable() {
        let mut e = engine();
        e.append(
            &AuditEventKind::Fill,
            "algo",
            &AuditPayload::Other("f1".into()),
        )
        .unwrap();
        e.append(
            &AuditEventKind::Fill,
            "algo",
            &AuditPayload::Other("f2".into()),
        )
        .unwrap();
        let last = e.state.lock().unwrap().events.last().unwrap().event_id;
        e.state
            .lock()
            .unwrap()
            .consumers
            .insert("diag".into(), last);
        let q = AuditQuery {
            period: None,
            kinds: vec![],
            actor: None,
            subject: None,
            consumer: Some("diag".into()),
            archive_id: None,
            limit: None,
        };
        let res = e.query(&q);
        let progress = res.consumer_progress.expect("consumer progress");
        assert_eq!(progress.last_processed, Some(last));
        assert_eq!(progress.lag, Some(0));
    }
}
