//! Read-only audit query surface (ADR-017).

use std::sync::{Arc, Mutex};

use alfars_contracts::domain_ids::audit::ArchiveId;
use alfars_core::time::{DateRange, Timestamp};

use crate::event::{AuditEventKind, AuditPayload, SignedAuditEvent};
use crate::state::{AuditState, covers, lock_state_recover};

/// Read-only filter over live or archived signed audit events.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AuditQuery {
    pub period: Option<DateRange>,
    pub kinds: Vec<AuditEventKind>,
    pub actor: Option<String>,
    pub subject: Option<String>,
    pub archive_id: Option<ArchiveId>,
    pub limit: Option<usize>,
}

/// Read-only query result carrying real logical clock timestamp `query_at` and explicit
/// degradation reporting.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditResult {
    pub events: Vec<SignedAuditEvent>,
    /// Total matching events prior to applying `AuditQuery::limit`.
    pub total: usize,
    /// Engine's current/latest logical clock timestamp (`Timestamp(st.now.max(1))`,
    /// guaranteed unconditionally non-zero `>= 1`).
    pub query_at: Timestamp,
    /// Explicit degradation notice whenever `index_degraded` or a recovered poisoned lock
    /// occurred; `None` under healthy operation.
    pub degraded: Option<String>,
}

/// Crate-internal query executor invoked exclusively by `AuditEngine::query`.
pub(crate) fn run_query(state: &Arc<Mutex<AuditState>>, query: &AuditQuery) -> AuditResult {
    let (st, lock_poisoned) = lock_state_recover(state);
    let query_at = Timestamp(st.now.max(1));
    let source: Vec<SignedAuditEvent> = match query.archive_id {
        Some(id) => st
            .archives
            .get(&id.0)
            .map(|(_, _, evs)| evs.clone())
            .unwrap_or_default(),
        None => st.events.clone(),
    };
    let degraded = match (st.index_degraded, lock_poisoned) {
        (true, true) => {
            Some("index lag detected and audit state lock poisoned; results recovered".to_string())
        }
        (true, false) => Some("index lag detected; results not silently lost".to_string()),
        (false, true) => Some("audit state lock poisoned; results recovered".to_string()),
        (false, false) => None,
    };
    drop(st);

    let mut filtered: Vec<SignedAuditEvent> = source
        .into_iter()
        .filter(|e| {
            if !query.kinds.is_empty() && !query.kinds.contains(&e.kind) {
                return false;
            }
            if let Some(actor) = &query.actor
                && &e.actor != actor
            {
                return false;
            }
            if let Some(period) = &query.period
                && !covers(period, e.at)
            {
                return false;
            }
            if let Some(subject) = &query.subject
                && !payload_subject(&e.payload).contains(subject)
                && !e.actor.contains(subject)
            {
                return false;
            }
            true
        })
        .collect();
    let total = filtered.len();
    if let Some(limit) = query.limit {
        filtered.truncate(limit);
    }
    AuditResult {
        events: filtered,
        total,
        query_at,
        degraded,
    }
}

fn payload_subject(payload: &AuditPayload) -> String {
    match payload {
        AuditPayload::Other(s) => s.clone(),
        AuditPayload::ArtifactPromotion(b) => format!(
            "artifact-promotion {} {} {}->{}",
            b.kind.as_str(),
            b.closure_id,
            b.source_namespace,
            b.target_namespace
        ),
        AuditPayload::Structured {
            schema,
            payload_json,
        } => format!("{schema} {payload_json}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::AuditEngine;
    use crate::event::{AuditEventKind, AuditPayload, SignerHandle};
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
            &AuditEventKind::ParamChange,
            "algo",
            &AuditPayload::Other("o1".into()),
        )
        .unwrap();
        e.state.lock().unwrap().index_degraded = true;
        let res = e.query(&AuditQuery::default());
        assert!(res.degraded.is_some(), "degradation must be explicit");
        assert_eq!(res.total, 1, "results must not be silently dropped");
        assert!(res.query_at.0 >= res.events[0].at.0);
    }

    #[test]
    fn audit_multi_instance_indexed() {
        let mut e = engine();
        e.append(
            &AuditEventKind::ParamChange,
            "market-a",
            &AuditPayload::Other("a1".into()),
        )
        .unwrap();
        e.append(
            &AuditEventKind::ParamChange,
            "market-b",
            &AuditPayload::Other("b1".into()),
        )
        .unwrap();
        let res = e.query(&AuditQuery {
            actor: Some("market-a".into()),
            ..AuditQuery::default()
        });
        assert_eq!(res.total, 1);
        assert_eq!(res.events[0].actor, "market-a");
    }

    #[test]
    fn audit_query_at_nonzero_and_structured_subject_matches() {
        let mut e = AuditEngine::new(
            &FrozenClock::new(Timestamp(0)),
            SignerHandle::new(),
            StorageHandle(1),
        );
        let empty = e.query(&AuditQuery::default());
        assert_eq!(empty.query_at, Timestamp(1));

        let ev = e
            .append(
                &AuditEventKind::ResearchCoordination,
                "distributed-coordinator",
                &AuditPayload::Structured {
                    schema: "alfars.distributed.research_coordination.v1".into(),
                    payload_json: r#"{"wave":"w-42"}"#.into(),
                },
            )
            .unwrap();
        let res = e.query(&AuditQuery {
            kinds: vec![AuditEventKind::ResearchCoordination],
            subject: Some("w-42".into()),
            ..AuditQuery::default()
        });
        assert_eq!(res.total, 1);
        assert_eq!(res.events[0].event_id, ev.event_id);
        assert!(res.query_at >= ev.at);
    }

    #[test]
    fn audit_poisoned_lock_reports_degraded() {
        let e = engine();
        let state_ref = Arc::clone(&e.state);
        let _ = std::thread::spawn(move || {
            let _guard = state_ref.lock().unwrap();
            panic!("intentional poison for query recovery test");
        })
        .join();
        let res = e.query(&AuditQuery::default());
        assert!(
            res.degraded
                .as_deref()
                .is_some_and(|msg| msg.contains("poisoned")),
            "poisoned lock must surface in AuditResult::degraded"
        );
    }
}
