//! W3 decision/family replay and candidate-alias pagination over `FactorWarehouseStore`
//! (ADR-018 Stage 2 — policy-quarantined inside `legacy::w2_diag`, `allowlist = ["alfars-lab"]`).

use std::collections::BTreeSet;
use std::io::Read;

use alfars_audit::{FactorDecisionEvent, FamilyDecisionEvent};
use alfars_contracts::domain_ids::diag::HypothesisFamilyId;
use alfars_contracts::domain_ids::expr::{FactorCandidateId, FactorReleaseId};
use alfars_contracts::domain_ids::warehouse::WarehouseArtifactId;
use alfars_expr::legacy::factor_warehouse::FactorCandidate;
use alfars_persistence::PersistenceError;
use serde::{Deserialize, Serialize};

use crate::store::FactorWarehouseStore;
use crate::types::{
    FamilyQueryIndexKind, FamilyQueryIndexValue, WarehouseArtifactManifest, WarehouseEntityKind,
    WarehousePayloadRef, WarehouseQuery, WarehouseRow,
};

use super::{
    CohortAttemptLink, FactorFamily, FactorFamilyAlias, FactorFamilyPolicy, HypothesisAttempt,
    OutOfSampleLedgerEntry,
};

fn replay_integrity(owner: &str, detail: impl Into<String>) -> PersistenceError {
    PersistenceError::Integrity(format!("{owner}: {}", detail.into()))
}

/// Canonical inline payload for `WarehouseEntityKind::CandidateAlias` rows.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateAliasRowPayload {
    pub format_version: u16,
    pub cohort_sequence: u64,
    pub candidate: FactorCandidate,
}

impl CandidateAliasRowPayload {
    pub fn new(cohort_sequence: u64, candidate: FactorCandidate) -> Result<Self, PersistenceError> {
        candidate
            .validate()
            .map_err(|error| replay_integrity("candidate alias", format!("{error:?}")))?;
        if cohort_sequence == 0 {
            return Err(replay_integrity(
                "candidate alias",
                "cohort sequence must be positive",
            ));
        }
        Ok(Self {
            format_version: 1,
            cohort_sequence,
            candidate,
        })
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, PersistenceError> {
        if self.format_version != 1 || self.cohort_sequence == 0 {
            return Err(replay_integrity("candidate alias", "invalid owner shape"));
        }
        self.candidate
            .validate()
            .map_err(|error| replay_integrity("candidate alias", format!("{error:?}")))?;
        serde_json::to_vec(self)
            .map_err(|error| replay_integrity("candidate alias encode", error.to_string()))
    }
}

/// Replayed W3 decision events and candidate aliases for one hypothesis family.
#[derive(Debug, Clone)]
pub struct ReplayedW3DecisionHistory {
    pub factor_events: Vec<FactorDecisionEvent>,
    pub family_events: Vec<FamilyDecisionEvent>,
    pub candidate_aliases: Vec<(u64, FactorCandidate)>,
}

/// Replayed W3 family metadata, current policy, attempts, links, and OOS ledger entries.
#[derive(Debug, Clone)]
pub struct ReplayedW3FamilyContext {
    pub family: FactorFamily,
    pub family_alias: FactorFamilyAlias,
    pub policy: FactorFamilyPolicy,
    pub attempts: Vec<HypothesisAttempt>,
    pub links: Vec<CohortAttemptLink>,
    pub out_of_sample_entries: Vec<OutOfSampleLedgerEntry>,
}

pub fn factor_decision_semantic_version(version: u16) -> Result<&'static str, PersistenceError> {
    match version {
        1 => Ok("factor-decision-event-1"),
        2 => Ok("factor-decision-event-2"),
        _ => Err(replay_integrity(
            "factor decision version",
            "unsupported Audit format",
        )),
    }
}

pub fn decode_factor_decision_row(
    row: &WarehouseRow,
) -> Result<FactorDecisionEvent, PersistenceError> {
    let event = FactorDecisionEvent::decode_canonical(&row.payload)
        .map_err(|error| replay_integrity("factor decision decode", error.to_string()))?;
    if row.semantic_version != factor_decision_semantic_version(event.format_version)? {
        return Err(replay_integrity(
            "factor decision version",
            "warehouse semantic token differs from Audit format",
        ));
    }
    Ok(event)
}

pub fn committed_rows_for_identity(
    store: &FactorWarehouseStore,
    entity_kind: WarehouseEntityKind,
    entity_id: &str,
    label: &str,
) -> Result<Vec<WarehouseRow>, PersistenceError> {
    match store.committed_entity_rows_exact(entity_kind, entity_id) {
        Ok(rows) => Ok(rows),
        Err(PersistenceError::NotFound) => Ok(Vec::new()),
        Err(error) => Err(replay_integrity(label, error.to_string())),
    }
}

pub fn read_committed_artifact(
    store: &FactorWarehouseStore,
    artifact_id: &WarehouseArtifactId,
    expected_kind: &str,
    expected_version: &str,
    expected_source: Option<&str>,
) -> Result<Vec<u8>, PersistenceError> {
    let rows = committed_rows_for_identity(
        store,
        WarehouseEntityKind::ArtifactCommit,
        artifact_id.as_str(),
        "W2 artifact commit lookup",
    )?;
    let [row] = rows.as_slice() else {
        return Err(replay_integrity(
            "W2 artifact commit lookup",
            "artifact commit is absent or ambiguous",
        ));
    };
    let manifest: WarehouseArtifactManifest = serde_json::from_slice(&row.payload)
        .map_err(|error| replay_integrity("W2 artifact manifest decode", error.to_string()))?;
    manifest
        .validate()
        .map_err(|error| replay_integrity("W2 artifact manifest", error.to_string()))?;
    if manifest.id != *artifact_id
        || manifest.artifact_kind != expected_kind
        || manifest.semantic_version != expected_version
        || expected_source.is_some_and(|source| manifest.source_fingerprint != source)
    {
        return Err(replay_integrity(
            "W2 artifact commit lookup",
            "artifact envelope mismatch",
        ));
    }
    let mut reader = store
        .open_artifact(artifact_id)
        .map_err(|error| replay_integrity("W2 artifact open", error.to_string()))?;
    let mut bytes = Vec::new();
    let expected_len = usize::try_from(manifest.total_uncompressed_bytes).map_err(|_| {
        PersistenceError::LimitExceeded("W2 artifact length exceeds addressable memory".to_string())
    })?;
    bytes.try_reserve_exact(expected_len).map_err(|_| {
        PersistenceError::LimitExceeded("W2 artifact replay allocation failed".into())
    })?;
    reader
        .read_to_end(&mut bytes)
        .map_err(|error| replay_integrity("W2 artifact read", error.to_string()))?;
    if bytes.len() as u64 != manifest.total_uncompressed_bytes {
        return Err(replay_integrity(
            "W2 artifact read",
            "artifact length mismatch",
        ));
    }
    Ok(bytes)
}

pub fn read_semantic_owner_row(
    store: &FactorWarehouseStore,
    row: &WarehouseRow,
    expected_artifact_kind: &str,
    expected_artifact_version: &str,
) -> Result<Vec<u8>, PersistenceError> {
    let reference = WarehousePayloadRef::decode_canonical(&row.payload)
        .map_err(|error| replay_integrity("W2 semantic payload ref", error.to_string()))?;
    if row.semantic_version != expected_artifact_version
        || row.source_fingerprint != reference.owner_fingerprint
        || reference.artifact_kind != expected_artifact_kind
        || reference.artifact_semantic_version != expected_artifact_version
    {
        return Err(replay_integrity(
            "W2 semantic lookup",
            "semantic row/ref dispatch mismatch",
        ));
    }
    read_committed_artifact(
        store,
        &reference.artifact_id,
        expected_artifact_kind,
        expected_artifact_version,
        Some(&reference.owner_fingerprint),
    )
}

pub fn read_semantic_owner(
    store: &FactorWarehouseStore,
    entity_kind: WarehouseEntityKind,
    entity_id: &str,
    expected_artifact_kind: &str,
    expected_artifact_version: &str,
) -> Result<Vec<u8>, PersistenceError> {
    let rows = committed_rows_for_identity(store, entity_kind, entity_id, "W2 semantic lookup")?;
    let [row] = rows.as_slice() else {
        return Err(replay_integrity(
            "W2 semantic lookup",
            "semantic owner is absent or ambiguous",
        ));
    };
    if row.entity_id != entity_id {
        return Err(replay_integrity(
            "W2 semantic lookup",
            "semantic row identity differs",
        ));
    }
    read_semantic_owner_row(
        store,
        row,
        expected_artifact_kind,
        expected_artifact_version,
    )
}

pub fn read_unique_inline_owner(
    store: &FactorWarehouseStore,
    entity_kind: WarehouseEntityKind,
    entity_id: &str,
    expected_semantic_version: &str,
) -> Result<WarehouseRow, PersistenceError> {
    let rows =
        committed_rows_for_identity(store, entity_kind, entity_id, "Phase One semantic lookup")?;
    if rows.len() != 1 {
        return Err(replay_integrity(
            "Phase One semantic lookup",
            "owner row is absent or ambiguous",
        ));
    }
    let row = rows.into_iter().next().ok_or_else(|| {
        replay_integrity("Phase One semantic lookup", "owner row unexpectedly absent")
    })?;
    if row.entity_id != entity_id || row.semantic_version != expected_semantic_version {
        return Err(replay_integrity(
            "Phase One semantic lookup",
            "owner row dispatch mismatch",
        ));
    }
    Ok(row)
}

/// Replay and validate all committed W3 decision events and candidate aliases for `family_id`.
pub fn replay_w3_decision_history(
    store: &FactorWarehouseStore,
    family_id: &HypothesisFamilyId,
) -> Result<ReplayedW3DecisionHistory, PersistenceError> {
    let mut factor_events = Vec::new();
    let mut family_events = Vec::new();
    let mut candidate_aliases = Vec::new();
    for kind in [
        WarehouseEntityKind::DecisionEvent,
        WarehouseEntityKind::CandidateAlias,
    ] {
        let mut after = None;
        loop {
            let page = match store.rows(&WarehouseQuery {
                entity_kind: Some(kind),
                entity_id: None,
                subject_id: None,
                family_id: Some(family_id.as_str().to_string()),
                cohort_id: None,
                after,
                limit: store.config().max_query_rows,
            }) {
                Ok(page) => page,
                Err(PersistenceError::NotFound) => break,
                Err(error) => {
                    return Err(replay_integrity("W3 history query", error.to_string()));
                }
            };
            for row in page.rows {
                match row.semantic_version.as_str() {
                    "factor-decision-event-1" | "factor-decision-event-2" => {
                        let event = decode_factor_decision_row(&row)?;
                        if row.entity_id != event.id.as_str()
                            || row.subject_id != event.release_id.as_str()
                            || row.event_sequence != event.sequence
                        {
                            return Err(replay_integrity(
                                "factor decision replay",
                                "row identity differs from the Audit owner",
                            ));
                        }
                        factor_events.push(event);
                    }
                    "family-decision-event-1" => {
                        let event = FamilyDecisionEvent::decode_canonical(&row.payload).map_err(
                            |error| replay_integrity("family decision replay", error.to_string()),
                        )?;
                        if row.entity_id != event.id.as_str()
                            || row.subject_id != event.family_id.as_str()
                            || row.event_sequence != event.sequence
                        {
                            return Err(replay_integrity(
                                "family decision replay",
                                "row identity differs from the Audit owner",
                            ));
                        }
                        family_events.push(event);
                    }
                    "factor-candidate-alias-1" => {
                        let alias: CandidateAliasRowPayload = serde_json::from_slice(&row.payload)
                            .map_err(|error| {
                                replay_integrity("candidate alias replay", error.to_string())
                            })?;
                        if alias.format_version != 1
                            || row.entity_id != alias.candidate.id.as_str()
                            || row.subject_id != alias.candidate.release_id.as_str()
                            || alias.encode_canonical()? != row.payload
                        {
                            return Err(replay_integrity(
                                "candidate alias replay",
                                "row identity differs from the Expr owner",
                            ));
                        }
                        candidate_aliases.push((alias.cohort_sequence, alias.candidate));
                    }
                    _ => {
                        return Err(replay_integrity(
                            "W3 history query",
                            "unknown decision/alias semantic version",
                        ));
                    }
                }
            }
            match page.next {
                Some(next) => after = Some(next),
                None => break,
            }
        }
    }
    factor_events.sort_unstable_by(|left, right| {
        left.release_id
            .cmp(&right.release_id)
            .then_with(|| left.sequence.cmp(&right.sequence))
    });
    family_events.sort_unstable_by_key(|event| event.sequence);
    candidate_aliases.sort_unstable_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| left.1.id.cmp(&right.1.id))
    });
    alfars_audit::replay_factor_decisions(&factor_events)
        .map_err(|error| replay_integrity("factor decision replay", error.to_string()))?;
    alfars_audit::replay_family_decisions(&family_events)
        .map_err(|error| replay_integrity("family decision replay", error.to_string()))?;
    Ok(ReplayedW3DecisionHistory {
        factor_events,
        family_events,
        candidate_aliases,
    })
}

pub fn read_family_owners<T>(
    store: &FactorWarehouseStore,
    family_id: &HypothesisFamilyId,
    entity_kind: WarehouseEntityKind,
    limit: usize,
    mut decode: impl FnMut(&WarehouseRow) -> Result<T, PersistenceError>,
) -> Result<Vec<T>, PersistenceError> {
    let mut owners = Vec::new();
    let mut seen = BTreeSet::new();
    let mut after = None;
    loop {
        let page = store
            .rows(&WarehouseQuery {
                entity_kind: Some(entity_kind),
                entity_id: None,
                subject_id: None,
                family_id: Some(family_id.as_str().to_string()),
                cohort_id: None,
                after,
                limit,
            })
            .map_err(|error| replay_integrity("factor family ledger query", error.to_string()))?;
        append_family_owners(&mut owners, &mut seen, page.rows, &mut decode)?;
        after = page.next;
        if after.is_none() {
            break;
        }
    }
    Ok(owners)
}

pub fn append_family_owners<T>(
    owners: &mut Vec<T>,
    seen: &mut BTreeSet<String>,
    rows: Vec<WarehouseRow>,
    decode: &mut impl FnMut(&WarehouseRow) -> Result<T, PersistenceError>,
) -> Result<(), PersistenceError> {
    owners.try_reserve(rows.len()).map_err(|_| {
        PersistenceError::LimitExceeded("factor family ledger allocation failed".into())
    })?;
    for row in rows {
        if !seen.insert(row.entity_id.clone()) {
            return Err(replay_integrity(
                "W2 semantic lookup",
                "semantic owner is ambiguous",
            ));
        }
        owners.push(decode(&row)?);
    }
    Ok(())
}

/// Replay the current W3 family context (family, alias, active policy, attempts, links, OOS entries).
pub fn replay_w3_family_context(
    store: &FactorWarehouseStore,
    history: &ReplayedW3DecisionHistory,
    family_id: &HypothesisFamilyId,
) -> Result<Option<ReplayedW3FamilyContext>, PersistenceError> {
    if history.family_events.is_empty() {
        return Ok(None);
    }
    let current = alfars_audit::replay_family_decisions(&history.family_events)
        .map_err(|error| replay_integrity("factor family replay", error.to_string()))?;
    let [(current_family, current_policy)] = current.as_slice() else {
        return Err(replay_integrity(
            "factor family replay",
            "namespace does not resolve exactly one family",
        ));
    };
    if current_family != family_id {
        return Err(replay_integrity(
            "factor family replay",
            "current family differs from the requested family",
        ));
    }
    let alias_id = history
        .family_events
        .iter()
        .filter_map(|event| event.alias_id.as_ref().map(|id| (event.sequence, id)))
        .max_by_key(|(sequence, _)| *sequence)
        .map(|(_, id)| id)
        .ok_or_else(|| replay_integrity("factor family replay", "family alias is absent"))?;
    let family = FactorFamily::decode_canonical(&read_semantic_owner(
        store,
        WarehouseEntityKind::Family,
        family_id.as_str(),
        "factor-family",
        "factor-family-1",
    )?)
    .map_err(|error| replay_integrity("factor family decode", format!("{error:?}")))?;
    let family_alias = FactorFamilyAlias::decode_canonical(&read_semantic_owner(
        store,
        WarehouseEntityKind::FamilyAlias,
        alias_id.as_str(),
        "factor-family-alias",
        "factor-family-alias-1",
    )?)
    .map_err(|error| replay_integrity("factor family alias decode", format!("{error:?}")))?;
    let policy = FactorFamilyPolicy::decode_canonical(&read_semantic_owner(
        store,
        WarehouseEntityKind::FamilyPolicy,
        current_policy.as_str(),
        "factor-family-policy",
        "factor-family-policy-1",
    )?)
    .map_err(|error| replay_integrity("factor family policy decode", format!("{error:?}")))?;
    if family.id != *family_id
        || family_alias.family_id != *family_id
        || policy.family_id != *family_id
        || policy.id != *current_policy
    {
        return Err(replay_integrity(
            "factor family replay",
            "family/alias/current-policy owner join failed",
        ));
    }

    let mut attempts = read_family_owners(
        store,
        family_id,
        WarehouseEntityKind::HypothesisAttempt,
        store.config().max_query_rows,
        |row| {
            let owner = HypothesisAttempt::decode_canonical(&read_semantic_owner_row(
                store,
                row,
                "factor-hypothesis-attempt",
                "factor-hypothesis-attempt-1",
            )?)
            .map_err(|error| replay_integrity("factor attempt decode", format!("{error:?}")))?;
            if owner.id.as_str() != row.entity_id || &owner.family_id != family_id {
                return Err(replay_integrity(
                    "factor attempt decode",
                    "owner identity/family differs from row",
                ));
            }
            Ok(owner)
        },
    )?;
    attempts.sort_unstable_by(|left, right| left.id.cmp(&right.id));
    attempts.dedup_by(|left, right| left.id == right.id);
    let mut links = read_family_owners(
        store,
        family_id,
        WarehouseEntityKind::CohortAttemptLink,
        store.config().max_query_rows,
        |row| {
            let owner = CohortAttemptLink::decode_canonical(&read_semantic_owner_row(
                store,
                row,
                "factor-cohort-attempt-link",
                "factor-cohort-attempt-link-1",
            )?)
            .map_err(|error| replay_integrity("factor cohort link decode", format!("{error:?}")))?;
            if owner.id.as_str() != row.entity_id
                || attempts
                    .binary_search_by(|attempt| attempt.id.cmp(&owner.attempt_id))
                    .is_err()
            {
                return Err(replay_integrity(
                    "factor cohort link decode",
                    "owner identity/family attempt differs from row",
                ));
            }
            Ok(owner)
        },
    )?;
    links.sort_unstable_by(|left, right| left.id.cmp(&right.id));
    links.dedup_by(|left, right| left.id == right.id);
    let mut out_of_sample_entries = read_family_owners(
        store,
        family_id,
        WarehouseEntityKind::OutOfSampleLedgerEntry,
        store.config().max_query_rows,
        |row| {
            let owner = OutOfSampleLedgerEntry::decode_canonical(&read_semantic_owner_row(
                store,
                row,
                "factor-oos-ledger-entry",
                "factor-oos-ledger-entry-1",
            )?)
            .map_err(|error| replay_integrity("factor OOS decode", format!("{error:?}")))?;
            if owner.id.as_str() != row.entity_id || &owner.family_id != family_id {
                return Err(replay_integrity(
                    "factor OOS decode",
                    "owner identity/family differs from row",
                ));
            }
            Ok(owner)
        },
    )?;
    out_of_sample_entries.sort_unstable_by(|left, right| left.id.cmp(&right.id));
    out_of_sample_entries.dedup_by(|left, right| left.id == right.id);
    Ok(Some(ReplayedW3FamilyContext {
        family,
        family_alias,
        policy,
        attempts,
        links,
        out_of_sample_entries,
    }))
}

/// Paginate committed synonym candidate aliases registered under `release_id`.
pub fn factor_warehouse_aliases(
    store: &FactorWarehouseStore,
    release_id: &FactorReleaseId,
    after_candidate_id: Option<&FactorCandidateId>,
    limit: usize,
) -> Result<Vec<FactorCandidate>, PersistenceError> {
    if limit == 0 || limit > store.config().max_query_rows {
        return Err(PersistenceError::LimitExceeded(
            "factor alias limit is outside the configured bound".to_string(),
        ));
    }
    let view = store
        .committed_view()
        .map_err(|error| replay_integrity("factor alias view", error.to_string()))?;
    let mut after = after_candidate_id.map(|id| {
        let mut key = release_id.as_str().as_bytes().to_vec();
        key.extend_from_slice(id.as_str().as_bytes());
        key
    });
    if after.is_none() {
        let mut predecessor = release_id.as_str().as_bytes().to_vec();
        predecessor.extend_from_slice(&[b'0'; 64]);
        after = Some(predecessor);
    }
    let page = view
        .query_family_index_after_key(
            &view.head().family_id,
            FamilyQueryIndexKind::CandidateAliases,
            after,
            limit,
        )
        .map_err(|error| replay_integrity("factor alias query", error.to_string()))?;
    let mut aliases = Vec::new();
    for entry in page.entries {
        if !entry.key.starts_with(release_id.as_str().as_bytes()) {
            break;
        }
        let FamilyQueryIndexValue::ImmutableRow { entity_id, .. } =
            FamilyQueryIndexValue::decode(&entry.value)
                .map_err(|error| replay_integrity("factor alias value", error.to_string()))?
        else {
            return Err(replay_integrity(
                "factor alias value",
                "wrong index value kind",
            ));
        };
        let row = read_unique_inline_owner(
            store,
            WarehouseEntityKind::CandidateAlias,
            &entity_id,
            "factor-candidate-alias-1",
        )?;
        let payload: CandidateAliasRowPayload = serde_json::from_slice(&row.payload)
            .map_err(|error| replay_integrity("factor alias decode", error.to_string()))?;
        if payload.candidate.release_id != *release_id || payload.encode_canonical()? != row.payload
        {
            return Err(replay_integrity(
                "factor alias decode",
                "alias owner join failed",
            ));
        }
        aliases.push(payload.candidate);
    }
    Ok(aliases)
}
