//! Family query-index B-tree DTOs, pagination cursors, orphan audit DTOs, and projection validators.

use std::collections::BTreeMap;
use std::io::Write;

use alfars_contracts::domain_ids::warehouse::{WarehouseArtifactId, WarehouseBatchId};
use alfars_persistence::PersistenceError;
use serde::{Deserialize, Serialize};

use super::manifests::{
    CanonicalArtifactEncoder, WarehouseArtifactManifest, WarehouseEntityKind, WarehouseRow,
};
use super::metrics::{
    ARTIFACT_CHUNK_BYTES, Canonical, QUERY_INDEX_FANOUT, WAREHOUSE_FORMAT_VERSION, hex_digest,
    integrity, validate_nonempty_canonical, validate_sha256_hex, validate_sha256_hex_bytes,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseQueryRoots {
    pub current_releases: WarehouseArtifactId,
    pub decision_history: WarehouseArtifactId,
    pub candidate_aliases: WarehouseArtifactId,
    pub publication_order: WarehouseArtifactId,
    pub entity_lookup: WarehouseArtifactId,
    pub dependency_reverse: WarehouseArtifactId,
    pub reachable_artifacts: WarehouseArtifactId,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilyQueryIndexEntry {
    pub key: Vec<u8>,
    pub value: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilyQueryIndexCursor {
    pub(crate) inner: FamilyQueryIndexCursorInner,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FamilyQueryIndexCursorInner {
    pub(crate) query_fingerprint: String,
    pub(crate) kind: FamilyQueryIndexKind,
    pub(crate) exclusive_key: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilyQueryIndexPage {
    pub entries: Vec<FamilyQueryIndexEntry>,
    pub next: Option<FamilyQueryIndexCursor>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FamilyQueryIndexKind {
    CurrentReleases,
    DecisionHistory,
    CandidateAliases,
    PublicationOrder,
    EntityLookup,
    DependencyReverse,
    ReachableArtifacts,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum FamilyQueryIndexValue {
    CurrentRelease {
        decision_event_id: String,
        decision_payload_sha256: String,
        alias_count: u64,
        display_candidate_id: String,
        sorted_tags: Vec<String>,
        alias_projection_fingerprint: String,
    },
    ImmutableRow {
        entity_kind: WarehouseEntityKind,
        entity_id: String,
        payload_sha256: String,
    },
}

impl FamilyQueryIndexValue {
    pub fn encode(&self) -> Result<Vec<u8>, PersistenceError> {
        self.validate()?;
        serde_json::to_vec(self)
            .map_err(|error| integrity(format!("query-index value encode failed: {error}")))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, PersistenceError> {
        let value: Self = serde_json::from_slice(bytes)
            .map_err(|error| integrity(format!("query-index value decode failed: {error}")))?;
        value.validate()?;
        if value.encode()?.as_slice() != bytes {
            return Err(integrity("query-index value is not canonically encoded"));
        }
        Ok(value)
    }

    fn validate(&self) -> Result<(), PersistenceError> {
        match self {
            Self::CurrentRelease {
                decision_event_id,
                decision_payload_sha256,
                display_candidate_id,
                sorted_tags,
                alias_projection_fingerprint,
                ..
            } => {
                for (name, value) in [
                    ("decision event id", decision_event_id),
                    ("decision payload hash", decision_payload_sha256),
                    ("display candidate id", display_candidate_id),
                    ("alias projection fingerprint", alias_projection_fingerprint),
                ] {
                    validate_sha256_hex(value, name)?;
                }
                if sorted_tags
                    .iter()
                    .any(|tag| validate_nonempty_canonical(tag, "release tag").is_err())
                    || sorted_tags.windows(2).any(|pair| pair[0] >= pair[1])
                {
                    return Err(integrity(
                        "current-release tags must be canonical, sorted, and unique",
                    ));
                }
            }
            Self::ImmutableRow {
                entity_id,
                payload_sha256,
                ..
            } => {
                validate_sha256_hex(entity_id, "query-index entity id")?;
                validate_sha256_hex(payload_sha256, "query-index payload hash")?;
            }
        }
        Ok(())
    }
}

impl FamilyQueryIndexKind {
    pub(crate) fn tag(self) -> u16 {
        match self {
            Self::CurrentReleases => 1,
            Self::DecisionHistory => 2,
            Self::CandidateAliases => 3,
            Self::PublicationOrder => 4,
            Self::EntityLookup => 5,
            Self::DependencyReverse => 6,
            Self::ReachableArtifacts => 7,
        }
    }

    pub(crate) fn from_tag(tag: u16) -> Result<Self, PersistenceError> {
        match tag {
            1 => Ok(Self::CurrentReleases),
            2 => Ok(Self::DecisionHistory),
            3 => Ok(Self::CandidateAliases),
            4 => Ok(Self::PublicationOrder),
            5 => Ok(Self::EntityLookup),
            6 => Ok(Self::DependencyReverse),
            7 => Ok(Self::ReachableArtifacts),
            _ => Err(integrity("query-index kind tag is unknown")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FamilyQueryIndexNode {
    pub format_version: u16,
    pub kind: FamilyQueryIndexKind,
    pub level: u16,
    pub ordered_keys: Vec<Vec<u8>>,
    pub ordered_values: Vec<Vec<u8>>,
    pub ordered_children: Vec<WarehouseArtifactId>,
    pub subtree_entry_count: u64,
    pub deterministic_fingerprint: String,
}

impl FamilyQueryIndexNode {
    pub fn empty(kind: FamilyQueryIndexKind) -> Self {
        let mut canonical = Canonical::domain(b"alfars.family-query-index-node\0");
        canonical.u16(kind.tag());
        canonical.u16(0);
        canonical.u64(0);
        canonical.u64(0);
        canonical.u64(0);
        canonical.u64(0);
        Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            kind,
            level: 0,
            ordered_keys: Vec::new(),
            ordered_values: Vec::new(),
            ordered_children: Vec::new(),
            subtree_entry_count: 0,
            deterministic_fingerprint: hex_digest(canonical.finish()),
        }
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION
            || self.ordered_keys.len() > QUERY_INDEX_FANOUT
            || self.ordered_keys.windows(2).any(|pair| pair[0] >= pair[1])
            || self
                .ordered_keys
                .iter()
                .any(|key| validate_query_index_key(self.kind, key).is_err())
        {
            return Err(integrity(
                "query-index node has invalid version/order/fanout",
            ));
        }
        if self.level == 0 {
            if self.ordered_values.len() != self.ordered_keys.len()
                || !self.ordered_children.is_empty()
                || self.subtree_entry_count != self.ordered_keys.len() as u64
                || self
                    .ordered_values
                    .iter()
                    .any(|value| validate_query_index_value(self.kind, value).is_err())
            {
                return Err(integrity("query-index leaf shape is invalid"));
            }
        } else if !self.ordered_values.is_empty()
            || self.ordered_children.len() != self.ordered_keys.len() + 1
            || self.ordered_children.len() > QUERY_INDEX_FANOUT
            || self.subtree_entry_count == 0
        {
            return Err(integrity("query-index branch shape is invalid"));
        }
        let mut canonical = Canonical::domain(b"alfars.family-query-index-node\0");
        canonical.u16(self.kind.tag());
        canonical.u16(self.level);
        canonical.len(self.ordered_keys.len())?;
        for key in &self.ordered_keys {
            canonical.bytes(key)?;
        }
        canonical.len(self.ordered_values.len())?;
        for value in &self.ordered_values {
            canonical.bytes(value)?;
        }
        canonical.len(self.ordered_children.len())?;
        for child in &self.ordered_children {
            canonical.string(child.as_str())?;
        }
        canonical.u64(self.subtree_entry_count);
        if self.deterministic_fingerprint != hex_digest(canonical.finish()) {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }

    pub(crate) fn leaf(
        kind: FamilyQueryIndexKind,
        ordered_keys: Vec<Vec<u8>>,
        ordered_values: Vec<Vec<u8>>,
    ) -> Result<Self, PersistenceError> {
        let subtree_entry_count = u64::try_from(ordered_keys.len()).map_err(|_| {
            PersistenceError::LimitExceeded("query-index leaf count overflow".into())
        })?;
        Self::assemble(
            kind,
            0,
            ordered_keys,
            ordered_values,
            Vec::new(),
            subtree_entry_count,
        )
    }

    pub(crate) fn branch(
        kind: FamilyQueryIndexKind,
        level: u16,
        ordered_keys: Vec<Vec<u8>>,
        ordered_children: Vec<WarehouseArtifactId>,
        subtree_entry_count: u64,
    ) -> Result<Self, PersistenceError> {
        if level == 0 {
            return Err(integrity("query-index branch level must be positive"));
        }
        Self::assemble(
            kind,
            level,
            ordered_keys,
            Vec::new(),
            ordered_children,
            subtree_entry_count,
        )
    }

    pub(crate) fn assemble(
        kind: FamilyQueryIndexKind,
        level: u16,
        ordered_keys: Vec<Vec<u8>>,
        ordered_values: Vec<Vec<u8>>,
        ordered_children: Vec<WarehouseArtifactId>,
        subtree_entry_count: u64,
    ) -> Result<Self, PersistenceError> {
        let mut canonical = Canonical::domain(b"alfars.family-query-index-node\0");
        canonical.u16(kind.tag());
        canonical.u16(level);
        canonical.len(ordered_keys.len())?;
        for key in &ordered_keys {
            canonical.bytes(key)?;
        }
        canonical.len(ordered_values.len())?;
        for value in &ordered_values {
            canonical.bytes(value)?;
        }
        canonical.len(ordered_children.len())?;
        for child in &ordered_children {
            canonical.string(child.as_str())?;
        }
        canonical.u64(subtree_entry_count);
        let node = Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            kind,
            level,
            ordered_keys,
            ordered_values,
            ordered_children,
            subtree_entry_count,
            deterministic_fingerprint: hex_digest(canonical.finish()),
        };
        node.validate()?;
        Ok(node)
    }
}

pub(crate) struct FamilyQueryIndexNodeEncoder {
    kind: String,
    source_fingerprint: String,
    bytes: Vec<u8>,
}

impl FamilyQueryIndexNodeEncoder {
    pub(crate) fn new(node: &FamilyQueryIndexNode) -> Result<Self, PersistenceError> {
        node.validate()?;
        let bytes = serde_json::to_vec(node)
            .map_err(|error| integrity(format!("query-index node encode failed: {error}")))?;
        Ok(Self {
            kind: format!("family-query-index-node-{}", node.kind.tag()),
            source_fingerprint: node.deterministic_fingerprint.clone(),
            bytes,
        })
    }
}

impl CanonicalArtifactEncoder for FamilyQueryIndexNodeEncoder {
    fn artifact_kind(&self) -> &str {
        &self.kind
    }

    fn semantic_version(&self) -> &str {
        "family-query-index-node-v1"
    }

    fn source_fingerprint(&self) -> &str {
        &self.source_fingerprint
    }

    fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError> {
        sink.write_all(&self.bytes)
            .map_err(|error| integrity(format!("query-index node write failed: {error}")))
    }
}

pub(crate) struct StoredQueryIndexNode {
    pub(crate) id: WarehouseArtifactId,
    pub(crate) node: FamilyQueryIndexNode,
    pub(crate) first_key: Vec<u8>,
}

pub(crate) enum QueryIndexInsertResult {
    Single(StoredQueryIndexNode),
    Split {
        left: StoredQueryIndexNode,
        right: StoredQueryIndexNode,
    },
}

impl WarehouseQueryRoots {
    pub fn derive(
        current_releases: WarehouseArtifactId,
        decision_history: WarehouseArtifactId,
        candidate_aliases: WarehouseArtifactId,
        publication_order: WarehouseArtifactId,
        entity_lookup: WarehouseArtifactId,
        dependency_reverse: WarehouseArtifactId,
        reachable_artifacts: WarehouseArtifactId,
    ) -> Result<Self, PersistenceError> {
        let mut canonical = Canonical::domain(b"alfars.warehouse-query-roots\0");
        canonical.string(current_releases.as_str())?;
        canonical.string(decision_history.as_str())?;
        canonical.string(candidate_aliases.as_str())?;
        canonical.string(publication_order.as_str())?;
        canonical.string(entity_lookup.as_str())?;
        canonical.string(dependency_reverse.as_str())?;
        canonical.string(reachable_artifacts.as_str())?;
        Ok(Self {
            current_releases,
            decision_history,
            candidate_aliases,
            publication_order,
            entity_lookup,
            dependency_reverse,
            reachable_artifacts,
            deterministic_fingerprint: hex_digest(canonical.finish()),
        })
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        let expected = Self::derive(
            self.current_releases.clone(),
            self.decision_history.clone(),
            self.candidate_aliases.clone(),
            self.publication_order.clone(),
            self.entity_lookup.clone(),
            self.dependency_reverse.clone(),
            self.reachable_artifacts.clone(),
        )?;
        if self != &expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarehouseQuery {
    pub entity_kind: Option<WarehouseEntityKind>,
    pub entity_id: Option<String>,
    pub subject_id: Option<String>,
    pub family_id: Option<String>,
    pub cohort_id: Option<String>,
    pub after: Option<WarehouseCursor>,
    pub limit: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarehouseCursor {
    pub(crate) inner: WarehouseCursorInner,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WarehouseCursorInner {
    Publication {
        query_fingerprint: String,
        publication_id: String,
        ordinal: u32,
        entity_kind: WarehouseEntityKind,
        entity_id: String,
        event_sequence: u64,
    },
    DependencyReverse {
        query_fingerprint: String,
        subject_id: String,
        entity_kind: WarehouseEntityKind,
        entity_id: String,
        publication_id: String,
        ordinal: u32,
    },
    EntityLookup {
        query_fingerprint: String,
        entity_kind: WarehouseEntityKind,
        entity_id: String,
        publication_id: String,
        ordinal: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarehousePage {
    pub rows: Vec<WarehouseRow>,
    pub next: Option<WarehouseCursor>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WarehousePublicationGeneration {
    pub(crate) format_version: u16,
    pub(crate) generation: u64,
    pub(crate) deterministic_fingerprint: String,
}

impl WarehousePublicationGeneration {
    pub(crate) fn new(generation: u64) -> Result<Self, PersistenceError> {
        let mut canonical = Canonical::domain(b"alfars.warehouse-publication-generation\0");
        canonical.u16(WAREHOUSE_FORMAT_VERSION);
        canonical.u64(generation);
        Ok(Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            generation,
            deterministic_fingerprint: hex_digest(canonical.finish()),
        })
    }

    pub(crate) fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION || self != &Self::new(self.generation)? {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarehouseOrphanAuditPage {
    pub snapshot_fingerprint: String,
    pub publication_generation: u64,
    pub head_set_fingerprint: String,
    pub scanned_candidate_count: u64,
    pub referenced_ordinary_artifact_count: u64,
    pub referenced_query_index_node_count: u64,
    pub total_orphan_ordinary_artifact_count: u64,
    pub total_orphan_query_index_node_count: u64,
    pub total_orphan_batch_count: u64,
    pub orphan_objects: Vec<WarehouseOrphanObjectEntry>,
    pub orphan_batches: Vec<WarehouseOrphanBatchEntry>,
    pub done: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseOrphanObjectEntry {
    pub artifact_id: WarehouseArtifactId,
    pub kind: WarehouseOrphanObjectKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarehouseOrphanObjectKind {
    OrdinaryArtifact,
    QueryIndexNode,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseOrphanBatchEntry {
    pub batch_id: WarehouseBatchId,
    pub state: WarehouseOrphanBatchState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarehouseOrphanBatchState {
    CompletePair,
    BatchOnly,
    ManifestOnly,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "value")]
pub(crate) enum WarehouseOrphanSnapshotEntry {
    Object(WarehouseOrphanObjectEntry),
    Batch(WarehouseOrphanBatchEntry),
}

pub(crate) fn validate_query_index_key(
    kind: FamilyQueryIndexKind,
    key: &[u8],
) -> Result<(), PersistenceError> {
    let validate_hex_bytes = |bytes: &[u8]| {
        if bytes.len() != 64
            || !bytes
                .iter()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
        {
            return Err(integrity(
                "query-index key contains a noncanonical stable id",
            ));
        }
        Ok(())
    };
    match kind {
        FamilyQueryIndexKind::CurrentReleases => validate_hex_bytes(key),
        FamilyQueryIndexKind::DecisionHistory => {
            if key.len() != 136 {
                return Err(integrity("decision-history key has the wrong width"));
            }
            validate_hex_bytes(&key[..64])?;
            let sequence = u64::from_be_bytes(
                key[64..72]
                    .try_into()
                    .map_err(|_| integrity("decision-history sequence decode failed"))?,
            );
            if sequence == 0 {
                return Err(integrity("decision-history sequence must be positive"));
            }
            validate_hex_bytes(&key[72..])
        }
        FamilyQueryIndexKind::CandidateAliases => {
            if key.len() != 128 {
                return Err(integrity("candidate-alias key has the wrong width"));
            }
            validate_hex_bytes(&key[..64])?;
            validate_hex_bytes(&key[64..])
        }
        FamilyQueryIndexKind::PublicationOrder => {
            if key.len() != 142 {
                return Err(integrity("publication-order key has the wrong width"));
            }
            validate_hex_bytes(&key[..64])?;
            WarehouseEntityKind::from_tag(u16::from_be_bytes(
                key[68..70]
                    .try_into()
                    .map_err(|_| integrity("publication entity-kind decode failed"))?,
            ))?;
            validate_hex_bytes(&key[70..134])
        }
        FamilyQueryIndexKind::EntityLookup => {
            if key.len() != 134 {
                return Err(integrity("entity-lookup key has the wrong width"));
            }
            WarehouseEntityKind::from_tag(u16::from_be_bytes(
                key[..2]
                    .try_into()
                    .map_err(|_| integrity("entity kind decode failed"))?,
            ))?;
            validate_hex_bytes(&key[2..66])?;
            validate_hex_bytes(&key[66..130])
        }
        FamilyQueryIndexKind::DependencyReverse => {
            if key.len() != 198 {
                return Err(integrity("dependency-reverse key has the wrong width"));
            }
            validate_hex_bytes(&key[..64])?;
            WarehouseEntityKind::from_tag(u16::from_be_bytes(
                key[64..66]
                    .try_into()
                    .map_err(|_| integrity("dependency kind decode failed"))?,
            ))?;
            validate_hex_bytes(&key[66..130])?;
            validate_hex_bytes(&key[130..194])
        }
        FamilyQueryIndexKind::ReachableArtifacts => validate_hex_bytes(key),
    }
}

pub(crate) fn validate_query_index_seek_key(
    kind: FamilyQueryIndexKind,
    key: &[u8],
) -> Result<(), PersistenceError> {
    if kind == FamilyQueryIndexKind::DecisionHistory
        && key.len() == 136
        && key[64..72] == 0_u64.to_be_bytes()
        && key[72..].iter().all(|byte| *byte == b'0')
    {
        return validate_sha256_hex_bytes(&key[..64]);
    }
    validate_query_index_key(kind, key)
}

pub(crate) fn canonical_empty_query_root(
    kind: FamilyQueryIndexKind,
) -> Result<WarehouseArtifactId, PersistenceError> {
    let node = FamilyQueryIndexNode::empty(kind);
    let encoder = FamilyQueryIndexNodeEncoder::new(&node)?;
    Ok(WarehouseArtifactManifest::plan(&encoder, ARTIFACT_CHUNK_BYTES as u64)?.id)
}

pub(crate) fn validate_candidate_alias_projection(
    rows: &[WarehouseRow],
    entries: &[FamilyQueryIndexEntry],
) -> Result<(), PersistenceError> {
    let mut expected = rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::CandidateAlias)
        .map(|row| {
            let mut key = row.subject_id.as_bytes().to_vec();
            key.extend_from_slice(row.entity_id.as_bytes());
            let value = FamilyQueryIndexValue::ImmutableRow {
                entity_kind: row.entity_kind,
                entity_id: row.entity_id.clone(),
                payload_sha256: row.payload_sha256.clone(),
            }
            .encode()?;
            Ok(FamilyQueryIndexEntry { key, value })
        })
        .collect::<Result<Vec<_>, PersistenceError>>()?;
    expected.sort_by(|left, right| left.key.cmp(&right.key));
    if entries != expected {
        return Err(integrity(
            "candidate-alias projection is not owner-complete for semantic rows",
        ));
    }
    Ok(())
}

pub(crate) fn validate_w3_audit_projection(
    rows: &[WarehouseRow],
    current_entries: &[FamilyQueryIndexEntry],
    history_entries: &[FamilyQueryIndexEntry],
) -> Result<(), PersistenceError> {
    if current_entries
        .windows(2)
        .any(|pair| pair[0].key >= pair[1].key)
        || history_entries
            .windows(2)
            .any(|pair| pair[0].key >= pair[1].key)
    {
        return Err(integrity(
            "W3 Audit projection keys must be strictly byte-sorted",
        ));
    }

    let decisions = rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::DecisionEvent)
        .collect::<Vec<_>>();
    if decisions.is_empty() {
        return Err(integrity(
            "W3 Audit projection requires at least one decision row",
        ));
    }
    let mut expected_history = decisions
        .iter()
        .map(|row| {
            let mut key = row.subject_id.as_bytes().to_vec();
            key.extend_from_slice(&row.event_sequence.to_be_bytes());
            key.extend_from_slice(row.entity_id.as_bytes());
            let value = FamilyQueryIndexValue::ImmutableRow {
                entity_kind: WarehouseEntityKind::DecisionEvent,
                entity_id: row.entity_id.clone(),
                payload_sha256: row.payload_sha256.clone(),
            }
            .encode()?;
            Ok(FamilyQueryIndexEntry { key, value })
        })
        .collect::<Result<Vec<_>, PersistenceError>>()?;
    expected_history.sort_by(|left, right| left.key.cmp(&right.key));
    if history_entries != expected_history {
        return Err(integrity(
            "decision-history projection is not owner-complete for decision rows",
        ));
    }

    let mut latest_factor_decisions = BTreeMap::<&str, &WarehouseRow>::new();
    for row in decisions.into_iter().filter(|row| {
        matches!(
            row.semantic_version.as_str(),
            "factor-decision-event-1" | "factor-decision-event-2"
        )
    }) {
        let slot = latest_factor_decisions
            .entry(row.subject_id.as_str())
            .or_insert(row);
        if row.event_sequence > slot.event_sequence {
            *slot = row;
        }
    }
    for entry in current_entries {
        validate_query_index_key(FamilyQueryIndexKind::CurrentReleases, &entry.key)?;
        validate_query_index_value(FamilyQueryIndexKind::CurrentReleases, &entry.value)?;
    }
    for (release_id, row) in latest_factor_decisions {
        let entry = current_entries
            .iter()
            .find(|entry| entry.key == release_id.as_bytes())
            .ok_or_else(|| {
                integrity("current-release projection omits the latest factor decision")
            })?;
        if !matches!(
            FamilyQueryIndexValue::decode(&entry.value)?,
            FamilyQueryIndexValue::CurrentRelease {
                decision_event_id,
                decision_payload_sha256,
                ..
            } if decision_event_id == row.entity_id
                && decision_payload_sha256 == row.payload_sha256
        ) {
            return Err(PersistenceError::FingerprintMismatch);
        }
    }
    Ok(())
}

pub(crate) fn generic_row_index_entries(
    rows: &[WarehouseRow],
    kind: FamilyQueryIndexKind,
) -> Result<Vec<FamilyQueryIndexEntry>, PersistenceError> {
    if !matches!(
        kind,
        FamilyQueryIndexKind::PublicationOrder
            | FamilyQueryIndexKind::EntityLookup
            | FamilyQueryIndexKind::DependencyReverse
    ) {
        return Err(integrity("row index requested for a non-row tree"));
    }
    let mut entries = rows
        .iter()
        .map(|row| {
            row.validate_published()?;
            let key = match kind {
                FamilyQueryIndexKind::PublicationOrder => {
                    let mut key = row.publication_id.as_bytes().to_vec();
                    key.extend_from_slice(&row.ordinal.to_be_bytes());
                    key.extend_from_slice(&row.entity_kind.tag().to_be_bytes());
                    key.extend_from_slice(row.entity_id.as_bytes());
                    key.extend_from_slice(&row.event_sequence.to_be_bytes());
                    key
                }
                FamilyQueryIndexKind::EntityLookup => {
                    let mut key = row.entity_kind.tag().to_be_bytes().to_vec();
                    key.extend_from_slice(row.entity_id.as_bytes());
                    key.extend_from_slice(row.publication_id.as_bytes());
                    key.extend_from_slice(&row.ordinal.to_be_bytes());
                    key
                }
                FamilyQueryIndexKind::DependencyReverse => {
                    let mut key = row.subject_id.as_bytes().to_vec();
                    key.extend_from_slice(&row.entity_kind.tag().to_be_bytes());
                    key.extend_from_slice(row.entity_id.as_bytes());
                    key.extend_from_slice(row.publication_id.as_bytes());
                    key.extend_from_slice(&row.ordinal.to_be_bytes());
                    key
                }
                _ => return Err(integrity("row index requested for a non-row tree")),
            };
            let value = serde_json::to_vec(row)
                .map_err(|error| integrity(format!("indexed row encode failed: {error}")))?;
            validate_query_index_key(kind, &key)?;
            validate_query_index_value(kind, &value)?;
            Ok(FamilyQueryIndexEntry { key, value })
        })
        .collect::<Result<Vec<_>, PersistenceError>>()?;
    entries.sort_by(|left, right| left.key.cmp(&right.key));
    if entries.windows(2).any(|pair| pair[0].key == pair[1].key) {
        return Err(PersistenceError::Collision(
            "generic row index contains a duplicate key".to_string(),
        ));
    }
    Ok(entries)
}

pub(crate) fn reachable_artifact_index_entries(
    rows: &[WarehouseRow],
) -> Result<Vec<FamilyQueryIndexEntry>, PersistenceError> {
    let mut entries = rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::ArtifactCommit)
        .map(|row| {
            let manifest: WarehouseArtifactManifest = serde_json::from_slice(&row.payload)
                .map_err(|error| integrity(format!("artifact manifest decode failed: {error}")))?;
            manifest.validate()?;
            if manifest.id.as_str() != row.entity_id {
                return Err(integrity("artifact row id does not match its manifest"));
            }
            let value = serde_json::to_vec(&manifest)
                .map_err(|error| integrity(format!("artifact manifest encode failed: {error}")))?;
            Ok(FamilyQueryIndexEntry {
                key: manifest.id.as_str().as_bytes().to_vec(),
                value,
            })
        })
        .collect::<Result<Vec<_>, PersistenceError>>()?;
    entries.sort_by(|left, right| left.key.cmp(&right.key));
    entries.dedup_by(|left, right| left.key == right.key && left.value == right.value);
    if entries.windows(2).any(|pair| pair[0].key == pair[1].key) {
        return Err(PersistenceError::Collision(
            "artifact id maps to different manifests".to_string(),
        ));
    }
    Ok(entries)
}

pub(crate) fn validate_query_index_value(
    kind: FamilyQueryIndexKind,
    bytes: &[u8],
) -> Result<(), PersistenceError> {
    if matches!(
        kind,
        FamilyQueryIndexKind::PublicationOrder
            | FamilyQueryIndexKind::EntityLookup
            | FamilyQueryIndexKind::DependencyReverse
    ) {
        let row: WarehouseRow = serde_json::from_slice(bytes)
            .map_err(|error| integrity(format!("indexed row decode failed: {error}")))?;
        row.validate_published()?;
        if serde_json::to_vec(&row)
            .map_err(|error| integrity(format!("indexed row encode failed: {error}")))?
            != bytes
        {
            return Err(integrity("indexed row is not canonical"));
        }
        return Ok(());
    }
    if kind == FamilyQueryIndexKind::ReachableArtifacts {
        let manifest: WarehouseArtifactManifest = serde_json::from_slice(bytes)
            .map_err(|error| integrity(format!("indexed manifest decode failed: {error}")))?;
        manifest.validate()?;
        if serde_json::to_vec(&manifest)
            .map_err(|error| integrity(format!("indexed manifest encode failed: {error}")))?
            != bytes
        {
            return Err(integrity("indexed artifact manifest is not canonical"));
        }
        return Ok(());
    }
    let value = FamilyQueryIndexValue::decode(bytes)?;
    match (kind, value) {
        (FamilyQueryIndexKind::CurrentReleases, FamilyQueryIndexValue::CurrentRelease { .. }) => {
            Ok(())
        }
        (
            FamilyQueryIndexKind::DecisionHistory,
            FamilyQueryIndexValue::ImmutableRow {
                entity_kind: WarehouseEntityKind::DecisionEvent,
                ..
            },
        ) => Ok(()),
        (
            FamilyQueryIndexKind::CandidateAliases,
            FamilyQueryIndexValue::ImmutableRow {
                entity_kind: WarehouseEntityKind::CandidateAlias,
                ..
            },
        ) => Ok(()),
        _ => Err(integrity("query-index value kind does not match its tree")),
    }
}
