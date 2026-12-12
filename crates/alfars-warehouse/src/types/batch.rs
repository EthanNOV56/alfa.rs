//! Warehouse batch drafts, committed batches, namespace head records, and family projection deltas.

use alfars_contracts::domain_ids::warehouse::{
    NamespaceHeadKey, WarehouseArtifactId, WarehouseBatchId, WarehouseForeignId,
};
use alfars_persistence::PersistenceError;
use serde::{Deserialize, Serialize};

use super::manifests::{WarehouseEntityKind, WarehouseRow};
use super::metrics::{
    Canonical, WAREHOUSE_FORMAT_VERSION, hex_digest, integrity, validate_nonempty_canonical,
    validate_sha256_hex, warehouse_id_error,
};
use super::query::{
    FamilyQueryIndexEntry, FamilyQueryIndexKind, WarehouseQueryRoots, canonical_empty_query_root,
    validate_candidate_alias_projection, validate_w3_audit_projection,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarehouseBatchTrigger {
    Cohort,
    PolicyRevision,
    AliasOnly,
}

impl WarehouseBatchTrigger {
    pub(crate) fn tag(self) -> u16 {
        match self {
            Self::Cohort => 1,
            Self::PolicyRevision => 2,
            Self::AliasOnly => 3,
        }
    }

    pub(crate) fn from_tag(tag: u16) -> Result<Self, PersistenceError> {
        match tag {
            1 => Ok(Self::Cohort),
            2 => Ok(Self::PolicyRevision),
            3 => Ok(Self::AliasOnly),
            _ => Err(integrity("unknown warehouse batch-trigger tag")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseBatchDraft {
    pub format_version: u16,
    pub trigger: WarehouseBatchTrigger,
    pub family_id: WarehouseForeignId,
    pub expected_prior_namespace_head: Option<WarehouseBatchId>,
    pub expected_prior_namespace_head_fingerprint: String,
    pub rows: Vec<WarehouseRow>,
}

impl WarehouseBatchDraft {
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical batch draft assembly inputs and bounds"
    )]
    pub fn assemble(
        namespace: &str,
        trigger: WarehouseBatchTrigger,
        family_id: WarehouseForeignId,
        expected_prior_namespace_head: Option<WarehouseBatchId>,
        expected_prior_namespace_head_fingerprint: impl Into<String>,
        mut rows: Vec<WarehouseRow>,
        max_metadata_rows: usize,
        max_metadata_bytes: usize,
    ) -> Result<Self, PersistenceError> {
        validate_nonempty_canonical(namespace, "batch namespace")?;
        let prior_fingerprint = expected_prior_namespace_head_fingerprint.into();
        validate_sha256_hex(&prior_fingerprint, "prior namespace head fingerprint")?;
        if rows.is_empty() {
            return Err(integrity("warehouse batch requires semantic rows"));
        }
        rows.sort_by(|left, right| {
            (
                left.entity_kind.tag(),
                left.entity_id.as_bytes(),
                left.event_sequence,
                left.payload_sha256.as_bytes(),
            )
                .cmp(&(
                    right.entity_kind.tag(),
                    right.entity_id.as_bytes(),
                    right.event_sequence,
                    right.payload_sha256.as_bytes(),
                ))
        });
        for pair in rows.windows(2) {
            if pair[0].entity_kind == pair[1].entity_kind
                && pair[0].entity_id == pair[1].entity_id
                && pair[0].event_sequence == pair[1].event_sequence
            {
                return Err(PersistenceError::Collision(
                    "duplicate warehouse semantic row identity".to_string(),
                ));
            }
        }
        if rows.iter().any(|row| row.namespace != namespace) {
            return Err(integrity("batch contains a foreign namespace row"));
        }
        if rows.len() > max_metadata_rows || rows.len() > u32::MAX as usize {
            return Err(PersistenceError::LimitExceeded(
                "batch exceeds max_batch_metadata_rows".to_string(),
            ));
        }
        let encoded_bytes = rows.iter().try_fold(0usize, |total, row| {
            row.validate_semantic_draft()?;
            let bytes = serde_json::to_vec(row)
                .map_err(|error| integrity(format!("row encode failed: {error}")))?;
            total
                .checked_add(bytes.len())
                .ok_or_else(|| PersistenceError::LimitExceeded("batch bytes overflow".into()))
        })?;
        if encoded_bytes > max_metadata_bytes {
            return Err(PersistenceError::LimitExceeded(
                "batch exceeds max_batch_metadata_bytes".to_string(),
            ));
        }
        let draft = Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            trigger,
            family_id,
            expected_prior_namespace_head,
            expected_prior_namespace_head_fingerprint: prior_fingerprint,
            rows,
        };
        draft.validate()?;
        Ok(draft)
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION || self.rows.is_empty() {
            return Err(integrity("unsupported or empty warehouse batch draft"));
        }
        validate_sha256_hex(
            &self.expected_prior_namespace_head_fingerprint,
            "prior namespace head fingerprint",
        )?;
        let namespace = self.rows[0].namespace.as_str();
        let submitted_at_micros = self.rows[0].submitted_at_micros;
        let code_git_hash = self.rows[0].code_git_hash.as_str();
        let cohort_id = self.rows[0].cohort_id.as_deref();
        let mut prior_key: Option<(u16, &[u8], u64, &[u8])> = None;
        for row in &self.rows {
            row.validate_semantic_draft()?;
            if row.namespace != namespace
                || row.family_id.as_deref() != Some(self.family_id.as_str())
                || row.submitted_at_micros != submitted_at_micros
                || row.code_git_hash != code_git_hash
                || !row.publication_id.is_empty()
                || row.ordinal != 0
                || row.expected_row_count != 0
                || !row.batch_digest.is_empty()
            {
                return Err(integrity("draft row does not join its semantic batch"));
            }
            let key = (
                row.entity_kind.tag(),
                row.entity_id.as_bytes(),
                row.event_sequence,
                row.payload_sha256.as_bytes(),
            );
            if prior_key.is_some_and(|prior| prior >= key) {
                return Err(integrity("batch semantic rows are not strictly canonical"));
            }
            prior_key = Some(key);
        }
        match self.trigger {
            WarehouseBatchTrigger::Cohort => {
                if cohort_id.is_none()
                    || self
                        .rows
                        .iter()
                        .any(|row| row.cohort_id.as_deref() != cohort_id)
                {
                    return Err(integrity(
                        "cohort batch rows require one exact nonempty cohort id",
                    ));
                }
            }
            WarehouseBatchTrigger::PolicyRevision | WarehouseBatchTrigger::AliasOnly => {
                if self.rows.iter().any(|row| row.cohort_id.is_some()) {
                    return Err(integrity(
                        "policy/alias-only batch rows cannot carry a cohort id",
                    ));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn semantic_commitment(&self) -> Result<String, PersistenceError> {
        self.validate()?;
        let namespace = &self.rows[0].namespace;
        let mut digest = Canonical::domain(b"alfars.warehouse-semantic-batch\0");
        digest.string(namespace)?;
        digest.u16(self.trigger.tag());
        digest.string(self.family_id.as_str())?;
        digest.option_string(
            self.expected_prior_namespace_head
                .as_ref()
                .map(WarehouseBatchId::as_str),
        )?;
        digest.string(&self.expected_prior_namespace_head_fingerprint)?;
        digest.len(self.rows.len())?;
        for row in &self.rows {
            digest.u16(row.entity_kind.tag());
            digest.string(&row.entity_id)?;
            digest.u64(row.event_sequence);
            digest.string(&row.payload_sha256)?;
        }
        Ok(hex_digest(digest.finish()))
    }

    pub(crate) fn publish(self) -> Result<WarehouseBatch, PersistenceError> {
        self.validate()?;
        let namespace = self.rows[0].namespace.clone();
        let semantic_batch_digest = self.semantic_commitment()?;
        let mut identity = Canonical::domain(b"alfars.warehouse-batch\0");
        identity.string(&namespace)?;
        identity.string(&semantic_batch_digest)?;
        let id = WarehouseBatchId::from_digest(identity.finish());
        let expected_row_count = u32::try_from(self.rows.len())
            .map_err(|_| PersistenceError::LimitExceeded("batch row count overflow".into()))?;
        let mut rows = self.rows;
        for (ordinal, row) in rows.iter_mut().enumerate() {
            row.publication_id = id.as_str().to_string();
            row.ordinal = u32::try_from(ordinal)
                .map_err(|_| PersistenceError::LimitExceeded("batch ordinal overflow".into()))?;
            row.expected_row_count = expected_row_count;
            row.batch_digest.clone_from(&semantic_batch_digest);
            row.validate_published()?;
        }
        let batch = WarehouseBatch {
            format_version: WAREHOUSE_FORMAT_VERSION,
            id,
            trigger: self.trigger,
            family_id: self.family_id,
            expected_prior_namespace_head: self.expected_prior_namespace_head,
            expected_prior_namespace_head_fingerprint: self
                .expected_prior_namespace_head_fingerprint,
            semantic_batch_digest,
            rows,
        };
        batch.validate()?;
        Ok(batch)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseBatch {
    pub format_version: u16,
    pub id: WarehouseBatchId,
    pub trigger: WarehouseBatchTrigger,
    pub family_id: WarehouseForeignId,
    pub expected_prior_namespace_head: Option<WarehouseBatchId>,
    pub expected_prior_namespace_head_fingerprint: String,
    pub semantic_batch_digest: String,
    pub rows: Vec<WarehouseRow>,
}

impl WarehouseBatch {
    pub fn digest(&self) -> &str {
        &self.semantic_batch_digest
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION || self.rows.is_empty() {
            return Err(integrity("unsupported or empty warehouse batch"));
        }
        validate_sha256_hex(&self.semantic_batch_digest, "semantic batch digest")?;
        validate_sha256_hex(
            &self.expected_prior_namespace_head_fingerprint,
            "prior namespace head fingerprint",
        )?;
        let namespace = self.rows[0].namespace.as_str();
        let expected_count = u32::try_from(self.rows.len())
            .map_err(|_| PersistenceError::LimitExceeded("batch row count overflow".into()))?;
        let mut prior_key: Option<(u16, &[u8], u64, &[u8])> = None;
        for (ordinal, row) in self.rows.iter().enumerate() {
            row.validate_published()?;
            if row.namespace != namespace
                || row.publication_id != self.id.as_str()
                || row.expected_row_count != expected_count
                || row.batch_digest != self.semantic_batch_digest
                || row.family_id.as_deref() != Some(self.family_id.as_str())
                || u32::try_from(ordinal).ok() != Some(row.ordinal)
            {
                return Err(integrity("published row does not join its semantic batch"));
            }
            let key = (
                row.entity_kind.tag(),
                row.entity_id.as_bytes(),
                row.event_sequence,
                row.payload_sha256.as_bytes(),
            );
            if prior_key.is_some_and(|prior| prior >= key) {
                return Err(integrity("batch semantic rows are not strictly canonical"));
            }
            prior_key = Some(key);
        }
        let mut digest = Canonical::domain(b"alfars.warehouse-semantic-batch\0");
        digest.string(namespace)?;
        digest.u16(self.trigger.tag());
        digest.string(self.family_id.as_str())?;
        digest.option_string(
            self.expected_prior_namespace_head
                .as_ref()
                .map(WarehouseBatchId::as_str),
        )?;
        digest.string(&self.expected_prior_namespace_head_fingerprint)?;
        digest.len(self.rows.len())?;
        for row in &self.rows {
            digest.u16(row.entity_kind.tag());
            digest.string(&row.entity_id)?;
            digest.u64(row.event_sequence);
            digest.string(&row.payload_sha256)?;
        }
        if self.semantic_batch_digest != hex_digest(digest.finish()) {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let mut identity = Canonical::domain(b"alfars.warehouse-batch\0");
        identity.string(namespace)?;
        identity.string(&self.semantic_batch_digest)?;
        if self.id != WarehouseBatchId::from_digest(identity.finish()) {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseBatchCommit {
    pub format_version: u16,
    pub batch_id: WarehouseBatchId,
    pub expected_semantic_row_count: u32,
    pub expected_prior_namespace_head: Option<WarehouseBatchId>,
    pub expected_prior_namespace_head_fingerprint: String,
    pub query_roots: WarehouseQueryRoots,
    pub semantic_batch_digest: String,
}

impl WarehouseBatchCommit {
    pub fn from_batch(
        batch: &WarehouseBatch,
        query_roots: WarehouseQueryRoots,
    ) -> Result<Self, PersistenceError> {
        query_roots.validate()?;
        let semantic = u32::try_from(batch.rows.len())
            .map_err(|_| PersistenceError::LimitExceeded("batch row count overflow".into()))?;
        Ok(Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            batch_id: batch.id.clone(),
            expected_semantic_row_count: semantic,
            expected_prior_namespace_head: batch.expected_prior_namespace_head.clone(),
            expected_prior_namespace_head_fingerprint: batch
                .expected_prior_namespace_head_fingerprint
                .clone(),
            query_roots,
            semantic_batch_digest: batch.digest().to_string(),
        })
    }

    pub fn validate_for(&self, batch: &WarehouseBatch) -> Result<(), PersistenceError> {
        batch.validate()?;
        let expected = Self::from_batch(batch, self.query_roots.clone())?;
        if self != &expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamespaceHeadRecord {
    pub format_version: u16,
    pub key: NamespaceHeadKey,
    pub namespace: String,
    pub family_id: WarehouseForeignId,
    pub batch_id: Option<WarehouseBatchId>,
    pub sequence: u64,
    pub query_roots: WarehouseQueryRoots,
    pub deterministic_fingerprint: String,
}

impl NamespaceHeadRecord {
    pub fn bootstrap(
        namespace: impl Into<String>,
        family_id: WarehouseForeignId,
        empty_roots: WarehouseQueryRoots,
    ) -> Result<Self, PersistenceError> {
        let namespace = namespace.into();
        empty_roots.validate()?;
        let key = NamespaceHeadKey::derive(&namespace).map_err(warehouse_id_error)?;
        Self::assemble(key, namespace, family_id, None, 0, empty_roots)
    }

    pub fn successor(
        &self,
        batch: &WarehouseBatch,
        query_roots: WarehouseQueryRoots,
    ) -> Result<Self, PersistenceError> {
        self.validate()?;
        if batch.family_id != self.family_id
            || batch.expected_prior_namespace_head != self.batch_id
            || batch.expected_prior_namespace_head_fingerprint != self.deterministic_fingerprint
        {
            return Err(PersistenceError::ConcurrentNamespaceUpdate);
        }
        let sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| PersistenceError::LimitExceeded("head sequence overflow".into()))?;
        Self::assemble(
            self.key.clone(),
            self.namespace.clone(),
            self.family_id.clone(),
            Some(batch.id.clone()),
            sequence,
            query_roots,
        )
    }

    pub(crate) fn assemble(
        key: NamespaceHeadKey,
        namespace: String,
        family_id: WarehouseForeignId,
        batch_id: Option<WarehouseBatchId>,
        sequence: u64,
        query_roots: WarehouseQueryRoots,
    ) -> Result<Self, PersistenceError> {
        if (sequence == 0) != batch_id.is_none() {
            return Err(integrity("bootstrap/head batch identity mismatch"));
        }
        let mut canonical = Canonical::domain(b"alfars.namespace-head-record\0");
        canonical.string(key.as_str())?;
        canonical.string(&namespace)?;
        canonical.string(family_id.as_str())?;
        canonical.option_string(batch_id.as_ref().map(|id| id.as_str()))?;
        canonical.u64(sequence);
        canonical.string(&query_roots.deterministic_fingerprint)?;
        Ok(Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            key,
            namespace,
            family_id,
            batch_id,
            sequence,
            query_roots,
            deterministic_fingerprint: hex_digest(canonical.finish()),
        })
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION
            || self.key != NamespaceHeadKey::derive(&self.namespace).map_err(warehouse_id_error)?
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        self.query_roots.validate()?;
        let expected = Self::assemble(
            self.key.clone(),
            self.namespace.clone(),
            self.family_id.clone(),
            self.batch_id.clone(),
            self.sequence,
            self.query_roots.clone(),
        )?;
        if self != &expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

/// Sealed owner projection consumed by `prepare_batch`. Its fields and
/// constructors are crate-private so Persistence never accepts caller-authored
/// roots or raw index entries.
#[derive(Debug)]
pub struct PreparedFamilyProjectionDelta {
    namespace: String,
    family_id: WarehouseForeignId,
    expected_predecessor_batch: Option<WarehouseBatchId>,
    expected_predecessor_head_fingerprint: String,
    predecessor_current_root: WarehouseArtifactId,
    predecessor_history_root: WarehouseArtifactId,
    predecessor_alias_root: WarehouseArtifactId,
    semantic_batch_commitment: String,
    pub(crate) current_release_entries: Vec<FamilyQueryIndexEntry>,
    pub(crate) decision_history_entries: Vec<FamilyQueryIndexEntry>,
    pub(crate) candidate_alias_entries: Vec<FamilyQueryIndexEntry>,
    audit_mode: FamilyProjectionAuditMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FamilyProjectionAuditMode {
    W1CanonicalEmpty,
    W3OwnerValidated,
}

impl PreparedFamilyProjectionDelta {
    pub fn w1_empty_audit(
        draft: &WarehouseBatchDraft,
        predecessor: &NamespaceHeadRecord,
        candidate_alias_entries: Vec<FamilyQueryIndexEntry>,
    ) -> Result<Self, PersistenceError> {
        draft.validate()?;
        predecessor.validate()?;
        if draft
            .rows
            .iter()
            .any(|row| row.entity_kind == WarehouseEntityKind::DecisionEvent)
        {
            return Err(integrity("W1 rejects every Audit decision row"));
        }
        for (kind, actual) in [
            (
                FamilyQueryIndexKind::CurrentReleases,
                &predecessor.query_roots.current_releases,
            ),
            (
                FamilyQueryIndexKind::DecisionHistory,
                &predecessor.query_roots.decision_history,
            ),
        ] {
            let expected = canonical_empty_query_root(kind)?;
            if actual != &expected {
                return Err(integrity(
                    "W1 requires canonical empty current/history predecessor roots",
                ));
            }
        }
        validate_candidate_alias_projection(&draft.rows, &candidate_alias_entries)?;
        Ok(Self {
            namespace: draft.rows[0].namespace.clone(),
            family_id: draft.family_id.clone(),
            expected_predecessor_batch: predecessor.batch_id.clone(),
            expected_predecessor_head_fingerprint: predecessor.deterministic_fingerprint.clone(),
            predecessor_current_root: predecessor.query_roots.current_releases.clone(),
            predecessor_history_root: predecessor.query_roots.decision_history.clone(),
            predecessor_alias_root: predecessor.query_roots.candidate_aliases.clone(),
            semantic_batch_commitment: draft.semantic_commitment()?,
            current_release_entries: Vec::new(),
            decision_history_entries: Vec::new(),
            candidate_alias_entries,
            audit_mode: FamilyProjectionAuditMode::W1CanonicalEmpty,
        })
    }

    pub fn w3_owner_validated(
        draft: &WarehouseBatchDraft,
        predecessor: &NamespaceHeadRecord,
        current_release_entries: Vec<FamilyQueryIndexEntry>,
        decision_history_entries: Vec<FamilyQueryIndexEntry>,
        candidate_alias_entries: Vec<FamilyQueryIndexEntry>,
    ) -> Result<Self, PersistenceError> {
        draft.validate()?;
        predecessor.validate()?;
        validate_w3_audit_projection(
            &draft.rows,
            &current_release_entries,
            &decision_history_entries,
        )?;
        validate_candidate_alias_projection(&draft.rows, &candidate_alias_entries)?;
        Ok(Self {
            namespace: draft.rows[0].namespace.clone(),
            family_id: draft.family_id.clone(),
            expected_predecessor_batch: predecessor.batch_id.clone(),
            expected_predecessor_head_fingerprint: predecessor.deterministic_fingerprint.clone(),
            predecessor_current_root: predecessor.query_roots.current_releases.clone(),
            predecessor_history_root: predecessor.query_roots.decision_history.clone(),
            predecessor_alias_root: predecessor.query_roots.candidate_aliases.clone(),
            semantic_batch_commitment: draft.semantic_commitment()?,
            current_release_entries,
            decision_history_entries,
            candidate_alias_entries,
            audit_mode: FamilyProjectionAuditMode::W3OwnerValidated,
        })
    }

    pub(crate) fn validate_for(
        &self,
        draft: &WarehouseBatchDraft,
        predecessor: &NamespaceHeadRecord,
    ) -> Result<(), PersistenceError> {
        if self.namespace != draft.rows[0].namespace
            || self.family_id != draft.family_id
            || self.expected_predecessor_batch != predecessor.batch_id
            || self.expected_predecessor_head_fingerprint != predecessor.deterministic_fingerprint
            || self.predecessor_current_root != predecessor.query_roots.current_releases
            || self.predecessor_history_root != predecessor.query_roots.decision_history
            || self.predecessor_alias_root != predecessor.query_roots.candidate_aliases
            || self.semantic_batch_commitment != draft.semantic_commitment()?
        {
            return Err(PersistenceError::ConcurrentNamespaceUpdate);
        }
        match self.audit_mode {
            FamilyProjectionAuditMode::W1CanonicalEmpty => {
                if draft
                    .rows
                    .iter()
                    .any(|row| row.entity_kind == WarehouseEntityKind::DecisionEvent)
                    || predecessor.query_roots.current_releases
                        != canonical_empty_query_root(FamilyQueryIndexKind::CurrentReleases)?
                    || predecessor.query_roots.decision_history
                        != canonical_empty_query_root(FamilyQueryIndexKind::DecisionHistory)?
                    || !self.current_release_entries.is_empty()
                    || !self.decision_history_entries.is_empty()
                {
                    return Err(integrity("W1 Audit projection is not canonical empty"));
                }
            }
            FamilyProjectionAuditMode::W3OwnerValidated => validate_w3_audit_projection(
                &draft.rows,
                &self.current_release_entries,
                &self.decision_history_entries,
            )?,
        }
        validate_candidate_alias_projection(&draft.rows, &self.candidate_alias_entries)
    }
}
