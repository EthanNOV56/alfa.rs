//! Committed warehouse reads, owner-bound artifact opens, pagination, and `FactorWarehouseView`.

use alfars_contracts::domain_ids::warehouse::{
    WarehouseArtifactId, WarehouseBatchId, WarehouseForeignId,
};
use alfars_persistence::PersistenceError;

use crate::parquet_io::{WarehouseArtifactReader, open_artifact_reader};
use crate::query_index::{
    collect_generic_query_entries_parquet, cursor_for_row, family_query_fingerprint,
    initial_query_seek_key, lookup_query_index_entry, query_family_index_root,
    query_family_index_root_after_key, row_matches_query, row_query_key, selected_generic_root,
    validate_query, warehouse_query_fingerprint,
};
use crate::types::{
    FamilyQueryIndexCursor, FamilyQueryIndexEntry, FamilyQueryIndexKind, FamilyQueryIndexPage,
    FamilyQueryIndexValue, NamespaceHeadRecord, WarehouseArtifactManifest, WarehouseBatch,
    WarehouseEntityKind, WarehousePage, WarehouseQuery, WarehouseRow, integrity,
    refuse_ungranted_execution_artifact, validate_query_index_key, validate_query_index_seek_key,
    validate_sha256_hex,
};

use super::lifecycle::{FactorWarehouseStore, FactorWarehouseView};

impl FactorWarehouseStore {
    pub fn committed_batch(
        &self,
        id: &WarehouseBatchId,
    ) -> Result<WarehouseBatch, PersistenceError> {
        self.ensure_ready()?;
        let head = self.read_head()?.ok_or(PersistenceError::NotFound)?;
        self.validate_head_chain(&head)?;
        let mut cursor = head.batch_id.clone();
        while let Some(batch_id) = cursor {
            let batch = self.load_batch(&batch_id)?;
            if &batch.id == id {
                return Ok(batch);
            }
            cursor = batch.expected_prior_namespace_head.clone();
        }
        Err(PersistenceError::NotFound)
    }

    pub fn committed_view(&self) -> Result<FactorWarehouseView, PersistenceError> {
        self.ensure_ready()?;
        let head = self.read_head()?.ok_or(PersistenceError::NotFound)?;
        self.validate_head_chain(&head)
            .map_err(|error| match error {
                PersistenceError::NotFound => {
                    integrity("committed head references a missing owner")
                }
                other => other,
            })?;
        Ok(FactorWarehouseView {
            store: self.clone(),
            head,
        })
    }

    pub fn open_artifact(
        &self,
        id: &WarehouseArtifactId,
    ) -> Result<WarehouseArtifactReader, PersistenceError> {
        if self.mode().is_read_only() {
            self.validate_readonly_root()?;
        }
        let head = self.read_head()?.ok_or(PersistenceError::NotFound)?;
        let manifest = self
            .reachable_artifact_manifest(&head, id)?
            .ok_or(PersistenceError::NotFound)?;
        self.open_artifact_unchecked(id, &manifest.artifact_kind)
    }

    pub fn open_owner_bound_artifact(
        &self,
        id: &WarehouseArtifactId,
        owner_kind: WarehouseEntityKind,
        expected_artifact_kind: &str,
        expected_semantic_version: &str,
    ) -> Result<WarehouseArtifactReader, PersistenceError> {
        if self.mode().is_read_only() {
            self.validate_readonly_root()?;
        }
        refuse_ungranted_execution_artifact(expected_artifact_kind)?;
        let head = self.read_head()?.ok_or(PersistenceError::NotFound)?;
        self.validate_head_chain(&head)?;
        let manifest = self
            .reachable_artifact_manifest(&head, id)?
            .ok_or(PersistenceError::NotFound)?;
        if manifest.artifact_kind != expected_artifact_kind
            || manifest.semantic_version != expected_semantic_version
        {
            return Err(PersistenceError::FingerprintMismatch);
        }

        let commit_rows = committed_entity_rows_exact_at_head(
            self,
            &head,
            WarehouseEntityKind::ArtifactCommit,
            id.as_str(),
            2,
        )?;
        if commit_rows.len() != 1 {
            return Err(integrity(
                "owner artifact does not have exactly one committed manifest row",
            ));
        }
        let commit = &commit_rows[0];
        let committed_manifest: WarehouseArtifactManifest = serde_json::from_slice(&commit.payload)
            .map_err(|error| {
                integrity(format!("artifact-commit manifest decode failed: {error}"))
            })?;
        if committed_manifest != manifest
            || commit.entity_id != id.as_str()
            || commit.semantic_version != manifest.semantic_version
            || commit.source_fingerprint != manifest.source_fingerprint
        {
            return Err(PersistenceError::FingerprintMismatch);
        }

        let owner_rows =
            committed_entity_rows_exact_at_head(self, &head, owner_kind, &commit.subject_id, 2)?;
        if owner_rows.len() != 1 {
            return Err(integrity(
                "owner artifact does not resolve to exactly one committed owner row",
            ));
        }
        let owner = &owner_rows[0];
        if owner.subject_id != commit.subject_id
            || owner.payload_sha256 != manifest.complete_payload_sha256
            || manifest.source_fingerprint != owner.entity_id
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        self.open_artifact_unchecked(id, &manifest.artifact_kind)
    }

    pub(super) fn open_artifact_unchecked(
        &self,
        id: &WarehouseArtifactId,
        expected_artifact_kind: &str,
    ) -> Result<WarehouseArtifactReader, PersistenceError> {
        refuse_ungranted_execution_artifact(expected_artifact_kind)?;
        let ordinary = self.artifact_path(id, "artifact");
        let index = self.artifact_path(id, "family-query-index-node");
        let path = match (ordinary.exists(), index.exists()) {
            (true, false) => ordinary,
            (false, true) => index,
            (false, false) => return Err(PersistenceError::NotFound),
            (true, true) => return Err(integrity("artifact exists at two physical paths")),
        };
        open_artifact_reader(&path, id)
    }

    /// Resolve the zero, unique, or ambiguous owner through the existing exact
    /// identity index path, without paging across unrelated entity prefixes.
    pub fn committed_entity_rows_exact(
        &self,
        entity_kind: WarehouseEntityKind,
        entity_id: &str,
    ) -> Result<Vec<WarehouseRow>, PersistenceError> {
        if self.mode().is_read_only() {
            self.validate_readonly_root()?;
        }
        let query = WarehouseQuery {
            entity_kind: Some(entity_kind),
            entity_id: Some(entity_id.to_string()),
            subject_id: None,
            family_id: None,
            cohort_id: None,
            after: None,
            limit: 2,
        };
        // Preserve the original Lab query's rejection when max_query_rows < 2.
        validate_query(&query, &self.inner.config)?;
        committed_entity_rows_exact(self, entity_kind, entity_id, 2)
    }

    pub fn rows(&self, query: &WarehouseQuery) -> Result<WarehousePage, PersistenceError> {
        if self.mode().is_read_only() {
            self.validate_readonly_root()?;
        }
        validate_query(query, &self.inner.config)?;
        let head = self.read_head()?.ok_or(PersistenceError::NotFound)?;
        let (kind, root) = selected_generic_root(query, &head)?;
        let query_fingerprint =
            warehouse_query_fingerprint(query, &self.inner.config.research_namespace, &head, kind)?;
        let after_key = match &query.after {
            Some(cursor) => {
                if cursor.query_fingerprint() != query_fingerprint || cursor.kind() != kind {
                    return Err(integrity(
                        "warehouse cursor does not bind the exact query and committed head",
                    ));
                }
                let key = cursor.key();
                validate_query_index_key(kind, &key)?;
                Some(key)
            }
            None => initial_query_seek_key(query),
        };
        let raw_budget = self.inner.config.max_query_rows;
        let entries = collect_generic_query_entries_parquet(
            self.query_index_ctx(),
            root,
            kind,
            after_key.as_deref(),
            raw_budget,
        )?;
        let mut rows = Vec::with_capacity(query.limit.min(entries.len()));
        let mut last_raw = None;
        let mut has_more = false;
        for (index, entry) in entries.iter().enumerate() {
            let row: WarehouseRow = serde_json::from_slice(&entry.value)
                .map_err(|error| integrity(format!("indexed row decode failed: {error}")))?;
            row.validate_published()?;
            if serde_json::to_vec(&row)
                .map_err(|error| integrity(format!("indexed row encode failed: {error}")))?
                != entry.value
                || row_query_key(&row, query) != entry.key
            {
                return Err(PersistenceError::FingerprintMismatch);
            }
            if rows.len() < query.limit && row_matches_query(&row, query)? {
                rows.push(row.clone());
            }
            last_raw = Some(row);
            if rows.len() == query.limit {
                has_more = index + 1 < entries.len() || entries.len() == raw_budget;
                break;
            }
        }
        if rows.len() < query.limit && entries.len() == raw_budget {
            has_more = true;
        }
        let next = has_more
            .then(|| {
                last_raw
                    .as_ref()
                    .map(|row| cursor_for_row(row, query, query_fingerprint.clone()))
            })
            .flatten();
        Ok(WarehousePage { rows, next })
    }

    pub(super) fn artifact_reachable(
        &self,
        head: &NamespaceHeadRecord,
        wanted: &WarehouseArtifactId,
    ) -> Result<bool, PersistenceError> {
        self.reachable_artifact_manifest(head, wanted)
            .map(|manifest| manifest.is_some())
    }

    fn reachable_artifact_manifest(
        &self,
        head: &NamespaceHeadRecord,
        wanted: &WarehouseArtifactId,
    ) -> Result<Option<WarehouseArtifactManifest>, PersistenceError> {
        let Some(value) = lookup_query_index_entry(
            self.query_index_ctx(),
            &head.query_roots.reachable_artifacts,
            FamilyQueryIndexKind::ReachableArtifacts,
            wanted.as_str().as_bytes(),
        )?
        else {
            return Ok(None);
        };
        let manifest: WarehouseArtifactManifest = serde_json::from_slice(&value)
            .map_err(|error| integrity(format!("reachable manifest decode failed: {error}")))?;
        manifest.validate()?;
        if manifest.id != *wanted {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(Some(manifest))
    }
}

impl FactorWarehouseView {
    pub fn head(&self) -> &NamespaceHeadRecord {
        &self.head
    }

    pub fn query_family_index(
        &self,
        family_id: &WarehouseForeignId,
        kind: FamilyQueryIndexKind,
        after: Option<&FamilyQueryIndexCursor>,
        limit: usize,
    ) -> Result<FamilyQueryIndexPage, PersistenceError> {
        if family_id != &self.head.family_id {
            return Err(PersistenceError::Conflict(
                "query family does not own the namespace".to_string(),
            ));
        }
        let root = match kind {
            FamilyQueryIndexKind::CurrentReleases => &self.head.query_roots.current_releases,
            FamilyQueryIndexKind::DecisionHistory => &self.head.query_roots.decision_history,
            FamilyQueryIndexKind::CandidateAliases => &self.head.query_roots.candidate_aliases,
            _ => {
                return Err(integrity(
                    "generic warehouse indexes are queried through WarehouseQuery",
                ));
            }
        };
        let query_fingerprint = family_query_fingerprint(
            &self.store.inner.config.research_namespace,
            family_id,
            kind,
            &self.head.deterministic_fingerprint,
        )?;
        let mut validate_ref = |k, key: &[u8], val: &[u8]| {
            validate_family_index_reference(&self.store, k, key, val, None)
        };
        query_family_index_root(
            self.store.query_index_ctx(),
            root,
            kind,
            &query_fingerprint,
            after,
            limit,
            &mut validate_ref,
        )
    }

    pub fn query_family_index_after_key(
        &self,
        family_id: &WarehouseForeignId,
        kind: FamilyQueryIndexKind,
        exclusive_key: Option<Vec<u8>>,
        limit: usize,
    ) -> Result<FamilyQueryIndexPage, PersistenceError> {
        if family_id != &self.head.family_id {
            return Err(PersistenceError::Conflict(
                "query family does not own the namespace".to_string(),
            ));
        }
        let root = match kind {
            FamilyQueryIndexKind::CurrentReleases => &self.head.query_roots.current_releases,
            FamilyQueryIndexKind::DecisionHistory => &self.head.query_roots.decision_history,
            FamilyQueryIndexKind::CandidateAliases => &self.head.query_roots.candidate_aliases,
            _ => {
                return Err(integrity(
                    "generic warehouse indexes are queried through WarehouseQuery",
                ));
            }
        };
        if let Some(key) = exclusive_key.as_deref() {
            validate_query_index_seek_key(kind, key)?;
        }
        let query_fingerprint = family_query_fingerprint(
            &self.store.inner.config.research_namespace,
            family_id,
            kind,
            &self.head.deterministic_fingerprint,
        )?;
        let mut validate_ref = |k, key: &[u8], val: &[u8]| {
            validate_family_index_reference(&self.store, k, key, val, None)
        };
        query_family_index_root_after_key(
            self.store.query_index_ctx(),
            root,
            kind,
            &query_fingerprint,
            exclusive_key.as_deref(),
            limit,
            &mut validate_ref,
        )
    }

    pub fn lookup_family_index(
        &self,
        family_id: &WarehouseForeignId,
        kind: FamilyQueryIndexKind,
        key: &[u8],
    ) -> Result<Option<FamilyQueryIndexEntry>, PersistenceError> {
        if family_id != &self.head.family_id {
            return Err(PersistenceError::Conflict(
                "query family does not own the namespace".to_string(),
            ));
        }
        let root = match kind {
            FamilyQueryIndexKind::CurrentReleases => &self.head.query_roots.current_releases,
            FamilyQueryIndexKind::DecisionHistory => &self.head.query_roots.decision_history,
            FamilyQueryIndexKind::CandidateAliases => &self.head.query_roots.candidate_aliases,
            _ => return Err(integrity("lookup requires a family query-index kind")),
        };
        let value = lookup_query_index_entry(self.store.query_index_ctx(), root, kind, key)?;
        value
            .map(|value| {
                validate_family_index_reference(&self.store, kind, key, &value, None)?;
                Ok(FamilyQueryIndexEntry {
                    key: key.to_vec(),
                    value,
                })
            })
            .transpose()
    }

    pub fn current_release_decision_row(
        &self,
        release_id: &WarehouseForeignId,
    ) -> Result<Option<WarehouseRow>, PersistenceError> {
        let Some(value) = self.lookup_family_index(
            &self.head.family_id,
            FamilyQueryIndexKind::CurrentReleases,
            release_id.as_str().as_bytes(),
        )?
        else {
            return Ok(None);
        };
        let FamilyQueryIndexValue::CurrentRelease {
            decision_event_id,
            decision_payload_sha256,
            ..
        } = FamilyQueryIndexValue::decode(&value.value)?
        else {
            return Err(integrity(
                "current release index contains the wrong value kind",
            ));
        };
        let rows = committed_entity_rows_exact_at_head(
            &self.store,
            &self.head,
            WarehouseEntityKind::DecisionEvent,
            &decision_event_id,
            2,
        )?;
        let [row] = rows.as_slice() else {
            return Err(integrity(
                "current release decision row is absent or ambiguous",
            ));
        };
        if row.subject_id != release_id.as_str() || row.payload_sha256 != decision_payload_sha256 {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(Some(row.clone()))
    }
}

pub(super) fn validate_family_index_reference(
    store: &FactorWarehouseStore,
    kind: FamilyQueryIndexKind,
    key: &[u8],
    encoded_value: &[u8],
    pending_batch: Option<&WarehouseBatch>,
) -> Result<(), PersistenceError> {
    validate_query_index_key(kind, key)?;
    let value = FamilyQueryIndexValue::decode(encoded_value)?;
    let release_id = std::str::from_utf8(&key[..64])
        .map_err(|_| integrity("query-index release id is not UTF-8"))?;
    let (entity_kind, entity_id, payload_sha256, expected_sequence) = match (kind, value) {
        (
            FamilyQueryIndexKind::CurrentReleases,
            FamilyQueryIndexValue::CurrentRelease {
                decision_event_id,
                decision_payload_sha256,
                ..
            },
        ) => (
            WarehouseEntityKind::DecisionEvent,
            decision_event_id,
            decision_payload_sha256,
            None,
        ),
        (
            FamilyQueryIndexKind::DecisionHistory,
            FamilyQueryIndexValue::ImmutableRow {
                entity_kind: WarehouseEntityKind::DecisionEvent,
                entity_id,
                payload_sha256,
            },
        ) => {
            let sequence = u64::from_be_bytes(
                key[64..72]
                    .try_into()
                    .map_err(|_| integrity("decision-history sequence decode failed"))?,
            );
            if key[72..] != *entity_id.as_bytes() {
                return Err(integrity(
                    "decision-history key does not identify its immutable row",
                ));
            }
            (
                WarehouseEntityKind::DecisionEvent,
                entity_id,
                payload_sha256,
                Some(sequence),
            )
        }
        (
            FamilyQueryIndexKind::CandidateAliases,
            FamilyQueryIndexValue::ImmutableRow {
                entity_kind: WarehouseEntityKind::CandidateAlias,
                entity_id,
                payload_sha256,
            },
        ) => {
            if key[64..] != *entity_id.as_bytes() {
                return Err(integrity(
                    "candidate-alias key does not identify its immutable row",
                ));
            }
            (
                WarehouseEntityKind::CandidateAlias,
                entity_id,
                payload_sha256,
                None,
            )
        }
        _ => return Err(integrity("query-index value kind does not match its tree")),
    };

    let mut matches = pending_batch
        .into_iter()
        .flat_map(|batch| &batch.rows)
        .filter(|row| row.entity_kind == entity_kind && row.entity_id == entity_id)
        .cloned()
        .collect::<Vec<_>>();
    matches.extend(committed_entity_rows_exact(
        store,
        entity_kind,
        &entity_id,
        2,
    )?);
    if matches.len() != 1 {
        return Err(integrity(
            "query-index reference does not resolve to exactly one committed or pending row",
        ));
    }
    let row = &matches[0];
    if row.subject_id != release_id
        || row.payload_sha256 != payload_sha256
        || expected_sequence.is_some_and(|sequence| row.event_sequence != sequence)
    {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok(())
}

fn committed_entity_rows_exact(
    store: &FactorWarehouseStore,
    entity_kind: WarehouseEntityKind,
    entity_id: &str,
    limit: usize,
) -> Result<Vec<WarehouseRow>, PersistenceError> {
    let head = store.read_head()?.ok_or(PersistenceError::NotFound)?;
    committed_entity_rows_exact_at_head(store, &head, entity_kind, entity_id, limit)
}

fn committed_entity_rows_exact_at_head(
    store: &FactorWarehouseStore,
    head: &NamespaceHeadRecord,
    entity_kind: WarehouseEntityKind,
    entity_id: &str,
    limit: usize,
) -> Result<Vec<WarehouseRow>, PersistenceError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    validate_sha256_hex(entity_id, "warehouse entity id")?;
    let mut prefix = entity_kind.tag().to_be_bytes().to_vec();
    prefix.extend_from_slice(entity_id.as_bytes());
    // Entity keys append a lowercase-hex publication id. A zero byte is
    // therefore a strict predecessor of every key in this exact prefix and
    // lets the B-tree seek directly instead of scanning unrelated entities.
    let mut after = prefix.clone();
    after.push(0);
    let entries = collect_generic_query_entries_parquet(
        store.query_index_ctx(),
        &head.query_roots.entity_lookup,
        FamilyQueryIndexKind::EntityLookup,
        Some(&after),
        limit,
    )?;
    let query = WarehouseQuery {
        entity_kind: Some(entity_kind),
        entity_id: Some(entity_id.to_string()),
        subject_id: None,
        family_id: None,
        cohort_id: None,
        after: None,
        limit,
    };
    let mut rows = Vec::with_capacity(entries.len());
    for entry in entries {
        if !entry.key.starts_with(&prefix) {
            break;
        }
        let row: WarehouseRow = serde_json::from_slice(&entry.value)
            .map_err(|error| integrity(format!("indexed row decode failed: {error}")))?;
        row.validate_published()?;
        if row.entity_kind != entity_kind
            || row.entity_id != entity_id
            || row_query_key(&row, &query) != entry.key
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        rows.push(row);
    }
    Ok(rows)
}
