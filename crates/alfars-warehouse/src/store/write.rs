//! Warehouse namespace claiming, artifact staging, batch preparation, and atomic publication.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;

use alfars_contracts::domain_ids::warehouse::{
    WarehouseArtifactId, WarehouseBatchId, WarehouseForeignId,
};
use alfars_persistence::PersistenceError;

use crate::fs_adapter::{
    PreparedObject, cleanup_empty_staging_attempt, create_dirs, prepared_artifact_fingerprint,
    prepared_batch_fingerprint, promote_immutable, promote_prevalidated_immutable, remove_file,
    sha256_file, validate_prepared_object,
};
#[cfg(windows)]
use crate::fs_adapter::{sync_dir, windows};
use crate::parquet_io::{
    read_batch_commit_parquet, read_batch_parquet, read_query_index_storage,
    validate_artifact_storage, write_artifact_parquet, write_batch_commit_parquet,
    write_batch_parquet, write_query_index_parquet,
};
use crate::query_index::{
    LocalQueryIndexBuilder, build_local_query_index_branch, collect_staged_query_nodes,
    insert_local_query_index_entry,
};
use crate::types::{
    ArtifactWriteContext, CanonicalArtifactEncoder, FamilyQueryIndexEntry, FamilyQueryIndexKind,
    FamilyQueryIndexNode, FamilyQueryIndexNodeEncoder, NamespaceHeadRecord,
    PreparedFamilyProjectionDelta, QueryIndexInsertResult, WarehouseArtifactManifest,
    WarehouseBatchCommit, WarehouseBatchDraft, WarehouseEntityKind, WarehousePayloadRef,
    WarehouseQueryRoots, fs_error, generic_row_index_entries, integrity, is_query_index_artifact,
    operational_attempt, reachable_artifact_index_entries, refuse_ungranted_execution_artifact,
    validate_query_index_key, validate_query_index_value, w2_payload_dispatch,
};

use super::lifecycle::{FactorWarehouseStore, PreparedArtifact, PreparedWarehouseBatch};
use super::read::validate_family_index_reference;

impl FactorWarehouseStore {
    pub fn claim_namespace(
        &self,
        family_id: &WarehouseForeignId,
        context: &ArtifactWriteContext,
    ) -> Result<NamespaceHeadRecord, PersistenceError> {
        self.require_writable("claim_namespace")?;
        self.initialize()?;
        context.validate()?;
        let empty_nodes = [
            FamilyQueryIndexNode::empty(FamilyQueryIndexKind::CurrentReleases),
            FamilyQueryIndexNode::empty(FamilyQueryIndexKind::DecisionHistory),
            FamilyQueryIndexNode::empty(FamilyQueryIndexKind::CandidateAliases),
            FamilyQueryIndexNode::empty(FamilyQueryIndexKind::PublicationOrder),
            FamilyQueryIndexNode::empty(FamilyQueryIndexKind::EntityLookup),
            FamilyQueryIndexNode::empty(FamilyQueryIndexKind::DependencyReverse),
            FamilyQueryIndexNode::empty(FamilyQueryIndexKind::ReachableArtifacts),
        ];
        let mut prepared = Vec::with_capacity(7);
        for node in &empty_nodes {
            prepared.push(self.put_query_index_node(node, context)?);
        }
        let roots = WarehouseQueryRoots::derive(
            prepared[0].id().clone(),
            prepared[1].id().clone(),
            prepared[2].id().clone(),
            prepared[3].id().clone(),
            prepared[4].id().clone(),
            prepared[5].id().clone(),
            prepared[6].id().clone(),
        )?;
        let intended = NamespaceHeadRecord::bootstrap(
            self.inner.config.research_namespace.clone(),
            family_id.clone(),
            roots,
        )?;
        self.with_writer_lock(|| {
            if let Some(stored) = self.read_head()? {
                if stored.family_id == *family_id {
                    #[cfg(windows)]
                    sync_dir(&self.root_join("heads"))?;
                    return Ok(stored);
                }
                return Err(PersistenceError::Conflict(
                    "research namespace is already claimed by another family".to_string(),
                ));
            }
            self.advance_publication_generation()?;
            for artifact in &prepared {
                self.validate_prepared_artifact(artifact)?;
                promote_immutable(&artifact.object)?;
            }
            Self::sync_object_directories(&prepared.iter().map(|p| &p.object).collect::<Vec<_>>())?;
            self.write_head(&intended)?;
            Ok(intended.clone())
        })
    }

    pub fn put_artifact(
        &self,
        encoder: &dyn CanonicalArtifactEncoder,
        context: &ArtifactWriteContext,
    ) -> Result<PreparedArtifact, PersistenceError> {
        self.require_writable("put_artifact")?;
        refuse_ungranted_execution_artifact(encoder.artifact_kind())?;
        self.initialize()?;
        context.validate()?;
        let manifest =
            WarehouseArtifactManifest::plan(encoder, self.inner.config.max_artifact_bytes)?;
        let final_path = self.artifact_path(&manifest.id, manifest.artifact_kind.as_str());
        let attempt = operational_attempt("artifact", manifest.id.as_str(), context)?;
        let attempt_dir = self.root_join(&format!("staging/{attempt}"));
        let staged_path = attempt_dir.join("artifact.parquet");
        let (first_writer, staged_created) = if final_path.exists() {
            (
                validate_artifact_storage(&final_path, &manifest, None)?,
                false,
            )
        } else {
            create_dirs(&attempt_dir).map_err(fs_error)?;
            let staged_res = (|| {
                write_artifact_parquet(&staged_path, &manifest, encoder, context)?;
                validate_artifact_storage(&staged_path, &manifest, Some(context))
            })();
            match staged_res {
                Ok(writer) => (writer, true),
                Err(error) => {
                    let _ = remove_file(&staged_path);
                    cleanup_empty_staging_attempt(&staged_path);
                    return Err(error);
                }
            }
        };
        let actual_path = if staged_created {
            &staged_path
        } else {
            &final_path
        };
        let object = PreparedObject {
            #[cfg(windows)]
            binding: windows::PreparedBinding::open(actual_path)?,
            file_sha256: sha256_file(actual_path)?,
            byte_len: fs::metadata(actual_path).map_err(fs_error)?.len(),
            final_path,
            staged_path,
        };
        let preparation_fingerprint = prepared_artifact_fingerprint(
            &self.inner.canonical_root,
            &self.inner.config.research_namespace,
            &attempt,
            &manifest,
            &first_writer,
            &object,
        )?;
        Ok(PreparedArtifact {
            canonical_root: self.inner.canonical_root.clone(),
            namespace: self.inner.config.research_namespace.clone(),
            attempt,
            manifest,
            first_writer,
            object,
            preparation_fingerprint,
        })
    }

    pub(super) fn put_query_index_node(
        &self,
        node: &FamilyQueryIndexNode,
        context: &ArtifactWriteContext,
    ) -> Result<PreparedArtifact, PersistenceError> {
        self.initialize()?;
        node.validate()?;
        context.validate()?;
        let encoder = FamilyQueryIndexNodeEncoder::new(node)?;
        let manifest =
            WarehouseArtifactManifest::plan(&encoder, self.inner.config.max_artifact_bytes)?;
        let final_path = self.artifact_path(&manifest.id, &manifest.artifact_kind);
        let attempt = operational_attempt("artifact", manifest.id.as_str(), context)?;
        let attempt_dir = self.root_join(&format!("staging/{attempt}"));
        let staged_path = attempt_dir.join("artifact.parquet");
        let (first_writer, staged_created) = if final_path.exists() {
            let (stored, writer) = read_query_index_storage(
                &final_path,
                &manifest,
                None,
                self.inner.config.max_artifact_bytes,
            )?;
            if &stored != node {
                return Err(PersistenceError::Collision(
                    "query-index id maps to different logical content".into(),
                ));
            }
            (writer, false)
        } else {
            create_dirs(&attempt_dir).map_err(fs_error)?;
            let staged_res = (|| {
                write_query_index_parquet(&staged_path, &manifest, node, context)?;
                let (stored, writer) = read_query_index_storage(
                    &staged_path,
                    &manifest,
                    Some(context),
                    self.inner.config.max_artifact_bytes,
                )?;
                if &stored != node {
                    return Err(PersistenceError::FingerprintMismatch);
                }
                Ok(writer)
            })();
            match staged_res {
                Ok(writer) => (writer, true),
                Err(error) => {
                    let _ = remove_file(&staged_path);
                    cleanup_empty_staging_attempt(&staged_path);
                    return Err(error);
                }
            }
        };
        let actual_path = if staged_created {
            &staged_path
        } else {
            &final_path
        };
        let object = PreparedObject {
            #[cfg(windows)]
            binding: windows::PreparedBinding::open(actual_path)?,
            file_sha256: sha256_file(actual_path)?,
            byte_len: fs::metadata(actual_path).map_err(fs_error)?.len(),
            final_path,
            staged_path,
        };
        let preparation_fingerprint = prepared_artifact_fingerprint(
            &self.inner.canonical_root,
            &self.inner.config.research_namespace,
            &attempt,
            &manifest,
            &first_writer,
            &object,
        )?;
        Ok(PreparedArtifact {
            canonical_root: self.inner.canonical_root.clone(),
            namespace: self.inner.config.research_namespace.clone(),
            attempt,
            manifest,
            first_writer,
            object,
            preparation_fingerprint,
        })
    }

    pub fn prepare_batch(
        &self,
        draft: WarehouseBatchDraft,
        family_projection: PreparedFamilyProjectionDelta,
        artifacts: &[PreparedArtifact],
        context: &ArtifactWriteContext,
    ) -> Result<PreparedWarehouseBatch, PersistenceError> {
        self.require_writable("prepare_batch")?;
        self.initialize()?;
        context.validate()?;
        draft.validate()?;
        if draft.rows[0].namespace != self.inner.config.research_namespace {
            return Err(integrity("batch namespace does not match store"));
        }
        if draft
            .rows
            .iter()
            .any(|row| row.payload.len() > self.inner.config.max_inline_metadata_bytes)
        {
            return Err(PersistenceError::LimitExceeded(
                "metadata payload exceeds max_inline_metadata_bytes; use an artifact reference"
                    .to_string(),
            ));
        }
        if draft.rows.len() > self.inner.config.max_batch_metadata_rows {
            return Err(PersistenceError::LimitExceeded(
                "batch exceeds max_batch_metadata_rows".to_string(),
            ));
        }
        let current = self.read_head()?.ok_or(PersistenceError::NotFound)?;
        family_projection.validate_for(&draft, &current)?;
        let batch = draft.publish()?;
        for (kind, entries) in [
            (
                FamilyQueryIndexKind::CurrentReleases,
                family_projection.current_release_entries.as_slice(),
            ),
            (
                FamilyQueryIndexKind::DecisionHistory,
                family_projection.decision_history_entries.as_slice(),
            ),
            (
                FamilyQueryIndexKind::CandidateAliases,
                family_projection.candidate_alias_entries.as_slice(),
            ),
        ] {
            for entry in entries {
                validate_family_index_reference(
                    self,
                    kind,
                    &entry.key,
                    &entry.value,
                    Some(&batch),
                )?;
            }
        }
        for row in &batch.rows {
            let Some((expected_kind, expected_version)) = w2_payload_dispatch(row.entity_kind)
            else {
                continue;
            };
            let payload_ref = WarehousePayloadRef::decode_canonical(&row.payload)?;
            if row.semantic_version != expected_version
                || row.source_fingerprint != payload_ref.owner_fingerprint
                || payload_ref.artifact_kind != expected_kind
                || payload_ref.artifact_semantic_version != expected_version
            {
                return Err(integrity(
                    "W2 semantic row does not match the closed payload-ref dispatch",
                ));
            }
            let manifest = if let Some(prepared) = artifacts
                .iter()
                .find(|artifact| artifact.id() == &payload_ref.artifact_id)
            {
                self.validate_prepared_artifact(prepared)?;
                prepared.manifest.clone()
            } else if let Some(commit) = batch.rows.iter().find(|candidate| {
                candidate.entity_kind == WarehouseEntityKind::ArtifactCommit
                    && candidate.entity_id == payload_ref.artifact_id.as_str()
            }) {
                let manifest: WarehouseArtifactManifest = serde_json::from_slice(&commit.payload)
                    .map_err(|error| {
                    integrity(format!("W2 artifact manifest decode failed: {error}"))
                })?;
                manifest.validate()?;
                manifest
            } else {
                if !self.artifact_reachable(&current, &payload_ref.artifact_id)? {
                    return Err(integrity(
                        "W2 payload-ref artifact is neither prepared nor predecessor-reachable",
                    ));
                }
                self.open_artifact_unchecked(&payload_ref.artifact_id, &payload_ref.artifact_kind)?
                    .manifest()
                    .clone()
            };
            if manifest.id != payload_ref.artifact_id
                || manifest.artifact_kind != payload_ref.artifact_kind
                || manifest.semantic_version != payload_ref.artifact_semantic_version
                || manifest.source_fingerprint != payload_ref.owner_fingerprint
                || manifest.total_uncompressed_bytes != payload_ref.payload_len
                || manifest.complete_payload_sha256 != payload_ref.payload_sha256
            {
                return Err(PersistenceError::FingerprintMismatch);
            }
        }
        for artifact in artifacts {
            self.validate_prepared_artifact(artifact)?;
            let referenced = batch.rows.iter().any(|row| {
                row.entity_kind == WarehouseEntityKind::ArtifactCommit
                    && row.entity_id == artifact.id().as_str()
            });
            if !referenced || is_query_index_artifact(&artifact.manifest.artifact_kind) {
                return Err(integrity(
                    "prepared ordinary artifact is not referenced exactly by the batch",
                ));
            }
        }
        for row in batch
            .rows
            .iter()
            .filter(|row| row.entity_kind == WarehouseEntityKind::ArtifactCommit)
        {
            let manifest: WarehouseArtifactManifest = serde_json::from_slice(&row.payload)
                .map_err(|error| {
                    integrity(format!("artifact-commit manifest decode failed: {error}"))
                })?;
            manifest.validate()?;
            let canonical = serde_json::to_vec(&manifest).map_err(|error| {
                integrity(format!("artifact-commit manifest encode failed: {error}"))
            })?;
            if canonical != row.payload
                || manifest.id.as_str() != row.entity_id
                || manifest.semantic_version != row.semantic_version
                || manifest.source_fingerprint != row.source_fingerprint
            {
                return Err(integrity(
                    "artifact-commit row does not canonically bind its manifest",
                ));
            }
            if let Some(prepared) = artifacts
                .iter()
                .find(|artifact| artifact.id() == &manifest.id)
            {
                if prepared.manifest != manifest {
                    return Err(PersistenceError::FingerprintMismatch);
                }
            } else {
                if !self.artifact_reachable(&current, &manifest.id)? {
                    return Err(integrity(
                        "artifact-commit is neither predecessor-reachable nor prepared",
                    ));
                }
                let stored = self.open_artifact_unchecked(&manifest.id, &manifest.artifact_kind)?;
                if stored.manifest() != &manifest {
                    return Err(PersistenceError::FingerprintMismatch);
                }
            }
        }

        let mut derived_nodes = Vec::<PreparedArtifact>::new();
        let candidate_aliases = if family_projection.candidate_alias_entries.is_empty() {
            current.query_roots.candidate_aliases.clone()
        } else {
            let (root, prepared) = self.path_copy_family_index(
                &current.query_roots.candidate_aliases,
                FamilyQueryIndexKind::CandidateAliases,
                &family_projection.candidate_alias_entries,
                context,
            )?;
            derived_nodes.extend(prepared);
            root
        };
        let mut derived_root = |kind: FamilyQueryIndexKind,
                                predecessor: &WarehouseArtifactId,
                                entries: Vec<FamilyQueryIndexEntry>|
         -> Result<WarehouseArtifactId, PersistenceError> {
            if entries.is_empty() {
                return Ok(predecessor.clone());
            }
            let (root, prepared) =
                self.path_copy_family_index(predecessor, kind, &entries, context)?;
            derived_nodes.extend(prepared);
            Ok(root)
        };
        let current_releases = derived_root(
            FamilyQueryIndexKind::CurrentReleases,
            &current.query_roots.current_releases,
            family_projection.current_release_entries.clone(),
        )?;
        let decision_history = derived_root(
            FamilyQueryIndexKind::DecisionHistory,
            &current.query_roots.decision_history,
            family_projection.decision_history_entries.clone(),
        )?;
        let publication_order = derived_root(
            FamilyQueryIndexKind::PublicationOrder,
            &current.query_roots.publication_order,
            generic_row_index_entries(&batch.rows, FamilyQueryIndexKind::PublicationOrder)?,
        )?;
        let entity_lookup = derived_root(
            FamilyQueryIndexKind::EntityLookup,
            &current.query_roots.entity_lookup,
            generic_row_index_entries(&batch.rows, FamilyQueryIndexKind::EntityLookup)?,
        )?;
        let dependency_reverse = derived_root(
            FamilyQueryIndexKind::DependencyReverse,
            &current.query_roots.dependency_reverse,
            generic_row_index_entries(&batch.rows, FamilyQueryIndexKind::DependencyReverse)?,
        )?;
        let reachable_artifacts = derived_root(
            FamilyQueryIndexKind::ReachableArtifacts,
            &current.query_roots.reachable_artifacts,
            reachable_artifact_index_entries(&batch.rows)?,
        )?;
        let query_roots = WarehouseQueryRoots::derive(
            current_releases,
            decision_history,
            candidate_aliases,
            publication_order,
            entity_lookup,
            dependency_reverse,
            reachable_artifacts,
        )?;
        let successor = current.successor(&batch, query_roots.clone())?;
        let mut artifact_objects = artifacts
            .iter()
            .map(|artifact| artifact.object.clone())
            .collect::<Vec<_>>();
        artifact_objects.extend(derived_nodes.iter().map(|artifact| artifact.object.clone()));
        let attempt = operational_attempt("batch", batch.id.as_str(), context)?;
        let attempt_dir = self.root_join(&format!("staging/{attempt}"));
        create_dirs(&attempt_dir).map_err(fs_error)?;
        let batch_staged = attempt_dir.join("batch.parquet");
        let commit_staged = attempt_dir.join("manifest.parquet");
        let batch_bytes = serde_json::to_vec(&batch)
            .map_err(|error| integrity(format!("batch encode failed: {error}")))?;
        let commit = WarehouseBatchCommit::from_batch(&batch, query_roots)?;
        let commit_bytes = serde_json::to_vec(&commit)
            .map_err(|error| integrity(format!("batch commit encode failed: {error}")))?;
        let total = batch_bytes
            .len()
            .checked_add(commit_bytes.len())
            .ok_or_else(|| PersistenceError::LimitExceeded("batch bytes overflow".into()))?;
        if total > self.inner.config.max_batch_metadata_bytes {
            return Err(PersistenceError::LimitExceeded(
                "batch exceeds max_batch_metadata_bytes".to_string(),
            ));
        }
        write_batch_parquet(&batch_staged, &batch)?;
        write_batch_commit_parquet(&commit_staged, &batch.id, &commit)?;
        let decoded_batch = read_batch_parquet(
            &batch_staged,
            &batch.id,
            self.inner.config.max_batch_metadata_rows,
            self.inner.config.max_batch_metadata_bytes,
        )?;
        let decoded_commit = read_batch_commit_parquet(
            &commit_staged,
            &batch.id,
            self.inner.config.max_batch_metadata_bytes,
        )?;
        if decoded_batch != batch || decoded_commit != commit {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let batch_object = PreparedObject {
            #[cfg(windows)]
            binding: windows::PreparedBinding::open(&batch_staged)?,
            file_sha256: sha256_file(&batch_staged)?,
            byte_len: fs::metadata(&batch_staged).map_err(fs_error)?.len(),
            final_path: self.batch_path(&batch.id),
            staged_path: batch_staged,
        };
        let manifest_object = PreparedObject {
            #[cfg(windows)]
            binding: windows::PreparedBinding::open(&commit_staged)?,
            file_sha256: sha256_file(&commit_staged)?,
            byte_len: fs::metadata(&commit_staged).map_err(fs_error)?.len(),
            final_path: self.manifest_path(&batch.id),
            staged_path: commit_staged,
        };
        let preparation_fingerprint = prepared_batch_fingerprint(
            &self.inner.canonical_root,
            &self.inner.config.research_namespace,
            &attempt,
            &batch,
            &successor,
            &artifact_objects,
            &batch_object,
            &manifest_object,
        )?;
        Ok(PreparedWarehouseBatch {
            canonical_root: self.inner.canonical_root.clone(),
            namespace: self.inner.config.research_namespace.clone(),
            attempt,
            batch,
            commit,
            successor,
            artifacts: artifact_objects,
            batch_object,
            manifest_object,
            preparation_fingerprint,
        })
    }

    pub fn publish_batch(&self, prepared: &PreparedWarehouseBatch) -> Result<(), PersistenceError> {
        self.require_writable("publish_batch")?;
        self.initialize()?;
        self.validate_prepared_batch(prepared)?;
        self.with_writer_lock(|| {
            let current = self.read_head()?.ok_or(PersistenceError::NotFound)?;
            if current.batch_id.as_ref() == Some(&prepared.batch.id)
                && current.deterministic_fingerprint == prepared.successor.deterministic_fingerprint
            {
                self.validate_committed_batch(&prepared.batch.id)?;
                #[cfg(windows)]
                sync_dir(&self.root_join("heads"))?;
                return Ok(());
            }
            if current.batch_id != prepared.batch.expected_prior_namespace_head
                || current.deterministic_fingerprint
                    != prepared.batch.expected_prior_namespace_head_fingerprint
            {
                return Err(PersistenceError::Conflict(
                    "namespace head no longer matches prepared predecessor".to_string(),
                ));
            }
            self.advance_publication_generation()?;
            for object in &prepared.artifacts {
                promote_prevalidated_immutable(object)?;
            }
            promote_prevalidated_immutable(&prepared.batch_object)?;
            promote_prevalidated_immutable(&prepared.manifest_object)?;
            let mut all = prepared.artifacts.iter().collect::<Vec<_>>();
            all.push(&prepared.batch_object);
            all.push(&prepared.manifest_object);
            Self::sync_object_directories(&all)?;
            self.write_head(&prepared.successor)?;
            Ok(())
        })
    }

    pub fn path_copy_family_index(
        &self,
        root: &WarehouseArtifactId,
        kind: FamilyQueryIndexKind,
        entries: &[FamilyQueryIndexEntry],
        context: &ArtifactWriteContext,
    ) -> Result<(WarehouseArtifactId, Vec<PreparedArtifact>), PersistenceError> {
        self.require_writable("path_copy_family_index")?;
        context.validate()?;
        if entries.windows(2).any(|pair| pair[0].key >= pair[1].key) {
            return Err(integrity(
                "query-index delta keys must be strictly byte-sorted",
            ));
        }
        if entries.len() > self.inner.config.max_batch_metadata_rows {
            return Err(PersistenceError::LimitExceeded(
                "query-index delta exceeds the batch row bound".to_string(),
            ));
        }
        let mut builder = LocalQueryIndexBuilder {
            ctx: self.query_index_ctx(),
            staged: HashMap::new(),
            committed: RefCell::new(HashMap::new()),
        };
        let mut current = root.clone();
        for entry in entries {
            validate_query_index_key(kind, &entry.key)?;
            validate_query_index_value(kind, &entry.value)?;
            current = match insert_local_query_index_entry(
                &mut builder,
                &current,
                kind,
                &entry.key,
                &entry.value,
                kind == FamilyQueryIndexKind::CurrentReleases,
            )? {
                QueryIndexInsertResult::Single(node) => node.id,
                QueryIndexInsertResult::Split { left, right } => {
                    let level = left
                        .node
                        .level
                        .checked_add(1)
                        .ok_or_else(|| integrity("query-index level overflow"))?;
                    build_local_query_index_branch(
                        &mut builder,
                        kind,
                        level,
                        vec![left.id, right.id],
                    )?
                    .id
                }
            };
        }
        let mut reachable = std::collections::HashSet::new();
        collect_staged_query_nodes(&current, &builder.staged, &mut reachable)?;
        let mut reachable_staged = reachable
            .into_iter()
            .filter(|id| builder.staged.contains_key(id))
            .collect::<Vec<_>>();
        reachable_staged.sort();
        let mut artifacts = Vec::with_capacity(reachable_staged.len());
        for id in reachable_staged {
            let node = builder
                .staged
                .get(&id)
                .ok_or_else(|| integrity("reachable staged query node disappeared"))?;
            let prepared = self.put_query_index_node(node, context)?;
            if prepared.id().as_str() != id {
                return Err(PersistenceError::FingerprintMismatch);
            }
            artifacts.push(prepared);
        }
        Ok((current, artifacts))
    }

    pub(crate) fn validate_prepared_artifact(
        &self,
        prepared: &PreparedArtifact,
    ) -> Result<(), PersistenceError> {
        refuse_ungranted_execution_artifact(&prepared.manifest.artifact_kind)?;
        if prepared.canonical_root != self.inner.canonical_root
            || prepared.namespace != self.inner.config.research_namespace
            || prepared.attempt.is_empty()
        {
            return Err(integrity("prepared artifact belongs to another store"));
        }
        prepared.manifest.validate()?;
        validate_prepared_object(&prepared.object)?;
        let actual_path = if prepared.object.staged_path.exists() {
            &prepared.object.staged_path
        } else {
            &prepared.object.final_path
        };
        let stored_writer = if is_query_index_artifact(&prepared.manifest.artifact_kind) {
            read_query_index_storage(
                actual_path,
                &prepared.manifest,
                Some(&prepared.first_writer),
                self.inner.config.max_artifact_bytes,
            )?
            .1
        } else {
            validate_artifact_storage(
                actual_path,
                &prepared.manifest,
                Some(&prepared.first_writer),
            )?
        };
        if stored_writer != prepared.first_writer {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let expected = prepared_artifact_fingerprint(
            &prepared.canonical_root,
            &prepared.namespace,
            &prepared.attempt,
            &prepared.manifest,
            &prepared.first_writer,
            &prepared.object,
        )?;
        if expected != prepared.preparation_fingerprint {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }

    fn validate_prepared_batch(
        &self,
        prepared: &PreparedWarehouseBatch,
    ) -> Result<(), PersistenceError> {
        if prepared.canonical_root != self.inner.canonical_root
            || prepared.namespace != self.inner.config.research_namespace
            || prepared.attempt.is_empty()
        {
            return Err(integrity("prepared batch belongs to another store"));
        }
        prepared.batch.validate()?;
        prepared.commit.validate_for(&prepared.batch)?;
        prepared.successor.validate()?;
        if prepared.commit.query_roots != prepared.successor.query_roots
            || prepared.commit.batch_id.as_str()
                != prepared
                    .successor
                    .batch_id
                    .as_ref()
                    .map(WarehouseBatchId::as_str)
                    .unwrap_or("")
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        for object in &prepared.artifacts {
            validate_prepared_object(object)?;
        }
        validate_prepared_object(&prepared.batch_object)?;
        validate_prepared_object(&prepared.manifest_object)?;
        let expected = prepared_batch_fingerprint(
            &prepared.canonical_root,
            &prepared.namespace,
            &prepared.attempt,
            &prepared.batch,
            &prepared.successor,
            &prepared.artifacts,
            &prepared.batch_object,
            &prepared.manifest_object,
        )?;
        if expected != prepared.preparation_fingerprint {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}
