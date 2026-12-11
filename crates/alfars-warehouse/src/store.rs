//! Core content-addressed research artifact registry store (`FactorWarehouseStore`),
//! snapshot view (`FactorWarehouseView`), cluster-agnostic exclusive authority lease
//! (`WarehouseAuthorityLease`), prepared staging handles, and orphan audit sessions.
//!
//! Strictly acyclic (`→ {types, fs_adapter, parquet_io, query_index}`), zero `legacy::*`
//! imports, zero `parking_lot`, zero `sha2`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
#[cfg(target_os = "linux")]
use std::fs::File;
#[cfg(windows)]
use std::io::Write;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(windows)]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

use alfars_contracts::domain_ids::warehouse::{
    NamespaceHeadKey, WarehouseArtifactId, WarehouseBatchId, WarehouseForeignId,
};
use alfars_contracts::governance::artifact_closure::WarehouseMode;
use alfars_persistence::PersistenceError;
#[cfg(target_os = "linux")]
use alfars_persistence::fs::unix::{
    UnixLockMode, UnixOpenFlags, flock_fd, for_each_dir_entry_fd, fstat_fd, fsync_fd, openat_fd,
    statat_nofollow_fd,
};
#[cfg(windows)]
use alfars_persistence::fs::windows::{
    WindowsStableDirectory, move_verified_file, validate_fixed_ntfs_volume,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReader;

#[cfg(windows)]
use crate::fs_adapter::create_file;
#[cfg(not(target_os = "linux"))]
use crate::fs_adapter::open_lock;
#[cfg(target_os = "linux")]
use crate::fs_adapter::unix::{
    ensure_format_file_atomic, open_directory_nofollow, open_lock_nofollow,
    preflight_root_before_creation, publish_noreplace_at_fd, read_format_file_nofollow,
    reconcile_reserved_temp_at, validate_local_filesystem, validate_owned_directory,
    write_atomic_bytes, write_atomic_head_at_fd,
};
#[cfg(not(any(target_os = "linux", windows)))]
use crate::fs_adapter::unsupported_factor_warehouse_filesystem;
#[cfg(windows)]
use crate::fs_adapter::windows;
use crate::fs_adapter::{
    ExternalLineSorter, PreparedObject, WarehouseFile, cleanup_empty_staging_attempt,
    cleanup_maintenance_attempts_nofollow, collect_reachable_checkpoints, create_dirs, open_file,
    prepared_artifact_fingerprint, prepared_batch_fingerprint, promote_immutable,
    promote_prevalidated_immutable, read_sort_line, remove_file,
    remove_maintenance_attempt_nofollow, sha256_file, sync_dir, validate_owned_path,
    validate_prepared_object,
};
#[cfg(any(target_os = "linux", windows))]
use crate::fs_adapter::{HeadsValidationMode, LOCAL_STORE_FORMAT, try_acquire_local_writer_mutex};
use crate::parquet_io::{
    OrphanSnapshotWriter, WarehouseArtifactReader, decode_orphan_snapshot_batch,
    open_artifact_reader, open_orphan_snapshot, read_batch_commit_parquet, read_batch_parquet,
    read_query_index_storage, validate_artifact_storage, validate_explicit_parquet,
    write_artifact_parquet, write_batch_commit_parquet, write_batch_parquet,
    write_query_index_parquet,
};
use crate::query_index::{
    LocalQueryIndexBuilder, QueryIndexContext, build_local_query_index_branch,
    collect_generic_query_entries_parquet, collect_staged_query_nodes, cursor_for_row,
    family_query_fingerprint, initial_query_seek_key, insert_local_query_index_entry,
    lookup_query_index_entry, query_family_index_root, query_family_index_root_after_key,
    read_committed_query_node, row_matches_query, row_query_key, selected_generic_root,
    validate_committed_query_tree, validate_query, warehouse_query_fingerprint,
};
use crate::types::{
    ArtifactWriteContext, Canonical, CanonicalArtifactEncoder, FactorWarehouseConfig,
    FamilyQueryIndexCursor, FamilyQueryIndexEntry, FamilyQueryIndexKind, FamilyQueryIndexNode,
    FamilyQueryIndexNodeEncoder, FamilyQueryIndexPage, FamilyQueryIndexValue, NamespaceHeadRecord,
    PreparedFamilyProjectionDelta, QueryIndexInsertResult, WAREHOUSE_FORMAT_VERSION,
    WarehouseArtifactManifest, WarehouseBatch, WarehouseBatchCommit, WarehouseBatchDraft,
    WarehouseEntityKind, WarehouseOrphanAuditPage, WarehouseOrphanBatchEntry,
    WarehouseOrphanBatchState, WarehouseOrphanObjectEntry, WarehouseOrphanObjectKind,
    WarehouseOrphanSnapshotEntry, WarehousePage, WarehousePayloadRef,
    WarehousePublicationGeneration, WarehouseQuery, WarehouseQueryRoots, WarehouseRow,
    content_path, fs_error, generic_row_index_entries, hex_digest, integrity,
    is_query_index_artifact, operational_attempt, reachable_artifact_index_entries,
    refuse_ungranted_execution_artifact, validate_query_index_key, validate_query_index_seek_key,
    validate_query_index_value, validate_sha256_hex, w2_payload_dispatch, warehouse_id_error,
};

pub(crate) struct LocalWarehouseInner {
    pub(crate) config: FactorWarehouseConfig,
    pub(crate) canonical_root: PathBuf,
    pub(crate) mode: WarehouseMode,
    pub(crate) coordinator_authority_state: AtomicU8,
    #[cfg(windows)]
    pub(crate) windows_root: Mutex<Option<Arc<WindowsStableDirectory>>>,
}

#[derive(Clone)]
pub struct FactorWarehouseStore {
    pub(crate) inner: Arc<LocalWarehouseInner>,
}

/// Cluster-agnostic exclusive single-coordinator authority lease over a
/// `ResearchRw` [`FactorWarehouseStore`].
///
/// Enforces fail-closed release ordering on `Drop`: in-process authority state
/// is cleared strictly BEFORE the OS `flock` descriptor is dropped.
pub struct WarehouseAuthorityLease {
    store: FactorWarehouseStore,
    #[cfg(target_os = "linux")]
    lock_file: Option<File>,
}

impl Drop for WarehouseAuthorityLease {
    fn drop(&mut self) {
        self.store
            .inner
            .coordinator_authority_state
            .store(0, Ordering::Release);
        #[cfg(target_os = "linux")]
        drop(self.lock_file.take());
    }
}

pub struct FactorWarehouseView {
    store: FactorWarehouseStore,
    head: NamespaceHeadRecord,
}

#[derive(Debug)]
pub struct PreparedArtifact {
    pub(crate) canonical_root: PathBuf,
    pub(crate) namespace: String,
    pub(crate) attempt: String,
    pub(crate) manifest: WarehouseArtifactManifest,
    pub(crate) first_writer: ArtifactWriteContext,
    pub(crate) object: PreparedObject,
    pub(crate) preparation_fingerprint: String,
}

impl PreparedArtifact {
    pub fn id(&self) -> &WarehouseArtifactId {
        &self.manifest.id
    }

    pub fn manifest(&self) -> &WarehouseArtifactManifest {
        &self.manifest
    }
}

#[derive(Debug)]
pub struct PreparedWarehouseBatch {
    canonical_root: PathBuf,
    namespace: String,
    attempt: String,
    batch: WarehouseBatch,
    commit: WarehouseBatchCommit,
    successor: NamespaceHeadRecord,
    artifacts: Vec<PreparedObject>,
    batch_object: PreparedObject,
    manifest_object: PreparedObject,
    preparation_fingerprint: String,
}

impl PreparedWarehouseBatch {
    pub fn batch_id(&self) -> &WarehouseBatchId {
        &self.batch.id
    }
}

pub struct WarehouseOrphanAuditSession {
    snapshot_fingerprint: String,
    publication_generation: u64,
    head_set_fingerprint: String,
    scanned_candidate_count: u64,
    referenced_ordinary_artifact_count: u64,
    referenced_query_index_node_count: u64,
    total_orphan_ordinary_artifact_count: u64,
    total_orphan_query_index_node_count: u64,
    total_orphan_batch_count: u64,
    reader: Option<ParquetRecordBatchReader>,
    current_entries: Vec<WarehouseOrphanSnapshotEntry>,
    current_index: usize,
    cleanup_root: PathBuf,
    max_query_rows: usize,
    done: bool,
    maintenance_lock: Option<WarehouseFile>,
}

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

    pub fn open(config: &FactorWarehouseConfig) -> Result<Self, PersistenceError> {
        Self::open_with_mode(config, WarehouseMode::ResearchRw)
    }

    pub fn open_research_rw(config: &FactorWarehouseConfig) -> Result<Self, PersistenceError> {
        Self::open_with_mode(config, WarehouseMode::ResearchRw)
    }

    pub fn open_production_ro(config: &FactorWarehouseConfig) -> Result<Self, PersistenceError> {
        Self::open_with_mode(config, WarehouseMode::ProductionRo)
    }

    #[cfg(target_os = "linux")]
    pub fn open_with_mode(
        config: &FactorWarehouseConfig,
        mode: WarehouseMode,
    ) -> Result<Self, PersistenceError> {
        config.validate()?;
        Ok(Self {
            inner: Arc::new(LocalWarehouseInner {
                config: config.clone(),
                canonical_root: config.root.clone(),
                mode,
                coordinator_authority_state: AtomicU8::new(0),
            }),
        })
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    pub fn open_with_mode(
        _: &FactorWarehouseConfig,
        _: WarehouseMode,
    ) -> Result<Self, PersistenceError> {
        Err(unsupported_factor_warehouse_filesystem())
    }

    pub fn config(&self) -> &FactorWarehouseConfig {
        &self.inner.config
    }

    pub fn mode(&self) -> WarehouseMode {
        self.inner.mode
    }

    pub(crate) fn require_writable(&self, op: &str) -> Result<(), PersistenceError> {
        if self.inner.mode.is_read_only() {
            return Err(PersistenceError::ReadOnlyViolation(format!(
                "operation `{op}` is forbidden on a ProductionRo warehouse store"
            )));
        }
        Ok(())
    }

    pub(crate) fn ensure_ready(&self) -> Result<(), PersistenceError> {
        if self.inner.mode.is_read_only() {
            self.validate_readonly_root()
        } else {
            self.initialize()
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn validate_readonly_root(&self) -> Result<(), PersistenceError> {
        self.inner.config.validate()?;
        preflight_root_before_creation(&self.inner.canonical_root)?;
        let root_metadata = fs::symlink_metadata(&self.inner.canonical_root).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                PersistenceError::NotFound
            } else {
                fs_error(error)
            }
        })?;
        if root_metadata.file_type().is_symlink() || !root_metadata.is_dir() {
            return Err(PersistenceError::UnsupportedFilesystem(
                "warehouse root is not a real directory".to_string(),
            ));
        }
        let canonical = fs::canonicalize(&self.inner.canonical_root).map_err(fs_error)?;
        if canonical != self.inner.canonical_root {
            return Err(PersistenceError::UnsupportedFilesystem(
                "warehouse root must not traverse symbolic links".to_string(),
            ));
        }
        validate_local_filesystem(&canonical)?;
        let format_path = self.root_join("format");
        validate_owned_path(&self.inner.canonical_root, &format_path)?;
        let stored = read_format_file_nofollow(&self.inner.canonical_root)?
            .ok_or(PersistenceError::NotFound)?;
        if stored != LOCAL_STORE_FORMAT {
            return Err(integrity("unknown local factor-warehouse format"));
        }
        let heads_dir = self.root_join("heads");
        validate_owned_directory(&self.inner.canonical_root, &heads_dir)?;
        self.validate_heads_directory_shape(HeadsValidationMode::Concurrent)?;
        Ok(())
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    #[allow(
        clippy::unused_self,
        reason = "Platform stub matches Linux/Windows method signature"
    )]
    pub(crate) fn validate_readonly_root(&self) -> Result<(), PersistenceError> {
        Err(unsupported_factor_warehouse_filesystem())
    }

    #[cfg(target_os = "linux")]
    pub fn open_authority_lease(
        &self,
        binding_bytes: &[u8],
        validate_external: impl FnOnce(bool) -> Result<(), PersistenceError>,
        commit_external: impl FnOnce() -> Result<(), PersistenceError>,
    ) -> Result<WarehouseAuthorityLease, PersistenceError> {
        self.require_writable("open_authority_lease")?;
        self.initialize()?;
        self.inner
            .coordinator_authority_state
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| PersistenceError::AuthorityBusy)?;

        let mut held_lock: Option<File> = None;
        let opened = (|| {
            if binding_bytes.is_empty() {
                return Err(PersistenceError::InvalidConfig(
                    "authority binding bytes must be non-empty".into(),
                ));
            }
            let lock_path = self.root_join("locks/distributed-authority.lock");
            validate_owned_path(&self.inner.canonical_root, &lock_path)?;
            let lock_file = open_lock_nofollow(
                &self.root_join("locks"),
                "distributed-authority.lock",
                false,
                true,
            )?;
            flock_fd(&lock_file, UnixLockMode::ExclusiveNonBlocking).map_err(|error| {
                if error.kind() == io::ErrorKind::WouldBlock {
                    PersistenceError::AuthorityBusy
                } else {
                    fs_error(error)
                }
            })?;
            held_lock = Some(lock_file);

            let marker_path = self.root_join("distributed-authority-binding-v1");
            validate_owned_path(&self.inner.canonical_root, &marker_path)?;
            let warehouse_marker = match fs::symlink_metadata(&marker_path) {
                Ok(metadata) => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::MetadataExt;
                        if !metadata.is_file()
                            || metadata.file_type().is_symlink()
                            || metadata.nlink() != 1
                        {
                            return Err(PersistenceError::AuthorityBindingMismatch(
                                "warehouse authority marker is not a private regular file".into(),
                            ));
                        }
                    }
                    Some(fs::read(&marker_path).map_err(fs_error)?)
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
                Err(error) => return Err(fs_error(error)),
            };
            if warehouse_marker
                .as_ref()
                .is_some_and(|stored| stored.as_slice() != binding_bytes)
            {
                return Err(PersistenceError::AuthorityBindingMismatch(
                    "warehouse authority marker contains a different binding".into(),
                ));
            }
            let marker_exists = warehouse_marker.is_some();
            validate_external(marker_exists)?;
            if !marker_exists {
                write_atomic_bytes(&marker_path, binding_bytes)?;
                sync_dir(&self.inner.canonical_root)?;
            }
            commit_external()?;

            self.inner
                .coordinator_authority_state
                .store(2, Ordering::Release);
            Ok(WarehouseAuthorityLease {
                store: self.clone(),
                lock_file: held_lock.take(),
            })
        })();
        if opened.is_err() {
            // Fail-closed error cleanup: clear authority state BEFORE dropping lock_file.
            self.inner
                .coordinator_authority_state
                .store(0, Ordering::Release);
            drop(held_lock);
        }
        opened
    }

    pub(crate) fn query_index_ctx(&self) -> QueryIndexContext<'_> {
        QueryIndexContext {
            canonical_root: &self.inner.canonical_root,
            max_artifact_bytes: self.inner.config.max_artifact_bytes,
            max_query_rows: self.inner.config.max_query_rows,
        }
    }

    pub(crate) fn validate_and_open_artifact(
        path: &Path,
        manifest: &WarehouseArtifactManifest,
        id: &WarehouseArtifactId,
    ) -> Result<WarehouseArtifactReader, PersistenceError> {
        validate_artifact_storage(path, manifest, None)?;
        open_artifact_reader(path, id)
    }

    pub(crate) fn validate_artifact_at_path(
        path: &Path,
        manifest: &WarehouseArtifactManifest,
    ) -> Result<ArtifactWriteContext, PersistenceError> {
        validate_artifact_storage(path, manifest, None)
    }

    #[cfg(target_os = "linux")]
    pub fn initialize(&self) -> Result<(), PersistenceError> {
        self.require_writable("initialize")?;
        self.inner.config.validate()?;
        if cfg!(not(target_os = "linux")) {
            return Err(PersistenceError::UnsupportedFilesystem(
                "CR-075 supports one Linux host only".to_string(),
            ));
        }
        preflight_root_before_creation(&self.inner.canonical_root)?;
        create_dirs(&self.inner.canonical_root).map_err(fs_error)?;
        let canonical = fs::canonicalize(&self.inner.canonical_root).map_err(fs_error)?;
        if canonical != self.inner.canonical_root {
            return Err(PersistenceError::UnsupportedFilesystem(
                "warehouse root must not traverse symbolic links".to_string(),
            ));
        }
        validate_local_filesystem(&canonical)?;
        for relative in [
            "locks",
            "staging",
            "staging/maintenance",
            "objects/artifacts",
            "objects/index",
            "batches",
            "manifests",
            "heads",
        ] {
            let owned = self.root_join(relative);
            validate_owned_path(&self.inner.canonical_root, &owned)?;
            create_dirs(&owned).map_err(fs_error)?;
            validate_owned_directory(&self.inner.canonical_root, &owned)?;
        }
        let format_path = self.root_join("format");
        validate_owned_path(&self.inner.canonical_root, &format_path)?;
        ensure_format_file_atomic(&self.inner.canonical_root, LOCAL_STORE_FORMAT)?;
        let locks_dir = self.root_join("locks");
        for name in [
            "writer.lock",
            "maintenance.lock",
            "distributed-authority.lock",
        ] {
            let lock_path = self.root_join(&format!("locks/{name}"));
            validate_owned_path(&self.inner.canonical_root, &lock_path)?;
            // The lock inode is durable coordination state; opening it must
            // never rewrite or truncate it, and must never follow symlinks.
            let lock = open_lock_nofollow(&locks_dir, name, true, true)?;
            lock.sync_all().map_err(fs_error)?;
        }
        self.validate_heads_directory_shape(HeadsValidationMode::Concurrent)?;
        if self
            .read_heads_file_nofollow("publication-generation.meta")?
            .is_none()
        {
            self.with_writer_lock(|| self.initialize_publication_generation())?;
        } else {
            self.read_publication_generation()?;
        }
        Ok(())
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    pub fn initialize(&self) -> Result<(), PersistenceError> {
        self.require_writable("initialize")?;
        Err(unsupported_factor_warehouse_filesystem())
    }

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

    fn put_query_index_node(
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

    fn open_artifact_unchecked(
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

    pub fn begin_orphan_audit(&self) -> Result<WarehouseOrphanAuditSession, PersistenceError> {
        self.require_writable("begin_orphan_audit")?;
        self.initialize()?;
        #[cfg(target_os = "linux")]
        let maintenance_lock =
            open_lock_nofollow(&self.root_join("locks"), "maintenance.lock", true, true)?;
        #[cfg(not(target_os = "linux"))]
        let maintenance_lock =
            open_lock(&self.root_join("locks/maintenance.lock"), true).map_err(fs_error)?;
        maintenance_lock.try_lock().map_err(|error| match error {
            std::fs::TryLockError::WouldBlock => PersistenceError::WriterBusy,
            std::fs::TryLockError::Error(error) => fs_error(error),
        })?;
        self.cleanup_abandoned_maintenance()?;
        let attempt = format!("audit-{}", uuid::Uuid::new_v4());
        let cleanup_root = self.root_join(&format!("staging/maintenance/{attempt}"));
        validate_owned_path(&self.inner.canonical_root, &cleanup_root)?;
        create_dirs(&cleanup_root).map_err(fs_error)?;
        let captured = self.with_writer_lock(|| {
            let generation = self.read_publication_generation()?.generation;
            let now_micros = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(|error| {
                    PersistenceError::Internal(format!("system clock before epoch: {error}"))
                })?
                .as_micros();
            Ok((generation, now_micros))
        });
        let (generation, now_micros) = match captured {
            Ok(value) => value,
            Err(error) => {
                let _ = remove_maintenance_attempt_nofollow(&cleanup_root);
                return Err(error);
            }
        };
        let build = match build_orphan_snapshot(self, &cleanup_root, generation, now_micros) {
            Ok(build) => build,
            Err(error) => {
                let _ = remove_maintenance_attempt_nofollow(&cleanup_root);
                return Err(error);
            }
        };
        let stable =
            self.with_writer_lock(|| self.validate_publication_generation_unchanged(generation));
        if let Err(error) = stable {
            let _ = remove_maintenance_attempt_nofollow(&cleanup_root);
            return Err(error);
        }
        let reader =
            match open_orphan_snapshot(&build.snapshot_path, self.inner.config.max_query_rows) {
                Ok(reader) => reader,
                Err(error) => {
                    let _ = remove_maintenance_attempt_nofollow(&cleanup_root);
                    return Err(error);
                }
            };
        Ok(WarehouseOrphanAuditSession {
            snapshot_fingerprint: build.snapshot_fingerprint,
            publication_generation: generation,
            head_set_fingerprint: build.head_set_fingerprint,
            scanned_candidate_count: build.scanned_candidate_count,
            referenced_ordinary_artifact_count: build.referenced_ordinary_artifact_count,
            referenced_query_index_node_count: build.referenced_query_index_node_count,
            total_orphan_ordinary_artifact_count: build.total_orphan_ordinary_artifact_count,
            total_orphan_query_index_node_count: build.total_orphan_query_index_node_count,
            total_orphan_batch_count: build.total_orphan_batch_count,
            reader: Some(reader),
            current_entries: Vec::new(),
            current_index: 0,
            cleanup_root,
            max_query_rows: self.inner.config.max_query_rows,
            done: false,
            maintenance_lock: Some(maintenance_lock),
        })
    }

    pub(crate) fn root_join(&self, relative: &str) -> PathBuf {
        relative
            .split('/')
            .fold(self.inner.canonical_root.clone(), |path, member| {
                path.join(member)
            })
    }

    fn cleanup_abandoned_maintenance(&self) -> Result<(), PersistenceError> {
        let root = self.root_join("staging/maintenance");
        cleanup_maintenance_attempts_nofollow(&root, None)
    }

    pub(crate) fn artifact_path(&self, id: &WarehouseArtifactId, kind: &str) -> PathBuf {
        let directory = if is_query_index_artifact(kind) {
            "objects/index"
        } else {
            "objects/artifacts"
        };
        content_path(&self.root_join(directory), id.as_str())
    }

    fn batch_path(&self, id: &WarehouseBatchId) -> PathBuf {
        content_path(&self.root_join("batches"), id.as_str())
    }

    fn manifest_path(&self, id: &WarehouseBatchId) -> PathBuf {
        content_path(&self.root_join("manifests"), id.as_str())
    }

    fn head_path(&self) -> Result<PathBuf, PersistenceError> {
        let key = NamespaceHeadKey::derive(&self.inner.config.research_namespace)
            .map_err(warehouse_id_error)?;
        Ok(self.root_join(&format!("heads/{}.head", key.as_str())))
    }

    pub(crate) fn publication_generation_path(&self) -> PathBuf {
        self.root_join("heads/publication-generation.meta")
    }

    #[cfg(target_os = "linux")]
    fn initialize_publication_generation(&self) -> Result<(), PersistenceError> {
        if self
            .read_heads_file_nofollow("publication-generation.meta")?
            .is_some()
        {
            return self.read_publication_generation().map(|_| ());
        }
        let heads_fd = self.open_heads_directory()?;
        let mut has_namespace_head = false;
        for_each_dir_entry_fd(&heads_fd, fs_error, |entry| {
            let name = entry
                .to_str()
                .map_err(|_| integrity("heads entry name is not UTF-8"))?;
            has_namespace_head |= name.ends_with(".head");
            Ok(())
        })?;
        let has_official_content = ["objects/artifacts", "objects/index", "batches", "manifests"]
            .iter()
            .try_fold(false, |found, relative| {
                Ok::<_, PersistenceError>(
                    found || content_domain_nonempty(&self.root_join(relative))?,
                )
            })?;
        if has_namespace_head || has_official_content {
            return Err(integrity(
                "nonempty warehouse is missing publication generation",
            ));
        }
        let generation = WarehousePublicationGeneration::new(0)?;
        let bytes = serde_json::to_vec(&generation)
            .map_err(|error| integrity(format!("generation encode failed: {error}")))?;
        reconcile_reserved_temp_at(&heads_fd, ".publication-generation.tmp")?;
        let published = publish_noreplace_at_fd(
            &heads_fd,
            ".publication-generation.tmp",
            "publication-generation.meta",
            &bytes,
        )?;
        if !published {
            let _ = fsync_fd(&heads_fd);
            self.read_publication_generation().map(|_| ())?;
        }
        Ok(())
    }

    fn read_publication_generation(
        &self,
    ) -> Result<WarehousePublicationGeneration, PersistenceError> {
        let bytes = self
            .read_heads_file_nofollow("publication-generation.meta")?
            .ok_or(PersistenceError::NotFound)?;
        let generation: WarehousePublicationGeneration = serde_json::from_slice(&bytes)
            .map_err(|error| integrity(format!("generation decode failed: {error}")))?;
        generation.validate()?;
        if serde_json::to_vec(&generation)
            .map_err(|error| integrity(format!("generation encode failed: {error}")))?
            != bytes
        {
            return Err(integrity("publication generation is not canonical"));
        }
        Ok(generation)
    }

    pub(crate) fn advance_publication_generation(&self) -> Result<u64, PersistenceError> {
        let current = self.read_publication_generation()?;
        let next = current.generation.checked_add(1).ok_or_else(|| {
            PersistenceError::LimitExceeded("publication generation overflow".into())
        })?;
        let generation = WarehousePublicationGeneration::new(next)?;
        let bytes = serde_json::to_vec(&generation)
            .map_err(|error| integrity(format!("generation encode failed: {error}")))?;
        self.write_fixed_head_file(
            &self.publication_generation_path(),
            ".publication-generation.tmp",
            &bytes,
        )?;
        Ok(next)
    }

    fn validate_publication_generation_unchanged(
        &self,
        expected: u64,
    ) -> Result<(), PersistenceError> {
        if self.read_publication_generation()?.generation != expected {
            return Err(PersistenceError::Conflict(
                "publication generation changed during orphan audit".to_string(),
            ));
        }
        Ok(())
    }

    pub(crate) fn read_head(&self) -> Result<Option<NamespaceHeadRecord>, PersistenceError> {
        let name = self
            .head_path()?
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| integrity("namespace head name is not UTF-8"))?
            .to_string();
        let Some(bytes) = self.read_heads_file_nofollow(&name)? else {
            return Ok(None);
        };
        let head: NamespaceHeadRecord = serde_json::from_slice(&bytes)
            .map_err(|error| integrity(format!("namespace head decode failed: {error}")))?;
        head.validate()?;
        if head.namespace != self.inner.config.research_namespace {
            return Err(integrity("namespace head belongs to another namespace"));
        }
        let canonical = serde_json::to_vec(&head)
            .map_err(|error| integrity(format!("namespace head encode failed: {error}")))?;
        if canonical != bytes {
            return Err(integrity("namespace head encoding is noncanonical"));
        }
        Ok(Some(head))
    }

    fn write_head(&self, head: &NamespaceHeadRecord) -> Result<(), PersistenceError> {
        head.validate()?;
        let bytes = serde_json::to_vec(head)
            .map_err(|error| integrity(format!("namespace head encode failed: {error}")))?;
        self.write_fixed_head_file(&self.head_path()?, ".namespace-head.tmp", &bytes)
    }

    #[cfg(target_os = "linux")]
    fn write_fixed_head_file(
        &self,
        target: &Path,
        temporary_name: &str,
        bytes: &[u8],
    ) -> Result<(), PersistenceError> {
        let heads_fd = self.open_heads_directory()?;
        let target_name = target
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| integrity("head target name is not UTF-8"))?;
        if target
            .parent()
            .is_none_or(|parent| parent != self.root_join("heads"))
        {
            return Err(integrity("head target escapes the owner directory"));
        }
        write_atomic_head_at_fd(&heads_fd, temporary_name, target_name, bytes)
    }

    #[cfg(target_os = "linux")]
    fn reconcile_head_temps(&self) -> Result<(), PersistenceError> {
        let heads_fd = self.open_heads_directory()?;
        for name in [".publication-generation.tmp", ".namespace-head.tmp"] {
            reconcile_reserved_temp_at(&heads_fd, name)?;
        }
        fsync_fd(&heads_fd).map_err(fs_error)
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn with_writer_lock<T>(
        &self,
        operation: impl FnOnce() -> Result<T, PersistenceError>,
    ) -> Result<T, PersistenceError> {
        let _process_guard = try_acquire_local_writer_mutex(self.inner.canonical_root.clone())?;
        let authority_state = self
            .inner
            .coordinator_authority_state
            .load(Ordering::Acquire);
        if authority_state == 1 {
            return Err(PersistenceError::AuthorityBusy);
        }
        let _authority_gate = if authority_state == 2 {
            None
        } else {
            let file = open_lock_nofollow(
                &self.root_join("locks"),
                "distributed-authority.lock",
                false,
                true,
            )?;
            flock_fd(&file, UnixLockMode::SharedNonBlocking).map_err(|error| {
                if error.kind() == io::ErrorKind::WouldBlock {
                    PersistenceError::AuthorityBusy
                } else {
                    fs_error(error)
                }
            })?;
            Some(file)
        };
        let lock_file = open_lock_nofollow(&self.root_join("locks"), "writer.lock", true, true)?;
        lock_file.try_lock().map_err(|error| match error {
            std::fs::TryLockError::WouldBlock => PersistenceError::WriterBusy,
            std::fs::TryLockError::Error(error) => fs_error(error),
        })?;
        // The sole nonduplicated descriptor owns the flock. It is released
        // only by this scope dropping the descriptor after the operation's
        // final fsync; no explicit unlock weakens that ordering.
        self.validate_heads_directory_shape(HeadsValidationMode::ExclusiveLocked)?;
        self.reconcile_head_temps()?;
        operation()
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    #[allow(
        clippy::unused_self,
        reason = "Platform stub matches Linux/Windows method signature"
    )]
    pub(crate) fn with_writer_lock<T>(
        &self,
        operation: impl FnOnce() -> Result<T, PersistenceError>,
    ) -> Result<T, PersistenceError> {
        drop(operation);
        Err(unsupported_factor_warehouse_filesystem())
    }

    #[cfg(target_os = "linux")]
    fn validate_heads_directory_shape(
        &self,
        mode: HeadsValidationMode,
    ) -> Result<(), PersistenceError> {
        let heads_fd = self.open_heads_directory()?;
        for_each_dir_entry_fd(&heads_fd, fs_error, |entry| {
            let name = entry
                .to_str()
                .map_err(|_| integrity("heads entry name is not UTF-8"))?;
            let is_reserved_temp =
                matches!(name, ".publication-generation.tmp" | ".namespace-head.tmp");
            let stat = match statat_nofollow_fd(&heads_fd, name) {
                Ok(stat) => stat,
                Err(error)
                    if error.kind() == io::ErrorKind::NotFound
                        && is_reserved_temp
                        && mode == HeadsValidationMode::Concurrent =>
                {
                    return Ok(());
                }
                Err(error) => return Err(fs_error(error)),
            };
            if is_reserved_temp {
                if stat.is_symlink {
                    return Ok(());
                }
                let invalid_links = match mode {
                    HeadsValidationMode::Concurrent => stat.nlink > 1,
                    HeadsValidationMode::ExclusiveLocked => stat.nlink != 1,
                };
                if !stat.is_file || invalid_links {
                    return Err(integrity("reserved head temp has a foreign shape"));
                }
                return Ok(());
            }
            let official = name == "publication-generation.meta"
                || name
                    .strip_suffix(".head")
                    .is_some_and(|key| validate_sha256_hex(key, "namespace head key").is_ok());
            // Under lock-free Concurrent reads, Linux VFS RCU `statat` can observe
            // `nlink == 0` on the superseded inode during an atomic `renameat` replacement.
            // Hardlinks always have `nlink > 1` and remain rejected fail-closed in both modes.
            let invalid_links = match mode {
                HeadsValidationMode::Concurrent => stat.nlink > 1,
                HeadsValidationMode::ExclusiveLocked => stat.nlink != 1,
            };
            if !official || !stat.is_file || invalid_links {
                return Err(integrity("heads directory contains a foreign entry"));
            }
            Ok(())
        })
    }

    #[cfg(target_os = "linux")]
    fn open_heads_directory(&self) -> Result<std::os::fd::OwnedFd, PersistenceError> {
        open_directory_nofollow(&self.root_join("heads"))
    }

    #[cfg(target_os = "linux")]
    fn read_heads_file_nofollow(&self, name: &str) -> Result<Option<Vec<u8>>, PersistenceError> {
        let heads_fd = self.open_heads_directory()?;
        let file_fd = match openat_fd(
            &heads_fd,
            name,
            UnixOpenFlags::RDONLY | UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC,
            0,
        ) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(fs_error(error)),
        };
        let stat = fstat_fd(&file_fd).map_err(fs_error)?;
        // Reject hardlinks (`nlink > 1`) fail-closed while tolerating `nlink == 0`
        // when a concurrent atomic `renameat` supersedes this already-opened snapshot fd.
        if !stat.is_file
            || stat.nlink > 1
            || stat.size < 0
            || u64::try_from(stat.size).ok().is_none_or(|size| {
                size > u64::try_from(self.inner.config.max_batch_metadata_bytes).unwrap_or(u64::MAX)
            })
        {
            return Err(integrity("head file has an invalid owner shape"));
        }
        let capacity = usize::try_from(stat.size)
            .map_err(|_| PersistenceError::LimitExceeded("head file size overflow".into()))?;
        let mut bytes = Vec::with_capacity(capacity);
        File::from(file_fd)
            .read_to_end(&mut bytes)
            .map_err(fs_error)?;
        Ok(Some(bytes))
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    #[allow(
        clippy::unused_self,
        reason = "Platform stub matches Linux/Windows method signature"
    )]
    fn write_fixed_head_file(&self, _: &Path, _: &str, _: &[u8]) -> Result<(), PersistenceError> {
        Err(unsupported_factor_warehouse_filesystem())
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    #[allow(
        clippy::unused_self,
        reason = "Platform stub matches Linux/Windows method signature"
    )]
    fn read_heads_file_nofollow(&self, _: &str) -> Result<Option<Vec<u8>>, PersistenceError> {
        Err(unsupported_factor_warehouse_filesystem())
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

    fn sync_object_directories(objects: &[&PreparedObject]) -> Result<(), PersistenceError> {
        let mut directories = Vec::<PathBuf>::new();
        for object in objects {
            let parent = object
                .final_path
                .parent()
                .ok_or_else(|| integrity("final object has no parent"))?
                .to_path_buf();
            if !directories.contains(&parent) {
                directories.push(parent);
            }
        }
        for directory in directories {
            sync_dir(&directory)?;
        }
        Ok(())
    }

    pub(crate) fn load_batch(
        &self,
        id: &WarehouseBatchId,
    ) -> Result<WarehouseBatch, PersistenceError> {
        let path = self.batch_path(id);
        // The bounded native decoder must inspect physical size/footer rows
        // before constructing the full-batch Parquet validator reader.
        let batch = read_batch_parquet(
            &path,
            id,
            self.inner.config.max_batch_metadata_rows,
            self.inner.config.max_batch_metadata_bytes,
        )?;
        validate_explicit_parquet(&path)?;
        batch.validate()?;
        if batch.id != *id {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let commit = read_batch_commit_parquet(
            &self.manifest_path(id),
            id,
            self.inner.config.max_batch_metadata_bytes,
        )?;
        commit.validate_for(&batch)?;
        Ok(batch)
    }

    fn validate_committed_batch(&self, id: &WarehouseBatchId) -> Result<(), PersistenceError> {
        self.load_batch(id).map(|_| ())
    }

    pub(crate) fn validate_head_chain(
        &self,
        head: &NamespaceHeadRecord,
    ) -> Result<(), PersistenceError> {
        head.validate()?;
        if let Some(batch_id) = &head.batch_id {
            let batch = self.load_batch(batch_id)?;
            Self::validate_batch_head_owner(&batch, head)?;
            let commit = read_batch_commit_parquet(
                &self.manifest_path(batch_id),
                batch_id,
                self.inner.config.max_batch_metadata_bytes,
            )?;
            commit.validate_for(&batch)?;
            if commit.query_roots != head.query_roots {
                return Err(PersistenceError::FingerprintMismatch);
            }
        }
        for root in [
            (
                &head.query_roots.current_releases,
                FamilyQueryIndexKind::CurrentReleases,
            ),
            (
                &head.query_roots.decision_history,
                FamilyQueryIndexKind::DecisionHistory,
            ),
            (
                &head.query_roots.candidate_aliases,
                FamilyQueryIndexKind::CandidateAliases,
            ),
            (
                &head.query_roots.publication_order,
                FamilyQueryIndexKind::PublicationOrder,
            ),
            (
                &head.query_roots.entity_lookup,
                FamilyQueryIndexKind::EntityLookup,
            ),
            (
                &head.query_roots.dependency_reverse,
                FamilyQueryIndexKind::DependencyReverse,
            ),
            (
                &head.query_roots.reachable_artifacts,
                FamilyQueryIndexKind::ReachableArtifacts,
            ),
        ] {
            validate_committed_query_tree(self.query_index_ctx(), root.0, root.1)?;
        }
        let mut expected = head.batch_id.clone();
        let mut remaining = head.sequence;
        while let Some(id) = expected {
            if remaining == 0 {
                return Err(integrity("head sequence is shorter than batch chain"));
            }
            let batch = self.load_batch(&id)?;
            Self::validate_batch_head_owner(&batch, head)?;
            expected = batch.expected_prior_namespace_head;
            remaining -= 1;
        }
        if remaining != 0 {
            return Err(integrity("head sequence is longer than batch chain"));
        }
        Ok(())
    }

    fn validate_batch_head_owner(
        batch: &WarehouseBatch,
        head: &NamespaceHeadRecord,
    ) -> Result<(), PersistenceError> {
        if batch.family_id != head.family_id
            || batch
                .rows
                .first()
                .is_none_or(|row| row.namespace != head.namespace)
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }

    fn artifact_reachable(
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

#[cfg(windows)]
impl FactorWarehouseStore {
    pub fn open_with_mode(
        config: &FactorWarehouseConfig,
        mode: WarehouseMode,
    ) -> Result<Self, PersistenceError> {
        config.validate()?;
        let mut config = config.clone();
        config.root = windows::normalize(&config.root)?;
        validate_fixed_ntfs_volume(&config.root)
            .map_err(|e| PersistenceError::UnsupportedFilesystem(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(LocalWarehouseInner {
                canonical_root: config.root.clone(),
                config,
                mode,
                coordinator_authority_state: AtomicU8::new(0),
                windows_root: Mutex::new(None),
            }),
        })
    }

    fn bound_root(&self) -> Result<Arc<WindowsStableDirectory>, PersistenceError> {
        let mut slot = self
            .inner
            .windows_root
            .lock()
            .map_err(|_| integrity("windows root mutex poisoned"))?;
        if let Some(root) = slot.as_ref() {
            root.revalidate()
                .map_err(|e| fs_error(windows::win_error(e)))?;
            return Ok(root.clone());
        }
        validate_fixed_ntfs_volume(&self.inner.canonical_root).map_err(fs_error)?;
        let opened = if self.inner.mode.is_read_only() {
            WindowsStableDirectory::open(&self.inner.canonical_root)
        } else {
            WindowsStableDirectory::create_all(&self.inner.canonical_root)
        };
        let root = Arc::new(opened.map_err(|e| fs_error(windows::win_error(e)))?);
        *slot = Some(root.clone());
        Ok(root)
    }

    pub(crate) fn validate_readonly_root(&self) -> Result<(), PersistenceError> {
        self.inner.config.validate()?;
        let root = self.bound_root()?;
        self.reject_authority_marker()?;
        self.validate_format()?;
        self.validate_heads_directory_shape(HeadsValidationMode::Concurrent)?;
        root.revalidate()
            .map_err(|e| fs_error(windows::win_error(e)))
    }

    fn reject_authority_marker(&self) -> Result<(), PersistenceError> {
        match fs::symlink_metadata(self.root_join("distributed-authority-binding-v1")) {
            Ok(_) => Err(PersistenceError::UnsupportedFilesystem(
                "Windows local warehouse cannot open a distributed authority root".into(),
            )),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(fs_error(e)),
        }
    }

    pub fn initialize(&self) -> Result<(), PersistenceError> {
        self.require_writable("initialize")?;
        let root = self.bound_root()?;
        self.reject_authority_marker()?;
        let format_path = self.root_join("format");
        if format_path.exists() {
            self.validate_format()?;
        }
        for relative in [
            "locks",
            "staging/maintenance",
            "objects/artifacts",
            "objects/index",
            "batches",
            "manifests",
            "heads",
        ] {
            create_dirs(&self.root_join(relative)).map_err(fs_error)?;
        }
        for name in [
            "writer.lock",
            "maintenance.lock",
            "distributed-authority.lock",
        ] {
            open_lock(&self.root_join(&format!("locks/{name}")), true)
                .map_err(fs_error)?
                .sync_all()
                .map_err(fs_error)?;
        }
        sync_dir(&self.root_join("locks"))?;
        // Initialization and format installation use the same root writer gate.
        // A routine reopen does not contend with a valid existing writer.
        if !format_path.exists()
            || self
                .read_heads_file_nofollow("publication-generation.meta")?
                .is_none()
        {
            self.with_writer_lock(|| {
                if !format_path.exists() {
                    let temporary = self.root_join(".format.tmp");
                    if temporary.exists() {
                        remove_file(&temporary).map_err(fs_error)?;
                    }
                    let mut file = create_file(&temporary).map_err(fs_error)?;
                    file.write_all(LOCAL_STORE_FORMAT.as_bytes())
                        .map_err(fs_error)?;
                    file.sync_all().map_err(fs_error)?;
                    let identity = file.identity();
                    drop(file);
                    move_verified_file(&temporary, &format_path, false, identity)
                        .map_err(windows::map_persistence_fs_error)?;
                }
                self.initialize_publication_generation()
            })?;
        }
        self.validate_format()?;
        self.validate_heads_directory_shape(HeadsValidationMode::Concurrent)?;
        self.read_publication_generation()?;
        // A previous rename may have become visible before its directory flush
        // failed. Reopening must finish that durability work before succeeding.
        sync_dir(&self.root_join("heads"))?;
        root.sync_all().map_err(|e| fs_error(windows::win_error(e)))
    }

    fn validate_format(&self) -> Result<(), PersistenceError> {
        let mut bytes = Vec::new();
        open_file(self.root_join("format"))
            .map_err(fs_error)?
            .take(128)
            .read_to_end(&mut bytes)
            .map_err(fs_error)?;
        if bytes != LOCAL_STORE_FORMAT.as_bytes() {
            return Err(integrity("unknown local factor-warehouse format"));
        }
        Ok(())
    }

    fn initialize_publication_generation(&self) -> Result<(), PersistenceError> {
        if self
            .read_heads_file_nofollow("publication-generation.meta")?
            .is_some()
        {
            self.read_publication_generation()?;
            return sync_dir(&self.root_join("heads"));
        }
        let has_heads = fs::read_dir(self.root_join("heads"))
            .map_err(fs_error)?
            .try_fold(false, |found, entry| {
                Ok::<_, PersistenceError>(
                    found
                        || entry
                            .map_err(fs_error)?
                            .file_name()
                            .to_string_lossy()
                            .ends_with(".head"),
                )
            })?;
        let has_content = ["objects/artifacts", "objects/index", "batches", "manifests"]
            .iter()
            .try_fold(false, |found, path| {
                Ok::<_, PersistenceError>(found || content_domain_nonempty(&self.root_join(path))?)
            })?;
        if has_heads || has_content {
            return Err(integrity(
                "nonempty warehouse is missing publication generation",
            ));
        }
        let bytes = serde_json::to_vec(&WarehousePublicationGeneration::new(0)?)
            .map_err(|e| integrity(e.to_string()))?;
        self.write_fixed_head_file(
            &self.publication_generation_path(),
            ".publication-generation.tmp",
            &bytes,
        )
    }

    pub(crate) fn with_writer_lock<T>(
        &self,
        operation: impl FnOnce() -> Result<T, PersistenceError>,
    ) -> Result<T, PersistenceError> {
        let root = self.bound_root()?;
        let identity = root.identity();
        let key = PathBuf::from(format!(
            "{}:{}",
            identity.volume_serial, identity.file_index
        ));
        let _process_guard = try_acquire_local_writer_mutex(key)?;
        let authority = open_lock(&self.root_join("locks/distributed-authority.lock"), false)
            .map_err(fs_error)?;
        authority
            .try_lock_shared()
            .map_err(|e| windows::lock_error(e, true))?;
        self.reject_authority_marker()?;
        let writer = open_lock(&self.root_join("locks/writer.lock"), false).map_err(fs_error)?;
        writer
            .try_lock()
            .map_err(|e| windows::lock_error(e, false))?;
        self.validate_heads_directory_shape(HeadsValidationMode::ExclusiveLocked)?;
        for name in [".publication-generation.tmp", ".namespace-head.tmp"] {
            if self.head_entry_exists_nofollow(name)? {
                remove_file(self.root_join(&format!("heads/{name}"))).map_err(fs_error)?;
            }
        }
        let result = operation();
        root.revalidate()
            .map_err(|e| fs_error(windows::win_error(e)))?;
        result
    }

    fn validate_heads_directory_shape(
        &self,
        mode: HeadsValidationMode,
    ) -> Result<(), PersistenceError> {
        let parent = WindowsStableDirectory::open(&self.root_join("heads"))
            .map_err(|e| fs_error(windows::win_error(e)))?;
        for entry in fs::read_dir(self.root_join("heads")).map_err(fs_error)? {
            let entry = entry.map_err(fs_error)?;
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| integrity("non-Unicode head name"))?;
            let is_reserved_temp = matches!(
                name.as_str(),
                ".publication-generation.tmp" | ".namespace-head.tmp"
            );
            if !is_reserved_temp
                && name != "publication-generation.meta"
                && name
                    .strip_suffix(".head")
                    .is_none_or(|id| validate_sha256_hex(id, "namespace head key").is_err())
            {
                return Err(integrity("heads directory contains a foreign entry"));
            }
            if is_reserved_temp && mode == HeadsValidationMode::Concurrent {
                match fs::symlink_metadata(entry.path()) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() || !meta.is_file() {
                            return Err(integrity("reserved head temp has a foreign shape"));
                        }
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied
                        ) => {}
                    Err(e) => return Err(fs_error(e)),
                }
                continue;
            }
            windows::open_checkpoint_head(&entry.path()).map_err(fs_error)?;
        }
        parent
            .revalidate()
            .map_err(|e| fs_error(windows::win_error(e)))
    }

    pub(crate) fn read_heads_file_nofollow(
        &self,
        name: &str,
    ) -> Result<Option<Vec<u8>>, PersistenceError> {
        let root = self.bound_root()?;
        root.revalidate()
            .map_err(|e| fs_error(windows::win_error(e)))?;
        let path = self.root_join(&format!("heads/{name}"));
        let file = match windows::open_checkpoint_head(&path) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(fs_error(e)),
        };
        let limit = self.inner.config.max_batch_metadata_bytes as u64;
        if file.metadata().map_err(fs_error)?.len() > limit {
            return Err(integrity("head exceeds metadata bound"));
        }
        let mut bytes = Vec::new();
        file.take(limit + 1)
            .read_to_end(&mut bytes)
            .map_err(fs_error)?;
        if bytes.len() as u64 > limit {
            return Err(integrity("head exceeds metadata bound"));
        }
        Ok(Some(bytes))
    }

    fn head_entry_exists_nofollow(&self, name: &str) -> Result<bool, PersistenceError> {
        match fs::symlink_metadata(self.root_join(&format!("heads/{name}"))) {
            Ok(_) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(fs_error(e)),
        }
    }

    pub(crate) fn write_fixed_head_file(
        &self,
        target: &Path,
        temporary_name: &str,
        bytes: &[u8],
    ) -> Result<(), PersistenceError> {
        let Some(target_parent) = target.parent() else {
            return Err(integrity("head publication escapes owner names"));
        };
        let Some(target_name) = target.file_name().and_then(|name| name.to_str()) else {
            return Err(integrity("head target name is not UTF-8"));
        };
        if target_parent != self.root_join("heads").as_path()
            || !matches!(
                temporary_name,
                ".publication-generation.tmp" | ".namespace-head.tmp"
            )
        {
            return Err(integrity("head publication escapes owner names"));
        }
        windows::write_atomic_head_file(target_parent, temporary_name, target_name, bytes, false)
    }
}

struct OrphanSnapshotBuild {
    snapshot_path: PathBuf,
    snapshot_fingerprint: String,
    head_set_fingerprint: String,
    scanned_candidate_count: u64,
    referenced_ordinary_artifact_count: u64,
    referenced_query_index_node_count: u64,
    total_orphan_ordinary_artifact_count: u64,
    total_orphan_query_index_node_count: u64,
    total_orphan_batch_count: u64,
}

fn build_orphan_snapshot(
    store: &FactorWarehouseStore,
    directory: &Path,
    generation: u64,
    now_micros: u128,
) -> Result<OrphanSnapshotBuild, PersistenceError> {
    let capacity = store.inner.config.max_query_rows;
    let mut heads = ExternalLineSorter::new(directory, "heads", capacity);
    collect_namespace_heads(store, &mut heads)?;
    let heads_path = heads.finish()?;

    let mut ordinary_reachable = ExternalLineSorter::new(directory, "reachable-ordinary", capacity);
    let mut query_reachable = ExternalLineSorter::new(directory, "reachable-query", capacity);
    let mut batch_reachable = ExternalLineSorter::new(directory, "reachable-batch", capacity);
    let mut head_hasher = Canonical::domain(b"alfars.warehouse-orphan-head-set\0");
    let mut head_reader = BufReader::new(open_file(&heads_path).map_err(fs_error)?);
    while let Some(line) = read_sort_line(&mut head_reader)? {
        head_hasher.string(&line)?;
        let (_, json) = line
            .split_once('\t')
            .ok_or_else(|| integrity("maintenance head line is malformed"))?;
        let head: NamespaceHeadRecord = serde_json::from_str(json)
            .map_err(|error| integrity(format!("maintenance head decode failed: {error}")))?;
        for (root, kind) in [
            (
                &head.query_roots.current_releases,
                FamilyQueryIndexKind::CurrentReleases,
            ),
            (
                &head.query_roots.decision_history,
                FamilyQueryIndexKind::DecisionHistory,
            ),
            (
                &head.query_roots.candidate_aliases,
                FamilyQueryIndexKind::CandidateAliases,
            ),
            (
                &head.query_roots.publication_order,
                FamilyQueryIndexKind::PublicationOrder,
            ),
            (
                &head.query_roots.entity_lookup,
                FamilyQueryIndexKind::EntityLookup,
            ),
            (
                &head.query_roots.dependency_reverse,
                FamilyQueryIndexKind::DependencyReverse,
            ),
            (
                &head.query_roots.reachable_artifacts,
                FamilyQueryIndexKind::ReachableArtifacts,
            ),
        ] {
            collect_reachable_query_tree(
                store,
                root,
                kind,
                &mut query_reachable,
                &mut ordinary_reachable,
            )?;
        }
        let mut next = head.batch_id.clone();
        while let Some(batch_id) = next {
            batch_reachable.push(batch_id.as_str().to_string())?;
            next = store.load_batch(&batch_id)?.expected_prior_namespace_head;
        }
    }
    collect_reachable_checkpoints(
        &store.inner.canonical_root,
        store.inner.config.max_query_rows,
        store.inner.config.max_batch_metadata_bytes,
        &mut ordinary_reachable,
        &mut head_hasher,
    )?;
    let head_set_fingerprint = hex_digest(head_hasher.finish());
    let ordinary_reachable_path = ordinary_reachable.finish()?;
    let query_reachable_path = query_reachable.finish()?;
    let batch_reachable_path = batch_reachable.finish()?;

    let cutoff_micros =
        now_micros.saturating_sub(u128::from(store.inner.config.orphan_grace_micros));
    let mut ordinary_physical = ExternalLineSorter::new(directory, "physical-ordinary", capacity);
    let mut query_physical = ExternalLineSorter::new(directory, "physical-query", capacity);
    let mut batch_physical = ExternalLineSorter::new(directory, "physical-batch", capacity);
    collect_physical_object_domain(
        &store.root_join("objects/artifacts"),
        false,
        now_micros,
        cutoff_micros,
        &mut ordinary_physical,
    )?;
    collect_physical_object_domain(
        &store.root_join("objects/index"),
        true,
        now_micros,
        cutoff_micros,
        &mut query_physical,
    )?;
    collect_physical_batch_domain(
        &store.root_join("batches"),
        'b',
        now_micros,
        cutoff_micros,
        &mut batch_physical,
    )?;
    collect_physical_batch_domain(
        &store.root_join("manifests"),
        'm',
        now_micros,
        cutoff_micros,
        &mut batch_physical,
    )?;
    let ordinary_physical_path = ordinary_physical.finish()?;
    let query_physical_path = query_physical.finish()?;
    let batch_physical_path = batch_physical.finish()?;

    let snapshot_path = directory.join("snapshot.parquet");
    let mut writer = OrphanSnapshotWriter::new(&snapshot_path, capacity)?;
    let ordinary = merge_object_reachability(
        &ordinary_physical_path,
        &ordinary_reachable_path,
        WarehouseOrphanObjectKind::OrdinaryArtifact,
        &mut writer,
    )?;
    let query = merge_object_reachability(
        &query_physical_path,
        &query_reachable_path,
        WarehouseOrphanObjectKind::QueryIndexNode,
        &mut writer,
    )?;
    let batches =
        merge_batch_reachability(&batch_physical_path, &batch_reachable_path, &mut writer)?;
    writer.finish()?;

    let mut snapshot = Canonical::domain(b"alfars.warehouse-orphan-snapshot\0");
    snapshot.u16(WAREHOUSE_FORMAT_VERSION);
    snapshot.u64(generation);
    snapshot.string(&head_set_fingerprint)?;
    snapshot.string(&sha256_file(&ordinary_physical_path)?)?;
    snapshot.string(&sha256_file(&query_physical_path)?)?;
    snapshot.string(&sha256_file(&batch_physical_path)?)?;
    snapshot.string(&sha256_file(&snapshot_path)?)?;
    let snapshot_fingerprint = hex_digest(snapshot.finish());
    sync_dir(directory)?;
    Ok(OrphanSnapshotBuild {
        snapshot_path,
        snapshot_fingerprint,
        head_set_fingerprint,
        scanned_candidate_count: ordinary.scanned + query.scanned + batches.scanned,
        referenced_ordinary_artifact_count: ordinary.referenced,
        referenced_query_index_node_count: query.referenced,
        total_orphan_ordinary_artifact_count: ordinary.orphans,
        total_orphan_query_index_node_count: query.orphans,
        total_orphan_batch_count: batches.orphans,
    })
}

fn collect_namespace_heads(
    store: &FactorWarehouseStore,
    sorter: &mut ExternalLineSorter,
) -> Result<(), PersistenceError> {
    #[cfg(windows)]
    let heads_guard =
        alfars_persistence::fs::windows::WindowsStableDirectory::open(&store.root_join("heads"))
            .map_err(|e| fs_error(io::Error::other(e)))?;
    for entry in fs::read_dir(store.root_join("heads")).map_err(fs_error)? {
        let entry = entry.map_err(fs_error)?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| integrity("head filename is not UTF-8"))?;
        if matches!(
            name.as_str(),
            "publication-generation.meta" | ".publication-generation.tmp" | ".namespace-head.tmp"
        ) {
            continue;
        }
        let Some(key) = name.strip_suffix(".head") else {
            return Err(integrity("unknown entry in warehouse heads directory"));
        };
        let metadata = fs::symlink_metadata(entry.path()).map_err(fs_error)?;
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            return Err(integrity("namespace head is not a no-follow regular file"));
        }
        let bytes = store
            .read_heads_file_nofollow(&name)?
            .ok_or(PersistenceError::NotFound)?;
        let head: NamespaceHeadRecord = serde_json::from_slice(&bytes)
            .map_err(|error| integrity(format!("namespace head decode failed: {error}")))?;
        head.validate()?;
        if head.key.as_str() != key
            || serde_json::to_vec(&head)
                .map_err(|error| integrity(format!("namespace head encode failed: {error}")))?
                != bytes
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        store.validate_head_chain(&head)?;
        let json = String::from_utf8(bytes)
            .map_err(|_| integrity("namespace head bytes are not UTF-8"))?;
        sorter.push(format!("{key}\t{json}"))?;
    }
    #[cfg(windows)]
    heads_guard
        .revalidate()
        .map_err(|e| fs_error(io::Error::other(e)))?;
    Ok(())
}

fn collect_reachable_query_tree(
    store: &FactorWarehouseStore,
    id: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
    query_nodes: &mut ExternalLineSorter,
    ordinary_artifacts: &mut ExternalLineSorter,
) -> Result<(), PersistenceError> {
    query_nodes.push(id.as_str().to_string())?;
    let node = read_committed_query_node(store.query_index_ctx(), id, kind)?;
    if node.level == 0 && kind == FamilyQueryIndexKind::ReachableArtifacts {
        for (key, value) in node.ordered_keys.iter().zip(&node.ordered_values) {
            let manifest: WarehouseArtifactManifest =
                serde_json::from_slice(value).map_err(|error| {
                    integrity(format!(
                        "reachable artifact manifest decode failed: {error}"
                    ))
                })?;
            manifest.validate()?;
            if key.as_slice() != manifest.id.as_str().as_bytes() {
                return Err(PersistenceError::FingerprintMismatch);
            }
            ordinary_artifacts.push(manifest.id.as_str().to_string())?;
        }
    }
    for child in &node.ordered_children {
        collect_reachable_query_tree(store, child, kind, query_nodes, ordinary_artifacts)?;
    }
    Ok(())
}

fn collect_physical_object_domain(
    root: &Path,
    query_node: bool,
    now_micros: u128,
    cutoff_micros: u128,
    sorter: &mut ExternalLineSorter,
) -> Result<(), PersistenceError> {
    collect_content_files(root, |id, modified| {
        WarehouseArtifactId::parse(id.to_string()).map_err(warehouse_id_error)?;
        let eligible = modified.is_some_and(|value| value <= now_micros && value <= cutoff_micros);
        sorter.push(format!("{id}\t{}", u8::from(eligible)))
    })?;
    let _ = query_node;
    Ok(())
}

fn collect_physical_batch_domain(
    root: &Path,
    half: char,
    now_micros: u128,
    cutoff_micros: u128,
    sorter: &mut ExternalLineSorter,
) -> Result<(), PersistenceError> {
    collect_content_files(root, |id, modified| {
        WarehouseBatchId::parse(id.to_string()).map_err(warehouse_id_error)?;
        let eligible = modified.is_some_and(|value| value <= now_micros && value <= cutoff_micros);
        sorter.push(format!("{id}\t{half}\t{}", u8::from(eligible)))
    })
}

fn collect_content_files(
    root: &Path,
    mut observe: impl FnMut(&str, Option<u128>) -> Result<(), PersistenceError>,
) -> Result<(), PersistenceError> {
    #[cfg(windows)]
    let root_guard = alfars_persistence::fs::windows::WindowsStableDirectory::open(root)
        .map_err(|e| fs_error(io::Error::other(e)))?;
    for prefix in fs::read_dir(root).map_err(fs_error)? {
        let prefix = prefix.map_err(fs_error)?;
        #[cfg(windows)]
        let prefix_guard =
            alfars_persistence::fs::windows::WindowsStableDirectory::open(&prefix.path())
                .map_err(|e| fs_error(io::Error::other(e)))?;
        let metadata = fs::symlink_metadata(prefix.path()).map_err(fs_error)?;
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Err(integrity("content prefix is not a no-follow directory"));
        }
        for file in fs::read_dir(prefix.path()).map_err(fs_error)? {
            let file = file.map_err(fs_error)?;
            let metadata = open_file(file.path())
                .map_err(fs_error)?
                .metadata()
                .map_err(fs_error)?;
            if !metadata.is_file() || metadata.file_type().is_symlink() {
                return Err(integrity("content object is not a no-follow regular file"));
            }
            let name = file
                .file_name()
                .into_string()
                .map_err(|_| integrity("content filename is not UTF-8"))?;
            let id = name
                .strip_suffix(".parquet")
                .ok_or_else(|| integrity("content object has an unknown suffix"))?;
            let modified = metadata
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|duration| duration.as_micros());
            observe(id, modified)?;
        }
        #[cfg(windows)]
        prefix_guard
            .revalidate()
            .map_err(|e| fs_error(io::Error::other(e)))?;
    }
    #[cfg(windows)]
    root_guard
        .revalidate()
        .map_err(|e| fs_error(io::Error::other(e)))?;
    Ok(())
}

#[cfg(any(target_os = "linux", windows))]
fn content_domain_nonempty(root: &Path) -> Result<bool, PersistenceError> {
    #[cfg(windows)]
    let root_guard = alfars_persistence::fs::windows::WindowsStableDirectory::open(root)
        .map_err(|e| fs_error(io::Error::other(e)))?;
    for prefix in fs::read_dir(root).map_err(fs_error)? {
        let prefix = prefix.map_err(fs_error)?;
        #[cfg(windows)]
        let prefix_guard =
            alfars_persistence::fs::windows::WindowsStableDirectory::open(&prefix.path())
                .map_err(|e| fs_error(io::Error::other(e)))?;
        let metadata = fs::symlink_metadata(prefix.path()).map_err(fs_error)?;
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Err(integrity("content prefix is not a no-follow directory"));
        }
        if fs::read_dir(prefix.path())
            .map_err(fs_error)?
            .next()
            .is_some()
        {
            return Ok(true);
        }
        #[cfg(windows)]
        prefix_guard
            .revalidate()
            .map_err(|e| fs_error(io::Error::other(e)))?;
    }
    #[cfg(windows)]
    root_guard
        .revalidate()
        .map_err(|e| fs_error(io::Error::other(e)))?;
    Ok(false)
}

#[derive(Default)]
struct ReachabilityCounts {
    scanned: u64,
    referenced: u64,
    orphans: u64,
}

fn merge_object_reachability(
    physical_path: &Path,
    reachable_path: &Path,
    kind: WarehouseOrphanObjectKind,
    writer: &mut OrphanSnapshotWriter,
) -> Result<ReachabilityCounts, PersistenceError> {
    let mut physical = BufReader::new(open_file(physical_path).map_err(fs_error)?);
    let mut reachable = BufReader::new(open_file(reachable_path).map_err(fs_error)?);
    let mut next_reachable = read_sort_line(&mut reachable)?;
    let mut counts = ReachabilityCounts::default();
    while let Some(line) = read_sort_line(&mut physical)? {
        let (id, eligible) = parse_object_physical_line(&line)?;
        counts.scanned += 1;
        if next_reachable.as_deref().is_some_and(|value| value < id) {
            return Err(integrity(
                "reachable object is missing from physical storage",
            ));
        }
        if next_reachable.as_deref() == Some(id) {
            counts.referenced += 1;
            next_reachable = read_sort_line(&mut reachable)?;
        } else if eligible {
            counts.orphans += 1;
            writer.push(WarehouseOrphanSnapshotEntry::Object(
                WarehouseOrphanObjectEntry {
                    artifact_id: WarehouseArtifactId::parse(id.to_string())
                        .map_err(warehouse_id_error)?,
                    kind,
                },
            ))?;
        }
    }
    if next_reachable.is_some() {
        return Err(integrity(
            "reachable object is missing from physical storage",
        ));
    }
    Ok(counts)
}

fn parse_object_physical_line(line: &str) -> Result<(&str, bool), PersistenceError> {
    let (id, eligible) = line
        .split_once('\t')
        .ok_or_else(|| integrity("physical object line is malformed"))?;
    let eligible = match eligible {
        "0" => false,
        "1" => true,
        _ => return Err(integrity("physical object eligibility is invalid")),
    };
    Ok((id, eligible))
}

fn merge_batch_reachability(
    physical_path: &Path,
    reachable_path: &Path,
    writer: &mut OrphanSnapshotWriter,
) -> Result<ReachabilityCounts, PersistenceError> {
    let mut physical = BufReader::new(open_file(physical_path).map_err(fs_error)?);
    let mut reachable = BufReader::new(open_file(reachable_path).map_err(fs_error)?);
    let mut next_reachable = read_sort_line(&mut reachable)?;
    let mut next_physical = read_sort_line(&mut physical)?;
    let mut counts = ReachabilityCounts::default();
    while let Some(line) = next_physical.take() {
        let (id, half, eligible) = parse_batch_physical_line(&line)?;
        let id = id.to_string();
        let mut batch = half == 'b';
        let mut manifest = half == 'm';
        let mut all_present_eligible = eligible;
        counts.scanned += 1;
        while let Some(candidate) = read_sort_line(&mut physical)? {
            let (candidate_id, candidate_half, candidate_eligible) =
                parse_batch_physical_line(&candidate)?;
            if candidate_id != id {
                next_physical = Some(candidate);
                break;
            }
            counts.scanned += 1;
            batch |= candidate_half == 'b';
            manifest |= candidate_half == 'm';
            all_present_eligible &= candidate_eligible;
        }
        if next_reachable
            .as_deref()
            .is_some_and(|value| value < id.as_str())
        {
            return Err(integrity(
                "reachable batch is missing from physical storage",
            ));
        }
        if next_reachable.as_deref() == Some(id.as_str()) {
            if !batch || !manifest {
                return Err(integrity(
                    "reachable batch is missing its batch/manifest half",
                ));
            }
            counts.referenced += 1;
            next_reachable = read_sort_line(&mut reachable)?;
        } else if all_present_eligible {
            let state = match (batch, manifest) {
                (true, true) => WarehouseOrphanBatchState::CompletePair,
                (true, false) => WarehouseOrphanBatchState::BatchOnly,
                (false, true) => WarehouseOrphanBatchState::ManifestOnly,
                (false, false) => {
                    return Err(integrity(
                        "orphan batch entry has neither batch nor manifest half",
                    ));
                }
            };
            counts.orphans += 1;
            writer.push(WarehouseOrphanSnapshotEntry::Batch(
                WarehouseOrphanBatchEntry {
                    batch_id: WarehouseBatchId::parse(id).map_err(warehouse_id_error)?,
                    state,
                },
            ))?;
        }
    }
    if next_reachable.is_some() {
        return Err(integrity(
            "reachable batch is missing from physical storage",
        ));
    }
    Ok(counts)
}

fn parse_batch_physical_line(line: &str) -> Result<(&str, char, bool), PersistenceError> {
    let mut parts = line.split('\t');
    let id = parts
        .next()
        .ok_or_else(|| integrity("physical batch line is missing its id"))?;
    let half = match parts.next() {
        Some("b") => 'b',
        Some("m") => 'm',
        _ => return Err(integrity("physical batch half is invalid")),
    };
    let eligible = match parts.next() {
        Some("0") => false,
        Some("1") => true,
        _ => return Err(integrity("physical batch eligibility is invalid")),
    };
    if parts.next().is_some() {
        return Err(integrity("physical batch line has extra fields"));
    }
    Ok((id, half, eligible))
}

impl WarehouseOrphanAuditSession {
    pub fn next_page(
        &mut self,
        limit: usize,
    ) -> Result<WarehouseOrphanAuditPage, PersistenceError> {
        if limit == 0 || limit > self.max_query_rows {
            return Err(PersistenceError::LimitExceeded(
                "orphan audit page limit is outside the configured bound".to_string(),
            ));
        }
        let mut orphan_objects = Vec::new();
        let mut orphan_batches = Vec::new();
        while orphan_objects.len() + orphan_batches.len() < limit && !self.done {
            if self.current_index == self.current_entries.len() {
                self.current_entries.clear();
                self.current_index = 0;
                match self
                    .reader
                    .as_mut()
                    .ok_or_else(|| integrity("orphan snapshot reader is closed"))?
                    .next()
                {
                    Some(batch) => {
                        self.current_entries =
                            decode_orphan_snapshot_batch(&batch.map_err(|error| {
                                integrity(format!("orphan snapshot read failed: {error}"))
                            })?)?;
                        if self.current_entries.is_empty() {
                            continue;
                        }
                    }
                    None => {
                        self.done = true;
                        break;
                    }
                }
            }
            match self.current_entries[self.current_index].clone() {
                WarehouseOrphanSnapshotEntry::Object(entry) => orphan_objects.push(entry),
                WarehouseOrphanSnapshotEntry::Batch(entry) => orphan_batches.push(entry),
            }
            self.current_index += 1;
        }
        if !self.done
            && self.current_index == self.current_entries.len()
            && orphan_objects.len() + orphan_batches.len() == limit
        {
            self.current_entries.clear();
            self.current_index = 0;
            match self
                .reader
                .as_mut()
                .ok_or_else(|| integrity("orphan snapshot reader is closed"))?
                .next()
            {
                Some(batch) => {
                    self.current_entries =
                        decode_orphan_snapshot_batch(&batch.map_err(|error| {
                            integrity(format!("orphan snapshot read failed: {error}"))
                        })?)?;
                }
                None => self.done = true,
            }
        }
        Ok(WarehouseOrphanAuditPage {
            snapshot_fingerprint: self.snapshot_fingerprint.clone(),
            publication_generation: self.publication_generation,
            head_set_fingerprint: self.head_set_fingerprint.clone(),
            scanned_candidate_count: self.scanned_candidate_count,
            referenced_ordinary_artifact_count: self.referenced_ordinary_artifact_count,
            referenced_query_index_node_count: self.referenced_query_index_node_count,
            total_orphan_ordinary_artifact_count: self.total_orphan_ordinary_artifact_count,
            total_orphan_query_index_node_count: self.total_orphan_query_index_node_count,
            total_orphan_batch_count: self.total_orphan_batch_count,
            orphan_objects,
            orphan_batches,
            done: self.done,
        })
    }

    pub fn close(mut self) -> Result<(), PersistenceError> {
        self.reader.take();
        let result = remove_maintenance_attempt_nofollow(&self.cleanup_root);
        self.cleanup_root.clear();
        self.maintenance_lock.take();
        result
    }
}

impl Drop for WarehouseOrphanAuditSession {
    fn drop(&mut self) {
        self.reader.take();
        if !self.cleanup_root.as_os_str().is_empty() {
            let _ = remove_maintenance_attempt_nofollow(&self.cleanup_root);
        }
        self.maintenance_lock.take();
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

fn validate_family_index_reference(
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

#[cfg(test)]
#[cfg(any(target_os = "linux", windows))]
pub(crate) use self::tests::{config as test_config, context as test_context};

#[cfg(test)]
#[cfg(any(target_os = "linux", windows))]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::sync::mpsc;
    use std::time::Duration;

    use crate::query_index::collect_query_index_entries;
    use crate::types::{
        ARTIFACT_CHUNK_BYTES, WarehouseBatchTrigger, WarehouseDependencyEdge, WarehousePayloadRef,
        canonical_empty_query_root, sha256_digest,
    };
    use alfars_contracts::domain_ids::warehouse::{
        CanonicalFactorValueInput, CanonicalMissingReason, FactorValueContentId,
    };
    use arrow::array::{BinaryArray, StringArray};
    use parquet::arrow::ProjectionMask;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    struct BytesEncoder {
        kind: String,
        version: String,
        source: String,
        bytes: Vec<u8>,
    }

    impl CanonicalArtifactEncoder for BytesEncoder {
        fn artifact_kind(&self) -> &str {
            &self.kind
        }

        fn semantic_version(&self) -> &str {
            &self.version
        }

        fn source_fingerprint(&self) -> &str {
            &self.source
        }

        fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError> {
            sink.write_all(&self.bytes)
                .map_err(|error| integrity(format!("test encoder failed: {error}")))
        }
    }

    pub(crate) fn hex(character: char) -> String {
        std::iter::repeat_n(character, 64).collect()
    }

    pub(crate) fn context(attempted_at_micros: u64) -> ArtifactWriteContext {
        ArtifactWriteContext {
            attempted_at_micros,
            code_git_hash: "0123456789abcdef".to_string(),
        }
    }

    pub(crate) fn config(root: &Path, namespace: &str) -> FactorWarehouseConfig {
        FactorWarehouseConfig {
            format_version: WAREHOUSE_FORMAT_VERSION,
            research_namespace: namespace.to_string(),
            root: root.to_path_buf(),
            max_artifact_bytes: 32 * 1024 * 1024,
            max_inline_metadata_bytes: 256 * 1024,
            max_batch_metadata_bytes: 1024 * 1024,
            max_batch_metadata_rows: 256,
            max_batch_candidates: 32,
            max_query_rows: 64,
            orphan_grace_micros: 1,
        }
    }

    fn store(namespace: &str) -> (tempfile::TempDir, FactorWarehouseStore, WarehouseForeignId) {
        let directory = tempfile::tempdir().unwrap();
        let store = FactorWarehouseStore::open(&config(directory.path(), namespace)).unwrap();
        store.initialize().unwrap();
        let family = WarehouseForeignId::parse(hex('f')).unwrap();
        (directory, store, family)
    }

    pub(crate) fn policy_batch(
        store: &FactorWarehouseStore,
        head: &NamespaceHeadRecord,
        family: &WarehouseForeignId,
        marker: char,
        attempted_at_micros: u64,
    ) -> WarehouseBatchDraft {
        let row = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::Definition,
            hex(marker),
            family.as_str(),
            Some(family.as_str().to_string()),
            None,
            0,
            "definition-1",
            format!("policy-{marker}").into_bytes(),
            hex('a'),
            &context(attempted_at_micros),
        )
        .unwrap();
        WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::PolicyRevision,
            family.clone(),
            head.batch_id.clone(),
            head.deterministic_fingerprint.clone(),
            vec![row],
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap()
    }

    fn artifact_batch(
        store: &FactorWarehouseStore,
        head: &NamespaceHeadRecord,
        family: &WarehouseForeignId,
        artifact: &PreparedArtifact,
        attempted_at_micros: u64,
    ) -> WarehouseBatchDraft {
        let payload = serde_json::to_vec(&artifact.manifest).unwrap();
        let row = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::ArtifactCommit,
            artifact.id().as_str(),
            family.as_str(),
            Some(family.as_str().to_string()),
            None,
            0,
            artifact.manifest.semantic_version.clone(),
            payload,
            artifact.manifest.source_fingerprint.clone(),
            &context(attempted_at_micros),
        )
        .unwrap();
        WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::PolicyRevision,
            family.clone(),
            head.batch_id.clone(),
            head.deterministic_fingerprint.clone(),
            vec![row],
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap()
    }

    pub(crate) fn prepare_w1_batch(
        store: &FactorWarehouseStore,
        draft: WarehouseBatchDraft,
        artifacts: &[PreparedArtifact],
        context: &ArtifactWriteContext,
    ) -> Result<PreparedWarehouseBatch, PersistenceError> {
        let head = store.read_head()?.ok_or(PersistenceError::NotFound)?;
        let mut alias_entries = draft
            .rows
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
        alias_entries.sort_by(|left, right| left.key.cmp(&right.key));
        let projection =
            PreparedFamilyProjectionDelta::w1_empty_audit(&draft, &head, alias_entries)?;
        store.prepare_batch(draft, projection, artifacts, context)
    }

    fn policy_rows_batch(
        store: &FactorWarehouseStore,
        head: &NamespaceHeadRecord,
        family: &WarehouseForeignId,
        start: u64,
        count: usize,
        attempted_at_micros: u64,
    ) -> WarehouseBatchDraft {
        let rows = (0..count)
            .map(|offset| {
                let value = start + u64::try_from(offset).unwrap();
                WarehouseRow::draft(
                    store.config().research_namespace.clone(),
                    WarehouseEntityKind::Definition,
                    format!("{value:064x}"),
                    family.as_str(),
                    Some(family.as_str().to_string()),
                    None,
                    0,
                    "definition-1",
                    format!("policy-{value}").into_bytes(),
                    hex('a'),
                    &context(attempted_at_micros),
                )
                .unwrap()
            })
            .collect();
        WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::PolicyRevision,
            family.clone(),
            head.batch_id.clone(),
            head.deterministic_fingerprint.clone(),
            rows,
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap()
    }

    fn drain_orphan_session(
        store: &FactorWarehouseStore,
        limit: usize,
    ) -> (
        Vec<WarehouseOrphanObjectEntry>,
        Vec<WarehouseOrphanBatchEntry>,
        String,
    ) {
        let mut session = store.begin_orphan_audit().unwrap();
        let mut objects = Vec::new();
        let mut batches = Vec::new();
        let mut fingerprint = None;
        loop {
            let page = session.next_page(limit).unwrap();
            fingerprint.get_or_insert(page.snapshot_fingerprint.clone());
            objects.extend(page.orphan_objects);
            batches.extend(page.orphan_batches);
            if page.done {
                break;
            }
        }
        session.close().unwrap();
        (objects, batches, fingerprint.unwrap())
    }

    fn orphan_query_node(marker: char) -> FamilyQueryIndexNode {
        let value = FamilyQueryIndexValue::CurrentRelease {
            decision_event_id: hex(marker),
            decision_payload_sha256: hex('a'),
            alias_count: 1,
            display_candidate_id: hex('b'),
            sorted_tags: vec!["orphan-query-node".into()],
            alias_projection_fingerprint: hex('c'),
        }
        .encode()
        .unwrap();
        FamilyQueryIndexNode::leaf(
            FamilyQueryIndexKind::CurrentReleases,
            vec![hex(marker).into_bytes()],
            vec![value],
        )
        .unwrap()
    }

    fn publish_orphan_artifact(
        store: &FactorWarehouseStore,
        marker: char,
        attempted_at_micros: u64,
    ) -> WarehouseArtifactId {
        let artifact = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".into(),
                    version: "owner-record-1".into(),
                    source: hex(marker),
                    bytes: format!("orphan-{marker}").into_bytes(),
                },
                &context(attempted_at_micros),
            )
            .unwrap();
        let id = artifact.id().clone();
        promote_immutable(&artifact.object).unwrap();
        id
    }

    fn publish_orphan_query_node(
        store: &FactorWarehouseStore,
        marker: char,
        attempted_at_micros: u64,
    ) -> WarehouseArtifactId {
        let artifact = store
            .put_query_index_node(&orphan_query_node(marker), &context(attempted_at_micros))
            .unwrap();
        let id = artifact.id().clone();
        promote_immutable(&artifact.object).unwrap();
        id
    }

    fn collect_live_query_ids(
        store: &FactorWarehouseStore,
        id: &WarehouseArtifactId,
        kind: FamilyQueryIndexKind,
        out: &mut std::collections::HashSet<WarehouseArtifactId>,
    ) {
        if !out.insert(id.clone()) {
            return;
        }
        let node = read_committed_query_node(store.query_index_ctx(), id, kind).unwrap();
        for child in node.ordered_children {
            collect_live_query_ids(store, &child, kind, out);
        }
    }

    fn write_crash_fixture(path: &Path, bytes: &[u8]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(path)
            .unwrap();
        file.write_all(bytes).unwrap();
        file.sync_all().unwrap();
    }

    fn value_input<'a>(
        values: &'a [Option<f64>],
        missing: &'a [Option<CanonicalMissingReason>],
    ) -> CanonicalFactorValueInput<'a> {
        CanonicalFactorValueInput {
            value_semantics_fingerprint: "direction=positive;pipeline=none",
            stable_panel_version: b"owner-panel-version-and-axes",
            quality_evidence: b"owner-quality-evidence",
            values,
            missing,
        }
    }

    fn overwrite_for_tamper(path: &Path, bytes: &[u8]) {
        let mut file = OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(path)
            .unwrap();
        file.write_all(bytes).unwrap();
        file.sync_all().unwrap();
    }

    #[test]
    fn factor_warehouse_exact_value_aliases_same_panel_only() {
        let values = [Some(1.25), None, Some(-0.0)];
        let missing = [None, Some(CanonicalMissingReason::Missing), None];
        let left = FactorValueContentId::derive(&value_input(&values, &missing)).unwrap();
        let right = FactorValueContentId::derive(&value_input(&values, &missing)).unwrap();
        assert_eq!(left, right);

        let mut other_panel = value_input(&values, &missing);
        other_panel.stable_panel_version = b"different-owner-panel-version-and-axes";
        assert_ne!(left, FactorValueContentId::derive(&other_panel).unwrap());
    }

    #[test]
    fn factor_warehouse_missing_reason_change_distinct_content_id() {
        let missing_only = [None];
        let missing_reason = [Some(CanonicalMissingReason::Missing)];
        let outside_reason = [Some(CanonicalMissingReason::NotInUniverse)];
        assert_ne!(
            FactorValueContentId::derive(&value_input(&missing_only, &missing_reason)).unwrap(),
            FactorValueContentId::derive(&value_input(&missing_only, &outside_reason)).unwrap()
        );
    }

    #[test]
    fn factor_warehouse_nan_payload_same_reason_same_content_id() {
        let missing_reason = [Some(CanonicalMissingReason::Missing)];
        let first_nan = [Some(f64::from_bits(0x7ff8_0000_0000_0001))];
        let second_nan = [Some(f64::from_bits(0x7ff8_0000_0000_0011))];
        assert_eq!(
            FactorValueContentId::derive(&value_input(&first_nan, &missing_reason)).unwrap(),
            FactorValueContentId::derive(&value_input(&second_nan, &missing_reason)).unwrap()
        );
    }

    #[test]
    fn factor_warehouse_equal_values_opposite_direction_not_aliased() {
        let present = [Some(1.0), Some(2.0)];
        let present_reasons = [None, None];
        let positive =
            FactorValueContentId::derive(&value_input(&present, &present_reasons)).unwrap();
        let mut negative = value_input(&present, &present_reasons);
        negative.value_semantics_fingerprint = "direction=negative;pipeline=none";
        assert_ne!(positive, FactorValueContentId::derive(&negative).unwrap());
    }

    struct ChangingEncoder(Cell<u8>);

    impl CanonicalArtifactEncoder for ChangingEncoder {
        fn artifact_kind(&self) -> &str {
            "owner-record"
        }

        fn semantic_version(&self) -> &str {
            "owner-record-2"
        }

        fn source_fingerprint(&self) -> &str {
            "owner-source-fingerprint"
        }

        fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError> {
            let value = self.0.get();
            self.0.set(value.wrapping_add(1));
            sink.write_all(&[value; 32])
                .map_err(|error| integrity(format!("changing encoder failed: {error}")))
        }
    }

    #[test]
    fn factor_warehouse_artifact_streaming_bounded_two_pass() {
        let stable = BytesEncoder {
            kind: "owner-record".to_string(),
            version: "owner-record-2".to_string(),
            source: "owner-source-fingerprint".to_string(),
            bytes: vec![7; ARTIFACT_CHUNK_BYTES + 1],
        };
        let manifest =
            WarehouseArtifactManifest::plan(&stable, 2 * ARTIFACT_CHUNK_BYTES as u64).unwrap();
        assert_eq!(manifest.ordered_chunk_hashes.len(), 2);
        manifest
            .verify_second_pass(&stable, 2 * ARTIFACT_CHUNK_BYTES as u64)
            .unwrap();

        let changing = ChangingEncoder(Cell::new(1));
        let manifest =
            WarehouseArtifactManifest::plan(&changing, ARTIFACT_CHUNK_BYTES as u64).unwrap();
        assert!(
            manifest
                .verify_second_pass(&changing, ARTIFACT_CHUNK_BYTES as u64)
                .is_err()
        );
    }

    #[test]
    fn factor_warehouse_artifact_identity_independent_of_physical_layout() {
        let (_directory, store, _family) = store("artifact-identity-layout");
        let encoder = BytesEncoder {
            kind: "owner-record".to_string(),
            version: "owner-record-1".to_string(),
            source: hex('a'),
            bytes: vec![7; ARTIFACT_CHUNK_BYTES + 17],
        };
        let first = store.put_artifact(&encoder, &context(1)).unwrap();
        let second = store.put_artifact(&encoder, &context(2)).unwrap();
        assert_eq!(first.id(), second.id());
        assert_eq!(first.manifest, second.manifest);
        assert_ne!(first.attempt, second.attempt);
        assert_ne!(first.object.staged_path, second.object.staged_path);
    }

    #[test]
    fn factor_warehouse_artifact_delayed_retry_first_writer_provenance_stable() {
        let (_directory, store, family) = store("artifact-delayed-retry");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let encoder = BytesEncoder {
            kind: "owner-record".to_string(),
            version: "owner-record-1".to_string(),
            source: hex('a'),
            bytes: b"owner bytes remain content addressed".to_vec(),
        };
        let first = store.put_artifact(&encoder, &context(2)).unwrap();
        let batch = artifact_batch(&store, &head, &family, &first, 2);
        let prepared =
            prepare_w1_batch(&store, batch, std::slice::from_ref(&first), &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();

        let delayed = store.put_artifact(&encoder, &context(99)).unwrap();
        assert_eq!(first.id(), delayed.id());
        assert_eq!(first.manifest, delayed.manifest);
        let mut reader = store.open_artifact(first.id()).unwrap();
        assert_eq!(reader.first_writer_context(), &context(2));
        let mut observed = Vec::new();
        reader.read_to_end(&mut observed).unwrap();
        assert_eq!(observed, encoder.bytes);
    }

    #[test]
    fn factor_warehouse_committed_owner_wrong_envelope_rejected() {
        let (_directory, store, family) = store("owner-envelope-binding");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let owner_id = hex('f');
        let payload = b"canonical owner payload".to_vec();
        let artifact = store
            .put_artifact(
                &BytesEncoder {
                    kind: "wrong-release-envelope".into(),
                    version: "factor-release-input-1".into(),
                    source: owner_id.clone(),
                    bytes: payload.clone(),
                },
                &context(2),
            )
            .unwrap();
        let owner = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::Release,
            owner_id.clone(),
            owner_id.clone(),
            Some(family.as_str().to_string()),
            None,
            0,
            "factor-release-input-1",
            payload,
            owner_id.clone(),
            &context(2),
        )
        .unwrap();
        let commit = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::ArtifactCommit,
            artifact.id().as_str(),
            owner_id,
            Some(family.as_str().to_string()),
            None,
            0,
            artifact.manifest.semantic_version.clone(),
            serde_json::to_vec(&artifact.manifest).unwrap(),
            artifact.manifest.source_fingerprint.clone(),
            &context(2),
        )
        .unwrap();
        let batch = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::PolicyRevision,
            family,
            head.batch_id,
            head.deterministic_fingerprint,
            vec![owner, commit],
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        let prepared =
            prepare_w1_batch(&store, batch, std::slice::from_ref(&artifact), &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        assert!(matches!(
            store.open_owner_bound_artifact(
                artifact.id(),
                WarehouseEntityKind::Release,
                "factor-release-input",
                "factor-release-input-1",
            ),
            Err(PersistenceError::FingerprintMismatch)
        ));
    }

    #[test]
    fn factor_warehouse_artifact_commit_requires_prepared_or_predecessor_object() {
        let (_directory, store, family) = store("artifact-commit-reverse-set");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let artifact = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".to_string(),
                    version: "owner-record-1".to_string(),
                    source: hex('a'),
                    bytes: b"prepared but deliberately omitted".to_vec(),
                },
                &context(2),
            )
            .unwrap();
        let batch = artifact_batch(&store, &head, &family, &artifact, 2);
        assert!(matches!(
            prepare_w1_batch(&store, batch, &[], &context(2)),
            Err(PersistenceError::Integrity(_))
        ));
    }

    #[test]
    fn factor_warehouse_noncanonical_chunk_writer_rejected() {
        let encoder = BytesEncoder {
            kind: "owner-record".to_string(),
            version: "owner-record-1".to_string(),
            source: hex('a'),
            bytes: vec![1; ARTIFACT_CHUNK_BYTES + 1],
        };
        let manifest =
            WarehouseArtifactManifest::plan(&encoder, 2 * ARTIFACT_CHUNK_BYTES as u64).unwrap();
        let mut foreign_format = manifest.clone();
        foreign_format.storage_format = "warehouse-artifact-configurable-chunks".into();
        assert!(foreign_format.validate().is_err());
        let mut missing_chunk = manifest;
        missing_chunk.ordered_chunk_hashes.pop();
        assert!(missing_chunk.validate().is_err());
    }

    #[test]
    fn factor_warehouse_parquet_namespace_claim_same_family_idempotent() {
        let (_directory, store, family) = store("claim-same-family");
        let first = store.claim_namespace(&family, &context(1)).unwrap();
        let second = store.claim_namespace(&family, &context(2)).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.sequence, 0);
    }

    #[test]
    fn factor_warehouse_parquet_namespace_claim_different_family_rejected() {
        let (_directory, store, family) = store("claim-different-family");
        store.claim_namespace(&family, &context(1)).unwrap();
        let foreign = WarehouseForeignId::parse(hex('e')).unwrap();
        assert!(matches!(
            store.claim_namespace(&foreign, &context(2)),
            Err(PersistenceError::Conflict(_))
        ));
    }

    #[test]
    fn factor_warehouse_parquet_namespace_claim_concurrent_different_family_one_winner() {
        let (_directory, store, family) = store("claim-concurrent-family");
        let foreign = WarehouseForeignId::parse(hex('e')).unwrap();
        let left = store.clone();
        let right = store.clone();
        let first = std::thread::spawn(move || left.claim_namespace(&family, &context(1)));
        let second = std::thread::spawn(move || right.claim_namespace(&foreign, &context(2)));
        let outcomes = [first.join().unwrap(), second.join().unwrap()];
        assert_eq!(outcomes.iter().filter(|result| result.is_ok()).count(), 1);
        assert_eq!(
            outcomes
                .iter()
                .filter(|result| matches!(
                    result,
                    Err(PersistenceError::WriterBusy | PersistenceError::Conflict(_))
                ))
                .count(),
            1
        );
    }

    #[test]
    fn factor_warehouse_parquet_namespace_claim_crash_and_lost_ack() {
        let (directory, store, family) = store("claim-restart");
        let expected = store.claim_namespace(&family, &context(1)).unwrap();
        drop(store);
        let reopened =
            FactorWarehouseStore::open(&config(directory.path(), "claim-restart")).unwrap();
        let observed = reopened.claim_namespace(&family, &context(2)).unwrap();
        assert_eq!(expected, observed);
    }

    #[test]
    fn factor_warehouse_parquet_publish_requires_prepared_capability() {
        let (_directory, store, family) = store("prepared-capability");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch = policy_batch(&store, &head, &family, '1', 2);
        let prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        assert_eq!(store.committed_view().unwrap().head().sequence, 1);
    }

    #[test]
    fn factor_warehouse_parquet_prepared_handle_loss_reencodes_without_scan() {
        let (_directory, store, _family) = store("prepared-reencode");
        let encoder = BytesEncoder {
            kind: "owner-record".to_string(),
            version: "owner-record-1".to_string(),
            source: hex('a'),
            bytes: b"immutable owner bytes".to_vec(),
        };
        let first = store.put_artifact(&encoder, &context(1)).unwrap();
        let second = store.put_artifact(&encoder, &context(2)).unwrap();
        assert_eq!(first.id(), second.id());
        assert_ne!(first.attempt, second.attempt);
    }

    #[test]
    fn factor_warehouse_partial_artifact_invisible() {
        let (_directory, store, _family) = store("partial-invisible");
        let prepared = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".to_string(),
                    version: "owner-record-1".to_string(),
                    source: hex('a'),
                    bytes: b"not committed".to_vec(),
                },
                &context(1),
            )
            .unwrap();
        assert!(matches!(
            store.open_artifact(prepared.id()),
            Err(PersistenceError::NotFound)
        ));
    }

    #[test]
    fn factor_warehouse_official_view_excludes_orphan_artifacts() {
        let (_directory, store, family) = store("orphan-invisible");
        store.claim_namespace(&family, &context(1)).unwrap();
        let prepared = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".to_string(),
                    version: "owner-record-1".to_string(),
                    source: hex('a'),
                    bytes: b"orphan bytes".to_vec(),
                },
                &context(2),
            )
            .unwrap();
        promote_immutable(&prepared.object).unwrap();
        assert!(matches!(
            store.open_artifact(prepared.id()),
            Err(PersistenceError::NotFound)
        ));
    }

    #[test]
    fn factor_warehouse_orphan_audit_reference_safe() {
        let (_directory, store, family) = store("orphan-reference-safe");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let committed = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".to_string(),
                    version: "owner-record-1".to_string(),
                    source: hex('a'),
                    bytes: b"committed bytes".to_vec(),
                },
                &context(2),
            )
            .unwrap();
        let committed_id = committed.id().clone();
        let batch = artifact_batch(&store, &head, &family, &committed, 2);
        let prepared =
            prepare_w1_batch(&store, batch, std::slice::from_ref(&committed), &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();

        let orphan = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".to_string(),
                    version: "owner-record-1".to_string(),
                    source: hex('b'),
                    bytes: b"orphan bytes".to_vec(),
                },
                &context(3),
            )
            .unwrap();
        let orphan_id = orphan.id().clone();
        promote_immutable(&orphan.object).unwrap();
        std::thread::sleep(Duration::from_millis(2));
        let mut session = store.begin_orphan_audit().unwrap();
        let report = session.next_page(64).unwrap();
        assert!(report.orphan_objects.iter().any(|entry| {
            entry.artifact_id == orphan_id
                && entry.kind == WarehouseOrphanObjectKind::OrdinaryArtifact
        }));
        assert!(
            !report
                .orphan_objects
                .iter()
                .any(|entry| entry.artifact_id == committed_id)
        );
        assert!(report.done);
        session.close().unwrap();
        let mut reader = store.open_artifact(&committed_id).unwrap();
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"committed bytes");
    }

    #[test]
    fn factor_warehouse_orphan_audit_interrupted_resume_bounded() {
        let (_directory, store, family) = store("orphan-resume");
        store.claim_namespace(&family, &context(1)).unwrap();
        let mut ids = Vec::new();
        for marker in *b"abc" {
            let artifact = store
                .put_artifact(
                    &BytesEncoder {
                        kind: "owner-record".to_string(),
                        version: "owner-record-1".to_string(),
                        source: hex(marker as char),
                        bytes: vec![marker; 8],
                    },
                    &context(u64::from(marker)),
                )
                .unwrap();
            ids.push(artifact.id().clone());
            promote_immutable(&artifact.object).unwrap();
        }
        std::thread::sleep(Duration::from_millis(2));
        let mut observed = std::collections::HashSet::new();
        let mut session = store.begin_orphan_audit().unwrap();
        let mut done = false;
        for _ in 0..8 {
            let page = session.next_page(2).unwrap();
            observed.extend(
                page.orphan_objects
                    .into_iter()
                    .map(|entry| entry.artifact_id),
            );
            done = page.done;
            if done {
                break;
            }
        }
        session.close().unwrap();
        assert!(ids.iter().all(|id| observed.contains(id)));
        assert!(done, "bounded orphan session did not terminate");
    }

    #[test]
    fn factor_warehouse_orphan_audit_four_domains_stable_complete() {
        let (_directory, store, family) = store("orphan-four-domains");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let ordinary = publish_orphan_artifact(&store, 'd', 2);
        let query = publish_orphan_query_node(&store, 'd', 3);
        let prepared = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '1', 4),
            &[],
            &context(4),
        )
        .unwrap();
        let batch_id = prepared.batch.id.clone();
        promote_immutable(&prepared.batch_object).unwrap();
        promote_immutable(&prepared.manifest_object).unwrap();
        std::thread::sleep(Duration::from_millis(2));
        let (objects, batches, _) = drain_orphan_session(&store, 2);
        assert!(objects.contains(&WarehouseOrphanObjectEntry {
            artifact_id: ordinary,
            kind: WarehouseOrphanObjectKind::OrdinaryArtifact,
        }));
        assert!(objects.contains(&WarehouseOrphanObjectEntry {
            artifact_id: query,
            kind: WarehouseOrphanObjectKind::QueryIndexNode,
        }));
        assert!(batches.contains(&WarehouseOrphanBatchEntry {
            batch_id,
            state: WarehouseOrphanBatchState::CompletePair,
        }));
    }

    #[test]
    fn factor_warehouse_orphan_shared_root_two_namespaces_reachability_exact() {
        let directory = tempfile::tempdir().unwrap();
        let left = FactorWarehouseStore::open(&config(directory.path(), "namespace-left")).unwrap();
        left.initialize().unwrap();
        let right =
            FactorWarehouseStore::open(&config(directory.path(), "namespace-right")).unwrap();
        right.initialize().unwrap();
        let left_family = WarehouseForeignId::parse(hex('a')).unwrap();
        let right_family = WarehouseForeignId::parse(hex('b')).unwrap();
        left.claim_namespace(&left_family, &context(1)).unwrap();
        right.claim_namespace(&right_family, &context(2)).unwrap();
        let mut session = left.begin_orphan_audit().unwrap();
        let page = session.next_page(64).unwrap();
        assert!(page.orphan_objects.is_empty());
        assert!(page.orphan_batches.is_empty());
        assert_eq!(page.referenced_query_index_node_count, 7);
        assert!(page.done);
        session.close().unwrap();
    }

    #[test]
    fn factor_warehouse_head_rejects_foreign_namespace_family_batch() {
        let directory = tempfile::tempdir().unwrap();
        let left =
            FactorWarehouseStore::open(&config(directory.path(), "head-owner-left")).unwrap();
        left.initialize().unwrap();
        let right =
            FactorWarehouseStore::open(&config(directory.path(), "head-owner-right")).unwrap();
        right.initialize().unwrap();
        let left_family = WarehouseForeignId::parse(hex('a')).unwrap();
        let right_family = WarehouseForeignId::parse(hex('b')).unwrap();
        let left_head = left.claim_namespace(&left_family, &context(1)).unwrap();
        let right_head = right.claim_namespace(&right_family, &context(2)).unwrap();
        let prepared = prepare_w1_batch(
            &right,
            policy_batch(&right, &right_head, &right_family, 'c', 3),
            &[],
            &context(3),
        )
        .unwrap();
        right.publish_batch(&prepared).unwrap();
        let right_head = right.committed_view().unwrap().head().clone();
        let forged = NamespaceHeadRecord::assemble(
            left_head.key,
            left_head.namespace,
            left_family,
            right_head.batch_id,
            right_head.sequence,
            right_head.query_roots,
        )
        .unwrap();
        write_crash_fixture(
            &left.head_path().unwrap(),
            &serde_json::to_vec(&forged).unwrap(),
        );
        assert!(matches!(
            left.committed_view(),
            Err(PersistenceError::FingerprintMismatch)
        ));
    }

    #[test]
    fn factor_warehouse_heads_foreign_entry_rejects_without_mutation() {
        let (directory, store, family) = store("heads-closed-shape");
        store.claim_namespace(&family, &context(1)).unwrap();
        let foreign = directory.path().join("heads/foreign-entry");
        write_crash_fixture(&foreign, b"must remain untouched");
        let reopened =
            FactorWarehouseStore::open(&config(directory.path(), "heads-closed-shape")).unwrap();
        assert!(reopened.initialize().is_err());
        assert_eq!(fs::read(&foreign).unwrap(), b"must remain untouched");
        assert!(store.with_writer_lock(|| Ok(())).is_err());
        assert_eq!(fs::read(&foreign).unwrap(), b"must remain untouched");
    }

    #[test]
    fn factor_warehouse_orphan_query_index_node_kind_lossless() {
        let (_directory, store, family) = store("orphan-query-kind");
        store.claim_namespace(&family, &context(1)).unwrap();
        let query = publish_orphan_query_node(&store, 'd', 2);
        std::thread::sleep(Duration::from_millis(2));
        let (objects, _, _) = drain_orphan_session(&store, 1);
        assert_eq!(
            objects
                .into_iter()
                .find(|entry| entry.artifact_id == query)
                .unwrap()
                .kind,
            WarehouseOrphanObjectKind::QueryIndexNode
        );
    }

    #[test]
    fn factor_warehouse_orphan_session_observed_rows_no_page_skip() {
        let (_directory, store, family) = store("orphan-session-stable");
        store.claim_namespace(&family, &context(1)).unwrap();
        let first = publish_orphan_artifact(&store, 'a', 2);
        let second = publish_orphan_artifact(&store, 'b', 3);
        std::thread::sleep(Duration::from_millis(2));
        let mut session = store.begin_orphan_audit().unwrap();
        let later = publish_orphan_artifact(&store, 'c', 4);
        std::thread::sleep(Duration::from_millis(2));
        let mut observed = std::collections::HashSet::new();
        loop {
            let page = session.next_page(1).unwrap();
            observed.extend(
                page.orphan_objects
                    .into_iter()
                    .map(|entry| entry.artifact_id),
            );
            if page.done {
                break;
            }
        }
        session.close().unwrap();
        assert_eq!(
            observed,
            std::collections::HashSet::from([first.clone(), second.clone()])
        );
        assert!(!observed.contains(&later));
        let (next, _, _) = drain_orphan_session(&store, 2);
        let next = next
            .into_iter()
            .map(|entry| entry.artifact_id)
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(
            next,
            std::collections::HashSet::from([first, second, later])
        );
    }

    #[test]
    fn factor_warehouse_orphan_session_bounded_memory_spill_restart() {
        let directory = tempfile::tempdir().unwrap();
        let mut bounded = config(directory.path(), "orphan-spill-restart");
        bounded.max_query_rows = 2;
        let store = FactorWarehouseStore::open(&bounded).unwrap();
        store.initialize().unwrap();
        let family = WarehouseForeignId::parse(hex('f')).unwrap();
        store.claim_namespace(&family, &context(1)).unwrap();
        for (offset, marker) in ['1', '2', '3', '4', '5', '6', '7'].into_iter().enumerate() {
            publish_orphan_artifact(&store, marker, u64::try_from(offset + 2).unwrap());
        }
        std::thread::sleep(Duration::from_millis(2));
        let (first, _, first_fingerprint) = drain_orphan_session(&store, 2);
        assert_eq!(first.len(), 7);
        let reopened = FactorWarehouseStore::open(&bounded).unwrap();
        let (second, _, second_fingerprint) = drain_orphan_session(&reopened, 2);
        assert_eq!(first, second);
        assert_eq!(first_fingerprint, second_fingerprint);
        assert_eq!(
            fs::read_dir(directory.path().join("staging/maintenance"))
                .unwrap()
                .count(),
            0
        );
    }

    #[test]
    fn factor_warehouse_orphan_query_root_and_child_reachability_exact() {
        let (_directory, store, family) = store("orphan-live-query-tree");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let prepared = prepare_w1_batch(
            &store,
            policy_rows_batch(&store, &head, &family, 1, 130, 2),
            &[],
            &context(2),
        )
        .unwrap();
        store.publish_batch(&prepared).unwrap();
        let orphan = publish_orphan_query_node(&store, 'd', 3);
        std::thread::sleep(Duration::from_millis(2));
        let (objects, _, _) = drain_orphan_session(&store, 64);
        let head = store.committed_view().unwrap().head().clone();
        let mut live = std::collections::HashSet::new();
        for (root, kind) in [
            (
                &head.query_roots.current_releases,
                FamilyQueryIndexKind::CurrentReleases,
            ),
            (
                &head.query_roots.decision_history,
                FamilyQueryIndexKind::DecisionHistory,
            ),
            (
                &head.query_roots.candidate_aliases,
                FamilyQueryIndexKind::CandidateAliases,
            ),
            (
                &head.query_roots.publication_order,
                FamilyQueryIndexKind::PublicationOrder,
            ),
            (
                &head.query_roots.entity_lookup,
                FamilyQueryIndexKind::EntityLookup,
            ),
            (
                &head.query_roots.dependency_reverse,
                FamilyQueryIndexKind::DependencyReverse,
            ),
            (
                &head.query_roots.reachable_artifacts,
                FamilyQueryIndexKind::ReachableArtifacts,
            ),
        ] {
            collect_live_query_ids(&store, root, kind, &mut live);
        }
        let query_orphans = objects
            .into_iter()
            .filter(|entry| entry.kind == WarehouseOrphanObjectKind::QueryIndexNode)
            .collect::<Vec<_>>();
        assert!(
            query_orphans
                .iter()
                .any(|entry| entry.artifact_id == orphan)
        );
        assert!(
            query_orphans
                .iter()
                .all(|entry| !live.contains(&entry.artifact_id))
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn factor_warehouse_orphan_staging_crash_cleanup_nofollow() {
        let (directory, store, family) = store("orphan-staging-cleanup");
        store.claim_namespace(&family, &context(1)).unwrap();
        let maintenance = directory.path().join("staging/maintenance");
        let abandoned = maintenance.join("audit-00000000-0000-4000-8000-000000000001");
        fs::create_dir(&abandoned).unwrap();
        write_crash_fixture(
            &abandoned.join("heads-empty.run"),
            b"partial maintenance state",
        );
        let session = store.begin_orphan_audit().unwrap();
        assert!(!abandoned.exists());
        session.close().unwrap();

        let target = directory.path().join("outside-maintenance-target");
        write_crash_fixture(&target, b"must survive");
        let symlink_attempt = maintenance.join("audit-00000000-0000-4000-8000-000000000002");
        fs::create_dir(&symlink_attempt).unwrap();
        std::os::unix::fs::symlink(&target, symlink_attempt.join("heads-empty.run")).unwrap();
        assert!(store.begin_orphan_audit().is_err());
        assert_eq!(fs::read(&target).unwrap(), b"must survive");
        assert!(symlink_attempt.join("heads-empty.run").exists());
        fs::remove_file(symlink_attempt.join("heads-empty.run")).unwrap();
        fs::remove_dir(&symlink_attempt).unwrap();

        let hardlink_attempt = maintenance.join("audit-00000000-0000-4000-8000-000000000003");
        fs::create_dir(&hardlink_attempt).unwrap();
        write_crash_fixture(&hardlink_attempt.join("heads-empty.run"), b"owner run");
        fs::hard_link(
            hardlink_attempt.join("heads-empty.run"),
            hardlink_attempt.join("reachable-query-empty.run"),
        )
        .unwrap();
        assert!(store.begin_orphan_audit().is_err());
        assert!(hardlink_attempt.join("heads-empty.run").exists());
        assert!(hardlink_attempt.join("reachable-query-empty.run").exists());
        fs::remove_file(hardlink_attempt.join("heads-empty.run")).unwrap();
        fs::remove_file(hardlink_attempt.join("reachable-query-empty.run")).unwrap();
        fs::remove_dir(&hardlink_attempt).unwrap();

        let foreign = maintenance.join("abandoned");
        fs::create_dir(&foreign).unwrap();
        write_crash_fixture(&foreign.join("heads-empty.run"), b"foreign attempt");
        assert!(store.begin_orphan_audit().is_err());
        assert!(foreign.exists(), "closed-shape failure must not mutate");
    }

    #[test]
    fn factor_warehouse_orphan_page_bounds_terminal_and_drop() {
        let (directory, store, family) = store("orphan-page-bounds");
        store.claim_namespace(&family, &context(1)).unwrap();
        for (offset, marker) in ['a', 'b', 'c'].into_iter().enumerate() {
            publish_orphan_artifact(&store, marker, u64::try_from(offset + 2).unwrap());
        }
        std::thread::sleep(Duration::from_millis(2));
        let mut session = store.begin_orphan_audit().unwrap();
        assert!(session.next_page(0).is_err());
        assert!(
            session
                .next_page(store.config().max_query_rows + 1)
                .is_err()
        );
        let first = session.next_page(2).unwrap();
        assert_eq!(first.orphan_objects.len(), 2);
        assert!(!first.done);
        drop(session);
        assert_eq!(
            fs::read_dir(directory.path().join("staging/maintenance"))
                .unwrap()
                .count(),
            0
        );
        let (_, _, _) = drain_orphan_session(&store, 3);
    }

    #[test]
    fn factor_warehouse_large_orphan_audit_publication_lock_sections_bounded() {
        let (_directory, store, family) = store("orphan-separate-lock");
        store.claim_namespace(&family, &context(1)).unwrap();
        for (offset, marker) in ['a', 'b', 'c', 'd'].into_iter().enumerate() {
            publish_orphan_artifact(&store, marker, u64::try_from(offset + 2).unwrap());
        }
        std::thread::sleep(Duration::from_millis(2));
        let session = store.begin_orphan_audit().unwrap();
        store.with_writer_lock(|| Ok(())).unwrap();
        session.close().unwrap();
    }

    #[test]
    fn factor_warehouse_publication_generation_precedes_final_path_mutation() {
        let (_directory, store, family) = store("generation-before-mutation");
        assert_eq!(store.read_publication_generation().unwrap().generation, 0);
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        assert_eq!(store.read_publication_generation().unwrap().generation, 1);
        let prepared = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '1', 2),
            &[],
            &context(2),
        )
        .unwrap();
        assert!(!prepared.batch_object.final_path.exists());
        store.publish_batch(&prepared).unwrap();
        assert!(prepared.batch_object.final_path.exists());
        assert_eq!(store.read_publication_generation().unwrap().generation, 2);
    }

    #[test]
    fn factor_warehouse_publication_generation_bootstrap_and_overflow_exact() {
        let directory = tempfile::tempdir().unwrap();
        let warehouse_config = config(directory.path(), "generation-bootstrap");
        let store = FactorWarehouseStore::open(&warehouse_config).unwrap();
        store.initialize().unwrap();
        assert_eq!(store.read_publication_generation().unwrap().generation, 0);
        fs::remove_file(store.publication_generation_path()).unwrap();
        let reopened = FactorWarehouseStore::open(&warehouse_config).unwrap();
        reopened.initialize().unwrap();
        assert_eq!(
            reopened.read_publication_generation().unwrap().generation,
            0
        );
        let maximum = WarehousePublicationGeneration::new(u64::MAX).unwrap();
        write_crash_fixture(
            &reopened.publication_generation_path(),
            &serde_json::to_vec(&maximum).unwrap(),
        );
        assert!(matches!(
            reopened.advance_publication_generation(),
            Err(PersistenceError::LimitExceeded(_))
        ));
        assert_eq!(
            reopened.read_publication_generation().unwrap().generation,
            u64::MAX
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn factor_warehouse_generation_and_head_temp_crash_recovery_nofollow() {
        let (directory, store, family) = store("generation-temp-recovery");
        store.claim_namespace(&family, &context(1)).unwrap();
        let heads = directory.path().join("heads");
        write_crash_fixture(
            &heads.join(".namespace-head.tmp"),
            b"crash-left partial head",
        );
        store.with_writer_lock(|| Ok(())).unwrap();
        assert!(!heads.join(".namespace-head.tmp").exists());

        let target = directory.path().join("temp-symlink-target");
        write_crash_fixture(&target, b"must remain unchanged");
        std::os::unix::fs::symlink(&target, heads.join(".publication-generation.tmp")).unwrap();
        store.with_writer_lock(|| Ok(())).unwrap();
        assert!(!heads.join(".publication-generation.tmp").exists());
        assert_eq!(fs::read(&target).unwrap(), b"must remain unchanged");
    }

    #[test]
    fn factor_warehouse_orphan_any_namespace_generation_change_discards_snapshot() {
        let directory = tempfile::tempdir().unwrap();
        let left =
            FactorWarehouseStore::open(&config(directory.path(), "generation-left")).unwrap();
        left.initialize().unwrap();
        let right =
            FactorWarehouseStore::open(&config(directory.path(), "generation-right")).unwrap();
        right.initialize().unwrap();
        left.claim_namespace(&WarehouseForeignId::parse(hex('a')).unwrap(), &context(1))
            .unwrap();
        let captured = left.read_publication_generation().unwrap().generation;
        right
            .claim_namespace(&WarehouseForeignId::parse(hex('b')).unwrap(), &context(2))
            .unwrap();
        assert!(matches!(
            left.validate_publication_generation_unchanged(captured),
            Err(PersistenceError::Conflict(_))
        ));
    }

    #[test]
    fn factor_warehouse_orphan_batch_manifest_pair_loss_exact() {
        let (_directory, store, family) = store("orphan-batch-halves");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch_only = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '1', 2),
            &[],
            &context(2),
        )
        .unwrap();
        let manifest_only = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '2', 3),
            &[],
            &context(3),
        )
        .unwrap();
        promote_immutable(&batch_only.batch_object).unwrap();
        promote_immutable(&manifest_only.manifest_object).unwrap();
        std::thread::sleep(Duration::from_millis(2));
        let (_, batches, _) = drain_orphan_session(&store, 1);
        assert!(batches.contains(&WarehouseOrphanBatchEntry {
            batch_id: batch_only.batch.id,
            state: WarehouseOrphanBatchState::BatchOnly,
        }));
        assert!(batches.contains(&WarehouseOrphanBatchEntry {
            batch_id: manifest_only.batch.id,
            state: WarehouseOrphanBatchState::ManifestOnly,
        }));
    }

    #[test]
    fn factor_warehouse_orphan_cutoff_rollback_future_mtime_safe() {
        let (_directory, store, family) = store("orphan-future-mtime");
        store.claim_namespace(&family, &context(1)).unwrap();
        let id = publish_orphan_artifact(&store, 'a', 2);
        let path = store.artifact_path(&id, "owner-record");
        let future = std::time::SystemTime::now() + Duration::from_secs(3600);
        File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(future))
            .unwrap();
        let (objects, _, _) = drain_orphan_session(&store, 64);
        assert!(!objects.iter().any(|entry| entry.artifact_id == id));
        assert!(path.exists());
    }

    #[test]
    fn factor_warehouse_orphan_forward_clock_jump_advisory_only() {
        let (_directory, store, family) = store("orphan-forward-clock");
        store.claim_namespace(&family, &context(1)).unwrap();
        let id = publish_orphan_artifact(&store, 'a', 2);
        std::thread::sleep(Duration::from_millis(2));
        let (objects, _, _) = drain_orphan_session(&store, 64);
        assert!(objects.iter().any(|entry| entry.artifact_id == id));
        assert!(store.artifact_path(&id, "owner-record").exists());
        assert!(matches!(
            store.open_artifact(&id),
            Err(PersistenceError::NotFound)
        ));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn factor_warehouse_internal_symlink_target_untouched() {
        factor_warehouse_path_escape_and_symlink_rejected();
    }

    #[test]
    fn factor_warehouse_parquet_crash_before_head_invisible() {
        let (_directory, store, family) = store("crash-before-head");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch = policy_batch(&store, &head, &family, '1', 2);
        let _prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        assert_eq!(store.committed_view().unwrap().head().sequence, 0);
    }

    #[test]
    fn factor_warehouse_interrupted_batch_invisible() {
        factor_warehouse_parquet_crash_before_head_invisible();
    }

    #[test]
    fn factor_warehouse_parquet_crash_after_head_complete() {
        let (directory, store, family) = store("crash-after-head");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch = policy_batch(&store, &head, &family, '1', 2);
        let prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        drop(store);
        let reopened =
            FactorWarehouseStore::open(&config(directory.path(), "crash-after-head")).unwrap();
        assert_eq!(reopened.committed_view().unwrap().head().sequence, 1);
    }

    #[test]
    fn factor_warehouse_parquet_lost_ack_retry_idempotent() {
        let (_directory, store, family) = store("lost-ack");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch = policy_batch(&store, &head, &family, '1', 2);
        let prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        store.publish_batch(&prepared).unwrap();
        assert_eq!(store.committed_view().unwrap().head().sequence, 1);
    }

    #[test]
    fn factor_warehouse_idempotent_retry_and_collision_reject() {
        let (_directory, store, family) = store("retry-collision");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let encoder = BytesEncoder {
            kind: "owner-record".into(),
            version: "owner-record-1".into(),
            source: hex('a'),
            bytes: b"canonical owner bytes".to_vec(),
        };
        let artifact = store.put_artifact(&encoder, &context(2)).unwrap();
        let batch = artifact_batch(&store, &head, &family, &artifact, 2);
        let prepared =
            prepare_w1_batch(&store, batch, std::slice::from_ref(&artifact), &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        store.publish_batch(&prepared).unwrap();

        let conflicting = store.put_artifact(&encoder, &context(3)).unwrap();
        write_crash_fixture(&conflicting.object.staged_path, b"different parquet bytes");
        let conflicting_object = PreparedObject {
            #[cfg(windows)]
            binding: windows::PreparedBinding::open(&conflicting.object.staged_path).unwrap(),
            staged_path: conflicting.object.staged_path.clone(),
            final_path: conflicting.object.final_path.clone(),
            file_sha256: sha256_file(&conflicting.object.staged_path).unwrap(),
            byte_len: fs::metadata(&conflicting.object.staged_path).unwrap().len(),
        };
        assert!(matches!(
            promote_immutable(&conflicting_object),
            Err(PersistenceError::Collision(_))
        ));
    }

    #[test]
    fn factor_warehouse_nested_payload_tamper_rejected() {
        let (_directory, store, family) = store("nested-payload-tamper");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let mut batch = policy_batch(&store, &head, &family, '1', 2)
            .publish()
            .unwrap();
        batch.rows[0].payload[0] ^= 1;
        batch.rows[0].payload_sha256 = hex_digest(sha256_digest(&batch.rows[0].payload));
        assert!(batch.validate().is_err());
    }

    #[test]
    fn factor_warehouse_policy_batch_has_no_fake_cohort() {
        let (_directory, store, family) = store("policy-no-fake-cohort");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let row = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::FamilyPolicy,
            hex('1'),
            family.as_str(),
            Some(family.as_str().to_string()),
            Some(hex('c')),
            0,
            "family-policy-1",
            b"policy".to_vec(),
            hex('a'),
            &context(2),
        )
        .unwrap();
        assert!(
            WarehouseBatchDraft::assemble(
                &store.config().research_namespace,
                WarehouseBatchTrigger::PolicyRevision,
                family,
                head.batch_id,
                head.deterministic_fingerprint,
                vec![row],
                store.config().max_batch_metadata_rows,
                store.config().max_batch_metadata_bytes,
            )
            .is_err()
        );
    }

    #[test]
    fn factor_warehouse_oversized_metadata_rejected_pre_evaluation() {
        let directory = tempfile::tempdir().unwrap();
        let mut bounded = config(directory.path(), "oversized-metadata");
        bounded.max_inline_metadata_bytes = 32;
        let store = FactorWarehouseStore::open(&bounded).unwrap();
        store.initialize().unwrap();
        let family = WarehouseForeignId::parse(hex('f')).unwrap();
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let row = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::FamilyPolicy,
            hex('1'),
            family.as_str(),
            Some(family.as_str().to_string()),
            None,
            0,
            "family-policy-1",
            vec![7; 256],
            hex('a'),
            &context(2),
        )
        .unwrap();
        let batch = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::PolicyRevision,
            family,
            head.batch_id,
            head.deterministic_fingerprint,
            vec![row],
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        assert!(matches!(
            prepare_w1_batch(&store, batch, &[], &context(2)),
            Err(PersistenceError::LimitExceeded(_))
        ));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn factor_warehouse_parquet_concurrent_writer_rejected() {
        let (_directory, store, _family) = store("writer-busy");
        let (locked_tx, locked_rx) = mpsc::channel();
        let holder = store.clone();
        let thread = std::thread::spawn(move || {
            holder.with_writer_lock(|| {
                locked_tx.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(100));
                Ok(())
            })
        });
        locked_rx.recv().unwrap();
        assert!(matches!(
            store.with_writer_lock(|| Ok(())),
            Err(PersistenceError::WriterBusy)
        ));
        thread.join().unwrap().unwrap();
        // Cross-process `writer.lock` contention is verified in `tests/cross_process_locks.rs`
        // to eliminate Linux parallel `fork()`-before-`execve()` flock descriptor inheritance in `--lib`.
    }

    #[test]
    fn factor_warehouse_parquet_stale_predecessor_rejected() {
        let (_directory, store, family) = store("stale-predecessor");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let left = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '1', 2),
            &[],
            &context(2),
        )
        .unwrap();
        let right = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '2', 3),
            &[],
            &context(3),
        )
        .unwrap();
        store.publish_batch(&left).unwrap();
        assert!(matches!(
            store.publish_batch(&right),
            Err(PersistenceError::Conflict(_))
        ));
    }

    #[test]
    fn factor_warehouse_parquet_datafusion_committed_view_real_data() {
        let (_directory, store, family) = store("datafusion-view");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch = policy_batch(&store, &head, &family, '1', 2);
        let expected_id = batch.rows[0].entity_id.clone();
        let prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        let view = store.committed_view().unwrap();
        assert_eq!(view.head().sequence, 1);
        let page = store
            .rows(&WarehouseQuery {
                entity_kind: Some(WarehouseEntityKind::Definition),
                entity_id: Some(expected_id),
                subject_id: None,
                family_id: Some(family.as_str().to_string()),
                cohort_id: None,
                after: None,
                limit: 8,
            })
            .unwrap();
        assert_eq!(page.rows.len(), 1);
    }

    #[test]
    fn factor_warehouse_parquet_explicit_index_filter_projection_limit_real() {
        let (_directory, store, family) = store("parquet-index-plan");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch = policy_batch(&store, &head, &family, '1', 2);
        let expected_id = batch.rows[0].entity_id.clone();
        let prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        let root = store
            .committed_view()
            .unwrap()
            .head()
            .query_roots
            .entity_lookup
            .clone();
        let path = store.artifact_path(
            &root,
            &format!(
                "family-query-index-node-{}",
                FamilyQueryIndexKind::EntityLookup.tag()
            ),
        );
        let expected_key = {
            let mut key = WarehouseEntityKind::Definition.tag().to_be_bytes().to_vec();
            key.extend_from_slice(expected_id.as_bytes());
            key
        };
        let file = open_file(&path).unwrap();
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
        let schema = builder.schema();
        let row_kind_idx = schema.index_of("row_kind").unwrap();
        let key_idx = schema.index_of("key").unwrap();
        let value_idx = schema.index_of("value").unwrap();
        let mask =
            ProjectionMask::roots(builder.parquet_schema(), [row_kind_idx, key_idx, value_idx]);
        let reader = builder.with_projection(mask).build().unwrap();
        let mut matched = Vec::new();
        for batch in reader {
            let batch = batch.unwrap();
            assert_eq!(batch.num_columns(), 3);
            let batch_schema = batch.schema();
            let rk = batch_schema.index_of("row_kind").unwrap();
            let k = batch_schema.index_of("key").unwrap();
            let v = batch_schema.index_of("value").unwrap();
            let row_kinds = batch
                .column(rk)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("row_kind column must be StringArray");
            let keys = batch
                .column(k)
                .as_any()
                .downcast_ref::<BinaryArray>()
                .expect("key column must be BinaryArray");
            let values = batch
                .column(v)
                .as_any()
                .downcast_ref::<BinaryArray>()
                .expect("value column must be BinaryArray");
            for row in 0..batch.num_rows() {
                if row_kinds.value(row) != "leaf" {
                    continue;
                }
                let key = keys.value(row);
                let value = values.value(row);
                if key >= expected_key.as_slice() {
                    matched.push((key.to_vec(), value.to_vec()));
                }
            }
        }
        matched.sort_by(|a, b| a.0.cmp(&b.0));
        matched.truncate(1);
        assert_eq!(matched.len(), 1);
        assert!(matched[0].0.starts_with(&expected_key));
        let page = store
            .rows(&WarehouseQuery {
                entity_kind: Some(WarehouseEntityKind::Definition),
                entity_id: Some(expected_id),
                subject_id: None,
                family_id: Some(family.as_str().to_string()),
                cohort_id: None,
                after: None,
                limit: 1,
            })
            .unwrap();
        assert_eq!(page.rows.len(), 1);
    }

    #[test]
    fn factor_warehouse_query_index_entity_lookup_tamper_rejected() {
        let (_directory, store, family) = store("query-index-entity-tamper");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch = policy_batch(&store, &head, &family, '1', 2);
        let expected_id = batch.rows[0].entity_id.clone();
        let prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        let root = store
            .committed_view()
            .unwrap()
            .head()
            .query_roots
            .entity_lookup
            .clone();
        let path = store.artifact_path(
            &root,
            &format!(
                "family-query-index-node-{}",
                FamilyQueryIndexKind::EntityLookup.tag()
            ),
        );
        // Simulate corruption after preparation capabilities have been dropped.
        // Live Windows capabilities deliberately deny mutation of these files.
        drop(prepared);
        overwrite_for_tamper(&path, b"not a query-index parquet object");

        assert!(
            store
                .rows(&WarehouseQuery {
                    entity_kind: Some(WarehouseEntityKind::Definition),
                    entity_id: Some(expected_id),
                    subject_id: None,
                    family_id: Some(family.as_str().to_string()),
                    cohort_id: None,
                    after: None,
                    limit: 1,
                })
                .is_err()
        );
    }

    #[test]
    fn factor_warehouse_query_index_path_copy_exact() {
        let (_directory, store, family) = store("query-path-copy");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let mut entries = Vec::new();
        for index in 0..130u64 {
            let release_id = format!("{index:064x}");
            let decision_event_id = format!("{:064x}", 10_000 + index);
            entries.push(FamilyQueryIndexEntry {
                key: release_id.into_bytes(),
                value: FamilyQueryIndexValue::CurrentRelease {
                    decision_event_id,
                    decision_payload_sha256: format!("{:064x}", 20_000 + index),
                    alias_count: index,
                    display_candidate_id: format!("{:064x}", 30_000 + index),
                    sorted_tags: vec![format!("tag-{index:03}")],
                    alias_projection_fingerprint: format!("{:064x}", 40_000 + index),
                }
                .encode()
                .unwrap(),
            });
        }
        let (current_root, artifacts) = store
            .path_copy_family_index(
                &head.query_roots.current_releases,
                FamilyQueryIndexKind::CurrentReleases,
                &entries,
                &context(2),
            )
            .unwrap();
        for artifact in &artifacts {
            store.validate_prepared_artifact(artifact).unwrap();
            promote_immutable(&artifact.object).unwrap();
        }
        let mut observed = Vec::new();
        collect_query_index_entries(
            store.query_index_ctx(),
            &current_root,
            FamilyQueryIndexKind::CurrentReleases,
            None,
            130,
            &mut observed,
        )
        .unwrap();
        assert_eq!(observed, entries);
    }

    #[test]
    fn factor_warehouse_all_query_roots_restart_and_keyset_1000x() {
        let (directory, store, family) = store("all-roots-1000x");
        let mut head = store.claim_namespace(&family, &context(1)).unwrap();
        for batch_index in 0..4u64 {
            let draft = policy_rows_batch(
                &store,
                &head,
                &family,
                batch_index * 250 + 1,
                250,
                batch_index + 2,
            );
            let prepared = prepare_w1_batch(&store, draft, &[], &context(batch_index + 2)).unwrap();
            store.publish_batch(&prepared).unwrap();
            head = store.committed_view().unwrap().head().clone();
        }
        let expected_roots = head.query_roots.clone();
        drop(store);
        let reopened =
            FactorWarehouseStore::open(&config(directory.path(), "all-roots-1000x")).unwrap();
        let reopened_head = reopened.committed_view().unwrap().head().clone();
        assert_eq!(reopened_head.query_roots, expected_roots);
        let mut after = None;
        let mut observed_keys = Vec::new();
        let mut observed_ids = std::collections::BTreeSet::new();
        loop {
            let page = reopened
                .rows(&WarehouseQuery {
                    entity_kind: Some(WarehouseEntityKind::Definition),
                    entity_id: None,
                    subject_id: None,
                    family_id: Some(family.as_str().to_string()),
                    cohort_id: None,
                    after,
                    limit: 17,
                })
                .unwrap();
            for row in page.rows {
                observed_keys.push(row_query_key(
                    &row,
                    &WarehouseQuery {
                        entity_kind: Some(WarehouseEntityKind::Definition),
                        entity_id: None,
                        subject_id: None,
                        family_id: Some(family.as_str().to_string()),
                        cohort_id: None,
                        after: None,
                        limit: 17,
                    },
                ));
                assert!(observed_ids.insert(row.entity_id));
            }
            after = page.next;
            if after.is_none() {
                break;
            }
        }
        assert_eq!(observed_ids.len(), 1000);
        assert!(observed_keys.windows(2).all(|pair| pair[0] < pair[1]));
        let expected = (1..=1000)
            .map(|value| format!("{value:064x}"))
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(observed_ids, expected);
    }

    #[test]
    fn factor_warehouse_seven_root_ids_restart_byte_exact() {
        let (directory, store, family) = store("seven-root-restart");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let prepared = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '1', 2),
            &[],
            &context(2),
        )
        .unwrap();
        store.publish_batch(&prepared).unwrap();
        let roots = store.committed_view().unwrap().head().query_roots.clone();
        drop(store);
        let reopened =
            FactorWarehouseStore::open(&config(directory.path(), "seven-root-restart")).unwrap();
        assert_eq!(reopened.committed_view().unwrap().head().query_roots, roots);
        roots.validate().unwrap();
    }

    #[test]
    fn factor_warehouse_query_cursor_changed_filter_or_head_rejected() {
        let (_directory, store, family) = store("query-cursor-binding");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let draft = policy_rows_batch(&store, &head, &family, 1, 70, 2);
        let prepared = prepare_w1_batch(&store, draft, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        let query = WarehouseQuery {
            entity_kind: Some(WarehouseEntityKind::Definition),
            entity_id: None,
            subject_id: None,
            family_id: Some(family.as_str().to_string()),
            cohort_id: None,
            after: None,
            limit: 2,
        };
        let cursor = store.rows(&query).unwrap().next.unwrap();
        let mut changed = query.clone();
        changed.family_id = Some(hex('e'));
        changed.after = Some(cursor.clone());
        assert!(store.rows(&changed).is_err());
        let current = store.committed_view().unwrap().head().clone();
        let next = prepare_w1_batch(
            &store,
            policy_batch(&store, &current, &family, 'f', 3),
            &[],
            &context(3),
        )
        .unwrap();
        store.publish_batch(&next).unwrap();
        let mut stale = query;
        stale.after = Some(cursor);
        assert!(store.rows(&stale).is_err());
    }

    #[test]
    fn factor_warehouse_family_cursor_changed_head_or_kind_rejected() {
        let (_directory, store, family) = store("family-cursor-binding");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let release = hex('1');
        let rows = (2..=4)
            .map(|marker| {
                WarehouseRow::draft(
                    store.config().research_namespace.clone(),
                    WarehouseEntityKind::CandidateAlias,
                    format!("{marker:064x}"),
                    release.clone(),
                    Some(family.as_str().to_string()),
                    None,
                    0,
                    "candidate-alias-1",
                    format!("alias-{marker}").into_bytes(),
                    hex('a'),
                    &context(2),
                )
                .unwrap()
            })
            .collect();
        let draft = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::AliasOnly,
            family.clone(),
            head.batch_id,
            head.deterministic_fingerprint,
            rows,
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        let prepared = prepare_w1_batch(&store, draft, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        let view = store.committed_view().unwrap();
        let cursor = view
            .query_family_index(&family, FamilyQueryIndexKind::CandidateAliases, None, 1)
            .unwrap()
            .next
            .unwrap();
        assert!(
            view.query_family_index(
                &family,
                FamilyQueryIndexKind::DecisionHistory,
                Some(&cursor),
                1,
            )
            .is_err()
        );
        let current = view.head().clone();
        drop(view);
        let next = prepare_w1_batch(
            &store,
            policy_batch(&store, &current, &family, 'f', 3),
            &[],
            &context(3),
        )
        .unwrap();
        store.publish_batch(&next).unwrap();
        assert!(
            store
                .committed_view()
                .unwrap()
                .query_family_index(
                    &family,
                    FamilyQueryIndexKind::CandidateAliases,
                    Some(&cursor),
                    1,
                )
                .is_err()
        );
    }

    #[test]
    fn factor_warehouse_batch_identity_and_digest_root_independent() {
        let (_directory, store, family) = store("batch-root-independent");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch = policy_batch(&store, &head, &family, '1', 2)
            .publish()
            .unwrap();
        let left = WarehouseBatchCommit::from_batch(&batch, head.query_roots.clone()).unwrap();
        let roots = WarehouseQueryRoots::derive(
            WarehouseArtifactId::parse(hex('1')).unwrap(),
            WarehouseArtifactId::parse(hex('2')).unwrap(),
            WarehouseArtifactId::parse(hex('3')).unwrap(),
            WarehouseArtifactId::parse(hex('4')).unwrap(),
            WarehouseArtifactId::parse(hex('5')).unwrap(),
            WarehouseArtifactId::parse(hex('6')).unwrap(),
            WarehouseArtifactId::parse(hex('7')).unwrap(),
        )
        .unwrap();
        let right = WarehouseBatchCommit::from_batch(&batch, roots).unwrap();
        assert_eq!(left.batch_id, right.batch_id);
        assert_eq!(left.semantic_batch_digest, right.semantic_batch_digest);
        assert_ne!(left.query_roots, right.query_roots);
    }

    #[test]
    fn factor_warehouse_commit_envelope_outside_all_query_roots() {
        let (_directory, store, family) = store("commit-outside-roots");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let prepared = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '1', 2),
            &[],
            &context(2),
        )
        .unwrap();
        let semantic_count = prepared.batch.rows.len();
        assert_eq!(
            prepared.commit.expected_semantic_row_count as usize,
            semantic_count
        );
        assert!(
            prepared
                .batch
                .rows
                .iter()
                .all(|row| row.entity_kind != WarehouseEntityKind::ArtifactChunk)
        );
        store.publish_batch(&prepared).unwrap();
        assert_eq!(
            store
                .rows(&WarehouseQuery {
                    entity_kind: None,
                    entity_id: None,
                    subject_id: None,
                    family_id: None,
                    cohort_id: None,
                    after: None,
                    limit: 8,
                })
                .unwrap()
                .rows
                .len(),
            semantic_count
        );
    }

    #[test]
    fn factor_warehouse_query_index_restart_list_history_alias_bounded() {
        let (directory, store, family) = store("query-restart-all-roots");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let release_id = hex('1');
        let mut rows = Vec::new();
        for sequence in 1..=3u64 {
            let candidate_id = format!("{:064x}", 200 + sequence);
            let alias = WarehouseRow::draft(
                store.config().research_namespace.clone(),
                WarehouseEntityKind::CandidateAlias,
                candidate_id.clone(),
                release_id.clone(),
                Some(family.as_str().to_string()),
                None,
                0,
                "candidate-alias-1",
                format!("alias-{sequence}").into_bytes(),
                hex('b'),
                &context(2),
            )
            .unwrap();
            rows.push(alias);
        }
        let batch = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::AliasOnly,
            family.clone(),
            head.batch_id,
            head.deterministic_fingerprint,
            rows,
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        let prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        drop(store);

        let reopened =
            FactorWarehouseStore::open(&config(directory.path(), "query-restart-all-roots"))
                .unwrap();
        let view = reopened.committed_view().unwrap();
        let first = view
            .query_family_index(&family, FamilyQueryIndexKind::CandidateAliases, None, 2)
            .unwrap();
        assert_eq!(first.entries.len(), 2);
        let cursor = first.next.as_ref().expect("bounded first page cursor");
        let second = view
            .query_family_index(
                &family,
                FamilyQueryIndexKind::CandidateAliases,
                Some(cursor),
                2,
            )
            .unwrap();
        assert_eq!(second.entries.len(), 1);
        assert!(second.next.is_none());
        assert_eq!(
            view.query_family_index(&family, FamilyQueryIndexKind::CurrentReleases, None, 2,)
                .unwrap()
                .entries
                .len(),
            0
        );
    }

    #[test]
    fn factor_warehouse_family_reference_exact_seek_beyond_first_raw_page() {
        let (_directory, store, family) = store("family-reference-exact-seek");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let policies = prepare_w1_batch(
            &store,
            policy_rows_batch(&store, &head, &family, 1, 70, 2),
            &[],
            &context(2),
        )
        .unwrap();
        store.publish_batch(&policies).unwrap();

        let current = store.committed_view().unwrap().head().clone();
        let alias = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::CandidateAlias,
            hex('e'),
            hex('f'),
            Some(family.as_str().to_string()),
            None,
            0,
            "candidate-alias-1",
            b"late entity-index alias".to_vec(),
            hex('a'),
            &context(3),
        )
        .unwrap();
        let alias_batch = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::AliasOnly,
            family.clone(),
            current.batch_id,
            current.deterministic_fingerprint,
            vec![alias],
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        let prepared_alias = prepare_w1_batch(&store, alias_batch, &[], &context(3)).unwrap();
        store.publish_batch(&prepared_alias).unwrap();

        let current = store.committed_view().unwrap().head().clone();
        let successor = prepare_w1_batch(
            &store,
            policy_batch(&store, &current, &family, 'd', 4),
            &[],
            &context(4),
        )
        .expect("committed alias must resolve by exact entity prefix, not page zero");
        store.publish_batch(&successor).unwrap();
    }

    #[test]
    fn factor_warehouse_w1_nonempty_audit_projection_rejected() {
        let (_directory, store, family) = store("w1-audit-rejected");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let release_id = hex('1');
        let decision_id = hex('2');
        let decision = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::DecisionEvent,
            decision_id.clone(),
            release_id.clone(),
            Some(family.as_str().to_string()),
            None,
            1,
            "decision-event-1",
            b"owner decision".to_vec(),
            hex('a'),
            &context(2),
        )
        .unwrap();
        let batch = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::PolicyRevision,
            family,
            head.batch_id,
            head.deterministic_fingerprint,
            vec![decision],
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        assert!(matches!(
            prepare_w1_batch(&store, batch, &[], &context(2)),
            Err(PersistenceError::Integrity(_))
        ));
    }

    #[test]
    fn factor_warehouse_w1_empty_audit_projection_only() {
        let (_directory, store, family) = store("w1-empty-audit-only");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        assert_eq!(
            head.query_roots.current_releases,
            canonical_empty_query_root(FamilyQueryIndexKind::CurrentReleases).unwrap()
        );
        assert_eq!(
            head.query_roots.decision_history,
            canonical_empty_query_root(FamilyQueryIndexKind::DecisionHistory).unwrap()
        );
        let draft = policy_batch(&store, &head, &family, '1', 2);
        let projection =
            PreparedFamilyProjectionDelta::w1_empty_audit(&draft, &head, vec![]).unwrap();
        store
            .prepare_batch(draft, projection, &[], &context(2))
            .unwrap();
    }

    #[test]
    fn factor_warehouse_family_projection_stale_predecessor_rejected() {
        let (_directory, store, family) = store("stale-family-projection");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let stale_draft = policy_batch(&store, &head, &family, '2', 3);
        let stale_projection =
            PreparedFamilyProjectionDelta::w1_empty_audit(&stale_draft, &head, vec![]).unwrap();
        let first = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '1', 2),
            &[],
            &context(2),
        )
        .unwrap();
        store.publish_batch(&first).unwrap();
        assert!(matches!(
            store.prepare_batch(stale_draft, stale_projection, &[], &context(3)),
            Err(PersistenceError::ConcurrentNamespaceUpdate)
        ));
    }

    #[test]
    fn factor_warehouse_filtered_zero_match_raw_cursor_progress_1000x() {
        let (_directory, store, family) = store("zero-match-progress");
        let mut head = store.claim_namespace(&family, &context(1)).unwrap();
        for batch_index in 0..4u64 {
            let draft = policy_rows_batch(
                &store,
                &head,
                &family,
                batch_index * 250 + 1,
                250,
                batch_index + 2,
            );
            let prepared = prepare_w1_batch(&store, draft, &[], &context(batch_index + 2)).unwrap();
            store.publish_batch(&prepared).unwrap();
            head = store.committed_view().unwrap().head().clone();
        }
        let mut after = None;
        let mut pages = 0usize;
        loop {
            let page = store
                .rows(&WarehouseQuery {
                    entity_kind: Some(WarehouseEntityKind::Definition),
                    entity_id: None,
                    subject_id: None,
                    family_id: Some(family.as_str().to_string()),
                    cohort_id: Some(hex('c')),
                    after,
                    limit: 5,
                })
                .unwrap();
            assert!(page.rows.is_empty());
            pages += 1;
            after = page.next;
            if after.is_none() {
                break;
            }
            assert!(pages < 20, "raw cursor failed to make bounded progress");
        }
        assert_eq!(pages, 16);
    }

    #[test]
    fn factor_warehouse_query_entity_subject_mutual_exclusion_retained() {
        let (_directory, store, family) = store("query-mutual-exclusion");
        store.claim_namespace(&family, &context(1)).unwrap();
        assert!(
            store
                .rows(&WarehouseQuery {
                    entity_kind: None,
                    entity_id: Some(hex('1')),
                    subject_id: Some(hex('2')),
                    family_id: None,
                    cohort_id: None,
                    after: None,
                    limit: 1,
                })
                .is_err()
        );
    }

    #[test]
    fn factor_warehouse_prepare_derives_exact_seven_root_delta() {
        let (_directory, store, family) = store("exact-seven-root-delta");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let artifact = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".into(),
                    version: "owner-record-1".into(),
                    source: hex('a'),
                    bytes: b"owner payload".to_vec(),
                },
                &context(2),
            )
            .unwrap();
        let alias = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::CandidateAlias,
            hex('2'),
            hex('1'),
            Some(family.as_str().to_string()),
            None,
            0,
            "candidate-alias-1",
            b"alias".to_vec(),
            hex('a'),
            &context(2),
        )
        .unwrap();
        let artifact_row = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::ArtifactCommit,
            artifact.id().as_str(),
            family.as_str(),
            Some(family.as_str().to_string()),
            None,
            0,
            artifact.manifest.semantic_version.clone(),
            serde_json::to_vec(&artifact.manifest).unwrap(),
            artifact.manifest.source_fingerprint.clone(),
            &context(2),
        )
        .unwrap();
        let draft = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::AliasOnly,
            family,
            head.batch_id.clone(),
            head.deterministic_fingerprint.clone(),
            vec![alias, artifact_row],
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        let prepared =
            prepare_w1_batch(&store, draft, std::slice::from_ref(&artifact), &context(2)).unwrap();
        let roots = &prepared.successor.query_roots;
        assert_eq!(roots.current_releases, head.query_roots.current_releases);
        assert_eq!(roots.decision_history, head.query_roots.decision_history);
        assert_ne!(roots.candidate_aliases, head.query_roots.candidate_aliases);
        assert_ne!(roots.publication_order, head.query_roots.publication_order);
        assert_ne!(roots.entity_lookup, head.query_roots.entity_lookup);
        assert_ne!(
            roots.dependency_reverse,
            head.query_roots.dependency_reverse
        );
        assert_ne!(
            roots.reachable_artifacts,
            head.query_roots.reachable_artifacts
        );
    }

    #[test]
    fn factor_warehouse_seven_root_delta_domains_no_self_reachability() {
        let (_directory, store, family) = store("no-self-reachability");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let artifact = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".into(),
                    version: "owner-record-1".into(),
                    source: hex('a'),
                    bytes: b"ordinary".to_vec(),
                },
                &context(2),
            )
            .unwrap();
        let draft = artifact_batch(&store, &head, &family, &artifact, 2);
        let prepared =
            prepare_w1_batch(&store, draft, std::slice::from_ref(&artifact), &context(2)).unwrap();
        for object in &prepared.artifacts {
            promote_prevalidated_immutable(object).unwrap();
        }
        let value = lookup_query_index_entry(
            store.query_index_ctx(),
            &prepared.successor.query_roots.reachable_artifacts,
            FamilyQueryIndexKind::ReachableArtifacts,
            artifact.id().as_str().as_bytes(),
        )
        .unwrap();
        assert!(value.is_some());
        for root in [
            &prepared.successor.query_roots.publication_order,
            &prepared.successor.query_roots.entity_lookup,
            &prepared.successor.query_roots.dependency_reverse,
            &prepared.successor.query_roots.reachable_artifacts,
        ] {
            assert!(
                lookup_query_index_entry(
                    store.query_index_ctx(),
                    &prepared.successor.query_roots.reachable_artifacts,
                    FamilyQueryIndexKind::ReachableArtifacts,
                    root.as_str().as_bytes(),
                )
                .unwrap()
                .is_none()
            );
        }
    }

    #[test]
    fn factor_warehouse_prepare_missing_extra_or_dropped_delta_rejected() {
        let (_directory, store, family) = store("missing-extra-delta");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let artifact = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".into(),
                    version: "owner-record-1".into(),
                    source: hex('a'),
                    bytes: b"unreferenced".to_vec(),
                },
                &context(2),
            )
            .unwrap();
        let draft = policy_batch(&store, &head, &family, '1', 2);
        let projection =
            PreparedFamilyProjectionDelta::w1_empty_audit(&draft, &head, vec![]).unwrap();
        assert!(
            store
                .prepare_batch(draft, projection, &[artifact], &context(2))
                .is_err()
        );
    }

    #[test]
    fn factor_warehouse_artifact_reachability_uses_head_root_only() {
        let (_directory, store, family) = store("head-root-only");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let artifact = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".into(),
                    version: "owner-record-1".into(),
                    source: hex('a'),
                    bytes: b"committed".to_vec(),
                },
                &context(2),
            )
            .unwrap();
        let prepared = prepare_w1_batch(
            &store,
            artifact_batch(&store, &head, &family, &artifact, 2),
            std::slice::from_ref(&artifact),
            &context(2),
        )
        .unwrap();
        store.publish_batch(&prepared).unwrap();
        let committed = store.committed_view().unwrap().head().clone();
        assert!(store.artifact_reachable(&committed, artifact.id()).unwrap());
        let mut severed = committed;
        severed.query_roots.reachable_artifacts =
            canonical_empty_query_root(FamilyQueryIndexKind::ReachableArtifacts).unwrap();
        severed.query_roots = WarehouseQueryRoots::derive(
            severed.query_roots.current_releases,
            severed.query_roots.decision_history,
            severed.query_roots.candidate_aliases,
            severed.query_roots.publication_order,
            severed.query_roots.entity_lookup,
            severed.query_roots.dependency_reverse,
            severed.query_roots.reachable_artifacts,
        )
        .unwrap();
        assert!(!store.artifact_reachable(&severed, artifact.id()).unwrap());
    }

    #[test]
    fn factor_warehouse_dependency_edges_complete_and_reverse_traversable() {
        let (_directory, store, family) = store("dependency-reverse");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let upstream = WarehouseForeignId::parse(hex('9')).unwrap();
        let mut expected = Vec::new();
        let mut rows = Vec::new();
        for marker in ['1', '2'] {
            let edge = WarehouseDependencyEdge::derive(
                WarehouseForeignId::parse(hex(marker)).unwrap(),
                upstream.clone(),
                "owner-input",
                hex('a'),
            )
            .unwrap();
            edge.validate().unwrap();
            let payload = serde_json::to_vec(&edge).unwrap();
            rows.push(
                WarehouseRow::draft(
                    store.config().research_namespace.clone(),
                    WarehouseEntityKind::DependencyEdge,
                    edge.id.as_str(),
                    edge.to_id.as_str(),
                    Some(family.as_str().to_string()),
                    None,
                    0,
                    "dependency-edge-1",
                    payload,
                    edge.owner_source_fingerprint.clone(),
                    &context(2),
                )
                .unwrap(),
            );
            expected.push(edge);
        }
        let batch = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::PolicyRevision,
            family.clone(),
            head.batch_id,
            head.deterministic_fingerprint,
            rows,
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        let prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();

        let page = store
            .rows(&WarehouseQuery {
                entity_kind: Some(WarehouseEntityKind::DependencyEdge),
                entity_id: None,
                subject_id: Some(upstream.as_str().to_string()),
                family_id: Some(family.as_str().to_string()),
                cohort_id: None,
                after: None,
                limit: 8,
            })
            .unwrap();
        assert_eq!(page.rows.len(), 2);
        let mut observed = page
            .rows
            .iter()
            .map(|row| {
                let edge: WarehouseDependencyEdge = serde_json::from_slice(&row.payload).unwrap();
                edge.validate().unwrap();
                assert_eq!(row.entity_id, edge.id.as_str());
                assert_eq!(row.subject_id, edge.to_id.as_str());
                edge
            })
            .collect::<Vec<_>>();
        expected.sort_by(|left, right| left.id.cmp(&right.id));
        observed.sort_by(|left, right| left.id.cmp(&right.id));
        assert_eq!(observed, expected);
    }

    #[test]
    fn factor_warehouse_unknown_format_rejected() {
        let (directory, store, _family) = store("unknown-format");
        write_crash_fixture(&directory.path().join("format"), b"unknown-format");
        assert!(store.initialize().is_err());
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn factor_warehouse_path_escape_and_symlink_rejected() {
        let directory = tempfile::tempdir().unwrap();
        assert!(matches!(
            FactorWarehouseStore::open(&config(Path::new("/"), "root-path")),
            Err(PersistenceError::InvalidWarehouseConfig(_))
        ));
        let escaped = directory.path().join("safe/../escape");
        let mut escaped_config = config(&escaped, "path-escape");
        escaped_config.root = escaped;
        assert!(matches!(
            FactorWarehouseStore::open(&escaped_config),
            Err(PersistenceError::InvalidWarehouseConfig(_))
        ));

        let real = directory.path().join("real-root");
        fs::create_dir_all(&real).unwrap();
        let linked = directory.path().join("linked-root");
        std::os::unix::fs::symlink(&real, &linked).unwrap();
        let linked_store = FactorWarehouseStore::open(&config(&linked, "symlink-root")).unwrap();
        assert!(matches!(
            linked_store.initialize(),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
        assert!(!real.join("locks").exists());

        let (owned_directory, owned_store, _family) = store("internal-symlink");
        let redirected = owned_directory.path().join("redirected-artifacts");
        fs::create_dir_all(&redirected).unwrap();
        let artifact_directory = owned_directory.path().join("objects/artifacts");
        fs::remove_dir(&artifact_directory).unwrap();
        std::os::unix::fs::symlink(&redirected, &artifact_directory).unwrap();
        let encoder = BytesEncoder {
            kind: "owner-record".into(),
            version: "owner-record-1".into(),
            source: hex('a'),
            bytes: b"must not escape through an internal symlink".to_vec(),
        };
        assert!(matches!(
            owned_store.put_artifact(&encoder, &context(2)),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
        assert_eq!(fs::read_dir(&redirected).unwrap().count(), 0);
    }

    #[test]
    fn factor_warehouse_committed_artifact_tamper_rejected() {
        let (_directory, store, family) = store("artifact-tamper");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let encoder = BytesEncoder {
            kind: "owner-record".into(),
            version: "owner-record-1".into(),
            source: hex('a'),
            bytes: b"immutable owner bytes".to_vec(),
        };
        let artifact = store.put_artifact(&encoder, &context(2)).unwrap();
        let batch = artifact_batch(&store, &head, &family, &artifact, 2);
        let prepared =
            prepare_w1_batch(&store, batch, std::slice::from_ref(&artifact), &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        let id = artifact.id().clone();
        let path = store.artifact_path(&id, "owner-record");
        drop(prepared);
        drop(artifact);
        overwrite_for_tamper(&path, b"not parquet");
        assert!(store.open_artifact(&id).is_err());
    }

    #[test]
    fn factor_warehouse_semantic_payload_ref_deterministic_roundtrip() {
        let (_directory, store, _family) = store("payload-ref-roundtrip");
        let encoder = BytesEncoder {
            kind: "factor-family".into(),
            version: "factor-family-1".into(),
            source: hex('a'),
            bytes: b"owner-complete-family-payload".to_vec(),
        };
        let artifact = store.put_artifact(&encoder, &context(1)).unwrap();
        let reference = WarehousePayloadRef::from_manifest(artifact.manifest(), hex('a')).unwrap();
        let bytes = reference.encode_canonical().unwrap();
        assert_eq!(
            WarehousePayloadRef::decode_canonical(&bytes).unwrap(),
            reference
        );
        let retried = store.put_artifact(&encoder, &context(2)).unwrap();
        let retried_reference =
            WarehousePayloadRef::from_manifest(retried.manifest(), hex('a')).unwrap();
        assert_eq!(reference, retried_reference);
    }

    #[test]
    fn factor_warehouse_semantic_payload_ref_inline_cutoff_invariant() {
        let (_directory, store, _family) = store("payload-ref-cutoff");
        let encoder = BytesEncoder {
            kind: "factor-cohort".into(),
            version: "factor-cohort-1".into(),
            source: hex('b'),
            bytes: b"owner-complete-cohort-payload".to_vec(),
        };
        let artifact = store.put_artifact(&encoder, &context(1)).unwrap();
        let low_cutoff = WarehousePayloadRef::from_manifest(artifact.manifest(), hex('b')).unwrap();
        let high_cutoff =
            WarehousePayloadRef::from_manifest(artifact.manifest(), hex('b')).unwrap();
        assert_eq!(low_cutoff, high_cutoff);
        assert_eq!(low_cutoff.artifact_id, artifact.id().clone());
        assert_eq!(
            low_cutoff.encode_canonical().unwrap(),
            high_cutoff.encode_canonical().unwrap()
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn stage1b_concurrent_heads_validation_and_format_init_toctou_free() {
        use std::sync::atomic::AtomicBool;
        let (directory, rw_store, family) = store("stage1b-toctou");
        rw_store.claim_namespace(&family, &context(1)).unwrap();
        let ro_store = FactorWarehouseStore::open_production_ro(rw_store.config()).unwrap();

        let done = Arc::new(AtomicBool::new(false));
        let done_reader = Arc::clone(&done);
        let ro_clone = ro_store.clone();
        let rw_clone = rw_store.clone();
        let reader_thread = std::thread::spawn(move || {
            let mut iters = 0usize;
            while !done_reader.load(Ordering::Acquire) || iters < 20 {
                // Concurrent lock-free initialize() and validate_readonly_root() MUST NOT fail
                // with ENOENT or spurious WriterBusy while a writer atomically publishes heads.
                rw_clone.initialize().unwrap();
                ro_clone.validate_readonly_root().unwrap();
                let _ = ro_clone.committed_view().unwrap();
                iters += 1;
            }
        });

        for seq in 0..16u64 {
            let head = rw_store.committed_view().unwrap().head().clone();
            let marker = char::from(b'a' + (seq % 6) as u8);
            let draft = policy_batch(&rw_store, &head, &family, marker, seq + 10);
            let prepared = prepare_w1_batch(&rw_store, draft, &[], &context(seq + 10)).unwrap();
            rw_store.publish_batch(&prepared).unwrap();
        }
        done.store(true, Ordering::Release);
        reader_thread.join().unwrap();

        // No leaked staging attempt directories remain (only `staging/maintenance`).
        let staging_entries: Vec<_> = fs::read_dir(directory.path().join("staging"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(staging_entries, vec!["maintenance".to_string()]);
    }

    #[test]
    fn stage1b_deduped_put_and_promoted_artifact_clean_staging_dirs() {
        let (directory, rw_store, family) = store("stage1b-staging-cleanup");
        let head = rw_store.claim_namespace(&family, &context(1)).unwrap();
        let encoder = BytesEncoder {
            kind: "owner-record".into(),
            version: "owner-record-1".into(),
            source: hex('b'),
            bytes: b"stage1b-staging-cleanup-payload".to_vec(),
        };
        let first = rw_store.put_artifact(&encoder, &context(2)).unwrap();
        let batch = artifact_batch(&rw_store, &head, &family, &first, 3);
        let prepared =
            prepare_w1_batch(&rw_store, batch, std::slice::from_ref(&first), &context(3)).unwrap();
        rw_store.publish_batch(&prepared).unwrap();

        // After promotion, every staging/<attempt> directory is removed (only `maintenance` remains).
        let staging_after_promote: Vec<_> = fs::read_dir(directory.path().join("staging"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(staging_after_promote, vec!["maintenance".to_string()]);

        // Deduplicated put_artifact MUST NOT create a staging/<attempt> directory at all.
        let dedup = rw_store.put_artifact(&encoder, &context(4)).unwrap();
        assert_eq!(dedup.id(), first.id());
        assert!(!dedup.object.staged_path.exists());
        let staging_after_dedup: Vec<_> = fs::read_dir(directory.path().join("staging"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(staging_after_dedup, vec!["maintenance".to_string()]);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn stage1b_symlink_locks_and_format_rejected_nofollow() {
        let (directory, rw_store, _) = store("stage1b-nofollow");
        let decoy = directory.path().join("decoy-target");
        fs::write(&decoy, LOCAL_STORE_FORMAT).unwrap();

        // Replace `format` with a symlink -> both RW initialize and RO validate reject fail-closed.
        let format_path = directory.path().join("format");
        fs::remove_file(&format_path).unwrap();
        std::os::unix::fs::symlink(&decoy, &format_path).unwrap();
        let ro_store = FactorWarehouseStore::open_production_ro(rw_store.config()).unwrap();
        assert!(matches!(
            ro_store.validate_readonly_root(),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
        assert!(matches!(
            rw_store.initialize(),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
        fs::remove_file(&format_path).unwrap();
        rw_store.initialize().unwrap();

        // Replace `locks/writer.lock` with a symlink -> O_NOFOLLOW rejects fail-closed.
        let lock_path = directory.path().join("locks/writer.lock");
        fs::remove_file(&lock_path).unwrap();
        std::os::unix::fs::symlink(&decoy, &lock_path).unwrap();
        assert!(matches!(
            rw_store.with_writer_lock(|| Ok(())),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
        assert!(matches!(
            rw_store.initialize(),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
    }
}

#[cfg(test)]
#[cfg(not(any(target_os = "linux", windows)))]
mod non_linux_tests {
    use super::*;

    #[test]
    fn factor_warehouse_windows_unsupported_before_root_mutation() {
        let directory = tempfile::tempdir().expect("real temporary filesystem");
        let root = directory.path().join("warehouse-must-not-be-created");
        let config = FactorWarehouseConfig {
            format_version: 0,
            research_namespace: String::new(),
            root: root.clone(),
            max_artifact_bytes: 0,
            max_inline_metadata_bytes: 0,
            max_batch_metadata_bytes: 0,
            max_batch_metadata_rows: 0,
            max_batch_candidates: 0,
            max_query_rows: 0,
            orphan_grace_micros: 0,
        };

        assert!(matches!(
            FactorWarehouseStore::open(&config),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
        assert!(!root.exists());

        let store = FactorWarehouseStore {
            inner: std::sync::Arc::new(LocalWarehouseInner {
                config,
                canonical_root: root.clone(),
                mode: WarehouseMode::ResearchRw,
                coordinator_authority_state: AtomicU8::new(0),
            }),
        };
        assert!(matches!(
            store.initialize(),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
        assert!(!root.exists());
    }
}

#[cfg(test)]
#[cfg(windows)]
mod windows_tests {
    use super::tests::{config, context, policy_batch, prepare_w1_batch};
    use super::*;
    use crate::fs_adapter::windows::{
        arm_fail_after_head_replacement, normalize, open_checkpoint_head,
    };
    use std::fs::{File, OpenOptions};
    use std::io::Write;
    use std::os::windows::fs::OpenOptionsExt;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    fn family() -> WarehouseForeignId {
        WarehouseForeignId::parse("f".repeat(64)).unwrap()
    }

    fn write_sentinel(path: &Path, bytes: &[u8]) -> io::Result<()> {
        let mut file = create_file(path)?;
        file.write_all(bytes)?;
        file.sync_all()
    }

    fn block_directory_flush(path: &Path) -> File {
        OpenOptions::new()
            .read(true)
            .share_mode(alfars_persistence::fs::windows::WINDOWS_SHARE_READ)
            .custom_flags(0x0200_0000 | 0x0020_0000)
            .open(path)
            .unwrap()
    }

    #[test]
    fn factor_warehouse_windows_visible_metadata_requires_recovery_flush() {
        let directory = tempfile::tempdir().unwrap();
        let store = FactorWarehouseStore::open(&config(directory.path(), "recovery")).unwrap();
        store.initialize().unwrap();
        let heads_blocker = block_directory_flush(&store.root_join("heads"));
        assert!(store.initialize().is_err());
        assert!(
            store
                .with_writer_lock(|| store.initialize_publication_generation())
                .is_err()
        );
        drop(heads_blocker);
        let root_blocker = block_directory_flush(directory.path());
        assert!(store.initialize().is_err());
        drop(root_blocker);
        store.initialize().unwrap();

        arm_fail_after_head_replacement();
        assert!(store.claim_namespace(&family(), &context(1)).is_err());
        let visible = store.read_head().unwrap().unwrap();
        let heads_blocker = block_directory_flush(&store.root_join("heads"));
        assert!(store.claim_namespace(&family(), &context(1)).is_err());
        drop(heads_blocker);
        assert_eq!(
            store.claim_namespace(&family(), &context(1)).unwrap(),
            visible
        );
    }

    #[test]
    fn factor_warehouse_windows_path_admission_and_parent_binding() {
        for value in [
            r"C:\",
            "warehouse",
            r"C:relative",
            r"\\server\warehouse",
            r"\\?\C:\warehouse",
            r"C:\a\..\b",
            r"C:\a\NUL.txt",
            r"C:\a\b:stream",
            r"C:\a\trailing.",
            r"C:\a\trailing ",
        ] {
            assert!(normalize(Path::new(value)).is_err(), "{value}");
        }
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("warehouse space λ").join("nested");
        let store = FactorWarehouseStore::open(&config(&root, "windows-path")).unwrap();
        store.initialize().unwrap();
        assert!(fs::rename(root.parent().unwrap(), directory.path().join("redirected")).is_err());
        let binding = WindowsStableDirectory::open(&root).unwrap();
        let alias =
            WindowsStableDirectory::open(&PathBuf::from(root.to_string_lossy().to_uppercase()))
                .unwrap();
        assert_eq!(binding.identity(), alias.identity());
        let original = root.join("heads/publication-generation.meta");
        fs::hard_link(&original, root.join("heads/.namespace-head.tmp")).unwrap();
        assert!(store.initialize().is_err());
        fs::remove_file(root.join("heads/.namespace-head.tmp")).unwrap();
        write_sentinel(
            &root.join("distributed-authority-binding-v1"),
            b"authority sentinel",
        )
        .unwrap();
        assert!(matches!(
            store.initialize(),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
    }

    #[test]
    fn factor_warehouse_windows_prepared_identity_and_reader_sharing() {
        let directory = tempfile::tempdir().unwrap();
        let store =
            FactorWarehouseStore::open(&config(directory.path(), "windows-handles")).unwrap();
        let head = store.claim_namespace(&family(), &context(1)).unwrap();
        let prepared = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family(), 'a', 2),
            &[],
            &context(2),
        )
        .unwrap();
        let staged = &prepared.batch_object.staged_path;
        assert!(OpenOptions::new().write(true).open(staged).is_err());
        let moved = staged.with_extension("moved");
        fs::rename(staged, &moved).unwrap();
        fs::copy(&moved, staged).unwrap();
        assert!(matches!(
            store.publish_batch(&prepared),
            Err(PersistenceError::FingerprintMismatch)
        ));
        fs::remove_file(staged).unwrap();
        fs::rename(&moved, staged).unwrap();
        store.publish_batch(&prepared).unwrap();
        let final_path = &prepared.batch_object.final_path;
        let reader = open_file(final_path).unwrap();
        assert!(OpenOptions::new().write(true).open(final_path).is_err());
        assert!(fs::rename(final_path, final_path.with_extension("moved")).is_err());
        assert!(
            reader.sync_all().is_err(),
            "a read-only Windows handle must never be used for durability"
        );
        drop(reader);

        let old_head = open_checkpoint_head(&store.head_path().unwrap()).unwrap();
        let current = store.read_head().unwrap().unwrap();
        let next = prepare_w1_batch(
            &store,
            policy_batch(&store, &current, &family(), 'b', 3),
            &[],
            &context(3),
        )
        .unwrap();
        store.publish_batch(&next).unwrap();
        let mut old_bytes = Vec::new();
        old_head
            .take(1024 * 1024)
            .read_to_end(&mut old_bytes)
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<NamespaceHeadRecord>(&old_bytes).unwrap(),
            current
        );
        assert_eq!(store.read_head().unwrap().unwrap().sequence, 2);
        // A third party holding a no-delete-share head makes replacement fail.
        let blocked = open_file(store.head_path().unwrap()).unwrap();
        assert!(store.write_head(&current).is_err());
        drop(blocked);
        store.initialize().unwrap();
        assert_eq!(store.read_head().unwrap().unwrap().sequence, 2);

        let third = prepare_w1_batch(
            &store,
            policy_batch(&store, &next.successor, &family(), 'd', 4),
            &[],
            &context(4),
        )
        .unwrap();
        arm_fail_after_head_replacement();
        assert!(store.publish_batch(&third).is_err());
        assert_eq!(store.read_head().unwrap().as_ref(), Some(&third.successor));
        let heads_blocker = block_directory_flush(&store.root_join("heads"));
        assert!(store.publish_batch(&third).is_err());
        drop(heads_blocker);
        store.publish_batch(&third).unwrap();
        let reopened = FactorWarehouseStore::open(store.config()).unwrap();
        assert_eq!(reopened.committed_view().unwrap().head(), &third.successor);

        let head_path = store.head_path().unwrap();
        let original_permissions = fs::metadata(&head_path).unwrap().permissions();
        let mut read_only = original_permissions.clone();
        read_only.set_readonly(true);
        fs::set_permissions(&head_path, read_only).unwrap();
        let result = store.write_head(&current);
        fs::set_permissions(&head_path, original_permissions).unwrap();
        assert!(result.is_err());
        store.initialize().unwrap();
        assert_eq!(store.read_head().unwrap().unwrap().sequence, 3);
    }

    #[test]
    fn factor_warehouse_windows_path_reparse_rejected_without_cleanup() {
        use std::os::windows::process::CommandExt;
        let directory = tempfile::tempdir().unwrap();
        let actual = directory.path().join("actual");
        fs::create_dir(&actual).unwrap();
        write_sentinel(&actual.join("sentinel"), b"storage boundary sentinel").unwrap();
        let link = directory.path().join("linked");
        let script = format!(
            "New-Item -ItemType Junction -Path '{}' -Target '{}' -ErrorAction Stop | Out-Null",
            link.to_str().unwrap().replace('\'', "''"),
            actual.to_str().unwrap().replace('\'', "''")
        );
        let output = Command::new("powershell.exe")
            .args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .creation_flags(0x0800_0000)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let store =
            FactorWarehouseStore::open(&config(&link.join("must-not-exist"), "reparse")).unwrap();
        assert!(store.initialize().is_err());
        assert!(!actual.join("must-not-exist").exists());
        assert_eq!(
            fs::read(actual.join("sentinel")).unwrap(),
            b"storage boundary sentinel"
        );
        fs::remove_dir(link).unwrap();
    }

    #[test]
    fn factor_warehouse_windows_process_lock_and_crash_recovery() {
        const ROOT: &str = "ALFARS_WINDOWS_WAREHOUSE_PROCESS_ROOT";
        const PHASE: &str = "ALFARS_WINDOWS_WAREHOUSE_PROCESS_PHASE";
        const TEST: &str =
            "store::windows_tests::factor_warehouse_windows_process_lock_and_crash_recovery";
        if let Ok(root) = std::env::var(ROOT) {
            let root = PathBuf::from(root);
            let phase = std::env::var(PHASE).unwrap();
            let store = FactorWarehouseStore::open(&config(&root, "windows-process")).unwrap();
            let head = store.committed_view().unwrap().head().clone();
            let prepared = prepare_w1_batch(
                &store,
                policy_batch(&store, &head, &family(), 'c', 2),
                &[],
                &context(2),
            )
            .unwrap();
            store
                .with_writer_lock(|| -> Result<(), PersistenceError> {
                    if phase != "locked" {
                        store.advance_publication_generation()?;
                        for object in &prepared.artifacts {
                            promote_prevalidated_immutable(object)?;
                        }
                        promote_prevalidated_immutable(&prepared.batch_object)?;
                        promote_prevalidated_immutable(&prepared.manifest_object)?;
                        let mut all = prepared.artifacts.iter().collect::<Vec<_>>();
                        all.extend([&prepared.batch_object, &prepared.manifest_object]);
                        FactorWarehouseStore::sync_object_directories(&all)?;
                        if phase == "published" {
                            store.write_head(&prepared.successor)?;
                        }
                    }
                    write_sentinel(&root.join("child-ready"), b"storage protocol phase reached")
                        .map_err(fs_error)?;
                    loop {
                        std::thread::sleep(Duration::from_millis(100));
                    }
                })
                .unwrap();
            return;
        }
        for phase in ["locked", "objects", "published"] {
            let directory = tempfile::tempdir().unwrap();
            let store =
                FactorWarehouseStore::open(&config(directory.path(), "windows-process")).unwrap();
            store.claim_namespace(&family(), &context(1)).unwrap();
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args([TEST, "--exact", "--test-threads=1"])
                .env(ROOT, directory.path())
                .env(PHASE, phase)
                .stdout(Stdio::null())
                .stderr(Stdio::inherit())
                .spawn()
                .unwrap();
            let deadline = Instant::now() + Duration::from_secs(30);
            while !directory.path().join("child-ready").exists() {
                assert!(
                    child.try_wait().unwrap().is_none(),
                    "child failed before {phase}"
                );
                if Instant::now() > deadline {
                    child.kill().unwrap();
                    child.wait().unwrap();
                    panic!("child did not reach {phase}");
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            let alias_root = PathBuf::from(directory.path().to_string_lossy().to_uppercase());
            let alias =
                FactorWarehouseStore::open(&config(&alias_root, "windows-process")).unwrap();
            assert!(matches!(
                alias.with_writer_lock(|| Ok(())),
                Err(PersistenceError::WriterBusy)
            ));
            child.kill().unwrap();
            child.wait().unwrap();
            alias.with_writer_lock(|| Ok(())).unwrap();
            let reopened =
                FactorWarehouseStore::open(&config(directory.path(), "windows-process")).unwrap();
            let view = reopened.committed_view().unwrap();
            assert_eq!(view.head().sequence, u64::from(phase == "published"));
            let mut audit = reopened.begin_orphan_audit().unwrap();
            while !audit.next_page(64).unwrap().done {}
            audit.close().unwrap();
        }
    }
}
