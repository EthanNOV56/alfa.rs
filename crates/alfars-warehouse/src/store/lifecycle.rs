//! Core `FactorWarehouseStore` lifecycle, mode isolation, authority leases, locks, and head I/O.

#[cfg(any(target_os = "linux", windows))]
use std::fs;
#[cfg(target_os = "linux")]
use std::fs::File;
#[cfg(windows)]
use std::io::Write;
#[cfg(any(target_os = "linux", windows))]
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(windows)]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

use alfars_contracts::domain_ids::warehouse::{
    NamespaceHeadKey, WarehouseArtifactId, WarehouseBatchId,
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
#[cfg(target_os = "linux")]
use alfars_persistence::fs::{open_regular_nofollow, read_regular_file_bounded};
use parquet::arrow::arrow_reader::ParquetRecordBatchReader;

#[cfg(target_os = "linux")]
use crate::fs_adapter::unix::{
    ensure_format_file_atomic, open_directory_nofollow, open_lock_nofollow,
    preflight_root_before_creation, publish_noreplace_at_fd, read_format_file_nofollow,
    reconcile_reserved_temp_at, validate_local_filesystem, validate_owned_directory,
    write_atomic_bytes, write_atomic_head_at_fd,
};
#[cfg(not(any(target_os = "linux", windows)))]
use crate::fs_adapter::unsupported_factor_warehouse_filesystem;
#[cfg(target_os = "linux")]
use crate::fs_adapter::validate_owned_path;
#[cfg(windows)]
use crate::fs_adapter::windows;
#[cfg(any(target_os = "linux", windows))]
use crate::fs_adapter::{
    HeadsValidationMode, LOCAL_STORE_FORMAT, create_dirs, try_acquire_local_writer_mutex,
};
use crate::fs_adapter::{
    PreparedObject, WarehouseFile, cleanup_maintenance_attempts_nofollow, sync_dir,
};
#[cfg(windows)]
use crate::fs_adapter::{create_file, open_file, open_lock, remove_file};
use crate::parquet_io::{
    WarehouseArtifactReader, open_artifact_reader, read_batch_commit_parquet, read_batch_parquet,
    validate_artifact_storage, validate_explicit_parquet,
};
use crate::query_index::{QueryIndexContext, validate_committed_query_tree};
use crate::types::{
    ArtifactWriteContext, FactorWarehouseConfig, FamilyQueryIndexKind, NamespaceHeadRecord,
    WarehouseArtifactManifest, WarehouseBatch, WarehouseBatchCommit, WarehouseOrphanSnapshotEntry,
    WarehousePublicationGeneration, content_path, integrity, is_query_index_artifact,
    warehouse_id_error,
};
#[cfg(any(target_os = "linux", windows))]
use crate::types::{fs_error, validate_sha256_hex};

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
    pub(super) store: FactorWarehouseStore,
    pub(super) head: NamespaceHeadRecord,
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
    pub(super) canonical_root: PathBuf,
    pub(super) namespace: String,
    pub(super) attempt: String,
    pub(super) batch: WarehouseBatch,
    pub(super) commit: WarehouseBatchCommit,
    pub(super) successor: NamespaceHeadRecord,
    pub(super) artifacts: Vec<PreparedObject>,
    pub(super) batch_object: PreparedObject,
    pub(super) manifest_object: PreparedObject,
    pub(super) preparation_fingerprint: String,
}

impl PreparedWarehouseBatch {
    pub fn batch_id(&self) -> &WarehouseBatchId {
        &self.batch.id
    }
}

pub struct WarehouseOrphanAuditSession {
    pub(super) snapshot_fingerprint: String,
    pub(super) publication_generation: u64,
    pub(super) head_set_fingerprint: String,
    pub(super) scanned_candidate_count: u64,
    pub(super) referenced_ordinary_artifact_count: u64,
    pub(super) referenced_query_index_node_count: u64,
    pub(super) total_orphan_ordinary_artifact_count: u64,
    pub(super) total_orphan_query_index_node_count: u64,
    pub(super) total_orphan_batch_count: u64,
    pub(super) reader: Option<ParquetRecordBatchReader>,
    pub(super) current_entries: Vec<WarehouseOrphanSnapshotEntry>,
    pub(super) current_index: usize,
    pub(super) cleanup_root: PathBuf,
    pub(super) max_query_rows: usize,
    pub(super) done: bool,
    pub(super) maintenance_lock: Option<WarehouseFile>,
}

impl FactorWarehouseStore {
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
        const MAX_AUTHORITY_MARKER_BYTES: usize = 64 * 1024;

        /// RAII transition rollback guard: resets `coordinator_authority_state` (`1 -> 0`)
        /// strictly BEFORE releasing `held_lock` on BOTH error returns AND panic unwinds.
        struct AuthorityTransitionGuard<'a> {
            inner: &'a LocalWarehouseInner,
            held_lock: Option<File>,
            armed: bool,
        }

        impl Drop for AuthorityTransitionGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.inner
                        .coordinator_authority_state
                        .store(0, Ordering::Release);
                }
                drop(self.held_lock.take());
            }
        }

        self.require_writable("open_authority_lease")?;
        self.initialize()?;
        self.inner
            .coordinator_authority_state
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| PersistenceError::AuthorityBusy)?;

        let mut guard = AuthorityTransitionGuard {
            inner: &self.inner,
            held_lock: None,
            armed: true,
        };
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
        guard.held_lock = Some(lock_file);

        let marker_path = self.root_join("distributed-authority-binding-v1");
        validate_owned_path(&self.inner.canonical_root, &marker_path)?;
        let warehouse_marker = match open_regular_nofollow(&marker_path) {
            Ok(mut file) => {
                let stat = fstat_fd(&file).map_err(fs_error)?;
                if !stat.is_file || stat.is_symlink || stat.nlink != 1 {
                    return Err(PersistenceError::AuthorityBindingMismatch(
                        "warehouse authority marker is not a private regular file".into(),
                    ));
                }
                Some(read_regular_file_bounded(
                    &mut file,
                    MAX_AUTHORITY_MARKER_BYTES,
                )?)
            }
            Err(PersistenceError::NotFound) => None,
            Err(PersistenceError::Integrity(_)) => {
                return Err(PersistenceError::AuthorityBindingMismatch(
                    "warehouse authority marker is not a private regular file".into(),
                ));
            }
            Err(error) => return Err(error),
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
        guard.armed = false;
        Ok(WarehouseAuthorityLease {
            store: self.clone(),
            lock_file: guard.held_lock.take(),
        })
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

    pub(crate) fn root_join(&self, relative: &str) -> PathBuf {
        relative
            .split('/')
            .fold(self.inner.canonical_root.clone(), |path, member| {
                path.join(member)
            })
    }

    pub(super) fn cleanup_abandoned_maintenance(&self) -> Result<(), PersistenceError> {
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

    pub(super) fn batch_path(&self, id: &WarehouseBatchId) -> PathBuf {
        content_path(&self.root_join("batches"), id.as_str())
    }

    pub(super) fn manifest_path(&self, id: &WarehouseBatchId) -> PathBuf {
        content_path(&self.root_join("manifests"), id.as_str())
    }

    pub(super) fn head_path(&self) -> Result<PathBuf, PersistenceError> {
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

    pub(super) fn read_publication_generation(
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

    pub(super) fn validate_publication_generation_unchanged(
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

    pub(super) fn write_head(&self, head: &NamespaceHeadRecord) -> Result<(), PersistenceError> {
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
    pub(super) fn reconcile_head_temps(&self) -> Result<(), PersistenceError> {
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
    pub(super) fn read_heads_file_nofollow(
        &self,
        name: &str,
    ) -> Result<Option<Vec<u8>>, PersistenceError> {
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
    pub(super) fn read_heads_file_nofollow(
        &self,
        _: &str,
    ) -> Result<Option<Vec<u8>>, PersistenceError> {
        Err(unsupported_factor_warehouse_filesystem())
    }

    pub(super) fn sync_object_directories(
        objects: &[&PreparedObject],
    ) -> Result<(), PersistenceError> {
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

    pub(super) fn validate_committed_batch(
        &self,
        id: &WarehouseBatchId,
    ) -> Result<(), PersistenceError> {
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

    pub(super) fn validate_batch_head_owner(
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

    pub(super) fn bound_root(&self) -> Result<Arc<WindowsStableDirectory>, PersistenceError> {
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
