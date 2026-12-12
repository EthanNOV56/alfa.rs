//! Immutable SHA-256 Content-Addressed Storage (CAS) object store and
//! Mark-and-Sweep physical Sweep executor (ADR-009 Domain 3).
//!
//! Depends strictly on `{atomic, fs, error}` (`blob ⊥ checkpoint ⊥ wal`; zero
//! `legacy`, zero business media types, zero retention policies).
//!
//! On-disk layout:
//! ```text
//! <root>/
//! ├── blobs/
//! │   └── sha256/
//! │       └── <64-char-lowercase-sha256-hex>
//! └── staging/
//!     └── .blob.<pid>.<seq>.<nonce>.tmp
//! ```

use std::collections::HashSet;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

use crate::atomic::cleanup_closed_temp_files_nofollow;
use crate::error::PersistenceError;

const MIN_BUFFER_BYTES: usize = 4_096;
const MAX_BUFFER_BYTES: usize = 1_048_576;
const STAGE_TEMP_PREFIX: &str = ".blob.";
const STAGE_TEMP_SUFFIX: &str = ".tmp";
const MAX_STALE_STAGE_CLEANUP: usize = 65_536;

static BLOB_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Configuration and physical resource quotas for a CAS [`BlobStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlobStoreConfig {
    pub root: PathBuf,
    pub max_blob_bytes: u64,
    pub max_total_bytes: u64,
    pub max_blob_count: usize,
    pub buffer_bytes: usize,
    pub max_task_allocation_bytes: usize,
}

impl BlobStoreConfig {
    /// Validates all configuration bounds fail-closed.
    pub fn validate(&self) -> Result<(), PersistenceError> {
        if !self.root.is_absolute()
            || self
                .root
                .components()
                .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
        {
            return Err(PersistenceError::InvalidConfig(
                "BlobStoreConfig::root must be an absolute, lexically normalized path".into(),
            ));
        }
        if self.max_blob_bytes == 0 {
            return Err(PersistenceError::InvalidConfig(
                "BlobStoreConfig::max_blob_bytes must be >= 1".into(),
            ));
        }
        if self.max_total_bytes < self.max_blob_bytes {
            return Err(PersistenceError::InvalidConfig(
                "BlobStoreConfig::max_total_bytes must be >= max_blob_bytes".into(),
            ));
        }
        if self.max_blob_count == 0 {
            return Err(PersistenceError::InvalidConfig(
                "BlobStoreConfig::max_blob_count must be >= 1".into(),
            ));
        }
        if !(MIN_BUFFER_BYTES..=MAX_BUFFER_BYTES).contains(&self.buffer_bytes) {
            return Err(PersistenceError::InvalidConfig(format!(
                "BlobStoreConfig::buffer_bytes {} must be in {MIN_BUFFER_BYTES}..={MAX_BUFFER_BYTES}",
                self.buffer_bytes
            )));
        }
        if self.max_task_allocation_bytes < self.buffer_bytes {
            return Err(PersistenceError::InvalidConfig(
                "BlobStoreConfig::max_task_allocation_bytes must be >= buffer_bytes".into(),
            ));
        }
        Ok(())
    }
}

/// Domain-neutral content-addressed blob descriptor (zero media types).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BlobDescriptor {
    pub sha256: String,
    pub byte_len: u64,
}

impl BlobDescriptor {
    /// Creates and validates a `BlobDescriptor`.
    pub fn new(sha256: impl Into<String>, byte_len: u64) -> Result<Self, PersistenceError> {
        let sha256 = sha256.into();
        validate_digest_str(&sha256)?;
        if byte_len == 0 {
            return Err(PersistenceError::Integrity(
                "CAS blob byte_len must be >= 1".into(),
            ));
        }
        Ok(Self { sha256, byte_len })
    }
}

/// Outcome of publishing a staged blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlobPublishOutcome {
    /// Newly published to `<root>/blobs/sha256/<sha256>`.
    Published(BlobDescriptor),
    /// Target digest already existed on disk and passed full SHA-256 verification.
    AlreadyExists(BlobDescriptor),
}

/// Summary returned by [`BlobStore::sweep_unreferenced`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BlobSweepReport {
    pub scanned: usize,
    pub kept: usize,
    pub deleted: usize,
    pub reclaimed_bytes: u64,
}

#[derive(Debug, Default)]
struct BlobQuotaState {
    blob_count: usize,
    total_bytes: u64,
}

struct BlobStoreInner {
    config: BlobStoreConfig,
    blobs_dir: PathBuf,
    staging_dir: PathBuf,
    state: Mutex<BlobQuotaState>,
}

/// Immutable SHA-256 content-addressed on-disk blob store.
#[derive(Clone)]
pub struct BlobStore {
    inner: Arc<BlobStoreInner>,
}

/// Handle to a staged temporary blob awaiting atomic `NOREPLACE` publication.
///
/// Dropping an unpublished `StagedBlob` removes its temp file in `<root>/staging/`.
pub struct StagedBlob {
    store: BlobStore,
    descriptor: BlobDescriptor,
    temp_name: Option<String>,
}

impl StagedBlob {
    /// Returns the verified descriptor for this staged blob.
    pub fn descriptor(&self) -> &BlobDescriptor {
        &self.descriptor
    }

    /// Atomically publishes this staged blob into `<root>/blobs/sha256/<sha256>`
    /// via `NOREPLACE` rename + parent `fsync` + post-publish reopen verification.
    pub fn publish(mut self) -> Result<BlobPublishOutcome, PersistenceError> {
        let Some(temp_name) = self.temp_name.take() else {
            // Fast-path hit during `stage()`: re-verify on-disk bytes before returning.
            let (verified, _file) = self.store.open_verified(
                &self.descriptor.sha256,
                self.store.inner.config.max_blob_bytes,
            )?;
            if verified != self.descriptor {
                return Err(PersistenceError::Integrity(format!(
                    "existing blob {} descriptor mismatch during publish",
                    self.descriptor.sha256
                )));
            }
            return Ok(BlobPublishOutcome::AlreadyExists(verified));
        };

        let mut quota = self.store.lock_state()?;
        // Check whether blob already exists before attempting rename.
        if self.store.blob_exists_on_disk(&self.descriptor.sha256)? {
            let _ = self.store.unlink_staging_temp(&temp_name);
            let (verified, _file) = self.store.open_verified(
                &self.descriptor.sha256,
                self.store.inner.config.max_blob_bytes,
            )?;
            if verified != self.descriptor {
                return Err(PersistenceError::Integrity(format!(
                    "existing blob {} mismatch on publish",
                    self.descriptor.sha256
                )));
            }
            return Ok(BlobPublishOutcome::AlreadyExists(verified));
        }

        let next_count = quota
            .blob_count
            .checked_add(1)
            .ok_or_else(|| PersistenceError::LimitExceeded("blob count quota overflow".into()))?;
        let next_bytes = quota
            .total_bytes
            .checked_add(self.descriptor.byte_len)
            .ok_or_else(|| PersistenceError::LimitExceeded("blob total bytes overflow".into()))?;
        if next_count > self.store.inner.config.max_blob_count {
            let _ = self.store.unlink_staging_temp(&temp_name);
            return Err(PersistenceError::LimitExceeded(format!(
                "blob count {next_count} exceeds max_blob_count {}",
                self.store.inner.config.max_blob_count
            )));
        }
        if next_bytes > self.store.inner.config.max_total_bytes {
            let _ = self.store.unlink_staging_temp(&temp_name);
            return Err(PersistenceError::LimitExceeded(format!(
                "blob total bytes {next_bytes} exceeds max_total_bytes {}",
                self.store.inner.config.max_total_bytes
            )));
        }

        match self
            .store
            .rename_stage_to_blob_no_replace(&temp_name, &self.descriptor.sha256)
        {
            Ok(()) => {
                self.store.sync_blobs_dir()?;
                let (verified, _file) = self.store.open_verified(
                    &self.descriptor.sha256,
                    self.store.inner.config.max_blob_bytes,
                )?;
                if verified != self.descriptor {
                    return Err(PersistenceError::Integrity(format!(
                        "post-publish verification failed for blob {}",
                        self.descriptor.sha256
                    )));
                }
                quota.blob_count = next_count;
                quota.total_bytes = next_bytes;
                Ok(BlobPublishOutcome::Published(verified))
            }
            Err(PersistenceError::AlreadyExists(_)) => {
                let _ = self.store.unlink_staging_temp(&temp_name);
                let (verified, _file) = self.store.open_verified(
                    &self.descriptor.sha256,
                    self.store.inner.config.max_blob_bytes,
                )?;
                if verified != self.descriptor {
                    return Err(PersistenceError::Integrity(format!(
                        "concurrently published blob {} failed content verification",
                        self.descriptor.sha256
                    )));
                }
                Ok(BlobPublishOutcome::AlreadyExists(verified))
            }
            Err(other) => {
                let _ = self.store.unlink_staging_temp(&temp_name);
                Err(other)
            }
        }
    }
}

impl Drop for StagedBlob {
    fn drop(&mut self) {
        if let Some(temp_name) = self.temp_name.take() {
            let _ = self.store.unlink_staging_temp(&temp_name);
        }
    }
}

fn validate_digest_str(digest: &str) -> Result<(), PersistenceError> {
    if !alfars_core::ids::is_valid_sha256_hex(digest) {
        return Err(PersistenceError::Integrity(format!(
            "invalid SHA-256 hex digest {digest:?}"
        )));
    }
    Ok(())
}

fn next_stage_temp_name() -> String {
    let pid = std::process::id();
    let seq = BLOB_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nonce = uuid::Uuid::new_v4().simple();
    format!("{STAGE_TEMP_PREFIX}{pid}.{seq}.{nonce}{STAGE_TEMP_SUFFIX}")
}

fn allocate_io_buffer(size: usize) -> Result<Vec<u8>, PersistenceError> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(size).map_err(|_| {
        PersistenceError::LimitExceeded(format!("failed to reserve {size}-byte blob I/O buffer"))
    })?;
    buf.resize(size, 0);
    Ok(buf)
}

fn hash_open_file(
    file: &mut File,
    buffer_bytes: usize,
    max_bytes: u64,
) -> Result<BlobDescriptor, PersistenceError> {
    file.seek(SeekFrom::Start(0))
        .map_err(|error| PersistenceError::Io(format!("blob seek failed: {error}")))?;
    let mut buf = allocate_io_buffer(buffer_bytes)?;
    let mut hasher = Sha256::new();
    let mut observed = 0u64;
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|error| PersistenceError::Io(format!("blob read failed: {error}")))?;
        if n == 0 {
            break;
        }
        observed = observed
            .checked_add(u64::try_from(n).unwrap_or(u64::MAX))
            .ok_or_else(|| PersistenceError::Integrity("blob byte length overflow".into()))?;
        if observed > max_bytes {
            return Err(PersistenceError::LimitExceeded(format!(
                "blob length {observed} exceeds limit {max_bytes}"
            )));
        }
        hasher.update(&buf[..n]);
    }
    if observed == 0 {
        return Err(PersistenceError::Integrity(
            "CAS blob on disk is unexpectedly empty (0 bytes)".into(),
        ));
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|error| PersistenceError::Io(format!("blob rewind failed: {error}")))?;
    Ok(BlobDescriptor {
        sha256: format!("{:x}", hasher.finalize()),
        byte_len: observed,
    })
}

impl BlobStore {
    /// Opens an existing local durable root directory, initializes `<root>/blobs/sha256/`
    /// and `<root>/staging/`, cleans stale staging temps, and audits existing blobs.
    pub fn open(config: &BlobStoreConfig) -> Result<Self, PersistenceError> {
        config.validate()?;

        let blobs_parent = config.root.join("blobs");
        let blobs_dir = blobs_parent.join("sha256");
        let staging_dir = config.root.join("staging");

        #[cfg(unix)]
        {
            let root_dir = crate::fs::unix::UnixStableDirectory::open(&config.root)?;
            let blobs = ensure_child_dir_unix(&root_dir, "blobs")?;
            let _sha256 = ensure_child_dir_unix(&blobs, "sha256")?;
            let _staging = ensure_child_dir_unix(&root_dir, "staging")?;
        }

        #[cfg(windows)]
        {
            let _root_guard = crate::fs::windows::WindowsStableDirectory::open(&config.root)
                .map_err(PersistenceError::Io)?;
            std::fs::create_dir_all(&blobs_dir).map_err(|error| {
                PersistenceError::Io(format!("create blobs/sha256 dir failed: {error}"))
            })?;
            std::fs::create_dir_all(&staging_dir).map_err(|error| {
                PersistenceError::Io(format!("create staging dir failed: {error}"))
            })?;
        }

        #[cfg(not(any(unix, windows)))]
        {
            return Err(PersistenceError::UnsupportedFilesystem(
                "BlobStore is unsupported on this platform".into(),
            ));
        }

        // Clean crash-residual temp files exclusively inside `<root>/staging/`.
        cleanup_closed_temp_files_nofollow(
            &staging_dir,
            STAGE_TEMP_PREFIX,
            STAGE_TEMP_SUFFIX,
            MAX_STALE_STAGE_CLEANUP,
        )?;

        // Audit closed-shape `<root>/blobs/sha256/` and compute initial quota accounting.
        let initial_quota = scan_existing_blobs(&blobs_dir, config)?;

        Ok(Self {
            inner: Arc::new(BlobStoreInner {
                config: config.clone(),
                blobs_dir,
                staging_dir,
                state: Mutex::new(initial_quota),
            }),
        })
    }

    /// Returns the root path of this blob store.
    pub fn root(&self) -> &Path {
        &self.inner.config.root
    }

    /// Returns current `(blob_count, total_bytes)` tracked by this store.
    pub fn stats(&self) -> Result<(usize, u64), PersistenceError> {
        let state = self.lock_state()?;
        Ok((state.blob_count, state.total_bytes))
    }

    /// Returns the number of entries currently present inside `<root>/staging/`
    /// using descriptor-anchored no-follow traversal on Unix.
    pub fn staging_entry_count(&self) -> Result<usize, PersistenceError> {
        #[cfg(unix)]
        {
            let dir = match crate::fs::unix::UnixStableDirectory::open(&self.inner.staging_dir) {
                Ok(dir) => dir,
                Err(PersistenceError::NotFound) => return Ok(0),
                Err(other) => return Err(other),
            };
            dir.entry_count()
        }
        #[cfg(windows)]
        {
            match std::fs::read_dir(&self.inner.staging_dir) {
                Ok(iter) => {
                    let mut count = 0usize;
                    for entry in iter {
                        entry.map_err(|error| {
                            PersistenceError::Io(format!(
                                "read staging directory entry failed: {error}"
                            ))
                        })?;
                        count = count.saturating_add(1);
                    }
                    Ok(count)
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(0),
                Err(error) => Err(PersistenceError::Io(format!(
                    "read staging directory failed: {error}"
                ))),
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            Err(PersistenceError::UnsupportedFilesystem(
                "BlobStore is unsupported on this platform".into(),
            ))
        }
    }

    /// Returns `true` if a valid regular blob file exists for `sha256`.
    pub fn contains(&self, sha256: &str) -> Result<bool, PersistenceError> {
        validate_digest_str(sha256)?;
        self.blob_exists_on_disk(sha256)
    }

    /// Streams `reader` into `<root>/staging/` while computing SHA-256 in a single pass.
    ///
    /// - If `expected` is provided and the blob already exists on disk with identical
    ///   verified content, short-circuits without creating a temp file.
    /// - Enforces `max_blob_bytes`, `expected` length/digest match, non-empty payload,
    ///   and prospective store quotas.
    pub fn stage<R: Read>(
        &self,
        expected: Option<&BlobDescriptor>,
        reader: &mut R,
    ) -> Result<StagedBlob, PersistenceError> {
        if let Some(exp) = expected {
            validate_digest_str(&exp.sha256)?;
            if exp.byte_len == 0 {
                return Err(PersistenceError::Integrity(
                    "expected blob byte_len must be >= 1".into(),
                ));
            }
            if exp.byte_len > self.inner.config.max_blob_bytes {
                return Err(PersistenceError::LimitExceeded(format!(
                    "expected blob length {} exceeds max_blob_bytes {}",
                    exp.byte_len, self.inner.config.max_blob_bytes
                )));
            }
            if self.blob_exists_on_disk(&exp.sha256)? {
                let (verified, _file) =
                    self.open_verified(&exp.sha256, self.inner.config.max_blob_bytes)?;
                if &verified != exp {
                    return Err(PersistenceError::Integrity(format!(
                        "existing blob {} does not match expected descriptor",
                        exp.sha256
                    )));
                }
                return Ok(StagedBlob {
                    store: self.clone(),
                    descriptor: verified,
                    temp_name: None,
                });
            }
        }

        // Preflight quota check under mutex before creating temp file.
        {
            let quota = self.lock_state()?;
            let prospective_count = quota.blob_count.checked_add(1).ok_or_else(|| {
                PersistenceError::LimitExceeded("blob count quota overflow".into())
            })?;
            if prospective_count > self.inner.config.max_blob_count {
                return Err(PersistenceError::LimitExceeded(format!(
                    "blob count {prospective_count} exceeds max_blob_count {}",
                    self.inner.config.max_blob_count
                )));
            }
            if let Some(exp) = expected {
                let prospective_bytes =
                    quota.total_bytes.checked_add(exp.byte_len).ok_or_else(|| {
                        PersistenceError::LimitExceeded("blob total bytes overflow".into())
                    })?;
                if prospective_bytes > self.inner.config.max_total_bytes {
                    return Err(PersistenceError::LimitExceeded(format!(
                        "blob total bytes {prospective_bytes} exceeds max_total_bytes {}",
                        self.inner.config.max_total_bytes
                    )));
                }
            }
        }

        let temp_name = next_stage_temp_name();
        let mut temp_file = self.create_staging_temp(&temp_name)?;
        let max_blob_bytes = self.inner.config.max_blob_bytes;

        let stream_result = (|| -> Result<BlobDescriptor, PersistenceError> {
            let mut buf = allocate_io_buffer(self.inner.config.buffer_bytes)?;
            let mut hasher = Sha256::new();
            let mut observed = 0u64;
            loop {
                let n = reader.read(&mut buf).map_err(|error| {
                    PersistenceError::Io(format!("blob stage stream read failed: {error}"))
                })?;
                if n == 0 {
                    break;
                }
                observed = observed
                    .checked_add(u64::try_from(n).unwrap_or(u64::MAX))
                    .ok_or_else(|| {
                        PersistenceError::LimitExceeded("blob staged length overflow".into())
                    })?;
                if observed > max_blob_bytes {
                    return Err(PersistenceError::LimitExceeded(format!(
                        "blob stream length {observed} exceeds max_blob_bytes {max_blob_bytes}"
                    )));
                }
                if let Some(exp) = expected
                    && observed > exp.byte_len
                {
                    return Err(PersistenceError::Integrity(format!(
                        "blob stream length {observed} exceeds expected byte_len {}",
                        exp.byte_len
                    )));
                }
                temp_file.write_all(&buf[..n]).map_err(|error| {
                    PersistenceError::Io(format!("blob stage temp write failed: {error}"))
                })?;
                hasher.update(&buf[..n]);
            }
            if observed == 0 {
                return Err(PersistenceError::Integrity(
                    "blob payload must be non-empty (>= 1 byte)".into(),
                ));
            }
            let digest = format!("{:x}", hasher.finalize());
            if let Some(exp) = expected
                && (observed != exp.byte_len || digest != exp.sha256)
            {
                return Err(PersistenceError::Integrity(format!(
                    "staged blob mismatch: expected ({}, {} bytes), observed ({digest}, {observed} bytes)",
                    exp.sha256, exp.byte_len
                )));
            }
            temp_file.sync_all().map_err(|error| {
                PersistenceError::Io(format!("blob stage temp sync failed: {error}"))
            })?;
            Ok(BlobDescriptor {
                sha256: digest,
                byte_len: observed,
            })
        })();

        drop(temp_file);
        match stream_result {
            Ok(descriptor) => Ok(StagedBlob {
                store: self.clone(),
                descriptor,
                temp_name: Some(temp_name),
            }),
            Err(error) => {
                let _ = self.unlink_staging_temp(&temp_name);
                Err(error)
            }
        }
    }

    /// Convenience helper equivalent to `self.stage(expected, reader)?.publish()`.
    pub fn put<R: Read>(
        &self,
        expected: Option<&BlobDescriptor>,
        reader: &mut R,
    ) -> Result<BlobPublishOutcome, PersistenceError> {
        self.stage(expected, reader)?.publish()
    }

    /// Convenience helper that stages and publishes an in-memory byte slice.
    pub fn put_bytes(&self, bytes: &[u8]) -> Result<BlobPublishOutcome, PersistenceError> {
        let mut cursor = Cursor::new(bytes);
        self.put(None, &mut cursor)
    }

    /// Opens an existing blob without following symlinks, re-verifying full SHA-256
    /// and bounded length (`max_bytes.min(config.max_blob_bytes)`), and rewinds the
    /// returned handle to byte offset 0.
    pub fn open_verified(
        &self,
        sha256: &str,
        max_bytes: u64,
    ) -> Result<(BlobDescriptor, File), PersistenceError> {
        validate_digest_str(sha256)?;
        let effective_max = max_bytes.min(self.inner.config.max_blob_bytes);
        let mut file = self.open_blob_file_nofollow(sha256, effective_max)?;
        let actual = hash_open_file(&mut file, self.inner.config.buffer_bytes, effective_max)?;
        if actual.sha256 != sha256 {
            return Err(PersistenceError::Integrity(format!(
                "blob {sha256} failed SHA-256 verification (computed {})",
                actual.sha256
            )));
        }
        Ok((actual, file))
    }

    /// Reads an existing verified blob into a bounded `Vec<u8>` via fallible
    /// `try_reserve_exact`.
    pub fn read_verified(
        &self,
        sha256: &str,
        max_bytes: usize,
    ) -> Result<Vec<u8>, PersistenceError> {
        let cap_usize = max_bytes.min(self.inner.config.max_task_allocation_bytes);
        let cap_u64 = u64::try_from(cap_usize).unwrap_or(u64::MAX);
        let (desc, mut file) = self.open_verified(sha256, cap_u64)?;
        let len = usize::try_from(desc.byte_len).map_err(|_| {
            PersistenceError::LimitExceeded("verified blob size exceeds usize".into())
        })?;
        if len > cap_usize {
            return Err(PersistenceError::LimitExceeded(format!(
                "blob {sha256} length {len} exceeds read limit {cap_usize}"
            )));
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len).map_err(|_| {
            PersistenceError::LimitExceeded(format!(
                "failed to allocate {len} bytes for verified blob {sha256}"
            ))
        })?;
        bytes.resize(len, 0);
        file.read_exact(&mut bytes)
            .map_err(|error| PersistenceError::Io(format!("read verified blob failed: {error}")))?;
        let mut extra = [0u8; 1];
        if file
            .read(&mut extra)
            .map_err(|error| PersistenceError::Io(format!("blob trailing read failed: {error}")))?
            != 0
        {
            return Err(PersistenceError::Integrity(format!(
                "blob {sha256} grew during verified read"
            )));
        }
        Ok(bytes)
    }

    /// Physical Mark-and-Sweep **Sweep** executor.
    ///
    /// Scans **only** `<root>/blobs/sha256/` (never touches `<root>/staging/`),
    /// validates the entire directory before the first unlink (refusing symlinks,
    /// subdirectories, hard links `nlink > 1`, and foreign filenames), unlinks
    /// every blob digest absent from `reachable`, updates quotas, and syncs the
    /// blob directory when at least one object is deleted.
    pub fn sweep_unreferenced(
        &self,
        reachable: &HashSet<String>,
    ) -> Result<BlobSweepReport, PersistenceError> {
        let mut quota = self.lock_state()?;

        #[cfg(unix)]
        {
            let dir = crate::fs::unix::UnixStableDirectory::open(&self.inner.blobs_dir)?;
            let entries = dir.read_dir_entries()?;

            // Phase 1: Full pre-validation roster with ZERO mutations.
            let mut to_delete = Vec::new();
            let mut kept = 0usize;
            for name in &entries {
                if !alfars_core::ids::is_valid_sha256_hex(name) {
                    return Err(PersistenceError::Integrity(format!(
                        "foreign entry {name:?} inside blobs/sha256"
                    )));
                }
                let meta = dir.stat_nofollow(name)?;
                if meta.is_symlink || !meta.is_file || meta.nlink != 1 {
                    return Err(PersistenceError::Integrity(format!(
                        "blobs/sha256/{name} is not a single-link regular file (symlink={}, file={}, nlink={})",
                        meta.is_symlink, meta.is_file, meta.nlink
                    )));
                }
                if reachable.contains(name) {
                    kept += 1;
                } else {
                    to_delete.push((name.clone(), meta.size_u64()));
                }
            }

            // Phase 2: Descriptor-relative unlinks + quota accounting.
            let mut deleted = 0usize;
            let mut reclaimed_bytes = 0u64;
            for (name, size) in to_delete {
                dir.unlink_at(&name, false)?;
                quota.blob_count = quota.blob_count.saturating_sub(1);
                quota.total_bytes = quota.total_bytes.saturating_sub(size);
                deleted += 1;
                reclaimed_bytes = reclaimed_bytes.saturating_add(size);
            }
            if deleted > 0 {
                dir.sync_all()?;
            }
            Ok(BlobSweepReport {
                scanned: entries.len(),
                kept,
                deleted,
                reclaimed_bytes,
            })
        }

        #[cfg(windows)]
        {
            let dir_guard = crate::fs::windows::WindowsStableDirectory::open(&self.inner.blobs_dir)
                .map_err(PersistenceError::Io)?;
            let mut entries = Vec::new();
            for item in std::fs::read_dir(&self.inner.blobs_dir).map_err(|error| {
                PersistenceError::Io(format!("read blobs/sha256 failed: {error}"))
            })? {
                let item = item.map_err(|error| {
                    PersistenceError::Io(format!("read blob dir entry failed: {error}"))
                })?;
                let name = item
                    .file_name()
                    .to_str()
                    .map(ToOwned::to_owned)
                    .ok_or_else(|| {
                        PersistenceError::Integrity("non-UTF-8 entry inside blobs/sha256".into())
                    })?;
                entries.push(name);
            }
            entries.sort_unstable();

            let mut to_delete = Vec::new();
            let mut kept = 0usize;
            for name in &entries {
                if !alfars_core::ids::is_valid_sha256_hex(name) {
                    return Err(PersistenceError::Integrity(format!(
                        "foreign entry {name:?} inside blobs/sha256"
                    )));
                }
                let path = self.inner.blobs_dir.join(name);
                let meta = std::fs::symlink_metadata(&path).map_err(|error| {
                    PersistenceError::Io(format!("stat blob {name} failed: {error}"))
                })?;
                if meta.file_type().is_symlink() || !meta.is_file() {
                    return Err(PersistenceError::Integrity(format!(
                        "blobs/sha256/{name} is a symlink or non-regular file"
                    )));
                }
                if reachable.contains(name) {
                    kept += 1;
                } else {
                    to_delete.push((path, meta.len()));
                }
            }

            let mut deleted = 0usize;
            let mut reclaimed_bytes = 0u64;
            for (path, size) in to_delete {
                std::fs::remove_file(&path).map_err(|error| {
                    PersistenceError::Io(format!("remove unreferenced blob failed: {error}"))
                })?;
                quota.blob_count = quota.blob_count.saturating_sub(1);
                quota.total_bytes = quota.total_bytes.saturating_sub(size);
                deleted += 1;
                reclaimed_bytes = reclaimed_bytes.saturating_add(size);
            }
            dir_guard
                .revalidate()
                .map_err(PersistenceError::Integrity)?;
            if deleted > 0 {
                dir_guard.sync_all().map_err(PersistenceError::Io)?;
            }
            Ok(BlobSweepReport {
                scanned: entries.len(),
                kept,
                deleted,
                reclaimed_bytes,
            })
        }

        #[cfg(not(any(unix, windows)))]
        {
            let _ = (reachable, quota);
            Err(PersistenceError::UnsupportedFilesystem(
                "BlobStore sweep is unsupported on this platform".into(),
            ))
        }
    }

    fn lock_state(&self) -> Result<std::sync::MutexGuard<'_, BlobQuotaState>, PersistenceError> {
        self.inner
            .state
            .lock()
            .map_err(|_| PersistenceError::Internal("blob store quota lock poisoned".into()))
    }

    fn blob_exists_on_disk(&self, sha256: &str) -> Result<bool, PersistenceError> {
        #[cfg(unix)]
        {
            let dir = crate::fs::unix::UnixStableDirectory::open(&self.inner.blobs_dir)?;
            match dir.stat_nofollow(sha256) {
                Ok(meta) => {
                    if meta.is_symlink || !meta.is_file || meta.nlink != 1 {
                        return Err(PersistenceError::Integrity(format!(
                            "blob {sha256} is not a single-link regular file"
                        )));
                    }
                    Ok(true)
                }
                Err(PersistenceError::NotFound) => Ok(false),
                Err(other) => Err(other),
            }
        }
        #[cfg(windows)]
        {
            let path = self.inner.blobs_dir.join(sha256);
            match std::fs::symlink_metadata(&path) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() || !meta.is_file() {
                        return Err(PersistenceError::Integrity(format!(
                            "blob {sha256} is a symlink or non-regular file"
                        )));
                    }
                    Ok(true)
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
                Err(error) => Err(PersistenceError::Io(format!("stat blob failed: {error}"))),
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = sha256;
            Err(PersistenceError::UnsupportedFilesystem(
                "BlobStore unsupported on this platform".into(),
            ))
        }
    }

    fn create_staging_temp(&self, temp_name: &str) -> Result<File, PersistenceError> {
        #[cfg(unix)]
        {
            let staging = crate::fs::unix::UnixStableDirectory::open(&self.inner.staging_dir)?;
            staging.create_exclusive_temp(temp_name, 0o600)
        }
        #[cfg(windows)]
        {
            use std::fs::OpenOptions;
            use std::os::windows::fs::OpenOptionsExt;

            OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .custom_flags(0x0020_0000)
                .open(self.inner.staging_dir.join(temp_name))
                .map_err(|error| {
                    PersistenceError::Io(format!("create staging temp failed: {error}"))
                })
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = temp_name;
            Err(PersistenceError::UnsupportedFilesystem(
                "BlobStore unsupported on this platform".into(),
            ))
        }
    }

    fn unlink_staging_temp(&self, temp_name: &str) -> Result<(), PersistenceError> {
        #[cfg(unix)]
        {
            let staging = crate::fs::unix::UnixStableDirectory::open(&self.inner.staging_dir)?;
            match staging.unlink_at(temp_name, false) {
                Ok(()) | Err(PersistenceError::NotFound) => Ok(()),
                Err(other) => Err(other),
            }
        }
        #[cfg(windows)]
        {
            match std::fs::remove_file(self.inner.staging_dir.join(temp_name)) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(error) => Err(PersistenceError::Io(format!(
                    "unlink staging temp failed: {error}"
                ))),
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = temp_name;
            Ok(())
        }
    }

    fn rename_stage_to_blob_no_replace(
        &self,
        temp_name: &str,
        sha256: &str,
    ) -> Result<(), PersistenceError> {
        #[cfg(unix)]
        {
            let staging = crate::fs::unix::UnixStableDirectory::open(&self.inner.staging_dir)?;
            let blobs = crate::fs::unix::UnixStableDirectory::open(&self.inner.blobs_dir)?;
            staging.rename_no_replace_at(temp_name, &blobs, sha256)
        }
        #[cfg(windows)]
        {
            use std::ffi::OsStr;

            let staging = crate::fs::CorpusDirectory::open(&self.inner.staging_dir)
                .map_err(|error| PersistenceError::Io(error.to_string()))?;
            let blobs = crate::fs::CorpusDirectory::open(&self.inner.blobs_dir)
                .map_err(|error| PersistenceError::Io(error.to_string()))?;
            match crate::fs::rename_no_replace(
                &staging,
                OsStr::new(temp_name),
                &blobs,
                OsStr::new(sha256),
            ) {
                Ok(()) => Ok(()),
                Err(error) => {
                    if self.inner.blobs_dir.join(sha256).exists() {
                        Err(PersistenceError::AlreadyExists(format!(
                            "blob {sha256} already exists"
                        )))
                    } else {
                        Err(PersistenceError::Io(format!(
                            "rename staged blob failed: {error}"
                        )))
                    }
                }
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (temp_name, sha256);
            Err(PersistenceError::UnsupportedFilesystem(
                "BlobStore unsupported on this platform".into(),
            ))
        }
    }

    fn sync_blobs_dir(&self) -> Result<(), PersistenceError> {
        crate::fs::sync_directory(&self.inner.blobs_dir)
            .map_err(|error| PersistenceError::WriteIndeterminate(error.to_string()))
    }

    fn open_blob_file_nofollow(
        &self,
        sha256: &str,
        max_bytes: u64,
    ) -> Result<File, PersistenceError> {
        #[cfg(unix)]
        {
            let dir = crate::fs::unix::UnixStableDirectory::open(&self.inner.blobs_dir)?;
            dir.open_regular_nofollow(sha256, Some(max_bytes))
        }
        #[cfg(windows)]
        {
            use std::fs::OpenOptions;
            use std::os::windows::fs::OpenOptionsExt;

            let path = self.inner.blobs_dir.join(sha256);
            let meta = std::fs::symlink_metadata(&path).map_err(|error| {
                if error.kind() == std::io::ErrorKind::NotFound {
                    PersistenceError::NotFound
                } else {
                    PersistenceError::Io(format!("stat blob failed: {error}"))
                }
            })?;
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(PersistenceError::Integrity(format!(
                    "blob {sha256} is a symlink or non-regular file"
                )));
            }
            if meta.len() > max_bytes {
                return Err(PersistenceError::LimitExceeded(format!(
                    "blob {sha256} size {} exceeds limit {max_bytes}",
                    meta.len()
                )));
            }
            OpenOptions::new()
                .read(true)
                .custom_flags(0x0020_0000)
                .open(&path)
                .map_err(|error| PersistenceError::Io(format!("open blob failed: {error}")))
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (sha256, max_bytes);
            Err(PersistenceError::UnsupportedFilesystem(
                "BlobStore unsupported on this platform".into(),
            ))
        }
    }
}

#[cfg(unix)]
fn ensure_child_dir_unix(
    parent: &crate::fs::unix::UnixStableDirectory,
    name: &str,
) -> Result<crate::fs::unix::UnixStableDirectory, PersistenceError> {
    match parent.open_child_dir(name) {
        Ok(dir) => Ok(dir),
        Err(PersistenceError::NotFound) => parent.create_dir_private(name),
        Err(other) => Err(other),
    }
}

fn scan_existing_blobs(
    blobs_dir: &Path,
    config: &BlobStoreConfig,
) -> Result<BlobQuotaState, PersistenceError> {
    let mut state = BlobQuotaState::default();

    #[cfg(unix)]
    {
        let dir = crate::fs::unix::UnixStableDirectory::open(blobs_dir)?;
        let entries = dir.read_dir_entries()?;
        for name in entries {
            if !alfars_core::ids::is_valid_sha256_hex(&name) {
                return Err(PersistenceError::Integrity(format!(
                    "foreign entry {name:?} in blobs/sha256"
                )));
            }
            let meta = dir.stat_nofollow(&name)?;
            let size = meta.size_u64();
            if meta.is_symlink || !meta.is_file || meta.nlink != 1 || size == 0 {
                return Err(PersistenceError::Integrity(format!(
                    "invalid blob entry {name:?} in blobs/sha256"
                )));
            }
            if size > config.max_blob_bytes {
                return Err(PersistenceError::LimitExceeded(format!(
                    "existing blob {name} length {size} exceeds max_blob_bytes {}",
                    config.max_blob_bytes
                )));
            }
            state.blob_count = state.blob_count.checked_add(1).ok_or_else(|| {
                PersistenceError::LimitExceeded("existing blob count overflow".into())
            })?;
            state.total_bytes = state.total_bytes.checked_add(size).ok_or_else(|| {
                PersistenceError::LimitExceeded("existing blob total bytes overflow".into())
            })?;
        }
    }

    #[cfg(windows)]
    {
        for item in std::fs::read_dir(blobs_dir)
            .map_err(|error| PersistenceError::Io(format!("scan blobs/sha256 failed: {error}")))?
        {
            let item = item.map_err(|error| {
                PersistenceError::Io(format!("scan blob entry failed: {error}"))
            })?;
            let name = item
                .file_name()
                .to_str()
                .map(ToOwned::to_owned)
                .ok_or_else(|| {
                    PersistenceError::Integrity("non-UTF-8 entry in blobs/sha256".into())
                })?;
            if !alfars_core::ids::is_valid_sha256_hex(&name) {
                return Err(PersistenceError::Integrity(format!(
                    "foreign entry {name:?} in blobs/sha256"
                )));
            }
            let meta = std::fs::symlink_metadata(item.path())
                .map_err(|error| PersistenceError::Io(format!("stat blob failed: {error}")))?;
            if meta.file_type().is_symlink() || !meta.is_file() || meta.len() == 0 {
                return Err(PersistenceError::Integrity(format!(
                    "invalid blob entry {name:?} in blobs/sha256"
                )));
            }
            if meta.len() > config.max_blob_bytes {
                return Err(PersistenceError::LimitExceeded(format!(
                    "existing blob {name} length {} exceeds max_blob_bytes {}",
                    meta.len(),
                    config.max_blob_bytes
                )));
            }
            state.blob_count = state.blob_count.checked_add(1).ok_or_else(|| {
                PersistenceError::LimitExceeded("existing blob count overflow".into())
            })?;
            state.total_bytes = state.total_bytes.checked_add(meta.len()).ok_or_else(|| {
                PersistenceError::LimitExceeded("existing blob total bytes overflow".into())
            })?;
        }
    }

    if state.blob_count > config.max_blob_count {
        return Err(PersistenceError::LimitExceeded(format!(
            "existing blob count {} exceeds max_blob_count {}",
            state.blob_count, config.max_blob_count
        )));
    }
    if state.total_bytes > config.max_total_bytes {
        return Err(PersistenceError::LimitExceeded(format!(
            "existing blob total bytes {} exceeds max_total_bytes {}",
            state.total_bytes, config.max_total_bytes
        )));
    }
    Ok(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config(root: PathBuf) -> BlobStoreConfig {
        BlobStoreConfig {
            root,
            max_blob_bytes: 1024 * 1024,
            max_total_bytes: 4 * 1024 * 1024,
            max_blob_count: 16,
            buffer_bytes: 8 * 1024,
            max_task_allocation_bytes: 1024 * 1024,
        }
    }

    #[test]
    fn blob_store_stage_publish_idempotency_verify_and_quotas() {
        let tmp = tempfile::tempdir().unwrap();
        let store = BlobStore::open(&test_config(tmp.path().to_path_buf())).unwrap();

        let outcome1 = store.put_bytes(b"hello-cas-world").unwrap();
        let desc1 = match outcome1 {
            BlobPublishOutcome::Published(d) => d,
            BlobPublishOutcome::AlreadyExists(_) => panic!("expected Published"),
        };
        assert_eq!(desc1.byte_len, 15);
        assert_eq!(store.stats().unwrap(), (1, 15));
        assert!(store.contains(&desc1.sha256).unwrap());

        // Idempotent republish returns AlreadyExists without double-counting quota.
        let outcome2 = store.put_bytes(b"hello-cas-world").unwrap();
        assert_eq!(outcome2, BlobPublishOutcome::AlreadyExists(desc1.clone()));
        assert_eq!(store.stats().unwrap(), (1, 15));

        // Verified open and read roundtrip.
        let read_back = store.read_verified(&desc1.sha256, 1024).unwrap();
        assert_eq!(read_back, b"hello-cas-world");

        // Dropping an unpublished StagedBlob cleans up its staging temp file.
        let mut cursor = Cursor::new(b"uncommitted-draft");
        let staged = store.stage(None, &mut cursor).unwrap();
        assert_eq!(
            std::fs::read_dir(tmp.path().join("staging"))
                .unwrap()
                .count(),
            1
        );
        drop(staged);
        assert_eq!(
            std::fs::read_dir(tmp.path().join("staging"))
                .unwrap()
                .count(),
            0
        );

        // Empty payload rejected.
        assert!(matches!(
            store.put_bytes(b""),
            Err(PersistenceError::Integrity(_))
        ));

        // Bit-flip corruption on disk detected fail-closed by read_verified.
        let blob_path = tmp.path().join("blobs/sha256").join(&desc1.sha256);
        std::fs::write(&blob_path, b"HELLO-cas-world").unwrap();
        assert!(matches!(
            store.read_verified(&desc1.sha256, 1024),
            Err(PersistenceError::Integrity(_))
        ));
    }

    #[test]
    fn blob_store_quota_enforcement() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = test_config(tmp.path().to_path_buf());
        cfg.max_blob_count = 2;
        cfg.max_blob_bytes = 32;
        cfg.max_total_bytes = 40;
        let store = BlobStore::open(&cfg).unwrap();

        store.put_bytes(&[1u8; 25]).unwrap();
        // Second blob exceeds max_total_bytes (25 + 20 = 45 > 40).
        assert!(matches!(
            store.put_bytes(&[2u8; 20]),
            Err(PersistenceError::LimitExceeded(_))
        ));
        store.put_bytes(&[2u8; 10]).unwrap();
        // Third blob exceeds max_blob_count (3 > 2).
        assert!(matches!(
            store.put_bytes(&[3u8; 4]),
            Err(PersistenceError::LimitExceeded(_))
        ));
        assert_eq!(store.stats().unwrap(), (2, 35));
    }

    #[test]
    fn blob_store_sweep_unreferenced_reclaims_only_unreachable_and_spares_staging() {
        let tmp = tempfile::tempdir().unwrap();
        let store = BlobStore::open(&test_config(tmp.path().to_path_buf())).unwrap();

        let BlobPublishOutcome::Published(keep_a) = store.put_bytes(b"keep-alpha").unwrap() else {
            panic!("expected published");
        };
        let BlobPublishOutcome::Published(drop_b) = store.put_bytes(b"drop-beta-12345").unwrap()
        else {
            panic!("expected published");
        };
        let BlobPublishOutcome::Published(drop_c) = store.put_bytes(b"drop-gamma").unwrap() else {
            panic!("expected published");
        };

        // Stage an active in-flight blob in staging/ while sweep runs.
        let mut live_reader = Cursor::new(b"in-flight-staged-blob");
        let in_flight = store.stage(None, &mut live_reader).unwrap();
        assert_eq!(store.staging_entry_count().unwrap(), 1);
        assert_eq!(
            std::fs::read_dir(tmp.path().join("staging"))
                .unwrap()
                .count(),
            1
        );

        let mut reachable = HashSet::new();
        reachable.insert(keep_a.sha256.clone());
        // Include a non-existent digest to ensure idempotency.
        reachable.insert("0".repeat(64));

        let report = store.sweep_unreferenced(&reachable).unwrap();
        assert_eq!(
            report,
            BlobSweepReport {
                scanned: 3,
                kept: 1,
                deleted: 2,
                reclaimed_bytes: drop_b.byte_len + drop_c.byte_len,
            }
        );
        assert_eq!(store.stats().unwrap(), (1, keep_a.byte_len));
        assert!(store.contains(&keep_a.sha256).unwrap());
        assert!(!store.contains(&drop_b.sha256).unwrap());
        assert!(!store.contains(&drop_c.sha256).unwrap());

        // In-flight staged blob in staging/ was untouched and publishes cleanly!
        let published = in_flight.publish().unwrap();
        assert!(matches!(published, BlobPublishOutcome::Published(_)));
        assert_eq!(store.stats().unwrap().0, 2);
        assert_eq!(store.staging_entry_count().unwrap(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn blob_store_sweep_aborts_before_unlink_on_symlink_or_foreign_entry() {
        use std::os::unix::fs::symlink;

        let tmp = tempfile::tempdir().unwrap();
        let store = BlobStore::open(&test_config(tmp.path().to_path_buf())).unwrap();

        let BlobPublishOutcome::Published(b1) = store.put_bytes(b"real-blob").unwrap() else {
            panic!("expected published");
        };

        // Plant a symlink named like a valid 64-hex digest inside blobs/sha256/.
        let fake_digest = "f".repeat(64);
        let blob_path = tmp.path().join("blobs/sha256").join(&b1.sha256);
        let sym_path = tmp.path().join("blobs/sha256").join(&fake_digest);
        symlink(&blob_path, &sym_path).unwrap();

        let empty_reachable = HashSet::new();
        assert!(matches!(
            store.sweep_unreferenced(&empty_reachable),
            Err(PersistenceError::Integrity(_))
        ));
        // Zero blobs deleted because Phase 1 aborted before any unlink!
        assert!(store.contains(&b1.sha256).unwrap());
        std::fs::remove_file(&sym_path).unwrap();
    }
}
