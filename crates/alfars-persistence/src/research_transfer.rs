//! Content-addressed transfer storage for distributed research tasks.
//!
//! This store owns opaque bytes only. Data/Mine/Lab semantics never enter the
//! persistence layer.

use std::fmt;
use std::fs::File;
#[cfg(not(windows))]
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
#[cfg(windows)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::PersistenceError;

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(1);

fn integrity(detail: impl Into<String>) -> PersistenceError {
    PersistenceError::TransferIntegrity(detail.into())
}

fn limit(stage: impl Into<String>, requested: u64, maximum: u64) -> PersistenceError {
    PersistenceError::TransferLimit {
        stage: stage.into(),
        requested,
        limit: maximum,
    }
}

fn io_error(stage: &str, error: std::io::Error) -> PersistenceError {
    integrity(format!("{stage}: {error}"))
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn hash_reader<R: Read>(
    reader: &mut R,
    buffer: &mut [u8],
    declared_len: u64,
    writer: &mut File,
) -> Result<(u64, String), PersistenceError> {
    let mut digest = Sha256::new();
    let mut observed = 0u64;
    loop {
        let count = reader
            .read(buffer)
            .map_err(|error| io_error("transfer read failed", error))?;
        if count == 0 {
            break;
        }
        observed = observed
            .checked_add(
                u64::try_from(count)
                    .map_err(|_| limit("transfer observed bytes", u64::MAX, declared_len))?,
            )
            .ok_or_else(|| limit("transfer observed bytes", u64::MAX, declared_len))?;
        if observed > declared_len {
            return Err(integrity("transfer reader exceeds declared length"));
        }
        writer
            .write_all(&buffer[..count])
            .map_err(|error| io_error("transfer temp write failed", error))?;
        digest.update(&buffer[..count]);
    }
    Ok((observed, format!("{:x}", digest.finalize())))
}

fn hash_file(file: &mut File, buffer_bytes: usize) -> Result<(u64, String), PersistenceError> {
    file.seek(SeekFrom::Start(0))
        .map_err(|error| io_error("transfer seek failed", error))?;
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(buffer_bytes).map_err(|_| {
        limit(
            "transfer hash buffer",
            buffer_bytes as u64,
            buffer_bytes as u64,
        )
    })?;
    buffer.resize(buffer_bytes, 0);
    let mut digest = Sha256::new();
    let mut observed = 0u64;
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(|error| io_error("transfer hash read failed", error))?;
        if count == 0 {
            break;
        }
        observed = observed
            .checked_add(count as u64)
            .ok_or_else(|| integrity("transfer hash byte count overflow"))?;
        digest.update(&buffer[..count]);
    }
    Ok((observed, format!("{:x}", digest.finalize())))
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ResearchCoordinatorAuthorityId(String);

impl ResearchCoordinatorAuthorityId {
    pub fn parse(value: impl Into<String>) -> Result<Self, PersistenceError> {
        let value = value.into();
        if !valid_sha256(&value) {
            return Err(integrity("authority id must be lowercase SHA-256"));
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ResearchCoordinatorAuthorityId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ResearchCoordinatorJournalId(String);

impl ResearchCoordinatorJournalId {
    pub fn parse(value: impl Into<String>) -> Result<Self, PersistenceError> {
        let value = value.into();
        if !valid_sha256(&value) {
            return Err(integrity("journal id must be lowercase SHA-256"));
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ResearchCoordinatorJournalId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

#[cfg(target_os = "linux")]
fn path_identity_bytes(path: &Path) -> Vec<u8> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        path.as_os_str().as_bytes().to_vec()
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        path.as_os_str()
            .encode_wide()
            .flat_map(u16::to_le_bytes)
            .collect()
    }
    #[cfg(not(any(unix, windows)))]
    {
        path.to_string_lossy().as_bytes().to_vec()
    }
}

fn identity_digest(domain: &[u8], fields: &[&[u8]]) -> String {
    let mut digest = Sha256::new();
    digest.update(domain);
    digest.update((fields.len() as u64).to_be_bytes());
    for field in fields {
        digest.update((field.len() as u64).to_be_bytes());
        digest.update(field);
    }
    format!("{:x}", digest.finalize())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchTransferMediaType {
    DataSnapshotManifest,
    DataSnapshotMember,
    MineDiscoveryPayload,
    MineDiscoveryCheckpoint,
    MineDiscoveryResult,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResearchTransferStoreConfig {
    pub root: PathBuf,
    pub max_blob_bytes: u64,
    pub max_total_bytes: u64,
    pub max_blob_count: usize,
    pub buffer_bytes: usize,
    pub max_task_allocation_bytes: usize,
}

impl ResearchTransferStoreConfig {
    pub fn validate(&self) -> Result<(), PersistenceError> {
        if !self.root.is_absolute()
            || self
                .root
                .components()
                .any(|component| matches!(component, Component::ParentDir))
            || self.max_blob_bytes == 0
            || self.max_total_bytes < self.max_blob_bytes
            || self.max_blob_count == 0
            || !(4096..=1_048_576).contains(&self.buffer_bytes)
            || self.max_task_allocation_bytes < self.buffer_bytes
        {
            return Err(PersistenceError::InvalidResearchConfig(
                "invalid research transfer declaration".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchTransferBlobDescriptor {
    pub format_version: u16,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub sha256: String,
    pub byte_len: u64,
    pub media_type: ResearchTransferMediaType,
}

impl ResearchTransferBlobDescriptor {
    pub fn validate(&self, maximum: u64) -> Result<(), PersistenceError> {
        if self.format_version != 1 || !valid_sha256(&self.sha256) || self.byte_len == 0 {
            return Err(integrity("invalid research transfer descriptor"));
        }
        if self.byte_len > maximum {
            return Err(limit("transfer blob bytes", self.byte_len, maximum));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchCoordinatorAuthorityBinding {
    pub format_version: u16,
    pub authority_id: ResearchCoordinatorAuthorityId,
    pub journal_id: ResearchCoordinatorJournalId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub journal_schema: String,
    pub warehouse_format_version: u16,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub warehouse_research_namespace: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub warehouse_root_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub transfer_root_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub credential_set_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub worker_policy_fingerprint: String,
}

#[cfg(target_os = "linux")]
pub struct ResearchCoordinatorAuthorityBindingInput<'a> {
    pub journal_root: &'a Path,
    pub journal_schema: &'a str,
    pub warehouse_format_version: u16,
    pub warehouse_research_namespace: &'a str,
    pub warehouse_root: &'a Path,
    pub transfer_root: &'a Path,
    pub credential_set_fingerprint: String,
    pub worker_policy_fingerprint: String,
}

impl ResearchCoordinatorAuthorityBinding {
    #[cfg(target_os = "linux")]
    pub fn new(
        input: ResearchCoordinatorAuthorityBindingInput<'_>,
    ) -> Result<Self, PersistenceError> {
        let journal_root = path_identity_bytes(input.journal_root);
        let warehouse_root = path_identity_bytes(input.warehouse_root);
        let transfer_root = path_identity_bytes(input.transfer_root);
        let journal_id = ResearchCoordinatorJournalId::parse(identity_digest(
            b"alfars.research-coordinator-journal-v1\0",
            &[&journal_root, input.journal_schema.as_bytes()],
        ))?;
        let warehouse_root_fingerprint = identity_digest(
            b"alfars.research-coordinator-warehouse-root-v1\0",
            &[
                &warehouse_root,
                &input.warehouse_format_version.to_be_bytes(),
                input.warehouse_research_namespace.as_bytes(),
            ],
        );
        let transfer_root_fingerprint = identity_digest(
            b"alfars.research-coordinator-transfer-root-v1\0",
            &[&transfer_root],
        );
        let authority_id = ResearchCoordinatorAuthorityId::parse(identity_digest(
            b"alfars.research-coordinator-authority-v1\0",
            &[
                journal_id.as_str().as_bytes(),
                input.journal_schema.as_bytes(),
                &input.warehouse_format_version.to_be_bytes(),
                input.warehouse_research_namespace.as_bytes(),
                warehouse_root_fingerprint.as_bytes(),
                transfer_root_fingerprint.as_bytes(),
                input.credential_set_fingerprint.as_bytes(),
                input.worker_policy_fingerprint.as_bytes(),
            ],
        ))?;
        let binding = Self {
            format_version: 1,
            authority_id,
            journal_id,
            journal_schema: input.journal_schema.to_owned(),
            warehouse_format_version: input.warehouse_format_version,
            warehouse_research_namespace: input.warehouse_research_namespace.to_owned(),
            warehouse_root_fingerprint,
            transfer_root_fingerprint,
            credential_set_fingerprint: input.credential_set_fingerprint,
            worker_policy_fingerprint: input.worker_policy_fingerprint,
        };
        binding.validate()?;
        Ok(binding)
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != 1
            || self.journal_schema.is_empty()
            || self.warehouse_research_namespace.is_empty()
            || !valid_sha256(&self.warehouse_root_fingerprint)
            || !valid_sha256(&self.transfer_root_fingerprint)
            || !valid_sha256(&self.credential_set_fingerprint)
            || !valid_sha256(&self.worker_policy_fingerprint)
        {
            return Err(PersistenceError::AuthorityBindingMismatch(
                "invalid authority binding fields".into(),
            ));
        }
        let expected = identity_digest(
            b"alfars.research-coordinator-authority-v1\0",
            &[
                self.journal_id.as_str().as_bytes(),
                self.journal_schema.as_bytes(),
                &self.warehouse_format_version.to_be_bytes(),
                self.warehouse_research_namespace.as_bytes(),
                self.warehouse_root_fingerprint.as_bytes(),
                self.transfer_root_fingerprint.as_bytes(),
                self.credential_set_fingerprint.as_bytes(),
                self.worker_policy_fingerprint.as_bytes(),
            ],
        );
        if self.authority_id.as_str() != expected {
            return Err(PersistenceError::AuthorityBindingMismatch(
                "authority id does not match its binding".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct TransferState {
    blob_count: usize,
    total_bytes: u64,
}

struct TransferInner {
    config: ResearchTransferStoreConfig,
    blob_dir: PathBuf,
    state: Mutex<TransferState>,
    #[cfg(windows)]
    windows_cache: super::windows_worker_fs::WindowsCacheContext,
    #[cfg(windows)]
    windows_poisoned: AtomicBool,
}

#[derive(Clone)]
pub struct ResearchTransferStore {
    inner: Arc<TransferInner>,
}

pub struct ResearchTransferStagedBlob {
    store: ResearchTransferStore,
    descriptor: ResearchTransferBlobDescriptor,
    temp_name: Option<String>,
    temp_path: Option<PathBuf>,
}

impl Drop for ResearchTransferStagedBlob {
    fn drop(&mut self) {
        if let Some(path) = self.temp_path.take() {
            #[cfg(not(windows))]
            let _ = std::fs::remove_file(path);
            #[cfg(windows)]
            if self.store.inner.windows_cache.remove_file(&path).is_err() {
                self.store
                    .inner
                    .windows_poisoned
                    .store(true, Ordering::Release);
            }
        }
    }
}

impl ResearchTransferStagedBlob {
    #[cfg(any(windows, test, not(unix)))]
    fn remove_raced_temp(&self, temp_path: &Path) -> Result<(), PersistenceError> {
        #[cfg(not(windows))]
        std::fs::remove_file(temp_path)
            .map_err(|error| io_error("transfer temp cleanup failed", error))?;
        #[cfg(windows)]
        self.store.windows_remove_temp(temp_path)?;
        Ok(())
    }

    #[cfg(any(windows, test, not(unix)))]
    fn validate_raced_existing(
        &self,
        mut existing: File,
    ) -> Result<ResearchTransferBlobDescriptor, PersistenceError> {
        let (length, hash) = hash_file(&mut existing, self.store.inner.config.buffer_bytes)?;
        if length != self.descriptor.byte_len || hash != self.descriptor.sha256 {
            return Err(integrity("raced transfer blob differs"));
        }
        Ok(self.descriptor.clone())
    }

    #[cfg(any(windows, test, not(unix)))]
    fn finish_raced_publication(
        &mut self,
        temp_path: &Path,
        existing: File,
    ) -> Result<ResearchTransferBlobDescriptor, PersistenceError> {
        self.remove_raced_temp(temp_path)?;
        if self.temp_path.as_deref() == Some(temp_path) {
            self.temp_path = None;
            self.temp_name = None;
        }
        self.validate_raced_existing(existing)
    }

    #[cfg(not(unix))]
    fn finish_raced_publication_after_take(
        &self,
        temp_path: &Path,
        existing: File,
    ) -> Result<ResearchTransferBlobDescriptor, PersistenceError> {
        self.remove_raced_temp(temp_path)?;
        self.validate_raced_existing(existing)
    }

    #[cfg(any(all(not(unix), not(windows)), test))]
    fn attempt_non_unix_publication<R>(
        &mut self,
        temp_path: &Path,
        final_path: &Path,
        rename: R,
    ) -> Result<Option<ResearchTransferBlobDescriptor>, PersistenceError>
    where
        R: FnOnce(&Path, &Path) -> std::io::Result<()>,
    {
        if let Err(publication_error) = rename(temp_path, final_path) {
            return match File::open(final_path) {
                Ok(existing) => self.finish_raced_publication(temp_path, existing).map(Some),
                Err(validation_error) => {
                    std::fs::remove_file(temp_path)
                        .map_err(|error| io_error("transfer temp cleanup failed", error))?;
                    Err(integrity(format!(
                        "transfer publication failed: {publication_error}; destination validation open failed: {validation_error}"
                    )))
                }
            };
        }
        Ok(None)
    }

    pub fn publish(mut self) -> Result<ResearchTransferBlobDescriptor, PersistenceError> {
        #[cfg(windows)]
        self.store.ensure_windows_not_poisoned()?;
        let final_path = self.store.inner.blob_dir.join(&self.descriptor.sha256);
        if self.temp_path.is_none() {
            #[cfg(not(windows))]
            let mut existing = File::open(&final_path)
                .map_err(|error| io_error("existing transfer blob open failed", error))?;
            #[cfg(windows)]
            let mut existing = self
                .store
                .open_required_member(&final_path, "existing transfer blob open failed")?;
            let (length, sha256) = hash_file(&mut existing, self.store.inner.config.buffer_bytes)?;
            if length == self.descriptor.byte_len && sha256 == self.descriptor.sha256 {
                return Ok(self.descriptor.clone());
            }
            return Err(integrity("existing transfer digest has different bytes"));
        }
        #[cfg(windows)]
        let staged_temp_path = self.temp_path.clone().expect("staged temp path");
        let mut state = self
            .store
            .inner
            .state
            .lock()
            .map_err(|_| integrity("transfer state mutex poisoned"))?;
        #[cfg(windows)]
        match self
            .store
            .try_open_member(&final_path, "raced transfer blob open failed")?
        {
            Some(existing) => {
                drop(state);
                return self.finish_raced_publication(&staged_temp_path, existing);
            }
            None => {}
        }
        let prospective_count = state.blob_count.checked_add(1).ok_or_else(|| {
            limit(
                "transfer blob count",
                u64::MAX,
                self.store.inner.config.max_blob_count as u64,
            )
        })?;
        let prospective_bytes = state
            .total_bytes
            .checked_add(self.descriptor.byte_len)
            .ok_or_else(|| {
                limit(
                    "transfer total bytes",
                    u64::MAX,
                    self.store.inner.config.max_total_bytes,
                )
            })?;
        if prospective_count > self.store.inner.config.max_blob_count {
            return Err(limit(
                "transfer blob count",
                prospective_count as u64,
                self.store.inner.config.max_blob_count as u64,
            ));
        }
        if prospective_bytes > self.store.inner.config.max_total_bytes {
            return Err(limit(
                "transfer total bytes",
                prospective_bytes,
                self.store.inner.config.max_total_bytes,
            ));
        }
        let temp_name = self.temp_name.take().expect("staged temp name");
        let temp_path = self.temp_path.take().expect("staged temp path");
        #[cfg(unix)]
        {
            let parent = File::open(&self.store.inner.blob_dir)
                .map_err(|error| io_error("transfer parent open failed", error))?;
            match rustix::fs::renameat_with(
                &parent,
                Path::new(&temp_name),
                &parent,
                Path::new(&self.descriptor.sha256),
                rustix::fs::RenameFlags::NOREPLACE,
            ) {
                Ok(()) => rustix::fs::fsync(&parent)
                    .map_err(|error| integrity(format!("transfer parent fsync failed: {error}")))?,
                Err(error) if error == rustix::io::Errno::EXIST => {
                    std::fs::remove_file(&temp_path)
                        .map_err(|error| io_error("transfer temp cleanup failed", error))?;
                    let mut existing = File::open(&final_path)
                        .map_err(|error| io_error("raced transfer blob open failed", error))?;
                    let (length, hash) =
                        hash_file(&mut existing, self.store.inner.config.buffer_bytes)?;
                    if length != self.descriptor.byte_len || hash != self.descriptor.sha256 {
                        return Err(integrity("raced transfer blob differs"));
                    }
                    return Ok(self.descriptor.clone());
                }
                Err(error) => {
                    let _ = std::fs::remove_file(&temp_path);
                    return Err(integrity(format!("transfer publication failed: {error}")));
                }
            }
        }
        #[cfg(windows)]
        {
            drop(temp_name);
            match self
                .store
                .try_open_member(&final_path, "raced transfer blob open failed")
            {
                Ok(Some(existing)) => {
                    return self.finish_raced_publication_after_take(&temp_path, existing);
                }
                Ok(None) => {}
                Err(validation_error) => {
                    return Err(self
                        .store
                        .windows_fail_after_temp_cleanup(&temp_path, validation_error));
                }
            }
            if let Err(publication_error) = self
                .store
                .inner
                .windows_cache
                .publish_no_replace(&temp_path, &final_path)
            {
                let primary = integrity(format!(
                    "Windows transfer publication failed: {publication_error}"
                ));
                if publication_error.final_may_be_visible() {
                    return Err(self
                        .store
                        .windows_reject_published_final(&final_path, primary));
                }
                match self
                    .store
                    .try_open_member(&final_path, "raced transfer blob open failed")
                {
                    Ok(Some(existing)) => {
                        return self.finish_raced_publication_after_take(&temp_path, existing);
                    }
                    Ok(None) => {}
                    Err(validation_error) => {
                        return Err(self.store.windows_fail_after_temp_cleanup(
                            &temp_path,
                            integrity(format!("{primary}; {validation_error}")),
                        ));
                    }
                }
                return Err(self
                    .store
                    .windows_fail_after_temp_cleanup(&temp_path, primary));
            }
        }
        #[cfg(all(not(unix), not(windows)))]
        {
            drop(temp_name);
            match File::open(&final_path) {
                Ok(existing) => {
                    return self.finish_raced_publication_after_take(&temp_path, existing);
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    std::fs::remove_file(&temp_path)
                        .map_err(|error| io_error("transfer temp cleanup failed", error))?;
                    return Err(io_error("raced transfer blob open failed", error));
                }
            }
            if let Some(descriptor) =
                self.attempt_non_unix_publication(&temp_path, &final_path, std::fs::rename)?
            {
                return Ok(descriptor);
            }
        }
        #[cfg(windows)]
        let published_guard = {
            let mut reopened = match self
                .store
                .open_required_member(&final_path, "published transfer reopen failed")
            {
                Ok(reopened) => reopened,
                Err(error) => {
                    return Err(self
                        .store
                        .windows_reject_published_final(&final_path, error));
                }
            };
            match hash_file(&mut reopened, self.store.inner.config.buffer_bytes) {
                Ok((length, hash))
                    if length == self.descriptor.byte_len && hash == self.descriptor.sha256 =>
                {
                    reopened
                }
                Ok(_) => {
                    drop(reopened);
                    return Err(self.store.windows_reject_published_final(
                        &final_path,
                        integrity("published transfer blob failed revalidation"),
                    ));
                }
                Err(error) => {
                    drop(reopened);
                    return Err(self
                        .store
                        .windows_reject_published_final(&final_path, error));
                }
            }
        };
        #[cfg(not(windows))]
        {
            let mut reopened = File::open(&final_path)
                .map_err(|error| io_error("published transfer reopen failed", error))?;
            let (length, hash) = hash_file(&mut reopened, self.store.inner.config.buffer_bytes)?;
            if length != self.descriptor.byte_len || hash != self.descriptor.sha256 {
                return Err(integrity("published transfer blob failed revalidation"));
            }
        }
        state.blob_count = prospective_count;
        state.total_bytes = prospective_bytes;
        #[cfg(windows)]
        drop(published_guard);
        Ok(self.descriptor.clone())
    }
}

#[cfg(not(windows))]
fn ensure_root(root: &Path) -> Result<(), PersistenceError> {
    let metadata = std::fs::symlink_metadata(root)
        .map_err(|error| io_error("transfer root metadata failed", error))?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err(PersistenceError::ResearchUnsupportedFilesystem(
            "transfer root must be a real directory".into(),
        ));
    }
    let canonical = root
        .canonicalize()
        .map_err(|error| io_error("transfer root canonicalization failed", error))?;
    if canonical != root {
        return Err(PersistenceError::ResearchUnsupportedFilesystem(
            "transfer root must already be normalized".into(),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if metadata.mode() & 0o777 != 0o700 {
            return Err(PersistenceError::ResearchUnsupportedFilesystem(
                "transfer root mode must be 0700".into(),
            ));
        }
    }
    Ok(())
}

#[cfg(not(windows))]
fn create_store_dir(path: &Path) -> Result<(), PersistenceError> {
    if !path.exists() {
        std::fs::create_dir(path)
            .map_err(|error| io_error("transfer directory creation failed", error))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))
                .map_err(|error| io_error("transfer directory chmod failed", error))?;
        }
    }
    let metadata = std::fs::symlink_metadata(path)
        .map_err(|error| io_error("transfer directory metadata failed", error))?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err(PersistenceError::ResearchUnsupportedFilesystem(
            "transfer layout member is not a real directory".into(),
        ));
    }
    Ok(())
}

impl ResearchTransferStore {
    #[cfg(windows)]
    fn ensure_windows_not_poisoned(&self) -> Result<(), PersistenceError> {
        if self.inner.windows_poisoned.load(Ordering::Acquire)
            || self.inner.windows_cache.cleanup_poisoned()
        {
            return Err(integrity(
                "Windows transfer cache is poisoned after an unconfirmed cleanup",
            ));
        }
        Ok(())
    }

    #[cfg(windows)]
    fn windows_remove_temp(&self, path: &Path) -> Result<(), PersistenceError> {
        self.inner.windows_cache.remove_file(path).map_err(|error| {
            self.inner.windows_poisoned.store(true, Ordering::Release);
            integrity(format!(
                "Windows transfer temp cleanup failed and poisoned the cache: {error}"
            ))
        })
    }

    #[cfg(windows)]
    fn windows_fail_after_temp_cleanup(
        &self,
        path: &Path,
        primary: PersistenceError,
    ) -> PersistenceError {
        match self.windows_remove_temp(path) {
            Ok(()) => primary,
            Err(cleanup) => integrity(format!("{primary}; {cleanup}")),
        }
    }

    #[cfg(windows)]
    fn windows_reject_published_final(
        &self,
        path: &Path,
        primary: PersistenceError,
    ) -> PersistenceError {
        match self.inner.windows_cache.remove_file(path) {
            Ok(()) => primary,
            Err(cleanup) => {
                self.inner.windows_poisoned.store(true, Ordering::Release);
                integrity(format!(
                    "{primary}; invalid published member cleanup failed and poisoned the cache: {cleanup}"
                ))
            }
        }
    }

    pub fn open(config: &ResearchTransferStoreConfig) -> Result<Self, PersistenceError> {
        config.validate()?;
        #[cfg(not(windows))]
        ensure_root(&config.root)?;
        #[cfg(windows)]
        let mut windows_cache =
            super::windows_worker_fs::WindowsCacheContext::open(&config.root)
                .map_err(|error| PersistenceError::ResearchUnsupportedFilesystem(error))?;
        let blobs = config.root.join("blobs");
        let blob_dir = blobs.join("sha256");
        #[cfg(not(windows))]
        {
            create_store_dir(&blobs)?;
            create_store_dir(&blob_dir)?;
        }
        #[cfg(windows)]
        {
            windows_cache
                .create_or_open_directory(&blobs)
                .map_err(PersistenceError::ResearchUnsupportedFilesystem)?;
            windows_cache
                .create_or_open_directory(&blob_dir)
                .map_err(PersistenceError::ResearchUnsupportedFilesystem)?;
        }
        let mut blob_count = 0usize;
        let mut total_bytes = 0u64;
        #[cfg(not(windows))]
        let entries = std::fs::read_dir(&blob_dir)
            .map_err(|error| io_error("transfer directory scan failed", error))?;
        #[cfg(windows)]
        let entries = windows_cache
            .read_directory(&blob_dir)
            .map_err(PersistenceError::ResearchUnsupportedFilesystem)?;
        for entry in entries {
            let entry = entry.map_err(|error| io_error("transfer entry read failed", error))?;
            let name = entry.file_name();
            let name = name
                .to_str()
                .ok_or_else(|| integrity("non-UTF8 transfer entry"))?;
            if name.starts_with(".blob.") && name.ends_with(".tmp") {
                #[cfg(windows)]
                {
                    let stale = windows_cache
                        .open_stale_temp(&entry.path())
                        .map_err(PersistenceError::ResearchUnsupportedFilesystem)?;
                    drop(stale);
                    windows_cache
                        .remove_file(&entry.path())
                        .map_err(PersistenceError::ResearchUnsupportedFilesystem)?;
                }
                #[cfg(not(windows))]
                std::fs::remove_file(entry.path())
                    .map_err(|error| io_error("stale transfer temp removal failed", error))?;
                continue;
            }
            if !valid_sha256(name) {
                return Err(integrity("foreign transfer-store entry"));
            }
            #[cfg(not(windows))]
            let metadata = entry
                .metadata()
                .map_err(|error| io_error("transfer entry metadata failed", error))?;
            #[cfg(windows)]
            let metadata = windows_cache
                .open_file(&entry.path())
                .map_err(PersistenceError::ResearchUnsupportedFilesystem)?
                .metadata()
                .map_err(|error| io_error("transfer entry metadata failed", error))?;
            if !metadata.is_file() || metadata.len() == 0 {
                return Err(integrity("transfer blob is not a nonempty regular file"));
            }
            blob_count = blob_count.checked_add(1).ok_or_else(|| {
                limit(
                    "transfer blob count",
                    u64::MAX,
                    config.max_blob_count as u64,
                )
            })?;
            total_bytes = total_bytes
                .checked_add(metadata.len())
                .ok_or_else(|| limit("transfer total bytes", u64::MAX, config.max_total_bytes))?;
        }
        if blob_count > config.max_blob_count {
            return Err(limit(
                "transfer blob count",
                blob_count as u64,
                config.max_blob_count as u64,
            ));
        }
        if total_bytes > config.max_total_bytes {
            return Err(limit(
                "transfer total bytes",
                total_bytes,
                config.max_total_bytes,
            ));
        }
        Ok(Self {
            inner: Arc::new(TransferInner {
                config: config.clone(),
                blob_dir,
                state: Mutex::new(TransferState {
                    blob_count,
                    total_bytes,
                }),
                #[cfg(windows)]
                windows_cache,
                #[cfg(windows)]
                windows_poisoned: AtomicBool::new(false),
            }),
        })
    }

    #[cfg(windows)]
    fn try_open_member(&self, path: &Path, _stage: &str) -> Result<Option<File>, PersistenceError> {
        self.inner
            .windows_cache
            .try_open_file(path)
            .map_err(PersistenceError::ResearchUnsupportedFilesystem)
    }

    #[cfg(windows)]
    fn open_required_member(&self, path: &Path, stage: &str) -> Result<File, PersistenceError> {
        self.try_open_member(path, stage)?
            .ok_or_else(|| io_error(stage, std::io::Error::from(std::io::ErrorKind::NotFound)))
    }

    #[cfg(target_os = "linux")]
    pub fn root(&self) -> &Path {
        &self.inner.config.root
    }

    pub fn admit<R: Read>(
        &self,
        descriptor: &ResearchTransferBlobDescriptor,
        reader: &mut R,
    ) -> Result<ResearchTransferBlobDescriptor, PersistenceError> {
        self.stage(descriptor, reader)?.publish()
    }

    pub fn stage<R: Read>(
        &self,
        descriptor: &ResearchTransferBlobDescriptor,
        reader: &mut R,
    ) -> Result<ResearchTransferStagedBlob, PersistenceError> {
        #[cfg(windows)]
        self.ensure_windows_not_poisoned()?;
        descriptor.validate(self.inner.config.max_blob_bytes)?;
        let final_path = self.inner.blob_dir.join(&descriptor.sha256);
        #[cfg(not(windows))]
        let existing = if final_path.exists() {
            Some(
                File::open(&final_path)
                    .map_err(|error| io_error("existing transfer blob open failed", error))?,
            )
        } else {
            None
        };
        #[cfg(windows)]
        let existing = self.try_open_member(&final_path, "existing transfer blob open failed")?;
        if let Some(mut existing) = existing {
            let (length, sha256) = hash_file(&mut existing, self.inner.config.buffer_bytes)?;
            if length == descriptor.byte_len && sha256 == descriptor.sha256 {
                return Ok(ResearchTransferStagedBlob {
                    store: self.clone(),
                    descriptor: descriptor.clone(),
                    temp_name: None,
                    temp_path: None,
                });
            }
            return Err(integrity("existing transfer digest has different bytes"));
        }
        let state = self
            .inner
            .state
            .lock()
            .map_err(|_| integrity("transfer state mutex poisoned"))?;
        let prospective_count = state.blob_count.checked_add(1).ok_or_else(|| {
            limit(
                "transfer blob count",
                u64::MAX,
                self.inner.config.max_blob_count as u64,
            )
        })?;
        let prospective_bytes = state
            .total_bytes
            .checked_add(descriptor.byte_len)
            .ok_or_else(|| {
                limit(
                    "transfer total bytes",
                    u64::MAX,
                    self.inner.config.max_total_bytes,
                )
            })?;
        if prospective_count > self.inner.config.max_blob_count {
            return Err(limit(
                "transfer blob count",
                prospective_count as u64,
                self.inner.config.max_blob_count as u64,
            ));
        }
        if prospective_bytes > self.inner.config.max_total_bytes {
            return Err(limit(
                "transfer total bytes",
                prospective_bytes,
                self.inner.config.max_total_bytes,
            ));
        }
        let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let temp_name = format!(".blob.{}.{}.tmp", std::process::id(), sequence);
        let temp_path = self.inner.blob_dir.join(&temp_name);
        #[cfg(not(windows))]
        let mut temp = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&temp_path)
            .map_err(|error| io_error("transfer temp creation failed", error))?;
        #[cfg(windows)]
        let mut temp = self
            .inner
            .windows_cache
            .create_temp(&temp_path)
            .map_err(PersistenceError::ResearchUnsupportedFilesystem)?;
        let mut buffer = Vec::new();
        if buffer
            .try_reserve_exact(self.inner.config.buffer_bytes)
            .is_err()
        {
            let error = limit(
                "transfer buffer bytes",
                self.inner.config.buffer_bytes as u64,
                self.inner.config.max_task_allocation_bytes as u64,
            );
            #[cfg(windows)]
            {
                drop(temp);
                return Err(self.windows_fail_after_temp_cleanup(&temp_path, error));
            }
            #[cfg(not(windows))]
            return Err(error);
        }
        buffer.resize(self.inner.config.buffer_bytes, 0);
        let write_result = hash_reader(reader, &mut buffer, descriptor.byte_len, &mut temp);
        let (observed, sha256) = match write_result {
            Ok(value) => value,
            Err(error) => {
                drop(temp);
                #[cfg(windows)]
                return Err(self.windows_fail_after_temp_cleanup(&temp_path, error));
                #[cfg(not(windows))]
                let _ = std::fs::remove_file(&temp_path);
                #[cfg(not(windows))]
                return Err(error);
            }
        };
        if observed != descriptor.byte_len || sha256 != descriptor.sha256 {
            drop(temp);
            let error = integrity("transfer length or SHA-256 mismatch");
            #[cfg(windows)]
            return Err(self.windows_fail_after_temp_cleanup(&temp_path, error));
            #[cfg(not(windows))]
            {
                let _ = std::fs::remove_file(&temp_path);
                return Err(error);
            }
        }
        #[cfg(not(windows))]
        temp.sync_all()
            .map_err(|error| io_error("transfer temp fsync failed", error))?;
        #[cfg(windows)]
        if let Err(error) = temp.sync_all() {
            drop(temp);
            let error = io_error("transfer temp FlushFileBuffers failed", error);
            return Err(self.windows_fail_after_temp_cleanup(&temp_path, error));
        }
        drop(temp);
        drop(state);
        Ok(ResearchTransferStagedBlob {
            store: self.clone(),
            descriptor: descriptor.clone(),
            temp_name: Some(temp_name),
            temp_path: Some(temp_path),
        })
    }

    pub fn open_blob(
        &self,
        descriptor: &ResearchTransferBlobDescriptor,
    ) -> Result<File, PersistenceError> {
        #[cfg(windows)]
        self.ensure_windows_not_poisoned()?;
        descriptor.validate(self.inner.config.max_blob_bytes)?;
        let path = self.inner.blob_dir.join(&descriptor.sha256);
        #[cfg(not(windows))]
        let mut file = File::open(path).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                PersistenceError::NotFound
            } else {
                io_error("transfer blob open failed", error)
            }
        })?;
        #[cfg(windows)]
        let mut file = self
            .try_open_member(&path, "transfer blob open failed")?
            .ok_or(PersistenceError::NotFound)?;
        let (length, hash) = hash_file(&mut file, self.inner.config.buffer_bytes)?;
        if length != descriptor.byte_len || hash != descriptor.sha256 {
            return Err(integrity("transfer blob failed descriptor validation"));
        }
        file.seek(SeekFrom::Start(0))
            .map_err(|error| io_error("transfer blob rewind failed", error))?;
        Ok(file)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(root.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        #[cfg(windows)]
        super::super::windows_worker_fs::secure_test_cache_root(root.path()).unwrap();
        root
    }

    fn admitted_root(root: &tempfile::TempDir) -> PathBuf {
        #[cfg(windows)]
        {
            root.path().to_path_buf()
        }
        #[cfg(not(windows))]
        {
            std::fs::canonicalize(root.path()).unwrap()
        }
    }

    #[test]
    fn distributed_mining_transfer_blob_atomic_deduplicated() {
        let root = root();
        let canonical_root = admitted_root(&root);
        let config = ResearchTransferStoreConfig {
            root: canonical_root,
            max_blob_bytes: 1024,
            max_total_bytes: 2048,
            max_blob_count: 2,
            buffer_bytes: 4096,
            max_task_allocation_bytes: 8192,
        };
        let store = ResearchTransferStore::open(&config).unwrap();
        let bytes = b"authentic-owner-bytes";
        let descriptor = ResearchTransferBlobDescriptor {
            format_version: 1,
            sha256: format!("{:x}", Sha256::digest(bytes)),
            byte_len: bytes.len() as u64,
            media_type: ResearchTransferMediaType::MineDiscoveryResult,
        };
        store.admit(&descriptor, &mut bytes.as_slice()).unwrap();
        store.admit(&descriptor, &mut bytes.as_slice()).unwrap();
        let mut reopened = Vec::new();
        store
            .open_blob(&descriptor)
            .unwrap()
            .read_to_end(&mut reopened)
            .unwrap();
        assert_eq!(reopened, bytes);
    }

    #[cfg(windows)]
    #[test]
    fn distributed_mining_transfer_blob_staged_race_deduplicated() {
        let root = root();
        let canonical_root = admitted_root(&root);
        let bytes = b"authentic-owner-bytes";
        let config = ResearchTransferStoreConfig {
            root: canonical_root,
            max_blob_bytes: bytes.len() as u64,
            max_total_bytes: bytes.len() as u64,
            max_blob_count: 1,
            buffer_bytes: 4096,
            max_task_allocation_bytes: 8192,
        };
        let store = ResearchTransferStore::open(&config).unwrap();
        let descriptor = ResearchTransferBlobDescriptor {
            format_version: 1,
            sha256: format!("{:x}", Sha256::digest(bytes)),
            byte_len: bytes.len() as u64,
            media_type: ResearchTransferMediaType::MineDiscoveryResult,
        };
        let first_staged = store.stage(&descriptor, &mut bytes.as_slice()).unwrap();
        let second_staged = store.stage(&descriptor, &mut bytes.as_slice()).unwrap();
        let publish_gate = Arc::new(std::sync::Barrier::new(3));
        let first_gate = Arc::clone(&publish_gate);
        let first = std::thread::spawn(move || {
            first_gate.wait();
            first_staged.publish()
        });
        let second_gate = Arc::clone(&publish_gate);
        let second = std::thread::spawn(move || {
            second_gate.wait();
            second_staged.publish()
        });

        publish_gate.wait();
        assert_eq!(first.join().unwrap().unwrap(), descriptor);
        assert_eq!(second.join().unwrap().unwrap(), descriptor);

        let entries = std::fs::read_dir(&store.inner.blob_dir)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].file_name(), descriptor.sha256.as_str());
        let mut reopened = Vec::new();
        store
            .open_blob(&descriptor)
            .unwrap()
            .read_to_end(&mut reopened)
            .unwrap();
        assert_eq!(reopened, bytes);
    }

    #[test]
    fn distributed_mining_transfer_non_unix_rename_race_exact_deduplicated() {
        let root = root();
        let canonical_root = admitted_root(&root);
        let config = ResearchTransferStoreConfig {
            root: canonical_root,
            max_blob_bytes: 1024,
            max_total_bytes: 2048,
            max_blob_count: 2,
            buffer_bytes: 4096,
            max_task_allocation_bytes: 8192,
        };
        let store = ResearchTransferStore::open(&config).unwrap();
        let bytes = b"authentic-owner-bytes";
        let descriptor = ResearchTransferBlobDescriptor {
            format_version: 1,
            sha256: format!("{:x}", Sha256::digest(bytes)),
            byte_len: bytes.len() as u64,
            media_type: ResearchTransferMediaType::MineDiscoveryResult,
        };
        let mut staged = store.stage(&descriptor, &mut bytes.as_slice()).unwrap();
        let temp_path = staged.temp_path.clone().unwrap();
        let final_path = store.inner.blob_dir.join(&descriptor.sha256);

        let result = staged
            .attempt_non_unix_publication(&temp_path, &final_path, |source, destination| {
                std::fs::copy(source, destination)?;
                Err(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    "injected raced destination",
                ))
            })
            .unwrap();

        assert_eq!(result, Some(descriptor));
        assert!(!temp_path.exists());
        assert_eq!(std::fs::read(final_path).unwrap(), bytes);
    }

    #[test]
    fn distributed_mining_transfer_non_unix_rename_race_different_rejected() {
        let root = root();
        let canonical_root = admitted_root(&root);
        let config = ResearchTransferStoreConfig {
            root: canonical_root,
            max_blob_bytes: 1024,
            max_total_bytes: 2048,
            max_blob_count: 2,
            buffer_bytes: 4096,
            max_task_allocation_bytes: 8192,
        };
        let store = ResearchTransferStore::open(&config).unwrap();
        let bytes = b"authentic-owner-bytes";
        let descriptor = ResearchTransferBlobDescriptor {
            format_version: 1,
            sha256: format!("{:x}", Sha256::digest(bytes)),
            byte_len: bytes.len() as u64,
            media_type: ResearchTransferMediaType::MineDiscoveryResult,
        };
        let mut staged = store.stage(&descriptor, &mut bytes.as_slice()).unwrap();
        let temp_path = staged.temp_path.clone().unwrap();
        let final_path = store.inner.blob_dir.join(&descriptor.sha256);
        let different = b"different-owner-bytes";

        let error = staged
            .attempt_non_unix_publication(&temp_path, &final_path, |source, destination| {
                assert_eq!(std::fs::read(source)?, bytes);
                let mut raced = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(destination)?;
                raced.write_all(different)?;
                raced.sync_all()?;
                Err(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    "injected raced destination",
                ))
            })
            .unwrap_err();

        assert_eq!(
            error,
            PersistenceError::TransferIntegrity("raced transfer blob differs".into())
        );
        assert!(!temp_path.exists());
        assert_eq!(std::fs::read(final_path).unwrap(), different);
    }

    #[cfg(windows)]
    #[test]
    fn distributed_mining_transfer_windows_collision_mismatch_rejects_and_cleans_temp() {
        let root = root();
        let bytes = b"authentic-owner-bytes";
        let config = ResearchTransferStoreConfig {
            root: admitted_root(&root),
            max_blob_bytes: 1024,
            max_total_bytes: 2048,
            max_blob_count: 2,
            buffer_bytes: 4096,
            max_task_allocation_bytes: 8192,
        };
        let store = ResearchTransferStore::open(&config).unwrap();
        let descriptor = ResearchTransferBlobDescriptor {
            format_version: 1,
            sha256: format!("{:x}", Sha256::digest(bytes)),
            byte_len: bytes.len() as u64,
            media_type: ResearchTransferMediaType::MineDiscoveryResult,
        };
        let staged = store.stage(&descriptor, &mut bytes.as_slice()).unwrap();
        let temp_path = staged.temp_path.clone().unwrap();
        let final_path = store.inner.blob_dir.join(&descriptor.sha256);
        let different = b"different-owner-bytes";
        let mut collision = store.inner.windows_cache.create_temp(&final_path).unwrap();
        collision.write_all(different).unwrap();
        collision.sync_all().unwrap();
        drop(collision);

        assert_eq!(
            staged.publish().unwrap_err(),
            PersistenceError::TransferIntegrity("raced transfer blob differs".into())
        );
        assert!(!temp_path.exists());
        assert_eq!(std::fs::read(final_path).unwrap(), different);
    }

    #[cfg(windows)]
    #[test]
    fn distributed_mining_transfer_windows_restart_cleans_exclusive_stale_temp() {
        let root = root();
        let config = ResearchTransferStoreConfig {
            root: admitted_root(&root),
            max_blob_bytes: 1024,
            max_total_bytes: 2048,
            max_blob_count: 2,
            buffer_bytes: 4096,
            max_task_allocation_bytes: 8192,
        };
        let store = ResearchTransferStore::open(&config).unwrap();
        let stale_path = store.inner.blob_dir.join(".blob.restart.tmp");
        let mut stale = store.inner.windows_cache.create_temp(&stale_path).unwrap();
        stale
            .write_all(b"interrupted-authentic-owner-bytes")
            .unwrap();
        stale.sync_all().unwrap();
        drop(stale);
        drop(store);

        let reopened = ResearchTransferStore::open(&config).unwrap();
        assert!(!stale_path.exists());
        assert_eq!(reopened.inner.state.lock().unwrap().blob_count, 0);
    }
}
