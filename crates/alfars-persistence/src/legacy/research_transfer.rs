//! Content-addressed transfer storage for distributed research tasks.
//!
//! Policy-quarantined compatibility facade delegating all physical CAS storage,
//! `staging/` streaming SHA-256 verification, `NOREPLACE` publication, reopen
//! integrity checks, and quota accounting to [`crate::blob::BlobStore`].

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::PersistenceError;
use crate::blob::{BlobDescriptor, BlobPublishOutcome, BlobStore, BlobStoreConfig, StagedBlob};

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

fn valid_sha256(value: &str) -> bool {
    alfars_core::ids::is_valid_sha256_hex(value)
}

fn map_blob_error(stage: &str, error: PersistenceError) -> PersistenceError {
    match error {
        PersistenceError::NotFound => PersistenceError::NotFound,
        PersistenceError::InvalidConfig(detail) => PersistenceError::InvalidResearchConfig(detail),
        PersistenceError::UnsupportedFilesystem(detail) => {
            PersistenceError::ResearchUnsupportedFilesystem(detail)
        }
        PersistenceError::LimitExceeded(detail) => PersistenceError::TransferLimit {
            stage: format!("{stage}: {detail}"),
            requested: 0,
            limit: 0,
        },
        PersistenceError::Integrity(detail)
        | PersistenceError::Io(detail)
        | PersistenceError::WriteIndeterminate(detail)
        | PersistenceError::Internal(detail) => PersistenceError::TransferIntegrity(detail),
        other => PersistenceError::TransferIntegrity(format!("{stage}: {other}")),
    }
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
    #[cfg(not(unix))]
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

    fn to_blob_store_config(&self) -> BlobStoreConfig {
        BlobStoreConfig {
            root: self.root.clone(),
            max_blob_bytes: self.max_blob_bytes,
            max_total_bytes: self.max_total_bytes,
            max_blob_count: self.max_blob_count,
            buffer_bytes: self.buffer_bytes,
            max_task_allocation_bytes: self.max_task_allocation_bytes,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchTransferBlobDescriptor {
    pub format_version: u16,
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
    pub journal_schema: String,
    pub warehouse_format_version: u16,
    pub warehouse_research_namespace: String,
    pub warehouse_root_fingerprint: String,
    pub transfer_root_fingerprint: String,
    pub credential_set_fingerprint: String,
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

#[cfg(not(windows))]
fn ensure_root(root: &Path) -> Result<(), PersistenceError> {
    let metadata = std::fs::symlink_metadata(root)
        .map_err(|error| integrity(format!("transfer root metadata failed: {error}")))?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err(PersistenceError::ResearchUnsupportedFilesystem(
            "transfer root must be a real directory".into(),
        ));
    }
    let canonical = root
        .canonicalize()
        .map_err(|error| integrity(format!("transfer root canonicalization failed: {error}")))?;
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

#[derive(Clone)]
pub struct ResearchTransferStore {
    store: BlobStore,
    max_blob_bytes: u64,
}

pub struct ResearchTransferStagedBlob {
    staged: StagedBlob,
    descriptor: ResearchTransferBlobDescriptor,
}

impl ResearchTransferStagedBlob {
    pub fn publish(self) -> Result<ResearchTransferBlobDescriptor, PersistenceError> {
        let outcome = self
            .staged
            .publish()
            .map_err(|error| map_blob_error("transfer publish", error))?;
        let verified = match outcome {
            BlobPublishOutcome::Published(desc) | BlobPublishOutcome::AlreadyExists(desc) => desc,
        };
        if verified.byte_len != self.descriptor.byte_len
            || verified.sha256 != self.descriptor.sha256
        {
            return Err(integrity("published transfer blob failed revalidation"));
        }
        Ok(self.descriptor)
    }
}

impl ResearchTransferStore {
    pub fn open(config: &ResearchTransferStoreConfig) -> Result<Self, PersistenceError> {
        config.validate()?;
        #[cfg(not(windows))]
        ensure_root(&config.root)?;
        #[cfg(windows)]
        {
            let _windows_guard = crate::fs::windows::WindowsCacheContext::open(&config.root)
                .map_err(PersistenceError::ResearchUnsupportedFilesystem)?;
        }
        let store = BlobStore::open(&config.to_blob_store_config())
            .map_err(|error| map_blob_error("transfer open", error))?;
        Ok(Self {
            store,
            max_blob_bytes: config.max_blob_bytes,
        })
    }

    pub fn root(&self) -> &Path {
        self.store.root()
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
        descriptor.validate(self.max_blob_bytes)?;
        let expected = BlobDescriptor::new(descriptor.sha256.clone(), descriptor.byte_len)
            .map_err(|error| map_blob_error("transfer descriptor", error))?;
        let staged = self
            .store
            .stage(Some(&expected), reader)
            .map_err(|error| map_blob_error("transfer stage", error))?;
        Ok(ResearchTransferStagedBlob {
            staged,
            descriptor: descriptor.clone(),
        })
    }

    pub fn open_blob(
        &self,
        descriptor: &ResearchTransferBlobDescriptor,
    ) -> Result<File, PersistenceError> {
        descriptor.validate(self.max_blob_bytes)?;
        let (verified, file) = self
            .store
            .open_verified(&descriptor.sha256, self.max_blob_bytes)
            .map_err(|error| map_blob_error("transfer open_blob", error))?;
        if verified.byte_len != descriptor.byte_len || verified.sha256 != descriptor.sha256 {
            return Err(integrity("transfer blob failed descriptor validation"));
        }
        Ok(file)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::Arc;

    fn root() -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(root.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        #[cfg(windows)]
        crate::legacy::worker_protocol::secure_test_cache_root(root.path()).unwrap();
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

        let entries = std::fs::read_dir(store.root().join("blobs/sha256"))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].file_name(), descriptor.sha256.as_str());
        assert_eq!(
            std::fs::read_dir(store.root().join("staging"))
                .unwrap()
                .count(),
            0
        );
        let mut reopened = Vec::new();
        store
            .open_blob(&descriptor)
            .unwrap()
            .read_to_end(&mut reopened)
            .unwrap();
        assert_eq!(reopened, bytes);
    }

    #[test]
    fn distributed_mining_transfer_raced_destination_exact_deduplicated() {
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
        let staged = store.stage(&descriptor, &mut bytes.as_slice()).unwrap();
        let final_path = store.root().join("blobs/sha256").join(&descriptor.sha256);
        std::fs::write(&final_path, bytes).unwrap();

        let published = staged.publish().unwrap();
        assert_eq!(published, descriptor);
        assert_eq!(
            std::fs::read_dir(store.root().join("staging"))
                .unwrap()
                .count(),
            0
        );
        assert_eq!(std::fs::read(final_path).unwrap(), bytes);
    }

    #[test]
    fn distributed_mining_transfer_collision_mismatch_rejects_and_cleans_temp() {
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
        let final_path = store.root().join("blobs/sha256").join(&descriptor.sha256);
        let different = b"different-owner-bytes";
        let mut collision = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&final_path)
            .unwrap();
        collision.write_all(different).unwrap();
        collision.sync_all().unwrap();
        drop(collision);

        assert!(matches!(
            staged.publish(),
            Err(PersistenceError::TransferIntegrity(_))
        ));
        assert_eq!(
            std::fs::read_dir(store.root().join("staging"))
                .unwrap()
                .count(),
            0
        );
        assert_eq!(std::fs::read(final_path).unwrap(), different);
    }

    #[test]
    fn distributed_mining_transfer_restart_cleans_stale_temp() {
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
        let stale_path = store.root().join("staging").join(".blob.restart.tmp");
        let mut stale = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&stale_path)
            .unwrap();
        stale
            .write_all(b"interrupted-authentic-owner-bytes")
            .unwrap();
        stale.sync_all().unwrap();
        drop(stale);
        drop(store);

        let reopened = ResearchTransferStore::open(&config).unwrap();
        assert!(!stale_path.exists());
        assert_eq!(reopened.store.stats().unwrap().0, 0);
    }
}
