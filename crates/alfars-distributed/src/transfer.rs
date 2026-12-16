//! Content-addressed transfer storage & single-authority binding over clean L1
//! `alfars_persistence::blob::BlobStore` (Depth-1 module, ADR-021).

use std::fs::File;
use std::io::{ErrorKind, Read};
#[cfg(not(windows))]
use std::path::Path;
use std::path::{Component, PathBuf};

use serde::{Deserialize, Serialize};

use alfars_contracts::domain_ids::distributed::{
    DistributedResearchErrorCode, ResearchCoordinatorAuthorityId, ResearchCoordinatorJournalId,
};
use alfars_lab::LabError;
use alfars_persistence::PersistenceError;
use alfars_persistence::blob::{
    BlobDescriptor, BlobPublishOutcome, BlobStore, BlobStoreConfig, StagedBlob,
};

use crate::error::{FORMAT_VERSION, distributed_error, identity_digest, valid_sha256};

fn transfer_integrity(detail: impl Into<String>) -> LabError {
    distributed_error(DistributedResearchErrorCode::Integrity, detail)
}

fn map_blob_error(stage: &str, error: PersistenceError) -> LabError {
    match error {
        PersistenceError::NotFound => distributed_error(
            DistributedResearchErrorCode::NotFound,
            format!("{stage}: entry not found"),
        ),
        PersistenceError::InvalidConfig(detail) => {
            distributed_error(DistributedResearchErrorCode::InvalidRequest, detail)
        }
        PersistenceError::UnsupportedFilesystem(detail) => {
            distributed_error(DistributedResearchErrorCode::UnsupportedCapability, detail)
        }
        PersistenceError::LimitExceeded(detail) => distributed_error(
            DistributedResearchErrorCode::ResourceLimit,
            format!("{stage}: {detail}"),
        ),
        PersistenceError::Integrity(detail)
        | PersistenceError::Io(detail)
        | PersistenceError::WriteIndeterminate(detail)
        | PersistenceError::Internal(detail) => transfer_integrity(detail),
        other => transfer_integrity(format!("{stage}: {other}")),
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ResearchTransferMediaType {
    DataSnapshotManifest,
    DataSnapshotMember,
    MineDiscoveryPayload,
    MineDiscoveryCheckpoint,
    MineDiscoveryResult,
}

impl ResearchTransferMediaType {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::DataSnapshotManifest => "data_snapshot_manifest",
            Self::DataSnapshotMember => "data_snapshot_member",
            Self::MineDiscoveryPayload => "mine_discovery_payload",
            Self::MineDiscoveryCheckpoint => "mine_discovery_checkpoint",
            Self::MineDiscoveryResult => "mine_discovery_result",
        }
    }

    pub(crate) fn from_upload_header(value: &str) -> Result<Self, LabError> {
        match value {
            "mine_discovery_checkpoint" => Ok(Self::MineDiscoveryCheckpoint),
            "mine_discovery_result" => Ok(Self::MineDiscoveryResult),
            _ => Err(distributed_error(
                DistributedResearchErrorCode::ScopeMismatch,
                "unsupported blob upload media type",
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResearchTransferStoreConfig {
    pub(crate) root: PathBuf,
    pub(crate) max_blob_bytes: u64,
    pub(crate) max_total_bytes: u64,
    pub(crate) max_blob_count: usize,
    pub(crate) buffer_bytes: usize,
    pub(crate) max_task_allocation_bytes: usize,
}

impl ResearchTransferStoreConfig {
    pub(crate) fn validate(&self) -> Result<(), LabError> {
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
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "invalid research transfer declaration",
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
pub(crate) struct ResearchTransferBlobDescriptor {
    pub(crate) format_version: u16,
    pub(crate) sha256: String,
    pub(crate) byte_len: u64,
    pub(crate) media_type: ResearchTransferMediaType,
}

impl ResearchTransferBlobDescriptor {
    pub(crate) fn validate(&self, maximum: u64) -> Result<(), LabError> {
        if self.format_version != FORMAT_VERSION
            || !valid_sha256(&self.sha256)
            || self.byte_len == 0
        {
            return Err(transfer_integrity("invalid research transfer descriptor"));
        }
        if self.byte_len > maximum {
            return Err(distributed_error(
                DistributedResearchErrorCode::ResourceLimit,
                format!(
                    "research transfer limit exceeded at transfer blob bytes: requested {}, limit {maximum}",
                    self.byte_len
                ),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchCoordinatorAuthorityBinding {
    pub(crate) format_version: u16,
    pub(crate) authority_id: ResearchCoordinatorAuthorityId,
    pub(crate) journal_id: ResearchCoordinatorJournalId,
    pub(crate) journal_schema: String,
    pub(crate) warehouse_format_version: u16,
    pub(crate) warehouse_research_namespace: String,
    pub(crate) warehouse_root_fingerprint: String,
    pub(crate) transfer_root_fingerprint: String,
    pub(crate) credential_set_fingerprint: String,
    pub(crate) worker_policy_fingerprint: String,
}

#[cfg(target_os = "linux")]
pub(crate) struct ResearchCoordinatorAuthorityBindingInput<'a> {
    pub(crate) journal_root: &'a Path,
    pub(crate) journal_schema: &'a str,
    pub(crate) warehouse_format_version: u16,
    pub(crate) warehouse_research_namespace: &'a str,
    pub(crate) warehouse_root: &'a Path,
    pub(crate) transfer_root: &'a Path,
    pub(crate) credential_set_fingerprint: String,
    pub(crate) worker_policy_fingerprint: String,
}

impl ResearchCoordinatorAuthorityBinding {
    #[cfg(target_os = "linux")]
    pub(crate) fn new(
        input: ResearchCoordinatorAuthorityBindingInput<'_>,
    ) -> Result<Self, LabError> {
        let journal_root = path_identity_bytes(input.journal_root);
        let warehouse_root = path_identity_bytes(input.warehouse_root);
        let transfer_root = path_identity_bytes(input.transfer_root);
        let journal_id = ResearchCoordinatorJournalId::parse(identity_digest(
            b"alfars.research-coordinator-journal-v1\0",
            &[&journal_root, input.journal_schema.as_bytes()],
        )?)?;
        let warehouse_root_fingerprint = identity_digest(
            b"alfars.research-coordinator-warehouse-root-v1\0",
            &[
                &warehouse_root,
                &input.warehouse_format_version.to_be_bytes(),
                input.warehouse_research_namespace.as_bytes(),
            ],
        )?;
        let transfer_root_fingerprint = identity_digest(
            b"alfars.research-coordinator-transfer-root-v1\0",
            &[&transfer_root],
        )?;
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
        )?)?;
        let binding = Self {
            format_version: FORMAT_VERSION,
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

    pub(crate) fn validate(&self) -> Result<(), LabError> {
        if self.format_version != FORMAT_VERSION
            || self.journal_schema.is_empty()
            || self.warehouse_research_namespace.is_empty()
            || !valid_sha256(&self.warehouse_root_fingerprint)
            || !valid_sha256(&self.transfer_root_fingerprint)
            || !valid_sha256(&self.credential_set_fingerprint)
            || !valid_sha256(&self.worker_policy_fingerprint)
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::AuthorityBindingMismatch,
                "invalid authority binding fields",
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
        )?;
        if self.authority_id.as_str() != expected {
            return Err(distributed_error(
                DistributedResearchErrorCode::AuthorityBindingMismatch,
                "authority id does not match its binding",
            ));
        }
        Ok(())
    }
}

#[cfg(unix)]
fn ensure_root(root: &Path) -> Result<(), LabError> {
    use alfars_persistence::fs::unix::{fstat_fd, is_symlink_loop, open_dir_nofollow};

    let dir_fd = open_dir_nofollow(root).map_err(|error| {
        if is_symlink_loop(&error) || error.kind() == ErrorKind::NotADirectory {
            distributed_error(
                DistributedResearchErrorCode::UnsupportedCapability,
                "transfer root must be a real directory",
            )
        } else {
            transfer_integrity(format!("transfer root metadata failed: {error}"))
        }
    })?;
    let stat = fstat_fd(&dir_fd)
        .map_err(|error| transfer_integrity(format!("transfer root fstat failed: {error}")))?;
    if !stat.is_dir || stat.is_symlink {
        return Err(distributed_error(
            DistributedResearchErrorCode::UnsupportedCapability,
            "transfer root must be a real directory",
        ));
    }
    if stat.perm_bits() != 0o700 {
        return Err(distributed_error(
            DistributedResearchErrorCode::UnsupportedCapability,
            "transfer root mode must be 0700",
        ));
    }
    let canonical = root.canonicalize().map_err(|error| {
        transfer_integrity(format!("transfer root canonicalization failed: {error}"))
    })?;
    if canonical != root {
        return Err(distributed_error(
            DistributedResearchErrorCode::UnsupportedCapability,
            "transfer root must already be normalized",
        ));
    }
    Ok(())
}

#[cfg(all(not(windows), not(unix)))]
fn ensure_root(root: &Path) -> Result<(), LabError> {
    let metadata = std::fs::symlink_metadata(root)
        .map_err(|error| transfer_integrity(format!("transfer root metadata failed: {error}")))?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err(distributed_error(
            DistributedResearchErrorCode::UnsupportedCapability,
            "transfer root must be a real directory",
        ));
    }
    let canonical = root.canonicalize().map_err(|error| {
        transfer_integrity(format!("transfer root canonicalization failed: {error}"))
    })?;
    if canonical != root {
        return Err(distributed_error(
            DistributedResearchErrorCode::UnsupportedCapability,
            "transfer root must already be normalized",
        ));
    }
    Ok(())
}

pub(crate) fn read_exact_bounded<R: Read>(
    reader: R,
    expected_len: u64,
    allocation_cap: usize,
) -> Result<Vec<u8>, LabError> {
    let length = usize::try_from(expected_len).map_err(|_| {
        distributed_error(
            DistributedResearchErrorCode::ResourceLimit,
            "transfer blob length exceeds host width",
        )
    })?;
    if length > allocation_cap {
        return Err(distributed_error(
            DistributedResearchErrorCode::ResourceLimit,
            "transfer blob exceeds task allocation cap",
        ));
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).map_err(|_| {
        distributed_error(
            DistributedResearchErrorCode::ResourceLimit,
            "transfer blob reservation failed",
        )
    })?;
    let mut limited = reader.take(expected_len.saturating_add(1));
    let mut chunk = [0u8; 65_536];
    loop {
        match limited.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => {
                if bytes.len().saturating_add(read) > length {
                    return Err(transfer_integrity(
                        "transfer blob length exceeded its validated descriptor",
                    ));
                }
                bytes.extend_from_slice(&chunk[..read]);
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => {
                return Err(transfer_integrity(format!(
                    "transfer blob read failed: {error}"
                )));
            }
        }
    }
    if bytes.len() != length {
        return Err(transfer_integrity(
            "transfer blob length changed after validation",
        ));
    }
    Ok(bytes)
}

#[derive(Clone)]
pub(crate) struct ResearchTransferStore {
    store: BlobStore,
    max_blob_bytes: u64,
}

impl ResearchTransferStore {
    pub(crate) fn open(config: &ResearchTransferStoreConfig) -> Result<Self, LabError> {
        config.validate()?;
        #[cfg(not(windows))]
        ensure_root(&config.root)?;
        #[cfg(windows)]
        {
            let _windows_guard = alfars_persistence::fs::windows::WindowsCacheContext::open(
                &config.root,
            )
            .map_err(|detail| {
                distributed_error(DistributedResearchErrorCode::UnsupportedCapability, detail)
            })?;
        }
        let store = BlobStore::open(&config.to_blob_store_config())
            .map_err(|error| map_blob_error("transfer open", error))?;
        Ok(Self {
            store,
            max_blob_bytes: config.max_blob_bytes,
        })
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn root(&self) -> &Path {
        self.store.root()
    }

    pub(crate) fn max_blob_bytes(&self) -> u64 {
        self.max_blob_bytes
    }

    pub(crate) fn admit<R: Read>(
        &self,
        descriptor: &ResearchTransferBlobDescriptor,
        reader: &mut R,
    ) -> Result<ResearchTransferBlobDescriptor, LabError> {
        let staged = self.stage(descriptor, reader)?;
        Self::publish_staged(staged, descriptor)
    }

    pub(crate) fn stage<R: Read>(
        &self,
        descriptor: &ResearchTransferBlobDescriptor,
        reader: &mut R,
    ) -> Result<StagedBlob, LabError> {
        descriptor.validate(self.max_blob_bytes)?;
        let expected = BlobDescriptor::new(descriptor.sha256.clone(), descriptor.byte_len)
            .map_err(|error| map_blob_error("transfer descriptor", error))?;
        self.store
            .stage(Some(&expected), reader)
            .map_err(|error| map_blob_error("transfer stage", error))
    }

    pub(crate) fn publish_staged(
        staged: StagedBlob,
        descriptor: &ResearchTransferBlobDescriptor,
    ) -> Result<ResearchTransferBlobDescriptor, LabError> {
        let outcome = staged
            .publish()
            .map_err(|error| map_blob_error("transfer publish", error))?;
        let verified = match outcome {
            BlobPublishOutcome::Published(desc) | BlobPublishOutcome::AlreadyExists(desc) => desc,
        };
        if verified.byte_len != descriptor.byte_len || verified.sha256 != descriptor.sha256 {
            return Err(transfer_integrity(
                "published transfer blob failed revalidation",
            ));
        }
        Ok(descriptor.clone())
    }

    pub(crate) fn open_blob(
        &self,
        descriptor: &ResearchTransferBlobDescriptor,
    ) -> Result<File, LabError> {
        descriptor.validate(self.max_blob_bytes)?;
        let (verified, file) = self
            .store
            .open_verified(&descriptor.sha256, self.max_blob_bytes)
            .map_err(|error| map_blob_error("transfer open_blob", error))?;
        if verified.byte_len != descriptor.byte_len || verified.sha256 != descriptor.sha256 {
            return Err(transfer_integrity(
                "transfer blob failed descriptor validation",
            ));
        }
        Ok(file)
    }

    pub(crate) fn read_blob_exact(
        &self,
        descriptor: &ResearchTransferBlobDescriptor,
        allocation_cap: usize,
    ) -> Result<Vec<u8>, LabError> {
        let length = usize::try_from(descriptor.byte_len).map_err(|_| {
            distributed_error(
                DistributedResearchErrorCode::ResourceLimit,
                "transfer blob length exceeds host width",
            )
        })?;
        if length > allocation_cap {
            return Err(distributed_error(
                DistributedResearchErrorCode::ResourceLimit,
                "transfer blob exceeds task allocation cap",
            ));
        }
        let file = self.open_blob(descriptor)?;
        read_exact_bounded(file, descriptor.byte_len, allocation_cap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::sha256_hex_bytes;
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
        alfars_persistence::fs::windows::secure_test_cache_root(root.path()).unwrap();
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
            sha256: sha256_hex_bytes(bytes).unwrap(),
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
            sha256: sha256_hex_bytes(bytes).unwrap(),
            byte_len: bytes.len() as u64,
            media_type: ResearchTransferMediaType::MineDiscoveryResult,
        };
        let first_staged = store.stage(&descriptor, &mut bytes.as_slice()).unwrap();
        let second_staged = store.stage(&descriptor, &mut bytes.as_slice()).unwrap();
        let publish_gate = Arc::new(std::sync::Barrier::new(3));
        let first_gate = Arc::clone(&publish_gate);
        let first_desc = descriptor.clone();
        let first = std::thread::spawn(move || {
            first_gate.wait();
            ResearchTransferStore::publish_staged(first_staged, &first_desc)
        });
        let second_gate = Arc::clone(&publish_gate);
        let second_desc = descriptor.clone();
        let second = std::thread::spawn(move || {
            second_gate.wait();
            ResearchTransferStore::publish_staged(second_staged, &second_desc)
        });

        publish_gate.wait();
        assert_eq!(first.join().unwrap().unwrap(), descriptor);
        assert_eq!(second.join().unwrap().unwrap(), descriptor);

        let entries = std::fs::read_dir(store.store.root().join("blobs/sha256"))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].file_name(), descriptor.sha256.as_str());
        assert_eq!(
            std::fs::read_dir(store.store.root().join("staging"))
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
            sha256: sha256_hex_bytes(bytes).unwrap(),
            byte_len: bytes.len() as u64,
            media_type: ResearchTransferMediaType::MineDiscoveryResult,
        };
        let staged = store.stage(&descriptor, &mut bytes.as_slice()).unwrap();
        let final_path = store
            .store
            .root()
            .join("blobs/sha256")
            .join(&descriptor.sha256);
        std::fs::write(&final_path, bytes).unwrap();

        let published = ResearchTransferStore::publish_staged(staged, &descriptor).unwrap();
        assert_eq!(published, descriptor);
        assert_eq!(
            std::fs::read_dir(store.store.root().join("staging"))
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
            sha256: sha256_hex_bytes(bytes).unwrap(),
            byte_len: bytes.len() as u64,
            media_type: ResearchTransferMediaType::MineDiscoveryResult,
        };
        let staged = store.stage(&descriptor, &mut bytes.as_slice()).unwrap();
        let final_path = store
            .store
            .root()
            .join("blobs/sha256")
            .join(&descriptor.sha256);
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
            ResearchTransferStore::publish_staged(staged, &descriptor),
            Err(LabError::DistributedResearch {
                code: DistributedResearchErrorCode::Integrity,
                ..
            })
        ));
        assert_eq!(
            std::fs::read_dir(store.store.root().join("staging"))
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
        let stale_path = store.store.root().join("staging").join(".blob.restart.tmp");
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

    #[test]
    fn read_blob_exact_enforces_exact_length_oversize_undersize_and_cap() {
        let exact = read_exact_bounded(std::io::Cursor::new(b"hello".as_slice()), 5, 16).unwrap();
        assert_eq!(exact, b"hello");

        assert!(matches!(
            read_exact_bounded(std::io::Cursor::new(b"hello-extra".as_slice()), 5, 16),
            Err(LabError::DistributedResearch {
                code: DistributedResearchErrorCode::Integrity,
                ..
            })
        ));
        assert!(matches!(
            read_exact_bounded(std::io::Cursor::new(b"hell".as_slice()), 5, 16),
            Err(LabError::DistributedResearch {
                code: DistributedResearchErrorCode::Integrity,
                ..
            })
        ));
        assert!(matches!(
            read_exact_bounded(std::io::Cursor::new(b"hello".as_slice()), 5, 4),
            Err(LabError::DistributedResearch {
                code: DistributedResearchErrorCode::ResourceLimit,
                ..
            })
        ));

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
        let bytes = b"bounded-blob-payload";
        let descriptor = ResearchTransferBlobDescriptor {
            format_version: 1,
            sha256: sha256_hex_bytes(bytes).unwrap(),
            byte_len: bytes.len() as u64,
            media_type: ResearchTransferMediaType::MineDiscoveryResult,
        };
        store.admit(&descriptor, &mut bytes.as_slice()).unwrap();
        assert_eq!(store.read_blob_exact(&descriptor, 64).unwrap(), bytes);
        assert!(matches!(
            store.read_blob_exact(&descriptor, 4),
            Err(LabError::DistributedResearch {
                code: DistributedResearchErrorCode::ResourceLimit,
                ..
            })
        ));
    }
}
