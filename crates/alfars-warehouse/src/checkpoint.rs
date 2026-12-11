//! Ordinary CR-115 resumable warehouse checkpoints (`→ {types, fs_adapter, store}`).

use std::fs;

use alfars_contracts::domain_ids::warehouse::{WarehouseArtifactId, WarehouseForeignId};
use alfars_persistence::PersistenceError;

#[cfg(windows)]
use crate::fs_adapter::windows;
use crate::fs_adapter::{
    CheckpointDirectory, PreparedObject, WarehouseFile, prepared_artifact_fingerprint,
    promote_immutable, read_checkpoint_at_root, sha256_file, sync_checkpoint_ancestors_at,
};
use crate::parquet_io::WarehouseArtifactReader;
use crate::store::{FactorWarehouseStore, PreparedArtifact};
pub use crate::types::WarehouseCheckpoint;
use crate::types::{
    WarehouseArtifactManifest, fs_error, integrity, operational_attempt,
    refuse_ungranted_execution_artifact,
};

/// The nonduplicated OS descriptor owns the lease until Drop. It is neither
/// clonable nor serializable, and does not hold the warehouse writer lock.
pub struct WarehouseCheckpointLease {
    pub(crate) file: Option<WarehouseFile>,
}

impl Drop for WarehouseCheckpointLease {
    fn drop(&mut self) {
        // Read ownership without explicitly unlocking: descriptor Drop must be
        // the only release, as with the existing warehouse writer lease.
        drop(self.file.take());
    }
}

impl FactorWarehouseStore {
    pub fn checkpoint(
        &self,
        key: &WarehouseForeignId,
    ) -> Result<Option<WarehouseCheckpoint>, PersistenceError> {
        self.ensure_ready()?;
        read_checkpoint_at_root(
            &self.inner.canonical_root,
            self.inner.config.max_batch_metadata_bytes,
            &self.inner.config.research_namespace,
            key,
            self.mode().is_read_only(),
        )
    }

    pub fn checkpoint_lease(
        &self,
        key: &WarehouseForeignId,
    ) -> Result<WarehouseCheckpointLease, PersistenceError> {
        self.require_writable("checkpoint_lease")?;
        self.initialize()?;
        let directory = CheckpointDirectory::open_at(
            &self.inner.canonical_root,
            &self.inner.config.research_namespace,
            key,
            true,
        )?
        .ok_or(PersistenceError::NotFound)?;
        let file = directory.lease()?;
        file.try_lock().map_err(|error| match error {
            std::fs::TryLockError::WouldBlock => PersistenceError::WriterBusy,
            std::fs::TryLockError::Error(error) => fs_error(error),
        })?;
        file.sync_all().map_err(fs_error)?;
        directory.sync()?;
        Ok(WarehouseCheckpointLease { file: Some(file) })
    }

    pub fn save_checkpoint(
        &self,
        key: &WarehouseForeignId,
        expected_previous: Option<&str>,
        state: &PreparedArtifact,
        artifacts: &[PreparedArtifact],
    ) -> Result<WarehouseCheckpoint, PersistenceError> {
        self.require_writable("save_checkpoint")?;
        for artifact in std::iter::once(state).chain(artifacts) {
            refuse_ungranted_execution_artifact(&artifact.manifest.artifact_kind)?;
        }
        self.initialize()?;
        self.with_writer_lock(|| {
            let previous = read_checkpoint_at_root(
                &self.inner.canonical_root,
                self.inner.config.max_batch_metadata_bytes,
                &self.inner.config.research_namespace,
                key,
                false,
            )?;
            let is_successor = previous
                .as_ref()
                .is_some_and(|p| p.previous_fingerprint.as_deref() == expected_previous);
            if !is_successor
                && previous
                    .as_ref()
                    .map(|p| p.deterministic_fingerprint.as_str())
                    != expected_previous
            {
                return Err(PersistenceError::Conflict(
                    "checkpoint predecessor changed".into(),
                ));
            }
            let revision = previous
                .as_ref()
                .map_or(Some(1), |p| {
                    if is_successor {
                        Some(p.revision)
                    } else {
                        p.revision.checked_add(1)
                    }
                })
                .ok_or_else(|| {
                    PersistenceError::LimitExceeded("checkpoint revision overflow".into())
                })?;
            let mut checkpoint = WarehouseCheckpoint {
                format_version: 1,
                namespace: self.inner.config.research_namespace.clone(),
                key: key.clone(),
                revision,
                previous_fingerprint: expected_previous.map(str::to_owned),
                state: state.manifest.clone(),
                artifacts: artifacts.iter().map(|a| a.manifest.clone()).collect(),
                deterministic_fingerprint: String::new(),
            };
            checkpoint.artifacts.sort_by(|a, b| a.id.cmp(&b.id));
            checkpoint.deterministic_fingerprint = checkpoint.fingerprint()?;
            checkpoint.validate()?;
            if is_successor {
                if previous.as_ref() == Some(&checkpoint) {
                    return Ok(checkpoint);
                }
                return Err(PersistenceError::Conflict(
                    "checkpoint successor changed".into(),
                ));
            }
            let bytes = serde_json::to_vec(&checkpoint).map_err(|e| integrity(e.to_string()))?;
            if bytes.len() > self.inner.config.max_batch_metadata_bytes {
                return Err(PersistenceError::LimitExceeded(
                    "checkpoint head exceeds metadata bound".into(),
                ));
            }
            for artifact in std::iter::once(state).chain(artifacts) {
                self.validate_prepared_artifact(artifact)?;
            }
            self.advance_publication_generation()?;
            let directory = CheckpointDirectory::open_at(
                &self.inner.canonical_root,
                &checkpoint.namespace,
                key,
                true,
            )?
            .ok_or(PersistenceError::NotFound)?;
            for artifact in std::iter::once(state).chain(artifacts) {
                promote_immutable(&artifact.object)?;
                let parent = artifact
                    .object
                    .final_path
                    .parent()
                    .ok_or_else(|| integrity("checkpoint artifact path has no parent"))?;
                sync_checkpoint_ancestors_at(&self.inner.canonical_root, parent)?;
            }
            directory.write_head(&bytes)?;
            directory.sync()?;
            Ok(checkpoint)
        })
    }

    fn checkpoint_manifest<'a>(
        &self,
        checkpoint: &'a WarehouseCheckpoint,
        id: &WarehouseArtifactId,
    ) -> Result<&'a WarehouseArtifactManifest, PersistenceError> {
        checkpoint.refuse_ungranted_execution_artifacts()?;
        checkpoint.validate()?;
        if checkpoint.namespace != self.inner.config.research_namespace {
            return Err(integrity("checkpoint belongs to another namespace"));
        }
        let current = self
            .checkpoint(&checkpoint.key)?
            .ok_or(PersistenceError::NotFound)?;
        if current != *checkpoint {
            return Err(PersistenceError::Conflict(
                "checkpoint is no longer current".into(),
            ));
        }
        std::iter::once(&checkpoint.state)
            .chain(&checkpoint.artifacts)
            .find(|m| m.id == *id)
            .ok_or(PersistenceError::NotFound)
    }

    pub fn open_checkpoint_artifact(
        &self,
        checkpoint: &WarehouseCheckpoint,
        id: &WarehouseArtifactId,
    ) -> Result<WarehouseArtifactReader, PersistenceError> {
        let manifest = self.checkpoint_manifest(checkpoint, id)?;
        let path = self.artifact_path(id, &manifest.artifact_kind);
        FactorWarehouseStore::validate_and_open_artifact(&path, manifest, id)
    }

    pub fn reopen_checkpoint_artifact(
        &self,
        checkpoint: &WarehouseCheckpoint,
        id: &WarehouseArtifactId,
    ) -> Result<PreparedArtifact, PersistenceError> {
        let manifest = self.checkpoint_manifest(checkpoint, id)?.clone();
        let path = self.artifact_path(id, &manifest.artifact_kind);
        let first_writer = FactorWarehouseStore::validate_artifact_at_path(&path, &manifest)?;
        let attempt = operational_attempt("checkpoint-reopen", id.as_str(), &first_writer)?;
        let object = PreparedObject {
            #[cfg(windows)]
            binding: windows::PreparedBinding::open(&path)?,
            file_sha256: sha256_file(&path)?,
            byte_len: fs::metadata(&path).map_err(fs_error)?.len(),
            staged_path: path.clone(),
            final_path: path,
        };
        let preparation_fingerprint = prepared_artifact_fingerprint(
            &self.inner.canonical_root,
            &self.inner.config.research_namespace,
            &attempt,
            &manifest,
            &first_writer,
            &object,
        )?;
        let prepared = PreparedArtifact {
            canonical_root: self.inner.canonical_root.clone(),
            namespace: self.inner.config.research_namespace.clone(),
            attempt,
            manifest,
            first_writer,
            object,
            preparation_fingerprint,
        };
        self.validate_prepared_artifact(&prepared)?;
        Ok(prepared)
    }
}

#[cfg(test)]
#[cfg(any(target_os = "linux", windows))]
mod tests {
    use super::*;
    use crate::fs_adapter::arm_fail_next_checkpoint_directory_flush;
    use crate::parquet_io::{open_artifact_reader, validate_artifact_storage};
    use crate::store::{test_config as config, test_context as context};
    use crate::types::{CanonicalArtifactEncoder, hex_digest, sha256_digest};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::fs::File;
    use std::io::{self, Read, Write};
    use std::path::{Path, PathBuf};

    struct SourceArtifact(&'static [u8]);

    #[test]
    #[ignore = "requires ALFARS_TEST_WAREHOUSE_ARTIFACT pointing to a genuine old uncompressed owner"]
    fn warehouse_artifact_parquet_compression_real_coexistence() {
        struct Replay {
            path: PathBuf,
            manifest: WarehouseArtifactManifest,
        }
        impl CanonicalArtifactEncoder for Replay {
            fn artifact_kind(&self) -> &str {
                &self.manifest.artifact_kind
            }
            fn semantic_version(&self) -> &str {
                &self.manifest.semantic_version
            }
            fn source_fingerprint(&self) -> &str {
                &self.manifest.source_fingerprint
            }
            fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError> {
                let mut reader = open_artifact_reader(&self.path, &self.manifest.id)?;
                io::copy(&mut reader, sink).map_err(fs_error)?;
                Ok(())
            }
        }
        let path = PathBuf::from(std::env::var_os("ALFARS_TEST_WAREHOUSE_ARTIFACT").unwrap());
        let id = WarehouseArtifactId::parse(path.file_stem().unwrap().to_str().unwrap()).unwrap();
        let old = open_artifact_reader(&path, &id).unwrap();
        let manifest = old.manifest().clone();
        let old_writer = old.first_writer_context().clone();
        drop(old);
        assert_eq!(
            validate_artifact_storage(&path, &manifest, None).unwrap(),
            old_writer
        );
        let codec = |path: &Path| {
            let builder =
                ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap()).unwrap();
            let payload = builder.schema().index_of("payload").unwrap();
            builder
                .metadata()
                .row_group(0)
                .column(payload)
                .compression()
        };
        assert_eq!(codec(&path), parquet::basic::Compression::UNCOMPRESSED);
        let replay = Replay {
            path: path.clone(),
            manifest: manifest.clone(),
        };
        let directory = tempfile::tempdir().unwrap();
        let mut cfg = config(directory.path(), "genuine-compression-coexistence");
        cfg.max_artifact_bytes = manifest.total_uncompressed_bytes + 1;
        let store = FactorWarehouseStore::open(&cfg).unwrap();
        let prepared = store.put_artifact(&replay, &old_writer).unwrap();
        assert_eq!(prepared.manifest, manifest);
        let checkpoint = store.save_checkpoint(&key(), None, &prepared, &[]).unwrap();
        let compressed = store.artifact_path(&id, &manifest.artifact_kind);
        assert!(matches!(
            codec(&compressed),
            parquet::basic::Compression::ZSTD(_)
        ));
        let mut original = open_artifact_reader(&path, &id).unwrap();
        let mut reopened = store.open_checkpoint_artifact(&checkpoint, &id).unwrap();
        let mut expected = [0_u8; 8192];
        let mut actual = [0_u8; 8192];
        loop {
            let size = original.read(&mut expected).unwrap();
            reopened.read_exact(&mut actual[..size]).unwrap();
            assert_eq!(&actual[..size], &expected[..size]);
            if size == 0 {
                break;
            }
        }
        assert_eq!(reopened.read(&mut actual).unwrap(), 0);
        let duplicate = store.put_artifact(&replay, &context(2)).unwrap();
        assert_eq!(duplicate.manifest, manifest);
        assert_eq!(duplicate.first_writer, old_writer);
        assert_eq!(duplicate.object.byte_len, prepared.object.byte_len);
        assert!(
            WarehouseArtifactManifest::plan(&replay, manifest.total_uncompressed_bytes - 1)
                .is_err()
        );
        let mut wrong = manifest.clone();
        wrong.complete_payload_sha256 = "0".repeat(64);
        assert!(validate_artifact_storage(&compressed, &wrong, None).is_err());
        assert_eq!(
            validate_artifact_storage(&path, &manifest, None).unwrap(),
            old_writer
        );
        println!(
            "GENUINE_PARQUET uncompressed={} compressed={} identical_payload_bytes={}",
            fs::metadata(path).unwrap().len(),
            fs::metadata(compressed).unwrap().len(),
            manifest.total_uncompressed_bytes
        );
    }

    impl CanonicalArtifactEncoder for SourceArtifact {
        fn artifact_kind(&self) -> &str {
            "factor-library-source"
        }
        fn semantic_version(&self) -> &str {
            "factor-library-source-1"
        }
        fn source_fingerprint(&self) -> &str {
            "factor-library-repository-source"
        }
        fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError> {
            sink.write_all(self.0).map_err(fs_error)
        }
    }

    fn key() -> WarehouseForeignId {
        WarehouseForeignId::parse(hex_digest(sha256_digest(b"factor-library-checkpoint-test")))
            .unwrap()
    }

    #[test]
    fn factor_library_onboarding_checkpoint_restart_cas_and_lease() {
        let directory = tempfile::tempdir().unwrap();
        let cfg = config(directory.path(), "checkpoint-restart");
        let store = FactorWarehouseStore::open(&cfg).unwrap();
        let key = key();
        let lease = store.checkpoint_lease(&key).unwrap();
        assert!(matches!(
            store.checkpoint_lease(&key),
            Err(PersistenceError::WriterBusy)
        ));
        let first = store
            .put_artifact(
                &SourceArtifact(include_bytes!("../../../Cargo.toml")),
                &context(1),
            )
            .unwrap();
        let second = store
            .put_artifact(
                &SourceArtifact(include_bytes!("../../../py-alfars/pyproject.toml")),
                &context(2),
            )
            .unwrap();
        let checkpoint = store
            .save_checkpoint(&key, None, &first, std::slice::from_ref(&second))
            .unwrap();
        assert_eq!(
            store
                .save_checkpoint(&key, None, &first, &[second])
                .unwrap(),
            checkpoint
        );
        assert!(matches!(
            store.save_checkpoint(&key, None, &first, &[]),
            Err(PersistenceError::Conflict(_))
        ));
        drop(lease);
        drop(store);
        let reopened = FactorWarehouseStore::open(&cfg).unwrap();
        let lease = reopened.checkpoint_lease(&key).unwrap();
        assert_eq!(
            reopened.checkpoint(&key).unwrap().as_ref(),
            Some(&checkpoint)
        );
        let mut bytes = Vec::new();
        reopened
            .open_checkpoint_artifact(&checkpoint, &checkpoint.state.id)
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        assert_eq!(bytes, include_bytes!("../../../Cargo.toml"));
        let first = reopened
            .reopen_checkpoint_artifact(&checkpoint, &checkpoint.state.id)
            .unwrap();
        let next = reopened
            .save_checkpoint(
                &key,
                Some(&checkpoint.deterministic_fingerprint),
                &first,
                &[],
            )
            .unwrap();
        assert_eq!(next.revision, 2);
        assert_eq!(
            reopened
                .save_checkpoint(
                    &key,
                    Some(&checkpoint.deterministic_fingerprint),
                    &first,
                    &[]
                )
                .unwrap(),
            next
        );
        assert!(
            reopened
                .open_checkpoint_artifact(&checkpoint, &checkpoint.state.id)
                .is_err()
        );
        assert!(
            reopened
                .open_checkpoint_artifact(&next, &checkpoint.artifacts[0].id)
                .is_err()
        );
        drop(lease);
    }

    #[test]
    fn factor_library_onboarding_checkpoint_orphan_roots_and_recovery_flush() {
        let directory = tempfile::tempdir().unwrap();
        let cfg = config(directory.path(), "checkpoint-orphan");
        let store = FactorWarehouseStore::open(&cfg).unwrap();
        let state = store
            .put_artifact(
                &SourceArtifact(include_bytes!("../../../Cargo.toml")),
                &context(1),
            )
            .unwrap();
        arm_fail_next_checkpoint_directory_flush();
        assert!(store.save_checkpoint(&key(), None, &state, &[]).is_err());
        let reopened = FactorWarehouseStore::open(&cfg).unwrap();
        arm_fail_next_checkpoint_directory_flush();
        assert!(reopened.checkpoint(&key()).is_err());
        let checkpoint = reopened.checkpoint(&key()).unwrap().unwrap();
        assert_eq!(checkpoint.state.id, *state.id());
        assert_eq!(
            reopened.save_checkpoint(&key(), None, &state, &[]).unwrap(),
            checkpoint
        );
        let mut audit = reopened.begin_orphan_audit().unwrap();
        let page = audit.next_page(64).unwrap();
        assert_eq!(page.referenced_ordinary_artifact_count, 1);
        assert_eq!(page.total_orphan_ordinary_artifact_count, 0);
    }

    #[test]
    fn factor_library_onboarding_checkpoint_canonical_roster() {
        let directory = tempfile::tempdir().unwrap();
        let store =
            FactorWarehouseStore::open(&config(directory.path(), "checkpoint-order")).unwrap();
        let state = store
            .put_artifact(
                &SourceArtifact(include_bytes!("../../../Cargo.toml")),
                &context(1),
            )
            .unwrap();
        let first = store
            .put_artifact(
                &SourceArtifact(include_bytes!("../../../py-alfars/pyproject.toml")),
                &context(2),
            )
            .unwrap();
        let second = store
            .put_artifact(
                &SourceArtifact(include_bytes!("../../../README.md")),
                &context(3),
            )
            .unwrap();
        let mut roster = [first, second];
        let checkpoint = store
            .save_checkpoint(&key(), None, &state, &roster)
            .unwrap();
        roster.reverse();
        assert_eq!(
            store
                .save_checkpoint(&key(), None, &state, &roster)
                .unwrap(),
            checkpoint
        );
        assert!(checkpoint.artifacts[0].id < checkpoint.artifacts[1].id);
        let mut invalid = checkpoint;
        invalid.artifacts.reverse();
        invalid.deterministic_fingerprint = invalid.fingerprint().unwrap();
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn factor_library_onboarding_checkpoint_namespace_and_closed_head() {
        let directory = tempfile::tempdir().unwrap();
        let cfg = config(directory.path(), "checkpoint-owner");
        let store = FactorWarehouseStore::open(&cfg).unwrap();
        let state = store
            .put_artifact(
                &SourceArtifact(include_bytes!("../../../Cargo.toml")),
                &context(1),
            )
            .unwrap();
        let checkpoint = store.save_checkpoint(&key(), None, &state, &[]).unwrap();
        let foreign = FactorWarehouseStore::open(&config(directory.path(), "other-owner")).unwrap();
        assert!(foreign.checkpoint(&key()).unwrap().is_none());
        assert!(
            foreign
                .open_checkpoint_artifact(&checkpoint, &checkpoint.state.id)
                .is_err()
        );
        let mut value = serde_json::to_value(&checkpoint).unwrap();
        value["format_version"] = 2.into();
        let head = CheckpointDirectory::open_at(
            &store.inner.canonical_root,
            &checkpoint.namespace,
            &key(),
            false,
        )
        .unwrap()
        .unwrap();
        head.write_head(&serde_json::to_vec(&value).unwrap())
            .unwrap();
        assert!(store.checkpoint(&key()).is_err());
    }
}
