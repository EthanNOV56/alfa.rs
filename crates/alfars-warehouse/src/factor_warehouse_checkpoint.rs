//! CR-115 resumable owner checkpoints in the existing warehouse artifact store.
use super::*;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseCheckpoint {
    pub format_version: u16,
    pub namespace: String,
    pub key: WarehouseForeignId,
    pub revision: u64,
    pub previous_fingerprint: Option<String>,
    pub state: WarehouseArtifactManifest,
    pub artifacts: Vec<WarehouseArtifactManifest>,
    pub deterministic_fingerprint: String,
}

impl WarehouseCheckpoint {
    fn refuse_ungranted_execution_artifacts(&self) -> Result<(), PersistenceError> {
        for manifest in std::iter::once(&self.state).chain(&self.artifacts) {
            refuse_ungranted_execution_artifact(&manifest.artifact_kind)?;
        }
        Ok(())
    }

    fn fingerprint(&self) -> Result<String, PersistenceError> {
        let bytes = serde_json::to_vec(&(
            "alfars.warehouse-checkpoint.v1",
            self.format_version,
            &self.namespace,
            &self.key,
            self.revision,
            &self.previous_fingerprint,
            &self.state,
            &self.artifacts,
        ))
        .map_err(|e| integrity(e.to_string()))?;
        Ok(hex_digest(Sha256::digest(bytes).into()))
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        self.refuse_ungranted_execution_artifacts()?;
        if self.format_version != 1
            || self.revision == 0
            || self.namespace.is_empty()
            || (self.revision == 1) != self.previous_fingerprint.is_none()
            || self.deterministic_fingerprint != self.fingerprint()?
        {
            return Err(integrity(
                "invalid checkpoint version, revision or fingerprint",
            ));
        }
        if let Some(previous) = &self.previous_fingerprint {
            validate_sha256_hex(previous, "checkpoint predecessor")?;
        }
        self.state.validate()?;
        let mut ids = std::collections::BTreeSet::from([&self.state.id]);
        if self
            .artifacts
            .windows(2)
            .any(|pair| pair[0].id >= pair[1].id)
        {
            return Err(integrity("checkpoint artifact roster is not canonical"));
        }
        for manifest in &self.artifacts {
            manifest.validate()?;
            if is_query_index_artifact(&manifest.artifact_kind) || !ids.insert(&manifest.id) {
                return Err(integrity(
                    "checkpoint has duplicate or query-index artifacts",
                ));
            }
        }
        if is_query_index_artifact(&self.state.artifact_kind) {
            return Err(integrity("checkpoint state cannot be a query index"));
        }
        Ok(())
    }
}

/// The nonduplicated OS descriptor owns the lease until Drop. It is neither
/// clonable nor serializable, and does not hold the warehouse writer lock.
pub struct WarehouseCheckpointLease {
    file: Option<WarehouseFile>,
}

impl Drop for WarehouseCheckpointLease {
    fn drop(&mut self) {
        // Read ownership without explicitly unlocking: descriptor Drop must be
        // the only release, as with the existing warehouse writer lease.
        drop(self.file.take());
    }
}

fn namespace_key(namespace: &str) -> Result<String, PersistenceError> {
    Ok(NamespaceHeadKey::derive(namespace)?.as_str().to_string())
}

#[cfg(test)]
thread_local! {
    pub(super) static EXECUTION_LEASE_PEAK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static EXECUTION_LOOKUP_PEAK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static EXECUTION_FAIL_BEFORE_HEAD_REPLACEMENT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl FactorWarehouseStore {
    pub fn checkpoint(
        &self,
        key: &WarehouseForeignId,
    ) -> Result<Option<WarehouseCheckpoint>, PersistenceError> {
        self.ensure_ready()?;
        self.read_checkpoint_at(&self.inner.config.research_namespace, key)
    }

    fn read_checkpoint_at(
        &self,
        namespace: &str,
        key: &WarehouseForeignId,
    ) -> Result<Option<WarehouseCheckpoint>, PersistenceError> {
        let Some(directory) = CheckpointDirectory::open(self, namespace, key, false)? else {
            return Ok(None);
        };
        let Some(bytes) = directory.read_head(self.inner.config.max_batch_metadata_bytes)? else {
            return Ok(None);
        };
        let checkpoint: WarehouseCheckpoint = serde_json::from_slice(&bytes)
            .map_err(|e| integrity(format!("checkpoint decode: {e}")))?;
        checkpoint.refuse_ungranted_execution_artifacts()?;
        checkpoint.validate()?;
        if checkpoint.namespace != namespace
            || checkpoint.key != *key
            || serde_json::to_vec(&checkpoint).map_err(|e| integrity(e.to_string()))? != bytes
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        self.finish_checkpoint_recovery(&checkpoint, &directory)?;
        Ok(Some(checkpoint))
    }

    fn finish_checkpoint_recovery(
        &self,
        checkpoint: &WarehouseCheckpoint,
        directory: &CheckpointDirectory,
    ) -> Result<(), PersistenceError> {
        // A visible rename is not acknowledgement of durability. Finish both
        // the object and head ancestry flush even after a previous writer died.
        for artifact in std::iter::once(&checkpoint.state).chain(&checkpoint.artifacts) {
            let path = self.artifact_path(&artifact.id, &artifact.artifact_kind);
            let parent = path
                .parent()
                .ok_or_else(|| integrity("checkpoint artifact path has no parent"))?;
            #[cfg(target_os = "linux")]
            {
                let file_name = path
                    .file_name()
                    .ok_or_else(|| integrity("checkpoint artifact path has no file name"))?;
                let guards = checkpoint_ancestry(&self.inner.canonical_root, parent)?;
                let parent_guard = guards
                    .last()
                    .ok_or_else(|| integrity("checkpoint ancestry is empty"))?;
                checkpoint_regular_file(parent_guard, file_name)?
                    .ok_or(PersistenceError::NotFound)?;
                for guard in guards.iter().rev() {
                    rustix::fs::fsync(guard).map_err(rustix_error)?;
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                let file = open_file(&path).map_err(fs_error)?;
                if !file.metadata().map_err(fs_error)?.is_file() {
                    return Err(integrity("checkpoint artifact is not a file"));
                }
                self.sync_checkpoint_ancestors(parent)?;
            }
        }
        directory.sync()?;
        Ok(())
    }

    pub fn checkpoint_lease(
        &self,
        key: &WarehouseForeignId,
    ) -> Result<WarehouseCheckpointLease, PersistenceError> {
        self.require_writable("checkpoint_lease")?;
        self.initialize()?;
        let directory =
            CheckpointDirectory::open(self, &self.inner.config.research_namespace, key, true)?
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
            let previous = self.read_checkpoint_at(&self.inner.config.research_namespace, key)?;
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
                    // read_checkpoint_at already finished the recovery flush.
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
            let directory = CheckpointDirectory::open(self, &checkpoint.namespace, key, true)?
                .ok_or(PersistenceError::NotFound)?;
            for artifact in std::iter::once(state).chain(artifacts) {
                promote_immutable(&artifact.object)?;
                let parent = artifact
                    .object
                    .final_path
                    .parent()
                    .ok_or_else(|| integrity("checkpoint artifact path has no parent"))?;
                self.sync_checkpoint_ancestors(parent)?;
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
        validate_artifact_storage(&path, manifest, None)?;
        open_artifact_reader(&path, id)
    }

    pub fn reopen_checkpoint_artifact(
        &self,
        checkpoint: &WarehouseCheckpoint,
        id: &WarehouseArtifactId,
    ) -> Result<PreparedArtifact, PersistenceError> {
        let manifest = self.checkpoint_manifest(checkpoint, id)?.clone();
        let path = self.artifact_path(id, &manifest.artifact_kind);
        let first_writer = validate_artifact_storage(&path, &manifest, None)?;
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

    fn sync_checkpoint_ancestors(&self, path: &Path) -> Result<(), PersistenceError> {
        #[cfg(target_os = "linux")]
        {
            for guard in checkpoint_ancestry(&self.inner.canonical_root, path)?
                .iter()
                .rev()
            {
                rustix::fs::fsync(guard).map_err(rustix_error)?;
            }
            Ok(())
        }
        #[cfg(not(target_os = "linux"))]
        {
            if !path.starts_with(&self.inner.canonical_root) {
                return Err(integrity("checkpoint flush escapes warehouse"));
            }
            let mut current = path;
            loop {
                sync_dir(current)?;
                if current == self.inner.canonical_root {
                    return Ok(());
                }
                current = current
                    .parent()
                    .ok_or_else(|| integrity("checkpoint ancestor missing"))?;
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn checkpoint_child(
    parent: &std::os::fd::OwnedFd,
    name: &std::ffi::OsStr,
) -> Result<Option<std::os::fd::OwnedFd>, PersistenceError> {
    match rustix::fs::openat(
        parent,
        name,
        rustix::fs::OFlags::RDONLY
            | rustix::fs::OFlags::DIRECTORY
            | rustix::fs::OFlags::NOFOLLOW
            | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    ) {
        Ok(fd) => Ok(Some(fd)),
        Err(e) if e == rustix::io::Errno::NOENT => Ok(None),
        Err(e) => Err(rustix_error(e)),
    }
}

#[cfg(target_os = "linux")]
fn checkpoint_ancestry(
    root: &Path,
    path: &Path,
) -> Result<Vec<std::os::fd::OwnedFd>, PersistenceError> {
    let relative = path
        .strip_prefix(root)
        .map_err(|_| integrity("checkpoint path escapes warehouse"))?;
    let mut guards = vec![open_directory_nofollow(root)?];
    for component in relative.components() {
        let std::path::Component::Normal(name) = component else {
            return Err(integrity("invalid checkpoint path component"));
        };
        let parent = guards
            .last()
            .ok_or_else(|| integrity("checkpoint ancestry is empty"))?;
        guards.push(checkpoint_child(parent, name)?.ok_or(PersistenceError::NotFound)?);
    }
    Ok(guards)
}

#[cfg(target_os = "linux")]
fn checkpoint_regular_file(
    parent: &std::os::fd::OwnedFd,
    name: &std::ffi::OsStr,
) -> Result<Option<File>, PersistenceError> {
    let fd = match rustix::fs::openat(
        parent,
        name,
        rustix::fs::OFlags::RDONLY | rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    ) {
        Ok(fd) => fd,
        Err(e) if e == rustix::io::Errno::NOENT => return Ok(None),
        Err(e) => return Err(rustix_error(e)),
    };
    let stat = rustix::fs::fstat(&fd).map_err(rustix_error)?;
    if stat.st_nlink != 1
        || rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::RegularFile
    {
        return Err(integrity("checkpoint object is not a unique regular file"));
    }
    Ok(Some(File::from(fd)))
}

struct CheckpointDirectory {
    path: PathBuf,
    #[cfg(target_os = "linux")]
    guards: Vec<std::os::fd::OwnedFd>,
    #[cfg(windows)]
    guard: alfars_core::fs_util::windows_worker_fs::WindowsStableDirectory,
}

impl CheckpointDirectory {
    fn open(
        store: &FactorWarehouseStore,
        namespace: &str,
        key: &WarehouseForeignId,
        create: bool,
    ) -> Result<Option<Self>, PersistenceError> {
        let names = [
            "checkpoints".to_string(),
            namespace_key(namespace)?,
            key.as_str().to_string(),
        ];
        let mut path = store.inner.canonical_root.clone();
        #[cfg(target_os = "linux")]
        {
            let mut guards = vec![open_directory_nofollow(&path)?];
            for name in names {
                let parent = guards
                    .last()
                    .ok_or_else(|| integrity("checkpoint directory ancestry is empty"))?;
                if create {
                    match rustix::fs::mkdirat(
                        parent,
                        name.as_str(),
                        rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR | rustix::fs::Mode::XUSR,
                    ) {
                        Ok(()) => {}
                        Err(e) if e == rustix::io::Errno::EXIST => {}
                        Err(e) => return Err(rustix_error(e)),
                    }
                }
                let next = rustix::fs::openat(
                    parent,
                    name.as_str(),
                    rustix::fs::OFlags::RDONLY
                        | rustix::fs::OFlags::DIRECTORY
                        | rustix::fs::OFlags::NOFOLLOW
                        | rustix::fs::OFlags::CLOEXEC,
                    rustix::fs::Mode::empty(),
                );
                match next {
                    Ok(next) => guards.push(next),
                    Err(e) if e == rustix::io::Errno::NOENT && !create => return Ok(None),
                    Err(e) => return Err(rustix_error(e)),
                }
                path.push(name);
            }
            Ok(Some(Self { path, guards }))
        }
        #[cfg(windows)]
        {
            path.extend(names);
            if !create && !path.try_exists().map_err(fs_error)? {
                return Ok(None);
            }
            use alfars_core::fs_util::windows_worker_fs::WindowsStableDirectory;
            let guard = if create {
                WindowsStableDirectory::create_all(&path)
            } else {
                WindowsStableDirectory::open(&path)
            }
            .map_err(|e| fs_error(io::Error::other(e)))?;
            Ok(Some(Self { path, guard }))
        }
        #[cfg(not(any(target_os = "linux", windows)))]
        {
            let _ = (names, path, create);
            Err(unsupported_factor_warehouse_filesystem())
        }
    }

    #[cfg(target_os = "linux")]
    fn leaf_guard(&self) -> Result<&std::os::fd::OwnedFd, PersistenceError> {
        self.guards
            .last()
            .ok_or_else(|| integrity("checkpoint directory has no guard"))
    }

    fn read_head(&self, limit: usize) -> Result<Option<Vec<u8>>, PersistenceError> {
        #[cfg(target_os = "linux")]
        let file = {
            let directory = self.leaf_guard()?;
            let fd = match rustix::fs::openat(
                directory,
                "head",
                rustix::fs::OFlags::RDONLY
                    | rustix::fs::OFlags::NOFOLLOW
                    | rustix::fs::OFlags::CLOEXEC,
                rustix::fs::Mode::empty(),
            ) {
                Ok(fd) => fd,
                Err(e) if e == rustix::io::Errno::NOENT => return Ok(None),
                Err(e) => return Err(rustix_error(e)),
            };
            let stat = rustix::fs::fstat(&fd).map_err(rustix_error)?;
            if stat.st_nlink != 1
                || rustix::fs::FileType::from_raw_mode(stat.st_mode)
                    != rustix::fs::FileType::RegularFile
            {
                return Err(integrity("checkpoint head is not a unique regular file"));
            }
            File::from(fd)
        };
        #[cfg(windows)]
        let file = match windows::open_checkpoint_head(&self.path.join("head")) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(fs_error(e)),
        };
        #[cfg(not(any(target_os = "linux", windows)))]
        let file = open_file(self.path.join("head")).map_err(fs_error)?;
        if file.metadata().map_err(fs_error)?.len() > limit as u64 {
            return Err(PersistenceError::LimitExceeded(
                "checkpoint metadata exceeds bound".into(),
            ));
        }
        let mut bytes = Vec::new();
        file.take(limit as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(fs_error)?;
        if bytes.len() > limit {
            return Err(PersistenceError::LimitExceeded(
                "checkpoint metadata exceeds bound".into(),
            ));
        }
        Ok(Some(bytes))
    }

    fn lease(&self) -> Result<WarehouseFile, PersistenceError> {
        #[cfg(target_os = "linux")]
        {
            let directory = self.leaf_guard()?;
            let fd = rustix::fs::openat(
                directory,
                "lease",
                rustix::fs::OFlags::RDWR
                    | rustix::fs::OFlags::CREATE
                    | rustix::fs::OFlags::NOFOLLOW
                    | rustix::fs::OFlags::CLOEXEC,
                rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
            )
            .map_err(rustix_error)?;
            let stat = rustix::fs::fstat(&fd).map_err(rustix_error)?;
            if stat.st_nlink != 1
                || rustix::fs::FileType::from_raw_mode(stat.st_mode)
                    != rustix::fs::FileType::RegularFile
            {
                return Err(integrity("invalid checkpoint lease"));
            }
            Ok(File::from(fd))
        }
        #[cfg(not(target_os = "linux"))]
        {
            open_lock(&self.path.join("lease"), true).map_err(fs_error)
        }
    }

    fn write_head(&self, bytes: &[u8]) -> Result<(), PersistenceError> {
        #[cfg(target_os = "linux")]
        {
            let directory = self.leaf_guard()?;
            reconcile_reserved_temp_at(directory, ".head.tmp")?;
            let fd = rustix::fs::openat(
                directory,
                ".head.tmp",
                rustix::fs::OFlags::WRONLY
                    | rustix::fs::OFlags::CREATE
                    | rustix::fs::OFlags::EXCL
                    | rustix::fs::OFlags::NOFOLLOW
                    | rustix::fs::OFlags::CLOEXEC,
                rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
            )
            .map_err(rustix_error)?;
            let mut file = File::from(fd);
            file.write_all(bytes).map_err(fs_error)?;
            file.sync_all().map_err(fs_error)?;
            drop(file);
            rustix::fs::renameat(directory, ".head.tmp", directory, "head")
                .map_err(rustix_error)?;
            self.sync()
        }
        #[cfg(windows)]
        {
            windows::write_checkpoint_head(&self.path, bytes)
        }
        #[cfg(not(any(target_os = "linux", windows)))]
        {
            let _ = bytes;
            Err(unsupported_factor_warehouse_filesystem())
        }
    }

    fn sync(&self) -> Result<(), PersistenceError> {
        #[cfg(test)]
        if tests::FAIL_NEXT_DIRECTORY_FLUSH.with(|armed| armed.replace(false)) {
            return Err(fs_error(io::Error::other(
                "injected checkpoint directory flush failure",
            )));
        }
        #[cfg(target_os = "linux")]
        for guard in self.guards.iter().rev() {
            rustix::fs::fsync(guard).map_err(rustix_error)?;
        }
        #[cfg(windows)]
        {
            self.guard
                .sync_all()
                .map_err(|e| fs_error(io::Error::other(e)))?;
            // key, namespace, checkpoints, warehouse root.
            for ancestor in self.path.ancestors().skip(1).take(3) {
                sync_dir(ancestor)?;
            }
        }
        Ok(())
    }
}

#[cfg(all(test, any(target_os = "linux", windows)))]
mod tests {
    use super::super::local_parquet_tests::{config, context};
    use super::*;
    thread_local! { pub(super) static FAIL_NEXT_DIRECTORY_FLUSH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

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
        let manifest = old.manifest.clone();
        let old_writer = old.first_writer.clone();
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
        WarehouseForeignId::parse(hex_digest(
            Sha256::digest(b"factor-library-checkpoint-test").into(),
        ))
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
        FAIL_NEXT_DIRECTORY_FLUSH.with(|armed| armed.set(true));
        assert!(store.save_checkpoint(&key(), None, &state, &[]).is_err());
        let reopened = FactorWarehouseStore::open(&cfg).unwrap();
        FAIL_NEXT_DIRECTORY_FLUSH.with(|armed| armed.set(true));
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
        let head = CheckpointDirectory::open(&store, &checkpoint.namespace, &key(), false)
            .unwrap()
            .unwrap();
        head.write_head(&serde_json::to_vec(&value).unwrap())
            .unwrap();
        assert!(store.checkpoint(&key()).is_err());
    }
}

#[cfg(not(target_os = "linux"))]
pub(super) fn collect_reachable_checkpoints(
    store: &FactorWarehouseStore,
    reachable: &mut ExternalLineSorter,
    heads: &mut Canonical,
) -> Result<(), PersistenceError> {
    let root = store.root_join("checkpoints");
    if !root.try_exists().map_err(fs_error)? {
        return Ok(());
    }
    #[cfg(windows)]
    let _root_guard = alfars_core::fs_util::windows_worker_fs::WindowsStableDirectory::open(&root)
        .map_err(|e| fs_error(io::Error::other(e)))?;
    let mut ordered_heads = ExternalLineSorter::new(
        &reachable.directory,
        "checkpoint-heads",
        store.inner.config.max_query_rows,
    );
    for namespace in fs::read_dir(&root).map_err(fs_error)? {
        let namespace = namespace.map_err(fs_error)?;
        let namespace_name = namespace
            .file_name()
            .into_string()
            .map_err(|_| integrity("invalid checkpoint namespace directory"))?;
        validate_sha256_hex(&namespace_name, "checkpoint namespace")?;
        #[cfg(target_os = "linux")]
        validate_owned_directory(&store.inner.canonical_root, &namespace.path())?;
        #[cfg(windows)]
        let _namespace_guard =
            alfars_core::fs_util::windows_worker_fs::WindowsStableDirectory::open(
                &namespace.path(),
            )
            .map_err(|e| fs_error(io::Error::other(e)))?;
        for key in fs::read_dir(namespace.path()).map_err(fs_error)? {
            let key = key.map_err(fs_error)?;
            let key_id = WarehouseForeignId::parse(
                key.file_name()
                    .into_string()
                    .map_err(|_| integrity("invalid checkpoint key"))?,
            )?;
            #[cfg(target_os = "linux")]
            validate_owned_directory(&store.inner.canonical_root, &key.path())?;
            #[cfg(windows)]
            let _key_guard =
                alfars_core::fs_util::windows_worker_fs::WindowsStableDirectory::open(&key.path())
                    .map_err(|e| fs_error(io::Error::other(e)))?;
            // Decode only the bounded head to find its own namespace; the exact
            // owner open below checks the directory identity and canonical bytes.
            let path = key.path().join("head");
            if !path.try_exists().map_err(fs_error)? {
                continue;
            }
            let mut bytes = Vec::new();
            open_file(&path)
                .map_err(fs_error)?
                .take(store.inner.config.max_batch_metadata_bytes as u64 + 1)
                .read_to_end(&mut bytes)
                .map_err(fs_error)?;
            if bytes.len() > store.inner.config.max_batch_metadata_bytes {
                return Err(integrity("checkpoint head exceeds bound"));
            }
            let decoded: WarehouseCheckpoint =
                serde_json::from_slice(&bytes).map_err(|e| integrity(e.to_string()))?;
            decoded.refuse_ungranted_execution_artifacts()?;
            if namespace_key(&decoded.namespace)? != namespace_name {
                return Err(PersistenceError::FingerprintMismatch);
            }
            let checkpoint = store
                .read_checkpoint_at(&decoded.namespace, &key_id)?
                .ok_or(PersistenceError::NotFound)?;
            ordered_heads.push(format!(
                "{}:{}:{}",
                namespace_name, key_id, checkpoint.deterministic_fingerprint
            ))?;
            for manifest in std::iter::once(&checkpoint.state).chain(&checkpoint.artifacts) {
                reachable.push(manifest.id.as_str().to_string())?;
            }
        }
    }
    let ordered_path = ordered_heads.finish()?;
    let mut reader = BufReader::new(open_file(ordered_path).map_err(fs_error)?);
    while let Some(line) = read_sort_line(&mut reader)? {
        heads.string(&line)?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
pub(super) fn collect_reachable_checkpoints(
    store: &FactorWarehouseStore,
    reachable: &mut ExternalLineSorter,
    heads: &mut Canonical,
) -> Result<(), PersistenceError> {
    let root = open_directory_nofollow(&store.inner.canonical_root)?;
    let Some(checkpoints) = checkpoint_child(&root, std::ffi::OsStr::new("checkpoints"))? else {
        return Ok(());
    };
    let mut ordered_heads = ExternalLineSorter::new(
        &reachable.directory,
        "checkpoint-heads",
        store.inner.config.max_query_rows,
    );
    let mut namespaces = rustix::fs::Dir::read_from(&checkpoints).map_err(rustix_error)?;
    for namespace in &mut namespaces {
        let namespace = namespace.map_err(rustix_error)?;
        let namespace_name = namespace
            .file_name()
            .to_str()
            .map_err(|_| integrity("invalid checkpoint namespace"))?;
        if namespace_name == "." || namespace_name == ".." {
            continue;
        }
        validate_sha256_hex(namespace_name, "checkpoint namespace")?;
        let namespace_fd = checkpoint_child(&checkpoints, std::ffi::OsStr::new(namespace_name))?
            .ok_or(PersistenceError::NotFound)?;
        let mut keys = rustix::fs::Dir::read_from(&namespace_fd).map_err(rustix_error)?;
        for key in &mut keys {
            let key = key.map_err(rustix_error)?;
            let key_name = key
                .file_name()
                .to_str()
                .map_err(|_| integrity("invalid checkpoint key"))?;
            if key_name == "." || key_name == ".." {
                continue;
            }
            let key_id = WarehouseForeignId::parse(key_name.to_string())?;
            let key_fd = checkpoint_child(&namespace_fd, std::ffi::OsStr::new(key_name))?
                .ok_or(PersistenceError::NotFound)?;
            let directory = CheckpointDirectory {
                path: store
                    .root_join("checkpoints")
                    .join(namespace_name)
                    .join(key_name),
                guards: vec![
                    rustix::io::dup(&root).map_err(rustix_error)?,
                    rustix::io::dup(&checkpoints).map_err(rustix_error)?,
                    rustix::io::dup(&namespace_fd).map_err(rustix_error)?,
                    key_fd,
                ],
            };
            let Some(bytes) = directory.read_head(store.inner.config.max_batch_metadata_bytes)?
            else {
                continue;
            };
            let checkpoint: WarehouseCheckpoint =
                serde_json::from_slice(&bytes).map_err(|e| integrity(e.to_string()))?;
            checkpoint.validate()?;
            if checkpoint.key != key_id
                || namespace_key(&checkpoint.namespace)? != namespace_name
                || serde_json::to_vec(&checkpoint).map_err(|e| integrity(e.to_string()))? != bytes
            {
                return Err(PersistenceError::FingerprintMismatch);
            }
            store.finish_checkpoint_recovery(&checkpoint, &directory)?;
            ordered_heads.push(format!(
                "{}:{}:{}",
                namespace_name, key_id, checkpoint.deterministic_fingerprint
            ))?;
            for manifest in std::iter::once(&checkpoint.state).chain(&checkpoint.artifacts) {
                reachable.push(manifest.id.as_str().to_string())?;
            }
        }
    }
    let ordered_path = ordered_heads.finish()?;
    let mut reader = BufReader::new(open_file(ordered_path).map_err(fs_error)?);
    while let Some(line) = read_sort_line(&mut reader)? {
        heads.string(&line)?;
    }
    Ok(())
}

// CR-183a whole-head materialization. The JSON proxy and input remain charged
// while final carriers are reserved. Strings move; only dropped proxy carriers
// and keys are released. Errors terminate the operation and drop its owners.
fn execution_json_object(
    value: alfars_core::resource::BoundedJsonValue,
    count: usize,
) -> Result<
    (
        std::vec::IntoIter<(String, alfars_core::resource::BoundedJsonValue)>,
        usize,
    ),
    PersistenceError,
> {
    let alfars_core::resource::BoundedJsonValue::Object(entries) = value else {
        return Err(integrity("checkpoint JSON object required"));
    };
    let entries = entries.into_entries();
    if entries.len() != count {
        return Err(integrity("checkpoint JSON field count differs"));
    }
    let bytes = execution_mul(
        entries.capacity(),
        std::mem::size_of::<(String, alfars_core::resource::BoundedJsonValue)>(),
    )?;
    Ok((entries.into_iter(), bytes))
}

fn execution_json_field(
    fields: &mut std::vec::IntoIter<(String, alfars_core::resource::BoundedJsonValue)>,
    expected: &str,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<alfars_core::resource::BoundedJsonValue, PersistenceError> {
    let (key, value) = fields
        .next()
        .ok_or_else(|| integrity("checkpoint JSON field absent"))?;
    if key != expected {
        return Err(integrity("checkpoint JSON field differs"));
    }
    let key_capacity = key.capacity();
    drop(key);
    ledger.release(key_capacity);
    Ok(value)
}

fn execution_json_string(
    value: alfars_core::resource::BoundedJsonValue,
) -> Result<String, PersistenceError> {
    match value {
        alfars_core::resource::BoundedJsonValue::String(value) => Ok(value),
        _ => Err(integrity("checkpoint JSON string required")),
    }
}

fn execution_json_unsigned(
    value: alfars_core::resource::BoundedJsonValue,
) -> Result<u64, PersistenceError> {
    match value {
        alfars_core::resource::BoundedJsonValue::Number(value) => value
            .as_u64()
            .ok_or_else(|| integrity("checkpoint JSON unsigned integer required")),
        _ => Err(integrity("checkpoint JSON unsigned integer required")),
    }
}

fn execution_json_array<T>(
    value: alfars_core::resource::BoundedJsonValue,
    ledger: &mut alfars_core::resource::AllocationLedger,
    mut decode: impl FnMut(
        alfars_core::resource::BoundedJsonValue,
        &mut alfars_core::resource::AllocationLedger,
    ) -> Result<T, PersistenceError>,
) -> Result<Vec<T>, PersistenceError> {
    let alfars_core::resource::BoundedJsonValue::Array(values) = value else {
        return Err(integrity("checkpoint JSON array required"));
    };
    let proxy_bytes = execution_mul(
        values.capacity(),
        std::mem::size_of::<alfars_core::resource::BoundedJsonValue>(),
    )?;
    let mut decoded = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut decoded,
        values.len(),
        "execution checkpoint typed array",
    )
    .map_err(|_| execution_limit())?;
    for value in values {
        decoded.push(decode(value, ledger)?);
    }
    // The IntoIter and its backing allocation have dropped after the loop.
    ledger.release(proxy_bytes);
    Ok(decoded)
}

fn execution_manifest_from_proxy(
    value: alfars_core::resource::BoundedJsonValue,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<WarehouseArtifactManifest, PersistenceError> {
    let (mut fields, proxy_bytes) = execution_json_object(value, 9)?;
    let artifact_kind =
        execution_json_string(execution_json_field(&mut fields, "artifact_kind", ledger)?)?;
    let complete_payload_sha256 = execution_json_string(execution_json_field(
        &mut fields,
        "complete_payload_sha256",
        ledger,
    )?)?;
    let format_version = u16::try_from(execution_json_unsigned(execution_json_field(
        &mut fields,
        "format_version",
        ledger,
    )?)?)
    .map_err(|_| integrity("checkpoint manifest version overflow"))?;
    let id = WarehouseArtifactId::parse(execution_json_string(execution_json_field(
        &mut fields,
        "id",
        ledger,
    )?)?)?;
    let ordered_chunk_hashes = execution_json_array(
        execution_json_field(&mut fields, "ordered_chunk_hashes", ledger)?,
        ledger,
        |value, _| execution_json_string(value),
    )?;
    let semantic_version = execution_json_string(execution_json_field(
        &mut fields,
        "semantic_version",
        ledger,
    )?)?;
    let source_fingerprint = execution_json_string(execution_json_field(
        &mut fields,
        "source_fingerprint",
        ledger,
    )?)?;
    let storage_format =
        execution_json_string(execution_json_field(&mut fields, "storage_format", ledger)?)?;
    let total_uncompressed_bytes = execution_json_unsigned(execution_json_field(
        &mut fields,
        "total_uncompressed_bytes",
        ledger,
    )?)?;
    drop(fields);
    ledger.release(proxy_bytes);
    let manifest = WarehouseArtifactManifest {
        format_version,
        id,
        artifact_kind,
        semantic_version,
        storage_format,
        ordered_chunk_hashes,
        total_uncompressed_bytes,
        complete_payload_sha256,
        source_fingerprint,
    };
    execution_validate_manifest(&manifest)?;
    Ok(manifest)
}

fn execution_checkpoint_from_proxy(
    value: alfars_core::resource::BoundedJsonValue,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<WarehouseCheckpoint, PersistenceError> {
    let (mut fields, proxy_bytes) = execution_json_object(value, 8)?;
    let artifacts = execution_json_array(
        execution_json_field(&mut fields, "artifacts", ledger)?,
        ledger,
        execution_manifest_from_proxy,
    )?;
    let deterministic_fingerprint = execution_json_string(execution_json_field(
        &mut fields,
        "deterministic_fingerprint",
        ledger,
    )?)?;
    let format_version = u16::try_from(execution_json_unsigned(execution_json_field(
        &mut fields,
        "format_version",
        ledger,
    )?)?)
    .map_err(|_| integrity("checkpoint version overflow"))?;
    let key = WarehouseForeignId::parse(execution_json_string(execution_json_field(
        &mut fields,
        "key",
        ledger,
    )?)?)?;
    let namespace = execution_json_string(execution_json_field(&mut fields, "namespace", ledger)?)?;
    let previous_fingerprint =
        match execution_json_field(&mut fields, "previous_fingerprint", ledger)? {
            alfars_core::resource::BoundedJsonValue::Null => None,
            value => Some(execution_json_string(value)?),
        };
    let revision = execution_json_unsigned(execution_json_field(&mut fields, "revision", ledger)?)?;
    let state =
        execution_manifest_from_proxy(execution_json_field(&mut fields, "state", ledger)?, ledger)?;
    drop(fields);
    ledger.release(proxy_bytes);
    let checkpoint = WarehouseCheckpoint {
        format_version,
        namespace,
        key,
        revision,
        previous_fingerprint,
        state,
        artifacts,
        deterministic_fingerprint,
    };
    execution_validate_checkpoint(&checkpoint)?;
    Ok(checkpoint)
}

pub(super) fn execution_validate_manifest(
    manifest: &WarehouseArtifactManifest,
) -> Result<(), PersistenceError> {
    if manifest.format_version != WAREHOUSE_FORMAT_VERSION
        || manifest.storage_format != ARTIFACT_STORAGE_FORMAT
    {
        return Err(integrity("unsupported checkpoint artifact manifest format"));
    }
    if manifest.ordered_chunk_hashes.is_empty() {
        return Err(integrity("invalid ordered artifact chunk hashes"));
    }
    for hash in &manifest.ordered_chunk_hashes {
        validate_sha256_hex(hash, "chunk hash")?;
    }
    validate_sha256_hex(&manifest.complete_payload_sha256, "complete payload hash")?;
    let chunks = manifest
        .total_uncompressed_bytes
        .div_ceil(ARTIFACT_CHUNK_BYTES as u64)
        .max(1);
    if u64::try_from(manifest.ordered_chunk_hashes.len()).ok() != Some(chunks) {
        return Err(integrity("artifact chunk count does not match byte length"));
    }
    let mut canonical = Canonical::domain(b"alfars.warehouse-artifact\0");
    canonical.string(&manifest.artifact_kind)?;
    canonical.string(&manifest.semantic_version)?;
    canonical.string(&manifest.source_fingerprint)?;
    canonical.u64(manifest.total_uncompressed_bytes);
    canonical.string(&manifest.complete_payload_sha256)?;
    if !execution_digest_matches(canonical.finish(), manifest.id.as_str()) {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok(())
}

fn execution_checkpoint_digest(
    checkpoint: &WarehouseCheckpoint,
) -> Result<[u8; 32], PersistenceError> {
    let mut sink = alfars_core::resource::Sha256Sink::new();
    serde_json::to_writer(
        &mut sink,
        &(
            "alfars.warehouse-checkpoint.v1",
            checkpoint.format_version,
            &checkpoint.namespace,
            &checkpoint.key,
            checkpoint.revision,
            &checkpoint.previous_fingerprint,
            &checkpoint.state,
            &checkpoint.artifacts,
        ),
    )
    .map_err(|_| integrity("checkpoint fingerprint serialization failed"))?;
    Ok(sink.finish().1)
}

fn execution_validate_checkpoint(checkpoint: &WarehouseCheckpoint) -> Result<(), PersistenceError> {
    if checkpoint.format_version != 1
        || checkpoint.revision == 0
        || checkpoint.namespace.is_empty()
        || (checkpoint.revision == 1) != checkpoint.previous_fingerprint.is_none()
        || !execution_digest_matches(
            execution_checkpoint_digest(checkpoint)?,
            &checkpoint.deterministic_fingerprint,
        )
    {
        return Err(integrity(
            "invalid checkpoint version, revision or fingerprint",
        ));
    }
    if let Some(previous) = &checkpoint.previous_fingerprint {
        validate_sha256_hex(previous, "checkpoint predecessor")?;
    }
    execution_validate_manifest(&checkpoint.state)?;
    if is_query_index_artifact(&checkpoint.state.artifact_kind) {
        return Err(integrity("checkpoint state cannot be a query index"));
    }
    if checkpoint
        .artifacts
        .windows(2)
        .any(|pair| pair[0].id >= pair[1].id)
    {
        return Err(integrity("checkpoint artifact roster is not canonical"));
    }
    for manifest in &checkpoint.artifacts {
        execution_validate_manifest(manifest)?;
        if is_query_index_artifact(&manifest.artifact_kind) || manifest.id == checkpoint.state.id {
            return Err(integrity(
                "checkpoint has duplicate or query-index artifacts",
            ));
        }
    }
    Ok(())
}

struct ExecutionJsonEquality<'a> {
    expected: &'a [u8],
    offset: usize,
}

impl Write for ExecutionJsonEquality<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let end = self
            .offset
            .checked_add(bytes.len())
            .ok_or(io::ErrorKind::InvalidData)?;
        if self.expected.get(self.offset..end) != Some(bytes) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        self.offset = end;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn execution_decode_checkpoint(
    input: &[u8],
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<WarehouseCheckpoint, PersistenceError> {
    ledger
        .charge_capacity(
            "execution checkpoint inline owner",
            std::mem::size_of::<WarehouseCheckpoint>(),
        )
        .map_err(|_| execution_limit())?;
    let limit = input.len().max(1);
    // The shared parser accounts retained capacities, not a moving realloc's
    // old-plus-new overlap. Partition this remaining grant before calling it:
    // one half bounds all retained parser owners; the other is exclusively
    // reserved for the single allocation in flight. No other allocation can
    // spend either half until the parser returns and its frame stack drops.
    let parser_limit = ledger
        .limit()
        .checked_sub(ledger.current())
        .ok_or_else(execution_limit)?
        / 2;
    if parser_limit == 0 {
        return Err(execution_limit());
    }
    let parser_phase = execution_mul(2, parser_limit)?;
    ledger
        .charge_capacity(
            "execution checkpoint parser plus realloc overlap",
            parser_phase,
        )
        .map_err(|_| execution_limit())?;
    let mut parser_ledger = alfars_core::resource::AllocationLedger::new(parser_limit);
    let parsed = alfars_core::resource::parse_bounded_json(
        input,
        alfars_core::resource::BoundedJsonLimits {
            max_input_bytes: limit,
            max_depth: 5,
            max_string_bytes: limit,
            max_number_bytes: 20,
            max_container_entries: limit,
            max_total_entries: limit,
            max_total_values: limit,
        },
        &mut parser_ledger,
    );
    // On return the only successful parser owner is the complete proxy. On
    // error all parser owners are dropped. Settle that actual capacity before
    // allowing typed-output allocation from the parent ledger again.
    let proxy = match parsed {
        Ok(proxy) => {
            ledger.release(parser_phase);
            ledger
                .charge_capacity(
                    "execution checkpoint retained JSON proxy",
                    parser_ledger.current(),
                )
                .map_err(|_| execution_limit())?;
            proxy
        }
        Err(error) => {
            ledger.release(parser_phase);
            return Err(if error.allocation().is_some() {
                execution_limit()
            } else {
                integrity("invalid bounded checkpoint JSON")
            });
        }
    };
    let checkpoint = execution_checkpoint_from_proxy(proxy, ledger)?;
    let mut equality = ExecutionJsonEquality {
        expected: input,
        offset: 0,
    };
    serde_json::to_writer(&mut equality, &checkpoint)
        .map_err(|_| PersistenceError::FingerprintMismatch)?;
    if equality.offset != input.len() {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok(checkpoint)
}

#[cfg(all(test, any(target_os = "linux", windows)))]
pub(super) fn execution_probe_genuine_decode_boundary(
    store: &FactorWarehouseStore,
    key: &WarehouseForeignId,
    expected: &WarehouseCheckpoint,
    additional_bytes: usize,
) {
    let mut input_ledger = alfars_core::resource::AllocationLedger::new(additional_bytes);
    let directory = CheckpointDirectory::open_execution(
        store,
        &store.inner.config.research_namespace,
        key,
        false,
        &mut input_ledger,
    )
    .unwrap()
    .unwrap();
    let input = directory
        .read_head_execution(
            store.inner.config.max_batch_metadata_bytes,
            &mut input_ledger,
        )
        .unwrap()
        .unwrap();
    let directory_owned = directory.execution_owned_bytes().unwrap();
    drop(directory);
    input_ledger.release(directory_owned);
    let input_owned = execution_add(std::mem::size_of::<Vec<u8>>(), input.capacity()).unwrap();
    assert_eq!(input_ledger.current(), input_owned);
    let available = additional_bytes.checked_sub(input_owned).unwrap();
    let inline = std::mem::size_of::<WarehouseCheckpoint>();
    let (parser_peak, typed_peak) = {
        let parser_limit = available.checked_sub(inline).unwrap() / 2;
        let parser_phase = execution_mul(2, parser_limit).unwrap();
        input_ledger
            .charge_capacity("genuine decode inline measurement", inline)
            .unwrap();
        input_ledger
            .charge_capacity("genuine decode parser overlap measurement", parser_phase)
            .unwrap();
        let mut parser_ledger = alfars_core::resource::AllocationLedger::new(parser_limit);
        let limit = input.len().max(1);
        let proxy = alfars_core::resource::parse_bounded_json(
            &input,
            alfars_core::resource::BoundedJsonLimits {
                max_input_bytes: limit,
                max_depth: 5,
                max_string_bytes: limit,
                max_number_bytes: 20,
                max_container_entries: limit,
                max_total_entries: limit,
                max_total_values: limit,
            },
            &mut parser_ledger,
        )
        .unwrap();
        let parser_peak = parser_ledger.peak();
        let mut typed = alfars_core::resource::AllocationLedger::new(available);
        typed
            .charge_capacity(
                "genuine decode inline and actual proxy",
                execution_add(inline, parser_ledger.current()).unwrap(),
            )
            .unwrap();
        // Transfer the same proxy between exclusive phase ledgers. No owner is
        // cloned, and the parser frame stack has dropped before this transfer.
        input_ledger.release(inline + parser_phase);
        let measured = execution_checkpoint_from_proxy(proxy, &mut typed).unwrap();
        let mut equality = ExecutionJsonEquality {
            expected: &input,
            offset: 0,
        };
        serde_json::to_writer(&mut equality, &measured).unwrap();
        assert_eq!(equality.offset, input.len());
        assert_eq!(&measured, expected);
        assert_eq!(
            typed.current(),
            measured.retained_allocation_bytes().unwrap()
        );
        // All measured proxy/typed owners drop on leaving this block. The
        // input remains charged separately across both production attempts.
        (parser_peak, typed.peak())
    };
    let exact = execution_add(inline, execution_mul(2, parser_peak).unwrap())
        .unwrap()
        .max(typed_peak);
    assert!(exact != 0 && exact <= available);
    let mut enough = alfars_core::resource::AllocationLedger::new(exact);
    let decoded = execution_decode_checkpoint(&input, &mut enough).unwrap();
    assert_eq!(&decoded, expected);
    assert_eq!(
        enough.current(),
        decoded.retained_allocation_bytes().unwrap()
    );
    drop(decoded);
    let mut short = alfars_core::resource::AllocationLedger::new(exact - 1);
    assert!(matches!(
        execution_decode_checkpoint(&input, &mut short),
        Err(PersistenceError::LimitExceeded(_))
    ));
    eprintln!(
        "genuine checkpoint decode boundary: parser={parser_peak} typed={typed_peak} additional={exact}"
    );
}

impl WarehouseCheckpointLease {
    pub fn retained_allocation_bytes(&self) -> Result<usize, PersistenceError> {
        let bytes = std::mem::size_of::<Self>();
        #[cfg(windows)]
        let bytes = match &self.file {
            Some(file) => execution_add(bytes, file.retained_heap_bytes()?)?,
            None => bytes,
        };
        Ok(bytes)
    }
}

impl WarehouseCheckpoint {
    pub fn retained_allocation_bytes(&self) -> Result<usize, PersistenceError> {
        let mut bytes = execution_sum(&[
            std::mem::size_of::<Self>(),
            self.namespace.capacity(),
            self.key.heap_capacity(),
            self.previous_fingerprint
                .as_ref()
                .map_or(0, String::capacity),
            self.deterministic_fingerprint.capacity(),
            execution_manifest_heap(&self.state)?,
            execution_mul(
                self.artifacts.capacity(),
                std::mem::size_of::<WarehouseArtifactManifest>(),
            )?,
        ])?;
        for manifest in &self.artifacts {
            bytes = execution_add(bytes, execution_manifest_heap(manifest)?)?;
        }
        Ok(bytes)
    }
}

fn execution_checkpoint_successor(
    namespace: &str,
    key: &WarehouseForeignId,
    revision: u64,
    previous: Option<&str>,
    state: &PreparedArtifact,
    artifacts: &[PreparedArtifact],
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<WarehouseCheckpoint, PersistenceError> {
    ledger
        .charge_capacity(
            "execution successor inline",
            std::mem::size_of::<WarehouseCheckpoint>(),
        )
        .map_err(|_| execution_limit())?;
    let mut roster = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut roster,
        artifacts.len(),
        "execution successor roster",
    )
    .map_err(|_| execution_limit())?;
    for artifact in artifacts {
        roster.push(execution_clone_manifest(&artifact.manifest, ledger)?);
    }
    roster.sort_unstable_by(|left, right| left.id.cmp(&right.id));
    let mut checkpoint = WarehouseCheckpoint {
        format_version: 1,
        namespace: execution_string(namespace, ledger)?,
        key: WarehouseForeignId::parse(execution_string(key.as_str(), ledger)?)?,
        revision,
        previous_fingerprint: previous
            .map(|text| execution_string(text, ledger))
            .transpose()?,
        state: execution_clone_manifest(&state.manifest, ledger)?,
        artifacts: roster,
        deterministic_fingerprint: String::new(),
    };
    checkpoint.deterministic_fingerprint =
        execution_hex_string(execution_checkpoint_digest(&checkpoint)?, ledger)?;
    execution_validate_checkpoint(&checkpoint)?;
    Ok(checkpoint)
}

fn execution_checkpoint_output(
    checkpoint: &WarehouseCheckpoint,
    metadata_limit: usize,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<Vec<u8>, PersistenceError> {
    let length = alfars_core::resource::canonical_json_exact_len(checkpoint)
        .map_err(|_| execution_limit())?;
    if length > metadata_limit {
        return Err(execution_limit());
    }
    ledger
        .charge_capacity(
            "execution checkpoint output header",
            std::mem::size_of::<Vec<u8>>(),
        )
        .map_err(|_| execution_limit())?;
    let mut output = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut output,
        length,
        "execution checkpoint output",
    )
    .map_err(|_| execution_limit())?;
    output.resize(length, 0);
    let written = alfars_core::resource::canonical_json_write_to(checkpoint, &mut output)
        .map_err(|_| integrity("checkpoint canonical write failed"))?;
    if written != length {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok(output)
}

#[cfg(windows)]
impl CheckpointDirectory {
    fn open_execution(
        store: &FactorWarehouseStore,
        namespace: &str,
        key: &WarehouseForeignId,
        create: bool,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<Option<Self>, PersistenceError> {
        use alfars_core::fs_util::windows_worker_fs::WindowsStableDirectory;
        let start = ledger.current();
        let result = (|| {
            let name_headers = std::mem::size_of::<[String; 3]>();
            let hash_scratch = execution_add(std::mem::size_of::<Canonical>(), 64)?;
            ledger
                .charge_capacity("execution checkpoint name headers", name_headers)
                .map_err(|_| execution_limit())?;
            ledger
                .charge_capacity("execution checkpoint namespace hash", hash_scratch)
                .map_err(|_| execution_limit())?;
            let namespace_name = {
                let mut canonical = Canonical::domain(b"alfars.namespace-head-key\0");
                canonical.string(namespace)?;
                execution_hex_string(canonical.finish(), ledger)?
            };
            ledger.release(hash_scratch);
            let names = [
                execution_string("checkpoints", ledger)?,
                namespace_name,
                execution_string(key.as_str(), ledger)?,
            ];
            let path = execution_native_path(
                &store.inner.canonical_root,
                &[&names[0], &names[1], &names[2]],
                ledger,
            )?;
            let opened = if create {
                WindowsStableDirectory::create_all_execution(&path, ledger)
            } else {
                WindowsStableDirectory::open_execution(&path, ledger)
            }
            .map_err(windows::execution_directory_error);
            let guard = match opened {
                Ok(guard) => guard,
                Err(PersistenceError::NotFound) if !create => return Ok(None),
                Err(error) => return Err(error),
            };
            let names_bytes = execution_sum(&[
                name_headers,
                names[0].capacity(),
                names[1].capacity(),
                names[2].capacity(),
            ])?;
            drop(names);
            ledger.release(names_bytes);
            // Field headers have already been charged by their constructors.
            let padding = std::mem::size_of::<Self>()
                .checked_sub(std::mem::size_of::<PathBuf>())
                .and_then(|bytes| bytes.checked_sub(std::mem::size_of::<WindowsStableDirectory>()))
                .ok_or_else(execution_limit)?;
            ledger
                .charge_capacity("execution checkpoint directory padding", padding)
                .map_err(|_| execution_limit())?;
            Ok(Some(Self { path, guard }))
        })();
        if !matches!(result, Ok(Some(_))) {
            ledger.release(ledger.current() - start);
        }
        result
    }

    fn execution_owned_bytes(&self) -> Result<usize, PersistenceError> {
        let guard_heap = self
            .guard
            .retained_allocation_bytes()
            .map_err(|error| fs_error(io::Error::other(error)))?
            .checked_sub(std::mem::size_of::<
                alfars_core::fs_util::windows_worker_fs::WindowsStableDirectory,
            >())
            .ok_or_else(execution_limit)?;
        execution_sum(&[
            std::mem::size_of::<Self>(),
            self.path.capacity(),
            guard_heap,
        ])
    }

    fn read_head_execution(
        &self,
        limit: usize,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<Option<Vec<u8>>, PersistenceError> {
        let start = ledger.current();
        let result = (|| {
            let path = execution_native_path(&self.path, &["head"], ledger)?;
            let Some(mut file) = execution_native_open_head_optional(&path, ledger)? else {
                return Ok(None);
            };
            let length = usize::try_from(execution_native_file_length(&file, ledger)?)
                .map_err(|_| execution_limit())?;
            if length > limit {
                return Err(execution_limit());
            }
            ledger
                .charge_capacity(
                    "execution head input header",
                    std::mem::size_of::<Vec<u8>>(),
                )
                .map_err(|_| execution_limit())?;
            let mut input = Vec::new();
            alfars_core::resource::reserve_vec_exact(
                ledger,
                &mut input,
                length,
                "execution head exact input",
            )
            .map_err(|_| execution_limit())?;
            input.resize(length, 0);
            file.read_exact(&mut input).map_err(fs_error)?;
            let mut trailing = [0_u8; 1];
            if file.read(&mut trailing).map_err(fs_error)? != 0 {
                return Err(PersistenceError::FingerprintMismatch);
            }
            self.guard
                .revalidate_execution(ledger)
                .map_err(windows::execution_directory_error)?;
            let release = execution_sum(&[
                std::mem::size_of::<PathBuf>(),
                path.capacity(),
                execution_native_file_owned(&file)?,
            ])?;
            drop(file);
            drop(path);
            ledger.release(release);
            Ok(Some(input))
        })();
        if !matches!(result, Ok(Some(_))) {
            ledger.release(ledger.current() - start);
        }
        result
    }

    fn sync_execution(
        &self,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<(), PersistenceError> {
        #[cfg(test)]
        if tests::FAIL_NEXT_DIRECTORY_FLUSH.with(|armed| armed.replace(false)) {
            return Err(fs_error(io::Error::other(
                "injected checkpoint directory flush failure",
            )));
        }
        self.guard
            .sync_all_execution(ledger)
            .map_err(windows::execution_directory_error)?;
        // Preserve the original key -> namespace -> checkpoints -> root flush.
        for ancestor in self.path.ancestors().skip(1).take(3) {
            execution_native_sync_dir(ancestor, ledger)?;
        }
        Ok(())
    }
}

#[cfg(any(target_os = "linux", windows))]
impl FactorWarehouseStore {
    pub fn execution_checkpoint_lease(
        &self,
        key: &WarehouseForeignId,
        additional_bytes: usize,
    ) -> Result<WarehouseCheckpointLease, PersistenceError> {
        let mut ledger = alfars_core::resource::AllocationLedger::new(additional_bytes);
        self.execution_verify_initialized(&mut ledger)?;
        let directory = CheckpointDirectory::open_execution(
            self,
            &self.inner.config.research_namespace,
            key,
            true,
            &mut ledger,
        )?
        .ok_or(PersistenceError::NotFound)?;
        let path = execution_native_path(&directory.path, &["lease"], &mut ledger)?;
        let file = execution_native_open_lock(&path, true, &mut ledger)?;
        file.try_lock().map_err(|error| match error {
            std::fs::TryLockError::WouldBlock => PersistenceError::WriterBusy,
            std::fs::TryLockError::Error(error) => fs_error(error),
        })?;
        execution_native_sync_file(&file, &mut ledger)?;
        directory.sync_execution(&mut ledger)?;
        // The File header moves into the Option field; only any added inline
        // layout must be admitted beside its already charged parent graph.
        ledger
            .charge_capacity(
                "execution lease inline layout",
                std::mem::size_of::<WarehouseCheckpointLease>()
                    .checked_sub(std::mem::size_of::<WarehouseFile>())
                    .ok_or_else(execution_limit)?,
            )
            .map_err(|_| execution_limit())?;
        let lease = WarehouseCheckpointLease { file: Some(file) };
        let release = execution_sum(&[
            directory.execution_owned_bytes()?,
            std::mem::size_of::<PathBuf>(),
            path.capacity(),
        ])?;
        drop(path);
        drop(directory);
        ledger.release(release);
        if lease.retained_allocation_bytes()? != ledger.current() {
            return Err(execution_limit());
        }
        #[cfg(test)]
        EXECUTION_LEASE_PEAK.with(|peak| peak.set(ledger.peak()));
        Ok(lease)
    }

    pub fn execution_checkpoint(
        &self,
        key: &WarehouseForeignId,
        additional_bytes: usize,
    ) -> Result<Option<WarehouseCheckpoint>, PersistenceError> {
        let mut ledger = alfars_core::resource::AllocationLedger::new(additional_bytes);
        self.execution_verify_initialized(&mut ledger)?;
        let checkpoint = self.read_execution_checkpoint_at(key, &mut ledger)?;
        #[cfg(test)]
        EXECUTION_LOOKUP_PEAK.with(|peak| peak.set(ledger.peak()));
        Ok(checkpoint)
    }

    fn read_execution_checkpoint_at(
        &self,
        key: &WarehouseForeignId,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<Option<WarehouseCheckpoint>, PersistenceError> {
        let start = ledger.current();
        let result = (|| {
            let Some(directory) = CheckpointDirectory::open_execution(
                self,
                &self.inner.config.research_namespace,
                key,
                false,
                ledger,
            )?
            else {
                return Ok(None);
            };
            let Some(input) = directory
                .read_head_execution(self.inner.config.max_batch_metadata_bytes, ledger)?
            else {
                return Ok(None);
            };
            let checkpoint = execution_decode_checkpoint(&input, ledger)?;
            if checkpoint.namespace != self.inner.config.research_namespace
                || checkpoint.key != *key
            {
                return Err(PersistenceError::FingerprintMismatch);
            }
            let input_owned = execution_add(std::mem::size_of::<Vec<u8>>(), input.capacity())?;
            drop(input);
            ledger.release(input_owned);
            self.finish_execution_checkpoint_recovery(&checkpoint, &directory, ledger)?;
            let directory_owned = directory.execution_owned_bytes()?;
            drop(directory);
            ledger.release(directory_owned);
            if ledger
                .current()
                .checked_sub(start)
                .ok_or_else(execution_limit)?
                != checkpoint.retained_allocation_bytes()?
            {
                return Err(execution_limit());
            }
            Ok(Some(checkpoint))
        })();
        if !matches!(result, Ok(Some(_))) {
            ledger.release(ledger.current() - start);
        }
        result
    }

    fn sync_execution_checkpoint_ancestors(
        &self,
        mut path: &Path,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<(), PersistenceError> {
        if !path.starts_with(&self.inner.canonical_root) {
            return Err(integrity("checkpoint flush escapes warehouse"));
        }
        loop {
            execution_native_sync_dir(path, ledger)?;
            if path == self.inner.canonical_root {
                return Ok(());
            }
            path = path
                .parent()
                .ok_or_else(|| integrity("checkpoint ancestor missing"))?;
        }
    }

    fn finish_execution_checkpoint_recovery(
        &self,
        checkpoint: &WarehouseCheckpoint,
        directory: &CheckpointDirectory,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<(), PersistenceError> {
        for manifest in std::iter::once(&checkpoint.state).chain(&checkpoint.artifacts) {
            let path =
                self.execution_artifact_path(&manifest.id, &manifest.artifact_kind, ledger)?;
            let file = execution_native_open_file(&path, ledger)?;
            self.sync_execution_checkpoint_ancestors(
                path.parent()
                    .ok_or_else(|| integrity("artifact parent absent"))?,
                ledger,
            )?;
            let release = execution_sum(&[
                std::mem::size_of::<PathBuf>(),
                path.capacity(),
                execution_native_file_owned(&file)?,
            ])?;
            drop(file);
            drop(path);
            ledger.release(release);
        }
        directory.sync_execution(ledger)
    }
}

#[cfg(any(target_os = "linux", windows))]
impl FactorWarehouseStore {
    pub fn save_execution_checkpoint(
        &self,
        key: &WarehouseForeignId,
        expected_previous: Option<&str>,
        state: &PreparedArtifact,
        artifacts: &[PreparedArtifact],
        additional_bytes: usize,
    ) -> Result<WarehouseCheckpoint, PersistenceError> {
        let mut ledger = alfars_core::resource::AllocationLedger::new(additional_bytes);
        self.execution_verify_initialized(&mut ledger)?;
        self.with_execution_writer_lock(&mut ledger, |ledger| {
            let previous = self.read_execution_checkpoint_at(key, ledger)?;
            let is_successor = previous
                .as_ref()
                .is_some_and(|head| head.previous_fingerprint.as_deref() == expected_previous);
            if !is_successor
                && previous
                    .as_ref()
                    .map(|head| head.deterministic_fingerprint.as_str())
                    != expected_previous
            {
                return Err(PersistenceError::Conflict(
                    "checkpoint predecessor changed".into(),
                ));
            }
            let revision = previous
                .as_ref()
                .map_or(Some(1), |head| {
                    if is_successor {
                        Some(head.revision)
                    } else {
                        head.revision.checked_add(1)
                    }
                })
                .ok_or_else(execution_limit)?;
            let checkpoint = execution_checkpoint_successor(
                &self.inner.config.research_namespace,
                key,
                revision,
                expected_previous,
                state,
                artifacts,
                ledger,
            )?;
            if is_successor {
                if previous.as_ref() != Some(&checkpoint) {
                    return Err(PersistenceError::Conflict(
                        "checkpoint successor changed".into(),
                    ));
                }
                let previous_bytes = previous
                    .as_ref()
                    .map(WarehouseCheckpoint::retained_allocation_bytes)
                    .transpose()?
                    .unwrap_or(0);
                drop(previous);
                ledger.release(previous_bytes);
                return Ok(checkpoint);
            }
            let bytes = execution_checkpoint_output(
                &checkpoint,
                self.inner.config.max_batch_metadata_bytes,
                ledger,
            )?;
            for artifact in std::iter::once(state).chain(artifacts) {
                self.validate_execution_prepared(artifact, ledger)?;
            }
            self.advance_execution_publication_generation(ledger)?;
            let directory = CheckpointDirectory::open_execution(
                self,
                &checkpoint.namespace,
                key,
                true,
                ledger,
            )?
            .ok_or(PersistenceError::NotFound)?;
            for artifact in std::iter::once(state).chain(artifacts) {
                execution_native_promote_immutable(&artifact.object, ledger)?;
                self.sync_execution_checkpoint_ancestors(
                    artifact
                        .object
                        .final_path
                        .parent()
                        .ok_or_else(|| integrity("checkpoint artifact parent missing"))?,
                    ledger,
                )?;
            }
            #[cfg(test)]
            if EXECUTION_FAIL_BEFORE_HEAD_REPLACEMENT.with(|armed| armed.replace(false)) {
                return Err(fs_error(io::Error::other(
                    "injected failure before execution checkpoint head replacement",
                )));
            }
            execution_native_write_checkpoint_head(&directory.path, &bytes, ledger)?;
            directory.sync_execution(ledger)?;
            let released = execution_sum(&[
                previous
                    .as_ref()
                    .map(WarehouseCheckpoint::retained_allocation_bytes)
                    .transpose()?
                    .unwrap_or(0),
                std::mem::size_of::<Vec<u8>>(),
                bytes.capacity(),
                directory.execution_owned_bytes()?,
            ])?;
            drop(previous);
            drop(bytes);
            drop(directory);
            ledger.release(released);
            // Any newly retained collision target remains charged here; Lab
            // remeasures those existing prepared owners before another phase.
            Ok(checkpoint)
        })
    }

    pub fn open_execution_checkpoint_artifact(
        &self,
        checkpoint: &WarehouseCheckpoint,
        id: &WarehouseArtifactId,
        additional_bytes: usize,
    ) -> Result<WarehouseArtifactReader, PersistenceError> {
        execution_validate_checkpoint(checkpoint)?;
        if checkpoint.namespace != self.inner.config.research_namespace {
            return Err(integrity("checkpoint belongs to another namespace"));
        }
        let mut ledger = alfars_core::resource::AllocationLedger::new(additional_bytes);
        self.execution_verify_initialized(&mut ledger)?;
        let current = self
            .read_execution_checkpoint_at(&checkpoint.key, &mut ledger)?
            .ok_or(PersistenceError::NotFound)?;
        if current != *checkpoint {
            return Err(PersistenceError::Conflict(
                "checkpoint is no longer current".into(),
            ));
        }
        let current_bytes = current.retained_allocation_bytes()?;
        drop(current);
        ledger.release(current_bytes);
        let manifest = std::iter::once(&checkpoint.state)
            .chain(&checkpoint.artifacts)
            .find(|manifest| manifest.id == *id)
            .ok_or(PersistenceError::NotFound)?;
        if manifest.total_uncompressed_bytes > self.inner.config.max_artifact_bytes {
            return Err(execution_limit());
        }
        let path = self.execution_artifact_path(id, &manifest.artifact_kind, &mut ledger)?;
        if manifest.artifact_kind != EXECUTION_ARTIFACT_KIND {
            // Whole-head membership/recovery above is admitted. The ordinary
            // artifact decoder below retains its inherited qualification.
            validate_artifact_storage(&path, manifest, None)?;
            return open_artifact_reader(&path, id);
        }
        let file = execution_native_open_file(&path, &mut ledger)?;
        let available = ledger
            .limit()
            .checked_sub(ledger.current())
            .ok_or_else(execution_limit)?;
        open_execution_artifact_file(file, manifest, available)
    }
}

#[cfg(target_os = "linux")]
impl CheckpointDirectory {
    fn open_execution(
        store: &FactorWarehouseStore,
        namespace: &str,
        key: &WarehouseForeignId,
        create: bool,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<Option<Self>, PersistenceError> {
        let start = ledger.current();
        let result = (|| {
            let name_headers = std::mem::size_of::<[String; 3]>();
            let hash_scratch = execution_add(std::mem::size_of::<Canonical>(), 64)?;
            ledger
                .charge_capacity(
                    "execution checkpoint names",
                    execution_add(name_headers, hash_scratch)?,
                )
                .map_err(|_| execution_limit())?;
            let namespace_name = {
                let mut canonical = Canonical::domain(b"alfars.namespace-head-key\0");
                canonical.string(namespace)?;
                execution_hex_string(canonical.finish(), ledger)?
            };
            ledger.release(hash_scratch);
            let names = [
                execution_string("checkpoints", ledger)?,
                namespace_name,
                execution_string(key.as_str(), ledger)?,
            ];
            let path = execution_native_path(
                &store.inner.canonical_root,
                &[&names[0], &names[1], &names[2]],
                ledger,
            )?;
            let Some(guards) = execution_linux_directory(&path, create, ledger)? else {
                return Ok(None);
            };
            let names_bytes = execution_sum(&[
                name_headers,
                names[0].capacity(),
                names[1].capacity(),
                names[2].capacity(),
            ])?;
            drop(names);
            ledger.release(names_bytes);
            let padding = std::mem::size_of::<Self>()
                .checked_sub(std::mem::size_of::<PathBuf>())
                .and_then(|bytes| {
                    bytes.checked_sub(std::mem::size_of::<Vec<std::os::fd::OwnedFd>>())
                })
                .ok_or_else(execution_limit)?;
            ledger
                .charge_capacity("execution Linux checkpoint directory layout", padding)
                .map_err(|_| execution_limit())?;
            Ok(Some(Self { path, guards }))
        })();
        if !matches!(result, Ok(Some(_))) {
            ledger.release(ledger.current() - start);
        }
        result
    }

    fn execution_owned_bytes(&self) -> Result<usize, PersistenceError> {
        execution_sum(&[
            std::mem::size_of::<Self>(),
            self.path.capacity(),
            execution_mul(
                self.guards.capacity(),
                std::mem::size_of::<std::os::fd::OwnedFd>(),
            )?,
        ])
    }

    fn read_head_execution(
        &self,
        limit: usize,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<Option<Vec<u8>>, PersistenceError> {
        let start = ledger.current();
        let result = (|| {
            ledger
                .charge_capacity("execution Linux head file", std::mem::size_of::<File>())
                .map_err(|_| execution_limit())?;
            let fd = match rustix::fs::openat(
                self.guards.last().ok_or_else(execution_limit)?,
                c"head",
                rustix::fs::OFlags::RDONLY
                    | rustix::fs::OFlags::NOFOLLOW
                    | rustix::fs::OFlags::CLOEXEC,
                rustix::fs::Mode::empty(),
            ) {
                Ok(fd) => fd,
                Err(error) if error == rustix::io::Errno::NOENT => return Ok(None),
                Err(error) => return Err(rustix_error(error)),
            };
            let length = usize::try_from(execution_linux_regular_length(&fd, ledger)?)
                .map_err(|_| execution_limit())?;
            if length > limit {
                return Err(execution_limit());
            }
            let mut file = File::from(fd);
            ledger
                .charge_capacity(
                    "execution head input header",
                    std::mem::size_of::<Vec<u8>>(),
                )
                .map_err(|_| execution_limit())?;
            let mut input = Vec::new();
            alfars_core::resource::reserve_vec_exact(
                ledger,
                &mut input,
                length,
                "execution exact Linux head",
            )
            .map_err(|_| execution_limit())?;
            input.resize(length, 0);
            file.read_exact(&mut input).map_err(fs_error)?;
            let mut tail = [0_u8; 1];
            if file.read(&mut tail).map_err(fs_error)? != 0 {
                return Err(PersistenceError::FingerprintMismatch);
            }
            drop(file);
            ledger.release(std::mem::size_of::<File>());
            Ok(Some(input))
        })();
        if !matches!(result, Ok(Some(_))) {
            ledger.release(ledger.current() - start);
        }
        result
    }

    fn sync_execution(
        &self,
        _: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<(), PersistenceError> {
        #[cfg(test)]
        if tests::FAIL_NEXT_DIRECTORY_FLUSH.with(|armed| armed.replace(false)) {
            return Err(fs_error(io::Error::other(
                "injected checkpoint directory flush failure",
            )));
        }
        for guard in self.guards.iter().rev() {
            rustix::fs::fsync(guard).map_err(rustix_error)?;
        }
        Ok(())
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
impl FactorWarehouseStore {
    pub fn execution_checkpoint_lease(
        &self,
        _key: &WarehouseForeignId,
        _additional_bytes: usize,
    ) -> Result<WarehouseCheckpointLease, PersistenceError> {
        Err(PersistenceError::ResearchUnsupportedFilesystem(
            "execution warehouse checkpoint requires Linux or Windows".into(),
        ))
    }

    pub fn save_execution_checkpoint(
        &self,
        _key: &WarehouseForeignId,
        _expected_previous: Option<&str>,
        _state: &PreparedArtifact,
        _artifacts: &[PreparedArtifact],
        _additional_bytes: usize,
    ) -> Result<WarehouseCheckpoint, PersistenceError> {
        Err(PersistenceError::ResearchUnsupportedFilesystem(
            "execution warehouse checkpoint requires Linux or Windows".into(),
        ))
    }
}
