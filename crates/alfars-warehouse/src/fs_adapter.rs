//! Cross-platform L1 persistence adapter (`→ types`, zero `parking_lot`, zero `sha2`).

use std::cmp::Reverse;
use std::collections::BinaryHeap;
#[cfg(any(target_os = "linux", windows))]
use std::collections::HashSet;
use std::fs;
#[cfg(not(windows))]
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
#[cfg(any(target_os = "linux", windows))]
use std::sync::{Mutex, OnceLock};

use alfars_contracts::domain_ids::warehouse::WarehouseForeignId;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_persistence::PersistenceError;
#[cfg(target_os = "linux")]
use alfars_persistence::fs::unix::{
    UnixOpenFlags, dup_fd, for_each_dir_entry_fd, fstat_fd, fsync_fd, mkdirat_fd, openat_fd,
};

use crate::types::{
    ArtifactWriteContext, Canonical, NamespaceHeadRecord, WarehouseArtifactManifest,
    WarehouseBatch, WarehouseCheckpoint, content_path, fs_error, hex_digest, integrity,
    is_query_index_artifact, namespace_key, path_text, validate_sha256_hex, warehouse_id_error,
};

#[cfg(target_os = "linux")]
pub(crate) mod unix;
#[cfg(windows)]
pub(crate) mod windows;

#[cfg(windows)]
pub(crate) use windows::{
    WarehouseFile, create_dirs, create_file, open_file, open_lock, promote_immutable,
    promote_prevalidated_immutable, remove_file,
};
#[cfg(not(windows))]
pub(crate) type WarehouseFile = File;

#[cfg(any(target_os = "linux", windows))]
pub(crate) const LOCAL_STORE_FORMAT: &str = "alfars-factor-warehouse-local-parquet-2";

#[cfg(any(target_os = "linux", windows))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HeadsValidationMode {
    /// Lock-free inspection (e.g. `initialize` preflight or `validate_readonly_root`):
    /// tolerates concurrent writers renaming/unlinking reserved `.tmp` files.
    Concurrent,
    /// Strict validation under exclusive `writer.lock` + `LocalWriterMutexGuard`.
    ExclusiveLocked,
}

#[cfg(test)]
thread_local! {
    static FAIL_NEXT_CHECKPOINT_DIRECTORY_FLUSH: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn arm_fail_next_checkpoint_directory_flush() {
    FAIL_NEXT_CHECKPOINT_DIRECTORY_FLUSH.with(|armed| armed.set(true));
}

#[cfg(test)]
pub(crate) fn take_fail_next_checkpoint_directory_flush() -> bool {
    FAIL_NEXT_CHECKPOINT_DIRECTORY_FLUSH.with(|armed| armed.replace(false))
}

#[cfg(any(target_os = "linux", windows))]
static ACTIVE_LOCAL_WRITERS: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();

#[cfg(any(target_os = "linux", windows))]
pub(crate) struct LocalWriterMutexGuard {
    key: PathBuf,
}

#[cfg(any(target_os = "linux", windows))]
impl Drop for LocalWriterMutexGuard {
    fn drop(&mut self) {
        if let Ok(mut active) = ACTIVE_LOCAL_WRITERS
            .get_or_init(|| Mutex::new(HashSet::new()))
            .lock()
        {
            active.remove(&self.key);
        }
    }
}

#[cfg(any(target_os = "linux", windows))]
pub(crate) fn try_acquire_local_writer_mutex(
    key: PathBuf,
) -> Result<LocalWriterMutexGuard, PersistenceError> {
    let mut active = ACTIVE_LOCAL_WRITERS
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
        .map_err(|_| PersistenceError::Internal("writer mutex map poisoned".into()))?;
    if !active.insert(key.clone()) {
        return Err(PersistenceError::WriterBusy);
    }
    Ok(LocalWriterMutexGuard { key })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PreparedObject {
    #[cfg(windows)]
    pub(crate) binding: windows::PreparedBinding,
    pub(crate) staged_path: PathBuf,
    pub(crate) final_path: PathBuf,
    pub(crate) file_sha256: String,
    pub(crate) byte_len: u64,
}

pub(crate) fn artifact_path_for_root(
    canonical_root: &Path,
    id: &alfars_contracts::domain_ids::warehouse::WarehouseArtifactId,
    kind: &str,
) -> PathBuf {
    let domain = if is_query_index_artifact(kind) {
        "objects/index"
    } else {
        "objects/artifacts"
    };
    content_path(&canonical_root.join(domain), id.as_str())
}

pub(crate) struct ExternalLineSorter {
    pub(crate) directory: PathBuf,
    prefix: &'static str,
    capacity: usize,
    buffer: Vec<String>,
    runs: Vec<PathBuf>,
    sequence: usize,
}

impl ExternalLineSorter {
    pub(crate) fn new(directory: &Path, prefix: &'static str, capacity: usize) -> Self {
        Self {
            directory: directory.to_path_buf(),
            prefix,
            capacity: capacity.max(1),
            buffer: Vec::with_capacity(capacity.max(1)),
            runs: Vec::new(),
            sequence: 0,
        }
    }

    pub(crate) fn push(&mut self, line: String) -> Result<(), PersistenceError> {
        if line.contains(['\n', '\r']) {
            return Err(integrity("maintenance sort line contains a newline"));
        }
        self.buffer.push(line);
        if self.buffer.len() == self.capacity {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), PersistenceError> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        self.buffer.sort();
        self.buffer.dedup();
        let path = self
            .directory
            .join(format!("{}-{:08}.run", self.prefix, self.sequence));
        self.sequence += 1;
        let mut file = create_file(&path).map_err(fs_error)?;
        for line in &self.buffer {
            file.write_all(line.as_bytes()).map_err(fs_error)?;
            file.write_all(b"\n").map_err(fs_error)?;
        }
        file.sync_all().map_err(fs_error)?;
        self.buffer.clear();
        self.runs.push(path);
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<PathBuf, PersistenceError> {
        self.flush()?;
        if self.runs.is_empty() {
            let path = self.directory.join(format!("{}-empty.run", self.prefix));
            let file = create_file(&path).map_err(fs_error)?;
            file.sync_all().map_err(fs_error)?;
            return Ok(path);
        }
        let mut generation = 0usize;
        while self.runs.len() > 1 {
            let mut next = Vec::new();
            for (group, inputs) in self.runs.chunks(16).enumerate() {
                let output = self.directory.join(format!(
                    "{}-merge-{generation:04}-{group:08}.run",
                    self.prefix
                ));
                merge_sorted_line_runs(inputs, &output)?;
                next.push(output);
            }
            for input in &self.runs {
                remove_file(input).map_err(fs_error)?;
            }
            self.runs = next;
            generation += 1;
        }
        Ok(self.runs.remove(0))
    }
}

fn merge_sorted_line_runs(inputs: &[PathBuf], output: &Path) -> Result<(), PersistenceError> {
    let mut readers = inputs
        .iter()
        .map(|path| open_file(path).map(BufReader::new).map_err(fs_error))
        .collect::<Result<Vec<_>, _>>()?;
    let mut heap = BinaryHeap::<Reverse<(String, usize)>>::new();
    for (index, reader) in readers.iter_mut().enumerate() {
        if let Some(line) = read_sort_line(reader)? {
            heap.push(Reverse((line, index)));
        }
    }
    let mut writer = create_file(output).map_err(fs_error)?;
    let mut previous = None::<String>;
    while let Some(Reverse((line, index))) = heap.pop() {
        if previous.as_deref() != Some(line.as_str()) {
            writer.write_all(line.as_bytes()).map_err(fs_error)?;
            writer.write_all(b"\n").map_err(fs_error)?;
            previous = Some(line);
        }
        if let Some(next) = read_sort_line(&mut readers[index])? {
            heap.push(Reverse((next, index)));
        }
    }
    writer.sync_all().map_err(fs_error)
}

pub(crate) fn read_sort_line(
    reader: &mut impl BufRead,
) -> Result<Option<String>, PersistenceError> {
    let mut line = String::new();
    if reader.read_line(&mut line).map_err(fs_error)? == 0 {
        return Ok(None);
    }
    while line.ends_with(['\n', '\r']) {
        line.pop();
    }
    Ok(Some(line))
}

pub(crate) fn validate_prepared_object(object: &PreparedObject) -> Result<(), PersistenceError> {
    validate_sha256_hex(&object.file_sha256, "prepared object file hash")?;
    let actual_path = if object.staged_path.exists() {
        &object.staged_path
    } else if object.final_path.exists() {
        &object.final_path
    } else {
        return Err(integrity("prepared object is missing"));
    };
    if object.byte_len == 0 {
        return Err(integrity("prepared object is missing or empty"));
    }
    #[cfg(windows)]
    windows::validate_binding(object, actual_path)?;
    let metadata = open_file(actual_path)
        .map_err(fs_error)?
        .metadata()
        .map_err(fs_error)?;
    if metadata.len() != object.byte_len || sha256_file(actual_path)? != object.file_sha256 {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok(())
}

pub(crate) fn prepared_artifact_fingerprint(
    root: &Path,
    namespace: &str,
    attempt: &str,
    manifest: &WarehouseArtifactManifest,
    first_writer: &ArtifactWriteContext,
    object: &PreparedObject,
) -> Result<String, PersistenceError> {
    let mut canonical = Canonical::domain(b"alfars.prepared-artifact\0");
    canonical.string(path_text(root)?)?;
    canonical.string(namespace)?;
    canonical.string(attempt)?;
    canonical.string(manifest.id.as_str())?;
    canonical.string(&manifest.source_fingerprint)?;
    canonical.u64(first_writer.attempted_at_micros);
    canonical.string(&first_writer.code_git_hash)?;
    canonical.string(&object.file_sha256)?;
    canonical.u64(object.byte_len);
    canonical.string(path_text(&object.final_path)?)?;
    Ok(hex_digest(canonical.finish()))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Canonical prepared-batch digest binds all staged object digests and successor head"
)]
pub(crate) fn prepared_batch_fingerprint(
    root: &Path,
    namespace: &str,
    attempt: &str,
    batch: &WarehouseBatch,
    successor: &NamespaceHeadRecord,
    artifacts: &[PreparedObject],
    batch_object: &PreparedObject,
    manifest_object: &PreparedObject,
) -> Result<String, PersistenceError> {
    let mut canonical = Canonical::domain(b"alfars.prepared-warehouse-batch\0");
    canonical.string(path_text(root)?)?;
    canonical.string(namespace)?;
    canonical.string(attempt)?;
    canonical.string(batch.id.as_str())?;
    canonical.string(&successor.deterministic_fingerprint)?;
    canonical.len(artifacts.len())?;
    for object in artifacts {
        canonical.string(&object.file_sha256)?;
        canonical.u64(object.byte_len);
        canonical.string(path_text(&object.final_path)?)?;
    }
    for object in [batch_object, manifest_object] {
        canonical.string(&object.file_sha256)?;
        canonical.u64(object.byte_len);
        canonical.string(path_text(&object.final_path)?)?;
    }
    Ok(hex_digest(canonical.finish()))
}

#[cfg(target_os = "linux")]
pub(crate) fn cleanup_empty_staging_attempt(staged_path: &Path) {
    unix::cleanup_empty_staging_attempt(staged_path);
}

#[cfg(windows)]
pub(crate) fn cleanup_empty_staging_attempt(staged_path: &Path) {
    windows::cleanup_empty_staging_attempt(staged_path);
}

#[cfg(not(any(target_os = "linux", windows)))]
pub(crate) fn cleanup_empty_staging_attempt(staged_path: &Path) {
    if let Some(attempt_dir) = staged_path.parent()
        && attempt_dir.parent().and_then(|parent| parent.file_name())
            == Some(std::ffi::OsStr::new("staging"))
    {
        let _ = fs::remove_dir(attempt_dir);
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn promote_immutable(object: &PreparedObject) -> Result<(), PersistenceError> {
    unix::promote_immutable_noreplace(object, true)
}

#[cfg(not(any(target_os = "linux", windows)))]
pub(crate) fn promote_immutable(object: &PreparedObject) -> Result<(), PersistenceError> {
    let parent = object
        .final_path
        .parent()
        .ok_or_else(|| integrity("final object has no parent"))?;
    create_dirs(parent).map_err(fs_error)?;
    if object.final_path.exists() {
        if fs::metadata(&object.final_path).map_err(fs_error)?.len() != object.byte_len
            || sha256_file(&object.final_path)? != object.file_sha256
        {
            return Err(PersistenceError::Collision(
                "content-addressed path contains different bytes".to_string(),
            ));
        }
        if object.staged_path != object.final_path {
            let _ = remove_file(&object.staged_path);
            cleanup_empty_staging_attempt(&object.staged_path);
        }
        return Ok(());
    }
    validate_prepared_object(object)?;
    fs::rename(&object.staged_path, &object.final_path).map_err(fs_error)?;
    let metadata = fs::metadata(&object.final_path).map_err(fs_error)?;
    if metadata.len() != object.byte_len || sha256_file(&object.final_path)? != object.file_sha256 {
        return Err(PersistenceError::FingerprintMismatch);
    }
    cleanup_empty_staging_attempt(&object.staged_path);
    Ok(())
}

/// Promote an object whose complete bytes and SHA-256 were verified by
/// `validate_prepared_batch` immediately before acquiring the sole writer
/// lock. The critical section performs only bounded metadata checks, atomic
/// non-replacing rename (`RENAME_NOREPLACE`), directory fsync, and head CAS;
/// it never rereads a large artifact body.
#[cfg(target_os = "linux")]
pub(crate) fn promote_prevalidated_immutable(
    object: &PreparedObject,
) -> Result<(), PersistenceError> {
    unix::promote_immutable_noreplace(object, false)
}

#[cfg(not(any(target_os = "linux", windows)))]
pub(crate) fn promote_prevalidated_immutable(
    object: &PreparedObject,
) -> Result<(), PersistenceError> {
    let parent = object
        .final_path
        .parent()
        .ok_or_else(|| integrity("final object has no parent"))?;
    create_dirs(parent).map_err(fs_error)?;
    if object.final_path.exists() {
        if fs::metadata(&object.final_path).map_err(fs_error)?.len() != object.byte_len {
            return Err(PersistenceError::Collision(
                "content-addressed path changed after prevalidation".to_string(),
            ));
        }
        if object.staged_path != object.final_path {
            let _ = remove_file(&object.staged_path);
            cleanup_empty_staging_attempt(&object.staged_path);
        }
        return Ok(());
    }
    let staged = fs::metadata(&object.staged_path).map_err(fs_error)?;
    if staged.len() != object.byte_len {
        return Err(PersistenceError::FingerprintMismatch);
    }
    fs::rename(&object.staged_path, &object.final_path).map_err(fs_error)?;
    if fs::metadata(&object.final_path).map_err(fs_error)?.len() != object.byte_len {
        return Err(PersistenceError::FingerprintMismatch);
    }
    cleanup_empty_staging_attempt(&object.staged_path);
    Ok(())
}

#[cfg(any(target_os = "linux", windows))]
pub(crate) fn remove_maintenance_attempt_nofollow(path: &Path) -> Result<(), PersistenceError> {
    let root = path
        .parent()
        .ok_or_else(|| integrity("maintenance attempt has no owner root"))?;
    let attempt = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| integrity("maintenance attempt name is not UTF-8"))?;
    cleanup_maintenance_attempts_nofollow(root, Some(attempt))
}

#[cfg(any(target_os = "linux", windows))]
pub(crate) fn cleanup_maintenance_attempts_nofollow(
    root: &Path,
    only_attempt: Option<&str>,
) -> Result<(), PersistenceError> {
    alfars_persistence::atomic::cleanup_closed_staging_dirs_nofollow(
        root,
        only_attempt,
        validate_maintenance_attempt_name,
        validate_maintenance_file_name,
    )
    .map_err(|error| match error {
        PersistenceError::Io(detail) => fs_error(io::Error::other(detail)),
        other => other,
    })
}

#[cfg(not(any(target_os = "linux", windows)))]
pub(crate) fn remove_maintenance_attempt_nofollow(_: &Path) -> Result<(), PersistenceError> {
    Err(unsupported_factor_warehouse_filesystem())
}

#[cfg(not(any(target_os = "linux", windows)))]
pub(crate) fn cleanup_maintenance_attempts_nofollow(
    _: &Path,
    _: Option<&str>,
) -> Result<(), PersistenceError> {
    Err(unsupported_factor_warehouse_filesystem())
}

#[cfg(any(target_os = "linux", windows))]
fn validate_maintenance_attempt_name(name: &str) -> Result<(), PersistenceError> {
    let uuid = name
        .strip_prefix("audit-")
        .ok_or_else(|| integrity("maintenance staging contains a foreign attempt name"))?;
    let parsed = uuid::Uuid::parse_str(uuid)
        .map_err(|_| integrity("maintenance attempt UUID is invalid"))?;
    if parsed.hyphenated().to_string() != uuid {
        return Err(integrity("maintenance attempt UUID is not canonical"));
    }
    Ok(())
}

#[cfg(any(target_os = "linux", windows))]
fn validate_maintenance_file_name(name: &str) -> Result<(), PersistenceError> {
    if name == "snapshot.parquet" {
        return Ok(());
    }
    const PREFIXES: [&str; 7] = [
        "heads",
        "reachable-ordinary",
        "reachable-query",
        "reachable-batch",
        "physical-ordinary",
        "physical-query",
        "physical-batch",
    ];
    let valid = PREFIXES.iter().any(|prefix| {
        let Some(suffix) = name.strip_prefix(&format!("{prefix}-")) else {
            return false;
        };
        suffix == "empty.run"
            || suffix
                .strip_suffix(".run")
                .is_some_and(|digits| bounded_decimal(digits, 8))
            || suffix
                .strip_prefix("merge-")
                .and_then(|body| body.strip_suffix(".run"))
                .and_then(|body| body.split_once('-'))
                .is_some_and(|(generation, group)| {
                    bounded_decimal(generation, 4) && bounded_decimal(group, 8)
                })
    });
    if !valid {
        return Err(integrity(
            "maintenance attempt contains a foreign file name",
        ));
    }
    Ok(())
}

#[cfg(any(target_os = "linux", windows))]
fn bounded_decimal(value: &str, minimum_width: usize) -> bool {
    (minimum_width..=20).contains(&value.len())
        && value.bytes().all(|byte| byte.is_ascii_digit())
        && value.parse::<u64>().is_ok()
}

pub(crate) fn sync_dir(path: &Path) -> Result<(), PersistenceError> {
    alfars_persistence::fs::sync_directory(path).map_err(fs_error)
}

pub(crate) fn sha256_file(path: &Path) -> Result<String, PersistenceError> {
    let mut file = open_file(path).map_err(fs_error)?;
    let mut sink = Sha256Sink::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer).map_err(fs_error)?;
        if read == 0 {
            break;
        }
        sink.write_all(&buffer[..read]).map_err(fs_error)?;
    }
    Ok(hex_digest(sink.finish().1))
}

#[cfg(not(any(target_os = "linux", windows)))]
pub(crate) fn unsupported_factor_warehouse_filesystem() -> PersistenceError {
    PersistenceError::UnsupportedFilesystem("CR-075 supports one Linux host only".to_string())
}

pub(crate) fn validate_owned_path(root: &Path, path: &Path) -> Result<(), PersistenceError> {
    let relative = path
        .strip_prefix(root)
        .map_err(|_| integrity("warehouse-owned path escapes its canonical root"))?;
    let root_metadata = fs::symlink_metadata(root).map_err(fs_error)?;
    if root_metadata.file_type().is_symlink() || !root_metadata.is_dir() {
        return Err(PersistenceError::UnsupportedFilesystem(
            "warehouse root is not a real directory".to_string(),
        ));
    }
    let mut cursor = root.to_path_buf();
    let components = relative.components().collect::<Vec<_>>();
    for (index, component) in components.iter().enumerate() {
        let Component::Normal(name) = component else {
            return Err(integrity(
                "warehouse-owned path contains a non-normal component",
            ));
        };
        cursor.push(name);
        match fs::symlink_metadata(&cursor) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return Err(PersistenceError::UnsupportedFilesystem(format!(
                        "warehouse-owned path traverses a symbolic link: {}",
                        cursor.display()
                    )));
                }
                if index + 1 != components.len() && !metadata.is_dir() {
                    return Err(PersistenceError::UnsupportedFilesystem(format!(
                        "warehouse-owned path parent is not a directory: {}",
                        cursor.display()
                    )));
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(fs_error(error)),
        }
    }
    Ok(())
}

#[cfg(not(windows))]
pub(crate) fn open_file(path: impl AsRef<Path>) -> io::Result<WarehouseFile> {
    File::open(path)
}
#[cfg(not(windows))]
pub(crate) fn create_file(path: impl AsRef<Path>) -> io::Result<WarehouseFile> {
    OpenOptions::new().create_new(true).write(true).open(path)
}
#[cfg(not(windows))]
pub(crate) fn create_dirs(path: &Path) -> io::Result<()> {
    fs::create_dir_all(path)
}
#[cfg(not(windows))]
pub(crate) fn remove_file(path: impl AsRef<Path>) -> io::Result<()> {
    fs::remove_file(path)
}
#[cfg(not(any(target_os = "linux", windows)))]
pub(crate) fn open_lock(path: &Path, create: bool) -> io::Result<WarehouseFile> {
    OpenOptions::new()
        .create(create)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
}

pub(crate) struct CheckpointDirectory {
    #[cfg_attr(
        target_os = "linux",
        allow(dead_code, reason = "Used on Windows and non-Linux checkpoint paths")
    )]
    pub(crate) path: PathBuf,
    #[cfg(target_os = "linux")]
    pub(crate) guards: Vec<std::os::fd::OwnedFd>,
    #[cfg(windows)]
    pub(crate) guard: alfars_persistence::fs::windows::WindowsStableDirectory,
}

impl CheckpointDirectory {
    pub(crate) fn open_at(
        canonical_root: &Path,
        namespace: &str,
        key: &WarehouseForeignId,
        create: bool,
    ) -> Result<Option<Self>, PersistenceError> {
        #[cfg(any(target_os = "linux", windows))]
        let names = [
            "checkpoints".to_string(),
            namespace_key(namespace)?,
            key.as_str().to_string(),
        ];
        #[cfg(any(target_os = "linux", windows))]
        let mut path = canonical_root.to_path_buf();
        #[cfg(target_os = "linux")]
        {
            let mut guards = vec![unix::open_directory_nofollow(&path)?];
            for name in names {
                let parent = guards
                    .last()
                    .ok_or_else(|| integrity("checkpoint directory ancestry is empty"))?;
                if create {
                    match mkdirat_fd(parent, name.as_str(), 0o700) {
                        Ok(()) => {}
                        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                        Err(e) => return Err(fs_error(e)),
                    }
                }
                let next = openat_fd(parent, name.as_str(), UnixOpenFlags::DIR_NOFOLLOW, 0);
                match next {
                    Ok(next) => guards.push(next),
                    Err(e) if e.kind() == io::ErrorKind::NotFound && !create => return Ok(None),
                    Err(e) => return Err(fs_error(e)),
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
            use alfars_persistence::fs::windows::WindowsStableDirectory;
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
            let _ = (canonical_root, namespace, key, create);
            Err(unsupported_factor_warehouse_filesystem())
        }
    }

    #[cfg(target_os = "linux")]
    fn leaf_guard(&self) -> Result<&std::os::fd::OwnedFd, PersistenceError> {
        self.guards
            .last()
            .ok_or_else(|| integrity("checkpoint directory has no guard"))
    }

    pub(crate) fn read_head(&self, limit: usize) -> Result<Option<Vec<u8>>, PersistenceError> {
        #[cfg(target_os = "linux")]
        let file = {
            let directory = self.leaf_guard()?;
            let fd = match openat_fd(
                directory,
                "head",
                UnixOpenFlags::RDONLY | UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC,
                0,
            ) {
                Ok(fd) => fd,
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
                Err(e) => return Err(fs_error(e)),
            };
            let stat = fstat_fd(&fd).map_err(fs_error)?;
            // Reject hardlinks (`nlink > 1`) while tolerating `nlink == 0` when a concurrent
            // atomic `renameat` replaces `head` immediately after `openat`.
            if stat.nlink > 1 || !stat.is_file {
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

    pub(crate) fn lease(&self) -> Result<WarehouseFile, PersistenceError> {
        #[cfg(target_os = "linux")]
        {
            let directory = self.leaf_guard()?;
            let fd = openat_fd(
                directory,
                "lease",
                UnixOpenFlags::RDWR
                    | UnixOpenFlags::CREATE
                    | UnixOpenFlags::NOFOLLOW
                    | UnixOpenFlags::CLOEXEC,
                0o600,
            )
            .map_err(fs_error)?;
            let stat = fstat_fd(&fd).map_err(fs_error)?;
            if stat.nlink != 1 || !stat.is_file {
                return Err(integrity("invalid checkpoint lease"));
            }
            Ok(File::from(fd))
        }
        #[cfg(not(target_os = "linux"))]
        {
            open_lock(&self.path.join("lease"), true).map_err(fs_error)
        }
    }

    pub(crate) fn write_head(&self, bytes: &[u8]) -> Result<(), PersistenceError> {
        #[cfg(target_os = "linux")]
        {
            let directory = self.leaf_guard()?;
            unix::write_atomic_head_at_fd(directory, ".head.tmp", "head", bytes)?;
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

    pub(crate) fn sync(&self) -> Result<(), PersistenceError> {
        #[cfg(test)]
        if take_fail_next_checkpoint_directory_flush() {
            return Err(fs_error(io::Error::other(
                "injected checkpoint directory flush failure",
            )));
        }
        #[cfg(target_os = "linux")]
        for guard in self.guards.iter().rev() {
            fsync_fd(guard).map_err(fs_error)?;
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

pub(crate) fn sync_checkpoint_ancestors_at(
    canonical_root: &Path,
    path: &Path,
) -> Result<(), PersistenceError> {
    #[cfg(target_os = "linux")]
    {
        for guard in unix::checkpoint_ancestry(canonical_root, path)?
            .iter()
            .rev()
        {
            fsync_fd(guard).map_err(fs_error)?;
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        if !path.starts_with(canonical_root) {
            return Err(integrity("checkpoint flush escapes warehouse"));
        }
        let mut current = path;
        loop {
            sync_dir(current)?;
            if current == canonical_root {
                return Ok(());
            }
            current = current
                .parent()
                .ok_or_else(|| integrity("checkpoint ancestor missing"))?;
        }
    }
}

pub(crate) fn finish_checkpoint_recovery_at(
    canonical_root: &Path,
    checkpoint: &WarehouseCheckpoint,
    directory: &CheckpointDirectory,
    read_only: bool,
) -> Result<(), PersistenceError> {
    for artifact in std::iter::once(&checkpoint.state).chain(&checkpoint.artifacts) {
        let path = artifact_path_for_root(canonical_root, &artifact.id, &artifact.artifact_kind);
        let parent = path
            .parent()
            .ok_or_else(|| integrity("checkpoint artifact path has no parent"))?;
        #[cfg(target_os = "linux")]
        {
            let file_name = path
                .file_name()
                .ok_or_else(|| integrity("checkpoint artifact path has no file name"))?;
            let guards = unix::checkpoint_ancestry(canonical_root, parent)?;
            let parent_guard = guards
                .last()
                .ok_or_else(|| integrity("checkpoint ancestry is empty"))?;
            unix::checkpoint_regular_file(parent_guard, file_name)?
                .ok_or(PersistenceError::NotFound)?;
            if !read_only {
                for guard in guards.iter().rev() {
                    fsync_fd(guard).map_err(fs_error)?;
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let file = open_file(&path).map_err(fs_error)?;
            if !file.metadata().map_err(fs_error)?.is_file() {
                return Err(integrity("checkpoint artifact is not a file"));
            }
            if !read_only {
                sync_checkpoint_ancestors_at(canonical_root, parent)?;
            }
        }
    }
    if !read_only {
        directory.sync()?;
    }
    Ok(())
}

pub(crate) fn read_checkpoint_at_root(
    canonical_root: &Path,
    max_batch_metadata_bytes: usize,
    namespace: &str,
    key: &WarehouseForeignId,
    read_only: bool,
) -> Result<Option<WarehouseCheckpoint>, PersistenceError> {
    let Some(directory) = CheckpointDirectory::open_at(canonical_root, namespace, key, false)?
    else {
        return Ok(None);
    };
    let Some(bytes) = directory.read_head(max_batch_metadata_bytes)? else {
        return Ok(None);
    };
    let checkpoint: WarehouseCheckpoint =
        serde_json::from_slice(&bytes).map_err(|e| integrity(format!("checkpoint decode: {e}")))?;
    checkpoint.refuse_ungranted_execution_artifacts()?;
    checkpoint.validate()?;
    if checkpoint.namespace != namespace
        || checkpoint.key != *key
        || serde_json::to_vec(&checkpoint).map_err(|e| integrity(e.to_string()))? != bytes
    {
        return Err(PersistenceError::FingerprintMismatch);
    }
    finish_checkpoint_recovery_at(canonical_root, &checkpoint, &directory, read_only)?;
    Ok(Some(checkpoint))
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn collect_reachable_checkpoints(
    canonical_root: &Path,
    max_query_rows: usize,
    max_batch_metadata_bytes: usize,
    reachable: &mut ExternalLineSorter,
    heads: &mut Canonical,
) -> Result<(), PersistenceError> {
    let root = canonical_root.join("checkpoints");
    if !root.try_exists().map_err(fs_error)? {
        return Ok(());
    }
    #[cfg(windows)]
    let _root_guard = alfars_persistence::fs::windows::WindowsStableDirectory::open(&root)
        .map_err(|e| fs_error(io::Error::other(e)))?;
    let mut ordered_heads =
        ExternalLineSorter::new(&reachable.directory, "checkpoint-heads", max_query_rows);
    for namespace in fs::read_dir(&root).map_err(fs_error)? {
        let namespace = namespace.map_err(fs_error)?;
        let namespace_name = namespace
            .file_name()
            .into_string()
            .map_err(|_| integrity("invalid checkpoint namespace directory"))?;
        validate_sha256_hex(&namespace_name, "checkpoint namespace")?;
        #[cfg(windows)]
        let _namespace_guard =
            alfars_persistence::fs::windows::WindowsStableDirectory::open(&namespace.path())
                .map_err(|e| fs_error(io::Error::other(e)))?;
        for key in fs::read_dir(namespace.path()).map_err(fs_error)? {
            let key = key.map_err(fs_error)?;
            let key_id = WarehouseForeignId::parse(
                key.file_name()
                    .into_string()
                    .map_err(|_| integrity("invalid checkpoint key"))?,
            )
            .map_err(warehouse_id_error)?;
            #[cfg(windows)]
            let _key_guard =
                alfars_persistence::fs::windows::WindowsStableDirectory::open(&key.path())
                    .map_err(|e| fs_error(io::Error::other(e)))?;
            let path = key.path().join("head");
            if !path.try_exists().map_err(fs_error)? {
                continue;
            }
            let mut bytes = Vec::new();
            open_file(&path)
                .map_err(fs_error)?
                .take(max_batch_metadata_bytes as u64 + 1)
                .read_to_end(&mut bytes)
                .map_err(fs_error)?;
            if bytes.len() > max_batch_metadata_bytes {
                return Err(integrity("checkpoint head exceeds bound"));
            }
            let decoded: WarehouseCheckpoint =
                serde_json::from_slice(&bytes).map_err(|e| integrity(e.to_string()))?;
            decoded.refuse_ungranted_execution_artifacts()?;
            if namespace_key(&decoded.namespace)? != namespace_name {
                return Err(PersistenceError::FingerprintMismatch);
            }
            let checkpoint = read_checkpoint_at_root(
                canonical_root,
                max_batch_metadata_bytes,
                &decoded.namespace,
                &key_id,
                false,
            )?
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
pub(crate) fn collect_reachable_checkpoints(
    canonical_root: &Path,
    max_query_rows: usize,
    max_batch_metadata_bytes: usize,
    reachable: &mut ExternalLineSorter,
    heads: &mut Canonical,
) -> Result<(), PersistenceError> {
    let root = unix::open_directory_nofollow(canonical_root)?;
    let Some(checkpoints) = unix::checkpoint_child(&root, std::ffi::OsStr::new("checkpoints"))?
    else {
        return Ok(());
    };
    let mut ordered_heads =
        ExternalLineSorter::new(&reachable.directory, "checkpoint-heads", max_query_rows);
    for_each_dir_entry_fd(&checkpoints, fs_error, |namespace| {
        let namespace_name = namespace
            .to_str()
            .map_err(|_| integrity("invalid checkpoint namespace"))?;
        validate_sha256_hex(namespace_name, "checkpoint namespace")?;
        let namespace_fd =
            unix::checkpoint_child(&checkpoints, std::ffi::OsStr::new(namespace_name))?
                .ok_or(PersistenceError::NotFound)?;
        for_each_dir_entry_fd(&namespace_fd, fs_error, |key| {
            let key_name = key
                .to_str()
                .map_err(|_| integrity("invalid checkpoint key"))?;
            let key_id =
                WarehouseForeignId::parse(key_name.to_string()).map_err(warehouse_id_error)?;
            let key_fd = unix::checkpoint_child(&namespace_fd, std::ffi::OsStr::new(key_name))?
                .ok_or(PersistenceError::NotFound)?;
            let directory = CheckpointDirectory {
                path: canonical_root
                    .join("checkpoints")
                    .join(namespace_name)
                    .join(key_name),
                guards: vec![
                    dup_fd(&root).map_err(fs_error)?,
                    dup_fd(&checkpoints).map_err(fs_error)?,
                    dup_fd(&namespace_fd).map_err(fs_error)?,
                    key_fd,
                ],
            };
            let Some(bytes) = directory.read_head(max_batch_metadata_bytes)? else {
                return Ok(());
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
            finish_checkpoint_recovery_at(canonical_root, &checkpoint, &directory, false)?;
            ordered_heads.push(format!(
                "{}:{}:{}",
                namespace_name, key_id, checkpoint.deterministic_fingerprint
            ))?;
            for manifest in std::iter::once(&checkpoint.state).chain(&checkpoint.artifacts) {
                reachable.push(manifest.id.as_str().to_string())?;
            }
            Ok(())
        })
    })?;
    let ordered_path = ordered_heads.finish()?;
    let mut reader = BufReader::new(open_file(ordered_path).map_err(fs_error)?);
    while let Some(line) = read_sort_line(&mut reader)? {
        heads.string(&line)?;
    }
    Ok(())
}
