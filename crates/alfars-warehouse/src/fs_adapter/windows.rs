//! Thin Windows Parquet & warehouse protocol adapter over L1 `alfars_persistence::fs::windows`
//! (CR-116 / ADR-009 Stage 2b; decomposed into `fs_adapter::windows` in ADR-018 Stage 1a).

use std::fs;
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_persistence::PersistenceError;
use alfars_persistence::fs::windows::{
    WindowsExecutionError, WindowsExecutionPathShape, WindowsFileIdentity, WindowsStableDirectory,
    WindowsStableFile, create_ntfs_directories, execution_create_directories, execution_join_path,
    execution_move_verified_file, execution_sync_directory,
    execution_write_verified_atomic_file_with_hook, move_verified_file,
    normalize_absolute_fixed_path, remove_verified_file, write_verified_atomic_file_with_hook,
};
use parquet::file::reader::{ChunkReader, Length};

use super::{PreparedObject, sha256_file, validate_prepared_object};
use crate::types::{Canonical, WAREHOUSE_FORMAT_VERSION, fs_error, integrity};

#[cfg(test)]
thread_local! {
    static FAIL_AFTER_REPLACEMENT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn arm_fail_after_head_replacement() {
    FAIL_AFTER_REPLACEMENT.with(|armed| armed.set(true));
}

fn execution_limit() -> PersistenceError {
    PersistenceError::LimitExceeded(
        "execution artifact exceeded its declared bounded allocation".into(),
    )
}

fn execution_add(a: usize, b: usize) -> Result<usize, PersistenceError> {
    a.checked_add(b).ok_or_else(execution_limit)
}

fn execution_sum(values: &[usize]) -> Result<usize, PersistenceError> {
    values
        .iter()
        .try_fold(0usize, |total, &value| execution_add(total, value))
}

fn execution_arc_overhead<T>() -> Result<usize, PersistenceError> {
    let align = std::mem::align_of::<T>().max(std::mem::align_of::<usize>());
    let header = execution_add(std::mem::size_of::<usize>(), std::mem::size_of::<usize>())?;
    let rem = header % align;
    if rem == 0 {
        Ok(header)
    } else {
        execution_add(header, align - rem)
    }
}

pub(crate) fn win_error(error: String) -> io::Error {
    io::Error::other(error)
}

pub(crate) fn map_persistence_fs_error(error: PersistenceError) -> PersistenceError {
    match error {
        PersistenceError::Io(detail) => fs_error(io::Error::other(detail)),
        other => other,
    }
}

pub(crate) fn post_head_replace_hook(
    target: &Path,
    include_bare_head: bool,
) -> Result<(), PersistenceError> {
    #[cfg(test)]
    if (target
        .extension()
        .is_some_and(|extension| extension == "head")
        || (include_bare_head && target.file_name().is_some_and(|name| name == "head")))
        && FAIL_AFTER_REPLACEMENT.with(|armed| armed.replace(false))
    {
        return Err(fs_error(io::Error::other(
            "injected post-replacement flush failure",
        )));
    }
    #[cfg(not(test))]
    let _ = (target, include_bare_head);
    Ok(())
}

pub(crate) fn lock_error(error: std::fs::TryLockError, authority: bool) -> PersistenceError {
    match error {
        std::fs::TryLockError::WouldBlock if authority => PersistenceError::AuthorityBusy,
        std::fs::TryLockError::WouldBlock => PersistenceError::WriterBusy,
        std::fs::TryLockError::Error(e) => fs_error(e),
    }
}

pub(crate) fn normalize(path: &Path) -> Result<PathBuf, PersistenceError> {
    normalize_absolute_fixed_path(path)
}

pub(crate) fn create_dirs(path: &Path) -> io::Result<()> {
    create_ntfs_directories(path)
}

/// Thin Parquet `Length` + `ChunkReader` wrapper around L1 [`WindowsStableFile`].
///
/// The parent chain and leaf handle stay alive through Parquet decoding, not
/// merely through its preflight. Immutable opens prohibit writes and deletion.
#[derive(Debug)]
pub(crate) struct WarehouseFile(WindowsStableFile);

impl WarehouseFile {
    pub(crate) fn identity(&self) -> WindowsFileIdentity {
        self.0.identity()
    }

    pub(crate) fn metadata(&self) -> io::Result<fs::Metadata> {
        self.0.metadata()
    }

    pub(crate) fn sync_parent(&self) -> Result<(), PersistenceError> {
        self.0
            .revalidate_parent()
            .map_err(|e| fs_error(win_error(e)))
    }

    pub(crate) fn sync_all(&self) -> io::Result<()> {
        self.0.sync_all()
    }

    pub(crate) fn try_lock(&self) -> Result<(), std::fs::TryLockError> {
        self.0.try_lock()
    }

    pub(crate) fn try_lock_shared(&self) -> Result<(), std::fs::TryLockError> {
        self.0.try_lock_shared()
    }

    pub(crate) fn clone_reader(&self) -> io::Result<Self> {
        self.0.try_clone().map(Self)
    }

    pub(crate) fn execution_read_exact_at(&self, bytes: &mut [u8], offset: u64) -> io::Result<()> {
        self.0.read_exact_at(bytes, offset)
    }

    pub(crate) fn sync_all_execution(&self) -> Result<(), PersistenceError> {
        self.0
            .sync_all_execution()
            .map_err(execution_directory_error)
    }

    pub(crate) fn sync_parent_execution(&self) -> Result<(), PersistenceError> {
        self.0
            .revalidate_parent_execution()
            .map_err(execution_directory_error)
    }

    pub(crate) fn retained_heap_bytes(&self) -> Result<usize, PersistenceError> {
        execution_add(
            execution_arc_overhead::<WindowsStableDirectory>()?,
            self.0
                .retained_parent_allocation_bytes()
                .map_err(|error| fs_error(win_error(error)))?,
        )
    }
}

impl Read for WarehouseFile {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        self.0.read(bytes)
    }
}

impl Write for WarehouseFile {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

impl Seek for WarehouseFile {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.0.seek(position)
    }
}

impl Length for WarehouseFile {
    fn len(&self) -> u64 {
        Length::len(self.0.file())
    }
}

impl ChunkReader for WarehouseFile {
    type T = BufReader<Self>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        let mut reader = self.clone_reader()?;
        reader.seek(SeekFrom::Start(start))?;
        Ok(BufReader::new(reader))
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<bytes::Bytes> {
        self.0.file().get_bytes(start, length)
    }
}

pub(crate) fn open_file(path: impl AsRef<Path>) -> io::Result<WarehouseFile> {
    WindowsStableFile::open_immutable(path.as_ref()).map(WarehouseFile)
}

pub(crate) fn open_checkpoint_head(path: &Path) -> io::Result<WarehouseFile> {
    WindowsStableFile::open_deletable_reader(path).map(WarehouseFile)
}

pub(crate) fn write_atomic_head_file(
    directory: &Path,
    temporary_name: &str,
    target_name: &str,
    bytes: &[u8],
    include_bare_head_hook: bool,
) -> Result<(), PersistenceError> {
    if !matches!(
        temporary_name,
        ".publication-generation.tmp" | ".namespace-head.tmp" | ".head.tmp"
    ) {
        return Err(integrity("unknown reserved head temp name"));
    }
    if target_name.is_empty()
        || target_name == "."
        || target_name == ".."
        || target_name.contains(['/', '\\', '\0'])
    {
        return Err(integrity(
            "head target name must be a single path component",
        ));
    }
    let target = directory.join(target_name);
    write_verified_atomic_file_with_hook(directory, temporary_name, target_name, bytes, || {
        post_head_replace_hook(&target, include_bare_head_hook)
    })
    .map_err(map_persistence_fs_error)
}

pub(crate) fn write_checkpoint_head(
    directory: &Path,
    bytes: &[u8],
) -> Result<(), PersistenceError> {
    write_atomic_head_file(directory, ".head.tmp", "head", bytes, false)
}

pub(crate) fn cleanup_empty_staging_attempt(staged_path: &Path) {
    let Some(attempt_dir) = staged_path.parent() else {
        return;
    };
    let Some(staging_dir) = attempt_dir.parent() else {
        return;
    };
    if staging_dir.file_name() != Some(std::ffi::OsStr::new("staging")) {
        return;
    }
    let _ = fs::remove_dir(attempt_dir);
}

pub(crate) fn create_file(path: impl AsRef<Path>) -> io::Result<WarehouseFile> {
    WindowsStableFile::create_exclusive(path.as_ref()).map(WarehouseFile)
}

pub(crate) fn open_lock(path: &Path, create: bool) -> io::Result<WarehouseFile> {
    WindowsStableFile::open_lock(path, create).map(WarehouseFile)
}

pub(crate) fn remove_file(path: impl AsRef<Path>) -> io::Result<()> {
    remove_verified_file(path.as_ref())
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedBinding {
    source: Arc<WarehouseFile>,
    collision: Arc<Mutex<Option<Arc<WarehouseFile>>>>,
}

impl PreparedBinding {
    pub(crate) fn open(path: &Path) -> Result<Self, PersistenceError> {
        Ok(Self {
            source: Arc::new(open_checkpoint_head(path).map_err(fs_error)?),
            collision: Arc::new(Mutex::new(None)),
        })
    }

    fn check_source(&self, path: &Path) -> Result<(), PersistenceError> {
        let file = open_file(path).map_err(fs_error)?;
        if file.0.identity() != self.source.0.identity() {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }

    pub(crate) fn open_execution(
        path: &Path,
        strong: &WarehouseFile,
    ) -> Result<Self, PersistenceError> {
        let file = execution_open_checkpoint_head(path)?;
        if file.0.identity() != strong.0.identity() {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(Self {
            source: Arc::new(file),
            collision: Arc::new(Mutex::new(None)),
        })
    }

    pub(crate) fn retained_heap_bytes(&self) -> Result<usize, PersistenceError> {
        let mut bytes = execution_sum(&[
            execution_arc_overhead::<WarehouseFile>()?,
            std::mem::size_of::<WarehouseFile>(),
            self.source.retained_heap_bytes()?,
            execution_arc_overhead::<Mutex<Option<Arc<WarehouseFile>>>>()?,
            std::mem::size_of::<Mutex<Option<Arc<WarehouseFile>>>>(),
        ])?;
        let collision = self
            .collision
            .lock()
            .map_err(|_| integrity("windows binding mutex poisoned"))?;
        if let Some(file) = collision.as_ref()
            && !Arc::ptr_eq(file, &self.source)
        {
            bytes = execution_sum(&[
                bytes,
                execution_arc_overhead::<WarehouseFile>()?,
                std::mem::size_of::<WarehouseFile>(),
            ])?;
            if !Arc::ptr_eq(file.0.parent(), self.source.0.parent()) {
                bytes = execution_add(bytes, file.retained_heap_bytes()?)?;
            }
        }
        Ok(bytes)
    }
}

impl PartialEq for PreparedBinding {
    fn eq(&self, other: &Self) -> bool {
        self.source.0.identity() == other.source.0.identity()
    }
}

impl Eq for PreparedBinding {}

pub(crate) fn validate_binding(
    object: &PreparedObject,
    path: &Path,
) -> Result<(), PersistenceError> {
    object.binding.check_source(path)?;
    if object.final_path.exists() {
        let file = open_checkpoint_head(&object.final_path).map_err(fs_error)?;
        if file.metadata().map_err(fs_error)?.len() != object.byte_len
            || sha256_file(&object.final_path)? != object.file_sha256
        {
            return Err(PersistenceError::Collision(
                "existing immutable object differs".into(),
            ));
        }
        *object
            .binding
            .collision
            .lock()
            .map_err(|_| integrity("windows binding mutex poisoned"))? = Some(Arc::new(file));
    }
    Ok(())
}

pub(crate) fn promote_prevalidated_immutable(
    object: &PreparedObject,
) -> Result<(), PersistenceError> {
    create_dirs(
        object
            .final_path
            .parent()
            .ok_or_else(|| integrity("object has no parent"))?,
    )
    .map_err(fs_error)?;
    if object.final_path.exists() {
        let file = open_file(&object.final_path).map_err(fs_error)?;
        let collision = object
            .binding
            .collision
            .lock()
            .map_err(|_| integrity("windows binding mutex poisoned"))?;
        if file.0.identity() != object.binding.source.0.identity()
            && collision
                .as_ref()
                .is_none_or(|held| held.0.identity() != file.0.identity())
        {
            return Err(PersistenceError::Conflict(
                "immutable destination appeared after prevalidation; revalidate before retry"
                    .into(),
            ));
        }
        if file.metadata().map_err(fs_error)?.len() != object.byte_len {
            return Err(PersistenceError::FingerprintMismatch);
        }
        if object.staged_path != object.final_path {
            let _ = remove_file(&object.staged_path);
            cleanup_empty_staging_attempt(&object.staged_path);
        }
        return Ok(());
    }
    object.binding.check_source(&object.staged_path)?;
    move_verified_file(
        &object.staged_path,
        &object.final_path,
        false,
        object.binding.source.0.identity(),
    )
    .map_err(map_persistence_fs_error)?;
    object.binding.check_source(&object.final_path)?;
    cleanup_empty_staging_attempt(&object.staged_path);
    Ok(())
}

pub(crate) fn promote_immutable(object: &PreparedObject) -> Result<(), PersistenceError> {
    validate_prepared_object(object)?;
    promote_prevalidated_immutable(object)
}

pub(crate) fn execution_directory_error(error: WindowsExecutionError) -> PersistenceError {
    match error {
        WindowsExecutionError::Capacity(reason) => PersistenceError::LimitExceeded(reason.into()),
        WindowsExecutionError::Io(error) => execution_io_error(error),
        WindowsExecutionError::Filesystem(reason) => fs_error(win_error(reason)),
    }
}

fn execution_io_error(error: io::Error) -> PersistenceError {
    if error.kind() == io::ErrorKind::NotFound {
        PersistenceError::NotFound
    } else {
        fs_error(error)
    }
}

pub(crate) fn execution_identity_scratch_bytes() -> Result<usize, PersistenceError> {
    alfars_persistence::fs::windows::execution_identity_scratch_bytes()
        .map_err(execution_directory_error)
}

pub(crate) fn execution_metadata_scratch_bytes() -> Result<usize, PersistenceError> {
    alfars_persistence::fs::windows::execution_metadata_scratch_bytes()
        .map_err(execution_directory_error)
}

pub(crate) fn execution_file_length(file: &WarehouseFile) -> Result<u64, PersistenceError> {
    file.metadata()
        .map(|metadata| metadata.len())
        .map_err(fs_error)
}

pub(crate) fn execution_path_shape(
    root: &Path,
    suffix: &[&str],
) -> Result<WindowsExecutionPathShape, PersistenceError> {
    WindowsExecutionPathShape::derive(root, suffix).map_err(execution_directory_error)
}

pub(crate) fn execution_path(root: &Path, suffix: &[&str]) -> Result<PathBuf, PersistenceError> {
    execution_join_path(root, suffix).map_err(|error| match error {
        WindowsExecutionError::Capacity(_) => execution_limit(),
        other => execution_directory_error(other),
    })
}

pub(crate) fn execution_file_owned(file: &WarehouseFile) -> Result<usize, PersistenceError> {
    execution_add(
        std::mem::size_of::<WarehouseFile>(),
        file.retained_heap_bytes()?,
    )
}

pub(crate) fn execution_file_owned_bound(
    shape: WindowsExecutionPathShape,
) -> Result<usize, PersistenceError> {
    execution_sum(&[
        std::mem::size_of::<WarehouseFile>(),
        execution_arc_overhead::<WindowsStableDirectory>()?,
        shape
            .directory_owned_bytes()
            .map_err(execution_directory_error)?,
    ])
}

pub(crate) fn execution_binding_owned_bound(
    parent: WindowsExecutionPathShape,
) -> Result<usize, PersistenceError> {
    execution_sum(&[
        std::mem::size_of::<PreparedBinding>(),
        execution_arc_overhead::<WarehouseFile>()?,
        execution_file_owned_bound(parent)?,
        execution_arc_overhead::<Mutex<Option<Arc<WarehouseFile>>>>()?,
        std::mem::size_of::<Mutex<Option<Arc<WarehouseFile>>>>(),
    ])
}

pub(crate) fn execution_open_file(path: &Path) -> Result<WarehouseFile, PersistenceError> {
    WindowsStableFile::open_execution_immutable(path)
        .map(WarehouseFile)
        .map_err(execution_directory_error)
}

pub(crate) fn execution_create_file(path: &Path) -> Result<WarehouseFile, PersistenceError> {
    WindowsStableFile::create_execution_exclusive(path)
        .map(WarehouseFile)
        .map_err(execution_directory_error)
}

pub(crate) fn execution_open_checkpoint_head(
    path: &Path,
) -> Result<WarehouseFile, PersistenceError> {
    WindowsStableFile::open_execution_deletable_reader(path)
        .map(WarehouseFile)
        .map_err(execution_directory_error)
}

pub(crate) fn execution_open_checkpoint_head_optional(
    path: &Path,
) -> Result<Option<WarehouseFile>, PersistenceError> {
    match execution_open_checkpoint_head(path) {
        Ok(file) => Ok(Some(file)),
        Err(PersistenceError::NotFound) => Ok(None),
        Err(error) => Err(error),
    }
}

pub(crate) fn execution_open_file_optional(
    path: &Path,
) -> Result<Option<WarehouseFile>, PersistenceError> {
    match execution_open_file(path) {
        Ok(file) => Ok(Some(file)),
        Err(PersistenceError::NotFound) => Ok(None),
        Err(error) => Err(error),
    }
}

pub(crate) fn execution_open_lock(
    path: &Path,
    create: bool,
) -> Result<WarehouseFile, PersistenceError> {
    WindowsStableFile::open_execution_lock(path, create)
        .map(WarehouseFile)
        .map_err(execution_directory_error)
}

pub(crate) fn execution_create_dirs(path: &Path) -> Result<(), PersistenceError> {
    execution_create_directories(path).map_err(execution_directory_error)
}

pub(crate) fn execution_sync_dir(path: &Path) -> Result<(), PersistenceError> {
    execution_sync_directory(path).map_err(execution_directory_error)
}

// Fixed canonical generation records are parsed and written without serde
// visitors or a second serialized owner. These bytes match the existing record.
pub(crate) const EXECUTION_GENERATION_PREFIX: &[u8] = b"{\"format_version\":1,\"generation\":";
pub(crate) const EXECUTION_GENERATION_HASH: &[u8] = b",\"deterministic_fingerprint\":\"";
pub(crate) const EXECUTION_GENERATION_MAX: usize =
    EXECUTION_GENERATION_PREFIX.len() + 20 + EXECUTION_GENERATION_HASH.len() + 64 + 2;

pub(crate) fn execution_hex_matches(digest: &[u8; 32], text: &[u8]) -> bool {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    text.len() == 64
        && digest.iter().enumerate().all(|(index, byte)| {
            text[2 * index] == HEX[usize::from(byte >> 4)]
                && text[2 * index + 1] == HEX[usize::from(byte & 15)]
        })
}

pub(crate) fn execution_generation_digest(generation: u64) -> [u8; 32] {
    let mut canonical = Canonical::domain(b"alfars.warehouse-publication-generation\0");
    canonical.u16(WAREHOUSE_FORMAT_VERSION);
    canonical.u64(generation);
    canonical.finish()
}

fn execution_hash_matches(
    file: &WarehouseFile,
    expected_length: u64,
    expected: &str,
) -> Result<bool, PersistenceError> {
    if execution_file_length(file)? != expected_length {
        return Ok(false);
    }
    let mut buffer = [0u8; 4096];
    let mut hasher = Sha256Sink::new();
    let mut offset = 0u64;
    while offset < expected_length {
        let count = usize::try_from((expected_length - offset).min(buffer.len() as u64))
            .map_err(|_| execution_limit())?;
        file.execution_read_exact_at(&mut buffer[..count], offset)
            .map_err(fs_error)?;
        hasher.write_all(&buffer[..count]).map_err(fs_error)?;
        offset = offset
            .checked_add(count as u64)
            .ok_or_else(execution_limit)?;
    }
    Ok(execution_hex_matches(
        &hasher.finish().1,
        expected.as_bytes(),
    ))
}

pub(crate) fn execution_validate_binding(
    object: &PreparedObject,
    path: &Path,
) -> Result<(), PersistenceError> {
    let source = execution_open_file(path)?;
    if source.0.identity() != object.binding.source.0.identity() {
        return Err(PersistenceError::FingerprintMismatch);
    }
    drop(source);
    let Some(file) = execution_open_checkpoint_head_optional(&object.final_path)? else {
        return Ok(());
    };
    if !execution_hash_matches(&file, object.byte_len, &object.file_sha256)? {
        return Err(PersistenceError::Collision(
            "existing immutable object differs".into(),
        ));
    }
    if object
        .binding
        .collision
        .lock()
        .map_err(|_| integrity("windows binding mutex poisoned"))?
        .as_ref()
        .is_some_and(|held| held.0.identity() == file.0.identity())
    {
        return Ok(());
    }
    let next = Arc::new(file);
    let previous = object
        .binding
        .collision
        .lock()
        .map_err(|_| integrity("windows binding mutex poisoned"))?
        .replace(next);
    drop(previous);
    Ok(())
}

pub(crate) fn execution_promote_immutable(object: &PreparedObject) -> Result<(), PersistenceError> {
    execution_create_dirs(
        object
            .final_path
            .parent()
            .ok_or_else(|| integrity("object has no parent"))?,
    )?;
    if let Some(file) = execution_open_file_optional(&object.final_path)? {
        let collision = object
            .binding
            .collision
            .lock()
            .map_err(|_| integrity("windows binding mutex poisoned"))?;
        if file.0.identity() != object.binding.source.0.identity()
            && collision
                .as_ref()
                .is_none_or(|held| held.0.identity() != file.0.identity())
        {
            return Err(PersistenceError::Conflict(
                "immutable destination appeared after prevalidation; revalidate before retry"
                    .into(),
            ));
        }
        if execution_file_length(&file)? != object.byte_len {
            return Err(PersistenceError::FingerprintMismatch);
        }
        return Ok(());
    }
    let source = execution_open_file(&object.staged_path)?;
    if source.0.identity() != object.binding.source.0.identity() {
        return Err(PersistenceError::FingerprintMismatch);
    }
    drop(source);
    execution_move_verified_file(
        &object.staged_path,
        &object.final_path,
        false,
        object.binding.source.0.identity(),
    )
    .map_err(map_persistence_fs_error)?;
    let final_file = execution_open_file(&object.final_path)?;
    if final_file.0.identity() != object.binding.source.0.identity() {
        return Err(PersistenceError::FingerprintMismatch);
    }
    cleanup_empty_staging_attempt(&object.staged_path);
    Ok(())
}

pub(crate) fn execution_write_head(
    target: &Path,
    temporary_name: &str,
    bytes: &[u8],
) -> Result<(), PersistenceError> {
    execution_write_verified_atomic_file_with_hook(target, temporary_name, bytes, || {
        post_head_replace_hook(target, true)
    })
    .map_err(map_persistence_fs_error)
}

pub(crate) fn execution_write_checkpoint_head(
    directory: &Path,
    bytes: &[u8],
) -> Result<(), PersistenceError> {
    let target = execution_path(directory, &["head"])?;
    execution_write_head(&target, ".head.tmp", bytes)
}

#[cfg(test)]
pub(crate) fn execution_fail_after_next_head_replacement() {
    FAIL_AFTER_REPLACEMENT.with(|armed| armed.set(true));
}
