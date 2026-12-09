//! Pure physical Windows NTFS storage primitives (ADR-009 Domain 1).
//!
//! Consolidates fixed-volume NTFS verification, parent-anchored [`WindowsStableFile`]
//! handles, share-mode/reparse-point admission, verified same-volume moves and
//! atomic replacements, and CR-183a bounded execution variants.
//!
//! Strictly format-agnostic: zero Parquet, Arrow, or upper-layer warehouse types.

use std::fmt;
use std::fs::{File, Metadata, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::PersistenceError;

use super::{
    WindowsExecutionError, WindowsExecutionPathShape, WindowsFileIdentity, WindowsNodeKind,
    WindowsStableDirectory, execution_inspect_physical_object, inspect_physical_object,
};

const OPEN_REPARSE_POINT: u32 = 0x0020_0000;
const READ_ATTRIBUTES: u32 = 0x80;
const BACKUP_SEMANTICS: u32 = 0x0200_0000;

/// Win32 `FILE_SHARE_READ` flag.
pub const WINDOWS_SHARE_READ: u32 = 1;
/// Win32 `FILE_SHARE_WRITE` flag.
pub const WINDOWS_SHARE_WRITE: u32 = 2;
/// Win32 `FILE_SHARE_DELETE` flag.
pub const WINDOWS_SHARE_DELETE: u32 = 4;

fn win_error(error: String) -> io::Error {
    io::Error::other(error)
}

fn path_text(path: &Path) -> Result<&str, PersistenceError> {
    path.to_str().ok_or_else(|| {
        PersistenceError::Integrity("Windows storage path is not valid UTF-8".into())
    })
}

fn map_execution_error(error: WindowsExecutionError) -> PersistenceError {
    match error {
        WindowsExecutionError::Capacity(reason) => PersistenceError::LimitExceeded(reason.into()),
        WindowsExecutionError::Io(io_err) if io_err.kind() == io::ErrorKind::NotFound => {
            PersistenceError::NotFound
        }
        WindowsExecutionError::Io(io_err) => PersistenceError::Io(io_err.to_string()),
        WindowsExecutionError::Filesystem(reason) => PersistenceError::Io(reason),
    }
}

/// Size of `winsafe::WString` in bytes for CR-183a native call scratch-memory accounting
/// without exposing `winsafe` to upper-layer crates.
pub const fn windows_wide_string_size_bytes() -> usize {
    std::mem::size_of::<winsafe::WString>()
}

/// Validates and normalizes an absolute Windows fixed-drive path.
pub fn normalize_absolute_fixed_path(path: &Path) -> Result<PathBuf, PersistenceError> {
    if !path.is_absolute() {
        return Err(PersistenceError::UnsupportedFilesystem(
            "Windows fixed storage requires an absolute drive path".into(),
        ));
    }
    crate::fs::windows_lexical_absolute(path).map_err(PersistenceError::UnsupportedFilesystem)
}

/// Verifies that `path` resides on a fixed local NTFS volume (`DRIVE_FIXED` + `"NTFS"`).
pub fn validate_fixed_ntfs_volume(path: &Path) -> io::Result<()> {
    let text = path
        .to_str()
        .ok_or_else(|| io::Error::other("non-Unicode storage path"))?;
    let drive = text
        .get(..3)
        .ok_or_else(|| io::Error::other("Windows storage path lacks a drive prefix"))?;
    if winsafe::GetDriveType(Some(drive)) != winsafe::co::DRIVE::FIXED {
        return Err(io::Error::other(
            "storage requires a fixed local NTFS volume",
        ));
    }
    let mut name = String::new();
    winsafe::GetVolumeInformation(Some(drive), None, None, None, None, Some(&mut name))
        .map_err(io::Error::other)?;
    if name != "NTFS" {
        return Err(io::Error::other("storage requires NTFS"));
    }
    Ok(())
}

/// Creates directory hierarchy on a verified fixed NTFS volume and revalidates
/// the full ancestor chain.
pub fn create_ntfs_directories(path: &Path) -> io::Result<()> {
    let path = normalize_absolute_fixed_path(path).map_err(io::Error::other)?;
    validate_fixed_ntfs_volume(&path)?;
    WindowsStableDirectory::create_all(&path)
        .map_err(win_error)?
        .revalidate()
        .map_err(win_error)
}

/// CR-183a bounded-allocation directory creation on a verified NTFS ancestor chain.
pub fn execution_create_directories(path: &Path) -> Result<(), WindowsExecutionError> {
    let _directory = WindowsStableDirectory::create_all_execution(path)?;
    Ok(())
}

/// CR-183a bounded-allocation directory metadata flush.
pub fn execution_sync_directory(path: &Path) -> Result<(), WindowsExecutionError> {
    let directory = WindowsStableDirectory::open_execution(path)?;
    directory.sync_all_execution()
}

/// CR-183a bounded-allocation exact path construction under `root`.
pub fn execution_join_path(root: &Path, suffix: &[&str]) -> Result<PathBuf, WindowsExecutionError> {
    let shape = WindowsExecutionPathShape::derive(root, suffix)?;
    let mut path = PathBuf::new();
    path.try_reserve_exact(shape.path_bytes)
        .map_err(|_| WindowsExecutionError::Capacity("Windows execution path allocation failed"))?;
    path.push(root);
    for component in suffix {
        path.push(component);
    }
    Ok(path)
}

/// Checks whether a file or directory exists at `path` without following reparse points
/// and without allocating metadata structures beyond the handle probe.
pub fn execution_path_exists_nofollow(path: &Path) -> io::Result<bool> {
    match OpenOptions::new()
        .read(true)
        .access_mode(READ_ATTRIBUTES)
        .share_mode(WINDOWS_SHARE_READ | WINDOWS_SHARE_WRITE | WINDOWS_SHARE_DELETE)
        .custom_flags(OPEN_REPARSE_POINT | BACKUP_SEMANTICS)
        .open(path)
    {
        Ok(file) => {
            drop(file);
            Ok(true)
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

/// Parent-anchored physical Windows NTFS file handle immune to ancestor rename
/// or reparse-point substitution while held.
pub struct WindowsStableFile {
    file: File,
    parent: Arc<WindowsStableDirectory>,
    identity: WindowsFileIdentity,
}

impl fmt::Debug for WindowsStableFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WindowsStableFile")
            .field("identity", &self.identity)
            .finish()
    }
}

impl WindowsStableFile {
    /// Opens or exclusively creates a single-link non-reparse regular file on a
    /// fixed NTFS volume while retaining the full ancestor directory chain.
    pub fn open(path: &Path, write: bool, create_new: bool, share_mode: u32) -> io::Result<Self> {
        let path = normalize_absolute_fixed_path(path).map_err(io::Error::other)?;
        let parent = Arc::new(
            WindowsStableDirectory::open(
                path.parent()
                    .ok_or_else(|| io::Error::other("file has no parent"))?,
            )
            .map_err(win_error)?,
        );
        let file = OpenOptions::new()
            .read(true)
            .write(write)
            .create_new(create_new)
            .share_mode(share_mode)
            .custom_flags(OPEN_REPARSE_POINT)
            .open(&path)?;
        let identity =
            inspect_physical_object(&file, WindowsNodeKind::File, Some(parent.volume_serial()))
                .map_err(win_error)?;
        parent.revalidate().map_err(win_error)?;
        Ok(Self {
            file,
            parent,
            identity,
        })
    }

    /// Opens an immutable reader (`SHARE_READ` only; blocks concurrent writes and deletion).
    pub fn open_immutable(path: &Path) -> io::Result<Self> {
        Self::open(path, false, false, WINDOWS_SHARE_READ)
    }

    /// Opens a reader allowing concurrent rename/replacement (`SHARE_READ | SHARE_DELETE`).
    pub fn open_deletable_reader(path: &Path) -> io::Result<Self> {
        Self::open(
            path,
            false,
            false,
            WINDOWS_SHARE_READ | WINDOWS_SHARE_DELETE,
        )
    }

    /// Exclusively creates a new regular file (`create_new`, `SHARE_READ`).
    pub fn create_exclusive(path: &Path) -> io::Result<Self> {
        Self::open(path, true, true, WINDOWS_SHARE_READ)
    }

    /// Opens (optionally creating) a lock file (`SHARE_READ | SHARE_WRITE`).
    pub fn open_lock(path: &Path, create: bool) -> io::Result<Self> {
        if create {
            match Self::open(path, true, true, WINDOWS_SHARE_READ | WINDOWS_SHARE_WRITE) {
                Ok(file) => return Ok(file),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
        Self::open(path, true, false, WINDOWS_SHARE_READ | WINDOWS_SHARE_WRITE)
    }

    /// CR-183a bounded-allocation open of a parent-anchored NTFS file.
    pub fn open_execution(
        path: &Path,
        write: bool,
        create_new: bool,
        share_mode: u32,
    ) -> Result<Self, WindowsExecutionError> {
        let _shape = WindowsExecutionPathShape::derive(path, &[])?;
        let parent_path = path.parent().ok_or_else(|| {
            WindowsExecutionError::Filesystem("execution file has no parent".into())
        })?;
        let parent = Arc::new(WindowsStableDirectory::open_execution(parent_path)?);
        let file = OpenOptions::new()
            .read(true)
            .write(write)
            .create_new(create_new)
            .share_mode(share_mode)
            .custom_flags(OPEN_REPARSE_POINT)
            .open(path)
            .map_err(WindowsExecutionError::Io)?;
        let identity = execution_inspect_physical_object(
            &file,
            WindowsNodeKind::File,
            Some(parent.volume_serial()),
        )?;
        parent.revalidate_execution()?;
        Ok(Self {
            file,
            parent,
            identity,
        })
    }

    /// CR-183a bounded-allocation immutable reader (`SHARE_READ`).
    pub fn open_execution_immutable(path: &Path) -> Result<Self, WindowsExecutionError> {
        Self::open_execution(path, false, false, WINDOWS_SHARE_READ)
    }

    /// CR-183a bounded-allocation deletable reader (`SHARE_READ | SHARE_DELETE`).
    pub fn open_execution_deletable_reader(path: &Path) -> Result<Self, WindowsExecutionError> {
        Self::open_execution(
            path,
            false,
            false,
            WINDOWS_SHARE_READ | WINDOWS_SHARE_DELETE,
        )
    }

    /// CR-183a bounded-allocation exclusive file creation (`SHARE_READ`).
    pub fn create_execution_exclusive(path: &Path) -> Result<Self, WindowsExecutionError> {
        Self::open_execution(path, true, true, WINDOWS_SHARE_READ)
    }

    /// CR-183a bounded-allocation lock file open (with optional create-if-absent).
    pub fn open_execution_lock(path: &Path, create: bool) -> Result<Self, WindowsExecutionError> {
        if !create {
            return Self::open_execution(
                path,
                true,
                false,
                WINDOWS_SHARE_READ | WINDOWS_SHARE_WRITE,
            );
        }
        let _shape = WindowsExecutionPathShape::derive(path, &[])?;
        let parent_path = path.parent().ok_or_else(|| {
            WindowsExecutionError::Filesystem("execution lock has no parent".into())
        })?;
        let parent = Arc::new(WindowsStableDirectory::open_execution(parent_path)?);
        let opened = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .share_mode(WINDOWS_SHARE_READ | WINDOWS_SHARE_WRITE)
            .custom_flags(OPEN_REPARSE_POINT)
            .open(path);
        let file = match opened {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => OpenOptions::new()
                .read(true)
                .write(true)
                .share_mode(WINDOWS_SHARE_READ | WINDOWS_SHARE_WRITE)
                .custom_flags(OPEN_REPARSE_POINT)
                .open(path)
                .map_err(WindowsExecutionError::Io)?,
            Err(error) => return Err(WindowsExecutionError::Io(error)),
        };
        let identity = execution_inspect_physical_object(
            &file,
            WindowsNodeKind::File,
            Some(parent.volume_serial()),
        )?;
        parent.revalidate_execution()?;
        Ok(Self {
            file,
            parent,
            identity,
        })
    }

    /// Verified NTFS `(volume_serial, file_index)` identity captured on open.
    pub fn identity(&self) -> WindowsFileIdentity {
        self.identity
    }

    /// Borrows the retained ancestor directory guard.
    pub fn parent(&self) -> &Arc<WindowsStableDirectory> {
        &self.parent
    }

    /// Borrows the underlying OS `File` handle (e.g., for upper-layer format adapters).
    pub fn file(&self) -> &File {
        &self.file
    }

    /// Queries metadata on the opened handle.
    pub fn metadata(&self) -> io::Result<Metadata> {
        self.file.metadata()
    }

    /// Revalidates the retained parent directory chain.
    pub fn revalidate_parent(&self) -> Result<(), String> {
        self.parent.revalidate()
    }

    /// CR-183a bounded-allocation parent chain revalidation.
    pub fn revalidate_parent_execution(&self) -> Result<(), WindowsExecutionError> {
        self.parent.revalidate_execution()
    }

    /// Flushes file data to disk and revalidates the parent chain.
    pub fn sync_all(&self) -> io::Result<()> {
        self.file.sync_all()?;
        self.parent.revalidate().map_err(win_error)
    }

    /// CR-183a bounded-allocation file flush and parent chain revalidation.
    pub fn sync_all_execution(&self) -> Result<(), WindowsExecutionError> {
        self.file.sync_all().map_err(WindowsExecutionError::Io)?;
        self.parent.revalidate_execution()
    }

    /// Non-blocking exclusive OS file lock.
    pub fn try_lock(&self) -> Result<(), std::fs::TryLockError> {
        self.file.try_lock()
    }

    /// Non-blocking shared OS file lock.
    pub fn try_lock_shared(&self) -> Result<(), std::fs::TryLockError> {
        self.file.try_lock_shared()
    }

    /// Duplicates the OS handle while sharing the retained ancestor chain.
    pub fn try_clone(&self) -> io::Result<Self> {
        Ok(Self {
            file: self.file.try_clone()?,
            parent: Arc::clone(&self.parent),
            identity: self.identity,
        })
    }

    /// Positioned exact read (`seek_read`) retrying `Interrupted` with checked offset arithmetic.
    pub fn read_exact_at(&self, mut bytes: &mut [u8], mut offset: u64) -> io::Result<()> {
        while !bytes.is_empty() {
            match self.file.seek_read(bytes, offset) {
                Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof)),
                Ok(count) => {
                    offset = offset
                        .checked_add(
                            u64::try_from(count)
                                .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?,
                        )
                        .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
                    bytes = &mut bytes[count..];
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    /// Heap bytes retained by the anchored parent directory chain.
    pub fn retained_parent_allocation_bytes(&self) -> Result<usize, String> {
        self.parent.retained_allocation_bytes()
    }
}

impl Read for WindowsStableFile {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        self.file.read(bytes)
    }
}

impl Write for WindowsStableFile {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.file.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

impl Seek for WindowsStableFile {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.file.seek(position)
    }
}

/// Holds the parent chain, rejects reparse/hard-linked files, removes the leaf,
/// and flushes the parent directory.
pub fn remove_verified_file(path: &Path) -> io::Result<()> {
    let file = WindowsStableFile::open_deletable_reader(path)?;
    std::fs::remove_file(path)?;
    file.parent().sync_all().map_err(win_error)
}

/// CR-183a bounded-allocation optional verified file removal (no-op if `NotFound`).
pub fn execution_remove_verified_file_optional(path: &Path) -> Result<(), WindowsExecutionError> {
    let file = match WindowsStableFile::open_execution_deletable_reader(path) {
        Ok(file) => file,
        Err(WindowsExecutionError::Io(error)) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(());
        }
        Err(error) => return Err(error),
    };
    std::fs::remove_file(path).map_err(WindowsExecutionError::Io)?;
    file.parent().sync_all_execution()
}

/// Same-volume verified NTFS file move (replacing or `MOVEFILE_WRITE_THROUGH` non-replacing)
/// enforcing source identity before and after rename, rejecting read-only replacement targets,
/// invoking `before_parent_sync` after final identity check, and flushing both parent directories.
pub fn move_verified_file_with_hook<F>(
    source: &Path,
    target: &Path,
    replace: bool,
    expected: WindowsFileIdentity,
    before_parent_sync: F,
) -> Result<(), PersistenceError>
where
    F: FnOnce() -> Result<(), PersistenceError>,
{
    let source_parent = WindowsStableDirectory::open(
        source
            .parent()
            .ok_or_else(|| PersistenceError::Integrity("source has no parent".into()))?,
    )
    .map_err(PersistenceError::Io)?;
    let target_parent = WindowsStableDirectory::open(
        target
            .parent()
            .ok_or_else(|| PersistenceError::Integrity("target has no parent".into()))?,
    )
    .map_err(PersistenceError::Io)?;
    if source_parent.volume_serial() != target_parent.volume_serial() {
        return Err(PersistenceError::Integrity(
            "Windows file move crosses volumes".into(),
        ));
    }
    let source_guard = WindowsStableFile::open_deletable_reader(source)
        .map_err(|error| PersistenceError::Io(error.to_string()))?;
    if source_guard.identity() != expected {
        return Err(PersistenceError::FingerprintMismatch);
    }
    let result = if replace {
        match WindowsStableFile::open_deletable_reader(target) {
            Ok(target_guard) => {
                if target_guard
                    .metadata()
                    .map_err(|error| PersistenceError::Io(error.to_string()))?
                    .permissions()
                    .readonly()
                {
                    return Err(PersistenceError::Io(
                        io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            "replacement target is read-only",
                        )
                        .to_string(),
                    ));
                }
                std::fs::rename(source, target)
                    .map_err(|error| PersistenceError::Io(error.to_string()))
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                std::fs::rename(source, target)
                    .map_err(|error| PersistenceError::Io(error.to_string()))
            }
            Err(error) => Err(PersistenceError::Io(error.to_string())),
        }
    } else {
        winsafe::MoveFileEx(
            path_text(source)?,
            Some(path_text(target)?),
            winsafe::co::MOVEFILE::WRITE_THROUGH,
        )
        .map_err(|error| {
            PersistenceError::Io(format!(
                "immutable move {} -> {}: {error}",
                source.display(),
                target.display()
            ))
        })
    };
    source_parent.revalidate().map_err(PersistenceError::Io)?;
    target_parent.revalidate().map_err(PersistenceError::Io)?;
    result?;
    let final_guard = WindowsStableFile::open_immutable(target)
        .map_err(|error| PersistenceError::Io(error.to_string()))?;
    if final_guard.identity() != expected {
        return Err(PersistenceError::FingerprintMismatch);
    }
    before_parent_sync()?;
    source_parent.sync_all().map_err(PersistenceError::Io)?;
    target_parent.sync_all().map_err(PersistenceError::Io)
}

/// Same-volume verified NTFS file move without a post-replace hook.
pub fn move_verified_file(
    source: &Path,
    target: &Path,
    replace: bool,
    expected: WindowsFileIdentity,
) -> Result<(), PersistenceError> {
    move_verified_file_with_hook(source, target, replace, expected, || Ok(()))
}

/// CR-183a bounded-allocation verified NTFS file move with an optional post-replace hook.
pub fn execution_move_verified_file_with_hook<F>(
    source: &Path,
    target: &Path,
    replace: bool,
    expected: WindowsFileIdentity,
    before_parent_sync: F,
) -> Result<(), PersistenceError>
where
    F: FnOnce() -> Result<(), PersistenceError>,
{
    let source_parent = WindowsStableDirectory::open_execution(
        source
            .parent()
            .ok_or_else(|| PersistenceError::Integrity("source has no parent".into()))?,
    )
    .map_err(map_execution_error)?;
    let target_parent = WindowsStableDirectory::open_execution(
        target
            .parent()
            .ok_or_else(|| PersistenceError::Integrity("target has no parent".into()))?,
    )
    .map_err(map_execution_error)?;
    if source_parent.volume_serial() != target_parent.volume_serial() {
        return Err(PersistenceError::Integrity(
            "Windows file move crosses volumes".into(),
        ));
    }
    let source_guard =
        WindowsStableFile::open_execution_deletable_reader(source).map_err(map_execution_error)?;
    if source_guard.identity() != expected {
        return Err(PersistenceError::FingerprintMismatch);
    }
    let target_guard = if replace {
        match WindowsStableFile::open_execution_deletable_reader(target) {
            Ok(file) => Some(file),
            Err(WindowsExecutionError::Io(error)) if error.kind() == io::ErrorKind::NotFound => {
                None
            }
            Err(error) => return Err(map_execution_error(error)),
        }
    } else {
        None
    };
    if let Some(file) = &target_guard
        && file
            .metadata()
            .map_err(|error| PersistenceError::Io(error.to_string()))?
            .permissions()
            .readonly()
    {
        return Err(PersistenceError::Io(
            io::Error::from(io::ErrorKind::PermissionDenied).to_string(),
        ));
    }
    let moved = if replace {
        std::fs::rename(source, target).map_err(|error| PersistenceError::Io(error.to_string()))
    } else {
        winsafe::MoveFileEx(
            path_text(source)?,
            Some(path_text(target)?),
            winsafe::co::MOVEFILE::WRITE_THROUGH,
        )
        .map_err(|error| PersistenceError::Io(error.to_string()))
    };
    source_parent
        .revalidate_execution()
        .map_err(map_execution_error)?;
    target_parent
        .revalidate_execution()
        .map_err(map_execution_error)?;
    moved?;
    let final_guard =
        WindowsStableFile::open_execution_immutable(target).map_err(map_execution_error)?;
    if final_guard.identity() != expected {
        return Err(PersistenceError::FingerprintMismatch);
    }
    before_parent_sync()?;
    source_parent
        .sync_all_execution()
        .map_err(map_execution_error)?;
    target_parent
        .sync_all_execution()
        .map_err(map_execution_error)
}

/// CR-183a bounded-allocation verified NTFS file move without a post-replace hook.
pub fn execution_move_verified_file(
    source: &Path,
    target: &Path,
    replace: bool,
    expected: WindowsFileIdentity,
) -> Result<(), PersistenceError> {
    execution_move_verified_file_with_hook(source, target, replace, expected, || Ok(()))
}

/// Writes `bytes` to a reserved sibling `temp_name` inside `directory`, flushes data,
/// atomically replaces `target_name` with identity verification, and flushes `directory`.
pub fn write_verified_atomic_file_with_hook<F>(
    directory: &Path,
    temp_name: &str,
    target_name: &str,
    bytes: &[u8],
    before_parent_sync: F,
) -> Result<(), PersistenceError>
where
    F: FnOnce() -> Result<(), PersistenceError>,
{
    let parent = WindowsStableDirectory::open(directory).map_err(PersistenceError::Io)?;
    let temporary = directory.join(temp_name);
    let target = directory.join(target_name);
    match std::fs::symlink_metadata(&temporary) {
        Ok(_) => remove_verified_file(&temporary)
            .map_err(|error| PersistenceError::Io(error.to_string()))?,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(PersistenceError::Io(error.to_string())),
    }
    let mut file = WindowsStableFile::create_exclusive(&temporary)
        .map_err(|error| PersistenceError::Io(error.to_string()))?;
    file.write_all(bytes)
        .map_err(|error| PersistenceError::Io(error.to_string()))?;
    file.sync_all()
        .map_err(|error| PersistenceError::Io(error.to_string()))?;
    let identity = file.identity();
    drop(file);
    move_verified_file_with_hook(&temporary, &target, true, identity, before_parent_sync)?;
    parent.sync_all().map_err(PersistenceError::Io)
}

/// CR-183a bounded-allocation atomic sibling-temp write and replacement into `target`.
pub fn execution_write_verified_atomic_file_with_hook<F>(
    target: &Path,
    temp_name: &str,
    bytes: &[u8],
    before_parent_sync: F,
) -> Result<(), PersistenceError>
where
    F: FnOnce() -> Result<(), PersistenceError>,
{
    let parent_path = target
        .parent()
        .ok_or_else(|| PersistenceError::Integrity("target file has no parent".into()))?;
    let parent =
        WindowsStableDirectory::open_execution(parent_path).map_err(map_execution_error)?;
    let temporary = execution_join_path(parent_path, &[temp_name]).map_err(map_execution_error)?;
    execution_remove_verified_file_optional(&temporary).map_err(map_execution_error)?;
    let mut file =
        WindowsStableFile::create_execution_exclusive(&temporary).map_err(map_execution_error)?;
    file.write_all(bytes)
        .map_err(|error| PersistenceError::Io(error.to_string()))?;
    file.sync_all_execution().map_err(map_execution_error)?;
    let identity = file.identity();
    drop(file);
    execution_move_verified_file_with_hook(&temporary, target, true, identity, before_parent_sync)?;
    parent.sync_all_execution().map_err(map_execution_error)
}
