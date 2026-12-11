//! Linux-specific no-follow filesystem adapter helpers over L1 `alfars_persistence::fs::unix`.

use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::os::fd::OwnedFd;
use std::path::{Component, Path, PathBuf};

use alfars_persistence::PersistenceError;
use alfars_persistence::fs::unix::{
    UnixOpenFlags, fstat_fd, fsync_fd, is_symlink_loop, open_dir_nofollow, openat_fd, renameat_fd,
    renameat_noreplace_fd, statat_nofollow_fd, unlinkat_fd,
};

use super::{PreparedObject, create_dirs, sha256_file, validate_prepared_object};
use crate::types::{fs_error, integrity};

pub(crate) fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> Result<(), PersistenceError> {
    let options = alfars_persistence::atomic::AtomicWriteOptions {
        create_parents: true,
        unix_mode: Some(0o600),
        sync_parent: true,
    };
    alfars_persistence::atomic::write_bytes_atomic(path, bytes, &options).map_err(|error| {
        match error {
            PersistenceError::Io(detail) | PersistenceError::WriteIndeterminate(detail) => {
                fs_error(io::Error::other(detail))
            }
            other => other,
        }
    })
}

#[cfg(target_os = "linux")]
pub(crate) fn reconcile_reserved_temp_at(
    heads_fd: &OwnedFd,
    name: &str,
) -> Result<(), PersistenceError> {
    use std::os::fd::AsFd;
    if !matches!(
        name,
        ".publication-generation.tmp" | ".namespace-head.tmp" | ".head.tmp"
    ) {
        return Err(integrity("unknown reserved head temp name"));
    }
    alfars_persistence::atomic::remove_stale_file_at_fd(heads_fd.as_fd(), name, true)
        .map(|_| ())
        .map_err(|error| match error {
            PersistenceError::Io(detail) => fs_error(io::Error::other(detail)),
            other => other,
        })
}

pub(crate) fn open_directory_nofollow(path: &Path) -> Result<OwnedFd, PersistenceError> {
    open_dir_nofollow(path).map_err(fs_error)
}

pub(crate) fn preflight_root_before_creation(root: &Path) -> Result<(), PersistenceError> {
    let mut cursor = PathBuf::from("/");
    let mut nearest_existing = cursor.clone();
    for component in root.components() {
        if component == Component::RootDir {
            continue;
        }
        cursor.push(component.as_os_str());
        match fs::symlink_metadata(&cursor) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return Err(PersistenceError::UnsupportedFilesystem(
                        "warehouse root must not traverse symbolic links".to_string(),
                    ));
                }
                if !metadata.is_dir() {
                    return Err(PersistenceError::UnsupportedFilesystem(
                        "warehouse root ancestor is not a directory".to_string(),
                    ));
                }
                nearest_existing = cursor.clone();
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => break,
            Err(error) => return Err(fs_error(error)),
        }
    }
    validate_local_filesystem(&nearest_existing)
}

pub(crate) fn validate_owned_directory(root: &Path, path: &Path) -> Result<(), PersistenceError> {
    super::validate_owned_path(root, path)?;
    let metadata = fs::symlink_metadata(path).map_err(fs_error)?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(PersistenceError::UnsupportedFilesystem(format!(
            "warehouse-owned directory is not a real directory: {}",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
pub(crate) fn validate_local_filesystem(root: &Path) -> Result<(), PersistenceError> {
    let dir_fd = open_dir_nofollow(root).map_err(|error| {
        if is_symlink_loop(&error) {
            PersistenceError::UnsupportedFilesystem(
                "warehouse root must not traverse symbolic links".to_string(),
            )
        } else {
            fs_error(error)
        }
    })?;
    alfars_persistence::fs::unix::validate_local_filesystem(&dir_fd)
}

#[cfg(target_os = "linux")]
pub(crate) fn open_lock_nofollow(
    parent_dir: &Path,
    name: &str,
    create: bool,
    writable: bool,
) -> Result<File, PersistenceError> {
    if name.is_empty() || name == "." || name == ".." || name.contains(['/', '\\', '\0']) {
        return Err(integrity("lock entry name must be a single path component"));
    }
    let dir_fd = open_directory_nofollow(parent_dir)?;
    let mut flags = UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC;
    if writable {
        flags |= UnixOpenFlags::RDWR;
        if create {
            flags |= UnixOpenFlags::CREATE;
        }
    } else {
        flags |= UnixOpenFlags::RDONLY;
    }
    let fd = openat_fd(&dir_fd, name, flags, 0o600).map_err(|error| {
        if is_symlink_loop(&error) {
            PersistenceError::UnsupportedFilesystem(format!(
                "warehouse lock {name} must not be a symbolic link"
            ))
        } else if error.kind() == io::ErrorKind::NotFound {
            PersistenceError::NotFound
        } else {
            fs_error(error)
        }
    })?;
    let stat = fstat_fd(&fd).map_err(fs_error)?;
    if !stat.is_file || stat.is_symlink || stat.nlink != 1 {
        return Err(integrity(format!(
            "warehouse lock {name} is not a unique regular file"
        )));
    }
    Ok(File::from(fd))
}

#[cfg(target_os = "linux")]
pub(crate) fn write_atomic_head_at_fd(
    dir_fd: &OwnedFd,
    temporary_name: &str,
    target_name: &str,
    bytes: &[u8],
) -> Result<(), PersistenceError> {
    if target_name.is_empty()
        || target_name == "."
        || target_name == ".."
        || target_name.contains(['/', '\\', '\0'])
    {
        return Err(integrity(
            "head target name must be a single path component",
        ));
    }
    reconcile_reserved_temp_at(dir_fd, temporary_name)?;
    let fd = openat_fd(
        dir_fd,
        temporary_name,
        UnixOpenFlags::WRONLY
            | UnixOpenFlags::CREATE
            | UnixOpenFlags::EXCL
            | UnixOpenFlags::NOFOLLOW
            | UnixOpenFlags::CLOEXEC,
        0o600,
    )
    .map_err(fs_error)?;
    let mut file = File::from(fd);
    file.write_all(bytes).map_err(fs_error)?;
    file.sync_all().map_err(fs_error)?;
    drop(file);
    renameat_fd(dir_fd, temporary_name, dir_fd, target_name).map_err(fs_error)?;
    fsync_fd(dir_fd).map_err(fs_error)
}

#[cfg(target_os = "linux")]
pub(crate) fn publish_noreplace_at_fd(
    dir_fd: &OwnedFd,
    temporary_name: &str,
    target_name: &str,
    bytes: &[u8],
) -> Result<bool, PersistenceError> {
    if temporary_name.is_empty()
        || temporary_name == "."
        || temporary_name == ".."
        || temporary_name.contains(['/', '\\', '\0'])
        || target_name.is_empty()
        || target_name == "."
        || target_name == ".."
        || target_name.contains(['/', '\\', '\0'])
    {
        return Err(integrity(
            "atomic publish names must be single path components",
        ));
    }
    let fd = openat_fd(
        dir_fd,
        temporary_name,
        UnixOpenFlags::WRONLY
            | UnixOpenFlags::CREATE
            | UnixOpenFlags::EXCL
            | UnixOpenFlags::NOFOLLOW
            | UnixOpenFlags::CLOEXEC,
        0o600,
    )
    .map_err(fs_error)?;
    let write_res = (|| {
        let mut file = File::from(fd);
        file.write_all(bytes).map_err(fs_error)?;
        file.sync_all().map_err(fs_error)
    })();
    if let Err(error) = write_res {
        let _ = unlinkat_fd(dir_fd, temporary_name, false);
        return Err(error);
    }
    match renameat_noreplace_fd(dir_fd, temporary_name, dir_fd, target_name) {
        Ok(()) => {
            fsync_fd(dir_fd).map_err(fs_error)?;
            Ok(true)
        }
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            let _ = unlinkat_fd(dir_fd, temporary_name, false);
            Ok(false)
        }
        Err(error) => {
            let _ = unlinkat_fd(dir_fd, temporary_name, false);
            Err(fs_error(error))
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn read_format_file_nofollow(root: &Path) -> Result<Option<String>, PersistenceError> {
    let root_fd = open_directory_nofollow(root)?;
    let fd = match openat_fd(
        &root_fd,
        "format",
        UnixOpenFlags::RDONLY | UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC,
        0,
    ) {
        Ok(fd) => fd,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) if is_symlink_loop(&error) => {
            return Err(PersistenceError::UnsupportedFilesystem(
                "warehouse format marker must not be a symbolic link".to_string(),
            ));
        }
        Err(error) => return Err(fs_error(error)),
    };
    let stat = fstat_fd(&fd).map_err(fs_error)?;
    if !stat.is_file || stat.is_symlink || stat.nlink != 1 {
        return Err(integrity("warehouse format marker has a foreign shape"));
    }
    if stat.size < 0 || stat.size > 128 {
        return Err(integrity("unknown local factor-warehouse format"));
    }
    let mut bytes = Vec::new();
    File::from(fd)
        .take(129)
        .read_to_end(&mut bytes)
        .map_err(fs_error)?;
    if bytes.len() > 128 {
        return Err(integrity("unknown local factor-warehouse format"));
    }
    let stored =
        String::from_utf8(bytes).map_err(|_| integrity("unknown local factor-warehouse format"))?;
    Ok(Some(stored))
}

#[cfg(target_os = "linux")]
pub(crate) fn ensure_format_file_atomic(
    root: &Path,
    expected: &str,
) -> Result<(), PersistenceError> {
    if let Some(stored) = read_format_file_nofollow(root)? {
        if stored != expected {
            return Err(integrity("unknown local factor-warehouse format"));
        }
        return Ok(());
    }
    let root_fd = open_directory_nofollow(root)?;
    let temp_name = format!(".format.{}.tmp", uuid::Uuid::new_v4());
    let published = publish_noreplace_at_fd(&root_fd, &temp_name, "format", expected.as_bytes())?;
    if !published {
        let stored = read_format_file_nofollow(root)?
            .ok_or_else(|| integrity("warehouse format marker disappeared"))?;
        if stored != expected {
            return Err(integrity("unknown local factor-warehouse format"));
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
pub(crate) fn cleanup_empty_staging_attempt(staged_path: &Path) {
    let Some(attempt_dir) = staged_path.parent() else {
        return;
    };
    let Some(staging_dir) = attempt_dir.parent() else {
        return;
    };
    if staging_dir.file_name() != Some(OsStr::new("staging")) {
        return;
    }
    let Some(attempt_name) = attempt_dir.file_name() else {
        return;
    };
    if let Ok(staging_fd) = open_dir_nofollow(staging_dir) {
        let _ = unlinkat_fd(&staging_fd, attempt_name, true);
    }
}

#[cfg(target_os = "linux")]
fn verify_final_immutable_at_fd(
    final_dir_fd: &OwnedFd,
    final_name: &OsStr,
    object: &PreparedObject,
    verify_full_sha256: bool,
    on_mismatch: impl FnOnce() -> PersistenceError,
) -> Result<(), PersistenceError> {
    let fd = openat_fd(
        final_dir_fd,
        final_name,
        UnixOpenFlags::RDONLY | UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC,
        0,
    )
    .map_err(fs_error)?;
    let stat = fstat_fd(&fd).map_err(fs_error)?;
    if !stat.is_file
        || stat.is_symlink
        || stat.nlink != 1
        || u64::try_from(stat.size).ok() != Some(object.byte_len)
    {
        return Err(on_mismatch());
    }
    drop(fd);
    if verify_full_sha256 && sha256_file(&object.final_path)? != object.file_sha256 {
        return Err(on_mismatch());
    }
    Ok(())
}

#[cfg(target_os = "linux")]
pub(crate) fn promote_immutable_noreplace(
    object: &PreparedObject,
    verify_full_sha256: bool,
) -> Result<(), PersistenceError> {
    let final_parent = object
        .final_path
        .parent()
        .ok_or_else(|| integrity("final object has no parent"))?;
    let final_name = object
        .final_path
        .file_name()
        .ok_or_else(|| integrity("final object has no name"))?;
    create_dirs(final_parent).map_err(fs_error)?;
    let final_dir_fd = open_directory_nofollow(final_parent)?;

    let collision_error = || {
        PersistenceError::Collision(if verify_full_sha256 {
            "content-addressed path contains different bytes".to_string()
        } else {
            "content-addressed path changed after prevalidation".to_string()
        })
    };
    let fingerprint_error = || PersistenceError::FingerprintMismatch;

    // Fast path: destination already exists (e.g. deduplicated put or idempotent retry).
    match statat_nofollow_fd(&final_dir_fd, final_name) {
        Ok(_) => {
            verify_final_immutable_at_fd(
                &final_dir_fd,
                final_name,
                object,
                verify_full_sha256,
                collision_error,
            )?;
            if object.staged_path != object.final_path {
                if let (Some(staged_parent), Some(staged_name)) =
                    (object.staged_path.parent(), object.staged_path.file_name())
                    && let Ok(staged_dir_fd) = open_dir_nofollow(staged_parent)
                {
                    let _ = unlinkat_fd(&staged_dir_fd, staged_name, false);
                }
                cleanup_empty_staging_attempt(&object.staged_path);
            }
            return Ok(());
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(fs_error(error)),
    }

    if verify_full_sha256 {
        validate_prepared_object(object)?;
    }
    let staged_parent = object
        .staged_path
        .parent()
        .ok_or_else(|| integrity("staged object has no parent"))?;
    let staged_name = object
        .staged_path
        .file_name()
        .ok_or_else(|| integrity("staged object has no name"))?;
    let staged_dir_fd = open_directory_nofollow(staged_parent)?;
    if !verify_full_sha256 {
        let staged_stat = statat_nofollow_fd(&staged_dir_fd, staged_name).map_err(fs_error)?;
        if !staged_stat.is_file
            || staged_stat.is_symlink
            || staged_stat.nlink != 1
            || u64::try_from(staged_stat.size).ok() != Some(object.byte_len)
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
    }

    match renameat_noreplace_fd(&staged_dir_fd, staged_name, &final_dir_fd, final_name) {
        Ok(()) => {
            verify_final_immutable_at_fd(
                &final_dir_fd,
                final_name,
                object,
                verify_full_sha256,
                fingerprint_error,
            )?;
            cleanup_empty_staging_attempt(&object.staged_path);
            Ok(())
        }
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            verify_final_immutable_at_fd(
                &final_dir_fd,
                final_name,
                object,
                verify_full_sha256,
                collision_error,
            )?;
            let _ = unlinkat_fd(&staged_dir_fd, staged_name, false);
            cleanup_empty_staging_attempt(&object.staged_path);
            Ok(())
        }
        Err(error) => Err(fs_error(error)),
    }
}

pub(crate) fn checkpoint_child(
    parent: &OwnedFd,
    name: &OsStr,
) -> Result<Option<OwnedFd>, PersistenceError> {
    match openat_fd(parent, name, UnixOpenFlags::DIR_NOFOLLOW, 0) {
        Ok(fd) => Ok(Some(fd)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(fs_error(e)),
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn checkpoint_ancestry(
    root: &Path,
    path: &Path,
) -> Result<Vec<OwnedFd>, PersistenceError> {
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
pub(crate) fn checkpoint_regular_file(
    parent: &OwnedFd,
    name: &OsStr,
) -> Result<Option<File>, PersistenceError> {
    let fd = match openat_fd(
        parent,
        name,
        UnixOpenFlags::RDONLY | UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC,
        0,
    ) {
        Ok(fd) => fd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(fs_error(e)),
    };
    let stat = fstat_fd(&fd).map_err(fs_error)?;
    if stat.nlink != 1 || !stat.is_file {
        return Err(integrity("checkpoint object is not a unique regular file"));
    }
    Ok(Some(File::from(fd)))
}
