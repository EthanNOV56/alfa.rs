//! Linux-specific no-follow filesystem adapter helpers over L1 `alfars_persistence::fs::unix`.

use std::ffi::OsStr;
use std::fs::{self, File};
use std::io;
use std::os::fd::OwnedFd;
use std::path::{Component, Path, PathBuf};

use alfars_persistence::PersistenceError;
use alfars_persistence::fs::unix::{UnixOpenFlags, fstat_fd, open_dir_nofollow, openat_fd};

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
    let output = std::process::Command::new("stat")
        .args(["-f", "-c", "%T"])
        .arg(root)
        .output()
        .map_err(fs_error)?;
    if !output.status.success() {
        return Err(PersistenceError::UnsupportedFilesystem(
            "filesystem type preflight failed".to_string(),
        ));
    }
    let filesystem = std::str::from_utf8(&output.stdout)
        .map_err(|_| integrity("filesystem type is not UTF-8"))?
        .trim()
        .to_ascii_lowercase();
    if filesystem.is_empty()
        || [
            "nfs", "cifs", "smb", "sshfs", "ceph", "lustre", "gpfs", "gluster",
        ]
        .iter()
        .any(|network| filesystem.contains(network))
    {
        return Err(PersistenceError::UnsupportedFilesystem(format!(
            "{filesystem} is outside the one-host local-filesystem contract"
        )));
    }
    Ok(())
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
