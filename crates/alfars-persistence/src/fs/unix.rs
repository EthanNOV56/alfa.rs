//! Unix descriptor-anchored secure filesystem primitives (ADR-009 Domain 1).
//!
//! Encapsulates `rustix` exclusively for control-plane directory anchoring,
//! local filesystem admission, no-follow regular-file reads, exclusive temp
//! creation, atomic descriptor-relative renames, unlink, directory enumeration,
//! free-space queries, and `flock` locking.

use std::fs::File;
use std::io::Read;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf};

use rustix::fs::{AtFlags, FileType, FlockOperation, Mode, OFlags, RenameFlags};

use crate::error::PersistenceError;

/// Metadata snapshot obtained via `statat(..., AT_SYMLINK_NOFOLLOW)` or `fstat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnixEntryMetadata {
    pub dev: u64,
    pub ino: u64,
    pub mode: u32,
    pub nlink: u64,
    pub size: u64,
    pub mtime_secs: i64,
    pub is_file: bool,
    pub is_dir: bool,
    pub is_symlink: bool,
}

fn stat_to_u64<T: TryInto<u64>>(value: T) -> u64 {
    value.try_into().unwrap_or(0)
}

fn stat_to_u32<T: TryInto<u32>>(value: T) -> u32 {
    value.try_into().unwrap_or(0)
}

fn stat_to_i64<T: TryInto<i64>>(value: T) -> i64 {
    value.try_into().unwrap_or(0)
}

impl UnixEntryMetadata {
    fn from_stat(stat: &rustix::fs::Stat) -> Self {
        let kind = FileType::from_raw_mode(stat.st_mode);
        Self {
            dev: stat_to_u64(stat.st_dev),
            ino: stat_to_u64(stat.st_ino),
            mode: stat_to_u32(stat.st_mode) & 0o777,
            nlink: stat_to_u64(stat.st_nlink),
            size: stat_to_u64(stat.st_size),
            mtime_secs: stat_to_i64(stat.st_mtime),
            is_file: kind == FileType::RegularFile,
            is_dir: kind == FileType::Directory,
            is_symlink: kind == FileType::Symlink,
        }
    }
}

/// Validates that `name` is a single literal UTF-8 path component (no slashes,
/// NUL bytes, empty string, `.`, or `..`).
pub fn validate_single_component(name: &str) -> Result<(), PersistenceError> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return Err(PersistenceError::InvalidConfig(format!(
            "path entry name {name:?} must be a single literal component"
        )));
    }
    Ok(())
}

fn dir_open_flags() -> OFlags {
    OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC
}

fn mode_from_bits(bits: u32) -> Mode {
    Mode::from_bits_truncate(bits as rustix::fs::RawMode)
}

/// Verifies that `fd` resides on a local durable filesystem (rejecting remote,
/// userspace, overlay, and kernel pseudo filesystems on Linux) and that
/// `fsync(fd)` succeeds.
pub fn validate_local_filesystem<Fd: AsFd>(fd: Fd) -> Result<(), PersistenceError> {
    #[cfg(target_os = "linux")]
    {
        let stats = rustix::fs::fstatfs(&fd).map_err(|error| {
            PersistenceError::UnsupportedFilesystem(format!("fstatfs failed: {error}"))
        })?;
        let kind = stats.f_type as i64 as u64;
        // Linux magic constants for remote, userspace, overlay, and virtual/pseudo filesystems.
        const NFS_SUPER_MAGIC: u64 = 0x0000_6969;
        const SMB_SUPER_MAGIC: u64 = 0x0000_517b;
        const CIFS_SUPER_MAGIC: u64 = 0xff53_4d42;
        const FUSE_SUPER_MAGIC: u64 = 0x6573_5546;
        const OVERLAYFS_SUPER_MAGIC: u64 = 0x794c_7630;
        const PROC_SUPER_MAGIC: u64 = 0x0000_9fa0;
        const SYSFS_MAGIC: u64 = 0x6265_6572;
        const DEVPTS_SUPER_MAGIC: u64 = 0x0000_1cd1;
        const SECURITYFS_MAGIC: u64 = 0x7363_6673;
        const DEBUGFS_MAGIC: u64 = 0x6462_6720;
        const CGROUP_SUPER_MAGIC: u64 = 0x0027_e0eb;
        const CGROUP2_SUPER_MAGIC: u64 = 0x6367_7270;

        if matches!(
            kind,
            NFS_SUPER_MAGIC
                | SMB_SUPER_MAGIC
                | CIFS_SUPER_MAGIC
                | FUSE_SUPER_MAGIC
                | OVERLAYFS_SUPER_MAGIC
                | PROC_SUPER_MAGIC
                | SYSFS_MAGIC
                | DEVPTS_SUPER_MAGIC
                | SECURITYFS_MAGIC
                | DEBUGFS_MAGIC
                | CGROUP_SUPER_MAGIC
                | CGROUP2_SUPER_MAGIC
        ) {
            return Err(PersistenceError::UnsupportedFilesystem(format!(
                "filesystem magic 0x{kind:x} is not an admitted local durable filesystem"
            )));
        }
    }
    rustix::fs::fsync(&fd).map_err(|error| {
        PersistenceError::UnsupportedFilesystem(format!("directory fsync probe failed: {error}"))
    })?;
    Ok(())
}

/// Validates that `path` is an absolute, lexically normalized Unix path.
fn validate_normalized_absolute_path(path: &Path) -> Result<(), PersistenceError> {
    let raw = path.as_os_str().as_bytes();
    if raw.is_empty() || raw[0] != b'/' || raw.contains(&0) {
        return Err(PersistenceError::InvalidConfig(
            "directory path must be an absolute non-empty path without NUL bytes".into(),
        ));
    }
    if raw.len() > 1 && raw.ends_with(b"/") {
        return Err(PersistenceError::InvalidConfig(
            "directory path must not contain a trailing slash".into(),
        ));
    }
    if raw.windows(2).any(|pair| pair == b"//") {
        return Err(PersistenceError::InvalidConfig(
            "directory path must not contain duplicate slashes".into(),
        ));
    }
    for component in path.components() {
        match component {
            Component::RootDir | Component::Normal(_) => {}
            _ => {
                return Err(PersistenceError::InvalidConfig(
                    "directory path must be lexically normalized (no '.' or '..')".into(),
                ));
            }
        }
    }
    Ok(())
}

/// Descriptor-anchored Unix directory handle immune to post-open ancestor
/// rename or symlink substitution.
pub struct UnixStableDirectory {
    path: PathBuf,
    fd: OwnedFd,
    dev: u64,
    ino: u64,
}

impl UnixStableDirectory {
    /// Opens an absolute, lexically normalized directory by anchoring at `/`
    /// and descending each component with `openat(O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`.
    ///
    /// Rejects symlinks on any ancestor or leaf, non-directories, and remote/virtual
    /// filesystems via `fstatfs` + `fsync` probe.
    pub fn open(path: &Path) -> Result<Self, PersistenceError> {
        validate_normalized_absolute_path(path)?;
        let flags = dir_open_flags();
        let mut current = rustix::fs::openat(rustix::fs::CWD, "/", flags, Mode::empty())
            .map_err(|error| PersistenceError::Io(format!("open '/' anchor failed: {error}")))?;
        for component in path.components() {
            match component {
                Component::RootDir => {}
                Component::Normal(name) => {
                    current = rustix::fs::openat(&current, name, flags, Mode::empty()).map_err(
                        |error| {
                            if error == rustix::io::Errno::LOOP
                                || error == rustix::io::Errno::NOTDIR
                            {
                                PersistenceError::Integrity(format!(
                                    "directory traversal rejected symlink or non-directory at {:?}: {error}",
                                    name
                                ))
                            } else if error == rustix::io::Errno::NOENT {
                                PersistenceError::NotFound
                            } else {
                                PersistenceError::Io(format!(
                                    "open directory component {:?} failed: {error}",
                                    name
                                ))
                            }
                        },
                    )?;
                }
                _ => {
                    return Err(PersistenceError::InvalidConfig(
                        "directory path is not lexically normalized".into(),
                    ));
                }
            }
        }
        let stat = rustix::fs::fstat(&current)
            .map_err(|error| PersistenceError::Io(format!("directory fstat failed: {error}")))?;
        if FileType::from_raw_mode(stat.st_mode) != FileType::Directory {
            return Err(PersistenceError::Integrity(
                "anchored descriptor is not a directory".into(),
            ));
        }
        validate_local_filesystem(&current)?;
        Ok(Self {
            path: path.to_path_buf(),
            fd: current,
            dev: stat_to_u64(stat.st_dev),
            ino: stat_to_u64(stat.st_ino),
        })
    }

    /// Returns the anchored lexical path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the device identifier (`st_dev`) of this directory.
    pub fn dev(&self) -> u64 {
        self.dev
    }

    /// Returns the inode identifier (`st_ino`) of this directory.
    pub fn ino(&self) -> u64 {
        self.ino
    }

    /// Borrows the underlying directory file descriptor.
    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    /// Opens an existing single-component child directory with `O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC`,
    /// enforcing same-device (`st_dev`) continuity.
    pub fn open_child_dir(&self, name: &str) -> Result<Self, PersistenceError> {
        validate_single_component(name)?;
        let child_fd = rustix::fs::openat(&self.fd, name, dir_open_flags(), Mode::empty())
            .map_err(|error| {
                if error == rustix::io::Errno::LOOP || error == rustix::io::Errno::NOTDIR {
                    PersistenceError::Integrity(format!(
                        "child directory {name:?} is a symlink or non-directory: {error}"
                    ))
                } else if error == rustix::io::Errno::NOENT {
                    PersistenceError::NotFound
                } else {
                    PersistenceError::Io(format!("open child directory {name:?} failed: {error}"))
                }
            })?;
        let stat = rustix::fs::fstat(&child_fd).map_err(|error| {
            PersistenceError::Io(format!("child directory fstat failed: {error}"))
        })?;
        if FileType::from_raw_mode(stat.st_mode) != FileType::Directory {
            return Err(PersistenceError::Integrity(format!(
                "child {name:?} is not a directory"
            )));
        }
        if stat_to_u64(stat.st_dev) != self.dev {
            return Err(PersistenceError::Integrity(format!(
                "child directory {name:?} crossed filesystem device boundary"
            )));
        }
        Ok(Self {
            path: self.path.join(name),
            fd: child_fd,
            dev: stat_to_u64(stat.st_dev),
            ino: stat_to_u64(stat.st_ino),
        })
    }

    /// Creates a single-component child directory via `mkdirat`, fsyncs this
    /// parent directory, opens the child with `O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC`,
    /// and verifies same-device continuity.
    pub fn mkdirat(&self, name: &str, mode: u32) -> Result<Self, PersistenceError> {
        validate_single_component(name)?;
        rustix::fs::mkdirat(&self.fd, name, mode_from_bits(mode)).map_err(|error| {
            if error == rustix::io::Errno::EXIST {
                PersistenceError::AlreadyExists(format!("directory {name:?} already exists"))
            } else {
                PersistenceError::Io(format!("mkdirat {name:?} failed: {error}"))
            }
        })?;
        self.sync_all()?;
        self.open_child_dir(name)
    }

    /// Creates a private (`0o700`) child directory and validates exact mode and owner.
    pub fn create_dir_private(&self, name: &str) -> Result<Self, PersistenceError> {
        let child = self.mkdirat(name, 0o700)?;
        let stat = rustix::fs::fstat(&child.fd).map_err(|error| {
            PersistenceError::Io(format!("private directory fstat failed: {error}"))
        })?;
        let euid = rustix::process::geteuid().as_raw();
        if (stat_to_u32(stat.st_mode) & 0o777) != 0o700 || stat.st_uid != euid {
            return Err(PersistenceError::Integrity(format!(
                "private directory {name:?} has unexpected mode or owner"
            )));
        }
        Ok(child)
    }

    /// Stats a single-component child without following symlinks (`AT_SYMLINK_NOFOLLOW`).
    pub fn stat_nofollow(&self, name: &str) -> Result<UnixEntryMetadata, PersistenceError> {
        validate_single_component(name)?;
        let stat =
            rustix::fs::statat(&self.fd, name, AtFlags::SYMLINK_NOFOLLOW).map_err(|error| {
                if error == rustix::io::Errno::NOENT {
                    PersistenceError::NotFound
                } else {
                    PersistenceError::Io(format!("statat {name:?} failed: {error}"))
                }
            })?;
        Ok(UnixEntryMetadata::from_stat(&stat))
    }

    /// Opens an existing single-component regular file without following symlinks,
    /// asserting `RegularFile`, `nlink == 1`, and optional `st_size <= max_bytes`.
    pub fn open_regular_nofollow(
        &self,
        name: &str,
        max_bytes: Option<u64>,
    ) -> Result<File, PersistenceError> {
        validate_single_component(name)?;
        let fd = rustix::fs::openat(
            &self.fd,
            name,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|error| {
            if error == rustix::io::Errno::NOENT {
                PersistenceError::NotFound
            } else if error == rustix::io::Errno::LOOP {
                PersistenceError::Integrity(format!("regular file {name:?} is a symlink"))
            } else {
                PersistenceError::Io(format!("open_regular_nofollow {name:?} failed: {error}"))
            }
        })?;
        let stat = rustix::fs::fstat(&fd)
            .map_err(|error| PersistenceError::Io(format!("fstat {name:?} failed: {error}")))?;
        if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
            return Err(PersistenceError::Integrity(format!(
                "entry {name:?} is not a regular file"
            )));
        }
        if stat.st_nlink != 1 {
            return Err(PersistenceError::Integrity(format!(
                "regular file {name:?} must have link count 1 (observed {})",
                stat.st_nlink
            )));
        }
        let size = u64::try_from(stat.st_size).map_err(|_| {
            PersistenceError::Integrity(format!("regular file {name:?} has negative size"))
        })?;
        if let Some(limit) = max_bytes
            && size > limit
        {
            return Err(PersistenceError::LimitExceeded(format!(
                "regular file {name:?} size {size} exceeds limit {limit}"
            )));
        }
        Ok(File::from(fd))
    }

    /// Reads an existing single-component regular file without following symlinks,
    /// enforcing `nlink == 1`, `size <= max_bytes`, fallible `try_reserve_exact`,
    /// exact byte count read, and a trailing 1-byte probe to detect concurrent growth.
    pub fn read_regular_nofollow(
        &self,
        name: &str,
        max_bytes: usize,
    ) -> Result<Vec<u8>, PersistenceError> {
        let mut file =
            self.open_regular_nofollow(name, Some(u64::try_from(max_bytes).unwrap_or(u64::MAX)))?;
        let stat = rustix::fs::fstat(&file)
            .map_err(|error| PersistenceError::Io(format!("fstat {name:?} failed: {error}")))?;
        let len = usize::try_from(stat.st_size).map_err(|_| {
            PersistenceError::LimitExceeded(format!("file {name:?} size exceeds usize"))
        })?;
        if len > max_bytes {
            return Err(PersistenceError::LimitExceeded(format!(
                "file {name:?} size {len} exceeds limit {max_bytes}"
            )));
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len).map_err(|_| {
            PersistenceError::LimitExceeded(format!(
                "failed to allocate {len} bytes for reading {name:?}"
            ))
        })?;
        bytes.resize(len, 0);
        file.read_exact(&mut bytes)
            .map_err(|error| PersistenceError::Io(format!("read {name:?} failed: {error}")))?;
        let mut extra = [0u8; 1];
        if file.read(&mut extra).map_err(|error| {
            PersistenceError::Io(format!("trailing probe {name:?} failed: {error}"))
        })? != 0
        {
            return Err(PersistenceError::Integrity(format!(
                "file {name:?} grew during bounded no-follow read"
            )));
        }
        Ok(bytes)
    }

    /// Exclusively creates a new regular file (`O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC`)
    /// relative to this anchored directory.
    pub fn create_exclusive_temp(&self, name: &str, mode: u32) -> Result<File, PersistenceError> {
        validate_single_component(name)?;
        let fd = rustix::fs::openat(
            &self.fd,
            name,
            OFlags::RDWR | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            mode_from_bits(mode),
        )
        .map_err(|error| {
            if error == rustix::io::Errno::EXIST {
                PersistenceError::AlreadyExists(format!("temp entry {name:?} already exists"))
            } else {
                PersistenceError::Io(format!("create_exclusive_temp {name:?} failed: {error}"))
            }
        })?;
        Ok(File::from(fd))
    }

    /// Atomically moves `src` from this directory to `dst` in `dst_dir` without
    /// replacing an existing destination (`RENAME_NOREPLACE`).
    pub fn rename_no_replace_at(
        &self,
        src: &str,
        dst_dir: &Self,
        dst: &str,
    ) -> Result<(), PersistenceError> {
        validate_single_component(src)?;
        validate_single_component(dst)?;
        rustix::fs::renameat_with(&self.fd, src, &dst_dir.fd, dst, RenameFlags::NOREPLACE).map_err(
            |error| {
                if error == rustix::io::Errno::EXIST {
                    PersistenceError::AlreadyExists(format!("destination {dst:?} already exists"))
                } else {
                    PersistenceError::Io(format!(
                        "rename_no_replace_at {src:?} -> {dst:?} failed: {error}"
                    ))
                }
            },
        )
    }

    /// Atomically moves `src` from this directory to `dst` in `dst_dir`,
    /// replacing any existing destination entry.
    pub fn rename_replace_at(
        &self,
        src: &str,
        dst_dir: &Self,
        dst: &str,
    ) -> Result<(), PersistenceError> {
        validate_single_component(src)?;
        validate_single_component(dst)?;
        rustix::fs::renameat(&self.fd, src, &dst_dir.fd, dst).map_err(|error| {
            PersistenceError::Io(format!(
                "rename_replace_at {src:?} -> {dst:?} failed: {error}"
            ))
        })
    }

    /// Unlinks a single-component child file or empty directory without following symlinks.
    pub fn unlink_at(&self, name: &str, remove_dir: bool) -> Result<(), PersistenceError> {
        validate_single_component(name)?;
        let flags = if remove_dir {
            AtFlags::REMOVEDIR
        } else {
            AtFlags::empty()
        };
        rustix::fs::unlinkat(&self.fd, name, flags).map_err(|error| {
            if error == rustix::io::Errno::NOENT {
                PersistenceError::NotFound
            } else {
                PersistenceError::Io(format!("unlink_at {name:?} failed: {error}"))
            }
        })
    }

    /// Enumerates all UTF-8 child entry names (excluding `.` and `..`) in
    /// deterministic sorted order using a fresh cursor descriptor anchored to this directory.
    pub fn read_dir_entries(&self) -> Result<Vec<String>, PersistenceError> {
        let cursor_fd = rustix::fs::openat(&self.fd, ".", dir_open_flags(), Mode::empty())
            .map_err(|error| {
                PersistenceError::Io(format!(
                    "reopen anchored directory for scan failed: {error}"
                ))
            })?;
        let mut dir = rustix::fs::Dir::new(cursor_fd).map_err(|error| {
            PersistenceError::Io(format!("directory stream initialization failed: {error}"))
        })?;
        let mut entries = Vec::new();
        for item in &mut dir {
            let entry = item.map_err(|error| {
                PersistenceError::Io(format!("directory entry read failed: {error}"))
            })?;
            let name = entry.file_name().to_str().map_err(|_| {
                PersistenceError::Integrity("directory contains non-UTF-8 entry name".into())
            })?;
            if name == "." || name == ".." {
                continue;
            }
            entries.push(name.to_owned());
        }
        entries.sort_unstable();
        Ok(entries)
    }

    /// Flushes directory metadata to durable storage (`fsync`).
    pub fn sync_all(&self) -> Result<(), PersistenceError> {
        rustix::fs::fsync(&self.fd)
            .map_err(|error| PersistenceError::Io(format!("directory fsync failed: {error}")))
    }

    /// Queries available bytes for the calling user via `fstatvfs` with overflow protection.
    pub fn free_bytes(&self) -> Result<u64, PersistenceError> {
        let stats = rustix::fs::fstatvfs(&self.fd)
            .map_err(|error| PersistenceError::Io(format!("fstatvfs failed: {error}")))?;
        let avail = stats.f_bavail;
        let frsize = if stats.f_frsize > 0 {
            stats.f_frsize
        } else {
            stats.f_bsize
        };
        avail
            .checked_mul(frsize)
            .ok_or_else(|| PersistenceError::Io("fstatvfs available byte count overflow".into()))
    }
}

/// Acquires an exclusive non-blocking `flock` on `file`.
pub fn flock_exclusive_nonblocking(file: &File) -> Result<(), PersistenceError> {
    rustix::fs::flock(file, FlockOperation::NonBlockingLockExclusive).map_err(map_flock_error)
}

/// Acquires an exclusive blocking `flock` on `file`.
pub fn flock_exclusive_blocking(file: &File) -> Result<(), PersistenceError> {
    rustix::fs::flock(file, FlockOperation::LockExclusive).map_err(map_flock_error)
}

/// Acquires a shared non-blocking `flock` on `file`.
pub fn flock_shared_nonblocking(file: &File) -> Result<(), PersistenceError> {
    rustix::fs::flock(file, FlockOperation::NonBlockingLockShared).map_err(map_flock_error)
}

/// Acquires a shared blocking `flock` on `file`.
pub fn flock_shared_blocking(file: &File) -> Result<(), PersistenceError> {
    rustix::fs::flock(file, FlockOperation::LockShared).map_err(map_flock_error)
}

/// Releases an active `flock` on `file`.
pub fn flock_unlock(file: &File) -> Result<(), PersistenceError> {
    rustix::fs::flock(file, FlockOperation::Unlock)
        .map_err(|error| PersistenceError::Io(format!("flock unlock failed: {error}")))
}

fn map_flock_error(error: rustix::io::Errno) -> PersistenceError {
    if error == rustix::io::Errno::WOULDBLOCK || error == rustix::io::Errno::AGAIN {
        PersistenceError::Busy("file lock is already held by another owner".into())
    } else {
        PersistenceError::Io(format!("flock acquisition failed: {error}"))
    }
}

/// Opens (or creates) a single-component regular file for read/write without
/// following symlinks, verifying `RegularFile` and `nlink == 1`.
pub fn open_or_create_regular_nofollow(
    dir: &UnixStableDirectory,
    name: &str,
    mode: u32,
) -> Result<File, PersistenceError> {
    validate_single_component(name)?;
    let fd = rustix::fs::openat(
        dir.as_fd(),
        name,
        OFlags::RDWR | OFlags::CREATE | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        mode_from_bits(mode),
    )
    .map_err(|error| {
        if error == rustix::io::Errno::LOOP {
            PersistenceError::Integrity(format!("target {name:?} is a symlink"))
        } else {
            PersistenceError::Io(format!(
                "open_or_create_regular_nofollow {name:?} failed: {error}"
            ))
        }
    })?;
    let stat = rustix::fs::fstat(&fd)
        .map_err(|error| PersistenceError::Io(format!("fstat {name:?} failed: {error}")))?;
    if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile || stat.st_nlink != 1 {
        return Err(PersistenceError::Integrity(format!(
            "target {name:?} must be a single-link regular file"
        )));
    }
    Ok(File::from(fd))
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::os::unix::fs::{PermissionsExt, symlink};

    use super::*;

    #[test]
    fn unix_stable_directory_lifecycle_and_nofollow_guards() {
        let tmp = tempfile::tempdir().unwrap();
        let root = UnixStableDirectory::open(tmp.path()).unwrap();
        assert!(root.free_bytes().unwrap() > 0);

        let sub = root.create_dir_private("private_sub").unwrap();
        let sub_meta = root.stat_nofollow("private_sub").unwrap();
        assert!(sub_meta.is_dir);
        assert_eq!(sub_meta.mode, 0o700);

        let mut f = sub.create_exclusive_temp("a.tmp", 0o600).unwrap();
        f.write_all(b"hello unix stable dir").unwrap();
        f.sync_all().unwrap();
        drop(f);

        // Duplicate create fails closed.
        assert!(matches!(
            sub.create_exclusive_temp("a.tmp", 0o600),
            Err(PersistenceError::AlreadyExists(_))
        ));

        sub.rename_no_replace_at("a.tmp", &sub, "final.bin")
            .unwrap();
        sub.sync_all().unwrap();
        assert_eq!(
            sub.read_regular_nofollow("final.bin", 64).unwrap(),
            b"hello unix stable dir"
        );
        assert!(matches!(
            sub.read_regular_nofollow("final.bin", 5),
            Err(PersistenceError::LimitExceeded(_))
        ));

        // NOREPLACE refuses overwrite.
        let mut f2 = sub.create_exclusive_temp("b.tmp", 0o600).unwrap();
        f2.write_all(b"other").unwrap();
        drop(f2);
        assert!(matches!(
            sub.rename_no_replace_at("b.tmp", &sub, "final.bin"),
            Err(PersistenceError::AlreadyExists(_))
        ));

        // Replace succeeds.
        sub.rename_replace_at("b.tmp", &sub, "final.bin").unwrap();
        assert_eq!(
            sub.read_regular_nofollow("final.bin", 64).unwrap(),
            b"other"
        );

        // Hard link rejected by nlink == 1 check.
        std::fs::hard_link(sub.path().join("final.bin"), sub.path().join("alias.bin")).unwrap();
        assert!(matches!(
            sub.read_regular_nofollow("final.bin", 64),
            Err(PersistenceError::Integrity(_))
        ));
        sub.unlink_at("alias.bin", false).unwrap();

        // Symlink rejected by open_regular_nofollow and open_child_dir.
        symlink(sub.path().join("final.bin"), sub.path().join("sym.bin")).unwrap();
        assert!(matches!(
            sub.read_regular_nofollow("sym.bin", 64),
            Err(PersistenceError::Integrity(_))
        ));
        symlink(sub.path(), root.path().join("sym_dir")).unwrap();
        assert!(matches!(
            root.open_child_dir("sym_dir"),
            Err(PersistenceError::Integrity(_))
        ));
        assert!(matches!(
            UnixStableDirectory::open(&root.path().join("sym_dir")),
            Err(PersistenceError::Integrity(_))
        ));

        // read_dir_entries is idempotent and sorted.
        let entries1 = sub.read_dir_entries().unwrap();
        let entries2 = sub.read_dir_entries().unwrap();
        assert_eq!(
            entries1,
            vec!["final.bin".to_string(), "sym.bin".to_string()]
        );
        assert_eq!(entries1, entries2);

        sub.unlink_at("sym.bin", false).unwrap();
        sub.unlink_at("final.bin", false).unwrap();
        root.unlink_at("sym_dir", false).unwrap();
        root.unlink_at("private_sub", true).unwrap();
    }

    #[test]
    fn unix_stable_directory_rejects_unnormalized_and_virtual_paths() {
        assert!(matches!(
            UnixStableDirectory::open(Path::new("relative/path")),
            Err(PersistenceError::InvalidConfig(_))
        ));
        assert!(matches!(
            UnixStableDirectory::open(Path::new("/tmp/a/../b")),
            Err(PersistenceError::InvalidConfig(_))
        ));
        assert!(matches!(
            UnixStableDirectory::open(Path::new("/tmp//double")),
            Err(PersistenceError::InvalidConfig(_))
        ));
        #[cfg(target_os = "linux")]
        {
            if Path::new("/proc").exists() {
                assert!(matches!(
                    UnixStableDirectory::open(Path::new("/proc")),
                    Err(PersistenceError::UnsupportedFilesystem(_))
                ));
            }
        }
        // Check mode helper sanity.
        let tmp = tempfile::tempdir().unwrap();
        std::fs::set_permissions(tmp.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let dir = UnixStableDirectory::open(tmp.path()).unwrap();
        assert!(dir.read_dir_entries().unwrap().is_empty());
    }
}
