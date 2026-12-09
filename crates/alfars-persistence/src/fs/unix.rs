//! Unix descriptor-anchored secure filesystem primitives (ADR-009 Domain 1).
//!
//! Encapsulates `rustix` exclusively for control-plane directory anchoring,
//! local filesystem admission, no-follow regular-file reads, exclusive temp
//! creation, atomic descriptor-relative renames, unlink, directory enumeration,
//! free-space queries, and `flock` locking.

use std::ffi::{CStr, OsStr, OsString};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::{BitOr, BitOrAssign};
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};

use rustix::fs::{AtFlags, FileType, FlockOperation, Mode, OFlags, RenameFlags};
use rustix::io::FdFlags;

use crate::error::PersistenceError;

/// Full Unix metadata snapshot obtained via `fstat` or `statat(..., AT_SYMLINK_NOFOLLOW)`,
/// exposing zero `rustix` types across the L1 boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnixStat {
    pub dev: u64,
    pub ino: u64,
    pub uid: u32,
    pub mode: u32,
    pub nlink: u64,
    pub size: i64,
    pub mtime_secs: i64,
    pub mtime_nsec: i64,
    pub ctime_secs: i64,
    pub ctime_nsec: i64,
    pub is_file: bool,
    pub is_dir: bool,
    pub is_symlink: bool,
}

impl UnixStat {
    fn from_stat(stat: &rustix::fs::Stat) -> Self {
        let kind = FileType::from_raw_mode(stat.st_mode);
        Self {
            dev: stat_to_u64(stat.st_dev),
            ino: stat_to_u64(stat.st_ino),
            uid: stat_to_u32(stat.st_uid),
            mode: stat_to_u32(stat.st_mode),
            nlink: stat_to_u64(stat.st_nlink),
            size: stat_to_i64(stat.st_size),
            mtime_secs: stat_to_i64(stat.st_mtime),
            mtime_nsec: stat_to_i64(stat.st_mtime_nsec),
            ctime_secs: stat_to_i64(stat.st_ctime),
            ctime_nsec: stat_to_i64(stat.st_ctime_nsec),
            is_file: kind == FileType::RegularFile,
            is_dir: kind == FileType::Directory,
            is_symlink: kind == FileType::Symlink,
        }
    }

    /// Returns the lower 9 permission bits (`mode & 0o777`).
    #[inline]
    pub const fn perm_bits(&self) -> u32 {
        self.mode & 0o777
    }

    /// Returns the `(dev, ino)` inode identity pair.
    #[inline]
    pub const fn identity(&self) -> (u64, u64) {
        (self.dev, self.ino)
    }

    /// Returns the full anti-TOCTOU bound identity tuple
    /// `(dev, ino, size, mtime_secs, mtime_nsec, ctime_secs, ctime_nsec)`.
    #[inline]
    pub const fn bound_identity(&self) -> (u64, u64, i64, i64, i64, i64, i64) {
        (
            self.dev,
            self.ino,
            self.size,
            self.mtime_secs,
            self.mtime_nsec,
            self.ctime_secs,
            self.ctime_nsec,
        )
    }
}

/// Filesystem statistics snapshot obtained via `fstatfs`, exposing zero `rustix` types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnixFsStat {
    /// Platform filesystem magic (`f_type`, normalized to `u64`).
    pub fs_type: u64,
}

/// Portable bitset of Unix `openat` flags exposing zero `rustix` types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UnixOpenFlags(u32);

impl UnixOpenFlags {
    pub const EMPTY: Self = Self(0);
    pub const RDONLY: Self = Self(1 << 0);
    pub const WRONLY: Self = Self(1 << 1);
    pub const RDWR: Self = Self(1 << 2);
    pub const CREATE: Self = Self(1 << 3);
    pub const EXCL: Self = Self(1 << 4);
    pub const DIRECTORY: Self = Self(1 << 5);
    pub const NOFOLLOW: Self = Self(1 << 6);
    pub const NONBLOCK: Self = Self(1 << 7);
    pub const CLOEXEC: Self = Self(1 << 8);
    /// Standard safe directory descriptor flags (`O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`).
    pub const DIR_NOFOLLOW: Self =
        Self(Self::RDONLY.0 | Self::DIRECTORY.0 | Self::NOFOLLOW.0 | Self::CLOEXEC.0);

    fn to_rustix(self) -> OFlags {
        let mut out = OFlags::empty();
        if self.0 & Self::RDWR.0 != 0 {
            out |= OFlags::RDWR;
        } else if self.0 & Self::WRONLY.0 != 0 {
            out |= OFlags::WRONLY;
        } else if self.0 & Self::RDONLY.0 != 0 {
            out |= OFlags::RDONLY;
        }
        if self.0 & Self::CREATE.0 != 0 {
            out |= OFlags::CREATE;
        }
        if self.0 & Self::EXCL.0 != 0 {
            out |= OFlags::EXCL;
        }
        if self.0 & Self::DIRECTORY.0 != 0 {
            out |= OFlags::DIRECTORY;
        }
        if self.0 & Self::NOFOLLOW.0 != 0 {
            out |= OFlags::NOFOLLOW;
        }
        if self.0 & Self::NONBLOCK.0 != 0 {
            out |= OFlags::NONBLOCK;
        }
        if self.0 & Self::CLOEXEC.0 != 0 {
            out |= OFlags::CLOEXEC;
        }
        out
    }
}

impl BitOr for UnixOpenFlags {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for UnixOpenFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Advisory `flock` operation mode exposing zero `rustix` types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnixLockMode {
    SharedBlocking,
    SharedNonBlocking,
    ExclusiveBlocking,
    ExclusiveNonBlocking,
    Unlock,
}

impl UnixLockMode {
    fn to_rustix(self) -> FlockOperation {
        match self {
            Self::SharedBlocking => FlockOperation::LockShared,
            Self::SharedNonBlocking => FlockOperation::NonBlockingLockShared,
            Self::ExclusiveBlocking => FlockOperation::LockExclusive,
            Self::ExclusiveNonBlocking => FlockOperation::NonBlockingLockExclusive,
            Self::Unlock => FlockOperation::Unlock,
        }
    }
}

/// Byte size of the underlying OS `Stat` structure for bounded-memory accounting.
#[inline]
pub const fn unix_stat_size_bytes() -> usize {
    std::mem::size_of::<rustix::fs::Stat>()
}

/// Byte size of the underlying OS `StatFs` structure for bounded-memory accounting.
#[inline]
pub const fn unix_statfs_size_bytes() -> usize {
    std::mem::size_of::<rustix::fs::StatFs>()
}

/// Returns the calling process's effective Unix user ID (`geteuid`).
#[inline]
pub fn current_euid() -> u32 {
    rustix::process::geteuid().as_raw()
}

/// Returns the calling process's Unix process ID (`getpid`).
#[inline]
pub fn current_pid() -> i32 {
    rustix::process::getpid().as_raw_nonzero().get()
}

/// Returns `true` when `error` represents OS `ELOOP` (e.g. `O_NOFOLLOW` on a symlink).
#[inline]
pub fn is_symlink_loop(error: &io::Error) -> bool {
    error.raw_os_error() == Some(rustix::io::Errno::LOOP.raw_os_error())
}

/// Opens a directory descriptor relative to CWD without following a terminal symlink
/// (`O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`).
pub fn open_dir_nofollow(path: impl AsRef<OsStr>) -> io::Result<OwnedFd> {
    rustix::fs::openat(
        rustix::fs::CWD,
        path.as_ref(),
        dir_open_flags(),
        Mode::empty(),
    )
    .map_err(io::Error::from)
}

/// Zero-allocation CStr variant of [`open_dir_nofollow`].
pub fn open_dir_nofollow_cstr(path: &CStr) -> io::Result<OwnedFd> {
    rustix::fs::openat(rustix::fs::CWD, path, dir_open_flags(), Mode::empty())
        .map_err(io::Error::from)
}

/// Opens an entry relative to `dir_fd` with explicit [`UnixOpenFlags`] and creation `mode`.
pub fn openat_fd<Fd: AsFd>(
    dir_fd: Fd,
    name: impl AsRef<OsStr>,
    flags: UnixOpenFlags,
    mode: u32,
) -> io::Result<OwnedFd> {
    rustix::fs::openat(
        dir_fd,
        name.as_ref(),
        flags.to_rustix(),
        mode_from_bits(mode),
    )
    .map_err(io::Error::from)
}

/// Zero-allocation CStr variant of [`openat_fd`].
pub fn openat_cstr<Fd: AsFd>(
    dir_fd: Fd,
    name: &CStr,
    flags: UnixOpenFlags,
    mode: u32,
) -> io::Result<OwnedFd> {
    rustix::fs::openat(dir_fd, name, flags.to_rustix(), mode_from_bits(mode))
        .map_err(io::Error::from)
}

/// Creates a directory relative to `dir_fd` with `mode`.
pub fn mkdirat_fd<Fd: AsFd>(dir_fd: Fd, name: impl AsRef<OsStr>, mode: u32) -> io::Result<()> {
    rustix::fs::mkdirat(dir_fd, name.as_ref(), mode_from_bits(mode)).map_err(io::Error::from)
}

/// Zero-allocation CStr variant of [`mkdirat_fd`].
pub fn mkdirat_cstr<Fd: AsFd>(dir_fd: Fd, name: &CStr, mode: u32) -> io::Result<()> {
    rustix::fs::mkdirat(dir_fd, name, mode_from_bits(mode)).map_err(io::Error::from)
}

/// Queries metadata of an open file or directory descriptor via `fstat`.
pub fn fstat_fd<Fd: AsFd>(fd: Fd) -> io::Result<UnixStat> {
    rustix::fs::fstat(fd)
        .map(|stat| UnixStat::from_stat(&stat))
        .map_err(io::Error::from)
}

/// Queries metadata of a child entry relative to `dir_fd` without following symlinks
/// (`statat(..., AT_SYMLINK_NOFOLLOW)`).
pub fn statat_nofollow_fd<Fd: AsFd>(dir_fd: Fd, name: impl AsRef<OsStr>) -> io::Result<UnixStat> {
    rustix::fs::statat(dir_fd, name.as_ref(), AtFlags::SYMLINK_NOFOLLOW)
        .map(|stat| UnixStat::from_stat(&stat))
        .map_err(io::Error::from)
}

/// Zero-allocation CStr variant of [`statat_nofollow_fd`].
pub fn statat_nofollow_cstr<Fd: AsFd>(dir_fd: Fd, name: &CStr) -> io::Result<UnixStat> {
    rustix::fs::statat(dir_fd, name, AtFlags::SYMLINK_NOFOLLOW)
        .map(|stat| UnixStat::from_stat(&stat))
        .map_err(io::Error::from)
}

/// Queries filesystem statistics of an open descriptor via `fstatfs`.
pub fn fstatfs_fd<Fd: AsFd>(fd: Fd) -> io::Result<UnixFsStat> {
    let stats = rustix::fs::fstatfs(fd).map_err(io::Error::from)?;
    Ok(UnixFsStat {
        fs_type: stat_to_i64(stats.f_type) as u64,
    })
}

/// Sets permission bits on an open descriptor via `fchmod`.
pub fn fchmod_fd<Fd: AsFd>(fd: Fd, mode: u32) -> io::Result<()> {
    rustix::fs::fchmod(fd, mode_from_bits(mode)).map_err(io::Error::from)
}

/// Flushes an open file or directory descriptor to durable storage via `fsync`.
pub fn fsync_fd<Fd: AsFd>(fd: Fd) -> io::Result<()> {
    rustix::fs::fsync(fd).map_err(io::Error::from)
}

/// Duplicates an open file descriptor via `dup`.
pub fn dup_fd<Fd: AsFd>(fd: Fd) -> io::Result<OwnedFd> {
    rustix::io::dup(fd).map_err(io::Error::from)
}

/// Sets or clears the `FD_CLOEXEC` flag on an open descriptor via `fcntl(F_SETFD)`.
pub fn set_cloexec_fd<Fd: AsFd>(fd: Fd, cloexec: bool) -> io::Result<()> {
    let flags = if cloexec {
        FdFlags::CLOEXEC
    } else {
        FdFlags::empty()
    };
    rustix::io::fcntl_setfd(fd, flags).map_err(io::Error::from)
}

/// Applies or releases an advisory `flock` on an open file or directory descriptor.
pub fn flock_fd<Fd: AsFd>(fd: Fd, mode: UnixLockMode) -> io::Result<()> {
    rustix::fs::flock(fd, mode.to_rustix()).map_err(io::Error::from)
}

/// Atomically renames `old_name` in `old_dir` to `new_name` in `new_dir`, replacing
/// an existing destination if present (`renameat`).
pub fn renameat_fd<F1: AsFd, F2: AsFd>(
    old_dir: F1,
    old_name: impl AsRef<OsStr>,
    new_dir: F2,
    new_name: impl AsRef<OsStr>,
) -> io::Result<()> {
    rustix::fs::renameat(old_dir, old_name.as_ref(), new_dir, new_name.as_ref())
        .map_err(io::Error::from)
}

/// Zero-allocation CStr variant of [`renameat_fd`].
pub fn renameat_cstr<F1: AsFd, F2: AsFd>(
    old_dir: F1,
    old_name: &CStr,
    new_dir: F2,
    new_name: &CStr,
) -> io::Result<()> {
    rustix::fs::renameat(old_dir, old_name, new_dir, new_name).map_err(io::Error::from)
}

/// Atomically renames `old_name` in `old_dir` to `new_name` in `new_dir` without
/// replacing an existing destination (`renameat_with(..., RENAME_NOREPLACE)`).
pub fn renameat_noreplace_fd<F1: AsFd, F2: AsFd>(
    old_dir: F1,
    old_name: impl AsRef<OsStr>,
    new_dir: F2,
    new_name: impl AsRef<OsStr>,
) -> io::Result<()> {
    rustix::fs::renameat_with(
        old_dir,
        old_name.as_ref(),
        new_dir,
        new_name.as_ref(),
        RenameFlags::NOREPLACE,
    )
    .map_err(io::Error::from)
}

/// Unlinks a child file or empty directory (`remove_dir == true`) relative to `dir_fd`
/// without following symlinks (`unlinkat`).
pub fn unlinkat_fd<Fd: AsFd>(
    dir_fd: Fd,
    name: impl AsRef<OsStr>,
    remove_dir: bool,
) -> io::Result<()> {
    let flags = if remove_dir {
        AtFlags::REMOVEDIR
    } else {
        AtFlags::empty()
    };
    rustix::fs::unlinkat(dir_fd, name.as_ref(), flags).map_err(io::Error::from)
}

/// Zero-allocation CStr variant of [`unlinkat_fd`].
pub fn unlinkat_cstr<Fd: AsFd>(dir_fd: Fd, name: &CStr, remove_dir: bool) -> io::Result<()> {
    let flags = if remove_dir {
        AtFlags::REMOVEDIR
    } else {
        AtFlags::empty()
    };
    rustix::fs::unlinkat(dir_fd, name, flags).map_err(io::Error::from)
}

/// Streams child entry names (`&CStr`, excluding `.` and `..`) of `dir_fd` using a
/// fresh reopened cursor descriptor so `dir_fd`'s own cursor offset is never mutated.
pub fn for_each_dir_entry_fd<Fd: AsFd, E>(
    dir_fd: Fd,
    mut on_io: impl FnMut(io::Error) -> E,
    mut visitor: impl FnMut(&CStr) -> Result<(), E>,
) -> Result<(), E> {
    let cursor_fd = rustix::fs::openat(dir_fd, ".", dir_open_flags(), Mode::empty())
        .map_err(|err| on_io(io::Error::from(err)))?;
    let mut dir = rustix::fs::Dir::new(cursor_fd).map_err(|err| on_io(io::Error::from(err)))?;
    for item in &mut dir {
        let entry = item.map_err(|err| on_io(io::Error::from(err)))?;
        let name = entry.file_name();
        if name == c"." || name == c".." {
            continue;
        }
        visitor(name)?;
    }
    Ok(())
}

/// Zero-heap-allocation Linux `getdents` scan over an open directory descriptor using
/// a stack-allocated buffer (CR-183a bounded execution path).
///
/// Streams every child `&CStr` (excluding `.` and `..`) to `visitor`.
#[cfg(target_os = "linux")]
pub fn scan_dir_raw_cstr<Fd: AsFd, E>(
    dir_fd: Fd,
    mut on_io: impl FnMut(io::Error) -> E,
    mut visitor: impl FnMut(&CStr) -> Result<(), E>,
) -> Result<(), E> {
    let mut buffer = [std::mem::MaybeUninit::<u8>::uninit(); 65_543];
    let mut entries = rustix::fs::RawDir::new(dir_fd, &mut buffer);
    while let Some(entry) = entries.next() {
        let entry = entry.map_err(|err| on_io(io::Error::from(err)))?;
        let name = entry.file_name();
        if name == c"." || name == c".." {
            continue;
        }
        visitor(name)?;
    }
    Ok(())
}

/// Thin owned Unix directory descriptor wrapper (`#[repr(transparent)]` over [`OwnedFd`])
/// exposing descriptor-anchored syscalls without leaking any `rustix` types.
#[repr(transparent)]
#[derive(Debug)]
pub struct UnixDirFd(OwnedFd);

impl UnixDirFd {
    /// Opens `path` relative to CWD without following a terminal symlink.
    pub fn open_nofollow(path: impl AsRef<OsStr>) -> io::Result<Self> {
        open_dir_nofollow(path).map(Self)
    }

    /// Opens the filesystem root `"/"` anchor.
    pub fn open_root() -> io::Result<Self> {
        open_dir_nofollow_cstr(c"/").map(Self)
    }

    /// Opens a child directory relative to this directory without following symlinks.
    pub fn open_child_dir(&self, name: impl AsRef<OsStr>) -> io::Result<Self> {
        openat_fd(&self.0, name, UnixOpenFlags::DIR_NOFOLLOW, 0).map(Self)
    }

    /// Opens a child entry relative to this directory with explicit flags and mode.
    pub fn openat(
        &self,
        name: impl AsRef<OsStr>,
        flags: UnixOpenFlags,
        mode: u32,
    ) -> io::Result<OwnedFd> {
        openat_fd(&self.0, name, flags, mode)
    }

    /// Creates a child directory relative to this directory with `mode`.
    pub fn mkdirat(&self, name: impl AsRef<OsStr>, mode: u32) -> io::Result<()> {
        mkdirat_fd(&self.0, name, mode)
    }

    /// Stats a child entry relative to this directory without following symlinks.
    pub fn statat_nofollow(&self, name: impl AsRef<OsStr>) -> io::Result<UnixStat> {
        statat_nofollow_fd(&self.0, name)
    }

    /// Stats this directory descriptor via `fstat`.
    pub fn fstat(&self) -> io::Result<UnixStat> {
        fstat_fd(&self.0)
    }

    /// Queries filesystem statistics for this directory via `fstatfs`.
    pub fn fstatfs(&self) -> io::Result<UnixFsStat> {
        fstatfs_fd(&self.0)
    }

    /// Flushes this directory descriptor via `fsync`.
    pub fn fsync(&self) -> io::Result<()> {
        fsync_fd(&self.0)
    }

    /// Applies or releases an advisory `flock` on this directory descriptor.
    pub fn flock(&self, mode: UnixLockMode) -> io::Result<()> {
        flock_fd(&self.0, mode)
    }

    /// Renames `old_name` in `self` to `new_name` in `new_dir` (replacing if present).
    pub fn renameat(
        &self,
        old_name: impl AsRef<OsStr>,
        new_dir: &Self,
        new_name: impl AsRef<OsStr>,
    ) -> io::Result<()> {
        renameat_fd(&self.0, old_name, &new_dir.0, new_name)
    }

    /// Atomically renames `old_name` in `self` to `new_name` in `new_dir` (`RENAME_NOREPLACE`).
    pub fn renameat_noreplace(
        &self,
        old_name: impl AsRef<OsStr>,
        new_dir: &Self,
        new_name: impl AsRef<OsStr>,
    ) -> io::Result<()> {
        renameat_noreplace_fd(&self.0, old_name, &new_dir.0, new_name)
    }

    /// Unlinks a child file or empty directory (`remove_dir == true`) without following symlinks.
    pub fn unlinkat(&self, name: impl AsRef<OsStr>, remove_dir: bool) -> io::Result<()> {
        unlinkat_fd(&self.0, name, remove_dir)
    }

    /// Duplicates this directory descriptor via `dup`.
    pub fn dup(&self) -> io::Result<Self> {
        dup_fd(&self.0).map(Self)
    }

    /// Streams child entry names (excluding `.` and `..`) using a fresh cursor descriptor.
    pub fn for_each_entry<E>(
        &self,
        on_io: impl FnMut(io::Error) -> E,
        visitor: impl FnMut(&CStr) -> Result<(), E>,
    ) -> Result<(), E> {
        for_each_dir_entry_fd(&self.0, on_io, visitor)
    }

    /// Consumes this wrapper and returns the inner [`OwnedFd`].
    #[inline]
    pub fn into_inner(self) -> OwnedFd {
        self.0
    }
}

impl AsFd for UnixDirFd {
    #[inline]
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}

impl From<OwnedFd> for UnixDirFd {
    #[inline]
    fn from(fd: OwnedFd) -> Self {
        Self(fd)
    }
}

impl From<UnixDirFd> for OwnedFd {
    #[inline]
    fn from(dir: UnixDirFd) -> Self {
        dir.0
    }
}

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

    /// Revalidates an existing single-component entry and removes it without following
    /// symlinks; delegates to [`unlink_stale_entry_at_fd`].
    pub fn unlink_stale_entry(
        &self,
        name: &str,
        allow_symlink: bool,
    ) -> Result<bool, PersistenceError> {
        unlink_stale_entry_at_fd(self.as_fd(), name, allow_symlink)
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
    if error == rustix::io::Errno::WOULDBLOCK
        || error == rustix::io::Errno::AGAIN
        || error == rustix::io::Errno::ACCESS
    {
        PersistenceError::Busy("file lock is already held by another owner".into())
    } else {
        PersistenceError::Io(format!("flock acquisition failed: {error}"))
    }
}

/// Queries available bytes for the calling user at `path` via `statvfs` without
/// imposing local-durable `fstatfs` admission checks.
pub fn statvfs_free_bytes(path: &Path) -> Result<u64, PersistenceError> {
    let stats = rustix::fs::statvfs(path)
        .map_err(|error| PersistenceError::Io(format!("statvfs failed: {error}")))?;
    let frsize = if stats.f_frsize > 0 {
        stats.f_frsize
    } else {
        stats.f_bsize
    };
    stats.f_bavail.checked_mul(frsize).ok_or_else(|| {
        PersistenceError::LimitExceeded("filesystem free-space arithmetic overflow".into())
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct UnixFileSnapshot {
    dev: u64,
    ino: u64,
    mode: u32,
    nlink: u64,
    size: i64,
    mtime: i64,
    mtime_nsec: i64,
    ctime: i64,
    ctime_nsec: i64,
}

impl UnixFileSnapshot {
    fn from_stat(stat: &rustix::fs::Stat) -> Self {
        Self {
            dev: stat_to_u64(stat.st_dev),
            ino: stat_to_u64(stat.st_ino),
            mode: stat_to_u32(stat.st_mode),
            nlink: stat_to_u64(stat.st_nlink),
            size: stat_to_i64(stat.st_size),
            mtime: stat_to_i64(stat.st_mtime),
            mtime_nsec: stat_to_i64(stat.st_mtime_nsec),
            ctime: stat_to_i64(stat.st_ctime),
            ctime_nsec: stat_to_i64(stat.st_ctime_nsec),
        }
    }
}

fn stat_identity(stat: &rustix::fs::Stat) -> (u64, u64) {
    (stat_to_u64(stat.st_dev), stat_to_u64(stat.st_ino))
}

fn revalidate_directory_chain(
    directories: &[OwnedFd],
    identities: &[(u64, u64)],
    bindings: &[OsString],
) -> Result<(), PersistenceError> {
    if directories.len() != identities.len() || bindings.len() + 1 != directories.len() {
        return Err(PersistenceError::Integrity(
            "retained directory chain is inconsistent".into(),
        ));
    }
    for (directory, expected) in directories.iter().zip(identities) {
        let observed = rustix::fs::fstat(directory)
            .map_err(|error| PersistenceError::Io(format!("fstat retained directory: {error}")))?;
        if FileType::from_raw_mode(observed.st_mode) != FileType::Directory
            || stat_identity(&observed) != *expected
        {
            return Err(PersistenceError::Integrity(
                "retained directory identity changed while being read".into(),
            ));
        }
    }
    for (index, name) in bindings.iter().enumerate() {
        let parent = directories.get(index).ok_or_else(|| {
            PersistenceError::Internal("directory chain parent index out of bounds".into())
        })?;
        let expected_child = identities.get(index + 1).ok_or_else(|| {
            PersistenceError::Internal("directory chain child identity index out of bounds".into())
        })?;
        let rebound =
            rustix::fs::statat(parent, name, AtFlags::SYMLINK_NOFOLLOW).map_err(|error| {
                PersistenceError::Io(format!("revalidate directory binding: {error}"))
            })?;
        if FileType::from_raw_mode(rebound.st_mode) != FileType::Directory
            || stat_identity(&rebound) != *expected_child
        {
            return Err(PersistenceError::Integrity(
                "directory binding changed or became a symlink while being read".into(),
            ));
        }
    }
    Ok(())
}

/// Descriptor-anchored Unix ancestor directory chain (`/` down to `root`) that
/// detects post-open renames, symlink rebinds, and concurrent file mutations
/// without requiring local-durable `fstatfs` admission (safe on read-only or
/// container mounts).
pub struct UnixDirectoryChain {
    directories: Vec<OwnedFd>,
    identities: Vec<(u64, u64)>,
    bindings: Vec<OsString>,
}

impl UnixDirectoryChain {
    /// Opens an absolute, lexically normalized directory by anchoring at `/`
    /// and retaining every ancestor descriptor and `(dev, ino)` identity.
    pub fn open(root: &Path) -> Result<Self, PersistenceError> {
        if !root.is_absolute()
            || root
                .components()
                .any(|component| !matches!(component, Component::RootDir | Component::Normal(_)))
        {
            return Err(PersistenceError::InvalidConfig(
                "directory chain root must be a normalized absolute path".into(),
            ));
        }
        let anchor = rustix::fs::openat(
            rustix::fs::CWD,
            Path::new("/"),
            dir_open_flags(),
            Mode::empty(),
        )
        .map_err(|error| PersistenceError::Io(format!("open filesystem anchor: {error}")))?;
        let anchor_stat = rustix::fs::fstat(&anchor)
            .map_err(|error| PersistenceError::Io(format!("fstat filesystem anchor: {error}")))?;
        if FileType::from_raw_mode(anchor_stat.st_mode) != FileType::Directory {
            return Err(PersistenceError::Integrity(
                "filesystem anchor is not a directory".into(),
            ));
        }
        let mut chain = Self {
            directories: vec![anchor],
            identities: vec![stat_identity(&anchor_stat)],
            bindings: Vec::new(),
        };
        for component in root.components() {
            let name = match component {
                Component::RootDir => continue,
                Component::Normal(name) => name.to_os_string(),
                _ => {
                    return Err(PersistenceError::InvalidConfig(
                        "directory chain root is not lexically normalized".into(),
                    ));
                }
            };
            let parent = chain.directories.last().ok_or_else(|| {
                PersistenceError::Internal("directory chain anchor missing".into())
            })?;
            let next = rustix::fs::openat(parent, &name, dir_open_flags(), Mode::empty()).map_err(
                |error| {
                    if error == rustix::io::Errno::LOOP || error == rustix::io::Errno::NOTDIR {
                        PersistenceError::Integrity(
                            "path uses a symlink or non-directory in its directory chain".into(),
                        )
                    } else if error == rustix::io::Errno::NOENT {
                        PersistenceError::NotFound
                    } else {
                        PersistenceError::Io(format!("open directory component: {error}"))
                    }
                },
            )?;
            let stat = rustix::fs::fstat(&next).map_err(|error| {
                PersistenceError::Io(format!("fstat directory component: {error}"))
            })?;
            if FileType::from_raw_mode(stat.st_mode) != FileType::Directory {
                return Err(PersistenceError::Integrity(
                    "path has a non-directory component".into(),
                ));
            }
            chain.bindings.push(name);
            chain.identities.push(stat_identity(&stat));
            chain.directories.push(next);
        }
        chain.revalidate()?;
        Ok(chain)
    }

    fn root_fd(&self) -> Result<&OwnedFd, PersistenceError> {
        self.directories
            .last()
            .ok_or_else(|| PersistenceError::Internal("directory chain anchor missing".into()))
    }

    fn root_identity(&self) -> Result<(u64, u64), PersistenceError> {
        self.identities
            .last()
            .copied()
            .ok_or_else(|| PersistenceError::Internal("directory chain identity missing".into()))
    }

    /// Revalidates every retained ancestor descriptor and parent→child binding
    /// via `fstat` and `statat(..., AT_SYMLINK_NOFOLLOW)`.
    pub fn revalidate(&self) -> Result<(), PersistenceError> {
        revalidate_directory_chain(&self.directories, &self.identities, &self.bindings)
    }

    /// Enumerates direct UTF-8 entry names (skipping `.` and `..`) using a fresh
    /// cursor descriptor verified against the retained root identity.
    pub fn list_utf8_entries(&self) -> Result<Vec<String>, PersistenceError> {
        self.revalidate()?;
        let scan_fd = rustix::fs::openat(self.root_fd()?, ".", dir_open_flags(), Mode::empty())
            .map_err(|error| {
                PersistenceError::Io(format!("open directory inventory descriptor: {error}"))
            })?;
        let scan_stat = rustix::fs::fstat(&scan_fd).map_err(|error| {
            PersistenceError::Io(format!("fstat directory inventory descriptor: {error}"))
        })?;
        if stat_identity(&scan_stat) != self.root_identity()? {
            return Err(PersistenceError::Integrity(
                "inventory descriptor differs from the retained root".into(),
            ));
        }
        let mut directory = rustix::fs::Dir::read_from(scan_fd)
            .map_err(|error| PersistenceError::Io(format!("enumerate directory: {error}")))?;
        let mut names = Vec::new();
        for entry in &mut directory {
            let entry = entry
                .map_err(|error| PersistenceError::Io(format!("read directory entry: {error}")))?;
            let name = entry.file_name().to_str().map_err(|_| {
                PersistenceError::Integrity("directory has a non-UTF-8 filename".into())
            })?;
            if matches!(name, "." | "..") {
                continue;
            }
            names.push(name.to_owned());
        }
        self.revalidate()?;
        Ok(names)
    }

    /// Traverses `relative_components` from this anchored root without following
    /// symlinks, opens the leaf regular file (`O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`),
    /// invokes `after_open` (for deterministic race testing), double-reads the
    /// payload, and verifies unchanged `(dev, ino, mode, nlink == 1, size, mtime, ctime)`
    /// plus unchanged parent and root directory chains.
    pub fn read_regular_file_verified_with_hook<F>(
        &self,
        relative_components: &[&OsStr],
        after_open: F,
    ) -> Result<Vec<u8>, PersistenceError>
    where
        F: FnOnce(),
    {
        self.revalidate()?;
        let (file_name, relative_directories) =
            relative_components.split_last().ok_or_else(|| {
                PersistenceError::InvalidConfig("relative file path must not be empty".into())
            })?;
        let root_copy = rustix::fs::openat(self.root_fd()?, ".", dir_open_flags(), Mode::empty())
            .map_err(|error| {
            PersistenceError::Io(format!("duplicate root descriptor: {error}"))
        })?;
        let root_stat = rustix::fs::fstat(&root_copy)
            .map_err(|error| PersistenceError::Io(format!("fstat duplicated root: {error}")))?;
        if stat_identity(&root_stat) != self.root_identity()? {
            return Err(PersistenceError::Integrity(
                "duplicated root identity differs".into(),
            ));
        }
        let mut directories = vec![root_copy];
        let mut identities = vec![stat_identity(&root_stat)];
        let mut bindings = Vec::with_capacity(relative_directories.len());
        for &name in relative_directories {
            let parent = directories.last().ok_or_else(|| {
                PersistenceError::Internal("relative root descriptor missing".into())
            })?;
            let next = rustix::fs::openat(parent, name, dir_open_flags(), Mode::empty()).map_err(
                |error| {
                    if error == rustix::io::Errno::LOOP || error == rustix::io::Errno::NOTDIR {
                        PersistenceError::Integrity(
                            "path uses a symlink or non-directory in its directory chain".into(),
                        )
                    } else if error == rustix::io::Errno::NOENT {
                        PersistenceError::NotFound
                    } else {
                        PersistenceError::Io(format!("open directory component: {error}"))
                    }
                },
            )?;
            let stat = rustix::fs::fstat(&next).map_err(|error| {
                PersistenceError::Io(format!("fstat directory component: {error}"))
            })?;
            if FileType::from_raw_mode(stat.st_mode) != FileType::Directory {
                return Err(PersistenceError::Integrity(
                    "path has a non-directory intermediate component".into(),
                ));
            }
            bindings.push(name.to_os_string());
            identities.push(stat_identity(&stat));
            directories.push(next);
        }

        let parent = directories.last().ok_or_else(|| {
            PersistenceError::Internal("relative parent descriptor missing".into())
        })?;
        let descriptor = rustix::fs::openat(
            parent,
            *file_name,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|error| {
            if error == rustix::io::Errno::LOOP {
                PersistenceError::Integrity("path uses a symlink instead of a direct file".into())
            } else if error == rustix::io::Errno::NOENT {
                PersistenceError::NotFound
            } else {
                PersistenceError::Io(format!("open file relative to retained parent: {error}"))
            }
        })?;
        let before = rustix::fs::fstat(&descriptor)
            .map_err(|error| PersistenceError::Io(format!("fstat opened file: {error}")))?;
        if FileType::from_raw_mode(before.st_mode) != FileType::RegularFile {
            return Err(PersistenceError::Integrity(
                "entry is not a direct regular file".into(),
            ));
        }
        if stat_to_u64(before.st_nlink) != 1 {
            return Err(PersistenceError::Integrity(
                "entry is a hard-link alias instead of a unique file".into(),
            ));
        }
        let before_snap = UnixFileSnapshot::from_stat(&before);
        let mut file = File::from(descriptor);
        after_open();
        self.revalidate()?;
        revalidate_directory_chain(&directories, &identities, &bindings)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|error| PersistenceError::Io(format!("read file: {error}")))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|error| PersistenceError::Io(format!("rewind file: {error}")))?;
        let mut repeated = Vec::new();
        file.read_to_end(&mut repeated)
            .map_err(|error| PersistenceError::Io(format!("reread file: {error}")))?;

        let after = rustix::fs::fstat(&file)
            .map_err(|error| PersistenceError::Io(format!("fstat file after read: {error}")))?;
        if stat_to_u64(after.st_nlink) != 1 {
            return Err(PersistenceError::Integrity(
                "file acquired a hard-link alias while being read".into(),
            ));
        }
        let after_snap = UnixFileSnapshot::from_stat(&after);
        if before_snap != after_snap || bytes != repeated {
            return Err(PersistenceError::Integrity(
                "file changed descriptor identity, metadata, or bytes while being read".into(),
            ));
        }
        let rebound =
            rustix::fs::statat(parent, *file_name, AtFlags::SYMLINK_NOFOLLOW).map_err(|error| {
                PersistenceError::Io(format!("revalidate file final binding: {error}"))
            })?;
        if FileType::from_raw_mode(rebound.st_mode) != FileType::RegularFile
            || stat_to_u64(rebound.st_nlink) != 1
            || after_snap != UnixFileSnapshot::from_stat(&rebound)
        {
            return Err(PersistenceError::Integrity(
                "file final binding changed, became an alias, or became a symlink while being read"
                    .into(),
            ));
        }
        revalidate_directory_chain(&directories, &identities, &bindings)?;
        self.revalidate()?;
        Ok(bytes)
    }

    /// Verified anti-TOCTOU read of a regular file relative to this anchored root.
    pub fn read_regular_file_verified(
        &self,
        relative_components: &[&OsStr],
    ) -> Result<Vec<u8>, PersistenceError> {
        self.read_regular_file_verified_with_hook(relative_components, || {})
    }
}

/// Parent- and inode-bound Unix exclusive `flock` file supporting durable
/// in-place payload updates and release-time anti-substitution revalidation.
pub struct UnixBoundLockFile {
    path: PathBuf,
    parent: File,
    file: File,
    released: bool,
}

impl UnixBoundLockFile {
    /// Opens (creating if absent with mode `0o600`) `path` without following
    /// symlinks, acquires a non-blocking exclusive `flock`, and verifies exact
    /// parent and file inode bindings.
    pub fn acquire_exclusive_nonblocking(path: &Path) -> Result<Self, PersistenceError> {
        let parent_path = path.parent().ok_or_else(|| {
            PersistenceError::InvalidConfig("lock path must have a parent directory".into())
        })?;
        let filename = path.file_name().ok_or_else(|| {
            PersistenceError::InvalidConfig("lock path must have a filename".into())
        })?;
        let parent_descriptor = rustix::fs::open(parent_path, dir_open_flags(), Mode::empty())
            .map_err(|error| {
                PersistenceError::Io(format!("open lock parent directory: {error}"))
            })?;
        let parent = File::from(parent_descriptor);
        let descriptor = rustix::fs::openat(
            &parent,
            filename,
            OFlags::RDWR | OFlags::CREATE | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::RUSR | Mode::WUSR,
        )
        .map_err(|error| {
            if error == rustix::io::Errno::LOOP {
                PersistenceError::Integrity(format!(
                    "lock file aliases a symlink: {}",
                    path.display()
                ))
            } else {
                PersistenceError::Io(format!("open lock file: {error}"))
            }
        })?;
        let file = File::from(descriptor);
        flock_exclusive_nonblocking(&file)?;
        let lock = Self {
            path: path.to_path_buf(),
            parent,
            file,
            released: false,
        };
        lock.verify_binding()?;
        Ok(lock)
    }

    /// Verifies that neither the parent directory nor the lock file path was
    /// substituted, unlinked, symlinked, or hard-linked since acquisition.
    pub fn verify_binding(&self) -> Result<(), PersistenceError> {
        let parent_path = self.path.parent().ok_or_else(|| {
            PersistenceError::InvalidConfig("lock path has no parent directory".into())
        })?;
        let filename = self
            .path
            .file_name()
            .ok_or_else(|| PersistenceError::InvalidConfig("lock path has no filename".into()))?;
        let parent_descriptor_meta = self.parent.metadata().map_err(|error| {
            PersistenceError::Io(format!("stat lock parent descriptor: {error}"))
        })?;
        let parent_path_meta = std::fs::symlink_metadata(parent_path)
            .map_err(|error| PersistenceError::Io(format!("stat lock parent path: {error}")))?;
        if !parent_descriptor_meta.is_dir()
            || !parent_path_meta.is_dir()
            || parent_path_meta.file_type().is_symlink()
            || parent_descriptor_meta.dev() != parent_path_meta.dev()
            || parent_descriptor_meta.ino() != parent_path_meta.ino()
        {
            return Err(PersistenceError::Integrity(
                "lock parent inode changed or aliases a symlink".into(),
            ));
        }
        let descriptor_meta = self
            .file
            .metadata()
            .map_err(|error| PersistenceError::Io(format!("stat lock descriptor: {error}")))?;
        let relative_meta = rustix::fs::statat(&self.parent, filename, AtFlags::SYMLINK_NOFOLLOW)
            .map_err(|error| {
            PersistenceError::Io(format!("stat lock relative path: {error}"))
        })?;
        let path_meta = std::fs::symlink_metadata(&self.path)
            .map_err(|error| PersistenceError::Io(format!("stat lock path: {error}")))?;
        if !descriptor_meta.is_file()
            || !path_meta.is_file()
            || path_meta.file_type().is_symlink()
            || FileType::from_raw_mode(relative_meta.st_mode) != FileType::RegularFile
            || descriptor_meta.nlink() != 1
            || path_meta.nlink() != 1
            || stat_to_u64(relative_meta.st_nlink) != 1
            || descriptor_meta.dev() != path_meta.dev()
            || descriptor_meta.ino() != path_meta.ino()
            || descriptor_meta.dev() != stat_to_u64(relative_meta.st_dev)
            || descriptor_meta.ino() != stat_to_u64(relative_meta.st_ino)
        {
            return Err(PersistenceError::Integrity(
                "lock is not one direct regular inode".into(),
            ));
        }
        Ok(())
    }

    /// Truncates and rewrites the locked file in place, fsyncs both file and
    /// parent directory, and revalidates exact inode binding.
    pub fn write_payload_durable(&mut self, bytes: &[u8]) -> Result<(), PersistenceError> {
        self.file
            .set_len(0)
            .and_then(|()| self.file.seek(SeekFrom::Start(0)))
            .and_then(|_| self.file.write_all(bytes))
            .and_then(|()| self.file.sync_all())
            .map_err(|error| PersistenceError::Io(format!("rewrite lock payload: {error}")))?;
        self.parent
            .sync_all()
            .map_err(|error| PersistenceError::Io(format!("fsync lock parent: {error}")))?;
        self.verify_binding()
    }

    fn release_inner(&mut self) -> Result<(), PersistenceError> {
        if self.released {
            return Ok(());
        }
        self.verify_binding()
            .map_err(|_| PersistenceError::Integrity("lock inode changed before release".into()))?;
        self.parent.sync_all().map_err(|error| {
            PersistenceError::Io(format!("fsync lock parent on release: {error}"))
        })?;
        flock_unlock(&self.file)?;
        self.released = true;
        Ok(())
    }

    /// Revalidates inode binding, fsyncs the parent directory, and unlocks `flock`.
    pub fn release(mut self) -> Result<(), PersistenceError> {
        self.release_inner()
    }
}

impl Drop for UnixBoundLockFile {
    fn drop(&mut self) {
        if !self.released {
            let _ = self.release_inner();
        }
    }
}

/// Safely unlinks a single crash-residual entry `name` relative to an already-anchored
/// directory file descriptor without following symlinks.
///
/// - Missing entry (`ENOENT`): returns `Ok(false)`.
/// - Regular file with `nlink == 1`: unlinks via `unlinkat` and returns `Ok(true)`.
/// - Regular file with `nlink != 1`: fails closed with `PersistenceError::Integrity`.
/// - Symlink: unlinks the symlink entry itself when `allow_symlink == true`, or
///   fails closed with `PersistenceError::Integrity` when `allow_symlink == false`.
/// - Any other file type (directory, FIFO, device, socket): fails closed with
///   `PersistenceError::Integrity`.
pub fn unlink_stale_entry_at_fd(
    dir_fd: BorrowedFd<'_>,
    name: &str,
    allow_symlink: bool,
) -> Result<bool, PersistenceError> {
    validate_single_component(name)?;
    let stat = match rustix::fs::statat(dir_fd, name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(stat) => stat,
        Err(error) if error == rustix::io::Errno::NOENT => return Ok(false),
        Err(error) => {
            return Err(PersistenceError::Io(format!(
                "statat stale entry {name:?} failed: {error}"
            )));
        }
    };
    let file_type = FileType::from_raw_mode(stat.st_mode);
    match file_type {
        FileType::RegularFile => {
            if stat_to_u64(stat.st_nlink) != 1 {
                return Err(PersistenceError::Integrity(format!(
                    "stale entry {name:?} is hard-linked to another inode name"
                )));
            }
        }
        FileType::Symlink => {
            if !allow_symlink {
                return Err(PersistenceError::Integrity(format!(
                    "stale entry {name:?} is a symlink"
                )));
            }
        }
        _ => {
            return Err(PersistenceError::Integrity(format!(
                "stale entry {name:?} has a foreign file type"
            )));
        }
    }
    rustix::fs::unlinkat(dir_fd, name, AtFlags::empty()).map_err(|error| {
        PersistenceError::Io(format!("unlinkat stale entry {name:?} failed: {error}"))
    })?;
    Ok(true)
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

    #[test]
    fn unix_directory_chain_statvfs_and_bound_lock_enforce_anti_toctou_contracts() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(statvfs_free_bytes(tmp.path()).unwrap() > 0);

        let nested = tmp.path().join("nested");
        std::fs::create_dir(&nested).unwrap();
        let file = nested.join("source.txt");
        std::fs::write(&file, b"anchored-content\n").unwrap();

        let chain = UnixDirectoryChain::open(tmp.path()).unwrap();
        assert_eq!(chain.list_utf8_entries().unwrap(), vec!["nested"]);
        let bytes = chain
            .read_regular_file_verified(&[OsStr::new("nested"), OsStr::new("source.txt")])
            .unwrap();
        assert_eq!(bytes, b"anchored-content\n");

        // Post-open hardlink mutation is caught immediately.
        let alias = tmp.path().join("alias.txt");
        let err = chain
            .read_regular_file_verified_with_hook(
                &[OsStr::new("nested"), OsStr::new("source.txt")],
                || std::fs::hard_link(&file, &alias).unwrap(),
            )
            .unwrap_err();
        assert!(err.to_string().contains("acquired a hard-link alias"));
        std::fs::remove_file(&alias).unwrap();

        // Intermediate directory rename + symlink rebind is caught.
        let moved = tmp.path().join("moved");
        let err = chain
            .read_regular_file_verified_with_hook(
                &[OsStr::new("nested"), OsStr::new("source.txt")],
                || {
                    std::fs::rename(&nested, &moved).unwrap();
                    symlink("moved", &nested).unwrap();
                },
            )
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("directory binding changed or became a symlink")
        );

        // Bound lock: exclusive, durable rewrite, and substitution detection on release.
        let lock_path = tmp.path().join("run.lock");
        let mut lock = UnixBoundLockFile::acquire_exclusive_nonblocking(&lock_path).unwrap();
        assert!(matches!(
            UnixBoundLockFile::acquire_exclusive_nonblocking(&lock_path),
            Err(PersistenceError::Busy(_))
        ));
        lock.write_payload_durable(b"owner=1\n").unwrap();
        assert_eq!(std::fs::read(&lock_path).unwrap(), b"owner=1\n");
        std::fs::rename(&lock_path, tmp.path().join("moved.lock")).unwrap();
        std::fs::write(&lock_path, b"decoy\n").unwrap();
        let release_err = lock.release().unwrap_err();
        assert!(release_err.to_string().contains("inode changed"));
    }

    #[test]
    fn unix_dir_fd_and_low_level_descriptor_primitives_cover_full_lifecycle() {
        let tmp = tempfile::tempdir().unwrap();
        let root = UnixDirFd::open_nofollow(tmp.path()).unwrap();
        let root_stat = root.fstat().unwrap();
        assert!(root_stat.is_dir);
        assert_eq!(root_stat.uid, current_euid());
        assert!(current_pid() > 0);
        assert!(unix_stat_size_bytes() > 0);
        assert!(unix_statfs_size_bytes() > 0);
        assert!(root.fstatfs().unwrap().fs_type != 0);

        root.mkdirat("sub", 0o700).unwrap();
        let sub = root.open_child_dir("sub").unwrap();
        let sub_dup = sub.dup().unwrap();
        assert_eq!(
            sub.fstat().unwrap().identity(),
            sub_dup.fstat().unwrap().identity()
        );

        let fd = sub
            .openat(
                "item.tmp",
                UnixOpenFlags::RDWR
                    | UnixOpenFlags::CREATE
                    | UnixOpenFlags::EXCL
                    | UnixOpenFlags::NOFOLLOW
                    | UnixOpenFlags::CLOEXEC,
                0o600,
            )
            .unwrap();
        let mut file = File::from(fd);
        file.write_all(b"descriptor-payload").unwrap();
        fchmod_fd(&file, 0o444).unwrap();
        let fstat = fstat_fd(&file).unwrap();
        assert!(fstat.is_file);
        assert_eq!(fstat.perm_bits(), 0o444);
        assert_eq!(fstat.size, 18);
        set_cloexec_fd(&file, false).unwrap();
        set_cloexec_fd(&file, true).unwrap();
        fsync_fd(&file).unwrap();

        sub.flock(UnixLockMode::ExclusiveNonBlocking).unwrap();
        sub.flock(UnixLockMode::Unlock).unwrap();

        sub.renameat_noreplace("item.tmp", &sub, "final.bin")
            .unwrap();
        sub.fsync().unwrap();
        let stat = sub.statat_nofollow("final.bin").unwrap();
        assert_eq!(stat.identity(), fstat.identity());

        let mut seen = Vec::new();
        sub.for_each_entry(
            |e| e.to_string(),
            |name| {
                seen.push(name.to_str().unwrap().to_owned());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(seen, vec!["final.bin"]);

        #[cfg(target_os = "linux")]
        {
            let mut raw_seen = Vec::new();
            scan_dir_raw_cstr(
                &sub,
                |e| e.to_string(),
                |name| {
                    raw_seen.push(name.to_str().unwrap().to_owned());
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(raw_seen, vec!["final.bin"]);
        }

        symlink(
            tmp.path().join("sub/final.bin"),
            tmp.path().join("sub/link"),
        )
        .unwrap();
        let sym_err = sub
            .openat(
                "link",
                UnixOpenFlags::RDONLY | UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC,
                0,
            )
            .unwrap_err();
        assert!(is_symlink_loop(&sym_err));

        sub.unlinkat("link", false).unwrap();
        sub.unlinkat("final.bin", false).unwrap();
        drop(sub_dup);
        drop(sub);
        root.unlinkat("sub", true).unwrap();
    }
}
