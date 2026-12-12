//! Unix descriptor-anchored secure filesystem primitives (ADR-009 Domain 1).
//!
//! Exclusive owner of `rustix` inside `alfars-persistence`. Exposes zero
//! `rustix::*` types across crate boundaries while providing low-level
//! descriptor-anchored syscalls (`*_fd`, `*_cstr`), anti-TOCTOU directory chains
//! (`UnixDirectoryChain`), bound lock files (`UnixBoundLockFile`), and
//! crate-internal anchored directory operations (`UnixStableDirectory`).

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

fn stat_to_u64<T: TryInto<u64>>(value: T) -> u64 {
    value.try_into().unwrap_or(0)
}

fn stat_to_u32<T: TryInto<u32>>(value: T) -> u32 {
    value.try_into().unwrap_or(0)
}

fn stat_to_i64<T: TryInto<i64>>(value: T) -> i64 {
    value.try_into().unwrap_or(0)
}

fn stat_fs_type_to_u64<T>(value: T) -> u64
where
    T: Copy + TryInto<u64> + TryInto<i32>,
{
    value.try_into().unwrap_or_else(|_| {
        value
            .try_into()
            .map_or(0, |raw: i32| u64::from(raw.cast_unsigned()))
    })
}

/// Default upper bound (256 MiB) for [`UnixDirectoryChain::read_regular_file_verified_with_hook`]
/// to prevent unbounded heap allocation from unexpectedly large files.
const MAX_VERIFIED_REGULAR_FILE_BYTES: u64 = 256 * 1024 * 1024;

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

    #[inline]
    pub(crate) fn size_u64(&self) -> u64 {
        u64::try_from(self.size).unwrap_or(0)
    }

    #[inline]
    fn matches_file_snapshot(&self, other: &Self) -> bool {
        self.mode == other.mode
            && self.nlink == other.nlink
            && self.bound_identity() == other.bound_identity()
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

fn dir_open_flags() -> OFlags {
    OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC
}

fn mode_from_bits(bits: u32) -> Mode {
    Mode::from_bits_truncate(bits as rustix::fs::RawMode)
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

#[inline]
pub(crate) fn is_symlink_or_not_dir(error: &io::Error) -> bool {
    let raw = error.raw_os_error();
    raw == Some(rustix::io::Errno::LOOP.raw_os_error())
        || raw == Some(rustix::io::Errno::NOTDIR.raw_os_error())
}

#[inline]
pub(crate) fn is_lock_contended(error: &io::Error) -> bool {
    let raw = error.raw_os_error();
    error.kind() == io::ErrorKind::WouldBlock
        || raw == Some(rustix::io::Errno::WOULDBLOCK.raw_os_error())
        || raw == Some(rustix::io::Errno::AGAIN.raw_os_error())
        || raw == Some(rustix::io::Errno::ACCESS.raw_os_error())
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

/// Internal helper opening a path relative to CWD with `O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`.
pub(crate) fn open_path_nofollow(path: &Path) -> io::Result<OwnedFd> {
    rustix::fs::open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(io::Error::from)
}

/// Internal helper opening/creating a regular append-only log file relative to CWD without
/// following symlinks or blocking on FIFOs (`O_WRONLY | O_APPEND | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`).
pub(crate) fn open_path_append_nofollow(path: &Path, mode: u32) -> io::Result<OwnedFd> {
    rustix::fs::open(
        path,
        OFlags::WRONLY
            | OFlags::APPEND
            | OFlags::CREATE
            | OFlags::NOFOLLOW
            | OFlags::NONBLOCK
            | OFlags::CLOEXEC,
        mode_from_bits(mode),
    )
    .map_err(io::Error::from)
}

/// Internal helper stating a path relative to CWD without following a terminal symlink.
pub(crate) fn stat_path_nofollow(path: &Path) -> io::Result<UnixStat> {
    rustix::fs::statat(rustix::fs::CWD, path, AtFlags::SYMLINK_NOFOLLOW)
        .map(|stat| UnixStat::from_stat(&stat))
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
        fs_type: stat_fs_type_to_u64(stats.f_type),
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

/// Validates that `name` is a single literal UTF-8 path component (no slashes,
/// NUL bytes, empty string, `.`, or `..`).
pub(crate) fn validate_single_component(name: &str) -> Result<(), PersistenceError> {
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

/// Verifies that `fd` resides on a local durable filesystem (rejecting remote,
/// distributed cluster, userspace, overlay, and kernel pseudo filesystems on Linux)
/// and that `fsync(fd)` succeeds.
pub fn validate_local_filesystem<Fd: AsFd>(fd: Fd) -> Result<(), PersistenceError> {
    #[cfg(target_os = "linux")]
    {
        let stats = fstatfs_fd(&fd).map_err(|error| {
            PersistenceError::UnsupportedFilesystem(format!("fstatfs failed: {error}"))
        })?;
        // Linux magic constants for remote, cluster, userspace, overlay, and virtual/pseudo filesystems.
        const REJECTED_MAGIC: [u64; 19] = [
            0x0000_6969, // NFS (NFS_SUPER_MAGIC)
            0x0000_517b, // SMB (SMB_SUPER_MAGIC)
            0xff53_4d42, // CIFS (CIFS_SUPER_MAGIC)
            0xfe53_4d42, // SMB2 / SMB3 (SMB2_SUPER_MAGIC)
            0x6e66_7364, // NFSD (NFSD_MAGIC)
            0x00c3_6400, // CephFS (CEPH_SUPER_MAGIC)
            0x4750_4653, // IBM GPFS / Spectrum Scale
            0x0bd0_0bd0, // Lustre (LL_SUPER_MAGIC)
            0xaad7_aaea, // PanFS (PANFS_SUPER_MAGIC)
            0xbeef_dead, // StorNext / SNFS cluster sentinel
            0x6573_5546, // FUSE (incl. sshfs, glusterfs)
            0x794c_7630, // overlayfs
            0x0000_9fa0, // proc
            0x6265_6572, // sysfs
            0x0000_1cd1, // devpts
            0x7363_6673, // securityfs
            0x6462_6720, // debugfs
            0x0027_e0eb, // cgroup
            0x6367_7270, // cgroup2
        ];
        if REJECTED_MAGIC.contains(&stats.fs_type) {
            return Err(PersistenceError::UnsupportedFilesystem(format!(
                "filesystem magic 0x{:x} is not an admitted local durable filesystem",
                stats.fs_type
            )));
        }
    }
    fsync_fd(&fd).map_err(|error| {
        PersistenceError::UnsupportedFilesystem(format!("directory fsync probe failed: {error}"))
    })
}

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

fn map_dir_open_err(label: &str, error: io::Error) -> PersistenceError {
    if is_symlink_or_not_dir(&error) {
        PersistenceError::Integrity(format!(
            "{label} rejected symlink or non-directory: {error}"
        ))
    } else if error.kind() == io::ErrorKind::NotFound {
        PersistenceError::NotFound
    } else {
        PersistenceError::Io(format!("{label} failed: {error}"))
    }
}

/// Crate-internal descriptor-anchored Unix directory handle immune to post-open
/// ancestor rename or symlink substitution.
pub(crate) struct UnixStableDirectory {
    fd: OwnedFd,
    dev: u64,
}

impl UnixStableDirectory {
    /// Opens an absolute, lexically normalized directory by anchoring at `/`
    /// and descending each component with `openat(DIR_NOFOLLOW)`, enforcing
    /// local durable filesystem admission.
    pub(crate) fn open(path: &Path) -> Result<Self, PersistenceError> {
        validate_normalized_absolute_path(path)?;
        let mut current = open_dir_nofollow("/")
            .map_err(|error| PersistenceError::Io(format!("open '/' anchor failed: {error}")))?;
        for component in path.components() {
            match component {
                Component::RootDir => {}
                Component::Normal(name) => {
                    current = openat_fd(&current, name, UnixOpenFlags::DIR_NOFOLLOW, 0)
                        .map_err(|error| map_dir_open_err("directory traversal", error))?;
                }
                _ => {
                    return Err(PersistenceError::InvalidConfig(
                        "directory path is not lexically normalized".into(),
                    ));
                }
            }
        }
        let stat = fstat_fd(&current)
            .map_err(|error| PersistenceError::Io(format!("directory fstat failed: {error}")))?;
        if !stat.is_dir {
            return Err(PersistenceError::Integrity(
                "anchored descriptor is not a directory".into(),
            ));
        }
        validate_local_filesystem(&current)?;
        Ok(Self {
            fd: current,
            dev: stat.dev,
        })
    }

    pub(crate) fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    /// Opens an existing single-component child directory without following symlinks,
    /// enforcing same-device (`st_dev`) continuity.
    pub(crate) fn open_child_dir(&self, name: &str) -> Result<Self, PersistenceError> {
        validate_single_component(name)?;
        let child_fd = openat_fd(&self.fd, name, UnixOpenFlags::DIR_NOFOLLOW, 0)
            .map_err(|error| map_dir_open_err(&format!("open child directory {name:?}"), error))?;
        let stat = fstat_fd(&child_fd).map_err(|error| {
            PersistenceError::Io(format!("child directory fstat failed: {error}"))
        })?;
        if !stat.is_dir {
            return Err(PersistenceError::Integrity(format!(
                "child {name:?} is not a directory"
            )));
        }
        if stat.dev != self.dev {
            return Err(PersistenceError::Integrity(format!(
                "child directory {name:?} crossed filesystem device boundary"
            )));
        }
        Ok(Self {
            fd: child_fd,
            dev: stat.dev,
        })
    }

    /// Creates a private (`0o700`) child directory, fsyncs this parent, opens it
    /// no-follow, and validates exact mode and owner.
    pub(crate) fn create_dir_private(&self, name: &str) -> Result<Self, PersistenceError> {
        validate_single_component(name)?;
        mkdirat_fd(&self.fd, name, 0o700).map_err(|error| {
            if error.kind() == io::ErrorKind::AlreadyExists {
                PersistenceError::AlreadyExists(format!("directory {name:?} already exists"))
            } else {
                PersistenceError::Io(format!("mkdirat {name:?} failed: {error}"))
            }
        })?;
        self.sync_all()?;
        let child = self.open_child_dir(name)?;
        let stat = fstat_fd(&child.fd).map_err(|error| {
            PersistenceError::Io(format!("private directory fstat failed: {error}"))
        })?;
        if stat.perm_bits() != 0o700 || stat.uid != current_euid() {
            return Err(PersistenceError::Integrity(format!(
                "private directory {name:?} has unexpected mode or owner"
            )));
        }
        Ok(child)
    }

    /// Stats a single-component child without following symlinks (`AT_SYMLINK_NOFOLLOW`).
    pub(crate) fn stat_nofollow(&self, name: &str) -> Result<UnixStat, PersistenceError> {
        validate_single_component(name)?;
        statat_nofollow_fd(&self.fd, name).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                PersistenceError::NotFound
            } else {
                PersistenceError::Io(format!("statat {name:?} failed: {error}"))
            }
        })
    }

    /// Opens an existing single-component regular file without following symlinks,
    /// asserting `RegularFile`, `nlink == 1`, and optional `st_size <= max_bytes`.
    pub(crate) fn open_regular_nofollow(
        &self,
        name: &str,
        max_bytes: Option<u64>,
    ) -> Result<File, PersistenceError> {
        validate_single_component(name)?;
        let fd = openat_fd(
            &self.fd,
            name,
            UnixOpenFlags::RDONLY
                | UnixOpenFlags::NOFOLLOW
                | UnixOpenFlags::NONBLOCK
                | UnixOpenFlags::CLOEXEC,
            0,
        )
        .map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                PersistenceError::NotFound
            } else if is_symlink_loop(&error) {
                PersistenceError::Integrity(format!("regular file {name:?} is a symlink"))
            } else {
                PersistenceError::Io(format!("open_regular_nofollow {name:?} failed: {error}"))
            }
        })?;
        let stat = fstat_fd(&fd)
            .map_err(|error| PersistenceError::Io(format!("fstat {name:?} failed: {error}")))?;
        if !stat.is_file {
            return Err(PersistenceError::Integrity(format!(
                "entry {name:?} is not a regular file"
            )));
        }
        if stat.nlink != 1 {
            return Err(PersistenceError::Integrity(format!(
                "regular file {name:?} must have link count 1 (observed {})",
                stat.nlink
            )));
        }
        let size = u64::try_from(stat.size).map_err(|_| {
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

    /// Exclusively creates a new regular file (`O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC`).
    pub(crate) fn create_exclusive_temp(
        &self,
        name: &str,
        mode: u32,
    ) -> Result<File, PersistenceError> {
        validate_single_component(name)?;
        let fd = openat_fd(
            &self.fd,
            name,
            UnixOpenFlags::RDWR
                | UnixOpenFlags::CREATE
                | UnixOpenFlags::EXCL
                | UnixOpenFlags::NOFOLLOW
                | UnixOpenFlags::CLOEXEC,
            mode,
        )
        .map_err(|error| {
            if error.kind() == io::ErrorKind::AlreadyExists {
                PersistenceError::AlreadyExists(format!("temp entry {name:?} already exists"))
            } else {
                PersistenceError::Io(format!("create_exclusive_temp {name:?} failed: {error}"))
            }
        })?;
        Ok(File::from(fd))
    }

    /// Atomically moves `src` from this directory to `dst` in `dst_dir` (`RENAME_NOREPLACE`).
    pub(crate) fn rename_no_replace_at(
        &self,
        src: &str,
        dst_dir: &Self,
        dst: &str,
    ) -> Result<(), PersistenceError> {
        validate_single_component(src)?;
        validate_single_component(dst)?;
        renameat_noreplace_fd(&self.fd, src, &dst_dir.fd, dst).map_err(|error| {
            if error.kind() == io::ErrorKind::AlreadyExists {
                PersistenceError::AlreadyExists(format!("destination {dst:?} already exists"))
            } else {
                PersistenceError::Io(format!(
                    "rename_no_replace_at {src:?} -> {dst:?} failed: {error}"
                ))
            }
        })
    }

    /// Atomically moves `src` from this directory to `dst` in `dst_dir`, replacing if present.
    pub(crate) fn rename_replace_at(
        &self,
        src: &str,
        dst_dir: &Self,
        dst: &str,
    ) -> Result<(), PersistenceError> {
        validate_single_component(src)?;
        validate_single_component(dst)?;
        renameat_fd(&self.fd, src, &dst_dir.fd, dst).map_err(|error| {
            PersistenceError::Io(format!(
                "rename_replace_at {src:?} -> {dst:?} failed: {error}"
            ))
        })
    }

    /// Unlinks a single-component child file or empty directory without following symlinks.
    pub(crate) fn unlink_at(&self, name: &str, remove_dir: bool) -> Result<(), PersistenceError> {
        validate_single_component(name)?;
        unlinkat_fd(&self.fd, name, remove_dir).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                PersistenceError::NotFound
            } else {
                PersistenceError::Io(format!("unlink_at {name:?} failed: {error}"))
            }
        })
    }

    /// Enumerates all UTF-8 child entry names (excluding `.` and `..`) in deterministic
    /// sorted order using a fresh cursor descriptor.
    pub(crate) fn read_dir_entries(&self) -> Result<Vec<String>, PersistenceError> {
        let mut entries = Vec::new();
        for_each_dir_entry_fd(
            &self.fd,
            |error| PersistenceError::Io(format!("directory entry read failed: {error}")),
            |raw| {
                let name = raw.to_str().map_err(|_| {
                    PersistenceError::Integrity("directory contains non-UTF-8 entry name".into())
                })?;
                entries.push(name.to_owned());
                Ok(())
            },
        )?;
        entries.sort_unstable();
        Ok(entries)
    }

    /// Counts directory entries directly on the held descriptor without UTF-8 decoding.
    pub(crate) fn entry_count(&self) -> Result<usize, PersistenceError> {
        let mut count = 0usize;
        for_each_dir_entry_fd(
            &self.fd,
            |error| PersistenceError::Io(format!("directory entry read failed: {error}")),
            |_raw| {
                count = count.saturating_add(1);
                Ok(())
            },
        )?;
        Ok(count)
    }

    /// Flushes directory metadata to durable storage (`fsync`).
    pub(crate) fn sync_all(&self) -> Result<(), PersistenceError> {
        fsync_fd(&self.fd)
            .map_err(|error| PersistenceError::Io(format!("directory fsync failed: {error}")))
    }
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
        let observed = fstat_fd(directory)
            .map_err(|error| PersistenceError::Io(format!("fstat retained directory: {error}")))?;
        if !observed.is_dir || observed.identity() != *expected {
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
        let rebound = statat_nofollow_fd(parent, name).map_err(|error| {
            PersistenceError::Io(format!("revalidate directory binding: {error}"))
        })?;
        if !rebound.is_dir || rebound.identity() != *expected_child {
            return Err(PersistenceError::Integrity(
                "directory binding changed or became a symlink while being read".into(),
            ));
        }
    }
    Ok(())
}

fn descend_dir_chain(
    directories: &mut Vec<OwnedFd>,
    identities: &mut Vec<(u64, u64)>,
    bindings: &mut Vec<OsString>,
    components: impl IntoIterator<Item = OsString>,
) -> Result<(), PersistenceError> {
    for name in components {
        let parent = directories
            .last()
            .ok_or_else(|| PersistenceError::Internal("directory chain anchor missing".into()))?;
        let next = openat_fd(parent, &name, UnixOpenFlags::DIR_NOFOLLOW, 0)
            .map_err(|error| map_dir_open_err("open directory component", error))?;
        let stat = fstat_fd(&next)
            .map_err(|error| PersistenceError::Io(format!("fstat directory component: {error}")))?;
        if !stat.is_dir {
            return Err(PersistenceError::Integrity(
                "path has a non-directory component".into(),
            ));
        }
        bindings.push(name);
        identities.push(stat.identity());
        directories.push(next);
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
        let anchor = open_dir_nofollow("/")
            .map_err(|error| PersistenceError::Io(format!("open filesystem anchor: {error}")))?;
        let anchor_stat = fstat_fd(&anchor)
            .map_err(|error| PersistenceError::Io(format!("fstat filesystem anchor: {error}")))?;
        if !anchor_stat.is_dir {
            return Err(PersistenceError::Integrity(
                "filesystem anchor is not a directory".into(),
            ));
        }
        let mut chain = Self {
            directories: vec![anchor],
            identities: vec![anchor_stat.identity()],
            bindings: Vec::new(),
        };
        let components = root.components().filter_map(|component| match component {
            Component::Normal(name) => Some(name.to_os_string()),
            _ => None,
        });
        descend_dir_chain(
            &mut chain.directories,
            &mut chain.identities,
            &mut chain.bindings,
            components,
        )?;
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
        let scan_fd =
            openat_fd(self.root_fd()?, ".", UnixOpenFlags::DIR_NOFOLLOW, 0).map_err(|error| {
                PersistenceError::Io(format!("open directory inventory descriptor: {error}"))
            })?;
        let scan_stat = fstat_fd(&scan_fd).map_err(|error| {
            PersistenceError::Io(format!("fstat directory inventory descriptor: {error}"))
        })?;
        if scan_stat.identity() != self.root_identity()? {
            return Err(PersistenceError::Integrity(
                "inventory descriptor differs from the retained root".into(),
            ));
        }
        let mut names = Vec::new();
        for_each_dir_entry_fd(
            &scan_fd,
            |error| PersistenceError::Io(format!("read directory entry: {error}")),
            |raw| {
                let name = raw.to_str().map_err(|_| {
                    PersistenceError::Integrity("directory has a non-UTF-8 filename".into())
                })?;
                names.push(name.to_owned());
                Ok(())
            },
        )?;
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
        self.read_regular_file_verified_bounded(
            relative_components,
            MAX_VERIFIED_REGULAR_FILE_BYTES,
            after_open,
        )
    }

    fn read_regular_file_verified_bounded<F>(
        &self,
        relative_components: &[&OsStr],
        max_bytes: u64,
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
        let root_copy = openat_fd(self.root_fd()?, ".", UnixOpenFlags::DIR_NOFOLLOW, 0)
            .map_err(|error| PersistenceError::Io(format!("duplicate root descriptor: {error}")))?;
        let root_stat = fstat_fd(&root_copy)
            .map_err(|error| PersistenceError::Io(format!("fstat duplicated root: {error}")))?;
        if root_stat.identity() != self.root_identity()? {
            return Err(PersistenceError::Integrity(
                "duplicated root identity differs".into(),
            ));
        }
        let mut directories = vec![root_copy];
        let mut identities = vec![root_stat.identity()];
        let mut bindings = Vec::with_capacity(relative_directories.len());
        descend_dir_chain(
            &mut directories,
            &mut identities,
            &mut bindings,
            relative_directories.iter().map(|name| name.to_os_string()),
        )?;

        let parent = directories.last().ok_or_else(|| {
            PersistenceError::Internal("relative parent descriptor missing".into())
        })?;
        let descriptor = openat_fd(
            parent,
            *file_name,
            UnixOpenFlags::RDONLY
                | UnixOpenFlags::NOFOLLOW
                | UnixOpenFlags::NONBLOCK
                | UnixOpenFlags::CLOEXEC,
            0,
        )
        .map_err(|error| {
            if is_symlink_loop(&error) {
                PersistenceError::Integrity("path uses a symlink instead of a direct file".into())
            } else if error.kind() == io::ErrorKind::NotFound {
                PersistenceError::NotFound
            } else {
                PersistenceError::Io(format!("open file relative to retained parent: {error}"))
            }
        })?;
        let before = fstat_fd(&descriptor)
            .map_err(|error| PersistenceError::Io(format!("fstat opened file: {error}")))?;
        if !before.is_file {
            return Err(PersistenceError::Integrity(
                "entry is not a direct regular file".into(),
            ));
        }
        if before.nlink != 1 {
            return Err(PersistenceError::Integrity(
                "entry is a hard-link alias instead of a unique file".into(),
            ));
        }
        let declared_size = u64::try_from(before.size)
            .map_err(|_| PersistenceError::Integrity("regular file has negative size".into()))?;
        if declared_size > max_bytes {
            return Err(PersistenceError::LimitExceeded(format!(
                "regular file size {declared_size} exceeds limit {max_bytes}"
            )));
        }
        let mut file = File::from(descriptor);
        after_open();
        self.revalidate()?;
        revalidate_directory_chain(&directories, &identities, &bindings)?;
        let read_cap = max_bytes.saturating_add(1);
        let mut bytes = Vec::new();
        (&mut file)
            .take(read_cap)
            .read_to_end(&mut bytes)
            .map_err(|error| PersistenceError::Io(format!("read file: {error}")))?;
        if (bytes.len() as u64) > max_bytes {
            return Err(PersistenceError::LimitExceeded(format!(
                "regular file read exceeded limit {max_bytes}"
            )));
        }
        file.seek(SeekFrom::Start(0))
            .map_err(|error| PersistenceError::Io(format!("rewind file: {error}")))?;
        let mut repeated = Vec::new();
        (&mut file)
            .take(read_cap)
            .read_to_end(&mut repeated)
            .map_err(|error| PersistenceError::Io(format!("reread file: {error}")))?;
        if (repeated.len() as u64) > max_bytes {
            return Err(PersistenceError::LimitExceeded(format!(
                "regular file reread exceeded limit {max_bytes}"
            )));
        }

        let after = fstat_fd(&file)
            .map_err(|error| PersistenceError::Io(format!("fstat file after read: {error}")))?;
        if after.nlink != 1 {
            return Err(PersistenceError::Integrity(
                "file acquired a hard-link alias while being read".into(),
            ));
        }
        if !before.matches_file_snapshot(&after) || bytes != repeated {
            return Err(PersistenceError::Integrity(
                "file changed descriptor identity, metadata, or bytes while being read".into(),
            ));
        }
        let rebound = statat_nofollow_fd(parent, *file_name).map_err(|error| {
            PersistenceError::Io(format!("revalidate file final binding: {error}"))
        })?;
        if !rebound.is_file || rebound.nlink != 1 || !after.matches_file_snapshot(&rebound) {
            return Err(PersistenceError::Integrity(
                "file final binding changed, became an alias, or became a symlink while being read"
                    .into(),
            ));
        }
        revalidate_directory_chain(&directories, &identities, &bindings)?;
        self.revalidate()?;
        Ok(bytes)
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
        let parent_descriptor = open_dir_nofollow(parent_path).map_err(|error| {
            PersistenceError::Io(format!("open lock parent directory: {error}"))
        })?;
        let parent = File::from(parent_descriptor);
        let descriptor = openat_fd(
            &parent,
            filename,
            UnixOpenFlags::RDWR
                | UnixOpenFlags::CREATE
                | UnixOpenFlags::NOFOLLOW
                | UnixOpenFlags::CLOEXEC,
            0o600,
        )
        .map_err(|error| {
            if is_symlink_loop(&error) {
                PersistenceError::Integrity(format!(
                    "lock file aliases a symlink: {}",
                    path.display()
                ))
            } else {
                PersistenceError::Io(format!("open lock file: {error}"))
            }
        })?;
        let file = File::from(descriptor);
        flock_fd(&file, UnixLockMode::ExclusiveNonBlocking).map_err(|error| {
            if is_lock_contended(&error) {
                PersistenceError::Busy("file lock is already held by another owner".into())
            } else {
                PersistenceError::Io(format!("flock acquisition failed: {error}"))
            }
        })?;
        let mut lock = Self {
            path: path.to_path_buf(),
            parent,
            file,
            released: false,
        };
        if let Err(error) = lock.verify_binding() {
            let _ = flock_fd(&lock.file, UnixLockMode::Unlock);
            lock.released = true;
            return Err(error);
        }
        Ok(lock)
    }

    fn verify_binding(&self) -> Result<(), PersistenceError> {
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
        let relative_meta = statat_nofollow_fd(&self.parent, filename)
            .map_err(|error| PersistenceError::Io(format!("stat lock relative path: {error}")))?;
        let path_meta = std::fs::symlink_metadata(&self.path)
            .map_err(|error| PersistenceError::Io(format!("stat lock path: {error}")))?;
        if !descriptor_meta.is_file()
            || !path_meta.is_file()
            || path_meta.file_type().is_symlink()
            || !relative_meta.is_file
            || descriptor_meta.nlink() != 1
            || path_meta.nlink() != 1
            || relative_meta.nlink != 1
            || descriptor_meta.dev() != path_meta.dev()
            || descriptor_meta.ino() != path_meta.ino()
            || descriptor_meta.dev() != relative_meta.dev
            || descriptor_meta.ino() != relative_meta.ino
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
        let first_err = self
            .verify_binding()
            .map_err(|_| PersistenceError::Integrity("lock inode changed before release".into()))
            .and_then(|()| {
                self.parent.sync_all().map_err(|error| {
                    PersistenceError::Io(format!("fsync lock parent on release: {error}"))
                })
            })
            .err();
        let unlock_err = flock_fd(&self.file, UnixLockMode::Unlock)
            .map_err(|error| PersistenceError::Io(format!("flock unlock failed: {error}")))
            .err();
        self.released = true;
        if let Some(error) = first_err.or(unlock_err) {
            return Err(error);
        }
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
pub(crate) fn unlink_stale_entry_at_fd(
    dir_fd: BorrowedFd<'_>,
    name: &str,
    allow_symlink: bool,
) -> Result<bool, PersistenceError> {
    validate_single_component(name)?;
    let stat = match statat_nofollow_fd(dir_fd, name) {
        Ok(stat) => stat,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => {
            return Err(PersistenceError::Io(format!(
                "statat stale entry {name:?} failed: {error}"
            )));
        }
    };
    if stat.is_file {
        if stat.nlink != 1 {
            return Err(PersistenceError::Integrity(format!(
                "stale entry {name:?} is hard-linked to another inode name"
            )));
        }
    } else if stat.is_symlink {
        if !allow_symlink {
            return Err(PersistenceError::Integrity(format!(
                "stale entry {name:?} is a symlink"
            )));
        }
    } else {
        return Err(PersistenceError::Integrity(format!(
            "stale entry {name:?} has a foreign file type"
        )));
    }
    unlinkat_fd(dir_fd, name, false).map_err(|error| {
        PersistenceError::Io(format!("unlinkat stale entry {name:?} failed: {error}"))
    })?;
    Ok(true)
}

/// Opens (or creates) a single-component regular file for read/write without
/// following symlinks, verifying `RegularFile` and `nlink == 1`.
pub(crate) fn open_or_create_regular_nofollow(
    dir: &UnixStableDirectory,
    name: &str,
    mode: u32,
) -> Result<File, PersistenceError> {
    validate_single_component(name)?;
    let fd = openat_fd(
        dir.as_fd(),
        name,
        UnixOpenFlags::RDWR
            | UnixOpenFlags::CREATE
            | UnixOpenFlags::NOFOLLOW
            | UnixOpenFlags::CLOEXEC,
        mode,
    )
    .map_err(|error| {
        if is_symlink_loop(&error) {
            PersistenceError::Integrity(format!("target {name:?} is a symlink"))
        } else {
            PersistenceError::Io(format!(
                "open_or_create_regular_nofollow {name:?} failed: {error}"
            ))
        }
    })?;
    let stat = fstat_fd(&fd)
        .map_err(|error| PersistenceError::Io(format!("fstat {name:?} failed: {error}")))?;
    if !stat.is_file || stat.nlink != 1 {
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

        let sub = root.create_dir_private("private_sub").unwrap();
        let sub_meta = root.stat_nofollow("private_sub").unwrap();
        assert!(sub_meta.is_dir);
        assert_eq!(sub_meta.perm_bits(), 0o700);

        let mut f = sub.create_exclusive_temp("a.tmp", 0o600).unwrap();
        f.write_all(b"hello unix stable dir").unwrap();
        f.sync_all().unwrap();
        drop(f);

        assert!(matches!(
            sub.create_exclusive_temp("a.tmp", 0o600),
            Err(PersistenceError::AlreadyExists(_))
        ));

        sub.rename_no_replace_at("a.tmp", &sub, "final.bin")
            .unwrap();
        sub.sync_all().unwrap();
        let mut opened = sub.open_regular_nofollow("final.bin", Some(64)).unwrap();
        let mut content = Vec::new();
        opened.read_to_end(&mut content).unwrap();
        assert_eq!(content, b"hello unix stable dir");
        assert!(matches!(
            sub.open_regular_nofollow("final.bin", Some(5)),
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

        // Hard link rejected by nlink == 1 check.
        let sub_path = tmp.path().join("private_sub");
        std::fs::hard_link(sub_path.join("final.bin"), sub_path.join("alias.bin")).unwrap();
        assert!(matches!(
            sub.open_regular_nofollow("final.bin", Some(64)),
            Err(PersistenceError::Integrity(_))
        ));
        sub.unlink_at("alias.bin", false).unwrap();

        // Symlink rejected by open_regular_nofollow and open_child_dir.
        symlink(sub_path.join("final.bin"), sub_path.join("sym.bin")).unwrap();
        assert!(matches!(
            sub.open_regular_nofollow("sym.bin", Some(64)),
            Err(PersistenceError::Integrity(_))
        ));
        symlink(&sub_path, tmp.path().join("sym_dir")).unwrap();
        assert!(matches!(
            root.open_child_dir("sym_dir"),
            Err(PersistenceError::Integrity(_))
        ));
        assert!(matches!(
            UnixStableDirectory::open(&tmp.path().join("sym_dir")),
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
            .read_regular_file_verified_with_hook(
                &[OsStr::new("nested"), OsStr::new("source.txt")],
                || {},
            )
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
        let inherited_ofd_dup = dup_fd(&lock.file).unwrap();
        let moved_lock = tmp.path().join("moved.lock");
        std::fs::rename(&lock_path, &moved_lock).unwrap();
        std::fs::write(&lock_path, b"decoy\n").unwrap();
        let release_err = lock.release().unwrap_err();
        assert!(release_err.to_string().contains("inode changed"));
        // Even when release() returned Err on inode substitution and a dup of the
        // prior OFD is still open, flock(LOCK_UN) must have unlocked the inode.
        let reacquired = UnixBoundLockFile::acquire_exclusive_nonblocking(&moved_lock).unwrap();
        reacquired.release().unwrap();
        drop(inherited_ofd_dup);
    }

    #[test]
    fn low_level_descriptor_primitives_cover_full_lifecycle() {
        let tmp = tempfile::tempdir().unwrap();
        let root = open_dir_nofollow(tmp.path()).unwrap();
        let root_stat = fstat_fd(&root).unwrap();
        assert!(root_stat.is_dir);
        assert_eq!(root_stat.uid, current_euid());
        assert!(current_pid() > 0);
        assert!(unix_stat_size_bytes() > 0);
        assert!(unix_statfs_size_bytes() > 0);
        assert!(fstatfs_fd(&root).unwrap().fs_type != 0);

        mkdirat_fd(&root, "sub", 0o700).unwrap();
        let sub = openat_fd(&root, "sub", UnixOpenFlags::DIR_NOFOLLOW, 0).unwrap();
        let sub_dup = dup_fd(&sub).unwrap();
        assert_eq!(
            fstat_fd(&sub).unwrap().identity(),
            fstat_fd(&sub_dup).unwrap().identity()
        );

        let fd = openat_fd(
            &sub,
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

        flock_fd(&sub, UnixLockMode::ExclusiveNonBlocking).unwrap();
        flock_fd(&sub, UnixLockMode::Unlock).unwrap();

        renameat_noreplace_fd(&sub, "item.tmp", &sub, "final.bin").unwrap();
        fsync_fd(&sub).unwrap();
        let stat = statat_nofollow_fd(&sub, "final.bin").unwrap();
        assert_eq!(stat.identity(), fstat.identity());

        let mut seen = Vec::new();
        for_each_dir_entry_fd(
            &sub,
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
        let sym_err = openat_fd(
            &sub,
            "link",
            UnixOpenFlags::RDONLY | UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC,
            0,
        )
        .unwrap_err();
        assert!(is_symlink_loop(&sym_err));

        unlinkat_fd(&sub, "link", false).unwrap();
        unlinkat_fd(&sub, "final.bin", false).unwrap();
        drop(sub_dup);
        drop(sub);
        unlinkat_fd(&root, "sub", true).unwrap();
        validate_local_filesystem(&root).unwrap();
        #[cfg(target_os = "linux")]
        {
            if let Ok(proc_fd) = open_dir_nofollow("/proc") {
                assert!(matches!(
                    validate_local_filesystem(&proc_fd),
                    Err(PersistenceError::UnsupportedFilesystem(_))
                ));
            }
        }
    }

    #[test]
    fn nonblock_open_rejects_fifo_immediately_and_verified_read_is_bounded() {
        let tmp = tempfile::tempdir().unwrap();
        let fifo_path = tmp.path().join("hang.fifo");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .unwrap();
        assert!(status.success(), "mkfifo failed");

        // Opening a FIFO without a writer must return immediately with O_NONBLOCK
        // and fail the regular-file check instead of blocking indefinitely.
        let root = UnixStableDirectory::open(tmp.path()).unwrap();
        assert!(matches!(
            root.open_regular_nofollow("hang.fifo", Some(1024)),
            Err(PersistenceError::Integrity(_))
        ));

        let fd = open_path_nofollow(&fifo_path).unwrap();
        assert!(!fstat_fd(&fd).unwrap().is_file);
        drop(fd);

        let chain = UnixDirectoryChain::open(tmp.path()).unwrap();
        assert!(matches!(
            chain.read_regular_file_verified_with_hook(&[OsStr::new("hang.fifo")], || {}),
            Err(PersistenceError::Integrity(_))
        ));

        // Bounded read ceiling rejects oversized regular files cleanly.
        let big_path = tmp.path().join("big.bin");
        std::fs::write(&big_path, vec![b'x'; 64]).unwrap();
        assert!(matches!(
            chain.read_regular_file_verified_bounded(&[OsStr::new("big.bin")], 16, || {}),
            Err(PersistenceError::LimitExceeded(_))
        ));
        assert_eq!(
            chain
                .read_regular_file_verified_bounded(&[OsStr::new("big.bin")], 64, || {})
                .unwrap()
                .len(),
            64
        );

        // Zero-extension of signed 32-bit filesystem magic preserves exact 32-bit constant.
        let cifs_signed = 0xff53_4d42_u32 as i32;
        assert_eq!(stat_fs_type_to_u64(cifs_signed), 0x0000_0000_ff53_4d42_u64);
        assert_eq!(stat_fs_type_to_u64(0x0000_6969_i64), 0x0000_6969_u64);
    }
}
