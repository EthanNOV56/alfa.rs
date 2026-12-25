//! Bounded, symlink-refusing regular-file readers and `O_EXCL` atomic temp-file
//! publication helpers for L1 `alfars-data`
//! (ADR-024 Stage 1 & 3a; preserves `alfars-data ⊥ alfars-persistence` sibling independence).

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::DataError;

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn fs_read_error(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: reason.into(),
    }
}

/// Read a regular file at `path` without following a trailing symlink (`O_NOFOLLOW` on Unix;
/// `FollowSymlinks::No` via `cap-std`/`cap-fs-ext` on Windows), failing closed if the file
/// is not a regular file or exceeds `max_bytes`. Returns `Ok(None)` strictly when the file
/// does not exist (`ENOENT` / `ErrorKind::NotFound`).
#[cfg(not(windows))]
pub(crate) fn read_regular_nofollow_opt(
    path: &Path,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, DataError> {
    use rustix::fs::{FileType, Mode, OFlags, fstat, openat};
    use rustix::io::Errno;

    let fd = match openat(
        rustix::fs::CWD,
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    ) {
        Ok(fd) => fd,
        Err(Errno::NOENT) => return Ok(None),
        Err(error) => {
            return Err(fs_read_error(format!(
                "open {} failed: {error}",
                path.display()
            )));
        }
    };
    let stat = fstat(&fd)
        .map_err(|error| fs_read_error(format!("stat {} failed: {error}", path.display())))?;
    if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
        return Err(fs_read_error(format!(
            "{} must be a regular file",
            path.display()
        )));
    }
    let stat_len = usize::try_from(stat.st_size)
        .map_err(|_| fs_read_error(format!("{} size exceeds usize", path.display())))?;
    if stat_len > max_bytes {
        return Err(DataError::ResourceLimit {
            detail: format!(
                "{} needs {stat_len} bytes above its {max_bytes}-byte read cap",
                path.display()
            ),
        });
    }
    let file = File::from(fd);
    let cap_plus_one = (max_bytes as u64).saturating_add(1);
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(stat_len)
        .map_err(|_| DataError::ResourceLimit {
            detail: format!("allocation failed for {stat_len} bytes"),
        })?;
    file.take(cap_plus_one)
        .read_to_end(&mut bytes)
        .map_err(|error| fs_read_error(format!("read {} failed: {error}", path.display())))?;
    if bytes.len() > max_bytes {
        return Err(DataError::ResourceLimit {
            detail: format!(
                "{} exceeded its {max_bytes}-byte read cap during read",
                path.display()
            ),
        });
    }
    Ok(Some(bytes))
}

/// Read a regular file at `path` without following a trailing symlink (`FollowSymlinks::No`
/// via `cap-std`/`cap-fs-ext`), failing closed if not a regular file or exceeding `max_bytes`.
/// Returns `Ok(None)` strictly when the parent directory or file does not exist (`NotFound`).
#[cfg(windows)]
pub(crate) fn read_regular_nofollow_opt(
    path: &Path,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, DataError> {
    use cap_fs_ext::{FollowSymlinks, OpenOptionsFollowExt as _};
    use cap_std::{
        ambient_authority,
        fs::{Dir, OpenOptions as CapOpenOptions},
    };
    use std::io::ErrorKind;
    use std::path::Component;

    let Some(Component::Normal(file_name)) = path.components().next_back() else {
        return Err(fs_read_error(format!(
            "{} must end in a normal file name",
            path.display()
        )));
    };
    let name = file_name
        .to_str()
        .ok_or_else(|| fs_read_error("non-UTF-8 file name"))?;
    if name.contains(':') {
        return Err(fs_read_error(
            "file name must not reference a Windows alternate data stream",
        ));
    }
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let dir = match Dir::open_ambient_dir(parent, ambient_authority()) {
        Ok(dir) => dir,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(fs_read_error(format!(
                "parent open {} failed: {error}",
                parent.display()
            )));
        }
    };
    let mut options = CapOpenOptions::new();
    options.read(true).follow(FollowSymlinks::No);
    let file = match dir.open_with(name, &options) {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(fs_read_error(format!(
                "open {} failed: {error}",
                path.display()
            )));
        }
    };
    let meta = file
        .metadata()
        .map_err(|error| fs_read_error(format!("stat {} failed: {error}", path.display())))?;
    if !meta.is_file() {
        return Err(fs_read_error(format!(
            "{} must be a regular file",
            path.display()
        )));
    }
    let stat_len = usize::try_from(meta.len())
        .map_err(|_| fs_read_error(format!("{} size exceeds usize", path.display())))?;
    if stat_len > max_bytes {
        return Err(DataError::ResourceLimit {
            detail: format!(
                "{} needs {stat_len} bytes above its {max_bytes}-byte read cap",
                path.display()
            ),
        });
    }
    let cap_plus_one = (max_bytes as u64).saturating_add(1);
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(stat_len)
        .map_err(|_| DataError::ResourceLimit {
            detail: format!("allocation failed for {stat_len} bytes"),
        })?;
    file.take(cap_plus_one)
        .read_to_end(&mut bytes)
        .map_err(|error| fs_read_error(format!("read {} failed: {error}", path.display())))?;
    if bytes.len() > max_bytes {
        return Err(DataError::ResourceLimit {
            detail: format!(
                "{} exceeded its {max_bytes}-byte read cap during read",
                path.display()
            ),
        });
    }
    Ok(Some(bytes))
}

/// Open an existing regular file at `path` for streaming reads without following a trailing
/// symlink (`O_NOFOLLOW | O_NONBLOCK` on Unix; `FollowSymlinks::No` on Windows), failing closed
/// if missing, non-regular, or a symlink.
#[cfg(not(windows))]
pub(crate) fn open_regular_nofollow(path: &Path) -> Result<File, DataError> {
    use rustix::fs::{FileType, Mode, OFlags, fstat, openat};

    let fd = openat(
        rustix::fs::CWD,
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|error| fs_read_error(format!("open {} failed: {error}", path.display())))?;
    let stat = fstat(&fd)
        .map_err(|error| fs_read_error(format!("stat {} failed: {error}", path.display())))?;
    if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
        return Err(fs_read_error(format!(
            "{} must be a regular file",
            path.display()
        )));
    }
    Ok(File::from(fd))
}

/// Open an existing regular file at `path` for streaming reads without following a trailing
/// symlink (`FollowSymlinks::No` via `cap-std`/`cap-fs-ext`), failing closed if missing or non-regular.
#[cfg(windows)]
pub(crate) fn open_regular_nofollow(path: &Path) -> Result<File, DataError> {
    use cap_fs_ext::{FollowSymlinks, OpenOptionsFollowExt as _};
    use cap_std::{
        ambient_authority,
        fs::{Dir, OpenOptions as CapOpenOptions},
    };
    use std::path::Component;

    let Some(Component::Normal(file_name)) = path.components().next_back() else {
        return Err(fs_read_error(format!(
            "{} must end in a normal file name",
            path.display()
        )));
    };
    let name = file_name
        .to_str()
        .ok_or_else(|| fs_read_error("non-UTF-8 file name"))?;
    if name.contains(':') {
        return Err(fs_read_error(
            "file name must not reference a Windows alternate data stream",
        ));
    }
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let dir = Dir::open_ambient_dir(parent, ambient_authority()).map_err(|error| {
        fs_read_error(format!("parent open {} failed: {error}", parent.display()))
    })?;
    let mut options = CapOpenOptions::new();
    options.read(true).follow(FollowSymlinks::No);
    let file = dir
        .open_with(name, &options)
        .map_err(|error| fs_read_error(format!("open {} failed: {error}", path.display())))?;
    let meta = file
        .metadata()
        .map_err(|error| fs_read_error(format!("stat {} failed: {error}", path.display())))?;
    if !meta.is_file() {
        return Err(fs_read_error(format!(
            "{} must be a regular file",
            path.display()
        )));
    }
    Ok(file.into_std())
}

/// Read an existing regular file at `path` without following a trailing symlink, failing closed
/// if missing, non-regular, symlink, or exceeding `max_bytes`.
pub(crate) fn read_regular_nofollow(path: &Path, max_bytes: usize) -> Result<Vec<u8>, DataError> {
    read_regular_nofollow_opt(path, max_bytes)?
        .ok_or_else(|| fs_read_error(format!("open {} failed: file not found", path.display())))
}

/// Read an existing regular UTF-8 text file without following a trailing symlink, capped at
/// `max_bytes`.
pub(crate) fn read_regular_nofollow_string(
    path: &Path,
    max_bytes: usize,
) -> Result<String, DataError> {
    let bytes = read_regular_nofollow(path, max_bytes)?;
    String::from_utf8(bytes)
        .map_err(|error| fs_read_error(format!("{} is not valid UTF-8: {error}", path.display())))
}

/// Read an optional regular UTF-8 text file without following a trailing symlink, capped at
/// `max_bytes`. Returns `Ok(None)` strictly when the file does not exist.
pub(crate) fn read_regular_nofollow_string_opt(
    path: &Path,
    max_bytes: usize,
) -> Result<Option<String>, DataError> {
    let Some(bytes) = read_regular_nofollow_opt(path, max_bytes)? else {
        return Ok(None);
    };
    let text = String::from_utf8(bytes).map_err(|error| {
        fs_read_error(format!("{} is not valid UTF-8: {error}", path.display()))
    })?;
    Ok(Some(text))
}

/// Build a process- and thread-unique temporary path under `parent` using `(pid, atomic seq)`.
pub(crate) fn unique_temp_path(parent: &Path, stem: &str) -> PathBuf {
    let pid = std::process::id();
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(".{stem}.tmp.{pid}.{seq}"))
}

/// RAII cleanup guard for an exclusively created temporary file; deletes the file on drop
/// unless [`Self::persist`] succeeds.
pub(crate) struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn persist(mut self, target: &Path, stage: &str) -> Result<(), DataError> {
        std::fs::rename(&self.path, target).map_err(|error| DataError::Storage {
            stage: stage.to_string(),
            reason: format!(
                "atomic rename {} -> {} failed: {error}",
                self.path.display(),
                target.display()
            ),
        })?;
        self.armed = false;
        // Best-effort parent directory fsync for crash durability after atomic rename.
        let parent = match target.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
        Ok(())
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Create a brand-new exclusive (`O_EXCL` / `create_new(true)`) temporary file under `parent`
/// with a `(pid, AtomicU64)` suffix and an RAII cleanup guard.
pub(crate) fn create_exclusive_temp(
    parent: &Path,
    stem: &str,
    stage: &str,
) -> Result<(File, TempFileGuard), DataError> {
    #[cfg(unix)]
    use std::os::unix::fs::OpenOptionsExt;

    for _ in 0..16 {
        let tmp = unique_temp_path(parent, stem);
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        opts.mode(0o600);
        match opts.open(&tmp) {
            Ok(file) => return Ok((file, TempFileGuard::new(tmp))),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(DataError::Storage {
                    stage: stage.to_string(),
                    reason: format!("failed to create temp file {}: {error}", tmp.display()),
                });
            }
        }
    }
    Err(DataError::Storage {
        stage: stage.to_string(),
        reason: format!(
            "exhausted unique temp file candidates under {} for {stem}",
            parent.display()
        ),
    })
}

/// Atomically publish `bytes` to `target` via an `O_EXCL` temp file, `sync_all()`,
/// RAII error cleanup, and `std::fs::rename`.
pub(crate) fn write_bytes_atomic(
    target: &Path,
    stem: &str,
    bytes: &[u8],
    stage: &str,
) -> Result<(), DataError> {
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    std::fs::create_dir_all(parent).map_err(|error| DataError::Storage {
        stage: stage.to_string(),
        reason: format!("failed to create directory {}: {error}", parent.display()),
    })?;
    let (mut file, guard) = create_exclusive_temp(parent, stem, stage)?;
    file.write_all(bytes).map_err(|error| DataError::Storage {
        stage: stage.to_string(),
        reason: format!(
            "failed to write temp file {}: {error}",
            guard.path().display()
        ),
    })?;
    file.sync_all().map_err(|error| DataError::Storage {
        stage: stage.to_string(),
        reason: format!(
            "failed to sync temp file {}: {error}",
            guard.path().display()
        ),
    })?;
    drop(file);
    guard.persist(target, stage)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_regular_nofollow_enforces_cap_and_missing_semantics() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("absent.toml");
        assert!(read_regular_nofollow_opt(&missing, 64).unwrap().is_none());
        assert!(read_regular_nofollow(&missing, 64).is_err());

        let file = dir.path().join("sample.txt");
        write_bytes_atomic(&file, "sample", b"hello world", "test").unwrap();
        assert_eq!(
            read_regular_nofollow_string(&file, 64).unwrap(),
            "hello world"
        );
        let err = read_regular_nofollow(&file, 4).unwrap_err();
        assert!(matches!(err, DataError::ResourceLimit { .. }));
    }

    #[cfg(unix)]
    #[test]
    fn read_regular_nofollow_rejects_symlinks_and_fifos_without_blocking() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real.txt");
        let link = dir.path().join("link.txt");
        write_bytes_atomic(&real, "real", b"secret", "test").unwrap();
        let mode = std::fs::metadata(&real).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "write_bytes_atomic must enforce 0o600 on Unix");

        std::os::unix::fs::symlink(&real, &link).unwrap();
        assert!(read_regular_nofollow(&link, 64).is_err());
        assert!(read_regular_nofollow_opt(&link, 64).is_err());

        // FIFO must fail immediately without hanging (O_NONBLOCK before fstat).
        let fifo = dir.path().join("test.fifo");
        assert!(
            std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        assert!(read_regular_nofollow_opt(&fifo, 64).is_err());
        assert!(read_regular_nofollow(&fifo, 64).is_err());
    }

    #[test]
    fn temp_guard_cleans_up_on_drop_and_persist_atomically_replaces() {
        let dir = tempfile::tempdir().unwrap();
        let leaked_path = {
            let (_file, guard) = create_exclusive_temp(dir.path(), "drop_test", "test").unwrap();
            let path = guard.path().to_path_buf();
            assert!(path.exists());
            path
        };
        assert!(!leaked_path.exists());

        let target = dir.path().join("out.bin");
        write_bytes_atomic(&target, "out", b"v1", "test").unwrap();
        write_bytes_atomic(&target, "out", b"v2", "test").unwrap();
        assert_eq!(read_regular_nofollow(&target, 64).unwrap(), b"v2");
    }
}
