//! Cross-platform exclusive process file lock (ADR-009 Domain 2: `atomic::lock`).
//!
//! Enforces no-follow regular-file opening (`O_NOFOLLOW | O_CLOEXEC` + `nlink == 1`
//! on Unix; `WindowsStableDirectory` guarded open on Windows), non-blocking
//! exclusive acquisition, and automatic unlock on `Drop`.

use std::fs::File;
use std::path::{Path, PathBuf};

use crate::error::PersistenceError;

fn open_lock_file(path: &Path) -> Result<(File, PathBuf), PersistenceError> {
    let parent = path.parent().ok_or_else(|| {
        PersistenceError::InvalidConfig(format!(
            "lock path {} must have a parent directory",
            path.display()
        ))
    })?;
    let file_name = path.file_name().and_then(|n| n.to_str()).ok_or_else(|| {
        PersistenceError::InvalidConfig(format!(
            "lock path {} must end with a valid UTF-8 filename",
            path.display()
        ))
    })?;

    #[cfg(unix)]
    {
        use crate::fs::unix::{
            UnixStableDirectory, open_or_create_regular_nofollow, validate_single_component,
        };
        validate_single_component(file_name)?;
        let abs_parent = if parent.is_absolute() {
            parent.to_path_buf()
        } else {
            std::path::absolute(parent).map_err(|error| {
                PersistenceError::InvalidConfig(format!("normalize lock parent failed: {error}"))
            })?
        };
        let dir = UnixStableDirectory::open(&abs_parent)?;
        let file = open_or_create_regular_nofollow(&dir, file_name, 0o600)?;
        Ok((file, abs_parent.join(file_name)))
    }

    #[cfg(windows)]
    {
        use std::fs::OpenOptions;
        use std::os::windows::fs::OpenOptionsExt;

        let abs_parent =
            crate::fs::windows_lexical_absolute(parent).map_err(PersistenceError::InvalidConfig)?;
        let _dir_guard = crate::fs::windows::WindowsStableDirectory::open(&abs_parent)
            .map_err(PersistenceError::Io)?;
        let target = crate::fs::windows_lexical_absolute(&abs_parent.join(file_name))
            .map_err(PersistenceError::InvalidConfig)?;
        // FILE_FLAG_OPEN_REPARSE_POINT (0x0020_0000) prevents following reparse points.
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .custom_flags(0x0020_0000)
            .open(&target)
            .map_err(|error| {
                PersistenceError::Io(format!("open Windows lock file failed: {error}"))
            })?;
        Ok((file, target))
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = (parent, file_name);
        Err(PersistenceError::UnsupportedFilesystem(
            "file locking is unsupported on this platform".into(),
        ))
    }
}

fn try_lock_exclusive_os(file: &File) -> Result<(), PersistenceError> {
    #[cfg(unix)]
    {
        crate::fs::unix::flock_fd(file, crate::fs::unix::UnixLockMode::ExclusiveNonBlocking)
            .map_err(|error| {
                if error.kind() == std::io::ErrorKind::WouldBlock {
                    PersistenceError::Busy("file lock is already held by another owner".into())
                } else {
                    PersistenceError::Io(format!("exclusive flock failed: {error}"))
                }
            })
    }
    #[cfg(windows)]
    {
        file.try_lock().map_err(|err| match err {
            std::fs::TryLockError::WouldBlock => {
                PersistenceError::Busy("file lock is already held by another owner".into())
            }
            std::fs::TryLockError::Error(io_err) => {
                PersistenceError::Io(format!("Windows try_lock failed: {io_err}"))
            }
        })
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = file;
        Err(PersistenceError::UnsupportedFilesystem(
            "file locking is unsupported on this platform".into(),
        ))
    }
}

fn unlock_file_os(file: &File) -> Result<(), PersistenceError> {
    #[cfg(unix)]
    {
        crate::fs::unix::flock_fd(file, crate::fs::unix::UnixLockMode::Unlock)
            .map_err(|error| PersistenceError::Io(format!("flock unlock failed: {error}")))
    }
    #[cfg(windows)]
    {
        file.unlock()
            .map_err(|error| PersistenceError::Io(format!("Windows unlock failed: {error}")))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = file;
        Err(PersistenceError::UnsupportedFilesystem(
            "file unlocking is unsupported on this platform".into(),
        ))
    }
}

/// Exclusive process-level advisory file lock (automatically unlocked on `Drop`).
pub struct ExclusiveFileLock {
    file: File,
    path: PathBuf,
    unlocked: bool,
}

impl ExclusiveFileLock {
    /// Attempts a non-blocking exclusive lock acquisition, returning
    /// `Err(PersistenceError::Busy(_))` immediately on contention.
    pub fn try_acquire(path: &Path) -> Result<Self, PersistenceError> {
        let (file, canonical_path) = open_lock_file(path)?;
        try_lock_exclusive_os(&file)?;
        Ok(Self {
            file,
            path: canonical_path,
            unlocked: false,
        })
    }

    /// Explicitly unlocks and consumes the lock handle.
    pub fn unlock(mut self) -> Result<(), PersistenceError> {
        if !self.unlocked {
            unlock_file_os(&self.file)?;
            self.unlocked = true;
        }
        Ok(())
    }

    /// Returns the normalized path of the locked file.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ExclusiveFileLock {
    fn drop(&mut self) {
        if !self.unlocked {
            let _ = unlock_file_os(&self.file);
            self.unlocked = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclusive_lock_enforces_contention_unlock_and_drop_release() {
        let tmp = tempfile::tempdir().unwrap();
        let lock_path = tmp.path().join("writer.lock");

        let ex = ExclusiveFileLock::try_acquire(&lock_path).unwrap();
        assert_eq!(ex.path(), lock_path);
        assert!(matches!(
            ExclusiveFileLock::try_acquire(&lock_path),
            Err(PersistenceError::Busy(_))
        ));

        ex.unlock().unwrap();

        let ex2 = ExclusiveFileLock::try_acquire(&lock_path).unwrap();
        assert!(matches!(
            ExclusiveFileLock::try_acquire(&lock_path),
            Err(PersistenceError::Busy(_))
        ));
        drop(ex2);

        let ex3 = ExclusiveFileLock::try_acquire(&lock_path).unwrap();
        ex3.unlock().unwrap();
    }
}
