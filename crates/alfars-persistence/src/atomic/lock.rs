//! Cross-platform process file locking and deadlock-free multi-file lock sets
//! (ADR-009 Domain 2: `atomic::lock`).
//!
//! Enforces no-follow regular-file opening (`O_NOFOLLOW | O_CLOEXEC` + `nlink == 1`
//! on Unix; `WindowsStableDirectory` guarded open on Windows), non-blocking/blocking/
//! timeout acquisition, explicit unlock with Drop safety, and total-order canonical
//! path sorting in [`FileLockSet`] to make AB/BA deadlocks impossible.

use std::fs::File;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::error::PersistenceError;

const LOCK_RETRY_BACKOFF: Duration = Duration::from_millis(5);

/// Acquisition mode for OS file locks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockMode {
    /// Fail immediately with `PersistenceError::Busy` when contended.
    NonBlocking,
    /// Wait until the OS grants the lock.
    Blocking,
}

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

fn lock_file_os(file: &File, exclusive: bool, mode: LockMode) -> Result<(), PersistenceError> {
    #[cfg(unix)]
    {
        match (exclusive, mode) {
            (true, LockMode::NonBlocking) => crate::fs::unix::flock_exclusive_nonblocking(file),
            (true, LockMode::Blocking) => crate::fs::unix::flock_exclusive_blocking(file),
            (false, LockMode::NonBlocking) => crate::fs::unix::flock_shared_nonblocking(file),
            (false, LockMode::Blocking) => crate::fs::unix::flock_shared_blocking(file),
        }
    }
    #[cfg(windows)]
    {
        let res = match (exclusive, mode) {
            (true, LockMode::NonBlocking) => file.try_lock().map_err(|err| match err {
                std::fs::TryLockError::WouldBlock => {
                    PersistenceError::Busy("file lock is already held by another owner".into())
                }
                std::fs::TryLockError::Error(io_err) => {
                    PersistenceError::Io(format!("Windows try_lock failed: {io_err}"))
                }
            }),
            (true, LockMode::Blocking) => file
                .lock()
                .map_err(|io_err| PersistenceError::Io(format!("Windows lock failed: {io_err}"))),
            (false, LockMode::NonBlocking) => file.try_lock_shared().map_err(|err| match err {
                std::fs::TryLockError::WouldBlock => {
                    PersistenceError::Busy("file lock is already held by another owner".into())
                }
                std::fs::TryLockError::Error(io_err) => {
                    PersistenceError::Io(format!("Windows try_lock_shared failed: {io_err}"))
                }
            }),
            (false, LockMode::Blocking) => file.lock_shared().map_err(|io_err| {
                PersistenceError::Io(format!("Windows lock_shared failed: {io_err}"))
            }),
        };
        res
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, exclusive, mode);
        Err(PersistenceError::UnsupportedFilesystem(
            "file locking is unsupported on this platform".into(),
        ))
    }
}

fn unlock_file_os(file: &File) -> Result<(), PersistenceError> {
    #[cfg(unix)]
    {
        crate::fs::unix::flock_unlock(file)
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

/// Exclusive process-level advisory file lock (automatically unlocked on Drop).
pub struct ExclusiveFileLock {
    file: File,
    path: PathBuf,
    unlocked: bool,
}

impl ExclusiveFileLock {
    /// Acquires an exclusive lock according to `mode`.
    pub fn acquire(path: &Path, mode: LockMode) -> Result<Self, PersistenceError> {
        let (file, canonical_path) = open_lock_file(path)?;
        lock_file_os(&file, true, mode)?;
        Ok(Self {
            file,
            path: canonical_path,
            unlocked: false,
        })
    }

    /// Attempts a non-blocking exclusive lock acquisition, returning
    /// `Err(PersistenceError::Busy(_))` immediately on contention.
    pub fn try_acquire(path: &Path) -> Result<Self, PersistenceError> {
        Self::acquire(path, LockMode::NonBlocking)
    }

    /// Repeatedly attempts non-blocking exclusive acquisition until `timeout`
    /// elapses, returning `Err(PersistenceError::Busy(_))` on timeout.
    pub fn acquire_with_timeout(path: &Path, timeout: Duration) -> Result<Self, PersistenceError> {
        let (file, canonical_path) = open_lock_file(path)?;
        let deadline = Instant::now() + timeout;
        loop {
            match lock_file_os(&file, true, LockMode::NonBlocking) {
                Ok(()) => {
                    return Ok(Self {
                        file,
                        path: canonical_path,
                        unlocked: false,
                    });
                }
                Err(PersistenceError::Busy(msg)) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(PersistenceError::Busy(format!(
                            "timed out after {}ms waiting for exclusive lock {}: {msg}",
                            timeout.as_millis(),
                            canonical_path.display()
                        )));
                    }
                    let remaining = deadline.saturating_duration_since(now);
                    std::thread::sleep(remaining.min(LOCK_RETRY_BACKOFF));
                }
                Err(other) => return Err(other),
            }
        }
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

    /// Approximate heap + struct memory footprint retained by this lock handle.
    pub fn retained_allocation_bytes(&self) -> Result<usize, PersistenceError> {
        size_of::<Self>()
            .checked_add(self.path.as_os_str().len())
            .ok_or_else(|| PersistenceError::LimitExceeded("lock retained size overflow".into()))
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

/// Shared (reader) process-level advisory file lock (automatically unlocked on Drop).
pub struct SharedFileLock {
    file: File,
    path: PathBuf,
    unlocked: bool,
}

impl SharedFileLock {
    /// Acquires a shared lock according to `mode`.
    pub fn acquire(path: &Path, mode: LockMode) -> Result<Self, PersistenceError> {
        let (file, canonical_path) = open_lock_file(path)?;
        lock_file_os(&file, false, mode)?;
        Ok(Self {
            file,
            path: canonical_path,
            unlocked: false,
        })
    }

    /// Attempts a non-blocking shared lock acquisition.
    pub fn try_acquire(path: &Path) -> Result<Self, PersistenceError> {
        Self::acquire(path, LockMode::NonBlocking)
    }

    /// Repeatedly attempts non-blocking shared acquisition until `timeout` elapses.
    pub fn acquire_with_timeout(path: &Path, timeout: Duration) -> Result<Self, PersistenceError> {
        let (file, canonical_path) = open_lock_file(path)?;
        let deadline = Instant::now() + timeout;
        loop {
            match lock_file_os(&file, false, LockMode::NonBlocking) {
                Ok(()) => {
                    return Ok(Self {
                        file,
                        path: canonical_path,
                        unlocked: false,
                    });
                }
                Err(PersistenceError::Busy(msg)) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(PersistenceError::Busy(format!(
                            "timed out after {}ms waiting for shared lock {}: {msg}",
                            timeout.as_millis(),
                            canonical_path.display()
                        )));
                    }
                    let remaining = deadline.saturating_duration_since(now);
                    std::thread::sleep(remaining.min(LOCK_RETRY_BACKOFF));
                }
                Err(other) => return Err(other),
            }
        }
    }

    /// Explicitly unlocks and consumes the shared lock handle.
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

impl Drop for SharedFileLock {
    fn drop(&mut self) {
        if !self.unlocked {
            let _ = unlock_file_os(&self.file);
            self.unlocked = true;
        }
    }
}

/// Canonicalizes a lock file path by canonicalizing its existing parent directory
/// and joining its single literal filename so aliases sort to one canonical key.
fn canonicalize_lock_target(path: &Path) -> Result<PathBuf, PersistenceError> {
    let parent = path.parent().ok_or_else(|| {
        PersistenceError::InvalidConfig(format!(
            "lock path {} must have a parent directory",
            path.display()
        ))
    })?;
    let name = path.file_name().ok_or_else(|| {
        PersistenceError::InvalidConfig(format!(
            "lock path {} must have a filename",
            path.display()
        ))
    })?;
    let canonical_parent = std::fs::canonicalize(parent).map_err(|error| {
        PersistenceError::Io(format!(
            "canonicalize lock parent {} failed: {error}",
            parent.display()
        ))
    })?;
    #[cfg(windows)]
    let canonical_parent = crate::fs::windows_canonical_path(&canonical_parent)
        .map_err(|error| PersistenceError::Io(error.to_string()))?;
    Ok(canonical_parent.join(name))
}

/// Deadlock-free set of exclusive file locks acquired in strict lexicographical
/// canonical-path order with all-or-nothing reverse rollback on failure.
pub struct FileLockSet {
    locks: Vec<ExclusiveFileLock>,
}

impl FileLockSet {
    /// Normalizes, sorts, deduplicates, and acquires all exclusive locks in strict
    /// ascending canonical path order. If any acquisition fails, all previously
    /// acquired locks in this set are released in reverse order before returning `Err`.
    pub fn acquire_exclusive<I, P>(paths: I, mode: LockMode) -> Result<Self, PersistenceError>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        let mut normalized = Vec::new();
        for p in paths {
            normalized.push(canonicalize_lock_target(p.as_ref())?);
        }
        normalized.sort_unstable();
        normalized.dedup();

        let mut locks = Vec::with_capacity(normalized.len());
        for target in normalized {
            match ExclusiveFileLock::acquire(&target, mode) {
                Ok(lock) => locks.push(lock),
                Err(error) => {
                    // Explicit reverse-order rollback before returning error.
                    while let Some(lock) = locks.pop() {
                        drop(lock);
                    }
                    return Err(error);
                }
            }
        }
        Ok(Self { locks })
    }

    /// Convenience non-blocking variant of [`Self::acquire_exclusive`].
    pub fn try_acquire_exclusive<I, P>(paths: I) -> Result<Self, PersistenceError>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        Self::acquire_exclusive(paths, LockMode::NonBlocking)
    }

    /// Number of distinct locks held in this set.
    pub fn len(&self) -> usize {
        self.locks.len()
    }

    /// Returns `true` if no locks are held.
    pub fn is_empty(&self) -> bool {
        self.locks.is_empty()
    }

    /// Returns the sorted lock paths held by this set.
    pub fn paths(&self) -> Vec<&Path> {
        self.locks.iter().map(ExclusiveFileLock::path).collect()
    }

    /// Explicitly unlocks all held locks in reverse acquisition order.
    pub fn unlock(mut self) -> Result<(), PersistenceError> {
        while let Some(lock) = self.locks.pop() {
            lock.unlock()?;
        }
        Ok(())
    }
}

impl Drop for FileLockSet {
    fn drop(&mut self) {
        while let Some(lock) = self.locks.pop() {
            drop(lock);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclusive_and_shared_locks_enforce_contention_timeout_and_unlock() {
        let tmp = tempfile::tempdir().unwrap();
        let lock_path = tmp.path().join("writer.lock");

        let ex = ExclusiveFileLock::try_acquire(&lock_path).unwrap();
        assert!(ex.retained_allocation_bytes().unwrap() > 0);

        // Second exclusive and shared attempts fail immediately with Busy.
        assert!(matches!(
            ExclusiveFileLock::try_acquire(&lock_path),
            Err(PersistenceError::Busy(_))
        ));
        assert!(matches!(
            SharedFileLock::try_acquire(&lock_path),
            Err(PersistenceError::Busy(_))
        ));
        assert!(matches!(
            ExclusiveFileLock::acquire_with_timeout(&lock_path, Duration::from_millis(25)),
            Err(PersistenceError::Busy(_))
        ));

        ex.unlock().unwrap();

        // Multiple shared locks coexist; exclusive is blocked while any shared lock is held.
        let s1 = SharedFileLock::try_acquire(&lock_path).unwrap();
        let s2 = SharedFileLock::try_acquire(&lock_path).unwrap();
        assert!(matches!(
            ExclusiveFileLock::try_acquire(&lock_path),
            Err(PersistenceError::Busy(_))
        ));
        s1.unlock().unwrap();
        s2.unlock().unwrap();

        // Exclusive acquisition succeeds once all shared locks are released.
        let ex2 = ExclusiveFileLock::try_acquire(&lock_path).unwrap();
        drop(ex2);
    }

    #[test]
    fn file_lock_set_sorts_dedups_and_rolls_back_on_contention() {
        let tmp = tempfile::tempdir().unwrap();
        let a = tmp.path().join("a.lock");
        let b = tmp.path().join("b.lock");
        let c = tmp.path().join("c.lock");

        // Pre-hold c.lock so acquiring [c, a, b, a] fails on c and rolls back a & b.
        let held_c = ExclusiveFileLock::try_acquire(&c).unwrap();
        assert!(matches!(
            FileLockSet::try_acquire_exclusive([&c, &a, &b, &a]),
            Err(PersistenceError::Busy(_))
        ));

        // Verify a and b were rolled back and are immediately acquirable.
        let check_a = ExclusiveFileLock::try_acquire(&a).unwrap();
        let check_b = ExclusiveFileLock::try_acquire(&b).unwrap();
        check_a.unlock().unwrap();
        check_b.unlock().unwrap();
        held_c.unlock().unwrap();

        // Now full set succeeds in sorted, deduplicated order.
        let set = FileLockSet::try_acquire_exclusive([&c, &a, &b, &a]).unwrap();
        assert_eq!(set.len(), 3);
        let paths = set.paths();
        assert!(paths[0] < paths[1] && paths[1] < paths[2]);
        set.unlock().unwrap();
    }

    #[test]
    fn timeout_acquisition_succeeds_after_holder_releases() {
        let tmp = tempfile::tempdir().unwrap();
        let lock_path = tmp.path().join("handoff.lock");
        let holder = ExclusiveFileLock::try_acquire(&lock_path).unwrap();

        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            holder.unlock().unwrap();
        });

        let acquired =
            ExclusiveFileLock::acquire_with_timeout(&lock_path, Duration::from_secs(2)).unwrap();
        releaser.join().unwrap();
        acquired.unlock().unwrap();
    }
}
