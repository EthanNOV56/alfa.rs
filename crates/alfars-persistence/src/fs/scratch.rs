//! Path-hijack-resistant anonymous sandbox scratch directories (ADR-009 Domain 1).
//!
//! Absorbs the cross-platform ancestor-guarded scratch directory contract from
//! `alfars-strat/src/model/scratch.rs`.

use std::fs::File;
use std::path::{Path, PathBuf};

use crate::error::PersistenceError;

/// Process-local anonymous scratch directory anchored by an ancestor chain so
/// path substitution or directory hijacking is detected before file creation or cleanup.
pub struct ScratchDirectory {
    path: PathBuf,
    #[cfg(windows)]
    child: Option<crate::fs::windows::WindowsStableDirectory>,
    #[cfg(windows)]
    root: crate::fs::windows::WindowsStableDirectory,
    #[cfg(unix)]
    chain: Vec<File>,
}

fn validate_prefix(prefix: &str) -> Result<(), PersistenceError> {
    if prefix.is_empty()
        || prefix.len() > 64
        || !prefix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err(PersistenceError::InvalidConfig(format!(
            "scratch directory prefix {prefix:?} must be non-empty safe ASCII"
        )));
    }
    Ok(())
}

impl ScratchDirectory {
    /// Creates an exclusive process-local child directory (`<prefix><uuid>`)
    /// under the OS temporary directory (`std::env::temp_dir()`).
    ///
    /// On Unix, canonicalizes `std::env::temp_dir()` first so OS symlink aliases
    /// (such as macOS `/var` -> `/private/var`) satisfy strict `O_NOFOLLOW`
    /// ancestor validation inside [`Self::new`].
    pub fn new_in_system_temp(prefix: &str) -> Result<Self, PersistenceError> {
        let temp_dir = std::env::temp_dir();
        #[cfg(unix)]
        let root = std::fs::canonicalize(&temp_dir).map_err(|error| {
            PersistenceError::Io(format!("canonicalize system temp_dir failed: {error}"))
        })?;
        #[cfg(not(unix))]
        let root = temp_dir;
        Self::new(&root, prefix)
    }

    /// Creates an exclusive process-local child directory (`<prefix><uuid>`)
    /// under `root`, rejecting any path containing a `target` component.
    pub fn new(root: &Path, prefix: &str) -> Result<Self, PersistenceError> {
        validate_prefix(prefix)?;
        #[cfg(windows)]
        let root = crate::fs::windows_lexical_absolute(root)
            .map_err(|reason| PersistenceError::InvalidConfig(reason))?;
        #[cfg(not(windows))]
        let root = std::path::absolute(root).map_err(|error| {
            PersistenceError::InvalidConfig(format!("normalize scratch root failed: {error}"))
        })?;

        if root.components().any(|part| {
            part.as_os_str()
                .as_encoded_bytes()
                .eq_ignore_ascii_case(b"target")
        }) {
            return Err(PersistenceError::InvalidConfig(
                "scratch directory must be outside Cargo target".into(),
            ));
        }

        #[cfg(windows)]
        {
            use crate::fs::windows::WindowsStableDirectory;
            let root_guard = WindowsStableDirectory::open(&root)
                .map_err(|reason| PersistenceError::Io(reason))?;
            let temporary = tempfile::Builder::new()
                .prefix(prefix)
                .tempdir_in(&root)
                .map_err(|error| {
                    PersistenceError::Io(format!("create scratch directory failed: {error}"))
                })?;
            // After creation never use recursive TempDir cleanup on a rebound name.
            let path = temporary.keep();
            let child = WindowsStableDirectory::open(&path)
                .map_err(|reason| PersistenceError::Io(reason))?;
            Ok(Self {
                path,
                root: root_guard,
                child: Some(child),
            })
        }

        #[cfg(unix)]
        {
            use crate::fs::unix::{
                UnixOpenFlags, is_symlink_or_not_dir, mkdirat_fd, open_dir_nofollow, openat_fd,
            };
            let root_anchor = open_dir_nofollow("/")
                .map_err(|error| PersistenceError::Io(format!("open '/' failed: {error}")))?;
            let mut chain = vec![File::from(root_anchor)];
            for component in root.components() {
                match component {
                    std::path::Component::RootDir => {}
                    std::path::Component::Normal(name) => {
                        let parent = chain.last().ok_or_else(|| {
                            PersistenceError::Internal("empty scratch directory chain".into())
                        })?;
                        let next = openat_fd(parent, name, UnixOpenFlags::DIR_NOFOLLOW, 0)
                            .map_err(|error| {
                                if is_symlink_or_not_dir(&error) {
                                    PersistenceError::Integrity(format!(
                                        "scratch root traversal rejected symlink/non-dir: {error}"
                                    ))
                                } else {
                                    PersistenceError::Io(format!(
                                        "scratch root openat failed: {error}"
                                    ))
                                }
                            })?;
                        chain.push(File::from(next));
                    }
                    _ => {
                        return Err(PersistenceError::InvalidConfig(
                            "nonliteral scratch root path".into(),
                        ));
                    }
                }
            }
            let name = format!("{prefix}{}", uuid::Uuid::new_v4());
            let parent = chain.last().ok_or_else(|| {
                PersistenceError::Internal("empty scratch directory chain".into())
            })?;
            mkdirat_fd(parent, name.as_str(), 0o700).map_err(|error| {
                PersistenceError::Io(format!("scratch mkdirat failed: {error}"))
            })?;
            let child = openat_fd(parent, name.as_str(), UnixOpenFlags::DIR_NOFOLLOW, 0).map_err(
                |error| PersistenceError::Io(format!("open scratch child failed: {error}")),
            )?;
            chain.push(File::from(child));
            let result = Self {
                path: root.join(name),
                chain,
            };
            result.validate()?;
            Ok(result)
        }

        #[cfg(not(any(unix, windows)))]
        Err(PersistenceError::UnsupportedFilesystem(
            "unsupported scratch filesystem".into(),
        ))
    }

    /// Returns the created scratch child directory path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Revalidates every ancestor's `(dev, ino)` (Unix) or `(volume_serial, file_index)`
    /// (Windows) against the held handles.
    pub fn validate(&self) -> Result<(), PersistenceError> {
        #[cfg(windows)]
        {
            self.root
                .revalidate()
                .map_err(|reason| PersistenceError::Integrity(reason))?;
            self.child
                .as_ref()
                .ok_or_else(|| PersistenceError::Integrity("closed scratch child".into()))?
                .revalidate()
                .map_err(|reason| PersistenceError::Integrity(reason))
        }

        #[cfg(unix)]
        {
            use crate::fs::unix::{fstat_fd, stat_path_nofollow};
            let mut path = PathBuf::from("/");
            let names = self.path.components().filter_map(|component| {
                if let std::path::Component::Normal(name) = component {
                    Some(name)
                } else {
                    None
                }
            });
            for (index, name) in names.enumerate() {
                path.push(name);
                let current = stat_path_nofollow(&path).map_err(|error| {
                    PersistenceError::Integrity(format!("scratch path stat failed: {error}"))
                })?;
                let held_fd = self.chain.get(index + 1).ok_or_else(|| {
                    PersistenceError::Internal("scratch ancestor chain length mismatch".into())
                })?;
                let held = fstat_fd(held_fd).map_err(|error| {
                    PersistenceError::Io(format!("scratch held fstat failed: {error}"))
                })?;
                if current.identity() != held.identity() || !current.is_dir {
                    return Err(PersistenceError::Integrity(
                        "scratch directory ownership or identity changed".into(),
                    ));
                }
            }
            Ok(())
        }

        #[cfg(not(any(unix, windows)))]
        Err(PersistenceError::UnsupportedFilesystem(
            "unsupported scratch filesystem".into(),
        ))
    }

    /// Creates an anonymous temporary file (immediately unlinked on Unix;
    /// exclusive `DELETE_ON_CLOSE` on Windows) after revalidating the ancestor chain.
    pub fn anonymous_file(&self) -> Result<File, PersistenceError> {
        self.validate()?;
        #[cfg(windows)]
        {
            tempfile::tempfile_in(&self.path).map_err(|error| {
                PersistenceError::Io(format!("create anonymous scratch file failed: {error}"))
            })
        }
        #[cfg(unix)]
        {
            use crate::fs::unix::{UnixOpenFlags, openat_fd, unlinkat_fd};
            let directory = self.chain.last().ok_or_else(|| {
                PersistenceError::Internal("empty scratch directory chain".into())
            })?;
            let name = uuid::Uuid::new_v4().to_string();
            let file = openat_fd(
                directory,
                name.as_str(),
                UnixOpenFlags::RDWR
                    | UnixOpenFlags::CREATE
                    | UnixOpenFlags::EXCL
                    | UnixOpenFlags::NOFOLLOW
                    | UnixOpenFlags::CLOEXEC,
                0o600,
            )
            .map_err(|error| {
                PersistenceError::Io(format!("create scratch anonymous file failed: {error}"))
            })?;
            unlinkat_fd(directory, name.as_str(), false).map_err(|error| {
                PersistenceError::Io(format!("unlink scratch anonymous file failed: {error}"))
            })?;
            self.validate()?;
            Ok(File::from(file))
        }
        #[cfg(not(any(unix, windows)))]
        Err(PersistenceError::UnsupportedFilesystem(
            "unsupported scratch filesystem".into(),
        ))
    }
}

#[cfg(unix)]
fn remove_dir_contents_nofollow(dir_fd: &File, depth: usize) {
    use std::ffi::{CString, OsStr};
    use std::os::unix::ffi::OsStrExt;

    use crate::fs::unix::{
        UnixOpenFlags, for_each_dir_entry_fd, openat_fd, statat_nofollow_cstr, unlinkat_fd,
    };

    if depth > 16 {
        return;
    }
    let mut entries: Vec<(CString, bool)> = Vec::new();
    let _ = for_each_dir_entry_fd(
        dir_fd,
        |_| (),
        |name| {
            let is_dir = statat_nofollow_cstr(dir_fd, name)
                .map(|st| st.is_dir && !st.is_symlink)
                .unwrap_or(false);
            entries.push((name.to_owned(), is_dir));
            Ok(())
        },
    );
    for (name, is_dir) in entries {
        let os_name = OsStr::from_bytes(name.as_bytes());
        if is_dir {
            if let Ok(child_fd) = openat_fd(dir_fd, os_name, UnixOpenFlags::DIR_NOFOLLOW, 0) {
                let child_file = File::from(child_fd);
                remove_dir_contents_nofollow(&child_file, depth + 1);
            }
            let _ = unlinkat_fd(dir_fd, os_name, true);
        } else {
            let _ = unlinkat_fd(dir_fd, os_name, false);
        }
    }
}

#[cfg(windows)]
fn remove_windows_dir_contents_nofollow(dir: &Path, depth: usize) {
    if depth > 16 {
        return;
    }
    let Ok(iter) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in iter.flatten() {
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            let _ = std::fs::remove_file(&path);
        } else if meta.is_dir() {
            remove_windows_dir_contents_nofollow(&path, depth + 1);
            let _ = std::fs::remove_dir(&path);
        } else {
            let _ = std::fs::remove_file(&path);
        }
    }
}

impl Drop for ScratchDirectory {
    fn drop(&mut self) {
        if self.validate().is_err() {
            return;
        }
        #[cfg(windows)]
        {
            remove_windows_dir_contents_nofollow(&self.path, 0);
            if self.validate().is_err() {
                return;
            }
            drop(self.child.take());
            let _ = std::fs::remove_dir(&self.path);
        }
        #[cfg(unix)]
        {
            if let Some(child_fd) = self.chain.last() {
                remove_dir_contents_nofollow(child_fd, 0);
            }
            if let (Some(parent), Some(name)) = (
                self.chain
                    .len()
                    .checked_sub(2)
                    .and_then(|idx| self.chain.get(idx)),
                self.path.file_name(),
            ) {
                let _ = crate::fs::unix::unlinkat_fd(parent, name, true);
            }
        }
    }
}

#[cfg(test)]
#[cfg(unix)]
mod tests {
    use std::io::{Read, Seek, SeekFrom, Write};

    use super::*;

    #[test]
    fn scratch_directory_creates_anonymous_file_and_cleans_up_on_drop() {
        let base = tempfile::tempdir().unwrap();
        let scratch_path;
        {
            let scratch = ScratchDirectory::new(base.path(), "sandbox-").unwrap();
            scratch_path = scratch.path().to_path_buf();
            assert!(scratch_path.is_dir());
            let mut file = scratch.anonymous_file().unwrap();
            // Anonymous file has already been unlinked from the directory.
            assert_eq!(std::fs::read_dir(&scratch_path).unwrap().count(), 0);
            file.write_all(b"ephemeral-bytes").unwrap();
            file.seek(SeekFrom::Start(0)).unwrap();
            let mut buf = Vec::new();
            file.read_to_end(&mut buf).unwrap();
            assert_eq!(buf, b"ephemeral-bytes");
        }
        assert!(!scratch_path.exists());
    }

    #[test]
    fn scratch_directory_rejects_target_component_and_detects_rename_hijack() {
        let base = tempfile::tempdir().unwrap();
        let target_dir = base.path().join("target");
        std::fs::create_dir(&target_dir).unwrap();
        assert!(matches!(
            ScratchDirectory::new(&target_dir, "sandbox-"),
            Err(PersistenceError::InvalidConfig(_))
        ));

        let parent = base.path().join("workspace");
        std::fs::create_dir(&parent).unwrap();
        let scratch = ScratchDirectory::new(&parent, "sandbox-").unwrap();
        let original_path = scratch.path().to_path_buf();
        let moved = base.path().join("moved-workspace");
        std::fs::rename(&parent, &moved).unwrap();
        // Recreate a decoy at the old path.
        std::fs::create_dir(&parent).unwrap();
        std::fs::create_dir(&original_path).unwrap();
        assert!(matches!(
            scratch.validate(),
            Err(PersistenceError::Integrity(_))
        ));
        assert!(matches!(
            scratch.anonymous_file(),
            Err(PersistenceError::Integrity(_))
        ));
        drop(scratch);
        // Drop must NOT remove the decoy directory after hijack detection!
        assert!(original_path.is_dir());
    }

    #[test]
    fn scratch_directory_in_system_temp_cleans_nested_files_on_drop() {
        let scratch_path;
        {
            let scratch = ScratchDirectory::new_in_system_temp("alfars-sys-tmp-").unwrap();
            scratch_path = scratch.path().to_path_buf();
            assert!(scratch_path.is_dir());
            let nested = scratch_path.join("bundle");
            std::fs::create_dir(&nested).unwrap();
            std::fs::write(nested.join("manifest.json"), b"{}").unwrap();
            std::fs::write(scratch_path.join("private_key.json"), b"secret").unwrap();
        }
        assert!(!scratch_path.exists());
    }
}
