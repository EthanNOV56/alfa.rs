//! Cross-platform OS secure filesystem primitives (ADR-009 Domain 1).
//!
//! Organizes platform-specific implementations (`fs::unix`, `fs::windows`),
//! private credential reading (`fs::credential`), anonymous sandbox scratch
//! directories (`fs::scratch`), and unified cross-platform operations
//! (`CorpusDirectory`, `sync_directory`, `rename_no_replace`, `free_bytes`,
//! `read_regular_nofollow`).

pub mod credential;
pub mod scratch;
#[cfg(unix)]
pub mod unix;
#[cfg(any(windows, test))]
pub mod windows;

use std::ffi::OsStr;
#[cfg(not(windows))]
use std::fs::File;
use std::io;
use std::path::Path;
#[cfg(windows)]
use std::path::{Component, PathBuf, Prefix};

use crate::error::PersistenceError;

/// Unix publication uses descriptors. Windows retains a strong no-delete-share
/// guard on every ancestor, so an absolute name cannot be redirected by moving
/// either parent while the operation runs.
pub struct CorpusDirectory {
    #[cfg(not(windows))]
    file: File,
    #[cfg(windows)]
    path: PathBuf,
    #[cfg(windows)]
    binding: crate::fs::windows::WindowsStableDirectory,
}

impl CorpusDirectory {
    pub fn open(path: &Path) -> io::Result<Self> {
        #[cfg(windows)]
        {
            let path = windows_lexical_absolute(path).map_err(io::Error::other)?;
            let binding = crate::fs::windows::WindowsStableDirectory::open(&path)
                .map_err(io::Error::other)?;
            Ok(Self { path, binding })
        }
        #[cfg(not(windows))]
        {
            let file = File::open(path)?;
            if !file.metadata()?.is_dir() {
                return Err(io::Error::other("corpus parent is not a directory"));
            }
            Ok(Self { file })
        }
    }

    pub fn sync_all(&self) -> io::Result<()> {
        #[cfg(windows)]
        {
            self.binding.sync_all().map_err(io::Error::other)
        }
        #[cfg(not(windows))]
        {
            self.file.sync_all()
        }
    }
}

/// Flushes directory metadata to durable storage across Unix and Windows.
pub fn sync_directory(path: &Path) -> io::Result<()> {
    CorpusDirectory::open(path)?.sync_all()
}

/// Query available bytes for the calling user, retaining the volume binding.
/// The filesystem can change between calls; this is a budget admission query,
/// not a reservation or a snapshot of the whole disk.
#[cfg(windows)]
pub fn windows_free_bytes(path: &Path) -> io::Result<u64> {
    let directory = CorpusDirectory::open(path)?;
    let mut available = 0u64;
    winsafe::GetDiskFreeSpaceEx(
        Some(
            directory
                .path
                .to_str()
                .ok_or_else(|| io::Error::other("non-Unicode directory"))?,
        ),
        Some(&mut available),
        None,
        None,
    )
    .map_err(io::Error::other)?;
    directory.binding.revalidate().map_err(io::Error::other)?;
    Ok(available)
}

/// Validate CLI spelling before converting POSIX separators to native Windows
/// separators. Wire-relative path validation remains a separate operation.
#[cfg(windows)]
pub fn windows_lexical_absolute(path: &Path) -> Result<PathBuf, String> {
    let text = path
        .to_str()
        .ok_or("Windows corpus paths must be Unicode")?;
    let normalized = text.replace('/', "\\");
    if normalized.is_empty()
        || normalized.contains(['*', '?', '[', ']'])
        || normalized
            .split('\\')
            .any(|member| matches!(member, "" | "." | ".."))
        || (!path.is_absolute()
            && (path.has_root()
                || path
                    .components()
                    .any(|part| matches!(part, Component::Prefix(_)))))
    {
        return Err("Windows corpus path is not a literal normalized path".into());
    }
    let absolute = if path.is_absolute() {
        PathBuf::from(normalized)
    } else {
        std::env::current_dir()
            .map_err(|error| format!("read current directory: {error}"))?
            .join(normalized)
    };
    crate::fs::windows::parse_windows_fixed_path_text(
        absolute
            .to_str()
            .ok_or("Windows corpus path must be Unicode")?,
    )?;
    Ok(absolute)
}

/// Convert only the verbatim disk prefix produced by Windows canonicalization.
/// Never use this to normalize untrusted CLI spelling before admission.
#[cfg(windows)]
pub fn windows_canonical_path(path: &Path) -> io::Result<PathBuf> {
    let canonical = std::fs::canonicalize(path)?;
    let mut components = canonical.components();
    let Some(Component::Prefix(prefix)) = components.next() else {
        return Err(io::Error::other(
            "Windows canonical path lacks a disk prefix",
        ));
    };
    let Prefix::VerbatimDisk(drive) = prefix.kind() else {
        return Err(io::Error::other(
            "Windows canonical path is not on an ordinary drive",
        ));
    };
    let mut ordinary = PathBuf::from(format!("{}:\\", char::from(drive)));
    for component in components {
        match component {
            Component::RootDir => {}
            Component::Normal(member) => ordinary.push(member),
            _ => return Err(io::Error::other("Windows canonical path contains an alias")),
        }
    }
    Ok(ordinary)
}

/// Publish without replacing an existing entry, relative to held directories.
///
/// Windows paths are resolved only under retained ancestor guards. No copy or
/// replace flag is allowed; Unix retains descriptor-relative NOREPLACE.
pub fn rename_no_replace(
    source_parent: &CorpusDirectory,
    source: &OsStr,
    destination_parent: &CorpusDirectory,
    destination: &OsStr,
) -> io::Result<()> {
    #[cfg(unix)]
    {
        rustix::fs::renameat_with(
            &source_parent.file,
            source,
            &destination_parent.file,
            destination,
            rustix::fs::RenameFlags::NOREPLACE,
        )
        .map_err(io::Error::from)
    }
    #[cfg(windows)]
    {
        fn member(parent: &Path, name: &OsStr) -> io::Result<PathBuf> {
            let path = Path::new(name);
            let mut components = path.components();
            if !matches!(components.next(), Some(Component::Normal(value)) if value == name)
                || components.next().is_some()
            {
                return Err(io::Error::other(
                    "publication name must be one literal component",
                ));
            }
            windows_lexical_absolute(&parent.join(name)).map_err(io::Error::other)
        }
        source_parent
            .binding
            .revalidate()
            .map_err(io::Error::other)?;
        destination_parent
            .binding
            .revalidate()
            .map_err(io::Error::other)?;
        if source_parent.binding.volume_serial() != destination_parent.binding.volume_serial() {
            return Err(io::Error::other("corpus publication crosses volumes"));
        }
        let source = member(&source_parent.path, source)?;
        let destination = member(&destination_parent.path, destination)?;
        let result = winsafe::MoveFileEx(
            source
                .to_str()
                .ok_or_else(|| io::Error::other("non-Unicode source"))?,
            Some(
                destination
                    .to_str()
                    .ok_or_else(|| io::Error::other("non-Unicode destination"))?,
            ),
            winsafe::co::MOVEFILE::WRITE_THROUGH,
        )
        .map_err(io::Error::other);
        source_parent
            .binding
            .revalidate()
            .map_err(io::Error::other)?;
        destination_parent
            .binding
            .revalidate()
            .map_err(io::Error::other)?;
        result
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (source_parent, source, destination_parent, destination);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "descriptor-relative corpus publication is unavailable",
        ))
    }
}

/// Queries available bytes for the calling user at `path`.
pub fn free_bytes(path: &Path) -> Result<u64, PersistenceError> {
    #[cfg(unix)]
    {
        unix::UnixStableDirectory::open(path)?.free_bytes()
    }
    #[cfg(windows)]
    {
        windows_free_bytes(path).map_err(|error| PersistenceError::Io(error.to_string()))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        Err(PersistenceError::UnsupportedFilesystem(
            "free_bytes is unavailable on this platform".into(),
        ))
    }
}

/// Anchors at `root`, traverses `relative` component-by-component without
/// following symlinks, verifies single-link regular file and `size <= max_bytes`,
/// and performs a bounded exact read with trailing-growth detection.
pub fn read_regular_nofollow(
    root: &Path,
    relative: &str,
    max_bytes: usize,
) -> Result<Vec<u8>, PersistenceError> {
    #[cfg(unix)]
    {
        let mut components = Path::new(relative).components().peekable();
        if components.peek().is_none() {
            return Err(PersistenceError::InvalidConfig(
                "relative path must not be empty".into(),
            ));
        }
        let mut dir = unix::UnixStableDirectory::open(root)?;
        while let Some(component) = components.next() {
            let std::path::Component::Normal(os_name) = component else {
                return Err(PersistenceError::InvalidConfig(format!(
                    "unsafe relative path component in {relative:?}"
                )));
            };
            let name = os_name.to_str().ok_or_else(|| {
                PersistenceError::InvalidConfig("non-UTF-8 relative path component".into())
            })?;
            if components.peek().is_none() {
                return dir.read_regular_nofollow(name, max_bytes);
            }
            dir = dir.open_child_dir(name)?;
        }
        Err(PersistenceError::InvalidConfig(
            "relative path contained no target file".into(),
        ))
    }
    #[cfg(windows)]
    {
        let mut target = windows_lexical_absolute(root)
            .map_err(|reason| PersistenceError::InvalidConfig(reason))?;
        let mut saw_component = false;
        for component in Path::new(relative).components() {
            let std::path::Component::Normal(name) = component else {
                return Err(PersistenceError::InvalidConfig(format!(
                    "unsafe relative path component in {relative:?}"
                )));
            };
            saw_component = true;
            target.push(name);
        }
        if !saw_component {
            return Err(PersistenceError::InvalidConfig(
                "relative path must not be empty".into(),
            ));
        }
        let mut input = windows::open_stable_source_input(
            &target,
            u64::try_from(max_bytes).unwrap_or(u64::MAX),
        )
        .map_err(PersistenceError::Integrity)?;
        input.read_bytes().map_err(PersistenceError::Io)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (root, relative, max_bytes);
        Err(PersistenceError::UnsupportedFilesystem(
            "read_regular_nofollow is unavailable on this platform".into(),
        ))
    }
}

#[cfg(test)]
#[cfg(unix)]
mod unix_fs_tests {
    use std::io::Write;
    use std::os::unix::fs::symlink;

    use super::*;

    #[test]
    fn cross_platform_free_bytes_sync_and_read_regular_nofollow() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(free_bytes(tmp.path()).unwrap() > 0);
        sync_directory(tmp.path()).unwrap();

        let nested = tmp.path().join("a").join("b");
        std::fs::create_dir_all(&nested).unwrap();
        let mut f = File::create(nested.join("data.txt")).unwrap();
        f.write_all(b"nested-payload").unwrap();
        f.sync_all().unwrap();

        let bytes = read_regular_nofollow(tmp.path(), "a/b/data.txt", 64).unwrap();
        assert_eq!(bytes, b"nested-payload");

        assert!(matches!(
            read_regular_nofollow(tmp.path(), "a/b/data.txt", 4),
            Err(PersistenceError::LimitExceeded(_))
        ));
        assert!(matches!(
            read_regular_nofollow(tmp.path(), "../escape", 64),
            Err(PersistenceError::InvalidConfig(_))
        ));
        assert!(matches!(
            read_regular_nofollow(tmp.path(), "", 64),
            Err(PersistenceError::InvalidConfig(_))
        ));

        symlink(nested.join("data.txt"), tmp.path().join("link.txt")).unwrap();
        assert!(matches!(
            read_regular_nofollow(tmp.path(), "link.txt", 64),
            Err(PersistenceError::Integrity(_))
        ));
    }
}

#[cfg(test)]
#[cfg(windows)]
mod tests {
    use super::*;

    fn write_sentinel(path: &Path, bytes: &[u8]) {
        use std::io::Write;
        let mut file = std::fs::File::create_new(path).unwrap();
        file.write_all(bytes).unwrap();
        file.sync_all().unwrap();
    }

    #[test]
    fn corpus_windows_directory_flush_space_and_publication_keep_parent_binding() {
        let root = tempfile::tempdir().unwrap();
        let parent = root.path().join("parent");
        std::fs::create_dir(&parent).unwrap();
        let held = CorpusDirectory::open(&parent).unwrap();
        let moved = root.path().join("moved");
        assert!(std::fs::rename(&parent, &moved).is_err());
        held.sync_all().unwrap();
        let mut native_available = 0;
        let mut native_total = 0;
        winsafe::GetDiskFreeSpaceEx(
            Some(parent.to_str().unwrap()),
            Some(&mut native_available),
            Some(&mut native_total),
            None,
        )
        .unwrap();
        let available = windows_free_bytes(&parent).unwrap();
        assert!(available > 0 && available <= native_total);
        println!(
            "corpus-space available={available} native_available={native_available} native_total={native_total}"
        );

        write_sentinel(&parent.join("source"), b"structural file sentinel");
        rename_no_replace(&held, OsStr::new("source"), &held, OsStr::new("final")).unwrap();
        assert!(!parent.join("source").exists());
        assert_eq!(
            std::fs::read(parent.join("final")).unwrap(),
            b"structural file sentinel"
        );
        write_sentinel(&parent.join("source"), b"second structural file");
        assert!(
            rename_no_replace(&held, OsStr::new("source"), &held, OsStr::new("final")).is_err()
        );
        assert_eq!(
            std::fs::read(parent.join("final")).unwrap(),
            b"structural file sentinel"
        );
        assert_eq!(
            std::fs::read(parent.join("source")).unwrap(),
            b"second structural file"
        );
        for name in [
            "",
            ".",
            "..",
            "../escape",
            "a/b",
            "a\\b",
            "NUL",
            "a:stream",
            "trailing.",
        ] {
            assert!(
                rename_no_replace(&held, OsStr::new("source"), &held, OsStr::new(name)).is_err(),
                "{name:?}"
            );
        }
        std::fs::create_dir(parent.join("staging")).unwrap();
        write_sentinel(&parent.join("staging/child"), b"directory sentinel");
        rename_no_replace(
            &held,
            OsStr::new("staging"),
            &held,
            OsStr::new("generation"),
        )
        .unwrap();
        assert_eq!(
            std::fs::read(parent.join("generation/child")).unwrap(),
            b"directory sentinel"
        );
        std::fs::create_dir(parent.join("staging")).unwrap();
        assert!(
            rename_no_replace(
                &held,
                OsStr::new("staging"),
                &held,
                OsStr::new("generation")
            )
            .is_err()
        );
        assert!(parent.join("staging").is_dir());
        held.sync_all().unwrap();
        drop(held);
        std::fs::rename(&parent, &moved).unwrap();
    }

    #[test]
    fn corpus_windows_competing_publishers_preserve_winner_and_loser() {
        let root = tempfile::tempdir().unwrap();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let mut workers = Vec::new();
        for name in ["first", "second"] {
            write_sentinel(&root.path().join(name), name.as_bytes());
            let path = root.path().to_path_buf();
            let barrier = barrier.clone();
            workers.push(std::thread::spawn(move || {
                let parent = CorpusDirectory::open(&path).unwrap();
                barrier.wait();
                let result =
                    rename_no_replace(&parent, OsStr::new(name), &parent, OsStr::new("final"));
                (name, result.is_ok())
            }));
        }
        let outcomes = workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(outcomes.iter().filter(|(_, success)| *success).count(), 1);
        let winner = outcomes.iter().find(|(_, success)| *success).unwrap().0;
        let loser = outcomes.iter().find(|(_, success)| !*success).unwrap().0;
        assert_eq!(
            std::fs::read(root.path().join("final")).unwrap(),
            winner.as_bytes()
        );
        assert_eq!(
            std::fs::read(root.path().join(loser)).unwrap(),
            loser.as_bytes()
        );
        assert!(!root.path().join(winner).exists());
    }

    #[test]
    fn corpus_windows_paths_preserve_wire_separators_and_reject_aliases() {
        let relative = windows_lexical_absolute(Path::new("tests/golden")).unwrap();
        assert_eq!(
            relative,
            std::env::current_dir()
                .unwrap()
                .join("tests")
                .join("golden")
        );
        let canonical = windows_canonical_path(&relative).unwrap();
        assert_eq!(canonical, relative);
        assert_eq!(windows_lexical_absolute(&canonical).unwrap(), canonical);
        for text in [
            "",
            "a/./b",
            "a/../b",
            "a//b",
            "a/",
            "C:relative",
            "\\rooted",
            "\\\\server\\share",
            "\\\\?\\C:\\device",
            "a\\NUL.txt",
            "a\\b.",
            "a\\b ",
            "a\\b:stream",
            "a\\b\0c",
            "a\\b*c",
        ] {
            assert!(
                windows_lexical_absolute(Path::new(text)).is_err(),
                "{text:?}"
            );
        }
    }
}
