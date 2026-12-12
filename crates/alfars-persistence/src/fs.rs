//! Cross-platform OS secure filesystem primitives (ADR-009 Domain 1).
//!
//! Organizes platform-specific implementations (`fs::unix`, `fs::windows`),
//! private credential reading (`fs::credential`), anonymous sandbox scratch
//! directories (`fs::scratch`), and unified cross-platform operations
//! (`CorpusDirectory`, `sync_directory`, `rename_no_replace`).

pub mod credential;
pub mod scratch;
#[cfg(unix)]
pub mod unix;
#[cfg(any(windows, test))]
pub mod windows;

use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, Read};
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

/// Opens an existing regular file at `path` without following a trailing symlink or blocking on
/// FIFOs (`O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` + `fstat` regular check on Unix;
/// `FILE_FLAG_OPEN_REPARSE_POINT` + regular-file verification on Windows).
pub fn open_regular_nofollow(path: &Path) -> Result<File, PersistenceError> {
    #[cfg(unix)]
    {
        let fd = unix::open_path_nofollow(path).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                PersistenceError::NotFound
            } else if unix::is_symlink_loop(&error) {
                PersistenceError::Integrity(format!(
                    "refusing to follow symbolic link at {}",
                    path.display()
                ))
            } else {
                PersistenceError::Io(format!("open {} failed: {error}", path.display()))
            }
        })?;
        let stat = unix::fstat_fd(&fd).map_err(|error| {
            PersistenceError::Io(format!("fstat {} failed: {error}", path.display()))
        })?;
        if !stat.is_file {
            return Err(PersistenceError::Integrity(format!(
                "{} must be a regular file",
                path.display()
            )));
        }
        Ok(File::from(fd))
    }

    #[cfg(windows)]
    {
        use std::fs::OpenOptions;
        use std::os::windows::fs::OpenOptionsExt;

        let Some(Component::Normal(file_name)) = path.components().next_back() else {
            return Err(PersistenceError::InvalidConfig(format!(
                "{} must end with a normal file name",
                path.display()
            )));
        };
        if file_name.to_str().is_some_and(|name| name.contains(':')) {
            return Err(PersistenceError::Integrity(format!(
                "{} must not reference a Windows alternate data stream",
                path.display()
            )));
        }
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(0x0020_0000) // FILE_FLAG_OPEN_REPARSE_POINT
            .open(path)
            .map_err(|error| {
                if error.kind() == io::ErrorKind::NotFound {
                    PersistenceError::NotFound
                } else {
                    PersistenceError::Io(format!("open {} failed: {error}", path.display()))
                }
            })?;
        let meta = file.metadata().map_err(|error| {
            PersistenceError::Io(format!("stat {} failed: {error}", path.display()))
        })?;
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(PersistenceError::Integrity(format!(
                "{} must be a regular file",
                path.display()
            )));
        }
        Ok(file)
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        Err(PersistenceError::UnsupportedFilesystem(
            "no-follow regular file open is unsupported on this platform".into(),
        ))
    }
}

/// Reads an already-opened regular [`File`] up to `max_bytes`, failing closed with
/// [`PersistenceError::LimitExceeded`] if the file size or observed byte stream exceeds `max_bytes`.
pub fn read_regular_file_bounded(
    file: &mut File,
    max_bytes: usize,
) -> Result<Vec<u8>, PersistenceError> {
    let meta = file
        .metadata()
        .map_err(|error| PersistenceError::Io(format!("stat open file failed: {error}")))?;
    if !meta.file_type().is_file() {
        return Err(PersistenceError::Integrity(
            "open descriptor must be a regular file".into(),
        ));
    }
    let stat_len = usize::try_from(meta.len()).map_err(|_| {
        PersistenceError::LimitExceeded(format!("file size exceeds usize cap {max_bytes}"))
    })?;
    if stat_len > max_bytes {
        return Err(PersistenceError::LimitExceeded(format!(
            "file size {stat_len} bytes exceeds {max_bytes}-byte read cap"
        )));
    }
    let cap_plus_one = (max_bytes as u64).saturating_add(1);
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(stat_len).map_err(|_| {
        PersistenceError::LimitExceeded(format!("allocation failed for {stat_len} bytes"))
    })?;
    file.take(cap_plus_one)
        .read_to_end(&mut bytes)
        .map_err(|error| PersistenceError::Io(format!("bounded read failed: {error}")))?;
    if bytes.len() > max_bytes {
        return Err(PersistenceError::LimitExceeded(format!(
            "file grew past {max_bytes}-byte read cap during read"
        )));
    }
    Ok(bytes)
}

/// Opens an existing regular file via [`open_regular_nofollow`] and reads at most `max_bytes`.
pub fn read_regular_nofollow_bounded(
    path: &Path,
    max_bytes: usize,
) -> Result<Vec<u8>, PersistenceError> {
    let mut file = open_regular_nofollow(path)?;
    read_regular_file_bounded(&mut file, max_bytes)
}

/// Opens or creates a regular append-only file at `path` without following a trailing symlink or
/// blocking on FIFOs, applying `unix_mode` (e.g. `0o600`) when created on Unix.
pub fn open_append_regular_nofollow(path: &Path, unix_mode: u32) -> Result<File, PersistenceError> {
    #[cfg(unix)]
    {
        let fd = unix::open_path_append_nofollow(path, unix_mode).map_err(|error| {
            if unix::is_symlink_loop(&error) {
                PersistenceError::Integrity(format!(
                    "refusing to append through symbolic link at {}",
                    path.display()
                ))
            } else {
                PersistenceError::Io(format!("append open {} failed: {error}", path.display()))
            }
        })?;
        let stat = unix::fstat_fd(&fd).map_err(|error| {
            PersistenceError::Io(format!("fstat {} failed: {error}", path.display()))
        })?;
        if !stat.is_file {
            return Err(PersistenceError::Integrity(format!(
                "{} must be a regular file",
                path.display()
            )));
        }
        Ok(File::from(fd))
    }

    #[cfg(windows)]
    {
        use std::fs::OpenOptions;
        use std::os::windows::fs::OpenOptionsExt;

        let _ = unix_mode;
        let Some(Component::Normal(file_name)) = path.components().next_back() else {
            return Err(PersistenceError::InvalidConfig(format!(
                "{} must end with a normal file name",
                path.display()
            )));
        };
        if file_name.to_str().is_some_and(|name| name.contains(':')) {
            return Err(PersistenceError::Integrity(format!(
                "{} must not reference a Windows alternate data stream",
                path.display()
            )));
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .custom_flags(0x0020_0000) // FILE_FLAG_OPEN_REPARSE_POINT
            .open(path)
            .map_err(|error| {
                PersistenceError::Io(format!("append open {} failed: {error}", path.display()))
            })?;
        let meta = file.metadata().map_err(|error| {
            PersistenceError::Io(format!("stat {} failed: {error}", path.display()))
        })?;
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(PersistenceError::Integrity(format!(
                "{} must be a regular file",
                path.display()
            )));
        }
        Ok(file)
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = (path, unix_mode);
        Err(PersistenceError::UnsupportedFilesystem(
            "no-follow append open is unsupported on this platform".into(),
        ))
    }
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
        unix::renameat_noreplace_fd(
            &source_parent.file,
            source,
            &destination_parent.file,
            destination,
        )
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

#[cfg(test)]
#[cfg(unix)]
mod unix_fs_tests {
    use super::*;

    #[test]
    fn cross_platform_sync_directory_succeeds() {
        let tmp = tempfile::tempdir().unwrap();
        sync_directory(tmp.path()).unwrap();
    }

    #[test]
    fn regular_nofollow_rejects_symlinks_fifos_and_oversize_and_enforces_append_mode() {
        use std::io::Write;
        use std::os::unix::fs::{PermissionsExt, symlink};

        let tmp = tempfile::tempdir().unwrap();
        let file_path = tmp.path().join("data.txt");
        let mut f = open_append_regular_nofollow(&file_path, 0o600).unwrap();
        writeln!(f, "hello").unwrap();
        drop(f);
        let mode = std::fs::metadata(&file_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        assert_eq!(
            read_regular_nofollow_bounded(&file_path, 64).unwrap(),
            b"hello\n"
        );
        assert!(matches!(
            read_regular_nofollow_bounded(&file_path, 3),
            Err(PersistenceError::LimitExceeded(_))
        ));

        let link = tmp.path().join("link.txt");
        symlink(&file_path, &link).unwrap();
        assert!(matches!(
            read_regular_nofollow_bounded(&link, 64),
            Err(PersistenceError::Integrity(_))
        ));
        assert!(matches!(
            open_append_regular_nofollow(&link, 0o600),
            Err(PersistenceError::Integrity(_))
        ));

        // FIFO must fail closed immediately without blocking (O_NONBLOCK).
        let fifo = tmp.path().join("pipe.fifo");
        assert!(
            std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        assert!(matches!(
            open_regular_nofollow(&fifo),
            Err(PersistenceError::Integrity(_))
        ));
        assert!(matches!(
            read_regular_nofollow_bounded(&fifo, 64),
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
