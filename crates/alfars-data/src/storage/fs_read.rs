//! Bounded, symlink-refusing regular-file readers for L1 `alfars-data`
//! (ADR-024 Stage 1; preserves `alfars-data ⊥ alfars-persistence` sibling independence).

use std::io::Read;
use std::path::Path;

use crate::DataError;

fn fs_read_error(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: reason.into(),
    }
}

/// Read a regular file at `path` without following a trailing symlink (`O_NOFOLLOW` on Unix;
/// `FollowSymlinks::No` via `cap-std`/`cap-fs-ext` on Windows), failing closed if the file
/// is not a regular file or exceeds `max_bytes`.
#[cfg(not(windows))]
pub(crate) fn read_regular_nofollow(path: &Path, max_bytes: usize) -> Result<Vec<u8>, DataError> {
    use rustix::fs::{FileType, Mode, OFlags, fstat, openat};
    use std::fs::File;

    let fd = openat(
        rustix::fs::CWD,
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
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
    Ok(bytes)
}

/// Read a regular file at `path` without following a trailing symlink (`FollowSymlinks::No`
/// via `cap-std`/`cap-fs-ext`), failing closed if not a regular file or exceeding `max_bytes`.
#[cfg(windows)]
pub(crate) fn read_regular_nofollow(path: &Path, max_bytes: usize) -> Result<Vec<u8>, DataError> {
    use cap_fs_ext::{FollowSymlinks, OpenOptionsFollowExt as _};
    use cap_std::{
        ambient_authority,
        fs::{Dir, OpenOptions},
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
    let mut options = OpenOptions::new();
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
    Ok(bytes)
}

/// Component-by-component `O_NOFOLLOW` single-link regular-file reader anchored at `root`.
#[cfg(not(windows))]
pub(crate) fn read_relative_regular_nofollow(
    root: &Path,
    relative: &str,
    maximum_bytes: usize,
) -> Result<Vec<u8>, DataError> {
    use rustix::fs::{Mode, OFlags, openat};
    use std::fs::File;

    let root_fd = openat(
        rustix::fs::CWD,
        root,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|error| fs_read_error(format!("rule catalog root open failed: {error}")))?;
    let mut current = root_fd;
    let mut components = Path::new(relative).components().peekable();
    if components.peek().is_none() {
        return Err(fs_read_error("empty rule catalog relative path"));
    }
    while let Some(component) = components.next() {
        let std::path::Component::Normal(name) = component else {
            return Err(fs_read_error("unsafe rule catalog path component"));
        };
        let final_component = components.peek().is_none();
        let flags = if final_component {
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC
        } else {
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC
        };
        current = openat(&current, name, flags, Mode::empty())
            .map_err(|error| fs_read_error(format!("rule catalog path open failed: {error}")))?;
    }
    let stat = rustix::fs::fstat(&current)
        .map_err(|error| fs_read_error(format!("rule catalog stat failed: {error}")))?;
    if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::RegularFile
        || stat.st_nlink != 1
    {
        return Err(fs_read_error(
            "rule catalog input must be a single-link regular file",
        ));
    }
    let length = usize::try_from(stat.st_size)
        .map_err(|_| fs_read_error("rule catalog file size exceeds usize"))?;
    if length > maximum_bytes {
        return Err(DataError::ResourceLimit {
            detail: format!(
                "account rule input {relative:?} needs {length} bytes above its {maximum_bytes}-byte stage budget"
            ),
        });
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(|_| DataError::ResourceLimit {
            detail: format!("account rule input allocation failed for {length} bytes"),
        })?;
    bytes.resize(length, 0);
    let mut file = File::from(current);
    file.read_exact(&mut bytes)
        .map_err(|error| fs_read_error(format!("rule catalog read failed: {error}")))?;
    let mut extra = [0_u8; 1];
    if file
        .read(&mut extra)
        .map_err(|error| fs_read_error(format!("rule catalog trailing read failed: {error}")))?
        != 0
    {
        return Err(fs_read_error(
            "rule catalog file changed during bounded read",
        ));
    }
    Ok(bytes)
}

#[cfg(windows)]
fn windows_volume_or_share_root(path: &Path) -> bool {
    use std::path::{Component, Prefix};

    let mut components = path.components();
    let Some(Component::Prefix(prefix)) = components.next() else {
        return false;
    };
    if !matches!(
        prefix.kind(),
        Prefix::Disk(_) | Prefix::UNC(_, _) | Prefix::VerbatimDisk(_) | Prefix::VerbatimUNC(_, _)
    ) {
        return false;
    }
    matches!(components.next(), Some(Component::RootDir)) && components.next().is_none()
}

#[cfg(windows)]
fn validate_windows_root(root: &Path) -> Result<(), DataError> {
    use std::path::{Component, Prefix};

    let mut components = root.components().peekable();
    match components.peek() {
        Some(Component::Prefix(prefix)) => {
            if !matches!(
                prefix.kind(),
                Prefix::Disk(_)
                    | Prefix::UNC(_, _)
                    | Prefix::VerbatimDisk(_)
                    | Prefix::VerbatimUNC(_, _)
            ) {
                return Err(fs_read_error(
                    "rule catalog root uses an unsupported Windows device namespace",
                ));
            }
            components.next();
            if !matches!(components.next(), Some(Component::RootDir)) {
                return Err(fs_read_error(
                    "rule catalog root must not use a drive-relative Windows prefix",
                ));
            }
        }
        Some(Component::RootDir) => {
            return Err(fs_read_error(
                "rule catalog root must not use a drive-relative Windows root",
            ));
        }
        Some(_) => {}
        None => return Err(fs_read_error("empty rule catalog root")),
    }
    for component in root.components() {
        if let Component::Normal(name) = component {
            let name = name
                .to_str()
                .ok_or_else(|| fs_read_error("non-UTF-8 rule catalog root component"))?;
            if name.contains(':') {
                return Err(fs_read_error(
                    "rule catalog root component must not name a Windows alternate stream",
                ));
            }
        }
    }
    Ok(())
}

#[cfg(windows)]
fn open_windows_root_nofollow(root: &Path) -> Result<cap_std::fs::Dir, DataError> {
    use cap_fs_ext::DirExt as _;
    use cap_std::{ambient_authority, fs::Dir};
    use std::path::Component;

    validate_windows_root(root)?;
    match root.components().next_back() {
        Some(Component::Normal(root_name)) => {
            let mut parent = root
                .parent()
                .ok_or_else(|| fs_read_error("rule catalog root has no ambient parent"))?;
            if parent.as_os_str().is_empty() {
                parent = Path::new(".");
            }
            let ambient_parent =
                Dir::open_ambient_dir(parent, ambient_authority()).map_err(|error| {
                    fs_read_error(format!("rule catalog parent open failed: {error}"))
                })?;
            ambient_parent
                .open_dir_nofollow(root_name)
                .map_err(|error| fs_read_error(format!("rule catalog root open failed: {error}")))
        }
        _ if windows_volume_or_share_root(root) => Dir::open_ambient_dir(root, ambient_authority())
            .map_err(|error| fs_read_error(format!("rule catalog root open failed: {error}"))),
        _ => Err(fs_read_error(
            "rule catalog root must end in a normal component or name a volume/share root",
        )),
    }
}

/// Component-by-component `FollowSymlinks::No` single-link regular-file reader anchored at `root`.
#[cfg(windows)]
pub(crate) fn read_relative_regular_nofollow(
    root: &Path,
    relative: &str,
    maximum_bytes: usize,
) -> Result<Vec<u8>, DataError> {
    read_relative_regular_nofollow_windows_with_hook(root, relative, maximum_bytes, || Ok(()))
}

#[cfg(windows)]
pub(crate) fn read_relative_regular_nofollow_windows_with_hook<F>(
    root: &Path,
    relative: &str,
    maximum_bytes: usize,
    after_pre_read_metadata: F,
) -> Result<Vec<u8>, DataError>
where
    F: FnOnce() -> Result<(), DataError>,
{
    use cap_fs_ext::{DirExt as _, FollowSymlinks, MetadataExt as _, OpenOptionsFollowExt as _};
    use cap_std::fs::OpenOptions;
    use std::path::Component;

    let mut current = open_windows_root_nofollow(root)?;
    let mut components = Path::new(relative).components().peekable();
    if components.peek().is_none() {
        return Err(fs_read_error("empty rule catalog relative path"));
    }
    while let Some(component) = components.next() {
        let Component::Normal(name) = component else {
            return Err(fs_read_error("unsafe rule catalog path component"));
        };
        let name = name
            .to_str()
            .ok_or_else(|| fs_read_error("non-UTF-8 rule catalog path component"))?;
        if name.contains(':') {
            return Err(fs_read_error(
                "rule catalog path component must not name a Windows alternate stream",
            ));
        }
        if components.peek().is_some() {
            current = current.open_dir_nofollow(name).map_err(|error| {
                fs_read_error(format!("rule catalog path open failed: {error}"))
            })?;
            continue;
        }

        let mut options = OpenOptions::new();
        options.read(true).follow(FollowSymlinks::No);
        let mut file = current
            .open_with(name, &options)
            .map_err(|error| fs_read_error(format!("rule catalog path open failed: {error}")))?;
        let before = file
            .metadata()
            .map_err(|error| fs_read_error(format!("rule catalog stat failed: {error}")))?;
        if !before.is_file() || before.nlink() != 1 {
            return Err(fs_read_error(
                "rule catalog input must be a single-link regular file",
            ));
        }
        let length = usize::try_from(before.len())
            .map_err(|_| fs_read_error("rule catalog file size exceeds usize"))?;
        if length > maximum_bytes {
            return Err(DataError::ResourceLimit {
                detail: format!(
                    "account rule input {relative:?} needs {length} bytes above its {maximum_bytes}-byte stage budget"
                ),
            });
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| DataError::ResourceLimit {
                detail: format!("account rule input allocation failed for {length} bytes"),
            })?;
        bytes.resize(length, 0);

        after_pre_read_metadata()?;
        file.read_exact(&mut bytes)
            .map_err(|error| fs_read_error(format!("rule catalog read failed: {error}")))?;
        let mut extra = [0_u8; 1];
        if file
            .read(&mut extra)
            .map_err(|error| fs_read_error(format!("rule catalog trailing read failed: {error}")))?
            != 0
        {
            return Err(fs_read_error(
                "rule catalog file changed during bounded read",
            ));
        }
        let after = file.metadata().map_err(|error| {
            fs_read_error(format!("rule catalog post-read stat failed: {error}"))
        })?;
        if !after.is_file() || after.nlink() != 1 || after.len() != before.len() {
            return Err(fs_read_error(
                "rule catalog file changed during bounded read",
            ));
        }
        return Ok(bytes);
    }
    Err(fs_read_error("empty rule catalog relative path"))
}
