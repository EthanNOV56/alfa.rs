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
