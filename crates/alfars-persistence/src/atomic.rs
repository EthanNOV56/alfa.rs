//! Cross-platform atomic file/directory publication, process locking, and
//! safe no-follow stale temp/staging cleanup (ADR-009 Domain 2).
//!
//! Depends strictly on `{fs, error}` (zero `blob`, `checkpoint`, `wal`, or `legacy`).

pub mod lock;

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::error::PersistenceError;

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(1);
const DEFAULT_MAX_CLEANUP_ENTRIES: usize = 65_536;

/// Durability and creation options for atomic file publication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtomicWriteOptions {
    /// Whether to create missing parent directories before staging the file.
    pub create_parents: bool,
    /// Unix permission bits for newly created temp/target files (default `0o600`).
    pub unix_mode: Option<u32>,
    /// Whether to `fsync` the parent directory after atomic rename (default `true`).
    pub sync_parent: bool,
}

impl Default for AtomicWriteOptions {
    fn default() -> Self {
        Self {
            create_parents: false,
            unix_mode: Some(0o600),
            sync_parent: true,
        }
    }
}

fn next_temp_name(base_name: &str) -> String {
    let pid = std::process::id();
    let seq = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let nonce = uuid::Uuid::new_v4().simple();
    format!(".{base_name}.{pid}.{seq}.{nonce}.tmp")
}

fn split_parent_and_name(
    path: &Path,
    create_parents: bool,
) -> Result<(PathBuf, String), PersistenceError> {
    let raw_parent = path.parent().ok_or_else(|| {
        PersistenceError::InvalidConfig(format!(
            "target path {} has no parent directory",
            path.display()
        ))
    })?;
    let parent = if raw_parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        raw_parent
    };
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .ok_or_else(|| {
            PersistenceError::InvalidConfig(format!(
                "target path {} must end with a valid UTF-8 filename",
                path.display()
            ))
        })?;
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return Err(PersistenceError::InvalidConfig(format!(
            "target filename {name:?} must be a single literal component"
        )));
    }
    if create_parents && !raw_parent.as_os_str().is_empty() {
        std::fs::create_dir_all(parent).map_err(|error| {
            PersistenceError::Io(format!(
                "create parent directory {} failed: {error}",
                parent.display()
            ))
        })?;
    }
    #[cfg(windows)]
    let abs_parent =
        crate::fs::windows_lexical_absolute(parent).map_err(PersistenceError::InvalidConfig)?;
    #[cfg(not(windows))]
    let abs_parent = if parent.is_absolute() {
        parent.to_path_buf()
    } else {
        std::path::absolute(parent).map_err(|error| {
            PersistenceError::InvalidConfig(format!("normalize parent directory failed: {error}"))
        })?
    };
    Ok((abs_parent, name.to_owned()))
}

/// Atomically writes `bytes` to `path` via an exclusive sibling temp file,
/// `file.sync_all()`, atomic replacement (with Windows `.bak` rollback), and
/// parent directory `fsync`.
pub fn write_bytes_atomic(
    path: &Path,
    bytes: &[u8],
    options: &AtomicWriteOptions,
) -> Result<(), PersistenceError> {
    write_with_atomic(path, options, |file| {
        file.write_all(bytes)
            .map_err(|error| PersistenceError::Io(format!("atomic temp write failed: {error}")))
    })
}

/// Streaming atomic file replacement: opens an exclusive sibling temp file,
/// invokes `write_fn(&mut file)`, flushes via `sync_all()`, atomically replaces
/// `path`, and optionally syncs the parent directory. On any failure before
/// replacement completes, the temp file is unlinked and any prior `path` stays intact.
pub fn write_with_atomic<F>(
    path: &Path,
    options: &AtomicWriteOptions,
    write_fn: F,
) -> Result<(), PersistenceError>
where
    F: FnOnce(&mut File) -> Result<(), PersistenceError>,
{
    let (parent_path, target_name) = split_parent_and_name(path, options.create_parents)?;
    let temp_name = next_temp_name(&target_name);

    #[cfg(unix)]
    {
        let dir = crate::fs::unix::UnixStableDirectory::open(&parent_path)?;
        let mode = options.unix_mode.unwrap_or(0o600);
        let mut temp_file = dir.create_exclusive_temp(&temp_name, mode)?;
        let write_result = write_fn(&mut temp_file).and_then(|()| {
            temp_file
                .sync_all()
                .map_err(|error| PersistenceError::Io(format!("atomic temp sync failed: {error}")))
        });
        drop(temp_file);
        if let Err(error) = write_result {
            let _ = dir.unlink_at(&temp_name, false);
            return Err(error);
        }
        if let Err(error) = dir.rename_replace_at(&temp_name, &dir, &target_name) {
            let _ = dir.unlink_at(&temp_name, false);
            return Err(error);
        }
        if options.sync_parent {
            dir.sync_all().map_err(|error| {
                PersistenceError::WriteIndeterminate(format!(
                    "parent directory fsync failed after atomic replace of {}: {error}",
                    path.display()
                ))
            })?;
        }
        Ok(())
    }

    #[cfg(windows)]
    {
        use std::fs::OpenOptions;
        use std::os::windows::fs::OpenOptionsExt;

        let dir_guard = crate::fs::windows::WindowsStableDirectory::open(&parent_path)
            .map_err(PersistenceError::Io)?;
        let temp_path = parent_path.join(&temp_name);
        let target_path = parent_path.join(&target_name);

        let mut temp_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .custom_flags(0x0020_0000)
            .open(&temp_path)
            .map_err(|error| {
                PersistenceError::Io(format!("create Windows temp failed: {error}"))
            })?;
        let write_result = write_fn(&mut temp_file).and_then(|()| {
            temp_file
                .sync_all()
                .map_err(|error| PersistenceError::Io(format!("Windows temp sync failed: {error}")))
        });
        drop(temp_file);
        if let Err(error) = write_result {
            let _ = std::fs::remove_file(&temp_path);
            return Err(error);
        }

        // Attempt direct move first; if destination exists, perform backup + swap + rollback.
        let direct =
            winsafe::MoveFileEx(
                temp_path
                    .to_str()
                    .ok_or_else(|| PersistenceError::InvalidConfig("non-UTF-8 temp path".into()))?,
                Some(target_path.to_str().ok_or_else(|| {
                    PersistenceError::InvalidConfig("non-UTF-8 target path".into())
                })?),
                winsafe::co::MOVEFILE::WRITE_THROUGH,
            );
        if direct.is_err() {
            let backup_name = format!(".{target_name}.{}.bak", uuid::Uuid::new_v4().simple());
            let backup_path = parent_path.join(&backup_name);
            if let Err(error) = std::fs::rename(&target_path, &backup_path) {
                let _ = std::fs::remove_file(&temp_path);
                return Err(PersistenceError::Io(format!(
                    "Windows backup rename failed before atomic replace: {error}"
                )));
            }
            if let Err(error) = std::fs::rename(&temp_path, &target_path) {
                let _ = std::fs::rename(&backup_path, &target_path);
                let _ = std::fs::remove_file(&temp_path);
                return Err(PersistenceError::Io(format!(
                    "Windows atomic replace failed (rolled back): {error}"
                )));
            }
            let _ = std::fs::remove_file(&backup_path);
        }
        dir_guard
            .revalidate()
            .map_err(PersistenceError::WriteIndeterminate)?;
        if options.sync_parent {
            dir_guard
                .sync_all()
                .map_err(PersistenceError::WriteIndeterminate)?;
        }
        Ok(())
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = (parent_path, target_name, temp_name, write_fn);
        Err(PersistenceError::UnsupportedFilesystem(
            "atomic write is unsupported on this platform".into(),
        ))
    }
}

/// Alias matching the specification name for [`write_with_atomic`].
pub fn write_stream_atomic<F>(
    path: &Path,
    options: &AtomicWriteOptions,
    write_fn: F,
) -> Result<(), PersistenceError>
where
    F: FnOnce(&mut File) -> Result<(), PersistenceError>,
{
    write_with_atomic(path, options, write_fn)
}

/// Atomically publishes `bytes` to `path` without replacing an existing target
/// (exclusive sibling temp + `sync_all()` + non-replacing rename + parent `fsync`).
///
/// If `path` already exists (or a concurrent publisher wins the race), the temp
/// file is unlinked and `Err(PersistenceError::AlreadyExists(_))` is returned.
pub fn publish_bytes_no_replace(
    path: &Path,
    bytes: &[u8],
    options: &AtomicWriteOptions,
) -> Result<(), PersistenceError> {
    let (parent_path, target_name) = split_parent_and_name(path, options.create_parents)?;
    let temp_name = next_temp_name(&target_name);

    #[cfg(unix)]
    {
        let dir = crate::fs::unix::UnixStableDirectory::open(&parent_path)?;
        let mode = options.unix_mode.unwrap_or(0o600);
        let mut temp_file = dir.create_exclusive_temp(&temp_name, mode)?;
        let write_result = temp_file
            .write_all(bytes)
            .and_then(|()| temp_file.sync_all())
            .map_err(|error| {
                PersistenceError::Io(format!("publish temp write/sync failed: {error}"))
            });
        drop(temp_file);
        if let Err(error) = write_result {
            let _ = dir.unlink_at(&temp_name, false);
            return Err(error);
        }
        let rename_res = dir.rename_no_replace_at(&temp_name, &dir, &target_name);
        if let Err(error) = rename_res {
            let _ = dir.unlink_at(&temp_name, false);
            return Err(error);
        }
        if options.sync_parent {
            dir.sync_all().map_err(|error| {
                PersistenceError::WriteIndeterminate(format!(
                    "parent directory fsync failed after publish_bytes_no_replace {}: {error}",
                    path.display()
                ))
            })?;
        }
        Ok(())
    }

    #[cfg(windows)]
    {
        use std::ffi::OsStr;
        use std::fs::OpenOptions;
        use std::os::windows::fs::OpenOptionsExt;

        let corpus_dir = crate::fs::CorpusDirectory::open(&parent_path)
            .map_err(|error| PersistenceError::Io(error.to_string()))?;
        let temp_path = parent_path.join(&temp_name);
        let mut temp_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .custom_flags(0x0020_0000)
            .open(&temp_path)
            .map_err(|error| {
                PersistenceError::Io(format!("create publish temp failed: {error}"))
            })?;
        let write_result = temp_file
            .write_all(bytes)
            .and_then(|()| temp_file.sync_all())
            .map_err(|error| {
                PersistenceError::Io(format!("publish temp write/sync failed: {error}"))
            });
        drop(temp_file);
        if let Err(error) = write_result {
            let _ = std::fs::remove_file(&temp_path);
            return Err(error);
        }
        if let Err(error) = crate::fs::rename_no_replace(
            &corpus_dir,
            OsStr::new(&temp_name),
            &corpus_dir,
            OsStr::new(&target_name),
        ) {
            let _ = std::fs::remove_file(&temp_path);
            let exists = parent_path.join(&target_name).exists();
            if exists {
                return Err(PersistenceError::AlreadyExists(format!(
                    "target {} already exists",
                    path.display()
                )));
            }
            return Err(PersistenceError::Io(format!(
                "Windows publish_bytes_no_replace failed: {error}"
            )));
        }
        if options.sync_parent {
            corpus_dir
                .sync_all()
                .map_err(|error| PersistenceError::WriteIndeterminate(error.to_string()))?;
        }
        Ok(())
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = (parent_path, target_name, temp_name, bytes);
        Err(PersistenceError::UnsupportedFilesystem(
            "publish_bytes_no_replace is unsupported on this platform".into(),
        ))
    }
}

/// Multi-file atomic staging directory (`<final_name>.partial-<uuid>`) published
/// with a verified 64-byte lowercase SHA-256 completion marker (`unit` or caller-specified).
///
/// Dropping an uncommitted `AtomicStageDir` safely cleans up the staging directory
/// without touching `<parent>/<final_name>`.
pub struct AtomicStageDir {
    parent: PathBuf,
    final_name: String,
    stage_name: String,
    stage_path: PathBuf,
    committed: bool,
}

impl AtomicStageDir {
    /// Exclusively creates `<parent>/<final_name>.partial-<uuid>` (mode `0o700` on Unix).
    pub fn create(parent: &Path, final_name: &str) -> Result<Self, PersistenceError> {
        if final_name.is_empty()
            || final_name == "."
            || final_name == ".."
            || final_name.contains('/')
            || final_name.contains('\\')
            || final_name.contains('\0')
        {
            return Err(PersistenceError::InvalidConfig(format!(
                "stage final_name {final_name:?} must be a single literal component"
            )));
        }

        let stage_name = format!("{final_name}.partial-{}", uuid::Uuid::new_v4());

        #[cfg(unix)]
        let abs_parent = {
            let abs = if parent.is_absolute() {
                parent.to_path_buf()
            } else {
                std::path::absolute(parent).map_err(|error| {
                    PersistenceError::InvalidConfig(format!(
                        "normalize stage parent failed: {error}"
                    ))
                })?
            };
            let dir = crate::fs::unix::UnixStableDirectory::open(&abs)?;
            let _child = dir.create_dir_private(&stage_name)?;
            abs
        };

        #[cfg(windows)]
        let abs_parent = {
            let abs = crate::fs::windows_lexical_absolute(parent)
                .map_err(PersistenceError::InvalidConfig)?;
            let _guard = crate::fs::windows::WindowsStableDirectory::open(&abs)
                .map_err(PersistenceError::Io)?;
            std::fs::create_dir(abs.join(&stage_name)).map_err(|error| {
                PersistenceError::Io(format!("create staging directory failed: {error}"))
            })?;
            abs
        };

        #[cfg(not(any(unix, windows)))]
        let abs_parent: PathBuf = {
            return Err(PersistenceError::UnsupportedFilesystem(
                "AtomicStageDir is unsupported on this platform".into(),
            ));
        };

        let stage_path = abs_parent.join(&stage_name);
        Ok(Self {
            parent: abs_parent,
            final_name: final_name.to_owned(),
            stage_name,
            stage_path,
            committed: false,
        })
    }

    /// Returns the staging directory path where callers write member files.
    pub fn stage_path(&self) -> &Path {
        &self.stage_path
    }

    /// Returns the final destination directory path (`<parent>/<final_name>`).
    pub fn final_path(&self) -> PathBuf {
        self.parent.join(&self.final_name)
    }

    /// Writes the 64-byte lowercase SHA-256 completion marker (defaults to `"unit"`
    /// when called via [`Self::commit_unit`]), fsyncs the marker and staging directory,
    /// atomically publishes `stage_path -> <parent>/<final_name>` without replacement,
    /// and fsyncs `parent`.
    pub fn commit_with_marker(
        mut self,
        marker_name: &str,
        sha256_hex: &str,
    ) -> Result<(), PersistenceError> {
        if !alfars_core::ids::is_valid_sha256_hex(sha256_hex) {
            return Err(PersistenceError::Integrity(
                "stage completion marker must be a 64-character lowercase SHA-256 hex string"
                    .into(),
            ));
        }
        if marker_name.is_empty()
            || marker_name == "."
            || marker_name == ".."
            || marker_name.contains('/')
            || marker_name.contains('\\')
            || marker_name.contains('\0')
        {
            return Err(PersistenceError::InvalidConfig(format!(
                "stage marker name {marker_name:?} must be a single literal component"
            )));
        }

        #[cfg(unix)]
        {
            let parent_dir = crate::fs::unix::UnixStableDirectory::open(&self.parent)?;
            let stage_dir = parent_dir.open_child_dir(&self.stage_name)?;
            let mut marker = stage_dir.create_exclusive_temp(marker_name, 0o600)?;
            marker
                .write_all(sha256_hex.as_bytes())
                .and_then(|()| marker.sync_all())
                .map_err(|error| {
                    PersistenceError::Io(format!("stage marker write/sync failed: {error}"))
                })?;
            drop(marker);
            stage_dir.sync_all()?;
            drop(stage_dir);

            parent_dir.rename_no_replace_at(&self.stage_name, &parent_dir, &self.final_name)?;
            self.committed = true;
            parent_dir.sync_all().map_err(|error| {
                PersistenceError::WriteIndeterminate(format!(
                    "parent directory fsync failed after committing stage dir {}: {error}",
                    self.final_name
                ))
            })?;
            Ok(())
        }

        #[cfg(windows)]
        {
            use std::ffi::OsStr;
            use std::fs::OpenOptions;
            use std::os::windows::fs::OpenOptionsExt;

            let parent_dir = crate::fs::CorpusDirectory::open(&self.parent)
                .map_err(|error| PersistenceError::Io(error.to_string()))?;
            let marker_path = self.stage_path.join(marker_name);
            let mut marker = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .custom_flags(0x0020_0000)
                .open(&marker_path)
                .map_err(|error| {
                    PersistenceError::Io(format!("stage marker create failed: {error}"))
                })?;
            marker
                .write_all(sha256_hex.as_bytes())
                .and_then(|()| marker.sync_all())
                .map_err(|error| {
                    PersistenceError::Io(format!("stage marker write/sync failed: {error}"))
                })?;
            drop(marker);
            crate::fs::sync_directory(&self.stage_path)
                .map_err(|error| PersistenceError::Io(error.to_string()))?;

            if let Err(error) = crate::fs::rename_no_replace(
                &parent_dir,
                OsStr::new(&self.stage_name),
                &parent_dir,
                OsStr::new(&self.final_name),
            ) {
                if self.parent.join(&self.final_name).exists() {
                    return Err(PersistenceError::AlreadyExists(format!(
                        "stage destination {} already exists",
                        self.final_name
                    )));
                }
                return Err(PersistenceError::Io(format!(
                    "Windows stage commit rename failed: {error}"
                )));
            }
            self.committed = true;
            parent_dir
                .sync_all()
                .map_err(|error| PersistenceError::WriteIndeterminate(error.to_string()))?;
            Ok(())
        }

        #[cfg(not(any(unix, windows)))]
        {
            Err(PersistenceError::UnsupportedFilesystem(
                "AtomicStageDir commit is unsupported on this platform".into(),
            ))
        }
    }

    /// Commits using the standard `"unit"` 64-byte SHA-256 completion marker.
    pub fn commit_unit(self, sha256_hex: &str) -> Result<(), PersistenceError> {
        self.commit_with_marker("unit", sha256_hex)
    }
}

impl Drop for AtomicStageDir {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        #[cfg(unix)]
        {
            if let Ok(parent_dir) = crate::fs::unix::UnixStableDirectory::open(&self.parent)
                && let Ok(stage_dir) = parent_dir.open_child_dir(&self.stage_name)
            {
                let _ = remove_flat_stage_dir_unix(&parent_dir, &stage_dir, &self.stage_name);
            }
        }
        #[cfg(windows)]
        {
            let _ = remove_flat_stage_dir_windows(&self.stage_path);
        }
    }
}

#[cfg(unix)]
fn remove_flat_stage_dir_unix(
    parent_dir: &crate::fs::unix::UnixStableDirectory,
    stage_dir: &crate::fs::unix::UnixStableDirectory,
    stage_name: &str,
) -> Result<u64, PersistenceError> {
    let children = stage_dir.read_dir_entries()?;
    let mut reclaimed = 0u64;
    for child in &children {
        let meta = stage_dir.stat_nofollow(child)?;
        if !meta.is_file || meta.nlink != 1 {
            return Err(PersistenceError::Integrity(format!(
                "staging directory {stage_name:?} contains non-regular or hard-linked child {child:?}"
            )));
        }
        reclaimed = reclaimed.saturating_add(meta.size);
    }
    for child in &children {
        stage_dir.unlink_at(child, false)?;
    }
    parent_dir.unlink_at(stage_name, true)?;
    Ok(reclaimed)
}

#[cfg(windows)]
fn remove_flat_stage_dir_windows(stage_path: &Path) -> Result<u64, PersistenceError> {
    let mut reclaimed = 0u64;
    let entries = std::fs::read_dir(stage_path)
        .map_err(|error| PersistenceError::Io(format!("read staging dir failed: {error}")))?;
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry
            .map_err(|error| PersistenceError::Io(format!("read staging entry failed: {error}")))?;
        let meta = std::fs::symlink_metadata(entry.path())
            .map_err(|error| PersistenceError::Io(format!("stat staging child failed: {error}")))?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(PersistenceError::Integrity(
                "staging directory contains symlink or non-regular child".into(),
            ));
        }
        reclaimed = reclaimed.saturating_add(meta.len());
        names.push(entry.path());
    }
    for child in names {
        std::fs::remove_file(&child).map_err(|error| {
            PersistenceError::Io(format!("remove staging child failed: {error}"))
        })?;
    }
    std::fs::remove_dir(stage_path)
        .map_err(|error| PersistenceError::Io(format!("remove staging dir failed: {error}")))?;
    Ok(reclaimed)
}

/// Caller-declared physical filename pattern matching crash-residual entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StaleEntryPattern {
    /// Exact reserved temp filenames (e.g., `[".head.tmp", ".namespace-head.tmp"]`).
    ExactNames(Vec<String>),
    /// Prefix + suffix match (e.g., prefix `".state-v2."`, suffix `".tmp"`).
    PrefixSuffix { prefix: String, suffix: String },
    /// Prefix match for files or staging directories (e.g., `".tmp"`, `".partial-"`).
    Prefix(String),
    /// Staging directories containing `.partial-` or starting with a given prefix.
    StagingDirPrefix(String),
}

impl StaleEntryPattern {
    fn matches(&self, name: &str) -> bool {
        match self {
            Self::ExactNames(names) => names.iter().any(|candidate| candidate == name),
            Self::PrefixSuffix { prefix, suffix } => {
                name.len() >= prefix.len().saturating_add(suffix.len())
                    && name.starts_with(prefix.as_str())
                    && name.ends_with(suffix.as_str())
            }
            Self::Prefix(prefix) => name.starts_with(prefix.as_str()),
            Self::StagingDirPrefix(prefix) => {
                name.starts_with(prefix.as_str()) || name.contains(".partial-")
            }
        }
    }
}

/// Configuration for two-phase no-follow crash-residual cleanup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaleCleanupConfig {
    pub patterns: Vec<StaleEntryPattern>,
    pub max_entries: usize,
    pub reject_foreign_entries: bool,
    pub max_file_bytes: Option<u64>,
    pub min_age: Duration,
    pub allow_remove_symlink_entry: bool,
}

/// Summary returned by stale crash-residual cleanup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StaleCleanupReport {
    pub entries_scanned: usize,
    pub files_removed: usize,
    pub dirs_removed: usize,
    pub bytes_reclaimed: u64,
}

/// Safely cleans up crash-residual `.tmp` / `.partial-*` entries inside `dir`
/// whose names start with any prefix in `prefixes` (or contain `".partial-"` if
/// `".partial-"` is listed in `prefixes`) and whose modification time is at least
/// `min_age` old.
///
/// Validates all candidates before the first unlink, never follows symlinks,
/// rejects hard-linked files (`nlink > 1`), and calls `sync_directory(dir)` when
/// any entry is removed.
pub fn cleanup_stale_entries(
    dir: &Path,
    prefixes: &[&str],
    min_age: Duration,
) -> Result<StaleCleanupReport, PersistenceError> {
    if prefixes.is_empty() {
        return Err(PersistenceError::InvalidConfig(
            "cleanup_stale_entries requires at least one prefix".into(),
        ));
    }
    let mut patterns = Vec::with_capacity(prefixes.len());
    for &prefix in prefixes {
        if prefix.is_empty() {
            return Err(PersistenceError::InvalidConfig(
                "cleanup prefix must not be empty".into(),
            ));
        }
        if prefix == ".partial-" {
            patterns.push(StaleEntryPattern::StagingDirPrefix(prefix.to_owned()));
        } else {
            patterns.push(StaleEntryPattern::Prefix(prefix.to_owned()));
        }
    }
    let config = StaleCleanupConfig {
        patterns,
        max_entries: DEFAULT_MAX_CLEANUP_ENTRIES,
        reject_foreign_entries: false,
        max_file_bytes: None,
        min_age,
        allow_remove_symlink_entry: false,
    };
    cleanup_stale_entries_nofollow(dir, &config)
}

/// Generalized two-phase descriptor-anchored crash-residual cleanup.
///
/// Phase 1 scans and validates the **entire** deletion roster before the first
/// unlink (aborts with zero mutations if any candidate fails safety/limit checks).
/// Phase 2 removes validated files and flat staging directories relative to the
/// anchored directory descriptor and calls `sync_all()` if any entry was removed.
pub fn cleanup_stale_entries_nofollow(
    root: &Path,
    config: &StaleCleanupConfig,
) -> Result<StaleCleanupReport, PersistenceError> {
    if config.max_entries == 0 {
        return Err(PersistenceError::InvalidConfig(
            "StaleCleanupConfig::max_entries must be strictly positive".into(),
        ));
    }

    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| PersistenceError::Internal(format!("system clock before epoch: {error}")))?
        .as_secs();
    let min_age_secs = config.min_age.as_secs();

    #[cfg(unix)]
    {
        enum Candidate {
            File {
                name: String,
                bytes: u64,
            },
            FlatDir {
                name: String,
                children: Vec<String>,
                bytes: u64,
            },
        }

        let dir = crate::fs::unix::UnixStableDirectory::open(root)?;
        let entries = dir.read_dir_entries()?;
        if entries.len() > config.max_entries {
            return Err(PersistenceError::LimitExceeded(format!(
                "stale cleanup directory entry count {} exceeds limit {}",
                entries.len(),
                config.max_entries
            )));
        }

        // Phase 1: Complete pre-validation roster with zero mutations.
        let mut candidates = Vec::new();
        for name in &entries {
            let matched = config.patterns.iter().any(|p| p.matches(name));
            if !matched {
                if config.reject_foreign_entries {
                    return Err(PersistenceError::Integrity(format!(
                        "unexpected foreign entry {name:?} in closed cleanup directory"
                    )));
                }
                continue;
            }
            let meta = dir.stat_nofollow(name)?;
            if min_age_secs > 0 {
                let mtime_u64 = u64::try_from(meta.mtime_secs).unwrap_or(0);
                if now_secs.saturating_sub(mtime_u64) < min_age_secs {
                    continue;
                }
            }
            if meta.is_symlink {
                if config.allow_remove_symlink_entry {
                    candidates.push(Candidate::File {
                        name: name.clone(),
                        bytes: 0,
                    });
                    continue;
                }
                return Err(PersistenceError::Integrity(format!(
                    "stale cleanup refused symlink entry {name:?}"
                )));
            }
            if meta.is_file {
                if meta.nlink != 1 {
                    return Err(PersistenceError::Integrity(format!(
                        "stale cleanup refused hard-linked file {name:?} (nlink={})",
                        meta.nlink
                    )));
                }
                if let Some(max_bytes) = config.max_file_bytes
                    && meta.size > max_bytes
                {
                    return Err(PersistenceError::LimitExceeded(format!(
                        "stale file {name:?} size {} exceeds limit {max_bytes}",
                        meta.size
                    )));
                }
                candidates.push(Candidate::File {
                    name: name.clone(),
                    bytes: meta.size,
                });
            } else if meta.is_dir {
                let child_dir = dir.open_child_dir(name)?;
                let children = child_dir.read_dir_entries()?;
                if children.len() > config.max_entries {
                    return Err(PersistenceError::LimitExceeded(format!(
                        "staging directory {name:?} child count {} exceeds limit {}",
                        children.len(),
                        config.max_entries
                    )));
                }
                let mut dir_bytes = 0u64;
                for child in &children {
                    let cmeta = child_dir.stat_nofollow(child)?;
                    if cmeta.is_symlink || !cmeta.is_file || cmeta.nlink != 1 {
                        return Err(PersistenceError::Integrity(format!(
                            "staging directory {name:?} contains unsafe child {child:?}"
                        )));
                    }
                    dir_bytes = dir_bytes.saturating_add(cmeta.size);
                }
                candidates.push(Candidate::FlatDir {
                    name: name.clone(),
                    children,
                    bytes: dir_bytes,
                });
            } else {
                return Err(PersistenceError::Integrity(format!(
                    "stale cleanup refused special filesystem entry {name:?}"
                )));
            }
        }

        // Phase 2: Revalidated descriptor-relative deletion.
        let mut report = StaleCleanupReport {
            entries_scanned: entries.len(),
            files_removed: 0,
            dirs_removed: 0,
            bytes_reclaimed: 0,
        };
        for candidate in candidates {
            match candidate {
                Candidate::File { name, bytes } => {
                    dir.unlink_at(&name, false)?;
                    report.files_removed += 1;
                    report.bytes_reclaimed = report.bytes_reclaimed.saturating_add(bytes);
                }
                Candidate::FlatDir {
                    name,
                    children,
                    bytes,
                } => {
                    let child_dir = dir.open_child_dir(&name)?;
                    let current_children = child_dir.read_dir_entries()?;
                    if current_children != children {
                        return Err(PersistenceError::Integrity(format!(
                            "staging directory {name:?} mutated during cleanup"
                        )));
                    }
                    for child in &children {
                        child_dir.unlink_at(child, false)?;
                    }
                    drop(child_dir);
                    dir.unlink_at(&name, true)?;
                    report.dirs_removed += 1;
                    report.bytes_reclaimed = report.bytes_reclaimed.saturating_add(bytes);
                }
            }
        }
        if report.files_removed > 0 || report.dirs_removed > 0 {
            dir.sync_all()?;
        }
        Ok(report)
    }

    #[cfg(windows)]
    {
        let abs_root =
            crate::fs::windows_lexical_absolute(root).map_err(PersistenceError::InvalidConfig)?;
        let dir_guard = crate::fs::windows::WindowsStableDirectory::open(&abs_root)
            .map_err(PersistenceError::Io)?;
        let mut names = Vec::new();
        for entry in std::fs::read_dir(&abs_root)
            .map_err(|error| PersistenceError::Io(format!("read_dir failed: {error}")))?
        {
            let entry = entry
                .map_err(|error| PersistenceError::Io(format!("read_dir entry failed: {error}")))?;
            let name = entry
                .file_name()
                .to_str()
                .map(ToOwned::to_owned)
                .ok_or_else(|| {
                    PersistenceError::Integrity("directory contains non-UTF-8 entry".into())
                })?;
            names.push(name);
        }
        names.sort_unstable();
        if names.len() > config.max_entries {
            return Err(PersistenceError::LimitExceeded(format!(
                "stale cleanup entry count {} exceeds limit {}",
                names.len(),
                config.max_entries
            )));
        }

        let mut files = Vec::new();
        let mut dirs = Vec::new();
        for name in &names {
            let matched = config.patterns.iter().any(|p| p.matches(name));
            if !matched {
                if config.reject_foreign_entries {
                    return Err(PersistenceError::Integrity(format!(
                        "unexpected foreign entry {name:?}"
                    )));
                }
                continue;
            }
            let full = abs_root.join(name);
            let meta = std::fs::symlink_metadata(&full).map_err(|error| {
                PersistenceError::Io(format!("symlink_metadata failed: {error}"))
            })?;
            if min_age_secs > 0 {
                let mtime_secs = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                if now_secs.saturating_sub(mtime_secs) < min_age_secs {
                    continue;
                }
            }
            if meta.file_type().is_symlink() {
                if config.allow_remove_symlink_entry {
                    files.push((full, 0u64));
                    continue;
                }
                return Err(PersistenceError::Integrity(format!(
                    "stale cleanup refused symlink/reparse entry {name:?}"
                )));
            }
            if meta.is_file() {
                if let Some(max_bytes) = config.max_file_bytes
                    && meta.len() > max_bytes
                {
                    return Err(PersistenceError::LimitExceeded(format!(
                        "stale file {name:?} size {} exceeds limit {max_bytes}",
                        meta.len()
                    )));
                }
                files.push((full, meta.len()));
            } else if meta.is_dir() {
                dirs.push(full);
            } else {
                return Err(PersistenceError::Integrity(format!(
                    "stale cleanup refused special entry {name:?}"
                )));
            }
        }

        let mut report = StaleCleanupReport {
            entries_scanned: names.len(),
            files_removed: 0,
            dirs_removed: 0,
            bytes_reclaimed: 0,
        };
        for (file_path, len) in files {
            std::fs::remove_file(&file_path).map_err(|error| {
                PersistenceError::Io(format!("remove stale file failed: {error}"))
            })?;
            report.files_removed += 1;
            report.bytes_reclaimed = report.bytes_reclaimed.saturating_add(len);
        }
        for dir_path in dirs {
            let reclaimed = remove_flat_stage_dir_windows(&dir_path)?;
            report.dirs_removed += 1;
            report.bytes_reclaimed = report.bytes_reclaimed.saturating_add(reclaimed);
        }
        dir_guard
            .revalidate()
            .map_err(PersistenceError::Integrity)?;
        if report.files_removed > 0 || report.dirs_removed > 0 {
            dir_guard.sync_all().map_err(PersistenceError::Io)?;
        }
        Ok(report)
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = (root, config, now_secs, min_age_secs);
        Err(PersistenceError::UnsupportedFilesystem(
            "stale cleanup is unsupported on this platform".into(),
        ))
    }
}

/// Safely removes a single crash-residual entry `name` relative to an
/// already-anchored Unix directory file descriptor without following symlinks.
///
/// - Missing entry: returns `Ok(false)`.
/// - Single-link regular file: unlinks via `unlinkat` and returns `Ok(true)`.
/// - Symlink: unlinks the link entry itself when `allow_symlink == true`, or
///   fails closed with `PersistenceError::Integrity` otherwise.
/// - Hard-linked regular file (`nlink != 1`) or non-regular/non-symlink type:
///   fails closed with `PersistenceError::Integrity`.
#[cfg(unix)]
pub fn remove_stale_file_at_fd(
    dir_fd: std::os::fd::BorrowedFd<'_>,
    name: &str,
    allow_symlink: bool,
) -> Result<bool, PersistenceError> {
    crate::fs::unix::unlink_stale_entry_at_fd(dir_fd, name, allow_symlink)
}

#[cfg(unix)]
fn inspect_closed_staging_dir_unix<FFile>(
    root_dir: &crate::fs::unix::UnixStableDirectory,
    dir_name: &str,
    validate_file_name: &FFile,
) -> Result<Vec<(String, u64)>, PersistenceError>
where
    FFile: Fn(&str) -> Result<(), PersistenceError>,
{
    let meta = root_dir.stat_nofollow(dir_name)?;
    if !meta.is_dir {
        return Err(PersistenceError::Integrity(format!(
            "staging entry {dir_name:?} is not a direct directory"
        )));
    }
    let child_dir = root_dir.open_child_dir(dir_name)?;
    let entries = child_dir.read_dir_entries()?;
    let mut files = Vec::with_capacity(entries.len());
    for file_name in entries {
        validate_file_name(&file_name)?;
        let fmeta = child_dir.stat_nofollow(&file_name)?;
        if !fmeta.is_file || fmeta.nlink != 1 {
            return Err(PersistenceError::Integrity(format!(
                "staging file {file_name:?} is not a single-link regular file"
            )));
        }
        files.push((file_name, fmeta.size));
    }
    Ok(files)
}

/// Two-phase, no-follow reclamation of closed-shape flat staging directories
/// under `root` (or a single named child when `only_dir` is `Some`).
///
/// Callers supply domain-neutral or caller-owned naming predicates
/// (`validate_dir_name`, `validate_file_name`). Phase 1 validates every targeted
/// directory and child file (rejecting symlinks, non-regular entries, hard links,
/// and foreign names) **before** the first unlink. Phase 2 revalidates and removes
/// each child file and empty directory, then `fsync`s `root`.
pub fn cleanup_closed_staging_dirs_nofollow<FDir, FFile>(
    root: &Path,
    only_dir: Option<&str>,
    validate_dir_name: FDir,
    validate_file_name: FFile,
) -> Result<StaleCleanupReport, PersistenceError>
where
    FDir: Fn(&str) -> Result<(), PersistenceError>,
    FFile: Fn(&str) -> Result<(), PersistenceError>,
{
    #[cfg(unix)]
    {
        let abs_root = if root.is_absolute() {
            root.to_path_buf()
        } else {
            std::path::absolute(root).map_err(|error| {
                PersistenceError::InvalidConfig(format!(
                    "normalize staging cleanup root failed: {error}"
                ))
            })?
        };
        let root_dir = crate::fs::unix::UnixStableDirectory::open(&abs_root)?;
        let (entries_scanned, targets) = if let Some(dir_name) = only_dir {
            validate_dir_name(dir_name)?;
            match inspect_closed_staging_dir_unix(&root_dir, dir_name, &validate_file_name) {
                Ok(files) => (1usize, vec![(dir_name.to_owned(), files)]),
                Err(PersistenceError::NotFound) => return Ok(StaleCleanupReport::default()),
                Err(error) => return Err(error),
            }
        } else {
            let names = root_dir.read_dir_entries()?;
            let scanned = names.len();
            let mut targets = Vec::with_capacity(scanned);
            for name in names {
                validate_dir_name(&name)?;
                let files = inspect_closed_staging_dir_unix(&root_dir, &name, &validate_file_name)?;
                targets.push((name, files));
            }
            (scanned, targets)
        };

        let mut report = StaleCleanupReport {
            entries_scanned,
            files_removed: 0,
            dirs_removed: 0,
            bytes_reclaimed: 0,
        };
        for (dir_name, expected_files) in targets {
            let actual_files =
                inspect_closed_staging_dir_unix(&root_dir, &dir_name, &validate_file_name)?;
            let names_match = actual_files.len() == expected_files.len()
                && actual_files
                    .iter()
                    .zip(&expected_files)
                    .all(|((left, _), (right, _))| left == right);
            if !names_match {
                return Err(PersistenceError::Integrity(format!(
                    "staging directory {dir_name:?} changed after closed-shape validation"
                )));
            }
            let child_dir = root_dir.open_child_dir(&dir_name)?;
            for (file_name, bytes) in expected_files {
                let fmeta = child_dir.stat_nofollow(&file_name)?;
                if !fmeta.is_file || fmeta.nlink != 1 {
                    return Err(PersistenceError::Integrity(format!(
                        "staging file {file_name:?} is not a single-link regular file"
                    )));
                }
                child_dir.unlink_at(&file_name, false)?;
                report.files_removed += 1;
                report.bytes_reclaimed = report.bytes_reclaimed.saturating_add(bytes);
            }
            child_dir.sync_all()?;
            drop(child_dir);
            root_dir.unlink_at(&dir_name, true)?;
            report.dirs_removed += 1;
        }
        root_dir.sync_all()?;
        Ok(report)
    }

    #[cfg(windows)]
    {
        let abs_root =
            crate::fs::windows_lexical_absolute(root).map_err(PersistenceError::InvalidConfig)?;
        let root_guard = crate::fs::windows::WindowsStableDirectory::open(&abs_root)
            .map_err(PersistenceError::Io)?;
        if let Some(dir_name) = only_dir {
            validate_dir_name(dir_name)?;
        }
        let mut entries_scanned = 0usize;
        let mut attempts = Vec::new();
        for entry in std::fs::read_dir(&abs_root)
            .map_err(|error| PersistenceError::Io(format!("read staging root failed: {error}")))?
        {
            let entry = entry.map_err(|error| {
                PersistenceError::Io(format!("read staging root entry failed: {error}"))
            })?;
            entries_scanned += 1;
            let name = entry.file_name().into_string().map_err(|_| {
                PersistenceError::Integrity("non-UTF-8 staging directory name".into())
            })?;
            if only_dir.is_some_and(|only| only != name.as_str()) {
                continue;
            }
            validate_dir_name(&name)?;
            let dir_path = entry.path();
            let guard = crate::fs::windows::WindowsStableDirectory::open(&dir_path)
                .map_err(PersistenceError::Io)?;
            let mut files = Vec::new();
            for file in std::fs::read_dir(&dir_path).map_err(|error| {
                PersistenceError::Io(format!("read staging directory failed: {error}"))
            })? {
                let file = file.map_err(|error| {
                    PersistenceError::Io(format!("read staging child entry failed: {error}"))
                })?;
                let file_name = file.file_name();
                let file_name_str = file_name.to_str().ok_or_else(|| {
                    PersistenceError::Integrity("non-UTF-8 staging file name".into())
                })?;
                validate_file_name(file_name_str)?;
                let file_path = file.path();
                let held = crate::fs::windows::WindowsStableFile::open_deletable_reader(&file_path)
                    .map_err(|error| PersistenceError::Io(error.to_string()))?;
                let file_bytes = held.metadata().map(|meta| meta.len()).unwrap_or(0);
                files.push((file_path, held, file_bytes));
            }
            attempts.push((dir_path, guard, files));
        }

        let mut report = StaleCleanupReport {
            entries_scanned,
            files_removed: 0,
            dirs_removed: 0,
            bytes_reclaimed: 0,
        };
        for (dir_path, guard, files) in attempts {
            for (file_path, held, file_bytes) in files {
                std::fs::remove_file(&file_path).map_err(|error| {
                    PersistenceError::Io(format!("remove staging file failed: {error}"))
                })?;
                drop(held);
                report.files_removed += 1;
                report.bytes_reclaimed = report.bytes_reclaimed.saturating_add(file_bytes);
            }
            guard.sync_all().map_err(PersistenceError::Io)?;
            drop(guard);
            std::fs::remove_dir(&dir_path).map_err(|error| {
                PersistenceError::Io(format!("remove staging directory failed: {error}"))
            })?;
            report.dirs_removed += 1;
        }
        root_guard.sync_all().map_err(PersistenceError::Io)?;
        Ok(report)
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = (root, only_dir, validate_dir_name, validate_file_name);
        Err(PersistenceError::UnsupportedFilesystem(
            "closed staging cleanup is unsupported on this platform".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use super::*;

    #[test]
    fn write_bytes_atomic_replaces_and_rolls_back_on_closure_error() {
        let tmp = tempfile::tempdir().unwrap();
        let target = tmp.path().join("state.bin");
        let opts = AtomicWriteOptions::default();

        write_bytes_atomic(&target, b"version-1", &opts).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"version-1");

        // Failing closure leaves prior content intact and leaves zero temp files.
        let err = write_with_atomic(&target, &opts, |file| {
            file.write_all(b"partial-corrupt").unwrap();
            Err(PersistenceError::Io("injected failure".into()))
        });
        assert!(matches!(err, Err(PersistenceError::Io(_))));
        assert_eq!(std::fs::read(&target).unwrap(), b"version-1");
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 1);

        // Replacement succeeds atomically.
        write_bytes_atomic(&target, b"version-2-longer", &opts).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"version-2-longer");
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 1);
    }

    #[test]
    fn publish_bytes_no_replace_rejects_existing_and_cleans_temp() {
        let tmp = tempfile::tempdir().unwrap();
        let target = tmp.path().join("immutable.bin");
        let opts = AtomicWriteOptions::default();

        publish_bytes_no_replace(&target, b"first-winner", &opts).unwrap();
        assert!(matches!(
            publish_bytes_no_replace(&target, b"second-loser", &opts),
            Err(PersistenceError::AlreadyExists(_))
        ));
        assert_eq!(std::fs::read(&target).unwrap(), b"first-winner");
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 1);
    }

    #[test]
    fn atomic_stage_dir_commits_with_marker_and_cleans_on_drop() {
        let tmp = tempfile::tempdir().unwrap();

        // Uncommitted drop cleans up staging dir safely.
        let uncommitted_path;
        {
            let stage = AtomicStageDir::create(tmp.path(), "unit_a").unwrap();
            uncommitted_path = stage.stage_path().to_path_buf();
            std::fs::write(uncommitted_path.join("payload.bin"), b"draft").unwrap();
            assert!(uncommitted_path.is_dir());
        }
        assert!(!uncommitted_path.exists());
        assert!(!tmp.path().join("unit_a").exists());

        // Invalid hex marker fails closed and drops staging dir.
        let bad_stage = AtomicStageDir::create(tmp.path(), "unit_b").unwrap();
        assert!(matches!(
            bad_stage.commit_unit("not-a-sha256"),
            Err(PersistenceError::Integrity(_))
        ));
        assert!(!tmp.path().join("unit_b").exists());

        // Valid commit atomically publishes directory + 64B marker.
        let stage = AtomicStageDir::create(tmp.path(), "unit_c").unwrap();
        std::fs::write(stage.stage_path().join("data.bin"), b"final-payload").unwrap();
        let digest = format!("{:x}", Sha256::digest(b"final-payload"));
        stage.commit_unit(&digest).unwrap();

        let published = tmp.path().join("unit_c");
        assert!(published.is_dir());
        assert_eq!(
            std::fs::read(published.join("data.bin")).unwrap(),
            b"final-payload"
        );
        assert_eq!(
            std::fs::read_to_string(published.join("unit")).unwrap(),
            digest
        );

        // Second commit to same final_name fails with AlreadyExists.
        let dup_stage = AtomicStageDir::create(tmp.path(), "unit_c").unwrap();
        assert!(matches!(
            dup_stage.commit_unit(&digest),
            Err(PersistenceError::AlreadyExists(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn cleanup_stale_entries_reclaims_tmp_and_partial_and_refuses_symlinks_and_hardlinks() {
        use std::os::unix::fs::symlink;

        let tmp = tempfile::tempdir().unwrap();
        let keep = tmp.path().join("live.bin");
        std::fs::write(&keep, b"keep-me").unwrap();
        std::fs::write(tmp.path().join(".tmp-1"), b"12345").unwrap();
        let partial = tmp.path().join("unit.partial-1234");
        std::fs::create_dir(&partial).unwrap();
        std::fs::write(partial.join("chunk.bin"), b"abcdef").unwrap();

        let report =
            cleanup_stale_entries(tmp.path(), &[".tmp", ".partial-"], Duration::ZERO).unwrap();
        assert_eq!(report.files_removed, 1);
        assert_eq!(report.dirs_removed, 1);
        assert_eq!(report.bytes_reclaimed, 11);
        assert!(keep.exists());
        assert!(!partial.exists());

        // Hard-linked stale file aborts in Phase 1 with ZERO unlinks.
        let stale_a = tmp.path().join(".tmp-good");
        let stale_hl = tmp.path().join(".tmp-hardlink");
        std::fs::write(&stale_a, b"ok").unwrap();
        std::fs::hard_link(&keep, &stale_hl).unwrap();
        assert!(matches!(
            cleanup_stale_entries(tmp.path(), &[".tmp"], Duration::ZERO),
            Err(PersistenceError::Integrity(_))
        ));
        assert!(stale_a.exists());
        std::fs::remove_file(&stale_hl).unwrap();

        // Symlink stale entry aborts in Phase 1 with ZERO unlinks.
        let stale_sym = tmp.path().join(".tmp-sym");
        symlink(&keep, &stale_sym).unwrap();
        assert!(matches!(
            cleanup_stale_entries(tmp.path(), &[".tmp"], Duration::ZERO),
            Err(PersistenceError::Integrity(_))
        ));
        assert!(stale_a.exists());
        std::fs::remove_file(&stale_sym).unwrap();

        // Fresh file skipped when min_age is large.
        let report_age =
            cleanup_stale_entries(tmp.path(), &[".tmp"], Duration::from_secs(3600)).unwrap();
        assert_eq!(report_age.files_removed, 0);
        assert!(stale_a.exists());
    }

    #[cfg(unix)]
    #[test]
    fn closed_staging_dirs_and_fd_stale_file_cleanup_enforce_two_phase_nofollow() {
        use std::os::unix::fs::symlink;

        let tmp = tempfile::tempdir().unwrap();
        let dir = crate::fs::unix::UnixStableDirectory::open(tmp.path()).unwrap();

        // remove_stale_file_at_fd: absent -> false, regular -> true, symlink allowed -> true, hardlink -> Integrity.
        assert!(!remove_stale_file_at_fd(dir.as_fd(), ".head.tmp", true).unwrap());
        std::fs::write(tmp.path().join(".head.tmp"), b"draft").unwrap();
        assert!(remove_stale_file_at_fd(dir.as_fd(), ".head.tmp", true).unwrap());
        assert!(!tmp.path().join(".head.tmp").exists());

        let live = tmp.path().join("live.meta");
        std::fs::write(&live, b"live").unwrap();
        symlink(&live, tmp.path().join(".head.tmp")).unwrap();
        assert!(matches!(
            remove_stale_file_at_fd(dir.as_fd(), ".head.tmp", false),
            Err(PersistenceError::Integrity(_))
        ));
        assert!(remove_stale_file_at_fd(dir.as_fd(), ".head.tmp", true).unwrap());
        assert!(live.exists());

        std::fs::hard_link(&live, tmp.path().join(".head.tmp")).unwrap();
        assert!(matches!(
            remove_stale_file_at_fd(dir.as_fd(), ".head.tmp", true),
            Err(PersistenceError::Integrity(_))
        ));
        std::fs::remove_file(tmp.path().join(".head.tmp")).unwrap();

        // cleanup_closed_staging_dirs_nofollow: validates all before first unlink.
        let staging_root = tmp.path().join("staging");
        std::fs::create_dir(&staging_root).unwrap();
        let good = staging_root.join("attempt-1");
        let bad = staging_root.join("attempt-2");
        std::fs::create_dir(&good).unwrap();
        std::fs::create_dir(&bad).unwrap();
        std::fs::write(good.join("part.run"), b"1234").unwrap();
        std::fs::write(bad.join("foreign.bin"), b"5678").unwrap();

        let validate_dir = |name: &str| {
            if name.starts_with("attempt-") {
                Ok(())
            } else {
                Err(PersistenceError::Integrity("foreign dir".into()))
            }
        };
        let validate_file = |name: &str| {
            if name.ends_with(".run") {
                Ok(())
            } else {
                Err(PersistenceError::Integrity("foreign file".into()))
            }
        };

        // Foreign file in attempt-2 aborts Phase 1 leaving attempt-1 completely untouched.
        assert!(matches!(
            cleanup_closed_staging_dirs_nofollow(&staging_root, None, validate_dir, validate_file),
            Err(PersistenceError::Integrity(_))
        ));
        assert!(good.join("part.run").exists());

        // Single-target cleanup succeeds for attempt-1 and leaves attempt-2 alone.
        let report_one = cleanup_closed_staging_dirs_nofollow(
            &staging_root,
            Some("attempt-1"),
            validate_dir,
            validate_file,
        )
        .unwrap();
        assert_eq!(report_one.dirs_removed, 1);
        assert_eq!(report_one.files_removed, 1);
        assert_eq!(report_one.bytes_reclaimed, 4);
        assert!(!good.exists());
        assert!(bad.exists());

        // Absent single target is a no-op.
        let report_absent = cleanup_closed_staging_dirs_nofollow(
            &staging_root,
            Some("attempt-999"),
            validate_dir,
            validate_file,
        )
        .unwrap();
        assert_eq!(report_absent.dirs_removed, 0);
    }
}
