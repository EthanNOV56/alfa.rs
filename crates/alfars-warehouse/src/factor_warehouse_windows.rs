//! Native NTFS boundary for the existing warehouse protocol (CR-116).
use super::*;
use alfars_core::fs_util::windows_worker_fs::{
    WindowsExecutionError, WindowsExecutionPathShape, WindowsFileIdentity, WindowsNodeKind,
    WindowsStableDirectory, execution_inspect_physical_object, inspect_physical_object,
};
use parquet::file::reader::{ChunkReader, Length};
use std::io::{Seek, SeekFrom};
use std::os::windows::fs::OpenOptionsExt;

const OPEN_REPARSE_POINT: u32 = 0x0020_0000;
const SHARE_READ: u32 = 1;
const SHARE_WRITE: u32 = 2;
const SHARE_DELETE: u32 = 4;
const READ_ATTRIBUTES: u32 = 0x80;
const BACKUP_SEMANTICS: u32 = 0x0200_0000;

fn win_error(error: String) -> io::Error {
    io::Error::other(error)
}

pub(super) fn normalize(path: &Path) -> Result<PathBuf, PersistenceError> {
    if !path.is_absolute() {
        return Err(PersistenceError::UnsupportedFilesystem(
            "warehouse requires an absolute drive path".into(),
        ));
    }
    alfars_core::fs_util::corpus_fs::windows_lexical_absolute(path)
        .map_err(PersistenceError::UnsupportedFilesystem)
}

fn ntfs(path: &Path) -> io::Result<()> {
    let text = path
        .to_str()
        .ok_or_else(|| io::Error::other("non-Unicode warehouse path"))?;
    let drive = &text[..3];
    if winsafe::GetDriveType(Some(drive)) != winsafe::co::DRIVE::FIXED {
        return Err(io::Error::other(
            "warehouse requires a fixed local NTFS volume",
        ));
    }
    let mut name = String::new();
    winsafe::GetVolumeInformation(Some(drive), None, None, None, None, Some(&mut name))
        .map_err(io::Error::other)?;
    if name != "NTFS" {
        return Err(io::Error::other("warehouse requires NTFS"));
    }
    Ok(())
}

pub(super) fn create_dirs(path: &Path) -> io::Result<()> {
    let path = normalize(path).map_err(io::Error::other)?;
    ntfs(&path)?;
    WindowsStableDirectory::create_all(&path)
        .map_err(win_error)?
        .revalidate()
        .map_err(win_error)
}

/// The parent chain and leaf handle stay alive through Parquet decoding, not
/// merely through its preflight. Immutable opens prohibit writes and deletion.
pub(super) struct WarehouseFile {
    file: File,
    parent: Arc<WindowsStableDirectory>,
    identity: WindowsFileIdentity,
}

impl std::fmt::Debug for WarehouseFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WarehouseFile")
            .field("identity", &self.identity)
            .finish()
    }
}

impl WarehouseFile {
    fn open(path: &Path, write: bool, create: bool, share: u32) -> io::Result<Self> {
        let path = normalize(path).map_err(io::Error::other)?;
        let parent = Arc::new(
            WindowsStableDirectory::open(
                path.parent()
                    .ok_or_else(|| io::Error::other("file has no parent"))?,
            )
            .map_err(win_error)?,
        );
        let file = OpenOptions::new()
            .read(true)
            .write(write)
            .create_new(create)
            .share_mode(share)
            .custom_flags(OPEN_REPARSE_POINT)
            .open(&path)?;
        let identity =
            inspect_physical_object(&file, WindowsNodeKind::File, Some(parent.volume_serial()))
                .map_err(win_error)?;
        parent.revalidate().map_err(win_error)?;
        Ok(Self {
            file,
            parent,
            identity,
        })
    }

    pub(super) fn metadata(&self) -> io::Result<fs::Metadata> {
        self.file.metadata()
    }
    pub(super) fn sync_parent(&self) -> Result<(), PersistenceError> {
        self.parent.revalidate().map_err(|e| fs_error(win_error(e)))
    }
    pub(super) fn sync_all(&self) -> io::Result<()> {
        self.file.sync_all()?;
        self.parent.revalidate().map_err(win_error)
    }
    pub(super) fn try_lock(&self) -> Result<(), std::fs::TryLockError> {
        self.file.try_lock()
    }
    fn try_lock_shared(&self) -> Result<(), std::fs::TryLockError> {
        self.file.try_lock_shared()
    }
    pub(super) fn clone_reader(&self) -> io::Result<Self> {
        Ok(Self {
            file: self.file.try_clone()?,
            parent: self.parent.clone(),
            identity: self.identity,
        })
    }

    pub(super) fn execution_read_exact_at(
        &self,
        mut bytes: &mut [u8],
        mut offset: u64,
    ) -> io::Result<()> {
        use std::os::windows::fs::FileExt;
        while !bytes.is_empty() {
            match self.file.seek_read(bytes, offset) {
                Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof)),
                Ok(count) => {
                    offset = offset
                        .checked_add(
                            u64::try_from(count)
                                .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?,
                        )
                        .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
                    bytes = &mut bytes[count..];
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
}
impl Read for WarehouseFile {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        self.file.read(bytes)
    }
}
impl Write for WarehouseFile {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.file.write(bytes)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}
impl Seek for WarehouseFile {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.file.seek(position)
    }
}
impl Length for WarehouseFile {
    fn len(&self) -> u64 {
        Length::len(&self.file)
    }
}
impl ChunkReader for WarehouseFile {
    type T = BufReader<Self>;
    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        let mut reader = self.clone_reader()?;
        reader.seek(SeekFrom::Start(start))?;
        Ok(BufReader::new(reader))
    }
    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<bytes::Bytes> {
        self.file.get_bytes(start, length)
    }
}
pub(super) fn open_file(path: impl AsRef<Path>) -> io::Result<WarehouseFile> {
    WarehouseFile::open(path.as_ref(), false, false, SHARE_READ)
}
pub(super) fn open_checkpoint_head(path: &Path) -> io::Result<WarehouseFile> {
    WarehouseFile::open(path, false, false, SHARE_READ | SHARE_DELETE)
}

pub(super) fn write_checkpoint_head(
    directory: &Path,
    bytes: &[u8],
) -> Result<(), PersistenceError> {
    let parent = WindowsStableDirectory::open(directory).map_err(|e| fs_error(win_error(e)))?;
    let temporary = directory.join(".head.tmp");
    match fs::symlink_metadata(&temporary) {
        Ok(_) => remove_file(&temporary).map_err(fs_error)?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(fs_error(e)),
    }
    let mut file = create_file(&temporary).map_err(fs_error)?;
    file.write_all(bytes).map_err(fs_error)?;
    file.sync_all().map_err(fs_error)?;
    let identity = file.identity;
    drop(file);
    move_file(&temporary, &directory.join("head"), true, identity)?;
    parent.sync_all().map_err(|e| fs_error(win_error(e)))
}
pub(super) fn create_file(path: impl AsRef<Path>) -> io::Result<WarehouseFile> {
    WarehouseFile::open(path.as_ref(), true, true, SHARE_READ)
}
pub(super) fn open_lock(path: &Path, create: bool) -> io::Result<WarehouseFile> {
    if create {
        match WarehouseFile::open(path, true, true, SHARE_READ | SHARE_WRITE) {
            Ok(file) => return Ok(file),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    WarehouseFile::open(path, true, false, SHARE_READ | SHARE_WRITE)
}

#[derive(Debug, Clone)]
pub(super) struct PreparedBinding {
    source: Arc<WarehouseFile>,
    collision: Arc<parking_lot::Mutex<Option<Arc<WarehouseFile>>>>,
}
impl PreparedBinding {
    pub(super) fn open(path: &Path) -> Result<Self, PersistenceError> {
        Ok(Self {
            source: Arc::new(
                WarehouseFile::open(path, false, false, SHARE_READ | SHARE_DELETE)
                    .map_err(fs_error)?,
            ),
            collision: Arc::new(parking_lot::Mutex::new(None)),
        })
    }
    fn check_source(&self, path: &Path) -> Result<(), PersistenceError> {
        let file = open_file(path).map_err(fs_error)?;
        if file.identity != self.source.identity {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}
impl PartialEq for PreparedBinding {
    fn eq(&self, other: &Self) -> bool {
        self.source.identity == other.source.identity
    }
}
impl Eq for PreparedBinding {}

pub(super) fn validate_binding(
    object: &PreparedObject,
    path: &Path,
) -> Result<(), PersistenceError> {
    object.binding.check_source(path)?;
    if object.final_path.exists() {
        let file = WarehouseFile::open(&object.final_path, false, false, SHARE_READ | SHARE_DELETE)
            .map_err(fs_error)?;
        if file.metadata().map_err(fs_error)?.len() != object.byte_len
            || sha256_file(&object.final_path)? != object.file_sha256
        {
            return Err(PersistenceError::Collision(
                "existing immutable object differs".into(),
            ));
        }
        *object.binding.collision.lock() = Some(Arc::new(file));
    }
    Ok(())
}

fn move_file(
    source: &Path,
    target: &Path,
    replace: bool,
    expected: WindowsFileIdentity,
) -> Result<(), PersistenceError> {
    let source_parent = WindowsStableDirectory::open(
        source
            .parent()
            .ok_or_else(|| integrity("source has no parent"))?,
    )
    .map_err(|e| fs_error(win_error(e)))?;
    let target_parent = WindowsStableDirectory::open(
        target
            .parent()
            .ok_or_else(|| integrity("target has no parent"))?,
    )
    .map_err(|e| fs_error(win_error(e)))?;
    if source_parent.volume_serial() != target_parent.volume_serial() {
        return Err(integrity("warehouse move crosses volumes"));
    }
    let source_guard =
        WarehouseFile::open(source, false, false, SHARE_READ | SHARE_DELETE).map_err(fs_error)?;
    if source_guard.identity != expected {
        return Err(PersistenceError::FingerprintMismatch);
    }
    // Rust's safe Windows rename includes the FileRenameInfoEx POSIX fallback,
    // allowing existing head readers to finish reading the predecessor inode.
    // Both branches remain same-volume moves, followed by explicit flushes.
    let result = if replace {
        match WarehouseFile::open(target, false, false, SHARE_READ | SHARE_DELETE) {
            Ok(target_guard) => {
                if target_guard
                    .metadata()
                    .map_err(fs_error)?
                    .permissions()
                    .readonly()
                {
                    return Err(fs_error(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "head target is read-only",
                    )));
                }
                fs::rename(source, target).map_err(fs_error)
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                fs::rename(source, target).map_err(fs_error)
            }
            Err(e) => Err(fs_error(e)),
        }
    } else {
        winsafe::MoveFileEx(
            path_text(source)?,
            Some(path_text(target)?),
            winsafe::co::MOVEFILE::WRITE_THROUGH,
        )
        .map_err(|e| {
            fs_error(io::Error::other(format!(
                "immutable move {} -> {}: {e}",
                source.display(),
                target.display()
            )))
        })
    };
    source_parent
        .revalidate()
        .map_err(|e| fs_error(win_error(e)))?;
    target_parent
        .revalidate()
        .map_err(|e| fs_error(win_error(e)))?;
    result?;
    let final_guard = open_file(target).map_err(fs_error)?;
    if final_guard.identity != expected {
        return Err(PersistenceError::FingerprintMismatch);
    }
    #[cfg(test)]
    if replace
        && target
            .extension()
            .is_some_and(|extension| extension == "head")
        && tests::FAIL_AFTER_REPLACEMENT.with(|armed| armed.replace(false))
    {
        return Err(fs_error(io::Error::other(
            "injected post-replacement flush failure",
        )));
    }
    source_parent
        .sync_all()
        .map_err(|e| fs_error(win_error(e)))?;
    target_parent.sync_all().map_err(|e| fs_error(win_error(e)))
}

pub(super) fn promote_prevalidated_immutable(
    object: &PreparedObject,
) -> Result<(), PersistenceError> {
    create_dirs(
        object
            .final_path
            .parent()
            .ok_or_else(|| integrity("object has no parent"))?,
    )
    .map_err(fs_error)?;
    if object.final_path.exists() {
        let file = open_file(&object.final_path).map_err(fs_error)?;
        let collision = object.binding.collision.lock();
        if file.identity != object.binding.source.identity
            && collision
                .as_ref()
                .is_none_or(|held| held.identity != file.identity)
        {
            return Err(PersistenceError::Conflict(
                "immutable destination appeared after prevalidation; revalidate before retry"
                    .into(),
            ));
        }
        if file.metadata().map_err(fs_error)?.len() != object.byte_len {
            return Err(PersistenceError::FingerprintMismatch);
        }
        return Ok(());
    }
    object.binding.check_source(&object.staged_path)?;
    move_file(
        &object.staged_path,
        &object.final_path,
        false,
        object.binding.source.identity,
    )?;
    object.binding.check_source(&object.final_path)
}
pub(super) fn promote_immutable(object: &PreparedObject) -> Result<(), PersistenceError> {
    validate_prepared_object(object)?;
    promote_prevalidated_immutable(object)
}

pub(super) fn remove_file(path: impl AsRef<Path>) -> io::Result<()> {
    // Hold the parent, reject reparse/hard links, and remove only this leaf.
    let file = WarehouseFile::open(path.as_ref(), false, false, SHARE_READ | SHARE_DELETE)?;
    fs::remove_file(path.as_ref())?;
    file.parent.sync_all().map_err(win_error)
}

impl FactorWarehouseStore {
    pub fn open_with_mode(
        config: &FactorWarehouseConfig,
        mode: WarehouseMode,
    ) -> Result<Self, PersistenceError> {
        config.validate()?;
        let mut config = config.clone();
        config.root = normalize(&config.root)?;
        ntfs(&config.root).map_err(|e| PersistenceError::UnsupportedFilesystem(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(LocalWarehouseInner {
                canonical_root: config.root.clone(),
                config,
                mode,
                coordinator_authority_state: AtomicU8::new(0),
                windows_root: parking_lot::Mutex::new(None),
            }),
        })
    }

    fn bound_root(&self) -> Result<Arc<WindowsStableDirectory>, PersistenceError> {
        let mut slot = self.inner.windows_root.lock();
        if let Some(root) = slot.as_ref() {
            root.revalidate().map_err(|e| fs_error(win_error(e)))?;
            return Ok(root.clone());
        }
        ntfs(&self.inner.canonical_root).map_err(fs_error)?;
        let opened = if self.inner.mode.is_read_only() {
            WindowsStableDirectory::open(&self.inner.canonical_root)
        } else {
            WindowsStableDirectory::create_all(&self.inner.canonical_root)
        };
        let root = Arc::new(opened.map_err(|e| fs_error(win_error(e)))?);
        *slot = Some(root.clone());
        Ok(root)
    }

    pub(crate) fn validate_readonly_root(&self) -> Result<(), PersistenceError> {
        self.inner.config.validate()?;
        let root = self.bound_root()?;
        self.reject_authority_marker()?;
        self.validate_format()?;
        self.validate_heads_directory_shape()?;
        root.revalidate().map_err(|e| fs_error(win_error(e)))
    }

    fn reject_authority_marker(&self) -> Result<(), PersistenceError> {
        match fs::symlink_metadata(self.root_join("distributed-authority-binding-v1")) {
            Ok(_) => Err(PersistenceError::UnsupportedFilesystem(
                "Windows local warehouse cannot open a distributed authority root".into(),
            )),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(fs_error(e)),
        }
    }

    pub fn initialize(&self) -> Result<(), PersistenceError> {
        self.require_writable("initialize")?;
        let root = self.bound_root()?;
        self.reject_authority_marker()?;
        let format_path = self.root_join("format");
        if format_path.exists() {
            self.validate_format()?;
        }
        for relative in [
            "locks",
            "staging/maintenance",
            "objects/artifacts",
            "objects/index",
            "batches",
            "manifests",
            "heads",
        ] {
            create_dirs(&self.root_join(relative)).map_err(fs_error)?;
        }
        for name in [
            "writer.lock",
            "maintenance.lock",
            "distributed-authority.lock",
        ] {
            open_lock(&self.root_join(&format!("locks/{name}")), true)
                .map_err(fs_error)?
                .sync_all()
                .map_err(fs_error)?;
        }
        sync_dir(&self.root_join("locks"))?;
        // Initialization and format installation use the same root writer gate.
        // A routine reopen does not contend with a valid existing writer.
        if !format_path.exists()
            || self
                .read_heads_file_nofollow("publication-generation.meta")?
                .is_none()
            || self.head_entry_exists_nofollow(".publication-generation.tmp")?
            || self.head_entry_exists_nofollow(".namespace-head.tmp")?
        {
            self.with_writer_lock(|| {
                if !format_path.exists() {
                    let temporary = self.root_join(".format.tmp");
                    if temporary.exists() {
                        remove_file(&temporary).map_err(fs_error)?;
                    }
                    let mut file = create_file(&temporary).map_err(fs_error)?;
                    file.write_all(LOCAL_STORE_FORMAT.as_bytes())
                        .map_err(fs_error)?;
                    file.sync_all().map_err(fs_error)?;
                    let identity = file.identity;
                    drop(file);
                    move_file(&temporary, &format_path, false, identity)?;
                }
                self.initialize_publication_generation()
            })?;
        }
        self.validate_format()?;
        self.validate_heads_directory_shape()?;
        self.read_publication_generation()?;
        // A previous rename may have become visible before its directory flush
        // failed. Reopening must finish that durability work before succeeding.
        sync_dir(&self.root_join("heads"))?;
        root.sync_all().map_err(|e| fs_error(win_error(e)))
    }

    fn validate_format(&self) -> Result<(), PersistenceError> {
        let mut bytes = Vec::new();
        open_file(self.root_join("format"))
            .map_err(fs_error)?
            .take(128)
            .read_to_end(&mut bytes)
            .map_err(fs_error)?;
        if bytes != LOCAL_STORE_FORMAT.as_bytes() {
            return Err(integrity("unknown local factor-warehouse format"));
        }
        Ok(())
    }

    fn initialize_publication_generation(&self) -> Result<(), PersistenceError> {
        if self
            .read_heads_file_nofollow("publication-generation.meta")?
            .is_some()
        {
            self.read_publication_generation()?;
            return sync_dir(&self.root_join("heads"));
        }
        let has_heads = fs::read_dir(self.root_join("heads"))
            .map_err(fs_error)?
            .try_fold(false, |found, entry| {
                Ok::<_, PersistenceError>(
                    found
                        || entry
                            .map_err(fs_error)?
                            .file_name()
                            .to_string_lossy()
                            .ends_with(".head"),
                )
            })?;
        let has_content = ["objects/artifacts", "objects/index", "batches", "manifests"]
            .iter()
            .try_fold(false, |found, path| {
                Ok::<_, PersistenceError>(found || content_domain_nonempty(&self.root_join(path))?)
            })?;
        if has_heads || has_content {
            return Err(integrity(
                "nonempty warehouse is missing publication generation",
            ));
        }
        let bytes = serde_json::to_vec(&WarehousePublicationGeneration::new(0)?)
            .map_err(|e| integrity(e.to_string()))?;
        self.write_fixed_head_file(
            &self.publication_generation_path(),
            ".publication-generation.tmp",
            &bytes,
        )
    }

    pub(super) fn with_writer_lock<T>(
        &self,
        operation: impl FnOnce() -> Result<T, PersistenceError>,
    ) -> Result<T, PersistenceError> {
        let root = self.bound_root()?;
        let identity = root.identity();
        let key = PathBuf::from(format!(
            "{}:{}",
            identity.volume_serial, identity.file_index
        ));
        let mutex = {
            let mut map = LOCAL_WRITER_MUTEXES
                .get_or_init(|| StdMutex::new(HashMap::new()))
                .lock()
                .map_err(|_| integrity("writer mutex map poisoned"))?;
            map.entry(key)
                .or_insert_with(|| Arc::new(parking_lot::Mutex::new(())))
                .clone()
        };
        let _process_guard = mutex.try_lock().ok_or(PersistenceError::WriterBusy)?;
        let authority = open_lock(&self.root_join("locks/distributed-authority.lock"), false)
            .map_err(fs_error)?;
        authority
            .try_lock_shared()
            .map_err(|e| lock_error(e, true))?;
        self.reject_authority_marker()?;
        let writer = open_lock(&self.root_join("locks/writer.lock"), false).map_err(fs_error)?;
        writer.try_lock().map_err(|e| lock_error(e, false))?;
        self.validate_heads_directory_shape()?;
        for name in [".publication-generation.tmp", ".namespace-head.tmp"] {
            if self.head_entry_exists_nofollow(name)? {
                remove_file(self.root_join(&format!("heads/{name}"))).map_err(fs_error)?;
            }
        }
        let result = operation();
        root.revalidate().map_err(|e| fs_error(win_error(e)))?;
        result
    }

    fn validate_heads_directory_shape(&self) -> Result<(), PersistenceError> {
        let parent = WindowsStableDirectory::open(&self.root_join("heads"))
            .map_err(|e| fs_error(win_error(e)))?;
        for entry in fs::read_dir(self.root_join("heads")).map_err(fs_error)? {
            let entry = entry.map_err(fs_error)?;
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| integrity("non-Unicode head name"))?;
            if !matches!(
                name.as_str(),
                "publication-generation.meta"
                    | ".publication-generation.tmp"
                    | ".namespace-head.tmp"
            ) && name
                .strip_suffix(".head")
                .is_none_or(|id| validate_sha256_hex(id, "namespace head key").is_err())
            {
                return Err(integrity("heads directory contains a foreign entry"));
            }
            WarehouseFile::open(&entry.path(), false, false, SHARE_READ | SHARE_DELETE)
                .map_err(fs_error)?;
        }
        parent.revalidate().map_err(|e| fs_error(win_error(e)))
    }

    pub(super) fn read_heads_file_nofollow(
        &self,
        name: &str,
    ) -> Result<Option<Vec<u8>>, PersistenceError> {
        let root = self.bound_root()?;
        root.revalidate().map_err(|e| fs_error(win_error(e)))?;
        let path = self.root_join(&format!("heads/{name}"));
        let file = match WarehouseFile::open(&path, false, false, SHARE_READ | SHARE_DELETE) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(fs_error(e)),
        };
        let limit = self.inner.config.max_batch_metadata_bytes as u64;
        if file.metadata().map_err(fs_error)?.len() > limit {
            return Err(integrity("head exceeds metadata bound"));
        }
        let mut bytes = Vec::new();
        file.take(limit + 1)
            .read_to_end(&mut bytes)
            .map_err(fs_error)?;
        if bytes.len() as u64 > limit {
            return Err(integrity("head exceeds metadata bound"));
        }
        Ok(Some(bytes))
    }
    fn head_entry_exists_nofollow(&self, name: &str) -> Result<bool, PersistenceError> {
        match fs::symlink_metadata(self.root_join(&format!("heads/{name}"))) {
            Ok(_) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(fs_error(e)),
        }
    }
    pub(super) fn write_fixed_head_file(
        &self,
        target: &Path,
        temporary_name: &str,
        bytes: &[u8],
    ) -> Result<(), PersistenceError> {
        let Some(target_parent) = target.parent() else {
            return Err(integrity("head publication escapes owner names"));
        };
        if target_parent != self.root_join("heads").as_path()
            || !matches!(
                temporary_name,
                ".publication-generation.tmp" | ".namespace-head.tmp"
            )
        {
            return Err(integrity("head publication escapes owner names"));
        }
        let parent =
            WindowsStableDirectory::open(target_parent).map_err(|e| fs_error(win_error(e)))?;
        let temporary = target.with_file_name(temporary_name);
        if temporary.exists() {
            remove_file(&temporary).map_err(fs_error)?;
        }
        let mut file = create_file(&temporary).map_err(fs_error)?;
        file.write_all(bytes).map_err(fs_error)?;
        file.sync_all().map_err(fs_error)?;
        let identity = file.identity;
        drop(file);
        move_file(&temporary, target, true, identity)?;
        parent.revalidate().map_err(|e| fs_error(win_error(e)))
    }
}
fn lock_error(error: std::fs::TryLockError, authority: bool) -> PersistenceError {
    match error {
        std::fs::TryLockError::WouldBlock if authority => PersistenceError::AuthorityBusy,
        std::fs::TryLockError::WouldBlock => PersistenceError::WriterBusy,
        std::fs::TryLockError::Error(e) => fs_error(e),
    }
}

pub(super) fn cleanup_maintenance_attempts_nofollow(
    root: &Path,
    only: Option<&str>,
) -> Result<(), PersistenceError> {
    let root_guard = WindowsStableDirectory::open(root).map_err(|e| fs_error(win_error(e)))?;
    let mut attempts = Vec::new();
    for entry in fs::read_dir(root).map_err(fs_error)? {
        let entry = entry.map_err(fs_error)?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| integrity("non-Unicode maintenance name"))?;
        if only.is_some_and(|only| only != name) {
            continue;
        }
        validate_maintenance_attempt_name(&name)?;
        let guard =
            WindowsStableDirectory::open(&entry.path()).map_err(|e| fs_error(win_error(e)))?;
        let mut files = Vec::new();
        for file in fs::read_dir(entry.path()).map_err(fs_error)? {
            let file = file.map_err(fs_error)?;
            validate_maintenance_file_name(
                file.file_name()
                    .to_str()
                    .ok_or_else(|| integrity("non-Unicode maintenance file"))?,
            )?;
            let held = WarehouseFile::open(&file.path(), false, false, SHARE_READ | SHARE_DELETE)
                .map_err(fs_error)?;
            files.push((file.path(), held));
        }
        attempts.push((entry.path(), guard, files));
    }
    // Every closed name and physical leaf is validated before the first unlink.
    for (path, guard, files) in attempts {
        for (file, held) in files {
            fs::remove_file(file).map_err(fs_error)?;
            drop(held);
        }
        guard.sync_all().map_err(|e| fs_error(win_error(e)))?;
        drop(guard);
        fs::remove_dir(path).map_err(fs_error)?;
    }
    root_guard.sync_all().map_err(|e| fs_error(win_error(e)))
}
pub(super) fn remove_maintenance_attempt_nofollow(path: &Path) -> Result<(), PersistenceError> {
    cleanup_maintenance_attempts_nofollow(
        path.parent()
            .ok_or_else(|| integrity("maintenance path has no parent"))?,
        Some(
            path.file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| integrity("invalid maintenance name"))?,
        ),
    )
}

#[cfg(test)]
pub(super) fn execution_fail_after_next_head_replacement() {
    tests::FAIL_AFTER_REPLACEMENT.with(|armed| armed.set(true));
}
#[cfg(test)]
mod tests {
    use super::super::local_parquet_tests::{config, context, policy_batch, prepare_w1_batch};
    use super::*;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    thread_local! {
        pub(super) static FAIL_AFTER_REPLACEMENT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    #[test]
    fn execution_windows_initialized_owners_and_generation_match_existing_record() {
        // Production initialization supplies the real filesystem records. This
        // test constructs no financial payload and claims no compiler result.
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("admitted warehouse λ");
        let store = FactorWarehouseStore::open(&config(&root, "execution-native-owners")).unwrap();
        let mut absent =
            alfars_core::resource::AllocationLedger::new(store.config().max_batch_metadata_bytes);
        assert!(matches!(
            store.execution_verify_initialized(&mut absent),
            Err(PersistenceError::NotFound)
        ));
        assert_eq!(absent.current(), 0);
        assert!(!root.exists());
        store.initialize().unwrap();
        let before = store.read_publication_generation().unwrap();
        let mut verification =
            alfars_core::resource::AllocationLedger::new(store.config().max_batch_metadata_bytes);
        store
            .execution_verify_initialized(&mut verification)
            .unwrap();
        assert_eq!(verification.current(), 0);
        let exact = verification.peak();
        let mut exact_ledger = alfars_core::resource::AllocationLedger::new(exact);
        store
            .execution_verify_initialized(&mut exact_ledger)
            .unwrap();
        assert_eq!(exact_ledger.current(), 0);
        let mut short = alfars_core::resource::AllocationLedger::new(exact - 1);
        assert!(matches!(
            store.execution_verify_initialized(&mut short),
            Err(PersistenceError::LimitExceeded(_))
        ));
        assert_eq!(short.current(), 0);
        // This observed boundary is a regression probe, never a production
        // sizing allowance; production admission uses the source-derived graph.
        store
            .with_writer_lock(|| store.advance_execution_publication_generation(&mut verification))
            .unwrap();
        assert_eq!(verification.current(), 0);
        let after = store.read_publication_generation().unwrap();
        assert_eq!(after.generation, before.generation + 1);
        assert_eq!(
            after,
            WarehousePublicationGeneration::new(after.generation).unwrap()
        );
        let fresh = FactorWarehouseStore::open(store.config()).unwrap();
        assert!(fresh.inner.windows_root.lock().is_none());
        fresh
            .execution_verify_initialized(&mut verification)
            .unwrap();
        assert!(fresh.inner.windows_root.lock().is_none());
        assert_eq!(verification.current(), 0);
    }

    #[test]
    fn execution_windows_file_owner_and_same_handle_readback() {
        let directory = tempfile::tempdir().unwrap();
        let store =
            FactorWarehouseStore::open(&config(directory.path(), "execution-native-file")).unwrap();
        store.initialize().unwrap();
        let path = store.publication_generation_path();
        let genuine = fs::read(&path).unwrap();
        let mut ledger =
            alfars_core::resource::AllocationLedger::new(store.config().max_batch_metadata_bytes);
        let file = execution_open_file(&path, &mut ledger).unwrap();
        assert_eq!(ledger.current(), execution_file_owned(&file).unwrap());
        let mut actual = vec![0u8; genuine.len()];
        file.execution_read_exact_at(&mut actual, 0).unwrap();
        assert_eq!(actual, genuine);
        let binding = PreparedBinding::open_execution(&path, &file, &mut ledger).unwrap();
        let binding_owned = execution_add(
            std::mem::size_of::<PreparedBinding>(),
            binding.retained_heap_bytes().unwrap(),
        )
        .unwrap();
        assert_eq!(
            ledger.current(),
            execution_file_owned(&file).unwrap() + binding_owned
        );
        assert!(OpenOptions::new().write(true).open(&path).is_err());
        assert!(fs::rename(&path, path.with_extension("held")).is_err());
        let file_owned = execution_file_owned(&file).unwrap();
        drop(file);
        ledger.release(file_owned);
        drop(binding);
        ledger.release(binding_owned);
        assert_eq!(ledger.current(), 0);
        let absent_path = directory.path().join("heads").join("not-present.head");
        assert!(
            execution_open_checkpoint_head_optional(&absent_path, &mut ledger)
                .unwrap()
                .is_none()
        );
        assert_eq!(ledger.current(), 0);
    }
    #[test]
    fn execution_windows_writer_contends_with_ordinary_and_alias_calls() {
        let directory = tempfile::tempdir().unwrap();
        let store =
            FactorWarehouseStore::open(&config(directory.path(), "execution-writer")).unwrap();
        store.initialize().unwrap();
        let alias_root = PathBuf::from(directory.path().to_string_lossy().to_uppercase());
        let alias = FactorWarehouseStore::open(&config(&alias_root, "execution-writer")).unwrap();
        let mut ledger =
            alfars_core::resource::AllocationLedger::new(store.config().max_batch_metadata_bytes);
        store
            .with_writer_lock(|| {
                assert!(matches!(
                    alias.with_execution_writer_lock(&mut ledger, |_| Ok(())),
                    Err(PersistenceError::WriterBusy)
                ));
                assert_eq!(ledger.current(), 0);
                Ok(())
            })
            .unwrap();
        let file = store
            .with_execution_writer_lock(&mut ledger, |ledger| {
                assert!(matches!(
                    alias.with_writer_lock(|| Ok(())),
                    Err(PersistenceError::WriterBusy)
                ));
                let mut nested = alfars_core::resource::AllocationLedger::new(
                    store.config().max_batch_metadata_bytes,
                );
                assert!(matches!(
                    alias.with_execution_writer_lock(&mut nested, |_| Ok(())),
                    Err(PersistenceError::WriterBusy)
                ));
                assert_eq!(nested.current(), 0);
                // A real operation owner escapes the gate; its charge must remain.
                execution_open_file(&store.publication_generation_path(), ledger)
            })
            .unwrap();
        let owned = execution_file_owned(&file).unwrap();
        assert_eq!(ledger.current(), owned);
        drop(file);
        ledger.release(owned);
        assert_eq!(ledger.current(), 0);
        alias.with_writer_lock(|| Ok(())).unwrap();
        let authority =
            open_lock(&store.root_join("locks/distributed-authority.lock"), false).unwrap();
        authority.try_lock().unwrap();
        assert!(matches!(
            store.with_execution_writer_lock(&mut ledger, |_| Ok(())),
            Err(PersistenceError::AuthorityBusy)
        ));
        assert_eq!(ledger.current(), 0);
        drop(authority);
        store
            .with_execution_writer_lock(&mut ledger, |_| Ok(()))
            .unwrap();
        assert_eq!(ledger.current(), 0);
        let mut gate_probe =
            alfars_core::resource::AllocationLedger::new(store.config().max_batch_metadata_bytes);
        store
            .with_execution_writer_lock(&mut gate_probe, |_| Ok(()))
            .unwrap();
        let mut exact_gate = alfars_core::resource::AllocationLedger::new(gate_probe.peak());
        store
            .with_execution_writer_lock(&mut exact_gate, |_| Ok(()))
            .unwrap();
        let mut short_gate = alfars_core::resource::AllocationLedger::new(gate_probe.peak() - 1);
        assert!(matches!(
            store.with_execution_writer_lock(&mut short_gate, |_| Ok(())),
            Err(PersistenceError::LimitExceeded(_))
        ));
        assert_eq!(short_gate.current(), 0);
    }

    #[test]
    fn execution_windows_streaming_heads_preserves_validation_and_both_cleanups() {
        let directory = tempfile::tempdir().unwrap();
        let store = FactorWarehouseStore::open(&config(directory.path(), "execution-head-cleanup"))
            .unwrap();
        store.initialize().unwrap();
        let source = store.publication_generation_path();
        let first = store.root_join("heads/.publication-generation.tmp");
        let second = store.root_join("heads/.namespace-head.tmp");
        // Crash-temp and negative-name probes copy genuine initializer bytes.
        fs::copy(&source, &first).unwrap();
        fs::copy(&source, &second).unwrap();
        let foreign = store.root_join("heads/foreign-entry");
        fs::copy(&source, &foreign).unwrap();
        let mut ledger =
            alfars_core::resource::AllocationLedger::new(store.config().max_batch_metadata_bytes);
        assert!(
            store
                .with_execution_writer_lock(&mut ledger, |_| Ok(()))
                .is_err()
        );
        assert_eq!(ledger.current(), 0);
        assert!(first.exists() && second.exists());
        fs::remove_file(&foreign).unwrap();
        store
            .with_execution_writer_lock(&mut ledger, |_| Ok(()))
            .unwrap();
        assert_eq!(ledger.current(), 0);
        assert!(!first.exists() && !second.exists());
        fs::hard_link(&source, &second).unwrap();
        assert!(
            store
                .with_execution_writer_lock(&mut ledger, |_| Ok(()))
                .is_err()
        );
        assert!(second.exists());
        fs::remove_file(&second).unwrap();
        {
            use std::os::windows::ffi::OsStringExt;
            let non_unicode = store
                .root_join("heads")
                .join(std::ffi::OsString::from_wide(&[0xd800]));
            fs::copy(&source, &non_unicode).unwrap();
            assert!(
                store
                    .with_execution_writer_lock(&mut ledger, |_| Ok(()))
                    .is_err()
            );
            assert_eq!(ledger.current(), 0);
            fs::remove_file(non_unicode).unwrap();
        }
        store.execution_verify_initialized(&mut ledger).unwrap();
        let marker = store.root_join("distributed-authority-binding-v1");
        fs::copy(&source, &marker).unwrap();
        assert!(matches!(
            store.execution_verify_initialized(&mut ledger),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
        fs::remove_file(&marker).unwrap();
        fs::create_dir(&marker).unwrap();
        assert!(matches!(
            store.execution_verify_initialized(&mut ledger),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
        fs::remove_dir(&marker).unwrap();
        let mut zero = alfars_core::resource::AllocationLedger::new(0);
        assert!(matches!(
            store.with_execution_writer_lock(&mut zero, |_| Ok(())),
            Err(PersistenceError::LimitExceeded(_))
        ));
        assert_eq!(zero.current(), 0);
    }

    #[test]
    fn execution_windows_native_gate_cross_process_drop_release() {
        use std::os::windows::process::CommandExt;
        const ROOT: &str = "ALFARS_EXECUTION_WINDOWS_GATE_ROOT";
        const TEST: &str = "persistence::factor_warehouse::windows::tests::execution_windows_native_gate_cross_process_drop_release";
        if let Some(root) = std::env::var_os(ROOT) {
            let root = PathBuf::from(root);
            let store =
                FactorWarehouseStore::open(&config(&root, "execution-process-gate")).unwrap();
            let mut ledger = alfars_core::resource::AllocationLedger::new(
                store.config().max_batch_metadata_bytes,
            );
            store.execution_verify_initialized(&mut ledger).unwrap();
            store
                .with_execution_writer_lock(&mut ledger, |_| -> Result<(), PersistenceError> {
                    // The harness readiness signal is a copy of actual generated
                    // metadata, outside the admitted operation's owner assertion.
                    fs::copy(
                        store.publication_generation_path(),
                        root.join("child-ready"),
                    )
                    .map_err(fs_error)?;
                    loop {
                        std::thread::sleep(Duration::from_millis(100));
                    }
                })
                .unwrap();
            return;
        }
        let directory = tempfile::tempdir().unwrap();
        let store = FactorWarehouseStore::open(&config(directory.path(), "execution-process-gate"))
            .unwrap();
        store.initialize().unwrap();
        struct ChildGuard(Option<std::process::Child>);
        impl Drop for ChildGuard {
            fn drop(&mut self) {
                if let Some(child) = self.0.as_mut() {
                    // Cleanup must also run during assertion/IO unwinding. A
                    // child already exited or reaped can reject either call;
                    // Drop consumes those errors without a second panic.
                    drop(child.kill());
                    drop(child.wait());
                }
            }
        }
        let mut child = ChildGuard(Some(
            Command::new(std::env::current_exe().unwrap())
                .args([TEST, "--exact", "--test-threads=1"])
                .env(ROOT, directory.path())
                .stdout(Stdio::null())
                .stderr(Stdio::inherit())
                .creation_flags(0x0800_0000)
                .spawn()
                .unwrap(),
        ));
        let deadline = Instant::now() + Duration::from_secs(30);
        while !directory.path().join("child-ready").exists() {
            assert!(
                child.0.as_mut().unwrap().try_wait().unwrap().is_none(),
                "admitted child failed before lock acquisition"
            );
            if Instant::now() > deadline {
                panic!("admitted child did not acquire gate");
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        let mut ledger =
            alfars_core::resource::AllocationLedger::new(store.config().max_batch_metadata_bytes);
        assert!(matches!(
            store.with_writer_lock(|| Ok(())),
            Err(PersistenceError::WriterBusy)
        ));
        assert!(matches!(
            store.with_execution_writer_lock(&mut ledger, |_| Ok(())),
            Err(PersistenceError::WriterBusy)
        ));
        child.0.as_mut().unwrap().kill().unwrap();
        child.0.as_mut().unwrap().wait().unwrap();
        child.0 = None;
        let fresh = FactorWarehouseStore::open(store.config()).unwrap();
        assert!(fresh.inner.windows_root.lock().is_none());
        fresh
            .with_execution_writer_lock(&mut ledger, |_| Ok(()))
            .unwrap();
        assert_eq!(ledger.current(), 0);
        fresh.with_writer_lock(|| Ok(())).unwrap();
    }
    fn family() -> WarehouseForeignId {
        WarehouseForeignId::parse("f".repeat(64)).unwrap()
    }

    fn write_sentinel(path: &Path, bytes: &[u8]) -> io::Result<()> {
        let mut file = create_file(path)?;
        file.write_all(bytes)?;
        file.sync_all()
    }

    fn block_directory_flush(path: &Path) -> File {
        OpenOptions::new()
            .read(true)
            .share_mode(SHARE_READ)
            .custom_flags(0x0200_0000 | OPEN_REPARSE_POINT)
            .open(path)
            .unwrap()
    }

    #[test]
    fn factor_warehouse_windows_visible_metadata_requires_recovery_flush() {
        let directory = tempfile::tempdir().unwrap();
        let store = FactorWarehouseStore::open(&config(directory.path(), "recovery")).unwrap();
        store.initialize().unwrap();
        let heads_blocker = block_directory_flush(&store.root_join("heads"));
        assert!(store.initialize().is_err());
        assert!(
            store
                .with_writer_lock(|| store.initialize_publication_generation())
                .is_err()
        );
        drop(heads_blocker);
        let root_blocker = block_directory_flush(directory.path());
        assert!(store.initialize().is_err());
        drop(root_blocker);
        store.initialize().unwrap();

        FAIL_AFTER_REPLACEMENT.with(|armed| armed.set(true));
        assert!(store.claim_namespace(&family(), &context(1)).is_err());
        let visible = store.read_head().unwrap().unwrap();
        let heads_blocker = block_directory_flush(&store.root_join("heads"));
        assert!(store.claim_namespace(&family(), &context(1)).is_err());
        drop(heads_blocker);
        assert_eq!(
            store.claim_namespace(&family(), &context(1)).unwrap(),
            visible
        );
    }

    #[test]
    fn factor_warehouse_windows_path_admission_and_parent_binding() {
        for value in [
            r"C:\",
            "warehouse",
            r"C:relative",
            r"\\server\warehouse",
            r"\\?\C:\warehouse",
            r"C:\a\..\b",
            r"C:\a\NUL.txt",
            r"C:\a\b:stream",
            r"C:\a\trailing.",
            r"C:\a\trailing ",
        ] {
            assert!(normalize(Path::new(value)).is_err(), "{value}");
        }
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("warehouse space λ").join("nested");
        let store = FactorWarehouseStore::open(&config(&root, "windows-path")).unwrap();
        store.initialize().unwrap();
        assert!(fs::rename(root.parent().unwrap(), directory.path().join("redirected")).is_err());
        let binding = WindowsStableDirectory::open(&root).unwrap();
        let alias =
            WindowsStableDirectory::open(&PathBuf::from(root.to_string_lossy().to_uppercase()))
                .unwrap();
        assert_eq!(binding.identity(), alias.identity());
        let original = root.join("heads/publication-generation.meta");
        fs::hard_link(&original, root.join("heads/.namespace-head.tmp")).unwrap();
        assert!(store.initialize().is_err());
        fs::remove_file(root.join("heads/.namespace-head.tmp")).unwrap();
        write_sentinel(
            &root.join("distributed-authority-binding-v1"),
            b"authority sentinel",
        )
        .unwrap();
        assert!(matches!(
            store.initialize(),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
    }

    #[test]
    fn factor_warehouse_windows_prepared_identity_and_reader_sharing() {
        let directory = tempfile::tempdir().unwrap();
        let store =
            FactorWarehouseStore::open(&config(directory.path(), "windows-handles")).unwrap();
        let head = store.claim_namespace(&family(), &context(1)).unwrap();
        let prepared = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family(), 'a', 2),
            &[],
            &context(2),
        )
        .unwrap();
        let staged = &prepared.batch_object.staged_path;
        assert!(OpenOptions::new().write(true).open(staged).is_err());
        let moved = staged.with_extension("moved");
        fs::rename(staged, &moved).unwrap();
        fs::copy(&moved, staged).unwrap();
        assert!(matches!(
            store.publish_batch(&prepared),
            Err(PersistenceError::FingerprintMismatch)
        ));
        fs::remove_file(staged).unwrap();
        fs::rename(&moved, staged).unwrap();
        store.publish_batch(&prepared).unwrap();
        let final_path = &prepared.batch_object.final_path;
        let reader = open_file(final_path).unwrap();
        assert!(OpenOptions::new().write(true).open(final_path).is_err());
        assert!(fs::rename(final_path, final_path.with_extension("moved")).is_err());
        assert!(
            reader.sync_all().is_err(),
            "a read-only Windows handle must never be used for durability"
        );
        drop(reader);

        let old_head = WarehouseFile::open(
            &store.head_path().unwrap(),
            false,
            false,
            SHARE_READ | SHARE_DELETE,
        )
        .unwrap();
        let current = store.read_head().unwrap().unwrap();
        let next = prepare_w1_batch(
            &store,
            policy_batch(&store, &current, &family(), 'b', 3),
            &[],
            &context(3),
        )
        .unwrap();
        store.publish_batch(&next).unwrap();
        let mut old_bytes = Vec::new();
        old_head
            .take(1024 * 1024)
            .read_to_end(&mut old_bytes)
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<NamespaceHeadRecord>(&old_bytes).unwrap(),
            current
        );
        assert_eq!(store.read_head().unwrap().unwrap().sequence, 2);
        // A third party holding a no-delete-share head makes replacement fail.
        let blocked = open_file(store.head_path().unwrap()).unwrap();
        assert!(store.write_head(&current).is_err());
        drop(blocked);
        store.initialize().unwrap();
        assert_eq!(store.read_head().unwrap().unwrap().sequence, 2);

        // Failure after replacement can expose the successor despite an error.
        // Reopen exact metadata instead of inferring rollback from the result.
        let third = prepare_w1_batch(
            &store,
            policy_batch(&store, &next.successor, &family(), 'd', 4),
            &[],
            &context(4),
        )
        .unwrap();
        FAIL_AFTER_REPLACEMENT.with(|armed| armed.set(true));
        assert!(store.publish_batch(&third).is_err());
        assert_eq!(store.read_head().unwrap().as_ref(), Some(&third.successor));
        let heads_blocker = block_directory_flush(&store.root_join("heads"));
        assert!(store.publish_batch(&third).is_err());
        drop(heads_blocker);
        store.publish_batch(&third).unwrap();
        let reopened = FactorWarehouseStore::open(store.config()).unwrap();
        assert_eq!(reopened.committed_view().unwrap().head(), &third.successor);

        let head_path = store.head_path().unwrap();
        let original_permissions = fs::metadata(&head_path).unwrap().permissions();
        let mut read_only = original_permissions.clone();
        read_only.set_readonly(true);
        fs::set_permissions(&head_path, read_only).unwrap();
        let result = store.write_head(&current);
        fs::set_permissions(&head_path, original_permissions).unwrap();
        assert!(result.is_err());
        store.initialize().unwrap();
        assert_eq!(store.read_head().unwrap().unwrap().sequence, 3);
    }

    #[test]
    fn factor_warehouse_windows_path_reparse_rejected_without_cleanup() {
        use std::os::windows::process::CommandExt;
        let directory = tempfile::tempdir().unwrap();
        let actual = directory.path().join("actual");
        fs::create_dir(&actual).unwrap();
        write_sentinel(&actual.join("sentinel"), b"storage boundary sentinel").unwrap();
        let link = directory.path().join("linked");
        let script = format!(
            "New-Item -ItemType Junction -Path '{}' -Target '{}' -ErrorAction Stop | Out-Null",
            link.to_str().unwrap().replace('\'', "''"),
            actual.to_str().unwrap().replace('\'', "''")
        );
        let output = Command::new("powershell.exe")
            .args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .creation_flags(0x0800_0000)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let store =
            FactorWarehouseStore::open(&config(&link.join("must-not-exist"), "reparse")).unwrap();
        assert!(store.initialize().is_err());
        assert!(!actual.join("must-not-exist").exists());
        assert_eq!(
            fs::read(actual.join("sentinel")).unwrap(),
            b"storage boundary sentinel"
        );
        // Remove only the junction entry; never recursively follow its target.
        fs::remove_dir(link).unwrap();
    }

    #[test]
    fn factor_warehouse_windows_process_lock_and_crash_recovery() {
        const ROOT: &str = "ALFARS_WINDOWS_WAREHOUSE_PROCESS_ROOT";
        const PHASE: &str = "ALFARS_WINDOWS_WAREHOUSE_PROCESS_PHASE";
        const TEST: &str = "persistence::factor_warehouse::windows::tests::factor_warehouse_windows_process_lock_and_crash_recovery";
        if let Ok(root) = std::env::var(ROOT) {
            let root = PathBuf::from(root);
            let phase = std::env::var(PHASE).unwrap();
            let store = FactorWarehouseStore::open(&config(&root, "windows-process")).unwrap();
            let head = store.committed_view().unwrap().head().clone();
            let prepared = prepare_w1_batch(
                &store,
                policy_batch(&store, &head, &family(), 'c', 2),
                &[],
                &context(2),
            )
            .unwrap();
            store
                .with_writer_lock(|| -> Result<(), PersistenceError> {
                    if phase != "locked" {
                        store.advance_publication_generation()?;
                        for object in &prepared.artifacts {
                            promote_prevalidated_immutable(object)?;
                        }
                        promote_prevalidated_immutable(&prepared.batch_object)?;
                        promote_prevalidated_immutable(&prepared.manifest_object)?;
                        let mut all = prepared.artifacts.iter().collect::<Vec<_>>();
                        all.extend([&prepared.batch_object, &prepared.manifest_object]);
                        store.sync_object_directories(&all)?;
                        if phase == "published" {
                            store.write_head(&prepared.successor)?;
                        }
                    }
                    write_sentinel(&root.join("child-ready"), b"storage protocol phase reached")
                        .map_err(fs_error)?;
                    loop {
                        std::thread::sleep(Duration::from_millis(100));
                    }
                })
                .unwrap();
            return;
        }
        for phase in ["locked", "objects", "published"] {
            let directory = tempfile::tempdir().unwrap();
            let store =
                FactorWarehouseStore::open(&config(directory.path(), "windows-process")).unwrap();
            store.claim_namespace(&family(), &context(1)).unwrap();
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args([TEST, "--exact", "--test-threads=1"])
                .env(ROOT, directory.path())
                .env(PHASE, phase)
                .stdout(Stdio::null())
                .stderr(Stdio::inherit())
                .spawn()
                .unwrap();
            let deadline = Instant::now() + Duration::from_secs(30);
            while !directory.path().join("child-ready").exists() {
                assert!(
                    child.try_wait().unwrap().is_none(),
                    "child failed before {phase}"
                );
                if Instant::now() > deadline {
                    child.kill().unwrap();
                    child.wait().unwrap();
                    panic!("child did not reach {phase}");
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            let alias_root = PathBuf::from(directory.path().to_string_lossy().to_uppercase());
            let alias =
                FactorWarehouseStore::open(&config(&alias_root, "windows-process")).unwrap();
            assert!(matches!(
                alias.with_writer_lock(|| Ok(())),
                Err(PersistenceError::WriterBusy)
            ));
            child.kill().unwrap();
            child.wait().unwrap();
            alias.with_writer_lock(|| Ok(())).unwrap();
            let reopened =
                FactorWarehouseStore::open(&config(directory.path(), "windows-process")).unwrap();
            let view = reopened.committed_view().unwrap();
            assert_eq!(view.head().sequence, u64::from(phase == "published"));
            let mut audit = reopened.begin_orphan_audit().unwrap();
            while !audit.next_page(64).unwrap().done {}
            audit.close().unwrap();
        }
    }
}

// CR-183a retained owners; acquisition admission is a separate precondition.
pub(super) fn execution_directory_error(error: WindowsExecutionError) -> PersistenceError {
    match error {
        WindowsExecutionError::Allocation(error) => {
            PersistenceError::LimitExceeded(error.to_string())
        }
        WindowsExecutionError::Capacity(reason) => PersistenceError::LimitExceeded(reason.into()),
        WindowsExecutionError::Io(error) => execution_io_error(error),
        WindowsExecutionError::Filesystem(reason) => fs_error(win_error(reason)),
    }
}

fn execution_io_error(error: io::Error) -> PersistenceError {
    if error.kind() == io::ErrorKind::NotFound {
        PersistenceError::NotFound
    } else {
        fs_error(error)
    }
}

fn execution_charge_windows(
    ledger: &mut alfars_core::resource::AllocationLedger,
    bytes: usize,
) -> Result<(), PersistenceError> {
    ledger
        .charge_capacity("execution Windows file owners", bytes)
        .map_err(|error| PersistenceError::LimitExceeded(error.to_string()))
}

fn execution_window_scope<T>(
    ledger: &mut alfars_core::resource::AllocationLedger,
    operation: impl FnOnce(&mut alfars_core::resource::AllocationLedger) -> Result<T, PersistenceError>,
) -> Result<T, PersistenceError> {
    let start = ledger.current();
    let result = operation(ledger);
    if result.is_err() {
        ledger.release(ledger.current() - start);
    }
    result
}

pub(super) fn execution_identity_scratch_bytes() -> Result<usize, PersistenceError> {
    alfars_core::fs_util::windows_worker_fs::execution_identity_scratch_bytes()
        .map_err(execution_directory_error)
}

pub(super) fn execution_metadata_scratch_bytes() -> Result<usize, PersistenceError> {
    alfars_core::fs_util::windows_worker_fs::execution_metadata_scratch_bytes()
        .map_err(execution_directory_error)
}

pub(super) fn execution_file_length(
    file: &WarehouseFile,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<u64, PersistenceError> {
    let scratch = execution_metadata_scratch_bytes()?;
    execution_charge_windows(ledger, scratch)?;
    let result = file
        .metadata()
        .map(|metadata| metadata.len())
        .map_err(fs_error);
    ledger.release(scratch);
    result
}

fn execution_file_readonly(
    file: &WarehouseFile,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<bool, PersistenceError> {
    let scratch = execution_metadata_scratch_bytes()?;
    execution_charge_windows(ledger, scratch)?;
    let result = file
        .metadata()
        .map(|metadata| metadata.permissions().readonly())
        .map_err(fs_error);
    ledger.release(scratch);
    result
}
pub(super) fn execution_path_shape(
    root: &Path,
    suffix: &[&str],
) -> Result<WindowsExecutionPathShape, PersistenceError> {
    WindowsExecutionPathShape::derive(root, suffix).map_err(execution_directory_error)
}

pub(super) fn execution_path(
    root: &Path,
    suffix: &[&str],
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<PathBuf, PersistenceError> {
    execution_window_scope(ledger, |ledger| {
        let shape = execution_path_shape(root, suffix)?;
        execution_charge_windows(
            ledger,
            execution_add(std::mem::size_of::<PathBuf>(), shape.path_bytes)?,
        )?;
        let mut path = PathBuf::new();
        path.try_reserve_exact(shape.path_bytes)
            .map_err(|_| execution_limit())?;
        execution_charge_windows(
            ledger,
            path.capacity()
                .checked_sub(shape.path_bytes)
                .ok_or_else(execution_limit)?,
        )?;
        path.push(root);
        for component in suffix {
            path.push(component);
        }
        Ok(path)
    })
}

pub(super) fn execution_file_owned(file: &WarehouseFile) -> Result<usize, PersistenceError> {
    execution_add(
        std::mem::size_of::<WarehouseFile>(),
        file.retained_heap_bytes()?,
    )
}

pub(super) fn execution_file_owned_bound(
    shape: WindowsExecutionPathShape,
) -> Result<usize, PersistenceError> {
    execution_sum(&[
        std::mem::size_of::<WarehouseFile>(),
        execution_arc_overhead::<WindowsStableDirectory>()?,
        shape
            .directory_owned_bytes()
            .map_err(execution_directory_error)?,
    ])
}

pub(super) fn execution_binding_owned_bound(
    parent: WindowsExecutionPathShape,
) -> Result<usize, PersistenceError> {
    execution_sum(&[
        std::mem::size_of::<PreparedBinding>(),
        execution_arc_overhead::<WarehouseFile>()?,
        execution_file_owned_bound(parent)?,
        execution_arc_overhead::<parking_lot::Mutex<Option<Arc<WarehouseFile>>>>()?,
        std::mem::size_of::<parking_lot::Mutex<Option<Arc<WarehouseFile>>>>(),
    ])
}

impl WarehouseFile {
    fn open_execution(
        path: &Path,
        write: bool,
        create: bool,
        share: u32,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<Self, PersistenceError> {
        execution_window_scope(ledger, |ledger| {
            let shape = execution_path_shape(path, &[])?;
            let parent_path = path
                .parent()
                .ok_or_else(|| integrity("execution file has no parent"))?;
            execution_charge_windows(ledger, std::mem::size_of::<Self>())?;
            let parent = WindowsStableDirectory::open_execution(parent_path, ledger)
                .map_err(execution_directory_error)?;
            execution_charge_windows(ledger, execution_arc_overhead::<WindowsStableDirectory>()?)?;
            let parent = Arc::new(parent);
            let native = shape.native_bytes().map_err(execution_directory_error)?;
            execution_charge_windows(ledger, native)?;
            let opened = OpenOptions::new()
                .read(true)
                .write(write)
                .create_new(create)
                .share_mode(share)
                .custom_flags(OPEN_REPARSE_POINT)
                .open(path);
            ledger.release(native);
            let file = opened.map_err(execution_io_error)?;
            let identity = execution_inspect_physical_object(
                &file,
                WindowsNodeKind::File,
                Some(parent.volume_serial()),
                ledger,
            )
            .map_err(execution_directory_error)?;
            parent
                .revalidate_execution(ledger)
                .map_err(execution_directory_error)?;
            Ok(Self {
                file,
                parent,
                identity,
            })
        })
    }

    pub(super) fn sync_all_execution(
        &self,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<(), PersistenceError> {
        self.file.sync_all().map_err(fs_error)?;
        self.parent
            .revalidate_execution(ledger)
            .map_err(execution_directory_error)
    }

    pub(super) fn sync_parent_execution(
        &self,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<(), PersistenceError> {
        self.parent
            .revalidate_execution(ledger)
            .map_err(execution_directory_error)
    }
}

pub(super) fn execution_open_file(
    path: &Path,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<WarehouseFile, PersistenceError> {
    WarehouseFile::open_execution(path, false, false, SHARE_READ, ledger)
}

pub(super) fn execution_create_file(
    path: &Path,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<WarehouseFile, PersistenceError> {
    WarehouseFile::open_execution(path, true, true, SHARE_READ, ledger)
}

pub(super) fn execution_open_checkpoint_head(
    path: &Path,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<WarehouseFile, PersistenceError> {
    WarehouseFile::open_execution(path, false, false, SHARE_READ | SHARE_DELETE, ledger)
}

pub(super) fn execution_open_checkpoint_head_optional(
    path: &Path,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<Option<WarehouseFile>, PersistenceError> {
    match execution_open_checkpoint_head(path, ledger) {
        Ok(file) => Ok(Some(file)),
        Err(PersistenceError::NotFound) => Ok(None),
        Err(error) => Err(error),
    }
}

pub(super) fn execution_open_file_optional(
    path: &Path,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<Option<WarehouseFile>, PersistenceError> {
    match execution_open_file(path, ledger) {
        Ok(file) => Ok(Some(file)),
        Err(PersistenceError::NotFound) => Ok(None),
        Err(error) => Err(error),
    }
}

pub(super) fn execution_open_lock(
    path: &Path,
    create: bool,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<WarehouseFile, PersistenceError> {
    if create {
        return execution_open_lock_create(path, ledger);
    }
    WarehouseFile::open_execution(path, true, false, SHARE_READ | SHARE_WRITE, ledger)
}

fn execution_open_lock_create(
    path: &Path,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<WarehouseFile, PersistenceError> {
    // Preserve create-new followed by existing-open on AlreadyExists. The
    // same admitted parent graph stays held across that finite retry.
    execution_window_scope(ledger, |ledger| {
        let shape = execution_path_shape(path, &[])?;
        execution_charge_windows(ledger, std::mem::size_of::<WarehouseFile>())?;
        let parent = WindowsStableDirectory::open_execution(
            path.parent()
                .ok_or_else(|| integrity("execution lock has no parent"))?,
            ledger,
        )
        .map_err(execution_directory_error)?;
        execution_charge_windows(ledger, execution_arc_overhead::<WindowsStableDirectory>()?)?;
        let parent = Arc::new(parent);
        let native = shape.native_bytes().map_err(execution_directory_error)?;
        execution_charge_windows(ledger, native)?;
        let opened = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .share_mode(SHARE_READ | SHARE_WRITE)
            .custom_flags(OPEN_REPARSE_POINT)
            .open(path);
        ledger.release(native);
        let file = match opened {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                execution_charge_windows(ledger, native)?;
                let opened = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .share_mode(SHARE_READ | SHARE_WRITE)
                    .custom_flags(OPEN_REPARSE_POINT)
                    .open(path);
                ledger.release(native);
                opened.map_err(fs_error)?
            }
            Err(error) => return Err(fs_error(error)),
        };
        let identity = execution_inspect_physical_object(
            &file,
            WindowsNodeKind::File,
            Some(parent.volume_serial()),
            ledger,
        )
        .map_err(execution_directory_error)?;
        parent
            .revalidate_execution(ledger)
            .map_err(execution_directory_error)?;
        Ok(WarehouseFile {
            file,
            parent,
            identity,
        })
    })
}

pub(super) fn execution_create_dirs(
    path: &Path,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    execution_window_scope(ledger, |ledger| {
        let directory = WindowsStableDirectory::create_all_execution(path, ledger)
            .map_err(execution_directory_error)?;
        let owned = directory
            .retained_allocation_bytes()
            .map_err(|_| execution_limit())?;
        drop(directory);
        ledger.release(owned);
        Ok(())
    })
}

pub(super) fn execution_sync_dir(
    path: &Path,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    execution_window_scope(ledger, |ledger| {
        let directory = WindowsStableDirectory::open_execution(path, ledger)
            .map_err(execution_directory_error)?;
        directory
            .sync_all_execution(ledger)
            .map_err(execution_directory_error)?;
        let owned = directory
            .retained_allocation_bytes()
            .map_err(|_| execution_limit())?;
        drop(directory);
        ledger.release(owned);
        Ok(())
    })
}

impl PreparedBinding {
    pub(super) fn open_execution(
        path: &Path,
        strong: &WarehouseFile,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<Self, PersistenceError> {
        execution_window_scope(ledger, |ledger| {
            execution_charge_windows(
                ledger,
                execution_sum(&[
                    std::mem::size_of::<Self>(),
                    execution_arc_overhead::<WarehouseFile>()?,
                    execution_arc_overhead::<parking_lot::Mutex<Option<Arc<WarehouseFile>>>>()?,
                    std::mem::size_of::<parking_lot::Mutex<Option<Arc<WarehouseFile>>>>(),
                ])?,
            )?;
            let file = WarehouseFile::open_execution(
                path,
                false,
                false,
                SHARE_READ | SHARE_DELETE,
                ledger,
            )?;
            if file.identity != strong.identity {
                return Err(PersistenceError::FingerprintMismatch);
            }
            Ok(Self {
                source: Arc::new(file),
                collision: Arc::new(parking_lot::Mutex::new(None)),
            })
        })
    }
}

// Fixed canonical generation records are parsed and written without serde
// visitors or a second serialized owner. These bytes match the existing record.
const EXECUTION_GENERATION_PREFIX: &[u8] = b"{\"format_version\":1,\"generation\":";
const EXECUTION_GENERATION_HASH: &[u8] = b",\"deterministic_fingerprint\":\"";
const EXECUTION_GENERATION_MAX: usize =
    EXECUTION_GENERATION_PREFIX.len() + 20 + EXECUTION_GENERATION_HASH.len() + 64 + 2;

fn execution_hex_matches(digest: &[u8; 32], text: &[u8]) -> bool {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    text.len() == 64
        && digest.iter().enumerate().all(|(index, byte)| {
            text[2 * index] == HEX[usize::from(byte >> 4)]
                && text[2 * index + 1] == HEX[usize::from(byte & 15)]
        })
}

fn execution_generation_digest(generation: u64) -> [u8; 32] {
    let mut canonical = Canonical::domain(b"alfars.warehouse-publication-generation\0");
    canonical.u16(WAREHOUSE_FORMAT_VERSION);
    canonical.u64(generation);
    canonical.finish()
}

fn execution_path_owned(path: &PathBuf) -> Result<usize, PersistenceError> {
    execution_add(std::mem::size_of::<PathBuf>(), path.capacity())
}

impl FactorWarehouseStore {
    pub(super) fn execution_verify_initialized(
        &self,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<(), PersistenceError> {
        let start = ledger.current();
        let result = (|| {
            // Store::open already verifies NTFS on this fixed drive. Every
            // admitted chain rejects intervening reparse/mount substitutions.
            let root = WindowsStableDirectory::open_execution(&self.inner.canonical_root, ledger)
                .map_err(execution_directory_error)?;
            {
                let slot = self.inner.windows_root.lock();
                if let Some(expected) = slot.as_ref() {
                    if expected.identity() != root.identity() {
                        return Err(PersistenceError::FingerprintMismatch);
                    }
                    expected
                        .revalidate_execution(ledger)
                        .map_err(execution_directory_error)?;
                }
            }
            self.execution_reject_authority_marker(ledger)?;
            let before_format = ledger.current();
            {
                let path = execution_path(&self.inner.canonical_root, &["format"], ledger)?;
                let file = execution_open_file(&path, ledger)?;
                execution_charge_windows(ledger, 128)?;
                let length = usize::try_from(execution_file_length(&file, ledger)?)
                    .map_err(|_| execution_limit())?;
                if length != LOCAL_STORE_FORMAT.len() || length > 128 {
                    return Err(integrity("unknown local factor-warehouse format"));
                }
                let mut bytes = [0u8; 128];
                file.execution_read_exact_at(&mut bytes[..length], 0)
                    .map_err(fs_error)?;
                if &bytes[..length] != LOCAL_STORE_FORMAT.as_bytes() {
                    return Err(integrity("unknown local factor-warehouse format"));
                }
            }
            ledger.release(ledger.current() - before_format);
            for name in [
                "writer.lock",
                "maintenance.lock",
                "distributed-authority.lock",
            ] {
                let before = ledger.current();
                {
                    let path =
                        execution_path(&self.inner.canonical_root, &["locks", name], ledger)?;
                    let file = execution_open_lock(&path, false, ledger)?;
                    file.sync_parent_execution(ledger)?;
                }
                ledger.release(ledger.current() - before);
            }
            self.execution_read_publication_generation(ledger)?;
            root.revalidate_execution(ledger)
                .map_err(execution_directory_error)?;
            Ok(())
        })();
        // All verification-only locals have dropped on either exit.
        ledger.release(ledger.current() - start);
        result
    }

    fn execution_reject_authority_marker(
        &self,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<(), PersistenceError> {
        let start = ledger.current();
        let result = (|| {
            let path = execution_path(
                &self.inner.canonical_root,
                &["distributed-authority-binding-v1"],
                ledger,
            )?;
            let native = execution_path_shape(&path, &[])?
                .native_bytes()
                .map_err(execution_directory_error)?;
            // Both callers retain the admitted root. Open the marker itself
            // without following reparse points, including directory markers;
            // any successfully opened node refuses the local route. This
            // requires only a File and native path, not path-metadata parsing.
            execution_charge_windows(ledger, execution_add(native, std::mem::size_of::<File>())?)?;
            match OpenOptions::new()
                .read(true)
                .access_mode(READ_ATTRIBUTES)
                .share_mode(SHARE_READ | SHARE_WRITE | SHARE_DELETE)
                .custom_flags(OPEN_REPARSE_POINT | BACKUP_SEMANTICS)
                .open(&path)
            {
                Ok(file) => {
                    drop(file);
                    Err(PersistenceError::UnsupportedFilesystem(
                        "Windows local warehouse cannot open a distributed authority root".into(),
                    ))
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(error) => Err(fs_error(error)),
            }
        })();
        ledger.release(ledger.current() - start);
        result
    }

    fn execution_read_publication_generation(
        &self,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<u64, PersistenceError> {
        let start = ledger.current();
        let result = (|| {
            let path = execution_path(
                &self.inner.canonical_root,
                &["heads", "publication-generation.meta"],
                ledger,
            )?;
            let file = execution_open_checkpoint_head(&path, ledger)?;
            execution_charge_windows(
                ledger,
                execution_sum(&[
                    EXECUTION_GENERATION_MAX,
                    std::mem::size_of::<Canonical>(),
                    32,
                ])?,
            )?;
            let length = usize::try_from(execution_file_length(&file, ledger)?)
                .map_err(|_| execution_limit())?;
            if length > EXECUTION_GENERATION_MAX
                || length > self.inner.config.max_batch_metadata_bytes
            {
                return Err(integrity("publication generation exceeds canonical bound"));
            }
            let mut bytes = [0u8; EXECUTION_GENERATION_MAX];
            file.execution_read_exact_at(&mut bytes[..length], 0)
                .map_err(fs_error)?;
            let body = bytes[..length]
                .strip_prefix(EXECUTION_GENERATION_PREFIX)
                .ok_or_else(|| integrity("noncanonical publication generation"))?;
            let count = body.iter().take_while(|byte| byte.is_ascii_digit()).count();
            if count == 0 || count > 20 || (count > 1 && body[0] == b'0') {
                return Err(integrity("invalid publication generation number"));
            }
            let generation = body[..count].iter().try_fold(0u64, |value, digit| {
                value
                    .checked_mul(10)
                    .and_then(|value| value.checked_add(u64::from(*digit - b'0')))
                    .ok_or_else(|| integrity("publication generation overflow"))
            })?;
            let digest = body[count..]
                .strip_prefix(EXECUTION_GENERATION_HASH)
                .and_then(|value| value.strip_suffix(b"\"}"))
                .ok_or_else(|| integrity("noncanonical publication generation fingerprint"))?;
            if !execution_hex_matches(&execution_generation_digest(generation), digest) {
                return Err(PersistenceError::FingerprintMismatch);
            }
            file.sync_parent_execution(ledger)?;
            Ok(generation)
        })();
        ledger.release(ledger.current() - start);
        result
    }
}
fn execution_hash_matches(
    file: &WarehouseFile,
    expected_length: u64,
    expected: &str,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<bool, PersistenceError> {
    let start = ledger.current();
    let result = (|| {
        execution_charge_windows(
            ledger,
            execution_sum(&[4096, std::mem::size_of::<Sha256>(), 32])?,
        )?;
        if execution_file_length(file, ledger)? != expected_length {
            return Ok(false);
        }
        let mut buffer = [0u8; 4096];
        let mut hasher = Sha256::new();
        let mut offset = 0u64;
        while offset < expected_length {
            let count = usize::try_from((expected_length - offset).min(buffer.len() as u64))
                .map_err(|_| execution_limit())?;
            file.execution_read_exact_at(&mut buffer[..count], offset)
                .map_err(fs_error)?;
            hasher.update(&buffer[..count]);
            offset = offset
                .checked_add(count as u64)
                .ok_or_else(execution_limit)?;
        }
        Ok(execution_hex_matches(
            &hasher.finalize().into(),
            expected.as_bytes(),
        ))
    })();
    ledger.release(ledger.current() - start);
    result
}

pub(super) fn execution_validate_binding(
    object: &PreparedObject,
    path: &Path,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    execution_window_scope(ledger, |ledger| {
        let source = execution_open_file(path, ledger)?;
        if source.identity != object.binding.source.identity {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let source_owned = execution_file_owned(&source)?;
        drop(source);
        ledger.release(source_owned);
        let Some(file) = execution_open_checkpoint_head_optional(&object.final_path, ledger)?
        else {
            return Ok(());
        };
        if !execution_hash_matches(&file, object.byte_len, &object.file_sha256, ledger)? {
            return Err(PersistenceError::Collision(
                "existing immutable object differs".into(),
            ));
        }
        if object
            .binding
            .collision
            .lock()
            .as_ref()
            .is_some_and(|held| held.identity == file.identity)
        {
            let owned = execution_file_owned(&file)?;
            drop(file);
            ledger.release(owned);
            return Ok(());
        }
        execution_charge_windows(ledger, execution_arc_overhead::<WarehouseFile>()?)?;
        // The old target is caller-held until replacement. The new complete
        // target remains charged for the caller's post-call owner settlement.
        let next = Arc::new(file);
        let previous = object.binding.collision.lock().replace(next);
        drop(previous);
        Ok(())
    })
}

fn execution_move_file(
    source: &Path,
    target: &Path,
    replace: bool,
    expected: WindowsFileIdentity,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    let start = ledger.current();
    let result = (|| {
        let source_parent = WindowsStableDirectory::open_execution(
            source
                .parent()
                .ok_or_else(|| integrity("source has no parent"))?,
            ledger,
        )
        .map_err(execution_directory_error)?;
        let target_parent = WindowsStableDirectory::open_execution(
            target
                .parent()
                .ok_or_else(|| integrity("target has no parent"))?,
            ledger,
        )
        .map_err(execution_directory_error)?;
        if source_parent.volume_serial() != target_parent.volume_serial() {
            return Err(integrity("warehouse move crosses volumes"));
        }
        let source_guard = execution_open_checkpoint_head(source, ledger)?;
        if source_guard.identity != expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let target_guard = if replace {
            execution_open_checkpoint_head_optional(target, ledger)?
        } else {
            None
        };
        if let Some(file) = &target_guard {
            let readonly = execution_file_readonly(file, ledger)?;
            if readonly {
                return Err(fs_error(io::Error::from(io::ErrorKind::PermissionDenied)));
            }
        }
        let source_shape = execution_path_shape(source, &[])?;
        let target_shape = execution_path_shape(target, &[])?;
        let rename_prefix = execution_layout(&[
            execution_layout_field::<u32>(),
            execution_layout_field::<*mut core::ffi::c_void>(),
            execution_layout_field::<u32>(),
            execution_layout_field::<[u16; 1]>(),
        ])?;
        let native = execution_sum(&[
            source_shape
                .native_bytes()
                .map_err(execution_directory_error)?,
            target_shape
                .native_bytes()
                .map_err(execution_directory_error)?,
            rename_prefix,
            execution_mul(2, execution_add(target_shape.path_bytes, 1)?)?,
            execution_mul(2, std::mem::size_of::<winsafe::WString>())?,
            execution_mul(2, execution_add(source_shape.path_bytes, 1)?)?,
            execution_mul(2, execution_add(target_shape.path_bytes, 1)?)?,
        ])?;
        execution_charge_windows(ledger, native)?;
        let moved = if replace {
            fs::rename(source, target).map_err(fs_error)
        } else {
            winsafe::MoveFileEx(
                path_text(source)?,
                Some(path_text(target)?),
                winsafe::co::MOVEFILE::WRITE_THROUGH,
            )
            .map_err(|error| fs_error(io::Error::other(error)))
        };
        ledger.release(native);
        source_parent
            .revalidate_execution(ledger)
            .map_err(execution_directory_error)?;
        target_parent
            .revalidate_execution(ledger)
            .map_err(execution_directory_error)?;
        moved?;
        let final_guard = execution_open_file(target, ledger)?;
        if final_guard.identity != expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        #[cfg(test)]
        if replace
            && (target
                .extension()
                .is_some_and(|extension| extension == "head")
                || target.file_name().is_some_and(|name| name == "head"))
            && tests::FAIL_AFTER_REPLACEMENT.with(|armed| armed.replace(false))
        {
            return Err(fs_error(io::Error::other(
                "injected post-replacement flush failure",
            )));
        }
        source_parent
            .sync_all_execution(ledger)
            .map_err(execution_directory_error)?;
        target_parent
            .sync_all_execution(ledger)
            .map_err(execution_directory_error)
    })();
    ledger.release(ledger.current() - start);
    result
}

pub(super) fn execution_promote_immutable(
    object: &PreparedObject,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    let start = ledger.current();
    let result = (|| {
        execution_create_dirs(
            object
                .final_path
                .parent()
                .ok_or_else(|| integrity("object has no parent"))?,
            ledger,
        )?;
        if let Some(file) = execution_open_file_optional(&object.final_path, ledger)? {
            let collision = object.binding.collision.lock();
            if file.identity != object.binding.source.identity
                && collision
                    .as_ref()
                    .is_none_or(|held| held.identity != file.identity)
            {
                return Err(PersistenceError::Conflict(
                    "immutable destination appeared after prevalidation; revalidate before retry"
                        .into(),
                ));
            }
            if execution_file_length(&file, ledger)? != object.byte_len {
                return Err(PersistenceError::FingerprintMismatch);
            }
            return Ok(());
        }
        let source = execution_open_file(&object.staged_path, ledger)?;
        if source.identity != object.binding.source.identity {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let source_owned = execution_file_owned(&source)?;
        drop(source);
        ledger.release(source_owned);
        execution_move_file(
            &object.staged_path,
            &object.final_path,
            false,
            object.binding.source.identity,
            ledger,
        )?;
        let final_file = execution_open_file(&object.final_path, ledger)?;
        if final_file.identity != object.binding.source.identity {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    })();
    ledger.release(ledger.current() - start);
    result
}

fn execution_remove_file_optional(
    path: &Path,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    let start = ledger.current();
    let result = (|| {
        let Some(file) = execution_open_checkpoint_head_optional(path, ledger)? else {
            return Ok(());
        };
        let native = execution_path_shape(path, &[])?
            .native_bytes()
            .map_err(execution_directory_error)?;
        execution_charge_windows(ledger, native)?;
        let removed = fs::remove_file(path).map_err(fs_error);
        ledger.release(native);
        removed?;
        file.parent
            .sync_all_execution(ledger)
            .map_err(execution_directory_error)
    })();
    ledger.release(ledger.current() - start);
    result
}

fn execution_write_head(
    target: &Path,
    temporary_name: &str,
    bytes: &[u8],
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    let start = ledger.current();
    let result = (|| {
        let parent_path = target
            .parent()
            .ok_or_else(|| integrity("head has no parent"))?;
        let parent = WindowsStableDirectory::open_execution(parent_path, ledger)
            .map_err(execution_directory_error)?;
        let temporary = execution_path(parent_path, &[temporary_name], ledger)?;
        execution_remove_file_optional(&temporary, ledger)?;
        let mut file = execution_create_file(&temporary, ledger)?;
        file.write_all(bytes).map_err(fs_error)?;
        file.sync_all_execution(ledger)?;
        let identity = file.identity;
        let owned = execution_file_owned(&file)?;
        drop(file);
        ledger.release(owned);
        execution_move_file(&temporary, target, true, identity, ledger)?;
        parent
            .sync_all_execution(ledger)
            .map_err(execution_directory_error)
    })();
    ledger.release(ledger.current() - start);
    result
}

pub(super) fn execution_write_checkpoint_head(
    directory: &Path,
    bytes: &[u8],
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    let start = ledger.current();
    let result = (|| {
        let target = execution_path(directory, &["head"], ledger)?;
        execution_write_head(&target, ".head.tmp", bytes, ledger)
    })();
    ledger.release(ledger.current() - start);
    result
}

impl FactorWarehouseStore {
    pub(super) fn advance_execution_publication_generation(
        &self,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<(), PersistenceError> {
        let start = ledger.current();
        let result = (|| {
            let next = self
                .execution_read_publication_generation(ledger)?
                .checked_add(1)
                .ok_or_else(|| integrity("publication generation overflow"))?;
            execution_charge_windows(
                ledger,
                execution_sum(&[
                    EXECUTION_GENERATION_MAX,
                    20,
                    std::mem::size_of::<Canonical>(),
                    32,
                ])?,
            )?;
            let mut output = [0u8; EXECUTION_GENERATION_MAX];
            let mut digits = [0u8; 20];
            let mut value = next;
            let mut begin = digits.len();
            loop {
                begin -= 1;
                digits[begin] = b'0' + (value % 10) as u8;
                value /= 10;
                if value == 0 {
                    break;
                }
            }
            let mut position = 0;
            for slice in [
                EXECUTION_GENERATION_PREFIX,
                &digits[begin..],
                EXECUTION_GENERATION_HASH,
            ] {
                output[position..position + slice.len()].copy_from_slice(slice);
                position += slice.len();
            }
            const HEX: &[u8; 16] = b"0123456789abcdef";
            for byte in execution_generation_digest(next) {
                output[position] = HEX[usize::from(byte >> 4)];
                output[position + 1] = HEX[usize::from(byte & 15)];
                position += 2;
            }
            output[position..position + 2].copy_from_slice(b"\"}");
            position += 2;
            if position > self.inner.config.max_batch_metadata_bytes {
                return Err(execution_limit());
            }
            let target = execution_path(
                &self.inner.canonical_root,
                &["heads", "publication-generation.meta"],
                ledger,
            )?;
            execution_write_head(
                &target,
                ".publication-generation.tmp",
                &output[..position],
                ledger,
            )
        })();
        ledger.release(ledger.current() - start);
        result
    }
}
impl FactorWarehouseStore {
    fn execution_validate_heads_directory_shape(
        &self,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<(), PersistenceError> {
        let start = ledger.current();
        let result = (|| {
            let path = execution_path(&self.inner.canonical_root, &["heads"], ledger)?;
            let parent = WindowsStableDirectory::open_execution(&path, ledger)
                .map_err(execution_directory_error)?;
            let x = execution_path_shape(&path, &[])?.path_bytes;
            // Installed std ReadDir owns one shared root and a fixed find-data
            // record. Entries clone only that Arc; no inventory is collected.
            const FIND_DATA: usize = 4 + 3 * 8 + 4 * 4 + 2 * 260 + 2 * 14;
            let retained = execution_sum(&[
                std::mem::size_of::<fs::ReadDir>(),
                execution_arc_overhead::<PathBuf>()?,
                std::mem::size_of::<PathBuf>(),
                x,
            ])?;
            let wildcard = execution_add(x, 2)?;
            let constructor = execution_sum(&[
                std::mem::size_of::<PathBuf>(),
                x,
                8usize.max(execution_mul(2, x)?).max(wildcard),
                FIND_DATA,
                execution_add(execution_mul(6, wildcard)?, 1038)?,
            ])?;
            execution_charge_windows(ledger, execution_add(retained, constructor)?)?;
            let opened = fs::read_dir(&path);
            ledger.release(constructor);
            let mut entries = opened.map_err(fs_error)?;
            loop {
                let entry_start = ledger.current();
                execution_charge_windows(
                    ledger,
                    execution_sum(&[
                        std::mem::size_of::<fs::DirEntry>(),
                        FIND_DATA,
                        std::mem::size_of::<std::ffi::OsString>(),
                        1560,
                    ])?,
                )?;
                let Some(entry) = entries.next() else {
                    ledger.release(ledger.current() - entry_start);
                    break;
                };
                {
                    let entry = entry.map_err(fs_error)?;
                    let name = entry.file_name();
                    if name.capacity() > 1560 {
                        execution_charge_windows(ledger, name.capacity() - 1560)?;
                    } else {
                        ledger.release(1560 - name.capacity());
                    }
                    let name = name
                        .into_string()
                        .map_err(|_| integrity("non-Unicode head name"))?;
                    let namespace_head = name.strip_suffix(".head").is_some_and(|id| {
                        id.len() == 64
                            && id
                                .bytes()
                                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
                    });
                    if !matches!(
                        name.as_str(),
                        "publication-generation.meta"
                            | ".publication-generation.tmp"
                            | ".namespace-head.tmp"
                    ) && !namespace_head
                    {
                        return Err(integrity("heads directory contains a foreign entry"));
                    }
                    let member = execution_path(&path, &[&name], ledger)?;
                    let file = execution_open_checkpoint_head(&member, ledger)?;
                    // All current entry/name/path/file owners drop together.
                    drop(file);
                    drop(member);
                    drop(name);
                    drop(entry);
                }
                ledger.release(ledger.current() - entry_start);
            }
            drop(entries);
            ledger.release(retained);
            parent
                .revalidate_execution(ledger)
                .map_err(execution_directory_error)
        })();
        ledger.release(ledger.current() - start);
        result
    }

    pub(super) fn with_execution_writer_lock<T>(
        &self,
        ledger: &mut alfars_core::resource::AllocationLedger,
        operation: impl FnOnce(
            &mut alfars_core::resource::AllocationLedger,
        ) -> Result<T, PersistenceError>,
    ) -> Result<T, PersistenceError> {
        execution_window_scope(ledger, |ledger| {
            let start = ledger.current();
            let root = WindowsStableDirectory::open_execution(&self.inner.canonical_root, ledger)
                .map_err(execution_directory_error)?;
            {
                let cached = self.inner.windows_root.lock();
                if let Some(expected) = cached.as_ref() {
                    if expected.identity() != root.identity() {
                        return Err(PersistenceError::FingerprintMismatch);
                    }
                    expected
                        .revalidate_execution(ledger)
                        .map_err(execution_directory_error)?;
                }
            }
            let authority_path = execution_path(
                &self.inner.canonical_root,
                &["locks", "distributed-authority.lock"],
                ledger,
            )?;
            let authority = execution_open_lock(&authority_path, false, ledger)?;
            authority
                .try_lock_shared()
                .map_err(|error| lock_error(error, true))?;
            self.execution_reject_authority_marker(ledger)?;
            let writer_path = execution_path(
                &self.inner.canonical_root,
                &["locks", "writer.lock"],
                ledger,
            )?;
            let writer = execution_open_lock(&writer_path, false, ledger)?;
            writer
                .try_lock()
                .map_err(|error| lock_error(error, false))?;
            self.execution_validate_heads_directory_shape(ledger)?;
            // Complete validation precedes the first deletion, as in A-09.
            for name in [".publication-generation.tmp", ".namespace-head.tmp"] {
                let temporary =
                    execution_path(&self.inner.canonical_root, &["heads", name], ledger)?;
                execution_remove_file_optional(&temporary, ledger)?;
                let owned = execution_path_owned(&temporary)?;
                drop(temporary);
                ledger.release(owned);
            }
            let gate_owned = ledger
                .current()
                .checked_sub(start)
                .ok_or_else(execution_limit)?;
            let result = operation(ledger);
            root.revalidate_execution(ledger)
                .map_err(execution_directory_error)?;
            // Descriptor Drop is the only unlock. Returned operation owners and
            // newly retained collision targets keep their ledger charges.
            drop(writer);
            drop(writer_path);
            drop(authority);
            drop(authority_path);
            drop(root);
            ledger.release(gate_owned);
            result
        })
    }
}
impl WarehouseFile {
    pub(super) fn retained_heap_bytes(&self) -> Result<usize, PersistenceError> {
        execution_add(
            execution_arc_overhead::<WindowsStableDirectory>()?,
            self.parent
                .retained_allocation_bytes()
                .map_err(|error| fs_error(win_error(error)))?,
        )
    }
}

impl PreparedBinding {
    pub(super) fn retained_heap_bytes(&self) -> Result<usize, PersistenceError> {
        let mut bytes = execution_sum(&[
            execution_arc_overhead::<WarehouseFile>()?,
            std::mem::size_of::<WarehouseFile>(),
            self.source.retained_heap_bytes()?,
            execution_arc_overhead::<parking_lot::Mutex<Option<Arc<WarehouseFile>>>>()?,
            std::mem::size_of::<parking_lot::Mutex<Option<Arc<WarehouseFile>>>>(),
        ])?;
        let collision = self.collision.lock();
        if let Some(file) = collision.as_ref() {
            if !Arc::ptr_eq(file, &self.source) {
                bytes = execution_sum(&[
                    bytes,
                    execution_arc_overhead::<WarehouseFile>()?,
                    std::mem::size_of::<WarehouseFile>(),
                ])?;
                if !Arc::ptr_eq(&file.parent, &self.source.parent) {
                    bytes = execution_add(bytes, file.retained_heap_bytes()?)?;
                }
            }
        }
        Ok(bytes)
    }
}
