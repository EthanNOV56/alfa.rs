//! Checked durable research-local persistence (CR-091; ADR-009 `ALFARS-CKPT-V2`).
//!
//! This is deliberately a distinct handle from [`super::PersistenceStore`].
//! The in-memory store remains process-local and infallible to construct; this
//! handle owns a lifetime filesystem lock and routes every observation and
//! mutation through a checked error channel using the lean `ALFARS-CKPT-V2`
//! snapshot wire format storing strictly `(schema, checkpoints)`.

#[cfg(test)]
use std::cell::Cell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::OwnedFd;
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

use crate::StoreState;
use crate::error::PersistenceError;

const FORMAT_BYTES: &[u8] = b"alfars-checkpoint-local-v2";
const STATE_FILE_NAME: &str = "state-v2.bin";
const STATE_TEMP_PREFIX: &str = ".state-v2";
const STATE_MAGIC: &[u8; 16] = b"ALFARS-CKPT-V2\0\0";
const STATE_HEADER_BYTES: usize = 60;
const STATE_WIRE_VERSION: u16 = 2;
const HEALTHY: u8 = 0;
const RECOVERY_REQUIRED: u8 = 1;

#[cfg(test)]
thread_local! {
    static DURABILITY_FAILPOINT: Cell<ResearchLocalDurabilityFailpoint> =
        const { Cell::new(ResearchLocalDurabilityFailpoint::None) };
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResearchLocalDurabilityFailpoint {
    None,
    BeforeRename,
    AfterRenameBeforeDirectoryFsync,
    LostAcknowledgement,
}

/// Mandatory limits for one checked research-local store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersistenceLimits {
    pub max_key_bytes: usize,
    pub max_record_bytes: u64,
    pub max_records: usize,
    pub max_state_bytes: u64,
    pub max_stale_tmp_entries: usize,
    pub max_task_allocation_bytes: usize,
}

/// Explicit caller-owned research-local root configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResearchLocalPersistenceConfig {
    pub root: PathBuf,
    pub limits: PersistenceLimits,
}

struct ResearchLocalInner {
    root: PathBuf,
    schema: String,
    root_fd: OwnedFd,
    state_fd: OwnedFd,
    _lock_fd: OwnedFd,
    state: Mutex<StoreState>,
    state_live_bytes: AtomicUsize,
    limits: PersistenceLimits,
    opening_pid: i32,
    health: AtomicU8,
    temp_counter: AtomicU64,
}

/// Lifetime-locked, fully checked durable research-local persistence handle.
#[derive(Clone)]
pub struct ResearchLocalPersistenceStore {
    inner: Arc<ResearchLocalInner>,
}

impl ResearchLocalPersistenceStore {
    /// Open an already-created private root, completing only an admitted
    /// monotonic bootstrap prefix.
    pub fn open(
        config: &ResearchLocalPersistenceConfig,
        schema: String,
    ) -> Result<Self, PersistenceError> {
        validate_config(config, &schema)?;
        let root_fd = open_normalized_root(&config.root)?;
        let root_stat = validate_directory(&root_fd, 0o700, None, "root")?;
        validate_local_filesystem(&root_fd)?;
        rustix::fs::fsync(&root_fd)
            .map_err(|error| unsupported_fs(format!("root directory fsync failed: {error}")))?;

        precheck_root_names(&root_fd, &config.limits)?;
        ensure_directory(&root_fd, "locks", root_stat.st_dev)?;
        let locks_fd = open_child_directory(&root_fd, "locks")?;
        validate_directory(&locks_fd, 0o700, Some(root_stat.st_dev), "locks")?;
        let lock_fd = open_or_create_lock(&locks_fd, root_stat.st_dev)?;
        rustix::fs::flock(
            &lock_fd,
            rustix::fs::FlockOperation::NonBlockingLockExclusive,
        )
        .map_err(|error| {
            if error == rustix::io::Errno::WOULDBLOCK || error == rustix::io::Errno::AGAIN {
                PersistenceError::ResearchStoreBusy
            } else {
                research_io(format!("writer lock acquisition failed: {error}"))
            }
        })?;

        // All cleanup and bootstrap completion occur only after the lifetime
        // lock is held.
        ensure_closed_lock_directory(&locks_fd, &config.limits, root_stat.st_dev)?;
        ensure_directory(&root_fd, "state", root_stat.st_dev)?;
        let state_fd = open_child_directory(&root_fd, "state")?;
        validate_directory(&state_fd, 0o700, Some(root_stat.st_dev), "state")?;
        cleanup_stale_temps(&root_fd, &state_fd, &config.limits, root_stat.st_dev)?;
        validate_closed_tree(
            &root_fd,
            &locks_fd,
            &state_fd,
            &config.limits,
            root_stat.st_dev,
        )?;

        let format_exists = entry_exists(&root_fd, "FORMAT")?;
        let state_exists = entry_exists(&state_fd, STATE_FILE_NAME)?;
        if format_exists && !state_exists {
            return Err(recovery("FORMAT exists without the canonical state file"));
        }

        if !state_exists {
            let empty = StoreState::new(schema.clone());
            let body = encode_state(&empty, &config.limits, 0)?;
            let envelope = build_envelope(&body, &config.limits, body.len())?;
            publish_state_bootstrap(&state_fd, &envelope, &config.limits)?;
        }

        if !format_exists {
            // Missing FORMAT is recoverable only when the state is the exact
            // canonical empty state for this supplied schema.
            let state = load_state(&state_fd, &config.limits)?;
            let expected = StoreState::new(schema.clone());
            let actual_body = encode_state(&state, &config.limits, 0)?;
            let expected_body = encode_state(&expected, &config.limits, actual_body.len())?;
            if actual_body != expected_body {
                return Err(recovery(
                    "missing FORMAT accompanies a nonempty or foreign state",
                ));
            }
            publish_format(&root_fd)?;
        }

        validate_format(&root_fd, root_stat.st_dev)?;
        let state = load_state(&state_fd, &config.limits)?;
        if state.schema != schema {
            return Err(PersistenceError::ResearchConflict(
                "supplied schema differs from persisted schema".into(),
            ));
        }
        validate_closed_tree(
            &root_fd,
            &locks_fd,
            &state_fd,
            &config.limits,
            root_stat.st_dev,
        )?;

        let state_live_bytes = state_retained_task_bytes(&state, &config.limits)?;
        Ok(Self {
            inner: Arc::new(ResearchLocalInner {
                root: config.root.clone(),
                schema,
                root_fd,
                state_fd,
                _lock_fd: lock_fd,
                state: Mutex::new(state),
                state_live_bytes: AtomicUsize::new(state_live_bytes),
                limits: config.limits.clone(),
                opening_pid: rustix::process::getpid().as_raw_nonzero().get(),
                health: AtomicU8::new(HEALTHY),
                temp_counter: AtomicU64::new(0),
            }),
        })
    }

    pub fn root(&self) -> &Path {
        &self.inner.root
    }

    pub fn schema(&self) -> &str {
        &self.inner.schema
    }

    /// Run one checked observation while retaining the state lock.
    pub fn observe<R>(
        &self,
        operation: impl FnOnce(&StoreState, &PersistenceLimits) -> Result<R, PersistenceError>,
    ) -> Result<R, PersistenceError> {
        self.observe_with_task_limit(self.inner.limits.max_task_allocation_bytes, operation)
    }

    /// Run one observation under a caller-tightened allocation ceiling. The
    /// returned carrier allowance is what remains after the retained durable
    /// state, so narrower batch caps apply in addition to the configured cap.
    pub fn observe_with_task_limit<R>(
        &self,
        max_task_allocation_bytes: usize,
        operation: impl FnOnce(&StoreState, &PersistenceLimits) -> Result<R, PersistenceError>,
    ) -> Result<R, PersistenceError> {
        self.check_health()?;
        let state = self
            .inner
            .state
            .lock()
            .map_err(|_| recovery("research-local state mutex is poisoned"))?;
        self.check_health()?;
        let state_live_bytes = self.inner.state_live_bytes.load(Ordering::Acquire);
        let mut effective_limits = self.inner.limits.clone();
        effective_limits.max_task_allocation_bytes = effective_limits
            .max_task_allocation_bytes
            .min(max_task_allocation_bytes);
        effective_limits.max_task_allocation_bytes = effective_limits
            .max_task_allocation_bytes
            .checked_sub(state_live_bytes)
            .ok_or_else(|| {
                limit(
                    "state_observation_task",
                    usize_u64(state_live_bytes),
                    task_limit(&effective_limits),
                )
            })?;
        operation(&state, &effective_limits)
    }

    /// Run one complete-state transaction. The candidate is never visible in
    /// memory before its file and containing directory are durably published.
    pub fn transaction<R>(
        &self,
        operation: impl FnOnce(&mut StoreState, &PersistenceLimits) -> Result<R, PersistenceError>,
    ) -> Result<R, PersistenceError> {
        self.transaction_with_task_limit(self.inner.limits.max_task_allocation_bytes, operation)
    }

    /// Run one complete-state transaction under a caller-tightened allocation
    /// ceiling. This composes a higher-layer retained baseline with the
    /// durable clone/encode/publication plane instead of independently giving
    /// both planes the full configured task allowance.
    pub fn transaction_with_task_limit<R>(
        &self,
        max_task_allocation_bytes: usize,
        operation: impl FnOnce(&mut StoreState, &PersistenceLimits) -> Result<R, PersistenceError>,
    ) -> Result<R, PersistenceError> {
        if max_task_allocation_bytes == 0 {
            return Err(limit("transaction_task_allocation_bytes", 1, 0));
        }
        let mut effective_limits = self.inner.limits.clone();
        effective_limits.max_task_allocation_bytes = effective_limits
            .max_task_allocation_bytes
            .min(max_task_allocation_bytes);
        self.check_health()?;
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| recovery("research-local state mutex is poisoned"))?;
        self.check_health()?;

        let current_live_bytes = self.inner.state_live_bytes.load(Ordering::Acquire);
        if current_live_bytes > effective_limits.max_task_allocation_bytes {
            return Err(limit(
                "transaction_current_state",
                usize_u64(current_live_bytes),
                task_limit(&effective_limits),
            ));
        }

        // Canonical encode/decode is the fallible bounded clone path; it avoids
        // an unaccounted infallible `StoreState::clone` allocation plane.
        let predecessor_body = encode_state(&state, &effective_limits, current_live_bytes)?;
        let clone_initial = current_live_bytes
            .checked_add(predecessor_body.capacity())
            .ok_or_else(|| {
                limit(
                    "transaction_clone_task",
                    u64::MAX,
                    task_limit(&effective_limits),
                )
            })?;
        let (mut candidate, decoded_task) =
            decode_state(&predecessor_body, &effective_limits, clone_initial)?;
        let candidate_live_before = state_retained_task_bytes(&candidate, &effective_limits)?;
        let expected_decoded_task = clone_initial
            .checked_add(candidate_live_before)
            .ok_or_else(|| {
                limit(
                    "transaction_clone_task",
                    u64::MAX,
                    task_limit(&effective_limits),
                )
            })?;
        if decoded_task != expected_decoded_task {
            return Err(integrity(format!(
                "state decoder retained allocation accounting differs: decoded {decoded_task}, expected {expected_decoded_task}"
            )));
        }
        drop(predecessor_body);
        let retained_clone_bytes = current_live_bytes
            .checked_add(candidate_live_before)
            .ok_or_else(|| {
                limit(
                    "transaction_clone_task",
                    u64::MAX,
                    task_limit(&effective_limits),
                )
            })?;
        let operation_allowance = effective_limits
            .max_task_allocation_bytes
            .checked_sub(retained_clone_bytes)
            .ok_or_else(|| {
                limit(
                    "transaction_clone_task",
                    usize_u64(retained_clone_bytes),
                    task_limit(&effective_limits),
                )
            })?;
        let mut operation_limits = effective_limits.clone();
        operation_limits.max_task_allocation_bytes = operation_allowance;
        let receipt = operation(&mut candidate, &operation_limits)?;
        let candidate_live_after = state_retained_task_bytes(&candidate, &effective_limits)?;
        let successor_initial = current_live_bytes
            .checked_add(candidate_live_after)
            .ok_or_else(|| {
                limit(
                    "transaction_successor_task",
                    u64::MAX,
                    task_limit(&effective_limits),
                )
            })?;
        if successor_initial > effective_limits.max_task_allocation_bytes {
            return Err(limit(
                "transaction_successor_task",
                usize_u64(successor_initial),
                task_limit(&effective_limits),
            ));
        }
        let successor_body = encode_state(&candidate, &effective_limits, successor_initial)?;
        let envelope_initial = successor_initial
            .checked_add(successor_body.capacity())
            .ok_or_else(|| {
                limit(
                    "transaction_envelope",
                    u64::MAX,
                    task_limit(&effective_limits),
                )
            })?;
        let envelope = build_envelope(&successor_body, &effective_limits, envelope_initial)?;
        self.publish_successor(&envelope)?;
        *state = candidate;
        self.inner
            .state_live_bytes
            .store(candidate_live_after, Ordering::Release);
        Ok(receipt)
    }

    fn publish_successor(&self, envelope: &[u8]) -> Result<(), PersistenceError> {
        let name = temp_name(
            STATE_TEMP_PREFIX,
            self.inner.opening_pid,
            self.inner.temp_counter.fetch_add(1, Ordering::Relaxed),
        );
        let file_fd = create_private_file(&self.inner.state_fd, &name)?;
        let mut file = File::from(file_fd);
        if let Err(error) = file.write_all(envelope).and_then(|()| file.sync_all()) {
            drop(file);
            let _ = rustix::fs::unlinkat(
                &self.inner.state_fd,
                name.as_str(),
                rustix::fs::AtFlags::empty(),
            );
            return Err(research_io(format!(
                "state temp write/fsync failed: {error}"
            )));
        }
        drop(file);
        #[cfg(test)]
        if research_local_durability_failpoint() == ResearchLocalDurabilityFailpoint::BeforeRename {
            let _ = rustix::fs::unlinkat(
                &self.inner.state_fd,
                name.as_str(),
                rustix::fs::AtFlags::empty(),
            );
            return Err(research_io("injected state failure before atomic rename"));
        }
        if let Err(error) = rustix::fs::renameat(
            &self.inner.state_fd,
            name.as_str(),
            &self.inner.state_fd,
            STATE_FILE_NAME,
        ) {
            let _ = rustix::fs::unlinkat(
                &self.inner.state_fd,
                name.as_str(),
                rustix::fs::AtFlags::empty(),
            );
            return Err(research_io(format!("state rename failed: {error}")));
        }
        #[cfg(test)]
        if research_local_durability_failpoint()
            == ResearchLocalDurabilityFailpoint::AfterRenameBeforeDirectoryFsync
        {
            self.inner
                .health
                .store(RECOVERY_REQUIRED, Ordering::Release);
            return Err(PersistenceError::ResearchWriteIndeterminate(
                "injected state failure after rename and before directory fsync".into(),
            ));
        }
        if let Err(error) = rustix::fs::fsync(&self.inner.state_fd) {
            self.inner
                .health
                .store(RECOVERY_REQUIRED, Ordering::Release);
            return Err(PersistenceError::ResearchWriteIndeterminate(format!(
                "state rename succeeded but directory fsync failed: {error}"
            )));
        }
        #[cfg(test)]
        if research_local_durability_failpoint()
            == ResearchLocalDurabilityFailpoint::LostAcknowledgement
        {
            self.inner
                .health
                .store(RECOVERY_REQUIRED, Ordering::Release);
            return Err(PersistenceError::ResearchWriteIndeterminate(
                "injected acknowledgement loss after durable state publication".into(),
            ));
        }
        Ok(())
    }

    fn check_health(&self) -> Result<(), PersistenceError> {
        let current_pid = rustix::process::getpid().as_raw_nonzero().get();
        if current_pid != self.inner.opening_pid {
            return Err(recovery("research-local handle was inherited across fork"));
        }
        if self.inner.health.load(Ordering::Acquire) != HEALTHY {
            return Err(recovery(
                "a prior write outcome is indeterminate; drop all clones and reopen",
            ));
        }
        // Retaining the root descriptor in the shared owner is intentional:
        // it anchors the admitted inode even if an external actor renames a
        // path component after open.
        let _ = &self.inner.root_fd;
        Ok(())
    }
}

struct RetainedTaskBytes<'a> {
    limits: &'a PersistenceLimits,
    total: usize,
}

impl<'a> RetainedTaskBytes<'a> {
    fn new(limits: &'a PersistenceLimits) -> Self {
        Self { limits, total: 0 }
    }

    fn add(&mut self, bytes: usize, stage: &'static str) -> Result<(), PersistenceError> {
        self.total = self
            .total
            .checked_add(bytes)
            .ok_or_else(|| limit(stage, u64::MAX, task_limit(self.limits)))?;
        if self.total > self.limits.max_task_allocation_bytes {
            return Err(limit(stage, usize_u64(self.total), task_limit(self.limits)));
        }
        Ok(())
    }

    fn capacity<T>(
        &mut self,
        capacity: usize,
        stage: &'static str,
    ) -> Result<(), PersistenceError> {
        let bytes = capacity
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| limit(stage, u64::MAX, task_limit(self.limits)))?;
        self.add(bytes, stage)
    }

    fn string(&mut self, value: &String) -> Result<(), PersistenceError> {
        self.add(value.capacity(), "state_retained_string_bytes")
    }

    fn map<K, V>(
        &mut self,
        map: &HashMap<K, V>,
        stage: &'static str,
    ) -> Result<(), PersistenceError> {
        self.capacity::<(K, V)>(map.capacity(), stage)
    }
}

fn state_retained_task_bytes(
    state: &StoreState,
    limits: &PersistenceLimits,
) -> Result<usize, PersistenceError> {
    let mut retained = RetainedTaskBytes::new(limits);
    retained.string(&state.schema)?;
    retained.map(&state.checkpoints, "state_retained_map_bytes")?;
    for (key, payload) in &state.checkpoints {
        retained.string(key)?;
        retained.capacity::<u8>(payload.capacity(), "state_retained_vec_bytes")?;
    }
    Ok(retained.total)
}

#[cfg(test)]
fn set_research_local_durability_failpoint(failpoint: ResearchLocalDurabilityFailpoint) {
    DURABILITY_FAILPOINT.with(|current| current.set(failpoint));
}

#[cfg(test)]
fn research_local_durability_failpoint() -> ResearchLocalDurabilityFailpoint {
    DURABILITY_FAILPOINT.with(Cell::get)
}

fn validate_config(
    config: &ResearchLocalPersistenceConfig,
    schema: &str,
) -> Result<(), PersistenceError> {
    if schema.is_empty() {
        return Err(invalid_config("schema must be nonempty"));
    }
    let limits = &config.limits;
    if limits.max_key_bytes == 0
        || limits.max_record_bytes == 0
        || limits.max_records == 0
        || limits.max_state_bytes == 0
        || limits.max_stale_tmp_entries == 0
        || limits.max_task_allocation_bytes == 0
    {
        return Err(invalid_config("all six limits must be strictly positive"));
    }
    let root = config.root.as_os_str().as_bytes();
    if root == b"/"
        || !root.starts_with(b"/")
        || root.ends_with(b"/")
        || root.windows(2).any(|pair| pair == b"//")
    {
        return Err(invalid_config(
            "root must be an absolute normalized non-root Linux path",
        ));
    }
    if config
        .root
        .components()
        .any(|component| !matches!(component, Component::RootDir | Component::Normal(_)))
    {
        return Err(invalid_config(
            "root contains an empty, current, parent, or non-Linux component",
        ));
    }
    Ok(())
}

fn open_normalized_root(path: &Path) -> Result<OwnedFd, PersistenceError> {
    let mut current = rustix::fs::openat(
        rustix::fs::CWD,
        "/",
        directory_flags(),
        rustix::fs::Mode::empty(),
    )
    .map_err(|error| research_io(format!("root anchor open failed: {error}")))?;
    for component in path.components() {
        match component {
            Component::RootDir => {}
            Component::Normal(name) => {
                current = rustix::fs::openat(
                    &current,
                    name,
                    directory_flags(),
                    rustix::fs::Mode::empty(),
                )
                .map_err(|error| research_io(format!("root component open failed: {error}")))?;
            }
            _ => return Err(invalid_config("root is not lexically normalized")),
        }
    }
    Ok(current)
}

fn directory_flags() -> rustix::fs::OFlags {
    rustix::fs::OFlags::RDONLY
        | rustix::fs::OFlags::DIRECTORY
        | rustix::fs::OFlags::NOFOLLOW
        | rustix::fs::OFlags::CLOEXEC
}

fn validate_local_filesystem(fd: &OwnedFd) -> Result<(), PersistenceError> {
    let stats = rustix::fs::fstatfs(fd)
        .map_err(|error| unsupported_fs(format!("fstatfs failed: {error}")))?;
    let kind = stats.f_type as i64 as u64;
    // Linux magic values for known remote, userspace, overlay, and pseudo
    // filesystems. Unknown local filesystems remain admissible only if the
    // required file/directory fsync probes succeed.
    let rejected = [
        0x0000_6969, // NFS
        0x517b,      // SMB
        0xff53_4d42, // CIFS
        0x6573_5546, // FUSE
        0x794c_7630, // overlayfs
        0x0000_9fa0, // proc
        0x6265_6572, // sysfs
        0x1cd1,      // devpts
        0x7363_6673, // securityfs
        0x6462_6720, // debugfs
        0x6367_7270, // cgroup / cgroup2
    ];
    if rejected.contains(&kind) {
        return Err(unsupported_fs(format!(
            "filesystem magic 0x{kind:x} is not a supported local durable filesystem"
        )));
    }
    Ok(())
}

fn ensure_directory(
    parent: &OwnedFd,
    name: &str,
    expected_device: u64,
) -> Result<(), PersistenceError> {
    match rustix::fs::mkdirat(
        parent,
        name,
        rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR | rustix::fs::Mode::XUSR,
    ) {
        Ok(()) => rustix::fs::fsync(parent)
            .map_err(|error| research_io(format!("directory bootstrap fsync failed: {error}")))?,
        Err(error) if error == rustix::io::Errno::EXIST => {}
        Err(error) => {
            return Err(research_io(format!(
                "could not create bootstrap directory {name}: {error}"
            )));
        }
    }
    let child = open_child_directory(parent, name)?;
    validate_directory(&child, 0o700, Some(expected_device), name)?;
    Ok(())
}

fn open_child_directory(parent: &OwnedFd, name: &str) -> Result<OwnedFd, PersistenceError> {
    rustix::fs::openat(parent, name, directory_flags(), rustix::fs::Mode::empty())
        .map_err(|error| research_io(format!("directory {name} open failed: {error}")))
}

fn open_or_create_lock(
    locks_fd: &OwnedFd,
    expected_device: u64,
) -> Result<OwnedFd, PersistenceError> {
    let create_flags = rustix::fs::OFlags::RDWR
        | rustix::fs::OFlags::CREATE
        | rustix::fs::OFlags::EXCL
        | rustix::fs::OFlags::NOFOLLOW
        | rustix::fs::OFlags::CLOEXEC;
    let fd = match rustix::fs::openat(
        locks_fd,
        "writer.lock",
        create_flags,
        rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
    ) {
        Ok(fd) => {
            rustix::fs::fsync(locks_fd)
                .map_err(|error| research_io(format!("lock directory fsync failed: {error}")))?;
            fd
        }
        Err(error) if error == rustix::io::Errno::EXIST => rustix::fs::openat(
            locks_fd,
            "writer.lock",
            rustix::fs::OFlags::RDWR | rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::empty(),
        )
        .map_err(|error| research_io(format!("writer lock open failed: {error}")))?,
        Err(error) => return Err(research_io(format!("writer lock creation failed: {error}"))),
    };
    validate_regular(&fd, 0o600, Some(expected_device), Some(0), "writer.lock")?;
    Ok(fd)
}

fn precheck_root_names(
    root_fd: &OwnedFd,
    limits: &PersistenceLimits,
) -> Result<(), PersistenceError> {
    let names = read_names(
        root_fd,
        limits.max_stale_tmp_entries.saturating_add(4),
        "root_entries",
        limits,
    )?;
    for name in names {
        if matches!(name.as_str(), "FORMAT" | "locks" | "state")
            || valid_temp_name(&name, ".FORMAT")
        {
            continue;
        }
        return Err(integrity(format!("foreign root entry {name:?}")));
    }
    Ok(())
}

fn ensure_closed_lock_directory(
    locks_fd: &OwnedFd,
    limits: &PersistenceLimits,
    device: u64,
) -> Result<(), PersistenceError> {
    let names = read_names(locks_fd, 2, "lock_entries", limits)?;
    if names.as_slice() != ["writer.lock"] {
        return Err(integrity("locks directory must contain only writer.lock"));
    }
    let fd = rustix::fs::openat(
        locks_fd,
        "writer.lock",
        rustix::fs::OFlags::RDWR | rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    )
    .map_err(|error| research_io(format!("writer lock revalidation failed: {error}")))?;
    validate_regular(&fd, 0o600, Some(device), Some(0), "writer.lock")?;
    Ok(())
}

fn cleanup_stale_temps(
    root_fd: &OwnedFd,
    state_fd: &OwnedFd,
    limits: &PersistenceLimits,
    device: u64,
) -> Result<(), PersistenceError> {
    let root_names = read_names(
        root_fd,
        limits.max_stale_tmp_entries.saturating_add(4),
        "root_entries",
        limits,
    )?;
    let state_names = read_names(
        state_fd,
        limits.max_stale_tmp_entries.saturating_add(2),
        "state_entries",
        limits,
    )?;
    let mut stale: Vec<(&OwnedFd, String)> = Vec::new();
    stale
        .try_reserve_exact(
            limits
                .max_stale_tmp_entries
                .min(root_names.len() + state_names.len()),
        )
        .map_err(|_| limit("stale_temp_roster", u64::MAX, task_limit(limits)))?;
    for name in root_names {
        if matches!(name.as_str(), "FORMAT" | "locks" | "state") {
            continue;
        }
        if !valid_temp_name(&name, ".FORMAT") {
            return Err(integrity(format!("unknown root temp shape {name:?}")));
        }
        stale.push((root_fd, name));
    }
    for name in state_names {
        if name == STATE_FILE_NAME {
            continue;
        }
        if !valid_temp_name(&name, STATE_TEMP_PREFIX) {
            return Err(integrity(format!("unknown state temp shape {name:?}")));
        }
        stale.push((state_fd, name));
    }
    if stale.len() > limits.max_stale_tmp_entries {
        return Err(limit(
            "stale_tmp_entries",
            usize_u64(stale.len()),
            usize_u64(limits.max_stale_tmp_entries),
        ));
    }

    // Validate the complete cleanup roster before the first unlink.
    for (directory, name) in &stale {
        let stat = rustix::fs::statat(
            directory,
            name.as_str(),
            rustix::fs::AtFlags::SYMLINK_NOFOLLOW,
        )
        .map_err(|error| research_io(format!("stale temp stat failed: {error}")))?;
        validate_regular_stat(
            &stat,
            0o600,
            Some(device),
            Some(limits.max_state_bytes),
            name,
        )?;
    }
    let mut root_changed = false;
    let mut state_changed = false;
    for (directory, name) in stale {
        rustix::fs::unlinkat(directory, name.as_str(), rustix::fs::AtFlags::empty())
            .map_err(|error| research_io(format!("stale temp unlink failed: {error}")))?;
        root_changed |= std::ptr::eq(directory, root_fd);
        state_changed |= std::ptr::eq(directory, state_fd);
    }
    if root_changed {
        rustix::fs::fsync(root_fd)
            .map_err(|error| research_io(format!("root cleanup fsync failed: {error}")))?;
    }
    if state_changed {
        rustix::fs::fsync(state_fd)
            .map_err(|error| research_io(format!("state cleanup fsync failed: {error}")))?;
    }
    Ok(())
}

fn validate_closed_tree(
    root_fd: &OwnedFd,
    locks_fd: &OwnedFd,
    state_fd: &OwnedFd,
    limits: &PersistenceLimits,
    device: u64,
) -> Result<(), PersistenceError> {
    let mut root = read_names(root_fd, 4, "root_entries", limits)?;
    root.sort();
    for name in &root {
        if !matches!(name.as_str(), "FORMAT" | "locks" | "state") {
            return Err(integrity(format!("foreign stable root entry {name:?}")));
        }
    }
    let locks = read_names(locks_fd, 2, "lock_entries", limits)?;
    if locks.as_slice() != ["writer.lock"] {
        return Err(integrity("foreign stable lock entry"));
    }
    let state = read_names(state_fd, 2, "state_entries", limits)?;
    if state.iter().any(|name| name != STATE_FILE_NAME) {
        return Err(integrity("foreign stable state entry"));
    }
    validate_entry_shape(root_fd, "locks", true, 0o700, device, None)?;
    validate_entry_shape(root_fd, "state", true, 0o700, device, None)?;
    validate_entry_shape(locks_fd, "writer.lock", false, 0o600, device, Some(0))?;
    if entry_exists(root_fd, "FORMAT")? {
        validate_entry_shape(
            root_fd,
            "FORMAT",
            false,
            0o600,
            device,
            Some(FORMAT_BYTES.len() as u64),
        )?;
    }
    if entry_exists(state_fd, STATE_FILE_NAME)? {
        validate_entry_shape(
            state_fd,
            STATE_FILE_NAME,
            false,
            0o600,
            device,
            Some(limits.max_state_bytes),
        )?;
    }
    Ok(())
}

fn validate_entry_shape(
    directory: &OwnedFd,
    name: &str,
    is_directory: bool,
    mode: u32,
    device: u64,
    maximum_size: Option<u64>,
) -> Result<(), PersistenceError> {
    let stat = rustix::fs::statat(directory, name, rustix::fs::AtFlags::SYMLINK_NOFOLLOW)
        .map_err(|error| research_io(format!("entry {name} stat failed: {error}")))?;
    if is_directory {
        validate_directory_stat(&stat, mode, Some(device), name)
    } else {
        validate_regular_stat(&stat, mode, Some(device), maximum_size, name)
    }
}

fn validate_directory(
    fd: &OwnedFd,
    mode: u32,
    device: Option<u64>,
    label: &str,
) -> Result<rustix::fs::Stat, PersistenceError> {
    let stat = rustix::fs::fstat(fd)
        .map_err(|error| research_io(format!("{label} stat failed: {error}")))?;
    validate_directory_stat(&stat, mode, device, label)?;
    Ok(stat)
}

fn validate_directory_stat(
    stat: &rustix::fs::Stat,
    mode: u32,
    device: Option<u64>,
    label: &str,
) -> Result<(), PersistenceError> {
    if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::Directory {
        return Err(integrity(format!("{label} is not a directory")));
    }
    validate_owner_mode_device(stat, mode, device, label)
}

fn validate_regular(
    fd: &OwnedFd,
    mode: u32,
    device: Option<u64>,
    exact_size: Option<u64>,
    label: &str,
) -> Result<(), PersistenceError> {
    let stat = rustix::fs::fstat(fd)
        .map_err(|error| research_io(format!("{label} stat failed: {error}")))?;
    validate_regular_stat(&stat, mode, device, exact_size, label)
}

fn validate_regular_stat(
    stat: &rustix::fs::Stat,
    mode: u32,
    device: Option<u64>,
    maximum_or_exact_size: Option<u64>,
    label: &str,
) -> Result<(), PersistenceError> {
    if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::RegularFile
        || stat.st_nlink != 1
    {
        return Err(integrity(format!(
            "{label} is not a single-link regular file"
        )));
    }
    validate_owner_mode_device(stat, mode, device, label)?;
    let size = u64::try_from(stat.st_size)
        .map_err(|_| integrity(format!("{label} has a negative size")))?;
    if let Some(bound) = maximum_or_exact_size
        && size > bound
    {
        return Err(limit("file_bytes", size, bound));
    }
    Ok(())
}

fn validate_owner_mode_device(
    stat: &rustix::fs::Stat,
    expected_mode: u32,
    expected_device: Option<u64>,
    label: &str,
) -> Result<(), PersistenceError> {
    let actual_mode = stat.st_mode & 0o7777;
    if actual_mode != expected_mode {
        return Err(integrity(format!(
            "{label} mode is {actual_mode:o}, expected {expected_mode:o}"
        )));
    }
    if stat.st_uid != rustix::process::geteuid().as_raw() {
        return Err(integrity(format!("{label} is owned by another uid")));
    }
    if expected_device.is_some_and(|device| stat.st_dev != device) {
        return Err(unsupported_fs(format!(
            "{label} crosses the admitted root device"
        )));
    }
    Ok(())
}

fn read_names(
    directory: &OwnedFd,
    maximum: usize,
    stage: &str,
    limits: &PersistenceLimits,
) -> Result<Vec<String>, PersistenceError> {
    let mut names = Vec::new();
    names
        .try_reserve_exact(maximum.min(limits.max_stale_tmp_entries.saturating_add(4)))
        .map_err(|_| limit(stage, u64::MAX, task_limit(limits)))?;
    let mut entries = rustix::fs::Dir::read_from(directory)
        .map_err(|error| research_io(format!("directory enumeration failed: {error}")))?;
    for entry in &mut entries {
        let entry =
            entry.map_err(|error| research_io(format!("directory entry read failed: {error}")))?;
        let name = entry
            .file_name()
            .to_str()
            .map_err(|_| integrity("directory entry name is not UTF-8"))?;
        if name == "." || name == ".." {
            continue;
        }
        if names.len() == maximum {
            return Err(limit(
                stage,
                usize_u64(maximum.saturating_add(1)),
                usize_u64(maximum),
            ));
        }
        let mut owned = String::new();
        owned
            .try_reserve_exact(name.len())
            .map_err(|_| limit(stage, usize_u64(name.len()), task_limit(limits)))?;
        owned.push_str(name);
        names.push(owned);
    }
    names.sort();
    Ok(names)
}

fn valid_temp_name(name: &str, prefix: &str) -> bool {
    let Some(body) = name
        .strip_prefix(prefix)
        .and_then(|rest| rest.strip_prefix('.'))
        .and_then(|rest| rest.strip_suffix(".tmp"))
    else {
        return false;
    };
    let mut parts = body.split('.');
    let (Some(pid), Some(counter), Some(nonce), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    canonical_decimal(pid)
        && canonical_decimal(counter)
        && nonce.len() == 32
        && nonce
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
}

fn canonical_decimal(value: &str) -> bool {
    !value.is_empty()
        && value.as_bytes().iter().all(u8::is_ascii_digit)
        && (value == "0" || !value.starts_with('0'))
        && value.parse::<u64>().is_ok()
}

fn entry_exists(directory: &OwnedFd, name: &str) -> Result<bool, PersistenceError> {
    match rustix::fs::statat(directory, name, rustix::fs::AtFlags::SYMLINK_NOFOLLOW) {
        Ok(_) => Ok(true),
        Err(error) if error == rustix::io::Errno::NOENT => Ok(false),
        Err(error) => Err(research_io(format!(
            "entry existence check failed: {error}"
        ))),
    }
}

fn create_private_file(directory: &OwnedFd, name: &str) -> Result<OwnedFd, PersistenceError> {
    rustix::fs::openat(
        directory,
        name,
        rustix::fs::OFlags::WRONLY
            | rustix::fs::OFlags::CREATE
            | rustix::fs::OFlags::EXCL
            | rustix::fs::OFlags::NOFOLLOW
            | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
    )
    .map_err(|error| research_io(format!("exclusive temp creation failed: {error}")))
}

fn publish_state_bootstrap(
    state_fd: &OwnedFd,
    envelope: &[u8],
    limits: &PersistenceLimits,
) -> Result<(), PersistenceError> {
    let name = temp_name(
        STATE_TEMP_PREFIX,
        rustix::process::getpid().as_raw_nonzero().get(),
        0,
    );
    let file_fd = create_private_file(state_fd, &name)?;
    let mut file = File::from(file_fd);
    if let Err(error) = file.write_all(envelope).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = rustix::fs::unlinkat(state_fd, name.as_str(), rustix::fs::AtFlags::empty());
        return Err(research_io(format!(
            "bootstrap state write failed: {error}"
        )));
    }
    drop(file);
    rustix::fs::renameat(state_fd, name.as_str(), state_fd, STATE_FILE_NAME)
        .map_err(|error| research_io(format!("bootstrap state rename failed: {error}")))?;
    rustix::fs::fsync(state_fd)
        .map_err(|error| recovery(format!("bootstrap state fsync failed: {error}")))?;
    validate_entry_shape(
        state_fd,
        STATE_FILE_NAME,
        false,
        0o600,
        rustix::fs::fstat(state_fd)
            .map_err(|error| research_io(format!("state device stat failed: {error}")))?
            .st_dev,
        Some(limits.max_state_bytes),
    )
}

fn publish_format(root_fd: &OwnedFd) -> Result<(), PersistenceError> {
    let name = temp_name(
        ".FORMAT",
        rustix::process::getpid().as_raw_nonzero().get(),
        0,
    );
    let file_fd = create_private_file(root_fd, &name)?;
    let mut file = File::from(file_fd);
    if let Err(error) = file.write_all(FORMAT_BYTES).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = rustix::fs::unlinkat(root_fd, name.as_str(), rustix::fs::AtFlags::empty());
        return Err(research_io(format!("FORMAT temp write failed: {error}")));
    }
    drop(file);
    rustix::fs::renameat_with(
        root_fd,
        name.as_str(),
        root_fd,
        "FORMAT",
        rustix::fs::RenameFlags::NOREPLACE,
    )
    .map_err(|error| research_io(format!("FORMAT no-clobber install failed: {error}")))?;
    rustix::fs::fsync(root_fd)
        .map_err(|error| recovery(format!("FORMAT install fsync failed: {error}")))
}

fn validate_format(root_fd: &OwnedFd, device: u64) -> Result<(), PersistenceError> {
    let fd = rustix::fs::openat(
        root_fd,
        "FORMAT",
        rustix::fs::OFlags::RDONLY | rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    )
    .map_err(|error| research_io(format!("FORMAT open failed: {error}")))?;
    validate_regular(
        &fd,
        0o600,
        Some(device),
        Some(FORMAT_BYTES.len() as u64),
        "FORMAT",
    )?;
    let mut bytes = [0u8; FORMAT_BYTES.len()];
    File::from(fd)
        .read_exact(&mut bytes)
        .map_err(|error| research_io(format!("FORMAT read failed: {error}")))?;
    if bytes != FORMAT_BYTES {
        return Err(PersistenceError::ResearchUnsupportedFormat(
            "FORMAT bytes are not alfars-checkpoint-local-v2".into(),
        ));
    }
    Ok(())
}

fn temp_name(prefix: &str, pid: i32, counter: u64) -> String {
    format!(
        "{prefix}.{pid}.{counter}.{}.tmp",
        uuid::Uuid::new_v4().simple()
    )
}

fn invalid_config(reason: impl Into<String>) -> PersistenceError {
    PersistenceError::InvalidResearchConfig(reason.into())
}

fn unsupported_fs(reason: impl Into<String>) -> PersistenceError {
    PersistenceError::ResearchUnsupportedFilesystem(reason.into())
}

fn integrity(reason: impl Into<String>) -> PersistenceError {
    PersistenceError::ResearchIntegrity(reason.into())
}

fn recovery(reason: impl Into<String>) -> PersistenceError {
    PersistenceError::ResearchRecoveryRequired(reason.into())
}

fn research_io(reason: impl Into<String>) -> PersistenceError {
    PersistenceError::ResearchIo(reason.into())
}

fn limit(stage: impl Into<String>, requested: u64, limit: u64) -> PersistenceError {
    PersistenceError::ResearchLimitExceeded {
        stage: stage.into(),
        requested,
        limit,
    }
}

fn usize_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn task_limit(limits: &PersistenceLimits) -> u64 {
    usize_u64(limits.max_task_allocation_bytes)
}

// ---------------------------------------------------------------------------
// Canonical ALFARS-CKPT-V2 big-endian body encoder (`schema` + sorted `checkpoints`).
// ---------------------------------------------------------------------------

struct StateEncoder<'a> {
    out: Vec<u8>,
    limits: &'a PersistenceLimits,
    task_bytes: usize,
}

impl<'a> StateEncoder<'a> {
    fn new(
        limits: &'a PersistenceLimits,
        initial_task_bytes: usize,
    ) -> Result<Self, PersistenceError> {
        if initial_task_bytes > limits.max_task_allocation_bytes {
            return Err(limit(
                "state_encode_task",
                usize_u64(initial_task_bytes),
                task_limit(limits),
            ));
        }
        Ok(Self {
            out: Vec::new(),
            limits,
            task_bytes: initial_task_bytes,
        })
    }

    fn finish(self) -> Result<Vec<u8>, PersistenceError> {
        let envelope_len = self
            .out
            .len()
            .checked_add(STATE_HEADER_BYTES)
            .ok_or_else(|| {
                limit(
                    "state_envelope_bytes",
                    u64::MAX,
                    self.limits.max_state_bytes,
                )
            })?;
        if usize_u64(envelope_len) > self.limits.max_state_bytes {
            return Err(limit(
                "state_envelope_bytes",
                usize_u64(envelope_len),
                self.limits.max_state_bytes,
            ));
        }
        Ok(self.out)
    }

    fn raw(&mut self, bytes: &[u8]) -> Result<(), PersistenceError> {
        let new_len = self
            .out
            .len()
            .checked_add(bytes.len())
            .ok_or_else(|| limit("state_body_bytes", u64::MAX, self.limits.max_state_bytes))?;
        let envelope_len = new_len.checked_add(STATE_HEADER_BYTES).ok_or_else(|| {
            limit(
                "state_envelope_bytes",
                u64::MAX,
                self.limits.max_state_bytes,
            )
        })?;
        if usize_u64(envelope_len) > self.limits.max_state_bytes {
            return Err(limit(
                "state_envelope_bytes",
                usize_u64(envelope_len),
                self.limits.max_state_bytes,
            ));
        }
        if self.out.capacity().saturating_sub(self.out.len()) < bytes.len() {
            let needed = new_len.saturating_sub(self.out.capacity());
            let anticipated = self
                .task_bytes
                .checked_add(needed)
                .ok_or_else(|| limit("state_encode_task", u64::MAX, task_limit(self.limits)))?;
            if anticipated > self.limits.max_task_allocation_bytes {
                return Err(limit(
                    "state_encode_task",
                    usize_u64(anticipated),
                    task_limit(self.limits),
                ));
            }
            let old_capacity = self.out.capacity();
            self.out.try_reserve_exact(needed).map_err(|_| {
                limit(
                    "state_encode_reserve",
                    usize_u64(new_len),
                    task_limit(self.limits),
                )
            })?;
            let actual = self.out.capacity().saturating_sub(old_capacity);
            self.task_bytes = self
                .task_bytes
                .checked_add(actual)
                .ok_or_else(|| limit("state_encode_task", u64::MAX, task_limit(self.limits)))?;
            if self.task_bytes > self.limits.max_task_allocation_bytes {
                return Err(limit(
                    "state_encode_task",
                    usize_u64(self.task_bytes),
                    task_limit(self.limits),
                ));
            }
        }
        self.out.extend_from_slice(bytes);
        Ok(())
    }

    fn u32(&mut self, value: u32) -> Result<(), PersistenceError> {
        self.raw(&value.to_be_bytes())
    }

    fn u64(&mut self, value: u64) -> Result<(), PersistenceError> {
        self.raw(&value.to_be_bytes())
    }

    fn string_u32(&mut self, value: &str, stage: &str) -> Result<(), PersistenceError> {
        if value.len() > self.limits.max_key_bytes {
            return Err(limit(
                stage,
                usize_u64(value.len()),
                usize_u64(self.limits.max_key_bytes),
            ));
        }
        let len_u32 = u32::try_from(value.len())
            .map_err(|_| limit(stage, usize_u64(value.len()), u64::from(u32::MAX)))?;
        self.u32(len_u32)?;
        self.raw(value.as_bytes())
    }

    fn bytes_u64(&mut self, value: &[u8], stage: &str) -> Result<(), PersistenceError> {
        let len_u64 = usize_u64(value.len());
        if len_u64 > self.limits.max_record_bytes {
            return Err(limit(stage, len_u64, self.limits.max_record_bytes));
        }
        self.u64(len_u64)?;
        self.raw(value)
    }

    fn charge_proxy<T>(&mut self, count: usize, stage: &str) -> Result<usize, PersistenceError> {
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| limit(stage, u64::MAX, task_limit(self.limits)))?;
        self.task_bytes = self
            .task_bytes
            .checked_add(bytes)
            .ok_or_else(|| limit(stage, u64::MAX, task_limit(self.limits)))?;
        if self.task_bytes > self.limits.max_task_allocation_bytes {
            return Err(limit(
                stage,
                usize_u64(self.task_bytes),
                task_limit(self.limits),
            ));
        }
        Ok(bytes)
    }
}

fn encode_state(
    state: &StoreState,
    limits: &PersistenceLimits,
    initial_task_bytes: usize,
) -> Result<Vec<u8>, PersistenceError> {
    if state.schema.is_empty() {
        return Err(integrity("persisted schema is empty"));
    }
    if state.checkpoints.len() > limits.max_records {
        return Err(limit(
            "state_records",
            usize_u64(state.checkpoints.len()),
            usize_u64(limits.max_records),
        ));
    }
    let mut encoder = StateEncoder::new(limits, initial_task_bytes)?;
    encoder.string_u32(&state.schema, "schema_bytes")?;
    encoder.u64(usize_u64(state.checkpoints.len()))?;

    let mut entries: Vec<(&String, &Vec<u8>)> = Vec::new();
    entries
        .try_reserve_exact(state.checkpoints.len())
        .map_err(|_| {
            limit(
                "checkpoint_record_sort_proxy",
                usize_u64(state.checkpoints.len()),
                task_limit(limits),
            )
        })?;
    let proxy_bytes = encoder
        .charge_proxy::<(&String, &Vec<u8>)>(entries.capacity(), "checkpoint_record_sort_proxy")?;
    entries.extend(state.checkpoints.iter());
    entries.sort_unstable_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
    for (key, payload) in entries {
        encoder.string_u32(key, "state_key_bytes")?;
        encoder.bytes_u64(payload, "checkpoint_payload")?;
    }
    encoder.task_bytes = encoder.task_bytes.saturating_sub(proxy_bytes);
    encoder.finish()
}

fn build_envelope(
    body: &[u8],
    limits: &PersistenceLimits,
    initial_task_bytes: usize,
) -> Result<Vec<u8>, PersistenceError> {
    let total = STATE_HEADER_BYTES
        .checked_add(body.len())
        .ok_or_else(|| limit("state_envelope_bytes", u64::MAX, limits.max_state_bytes))?;
    if usize_u64(total) > limits.max_state_bytes {
        return Err(limit(
            "state_envelope_bytes",
            usize_u64(total),
            limits.max_state_bytes,
        ));
    }
    let task = initial_task_bytes
        .checked_add(total)
        .ok_or_else(|| limit("state_envelope_task", u64::MAX, task_limit(limits)))?;
    if task > limits.max_task_allocation_bytes {
        return Err(limit(
            "state_envelope_task",
            usize_u64(task),
            task_limit(limits),
        ));
    }
    let mut envelope = Vec::new();
    envelope.try_reserve_exact(total).map_err(|_| {
        limit(
            "state_envelope_reserve",
            usize_u64(total),
            task_limit(limits),
        )
    })?;
    envelope.extend_from_slice(STATE_MAGIC);
    envelope.extend_from_slice(&STATE_WIRE_VERSION.to_be_bytes());
    envelope.extend_from_slice(&0u16.to_be_bytes());
    envelope.extend_from_slice(&usize_u64(body.len()).to_be_bytes());
    envelope.extend_from_slice(&Sha256::digest(body));
    envelope.extend_from_slice(body);
    Ok(envelope)
}

// ---------------------------------------------------------------------------
// Context-carrying bounded ALFARS-CKPT-V2 decoder.
// ---------------------------------------------------------------------------

struct StateDecoder<'a> {
    input: &'a [u8],
    position: usize,
    limits: &'a PersistenceLimits,
    task_bytes: usize,
}

impl<'a> StateDecoder<'a> {
    fn new(
        input: &'a [u8],
        limits: &'a PersistenceLimits,
        initial_task_bytes: usize,
    ) -> Result<Self, PersistenceError> {
        if initial_task_bytes > limits.max_task_allocation_bytes {
            return Err(limit(
                "state_decode_task",
                usize_u64(initial_task_bytes),
                task_limit(limits),
            ));
        }
        Ok(Self {
            input,
            position: 0,
            limits,
            task_bytes: initial_task_bytes,
        })
    }

    fn remaining(&self) -> usize {
        self.input.len().saturating_sub(self.position)
    }

    fn take(&mut self, count: usize, stage: &str) -> Result<&'a [u8], PersistenceError> {
        let end = self
            .position
            .checked_add(count)
            .ok_or_else(|| integrity(format!("{stage} offset overflow")))?;
        let bytes = self
            .input
            .get(self.position..end)
            .ok_or_else(|| integrity(format!("{stage} is truncated")))?;
        self.position = end;
        Ok(bytes)
    }

    fn u32(&mut self, stage: &str) -> Result<u32, PersistenceError> {
        let bytes: [u8; 4] = self
            .take(4, stage)?
            .try_into()
            .map_err(|_| integrity(format!("{stage} width is invalid")))?;
        Ok(u32::from_be_bytes(bytes))
    }

    fn u64(&mut self, stage: &str) -> Result<u64, PersistenceError> {
        let bytes: [u8; 8] = self
            .take(8, stage)?
            .try_into()
            .map_err(|_| integrity(format!("{stage} width is invalid")))?;
        Ok(u64::from_be_bytes(bytes))
    }

    fn len_u64(
        &mut self,
        stage: &str,
        minimum_element_bytes: usize,
    ) -> Result<usize, PersistenceError> {
        let encoded = self.u64(stage)?;
        let length =
            usize::try_from(encoded).map_err(|_| limit(stage, encoded, task_limit(self.limits)))?;
        if minimum_element_bytes != 0 && length > self.remaining() / minimum_element_bytes {
            return Err(limit(
                stage,
                encoded,
                usize_u64(self.remaining() / minimum_element_bytes),
            ));
        }
        Ok(length)
    }

    fn charge(&mut self, bytes: usize, stage: &str) -> Result<(), PersistenceError> {
        self.task_bytes = self
            .task_bytes
            .checked_add(bytes)
            .ok_or_else(|| limit(stage, u64::MAX, task_limit(self.limits)))?;
        if self.task_bytes > self.limits.max_task_allocation_bytes {
            return Err(limit(
                stage,
                usize_u64(self.task_bytes),
                task_limit(self.limits),
            ));
        }
        Ok(())
    }

    fn reserve_vec<T>(
        &mut self,
        values: &mut Vec<T>,
        count: usize,
        stage: &str,
    ) -> Result<(), PersistenceError> {
        let logical = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| limit(stage, u64::MAX, task_limit(self.limits)))?;
        if self
            .task_bytes
            .checked_add(logical)
            .is_none_or(|total| total > self.limits.max_task_allocation_bytes)
        {
            return Err(limit(
                stage,
                usize_u64(self.task_bytes.saturating_add(logical)),
                task_limit(self.limits),
            ));
        }
        let old = values.capacity();
        values
            .try_reserve_exact(count)
            .map_err(|_| limit(stage, usize_u64(count), task_limit(self.limits)))?;
        self.charge(
            values
                .capacity()
                .saturating_sub(old)
                .saturating_mul(std::mem::size_of::<T>()),
            stage,
        )
    }

    fn reserve_map<V>(
        &mut self,
        values: &mut HashMap<String, V>,
        count: usize,
        stage: &str,
    ) -> Result<(), PersistenceError> {
        let logical = count
            .checked_mul(std::mem::size_of::<(String, V)>())
            .ok_or_else(|| limit(stage, u64::MAX, task_limit(self.limits)))?;
        if self
            .task_bytes
            .checked_add(logical)
            .is_none_or(|total| total > self.limits.max_task_allocation_bytes)
        {
            return Err(limit(
                stage,
                usize_u64(self.task_bytes.saturating_add(logical)),
                task_limit(self.limits),
            ));
        }
        let old = values.capacity();
        values
            .try_reserve(count)
            .map_err(|_| limit(stage, usize_u64(count), task_limit(self.limits)))?;
        self.charge(
            values
                .capacity()
                .saturating_sub(old)
                .saturating_mul(std::mem::size_of::<(String, V)>()),
            stage,
        )
    }

    fn string_u32(&mut self, stage: &str) -> Result<String, PersistenceError> {
        let encoded = self.u32(stage)?;
        let length = usize::try_from(encoded)
            .map_err(|_| limit(stage, u64::from(encoded), task_limit(self.limits)))?;
        if length > self.limits.max_key_bytes {
            return Err(limit(
                stage,
                usize_u64(length),
                usize_u64(self.limits.max_key_bytes),
            ));
        }
        let source = self.take(length, stage)?;
        let source = std::str::from_utf8(source)
            .map_err(|_| integrity(format!("{stage} is not valid UTF-8")))?;
        let mut value = String::new();
        value
            .try_reserve_exact(length)
            .map_err(|_| limit(stage, usize_u64(length), task_limit(self.limits)))?;
        self.charge(value.capacity(), stage)?;
        value.push_str(source);
        Ok(value)
    }

    fn bytes_u64(&mut self, stage: &str) -> Result<Vec<u8>, PersistenceError> {
        let length = self.len_u64(stage, 1)?;
        if usize_u64(length) > self.limits.max_record_bytes {
            return Err(limit(
                stage,
                usize_u64(length),
                self.limits.max_record_bytes,
            ));
        }
        let source = self.take(length, stage)?;
        let mut value = Vec::new();
        value
            .try_reserve_exact(length)
            .map_err(|_| limit(stage, usize_u64(length), task_limit(self.limits)))?;
        self.charge(value.capacity(), stage)?;
        value.extend_from_slice(source);
        Ok(value)
    }
}

fn decode_state(
    body: &[u8],
    limits: &PersistenceLimits,
    initial_task_bytes: usize,
) -> Result<(StoreState, usize), PersistenceError> {
    let mut decoder = StateDecoder::new(body, limits, initial_task_bytes)?;
    let schema = decoder.string_u32("schema_bytes")?;
    if schema.is_empty() {
        return Err(integrity("persisted schema is empty"));
    }

    // Each checkpoint entry requires at least 4 (key_len: u32) + 8 (val_len: u64) = 12 bytes.
    let count = decoder.len_u64("checkpoint_record_count", 12)?;
    if count > limits.max_records {
        return Err(limit(
            "state_records",
            usize_u64(count),
            usize_u64(limits.max_records),
        ));
    }

    let mut proxy: Vec<(String, Vec<u8>)> = Vec::new();
    decoder.reserve_vec(&mut proxy, count, "checkpoint_record_proxy")?;
    let proxy_bytes = proxy
        .capacity()
        .saturating_mul(std::mem::size_of::<(String, Vec<u8>)>());
    for _ in 0..count {
        let key = decoder.string_u32("state_key_bytes")?;
        let value = decoder.bytes_u64("checkpoint_payload")?;
        if proxy
            .last()
            .is_some_and(|(previous, _)| previous.as_bytes() >= key.as_bytes())
        {
            return Err(integrity(
                "checkpoint_record keys are duplicate or nonascending",
            ));
        }
        proxy.push((key, value));
    }

    if decoder.position != body.len() {
        return Err(integrity("state body contains trailing bytes"));
    }

    let mut checkpoints = HashMap::new();
    decoder.reserve_map(&mut checkpoints, count, "checkpoint_record_map")?;
    for (key, value) in proxy {
        if checkpoints.insert(key, value).is_some() {
            return Err(integrity("checkpoint_record contains a duplicate key"));
        }
    }
    decoder.task_bytes = decoder.task_bytes.saturating_sub(proxy_bytes);
    Ok((
        StoreState {
            schema,
            checkpoints,
        },
        decoder.task_bytes,
    ))
}

fn load_state(
    state_fd: &OwnedFd,
    limits: &PersistenceLimits,
) -> Result<StoreState, PersistenceError> {
    let fd = rustix::fs::openat(
        state_fd,
        STATE_FILE_NAME,
        rustix::fs::OFlags::RDONLY | rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    )
    .map_err(|error| research_io(format!("state file open failed: {error}")))?;
    let stat = rustix::fs::fstat(&fd)
        .map_err(|error| research_io(format!("state file stat failed: {error}")))?;
    validate_regular_stat(
        &stat,
        0o600,
        Some(
            rustix::fs::fstat(state_fd)
                .map_err(|error| research_io(format!("state directory stat failed: {error}")))?
                .st_dev,
        ),
        Some(limits.max_state_bytes),
        STATE_FILE_NAME,
    )?;
    let length = usize::try_from(stat.st_size)
        .map_err(|_| limit("state_file_bytes", u64::MAX, limits.max_state_bytes))?;
    if length < STATE_HEADER_BYTES {
        return Err(integrity("state envelope is shorter than its fixed header"));
    }
    if length > limits.max_task_allocation_bytes {
        return Err(limit(
            "state_read_task",
            usize_u64(length),
            task_limit(limits),
        ));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(|_| limit("state_read_reserve", usize_u64(length), task_limit(limits)))?;
    bytes.resize(length, 0);
    let mut file = File::from(fd);
    file.read_exact(&mut bytes)
        .map_err(|error| research_io(format!("state file read failed: {error}")))?;
    let mut trailing = [0u8; 1];
    if file
        .read(&mut trailing)
        .map_err(|error| research_io(format!("state EOF check failed: {error}")))?
        != 0
    {
        return Err(integrity("state file grew during bounded read"));
    }
    if bytes.get(..16) != Some(STATE_MAGIC.as_slice()) {
        return Err(PersistenceError::ResearchUnsupportedFormat(
            "state magic is unknown".into(),
        ));
    }
    let version = u16::from_be_bytes(
        bytes[16..18]
            .try_into()
            .map_err(|_| integrity("state wire version is truncated"))?,
    );
    if version != STATE_WIRE_VERSION {
        return Err(PersistenceError::ResearchUnsupportedFormat(format!(
            "state wire version {version} is unsupported"
        )));
    }
    let flags = u16::from_be_bytes(
        bytes[18..20]
            .try_into()
            .map_err(|_| integrity("state flags field is truncated"))?,
    );
    if flags != 0 {
        return Err(PersistenceError::ResearchUnsupportedFormat(
            "state flags field is nonzero".into(),
        ));
    }
    let body_len_u64 = u64::from_be_bytes(
        bytes[20..28]
            .try_into()
            .map_err(|_| integrity("state body length is truncated"))?,
    );
    let body_len = usize::try_from(body_len_u64)
        .map_err(|_| limit("state_body_bytes", body_len_u64, limits.max_state_bytes))?;
    let expected = STATE_HEADER_BYTES
        .checked_add(body_len)
        .ok_or_else(|| limit("state_envelope_bytes", u64::MAX, limits.max_state_bytes))?;
    if expected != bytes.len() {
        return Err(integrity("state body length does not match exact EOF"));
    }
    let body = &bytes[STATE_HEADER_BYTES..];
    if bytes[28..60] != Sha256::digest(body)[..] {
        return Err(integrity("state body SHA-256 mismatch"));
    }
    let (state, decode_task) = decode_state(body, limits, bytes.capacity())?;
    let canonical = encode_state(&state, limits, decode_task)?;
    if canonical != body {
        return Err(integrity("state body is not canonical"));
    }
    Ok(state)
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;
    use std::process::Command;
    use std::sync::Mutex;

    use super::*;

    const CHILD_ACTION_ENV: &str = "ALFARS_RLOCAL_TEST_CHILD_ACTION";
    const CHILD_ANCHOR_ENV: &str = "ALFARS_RLOCAL_TEST_CHILD_ANCHOR";
    const CHILD_GENERATION_ENV: &str = "ALFARS_RLOCAL_TEST_GENERATION";
    const CHILD_ROOT_ENV: &str = "ALFARS_RLOCAL_TEST_ROOT";
    const INFRASTRUCTURE_SCHEMA: &str = "alfars-checkpoint-local-infrastructure-v2";

    // Prevent parallel `Command::new()` fork() calls in sibling tests from briefly
    // inheriting another test's `O_CLOEXEC` flock fd before execve completes.
    static SUBPROCESS_LOCK: Mutex<()> = Mutex::new(());

    fn config(root: PathBuf) -> ResearchLocalPersistenceConfig {
        ResearchLocalPersistenceConfig {
            root,
            limits: PersistenceLimits {
                max_key_bytes: 4 * 1024,
                max_record_bytes: 64 * 1024,
                max_records: 1024,
                max_state_bytes: 1024 * 1024,
                max_stale_tmp_entries: 32,
                max_task_allocation_bytes: 1024 * 1024,
            },
        }
    }

    fn admitted_root() -> tempfile::TempDir {
        let root = tempfile::tempdir().expect("create caller-owned persistence root");
        std::fs::set_permissions(root.path(), std::fs::Permissions::from_mode(0o700))
            .expect("set exact admitted root mode");
        root
    }

    /// Infrastructure-only state containing strictly opaque checkpoint bytes.
    fn infrastructure_state(generation: u64) -> StoreState {
        StoreState {
            schema: INFRASTRUCTURE_SCHEMA.into(),
            checkpoints: HashMap::from([
                (
                    format!("checkpoint.alpha.{generation}"),
                    format!("persistence-infrastructure-alpha-{generation}").into_bytes(),
                ),
                (
                    format!("checkpoint.beta.{generation}"),
                    format!("persistence-infrastructure-beta-{generation}").into_bytes(),
                ),
                (
                    "checkpoint.generation".into(),
                    generation.to_be_bytes().to_vec(),
                ),
            ]),
        }
    }

    fn assert_infrastructure_state(state: &StoreState, generation: u64) {
        let expected = infrastructure_state(generation);
        assert_eq!(state.schema, expected.schema);
        assert_eq!(state.checkpoints, expected.checkpoints);
    }

    fn child_seed_full(root: PathBuf, generation: u64) {
        let store =
            ResearchLocalPersistenceStore::open(&config(root), INFRASTRUCTURE_SCHEMA.into())
                .expect("fresh child opens research-local infrastructure store");
        store
            .transaction(|state, _| {
                *state = infrastructure_state(generation);
                Ok(())
            })
            .expect("fresh child publishes ALFARS-CKPT-V2 checkpoints");
    }

    fn child_verify_full(root: PathBuf, generation: u64) {
        let store =
            ResearchLocalPersistenceStore::open(&config(root), INFRASTRUCTURE_SCHEMA.into())
                .expect("genuinely fresh child reopens research-local infrastructure store");
        store
            .observe(|state, _| {
                assert_infrastructure_state(state, generation);
                Ok(())
            })
            .expect("fresh child verifies ALFARS-CKPT-V2 checkpoints");
    }

    fn child_mutate_with_failpoint(
        root: PathBuf,
        successor_generation: u64,
        failpoint: ResearchLocalDurabilityFailpoint,
    ) {
        let store =
            ResearchLocalPersistenceStore::open(&config(root), INFRASTRUCTURE_SCHEMA.into())
                .expect("fresh child opens predecessor");
        let shared_clone = store.clone();
        set_research_local_durability_failpoint(failpoint);
        let result = store.transaction(|state, _| {
            *state = infrastructure_state(successor_generation);
            Ok(())
        });
        set_research_local_durability_failpoint(ResearchLocalDurabilityFailpoint::None);

        match failpoint {
            ResearchLocalDurabilityFailpoint::BeforeRename => {
                assert!(matches!(result, Err(PersistenceError::ResearchIo(_))));
                for handle in [&store, &shared_clone] {
                    handle
                        .observe(|state, _| {
                            assert_infrastructure_state(state, successor_generation - 1);
                            Ok(())
                        })
                        .expect("pre-rename failure leaves each clone on the predecessor");
                }
            }
            ResearchLocalDurabilityFailpoint::AfterRenameBeforeDirectoryFsync
            | ResearchLocalDurabilityFailpoint::LostAcknowledgement => {
                assert!(matches!(
                    result,
                    Err(PersistenceError::ResearchWriteIndeterminate(_))
                ));
                for handle in [&store, &shared_clone] {
                    assert!(matches!(
                        handle.observe(|_, _| Ok(())),
                        Err(PersistenceError::ResearchRecoveryRequired(_))
                    ));
                }
            }
            ResearchLocalDurabilityFailpoint::None => {
                panic!("mutation child requires an injected durability failure")
            }
        }
    }

    fn child_verify_predecessor_or_successor(root: PathBuf, successor_generation: u64) {
        let store =
            ResearchLocalPersistenceStore::open(&config(root), INFRASTRUCTURE_SCHEMA.into())
                .expect("fresh child recovers after the indeterminate writer exits");
        store
            .observe(|state, _| {
                let predecessor_generation = successor_generation - 1;
                let observed = state
                    .checkpoints
                    .get("checkpoint.generation")
                    .expect("generation marker present");
                if observed.as_slice() == predecessor_generation.to_be_bytes() {
                    assert_infrastructure_state(state, predecessor_generation);
                } else {
                    assert_eq!(observed.as_slice(), successor_generation.to_be_bytes());
                    assert_infrastructure_state(state, successor_generation);
                }
                Ok(())
            })
            .expect("fresh child sees only a complete predecessor or successor");
    }

    fn run_child_action(anchor: &str) -> bool {
        let Some(action) = std::env::var_os(CHILD_ACTION_ENV) else {
            return false;
        };
        assert_eq!(
            std::env::var(CHILD_ANCHOR_ENV).expect("child anchor environment"),
            anchor
        );
        let root = PathBuf::from(std::env::var_os(CHILD_ROOT_ENV).expect("child root environment"));
        let generation = std::env::var(CHILD_GENERATION_ENV)
            .expect("child generation environment")
            .parse::<u64>()
            .expect("child generation is a u64");
        let action = action.to_string_lossy();
        match action.as_ref() {
            "seed-full" => child_seed_full(root, generation),
            "verify-full" => child_verify_full(root, generation),
            "mutate-before-rename" => child_mutate_with_failpoint(
                root,
                generation,
                ResearchLocalDurabilityFailpoint::BeforeRename,
            ),
            "mutate-after-rename" => child_mutate_with_failpoint(
                root,
                generation,
                ResearchLocalDurabilityFailpoint::AfterRenameBeforeDirectoryFsync,
            ),
            "mutate-lost-ack" => child_mutate_with_failpoint(
                root,
                generation,
                ResearchLocalDurabilityFailpoint::LostAcknowledgement,
            ),
            "verify-either" => child_verify_predecessor_or_successor(root, generation),
            unknown => panic!("unknown research-local child action {unknown}"),
        }
        eprintln!("ALFARS_RLOCAL_CHILD_OK:{anchor}:{action}");
        true
    }

    fn spawn_fresh_child(anchor: &str, root: &Path, action: &str, generation: u64) {
        let exact_name = format!("checkpoint::local::tests::{anchor}");
        let output = Command::new(std::env::current_exe().expect("locate current test binary"))
            .arg("--exact")
            .arg(&exact_name)
            .arg("--nocapture")
            .arg("--test-threads=1")
            .env(CHILD_ACTION_ENV, action)
            .env(CHILD_ANCHOR_ENV, anchor)
            .env(CHILD_GENERATION_ENV, generation.to_string())
            .env(CHILD_ROOT_ENV, root)
            .output()
            .expect("spawn genuinely fresh OS test child");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "fresh child {action} failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        let marker = format!("ALFARS_RLOCAL_CHILD_OK:{anchor}:{action}");
        assert!(
            stdout.contains(&marker) || stderr.contains(&marker),
            "fresh child did not execute exact anchor {exact_name}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }

    fn assert_closed_state_directory(root: &Path) {
        let mut state_names: Vec<_> = std::fs::read_dir(root.join("state"))
            .expect("enumerate state directory")
            .map(|entry| entry.expect("read state entry").file_name())
            .collect();
        state_names.sort();
        assert_eq!(state_names, [STATE_FILE_NAME]);
    }

    #[test]
    fn persistence_disk_backend_atomic_write() {
        if run_child_action("persistence_disk_backend_atomic_write") {
            return;
        }
        let _guard = SUBPROCESS_LOCK.lock().expect("subprocess lock");
        let root = admitted_root();
        let config = config(root.path().to_path_buf());
        let store = ResearchLocalPersistenceStore::open(&config, INFRASTRUCTURE_SCHEMA.into())
            .expect("open research-local store");
        assert!(matches!(
            ResearchLocalPersistenceStore::open(&config, INFRASTRUCTURE_SCHEMA.into()),
            Err(PersistenceError::ResearchStoreBusy)
        ));
        drop(store);

        spawn_fresh_child(
            "persistence_disk_backend_atomic_write",
            root.path(),
            "seed-full",
            1,
        );
        spawn_fresh_child(
            "persistence_disk_backend_atomic_write",
            root.path(),
            "verify-full",
            1,
        );
        spawn_fresh_child(
            "persistence_disk_backend_atomic_write",
            root.path(),
            "mutate-before-rename",
            2,
        );
        spawn_fresh_child(
            "persistence_disk_backend_atomic_write",
            root.path(),
            "verify-full",
            1,
        );
        assert_closed_state_directory(root.path());

        let post_rename_root = admitted_root();
        spawn_fresh_child(
            "persistence_disk_backend_atomic_write",
            post_rename_root.path(),
            "seed-full",
            1,
        );
        spawn_fresh_child(
            "persistence_disk_backend_atomic_write",
            post_rename_root.path(),
            "mutate-after-rename",
            2,
        );
        spawn_fresh_child(
            "persistence_disk_backend_atomic_write",
            post_rename_root.path(),
            "verify-either",
            2,
        );
        assert_closed_state_directory(post_rename_root.path());

        let lost_ack_root = admitted_root();
        spawn_fresh_child(
            "persistence_disk_backend_atomic_write",
            lost_ack_root.path(),
            "seed-full",
            1,
        );
        spawn_fresh_child(
            "persistence_disk_backend_atomic_write",
            lost_ack_root.path(),
            "mutate-lost-ack",
            2,
        );
        spawn_fresh_child(
            "persistence_disk_backend_atomic_write",
            lost_ack_root.path(),
            "verify-full",
            2,
        );
        assert_closed_state_directory(lost_ack_root.path());
    }

    #[test]
    fn persistence_disk_restart_resume() {
        if run_child_action("persistence_disk_restart_resume") {
            return;
        }
        let _guard = SUBPROCESS_LOCK.lock().expect("subprocess lock");
        let root = admitted_root();
        spawn_fresh_child(
            "persistence_disk_restart_resume",
            root.path(),
            "seed-full",
            1,
        );
        spawn_fresh_child(
            "persistence_disk_restart_resume",
            root.path(),
            "verify-full",
            1,
        );
        assert_closed_state_directory(root.path());
    }

    #[test]
    fn persistence_disk_full_state_roundtrip() {
        if run_child_action("persistence_disk_full_state_roundtrip") {
            return;
        }
        let _guard = SUBPROCESS_LOCK.lock().expect("subprocess lock");
        let golden_root = admitted_root();
        let config = config(golden_root.path().to_path_buf());
        let schema = "alfars-checkpoint-local-v2-golden";
        {
            let store = ResearchLocalPersistenceStore::open(&config, schema.into())
                .expect("bootstrap canonical empty ALFARS-CKPT-V2 persistence state");
            store
                .observe(|state, _| {
                    assert_eq!(state.schema, schema);
                    assert!(state.checkpoints.is_empty());
                    Ok(())
                })
                .expect("observe canonical empty state");
        }
        let format_before = std::fs::read(golden_root.path().join("FORMAT")).expect("read FORMAT");
        let state_before = std::fs::read(golden_root.path().join("state").join(STATE_FILE_NAME))
            .expect("read canonical V2 state");

        // Verify exact ALFARS-CKPT-V2 empty wire layout byte-for-byte.
        let mut expected_body = Vec::new();
        expected_body.extend_from_slice(&(schema.len() as u32).to_be_bytes());
        expected_body.extend_from_slice(schema.as_bytes());
        expected_body.extend_from_slice(&0u64.to_be_bytes());
        let mut expected_envelope = Vec::new();
        expected_envelope.extend_from_slice(b"ALFARS-CKPT-V2\0\0");
        expected_envelope.extend_from_slice(&2u16.to_be_bytes());
        expected_envelope.extend_from_slice(&0u16.to_be_bytes());
        expected_envelope.extend_from_slice(&(expected_body.len() as u64).to_be_bytes());
        expected_envelope.extend_from_slice(&Sha256::digest(&expected_body));
        expected_envelope.extend_from_slice(&expected_body);

        assert_eq!(format_before, b"alfars-checkpoint-local-v2");
        assert_eq!(state_before, expected_envelope);

        let reopened = ResearchLocalPersistenceStore::open(&config, schema.into())
            .expect("reopen canonical empty state");
        drop(reopened);
        assert_eq!(
            format_before,
            std::fs::read(golden_root.path().join("FORMAT")).expect("reread FORMAT")
        );
        assert_eq!(
            state_before,
            std::fs::read(golden_root.path().join("state").join(STATE_FILE_NAME))
                .expect("reread canonical V2 state")
        );
        assert_closed_state_directory(golden_root.path());

        let full_root = admitted_root();
        spawn_fresh_child(
            "persistence_disk_full_state_roundtrip",
            full_root.path(),
            "seed-full",
            1,
        );
        spawn_fresh_child(
            "persistence_disk_full_state_roundtrip",
            full_root.path(),
            "verify-full",
            1,
        );
        assert_closed_state_directory(full_root.path());
    }

    #[test]
    fn ckpt_v2_wire_format_rejects_corruption_and_noncanonical_order() {
        let _guard = SUBPROCESS_LOCK.lock().expect("subprocess lock");
        let root = admitted_root();
        let cfg = config(root.path().to_path_buf());
        let schema = "ckpt-v2-validation";
        {
            let store = ResearchLocalPersistenceStore::open(&cfg, schema.into())
                .expect("open store for wire format tests");
            store
                .transaction(|state, _| {
                    state.checkpoints.insert("b".into(), b"second".to_vec());
                    state.checkpoints.insert("a".into(), b"first".to_vec());
                    Ok(())
                })
                .expect("write two checkpoints");
        }
        let state_path = root.path().join("state").join(STATE_FILE_NAME);
        let original = std::fs::read(&state_path).expect("read state-v2.bin");

        // Verify keys are encoded in strictly ascending order ("a" before "b").
        let body = &original[STATE_HEADER_BYTES..];
        let mut expected_body = Vec::new();
        expected_body.extend_from_slice(&(schema.len() as u32).to_be_bytes());
        expected_body.extend_from_slice(schema.as_bytes());
        expected_body.extend_from_slice(&2u64.to_be_bytes());
        for (k, v) in [("a", b"first".as_slice()), ("b", b"second".as_slice())] {
            expected_body.extend_from_slice(&(k.len() as u32).to_be_bytes());
            expected_body.extend_from_slice(k.as_bytes());
            expected_body.extend_from_slice(&(v.len() as u64).to_be_bytes());
            expected_body.extend_from_slice(v);
        }
        assert_eq!(body, expected_body.as_slice());

        // 1. Old v1 magic rejected as UnsupportedFormat.
        let mut bad_magic = original.clone();
        bad_magic[..16].copy_from_slice(b"ALFARS-RLOCAL1\0\0");
        std::fs::write(&state_path, &bad_magic).unwrap();
        assert!(matches!(
            ResearchLocalPersistenceStore::open(&cfg, schema.into()),
            Err(PersistenceError::ResearchUnsupportedFormat(_))
        ));

        // 2. Wrong wire version rejected as UnsupportedFormat.
        let mut bad_ver = original.clone();
        bad_ver[16..18].copy_from_slice(&1u16.to_be_bytes());
        std::fs::write(&state_path, &bad_ver).unwrap();
        assert!(matches!(
            ResearchLocalPersistenceStore::open(&cfg, schema.into()),
            Err(PersistenceError::ResearchUnsupportedFormat(_))
        ));

        // 3. Non-zero reserved flags rejected as UnsupportedFormat.
        let mut bad_flags = original.clone();
        bad_flags[18..20].copy_from_slice(&1u16.to_be_bytes());
        std::fs::write(&state_path, &bad_flags).unwrap();
        assert!(matches!(
            ResearchLocalPersistenceStore::open(&cfg, schema.into()),
            Err(PersistenceError::ResearchUnsupportedFormat(_))
        ));

        // 4. SHA-256 bit flip rejected as Integrity.
        let mut bad_sha = original.clone();
        bad_sha[STATE_HEADER_BYTES] ^= 0xff;
        std::fs::write(&state_path, &bad_sha).unwrap();
        assert!(matches!(
            ResearchLocalPersistenceStore::open(&cfg, schema.into()),
            Err(PersistenceError::ResearchIntegrity(_))
        ));

        // 5. Unsorted body ("b" before "a") with valid SHA-256 rejected as Integrity.
        let mut unsorted_body = Vec::new();
        unsorted_body.extend_from_slice(&(schema.len() as u32).to_be_bytes());
        unsorted_body.extend_from_slice(schema.as_bytes());
        unsorted_body.extend_from_slice(&2u64.to_be_bytes());
        for (k, v) in [("b", b"second".as_slice()), ("a", b"first".as_slice())] {
            unsorted_body.extend_from_slice(&(k.len() as u32).to_be_bytes());
            unsorted_body.extend_from_slice(k.as_bytes());
            unsorted_body.extend_from_slice(&(v.len() as u64).to_be_bytes());
            unsorted_body.extend_from_slice(v);
        }
        let unsorted_env = build_envelope(&unsorted_body, &cfg.limits, 0).unwrap();
        std::fs::write(&state_path, &unsorted_env).unwrap();
        assert!(matches!(
            ResearchLocalPersistenceStore::open(&cfg, schema.into()),
            Err(PersistenceError::ResearchIntegrity(_))
        ));

        // 6. Trailing byte in body with valid SHA-256 rejected as Integrity.
        let mut trailing_body = expected_body.clone();
        trailing_body.push(0x00);
        let trailing_env = build_envelope(&trailing_body, &cfg.limits, 0).unwrap();
        std::fs::write(&state_path, &trailing_env).unwrap();
        assert!(matches!(
            ResearchLocalPersistenceStore::open(&cfg, schema.into()),
            Err(PersistenceError::ResearchIntegrity(_))
        ));

        // Restore valid state and confirm reopen succeeds.
        std::fs::write(&state_path, &original).unwrap();
        let reopened = ResearchLocalPersistenceStore::open(&cfg, schema.into()).unwrap();
        reopened
            .observe(|st, _| {
                assert_eq!(
                    st.checkpoints.get("a").map(Vec::as_slice),
                    Some(b"first".as_slice())
                );
                assert_eq!(
                    st.checkpoints.get("b").map(Vec::as_slice),
                    Some(b"second".as_slice())
                );
                Ok(())
            })
            .unwrap();
    }
}
