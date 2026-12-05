//! Checked durable research-local persistence (CR-091; persistence I-41/I-42).
//!
//! This is deliberately a distinct handle from [`super::PersistenceStore`].
//! The legacy store remains process-local and infallible to construct; this
//! handle owns a lifetime filesystem lock and routes every observation and
//! mutation through a checked error channel.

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

use alfars_core::ids::{DataVersion, DatasetHandle, SchemaVersion};
use alfars_core::time::{Date, DateRange, Frequency, ResearchCutoff, Timestamp, TradingDate};

use super::StoreState;
use super::artifact::{ArtifactFormat, ArtifactKind, ComputedArtifact};
use super::cache::CacheHit;
use super::checkpoint::{BatchSnapshot, ConsumerOffset};
use super::chunk::{ChunkMeta, Manifest};
use super::config::{ConfigLayer, ConfigVersion};
use super::error::PersistenceError;
use super::event_log::Offset;
use super::experiment::{
    ExperimentInputs, ExperimentOutputs, ExperimentRecord, FactorInput, GitInfo, OutputMetrics,
    SamplingDecl, SamplingMethod,
};
use super::keys::ContentKey;

const FORMAT_BYTES: &[u8] = b"alfars-generic-research-local-v1";
const STATE_MAGIC: &[u8; 16] = b"ALFARS-RLOCAL1\0\0";
const STATE_HEADER_BYTES: usize = 60;
const STATE_WIRE_VERSION: u16 = 1;
const HEALTHY: u8 = 0;
const RECOVERY_REQUIRED: u8 = 1;

#[cfg(test)]
thread_local! {
    static FIXED_NODE_FAILPOINT: Cell<bool> = const { Cell::new(false) };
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
        let state_exists = entry_exists(&state_fd, "state-v1.bin")?;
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
            ".state-v1",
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
            "state-v1.bin",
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

    fn content_key(&mut self, value: &ContentKey) -> Result<(), PersistenceError> {
        self.string(&value.0)
    }

    fn data_version(&mut self, value: &DataVersion) -> Result<(), PersistenceError> {
        self.string(&value.fingerprint)?;
        let mut current = value.supersedes.as_deref();
        while let Some(version) = current {
            self.add(
                std::mem::size_of::<DataVersion>(),
                "state_retained_fixed_node_bytes",
            )?;
            self.string(&version.fingerprint)?;
            current = version.supersedes.as_deref();
        }
        Ok(())
    }

    fn chunk_meta(&mut self, value: &ChunkMeta) -> Result<(), PersistenceError> {
        self.string(&value.file)
    }

    fn manifest(&mut self, value: &Manifest) -> Result<(), PersistenceError> {
        self.string(&value.schema)?;
        self.string(&value.layer)?;
        self.content_key(&value.key)?;
        self.string(&value.ts_encoding)?;
        self.capacity::<ChunkMeta>(value.chunks.capacity(), "state_retained_vec_bytes")?;
        for chunk in &value.chunks {
            self.chunk_meta(chunk)?;
        }
        Ok(())
    }

    fn batch_snapshot(&mut self, value: &BatchSnapshot) -> Result<(), PersistenceError> {
        self.string(&value.batch_id)?;
        self.data_version(&value.data_version)
    }

    fn experiment(&mut self, value: &ExperimentRecord) -> Result<(), PersistenceError> {
        self.string(&value.run_id)?;
        self.capacity::<FactorInput>(value.inputs.factors.capacity(), "state_retained_vec_bytes")?;
        for factor in &value.inputs.factors {
            self.string(&factor.key)?;
            self.string(&factor.version)?;
        }
        self.data_version(&value.inputs.data_version)?;
        self.string(&value.inputs.universe)?;
        if let Some(sampling) = &value.inputs.sampling {
            self.string(&sampling.purpose)?;
        }
        self.string(&value.inputs.config_hash)?;
        self.capacity::<OutputMetrics>(
            value.outputs.metrics.capacity(),
            "state_retained_vec_bytes",
        )?;
        for metric in &value.outputs.metrics {
            self.string(&metric.name)?;
            self.capacity::<(String, f64)>(metric.raw.capacity(), "state_retained_vec_bytes")?;
            for (name, _) in &metric.raw {
                self.string(name)?;
            }
            self.capacity::<(String, f64)>(metric.real.capacity(), "state_retained_vec_bytes")?;
            for (name, _) in &metric.real {
                self.string(name)?;
            }
        }
        self.string(&value.git.commit)?;
        self.string(&value.git.branch)
    }

    fn config(&mut self, value: &ConfigVersion) -> Result<(), PersistenceError> {
        self.string(&value.id)?;
        self.capacity::<ConfigLayer>(value.layers.capacity(), "state_retained_vec_bytes")?;
        for layer in &value.layers {
            self.string(&layer.name)?;
            self.string(&layer.content)?;
            self.string(&layer.source)?;
            self.string(&layer.version)?;
        }
        self.string(&value.merged)
    }

    fn artifact(&mut self, value: &ComputedArtifact) -> Result<(), PersistenceError> {
        self.string(&value.artifact_id)?;
        self.content_key(&value.key)?;
        self.string(&value.format.name)?;
        self.string(&value.format.version)?;
        if let Some(schema) = &value.format.schema {
            self.string(schema)?;
        }
        self.string(&value.fingerprint)?;
        self.string(&value.source_id)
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

    retained.map(&state.cache, "state_retained_map_bytes")?;
    for (key, (hit, payload)) in &state.cache {
        retained.string(key)?;
        retained.content_key(&hit.key)?;
        retained.string(&hit.version)?;
        retained.capacity::<u8>(payload.capacity(), "state_retained_vec_bytes")?;
    }

    retained.map(&state.chunks, "state_retained_map_bytes")?;
    for (key, chunks) in &state.chunks {
        retained.string(key)?;
        retained.capacity::<(ChunkMeta, Vec<u8>)>(chunks.capacity(), "state_retained_vec_bytes")?;
        for (meta, payload) in chunks {
            retained.chunk_meta(meta)?;
            retained.capacity::<u8>(payload.capacity(), "state_retained_vec_bytes")?;
        }
    }

    retained.map(&state.chunk_axis, "state_retained_map_bytes")?;
    for key in state.chunk_axis.keys() {
        retained.string(key)?;
    }

    retained.map(&state.manifests, "state_retained_map_bytes")?;
    for (key, manifest) in &state.manifests {
        retained.string(key)?;
        retained.manifest(manifest)?;
    }

    retained.map(&state.drafts, "state_retained_map_bytes")?;
    for (key, snapshot) in &state.drafts {
        retained.string(key)?;
        retained.batch_snapshot(snapshot)?;
    }
    retained.map(&state.published, "state_retained_map_bytes")?;
    for (key, snapshot) in &state.published {
        retained.string(key)?;
        retained.batch_snapshot(snapshot)?;
    }

    retained.map(&state.pending_invalidations, "state_retained_map_bytes")?;
    for (key, keys) in &state.pending_invalidations {
        retained.string(key)?;
        retained.capacity::<ContentKey>(keys.capacity(), "state_retained_vec_bytes")?;
        for content_key in keys {
            retained.content_key(content_key)?;
        }
    }

    retained.map(&state.experiments, "state_retained_map_bytes")?;
    for (key, experiment) in &state.experiments {
        retained.string(key)?;
        retained.experiment(experiment)?;
    }

    retained.map(&state.checkpoints, "state_retained_map_bytes")?;
    for (key, payload) in &state.checkpoints {
        retained.string(key)?;
        retained.capacity::<u8>(payload.capacity(), "state_retained_vec_bytes")?;
    }

    retained.map(&state.offsets, "state_retained_map_bytes")?;
    for (key, offset) in &state.offsets {
        retained.string(key)?;
        retained.string(&offset.consumer)?;
        retained.string(&offset.position)?;
    }

    retained.map(&state.configs, "state_retained_map_bytes")?;
    for (key, config) in &state.configs {
        retained.string(key)?;
        retained.config(config)?;
    }

    retained.capacity::<(Offset, Vec<u8>)>(state.events.capacity(), "state_retained_vec_bytes")?;
    for (_, payload) in &state.events {
        retained.capacity::<u8>(payload.capacity(), "state_retained_vec_bytes")?;
    }

    retained.map(&state.artifacts, "state_retained_map_bytes")?;
    for (key, (artifact, payload)) in &state.artifacts {
        retained.string(key)?;
        retained.artifact(artifact)?;
        retained.capacity::<u8>(payload.capacity(), "state_retained_vec_bytes")?;
    }
    Ok(retained.total)
}

#[cfg(test)]
pub fn set_research_local_fixed_node_failpoint(enabled: bool) {
    FIXED_NODE_FAILPOINT.with(|failpoint| failpoint.set(enabled));
}

#[cfg(test)]
fn set_research_local_durability_failpoint(failpoint: ResearchLocalDurabilityFailpoint) {
    DURABILITY_FAILPOINT.with(|current| current.set(failpoint));
}

#[cfg(test)]
fn research_local_durability_failpoint() -> ResearchLocalDurabilityFailpoint {
    DURABILITY_FAILPOINT.with(Cell::get)
}

fn research_local_fixed_node_failpoint() -> bool {
    #[cfg(test)]
    {
        return FIXED_NODE_FAILPOINT.with(Cell::get);
    }
    #[cfg(not(test))]
    {
        false
    }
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
        0x6367_7270, // cgroup
        0x6367_7270, // cgroup2 shares the family prefix on older headers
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
        if name == "state-v1.bin" {
            continue;
        }
        if !valid_temp_name(&name, ".state-v1") {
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
    if state.iter().any(|name| name != "state-v1.bin") {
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
    if entry_exists(state_fd, "state-v1.bin")? {
        validate_entry_shape(
            state_fd,
            "state-v1.bin",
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
        ".state-v1",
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
    rustix::fs::renameat(state_fd, name.as_str(), state_fd, "state-v1.bin")
        .map_err(|error| research_io(format!("bootstrap state rename failed: {error}")))?;
    rustix::fs::fsync(state_fd)
        .map_err(|error| recovery(format!("bootstrap state fsync failed: {error}")))?;
    validate_entry_shape(
        state_fd,
        "state-v1.bin",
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
            "FORMAT bytes are not alfars-generic-research-local-v1".into(),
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
// Canonical fixed-int, big-endian bincode-v2 body encoder.
// ---------------------------------------------------------------------------

struct StateEncoder<'a> {
    out: Vec<u8>,
    limits: &'a PersistenceLimits,
    task_bytes: usize,
    records: usize,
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
            records: 0,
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

    fn u8(&mut self, value: u8) -> Result<(), PersistenceError> {
        self.raw(&[value])
    }

    fn bool(&mut self, value: bool) -> Result<(), PersistenceError> {
        self.u8(u8::from(value))
    }

    fn u32(&mut self, value: u32) -> Result<(), PersistenceError> {
        self.raw(&value.to_be_bytes())
    }

    fn u64(&mut self, value: u64) -> Result<(), PersistenceError> {
        self.raw(&value.to_be_bytes())
    }

    fn i64(&mut self, value: i64) -> Result<(), PersistenceError> {
        self.raw(&value.to_be_bytes())
    }

    fn usize(&mut self, value: usize, stage: &str) -> Result<(), PersistenceError> {
        let value = u64::try_from(value)
            .map_err(|_| limit(stage, u64::MAX, self.limits.max_state_bytes))?;
        self.u64(value)
    }

    fn f64(&mut self, value: f64) -> Result<(), PersistenceError> {
        self.u64(value.to_bits())
    }

    fn string(&mut self, value: &str, stage: &str) -> Result<(), PersistenceError> {
        if value.len() > self.limits.max_key_bytes {
            return Err(limit(
                stage,
                usize_u64(value.len()),
                usize_u64(self.limits.max_key_bytes),
            ));
        }
        self.usize(value.len(), stage)?;
        self.raw(value.as_bytes())
    }

    fn bytes(&mut self, value: &[u8], stage: &str) -> Result<(), PersistenceError> {
        if usize_u64(value.len()) > self.limits.max_record_bytes {
            return Err(limit(
                stage,
                usize_u64(value.len()),
                self.limits.max_record_bytes,
            ));
        }
        self.usize(value.len(), stage)?;
        self.raw(value)
    }

    fn add_records(&mut self, count: usize) -> Result<(), PersistenceError> {
        self.records = self.records.checked_add(count).ok_or_else(|| {
            limit(
                "state_records",
                u64::MAX,
                usize_u64(self.limits.max_records),
            )
        })?;
        if self.records > self.limits.max_records {
            return Err(limit(
                "state_records",
                usize_u64(self.records),
                usize_u64(self.limits.max_records),
            ));
        }
        Ok(())
    }

    fn record(
        &mut self,
        stage: &str,
        encode: impl FnOnce(&mut Self) -> Result<(), PersistenceError>,
    ) -> Result<(), PersistenceError> {
        let start = self.out.len();
        encode(self)?;
        let bytes = self.out.len().saturating_sub(start);
        if usize_u64(bytes) > self.limits.max_record_bytes {
            return Err(limit(stage, usize_u64(bytes), self.limits.max_record_bytes));
        }
        Ok(())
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

    fn map<V>(
        &mut self,
        map: &HashMap<String, V>,
        stage: &str,
        mut encode_value: impl FnMut(&mut Self, &V) -> Result<(), PersistenceError>,
    ) -> Result<(), PersistenceError> {
        self.add_records(map.len())?;
        self.usize(map.len(), stage)?;
        let mut entries: Vec<(&String, &V)> = Vec::new();
        entries.try_reserve_exact(map.len()).map_err(|_| {
            limit(
                format!("{stage}_sort_proxy"),
                usize_u64(map.len()),
                task_limit(self.limits),
            )
        })?;
        let proxy_bytes =
            self.charge_proxy::<(&String, &V)>(entries.capacity(), &format!("{stage}_sort_proxy"))?;
        entries.extend(map.iter());
        entries.sort_unstable_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
        for (key, value) in entries {
            self.record(stage, |encoder| {
                encoder.string(key, "state_key_bytes")?;
                encode_value(encoder, value)
            })?;
        }
        self.task_bytes = self.task_bytes.saturating_sub(proxy_bytes);
        Ok(())
    }
}

fn encode_state(
    state: &StoreState,
    limits: &PersistenceLimits,
    initial_task_bytes: usize,
) -> Result<Vec<u8>, PersistenceError> {
    let mut encoder = StateEncoder::new(limits, initial_task_bytes)?;
    encoder.string(&state.schema, "schema_bytes")?;
    encoder.map(&state.cache, "cache_record", |encoder, (hit, payload)| {
        encode_cache_hit(encoder, hit)?;
        encoder.bytes(payload, "cache_payload")
    })?;
    encoder.map(&state.chunks, "chunks_record", |encoder, chunks| {
        encoder.add_records(chunks.len())?;
        encoder.usize(chunks.len(), "chunk_count")?;
        for (meta, payload) in chunks {
            encoder.record("chunk_record", |encoder| {
                encode_chunk_meta(encoder, meta)?;
                encoder.bytes(payload, "chunk_payload")
            })?;
        }
        Ok(())
    })?;
    encoder.map(&state.chunk_axis, "chunk_axis_record", |encoder, axis| {
        encoder.i64(*axis)
    })?;
    encoder.map(&state.manifests, "manifest_record", encode_manifest)?;
    encoder.map(&state.drafts, "draft_record", encode_batch_snapshot)?;
    encoder.map(&state.published, "published_record", encode_batch_snapshot)?;
    encoder.map(
        &state.pending_invalidations,
        "pending_invalidation_record",
        |encoder, keys| {
            encoder.usize(keys.len(), "invalidation_key_count")?;
            for key in keys {
                encode_content_key(encoder, key)?;
            }
            Ok(())
        },
    )?;
    encoder.map(&state.experiments, "experiment_record", encode_experiment)?;
    encoder.map(
        &state.checkpoints,
        "checkpoint_record",
        |encoder, payload| encoder.bytes(payload, "checkpoint_payload"),
    )?;
    encoder.map(&state.offsets, "offset_record", encode_consumer_offset)?;
    encoder.map(&state.configs, "config_record", encode_config_version)?;
    encoder.add_records(state.events.len())?;
    encoder.usize(state.events.len(), "event_count")?;
    let mut previous_offset = None;
    for (offset, payload) in &state.events {
        if previous_offset.is_some_and(|previous| offset.as_u64() <= previous) {
            return Err(integrity("event offsets are not strictly ascending"));
        }
        previous_offset = Some(offset.as_u64());
        encoder.record("event_record", |encoder| {
            encoder.u64(offset.as_u64())?;
            encoder.bytes(payload, "event_payload")
        })?;
    }
    encoder.map(
        &state.artifacts,
        "artifact_record",
        |encoder, (artifact, payload)| {
            encode_artifact(encoder, artifact)?;
            encoder.bytes(payload, "artifact_payload")
        },
    )?;
    if state.next_event < state.events.len() as u64 {
        return Err(integrity("next_event precedes the retained event roster"));
    }
    encoder.u64(state.next_chunk_id)?;
    encoder.u64(state.next_run_id)?;
    encoder.u64(state.next_event)?;
    encoder.finish()
}

fn encode_content_key(
    encoder: &mut StateEncoder<'_>,
    key: &ContentKey,
) -> Result<(), PersistenceError> {
    encoder.string(key.as_str(), "content_key_bytes")
}

fn encode_cache_hit(
    encoder: &mut StateEncoder<'_>,
    hit: &CacheHit,
) -> Result<(), PersistenceError> {
    encode_content_key(encoder, &hit.key)?;
    encoder.string(&hit.version, "cache_version_bytes")?;
    encoder.u64(hit.at.micros())
}

fn encode_chunk_meta(
    encoder: &mut StateEncoder<'_>,
    meta: &ChunkMeta,
) -> Result<(), PersistenceError> {
    encoder.i64(meta.start)?;
    encoder.i64(meta.end)?;
    encoder.string(&meta.file, "chunk_file_bytes")?;
    encoder.usize(meta.rows, "chunk_rows")?;
    encoder.u64(meta.bytes)?;
    encoder.u64(meta.created_at.micros())
}

fn encode_manifest(
    encoder: &mut StateEncoder<'_>,
    manifest: &Manifest,
) -> Result<(), PersistenceError> {
    encoder.string(&manifest.schema, "manifest_schema_bytes")?;
    encoder.string(&manifest.layer, "manifest_layer_bytes")?;
    encode_content_key(encoder, &manifest.key)?;
    encode_frequency(encoder, manifest.output_freq)?;
    encoder.string(&manifest.ts_encoding, "manifest_ts_encoding_bytes")?;
    encoder.usize(manifest.chunks.len(), "manifest_chunk_count")?;
    for chunk in &manifest.chunks {
        encode_chunk_meta(encoder, chunk)?;
    }
    Ok(())
}

fn encode_frequency(
    encoder: &mut StateEncoder<'_>,
    frequency: Frequency,
) -> Result<(), PersistenceError> {
    encoder.u32(match frequency {
        Frequency::M1 => 0,
        Frequency::M5 => 1,
        Frequency::M15 => 2,
        Frequency::M30 => 3,
        Frequency::H1 => 4,
        Frequency::D1 => 5,
        Frequency::W1 => 6,
        Frequency::MN1 => 7,
        Frequency::Q1 => 8,
        Frequency::H8 => 9,
    })
}

fn encode_batch_snapshot(
    encoder: &mut StateEncoder<'_>,
    snapshot: &BatchSnapshot,
) -> Result<(), PersistenceError> {
    encoder.string(&snapshot.batch_id, "batch_id_bytes")?;
    encode_data_version(encoder, &snapshot.data_version)?;
    encoder.bool(snapshot.published)?;
    encoder.u64(snapshot.at.micros())
}

fn encode_data_version(
    encoder: &mut StateEncoder<'_>,
    version: &DataVersion,
) -> Result<(), PersistenceError> {
    let mut current = version;
    loop {
        encoder.u64(current.dataset.0)?;
        encoder.u32(current.schema.major)?;
        encoder.u32(current.schema.minor)?;
        encoder.string(&current.fingerprint, "data_fingerprint_bytes")?;
        encoder.u64(current.created_at.micros())?;
        match current.supersedes.as_deref() {
            Some(next) => {
                encoder.u8(1)?;
                current = next;
            }
            None => {
                encoder.u8(0)?;
                return Ok(());
            }
        }
    }
}

fn encode_experiment(
    encoder: &mut StateEncoder<'_>,
    experiment: &ExperimentRecord,
) -> Result<(), PersistenceError> {
    encoder.string(&experiment.run_id, "run_id_bytes")?;
    encode_experiment_inputs(encoder, &experiment.inputs)?;
    encode_experiment_outputs(encoder, &experiment.outputs)?;
    encoder.string(&experiment.git.commit, "git_commit_bytes")?;
    encoder.string(&experiment.git.branch, "git_branch_bytes")?;
    encoder.bool(experiment.git.dirty)?;
    encoder.u64(experiment.at.micros())
}

fn encode_experiment_inputs(
    encoder: &mut StateEncoder<'_>,
    inputs: &ExperimentInputs,
) -> Result<(), PersistenceError> {
    encoder.usize(inputs.factors.len(), "factor_input_count")?;
    for factor in &inputs.factors {
        encoder.string(&factor.key, "factor_key_bytes")?;
        encoder.string(&factor.version, "factor_version_bytes")?;
    }
    encode_research_cutoff(encoder, inputs.cutoff)?;
    encoder.u32(inputs.generation)?;
    encode_data_version(encoder, &inputs.data_version)?;
    encoder.u32(inputs.range.start().days())?;
    encoder.u32(inputs.range.end().days())?;
    encoder.string(&inputs.universe, "universe_bytes")?;
    match &inputs.sampling {
        None => encoder.u8(0)?,
        Some(sampling) => {
            encoder.u8(1)?;
            encoder.u32(match sampling.method {
                SamplingMethod::TimeWindow => 0,
                SamplingMethod::UniverseSubset => 1,
                SamplingMethod::Stratified => 2,
            })?;
            encoder.string(&sampling.purpose, "sampling_purpose_bytes")?;
            encoder.bool(sampling.prefilter_only)?;
        }
    }
    encoder.string(&inputs.config_hash, "config_hash_bytes")
}

fn encode_research_cutoff(
    encoder: &mut StateEncoder<'_>,
    cutoff: ResearchCutoff,
) -> Result<(), PersistenceError> {
    match cutoff {
        ResearchCutoff::Date(date) => {
            encoder.u32(0)?;
            encoder.u64(date.days())
        }
        ResearchCutoff::Instant(timestamp) => {
            encoder.u32(1)?;
            encoder.u64(timestamp.micros())
        }
    }
}

fn encode_experiment_outputs(
    encoder: &mut StateEncoder<'_>,
    outputs: &ExperimentOutputs,
) -> Result<(), PersistenceError> {
    encoder.usize(outputs.metrics.len(), "output_metric_count")?;
    for metric in &outputs.metrics {
        encoder.string(&metric.name, "metric_name_bytes")?;
        encode_metric_pairs(encoder, &metric.raw, "raw_metric_count")?;
        encode_metric_pairs(encoder, &metric.real, "real_metric_count")?;
    }
    Ok(())
}

fn encode_metric_pairs(
    encoder: &mut StateEncoder<'_>,
    values: &[(String, f64)],
    stage: &str,
) -> Result<(), PersistenceError> {
    encoder.usize(values.len(), stage)?;
    for (name, value) in values {
        encoder.string(name, "metric_field_bytes")?;
        encoder.f64(*value)?;
    }
    Ok(())
}

fn encode_consumer_offset(
    encoder: &mut StateEncoder<'_>,
    offset: &ConsumerOffset,
) -> Result<(), PersistenceError> {
    encoder.string(&offset.consumer, "consumer_bytes")?;
    encoder.string(&offset.position, "position_bytes")?;
    encoder.u64(offset.updated_at.micros())
}

fn encode_config_version(
    encoder: &mut StateEncoder<'_>,
    config: &ConfigVersion,
) -> Result<(), PersistenceError> {
    encoder.string(&config.id, "config_id_bytes")?;
    encoder.usize(config.layers.len(), "config_layer_count")?;
    for layer in &config.layers {
        encoder.string(&layer.name, "config_layer_name_bytes")?;
        encoder.string(&layer.content, "config_content_bytes")?;
        encoder.string(&layer.source, "config_source_bytes")?;
        encoder.string(&layer.version, "config_version_bytes")?;
    }
    encoder.string(&config.merged, "config_merged_bytes")?;
    encoder.u64(config.at.micros())
}

fn encode_artifact(
    encoder: &mut StateEncoder<'_>,
    artifact: &ComputedArtifact,
) -> Result<(), PersistenceError> {
    encoder.string(&artifact.artifact_id, "artifact_id_bytes")?;
    encoder.u32(match artifact.kind {
        ArtifactKind::FactorValues => 0,
        ArtifactKind::ReturnSeries => 1,
        ArtifactKind::ModelArtifact => 2,
        ArtifactKind::PortfolioSnapshot => 3,
        ArtifactKind::Other => 4,
    })?;
    encode_content_key(encoder, &artifact.key)?;
    encode_artifact_format(encoder, &artifact.format)?;
    encoder.string(&artifact.fingerprint, "artifact_fingerprint_bytes")?;
    encoder.string(&artifact.source_id, "artifact_source_bytes")?;
    encoder.u64(artifact.size)?;
    encoder.u64(artifact.at.micros())
}

fn encode_artifact_format(
    encoder: &mut StateEncoder<'_>,
    format: &ArtifactFormat,
) -> Result<(), PersistenceError> {
    encoder.string(&format.name, "artifact_format_name_bytes")?;
    encoder.string(&format.version, "artifact_format_version_bytes")?;
    match &format.schema {
        None => encoder.u8(0),
        Some(schema) => {
            encoder.u8(1)?;
            encoder.string(schema, "artifact_format_schema_bytes")
        }
    }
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
// Context-carrying bounded decoder. Variable-length carriers are decoded
// manually; blanket bincode/Serde collection decoding is intentionally absent.
// ---------------------------------------------------------------------------

struct StateDecoder<'a> {
    input: &'a [u8],
    position: usize,
    limits: &'a PersistenceLimits,
    task_bytes: usize,
    records: usize,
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
            records: 0,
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

    fn u8(&mut self, stage: &str) -> Result<u8, PersistenceError> {
        Ok(self.take(1, stage)?[0])
    }

    fn bool(&mut self, stage: &str) -> Result<bool, PersistenceError> {
        match self.u8(stage)? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(integrity(format!("{stage} has an invalid boolean tag"))),
        }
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

    fn i64(&mut self, stage: &str) -> Result<i64, PersistenceError> {
        let bytes: [u8; 8] = self
            .take(8, stage)?
            .try_into()
            .map_err(|_| integrity(format!("{stage} width is invalid")))?;
        Ok(i64::from_be_bytes(bytes))
    }

    fn f64(&mut self, stage: &str) -> Result<f64, PersistenceError> {
        Ok(f64::from_bits(self.u64(stage)?))
    }

    fn len(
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

    fn string(&mut self, stage: &str) -> Result<String, PersistenceError> {
        let length = self.len(stage, 1)?;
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

    fn bytes(&mut self, stage: &str) -> Result<Vec<u8>, PersistenceError> {
        let length = self.len(stage, 1)?;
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

    fn add_records(&mut self, count: usize) -> Result<(), PersistenceError> {
        self.records = self.records.checked_add(count).ok_or_else(|| {
            limit(
                "state_records",
                u64::MAX,
                usize_u64(self.limits.max_records),
            )
        })?;
        if self.records > self.limits.max_records {
            return Err(limit(
                "state_records",
                usize_u64(self.records),
                usize_u64(self.limits.max_records),
            ));
        }
        Ok(())
    }

    fn record<V>(
        &mut self,
        stage: &str,
        decode: impl FnOnce(&mut Self) -> Result<V, PersistenceError>,
    ) -> Result<V, PersistenceError> {
        let start = self.position;
        let value = decode(self)?;
        let bytes = self.position.saturating_sub(start);
        if usize_u64(bytes) > self.limits.max_record_bytes {
            return Err(limit(stage, usize_u64(bytes), self.limits.max_record_bytes));
        }
        Ok(value)
    }

    fn map<V>(
        &mut self,
        stage: &str,
        mut decode_value: impl FnMut(&mut Self) -> Result<V, PersistenceError>,
    ) -> Result<HashMap<String, V>, PersistenceError> {
        let count = self.len(&format!("{stage}_count"), 8)?;
        self.add_records(count)?;
        let mut proxy = Vec::new();
        self.reserve_vec(&mut proxy, count, &format!("{stage}_proxy"))?;
        let proxy_bytes = proxy
            .capacity()
            .saturating_mul(std::mem::size_of::<(String, V)>());
        for _ in 0..count {
            let entry = self.record(stage, |decoder| {
                let key = decoder.string("state_key_bytes")?;
                let value = decode_value(decoder)?;
                Ok((key, value))
            })?;
            if proxy.last().is_some_and(|(previous, _): &(String, V)| {
                previous.as_bytes() >= entry.0.as_bytes()
            }) {
                return Err(integrity(format!(
                    "{stage} keys are duplicate or nonascending"
                )));
            }
            proxy.push(entry);
        }
        let mut map = HashMap::new();
        self.reserve_map(&mut map, count, &format!("{stage}_map"))?;
        for (key, value) in proxy {
            if map.insert(key, value).is_some() {
                return Err(integrity(format!("{stage} contains a duplicate key")));
            }
        }
        self.task_bytes = self.task_bytes.saturating_sub(proxy_bytes);
        Ok(map)
    }
}

fn decode_state(
    body: &[u8],
    limits: &PersistenceLimits,
    initial_task_bytes: usize,
) -> Result<(StoreState, usize), PersistenceError> {
    let mut decoder = StateDecoder::new(body, limits, initial_task_bytes)?;
    let schema = decoder.string("schema_bytes")?;
    if schema.is_empty() {
        return Err(integrity("persisted schema is empty"));
    }
    let cache = decoder.map("cache_record", |decoder| {
        Ok((decode_cache_hit(decoder)?, decoder.bytes("cache_payload")?))
    })?;
    let chunks = decoder.map("chunks_record", |decoder| {
        let count = decoder.len("chunk_count", 1)?;
        decoder.add_records(count)?;
        let mut chunks = Vec::new();
        decoder.reserve_vec(&mut chunks, count, "chunk_roster")?;
        for _ in 0..count {
            chunks.push(decoder.record("chunk_record", |decoder| {
                Ok((decode_chunk_meta(decoder)?, decoder.bytes("chunk_payload")?))
            })?);
        }
        Ok(chunks)
    })?;
    let chunk_axis = decoder.map("chunk_axis_record", |decoder| decoder.i64("chunk_axis"))?;
    let manifests = decoder.map("manifest_record", decode_manifest)?;
    let drafts = decoder.map("draft_record", decode_batch_snapshot)?;
    let published = decoder.map("published_record", decode_batch_snapshot)?;
    let pending_invalidations = decoder.map("pending_invalidation_record", |decoder| {
        let count = decoder.len("invalidation_key_count", 8)?;
        let mut keys = Vec::new();
        decoder.reserve_vec(&mut keys, count, "invalidation_key_roster")?;
        for _ in 0..count {
            keys.push(decode_content_key(decoder)?);
        }
        Ok(keys)
    })?;
    let experiments = decoder.map("experiment_record", decode_experiment)?;
    let checkpoints = decoder.map("checkpoint_record", |decoder| {
        decoder.bytes("checkpoint_payload")
    })?;
    let offsets = decoder.map("offset_record", decode_consumer_offset)?;
    let configs = decoder.map("config_record", decode_config_version)?;
    let event_count = decoder.len("event_count", 9)?;
    decoder.add_records(event_count)?;
    let mut events = Vec::new();
    decoder.reserve_vec(&mut events, event_count, "event_roster")?;
    let mut previous_offset = None;
    for _ in 0..event_count {
        let event = decoder.record("event_record", |decoder| {
            let offset = decoder.u64("event_offset")?;
            let payload = decoder.bytes("event_payload")?;
            Ok((Offset::new(offset), payload))
        })?;
        if previous_offset.is_some_and(|previous| event.0.as_u64() <= previous) {
            return Err(integrity("event offsets are not strictly ascending"));
        }
        previous_offset = Some(event.0.as_u64());
        events.push(event);
    }
    let artifacts = decoder.map("artifact_record", |decoder| {
        Ok((
            decode_artifact(decoder)?,
            decoder.bytes("artifact_payload")?,
        ))
    })?;
    let next_chunk_id = decoder.u64("next_chunk_id")?;
    let next_run_id = decoder.u64("next_run_id")?;
    let next_event = decoder.u64("next_event")?;
    if decoder.position != body.len() {
        return Err(integrity("state body contains trailing bytes"));
    }
    if next_event < usize_u64(events.len()) {
        return Err(integrity("next_event precedes the retained event roster"));
    }
    let task_bytes = decoder.task_bytes;
    Ok((
        StoreState {
            schema,
            cache,
            chunks,
            chunk_axis,
            manifests,
            drafts,
            published,
            pending_invalidations,
            experiments,
            checkpoints,
            offsets,
            configs,
            events,
            artifacts,
            next_chunk_id,
            next_run_id,
            next_event,
        },
        task_bytes,
    ))
}

fn decode_content_key(decoder: &mut StateDecoder<'_>) -> Result<ContentKey, PersistenceError> {
    let key = decoder.string("content_key_bytes")?;
    if key.is_empty() {
        return Err(integrity("content key is empty"));
    }
    Ok(ContentKey(key))
}

fn decode_cache_hit(decoder: &mut StateDecoder<'_>) -> Result<CacheHit, PersistenceError> {
    Ok(CacheHit {
        key: decode_content_key(decoder)?,
        version: decoder.string("cache_version_bytes")?,
        at: Timestamp::from_micros(decoder.u64("cache_at")?),
    })
}

fn decode_chunk_meta(decoder: &mut StateDecoder<'_>) -> Result<ChunkMeta, PersistenceError> {
    let start = decoder.i64("chunk_start")?;
    let end = decoder.i64("chunk_end")?;
    if end < start {
        return Err(integrity("chunk end precedes start"));
    }
    Ok(ChunkMeta {
        start,
        end,
        file: decoder.string("chunk_file_bytes")?,
        rows: usize::try_from(decoder.u64("chunk_rows")?).map_err(|_| {
            limit(
                "chunk_rows",
                u64::MAX,
                usize_u64(decoder.limits.max_task_allocation_bytes),
            )
        })?,
        bytes: decoder.u64("chunk_bytes")?,
        created_at: Timestamp::from_micros(decoder.u64("chunk_created_at")?),
    })
}

fn decode_manifest(decoder: &mut StateDecoder<'_>) -> Result<Manifest, PersistenceError> {
    let schema = decoder.string("manifest_schema_bytes")?;
    let layer = decoder.string("manifest_layer_bytes")?;
    let key = decode_content_key(decoder)?;
    let output_freq = decode_frequency(decoder)?;
    let ts_encoding = decoder.string("manifest_ts_encoding_bytes")?;
    let count = decoder.len("manifest_chunk_count", 1)?;
    let mut chunks = Vec::new();
    decoder.reserve_vec(&mut chunks, count, "manifest_chunk_roster")?;
    for _ in 0..count {
        chunks.push(decode_chunk_meta(decoder)?);
    }
    Ok(Manifest {
        schema,
        layer,
        key,
        output_freq,
        ts_encoding,
        chunks,
    })
}

fn decode_frequency(decoder: &mut StateDecoder<'_>) -> Result<Frequency, PersistenceError> {
    match decoder.u32("frequency_tag")? {
        0 => Ok(Frequency::M1),
        1 => Ok(Frequency::M5),
        2 => Ok(Frequency::M15),
        3 => Ok(Frequency::M30),
        4 => Ok(Frequency::H1),
        5 => Ok(Frequency::D1),
        6 => Ok(Frequency::W1),
        7 => Ok(Frequency::MN1),
        8 => Ok(Frequency::Q1),
        9 => Ok(Frequency::H8),
        tag => Err(integrity(format!("unknown Frequency variant {tag}"))),
    }
}

fn decode_batch_snapshot(
    decoder: &mut StateDecoder<'_>,
) -> Result<BatchSnapshot, PersistenceError> {
    Ok(BatchSnapshot {
        batch_id: decoder.string("batch_id_bytes")?,
        data_version: decode_data_version(decoder)?,
        published: decoder.bool("batch_published")?,
        at: Timestamp::from_micros(decoder.u64("batch_at")?),
    })
}

struct FlatDataVersion {
    dataset: DatasetHandle,
    schema: SchemaVersion,
    fingerprint: String,
    created_at: Timestamp,
}

fn decode_data_version(decoder: &mut StateDecoder<'_>) -> Result<DataVersion, PersistenceError> {
    let mut nodes = Vec::new();
    loop {
        decoder.reserve_vec(&mut nodes, 1, "data_version_proxy")?;
        let node = FlatDataVersion {
            dataset: DatasetHandle(decoder.u64("data_version_dataset")?),
            schema: SchemaVersion {
                major: decoder.u32("data_version_schema_major")?,
                minor: decoder.u32("data_version_schema_minor")?,
            },
            fingerprint: decoder.string("data_fingerprint_bytes")?,
            created_at: Timestamp::from_micros(decoder.u64("data_version_created_at")?),
        };
        nodes.push(node);
        match decoder.u8("data_version_supersedes_tag")? {
            0 => break,
            1 => {}
            tag => {
                return Err(integrity(format!(
                    "invalid DataVersion supersedes tag {tag}"
                )));
            }
        }
    }

    let proxy_bytes = nodes
        .capacity()
        .checked_mul(std::mem::size_of::<FlatDataVersion>())
        .ok_or_else(|| limit("data_version_proxy", u64::MAX, task_limit(decoder.limits)))?;

    let mut successor: Option<DataVersion> = None;
    while let Some(node) = nodes.pop() {
        let supersedes = match successor.take() {
            None => None,
            Some(next) => {
                decoder.charge(
                    std::mem::size_of::<DataVersion>(),
                    "data_version_fixed_node_preallocation",
                )?;
                if research_local_fixed_node_failpoint() {
                    drop_data_version_iterative(next);
                    return Err(limit(
                        "data_version_fixed_node_preallocation",
                        usize_u64(std::mem::size_of::<DataVersion>()),
                        task_limit(decoder.limits),
                    ));
                }
                Some(Box::new(next))
            }
        };
        successor = Some(DataVersion {
            dataset: node.dataset,
            schema: node.schema,
            fingerprint: node.fingerprint,
            created_at: node.created_at,
            supersedes,
        });
    }
    decoder.task_bytes = decoder.task_bytes.saturating_sub(proxy_bytes);
    successor.ok_or_else(|| integrity("DataVersion chain is empty"))
}

fn drop_data_version_iterative(mut version: DataVersion) {
    let mut next = version.supersedes.take();
    while let Some(mut node) = next {
        next = node.supersedes.take();
    }
}

fn decode_experiment(decoder: &mut StateDecoder<'_>) -> Result<ExperimentRecord, PersistenceError> {
    let run_id = decoder.string("run_id_bytes")?;
    let inputs = decode_experiment_inputs(decoder)?;
    let outputs = decode_experiment_outputs(decoder)?;
    let git = GitInfo {
        commit: decoder.string("git_commit_bytes")?,
        branch: decoder.string("git_branch_bytes")?,
        dirty: decoder.bool("git_dirty")?,
    };
    let at = Timestamp::from_micros(decoder.u64("experiment_at")?);
    Ok(ExperimentRecord {
        run_id,
        inputs,
        outputs,
        git,
        at,
    })
}

fn decode_experiment_inputs(
    decoder: &mut StateDecoder<'_>,
) -> Result<ExperimentInputs, PersistenceError> {
    let factor_count = decoder.len("factor_input_count", 16)?;
    let mut factors = Vec::new();
    decoder.reserve_vec(&mut factors, factor_count, "factor_input_roster")?;
    for _ in 0..factor_count {
        factors.push(FactorInput {
            key: decoder.string("factor_key_bytes")?,
            version: decoder.string("factor_version_bytes")?,
        });
    }
    let cutoff = decode_research_cutoff(decoder)?;
    let generation = decoder.u32("experiment_generation")?;
    let data_version = decode_data_version(decoder)?;
    let range = DateRange::new(
        Date::from_days(decoder.u32("range_start")?),
        Date::from_days(decoder.u32("range_end")?),
    )
    .ok_or_else(|| integrity("experiment DateRange is descending"))?;
    let universe = decoder.string("universe_bytes")?;
    let sampling = match decoder.u8("sampling_tag")? {
        0 => None,
        1 => Some(SamplingDecl {
            method: match decoder.u32("sampling_method")? {
                0 => SamplingMethod::TimeWindow,
                1 => SamplingMethod::UniverseSubset,
                2 => SamplingMethod::Stratified,
                tag => return Err(integrity(format!("unknown SamplingMethod variant {tag}"))),
            },
            purpose: decoder.string("sampling_purpose_bytes")?,
            prefilter_only: decoder.bool("sampling_prefilter_only")?,
        }),
        tag => return Err(integrity(format!("invalid sampling Option tag {tag}"))),
    };
    if sampling.as_ref().is_some_and(|decl| !decl.prefilter_only) {
        return Err(integrity(
            "persisted sampling declaration is not prefilter-only",
        ));
    }
    let config_hash = decoder.string("config_hash_bytes")?;
    Ok(ExperimentInputs {
        factors,
        cutoff,
        generation,
        data_version,
        range,
        universe,
        sampling,
        config_hash,
    })
}

fn decode_research_cutoff(
    decoder: &mut StateDecoder<'_>,
) -> Result<ResearchCutoff, PersistenceError> {
    match decoder.u32("research_cutoff_tag")? {
        0 => Ok(ResearchCutoff::on(TradingDate::from_days(
            decoder.u64("research_cutoff_date")?,
        ))),
        1 => Ok(ResearchCutoff::at(Timestamp::from_micros(
            decoder.u64("research_cutoff_instant")?,
        ))),
        tag => Err(integrity(format!("unknown ResearchCutoff variant {tag}"))),
    }
}

fn decode_experiment_outputs(
    decoder: &mut StateDecoder<'_>,
) -> Result<ExperimentOutputs, PersistenceError> {
    let count = decoder.len("output_metric_count", 24)?;
    let mut metrics = Vec::new();
    decoder.reserve_vec(&mut metrics, count, "output_metric_roster")?;
    for _ in 0..count {
        metrics.push(OutputMetrics {
            name: decoder.string("metric_name_bytes")?,
            raw: decode_metric_pairs(decoder, "raw_metric_count")?,
            real: decode_metric_pairs(decoder, "real_metric_count")?,
        });
    }
    Ok(ExperimentOutputs { metrics })
}

fn decode_metric_pairs(
    decoder: &mut StateDecoder<'_>,
    stage: &str,
) -> Result<Vec<(String, f64)>, PersistenceError> {
    let count = decoder.len(stage, 16)?;
    let mut values = Vec::new();
    decoder.reserve_vec(&mut values, count, stage)?;
    for _ in 0..count {
        values.push((
            decoder.string("metric_field_bytes")?,
            decoder.f64("metric_value")?,
        ));
    }
    Ok(values)
}

fn decode_consumer_offset(
    decoder: &mut StateDecoder<'_>,
) -> Result<ConsumerOffset, PersistenceError> {
    Ok(ConsumerOffset {
        consumer: decoder.string("consumer_bytes")?,
        position: decoder.string("position_bytes")?,
        updated_at: Timestamp::from_micros(decoder.u64("offset_updated_at")?),
    })
}

fn decode_config_version(
    decoder: &mut StateDecoder<'_>,
) -> Result<ConfigVersion, PersistenceError> {
    let id = decoder.string("config_id_bytes")?;
    let count = decoder.len("config_layer_count", 32)?;
    let mut layers = Vec::new();
    decoder.reserve_vec(&mut layers, count, "config_layer_roster")?;
    for _ in 0..count {
        layers.push(ConfigLayer {
            name: decoder.string("config_layer_name_bytes")?,
            content: decoder.string("config_content_bytes")?,
            source: decoder.string("config_source_bytes")?,
            version: decoder.string("config_version_bytes")?,
        });
    }
    Ok(ConfigVersion {
        id,
        layers,
        merged: decoder.string("config_merged_bytes")?,
        at: Timestamp::from_micros(decoder.u64("config_at")?),
    })
}

fn decode_artifact(decoder: &mut StateDecoder<'_>) -> Result<ComputedArtifact, PersistenceError> {
    let artifact_id = decoder.string("artifact_id_bytes")?;
    let kind = match decoder.u32("artifact_kind")? {
        0 => ArtifactKind::FactorValues,
        1 => ArtifactKind::ReturnSeries,
        2 => ArtifactKind::ModelArtifact,
        3 => ArtifactKind::PortfolioSnapshot,
        4 => ArtifactKind::Other,
        tag => return Err(integrity(format!("unknown ArtifactKind variant {tag}"))),
    };
    let key = decode_content_key(decoder)?;
    let format = decode_artifact_format(decoder)?;
    let fingerprint = decoder.string("artifact_fingerprint_bytes")?;
    let source_id = decoder.string("artifact_source_bytes")?;
    let size = decoder.u64("artifact_size")?;
    let at = Timestamp::from_micros(decoder.u64("artifact_at")?);
    Ok(ComputedArtifact {
        artifact_id,
        kind,
        key,
        format,
        fingerprint,
        source_id,
        size,
        at,
    })
}

fn decode_artifact_format(
    decoder: &mut StateDecoder<'_>,
) -> Result<ArtifactFormat, PersistenceError> {
    let name = decoder.string("artifact_format_name_bytes")?;
    let version = decoder.string("artifact_format_version_bytes")?;
    let schema = match decoder.u8("artifact_format_schema_tag")? {
        0 => None,
        1 => Some(decoder.string("artifact_format_schema_bytes")?),
        tag => {
            return Err(integrity(format!(
                "invalid ArtifactFormat schema Option tag {tag}"
            )));
        }
    };
    Ok(ArtifactFormat {
        name,
        version,
        schema,
    })
}

fn load_state(
    state_fd: &OwnedFd,
    limits: &PersistenceLimits,
) -> Result<StoreState, PersistenceError> {
    let fd = rustix::fs::openat(
        state_fd,
        "state-v1.bin",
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
        "state-v1.bin",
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
    let reserved = u16::from_be_bytes(
        bytes[18..20]
            .try_into()
            .map_err(|_| integrity("state reserved field is truncated"))?,
    );
    if reserved != 0 {
        return Err(integrity("state reserved field is nonzero"));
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

    use super::*;

    const CHILD_ACTION_ENV: &str = "ALFARS_RLOCAL_TEST_CHILD_ACTION";
    const CHILD_ANCHOR_ENV: &str = "ALFARS_RLOCAL_TEST_CHILD_ANCHOR";
    const CHILD_GENERATION_ENV: &str = "ALFARS_RLOCAL_TEST_GENERATION";
    const CHILD_ROOT_ENV: &str = "ALFARS_RLOCAL_TEST_ROOT";
    const INFRASTRUCTURE_SCHEMA: &str = "alfars-research-local-infrastructure-v1";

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

    fn infrastructure_key(generation: u64) -> ContentKey {
        ContentKey::derive(&super::super::keys::KeySpec::new(
            "persistence-infrastructure",
            vec![format!("generation-{generation}")],
            "v1",
        ))
        .expect("derive infrastructure-only content key")
    }

    fn infrastructure_data_version(generation: u64, role: &str) -> DataVersion {
        DataVersion {
            dataset: DatasetHandle(0),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: format!("persistence-infrastructure-{role}-{generation}"),
            created_at: Timestamp::from_micros(generation),
            supersedes: None,
        }
    }

    /// This state contains control-plane metadata and opaque infrastructure
    /// bytes only. It deliberately contains no market observations, factor
    /// values, portfolio weights, fills, returns, or claimed research result.
    fn infrastructure_state(generation: u64) -> StoreState {
        let key = infrastructure_key(generation);
        let map_key = format!("persistence-infrastructure-{generation}");
        let payload = format!("persistence-infrastructure-payload-{generation}").into_bytes();
        let chunk = ChunkMeta {
            start: 0,
            end: 1,
            file: format!("persistence-infrastructure-{generation}.chunk"),
            rows: 1,
            bytes: usize_u64(payload.len()),
            created_at: Timestamp::from_micros(generation),
        };
        let manifest = Manifest {
            schema: INFRASTRUCTURE_SCHEMA.into(),
            layer: "persistence-infrastructure".into(),
            key: key.clone(),
            output_freq: Frequency::D1,
            ts_encoding: "infrastructure-ordinal".into(),
            chunks: vec![chunk.clone()],
        };
        let draft = BatchSnapshot {
            batch_id: format!("persistence-infrastructure-draft-{generation}"),
            data_version: infrastructure_data_version(generation, "draft"),
            published: false,
            at: Timestamp::from_micros(generation),
        };
        let published = BatchSnapshot {
            batch_id: format!("persistence-infrastructure-published-{generation}"),
            data_version: infrastructure_data_version(generation, "published"),
            published: true,
            at: Timestamp::from_micros(generation),
        };
        let experiment = ExperimentRecord {
            run_id: format!("persistence-infrastructure-run-{generation}"),
            inputs: ExperimentInputs {
                factors: Vec::new(),
                cutoff: ResearchCutoff::at(Timestamp::from_micros(generation)),
                generation: u32::try_from(generation).expect("small infrastructure generation"),
                data_version: infrastructure_data_version(generation, "experiment"),
                range: DateRange::new(Date::from_days(0), Date::from_days(0))
                    .expect("valid test date range"),
                universe: "persistence-infrastructure-only".into(),
                sampling: None,
                config_hash: format!("persistence-infrastructure-config-{generation}"),
            },
            outputs: ExperimentOutputs {
                metrics: Vec::new(),
            },
            git: GitInfo {
                commit: "persistence-infrastructure-only".into(),
                branch: "persistence-infrastructure-only".into(),
                dirty: false,
            },
            at: Timestamp::from_micros(generation),
        };
        let config_version = ConfigVersion {
            id: format!("persistence-infrastructure-config-{generation}"),
            layers: vec![ConfigLayer {
                name: "persistence-infrastructure".into(),
                content: format!("generation={generation}"),
                source: "test-infrastructure".into(),
                version: "1".into(),
            }],
            merged: format!("generation={generation}"),
            at: Timestamp::from_micros(generation),
        };
        let artifact = ComputedArtifact {
            artifact_id: format!("persistence-infrastructure-artifact-{generation}"),
            kind: ArtifactKind::Other,
            key: key.clone(),
            format: ArtifactFormat {
                name: "application/octet-stream".into(),
                version: "1".into(),
                schema: Some(INFRASTRUCTURE_SCHEMA.into()),
            },
            fingerprint: format!("persistence-infrastructure-{generation}"),
            source_id: "persistence-infrastructure-only".into(),
            size: usize_u64(payload.len()),
            at: Timestamp::from_micros(generation),
        };

        StoreState {
            schema: INFRASTRUCTURE_SCHEMA.into(),
            cache: HashMap::from([(
                map_key.clone(),
                (
                    CacheHit {
                        key: key.clone(),
                        version: INFRASTRUCTURE_SCHEMA.into(),
                        at: Timestamp::from_micros(generation),
                    },
                    payload.clone(),
                ),
            )]),
            chunks: HashMap::from([(map_key.clone(), vec![(chunk, payload.clone())])]),
            chunk_axis: HashMap::from([(map_key.clone(), 1)]),
            manifests: HashMap::from([(map_key.clone(), manifest)]),
            drafts: HashMap::from([(map_key.clone(), draft)]),
            published: HashMap::from([(map_key.clone(), published)]),
            pending_invalidations: HashMap::from([(map_key.clone(), vec![key])]),
            experiments: HashMap::from([(map_key.clone(), experiment)]),
            checkpoints: HashMap::from([(
                map_key.clone(),
                format!("persistence-infrastructure-checkpoint-{generation}").into_bytes(),
            )]),
            offsets: HashMap::from([(
                map_key.clone(),
                ConsumerOffset {
                    consumer: format!("persistence-infrastructure-consumer-{generation}"),
                    position: format!("persistence-infrastructure-position-{generation}"),
                    updated_at: Timestamp::from_micros(generation),
                },
            )]),
            configs: HashMap::from([(map_key.clone(), config_version)]),
            events: vec![(Offset::new(0), payload.clone())],
            artifacts: HashMap::from([(map_key, (artifact, payload))]),
            next_chunk_id: 100 + generation,
            next_run_id: 200 + generation,
            next_event: 300 + generation,
        }
    }

    fn assert_infrastructure_state(state: &StoreState, generation: u64) {
        let expected = infrastructure_state(generation);
        assert_eq!(state.schema, expected.schema);
        assert!(!state.cache.is_empty());
        assert!(!state.chunks.is_empty());
        assert!(!state.chunk_axis.is_empty());
        assert!(!state.manifests.is_empty());
        assert!(!state.drafts.is_empty());
        assert!(!state.published.is_empty());
        assert!(!state.pending_invalidations.is_empty());
        assert!(!state.experiments.is_empty());
        assert!(!state.checkpoints.is_empty());
        assert!(!state.offsets.is_empty());
        assert!(!state.configs.is_empty());
        assert!(!state.events.is_empty());
        assert!(!state.artifacts.is_empty());
        assert_eq!(state.cache, expected.cache);
        assert_eq!(state.chunks, expected.chunks);
        assert_eq!(state.chunk_axis, expected.chunk_axis);
        assert_eq!(state.manifests, expected.manifests);
        assert_eq!(state.drafts, expected.drafts);
        assert_eq!(state.published, expected.published);
        assert_eq!(state.pending_invalidations, expected.pending_invalidations);
        assert_eq!(state.experiments, expected.experiments);
        assert_eq!(state.checkpoints, expected.checkpoints);
        assert_eq!(state.offsets, expected.offsets);
        assert_eq!(state.configs, expected.configs);
        assert_eq!(state.events, expected.events);
        assert_eq!(state.artifacts, expected.artifacts);
        assert_eq!(state.next_chunk_id, expected.next_chunk_id);
        assert_eq!(state.next_run_id, expected.next_run_id);
        assert_eq!(state.next_event, expected.next_event);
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
            .expect("fresh child publishes every StoreState family and counter");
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
            .expect("fresh child verifies every StoreState family and counter");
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
                if state.next_run_id == 200 + predecessor_generation {
                    assert_infrastructure_state(state, predecessor_generation);
                } else {
                    assert_eq!(state.next_run_id, 200 + successor_generation);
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
        let exact_name = format!("persistence::research_local::tests::{anchor}");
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
        assert_eq!(state_names, ["state-v1.bin"]);
    }

    #[test]
    fn persistence_disk_backend_atomic_write() {
        if run_child_action("persistence_disk_backend_atomic_write") {
            return;
        }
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
    fn research_local_data_version_fixed_node_failpoint() {
        let root = admitted_root();
        let config = config(root.path().to_path_buf());
        {
            let store =
                ResearchLocalPersistenceStore::open(&config, "fixed-node-infrastructure-v1".into())
                    .expect("bootstrap research-local store");
            // Infrastructure-only lineage: this exercises the persisted
            // fixed-node boundary without inventing financial/business data.
            let predecessor = DataVersion {
                dataset: DatasetHandle(0),
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: "infrastructure-predecessor".into(),
                created_at: Timestamp(1),
                supersedes: None,
            };
            let current = DataVersion {
                dataset: DatasetHandle(0),
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: "infrastructure-current".into(),
                created_at: Timestamp(2),
                supersedes: Some(Box::new(predecessor)),
            };
            store
                .transaction(|state, _| {
                    state.drafts.insert(
                        "fixed-node-infrastructure".into(),
                        BatchSnapshot {
                            batch_id: "fixed-node-infrastructure".into(),
                            data_version: current,
                            published: false,
                            at: Timestamp(2),
                        },
                    );
                    Ok(())
                })
                .expect("publish infrastructure lineage");
        }

        set_research_local_fixed_node_failpoint(true);
        let failed =
            ResearchLocalPersistenceStore::open(&config, "fixed-node-infrastructure-v1".into());
        set_research_local_fixed_node_failpoint(false);
        assert!(matches!(
            failed,
            Err(PersistenceError::ResearchLimitExceeded { ref stage, .. })
                if stage == "data_version_fixed_node_preallocation"
        ));
        drop(
            ResearchLocalPersistenceStore::open(&config, "fixed-node-infrastructure-v1".into())
                .expect("reopen succeeds after the deterministic failpoint is cleared"),
        );
    }

    #[test]
    fn persistence_disk_full_state_roundtrip() {
        if run_child_action("persistence_disk_full_state_roundtrip") {
            return;
        }
        let golden_root = admitted_root();
        let config = config(golden_root.path().to_path_buf());
        {
            let store = ResearchLocalPersistenceStore::open(
                &config,
                "alfars-research-local-golden-v1".into(),
            )
            .expect("bootstrap canonical empty real persistence state");
            store
                .observe(|state, _| {
                    assert_eq!(state.schema, "alfars-research-local-golden-v1");
                    assert!(state.cache.is_empty());
                    assert!(state.chunks.is_empty());
                    assert!(state.chunk_axis.is_empty());
                    assert!(state.manifests.is_empty());
                    assert!(state.drafts.is_empty());
                    assert!(state.published.is_empty());
                    assert!(state.pending_invalidations.is_empty());
                    assert!(state.experiments.is_empty());
                    assert!(state.checkpoints.is_empty());
                    assert!(state.offsets.is_empty());
                    assert!(state.configs.is_empty());
                    assert!(state.events.is_empty());
                    assert!(state.artifacts.is_empty());
                    assert_eq!(state.next_chunk_id, 0);
                    assert_eq!(state.next_run_id, 0);
                    assert_eq!(state.next_event, 0);
                    Ok(())
                })
                .expect("observe all seventeen canonical fields");
        }
        let format_before = std::fs::read(golden_root.path().join("FORMAT")).expect("read FORMAT");
        let state_before = std::fs::read(golden_root.path().join("state/state-v1.bin"))
            .expect("read canonical state");
        let golden_format = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../py-alfars/tests/golden/research_local_v1/FORMAT"
        ));
        let golden_state = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../py-alfars/tests/golden/research_local_v1/state-v1.bin"
        ));
        let reopened =
            ResearchLocalPersistenceStore::open(&config, "alfars-research-local-golden-v1".into())
                .expect("reopen canonical empty state");
        drop(reopened);
        assert_eq!(format_before, FORMAT_BYTES);
        assert_eq!(format_before, golden_format);
        assert_eq!(state_before, golden_state);
        assert_eq!(
            format_before,
            std::fs::read(golden_root.path().join("FORMAT")).expect("reread FORMAT")
        );
        assert_eq!(
            state_before,
            std::fs::read(golden_root.path().join("state/state-v1.bin"))
                .expect("reread canonical state")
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
    fn frequency_wire_tags_preserve_legacy_and_support_h8() -> Result<(), PersistenceError> {
        let limits = config(PathBuf::new()).limits;
        let cases = [
            (Frequency::M1, 0_u32),
            (Frequency::M5, 1_u32),
            (Frequency::M15, 2_u32),
            (Frequency::M30, 3_u32),
            (Frequency::H1, 4_u32),
            (Frequency::D1, 5_u32),
            (Frequency::W1, 6_u32),
            (Frequency::MN1, 7_u32),
            (Frequency::Q1, 8_u32),
            (Frequency::H8, 9_u32),
        ];

        for (freq, expected_tag) in cases {
            let mut encoder = StateEncoder::new(&limits, 0)?;
            encode_frequency(&mut encoder, freq)?;
            assert_eq!(encoder.out, expected_tag.to_be_bytes());

            let mut decoder = StateDecoder::new(&encoder.out, &limits, 0)?;
            assert_eq!(decode_frequency(&mut decoder)?, freq);
        }

        let unknown_bytes = 10_u32.to_be_bytes();
        let mut decoder = StateDecoder::new(&unknown_bytes, &limits, 0)?;
        assert!(decode_frequency(&mut decoder).is_err());
        Ok(())
    }
}
