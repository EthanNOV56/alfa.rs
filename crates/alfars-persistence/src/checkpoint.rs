//! Checkpoints, consumer offsets and atomic batch publication
//! (persistence-surface §1.3/§1.5; algo A-01/A-02).

use alfars_core::ids::DataVersion;
use alfars_core::temporal::Timestamp;
use std::collections::HashMap;
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use super::error::PersistenceError;
use super::keys::ContentKey;
use super::research_local::{PersistenceLimits, ResearchLocalPersistenceStore};
use super::{PersistenceStore, StoreState};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Checkpoint(pub String);

impl Checkpoint {
    #[allow(dead_code)] // DEBT-040: persistence contract surface pending wiring (B5)
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConsumerOffset {
    pub consumer: String,
    pub position: String,
    pub updated_at: Timestamp,
}

enum CheckpointBackend {
    Memory(Arc<Mutex<StoreState>>),
    ResearchLocal(ResearchLocalPersistenceStore),
}

pub struct CheckpointStore {
    backend: CheckpointBackend,
}

/// Result of an atomic insert-if-absent checkpoint operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointInsert {
    Inserted,
    ExistingSame,
}

/// One opaque checkpoint entry in a semantic-blind atomic batch.
#[derive(Debug, PartialEq, Eq)]
pub struct CheckpointBatchEntry {
    pub checkpoint: Checkpoint,
    pub state: Vec<u8>,
}

/// Counts returned after an exact insert-if-absent batch transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointBatchReceipt {
    pub inserted: usize,
    pub existing_same: usize,
}

struct AllocationBudget {
    used: usize,
    limit: usize,
    durable: bool,
}

impl AllocationBudget {
    fn new(limit: usize, durable: bool) -> Self {
        Self {
            used: 0,
            limit,
            durable,
        }
    }

    fn charge(&mut self, bytes: usize, stage: &'static str) -> Result<(), PersistenceError> {
        let requested = self.used.checked_add(bytes).ok_or_else(|| {
            checkpoint_limit_error(self.durable, stage, u64::MAX, as_u64(self.limit))
        })?;
        if requested > self.limit {
            return Err(checkpoint_limit_error(
                self.durable,
                stage,
                as_u64(requested),
                as_u64(self.limit),
            ));
        }
        self.used = requested;
        Ok(())
    }

    fn reserve_error(&self, stage: &'static str, requested: usize) -> PersistenceError {
        checkpoint_limit_error(self.durable, stage, as_u64(requested), as_u64(self.limit))
    }

    fn preflight(&self, bytes: usize, stage: &'static str) -> Result<(), PersistenceError> {
        let requested = self.used.checked_add(bytes).ok_or_else(|| {
            checkpoint_limit_error(self.durable, stage, u64::MAX, as_u64(self.limit))
        })?;
        check_usize_limit(requested, self.limit, self.durable, stage)
    }
}

fn as_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn checkpoint_limit_error(
    durable: bool,
    stage: &'static str,
    requested: u64,
    limit: u64,
) -> PersistenceError {
    if durable {
        PersistenceError::ResearchLimitExceeded {
            stage: stage.into(),
            requested,
            limit,
        }
    } else {
        PersistenceError::LimitExceeded(format!(
            "{stage}: requested {requested} bytes/entries, limit is {limit}"
        ))
    }
}

fn checkpoint_conflict(durable: bool, reason: String) -> PersistenceError {
    if durable {
        PersistenceError::ResearchConflict(reason)
    } else {
        PersistenceError::Conflict(reason)
    }
}

fn check_u64_limit(
    requested: u64,
    limit: u64,
    durable: bool,
    stage: &'static str,
) -> Result<(), PersistenceError> {
    if requested > limit {
        Err(checkpoint_limit_error(durable, stage, requested, limit))
    } else {
        Ok(())
    }
}

fn check_usize_limit(
    requested: usize,
    limit: usize,
    durable: bool,
    stage: &'static str,
) -> Result<(), PersistenceError> {
    if requested > limit {
        Err(checkpoint_limit_error(
            durable,
            stage,
            as_u64(requested),
            as_u64(limit),
        ))
    } else {
        Ok(())
    }
}

fn checked_capacity_bytes<T>(capacity: usize) -> Result<usize, ()> {
    capacity.checked_mul(size_of::<T>()).ok_or(())
}

fn copy_string(
    value: &str,
    budget: &mut AllocationBudget,
    stage: &'static str,
) -> Result<String, PersistenceError> {
    let mut copy = String::new();
    copy.try_reserve_exact(value.len())
        .map_err(|_| budget.reserve_error(stage, value.len()))?;
    budget.charge(copy.capacity(), stage)?;
    copy.push_str(value);
    Ok(copy)
}

fn copy_bytes(
    value: &[u8],
    budget: &mut AllocationBudget,
    stage: &'static str,
) -> Result<Vec<u8>, PersistenceError> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(value.len())
        .map_err(|_| budget.reserve_error(stage, value.len()))?;
    budget.charge(copy.capacity(), stage)?;
    copy.extend_from_slice(value);
    Ok(copy)
}

fn reserve_map_exact<K, V>(
    values: &mut HashMap<K, V>,
    additional: usize,
    budget: &mut AllocationBudget,
    stage: &'static str,
) -> Result<(), PersistenceError>
where
    K: Eq + std::hash::Hash,
{
    let logical = checked_capacity_bytes::<(K, V)>(additional)
        .map_err(|_| budget.reserve_error(stage, usize::MAX))?;
    budget.preflight(logical, stage)?;
    let old_capacity = values.capacity();
    values
        .try_reserve(additional)
        .map_err(|_| budget.reserve_error(stage, logical))?;
    let added_capacity = values.capacity().saturating_sub(old_capacity);
    let actual = checked_capacity_bytes::<(K, V)>(added_capacity)
        .map_err(|_| budget.reserve_error(stage, usize::MAX))?;
    budget.charge(actual, stage)
}

fn check_checkpoint_key(
    checkpoint: &Checkpoint,
    limits: Option<&PersistenceLimits>,
) -> Result<(), PersistenceError> {
    if let Some(limits) = limits {
        check_usize_limit(
            checkpoint.0.len(),
            limits.max_key_bytes,
            true,
            "checkpoint_key_bytes",
        )?;
    }
    Ok(())
}

fn check_checkpoint_record(
    state: &[u8],
    limits: Option<&PersistenceLimits>,
) -> Result<(), PersistenceError> {
    if let Some(limits) = limits {
        check_u64_limit(
            as_u64(state.len()),
            limits.max_record_bytes,
            true,
            "checkpoint_record_bytes",
        )?;
    }
    Ok(())
}

impl CheckpointStore {
    pub fn new(store: &PersistenceStore) -> Self {
        Self {
            backend: CheckpointBackend::Memory(Arc::clone(&store.state)),
        }
    }

    /// The sole checked sub-store bridge from a research-local durable store.
    pub fn from_research_local(store: &ResearchLocalPersistenceStore) -> Self {
        Self {
            backend: CheckpointBackend::ResearchLocal(store.clone()),
        }
    }

    fn observe<R>(
        &self,
        operation: impl FnOnce(&StoreState, Option<&PersistenceLimits>) -> Result<R, PersistenceError>,
    ) -> Result<R, PersistenceError> {
        match &self.backend {
            CheckpointBackend::Memory(state) => {
                let state = super::lock_store_state(state)?;
                operation(&state, None)
            }
            CheckpointBackend::ResearchLocal(store) => {
                store.observe(|state, limits| operation(state, Some(limits)))
            }
        }
    }

    fn observe_with_task_limit<R>(
        &self,
        max_task_allocation_bytes: usize,
        operation: impl FnOnce(&StoreState, Option<&PersistenceLimits>) -> Result<R, PersistenceError>,
    ) -> Result<R, PersistenceError> {
        match &self.backend {
            CheckpointBackend::Memory(state) => {
                let state = super::lock_store_state(state)?;
                operation(&state, None)
            }
            CheckpointBackend::ResearchLocal(store) => store
                .observe_with_task_limit(max_task_allocation_bytes, |state, limits| {
                    operation(state, Some(limits))
                }),
        }
    }

    fn transaction<R>(
        &self,
        operation: impl FnOnce(
            &mut StoreState,
            Option<&PersistenceLimits>,
        ) -> Result<R, PersistenceError>,
    ) -> Result<R, PersistenceError> {
        match &self.backend {
            CheckpointBackend::Memory(state) => {
                let mut state = super::lock_store_state(state)?;
                operation(&mut state, None)
            }
            CheckpointBackend::ResearchLocal(store) => {
                store.transaction(|state, limits| operation(state, Some(limits)))
            }
        }
    }

    fn transaction_with_task_limit<R>(
        &self,
        max_task_allocation_bytes: usize,
        operation: impl FnOnce(
            &mut StoreState,
            Option<&PersistenceLimits>,
        ) -> Result<R, PersistenceError>,
    ) -> Result<R, PersistenceError> {
        match &self.backend {
            CheckpointBackend::Memory(state) => {
                let mut state = super::lock_store_state(state)?;
                operation(&mut state, None)
            }
            CheckpointBackend::ResearchLocal(store) => store
                .transaction_with_task_limit(max_task_allocation_bytes, |state, limits| {
                    operation(state, Some(limits))
                }),
        }
    }

    pub fn save(&self, checkpoint: &Checkpoint, state: &[u8]) -> Result<(), PersistenceError> {
        self.transaction(|st, limits| {
            check_checkpoint_key(checkpoint, limits)?;
            check_checkpoint_record(state, limits)?;
            let durable = limits.is_some();
            let task_limit = limits
                .map(|limits| limits.max_task_allocation_bytes)
                .unwrap_or(usize::MAX);
            let mut budget = AllocationBudget::new(task_limit, durable);
            let owned = copy_bytes(state, &mut budget, "checkpoint_task_allocation_bytes")?;
            let key = copy_string(
                &checkpoint.0,
                &mut budget,
                "checkpoint_task_allocation_bytes",
            )?;
            if !st.checkpoints.contains_key(&checkpoint.0) {
                reserve_map_exact(
                    &mut st.checkpoints,
                    1,
                    &mut budget,
                    "checkpoint_task_allocation_bytes",
                )?;
            }
            st.checkpoints.insert(key, owned);
            Ok(())
        })
    }

    pub fn load(&self, checkpoint: &Checkpoint) -> Result<Vec<u8>, PersistenceError> {
        self.observe(|st, limits| {
            check_checkpoint_key(checkpoint, limits)?;
            let stored = st
                .checkpoints
                .get(&checkpoint.0)
                .ok_or(PersistenceError::NotFound)?;
            check_checkpoint_record(stored, limits)?;
            let mut budget = AllocationBudget::new(
                limits
                    .map(|limits| limits.max_task_allocation_bytes)
                    .unwrap_or(usize::MAX),
                limits.is_some(),
            );
            copy_bytes(stored, &mut budget, "checkpoint_task_allocation_bytes")
        })
    }

    /// Atomically validates a caller-supplied byte bound and fallibly copies
    /// one checkpoint while holding the same state lock. The returned vector
    /// cannot grow after the successful reservation.
    pub fn load_bounded(
        &self,
        checkpoint: &Checkpoint,
        maximum_bytes: usize,
    ) -> Result<Vec<u8>, PersistenceError> {
        self.load_bounded_with(checkpoint, |_| Ok(maximum_bytes))
    }

    /// Variant used when the immutable checkpoint itself carries the cap.
    /// `maximum_bytes` inspects the borrowed bytes under the same lock that is
    /// retained through the bounded copy, so no metadata/load race exists.
    pub fn load_bounded_with<F>(
        &self,
        checkpoint: &Checkpoint,
        maximum_bytes: F,
    ) -> Result<Vec<u8>, PersistenceError>
    where
        F: FnOnce(&[u8]) -> Result<usize, PersistenceError>,
    {
        self.observe(|st, limits| {
            check_checkpoint_key(checkpoint, limits)?;
            let stored = st
                .checkpoints
                .get(&checkpoint.0)
                .ok_or(PersistenceError::NotFound)?;
            check_checkpoint_record(stored, limits)?;
            let caller_maximum = maximum_bytes(stored)?;
            let maximum_bytes = limits
                .and_then(|limits| usize::try_from(limits.max_record_bytes).ok())
                .map(|store_maximum| caller_maximum.min(store_maximum))
                .unwrap_or(caller_maximum);
            if stored.len() > maximum_bytes {
                return Err(checkpoint_limit_error(
                    limits.is_some(),
                    "checkpoint_record_bytes",
                    as_u64(stored.len()),
                    as_u64(maximum_bytes),
                ));
            }
            let mut budget = AllocationBudget::new(
                limits
                    .map(|limits| limits.max_task_allocation_bytes)
                    .unwrap_or(usize::MAX),
                limits.is_some(),
            );
            copy_bytes(stored, &mut budget, "checkpoint_task_allocation_bytes")
        })
    }

    /// Atomically inserts `state` when the checkpoint is absent.
    ///
    /// An exact byte replay is idempotent. Different bytes at the same key
    /// fail closed instead of overwriting the prior owner state.
    pub fn insert_if_absent_exact(
        &self,
        checkpoint: &Checkpoint,
        state: &[u8],
    ) -> Result<CheckpointInsert, PersistenceError> {
        self.transaction(|st, limits| {
            check_checkpoint_key(checkpoint, limits)?;
            check_checkpoint_record(state, limits)?;
            let durable = limits.is_some();
            match st.checkpoints.get(&checkpoint.0) {
                Some(existing) if existing.as_slice() == state => {
                    Ok(CheckpointInsert::ExistingSame)
                }
                Some(_) => Err(checkpoint_conflict(
                    durable,
                    format!(
                        "checkpoint {} already contains different bytes",
                        checkpoint.0
                    ),
                )),
                None => {
                    let mut budget = AllocationBudget::new(
                        limits
                            .map(|limits| limits.max_task_allocation_bytes)
                            .unwrap_or(usize::MAX),
                        durable,
                    );
                    let key = copy_string(
                        &checkpoint.0,
                        &mut budget,
                        "checkpoint_task_allocation_bytes",
                    )?;
                    let owned = copy_bytes(state, &mut budget, "checkpoint_task_allocation_bytes")?;
                    reserve_map_exact(
                        &mut st.checkpoints,
                        1,
                        &mut budget,
                        "checkpoint_task_allocation_bytes",
                    )?;
                    if st.checkpoints.insert(key, owned).is_some() {
                        return Err(checkpoint_conflict(
                            durable,
                            "checkpoint appeared while the state lock was held".into(),
                        ));
                    }
                    Ok(CheckpointInsert::Inserted)
                }
            }
        })
    }

    /// Move-owned variant of [`Self::insert_if_absent_exact`].
    ///
    /// The absent path transfers both the checkpoint key and state bytes into
    /// the store, so callers that already own an exact encoding do not retain a
    /// second byte plane during publication. Exact replay and conflict
    /// semantics are identical to the borrowed variant.
    pub fn insert_if_absent_owned_exact(
        &self,
        checkpoint: Checkpoint,
        state: Vec<u8>,
    ) -> Result<CheckpointInsert, PersistenceError> {
        self.transaction(move |st, limits| {
            check_checkpoint_key(&checkpoint, limits)?;
            check_checkpoint_record(&state, limits)?;
            let durable = limits.is_some();
            if let Some(limits) = limits {
                let task_allocation = checkpoint
                    .0
                    .capacity()
                    .checked_add(state.capacity())
                    .ok_or_else(|| {
                        checkpoint_limit_error(
                            true,
                            "checkpoint_task_allocation_bytes",
                            u64::MAX,
                            as_u64(limits.max_task_allocation_bytes),
                        )
                    })?;
                check_usize_limit(
                    task_allocation,
                    limits.max_task_allocation_bytes,
                    true,
                    "checkpoint_task_allocation_bytes",
                )?;
            }
            if let Some(existing) = st.checkpoints.get(&checkpoint.0) {
                return if existing.as_slice() == state.as_slice() {
                    Ok(CheckpointInsert::ExistingSame)
                } else {
                    Err(checkpoint_conflict(
                        durable,
                        format!(
                            "checkpoint {} already contains different bytes",
                            checkpoint.0
                        ),
                    ))
                };
            }
            let mut budget = AllocationBudget::new(
                limits
                    .map(|limits| limits.max_task_allocation_bytes)
                    .unwrap_or(usize::MAX),
                durable,
            );
            budget.charge(checkpoint.0.capacity(), "checkpoint_task_allocation_bytes")?;
            budget.charge(state.capacity(), "checkpoint_task_allocation_bytes")?;
            reserve_map_exact(
                &mut st.checkpoints,
                1,
                &mut budget,
                "checkpoint_task_allocation_bytes",
            )?;
            if st.checkpoints.insert(checkpoint.0, state).is_some() {
                return Err(checkpoint_conflict(
                    durable,
                    "checkpoint appeared while the state lock was held".into(),
                ));
            }
            Ok(CheckpointInsert::Inserted)
        })
    }

    /// Validate one exact checkpoint without copying its stored byte plane.
    pub fn verify_exact(
        &self,
        checkpoint: &Checkpoint,
        expected: &[u8],
    ) -> Result<(), PersistenceError> {
        self.observe(|st, limits| {
            check_checkpoint_key(checkpoint, limits)?;
            check_checkpoint_record(expected, limits)?;
            match st.checkpoints.get(&checkpoint.0) {
                Some(actual) if actual.as_slice() == expected => Ok(()),
                Some(_) => Err(checkpoint_conflict(
                    limits.is_some(),
                    format!("checkpoint {} contains different bytes", checkpoint.0),
                )),
                None => Err(PersistenceError::NotFound),
            }
        })
    }

    /// Atomically replaces `expected` with `replacement`.
    ///
    /// The compare and replacement occur under the same store lock. A lost
    /// race is reported as a conflict and never mutates the stored bytes.
    pub fn compare_exchange_exact(
        &self,
        checkpoint: &Checkpoint,
        expected: &[u8],
        replacement: &[u8],
    ) -> Result<(), PersistenceError> {
        self.transaction(|st, limits| {
            check_checkpoint_key(checkpoint, limits)?;
            check_checkpoint_record(expected, limits)?;
            check_checkpoint_record(replacement, limits)?;
            let durable = limits.is_some();
            let current = st
                .checkpoints
                .get_mut(&checkpoint.0)
                .ok_or(PersistenceError::NotFound)?;
            if current.as_slice() != expected {
                return Err(checkpoint_conflict(
                    durable,
                    format!(
                        "checkpoint {} changed before compare-exchange",
                        checkpoint.0
                    ),
                ));
            }
            let mut budget = AllocationBudget::new(
                limits
                    .map(|limits| limits.max_task_allocation_bytes)
                    .unwrap_or(usize::MAX),
                durable,
            );
            let owned = copy_bytes(replacement, &mut budget, "checkpoint_task_allocation_bytes")?;
            *current = owned;
            Ok(())
        })
    }

    pub fn offset(&self, consumer: &str) -> Result<Option<ConsumerOffset>, PersistenceError> {
        self.observe(|st, limits| {
            if let Some(limits) = limits {
                check_usize_limit(
                    consumer.len(),
                    limits.max_key_bytes,
                    true,
                    "checkpoint_key_bytes",
                )?;
            }
            let Some(offset) = st.offsets.get(consumer) else {
                return Ok(None);
            };
            let mut budget = AllocationBudget::new(
                limits
                    .map(|limits| limits.max_task_allocation_bytes)
                    .unwrap_or(usize::MAX),
                limits.is_some(),
            );
            Ok(Some(ConsumerOffset {
                consumer: copy_string(
                    &offset.consumer,
                    &mut budget,
                    "checkpoint_task_allocation_bytes",
                )?,
                position: copy_string(
                    &offset.position,
                    &mut budget,
                    "checkpoint_task_allocation_bytes",
                )?,
                updated_at: offset.updated_at,
            }))
        })
    }

    pub fn save_offset(&self, offset: &ConsumerOffset) -> Result<(), PersistenceError> {
        self.transaction(|st, limits| {
            if let Some(limits) = limits {
                check_usize_limit(
                    offset.consumer.len(),
                    limits.max_key_bytes,
                    true,
                    "checkpoint_key_bytes",
                )?;
            }
            let mut budget = AllocationBudget::new(
                limits
                    .map(|limits| limits.max_task_allocation_bytes)
                    .unwrap_or(usize::MAX),
                limits.is_some(),
            );
            let consumer_key = copy_string(
                &offset.consumer,
                &mut budget,
                "checkpoint_task_allocation_bytes",
            )?;
            let consumer = copy_string(
                &offset.consumer,
                &mut budget,
                "checkpoint_task_allocation_bytes",
            )?;
            let position = copy_string(
                &offset.position,
                &mut budget,
                "checkpoint_task_allocation_bytes",
            )?;
            if !st.offsets.contains_key(&offset.consumer) {
                reserve_map_exact(
                    &mut st.offsets,
                    1,
                    &mut budget,
                    "checkpoint_task_allocation_bytes",
                )?;
            }
            st.offsets.insert(
                consumer_key,
                ConsumerOffset {
                    consumer,
                    position,
                    updated_at: offset.updated_at,
                },
            );
            Ok(())
        })
    }

    /// Snapshot one strictly ordered checkpoint set under one backend lock.
    pub fn snapshot_exact_batch(
        &self,
        checkpoints: &[Checkpoint],
        max_entries: usize,
        max_record_bytes: u64,
        max_total_bytes: u64,
        max_task_allocation_bytes: usize,
    ) -> Result<Vec<CheckpointBatchEntry>, PersistenceError> {
        self.observe_with_task_limit(max_task_allocation_bytes, |st, limits| {
            // These two batch verbs are the semantic-blind CR-091 bundle
            // seam. They use the research error vocabulary even when the
            // source snapshot is the compatible in-memory backend, so Lab
            // can preserve exact ResourceLimit/Conflict projection.
            let durable = true;
            check_usize_limit(1, max_entries, durable, "checkpoint_batch_entries")?;
            check_u64_limit(1, max_record_bytes, durable, "checkpoint_record_bytes")?;
            check_u64_limit(1, max_total_bytes, durable, "checkpoint_total_bytes")?;
            check_usize_limit(
                1,
                max_task_allocation_bytes,
                durable,
                "checkpoint_task_allocation_bytes",
            )?;
            if checkpoints.is_empty() {
                return Err(checkpoint_conflict(
                    durable,
                    "checkpoint snapshot batch is empty".into(),
                ));
            }

            let entry_limit = limits
                .map(|limits| max_entries.min(limits.max_records))
                .unwrap_or(max_entries);
            check_usize_limit(
                checkpoints.len(),
                entry_limit,
                durable,
                "checkpoint_batch_entries",
            )?;
            for checkpoint in checkpoints {
                check_checkpoint_key(checkpoint, limits)?;
            }
            for pair in checkpoints.windows(2) {
                if pair[0].0.as_bytes() >= pair[1].0.as_bytes() {
                    return Err(checkpoint_conflict(
                        durable,
                        "checkpoint snapshot keys are duplicate or nonascending".into(),
                    ));
                }
            }

            let record_limit = limits
                .map(|limits| max_record_bytes.min(limits.max_record_bytes))
                .unwrap_or(max_record_bytes);
            let total_limit = limits
                .map(|limits| max_total_bytes.min(limits.max_state_bytes))
                .unwrap_or(max_total_bytes);
            let task_limit = limits
                .map(|limits| max_task_allocation_bytes.min(limits.max_task_allocation_bytes))
                .unwrap_or(max_task_allocation_bytes);
            let mut budget = AllocationBudget::new(task_limit, durable);
            let mut result = Vec::new();
            result.try_reserve_exact(checkpoints.len()).map_err(|_| {
                budget.reserve_error(
                    "checkpoint_task_allocation_bytes",
                    checkpoints
                        .len()
                        .saturating_mul(size_of::<CheckpointBatchEntry>()),
                )
            })?;
            let roster_bytes = checked_capacity_bytes::<CheckpointBatchEntry>(result.capacity())
                .map_err(|_| {
                    checkpoint_limit_error(
                        durable,
                        "checkpoint_task_allocation_bytes",
                        u64::MAX,
                        as_u64(task_limit),
                    )
                })?;
            budget.charge(roster_bytes, "checkpoint_task_allocation_bytes")?;

            let mut total_bytes = 0_u64;
            for checkpoint in checkpoints {
                let stored = st
                    .checkpoints
                    .get(&checkpoint.0)
                    .ok_or(PersistenceError::NotFound)?;
                let record_bytes = as_u64(stored.len());
                check_u64_limit(
                    record_bytes,
                    record_limit,
                    durable,
                    "checkpoint_record_bytes",
                )?;
                total_bytes = total_bytes.checked_add(record_bytes).ok_or_else(|| {
                    checkpoint_limit_error(durable, "checkpoint_total_bytes", u64::MAX, total_limit)
                })?;
                check_u64_limit(total_bytes, total_limit, durable, "checkpoint_total_bytes")?;
                result.push(CheckpointBatchEntry {
                    checkpoint: Checkpoint(copy_string(
                        &checkpoint.0,
                        &mut budget,
                        "checkpoint_task_allocation_bytes",
                    )?),
                    state: copy_bytes(stored, &mut budget, "checkpoint_task_allocation_bytes")?,
                });
            }
            Ok(result)
        })
    }

    /// Atomically inserts every absent opaque checkpoint or none of them.
    pub fn insert_if_absent_exact_batch(
        &self,
        entries: Vec<CheckpointBatchEntry>,
        max_entries: usize,
        max_record_bytes: u64,
        max_total_bytes: u64,
        max_task_allocation_bytes: usize,
    ) -> Result<CheckpointBatchReceipt, PersistenceError> {
        self.transaction_with_task_limit(max_task_allocation_bytes, move |st, limits| {
            let durable = true;
            check_usize_limit(1, max_entries, durable, "checkpoint_batch_entries")?;
            check_u64_limit(1, max_record_bytes, durable, "checkpoint_record_bytes")?;
            check_u64_limit(1, max_total_bytes, durable, "checkpoint_total_bytes")?;
            check_usize_limit(
                1,
                max_task_allocation_bytes,
                durable,
                "checkpoint_task_allocation_bytes",
            )?;
            if entries.is_empty() {
                return Err(checkpoint_conflict(
                    durable,
                    "checkpoint insert batch is empty".into(),
                ));
            }

            let entry_limit = limits
                .map(|limits| max_entries.min(limits.max_records))
                .unwrap_or(max_entries);
            check_usize_limit(
                entries.len(),
                entry_limit,
                durable,
                "checkpoint_batch_entries",
            )?;
            let record_limit = limits
                .map(|limits| max_record_bytes.min(limits.max_record_bytes))
                .unwrap_or(max_record_bytes);
            let total_limit = limits
                .map(|limits| max_total_bytes.min(limits.max_state_bytes))
                .unwrap_or(max_total_bytes);
            let task_limit = limits
                .map(|limits| max_task_allocation_bytes.min(limits.max_task_allocation_bytes))
                .unwrap_or(max_task_allocation_bytes);
            let mut budget = AllocationBudget::new(task_limit, durable);
            let roster_bytes = checked_capacity_bytes::<CheckpointBatchEntry>(entries.capacity())
                .map_err(|_| {
                checkpoint_limit_error(
                    durable,
                    "checkpoint_task_allocation_bytes",
                    u64::MAX,
                    as_u64(task_limit),
                )
            })?;
            budget.charge(roster_bytes, "checkpoint_task_allocation_bytes")?;

            let mut total_bytes = 0_u64;
            for (index, entry) in entries.iter().enumerate() {
                check_checkpoint_key(&entry.checkpoint, limits)?;
                let record_bytes = as_u64(entry.state.len());
                check_u64_limit(
                    record_bytes,
                    record_limit,
                    durable,
                    "checkpoint_record_bytes",
                )?;
                total_bytes = total_bytes.checked_add(record_bytes).ok_or_else(|| {
                    checkpoint_limit_error(durable, "checkpoint_total_bytes", u64::MAX, total_limit)
                })?;
                check_u64_limit(total_bytes, total_limit, durable, "checkpoint_total_bytes")?;
                budget.charge(
                    entry.checkpoint.0.capacity(),
                    "checkpoint_task_allocation_bytes",
                )?;
                budget.charge(entry.state.capacity(), "checkpoint_task_allocation_bytes")?;
                if entries[..index]
                    .iter()
                    .any(|prior| prior.checkpoint == entry.checkpoint)
                {
                    return Err(checkpoint_conflict(
                        durable,
                        format!("checkpoint insert batch repeats key {}", entry.checkpoint.0),
                    ));
                }
            }

            let mut inserted = 0_usize;
            let mut existing_same = 0_usize;
            for entry in &entries {
                match st.checkpoints.get(&entry.checkpoint.0) {
                    Some(existing) if existing.as_slice() == entry.state.as_slice() => {
                        existing_same = existing_same.checked_add(1).ok_or_else(|| {
                            checkpoint_limit_error(
                                durable,
                                "checkpoint_batch_entries",
                                u64::MAX,
                                as_u64(entry_limit),
                            )
                        })?;
                    }
                    Some(_) => {
                        return Err(checkpoint_conflict(
                            durable,
                            format!(
                                "checkpoint {} already contains different bytes",
                                entry.checkpoint.0
                            ),
                        ));
                    }
                    None => {
                        inserted = inserted.checked_add(1).ok_or_else(|| {
                            checkpoint_limit_error(
                                durable,
                                "checkpoint_batch_entries",
                                u64::MAX,
                                as_u64(entry_limit),
                            )
                        })?;
                    }
                }
            }

            reserve_map_exact(
                &mut st.checkpoints,
                inserted,
                &mut budget,
                "checkpoint_task_allocation_bytes",
            )?;
            for entry in entries {
                if let std::collections::hash_map::Entry::Vacant(destination) =
                    st.checkpoints.entry(entry.checkpoint.0)
                {
                    destination.insert(entry.state);
                }
            }
            Ok(CheckpointBatchReceipt {
                inserted,
                existing_same,
            })
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BatchSnapshot {
    pub batch_id: String,
    pub data_version: DataVersion,
    pub published: bool,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CacheInvalidation {
    pub keys: Vec<ContentKey>,
    pub batch_id: String,
    pub at: Timestamp,
}

pub struct BatchPublisher {
    state: Arc<Mutex<StoreState>>,
}

impl BatchPublisher {
    pub fn new(store: &PersistenceStore) -> Self {
        Self {
            state: Arc::clone(&store.state),
        }
    }

    pub fn begin(&mut self, snapshot: &BatchSnapshot) -> Result<(), PersistenceError> {
        let mut st = super::lock_store_state(&self.state)?;
        if st.drafts.contains_key(&snapshot.batch_id)
            || st.published.contains_key(&snapshot.batch_id)
        {
            return Err(PersistenceError::Internal("batch already started".into()));
        }
        st.drafts
            .insert(snapshot.batch_id.clone(), snapshot.clone());
        Ok(())
    }

    pub fn commit(&mut self, batch_id: &str) -> Result<(), PersistenceError> {
        let mut st = super::lock_store_state(&self.state)?;
        let draft = st
            .drafts
            .remove(batch_id)
            .ok_or(PersistenceError::NotFound)?;
        if let Some(keys) = st.pending_invalidations.remove(batch_id) {
            for k in keys {
                st.cache.remove(k.as_str());
            }
        }
        let mut published = draft;
        published.published = true;
        st.published.insert(batch_id.to_string(), published);
        Ok(())
    }

    pub fn abort(&mut self, batch_id: &str) -> Result<(), PersistenceError> {
        let mut st = super::lock_store_state(&self.state)?;
        st.drafts
            .remove(batch_id)
            .ok_or(PersistenceError::NotFound)?;
        st.pending_invalidations.remove(batch_id);
        Ok(())
    }

    pub fn invalidate_cache(
        &mut self,
        invalidation: &CacheInvalidation,
    ) -> Result<(), PersistenceError> {
        let mut st = super::lock_store_state(&self.state)?;
        st.pending_invalidations
            .entry(invalidation.batch_id.clone())
            .or_default()
            .extend(invalidation.keys.iter().cloned());
        Ok(())
    }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    #[cfg(target_os = "linux")]
    use std::os::unix::fs::PermissionsExt;

    use crate::cache::{CacheMode, CachePolicy, CacheStore};
    use alfars_core::ids::DataVersion;
    use alfars_core::ids::{DatasetHandle, SchemaVersion, StorageHandle};
    use alfars_core::temporal::{Date, DateRange, ResearchCutoff, Timestamp};

    fn store() -> PersistenceStore {
        PersistenceStore::new(StorageHandle(1), "v1".into())
    }

    fn dv(v: u64) -> DataVersion {
        DataVersion {
            dataset: DatasetHandle(0),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: format!("dv-{v}"),
            created_at: Timestamp(v),
            supersedes: None,
        }
    }

    #[test]
    fn batch_snapshot_atomic_publish() {
        let s = store();
        let mut pub_ = BatchPublisher::new(&s);
        let snap = BatchSnapshot {
            batch_id: "b1".into(),
            data_version: dv(1),
            published: false,
            at: Timestamp(1),
        };
        pub_.begin(&snap).unwrap();
        assert!(pub_.state.lock().unwrap().published.is_empty());
        pub_.commit("b1").unwrap();
        assert!(pub_.state.lock().unwrap().published.contains_key("b1"));
        assert!(pub_.state.lock().unwrap().published["b1"].published);
        // Abort after commit is a not-found, not silent.
        assert_eq!(pub_.abort("b1"), Err(PersistenceError::NotFound));
    }

    #[test]
    fn batch_cache_invalidation_atomic() {
        let s = store();
        let cache = CacheStore::new(&s);
        let mut pub_ = BatchPublisher::new(&s);
        let k = super::super::keys::ContentKey::derive(&super::super::keys::KeySpec::new(
            "cache",
            vec!["x".into()],
            "v1",
        ))
        .unwrap();
        let policy = CachePolicy {
            research: CacheMode::Reuse,
            production: CacheMode::Reuse,
        };
        cache.put(&k, b"v", &policy).unwrap();
        let snap = BatchSnapshot {
            batch_id: "b2".into(),
            data_version: dv(2),
            published: false,
            at: Timestamp(1),
        };
        pub_.begin(&snap).unwrap();
        pub_.invalidate_cache(&CacheInvalidation {
            keys: vec![k.clone()],
            batch_id: "b2".into(),
            at: Timestamp(1),
        })
        .unwrap();
        // Before commit the cache entry is still visible.
        assert!(cache.get(&k).is_some());
        pub_.commit("b2").unwrap();
        // After commit the invalidation landed atomically with the publish.
        assert!(cache.get(&k).is_none());
    }

    #[test]
    fn checkpoint_insert_and_compare_exchange_exact() {
        let s = store();
        let checkpoints = CheckpointStore::new(&s);
        let key = Checkpoint::new("mine.external.request");

        assert_eq!(
            checkpoints.insert_if_absent_exact(&key, b"running"),
            Ok(CheckpointInsert::Inserted)
        );
        assert_eq!(
            checkpoints.insert_if_absent_exact(&key, b"running"),
            Ok(CheckpointInsert::ExistingSame)
        );
        assert!(matches!(
            checkpoints.insert_if_absent_exact(&key, b"foreign"),
            Err(PersistenceError::Conflict(_))
        ));
        assert!(matches!(
            checkpoints.compare_exchange_exact(&key, b"foreign", b"completed"),
            Err(PersistenceError::Conflict(_))
        ));
        assert_eq!(
            checkpoints.compare_exchange_exact(&key, b"running", b"completed"),
            Ok(())
        );
        assert_eq!(checkpoints.load(&key).unwrap(), b"completed");
    }

    #[test]
    fn checkpoint_owned_insert_moves_bytes_and_preserves_exact_semantics() {
        let s = store();
        let checkpoints = CheckpointStore::new(&s);
        let key = Checkpoint::new("owned-owner");
        let first = b"owner-bytes".to_vec();
        let first_pointer = first.as_ptr();

        assert_eq!(
            checkpoints.insert_if_absent_owned_exact(key.clone(), first),
            Ok(CheckpointInsert::Inserted)
        );
        {
            let CheckpointBackend::Memory(state) = &checkpoints.backend else {
                panic!("memory constructor selected a durable backend");
            };
            let state = state.lock().unwrap();
            let stored = state.checkpoints.get(&key.0).unwrap();
            assert_eq!(stored.as_ptr(), first_pointer);
        }
        assert_eq!(checkpoints.verify_exact(&key, b"owner-bytes"), Ok(()));
        assert_eq!(
            checkpoints.insert_if_absent_owned_exact(key.clone(), b"owner-bytes".to_vec()),
            Ok(CheckpointInsert::ExistingSame)
        );
        assert!(matches!(
            checkpoints.insert_if_absent_owned_exact(key.clone(), b"foreign".to_vec()),
            Err(PersistenceError::Conflict(_))
        ));
        assert!(matches!(
            checkpoints.verify_exact(&key, b"foreign"),
            Err(PersistenceError::Conflict(_))
        ));
        assert!(matches!(
            checkpoints.verify_exact(&Checkpoint::new("missing-owner"), b"owner-bytes"),
            Err(PersistenceError::NotFound)
        ));
    }

    #[test]
    fn checkpoint_bounded_copy_is_atomic_and_fallible() {
        let s = store();
        let checkpoints = CheckpointStore::new(&s);
        let key = Checkpoint::new("bounded-owner");
        checkpoints.save(&key, b"owner-bytes").unwrap();

        assert_eq!(
            checkpoints
                .load_bounded(&key, b"owner-bytes".len())
                .unwrap(),
            b"owner-bytes"
        );
        assert!(matches!(
            checkpoints.load_bounded(&key, b"owner-bytes".len() - 1),
            Err(PersistenceError::LimitExceeded(_))
        ));
        assert_eq!(
            checkpoints
                .load_bounded_with(&key, |borrowed| Ok(borrowed.len()))
                .unwrap(),
            b"owner-bytes"
        );
    }

    #[test]
    fn checkpoint_batch_memory_is_atomic_and_semantic_blind() {
        let source = store();
        let source_checkpoints = CheckpointStore::new(&source);
        source_checkpoints
            .save(&Checkpoint::new("opaque-a"), b"first opaque bytes")
            .unwrap();
        source_checkpoints
            .save(&Checkpoint::new("opaque-b"), b"second opaque bytes")
            .unwrap();

        let entries = source_checkpoints
            .snapshot_exact_batch(
                &[Checkpoint::new("opaque-a"), Checkpoint::new("opaque-b")],
                8,
                64,
                128,
                4096,
            )
            .unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].state, b"first opaque bytes");
        assert_eq!(entries[1].state, b"second opaque bytes");

        let destination = store();
        let destination_checkpoints = CheckpointStore::new(&destination);
        destination_checkpoints
            .save(&Checkpoint::new("opaque-a"), b"first opaque bytes")
            .unwrap();
        assert_eq!(
            destination_checkpoints
                .insert_if_absent_exact_batch(entries, 8, 64, 128, 4096)
                .unwrap(),
            CheckpointBatchReceipt {
                inserted: 1,
                existing_same: 1,
            }
        );

        let conflict = vec![
            CheckpointBatchEntry {
                checkpoint: Checkpoint::new("opaque-c"),
                state: b"must not land".to_vec(),
            },
            CheckpointBatchEntry {
                checkpoint: Checkpoint::new("opaque-a"),
                state: b"different bytes".to_vec(),
            },
        ];
        assert!(matches!(
            destination_checkpoints.insert_if_absent_exact_batch(conflict, 8, 64, 128, 4096),
            Err(PersistenceError::ResearchConflict(_))
        ));
        assert_eq!(
            destination_checkpoints.load(&Checkpoint::new("opaque-c")),
            Err(PersistenceError::NotFound)
        );
        assert!(matches!(
            destination_checkpoints.snapshot_exact_batch(
                &[Checkpoint::new("opaque-b"), Checkpoint::new("opaque-a")],
                8,
                64,
                128,
                4096,
            ),
            Err(PersistenceError::ResearchConflict(_))
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn checkpoint_batch_research_local_restarts_and_conflicts_atomically() {
        let root = tempfile::tempdir().unwrap();
        std::fs::set_permissions(root.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let config = super::super::research_local::ResearchLocalPersistenceConfig {
            root: root.path().to_path_buf(),
            limits: PersistenceLimits {
                max_key_bytes: 1024,
                max_record_bytes: 1024 * 1024,
                max_records: 1024,
                max_state_bytes: 16 * 1024 * 1024,
                max_stale_tmp_entries: 16,
                max_task_allocation_bytes: 16 * 1024 * 1024,
            },
        };
        let durable =
            ResearchLocalPersistenceStore::open(&config, "checkpoint-test-v1".into()).unwrap();
        let checkpoints = CheckpointStore::from_research_local(&durable);
        let receipt = checkpoints
            .insert_if_absent_exact_batch(
                vec![
                    CheckpointBatchEntry {
                        checkpoint: Checkpoint::new("opaque-a"),
                        state: b"first opaque bytes".to_vec(),
                    },
                    CheckpointBatchEntry {
                        checkpoint: Checkpoint::new("opaque-b"),
                        state: b"second opaque bytes".to_vec(),
                    },
                ],
                8,
                64,
                128,
                4096,
            )
            .unwrap();
        assert_eq!(
            receipt,
            CheckpointBatchReceipt {
                inserted: 2,
                existing_same: 0,
            }
        );
        drop(checkpoints);
        drop(durable);

        let reopened =
            ResearchLocalPersistenceStore::open(&config, "checkpoint-test-v1".into()).unwrap();
        let checkpoints = CheckpointStore::from_research_local(&reopened);
        let snapshot = checkpoints
            .snapshot_exact_batch(
                &[Checkpoint::new("opaque-a"), Checkpoint::new("opaque-b")],
                8,
                64,
                128,
                4096,
            )
            .unwrap();
        assert_eq!(snapshot[0].state, b"first opaque bytes");
        assert_eq!(snapshot[1].state, b"second opaque bytes");

        let conflict = vec![
            CheckpointBatchEntry {
                checkpoint: Checkpoint::new("opaque-c"),
                state: b"must not land".to_vec(),
            },
            CheckpointBatchEntry {
                checkpoint: Checkpoint::new("opaque-a"),
                state: b"different bytes".to_vec(),
            },
        ];
        assert!(matches!(
            checkpoints.insert_if_absent_exact_batch(conflict, 8, 64, 128, 4096),
            Err(PersistenceError::ResearchConflict(_))
        ));
        assert_eq!(
            checkpoints.load(&Checkpoint::new("opaque-c")),
            Err(PersistenceError::NotFound)
        );
    }

    #[test]
    fn checkpoint_roundtrip_and_offset() {
        let s = store();
        let ck = CheckpointStore::new(&s);
        let cp = Checkpoint::new("cp-1");
        ck.save(&cp, b"state").unwrap();
        ck.save_offset(&ConsumerOffset {
            consumer: "audit".into(),
            position: "42".into(),
            updated_at: Timestamp(1),
        })
        .unwrap();
        let off = ck.offset("audit").unwrap().expect("offset");
        assert_eq!(off.position, "42");
        // Resume = same bytes as saved.
        let resumed = ck.load(&cp).unwrap();
        assert_eq!(resumed, b"state");
        // Missing consumer → None (not error).
        assert!(ck.offset("nobody").unwrap().is_none());
    }
}
