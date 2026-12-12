//! Canonical `ALFARS-CKPT-V2` wire format encoder, decoder, and bounded task-memory accounting.

use std::collections::HashMap;

use sha2::{Digest, Sha256};

use crate::StoreState;
use crate::error::PersistenceError;

pub(super) const STATE_MAGIC: &[u8; 16] = b"ALFARS-CKPT-V2\0\0";
pub(super) const STATE_HEADER_BYTES: usize = 60;
pub(super) const STATE_WIRE_VERSION: u16 = 2;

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

pub(super) struct RetainedTaskBytes<'a> {
    limits: &'a PersistenceLimits,
    total: usize,
}

impl<'a> RetainedTaskBytes<'a> {
    pub(super) fn new(limits: &'a PersistenceLimits) -> Self {
        Self { limits, total: 0 }
    }

    pub(super) fn add(
        &mut self,
        bytes: usize,
        stage: &'static str,
    ) -> Result<(), PersistenceError> {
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

pub(super) fn state_retained_task_bytes(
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

pub(super) fn integrity(reason: impl Into<String>) -> PersistenceError {
    PersistenceError::ResearchIntegrity(reason.into())
}

pub(super) fn recovery(reason: impl Into<String>) -> PersistenceError {
    PersistenceError::ResearchRecoveryRequired(reason.into())
}

pub(super) fn research_io(reason: impl Into<String>) -> PersistenceError {
    PersistenceError::ResearchIo(reason.into())
}

pub(super) fn limit(stage: impl Into<String>, requested: u64, limit: u64) -> PersistenceError {
    PersistenceError::ResearchLimitExceeded {
        stage: stage.into(),
        requested,
        limit,
    }
}

pub(super) fn usize_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

pub(super) fn task_limit(limits: &PersistenceLimits) -> u64 {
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

pub(super) fn encode_state(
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

pub(super) fn build_envelope(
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

pub(super) fn decode_state(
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

pub(super) fn decode_envelope(
    bytes: &[u8],
    bytes_capacity: usize,
    limits: &PersistenceLimits,
) -> Result<StoreState, PersistenceError> {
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
    let (state, decode_task) = decode_state(body, limits, bytes_capacity)?;
    let canonical = encode_state(&state, limits, decode_task)?;
    if canonical != body {
        return Err(integrity("state body is not canonical"));
    }
    Ok(state)
}
