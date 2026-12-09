//! Durable physical WAL-backed audit trail (ADR-009 Stage 3b).
//!
//! Strict Three-Plane Separation:
//! - **L3 Business (`alfars-audit::wal_log`)**: Encodes and decodes versioned
//!   [`SignedAuditEvent`] envelopes via L0a `alfars_core::codec::canonical_json`
//!   and `alfars_core::codec::json`, enforcing business audit invariants
//!   (non-empty canonical actor, contiguous `EventId` / `prev` chain linkage,
//!   signed-event enforcement, and promotion-binding validation).
//! - **L1 Physical (`alfars_persistence::wal::WalStore`)**: Owns 100% of disk
//!   durability, exclusive file locking, binary framing, SHA-256 hash chaining,
//!   torn-tail crash recovery, and fail-closed interior tamper detection.
//!   This module performs zero direct `std::fs` operations and zero frame coding.

use std::fmt;
use std::path::PathBuf;

use alfars_core::codec::canonical_json::canonical_json_to_vec_bounded;
use alfars_core::codec::json::{JsonLimits, deserialize_json_bounded};
use alfars_core::time::Timestamp;
use alfars_persistence::PersistenceError;
use alfars_persistence::wal::{
    WalConfig, WalOffset, WalOpenMode, WalRecord, WalRecoveryReport, WalSeq, WalStats, WalStore,
    WalSyncPolicy,
};
use serde::{Deserialize, Serialize};

use crate::event::{
    AuditEventKind, AuditPayload, EventId, SignatureId, SignedAuditEvent, SignerHandle,
};

/// Wire format version for canonical JSON audit WAL envelopes.
pub const AUDIT_WAL_FORMAT_VERSION: u16 = 1;

/// Default maximum encoded byte size of a single audit WAL frame payload (1 MiB).
pub const DEFAULT_AUDIT_MAX_FRAME_BYTES: usize = 1024 * 1024;

/// Default maximum total WAL file size (64 MiB).
pub const DEFAULT_AUDIT_MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Default maximum JSON nesting depth enforced on audit frame decode.
pub const DEFAULT_AUDIT_MAX_JSON_DEPTH: usize = JsonLimits::DEFAULT_MAX_DEPTH;

/// Configuration for opening a physical [`AuditWalLog`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditWalConfig {
    /// Physical L1 WAL configuration (path, open/recovery mode, sync policy, bounds).
    pub wal: WalConfig,
    /// Maximum JSON nesting depth permitted when decoding audit envelopes.
    pub max_json_depth: usize,
}

impl AuditWalConfig {
    /// Wraps a caller-specified [`WalConfig`] with default JSON depth protection.
    #[must_use]
    pub const fn new(wal: WalConfig) -> Self {
        Self {
            wal,
            max_json_depth: DEFAULT_AUDIT_MAX_JSON_DEPTH,
        }
    }

    /// Builds a standard durable audit WAL configuration (`EveryWrite`, `0o600`,
    /// 1 MiB max frame payload, 64 MiB max file size).
    #[must_use]
    pub fn for_path(path: PathBuf, open_mode: WalOpenMode) -> Self {
        Self {
            wal: WalConfig {
                path,
                open_mode,
                sync_policy: WalSyncPolicy::EveryWrite,
                max_frame_payload_bytes: DEFAULT_AUDIT_MAX_FRAME_BYTES,
                max_file_bytes: DEFAULT_AUDIT_MAX_FILE_BYTES,
                unix_mode: 0o600,
            },
            max_json_depth: DEFAULT_AUDIT_MAX_JSON_DEPTH,
        }
    }
}

/// Errors produced by [`AuditWalLog`], preserving physical L1 errors distinctly
/// from L3 canonical codec and business audit invariant errors.
#[derive(Debug, Clone, PartialEq)]
pub enum AuditWalError {
    /// Underlying L1 physical WAL error (`WalCorruption`, `Busy`, `Io`, `ReadOnlyViolation`, etc.).
    Persistence(PersistenceError),
    /// Canonical JSON encoding or bounded decoding error.
    Codec(String),
    /// Business audit invariant violation (e.g. broken `prev` link, disabled signer, bad version).
    AuditInvariant(String),
}

impl fmt::Display for AuditWalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Persistence(err) => write!(f, "audit WAL persistence error: {err}"),
            Self::Codec(msg) => write!(f, "audit WAL codec error: {msg}"),
            Self::AuditInvariant(msg) => write!(f, "audit WAL invariant violation: {msg}"),
        }
    }
}

impl std::error::Error for AuditWalError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Persistence(err) => Some(err),
            Self::Codec(_) | Self::AuditInvariant(_) => None,
        }
    }
}

impl From<PersistenceError> for AuditWalError {
    fn from(err: PersistenceError) -> Self {
        Self::Persistence(err)
    }
}

/// One durably persisted, cryptographically hash-chained audit record.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditWalRecord {
    /// Monotonic 0-based physical WAL frame sequence number.
    pub seq: WalSeq,
    /// Physical byte offset of the frame header in the WAL file.
    pub offset: WalOffset,
    /// SHA-256 hash of the preceding frame (`[0u8; 32]` for genesis frame 0).
    pub prev_hash: [u8; 32],
    /// Domain-separated SHA-256 hash of this frame computed by L1 `WalStore`.
    pub frame_hash: [u8; 32],
    /// Decoded signed business audit event.
    pub event: SignedAuditEvent,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AuditWalEnvelope {
    format_version: u16,
    event: SignedAuditEvent,
}

fn validate_event_invariants(
    event: &SignedAuditEvent,
    expected_seq: u64,
    expected_prev: Option<EventId>,
) -> Result<(), AuditWalError> {
    if event.actor.is_empty() || event.actor.trim() != event.actor || event.actor.contains('\0') {
        return Err(AuditWalError::AuditInvariant(
            "audit event actor must be non-empty canonical UTF-8".into(),
        ));
    }
    let expected_id = EventId(expected_seq);
    if event.event_id != expected_id {
        return Err(AuditWalError::AuditInvariant(format!(
            "audit event_id discontinuity: expected {}, found {}",
            expected_id.0, event.event_id.0
        )));
    }
    if event.prev != expected_prev {
        return Err(AuditWalError::AuditInvariant(format!(
            "audit event prev linkage mismatch at event {}: expected {:?}, found {:?}",
            event.event_id.0, expected_prev, event.prev
        )));
    }
    if let AuditPayload::ArtifactPromotion(binding) = &event.payload {
        binding.validate().map_err(|err| {
            AuditWalError::AuditInvariant(format!("invalid ArtifactPromotion binding: {err}"))
        })?;
    }
    Ok(())
}

fn encode_event(
    event: &SignedAuditEvent,
    max_frame_payload_bytes: usize,
) -> Result<Vec<u8>, AuditWalError> {
    let envelope = AuditWalEnvelope {
        format_version: AUDIT_WAL_FORMAT_VERSION,
        event: event.clone(),
    };
    canonical_json_to_vec_bounded(&envelope, max_frame_payload_bytes)
        .map_err(|err| AuditWalError::Codec(format!("canonical JSON encode failed: {err}")))
}

fn decode_frame(
    record: WalRecord,
    limits: JsonLimits,
    expected_prev: Option<EventId>,
) -> Result<AuditWalRecord, AuditWalError> {
    let envelope: AuditWalEnvelope = deserialize_json_bounded(&record.payload, limits)
        .map_err(|err| AuditWalError::Codec(format!("canonical JSON decode failed: {err}")))?;
    if envelope.format_version != AUDIT_WAL_FORMAT_VERSION {
        return Err(AuditWalError::AuditInvariant(format!(
            "unsupported audit WAL envelope format_version {}",
            envelope.format_version
        )));
    }
    validate_event_invariants(&envelope.event, record.seq.0, expected_prev)?;
    Ok(AuditWalRecord {
        seq: record.seq,
        offset: record.offset,
        prev_hash: record.prev_hash,
        frame_hash: record.frame_hash,
        event: envelope.event,
    })
}

/// Append-only, hash-chained durable audit log backed by L1 [`WalStore`].
pub struct AuditWalLog {
    wal: WalStore,
    max_frame_payload_bytes: usize,
    max_json_depth: usize,
    last_event_id: Option<EventId>,
    next_event_id: u64,
}

impl AuditWalLog {
    /// Opens (or initializes in RW mode) a physical audit WAL, delegates full
    /// cryptographic chain verification and tail-recovery policy to L1 [`WalStore`],
    /// and validates logical audit event invariants across all committed records.
    pub fn open(config: AuditWalConfig) -> Result<(Self, WalRecoveryReport), AuditWalError> {
        if config.max_json_depth == 0 {
            return Err(AuditWalError::AuditInvariant(
                "AuditWalConfig::max_json_depth must be >= 1".into(),
            ));
        }
        let max_frame_payload_bytes = config.wal.max_frame_payload_bytes;
        let max_json_depth = config.max_json_depth;
        let (wal, report) = WalStore::open(config.wal)?;

        let mut log = Self {
            wal,
            max_frame_payload_bytes,
            max_json_depth,
            last_event_id: None,
            next_event_id: 0,
        };

        if report.valid_frames > 0 {
            let replayed = log.validate_entire_logical_chain(report.valid_frames)?;
            if let Some(last) = replayed.last() {
                log.last_event_id = Some(last.event.event_id);
                log.next_event_id = last.event.event_id.0.checked_add(1).ok_or_else(|| {
                    AuditWalError::AuditInvariant("audit event_id counter overflow".into())
                })?;
            }
        }

        Ok((log, report))
    }

    /// Appends a pre-signed [`SignedAuditEvent`] to the durable WAL after
    /// verifying actor, `event_id` contiguity, and `prev` chain linkage.
    pub fn append_signed(
        &mut self,
        event: &SignedAuditEvent,
    ) -> Result<AuditWalRecord, AuditWalError> {
        validate_event_invariants(event, self.next_event_id, self.last_event_id)?;
        let encoded = encode_event(event, self.max_frame_payload_bytes)?;
        let wal_record = self.wal.append(&encoded)?;
        self.last_event_id = Some(event.event_id);
        self.next_event_id = self
            .next_event_id
            .checked_add(1)
            .ok_or_else(|| AuditWalError::AuditInvariant("audit event_id overflow".into()))?;
        Ok(AuditWalRecord {
            seq: wal_record.seq,
            offset: wal_record.offset,
            prev_hash: wal_record.prev_hash,
            frame_hash: wal_record.frame_hash,
            event: event.clone(),
        })
    }

    /// Appends multiple pre-signed events atomically via a single L1
    /// [`WalStore::append_batch`] call (amortizing `fsync` under `EveryWrite`).
    /// Fails closed before writing any bytes if any event violates invariants.
    pub fn append_batch_signed(
        &mut self,
        events: &[SignedAuditEvent],
    ) -> Result<Vec<AuditWalRecord>, AuditWalError> {
        if events.is_empty() {
            return Ok(Vec::new());
        }
        let mut expected_seq = self.next_event_id;
        let mut expected_prev = self.last_event_id;
        let mut encoded_frames = Vec::new();
        encoded_frames
            .try_reserve_exact(events.len())
            .map_err(|_| {
                AuditWalError::Codec("failed to allocate encoded audit batch buffer".into())
            })?;

        for event in events {
            validate_event_invariants(event, expected_seq, expected_prev)?;
            encoded_frames.push(encode_event(event, self.max_frame_payload_bytes)?);
            expected_prev = Some(event.event_id);
            expected_seq = expected_seq
                .checked_add(1)
                .ok_or_else(|| AuditWalError::AuditInvariant("audit event_id overflow".into()))?;
        }

        let payload_slices: Vec<&[u8]> = encoded_frames.iter().map(Vec::as_slice).collect();
        let wal_records = self.wal.append_batch(&payload_slices)?;
        if wal_records.len() != events.len() {
            return Err(AuditWalError::AuditInvariant(
                "WAL append_batch record count mismatch".into(),
            ));
        }

        self.last_event_id = expected_prev;
        self.next_event_id = expected_seq;

        let mut out = Vec::new();
        out.try_reserve_exact(events.len())
            .map_err(|_| AuditWalError::Codec("failed to allocate audit batch records".into()))?;
        for (wal_rec, event) in wal_records.into_iter().zip(events.iter()) {
            out.push(AuditWalRecord {
                seq: wal_rec.seq,
                offset: wal_rec.offset,
                prev_hash: wal_rec.prev_hash,
                frame_hash: wal_rec.frame_hash,
                event: event.clone(),
            });
        }
        Ok(out)
    }

    /// Signs and durably appends a new audit event directly using `signer`.
    /// Fails closed with [`AuditWalError::AuditInvariant`] when `signer` is disabled.
    pub fn record_event(
        &mut self,
        signer: &SignerHandle,
        at: Timestamp,
        kind: AuditEventKind,
        actor: impl Into<String>,
        payload: AuditPayload,
    ) -> Result<AuditWalRecord, AuditWalError> {
        if !signer.enabled() {
            return Err(AuditWalError::AuditInvariant(
                "unsigned event rejected".into(),
            ));
        }
        let event = SignedAuditEvent {
            event_id: EventId(self.next_event_id),
            kind,
            at,
            actor: actor.into(),
            payload,
            signature: SignatureId(self.next_event_id),
            prev: self.last_event_id,
        };
        self.append_signed(&event)
    }

    /// Replays up to `max_records` verified audit events starting at `from_seq`,
    /// bounded by `max_total_payload_bytes`.
    pub fn replay(
        &self,
        from_seq: WalSeq,
        max_records: usize,
        max_total_payload_bytes: usize,
    ) -> Result<Vec<AuditWalRecord>, AuditWalError> {
        let raw_records = self
            .wal
            .replay_from(from_seq, max_records, max_total_payload_bytes)?;
        let limits = self.json_limits();
        let mut out = Vec::new();
        out.try_reserve_exact(raw_records.len())
            .map_err(|_| AuditWalError::Codec("failed to allocate audit replay vector".into()))?;
        for rec in raw_records {
            let expected_prev = rec.seq.0.checked_sub(1).map(EventId);
            out.push(decode_frame(rec, limits, expected_prev)?);
        }
        Ok(out)
    }

    /// Replays every committed audit event from genesis (`WalSeq(0)`), verifying
    /// both L1 cryptographic framing and L3 audit chain invariants.
    pub fn replay_all(&self) -> Result<Vec<AuditWalRecord>, AuditWalError> {
        let expected_frames = self.wal.stats().frame_count;
        self.validate_entire_logical_chain(expected_frames)
    }

    /// Re-verifies the entire physical SHA-256 WAL hash chain (strict mode,
    /// fail-closed on any corruption or torn tail) AND logical audit chain invariants.
    pub fn verify_chain(&self) -> Result<WalRecoveryReport, AuditWalError> {
        let report = self.wal.verify_chain()?;
        let _ = self.validate_entire_logical_chain(report.valid_frames)?;
        Ok(report)
    }

    /// Explicitly flushes OS buffers via L1 [`WalStore::sync`].
    pub fn sync(&mut self) -> Result<(), AuditWalError> {
        self.wal.sync()?;
        Ok(())
    }

    /// Returns current physical WAL telemetry.
    #[must_use]
    pub fn stats(&self) -> WalStats {
        self.wal.stats()
    }

    /// Returns the most recently committed [`EventId`], or `None` for an empty log.
    #[must_use]
    pub const fn last_event_id(&self) -> Option<EventId> {
        self.last_event_id
    }

    /// Returns the next [`EventId`] expected by [`Self::append_signed`].
    #[must_use]
    pub const fn next_event_id(&self) -> EventId {
        EventId(self.next_event_id)
    }

    fn json_limits(&self) -> JsonLimits {
        JsonLimits::new(self.max_frame_payload_bytes, self.max_json_depth)
    }

    fn validate_entire_logical_chain(
        &self,
        expected_frames: u64,
    ) -> Result<Vec<AuditWalRecord>, AuditWalError> {
        if expected_frames == 0 {
            return Ok(Vec::new());
        }
        let max_records = usize::try_from(expected_frames).map_err(|_| {
            AuditWalError::AuditInvariant("WAL frame count exceeds platform usize".into())
        })?;
        let max_bytes = usize::try_from(self.wal.stats().file_bytes).unwrap_or(usize::MAX);
        let raw_records = self.wal.replay_from(WalSeq(0), max_records, max_bytes)?;
        if raw_records.len() != max_records {
            return Err(AuditWalError::AuditInvariant(format!(
                "audit WAL replay returned {} records, expected {max_records}",
                raw_records.len()
            )));
        }

        let limits = self.json_limits();
        let mut out = Vec::new();
        out.try_reserve_exact(raw_records.len())
            .map_err(|_| AuditWalError::Codec("failed to reserve audit replay output".into()))?;
        let mut expected_prev: Option<EventId> = None;
        for (idx, rec) in raw_records.into_iter().enumerate() {
            let expected_seq = u64::try_from(idx)
                .map_err(|_| AuditWalError::AuditInvariant("audit replay index overflow".into()))?;
            if rec.seq.0 != expected_seq {
                return Err(AuditWalError::AuditInvariant(format!(
                    "audit WAL sequence gap: expected {expected_seq}, found {}",
                    rec.seq.0
                )));
            }
            let decoded = decode_frame(rec, limits, expected_prev)?;
            expected_prev = Some(decoded.event.event_id);
            out.push(decoded);
        }
        Ok(out)
    }
}
