# `alfars-audit::{error, event, wal_log, state, query, engine, exchange}` & Stage 3 Surface Specification

> Layer: **L3 Business / Governance & Audit Plane (`alfars-audit`, Depth-0 L3 Leaf · First L3 Crate · 100% Legacy-Free Target)** · Architecture: [alfars-audit.md](../../../architecture/modules/l3/alfars-audit.md) · Governing ADR: [ADR-017](../../../decisions/ADR-017-l3-governance-audit-plane-decomposition.md)

This specification defines the public and crate-internal contracts for the core signed audit trail, WAL durability adapter, UTC period filtering, read-only query surface, dual-control package exchange audit leaf, root facade, Stage 1 deletion and L0b migration manifest, 12th 7/7 `[strict_lint_ratchet]` lock, and Stage 3 Python surface expansions (`alfars.verify_audit_wal`, `alfars.reconcile_plan_fills`, `tasks.rs` governance/ops repairs, and the pure-Python reference oracle).

Companion specification:
- [factor-decision-and-reconcile.md](factor-decision-and-reconcile.md) — Stage 2 vertically absorbed `factor_decision` (from `crates/alfars-warehouse/src/audit.rs`) and `recon` (from `crates/alfars-lab/src/{scheduler.rs, records.rs}`), plus `Future Extensions (Do Not Implement Yet)`.

## Compliance Baseline

- **Strict Acyclic 9-Module Core DAG (`0` Cycles, `0` `legacy/`)**:
  - Pure leaves (`0` internal deps): `error`, `exchange`.
  - Internal edges: `event` → `error`; `wal_log` → `event`; `state` → `{error, event, wal_log}`; `query` → `{event, state}`; `engine` → `{error, event, state, query, wal_log}`; `factor_decision` → `error`; `recon` → `error`.
  - Peer orthogonality: `exchange ⊥ {error, event, wal_log, state, query, engine, factor_decision, recon}` and `factor_decision ⊥ recon ⊥ {event, wal_log, state, query, engine}`.
- **Minimal `4 prod / 1 dev` Manifest & Zero Legacy Allowlists**:
  - Production dependencies (`4`): `alfars-core`, `alfars-contracts`, clean core `alfars-persistence` (`WalStore`, `CheckpointStore`, `Checkpoint`, `PersistenceError`, `PersistenceStore` — **zero `alfars_persistence::legacy::*`**), `serde`.
  - Dev dependency (`1`): `tempfile`.
  - Removed production dependencies (`4`): `chrono`, `uuid`, `sha2`, `serde_json`.
  - Zero `std::fs` calls inside `crates/alfars-audit/src/`; zero L2 dependencies; zero sibling L3 dependencies; zero `alfars-data` dependencies; zero `alfars_audit::legacy` module; zero consumed legacy allowlists in `tools/policy.toml`.
- **Caller-First Public Surface**: Every `pub` type, enum variant, constant, trait, and method specified below cites concrete production callers (`crate/file:line`) targeted across ADR-017 Stages 1–3. All zero-caller B5 scaffolds, variants, and methods are deleted directly in Stage 1 (§8.2).
- **Safety & Lint Ratchet**: `#![forbid(unsafe_code)]`, locked as the **12th / 21** crate (and **1st L3 crate**) in `tools/policy.toml [strict_lint_ratchet]` (7/7 required lints), zero bare `#[allow(...)]`, `0` `mod.rs`, `0` `#[path]`, and `0` `pub use *`.

---

## 1. `error` — Native Zero-Internal-Dependency Error Leaf

`error` (`crates/alfars-audit/src/error.rs`) owns `AuditError` with **zero internal module dependencies** (depends strictly on `std::fmt`, `std::error::Error`, and L0b `alfars_contracts::domain_ids::audit::AuditIdError`).

### 1.1 Public Contract

```rust
use std::fmt;

use alfars_contracts::domain_ids::audit::AuditIdError;

/// Native error domain for L3 `alfars-audit`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuditError {
    /// Append attempted while `SignerHandle` is disabled (fail-closed).
    UnsignedEvent,
    /// Domain invariant, payload schema, digest, transition, or reconciliation check failed.
    ValidationFailed,
    /// Underlying durable storage (`AuditWalLog` / L1 `WalStore`) is unavailable, busy,
    /// read-only, corrupt, or failed an I/O durability operation.
    StorageUnavailable(String),
    /// Internal invariant failure (e.g. poisoned mutex, counter overflow, allocation/codec fault).
    Internal(String),
}

impl fmt::Display for AuditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsignedEvent => write!(f, "unsigned event rejected"),
            Self::ValidationFailed => write!(f, "audit validation failed"),
            Self::StorageUnavailable(msg) => write!(f, "audit storage unavailable: {msg}"),
            Self::Internal(msg) => write!(f, "internal audit error: {msg}"),
        }
    }
}

impl std::error::Error for AuditError {}

impl From<AuditIdError> for AuditError {
    fn from(_: AuditIdError) -> Self {
        Self::ValidationFailed
    }
}
```

### 1.2 Pruned Dead Variant & Caller-First Audit

- **Pruned in Stage 1**: `AuditError::QueryDegraded` (`0` callers workspace-wide; query degradation is reported non-fatally through `AuditResult::degraded: Option<String>`).
- **Upgraded in Stage 1**: `AuditError::StorageUnavailable` (`0` baseline external callers) gains a diagnostic `String` payload (`StorageUnavailable(String)`) so WAL-backed `AuditEngine` operations surface physical L1 persistence diagnostics without losing failure context.

| `pub` Symbol | Concrete Producers | Concrete External / Cross-File Callers |
|---|---|---|
| `AuditError::UnsignedEvent` | `state.rs` (`AuditState::append_inner`) | `crates/alfars-warehouse/src/promotion.rs:177` (maps to `ClosureError::UnsignedPromotion`), `crates/alfars-audit/tests/public_api_contract.rs` |
| `AuditError::ValidationFailed` | `event.rs` (`validate_actor`, `validate_payload`), `engine.rs` (`record_artifact_promotion`, `map_wal_error`), `factor_decision.rs` (`issue`/`validate`/`decode_canonical`/`replay_*`), `recon.rs` (`reconcile_plan_fills`), `From<AuditIdError>` | `crates/alfars-warehouse/src/promotion.rs:180`, `crates/alfars-lab/src/{factor_warehouse.rs:1176,2961, scheduler.rs:4779}`, `crates/alfars-mine/src/lib.rs:480`, `crates/alfars-py/src/audit.rs` (Stage 3 `reconcile_plan_fills` → `PyValueError`) |
| `AuditError::StorageUnavailable(String)` | `state.rs` / `engine.rs` (`map_wal_error` for `AuditWalError::Persistence` / WAL open & append failures) | `crates/alfars-py/src/audit.rs` (Stage 3 `verify_audit_wal` → `FileNotFoundError` / `AlfarsError`), `crates/alfars-audit/tests/wal_audit_durability.rs` |
| `AuditError::Internal(String)` | `state.rs` (`lock_state`, counter overflow), `engine.rs` (`map_wal_error` for `AuditWalError::Codec`), `factor_decision.rs` (`encode_canonical`/`decode_canonical`/allocation) | `crates/alfars-lab/src/{lib.rs:1020,1044, factor_warehouse.rs:1731,1755}`, `crates/alfars-distributed/src/research.rs:2242`, `crates/alfars-py/src/audit.rs` |
| `From<AuditIdError>` | `error.rs` | `crates/alfars-audit/src/factor_decision.rs` (`DecisionEventId::parse(...)?` in `computed_id`) |

---

## 2. `event` — Signed Audit Event, Structured Payload & Sink Surface

`event` (`crates/alfars-audit/src/event.rs`) depends strictly on `crate::error`, L0a `alfars_core::{codec::json::{JsonLimits, parse_json_bounded}, time::Timestamp}`, L0b `alfars_contracts::governance::artifact_closure::PromotionBinding`, and `serde`. It carries **zero** `alfars_contracts::domain_ids::distributed::*` imports and **zero** `alfars_persistence::legacy::research_transfer` imports.

### 2.1 Public Types, Trait & Internal Validators

```rust
use alfars_contracts::governance::artifact_closure::PromotionBinding;
use alfars_core::codec::json::{JsonLimits, parse_json_bounded};
use alfars_core::time::Timestamp;
use serde::{Deserialize, Serialize};

use crate::error::AuditError;

/// Internal cap on `AuditPayload::Structured::schema` byte length.
const MAX_STRUCTURED_SCHEMA_BYTES: usize = 256;
/// Internal cap on `AuditPayload::Structured::payload_json` byte length (1 MiB).
const MAX_STRUCTURED_PAYLOAD_BYTES: usize = 1024 * 1024;

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct EventId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SignatureId(pub u64);

/// Opaque signing capability handle controlling whether an [`crate::AuditEngine`]
/// signs appended events or rejects them fail-closed with [`AuditError::UnsignedEvent`].
#[derive(Debug, Clone)]
pub struct SignerHandle {
    enabled: bool,
}

impl SignerHandle {
    /// Creates an enabled signer handle.
    #[must_use]
    pub fn new() -> Self {
        Self { enabled: true }
    }

    /// Creates a disabled signer handle that causes all appends to fail closed with
    /// [`AuditError::UnsignedEvent`].
    #[must_use]
    pub fn disabled() -> Self {
        Self { enabled: false }
    }

    /// Crate-internal check used by `engine` during construction.
    #[must_use]
    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }
}

impl Default for SignerHandle {
    fn default() -> Self {
        Self::new()
    }
}

/// Authoritative L3 audit event categories (5 live variants; 11 dead B5 variants pruned).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuditEventKind {
    ParamChange,
    IncidentReview,
    DataConfigChange,
    ResearchCoordination,
    ArtifactPromotion,
}

/// Authoritative L3 audit event payloads (3 live variants; 8 dead variants pruned,
/// distributed `Research` payload relocated to `alfars-distributed`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AuditPayload {
    /// Free-form operational/ritual event label (e.g. `"paper:run:..."`, `"release:..."`).
    Other(String),
    /// Immutable L0b closure promotion binding validated by `PromotionBinding::validate`.
    ArtifactPromotion(PromotionBinding),
    /// Domain-neutral structured JSON event carrying a versioned schema identifier
    /// and canonical bounded JSON text (e.g. distributed research coordination).
    Structured {
        schema: String,
        payload_json: String,
    },
}

/// Immutable signed entry in the append-only audit chain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignedAuditEvent {
    pub event_id: EventId,
    pub kind: AuditEventKind,
    pub at: Timestamp,
    pub actor: String,
    pub payload: AuditPayload,
    pub signature: SignatureId,
    pub prev: Option<EventId>,
}

/// Minimal fact-writing sink shared by module consumers (e.g. `alfars-lab::paper`).
pub trait AuditSink {
    fn append(
        &mut self,
        kind: &AuditEventKind,
        actor: &str,
        payload: &AuditPayload,
    ) -> Result<SignedAuditEvent, AuditError>;
}

/// Validate canonical non-empty UTF-8 actor identity (no leading/trailing whitespace, no NUL).
pub(crate) fn validate_actor(actor: &str) -> Result<(), AuditError>;

/// Validate payload domain invariants prior to signing or WAL serialization/deserialization.
pub(crate) fn validate_payload(payload: &AuditPayload) -> Result<(), AuditError>;
```

### 2.2 Validation Rules (`validate_actor` & `validate_payload`)

1. **`validate_actor(actor: &str) -> Result<(), AuditError>`**:
   - Rejects with `AuditError::ValidationFailed` if `actor.is_empty() || actor.trim() != actor || actor.contains('\0')`.
2. **`validate_payload(payload: &AuditPayload) -> Result<(), AuditError>`**:
   - `AuditPayload::Other(_)`: Always valid at the event layer (note: WAL frame byte caps still apply in `wal_log`).
   - `AuditPayload::ArtifactPromotion(binding)`: Calls `binding.validate().map_err(|_| AuditError::ValidationFailed)?`.
   - `AuditPayload::Structured { schema, payload_json }`:
     - **`schema` rules**: MUST satisfy `!schema.is_empty()`, `schema.trim() == schema`, `schema.len() <= MAX_STRUCTURED_SCHEMA_BYTES` (`256`), `!schema.contains('\0')`, and `!schema.chars().any(char::is_control)`. Else `Err(AuditError::ValidationFailed)`.
     - **`payload_json` rules**: MUST satisfy `!payload_json.is_empty()`, `payload_json.trim() == payload_json`, `payload_json.len() <= MAX_STRUCTURED_PAYLOAD_BYTES` (`1 MiB`), and parse cleanly under L0a `parse_json_bounded(payload_json.as_bytes(), JsonLimits::new(MAX_STRUCTURED_PAYLOAD_BYTES, JsonLimits::DEFAULT_MAX_DEPTH))` (enforcing valid UTF-8 JSON syntax, nesting depth `<= 64`, byte size `<= 1 MiB`, and strict duplicate-key rejection with zero `serde_json` dependency in `alfars-audit`). Else `Err(AuditError::ValidationFailed)`.
3. **Pruned Trait Default Methods**: `AuditSink::record_decision_fact` (`0` external callers; `DecisionFact` variant deleted) and `AuditSink::record_artifact_promotion` (`0` external callers through the trait; callers invoke `AuditEngine::record_artifact_promotion` directly) are deleted in Stage 1.

### 2.3 Stage 1 Relocation of Distributed Coordination Audit to `alfars-distributed`

To exit `tools/policy.toml [architecture.legacy_quarantine]."alfars_persistence::legacy::research_transfer"` and drop `alfars_contracts::domain_ids::distributed::*` from `alfars-audit`, Stage 1 moves `ResearchCoordinationAudit`, `ResearchCoordinationAuditKind`, and `replay_research_coordination` (`125` LOC from `crates/alfars-audit/src/event.rs:73–108, 173–273`) verbatim into `crates/alfars-distributed/src/coordination_audit.rs`:

- **Schema Identifier**: `pub const RESEARCH_COORDINATION_AUDIT_SCHEMA: &str = "alfars.distributed.research_coordination.v1";`
- **Write Path (`crates/alfars-distributed/src/research.rs:2207`, `append_research_audit`)**:
  1. Constructs `ResearchCoordinationAudit` identically (sorted/deduplicated `owner_ids`, `format_version: 1`, etc.).
  2. Encodes via L0a `alfars_core::codec::canonical_json::canonical_json_to_vec_bounded(&payload, 1024 * 1024)` into UTF-8 `payload_json: String`.
  3. Appends to `lab.audit_engine_mut().append(&AuditEventKind::ResearchCoordination, "distributed-coordinator", &AuditPayload::Structured { schema: RESEARCH_COORDINATION_AUDIT_SCHEMA.to_string(), payload_json })`.
- **Replay Path (`crates/alfars-distributed/src/coordination_audit.rs::replay_research_coordination`)**:
  - Signature unchanged: `pub fn replay_research_coordination(events: &[SignedAuditEvent]) -> Result<Vec<ResearchCoordinationAudit>, AuditError>`.
  - Enforces contiguous `prev` / unique `event_id` chain linkage across all `events`.
  - Matches `(AuditEventKind::ResearchCoordination, AuditPayload::Structured { schema, payload_json })` with `schema == RESEARCH_COORDINATION_AUDIT_SCHEMA`, decodes via L0a `deserialize_json_bounded` + exact canonical-byte round-trip, and enforces all 16 `ResearchCoordinationAuditKind` exact-shape and uniqueness invariants.
  - Fails closed with `AuditError::ValidationFailed` on any mismatched `ResearchCoordination` event carrying a non-matching schema or payload variant, or any `Structured` payload carrying `RESEARCH_COORDINATION_AUDIT_SCHEMA` under a non-`ResearchCoordination` event kind.

### 2.4 Caller-First Audit (`event`)

| `pub` Symbol | Concrete Production Callers (`crate/file:line`) |
|---|---|
| `EventId` | `SignedAuditEvent::{event_id, prev}`, `wal_log.rs:149,156`, `state.rs`, `engine.rs` (`verify_artifact_promotion`), `crates/alfars-distributed/src/coordination_audit.rs` |
| `SignatureId` | `SignedAuditEvent::signature`, `state.rs`, `engine.rs` (`verify_artifact_promotion`) |
| `SignerHandle`, `SignerHandle::new` | `crates/alfars-py/src/lab.rs:252,458,545`, `crates/alfars-server/src/main.rs:194`, `crates/alfars-distributed/src/coordinator.rs:52`, `crates/alfars-lab/src/*` (`20+` call sites) |
| `SignerHandle::disabled` | `crates/alfars-py/src/audit.rs` (Stage 3 read-only `verify_audit_wal`), `crates/alfars-warehouse/tests/promotion_and_isolation.rs:108`, `crates/alfars-audit/tests/wal_audit_durability.rs` |
| `AuditEventKind::ParamChange` | `crates/alfars-lab/src/{lib.rs:1238,1246,2177,2206,3063,3427+, paper.rs:275,294, portfolio_run.rs:1403, local_mine_named_economics.rs:309,317}` |
| `AuditEventKind::IncidentReview` | `crates/alfars-lab/src/{lib.rs:2104,2201,3401, package.rs:680}` |
| `AuditEventKind::DataConfigChange` | `crates/alfars-lab/src/scheduler.rs:4610`, `crates/alfars-lab/src/datasync_tests.rs:763` |
| `AuditEventKind::ResearchCoordination` | `crates/alfars-distributed/src/{research.rs:2237, coordination_audit.rs}` |
| `AuditEventKind::ArtifactPromotion` | `crates/alfars-audit/src/engine.rs` (`record_artifact_promotion`, `verify_artifact_promotion`), `crates/alfars-warehouse/tests/promotion_and_isolation.rs:393` |
| `AuditPayload::Other` | `crates/alfars-lab/src/{lib.rs:1018, paper.rs:277,296, scheduler.rs:4612, package.rs:689}` |
| `AuditPayload::ArtifactPromotion` | `crates/alfars-audit/src/{engine.rs, wal_log.rs:162, query.rs}` |
| `AuditPayload::Structured` | `crates/alfars-distributed/src/{research.rs:2235, coordination_audit.rs}`, `crates/alfars-audit/src/{event.rs, wal_log.rs, query.rs}` |
| `SignedAuditEvent` | `AuditEngine::{append, record_artifact_promotion}`, `AuditResult::events`, `AuditWalRecord::event`, `crates/alfars-warehouse/src/promotion.rs:173`, `crates/alfars-distributed/src/coordination_audit.rs` |
| `AuditSink`, `AuditSink::append` | `crates/alfars-audit/src/engine.rs` (`impl AuditSink for AuditSinkHandle`), `crates/alfars-lab/src/paper.rs:273,293` |

---

## 3. `wal_log` — Durable Hash-Chained Audit WAL Adapter

`wal_log` (`crates/alfars-audit/src/wal_log.rs`) depends strictly on `crate::event`, L0a `alfars_core::codec::{canonical_json::canonical_json_to_vec_bounded, json::{JsonLimits, deserialize_json_bounded}}`, clean core L1 `alfars_persistence::{PersistenceError, wal::{WalConfig, WalOffset, WalOpenMode, WalRecord, WalRecoveryReport, WalSeq, WalStats, WalStore, WalSyncPolicy}}`, and `serde`. It performs **zero `std::fs` operations** and **zero binary frame coding**.

### 3.1 Public Constants, Types & Pruned `AuditWalLog` Surface

```rust
use std::fmt;
use std::path::PathBuf;

use alfars_core::codec::json::JsonLimits;
use alfars_persistence::PersistenceError;
use alfars_persistence::wal::{
    WalConfig, WalOffset, WalOpenMode, WalRecoveryReport, WalSeq, WalStats, WalStore,
    WalSyncPolicy,
};

use crate::event::{EventId, SignedAuditEvent};

/// Wire format version for canonical JSON audit WAL envelopes.
pub const AUDIT_WAL_FORMAT_VERSION: u16 = 1;

/// Default maximum encoded byte size of a single audit WAL frame payload (1 MiB).
pub const DEFAULT_AUDIT_MAX_FRAME_BYTES: usize = 1024 * 1024;

/// Default maximum total WAL file size (64 MiB).
pub const DEFAULT_AUDIT_MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Default maximum JSON nesting depth enforced on audit frame decode (64).
pub const DEFAULT_AUDIT_MAX_JSON_DEPTH: usize = JsonLimits::DEFAULT_MAX_DEPTH;

/// Configuration for opening a physical [`AuditWalLog`] (or [`crate::AuditEngine::with_wal`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditWalConfig {
    /// Physical L1 WAL configuration (path, open/recovery mode, sync policy, bounds).
    pub wal: WalConfig,
    /// Maximum JSON nesting depth permitted when decoding audit envelopes (`>= 1`).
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
    /// 1 MiB max frame payload, 64 MiB max file size, depth 64).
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

/// Errors produced by [`AuditWalLog`], keeping L1 physical errors distinct from
/// L3 canonical codec and logical audit invariant failures.
#[derive(Debug, Clone, PartialEq)]
pub enum AuditWalError {
    Persistence(PersistenceError),
    Codec(String),
    AuditInvariant(String),
}
// Implements `fmt::Display`, `std::error::Error` (exposing `Persistence` as `source()`),
// and `From<PersistenceError>`.

/// One durably persisted, cryptographically hash-chained audit WAL record.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditWalRecord {
    pub seq: WalSeq,
    pub offset: WalOffset,
    pub prev_hash: [u8; 32],
    pub frame_hash: [u8; 32],
    pub event: SignedAuditEvent,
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
    /// Opens (or creates in RW mode) a physical audit WAL, delegates cryptographic chain
    /// verification & tail-recovery policy to L1 [`WalStore`], and validates logical
    /// audit event invariants across all committed frames.
    pub fn open(config: AuditWalConfig) -> Result<(Self, WalRecoveryReport), AuditWalError>;

    /// Crate-internal single-pass open + full logical replay (Stage 3, paired vertically
    /// with `AuditEngine::with_wal` and `alfars.verify_audit_wal`) so opening a WAL engine
    /// never scans the file twice.
    pub(crate) fn open_and_replay(
        config: AuditWalConfig,
    ) -> Result<(Self, WalRecoveryReport, Vec<AuditWalRecord>), AuditWalError>;

    /// Appends a pre-signed [`SignedAuditEvent`] to the durable WAL after verifying
    /// actor, payload invariants, `event_id` contiguity, and `prev` chain linkage.
    pub fn append_signed(
        &mut self,
        event: &SignedAuditEvent,
    ) -> Result<AuditWalRecord, AuditWalError>;

    /// Replays every committed audit event from genesis (`WalSeq(0)`), verifying both
    /// L1 cryptographic framing and L3 logical chain invariants.
    pub fn replay_all(&self) -> Result<Vec<AuditWalRecord>, AuditWalError>;

    /// Re-verifies the entire physical SHA-256 WAL hash chain (fail-closed) AND all
    /// logical audit chain invariants.
    pub fn verify_chain(&self) -> Result<WalRecoveryReport, AuditWalError>;

    /// Returns current physical WAL telemetry (`frame_count`, `file_bytes`, `next_seq`, `head_hash`).
    #[must_use]
    pub fn stats(&self) -> WalStats;

    /// Crate-internal next expected `EventId` (Stage 3, paired vertically with
    /// `AuditEngine::with_wal` to seed `AuditState.next_event`).
    #[must_use]
    pub(crate) const fn next_event_id(&self) -> EventId;
}
```

### 3.2 Complete Audit of Existing `wal_log.rs` `pub` Methods (Caller-First Disposition)

Every existing `pub` symbol in baseline `crates/alfars-audit/src/wal_log.rs` (`457` LOC) was audited for concrete production callers across ADR-017 Stages 1–3:

| Existing `wal_log.rs` `pub` Item | ADR-017 Disposition | Concrete Production Callers (Stages 1–3) | Rationale |
|---|---|---|---|
| `AUDIT_WAL_FORMAT_VERSION` | **Stay `pub`** (root re-export) | `wal_log.rs` (`encode_event`, `decode_frame`), `crates/alfars-py/src/audit.rs` (`verify_audit_wal` `format_version` field) | Public wire-version constant of the WAL envelope |
| `DEFAULT_AUDIT_MAX_FRAME_BYTES` | **Stay `pub`** (root re-export) | `wal_log.rs` (`AuditWalConfig::for_path`), `crates/alfars-py/src/audit.rs` (`verify_audit_wal` default bound) | Public frame payload cap constant (`1 MiB`) |
| `DEFAULT_AUDIT_MAX_FILE_BYTES` | **Stay `pub`** (root re-export) | `wal_log.rs` (`AuditWalConfig::for_path`), `crates/alfars-py/src/audit.rs` (`verify_audit_wal` default bound) | Public file size cap constant (`64 MiB`) |
| `DEFAULT_AUDIT_MAX_JSON_DEPTH` | **Stay `pub`** (root re-export) | `wal_log.rs` (`AuditWalConfig::{new, for_path}`), `crates/alfars-py/src/audit.rs` (`verify_audit_wal` default bound) | Public JSON depth cap constant (`64`) |
| `AuditWalConfig::new` | **Stay `pub`** | `crates/alfars-py/src/audit.rs` (`verify_audit_wal` with custom caps), callers constructing custom `WalConfig` for `AuditEngine::with_wal` | Minimal `const fn` wrapper around L1 `WalConfig` |
| `AuditWalConfig::for_path` | **Stay `pub`** | `crates/alfars-py/src/audit.rs` (`verify_audit_wal` default path), `tests/wal_audit_durability.rs` | Standard secure `EveryWrite` / `0o600` config constructor |
| `AuditWalError` | **Stay `pub`** (root re-export) | `state.rs` / `engine.rs` (Stage 3 `map_wal_error`), `tests/wal_audit_durability.rs` | Distinct L1 persistence vs L3 codec/invariant error enum |
| `AuditWalRecord` | **Stay `pub`** (root re-export) | `engine.rs` (Stage 3 `with_wal` replays `Vec<AuditWalRecord>`), `state.rs` (Stage 3 `append_signed`), `tests/wal_audit_durability.rs` | Verified hash-chained audit WAL record carrier |
| `AuditWalLog::open` | **Stay `pub`** | `tests/wal_audit_durability.rs`, forensic read-only WAL inspection (Stage 3 delegates to `open_and_replay`) | Public standalone open contract (ADR-009 Stage 3b) |
| `AuditWalLog::append_signed` | **Stay `pub`** | `state.rs` (Stage 3 `AuditState::append_inner`), `tests/wal_audit_durability.rs` | Durable single-event write-ahead append |
| `AuditWalLog::replay_all` | **Stay `pub`** | `tests/wal_audit_durability.rs`, forensic read-only replay over `AuditWalLog` | Full genesis-to-tip verified replay |
| `AuditWalLog::verify_chain` | **Stay `pub`** | `engine.rs` (Stage 3 `AuditEngine::verify_wal_chain` → `alfars.verify_audit_wal`), `tests/wal_audit_durability.rs` | Full strict L1 SHA-256 + L3 logical chain verification |
| `AuditWalLog::stats` | **Stay `pub`** | `engine.rs` (Stage 3 `AuditEngine::wal_stats` → `alfars.verify_audit_wal`), `tests/wal_audit_durability.rs` | Live WAL telemetry (`frame_count`, `file_bytes`, `next_seq`, `head_hash`) |
| `AuditWalLog::next_event_id` | **Stage 1: remove `pub`; Stage 3: `pub(crate)`** | `engine.rs` (Stage 3 `AuditEngine::with_wal` seeds `AuditState.next_event`) | Zero external production callers; strictly internal Stage 3 state handoff |
| `AuditWalLog::append_batch_signed` | **Prune in Stage 1 (delete)** | `0` production callers (`tests/wal_audit_durability.rs` updated to `append_signed` in Stage 1 and `AuditEngine::with_wal` in Stage 3) | Zero-caller batching API; moved to `Future Extensions` |
| `AuditWalLog::record_event` | **Prune in Stage 1 (delete)** | `0` production callers (`tests/wal_audit_durability.rs` updated to `AuditEngine::new` + `append_signed` in Stage 1 and `AuditEngine::with_wal` + `append` in Stage 3) | Duplicated `AuditEngine` signing and collapsed `UnsignedEvent` into stringified `AuditInvariant`; superseded by `AuditEngine::with_wal` |
| `AuditWalLog::replay` (offset/slice) | **Prune in Stage 1 (delete)** | `0` production callers (`tests/wal_audit_durability.rs` uses `replay_all` / `AuditEngine::query`) | Zero-caller paginated cursor API; moved to `Future Extensions` |
| `AuditWalLog::sync` | **Prune in Stage 1 (delete)** | `0` callers workspace-wide (not even in tests) | Zero-caller `ExplicitSync` flush hook; moved to `Future Extensions` |
| `AuditWalLog::last_event_id` | **Prune in Stage 1 (delete)** | `0` callers workspace-wide (not even in tests) | Zero-caller getter; `AuditState` reads `events.last()` directly |

### 3.3 Envelope Wire Format & Logical Invariants

- **Private Envelope Struct**:
  ```rust
  #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
  #[serde(deny_unknown_fields)]
  struct AuditWalEnvelope {
      format_version: u16,
      event: SignedAuditEvent,
  }
  ```
- **Logical Invariant Checks (`validate_event_invariants`)** enforced on every `append_signed`, `open`/`open_and_replay`, `replay_all`, and `verify_chain`:
  1. `envelope.format_version == AUDIT_WAL_FORMAT_VERSION` (`1`) — else `AuditWalError::AuditInvariant`.
  2. `event::validate_actor(&event.actor)` — else `AuditWalError::AuditInvariant`.
  3. `event.event_id == EventId(expected_seq)` — else `AuditWalError::AuditInvariant`.
  4. `event.prev == expected_prev` (`None` at seq `0`, `Some(EventId(seq - 1))` for `seq >= 1`) — else `AuditWalError::AuditInvariant`.
  5. `event::validate_payload(&event.payload)` — validates `PromotionBinding::validate()` for `ArtifactPromotion` AND non-empty canonical `schema` + bounded valid JSON for `Structured` — else `AuditWalError::AuditInvariant`.
- **Fail-Closed Decode & Encode**:
  - Encode via L0a `canonical_json_to_vec_bounded(&envelope, max_frame_payload_bytes)` (rejects oversized envelopes before allocation).
  - Decode via L0a `deserialize_json_bounded(&record.payload, JsonLimits::new(max_frame_payload_bytes, max_json_depth))` (enforces byte cap, nesting depth, and duplicate-key rejection).

---

## 4. `state` — Encapsulated Append-Only State, Retention & UTC `covers` (`DEBT-044` Fix)

`state` (`crates/alfars-audit/src/state.rs`) depends strictly on `crate::{error, event, wal_log}`, L0a `alfars_core::time::{DateRange, Duration, MarketTz, Timestamp}`, and `std::{collections::HashMap, sync::{Mutex, MutexGuard}}`. It replaces `crates/alfars-audit/src/archive.rs` and eliminates the `lib.rs` 5-node SCC and bare `#[allow(dead_code)]`.

### 4.1 Public Retention Types (Re-Exported at Crate Root)

```rust
use alfars_core::time::Duration;

/// Retention disposition attached to an archived audit slice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetentionPolicy {
    pub kind: RetentionKind,
    pub duration: Duration,
    pub backup_required: bool,
}

/// Retention mode (pruned `Ttl` and `Regulatory` had 0 external callers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetentionKind {
    Permanent,
}
```

- **Concrete External Caller**: `crates/alfars-lab/src/lib.rs:1037–1043` (`AlfarsLab::append_and_archive` constructs `RetentionPolicy { kind: RetentionKind::Permanent, duration: Duration::from_micros(0), backup_required: false }` and calls `self.audit.archive(&range, &policy)`).
- **Pruned from Retired `archive.rs`**: `RetentionKind::Ttl`, `RetentionKind::Regulatory`, `ArchiveResult`, `IntegrityReport`, and redundant `pub use alfars_contracts::domain_ids::audit::ArchiveId`.

### 4.2 Crate-Internal Encapsulated State & Lock Helpers (`pub(crate)`)

```rust
pub(crate) struct AuditState {
    pub(crate) events: Vec<SignedAuditEvent>,
    pub(crate) next_event: u64,
    pub(crate) next_archive: u64,
    pub(crate) now: u64,
    pub(crate) signer_enabled: bool,
    pub(crate) index_degraded: bool,
    pub(crate) archives: HashMap<u64, (DateRange, RetentionPolicy, Vec<SignedAuditEvent>)>,
    /// Stage 3 optional WAL handle paired vertically with `AuditEngine::with_wal`.
    pub(crate) wal: Option<AuditWalLog>,
}

impl AuditState {
    pub(crate) fn new(signer_enabled: bool, seed: u64) -> Self;
    /// Stage 3 constructor hydrating `AuditState` from an open `AuditWalLog`.
    pub(crate) fn from_wal(
        signer_enabled: bool,
        seed: u64,
        events: Vec<SignedAuditEvent>,
        next_event: u64,
        wal: AuditWalLog,
    ) -> Self;
    pub(crate) fn append_inner(
        &mut self,
        kind: &AuditEventKind,
        actor: &str,
        payload: &AuditPayload,
    ) -> Result<SignedAuditEvent, AuditError>;
}

/// Fail-closed mutex lock for mutating & strict-verification paths.
pub(crate) fn lock_state(state: &Mutex<AuditState>) -> Result<MutexGuard<'_, AuditState>, AuditError>;

/// Poison-recovering lock strictly for read-only audit queries; caller MUST surface
/// `lock_poisoned == true` via `AuditResult::degraded` (zero silent discard).
pub(crate) fn lock_state_recover(state: &Mutex<AuditState>) -> (MutexGuard<'_, AuditState>, bool);

/// Translate `AuditWalError` to `AuditError` preserving diagnostic detail (Stage 3).
pub(crate) fn map_wal_error(err: AuditWalError) -> AuditError;

/// Authoritative UTC civil-date range membership predicate (fixes `DEBT-044`).
#[must_use]
pub(crate) fn covers(period: &DateRange, at: Timestamp) -> bool;
```

### 4.3 Write-Ahead Atomicity Invariant in `AuditState::append_inner`

`append_inner` MUST execute in strict write-ahead order so a rejected validation, disabled signer, overflow, or failed WAL write leaves **zero partial or phantom state**:
1. Check `self.signer_enabled`; if `false` → `return Err(AuditError::UnsignedEvent)`.
2. Call `event::validate_actor(actor)?` and `event::validate_payload(payload)?`.
3. Compute candidate `event_id = EventId(self.next_event)`, `signature = SignatureId(self.next_event)`, `next_event = self.next_event.checked_add(1)` (else `AuditError::Internal`), `next_now = self.now.checked_add(1)` (else `AuditError::Internal`), `prev = self.events.last().map(|e| e.event_id)`, and construct `SignedAuditEvent`.
4. **If `self.wal` is `Some(wal)` (Stage 3 WAL-backed engine)**: call `wal.append_signed(&event).map_err(map_wal_error)?` **BEFORE** mutating `self.next_event`, `self.now`, or `self.events`.
5. Commit `self.next_event = next_event`, `self.now = next_now`, `self.events.push(event.clone())`, and return `Ok(event)`.

### 4.4 `covers(period, at)` UTC Semantics (`DEBT-044` Fix)

Baseline `covers(period, at)` (`src/lib.rs:344`) compared microsecond `Timestamp.0` directly against `u64::from(period.start().days())`, misclassifying all real UTC timestamps (for example causing `AlfarsLab::append_and_archive` at `crates/alfars-lab/src/lib.rs:1032–1043` to archive zero events for real UTC clocks).

Target implementation:
```rust
#[must_use]
pub(crate) fn covers(period: &DateRange, at: Timestamp) -> bool {
    let Ok(day) = at.date_in(MarketTz::Utc) else {
        return false;
    };
    day >= period.start() && day <= period.end()
}
```

| Input `at` (`Timestamp` UTC micros) | `period` (`[start, end]`) | Expected `covers(period, at)` | Rationale |
|---|---|---|---|
| `2024-01-15T00:00:00.000000Z` | `[2024-01-15, 2024-01-15]` | `true` | Inclusive UTC start-of-day boundary |
| `2024-01-15T23:59:59.999999Z` | `[2024-01-15, 2024-01-15]` | `true` | Inclusive UTC end-of-day boundary (1 µs before midnight) |
| `2024-01-14T23:59:59.999999Z` | `[2024-01-15, 2024-01-15]` | `false` | 1 µs before `period.start()` UTC day |
| `2024-01-16T00:00:00.000000Z` | `[2024-01-15, 2024-01-15]` | `false` | Exact midnight entering day after `period.end()` |
| `Timestamp(0)` (`1970-01-01T00:00:00Z`) | `[1970-01-01, 1970-01-01]` | `true` | Epoch genesis projects to `Date(0)` (`1970-01-01`) |
| `Timestamp(u64::MAX)` (overflows `i64` micros) | Any `DateRange` | `false` | Fail-closed when `date_in(MarketTz::Utc)` returns `Err` |

### 4.5 WAL Error Mapping Truth Table (`map_wal_error`)

| `AuditWalError` Variant | Mapped `AuditError` Variant | Semantics |
|---|---|---|
| `AuditWalError::Persistence(err)` | `AuditError::StorageUnavailable(err.to_string())` | Preserves L1 `PersistenceError` text (`entry not found`, `Busy`, `WalCorruption`, `ReadOnlyViolation`, `Io`, `LimitExceeded`) |
| `AuditWalError::Codec(msg)` | `AuditError::Internal(format!("audit WAL codec error: {msg}"))` | Canonical JSON encode/decode or allocation failure |
| `AuditWalError::AuditInvariant(_)` | `AuditError::ValidationFailed` | Logical chain discontinuity, invalid envelope version, or invalid event payload |

---

## 5. `query` — Read-Only Audit Query Surface

`query` (`crates/alfars-audit/src/query.rs`) depends strictly on `crate::{event, state}`, L0a `alfars_core::time::{DateRange, Timestamp}`, L0b `alfars_contracts::domain_ids::audit::ArchiveId`, and `std::sync::{Arc, Mutex}`. All `super::` back-edges into `lib.rs` are eliminated.

### 5.1 Public Types & Crate-Internal Executor

```rust
use std::sync::{Arc, Mutex};

use alfars_contracts::domain_ids::audit::ArchiveId;
use alfars_core::time::{DateRange, Timestamp};

use crate::event::{AuditEventKind, AuditPayload, SignedAuditEvent};
use crate::state::{AuditState, covers, lock_state_recover};

/// Read-only filter over live or archived signed audit events.
///
/// Pruned dead `consumer: Option<String>` field (zero external callers). Uses standard
/// `#[derive(Default)]` rather than bespoke `all()` / `for_period()` constructors so
/// Stage 1 introduces zero extra `pub fn` items: callers write `AuditQuery::default()`
/// or `AuditQuery { period: Some(range), ..AuditQuery::default() }`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AuditQuery {
    pub period: Option<DateRange>,
    pub kinds: Vec<AuditEventKind>,
    pub actor: Option<String>,
    pub subject: Option<String>,
    pub archive_id: Option<ArchiveId>,
    pub limit: Option<usize>,
}

/// Read-only query result carrying real logical clock timestamp `query_at` and explicit
/// degradation reporting (pruned dead `consumer_progress: Option<ConsumerProgress>`).
#[derive(Debug, Clone, PartialEq)]
pub struct AuditResult {
    pub events: Vec<SignedAuditEvent>,
    /// Total matching events prior to applying `AuditQuery::limit`.
    pub total: usize,
    /// Engine's current/latest logical clock timestamp (`Timestamp(st.now.max(1))` —
    /// guaranteed unconditionally non-zero `>= 1`, even on an empty engine seeded at
    /// `Timestamp(0)`).
    pub query_at: Timestamp,
    /// Explicit degradation notice whenever `index_degraded` or a recovered poisoned lock
    /// occurred; `None` under healthy operation.
    pub degraded: Option<String>,
}

/// Crate-internal query executor invoked exclusively by `AuditEngine::query`.
pub(crate) fn run_query(state: &Arc<Mutex<AuditState>>, query: &AuditQuery) -> AuditResult;
```

### 5.2 Filtering, `query_at` & Subject Matching Contract

1. **Source selection**: `query.archive_id = Some(id)` reads `st.archives.get(&id.0)` (empty slice if unknown `ArchiveId`); `None` reads `st.events`.
2. **Filter conjunction** (order-preserving over `source`):
   - `kinds`: if non-empty, keep iff `query.kinds.contains(&e.kind)`.
   - `actor`: if `Some(actor)`, keep iff `&e.actor == actor`.
   - `period`: if `Some(period)`, keep iff `state::covers(period, e.at)` (UTC civil-date match, `DEBT-044` fixed).
   - `subject`: if `Some(subject)`, keep iff `payload_subject(&e.payload).contains(subject) || e.actor.contains(subject)`.
3. **`payload_subject` across the 3 live `AuditPayload` variants**:
   - `AuditPayload::Other(s)` → `s.clone()`
   - `AuditPayload::ArtifactPromotion(b)` → `format!("artifact-promotion {} {} {}->{}", b.kind.as_str(), b.closure_id, b.source_namespace, b.target_namespace)`
   - `AuditPayload::Structured { schema, payload_json }` → `format!("{schema} {payload_json}")`
4. **`total` & `limit`**: `total = filtered.len()` BEFORE applying `if let Some(limit) = query.limit { filtered.truncate(limit); }`.
5. **`query_at` fix**: Records `query_at = Timestamp(st.now.max(1))` captured under the same state lock snapshot as `source` (fixing baseline `src/query.rs:101` hardcoded `Timestamp(0)` and aligning with Algorithm §3.3). Guarantees `query_at >= Timestamp(1)` unconditionally (even on an empty engine seeded at `Timestamp(0)`) and `query_at >= e.at` for every event `e` in `events`.
6. **Explicit degradation**: `lock_state_recover` returns `(st, lock_poisoned)`. `degraded` MUST NEVER silently swallow `lock_poisoned`:
   - `(true, true)` → `Some("index lag detected and audit state lock poisoned; results recovered")`
   - `(true, false)` → `Some("index lag detected; results not silently lost")`
   - `(false, true)` → `Some("audit state lock poisoned; results recovered")`
   - `(false, false)` → `None`

### 5.3 Caller-First Audit (`query`)

| `pub` Symbol | Concrete Production Callers (`crate/file:line`) |
|---|---|
| `AuditQuery` (`Default`) | `engine.rs` (`AuditEngine::query`), `crates/alfars-lab/src/scheduler.rs:7093` (`AuditQuery { period: Some(range), ..AuditQuery::default() }`), `crates/alfars-warehouse/src/promotion.rs:57`, `crates/alfars-distributed/src/research.rs:6517` (`AuditQuery::default()`), `crates/alfars-lab/src/{lib.rs:4798,4822, package.rs:678, paper.rs:580,615, datasync_tests.rs:761}`, `crates/alfars-warehouse/tests/promotion_and_isolation.rs:391`, `crates/alfars-py/src/audit.rs` (Stage 3 `verify_audit_wal`) |
| `AuditResult` | `AuditEngine::query` return type; inspected by `crates/alfars-lab/src/{scheduler.rs:7093, lib.rs:4807,4832, package.rs:687, paper.rs:589,624}`, `crates/alfars-warehouse/tests/promotion_and_isolation.rs:400`, `crates/alfars-py/src/audit.rs` (Stage 3 `verify_audit_wal`) |

---

## 6. `engine` — Unified Signed Audit Engine & Sink Handle

`engine` (`crates/alfars-audit/src/engine.rs`) depends strictly on `crate::{error, event, query, state, wal_log}`, L0a `alfars_core::{ids::StorageHandle, time::{Clock, DateRange}}`, L0b `alfars_contracts::{domain_ids::audit::ArchiveId, governance::artifact_closure::{ArtifactClosure, ClosureError, PromotionBinding, PromotionReceipt}}`, clean core L1 `alfars_persistence::wal::{WalRecoveryReport, WalStats}`, and `std::sync::{Arc, Mutex}`.

### 6.1 Public Types & Methods

```rust
use std::sync::{Arc, Mutex};

use alfars_contracts::domain_ids::audit::ArchiveId;
use alfars_contracts::governance::artifact_closure::{
    ArtifactClosure, ClosureError, PromotionBinding, PromotionReceipt,
};
use alfars_core::ids::StorageHandle;
use alfars_core::time::{Clock, DateRange};
use alfars_persistence::wal::{WalRecoveryReport, WalStats};

use crate::error::AuditError;
use crate::event::{
    AuditEventKind, AuditPayload, AuditSink, EventId, SignatureId, SignedAuditEvent, SignerHandle,
};
use crate::query::{AuditQuery, AuditResult};
use crate::state::{AuditState, RetentionPolicy};
use crate::wal_log::AuditWalConfig;

/// Cloneable append-only sink handle sharing an [`AuditEngine`]'s encapsulated state.
pub struct AuditSinkHandle {
    state: Arc<Mutex<AuditState>>,
}

impl AuditSinkHandle {
    #[must_use]
    pub fn from_engine(engine: &AuditEngine) -> Self;
}

impl AuditSink for AuditSinkHandle {
    fn append(
        &mut self,
        kind: &AuditEventKind,
        actor: &str,
        payload: &AuditPayload,
    ) -> Result<SignedAuditEvent, AuditError>;
}

/// Authoritative L3 append-only signed audit engine supporting both pure in-memory
/// sessions ([`Self::new`]) and crash-recoverable WAL-backed durability ([`Self::with_wal`]).
pub struct AuditEngine {
    /// Encapsulated crate-internal state (closes `pub state` bypass hole).
    pub(crate) state: Arc<Mutex<AuditState>>,
}

impl AuditEngine {
    /// Creates an in-memory audit engine seeded from `clock.now()`.
    /// Preserves 100% compatibility with existing in-memory sessions.
    pub fn new(clock: &dyn Clock, signer: SignerHandle, _storage: StorageHandle) -> Self;

    /// Opens a WAL-backed durable audit engine over L1 `WalStore` (closing the ADR-009
    /// Stage 3b handoff gap).
    ///
    /// **Stage 3 vertical slice**: Added in the same Stage 3 commit as its production caller
    /// `crates/alfars-py/src/audit.rs` (`alfars.verify_audit_wal`) and the `AuditEngine::with_wal`
    /// upgrade of `tests/wal_audit_durability.rs`, ensuring Stage 1 introduces zero
    /// supply-side-only `pub` methods under Tier-3b `diff-guard`.
    ///
    /// Replays all existing committed WAL records into memory in a single linear pass,
    /// advances the monotonic logical clock seed to `max(clock.now().0, max_replayed_at)`,
    /// and attaches the open `AuditWalLog` so every subsequent `append` /
    /// `record_artifact_promotion` persists durably BEFORE mutating in-memory state
    /// (fail-closed on any WAL error).
    pub fn with_wal(
        clock: &dyn Clock,
        signer: SignerHandle,
        wal_config: AuditWalConfig,
    ) -> Result<(Self, WalRecoveryReport), AuditError>;

    /// Sign and append an immutable audit event (fail-closed on disabled signer, invalid
    /// actor/payload, poisoned state lock, or WAL write error).
    pub fn append(
        &mut self,
        kind: &AuditEventKind,
        actor: &str,
        payload: &AuditPayload,
    ) -> Result<SignedAuditEvent, AuditError>;

    /// Validate `binding`, sign, and append an [`AuditEventKind::ArtifactPromotion`] event.
    /// Fails closed with [`AuditError::ValidationFailed`] on invalid binding and
    /// [`AuditError::UnsignedEvent`] when the signer is disabled.
    pub fn record_artifact_promotion(
        &mut self,
        actor: &str,
        binding: &PromotionBinding,
    ) -> Result<SignedAuditEvent, AuditError>;

    /// Verify that `self` contains a signed [`AuditEventKind::ArtifactPromotion`] event
    /// whose event ID, signature, timestamp, actor, and full `PromotionBinding` match
    /// `(receipt, closure)` exactly.
    ///
    /// Vertically absorbed from `crates/alfars-warehouse/src/promotion.rs:52–107` in Stage 2.
    pub fn verify_artifact_promotion(
        &self,
        receipt: &PromotionReceipt,
        closure: &ArtifactClosure,
    ) -> Result<(), ClosureError>;

    /// Re-verify the attached WAL's physical SHA-256 hash chain and logical audit chain.
    /// (**Stage 3 vertical slice**, paired with `alfars.verify_audit_wal`.)
    /// Returns `Ok(None)` for in-memory engines created with [`Self::new`], `Ok(Some(report))`
    /// for intact WAL-backed engines, or `Err(AuditError)` fail-closed on corruption/poison.
    pub fn verify_wal_chain(&self) -> Result<Option<WalRecoveryReport>, AuditError>;

    /// Return live physical WAL telemetry (`Ok(None)` for in-memory engines,
    /// `Ok(Some(stats))` for WAL-backed engines, `Err(AuditError::Internal)` on lock poison).
    /// (**Stage 3 vertical slice**, paired with `alfars.verify_audit_wal`.)
    pub fn wal_stats(&self) -> Result<Option<WalStats>, AuditError>;

    /// Execute a read-only filtered query over live or archived events.
    #[must_use]
    pub fn query(&self, query: &AuditQuery) -> AuditResult;

    /// Snapshot all live events whose UTC civil date falls inside `period` (using fixed
    /// `state::covers`) under `policy` and return a monotonic L0b [`ArchiveId`].
    pub fn archive(
        &mut self,
        period: &DateRange,
        policy: &RetentionPolicy,
    ) -> Result<ArchiveId, AuditError>;
}
```

### 6.2 Behavioral Contracts & Stage 2 Promotion Verification Absorption

1. **Encapsulation Closure (`pub(crate) state`)**:
   - External crates can no longer lock or mutate `engine.state` directly.
   - Stage 1 migrates the sole external bypass at `crates/alfars-distributed/src/research.rs:6517` (`lab.audit_engine().state.lock().unwrap().events.clone()`) to `lab.audit_engine().query(&AuditQuery::default()).events`.
2. **In-Memory (Stage 1) vs. WAL-Backed Semantics (Stage 3 Vertical Slice)**:
   - `AuditEngine::new` (Stage 1+): Pure in-memory session; `wal = None`; `verify_wal_chain() == Ok(None)`; `wal_stats() == Ok(None)`.
   - `AuditEngine::{with_wal, verify_wal_chain, wal_stats}` land vertically in **Stage 3** alongside their production caller `crates/alfars-py/src/audit.rs` (`alfars.verify_audit_wal`) and the `AuditEngine::with_wal` test upgrades in `tests/wal_audit_durability.rs`, ensuring Stage 1 introduces zero unconsumed `pub` methods under Tier-3b `diff-guard`:
     - `with_wal` calls `AuditWalLog::open_and_replay(wal_config).map_err(map_wal_error)?`.
     - Computes `seed = clock.now().0.max(replayed.iter().map(|r| r.event.at.0).max().unwrap_or(0))`.
     - Populates `AuditState::from_wal(signer.enabled(), seed, events, wal.next_event_id().0, wal)`.
     - Subsequent calls to `AuditEngine::append`, `AuditEngine::record_artifact_promotion`, and `AuditSinkHandle::append` write to L1 `WalStore` BEFORE mutating in-memory `AuditState`. If the WAL was opened in `WalOpenMode::ReadOnlyStrict` or encounters `ENOSPC` / `LimitExceeded`, the call returns `Err(AuditError::StorageUnavailable(_))` and leaves `events`, `next_event`, and `now` unchanged.
3. **`AuditEngine::verify_artifact_promotion` (Stage 2 Absorption of `promotion.rs:52–107`)**:
   - Acquires fail-closed lock via `lock_state(&self.state).map_err(|e| ClosureError::AuditError(e.to_string()))?` (never accepts a poisoned lock for promotion admission).
   - Verifies all **6** exact checks from `crates/alfars-warehouse/src/promotion.rs:67–106`:
     1. Locate an event with `ev.event_id == EventId(receipt.audit_event_id)` and `ev.kind == AuditEventKind::ArtifactPromotion` — else `Err(ClosureError::AuditBindingMismatch(...))`.
     2. `ev.signature == SignatureId(receipt.audit_signature_id)` — else `Err(ClosureError::AuditBindingMismatch(...))`.
     3. `ev.at.0 == receipt.audit_timestamp && ev.actor == receipt.actor` — else `Err(ClosureError::AuditBindingMismatch(...))`.
     4. `let AuditPayload::ArtifactPromotion(binding) = &ev.payload` — else `Err(ClosureError::AuditBindingMismatch(...))`.
     5. All 6 binding fields match `(closure, receipt)`: `binding.closure_id == closure.id`, `binding.kind == closure.kind`, `binding.payload_sha256 == closure.payload_sha256`, `binding.source_namespace == closure.source_namespace`, `binding.target_namespace == receipt.target_namespace`, `binding.approval == receipt.approval` — else `Err(ClosureError::AuditBindingMismatch(...))`.
     6. Return `Ok(())`.
   - In Stage 2, `crates/alfars-warehouse/src/promotion.rs:52–107` (`fn verify_audit_binding`) is **deleted in place**, and lines `166` and `249` delegate directly to `audit.verify_artifact_promotion(&existing.receipt, &existing.closure)?` and `audit.verify_artifact_promotion(receipt, &bundle.closure)?`.
4. **Pruned Dead `AuditEngine` Methods (Deleted in Stage 1)**: `register_decision`, `register_override`, `register_compliance`, `open_recon`, `close_recon`, `record_ritual`, `record_decision_fact`, and `generate_report` (with `crates/alfars-lab/src/scheduler.rs:7093` switched from discarded `let _report = audit.generate_report(&range)` to `let _result = audit.query(&AuditQuery { period: Some(range), ..AuditQuery::default() })`, preserving exact `audit-report:<start>:<end>` artifact string).

### 6.3 Caller-First Audit (`engine`)

| `pub` Symbol | Stage | Concrete Production Callers (`crate/file:line`) |
|---|---|---|
| `AuditEngine`, `AuditEngine::new` | Stage 1 | `crates/alfars-py/src/lab.rs:252,458,545`, `crates/alfars-server/src/main.rs:194`, `crates/alfars-distributed/src/coordinator.rs:52`, `crates/alfars-lab/src/lib.rs:312,491,551,686,691` |
| `AuditEngine::with_wal` | **Stage 3** | `crates/alfars-py/src/audit.rs` (`alfars.verify_audit_wal`), `crates/alfars-audit/tests/wal_audit_durability.rs` (landed vertically in same Stage 3 commit; zero Stage 1 Tier-3b exceptions) |
| `AuditEngine::append` | Stage 1 | `crates/alfars-lab/src/{lib.rs:1018, scheduler.rs:4609}`, `crates/alfars-distributed/src/research.rs:2236` |
| `AuditEngine::record_artifact_promotion` | Stage 1 | `crates/alfars-warehouse/src/promotion.rs:175` |
| `AuditEngine::verify_artifact_promotion` | **Stage 2** | `crates/alfars-warehouse/src/promotion.rs:166,249` (delegation replacing `verify_audit_binding`) |
| `AuditEngine::verify_wal_chain` | **Stage 3** | `crates/alfars-py/src/audit.rs` (`alfars.verify_audit_wal`), `crates/alfars-audit/tests/wal_audit_durability.rs` |
| `AuditEngine::wal_stats` | **Stage 3** | `crates/alfars-py/src/audit.rs` (`alfars.verify_audit_wal`), `crates/alfars-audit/tests/wal_audit_durability.rs` |
| `AuditEngine::query` | Stage 1 | `crates/alfars-lab/src/scheduler.rs:7093`, `crates/alfars-py/src/audit.rs` (Stage 3 `verify_audit_wal`), `crates/alfars-distributed/src/research.rs:6517`, `crates/alfars-lab/src/{lib.rs:4807,4832, package.rs:687, paper.rs:589,624}` |
| `AuditEngine::archive` | Stage 1 | `crates/alfars-lab/src/lib.rs:1043` |
| `AuditSinkHandle`, `AuditSinkHandle::from_engine` | Stage 1 | `crates/alfars-lab/src/lib.rs:3096`, `crates/alfars-lab/src/paper.rs:50,67,273,293` |

---

## 7. `exchange` — Pure-Leaf Dual-Control Package Exchange Audit

`exchange` (`crates/alfars-audit/src/exchange.rs`) is a **zero-internal-dependency pure leaf** (`exchange ⊥ {error, event, wal_log, state, query, engine, factor_decision, recon}`). It depends strictly on L0a `alfars_core::codec::{canonical_json::canonical_json_to_vec_bounded, json::{JsonLimits, deserialize_json_bounded}}`, clean core L1 `alfars_persistence::{Checkpoint, CheckpointStore, PersistenceError, PersistenceStore}`, and `serde`. It carries **zero `serde_json`** and **zero `alfars_persistence::legacy::lab_compat`** imports.

### 7.1 Public Contract

```rust
use alfars_core::codec::canonical_json::canonical_json_to_vec_bounded;
use alfars_core::codec::json::{JsonLimits, deserialize_json_bounded};
use alfars_persistence::{Checkpoint, CheckpointStore, PersistenceError, PersistenceStore};
use serde::{Deserialize, Serialize};

/// Shared cross-instance persistence checkpoint key prefix for exchange audit records.
/// Replaces `alfars_persistence::legacy::lab_compat::exchange::AUDIT_PREFIX` (deleted in Stage 1).
pub const EXCHANGE_AUDIT_PREFIX: &str = "lab.exchange.audit.";

/// Internal JSON byte cap for exchange audit entries and approval evidence (1 MiB).
const MAX_EXCHANGE_AUDIT_BYTES: usize = 1024 * 1024;

/// Dual-control package exchange audit event kinds (`Finalize` pruned — 0 callers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExchangeKind {
    Publish,
    Pull,
    Approval,
}

/// Shared exchange audit record persisted under `"{EXCHANGE_AUDIT_PREFIX}{package_id}"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExchangeAuditEntry {
    pub kind: ExchangeKind,
    pub artifact_ref: String,
    pub writer_role: String,
    pub actor: Option<String>,
    pub evidence: Option<String>,
    pub at: u64,
}

#[derive(Debug, Deserialize)]
struct ApprovalEvidence {
    fingerprint_ref: String,
    release_diff_summary: String,
    gate_conclusion_ref: String,
    approver: String,
    at: u64,
}

impl ExchangeAuditEntry {
    /// Validates F-14 dual-control approval evidence JSON using bounded L0a deserialization
    /// (`deserialize_json_bounded`, rejecting duplicate keys, oversized inputs, and deep nesting).
    ///
    /// - For `ExchangeKind::Publish | ExchangeKind::Pull`: returns `true`.
    /// - For `ExchangeKind::Approval`: requires `actor = Some(a)` (non-empty trimmed),
    ///   `evidence = Some(json)` parsing cleanly into `ApprovalEvidence`, with
    ///   `ev.approver == a`, `ev.at == self.at`, and non-empty `fingerprint_ref`,
    ///   `release_diff_summary`, and `gate_conclusion_ref`.
    #[must_use]
    pub fn approval_evidence_ok(&self) -> bool;

    /// Persists `self` as bounded canonical JSON into clean core L1 `CheckpointStore`
    /// at key `format!("{EXCHANGE_AUDIT_PREFIX}{package_id}")`.
    pub fn record(
        &self,
        store: &PersistenceStore,
        package_id: &str,
    ) -> Result<(), PersistenceError>;
}
```

### 7.2 Stage 1 Legacy Exit & Caller-First Audit (`exchange`)

- **L1 Legacy Exit**: Stage 1 deletes `pub const AUDIT_PREFIX: &str = "lab.exchange.audit.";` from `crates/alfars-persistence/src/legacy/lab_compat.rs:17` and removes `"alfars-audit"` from `tools/policy.toml [architecture.legacy_quarantine]."alfars_persistence::legacy::lab_compat"`.
- **Pruned Dead Variant**: `ExchangeKind::Finalize` (`0` callers workspace-wide).

| `pub` Symbol | Concrete Production Callers (`crate/file:line`) |
|---|---|
| `EXCHANGE_AUDIT_PREFIX` | `exchange.rs` (`ExchangeAuditEntry::record`), `tests/public_api_contract.rs` |
| `ExchangeKind::{Publish, Pull, Approval}` | `crates/alfars-lab/src/lib.rs:3167` (`Publish`), `3193` (`Approval`), `3291` (`Pull`) |
| `ExchangeAuditEntry` | `crates/alfars-lab/src/lib.rs:131,3166,3192,3290` |
| `ExchangeAuditEntry::approval_evidence_ok` | `crates/alfars-lab/src/lib.rs:3200` |
| `ExchangeAuditEntry::record` | `crates/alfars-lab/src/lib.rs:3174,3202,3208,3298` |

---

## 8. Root Facade (`lib.rs`), Stage 1 Deletion & L0b Migration Manifest, Strict Lint Ratchet & Contract Tests

### 8.1 Thin Root Facade (`crates/alfars-audit/src/lib.rs`) & 7/7 `[strict_lint_ratchet]` Lock

`crates/alfars-audit/src/lib.rs` contains **zero business logic**, **zero `pub use *`**, **zero L0b ID re-exports** (`DecisionEventId`, `ApprovalId`, `ArchiveId`), and locks `alfars-audit` as the **12th / 21** crate (and **1st L3 crate**) in `tools/policy.toml [strict_lint_ratchet]`:

```rust
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod engine;
pub mod error;
pub mod event;
pub mod exchange;
pub mod factor_decision; // Stage 2
pub mod query;
pub mod recon;           // Stage 2 (replaces dead B5 recon stub deleted in Stage 1)
pub mod state;
pub mod wal_log;

pub use engine::{AuditEngine, AuditSinkHandle};
pub use error::AuditError;
pub use event::{
    AuditEventKind, AuditPayload, AuditSink, EventId, SignatureId, SignedAuditEvent, SignerHandle,
};
pub use exchange::{EXCHANGE_AUDIT_PREFIX, ExchangeAuditEntry, ExchangeKind};
pub use factor_decision::{
    FactorCurrentState, FactorDecisionEvent, FactorDecisionInput, FactorDecisionKind,
    FamilyDecisionEvent, FamilyDecisionInput, FamilyDecisionKind, replay_factor_decisions,
    replay_family_decisions,
}; // Stage 2
pub use query::{AuditQuery, AuditResult};
pub use recon::{ExecutionReconcileReport, ExpectedFill, PlanTargetRef, reconcile_plan_fills}; // Stage 2
pub use state::{RetentionKind, RetentionPolicy};
pub use wal_log::{
    AUDIT_WAL_FORMAT_VERSION, AuditWalConfig, AuditWalError, AuditWalLog, AuditWalRecord,
    DEFAULT_AUDIT_MAX_FILE_BYTES, DEFAULT_AUDIT_MAX_FRAME_BYTES, DEFAULT_AUDIT_MAX_JSON_DEPTH,
};
```

*(Note: `state` exposes strictly `RetentionKind` and `RetentionPolicy` as `pub`; `AuditState`, `lock_state`, `lock_state_recover`, `map_wal_error`, and `covers` are `pub(crate)`. `crates/alfars-audit/Cargo.toml` drops `chrono`, `uuid`, `sha2`, and `serde_json`, leaving strictly `4 prod / 1 dev` deps; `crates/alfars-cli/Cargo.toml` drops its unused `alfars-audit` dependency.)*

### 8.2 Stage 1 Zero-Caller Direct-Deletion Manifest & L0b ID Migration Sites

**Deleted B5 Scaffold Modules (`8` files, `502` LOC + retired `archive.rs` `113` LOC merged into `state.rs`)**:
- `compliance.rs` (`47` LOC): `DataAuthorization`, `ComplianceRegister`, `ObligationStatus`, `RegulatoryObligation`, `DisclosureBinding`.
- `decisions.rs` (`61` LOC): `DecisionType`, `DecisionStatement`.
- `overrides.rs` (`45` LOC): `MetricsSnapshot`, `OverrideType`, `ManualOverride`.
- `recon.rs` (`81` LOC — dead stub replaced by real `recon.rs` in Stage 2): `ReconSeverity`, `ReconStatus`, `ReconLedgerEntry`, `ReconLedgerState`.
- `report.rs` (`70` LOC): `FactorAudit`, `AuditReport`, `AuditSummary`, `generate` (`crates/alfars-lab/src/scheduler.rs:7093` switched to `audit.query(&AuditQuery { period: Some(range), ..AuditQuery::default() })`, preserving `"audit-report:<start>:<end>"` output).
- `rituals.rs` (`78` LOC): `RitualKind`, `RitualStatus`, `RitualTicket`, `IncidentEvent`, `IncidentReview`.
- `sched.rs` (`59` LOC): `ScheduledTask`, `AuditSchedule`.
- `security.rs` (`61` LOC): `SecurityEventKind`, `SecurityEvent`.
- `archive.rs` (`113` LOC): deleted (`RetentionPolicy` & `RetentionKind::Permanent` moved to `state.rs`; `ArchiveResult`, `IntegrityReport`, `RetentionKind::{Ttl, Regulatory}`, and `pub use ArchiveId` deleted).

**Additional Zero-Caller Shells Deleted in Stage 1**:
- `AuditError::QueryDegraded`, `DataChangeDecl`, `ConsumerProgress`, `AuditQuery::consumer`, `AuditResult::consumer_progress`, `ExchangeKind::Finalize`, `11` dead `AuditEventKind` variants (`OrderSubmitted`, `OrderUpdated`, `Fill`, `Reject`, `AccountChanged`, `RiskDecision`, `Intervention`, `DiagReport`, `ManualOverride`, `Reconcile`, `SecurityEvent`), `8` dead `AuditPayload` variants (`Exec`, `Risk`, `DecisionFact`, `Diag`, `Data`, `Human`, `Recon`, `Security`), `7` dead `AuditEngine` methods (`register_decision`, `register_override`, `register_compliance`, `open_recon`, `close_recon`, `record_ritual`, `record_decision_fact`) + `generate_report`, `2` unused `AuditSink` default methods (`record_decision_fact`, `record_artifact_promotion`), and `5` unused `AuditWalLog` methods (`append_batch_signed`, `record_event`, `replay`, `sync`, `last_event_id`).

**Downstream L0b Audit ID Import Migration Sites (`10` files across `3` crates → direct `alfars_contracts::domain_ids::audit::*`)**:

| Downstream File & Line(s) | Baseline `alfars_audit::` Import | Stage 1 Direct L0b Import |
|---|---|---|
| `crates/alfars-lab/src/lib.rs:132` | `alfars_audit::ArchiveId` | `alfars_contracts::domain_ids::audit::ArchiveId` |
| `crates/alfars-lab/src/ops.rs:48` | `alfars_audit::ArchiveId` | `alfars_contracts::domain_ids::audit::ArchiveId` |
| `crates/alfars-lab/src/release.rs:4,63` | `alfars_audit::{ApprovalId, ArchiveId}` | `alfars_contracts::domain_ids::audit::{ApprovalId, ArchiveId}` |
| `crates/alfars-lab/src/paper.rs:8` | `alfars_audit::ArchiveId` | `alfars_contracts::domain_ids::audit::ArchiveId` |
| `crates/alfars-lab/src/scheduler.rs:439` | `alfars_audit::ArchiveId` | `alfars_contracts::domain_ids::audit::ArchiveId` |
| `crates/alfars-lab/src/strat_run.rs:43` | `alfars_audit::DecisionEventId` | `alfars_contracts::domain_ids::audit::DecisionEventId` |
| `crates/alfars-lab/src/factor_warehouse.rs:5333,5734,5758,6205,6304,6363,7130` | `alfars_audit::DecisionEventId` | `alfars_contracts::domain_ids::audit::DecisionEventId` |
| `crates/alfars-py/src/tasks.rs:4` | `alfars_audit::{ApprovalId, ArchiveId}` | `alfars_contracts::domain_ids::audit::{ApprovalId, ArchiveId}` |
| `crates/alfars-py/src/cluster_warehouse.rs:805` | `alfars_audit::DecisionEventId` | `alfars_contracts::domain_ids::audit::DecisionEventId` |
| `crates/alfars-server/src/main.rs:416` | `alfars_audit::ArchiveId` | `alfars_contracts::domain_ids::audit::ArchiveId` *(add `alfars-contracts.workspace = true` to `crates/alfars-server/Cargo.toml`)* |

*(Additionally, `crates/alfars-warehouse/src/audit.rs:13` and `crates/alfars-warehouse/src/lib.rs:25` retire their redundant `DecisionEventId` re-export when `audit.rs` is deleted in Stage 2.)*

### 8.3 Offline External Contract Suites (`tests/public_api_contract.rs` & `tests/wal_audit_durability.rs`)

Both suites run offline in `Makefile` & CI alongside `cargo test -p alfars-audit --lib`:
1. **`crates/alfars-audit/tests/public_api_contract.rs`** (new in Stage 1, expanded in Stage 2):
   - Verifies crate-root re-exports compile cleanly as an external consumer (`AuditEngine`, `AuditSinkHandle`, `AuditError`, `AuditEventKind`, `AuditPayload`, `AuditQuery`, `AuditResult`, `RetentionPolicy`, `RetentionKind`, `ExchangeAuditEntry`, `ExchangeKind`, `EXCHANGE_AUDIT_PREFIX`, `AuditWalConfig`, `AuditWalError`, `AuditWalLog`, `AuditWalRecord`, plus Stage 2 `factor_decision` & `recon` re-exports).
   - Verifies unsigned rejection (`SignerHandle::disabled()`), `AuditPayload::Structured` valid vs malformed/duplicate-key/empty-schema rejection, UTC `covers(period, at)` day-boundary queries & archiving (`DEBT-044` regression), non-zero `AuditResult::query_at`, `ExchangeAuditEntry::approval_evidence_ok` valid vs forged/duplicate-key/missing-field evidence, Stage 2 `verify_artifact_promotion` pass/tamper, Stage 2 `factor_decision` SHA-256 digest & replay parity, and Stage 2 `reconcile_plan_fills` gross & fail-closed slippage cases.
2. **`crates/alfars-audit/tests/wal_audit_durability.rs`** (updated in Stage 1, extended in Stage 3):
   - **Stage 1**: Migrates off deleted `AuditEventKind::{OrderSubmitted, Fill, SecurityEvent}`, deleted `AuditPayload::{DecisionFact, Human, Security}`, and pruned `AuditWalLog::{append_batch_signed, record_event, replay, next_event_id}` onto live `AuditEngine::new` + `AuditEngine::{append, record_artifact_promotion}` and `AuditWalLog::{open, append_signed, replay_all, verify_chain, stats}`, retaining all 4 durability invariants (durable append/reopen/replay/verify, torn-tail recovery under `ReadWriteRecoverTail` vs strict rejection under `ReadOnlyStrict`/`ReadWriteStrict`, interior single-byte tamper fail-closed across ALL modes with zero truncation, and concurrent dual-writer `PersistenceError::Busy` contention).
   - **Stage 3**: Extended vertically alongside `AuditEngine::{with_wal, verify_wal_chain, wal_stats}` and `alfars.verify_audit_wal` to exercise end-to-end `AuditEngine::with_wal` single-pass replay hydration, `verify_wal_chain`/`wal_stats`, and write-ahead fail-closed rollback under `ReadOnlyStrict`.

---

## 9. Stage 3 Python Surface, `tasks.rs` Governance/Ops Repairs & Pure-Python Oracle

All Stage 3 Python additions and repairs maintain strict **3-place synchronization** across `crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py` (imports + `__all__`), and `py-alfars/alfars/__init__.pyi`, verified by `test_three_place_sync` and `test_stub_member_and_signature_sync`.

### 9.1 New Standalone Entrypoint: `alfars.verify_audit_wal`

Defined in `crates/alfars-py/src/audit.rs` and exported as `alfars.verify_audit_wal`:

```python
def verify_audit_wal(
    path: str | PathLike[str],
    *,
    max_frame_bytes: int = 1_048_576,
    max_file_bytes: int = 67_108_864,
    max_json_depth: int = 64,
) -> dict[str, Any]: ...
```

- **Input Validation (fail-closed `ValueError`)**:
  - `path` empty string → `ValueError`.
  - `max_frame_bytes < 1` or `> u32::MAX` → `ValueError`.
  - `max_file_bytes < 100 + max_frame_bytes` → `ValueError`.
  - `max_json_depth < 1` → `ValueError`.
- **Execution Path**:
  - Constructs `AuditWalConfig` (`for_path` for defaults, or `AuditWalConfig::new(WalConfig { ..., open_mode: WalOpenMode::ReadOnlyStrict, sync_policy: WalSyncPolicy::EveryWrite, unix_mode: 0o600 })` with custom caps).
  - Opens read-only via `AuditEngine::with_wal(&FrozenClock::new(Timestamp(0)), SignerHandle::disabled(), config)`, then calls `engine.verify_wal_chain()`, `engine.wal_stats()`, and `engine.query(&AuditQuery::default())`.
- **Error Mapping**:
  - Missing file (`AuditError::StorageUnavailable(msg)` matching `PersistenceError::NotFound.to_string()`) → `FileNotFoundError`.
  - Physical corruption, torn tail, unsupported format, logical chain discontinuity, or codec fault → `AlfarsError` with exact underlying diagnostic message (never truncates or mutates the file).
- **Return Schema (`dict[str, Any]`)**:
  - `ok: bool` (`True`), `format_version: int` (`1`), `valid_frames: int`, `valid_bytes: int`, `file_bytes: int`, `last_seq: int | None`, `head_hash: str` (64-char lowercase hex SHA-256), `truncated_tail_bytes: int` (`0` under `ReadOnlyStrict`), `event_count: int`, `first_event_at: int | None`, `last_event_at: int | None`.

### 9.2 New Standalone Entrypoint: `alfars.reconcile_plan_fills`

Defined in `crates/alfars-py/src/audit.rs` and exported as `alfars.reconcile_plan_fills`:

```python
def reconcile_plan_fills(
    plan_id: str,
    targets: Sequence[Mapping[str, Any]],
    fills: Sequence[Mapping[str, Any] | Fill],
    *,
    format_version: str = "v1",
    at: int = 0,
) -> ExecutionReconcileReport: ...
```

- **Input Validation (fail-closed `ValueError`)**:
  - `plan_id.trim().is_empty()` or `format_version.trim().is_empty()` or `at < 0` → `ValueError`.
  - Each `targets` mapping MUST provide `"instrument"` (`int >= 0`), `"quantity"` (finite `float`), and `"value"` (finite `float`) → `alfars_audit::recon::PlanTargetRef`.
  - Each `fills` item is either an existing `alfars.Fill` (`PyFill`) OR a mapping providing `"instrument"` (`int >= 0`), `"filled_qty"` (finite `float`), `"price"` (finite `float`), optional `"fees"` (`float`, default `0.0`), optional `"status"` (`"filled" | "partial" | "rejected"`, default `"filled"`), optional `"order_id"` (`int >= 0`, default `0`), and optional `"at"` (`int >= 0`, default `at`) → L0b `alfars_contracts::trading::exec::Fill`. Unknown `"status"` string or non-finite numeric fields raise `ValueError`.
- **Execution & Return**:
  - Delegates directly to `alfars_audit::recon::reconcile_plan_fills(plan_id, &targets, fills, format_version, at)` and maps `AuditError::ValidationFailed` → `ValueError`.
  - Returns `PyExecutionReconcileReport` (exposing `plan_id`, `expected_qty`, `actual_qty`, `fill_rate`, `slippage_bps`, `deviation`, plus newly exposed `format_version` and `at` getters).

### 9.3 Audited `crates/alfars-py/src/tasks.rs` & `.pyi` Governance/Ops Class Repairs

| # | Defect Location | Baseline Defect | Stage 3 Fix Contract |
|---|---|---|---|
| **1** | `py-alfars/alfars/__init__.pyi:1676` | `ReleasePlan.__init__` stub advertises `window: tuple[int, int]`, whereas Rust (`tasks.rs:397,438`) calls `date_from_py` accepting `date \| datetime \| str \| int`. | Update `.pyi` stub to `window: tuple[date \| datetime \| int \| str, date \| datetime \| int \| str]`. |
| **2** | `crates/alfars-py/src/tasks.rs:192,392,565` | Missing constructor validation: `ResearchBatch` accepts blank `batch_id`; `ReleasePlan` accepts blank `release_id`/`version`/`config_version`/`target`; `IncidentProtocol` accepts blank `protocol_id`/`trigger` (`RetryPolicy::max_attempts == 0` remains valid as exercised in `crates/alfars-lab/src/scheduler.rs:8833`). | Reject empty/whitespace-only `batch_id` (`ResearchBatch`), `release_id`/`version`/`config_version`/`target` (`ReleasePlan`), and `protocol_id`/`trigger` (`IncidentProtocol`) with `PyValueError`. |
| **3** | `crates/alfars-py/src/tasks.rs` + `__init__.pyi:1577–1724` | Incomplete read-only getters on governance/ops classes: `ResearchBatch` exposes only `batch_id`; `GateRequest` omits `inputs`; `PreflightReport` & `WatchdogReport` omit `at`; `ReleasePlan` omits `config_version`, `target`, `shadow`, `approval`; `DeploymentRecord` omits `at` & `env_diff`; `TelemetryEvent` omits `module`; `IncidentProtocol` omits `trigger`, `disposition`, `steps`, `audit_id`; `ExecutionReconcileReport` omits `format_version` & `at`. | Expose all missing read-only `@property` getters in Rust (`tasks.rs`, `backtest_records.rs`) and synchronize `.pyi` stubs. |
| **4** | `crates/alfars-py/src/tasks.rs:18–587` | All `14` pyclasses in `tasks.rs` (`TaskGraph`, `TaskSpec`, `RetryPolicy`, `ResearchBatch`, `GateRequest`, `GateReport`, `PreflightCheck`, `PreflightReport`, `RunReport`, `ReleasePlan`, `DeploymentRecord`, `WatchdogReport`, `TelemetryEvent`, `IncidentProtocol`) lack `__repr__`. | Implement concise, deterministic `__repr__` on all `14` pyclasses. |
| **5** | `crates/alfars-py/src/tasks.rs:390` | Bare `#[allow(clippy::too_many_arguments)]` without `reason = "..."`. | Add explicit `reason = "mirrors ReleasePlan Python constructor signature"`. |
| **6** | `py-alfars/tests/` | Zero direct Python tests exercising `lab.gate(...)`, `lab.preflight(...)`, `lab.telemetry()`, and `lab.incident(...)` end-to-end. | Add comprehensive offline tests covering `lab.gate`, `lab.preflight`, `lab.telemetry`, `lab.incident`, and all repaired `tasks.rs` getters/validation in `py-alfars/tests/test_audit_core.py`. |

### 9.4 Independent Pure-Python Reference Oracle (`audit_governance_oracle.py`)

Stage 3 delivers an offline, zero-optional-dependency pure-Python reference oracle at `py-alfars/tests/oracles/audit_governance_oracle.py` (stdlib only: `hashlib`, `json`, `math`, `datetime`, `struct`; zero `alfars`, `numpy`, `scipy`, `pandas`, or `polars` imports) paired with CI-gated `py-alfars/tests/test_audit_core.py`. Every synthetic fixture is explicitly labeled as synthetic governance/mathematical test data.

| Oracle Verification Family | Cross-Checked Capabilities | Tolerance / Exactness Contract |
|---|---|---|
| **1. Factor & Family Decision SHA-256 & Replay** | Domain-separated SHA-256 `id` and `deterministic_fingerprint` (v1 & v2 `phase_one_incomplete_fingerprint`), canonical JSON round-trip, all 9 factor & 3 family lifecycle state transitions, fork/gap/tamper rejection | **Bit-exact** 64-char hex SHA-256 digests and state equality |
| **2. Post-Trade Plan-vs-Fills Reconciliation (`recon`)** | `alfars.reconcile_plan_fills` vs pure-Python gross `expected_qty`, `actual_qty`, `fill_rate`, per-instrument signed-net `deviation`, gross-weighted `slippage_bps`, `Rejected` fill filtering, and fail-closed `ValueError` on missing instrument / `qty == 0` / non-positive ref price | `<= 1e-12` on finite floats; exact `NaN` on zero-denominator cases; exact fail-closed error parity |
| **3. Dual-Control Exchange Approval Evidence** | F-14 `approval_evidence_ok` valid vs forged approver, mismatched `at`, missing field, blank string, duplicate JSON key | Exact boolean parity |
| **4. UTC `covers(period, at)` Date Boundaries** | Microsecond UTC boundary projection (`23:59:59.999999Z` vs `00:00:00.000000Z`, epoch genesis, overflow fail-closed) | Exact boolean parity |
| **5. WAL Chain Verification (`verify_audit_wal`)** | Intact WAL verification (`AFWAL001` header + `WFRM` frame SHA-256 chain formula from L1 `wal.md`), torn-tail & single-byte interior tamper rejection (`AlfarsError`), missing-file `FileNotFoundError` | **Bit-exact** `head_hash`, `valid_frames`, `valid_bytes`, and fail-closed rejection |
