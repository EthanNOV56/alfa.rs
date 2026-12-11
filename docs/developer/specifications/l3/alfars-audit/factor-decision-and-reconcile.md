# `alfars-audit::{factor_decision, recon}` Specification

> Layer: **L3 Business / Governance & Audit Plane (`alfars-audit`, Depth-0 L3 Leaf · Stage 2 Cross-Workspace Vertical Absorption)** · Architecture: [alfars-audit.md](../../../architecture/modules/l3/alfars-audit.md) · Governing ADR: [ADR-017](../../../decisions/ADR-017-l3-governance-audit-plane-decomposition.md)

This specification defines the public contracts, serde wire formats, state-machine transition rules, bit-identical SHA-256 hashing formulas, and Caller-First caller tables for the two modules vertically absorbed into `alfars-audit` in ADR-017 Stage 2 (`Replace-Don't-Append`):
1. **`factor_decision`** (`crates/alfars-audit/src/factor_decision.rs`) — hash-chained factor and hypothesis-family lifecycle decision ledger absorbed from `crates/alfars-warehouse/src/audit.rs` (`1,151` LOC, deleted in place in Stage 2).
2. **`recon`** (`crates/alfars-audit/src/recon.rs`) — post-trade plan-vs-fills gross reconciliation absorbed from `crates/alfars-lab/src/{scheduler.rs:4777–4879, records.rs:2976–2995}` (replacing the dead `81`-LOC B5 `recon.rs` stub deleted in Stage 1).

Companion specification:
- [core-engine-wal-and-exchange.md](core-engine-wal-and-exchange.md) — `error`, `event`, `wal_log`, `state`, `query`, `engine`, `exchange`, Stage 1 deletion & L0b migration manifest, 12th `[strict_lint_ratchet]`, and Stage 3 Python surface & pure-Python oracle.

## Compliance Baseline

- **Strict DAG Placement (`0` Cycles, Peer Orthogonality)**:
  - `factor_decision` depends strictly on `crate::error`, L0a `alfars_core::{codec::{canonical_json::{Sha256Sink, canonical_json_to_vec_bounded}, json::{JsonLimits, deserialize_json_bounded}}, ids::{Sha256Hex, digest::is_valid_sha256_hex}}`, L0b `alfars_contracts::domain_ids::{audit::DecisionEventId, diag::*, expr::*, warehouse::*}`, and `serde`.
  - `recon` depends strictly on `crate::error`, L0b `alfars_contracts::trading::exec::{Fill, FillStatus}`, and `serde`.
  - Strictly `factor_decision ⊥ recon ⊥ {event, wal_log, state, query, engine, exchange}`.
- **Zero L1 / Zero L2 / Zero Sibling L3 / Zero `sha2` / Zero `serde_json`**: Neither module imports `alfars-persistence`, `alfars-data`, `alfars-executor`, `alfars-warehouse`, `alfars-lab`, `sha2`, or `serde_json`.
- **Replace-Don't-Append**: Stage 2 deletes `crates/alfars-warehouse/src/audit.rs` in place, removes `pub mod audit;` / `pub use audit::*;` from `crates/alfars-warehouse/src/lib.rs`, migrates `alfars-lab`, `alfars-mine`, and `alfars-py` directly onto `alfars_audit::factor_decision`, re-exports `alfars_audit::recon::{ExecutionReconcileReport, ExpectedFill}` in `crates/alfars-lab/src/records.rs`, and slims `crates/alfars-lab/src/scheduler.rs:4779` (`run_reconcile`) to a thin JSON wrapper delegating to `alfars_audit::recon::reconcile_plan_fills`.

---

## 1. `factor_decision` — Hash-Chained Factor & Family Lifecycle Decision Ledger

`factor_decision` (`crates/alfars-audit/src/factor_decision.rs`) owns canonical event issuance, cryptographic content-addressing, structural/state-machine validation, canonical JSON serialization, and exact deterministic replay for Phase Two factor releases and hypothesis families.

### 1.1 Public Types, Serde Attributes & Functions

```rust
use alfars_contracts::domain_ids::audit::DecisionEventId;
use alfars_contracts::domain_ids::diag::{
    CohortId, FamilyAliasId, FamilyPolicyId, HypothesisAttemptId, HypothesisFamilyId,
};
use alfars_contracts::domain_ids::expr::{
    FactorAdmissionRejection, FactorFreshness, FactorLifecycle, FactorReleaseId,
};
use alfars_contracts::domain_ids::warehouse::{FactorValueId, PerformanceSnapshotId};
use serde::{Deserialize, Serialize};

use crate::error::AuditError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FactorDecisionKind {
    Reserve,
    Register,
    Reject,
    MarkDue,
    Revalidate,
    ConfirmValid,
    ConfirmDue,
    Invalidate,
    Retire,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorDecisionEvent {
    pub format_version: u16,
    pub id: DecisionEventId,
    pub release_id: FactorReleaseId,
    pub sequence: u64,
    pub predecessor_event_id: Option<DecisionEventId>,
    pub value_id: Option<FactorValueId>,
    pub performance_id: Option<PerformanceSnapshotId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_one_incomplete_fingerprint: Option<String>,
    pub family_id: Option<HypothesisFamilyId>,
    pub policy_id: Option<FamilyPolicyId>,
    pub cohort_id: Option<CohortId>,
    pub attempt_id: Option<HypothesisAttemptId>,
    pub from_lifecycle: Option<FactorLifecycle>,
    pub to_lifecycle: FactorLifecycle,
    pub from_freshness: Option<FactorFreshness>,
    pub to_freshness: FactorFreshness,
    pub decision: FactorDecisionKind,
    pub admission_rejections: Vec<FactorAdmissionRejection>,
    pub evidence_fingerprints: Vec<String>,
    pub actor: String,
    pub reason: String,
    pub at_micros: u64,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone)]
pub struct FactorDecisionInput {
    pub release_id: FactorReleaseId,
    pub sequence: u64,
    pub predecessor_event_id: Option<DecisionEventId>,
    pub value_id: Option<FactorValueId>,
    pub performance_id: Option<PerformanceSnapshotId>,
    pub phase_one_incomplete_fingerprint: Option<String>,
    pub family_id: Option<HypothesisFamilyId>,
    pub policy_id: Option<FamilyPolicyId>,
    pub cohort_id: Option<CohortId>,
    pub attempt_id: Option<HypothesisAttemptId>,
    pub from_lifecycle: Option<FactorLifecycle>,
    pub to_lifecycle: FactorLifecycle,
    pub from_freshness: Option<FactorFreshness>,
    pub to_freshness: FactorFreshness,
    pub decision: FactorDecisionKind,
    pub admission_rejections: Vec<FactorAdmissionRejection>,
    pub evidence_fingerprints: Vec<String>,
    pub actor: String,
    pub reason: String,
    pub at_micros: u64,
}

impl FactorDecisionEvent {
    /// Derives `format_version` (`2` if `phase_one_incomplete_fingerprint.is_some()`, else `1`),
    /// computes content-addressed `id` and `deterministic_fingerprint` via L0a `Sha256Sink`,
    /// validates all structural/transition invariants, and returns the sealed event.
    pub fn issue(input: FactorDecisionInput) -> Result<Self, AuditError>;

    /// Re-verifies `format_version` (v1 vs v2), text fields, rejection ordering, evidence
    /// fingerprint cardinality/hex/uniqueness, transition state-machine shape, `id`, and
    /// `deterministic_fingerprint`.
    pub fn validate(&self) -> Result<(), AuditError>;

    /// Validates `self` and serializes to compact canonical JSON via L0a
    /// `canonical_json_to_vec_bounded` (byte-for-byte identical to `serde_json::to_vec`).
    pub fn encode_canonical(&self) -> Result<Vec<u8>, AuditError>;

    /// Bounded-decodes `payload` via L0a `deserialize_json_bounded` (enforcing `1 MiB` byte cap,
    /// `64` nesting depth, strict duplicate-key rejection, and `#[serde(deny_unknown_fields)]`),
    /// runs `validate()`, and requires exact byte parity `event.encode_canonical()? == payload`.
    pub fn decode_canonical(payload: &[u8]) -> Result<Self, AuditError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FamilyDecisionKind {
    Create,
    AddAlias,
    RevisePolicy,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FamilyDecisionEvent {
    pub format_version: u16,
    pub id: DecisionEventId,
    pub family_id: HypothesisFamilyId,
    pub sequence: u64,
    pub predecessor_event_id: Option<DecisionEventId>,
    pub alias_id: Option<FamilyAliasId>,
    pub prior_policy_id: Option<FamilyPolicyId>,
    pub policy_id: FamilyPolicyId,
    pub decision: FamilyDecisionKind,
    pub actor: String,
    pub reason: String,
    pub at_micros: u64,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone)]
pub struct FamilyDecisionInput {
    pub family_id: HypothesisFamilyId,
    pub sequence: u64,
    pub predecessor_event_id: Option<DecisionEventId>,
    pub alias_id: Option<FamilyAliasId>,
    pub prior_policy_id: Option<FamilyPolicyId>,
    pub policy_id: FamilyPolicyId,
    pub decision: FamilyDecisionKind,
    pub actor: String,
    pub reason: String,
    pub at_micros: u64,
}

impl FamilyDecisionEvent {
    /// Issues a `format_version = 1` sealed family decision event with L0a `Sha256Sink`
    /// `id` and `deterministic_fingerprint` after validating all transition invariants.
    pub fn issue(input: FamilyDecisionInput) -> Result<Self, AuditError>;

    /// Re-verifies `format_version == 1`, text fields, transition shape, `id`, and
    /// `deterministic_fingerprint`.
    pub fn validate(&self) -> Result<(), AuditError>;

    /// Validates `self` and serializes to compact canonical JSON via L0a
    /// `canonical_json_to_vec_bounded`.
    pub fn encode_canonical(&self) -> Result<Vec<u8>, AuditError>;

    /// Bounded-decodes `payload` via L0a `deserialize_json_bounded`, runs `validate()`,
    /// and requires exact byte parity `event.encode_canonical()? == payload`.
    pub fn decode_canonical(payload: &[u8]) -> Result<Self, AuditError>;
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorCurrentState {
    pub release_id: FactorReleaseId,
    pub lifecycle: Option<FactorLifecycle>,
    pub freshness: Option<FactorFreshness>,
    pub current_admission_attempt_id: Option<HypothesisAttemptId>,
    pub last_event_id: DecisionEventId,
}

/// Deterministically replays factor decision events per `FactorReleaseId` (deduplicating
/// exact-identical event IDs, rejecting conflicting IDs, sequence gaps, forks, non-monotonic
/// timestamps, or state discontinuities) and returns current states sorted by `release_id`.
pub fn replay_factor_decisions(
    events: &[FactorDecisionEvent],
) -> Result<Vec<FactorCurrentState>, AuditError>;

/// Deterministically replays family decision events per `HypothesisFamilyId` and returns
/// `(family_id, active_policy_id)` pairs sorted by `family_id`.
pub fn replay_family_decisions(
    events: &[FamilyDecisionEvent],
) -> Result<Vec<(HypothesisFamilyId, FamilyPolicyId)>, AuditError>;
```

### 1.2 Factor Lifecycle State-Machine & Format v1 vs. v2 Invariants

Every `FactorDecisionEvent` MUST satisfy all of the following rules (any violation fails closed with `Err(AuditError::ValidationFailed)`):

1. **Header & Text Rules**:
   - `format_version ∈ {1, 2}`, `sequence >= 1`, `at_micros >= 1`, `from_lifecycle.is_some() == from_freshness.is_some()`.
   - `actor` and `reason` MUST be non-empty, canonical trimmed (`value.trim() == value`), and contain zero control characters (`!value.chars().any(char::is_control)`).
2. **`format_version` v1 vs. v2 (`phase_one_incomplete_fingerprint`)**:
   - **`format_version == 1`**: `phase_one_incomplete_fingerprint` MUST be `None` (omitted on the JSON wire via `#[serde(default, skip_serializing_if = "Option::is_none")]`, matching warehouse semantic version `"factor-decision-event-1"`).
   - **`format_version == 2`**: `phase_one_incomplete_fingerprint` MUST be `Some(fp)` where:
     - `decision == FactorDecisionKind::Reject`,
     - `performance_id.is_none()`,
     - `cohort_id.is_some()`,
     - `is_valid_sha256_hex(fp)` (`64` lowercase hex chars), AND
     - `evidence_fingerprints.contains(fp)` (matching warehouse semantic version `"factor-decision-event-2"`).
   - Any other combination of `(format_version, phase_one_incomplete_fingerprint)` fails closed.
3. **Admission Rejections (`validate_rejections`)**:
   - `admission_rejections.is_empty()` MUST be `false` iff `decision == FactorDecisionKind::Reject` (`(decision == Reject) == !admission_rejections.is_empty()`).
   - Rejections MUST appear in **strictly ascending rank order** (zero duplicates, canonical order): `MultipleTestingNotSelected (1) < HoldoutNotFresh (2) < MinimumEffectNotMet (3) < PowerNotAdequate (4)`.
4. **Evidence Fingerprints (`validate_evidence_fingerprints`)**:
   - For `Reserve`: `evidence_fingerprints` MUST be empty (`len == 0`).
   - For all non-`Reserve` decisions: `1 <= evidence_fingerprints.len() <= max_count` where `max_count = 8` for `format_version == 1` and `9` for `format_version == 2`.
   - Every entry MUST be a unique valid 64-char lowercase hex SHA-256 string (`is_valid_sha256_hex`).
5. **Admission Evidence Requirement**:
   - Define `admission_evidence = value_id.is_some() && (performance_id.is_some() || incomplete_v2) && family_id.is_some() && policy_id.is_some() && attempt_id.is_some()`.
   - Required (`true`) for `Register`, `Reject`, `MarkDue`, `Revalidate`, `ConfirmValid`, and `ConfirmDue`; optional for `Reserve`, `Invalidate`, and `Retire`.
6. **Transition & `current_admission_attempt_id` State-Machine Table**:

| `FactorDecisionKind` | Allowed `(from_lifecycle, from_freshness)` | Required `(to_lifecycle, to_freshness)` | Extra Structural Rule | Replay `current_admission_attempt_id` |
|---|---|---|---|---|
| `Reserve` | `(None, None)` | `(Candidate, Valid)` | `sequence == 1 && predecessor_event_id.is_none()` | `None` |
| `Register` | `(Some(Candidate), Some(Valid))` | `(Registered, Valid)` | `admission_evidence` required | `event.attempt_id.clone()` |
| `Reject` | `(Some(Candidate), Some(Valid))` | `(Rejected, Valid)` | `admission_evidence` + non-empty sorted `admission_rejections` | `None` |
| `MarkDue` | `(Some(Registered), Some(Valid))` | `(Registered, Due)` | `admission_evidence` required | Preserves `prior.current_admission_attempt_id` |
| `Revalidate` | `(Some(Registered), Some(Due))` | `(Registered, Valid)` | `admission_evidence` required | `event.attempt_id.clone()` |
| `ConfirmValid` | `(Some(Registered), Some(Valid))` | `(Registered, Valid)` | `admission_evidence` required | `event.attempt_id.clone()` |
| `ConfirmDue` | `(Some(Registered), Some(Due))` | `(Registered, Due)` | `admission_evidence` required | `event.attempt_id.clone()` |
| `Invalidate` | `(Some(Candidate \| Registered), Some(Valid \| Due))` | `(Invalidated, Invalid)` | Non-empty `evidence_fingerprints` | Preserves `prior.current_admission_attempt_id` |
| `Retire` | `(Some(Registered), Some(Valid \| Due))` | `(Retired, from_freshness.unwrap())` | Preserves exact freshness; non-empty `evidence_fingerprints` | Preserves `prior.current_admission_attempt_id` |

### 1.3 Family Lifecycle State-Machine Invariants

Every `FamilyDecisionEvent` MUST have `format_version == 1`, `sequence >= 1`, `at_micros >= 1`, and canonical non-empty `actor` and `reason`:

| `FamilyDecisionKind` | `sequence` | `predecessor_event_id` | `alias_id` | `prior_policy_id` vs `policy_id` | Replay Active Policy Update |
|---|---|---|---|---|---|
| `Create` | `== 1` | `None` | `None` | `prior_policy_id.is_none()` | Sets `current_policy = Some(event.policy_id)` (fails if already set) |
| `AddAlias` | `> 1` | `Some(_)` | `Some(_)` | `prior_policy_id == Some(policy_id)` | Requires `current_policy == Some(policy_id)`; leaves policy unchanged |
| `RevisePolicy` | `> 1` | `Some(_)` | `None` | `prior_policy_id.is_some() && prior_policy_id != Some(policy_id)` | Requires `prior_policy_id == current_policy`; updates `current_policy = Some(event.policy_id)` |

### 1.4 Deterministic Replay Rules (`replay_factor_decisions` & `replay_family_decisions`)

1. **Validation & Exact-Duplicate Deduplication**: Every input event calls `event.validate()?`. Events are indexed into a `BTreeMap<DecisionEventId, Event>`:
   - Identical `id` with `existing == event` → idempotent no-op.
   - Identical `id` with `existing != event` → `Err(AuditError::ValidationFailed)`.
2. **Grouping & Deterministic Ordering**: Unique events are grouped into a `BTreeMap<EntityId, Vec<Event>>`, and each chain is sorted by `(sequence, id)`.
3. **Strict Chain Contiguity**: For each `(index, event)` in a chain:
   - `event.sequence == index as u64 + 1` (zero gaps, zero duplicate sequences, zero forks).
   - `event.predecessor_event_id == prior_event_id` (`None` at `sequence == 1`, `Some(prev.id)` thereafter).
   - Monotonic timestamps: `prior_at.is_none_or(|at| event.at_micros >= at)`.
   - For factor chains: `event.from_lifecycle == state.lifecycle && event.from_freshness == state.freshness`.

### 1.5 Bit-Identical SHA-256 Digest & L0a Codec Contract (Zero `sha2`, Zero `serde_json`)

Replacing direct `sha2::Sha256` with L0a `alfars_core::codec::canonical_json::Sha256Sink` + `alfars_core::ids::Sha256Hex::from_bytes` MUST produce **bit-for-bit identical 64-character lowercase hexadecimal digests** to baseline `crates/alfars-warehouse/src/audit.rs:167–178, 302–313, 639–822`.

- **Streaming Primitive Encoding (`Canonical(Sha256Sink)`)**:
  - `domain(bytes)`: writes raw domain separator bytes directly to `Sha256Sink` (no length prefix).
  - `u16(v)`: writes `v.to_be_bytes()` (2 bytes, big-endian).
  - `u64(v)`: writes `v.to_be_bytes()` (8 bytes, big-endian).
  - `string(s)`: writes `(s.len() as u64).to_be_bytes()` followed by `s.as_bytes()`.
  - `strings(slice)`: writes `(slice.len() as u64).to_be_bytes()`, then `string(s)` for each item.
  - `option_string(opt)`: writes `0u8` if `None`; writes `1u8` followed by `string(s)` if `Some(s)`.
  - `option_u16(opt)`: writes `0u8` if `None`; writes `1u8` followed by `u16(v)` if `Some(v)`.
  - `finish() -> String`: `let (_, digest) = sink.finish(); Sha256Hex::<()>::from_bytes(digest).into_inner()`.
- **Domain Separators**:
  - `FactorDecisionEvent::id`: `b"alfars.factor-decision-event\0"` + `encode_factor_event(self)`.
  - `FactorDecisionEvent::deterministic_fingerprint`: `b"alfars.factor-decision-event-payload\0"` + `string(self.id.as_str())` + `encode_factor_event(self)`.
  - `FamilyDecisionEvent::id`: `b"alfars.family-decision-event\0"` + `encode_family_event(self)`.
  - `FamilyDecisionEvent::deterministic_fingerprint`: `b"alfars.family-decision-event-payload\0"` + `string(self.id.as_str())` + `encode_family_event(self)`.
- **Exact `encode_factor_event` Field Order (Bit-Pinned)**:
  1. `u16(format_version)`
  2. `string(release_id)`
  3. `u64(sequence)`
  4. `option_string(predecessor_event_id)`
  5. `option_string(value_id)`
  6. `option_string(performance_id)`
  7. `option_string(family_id)`
  8. `option_string(policy_id)`
  9. `option_string(cohort_id)`
  10. `option_string(attempt_id)`
  11. `option_u16(from_lifecycle.map(lifecycle_tag))`
  12. `u16(lifecycle_tag(to_lifecycle))`
  13. `option_u16(from_freshness.map(freshness_tag))`
  14. `u16(freshness_tag(to_freshness))`
  15. `u16(decision_tag(decision))`
  16. `u64(admission_rejections.len())` followed by `u16(rejection_rank(r))` for each rejection
  17. `strings(&evidence_fingerprints)`
  18. `string(&actor)`
  19. `string(&reason)`
  20. `u64(at_micros)`
  21. **Conditional v2 suffix**: `if format_version == 2 { option_string(phase_one_incomplete_fingerprint.as_deref()); }` *(appended strictly at the end and ONLY for `format_version == 2` — preserving 100% v1 digest invariance)*.
- **Exact `encode_family_event` Field Order (Bit-Pinned)**:
  1. `u16(format_version)`, 2. `string(family_id)`, 3. `u64(sequence)`, 4. `option_string(predecessor_event_id)`, 5. `option_string(alias_id)`, 6. `option_string(prior_policy_id)`, 7. `string(policy_id)`, 8. `u16(family_decision_tag(decision))`, 9. `string(&actor)`, 10. `string(&reason)`, 11. `u64(at_micros)`.
- **Exact Canonical `u16` Tag Encodings**:
  - `lifecycle_tag`: `Sandbox = 0`, `Candidate = 1`, `Registered = 2`, `Rejected = 3`, `Retired = 4`, `Invalidated = 5`.
  - `freshness_tag`: `Valid = 1`, `Due = 2`, `Invalid = 3`.
  - `decision_tag`: `Reserve = 1`, `Register = 2`, `Reject = 3`, `MarkDue = 4`, `Revalidate = 5`, `ConfirmValid = 6`, `ConfirmDue = 7`, `Invalidate = 8`, `Retire = 9`.
  - `family_decision_tag`: `Create = 1`, `AddAlias = 2`, `RevisePolicy = 3`.
  - `rejection_rank`: `MultipleTestingNotSelected = 1`, `HoldoutNotFresh = 2`, `MinimumEffectNotMet = 3`, `PowerNotAdequate = 4`.
- **Canonical JSON Serialization (Zero `serde_json`)**:
  - `encode_canonical`: calls `self.validate()?`, then `canonical_json_to_vec_bounded(self, MAX_DECISION_JSON_BYTES)` (`1 MiB`), mapping `CanonicalJsonError` → `AuditError::Internal(err.to_string())`. Compact struct-declaration-order output is **byte-identical** to `serde_json::to_vec(self)`.
  - `decode_canonical`: calls `deserialize_json_bounded::<Self>(payload, JsonLimits::new(MAX_DECISION_JSON_BYTES, JsonLimits::DEFAULT_MAX_DEPTH))`, mapping `JsonError` → `AuditError::Internal(err.to_string())`, then runs `event.validate()?` and rejects with `AuditError::ValidationFailed` if `event.encode_canonical()?.as_slice() != payload`.

### 1.6 Symbol Disposition Audit (`crates/alfars-warehouse/src/audit.rs`) & Caller-First Table

An exhaustive audit of `crates/alfars-warehouse/src/audit.rs` (`1,151` LOC) confirmed **zero dead types, zero dead enum variants, and zero dead functions**. Only one item is retired:
- **Retired Re-Export**: `pub use alfars_contracts::domain_ids::audit::DecisionEventId;` (`audit.rs:13` and `alfars-warehouse/src/lib.rs:25`) is **not** re-exported by `alfars_audit::factor_decision`; downstream callers import `DecisionEventId` directly from L0b `alfars_contracts::domain_ids::audit`.
- **Deleted in Place (Stage 2)**: `crates/alfars-warehouse/src/audit.rs` is deleted and `pub mod audit;` / `pub use audit::{...};` are removed from `crates/alfars-warehouse/src/lib.rs`.

| `pub` Symbol | Concrete Production Callers (`crate/file:line`) |
|---|---|
| `FactorDecisionKind` (all `9` variants) | `crates/alfars-lab/src/factor_warehouse.rs:420,827–836,969–1016,2820–2938,5544–5553,6053–6162`, `crates/alfars-lab/src/factor_research.rs:1101`, `crates/alfars-py/src/factor_warehouse.rs:575–585` (`decision_token` maps all `9` variants) |
| `FactorDecisionEvent`, `FactorDecisionInput` | `crates/alfars-lab/src/factor_warehouse.rs:181,184,855,1074,1116,1728,2960`, `crates/alfars-mine/src/lib.rs:480` |
| `FactorDecisionEvent::issue` | `crates/alfars-lab/src/factor_warehouse.rs:855,1074` |
| `FactorDecisionEvent::validate` | Internal (`issue`, `encode_canonical`, `decode_canonical`, `replay_factor_decisions`), `crates/alfars-lab/src/factor_warehouse_nonevaluable.rs:1499,1502`, `crates/alfars-audit/tests/public_api_contract.rs` |
| `FactorDecisionEvent::encode_canonical` | `crates/alfars-lab/src/factor_warehouse.rs:1730` |
| `FactorDecisionEvent::decode_canonical` | `crates/alfars-lab/src/factor_warehouse.rs:2961`, `crates/alfars-mine/src/lib.rs:480` |
| `FamilyDecisionKind` (`Create`, `AddAlias`, `RevisePolicy`) | `crates/alfars-lab/src/factor_warehouse.rs:318,352,739` |
| `FamilyDecisionEvent`, `FamilyDecisionInput` | `crates/alfars-lab/src/factor_warehouse.rs:182,311,342,729,1117,1176,1752` |
| `FamilyDecisionEvent::issue` | `crates/alfars-lab/src/factor_warehouse.rs:311,342,729` |
| `FamilyDecisionEvent::validate` | Internal (`issue`, `encode_canonical`, `decode_canonical`, `replay_family_decisions`), symmetric public verification surface tested in `crates/alfars-audit/tests/public_api_contract.rs` |
| `FamilyDecisionEvent::encode_canonical` | `crates/alfars-lab/src/factor_warehouse.rs:1754` |
| `FamilyDecisionEvent::decode_canonical` | `crates/alfars-lab/src/factor_warehouse.rs:1176` |
| `FactorCurrentState` | `crates/alfars-lab/src/factor_warehouse.rs:361,434,604,749,888,952,1232,1677` |
| `replay_factor_decisions` | `crates/alfars-lab/src/factor_warehouse.rs:361,434,604,749,888,1232,1677` |
| `replay_family_decisions` | `crates/alfars-lab/src/factor_warehouse.rs:326,746,1234,1307,1680` |

---

## 2. `recon` — Post-Trade Plan-vs-Fills Gross Reconciliation

`recon` (`crates/alfars-audit/src/recon.rs`) absorbs the pure post-trade reconciliation kernel currently split across `crates/alfars-lab/src/scheduler.rs:4777–4879` (`run_reconcile`) and `crates/alfars-lab/src/records.rs:2976–2995` (`ExpectedFill`, `ExecutionReconcileReport`), consuming L0b `alfars_contracts::trading::exec::{Fill, FillStatus}` directly with **zero `alfars-executor` or L2 dependency**.

### 2.1 Public Types & Function

```rust
use alfars_contracts::trading::exec::{Fill, FillStatus};
use serde::{Deserialize, Serialize};

use crate::error::AuditError;

/// Plan target reference row required for gross fill reconciliation and fail-closed
/// reference-price slippage computation (`ref_price = value / quantity`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlanTargetRef {
    pub instrument: u64,
    pub quantity: f64,
    pub value: f64,
}

/// Expected fill projection retained verbatim in [`ExecutionReconcileReport`] for
/// `"reconcile:<json>"` wire compatibility (`crates/alfars-lab/src/records.rs:2978`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExpectedFill {
    pub instrument: u64,
    pub qty: f64,
}

/// Immutable post-trade plan-vs-fills reconciliation report.
///
/// Field names, order, and types are 100% wire-identical to legacy
/// `alfars_lab::records::ExecutionReconcileReport` and `PyExecutionReconcileReport`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionReconcileReport {
    pub plan_id: String,
    pub expected: Vec<ExpectedFill>,
    pub fills: Vec<Fill>,
    pub expected_qty: f64,
    pub actual_qty: f64,
    pub fill_rate: f64,
    pub slippage_bps: f64,
    pub deviation: f64,
    pub format_version: String,
    pub at: u64,
}

/// Reconciles executed `fills` against planned `targets` under gross aggregation and
/// fail-closed reference-price slippage rules (lab I-31).
pub fn reconcile_plan_fills(
    plan_id: impl Into<String>,
    targets: &[PlanTargetRef],
    fills: Vec<Fill>,
    format_version: impl Into<String>,
    at: u64,
) -> Result<ExecutionReconcileReport, AuditError>;
```

### 2.2 Mathematical & Fail-Closed Behavioral Contract (Lab I-31)

1. **Expected Projections & Gross Expected Quantity**:
   - Reject with `Err(AuditError::ValidationFailed)` if any target has `!t.quantity.is_finite()`.
   - Build `expected: Vec<ExpectedFill>` mapping each `t` in `targets` to `ExpectedFill { instrument: t.instrument, qty: t.quantity }`.
   - `expected_qty = sum_{t in targets} |t.quantity|`.
2. **Active Fill Filtering & Gross Actual Quantity**:
   - Select active fills `actual_fills` where `matches!(f.status, FillStatus::Filled | FillStatus::Partial { .. })`. `FillStatus::Rejected { .. }` fills are **excluded** from `actual_qty`, `deviation`, and `slippage_bps`, while the full original `fills: Vec<Fill>` vector is preserved verbatim on `ExecutionReconcileReport::fills`.
   - Reject with `Err(AuditError::ValidationFailed)` if any active fill has `!f.filled_qty.is_finite() || !f.price.is_finite()`.
   - `actual_qty = sum_{f in actual_fills} |f.filled_qty|`.
3. **Fill Rate**:
   - `fill_rate = if expected_qty > 0.0 { actual_qty / expected_qty } else { f64::NAN }`.
4. **Per-Instrument Signed-Net Deviation (Deterministic `BTreeMap`)**:
   - Accumulate `exp_map[e.instrument] += e.qty` over all `expected` rows and `act_map[f.instrument.as_u64()] += f.filled_qty` over all `actual_fills`.
   - Over the sorted union of instrument keys $K = \operatorname{keys}(\text{exp\_map}) \cup \operatorname{keys}(\text{act\_map})$:
     $$\text{deviation} = \sum_{k \in K} \left|\text{act\_map}[k] - \text{exp\_map}[k]\right|$$
   - Because `BTreeMap` iterates keys in strictly ascending `u64` order, summation order is 100% deterministic across runs and platforms.
5. **Fail-Closed Gross-Weighted Slippage (bps, Lab I-31)**:
   - Initialize `slip_num = 0.0`, `slip_den = 0.0`.
   - For each active fill `f` in `actual_fills`:
     1. Locate first matching target `t` in `targets` with `t.instrument == f.instrument.as_u64()`; if absent → `Err(AuditError::ValidationFailed)` (unknown instrument fill fails closed).
     2. If `t.quantity == 0.0 || !t.value.is_finite()` → `Err(AuditError::ValidationFailed)`.
     3. Compute `ref_price = t.value / t.quantity`; if `!ref_price.is_finite() || ref_price <= 0.0` → `Err(AuditError::ValidationFailed)`.
     4. Accumulate:
        $$\text{slip\_num} \mathrel{+}= |q_f| \cdot (p_f - p_{\text{ref}}), \qquad \text{slip\_den} \mathrel{+}= |q_f| \cdot p_{\text{ref}}$$
   - `slippage_bps = if slip_den > 0.0 { slip_num / slip_den * 10_000.0 } else { f64::NAN }`.

### 2.3 Downstream Wire & Python Compatibility (`alfars-lab` & `alfars-py`)

- **`crates/alfars-lab/src/records.rs:2976–2995`**: Deletes duplicate struct definitions of `ExpectedFill` and `ExecutionReconcileReport` and re-exports `pub use alfars_audit::recon::{ExecutionReconcileReport, ExpectedFill};`. Because `alfars_executor::Fill` is itself a re-export of L0b `alfars_contracts::trading::exec::Fill`, the Rust type and JSON schema are **100% identical**.
- **`crates/alfars-lab/src/scheduler.rs:4779` (`run_reconcile`)**: Slims to a thin JSON wrapper:
  1. Validates `inputs.len() == 2`, deserializes `StoredPlanJson` and `Vec<Fill>`.
  2. Projects `plan.targets` (`StoredTarget`) into `Vec<PlanTargetRef>`.
  3. Calls `alfars_audit::recon::reconcile_plan_fills(plan.plan_id, &targets, fills, plan.format_version, plan.at).map_err(|e| LabError::Internal(format!("reconcile failed (fail-closed, lab I-31): {e}")))?`.
  4. Serializes `report` via `serde_json::to_string(&report)` and returns `Ok(format!("reconcile:{artifact}"))` — preserving byte-identical `"reconcile:<json>"` artifact framing consumed by `crates/alfars-lab/src/lib.rs:2491`.
- **`crates/alfars-py/src/backtest_records.rs:719–757` (`PyExecutionReconcileReport`)**: Holds `pub inner: alfars_audit::recon::ExecutionReconcileReport` (type-identical to `alfars_lab::records::ExecutionReconcileReport`), serving both `lab.result(reconcile_task_id)` (`crates/alfars-py/src/conversions.rs:435`) and Stage 3 standalone `alfars.reconcile_plan_fills(...)`.

### 2.4 Caller-First Audit (`recon`)

| `pub` Symbol | Concrete Production Callers (`crate/file:line`) |
|---|---|
| `PlanTargetRef` | `crates/alfars-lab/src/scheduler.rs:4779` (`run_reconcile`), `crates/alfars-py/src/audit.rs` (Stage 3 `reconcile_plan_fills`) |
| `ExpectedFill` | `ExecutionReconcileReport::expected`, `crates/alfars-lab/src/records.rs:2978` (re-export), `crates/alfars-lab/src/scheduler.rs:4779` |
| `ExecutionReconcileReport` | `crates/alfars-lab/src/records.rs:2984` (re-export), `crates/alfars-lab/src/lib.rs:227,2491`, `crates/alfars-lab/src/scheduler.rs:4779`, `crates/alfars-py/src/backtest_records.rs:722`, `crates/alfars-py/src/conversions.rs:435`, `crates/alfars-py/src/audit.rs` (Stage 3 `reconcile_plan_fills`) |
| `reconcile_plan_fills` | `crates/alfars-lab/src/scheduler.rs:4779` (`run_reconcile`), `crates/alfars-py/src/audit.rs` (Stage 3 `reconcile_plan_fills`) |

---

## 3. Future Extensions (Do Not Implement Yet)

Per the Caller-First discipline, the following capabilities have **zero live production callers** in ADR-017 Stages 1–3 and MUST NOT be implemented as speculative `pub` APIs ahead of real demand:

1. **Asymmetric Cryptographic Signing (Ed25519 / KMS) Behind `SignerHandle`**: Replacing the monotonic `SignatureId(seq)` placeholder with verifiable Ed25519 / hardware-KMS signatures and key-rotation verification once an external key-management boundary exists.
2. **WAL-Backed `TrialLedger` Migration (`crates/alfars-lab/src/trial_ledger.rs`)**: `TrialLedger` depends on L2 `alfars-diag` and `alfars-risk` statistics; migrating its persistence from `CheckpointStore` snapshots to L1 `WalStore` (or a domain-neutral `AuditPayload::Structured` envelope) belongs to the upcoming `alfars-lab` L3 decomposition ADR.
3. **Batched / Explicit-Sync WAL Writes & Cursor-Paginated WAL Replay**: Reintroducing `AuditWalLog::{append_batch_signed, sync, replay}` only when a concrete high-throughput batching writer or streaming out-of-process audit tailer exists in production.
4. **TTL / Regulatory Retention Expiration & Consumer Lag Checkpoints**: Reintroducing `RetentionKind::{Ttl, Regulatory}`, `ArchiveResult`, `IntegrityReport`, or `ConsumerProgress` only when an automated retention sweeper or asynchronous multi-consumer audit pipeline requires them.
5. **Release Acceptance & Paginated Warehouse Replay (`PpAcceptance`, `replay_w3_decision_history`)**: Permanently deferred to sibling L3 `alfars-lab` and `alfars-warehouse` ADRs so Depth-0 `alfars-audit` preserves its zero-L2, zero-sibling-L3, and *"never decides"* invariants.
