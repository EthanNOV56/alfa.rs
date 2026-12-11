# `alfars-audit` Hash-Chained WAL, Decision Replay, UTC Coverage, Reconciliation & Pure-Python Oracle

> Layer: **L3 Business / Governance & Audit Plane (`alfars-audit`, Depth-0 L3 Leaf)** · Governing ADR: [ADR-017](../../../decisions/ADR-017-l3-governance-audit-plane-decomposition.md) · Architecture: [alfars-audit.md](../../../architecture/modules/l3/alfars-audit.md) · Upstream L1 WAL: [hash-chained-wal-and-recovery.md](../../l1/alfars-persistence/hash-chained-wal-and-recovery.md) · Upstream L0a Codec: [bounded-codec.md](../../l0/alfars-core/bounded-codec.md)

This document specifies the exact cryptographic framing, deterministic state-machine replay, dual-layer crash-recovery invariants, UTC calendar-day projection, post-trade reconciliation arithmetic, and independent pure-Python verification oracle for `crates/alfars-audit`:

1. **Section 1 (`factor_decision`)**: Domain-separated big-endian canonical binary framing, bit-for-bit SHA-256 equivalence proof between L0a `Sha256Sink` and `sha2::Sha256`, complete transition validity tables for `FactorDecisionKind` (v1 & v2) and `FamilyDecisionKind`, and 1-based deterministic chain replay.
2. **Section 2 (`wal_log` + `engine`)**: Two-layer separation between L1 `WalStore` physical SHA-256 frames and L3 `AuditWalLog` canonical JSON logical envelopes, write-ahead commit ordering in `AuditEngine::with_wal`, $O(1)$ `verify_artifact_promotion`, and torn-tail recovery (`ReadWriteRecoverTail`) vs. fail-closed forensic verification (`ReadOnlyStrict` / `ReadWriteStrict` / `verify_chain`).
3. **Section 3 (`state` + `query`)**: Root-cause resolution of `DEBT-044` via exact UTC projection `at.date_in(MarketTz::Utc)`, microsecond boundary semantics, monotonic temporal authority, non-zero `AuditResult::query_at`, and explicit lock-poison propagation.
4. **Section 4 (`recon`)**: Gross plan-vs-fills aggregation, `Filled | Partial` filtering, per-instrument signed net $L_1$ deviation, fail-closed reference-price derivation (`lab I-31`), and volume-weighted slippage bps preserving exact `price - ref_price` sign convention.
5. **Section 5 (Oracle)**: Independent stdlib-only pure-Python verification oracle (`py-alfars/tests/oracles/audit_governance_oracle.py`) and exact acceptance tolerance matrix.

> **"Never Decides" Boundary**: Every algorithm below records, validates, hashes, replays, or reconciles immutable facts. None evaluates operational release gates, mutates warehouse registries, or executes L2 quantitative compute kernels.

---

## 1. Factor & Family Decision Canonical Hashing and Deterministic State-Machine Replay (`factor_decision`)

Vertically absorbed from `crates/alfars-warehouse/src/audit.rs` (`1,151` LOC) under ADR-017 Stage 2, `alfars_audit::factor_decision` owns canonical event identity (`DecisionEventId`), payload fingerprinting (`deterministic_fingerprint`), transition validation, and deterministic multi-entity state replay for both `FactorDecisionEvent` and `FamilyDecisionEvent`, with zero direct `sha2` or `serde_json` dependencies.

### 1.1 Exact Binary Domain-Separated Canonical Framing

Every cryptographic digest is computed over an unambiguous, injective, big-endian byte stream built from six primitive encoders:

| Primitive | Exact Byte Representation | Notes |
|---|---|---|
| `domain(tag)` | Raw ASCII bytes of `tag` ending in `0x00` | Unprefixed leading domain separator; prevents cross-type collisions |
| `u16(v)` | `v.to_be_bytes()` (`2` bytes, big-endian) | Used for `format_version` and enum tags |
| `u64(v)` | `v.to_be_bytes()` (`8` bytes, big-endian) | Used for `sequence`, `at_micros`, and vector/string lengths |
| `string(s)` | `u64(s.len()) \|\| s.as_bytes()` | Length is exact UTF-8 **byte** length (never Unicode scalar count) |
| `strings(xs)` | `u64(xs.len()) \|\| string(xs[0]) \|\| ... \|\| string(xs[m-1])` | Preserves caller-supplied element order |
| `option_string(opt)` | `0x00` (`None`) or `0x01 \|\| string(s)` (`Some(s)`) | 1-byte discriminant makes `None` vs. `Some("")` injective |
| `option_u16(opt)` | `0x00` (`None`) or `0x01 \|\| u16(v)` (`Some(v)`) | 1-byte discriminant makes `None` vs. `Some(0)` injective |

#### Four Domain Separation Tags

| Event Type | Digest Field | Exact Domain Tag (Raw Bytes) | Stream Prefix |
|---|---|---|---|
| `FactorDecisionEvent` | `id` (`DecisionEventId`) | `b"alfars.factor-decision-event\0"` (`29` B) | `domain \|\| encode_factor_event(e)` |
| `FactorDecisionEvent` | `deterministic_fingerprint` | `b"alfars.factor-decision-event-payload\0"` (`37` B) | `domain \|\| string(e.id.as_str()) \|\| encode_factor_event(e)` |
| `FamilyDecisionEvent` | `id` (`DecisionEventId`) | `b"alfars.family-decision-event\0"` (`29` B) | `domain \|\| encode_family_event(e)` |
| `FamilyDecisionEvent` | `deterministic_fingerprint` | `b"alfars.family-decision-event-payload\0"` (`37` B) | `domain \|\| string(e.id.as_str()) \|\| encode_family_event(e)` |

#### Exact Field Order — `encode_factor_event(event)` (`format_version` 1 & 2)

| # | Field | Primitive Encoder | Format Version Scope |
|---|---|---|---|
| 1 | `format_version` | `u16(event.format_version)` (`1` or `2`) | v1, v2 |
| 2 | `release_id` | `string(event.release_id.as_str())` | v1, v2 |
| 3 | `sequence` | `u64(event.sequence)` | v1, v2 |
| 4 | `predecessor_event_id` | `option_string(event.predecessor_event_id)` | v1, v2 |
| 5 | `value_id` | `option_string(event.value_id)` | v1, v2 |
| 6 | `performance_id` | `option_string(event.performance_id)` | v1, v2 |
| 7 | `family_id` | `option_string(event.family_id)` | v1, v2 |
| 8 | `policy_id` | `option_string(event.policy_id)` | v1, v2 |
| 9 | `cohort_id` | `option_string(event.cohort_id)` | v1, v2 |
| 10 | `attempt_id` | `option_string(event.attempt_id)` | v1, v2 |
| 11 | `from_lifecycle` | `option_u16(event.from_lifecycle.map(lifecycle_tag))` | v1, v2 |
| 12 | `to_lifecycle` | `u16(lifecycle_tag(event.to_lifecycle))` | v1, v2 |
| 13 | `from_freshness` | `option_u16(event.from_freshness.map(freshness_tag))` | v1, v2 |
| 14 | `to_freshness` | `u16(freshness_tag(event.to_freshness))` | v1, v2 |
| 15 | `decision` | `u16(decision_tag(event.decision))` | v1, v2 |
| 16 | `admission_rejections` | `u64(len) \|\| u16(rejection_rank(r_0)) \|\| ... \|\| u16(rejection_rank(r_{k-1}))` | v1, v2 |
| 17 | `evidence_fingerprints` | `strings(&event.evidence_fingerprints)` | v1, v2 |
| 18 | `actor` | `string(&event.actor)` | v1, v2 |
| 19 | `reason` | `string(&event.reason)` | v1, v2 |
| 20 | `at_micros` | `u64(event.at_micros)` | v1, v2 |
| 21 | `phase_one_incomplete_fingerprint` | `option_string(event.phase_one_incomplete_fingerprint.as_deref())` | **v2 ONLY** (omitted completely when `format_version == 1`) |

> **Binary vs. JSON Field Placement Invariant (`format_version` 1 vs. 2)**:
> - On the **JSON wire** (`FactorDecisionEvent`, `#[serde(deny_unknown_fields)]`), `phase_one_incomplete_fingerprint` is declared at struct field position 8 (between `performance_id` and `family_id`) with `#[serde(default, skip_serializing_if = "Option::is_none")]`, so v1 JSON omits the key completely while v2 JSON serializes it between `performance_id` and `family_id`.
> - On the **binary hash stream** (`encode_factor_event`), `phase_one_incomplete_fingerprint` is appended strictly **at position 21 (after `at_micros`)** only when `format_version == 2`, guaranteeing zero digest perturbation for persisted v1 events.

#### Exact Field Order — `encode_family_event(event)` (`format_version == 1`)

| # | Field | Primitive Encoder |
|---|---|---|
| 1 | `format_version` | `u16(event.format_version)` (`1`) |
| 2 | `family_id` | `string(event.family_id.as_str())` |
| 3 | `sequence` | `u64(event.sequence)` |
| 4 | `predecessor_event_id` | `option_string(event.predecessor_event_id)` |
| 5 | `alias_id` | `option_string(event.alias_id)` |
| 6 | `prior_policy_id` | `option_string(event.prior_policy_id)` |
| 7 | `policy_id` | `string(event.policy_id.as_str())` |
| 8 | `decision` | `u16(family_decision_tag(event.decision))` |
| 9 | `actor` | `string(&event.actor)` |
| 10 | `reason` | `string(&event.reason)` |
| 11 | `at_micros` | `u64(event.at_micros)` |

#### Canonical `u16` Enum Tag Tables

| Enum Type | Variant $\mapsto$ `u16` Tag |
|---|---|
| `FactorLifecycle` (`lifecycle_tag`) | `Sandbox = 0`, `Candidate = 1`, `Registered = 2`, `Rejected = 3`, `Retired = 4`, `Invalidated = 5` |
| `FactorFreshness` (`freshness_tag`) | `Valid = 1`, `Due = 2`, `Invalid = 3` *(1-based; `0` unused)* |
| `FactorDecisionKind` (`decision_tag`) | `Reserve = 1`, `Register = 2`, `Reject = 3`, `MarkDue = 4`, `Revalidate = 5`, `ConfirmValid = 6`, `ConfirmDue = 7`, `Invalidate = 8`, `Retire = 9` |
| `FamilyDecisionKind` (`family_decision_tag`) | `Create = 1`, `AddAlias = 2`, `RevisePolicy = 3` |
| `FactorAdmissionRejection` (`rejection_rank`) | `MultipleTestingNotSelected = 1`, `HoldoutNotFresh = 2`, `MinimumEffectNotMet = 3`, `PowerNotAdequate = 4` |

### 1.2 Bit-for-Bit Identity Proof: L0a `Sha256Sink` vs. Direct `sha2::Sha256`

Pre-ADR-017 `crates/alfars-warehouse/src/audit.rs` materialized the canonical framing into a heap `Vec<u8>` (`Canonical(Vec<u8>)`) and computed `format!("{:x}", sha2::Sha256::digest(&buf))`. Under ADR-017, `crates/alfars-audit/src/factor_decision.rs` replaces `Canonical(Vec<u8>)` with a zero-buffer streaming encoder wrapping L0a `alfars_core::codec::canonical_json::Sha256Sink` (eliminating `sha2` from `crates/alfars-audit/Cargo.toml`).

**Proposition (Bit-Exact Digest Equivalence)**: For any `FactorDecisionEvent` (v1 or v2) or `FamilyDecisionEvent` whose canonical byte stream $B = b_1 \| b_2 \| \dots \| b_k$ satisfies $\sum_{j=1}^k |b_j| \le 2^{64} - 1$, streaming $b_1, \dots, b_k$ through `Sha256Sink` and formatting with `Sha256Hex::from_bytes` yields the **exact same 64-byte ASCII lowercase hex string** as `format!("{:x}", sha2::Sha256::digest(&B))`.

*Proof*:
1. **Identical initial state**: `Sha256Sink::new()` (`crates/alfars-core/src/codec/canonical_json.rs:140-145`) initializes `hasher: sha2::Sha256::new(), length: 0` — the exact FIPS 180-4 SHA-256 IV $H^{(0)}$ used by `Sha256::digest`.
2. **Exact chunk absorption**: On every `io::Write::write(&mut self, b_j)` call (`canonical_json.rs:164-173`), `Sha256Sink` verifies `self.length.checked_add(b_j.len() as u64)` (failing closed with `FileTooLarge` rather than truncating on `u64` overflow), calls `self.hasher.update(b_j)` on the exact input slice `b_j`, and returns `Ok(b_j.len())` (never short-writing).
3. **Merkle-Damgård streaming associativity**: Because SHA-256 absorbs inputs into its 64-byte compression block buffer strictly sequentially and appends the bit-length padding only on `finalize()`, for any partition $B = b_1 \| \dots \| b_k$:
   $$\operatorname{Finalize}\!\Big(\operatorname{Update}\big(\dots \operatorname{Update}(H^{(0)}, b_1) \dots, b_k\big)\Big) = \operatorname{Finalize}\!\big(\operatorname{Update}(H^{(0)}, B)\big) \in \{0, \dots, 255\}^{32}$$
   Thus `Sha256Sink::finish()` (`canonical_json.rs:149-154`) returns the identical `[u8; 32]` digest byte array.
4. **Identical lowercase hex encoding**: `Sha256Hex::<()>::from_bytes(digest).into_inner()` (`crates/alfars-core/src/ids/digest.rs:85-96`) maps each byte `x` to `HEX[x >> 4]` followed by `HEX[x & 0x0f]` using `b"0123456789abcdef"`, which is identical to `LowerHex` (`format!("{:x}", digest)`).
5. **Memory & safety improvement**: Streaming eliminates the $O(|B|)$ intermediate `Vec<u8>` allocation ($O(1)$ working memory inside `Sha256Sink`) while enforcing checked byte-count arithmetic. $\blacksquare$

**Canonical JSON Wire Parity (`encode_canonical` / `decode_canonical`)**:
- `encode_canonical(&self)` validates `self.validate()?` and delegates to L0a `canonical_json_to_vec_bounded(self, MAX_DECISION_EVENT_BYTES)` (eliminating direct `serde_json` from `alfars-audit`). Because `canonical_json_to_vec_bounded` serializes via compact `serde_json` in struct field declaration order, output bytes are bit-identical to pre-ADR-017 `serde_json::to_vec(self)`.
- `decode_canonical(payload)` parses via L0a `deserialize_json_bounded(payload, limits)` (enforcing byte length, nesting depth, and strict duplicate-key rejection), invokes `event.validate()?`, and asserts `event.encode_canonical()?.as_slice() == payload` — failing closed on whitespace, reordered keys, unknown fields (`#[serde(deny_unknown_fields)]`), or non-canonical formatting.

### 1.3 Complete State-Transition Graph & Per-Event Validation Rules

#### Global Per-Event Invariants (`FactorDecisionEvent::validate`)

Every `FactorDecisionEvent` must satisfy **all** of the following before acceptance or replay (any violation returns `Err(AuditError::ValidationFailed)`):

1. **Header & Temporal Positivity**: `format_version in {1, 2}`, **`sequence >= 1`** (`sequence == 0` is explicitly rejected), **`at_micros >= 1`** (`at_micros == 0` is rejected), and paired prior-state presence `from_lifecycle.is_some() == from_freshness.is_some()`.
2. **Canonical Non-Empty Text (`actor`, `reason`)**: `!s.is_empty() && s.trim() == s && !s.chars().any(char::is_control)`.
3. **Rejection Reason Ordering (`admission_rejections`)**:
   - Non-empty **iff** `decision == FactorDecisionKind::Reject`.
   - Strictly ascending by `rejection_rank` ($1 < 2 < 3 < 4$): no duplicates and no out-of-order reasons (`rank <= prior_rank` fails closed).
4. **Evidence Fingerprints (`evidence_fingerprints`)**:
   - Empty **iff** `decision == FactorDecisionKind::Reserve`; non-empty for all 8 other decisions.
   - Upper bound: `len <= 8` when `format_version == 1`, `len <= 9` when `format_version == 2`.
   - Every element is a valid 64-char lowercase SHA-256 hex digest (`0-9`, `a-f`), and all elements are pairwise distinct (`BTreeSet` uniqueness; element order is preserved as supplied).
5. **Format-Version / Incomplete-Phase-One Coupling**:
   - `(format_version = 1, phase_one_incomplete_fingerprint = None)` $\implies$ `incomplete = false`.
   - `(format_version = 2, phase_one_incomplete_fingerprint = Some(fp))` is valid **iff** `decision == Reject`, `performance_id.is_none()`, `cohort_id.is_some()`, `evidence_fingerprints.contains(fp)`, and `is_valid_sha256_hex(fp)` $\implies$ `incomplete = true`.
   - All other pairs (`(1, Some(_))`, `(2, None)`, or v2 on any non-`Reject` decision) fail closed.
6. **Admission Evidence Completeness Predicate**:
   $$\text{admission\_evidence}(e) \;\equiv\; e.\text{value\_id}.\text{is\_some}() \;\land\; \big(e.\text{performance\_id}.\text{is\_some}() \lor \text{incomplete}\big) \;\land\; e.\text{family\_id}.\text{is\_some}() \;\land\; e.\text{policy\_id}.\text{is\_some}() \;\land\; e.\text{attempt\_id}.\text{is\_some}()$$
   Required to be `true` for `{Register, Reject, MarkDue, Revalidate, ConfirmValid, ConfirmDue}`; optional for `{Reserve, Invalidate, Retire}`.
7. **Cryptographic Self-Consistency**: `self.id == self.computed_id()?` and `self.deterministic_fingerprint == self.computed_fingerprint()`.

#### `FactorDecisionKind` State-Transition Graph

```mermaid
stateDiagram-v2
    [*] --> Candidate_Valid: "Reserve [seq=1, pred=None]"
    Candidate_Valid --> Registered_Valid: "Register [attempt=ev.attempt]"
    Candidate_Valid --> Rejected_Valid: "Reject [attempt=None, v1 or v2]"
    Candidate_Valid --> Invalidated_Invalid: "Invalidate [preserve attempt]"

    Registered_Valid --> Registered_Valid: "ConfirmValid [attempt=ev.attempt]"
    Registered_Valid --> Registered_Due: "MarkDue [preserve attempt]"
    Registered_Due --> Registered_Due: "ConfirmDue [attempt=ev.attempt]"
    Registered_Due --> Registered_Valid: "Revalidate [attempt=ev.attempt]"

    Registered_Valid --> Invalidated_Invalid: "Invalidate [preserve attempt]"
    Registered_Due --> Invalidated_Invalid: "Invalidate [preserve attempt]"
    Registered_Valid --> Retired_Valid: "Retire [freshness preserved: Valid]"
    Registered_Due --> Retired_Due: "Retire [freshness preserved: Due]"

    Rejected_Valid --> [*]
    Invalidated_Invalid --> [*]
    Retired_Valid --> [*]
    Retired_Due --> [*]
```

#### Complete Transition Validity Table — `FactorDecisionKind` (All 9 Variants)

| `FactorDecisionKind` | Tag | Required `(from_lifecycle, from_freshness)` | Required `(to_lifecycle, to_freshness)` | Sequence & Predecessor Rule | Admission Evidence | `evidence_fingerprints` | `admission_rejections` | `current_admission_attempt_id` After `apply_factor_transition` |
|---|---|---|---|---|---|---|---|---|
| `Reserve` | `1` | `(None, None)` | `(Candidate, Valid)` | `seq == 1`, `pred == None` *(per-event + replay)* | Optional | Must be empty (`0`) | Must be empty | `None` |
| `Register` | `2` | `(Some(Candidate), Some(Valid))` | `(Registered, Valid)` | `seq == prev + 1 >= 2`, `pred == Some(prev.id)` *(replay)* | **Required** | `1..=8` unique SHA-256 | Must be empty | `event.attempt_id` |
| `Reject` | `3` | `(Some(Candidate), Some(Valid))` | `(Rejected, Valid)` | `seq == prev + 1 >= 2`, `pred == Some(prev.id)` *(replay)* | **Required** *(v2 allows `performance_id == None` with `incomplete`)* | `1..=8` (v1) or `1..=9` (v2, must contain `fp`) | **Non-empty**, strictly ascending rank | `None` |
| `MarkDue` | `4` | `(Some(Registered), Some(Valid))` | `(Registered, Due)` | `seq == prev + 1 >= 2`, `pred == Some(prev.id)` *(replay)* | **Required** | `1..=8` unique SHA-256 | Must be empty | **Preserved** (`prior_attempt`) |
| `Revalidate` | `5` | `(Some(Registered), Some(Due))` | `(Registered, Valid)` | `seq == prev + 1 >= 2`, `pred == Some(prev.id)` *(replay)* | **Required** | `1..=8` unique SHA-256 | Must be empty | `event.attempt_id` |
| `ConfirmValid` | `6` | `(Some(Registered), Some(Valid))` | `(Registered, Valid)` | `seq == prev + 1 >= 2`, `pred == Some(prev.id)` *(replay)* | **Required** | `1..=8` unique SHA-256 | Must be empty | `event.attempt_id` |
| `ConfirmDue` | `7` | `(Some(Registered), Some(Due))` | `(Registered, Due)` | `seq == prev + 1 >= 2`, `pred == Some(prev.id)` *(replay)* | **Required** | `1..=8` unique SHA-256 | Must be empty | `event.attempt_id` |
| `Invalidate` | `8` | `(Some(Candidate \| Registered), Some(Valid \| Due))` | `(Invalidated, Invalid)` | `seq == prev + 1 >= 2`, `pred == Some(prev.id)` *(replay)* | Optional | `1..=8` unique SHA-256 | Must be empty | **Preserved** (`prior_attempt`) |
| `Retire` | `9` | `(Some(Registered), Some(f))`, `f in {Valid, Due}` | `(Retired, f)` (`from_freshness == Some(to_freshness)`) | `seq == prev + 1 >= 2`, `pred == Some(prev.id)` *(replay)* | Optional | `1..=8` unique SHA-256 | Must be empty | **Preserved** (`prior_attempt`) |

*(Terminal absorbing states: `(Rejected, Valid)`, `(Invalidated, Invalid)`, `(Retired, Valid)`, and `(Retired, Due)` admit zero outgoing transitions. `FactorLifecycle::Sandbox` carries tag `0` in `lifecycle_tag` for L0b enum exhaustiveness but has no valid transition into or out of the decision ledger.)*

#### Complete Transition Validity Table — `FamilyDecisionKind` (All 3 Variants)

Global per-event invariants (`FamilyDecisionEvent::validate`): `format_version == 1`, `sequence >= 1`, `at_micros >= 1`, canonical non-empty `actor` & `reason`, and `id == computed_id()? && deterministic_fingerprint == computed_fingerprint()`.

| `FamilyDecisionKind` | Tag | Per-Event `sequence` & `predecessor_event_id` | `alias_id` | `prior_policy_id` vs. `policy_id` | Replay State Transition (`current_policy`) |
|---|---|---|---|---|---|
| `Create` | `1` | `seq == 1`, `pred == None` | Must be `None` | `prior_policy_id == None` | Requires `current_policy == None`; sets `Some(event.policy_id)` |
| `AddAlias` | `2` | `seq >= 2`, `pred == Some(_)` | Must be `Some(_)` | `prior_policy_id == Some(event.policy_id)` | Requires `current_policy == Some(event.policy_id)` and `prior_policy_id == current_policy`; preserves `current_policy` |
| `RevisePolicy` | `3` | `seq >= 2`, `pred == Some(_)` | Must be `None` | `prior_policy_id == Some(p)` with `p != event.policy_id` | Requires `prior_policy_id == current_policy`; updates `current_policy = Some(event.policy_id)` |

### 1.4 Multi-Entity Deterministic Replay & Hash-Chain Linkage

Both `replay_factor_decisions(&[FactorDecisionEvent])` and `replay_family_decisions(&[FamilyDecisionEvent])` are pure, permutation-invariant, idempotent folds over an arbitrarily ordered slice of decision events:

1. **Validate & Idempotent Deduplicate**:
   - Insert every validated event into `unique: BTreeMap<DecisionEventId, Event>`.
   - If `event.id` already exists and `existing == event`: exact duplicate is idempotently ignored (allowing safe union of overlapping warehouse pages).
   - If `event.id` already exists and `existing != event`: fail closed with `AuditError::ValidationFailed`.
2. **Deterministic Entity Partition**:
   - Group `unique.into_values()` into `BTreeMap<FactorReleaseId, Vec<_>>` (or `BTreeMap<HypothesisFamilyId, Vec<_>>`). Output vector order is strictly sorted ascending by entity ID regardless of input order.
3. **Deterministic Per-Entity Chain Sort**:
   - Sort each entity's chain by `(event.sequence ASC, event.id ASC)`.
4. **Strict 1-Based Contiguous Hash-Chain & Monotonicity Verification**:
   For each `(index, event)` in `chain.iter().enumerate()`:
   - **1-Based Sequence Rule**: Compute `expected_sequence = u64::try_from(index)?.checked_add(1)?` (i.e., $1, 2, \dots, L$).
     - Genesis (`index == 0`): requires `event.sequence == 1` and `event.predecessor_event_id == None` (plus `from_lifecycle == None && from_freshness == None` for factors, or `current_policy == None` for families).
     - Link step (`index >= 1`): requires `event.sequence == prev.sequence + 1` and `event.predecessor_event_id == Some(prev.id)`.
     - **Fork / Gap Rejection**: If two distinct events fork at the same `(entity_id, sequence = s)`, sorting places them consecutively; the second event has `event.sequence == s != s + 1`, failing closed immediately. Any missing sequence number also fails `event.sequence != expected_sequence`.
     - **1-Based vs. 0-Based Sequence Distinction**: Decision ledgers (`FactorDecisionEvent`, `FamilyDecisionEvent`) are strictly **1-based** (`sequence == 0` fails closed; `sequence == 1` is genesis with `predecessor_event_id == None`), whereas `AuditEngine` / `AuditWalLog` event logs (Section 2) are strictly **0-based** (`EventId(0)` / `WalSeq(0)` is genesis with `prev == None`).
   - **Monotonic Timestamp Check**: Require `event.at_micros >= prior_at` (non-decreasing; any timestamp regression `event.at_micros < prior_at` fails closed).
   - **State Continuity (Factors)**: Require `event.from_lifecycle == state.lifecycle` and `event.from_freshness == state.freshness`, then update via `apply_factor_transition`.

- **Complexity**: For $E$ input events across $R$ distinct entities, time is $O(E \log E)$ and auxiliary space is $O(E)$.

---

## 2. Dual-Layer Hash-Chained WAL & `AuditEngine::with_wal` Crash-Recovery Invariants (`wal_log` + `engine`)

`alfars_audit::wal_log` and `alfars_audit::engine` close the [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md) Stage 3b handoff gap by wiring `AuditWalLog` directly into `AuditEngine::with_wal` while preserving strict L1/L3 separation (zero `std::fs` and zero binary frame encoding inside `alfars-audit`).

### 2.1 Dual-Layer Cryptographic & Logical Separation

```mermaid
flowchart TB
    subgraph L3["L3 Logical Governance Plane (alfars-audit::{engine, state, wal_log} · Zero std::fs)"]
        ENG["AuditEngine::with_wal / append / record_artifact_promotion"]
        INV["Logical Chain Invariants: EventId(0..k), prev=Some(k-1), canonical actor, Payload validate"]
        ENV["AuditWalEnvelope { format_version: 1, event: SignedAuditEvent }"]
        CODEC["L0a Bounded Codecs: canonical_json_to_vec_bounded & deserialize_json_bounded (depth <= 64, no dup keys)"]
        ENG --> INV --> ENV --> CODEC
    end

    subgraph L1["L1 Physical Storage Plane (alfars-persistence::wal::WalStore)"]
        LOCK["ExclusiveFileLock (wal_file.lock for RW; lock-free ReadOnlyStrict) + O_NOFOLLOW"]
        FRAME["16B Header (AFWAL001) + 84B Frame Overhead (WFRM | ver | flg | seq_LE | len_LE | prev_hash | payload | frame_hash)"]
        HASH["SHA-256 Chain: H_i = SHA256('alfars.wal.frame.v1\\0' || ver || flg || seq || len || H_{i-1} || payload)"]
        SYNC["Rollback set_len on partial write + EveryWrite sync_all + healthy latch"]
        LOCK --> FRAME --> HASH --> SYNC
    end

    CODEC -- "opaque payload &[u8] (<= 1 MiB)" --> L1
```

| Concern | L1 Physical Layer (`alfars_persistence::wal::WalStore`) | L3 Logical Layer (`alfars_audit::wal_log::AuditWalLog`) |
|---|---|---|
| **Sequence Domain** | 0-based `WalSeq(0, 1, ..., k-1)` | Lockstep 0-based `EventId(0, 1, ..., k-1)` with `event.event_id == EventId(record.seq.0)` |
| **Chain Linkage** | 32-byte `prev_hash` (`0x00^32` for `seq == 0`; `H_{k-1}` for `seq == k`) | `event.prev`: `None` for `seq == 0`; `Some(EventId(k - 1))` for `seq == k` |
| **Integrity Scope** | Domain-separated SHA-256 over `(domain, ver, flg, seq, len, prev_hash, payload)` where domain is `b"alfars.wal.frame.v1\0"` | `AuditWalEnvelope` `format_version == 1`, `#[serde(deny_unknown_fields)]`, bounded canonical JSON (`max_frame_payload_bytes = 1 MiB`, `max_file_bytes = 64 MiB`, `max_json_depth = 64`, duplicate-key rejection) |
| **Business Validation** | None (payload is opaque `&[u8]`) | Non-empty canonical UTF-8 `actor` (`!empty && trim == self && !contains('\0')`), signer enabled check, `PromotionBinding::validate()` for `ArtifactPromotion`, canonical schema/JSON validation for `Structured` |
| **OS & Disk I/O** | 100% owner (`UnixStableDirectory`/`WindowsStableDirectory`, `0o600`, `ExclusiveFileLock`, `set_len`, `sync_all`) | Zero `std::fs` calls; delegates exclusively to `WalStore` |

**Why Both Layers Are Required**: L1 guarantees physical byte immutability, ordering, and crash-boundary isolation *before* any JSON parser touches untrusted disk bytes. L3 guarantees schema conformance, signer enforcement, logical `EventId`/`prev` continuity, and domain payload invariants — rejecting even a physically valid L1 WAL frame whose payload violates `AuditWalEnvelope` or business semantics.

### 2.2 Write-Ahead Commit Ordering in `AuditEngine::with_wal`

`AuditState` is `pub(crate)` (encapsulated inside `alfars-audit`) and holds `wal: Option<AuditWalLog>` alongside `events: Vec<SignedAuditEvent>`, `next_event: u64`, and `now: u64`.

#### Startup & Recovery Hydration (`AuditEngine::with_wal(clock, signer, wal_config)`)

1. Open `AuditWalLog::open(wal_config)`:
   - Rejects `max_json_depth == 0` fail-closed.
   - Calls `WalStore::open(config.wal)`: validates absolute normalized path & size bounds, acquires `<file>.lock` (for RW modes), scans and cryptographically verifies every frame from byte offset `16` to EOF, and applies tail recovery **only** if `WalOpenMode::ReadWriteRecoverTail`.
   - When `report.valid_frames > 0`, calls `validate_entire_logical_chain(report.valid_frames)`: replays all `0..valid_frames` frames from `WalSeq(0)` and verifies every L3 envelope version, bounded JSON decode, actor, `EventId(idx)`, `prev`, and payload invariant.
   - Any lock contention (`PersistenceError::Busy`), corruption (`WalCorruption`), or logical failure aborts construction before returning an engine handle.
2. Hydrate in-memory `AuditState` atomically from the verified replay vector `replayed`:
   - `events` $\leftarrow$ `[r.event for r in replayed]`
   - `next_event` $\leftarrow$ `replayed.len() as u64` (identical to `wal.next_event_id().0`)
   - `now` $\leftarrow$ `max(clock.now().0, replayed.last().map_or(0, |r| r.event.at.0))` (monotonic high-water mark so post-recovery timestamps never regress behind durable WAL history)
   - `wal` $\leftarrow$ `Some(log)`

#### Three-Phase Write-Ahead Append Protocol (`AuditState::append_inner`)

All mutating engine methods (`append`, `record_artifact_promotion`, and `AuditSinkHandle::append`) acquire `lock_state(&self.state)?` (failing closed if poisoned) and execute strictly in **Validate $\to$ Persist WAL $\to$ Mutate Memory** order:

1. **Phase 1 — Validate & Stage (Zero Mutation)**:
   - Require `self.signer_enabled == true` (else `Err(AuditError::UnsignedEvent)`).
   - Validate canonical non-empty `actor` and payload invariants (`PromotionBinding::validate()` for `ArtifactPromotion`; canonical non-empty `schema` + bounded valid JSON for `Structured`; else `Err(AuditError::ValidationFailed)`).
   - Compute candidate event fields without modifying `self`:
     - `event_id = EventId(self.next_event)`
     - `signature = SignatureId(self.next_event)`
     - `prev = self.events.last().map(|e| e.event_id)`
     - `next_now = self.now.checked_add(1)` (else `Err(AuditError::Internal(...))`), `at = Timestamp(next_now)`
     - `candidate = SignedAuditEvent { event_id, kind, at, actor, payload, signature, prev }`
2. **Phase 2 — Durable Write-Ahead Persist (When `self.wal` is `Some(wal)`)**:
   - Invoke `wal.append_signed(&candidate)`.
   - Inside `AuditWalLog::append_signed`: re-checks logical invariants, serializes `AuditWalEnvelope` via `canonical_json_to_vec_bounded`, and calls `WalStore::append(&encoded)`.
   - Inside `WalStore::append`: pre-validates `payload.len() <= max_frame_payload_bytes` and `file_bytes + 84 + payload.len() <= max_file_bytes` before writing a single byte; writes the staged frame at `prev_valid_bytes`; rolls back via `file.set_len(prev_valid_bytes) + sync_all()` on partial write error; calls `sync_all()` under `WalSyncPolicy::EveryWrite`.
   - **Fail-Closed Atomicity Invariant**: If `wal.append_signed` returns `Err(e)` (e.g., `LimitExceeded`, `Io`, `ReadOnlyViolation`, `WriteIndeterminate`, `RecoveryRequired`, `Codec`), `append_inner` maps the error to `AuditError::StorageUnavailable(...)` (or `ValidationFailed`) and returns immediately **without mutating `self.events`, `self.next_event`, or `self.now`**.
   - **Unhealthy Latch**: If L1 rollback or post-write `sync_all()` fails (`RecoveryRequired` or `WriteIndeterminate`), L1 `WalStore` latches `healthy = false`; every subsequent write, replay, or `verify_chain` on that handle fails closed until the process closes and cleanly reopens the WAL through recovery.
3. **Phase 3 — Infallible In-Memory Commit**:
   - Only after Phase 2 returns `Ok(_)` (or when `self.wal` is `None` in memory-only mode), update `self.next_event = candidate.event_id.0 + 1`, `self.now = candidate.at.0`, push `candidate` into `self.events`, and return `Ok(candidate)`.

#### Co-Located Promotion Audit Binding Verification (`AuditEngine::verify_artifact_promotion`)

Absorbed from `crates/alfars-warehouse/src/promotion.rs:52-107`, `AuditEngine::verify_artifact_promotion(&self, receipt, closure)` inspects encapsulated `AuditState` directly without cloning the event log:
- Because committed `EventId`s are strictly contiguous `0..events.len()`, look up `st.events.get(usize::try_from(receipt.audit_event_id)?)` in **$O(1)$** (confirming `ev.event_id == EventId(receipt.audit_event_id)`).
- Verify all nine binding invariants fail-closed:
  1. `ev.kind == AuditEventKind::ArtifactPromotion`
  2. `ev.signature == SignatureId(receipt.audit_signature_id)`
  3. `ev.at.0 == receipt.audit_timestamp`
  4. `ev.actor == receipt.actor`
  5. `ev.payload` matches `AuditPayload::ArtifactPromotion(binding)`
  6. `binding.closure_id == closure.id`
  7. `binding.kind == closure.kind`
  8. `binding.payload_sha256 == closure.payload_sha256`
  9. `binding.source_namespace == closure.source_namespace && binding.target_namespace == receipt.target_namespace && binding.approval == receipt.approval`

### 2.3 Torn-Tail Crash Recovery vs. Strict Forensic Verification

L1 `WalStore` defines three `WalOpenMode` policies (see [hash-chained-wal-and-recovery.md](../../l1/alfars-persistence/hash-chained-wal-and-recovery.md) for the full byte-level scanner state machine). Let `offset` be the byte boundary after the last cryptographically valid frame $k - 1$, `file_len` be the physical file size, and `frame_end = offset + 84 + payload_len`:

| Fault Class | Exact Physical Condition | `ReadWriteRecoverTail` (Crash-Recovery Truncate Tail) | `ReadWriteStrict` | `ReadOnlyStrict` & `verify_chain()` |
|---|---|---|---|---|
| **Truncated EOF header** | `0 < file_len - offset < 52` | Truncates to `offset`, `fsync`, reports `truncated_tail_bytes > 0`, validates L3 chain | `Err(WalCorruption)`, **0 bytes mutated** | `Err(WalCorruption)`, **0 bytes mutated** |
| **Truncated EOF payload / trailer** | Valid 52B header `(WFRM, ver=1, flg=0, seq=k, prev_hash=H_{k-1}, len<=max)` AND `frame_end > file_len` | Truncates to `offset`, `fsync`, reports `truncated_tail_bytes = file_len - offset`, validates L3 chain | `Err(WalCorruption)`, **0 bytes mutated** | `Err(WalCorruption)`, **0 bytes mutated** |
| **Torn final frame digest at EOF** | Valid 52B header AND `frame_end == file_len` (final frame) AND `computed_hash != stored_hash` | Truncates to `offset`, `fsync`, reports `truncated_tail_bytes = file_len - offset`, validates L3 chain | `Err(WalCorruption)`, **0 bytes mutated** | `Err(WalCorruption)`, **0 bytes mutated** |
| **Interior payload / digest 1-bit flip** | `frame_end < file_len` AND `computed_hash != stored_hash` | **Fail-closed `Err(WalCorruption)`**, **0 bytes truncated** | **Fail-closed `Err(WalCorruption)`**, **0 bytes mutated** | **Fail-closed `Err(WalCorruption)`**, **0 bytes mutated** |
| **Any header field tamper (interior OR final)** | Bad magic `!= "WFRM"`, `ver != 1`, `flg != 0`, `seq != k`, `prev_hash != H_{k-1}`, or `len > max` | **Fail-closed `Err(WalCorruption)`**, **0 bytes truncated** | **Fail-closed `Err(WalCorruption)`**, **0 bytes mutated** | **Fail-closed `Err(WalCorruption)`**, **0 bytes mutated** |
| **Rewritten frame $k$ with recomputed $H_k'$** | Frame $k < N - 1$ modified + trailer forged $\implies$ frame $k+1$ has `prev_hash != H_k'` | **Fail-closed `Err(WalCorruption)` at frame $k+1$**, **0 bytes truncated** | **Fail-closed `Err(WalCorruption)` at frame $k+1$** | **Fail-closed `Err(WalCorruption)` at frame $k+1$** |
| **L3 logical tamper (valid L1 hashes)** | Valid L1 frame chain, but bad `format_version`, dup JSON key, empty actor, `event_id != seq`, broken `prev`, or invalid payload | **Fail-closed `Err(AuditWalError::{Codec, AuditInvariant})`** | **Fail-closed `Err(AuditWalError::{Codec, AuditInvariant})`** | **Fail-closed `Err(AuditWalError::{Codec, AuditInvariant})`** |
| **Concurrent second RW opener** | Active `ExclusiveFileLock` held on `<wal>.lock` | `Err(PersistenceError::Busy)` | `Err(PersistenceError::Busy)` | Succeeds lock-free (read-only snapshot scan) |

**Forensic Verification Guarantee (`AuditWalLog::verify_chain` & `AuditEngine::verify_wal_chain`)**:
- Opens a fresh read-only descriptor (`open_wal_readonly`), scans from byte offset `0` with `allow_tail_recovery = false` (so even an unrecovered torn tail fails closed), and then runs `validate_entire_logical_chain(report.valid_frames)` to verify both physical SHA-256 framing and L3 logical continuity end-to-end.

---

## 3. UTC Calendar-Day Coverage (`DEBT-044` Fix) & Monotonic Temporal Authority (`state` + `query`)

### 3.1 Root Cause of `DEBT-044`

Pre-ADR-017 `crates/alfars-audit/src/lib.rs:344-346` implemented date-range filtering as:

```rust
// DEFECTIVE pre-ADR-017 implementation (DEBT-044):
pub fn covers(period: &DateRange, at: Timestamp) -> bool {
    at.0 >= u64::from(period.start().days()) && at.0 <= u64::from(period.end().days())
}
```

In L0a `alfars_core::time::primitive`, `Timestamp(u64)` represents **microseconds** since `1970-01-01T00:00:00Z` ($1\text{ UTC day} = 86{,}400{,}000{,}000\;\mu\text{s} = 8.64 \times 10^{10}$), whereas `Date(u32)` represents **epoch civil days** since `1970-01-01` (e.g., `2025-01-02` is `Date(20_090)`, while `2025-01-02T00:00:00Z` is `Timestamp(1_735_776_000_000_000)`). Comparing microsecond ordinals directly against day ordinals silently excluded every real UTC timestamp after `1970-01-01T00:00:00.020090Z` from both `AuditQuery::for_period` and `AuditEngine::archive`, while falsely matching small synthetic integers (`Timestamp(2)`) against `DateRange(Date(1), Date(3))`.

### 3.2 Exact UTC Projection & Boundary Semantics (`covers(period, at)`)

Under ADR-017, `alfars_audit::state::covers` projects `at` onto its UTC civil date via L0a `Timestamp::date_in(MarketTz::Utc)` (`crates/alfars-core/src/time/tz.rs:46-59`):

$$
\text{day}_{\text{UTC}}(t) = \left\lfloor \frac{t}{86{,}400{,}000{,}000} \right\rfloor \quad (\text{exact civil }\texttt{Date(u32)}\text{ via }\texttt{at.date\_in(MarketTz::Utc)})
$$

$$
\operatorname{covers}(\text{period}, t) \iff
\begin{cases}
\text{true} & \text{if } \text{period.start()} \le \text{period.end()} \;\land\; t.\text{date\_in}(\texttt{MarketTz::Utc}) = \operatorname{Ok}(d) \;\land\; \text{period.start()} \le d \le \text{period.end()} \\
\text{false} & \text{otherwise (out-of-range } d\text{, inverted }\text{DateRange}\text{, or }\texttt{TimestampOutOfRange}\text{)}
\end{cases}
$$

Let $M = 86{,}400{,}000{,}000\;\mu\text{s/day}$, $d_s = \text{period.start().days()}$, and $d_e = \text{period.end().days()}$:

| Boundary Case | Input `at` (UTC Microseconds) | Civil UTC Representation | `at.date_in(MarketTz::Utc)` | `covers(period, at)` |
|---|---|---|---|---|
| **1 µs before start** ($d_s > 0$) | $d_s \cdot M - 1$ | `(start - 1d)T23:59:59.999999Z` | `Ok(Date(d_s - 1))` | **`false`** |
| **Exact start midnight** | $d_s \cdot M$ | `startT00:00:00.000000Z` | `Ok(Date(d_s))` | **`true`** |
| **Exact end final microsecond** | $(d_e + 1) \cdot M - 1$ | `endT23:59:59.999999Z` | `Ok(Date(d_e))` | **`true`** |
| **1 µs after end** | $(d_e + 1) \cdot M$ | `(end + 1d)T00:00:00.000000Z` | `Ok(Date(d_e + 1))` | **`false`** |
| **Single-day range ($d_s = d_e = d$)** | $[d \cdot M,\; (d + 1) \cdot M - 1]$ | Entire UTC day `d` (`86,400,000,000` instants) | `Ok(Date(d))` | **`true`** |
| **Epoch origin ($d_s = 0$)** | `Timestamp(0)` / `Timestamp(86_399_999_999)` | `1970-01-01T00:00:00.000000Z` .. `23:59:59.999999Z` | `Ok(Date(0))` | **`true`** (and `Timestamp(86_400_000_000)` $\mapsto$ `Date(1)`) |
| **Leap day (`2024-02-29`)** | `[1_709_164_800_000_000, 1_709_251_199_999_999]` | `Date(19_782)` (`2024-02-29`) | `Ok(Date(19_782))` | **`true`** iff `19_782 in [d_s, d_e]` |
| **Inverted deserialized `DateRange`** | Any `at` with $d_s > d_e$ | Empty closed interval $[d_s, d_e] = \emptyset$ | Any | **`false`** (fail-closed, zero panic) |
| **Unrepresentable overflow timestamp** | `Timestamp(u64::MAX)` (exceeds `i64::MAX` / `NaiveDate::MAX`) | Out of representable range | `Err(TimestampOutOfRange)` | **`false`** (fail-closed, zero panic) |

**Non-Empty Inclusive `DateRange` Validation**:
- `DateRange::new(start, end)` enforces `start <= end` at construction, returning `None` when `start > end`.
- Because `DateRange` derives `Deserialize`, an untrusted JSON payload could deserialize an inverted range (`start > end`); checking `period.start() <= d && d <= period.end()` (and rejecting inverted `DateRange` explicitly in `archive`) guarantees empty/inverted periods never produce panics or spurious matches.
- **Why UTC (`MarketTz::Utc`)**: Governance audit logs aggregate events across distributed workers, research labs, and multi-region exchanges (`Utc`, `AsiaShanghai`, `FixedOffsetMinutes`). Anchoring archive and query day boundaries strictly to `MarketTz::Utc` makes audit archives globally invariant across host timezones.

### 3.3 Monotonic Temporal Authority, Non-Zero `AuditResult.query_at` & Lock-Poison Discipline

1. **Strict Monotonic Event Clock (`AuditState::now`)**:
   - In `AuditEngine::new(clock, signer, storage)`: `now` is seeded with `clock.now().0`.
   - In `AuditEngine::with_wal(clock, signer, wal_config)`: `now` is seeded with `max(clock.now().0, replayed_last_at)` so recovery never regresses behind committed WAL timestamps.
   - On every committed append, `next_ts` computes `next = self.now.checked_add(1)` (failing closed on `u64::MAX` overflow), guaranteeing strictly increasing, strictly positive event timestamps $0 < t_0 < t_1 < \dots < t_{k-1}$ even under a deterministic `FrozenClock` or sub-microsecond burst appends.
2. **Non-Zero Deterministic `AuditResult::query_at`** (fixing hardcoded `Timestamp(0)` at baseline `crates/alfars-audit/src/query.rs:101`):
   - `query::run_query` computes:
     $$\texttt{query\_at} = \texttt{Timestamp}\big(\max(\texttt{st.now},\; 1)\big)$$
   - **Four Formal Guarantees**:
     1. *Non-zero*: `result.query_at.0 >= 1` unconditionally (never `Timestamp(0)` even on a freshly constructed engine seeded at `Timestamp(0)`).
     2. *Causal upper bound*: For every committed or archived event $e$ returned in `result.events`, $e.\text{at} \le \texttt{result.query\_at}$.
     3. *Monotonic across queries*: Across any sequence of appends and queries on an engine, `query_at` is monotonically non-decreasing.
     4. *Deterministic under `FrozenClock`*: Reproducible across test and replay runs without wall-clock nondeterminism.
3. **Fail-Closed Mutators vs. Poison-Explicit Queries (`lock_state` / `lock_state_recover`)**:
   - All mutating operations (`append`, `record_artifact_promotion`, `archive`) call `lock_state(&self.state)?` and fail closed with `Err(AuditError::Internal("audit state lock poisoned"))` if the mutex is poisoned.
   - Read-only `query::run_query` calls `lock_state_recover(&self.state)` returning `(guard, lock_poisoned)` and **never discards `lock_poisoned`**: `AuditResult.degraded` explicitly reports `(st.index_degraded, lock_poisoned)` (`None` iff `(false, false)`), preserving forensic observability of already-committed events while making lock degradation impossible to overlook.

---

## 4. Post-Trade Gross Plan-vs-Fills Reconciliation (`recon`)

Vertically absorbed from `crates/alfars-lab/src/{scheduler.rs:4777-4879, records.rs:2976-2995}` into `alfars_audit::recon` using L0b `alfars_contracts::trading::exec::{Fill, FillStatus}` directly (zero L1/L2 dependencies), `reconcile_plan_fills` reconciles a list of planned target slices $T = [t_1, \dots, t_m]$ (`PlanTargetRef { instrument: u64, quantity: f64, value: f64 }`) against execution fills $\mathcal{F} = [f_1, \dots, f_n]$ (`Fill`).

### 4.1 Gross Quantities & Fill-Status Filtering

1. **Expected-Fill Projection & Gross Expected Quantity**:
   $$\text{expected}_i = (t_i.\text{instrument},\; t_i.\text{quantity}), \qquad Q_{\text{exp}} = \sum_{i=1}^{m} |t_i.\text{quantity}|$$
   Gross unsigned summation ensures opposite-signed legs (e.g., buy $+100$ and short/sell $-50$) sum to $Q_{\text{exp}} = 150$ rather than cancelling to $50$.

2. **Executed Fill Filtering**:
   $$\mathcal{F}_{\text{act}} = \big\{\, f \in \mathcal{F} \;\big|\; f.\text{status} \in \{\texttt{FillStatus::Filled},\; \texttt{FillStatus::Partial \{ .. \}}\} \,\big\}$$
   - Explicitly **excludes** `FillStatus::Rejected { .. }` (and any non-executed status).
   - `ExecutionReconcileReport.fills` retains the full input `fills` slice (including rejected fills for audit trail completeness), while `actual_qty`, `fill_rate`, `deviation`, and `slippage_bps` are computed strictly over $\mathcal{F}_{\text{act}}$.

3. **Gross Actual Quantity & Fill Rate**:
   $$Q_{\text{act}} = \sum_{f \in \mathcal{F}_{\text{act}}} |f.\text{filled\_qty}|, \qquad \text{fill\_rate} = \begin{cases} \dfrac{Q_{\text{act}}}{Q_{\text{exp}}} & \text{if } Q_{\text{exp}} > 0 \\ \text{NaN} & \text{otherwise (e.g., } Q_{\text{exp}} = 0 \text{ or empty plan)} \end{cases}$$

### 4.2 Per-Instrument Signed Net Aggregation & Order-Invariant $L_1$ Deviation

Let $\mathcal{K}_{\text{exp}} = \{t_i.\text{instrument}\}$, $\mathcal{K}_{\text{act}} = \{f.\text{instrument}.\text{as\_u64}() : f \in \mathcal{F}_{\text{act}}\}$, and let $\mathcal{U} = \operatorname{sort\_unique}(\mathcal{K}_{\text{exp}} \cup \mathcal{K}_{\text{act}})$ be the ascending-sorted union of instrument IDs. For each instrument $k \in \mathcal{U}$:

$$
E_k = \sum_{\substack{i:\; t_i.\text{instrument} = k}} t_i.\text{quantity}, \qquad
A_k = \sum_{\substack{f \in \mathcal{F}_{\text{act}}:\; f.\text{instrument} = k}} f.\text{filled\_qty}, \qquad
\text{deviation} = \sum_{k \in \mathcal{U}} \big|A_k - E_k\big|
$$

- **Intra-instrument signed net**: Multiple partial fills on the same instrument sum algebraically ($+40$ and $+40$ give $A_k = +80$), and a wrong-side execution ($-80$ against $+100$) yields $|{-80} - 100| = 180$ (never masked as $|80 - 100| = 20$).
- **Cross-instrument $L_1$ norm**: Summing $|A_k - E_k|$ prevents an under-fill on one instrument from cancelling an over-fill on another.
- **Deterministic summation order**: Iterating $\mathcal{U}$ in ascending sorted instrument-ID order eliminates `HashMap` hash-seed dependence in floating-point accumulation.

### 4.3 Fail-Closed Reference Price & Volume-Weighted Slippage (bps)

For each executed fill $f \in \mathcal{F}_{\text{act}}$ (in input slice order):

1. **First-Match Plan Target Lookup**: Locate the **first** target row $t \in T$ satisfying $t.\text{instrument} = f.\text{instrument}.\text{as\_u64}()$ (matching `plan.targets.iter().find(...)` in `crates/alfars-lab/src/scheduler.rs:4835-4838`).
2. **Fail-Closed Reference-Price Guards (`lab I-31`)**: Reject the entire reconciliation with an explicit error (`Err(AuditError::ValidationFailed)` / `LabError::Internal`) if **any** of the following holds:
   - **Unknown fill instrument**: No target $t \in T$ matches `f.instrument`.
   - **Zero planned quantity**: $t.\text{quantity} = 0.0$.
   - **Non-finite planned value or quantity**: $\neg \operatorname{is\_finite}(t.\text{value})$ or $\neg \operatorname{is\_finite}(t.\text{quantity})$.
   - **Non-finite or non-positive reference price**: Define
     $$p_{\text{ref}}(t) = \frac{t.\text{value}}{t.\text{quantity}}$$
     and fail closed whenever $\neg \operatorname{is\_finite}(p_{\text{ref}})$ or $p_{\text{ref}} \le 0.0$ (which also catches sign mismatches between `value` and `quantity`, e.g., `quantity = -50, value = +1000` $\implies p_{\text{ref}} = -20 \le 0$).
   *(Note: A `FillStatus::Rejected` fill is excluded from $\mathcal{F}_{\text{act}}$ before step 1, so rejected fills do not trigger reference-price lookup or slippage errors.)*
3. **Volume-Weighted Slippage Accumulation**:
   $$N_{\text{slip}} = \sum_{f \in \mathcal{F}_{\text{act}}} |f.\text{filled\_qty}| \cdot \big(f.\text{price} - p_{\text{ref}}(f)\big), \qquad D_{\text{slip}} = \sum_{f \in \mathcal{F}_{\text{act}}} |f.\text{filled\_qty}| \cdot p_{\text{ref}}(f)$$
   $$\text{slippage\_bps} = \begin{cases} 10{,}000 \cdot \dfrac{N_{\text{slip}}}{D_{\text{slip}}} & \text{if } D_{\text{slip}} > 0 \\ \text{NaN} & \text{otherwise (e.g., } \mathcal{F}_{\text{act}} = \emptyset \text{ or all } |f.\text{filled\_qty}| = 0\text{)} \end{cases}$$

### 4.4 Directional Sign Convention (`price - ref_price` — Lab I-31 Parity Note)

> **Critical Parity Note**: The slippage numerator uses the **unsigned-weight raw price difference** $|f.\text{filled\_qty}| \cdot (f.\text{price} - p_{\text{ref}})$ — **NOT** side-signed implementation shortfall $\operatorname{sgn}(f.\text{filled\_qty}) \cdot (f.\text{price} - p_{\text{ref}})$.
> - Execution above reference price ($f.\text{price} > p_{\text{ref}}$) always contributes **positive** basis points regardless of whether `filled_qty > 0` (buy) or `filled_qty < 0` (sell).
> - Execution below reference price ($f.\text{price} < p_{\text{ref}}$) always contributes **negative** basis points regardless of trade side.
> - This matches live `crates/alfars-lab/src/scheduler.rs:4856-4860` (`lab I-31`) verbatim so vertical absorption into `alfars-audit::recon` and exposure via `alfars.reconcile_plan_fills` introduces **zero behavioral drift**.

**Worked Golden Verification (`crates/alfars-lab/src/scheduler.rs:8742-8815`)**:
- Plan: `inst 1` (`qty = +100`, `value = +1000` $\implies p_{\text{ref}} = 10.0$), `inst 2` (`qty = -50`, `value = -1000` $\implies p_{\text{ref}} = (-1000)/(-50) = 20.0$).
- Fills (both `Filled`): `inst 1` (`filled_qty = +80`, `price = 10.0`), `inst 2` (`filled_qty = -50`, `price = 20.0`).
- Results: $Q_{\text{exp}} = |100| + |{-50}| = 150$, $Q_{\text{act}} = |80| + |{-50}| = 130$, $\text{fill\_rate} = 130 / 150 = 0.8666666666666667$, $\text{deviation} = |80 - 100| + |{-50} - (-50)| = 20$, $N_{\text{slip}} = 80(10 - 10) + 50(20 - 20) = 0$, $D_{\text{slip}} = 80 \cdot 10 + 50 \cdot 20 = 1800 \implies \text{slippage\_bps} = 0.0$.
- If instead `inst 2` filled at `price = 20.2` (higher than $p_{\text{ref}} = 20.0$): $N_{\text{slip}} = 50 \cdot (+0.2) = +10$, $\text{slippage\_bps} = 10{,}000 \cdot (10 / 1800) = +55.\overline{5}$ bps (positive under raw `price - ref_price`).
- If `inst 1` target has `qty = 0.0, value = 0.0`: fails closed with error.

---

## 5. Independent Pure-Python Verification Oracle (`py-alfars/tests/oracles/audit_governance_oracle.py`)

Under ADR-017 Stage 3, `py-alfars/tests/oracles/audit_governance_oracle.py` and CI-gated `py-alfars/tests/test_audit_core.py` provide independent offline cross-verification for `alfars-audit` (see [verification-and-oracles.md](../../../architecture/verification-and-oracles.md)).

### 5.1 Hard Independence & Stdlib-Only Discipline

- **Permitted imports strictly (Python standard library ONLY)**: `hashlib`, `json`, `math`, `struct`, `datetime`, `dataclasses`, `pathlib`, `typing`.
- **Strictly forbidden**: `numpy`, `scipy`, `pandas`, `polars`, `statsmodels`, `sklearn`, `cvxpy`, `clarabel`, `lightgbm`, `vectorbt`, and any `alfars` runtime import — enforced hermetically in CI under the `sys.meta_path` optional-dependency import blocker.
- **Zero shared implementation**: Every binary encoder/decoder, SHA-256 chain scanner, UTC date projection, and reconciliation loop is authored independently from the first-principles equations in Sections 1–4.

### 5.2 Four Oracle Families (+ Exchange Dual-Control Evidence)

```mermaid
flowchart LR
    O1["(a) oracle_reconcile_plan_fills (Gross Qty, Filled|Partial, Signed Net L1, Fail-Closed Slippage)"] --> GATE["test_audit_core.py & test_human_oracles.py (Offline CI Gate)"]
    O2["(b) oracle_verify_audit_wal (struct LE Binary Frame + hashlib SHA-256 + Strict JSON Envelope Chain)"] --> GATE
    O3["(c) oracle_utc_covers & oracle_exchange_approval_ok (datetime UTC Projection + F-14 Evidence)"] --> GATE
    O4["(d) oracle_factor_and_family_decision_vectors (struct BE Canonical Framing + 9/3-Transition Replay)"] --> GATE
```

#### (a) `oracle_reconcile_plan_fills(targets, fills)`
- Implements Sections 4.1–4.4 directly using `math.isfinite`, `math.isnan`, and Python `dict` / `sorted` accumulators.
- Preserves first-match target lookup for reference price (`value / quantity`), exact `Filled | Partial` status filtering, `price - ref_price` sign convention, `math.nan` on `expected_qty == 0` or `slip_den == 0`, and raises `ValueError` on all five fail-closed reference-price violations.
- Cross-checks Rust/Python `alfars.reconcile_plan_fills` and `alfars-lab` `ReconcileRun`.

#### (b) `oracle_verify_audit_wal(path, *, max_frame_payload_bytes=1048576, max_json_depth=64)`
- Independently parses the physical WAL binary file from offset `0`:
  - Reads 16-byte header via `struct.unpack("<8sHHI", raw[:16])` checking `(b"AFWAL001", 1, 0, 0)`.
  - Loops over 52-byte frame headers via `struct.unpack("<4sHHQI32s", raw[off:off+52])` checking `magic == b"WFRM"`, `ver == 1`, `flags == 0`, `seq == expected_seq`, `prev_hash == expected_prev_hash`, `payload_len <= max_frame_payload_bytes`, and exact EOF bounds (`off + 84 + payload_len <= len(raw)`).
  - Independently computes `hashlib.sha256(b"alfars.wal.frame.v1\x00" + struct.pack("<HHQI", ver, flags, seq, payload_len) + prev_hash + payload).digest()` and asserts constant-length byte equality against the trailing 32-byte `frame_hash`.
  - Independently parses `payload` via `json.loads(..., object_pairs_hook=reject_duplicate_keys)` + explicit recursive nesting-depth guard (`<= max_json_depth`), verifying `AuditWalEnvelope` (`format_version == 1`, exact allowed keys, non-empty canonical UTF-8 `actor`, `event_id == seq`, `prev == (None if seq == 0 else seq - 1)`, and `PromotionBinding` / `Structured` invariants).
- Returns `(valid_frames, valid_bytes, head_hash_hex, events)` on clean chains or raises structured `WalVerificationError(kind, offset, seq, detail)` on any physical corruption, torn tail, or logical invariant failure.
- Cross-checks `alfars.verify_audit_wal` across clean logs, empty-header logs, single-bit interior payload flips, header `seq`/`prev_hash`/`magic` flips, torn tails, and logical-tamper logs.

#### (c) `oracle_utc_covers(start_days, end_days, at_micros)` & `oracle_exchange_approval_ok(entry)`
- **UTC coverage**: Computes `day_utc` independently via `datetime.datetime.fromtimestamp(at_micros // 1_000_000, tz=datetime.timezone.utc).date()` (guarded against `OverflowError` / `OSError` / `ValueError` returning `False` fail-closed) and compares against `EPOCH_DATE + datetime.timedelta(days=start_days)` and `EPOCH_DATE + datetime.timedelta(days=end_days)` (`False` if `start_days > end_days`).
- **Dual-control exchange approval evidence (`F-14`)**: Returns `True` for `Publish`/`Pull`; for `Approval`, requires non-`None` `actor` and `evidence`, parses `evidence` via strict duplicate-key-rejecting `json.loads`, and verifies `v["approver"] == actor`, `type(v["at"]) is int and v["at"] == entry["at"]` (note `bool` excluded via `type(...) is int`), and `isinstance(v[k], str)` for `fingerprint_ref`, `release_diff_summary`, and `gate_conclusion_ref`.

#### (d) `oracle_factor_and_family_decision_vectors`
- Independently encodes big-endian canonical frames via `struct.pack(">H", ...)`, `struct.pack(">Q", ...)`, `b"\x00"`/`b"\x01"` option tags, and `hashlib.sha256` across all four domain tags:
  - `factor_decision_id_and_fingerprint(event)` (handling both `format_version == 1` and `format_version == 2` trailing `phase_one_incomplete_fingerprint`).
  - `family_decision_id_and_fingerprint(event)` (`format_version == 1`).
- Independently implements `oracle_replay_factor_decisions(events)` and `oracle_replay_family_decisions(events)` checking every predicate in Sections 1.3–1.4 (1-based `sequence == 1` genesis, predecessor hash-chain linkage, non-decreasing `at_micros`, fork detection, idempotent duplicate deduplication, conflicting-ID rejection, `admission_rejections` strict ascending rank, `evidence_fingerprints` uniqueness & `<= 8` / `<= 9` cap, and `current_admission_attempt_id` update/clear/preserve semantics).
- Provides deterministic **golden SHA-256 test vectors** spanning:
  1. `FactorDecisionEvent` v1 full lifecycle chain (`Reserve -> Register -> ConfirmValid -> MarkDue -> ConfirmDue -> Revalidate -> Retire`, plus `Candidate -> Reject` and `Invalidate` branches);
  2. `FactorDecisionEvent` v2 `Reject` with `performance_id = None`, `cohort_id = Some(...)`, `phase_one_incomplete_fingerprint = Some(fp)` present in `evidence_fingerprints` (9-fingerprint ceiling & trailing binary encoding verification);
  3. `FamilyDecisionEvent` v1 chain (`Create -> AddAlias -> RevisePolicy`).

### 5.3 Exact Verification Matrix & Acceptance Tolerances

| # | Oracle Family | Target Rust / Python Entry Points | Required Test Scenarios | Acceptance Tolerances |
|---|---|---|---|---|
| **1** | **`oracle_reconcile_plan_fills`** | `alfars_audit::recon::reconcile_plan_fills`, `alfars_lab::scheduler::run_reconcile`, `alfars.reconcile_plan_fills` | Mixed buy/sell gross qty; `Filled` + `Partial` + excluded `Rejected`; multiple partials & duplicate targets (first-match `ref_price`); opposite-side fill deviation; `price - ref_price` sell-side sign parity; `expected_qty == 0` & zero actual fills (`NaN`); fail-closed unknown instrument, `qty == 0`, non-finite `value`, negative/zero `ref_price` | **`atol = 1e-12`** on `expected_qty`, `actual_qty`, `fill_rate`, `deviation`, `slippage_bps`; **exact** `NaN` parity & **exact** fail-closed error parity |
| **2** | **`oracle_verify_audit_wal`** | `alfars_audit::wal_log::AuditWalLog`, `alfars_audit::engine::AuditEngine::with_wal`, `alfars.verify_audit_wal` | Empty WAL (16B header); multi-event append/reopen/verify; torn EOF header/payload/digest (strict reject vs. `ReadWriteRecoverTail` recover); 1-bit interior payload & header tamper (fail closed in ALL modes, 0 truncation); rewritten interior frame chain break; L3 logical invariant tamper (`event_id`, `prev`, actor, bad `PromotionBinding`); dual-writer `Busy` vs. lock-free `ReadOnlyStrict` | **`0` bitwise diff** on 32-byte `head_hash` (64-char hex); **exact** `valid_frames`, `valid_bytes`, `truncated_tail_bytes`, and fail-closed error-class parity |
| **3** | **`oracle_utc_covers` & `oracle_exchange_approval_ok`** | `alfars_audit::state::covers`, `AuditEngine::{archive, query}`, `alfars_audit::exchange::ExchangeAuditEntry::approval_evidence_ok` | `00:00:00.000000Z`, `23:59:59.999999Z`, `start - 1 µs`, `end + 1 µs`, single-day range, leap day `2024-02-29`, epoch `0`, inverted range, `Timestamp(u64::MAX)`; `Publish`/`Pull`/`Approval` valid, missing actor, mismatched `approver`/`at`, boolean `at`, missing string keys, duplicate JSON keys | **Exact** boolean parity (`0` mismatch); **exact** non-zero `AuditResult::query_at >= max(event.at)` |
| **4** | **`oracle_factor_and_family_decision_vectors`** | `alfars_audit::factor_decision::{FactorDecisionEvent, FamilyDecisionEvent, replay_factor_decisions, replay_family_decisions}` | All 9 `FactorDecisionKind` transitions (v1 + v2 incomplete `Reject`), all 3 `FamilyDecisionKind` transitions, canonical JSON roundtrip (`encode_canonical`/`decode_canonical`), shuffled-input permutation invariance, idempotent duplicates, conflicting duplicate ID, `sequence == 0` rejection, sequence gap/fork rejection, timestamp regression, invalid `rejection_rank` ordering, duplicate/excess `evidence_fingerprints`, `Sha256Sink` vs. golden SHA-256 vectors | **`0` bitwise diff** on 64-char hex `id` and `deterministic_fingerprint`; **exact** `FactorCurrentState` & `(HypothesisFamilyId, FamilyPolicyId)` equality; **exact** error rejection parity |

---

## 6. Time & Space Complexity Summary

Let $E$ be the number of factor/family decision events, $F$ the number of physical WAL frames, $B_{\text{file}}$ the total WAL byte length, $B_{\max}$ `max_frame_payload_bytes`, $N$ the in-memory `AuditEngine` event count, $M$ the number of plan targets, $K$ the number of execution fills, and $U \le M + K$ the distinct instrument count.

| Operation / Kernel | Time Complexity | Auxiliary Space |
|---|---|---|
| `FactorDecisionEvent::{issue, validate}` / `FamilyDecisionEvent::{issue, validate}` (`Sha256Sink`) | $O(|e|)$ (linear in serialized field bytes) | $O(1)$ hashing buffer (+ $O(|e|)$ for JSON canonical roundtrip) |
| `replay_factor_decisions` / `replay_family_decisions` | $O(E \log E)$ | $O(E)$ |
| `AuditWalLog::open` / `verify_chain` / `replay_all` | $O(F + B_{\text{file}})$ | $O(B_{\max} + F)$ (`O(B_{\max})` physical scan + decoded events) |
| `AuditEngine::append` / `record_artifact_promotion` (with WAL) | $O(|e|)$ (+ 1 `fsync` under `EveryWrite`) | $O(|e|)$ |
| `AuditEngine::verify_artifact_promotion` | $O(1)$ indexed lookup (contiguous `EventId`) | $O(1)$ |
| `AuditEngine::query` / `archive` | $O(N)$ | $O(N)$ |
| `state::covers(period, at)` | $O(1)$ | $O(1)$ |
| `recon::reconcile_plan_fills` | $O((M + K) + U \log U)$ (with first-match target map) | $O(M + K)$ |
| `exchange::ExchangeAuditEntry::approval_evidence_ok` | $O(|\text{evidence}|)$ | $O(|\text{evidence}|)$ (bounded JSON decode) |
