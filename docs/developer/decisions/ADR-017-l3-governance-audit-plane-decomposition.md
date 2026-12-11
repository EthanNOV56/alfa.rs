# ADR-017: First-Principles L3 Governance & Audit Plane (`alfars-audit`) Decomposition, Double L1 Legacy Exit, 100% Legacy-Free Core & Cross-Workspace Absorption

Status: Accepted / Implemented (Stages 1–3 Complete — First L3 Crate & Depth-0 L3 Leaf; 12th / 21 `[strict_lint_ratchet]` Crate; 100% Legacy-Free; amends [ADR-001](ADR-001-layered-rust-workspace.md), [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md), and [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md))

## Problem

With L0 decomposed into three strict crates ([ADR-007](ADR-007-l0-core-contracts-decomposition.md)), L1 split into two bidirectionally independent planes (`alfars-data` under [ADR-008](ADR-008-l1-data-plane-decomposition.md) and `alfars-persistence` under [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md)), and all seven L2 pure-compute engines decomposed and locked into `[strict_lint_ratchet]` ([ADR-010](ADR-010-l2-pure-compute-expression-plane-decomposition.md) through [ADR-016](ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md)), refactoring advances into **Layer 3 (Business / Intent Plane)** starting from its **Depth-0 leaf: `crates/alfars-audit`** — the sole L3 crate with zero L2 dependencies, zero sibling L3 dependencies, zero L1 `alfars-data` dependencies, and zero async/HTTP runtime dependencies (`tokio`/`reqwest`).

A first-principles baseline audit of `crates/alfars-audit` at commit `9f8f3e7` (**`15` `src/` files / `2,297` Rust LOC** comprising `1,694` production + `603` unit-test LOC, plus **`1` `tests/wal_audit_durability.rs` / `438` LOC** = **`2,735` total Rust LOC**; `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`; `18` `--lib` unit tests + `4` WAL integration tests) exposes six structural defects:

1. **5-node `lib.rs` strongly connected component (SCC), exposed `pub state` internals & `~600+` LOC of dead zero-caller B5 scaffolds**:
   - The internal module graph forms a **5-node cycle** `{lib.rs, compliance.rs, query.rs, report.rs, rituals.rs}`: `lib.rs` imports and orchestrates all submodules while `compliance.rs` reaches back to `super::ApprovalId`, `query.rs` and `report.rs` reach back to `super::AuditState`, `super::lock_state_recover`, and `super::covers`, and `rituals.rs` reaches back to `super::ArchiveId`.
   - `AuditEngine` exposes `pub state: Arc<Mutex<AuditState>>` with all `15` fields of `AuditState` marked `pub` (bypassed directly in `crates/alfars-distributed/src/research.rs:6517`), breaking append-only encapsulation.
   - Eight B5 scaffold modules (`502` LOC combined) have zero live external callers: `compliance.rs` (`47` LOC), `decisions.rs` (`61` LOC), `overrides.rs` (`45` LOC), `rituals.rs` (`78` LOC), `sched.rs` (`59` LOC), `security.rs` (`61` LOC), `report.rs` (`70` LOC — whose sole call in `crates/alfars-lab/src/scheduler.rs:7093` immediately discards `let _report = audit.generate_report(&range)`), and the dead `81`-LOC `recon.rs` stub (`ReconSeverity`, `ReconStatus`, `ReconLedgerEntry`, `ReconLedgerState`).
   - Across the surviving files, additional zero-caller shells remain: `ArchiveResult`, `IntegrityReport`, `RetentionKind::{Ttl, Regulatory}`, `ConsumerProgress`, `DataChangeDecl`, `AuditError::QueryDegraded`, `ExchangeKind::Finalize`, **`11` unused `AuditEventKind` variants** (`OrderSubmitted`, `OrderUpdated`, `Fill`, `Reject`, `AccountChanged`, `RiskDecision`, `Intervention`, `DiagReport`, `ManualOverride`, `Reconcile`, `SecurityEvent`), **`8` unused `AuditPayload` variants** (`Exec`, `Risk`, `DecisionFact`, `Diag`, `Data`, `Human`, `Recon`, `Security`), and **`7` dead `AuditEngine` methods** (`register_decision`, `register_override`, `register_compliance`, `open_recon`, `close_recon`, `record_ritual`, `record_decision_fact`).
2. **Double L1 `alfars-persistence::legacy::*` entanglement, misplaced distributed-coordination code & redundant L0b ID re-exports**:
   - `src/event.rs` hosts **`125` LOC** of distributed-coordination domain logic (`ResearchCoordinationAudit`, `ResearchCoordinationAuditKind`, `replay_research_coordination`) consumed exclusively by `crates/alfars-distributed/src/research.rs`. That misplacement pulls `alfars_contracts::domain_ids::distributed::*` into `alfars-audit` and pins `alfars-audit` onto `tools/policy.toml`'s `"alfars_persistence::legacy::research_transfer"` allowlist solely for `ResearchCoordinatorAuthorityId`.
   - `src/exchange.rs` pins `alfars-audit` onto `"alfars_persistence::legacy::lab_compat"` solely to read the string constant `alfars_persistence::legacy::lab_compat::exchange::AUDIT_PREFIX` (`"lab.exchange.audit."`), and parses/encodes JSON via raw `serde_json` instead of L0a bounded codecs over clean core `CheckpointStore`.
   - `src/lib.rs` and `src/archive.rs` redundantly re-export L0b audit IDs (`DecisionEventId`, `ApprovalId`, `ArchiveId`), causing **7 downstream files** across `alfars-lab`, `alfars-py`, and `alfars-server` to route L0b domain ID imports through L3 `alfars-audit`.
3. **Bloated dependency profile (`8 prod / 1 dev`), dead downstream dep & unfinished ADR-009 WAL handoff**:
   - `crates/alfars-audit/Cargo.toml` carries **`4` unused or redundant production dependencies**: `chrono` (`0` uses), `uuid` (`0` uses), `sha2` (`0` uses in existing crate; absorbed `factor_decision` uses L0a `alfars_core::codec::canonical_json::Sha256Sink`), and `serde_json` (used only in `exchange.rs`, replaceable by L0a bounded codecs `deserialize_json_bounded` + `canonical_json_to_vec_bounded`).
   - `crates/alfars-cli/Cargo.toml` declares an unused `alfars-audit` dependency (`0` imports).
   - While [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md) Stage 3b introduced `AuditWalLog` over L1 `WalStore` (`src/wal_log.rs`, `457` LOC), `AuditEngine` was never connected to `AuditWalLog` (`AuditEngine::with_wal` does not exist), leaving `AuditEngine` purely in-memory and `AuditWalLog` as a standalone sidecar.
4. **Semantic defects (`DEBT-044`, hardcoded `query_at`, silent lock-poison discard) & missing `[strict_lint_ratchet]`**:
   - `covers(period, at)` (`src/lib.rs:344`, `DEBT-044`) compares microsecond `Timestamp.0` directly against epoch-day ordinals (`u64::from(period.start().days())`), silently misclassifying real UTC timestamps instead of converting via `at.date_in(MarketTz::Utc)`.
   - `query::run_query` hardcodes `query_at: Timestamp(0)` (`src/query.rs:101`).
   - `report::generate` discards the `lock_poisoned` boolean returned by `lock_state_recover` (`let (st, _) = ...`), and `AuditState` carries a bare `#[allow(dead_code)]` attribute (`src/lib.rs:94`).
   - Although `#![forbid(unsafe_code)]` is already active, `alfars-audit` is not yet locked into `tools/policy.toml [strict_lint_ratchet]` (`11/21` crates currently locked — 100% L0 + 100% L2 + L1 `alfars-persistence`; `0/5` L3 crates locked).
5. **Cross-workspace governance & audit fragmentation (`~1,330` prod LOC across `alfars-warehouse` and `alfars-lab`)**:
   - **`crates/alfars-warehouse/src/audit.rs` (`1,151` LOC)** — whose own module header states *"Audit owns event identity and transition validation"* — implements hash-chained `FactorDecisionEvent` / `FamilyDecisionEvent` issuance and deterministic replay inside `alfars-warehouse` using direct `sha2` instead of L0a `Sha256Sink`, despite depending strictly on `alfars-audit::AuditError` and L0b `alfars-contracts::domain_ids::*` (zero warehouse storage, L1, or L2 dependencies).
   - **`crates/alfars-warehouse/src/promotion.rs:52–107` (`56` LOC)** implements `verify_audit_binding` outside `alfars-audit` by manually querying and inspecting `AuditEngine` events.
   - **`crates/alfars-lab/src/{scheduler.rs:4777–4879, records.rs:2976–2995}` (`~123` LOC)** implements post-trade plan-vs-fills gross reconciliation (`ExpectedFill`, `ExecutionReconcileReport`, `run_reconcile`) inside `alfars-lab` while `alfars-audit/src/recon.rs` remained an unused stub.
6. **Python governance surface gaps, stubbed/untested ops bindings, missing independent oracle & stale architecture documentation**:
   - The Python `alfars` surface exposes zero standalone audit/reconciliation entrypoints (`alfars.reconcile_plan_fills`, `alfars.verify_audit_wal`), `crates/alfars-py/src/tasks.rs` carries audited governance/ops class stubs and missing input validation with missing `lab.{gate,preflight,telemetry,incident}` test coverage, there is zero independent pure-Python governance/audit oracle (`py-alfars/tests/oracles/audit_governance_oracle.py`), and [`overview.md`](../architecture/overview.md) lacks an authoritative capability-ownership row for `alfars-audit`.

## Decision

Decompose **L3 Depth-0 `alfars-audit`** — the first L3 crate to undergo first-principles decomposition — into a **100% legacy-free, strictly acyclic 9-module Rust 2024 governance & audit plane** (`error`, `event`, `wal_log`, `state`, `query`, `engine`, `factor_decision`, `recon`, `exchange` beneath a thin `lib.rs` facade) with **zero `alfars_audit::legacy` module**, **zero L1 `alfars-persistence::legacy::*` dependencies** (exiting both `research_transfer` and `lab_compat`), **zero L2 dependencies**, **zero sibling L3 dependencies**, and a minimal **`4 prod / 1 dev`** dependency manifest (`alfars-core`, `alfars-contracts`, clean core `alfars-persistence`, `serde`; dev `tempfile`). Direct-delete all `8` dead B5 scaffold modules and zero-caller shells, move `ResearchCoordinationAudit` to its true owner `alfars-distributed`, close the ADR-009 WAL handoff gap via `AuditEngine::with_wal`, fix `DEBT-044` UTC date coverage and `AuditResult::query_at`, encapsulate `AuditState` as `pub(crate)`, lock `alfars-audit` as the **12th / 21** 7/7 `[strict_lint_ratchet]` crate (**1st L3 crate**), vertically absorb three fragmented governance/audit clusters (`factor_decision`, `verify_artifact_promotion`, and `recon`) via `Replace-Don't-Append`, and close out with synchronized 3-place Python entrypoints, repaired governance/ops bindings, and an independent pure-Python verification oracle.

### 1. Plane Identity, "Never Decides" Principle & Minimal `4 prod / 1 dev` Dependency Profile (D1)

- **L3 Depth-0 Leaf Role**:
  - `alfars-audit` is the workspace's single authoritative owner of **immutable governance audit trails, cryptographically hash-chained factor/family lifecycle decision ledgers, signed artifact-promotion audit verification, dual-control package exchange audit validation, and post-trade plan-vs-fills reconciliation**.
  - **Never decides**: `alfars-audit` records, verifies, replays, and reconciles facts; it never evaluates operational gates (`alfars-lab::gates`), mutates warehouse registries (`alfars-warehouse`), or executes quantitative compute kernels (L2).
- **Target Dependency Profile (`8 prod / 1 dev` → `4 prod / 1 dev`)**:
  - **Production (`4` deps)**: `alfars-core`, `alfars-contracts`, `alfars-persistence` (clean core `CheckpointStore` + `WalStore` only — **zero `legacy::*`**), `serde`.
  - **Dev (`1` dep)**: `tempfile` (for durable WAL tests).
  - **Eliminated production dependencies (`4` removed)**:
    - `chrono` (`0` uses);
    - `uuid` (`0` uses);
    - `sha2` (`0` uses in existing crate; absorbed `factor_decision` computes bit-identical SHA-256 digests through L0a `alfars_core::codec::canonical_json::Sha256Sink`);
    - `serde_json` (`exchange.rs` switches to L0a bounded codecs `deserialize_json_bounded` and `canonical_json_to_vec_bounded`).
  - **Downstream manifest hygiene**:
    - Remove the dead `alfars-audit` dependency from `crates/alfars-cli/Cargo.toml` (`0` imports).
    - `crates/alfars-mine` transitions from an unused manifest entry to a direct production caller of `alfars_audit::factor_decision` in Stage 2 (replacing its indirect `alfars_warehouse::audit` import).

### 2. Double L1 Persistence Legacy Exit & 100% Legacy-Free Target (Zero `alfars_audit::legacy`) (D2)

Unlike crates that must temporarily quarantine misplaced active L1-coupled APIs, `alfars-audit` achieves **100% legacy-free status** directly in Stage 1 without creating an `alfars_audit::legacy` module:

1. **Exit `alfars_persistence::legacy::research_transfer` (Move Distributed Audit to `alfars-distributed`)**:
   - Relocate `ResearchCoordinationAudit`, `ResearchCoordinationAuditKind`, and `replay_research_coordination` (`125` LOC currently in `crates/alfars-audit/src/event.rs`, consumed exclusively by `crates/alfars-distributed/src/research.rs`) into their true owning crate at `crates/alfars-distributed/src/coordination_audit.rs`.
   - Introduce a domain-neutral `AuditPayload::Structured { schema: String, payload_json: String }` variant on `AuditEngine`, allowing `alfars-distributed` to record and replay canonical JSON coordination events through `AuditEngine` without embedding distributed-cluster types inside `alfars-audit`.
   - Drop all `alfars_contracts::domain_ids::distributed::*` imports from `alfars-audit` and remove `"alfars-audit"` from `tools/policy.toml [architecture.legacy_quarantine]."alfars_persistence::legacy::research_transfer"` (`3 → 2` crates: `alfars-distributed`, `alfars-warehouse`).
2. **Exit `alfars_persistence::legacy::lab_compat` (Self-Contained Exchange Audit Over Clean Core `CheckpointStore`)**:
   - Define `pub const EXCHANGE_AUDIT_PREFIX: &str = "lab.exchange.audit.";` directly in `alfars_audit::exchange` and replace raw `serde_json` calls with L0a bounded JSON codecs (`deserialize_json_bounded` + `canonical_json_to_vec_bounded`) persisted through clean core `alfars_persistence::CheckpointStore`.
   - Prune zero-caller `ExchangeKind::Finalize`, delete the now-unused `AUDIT_PREFIX` constant from `crates/alfars-persistence/src/legacy/lab_compat.rs`, and remove `"alfars-audit"` from `tools/policy.toml [architecture.legacy_quarantine]."alfars_persistence::legacy::lab_compat"` (`2 → 1` crate: `alfars-lab`).
3. **Retire Redundant L0b Audit ID Re-Exports**:
   - Remove crate-root/module re-exports of `DecisionEventId`, `ApprovalId`, and `ArchiveId` from `alfars-audit` and migrate all **7 downstream call sites** across `alfars-lab`, `alfars-py`, and `alfars-server` to import directly from L0b `alfars_contracts::domain_ids::audit`.

### 3. Pre-Release Zero-Caller Pruning & Strict Encapsulation (D3)

- **Direct-delete `8` dead B5 scaffold modules (`502` LOC)**:
  - Delete `compliance.rs`, `decisions.rs`, `overrides.rs`, `rituals.rs`, `sched.rs`, `security.rs`, `report.rs`, and the dead `81`-LOC `recon.rs` stub (`ReconSeverity`, `ReconStatus`, `ReconLedgerEntry`, `ReconLedgerState`).
  - Replace the sole discarded call `let _report = audit.generate_report(&range)` in `crates/alfars-lab/src/scheduler.rs:7093` with a real period-filtered `audit.query(&AuditQuery::for_period(range))`.
- **Direct-delete zero-caller types, enum variants & `AuditEngine` methods**:
  - Delete `ArchiveResult`, `IntegrityReport`, `RetentionKind::{Ttl, Regulatory}`, `ConsumerProgress`, `DataChangeDecl`, `AuditError::QueryDegraded`, `ExchangeKind::Finalize`, **`11` unused `AuditEventKind` variants**, **`8` unused `AuditPayload` variants**, and **`7` dead `AuditEngine` methods** (`register_decision`, `register_override`, `register_compliance`, `open_recon`, `close_recon`, `record_ritual`, `record_decision_fact`).
- **Close the `pub state` encapsulation hole**:
  - Change `AuditState` and `AuditEngine.state` to `pub(crate)`, preventing external mutation or lock-bypassing of append-only event storage; migrate the sole external test bypass (`crates/alfars-distributed/src/research.rs:6517`) to `AuditEngine::query(&AuditQuery::all())`.

### 4. Break 5-Node SCC → Strictly Acyclic 9-Module Rust 2024 Core DAG (D4)

Decompose `crates/alfars-audit/src/` into **9 strictly acyclic domain modules** plus a thin root facade `lib.rs` (`0` internal cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` `legacy/` modules, `0` `std::fs` calls):

- **`error`** *(pure leaf, `0` internal deps)*: `AuditError` (`UnsignedEvent`, `ValidationFailed`, `StorageUnavailable(String)`, `Internal(String)`).
- **`event`** *(`→ error`)*: `EventId`, `SignatureId`, `SignerHandle`, `AuditEventKind` (`5` live variants: `ParamChange`, `IncidentReview`, `DataConfigChange`, `ResearchCoordination`, `ArtifactPromotion`), `AuditPayload` (`3` live variants: `Other(String)`, `ArtifactPromotion(PromotionBinding)`, `Structured { schema: String, payload_json: String }`), `SignedAuditEvent`, `AuditSink`.
- **`wal_log`** *(`→ event` + clean core L1 `alfars_persistence::wal::WalStore`)*: `AuditWalConfig`, `AuditWalError`, `AuditWalRecord`, `AuditWalLog` (canonical JSON v1 hash-chained durable WAL over L1 `WalStore`, zero `std::fs`, pruned of 0-caller methods).
- **`state`** *(`→ {error, event, wal_log}`)*: `pub(crate) AuditState` (with optional attached `AuditWalLog`), `RetentionPolicy`, `RetentionKind` (`Permanent`), `lock_state` (fail-closed), `lock_state_recover` (propagates `lock_poisoned`, zero silent discard), and **fixed UTC `covers(period, at)`** closing `DEBT-044` via `at.date_in(MarketTz::Utc)`.
- **`query`** *(`→ {event, state}`)*: `AuditQuery` (`all`, `for_period`), `AuditResult` (fixing hardcoded `query_at: Timestamp(0)`), and `pub(crate) fn run_query`.
- **`engine`** *(`→ {error, event, state, query, wal_log}`)*: `AuditEngine` (`new`, **`with_wal`** closing the ADR-009 WAL handoff gap, `append`, `record_artifact_promotion`, **`verify_artifact_promotion`** absorbed from `alfars-warehouse/src/promotion.rs`, `verify_wal_chain`, `wal_stats`, `query`, `archive`) and `AuditSinkHandle`.
- **`factor_decision`** *(`→ error` + L0a `Sha256Sink` + L0b `domain_ids`)*: Vertically absorbed from `crates/alfars-warehouse/src/audit.rs` (`1,151` LOC) — `FactorDecisionKind`, `FactorDecisionEvent`, `FactorDecisionInput`, `FamilyDecisionKind`, `FamilyDecisionEvent`, `FamilyDecisionInput`, `FactorCurrentState`, `replay_factor_decisions`, `replay_family_decisions` (bit-identical SHA-256 digests, zero `sha2` dep).
- **`recon`** *(`→ error` + L0b `trading::exec::{Fill, FillStatus}`)*: Vertically absorbed from `crates/alfars-lab/src/{scheduler.rs:4777–4879, records.rs:2976–2995}` — `PlanTargetRef`, `ExpectedFill`, `ExecutionReconcileReport`, `reconcile_plan_fills` (zero L1/L2 deps).
- **`exchange`** *(pure leaf, `0` internal deps; clean core L1 `alfars_persistence::CheckpointStore` + L0a bounded JSON codecs)*: `EXCHANGE_AUDIT_PREFIX`, `ExchangeKind` (`Publish`, `Pull`, `Approval`), `ExchangeAuditEntry` (`approval_evidence_ok`, `record`).
- **`lib.rs`** *(thin root facade)*: `#![forbid(unsafe_code)]`, **7/7 `[strict_lint_ratchet]`** (**12th / 21** locked workspace crate; **1st L3 crate**), explicit caller-backed core re-exports, zero business logic, zero `mod.rs`, zero `pub use *`, zero `#[path]`.

#### Target Core Topology (ADR-017 — 100% Legacy-Free Acyclic 9-Module DAG)

```mermaid
flowchart TB
    subgraph CORE["L3 Depth-0 · alfars-audit (Acyclic 9-Module Rust 2024 DAG · 100% Legacy-Free · Zero L2 / Zero Sibling L3 / Zero std::fs · #![forbid(unsafe_code)])"]
        err["error (AuditError · Pure Leaf)"]
        ev["event (EventId · SignatureId · SignerHandle · 5 AuditEventKind · 3 AuditPayload · SignedAuditEvent · AuditSink)"]
        wal["wal_log (AuditWalConfig · AuditWalError · AuditWalRecord · AuditWalLog)"]
        st["state (pub(crate) AuditState · RetentionPolicy · RetentionKind · lock_state · UTC covers [DEBT-044 fix])"]
        qry["query (AuditQuery · AuditResult [real query_at] · pub(crate) run_query)"]
        eng["engine (AuditEngine [new/with_wal/append/record+verify_artifact_promotion/verify_wal_chain/wal_stats/query/archive] · AuditSinkHandle)"]
        fdec["factor_decision (FactorDecision* · FamilyDecision* · FactorCurrentState · replay_* · Sha256Sink)"]
        rec["recon (PlanTargetRef · ExpectedFill · ExecutionReconcileReport · reconcile_plan_fills)"]
        exch["exchange (EXCHANGE_AUDIT_PREFIX · ExchangeKind · ExchangeAuditEntry · Pure Leaf)"]

        ev --> err
        wal --> ev
        st --> err
        st --> ev
        st --> wal
        qry --> ev
        qry --> st
        eng --> err
        eng --> ev
        eng --> st
        eng --> qry
        eng --> wal
        fdec --> err
        rec --> err
    end

    subgraph UP["Upstream Dependencies (4 Prod / 1 Dev · Zero L1 Legacy · Zero L2 · Zero Sibling L3)"]
        l1p["L1 alfars-persistence (Clean Core Only: WalStore · CheckpointStore · Zero legacy::*)"]
        l0b["L0b alfars-contracts (PromotionBinding · trading::exec::{Fill, FillStatus} · domain_ids)"]
        l0a["L0a alfars-core (Timestamp · DateRange · MarketTz · Sha256Sink · Bounded JSON Codecs)"]
    end

    wal --> l1p
    exch --> l1p
    CORE --> l0b
    CORE --> l0a
```

### 5. Cross-Workspace Absorption Boundaries (`Replace-Don't-Append`) (D5)

Every candidate governance or audit capability across the workspace is classified strictly by layer and dependency ownership:

| Disposition | Capability & Source Location | Target / Owning Crate | Architectural Rationale |
|---|---|---|---|
| **Absorb Now (#1)** | Hash-chained factor & family lifecycle decision ledger (`crates/alfars-warehouse/src/audit.rs`, `1,151` LOC) | `alfars-audit::factor_decision` | Zero warehouse storage, L1, or L2 dependencies; depends strictly on `AuditError` + L0b `domain_ids` + L0a `Sha256Sink`. Delete `crates/alfars-warehouse/src/audit.rs` in Stage 2; `alfars-mine`, `alfars-warehouse`, and `alfars-lab` consume `alfars_audit::factor_decision` directly. |
| **Absorb Now (#2)** | Signed artifact-promotion audit binding verification (`crates/alfars-warehouse/src/promotion.rs:52–107`, `verify_audit_binding`) | `AuditEngine::verify_artifact_promotion` (`alfars-audit::engine`) | Co-locates promotion audit verification with `record_artifact_promotion` inside `AuditEngine`; `alfars-warehouse/src/promotion.rs` delegates directly instead of manually querying internal event shapes. |
| **Absorb Now (#3)** | Post-trade plan-vs-fills gross reconciliation (`crates/alfars-lab/src/{scheduler.rs:4777–4879, records.rs:2976–2995}`) | `alfars-audit::recon` | Uses L0b `alfars_contracts::trading::exec::{Fill, FillStatus}` directly (zero `alfars-executor` / L2 dep); `alfars-lab::scheduler::run_reconcile` slims to a thin JSON deserialization/serialization wrapper over `reconcile_plan_fills`. |
| **Reserved (Future L3 ADRs)** | `alfars-lab::trial_ledger` (calls L2 `alfars-diag` & `alfars-risk`); `PpAcceptance` / `enter_prod` / `publish` / `approve` / `deploy_package` orchestration (`AlfarsLab` session coupling); `alfars-lab::package` (`OperatorRegistry`/legacy coupling); `replay_w3_decision_history` (warehouse pagination) | Deferred to `alfars-lab` / `alfars-warehouse` ADRs | Absorbing these now would pull L2 compute crates, session state, or warehouse storage pagination into Depth-0 `alfars-audit`, violating its zero-L2 / zero-sibling-L3 invariant. |
| **Rejected (Belongs Elsewhere)** | L0b `alfars-contracts::governance/*`; `alfars-warehouse::{promotion::{promote_closure, admit_promoted_closure}, retention, storage::WarehouseOrphanAuditSession, diag::OutOfSampleLedgerEntry}`; `alfars-lab::{gates, pipeline::audit_truncation, release, ops}`; `alfars-distributed::DistributedResearchJournal`; `alfars-executor` in-sim invariants; `alfars-data::Q1PanelAudit`; `alfars-mine` admission checks; L1 `alfars-persistence::wal::WalStore` | Respective owning crates (L0b, L1, L2, sibling L3) | Either pure cross-layer DTOs (L0b), physical durability mechanics (L1), compute/data invariants (L1/L2), or operational gate/registry mutations that violate `alfars-audit`'s *"never decides"* boundary. |

### 6. Safety Ratchet, Python Surface, Independent Oracle & Verification Gates (D6)

- **12th / 21 `[strict_lint_ratchet]` crate (1st L3 crate)**:
  - Retain `#![forbid(unsafe_code)]`, remove bare `#[allow(dead_code)]`, lock `"crates/alfars-audit/src/lib.rs"` into `tools/policy.toml [strict_lint_ratchet]` (7/7 required lints), and add an offline external public-API contract suite (`crates/alfars-audit/tests/public_api_contract.rs`) wired alongside `--lib` and `tests/wal_audit_durability.rs` in `Makefile` & CI.
- **3-Place synchronized Python surface (`crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, `py-alfars/alfars/__init__.pyi`)**:
  - Expose standalone entrypoints **`alfars.reconcile_plan_fills`** and **`alfars.verify_audit_wal`** synchronized across all three files.
  - Repair audited governance/ops class stubs & input validation in `crates/alfars-py/src/tasks.rs` and add test coverage for `lab.{gate,preflight,telemetry,incident}`.
- **Independent pure-Python reference oracle (`audit_governance_oracle.py`)**:
  - Deliver offline zero-optional-dep pure-Python `py-alfars/tests/oracles/audit_governance_oracle.py` plus CI-gated `py-alfars/tests/test_audit_core.py` cross-checking canonical SHA-256 factor/family decision event digests & replay transitions, post-trade gross fill reconciliation (fill rate, deviation, fail-closed slippage bps), dual-control exchange approval evidence, UTC `covers(period, at)` date boundaries, and WAL chain verification.

### 7. Non-Negotiable Structural Invariants

1. **Strict Acyclic 9-Module Zero-L2 / Zero-Sibling-L3 / 100% Legacy-Free Core DAG**: `error` and `exchange` are pure leaves; `event` → `error`; `wal_log` → `event`; `state` → `{error, event, wal_log}`; `query` → `{event, state}`; `engine` → `{error, event, state, query, wal_log}`; `factor_decision` → `error`; `recon` → `error`. Zero internal cycles, zero `mod.rs`, zero `#[path]`, zero `pub use *`, zero `std::fs`, zero `alfars_audit::legacy` module, zero `alfars-data`, zero L2 crates, and zero sibling L3 crates.
2. **Double L1 Legacy Exit & `4 prod / 1 dev` Manifest**: `"alfars-audit"` is removed from both `alfars_persistence::legacy::research_transfer` and `alfars_persistence::legacy::lab_compat` in `tools/policy.toml`; `ResearchCoordinationAudit*` lives in `alfars-distributed`; `AUDIT_PREFIX` is deleted from `alfars-persistence::legacy::lab_compat`; `chrono`, `uuid`, `sha2`, and `serde_json` are removed from `crates/alfars-audit/Cargo.toml`; and dead `alfars-audit` is removed from `crates/alfars-cli/Cargo.toml`.
3. **Append-Only Encapsulation & Wired WAL Durability**: `AuditState` is `pub(crate)`; external crates interact strictly through `AuditEngine`, `AuditSinkHandle`, and `AuditQuery`; `AuditEngine::with_wal` persists signed events atomically through L1 `WalStore` (closing the ADR-009 handoff gap); `covers(period, at)` converts timestamps via `MarketTz::Utc` (`DEBT-044` closed); `AuditResult::query_at` reports real clock timestamps; and `lock_state_recover` never silently drops poison flags.
4. **Never Decides & Single Authoritative Governance Audit Owner (`Replace-Don't-Append`)**: `alfars-audit` records, verifies, replays, and reconciles facts without mutating warehouse registries or evaluating operational gates; `crates/alfars-warehouse/src/audit.rs` is deleted in place, `promotion.rs::verify_audit_binding` delegates to `AuditEngine::verify_artifact_promotion`, and `alfars-lab::scheduler::run_reconcile` delegates to `alfars_audit::recon::reconcile_plan_fills`.
5. **12th 7/7 `[strict_lint_ratchet]` Crate, Synchronized Python Surface & Pure-Python Oracle**: `#![forbid(unsafe_code)]`, 7/7 strict lints locked in `tools/policy.toml`, offline `--lib` + `public_api_contract.rs` + `wal_audit_durability.rs` green in CI, 3-place synced `alfars.reconcile_plan_fills` & `alfars.verify_audit_wal`, repaired `tasks.rs` governance/ops bindings, and pure-Python `audit_governance_oracle.py` + `test_audit_core.py` passing offline in CI.

## Alternatives Rejected

- **Quarantining `ResearchCoordinationAudit` inside a new `alfars_audit::legacy` module instead of moving it to `alfars-distributed`**: `ResearchCoordinationAudit` has exactly one consumer (`alfars-distributed/src/research.rs`). Quarantining it inside `alfars-audit::legacy` would force `alfars-audit` to stay pinned on `alfars_persistence::legacy::research_transfer` and `alfars_contracts::domain_ids::distributed::*` and create an unnecessary legacy tree. Moving it directly to `alfars-distributed` over a domain-neutral `AuditPayload::Structured` variant yields a 100% legacy-free L3 Depth-0 leaf in a single stage.
- **Keeping the 8 dead B5 scaffold modules (`compliance`, `decisions`, `overrides`, `rituals`, `sched`, `security`, `report`, stub `recon`) "for future regulatory work"**: All eight modules have zero live production callers (the single `generate_report` call discards its output), form part of the 5-node `lib.rs` SCC, carry bare `#[allow(dead_code)]`, and contradict the Caller-First discipline. Direct pre-release deletion keeps the public API honest and auditable; future governance workflows can add concrete, caller-backed contracts when real requirements arrive.
- **Absorbing `alfars-lab::trial_ledger`, `PpAcceptance` / release orchestration, or `alfars-warehouse::promotion::promote_closure` into `alfars-audit`**: Each of those workflows depends on L2 compute (`alfars-diag`, `alfars-risk`), `AlfarsLab` session state, or `FactorWarehouseStore` mutations. Pulling them into `alfars-audit` would destroy its Depth-0 L3 leaf status, introduce L2/sibling-L3 dependencies, and violate the *"never decides"* boundary.
- **Retaining `sha2` and `serde_json` in `crates/alfars-audit/Cargo.toml` alongside L0a codecs**: L0a `alfars-core::codec` already owns bounded JSON parsing (`deserialize_json_bounded`), canonical JSON serialization (`canonical_json_to_vec_bounded`), and streaming SHA-256 (`Sha256Sink`). Reusing L0a primitives enforces uniform byte/depth bounds across `exchange` and `wal_log`, guarantees bit-identical digests for `factor_decision`, and halves the production dependency footprint from `8` to `4`.
- **Leaving `AuditEngine` purely in-memory while keeping `AuditWalLog` disconnected**: Leaves the ADR-009 Stage 3b WAL handoff incomplete and forces callers to coordinate two separate append-only chains manually. Wiring optional `AuditWalLog` ownership into `AuditState` via `AuditEngine::with_wal` unifies in-memory query/archive ergonomics with crash-recoverable L1 SHA-256 WAL durability.

## Staged Vertical Implementation (Stages 1–3 Complete)

Implementation landed vertically across three stages following Phase 0B caller-first specifications (`docs/developer/specifications/l3/alfars-audit/`) and algorithm design notes (`docs/developer/algorithms/l3/alfars-audit/`), keeping `make check` and `make test` green at every stage:

| Stage | Scope | Verified Exit State |
|---|---|---|
| **Stage 1: Dead-Code Pruning, Double L1 Legacy Exit, 5-Node SCC Dissolution, Semantic Bug Fixes & 12th Strict Lint Ratchet** *(Complete)* | Direct-deleted `9` dead/retired modules (`archive`, `compliance`, `decisions`, `overrides`, dead `recon` stub, `report`, `rituals`, `sched`, `security`; replaced discarded `scheduler.rs:7093` `generate_report` with period-filtered `audit.query`) + all dead zero-caller shells; relocated `ResearchCoordinationAudit*` + `replay_research_coordination` to `alfars-distributed/src/coordination_audit.rs` over bounded `AuditPayload::Structured`; switched `exchange.rs` to module-private `EXCHANGE_AUDIT_PREFIX` + L0a bounded codecs over clean core `CheckpointStore` and deleted `AUDIT_PREFIX` from `alfars-persistence::legacy::lab_compat`; exited BOTH `alfars_persistence::legacy::{research_transfer, lab_compat}` allowlists; migrated `10` downstream L0b ID import sites off `alfars-audit` to `alfars_contracts::domain_ids::audit`; shrank `Cargo.toml` to `4 prod / 1 dev` deps and dropped dead `alfars-audit` from `alfars-cli`; dissolved the 5-node SCC into acyclic core modules with `pub(crate) AuditState`; fixed `DEBT-044` UTC `covers(period, at)`, `AuditResult::query_at` (`Timestamp(st.now.max(1))`), and `lock_state_recover`; locked `alfars-audit` as **12th / 21** 7/7 `[strict_lint_ratchet]` crate (**1st L3 crate**); added offline `tests/public_api_contract.rs`. | `0` internal cycles, `0` `alfars_audit::legacy`, `0` consumed L1 legacy allowlists, `4 prod / 1 dev` deps, `12/21` `[strict_lint_ratchet]`, `src` prod LOC `-715` (`-42.2%`), `24/24` offline `alfars-audit` tests + `alfars-distributed` replay test green. |
| **Stage 2: Vertical Cross-Workspace Absorption (`Replace-Don't-Append`)** *(Complete)* | Vertically absorbed all three governance/audit clusters in place: (1) created `factor_decision.rs` using L0a `Sha256Sink` + bounded canonical JSON (bit-identical to 6 independent FIPS 180-4 golden SHA-256 vectors; zero `sha2`/`serde_json`), deleted `crates/alfars-warehouse/src/audit.rs` (`1,151` LOC), and migrated `alfars-warehouse`, `alfars-lab`, `alfars-mine` (activating its `alfars-audit` dep), and `alfars-py` directly onto `alfars_audit::factor_decision`; (2) added $O(1)$ `AuditEngine::verify_artifact_promotion` and deleted/delegated `crates/alfars-warehouse/src/promotion.rs::verify_audit_binding`; (3) created `recon.rs` (`PlanTargetRef`, `ExpectedFill`, `ExecutionReconcileReport`, `reconcile_plan_fills` using L0b `Fill`/`FillStatus`) and slimmed `crates/alfars-lab/src/{records.rs, scheduler.rs}` (`run_reconcile`). | `-1,298` net upstream LOC deleted (`-968` prod / `-330` test) across `alfars-warehouse` & `alfars-lab`, `0` parallel duplicates, `0` new deps (`4 prod / 1 dev`), `39/39` `alfars-audit` tests + `alfars-warehouse` / `alfars-lab` integration suites green. |
| **Stage 3 (Closeout): Wired `AuditEngine::with_wal`, 3-Place Python Surface, `tasks.rs` Repairs, Stdlib-Only Oracle & Living Docs** *(Complete)* | Wired `AuditEngine::{with_wal, verify_wal_chain, wal_stats}` + `AuditWalLog::open_and_replay` + write-ahead `AuditState::append_inner` (closing the ADR-009 Stage 3b handoff gap; expanded `tests/wal_audit_durability.rs` to 6 tests); exposed 3-place synced **`alfars.reconcile_plan_fills`** and **`alfars.verify_audit_wal`** (`crates/alfars-py/src/{audit.rs, lib.rs}`, `py-alfars/alfars/__init__.py`, `py-alfars/alfars/__init__.pyi`; `155` classes / `10` functions); repaired all `14` governance/ops classes in `crates/alfars-py/src/tasks.rs` + `ExecutionReconcileReport.{format_version, at}` + `TruncationAuditReport` docstring + `ReleasePlan` window stub + validation + `__repr__`; delivered stdlib-only **`py-alfars/tests/oracles/audit_governance_oracle.py`** (`1,029` LOC, 4 families, zero `numpy`/optional/`alfars` deps) + CI-gated **`py-alfars/tests/test_audit_core.py`** (incl. live `lab.{gate,preflight,telemetry,incident}`); synchronized all living developer architecture docs. | `41/41` offline `alfars-audit` tests (`28` `--lib` + `7` contract + `6` WAL), `test_audit_core.py` + `test_lib_surface.py` + `test_policy_guard.py` + workspace `clippy -- -D warnings` + `ruff` + `tools/check_policy.py` (5/5) 100% green. |

## Consequences

- **Expected Benefits**:
  - Establishes the workspace's **first decomposed & 7/7 `[strict_lint_ratchet]`-locked L3 crate (`12/21` total)** as a clean, **100% legacy-free Depth-0 leaf** with zero L2, zero sibling L3, and zero `alfars-data` dependencies.
  - Exits **two** L1 persistence legacy allowlists (`alfars_persistence::legacy::{research_transfer, lab_compat}`), shrinks `crates/alfars-audit/Cargo.toml` by half (`8 → 4` prod deps), removes a dead `alfars-cli` dependency, and resolves `DEBT-044` (UTC date filtering), `AuditResult::query_at`, `pub state` encapsulation leakage, and the ADR-009 `AuditEngine::with_wal` handoff gap.
  - Consolidates `~1,330` prod LOC of fragmented governance audit logic (`factor_decision` from `alfars-warehouse`, `verify_artifact_promotion` from `promotion.rs`, and `recon` from `alfars-lab`) into a single audited authority with pure-Python oracle parity.
- **Trade-offs & Risks**:
  - **Cross-crate Stage 1 & Stage 2 touchpoints**: Relocating `ResearchCoordinationAudit` to `alfars-distributed`, migrating `7` L0b ID import sites, deleting `crates/alfars-warehouse/src/audit.rs`, and replacing `run_reconcile` touches `alfars-distributed`, `alfars-persistence`, `alfars-warehouse`, `alfars-lab`, `alfars-mine`, `alfars-cli`, `alfars-py`, and `alfars-server`; mitigated by caller-first Phase 0B specs, staged vertical commits, and `tools/check_policy.py`.
  - **Bit-exact digest & JSON wire parity**: Replacing direct `sha2` in `factor_decision` with L0a `Sha256Sink`, switching `exchange.rs` to L0a bounded JSON codecs, and migrating `ResearchCoordinationAudit` to `AuditPayload::Structured` require deterministic byte/digest parity tests against existing fixtures and `audit_governance_oracle.py`.
  - **Deferred L3 governance workflows**: `trial_ledger`, release acceptance orchestration, and warehouse pagination remain in `alfars-lab` / `alfars-warehouse` until those crates undergo their own L3 decompositions, intentionally preserving `alfars-audit`'s zero-L2 / zero-sibling-L3 invariant.

### Verified Baseline (`9f8f3e7`) vs. Implemented Architecture (ADR-017 Complete)

| Metric | Pre-ADR-017 Baseline (Verified, `9f8f3e7`) | Implemented State (ADR-017 Stages 1–3 Complete) |
|---|---|---|
| `crates/alfars-audit` Layout & Footprint | `15` `src/` files (`2,297 LOC` = `1,694` prod + `603` unit-test) + `1` `tests/` (`438 LOC`) = **`2,735` Rust LOC**; `8` dead B5 scaffold modules (`502 LOC`); `11` dead `AuditEventKind`, `8` dead `AuditPayload`, `7` dead `AuditEngine` methods; raw `pub state: Arc<Mutex<AuditState>>` | **`10` `src/` files** (`3,538 LOC` = `2,176` prod + `1,362` unit-test) + **`2` `tests/` files** (`1,450 LOC`: `public_api_contract.rs` `684` + `wal_audit_durability.rs` `766`) = **`4,988` Rust LOC**; `0` dead B5 scaffolds; `5` live `AuditEventKind`, `3` live `AuditPayload`; `pub(crate) AuditState`; **`-1,298` net upstream LOC** (`-968` prod / `-330` test) deleted across `alfars-warehouse` & `alfars-lab` (`Replace-Don't-Append`) |
| Internal Module Graph | **5-node SCC** `{lib.rs, compliance.rs, query.rs, report.rs, rituals.rs}` via upward `super::` back-edges; `AuditWalLog` disconnected from `AuditEngine` | **`0` internal cycles**: strict **9-module acyclic Rust 2024 DAG** (`error` & `exchange` pure leaves; `event` → `error`; `wal_log` → `event`; `state` → `{error, event, wal_log}`; `query` → `{event, state}`; `engine` → `{error, event, state, query, wal_log}`; `factor_decision` → `error`; `recon` → `error`) with `AuditEngine::{with_wal, verify_wal_chain, wal_stats}` wired atomically to L1 `WalStore` |
| Production & Dev Dependencies | **`8` prod deps** (`alfars-core`, `alfars-contracts`, `alfars-persistence`, `chrono`, `serde`, `serde_json`, `sha2`, `uuid`) + **`1` dev dep** (`tempfile`); dead `alfars-audit` dep in `alfars-cli` | **`4` prod deps** (`alfars-core`, `alfars-contracts`, clean core `alfars-persistence`, `serde`) + **`1` dev dep** (`tempfile`); dropped `chrono`, `uuid`, `sha2` (→ L0a `Sha256Sink`), `serde_json` (→ L0a bounded codecs), and dead `alfars-cli` dep; `alfars-mine` active direct caller of `alfars_audit::FactorDecisionEvent` |
| Legacy Quarantine & L0b Hygiene | Consumes **`2` L1 persistence legacy allowlists** (`research_transfer`, `lab_compat`); hosts `125`-LOC `ResearchCoordinationAudit` for `alfars-distributed`; re-exports `DecisionEventId`/`ApprovalId`/`ArchiveId` (`10+` downstream sites) | **100% legacy-free** (`0` `alfars_audit::legacy`, **`0` consumed legacy allowlists**); `ResearchCoordinationAudit*` moved to `alfars-distributed/src/coordination_audit.rs`; `AUDIT_PREFIX` deleted from `alfars-persistence::legacy::lab_compat`; all downstream sites import L0b IDs directly from `alfars_contracts::domain_ids::audit` |
| Semantic Correctness, Safety Ratchet, Python & Oracle | `DEBT-044` microsecond-vs-epoch-day bug in `covers()`; hardcoded `query_at: Timestamp(0)`; bare `#[allow(dead_code)]`; NOT in `[strict_lint_ratchet]`; `22` Rust tests; `0` standalone Python audit fns; stubbed/untested `tasks.rs` bindings; `0` oracle | Fixed UTC `covers(period, at)` via `MarketTz::Utc`; real non-zero `query_at`; poison-explicit `lock_state_recover`; `#![forbid(unsafe_code)]` + **`12th / 21` 7/7 `[strict_lint_ratchet]` crate (1st L3 crate)**; **`41` offline Rust tests** (`28` `--lib` + `7` contract + `6` WAL); 3-place synced `alfars.reconcile_plan_fills` & `alfars.verify_audit_wal` (`155` classes / `10` fns); repaired `14` `tasks.rs` classes + `ExecutionReconcileReport.{format_version, at}` + live `lab.{gate,preflight,telemetry,incident}` tests; stdlib-only `audit_governance_oracle.py` (`1,029` LOC, 4 families, 6 FIPS golden digests) + CI-gated `test_audit_core.py` |
