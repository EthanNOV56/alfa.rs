# `alfars-audit` Architecture

> Layer: **L3 Business / Governance & Audit Plane (`alfars-audit`, Depth-0 L3 Leaf · First L3 Crate · 100% Legacy-Free)** · Governing ADR: [ADR-017](../../../decisions/ADR-017-l3-governance-audit-plane-decomposition.md) (**Accepted / Implemented — Stages 1–3 Complete**)
> Scope: **Living implemented architecture & boundaries (ADR-017 Complete)** contrasted against the verified pre-ADR-017 baseline (`9f8f3e7`). Behavioral specifications live in [`specifications/l3/alfars-audit/`](../../../specifications/l3/alfars-audit/core-engine-wal-and-exchange.md) and algorithm design notes live in [`algorithms/l3/alfars-audit/`](../../../algorithms/l3/alfars-audit/hash-chain-wal-decision-replay-and-reconcile.md) (see [`specifications/README.md`](../../../specifications/README.md) and [`algorithms/README.md`](../../../algorithms/README.md)).

## Purpose & Responsibility Boundaries

- **Owns (Implemented — ADR-017 Stages 1–3 Complete)**:
  - **Immutable governance audit trails, cryptographically hash-chained factor/family lifecycle decision ledgers, signed artifact-promotion audit verification, dual-control package exchange audit validation, and post-trade plan-vs-fills reconciliation** at L3 Depth 0:
    - **Native error taxonomy (`error`)**: Pure leaf `AuditError` (`UnsignedEvent`, `ValidationFailed`, `StorageUnavailable(String)`, `Internal(String)`) with zero internal dependencies.
    - **Signed audit event & sink contracts (`event`)**: `EventId`, `SignatureId`, `SignerHandle`, `AuditEventKind` (`5` live variants: `ParamChange`, `IncidentReview`, `DataConfigChange`, `ResearchCoordination`, `ArtifactPromotion`), `AuditPayload` (`3` live variants: `Other(String)`, `ArtifactPromotion(PromotionBinding)`, domain-neutral `Structured { schema: String, payload_json: String }`), `SignedAuditEvent`, and `AuditSink`.
    - **Durable WAL-backed audit log (`wal_log`)**: `AuditWalConfig`, `AuditWalError`, `AuditWalRecord`, and `AuditWalLog` — canonical JSON v1 hash-chained envelopes persisted strictly via clean core L1 [`alfars_persistence::wal::WalStore`](../l1/alfars-persistence.md) with zero `std::fs`.
    - **Encapsulated append-only state & UTC period filtering (`state`)**: `pub(crate) AuditState` (with optional attached `AuditWalLog`), `RetentionPolicy`, `RetentionKind::Permanent`, fail-closed `lock_state`, poison-propagating `lock_state_recover`, and UTC `covers(period, at)` using `at.date_in(MarketTz::Utc)` (closing `DEBT-044`).
    - **Read-only audit query surface (`query`)**: `#[derive(Default)] AuditQuery`, `AuditResult` (carrying real non-zero `query_at = Timestamp(st.now.max(1))`), and `pub(crate) fn run_query`.
    - **Unified signed audit engine (`engine`)**: `AuditEngine` (`new`, `with_wal` closing the [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md) handoff gap, `append`, `record_artifact_promotion`, $O(1)$ `verify_artifact_promotion` absorbed from `alfars-warehouse/src/promotion.rs`, `verify_wal_chain`, `wal_stats`, `query`, `archive`) and `AuditSinkHandle`.
    - **Hash-chained factor & family decision ledger (`factor_decision`)**: Vertically absorbed from `crates/alfars-warehouse/src/audit.rs` (`1,151` LOC deleted) — `FactorDecisionKind`, `FactorDecisionEvent`, `FactorDecisionInput`, `FamilyDecisionKind`, `FamilyDecisionEvent`, `FamilyDecisionInput`, `FactorCurrentState`, `replay_factor_decisions`, and `replay_family_decisions`, computing bit-identical SHA-256 digests via L0a `alfars_core::codec::canonical_json::Sha256Sink` (zero direct `sha2`).
    - **Post-trade plan-vs-fills gross reconciliation (`recon`)**: Vertically absorbed from `crates/alfars-lab/src/{records.rs, scheduler.rs}` — `PlanTargetRef`, `ExpectedFill`, `ExecutionReconcileReport`, and `reconcile_plan_fills` consuming L0b `alfars_contracts::trading::exec::{Fill, FillStatus}` (zero L1/L2 dependencies).
    - **Dual-control exchange audit validation & persistence (`exchange`)**: Pure leaf defining module-private `EXCHANGE_AUDIT_PREFIX` (`"lab.exchange.audit."`), `ExchangeKind` (`Publish`, `Pull`, `Approval`), and `ExchangeAuditEntry` (`approval_evidence_ok`, `record`) over clean core L1 `CheckpointStore` + L0a bounded JSON codecs (zero `serde_json`, zero `alfars_persistence::legacy::lab_compat`).
- **"Never Decides" Principle**:
  - `alfars-audit` **records, verifies, replays, and reconciles facts**; it never evaluates operational gates (`alfars-lab::gates`), mutates warehouse registries (`alfars-warehouse`), or executes quantitative compute kernels (L2).
- **Does NOT Own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Cross-layer governance DTOs & audit domain IDs (`DecisionEventId`, `ApprovalId`, `ArchiveId`, `PromotionBinding`, `DecisionFact`, `Fill`, `FillStatus`)** → owned strictly by L0b [`alfars-contracts`](../l0/alfars-contracts.md); `alfars-audit` never re-exports L0b IDs through its crate root.
  - **Canonical JSON codecs, bounded JSON parsing, SHA-256 sinks, calendars & `MarketTz`** → owned strictly by L0a [`alfars-core`](../l0/README.md).
  - **Physical disk WAL framing, file locking, atomic writes & checkpoint storage** → owned strictly by L1 [`alfars-persistence`](../l1/alfars-persistence.md); `alfars-audit` performs zero `std::fs` calls and consumes clean core `WalStore` / `CheckpointStore` only (zero `alfars_persistence::legacy::*`).
  - **Distributed coordinator audit schemas & replay (`ResearchCoordinationAudit*`, `replay_research_coordination`, `DistributedResearchJournal`)** → owned strictly by sibling L3 `alfars-distributed` (`src/coordination_audit.rs`), recording canonical JSON payloads through `AuditPayload::Structured`.
  - **Warehouse closure promotion/admission mutations, orphan audit sessions, retention policy & OOS ledgers** → owned strictly by sibling L3 `alfars-warehouse` (`promote_closure`, `admit_promoted_closure`, `retention`, `WarehouseOrphanAuditSession`, `OutOfSampleLedgerEntry`).
  - **Operational gates, PIT truncation audits, release/ops workflows, trial ledgers & session orchestration** → owned strictly by sibling L3 `alfars-lab` (`gates`, `pipeline::audit_truncation`, `release`, `ops`, `trial_ledger`, `PpAcceptance`, `package`).
  - **Market-data quality audits (`Q1PanelAudit`), in-simulation execution invariants, L2 analytics & mining admission checks** → owned strictly by L1 `alfars-data`, L2 compute crates (`alfars-executor`, `alfars-diag`, etc.), and L3 `alfars-mine`.

## Pre-ADR-017 Baseline vs. Implemented Architecture (ADR-017 Complete)

> **Status**: `ADR-017` is **Accepted / Implemented (Stages 1–3 Complete)**. The left column records the verified baseline (`crates/alfars-audit` at commit `9f8f3e7`); the right column records the verified final implemented state across Stages 1–3.

| Dimension | Pre-ADR-017 Baseline (Verified, `9f8f3e7`) | Implemented State (ADR-017 Stages 1–3 Complete) |
|---|---|---|
| **Crate Footprint & Dead Surface** | `15` `src/` files / **`2,297` LOC** (`1,694` prod + `603` unit-test) + `1` `tests/wal_audit_durability.rs` (`438` LOC) = **`2,735` Rust LOC**; `8` dead B5 scaffold modules (`502` LOC); `11` unused `AuditEventKind`, `8` unused `AuditPayload`, `7` dead `AuditEngine` methods; raw `pub state: Arc<Mutex<AuditState>>`. | **`10` `src/` files** (`3,538` LOC = `2,176` prod + `1,362` unit-test) + **`2` `tests/` files** (`1,450` LOC: `public_api_contract.rs` `684` + `wal_audit_durability.rs` `766`) = **`4,988` Rust LOC**; `0` dead B5 scaffolds; `5` live `AuditEventKind`, `3` live `AuditPayload`; `pub(crate) AuditState`; **`-1,298` net upstream LOC** (`-968` prod / `-330` test) deleted across `alfars-warehouse` & `alfars-lab` (`Replace-Don't-Append`). |
| **Internal Module Graph** | **5-node SCC** `{lib.rs, compliance.rs, query.rs, report.rs, rituals.rs}` via upward `super::` back-edges; `AuditWalLog` disconnected from `AuditEngine`. | **Strict acyclic 9-module Rust 2024 core DAG (`0` cycles, `0` `mod.rs`, `0` `pub use *`, `0` `#[path]`)**: pure leaves `error` & `exchange`; `event` → `error`; `wal_log` → `event`; `state` → `{error, event, wal_log}`; `query` → `{event, state}`; `engine` → `{error, event, state, query, wal_log}`; `factor_decision` → `error`; `recon` → `error`; `AuditEngine::{with_wal, verify_wal_chain, wal_stats}` wired atomically to L1 `WalStore`. |
| **Cargo Dependency Profile** | **`8` prod deps** (`alfars-core`, `alfars-contracts`, `alfars-persistence`, `chrono`, `serde`, `serde_json`, `sha2`, `uuid`) + **`1` dev dep** (`tempfile`); dead `alfars-audit` dep in `crates/alfars-cli/Cargo.toml`. | **`4` prod deps** (`alfars-core`, `alfars-contracts`, clean core `alfars-persistence`, `serde`) + **`1` dev dep** (`tempfile`); dropped `chrono`, `uuid`, `sha2` (→ L0a `Sha256Sink`), `serde_json` (→ L0a bounded codecs), and dead `alfars-cli` dep; `alfars-mine` active direct caller of `alfars_audit::FactorDecisionEvent`. |
| **Legacy Quarantine & L0b Hygiene** | Consumes **`2` L1 persistence legacy allowlists** (`research_transfer`, `lab_compat`); hosts `125`-LOC `ResearchCoordinationAudit*` for `alfars-distributed`; re-exports `DecisionEventId`, `ApprovalId`, `ArchiveId` (`10+` downstream files). | **100% legacy-free** (**zero `alfars_audit::legacy` module**, **`0` consumed legacy allowlists**); `ResearchCoordinationAudit*` moved to `alfars-distributed/src/coordination_audit.rs`; `AUDIT_PREFIX` deleted from `alfars-persistence::legacy::lab_compat`; all downstream sites import L0b IDs directly from `alfars_contracts::domain_ids::audit`. |
| **Semantic Correctness & Safety Ratchet** | `DEBT-044` microsecond-vs-epoch-day bug in `covers()`; hardcoded `query_at: Timestamp(0)`; `report::generate` discards `lock_poisoned`; bare `#[allow(dead_code)]`; `#![forbid(unsafe_code)]` active but NOT in `[strict_lint_ratchet]`; `22` Rust tests. | Fixed UTC `covers(period, at)` via `at.date_in(MarketTz::Utc)`; real non-zero `AuditResult::query_at`; poison-explicit `lock_state_recover`; `#![forbid(unsafe_code)]` + locked as **`12th / 21` `[strict_lint_ratchet]` crate (7/7 lints — 1st L3 crate!)**; **`41` offline Rust tests** (`28` `--lib` + `7` `public_api_contract` + `6` `wal_audit_durability`) in CI. |
| **Python Surface & Independent Oracle** | `0` standalone audit/reconcile Python functions; audited `crates/alfars-py/src/tasks.rs` governance/ops stubs & missing validation; missing `lab.{gate,preflight,telemetry,incident}` tests; `0` independent oracle. | 3-place synced **`alfars.reconcile_plan_fills`** & **`alfars.verify_audit_wal`** (`155` classes / `10` functions); repaired all `14` `tasks.rs` classes + `ExecutionReconcileReport.{format_version, at}` + `TruncationAuditReport` docstring + live `lab.{gate,preflight,telemetry,incident}` tests; stdlib-only **`py-alfars/tests/oracles/audit_governance_oracle.py`** (`1,029` LOC, 4 families, 6 FIPS golden digests) + CI-gated **`test_audit_core.py`**. |

## Cross-Layer Seam: L3 Depth-0 Governance Leaf (`alfars-audit` ↔ L0/L1/L3/L4)

`alfars-audit` sits at **Depth 0 of Layer 3**: it depends strictly downward on L0 (`alfars-core`, `alfars-contracts`) and clean core L1 `alfars-persistence` (`WalStore`, `CheckpointStore`), carrying **zero L2 dependencies**, **zero `alfars-data` dependencies**, and **zero sibling L3 dependencies**. Sibling L3 crates (`alfars-lab`, `alfars-warehouse`, `alfars-distributed`, `alfars-mine`) and L4 surfaces (`alfars`, `alfars-py`, `alfars-server`) depend downward on `alfars-audit`:

```text
[Sibling L3 Workflows]                                [L4 Surfaces]
  alfars-lab         (scheduler, gates, paper, ops)     alfars         (pure-Rust facade)
  alfars-warehouse   (closure promotion & registry)     alfars-py      (reconcile_plan_fills,
  alfars-distributed (coordination_audit.rs ->                          verify_audit_wal, tasks.rs)
                      AuditPayload::Structured)         alfars-server  (audit-backed inspection)
  alfars-mine        (factor_decision replay/decode)    [alfars-cli: dead alfars-audit dep removed]
           │                                                       │
           │ Signed events, AuditQuery, factor_decision,           │ Pure governance & WAL
           │ verify_artifact_promotion, recon, exchange            │ verification surfaces
           ▼                                                       ▼
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ L3 Depth-0 · alfars-audit (100% Legacy-Free · Zero L2 · Zero Sibling L3 · Zero std::fs) │
│   error · event · wal_log · state · query · engine · factor_decision · recon · exchange │
└───────────────────────────────┬─────────────────────────────┬────────────────────────────┘
                                │                             │
                                ▼                             ▼
               [L1 alfars-persistence (Clean Core)]     [L0a core / L0b contracts]
                 WalStore        (wal_log)                MarketTz · DateRange · Timestamp
                 CheckpointStore (exchange)               Sha256Sink · Bounded JSON Codecs
                 (Zero legacy::research_transfer          PromotionBinding · Fill · FillStatus
                  Zero legacy::lab_compat)                domain_ids::{audit, diag, expr, warehouse}
```

## Implemented Core Topology (Rust 2024 Edition — ADR-017 Complete)

```mermaid
flowchart TB
    subgraph CORE["L3 Depth-0 · alfars-audit (Acyclic 9-Module Rust 2024 DAG · 100% Legacy-Free · #![forbid(unsafe_code)])"]
        err["error (AuditError · Pure Leaf)"]
        ev["event (EventId · SignatureId · SignerHandle · 5 AuditEventKind · 3 AuditPayload · SignedAuditEvent · AuditSink)"]
        wal["wal_log (AuditWalConfig · AuditWalError · AuditWalRecord · AuditWalLog)"]
        st["state (pub(crate) AuditState · RetentionPolicy · RetentionKind · lock_state · UTC covers)"]
        qry["query (AuditQuery · AuditResult · pub(crate) run_query)"]
        eng["engine (AuditEngine [new/with_wal/append/record+verify_artifact_promotion/verify_wal_chain/wal_stats/query/archive] · AuditSinkHandle)"]
        fdec["factor_decision (FactorDecision* · FamilyDecision* · FactorCurrentState · replay_*)"]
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
```

```text
crates/alfars-audit/src/             # Target Rust 2024 Layout (10 src/ files · 0 mod.rs · 0 pub use * · 0 #[path] · 0 legacy/)
├── lib.rs                           # `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet (12/21 — 1st L3 crate!), thin caller-backed root facade, zero L0b ID re-exports
├── error.rs                         # [Pure Leaf · 0 internal deps] `AuditError` (`UnsignedEvent`, `ValidationFailed`, `StorageUnavailable(String)`, `Internal(String)`)
├── event.rs                         # [→ error] `EventId`, `SignatureId`, `SignerHandle`, 5 live `AuditEventKind`, 3 live `AuditPayload` (incl. `Structured`), `SignedAuditEvent`, `AuditSink`
├── wal_log.rs                       # [→ event, L1 WalStore] `AuditWalConfig`, `AuditWalError`, `AuditWalRecord`, `AuditWalLog` (canonical JSON v1, zero `std::fs`)
├── state.rs                         # [→ {error, event, wal_log}] `pub(crate) AuditState` (optional `AuditWalLog`), `RetentionPolicy`, `RetentionKind::Permanent`, `lock_state`, `lock_state_recover`, UTC `covers(period, at)` (DEBT-044 fix)
├── query.rs                         # [→ {event, state}] `AuditQuery` (`all`, `for_period`), `AuditResult` (real `query_at`), `pub(crate) run_query`
├── engine.rs                        # [→ {error, event, state, query, wal_log}] `AuditEngine` (`new`, `with_wal`, `append`, `record_artifact_promotion`, `verify_artifact_promotion`, `verify_wal_chain`, `wal_stats`, `query`, `archive`), `AuditSinkHandle`
├── factor_decision.rs               # [→ error, L0a Sha256Sink, L0b domain_ids] Absorbed from `alfars-warehouse/src/audit.rs` (1,151 LOC): `FactorDecision*`, `FamilyDecision*`, `FactorCurrentState`, `replay_*`
├── recon.rs                         # [→ error, L0b Fill/FillStatus] Absorbed from `alfars-lab/src/{scheduler.rs, records.rs}`: `PlanTargetRef`, `ExpectedFill`, `ExecutionReconcileReport`, `reconcile_plan_fills`
└── exchange.rs                      # [Pure Leaf · 0 internal deps · L1 CheckpointStore + L0a bounded JSON] `EXCHANGE_AUDIT_PREFIX`, `ExchangeKind` (`Publish`, `Pull`, `Approval`), `ExchangeAuditEntry`
crates/alfars-audit/tests/           # Offline external suites wired into Makefile & CI
├── public_api_contract.rs           # New offline external public-API contract suite (Stage 1)
└── wal_audit_durability.rs          # Existing WAL crash-recovery & tamper-detection suite (retained & extended)
```

### Internal Acyclic Dependency Rules

- **Strict Core DAG (`0` cycles)**:
  - `error` and `exchange` have **0 internal dependencies** (pure leaves).
  - `event` → `error`.
  - `wal_log` → `event` (+ clean core L1 `alfars_persistence::wal::WalStore`).
  - `state` → `{error, event, wal_log}`.
  - `query` → `{event, state}`.
  - `engine` → `{error, event, state, query, wal_log}`.
  - `factor_decision` → `error` (+ L0a `Sha256Sink` + L0b `domain_ids`).
  - `recon` → `error` (+ L0b `trading::exec::{Fill, FillStatus}`).
  - **Peer orthogonality**: `exchange ⊥ {error, event, wal_log, state, query, engine, factor_decision, recon}`; `factor_decision ⊥ recon ⊥ {event, wal_log, state, query, engine}`.
- **Zero Legacy Back-Edges & Zero Raw FS**:
  - `alfars-audit` contains **no `legacy/` module**, imports **zero `alfars_persistence::legacy::*`**, imports **zero `alfars_contracts::domain_ids::distributed::*`**, performs **zero `std::fs`** calls, and forbids `unsafe` crate-wide (`#![forbid(unsafe_code)]`).

### Core Module Boundaries & Visibility

| Module | Owns (Target — ADR-017) | Strictly Forbidden |
|---|---|---|
| **`error`** | `AuditError` (`UnsignedEvent`, `ValidationFailed`, `StorageUnavailable(String)`, `Internal(String)`) | Dead `QueryDegraded` variant, internal back-edges, L1/L2 error leaking |
| **`event`** | `EventId`, `SignatureId`, `SignerHandle`, `5` live `AuditEventKind`, `3` live `AuditPayload` (`Other`, `ArtifactPromotion`, `Structured`), `SignedAuditEvent`, `AuditSink` | `ResearchCoordinationAudit*` (moves to `alfars-distributed`), `11` dead event kinds, `8` dead payload variants, `DataChangeDecl` |
| **`wal_log`** | `AuditWalConfig`, `AuditWalError`, `AuditWalRecord`, `AuditWalLog` (canonical JSON v1 envelopes over L1 `WalStore`) | Direct `std::fs`, custom binary framing, 0-caller bloat methods |
| **`state`** | `pub(crate) AuditState` (optional attached `AuditWalLog`), `RetentionPolicy`, `RetentionKind::Permanent`, `lock_state`, `lock_state_recover`, UTC `covers(period, at)` (`MarketTz::Utc`) | Publicly exposed `AuditState` fields, microsecond-vs-day comparison (`DEBT-044`), silent poison discard, `RetentionKind::{Ttl, Regulatory}` |
| **`query`** | `AuditQuery` (`all`, `for_period`), `AuditResult` (real `query_at`), `pub(crate) run_query` | Hardcoded `Timestamp(0)` `query_at`, dead `ConsumerProgress`, `super::` back-edges into `lib.rs` |
| **`engine`** | `AuditEngine` (`new`, `with_wal`, `append`, `record_artifact_promotion`, `verify_artifact_promotion`, `verify_wal_chain`, `wal_stats`, `query`, `archive`), `AuditSinkHandle` | `pub state` field, `7` dead B5 `register_*`/`open_recon`/`close_recon`/`record_ritual`/`record_decision_fact` methods, warehouse mutations |
| **`factor_decision`** | `FactorDecision*`, `FamilyDecision*`, `FactorCurrentState`, `replay_factor_decisions`, `replay_family_decisions` via L0a `Sha256Sink` | Direct `sha2`, warehouse storage/pagination, L2 metric recomputation |
| **`recon`** | `PlanTargetRef`, `ExpectedFill`, `ExecutionReconcileReport`, `reconcile_plan_fills` using L0b `Fill`/`FillStatus` | `alfars-executor` / L2 deps, dead `ReconLedgerEntry` stub, `LabError`/JSON artifact framing (stays in `alfars-lab`) |
| **`exchange`** | `EXCHANGE_AUDIT_PREFIX`, `ExchangeKind` (`Publish`, `Pull`, `Approval`), `ExchangeAuditEntry` (`approval_evidence_ok`, `record`) over clean core `CheckpointStore` + L0a bounded codecs | `alfars_persistence::legacy::lab_compat`, raw `serde_json`, dead `ExchangeKind::Finalize` |

## Double L1 Persistence Legacy Exit & Dependency Profile

### Double Legacy Exit (`tools/policy.toml [architecture.legacy_quarantine]`)

| # | Baseline Consumed Allowlist (`9f8f3e7`) | Baseline Role in `alfars-audit` | ADR-017 Stage-1 Action | Workspace Outcome |
|---|---|---|---|---|
| **1** | `alfars_persistence::legacy::research_transfer` | `ResearchCoordinatorAuthorityId` inside `ResearchCoordinationAudit` (`src/event.rs`, `125` LOC; sole caller `alfars-distributed/src/research.rs`) | Move `ResearchCoordinationAudit`, `ResearchCoordinationAuditKind`, and `replay_research_coordination` to `crates/alfars-distributed/src/coordination_audit.rs`; record canonical JSON via `AuditPayload::Structured`; drop `domain_ids::distributed::*` imports | **Exited** (`3 → 2` crates: `alfars-distributed`, `alfars-warehouse`); `alfars-audit` drops all distributed-cluster coupling |
| **2** | `alfars_persistence::legacy::lab_compat` | `exchange::AUDIT_PREFIX` (`"lab.exchange.audit."`) in `src/exchange.rs` | Define `pub const EXCHANGE_AUDIT_PREFIX: &str = "lab.exchange.audit.";` in `alfars_audit::exchange`; switch to L0a bounded codecs over clean core `CheckpointStore`; delete unused `AUDIT_PREFIX` from `alfars-persistence/src/legacy/lab_compat.rs` | **Exited** (`2 → 1` crate: `alfars-lab`); `alfars-audit` consumes **`0` legacy allowlists** workspace-wide |

### Dependency Profile (Pre-ADR-017 Baseline vs. Target ADR-017)

| Dependency Group | Pre-ADR-017 Baseline (`9f8f3e7`) | Target State (ADR-017 Stages 1–3) |
|---|---|---|
| **Kept Production Dependencies (`4`)** | `alfars-core`, `alfars-contracts`, `alfars-persistence`, `serde` | **`4` prod deps** (`alfars-persistence` clean core only — zero `legacy::*`) |
| **Eliminated Production Dependencies (`4`)** | `chrono` (`0` uses), `uuid` (`0` uses), `sha2` (`0` uses), `serde_json` (`exchange.rs` only) | **All `4` removed** (`sha2` replaced by L0a `Sha256Sink` for absorbed `factor_decision`; `serde_json` replaced by L0a bounded codecs in `exchange.rs`) |
| **Dev Dependencies (`1`)** | `tempfile` | `tempfile` (durable WAL tests) |
| **Downstream Manifest Cleanup** | `crates/alfars-cli/Cargo.toml` declares unused `alfars-audit`; `crates/alfars-mine/Cargo.toml` declares `alfars-audit` without direct imports | Dead `alfars-audit` removed from `crates/alfars-cli/Cargo.toml`; `crates/alfars-mine` becomes an active direct caller of `alfars_audit::factor_decision` in Stage 2 |

## Cross-Workspace Absorption Boundaries (`Replace-Don't-Append`)

| Disposition | Capability | Source / Owning Location | Target Action |
|---|---|---|---|
| **Absorb Now (#1)** | Hash-chained factor & family decision ledger (`1,151` LOC) | `crates/alfars-warehouse/src/audit.rs` | Move to `alfars-audit::factor_decision` (using L0a `Sha256Sink`, zero `sha2`), delete `alfars-warehouse/src/audit.rs`, update `alfars-warehouse`/`alfars-lab`/`alfars-mine` callers (Stage 2) |
| **Absorb Now (#2)** | Signed artifact-promotion audit verification (`56` LOC) | `crates/alfars-warehouse/src/promotion.rs:52–107` (`verify_audit_binding`) | Move to `AuditEngine::verify_artifact_promotion`; delegate `promotion.rs` to it (Stage 2) |
| **Absorb Now (#3)** | Post-trade plan-vs-fills gross reconciliation (`~123` LOC) | `crates/alfars-lab/src/{scheduler.rs:4777–4879, records.rs:2976–2995}` | Move to `alfars-audit::recon` using L0b `Fill`/`FillStatus` (zero L2 dep); slim `alfars-lab::scheduler::run_reconcile` to thin JSON wrapper (Stage 2) |
| **Reserved (Future L3 ADRs)** | `trial_ledger.rs` (calls L2 `alfars-diag`/`alfars-risk`); `PpAcceptance`/`enter_prod`/`publish`/`approve`/`deploy_package` (`AlfarsLab` session); `package.rs` (`OperatorRegistry`/legacy); `replay_w3_decision_history` (warehouse pagination) | `alfars-lab`, `alfars-warehouse` | Deferred to sibling L3 ADRs to preserve `alfars-audit`'s zero-L2 / zero-sibling-L3 Depth-0 boundary |
| **Rejected (Wrong Layer / Violates "Never Decides")** | L0b `alfars-contracts::governance/*`; `alfars-warehouse::{promote_closure, admit_promoted_closure, retention, WarehouseOrphanAuditSession, OutOfSampleLedgerEntry}`; `alfars-lab::{gates, pipeline::audit_truncation, release, ops}`; `alfars-distributed::DistributedResearchJournal`; `alfars-executor` in-sim invariants; `alfars-data::Q1PanelAudit`; `alfars-mine` admission checks; L1 `alfars-persistence::wal::WalStore` | Respective owning crates | Permanently outside `alfars-audit` |

## Staged Vertical Implementation Record (Stages 1–3 Complete)

Full rationale and verified exit gates live in [ADR-017](../../../decisions/ADR-017-l3-governance-audit-plane-decomposition.md#staged-vertical-implementation-stages-13-complete):

1. **Stage 1 (Complete — Core Cleanup, Double Legacy Exit, SCC Dissolution & 12th Strict Lint Ratchet)**: Direct-deleted all `9` dead/retired modules + zero-caller shells (replacing discarded `scheduler.rs:7093` `generate_report` with period-filtered `audit.query`); relocated `ResearchCoordinationAudit*` to `alfars-distributed/src/coordination_audit.rs` over `AuditPayload::Structured`; switched `exchange.rs` to module-private `EXCHANGE_AUDIT_PREFIX` + L0a bounded codecs over clean core `CheckpointStore` and deleted `AUDIT_PREFIX` from `alfars-persistence::legacy::lab_compat`; exited BOTH `alfars_persistence::legacy::{research_transfer, lab_compat}` allowlists; migrated `10` downstream L0b ID import sites to `alfars_contracts::domain_ids::audit`; shrank `Cargo.toml` to `4 prod / 1 dev` deps and dropped dead `alfars-audit` from `alfars-cli`; dissolved the 5-node SCC into acyclic core modules with `pub(crate) AuditState`; fixed `DEBT-044` UTC `covers()`, `AuditResult::query_at`, and `lock_state_recover`; locked `alfars-audit` as **12th / 21** 7/7 `[strict_lint_ratchet]` crate (**1st L3 crate**); added `tests/public_api_contract.rs`.
2. **Stage 2 (Complete — Vertical Cross-Workspace Absorption)**: Vertically absorbed `factor_decision` (`alfars-warehouse/src/audit.rs` deleted; bit-identical `Sha256Sink` digests across 6 FIPS golden vectors; `alfars-mine`/`alfars-warehouse`/`alfars-lab`/`alfars-py` migrated), $O(1)$ `AuditEngine::verify_artifact_promotion` (`promotion.rs::verify_audit_binding` deleted and delegated), and `recon` (`alfars-lab::scheduler::run_reconcile` slimmed to thin JSON wrapper), deleting `-1,298` net upstream LOC (`-968` prod / `-330` test).
3. **Stage 3 (Complete — Wired WAL Engine, Python Surface, Stdlib-Only Oracle & Living Docs)**: Wired `AuditEngine::{with_wal, verify_wal_chain, wal_stats}` + `AuditWalLog::open_and_replay` + write-ahead `AuditState::append_inner` (closing the ADR-009 Stage 3b handoff gap; 6 durability tests); exposed 3-place synced `alfars.reconcile_plan_fills` and `alfars.verify_audit_wal`; repaired all `14` `crates/alfars-py/src/tasks.rs` governance/ops classes + `ExecutionReconcileReport.{format_version, at}` + `TruncationAuditReport` docstring + live `lab.{gate,preflight,telemetry,incident}` tests; delivered stdlib-only `py-alfars/tests/oracles/audit_governance_oracle.py` + CI-gated `py-alfars/tests/test_audit_core.py`; synchronized all living developer architecture docs.

## Architectural Invariants

- **Strict Acyclic 9-Module 100% Legacy-Free Rust 2024 Core DAG**: `error` & `exchange` pure leaves; `event` → `error`; `wal_log` → `event`; `state` → `{error, event, wal_log}`; `query` → `{event, state}`; `engine` → `{error, event, state, query, wal_log}`; `factor_decision` → `error`; `recon` → `error`; `0` cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` `std::fs`, `0` `alfars_audit::legacy`, `0` L2 deps, `0` sibling L3 deps, `0` `alfars-data` deps.
- **Double L1 Legacy Exit & `4 prod / 1 dev` Manifest**: Zero references to `alfars_persistence::legacy::{research_transfer, lab_compat}`; only `alfars-core`, `alfars-contracts`, clean core `alfars-persistence`, and `serde` in production (`tempfile` in dev); zero redundant L0b ID re-exports.
- **Append-Only Encapsulation, Wired WAL & Temporal Correctness**: `AuditState` is `pub(crate)`; `AuditEngine::with_wal` persists signed events via L1 `WalStore`; `covers(period, at)` uses `at.date_in(MarketTz::Utc)` (`DEBT-044` closed); `AuditResult::query_at` reports real clock timestamps; `lock_state_recover` propagates lock poisoning explicitly.
- **"Never Decides" & Single Governance Audit Authority**: Records, verifies, replays, and reconciles facts only — never evaluates operational gates or mutates warehouse registries; sole workspace owner of `factor_decision`, `verify_artifact_promotion`, `recon`, `exchange` audit validation, and signed `AuditEngine` / `AuditWalLog` trails.
- **Panic-Safe `#![forbid(unsafe_code)]`, 12th 7/7 Strict Lint Ratchet, Synchronized Python Surface & Pure-Python Oracle**: Locked as **12th / 21** `[strict_lint_ratchet]` crate (**1st L3 crate**), offline Rust `--lib` / `public_api_contract` / `wal_audit_durability` CI coverage, 3-place synced `alfars.reconcile_plan_fills` & `alfars.verify_audit_wal`, repaired `tasks.rs` bindings, and pure-Python `audit_governance_oracle.py` + `test_audit_core.py`.
