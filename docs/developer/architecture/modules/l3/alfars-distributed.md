# `alfars-distributed` Architecture

> Layer: **L3 Business / Distributed Coordination & Worker Runtime Plane (`alfars-distributed`, Depth-3 L3 Crate · Fifth & Final Decomposed L3 Crate · Zero `legacy/` Module)** · Governing ADR: [ADR-021](../../../decisions/ADR-021-l3-distributed-coordination-decomposition.md) (**Implemented — Stages 1a–3 Complete · 16th / 21 7/7 `[strict_lint_ratchet]` Crate — 100% L3 Complete [5/5]**)
> Scope: **Implemented living architecture & boundaries (ADR-021 Stages 1a–3 Complete)** contrasted against the verified pre-ADR-021 baseline (`3259f00`). Detailed behavioral contracts live in [`specifications/l3/alfars-distributed/`](../../../specifications/l3/alfars-distributed/coordination-transfer-and-audit.md) and cryptographic/protocol/oracle algorithms live in [`algorithms/l3/alfars-distributed/`](../../../algorithms/l3/alfars-distributed/protocol-fencing-http-and-oracle.md).

## Purpose & Responsibility Boundaries

- **Owns (Implemented — ADR-021)**:
  - **Single-authority distributed research coordination, worker registration & fencing, content-addressed mining snapshot & wave progression, bounded HTTP/1.1 control-plane serving, headless worker execution, thin CAS transfer staging over clean L1 `BlobStore`, and fail-closed coordination audit replay** at **L3 Depth 3**:
    - **Pure coordination leaves (`error`, `coordination_audit`)**: Zero-cycle foundation owning distributed error mapping helpers (`error`) and the versioned `RESEARCH_COORDINATION_AUDIT_SCHEMA` / `ResearchCoordinationAudit` / `replay_research_coordination` deterministic validator (`coordination_audit`, importing `ResearchCoordinatorAuthorityId` directly from L0b `alfars-contracts::domain_ids::distributed`).
    - **Canonical protocol contracts, config & thin CAS transfer (`types`, `config`, `transfer`)**: Canonical wave/task/worker/lease/checkpoint/receipt DTOs with exhaustive wire-consistent `snake_case` `as_str()` enum codecs and `MiningWaveSpec::from_raw_ids` (`types`); `O_NOFOLLOW` bounded TOML launch/worker config parsing paired with a strict zero-`reqwest` `http://` URL parser (`config`); and a thin `ResearchTransferStore` + `ResearchCoordinatorAuthorityBinding` delegating all physical CAS staging, streaming SHA-256 verification, `NOREPLACE` publication, and quotas directly to clean core L1 [`alfars-persistence`](../l1/alfars-persistence.md) `BlobStore` (`transfer`).
    - **Authority persistence & portable task execution (`authority`, `task_exec`)**: Single-authority coordinator lock/generation binding, atomic journal commit ordering paired safely with `append_research_audit`, and constant-time bearer credential verification over L1 `SecretBytes` (`authority`); plus `PortableMiningPhase` extraction, local worker task execution/checkpointing, and deterministic result verification over L3 [`alfars-mine`](alfars-mine.md) (`task_exec`).
    - **Coordinator state machine (`coordinator` + `coordinator/{lifecycle, snapshot, wave, sessions}`)**: Thin `DistributedResearchCoordinator` facade decomposing authority/listener lifecycle (`lifecycle`), content-addressed PIT mining snapshot materialization (`snapshot`), mining wave creation/progression/admission (`wave`), and worker registration/lease/renew/checkpoint/commit/drain state transitions (`sessions`).
    - **Hardened HTTP/1.1 transport, synchronous runtime & worker loop (`http`, `runtime`, `worker`)**: Lock-free blob streaming, cumulative Slowloris deadlines, incremental $O(N)$ header parsing, bounded `250ms` `503` saturation handling, `Connection: close`, and tracked joinable `CoordinatorServerHandle` (`http`); synchronous `run_research_coordinator_until` and `open_distributed_coordinator_from_toml` with zero `tokio` (`runtime`); and bounded worker HTTP client, `lease.renew_after` scheduling with transient retry, runtime architecture/platform reporting, Linux `/proc/self/exe` identity, and joined renewal threads (`worker`).
- **Single-Authority Coordination Principle**:
  - `alfars-distributed` enforces monotonic `coordinator_generation` and per-lease `fencing_epoch` authority across multi-node research discovery while keeping **all network I/O outside global mutexes**, **all physical persistence and secret zeroization inside clean L1 `alfars-persistence`**, and **all OS signal loops inside L4 `alfars-cli`**.
- **Does NOT Own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Multi-node benchmark harnesses (`golden4_*`) or zero-caller facades (`DistributedLab`)** → permanently deleted (`~13,340` LOC); `#[cfg(test)]` builds must never alter serialized persistent journal schemas.
  - **OS filesystem security (`O_NOFOLLOW`, `0o600`, Windows permissions), `winsafe`, `zeroize` / `SecretBytes`, atomic writes, file locks & physical CAS `BlobStore`** → owned strictly by 100% legacy-free L1 [`alfars-persistence`](../l1/alfars-persistence.md) (direct `winsafe`, `zeroize`, and `alfars_persistence::legacy::*` are permanently eliminated).
  - **SHA-256 primitives & canonical distributed SHA-256 domain IDs** → owned strictly by L0a [`alfars-core`](../l0/README.md) (`Sha256Sink`) and L0b [`alfars-contracts`](../l0/README.md) (`domain_ids::distributed`, hosting all `9` distributed IDs including `ResearchCoordinatorAuthorityId` and `ResearchCoordinatorJournalId`; direct `sha2` is forbidden).
  - **Expression AST/DAG evaluation, scalar/panel math, ML modeling, optimization, execution & ex-post statistics** → owned strictly by L2 [`alfars-expr`](../l2/alfars-expr.md) through [`alfars-diag`](../l2/alfars-diag.md) (`alfars-distributed` carries **zero direct L2 dependencies** once `alfars-expr` is dropped).
  - **GP expression evolution & checked grammar admission** → owned strictly by Depth-0 L3 [`alfars-mine`](alfars-mine.md).
  - **Immutable audit log verification & WAL storage** → owned strictly by Depth-0 L3 [`alfars-audit`](alfars-audit.md).
  - **Passive artifact registry & promotion** → owned strictly by Depth-1 L3 [`alfars-warehouse`](alfars-warehouse.md).
  - **Research session PIT lifecycle, declarative pipelines & legacy factor-warehouse helpers** → owned strictly by Depth-2 L3 [`alfars-lab`](alfars-lab.md).
  - **Process OS signal runtimes (`tokio::signal`), CLI argument parsing, Axum serving & PyO3 bindings** → owned strictly by L4 `alfars-cli`, `alfars-server`, and `alfars-py` (`tokio`, `reqwest`, `pyo3`, and `axum` are permanently forbidden in `alfars-distributed`).

## Pre-ADR-021 Baseline (`3259f00`) vs. Implemented Architecture (ADR-021 Stages 1a–3 Complete)

> **Status**: `ADR-021` is **Accepted / Implemented (Stages 1a–3 Complete)**. The left column records the verified baseline (`crates/alfars-distributed` at commit `3259f00`); the right column records the verified implemented state across Stages `1a → 1b → 2 → 3`.

| Dimension | Pre-ADR-021 Baseline (Verified, `3259f00`) | Implemented Architecture (ADR-021 Stages 1a–3 Complete) |
|---|---|---|
| **Crate Footprint & Dead Surface** | `10` `.rs` files (`9` `src/` + `1` `tests/coordination_audit_replay.rs`) = **`22,911` Rust LOC** (`14,076` pure-prod + `798` embedded `#[cfg(test)]` hooks + `8,037` test); `3` monoliths (`research.rs` `8,142`, `golden4_worker.rs` `4,165`, `golden4_operator.rs` `3,609`) + `golden4_tests.rs` (`4,412`); **`~13,340` LOC** zero-caller `golden4_*` (`12,186`) + embedded hooks (`758`, incl. test-only `Journal.performance_abandons`) + `DistributedLab` (`396`). | **Balanced acyclic `16`-file `src/` Rust 2024 layout** (`8,790 prod / 3,109 test = 11,899` LOC; max prod `http.rs` `1,367` LOC; `0` single-file dirs, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` cycles, `0` `legacy/`) + **`2` integration suites** (`886` LOC: `coordination_audit_replay.rs` `1`, `public_api_contract.rs` `6`); **`-15,322` net Rust LOC** deleted in Stage 1a across 5 crates. |
| **L1 Domino Deletion & Legacy Quarantine** | **Sole remaining workspace consumer** of `alfars_persistence::legacy::{research_transfer, worker_protocol}` (`2,605` LOC, `24` locked types, Windows `rand`, `2` dead `PersistenceError` variants, `37` widened Windows items); consumes **`9 / 28`** workspace `[architecture.legacy_quarantine]` allowlists. | **Historic L1 Domino Deletion**: `crates/alfars-persistence/src/legacy/` **100% deleted (`-2,679` LOC total in `alfars-persistence`)** → **`alfars-persistence` is 1st 100% legacy-free L1 crate** (`28 → 26` workspace allowlists, `10 → 9` `legacy_forbid_inherent_impls` blocks); `alfars-distributed` exited **`5 / 9`** allowlists (retaining only `4` active bridges) with **`0` `alfars_distributed::legacy` module**. |
| **Cargo Dependency Profile** | **`18` prod (`17` cross-platform + `1` Windows `winsafe`) / `3` dev**; sole remaining non-L1 consumer of `heavy_deps.{winsafe, zeroize}`; pulls `reqwest` (`2` URL parses), `tokio` (`18` signal lines), `sha2`, `rand`, `alfars-expr` (`5` legacy lines), dev `alfars-lab[test-support]` (`1` call). | **`11` prod (all cross-platform, zero L2 deps) / `2` dev** (`-7` prod / `-1` dev); `winsafe`, `zeroize`, `reqwest`, `tokio`, `sha2`, `rand`, `alfars-expr`, and dev `alfars-lab[test-support]` dropped; **`heavy_deps.winsafe = ["alfars-persistence"]` (`2 → 1`)** & **`heavy_deps.zeroize = ["alfars-persistence"]` (`2 → 1`)**. |
| **Concurrency, HTTP Security, Auth & Raw-FS Hygiene** | **`10` audited defects**: global mutex held across `PUT /v1/blobs` & `POST` writes, Slowloris 1-byte/$O(N^2)$ scan, detached threads, non-constant-time auth + control bytes + un-zeroized `String`, HTTP framing/saturation/`EINTR` bugs, unbounded TOML/blob reads, worker renewal/arch/URL hazards, journal/audit ordering, direct `zeroize`/`winsafe`, and `38` `--lib` compile errors. | All **`10/10` defects closed** with deterministic stress & regression tests: 4-phase lock-free `PUT /v1/blobs` & lock-free `POST` writes, cumulative Slowloris deadline + $O(N)$ header scan + RFC 7230 §6.6 graceful error close, `CoordinatorServerHandle` + RAII `ActiveTaskPool`, constant-time `CredentialRoster` + `SecretBytes` auth, hardened HTTP/1.1 framing + `250ms` `503` + `EINTR` retry, `O_NOFOLLOW` bounded TOML & `.take(expected + 1)` reads, `min(renew_after, lease_ttl/2)` + 3-attempt retry, and CoW `commit_journal_and_audits` rollback. |
| **Lint Ratchet, CI, L4 Surfaces & Oracle** | `24` pure-prod `.expect()`, `2` `unused_self`, `2` bare `#[allow]`, `1` prod `assert!`, `20` `unreachable_pub`; NOT in `[strict_lint_ratchet]` (sole unlocked L3 crate); `--lib` & `tests/` omitted from CI; duplicated lifecycle/config/ID/codec code + live bugs in `alfars-py` (`terminal_error` snake_case, hardcoded `"x86_64"`/`"cpu"`, GIL `.join()`, missing `Drop`, `test_distributed_mining.py:22` `parents[1]`); `0` coordination oracle. | `#![forbid(unsafe_code)]` + **`16th / 21` 7/7 `[strict_lint_ratchet]` crate (5/5 L3 — 100% L3 Complete!)**; offline `--lib` (`42 passed / 10 ignored`) & `--test '*'` (`7/7`) wired in `Makefile` & CI; Stage-2 absorbed `CoordinatorServerHandle`, `open_distributed_coordinator_from_toml`, `MiningWaveSpec::from_raw_ids`, exhaustive `as_str()` codecs (`alfars-py` `-3` prod LOC) & `tokio::signal` ejected to hardened `alfars-cli`; repaired `alfars-py` (`py.detach`, `Drop`, `.pyi` `Literal`, docstrings, 3-place synced `alfars.replay_coordination_audit`) & `test_distributed_mining.py:22`; stdlib-only `distributed_coordination_oracle.py` (`2,100` LOC, `5` families) + CI-gated `test_distributed_core.py` (`1,356` LOC, `9` tests, **`29th`** CI suite). |

## Cross-Layer Seam: L3 Depth-3 Distributed Coordination Plane (`alfars-distributed` ↔ L0/L1/L3/L4)

`alfars-distributed` sits at **Depth 3 of Layer 3**: it orchestrates lower-depth L3 crates (`alfars-lab` [D2], `alfars-warehouse` [D1], `alfars-audit` [D0], `alfars-mine` [D0]) and L1 planes (`alfars-data`, clean 100% legacy-free `alfars-persistence`) with **zero direct L2 dependencies**, while L4 surfaces (`alfars`, `alfars-py`, `alfars-cli`) depend downward on `alfars-distributed`:

```text
[L4 Consumers]
  alfars      (pure-Rust facade re-exporting `alfars_distributed as distributed`)
  alfars-py   (thin PyO3 facade: `ClusterNS`, `CoordinatorServerHandle` + `py.detach`,
               `open_distributed_coordinator_from_toml`, `MiningWaveSpec::from_raw_ids`,
               exhaustive `as_str()` codecs, 3-place synced `alfars.replay_coordination_audit`)
  alfars-cli  (hardened `alfars-coordinator` & `alfars-worker` binaries owning OS `tokio::signal`
               loops over synchronous `run_research_coordinator_until` & `run_research_worker`)
                                           │
                                           ▼
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│ L3 Depth-3 · alfars-distributed (Acyclic 16-File Rust 2024 DAG · Zero legacy/ Module ·  │
│ Zero Direct L2 Deps · Zero winsafe/zeroize/tokio/reqwest/sha2/rand · #![forbid(unsafe)]) │
│   Depth 0: error · coordination_audit                                                   │
│   Depth 1: types · config · transfer                                                    │
│   Depth 2: authority · task_exec                                                        │
│   Depth 3: coordinator + coordinator/{lifecycle, snapshot, wave, sessions}              │
│   Depth 4: http (CoordinatorServerHandle) · runtime · worker                            │
└──────────────────────────┬──────────────────────────────┬───────────────────────────────┘
                           │                              │
                           ▼                              ▼
           [Lower-Depth L3 Siblings]                [L1 Clean Core Planes]
             alfars-lab       (D2 · session &         alfars-persistence (100% Legacy-Free!
                               3 active bridges)        BlobStore · SecretBytes · Atomic/Locks)
             alfars-warehouse (D1 · artifact reg)     alfars-data        (core + 1 active bridge)
             alfars-mine      (D0 · GP/distributed)
             alfars-audit     (D0 · audit engine)
                           │                              │
                           └──────────────┬───────────────┘
                                          ▼
                       [L0a alfars-core / L0b alfars-contracts]
                         Sha256Sink · Canonical JSON · Time/Clock
                         All 9 Distributed SHA-256 Domain IDs & Error Codes
```

## Implemented Core Topology (Rust 2024 Edition — ADR-021)

```mermaid
flowchart TB
    subgraph DIST["L3 Depth-3 · alfars-distributed (Acyclic 16-File Rust 2024 DAG · Zero legacy/ · Zero L2 Deps · #![forbid(unsafe_code)])"]
        d0_err["Depth 0 · error.rs (Error Constructors & Mapping · Pure Leaf)"]
        d0_aud["Depth 0 · coordination_audit.rs (Audit Schema & Fail-Closed Replay · Pure Leaf)"]

        d1_typ["Depth 1 · types.rs (Wave/Task/Worker/Lease DTOs · from_raw_ids · as_str Codecs)"]
        d1_cfg["Depth 1 · config.rs (O_NOFOLLOW Bounded TOML · Strict http:// URL Parser)"]
        d1_xfr["Depth 1 · transfer.rs (Thin ResearchTransferStore over L1 BlobStore · AuthorityBinding)"]

        d2_ath["Depth 2 · authority.rs (Generation Binding · Atomic Journal · Constant-Time SecretBytes)"]
        d2_tsk["Depth 2 · task_exec.rs (PortableMiningPhase Extraction · Task Execution & Verification)"]

        d3_crd["Depth 3 · coordinator.rs (DistributedResearchCoordinator Facade)"]
        d3_lif["Depth 3 · coordinator/lifecycle.rs (Start/Stop · Listener · Endpoint)"]
        d3_snp["Depth 3 · coordinator/snapshot.rs (PIT Snapshot Materialization)"]
        d3_wav["Depth 3 · coordinator/wave.rs (Wave Creation · Progression · Admission)"]
        d3_ses["Depth 3 · coordinator/sessions.rs (Register · Lease · Renew · Checkpoint · Commit · Drain)"]

        d4_htp["Depth 4 · http.rs (Hardened HTTP/1.1 · CoordinatorServerHandle · Lock-Free Blob I/O)"]
        d4_run["Depth 4 · runtime.rs (Synchronous run_research_coordinator_until · open_from_toml)"]
        d4_wrk["Depth 4 · worker.rs (Bounded Client · lease.renew_after + Retry · Joined Renewal)"]

        d1_typ --> d0_err
        d1_cfg --> d0_err
        d1_cfg --> d1_typ
        d1_xfr --> d0_err

        d2_ath --> d0_err
        d2_ath --> d1_typ
        d2_ath --> d1_cfg
        d2_ath --> d1_xfr
        d2_tsk --> d0_err
        d2_tsk --> d1_typ
        d2_tsk --> d1_xfr

        d3_lif --> d2_ath
        d3_snp --> d2_ath
        d3_snp --> d2_tsk
        d3_wav --> d2_ath
        d3_wav --> d2_tsk
        d3_ses --> d2_ath
        d3_ses --> d2_tsk
        d3_crd --> d0_aud
        d3_crd --> d3_lif
        d3_crd --> d3_snp
        d3_crd --> d3_wav
        d3_crd --> d3_ses

        d4_htp --> d0_err
        d4_htp --> d1_typ
        d4_htp --> d1_xfr
        d4_htp --> d3_crd

        d4_run --> d0_err
        d4_run --> d1_typ
        d4_run --> d1_cfg
        d4_run --> d3_crd
        d4_run --> d4_htp

        d4_wrk --> d0_err
        d4_wrk --> d1_typ
        d4_wrk --> d1_cfg
        d4_wrk --> d1_xfr
        d4_wrk --> d2_tsk
    end
```

```text
crates/alfars-distributed/src/       # Balanced Acyclic Rust 2024 Layout (16 files · 8,790 prod / 3,109 test = 11,899 LOC · max prod http.rs 1,367 LOC · 0 single-file dirs · 0 mod.rs · 0 pub use * · 0 #[path] · 0 cycles · 0 legacy/)
├── lib.rs                           # `#![forbid(unsafe_code)]`, 7/7 `[strict_lint_ratchet]` (16th / 21), explicit public re-exports only
├── error.rs                         # [Depth 0 Leaf] Distributed error constructors & `PersistenceError` / `LabError` mapping helpers
├── coordination_audit.rs            # [Depth 0 Leaf] `RESEARCH_COORDINATION_AUDIT_SCHEMA`, `ResearchCoordinationAudit`, `replay_research_coordination` (uses L0b `ResearchCoordinatorAuthorityId`)
├── types.rs                         # [Depth 1] Wave/task/worker/lease/checkpoint/receipt DTOs, `MiningWaveSpec::from_raw_ids`, exhaustive `as_str()` enum codecs
├── config.rs                        # [Depth 1] `O_NOFOLLOW` bounded TOML launch/worker config loaders, strict zero-`reqwest` `http://` URL parser & validation
├── transfer.rs                      # [Depth 1] Thin `ResearchTransferStore` over clean L1 `BlobStore` + `ResearchCoordinatorAuthorityBinding` (replaces `alfars_persistence::legacy::research_transfer`)
├── authority.rs                     # [Depth 2] Authority lock/generation binding, atomic journal persistence ordered safely with `append_research_audit`, constant-time `SecretBytes` auth
├── task_exec.rs                     # [Depth 2] `PortableMiningPhase` adapter over `alfars-mine`, local worker execution/checkpointing & deterministic result validation
├── coordinator.rs                   # [Depth 3] `DistributedResearchCoordinator` facade & shared state invariants (no unnameable `pub` fields)
├── coordinator/                     # 4 cohesive subfiles (0 single-file dirs)
│   ├── lifecycle.rs                 # Authority open/start/stop, listener binding & endpoint resolution
│   ├── snapshot.rs                  # Content-addressed PIT mining snapshot materialization & blob publication
│   ├── wave.rs                      # Mining wave creation, discovery closure, admission & completion/abort transitions
│   └── sessions.rs                  # Worker registration, compatibility policy, task lease, renew, checkpoint, commit & drain
├── http.rs                          # [Depth 4] Hardened HTTP/1.1 server, `CoordinatorServerHandle` (tracked joinable workers), lock-free blob streaming, Slowloris deadline, $O(N)$ scan, `250ms` `503`
├── runtime.rs                       # [Depth 4] Synchronous `run_research_coordinator_until` & `open_distributed_coordinator_from_toml` (zero `tokio`)
└── worker.rs                        # [Depth 4] Hardened worker HTTP client, `lease.renew_after` + transient retry, runtime arch/platform, Linux `/proc/self/exe`, bounded `.take(expected + 1)` reads, joined renewal
crates/alfars-distributed/tests/     # Offline external integration suites wired into Makefile & CI
├── coordination_audit_replay.rs     # Fail-closed structured audit replay & tamper-rejection contract suite
└── public_api_contract.rs           # External crate-root public surface, enum codec, URL/config & concurrency contract suite (Stage 1b)
```

### Internal Acyclic Dependency Rules

- **Strict 5-Depth Acyclic Module DAG (`0` cycles across all `16` files)**:
  - **Depth 0 (Pure Leaves)**: `error.rs` and `coordination_audit.rs` have **`0` crate-internal imports** (`coordination_audit.rs` imports `ResearchCoordinatorAuthorityId` directly from L0b `alfars-contracts::domain_ids::distributed`).
  - **Depth 1**: `types.rs` → `{error}`; `config.rs` → `{error, types}`; `transfer.rs` → `{error}`.
  - **Depth 2**: `authority.rs` → `{error, types, config, transfer}`; `task_exec.rs` → `{error, types, transfer}`.
  - **Depth 3**: `coordinator.rs` + `coordinator/{lifecycle, snapshot, wave, sessions}.rs` → `{error, coordination_audit, types, config, transfer, authority, task_exec}`.
  - **Depth 4**: `http.rs` → `{error, types, transfer, coordinator}`; `runtime.rs` → `{error, types, config, coordinator, http}`; `worker.rs` → `{error, types, config, transfer, task_exec}`.
- **Peer Isolation Rules**:
  - `http.rs ⊥ worker.rs` (neither imports the other; shared framing constants/types live in `types.rs` / `error.rs`).
  - `authority.rs ⊥ task_exec.rs` (task execution never mutates coordinator authority journals directly).
  - `runtime.rs` never imports `worker.rs`, and `worker.rs` never imports `coordinator.rs` or `http.rs`.

### Module Boundaries

| Module / Depth | Owns (Target — ADR-021) | Strictly Forbidden |
|---|---|---|
| **Depth 0 (`error`, `coordination_audit`)** | Distributed error helpers, `RESEARCH_COORDINATION_AUDIT_SCHEMA`, `ResearchCoordinationAudit`, deterministic fail-closed `replay_research_coordination` | Any crate-internal import, `alfars_persistence::legacy::*`, mutable state, disk or network I/O |
| **Depth 1 (`types`, `config`, `transfer`)** | Canonical DTOs, `MiningWaveSpec::from_raw_ids`, exhaustive `as_str()` codecs, `O_NOFOLLOW` bounded TOML loaders, strict `http://` URL parser, thin `ResearchTransferStore` over clean L1 `BlobStore` + `ResearchCoordinatorAuthorityBinding` | `reqwest`, `sha2`, `alfars-expr`, `alfars_persistence::legacy::*`, raw unbounded `std::fs::read_to_string`, un-zeroized secrets |
| **Depth 2 (`authority`, `task_exec`)** | Authority generation binding, atomic journal commit safely ordered with `append_research_audit`, constant-time `SecretBytes` credential check, `PortableMiningPhase` task execution & deterministic verification | `#[cfg(test)]`-conditional journal fields (`performance_abandons`), short-circuit secret comparison, direct `zeroize`/`sha2`, network sockets |
| **Depth 3 (`coordinator`, `coordinator/*`)** | `DistributedResearchCoordinator` facade, authority/listener lifecycle, PIT snapshot creation, wave lifecycle/admission, worker registration/lease/renew/checkpoint/commit/drain | Holding mutexes across socket I/O, unnameable `pub` struct fields, `DistributedLab`, `golden4_*` benchmark hooks, `tokio` |
| **Depth 4 (`http`, `runtime`, `worker`)** | Hardened HTTP/1.1 listener + `CoordinatorServerHandle`, lock-free blob streaming, cumulative Slowloris deadline, incremental $O(N)$ header scan, `250ms` `503`, synchronous `run_research_coordinator_until` / `open_distributed_coordinator_from_toml`, hardened worker runtime (`lease.renew_after` + retry, real arch, `/proc/self/exe`, joined renewal threads) | Holding `distributed`/`lab` mutex across `PUT /v1/blobs` or `write_json`, 1-byte-per-syscall $O(N^2)$ scan, detached threads, `tokio::signal`, `reqwest`, `winsafe`, `zeroize`, unbounded `read_to_end`, `write_error` after `200 OK` headers |

## Concurrency, HTTP Security, Auth & Raw-FS Defect Register (10/10 Defects Closed in Stage 1b)

Every verified baseline defect (`3259f00`) maps to a concrete Stage 1b structural fix and deterministic regression/stress test:

| # | Severity | Baseline Location (`3259f00`) | Defect Summary | Target Stage 1b Structural Fix |
|---|---|---|---|---|
| **1** | **Critical (Lease-Expiry DoS)** | `http.rs:803–888` | Global `distributed` (and `lab`) mutex is held across the entire `PUT /v1/blobs` network upload stream and across `write_json` socket writes in all `POST` handlers — one slow peer stalls all renewals and causes cascading lease expiry. | Validate authorization/session under lock, **drop the lock before streaming `PUT` body into L1 `BlobStore` staging**, re-lock briefly solely to commit receipt; serialize all `POST` JSON responses to memory under lock, drop the lock, and write to the socket lock-free. |
| **2** | **Critical (Slowloris / $O(N^2)$)** | `http.rs:39, 360–399, 510–527`; `worker.rs:212–241, 313–337` | Both server and worker read headers `1` byte per syscall and rescan `windows(4)` from index `0` on every byte under a `100s` per-operation timeout with zero cumulative deadline. | Buffered chunk reads bounded by a **strict cumulative header/request deadline** (shrinking remaining socket timeout each iteration) and incremental $O(N)$ `\r\n\r\n` scanning (`prev_len.saturating_sub(3)`). |
| **3** | **High (Thread Leaks & GIL Deadlock)** | `http.rs:971`, `coordinator.rs:63–80`, `worker.rs:804–884`, `alfars-py` | Connection handlers are detached via `drop(handle)`, coordinator leaks listener thread if signal setup fails, worker renewal threads detach on error, and `PyLab` lacks `Drop` stop signaling while holding the GIL across `.join()`. | Track and join all connection worker handles inside `CoordinatorServerHandle` on stop/`Drop`; join worker renewal threads cleanly on every exit path; signal stop in `PyLab::drop` and release GIL with `py.detach` during `.join()` (Stages 1b–3). |
| **4** | **Critical (Timing Leak & Secret Copy)** | `research.rs:2058–2063`; `http.rs:469–470, 484, 551` | `credential_roster` compares credentials via short-circuit string equality; `Authorization` parsing permits ASCII control bytes `0x00..=0x1f`/`0x7f` and escapes `Zeroizing` via `.to_string()` heap copies. | Store and compare bearer tokens exclusively via L1 `SecretBytes` with constant-time equality (`ct_eq` across fixed/length-blind byte pass), reject ASCII control bytes `0x00..=0x1f`/`0x7f` before auth, and keep transient header slices zeroized without `.to_string()`. |
| **5** | **High (HTTP/1.1 Framing & Accept Bugs)** | `http.rs:490, 916, 940, 972, 978` | Responses omit `Connection: close`; `write_error` writes an error response mid-body after `200 OK` stream headers (`L940`); unknown `POST` routes allocate up to `16 MiB` before `404` (`L490, 916`); saturated connections drop silently instead of `503` (`L972`); accept loop aborts on transient `EINTR`/`ConnectionAborted`; I/O loops omit `EINTR` retry. | Emit `Connection: close` on every response; track `headers_sent` so errors after `200 OK` close the socket cleanly without corrupting body framing; validate method+route before reading `POST` body; return bounded `250ms` `503 Service Unavailable` on saturation; retry `EINTR`/`ConnectionAborted` in accept and `EINTR` in reads/writes. |
| **6** | **High (Unbounded / Symlink-Unsafe FS Reads)** | `research.rs:1051, 1086, 1351, 1794, 3906, 5199`; `worker.rs:666` | TOML config loaders call raw unbounded `std::fs::read_to_string` without `O_NOFOLLOW` or byte caps; blob readers call unbounded `read_to_end` without `.take(expected + 1)` and post-read exact-length checks. | Read TOML configs through L1 `O_NOFOLLOW` bounded regular-file readers with explicit size caps; bound every blob/payload read with `.take(expected.saturating_add(1))` and fail closed on length mismatch or trailing bytes. |
| **7** | **High (Worker Renewal & Runtime Hazards)** | `worker.rs:131–165, 618, 809–822` | Renewal sleeps hardcoded `95s` instead of honoring `lease.renew_after`; omits transient retry on `/v1/tasks/renew`; hardcodes `ResearchWorkerArchitecture::X86_64`; omits `scheme == "http"` check & mishandles `localhost` IPv4/IPv6 ambiguity; relies on path `current_exe()` instead of Linux `/proc/self/exe`. | Schedule renewal dynamically from `lease.renew_after` with bounded transient backoff retries; detect real host architecture via `std::env::consts::ARCH`; enforce strict `http://` scheme and deterministic host/IPv4-IPv6 resolution in `config.rs`; hash Linux binary identity via `/proc/self/exe`. |
| **8** | **High (Journal / Audit Ordering)** | `research.rs:2444..5477` | Non-atomic journal commit ordering relative to `append_research_audit` permits divergence between durable journal state and audit history on failure. | Persist coordinator journal updates atomically via L1 `write_bytes_atomic` in deterministic lockstep with `append_research_audit` and fail-closed rollback on audit/persistence error. |
| **9** | **Medium (Owning-Layer Bypass)** | `Cargo.toml`, `http.rs`, `worker.rs`, `golden4_worker.rs` | Direct `zeroize` and `winsafe` dependencies bypass L1 `alfars-persistence`. | Delete `golden4_worker.rs` (`winsafe`) and unify all secret handling onto L1 `alfars_persistence::fs::credential::SecretBytes` (`zeroize`), locking `heavy_deps.{winsafe, zeroize} = ["alfars-persistence"]`. |
| **10** | **High (Broken `--lib` Suite / CI Blindness)** | `research.rs` unit tests | `38` pre-existing compile errors (`TradingDate::date()`, private `DateRange.{start, end}`, missing `LegacyLabTaskGraphExt`) block `cargo test -p alfars-distributed --lib` and exclude `--lib` and `tests/coordination_audit_replay.rs` from CI. | Repair all `38` compile errors, gate the `11` real Tushare-lake tests cleanly, add `tests/public_api_contract.rs`, and wire `cargo test -p alfars-distributed --lib` & `--test '*'` into `Makefile` and `.github/workflows/ci.yml`. |

## Historic L1 Domino Deletion, 9-Allowlist Legacy Disposition & Dependency Profile

### Historic L1 Domino Deletion (`alfars-persistence::legacy` — `-2,605` LOC)

Deleting `crates/alfars-persistence/src/legacy/` in Stage 1a makes **L1 `alfars-persistence` the workspace's first 100% legacy-free L1 crate** (**4th** 100% legacy-free L1–L3 crate overall after `alfars-risk`, `alfars-audit`, and `alfars-mine`):

| Artifact / Policy Item in `alfars-persistence` | Pre-ADR-021 State (`3259f00`) | Target Stage-1a Action |
|---|---|---|
| `crates/alfars-persistence/src/legacy.rs` (`9` LOC) | Exposes `research_transfer` & `worker_protocol` solely for `alfars-distributed` | **Delete file**; remove `pub mod legacy;` from `crates/alfars-persistence/src/lib.rs` |
| `crates/alfars-persistence/src/legacy/research_transfer.rs` (`663` LOC) | Naming facade over core `BlobStore` + `ResearchCoordinatorAuthorityId` / `ResearchCoordinatorJournalId` | **Delete file**; promote `ResearchCoordinatorAuthorityId` & `ResearchCoordinatorJournalId` to L0b `alfars-contracts::domain_ids::distributed`; absorb thin `transfer.rs` over core `BlobStore` in `alfars-distributed` |
| `crates/alfars-persistence/src/legacy/worker_protocol.rs` (`1,933` LOC) | Windows worker protocol helpers consumed solely by deleted `golden4_worker.rs` / `alfars-distributed` | **Delete file** |
| `crates/alfars-persistence/Cargo.toml` | `[target.'cfg(windows)'.dependencies]` pulls `rand` strictly for `worker_protocol.rs` | **Drop `rand`** from `alfars-persistence/Cargo.toml` (Windows deps `6 → 5`; total `13 → 12` prod deps) |
| `crates/alfars-persistence/src/error.rs` | Carries `PersistenceError::{TransferIntegrity, TransferLimit}` used solely by `research_transfer.rs` | **Delete both dead error variants** |
| `crates/alfars-persistence/src/fs/windows*.rs` | `37` Windows helper items widened to `pub(crate)` solely for `legacy/worker_protocol.rs` | **Narrow all `37` items** back to private visibility |
| `tools/policy.toml` | `2` `[architecture.legacy_quarantine]` allowlists (`research_transfer`, `worker_protocol`) + `24`-type `legacy_forbid_inherent_impls` block | **Delete both allowlists** (`28 → 26`) and **delete the entire `24`-type block** (`10 → 9`) |

### Legacy Quarantine & Heavy-Dep Transitions (`tools/policy.toml`)

`alfars-distributed` consumes **`9` of the workspace's `28`** `[architecture.legacy_quarantine]` allowlists at baseline `3259f00` and exits **`5 / 9`** (plus both `heavy_deps` entries):

| # | Baseline Consumed Allowlist / Policy (`3259f00`) | Baseline Status | ADR-021 Stage-1a Action | Workspace Outcome |
|---|---|---|---|---|
| **1** | `alfars_persistence::legacy::research_transfer` | **Sole consumer** (`663` LOC) | **Domino Deletion**: promote IDs to L0b `alfars-contracts::domain_ids::distributed`, absorb thin `transfer.rs` over core `BlobStore`, delete L1 module. | **100% deleted workspace-wide** |
| **2** | `alfars_persistence::legacy::worker_protocol` | **Sole consumer** (`1,933` LOC) | **Domino Deletion**: delete `golden4_worker.rs` + L1 `worker_protocol.rs` + L1 Windows `rand`. | **100% deleted workspace-wide → L1 `alfars-persistence` 100% legacy-free!** |
| **3** | `alfars_lab::legacy::opt_portfolio_legacy` | Shared (`3` crates) | Pruned with dead Golden-4 harness. | **Exited (`3 → 2` crates)** |
| **4–5** | `alfars_expr::legacy::{factor_warehouse, registry}` | Shared (`3` / `4` crates; `5` lines at `research.rs:2685–2701, 4186`) | Relocate `2` tiny PIT scope/candidate helpers to `alfars-lab::legacy::factor_warehouse`; drop `alfars-expr` from `alfars-distributed`. | **Both exited (`3 → 2`, `4 → 3`); `0` L2 deps in `alfars-distributed`** |
| **6–9** | `alfars_data::legacy::research`, `alfars_lab::legacy::{task_graph, factor_warehouse, local_mine_legacy}` | Active coordinator-mining bridges | Retained strictly for active distributed mining workflows (zero `alfars_distributed::legacy` module created). | **`4` active bridges retained** |
| **HD-1** | `heavy_deps.winsafe` (`["alfars-persistence", "alfars-distributed"]`) | Sole non-L1 consumer (`3` calls in `golden4_worker.rs`) | Delete `golden4_worker.rs` and drop `winsafe` from `alfars-distributed/Cargo.toml`. | **Locked strictly to `["alfars-persistence"]` (`2 → 1`)** |
| **HD-2** | `heavy_deps.zeroize` (`["alfars-persistence", "alfars-distributed"]`) | Sole non-L1 consumer (`http.rs`, `worker.rs`, `golden4_operator.rs`) | Converge all secrets onto L1 `alfars_persistence::fs::credential::SecretBytes`; drop `zeroize`. | **Locked strictly to `["alfars-persistence"]` (`2 → 1`)** |

### Dependency Profile (`18 prod [17 Cross-Platform + 1 Windows] / 3 dev` → `11 prod [All Cross-Platform] / 2 dev`)

| Dependency Group | Pre-ADR-021 Baseline (`3259f00`) | Target State (ADR-021 Stages 1a–3) |
|---|---|---|
| **Retained Workspace Production Dependencies (`8`)** | `alfars-core`, `alfars-contracts`, `alfars-data`, `alfars-persistence`, `alfars-audit`, `alfars-warehouse`, `alfars-mine`, `alfars-lab` | **All `8` retained** (`alfars-persistence` 100% legacy-free; **zero direct L2 crate dependencies**) |
| **Retained External Production Dependencies (`3`)** | `serde`, `serde_json`, `toml` | **All `3` retained** (`8 + 3 = 11` cross-platform prod deps; `0` platform-specific deps) |
| **Dropped Cross-Platform Production Dependencies (`6`)** | `alfars-expr` (`5` legacy lines), `rand` (`golden4_*`), `reqwest` (`2` URL parses), `sha2` (→ L0a `Sha256Sink`), `tokio` (`18` signal lines → `alfars-cli`), `zeroize` (→ L1 `SecretBytes`) | **All `6` removed from `alfars-distributed`** |
| **Dropped Windows-Only Production Dependency (`1`)** | `winsafe` (`3` calls in deleted `golden4_worker.rs`) | **Removed** (`[target.'cfg(windows)'.dependencies]` section deleted; `-7` total prod deps) |
| **Features** | `gpu = ["alfars-lab/gpu"]` | Retained (`gpu = ["alfars-lab/gpu"]`) |
| **Dev Dependencies (`3 → 2`, `-1`)** | `alfars-data[test-support]`, `alfars-lab[test-support]` (`1` call at `research.rs:8016`), `tempfile` | **`2` dev deps** (`alfars-data[test-support]`, `tempfile`; `alfars-lab[test-support]` dropped) |

## Zero-Caller Golden-4 Pruning & `--lib` CI Blocker Inventory

| Category | Verified Baseline (`3259f00`) | Target Stage 1a / 1b Action |
|---|---|---|
| **Zero-Caller Golden-4 Harness (`12,186` LOC)** | `golden4_operator.rs` (`3,609` LOC, `0` callers), `golden4_worker.rs` (`4,165` LOC, env-var benchmark seam, `3` `winsafe` calls), `golden4_tests.rs` (`4,412` LOC, hard-panics on missing `tests/golden/distributed-mining-pilot-v1.json`) | Direct-delete all `3` files in Stage 1a; remove `run_golden4_operator` export from `lib.rs`. |
| **Embedded `#[cfg(test)]` Golden-4 Hooks (`758` LOC)** | Benchmark hooks inside `research.rs` & `http.rs` (including `Journal.performance_abandons`, which mutates serialized journal schema under `#[cfg(test)]`) | Direct-delete all `758` LOC in Stage 1a; production and test journal schemas become bit-for-bit identical. |
| **Zero-Caller `DistributedLab` (`396` LOC)** | `research.rs:5518` (`0` external workspace callers) | Direct-delete in Stage 1a; remove `DistributedLab` export from `lib.rs`. |
| **`--lib` Compile Blockers (`38` errors) & Tushare-Lake Tests (`11`)** | Stale `TradingDate::date()`, private `DateRange.{start, end}`, missing `LegacyLabTaskGraphExt`; `11` real Tushare-lake tests un-gated | Repair all `38` compile errors in Stage 1b, gate the `11` Tushare-lake tests cleanly, add `tests/public_api_contract.rs`, and wire `cargo test -p alfars-distributed --lib` & `--test '*'` into `Makefile` & CI. |

## Cross-Workspace Absorption, Ejection, Reserved & Rejected Boundaries (`Replace-Don't-Append`)

| Disposition | Capability | Source / Owning Location | Target Action |
|---|---|---|---|
| **Absorb Now (#1 · Stage 2)** | Coordinator HTTP server lifecycle (`ResearchServer { stop, thread }`) | `crates/alfars-py/src/{lab.rs, ns/cluster.rs:85–148}` & `coordinator.rs:59–89` | Unify into `http::CoordinatorServerHandle` and replace PyO3/CLI manual thread plumbing in the same commit |
| **Absorb Now (#2 · Stage 2)** | Distributed TOML startup & `AlfarsLab` / `Coordinator` assembly | `crates/alfars-py/src/lab.rs:514–535` & `coordinator.rs:41–55` | Unify into `runtime::open_distributed_coordinator_from_toml` and replace both copies in the same commit |
| **Absorb Now (#3 · Stage 2)** | Raw `research_scope_id` & `data_snapshot_id` parsing for `MiningWaveSpec` | `crates/alfars-py/src/cluster_warehouse.rs:281–300` | Move into `types::MiningWaveSpec::from_raw_ids` and replace PyO3 legacy ID parsing in the same commit |
| **Absorb Now (#4 · Stage 2)** | Enum-to-string codecs (fixing `terminal_error` snake_case bug & hardcoded `"x86_64"`/`"cpu"`/`"cpu_mine_data_cache_v1"`) | `crates/alfars-py/src/cluster_warehouse.rs:363–372, 425–429, 465–471, 520–545` | Provide exhaustive `as_str()` methods on distributed enums and replace manual/hardcoded PyO3 mappings in the same commit |
| **Eject / Delegate (Stages 1a & 2)** | `tokio::signal` `SIGINT`/`SIGTERM` waiting (`coordinator.rs:66–84`); `2` tiny `alfars-expr` helpers (`research.rs:2685–2701, 4186`); authority/journal IDs; `zeroize`/`sha2`/CAS transfer | L4 `alfars-cli` (`alfars_coordinator.rs`, `alfars_worker.rs`); `alfars-lab::legacy::factor_warehouse`; L0b `alfars-contracts::domain_ids::distributed`; L1 `alfars-persistence` & L0a `Sha256Sink` | Keep `alfars-distributed` synchronous, zero-L2, and free of OS FFI/async runtimes |
| **Reserved (Future ADRs)** | Retirement of the `4` remaining coordinator-mining upstream legacy bridges (`alfars_data::legacy::research`, `alfars_lab::legacy::{task_graph, factor_warehouse, local_mine_legacy}`) | Future L4 / legacy-drainage milestones | Preserved under `tools/policy.toml` allowlists until legacy Python mining endpoints retire |
| **Rejected (Wrong Plane / Delete)** | `golden4_*` (`12,186` LOC), `758`-LOC embedded hooks, `DistributedLab` (`396` LOC); PyO3 wrappers (`alfars-py`); Axum serving (`alfars-server`); GP engine (`alfars-mine`); passive registry (`alfars-warehouse`) | Direct delete / respective owning crates | Permanently outside `alfars-distributed` |

## 4-Stage Vertical Implementation Summary (`1a → 1b → 2 → 3` — Complete)

Full rationale and verified exit criteria live in [ADR-021](../../../decisions/ADR-021-l3-distributed-coordination-decomposition.md#staged-vertical-implementation-roadmap-stages-1a3--complete):

1. **Stage 1a (Golden-4 Deletion, Historic L1 Domino Deletion, Manifest Diet & Acyclic 16-File DAG)**: Delete `golden4_*` (`-12,186` LOC), embedded `#[cfg(test)]` hooks (`-758` LOC, incl. `Journal.performance_abandons`), and `DistributedLab` (`-396` LOC); delete `crates/alfars-persistence/src/legacy/` (`-2,605` LOC, drop Windows `rand`, delete `PersistenceError::{TransferIntegrity, TransferLimit}`, narrow `37` Windows `pub(crate)` items, delete both allowlists & `24`-type `legacy_forbid_inherent_impls` block → **L1 `alfars-persistence` 100% legacy-free**); promote `ResearchCoordinatorAuthorityId`/`ResearchCoordinatorJournalId` to L0b `alfars-contracts::domain_ids::distributed`; relocate `2` tiny `alfars-expr` helpers to `alfars-lab::legacy::factor_warehouse`; shrink manifest `18/3 → 11/2` (locking `heavy_deps.{winsafe, zeroize} = ["alfars-persistence"]`); decompose `research.rs` into the clean **16-file acyclic Rust 2024 layout**.
2. **Stage 1b (10 Concurrency/HTTP/Auth/FS Fixes, `--lib` CI Wiring & 16th Strict Lint Ratchet — 100% L3 Complete)**: Close all `10/10` defects with deterministic stress & regression tests; eliminate all `24` pure-prod `.expect()`, `2` `unused_self`, `2` bare `#[allow]`, `1` prod `assert!`, and `20` `unreachable_pub` honestly; resolve all `38` `--lib` compile errors, gate the `11` real Tushare-lake tests cleanly, add `tests/public_api_contract.rs`, wire `-p alfars-distributed --lib` & `--test '*'` into `Makefile` & CI; lock **`16th / 21`** 7/7 `[strict_lint_ratchet]` crate (**5/5 L3 crates locked — 100% L3 Complete!**).
3. **Stage 2 (Vertical Cross-Workspace Absorption & CLI Signal Ejection)**: Vertically absorb `CoordinatorServerHandle`, `open_distributed_coordinator_from_toml`, `MiningWaveSpec::from_raw_ids`, and exhaustive `as_str()` enum codecs (fixing `terminal_error` snake_case & hardcoded `"x86_64"`/`"cpu"`/`"cpu_mine_data_cache_v1"` in `alfars-py`), and move `tokio::signal` waiting cleanly into hardened L4 `alfars-cli` (`alfars_coordinator.rs` / `alfars_worker.rs`) via `Replace-Don't-Append`.
4. **Stage 3 (PyO3 Repairs, 3-Place `replay_coordination_audit`, Stdlib-Only Oracle & Living Docs Closeout)**: Repair `alfars-py` (`py.detach` GIL release, `PyLab` `Drop` stop signal, `.pyi` `Literal` precision, docstrings, 3-place synced **`alfars.replay_coordination_audit`**); fix `py-alfars/tests/test_distributed_mining.py:22` (`parents[1] → parents[2]`); create stdlib-only **`py-alfars/tests/oracles/distributed_coordination_oracle.py`** (`5` families) + CI-gated offline **`py-alfars/tests/test_distributed_core.py`** (`29th` CI Python suite); close out living documentation (`engineering-workflow.md:30`, `alfars-persistence.md` 100% legacy-free update, retiring `specifications/l1/alfars-persistence/legacy.md`, `overview.md`, `verification-and-oracles.md`, `AGENTS.md`).

## Architectural Invariants

- **Balanced Acyclic 16-File DAG & Zero `legacy/` Module**: `error` and `coordination_audit` are pure Depth-0 leaves; `0` internal cycles, `0` single-file subdirectories, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` `alfars_distributed::legacy` modules (`8,790 prod / 3,109 test`, max prod `http.rs` `1,367` LOC), and `0` `#[cfg(test)]`-conditional serialized journal fields.
- **Historic L1 Domino Deletion & Heavy-Dep Lock**: `crates/alfars-persistence/src/legacy/` (`-2,605` LOC) is 100% deleted workspace-wide (**L1 `alfars-persistence` is 1st 100% legacy-free L1 crate**; `28 → 26` workspace allowlists, `10 → 9` `legacy_forbid_inherent_impls` blocks); `heavy_deps.winsafe = ["alfars-persistence"]` (`2 → 1`) and `heavy_deps.zeroize = ["alfars-persistence"]` (`2 → 1`).
- **Manifest Diet (`11` Prod / `2` Dev) & Zero Direct L2 Deps**: All `11` prod deps are cross-platform (`0` platform-specific, `0` direct L2 crates); `winsafe`, `zeroize`, `reqwest`, `tokio`, `sha2`, `rand`, `alfars-expr`, and dev `alfars-lab[test-support]` are permanently removed; `5 / 9` consumed legacy allowlists exited.
- **Zero Unremediated Concurrency, HTTP Security, Auth, Bounded-Read & Renewal Defects**: All `10/10` defects closed — lock-free blob streaming & `POST` writes, cumulative Slowloris deadline + $O(N)$ scan, tracked joinable threads, constant-time `SecretBytes` auth + ASCII control-byte guard, hardened HTTP/1.1 framing + `250ms` `503` + `EINTR` retry, `O_NOFOLLOW` bounded TOML & `.take(expected + 1)` blob reads, `lease.renew_after` + transient retry, and atomic journal/audit ordering.
- **16th 7/7 Strict Lint Ratchet (100% L3 Complete), Offline CI & Stdlib-Only Oracle**: `#![forbid(unsafe_code)]`, **`16th / 21`** `[strict_lint_ratchet]` crate (**5/5 L3 crates locked**), offline `--lib` & `--test '*'` green in CI, Stage-2 vertical absorptions & hardened `alfars-cli` signal loops complete, repaired `alfars-py` + 3-place synced `alfars.replay_coordination_audit`, and stdlib-only `distributed_coordination_oracle.py` + CI-gated `test_distributed_core.py` (`29th` CI suite).
