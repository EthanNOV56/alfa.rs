# ADR-006: Orthogonal Quant Primitives, Vertical L3 Workflows & Pure Value-Returning L2 Engines

Status: Implemented (Phase 2 Complete — v0.5.0; amends [ADR-001](ADR-001-layered-rust-workspace.md))

## Problem

While the initial 17-crate `v0.5.0-alpha.1` workspace established strict acyclic layering and heavy-dependency isolation ([ADR-001](ADR-001-layered-rust-workspace.md), [ADR-005](ADR-005-virtual-workspace-and-py-alfars-layout.md)), a post-release architectural audit surfaced five structural leaks accumulated during rapid prototyping:

1. **Horizontal feature sprawl ("Shotgun Surgery")**: `factor_warehouse` (~63k LOC) is sliced horizontally across 7 crates (`persistence`, `audit`, `expr`, `strat`, `diag`, `lab`, `py`), pulling `datafusion` and `parquet` into `alfars-persistence` and bloating `alfars-diag` (58% of its lines are warehouse plumbing). Similarly, ~27k LOC of `distributed_*` coordination sits inside `alfars-lab`.
2. **Transitive C++ build pollution**: `alfars-opt` imports `alfars-strat` solely for pure `Signal` contract DTOs, dragging `lightgbm3` C++/CMake compilation into the entire `opt → portfolio → executor` pipeline.
3. **Misplaced L1 imperative `audit` coupling**: Placing `alfars-audit` at L1 so L2 engines (`risk`, `opt`, `strat`) can imperatively append audit records mixed domain governance (`compliance`, `recon`, `rituals`, `factor_warehouse`) into L1 and led to raw-pointer workarounds (`*mut AuditEngine` in `PaperSession`).
4. **L4 orchestration leakage**: The flagship `Pipeline` runtime (`run_pipeline`, `audit_truncation`, `predict_live`, `run_pseudo_prod`) resides in `crates/alfars-py/src/pipeline.rs` (11.4k LOC) instead of L3 `alfars-lab`, preventing pure-Rust consumers from calling it directly.
5. **Naming ambiguity across layered modules**: Three distinct responsibilities (`data` PIT snapshots, `risk` covariance/style exposure, and `book` benchmark-neutral Clarabel QP) all share the filename `neutral.rs`, and `share_exchange.rs` spans `data` reference facts and `executor` accounting without a shared L0 `CorporateActionEvent` contract.

## Decision

Adopt a clean separation between **stateless/pure horizontal domain primitives (L0–L2)** and **cohesive vertical business workflows (L3)** as the official north-star architecture for Phase 2 refactoring:

```mermaid
flowchart TB
    subgraph L4["L4 · Thin Delivery Surfaces & External Adapters"]
        alfars_out["alfars (Pure Rust Facade)"]
        py_out["alfars-py (Thin PyO3 / NumPy / Arrow PyCapsule)"]
        srv_out["alfars-server (Axum)"]
        cli_out["alfars-cli"]
        adapters["External Venue Adapters [Out-of-Core / Optional]<br/>feed-ctp/xtp · broker-ctp/qmt · Clearing/Recon"]
    end

    subgraph L3["L3 · Vertical Business Workflows & Governance (Single Owner per Domain)"]
        lab_t["alfars-lab<br/>Sole Orchestrator · R/PP/P VisibilityCtx<br/>PipelineRunner · audit_truncation · predict_live"]
        wh_t["alfars-warehouse [Passive Registry]<br/>Research (RW) / Prod (RO) Isolated Deployments<br/>Immutable Artifact Closures (Factor · Model · Alpha · Book · Run · TrialLedger)"]
        audit_t["alfars-audit [Promoted to L3]<br/>Compliance · Governance Rituals · Post-Trade Recon"]
        mine_t["alfars-mine [Promoted to L3]<br/>Factor Mining Workflows (GP / LLM / Deduplication)"]
        dist_t["alfars-distributed [Optional]<br/>Worker/Coordinator & Research Bundle Dispatch"]
    end

    subgraph L2B["L2.5 · Ex-Post Evaluation Primitive (Read-Only Single Metric Truth)"]
        diag_t["alfars-diag<br/>Rank-IC · HAC · Tearsheet · Attribution · BH-FDR / DSR / PBO"]
    end

    subgraph L2A["L2 · Six Orthogonal Quant Domain Engines (Pure Value-Returning, Zero Audit Deps)"]
        expr_t["alfars-expr<br/>AST→DAG · 35-Limb Exact Sum · Batch & Incremental Kernels"]
        risk_t["alfars-risk [Ex-Ante Risk Foundation]<br/>Cov (Low-Rank/LW) · Canonical Neutral/Styles · Pre-Trade Gate"]
        strat_t["alfars-strat<br/>Alpha Modeling & E2E Policies (WF Linear / Hedge / Isolated LightGBM)"]
        opt_t["alfars-book (Renamed from alfars-opt)<br/>Single-Sleeve Book Builder & Constraint Projection<br/>(Rules · Clarabel · KKT · ERC · Zero LightGBM)"]
        port_t["alfars-portfolio<br/>Multi-Book Netting · Cross-Asset Capital/Margin Pool · Sub-Books"]
        exec_t["alfars-executor<br/>Offline T+1 / L1 / LOB Simulation · Shared Order/Account FSM"]
        risk_t --> opt_t --> port_t --> exec_t
        risk_t --> port_t
        risk_t --> exec_t
        strat_t -. "L0 Aligned Matrix (Alpha / RawWeights)" .-> opt_t
    end

    subgraph L1["L1 · Foundational Facts & Storage Primitives (2 Crates Only)"]
        data_t["alfars-data<br/>Unified Batch (Panel) + Stream (MarketFeed) Semantics<br/>PIT Joins · Single Truth for Normalization/Calendar/Adjustments"]
        store_t["alfars-persistence (Minimal Store)<br/>Atomic Checkpoints · Content-Addressed Blobs · Hash-Chained WAL<br/>(Zero DataFusion)"]
    end

    subgraph L0["L0 · Ontology & Pure Contracts (Zero Heavy Deps)"]
        core_t["alfars-core<br/>Calendar · SessionClock · VisibilityCtx (R/PP/P) · Daily/Intraday TimeAxis<br/>AlignedMatrix (Factor/Alpha/Weight/Holding) · AccountSnapshot · DecisionFact · ArtifactClosure"]
    end

    alfars_out --> L3
    py_out --> L3
    srv_out --> L3
    cli_out --> L3
    adapters -. "Raw Feed" .-> data_t
    adapters -. "SOD Snapshot / Recon" .-> audit_t
    exec_t -. "Live Child Orders" .-> adapters

    lab_t --> L2A
    lab_t --> diag_t
    lab_t --> wh_t
    lab_t --> audit_t
    mine_t --> expr_t
    mine_t --> risk_t
    mine_t --> diag_t
    mine_t --> wh_t
    dist_t --> lab_t
    wh_t --> store_t
    wh_t --> audit_t
    audit_t --> store_t

    diag_t --> expr_t
    diag_t --> risk_t
    diag_t --> strat_t
    diag_t --> opt_t
    diag_t --> port_t
    diag_t --> exec_t

    expr_t --> data_t
    risk_t --> data_t
    strat_t --> expr_t
    exec_t -. "t-1 AccountSnapshot Feedback Loop" .-> port_t
    L1 --> core_t
```

### Key Architectural Principles Codified

1. **Clock-Driven Cross-Sectional Core with Three-Lane `VisibilityCtx` (R / PP / P)**:
   - `Lane = context, not code branch`: identical strategy and query logic executes across `Research` (fixed `cutoff` + persistent `generation`), `PseudoProd` (strictly monotonic `water`, conservative `td.date() < water.date()` on daily aggregates), and `Prod` (`SystemClock`).
2. **Pure Value-Returning L2 Engines; L1 Shrinks to `data` + `store`; `audit` Moves to L3**:
   - L2 engines return structured execution/decision facts (`RelaxStep`, `BreakerVerdict`, `Fills`, `NettingReport`) as pure values without mutating an `AuditEngine`.
   - L3 orchestrators persist those facts through L3 `alfars-audit` backed by L1 `store` hash-chained WAL primitives.
3. **Strict Ex-Ante (`risk`) vs. Ex-Post (`diag`) & Facts vs. Analytics Boundaries**:
   - `alfars-risk` is strictly causal ($\le t$) and shapes trading decisions (covariance, canonical style exposures/neutralization, pre-trade constraints, and intraday kill-switch state machines); it serves `book`, `portfolio`, `diag`, `executor`, and `mine`.
   - `alfars-diag` is strictly read-only ex-post analytics (Rank-IC, HAC, tearsheet metrics, attribution, BH-FDR/DSR/PBO) and is the **single source of metric truth**; upstream L2 crates never depend on `diag`.
4. **Rename `alfars-opt` → `alfars-book`, Unify L0 Matrix Contract & Preserve Two-Stage Order Generation**:
   - `expr` and classic `strat` produce values only (`Factor` / `Alpha`) and never embed target-weight conversion; E2E policies inside `strat` may emit raw weights directly. All layers share one runtime-tagged L0 aligned matrix contract (`Factor` / `Alpha` / `Weight` / `Holding`, supporting both daily and intraday time axes across Rust and PyO3).
   - `alfars-book` (renamed from `alfars-opt`, exposed via Rust facade `alfars::book` and Python `BookSpec` — a breaking rename from `OptSpec` for `v0.5.0` with no compatibility alias) is the single-sleeve book builder: `BookSpec` configures generic book-construction recipes (rules, constraint projection, ERC, Clarabel QP/SOCP, and KKT) with an auditable `RelaxLadder`, while `Optimizer`/`OptimizeConfig`/`OptRun`/`OptRunId` are preserved for convex optimization factories/runs and `Book` remains the single-sleeve artifact.
   - `alfars-portfolio` owns multi-book internalization/netting, cross-asset capital/margin pools, global risk arbitration, and virtual sub-book accounting (`Parent Target Delta`), while `alfars-executor` (or external L4 `VenueAdapter` in live) translates `Parent Target Delta` into `Child Venue Orders`, keeping closed-source broker SDKs outside the core.
5. **Unified Market Data Semantics in `alfars-data` (Ports & Adapters)**:
   - Batch (`Panel`) and streaming (`MarketFeed` / `FeedEvent`) share a single canonical source of truth for symbol normalization, session calendars (`SessionClock`), field arrival availability (`PreOpen` / `Intraday` / `PostClose`), corporate actions (`CorporateActionEvent`), and gap/stale checks inside `alfars-data`; only closed-source vendor C++ SDKs sit in external L4 adapters for dependency inversion, build hygiene, and crash isolation.
6. **Passive Research/Production-Isolated Registry (`alfars-warehouse`)**:
   - Consolidates factor, model, alpha, book, backtest, `TrialLedger`, and release-package lineage into one passive L3 registry (never a second compute scheduler), deployable as physically isolated **Research (RW)** and **Production (RO)** instances. Promotion from Research to Production transfers `audit`-signed, content-addressed immutable closures (recipes, frozen preprocessing params, and model weights), treating materialized tables strictly as cache.
7. **Mid-High-Frequency (e.g., 5-minute Bar) Readiness Without Re-Layering**:
   - Scaling from daily to 5m bars preserves the L0–L4 topology while upgrading six localized mechanics: chunked sliding `Panel` + `SessionClock` overnight/lunch barriers (`data`), stateful $O(N)$ incremental rolling kernels (`expr`), slow-cadence low-rank factor covariance + warm-started `kkt.rs` (`risk`/`book`), 3-tier `AccountSnapshot` (`settled`/`sellable`/`pending_buy`/`pending_sell`) (`core`/`portfolio`), L1/LOB fill modeling (`executor`), and event-driven child-order execution strictly below `Parent Intent`.
8. **Physical File-IO Boundary (Control-Plane State Durability vs. Data-Plane Columnar Scans)**:
   - Physical file I/O is intentionally split by workload and dependency profile rather than collapsed into one crate:
     - **L0 `alfars-core::fs_util`**: sole OS-level atomic filesystem syscall primitive (`sync_directory`, `rename_no_replace`, Windows stable handles) — zero heavy dependencies.
     - **L1 `alfars-persistence` (Control-Plane State Durability)**: sole physical executor for internal state and artifact durability (atomic checkpoints, content-addressed blobs, hash-chained WAL, GC; **zero** `datafusion`, `parquet`, `arrow`, or `tokio`).
     - **L1 `alfars-data` (Data-Plane Columnar Market Scans)**: sole physical executor for external read-only market-fact ingestion and vectorized Parquet/DataFusion/ClickHouse scans alongside unified batch/stream semantics.
     - **L3 `alfars-warehouse` (Registry Intent & Domain Cache)**: passive research artifact registry, lineage, W2 family statistics, W3 audit replay, and physically isolated `WarehouseMode::{ResearchRw, ProductionRo}` / signed `ArtifactClosure` promotion delegating authoritative state durability to L1 `alfars-persistence`. Its 2 residual DataFusion leaf-index helpers have been replaced with synchronous `parquet` (`ParquetRecordBatchReaderBuilder` + `ProjectionMask`), eliminating direct `datafusion` and `tokio` from `alfars-warehouse` and making `datafusion` 100% policy-exclusive to L1 `alfars-data` (`tools/policy.toml`: `datafusion = ["alfars-data"]`).

## Alternatives Rejected

- **Merging `alfars-data` and `alfars-persistence` into a single physical file-IO crate**: Control-Plane state durability (small atomic writes, fsynced checkpoints, hash-chained WALs with minimal pure-Rust deps) and Data-Plane columnar market scans (large Parquet range reads, predicate pushdown, Arrow/DataFusion/ClickHouse vectorized execution) have opposite dependency profiles. Merging them would either re-leak `datafusion`/`tokio` into lightweight consumers (`alfars-audit`, `alfars-strat`) or force a leaky byte-stream wrapper that duplicates `object_store`.
- **Merging `risk` or `portfolio` into `opt`**: Breaks `diag` and `executor` reuse of `risk` without pulling in `clarabel`, and oversimplifies multi-book netting and cross-asset margin allocation into linear blending.
- **Merging `mine` into `expr`**: Creates an `expr ↔ diag` dependency cycle and pollutes the deterministic expression compiler with HTTP (`reqwest`/`tokio`), RNG, and API-key management.
- **Splitting live market-data normalization out of `alfars-data`**: Causes symbol, calendar, and quote-cleaning drift between research and live execution.
- **Direct single-step `signal → order`**: Bypasses current-holding deduction, cross-book netting, and distinct execution-algo timescales.
- **Big-bang crate rewrite in one PR**: High regression risk; instead, migration proceeds incrementally across Phase 2 with CI green on every commit.

## Consequences

- **Benefit**: Every vertical feature has a single crate owner, L2 engines stay pure and testable against independent Python oracles, `alfars-book`/`portfolio`/`executor` drop `lightgbm3` C++ builds, and `alfars-persistence` drops `datafusion`.
- **Staged Migration Order (Phase 2)**:
  1. **Wave 1 (Completed)**: Renamed `alfars-opt` → `alfars-book` (facade `alfars::book`, breaking `OptSpec` → `BookSpec` rename for `v0.5.0`), sank minimal L0 matrix, signal & audit ID contracts into `alfars-core`, and severed `book → strat` (`lightgbm3`), `expr → persistence`, and `{strat,executor,diag} → audit`.
  2. **Wave 2 (Completed)**: Converted L2 `alfars-risk` / `alfars-book` audit calls into pure value-returning `DecisionFact`s, promoted `alfars-audit` (L1 → L3) and `alfars-mine` (L2 → L3), retired all 3 `DEBT` `unsafe` files (`alfars-lab/src/paper.rs`, `alfars-mine/src/lib.rs`, `alfars-strat/src/stream.rs`) to achieve zero `DEBT` `unsafe` with `alfars-lab` now `#![forbid(unsafe_code)]`, and decoupled pure-math L2 crates (`alfars-risk`, `alfars-book`, `alfars-portfolio`) from `alfars-data`/`datafusion` via read-only L0 `data_views` traits (`PriceView` + `shanghai_trading_date` in `alfars-core`).
  3. **Wave 3a (Completed)**: Extracted passive L3 `alfars-warehouse` (`#![forbid(unsafe_code)]`, 34.2k LOC) owning warehouse storage, W2 family/streamed diagnostics, and W3 audit replay; stripped `datafusion`/`parquet`/`arrow`/`tokio` from L1 `alfars-persistence` (shrunk 71.5% to 8.6k LOC); shrunk L2 `alfars-diag` by 58.3% (to 8.3k LOC) and dropped its direct `alfars-persistence` dependency; sank L0 `contracts::warehouse_ids` into `alfars-core`.
  4. **Wave 3b (Completed)**: Implemented `WarehouseMode::{ResearchRw, ProductionRo}` physical isolation with fail-closed `PersistenceError::ReadOnlyViolation`; added L0 `contracts::artifact_closure` (`ArtifactClosure` excluding `materialized_cache_hint` from its canonical SHA-256 identity, plus `PromotionReceipt`); wired L3 `alfars-audit` signed `AuditEventKind::ArtifactPromotion` + L1 `CheckpointStore::insert_if_absent_exact` write-once persistence + `admit_promoted_closure` bounded verification; and replaced the 2 residual DataFusion leaf-index helpers in `alfars-warehouse` with synchronous `parquet` (`ParquetRecordBatchReaderBuilder` + `ProjectionMask`), removing direct `datafusion`/`tokio` from `alfars-warehouse` and making `datafusion` 100% policy-exclusive to L1 `alfars-data`.
  5. **Wave 4 (Completed)**: Sank pure-Rust `PipelineRunner` (`run`, `predict_live`, `run_pseudo_prod`, `audit_truncation_table`) from `crates/alfars-py/src/pipeline.rs` (slimmed from 11.4k to ~5.9k LOC thin PyO3 shell with GIL-free `py.detach`) into L3 `crates/alfars-lab/src/pipeline_runner.rs` (7.6k LOC) with pure-Rust integration coverage (`crates/alfars-lab/tests/pipeline_runner.rs`); extracted L3 `crates/alfars-distributed` (`#![forbid(unsafe_code)]`, ~22.7k LOC) for coordinator/worker HTTP & research-bundle dispatch, stripping direct `reqwest`/`tokio`/`zeroize`/`winsafe`/`rand`/`bytes` from `alfars-lab`.
  6. **Wave 5 (Completed)**: Disambiguated the three `neutral.rs` modules (`crates/alfars-data/src/pit_neutral_snapshots.rs`, `crates/alfars-risk/src/style_neutral_risk.rs`, `crates/alfars-book/src/benchmark_neutral_qp.rs`); added shared L0 `contracts::corporate_actions` (`CorporateActionEvent`/`ShareExchangeTerms`) across `alfars-data` and `alfars-executor`; wired three-tier L0 `contracts::account_snapshot` (`TieredAccountSnapshot`/`PositionTier`) from `alfars-executor` (`Account::to_tiered_snapshot`) into `alfars-portfolio` (`delta::ParentTargetDelta`/`plan_rebalance_from_snapshot`, enforcing A-share T+1 `sellable_qty` caps and pending-order netting while keeping `alfars-portfolio` zero-dep on `alfars-data`/`alfars-executor`); and added L0 `FieldArrival::{PreOpen, Intraday, PostClose}` + `VisibilityCtx` causal session helpers + `MarketFeed` streaming port & `FeedStream::drain_admitted` (`alfars-mine` L3 promotion and retirement of all `DEBT` `unsafe` files were already completed ahead of schedule in Wave 2).
