# ADR-006: Orthogonal Quant Primitives, Vertical L3 Workflows & Pure Value-Returning L2 Engines

Status: Accepted (Phase 2 Target Architecture; amends [ADR-001](ADR-001-layered-rust-workspace.md))

## Problem

While the initial 17-crate `v0.5.0-alpha.1` workspace established strict acyclic layering and heavy-dependency isolation ([ADR-001](ADR-001-layered-rust-workspace.md), [ADR-005](ADR-005-virtual-workspace-and-py-alfars-layout.md)), a post-release architectural audit surfaced five structural leaks accumulated during rapid prototyping:

1. **Horizontal feature sprawl ("Shotgun Surgery")**: `factor_warehouse` (~63k LOC) is sliced horizontally across 7 crates (`persistence`, `audit`, `expr`, `strat`, `diag`, `lab`, `py`), pulling `datafusion` and `parquet` into `alfars-persistence` and bloating `alfars-diag` (58% of its lines are warehouse plumbing). Similarly, ~27k LOC of `distributed_*` coordination sits inside `alfars-lab`.
2. **Transitive C++ build pollution**: `alfars-opt` imports `alfars-strat` solely for pure `Signal` contract DTOs, dragging `lightgbm3` C++/CMake compilation into the entire `opt → portfolio → executor` pipeline.
3. **Misplaced L1 imperative `audit` coupling**: Placing `alfars-audit` at L1 so L2 engines (`risk`, `opt`, `strat`) can imperatively append audit records mixed domain governance (`compliance`, `recon`, `rituals`, `factor_warehouse`) into L1 and led to raw-pointer workarounds (`*mut AuditEngine` in `PaperSession`).
4. **L4 orchestration leakage**: The flagship `Pipeline` runtime (`run_pipeline`, `audit_truncation`, `predict_live`, `run_pseudo_prod`) resides in `crates/alfars-py/src/pipeline.rs` (11.4k LOC) instead of L3 `alfars-lab`, preventing pure-Rust consumers from calling it directly.
5. **Cross-layer duplication**: Style neutralization (`neutral.rs`, `daily_styles.rs`) is duplicated across `data`/`risk`/`opt`, and corporate-action share exchanges (`share_exchange.rs`) are split across `data` and `executor`.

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
        wh_t["alfars-warehouse [Passive Registry]<br/>Generalized Research Artifact & Lineage Store<br/>(Factor · Model · Signal · Run · TrialLedger · Package)"]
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
        strat_t["alfars-strat<br/>Alpha Modeling (WF Linear / Hedge / Isolated LightGBM)"]
        opt_t["alfars-opt (Concept: book / alloc)<br/>Single-Sleeve Target Weights (Rules · Clarabel · KKT · ERC)"]
        port_t["alfars-portfolio<br/>Multi-Book Netting · Cross-Asset Capital/Margin Pool · Sub-Books"]
        exec_t["alfars-executor<br/>Offline T+1 / L1 / LOB Simulation · Shared Order/Account FSM"]
        risk_t --> opt_t --> port_t --> exec_t
        risk_t --> port_t
        risk_t --> exec_t
        strat_t -. "L0 Signal DTO" .-> opt_t
    end

    subgraph L1["L1 · Foundational Facts & Storage Primitives (2 Crates Only)"]
        data_t["alfars-data<br/>Unified Batch (Panel) + Stream (MarketFeed) Semantics<br/>PIT Joins · Single Truth for Normalization/Calendar/Adjustments"]
        store_t["alfars-persistence (Minimal Store)<br/>Atomic Checkpoints · Content-Addressed Blobs · Hash-Chained WAL<br/>(Zero DataFusion)"]
    end

    subgraph L0["L0 · Ontology & Pure Contracts (Zero Heavy Deps)"]
        core_t["alfars-core<br/>Calendar · SessionClock · VisibilityCtx (R/PP/P)<br/>Signal · AccountSnapshot (settled/pending) · CorporateActionEvent"]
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
   - `alfars-risk` is strictly causal ($\le t$) and shapes trading decisions (covariance, canonical style exposures/neutralization, pre-trade constraints, and intraday kill-switch state machines); it serves `opt`, `portfolio`, `diag`, `executor`, and `mine`.
   - `alfars-diag` is strictly read-only ex-post analytics (Rank-IC, HAC, tearsheet metrics, attribution, BH-FDR/DSR/PBO) and is the **single source of metric truth**; upstream L2 crates never depend on `diag`.
4. **Preserve Independent `portfolio` & Two-Stage Order Generation**:
   - `opt` (conceptually single-sleeve `book`/`alloc`) produces per-sleeve target weights; `portfolio` owns multi-book internalization/netting, cross-asset capital/margin pools, global risk arbitration, and virtual sub-book accounting (`Parent Target Delta`).
   - `executor` (or external `EMS`/`OMS` → `Broker Gateway` in live) translates `Parent Target Delta` into `Child Venue Orders`, keeping closed-source broker SDKs outside the core.
5. **Unified Market Data Semantics in `alfars-data` (Ports & Adapters)**:
   - Batch (`Panel`) and streaming (`MarketFeed` / `FeedEvent`) share a single canonical source of truth for symbol normalization, session calendars (`SessionClock`), corporate actions (`CorporateActionEvent`), and gap/stale checks inside `alfars-data`; only closed-source vendor C++ SDKs sit in external adapters for crash isolation and portability.
6. **Passive Generalized Research Artifact Registry (`alfars-warehouse`)**:
   - Consolidates factor, model, signal, backtest, `TrialLedger`, and release-package lineage into one passive L3 registry (never a second compute scheduler).
7. **Mid-High-Frequency (e.g., 5-minute Bar) Readiness Without Re-Layering**:
   - Scaling from daily to 5m bars preserves the L0–L4 topology while upgrading six localized mechanics: chunked sliding `Panel` + `SessionClock` overnight/lunch barriers (`data`), stateful $O(N)$ incremental rolling kernels (`expr`), slow-cadence low-rank factor covariance + warm-started `kkt.rs` (`risk`/`opt`), 3-tier `AccountSnapshot` (`settled`/`sellable`/`pending_buy`/`pending_sell`) (`core`/`portfolio`), L1/LOB fill modeling (`executor`), and event-driven child-order execution strictly below `Parent Intent`.

## Alternatives Rejected

- **Merging `risk` or `portfolio` into `opt`**: Breaks `diag` and `executor` reuse of `risk` without pulling in `clarabel`, and oversimplifies multi-book netting and cross-asset margin allocation into linear blending.
- **Merging `mine` into `expr`**: Creates an `expr ↔ diag` dependency cycle and pollutes the deterministic expression compiler with HTTP (`reqwest`/`tokio`), RNG, and API-key management.
- **Splitting live market-data normalization out of `alfars-data`**: Causes symbol, calendar, and quote-cleaning drift between research and live execution.
- **Direct single-step `signal → order`**: Bypasses current-holding deduction, cross-book netting, and distinct execution-algo timescales.
- **Big-bang crate rewrite in one PR**: High regression risk; instead, migration proceeds incrementally across Phase 2 with CI green on every commit.

## Consequences

- **Benefit**: Every vertical feature has a single crate owner, L2 engines stay pure and testable against independent Python oracles, `alfars-opt`/`portfolio`/`executor` drop `lightgbm3` C++ builds, and `alfars-persistence` drops `datafusion`.
- **Staged Migration Order (Phase 2)**:
  1. **PR-1**: Sink pure `Signal` DTOs into `alfars-core` to sever `alfars-opt → alfars-strat` (`lightgbm3`).
  2. **Subsystem PRs (M1–M5)**: Fix domain bugs, consolidate `neutral.rs` / `CorporateActionEvent`, and add independent Python oracles across `data`, `expr`, `risk`/`opt`, `executor`, and `strat`/`diag`/`mine`.
  3. **Structural Consolidation (M6)**: Move `PipelineRunner` from `alfars-py` into `alfars-lab`, retire the 3 `DEBT` `unsafe` files, promote `audit`/`mine` and extract passive `alfars-warehouse` / optional `alfars-distributed`.
