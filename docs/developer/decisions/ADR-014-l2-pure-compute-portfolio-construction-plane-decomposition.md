# ADR-014: First-Principles L2 Pure-Compute Multi-Book Portfolio Construction & Rebalance Planning Plane (`alfars-portfolio`) Decomposition, Minimal 3-Dep Profile, Cross-Workspace Absorption & T4 Quarantine

Status: Accepted / Implemented (Stages 1–3 Complete; amends [ADR-001](ADR-001-layered-rust-workspace.md), [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md), and [ADR-007](ADR-007-l0-core-contracts-decomposition.md); coordinates with [ADR-008](ADR-008-l1-data-plane-decomposition.md) through [ADR-013](ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md))

## Problem

With L0 decomposed into three strict crates ([ADR-007](ADR-007-l0-core-contracts-decomposition.md)), L1 split into two independent planes (`alfars-data` under [ADR-008](ADR-008-l1-data-plane-decomposition.md) and `alfars-persistence` under [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md)), and the first four L2 crates decomposed (`alfars-expr` under [ADR-010](ADR-010-l2-pure-compute-expression-plane-decomposition.md), `alfars-strat` under [ADR-011](ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md), Depth-0 `alfars-risk` under [ADR-012](ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md), and Depth-1 `alfars-book` under [ADR-013](ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md)), Route B refactoring (`alfars-expr → alfars-strat → alfars-risk → alfars-book → alfars-portfolio → alfars-executor → alfars-diag`) advances to Depth-2 **`crates/alfars-portfolio`** — the workspace's multi-book portfolio construction, valuation, lot quantization, deadzone filtering, and parent rebalance planning plane sitting between `alfars-book` and `alfars-executor`.

A first-principles baseline audit of `crates/alfars-portfolio` at commit `a59c0f8` (**15 `src/` files / `4,461` Rust LOC** comprising `3,620` production + `841` unit-test LOC, **`0` `tests/` files**, `0` benches, `0` examples; `0` `mod.rs`, `0` `#[path]`, **`1` `pub use *`** at `src/t4.rs:3`, `0` `unsafe`, `0` production `.unwrap()`, **`1` production `.expect()`** at `src/t4_records.rs:1632`, **`4` bare `#[allow(clippy::too_many_arguments)]`** at `src/t4_records.rs:107,352,1031,1391`, and **`4` `std::fs` self-audit tests** in `src/tests.rs`) exposes five structural defects:

1. **Zero-caller dead placeholder modules & broken math dragging in unnecessary solver crates**:
   - Out of **86 `pub` items**, **31 have zero external production callers**:
     - `align.rs` (including unused `pub fn _trading`);
     - `alloc.rs` (where `round_targets` ignores `AllocationRule` entirely and unconditionally bumps index `0` by `+1.0`);
     - `deadzone.rs` (legacy `DeadZoneRule` / `filter_deadzone` unused by any production runner);
     - `merge.rs` (where `MergeMode::Net` never nets or sums across contributors — it rejects or picks one priority winner);
     - `semantics::normalize_positions` (indexes only price row `0` and ignores `price_timing` completely);
     - `view::aggregate` (while `alfars-diag` only needs L0b `NetPositionView` from `alfars-contracts`);
     - `plan::{chain_cash, plan_rebalance, SettlementTiming}` (with `SettlementTiming` only embedded by `CashEvent`);
     - `delta::compute_parent_target_deltas` (only called internally by `plan_rebalance_from_snapshot`);
     - Plus `4` unused T4 re-exports and **~28 zero-caller `pub` methods** (`PositionSemantics::new`, `PortfolioOrderRecord::validate_identity`, `PortfolioFillRecord::validate_identity`, `PreparedPortfolioRun::{preparation_id, resource_plan}`, `PortfolioDependencyEdge::*`, `PortfolioExecutionRecord::*`, `PortfolioRunRecord::*`, and `16` unused `PortfolioResourcePlan` getters).
   - `crates/alfars-portfolio/Cargo.toml` carries **7 production dependencies** (`alfars-contracts`, `alfars-core`, `alfars-book`, `serde`, `sha2`, unused `chrono`, unused `serde_json`) and **2 unused dev dependencies** (`approx`, `proptest`). Crucially, **`alfars-book` is referenced solely by dead 0-caller `align.rs` and `tests.rs`** — needlessly pulling transitive `alfars-risk`, `clarabel`, `amd`, and `nalgebra` into `alfars-portfolio`'s compile graph even though zero production code calls `alfars-book`. (`alfars-portfolio` already has **0 L1 dependencies**: `alfars-data` and `alfars-persistence` are absent.)
2. **Core vs. T4 CN-LOB entanglement, hardcoded market semantics & asymmetric L0 `alfars-contracts::legacy` pinning**:
   - `src/error.rs` and `src/t4.rs` (`pub use alfars_contracts::legacy::portfolio_t4_dto::*;`) re-export quarantined L0 legacy types directly through the crate root, coupling core portfolio types (`TargetPosition`, `RebalancePlan`, `delta.rs`) to `alfars_contracts::legacy::portfolio_t4_dto::PortfolioError`.
   - `src/t4_target.rs:170` hardcodes `"CN"`, `src/t4_target.rs:210` hardcodes `MarketTz::Utc`, and `src/t4_records.rs` embeds CN-currency `*_cny` fields and wire schemas directly in the unquarantined crate root.
   - `alfars_contracts::legacy::portfolio_t4_dto` (`1,638 LOC`, `30` types) is pinned asymmetrically across layers: **24 types** are directly or transitively consumed by L1 `alfars-data::legacy::execution::{lob_replay, portfolio_pricing, execution_rules}` (which cannot depend upward on L2 `alfars-portfolio`, so full L0 drain must wait for ADR-015 `alfars-executor` to evict `alfars-data::legacy::execution`), whereas **6 types** (`PortfolioPreparationId`, `PortfolioExecutionId`, `PortfolioRunId`, `PortfolioOrderId`, `PortfolioFillId`, `ResolvedPortfolioBook`) have **zero `alfars-data` references** and can exit L0 immediately.
   - `alfars-data::legacy::execution` (`12,949 LOC` across 6 files, including `portfolio_pricing.rs` `1,051 LOC`, `execution_rules.rs` `457 LOC`, and `lob_replay.rs` `6,485 LOC`) has **zero references** from `alfars-portfolio` and exclusively serves Depth-3 `alfars-executor`, L3 `alfars-lab`, and L4 `alfars-cli`.
3. **Cross-workspace fragmentation of four pure Depth-2 math primitives across `alfars-executor` and `alfars-lab`**:
   - Because `alfars-portfolio`'s legacy shells were dead or broken, four core Depth-2 math capabilities (`~591 LOC` across 17 scattered sites) were re-implemented ad hoc in `alfars-executor` and `alfars-lab` with subtle semantic drift:
     1. **Mark-to-market valuation & drifted weights (`~138 LOC`, 4 copies)** across `alfars-executor/src/{nav_account.rs, portfolio_t4.rs}` and `alfars-lab/src/{pipeline_runner.rs, pseudo_prod_intraday.rs}`;
     2. **Weight-level rebalance deadzone + mandatory full-exit bypass (`~110 LOC`, 3 copies)** across `alfars-executor/src/nav_account.rs` and `alfars-lab/src/{pipeline_runner.rs, pseudo_prod_intraday.rs}`, exhibiting drifted full-exit thresholds (`1e-9` vs. `1e-12`);
     3. **Canonical integer-lot / board-lot / min+increment rounding & single-asset cap headroom (`~120 LOC`, 6 copies)** across `alfars-executor/src/{nav_account.rs, account_matrix.rs, portfolio_t4.rs, matching.rs}` and `alfars-lab/src/{pipeline_runner.rs [verbatim copy max_lots_for_cap_pp], pseudo_prod_intraday.rs}`;
     4. **Target-notional-to-share-delta / parent trade-intent planning (`~223 LOC`, 4 sites)** across `alfars-lab/src/{pseudo_prod_intraday.rs::plan_rebalance_order, lib.rs::refresh, scheduler.rs::run_backtest}` and `alfars-executor/src/portfolio_t4.rs::activate_target`, fragmented from `delta.rs`'s T+1 `TieredAccountSnapshot` planner.
4. **Incomplete safety/lint lockdown & missing external API contract tests**:
   - Although `#![forbid(unsafe_code)]` is already active, `alfars-portfolio` is not yet locked into `tools/policy.toml [strict_lint_ratchet]`, carries `1` production `.expect()` (`src/t4_records.rs:1632`), `4` bare `#[allow(clippy::too_many_arguments)]` (`src/t4_records.rs:107,352,1031,1391`), `1` wildcard re-export (`src/t4.rs:3`), `4` unused Cargo dependencies, and `4` `std::fs` self-audit tests in `src/tests.rs`.
   - Only `20` `--lib` tests run in CI, with **`0` external `tests/` contract suites**.
5. **Unpolished Python surface, missing stateless portfolio entrypoints & zero independent math oracle**:
   - The Python `alfars` surface exposes `8` T4 `Portfolio*` classes with `0` docstrings, `0` `__repr__` implementations, `.pyi` type stubs omitting `str` on `window`/`research_cutoff`, `YYYYMMDD` `int` vs. `str`/`date` validation asymmetry, `0` offline Python portfolio tests, no stateless pure portfolio entrypoints (`alfars.blend_sleeves`, `alfars.plan_portfolio_rebalance`), and **`0` independent pure-Python reference oracle**.

## Decision

Decompose L2 Depth-2 `alfars-portfolio` into the workspace's **single authoritative, pure-compute, zero-L1-dependency, zero-solver-dependency, `#![forbid(unsafe_code)]` Multi-Book Portfolio Construction & Rebalance Planning Plane**. Direct-delete all 31 zero-caller items and ~28 zero-caller methods, physically unload `alfars-book` (severing transitive `alfars-risk`/`clarabel`/`amd`/`nalgebra`) while preserving logical Depth 2 in `tools/policy.toml`'s unidirectional allocation pipeline (`alfars-risk → alfars-book → alfars-portfolio → alfars-executor`), shrink `Cargo.toml` to **3 production / 0 dev dependencies** (`alfars-core`, `alfars-contracts`, `serde`), organize the crate into a strictly acyclic **8-module Rust 2024 core DAG** (`error`, `semantics`, `target`, `rounding`, `valuation`, `deadzone`, `blend`, `planning`), quarantine all CN-LOB T4 records and wrappers under policy-guarded **`legacy::t4`** (moving 6 zero-`alfars-data` types out of `alfars-contracts::legacy` immediately and handing off the remaining 24 `alfars-data`-pinned types to ADR-015 `alfars-executor`), vertically absorb four pure Depth-2 math groups from `alfars-executor` and `alfars-lab` (`Replace-Don't-Append`), lock `alfars-portfolio` as the **9th** `[strict_lint_ratchet]` crate, repair and expand the 3-place Python surface (`alfars.blend_sleeves`, `alfars.plan_portfolio_rebalance`, 8 `Portfolio*` classes), and deliver an independent offline pure-NumPy/stdlib reference oracle (`portfolio_rebalance_oracle.py`).

### 1. Zero-Caller Deletion, Minimal 3-Dep Profile & Acyclic 8-Module Core DAG (D1)

- **Clean quantitative pipeline separation**:
  - `alfars-expr` (label-free factors) → `alfars-strat` (supervised alpha models) → `alfars-risk` (ex-ante risk & style models) → `alfars-book` (single-book weight construction: heuristic + convex QP/KKT/ERC) → **`alfars-portfolio` (multi-book temporal blending, MTM valuation, weight deadzone, canonical lot rounding & parent rebalance planning)** → `alfars-executor` (T+1 / LOB execution simulation, fees, slippage & fill accounting) → `alfars-diag` (read-only ex-post analytics).
- **Direct-delete all zero-caller dead shells & broken placeholders**:
  - Delete `align.rs` (including unused `pub fn _trading`), `alloc.rs` (including buggy `round_targets`), old `deadzone.rs`, `merge.rs` (broken `MergeMode::Net`), `view.rs` (`aggregate` deleted; `alfars-diag` imports L0b `NetPositionView` directly from `alfars-contracts`), `semantics::normalize_positions`, `PositionSemantics::new`, `plan::chain_cash`, `delta::compute_parent_target_deltas` (public zero-caller surface; core snapshot planning converges into `planning`), `4` unused T4 re-exports, and **~28 zero-caller `pub` methods** (`PortfolioOrderRecord::validate_identity`, `PortfolioFillRecord::validate_identity`, `PreparedPortfolioRun::{preparation_id, resource_plan}`, `PortfolioDependencyEdge::*`, `PortfolioExecutionRecord::*`, `PortfolioRunRecord::*`, and `16` unused `PortfolioResourcePlan` getters).
- **Minimal 3-prod / 0-dev Cargo dependency profile (unloading `alfars-book` physically)**:
  - Unload `alfars-book` (severing transitive `alfars-risk`, `clarabel`, `amd`, and `nalgebra`), replace direct `sha2` with L0a `alfars_core::codec::canonical_json::Sha256Sink`, and drop unused `chrono`, `serde_json`, `approx`, and `proptest`.
  - Target `crates/alfars-portfolio/Cargo.toml`: strictly **3 production dependencies (`alfars-core`, `alfars-contracts`, `serde`) / 0 dev dependencies**, **0 L1 dependencies**.
  - `alfars-portfolio` remains at **logical Depth 2** in `tools/policy.toml`'s `unidirectional_pipelines = [["alfars-risk", "alfars-book", "alfars-portfolio", "alfars-executor"]]`, preserving strict downstream ordering while achieving zero physical build-time coupling to optimization solver crates.
- **Strictly acyclic 8-module Rust 2024 core DAG (`0` cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`)**:
  - **`error`** (pure leaf, `0` internal deps, `0` `alfars_contracts::legacy`): native `PortfolioError` taxonomy.
  - **`semantics`** (pure leaf, `0` internal deps): `PositionSemantics`, `SemanticsKind`, `PriceTiming`.
  - **`target`** (→ `error`, `semantics`): `TargetPosition`, `RebalancePlan`, `ExecutionStep`, `CashEvent`, `SettlementTiming`, re-export `OrderSide`.
  - **`rounding`** (→ `error`): canonical integer-lot / board-lot / min+increment quantization and single-asset cap headroom.
  - **`valuation`** (→ `error`): mark-to-market NAV and drifted-weight computation with contract multipliers.
  - **`deadzone`** (→ `error`): weight-level rebalance deadzone with mandatory full-exit bypass (unifying drifted `1e-9` vs. `1e-12` thresholds).
  - **`blend`** (→ `error`): market-agnostic multi-sleeve temporal alignment, allocation-weighted blending, and numerical-zero long-only weight projection with configurable `MarketTz` (zero `"CN"` hardcoding).
  - **`planning`** (→ `error`, `target`, `rounding`, `valuation`, `deadzone`): target-notional-to-share-delta parent trade-intent planner unified with T+1 `TieredAccountSnapshot` parent delta & rebalance planning absorbed from `delta.rs`.

#### Implemented Topology (ADR-014 — Stages 1–3 Complete)

```mermaid
flowchart TB
    subgraph CORE["L2 Core · alfars-portfolio (Acyclic 8-Module Rust 2024 DAG · 3 Prod / 0 Dev Deps · Zero L1 & Zero Solver Deps · #![forbid(unsafe_code)])"]
        err["error (Native PortfolioError · Pure Leaf · 0 Legacy Imports)"]
        sem["semantics (PositionSemantics · SemanticsKind · PriceTiming · Pure Leaf)"]
        tgt["target (TargetPosition · RebalancePlan · ExecutionStep · CashEvent · SettlementTiming · OrderSide)"]
        rnd["rounding (Integer-Lot / Board-Lot / Min+Increment Quantization · Single-Asset Cap Headroom)"]
        val["valuation (Mark-to-Market NAV · Drifted Weights · Contract Multipliers)"]
        dz["deadzone (Weight-Level Rebalance Deadzone · Unified Full-Exit Bypass)"]
        bld["blend (Market-Agnostic Multi-Sleeve Alignment · Weighted Blending · Long-Only Projection · Configurable MarketTz)"]
        pln["planning (Target-Notional-to-Share-Delta Parent Intent · T+1 TieredAccountSnapshot Rebalance Planning)"]

        tgt --> err
        tgt --> sem
        rnd --> err
        val --> err
        dz --> err
        bld --> err
        pln --> err
        pln --> tgt
        pln --> rnd
        pln --> val
        pln --> dz
    end

    subgraph LEGACY["alfars-portfolio::legacy (Policy-Quarantined · Zero Core Back-Edges · Zero Root Re-Exports)"]
        leg_t4["legacy::t4 (Allowlist: alfars-executor/lab/py · T4 CN-LOB Records & Wrapper · 6 Drained IDs + 24 L0-Pinned Re-Exports · Delegates to core::blend)"]
    end

    subgraph UP["Permitted Upstream Workspace Deps (Zero alfars-book · Zero L1 alfars-data · Zero L1 alfars-persistence)"]
        l0b["L0b alfars-contracts (TieredAccountSnapshot · OrderSide · [legacy::t4 only: 24 alfars-data-pinned T4 DTOs & exec_decls])"]
        l0a["L0a alfars-core (InstrumentId · Timestamp · TradingDate · MarketTz · Sha256Sink · Provenance)"]
    end

    leg_t4 --> bld
    leg_t4 --> tgt
    leg_t4 --> err

    CORE --> l0b
    CORE --> l0a
    LEGACY --> l0b
    LEGACY --> l0a
```

### 2. Core vs. T4 Split, Policy-Guarded `legacy::t4` Quarantine & Partial `alfars-contracts::legacy` Drain (D2)

- **Clean core isolation**:
  - Core `alfars-portfolio` modules (`error`, `semantics`, `target`, `rounding`, `valuation`, `deadzone`, `blend`, `planning`) are **100% free of `alfars_contracts::legacy`**, `"CN"` market hardcoding, hardcoded `MarketTz::Utc`, and CN-currency `*_cny` fields.
- **Policy-guarded `legacy::t4` quarantine (`tools/policy.toml [architecture.legacy_quarantine]`)**:
  - Organize legacy T4 shells using Rust 2024 module layout (`legacy.rs` + `legacy/t4.rs` + `legacy/t4/{records, target}.rs` — `0` `mod.rs`, `0` `pub use *`):
    - Quarantines all T4 CN-LOB records (`t4_records.rs` pruned of ~28 zero-caller methods, `*_cny` wire schemas, `PortfolioOrderRecord`, `PortfolioFillRecord`, `PortfolioRunRecord`, etc.), T4 target envelope glue (`t4_target.rs` wrapper), `T4PortfolioError`, and re-exports of the 24 `alfars-data`-pinned DTOs.
    - **Immediate 6-type drain out of L0 `alfars-contracts::legacy`**: Move the **6 zero-`alfars-data` types** (`PortfolioPreparationId`, `PortfolioExecutionId`, `PortfolioRunId`, `PortfolioOrderId`, `PortfolioFillId`, `ResolvedPortfolioBook`) out of `alfars_contracts::legacy::portfolio_t4_dto` into `alfars_portfolio::legacy::t4`.
    - **Strict one-way delegation**: `legacy::t4 → core::{error, blend, target}`. Specifically, `legacy::t4::target::{build_portfolio_target, project_long_only_weights}` delegate numerical blending and weight projection directly to core `blend`, and `From<crate::error::PortfolioError> for T4PortfolioError` lives strictly inside `legacy::t4`.
    - **Mechanical policy guardrails**:
      - `tools/policy.toml [architecture.legacy_quarantine]`: `"alfars_portfolio::legacy::t4" = ["alfars-executor", "alfars-lab", "alfars-py"]`.
      - Zero `core → legacy` back-edges; zero crate-root re-exports of legacy items; `tools/policy.toml [architecture.legacy_forbid_inherent_impls]` locks every core nominal type in `alfars-portfolio`.
- **Explicit ADR-015 (`alfars-executor`) handoff for complete L0 drain**:
  - The remaining **24 types** in `alfars_contracts::legacy::portfolio_t4_dto` cannot leave L0 during ADR-014 because L1 `alfars-data::legacy::execution::{lob_replay, portfolio_pricing, execution_rules}` depends on them directly/transitively and L1 cannot depend upward on L2 `alfars-portfolio`.
  - Once **ADR-015 (`alfars-executor`)** evicts `alfars-data::legacy::execution` (`12,949 LOC`), both the remaining 24 types in `portfolio_t4_dto` and `exec_decls` can be retired completely from L0, emptying `alfars-contracts::legacy`.

### 3. Vertical Cross-Workspace Absorption of Four Pure Depth-2 Math Groups (Replace-Don't-Append) & Scope Boundaries (D3)

Absorb four pure Depth-2 portfolio math primitives vertically from `alfars-executor` and `alfars-lab` (`~591 LOC` across 17 sites), deleting all original duplicates in the same stage:

| # | Source Capability Replaced | Scattered Sites Replaced | Target Module in `alfars-portfolio` | Convergence Outcome |
|---|---|---|---|---|
| **1** | **Mark-to-market valuation & drifted weights** (`~138 LOC`, 4 copies) | `alfars-executor/src/{nav_account.rs, portfolio_t4.rs}` and `alfars-lab/src/{pipeline_runner.rs, pseudo_prod_intraday.rs}` | `valuation` | Single canonical NAV & drifted-weight kernel supporting contract multipliers across daily backtesting, intraday replay, and T4 execution |
| **2** | **Weight-level rebalance deadzone + mandatory full-exit bypass** (`~110 LOC`, 3 copies) | `alfars-executor/src/nav_account.rs` and `alfars-lab/src/{pipeline_runner.rs, pseudo_prod_intraday.rs}` | `deadzone` | Unifies the drifted `1e-9` vs. `1e-12` full-exit threshold into one audited weight-band filter with deterministic liquidation bypass |
| **3** | **Canonical integer-lot / board-lot / min+increment rounding & single-asset cap headroom** (`~120 LOC`, 6 copies) | `alfars-executor/src/{nav_account.rs, account_matrix.rs, portfolio_t4.rs, matching.rs}` and `alfars-lab/src/{pipeline_runner.rs [verbatim max_lots_for_cap_pp], pseudo_prod_intraday.rs}` | `rounding` | Eliminates 6 ad-hoc rounding/cap copies (including verbatim `max_lots_for_cap_pp`) in favor of one checked quantization kernel |
| **4** | **Target-notional-to-share-delta & parent trade-intent planning** (`~223 LOC`, 4 sites + `delta.rs`) | `alfars-lab/src/{pseudo_prod_intraday.rs::plan_rebalance_order, lib.rs::refresh, scheduler.rs::run_backtest}`, `alfars-executor/src/portfolio_t4.rs::activate_target`, and `delta.rs` | `planning` | Unifies target-notional parent order generation with T+1 `TieredAccountSnapshot` pending-order netting and sellable-quantity capping |

- **Explicitly Reserved for ADR-015 (`alfars-executor`, Depth 3)**:
  - Fee/slippage/limit-lock settlement kernels (`~770 LOC` in `alfars-lab/src/pipeline_runner.rs`);
  - Fee-coupled post-sell `GreedyTopup` allocation loops (`~245 LOC`);
  - Intraday LOB/snapshot matching & fill-trimming (`~2,090 LOC` in `alfars-lab/src/pseudo_prod_intraday.rs`);
  - T4 LOB execution & T+1 lot accounting (`~1,760 LOC` in `alfars-executor/src/portfolio_t4.rs`);
  - `portfolio_price_projection` / `portfolio_rule_maxima` (`~56 LOC` in `alfars-lab/src/portfolio_run.rs`);
  - `alfars-data::legacy::execution` (`12,949 LOC` across 6 files, including `portfolio_pricing.rs` `1,051 LOC`, `execution_rules.rs` `457 LOC`, and `lob_replay.rs` `6,485 LOC`) and draining the remaining 24 L0-pinned types in `alfars_contracts::legacy::portfolio_t4_dto`.
- **Explicitly Rejected from `alfars-portfolio` (L3 Orchestration / Wrong Domain)**:
  - `alfars-lab/src/portfolio_run.rs` checkpoint I/O & JSON codecs (`~1,930 LOC`) → L3 workflow/persistence orchestration;
  - `resolve_blend_weights_vec` / `blend_weights` → L2 `alfars-strat` alpha-score blending;
  - `strat_research_allocation.rs` / `strat_replay_allocation.rs` → RAM byte-budget scheduling (unrelated to capital allocation);
  - `account_backtest.rs` / `t2_weights.rs` / `research_opt.rs` → L3 orchestration and Depth-1 `alfars-book` single-book construction;
  - Promoting `BacktestReport` to L0 → deferred to ADR-015 (`alfars-executor`) / `alfars-diag`.

### 4. 9th 7/7 `[strict_lint_ratchet]` Crate, Python 3-Place Surface & Pure-NumPy Oracle (D4)

- **7/7 Strict Lint Ratchet (`9/21` workspace crates upon Stage 1 completion)**:
  - Retain `#![forbid(unsafe_code)]`; eliminate the `1` production `.expect()` (`src/t4_records.rs:1632`), add explicit `reason = "..."` justifications to all `4` `#[allow(clippy::too_many_arguments)]` attributes (or refactor parameter structs), remove `1` `pub use *` (`src/t4.rs:3`), drop all `4` unused Cargo dependencies (`chrono`, `serde_json`, `approx`, `proptest`), and remove all `4` `std::fs` self-audit tests from `src/tests.rs`.
  - Lock `"crates/alfars-portfolio/src/lib.rs"` into `tools/policy.toml [strict_lint_ratchet]` (**7/7 required lints**, **9th** locked crate in the workspace).
  - Author an external public contract integration suite **`crates/alfars-portfolio/tests/public_api_contract.rs`** and wire it alongside `cargo test -p alfars-portfolio --lib` into `Makefile` and `.github/workflows/ci.yml`.
- **Python surface expansion & repair (three-place sync across `crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, `py-alfars/alfars/__init__.pyi`)**:
  - Expose lightweight stateless pure portfolio entrypoints **`alfars.blend_sleeves`** and **`alfars.plan_portfolio_rebalance`**.
  - Repair all `8` existing `Portfolio*` Python classes: add docstrings and `__repr__` across all `8` classes, fix `.pyi` type stubs to include `str` on `window`/`research_cutoff` and explicit `Literal` enums, and eliminate the `YYYYMMDD` `int` vs. `str`/`date` cutoff validation asymmetry.
  - Add offline Python unit/surface tests covering both the stateless entrypoints and all `8` `Portfolio*` classes, wired into CI.
- **Independent pure-NumPy/stdlib reference oracle (`portfolio_rebalance_oracle.py`)**:
  - Author offline **`py-alfars/tests/oracles/portfolio_rebalance_oracle.py`** using pure NumPy and Python stdlib only (zero `scipy`, zero `pandas`, zero `vectorbt`, zero `alfars` runtime imports), verifying multi-sleeve temporal blending & long-only projection, MTM NAV & drifted weights, deadzone + full-exit bypass, integer-lot / cap-headroom quantization, and target-notional / T+1 snapshot rebalance planning against `alfars` in CI.

### 5. Non-Negotiable Structural Invariants

1. **Strict Acyclic 8-Module Core DAG & Rust 2024 Layout**: `error` and `semantics` are pure leaves; `target` → `{error, semantics}`; `{rounding, valuation, deadzone, blend}` → `error`; `planning` → `{error, target, rounding, valuation, deadzone}`; zero `core → legacy/` back-edges; `0` `mod.rs`, `0` `pub use *`, `0` `#[path]`.
2. **Minimal 3-Prod / 0-Dev Dependency Profile (Zero L1 & Zero Solver Coupling)**: `alfars-portfolio` depends strictly on `alfars-core`, `alfars-contracts`, and `serde` (`0` dev deps, `0` `alfars-book`, `0` `alfars-data`, `0` `alfars-persistence`, `0` direct `sha2`/`chrono`/`serde_json`/`approx`/`proptest`), while preserving logical Depth 2 in `tools/policy.toml`'s unidirectional allocation pipeline `["alfars-risk", "alfars-book", "alfars-portfolio", "alfars-executor"]`.
3. **Market-Agnostic Core & Clean `legacy::t4` Quarantine**: Core modules carry zero `alfars_contracts::legacy` imports, zero `"CN"` hardcoding, zero hardcoded `MarketTz::Utc`, and zero `*_cny` fields; all T4 CN-LOB records/wrappers live strictly inside policy-guarded `alfars_portfolio::legacy::t4` (`allowlist = ["alfars-executor", "alfars-lab", "alfars-py"]`, `0` root re-exports, `legacy_forbid_inherent_impls` on every core nominal type), with `legacy::t4` delegating blending/projection one-way to core `blend`.
4. **Partial L0 Drain & Clean ADR-015 Handoff**: The `6` zero-`alfars-data` types exit `alfars_contracts::legacy::portfolio_t4_dto` into `alfars_portfolio::legacy::t4` in Stage 1; the `24` `alfars-data`-pinned types remain quarantined until ADR-015 (`alfars-executor`) evicts `alfars-data::legacy::execution`.
5. **Single Authoritative Owner of Four Pure Depth-2 Primitives (Replace-Don't-Append)**: Mark-to-market valuation/drifted weights, weight-level deadzone + full-exit bypass, canonical integer-lot quantization + cap headroom, and target-notional/T+1 parent rebalance planning live solely in `alfars-portfolio` — with zero parallel copies retained in `alfars-executor` or `alfars-lab`, and zero execution-settlement / LOB-matching / L3-checkpoint leakage into `alfars-portfolio`.
6. **Panic-Safe `#![forbid(unsafe_code)]`, 9th 7/7 Strict Lint Ratchet, Offline CI & Pure-NumPy Oracle**: `alfars-portfolio` retains `#![forbid(unsafe_code)]`, locks as the **9th / 21** `[strict_lint_ratchet]` crate (7/7), carries zero production `.unwrap()`/`.expect()`/bare `#[allow]` and zero `std::fs` unit tests, passes `tests/public_api_contract.rs` and `--lib` offline in CI, synchronizes its 3-place Python surface, and passes independent pure-NumPy `portfolio_rebalance_oracle.py`.

## Alternatives Rejected

- **Retaining `alfars-book` as a physical Cargo dependency of `alfars-portfolio`**: `alfars-book` is referenced exclusively by dead 0-caller `align.rs` and `tests.rs`; retaining it forces `alfars-portfolio` to compile transitive `alfars-risk`, `clarabel`, `amd`, and `nalgebra` for zero production benefit. Unloading `alfars-book` physically cuts `Cargo.toml` to 3 pure-Rust deps while preserving logical Depth 2 ordering in `tools/policy.toml`.
- **Attempting to drain all 30 types of `alfars_contracts::legacy::portfolio_t4_dto` or absorb `alfars-data::legacy::execution` in ADR-014**: L1 `alfars-data::legacy::execution` (`12,949 LOC`) pins 24 of those 30 DTOs and cannot depend upward on L2 `alfars-portfolio`, while its LOB replay and pricing kernels belong to Depth-3 `alfars-executor`. Draining the 6 unpinned types immediately and handing off the remaining 24 types + `alfars-data::legacy::execution` to ADR-015 respects strict acyclic layering and single-owner scope.
- **Keeping zero-caller placeholder modules (`align`, `alloc`, old `deadzone`, `merge`, `view::aggregate`) or appending new APIs alongside scattered copies**: Retains known broken logic (`round_targets` ignoring rules and bumping index 0 by `+1.0`; `MergeMode::Net` never summing; `normalize_positions` ignoring `price_timing` and dates) and violates strict 0-caller deletion and Replace-Don't-Append discipline.
- **Keeping `PortfolioError` aliased to `alfars_contracts::legacy::portfolio_t4_dto::PortfolioError` or embedding CN market assumptions in core**: Violates zero `core → legacy` isolation and couples market-agnostic portfolio math to CN-specific `*_cny` wire types and hardcoded `"CN"`/`MarketTz::Utc` checks. Native `error::PortfolioError` with a one-way `From` bridge in `legacy::t4` keeps core clean while preserving backward compatibility for quarantined T4 callers.
- **Absorbing fee/slippage settlement, post-sell `GreedyTopup`, intraday LOB matching, L3 checkpoint I/O, or alpha-score blending into `alfars-portfolio`**: Blurs Depth-2 pre-trade rebalance planning with Depth-3 execution simulation (`alfars-executor`), Depth-1 alpha modeling (`alfars-strat`), and L3 persistence orchestration (`alfars-lab`).
- **Pulling third-party backtesting libraries (`vectorbt`, `pandas`, `scipy`) into `portfolio_rebalance_oracle.py`**: Breaks minimal hermetic offline CI environments; pure NumPy and Python stdlib cleanly express closed-form blending, valuation, deadzone, rounding, and T+1 delta invariants with zero optional-package dependencies.

## Staged Vertical Implementation Summary (Stages 1–3 Complete)

Implementation executed vertically across three stages after Phase 0B specifications (`docs/developer/specifications/l2/alfars-portfolio/`) and algorithm design notes (`docs/developer/algorithms/l2/alfars-portfolio/`) were ratified, keeping `make check` and `make test` green at every stage:

| Stage | Scope | Status | Verified Outcomes |
|---|---|---|---|
| **Stage 1: Dead-Code Pruning, 3-Dep Profile, Core Foundation, 6-Type L0 Drain, `legacy::t4` Quarantine & 9th Strict Lint Ratchet** | Direct-deleted all 31 zero-caller items (`align.rs`, `alloc.rs`, old `deadzone.rs`, `merge.rs`, `view.rs` [`alfars-diag` imports L0b `NetPositionView` directly and dropped `alfars-portfolio` from `Cargo.toml`], `normalize_positions`, `PositionSemantics::new`, `chain_cash`, `compute_parent_target_deltas` pub shell, 4 unused T4 re-exports) and ~28 zero-caller `t4_records` methods; physically unloaded `alfars-book`, replaced `sha2` with L0a `Sha256Sink`, dropped `chrono`/`serde_json`/`approx`/`proptest` (**3 prod / 0 dev deps**); built core `error`, `semantics`, `target`, market-agnostic `blend` (configurable `MarketTz`, zero `"CN"` hardcoding), and initial `planning`; moved 6 zero-`alfars-data` types out of `alfars_contracts::legacy::portfolio_t4_dto` into `alfars_portfolio::legacy::t4`; quarantined `legacy::t4` delegating to core `blend`, guarded by `tools/policy.toml`; removed prod `.expect()`, `pub use *`, bare `#[allow]`, and `4` `std::fs` tests; locked `alfars-portfolio` as the **9th / 21** 7/7 `[strict_lint_ratchet]` crate; added `tests/public_api_contract.rs` in `Makefile` & CI. | **Complete** (`f72f07d`) | `Cargo.toml` = `3 prod / 0 dev deps` (`0` `alfars-book`, `0` L1); `0` cycles / `0` `mod.rs` / `0` `#[path]` / `0` `pub use *`; `6` types drained from `alfars-contracts::legacy` (`-27 LOC`); `alfars-diag` dropped `alfars-portfolio`; `legacy::t4` policy-guarded; **9th** `[strict_lint_ratchet]` crate locked; `--lib` + `public_api_contract` offline CI green. |
| **Stage 2: Vertical Cross-Workspace Absorption (`valuation`, `deadzone`, `rounding`, `planning` — Replace-Don't-Append)** | Vertically implemented core `valuation`, `deadzone`, `rounding`, and `planning` (`plan_order_intent`, `plan_integer_parent_intents`, `weights_to_target_positions`) and replaced all **4 scattered math groups** (`-674` deleted / `+438` wired = net **`-236 LOC`** across 17 sites in 8 files of `alfars-executor` and `alfars-lab`), unifying the `1e-9` vs. `1e-12` deadzone full-exit threshold (`FULL_EXIT_WEIGHT_EPS = 1e-12`), fixing `pipeline_runner.rs:5282`'s missing `last_valid_close` fallback, and expanding `legacy_forbid_inherent_impls` (`14 → 21` core nominal types). | **Complete** (`9cf97d5`) | All 17 scattered sites replaced in place (`0` retained duplicates); `0` zero-caller new `pub` symbols; `alfars-executor` & `alfars-lab` net `-236 LOC`; `alfars-portfolio` `15 --lib + 4 contract` tests green; `make check && make test` green. |
| **Stage 3 (Closeout): Core `plan_portfolio_rebalance`, Python 3-Place Surface, Pure-NumPy `portfolio_rebalance_oracle.py`, CI Wiring & Living Docs** | Added `PortfolioRebalanceConfig`, `PortfolioRebalanceOutput`, and `plan_portfolio_rebalance` composing `mark_to_market_into` → `apply_weight_deadzone_into` → `plan_order_intent` (omitting speculative 0-caller owned wrappers so `audit_stage_diff.py` & `check_policy.py --diff` report **0** zero-caller `pub` symbols; locked **23** core nominal types in `legacy_forbid_inherent_impls`); exposed stateless `alfars.blend_sleeves` and `alfars.plan_portfolio_rebalance` synced across `crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, and `py-alfars/alfars/__init__.pyi`; repaired all `8` existing `Portfolio*` Python classes (docstrings, `__repr__`, `.pyi` `str` date/cutoff unions & `Literal` enums, `YYYYMMDD` `int` vs. `str`/`date` parity); delivered offline zero-third-party-dep pure-NumPy/stdlib `py-alfars/tests/oracles/portfolio_rebalance_oracle.py` (`1,028 LOC`) and `py-alfars/tests/test_portfolio_core.py` (`424 LOC`) wired into `Makefile` & CI; closed out all living docs and fixed all 6 flagged stale doc claims. | **Complete** | `alfars-portfolio`: `14 src/` + `1 tests/` = `6,647 LOC` (`21` offline Rust tests); 3-place Python surface synced (`155` classes + `4` functions = `161` exports); all `8` `Portfolio*` classes repaired; full CI pytest suite passes under `sys.meta_path` optional-dep blocker (**185 + 2 = 187 passed**); `make check && make test && make demo` green. |

## Consequences

- **Expected Benefits**:
  - Eliminates dead placeholder shells and broken math from Depth-2 `alfars-portfolio`, unloading `alfars-book` physically to achieve an ultra-lean **3 prod / 0 dev** dependency profile (`alfars-core`, `alfars-contracts`, `serde`) with zero solver or L1 compile-time overhead.
  - Consolidates **4 scattered pure Depth-2 math primitives (`~591 LOC`, 17 sites)** out of `alfars-executor` and `alfars-lab` into a single audited, market-agnostic 8-module core DAG, eliminating threshold drift (`1e-9` vs. `1e-12`) and verbatim copy-paste (`max_lots_for_cap_pp`).
  - Cleanly separates market-agnostic portfolio math from CN-LOB T4 persistence/wire records via policy-guarded `legacy::t4`, drains 6 unpinned types out of `alfars-contracts::legacy` immediately, and defines an explicit, cycle-free handoff to ADR-015 (`alfars-executor`) to empty `alfars-contracts::legacy`.
  - Locks `alfars-portfolio` as the **9th / 21** 7/7 `[strict_lint_ratchet]` crate, adds external API contract testing (`public_api_contract.rs`), repairs and expands the 3-place Python surface, and establishes independent numerical verification via pure-NumPy `portfolio_rebalance_oracle.py`.
- **Trade-offs & Risks**:
  - **Two-phase L0 `alfars-contracts::legacy` drain**: Only 6 of 30 types can leave `alfars_contracts::legacy::portfolio_t4_dto` in ADR-014 because L1 `alfars-data::legacy::execution` pins the other 24 types. Accepting this staged boundary avoids an illegal L1 → L2 cycle and keeps ADR-014 focused strictly on Depth-2 planning while setting up ADR-015 (`alfars-executor`) for full L0 retirement.
  - **Cross-crate refactor touchpoints across `alfars-executor`, `alfars-lab`, `alfars-diag`, and `alfars-py`**: Moving T4 types into `legacy::t4`, draining 6 types out of L0, and replacing 17 scattered math sites touches multiple downstream crates; mitigated by caller-first Phase 0B specs, staged vertical slicing, and mechanical `tools/check_policy.py` verification.
  - **Threshold unification (`1e-9` vs. `1e-12`)**: Converging drifted deadzone full-exit thresholds across `nav_account.rs`, `pipeline_runner.rs`, and `pseudo_prod_intraday.rs` requires regression verification against existing deterministic backtest fixtures and `portfolio_rebalance_oracle.py` during Stage 2.

### Verified Baseline vs. Implemented Architectural Metrics (Stages 1–3 Complete)

| Metric | Pre-ADR-014 Baseline (Verified, `a59c0f8`) | Post-ADR-014 Implemented (Verified, Stages 1–3 Complete) |
|---|---|---|
| `crates/alfars-portfolio` Footprint & Layout | `15` `src/` files (`4,461 LOC` = `3,620` prod + `841` unit-test) + `0` `tests/` files; `0` `mod.rs`, `0` `#[path]`, **`1` `pub use *`** (`src/t4.rs:3`); `31/86` `pub` items & `~28` `pub` methods had `0` external callers | **`14` `src/` files (`6,342 LOC` = `4,761` prod + `1,581` unit-test) + `1` `tests/public_api_contract.rs` (`305 LOC`) = `6,647` total LOC**; `0` `mod.rs`, `0` `#[path]`, **`0` `pub use *`**; all `31` dead `pub` items & `~28` dead methods deleted; `4` pure Depth-2 math groups (`17` sites, `-674` deleted / net `-236 LOC`) absorbed from `alfars-executor` & `alfars-lab`; **`0`** zero-caller new `pub` symbols |
| Internal Module Graph | Unstructured flat layout; root re-exported `alfars_contracts::legacy::portfolio_t4_dto::*`; `error.rs` aliased L0 legacy error; dead shells mixed with T4 records | **0 internal cycles**: strict **8-module core DAG** (`error`, `semantics` pure leaves; `target` → `{error, semantics}`; `{rounding, valuation, deadzone, blend}` → `error`; `planning` → `{error, semantics, target, rounding, valuation, deadzone}`) + one-way `legacy::t4` → `{blend, target, error}` |
| Production & Dev Dependencies | **`7` prod deps** (`alfars-contracts`, `alfars-core`, `alfars-book` [dead `align.rs`/`tests.rs` only, dragging transitive `alfars-risk`/`clarabel`/`amd`/`nalgebra`], `serde`, `sha2`, unused `chrono`, unused `serde_json`) + **`2` unused dev deps** (`approx`, `proptest`); `0` L1 deps; `alfars-diag` depended on `alfars-portfolio` | **`3` prod deps** (`alfars-core`, `alfars-contracts`, `serde`) + **`0` dev deps**; **`alfars-book` physically unloaded** (preserves logical Depth 2 in `unidirectional_pipelines`), `sha2` replaced by L0a `Sha256Sink`, **0 L1 deps**, **0 solver deps**; `alfars-diag` dropped `alfars-portfolio` (imports L0b `NetPositionView` directly) |
| Legacy Quarantine & L0 Drain | `30` types (`1,638 LOC`) in `alfars_contracts::legacy::portfolio_t4_dto` re-exported at crate root; `"CN"` (`t4_target.rs:170`), `MarketTz::Utc` (`t4_target.rs:210`), and `*_cny` fields exposed unquarantined | Core 100% free of `alfars_contracts::legacy`, `"CN"`, and `*_cny`; **`6` zero-`alfars-data` types drained from L0 into `legacy::t4`** (`portfolio_t4_dto.rs` `1,611 LOC`, `24` L0-pinned types handed off to ADR-015); `legacy::t4` policy-guarded (`["alfars-executor", "alfars-lab", "alfars-py"]`, `0` root re-exports, **`23` locked core nominal types** in `legacy_forbid_inherent_impls`, one-way delegation to core `blend`) |
| Safety Ratchet, Offline CI, Oracles & Python Surface | `#![forbid(unsafe_code)]`, not in `[strict_lint_ratchet]`; `1` prod `.expect()`, `4` bare `#[allow]`, `4` `std::fs` tests; `20` `--lib` / `0` `--test '*'` CI tests; `8` `Portfolio*` Python classes with `0` docstrings/`__repr__`, `.pyi` & `YYYYMMDD` gaps, `0` offline Python tests, `0` oracle | `#![forbid(unsafe_code)]` + **`[strict_lint_ratchet]` (7/7 lints, `9/21` locked crates)**; `0` prod `.unwrap()`/`.expect()`/bare `#[allow]`/`std::fs` tests; **`16` `--lib` + `5` `--test public_api_contract` = `21`** offline Rust CI tests; 3-place synced Python surface (`alfars.blend_sleeves`, `alfars.plan_portfolio_rebalance`, all `8` `Portfolio*` classes repaired + `test_portfolio_core.py` `424 LOC`); independent pure-NumPy **`portfolio_rebalance_oracle.py`** (`1,028 LOC`, `0` optional deps, verified under `sys.meta_path` import blocker in CI) |
