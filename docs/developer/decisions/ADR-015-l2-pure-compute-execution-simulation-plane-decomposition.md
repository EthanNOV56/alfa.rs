# ADR-015: First-Principles L2 Pure-Compute Execution Simulation, Settlement & Matching Plane (`alfars-executor`) Decomposition, `alfars-expr` Exit, Cross-Workspace Absorption & Quarantine

Status: Accepted (Phase 0A Architecture — Implementation Pending; amends [ADR-001](ADR-001-layered-rust-workspace.md), [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md), [ADR-007](ADR-007-l0-core-contracts-decomposition.md), and [ADR-008](ADR-008-l1-data-plane-decomposition.md); coordinates with [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md) through [ADR-014](ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md))

## Problem

With L0 decomposed into three strict crates ([ADR-007](ADR-007-l0-core-contracts-decomposition.md)), L1 split into two bidirectionally independent planes (`alfars-data` under [ADR-008](ADR-008-l1-data-plane-decomposition.md) and `alfars-persistence` under [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md)), and the first five L2 crates decomposed (`alfars-expr` under [ADR-010](ADR-010-l2-pure-compute-expression-plane-decomposition.md), `alfars-strat` under [ADR-011](ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md), Depth-0 `alfars-risk` under [ADR-012](ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md), Depth-1 `alfars-book` under [ADR-013](ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md), and Depth-2 `alfars-portfolio` under [ADR-014](ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md)), Route B refactoring (`alfars-expr → alfars-strat → alfars-risk → alfars-book → alfars-portfolio → alfars-executor → alfars-diag`) advances to Depth-3 **`crates/alfars-executor`** — the workspace's execution simulation, account settlement, fee/tradability modeling, and order-book matching plane sitting immediately downstream of `alfars-portfolio`.

A first-principles baseline audit of `crates/alfars-executor` at commit `80fc9d9` (**`29` `src/` files / `35,745` Rust LOC** comprising `20,281` production + `15,464` unit-test LOC, plus **`3` `tests/*.rs` files / `1,467` LOC** [`executor_features.rs`, `nav_account_lot_rounding.rs`, `wave5_contracts.rs`] = **`37,212` total Rust LOC**; `0` `mod.rs`, `0` `pub use *`, **`7` `#[path]` attributes** across `serial_matrix.rs`, `share_exchange.rs`, and `share_exchange_tests.rs`) exposes six severe structural defects:

1. **Four production dependency cycles & non-standard `#[path]` sprawl**:
   - Excluding `lib.rs`, **four distinct production SCC cycles** exist across the module graph:
     1. `{account, broker, facts, order}`;
     2. `{algo, cost, matching}`;
     3. `{research, serial_matrix}`;
     4. `{lob_engine, lob_experiment}`.
   - Through `lib.rs`, these collapse into an **8-node strongly connected component**, while **7 `#[path]` attributes** scatter `controlled_session.rs`, `controlled_exchange.rs`, `share_exchange.rs`, `share_exchange_result.rs`, and their test files across the root directory instead of standard Rust 2024 module trees.
2. **Massive zero-caller dead surface & completely broken `--lib` unit tests**:
   - **Five entire modules have zero external production callers**: `algo.rs` (`930` LOC), `lob.rs` (`333` LOC), `reconcile.rs` (`159` LOC), `facts.rs` (`59` LOC), and `broker.rs` (`69` LOC).
   - Across active modules, **~30+ additional `pub` items have zero external production callers**: `order.rs` (`19` items including `OrderManager`, `CancelReplaceRequest`, `InFlightView`, `FreezeEntry`/`FreezeKind`), `matching.rs` (`11` items plus `25` `#[allow(dead_code)] // DEBT-040`), `research.rs` (`7` items including `run_cv`, `FoldSpec`, `FoldResult`, `CVReport`, `Checkpoint`), `cost.rs` (`CostKind`, `CostLineItem`), `account.rs` (`5` dead contract re-exports plus zero-caller methods), `gpu_t1.rs` (`gpu_t1_original`, `GpuT1::synchronize`), `portfolio_t4.rs` (`6` internal `pub` structs), `serial_matrix.rs` (`5` dead wrappers), and `lob_experiment.rs` (`run_case_with_limits`, `run_matching`).
   - `cargo test -p alfars-executor --lib` **fails to compile with `44` compiler errors** (missing `arrow` dev-dependency in `share_exchange_tests.rs:6`, broken `#[cfg(test)]` vs. `test-support` cross-crate calls into `alfars-data`, stale `TradingDate::date()`, `6` missing `tests/golden/*.json` `include_str!` paths, and an unused variable in `algo.rs:677`) — leaving **~212 unit tests completely excluded** from `Makefile` and CI.
3. **Heavy dependency bloat & five simultaneously consumed legacy allowlists**:
   - `crates/alfars-executor/Cargo.toml` carries **17 production dependencies** — including **6 completely unused production dependencies** (`ahash`, `ndarray`, `num-bigint`, `num-integer`, `num-traits`, `rayon`), `parquet` (**0 production uses**, referenced solely in a local-lake `#[cfg(test)]` test inside `lib.rs`), `alfars-expr` (used **solely for 5 passive legacy DTOs** in `alfars_expr::legacy::qcut`), and `sha2` (only `2` production sites replaceable by L0a `alfars_core::codec::canonical_json::Sha256Sink`) — plus **5 dev dependencies** of which **3 are completely unused** (`approx`, `proptest`, `rand`).
   - `alfars-executor` occupies **5 separate `tools/policy.toml` legacy quarantine allowlists**: `alfars_contracts::legacy`, `alfars_data::legacy::execution`, `alfars_data::legacy::research`, `alfars_expr::legacy::qcut`, and `alfars_portfolio::legacy::t4`.
4. **Severe lint, panic-safety & unchecked-GPU debt**:
   - `alfars-executor` is not yet locked in `tools/policy.toml [strict_lint_ratchet]`. It carries **`35` production `.expect()` calls**, **`3` production `unreachable!` macros**, **`93` bare `#[allow(...)]` attributes** (`0` with `reason = "..."`), and **`1` `unreachable_pub`** (`controlled_session.rs:54`).
   - Two `unsafe` blocks exist (both CUDA kernel launches inside optional `#[cfg(feature = "gpu")] src/gpu_t1.rs`, audited in `tools/policy.toml [unsafe_audit.allowed_files]`), yet `lib.rs` lacks `#![deny(unsafe_code)]`, and CI never checks `--features gpu`.
5. **Stranded execution compute across L3 `alfars-lab`, L1 `alfars-data`, and L0 `alfars-contracts`**:
   - **L3 `alfars-lab` (`~3,527` prod + `192` test LOC of stranded pure execution code)**:
     - `alfars-lab/src/pipeline_runner.rs:2928–3641` (**`~714` prod LOC**) holds verbatim duplicates of `nav_account.rs` continuous/lot/signed/minimum-commission/`GreedyTopup` settlement kernels;
     - `alfars-lab/src/pseudo_prod_intraday.rs:36–337, 1888–4341` (**`~2,563` prod + `192` test LOC**) holds a pure, zero-Arrow, zero-`alfars-data`, zero-FS intraday snapshot & FIFO MBO `LimitOrderBook` matching engine (while its Arrow/Parquet data loader `L338–1887` belongs in L3);
     - `alfars-lab/src/{t2_weights.rs, pipeline_runner.rs}` (**`~250+` prod LOC**) duplicates PIT statutory fee schedules (`FeeSchedule`) and limit-lock tradability rules (`LimitRule`, `ashare_board_limit_thresholds`, panel tradability derivation).
   - **L1 `alfars-data/src/legacy/execution/` (`12,949` LOC total)**: **`1,430` LOC are immediately drainable** (`execution_rules.rs` `457` LOC has zero I/O and zero `alfars-data` callers; `lob_experiment.rs` `941` LOC splits cleanly into `200` LOC pure DTOs for `alfars-executor` and `572` LOC `.7z`/`tar`/GBK archive reader whose sole production caller is L4 `alfars-cli`; `LegacyExecutionMasterExt` `32` LOC and broken pre-split `crate::executor::portfolio_t4` tests are dead weight), alongside a duplicate `TradableState` (`account_market.rs:122` vs. `serial_matrix.rs:139`).
   - **L0 `alfars-contracts::legacy/` (`47` types, `1,890` LOC across `exec_decls.rs` + `portfolio_t4_dto.rs`)**: **`4` types are immediately drainable** (`ExecError` → `alfars-executor::error`, `BacktestReport` → promoted to L0b `alfars-contracts::trading::exec`, `PortfolioMarketChunkId` → `alfars-data::legacy::execution::lob_replay`, and `PortfolioRuleSnapshotId` → `alfars-portfolio::legacy::t4` once `execution_rules.rs` exits `alfars-data`). The remaining **43 types** remain pinned by `AssembledDataEnv::capture_portfolio_market_replay` until a subsequent L3 `alfars-lab` refactor decouples T4 data capture.
6. **Stub benchmark, missing standalone Python compute entrypoints, zero independent oracle & inaccurate user guide**:
   - `crates/alfars/benches/executor_matching.rs` is a **24-line no-op stub** that constructs `MatchingDecl` / `BarPathDecl` without running any matching engine; `crates/alfars/benches/executor_matrix_screen.rs` invokes `#[doc(hidden)] t1_nav_flat_bench` (which contains a production `.expect()`).
   - The Python `alfars` surface exposes zero standalone pure-compute execution functions; existing classes (`ExecutionSpec`, `ExecConfig`, `ReconcileConfig`, `BacktestConfig`, `FactorScreenConfig`, `BacktestRunRecord`, `BacktestFill`, `BacktestDailySnapshot`, `BacktestResidual`, `Fill`, etc.) suffer from validation gaps, missing `__repr__`/docstrings, `.pyi` inaccuracies, and bare `#[allow]` attributes.
   - There is **zero independent pure-NumPy/stdlib execution oracle** in `py-alfars/tests/oracles/` (`t1_backtest_oracle.py` is absent), and [`docs/user-guide/execution-and-backtest.md`](../../user-guide/execution-and-backtest.md) contains **4 concrete factual errors**.

## Decision

Decompose L2 Depth-3 `alfars-executor` into a clean two-tier boundary: a **strictly pure-compute, zero-L1-dependency, zero-`alfars-expr`, acyclic 8-module Rust 2024 core execution plane** (`error`, `tradability`, `cost`, `account`, `nav_account`, `intraday`, `t1`, and optional `#[cfg(feature = "gpu")] gpu_t1`) backed by a **policy-quarantined `legacy/` boundary** (`legacy::{matching, research, serial_matrix, account_matrix, portfolio_t4, lob_experiment}`) that isolates all remaining `alfars-data`-bound T1/T2/T3/T4/Research/LOB-experiment harnesses until L3 `alfars-lab` decouples them. Direct-delete all `5` zero-caller modules and `~30+` dead items, completely drop `alfars-expr` (exiting `alfars_expr::legacy::qcut` `4 → 3` crates) alongside `8` other unused/redundant production dependencies and `3` unused dev dependencies, immediately drain `4` L0 types out of `alfars-contracts::legacy` and `~1,430` LOC out of `alfars-data::legacy::execution`, vertically absorb **`~3,527` prod LOC** (+ `192` test LOC) of pure execution math out of L3 `alfars-lab` (`Replace-Don't-Append`), lock `alfars-executor` as the **10th** 7/7 `[strict_lint_ratchet]` crate under `#![deny(unsafe_code)]` with sole audited `gpu_t1.rs`, revive offline `--lib` CI coverage, replace the stub matching benchmark, expand and repair the 3-place Python execution surface, and deliver an independent offline pure-NumPy/stdlib execution oracle (`t1_backtest_oracle.py`).

### 1. Pure-Compute Zero-L1 Acyclic Core DAG & Direct 0-Caller Deletion (D1)

- **Clean quantitative pipeline separation**:
  - `alfars-expr` (label-free factors) → `alfars-strat` (supervised alpha models) → `alfars-risk` (ex-ante risk & style models) → `alfars-book` (single-book weight construction) → `alfars-portfolio` (multi-book blending, MTM valuation, weight deadzone, canonical lot rounding & parent rebalance planning) → **`alfars-executor` (execution simulation: tradability/limit-locks, PIT fee/slippage models, account state, compounding NAV settlement, intraday snapshot & FIFO MBO `LimitOrderBook` matching, and CPU/GPU T+1 matrix NAV kernels)** → `alfars-diag` (read-only ex-post analytics).
- **Direct-delete all zero-external-production-caller modules & items**:
  - Delete all **5 entire zero-caller modules** directly: `algo.rs` (`930` LOC), `lob.rs` (`333` LOC), `reconcile.rs` (`159` LOC), `facts.rs` (`59` LOC), and `broker.rs` (`69` LOC).
  - Delete all **~30+ zero-caller `pub` items** across surviving modules: `19` items in `order.rs` (`OrderManager`, `CancelReplaceRequest`, `InFlightView`, `FreezeEntry`/`FreezeKind`, etc.; active L0 contract enums/IDs live in `alfars-contracts`), `11` items + `25` `#[allow(dead_code)] // DEBT-040` in `matching.rs`, `7` items in `research.rs` (`run_cv`, `FoldSpec`, `FoldResult`, `CVReport`, `Checkpoint`, etc.), `CostKind`/`CostLineItem` in `cost.rs`, `5` dead contract re-exports + zero-caller methods in `account.rs`, `gpu_t1_original` & `GpuT1::synchronize` in `gpu_t1.rs`, `6` internal `pub` structs in `portfolio_t4.rs`, `5` dead wrappers in `serial_matrix.rs`, and `run_case_with_limits`/`run_matching` in `lob_experiment.rs`.
- **Strictly acyclic 8-module Rust 2024 core DAG (`0` cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, zero `alfars-data`, zero `alfars-expr`, zero `alfars_contracts::legacy`, zero `parquet`, zero `std::fs`)**:
  - **`error`** (pure leaf, `0` internal deps): native `ExecError` drained out of `alfars-contracts::legacy::exec_decls`.
  - **`tradability`** (pure leaf, `0` internal deps): unified `TradableState` (retiring the duplicate in `alfars-data::legacy::execution::account_market`), `LimitRule`, `ashare_board_limit_thresholds`, `resolve_effective_limit_rule`, and pure panel tradability derivation.
  - **`cost`** (`→ error`): `CostModelId`, `CostConfig`, `MatrixCostDecl`, `T1CostDecl`, `FactorCostProfile`, `NavSlippageModel`, `NavFeeParams`, `compute_fill_cost`, `FeeSchedule` (`Constant`, `CnAsharePit`, `CnCbPit`), `CommissionAndExtraRates`, and PIT statutory rate resolvers.
  - **`account`** (`→ error`): `Account`, `AccountId`, `AccountState`, `CashBook`, `PositionBook`, `PositionLot`, `AccountSnapshot`, `to_tiered_snapshot`, `to_account_snapshot`, and `apply` — completely severed from `order`/`broker`/`facts`.
  - **`nav_account`** (`→ {error, cost, tradability}` + `alfars-portfolio`): unified continuous & integer-lot compounding NAV settlement with `sell_before_buy: bool`, signed continuous/lot steps, `GreedyTopup`, `run_nav_account_weights`, and `run_nav_account_closed_loop` (replacing all `~714` LOC duplicated in `alfars-lab/src/pipeline_runner.rs`).
  - **`intraday`** (`→ {error, cost, tradability}` + `alfars-portfolio`): pure intraday snapshot & FIFO MBO `LimitOrderBook` matching, fill trimming, `GreedyTopup`, 2-leg futures roll, and `run_intraday_replay` (absorbing `~2,563` prod + `192` test LOC from `alfars-lab/src/pseudo_prod_intraday.rs`).
  - **`t1`** (`→ {error, cost}`): `NavMode`, `T1Nav`, `T1FreezeEvent`, `t1_nav`, and panic-free `t1_nav_flat_core` (extracted out of `research.rs`).
  - **`gpu_t1`** (`#[cfg(feature = "gpu")] → {error, cost}`): sole audited `unsafe` file in `alfars-executor` under `#![deny(unsafe_code)]`, reasoned `#[allow(unsafe_code, reason = "...")]` on the `2` CUDA launch blocks, exclusively isolating `cudarc` within L2 (with dead `gpu_t1_original` & `GpuT1::synchronize` deleted).

#### Target Core Topology (ADR-015 — Phase 0A, Implementation Pending)

```mermaid
flowchart TB
    subgraph CORE["L2 Core · alfars-executor (Acyclic 8-Module Rust 2024 DAG · Zero L1 / Zero alfars-expr / Zero Disk IO · #![deny(unsafe_code)])"]
        err["error (Native ExecError Drained from L0 · Pure Leaf)"]
        trad["tradability (Unified TradableState · LimitRule · Board Limit Thresholds · Panel Tradability · Pure Leaf)"]
        cost["cost (CostConfig · MatrixCostDecl · T1CostDecl · NavFeeParams · FeeSchedule PIT Statutory Resolvers)"]
        acct["account (Account · AccountState · CashBook · PositionBook · PositionLot · TieredAccountSnapshot · apply)"]
        nav["nav_account (Continuous & Lot NAV Settlement · sell_before_buy · Signed Steps · GreedyTopup)"]
        intra["intraday (Pure Snapshot & FIFO MBO LimitOrderBook · Fill Trimming · GreedyTopup · 2-Leg Futures Roll)"]
        t1["t1 (NavMode · T1Nav · T1FreezeEvent · t1_nav · Panic-Free t1_nav_flat_core)"]
        gpu["gpu_t1 (Optional gpu Feature · Isolated cudarc · Sole Audited unsafe File)"]

        cost --> err
        acct --> err
        nav --> err
        nav --> cost
        nav --> trad
        intra --> err
        intra --> cost
        intra --> trad
        t1 --> err
        t1 --> cost
        gpu --> err
        gpu --> cost
    end

    subgraph LEGACY["alfars-executor::legacy (Policy-Quarantined · Zero Core Back-Edges · Zero Root Re-Exports · 0 #[path] · 0 mod.rs)"]
        leg_m["legacy::matching (Bar/Tick Matching & ExecSession Harness)"]
        leg_r["legacy::research (ResearchMode · Slice/MarketInput Runners · Zero alfars-expr)"]
        leg_sm["legacy::serial_matrix (Date-Serial Matrix · Controlled Session/Exchange · Share Exchange · Zero alfars-expr)"]
        leg_am["legacy::account_matrix (Account Backtest Records & Matrix Drivers)"]
        leg_t4["legacy::portfolio_t4 (T4 LOB Execution · Absorbed execution_rules.rs)"]
        leg_lob["legacy::lob_experiment (LOB Replay Harness · lob_engine · Absorbed 200-LOC Pure DTOs)"]
    end

    subgraph UP_CORE["Core Upstream Deps (Zero L1 · Zero alfars-expr)"]
        l2_port["L2 Depth-2 alfars-portfolio (valuation · deadzone · rounding · planning · TargetPosition)"]
        l0b["L0b alfars-contracts (Fill · OrderSide · TieredAccountSnapshot · Promoted BacktestReport · ShareExchangeTerms)"]
        l0a["L0a alfars-core (InstrumentId · TradingDate · Timestamp · MarketTz · Sha256Sink)"]
    end

    subgraph UP_LEG["Legacy-Only Upstream Deps (Strictly Forbidden in Core)"]
        l1_data["L1 alfars-data (legacy::execution / legacy::research Market Replay & Views)"]
        l2_port_leg["L2 alfars-portfolio::legacy::t4 (Quarantined T4 Records & 43 L0-Pinned DTOs)"]
    end

    LEGACY --> CORE
    CORE --> l2_port
    CORE --> l0b
    CORE --> l0a
    LEGACY --> l1_data
    LEGACY --> l2_port_leg
    LEGACY --> l0b
    LEGACY --> l0a
```

### 2. Policy-Quarantined `legacy/` Boundary, `alfars-expr` Exit, L0/L1 Drain & Dependency Diet (D2)

- **Policy-quarantined `alfars-executor::legacy/*` (`tools/policy.toml [architecture.legacy_quarantine]`)**:
  - Confine all `alfars-data`-bound T1/T2/T3/T4/Research/LOB-experiment harnesses strictly inside six Rust 2024 quarantined submodules under `legacy.rs`:
    1. `alfars_executor::legacy::matching`
    2. `alfars_executor::legacy::research`
    3. `alfars_executor::legacy::serial_matrix` (absorbing `controlled_session.rs`, `controlled_exchange.rs`, `share_exchange.rs`, `share_exchange_result.rs` as standard Rust 2024 child modules — eliminating all `7` `#[path]` attributes)
    4. `alfars_executor::legacy::account_matrix`
    5. `alfars_executor::legacy::portfolio_t4` (absorbing `execution_rules.rs` from `alfars-data`)
    6. `alfars_executor::legacy::lob_experiment` (merging `lob_engine` as an acyclic submodule to break `{lob_engine, lob_experiment}` and absorbing the `200` LOC pure DTOs from `alfars-data`)
  - **Mechanical guardrails**: zero `core → legacy` back-edges, zero crate-root re-exports of legacy modules, `0` `#[path]`, `0` `mod.rs`, per-submodule `tools/policy.toml [architecture.legacy_quarantine]` allowlists matching active downstream callers only, and `tools/policy.toml [architecture.legacy_forbid_inherent_impls]` locking every core nominal type in `alfars-executor`.
- **Complete `alfars-expr` & `alfars_expr::legacy::qcut` exit (`4 → 3` crates)**:
  - Replace the `5` passive `alfars_expr::legacy::qcut` DTOs referenced in `legacy::{research, serial_matrix}` with thin executor-owned carriers adapted at the L3 boundary in `alfars-lab/src/scheduler.rs`.
  - Remove `alfars-expr` completely from `crates/alfars-executor/Cargo.toml` and remove `"alfars-executor"` from `tools/policy.toml`'s `"alfars_expr::legacy::qcut"` allowlist (`4 → 3` crates: `alfars-diag`, `alfars-lab`, `alfars-py`).
- **Immediate 4-type L0 `alfars-contracts::legacy` drain & explicit L3 handoff**:
  - Drain **4 types** out of `alfars_contracts::legacy` (`47` types, `1,890` LOC baseline):
    1. `ExecError` → native `alfars-executor::error::ExecError`;
    2. `BacktestReport` → promoted to clean L0b `alfars-contracts::trading::exec`;
    3. `PortfolioMarketChunkId` → `alfars-data::legacy::execution::lob_replay`;
    4. `PortfolioRuleSnapshotId` → `alfars-portfolio::legacy::t4` (unblocked once `execution_rules.rs` exits `alfars-data`).
  - Document and accept the **L3 handoff for the remaining `43` types**: they remain pinned by `AssembledDataEnv::capture_portfolio_market_replay` in L1 `alfars-data::legacy::execution` (which cannot depend upward on L2) until a subsequent L3 `alfars-lab` refactor decouples T4 market-replay capture.
- **Immediate ~1,430 LOC drain out of L1 `alfars-data::legacy::execution` (`12,949` LOC baseline)**:
  - Move `execution_rules.rs` (`457` LOC; zero I/O, zero `alfars-data` callers) into `alfars-executor::legacy::portfolio_t4`.
  - Split `lob_experiment.rs` (`941` LOC) into `200` LOC pure DTOs → `alfars-executor::legacy::lob_experiment` and `572` LOC `.7z`/`tar`/GBK archive reader → sole production caller `crates/alfars-cli`, deleting both files from `alfars-data`.
  - Delete `LegacyExecutionMasterExt` (`32` LOC) and broken pre-split `crate::executor::portfolio_t4` test code in `alfars-data`.
  - Retire the duplicate `TradableState` (`alfars-data/src/legacy/execution/account_market.rs:122` vs. `serial_matrix.rs:139`) onto core `tradability::TradableState` (or clean L0/legacy alignment without duplicate semantics), and swap `share_exchange_result.rs` from `alfars_data::legacy::research::ShareExchangeTerms` to clean L0b `alfars_contracts::market::corporate_actions::ShareExchangeTerms`.
- **Dependency diet (`17 prod / 5 dev` → `8 prod / ≤2 dev`)**:
  - Drop **9 production dependencies**: 6 completely unused (`ahash`, `ndarray`, `num-bigint`, `num-integer`, `num-traits`, `rayon`), test-only `parquet`, `alfars-expr`, and `sha2` (replaced at its 2 production sites by L0a `alfars_core::codec::canonical_json::Sha256Sink`).
  - Drop **3 unused dev dependencies**: `approx`, `proptest`, `rand`.
  - Retain strictly `alfars-core`, `alfars-contracts`, `alfars-portfolio`, `alfars-data` (quarantined exclusively to `legacy/`), `chrono`, `serde`, `serde_json`, and optional `cudarc` behind `gpu` (`8` prod deps total, `0` L1 deps in core) plus at most `2` dev deps (`alfars-data[test-support]` for legacy harnesses and `tempfile` for `wave5_contracts.rs`).

### 3. Vertical Cross-Workspace Absorption from L3 `alfars-lab` (~3,527 Prod LOC, Replace-Don't-Append) & Scope Boundaries (D3)

Absorb three major pure-compute execution capability clusters vertically out of L3 `alfars-lab` (**`~3,527` prod + `192` test LOC**), replacing all original implementations in place in Stage 2:

| # | Source Capability Replaced in L3 `alfars-lab` | Target Module in `alfars-executor` | Convergence Outcome |
|---|---|---|---|
| **1** | **PIT statutory fee schedules & limit-lock tradability rules** (`FeeSchedule`, `CommissionAndExtraRates`, `LimitRule`, `ashare_board_limit_thresholds`, panel tradability evaluator in `alfars-lab/src/{t2_weights.rs, pipeline_runner.rs}`, `~250+` prod LOC) | `cost` + `tradability` | Single authoritative owner of PIT statutory fee schedules (`Constant`, `CnAsharePit`, `CnCbPit`) and board/regime limit-lock tradability across T1/T2/NAV/intraday runners |
| **2** | **Duplicated compounding NAV settlement & `GreedyTopup` kernels** (continuous, integer-lot, signed continuous/lot, min-commission, `sell_before_buy`, and `GreedyTopup` steps in `alfars-lab/src/pipeline_runner.rs:2928–3641`, `~714` prod LOC) | `nav_account` | Deletes ~714 LOC of verbatim settlement duplication from L3 `pipeline_runner.rs`; unifies daily account backtesting on one audited settlement engine consuming Depth-2 `alfars-portfolio` primitives |
| **3** | **Pure intraday snapshot & FIFO MBO `LimitOrderBook` matching engine** (snapshot matching, FIFO MBO order book, fill trimming, `GreedyTopup`, 2-leg futures roll, and `run_intraday_replay` in `alfars-lab/src/pseudo_prod_intraday.rs:36–337, 1888–4341`, `~2,563` prod + `192` test LOC) | `intraday` | Lifts the entire pure zero-Arrow/zero-FS matching engine into L2 Depth-3 `alfars-executor` while leaving the Arrow/Parquet `load_intraday_match_index` loader (`L338–1887`) cleanly in L3 `alfars-lab` |

- **Explicitly Reserved for L3 `alfars-lab` & L1 `alfars-data` (Must NOT Enter `alfars-executor` Core)**:
  - `alfars-lab/src/pseudo_prod_intraday.rs:338–1887` (`load_intraday_match_index` Arrow/Parquet data loader);
  - `alfars-lab/src/pipeline_runner.rs` cache orchestration, `account_backtest.rs`, `portfolio_run.rs`, `paper.rs`, and `scheduler.rs` workflow orchestration;
  - `alfars-data/src/legacy/execution/{account_market.rs, lob_replay.rs, portfolio_pricing.rs}` physical L1 I/O & replay capture (until L3 `alfars-lab` decouples T4 data capture and empties the remaining 43 L0-pinned types).
- **Explicitly Rejected from `alfars-executor` (Owned by Downstream L2 Depth-4 `alfars-diag`, ADR-016)**:
  - Ex-post performance summarization (`summarize_backtest*`), quantile-spread/IC analytics, and post-trade diagnostic reporting — owned strictly by Depth-4 `alfars-diag` (maintaining strict ex-ante/execution vs. ex-post separation).

### 4. 10th 7/7 `[strict_lint_ratchet]` Crate, Revived Offline `--lib` CI Tests & Zero-Debt Safety (D4)

- **Zero-debt panic safety & `#![deny(unsafe_code)]`**:
  - Eliminate all **`35` production `.expect()`**, all **`3` production `unreachable!`**, all **`93` bare `#[allow(...)]`** (removing dead allows or supplying explicit `reason = "..."`), and the `1` `unreachable_pub` (`controlled_session.rs:54`).
  - Enforce `#![deny(unsafe_code)]` at `crates/alfars-executor/src/lib.rs`, confining `unsafe` solely to the `2` CUDA kernel launch blocks inside `#[cfg(feature = "gpu")] src/gpu_t1.rs` with explicit `#[allow(unsafe_code, reason = "...")]` and `// SAFETY:` proofs (matching `tools/policy.toml [unsafe_audit.allowed_files]`).
  - Lock `"crates/alfars-executor/src/lib.rs"` into `tools/policy.toml [strict_lint_ratchet]` as the **10th / 21** locked workspace crate (**7/7 required lints**).
- **Revived offline `--lib` CI coverage & external contract suite**:
  - Fix all **`44` `--lib` compiler errors** (drop missing `arrow` dependency in `share_exchange_tests.rs`, fix cross-crate `#[cfg(test)]` vs. `test-support` calls, fix stale `TradingDate::date()`, replace broken `tests/golden/*.json` `include_str!` calls, delete dead `algo.rs`), and isolate/gate any local-lake disk tests so the entire `--lib` suite runs 100% offline.
  - Add an external contract suite `crates/alfars-executor/tests/public_api_contract.rs` and wire `cargo test -p alfars-executor --lib` alongside `--test public_api_contract` into `Makefile` and `.github/workflows/ci.yml`.

### 5. Real Benchmarks, Synchronized Python Surface, Pure-NumPy Oracle & Living Docs (D5)

- **Real execution Criterion benchmarks & GPU feature check**:
  - Replace the 24-line no-op stub `crates/alfars/benches/executor_matching.rs` with real Criterion benchmarks covering core `nav_account` settlement, `intraday` snapshot & FIFO MBO `LimitOrderBook` matching, and `t1_nav` evaluation.
  - Update `crates/alfars/benches/executor_matrix_screen.rs` to call the panic-free core `t1::t1_nav_flat_core` (retiring `#[doc(hidden)] t1_nav_flat_bench` and its production `.expect()`).
  - Document and verify `--features gpu` build/check health for `gpu_t1.rs` (when CUDA toolchain is available / feature-gated compile verification).
- **Synchronized 3-place Python execution surface (`crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, `py-alfars/alfars/__init__.pyi`)**:
  - Expose lightweight stateless pure-compute execution entrypoints **`alfars.simulate_nav_backtest`** and **`alfars.evaluate_t1_nav`** synced across all three files.
  - Repair existing Python execution classes (`ExecutionSpec`, `ExecConfig`, `ReconcileConfig`, `BacktestConfig`, `FactorScreenConfig`, `BacktestRunRecord`, `BacktestFill`, `BacktestDailySnapshot`, `BacktestResidual`, `Fill`, etc.): add construction-time validation, `__repr__`, docstrings, `.pyi` `Literal`/`str` unions, and reasoned `#[allow]` attributes.
- **Independent pure-NumPy/stdlib reference oracle (`t1_backtest_oracle.py`) & offline CI tests**:
  - Author offline **`py-alfars/tests/oracles/t1_backtest_oracle.py`** using pure NumPy and Python stdlib only (zero `scipy`, zero `pandas`, zero `vectorbt`, zero `alfars` runtime imports) cross-checking T+1 matrix NAV & freeze handling, compounding continuous & integer-lot NAV settlement with PIT fees/slippage/limit-locks/`GreedyTopup`, and intraday FIFO/snapshot fill invariants.
  - Wire offline `py-alfars/tests/test_executor_core.py` and the new execution tests in `py-alfars/tests/test_human_oracles.py` into `Makefile` and CI (verified under the `sys.meta_path` optional-dep blocker).
- **User guide & living documentation closeout**:
  - Fix all **4 concrete factual errors** in [`docs/user-guide/execution-and-backtest.md`](../../user-guide/execution-and-backtest.md) and synchronize all developer architecture, specification, and algorithm docs at Stage 3 closeout.

### 6. Non-Negotiable Structural Invariants

1. **Strict Acyclic 8-Module Core DAG & Rust 2024 Layout**: `error` and `tradability` are pure leaves; `{cost, account}` → `error`; `{nav_account, intraday}` → `{error, cost, tradability}` (+ `alfars-portfolio`); `{t1, gpu_t1}` → `{error, cost}`; `0` internal cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, and **zero `alfars-data`, `alfars-expr`, `alfars_contracts::legacy`, `parquet`, or `std::fs` inside core modules**.
2. **Complete `alfars-expr` Exit & Trimmed Dependency Profile**: `alfars-expr` is removed completely from `crates/alfars-executor/Cargo.toml` (`alfars_expr::legacy::qcut` allowlist shrunk `4 → 3` crates); `ahash`, `ndarray`, `num-bigint`, `num-integer`, `num-traits`, `rayon`, `parquet`, `sha2` (replaced by L0a `Sha256Sink`), `approx`, `proptest`, and `rand` are removed; `alfars-data` is confined strictly to `legacy/*`.
3. **One-Way Policy-Guarded `legacy/` Boundary**: All six `alfars-data`-bound harnesses live strictly under `alfars_executor::legacy::{matching, research, serial_matrix, account_matrix, portfolio_t4, lob_experiment}` with zero `core → legacy` back-edges, zero crate-root re-exports, per-submodule `tools/policy.toml [architecture.legacy_quarantine]` allowlists, and `legacy_forbid_inherent_impls` locking every core nominal type.
4. **Honest Incremental L0/L1 Drain & Single Authoritative Execution Ownership**: `4` unpinned L0 types exit `alfars-contracts::legacy` (`ExecError`, `BacktestReport`, `PortfolioMarketChunkId`, `PortfolioRuleSnapshotId`) and `~1,430` LOC exit `alfars-data::legacy::execution` (`execution_rules.rs`, `lob_experiment.rs`, `LegacyExecutionMasterExt`) without introducing any illegal L1 → L2 back-edge; `alfars-executor` becomes the single authoritative owner of PIT fee schedules, limit-lock tradability, compounding NAV settlement, and pure intraday snapshot/FIFO MBO matching (deleting `~3,527` duplicated/stranded prod LOC from L3 `alfars-lab`).
5. **10th 7/7 `[strict_lint_ratchet]` Crate, `#![deny(unsafe_code)]`, Offline `--lib` CI & Pure-NumPy Oracle**: Zero production `.unwrap()`/`.expect()`/`unreachable!`/bare `#[allow]`/`unreachable_pub`; `unsafe` confined solely to `gpu_t1.rs`'s `2` audited CUDA launch blocks; `cargo test -p alfars-executor --lib` and `tests/public_api_contract.rs` green offline in `Makefile` & CI; real `executor_matching.rs` benchmarks, 3-place synced Python surface, and pure-NumPy `t1_backtest_oracle.py` verified under the optional-dep import blocker.

## Alternatives Rejected

- **Keeping `alfars-expr` in `alfars-executor` for 5 passive `qcut` DTOs**: Forces every build of `alfars-executor` to depend on the 43k-LOC expression engine solely to forward five legacy quantile structs used inside quarantined `research`/`serial_matrix`. Defining thin executor-owned carriers adapted in L3 `alfars-lab/src/scheduler.rs` eliminates `alfars-expr` from `alfars-executor` and shrinks `alfars_expr::legacy::qcut` from 4 crates to 3.
- **Forcing immediate eviction of all 12,949 LOC of `alfars-data::legacy::execution` and all 47 types of `alfars-contracts::legacy` inside ADR-015**: `AssembledDataEnv::capture_portfolio_market_replay` and L1 `account_market.rs`/`lob_replay.rs`/`portfolio_pricing.rs` are directly coupled to Arrow/Parquet disk scans and L3 `alfars-lab` T4 data-capture workflows; moving physical Arrow/Parquet I/O into L2 `alfars-executor` would violate ADR-006/ADR-008 plane separation, while moving the 43 pinned DTOs to L2 would create an illegal L1 → L2 cycle. Draining the `1,430` zero-I/O / CLI-only LOC and `4` unpinned L0 types immediately while isolating the rest behind `legacy/` and handing off the remaining `43` types to L3 `alfars-lab` preserves strict acyclic layering.
- **Retaining the 5 zero-caller dead modules (`algo`, `lob`, `reconcile`, `facts`, `broker`) or ~30+ dead items behind `#[allow(dead_code)]`**: Preserves two production SCC cycles (`{account, broker, facts, order}` and `{algo, cost, matching}`), `25` `DEBT-040` suppressions, and dead compile-time surface (`algo.rs:677` even contributes to the `--lib` compile breakage). Direct deletion eliminates both cycles and dead maintenance burden cleanly.
- **Leaving ~3,527 LOC of pure NAV settlement, intraday MBO matching, fee schedules, and limit-lock rules stranded in L3 `alfars-lab` (or pulling Arrow loader `L338–1887` into L2)**: Leaving them in `alfars-lab` preserves verbatim copy-paste drift between `nav_account.rs` and `pipeline_runner.rs` and traps pure matching logic inside L3 orchestration; conversely, pulling `load_intraday_match_index` (`L338–1887`) into `alfars-executor` would drag `arrow`/`parquet`/FS I/O into core L2. Splitting cleanly at the zero-I/O boundary absorbs all pure compute into L2 while keeping data loading in L3.
- **Imposing `#![forbid(unsafe_code)]` by deleting optional CUDA `gpu_t1.rs` (or leaving `lib.rs` without `unsafe_code` lint)**: Deleting `gpu_t1.rs` drops optional GPU screening parity without cause, while leaving `lib.rs` unguarded permits unreviewed `unsafe` anywhere in 35k LOC. Following [ADR-011](ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md)'s precedent (`#![deny(unsafe_code)]` at crate root + sole audited file `gpu_t1.rs` in `tools/policy.toml [unsafe_audit.allowed_files]` + reasoned `#[allow(unsafe_code, reason = "...")]`) provides strict containment while preserving optional GPU support.
- **Absorbing ex-post `summarize_backtest*` or quantile-bucket diagnostics into `alfars-executor`**: Violates ex-ante/execution vs. read-only ex-post analytics separation; those analytics belong strictly to Depth-4 `alfars-diag` (ADR-016).
- **Pulling `vectorbt`, `pandas`, or `scipy` into `t1_backtest_oracle.py`**: Breaks minimal hermetic offline CI environments; pure NumPy and Python stdlib cleanly express exact T+1 matrix NAV, compounding NAV/lot settlement, fee/limit-lock, and FIFO matching reference oracles with zero optional-package dependencies.

## Staged Vertical Implementation Plan (Stages 1a–3, Implementation Pending)

Implementation will proceed vertically across four stages after Phase 0B specifications (`docs/developer/specifications/l2/alfars-executor/`) and algorithm design notes (`docs/developer/algorithms/l2/alfars-executor/`) are ratified, keeping `make check` and `make test` green at every stage:

| Stage | Scope | Entry Criteria | Exit Criteria |
|---|---|---|---|
| **Stage 1a: Dead-Code Deletion, Dependency Diet, `alfars-expr` Exit, L0/L1 Drain & Acyclic Core / `legacy/` Split** | Direct-delete all `5` zero-caller modules (`algo`, `lob`, `reconcile`, `facts`, `broker`) and `~30+` dead items; drop `6` unused prod deps (`ahash`, `ndarray`, `num-bigint`, `num-integer`, `num-traits`, `rayon`), `parquet`, `alfars-expr` (replacing 5 `qcut` DTOs via L3 `scheduler.rs` adapter and shrinking `alfars_expr::legacy::qcut` `4 → 3` crates), `sha2` (→ L0a `Sha256Sink`), and `3` unused dev deps (`approx`, `proptest`, `rand`); drain `4` L0 types (`ExecError`, `BacktestReport`, `PortfolioMarketChunkId`, `PortfolioRuleSnapshotId`) and `~1,430` LOC from `alfars-data::legacy::execution` (`execution_rules.rs`, `lob_experiment.rs` split across executor/CLI, `LegacyExecutionMasterExt`), plus `ShareExchangeTerms` L0b cutover; break all `4` production SCC cycles and `7` `#[path]` attributes into acyclic core (`error`, `tradability`, `cost`, `account`, `t1`, `gpu_t1`) + policy-quarantined `legacy::{matching, research, serial_matrix, account_matrix, portfolio_t4, lob_experiment}`. | ADR-015 Phase 0A & Phase 0B specs/algorithms ratified; baseline `80fc9d9` green. | `0` internal cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`; `alfars-expr` exited (`qcut` `4 → 3` crates); `8 prod / ≤2 dev` deps (`0` L1 in core); `4` L0 types + `~1,430` LOC drained from `alfars-data`; all 6 `legacy/*` submodules policy-guarded; `make check && make test` green. |
| **Stage 1b: Zero-Debt Safety, Offline `--lib` Revival, External Contract Suite & 10th Strict Lint Ratchet** | Eliminate all `35` prod `.expect()`, `3` prod `unreachable!`, `93` bare `#[allow(...)]`, and `1` `unreachable_pub` (`controlled_session.rs:54`); fix all `44` `--lib` compiler errors and isolate/gate local-lake tests so `--lib` runs 100% offline; enforce `#![deny(unsafe_code)]` with sole audited `gpu_t1.rs`; add `crates/alfars-executor/tests/public_api_contract.rs`; wire `cargo test -p alfars-executor --lib` and `--test public_api_contract` into `Makefile` & `.github/workflows/ci.yml`; lock `"crates/alfars-executor/src/lib.rs"` as the **10th / 21** 7/7 `[strict_lint_ratchet]` crate. | Stage 1a merged and green. | `0` prod `.unwrap()`/`.expect()`/`unreachable!`/bare `#[allow]`/`unreachable_pub`; `10/21` `[strict_lint_ratchet]` locked (7/7); offline `--lib` & `public_api_contract.rs` passing in `Makefile` & CI; `clippy --all-targets -D warnings` 0 warnings. |
| **Stage 2: Vertical Cross-Workspace Absorption from L3 `alfars-lab` (`~3,527` Prod LOC, Replace-Don't-Append)** | Vertically implement and converge all `3` pure execution clusters from L3 `alfars-lab`, replacing every original copy in place: (1) `FeeSchedule` + `LimitRule` + panel tradability (`~250+` prod LOC from `t2_weights.rs`/`pipeline_runner.rs`) → `cost` + `tradability`; (2) unified compounding NAV settlement & `GreedyTopup` (`~714` prod LOC from `pipeline_runner.rs:2928–3641`) → `nav_account`; (3) pure intraday snapshot & FIFO MBO `LimitOrderBook` matching engine (`~2,563` prod + `192` test LOC from `pseudo_prod_intraday.rs`, keeping Arrow loader `L338–1887` in `alfars-lab`) → `intraday`; lock every core nominal type in `tools/policy.toml [architecture.legacy_forbid_inherent_impls]`. | Stage 1b merged and green. | All 3 clusters absorbed with `0` retained duplicates in `alfars-lab` (`~3,527` prod LOC removed from L3); `0` zero-caller new `pub` symbols; all core nominal types locked in `legacy_forbid_inherent_impls`; `make check && make test` green. |
| **Stage 3 (Closeout): Real Benchmarks, Python 3-Place Surface, Pure-NumPy Oracle, CI Wiring & Living Docs** | Replace 24-line stub `crates/alfars/benches/executor_matching.rs` with real Criterion benchmarks (`nav_account`, `intraday` snapshot & MBO `LimitOrderBook`, `t1_nav`) and migrate `executor_matrix_screen.rs` to panic-free `t1_nav_flat_core`; expose 3-place synced stateless `alfars.simulate_nav_backtest` & `alfars.evaluate_t1_nav` and repair Python execution classes (`ExecutionSpec`, `ExecConfig`, `ReconcileConfig`, `BacktestConfig`, `FactorScreenConfig`, `BacktestRunRecord`, `BacktestFill`, `BacktestDailySnapshot`, `BacktestResidual`, `Fill`, etc.); deliver offline zero-third-party-dep pure-NumPy/stdlib `py-alfars/tests/oracles/t1_backtest_oracle.py` + `py-alfars/tests/test_executor_core.py` + `test_human_oracles.py` wired into CI under optional-dep blocker; fix all `4` factual errors in `docs/user-guide/execution-and-backtest.md` and close out all living docs. | Stage 2 merged and green. | Real `executor_matching.rs` benchmarks passing `--test`; 3-place Python surface synced; `t1_backtest_oracle.py` & `test_executor_core.py` passing offline CI under optional-dep import blocker; all 4 user-guide errors fixed; `make check && make test && make demo` 100% green. |

## Consequences

- **Expected Benefits**:
  - Transforms the workspace's largest L2 execution crate (`37,212` LOC baseline) from a 4-cycle, broken-test, 17-dep tangle into a cleanly layered **8-module zero-L1 core DAG** paired with a policy-quarantined `legacy/` boundary.
  - Exits `alfars-expr` completely (`alfars_expr::legacy::qcut` `4 → 3` crates), removes `9` unused/redundant production dependencies and `3` unused dev dependencies, immediately drains `~1,430` LOC from L1 `alfars-data::legacy::execution` and `4` types from L0 `alfars-contracts::legacy`, and removes **`~3,527` prod LOC** of duplicated or misplaced pure execution math from L3 `alfars-lab`.
  - Restores ~212 offline `--lib` unit tests into CI, eliminates `35` prod `.expect()` / `3` `unreachable!` / `93` bare `#[allow]`, locks `alfars-executor` as the **10th / 21** 7/7 `[strict_lint_ratchet]` crate under `#![deny(unsafe_code)]`, replaces the no-op matching benchmark, repairs and expands the Python execution surface, and closes the execution independent-oracle gap with pure-NumPy `t1_backtest_oracle.py`.
- **Trade-offs & Risks**:
  - **Staged L1/L0 drain (43 L0 types & 3 L1 files deferred to L3 `alfars-lab`)**: Retaining `alfars-data` strictly inside `alfars-executor::legacy/*` and deferring the remaining `43` `alfars-contracts::legacy` types pinned by `AssembledDataEnv::capture_portfolio_market_replay` means `alfars-executor` does not achieve a crate-wide zero-L1 Cargo manifest in ADR-015 — only its **core 8-module plane** is zero-L1. Accepting this clean quarantine avoids both illegal L1 → L2 cycles and polluting L2 with L1 Arrow/Parquet I/O.
  - **High cross-crate churn across `alfars-lab`, `alfars-data`, `alfars-contracts`, `alfars-portfolio`, `alfars-diag`, `alfars-cli`, and `alfars-py`**: Moving `6` active harness modules under `legacy/`, absorbing `~3,527` prod LOC from `alfars-lab`, moving the `.7z`/`tar`/GBK archive reader to `alfars-cli`, and draining `4` L0 types touches many workspace crates; mitigated by caller-first Phase 0B specs, four vertical stages (`1a → 1b → 2 → 3`), and mechanical `tools/check_policy.py` enforcement.
  - **Bitwise parity across absorbed NAV & intraday engines**: Replacing `~714` LOC in `pipeline_runner.rs` and `~2,563` LOC in `pseudo_prod_intraday.rs` requires strict regression parity against existing integration suites (`pseudo_prod_intraday`, `executor_features`, `nav_account_lot_rounding`) and independent verification in `t1_backtest_oracle.py`.

### Verified Baseline vs. Target Architectural Metrics (Phase 0A — Implementation Pending)

| Metric | Pre-ADR-015 Baseline (Verified, `80fc9d9`) | Target State (ADR-015 — Phase 0A, Implementation Pending) |
|---|---|---|
| `crates/alfars-executor` Footprint & Layout | `29` `src/` files (`35,745 LOC` = `20,281` prod + `15,464` unit-test) + `3` `tests/` (`1,467 LOC`) = **`37,212` Rust LOC**; `0` `mod.rs`, `0` `pub use *`, **`7` `#[path]` attributes**; **`5` entire 0-caller modules** (`algo`, `lob`, `reconcile`, `facts`, `broker`) + `~30+` dead `pub` items | Clean Rust 2024 module tree (`0` `mod.rs`, `0` `pub use *`, **`0` `#[path]`**); all `5` dead modules + `~30+` dead items deleted directly; **`~3,527` prod + `192` test LOC** absorbed from `alfars-lab` (`Replace-Don't-Append`) + **`~657` LOC** pure rules/DTOs drained from `alfars-data` (`execution_rules.rs` `457` + `lob_experiment` DTOs `200`) |
| Internal Module Graph | **`4` production SCC cycles** (`{account, broker, facts, order}`, `{algo, cost, matching}`, `{research, serial_matrix}`, `{lob_engine, lob_experiment}`), collapsing into an **8-node SCC** via `lib.rs` | **`0` internal cycles**: strict **8-module zero-L1 core DAG** (`error`, `tradability` pure leaves; `{cost, account}` → `error`; `{nav_account, intraday}` → `{error, cost, tradability}` + `alfars-portfolio`; `{t1, gpu_t1}` → `{error, cost}`) + one-way `legacy/*` → `core` |
| Production & Dev Dependencies | **`17` prod deps** (`6` unused: `ahash`, `ndarray`, `num-bigint`, `num-integer`, `num-traits`, `rayon`; test-only `parquet`; `alfars-expr` for 5 `qcut` DTOs; `sha2` at 2 sites) + **`5` dev deps** (`3` unused: `approx`, `proptest`, `rand`) | **`8` prod deps** (`alfars-core`, `alfars-contracts`, `alfars-portfolio`, `alfars-data` [strictly `legacy/`-only], `chrono`, `serde`, `serde_json`, optional `cudarc` behind `gpu`) + **`≤2` dev deps** (`alfars-data[test-support]`, `tempfile`); **`0` `alfars-expr`**, **`0` `parquet`**, **`0` `sha2`** (→ L0a `Sha256Sink`), **`0` L1 deps in core** |
| Legacy Quarantine & L0/L1 Drain | Consumes **`5` legacy allowlists** (`contracts::legacy`, `data::legacy::{execution, research}`, `expr::legacy::qcut`, `portfolio::legacy::t4`); `alfars-contracts::legacy` has `47` types (`1,890 LOC`); `alfars-data::legacy::execution` has `12,949 LOC` | **Exits `alfars_expr::legacy::qcut` (`4 → 3` crates)**; core consumes **`0` legacy allowlists**; `6` `legacy/*` submodules policy-guarded with `0` root re-exports & `legacy_forbid_inherent_impls`; **`4` L0 types drained** (`43` handed off to L3 `alfars-lab`); **`~1,430` LOC drained from `alfars-data::legacy::execution`** (`572` LOC archive reader → `alfars-cli`) |
| Safety Ratchet, Offline `--lib` CI, Benches, Oracle & Python Surface | Not in `[strict_lint_ratchet]`; `2` CUDA `unsafe` blocks (unguarded root); **`35` prod `.expect()`**, **`3` prod `unreachable!`**, **`93` bare `#[allow]`**, **`1` `unreachable_pub`**; `--lib` fails with **`44` compile errors** (~212 tests excluded from CI); 24-line stub `executor_matching.rs`; `0` stateless Python fns; `0` oracle; `4` user-guide errors | **`#![deny(unsafe_code)]`** (sole audited `gpu_t1.rs`) + **`10th / 21` `[strict_lint_ratchet]` crate (7/7 lints)**; `0` prod `.unwrap()`/`.expect()`/`unreachable!`/bare `#[allow]`/`unreachable_pub`; offline `--lib` + `tests/public_api_contract.rs` in CI; real `executor_matching.rs` benchmarks + panic-free `t1_nav_flat_core`; 3-place synced `alfars.simulate_nav_backtest` & `alfars.evaluate_t1_nav` + repaired classes; pure-NumPy **`t1_backtest_oracle.py`** + `test_executor_core.py` in CI; all `4` user-guide errors fixed |
