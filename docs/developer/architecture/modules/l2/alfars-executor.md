# `alfars-executor` Architecture

> Layer: **L2 Pure-Compute Execution Simulation, Settlement & Matching Plane (`alfars-executor`, Depth 3 Allocation Pipeline)** · Governing ADR: [ADR-015](../../../decisions/ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md) (**Accepted / Implemented — Stages 1a–3 Complete**; amended by [ADR-022](../../../decisions/ADR-022-l4-facade-server-and-cli-decomposition.md) Stage 2 Domino Deletion of `legacy::lob_experiment`)
> Scope: **Living implemented architecture & boundaries (Stages 1a–3 Complete)** contrasted against the verified pre-ADR-015 baseline (`80fc9d9`). Behavioral specifications live in [`specifications/l2/alfars-executor/`](../../../specifications/l2/alfars-executor/core-cost-tradability-and-account.md) and algorithm design notes live in [`algorithms/l2/alfars-executor/`](../../../algorithms/l2/alfars-executor/t1-nav-settlement-and-costs.md).

## Purpose & Responsibility Boundaries

- **Owns (Implemented — ADR-015 Stages 1a–3 Complete)**:
  - **Pure-compute execution simulation, tradability/limit-lock rules, PIT statutory fee & slippage models, account state, compounding NAV settlement, intraday snapshot & FIFO MBO order-book matching, and CPU/GPU T+1 matrix NAV kernels** inside L2 Depth 3 (`alfars-risk → alfars-book → alfars-portfolio → alfars-executor`):
    - **Native error taxonomy (`error`)**: Pure leaf `ExecError` drained directly out of `alfars-contracts::legacy::exec_decls` with zero internal dependencies.
    - **Tradability & limit-lock rules (`tradability`)**: Pure leaf unifying `TradableState` (retiring the duplicate in `alfars-data::legacy::execution::account_market`), `LimitRule`, `ashare_board_limit_thresholds`, `resolve_effective_limit_rule`, and pure panel tradability derivation absorbed from `alfars-lab`.
    - **Execution cost, slippage & PIT fee schedules (`cost`)**: `CostModelId`, `CostConfig`, `MatrixCostDecl`, `T1CostDecl`, `FactorCostProfile`, `NavSlippageModel`, `NavFeeParams`, `compute_fill_cost`, `FeeSchedule` (`Constant`, `CnAsharePit`, `CnCbPit`), `CommissionAndExtraRates`, and statutory fee resolvers absorbed from `alfars-lab`.
    - **Account state & tiered snapshots (`account`)**: `Account`, `AccountId`, `AccountState`, `CashBook`, `PositionBook`, `PositionLot`, `AccountSnapshot`, `to_tiered_snapshot`, `to_account_snapshot`, and `apply` — completely severed from `order`/`broker`/`facts` cycles.
    - **Compounding continuous & integer-lot NAV settlement (`nav_account`)**: Unified continuous and integer-lot compounding NAV backtesting with `sell_before_buy: bool`, signed continuous/lot steps, `GreedyTopup`, `run_nav_account_weights`, and `run_nav_account_closed_loop`, consuming Depth-2 `alfars-portfolio` primitives and replacing all `~714` prod LOC duplicated in `alfars-lab/src/pipeline_runner.rs`.
    - **Pure intraday snapshot & FIFO MBO order-book matching (`intraday`)**: Pure zero-Arrow, zero-`alfars-data`, zero-FS intraday snapshot matching, FIFO MBO `LimitOrderBook`, fill trimming, `GreedyTopup`, 2-leg futures roll, and `run_intraday_replay` absorbed from `alfars-lab/src/pseudo_prod_intraday.rs` (`~2,563` prod + `192` test LOC).
    - **Date-serial T+1 matrix NAV kernel (`t1`)**: `NavMode`, `T1Nav`, `T1FreezeEvent`, `t1_nav`, and panic-free `t1_nav_flat_core` extracted out of `research.rs`.
    - **Optional GPU T+1 matrix screening kernel (`gpu_t1`, `#[cfg(feature = "gpu")]`)**: Sole audited `unsafe` file in `alfars-executor` under `#![deny(unsafe_code)]`, isolating `cudarc` with reasoned `#[allow(unsafe_code, reason = "...")]` on its `2` CUDA launch blocks.
- **Clean Quantitative Pipeline Separation**:
  - `alfars-expr` (label-free factors) → `alfars-strat` (supervised alpha models) → `alfars-risk` (ex-ante risk & style models) → `alfars-book` (single-book weight construction) → `alfars-portfolio` (multi-book blending, MTM valuation, weight deadzone, canonical lot rounding & parent rebalance planning) → **`alfars-executor` (tradability/limit-locks, PIT fees/slippage, account settlement, compounding NAV backtesting, intraday snapshot/FIFO MBO matching & T+1 matrix NAV)** → `alfars-diag` (read-only ex-post analytics).
- **Does NOT own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Multi-book sleeve blending, mark-to-market valuation, weight deadzone filtering, canonical lot quantization, or parent target-notional rebalance planning** → owned strictly by Depth-2 `alfars-portfolio` ([ADR-014](../../../decisions/ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md)); `alfars-executor` consumes these downstream and never duplicates them.
  - **Expression AST/DAG evaluation or `qcut` quantile binning** → owned strictly by Depth-0 `alfars-expr` ([ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md)); ADR-015 drops `alfars-expr` completely from `crates/alfars-executor/Cargo.toml` and exits `alfars_expr::legacy::qcut`.
  - **Ex-post performance analytics, `summarize_backtest*`, quantile spreads, IC/HAC/FDR/DSR/PBO, or attribution** → owned strictly by Depth-4 `alfars-diag` (ADR-016); execution simulation never depends on ex-post diagnostics.
  - **Arrow/Parquet intraday data loading, L3 cache orchestration, research session cutoffs, or workflow drivers** → owned by L3 `alfars-lab` (`pseudo_prod_intraday.rs:338–1887` `load_intraday_match_index`, `pipeline_runner.rs` cache, `account_backtest.rs`, `portfolio_run.rs`, `paper.rs`, `scheduler.rs`).
  - **Physical Parquet/Arrow market-replay scans & T4 replay capture** → owned by L1 `alfars-data` ([ADR-008](../../../decisions/ADR-008-l1-data-plane-decomposition.md); `account_market.rs`, `lob_replay.rs`, `portfolio_pricing.rs`); zero `alfars-data`, `parquet`, or `std::fs` may enter core `alfars-executor`.
  - **Raw vendor `.7z`/`tar`/GBK archive extraction** → retired workspace-wide in [ADR-022](../../../decisions/ADR-022-l4-facade-server-and-cli-decomposition.md) Stage 2 alongside `legacy::lob_experiment` (`-3,919` total LOB LOC across `alfars-cli` & `alfars-executor`).
  - **SHA-256 canonical hashing** → owned by L0a `alfars-core` (`alfars_core::codec::canonical_json::Sha256Sink`), eliminating direct `sha2`.
  - **Live brokerage order routing, unused venue adapters, or speculative order-management shells** → deleted directly (`algo.rs`, `broker.rs`, `facts.rs`, `lob.rs`, `reconcile.rs`, and `OrderManager`).
  - **Reserved for Future ADRs (Explicitly Deferred)**:
    - Ex-post `summarize_backtest*` and quantile/attribution analytics → Depth-4 `alfars-diag` (ADR-016);
    - Decoupling `AssembledDataEnv::capture_portfolio_market_replay` and retiring the remaining `43` L0-pinned types in `alfars-contracts::legacy` plus `alfars-data::legacy::execution/{account_market, lob_replay, portfolio_pricing}` → L3 `alfars-lab` decomposition.

## Pre-ADR-015 Baseline vs. Implemented Architecture (Stages 1a–3 Complete)

> **Status**: `ADR-015` is **Accepted / Implemented (Stages 1a–3 Complete)**. The left column records the verified baseline (`crates/alfars-executor` at commit `80fc9d9`); the right column records the verified post-Stage-3 state.

| Dimension | Pre-ADR-015 Baseline (Verified, `80fc9d9`) | Implemented Architecture (ADR-015 Stages 1a–3 Complete) |
|---|---|---|
| **Crate Footprint & Layout** | `29` `src/` files / **`35,745` LOC** (`20,281` prod + `15,464` unit-test) + `3` `tests/` (`1,467` LOC: `executor_features.rs`, `nav_account_lot_rounding.rs`, `wave5_contracts.rs`) = **`37,212` Rust LOC**; `0` `mod.rs`, `0` `pub use *`, **`7` `#[path]` attributes** (`serial_matrix.rs`, `share_exchange.rs`, `share_exchange_tests.rs`); **`5` entire 0-caller modules** (`algo` `930`, `lob` `333`, `reconcile` `159`, `facts` `59`, `broker` `69`) + **`~30+` dead `pub` items**. | `30` `src/` files / **`36,691` LOC** (`22,074` prod + `14,617` unit-test: **`11` core files / `7,321 LOC`** [`5,934` prod + `1,387` unit-test] + **`19` `legacy/` files / `29,370 LOC`** [`16,140` prod + `13,230` unit-test]) + `4` `tests/` (`2,230` LOC) = **`38,921` Rust LOC**; `0` `mod.rs`, `0` `pub use *`, **`0` `#[path]`**; all dead modules/items deleted (`-4,952 LOC` in Stage 1a), **`-3,784` net LOC** removed from `alfars-lab` (`Replace-Don't-Append`), and **`0`** zero-caller new `pub` symbols. |
| **Internal Module Graph** | **`4` production SCC cycles** (`{account, broker, facts, order}`, `{algo, cost, matching}`, `{research, serial_matrix}`, `{lob_engine, lob_experiment}`), collapsing into an **8-node SCC** through `lib.rs`. | **Strict acyclic 8-module zero-L1 core DAG (`0` cycles)**: pure leaves `error` & `tradability`; `{cost, account}` → `error`; `{nav_account, intraday}` → `{error, cost, tradability}` (+ `alfars-portfolio`); `{t1, gpu_t1}` → `{error, cost}`; plus one-way **`legacy::{matching, research, serial_matrix, account_matrix, portfolio_t4, lob_experiment}`** → `core`. |
| **Cargo Dependency Profile** | **`17` prod deps** (`6` completely unused: `ahash`, `ndarray`, `num-bigint`, `num-integer`, `num-traits`, `rayon`; test-only `parquet`; `alfars-expr` solely for 5 `qcut` DTOs; `sha2` at 2 sites) + **`5` dev deps** (`3` unused: `approx`, `proptest`, `rand`). | **`8` prod deps** (`alfars-core`, `alfars-contracts`, `alfars-portfolio`, `alfars-data` [confined strictly to `legacy/*`], `chrono`, `serde`, `serde_json`, optional `cudarc` behind `gpu`) + **`1` dev dep** (`tempfile`); **`0` `alfars-expr`**, **`0` `parquet`**, **`0` `sha2`** (→ L0a `Sha256Sink`), **`0` L1 deps in core**. |
| **Legacy Quarantine & L0/L1 Drain** | Consumes **`5` `tools/policy.toml` allowlists** (`alfars_contracts::legacy`, `alfars_data::legacy::{execution, research}`, `alfars_expr::legacy::qcut`, `alfars_portfolio::legacy::t4`); `alfars-contracts::legacy` holds `47` types (`1,890 LOC`); `alfars-data::legacy::execution` holds `12,949 LOC`. | **Exited `alfars_expr::legacy::qcut` (`4 → 3` crates)**; core consumes **`0` legacy allowlists**; `6` `legacy/*` submodules policy-guarded (`0` root re-exports, `0` core back-edges, **`37`** core nominal types locked in `legacy_forbid_inherent_impls`); **`4` L0 types drained** (`1,890 → 1,831 LOC`, `43` handed off to L3 `alfars-lab`); **`-1,782` net LOC drained from `alfars-data::legacy::execution`** (`12,949 → 10,958 LOC`, archive reader → `alfars-cli`). |
| **Cross-Workspace Stranded Code** | `~714` prod LOC verbatim NAV settlement in `pipeline_runner.rs:2928–3641`, `~2,563` prod + `192` test LOC pure intraday snapshot/FIFO MBO matching in `pseudo_prod_intraday.rs`, and `~250+` prod LOC `FeeSchedule`/`LimitRule`/tradability in `t2_weights.rs`/`pipeline_runner.rs` stranded in L3 `alfars-lab`. | Single authoritative L2 Depth-3 owner for all three pure execution clusters (**`-3,909` net LOC** removed from `alfars-lab` in Stage 2; Arrow loader `load_intraday_match_index` retained cleanly in L3 `alfars-lab`). |
| **Safety, Lints & Offline `--lib` CI** | Not in `[strict_lint_ratchet]`; `2` CUDA `unsafe` blocks in `gpu_t1.rs` without crate-root `#![deny(unsafe_code)]`; **`35` prod `.expect()`**, **`3` prod `unreachable!`**, **`93` bare `#[allow]`**, **`1` `unreachable_pub`** (`controlled_session.rs:54`); **`--lib` fails with `44` compile errors** (~212 unit tests excluded from `Makefile`/CI); `--features gpu` unchecked. | **`#![deny(unsafe_code, unreachable_pub)]`** (sole audited `gpu_t1.rs`, reasoned `#[allow(unsafe_code, reason = "...")]`) + locked as **`10th / 21` `[strict_lint_ratchet]` crate (7/7 lints)**; `0` prod `.unwrap()`/`.expect()`/`unreachable!`/bare `#[allow]`/`unreachable_pub`; **`177` offline `--lib` + `26` integration = `203` Rust tests** passing in `Makefile` & CI + `--features gpu` clippy verified. |
| **Benchmarks, Python Surface, Oracle & Docs** | 24-line stub `executor_matching.rs`; `executor_matrix_screen.rs` calls `#[doc(hidden)] t1_nav_flat_bench` (with prod `.expect()`); `0` stateless Python execution functions; validation/`__repr__`/docstring/`.pyi`/bare-`#[allow]` gaps across Python classes; **`0` independent execution oracle**; **`4` factual errors** in `docs/user-guide/execution-and-backtest.md`. | `4` real Criterion benchmarks in `executor_matching.rs` (`544 LOC`) + panic-free `t1_nav_flat_core` in `executor_matrix_screen.rs`; 3-place synced **`alfars.evaluate_t1_nav`** & **`alfars.simulate_nav_backtest`** (`6` fns / `163` exports) + repaired Python classes; pure-NumPy **`py-alfars/tests/oracles/t1_backtest_oracle.py`** (`1,763 LOC`) + offline **`test_executor_core.py`** & **`test_intraday_snapshot_and_lob.py`** in CI (`209 passed, 2 skipped` under optional-dep blocker); all `4` user-guide errors fixed. |

## Cross-Layer Seam: Pure-Compute Core vs. Quarantined L1 Harness Boundary (`alfars-executor` ↔ L0/L1/L2/L3)

Under ADR-015, `alfars-executor` strictly separates its **pure-compute, zero-L1 core** from its **policy-quarantined `legacy/` boundary**. Core execution engines consume only borrowed numeric slices, pure L0 contracts/core primitives, and Depth-2 `alfars-portfolio` valuation/deadzone/rounding/planning kernels — never L1 `alfars-data`, never `alfars-expr`, and never filesystem I/O. Only the six quarantined `legacy/*` modules touch L1 `alfars-data` and `alfars-portfolio::legacy::t4` until L3 `alfars-lab` decouples T4/research data capture:

```text
[L3 Orchestration · alfars-lab]                   [L4 Surfaces · alfars-py / alfars-cli / alfars]
  Owns Arrow/Parquet loaders (L338-1887),           alfars-py exposes stateless simulate_nav_backtest
  pipeline_runner cache, account_backtest,          & evaluate_t1_nav; alfars-cli owns 572-LOC
  portfolio_run, paper, scheduler (adapts           .7z/tar/GBK archive reader drained from L1.
  qcut DTOs so executor drops alfars-expr).
            │                                                   │
            │ Core calls: borrowed slices, FeeSchedule,         │ Legacy calls (policy-allowlisted):
            │ LimitRule, NavAccountConfig, intraday ticks       │ serial_matrix, research, portfolio_t4,
            ▼                                                   ▼ lob_experiment, account_matrix, matching
┌────────────────────────────────────────────────┐  ┌───────────────────────────────────────────────────┐
│ L2 Core · alfars-executor (Zero L1 · Zero expr)│  │ alfars-executor::legacy/* (Policy-Quarantined)    │
│ error · tradability · cost · account ·         │◄─┤ matching · research · serial_matrix ·             │
│ nav_account · intraday · t1 · gpu_t1 (cudarc)  │  │ account_matrix · portfolio_t4 · lob_experiment    │
└───────────────┬──────────────┬─────────────────┘  └──────────┬──────────────────────┬─────────────────┘
                │              │                               │                      │
                ▼              ▼                               ▼                      ▼
[L2 Depth-2 alfars-portfolio] [L0a core / L0b contracts]  [L2 portfolio::legacy::t4] [L1 alfars-data]
  valuation · deadzone ·        InstrumentId · Sha256Sink   43 L0-pinned T4 DTOs       legacy::{execution,
  rounding · planning           Fill · BacktestReport       (L3 handoff)               research} replay I/O
```

## Implemented Core Topology (Rust 2024 Edition — ADR-015 Stages 1a–3 Complete)

```mermaid
flowchart TB
    subgraph CORE["L2 Core · alfars-executor (Acyclic 8-Module Rust 2024 DAG · Zero L1 / Zero alfars-expr · #![deny(unsafe_code)])"]
        err["error (Native ExecError · Pure Leaf)"]
        trad["tradability (TradableState · LimitRule · Board Limit Thresholds · Panel Tradability · Pure Leaf)"]
        cost["cost (CostConfig · MatrixCostDecl · T1CostDecl · NavFeeParams · FeeSchedule · Statutory Resolvers)"]
        acct["account (Account · AccountId · AccountState · CashBook · PositionBook · PositionLot · apply)"]
        nav["nav_account (Continuous & Lot NAV Settlement · sell_before_buy · Signed Steps · GreedyTopup)"]
        intra["intraday (Snapshot & FIFO MBO LimitOrderBook · Fill Trimming · GreedyTopup · 2-Leg Futures Roll)"]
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

    subgraph LEGACY["alfars-executor::legacy (Policy-Quarantined · Zero Core Back-Edges · Zero Root Re-Exports)"]
        leg_m["legacy::matching"]
        leg_r["legacy::research"]
        leg_sm["legacy::serial_matrix"]
        leg_am["legacy::account_matrix"]
        leg_t4["legacy::portfolio_t4"]
        leg_lob["legacy::lob_experiment"]
    end

    leg_m --> CORE
    leg_r --> CORE
    leg_sm --> CORE
    leg_am --> CORE
    leg_t4 --> CORE
    leg_lob --> CORE
```

```text
crates/alfars-executor/src/          # Implemented Rust 2024 Layout (30 files · 0 mod.rs · 0 pub use * · 0 #[path])
├── lib.rs                           # `#![deny(unsafe_code, unreachable_pub)]`, 7/7 strict lint ratchet (10/21), caller-backed core exports, zero legacy root re-exports
├── error.rs                         # [Pure Leaf · 0 internal deps] Native `ExecError` drained out of `alfars-contracts::legacy::exec_decls`
├── tradability.rs                   # [Pure Leaf · 0 internal deps] L0b `TradableState` re-export, `LimitRule`, `PanelExecutionPriceKind`, `PanelTradabilityInput`, `evaluate_panel_tradability` (internal PIT board/CB helpers)
├── cost.rs                          # [→ error] `CostModelId`, `CostConfig`, `MatrixCostDecl`, `T1CostDecl`, `FactorCostProfile`, `NavSlippageModel`, `NavFeeParams`, `compute_fill_cost`, `FeeSchedule`, `CommissionAndExtraRates`
├── account.rs                       # [→ error] `Account`, `AccountId`, `AccountState`, `CashBook`, `PositionBook`, `PositionLot`, `AccountSnapshot`, `to_tiered_snapshot`, `to_account_snapshot`, `apply`
├── nav_account.rs                   # [→ {error, cost, tradability}, alfars-portfolio] Unified continuous & integer-lot NAV settlement (`sell_before_buy`), signed steps, `GreedyTopup`, `run_nav_account_weights`, `run_nav_account_closed_loop`
├── intraday.rs                      # [→ {error, cost, tradability}, alfars-portfolio] Pure snapshot & FIFO MBO `LimitOrderBook` matching, fill trimming, `GreedyTopup`, 2-leg futures roll, `run_intraday_replay`
├── intraday/
│   └── index.rs                     #   Cutoff-pruned `IntradayMatchIndex`, `IntradayMatchMode`, `SnapshotBookEvent`, `MboEvent`, `PriceLevel`, `BookSide`, `MboEventType`
├── t1.rs                            # [→ {error, cost}] `NavMode`, `T1Nav`, `T1FreezeEvent`, `t1_nav`, panic-free `t1_nav_flat_core`
├── gpu_t1.rs                        # [#[cfg(feature = "gpu")] → {error, cost}] Sole audited `unsafe` file (`cudarc` CUDA launches with reasoned `#[allow(unsafe_code, reason = "...")]`)
├── legacy.rs                        # [Quarantine] Policy-guarded sink; zero core back-edges; 37 core nominal types locked in `legacy_forbid_inherent_impls`
└── legacy/
    ├── matching.rs                  #   Pruned `MatchEngine`, `MatchingDecl`, `ExecSession` / `execute_targets_against_bars`
    ├── research.rs                  #   `ResearchMode`, `ResearchConfig`, `MarketInput` runners (0 `alfars-expr`)
    ├── serial_matrix.rs             #   Date-serial matrix engine (0 `alfars-expr`)
    ├── serial_matrix/               #   Standard Rust 2024 child modules (all 7 `#[path]` attributes eliminated)
    │   ├── controlled_session.rs    #     Controlled session (`unreachable_pub` fixed)
    │   ├── controlled_exchange.rs   #     Controlled exchange kernel
    │   ├── share_exchange.rs        #     Share-exchange kernel (L0b `ShareExchangeTerms`)
    │   ├── share_exchange/          #     Offline unit tests (`tests.rs`, `tests/controlled.rs`)
    │   ├── share_exchange_result.rs #     Share-exchange results (L0b `ShareExchangeTerms`)
    │   └── share_exchange_result_tests.rs
    ├── account_matrix.rs            #   Account backtest records & matrix orchestration glue
    ├── portfolio_t4.rs              #   T4 LOB execution harness
    ├── portfolio_t4/
    │   └── rules.rs                 #     Zero-I/O execution rules drained out of `alfars-data::legacy::execution`
    ├── lob_experiment.rs            #   LOB hypothesis/diagnostic harness
    └── lob_experiment/              #   Acyclic child modules (breaks `{lob_engine, lob_experiment}` cycle)
        ├── corpus.rs                #     Pure corpus DTOs drained out of `alfars-data::legacy::execution::lob_experiment.rs`
        ├── native.rs                #     Native CN L2 reconstruction kernel
        ├── engine.rs                #     Finite-source order-book engine facade
        └── engine/
            ├── matching.rs          #     LOB snapshot matching kernel
            └── replay.rs            #     LOB replay driver
crates/alfars-executor/tests/        # 4 external suites · 2,230 LOC · 26 tests
├── public_api_contract.rs           # Offline external public-API contract suite (7 tests)
├── executor_features.rs             # Execution feature integration tests (8 tests)
├── nav_account_lot_rounding.rs      # NAV lot-rounding settlement tests (7 tests)
└── wave5_contracts.rs               # Contract integration tests (4 tests)
```

### Internal Acyclic Dependency Rules

- **Strict Core DAG (`0` cycles)**:
  - `error` and `tradability` have **0 internal dependencies** (pure leaves).
  - `cost` → `error`; `account` → `error`.
  - `nav_account` → `{error, cost, tradability}` (+ Depth-2 `alfars-portfolio`).
  - `intraday` → `{error, cost, tradability}` (+ Depth-2 `alfars-portfolio`).
  - `t1` → `{error, cost}`; `gpu_t1` (`#[cfg(feature = "gpu")]`) → `{error, cost}`.
  - **Peer orthogonality**: `cost ⊥ tradability ⊥ account`; `nav_account ⊥ intraday ⊥ t1 ⊥ gpu_t1`; `account ⊥ {nav_account, intraday, t1, gpu_t1}`.
- **One-Way Legacy Isolation**:
  - `legacy/*` → `core` + L0 + L1 `alfars-data` + `alfars-portfolio::legacy::t4`.
  - No core module may import `crate::legacy::*`, `alfars_data::*`, `alfars_expr::*`, `alfars_contracts::legacy::*`, `parquet::*`, or `std::fs`.
  - `tools/policy.toml [architecture.legacy_forbid_inherent_impls]` mechanically forbids inherent `impl` blocks for every core nominal type inside `crates/alfars-executor/src/legacy/`.

### Core Module Boundaries & Visibility

| Module | Owns (Implemented — ADR-015) | Strictly Forbidden |
|---|---|---|
| **`error`** | Native `ExecError` drained from `alfars-contracts::legacy::exec_decls` | Internal module back-edges, `alfars-data` / `parquet` / `std::io` error coupling |
| **`tradability`** | Unified `TradableState`, `LimitRule`, `ashare_board_limit_thresholds`, `resolve_effective_limit_rule`, pure panel tradability derivation | Duplicate `TradableState` in `alfars-data`, Arrow/Parquet scans, L3 universe filter strings |
| **`cost`** | `CostModelId`, `CostConfig`, `MatrixCostDecl`, `T1CostDecl`, `FactorCostProfile`, `NavSlippageModel`, `NavFeeParams`, `compute_fill_cost`, PIT `FeeSchedule` (`Constant`, `CnAsharePit`, `CnCbPit`), `CommissionAndExtraRates` | Dead `CostKind`/`CostLineItem`, `algo`/`matching` cycles, L1 I/O |
| **`account`** | `Account`, `AccountId`, `AccountState`, `CashBook`, `PositionBook`, `PositionLot`, `AccountSnapshot`, `to_tiered_snapshot`, `to_account_snapshot`, `apply` | Cycles with `order`/`broker`/`facts`, dead contract re-exports, L1 I/O |
| **`nav_account`** | Unified continuous & integer-lot compounding NAV settlement (`sell_before_buy: bool`), signed continuous/lot steps, `GreedyTopup`, `run_nav_account_weights`, `run_nav_account_closed_loop` | Re-implementing Depth-2 `alfars-portfolio` MTM valuation/deadzone/rounding/planning, `alfars-data` I/O, L3 cache logic |
| **`intraday`** | Pure snapshot & FIFO MBO `LimitOrderBook` matching, fill trimming, `GreedyTopup`, 2-leg futures roll, `run_intraday_replay` | Arrow/Parquet `load_intraday_match_index` (`alfars-lab`), `std::fs`, `alfars-data` imports |
| **`t1`** | `NavMode`, `T1Nav`, `T1FreezeEvent`, `t1_nav`, panic-free `t1_nav_flat_core` | Prod `.expect()` (`t1_nav_flat_bench`), `alfars-data`/`alfars-expr` imports, `serial_matrix` cycles |
| **`gpu_t1`** | Optional `#[cfg(feature = "gpu")]` CUDA T+1 screening kernel (`cudarc`), sole audited `unsafe` file | Dead `gpu_t1_original` / `GpuT1::synchronize`, unreasoned `unsafe`, leaking `cudarc` to other core modules |

## Legacy Quarantine, `alfars-expr` Exit & L0/L1 Drain Roadmap

### L0 `alfars-contracts::legacy` Partial Drain & L3 Handoff

| Type Partition (`47` Total Types, `1,890` LOC Baseline) | Baseline Pinning (`80fc9d9`) | ADR-015 Action (Stage 1a) | Future L3 `alfars-lab` Follow-Up |
|---|---|---|---|
| **`4` Immediately Drainable Types** (`ExecError`, `BacktestReport`, `PortfolioMarketChunkId`, `PortfolioRuleSnapshotId`) | `ExecError` belongs to executor core; `BacktestReport` is a clean cross-layer contract; `PortfolioMarketChunkId` is local to `lob_replay`; `PortfolioRuleSnapshotId` unblocks as soon as `execution_rules.rs` exits `alfars-data` | Drain all `4` immediately: `ExecError` → `alfars-executor::error`, `BacktestReport` → promoted to L0b `alfars-contracts::trading::exec`, `PortfolioMarketChunkId` → `alfars-data::legacy::execution::lob_replay`, `PortfolioRuleSnapshotId` → `alfars-portfolio::legacy::t4` | Completed in ADR-015 Stage 1a |
| **`43` Replay-Capture-Pinned Types** | Directly or transitively pinned by `AssembledDataEnv::capture_portfolio_market_replay` in L1 `alfars-data::legacy::execution` (L1 cannot depend upward on L2) | Remain temporarily quarantined in `alfars_contracts::legacy` (consumed only by `alfars-executor::legacy/*`, never core) | Decouple T4 market-replay capture during L3 `alfars-lab` refactor to empty `alfars-contracts::legacy` completely |

### L1 `alfars-data::legacy::execution` Immediate Drain (`~1,430` LOC of `12,949` LOC)

| Source in `alfars-data::legacy::execution` | Baseline LOC / Role | ADR-015 Action (Stage 1a) |
|---|---|---|
| `execution_rules.rs` | `457` LOC (zero I/O, zero `alfars-data` callers) | Move into `alfars-executor::legacy::portfolio_t4/execution_rules.rs`; delete from `alfars-data` |
| `lob_experiment.rs` | `941` LOC (`200` LOC pure DTOs + `572` LOC `.7z`/`tar`/GBK archive reader + glue; sole prod caller of reader is `alfars-cli`) | Split: move `200` LOC pure DTOs → `alfars-executor::legacy::lob_experiment/dto.rs`, move `572` LOC archive reader → `crates/alfars-cli`; delete from `alfars-data` |
| `LegacyExecutionMasterExt` + broken pre-split `crate::executor::portfolio_t4` tests | `32` LOC dead trait + broken pre-split tests | Delete directly from `alfars-data` |
| `account_market.rs`, `lob_replay.rs`, `portfolio_pricing.rs` | Remaining `~11,519` LOC physical L1 replay I/O (incl. duplicate `TradableState` at `account_market.rs:122`) | Unify duplicate `TradableState` onto core semantics; retain physical L1 Arrow/Parquet I/O in `alfars-data::legacy::execution` until L3 `alfars-lab` refactor decouples T4 capture |

### Policy-Quarantined `alfars-executor::legacy/*` Boundary (`tools/policy.toml [architecture.legacy_quarantine]`)

| Legacy Submodule | Quarantined Responsibility | Zero-Duplication & Policy Rules | Exit Direction |
|---|---|---|---|
| `alfars_executor::legacy::matching` | Pruned bar/tick `MatchEngine`, `MatchingDecl`, `ExecSession`, `execute_targets_against_bars` (`DEBT-040` dead items removed) | Policy-allowlisted to active external callers; zero root re-exports; zero core back-edges; `legacy_forbid_inherent_impls` on all core types | Retire once `scheduler.rs`/`paper.rs` migrate off legacy `ExecSession` |
| `alfars_executor::legacy::research` | `ResearchMode`, `ResearchConfig`, `MarketInput` slice harnesses (`t1_nav` moved to core `t1`; dead `run_cv`/CV structs deleted; zero `alfars-expr`) | Policy-allowlisted; delegates T1 math to core `t1`; replaces `qcut` DTOs via L3 `scheduler.rs` adapter | Retire with L3 `alfars-lab` research-mode cleanup |
| `alfars_executor::legacy::serial_matrix` | Date-serial matrix & controlled/share-exchange harnesses (standard Rust 2024 children, `0` `#[path]`, `0` `alfars-expr`, L0b `ShareExchangeTerms`) | Policy-allowlisted; delegates core cost/tradability/T1 math to core | Retire when L3 factor screening converges on core kernels |
| `alfars_executor::legacy::account_matrix` | Account backtest durable records & L1-bound matrix drivers | Policy-allowlisted; delegates settlement math to core `nav_account` | Retire with L3 `account_backtest.rs` refactor |
| `alfars_executor::legacy::portfolio_t4` | T4 LOB execution harness + absorbed `457` LOC `execution_rules.rs` (`6` dead internal `pub` structs pruned) | Policy-allowlisted; delegates valuation/rounding/planning to `alfars-portfolio` | Retire with L3 `portfolio_run.rs` & T4 replay capture decoupling |
| `alfars_executor::legacy::lob_experiment` | **Deleted in [ADR-022](../../../decisions/ADR-022-l4-facade-server-and-cli-decomposition.md) Stage 2** (`6` files, `-2,728` LOC) alongside sole consumer `alfars-cli/src/{lob_archive, bin/lob_*}.rs` (`-1,191` LOC; `-3,919` total) | Removed permanently from `tools/policy.toml [architecture.legacy_quarantine]` (`26 → 25` workspace rules) | **Retired (Deleted)** |

## Cross-Workspace Primitive Absorption (Replace-Don't-Append)

Three pure Depth-3 execution clusters (**`~3,527` prod + `192` test LOC**) are absorbed vertically in Stage 2 from L3 `alfars-lab`, deleting every original duplicate/stranded copy in place:

| # | Absorbed Capability | Replaced Locations in `alfars-lab` | Target Module in `alfars-executor` |
|---|---|---|---|
| **1** | **PIT statutory fee schedules & limit-lock tradability** (`FeeSchedule`, `CommissionAndExtraRates`, `LimitRule`, `ashare_board_limit_thresholds`, panel tradability evaluator; `~250+` prod LOC) | `alfars-lab/src/{t2_weights.rs, pipeline_runner.rs}` | `cost` + `tradability` |
| **2** | **Duplicated compounding NAV settlement & `GreedyTopup` kernels** (continuous, integer-lot, signed steps, min-commission, `sell_before_buy`, `GreedyTopup`; `~714` prod LOC) | `alfars-lab/src/pipeline_runner.rs:2928–3641` | `nav_account` |
| **3** | **Pure intraday snapshot & FIFO MBO `LimitOrderBook` matching engine** (snapshot matching, FIFO MBO book, fill trimming, `GreedyTopup`, 2-leg futures roll, `run_intraday_replay`; `~2,563` prod + `192` test LOC) | `alfars-lab/src/pseudo_prod_intraday.rs:36–337, 1888–4341` *(Arrow/Parquet loader `L338–1887` stays in L3 `alfars-lab`)* | `intraday` |

### Explicitly Reserved vs. Rejected Scope

| Disposition | Items | Owning Crate / Follow-Up |
|---|---|---|
| **Reserved in L3 `alfars-lab` / L1 `alfars-data`** | `pseudo_prod_intraday.rs:338–1887` (`load_intraday_match_index` Arrow/Parquet loader); `pipeline_runner.rs` cache orchestration; `account_backtest.rs`; `portfolio_run.rs`; `paper.rs`; `scheduler.rs` (incl. `qcut` DTO adapter); `alfars-data::legacy::execution/{account_market, lob_replay, portfolio_pricing}` + `43` L0-pinned DTOs | L3 `alfars-lab` & L1 `alfars-data` |
| **Moved to L4 `alfars-cli`** | `572` LOC `.7z`/`tar`/GBK archive reader split out of `alfars-data::legacy::execution::lob_experiment.rs` (sole prod caller: `alfars-cli`) | L4 `alfars-cli` |
| **Explicitly Rejected (Wrong Layer / Domain)** | Ex-post `summarize_backtest*` and quantile-bucket diagnostics; Depth-2 multi-book blending/valuation/deadzone/rounding/planning; Depth-0 expression evaluation | Depth-4 `alfars-diag` (ADR-016), Depth-2 `alfars-portfolio` (ADR-014), Depth-0 `alfars-expr` (ADR-010) |

## Dependency Isolation, Disposition & Safety/Benchmark/Oracle/Python Lockdown (Implemented)

### Dependency Profile (Pre-ADR-015 Baseline vs. Final)

| Dependency Group | Pre-ADR-015 Baseline (`80fc9d9`) | Final Achieved (ADR-015 Stages 1a–3 Complete) |
|---|---|---|
| **Unused Prod Dependencies** | `ahash`, `ndarray`, `num-bigint`, `num-integer`, `num-traits`, `rayon` (`6` unused) | **All `6` removed** |
| **Eliminated Heavy / Cross-Layer Prod Deps** | `alfars-expr` (5 `qcut` DTOs only), `parquet` (`0` prod uses, test-only in `lib.rs`), `sha2` (`2` prod sites) | **All `3` removed** (`alfars_expr::legacy::qcut` allowlist `4 → 3` crates; `sha2` → L0a `Sha256Sink`) |
| **Eliminated Dev Dependencies** | `approx`, `proptest`, `rand`, `alfars-data[test-support]` (`4` dropped) | **`1` dev dep retained** (`tempfile` only) |
| **L1 `alfars-data` Containment** | Used across root modules & core files | **Strictly confined to `legacy/*` only (`0` L1 imports in core 8-module DAG)** |
| **Final Dependency Count** | `17` prod / `5` dev deps | **`8` prod deps** (`alfars-core`, `alfars-contracts`, `alfars-portfolio`, `alfars-data` [legacy-only], `chrono`, `serde`, `serde_json`, optional `cudarc` behind `gpu`) / **`1` dev dep** (`tempfile`) |

### Module & Item Disposition Summary

| Category | Baseline Modules / Items (`80fc9d9`) | Target Action (ADR-015) |
|---|---|---|
| **Direct Delete (`0` External Prod Callers)** | `algo.rs` (`930` LOC), `lob.rs` (`333` LOC), `reconcile.rs` (`159` LOC), `facts.rs` (`59` LOC), `broker.rs` (`69` LOC); `19` items in `order.rs` (`OrderManager`, `CancelReplaceRequest`, `InFlightView`, `FreezeEntry`/`FreezeKind`), `11` items + `25` `DEBT-040` allows in `matching.rs`, `7` items in `research.rs` (`run_cv`, `FoldSpec`, `FoldResult`, `CVReport`, `Checkpoint`), `CostKind`/`CostLineItem`, `5` dead `account.rs` re-exports + methods, `gpu_t1_original`/`GpuT1::synchronize`, `6` `portfolio_t4` structs, `5` `serial_matrix` wrappers, `run_case_with_limits`/`run_matching` | Delete directly in Stage 1a |
| **Quarantine (`legacy/*`)** | `matching`, `research`, `serial_matrix` (+ 4 `#[path]` children converted to Rust 2024), `account_matrix`, `portfolio_t4` (+ drained `execution_rules.rs`), `lob_experiment` (+ acyclic `lob_engine` + drained `200`-LOC DTOs) | Policy-guarded `alfars_executor::legacy/*` (`0` root re-exports, `0` core back-edges, `0` `#[path]`, `0` `mod.rs`, `legacy_forbid_inherent_impls` on all core types) |
| **Core 8-Module DAG + 3 Absorptions** | `error`, `tradability`, `cost`, `account`, `nav_account`, `intraday`, `t1`, optional `gpu_t1` (absorbing `~3,527` prod + `192` test LOC from `alfars-lab`) | Strictly acyclic zero-L1 Rust 2024 core DAG; `#![deny(unsafe_code)]` with sole audited `gpu_t1.rs`; 10th 7/7 `[strict_lint_ratchet]` crate |

### Safety Ratchet, Benchmarks, Independent Oracle & Python Surface Lockdown (Implemented)

1. **`#![deny(unsafe_code, unreachable_pub)]`, sole audited `gpu_t1.rs` & 10th 7/7 strict lint ratchet**: Enforced `#![deny(unsafe_code, unreachable_pub)]` at crate root with `unsafe` confined solely to `gpu_t1.rs`'s `2` CUDA launch blocks (reasoned `#[allow(unsafe_code, reason = "...")]`, audited in `tools/policy.toml [unsafe_audit.allowed_files]`); zeroed out all `35` prod `.expect()`, `3` prod `unreachable!`, `93` bare `#[allow]`, and `1` `unreachable_pub`; locked `crates/alfars-executor/src/lib.rs` into `tools/policy.toml [strict_lint_ratchet]` (**7/7 lints**, **`10/21`** locked crates).
2. **Revived offline `--lib` & external contract suite in CI**: Fixed all `44` `--lib` compile errors, isolated local-lake tests, added `crates/alfars-executor/tests/public_api_contract.rs` (`7` tests), and wired `177` `--lib` + `26` integration = **`203` offline Rust tests** into `Makefile` & `.github/workflows/ci.yml`.
3. **Real Criterion benchmarks & panic-free T1 benchmark API**: Replaced the 24-line stub `crates/alfars/benches/executor_matching.rs` with 4 real benchmarks (`544 LOC`: `nav_account_continuous_sqrt_impact`, `nav_account_lot_greedy_topup_min_comm`, `intraday_snapshot_replay`, `intraday_mbo_lob_replay`), and migrated `executor_matrix_screen.rs` from `t1_nav_flat_bench` to panic-free `t1::t1_nav_flat_core`.
4. **Independent pure-NumPy/stdlib reference oracle (`t1_backtest_oracle.py`)**: Delivered offline `py-alfars/tests/oracles/t1_backtest_oracle.py` (`1,763 LOC`, pure NumPy + Python stdlib only, zero optional-package imports, verified under the `sys.meta_path` import blocker in CI) validating T+1 matrix NAV/freezes, CN PIT statutory fees/limits, compounding continuous & integer-lot NAV settlement (`Floor`/`Nearest`/`GreedyTopup`, `sell_before_buy`, `min_commission`, `SqrtImpact`, signed shorting & multipliers), and intraday FIFO MBO/snapshot fills.
5. **3-place synchronized Python execution surface & user-guide repair**: Synced `crates/alfars-py/src/{lib.rs, executor.rs}`, `py-alfars/alfars/__init__.py`, and `py-alfars/alfars/__init__.pyi` to expose stateless **`alfars.evaluate_t1_nav`** and **`alfars.simulate_nav_backtest`**, repaired `ExecutionSpec`, `ExecConfig`, `ReconcileConfig`, `BacktestConfig`, `FactorScreenConfig`, plus `__repr__` & docstrings across 15 execution report/record classes, wired offline `py-alfars/tests/test_executor_core.py` & `tests/test_intraday_snapshot_and_lob.py` into CI, and fixed all `4` factual errors in [`docs/user-guide/execution-and-backtest.md`](../../../../user-guide/execution-and-backtest.md).

## Staged Implementation Summary (Stages 1a–3 — Complete)

Full rationale and verified metrics live in [ADR-015](../../../decisions/ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md#staged-vertical-implementation-plan-stages-1a3--complete):

1. **Stage 1a (`0fb3f7e` — Complete)**: Pruned dead modules (`-4,952 LOC`), dropped `9` prod deps (including `alfars-expr` / `qcut` exit `4 → 3` crates, `parquet`, `sha2`) + `4` dev deps, drained `4` L0 types + `-1,782` net LOC from `alfars-data::legacy::execution`, and broke all `4` SCC cycles and `7` `#[path]` attributes into acyclic core + 6 policy-quarantined `legacy/*` submodules.
2. **Stage 1b (`6072e22` — Complete)**: Eliminated all `35` prod `.expect()`, `3` `unreachable!`, `93` bare `#[allow]`, `1` `unreachable_pub`, and `44` `--lib` compile errors; locked **10th** 7/7 `[strict_lint_ratchet]` crate under `#![deny(unsafe_code, unreachable_pub)]`; wired offline `--lib` + `tests/public_api_contract.rs` into CI.
3. **Stage 2 (`97b4e86` — Complete)**: Vertically absorbed all `3` pure execution clusters from `alfars-lab` (`cost`/`tradability`, `nav_account`, `intraday` — `-3,909` net LOC in `alfars-lab`, `Replace-Don't-Append`) and locked all **`37`** core nominal types in `legacy_forbid_inherent_impls`.
4. **Stage 3 (Closeout — Complete)**: Delivered 4 real `executor_matching.rs` benchmarks + panic-free `t1_nav_flat_core`, 3-place synced `alfars.evaluate_t1_nav`/`alfars.simulate_nav_backtest` + repaired Python classes, offline pure-NumPy `t1_backtest_oracle.py` + `test_executor_core.py` + `test_intraday_snapshot_and_lob.py` in CI, fixed all `4` errors in `execution-and-backtest.md`, and closed out all living docs.

## Architectural Invariants

- **Strict Acyclic 8-Module Zero-L1 Core DAG & Rust 2024 Layout**: `error` & `tradability` pure leaves; `{cost, account}` → `error`; `{nav_account, intraday}` → `{error, cost, tradability}` (+ `alfars-portfolio`); `{t1, gpu_t1}` → `{error, cost}`; zero `core → legacy/` back-edges; zero `alfars-data`, `alfars-expr`, `alfars_contracts::legacy`, `parquet`, or `std::fs` in core; `0` `mod.rs`, `0` `pub use *`, `0` `#[path]`.
- **Complete `alfars-expr` Exit & Trimmed Dependencies**: `alfars-expr` removed from `Cargo.toml` (`alfars_expr::legacy::qcut` `4 → 3` crates); `8 prod / ≤2 dev` deps with `alfars-data` strictly confined to `legacy/*` and `cudarc` exclusively isolated behind optional `gpu` in `gpu_t1.rs`.
- **Policy-Guarded `legacy/*` & Honest Incremental L0/L1 Drain**: Six `legacy/*` submodules guarded by `tools/policy.toml [architecture.legacy_quarantine]` and `legacy_forbid_inherent_impls`, zero crate-root re-exports; `4` unpinned L0 types drained (`43` handed off to L3 `alfars-lab`) and `~1,430` LOC drained from `alfars-data::legacy::execution` (`572` LOC archive reader → `alfars-cli`).
- **Single Authoritative Owner of Pure Depth-3 Execution Math**: Sole owner of PIT fee schedules, limit-lock tradability, compounding continuous/lot NAV settlement, and pure intraday snapshot/FIFO MBO matching — zero duplicated copies in `alfars-lab`, zero Arrow/Parquet data loading in core, zero ex-post analytics (`alfars-diag`).
- **Panic-Safe `#![deny(unsafe_code)]`, 10th 7/7 Strict Lint Ratchet, Offline CI & Pure-NumPy Oracle**: Sole audited `unsafe` file `gpu_t1.rs`, **10th / 21** `[strict_lint_ratchet]` crate (7/7), zero prod `.unwrap()`/`.expect()`/`unreachable!`/bare `#[allow]`/`unreachable_pub`, offline `--lib` & `public_api_contract.rs` CI coverage, real `executor_matching.rs` benchmarks, synchronized 3-place Python surface, and pure-NumPy `t1_backtest_oracle.py`.
