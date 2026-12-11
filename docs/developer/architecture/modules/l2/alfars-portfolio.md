# `alfars-portfolio` Architecture

> Layer: **L2 Pure-Compute Multi-Book Portfolio Construction & Rebalance Planning Plane (`alfars-portfolio`, Depth 2 Allocation Pipeline)** · Governing ADR: [ADR-014](../../../decisions/ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md) (**Implemented — Stages 1–3 Complete**)
> Scope: **Living architecture & boundaries (Stages 1–3 Complete)** — concrete API specifications live in [`docs/developer/specifications/l2/alfars-portfolio/`](../../../specifications/l2/alfars-portfolio/core-and-blend.md) and algorithm design notes live in [`docs/developer/algorithms/l2/alfars-portfolio/`](../../../algorithms/l2/alfars-portfolio/blending-valuation-and-deadzone.md).

## Purpose & Responsibility Boundaries

- **Owns (Implemented — ADR-014, Stages 1–3 Complete)**:
  - **Multi-book portfolio construction, mark-to-market valuation, weight deadzone filtering, canonical lot quantization, and parent rebalance planning** inside logical L2 Depth 2 (`alfars-risk → alfars-book → alfars-portfolio → alfars-executor`):
    - **Native error taxonomy (`error`)**: Pure leaf `PortfolioError` with zero internal dependencies and zero `alfars_contracts::legacy` coupling.
    - **Position & price-timing semantics (`semantics`)**: Pure leaf `PositionSemantics`, `SemanticsKind`, and `PriceTiming`.
    - **Target positions & rebalance plans (`target`)**: `TargetPosition`, `RebalancePlan`, `ExecutionStep`, `CashEvent`, `SettlementTiming`, and re-exported `OrderSide`.
    - **Canonical lot quantization & single-asset cap headroom (`rounding`)**: Integer-lot, board-lot, minimum-order + increment quantization, and checked single-asset cap headroom (`max_lots_for_cap_pp` converged out of `alfars-executor` / `alfars-lab`).
    - **Mark-to-market valuation & drifted weights (`valuation`)**: Deterministic portfolio NAV and drifted-weight calculation with contract multipliers.
    - **Weight-level rebalance deadzone (`deadzone`)**: Weight-band no-trade filter with mandatory full-exit liquidation bypass using a single unified exit threshold (eliminating `1e-9` vs. `1e-12` drift).
    - **Market-agnostic multi-sleeve blending (`blend`)**: Temporal sleeve alignment across rebalance schedules, allocation-weighted blending, and numerical-zero long-only weight projection with configurable `MarketTz` (zero `"CN"` hardcoding).
    - **Parent rebalance & trade-intent planning (`planning`)**: Target-notional-to-share-delta parent intent generation unified with T+1 `TieredAccountSnapshot` pending-order netting (`net_effective_qty`) and sellable-inventory capping (`remaining_sellable_qty`) absorbed from `delta.rs`.
- **Clean Quantitative Pipeline Separation**:
  - `alfars-expr` (label-free factors) → `alfars-strat` (supervised alpha models & alpha-score blending) → `alfars-risk` (ex-ante risk & style models) → `alfars-book` (single-book weight construction: heuristic + convex QP/KKT/ERC) → **`alfars-portfolio` (multi-book blending, valuation, deadzone, canonical lot rounding & parent rebalance planning)** → `alfars-executor` (T+1 / LOB execution simulation, fees, slippage & fill accounting) → `alfars-diag` (read-only ex-post analytics).
- **Does NOT own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Single-book asset weight construction, heuristic Top-K/rank allocation, convex QP/KKT/ERC optimization, or Clarabel/AMD solvers** → owned strictly by Depth-1 L2 `alfars-book` ([ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md)); `alfars-portfolio` physically unloads `alfars-book` to achieve zero solver dependencies.
  - **Supervised alpha-score blending (`resolve_blend_weights_vec`, `blend_weights`)** → owned strictly by Depth-1 L2 `alfars-strat` ([ADR-011](../../../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md)).
  - **Execution simulation, fee/slippage/limit-lock settlement, post-sell `GreedyTopup`, intraday LOB matching, T4 LOB lot accounting, or `alfars-data::legacy::execution`** → reserved strictly for Depth-3 L2 `alfars-executor` (ADR-015).
  - **L1 market-data storage, Parquet I/O, or OS persistence/checkpoints** → owned by L1 `alfars-data` ([ADR-008](../../../decisions/ADR-008-l1-data-plane-decomposition.md)) and `alfars-persistence` ([ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md)); `alfars-portfolio` carries **0 L1 dependencies**.
  - **Ex-post performance analytics & `NetPositionView` reporting** → owned by Depth-4 L2 `alfars-diag` (which imports L0b `NetPositionView` directly from `alfars-contracts`, retiring `alfars-portfolio::view`).
  - **L3 workflow orchestration, `portfolio_run.rs` checkpoint I/O & JSON codecs (`~1,930 LOC`), RAM byte-budget scheduling (`strat_{research,replay}_allocation.rs`), or `account_backtest.rs`** → owned by L3 `alfars-lab`.
  - **Active CN-LOB T4 wire records, `*_cny` fields, and T4 target envelope glue** → quarantined strictly under policy-guarded `alfars_portfolio::legacy::t4` (`0` crate-root re-exports, `0` core back-edges, `legacy_forbid_inherent_impls`).
  - **SHA-256 hashing** → owned by L0a `alfars-core` (`alfars_core::codec::canonical_json::Sha256Sink`), eliminating direct `sha2`.
  - **Reserved for ADR-015 (`alfars-executor`) & Future ADRs**:
    - Evicting `alfars-data::legacy::execution` (`12,949 LOC`) and retiring the remaining **24 `alfars-data`-pinned types** in `alfars_contracts::legacy::portfolio_t4_dto` + `exec_decls` to empty `alfars-contracts::legacy`;
    - Fee/slippage/limit-lock settlement (`~770 LOC` in `pipeline_runner.rs`), fee-coupled `GreedyTopup` (`~245 LOC`), intraday LOB matching (`~2,090 LOC` in `pseudo_prod_intraday.rs`), T4 LOB execution & T+1 lot accounting (`~1,760 LOC` in `portfolio_t4.rs`), and `portfolio_price_projection`/`portfolio_rule_maxima` (`~56 LOC` in `portfolio_run.rs`);
    - `BacktestReport` L0 contract promotion (deferred to ADR-015 / `alfars-diag`).

## Pre-ADR-014 Baseline vs. Post-ADR-014 Implemented State (Stages 1–3 Complete)

> **Status**: `ADR-014` is **Implemented (Stages 1–3 Complete)**. The left column records the verified pre-ADR-014 baseline (`crates/alfars-portfolio` at commit `a59c0f8`); the right column records the verified post-Stage-3 implementation.

| Dimension | Pre-ADR-014 Baseline (Verified, `a59c0f8`) | Post-ADR-014 Implemented (Verified, Stages 1–3 Complete) |
|---|---|---|
| **Crate Footprint & Layout** | `15` `src/` files / **`4,461` Rust LOC** (`3,620` prod + `841` unit-test) + **`0` `tests/*.rs`**, `0` benches, `0` examples; `0` `mod.rs`, `0` `#[path]`, **`1` `pub use *`** (`src/t4.rs:3`); **`31/86` `pub` items** & **`~28` `pub` methods** had `0` external callers (`align`, `alloc`, old `deadzone`, `merge`, `view::aggregate`, `normalize_positions`, `chain_cash`, `compute_parent_target_deltas`, etc.). | **`14` `src/` files (`6,342 LOC` = `4,761` prod + `1,581` unit-test) + `1` `tests/public_api_contract.rs` (`305 LOC`) = `6,647` total LOC**; `0` `mod.rs`, `0` `#[path]`, **`0` `pub use *`**; all `31` dead `pub` items & `~28` dead methods deleted directly; `4` pure Depth-2 math groups (`17` sites, `-674` deleted / net `-236 LOC`) absorbed vertically from `alfars-executor` & `alfars-lab`; **`0`** zero-caller new `pub` symbols. |
| **Internal Module Graph** | Flat unstructured layout; crate root re-exported `alfars_contracts::legacy::portfolio_t4_dto::*`; `error.rs` aliased L0 legacy `PortfolioError`; broken dead shells (`round_targets` bumped index 0 by `+1.0`, `MergeMode::Net` never netted, `normalize_positions` indexed row 0 only) sat alongside unquarantined T4 CN-LOB records. | **Strict acyclic 8-module core DAG (`0` cycles)**: pure leaves `error` & `semantics`; `target` → `{error, semantics}`; `{rounding, valuation, deadzone, blend}` → `error`; `planning` → `{error, semantics, target, rounding, valuation, deadzone}`; plus one-way **`legacy::t4`** → `{blend, target, error}`. |
| **Cargo Dependency Profile** | **`7` prod deps** (`alfars-contracts`, `alfars-core`, `alfars-book` [ONLY used in dead `align.rs` & `tests.rs`, dragging transitive `alfars-risk`/`clarabel`/`amd`/`nalgebra`], `serde`, `sha2`, unused `chrono`, unused `serde_json`) + **`2` unused dev deps** (`approx`, `proptest`); `0` L1 deps; `alfars-diag` depended on `alfars-portfolio`. | **`3` prod deps** (`alfars-core`, `alfars-contracts`, `serde`) + **`0` dev deps**; **`alfars-book` physically unloaded** (preserving logical Depth 2 in `tools/policy.toml`'s unidirectional pipeline), `sha2` replaced by L0a `Sha256Sink`, **0 L1 deps**, **0 solver deps**; `alfars-diag` dropped `alfars-portfolio` (imports L0b `NetPositionView` directly). |
| **Market Generality & T4 Quarantine** | `t4_target.rs:170` hardcoded `"CN"`; `t4_target.rs:210` hardcoded `MarketTz::Utc`; `t4_records.rs` exposed CN-currency `*_cny` wire types at crate root; `alfars_contracts::legacy::portfolio_t4_dto` (`1,638 LOC`, `30` types) had `6` zero-`alfars-data` types stranded in L0. | Core 100% free of `alfars_contracts::legacy`, `"CN"`, hardcoded `MarketTz::Utc`, and `*_cny` fields; `blend` accepts configurable `MarketTz`; **`6` zero-`alfars-data` types moved out of L0 into `legacy::t4`** (`portfolio_t4_dto.rs` `1,611 LOC`, `24` `alfars-data`-pinned types handed off to ADR-015); `legacy::t4` policy-guarded (`["alfars-executor", "alfars-lab", "alfars-py"]`, `0` root re-exports, **`23` locked core nominal types** in `legacy_forbid_inherent_impls`, one-way delegation to core `blend`). |
| **Cross-Workspace Math Fragmentation** | `4` pure Depth-2 math primitives (`17` sites) copy-pasted across `alfars-executor` & `alfars-lab` (4 MTM valuation copies, 3 deadzone copies with `1e-9` vs. `1e-12` exit drift, 6 lot-rounding/cap copies incl. verbatim `max_lots_for_cap_pp`, 4 target-notional planner sites). | Single authoritative owner for all `4` pure Depth-2 math groups (`valuation`, `deadzone`, `rounding`, `planning`); all 17 scattered copies deleted/replaced in place (`-674` deleted / net `-236 LOC`), unifying `FULL_EXIT_WEIGHT_EPS = 1e-12` and fixing `pipeline_runner.rs:5282`'s missing `last_valid_close` fallback. |
| **Safety, Lints & CI Coverage** | `#![forbid(unsafe_code)]`, not yet in `[strict_lint_ratchet]`; `0` prod `.unwrap()`, **`1` prod `.expect()`** (`t4_records.rs:1632`), **`4` bare `#[allow(clippy::too_many_arguments)]`** (`t4_records.rs:107,352,1031,1391`), **`4` `std::fs` self-audit tests** in `src/tests.rs`; `20` `--lib` tests / `0` `--test '*'` tests in CI. | `#![forbid(unsafe_code)]` + locked as **`9th / 21` `[strict_lint_ratchet]` crate (7/7 lints)**; `0` prod `.unwrap()`/`.expect()`/bare `#[allow]`/`pub use *`/`std::fs` tests; **`16` `--lib` + `5` `--test public_api_contract` = `21` passed** 100% offline in `Makefile` & CI. |
| **Oracles & Python Surface** | `8` T4 `Portfolio*` Python classes with `0` docstrings, `0` `__repr__`, `.pyi` omitting `str` on `window`/`research_cutoff`, `YYYYMMDD` `int` vs. `str`/`date` validation asymmetry, `0` offline Python portfolio tests, no stateless entrypoints, and **`0` independent pure-Python oracle**. | 3-place synced Python surface adding stateless **`alfars.blend_sleeves`** & **`alfars.plan_portfolio_rebalance`** (`161` total exports), repairing all `8` `Portfolio*` classes (`__repr__`, docstrings, `.pyi` `str` unions & `Literal` enums, `YYYYMMDD` parity), offline `tests/test_portfolio_core.py` (`424 LOC`), and offline pure-NumPy/stdlib **`py-alfars/tests/oracles/portfolio_rebalance_oracle.py`** (`1,028 LOC`, `0` optional deps, verified under `sys.meta_path` import blocker in CI). |

## Cross-Layer Seam: Zero-L1 & Zero-Solver Boundary (`alfars-portfolio` ↔ L0/L2/L3)

Under ADR-014, `alfars-portfolio` remains at **logical Depth 2 of the unidirectional L2 allocation pipeline** (`alfars-risk → alfars-book → alfars-portfolio → alfars-executor`, enforced in `tools/policy.toml`), while achieving **zero physical dependencies on `alfars-book` (and transitive solvers `clarabel`/`amd`/`nalgebra`/`alfars-risk`) and zero dependencies on L1 (`alfars-data`/`alfars-persistence`)**. Upstream single-book target weights and account states enter purely as borrowed numeric slices, timestamps, and L0 `alfars-core`/`alfars-contracts` value types:

```text
[L3 Orchestration · alfars-lab]      [L2 Execution · alfars-executor]      [L2 Ex-Post · alfars-diag]
  Passes multi-sleeve weights,         Consumes valuation, deadzone,         Imports L0b NetPositionView
  valuation/deadzone/rounding/         rounding, planning & quarantined      directly from alfars-contracts
  planning calls & quarantined         legacy::t4 records for T+1 / LOB      (no longer depends on dead
  legacy::t4 runs (never vice versa).  simulation (strictly downstream).     alfars-portfolio::view).
            │                                     │                                  │
            │ Injects borrowed slices, MarketTz & L0 contracts:                      │
            │  • TieredAccountSnapshot, OrderSide, InstrumentId, Timestamp           │
            │  • Sleeve weight matrices, prices, lot specs, cap bounds               │
            ▼                                     ▼                                  │
[L2 Pure-Compute Portfolio Plane · alfars-portfolio (Logical Depth 2 · 3 Prod / 0 Dev Deps · #![forbid(unsafe_code)])]
  error · semantics · target · rounding · valuation · deadzone · blend · planning
  (+ one-way policy-quarantined legacy::t4; zero alfars-book / zero L1 deps)
            │                                                   │
            │ (TieredAccountSnapshot · OrderSide ·              │ (InstrumentId · Timestamp ·
            │  [legacy::t4 only: 24 L0-pinned T4 DTOs])         │  TradingDate · MarketTz · Sha256Sink)
            ▼                                                   ▼
[L0b alfars-contracts]                               [L0a alfars-core]
```

## Implemented Core Topology (Rust 2024 Edition — ADR-014, Stages 1–3 Complete)

```mermaid
flowchart TB
    subgraph CORE["L2 Core · alfars-portfolio (Acyclic 8-Module Rust 2024 DAG · Zero L1 & Zero Solver Deps · #![forbid(unsafe_code)])"]
        err["error (Native PortfolioError · Pure Leaf)"]
        sem["semantics (PositionSemantics · SemanticsKind · PriceTiming · Pure Leaf)"]
        tgt["target (TargetPosition · RebalancePlan · ExecutionStep · CashEvent · SettlementTiming · OrderSide)"]
        rnd["rounding (Canonical Lot / Min+Increment Quantization · Cap Headroom)"]
        val["valuation (Mark-to-Market NAV · Drifted Weights · Contract Multipliers)"]
        dz["deadzone (Weight-Level Deadzone · Unified Mandatory Full-Exit Bypass)"]
        bld["blend (Market-Agnostic Multi-Sleeve Alignment · Weighted Blending · Long-Only Projection · MarketTz)"]
        pln["planning (Target-Notional-to-Share-Delta Parent Intent · T+1 TieredAccountSnapshot Planning)"]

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
        leg_t4["legacy::t4 (Allowlist: alfars-executor/lab/py · T4 CN-LOB Records & Target Wrapper · Delegates to core::blend)"]
    end

    leg_t4 --> bld
    leg_t4 --> tgt
    leg_t4 --> err
```

```text
crates/alfars-portfolio/src/         # Implemented Rust 2024 Layout (14 src/ files · 6,342 LOC · 0 mod.rs · 0 pub use * · 0 #[path])
├── lib.rs                           # `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet (9/21), caller-backed core exports, zero legacy root re-exports (60 LOC)
├── error.rs                         # [Pure Leaf · 0 internal deps] Native `PortfolioError` (0 `alfars_contracts::legacy` imports, 51 LOC)
├── semantics.rs                     # [Pure Leaf · 0 internal deps] `PositionSemantics`, `SemanticsKind`, `PriceTiming` (24 LOC)
├── target.rs                        # [→ {error, semantics}] `TargetPosition`, `RebalancePlan`, `ExecutionStep`, `CashEvent`, `SettlementTiming`, re-export `OrderSide` (116 LOC)
├── rounding.rs                      # [→ error] `LotRoundingPolicy`, `max_lots_for_cap`, `round_order_qty`, `round_target_shares`, `floor_quantity`, `floor_integer_lots`, `round_to_board_lot` (194 LOC)
├── valuation.rs                     # [→ error] `ValuationSummary`, `mark_to_market_into`, `strict_marked_nav` (206 LOC)
├── deadzone.rs                      # [→ error] `FULL_EXIT_WEIGHT_EPS`, `DeadzoneSummary`, `apply_weight_deadzone_into` (191 LOC)
├── blend.rs                         # [→ error] `LONG_ONLY_ZERO_TOL`, `SleeveAllocation`, `SleeveBookSlice`, `SleeveBlendConfig`, `BlendedPortfolioTarget`, `project_long_only_weights`, `blend_sleeves` (390 LOC)
├── planning.rs                      # [→ {error, semantics, target, rounding, valuation, deadzone}] `plan_order_intent`, `plan_portfolio_rebalance`, `plan_integer_parent_intents`, `weights_to_target_positions`, `plan_rebalance_from_snapshot` (967 LOC)
├── tests.rs                         # 16 offline in-memory unit tests (0 `std::fs`, 1,581 LOC)
├── legacy.rs                        # [Quarantine] Policy-guarded sink; zero core back-edges; 23 core nominal types locked in `legacy_forbid_inherent_impls` (6 LOC)
└── legacy/
    ├── t4.rs                        #   Allowlist `["alfars-executor", "alfars-lab", "alfars-py"]`: 6 drained IDs/DTOs + 21 explicit named re-exports of L0-pinned DTOs + `T4PortfolioError` (`From<crate::error::PortfolioError>`, 105 LOC)
    └── t4/
        ├── records.rs               #   Pruned T4 CN-LOB durable order/fill/run/resource records (`*_cny` schemas, 0 prod `.expect()`, justified `#[allow]`, 2,199 LOC)
        └── target.rs                #   T4 CN target envelope wrapper delegating blending & long-only projection strictly to core `blend` (252 LOC)
crates/alfars-portfolio/tests/
└── public_api_contract.rs           # 5 external public-API contract tests (0 `std::fs`, 0 `Command::new`, 305 LOC)
```

### Internal Acyclic Dependency Rules

- **Strict Core DAG (`0` cycles)**:
  - `error` and `semantics` have **0 internal dependencies** (pure leaves).
  - `target` → `{error, semantics}`.
  - `rounding` → `error`; `valuation` → `error`; `deadzone` → `error`; `blend` → `error`.
  - `planning` → `{error, target, rounding, valuation, deadzone}` (orchestrates valuation, deadzone filtering, lot quantization, and T+1 snapshot delta generation into `TargetPosition` / `RebalancePlan` intents).
  - **Peer orthogonality**: `semantics ⊥ rounding ⊥ valuation ⊥ deadzone ⊥ blend`; `blend ⊥ planning`; `rounding ⊥ valuation ⊥ deadzone`.
- **One-Way Legacy Isolation**:
  - `legacy::t4` → `{blend, target, error}` + L0 contracts/core only.
  - No core module may import `crate::legacy::*` or `alfars_contracts::legacy::*`, and `legacy/` is mechanically forbidden from defining inherent `impl` blocks on core `alfars-portfolio` nominal types via `tools/policy.toml [architecture.legacy_forbid_inherent_impls]`.

### Core Module Boundaries & Visibility

| Module | Owns (Target — ADR-014) | Strictly Forbidden |
|---|---|---|
| **`error`** | Native `PortfolioError` taxonomy & clean `Display` | Re-exporting `alfars_contracts::legacy::portfolio_t4_dto::PortfolioError`, internal module back-edges, L1 I/O errors |
| **`semantics`** | `PositionSemantics`, `SemanticsKind`, `PriceTiming` | Dead `PositionSemantics::new`, broken `normalize_positions`, `PriceView` row-0 indexing |
| **`target`** | `TargetPosition`, `RebalancePlan`, `ExecutionStep`, `CashEvent`, `SettlementTiming`, re-export `OrderSide` | Dead `chain_cash`, `alfars-book` imports, CN-specific `*_cny` wire fields |
| **`rounding`** | Canonical integer-lot / board-lot / min+increment quantization & checked single-asset cap headroom | Broken `alloc::round_targets` (+1.0 index-0 bump), fee/slippage settlement math |
| **`valuation`** | Mark-to-market NAV & drifted-weight computation with contract multipliers | T+1 lot accounting, intraday fill-trimming, L1 market-data loading |
| **`deadzone`** | Weight-level rebalance deadzone with unified mandatory full-exit liquidation bypass | Legacy `DeadZoneRule` / `PriceView` coupling, drifted `1e-9` vs. `1e-12` exit thresholds |
| **`blend`** | Market-agnostic multi-sleeve temporal alignment, allocation-weighted blending & numerical-zero long-only weight projection (`MarketTz`) | Hardcoded `"CN"` market checks, hardcoded `MarketTz::Utc`, `alfars_contracts::legacy` types, alpha-score blending (`alfars-strat`) |
| **`planning`** | Target-notional-to-share-delta parent trade-intent planner unified with T+1 `TieredAccountSnapshot` pending-order netting & sellable clamping | Fee-coupled post-sell `GreedyTopup`, LOB order matching, limit-lock fill settlement (`alfars-executor`), L3 checkpoint I/O |

## Legacy Quarantine, Partial L0 Drain & Downstream Retirement Roadmap

### Asymmetric `alfars_contracts::legacy::portfolio_t4_dto` Split & ADR-015 Handoff

| Type Partition (`30` Total Types, `1,638 LOC`) | Baseline Pinning (`a59c0f8`) | ADR-014 Action | ADR-015 (`alfars-executor`) Follow-Up |
|---|---|---|---|
| **6 Zero-`alfars-data` Types** (`PortfolioPreparationId`, `PortfolioExecutionId`, `PortfolioRunId`, `PortfolioOrderId`, `PortfolioFillId`, `ResolvedPortfolioBook`) | Zero references from L1 `alfars-data`; only consumed by L2–L4 | **Drain immediately in Stage 1** out of `alfars_contracts::legacy::portfolio_t4_dto` into `alfars_portfolio::legacy::t4` | Remain isolated in `alfars_portfolio::legacy::t4` until T4 legacy retirement |
| **24 `alfars-data`-Pinned Types** (request/declaration/snapshot/market/replay DTOs + `T4PortfolioError`) | Directly or transitively consumed by L1 `alfars-data::legacy::execution::{lob_replay, portfolio_pricing, execution_rules}` (L1 cannot depend upward on L2) | Keep temporarily in `alfars_contracts::legacy::portfolio_t4_dto`; re-export strictly inside `alfars_portfolio::legacy::t4` (zero crate-root re-exports; core uses native `error::PortfolioError`) | Once ADR-015 (`alfars-executor`) evicts `alfars-data::legacy::execution` (`12,949 LOC`), retire all 24 types + `exec_decls` to **empty `alfars-contracts::legacy` completely** |

### Policy-Quarantined `legacy::t4` Boundary (`tools/policy.toml [architecture.legacy_quarantine]`)

| Legacy Submodule | Quarantined Responsibility | Allowlist & Zero-Duplication Rules | Exit Direction |
|---|---|---|---|
| `alfars_portfolio::legacy::t4` (`legacy.rs` + `legacy/t4.rs` + `legacy/t4/{records, target}.rs`) | CN-LOB T4 durable order/fill/run/resource records (`*_cny` schemas, pruned of ~28 zero-caller methods), T4 target envelope wrapper (`build_portfolio_target`, `project_long_only_weights`), `6` drained IDs/DTOs, re-exports of the `24` L0-pinned DTOs, and `T4PortfolioError` (`From<crate::error::PortfolioError>`) | Allowlist strictly **`["alfars-executor", "alfars-lab", "alfars-py"]`**; zero crate-root `pub use`; zero `core → legacy` back-edges; `legacy_forbid_inherent_impls` locks every core nominal type; **`legacy::t4::target` delegates blending & weight projection strictly to core `blend`** | Retire once ADR-015 (`alfars-executor`) & L3 `alfars-lab` migrate off T4 CN-LOB wire workflows |

## Cross-Workspace Primitive Absorption (Replace-Don't-Append)

Four pure Depth-2 math primitives (`~591 LOC`, 17 scattered sites) are absorbed vertically in Stage 2 from `alfars-executor` and `alfars-lab`, deleting all original copies in place:

| # | Absorbed Capability | Replaced Locations (`17` Sites) | Target Module in `alfars-portfolio` |
|---|---|---|---|
| **1** | **Mark-to-market valuation & drifted weights** (`~138 LOC`, 4 copies) | `alfars-executor/src/{nav_account.rs, portfolio_t4.rs}`; `alfars-lab/src/{pipeline_runner.rs, pseudo_prod_intraday.rs}` | `valuation` |
| **2** | **Weight-level rebalance deadzone + mandatory full-exit bypass** (`~110 LOC`, 3 copies; unifies `1e-9` vs. `1e-12` exit drift) | `alfars-executor/src/nav_account.rs`; `alfars-lab/src/{pipeline_runner.rs, pseudo_prod_intraday.rs}` | `deadzone` |
| **3** | **Canonical integer-lot / board-lot / min+increment rounding & single-asset cap headroom** (`~120 LOC`, 6 copies) | `alfars-executor/src/{nav_account.rs, account_matrix.rs, portfolio_t4.rs, matching.rs}`; `alfars-lab/src/{pipeline_runner.rs [verbatim max_lots_for_cap_pp], pseudo_prod_intraday.rs}` | `rounding` |
| **4** | **Target-notional-to-share-delta & parent trade-intent planning** (`~223 LOC`, 4 sites + `delta.rs`) | `alfars-lab/src/{pseudo_prod_intraday.rs::plan_rebalance_order, lib.rs::refresh, scheduler.rs::run_backtest}`; `alfars-executor/src/portfolio_t4.rs::activate_target`; `delta.rs` | `planning` |

### Explicitly Reserved (ADR-015) vs. Rejected Scope

| Disposition | Items | Owning Crate / Follow-Up |
|---|---|---|
| **Reserved for ADR-015 (`alfars-executor`)** | Fee/slippage/limit-lock settlement kernels (`~770 LOC` in `pipeline_runner.rs`); fee-coupled post-sell `GreedyTopup` loops (`~245 LOC`); intraday LOB/snapshot matching & fill-trimming (`~2,090 LOC` in `pseudo_prod_intraday.rs`); T4 LOB execution & T+1 lot accounting (`~1,760 LOC` in `portfolio_t4.rs`); `portfolio_price_projection` / `portfolio_rule_maxima` (`~56 LOC` in `portfolio_run.rs`); `alfars-data::legacy::execution` (`12,949 LOC` across 6 files) & remaining 24 L0-pinned DTOs | Depth-3 `alfars-executor` (ADR-015) |
| **Explicitly Rejected (Wrong Layer / Domain)** | `portfolio_run.rs` checkpoint I/O & JSON codecs (`~1,930 LOC`); `resolve_blend_weights_vec` / `blend_weights`; `strat_{research,replay}_allocation.rs` (RAM byte budgets); `account_backtest.rs` / `t2_weights.rs` / `research_opt.rs`; `BacktestReport` L0 promotion | L3 `alfars-lab`, L2 `alfars-strat`, L2 `alfars-book`, ADR-015 / `alfars-diag` |

## Dependency Isolation, Disposition & Safety/CI Lockdown (Implemented)

### Dependency Profile (Pre-ADR-014 Baseline vs. Post-ADR-014 Implemented)

| Dependency Group | Pre-ADR-014 Baseline (`a59c0f8`) | Post-ADR-014 Implemented |
|---|---|---|
| **Upstream Solver Chain** | `alfars-book` (ONLY used by dead `align.rs` & `tests.rs`, dragging transitive `alfars-risk`, `clarabel`, `amd`, `nalgebra`) | **Unloaded physically** (preserves logical Depth 2 in `tools/policy.toml`'s `unidirectional_pipelines`) |
| **Redundant / Unused Prod Deps** | `sha2` (hashing only), `chrono` (unused), `serde_json` (unused) | **All 3 removed** (`sha2` replaced by L0a `alfars_core::codec::canonical_json::Sha256Sink`) |
| **Unused Dev Dependencies** | `approx` (unused), `proptest` (unused) | **`0` dev dependencies** |
| **L1 Dependencies** | None (`0` L1 deps) | **None (`0` L1 prod/dev deps)** |
| **Permitted Workspace & Core Deps** | `alfars-core`, `alfars-contracts`, `serde` | **`alfars-core`, `alfars-contracts`, `serde` only** (**3 total prod deps**, **0 dev deps**) |

### Module & Item Disposition Summary

| Category | Baseline Modules / Items (`a59c0f8`) | Target Action (ADR-014) |
|---|---|---|
| **Direct Delete (`0` External Callers)** | `align.rs` (incl. `_trading`), `alloc.rs` (incl. buggy `round_targets`), old `deadzone.rs`, `merge.rs`, `view.rs` (`aggregate`; `alfars-diag` imports L0b `NetPositionView` directly), `semantics::normalize_positions`, `PositionSemantics::new`, `plan::chain_cash`, `delta::compute_parent_target_deltas` pub shell, `4` unused T4 re-exports, `~28` zero-caller `t4_records` methods, `4` `std::fs` self-audit tests | Delete directly in Stage 1 |
| **Quarantine (`legacy::t4`)** | `t4.rs` (`pub use *` replaced with explicit re-exports of 24 L0-pinned DTOs), `t4_records.rs` (pruned), `t4_target.rs` (delegating to core `blend`), plus `6` drained IDs/DTOs moved out of `alfars-contracts::legacy` | Quarantine under `legacy.rs` + `legacy/t4.rs` + `legacy/t4/{records, target}.rs`; policy allowlist `["alfars-executor", "alfars-lab", "alfars-py"]`; `0` root re-exports; `legacy_forbid_inherent_impls` on all core nominal types |
| **Core 8-Module DAG + 4 Absorptions** | `error`, `semantics`, `target`, `rounding`, `valuation`, `deadzone`, `blend`, `planning` (absorbing `delta.rs` + 4 scattered math groups from `alfars-executor` & `alfars-lab`) | Acyclic Rust 2024 tree (`0` cycles, `0` `mod.rs`, `0` `pub use *`, `0` `#[path]`); `3 prod / 0 dev` deps; configurable `MarketTz`; unified deadzone exit threshold |

### Safety Ratchet, Independent Oracle & Python Surface Lockdown (Implemented)

1. **`#![forbid(unsafe_code)]` & 9th 7/7 strict lint ratchet**: Retains `#![forbid(unsafe_code)]`, eliminated the `1` prod `.expect()`, added reasons to all `4` `#[allow(clippy::too_many_arguments)]`, eliminated `pub use *`, unused deps, and `4` `std::fs` tests, and locked `crates/alfars-portfolio/src/lib.rs` into `tools/policy.toml [strict_lint_ratchet]` (**7/7 lints**, **`9/21`** locked crates) alongside **23** locked core nominal types in `legacy_forbid_inherent_impls`.
2. **External contract suite & offline CI**: `crates/alfars-portfolio/tests/public_api_contract.rs` (`5` tests) and `--lib` (`16` tests) run offline in `Makefile` and `.github/workflows/ci.yml` (`21` passed total).
3. **Independent pure-NumPy/stdlib reference oracle**: Offline **`py-alfars/tests/oracles/portfolio_rebalance_oracle.py`** (`1,028 LOC`, pure NumPy + stdlib only, zero `scipy`/`pandas`/`vectorbt`/`sklearn`/`cvxpy`/`clarabel`/`lightgbm`/`alfars` runtime imports) cross-checks sleeve blending & long-only projection, MTM NAV & drifted weights, deadzone + mandatory full-exit bypass, integer-lot/cap rounding, and target-notional/T+1 snapshot planning in `py-alfars/tests/test_human_oracles.py` & CI.
4. **3-place Python surface expansion & repair**: Synced across `crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, and `py-alfars/alfars/__init__.pyi` to expose stateless **`alfars.blend_sleeves`** and **`alfars.plan_portfolio_rebalance`**, repaired all `8` existing `Portfolio*` classes (`__repr__`, docstrings, `.pyi` `str` unions on `window`/`research_cutoff` & `Literal` enums, `YYYYMMDD` `int` vs. `str`/`date` parity), and wired offline `py-alfars/tests/test_portfolio_core.py` (`424 LOC`) into `Makefile` & CI.

## Staged Implementation Summary (Stages 1–3 Complete)

Full stage criteria and metrics live in [ADR-014](../../../decisions/ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md#staged-vertical-implementation-summary-stages-13-complete):

1. **Stage 1 (Complete — `f72f07d`)**: Pruned all 31 zero-caller items and ~28 zero-caller methods; unloaded `alfars-book`/`sha2`/4 unused deps (`3 prod / 0 dev`) and decoupled `alfars-diag`; built core `error`, `semantics`, `target`, and market-agnostic `blend`; drained `6` zero-`alfars-data` types out of `alfars-contracts::legacy` into `legacy::t4` delegating to core `blend`; eliminated `.expect()`/`pub use *`/bare `#[allow]`/`std::fs` tests; locked `alfars-portfolio` as the **9th** 7/7 `[strict_lint_ratchet]` crate; added `tests/public_api_contract.rs` in CI.
2. **Stage 2 (Complete — `9cf97d5`)**: Vertically implemented `valuation`, `deadzone`, `rounding`, and `planning` and replaced all 17 scattered copies (`-674` deleted / net `-236 LOC`) in place across `alfars-executor` and `alfars-lab`, unifying `FULL_EXIT_WEIGHT_EPS = 1e-12` and fixing `pipeline_runner.rs:5282`.
3. **Stage 3 (Complete — Closeout)**: Added `plan_portfolio_rebalance` (`PortfolioRebalanceConfig`, `PortfolioRebalanceOutput`, 23 locked types in `legacy_forbid_inherent_impls`), exposed `alfars.blend_sleeves` & `alfars.plan_portfolio_rebalance`, repaired all `8` `Portfolio*` Python classes & `.pyi`, delivered offline pure-NumPy `portfolio_rebalance_oracle.py` (`1,028 LOC`) & `test_portfolio_core.py` (`424 LOC`) in CI, and closed out all living docs.

## Architectural Invariants

- **Strict Acyclic 8-Module Core DAG & Rust 2024 Layout**: `error` & `semantics` pure leaves; `target` → `{error, semantics}`; `{rounding, valuation, deadzone, blend}` → `error`; `planning` → `{error, target, rounding, valuation, deadzone}`; zero `core → legacy/` back-edges; `0` `mod.rs`, `0` `pub use *`, `0` `#[path]`.
- **Minimal 3-Prod / 0-Dev Profile & Logical Depth 2**: Depends strictly on `alfars-core`, `alfars-contracts`, and `serde` (`0` dev deps, `0` `alfars-book`, `0` L1 deps, `0` direct `sha2`/`chrono`/`serde_json`), while remaining at logical Depth 2 in `tools/policy.toml`'s unidirectional allocation pipeline `["alfars-risk", "alfars-book", "alfars-portfolio", "alfars-executor"]`.
- **Market-Agnostic Core & Policy-Guarded `legacy::t4`**: Zero `alfars_contracts::legacy`, zero `"CN"` hardcoding, zero hardcoded `MarketTz::Utc`, and zero `*_cny` fields in core; `6` zero-`alfars-data` types drained from L0 into `legacy::t4` (remaining `24` handed off to ADR-015); `legacy::t4` allowlist strictly `["alfars-executor", "alfars-lab", "alfars-py"]`, zero root re-exports, `legacy_forbid_inherent_impls` on all core types, and one-way delegation to core `blend`.
- **Single Authoritative Owner of Four Pure Depth-2 Primitives**: Sole owner of MTM valuation/drifted weights, weight-level deadzone + full-exit bypass, canonical lot rounding + cap headroom, and target-notional/T+1 parent rebalance planning — zero duplicate copies in `alfars-executor`/`alfars-lab`, zero execution-settlement or L3-checkpoint leakage.
- **Panic-Safe `#![forbid(unsafe_code)]`, 9th 7/7 Strict Lint Ratchet, Offline CI & Pure-NumPy Oracle**: Locked as **9th / 21** `[strict_lint_ratchet]` crate (7/7), zero prod `.unwrap()`/`.expect()`/bare `#[allow]`/`std::fs` tests, offline `--lib` & `public_api_contract.rs` CI coverage, synchronized 3-place Python surface, and active pure-NumPy `portfolio_rebalance_oracle.py`.
