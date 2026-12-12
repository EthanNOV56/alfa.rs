# `alfars` Architecture

> Layer: **L4 Surface / Pure-Rust Workspace Facade (`alfars` · 100% Legacy-Free)** · Governing ADR: [ADR-022](../../../decisions/ADR-022-l4-facade-server-and-cli-decomposition.md) (**Accepted / Implemented — Stages 1–3 Complete · 17th / 21 7/7 `[strict_lint_ratchet]` Crate**)
> Scope: **Implemented living architecture & boundaries (ADR-022 Stage 1 Complete)** contrasted against the verified pre-ADR-022 baseline (`f1b09cf`). Behavioral specifications live in [`specifications/l4/alfars-facade-and-server.md`](../../../specifications/l4/alfars-facade-and-server.md).

## Purpose & Responsibility Boundaries

- **Owns (Implemented — ADR-022 Stage 1 Complete)**:
  - **Complete, zero-logic pure-Rust facade over all `17` L0–L3 domain crates**:
    - Re-exports all three L0 crates cleanly: `alfars_core::{codec, ids, provenance, time}`, `alfars_contracts as contracts`, and `alfars_finmath as finmath`.
    - Re-exports both L1 crates: `alfars_data as data` and `alfars_persistence as persistence` (plus clean core convenience re-exports `PersistenceLimits`, `ResearchLocalPersistenceConfig`, `ResearchLocalPersistenceStore`).
    - Re-exports all seven L2 pure-compute crates: `expr`, `strat`, `risk`, `book`, `portfolio`, `executor`, `diag`.
    - Re-exports all five L3 workflow & governance crates: `audit`, `warehouse`, `mine`, `lab`, `distributed` (plus `lab::ResearchBundleError`).
    - Forwards the optional `gpu = ["alfars-lab/gpu", "alfars-distributed/gpu"]` feature cleanly.
  - **Workspace-level cross-crate integration contracts & Criterion benchmarks**:
    - Offline synthetic pure-Rust end-to-end tests verifying L0 → L1 → L2 → L3 composability strictly through the `alfars::*` facade surface.
    - Clean Criterion solver, expression, data-slice, and execution benchmarks (`benches/*.rs`) with zero external data requirements for offline suites.
- **Pure Facade Principle**:
  - `crates/alfars` adds **zero business algorithms, zero state, zero external production dependencies, and zero `legacy::*` re-exports or imports**. Every domain type and computation lives strictly inside its authoritative L0–L3 owning crate.
- **Does NOT Own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Python / PyO3 / NumPy / Arrow C-ABI bindings & three-place Python surface sync** → owned strictly by sibling L4 `alfars-py` and `py-alfars/tests/test_lib_surface.py` (never tested via brittle cross-crate `include_str!` hacks inside `crates/alfars/src/lib.rs`).
  - **HTTP serving or operational daemon lifecycles** → owned strictly by sibling L4 [`alfars-server`](alfars-server.md).
  - **Write-side vendor data ingestion, lake migration & CLI binaries** → owned strictly by sibling L4 [`alfars-cli`](alfars-cli.md).
  - **Quarantined legacy APIs (`*::legacy::*`)** → never re-exported from `crates/alfars/src/lib.rs` and never imported by `crates/alfars` tests or benches; `tools/check_policy.py` enforces that `alfars::<subcrate>::legacy::*` aliases cannot bypass `[architecture.legacy_quarantine]`.
  - **Internal L2 kernel white-box tests** → owned strictly by each L2 crate's own `--lib` unit test suite (never included via `#[path = "../../alfars-expr/src/..."]`).

## Pre-ADR-022 Baseline (`f1b09cf`) vs. Implemented Architecture (ADR-022 Stage 1 Complete)

> **Status**: `ADR-022` is **Accepted / Implemented (Stages 1–3 Complete)**. The left column records the verified baseline (`crates/alfars` at commit `f1b09cf`); the right column records the verified implemented architecture.

| Dimension | Pre-ADR-022 Baseline (Verified, `f1b09cf`) | Implemented Architecture (ADR-022 Stage 1 Complete) |
|---|---|---|
| **Crate Footprint & Root Surface** | `17` `.rs` files (`4,240` LOC: `38` prod in `src/lib.rs` + `4,202` test/bench); re-exports only `15/17` L0–L3 crates (missing `contracts`, `finmath`, and `core::ids`); exports `22` zero-caller `lab::legacy::research_bundle_legacy` root symbols (`src/lib.rs:25–34`); inline `b23`/`b24` `include_str!` hacks (`src/lib.rs:39–170`). | `15` `.rs` files (`3,339` LOC: `44` prod + `65` inline test in `src/lib.rs` + `1,218` integration + `2,012` bench; `-901` LOC); thin `#![forbid(unsafe_code)]` `src/lib.rs` re-exporting all **`17/17` L0–L3 core crates** (`contracts`, `finmath`, and `core::ids` added; `22` zero-caller `research_bundle_legacy` root exports and `b23`/`b24` `include_str!` hacks deleted). |
| **Legacy Quarantine & Policy Guard** | Consumes **`9`** `[architecture.legacy_quarantine]` allowlists (incl. stale `alfars_book::legacy::neutral_qp`) + **`1` unallowlisted facade-alias bypass** (`alfars::executor::legacy::research` in `tests/e2e_full_flow.rs:215–216`) missed by `tools/check_policy.py`. | **100% legacy-free (`9 → 0` allowlists, zero `legacy::*` anywhere)**; `tools/check_policy.py` extended to detect `alfars::<subcrate>::legacy::*` facade aliases workspace-wide (`test_policy_guard.py` verified). |
| **Cargo Dependency Profile** | **`15` prod / `12` dev deps**: `6` unused dev deps (`approx`, `flate2`, `proptest`, `rand`, workspace-dead `rand_distr`, `alfars-data[test-support]`) + `3` indirect `num-*` (`num-bigint`, `num-integer`, `num-traits`) via obsolete `#[path]` hack in `expr_operator_expansion.rs`. | **`17` prod (all L0–L3 workspace crates, `0` external prod deps) / `2` dev deps** (`criterion`, `parquet` for `data_slice` bench); `9` dev-deps dropped and workspace-dead `rand_distr` & `flate2` removed from root `Cargo.toml`. |
| **Integration Tests & Benchmarks** | `10` integration tests (`9/10` excluded from CI): `expr_operator_expansion.rs` uses obsolete `#[path]` kernel hack; `t2_weights_pit.rs` imports `executor::legacy::serial_matrix`; `e2e_full_flow.rs`, `e2e_paper_dual_control.rs`, `data_q1_dataset.rs` hard-panic on missing local data; `account_backtest_vectorbt.rs` & `factor_backtest_vectorbt.rs` shell out to external pytest. | `0` `#[path]` hacks (`expr_operator_expansion.rs` tests public `OperatorRegistry` surface cleanly); `t2_weights_pit.rs` migrated to clean core `alfars::executor`; `e2e_paper_dual_control.rs` & `data_q1_dataset.rs` deleted; `e2e_full_flow.rs` replaced with clean offline synthetic L0–L3 core E2E; `data_q1_core`, `data_q1_engine`, `strat_public_api` enrolled; external VectorBT wrappers `#[ignore]`-gated (`2` lib + `11` integration + `2` ignored). |
| **Lint Ratchet & CI Enrollment** | `#![forbid(unsafe_code)]` active, NOT on `[strict_lint_ratchet]`; `.github/workflows/ci.yml:47` omits `-p alfars --lib`; only `expr_operator_expansion` runs in CI. | Locked as **`17th / 21` 7/7 `[strict_lint_ratchet]` crate**; `cargo test -p alfars --lib` and `cargo test -p alfars --test '*'` enrolled in both `Makefile` and `.github/workflows/ci.yml`. |

## Cross-Layer Seam: L4 Pure-Rust Facade (`alfars` ↔ L0–L3)

`crates/alfars` is a strict **L4 leaf** — no other workspace crate depends on `alfars`, and `alfars` re-exports all `17` L0–L3 domain crates with zero external production dependencies:

```text
[Pure-Rust Library Consumers, Integration Tests & Criterion Benchmarks]
                                  │
                                  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ L4 · crates/alfars (100% Legacy-Free Pure-Rust Facade · 17th Ratchet)      │
│   src/lib.rs:                                                              │
│     L0: codec · ids · provenance · time · contracts · finmath              │
│     L1: data · persistence (+ PersistenceLimits, ResearchLocalPersistence*)│
│     L2: expr · strat · risk · book · portfolio · executor · diag           │
│     L3: audit · warehouse · mine · lab (+ ResearchBundleError) · distributed│
└──────────┬──────────────┬────────────────────────┬─────────────────────────┘
           ▼              ▼                        ▼
      [L0 Crates]    [L1 Crates]             [L2 & L3 Crates]
      alfars-core    alfars-data             7 L2 Pure-Compute Engines
      alfars-contracts alfars-persistence    5 L3 Workflows & Governance
      alfars-finmath   (100% Legacy-Free)
```

## Implemented Topology (Rust 2024 Edition — ADR-022 Stage 1 Complete)

```mermaid
flowchart TB
    subgraph ALFARS["L4 · crates/alfars (100% Legacy-Free · 17th Ratchet · #![forbid(unsafe_code)])"]
        lib["src/lib.rs (Complete 17-Crate L0-L3 Facade · Zero Legacy Re-Exports · Surface Unit Tests)"]
        tests["tests/ (Clean Offline Core Suites: e2e_full_flow · t2_weights_pit · expr_operator_expansion · data_q1_core · data_q1_engine · strat_public_api)"]
        vbt["tests/ (External-Env Ignored Suites: account_backtest_vectorbt · factor_backtest_vectorbt)"]
        benches["benches/ (6 Criterion Benchmarks: expr_eval · data_slice · opt_solve · executor_matching · executor_matrix_screen · gpu)"]

        tests --> lib
        vbt --> lib
        benches --> lib
    end

    subgraph L0L3["All 17 L0-L3 Workspace Crates (0 External Prod Deps)"]
        l0["L0 (alfars-core · alfars-contracts · alfars-finmath)"]
        l1["L1 (alfars-data · alfars-persistence)"]
        l2["L2 (alfars-expr · alfars-strat · alfars-risk · alfars-book · alfars-portfolio · alfars-executor · alfars-diag)"]
        l3["L3 (alfars-audit · alfars-warehouse · alfars-mine · alfars-lab · alfars-distributed)"]
    end

    lib --> l0
    lib --> l1
    lib --> l2
    lib --> l3
```

```text
crates/alfars/
├── Cargo.toml                           # 17 L0-L3 workspace prod deps (0 external) · 2 dev deps (criterion, parquet) · gpu feature
├── src/
│   └── lib.rs                           # `#![forbid(unsafe_code)]`, 7/7 `[strict_lint_ratchet]` (17th / 21), complete L0-L3 facade + offline surface unit tests
├── tests/                               # Offline core integration suites wired into Makefile & CI (`--test '*'`)
│   ├── data_q1_core.rs                  # Q1 frequency & alignment expression contracts (offline)
│   ├── data_q1_engine.rs                # Q1 catalog wire-label & expression surface contracts (offline)
│   ├── e2e_full_flow.rs                 # Clean offline synthetic L0 -> L1 -> L2 -> L3 pure-Rust E2E (replaces legacy tick test)
│   ├── expr_operator_expansion.rs       # Clean public OperatorRegistry & desugar verification (zero `#[path]` kernel hack)
│   ├── strat_public_api.rs              # Native LGBM declaration surface verification (offline)
│   ├── t2_weights_pit.rs                # PIT statutory fee & T2 cost tests migrated to clean core `alfars::executor`
│   ├── account_backtest_vectorbt.rs     # `#[ignore]`-gated external real-data VectorBT anchor
│   └── factor_backtest_vectorbt.rs      # `#[ignore]`-gated external real-data VectorBT anchor
└── benches/                             # 6 Criterion benchmark harnesses (`cargo check -p alfars --benches` in CI)
```

## Legacy Drainage, Test Disposition & Dependency Diet

### Legacy Quarantine Exit (`9 → 0` Allowlists) & Policy Guard Fix

| # | Baseline Allowlist / Bypass (`f1b09cf`) | Baseline Usage in `crates/alfars` | Target Stage-1 Action |
|---|---|---|---|
| **1** | `alfars_expr::legacy::registry` | `tests/e2e_paper_dual_control.rs:49` | Delete broken local-tick test → **exited** |
| **2** | `alfars_strat::legacy::factor_warehouse` | `src/lib.rs:47` (`b23_public_surface_tests`) | Delete brittle `include_str!` hack → **exited** |
| **3** | `alfars_book::legacy::neutral_qp` | Zero remaining usages (stale allowlist) | Remove stale entry → **exited** |
| **4** | `alfars_executor::legacy::serial_matrix` | `tests/t2_weights_pit.rs:3` | Migrate to clean core `alfars::executor` → **exited** |
| **5** | `alfars_lab::legacy::task_graph` | `tests/e2e_full_flow.rs:9` | Replace with clean synthetic core E2E → **exited** |
| **6–7** | `alfars_lab::legacy::{strat_legacy, opt_portfolio_legacy}` | `src/lib.rs:43, 45` (`b23_public_surface_tests`) | Delete brittle `include_str!` hack → **both exited** |
| **8** | `alfars_lab::legacy::execution_legacy` | `tests/e2e_paper_dual_control.rs:6` | Delete broken local-tick test → **exited** |
| **9** | `alfars_lab::legacy::research_bundle_legacy` | `src/lib.rs:25–34` (0-caller root re-exports) & `src/lib.rs:44, 81` | Delete 0-caller root re-exports & `b23` hack → **exited** |
| **Bypass** | `alfars::executor::legacy::research` *(unallowlisted!)* | `tests/e2e_full_flow.rs:215–216` (missed by `check_policy.py`) | Replace `e2e_full_flow.rs` AND harden `tools/check_policy.py` to detect `alfars::<subcrate>::legacy::*` aliases workspace-wide |

### Dependency Diet (`15 prod / 12 dev` → `17 prod / 2 dev`)

| Dependency Group | Pre-ADR-022 Baseline (`f1b09cf`) | Implemented State (ADR-022 Stage 1 Complete) |
|---|---|---|
| **Workspace Production Dependencies (`15 → 17`)** | `15` crates (omits `alfars-contracts`, `alfars-finmath`) | **All `17` L0–L3 crates** (`+alfars-contracts`, `+alfars-finmath`; `0` external prod deps) |
| **Retained Dev Dependencies (`2`)** | `criterion`, `parquet` | `criterion`, `parquet` (for `benches/data_slice.rs`) |
| **Dropped Dev Dependencies (`10`)** | `alfars-contracts` (promoted to prod), `alfars-data[test-support]`, `approx`, `flate2`, `num-bigint`, `num-integer`, `num-traits`, `proptest`, `rand`, workspace-dead `rand_distr` | **All dropped** (`rand_distr` and `flate2` also deleted from workspace root `Cargo.toml`) |

## Architectural Invariants

- **Complete Pure-Rust Core Facade**: All `17` L0–L3 crates and all four `alfars-core` modules (`codec`, `ids`, `provenance`, `time`) are exported uniformly with zero external production dependencies and zero `legacy::*` exports.
- **100% Legacy-Free & Alias-Guarded**: `crates/alfars` holds **`0`** `[architecture.legacy_quarantine]` allowlists, and `tools/check_policy.py` mechanically blocks facade-aliased `alfars::<subcrate>::legacy::*` imports across the entire workspace.
- **Zero `#[path]` Hacks & Zero Cross-Crate `include_str!` Tests**: Every integration test exercises strictly public Rust APIs; Python surface sync remains exclusively in AST-checked `py-alfars/tests/test_lib_surface.py`.
- **17th 7/7 `[strict_lint_ratchet]` Crate & Offline CI**: `#![forbid(unsafe_code)]`, 7/7 strict lints locked in `tools/policy.toml`, and `cargo test -p alfars --lib --test '*'` green in both `Makefile` and `.github/workflows/ci.yml`.
