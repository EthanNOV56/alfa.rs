# `alfars-py` Architecture

> Layer: **L4 Surface / Python & PyO3 Extension Module (`crates/alfars-py` + `py-alfars/` · 100% Legacy-Free · `cp311-abi3`)** · Governing ADR: [ADR-023](../../../decisions/ADR-023-l4-alfars-py-abi3-and-legacy-exit.md) (**Implemented — Stages 1–3 Complete · 20th / 21 7/7 `[strict_lint_ratchet]` Crate · All 4/4 L4 Crates 100% Legacy-Free**)
> Scope: **Implemented living architecture & boundaries (ADR-023 Stages 1–3 Complete)** contrasted against the verified pre-ADR-023 baseline (`f7170dd`). Behavioral specifications live in [`docs/developer/specifications/l4/alfars-py.md`](../../../specifications/l4/alfars-py.md).

## Purpose & Responsibility Boundaries

- **Owns (Implemented — ADR-023 Stages 1–3)**:
  - **Native Python extension module (`alfars._core`) & thin Python package surface (`py-alfars/`)**:
    - Exclusively isolates `pyo3` and `numpy` within the workspace (`tools/policy.toml [architecture.heavy_deps]`) and builds **`cp311-abi3` Limited-API wheels** (`pyo3/abi3-py311` + `pyo3/extension-module`), supporting Python `3.11`, `3.12`, `3.13`, `3.14` (and future minor versions) from a single wheel per OS/arch.
    - Enforces strict **three-place surface synchronization** across `crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, and `py-alfars/alfars/__init__.pyi` (plus `py.typed` and the `python -m alfars board` entrypoint in `py-alfars/alfars/__main__.py`).
  - **Thin marshaling, zero-copy buffer bridges & read-only `Mapping` presentation**:
    - NumPy (`rust-numpy`) 1D/2D array exchange and Arrow C Stream PyCapsule (`__arrow_c_stream__`) import in `arrow_bridge.rs` (sole audited `unsafe` block at `arrow_bridge.rs:91`).
    - Six typed read-only `Mapping` report classes (`QuantileReport`, `QuantileReportCollection`, `BacktestResult`, `BacktestComparison`, `FactorLedgerReport`, `StrategyLedgerReport`) implementing the full Python `collections.abc.Mapping` protocol + `Mapping.register(cls)` without subclassing `PyDict`.
    - Clean declarative L0–L3 bindings: `AlfarsLab` + `7` core namespace handles (`lab.data`, `lab.universe`, `lab.factor`, `lab.strat`, `lab.opt`, `lab.ml`, `lab.cluster`), `DataSpec` PIT join specs, `Pipeline` / `LinearSpec` / `LgbmSpec` / `OnlineExpertSpec` / `BlendSpec`, `BookSpec` / `OptResult`, `DeclarativeFactorWarehouse` / `FactorBoardServer`, `Governance` & `Audit` surfaces, `TrialLedgerConfig`, and all `17` clean top-level `#[pyfunction]`s.
    - Explicit `py.detach(...)` GIL release around blocking Rust compute/IO and deterministic `AlfarsError` / `LookaheadError` exception classification.
- **Thin-Binding Principle (ADR-002 Alignment)**:
  - `crates/alfars-py` translates Python values into clean L0–L3 Rust calls and projects Rust value outputs back to Python/NumPy/Arrow/DataFrame structures. It owns **zero quantitative algorithms, zero raw filesystem mutations, zero cryptographic hashing, and zero legacy wrappers**.
- **Does NOT Own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Quarantined legacy APIs (`*::legacy::*`)** → permanently exited (`18 → 0` `[architecture.legacy_quarantine]` allowlists, zero `legacy/` module); the `~71` legacy-only Python classes and `11` legacy-only non-CI Python suites retire completely.
  - **Raw `std::fs` directory/file/permission orchestration & scratch tempdirs** → owned strictly by L1 [`alfars-persistence`](../l1/alfars-persistence.md) (`ScratchDirectory`, atomic FS) and L3 [`alfars-warehouse`](../l3/alfars-warehouse.md) / [`alfars-lab`](../l3/alfars-lab.md).
  - **SHA-256 hashing (`Sha256Sink` / `Sha256Hex`) & time/calendar primitives** → owned strictly by L0a [`alfars-core`](../l0/README.md) (direct `sha2` is forbidden in `alfars-py`).
  - **Portfolio weight/trade transforms & T+1 executed turnover math** → owned strictly by L2 [`alfars-book`](../l2/alfars-book.md) / [`alfars-portfolio`](../l2/alfars-portfolio.md) / [`alfars-executor`](../l2/alfars-executor.md) (never reimplemented in L4 wrappers).
  - **Pure-Rust workspace facade, Axum HTTP control plane & operational CLIs** → owned strictly by sibling L4 [`alfars`](alfars.md), [`alfars-server`](alfars-server.md), and [`alfars-cli`](alfars-cli.md).

## Pre-ADR-023 Baseline (`f7170dd`) vs. Implemented Architecture (ADR-023 Stages 1–3 Complete)

> **Status**: `ADR-023` is **Implemented (Stages 1–3 Complete)**. The left column records the verified baseline (`crates/alfars-py` + `py-alfars/` at commit `f7170dd`); the right column records the verified post-Stage-3 implementation.

| Dimension | Pre-ADR-023 Baseline (Verified, `f7170dd`) | Implemented Architecture (ADR-023 Stages 1–3 Complete) |
|---|---|---|
| **Wheel ABI & Release Matrix** | `6` `extends = PyDict` classes block `pyo3/abi3-py311` (PEP 697 requires Python `3.12+`); `.github/workflows/release.yml` compiles **`8` wheels** (`4` Linux + `4` parallel `macos-15` matrix jobs). | **`0` `extends = PyDict` classes** (`6` typed `Mapping` classes + `Mapping.register` + `.pyi` `Mapping[...]`); **`pyo3/abi3-py311`** enabled (`_core.abi3.so`); **`2` wheels total** (`1` Linux + `1` single-job `macos-15` arm64 `cp311-abi3`), smoke-tested on Python `3.11`–`3.14` (~75% macOS CI cost reduction). |
| **Crate Footprint & Monoliths** | `39` `.rs` files (`46,079` LOC: `46,012` prod / `67` dead `#[cfg(test)]` helpers in `strat.rs:722–788`, `0` `#[test]` fns); `1` `mod.rs` (`ns/mod.rs`); **`16` monoliths `>1,200` prod LOC** (max `pipeline.rs` `5,283`, `dataspec.rs` `3,727`, `reports.rs` `3,339`). | **`75` balanced Rust 2024 files (`38,218` prod / `0` test LOC; `-7,861` net LOC vs. baseline)**: **`0` `mod.rs`** (`ns.rs`), **`0` single-file dirs**, **`0` `#[path]`**, **`0` `pub use *`**, `0` cycles; all **`9` surviving monoliths** split (**max prod `lab.rs` `1,129` LOC**, `74/75` files `≤ 992` LOC). |
| **Public Python Surface & Legacy Quarantine** | `__all__ = 174` (`155` classes = `82` core + `2` dual-used + `71` legacy-only; `2` exceptions; `17` fns); consumes **`18 / 25`** workspace legacy allowlists (sole consumer of `4` `alfars_lab::legacy::*` subtrees); `11` legacy-only non-CI Python suites. | **100% legacy-free (`18 → 0` allowlists, `0` `::legacy::`, `0` `legacy/` module — all `4/4` L4 crates legacy-free)**; `__all__ = 103` (`84` classes + `17` fns + `2` exceptions; `71` legacy classes & `11` legacy-only suites retired); all **`9` Category (B) clean seams** preserved; `4` `alfars_lab::legacy::*` subtrees drained to `[]` for ADR-024. |
| **Thinness & Cargo Dependencies** | **`26` prod / `0` dev deps** (`16` workspace + `10` external incl. dead `uuid`, direct `sha2`, direct `ndarray`, `tempfile`); raw `std::fs` in `warehouse.rs` & `ns/factor.rs`, `TrialLedger` hashing/auto-record, 6× symbol permutation, `OptResult` & T1 turnover math in L4. | **`22` prod / `0` dev deps** (`16` workspace + `6` external: `arrow`, `chrono`, `numpy`, `pyo3`, `serde`, `serde_json`; dropped `uuid`, `sha2`, `ndarray`, `tempfile`); `0` raw `std::fs`; all `24/24` caller-backed L1–L3 push-down/seam APIs wired (`0` zero-caller `pub`). |
| **Strict-Lint Ratchet, `unsafe` & CI** | Outside `[strict_lint_ratchet]` (`19/21` locked); `1` audited `unsafe` (`arrow_bridge.rs:91`); `229` `unreachable_pub`, `1` unused dep (`uuid`), `29` `unused_self`, `11` dead test `.unwrap()`, `25` internal `too_many_arguments`; CI filters `test_lib_surface.py` and skips `test_factor_cache.py`/`test_factor_postprocess.py`. | **`20th / 21` 7/7 `[strict_lint_ratchet]` crate** under `#![deny(unsafe_code, unreachable_pub)]` (sole audited `arrow_bridge.rs:91`); `0` `unreachable_pub`, `0` unused deps, `0` `unused_self`, `0` dead test unwraps, `0` internal `too_many_arguments`, `0` banned allows; unfiltered `test_lib_surface.py` + `test_factor_cache.py` + `test_factor_postprocess.py` enrolled (**`32` CI Python suites, `378 passed, 2 skipped`** offline). |

## Cross-Layer Seam: L4 Python Extension Surface (`py-alfars/` ↔ `alfars-py` ↔ L0–L3)

`crates/alfars-py` sits strictly at **L4** (zero downstream Rust workspace crates) and serves as the sole C-ABI / Python boundary for the entire workspace:

```text
[Python Researchers, Notebooks, pytest Suites & Polars/Pandas/PyArrow/NumPy]
                                  │
                                  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ py-alfars/ (cp311-abi3 Single Wheel per OS · 3-Place Synced Surface)       │
│   alfars/__init__.py   (Core Re-Exports + Mapping.register for 6 Reports)  │
│   alfars/__init__.pyi  (PEP 484 Typed Stubs · Mapping[...] Report Bases)   │
│   alfars/__main__.py   (python -m alfars board) · py.typed                 │
└─────────────────────────────────┬──────────────────────────────────────────┘
                                  │ PyO3 abi3-py311 + NumPy + Arrow PyCapsule
                                  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ L4 · crates/alfars-py (100% Legacy-Free · 20th Ratchet · 22 Prod / 0 Dev)  │
│   Foundation:  arrow_bridge (sole unsafe) · conversions/* · data_env       │
│   Specs/Rpts:  dataspec/* · reports/* (4 Mapping) · trial_ledger (2 Map)   │
│                opt_spec/*                                                  │
│   Domains:     audit · governance · diag · executor · factor · mine · opt  │
│                portfolio · strat · warehouse · declarative_warehouse/*     │
│                cluster_warehouse                                           │
│   Sessions/NS: lab/* · lab_direct · lab_quantiles · lab_backtest/*         │
│                pipeline/* · ns.rs + ns/{data, universe, factor/*,          │
│                factor_ops, strat, opt, ml, cluster}.rs                     │
└──────────┬──────────────────────────────┬──────────────────────────────────┘
           ▼                              ▼
  [L2 & L3 Clean Core Planes]    [L0 & L1 Clean Core Foundation]
  L3: audit · warehouse · mine   L1: alfars-data (read-only scans/PIT)
      lab · distributed              alfars-persistence (100% legacy-free:
  L2: expr · strat · risk · book       ScratchDirectory, atomic FS)
      portfolio · executor · diag L0: alfars-core (Sha256Sink, time, codec)
                                      alfars-contracts (domain IDs & DTOs)
```

## Implemented Module Topology (Rust 2024 Edition — ADR-023 Stages 1–3 Complete)

```mermaid
flowchart TB
    subgraph PY["py-alfars/ (Python Facade · cp311-abi3 Wheel · Unfiltered test_lib_surface)"]
        p_init["alfars/__init__.py (Clean Core Exports · Mapping.register x6)"]
        p_pyi["alfars/__init__.pyi + py.typed (PEP 484 Stubs · Mapping Bases)"]
        p_main["alfars/__main__.py (python -m alfars board)"]
        p_main --> p_init
    end

    subgraph RUST["L4 · crates/alfars-py (Balanced Rust 2024 DAG · 0 mod.rs · 0 Legacy · #![deny(unsafe_code)])"]
        d0["Depth 0 · Boundary Leaves (arrow_bridge [Sole unsafe] · conversions/* · data_env)"]
        d1["Depth 1 · Specs & Mapping Reports (dataspec/* · reports/* [4 Mapping] · trial_ledger [2 Mapping] · opt_spec/*)"]
        d2["Depth 2 · Clean Domain Modules (audit · governance · diag · executor · factor · mine · opt · portfolio · strat · warehouse · declarative_warehouse/* · cluster_warehouse)"]
        d3["Depth 3 · Lab & Pipeline Sessions (lab/* · lab_direct · lab_quantiles · lab_backtest/* · pipeline/*)"]
        d4["Depth 4 · Lab Namespaces (ns.rs · ns/{data, universe, factor/*, factor_ops, strat, opt, ml, cluster}.rs)"]
        root["Depth 5 · lib.rs (alfars._core Registration · AlfarsError · LookaheadError · 20th Ratchet)"]

        d1 --> d0
        d2 --> d0
        d2 --> d1
        d3 --> d0
        d3 --> d1
        d3 --> d2
        d4 --> d0
        d4 --> d1
        d4 --> d2
        d4 --> d3
        root --> d1
        root --> d2
        root --> d3
        root --> d4
    end

    p_init --> root
```

```text
crates/alfars-py/src/                  # Implemented Acyclic Rust 2024 Layout (75 files · 38,218 prod LOC · 0 mod.rs · 0 single-file dirs · 0 #[path] · 0 pub use * · max prod 1,129 LOC)
├── lib.rs                             # `#![deny(unsafe_code, unreachable_pub)]`, 7/7 `[strict_lint_ratchet]` (20th / 21), `alfars._core` registration, `AlfarsError`/`LookaheadError`
├── arrow_bridge.rs                    # [Depth 0] Arrow C Stream PyCapsule bridge (sole audited `unsafe` at line 91, allowlisted in `tools/policy.toml`)
├── conversions.rs + conversions/{errors, time, arrays, domain}.rs
│                                      # [Depth 0] Split from 2,141 LOC monolith: `LabError` mapping, date/window codecs, single `canonical_symbol_perm`, domain structs
├── data_env.rs                        # [Depth 0] Clean `DataSource` & `DataEnv` (legacy `DataSyncConfig`/`UniverseDefinition` deleted)
├── dataspec.rs + dataspec/{extract, sources, event_joins, asof_joins, market_joins, spec}.rs
│                                      # [Depth 1] Split from 3,727 LOC monolith: `DataSpec`, `UniverseSpec`, `SessionClock`, `TableSource`, PIT join specs
├── reports.rs + reports/{mapping, specs, quantile, backtest_helpers, backtest, comparison}.rs
│                                      # [Depth 1] Split from 3,339 LOC monolith: shared 11-fn read-only `Mapping` primitives, `ExecutionSpec`, `BacktestSpec`, `Tearsheet`, `EpochView`, 4 `Mapping` reports
├── trial_ledger.rs                    # [Depth 1] `TrialLedgerConfig` + 2 `Mapping` reports (`FactorLedgerReport`, `StrategyLedgerReport`)
├── opt_spec.rs + opt_spec/{parse, book_spec, opt_result}.rs
│                                      # [Depth 1] Split from 1,503 LOC monolith: `BookSpec`, `OptResult` (trade/weight math pushed down to L3 `alfars-lab`)
├── audit.rs                           # [Depth 2] Audit functions + relocated clean `ExecutionReconcileReport` & `Fill` (from retired `backtest_records.rs`)
├── governance.rs                      # [Depth 2] Clean core ops-governance classes relocated from retired `tasks.rs` (`Gate*`, `ReleasePlan`, `DeploymentRecord`, `WatchdogReport`, `TelemetryEvent`, `IncidentProtocol`, `PreflightCheck`)
├── diag.rs                            # [Depth 2] Lean clean `evaluate_rank_ic` & `evaluate_multiple_testing` (legacy `DiagConfig`/`FactorTestReport` retired)
├── executor.rs                        # [Depth 2] Lean `evaluate_t1_nav` & `simulate_nav_backtest` (T1 turnover math pushed down to L2 `alfars-executor`)
├── factor.rs                          # [Depth 2] Lean core `PyFactor` (legacy screen/backtest wrappers retired)
├── mine.rs                            # [Depth 2] Lean clean mining config & `validate_mine_grammar`/`plan_mine_allocation`/`run_gp_mine` (`to_spec()` deleted)
├── opt.rs                             # [Depth 2] Lean clean `estimate_covariance`, `solve_kkt`, and core style/risk declarations (legacy neutral-QP retired)
├── portfolio.rs                       # [Depth 2] Lean core `blend_sleeves`, `plan_portfolio_rebalance` (legacy T4 classes retired)
├── strat.rs                           # [Depth 2] Lean core strat wrappers (legacy synthesis/research wrappers & dead 67-LOC `#[cfg(test)]` block deleted)
├── warehouse.rs                       # [Depth 2] Thin `verify_artifact_closure`/`promote_warehouse_closure`/`sweep_warehouse_blobs` (raw `std::fs` pushed down)
├── declarative_warehouse.rs + declarative_warehouse/{candidate, records, reports, client}.rs
│                                      # [Depth 2] Split from 2,132 LOC monolith: `FactorWarehouse`, `FactorBoardServer`, declarative records + re-backed `FactorCandidate`/`FactorReservation`
├── cluster_warehouse.rs               # [Depth 2] Clean distributed cluster handles (`FactorResearchProfile`, `DistributedTaskLimits`, `MiningWave*`, `ResearchWorker*`)
├── lab.rs + lab/{state, lifecycle}.rs # [Depth 3] Split from 2,055 LOC monolith: `AlfarsLab` single `#[pymethods]` facade (1,129 LOC), lifecycle, ops-governance, namespace accessors
├── lab_direct.rs                      # [Depth 3] Direct declarative lab constructors (`From*DirectArgs`)
├── lab_quantiles.rs                   # [Depth 3] Thin quantile evaluation bridge (`BacktestQuantiles*Args`; `TrialLedger` hashing & auto-record pushed down to L0a/L3)
├── lab_backtest.rs + lab_backtest/{parse, single, batch}.rs
│                                      # [Depth 3] Split from 1,600 LOC monolith: clean declarative backtest & benchmark orchestration
├── pipeline.rs + pipeline/{helpers, live_prediction, model_specs, ensemble_specs, spec, results, run, audit, live, pseudo_prod}.rs
│                                      # [Depth 3] Split from 5,283 LOC monolith: acyclic 10-sibling DAG (`LivePrediction` leaf breaks `spec ↔ live` cycle), `Pipeline`, specs, replay/live/audit bridges
└── ns.rs + ns/                        # [Depth 4] Rust 2024 `ns.rs` replacing `ns/mod.rs` (`bundle.rs` & `mine.rs` retired)
    ├── cluster.rs                     #   Clean `ClusterNS` decoupled from legacy profile/batch
    ├── data.rs                        #   Clean `DataNS` (`LoadMarketPanelArgs`)
    ├── factor.rs + factor/{corr, eval, warehouse}.rs
    │                                  #   Split from 2,062 LOC monolith: `FactorNS` & `FactorCorrMatrix` (`export_catalog` raw FS pushed down)
    ├── factor_ops.rs                  #   Shared factor evaluation bridge helpers (incl. streaming `ResourceLimit` 1-by-1 chunk fallback)
    ├── ml.rs                          #   Clean `MlNS` & `RemoteHttpBackend` (L1 `ScratchDirectory` replacing `tempfile`)
    ├── opt.rs                         #   Clean `OptNS`
    ├── strat.rs                       #   Lean clean `StratNS` & `OnlineExpertResult` (legacy `strat_legacy` methods retired)
    └── universe.rs                    #   Clean `UniverseNS`
```

*(Retired completely in Stage 2: `bundle.rs`, `tasks.rs`, `backtest_records.rs`, `factor_warehouse.rs`, `ns/bundle.rs`, `ns/mine.rs`, and `ns/mod.rs`.)*

### Internal Acyclic Dependency Rules

- **Strict Layered Module DAG (`0` cycles, `0` `mod.rs`, `0` single-file dirs, `0` `#[path]`, `0` `pub use *`)**:
  - **Depth 0 (`arrow_bridge`, `conversions/*`, `data_env`)**: Pure Python/NumPy/Arrow marshaling leaves with zero dependency on `lab`, `pipeline`, `ns`, or domain wrappers.
  - **Depth 1 (`dataspec/*`, `reports/*`, `trial_ledger`, `opt_spec/*`)**: Declarative input specs and `Mapping` report outputs depending strictly downward on Depth 0.
  - **Depth 2 (Domain Bindings)**: Clean wrappers over L2/L3 core crates (`audit`, `governance`, `diag`, `executor`, `factor`, `mine`, `opt`, `portfolio`, `strat`, `warehouse`, `declarative_warehouse/*`, `cluster_warehouse`); mutually decoupled from `lab` and `ns`.
  - **Depth 3 (`lab/*`, `lab_direct`, `lab_quantiles`, `lab_backtest/*`, `pipeline/*`)**: Session-level orchestration over Depth 0–2.
  - **Depth 4 (`ns.rs` + `ns/*`)**: Namespace handles returned by `AlfarsLab` properties (`lab.data`, `lab.universe`, `lab.factor`, `lab.strat`, `lab.opt`, `lab.ml`, `lab.cluster`).
  - **Depth 5 (`lib.rs`)**: Extension module registration root (`#[pymodule] fn _core`) with zero business logic.
- **No Monoliths & Exact Split Cap**: All `9` surviving monoliths (`>1,200` prod LOC after Stage 2 legacy removal) are split into cohesive balanced sibling files (`75` total files, **max prod `lab.rs` `1,129` LOC**, `74/75` files `≤ 992` LOC).

## `abi3-py311` Limited-API Architecture & Release Wheel Matrix

### Six `extends = PyDict` Blockers → Typed Read-Only `Mapping` Protocol (Stage 1)

Under PyO3 `0.28.3`, subclassing a CPython builtin type (`#[pyclass(..., extends = PyDict)]`) relies on PEP 697 negative `tp_basicsize` support, which is unavailable in CPython's `3.11` Limited API (`abi3-py311`). Across all `39` source files, these `6` classes are the **only** `abi3-py311` blockers (`numpy 0.28.0`, `PyDate`/`PyDateTime`, and `PyCapsule`/`arrow_bridge.rs` are already 100% `abi3-py311` compatible):

| # | Class Name | Baseline Location (`f7170dd`) | Target Stage-1 Representation |
|---|---|---|---|
| **1** | `QuantileReport` | `reports.rs:968` | `#[pyclass(name = "QuantileReport", mapping)]` holding `data: Py<PyDict>` + typed metadata + full `Mapping` protocol + `Mapping.register` |
| **2** | `QuantileReportCollection` | `reports.rs:1351` | `#[pyclass(name = "QuantileReportCollection", mapping)]` holding `data: Py<PyDict>` + typed metadata + full `Mapping` protocol + `Mapping.register` |
| **3** | `BacktestResult` | `reports.rs:1787` | `#[pyclass(name = "BacktestResult", mapping)]` holding `data: Py<PyDict>` + typed metadata + full `Mapping` protocol + `Mapping.register` |
| **4** | `BacktestComparison` | `reports.rs:2845` | `#[pyclass(name = "BacktestComparison", mapping)]` holding `data: Py<PyDict>` + typed metadata + full `Mapping` protocol + `Mapping.register` |
| **5** | `FactorLedgerReport` | `trial_ledger.rs:228` | `#[pyclass(name = "FactorLedgerReport", mapping)]` holding `data: Py<PyDict>` + typed metadata + full `Mapping` protocol + `Mapping.register` |
| **6** | `StrategyLedgerReport` | `trial_ledger.rs:270` | `#[pyclass(name = "StrategyLedgerReport", mapping)]` holding `data: Py<PyDict>` + typed metadata + full `Mapping` protocol + `Mapping.register` |

- **Required `Mapping` Protocol Surface on All `6` Classes**: `__getitem__`, `__contains__`, `__len__`, `__bool__`, `__iter__`, `__richcmp__` (mapping equality against `Mapping`/`dict`), `keys()`, `values()`, `items()`, `get(key, default=None)`, and `to_dict()`.
- **Test & Stub Impact**: Only **one** assertion across all `49` Python suites and `examples/` checks `isinstance(..., dict)` (`py-alfars/tests/test_research_ergonomics.py:192`), which updates cleanly to `isinstance(qr, Mapping)`. All `.pyi` report declarations update from `dict[...]` to `Mapping[...]`.

### Release Wheel Matrix Simplification (`.github/workflows/release.yml`)

| Platform | Pre-ADR-023 Release Matrix (`8` Wheels) | Target `abi3-py311` Release Matrix (`2` Wheels) | Verification Coverage |
|---|---|---|---|
| **Linux `x86_64` (`manylinux_2_28`)** | `4` version-specific wheels (`cp311`, `cp312`, `cp313`, `cp314`) | **`1` universal `cp311-abi3` wheel** (`manylinux_2_28_x86_64`) | Smoke-tested across Python `3.11`, `3.12`, `3.13`, `3.14` |
| **macOS `arm64` (`macos-15`)** | `4` parallel `macos-15` matrix jobs (`cp311`–`cp314`) | **`1` universal `cp311-abi3` wheel** (`macosx_arm64`, single `macos-15` build job) | Smoke-tested across Python `3.11`–`3.14` (~75% macOS runner cost reduction) |

## Legacy Quarantine Exit (`18 → 0` Allowlists), Category (B) Seams & Push-Down Thinning

### Complete `alfars-py` Legacy Allowlist Exit Plan (`18 → 0` in `tools/policy.toml`)

| # | Baseline Allowlist (`f7170dd`) | Sole Consumer? | Baseline Role in `alfars-py` | Target Stage-2 Action & Workspace Outcome |
|---|---|---|---|---|
| **1** | `alfars_data::legacy::research` | No | `data_env.rs` (`UniverseDefinition`), legacy factor/warehouse bridges | Keep clean `DataSource`/`DataEnv`; retire legacy consumers → **exited** |
| **2** | `alfars_expr::legacy::registry` | No | Legacy factor/registry config wrappers | Retire legacy wrappers → **exited** |
| **3** | `alfars_expr::legacy::qcut` | No | Legacy factor screen/qcut wrappers | Retire legacy wrappers → **exited** |
| **4** | `alfars_strat::legacy::factor_warehouse` | No | Legacy `Strat*` synthesis/research wrappers | Retire legacy wrappers → **exited** |
| **5** | `alfars_book::legacy::neutral_qp` | No | Legacy `opt.rs` neutral-QP declarations & `OptimizeConfig` | Retire legacy wrappers → **exited** |
| **6** | `alfars_portfolio::legacy::t4` | No | Legacy `portfolio.rs` T4 `Portfolio*` classes (`79` refs) | Retire legacy T4 classes; keep `PyBook`/`blend_sleeves`/`plan_portfolio_rebalance` → **exited** |
| **7** | `alfars_executor::legacy::matching` | No | Legacy matching/paper-session wrappers (`backtest_records.rs`) | Retire legacy wrappers; move `ExecutionReconcileReport`/`Fill` to `audit.rs` → **exited** |
| **8** | `alfars_executor::legacy::serial_matrix` | No | Legacy `factor.rs` matrix backtest wrappers | Retire legacy wrappers → **exited** |
| **9** | `alfars_executor::legacy::account_matrix` | No | Legacy `backtest_records.rs` / `portfolio.rs` wrappers | Retire legacy wrappers → **exited** |
| **10** | `alfars_diag::legacy::factor_evidence` | No | Legacy `diag.rs` / `factor_warehouse.rs` evidence wrappers | Retire legacy wrappers; keep `evaluate_rank_ic`/`evaluate_multiple_testing` → **exited** |
| **11** | `alfars_diag::legacy::screen` | No | Legacy `factor.rs` `FactorScreen*` wrappers | Retire legacy wrappers → **exited** |
| **12** | `alfars_lab::legacy::task_graph` | No | `tasks.rs` (`TaskGraph`/`TaskSpec`/`RetryPolicy`/`ResearchBatch`/`RunReport`), `*.to_spec()` | Retire `TaskGraph` surface; move `7` core ops-governance classes + `PreflightCheck` to `governance.rs` → **exited** |
| **13** | `alfars_lab::legacy::factor_warehouse` | No | `factor_warehouse.rs`, `cluster_warehouse.rs`, `FactorCandidate`/`FactorReservation` | Re-back `FactorCandidate`/`FactorReservation` on declarative warehouse; decouple `ClusterNS` → **exited** |
| **14** | `alfars_lab::legacy::strat_legacy` | **YES (SOLE)** | `strat.rs`, `ns/strat.rs` legacy synthesis/research methods | Retire legacy methods → **exited; freed to `0` consumers for ADR-024** |
| **15** | `alfars_lab::legacy::opt_portfolio_legacy` | **YES (SOLE)** | `opt.rs`, `ns/opt.rs`, `portfolio.rs` legacy opt/portfolio methods | Retire legacy methods → **exited; freed to `0` consumers for ADR-024** |
| **16** | `alfars_lab::legacy::execution_legacy` | **YES (SOLE)** | `backtest_records.rs`, `lab.rs` legacy execution/paper methods | Retire legacy methods; move `ExecutionReconcileReport`/`Fill` to `audit.rs` → **exited; freed to `0` consumers for ADR-024** |
| **17** | `alfars_lab::legacy::local_mine_legacy` | No | `mine.rs`, `ns/mine.rs` legacy local mining workflow methods | Retire legacy `MineNS` & `MineConfig.to_spec()`; keep core mining functions → **exited** |
| **18** | `alfars_lab::legacy::research_bundle_legacy` | **YES (SOLE)** | `bundle.rs`, `ns/bundle.rs` (`ResearchPackage`/`ResearchBundle*`) | Delete `bundle.rs` & `ns/bundle.rs` → **exited; freed to `0` consumers for ADR-024** |

### Nine Category (B) Clean-Core Seam Resolutions (Stage 2)

| # | Clean-Core Seam | Baseline Entanglement | Target Stage-2 Structural Resolution |
|---|---|---|---|
| **1** | `FactorCandidate` & `FactorReservation` | Dual-used across `factor_warehouse.rs` and `declarative_warehouse.rs` | Re-back cleanly on L3 `alfars_warehouse::declarative::*` inside `declarative_warehouse/*` |
| **2** | `bind_data_env` | Attached via `alfars_lab::legacy::*` extension trait | Promote onto clean core `AlfarsLab` in `crates/alfars-lab` |
| **3** | `resolve_outside_participation` | Attached via `alfars_lab::legacy::*` extension trait (`lab_backtest.rs:614`) | Promote onto clean core `AlfarsLab` in `crates/alfars-lab` |
| **4** | `ClusterNS` & Cluster Handles | `ns/cluster.rs` / `cluster_warehouse.rs` reference legacy `FactorResearchProfile` & `FactorBatchReport` | Decouple via clean core DTOs/promotions in `alfars-distributed` / `alfars-lab`, preserving wave & worker lifecycle |
| **5** | `MineConfig.to_spec()` | Bridges clean `MineConfig` to legacy `PyTaskSpec` (`mine.rs:804`) | Delete `to_spec()` while retaining clean mining config & `validate_mine_grammar`/`plan_mine_allocation`/`run_gp_mine` |
| **6** | `ExecutionReconcileReport` & `Fill` | Colocated inside legacy-heavy `backtest_records.rs:722, 850` | Relocate both clean audit classes into `audit.rs` alongside `reconcile_plan_fills` |
| **7** | `7` Core Ops-Governance Classes (+ `PreflightCheck`) | Colocated inside legacy `tasks.rs` alongside `TaskGraph` | Move `GateRequest`, `GateReport`, `ReleasePlan`, `DeploymentRecord`, `WatchdogReport`, `TelemetryEvent`, `IncidentProtocol`, and shared `PreflightCheck` into `governance.rs`; retire `tasks.rs` |
| **8** | `DataSource` & `DataEnv` | Colocated in `data_env.rs` with legacy `DataSyncConfig`/`UniverseDefinition` | Keep clean `DataSource` & `DataEnv` in `data_env.rs`; delete legacy classes and remove legacy imports |
| **9** | `3` Cross-Crate `include_str!` Tests | `alfars-mine/src/records.rs:1328`, `alfars-lab/src/legacy/task_graph/scheduler.rs:11793–11798`, `alfars-lab/src/legacy/factor_warehouse/research.rs:343, 804–805` | Update or retire stale cross-crate `include_str!` probes so splitting and legacy cleanup of `alfars-py` stays clean and decoupled |

### Non-Thin Push-Down Thinning & Manifest Diet (`26 → 22` Prod Deps)

| Non-Thin Logic in Baseline (`f7170dd`) | Target Owning Crate / Helper | Manifest / Quality Impact |
|---|---|---|
| Raw `std::fs` directory/permission/file mutations (`warehouse.rs:521–610, 791`, `ns/factor.rs:2045–2049`) | L1 `alfars-persistence` + L3 `alfars-warehouse` / `alfars-lab` | Eliminates raw unatomic `std::fs` writes from L4 bindings |
| `TrialLedger` SHA-256 hashing & batch auto-record (`lab_quantiles.rs:9, 42–66, 507–525`, `lab_backtest.rs`) | L0a `alfars-core` (`Sha256Sink`/`Sha256Hex`) + L3 `alfars-lab` | Drops direct **`sha2`** from `crates/alfars-py/Cargo.toml` |
| 6× duplicated canonical symbol permutation (`conversions.rs`, `factor.rs`, `strat.rs`, `ns/strat.rs`, `ns/factor.rs` ×2) | Single shared helper in `conversions` (or owning L2/L3 utility) | Eliminates `5` duplicate sorting routines |
| `PyOptResult::{trades_from, to_execution_weights}` (`opt_spec.rs:1292, 1432`) & `compute_t1_executed_turnover` (`executor.rs:19`) | L2 `alfars-book` / `alfars-portfolio` / `alfars-executor` (or L3 `alfars-lab`) | Keeps all quantitative weight/turnover math inside L2/L3 Rust |
| `ns/ml.rs:886, 906` `tempfile::tempdir()` HTTP/zip scratch helper | L1 `alfars-persistence::ScratchDirectory` / `alfars-lab` | Drops **`tempfile`** from `crates/alfars-py/Cargo.toml` |
| Direct `ndarray::Array2` imports (`executor.rs`, `factor.rs`, `lab_backtest.rs`, `portfolio.rs`, `strat.rs`) + dead `uuid` | `numpy::ndarray` re-export; direct deletion of `uuid` (`0` uses) | Drops **`ndarray`** and **`uuid`** (`26 → 22` prod / `0` dev deps) |

## Strict-Lint Ratchet (`20th / 21`), `unsafe` Audit & CI Verification (Complete)

- **20th / 21 7/7 `[strict_lint_ratchet]` Crate (`crates/alfars-py/src/lib.rs`)**:
  - Locked under `#![deny(unsafe_code, unreachable_pub)]` + all `7` required lints (`unreachable_pub`, `unused_crate_dependencies`, `clippy::expect_used`, `clippy::print_stdout`, `clippy::print_stderr`, `clippy::unused_self`, `clippy::allow_attributes_without_reason`), leaving only L1 `alfars-data` for ADR-024 (`21/21`).
  - **Audited `unsafe` boundary**: `crates/alfars-py/src/arrow_bridge.rs:91` (`std::ptr::replace(ptr.as_ptr(), FFI_ArrowArrayStream::empty())`) remains the **sole** `unsafe` block in `alfars-py`, documented with `// SAFETY:` and locked in `tools/policy.toml [unsafe_audit.allowed_files]`.
  - **Honest Debt Resolution (Zero Suppressions)**:
    - All `unreachable_pub` items narrowed to `pub(crate)` (keeping only `lib.rs::register` `pub`).
    - `unused_crate_dependencies` cleared by removing dead `uuid` (+ `sha2`/`ndarray`/`tempfile`, `26 → 22` prod deps).
    - All `clippy::unused_self` items fixed honestly via `_slf: &Bound<'_, Self>` (zero `let _ = self;`, zero fake allows).
    - Dead `67`-line `#[cfg(test)]` block in `strat.rs` (`11` `.unwrap()`s) deleted.
    - All internal non-PyO3 helpers carrying `clippy::too_many_arguments` refactored into typed internal `*Args` structs (retaining reasoned `#[allow(clippy::too_many_arguments, reason = "...")]` strictly on `#[pymethods]`/`#[pyfunction]` Python boundary signatures).
- **CI Enrollment**: `Makefile` and `.github/workflows/ci.yml` run `cargo clippy -p alfars-py --lib --no-deps -- -D warnings` (21/21 crate coverage) and build `_core.abi3.so` via `maturin develop --release`, followed by unfiltered `tests/test_lib_surface.py` (`11/11`), `tests/test_factor_cache.py` (`2/2`), and `tests/test_factor_postprocess.py` (`1/1`) alongside the existing `29` suites (**`32` full CI Python suites**, `378 passed, 2 skipped` offline under isolated `HOME` and optional-dep blocker).

## Architectural Invariants

- **`abi3-py311` Single-Wheel Release**: Zero `extends = PyDict` classes; all `6` report classes implement the complete read-only `Mapping` protocol + `Mapping.register` + `.pyi` `Mapping[...]` bases; `.github/workflows/release.yml` produces exactly `2` `cp311-abi3` wheels (`1` Linux + `1` macOS arm64) smoke-tested across Python `3.11`–`3.14`.
- **100% Legacy-Free `alfars-py` & Layer 4**: `crates/alfars-py` consumes **`0`** `[architecture.legacy_quarantine]` allowlists (`18 → 0`), defines **`0`** `legacy/` modules, preserves all `9` Category (B) clean seams, and frees the `4` sole-consumer `alfars_lab::legacy::*` subtrees for ADR-024.
- **Thin Boundary & Clean Manifest (`22` Prod / `0` Dev)**: Zero raw `std::fs` mutations, zero direct `uuid`/`sha2`/`ndarray`/`tempfile`, zero duplicated symbol-permutation or L2/L3 math logic inside `alfars-py`, and exclusive workspace ownership of `pyo3` and `numpy`.
- **Balanced Acyclic Rust 2024 Layout**: `75` files (`38,218` prod LOC), `0` `mod.rs` (`ns.rs`), `0` single-file dirs, `0` `#[path]`, `0` `pub use *`, `0` internal cycles, and max production file size `1,129 ≤ 1,150` LOC (`74/75` files `≤ 992` LOC).
- **20th / 21 7/7 `[strict_lint_ratchet]` Crate & Unfiltered Surface CI**: `#![deny(unsafe_code, unreachable_pub)]` with sole audited `arrow_bridge.rs:91`, 7/7 strict lints locked in `tools/policy.toml`, and unfiltered `test_lib_surface.py` + `test_factor_cache.py` + `test_factor_postprocess.py` green in `Makefile` and `.github/workflows/ci.yml`.
