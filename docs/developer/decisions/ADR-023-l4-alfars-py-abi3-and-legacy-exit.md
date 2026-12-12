# ADR-023: First-Principles L4 Part 2 (`alfars-py` & `py-alfars/`) — `abi3-py311` Single-Wheel Release, 100% Legacy Exit, Push-Down Thinning, Balanced Rust 2024 Decomposition & 20th Strict Lint Ratchet

Status: Accepted / Implemented (Stages 1–3 Complete — completes Layer 4 alongside [ADR-022](ADR-022-l4-facade-server-and-cli-decomposition.md) by making **`crates/alfars-py` 100% legacy-free (`18 → 0` consumed allowlists, all `4/4` L4 crates legacy-free)**, enabling **`pyo3/abi3-py311`** to collapse release wheel builds from **`8 → 2` wheels**, pushing non-thin domain/FS logic down to L0–L3, shrinking the manifest **`26 → 22` prod deps**, decomposing all `9` surviving monoliths into a balanced `75`-file Rust 2024 layout [max prod `1,129` LOC, `0` `mod.rs`], locking **`alfars-py` as the `20th / 21` 7/7 `[strict_lint_ratchet]` crate**, and enrolling unfiltered `test_lib_surface.py` + `test_factor_cache.py` + `test_factor_postprocess.py` [`32` CI Python suites]; amends [ADR-002](ADR-002-thin-python-pyo3-facade.md), [ADR-004](ADR-004-static-safety-ratchet-and-oracles.md), and [ADR-005](ADR-005-virtual-workspace-and-py-alfars-layout.md))

## Problem

With Layers L0 through L3 completely decomposed and locked (`16/21` crates across [ADR-007](ADR-007-l0-core-contracts-decomposition.md) through [ADR-021](ADR-021-l3-distributed-coordination-decomposition.md)) and L4 Part 1 (`alfars`, `alfars-server`, `alfars-cli`) retired 100% legacy-free and locked into `[strict_lint_ratchet]` (`19/21` crates via [ADR-022](ADR-022-l4-facade-server-and-cli-decomposition.md)), **`crates/alfars-py`** (the PyO3/NumPy/Arrow C-ABI extension `alfars._core` paired with `py-alfars/`) is the **final unlocked L4 crate** and the largest remaining consumer of quarantined legacy APIs in the workspace.

A first-principles baseline audit at commit `f7170dd` identifies five structural defects across `crates/alfars-py` and `py-alfars/`:

1. **Monolithic Crate Footprint & Rust 2024 Layout Debt (`39` `.rs` files, `46,079` LOC: `46,012` prod / `67` dead `#[cfg(test)]` helpers, `0` `#[test]` fns)**:
   - `16` files exceed `1,200` production LOC, led by `pipeline.rs` (`5,283`), `dataspec.rs` (`3,727`), `reports.rs` (`3,339`), `conversions.rs` (`2,141`), `declarative_warehouse.rs` (`2,132`), `ns/factor.rs` (`2,062`), `lab.rs` (`2,055`), `lab_backtest.rs` (`1,600`), `strat.rs` (`1,564` prod / `1,631` total), `opt_spec.rs` (`1,503`), `factor.rs` (`1,502`), `portfolio.rs` (`1,376`), `mine.rs` (`1,290`), `diag.rs` (`1,289`), `ns/strat.rs` (`1,234`), and `factor_warehouse.rs` (`1,223`).
   - `crates/alfars-py/src/ns/mod.rs` retains legacy Rust 2018 `mod.rs` layout instead of Rust 2024 `ns.rs` + `ns/*`.
   - `crates/alfars-py/src/strat.rs:722–788` carries `67` lines of unreferenced `#[cfg(test)]` helper functions (`with_research_fitted_projection`, `with_benchmark_fitted_projections`) with `11` raw `.unwrap()` calls and `0` `#[test]` functions.

2. **`abi3-py311` Limited-API Blocker Forcing `8` Release Wheels (`4` Linux + `4` macOS Matrix Jobs)**:
   - Across all `39` source files (`pyo3 0.28.3`, `numpy 0.28.0`, `PyDate`/`PyDateTime`, and `PyCapsule` in `arrow_bridge.rs`), there are **zero** general Limited-API incompatibilities — **except** exactly **`6` `#[pyclass(..., extends = PyDict)]` report classes**:
     - `QuantileReport` (`reports.rs:968`), `QuantileReportCollection` (`reports.rs:1351`), `BacktestResult` (`reports.rs:1787`), and `BacktestComparison` (`reports.rs:2845`),
     - `FactorLedgerReport` (`trial_ledger.rs:228`) and `StrategyLedgerReport` (`trial_ledger.rs:270`).
   - Because PEP 697 (`PyType_FromMetaclass` / negative `tp_basicsize` subclassing of native CPython bases under the Limited API) requires Python `3.12+`, subclassing `PyDict` mechanically blocks `pyo3/abi3-py311`.
   - Consequently, `.github/workflows/release.yml` must compile and publish **`8` separate wheels** (`4` Linux `manylinux_2_28` wheels + `4` parallel `macos-15` runner builds for Python `3.11`–`3.14`), multiplying macOS CI runner time and release latency by `4x`. Meanwhile, an audit of all `49` Python test suites and `examples/` confirms only **one** `isinstance(..., dict)` assertion (`py-alfars/tests/test_research_ergonomics.py:192`); all other callers use standard read-only `Mapping` operations (`[]`, `in`, `len()`, `.keys()`, `.items()`, `.get()`, iteration).

3. **Severe Legacy Quarantine Entanglement (`18 / 25` Workspace Rules; `71` Legacy-Only Classes)**:
   - Of the `174` public Python exports in `py-alfars/alfars/__init__.py` (`155` registered `#[pyclass]`es + `2` exceptions + `17` clean `#[pyfunction]`s), **`71` `#[pyclass]`es** (`~9,460` prod LOC across `bundle.rs`, `tasks.rs`, `factor_warehouse.rs`, `backtest_records.rs`, `portfolio.rs`, `factor.rs`, `strat.rs`, `opt.rs`, `diag.rs`, `cluster_warehouse.rs`, `ns/bundle.rs`, `ns/mine.rs`, etc.) wrap strictly legacy/orphan Rust APIs, while **`2`** (`FactorCandidate`, `FactorReservation`) are dual-used across legacy and clean declarative warehouse seams.
   - `alfars-py` holds **`18` of the workspace's `25`** `[architecture.legacy_quarantine]` allowlists in `tools/policy.toml` and is the **SOLE remaining workspace consumer** of `4` `alfars_lab::legacy::*` subtrees (`strat_legacy`, `opt_portfolio_legacy`, `execution_legacy`, `research_bundle_legacy`).
   - Three cross-crate Rust unit tests (`crates/alfars-mine/src/records.rs:1328`, `crates/alfars-lab/src/legacy/task_graph/scheduler.rs:11793–11798`, `crates/alfars-lab/src/legacy/factor_warehouse/research.rs:343, 804–805`) rely on brittle `include_str!` probes against `alfars-py` source files, and `11` non-CI Python test files under `py-alfars/tests/` test retired legacy surfaces exclusively (while `examples/` and `py-alfars/benches/` already have **`0`** legacy calls).

4. **Non-Thin Rust Logic & Manifest Bloat (`26` Prod / `0` Dev Deps)**:
   - Several binding files still perform business, filesystem, or numerical logic that belongs in owning L0–L3 crates:
     - Raw `std::fs` directory/permission/file writes in `warehouse.rs:521–610, 791` and `ns/factor.rs:2045–2049` (`export_catalog`), bypassing L1 `alfars-persistence` / L3 `alfars-warehouse`.
     - `TrialLedger` batch SHA-256 hashing (`lab_quantiles.rs:9, 42–66, 507–525`) and auto-record orchestration in `lab_quantiles.rs`/`lab_backtest.rs` duplicating L0a `Sha256Sink`/`Sha256Hex` and L3 `alfars-lab`.
     - Canonical symbol permutation sorting duplicated across **`6` sites** (`conversions.rs:1673`, `factor.rs:1231`, `strat.rs:790`, `ns/strat.rs:178`, `ns/factor.rs:639, 797`).
     - Portfolio/execution math helpers living inside L4 bindings: `PyOptResult::{trades_from, to_execution_weights}` (`opt_spec.rs:1292, 1432`) and `compute_t1_executed_turnover` (`executor.rs:19`).
     - Embedded Python HTTP/zip temporary-directory orchestration in `ns/ml.rs:886, 906` pulling `tempfile` into `[dependencies]`.
   - `crates/alfars-py/Cargo.toml` carries `26` production dependencies, including `4` removable external dependencies: dead `uuid` (`0` uses), direct `sha2` (duplicating L0a `Sha256Sink`/`Sha256Hex`), direct `ndarray` (already re-exported by `numpy::ndarray`), and `tempfile` (replaced by L1 `ScratchDirectory` / `alfars-lab`).

5. **Strict-Lint Ratchet & CI Verification Gaps**:
   - `crates/alfars-py/src/lib.rs` is one of only **two** workspace crates outside `[strict_lint_ratchet]` (`19/21` locked; leaving only `alfars-py` and L1 `alfars-data`).
   - Baseline strict-lint debt comprises: `229` `unreachable_pub` items, `1` `unused_crate_dependencies` (`uuid`), `29` `clippy::unused_self` violations, `11` dead test `.unwrap()` calls (`strat.rs:722–788`), and `25` internal non-PyO3 helpers carrying `#[allow(clippy::too_many_arguments)]`. (`0` `expect_used`, `0` `panic`, `0` `print_stdout`/`print_stderr`, `0` bare `#[allow]`; `1` audited `unsafe` block at `arrow_bridge.rs:91` is already documented and allowlisted in `tools/policy.toml [unsafe_audit.allowed_files]`.)
   - `.github/workflows/ci.yml:120–121` filters `test_lib_surface.py` to `-k "test_three_place_sync or test_stub_member_and_signature_sync"` rather than running the full surface suite, and excludes offline core suites `test_factor_cache.py` and `test_factor_postprocess.py`.

## Decision

Rewrite and harden **L4 Part 2 (`crates/alfars-py` + `py-alfars/`)** across three vertical stages so `crates/alfars-py` becomes **100% legacy-free (`18 → 0` consumed `[architecture.legacy_quarantine]` allowlists, zero `legacy/` module)**, ships a single **`cp311-abi3`** wheel per platform via `pyo3/abi3-py311` (`8 → 2` release wheels, cutting macOS wheel-build CI cost by ~75%), pushes non-thin domain/FS logic down into owning L0–L3 crates, slims its Cargo manifest **`26 → 22` prod deps**, decomposes all `9` surviving monoliths into a balanced acyclic Rust 2024 module layout (`0` `mod.rs`, `0` single-file dirs, `0` `#[path]`, `0` `pub use *`, max prod `≤ ~1,100` LOC), locks **`crates/alfars-py/src/lib.rs` as the `20th / 21` 7/7 `[strict_lint_ratchet]` crate** under `#![deny(unsafe_code)]` (preserving `arrow_bridge.rs:91` as the sole audited `unsafe` block), and enrolls full three-place surface sync plus core Python regression suites in CI.

### 1. L4 Python Binding Plane Identity & Negative Boundaries (D1)

- **`crates/alfars-py` & `py-alfars/` (Thin Native Python Extension & Typed Stub Surface)**:
  - Exclusively isolates `pyo3` and `numpy` (`tools/policy.toml [architecture.heavy_deps]`) and exposes the clean core L0–L3 API (`alfars._core`) with exact three-place synchronization across `crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, and `py-alfars/alfars/__init__.pyi` (plus `py.typed` and `python -m alfars board` in `__main__.py`).
  - Owns **only**: PyO3 class/function marshaling, NumPy/Arrow PyCapsule (`__arrow_c_stream__`) boundary translation, Python `Mapping` report presentation (`to_dict`, DataFrame conversion, repr), `py.detach` GIL release around blocking Rust compute/IO, and deterministic `AlfarsError` / `LookaheadError` exception mapping.
  - **Forbidden**:
    - Importing any `*::legacy::*` module or holding any `[architecture.legacy_quarantine]` allowlist.
    - Subclassing CPython builtin types via `extends = PyDict` (or any other PEP 697 Limited-API blocker preventing `abi3-py311`).
    - Performing raw `std::fs` mutations, cryptographic hashing (`sha2`), portfolio/execution math, or trial-ledger record construction inside L4 binding modules.
    - Introducing new `unsafe` code outside the single audited `arrow_bridge.rs:91` Arrow C Stream PyCapsule ABI ownership transfer.

### 2. `abi3-py311` Limited-API Single-Wheel Release & Six Typed `Mapping` Reports (D2)

- **Replace `extends = PyDict` with Typed Read-Only `Mapping` PyClasses**:
  - Convert all `6` `#[pyclass(..., extends = PyDict)]` classes (`QuantileReport`, `QuantileReportCollection`, `BacktestResult`, `BacktestComparison` in `reports.rs`; `FactorLedgerReport`, `StrategyLedgerReport` in `trial_ledger.rs`) into standard `#[pyclass(name = "...", mapping)]` structs owning `data: Py<PyDict>` alongside their typed metadata fields.
  - Implement the complete Python `collections.abc.Mapping` protocol on every class: `__getitem__`, `__contains__`, `__len__`, `__bool__`, `__iter__`, `__richcmp__` (mapping equality against `Mapping` / `dict`), `keys()`, `values()`, `items()`, `get(key, default=None)`, and `to_dict()` (shallow copy).
  - Register all `6` classes as virtual subclasses of `collections.abc.Mapping` in `py-alfars/alfars/__init__.py` (`Mapping.register(cls)`) and update `py-alfars/alfars/__init__.pyi` base classes from `dict[...]` to `Mapping[...]`.
  - Update the sole `isinstance(qr, dict)` assertion in `py-alfars/tests/test_research_ergonomics.py:192` to `isinstance(qr, Mapping)` and add dedicated `Mapping` protocol contract tests across all `6` report types.
- **Enable `pyo3/abi3-py311` & Collapse Release Matrix (`8 → 2` Wheels)**:
  - Add `"pyo3/abi3-py311"` alongside `"pyo3/extension-module"` in `py-alfars/pyproject.toml` `[tool.maturin].features` and enable the compatible `abi3-py311` configuration in `crates/alfars-py/Cargo.toml`.
  - Streamline `.github/workflows/release.yml` from **`8` compiled wheels** (`4` Linux + `4` parallel `macos-15` matrix jobs) to **`2` wheels total**:
    1. `1` Linux `x86_64` `manylinux_2_28` `cp311-abi3` wheel (built once, smoke-tested on Python `3.11`, `3.12`, `3.13`, `3.14`),
    2. `1` macOS `arm64` `cp311-abi3` wheel (built once on a single `macos-15` runner, smoke-tested across Python `3.11`–`3.14` — reducing macOS release CI runner consumption by **~75%**).

### 3. 100% Legacy-Free `alfars-py` (`18 → 0` Allowlists), Category (B) Seams & Push-Down Thinning (D3)

1. **Retire Strictly Legacy Python Surface (`~71` Classes, `~9,460` Prod LOC) & Prune Legacy-Only Tests**:
   - Remove all `~71` strictly legacy/orphan `#[pyclass]`es and legacy methods (`TaskGraph`/`TaskSpec`/`RetryPolicy`/`ResearchBatch`/`RunReport`, `BundleNS`/`ResearchPackage`/`ResearchBundle*`, legacy `MineNS` workflow wrappers, legacy `FactorResearch`/W2 warehouse onboarding types, legacy T4 `Portfolio*` wrappers, legacy `neutral_qp`/`OptimizeConfig`/`OptRun` wrappers, legacy `Strat*` synthesis/research wrappers, legacy `FactorScreen*`/`FactorBacktest*` & `DiagConfig`/`FactorTestReport`, and legacy `BacktestRunRecord`/`PaperSession`/`ExecConfig` wrappers) in synchronized three-place lockstep across `lib.rs`, `__init__.py`, and `__init__.pyi`.
   - Prune the `11` legacy-only non-CI Python test files under `py-alfars/tests/` and trim legacy-only assertions inside CI suites while keeping all clean core suites, `examples/` (`0` legacy calls), and `py-alfars/benches/` (`0` legacy calls) green.
2. **Resolve All `9` Category (B) Clean-Core Seams**:
   - **Seam 1 (`FactorCandidate` / `FactorReservation`)**: Re-back both dual-used classes cleanly on L3 `alfars_warehouse::declarative::*` (exiting `alfars_lab::legacy::factor_warehouse`).
   - **Seam 2 (`bind_data_env`)**: Promote `bind_data_env` from `alfars_lab::legacy::*` onto clean core `AlfarsLab`.
   - **Seam 3 (`resolve_outside_participation`)**: Promote `resolve_outside_participation` from `alfars_lab::legacy::*` onto clean core `AlfarsLab`.
   - **Seam 4 (`ClusterNS`)**: Decouple `ns/cluster.rs` and surviving distributed cluster handles (`DistributedTaskLimits`, `MiningWaveSpec`, `MiningWave`, `ResearchWorkerSession`, `ResearchWorkerDrainReceipt`) from legacy `FactorResearchProfile` and `FactorBatchReport` via clean core DTOs/promotions.
   - **Seam 5 (`MineConfig.to_spec()`)**: Delete the legacy `TaskSpec` bridge method while preserving clean mining configuration & functions (`validate_mine_grammar`, `plan_mine_allocation`, `run_gp_mine`).
   - **Seam 6 (`ExecutionReconcileReport` & `Fill`)**: Relocate both clean audit-reconciliation classes from retiring `backtest_records.rs` into `audit.rs`.
   - **Seam 7 (`7` Core Ops-Governance Classes)**: Move the clean core operational governance classes (`GateRequest`, `GateReport`, `ReleasePlan`, `DeploymentRecord`, `WatchdogReport`, `TelemetryEvent`, `IncidentProtocol`, plus shared `PreflightCheck`) from retiring `tasks.rs` into dedicated `governance.rs`.
   - **Seam 8 (`DataSource` & `DataEnv`)**: Keep `DataSource` and `DataEnv` clean in `data_env.rs` while retiring legacy `DataSyncConfig`/`UniverseDefinition` and removing `alfars_data::legacy::research` and `alfars_lab::legacy::task_graph` imports.
   - **Seam 9 (`3` Cross-Crate `include_str!` Tests)**: Update or retire the `3` cross-crate `include_str!` probes against `alfars-py` (`crates/alfars-mine/src/records.rs:1328`, `crates/alfars-lab/src/legacy/task_graph/scheduler.rs:11793–11798`, `crates/alfars-lab/src/legacy/factor_warehouse/research.rs:343, 804–805`) so splitting and pruning `alfars-py` never breaks upstream tests.
3. **Exit All `18 → 0` `alfars-py` Quarantine Allowlists**:
   - Remove `"alfars-py"` from all **`18`** rules in `tools/policy.toml [architecture.legacy_quarantine]`, achieving **100% legacy-free Layer 4** across all four L4 crates (`alfars`, `alfars-server`, `alfars-cli`, `alfars-py`).
   - Free the **`4` sole-consumer `alfars_lab::legacy::*` subtrees** (`strat_legacy`, `opt_portfolio_legacy`, `execution_legacy`, `research_bundle_legacy`) to zero external consumers, clearing the final prerequisite for **ADR-024** (full-workspace zero-legacy deletion + `21st / 21` `alfars-data` ratchet).
4. **Push-Down Thinning & Manifest Diet (`26 → 22` Prod Deps)**:
   - Push raw `std::fs` directory/permission/write logic in `warehouse.rs` and `ns/factor.rs::export_catalog` down into L1 `alfars-persistence` / L3 `alfars-warehouse` / `alfars-lab`.
   - Push `TrialLedger` batch hashing (`Sha256Hex`) and auto-record logic in `lab_quantiles.rs` / `lab_backtest.rs` into L0a `alfars-core` + L3 `alfars-lab`.
   - Deduplicate the `6` canonical symbol-permutation routines into a single shared helper in `conversions` (or owning L2/L3 utility).
   - Push `PyOptResult::{trades_from, to_execution_weights}` down into L2 `alfars-book` / `alfars-portfolio` (or L3 `alfars-lab`), push `compute_t1_executed_turnover` into L2 `alfars-executor`, and route `ns/ml.rs` scratch directories through L1 `ScratchDirectory` / `alfars-lab`.
   - Drop **`4` external production dependencies** from `crates/alfars-py/Cargo.toml`: `-uuid` (dead), `-sha2` (→ L0a `Sha256Sink`/`Sha256Hex`), `-ndarray` (→ `numpy::ndarray`), and `-tempfile` (→ L1 `ScratchDirectory` / `alfars-lab`), yielding **`22` prod / `0` dev deps** (`16` workspace crates + `6` external crates: `arrow`, `chrono`, `numpy`, `pyo3`, `serde`, `serde_json`).

### 4. Balanced Rust 2024 Target Topology & 20th Strict Lint Ratchet (D4)

#### Target L4 `alfars-py` + `py-alfars/` Architecture (ADR-023)

```mermaid
flowchart TB
    subgraph PY["py-alfars/ (Thin Python Surface · cp311-abi3 Wheel · 3-Place Sync)"]
        py_init["alfars/__init__.py (Core Re-Exports · Mapping.register for 6 Reports)"]
        py_stub["alfars/__init__.pyi + py.typed (PEP 484 Typed Stubs · Mapping Bases)"]
        py_cli["alfars/__main__.py (python -m alfars board)"]
        py_tst["tests/ (Full test_lib_surface · Core Oracles · abi3 Mapping Tests · Zero Legacy Suites)"]
        py_tst --> py_init
        py_cli --> py_init
    end

    subgraph RUST["L4 · crates/alfars-py (100% Legacy-Free · 20th Ratchet · #![deny(unsafe_code)] · 22 Prod / 0 Dev)"]
        r_lib["src/lib.rs (alfars._core Registration · AlfarsError · LookaheadError · 0 Legacy)"]
        r_base["Foundation Leaves (arrow_bridge [Sole Audited unsafe] · conversions/* · data_env)"]
        r_spec["Declarative Specs & Reports (dataspec/* · reports/* [4 Mapping Classes] · trial_ledger [2 Mapping Classes] · opt_spec/*)"]
        r_dom["Clean Domain Bindings (audit · governance · diag · executor · factor · mine · opt · portfolio · strat · warehouse · declarative_warehouse/* · cluster_warehouse)"]
        r_lab["Session Orchestration (lab/* · lab_direct · lab_quantiles · lab_backtest/* · pipeline/*)"]
        r_ns["Lab Namespaces (ns.rs · ns/{data, universe, factor/*, factor_ops, strat, opt, ml, cluster}.rs)"]

        r_spec --> r_base
        r_dom --> r_base
        r_lab --> r_base
        r_lab --> r_spec
        r_lab --> r_dom
        r_ns --> r_base
        r_ns --> r_dom
        r_ns --> r_lab
        r_lib --> r_spec
        r_lib --> r_dom
        r_lib --> r_lab
        r_lib --> r_ns
    end

    subgraph CORE["Clean L0-L3 Core Foundation (Zero Legacy Quarantine Imports from alfars-py)"]
        l3["L3 Core (alfars-audit · alfars-warehouse · alfars-mine · alfars-lab · alfars-distributed)"]
        l2["L2 Core (alfars-expr · alfars-strat · alfars-risk · alfars-book · alfars-portfolio · alfars-executor · alfars-diag)"]
        l1["L1 Core (alfars-data · 100% Legacy-Free alfars-persistence [ScratchDirectory])"]
        l0["L0 Primitives (alfars-core [Sha256Sink] · alfars-contracts)"]
    end

    py_init --> r_lib
    RUST --> l3
    RUST --> l2
    RUST --> l1
    RUST --> l0
```

- **Balanced Rust 2024 Layout (`0` `mod.rs`, `0` Single-File Dirs, `0` `#[path]`, `0` `pub use *`, Max Prod `≤ ~1,100` LOC)**:
  - Replace `ns/mod.rs` with Rust 2024 `ns.rs` and delete retired legacy modules (`bundle.rs`, `tasks.rs`, `backtest_records.rs`, `factor_warehouse.rs`, `ns/bundle.rs`, `ns/mine.rs`).
  - Split all **`9` surviving monoliths** into cohesive `~300–1,050` prod LOC sibling modules: `pipeline.rs` (`5,283`), `dataspec.rs` (`3,727`), `reports.rs` (`3,339`), `conversions.rs` (`2,141`), `declarative_warehouse.rs` (`2,132`), `ns/factor.rs` (`2,062`), `lab.rs` (`2,055`), `lab_backtest.rs` (`1,600`), and `opt_spec.rs` (`1,503`). Detailed module topology: [`l4/alfars-py.md`](../architecture/modules/l4/alfars-py.md).
- **20th / 21 7/7 `[strict_lint_ratchet]` Lock & Honest Lint Cleanup**:
  - Enable `#![deny(unsafe_code)]` + all `7` `[strict_lint_ratchet]` lints on `crates/alfars-py/src/lib.rs`, preserving `crates/alfars-py/src/arrow_bridge.rs` (`line 91`) as the sole entry in `tools/policy.toml [unsafe_audit.allowed_files]`.
  - Narrow all `229` `unreachable_pub` items to `pub(crate)`, remove dead `uuid` (`unused_crate_dependencies`), delete the `67`-line dead `#[cfg(test)]` block in `strat.rs:722–788` (`11` `.unwrap()`s), resolve all `29` `clippy::unused_self` honestly via `_slf: &Bound<'_, Self>`, and refactor all `25` internal non-PyO3 helpers into cohesive parameter structs to eliminate avoidable `#[allow(clippy::too_many_arguments)]`.
  - Enroll full `py-alfars/tests/test_lib_surface.py` (dropping the `-k` filter), `test_factor_cache.py`, and `test_factor_postprocess.py` in `.github/workflows/ci.yml` and `Makefile`.

### 5. Cross-Workspace Disposition, Push-Down & Reserved Boundaries (`Replace-Don't-Append`) (D5)

| Disposition | Capability & Source Location | Target / Owning Crate | Architectural Rationale |
|---|---|---|---|
| **Replace In Place (Stage 1)** | `6` `extends = PyDict` report classes (`QuantileReport`, `QuantileReportCollection`, `BacktestResult`, `BacktestComparison`, `FactorLedgerReport`, `StrategyLedgerReport`) + `8`-wheel `.github/workflows/release.yml` | Typed `#[pyclass(..., mapping)]` + `Mapping.register` + `pyo3/abi3-py311` (`2` wheels total) | Removes the sole PEP 697 `abi3-py311` blocker while preserving full read-only `Mapping` ergonomics and cutting macOS release CI cost ~75%. |
| **Delete Now (Stage 2)** | `~71` strictly legacy/orphan `#[pyclass]`es (`~9,460` prod LOC), legacy `TaskGraph`/`BundleNS`/`MineNS`/W2/T4/neutral-QP/strat-legacy Python methods, `MineConfig.to_spec()`, `11` legacy-only non-CI Python suites, dead `uuid` dep, and `67`-line dead `#[cfg(test)]` block in `strat.rs:722–788` | Direct delete | Eliminates `18/25` workspace legacy allowlists from L4, frees `4` sole-consumer `alfars_lab::legacy::*` subtrees, and removes zero-caller dead code. |
| **Promote / Re-Back Clean Seams (Stage 2)** | `FactorCandidate`/`FactorReservation` (`alfars_warehouse::declarative::*`); `bind_data_env` & `resolve_outside_participation` (core `AlfarsLab`); `ClusterNS` core DTOs; `ExecutionReconcileReport`/`Fill` (`audit.rs`); `7` core ops-governance classes + `PreflightCheck` (`governance.rs`); clean `DataSource`/`DataEnv` (`data_env.rs`); `3` cross-crate `include_str!` tests | Owning L3 core crates (`alfars-warehouse`, `alfars-lab`, `alfars-distributed`) & clean `alfars-py` modules | Preserves 100% of clean declarative research, audit, governance, and cluster capabilities without a single `*::legacy::*` import. |
| **Push Down to Lower Layers (Stage 2)** | Raw `std::fs` in `warehouse.rs` & `ns/factor.rs::export_catalog`; `TrialLedger` SHA-256 hashing & batch auto-record (`lab_quantiles.rs`/`lab_backtest.rs`); 6× canonical symbol permutation; `PyOptResult::{trades_from, to_execution_weights}`; `compute_t1_executed_turnover`; `ns/ml.rs` `tempfile` scratch dirs | L0a `alfars-core` (`Sha256Sink`), L1 `alfars-persistence` (`ScratchDirectory`), L2 `alfars-book`/`alfars-portfolio`/`alfars-executor`, L3 `alfars-warehouse`/`alfars-lab` | Restores ADR-002's thin-binding invariant and drops `sha2`, `ndarray`, and `tempfile` from `crates/alfars-py/Cargo.toml` (`26 → 22` prod deps). |
| **Decompose & Ratchet (Stage 3)** | `ns/mod.rs` → `ns.rs`; `9` surviving monoliths (`pipeline`, `dataspec`, `reports`, `conversions`, `declarative_warehouse`, `ns/factor`, `lab`, `lab_backtest`, `opt_spec`); `229` `unreachable_pub`, `29` `unused_self`, `25` internal `too_many_arguments` | Balanced Rust 2024 submodules inside `crates/alfars-py/src/` + **`20th / 21`** `[strict_lint_ratchet]` | Brings every surviving file to `≤ ~1,100` prod LOC with zero `mod.rs` and full clippy/policy enforcement. |
| **Reserved (ADR-024)** | Deletion of the `4` newly zero-consumer `alfars_lab::legacy::*` subtrees plus all remaining workspace `legacy/` trees and locking L1 `alfars-data` as the `21st / 21` `[strict_lint_ratchet]` crate | Future ADR-024 (Full-Workspace Zero-Legacy Deletion & `21/21` Ratchet) | Keeps ADR-023 strictly scoped to L4 `alfars-py` + `py-alfars/` and thin seam promotions while delivering a completely legacy-free Layer 4. |

### 6. Non-Negotiable Structural Invariants

1. **Single-Wheel `abi3-py311` Release Surface (`8 → 2` Wheels)**: Zero `extends = PyDict` (or other PEP 697 Limited-API blockers) remain in `crates/alfars-py`; all `6` report classes implement the full read-only Python `Mapping` protocol + `Mapping.register(cls)` + `.pyi` `Mapping[...]` bases; `.github/workflows/release.yml` compiles exactly `1` Linux `cp311-abi3` wheel and `1` macOS arm64 `cp311-abi3` wheel smoke-tested across Python `3.11`–`3.14`.
2. **100% Legacy-Free `alfars-py` (`18 → 0` Allowlists) & 100% Legacy-Free Layer 4**: `crates/alfars-py` consumes **`0`** `[architecture.legacy_quarantine]` allowlists and defines **`0`** `legacy/` modules, completing zero-legacy status across all four L4 crates (`alfars`, `alfars-server`, `alfars-cli`, `alfars-py`).
3. **Thin Binding & Clean Manifest (`22` Prod / `0` Dev Deps)**: Zero raw `std::fs` mutations in `crates/alfars-py`, zero `uuid`/`sha2`/`ndarray`/`tempfile` direct dependencies, zero duplicated symbol-permutation or execution-turnover math inside PyO3 wrappers, and `pyo3`/`numpy` remain exclusively isolated to `alfars-py`.
4. **Balanced Acyclic Rust 2024 Layout**: `0` `mod.rs` files, `0` single-file subdirectories, `0` `#[path]` hacks, `0` `pub use *` globs, `0` internal cycles, and max production file size `≤ ~1,100` LOC across all surviving modules.
5. **20th / 21 7/7 `[strict_lint_ratchet]` Crate, Audited Single `unsafe` & Full Python CI**: `crates/alfars-py/src/lib.rs` locked into 7/7 `[strict_lint_ratchet]` under `#![deny(unsafe_code)]` with `arrow_bridge.rs:91` as the sole audited `unsafe` block; three-place sync (`lib.rs` ↔ `__init__.py` ↔ `__init__.pyi`) verified by the **unfiltered** `test_lib_surface.py` plus `test_factor_cache.py` and `test_factor_postprocess.py` in CI.

## Alternatives Rejected

- **Bumping `requires-python` to `>=3.12` to keep `extends = PyDict` under PEP 697 (`abi3-py312`)**: Drops Python `3.11` users prematurely solely to preserve `isinstance(..., dict)` inheritance on `6` read-only report objects that only `1` test ever checked against `dict`. Converting those `6` classes to typed `Mapping` structs keeps full Python `3.11`–`3.14` compatibility with a single `cp311-abi3` wheel per OS.
- **Keeping `8` per-version wheels (`cp311`–`cp314` × Linux/macOS)**: Multiplies release build latency and `macos-15` runner minutes by `4x` for every tag and every future Python minor release (`3.15+`), even though `arrow_bridge.rs`, `numpy 0.28.0`, and `pyo3 0.28.3` are already `abi3-py311` compatible.
- **Keeping the `71` legacy Python classes behind a deprecated `alfars.legacy` submodule**: Keeps `alfars-py` wired into `18/25` workspace legacy quarantine allowlists, blocks deletion of the `4` sole-consumer `alfars_lab::legacy::*` subtrees in ADR-024, and perpetuates `~9,460` prod LOC of duplicate maintenance across three-place `.pyi` stubs.
- **Deleting upstream `alfars_lab::legacy::*` subtrees inside ADR-023**: Folding multi-crate legacy deletion across L1–L3 into the PyO3/`abi3` rewrite mixes release-wheel ABI verification with deep L1–L3 code removal. Exiting all `18` `alfars-py` allowlists cleanly in ADR-023 makes ADR-024's full-workspace zero-legacy sweep mechanical and low-risk.
- **Silencing `clippy::unused_self` or `clippy::too_many_arguments` on internal helpers via `#[allow]`**: Masking `29` `unused_self` items and `25` internal multi-argument helpers violates the workspace's honest-ratchet discipline. Using `_slf: &Bound<'_, Self>` on PyO3 methods and typed parameter structs on internal Rust helpers resolves both cleanly.

## Staged Vertical Implementation Roadmap (Stages 1–3 — Complete)

Implementation completed across three vertical stages (Stages 1, 2a, 2b, and 3) following Phase 0B caller-first specifications ([`docs/developer/specifications/l4/alfars-py.md`](../specifications/l4/alfars-py.md)), with `make check`, `make test`, and `make demo` green after every stage:

| Stage | Scope | Verified Exit Criteria |
|---|---|---|
| **Stage 1 (Complete): `abi3-py311` Single-Wheel Release & Six Typed `Mapping` Reports** | Converted `QuantileReport`, `QuantileReportCollection`, `BacktestResult`, `BacktestComparison`, `FactorLedgerReport`, and `StrategyLedgerReport` from `extends = PyDict` to `#[pyclass(..., mapping)]` + `Py<PyDict>` + shared 11-function read-only `Mapping` protocol (`KeyError` 1-tuple safety, identity short-circuit `__eq__`); registered `collections.abc.Mapping.register(cls)` in `__init__.py`; updated `__init__.pyi` bases to `Mapping[...]` and `test_research_ergonomics.py:192` to `isinstance(qr, Mapping)`; enabled `pyo3/abi3-py311` workspace-wide in `Cargo.toml` & `pyproject.toml`; cleaned stale `_core.cpython-*.so` in `Makefile`; streamlined `.github/workflows/release.yml` from `8` wheels to `2` (`cp311-abi3` Linux + single-job `macos-15` arm64 with Python `3.11`–`3.14` smoke tests). | `0` `extends = PyDict` classes (`0` `PyClassInitializer`, `0` `.cast::<PyDict>()` on reports); `maturin` emits `alfars-0.5.0-cp311-abi3-linux_x86_64.whl` / `_core.abi3.so`; all `6` report classes pass full `Mapping` contract tests; `.github/workflows/release.yml` builds `2` wheels total; `make check`, `make test`, `make demo` green. |
| **Stage 2 (Complete — 2a & 2b): 100% Legacy-Free `alfars-py` (`18 → 0` Allowlists), Category (B) Seams, Push-Down Thinning & Manifest Diet (`26 → 22`)** | Stage 2a landed all `24/24` caller-backed L1–L3 push-down/seam APIs (`ScratchDirectory::new_in_system_temp` with bounded recursive FD cleanup, `BlobStore::staging_entry_count`, `compute_t1_executed_turnover`, `open_durable_checkpoint_store`/`open_promotion_audit_engine`, core `AlfarsLab::{bind_data_env, define_pit_universe, resolve_outside_participation}`, clean `FactorResearchProfile`, `export_declarative_catalog_to_path`, `canonical_expr_hash`/batch trial ledger, `ResearchOptResult` trade/weight transforms, `DistributedResearchCoordinator::{admit_mining_wave_summary, research_profile}`), unified `6× canonical_symbol_perm`, zeroed raw `std::fs` in `alfars-py`, and slimmed `Cargo.toml` **`26 → 22` prod / `0` dev deps** (`-uuid`, `-sha2`, `-ndarray`, `-tempfile`). Stage 2b retired all `71` strictly legacy `#[pyclass]`es (`-9,211` LOC in `alfars-py`; `-18,023` net workspace LOC), relocated clean ops-governance (`governance.rs`) & `ExecutionReconcileReport`/`Fill` (`audit.rs`), pruned `11` legacy-only non-CI test files + cross-crate `include_str!` probes, converged v1.0 `__all__` to **`103` exports** (`84` classes + `17` fns + `2` exceptions), and removed `"alfars-py"` from all `18` quarantine rules in `tools/policy.toml`. | `alfars-py` **100% legacy-free (`18 → 0` allowlists, `0` `::legacy::` refs)** — completing **100% legacy-free Layer 4** (`4/4` crates); `4` sole-consumer `alfars_lab::legacy::*` subtrees drained to `[]` for ADR-024; `22` prod / `0` dev deps; `0` raw `std::fs` in `alfars-py`; `tools/check_policy.py` (`5/5`), `make check`, `make test`, `make demo` green. |
| **Stage 3 (Complete): Balanced Rust 2024 Monolith Decomposition, 20th Strict Lint Ratchet, Full CI Enrollment & Living Docs Closeout** | Replaced `ns/mod.rs` with `ns.rs` and decomposed all `9` surviving monoliths (`pipeline/`, `dataspec/`, `reports/`, `conversions/`, `declarative_warehouse/`, `ns/factor/`, `lab/`, `lab_backtest/`, `opt_spec/`) into **`75` balanced Rust 2024 files** (`38,218` prod LOC / `0` test LOC; max prod `lab.rs` `1,129` LOC, `74/75` files `≤ 992` LOC; `0` `mod.rs`, `0` single-file dirs, `0` `#[path]`, `0` `pub use *`); resolved all strict-lint debt honestly (`0` `unreachable_pub` — narrowed to `pub(crate)`, `0` `unused_self` via `_slf: &Bound<'_, Self>`, `0` internal non-PyO3 `too_many_arguments` via typed `*Args` structs, `0` banned clippy allows, `0` `let _ = self;`, `0` dead test unwraps); locked `crates/alfars-py/src/lib.rs` under `#![deny(unsafe_code, unreachable_pub)]` + **`20th / 21`** 7/7 `[strict_lint_ratchet]` (sole audited `unsafe`: `arrow_bridge.rs:91`); fixed streaming `FactorNS.eval_many` `ResourceLimit` 1-by-1 chunk fallback in `ns/factor_ops.rs` and `pub(crate)` struct detection in `test_lib_surface.py`; enrolled unfiltered `test_lib_surface.py` (`11/11`), `test_factor_cache.py` (`2/2`), and `test_factor_postprocess.py` (`1/1`) in `Makefile` & `.github/workflows/ci.yml` (`32` full CI Python suites); closed out all living docs. | **`20/21` `[strict_lint_ratchet]`** (only L1 `alfars-data` left for ADR-024); `75` files, `0` `mod.rs`, `0` single-file dirs, max prod `1,129 ≤ 1,150` LOC; `21/21` workspace `clippy --lib --no-deps -- -D warnings` clean; `_core.abi3.so` rebuilt; all `32` CI Python suites (`378 passed, 2 skipped` under isolated `HOME` + optional-dep blocker), `ruff`, `tools/check_policy.py` (`5/5`), and `make demo` green. |

## Consequences

- **Expected Benefits**:
  - Cuts release wheel compilation from **`8` wheels to `2` `cp311-abi3` wheels** (`1` Linux + `1` macOS arm64), reducing macOS release CI runner time by **~75%** while automatically supporting future Python `3.15+` releases without matrix expansion.
  - Completes **100% legacy-free Layer 4** (`alfars`, `alfars-server`, `alfars-cli`, `alfars-py`), draining `18` quarantine allowlist entries to `0`, deleting `~9,460` prod LOC of legacy PyO3 glue, and unlocking ADR-024's full-workspace zero-legacy sweep (`4` sole-consumer `alfars_lab::legacy::*` subtrees freed).
  - Restores ADR-002's thin-binding invariant (`26 → 22` prod deps, zero raw `std::fs`, zero duplicate math/hashing/permutation code), eliminates all `16` monoliths (`>1,200` prod LOC), and advances `[strict_lint_ratchet]` to **`20/21` workspace crates**.
- **Trade-offs & Risks**:
  - **`isinstance(report, dict)` vs. `isinstance(report, collections.abc.Mapping)`**: Replacing `extends = PyDict` changes `isinstance(report, dict)` from `True` to `False` on the `6` report classes while keeping full `Mapping` protocol compatibility (`[]`, `in`, `len`, iteration, `.keys()`, `.values()`, `.items()`, `.get()`, `==`, `.to_dict()`). Verified impact across all `49` test suites and `examples/` is a single assertion (`test_research_ergonomics.py:192`); release notes will document the `Mapping` contract explicitly.
  - **Removal of `~71` legacy Python classes**: Eliminates legacy `TaskGraph`/`BundleNS`/W2/T4/neutral-QP/strat-legacy Python entrypoints in favor of the clean declarative `AlfarsLab` / `DataSpec` / `Pipeline` / `BookSpec` / `FactorWarehouse` / `ClusterNS` surface. Mitigated by verifying `0` legacy usages across `examples/` and `benches/` and keeping all `9` Category (B) clean-core seams intact.
  - **Cross-crate Stage 2 coordination (`alfars-py` ↔ `alfars-lab` / `alfars-warehouse` / `alfars-book` / `alfars-executor` / `alfars-mine`)**: Promoting `bind_data_env`/`resolve_outside_participation`, re-backing `FactorCandidate`/`FactorReservation`, pushing down FS/math helpers, and updating `3` cross-crate `include_str!` tests span multiple layers; mitigated by Phase 0B caller-first specifications and `tools/check_policy.py`.

### Verified Baseline (`f7170dd`) vs. Achieved Final State (ADR-023 Stages 1–3 Complete)

| Metric | Pre-ADR-023 Baseline (Verified, `f7170dd`) | Achieved Final State (ADR-023 Stages 1–3 Complete) |
|---|---|---|
| **Wheel ABI & Release Matrix** | `6` `extends = PyDict` classes block `pyo3/abi3-py311`; `.github/workflows/release.yml` builds **`8` wheels** (`4` Linux + `4` parallel `macos-15` matrix jobs) | **`0` `extends = PyDict`** (`6` typed `Mapping` classes + `Mapping.register` + `.pyi` `Mapping[...]`); **`pyo3/abi3-py311`** enabled (`_core.abi3.so` / `cp311-abi3`); **`2` wheels total** (`1` Linux + `1` single-job `macos-15` `cp311-abi3`, ~75% macOS CI cost reduction) |
| **Python Surface & Legacy Quarantine** | `__all__ = 174` (`155` classes = `82` core + `2` dual-used + `71` legacy-only; `2` exceptions; `17` fns); **`18 / 25`** workspace legacy allowlists (sole consumer of `4` `alfars_lab::legacy::*` subtrees); `11` legacy-only non-CI test files | **100% legacy-free (`18 → 0` allowlists, `0` `::legacy::`, `0` `legacy/` module — all `4/4` L4 crates legacy-free)**; `__all__ = 103` (`84` classes + `17` fns + `2` exceptions; `71` legacy classes & `11` legacy-only test files retired); all `9` Category (B) clean seams preserved; `4` `alfars_lab::legacy::*` subtrees drained to `[]` for ADR-024 |
| **Crate Footprint & Module Layout** | `39` `.rs` files (`46,079` LOC: `46,012` prod / `67` dead `#[cfg(test)]`, `0` `#[test]`); `1` `mod.rs` (`ns/mod.rs`); **`16` monoliths `>1,200` prod LOC** (max `pipeline.rs` `5,283` LOC) | **`75` balanced Rust 2024 files (`38,218` prod / `0` test LOC; `-7,861` net LOC vs. baseline)**: **`0` `mod.rs`** (`ns.rs`), **`0` single-file dirs**, **`0` `#[path]`**, **`0` `pub use *`**, `0` cycles; all `9` surviving monoliths split (**max prod `lab.rs` `1,129` LOC**, `74/75` files `≤ 992` LOC) |
| **Thinness & Manifest Profile** | **`26` prod / `0` dev deps** (dead `uuid`, direct `sha2`, direct `ndarray`, `tempfile`); raw `std::fs`, `TrialLedger` hashing, 6× symbol permutation, `OptResult` & T1 turnover math in L4 | **`22` prod / `0` dev deps** (`-uuid`, `-sha2`, `-ndarray`, `-tempfile`); `0` raw `std::fs`; all `24/24` caller-backed L1–L3 push-down/seam APIs wired (`0` zero-caller `pub`) |
| **Strict-Lint Ratchet, `unsafe` & CI** | Outside `[strict_lint_ratchet]` (`19/21` workspace); `229` `unreachable_pub`, `1` unused dep, `29` `unused_self`, `11` dead test `.unwrap()`, `25` internal `too_many_arguments`; `1` audited `unsafe` (`arrow_bridge.rs:91`); filtered `test_lib_surface.py` in CI | **`20th / 21` 7/7 `[strict_lint_ratchet]` crate** under `#![deny(unsafe_code, unreachable_pub)]` (sole audited `arrow_bridge.rs:91`); `0` `unreachable_pub`/`unused_self`/dead-test unwraps/internal `too_many_arguments`/`let _ = self;`; unfiltered `test_lib_surface.py` + `test_factor_cache.py` + `test_factor_postprocess.py` enrolled (**`32` CI Python suites, `378 passed, 2 skipped`** offline) |
