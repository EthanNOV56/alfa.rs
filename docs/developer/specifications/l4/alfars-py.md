# `alfars-py` & `py-alfars/` — `abi3-py311` Single-Wheel Release, 100% Legacy Exit, Push-Down Thinning & Balanced Rust 2024 Specification

> Layer: **L4 Surface (`crates/alfars-py` + `py-alfars/` · Target 100% Legacy-Free · `abi3-py311`)** + **Caller-Backed L1–L3 Seam Promotions & Push-Down Helpers** · Architecture: [alfars-py.md](../../architecture/modules/l4/alfars-py.md) · Governing ADR: [ADR-023](../../decisions/ADR-023-l4-alfars-py-abi3-and-legacy-exit.md)

This caller-first specification defines the exact contracts, type layouts, three-place synchronization roster, cross-layer caller-backed `pub` symbols, non-thin push-down relocations, balanced Rust 2024 module decomposition, **20th / 21** `[strict_lint_ratchet]` lock, and CI enrollment across **ADR-023 Stages 1–3**.

Companion L4 specifications:
- [alfars-facade-and-server.md](alfars-facade-and-server.md) — ADR-022 Stage 1 (`crates/alfars` facade & `crates/alfars-server` hardened Axum control plane, 17th–18th ratchets).
- [alfars-cli.md](alfars-cli.md) — ADR-022 Stages 2–3 (`crates/alfars-cli` operational CLIs, `lob_experiment` domino deletion & Tushare seam, 19th ratchet).

---

## 1. Stage 1: `abi3-py311` Single-Wheel Release & Six Typed `Mapping` Reports

### 1.1 Exact Struct Layouts for the Six Converted `Mapping` Report Classes

Across all `39` baseline source files in `crates/alfars-py/src/`, the **sole** blocker to `pyo3/abi3-py311` (CPython 3.11 Limited API; PEP 697 requires Python `3.12+`) is `#[pyclass(..., extends = PyDict)]` on six report classes. Stage 1 replaces `extends = PyDict` with `#[pyclass(name = "...", mapping)]` owning an internal `data: Py<PyDict>` field alongside typed metadata, removing every `PyClassInitializer` and every `slf.cast::<PyDict>()` call on report handles:

| # | Python Class | Rust Struct & Baseline Location | Stage-1 Struct Definition & Constructor | Internal Dict Accessor |
|---|---|---|---|---|
| **1** | `QuantileReport` | `PyQuantileReport` (`reports.rs:968`) | `#[pyclass(name = "QuantileReport", mapping)] pub(crate) struct PyQuantileReport { data: Py<PyDict>, #[pyo3(get, set)] _oos_start: Option<String> }` · `#[new] #[pyo3(signature = (data=None, *, oos_start=None))]` | `self.data.bind(py)` (`pub(crate) fn dict_ref<'py>(&self, py: Python<'py>) -> &Bound<'py, PyDict>`) |
| **2** | `QuantileReportCollection` | `PyQuantileReportCollection` (`reports.rs:1351`) | `#[pyclass(name = "QuantileReportCollection", mapping)] pub(crate) struct PyQuantileReportCollection { data: Py<PyDict>, failures: BTreeMap<String, String>, cum_fdr: BTreeMap<String, (f64, f64)> }` · `#[new] #[pyo3(signature = (data=None))]` | `self.data.bind(py)` |
| **3** | `BacktestResult` | `PyBacktestResult` (`reports.rs:1787`) | `#[pyclass(name = "BacktestResult", mapping)] pub(crate) struct PyBacktestResult { data: Py<PyDict>, #[pyo3(get, set)] _name: Option<String>, #[pyo3(get)] _booksize: f64, #[pyo3(get)] _compound: bool }` · `#[new] #[pyo3(signature = (data=None, *, name=None, booksize=1.0, compound=true))]` | `self.data.bind(py)` + `pub(crate) fn dict_ref<'py>(&self, py: Python<'py>) -> &Bound<'py, PyDict>` |
| **4** | `BacktestComparison` | `PyBacktestComparison` (`reports.rs:2845`) | `#[pyclass(name = "BacktestComparison", mapping)] pub(crate) struct PyBacktestComparison { data: Py<PyDict>, benchmark: Option<Py<PyBacktestResult>>, benchmark_name: String, ledger_dsr: BTreeMap<String, (f64, f64)> }` · `#[new] #[pyo3(signature = (results=None, *, benchmark=None, benchmark_name="Benchmark"))]` | `self.data.bind(py)` |
| **5** | `FactorLedgerReport` | `PyFactorLedgerReport` (`trial_ledger.rs:228`) | `#[pyclass(name = "FactorLedgerReport", mapping)] pub(crate) struct PyFactorLedgerReport { data: Py<PyDict> }` · constructed via `factor_summary_to_py` (no bare Python `#[new]`, matching baseline) | `self.data.bind(py)` |
| **6** | `StrategyLedgerReport` | `PyStrategyLedgerReport` (`trial_ledger.rs:270`) | `#[pyclass(name = "StrategyLedgerReport", mapping)] pub(crate) struct PyStrategyLedgerReport { data: Py<PyDict> }` · constructed via `strategy_summary_to_py` (no bare Python `#[new]`, matching baseline) | `self.data.bind(py)` |

**Internal call-site migration (`PyClassInitializer` & `.cast::<PyDict>()` elimination)**:
- Replace all `12` `PyClassInitializer::from(...)` sites (`reports.rs:982, 1365, 1498, 1650, 1676, 1694, 1847, 1910, 2964, 3296`; `trial_ledger.rs:406, 500`) with direct `Bound::new(py, Py*{ data: dict.unbind(), ... })`.
- Replace all `.cast::<PyDict>()` calls on the `6` report instances — specifically `reports.rs` (`lines 992, 1032, 1121, 1400, 1476, 1503, 1514, 1521, 1654, 1678, 1700, 1812, 1853, 1932, 1954, 1978, 2005, 2016, 2050, 2062, 2068, 2105, 2113, 2121, 2135, 2161, 2243, 2293, 2378, 2442, 2547, 2671, 2676, 2875, 2916, 2933, 2938, 2990, 3145, 3229, 3233, 3269, 3302`), `trial_ledger.rs` (`lines 235, 240, 250, 254, 277, 282, 292, 296, 407, 501`), and `lab_backtest.rs:1490` — with `dict_ref(py)` / `self.data.bind(py)`.
- In `reports.rs:50, 69` (`update_dict_from_mapping`, `mapping_get`), preserve the existing fallback from `source.cast::<PyDict>()` to `source.call_method0("items")` / `source.call_method1("get", ...)` so passing any `Mapping` report (e.g., `QuantileReport` or `BacktestResult`) into `QuantileReport(other)` or `BacktestResult(other)` copies seamlessly.

### 1.2 Shared Internal `Mapping` Protocol Helper Contract

Define one shared internal helper module (`reports::mapping` in Stage 3; internal helper functions in `reports.rs` during Stage 1, imported by `trial_ledger.rs`) invoked by all `6` report `#[pymethods]` blocks so read-only `Mapping` semantics are written once and identical across every report type:

```rust
pub(crate) fn mapping_getitem(dict: &Bound<'_, PyDict>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>>;
pub(crate) fn mapping_contains(dict: &Bound<'_, PyDict>, key: &Bound<'_, PyAny>) -> PyResult<bool>;
pub(crate) fn mapping_len(dict: &Bound<'_, PyDict>) -> usize;
pub(crate) fn mapping_bool(dict: &Bound<'_, PyDict>) -> bool;
pub(crate) fn mapping_iter(dict: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>>;
pub(crate) fn mapping_richcmp(
    dict: &Bound<'_, PyDict>,
    other: &Bound<'_, PyAny>,
    op: pyo3::basic::CompareOp,
) -> PyResult<Py<PyAny>>;
pub(crate) fn mapping_keys(dict: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>>;
pub(crate) fn mapping_values(dict: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>>;
pub(crate) fn mapping_items(dict: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>>;
pub(crate) fn mapping_get(
    dict: &Bound<'_, PyDict>,
    key: &Bound<'_, PyAny>,
    default: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>>;
pub(crate) fn mapping_to_dict(dict: &Bound<'_, PyDict>) -> PyResult<Py<PyDict>>;
```

**Exact behavioral invariants on all `6` classes**:
1. **`__getitem__(self, key)`**: Calls `dict.get_item(key)?`; returns `val.unbind()` if `Some(val)`, else raises `PyKeyError::new_err(key.clone().unbind())`. Unhashable keys propagate `TypeError` natively from CPython `PyDict_GetItemWithError`.
2. **`__contains__(self, key)`**: Delegates to `dict.contains(key)` (propagates `TypeError` on unhashable keys, matching `dict`).
3. **`__len__(self)` / `__bool__(self)`**: `dict.len()` and `!dict.is_empty()`.
4. **`__iter__(self)`**: Calls `dict.as_any().call_method0("__iter__")?.unbind()` (exact insertion-order key iterator).
5. **`keys()` / `values()` / `items()`**: Delegates to `dict.as_any().call_method0("keys" | "values" | "items")`, returning genuine CPython `dict_keys` / `dict_values` / `dict_items` view objects (supporting set operations `&`, `|`, `-`, `^`, `in`, and `len`).
6. **`get(self, key, default=None)`**: `#[pyo3(signature = (key, default=None))]`; returns `val.unbind()` if present, else `default.unwrap_or_else(|| py.None())`.
7. **`to_dict(self)`**: Returns `dict.copy()?.unbind()` — a fresh shallow `dict` copy (never exposes internal mutable `PyDict` reference directly).
8. **`__richcmp__(self, other, op)`**:
   - `CompareOp::Eq` / `CompareOp::Ne`:
     - Fast path: if `other.cast::<PyDict>()` succeeds, compare `dict.as_any().eq(other)?` (negated for `Ne`).
     - Generic `Mapping` path: check `isinstance(other, collections.abc.Mapping)` (including comparing `QuantileReport == QuantileReport` or `BacktestResult == MappingProxyType(...)`). If `other.len()? != dict.len()`, equality is `false`; otherwise verify for every `(k, v)` in `dict.iter()` that `other.contains(&k)?` and `other.get_item(&k)?.eq(&v)?`.
     - Non-`Mapping` `other`: return `py.NotImplemented()` so Python falls back to reflected comparison and yields `False` (`==`) / `True` (`!=`), matching `collections.abc.Mapping.__eq__`.
   - `CompareOp::Lt | Le | Gt | Ge`: Return `py.NotImplemented()` (raising `TypeError`, matching `dict` and `Mapping`).
9. **Read-only enforcement**: Do **not** implement `__setitem__` or `__delitem__`; item assignment raises `TypeError` (verified `0` in-place item mutations exist across all `49` Python test suites and `examples/`).

### 1.3 Python Facade, Stubs (`.pyi`), Test Migration & `abi3-py311` Build Wiring

1. **`py-alfars/alfars/__init__.py`**:
   - Import `from collections.abc import Mapping as _Mapping` and register all `6` report types as virtual `Mapping` subclasses immediately after importing from `._core`:
     ```python
     for _mapping_cls in (
         BacktestComparison,
         BacktestResult,
         FactorLedgerReport,
         QuantileReport,
         QuantileReportCollection,
         StrategyLedgerReport,
     ):
         _Mapping.register(_mapping_cls)
     del _mapping_cls, _Mapping
     ```
2. **`py-alfars/alfars/__init__.pyi`**:
   - Update all `6` class bases from `dict[str, ...]` to `Mapping[str, ...]`:
     - `class QuantileReport(Mapping[str, Any]):`
     - `class QuantileReportCollection(Mapping[str, QuantileReport]):`
     - `class BacktestResult(Mapping[str, Any]):`
     - `class BacktestComparison(Mapping[str, BacktestResult]):`
     - `class FactorLedgerReport(Mapping[str, Any]):`
     - `class StrategyLedgerReport(Mapping[str, Any]):`
   - Declare explicit typed protocol methods (`__getitem__`, `__contains__`, `__len__`, `__bool__`, `__iter__`, `keys`, `values`, `items`, `get`, `to_dict`) on each of the `6` stub classes so both static type checkers and `test_lib_surface.py::test_stub_member_and_signature_sync` verify exact parity with `alfars._core`.
3. **Test Migration & `Mapping` Contract Suite**:
   - Update the sole `isinstance(qr, dict)` assertion in `py-alfars/tests/test_research_ergonomics.py:192` to `isinstance(qr, Mapping)` (importing `from collections.abc import Mapping`).
   - Add dedicated offline `abi3` & `Mapping` contract tests (in `py-alfars/tests/test_research_ergonomics.py`) exercising all `6` report classes for: `isinstance(obj, Mapping)` is `True`, `not isinstance(obj, dict)`, `[]` + missing-key `KeyError`, `in`, `len()`, `bool()`, `list(obj)`, `keys()`/`values()`/`items()`, `get(k)`/`get(missing, sentinel)`, `obj == obj.to_dict()`, `obj == obj`, `obj != {}`, `obj != 42`, read-only `TypeError` on `obj["x"] = 1`, and `alfars._core.__file__` ending in `.abi3.so` (Unix) / `.pyd` (Windows).
4. **Cargo & Maturin `abi3-py311` Wiring**:
   - Root `Cargo.toml:113`:
     ```toml
     pyo3 = { version = "0.28", features = ["extension-module", "abi3-py311"] }
     ```
     (Enabling `abi3-py311` at workspace dependency level guarantees `cargo check --workspace`, `cargo clippy -p alfars-py --lib`, `maturin develop`, and `maturin build` all enforce the Python `3.11` Limited API at compile time.)
   - `crates/alfars-py/Cargo.toml:36`: retains `pyo3.workspace = true`.
   - `py-alfars/pyproject.toml:112`:
     ```toml
     [tool.maturin]
     manifest-path = "../crates/alfars-py/Cargo.toml"
     python-source = "."
     module-name = "alfars._core"
     features = ["pyo3/extension-module", "pyo3/abi3-py311"]
     ```
5. **Stale `_core.cpython-*.so` Cleanup Rule (Mandatory for Editable Installs)**:
   - Because CPython's import machinery prioritizes version-specific `_core.cpython-312-*.so` over `_core.abi3.so`, any leftover pre-`abi3` binary in `py-alfars/alfars/` or `.venv` silently shadows the freshly built `_core.abi3.so`.
   - Update `Makefile` `build` and `build-dev` targets to delete stale version-specific binaries before invoking `maturin develop`:
     ```makefile
     build:
     	rm -f py-alfars/alfars/_core.cpython-*.so py-alfars/alfars/_core.cp*.pyd
     	cd py-alfars && uv run maturin develop --release

     build-dev:
     	rm -f py-alfars/alfars/_core.cpython-*.so py-alfars/alfars/_core.cp*.pyd
     	cd py-alfars && uv run maturin develop
     ```
6. **`.github/workflows/release.yml` Streamlining (`8 → 2` Wheels Total)**:
   - **`build-linux`** (`ubuntu-latest`): builds **one** `manylinux_2_28` `x86_64` `cp311-abi3` wheel via `args: --release -j 4 --out dist -i python3.11`; asserts exactly `1` `*-cp311-abi3-manylinux_2_28_x86_64.whl` is emitted.
   - **`smoke-test-linux`** (`ubuntu-latest`, matrix `["3.11", "3.12", "3.13", "3.14"]`, `needs: [build-linux]`): installs the single Linux `cp311-abi3` wheel on every Python version `3.11`–`3.14` and runs a smoke command verifying `import alfars`, `alfars._core.__file__.endswith(".abi3.so")`, `isinstance(alfars.BacktestResult(), collections.abc.Mapping)`, and `alfars.__version__`.
   - **`build-macos`** (single `macos-15` job — **removes the 4-way `strategy.matrix.python-version`**, cutting macOS release runner consumption by ~75%): installs Python `3.11`, compiles **one** `aarch64-apple-darwin` `cp311-abi3` wheel (`args: --release --out dist -i "${{ steps.setup-python.outputs.python-path }}"`), asserts exactly `1` `*-cp311-abi3-macosx_*_arm64.whl` is emitted, then smoke-tests that wheel sequentially across Python `3.11`, `3.12`, `3.13`, and `3.14` (via `astral-sh/setup-uv` + `uv venv --python <ver>` + `pip install --find-links py-alfars/dist alfars` + the same `abi3`/Mapping smoke check), uploading artifact `wheels-macos-arm64`.
   - **`publish`** (`needs: [smoke-test-linux, build-macos]`): downloads both wheel artifacts (`2` `.whl` files total) and publishes to PyPI (OIDC) and GitHub Release.

---

## 2. Stage 2: 100% Legacy-Free `alfars-py` (`18 → 0` Allowlists), Category (B) Seams, Push-Down Thinning & Manifest Diet (`26 → 22`)

### 2.1 Exact v1.0 Public Python Surface (`__all__`: `174 → 103`, Three-Place Synchronized)

Stage 2 removes **`71`** strictly legacy/orphan `#[pyclass]`es (`~9,460` prod LOC) across `11` categories while preserving **`103`** clean core exports (`84` classes + `2` exceptions + `17` top-level functions) in strict lockstep across `crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, and `py-alfars/alfars/__init__.pyi`:

#### Retired Legacy-Only & Unreachable Python Classes (`71` Classes Across Categories A1–A11)

| Cat | Retired Domain | Count | Exact Retired Python Exports | Owning Rust File Action |
|---|---|---|---|---|
| **A1** | Legacy `TaskGraph` & Scheduler | `6` | `TaskGraph`, `TaskSpec`, `RetryPolicy`, `ResearchBatch`, `RunReport`, `PreflightReport` *(only produced by `lab.preflight(ResearchBatch)`)* | Delete `tasks.rs` (after moving `7` clean ops-governance classes + `PreflightCheck` to `governance.rs`, Seam B7); remove `submit`/`cancel`/`rerun`/`preflight`/`result`/`results` from `PyLab` & `kind_*`/`state_name`/`report_to_py` from `conversions.rs`. |
| **A2** | Legacy Research Bundles | `4` | `ResearchPackage`, `ResearchBundleRoot`, `ResearchBundleManifest`, `ResearchBundleImportReceipt` | Delete `bundle.rs` & `ns/bundle.rs`; remove `lab.bundle` getter & `lab.import_package` from `PyLab`; remove `research_bundle_limits_from_py` from `conversions.rs`. |
| **A3** | Legacy Local Mining Workflows | `5` | `MineProviderSelection`, `MineWorkflowDiscoveryRequest`, `MineWorkflowRequest`, `MineWorkflowStatus`, `MineWorkflowPreflight` | Delete `ns/mine.rs` & `lab.mine` getter; prune legacy structs from `mine.rs` (retaining `MineConfig`, `MineRecommendations`, `validate_mine_grammar`, `plan_mine_allocation`, `run_gp_mine`). |
| **A4** | Legacy W2 Factor Warehouse & Onboarding | `9` | `GateEvidence`, `FactorReserveConfig`, `FactorBatchTestConfig`, `FactorBatchReport`, `FactorBatchEntry`, `FactorWarehouseRecord`, `FactorWarehousePage`, `FactorHistory`, `FactorResearch` | Delete `factor_warehouse.rs` & `PyFactorResearch` from `cluster_warehouse.rs`; delete legacy onboarding/W2 forwarding methods (`catalog`, `definition`, `candidate`, `plan_onboarding`, `revise_onboarding_resources`, `repair_onboarding_declaration`, `repair_onboarding_execution`, `onboard`, `onboarding_status`, `research`) from `ns/factor.rs`; delete `legacy_records_to_record_batch` from `declarative_warehouse.rs`. |
| **A5** | Legacy T4 Portfolio & Unconstructible `Book` | `9` | `Book` *(only produced by retired `OptRun.book` / `TaskGraph`)*, `PortfolioSleeve`, `PortfolioReconstructionSegment`, `PortfolioMatchingConfig`, `PortfolioConfig`, `PortfolioOrder`, `PortfolioFill`, `PortfolioDailySnapshot`, `Portfolio` | Prune all `9` classes from `portfolio.rs` (retaining clean `blend_sleeves` & `plan_portfolio_rebalance`); remove `portfolio_err` from `conversions.rs`. |
| **A6** | Legacy Neutral-QP Optimization | `7` | `ChinaStyleExposureDimension`, `ChinaStyleExposureSet`, `NeutralObjectiveDeclaration`, `NeutralConstraintDeclaration`, `OptimizeConfig`, `OptComparison` *(only produced by `OptRun` / `lab.opt.comparison`)*, `OptRun` | Prune all `7` classes from `opt.rs` (retaining `ExposurePreprocessDeclaration`, `LedoitWolfDeclaration`, `ClarabelSolverDeclaration`, `DailyStyleDeclaration`, `DailyStyleReport`, `PureStylePortfolioReport`, `estimate_covariance`, `solve_kkt`); remove `OptimizeConfig` branch & `get`/`comparison` from `ns/opt.rs`. |
| **A7** | Legacy Strat Synthesis & Research | `9` | `SynthesizeConfig`, `StratPreparation`, `StratBenchmarkComparison`, `Strat`, `StratLibrarySelection`, `StratCatalogSelection`, `StratResearchBacktest`, `StratFactorBenchmarks`, `StratFactorBenchmark` | Prune all `9` classes (+ `67`-line dead `#[cfg(test)]` block) from `strat.rs` (retaining `StratPreview`, `StratLgbmResearch`, `StratLinearResearch`); prune legacy methods (`_prepare`, `synthesize`, `plan_catalog`, `select_lgbm_catalog`, `research_lgbm_catalog`, `backtest_lgbm`, `research_factor_benchmarks`, `backtest_factor_benchmark`, `research_lgbm_library`, `select_lgbm_factors`, `get`, `comparison`) from `ns/strat.rs` & legacy replay branches from `ns/opt.rs`. |
| **A8** | Legacy Factor Screen & Backtest Configs/Reports | `9` | `FactorRunConfig`, `FactorBacktestConfig`, `FactorScreenConfig`, `FactorScreenReport`, `FactorBacktestReport`, `BacktestReport`, `LayerReport`, `LegReport`, `LongShortReport` | Prune all `9` classes from `factor.rs` (retaining clean `PyFactor`). |
| **A9** | Legacy Strict Factor Diag | `2` | `DiagConfig`, `FactorTestReport` *(plus unregistered internal `LegProjectionView`, `LayerExcessView`, `ScreenSectionView`)* | Prune all legacy structs from `diag.rs` (retaining clean `evaluate_rank_ic` & `evaluate_multiple_testing`). |
| **A10** | Legacy Execution, Account Backtest & Paper Session | `9` | `BacktestRunRecord`, `BacktestFill`, `BacktestDailySnapshot`, `BacktestResidual`, `ExecConfig`, `BacktestConfig`, `ReconcileConfig`, `PaperSession`, `PaperReport` | Delete `backtest_records.rs` (after relocating clean `ExecutionReconcileReport` & `Fill` to `audit.rs`, Seam B6); remove `refresh` & `paper_session` from `PyLab`. |
| **A11** | Legacy DataSync & `UniverseDefinition` | `2` | `DataSyncConfig`, `UniverseDefinition` | Prune both from `data_env.rs` (retaining clean `DataSource` & `DataEnv`); delete `DataNS.sync()` from `ns/data.rs`. |
| **Total** | **11 Categories** | **`71`** | **Exact count verified against baseline `174` exports** | **Deletes `6` whole files + `ns/mod.rs` and prunes `~9,460` prod LOC** |

#### Surviving Clean Core v1.0 `__all__` Roster (`103` Exports = `84` Classes + `2` Exceptions + `17` Functions)

- **Exceptions (`2`)**: `AlfarsError`, `LookaheadError`.
- **Clean Top-Level Functions (`17`)**: `blend_sleeves`, `estimate_covariance`, `evaluate_multiple_testing`, `evaluate_rank_ic`, `evaluate_t1_nav`, `plan_mine_allocation`, `plan_portfolio_rebalance`, `promote_warehouse_closure`, `reconcile_plan_fills`, `replay_coordination_audit`, `run_gp_mine`, `simulate_nav_backtest`, `solve_kkt`, `sweep_warehouse_blobs`, `validate_mine_grammar`, `verify_artifact_closure`, `verify_audit_wal`. *(Plus internal `_core` helpers `_normalize_date`, `_resolve_source_files` not in `__all__`, matching baseline.)*
- **Clean Core Classes (`84`)**:
  - **Session & Data Environment (`3`)**: `AlfarsLab`, `DataEnv`, `DataSource`.
  - **Declarative `DataSpec` PIT Engine (`18`)**: `AsofJoin`, `DataSpec`, `DateAsofJoin`, `EventAggJoin`, `EventCountJoin`, `EventStateJoin`, `EventTriggerJoin`, `ForeignAsset`, `FundamentalAsofJoin`, `FuturesRollJoin`, `IntervalJoin`, `IntradayRollupJoin`, `OptionSurfaceJoin`, `SessionClock`, `StaticJoin`, `TableJoin`, `TableSource`, `UniverseSpec`.
  - **Reports, Execution Specs & Trial Ledger (`11`)**: `BacktestComparison` (`Mapping`), `BacktestResult` (`Mapping`), `BacktestSpec`, `EpochView`, `ExecutionSpec`, `FactorLedgerReport` (`Mapping`), `QuantileReport` (`Mapping`), `QuantileReportCollection` (`Mapping`), `StrategyLedgerReport` (`Mapping`), `Tearsheet`, `TrialLedgerConfig`.
  - **Factors, Modeling, Pipeline & ML (`17`)**: `BlendSpec`, `Factor`, `FactorCorrMatrix`, `LgbmSpec`, `LinearSpec`, `LivePrediction`, `OnlineExpertResult`, `OnlineExpertSpec`, `Pipeline`, `PipelineComparison`, `PipelineRun`, `PseudoProdResult`, `RemoteHttpBackend`, `StratLgbmResearch`, `StratLinearResearch`, `StratPreview`, `TruncationAuditReport`.
  - **Risk, Style & Book Optimization (`8`)**: `BookSpec`, `ClarabelSolverDeclaration`, `DailyStyleDeclaration`, `DailyStyleReport`, `ExposurePreprocessDeclaration`, `LedoitWolfDeclaration`, `OptResult`, `PureStylePortfolioReport`.
  - **Declarative Factor Warehouse (`9`)**: `DeclarativeFactorBatchReport`, `DeclarativeFactorHistory`, `DeclarativeFactorPage`, `DeclarativeFactorRecord`, `FactorBoardServer`, `FactorCandidate` *(Seam B1)*, `FactorReservation` *(Seam B1)*, `FactorWarehouse`, `FactorWarehouseConfig`.
  - **Ops Governance & Audit (`10`)**: `DeploymentRecord`, `ExecutionReconcileReport` *(Seam B6)*, `Fill` *(Seam B6)*, `GateReport`, `GateRequest`, `IncidentProtocol`, `PreflightCheck` *(Seam B7)*, `ReleasePlan`, `TelemetryEvent`, `WatchdogReport`.
  - **Mining & Distributed Cluster (`8`)**: `DistributedTaskLimits`, `FactorResearchProfile` *(Seam B4)*, `MineConfig` *(Seam B5)*, `MineRecommendations`, `MiningWave`, `MiningWaveSpec`, `ResearchWorkerDrainReceipt`, `ResearchWorkerSession`.
- **Active `AlfarsLab` Namespaces (`7` core `*NS` handles)**: `lab.data` (`DataNS`), `lab.universe` (`UniverseNS`), `lab.factor` (`FactorNS`), `lab.strat` (`StratNS`), `lab.opt` (`OptNS`), `lab.ml` (`MlNS`), `lab.cluster` (`ClusterNS`). *(Retired: `lab.bundle`, `lab.mine`.)*

### 2.2 Exact Resolution of All Nine Category (B) Clean-Core Seams

| Seam | Target Scope | Exact Concrete Stage-2 Design |
|---|---|---|
| **B1** | `FactorCandidate` & `FactorReservation` | Re-back both directly on clean L3 `alfars_warehouse::declarative` inside `declarative_warehouse`: `PyFactorCandidate { inner: DeclarativeCandidateInput }` and `PyFactorReservation { inner: DeclarativeReservation }`. Remove legacy `evidence: Option<PyGateEvidence>` arg and `.evidence` getter from `FactorCandidate` (`#[pyo3(signature = (name, expression, *, universe="default", direction="long", tags=None, market="CN", supersedes=None, revision_reason=None, role="alpha", pillar=None, hypothesis=None))]`; zero clean callers pass `evidence`). Keep `FactorCandidate.universe` returning `self.inner.universe.as_deref().unwrap_or("default")` so B5 default-mask inheritance (`test_declarative_factor_warehouse.py:459–463`) is preserved bit-for-bit. `FactorReservation` exposes its exact `5` getters (`candidate_id`, `definition_id`, `release_id`, `factor_id`, `existing_definition_alias`) + `__repr__`. `FactorNS.reserve` constructs `PyFactorReservation { inner: res }` directly with zero `alfars_expr::legacy::registry` import. |
| **B2** | `AlfarsLab::bind_data_env` & `lab.universe.define` (`TushareLegacyHooks`) | Relocate `DefaultTushareLegacyHooks` and its `pub(crate)` universe-store helpers from `crates/alfars-lab/src/legacy/task_graph/tushare_hooks.rs` to `crates/alfars-lab/src/session/tushare_hooks.rs` (Depth 2 sibling of `session/state.rs` & `session/lifecycle.rs`, strictly acyclic `state ← tushare_hooks ← lifecycle`, **zero `crate::legacy::*` and zero `alfars_data::legacy::execution` imports**: uses clean L1 `alfars_data::storage::sources::tushare::state::{FetchState, get_str}`, local 8-line panel-version helper replacing `records::to_legacy_stable_panel_version`, and `chrono` UTC formatting replacing `alfars_data::legacy::execution::compact_cutoff`, while temporarily using `alfars-lab`'s existing `alfars_data::legacy::research` allowlist until ADR-024 promotes L1 `alfars-data`). Wire `self.install_tushare_hooks(super::tushare_hooks::default_tushare_hooks())` inside `AlfarsLab::bind_data_env(&mut self, data_env)` (`session/lifecycle.rs:364`) so `crates/alfars-py/src/lab.rs:556` calls clean `lab.bind_data_env(env)` directly (and remove lines `539, 557–560` loading legacy non-distributed `[factor_warehouse]` in `lab.rs`; distributed configs continue routing through `alfars_distributed::open_distributed_coordinator_from_toml`). Add `define_pit_universe` to `TushareLegacyHooks` and expose clean `AlfarsLab::define_pit_universe(...) -> Result<PitUniverseSummary, LabError>` (`session/lifecycle.rs`) so `crates/alfars-py/src/ns/universe.rs:23, 85` holds `PitUniverseSummary` instead of `alfars_data::legacy::research::universe::UniverseDefinition`. *(Keep `legacy/task_graph/tushare_hooks.rs` as a thin `pub(crate)` re-export + `LegacyLabDataExt` forwarding alias until ADR-024 so internal legacy callers compile unchanged.)* |
| **B3** | `AlfarsLab::resolve_outside_participation` | Add `resolve_outside_participation` to `TushareLegacyHooks` (pure core types: `Option<&LabDataEnv>`, `&CheckpointStore`, `Option<&CachedParticipationMask>`, `&str`, `&[TradingDate]`, `&[String]`, `Timestamp`) implemented by `DefaultTushareLegacyHooks`, and expose clean inherent `AlfarsLab::resolve_outside_participation(&mut self, name: &str, dates: &[TradingDate], symbols: &[String], cutoff: Timestamp) -> Result<Vec<bool>, LabError>` in `crates/alfars-lab/src/session/lifecycle.rs`. `crates/alfars-py/src/lab_backtest.rs:614` calls it directly with zero `LegacyLabTaskGraphExt` import. |
| **B4** | **`ClusterNS`, `FactorResearchProfile` & `MiningWaveSpec` Decoupling** *(Concrete Inspected Contract)* | **Three-part clean decoupling preserving 100% of distributed SHA-256 parity and wave/worker lifecycle with ZERO `alfars_lab::legacy::factor_warehouse` imports in `alfars-py`**:<br>1. **Clean Core `FactorResearchProfile` Promotion**: Move `FactorDateRange`, `ChronologicalFold` (from `alfars-lab/src/legacy/task_graph/records.rs:250–267`), and `FactorResearchProfile` + `validate(&self)` / `computed_fingerprint` (from `alfars-lab/src/legacy/factor_warehouse/research.rs:940–959, 1238–1277`; zero legacy field types — strictly `DateRange`, `TradingDate`, `FalseDiscoveryRateMethod`, L0a `Sha256Sink`, `serde`) into clean core `crates/alfars-lab/src/governance/research_profile.rs`, re-exported at `alfars_lab::{FactorDateRange, ChronologicalFold, FactorResearchProfile}` (and re-exported from `alfars_lab::legacy::*` so internal legacy callers compile unchanged). Serde JSON layout and SHA-256 Tag `b"alfars.factor-research-profile\0"` remain **bit-for-bit identical**.<br>2. **Clean Coordinator Profile Accessor (`lab.cluster.profile()`)**: Add `pub fn research_profile(&self, lab: &AlfarsLab) -> Result<FactorResearchProfile, LabError>` on `DistributedResearchCoordinator` (`crates/alfars-distributed/src/coordinator/lifecycle.rs`, internally delegating to `LegacyLabWarehouseExt::factor_research_profile` inside `alfars-distributed`, which retains its allowlist until ADR-024). Add `fn profile(&self, py: Python<'_>) -> PyResult<PyFactorResearchProfile>` on `PyClusterNS` (`crates/alfars-py/src/ns/cluster.rs`), while `FactorNS.profile()` becomes strictly declarative (`FactorWarehouseConfig` only). `cluster_warehouse.rs` drops `PyFactorResearch` and imports `alfars_lab::FactorResearchProfile` cleanly.<br>3. **Clean `ClusterNS.admit(wave_id)` Summary DTO (`MiningWaveAdmissionSummary`)**: Add `pub struct MiningWaveAdmissionSummary` (`crates/alfars-distributed/src/types.rs`, re-exported at `alfars_distributed::MiningWaveAdmissionSummary`) carrying strictly clean core fields projected from `FactorBatchReport` (`family_id`, `policy_id`, `trigger`, `cohort_id`, `warehouse_batch_id`, `entry_count`, `lifecycle_update_count`, `multiple_testing_fingerprint`, `similarity_fingerprint`, `decision_event_ids`, `source_batch_digest`), plus `DistributedResearchCoordinator::admit_mining_wave_summary(&mut self, lab: &mut AlfarsLab, id: &MiningWaveId) -> Result<MiningWaveAdmissionSummary, LabError>` (`crates/alfars-distributed/src/coordinator/wave.rs`). `PyClusterNS::admit(&self, py, wave_id) -> PyResult<Py<PyAny>>` (`ns/cluster.rs:291`) calls `admit_mining_wave_summary` and returns a plain Python `dict[str, Any]` via `serde_to_py_dict`, eliminating `PyFactorBatchReport` and every `alfars_lab::legacy::factor_warehouse` dependency from `alfars-py`. |
| **B5** | `MineConfig.to_spec()` | Delete `PyMineConfig::to_spec` (`mine.rs:804–829`) and `alfars_lab::legacy::{local_mine_legacy, task_graph}` imports from `mine.rs`, retaining clean `MineConfig`, `MineRecommendations`, `validate_mine_grammar`, `plan_mine_allocation`, and `run_gp_mine`. |
| **B6** | `ExecutionReconcileReport` & `Fill` | Move `PyExecutionReconcileReport` (`backtest_records.rs:720–766`) and `PyFill` (`backtest_records.rs:848–881`) into `crates/alfars-py/src/audit.rs` alongside `reconcile_plan_fills` and `verify_audit_wal`; delete `backtest_records.rs`. |
| **B7** | `7` Core Ops-Governance Classes + `PreflightCheck` | Move `PyGateRequest`, `PyGateReport`, `PyPreflightCheck`, `PyReleasePlan`, `PyDeploymentRecord`, `PyWatchdogReport`, `PyTelemetryEvent`, and `PyIncidentProtocol` (all wrapping 100% clean `alfars_lab::{session::gates, session::runtime}` types) from `tasks.rs` into dedicated `crates/alfars-py/src/governance.rs`; retire `PreflightReport` with `ResearchBatch` and delete `tasks.rs`. |
| **B8** | `DataSource` & `DataEnv` | Keep clean `PyDataSource` & `PyDataEnv` in `crates/alfars-py/src/data_env.rs`; delete `PyDataSyncConfig`, `sync_window_date`, `PyUniverseDefinition`, and all `alfars_data::legacy::research` / `alfars_lab::legacy::task_graph` imports. |
| **B9** | Cross-Crate `include_str!` Tests (`3` Crates / `5` Probes) | 1. **`crates/alfars-mine/src/records.rs:1327–1343`** (`mine_run_report_and_python_projection_exact`): **unchanged & green** (`PyMineRecommendations` and its `8` getters remain cleanly in `mine.rs` & `__init__.pyi`).<br>2. **`crates/alfars-lab/src/legacy/task_graph/scheduler.rs:11785–11799`** (`phase_one_source_names_have_no_version_suffix`): remove the `6` `../../../../alfars-py/src/*.rs` entries (since `factor_warehouse.rs` is deleted and L4 naming is owned by `test_lib_surface.py`), retaining all `6` L1–L3 Rust sources.<br>3. **`crates/alfars-lab/src/legacy/task_graph/scheduler.rs:5818–5830`**: remove the retired L4 `.pyi`/`test_lib_surface.py` `PortfolioConfig`/`TaskSpec` `include_str!` assertions while preserving all L3 Rust `portfolio_request_from_task` assertions.<br>4. **`crates/alfars-lab/src/legacy/factor_warehouse/research.rs:63–850`** (`w3_anchor_tests`, lines `252`, `343`, `804–807`, `845`): remove stale `include_str!` probes against deleted `factor_warehouse.rs`, deleted `test_factor_warehouse.py`, deleted `test_research_public_surface.py`, and retired `PyOptimizeConfig` in `opt.rs`; preserve all pure-Rust L3 assertions (`FactorBatchOperation::RevisePolicy`, `load_factor_warehouse_config`, `event_statistics`, `factor_decision.rs`, `BookRecord`). |

### 2.3 Push-Down Thinning & Complete Caller-Backed L1–L3 `pub` Symbol Ledger (`24` Symbols)

Every non-thin filesystem, cryptographic-hashing, domain-math, or orchestration helper in `crates/alfars-py` moves down into its owning L1–L3 crate (and the `6` duplicate canonical symbol-permutation routines collapse into one shared helper in `conversions/arrays.rs`), eliminating **100%** of raw `std::fs` calls from `crates/alfars-py`:

#### Complete Caller-Backed `pub` Symbol Audit Across L1–L3 (`24` New/Promoted Symbols, Zero Speculative APIs)

| # | Owning Crate & Path | Exact `pub` Symbol & Signature | Verified Concrete Production Callers (`crate/file:line`) |
|---|---|---|---|
| **1** | L1 `alfars-persistence` (`src/fs/scratch.rs`) | `ScratchDirectory::new_in_system_temp(prefix: &str) -> Result<Self, PersistenceError>` *(canonicalizes `std::env::temp_dir()` for macOS `/var → /private/var` `O_NOFOLLOW` safety, then calls `Self::new`)* | `crates/alfars-py/src/ns/ml.rs:886, 906` (`MlNS::run_remote`, replacing `tempfile::tempdir()`) |
| **2** | L1 `alfars-persistence` (`src/blob.rs`) | `BlobStore::staging_entry_count(&self) -> Result<usize, PersistenceError>` | `crates/alfars-py/src/warehouse.rs:1049` (`sweep_warehouse_blobs`, replacing raw `count_dir_entries` / `std::fs::read_dir`) |
| **3** | L2 `alfars-executor` (`src/t1.rs`, re-exported in `lib.rs`) | `pub fn compute_t1_executed_turnover(weights: &[f64], exec_prices: &[f64], n_dates: usize, n_assets: usize) -> Result<Vec<f64>, ExecError>` *(matches `t1_nav_flat_core` freeze rules with checked slice lengths)* | `crates/alfars-py/src/executor.rs:19, 148` (`evaluate_t1_nav`) |
| **4** | L3 `alfars-warehouse` (`src/promotion.rs`, re-exported in `lib.rs`) | `pub fn open_durable_checkpoint_store(checkpoint_root: &Path, max_admit_bytes: usize) -> Result<CheckpointStore, PersistenceError>` *(rejects symlinks/non-dirs, enforces `0o700` on fresh dirs, opens bounded Linux `ResearchLocalPersistenceStore` / non-Linux memory store)* | `crates/alfars-py/src/warehouse.rs:803` (`promote_warehouse_closure`, replacing raw `std::fs` at `warehouse.rs:515–607`) |
| **5** | L3 `alfars-warehouse` (`src/promotion.rs`, re-exported in `lib.rs`) | `pub fn open_promotion_audit_engine(clock: &dyn Clock, signer: SignerHandle, wal_path: Option<&Path>) -> Result<AuditEngine, AuditError>` *(safely ensures parent dir before `AuditEngine::with_wal`)* | `crates/alfars-py/src/warehouse.rs:786` (`promote_warehouse_closure`, replacing raw `std::fs::create_dir_all` at `warehouse.rs:791`) |
| **6** | L3 `alfars-lab` (`src/session/state.rs`, re-exported in `lib.rs`) | `pub struct PitUniverseSummary { pub name: String, pub base_alias: String, pub base: String, pub excludes: Vec<String>, pub axis_fingerprint: String }` | `crates/alfars-py/src/ns/universe.rs:23, 85` (`PyUniverseHandle`, `PyUniverseNS::define`) |
| **7** | L3 `alfars-lab` (`src/session/lifecycle.rs`) | `AlfarsLab::define_pit_universe(&mut self, name: &str, base_alias: &str, excludes: Vec<String>, liquidity: Option<String>) -> Result<PitUniverseSummary, LabError>` | `crates/alfars-py/src/ns/universe.rs:85` (`PyUniverseNS::define`) |
| **8** | L3 `alfars-lab` (`src/session/lifecycle.rs`) | `AlfarsLab::resolve_outside_participation(&mut self, name: &str, dates: &[TradingDate], symbols: &[String], cutoff: Timestamp) -> Result<Vec<bool>, LabError>` | `crates/alfars-py/src/lab_backtest.rs:614` (`run_explicit_weights_dict`) |
| **9** | L3 `alfars-lab` (`src/governance/research_profile.rs`, re-exported in `lib.rs`) | `pub struct FactorDateRange { pub start: TradingDate, pub end: TradingDate }` *(promoted from `legacy::task_graph::records:250`)* | `crates/alfars-lab/src/governance/research_profile.rs` (`ChronologicalFold`); `crates/alfars-py/src/cluster_warehouse.rs:91–97`; `crates/alfars-distributed/src/coordinator.rs:88` |
| **10** | L3 `alfars-lab` (`src/governance/research_profile.rs`, re-exported in `lib.rs`) | `pub struct ChronologicalFold { pub train: FactorDateRange, pub validation: FactorDateRange }` *(promoted from `legacy::task_graph::records:264`)* | `crates/alfars-lab/src/governance/research_profile.rs` (`FactorResearchProfile`); `crates/alfars-py/src/cluster_warehouse.rs:84–101` |
| **11** | L3 `alfars-lab` (`src/governance/research_profile.rs`, re-exported in `lib.rs`) | `pub struct FactorResearchProfile { ... }` + `pub fn validate(&self) -> Result<(), LabError>` *(promoted from `legacy::factor_warehouse::research:940`, bit-for-bit serde & SHA-256 preserved)* | `crates/alfars-py/src/cluster_warehouse.rs:35, 277, 310`; `crates/alfars-py/src/ns/cluster.rs:129`; `crates/alfars-distributed/src/types.rs:158, 181, 213`; `crates/alfars-distributed/src/coordinator/snapshot.rs:26`; `crates/alfars-distributed/src/runtime.rs:39` |
| **12** | L3 `alfars-lab` (`src/governance/declarative_warehouse.rs`) | `pub fn export_declarative_catalog_to_path(wh: &DeclarativeFactorWarehouse, format: &str, role: Option<FactorRole>, include_graveyard: bool, path: Option<&Path>) -> Result<String, LabError>` *(writes atomically via L1 `write_bytes_atomic` with `create_parents: true, unix_mode: Some(0o600), sync_parent: true`)* | `crates/alfars-py/src/ns/factor.rs:2033–2056` (`PyFactorNS::export_catalog`, replacing raw `std::fs::create_dir_all` + `std::fs::write`) |
| **13** | L3 `alfars-lab` (`src/governance/trial_ledger.rs`) | `pub fn canonical_expr_hash(expression: Option<&str>, deterministic_fingerprint: Option<&str>, fallback_key: &str) -> String` *(uses L2 `parse_checked_program` + L0a `Sha256Sink`)* | `crates/alfars-py/src/lab_quantiles.rs:51–67, 507, 525` (`backtest_quantiles_many_impl`, replacing direct `sha2::Sha256`) |
| **14** | L3 `alfars-lab` (`src/governance/trial_ledger.rs`, re-exported in `lib.rs`) | `pub struct FactorBatchTrialOutcome { pub factor_name: String, pub expr_hash: String, pub mean_ic: f64, pub hac_t: f64, pub p_value: f64 }` | `crates/alfars-py/src/lab_quantiles.rs:504–538` (`backtest_quantiles_many_impl`) |
| **15** | L3 `alfars-lab` (`src/session/lifecycle.rs`) | `AlfarsLab::record_and_query_factor_batch_trials(&self, scope_window: (String, String), label_spec: &str, outcomes: &[FactorBatchTrialOutcome]) -> Result<BTreeMap<String, (f64, f64)>, LabError>` | `crates/alfars-py/src/lab_quantiles.rs:504–563` (`backtest_quantiles_many_impl`) |
| **16** | L3 `alfars-lab` (`src/governance/trial_ledger.rs`, re-exported in `lib.rs`) | `pub struct StrategyBatchTrialInput { pub strategy_name: String, pub pipeline_fingerprint: String, pub exec_fingerprint: String, pub eval_window: (String, String), pub sharpe_ann: f64, pub daily_dates: Vec<String>, pub daily_returns: Vec<f64> }` | `crates/alfars-py/src/lab_backtest.rs:1480–1557` (`backtest_many_impl`) |
| **17** | L3 `alfars-lab` (`src/session/lifecycle.rs`) | `AlfarsLab::record_and_query_strategy_batch_trials(&self, inputs: &[StrategyBatchTrialInput]) -> Result<BTreeMap<String, (f64, f64)>, LabError>` *(computes `return_moments` + records + queries `n_eff`/`cumulative_dsr`)* | `crates/alfars-py/src/lab_backtest.rs:1473–1597` (`backtest_many_impl`) |
| **18** | L3 `alfars-lab` (`src/modeling/research_opt/spec.rs`, re-exported in `lib.rs`) | `pub struct OptTradeRow { pub symbol: String, pub prev_weight: f64, pub target_weight: f64, pub delta_weight: f64, pub side: &'static str, pub turnover_1way: f64 }` | `crates/alfars-py/src/opt_spec.rs:1367–1415` (`PyOptResult::trades_from`) |
| **19** | L3 `alfars-lab` (`src/modeling/research_opt/spec.rs`) | `ResearchOptResult::prev_weights_map_at(&self, target_date: TradingDate) -> Result<BTreeMap<String, f64>, LabError>` | `crates/alfars-py/src/opt_spec.rs:1312–1328` (`PyOptResult::trades_from`) |
| **20** | L3 `alfars-lab` (`src/modeling/research_opt/spec.rs`) | `ResearchOptResult::trades_from_map(&self, row_idx: usize, prev_weights: &BTreeMap<String, f64>, min_delta: f64) -> Result<(TradingDate, Vec<OptTradeRow>), LabError>` | `crates/alfars-py/src/opt_spec.rs:1357–1398` (`PyOptResult::trades_from`) |
| **21** | L3 `alfars-lab` (`src/modeling/research_opt/spec.rs`) | `ResearchOptResult::to_execution_weights(&self, shift: Option<bool>) -> Vec<f64>` | `crates/alfars-py/src/opt_spec.rs:1437–1462` (`PyOptResult::to_execution_weights`) |
| **22** | L3 `alfars-distributed` (`src/types.rs`, re-exported in `lib.rs`) | `pub struct MiningWaveAdmissionSummary { pub family_id: String, pub policy_id: String, pub trigger: String, pub cohort_id: Option<String>, pub warehouse_batch_id: String, pub entry_count: usize, pub lifecycle_update_count: usize, pub multiple_testing_fingerprint: String, pub similarity_fingerprint: Option<String>, pub decision_event_ids: Vec<String>, pub source_batch_digest: String }` | `crates/alfars-py/src/ns/cluster.rs:291` (`PyClusterNS::admit`) |
| **23** | L3 `alfars-distributed` (`src/coordinator/wave.rs`) | `DistributedResearchCoordinator::admit_mining_wave_summary(&mut self, lab: &mut AlfarsLab, id: &MiningWaveId) -> Result<MiningWaveAdmissionSummary, LabError>` | `crates/alfars-py/src/ns/cluster.rs:291–297` (`PyClusterNS::admit`) |
| **24** | L3 `alfars-distributed` (`src/coordinator/lifecycle.rs`) | `DistributedResearchCoordinator::research_profile(&self, lab: &AlfarsLab) -> Result<FactorResearchProfile, LabError>` | `crates/alfars-py/src/ns/cluster.rs` (`PyClusterNS::profile`) |

**Shared internal deduplication inside `alfars-py` (`6 → 1`)**:
- Extract `pub(crate) fn canonical_symbol_perm(symbols: &[String]) -> Option<Vec<usize>>` and `pub(crate) fn permute_matrix_cols(values: Vec<f64>, n_rows: usize, n_cols: usize, perm: Option<&[usize]>) -> Vec<f64>` in `conversions/arrays.rs`, replacing all `6` duplicate implementations at `conversions.rs:1673`, `factor.rs:1231`, `strat.rs:790`, `ns/strat.rs:178`, `ns/factor.rs:639, 797` (plus `pipeline.rs:2918`).

### 2.4 `tools/policy.toml` Legacy Quarantine Exit (`18 → 0`) & Manifest Diet (`26 → 22`)

1. **`tools/policy.toml [architecture.legacy_quarantine]` (`18 → 0` `alfars-py` entries)**:
   - Remove `"alfars-py"` from all `18` quarantine rules (`alfars_data::legacy::research`, `alfars_expr::legacy::{registry, qcut}`, `alfars_strat::legacy::factor_warehouse`, `alfars_book::legacy::neutral_qp`, `alfars_portfolio::legacy::t4`, `alfars_executor::legacy::{matching, serial_matrix, account_matrix}`, `alfars_diag::legacy::{factor_evidence, screen}`, `alfars_lab::legacy::{task_graph, factor_warehouse, strat_legacy, opt_portfolio_legacy, execution_legacy, local_mine_legacy, research_bundle_legacy}`).
   - The `4` sole-consumer `alfars_lab::legacy::*` subtrees (`strat_legacy`, `opt_portfolio_legacy`, `execution_legacy`, `research_bundle_legacy`) drop to `[]` (zero external consumers), ready for full-workspace deletion in ADR-024.
   - Update `py-alfars/tests/test_policy_guard.py` to assert `"alfars-py"` appears in **zero** `[architecture.legacy_quarantine]` rules — locking **100% legacy-free Layer 4** (`alfars`, `alfars-server`, `alfars-cli`, `alfars-py`).
2. **`crates/alfars-py/Cargo.toml` Manifest Diet (`26/0 → 22/0` Prod/Dev Deps)**:
   - **Drop (`4`)**:
     - `uuid`: `0` uses across `crates/alfars-py` (closes `unused_crate_dependencies`).
     - `sha2`: replaced by L3 `canonical_expr_hash` (over L0a `Sha256Sink`) and deletion of legacy `factor_warehouse.rs:324`.
     - `ndarray`: replaced by `numpy::ndarray::{Array1, Array2}` across all array bindings (`executor`, `factor`, `lab_backtest`, `ns/{data, factor, strat}`, `opt`, `opt_spec`, `portfolio`, `strat`).
     - `tempfile`: replaced by L1 `ScratchDirectory::new_in_system_temp` in `ns/ml.rs:886, 906`.
   - **Retain (`22` prod / `0` dev)**: `16` workspace crates (`alfars-{audit, book, contracts, core, data, diag, distributed, executor, expr, lab, mine, persistence, portfolio, risk, strat, warehouse}`) + `6` external crates (`arrow = { workspace = true, features = ["ffi"] }`, `chrono`, `numpy`, `pyo3`, `serde`, `serde_json`).

### 2.5 Exact Python Test Suite Disposition (Stage 2)

| Disposition | Count | Exact Files & Actions |
|---|---|---|
| **Prune (Legacy-Only Non-CI Suites)** | `11` | Delete: `test_e0_env_universe.py`, `test_factor_backtest_vectorbt.py`, `test_factor_library_candidate.py`, `test_factor_library_onboarding_repair.py`, `test_factor_library_onboarding_resources.py`, `test_factor_warehouse.py`, `test_local_mine_workflow.py`, `test_portfolio_t4.py`, `test_research_bundle.py`, `test_research_public_surface.py`, and `factor_backtest_resource_measurement.py`. |
| **Update (CI Suites With Mixed Clean + Legacy Assertions)** | `12` | Trim retired-class assertions while preserving 100% of clean core & oracle coverage:<br>- `test_audit_core.py`: drop retired `TaskGraph`/`TaskSpec`/`RetryPolicy`/`ResearchBatch`/`RunReport`/`PreflightReport` + `lab.preflight(...)` assertions; retain all `7` clean governance classes + `PreflightCheck` + `ExecutionReconcileReport` + `Fill` + `reconcile_plan_fills`/`verify_audit_wal`.<br>- `test_declarative_factor_warehouse.py`: update any `FactorBatchReport`/`FactorHistory` mentions to declarative types.<br>- `test_diag_core.py`: drop retired `DiagConfig`/`FactorTestReport`/`StratBenchmarkComparison` checks; retain all `evaluate_rank_ic`/`evaluate_multiple_testing` oracle checks.<br>- `test_distributed_core.py`: switch line `476` `lab.factor.profile()` → `lab.cluster.profile()`; drop retired `FactorResearch` docstring checks (`lines 1278–1302`), keeping `FactorResearchProfile` + `ClusterNS` + `MiningWaveSpec` SHA-256 + raw-TCP + worker drain + replay checks.<br>- `test_executor_core.py`: drop retired `BacktestRunRecord`/`ExecConfig`/`PaperSession` checks; retain all `evaluate_t1_nav`/`simulate_nav_backtest` oracle checks.<br>- `test_human_oracles.py`: drop legacy neutral-QP `OptimizeConfig`/`ChinaStyleExposure*` checks; keep `ExposurePreprocessDeclaration`, `LedoitWolfDeclaration`, `ClarabelSolverDeclaration`, `solve_kkt`, `estimate_covariance`, and all pure-NumPy oracles.<br>- `test_lab_core.py`: drop retired `DataSyncConfig`/`FactorRunConfig`/`MineNS`/`ResearchBundle*`/`Book` docstring entries; retain all clean `AlfarsLab`/pipeline/ledger/board/ML oracle tests.<br>- `test_local_mining_lifecycle.py`: replace `lab.mine` handle with `lab.cluster` (`lambda: cluster.workers(maximum=1)`) while testing closed-lab rejection on retained namespaces.<br>- `test_mine_core.py`: drop retired `MineProviderSelection`/`MineWorkflow*`/`MineNS` checks; retain `MineConfig`, `MineRecommendations`, `ClusterNS`, `validate_mine_grammar`, `plan_mine_allocation`, `run_gp_mine`.<br>- `test_opt_portfolio_v1.py`: drop retired `OptimizeConfig`/`OptRun`/`ChinaStyleExposure*` checks; retain `BookSpec`/`OptResult`/`DailyStyle*`/`PureStylePortfolioReport`/`ClarabelSolverDeclaration`/`LedoitWolfDeclaration`/`ExposurePreprocessDeclaration`.<br>- `test_portfolio_core.py`: drop retired `PortfolioSleeve`/`PortfolioConfig`/`PortfolioOrder`/`PortfolioFill` checks; retain all `blend_sleeves` & `plan_portfolio_rebalance` oracle tests.<br>- `test_warehouse_core.py`: drop retired `GateEvidence`/`FactorReserveConfig`/`FactorBatch*`/`FactorWarehouseRecord`/`FactorHistory`/`FactorResearch` checks; retain `FactorCandidate` (without `evidence`), `FactorReservation`, `FactorResearchProfile`, distributed types, `verify_artifact_closure`/`promote_warehouse_closure`/`sweep_warehouse_blobs`. |
| **Update (`test_lib_surface.py` & `test_policy_guard.py`)** | `2` | - `test_lib_surface.py`: remove retired `TaskGraph`/`DataSyncConfig`/`PortfolioConfig`/`FactorWarehouseRecord`/`OptimizeConfig`/etc. sections so the **entire** `test_lib_surface.py` file passes offline (unblocking Stage 3 removal of `-k` CI filter).<br>- `test_policy_guard.py`: update quarantine assertions (`alfars-py` absent from all rules, `4` sole-consumer `alfars_lab::legacy::*` allowlists empty) and lock `[strict_lint_ratchet]` to `20/21` in Stage 3. |
| **Update (Real-Lake Non-CI Suite)** | `1` | `test_distributed_mining.py`: switch `lab.mine.cluster` → `lab.cluster`, `lab.factor.profile()` → `lab.cluster.profile()`, `request.to_spec().inputs` → `request.deterministic_fingerprint`, and `isinstance(report, dict)` for `lab.cluster.admit(wave.id)`. |
| **Retain Untouched (Clean Offline & External Suites)** | `23` | All `18` already-clean CI suites + `test_factor_cache.py`, `test_factor_postprocess.py`, `test_pipeline_regressions.py` (enrolled in CI in Stage 3) + `test_strat_synthesis_v1.py`, `test_finmath_oracle.py`, `test_account_backtest_vectorbt.py`, `test_research_parallel.py`, `test_strat_ranked_catalog.py`, `account_backtest_decimal.py`. |

---

## 3. Stage 3: Balanced Rust 2024 Monolith Decomposition, 20th Strict Lint Ratchet & CI Closeout

### 3.1 Balanced Acyclic Rust 2024 Target File Tree (Max Prod `≤ ~1,100` LOC)

**Non-negotiable layout invariants**:
- **`0` `mod.rs`** (`ns/mod.rs` replaced by Rust 2024 `ns.rs`).
- **`0` single-file subdirectories**, **`0` `#[path]`**, **`0` `pub use *` globs**, **`0` internal cycles**.
- **Single `#[pymethods]` block per `#[pyclass]`** (no `pyo3/multiple-pymethods` / `inventory` crate required): large `#[pyclass]` facades (`PyLab`, `PyFactorNS`, `PyBacktestResult`) keep one concise `#[pymethods]` delegation block while moving implementation bodies and parsers into sibling `pub(super)` submodules.
- **Every file strictly `≤ ~1,100` prod LOC** (verified target max `~1,030` prod LOC).

```text
crates/alfars-py/src/
├── lib.rs                              # (~210) #![deny(unsafe_code)], 7/7 [strict_lint_ratchet] (20th/21), _core registration, AlfarsError/LookaheadError
├── arrow_bridge.rs                     # (~390) [Depth 0] Arrow C Stream PyCapsule bridge (sole audited unsafe at line 91)
├── conversions.rs                      # (~45)  [Depth 0] Facade declaring 4 siblings (0 pub use *)
├── conversions/
│   ├── errors.rs                       # (~360) OptArg, LabError/ExecError/PortfolioError mappers, arg validators, expand_tilde
│   ├── time.rs                         # (~380) Date/Timestamp/TradingDate codecs, parse_window_pair, _normalize_date
│   ├── arrays.rs                       # (~520) 1D/2D NumPy extractors, serde_to_py*, SINGLE canonical_symbol_perm & permute_matrix_cols
│   └── domain.rs                       # (~650) Signal/mask/multiplier/warmup/fee/quantile/explicit-report codecs
├── data_env.rs                         # (~195) [Depth 0] Clean DataSource & DataEnv
├── dataspec.rs                         # (~50)  [Depth 1] Facade declaring 6 siblings
├── dataspec/
│   ├── extract.rs                      # (~330) Source/column/path/date extractors
│   ├── sources.rs                      # (~600) UniverseSpec, SessionClock, TableSource
│   ├── event_joins.rs                  # (~1,030) TableJoin, StaticJoin, AsofJoin, EventTriggerJoin, EventCountJoin, EventAggJoin, IntervalJoin
│   ├── asof_joins.rs                   # (~630) DateAsofJoin, FundamentalAsofJoin, EventStateJoin
│   ├── market_joins.rs                 # (~600) IntradayRollupJoin, FuturesRollJoin, OptionSurfaceJoin
│   └── spec.rs                         # (~560) ForeignAsset, DataSpec, _resolve_source_files
├── reports.rs                          # (~50)  [Depth 1] Facade declaring 6 siblings
├── reports/
│   ├── mapping.rs                      # (~150) Shared Mapping protocol helpers consumed by all 6 Mapping report classes
│   ├── specs.rs                        # (~830) ExecutionSpec, BacktestSpec, Tearsheet, EpochView
│   ├── quantile.rs                     # (~620) QuantileReport (Mapping), QuantileReportCollection (Mapping), scoreboard RecordBatches
│   ├── backtest_helpers.rs             # (~420) Summary normalization, curve/metric extractors, periodic/monthly/rolling RecordBatch builders
│   ├── backtest.rs                     # (~840) BacktestResult (Mapping) single #[pymethods] block
│   └── comparison.rs                   # (~500) BacktestComparison (Mapping), comparison RecordBatch builders
├── trial_ledger.rs                     # (~520) [Depth 1] TrialLedgerConfig + FactorLedgerReport (Mapping) & StrategyLedgerReport (Mapping)
├── opt_spec.rs                         # (~30)  [Depth 1] Facade declaring 3 siblings
├── opt_spec/
│   ├── parse.rs                        # (~300) BookSpec constraint/style/risk-budget parsers
│   ├── book_spec.rs                    # (~750) BookSpec #[pyclass] & #[pymethods]
│   └── opt_result.rs                   # (~270) OptResult delegating trades_from & to_execution_weights to L3 alfars-lab
├── audit.rs                            # (~620) [Depth 2] reconcile_plan_fills, verify_audit_wal, replay_coordination_audit, ExecutionReconcileReport, Fill
├── governance.rs                       # (~520) [Depth 2] GateRequest, GateReport, PreflightCheck, ReleasePlan, DeploymentRecord, WatchdogReport, TelemetryEvent, IncidentProtocol
├── diag.rs                             # (~520) [Depth 2] evaluate_rank_ic, evaluate_multiple_testing
├── executor.rs                         # (~450) [Depth 2] evaluate_t1_nav (calling L2 compute_t1_executed_turnover), simulate_nav_backtest
├── factor.rs                           # (~370) [Depth 2] Clean PyFactor (using shared conversions::arrays::canonical_symbol_perm)
├── mine.rs                             # (~640) [Depth 2] MineConfig (no to_spec), MineRecommendations, validate_mine_grammar, plan_mine_allocation, run_gp_mine
├── opt.rs                              # (~760) [Depth 2] estimate_covariance, solve_kkt, ExposurePreprocessDeclaration, LedoitWolfDeclaration, ClarabelSolverDeclaration, DailyStyleDeclaration, DailyStyleReport, PureStylePortfolioReport
├── portfolio.rs                        # (~390) [Depth 2] blend_sleeves, plan_portfolio_rebalance
├── strat.rs                            # (~720) [Depth 2] StratPreview, StratLgbmResearch, StratLinearResearch (0 legacy, 0 dead #[cfg(test)])
├── warehouse.rs                        # (~920) [Depth 2] verify_artifact_closure, promote_warehouse_closure, sweep_warehouse_blobs (0 raw std::fs)
├── declarative_warehouse.rs            # (~40)  [Depth 2] Facade declaring 4 siblings
├── declarative_warehouse/
│   ├── candidate.rs                    # (~460) FactorWarehouseConfig, re-backed FactorCandidate & FactorReservation, extract_declarative_candidate
│   ├── records.rs                      # (~680) Diagnostic payload converters, DeclarativeFactorRecord, declarative_records_to_record_batch
│   ├── reports.rs                      # (~460) DeclarativeFactorPage, DeclarativeFactorHistory, DeclarativeFactorBatchReport, filter parsers
│   └── client.rs                       # (~520) FactorBoardServer, FactorWarehouse
├── cluster_warehouse.rs                # (~560) [Depth 2] FactorResearchProfile (clean core), DistributedTaskLimits, MiningWaveSpec, MiningWave, ResearchWorkerSession, ResearchWorkerDrainReceipt
├── lab.rs                              # (~950) [Depth 3] PyLab single #[pymethods] delegation block (7 core namespaces + core ops/session/verbs)
├── lab/
│   ├── state.rs                        # (~260) LabSessionState, PyLab struct + Drop, checked_lab, from_env_inner, mask resolvers
│   └── lifecycle.rs                    # (~420) Factory/session/warehouse/ledger helper bodies
├── lab_direct.rs                       # (~660) [Depth 3] Direct from_parquet / from_dataframe / from_data_spec impls (typed param structs)
├── lab_quantiles.rs                    # (~480) [Depth 3] Thin quantile backtest impls (L3 batch TrialLedger + typed param structs)
├── lab_backtest.rs                     # (~35)  [Depth 3] Facade declaring 3 siblings
├── lab_backtest/
│   ├── parse.rs                        # (~280) Execution/fee/cutoff/lot-rounding/lag parsers + BacktestParams/BenchmarkParams structs
│   ├── single.rs                       # (~820) run_closed_loop_opt_dict, run_signal_backtest_dict, run_explicit_weights_dict, backtest_impl
│   └── batch.rs                        # (~350) benchmark_impl, backtest_many_impl (L3 batch TrialLedger)
├── pipeline.rs                         # (~60)  [Depth 3] Facade declaring 8 siblings
├── pipeline/
│   ├── helpers.rs                      # (~330) Shared extraction & symbol-alignment helpers
│   ├── model_specs.rs                  # (~950) LinearSpec, LgbmSpec, OnlineExpertSpec, BlendSpec
│   ├── spec.rs                         # (~640) ExternalFactorEntry, book_spec_to_config, Pipeline
│   ├── results.rs                      # (~750) PipelineRun, PipelineComparison, TruncationAuditReport
│   ├── run.rs                          # (~700) wrap_pipeline_run_outcome, run_pipeline_for_lab, run_pipelines_for_lab
│   ├── audit.rs                        # (~610) audit_truncation_callback_or_universes_for_lab, audit_truncation_for_lab
│   ├── live.rs                         # (~340) LivePrediction, predict_live_for_lab
│   └── pseudo_prod.rs                  # (~760) PseudoProdResult, run_pseudo_prod_for_lab, audit_parity_for_lab
├── ns.rs                               # (~30)  [Depth 4] Rust 2024 facade replacing ns/mod.rs (8 sibling files/dirs)
└── ns/
    ├── cluster.rs                      # (~315) Clean ClusterNS (profile, snapshot, start, stop, create, wave, start_discovery, workers, drain, close_discovery, admit -> dict)
    ├── data.rs                         # (~360) Clean DataNS (panel, attach, string_columns, string_panel; sync retired)
    ├── factor.rs                       # (~360) PyFactorNS single #[pymethods] delegation block (re-exports PyFactorCorrMatrix)
    ├── factor/
    │   ├── corr.rs                     # (~515) FactorCorrMatrix & correlation helpers
    │   ├── eval.rs                     # (~550) eval/eval_raw/eval_many/eval_many_raw/from_matrix/from_polars/postprocess*/corr_matrix bodies
    │   └── warehouse.rs                # (~450) Declarative profile/reserve/test_batch/revise_policy/get/history/aliases/list/export_catalog bodies
    ├── factor_ops.rs                   # (~395) Shared factor eval helpers (typed param structs)
    ├── ml.rs                           # (~950) RemoteHttpBackend & MlNS (using L1 ScratchDirectory::new_in_system_temp)
    ├── opt.rs                          # (~760) Clean OptNS (daily_styles*, pure_style_portfolios, solve_kkt, optimize, backtest)
    ├── strat.rs                        # (~880) OnlineExpertResult & clean StratNS (preview, research_lgbm, research_linear, research_online)
    └── universe.rs                     # (~320) Clean _UniverseHandle (PitUniverseSummary) & UniverseNS (define, from_field, register, stats, members, current)
```

*(Internal acyclic DAG across all `9` split trees: Depth 0 `arrow_bridge, conversions/*, data_env` ← Depth 1 `dataspec/*, reports/*, trial_ledger, opt_spec/*` ← Depth 2 clean domain modules ← Depth 3 `lab/*, lab_direct, lab_quantiles, lab_backtest/*, pipeline/*` ← Depth 4 `ns.rs + ns/*` ← Depth 5 `lib.rs`.)*

### 3.2 Honest Strict-Lint Remediation & 20th / 21 `[strict_lint_ratchet]` Lock

1. **Crate-Root Lint Header (`crates/alfars-py/src/lib.rs`)**:
   ```rust
   #![deny(unsafe_code)]
   #![cfg_attr(
       not(test),
       deny(
           unreachable_pub,
           unused_crate_dependencies,
           clippy::unwrap_used,
           clippy::expect_used,
           clippy::panic,
           clippy::print_stdout,
           clippy::print_stderr,
           clippy::unused_self,
           clippy::allow_attributes_without_reason,
       )
   )]
   ```
   - Enroll `"crates/alfars-py/src/lib.rs"` in `tools/policy.toml [strict_lint_ratchet].crates` (**`20/21`** workspace crates; only L1 `alfars-data` remains for ADR-024).
   - Keep `"crates/alfars-py/src/arrow_bridge.rs"` (`line 91`, already annotated with `#[allow(unsafe_code, reason = "...")]` and `// SAFETY:`) as the sole audited `unsafe` block in `tools/policy.toml [unsafe_audit.allowed_files]`.
2. **Exact Honest Lint Debt Elimination (Zero Blanket Suppressions)**:
   - **`229` `unreachable_pub`**: Narrow every `pub struct` / `pub enum` / `pub fn` inside private submodules to `pub(crate)` (keeping only `lib.rs`'s `pub fn register` public).
   - **`1` `unused_crate_dependencies`**: Resolved by dropping dead `uuid` from `crates/alfars-py/Cargo.toml` (Stage 2).
   - **`11` dead test `.unwrap()` calls**: Deleted with the unreferenced `67`-line `#[cfg(test)]` block in `crates/alfars-py/src/strat.rs:722–788` (Stage 2).
   - **`29` `clippy::unused_self`**: Replace unused `&self` on `#[pymethods]` methods with `_slf: &Bound<'_, Self>` (standard PyO3 receiver accepted cleanly by `clippy::unused_self` with zero `#[allow]`).
   - **`25` Internal Non-PyO3 `#[allow(clippy::too_many_arguments)]` Helpers → Parameter Structs**:
     - Deleted in Stage 2 (`1`): `conversions.rs:265` (`research_bundle_limits_from_py`).
     - Refactored into cohesive internal `pub(crate)` / `pub(super)` parameter structs (`24`):
       1. `lab_backtest/single.rs` (`4`): `run_closed_loop_opt_dict` (`lab_backtest.rs:157`), `run_signal_backtest_dict` (`:317`), `run_explicit_weights_dict` (`:473`), `backtest_impl` (`:712`).
       2. `lab_backtest/batch.rs` (`1`): `benchmark_impl` (`lab_backtest.rs:1195`).
       3. `lab_direct.rs` (`3`): `from_parquet_direct_impl` (`:305`), `from_dataframe_direct_impl` (`:419`), `from_data_spec_direct_impl` (`:552`).
       4. `lab_quantiles.rs` (`2`): `backtest_quantiles_impl` (`:71`), `backtest_quantiles_many_impl` (`:224`).
       5. `ns/data.rs` (`1`): `load_market_panel_py` (`:26`).
       6. `ns/factor_ops.rs` (`3`): `eval_factor_inner` (`:20`), `eval_factors_inner` (`:102`), `factor_from_matrix_raw` (`:273`).
       7. `opt.rs` (`1`): `solve_kkt_py_impl` (`:183`).
       8. `pipeline/{run, audit, live, pseudo_prod}.rs` (`7`): `wrap_pipeline_run_outcome` (`pipeline.rs:3124`), `run_pipelines_for_lab` (`:3372`), `audit_truncation_callback_or_universes_for_lab` (`:3683`), `audit_truncation_for_lab` (`:4029`), `predict_live_for_lab` (`:4368`), `run_pseudo_prod_for_lab` (`:4946`), `audit_parity_for_lab` (`:5152`).
       9. `trial_ledger.rs` (`2`): `build_factor_trial_record` (`:201`), `build_strategy_trial_record` (`:414`).
     - Retain reasoned `#[allow(clippy::too_many_arguments, reason = "...")]` **strictly** on public `#[pymethods]` / `#[pyfunction]` entrypoints whose argument lists are dictated by public Python keyword signatures.

### 3.3 CI Enrollment & Living Docs Closeout

1. **`Makefile` (`test-py`) and `.github/workflows/ci.yml` (`python-surface-and-demo`)**:
   - Remove the `-k "test_three_place_sync or test_stub_member_and_signature_sync"` filter on `tests/test_lib_surface.py` so the **entire cleaned `tests/test_lib_surface.py`** runs in CI and `make test-py`.
   - Enroll all `3` clean offline regression suites:
     - `tests/test_factor_cache.py`
     - `tests/test_factor_postprocess.py`
     - `tests/test_pipeline_regressions.py`
   - Keep `cargo clippy -p alfars-py --lib --no-deps -- -D warnings`, `ruff check`, `tools/check_policy.py`, `make demo`, and `maturin build --release` (emitting a `cp311-abi3` wheel) green on every stage.
2. **Living Docs Closeout (Stage 3 Exit)**:
   - Update `docs/developer/decisions/ADR-023-l4-alfars-py-abi3-and-legacy-exit.md` and `docs/developer/architecture/modules/l4/alfars-py.md` from `Accepted (Phase 0A — Planned)` to `Implemented` with measured final LOC, file counts, `cp311-abi3` wheel verification, and `20/21` ratchet metrics.
   - Update `docs/developer/architecture/modules/README.md`, `docs/developer/decisions/README.md`, `docs/developer/specifications/README.md`, and `AGENTS.md` to record **100% legacy-free Layer 4** and **`20/21` `[strict_lint_ratchet]`**.

---

## 4. Future Extensions (Not Implemented in ADR-023)

- **ADR-024 (Full-Workspace Zero-Legacy Deletion & 21st / 21 `alfars-data` Ratchet)**: Deleting the `4` newly zero-consumer `alfars_lab::legacy::*` subtrees (`strat_legacy`, `opt_portfolio_legacy`, `execution_legacy`, `research_bundle_legacy`), retiring the remaining `alfars-lab`/`alfars-distributed`/`alfars-warehouse`/`L2` legacy subtrees, promoting L1 `alfars-data::legacy::research` (`UniverseLake`, `ShenwanLevel`, `DailyStyleInput`, `MarketTradableState`) into clean L1 `alfars-data` (removing the final `alfars_data::legacy::research` import inside `crates/alfars-lab/src/session/tushare_hooks.rs`), and locking L1 `alfars-data` as the `21st / 21` `[strict_lint_ratchet]` crate.
- **Typed `MiningWaveAdmissionSummary` PyClass**: Returning a plain `dict[str, Any]` from `ClusterNS.admit(wave_id)` keeps the Stage-2 Python surface lean without adding a new single-caller class; if Python callers later require attribute-style access or `.to_polars()` on distributed admission summaries, `MiningWaveAdmissionSummary` can be wrapped directly in `cluster_warehouse.rs`.
- **Windows `cp311-abi3` Release Wheel**: `crates/alfars-py` already compiles cleanly against `abi3-py311`; adding a Windows `x86_64` `cp311-abi3` release wheel job to `.github/workflows/release.yml` is a purely additive CI follow-up once Windows wheel signing/testing is prioritized.
