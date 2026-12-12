# `alfars` Facade & `alfars-server` HTTP Control-Plane Specification

> Layer: **L4 Surfaces (`crates/alfars` · `crates/alfars-server` · 100% Legacy-Free)** · Architecture: [alfars.md](../../architecture/modules/l4/alfars.md), [alfars-server.md](../../architecture/modules/l4/alfars-server.md) · Governing ADR: [ADR-022](../../decisions/ADR-022-l4-facade-server-and-cli-decomposition.md)

This caller-first specification defines the exact public re-export surface, dependency diet, integration-test and benchmark disposition, workspace policy facade-alias guard, modular layout, HTTP route contracts, security/concurrency invariants, error envelopes, and CI verification contracts for **ADR-022 Stage 1** (`crates/alfars` and `crates/alfars-server`).

Companion specification:
- [alfars-cli.md](alfars-cli.md) — ADR-022 Stages 2–3 (`crates/alfars-cli` `lob_experiment` domino deletion, 100% legacy exit, Tushare read/write seam split, balanced Rust 2024 layout, security/raw-FS/HTTP/CLI hardening, 19th strict lint ratchet, and offline CI revival).

---

## 1. `crates/alfars` — Pure-Rust Workspace Facade

`crates/alfars` is a strict L4 leaf crate (zero downstream workspace crates) providing a complete, zero-logic, 100% legacy-free pure-Rust facade over all `17` L0–L3 domain crates.

### 1.1 Exact `crates/alfars/src/lib.rs` Re-Export Surface

#### Crate-Root Lint Header (**17th / 21** 7/7 `[strict_lint_ratchet]`)

```rust
#![forbid(unsafe_code)]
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

#### Public Module & Convenience Exports (`0` Legacy Re-Exports)

| Layer | Exact Re-Export in `crates/alfars/src/lib.rs` | Exported Path(s) | Status vs. Pre-ADR-022 Baseline |
|---|---|---|---|
| **L0a** | `pub use alfars_core as core;` | `alfars::core::{codec, ids, provenance, time}` | **Added** unified `core` namespace |
| **L0a** | `pub use alfars_core::{codec, ids, provenance, time};` | `alfars::{codec, ids, provenance, time}` | **Added `ids`**; preserves existing `alfars::time` callers (`crates/alfars/tests/data_q1_core.rs:4`, `data_q1_engine.rs:13`, `expr_operator_expansion.rs:20`, `t2_weights_pit.rs:10`, `benches/executor_matching.rs:13`, `benches/opt_solve.rs:16`) |
| **L0b** | `pub use alfars_contracts as contracts;` | `alfars::contracts` | **Added** (promoted from dev-dep to prod-dep) |
| **Standalone L0** | `pub use alfars_finmath as finmath;` | `alfars::finmath` | **Added** |
| **L1** | `pub use alfars_data as data;` | `alfars::data` | Retained |
| **L1** | `pub use alfars_persistence as persistence;` | `alfars::persistence` | Retained |
| **L1 (Convenience)** | `pub use persistence::{PersistenceLimits, ResearchLocalPersistenceConfig, ResearchLocalPersistenceStore};` | Root convenience aliases | Retained (clean core L1 types) |
| **L2** | `pub use alfars_expr as expr;` | `alfars::expr` | Retained |
| **L2** | `pub use alfars_risk as risk;` | `alfars::risk` | Retained |
| **L2** | `pub use alfars_strat as strat;` | `alfars::strat` | Retained |
| **L2** | `pub use alfars_book as book;` | `alfars::book` | Retained |
| **L2** | `pub use alfars_portfolio as portfolio;` | `alfars::portfolio` | Retained |
| **L2** | `pub use alfars_executor as executor;` | `alfars::executor` | Retained |
| **L2** | `pub use alfars_diag as diag;` | `alfars::diag` | Retained |
| **L3** | `pub use alfars_audit as audit;` | `alfars::audit` | Retained |
| **L3** | `pub use alfars_warehouse as warehouse;` | `alfars::warehouse` | Retained |
| **L3** | `pub use alfars_mine as mine;` | `alfars::mine` | Retained |
| **L3** | `pub use alfars_lab as lab;` | `alfars::lab` | Retained |
| **L3 (Convenience)** | `pub use lab::ResearchBundleError;` | Root convenience alias | Retained (clean core L3 `lab::error` leaf) |
| **L3** | `pub use alfars_distributed as distributed;` | `alfars::distributed` | Retained |

#### Direct Deletion Manifest in `crates/alfars/src/lib.rs`

| Baseline Location | Deleted Symbols / Modules | Rationale |
|---|---|---|
| `crates/alfars/src/lib.rs:25–34` | All `22` root re-exports from `lab::legacy::research_bundle_legacy::{RESEARCH_BUNDLE_FORMAT, RESEARCH_BUNDLE_FORMAT_VERSION, RESEARCH_BUNDLE_ID_PREFIX, RESEARCH_BUNDLE_MEDIA_TYPE, ResearchBundleArchitecture, ResearchBundleCodeHash, ResearchBundleCodeHashRole, ResearchBundleComposition, ResearchBundleEdge, ResearchBundleEdgeRole, ResearchBundleEdgeTarget, ResearchBundleEndianness, ResearchBundleExecutionTarget, ResearchBundleImportReceipt, ResearchBundleLimits, ResearchBundleManifest, ResearchBundleOperatingSystem, ResearchBundleOwnerCodec, ResearchBundleOwnerDescriptor, ResearchBundleOwnerKind, ResearchBundleProducer, ResearchBundleRoot, ResearchBundleRootRecord}` | **0 external Rust callers** across workspace; forced `alfars` onto `alfars_lab::legacy::research_bundle_legacy` quarantine allowlist. |
| `crates/alfars/src/lib.rs:39–118` | `mod b23_public_surface_tests` | Brittle cross-crate `include_str!("../../../crates/alfars-py/...")` string-grep hack; forced `alfars` onto `4` legacy allowlists (`strat_legacy`, `opt_portfolio_legacy`, `research_bundle_legacy`, `alfars_strat::legacy::factor_warehouse`); superseded by AST-verified `py-alfars/tests/test_lib_surface.py`. |
| `crates/alfars/src/lib.rs:120–170` | `mod b24_public_surface_tests` | Brittle cross-crate `include_str!("../../../crates/alfars-py/...")` string-grep hack; superseded by `py-alfars/tests/test_lib_surface.py`. |

#### Replacement `--lib` Unit Test Contract (`crates/alfars/src/lib.rs`)

Replace `b23`/`b24` with a compact `#[cfg(test)] mod facade_surface_tests` exercising strictly clean pure-Rust facade invariants offline:
1. All `17` L0–L3 modules and `core::{codec, ids, provenance, time}` are reachable through `crate::*` (compile-time & lightweight runtime smoke checks on `crate::core::ids::InstrumentId`, `crate::contracts::market::missing::MissingKind`, `crate::finmath::bsm_price`, `crate::expr::OperatorRegistry::platform()`, `crate::risk`, `crate::strat`, `crate::book`, `crate::portfolio`, `crate::executor`, `crate::diag`, `crate::audit`, `crate::warehouse`, `crate::mine`, `crate::lab`, `crate::distributed`).
2. `crate::time::Date` is identical to `crate::core::time::Date` (type-identity assertion confirming zero type divergence between `alfars::core::*` and `alfars::*`).

### 1.2 Cargo Manifest & Workspace Root Diet (`12 → 2–3` Dev-Deps)

#### `crates/alfars/Cargo.toml`

- **`[dependencies]` (`15 → 17` workspace crates, `0` external prod deps)**:
  - Add `alfars-contracts.workspace = true` (promoted from `[dev-dependencies]`) and `alfars-finmath.workspace = true`.
  - Retain all existing `15` workspace crates (`alfars-audit`, `alfars-book`, `alfars-core`, `alfars-data`, `alfars-diag`, `alfars-distributed`, `alfars-executor`, `alfars-expr`, `alfars-lab`, `alfars-mine`, `alfars-persistence`, `alfars-portfolio`, `alfars-risk`, `alfars-strat`, `alfars-warehouse`).
- **`[features]`**: Retain `gpu = ["alfars-lab/gpu", "alfars-distributed/gpu"]` unchanged.
- **`[dev-dependencies]` (`12 → 2–3`)**:
  - **Retain (`2`)**:
    - `criterion.workspace = true` — consumed by all `6` `benches/*.rs` harnesses.
    - `parquet.workspace = true` — consumed by `crates/alfars/benches/data_slice.rs:8–9`.
  - **Optional (`0–1`)**:
    - `tempfile.workspace = true` — include **only** if `tests/e2e_full_flow.rs` exercises on-disk `AuditEngine::with_wal` / `ResearchLocalPersistenceStore`; omit (keeping `2` dev-deps) if `e2e_full_flow.rs` stays purely in-memory. Under `unused_crate_dependencies` on `lib.rs` (note: Cargo checks dev-deps only when compiling tests/benches, and every retained dev-dep MUST have at least one active test/bench caller).
  - **Drop (`10` entries removed from `[dev-dependencies]`)**:
    - `alfars-contracts` (promoted to `[dependencies]`)
    - `alfars-data = { workspace = true, features = ["test-support"] }` (0 usages)
    - `approx` (0 usages)
    - `flate2` (0 usages)
    - `proptest` (0 usages)
    - `rand` (0 usages)
    - `rand_distr` (0 usages across entire workspace)
    - `num-bigint`, `num-integer`, `num-traits` (used exclusively by obsolete `#[path = "../../alfars-expr/src/..."]` hack in `tests/expr_operator_expansion.rs:28–43`, deleted in §1.3)
- **Workspace root `Cargo.toml`**:
  - Delete `rand_distr = "0.4"` (`Cargo.toml:125`), verified to have `0` remaining consumers across all `21` crates.

### 1.3 Exact Disposition of All `10` Integration Tests & `6` Benchmarks

#### Integration Tests (`crates/alfars/tests/*.rs`)

| # | Test File | Baseline Status (`f1b09cf`) | Target Stage-1 Disposition | Exact Behavioral / Migration Contract |
|---|---|---|---|---|
| **1** | `tests/data_q1_core.rs` (`65` LOC) | Offline, clean core; excluded from CI | **Keep & Enroll in CI** | Unchanged; verifies `1q` checked frequency & `align(..., asof_prev_quarter_v1, 1d)` guardrails via `alfars::{expr, time}`. |
| **2** | `tests/data_q1_engine.rs` (`66` LOC) | Fails compile (`serde_json` undeclared at `:41`); excluded from CI | **Repair & Enroll in CI** | Replace `serde_json::to_value(&spec.name)...` (`:41–46`) with `assert_eq!(spec.name.as_str(), field);` using existing clean `alfars::core::ids::FieldName::as_str()` (`crates/alfars-core/src/ids/field_key.rs:18`). Zero extra dev-deps. |
| **3** | `tests/expr_operator_expansion.rs` (`464` LOC) | Runs in CI, but carries `#[path = "../../alfars-expr/src/..."]` hack (`:22–43`) pulling `num-*` | **Clean & Enroll in CI** | Delete `mod error`, `mod numerics`, and `mod kernels` `#[path]` blocks (`:22–43`) and update doc comment (`:4–14`); retain all `4` public `OperatorRegistry::platform()` & `parse_checked_expression` contract tests verbatim. Internal kernel white-box tests already run in `cargo test -p alfars-expr --lib`. |
| **4** | `tests/strat_public_api.rs` (`37` LOC) | Offline, clean core; excluded from CI | **Keep & Enroll in CI** | Unchanged; verifies `alfars::strat::{LgbmTrainingDecl, NATIVE_LGBM_PACKAGE_VERSION}`. |
| **5** | `tests/t2_weights_pit.rs` (`252` LOC) | Imports `alfars::executor::legacy::serial_matrix::*` (`:3–7`); excluded from CI | **Migrate to Clean Core & Enroll in CI** | Replace legacy import (`:3–7`) with clean core `alfars::executor::{FixedBooksizeAdditive, MatrixCostDecl, NoExecutionReason, RebalanceSchedule, T2SizingMode, TradableState, WeightRowState, cn_ashare_pit_cost, cn_cb_pit_cost, serial_matrix_signed_factor_writeoff_with_schedule_and_skip, serial_matrix_t2_slice}`; replace `OrderExecutionModel { benchmark: CanonicalDailyVwap, sizing: ContinuousSizing }` + `serial_matrix_t2_with_cost_schedule_and_skip(...)` (`:88–109`) with `T2SizingMode::Continuous` + `serial_matrix_t2_slice(...)`. Preserves exact `1e-15` numerical assertions across all `3` PIT fee/schedule tests. Exits `alfars_executor::legacy::serial_matrix`. |
| **6** | `tests/e2e_full_flow.rs` (`271` LOC) | Hard-panics on absent `.data/tick/...`; imports `lab::legacy::task_graph` (`:9`) & unallowlisted `alfars::executor::legacy::research` (`:215–216`) | **Replace with Offline Synthetic Core E2E & Enroll in CI** | Replace completely with a deterministic, clearly labeled **synthetic fixture** pure-Rust L0→L1→L2→L3 E2E test strictly through `alfars::*`: L0 `Date`/`Timestamp`/`contracts`/`finmath` (`bsm_price`) → L1 `PersistenceStore` → L2 `expr::parse_checked_expression` + `risk::estimate_covariance` + `book` QP/heuristic weights + `portfolio::plan_rebalance` + `executor::t1_nav_flat_core` + `diag::compute_backtest_report` → L3 `audit::AuditEngine` + `lab::AlfarsLab` (`watchdog`/`gate`/`deploy`/`rollback`/`incident`), asserting bit-exact double-run determinism. Zero legacy imports, zero local disk fixture requirements. |
| **7** | `tests/e2e_paper_dual_control.rs` (`119` LOC) | Hard-panics on absent `.data/tick/...`; consumes `alfars_expr::legacy::registry` & `alfars_lab::legacy::execution_legacy` | **Delete** | Zero CI value; legacy research-package exchange is quarantined and dual-control invariants are already tested offline inside `alfars-lab` and `alfars-audit`. |
| **8** | `tests/data_q1_dataset.rs` (`718` LOC) | Hard-panics on absent local Q1 config/parquet; uses undeclared `serde_json` | **Delete** | Cannot run offline; Q1 catalog and frequency alignment contracts are verified offline by `data_q1_core.rs`, `data_q1_engine.rs`, and `alfars-data` tests. |
| **9** | `tests/account_backtest_vectorbt.rs` (`32` LOC) | Shells out to local VectorBT pytest environment; excluded from CI | **Keep & Gate with `#[ignore]`** | Annotate `#[ignore = "requires local real market data and VectorBT Python environment"]` so `cargo test -p alfars --test '*'` compiles and runs offline cleanly while preserving manual `--ignored` invocation. |
| **10** | `tests/factor_backtest_vectorbt.rs` (`34` LOC) | Shells out to local VectorBT pytest environment; excluded from CI | **Keep & Gate with `#[ignore]`** | Annotate `#[ignore = "requires local real market data and VectorBT Python environment"]`. |

#### Benchmarks (`crates/alfars/benches/*.rs` — All `6` Retained Clean)

| # | Benchmark | Imports / Dependencies | Offline Behavior & CI Gate |
|---|---|---|---|
| **1** | `benches/expr_eval.rs` (`61` LOC) | `alfars::expr`, `criterion` | Deterministic `8` public formulas (optional `ALFARS_BENCH_DATA`); `cargo check -p alfars --benches` |
| **2** | `benches/data_slice.rs` (`71` LOC) | `criterion`, `parquet` | Deterministic `10_000` synthetic ticks (optional `ALFARS_BENCH_DATA`); `cargo check -p alfars --benches` |
| **3** | `benches/opt_solve.rs` (`384` LOC) | `alfars::{book, time}`, `criterion` | Zero I/O, zero legacy; `7` Criterion solver benchmarks; `cargo check -p alfars --benches` |
| **4** | `benches/executor_matching.rs` (`544` LOC) | `alfars::{executor, time}`, `criterion` | Zero I/O, zero legacy; `4` matching/settlement benchmarks; `cargo check -p alfars --benches` |
| **5** | `benches/executor_matrix_screen.rs` (`699` LOC) | `alfars::executor`, `criterion` | Zero I/O, zero legacy; `t1_nav_flat_core`; `cargo check -p alfars --benches` |
| **6** | `benches/executor_matrix_screen_gpu.rs` (`253` LOC) | `alfars::executor::gpu_t1`, `criterion` | `required-features = ["gpu"]`; zero legacy |

### 1.4 `tools/check_policy.py` Facade-Alias Quarantine Guard Extension

Baseline `scan_legacy_quarantine` (`tools/check_policy.py:144–240`) compiles `ext_rx` strictly from the raw crate prefix (e.g., `alfars_executor::legacy::research`). Consequently, `crates/alfars/tests/e2e_full_flow.rs:215–216` bypassed `alfars_executor::legacy::research = ["alfars-lab"]` by importing `alfars::executor::legacy::research::ResearchConfig` through the `alfars` facade alias.

#### Required `scan_legacy_quarantine` Specification

For every rule `prefix -> allowed_crates` in `[architecture.legacy_quarantine]` where `"::" in prefix` and `parts[0]` starts with `"alfars_"` (let `facade_mod = parts[0].removeprefix("alfars_")`, e.g. `alfars_executor` → `executor`, `alfars_contracts` → `contracts`, `alfars_lab` → `lab`):

1. **Derive two additional compiled patterns alongside `(ext_rx, int_rx)`**:
   - **`facade_ext_rx`** (checked on **every** crate where `crate_name not in allowed_set`, including `crates/alfars/src/**`, `crates/alfars/tests/**`, `crates/alfars/benches/**`, and any other crate):
     - If `len(parts) == 2` (`alfars_<subcrate>::<leaf>`, e.g., `alfars_contracts::legacy`):
       - `\balfars::{facade_mod}::{leaf}\b`
       - `\balfars::{facade_mod}::\{{[^}}]*\b{leaf}\b`
       - `\balfars::{facade_mod}::\*`
     - If `len(parts) >= 3` (`alfars_<subcrate>::<int_root>::<leaf>`, e.g., `alfars_executor::legacy::research`):
       - `\balfars::{facade_mod}::{subpath_rs}\b`
       - `\balfars::{facade_mod}::{int_root}::\{{[^}}]*\b{leaf}\b`
       - `\balfars::{facade_mod}::{int_root}::\*`
       - `\balfars::{facade_mod}::{int_root}\s*(?:;|as\b)`
   - **`facade_self_rx`** (checked when `crate_name == "alfars"` and `"alfars" not in allowed_set`, covering `crate::`, `self::`, `super::` and bare re-export aliases inside `crates/alfars/src/**`):
     - Same patterns with `(?:crate|self|super)::{facade_mod}::...` plus, specifically in `crates/alfars/src/lib.rs`, bare `\b{facade_mod}::{top_mod}\b` (blocking `pub use lab::legacy::...;` even without a `crate::` prefix!).
2. **Comment Stripping & Reporting**:
   - Continue stripping `//` line comments before matching (`line.split("//", 1)[0]`).
   - Emit the same actionable diagnostic format:
     `{rel}:{lineno}: quarantined legacy import `{prefix}` disallowed in `{crate_name}` via facade alias (allowed: {sorted(allowed_set)})`.
3. **Regression Tests (`py-alfars/tests/test_policy_guard.py`)**:
   - Add `test_legacy_quarantine_blocks_alfars_facade_aliases(tmp_path)` asserting that `scan_legacy_quarantine` flags:
     1. `use alfars::executor::legacy::research::ResearchConfig;` in `crates/alfars/tests/x.rs` (when `alfars` is not in allowlist).
     2. `use alfars::executor::legacy::{research};` and `use alfars::executor::legacy::*;` in any non-allowlisted crate.
     3. `pub use lab::legacy::research_bundle_legacy::Foo;` and `use crate::lab::legacy::research_bundle_legacy::Foo;` in `crates/alfars/src/lib.rs`.
     4. `use alfars::contracts::legacy::Bar;` (2-segment rule) in a non-allowlisted crate.
     5. Clean `use alfars::executor::T1Nav;` and `use alfars::lab::AlfarsLab;` pass with `0` findings.

### 1.5 `alfars` Legacy Exit (`9 → 0`) & Policy/CI Enrollment

1. **Remove `"alfars"` from all `9` allowlists in `tools/policy.toml [architecture.legacy_quarantine]`**:
   - `alfars_expr::legacy::registry`, `alfars_strat::legacy::factor_warehouse`, `alfars_book::legacy::neutral_qp` (stale), `alfars_executor::legacy::serial_matrix`, `alfars_lab::legacy::task_graph`, `alfars_lab::legacy::strat_legacy`, `alfars_lab::legacy::opt_portfolio_legacy`, `alfars_lab::legacy::execution_legacy`, `alfars_lab::legacy::research_bundle_legacy`.
2. **Lock `crates/alfars/src/lib.rs` as 17th / 21** in `tools/policy.toml [strict_lint_ratchet].crates`.
3. **CI & `Makefile` Enrollment**:
   - Add `-p alfars` to the `--lib` test command in `.github/workflows/ci.yml:47` (already present in `Makefile:42`).
   - Replace `cargo test -p alfars --test expr_operator_expansion` (`Makefile:44`, `.github/workflows/ci.yml:49`) with `cargo test -p alfars --test '*'` (running all `6` offline integration suites; `2` VectorBT wrappers compile and skip cleanly via `#[ignore]`).

---

## 2. `crates/alfars-server` — Hardened Axum HTTP Operational Control Plane

`crates/alfars-server` is a strict L4 binary crate (exclusively owning `axum` under `tools/policy.toml [architecture.heavy_deps]`) projecting **clean core L3 operational, read-only warehouse, and audit-WAL verification workflows** with zero legacy imports (`2 → 0` allowlists).

### 2.1 Balanced Acyclic 5-File Rust 2024 Module Layout

`0` single-file subdirectories, `0` `mod.rs`, `0` internal cycles, max production file `≤ 500` LOC:

| File | Depth | Crate-Internal Deps | Responsibility |
|---|---|---|---|
| `crates/alfars-server/src/config.rs` | `0` (Leaf) | *(none)* | Env var parsing, strict `IpAddr` validation, loopback default, mandatory non-loopback `SecretBytes` token, optional warehouse & WAL path config, hard operational limits, custom redacted `Debug`. |
| `crates/alfars-server/src/error.rs` | `0` (Leaf) | *(none)* | `ApiError` (`IntoResponse`), sanitized JSON `{ "code", "message" }`, `LabError::IdempotencyConflict` → `409 Conflict`, `DeclarativeWarehouseError` / `AuditError` / `JsonError` mapping, zero `Debug` or filesystem path leaks on `500`. |
| `crates/alfars-server/src/middleware.rs` | `1` | `{config, error}` | `SecurityState`, security response headers (`nosniff`, `no-store`, `DENY`), `Semaphore(64)` admission cap, per-request timeout, RFC 9112 `Host` DNS-rebinding guard, constant-time `SecretBytes` Bearer auth, `BoundedJson<T>` extractor over L0a `deserialize_json_bounded`. |
| `crates/alfars-server/src/routes.rs` | `1` | `{config, error}` | `AppState` (`Arc<Mutex<AlfarsLab>>`, optional `Arc<DeclarativeFactorWarehouse>`, `audit_wal_configured: bool`), `build_router`, `spawn_blocking`-isolated handlers for all active routes, explicit stable enum string codecs (zero `format!("{:?}")`). |
| `crates/alfars-server/src/main.rs` | `2` (Root) | `{config, error, middleware, routes}` | `#![forbid(unsafe_code)]` + 7/7 `[strict_lint_ratchet]` (**18th / 21**), `tracing_subscriber` init, `AppState` construction (`AuditEngine::with_wal` when configured), `TcpListener::bind`, `axum::serve(...).with_graceful_shutdown(...)`, and full loopback HTTP integration test suite. |

**Peer isolation**: `config.rs ⊥ error.rs` and `middleware.rs ⊥ routes.rs`.

#### Crate-Root Lint Header (`crates/alfars-server/src/main.rs`, **18th / 21**)

```rust
#![forbid(unsafe_code)]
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

*(Note: all crate-internal items in `config.rs`, `error.rs`, `middleware.rs`, and `routes.rs` use `pub(crate)` visibility so `unreachable_pub` passes cleanly on the binary crate with zero `#[allow]`.)*

### 2.2 Manifest Diet & Policy Cleanup (`10/0 → 11/1`)

- **`crates/alfars-server/Cargo.toml`**:
  - **`[dependencies]` (`11`)**: Add `tracing-subscriber.workspace = true` (already in workspace `Cargo.toml:68` with `features = ["env-filter", "time"]`); retain `alfars-audit`, `alfars-contracts`, `alfars-core`, `alfars-lab`, `alfars-persistence`, `axum`, `serde`, `serde_json`, `tokio`, `tracing`.
    - Note: `DeclarativeFactorWarehouse` and `DeclarativeWarehouseError` are already `pub use`d from `alfars_lab::governance::declarative_warehouse` (`crates/alfars-lab/src/governance/declarative_warehouse.rs:18–20`), so zero extra workspace crate dependency (`alfars-warehouse`) and **zero new `pub` symbols in L0–L3** are required!
  - **`[dev-dependencies]` (`1`)**: Add `tempfile.workspace = true` (consumed by warehouse and audit-WAL HTTP integration tests in `main.rs`).
- **`tools/policy.toml`**:
  - Delete stale `tower-http = ["alfars-server"]` from `[architecture.heavy_deps]` (`tools/policy.toml:44`).
  - Remove `"alfars-server"` from `alfars_lab::legacy::task_graph` and `alfars_lab::legacy::execution_legacy` (`2 → 0` allowlists).
  - Lock `crates/alfars-server/src/main.rs` as **18th / 21** in `[strict_lint_ratchet].crates`.

### 2.3 Configuration & Network Binding Contract (`config.rs`)

#### Hard Operational Constants

| Constant | Value | Enforcement Point |
|---|---|---|
| `DEFAULT_BIND_IP` | `IpAddr::V4(Ipv4Addr::LOCALHOST)` (`127.0.0.1`) | Default when `ALFARS_HOST` unset |
| `DEFAULT_PORT` | `8000_u16` | Default when `ALFARS_PORT` unset |
| `MAX_BODY_BYTES` | `64 * 1024` (`65_536`) | `DefaultBodyLimit::max(MAX_BODY_BYTES)` + `JsonLimits::max_input_bytes` |
| `MAX_JSON_DEPTH` | `32` | `JsonLimits::max_depth` passed to L0a `deserialize_json_bounded` |
| `MAX_CONCURRENT_REQUESTS` | `64` | `tokio::sync::Semaphore::new(64)` |
| `REQUEST_TIMEOUT` | `Duration::from_secs(30)` | `tokio::time::timeout` around downstream service |
| `MAX_TOKEN_BYTES` | `256` | Startup validation of `ALFARS_SERVER_TOKEN` |
| `DEFAULT_TELEMETRY_LIMIT` / `MAX_TELEMETRY_LIMIT` | `100` / `1_000` | `GET /api/telemetry?limit=...` |
| `DEFAULT_WAREHOUSE_LIMIT` / `MAX_WAREHOUSE_LIMIT` | `50` / `200` | `GET /api/warehouse/factors?limit=...` |

#### Environment Variables & Fail-Closed Startup Rules

| Env Var | Grammar / Validation | Failure Behavior |
|---|---|---|
| `ALFARS_HOST` | Optional; trimmed, optional single outer `[`..`]` stripped for IPv6, parsed strictly as `std::net::IpAddr`. Default: `127.0.0.1`. | Rejects empty strings, DNS hostnames, embedded ports, or invalid literals before socket bind. |
| `ALFARS_PORT` | Optional; trimmed, parsed strictly as `u16`. Default: `8000`. | Rejects non-integer / out-of-range ports before bind. |
| `ALFARS_SERVER_TOKEN` | Optional on loopback (`ip.is_loopback()`); **MANDATORY** whenever `!ip.is_loopback()`. When present (even on loopback), must be `1..=256` printable non-space ASCII bytes (`0x21..=0x7e`; rejects whitespace, control bytes, NUL, non-ASCII). Moved immediately into L1 `alfars_persistence::fs::credential::SecretBytes::from_bytes(...)`. | Non-loopback bind without a valid token **fails closed at startup** (`ConfigError::NonLoopbackRequiresToken`) before binding any TCP listener. `ServerConfig` implements custom `Debug` printing `auth_token: Some("SecretBytes([REDACTED])")` or `None`. |
| `ALFARS_WAREHOUSE_ROOT` & `ALFARS_WAREHOUSE_ASSET_CLASS` | Optional pair enabling read-only `DeclarativeFactorWarehouse::open_readonly(root, asset_class)`. | Setting only one of the pair fails closed at startup (`ConfigError::IncompleteWarehouseConfig`). Invalid/missing warehouse path fails closed at startup via `open_readonly`. |
| `ALFARS_AUDIT_WAL_PATH` | Optional path enabling durable WAL-backed `AuditEngine::with_wal(&clock, SignerHandle::new(), AuditWalConfig::for_path(path, WalOpenMode::ReadWriteRecoverTail))`. | Empty string or corrupt/unreadable WAL fails closed at startup. Never accepted from HTTP request payloads. |

### 2.4 Security, Concurrency & Lifecycle Middleware (`middleware.rs`, `error.rs`, `main.rs`)

#### Middleware Execution Order (Outer → Inner)

1. **Defensive Security Response Headers (Outermost — Applied to Every Response, Including `4xx`/`5xx`)**:
   - `X-Content-Type-Options: nosniff`
   - `Cache-Control: no-store`
   - `X-Frame-Options: DENY`
2. **Bounded Concurrency Gate (`Semaphore(64)`)**:
   - Calls `state.concurrency.clone().try_acquire_owned()`.
   - On `Err(_)`: immediately returns `503 Service Unavailable` with JSON `{ "code": "server_busy", "message": "server concurrency limit reached" }` without queueing unbounded tasks.
   - Permit is held across the request lifetime and dropped automatically on completion, timeout, or client disconnect.
3. **Per-Request Timeout (`30s`)**:
   - Wraps `next.run(req)` in `tokio::time::timeout(state.request_timeout, ...)`.
   - On timeout expiration: returns `504 Gateway Timeout` with JSON `{ "code": "request_timeout", "message": "request exceeded server timeout" }`.
4. **RFC 9112 `Host` Header DNS-Rebinding Guard (All Routes Including `/health`)**:
   - Requires **exactly one** `Host` header (missing or duplicate `Host` → `400 Bad Request`, code `"invalid_host_header"`).
   - Header bytes must be valid printable ASCII with no whitespace or control bytes.
   - Splits `host` and optional `:port` respecting IPv6 bracket grammar (`[::1]:8000` or `[::1]`):
     - If `:port` is present, it MUST parse as `u16` and equal `bound_addr.port()` (when `bound_addr.port() != 0`; when tests bind ephemeral port `0`, the actual `listener.local_addr()?.port()` is stored in `SecurityState` before serving!).
     - Allowed hostnames:
       - If `bound_addr.ip().is_loopback()` (`127.0.0.1` or `::1`): matches exact bound IP literal (`127.0.0.1` / `::1`) **or** case-insensitive `localhost` (rejecting all arbitrary domains such as `evil.example` or `127.0.0.1.nip.io`).
       - If `!bound_addr.ip().is_loopback()`:
         - If `bound_addr.ip().is_unspecified()` (`0.0.0.0` / `::`): accepts any valid IP literal (IPv4/IPv6) or `localhost` matching the bound port, rejecting arbitrary third-party DNS domains unless explicitly allowed via optional `ALFARS_ALLOWED_HOSTS` (comma-separated lowercase hostnames, empty by default).
         - Otherwise (specific non-loopback IP): matches exact bound IP literal (or optional `ALFARS_ALLOWED_HOSTS`).
   - Mismatched host or port fails closed with **`403 Forbidden`** (`{ "code": "forbidden_host", "message": "request Host header is not permitted" }`).
5. **Constant-Time L1 `SecretBytes` Bearer Authentication**:
   - Applies to all `/api/*` routes whenever `auth_token: Option<SecretBytes>` is `Some(expected)`.
   - `/health` is exempt from Bearer auth so container/local liveness probes work without embedding credentials, while still enforcing `Host`, `Semaphore`, timeout, and security headers.
   - Extracts `Authorization` header (must be single header, valid ASCII, starts with exact prefix `"Bearer "`, token portion strictly `0x21..=0x7e`).
   - Compares token bytes against `expected.as_slice()` using a **branchless constant-time comparison** (folded length difference + full-slice byte XOR accumulation, never short-circuiting on first mismatch and never allocating a persistent heap `String` for the candidate secret — copying into a temporary `SecretBytes` or comparing directly on `&[u8]`):
     ```rust
     fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
         let mut diff = a.len() ^ b.len();
         let max_len = a.len().max(b.len());
         for i in 0..max_len {
             let ba = a.get(i).copied().unwrap_or(0);
             let bb = b.get(i).copied().unwrap_or(0);
             diff |= usize::from(ba ^ bb);
         }
         diff == 0
     }
     ```
   - On missing/malformed/mismatched credentials: returns **`401 Unauthorized`** with header `WWW-Authenticate: Bearer` and JSON `{ "code": "unauthorized", "message": "valid bearer token required" }`.
6. **Bounded Body & L0a Bounded JSON Decoding (`DefaultBodyLimit::max(64 KiB)` + `BoundedJson<T>`)**:
   - Router installs `.layer(axum::extract::DefaultBodyLimit::max(MAX_BODY_BYTES))`.
   - Every `POST` handler taking a JSON payload uses custom extractor `BoundedJson<T>` (implementing `axum::extract::FromRequest`):
     1. Rejects requests whose `Content-Type` is absent or not `application/json` (ignoring optional `; charset=utf-8` parameters) with `415 Unsupported Media Type` (`code: "unsupported_media_type"`).
     2. Reads raw `axum::body::Bytes` (converting Axum length-limit rejection → `413 Payload Too Large`, `code: "payload_too_large"`).
     3. Decodes via L0a `alfars_core::codec::json::deserialize_json_bounded::<T>(&bytes, JsonLimits { max_input_bytes: MAX_BODY_BYTES, max_depth: MAX_JSON_DEPTH })`:
        - `JsonError::InputTooLarge { .. }` → `413 Payload Too Large` (`code: "payload_too_large"`)
        - `JsonError::MaxDepthExceeded { .. }` → `400 Bad Request` (`code: "json_depth_exceeded"`)
        - `JsonError::DuplicateKey { .. }` → `400 Bad Request` (`code: "duplicate_json_key"`)
        - `JsonError::InvalidJson(_)` → `400 Bad Request` (`code: "invalid_json"`, generic sanitized message without exposing serde internals)
7. **Blocking Isolation (`tokio::task::spawn_blocking`)**:
   - **Zero** `std::sync::Mutex::lock()` calls on Tokio async worker threads.
   - Helper `run_blocking<T, F>(f: F) -> Result<T, ApiError>` executes synchronous `AlfarsLab` mutex acquisitions, `DeclarativeFactorWarehouse` file-stamp reloads/queries, and `AuditEngine::verify_wal_chain()` disk verification strictly inside `tokio::task::spawn_blocking`, mapping `JoinError` to sanitized `500 Internal Server Error` (logged server-side via `tracing::error!`).
8. **Structured Logging & Graceful Shutdown (`main.rs`)**:
   - Initialize `tracing_subscriber::fmt().with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"))).init()` before binding the TCP listener.
   - Serve via `axum::serve(listener, app).with_graceful_shutdown(shutdown_signal()).await`, where `shutdown_signal()` awaits `tokio::signal::ctrl_c()` and (on `#[cfg(unix)]`) `tokio::signal::unix::signal(SignalKind::terminate())`, draining in-flight requests cleanly before exit.

### 2.5 Exact HTTP Route Table & JSON Contracts (`routes.rs`)

#### Active Core Routes (`11` Endpoints — `0` Legacy Imports)

| Method | Path | Auth | Request Input | Success Status & Exact JSON Shape |
|---|---|---|---|---|
| `GET` | `/health` | Exempt *(Host/Sem/Headers enforced)* | *(none)* | `200 OK`: `{ "status": "ok", "module": "lab", "version": "<CARGO_PKG_VERSION>", "warehouse_configured": bool, "audit_wal_configured": bool }` |
| `GET` | `/api/watchdog` | Bearer *(if configured)* | *(none)* | `200 OK`: `{ "self_ok": bool, "checks": [{ "name": str, "status": "pass"\|"warn"\|"fail", "detail": str }], "at": u64 }` |
| `GET` | `/api/telemetry` | Bearer *(if configured)* | Query `?limit=<usize>` (`1..=1000`, default `100`; `0` or `> 1000` → `400`) | `200 OK`: `{ "events": [{ "at": u64, "kind": "latency"\|"throughput"\|"error_rate"\|"queue_depth"\|"resource", "module": str, "metric": str, "value": f64 }], "limit": usize, "total_available": usize, "truncated": bool }`. Slices the **most recent `limit`** events from `lab.telemetry(clock_now)` (no `Timestamp::from_micros(u64::MAX)`). |
| `POST` | `/api/gate` | Bearer *(if configured)* | `BoundedJson<{ kind: str, inputs: [str] }>` (`#[serde(deny_unknown_fields)]`) | `200 OK`: `{ "verdict": "pass"\|"block"\|"warn", "verdict_detail": str\|null, "checks": [{ "name": str, "status": "pass"\|"warn"\|"fail", "detail": str }], "at": u64 }`. `kind` accepts `"SubmitGate"`, `"PreFlight"`, `"ChannelSmoke"`, `"ParamConsistency"`, `"CapacityMatch"`, `"PreMarketSummary"`; unknown → `400`. |
| `POST` | `/api/deploy` | Bearer *(if configured)* | `BoundedJson<{ release_id, version, config_version, target, shadow, window_start, window_end }>` (`#[serde(deny_unknown_fields)]`; non-empty strings, valid UTC `DateRange` with `start <= end`) | `200 OK`: `{ "release_id": str, "version": str, "config_version": str, "audit_id": u64 }` |
| `POST` | `/api/rollback` | Bearer *(if configured)* | `BoundedJson<{ release_id: str }>` (`#[serde(deny_unknown_fields)]`, non-empty) | `200 OK`: `{ "release_id": str, "version": str, "config_version": str, "audit_id": u64 }` (`404` if release unknown) |
| `POST` | `/api/incident` | Bearer *(if configured)* | `BoundedJson<{ protocol_id, trigger, disposition, steps }>` (`#[serde(deny_unknown_fields)]`; `disposition` ∈ `{"StopNewOrders", "CancelInFlight", "Degrade", "Continue"}`) | `200 OK`: `{ "archive_id": u64 }` |
| `GET` | `/api/warehouse/summary` | Bearer *(if configured)* | *(none)* | When configured: `200 OK` serializing `DeclarativeWarehouseSummary` from `warehouse.summary()`. When unconfigured: `503 Service Unavailable` (`code: "warehouse_not_configured"`). |
| `GET` | `/api/warehouse/factors` | Bearer *(if configured)* | Query `?status=any&freshness=any&family_id=&role=&pillar=&search=&after=&limit=50` (`limit` ∈ `1..=200`, default `50`; `role` parsed via `FactorRole::parse`) | When configured: `200 OK` serializing `DeclarativeFactorPage` from `warehouse.list_filtered(...)`. When unconfigured: `503` (`code: "warehouse_not_configured"`). |
| `GET` | `/api/warehouse/factors/:name` | Bearer *(if configured)* | Path param `:name` (non-empty `release_id`, `<= 256` bytes) | When configured: `200 OK` serializing `DeclarativeFactorRecord` from `warehouse.get(&name)` (`404` on `NotFound`). When unconfigured: `503`. |
| `POST` | `/api/audit/verify` | Bearer *(if configured)* | Empty body or `{}` (rejects unknown fields / arbitrary paths!) | Runs `lab.audit_engine().verify_wal_chain()` inside `spawn_blocking`. When WAL configured & intact: `200 OK` `{ "configured": true, "ok": true, "valid_frames": u64, "valid_bytes": u64, "last_seq": u64\|null, "head_hash": "<64-hex>", "truncated_tail_bytes": u64 }`. When WAL not configured: `200 OK` `{ "configured": false, "ok": true, "valid_frames": 0, "valid_bytes": 0, "last_seq": null, "head_hash": null, "truncated_tail_bytes": 0 }`. When WAL tamper/corruption detected: `409 Conflict` (`code: "audit_wal_integrity_error"`, sanitized message; full detail logged server-side). |

#### Retired Legacy Routes (`6` Endpoints — Permanently Removed → `404 Not Found`)

| Retired Route | Former Legacy Dependency | Disposition |
|---|---|---|
| `POST /api/submit` | `alfars_lab::legacy::task_graph` | **Deleted** (was permanently broken `400 GateBlocked` on sentinel storage) |
| `POST /api/cancel` | `alfars_lab::legacy::task_graph` | **Deleted** |
| `POST /api/rerun` | `alfars_lab::legacy::task_graph` | **Deleted** |
| `POST /api/publish` | `alfars_lab::legacy::execution_legacy` | **Deleted** |
| `POST /api/approve` | `alfars_lab::legacy::execution_legacy` | **Deleted** |
| `POST /api/pull` | `alfars_lab::legacy::execution_legacy` | **Deleted** |

#### Explicit Stable Enum String Codecs (Zero `format!("{:?}")`)

| Domain Enum | Stable Wire Strings |
|---|---|
| `CheckStatus` | `Pass -> "pass"`, `Warn -> "warn"`, `Fail -> "fail"` |
| `TelemetryKind` | `Latency -> "latency"`, `Throughput -> "throughput"`, `ErrorRate -> "error_rate"`, `QueueDepth -> "queue_depth"`, `Resource -> "resource"` |
| `GateVerdict` | `Pass -> ("pass", None)`, `Block { reason } -> ("block", Some(reason))`, `Warn { message } -> ("warn", Some(message))` |

### 2.6 Sanitized Error Envelope & Status Code Truth Table (`error.rs`)

Every error response MUST have `Content-Type: application/json` and exact body `{ "code": "<snake_case>", "message": "<sanitized>" }`. **Never** expose `Debug` formatting, OS filesystem paths, lock-poison messages, or internal Rust error chains in `500` responses (log full details server-side via `tracing::error!` only).

| Source Error | HTTP Status | Wire `code` | Client `message` Rule |
|---|---|---|---|
| `LabError::GateBlocked { .. }` | `400 Bad Request` | `"gate_blocked"` | Safe business reason |
| `LabError::Lookahead { .. }` | `400 Bad Request` | `"lookahead_violation"` | Safe business detail |
| `LabError::Universe { .. }` | `400 Bad Request` | `"invalid_universe"` | Safe business detail |
| `LabError::UnsupportedFormat { .. }` | `400 Bad Request` | `"unsupported_format"` | Safe format error |
| `LabError::TaskNotFound` | `404 Not Found` | `"not_found"` | `"requested resource not found"` |
| `LabError::IdempotencyConflict { .. }` | **`409 Conflict`** | `"idempotency_conflict"` | `"idempotency conflict"` *(fixes baseline `400` bug)* |
| `LabError::ResourceLimit { .. }` | `429 Too Many Requests` | `"resource_limit"` | `"resource limit exceeded"` |
| Any other `LabError` (`Internal`, `RecoveryRequired`, etc.) | `500 Internal Server Error` | `"internal_error"` | `"internal server error"` *(logged server-side only)* |
| `DeclarativeWarehouseError::InvalidInput(_)` / `Lookahead(_)` | `400 Bad Request` | `"invalid_warehouse_query"` | Sanitized query validation message |
| `DeclarativeWarehouseError::NotFound(_)` | `404 Not Found` | `"factor_not_found"` | `"factor not found"` |
| `DeclarativeWarehouseError::ReadOnlyViolation(_)` | `403 Forbidden` | `"warehouse_read_only"` | `"warehouse is read-only"` |
| `DeclarativeWarehouseError::Storage(_)` | `500 Internal Server Error` | `"warehouse_storage_error"` | `"warehouse storage unavailable"` *(logged server-side only)* |
| `AuditError` from `verify_wal_chain()` | `409 Conflict` (tamper/corruption) or `500` (internal) | `"audit_wal_integrity_error"` / `"internal_error"` | Sanitized static message *(logged server-side only)* |
| Lock poisoned / `spawn_blocking` `JoinError` | `500 Internal Server Error` | `"internal_error"` | `"internal server error"` |

### 2.7 CI Test Suite Contract (`cargo test -p alfars-server`)

Enroll `cargo test -p alfars-server` in both `Makefile` (`test-rust`) and `.github/workflows/ci.yml`. Required deterministic offline unit & loopback HTTP integration tests:
1. **Startup config & auth fail-closed**: `ALFARS_HOST=0.0.0.0` without `ALFARS_SERVER_TOKEN` fails closed; `ALFARS_HOST=not-an-ip` fails closed; `ALFARS_HOST=[::1]` parses cleanly; `Debug` output of `ServerConfig` never contains the token string; invalid token control bytes rejected.
2. **RFC 9112 `Host` DNS-rebinding guard**: requests with `Host: evil.example:8000`, wrong port `Host: 127.0.0.1:9999`, or missing `Host` are rejected (`403` / `400`); valid `Host: 127.0.0.1:<port>` and `Host: localhost:<port>` succeed.
3. **Constant-time Bearer auth**: when token is configured, `/api/watchdog` without header or with wrong token returns `401` + `WWW-Authenticate: Bearer`; correct token returns `200`; `/health` remains accessible without token.
4. **Bounded body & L0a bounded JSON**: body `> 64 KiB` returns `413`; duplicate JSON keys (`{"release_id":"a","release_id":"b"}`) return `400` (`duplicate_json_key`); nesting depth `> 32` returns `400` (`json_depth_exceeded`); non-JSON `Content-Type` returns `415`.
5. **Concurrency saturation (`Semaphore`) & security headers**: exhausting permits returns `503` (`server_busy`); every response (`200`, `400`, `401`, `403`, `404`, `409`, `500`, `503`) carries `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, and `X-Frame-Options: DENY`.
6. **Sanitized errors & `409 Conflict`**: `LabError::IdempotencyConflict` maps to `409 Conflict`; `LabError::Internal("secret /tmp/path")` returns `500` whose JSON body contains `"internal_error"` and does **not** contain `"/tmp/path"`.
7. **Core operational routes & bounded telemetry**: `/api/watchdog`, `/api/gate`, `/api/deploy` → `/api/rollback`, `/api/incident`, and `/api/telemetry?limit=2` (verifying `events.len() <= 2`, `truncated`, and `?limit=0` / `?limit=1001` → `400`).
8. **Retired routes return `404`**: `POST /api/{submit, cancel, rerun, publish, approve, pull}` all return `404 Not Found`.
9. **Read-only warehouse routes**: unconfigured returns `503`; configured over a temporary `DeclarativeFactorWarehouse` fixture serves `200` for `/api/warehouse/summary`, `/api/warehouse/factors?limit=10`, `/api/warehouse/factors/:name`, and `404` for unknown factor.
10. **Audit WAL verification route**: configured over a temporary WAL file records `deploy`/`incident` events and returns `200` with `configured: true, ok: true, valid_frames >= 1` on `POST /api/audit/verify`; corrupting a WAL byte causes `POST /api/audit/verify` to fail closed with `409 Conflict` (`audit_wal_integrity_error`).

---

## 3. Caller-First Cross-Crate `pub` Symbol Audit (Stage 1)

| Crate | Newly Proposed `pub` Symbols | External Production Callers | Notes |
|---|---|---|---|
| `alfars-core`, `alfars-contracts`, `alfars-finmath`, `alfars-data`, `alfars-persistence`, L2, L3 | **`0`** | — | Every needed lower-layer API already exists (`FieldName::as_str`, `deserialize_json_bounded`, `SecretBytes`, `DeclarativeFactorWarehouse` + `DeclarativeWarehouseError`, `AuditEngine::{with_wal, verify_wal_chain}`, clean `alfars_executor::nav_account::serial_matrix_t2_slice`). |
| `alfars` (`L4` facade) | `core`, `ids`, `contracts`, `finmath` re-exports | Pure-Rust facade consumers (`crates/alfars/tests/*`, `crates/alfars/benches/*`, external Rust callers) | Completes all `17/17` L0–L3 crates; deletes `22` zero-caller `research_bundle_legacy` root re-exports. |
| `alfars-server` (`L4` binary) | **`0`** (`pub(crate)` only) | — | Binary-only crate; `unreachable_pub` enforced at crate root. |

---

## 4. Future Extensions (Not Implemented in ADR-022 Stage 1)

- **TLS termination / mTLS**: Production remote deployments should terminate TLS at a reverse proxy or add native `rustls` TLS in a dedicated future ADR rather than exposing plaintext Bearer tokens over untrusted networks.
- **Persistent `AlfarsLab` release-store backend**: Wiring `alfars-server` to `ResearchLocalPersistenceStore` for durable cross-restart release records (beyond durable `AuditEngine::with_wal`) is deferred until operator deployment requirements specify release-store schemas.
- **Per-client rate limiting / metrics export (`/metrics`)**: Deferred until operational load profiles require Prometheus scraping.
