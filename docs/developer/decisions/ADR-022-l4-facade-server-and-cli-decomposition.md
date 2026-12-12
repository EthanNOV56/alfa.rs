# ADR-022: First-Principles L4 Part 1 (`alfars`, `alfars-server`, `alfars-cli`) Decomposition, 100% Legacy Drainage, `lob_experiment` Domino Deletion, Security/Concurrency/CLI Hardening & 17th–19th Strict Lint Ratchets

Status: Accepted (Phase 0A — Planned; L4 Part 1 Pure-Rust Facade, Axum HTTP Control Plane & Write-Side Ingest/Migration/Cluster CLIs; **All Three Crates 100% Legacy-Free [`14 → 0` Consumed Allowlists]**, **Domino Deletion of `alfars_executor::legacy::lob_experiment` [`-3,919` Total LOB LOC]**, & **17th–19th / 21** 7/7 `[strict_lint_ratchet]` Crates; reserves `alfars-py` for ADR-023; amends [ADR-001](ADR-001-layered-rust-workspace.md), [ADR-004](ADR-004-static-safety-ratchet-and-oracles.md), [ADR-008](ADR-008-l1-data-plane-decomposition.md), [ADR-015](ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md), and [ADR-020](ADR-020-l3-session-orchestrator-lab-decomposition.md))

## Problem

With Layers L0 through L3 completely decomposed and locked into `[strict_lint_ratchet]` (`16/21` crates across 100% of L0, L1 `alfars-persistence`, 100% of L2, and 100% of L3 — [ADR-007](ADR-007-l0-core-contracts-decomposition.md) through [ADR-021](ADR-021-l3-distributed-coordination-decomposition.md)), refactoring advances to **Layer 4 (User & Operational Surfaces)**. Because `alfars-py` carries the PyO3/NumPy/Arrow C-ABI surface and three-place Python stub contracts (reserved cleanly for ADR-023), **L4 Part 1** addresses the three pure-Rust L4 crates: **`crates/alfars`** (pure-Rust workspace facade), **`crates/alfars-server`** (Axum HTTP operational control plane), and **`crates/alfars-cli`** (write-side Tushare ingest, Parquet Hive migration, and distributed cluster CLIs).

A first-principles baseline audit at commit `f1b09cf` reveals severe legacy-quarantine entanglement, dependency bloat, policy blind spots, HTTP/CLI security defects, monolithic source files, and CI coverage gaps across all three crates:

1. **`crates/alfars` (Pure-Rust Workspace Facade — `17` files, `4,240` LOC: `38` prod in `src/lib.rs` + `4,202` test/bench; `15` prod / `12` dev deps)**:
   - **Incomplete L0–L3 facade & zero-caller legacy root exports**: `crates/alfars/src/lib.rs` re-exports only `15` of the `17` L0–L3 crates — omitting L0b `alfars-contracts` (`contracts`), standalone L0 `alfars-finmath` (`finmath`), and `alfars_core::ids` (`pub use alfars_core::{codec, provenance, time};` at `src/lib.rs:10`) — while leaking `22` zero-caller root re-exports from `lab::legacy::research_bundle_legacy` (`src/lib.rs:25–34`).
   - **`9` consumed legacy allowlists + `1` unallowlisted `check_policy.py` facade-alias bypass**: `alfars` holds `9` entries in `tools/policy.toml [architecture.legacy_quarantine]` (including stale `alfars_book::legacy::neutral_qp` with zero remaining usages, `4` entries solely for brittle `include_str!("../../../crates/alfars-py/...")` string-grep unit tests `b23`/`b24` inside `src/lib.rs:39–170`, and `4` entries in legacy integration tests). Worse, `tests/e2e_full_flow.rs:215–216` imports `alfars::executor::legacy::research::{ResearchConfig, BarComputeForm}` via the `alfars::executor` facade alias even though `alfars_executor::legacy::research` allows strictly `["alfars-lab"]` — exposing a real blind spot in `tools/check_policy.py`'s `scan_legacy_quarantine`, which matches only `alfars_<crate>::legacy::*` and misses `alfars::<subcrate>::legacy::*` aliases.
   - **Bloated `12` dev-dependencies & workspace-dead `rand_distr`**: `6` dev-dependencies have zero usages (`approx`, `flate2`, `proptest`, `rand`, workspace-dead `rand_distr` [zero other workspace consumers], and `alfars-data[test-support]`), while `3` more (`num-bigint`, `num-integer`, `num-traits`) exist solely to support an obsolete `#[path = "../../alfars-expr/src/..."]` kernel inclusion hack in `tests/expr_operator_expansion.rs:28–43` written before `alfars-expr --lib` ran in CI.
   - **CI coverage gap & broken local-lake tests**: `.github/workflows/ci.yml:47` omits `-p alfars --lib`, and `9/10` integration tests in `crates/alfars/tests/` are excluded from both `Makefile` and CI (`e2e_full_flow.rs`, `e2e_paper_dual_control.rs`, and `data_q1_dataset.rs` hard-panic on absent local `.data/tick/...` or Q1 parquet fixtures; `t2_weights_pit.rs` still imports `alfars::executor::legacy::serial_matrix`; `alfars` is NOT on `[strict_lint_ratchet]`).

2. **`crates/alfars-server` (Axum HTTP Control Plane — `1` file `src/main.rs`, `623` LOC: `554` prod / `69` test; `10` prod / `0` dev deps)**:
   - **`2` consumed legacy allowlists & stale policy entry**: Consumes `alfars_lab::legacy::task_graph` (`/api/{submit, cancel, rerun}`) and `alfars_lab::legacy::execution_legacy` (`/api/{publish, approve, pull}`), while `tools/policy.toml:44` still carries a stale `tower-http = ["alfars-server"]` heavy-dep entry even though `tower-http` is absent from both `Cargo.toml` and `crates/alfars-server/Cargo.toml`.
   - **`9` audited security, concurrency & operational API defects**:
     1. Zero authentication coupled with unchecked `ALFARS_HOST` binding (`main.rs:542–545`) without `IpAddr` validation.
     2. Missing RFC 9112 `Host` header validation, leaving loopback bindings vulnerable to browser DNS-rebinding POST attacks.
     3. No strict body-size cap, no L0a `deserialize_json_bounded` depth/size guard, no `Semaphore` concurrency bound, no per-request timeout, and no `with_graceful_shutdown` (`SIGINT`/`SIGTERM`).
     4. Synchronous `std::sync::Mutex<AlfarsLab>` locked directly inside `async fn` handlers on Tokio worker threads (`main.rs:39–48, 263–520`).
     5. Permanently broken `/api/submit` (`build_lab()` instantiates an in-memory sentinel `StorageHandle::new(0)` with no storage/data wiring, causing `SubmitGate` to return `400 GateBlocked` unconditionally, stranding `/api/cancel` and `/api/rerun`, while `/api/{publish, approve, pull}` expose transient legacy prototypes).
     6. Raw plain-text error responses leaking internal `Debug`/filesystem error strings on `500`, raw `format!("{:?}")` enum rendering, misclassified `LabError::IdempotencyConflict` (`400` instead of `409 Conflict`), and missing defensive HTTP headers (`Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`).
     7. Uninitialized `tracing_subscriber`, silently dropping `tracing::info!` at startup (`main.rs:546–550`).
     8. Unbounded `GET /api/telemetry` returning every event up to `Timestamp::from_micros(u64::MAX)` (`main.rs:420–438`).
     9. `0/4` unit tests run in `Makefile` or CI, and `crates/alfars-server/src/main.rs` is NOT on 7/7 `[strict_lint_ratchet]`.

3. **`crates/alfars-cli` (Write-Side Ingest, Migration & Cluster CLIs — `20` files, `13,386` LOC: `9,203` prod / `4,183` test across `7` bins + `13` lib files; `24` prod / `1` dev deps)**:
   - **Sole workspace consumer of `alfars_executor::legacy::lob_experiment` (`2,728` LOC) + dead private-`.7z` LOB binaries (`1,191` LOC)**: `src/lob_archive.rs` (`752` LOC), `src/bin/lob_core.rs` (`171` LOC), and `src/bin/lob_experiment.rs` (`268` LOC) target private external `.7z` tick archives and are the **sole** remaining workspace consumer of `crates/alfars-executor/src/legacy/lob_experiment/` (`2,728` LOC across `6` files) — keeping `alfars-executor`, `csv`, and `encoding_rs` in `alfars-cli`'s manifest (`3,919` total dead/private LOC).
   - **Write-side vs. read-side Tushare state inversion (`2` additional legacy allowlists)**: `alfars-cli` imports `alfars_data::legacy::research` (`lake_lock::{FetchState, FetchLocks, ...}`, `publish_backup_listing`, `LEGACY_RETIRED_L2_CODES`) and `alfars_data::legacy::execution` (`targeted_tests.rs:20`) — forcing L1 `alfars-data` to own write-side locking and archival helpers while keeping `crates/alfars-data/src/storage/sources/tushare/source.rs` on `[architecture.legacy_internal_seams]`.
   - **Bloated `24 prod / 1 dev` manifest & duplicated cluster CLI plumbing**: Carries dead `dotenv` (zero usages), direct `sha2` (duplicating L0a `Sha256Sink`), LOB-only `alfars-executor`/`csv`/`encoding_rs`, test-only `tempfile` in `[dependencies]`, and unused dev-dep `alfars-data[test-support]`. Meanwhile, `alfars_coordinator.rs` and `alfars_worker.rs` duplicate CLI arg parsing (`CliAction`, `parse_args`, `non_empty_path`) and keep `alfars-distributed`/`tokio` absent from `lib.rs`, blocking `unused_crate_dependencies` on `lib.rs`.
   - **Two giant monoliths, `#[path]` hack & missing bin safety attributes**: `ingest/tushare/fetch.rs` (`3,431` prod / `6,008` total LOC) and `ingest/tushare/hive_write.rs` (`1,348` prod / `1,660` total LOC) dominate the crate; `fetch.rs:51` uses `#[path = "targeted_tests.rs"]`; `5/7` binary roots lack `#![forbid(unsafe_code)]`; `hive_write.rs:817–863` duplicates hardcoded `FULL_DAILY`/`FULL_WEEKLY`/`DATE_KIND_NAMES` arrays that drift from `table::TABLES`.
   - **Security, raw-FS, HTTP, UX & CI failures**: `TushareConfig` derives `Debug` printing plaintext `token` (`config.rs:23–26`); `alfars init` writes default config with plain `fs::write` without `0o600` or `O_EXCL` (`config.rs:194`); raw unatomic FS writes across production code (`9` `fs::write`, `7` `fs::rename`, `1` `fs::copy`); `migrate.rs` accepts unvalidated `--years ../../foo` enabling path traversal and arbitrary `remove_dir_all(&staging)` (`migrate.rs:224–272`) and extracts zip entries with unbounded `std::io::copy` (zip-bomb vulnerability, `migrate.rs:124`); `TushareClient` uses unhardened `reqwest` (follows redirects, omits HTTP status checks and response body size caps, `client.rs:148–215`); `fetch-tushare` and `migrate_lake` lack `--help`/`--version` and use panicking `println!`/`eprintln!` on `BrokenPipe`; and `0/102` tests run in CI with `14` offline failures (`4` rotted manifest counts in `table.rs`, `3` local-fixture `migrate.rs` tests, `7` local-lake `targeted_tests.rs`).

## Decision

Decompose and harden **L4 Part 1 (`crates/alfars`, `crates/alfars-server`, `crates/alfars-cli`)** across three vertical stages so **all three crates become 100% legacy-free (`14 → 0` consumed `[architecture.legacy_quarantine]` allowlists, zero `legacy/` modules)**, **execute the Domino Deletion of `alfars_executor::legacy::lob_experiment` (`-2,728` LOC in `alfars-executor` + `-1,191` LOC in `alfars-cli` = `-3,919` total LOB LOC)**, close the `tools/check_policy.py` facade-alias quarantine blind spot, eliminate all audited HTTP/CLI security, concurrency, raw-FS, and UX defects, lock **`alfars` (`17th`), `alfars-server` (`18th`), and `alfars-cli` (`19th`)** into the **7/7 `[strict_lint_ratchet]`** (plus `#![forbid(unsafe_code)]` and 6-lint strict deny on all `5` remaining `alfars-cli` bin roots), and enroll all offline unit and integration tests for all three crates in `Makefile` and `.github/workflows/ci.yml`. `crates/alfars-py` is explicitly reserved for ADR-023.

### 1. L4 Part 1 Plane Identities & Negative Boundaries (D1)

- **`crates/alfars` (Pure-Rust L0–L3 Workspace Facade)**:
  - Single unified pure-Rust entry point re-exporting all **`17` L0–L3 domain crates** (`alfars_core::{codec, ids, provenance, time}`, `contracts`, `finmath`, `data`, `persistence`, `expr`, `strat`, `risk`, `book`, `portfolio`, `executor`, `diag`, `audit`, `warehouse`, `mine`, `lab`, `distributed`) with zero business logic, zero external production dependencies, zero `legacy::*` imports or re-exports, and clean offline Criterion benchmarks + integration tests.
  - **Forbidden**: Re-exporting any `*::legacy::*` module or symbol, pulling `pyo3`/`numpy`/`axum`/CLI dependencies, using `#[path]` hacks into internal crate sources, or embedding brittle cross-crate `include_str!` tests of Python bindings.
- **`crates/alfars-server` (Hardened Axum HTTP Operational Control Plane)**:
  - Thin, stateless-HTTP / blocking-isolated Axum control plane projecting **clean core L3 operational workflows** (`AlfarsLab` watchdog/telemetry/gate/deploy/rollback/incident, optional read-only `DeclarativeFactorWarehouse` queries, and `AuditEngine` WAL verification) with strict loopback-default networking, mandatory constant-time L1 `SecretBytes` Bearer authentication for non-loopback binds, RFC 9112 `Host` DNS-rebinding protection, bounded bodies/JSON/concurrency/timeouts, `spawn_blocking` isolation, graceful `SIGINT`/`SIGTERM` shutdown, sanitized JSON error envelopes, and initialized `tracing_subscriber`.
  - **Forbidden**: Consuming any `*::legacy::*` extension trait, holding `std::sync::Mutex` directly on Tokio async worker threads, binding non-loopback without authentication, leaking internal `Debug`/path errors in HTTP responses, or hosting business/compute algorithms.
- **`crates/alfars-cli` (Write-Side Tushare Ingest, Lake Migration & Distributed Cluster CLIs)**:
  - Owns all write-side external market-data acquisition (`fetch-tushare`), local Parquet Hive migration (`migrate_lake`), project config bootstrap (`alfars init`), and OS-signal-driven distributed cluster entrypoints (`alfars-coordinator`, `alfars-worker`) over a shared internal library (`cluster`, `ingest::{migrate, tushare}`). Isolates `tracing-appender` and `time` exclusively per `tools/policy.toml`.
  - **Forbidden**: Consuming any `*::legacy::*` module, hosting private-archive LOB harnesses (`lob_*`), performing raw unatomic production file writes/renames bypassing L1 `alfars-persistence`, deriving `Debug` with plaintext credentials, accepting unvalidated path segments in CLI flags, or using panicking `println!`/`eprintln!` macros on broken pipes.

### 2. 100% Legacy Drainage Across All Three Crates (`14 → 0` Allowlists), `lob_experiment` Domino Deletion & Policy Guard Hardening (D2)

1. **`alfars` (`9 → 0` Allowlists) & `tools/check_policy.py` Facade-Alias Guard**:
   - Delete `22` zero-caller root re-exports of `lab::legacy::research_bundle_legacy` (`src/lib.rs:25–34`), delete `b23_public_surface_tests`/`b24_public_surface_tests` (`src/lib.rs:39–170`, superseded by AST-checked `py-alfars/tests/test_lib_surface.py`), delete broken local-lake legacy tests (`e2e_paper_dual_control.rs`, `data_q1_dataset.rs`), migrate `t2_weights_pit.rs` to clean core `alfars::executor`, replace `e2e_full_flow.rs` with a clean offline synthetic L0–L3 core E2E, and remove all `9` `"alfars"` entries from `tools/policy.toml [architecture.legacy_quarantine]`.
   - **Close `tools/check_policy.py` facade-alias blind spot**: Extend `scan_legacy_quarantine` so every rule `"alfars_<subcrate>::legacy::<mod>"` also detects facade-aliased imports (`alfars::<subcrate>::legacy::<mod>`, `crate::<subcrate>::legacy::<mod>`, and wildcard/braced forms), preventing any crate — including `crates/alfars` integration tests — from bypassing quarantine via re-export aliases.
2. **`alfars-server` (`2 → 0` Allowlists) & Stale `tower-http` Cleanup**:
   - Retire the broken legacy routes (`/api/{submit, cancel, rerun, publish, approve, pull}`) and remove `"alfars-server"` from both `alfars_lab::legacy::task_graph` and `alfars_lab::legacy::execution_legacy`.
   - Delete the stale `tower-http = ["alfars-server"]` rule from `tools/policy.toml [architecture.heavy_deps]`.
3. **`alfars-cli` (`3 → 0` Allowlists), `lob_experiment` Domino Deletion (`-3,919` LOC) & Tushare Read/Write Seam Convergence**:
   - **Domino Deletion of `alfars_executor::legacy::lob_experiment` (`-3,919` total LOC)**: Delete `crates/alfars-cli/src/{lob_archive.rs, bin/lob_core.rs, bin/lob_experiment.rs}` (`-1,191` LOC) and delete its sole upstream target `crates/alfars-executor/src/legacy/lob_experiment/` (`6` files, `-2,728` LOC), removing `pub mod lob_experiment;` from `crates/alfars-executor/src/legacy.rs` and deleting `"alfars_executor::legacy::lob_experiment"` completely from `tools/policy.toml [architecture.legacy_quarantine]` (**`26 → 25`** workspace quarantine rules).
   - **Clean Read/Write Tushare Boundary (`alfars-data` ↔ `alfars-cli`)**:
     - Promote read-only `FetchState` (+ read-only JSON accessors) and `RETIRED_SW2014_L2_CODES` into clean core L1 `alfars_data::storage::sources::tushare` (eliminating `tushare/source.rs:10`'s `legacy::research::lake_lock` import; note that `tushare/source.rs:213, 292` also references `legacy::research::security_code_history::SecurityCodeHistory`, which Stage 2 will decouple behind a clean read-only trait/seam if feasible so `tushare/source.rs` retires completely from `[architecture.legacy_internal_seams]` [`4 → 3`], or else track solely that remaining seam explicitly).
     - Move write-side `FetchLocks` (backed by clean L1 `alfars_persistence::atomic::ExclusiveFileLock`), atomic `FetchState` persistence (`write_bytes_atomic`), failure logging, and `publish_backup_listing` into L4 `alfars-cli` (`ingest/tushare/state.rs` & `hive_write/publish.rs`).
     - Remove `"alfars-cli"` from `alfars_data::legacy::{execution, research}` after migrating/gating `targeted_tests.rs`.

### 3. Balanced Rust 2024 Target Topologies, Manifest Diets & 17th–19th Strict Lint Ratchets (D3)

#### Target L4 Part 1 Workspace Topology (ADR-022)

```mermaid
flowchart TB
    subgraph FAC["L4 · crates/alfars (100% Legacy-Free · 17th Ratchet · 17 L0-L3 Prod / 2-3 Dev)"]
        f_lib["src/lib.rs (Complete L0-L3 Pure-Rust Facade · core::ids + contracts + finmath)"]
        f_tst["tests/ & benches/ (Clean Offline Core E2E · t2_weights_pit · Zero #[path] Hacks)"]
        f_tst --> f_lib
    end

    subgraph SRV["L4 · crates/alfars-server (100% Legacy-Free · 18th Ratchet · 5 Files · Max <= 500 Prod LOC)"]
        s_cfg["config.rs (IpAddr · Loopback Default · SecretBytes Token · Limits)"]
        s_err["error.rs (Sanitized JSON Envelope · 409 Conflict · Zero Debug Leaks)"]
        s_mid["middleware.rs (RFC 9112 Host Guard · CT Bearer · Bounded JSON · Semaphore · Timeout)"]
        s_rte["routes.rs (spawn_blocking Core L3 Lab · Read-Only Warehouse · Audit Verify)"]
        s_main["main.rs (Bootstrap · tracing_subscriber · Graceful Shutdown)"]

        s_mid --> s_cfg
        s_mid --> s_err
        s_rte --> s_cfg
        s_rte --> s_err
        s_main --> s_cfg
        s_main --> s_mid
        s_main --> s_rte
    end

    subgraph CLI["L4 · crates/alfars-cli (100% Legacy-Free · 19th Ratchet · 5 Bins · 18 Prod / 1 Dev)"]
        c_cls["cluster.rs (Shared Arg Parser · Coordinator/Worker Runners · tokio::signal)"]
        c_mig["ingest/migrate.rs (4-Digit Years · Zip-Bomb Cap · Atomic Publish)"]
        c_cfg["ingest/tushare/{config, table, state, logging}.rs (SecretBytes · O_NOFOLLOW · ExclusiveFileLock)"]
        c_cli["ingest/tushare/client.rs (Hardened reqwest · No Redirects · Body Cap · L1 LZ4 Raw Archive)"]
        c_hw["ingest/tushare/hive_write.rs + hive_write/{schema, publish, migrate}.rs (L0a Sha256Sink)"]
        c_fch["ingest/tushare/fetch.rs + fetch/{full_and_date, entity, classify_and_rc}.rs"]
        c_hlth["ingest/tushare/health.rs (Read-Only Health Probe)"]
        c_bins["5 Hardened Bins (alfars · alfars-coordinator · alfars-worker · fetch-tushare · migrate_lake)"]

        c_cli --> c_cfg
        c_hw --> c_cfg
        c_fch --> c_cfg
        c_fch --> c_cli
        c_fch --> c_hw
        c_hlth --> c_cfg
        c_hlth --> c_hw
        c_hlth --> c_fch
        c_bins --> c_cls
        c_bins --> c_mig
        c_bins --> c_fch
        c_bins --> c_hlth
    end

    subgraph CORE["Clean L0-L3 Core Foundation (Zero Legacy Quarantine Imports from L4 Part 1)"]
        l3["L3 Core (alfars-audit · alfars-warehouse · alfars-mine · alfars-lab · alfars-distributed)"]
        l2["L2 Core (alfars-expr · alfars-strat · alfars-risk · alfars-book · alfars-portfolio · alfars-executor · alfars-diag)"]
        l1["L1 Core (alfars-data [Read-Only Tushare FetchState/Hive] · 100% Legacy-Free alfars-persistence)"]
        l0["L0 Primitives (alfars-core [Sha256Sink · Bounded JSON] · alfars-contracts · alfars-finmath)"]
    end

    FAC --> l3
    FAC --> l2
    FAC --> l1
    FAC --> l0
    SRV --> l3
    SRV --> l1
    SRV --> l0
    CLI --> l3
    CLI --> l1
    CLI --> l0
```

- **Balanced Module Layouts (`0` Single-File Dirs, `0` `mod.rs`, `0` `#[path]`, `0` Internal Cycles)**:
  - **`crates/alfars`**: Single lean `src/lib.rs` facade (`~35` prod LOC) + clean offline integration tests (`data_q1_core.rs`, `data_q1_engine.rs`, `expr_operator_expansion.rs` [without `#[path]`], `strat_public_api.rs`, migrated `t2_weights_pit.rs`, clean synthetic `e2e_full_flow.rs`; external VectorBT wrappers `#[ignore]`-gated). Detailed architecture: [`l4/alfars.md`](../architecture/modules/l4/alfars.md).
  - **`crates/alfars-server`**: `5`-file flat Rust 2024 layout (`main.rs`, `config.rs`, `error.rs`, `middleware.rs`, `routes.rs`; max prod `≤ 500` LOC). Detailed architecture: [`l4/alfars-server.md`](../architecture/modules/l4/alfars-server.md).
  - **`crates/alfars-cli`**: Clean library (`lib.rs`, `cluster.rs`, `ingest.rs`, `ingest/migrate.rs`, `ingest/tushare.rs`, `ingest/tushare/{config, table, state, logging, client, health}.rs`, `ingest/tushare/hive_write.rs` + `hive_write/{schema, publish, migrate}.rs`, `ingest/tushare/fetch.rs` + `fetch/{full_and_date, entity, classify_and_rc}.rs`; max prod `≤ ~1,150` LOC) + `5` hardened binary roots (`alfars.rs`, `alfars_coordinator.rs`, `alfars_worker.rs`, `fetch_tushare.rs`, `migrate_lake.rs`). Detailed architecture: [`l4/alfars-cli.md`](../architecture/modules/l4/alfars-cli.md).
- **Dependency Diets & Heavy-Dep Hygiene**:
  - **`crates/alfars`**: Prod `15 → 17` (add `alfars-contracts`, `alfars-finmath` to complete all `17` L0–L3 crates, zero external prod deps); Dev **`12 → 2–3`** (drop `approx`, `flate2`, `proptest`, `rand`, workspace-dead `rand_distr` [also removed from root `Cargo.toml`], `alfars-data[test-support]`, and `num-bigint`/`num-integer`/`num-traits`; retain `criterion`, `parquet` for `data_slice` bench, and optional `tempfile`).
  - **`crates/alfars-server`**: Prod `10 → 11` (wire `tracing-subscriber` for real structured logging; retain `alfars-core`, `alfars-contracts`, `alfars-persistence`, `alfars-audit`, `alfars-lab`, `axum`, `serde`, `serde_json`, `tokio`, `tracing`; delete stale `tower-http` policy rule); Dev `0 → 1` (`tempfile` for warehouse/WAL integration tests).
  - **`crates/alfars-cli`**: Prod **`24 → 18`** (drop dead `dotenv`, direct `sha2`, LOB-only `alfars-executor`/`csv`/`encoding_rs`, demote `tempfile` → dev); Dev `1 → 1` (drop unused `alfars-data[test-support]`, add demoted `tempfile`).
- **17th–19th 7/7 `[strict_lint_ratchet]` Crates & Full Offline CI Enrollment**:
  - Lock `crates/alfars/src/lib.rs` (**17th / 21**), `crates/alfars-server/src/main.rs` (**18th / 21**), and `crates/alfars-cli/src/lib.rs` (**19th / 21**) into `tools/policy.toml [strict_lint_ratchet]`.
  - Lock `#![forbid(unsafe_code)]` on all `5` `alfars-cli` bin roots in `tools/policy.toml [unsafe_audit]` plus 6-lint strict deny (`unreachable_pub`, `clippy::expect_used`, `clippy::print_stdout`, `clippy::print_stderr`, `clippy::unused_self`, `clippy::allow_attributes_without_reason`; omitting only `unused_crate_dependencies` on multi-bin roots while enforcing it strictly on `lib.rs`).
  - Enroll `cargo test -p alfars --lib --test '*'`, `cargo test -p alfars-server`, and `cargo test -p alfars-cli --lib --bins` (`93+` offline tests after fixing the `4` rotted manifest counts, syntheticizing `3` `migrate` tests, gating `7` real-lake tests cleanly, and adding security/CLI regressions) into both `Makefile` and `.github/workflows/ci.yml`.

### 4. Cross-Workspace Disposition, Absorption, Ejection & Reserved Boundaries (`Replace-Don't-Append`) (D4)

| Disposition | Capability & Source Location | Target / Owning Crate | Architectural Rationale |
|---|---|---|---|
| **Delete Now (Stage 1)** | Zero-caller `research_bundle_legacy` root re-exports & brittle `b23`/`b24` `include_str!` tests (`crates/alfars/src/lib.rs:25–170`), obsolete `#[path]` kernel hack (`expr_operator_expansion.rs:28–43`), broken legacy tests (`e2e_paper_dual_control.rs`, `data_q1_dataset.rs`), `9` unused dev-deps + workspace `rand_distr`, stale `tower-http` policy rule, broken `alfars-server` legacy routes (`/api/{submit, cancel, rerun, publish, approve, pull}`) | Direct delete | Zero active production callers; removes `11` legacy allowlists across `alfars` + `alfars-server` and restores clean offline CI. |
| **Domino Delete Now (Stage 2)** | Private-`.7z` LOB binaries & archive reader (`crates/alfars-cli/src/{lob_archive.rs, bin/lob_core.rs, bin/lob_experiment.rs}` — `1,191` LOC) + sole upstream consumer target `crates/alfars-executor/src/legacy/lob_experiment/` (`6` files, `2,728` LOC) | Direct delete (`-3,919` total LOC) | `alfars-cli` is the sole workspace consumer; deleting both removes `alfars_executor::legacy::lob_experiment` workspace-wide and drops `alfars-executor`, `csv`, and `encoding_rs` from `alfars-cli`. |
| **Promote / Split Ownership (Stage 2)** | Read-only `FetchState` (+ JSON getters) & `RETIRED_SW2014_L2_CODES` (`alfars_data::legacy::research`) vs. write-side `FetchLocks`, atomic `FetchState` save, failure log, and `publish_backup_listing` | Read-only in L1 `alfars_data::storage::sources::tushare`; write-side in L4 `alfars-cli::ingest::tushare::{state, hive_write::publish}` over L1 `ExclusiveFileLock` & `write_bytes_atomic` | Restores ADR-008's strict read-only L1 / write-side L4 boundary and exits `alfars-cli` from `alfars_data::legacy::research`. |
| **Deduplicate Internally (Stage 2)** | Duplicated cluster arg parsing & signal runner (`alfars_coordinator.rs`, `alfars_worker.rs`); hardcoded `FULL_DAILY`/`FULL_WEEKLY`/`DATE_KIND_NAMES` in `hive_write.rs` | `alfars-cli::cluster` (shared library module); single-source `table::TableSpec` metadata | Eliminates duplication, satisfies `unused_crate_dependencies` on `alfars-cli/src/lib.rs` honestly, and prevents registry drift. |
| **Delegate to Lower Layers (Stages 1–3)** | SHA-256 hashing (`hive_write.rs`), secret zeroization & constant-time compare (`alfars-server`, `alfars-cli`), bounded JSON decoding (`alfars-server`), `O_NOFOLLOW` bounded file reads & atomic writes (`alfars-cli`) | L0a `Sha256Sink` & `deserialize_json_bounded`; L1 `alfars-persistence` (`SecretBytes`, `ExclusiveFileLock`, `write_bytes_atomic`, `read_regular_file_bounded`) | Eliminates direct `sha2` and raw unatomic FS/crypto reimplementations across L4. |
| **Reserved (ADR-023)** | `crates/alfars-py` PyO3/NumPy/Arrow C-ABI bindings, three-place Python surface sync, and remaining legacy Python endpoints (`alfars-py` is the final unlocked L4 crate) | Future ADR-023 (`L4 Part 2: alfars-py`) | Isolates PyO3/C-ABI/Python-wheel work from pure-Rust L4 facade, HTTP server, and CLI hardening. |

### 5. Non-Negotiable Structural Invariants

1. **100% Legacy-Free L4 Part 1 (`14 → 0` Allowlists) & Facade-Alias Quarantine Closure**: `alfars`, `alfars-server`, and `alfars-cli` consume **`0`** `[architecture.legacy_quarantine]` allowlists and define **`0`** `legacy/` modules; `tools/check_policy.py` detects facade-aliased legacy paths (`alfars::<subcrate>::legacy::*`) across the entire workspace.
2. **Domino Deletion of `alfars_executor::legacy::lob_experiment` (`-3,919` LOC)**: `crates/alfars-executor/src/legacy/lob_experiment/` and `crates/alfars-cli/src/{lob_archive.rs, bin/lob_core.rs, bin/lob_experiment.rs}` are 100% deleted, and `"alfars_executor::legacy::lob_experiment"` is removed from `tools/policy.toml` (`26 → 25` workspace quarantine rules).
3. **Zero Unremediated HTTP/CLI Security, Concurrency, Raw-FS & UX Defects**: `alfars-server` closes all `9` defects (loopback default, `IpAddr` validation, mandatory non-loopback constant-time `SecretBytes` Bearer auth, RFC 9112 `Host` guard, bounded body/JSON/concurrency/timeout, `spawn_blocking`, graceful shutdown, sanitized JSON errors + `409 Conflict` + security headers, `tracing_subscriber`, bounded `?limit=` telemetry); `alfars-cli` closes all security/raw-FS/HTTP/UX defects (redacted `SecretBytes` token, `O_NOFOLLOW` bounded `.env`/TOML, `0o600` `O_EXCL` `alfars init`, strict 4-digit `--years` + zip-bomb cap, hardened `reqwest`, L1 atomic writes & `ExclusiveFileLock`, `--help`/`--version`, `writeln!` fixing `BrokenPipe`).
4. **Balanced Rust 2024 Layouts & Manifest Diets**: `0` single-file subdirectories, `0` `mod.rs`, `0` `#[path]`, `0` internal cycles; `alfars` (`17` L0–L3 prod / `2–3` dev, workspace `rand_distr` removed), `alfars-server` (`5` files, max prod `≤ 500` LOC, stale `tower-http` removed), `alfars-cli` (`5` bins, max prod `≤ ~1,150` LOC, `18 prod / 1 dev`).
5. **17th–19th 7/7 `[strict_lint_ratchet]` Crates & Full Offline CI**: `crates/alfars/src/lib.rs`, `crates/alfars-server/src/main.rs`, and `crates/alfars-cli/src/lib.rs` locked into 7/7 `[strict_lint_ratchet]` (`19/21` workspace crates locked), all `5` `alfars-cli` bin roots locked with `#![forbid(unsafe_code)]` + 6-lint strict deny, and offline tests for all three crates (`alfars --lib --test '*'`, `alfars-server`, `alfars-cli --lib --bins`) green in `Makefile` and `.github/workflows/ci.yml`.

## Alternatives Rejected

- **Keeping `alfars` legacy re-exports and `b23`/`b24` `include_str!` tests for backwards compatibility**: `research_bundle_legacy` root re-exports have zero external Rust callers, `b23`/`b24` brittle string-grep tests are strictly superseded by AST-checked `py-alfars/tests/test_lib_surface.py`, and keeping them forces `alfars` onto `9` legacy allowlists while obscuring the facade-alias bypass in `tools/check_policy.py`.
- **Fixing `/api/submit` in `alfars-server` by wiring legacy `task_graph` + `execution_legacy` disk state**: The legacy `TaskGraph` and `ResearchPackage` APIs are quarantined in `alfars_lab::legacy::*` and superseded by declarative L3 workflows (`AlfarsLab`, `DeclarativeFactorWarehouse`, `AuditEngine`). Retiring the broken legacy routes lets `alfars-server` become 100% legacy-free while projecting real, verifiable L3 core capabilities.
- **Keeping `lob_core` / `lob_experiment` behind an optional Cargo feature flag**: The binaries operate exclusively on private external `.7z` tick archives, have zero other workspace callers, cannot run in CI, and are the sole reason `alfars-executor` carries `2,728` LOC of `legacy::lob_experiment` and `alfars-cli` pulls `alfars-executor`, `csv`, and `encoding_rs`. Direct deletion follows the workspace's zero-caller disposition rule.
- **Suppressing `unused_crate_dependencies` on `crates/alfars-cli/src/lib.rs` via `#[allow]`**: Keeping cluster arg parsing duplicated across `alfars_coordinator.rs` and `alfars_worker.rs` leaves `alfars-distributed` and `tokio` unused by `lib.rs`. Extracting `src/cluster.rs` eliminates duplication and satisfies all 7 strict lints honestly with zero `#[allow]`.
- **Folding `crates/alfars-py` into ADR-022**: `alfars-py` owns the PyO3/NumPy/Arrow C-ABI bridge, `.pyi` stub contracts, and remaining legacy Python surface (`155+` classes); separating pure-Rust L4 Part 1 (`ADR-022`) from PyO3 L4 Part 2 (`ADR-023`) keeps every stage small, verifiable, and reviewable.

## Staged Vertical Implementation Roadmap (Stages 1–3 — Planned)

Implementation proceeds in three vertical stages following Phase 0B caller-first specifications (`docs/developer/specifications/l4/`) and protocol/security design notes (`docs/developer/algorithms/l4/`), keeping `make check`, `make test`, and `make demo` green after every stage:

| Stage | Scope | Target Exit Criteria |
|---|---|---|
| **Stage 1: `alfars` & `alfars-server` Complete Rewrites, Policy Alias Fix & 17th–18th Ratchets** | Rewrite `crates/alfars` (add `contracts`, `finmath`, `core::ids`; delete `22` zero-caller `research_bundle_legacy` root exports & `b23`/`b24` `include_str!` hacks; drop `9` dev-deps + workspace `rand_distr`; delete obsolete `#[path]` hack in `expr_operator_expansion.rs`; delete broken legacy tests `e2e_paper_dual_control.rs`/`data_q1_dataset.rs`; migrate `t2_weights_pit.rs` to core `alfars::executor`; replace `e2e_full_flow.rs` with clean offline synthetic L0–L3 core E2E; `#[ignore]`-gate VectorBT wrappers; exit `9 → 0` allowlists); close `tools/check_policy.py` facade-alias blind spot; rewrite `crates/alfars-server` into balanced 5-file layout (`main.rs`, `config.rs`, `error.rs`, `middleware.rs`, `routes.rs`; retire `/api/{submit, cancel, rerun, publish, approve, pull}`; expose core L3 operational, read-only warehouse & audit-verify routes; close all `9` security/concurrency defects; exit `2 → 0` allowlists; delete stale `tower-http` policy rule); lock **17th & 18th / 21** 7/7 `[strict_lint_ratchet]` crates and enroll `alfars --lib --test '*'` and `alfars-server` tests in `Makefile` & CI. | `alfars` & `alfars-server` **100% legacy-free (`11 → 0` allowlists)**; `check_policy.py` catches facade-aliased legacy imports; `rand_distr` removed workspace-wide; stale `tower-http` removed; **`18/21` `[strict_lint_ratchet]`**; all `9` server security/concurrency regression tests + offline `alfars` suites green in CI. |
| **Stage 2: `alfars-cli` `lob_experiment` Domino Deletion, Legacy Exit, Manifest Diet & Decomposition** | Delete `lob_archive.rs`, `bin/lob_core.rs`, `bin/lob_experiment.rs` (`-1,191` LOC) and domino-delete `crates/alfars-executor/src/legacy/lob_experiment/` (`-2,728` LOC, deleting `"alfars_executor::legacy::lob_experiment"` from `tools/policy.toml`); promote read-only `FetchState` + `RETIRED_SW2014_L2_CODES` into clean L1 `alfars_data::storage::sources::tushare` (decoupling or explicitly auditing `tushare/source.rs` in `legacy_internal_seams`) and own write-side `FetchLocks`/`FetchState::save`/`publish_backup_listing` in `alfars-cli` over L1 `ExclusiveFileLock` + `write_bytes_atomic`; exit `alfars_data::legacy::{execution, research}` (`3 → 0` allowlists); execute `24/1 → 18/1` manifest diet (`-dotenv`, `-sha2`, `-alfars-executor`, `-csv`, `-encoding_rs`, demote `tempfile` → dev, drop `alfars-data[test-support]`); extract `src/cluster.rs`; split `fetch.rs` & `hive_write.rs` into balanced Rust 2024 submodules (`0` single-file dirs, `0` `#[path]`, max prod `≤ ~1,150` LOC) and remove `FULL_DAILY`/`DATE_KIND_NAMES` drift. | **`-3,919` LOB LOC deleted** (`26 → 25` workspace quarantine rules); `alfars-cli` **100% legacy-free (`3 → 0` allowlists)**; `18 prod / 1 dev` manifest; `0` single-file dirs, `0` `mod.rs`, `0` `#[path]`, `0` cycles; `hive_write` derives schedules/kinds from `TableSpec`. |
| **Stage 3: `alfars-cli` Hardening, 19th Ratchet, Offline CI Revival & Living Docs Closeout** | Close all `alfars-cli` security, raw-FS, HTTP, and UX defects (redacted L1 `SecretBytes` token, `O_NOFOLLOW` bounded `.env`/TOML, `0o600` `O_EXCL` `alfars init`, strict 4-digit `--years` + zip-bomb cap in `migrate.rs`, hardened `reqwest` no-redirect/status/body-cap, L1 atomic writes replacing raw `fs::write`/`fs::rename`/`fs::copy`, `--help`/`--version`, `writeln!` stdout/stderr fixing `BrokenPipe`); lock **19th / 21** 7/7 `[strict_lint_ratchet]` on `crates/alfars-cli/src/lib.rs` + `#![forbid(unsafe_code)]` & 6-lint strict deny on all `5` bin roots; repair `4` rotted manifest-count tests, syntheticize `3` `migrate` tests, cleanly gate `7` real-lake tests, add security/CLI regression tests, and enroll `cargo test -p alfars-cli --lib --bins` (`93+` offline tests) + integration suites in `Makefile` & CI; close out living architecture, overview & workflow docs. | **`19/21` `[strict_lint_ratchet]`** (all `5` `alfars-cli` bins `#![forbid(unsafe_code)]` + 6-lint deny); `93+` offline `alfars-cli` tests green in `Makefile` & CI; `make check`, `make test`, & `make demo` 100% green; all L4 Part 1 living docs updated to Implemented. |

## Consequences

- **Expected Benefits**:
  - Drains **`14` legacy quarantine allowlist entries to `0`** across `alfars`, `alfars-server`, and `alfars-cli`, deletes **`-3,919` LOC** of dead/private LOB code including the entire `alfars_executor::legacy::lob_experiment` subtree (`26 → 25` workspace quarantine rules), and closes a silent facade-alias quarantine bypass in `tools/check_policy.py`.
  - Advances `[strict_lint_ratchet]` from **`16/21` → `19/21` crates**, leaving only `alfars-data` (L1 data plane) and `alfars-py` (L4 Part 2, ADR-023) outside the 7/7 ratchet, while placing every L4 Part 1 binary under `#![forbid(unsafe_code)]`.
  - Eliminates real production security and reliability vulnerabilities across both HTTP serving (unauthenticated non-loopback bind, DNS rebinding, Tokio mutex blocking, raw error leaks, unbounded telemetry/bodies) and CLI tooling (`--years` path traversal / `remove_dir_all`, zip-bomb, plaintext token `Debug`, unatomic writes, unhardened HTTP redirects, `BrokenPipe` panics), and brings `100+` previously unexecuted Rust tests under CI enforcement.
- **Trade-offs & Risks**:
  - **Retiring broken `alfars-server` legacy routes (`/api/{submit, cancel, rerun, publish, approve, pull}`)**: Removes HTTP routes whose underlying `SubmitGate` never passed on the sentinel in-memory lab; external HTTP callers (if any experimental scripts exist) must use the core operational routes (`/api/{watchdog, telemetry, gate, deploy, rollback, incident}`, `/api/warehouse/*`, `/api/audit/verify`).
  - **Cross-crate Stage 2 coordination (`alfars-data` ↔ `alfars-cli` ↔ `alfars-executor`)**: Promoting read-only `FetchState`/`RETIRED_SW2014_L2_CODES` into `alfars-data`, verifying `tushare/source.rs`'s remaining `SecurityCodeHistory` internal seam, and domino-deleting `alfars-executor::legacy::lob_experiment` spans three crates; mitigated by Phase 0B caller-first specs and `tools/check_policy.py`.
  - **Hardened `alfars-cli` HTTP & FS defaults**: Disabling HTTP redirects and enforcing response-body size caps in `TushareClient`, plus enforcing `0o600` `O_EXCL` on `alfars init` and strict 4-digit `--years`, requires explicit error messages and deterministic offline regression tests so operators immediately understand rejected configurations.

### Verified Baseline (`f1b09cf`) vs. Target Architecture (ADR-022 Stages 1–3)

| Metric | Pre-ADR-022 Baseline (Verified, `f1b09cf`) | Target State (ADR-022 Stages 1–3) |
|---|---|---|
| **`crates/alfars` Facade, Deps & Legacy** | `17` files (`4,240` LOC: `38` prod / `4,202` test+bench); `15` prod / `12` dev deps (`6` unused incl. workspace-dead `rand_distr`, `3` `num-*` via `#[path]` hack); missing `contracts`, `finmath`, `core::ids`; `9` legacy allowlists + `1` facade-alias bypass; `alfars --lib` omitted from CI, `9/10` tests excluded | **100% legacy-free (`9 → 0` allowlists)**; complete `17`-crate L0–L3 facade (`contracts`, `finmath`, `core::ids` added; `22` zero-caller legacy root exports deleted); `2–3` dev deps (workspace `rand_distr` removed); `0` `#[path]` hacks; **`17th / 21`** `[strict_lint_ratchet]`; `check_policy.py` facade-alias guard; offline `--lib --test '*'` in CI |
| **`crates/alfars-server` Layout, Security & Legacy** | `1` file (`623` LOC: `554` prod / `69` test); `10` prod / `0` dev deps; `2` legacy allowlists; stale `tower-http` policy rule; `9` security/concurrency/API defects; `0/4` tests in CI; unlocked | **100% legacy-free (`2 → 0` allowlists)**; balanced `5`-file Rust 2024 layout (`main`, `config`, `error`, `middleware`, `routes`; max prod `≤ 500` LOC); `11` prod (`+tracing-subscriber`) / `1` dev; stale `tower-http` deleted; all `9/9` security/concurrency defects closed; **`18th / 21`** `[strict_lint_ratchet]`; tests enrolled in CI |
| **`crates/alfars-cli` Layout, Domino Deletion & Hardening** | `20` files (`13,386` LOC: `9,203` prod / `4,183` test; `7` bins + `13` lib); `24` prod / `1` dev deps; `3` legacy allowlists (sole consumer of `2,728`-LOC `lob_experiment`); `fetch.rs` (`3,431` prod) & `hive_write.rs` (`1,348` prod) monoliths; `1` `#[path]`; `5/7` bins lack `#![forbid(unsafe_code)]`; security/raw-FS/HTTP/UX defects; `0/102` tests in CI (`14` offline failures) | **100% legacy-free (`3 → 0` allowlists)**; **Domino Deletion `-3,919` LOB LOC** (`lob_experiment` deleted workspace-wide); `18` prod / `1` dev deps; `5` hardened bins (`#![forbid(unsafe_code)]` + 6-lint deny); shared `cluster.rs`; balanced `fetch/*` & `hive_write/*` (`0` single-file dirs, `0` `#[path]`, max prod `≤ ~1,150` LOC); all security/FS/HTTP/UX defects closed; **`19th / 21`** `[strict_lint_ratchet]`; `93+` offline tests in CI |
| **Workspace Policy & Ratchet Impact** | `26` workspace legacy quarantine rules; `16/21` `[strict_lint_ratchet]` crates; `check_policy.py` blind to `alfars::<subcrate>::legacy::*` aliases; stale `tower-http` rule & workspace-dead `rand_distr` | `25` workspace quarantine rules (`14` allowlist entries removed across L4 Part 1); **`19/21` `[strict_lint_ratchet]` crates**; facade-alias bypass closed; stale `tower-http` & `rand_distr` removed |
