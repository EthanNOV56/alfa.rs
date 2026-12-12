# ADR-024: Workspace-Wide Zero-Legacy Elimination, L1 `alfars-data` Hardening & 21st Strict Lint Ratchet, and Workspace File Granularity Polish

Status: Accepted (Phase 0A/0B — Planned — finalizes the 21-crate first-principles refactoring series by draining all `3` remaining production legacy root consumers, deleting **100%** of remaining `crates/*/src/legacy*` trees across all `10` legacy-bearing crates [`118` files / `176,639` total LOC; `25 → 0` quarantine rules], hardening & decomposing L1 `alfars-data` to lock the **`21st / 21`** 7/7 `[strict_lint_ratchet]` crate [**100% of workspace**] and revive `alfars-data --lib` in CI, polishing workspace-wide Rust 2024 file granularity to **`0` single-file subdirectories** and **`0` production files `> 1,600` LOC** across all 21 crates, and enshrining permanent zero-legacy + structural-hygiene invariants in `tools/check_policy.py`; amends [ADR-004](ADR-004-static-safety-ratchet-and-oracles.md), [ADR-007](ADR-007-l0-core-contracts-decomposition.md), and [ADR-008](ADR-008-l1-data-plane-decomposition.md))

## Problem

Across [ADR-007](ADR-007-l0-core-contracts-decomposition.md) through [ADR-023](ADR-023-l4-alfars-py-abi3-and-legacy-exit.md), the workspace decomposed Layers L0, L1 Control-Plane (`alfars-persistence`), L2 (`7/7`), L3 (`5/5`), and L4 (`4/4`) into clean, acyclic Rust 2024 crates, locking **`20/21`** crates into the 7/7 `[strict_lint_ratchet]` and rendering all **`4/4` L4 crates** (`alfars`, `alfars-server`, `alfars-cli`, `alfars-py`) and **`11/21` total workspace crates** free of `legacy/` modules.

A first-principles baseline audit at commit `272e37a` identifies four remaining structural debts blocking a clean, 100%-legacy-free, 100%-ratcheted workspace:

1. **Massive Dead-Weight `legacy/` Footprint Sustained by Only `3` Remaining Production Root Consumers**:
   - Ten crates still carry quarantined `crates/*/src/legacy*` trees totaling **`118` files / `176,639` total LOC** (`~129,708` prod / `~46,931` test across `alfars-lab` `49` files / `71,517` LOC, `alfars-data` `31` files / `43,041` LOC, `alfars-executor` `14` files / `25,404` LOC, `alfars-warehouse` `5` files / `17,132` LOC, `alfars-expr` `5` files / `7,773` LOC, `alfars-diag` `3` files / `2,969` LOC, `alfars-strat` `2` files / `2,891` LOC, `alfars-portfolio` `4` files / `2,564` LOC, `alfars-contracts` `3` files / `1,843` LOC, and `alfars-book` `2` files / `1,505` LOC).
   - `tools/policy.toml` must still maintain **`25` `[architecture.legacy_quarantine]` rules** (`4` of which are already `[]`), **`1` `[architecture.legacy_internal_seams]` rule** (`4` files inside `alfars-data`), and **`9` directories / `451` core nominal types** in `[architecture.legacy_forbid_inherent_impls]`.
   - Yet workspace-wide call-graph tracing proves that with all four L4 surfaces already at **`0`** `::legacy::` imports, **only `3` non-legacy production root consumers** keep any part of the `176,639`-LOC legacy graph alive:
     1. **`crates/alfars-distributed/src/`** (`9` files: `authority.rs`, `coordinator.rs`, `coordinator/{lifecycle, snapshot, wave}.rs`, `runtime.rs`, `task_exec.rs`, `types.rs`, `worker.rs`; `4` allowlists: `alfars_data::legacy::research` and `alfars_lab::legacy::{task_graph, factor_warehouse, local_mine_legacy}`).
     2. **`crates/alfars-lab/src/session/tushare_hooks.rs`** (backs live `lab.universe.{define, members}`, `lab.backtest`, `lab.factor.postprocess(industry=...)`, and `lab.opt.{daily_styles, daily_styles_many, pure_style_portfolios}` exclusively via `alfars_data::legacy::research`).
     3. **`crates/alfars-data/src/` `4` `legacy_internal_seams`** (`panel/core.rs`, `schema/types.rs`, `storage/config.rs`, `storage/sources/tushare/source.rs` — all exclusively importing `security_code_history`).

2. **Cascading Manifest Bloat & Unnecessary Cross-Layer Edges Held Alive by Quarantined Trees**:
   - Because deleted-in-spirit legacy modules remain compiled into `10` crates, clean L2/L3 crates still carry redundant cross-layer and external dependencies solely for `legacy/`:
     - `alfars-diag` retains `alfars-data` and `alfars-executor` solely for `legacy::{factor_evidence, screen}` (its core is 100% pure L0-only ex-post math).
     - `alfars-executor` retains `alfars-data` and production `serde_json` solely for `legacy/*` (its core has zero L1 `alfars-data` or `serde_json` usage).
     - `alfars-expr` retains production `serde_json` solely for `legacy/*`.
     - `alfars-warehouse` retains `alfars-data` solely for `legacy/*`.
     - `alfars-lab` retains `alfars-mine`, Linux-only `zip` + `crc32fast`, and dev `parquet` solely for `legacy/*`.
     - `alfars-data` retains dead dev-dependencies (`approx`, `proptest`, `rand`) and legacy-only dev-dependencies (`lz4`, `zip`).
     - Workspace `Cargo.toml` retains `crc32fast` and `rand` solely for those dead/legacy edges.
   - Core crates also carry dead legacy scaffolding (`LegacySessionSlots` in `alfars-lab/src/session/{state, lab}.rs`, `legacy_origin`/`from_legacy_parts` in `alfars-lab/src/modeling/lgbm.rs`, and `SignedShareExchangeHook`/`T2ControlledEventHook`/`T2TraceHook` in `alfars-executor/src/nav_account/t2_slice.rs`).

3. **L1 `alfars-data` Remains the Sole Crate Outside `[strict_lint_ratchet]` (`20/21`) and `--lib` CI**:
   - Core `alfars-data` comprises **`46` core files (`50,558` LOC: `41,580` prod / `8,978` test)** plus `testkit.rs` (`1,229` LOC), `tests.rs` (`3,496` LOC), and `7` integration suites (`7,850` LOC, already in CI).
   - **Layout & Cycles**: `13` core files exceed `1,400` production LOC (`8` exceed `1,600`, peaking at `storage/sources.rs` `3,881` and `panel/dataspec/spec.rs` `2,828`), and `3` file-level SCC cycles persist (`panel::align::{joins ↔ joins_*}`, `panel::dataspec::{table ↔ table_arrow}`, and cross-domain `panel::dataspec::{dsl, dsl_parse, spec} ↔ storage::sources::clickhouse`).
   - **Strict-Lint Debt**: `12` `unreachable_pub`, `7` `unused_self`, `35` core production `clippy::expect_used` (plus `15` in `testkit.rs`), `64` bare `#[allow(...)]` attributes without `reason = "..."`, and `3` unused dev-dependencies (`approx`, `proptest`, `rand`).
   - **Security, FS & Concurrency Defects (`8`)**:
     1. Library-code `dotenv::dotenv().ok()` in `storage/sources.rs:3264, 3322` (POSIX UB mutating process `environ` in multithreaded Rust/PyO3 processes; `RUSTSEC-2021-0141`).
     2. Unbounded `resp.bytes().await` in `storage/sources/clickhouse.rs:718`.
     3. SQL identifier/table interpolation hardening gaps across dual ClickHouse adapters (`storage/sources.rs` & `storage/sources/clickhouse.rs`).
     4. PID-only temp-file races (`data.parquet.tmp-{pid}`, `{name}.tmp-{pid}`) in `storage/sources/tushare/hive.rs:399, 461`.
     5. Direct `uuid::Uuid::new_v4()` + non-atomic/unguarded cache writes in `storage/sources/clickhouse.rs:811–820` and `panel/dataspec/assemble.rs:949–1017`, plus direct `sha2` crate usage across `15` core files duplicating L0a `Sha256Sink`/`Sha256Hex`.
     6. Raw symlink-following, unbounded `std::fs::read_to_string`/`read` on config/state/cache files (`storage/config.rs:831`, `storage/sources/tushare.rs:59`, `storage/sources/tushare/state.rs:39`, `storage/sources.rs:3595`, `panel/dataspec/assemble.rs:895`).
     7. Silent `RwLock` poison recovery (`read_infallible`/`write_infallible` via `PoisonError::into_inner`) in `feed/pool.rs:15–20`.
     8. Panicking `.expect()` calls and hardcoded local-lake assumptions in `testkit.rs`.
   - **CI Test Blind Spot**: `alfars-data --lib` is excluded from `Makefile` and `.github/workflows/ci.yml` because `40` stale post-ADR-008 core test import/borrow errors (e.g., pre-ADR-008 paths in `tests.rs`, E0716 borrow at `storage/sources/tushare/source.rs:1998`) and `42` unignored local-data/ClickHouse test blockers prevent offline execution.

4. **Workspace-Wide Rust 2024 File Granularity & Permanent Policy Guard Gaps**:
   - While non-legacy workspace code already maintains `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` `let _ = self;`, and `0` banned panic/print allows, two granularity anomalies remain across the 21 crates:
     - **`7` single-file subdirectories**: `3` small subdirs (`alfars-contracts/src/alpha/`, `alfars-book/src/controls/`, `alfars-persistence/src/atomic/`) and `4` giant parent files sitting beside a single child (`alfars-expr/src/eval/`, `alfars-executor/src/intraday/`, `alfars-executor/src/nav_account/`, `alfars-persistence/src/fs/windows/`).
     - **`22` non-legacy files exceeding `1,600` production LOC** across `6` crates (`alfars-data` `8`, `alfars-expr` `6`, `alfars-warehouse` `4`, `alfars-persistence` `2`, `alfars-executor` `1`, `alfars-lab` `1`).
   - `tools/check_policy.py` enforces legacy quarantine allowlists while rules exist, but lacks a permanent **zero-legacy** invariant and a permanent **structural hygiene** invariant forbidding re-introduction of `legacy/`, `mod.rs`, `#[path]`, `pub use *`, or single-file subdirectories.

## Decision

Execute the final five-stage vertical cleanup (**ADR-024 Stages 1–5**) across the entire 21-crate workspace: promote only the strictly caller-backed L1 Tushare/mining primitives and L3 distributed seams out of `legacy/`, delete **100%** of remaining `crates/*/src/legacy*` trees (`10` crates, `118` files / `176,639` LOC; `25 → 0` quarantine rules), perform the cascading manifest diet, harden and decompose L1 `alfars-data` to lock the **`21st / 21`** 7/7 `[strict_lint_ratchet]` crate and revive `alfars-data --lib` in CI, polish every remaining single-file subdirectory (`7 → 0`) and oversized production file (`22 → 0` above `1,600` prod LOC) across all 21 crates, and lock permanent zero-legacy and structural-hygiene invariants into `tools/check_policy.py`.

### 1. Zero-Legacy Workspace Identity & Permanent Structural Guards (D1)

- **Workspace-Wide Zero-Legacy Invariant**:
  - After Stage 2, **all `21/21` workspace crates are 100% legacy-free**: zero `crates/*/src/legacy.rs` files, zero `crates/*/src/legacy/` directories, zero `::legacy::` module paths, zero `[architecture.legacy_quarantine]` rules, zero `[architecture.legacy_internal_seams]`, and zero `[architecture.legacy_forbid_inherent_impls]` entries in `tools/policy.toml`.
- **Permanent Mechanical Enforcement (`tools/check_policy.py`)**:
  - Upgrade `tools/check_policy.py` so CI permanently fails if any commit re-introduces:
    1. Any `crates/*/src/legacy.rs`, `crates/*/src/legacy/` directory, `mod legacy`, or `::legacy::` reference in Rust source or `tools/policy.toml`.
    2. Any legacy Rust 2018 `mod.rs` file, `#[path = ...]` module hack, `pub use ...::*` glob re-export, or single-file subdirectory (`1` `.rs` file and `0` subdirectories) under `crates/*/src/**`.
- **Sibling Independence Preserved**:
  - `alfars-data ⊥ alfars-persistence` remains strictly locked in `tools/policy.toml [architecture.independent_siblings]`. `alfars-data` retains its own minimal `O_NOFOLLOW` regular-file reader (`rustix` on Unix, `cap-std`/`cap-fs-ext` on Windows) rather than introducing an L1 sibling edge.

### 2. Stage 1 — Caller-Backed Active Core Promotions & Root-Consumer Drainage (`3 → 0`) (D2)

Drain all **`3`** remaining production legacy root consumers to **`0`** `::legacy::` references without breaking any live Rust or Python capability:

1. **Promote Strictly Active Tushare Lake & Portable Mining Primitives into Core L1 `alfars-data` (`storage/sources/tushare/`)**:
   - **`security_code_history`** (`~1,803` prod LOC, zero intra-legacy dependencies): eliminates all `4` `alfars-data` `legacy_internal_seams` (`panel/core.rs`, `schema/types.rs`, `storage/config.rs`, `storage/sources/tushare/source.rs`).
   - **`mining_snapshot`** (`~1,617` prod LOC, zero intra-legacy dependencies; decomposed below `1,500` prod LOC in Stage 3): portable content-addressed PIT mining snapshots consumed by `alfars-distributed`.
   - **Active Tushare-Lake Core Subset**: promote `universe`, `universe_listing`, `official_industry`, `legacy_industry`, `factor_state`, `backup_listings`, `daily_styles`, `daily_style_history`, `research_index`, `pit_neutral_snapshots`, plus the slimmed PIT-snapshot helpers from `account_market` (`pit_config`, `compact_cutoff`, `observed_at_micros`, `full_pit_snapshot`, `required_pit_snapshot`, `suspended_symbols_at_close`, `read_regular_nofollow`) cleanly into `crates/alfars-data/src/storage/sources/tushare/` (exposing inherent methods on `AssembledDataEnv` or a clean core `TushareLakeExt` trait with zero `legacy` naming).
2. **Drain `crates/alfars-lab/src/session/tushare_hooks.rs`**:
   - Rewire all `TushareLegacyHooks` methods (`daily_style_input`, `strict_tushare_root`, `daily_tradable_state`, `universe_lake_as_of`, `define_pit_universe`, `universe_members`, `resolve_outside_participation`, `resolve_pit_universe_mask`, `pit_shenwan_industry_panel`, `pit_shenwan_source_digest`) directly onto the promoted core `alfars_data::storage::sources::tushare::*` types and helpers.
   - Rename `TushareLegacyHooks` → `TushareLakeHooks` in Stage 2 once the legacy bridge disappears.
3. **Promote Minimal Clean L3 Seams & Rewire `crates/alfars-distributed/src/` (`9` Files, `4 → 0` Allowlists)**:
   - Promote onto core `alfars-lab`: `load_factor_warehouse_config`, `derive_cn_daily_research_scope_id`, `derive_canonical_factor_definition_id` (clean expression-AST + L0a `Sha256Sink` derivation without `alfars_expr::legacy`), and direct inherent methods on `AlfarsLab` (`factor_warehouse_store`, `bind_factor_warehouse_store`, `factor_research_profile`, `load_universes`, `universe_err_map`, `set_scheduler_checkpoint_store`).
   - Rewire `crates/alfars-distributed/src/coordinator/wave.rs` cleanly onto core `DeclarativeFactorWarehouse` + `alfars_lab::run_declarative_test_batch` + `alfars_mine::derive_gp_seed`:
     - Delete zero-caller `DistributedResearchCoordinator::admit_mining_wave` (preserving `admit_mining_wave_summary`, whose caller is `crates/alfars-py/src/ns/cluster.rs:312`).
     - Replace `alfars_lab::legacy::task_graph::TaskId` inside `MiningWaveAdmissionRecord` with a clean core string/ID representation.
     - Relocate the `~110`-LOC `DirectedMineCandidate` / `directed_definition` / `insert_directed_definition` / `expand_directed_definitions` helpers directly into `crates/alfars-distributed/src/`.
   - Exit all `4` `alfars-distributed` allowlists, the `1` `alfars-data` internal seam, and `alfars-lab`'s core `tushare_hooks.rs` legacy import so **zero non-legacy files anywhere in the workspace import `::legacy::`**.

### 3. Stage 2 — Ten-Crate Domino Deletion & Cascading Manifest Diet (`25 → 0` Rules) (D3)

1. **Delete All `10` Remaining `crates/*/src/legacy*` Trees**:
   - Remove `src/legacy.rs` and `src/legacy/` from `alfars-contracts`, `alfars-data`, `alfars-expr`, `alfars-strat`, `alfars-book`, `alfars-portfolio`, `alfars-executor`, `alfars-diag`, `alfars-warehouse`, and `alfars-lab` (`~150k+` net LOC removed after Stage 1 promotions).
   - Delete now-dead core legacy scaffolding: `LegacySessionSlots` (`alfars-lab/src/session/{state, lab}.rs`), `legacy_origin` / `from_legacy_parts` (`alfars-lab/src/modeling/lgbm.rs`), and `SignedShareExchangeHook` / `T2ControlledEventHook` / `T2TraceHook` (`alfars-executor/src/nav_account/t2_slice.rs`).
   - Prune or update the `5` integration test files (`alfars-book/tests/public_api_contract.rs`, `alfars-distributed/tests/public_api_contract.rs`, `alfars-executor/tests/{executor_features, wave5_contracts}.rs`, `alfars-warehouse/tests/public_api_contract.rs`) and `8+` unit test modules referencing deleted `::legacy::` paths.
2. **Execute Cascading Manifest Diet**:
   - `alfars-diag`: drop `alfars-data` and `alfars-executor` (`8 → 6` prod deps — **pure L0-only ex-post math sink**, zero L1 and zero L2 deps).
   - `alfars-executor`: drop `alfars-data` and demote `serde_json` to `[dev-dependencies]` (`8 → 6` prod deps — all `4/4` allocation pipeline crates `{risk, book, portfolio, executor}` plus `strat` and `diag` [`6/7` L2 crates] have zero L1 `alfars-data` dependency).
   - `alfars-expr`: demote `serde_json` to `[dev-dependencies]` (`13 → 12` prod deps).
   - `alfars-warehouse`: drop `alfars-data` (`13 → 12` prod deps — zero L1 `alfars-data` dependency).
   - `alfars-lab`: drop `alfars-mine`, Linux-only `zip`/`crc32fast`, and dev `parquet` (`23/3 → 20/2` cross-platform deps, zero target-conditional deps).
   - `alfars-data`: drop dead dev-deps `approx`, `proptest`, `rand` and legacy-only dev-deps `lz4`, `zip` (`6 → 1` dev-dep `tempfile`; `alfars-persistence` becomes exclusive owner of `lz4` across prod and dev; `alfars-cli` becomes exclusive workspace owner of `zip`, locked in `[architecture.heavy_deps]`).
   - Root `Cargo.toml`: remove `crc32fast` and `rand` from `[workspace.dependencies]`.
3. **Clear Legacy Policy Tables & Activate Zero-Legacy Gate**:
   - Clear `[architecture.legacy_quarantine]`, `[architecture.legacy_internal_seams]`, and `[architecture.legacy_forbid_inherent_impls]` in `tools/policy.toml` (`0` rules) and enable the permanent zero-legacy check in `tools/check_policy.py` (with regression tests in `py-alfars/tests/test_policy_guard.py`).

### 4. Stage 3 — L1 `alfars-data` Hardening, SCC Dissolution, `21st / 21` Strict Lint Ratchet & `--lib` CI Revival (D4)

#### Final 100% Legacy-Free & 100% Ratcheted Workspace Architecture (ADR-024)

```mermaid
flowchart TB
    subgraph L4["L4 Surfaces (4/4 Legacy-Free · 4/4 Ratcheted)"]
        f_l4["alfars (Facade) · alfars-server (Axum) · alfars-cli (Exclusive zip) · alfars-py (cp311-abi3)"]
    end

    subgraph L3["L3 Workflows & Governance (5/5 Legacy-Free · 5/5 Ratcheted)"]
        f_dist["alfars-distributed (Clean Declarative Wave & Mining Snapshots)"]
        f_lab["alfars-lab (TushareLakeHooks · Zero alfars-mine · 0 LegacySessionSlots)"]
        f_l3leaf["alfars-audit · alfars-warehouse (Zero alfars-data) · alfars-mine"]
        f_dist --> f_lab
        f_dist --> f_l3leaf
        f_lab --> f_l3leaf
    end

    subgraph L2["L2 Pure Compute & Analytics (7/7 Legacy-Free · 7/7 Ratcheted)"]
        f_expr["alfars-expr (Sole L2 alfars-data Reader · Polished <= 1550 LOC)"]
        f_pure["alfars-strat · alfars-risk -> alfars-book -> alfars-portfolio -> alfars-executor · alfars-diag (All Zero alfars-data)"]
    end

    subgraph L1["L1 Physical IO Siblings (alfars-data ⊥ alfars-persistence · 2/2 Legacy-Free · 2/2 Ratcheted)"]
        subgraph DATA["alfars-data (21st/21 Ratchet · #![forbid(unsafe_code)] · 0 SCC · <= 1500 LOC · --lib CI)"]
            d_schema["schema (Pure Leaf: types, canonical, registry, gateway, master)"]
            d_store["storage (fs_read O_NOFOLLOW, io, parquet_filter, sources/{csv, parquet, clickhouse, tushare/*}, archive, store, config)"]
            d_panel["panel (dataspec/{types, spec, table_*, dsl_*, assemble, memory_env}, align/{common, joins_*, pit_kernels, quarterly}, core, dense)"]
            d_feed["feed (stream, pool [Fail-Closed RwLock], prices)"]
            d_store --> d_schema
            d_panel --> d_store
            d_panel --> d_schema
            d_feed --> d_panel
            d_feed --> d_store
            d_feed --> d_schema
        end
        f_pers["alfars-persistence (Exclusive lz4/winsafe/zeroize · 0 Single-File Dirs · <= 1550 LOC)"]
    end

    subgraph L0["L0 Platform-Agnostic Primitives (3/3 Legacy-Free · 3/3 Ratcheted)"]
        f_l0["alfars-core (Sha256Sink/Time/Codec) <- alfars-contracts (Zero legacy/) · alfars-finmath"]
    end

    subgraph GUARD["Permanent tools/check_policy.py Invariants"]
        g_rules["21/21 Strict Lint Ratchet · Zero legacy/ or ::legacy:: · Zero mod.rs / #[path] / pub use * / Single-File Dirs"]
    end

    L4 --> L3
    L4 --> L2
    L4 --> L1
    L3 --> L2
    L3 --> L1
    f_expr --> DATA
    L2 --> L0
    L1 --> L0
    GUARD -.-> L4
    GUARD -.-> L1
```

- **Fix All `8` Security, FS & Concurrency Defects**:
  1. Delete UB `dotenv::dotenv()` (`storage/sources.rs:3264, 3322`), drop `dotenv` from `alfars-data` and root `Cargo.toml`, and remove `RUSTSEC-2021-0141` from `deny.toml`.
  2. Cap ClickHouse HTTP response body size in `storage/sources/clickhouse.rs:718` via bounded chunked streaming (fail-closed `DataError::ResourceLimit`).
  3. Enforce `validate_ch_ident` / `validate_ch_table_ident` consistently across both `ClickHouseBatchSource` (`storage/sources.rs`) and `storage/sources/clickhouse.rs`.
  4. Replace PID-only temp-file races (`storage/sources/tushare/hive.rs:399, 461`) with unique `pid + AtomicU64` nonces, `create_new(true)` (`O_EXCL`), flush/sync, RAII cleanup, and atomic rename.
  5. Replace `uuid::Uuid::new_v4()` (`storage/sources/clickhouse.rs:813`) with `pid + AtomicU64`, harden cache writes (`storage/sources/clickhouse.rs` & `panel/dataspec/assemble.rs`), and migrate all `15` core `sha2` files to L0a `Sha256Sink`/`Sha256Hex` — dropping **`uuid`** and **`sha2`** from `alfars-data/Cargo.toml`.
  6. Route config, `.env` password lookup, state, and cache-metadata file reads through shared core `storage::fs_read::read_regular_nofollow` (bounded `O_NOFOLLOW` + regular-file check via `rustix` on Unix / `cap-std`+`cap-fs-ext` on Windows).
  7. Remove `read_infallible` / `write_infallible` (`PoisonError::into_inner`) in `feed/pool.rs:15–20` and fail closed with `Err(DataError::Internal { .. })` on poisoned locks across core `alfars-data`.
  8. Sanitize `testkit.rs` (`15` `.expect()` calls & hardcoded local-data assumptions).
- **Dissolve All `3` Core File-Level SCC Cycles & Split Oversized Files (`≤ 1,500` Prod LOC)**:
  - Break `panel::align::{joins ↔ joins_*}` by extracting shared alignment/key helpers into leaf `panel/align/common.rs`.
  - Break `panel::dataspec::{table ↔ table_arrow}` into strictly acyclic `table_arrow ← table` (or shared `table_types` leaf).
  - Break `panel::dataspec::{dsl, dsl_parse, spec} ↔ storage::sources::clickhouse` by moving ClickHouse table spec types into `storage::sources::clickhouse` (or a pure `schema` leaf) and separating `dataspec` AST types from DSL compilation/evaluation.
  - Split all `13` core `alfars-data` files `> 1,400` prod LOC (plus promoted Tushare modules `> 1,500` prod LOC) into balanced Rust 2024 sibling files (`≤ 1,500` prod LOC, `0` single-file subdirs, `0` cycles).
- **Lock `21st / 21` `[strict_lint_ratchet]` & Revive `alfars-data --lib` CI**:
  - Honestly eliminate all `12` `unreachable_pub`, `7` `unused_self`, `35` core `expect_used`, and `64` bare `#[allow]` attributes; add all `7` `[strict_lint_ratchet]` lints to `crates/alfars-data/src/lib.rs` under `#![forbid(unsafe_code)]` and enroll `"crates/alfars-data/src/lib.rs"` in `tools/policy.toml` (**`21/21` = 100% of workspace**).
  - Repair all `40` stale post-ADR-008 `--lib` test import/borrow errors, convert/gate all `42` local-data/ClickHouse test blockers cleanly (synthetic temp fixtures or explicit `#[ignore = "..."]`), and add `-p alfars-data` to `cargo test ... --lib` in `Makefile` and `.github/workflows/ci.yml`.

### 5. Stage 4 — Workspace-Wide File Granularity Polish & Structural Hygiene Gate (D5)

Polish every remaining non-legacy crate across the workspace so **all `21/21` crates** satisfy `0` single-file subdirectories and `≤ 1,550` production LOC per file:

- **Eliminate All `7` Single-File Subdirectories**:
  - **Group A — Flatten (`3`)**: `crates/alfars-contracts/src/alpha/` (inline `pub mod signal` in `alpha.rs`, `~219` LOC), `crates/alfars-book/src/controls/` (merge `fill_bound.rs` into `controls.rs`, `~846` LOC), `crates/alfars-persistence/src/atomic/` (merge `lock.rs` into `atomic.rs`, preserving path re-exports, `~1,079` prod LOC).
  - **Group B — Split Giant Parent Alongside Existing Child (`4`)**: `crates/alfars-expr/src/eval/` (`eval.rs` `4,973` prod), `crates/alfars-executor/src/intraday/` (`intraday.rs` `2,504` prod), `crates/alfars-executor/src/nav_account/` (`nav_account.rs` `1,438` prod beside `t2_slice.rs`), `crates/alfars-persistence/src/fs/windows/` (`windows.rs` `2,275` prod).
- **Split All Remaining `> 1,600`-Prod-LOC Files Across Non-`alfars-data` Crates (`14` Files; Completing All `22` Workspace-Wide)**:
  - `alfars-expr` (`6`): `eval.rs` (`4,973`), `kernels/ts.rs` (`4,114`), `operator.rs` (`2,801`), `parser.rs` (`2,167`), `checked.rs` (`1,862`), `kernels/cs.rs` (`1,775`).
  - `alfars-warehouse` (`4`): `store.rs` (`3,293`), `declarative.rs` (`2,880`), `types.rs` (`2,802`), `parquet_io.rs` (`2,049`).
  - `alfars-persistence` (`2`): `fs/windows.rs` (`2,275`), `checkpoint/local.rs` (`1,740`).
  - `alfars-executor` (`1` + `nav_account.rs` Group B): `intraday.rs` (`2,504`).
  - `alfars-lab` (`1`): `execution/intraday.rs` (`1,619`).
- **Permanent Structural Hygiene Check (`tools/check_policy.py`)**:
  - Enforce zero `mod.rs`, zero `#[path]`, zero `pub use *`, zero single-file `crates/*/src/**` subdirs, and zero `legacy/` or `::legacy::` across all `21` crates on every `make policy` / CI run.

### 6. Cross-Workspace Disposition (`Replace-Don't-Append`) (D6)

| Disposition | Capability & Baseline Source | Target / Owning Crate | Architectural Rationale |
|---|---|---|---|
| **Promote In Place (Stage 1)** | `security_code_history`, `mining_snapshot`, active Tushare-lake core subset (`universe`, `universe_listing`, `official_industry`, `legacy_industry`, `factor_state`, `backup_listings`, `daily_styles`, `daily_style_history`, `research_index`, `pit_neutral_snapshots`, slimmed PIT helpers) | Clean `alfars-data::storage::sources::tushare::*` | Preserves 100% of active PIT universe, Shenwan industry, tradable-state, daily-style, and distributed mining snapshot functionality while draining all `3` root legacy consumers. |
| **Promote / Rewire L3 Seams (Stage 1)** | `load_factor_warehouse_config`, `derive_cn_daily_research_scope_id`, `derive_canonical_factor_definition_id`, core `AlfarsLab` warehouse/universe accessors; `wave.rs` admission onto `DeclarativeFactorWarehouse` + `run_declarative_test_batch` + `alfars_mine::derive_gp_seed`; `~110` LOC `DirectedMineCandidate` helpers | Core `alfars-lab` & `alfars-distributed` | Breaks the last L3 dependency on `alfars_lab::legacy::{task_graph, factor_warehouse, local_mine_legacy}` and deletes zero-caller `admit_mining_wave`. |
| **Delete Directly (Stage 2)** | All `10` remaining `crates/*/src/legacy*` trees (`118` files / `176,639` LOC), `LegacySessionSlots`, `lgbm::legacy_origin`, `nav_account` legacy hooks, legacy-only tests, dead/legacy crate deps (`crc32fast`, `rand`, `approx`, `proptest`, dev `lz4`/`zip`/`parquet`, `alfars-mine` in `lab`, `alfars-data` in `diag`/`executor`/`warehouse`, `alfars-executor` in `diag`) | Direct delete + permanent zero-legacy guard in `tools/check_policy.py` | Achieves **21/21 legacy-free crates**, sheds `~150k+` net LOC, and decouples `6/7` L2 crates + `alfars-warehouse` completely from L1 `alfars-data`. |
| **Harden, Split & Ratchet (Stage 3)** | `alfars-data` `8` security/FS/concurrency defects (`-dotenv` / `-RUSTSEC-2021-0141`, `-uuid`, `-sha2`, `O_NOFOLLOW`, bounded HTTP, `O_EXCL` atomic temp files, fail-closed `Pool` locks), `3` SCC cycles, `13` files `> 1,400` prod LOC, strict-lint debt, `40` stale `--lib` test errors & `42` env blockers | Clean acyclic `alfars-data` (`≤ 1,500` prod LOC/file) + **`21st / 21`** `[strict_lint_ratchet]` + `--lib` CI | Completes **100% workspace `[strict_lint_ratchet]`** and closes the final Rust `--lib` CI blind spot. |
| **Polish & Guard (Stage 4)** | `7` single-file subdirs (`3` flatten + `4` split giant parent) + `14` remaining `> 1,600`-prod-LOC files across `5` non-`alfars-data` crates | Balanced Rust 2024 layout (`0` single-file dirs, `≤ 1,550` prod LOC/file across all `21` crates) + permanent hygiene check | Guarantees uniform navigability and prevents monolithic or Rust-2018 regressions across the entire workspace. |
| **Retire & Close Out (Stage 5)** | All `specifications/*/legacy.md` tombstones, `_core.abi3.so` wheel rebuild, and all living architecture/specification/workflow docs | Clean v1.0 documentation & verified `make check && make test && make demo` | Aligns code, CI, wheel artifacts, and living docs at 100% zero-legacy, 100% ratcheted parity. |

### 7. Non-Negotiable Structural Invariants (D7)

1. **100% Zero-Legacy Workspace (`21/21` Crates)**: Zero `crates/*/src/legacy.rs`, zero `crates/*/src/legacy/` directories, zero `::legacy::` imports, and `0` rules in `[architecture.legacy_quarantine]`, `legacy_internal_seams`, and `legacy_forbid_inherent_impls` — permanently enforced by `tools/check_policy.py`.
2. **100% Strict-Lint Ratchet Coverage (`21/21` Crates)**: Every crate in the workspace (`alfars-data` as `21st / 21`) enforces all `7` `[strict_lint_ratchet]` lints (`unreachable_pub`, `unused_crate_dependencies`, `clippy::expect_used`, `clippy::print_stdout`, `clippy::print_stderr`, `clippy::unused_self`, `clippy::allow_attributes_without_reason`), with `#![forbid(unsafe_code)]` on `18/21` crates and strictly `3` audited `unsafe` files workspace-wide.
3. **Hardened Acyclic L1 `alfars-data` & Offline `--lib` CI**: `alfars-data` has `0` file-level SCC cycles, `0` `dotenv`/`uuid`/`sha2` dependencies (retiring `RUSTSEC-2021-0141`), fail-closed `RwLock` and bounded `O_NOFOLLOW`/HTTP/atomic-temp handling, `alfars-data ⊥ alfars-persistence` intact, and full `-p alfars-data --lib` enrolled in `Makefile` & CI.
4. **Uniform Rust 2024 Granularity Across All `21/21` Crates**: `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` single-file subdirectories under `crates/*/src/**`, and every production Rust file strictly `≤ 1,550` LOC (`≤ 1,500` in `alfars-data`), permanently enforced by `tools/check_policy.py`.
5. **Zero Silent Behavioral Regressions**: All `32` CI Python suites (including independent math/governance oracles), all `21` Rust crate `--lib` and `--test '*'` suites, `make policy`, `make demo`, and `cp311-abi3` wheel verification pass cleanly after closeout.

## Alternatives Rejected

- **Keeping a slim permanent `legacy/` compatibility layer in `alfars-data` and `alfars-lab`**: Preserves cross-layer manifest bloat (`alfars-data` inside `diag`/`executor`/`warehouse`, `alfars-mine` and Linux `zip`/`crc32fast` inside `lab`), forces `tools/policy.toml` to carry 450+ lines of quarantine machinery indefinitely, and splits ownership between two competing Tushare/warehouse implementations. Promoting the exact caller-backed active primitives cleanly and deleting the remaining `~150k+` LOC eliminates the dual maintenance surface forever.
- **Re-implementing Tushare PIT universes, Shenwan industry history, and portable mining snapshots from scratch instead of promoting the battle-tested modules**: Risks subtle PIT cutoff, code-change history, or SHA-256 manifest-digest regressions across live `lab.universe.*`, `lab.opt.daily_styles*`, and distributed worker verification. Promoting the verified modules directly into clean `alfars-data::storage::sources::tushare::*` and splitting oversized files preserves bit-for-bit PIT and hash parity.
- **Wiring `alfars-data` onto `alfars-persistence` for `O_NOFOLLOW` config reads**: Violates the locked `alfars-data ⊥ alfars-persistence` L1 sibling independence invariant (`tools/policy.toml [architecture.independent_siblings]`). Keeping a minimal `storage/fs_read.rs` leaf backed by `alfars-data`'s existing `rustix` / `cap-std` / `cap-fs-ext` allowlist preserves clean L1 orthogonality.
- **Leaving `alfars-data --lib` out of CI or blanket-ignoring the whole test module**: Leaves `46` core files (`41,580` prod LOC) without unit-test regression protection in CI. Fixing the `40` stale post-ADR-008 imports and converting/gating only the `42` genuinely external-data/ClickHouse tests restores real offline unit coverage.
- **Deferring non-`alfars-data` file granularity polish (`7` single-file subdirs and `14` files `> 1,600` prod LOC) to an open-ended ADR-025**: Leaving `4,973`-LOC `eval.rs` and `3,293`-LOC `store.rs` unsplit prevents enabling a permanent workspace-wide structural hygiene guard in `tools/check_policy.py`. Finishing granularity polish in Stage 4 allows the policy guard to lock the entire 21-crate workspace in a single coherent milestone.

## Staged Vertical Implementation Roadmap (Stages 1–5 — Planned)

Implementation executes across five vertical stages governed by the caller-first specification ([`docs/developer/specifications/l1/alfars-data-zero-legacy-and-polish.md`](../specifications/l1/alfars-data-zero-legacy-and-polish.md)), keeping `make check`, `make test`, and `make demo` green after every stage:

| Stage | Scope | Verifiable Exit Criteria |
|---|---|---|
| **Stage 1: Promote Active Core Primitives & Drain All `3` Root Consumers** | Promote `security_code_history`, `mining_snapshot`, active Tushare-lake core subset (`universe`, `universe_listing`, `official_industry`, `legacy_industry`, `factor_state`, `backup_listings`, `daily_styles`, `daily_style_history`, `research_index`, `pit_neutral_snapshots`, slimmed PIT helpers) into clean `alfars-data::storage::sources::tushare::*`; rewire `alfars-lab/src/session/tushare_hooks.rs`; promote clean `alfars-lab` warehouse/scope/definition helpers; rewire `alfars-distributed` (`9` files, `wave.rs` → `DeclarativeFactorWarehouse` + `run_declarative_test_batch` + `alfars_mine::derive_gp_seed`, delete zero-caller `admit_mining_wave`, relocate `~110` LOC `DirectedMineCandidate` helpers). | **`0` non-legacy files anywhere in the workspace import `::legacy::`**; `alfars-distributed` (`4 → 0` allowlists), `alfars-data` (`1 → 0` internal seams), and `alfars-lab` core `tushare_hooks.rs` fully drained; `make check`, `make test`, `make demo` green. |
| **Stage 2: Ten-Crate Domino Deletion, Manifest Diet & Zero-Legacy Guard** | Delete all `10` `crates/*/src/legacy*` trees (`118` files / `176,639` baseline LOC), dead core legacy scaffolding (`LegacySessionSlots`, `lgbm::legacy_origin`, `nav_account` legacy hooks, rename `TushareLegacyHooks` → `TushareLakeHooks`), and legacy-only tests (`5` int + `8+` unit); execute cascading manifest diet across `6` crates + root `Cargo.toml` (`-crc32fast`, `-rand`, `zip = ["alfars-cli"]`); clear `tools/policy.toml` legacy tables (`25 → 0`) and activate permanent zero-legacy guard in `tools/check_policy.py` + `test_policy_guard.py`. | **`21/21` crates 100% legacy-free** (`0` `legacy/` files, `0` quarantine rules); `6/7` L2 crates + `alfars-warehouse` have zero `alfars-data` dep; `alfars-lab` drops `alfars-mine` + Linux `zip`/`crc32fast`; `tools/check_policy.py`, `make check`, `make test`, `make demo` green. |
| **Stage 3: L1 `alfars-data` Hardening, SCC Dissolution, `21st / 21` Ratchet & `--lib` CI** | Fix all `8` security/FS/concurrency bugs (`-dotenv`/`-RUSTSEC-2021-0141`, `-uuid`, `-sha2`, bounded ClickHouse HTTP & SQL ident validation, `O_EXCL` atomic temp files, `O_NOFOLLOW` `fs_read`, fail-closed `Pool` locks, clean `testkit.rs`); break all `3` core SCC cycles; split all oversized files (`≤ 1,500` prod LOC, `0` single-file dirs); fix all strict-lint debt (`12` `unreachable_pub`, `7` `unused_self`, `35` core `expect_used`, `64` bare `#[allow]`) and lock `crates/alfars-data/src/lib.rs` as **`21st / 21`** `[strict_lint_ratchet]`; fix `40` stale `--lib` test errors, gate `42` env tests, enroll `-p alfars-data --lib` in `Makefile` & CI. | **`21/21` `[strict_lint_ratchet]` (100% of workspace)**; `alfars-data` has `0` SCC cycles, max prod `≤ 1,500` LOC, `0` `dotenv`/`uuid`/`sha2` deps; `cargo test -p alfars-data --lib` passes offline in CI; `make check`, `make test`, `make demo` green. |
| **Stage 4: Workspace-Wide File Granularity Polish & Structural Hygiene Gate** | Flatten `3` Group A single-file subdirs (`alfars-contracts/src/alpha/`, `alfars-book/src/controls/`, `alfars-persistence/src/atomic/`); split `4` Group B single-file-subdir monoliths + all `14` remaining `> 1,600`-prod-LOC files across `alfars-expr` (`6`), `alfars-warehouse` (`4`), `alfars-persistence` (`2`), `alfars-executor` (`1` + `nav_account`), and `alfars-lab` (`1`); add permanent structural hygiene gate (`0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` single-file subdirs, `0` `legacy/`) to `tools/check_policy.py` + `test_policy_guard.py`. | **All `21/21` crates have `0` single-file subdirs and every production file `≤ 1,550` LOC**; permanent structural hygiene & zero-legacy gates green in `tools/check_policy.py`; `make check`, `make test`, `make demo` green. |
| **Stage 5: Final Workspace Closeout** | Rebuild `_core.abi3.so` & verify `cp311-abi3` wheel; retire all `specifications/*/legacy.md` tombstones; close out living docs (`ADR-024`, `l1/alfars-data.md`, `overview.md`, `verification-and-oracles.md`, `engineering-workflow.md`, `READMEs`, `AGENTS.md`); execute full `make check && make test && make demo`. | Full `make check`, `make test` (`21/21` `--lib` + integration + `32` CI Python suites), `make demo`, `cargo deny check`, and `cp311-abi3` wheel build green with zero stale legacy documentation. |

## Consequences

- **Expected Benefits**:
  - Eliminates **`~150k+` net LOC** of quarantined legacy code, shrinks compile times and workspace dependency graphs (`-crc32fast`, `-rand`, `-dotenv`, `-RUSTSEC-2021-0141`, zero `alfars-data` in `6/7` L2 crates & `alfars-warehouse`), and removes `~550` lines of temporary quarantine tables from `tools/policy.toml`.
  - Achieves **100% (`21/21`) workspace `[strict_lint_ratchet]` coverage**, closes `8` real security/UB/concurrency defects in L1 `alfars-data`, and brings `alfars-data --lib` into offline CI.
  - Produces a uniformly navigable Rust 2024 codebase (`0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` single-file subdirs, `0` production files `> 1,550` LOC) backed by mechanical policy guards against structural regression.
- **Trade-offs & Risks**:
  - **Distributed wave admission migration (`wave.rs` → `DeclarativeFactorWarehouse`)**: Replacing legacy `TaskGraph`/`FactorBatchTaskRequest` execution with `run_declarative_test_batch` changes internal coordinator admission mechanics while keeping the public `MiningWaveAdmissionSummary` Python/Rust contract stable; mitigated by preserving `test_distributed_core.py` and coordinator integration tests throughout Stage 1.
  - **Tushare PIT promotion scope**: Promoting the active Tushare-lake subset into `alfars-data::storage::sources::tushare` temporarily retains `calamine` for read-only legacy `.xls` Shenwan classification inputs until official classifications standardize on Parquet/CSV (documented explicitly as a bounded future extension rather than unguarded legacy sprawl).
  - **Wide file moves in Stage 4**: Splitting `14` large files across `5` crates touches many internal paths; mitigated by preserving every public crate-root re-export path verbatim (`0` breaking public API changes) and validating `make check && make test` after each crate batch.

### Verified Baseline (`272e37a`) vs. Target Final State (ADR-024 Stages 1–5)

| Metric | Verified Baseline (`272e37a`) | Target Final State (ADR-024 Complete) |
|---|---|---|
| **Legacy Footprint & Policy Rules** | `10` crates with `legacy/` (`118` files / `176,639` LOC); `3` production root consumers; `25` quarantine rules (`4` `[]`), `1` internal seam (`4` files), `9` dirs / `451` types in `legacy_forbid_inherent_impls` | **`0` `legacy/` files (`21/21` crates 100% legacy-free)**; `0` `::legacy::` imports; **`0` quarantine rules**; permanent zero-legacy guard in `tools/check_policy.py` |
| **Strict-Lint Ratchet & Unsafe Audit** | **`20/21`** crates locked (`alfars-data` sole unlocked crate: `12` `unreachable_pub`, `7` `unused_self`, `35` core `expect_used`, `64` bare `#[allow]`); `3` audited `unsafe` files | **`21/21` (100% of workspace)** locked under 7/7 `[strict_lint_ratchet]`; `#![forbid(unsafe_code)]` on `18/21` crates (`3` audited `unsafe` files unchanged) |
| **L1 `alfars-data` Security, Cycles & CI** | `3` file-level SCC cycles; `13` core files `> 1,400` prod LOC; `8` security/FS/concurrency bugs (`dotenv` UB / `RUSTSEC-2021-0141`, `uuid`, `sha2`, PID-only temps, raw `std::fs`, `Pool` poison recovery); `--lib` excluded from CI (`40` stale errors + `42` env blockers) | **`0` SCC cycles**; max prod `≤ 1,500` LOC; **`8/8` bugs fixed** (`-dotenv`/`-RUSTSEC-2021-0141`, `-uuid`, `-sha2`, `O_NOFOLLOW`, bounded HTTP, `O_EXCL` atomics, fail-closed `Pool`); **`-p alfars-data --lib` enrolled in CI** |
| **Cascading Workspace Manifests** | `alfars-data` in `diag`/`executor`/`warehouse`; `alfars-mine` + Linux `zip`/`crc32fast` in `lab`; `crc32fast`/`rand`/`dotenv` in root `Cargo.toml`; `approx`/`proptest`/`rand`/`lz4`/`zip` in `alfars-data` dev-deps | `6/7` L2 crates + `alfars-warehouse` zero-`alfars-data`; `alfars-lab` `20/2` cross-platform deps; `-crc32fast`, `-rand`, `-dotenv` workspace-wide; `zip = ["alfars-cli"]` & `lz4 = ["alfars-persistence"]` exclusive |
| **Workspace File Granularity (All 21 Crates)** | `7` single-file subdirectories (`3` Group A + `4` Group B); **`22` non-legacy files `> 1,600` prod LOC** across `6` crates (max `eval.rs` `4,973` prod LOC) | **`0` single-file subdirectories**; **`0` production files `> 1,600` LOC** (every prod file `≤ 1,550` LOC across all `21/21` crates); permanent structural hygiene guard in `tools/check_policy.py` |
