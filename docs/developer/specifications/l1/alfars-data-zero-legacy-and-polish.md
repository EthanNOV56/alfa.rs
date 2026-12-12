# Workspace Zero-Legacy Elimination, L1 `alfars-data` Hardening & Granularity Polish Specification

> Layer: **L1 Data-Plane (`alfars-data` · Target 100% Legacy-Free · `21st / 21` Strict Lint Ratchet)** + **Workspace-Wide Zero-Legacy & Granularity Polish (All 21 Crates)** · Architecture: [alfars-data.md](../../architecture/modules/l1/alfars-data.md) · Governing ADR: [ADR-024](../../decisions/ADR-024-workspace-zero-legacy-data-strict-lint-and-granularity.md)

This caller-first specification defines the exact Stage 1 active-primitive promotions and root-consumer drainage, Stage 2 ten-crate domino deletion and cascading manifest diet, Stage 3 L1 `alfars-data` security/FS/concurrency remediation, SCC dissolution, monolith decomposition, **`21st / 21`** `[strict_lint_ratchet]` lock and `--lib` CI revival, Stage 4 workspace-wide single-file-directory and `> 1,600`-production-LOC granularity polish + permanent `tools/check_policy.py` structural invariants, and Stage 5 closeout criteria.

Companion L1 `alfars-data` domain specifications:
- [alfars-data/schema.md](alfars-data/schema.md) — Core leaf metadata, field catalog, registry, quality gate, and trimmed master.
- [alfars-data/storage.md](alfars-data/storage.md) — Read-only physical I/O, truncation filter, archive, config, and uniform source adapters.
- [alfars-data/panel.md](alfars-data/panel.md) — Declarative `DataSpec`, multi-table PIT alignment, and canonical `(T × N)` panels.
- [alfars-data/feed.md](alfars-data/feed.md) — Unified `MarketFeed`, working `Pool`, and `DataPool` price query surface.

---

## 1. Stage 1: Caller-First Promotion & Root-Consumer Drainage (`3 → 0` Root Consumers)

At commit `272e37a`, all four L4 crates (`alfars`, `alfars-server`, `alfars-cli`, `alfars-py`) have **`0`** `::legacy::` imports. Exactly **`3`** non-legacy production root consumers sustain the workspace's remaining `118`-file / `176,639`-LOC legacy graph. Stage 1 drains all three to **`0`** `::legacy::` references via strictly caller-backed promotions.

### 1.1 Root Consumer #1 (`alfars-data` `4` Internal Seams) & Active Tushare-Lake Core Promotion

Promote the strictly caller-backed active Tushare-lake and portable mining modules out of `crates/alfars-data/src/legacy/research/` into clean **`crates/alfars-data/src/storage/sources/tushare/`** (zero intra-legacy imports, zero `crate::legacy::*` back-edges):

| Promoted Core Module (`crates/alfars-data/src/storage/sources/tushare/`) | Baseline Source & Prod LOC | Exact Core Types / Functions Retained | Verified Active Production Callers |
|---|---|---|---|
| `pit_helpers.rs` *(slimmed PIT helpers)* | Slimmed from `legacy/execution/account_market.rs` (`~220` prod LOC) | `PitSnapshotConfig`, `pit_config`, `compact_cutoff`, `observed_at_micros`, `full_pit_snapshot`, `required_pit_snapshot`, `suspended_symbols_at_close` *(file-open `read_regular_nofollow` lives in core `storage/fs_read.rs`)* | Promoted `tushare/{universe, universe_listing, factor_state, backup_listings, daily_styles, daily_style_history, pit_neutral_snapshots}.rs` |
| `security_code_history.rs` *(split `≤ 1,500` in Stage 3)* | `legacy/research/security_code_history.rs` (`1,803` prod; `0` intra-legacy deps) | `SecurityCodeHistory`, `SecurityCodeHistorySnapshot`, `ACQUISITION_MAX_BYTES`, `load_security_code_history`, `hash_context`, `validate_context_axis`, `snapshot_bytes`, `inclusive_research_cutoff` | Eliminates all **`4` `alfars-data` `legacy_internal_seams`**: `panel/core.rs:745, 1060, 1148`, `schema/types.rs:1237`, `storage/config.rs:919, 1074, 1090, 1117, 1599, 1604`, `storage/sources/tushare/source.rs:213, 292`; plus promoted `universe`, `factor_state`, `daily_styles`, `pit_neutral_snapshots` |
| `mining_snapshot.rs` *(split `≤ 1,500` in Stage 3)* | `legacy/research/mining_snapshot.rs` (`1,617` prod; `0` intra-legacy deps) | `MiningDataSnapshotId`, `MiningDataSnapshotManifest`, `MiningDataSnapshotMember`, `MiningDataSnapshotRequest`, `MiningDateImage`, `MiningDateImageRole`, `MiningSnapshotMemberSource`, `MiningTaskDataView`, `TUSHARE_HIVE_DAILY_*_SHA256` | `alfars-distributed/src/{authority, coordinator, coordinator/lifecycle, coordinator/snapshot, coordinator/wave, task_exec, types, worker}.rs` |
| `universe.rs` *(split `≤ 1,500` in Stage 3)* | `legacy/research/universe.rs` (`3,012` prod) | `UniverseLake`, `UniverseDefinition`, `ResolvedUniverseSelection`, `UniverseError`, `ShenwanLevel`, `exclude_is_valid` | `alfars-lab/src/session/tushare_hooks.rs:15–17`; `alfars-distributed/src/coordinator/snapshot.rs:87` |
| `universe_listing.rs` | `legacy/research/universe_listing.rs` (`341` prod) | `daily_listing_dates` + slimmed listing-file inspection helpers (decoupled from `factor_coverage`/`lake_lock` via `storage::fs_read` + `tushare::state`) | `alfars-lab/src/session/tushare_hooks.rs:20` |
| `official_industry.rs` & `legacy_industry.rs` | `legacy/research/{official_industry, legacy_industry}.rs` (`221` + `10` prod) | `OfficialHistory`, `RETIRED_SW2014` legacy industry mappings consumed by `UniverseLake` | `tushare/universe.rs` (`ShenwanLevel` industry queries) |
| `factor_state.rs` *(split `≤ 1,500` in Stage 3)* | `legacy/research/factor_state.rs` (`2,684` prod) | `MarketTradableState`, `ParticipationState`, `StateBenchmark`, `VersionedPanelInput`, `StablePanelVersion`, daily tradable-state resolver | `alfars-lab/src/session/tushare_hooks.rs:19–20, 284, 336` (`daily_tradable_state`) |
| `backup_listings.rs` | `legacy/research/backup_listings.rs` (`401` prod) | Backup IPO/delisting observation readers consumed by `factor_state` & `daily_styles` | `tushare/{factor_state, daily_styles}.rs` |
| `daily_styles.rs` & `daily_style_history.rs` | `legacy/research/{daily_styles, daily_style_history}.rs` (`802` + `1,291` prod) | `DailyStyleInput` & daily Barra/CN style-descriptor input builders (decoupled from `factor_inputs`/`factor_coverage` via minimal file-read helpers) | `alfars-lab/src/session/tushare_hooks.rs:130` (`daily_style_input`) |
| `research_index.rs` | `legacy/research/research_index.rs` (`190` prod) | Research index metadata & benchmark-constituent reader helpers | `tushare/{universe, factor_state, daily_styles}.rs` |
| `pit_neutral_snapshots.rs` *(split `≤ 1,500` in Stage 3)* | `legacy/research/pit_neutral_snapshots.rs` (`1,726` prod) | `PitSourceIdentity`, `BenchmarkUniverseSnapshot`, `BenchmarkWeightSnapshot`, `IndustryMembershipSnapshot` | `tushare/{universe, official_industry}.rs` |
| `env_ext.rs` *(clean core `AssembledDataEnv` Tushare-lake methods)* | Replaces active subset of `LegacyResearchEnvExt` (`6` active methods only; `20` unused legacy methods deleted!) | Clean inherent methods on `AssembledDataEnv` (or core `TushareLakeExt`): `strict_tushare_root`, `universe_lake_as_of`, `daily_tradable_state`, `daily_style_input`, `mining_data_snapshot`, `open_mining_data_member`, `mining_task_data_view` | `alfars-lab/src/session/tushare_hooks.rs` (`4` calls); `alfars-distributed/src/coordinator/{snapshot, wave}.rs` (`3` calls) |

**Explicitly NOT Promoted (Deleted in Stage 2 — Zero Non-Legacy Callers)**:
- `legacy/execution/{account_market [bulk], lob_replay, portfolio_pricing}.rs` (`9,356` LOC).
- `legacy/research/{factor_inputs, factor_coverage [bulk], label_evidence, local_mine_inputs, daily_style_projection, share_exchange, share_scale, termination_notice, lake_lock}.rs` (`12,000+` LOC).
- All `20` uncalled `LegacyResearchEnvExt` methods (`research_benchmark_dependencies`, `daily_style_history`, `daily_style_projection_history`, `daily_style_suspensions`, `daily_factor_coverage*`, `verify_daily_factor_coverage`, `materialize_daily_factor_inputs`, `materialize_research_execution_inputs*`, `daily_state_listing_allocation`, `daily_tradable_state_under_lease`, `local_mine_*`, `share_exchange_snapshot`, `daily_share_scale`, `termination_notice_snapshot`, `universe_lake`).

### 1.2 Root Consumer #2 (`crates/alfars-lab/src/session/tushare_hooks.rs`)

Rewire `crates/alfars-lab/src/session/tushare_hooks.rs` lines `15–21`, `100`, `130`, `336` directly onto clean `alfars_data::storage::sources::tushare::*`:
- `alfars_data::storage::sources::tushare::universe::{ShenwanLevel, UniverseDefinition, UniverseError, UniverseLake, exclude_is_valid}`
- `alfars_data::storage::sources::tushare::{DailyStyleInput, MarketTradableState, ParticipationState, StablePanelVersion, StateBenchmark, VersionedPanelInput, daily_listing_dates}`
- Inherent `AssembledDataEnv::{strict_tushare_root, universe_lake_as_of, daily_tradable_state, daily_style_input}` (replacing `LegacyResearchEnvExt`).
- Preserves **100%** of live Python/Rust `lab.universe.{define, members}`, `lab.backtest`, `lab.factor.postprocess(industry=...)`, and `lab.opt.{daily_styles, daily_styles_many, pure_style_portfolios}` behavior with **`0`** `::legacy::` imports.

### 1.3 Root Consumer #3 (`crates/alfars-distributed/src/` `9` Files, `4 → 0` Allowlists)

#### A. Clean L3 `alfars-lab` Core Promotions (`crates/alfars-lab/src/`)

| Promoted Core Symbol (`alfars-lab`) | Baseline Source | Exact Contract & Zero-Legacy Implementation | Verified Production Callers |
|---|---|---|---|
| `load_factor_warehouse_config(path: &Path) -> Result<Option<(FactorWarehouseConfig, FactorResearchProfile)>, LabError>` | `legacy/factor_warehouse/research.rs:480` → `governance/research_profile.rs` | Bounded `O_NOFOLLOW` TOML parsing via L1 `alfars-persistence` + clean `FactorWarehouseConfig` & `FactorResearchProfile::validate()`; zero legacy types | `crates/alfars-distributed/src/runtime.rs:107` |
| `derive_cn_daily_research_scope_id(selection: &ResolvedUniverseSelection, market: &str) -> Result<FactorResearchScopeId, LabError>` | `legacy/factor_warehouse/research.rs:1843` → `governance/research_profile.rs` | Uses promoted clean `alfars_data::storage::sources::tushare::universe::ResolvedUniverseSelection` + L0a `Sha256Sink` (bit-for-bit identical digest) | `crates/alfars-distributed/src/coordinator/snapshot.rs:146` |
| `derive_canonical_factor_definition_id(expression: &str, market: &str) -> Result<(String, String), LabError>` | Replaces `legacy/local_mine_legacy/local_mine.rs:48–108` (`directed_definition` core) → `governance/declarative_warehouse.rs` (or `factors/canonical.rs`) | Parses expression with clean `alfars_expr::parse_checked_program` + `render_source` + operator closure + L0a `Sha256Sink`, preserving canonical `(definition_id, canonical_expression)` without `alfars_expr::legacy::{registry, factor_warehouse}` | `crates/alfars-distributed/src/coordinator/wave.rs` (via relocated `directed_definition`) |
| `AlfarsLab::{bind_factor_warehouse_store, factor_warehouse_store, factor_research_profile}` | `LegacyLabWarehouseExt` → core `session/state.rs` & `session/lifecycle.rs` | Stores `Option<FactorWarehouseStore>` & `Option<FactorResearchProfile>` directly on `AlfarsLab` (replacing `LegacySessionSlots` lookup) | `alfars-distributed/src/{runtime.rs:73, coordinator/lifecycle.rs:14, coordinator/snapshot.rs:31, coordinator/wave.rs:47}` |
| `AlfarsLab::{load_universes, universe_err_map, set_scheduler_checkpoint_store}` | `LegacyLabTaskGraphExt` & `LegacyLabDataExt` → core `session/lifecycle.rs` | Direct inherent methods delegating to `session/tushare_hooks.rs` (`load_universes_from_store`, `universe_err`) and storing optional scheduler `CheckpointStore` directly on `AlfarsLab`; `runtime.rs:65` calls existing core `lab.bind_data_env(data_env)` (promoted in ADR-023) | `alfars-distributed/src/{runtime.rs:65, 74; coordinator/snapshot.rs:44, 90, 116}` |

#### B. Clean `crates/alfars-distributed/src/coordinator/wave.rs` Rewiring

1. **Delete Zero-Caller `admit_mining_wave` (`wave.rs:621–975`)**:
   - Verified workspace-wide call-graph check confirms `DistributedResearchCoordinator::admit_mining_wave` has **zero** external production callers; `crates/alfars-py/src/ns/cluster.rs:312` calls exclusively `admit_mining_wave_summary`.
   - Rewrite `admit_mining_wave_summary(&mut self, lab: &mut AlfarsLab, id: &MiningWaveId) -> Result<MiningWaveAdmissionSummary, LabError>` directly on clean core `DeclarativeFactorWarehouse` + `alfars_lab::run_declarative_test_batch`:
     - Verify all snapshot members via clean `AssembledDataEnv::open_mining_data_member`.
     - Re-validate each `DirectedMineCandidate` via `directed_definition` (backed by clean `derive_canonical_factor_definition_id`).
     - Map each `DirectedMineCandidate` into a clean `DeclarativeCandidateInput` (`name`, `expression`, `universe`, `direction`, `market`, `role = FactorRole::Alpha`, tags referencing wave ID & `source_owner_id`).
     - Execute `alfars_lab::run_declarative_test_batch(lab, &candidates, &DeclarativeBatchOptions { .. })` (zero `TaskGraph`, zero `TaskSpec`, zero `RetryPolicy`, zero `FactorBatchTaskRequest`, zero `FactorBatchReport`).
     - Project the resulting `DeclarativeFactorBatchReport` cleanly into `MiningWaveAdmissionSummary`, commit the updated `MiningWaveAdmissionRecord` (with `factor_task_id: String`, dropping `alfars_lab::legacy::task_graph::TaskId` from `types.rs:700`), and emit the `WaveTransition` coordination audit record.
2. **Replace `scheduler::prepare_distributed_mine_seed` (`wave.rs:213`)**:
   - Compute deterministic discovery GP seeds directly from the snapshot's verified Train/Validation `MiningDateImage` digests + `request.deterministic_fingerprint()` + `cutoff_micros` + `generation` via clean **`alfars_mine::derive_gp_seed`** (promoted in ADR-019 Stage 2), after validating `request.test.is_none()`, `MineRunSourceDecl::Gp`, and `request.validate_operators()`.
3. **Relocate `~110` LOC `DirectedMineCandidate` Helpers into `alfars-distributed`**:
   - Move `DirectedMineCandidate`, `directed_definition`, `insert_directed_definition`, and `expand_directed_definitions` from `alfars-lab/src/legacy/local_mine_legacy/local_mine.rs:41–160` into `crates/alfars-distributed/src/types.rs` (or `coordinator/wave.rs`), backed by `alfars_lab::derive_canonical_factor_definition_id`.

#### C. File-by-File `alfars-distributed` Drainage Ledger (`9` Files, `4 → 0` Allowlists)

| `alfars-distributed` File | Baseline Legacy Imports Removed | Clean Stage-1 Replacement |
|---|---|---|
| `src/authority.rs` | `alfars_data::legacy::research::MiningDataSnapshotId`, `alfars_lab::legacy::local_mine_legacy::DirectedMineCandidate` | `alfars_data::storage::sources::tushare::mining_snapshot::MiningDataSnapshotId`, `crate::types::DirectedMineCandidate` |
| `src/coordinator.rs` | `alfars_data::legacy::research::{MiningDataSnapshotId, MiningDataSnapshotManifest}` (+ unit test legacy imports) | Promoted `alfars_data::storage::sources::tushare::mining_snapshot::*` & `crate::types::DirectedMineCandidate` |
| `src/coordinator/lifecycle.rs` | `LegacyLabWarehouseExt`, `MiningDataSnapshotManifest` | Core `AlfarsLab::factor_research_profile()`, promoted `mining_snapshot::MiningDataSnapshotManifest` |
| `src/coordinator/snapshot.rs` | `LegacyResearchEnvExt`, `MiningDataSnapshot*`, `UniverseLake`, `LegacyLabWarehouseExt`, `derive_cn_daily_research_scope_id`, `LegacyLabTaskGraphExt`, `scheduler` | Promoted `tushare::{mining_snapshot::*, universe::UniverseLake}`, core `AssembledDataEnv::mining_data_snapshot`, core `AlfarsLab::{factor_research_profile, load_universes, universe_err_map}`, core `alfars_lab::derive_cn_daily_research_scope_id` |
| `src/coordinator/wave.rs` | `LegacyResearchEnvExt`, `alfars_lab::legacy::{factor_warehouse::*, local_mine_legacy::*, task_graph::*}` | Promoted `tushare::mining_snapshot::*`, core `AssembledDataEnv::{open_mining_data_member, mining_task_data_view}`, core `alfars_mine::derive_gp_seed`, `DeclarativeFactorWarehouse` + `run_declarative_test_batch`, local `DirectedMineCandidate` helpers |
| `src/runtime.rs` | `LegacyLabWarehouseExt`, `load_factor_warehouse_config`, `LegacyLabDataExt` | Core `alfars_lab::load_factor_warehouse_config`, core `AlfarsLab::{bind_data_env, bind_factor_warehouse_store, set_scheduler_checkpoint_store}` |
| `src/task_exec.rs` | `alfars_data::legacy::research::{MiningDataSnapshot*, MiningDateImageRole, MiningSnapshotMemberSource, MiningTaskDataView}` | Promoted `alfars_data::storage::sources::tushare::mining_snapshot::*` |
| `src/types.rs` | `MiningDataSnapshotId`, `MiningDateImage`, `alfars_lab::legacy::task_graph::TaskId` | Promoted `mining_snapshot::{MiningDataSnapshotId, MiningDateImage}`, `factor_task_id: String` |
| `src/worker.rs` | `MiningDataSnapshotManifest`, `MiningDateImage` (+ test `MiningDataSnapshotId`) | Promoted `alfars_data::storage::sources::tushare::mining_snapshot::*` |

**Stage 1 Exit Invariant**: Remove all `4` `alfars-distributed` entries, `1` `alfars-data` internal seam, and `alfars-lab`'s core `tushare_hooks.rs` legacy import -> **`0` non-legacy files anywhere in the workspace import `::legacy::`**.

---

## 2. Stage 2: Ten-Crate Domino Deletion, Cascading Manifest Diet & Permanent Zero-Legacy Guard

### 2.1 Complete Ten-Crate Legacy Deletion Manifest (`118` Files / `176,639` Baseline LOC)

With `0` non-legacy consumers remaining after Stage 1, delete every `crates/*/src/legacy.rs` and `crates/*/src/legacy/` tree across all `10` legacy-bearing crates (`pub mod legacy;` removed from every `src/lib.rs`):

| # | Crate | Baseline Legacy Files | Baseline Total LOC | Core Scaffolding Deleted in Same Stage |
|---|---|---|---|---|
| **1** | `alfars-contracts` | `3` | `1,843` | None (pure `legacy/` leaf) |
| **2** | `alfars-data` | `31` | `43,041` | Active subset already promoted in Stage 1; remaining `~28k+` LOC deleted |
| **3** | `alfars-expr` | `5` | `7,773` | None |
| **4** | `alfars-strat` | `2` | `2,891` | None |
| **5** | `alfars-book` | `2` | `1,505` | None |
| **6** | `alfars-portfolio` | `4` | `2,564` | None |
| **7** | `alfars-executor` | `14` | `25,404` | Delete `SignedShareExchangeHook`, `T2ControlledEventHook`, `T2TraceHook` (`pub(crate)` hooks in `src/nav_account/t2_slice.rs`) |
| **8** | `alfars-diag` | `3` | `2,969` | None |
| **9** | `alfars-warehouse` | `5` | `17,132` | None |
| **10** | `alfars-lab` | `49` | `71,517` | Delete `LegacySessionSlots` (`src/session/{state, lab}.rs`); delete `legacy_origin` & `from_legacy_parts` (`src/modeling/lgbm.rs:210–275, 836`); rename `TushareLegacyHooks` → `TushareLakeHooks` |
| **Total** | **`10` Crates** | **`118` Files** | **`176,639` LOC** | **Net workspace deletion: `~150k+` LOC; `21/21` crates 100% legacy-free** |

### 2.2 Legacy Integration & Unit Test Disposition (`5` Integration + `10` Unit Test Files)

| Test Target | Category | Stage 2 Action |
|---|---|---|
| `crates/alfars-book/tests/public_api_contract.rs` | Integration | Remove `legacy::neutral_qp` import (`L11`) & `legacy_neutral_qp_smoke_contract` (`L614`); retain all core KKT/QP/ERC/controls contracts |
| `crates/alfars-distributed/tests/public_api_contract.rs` | Integration | Update `3` imports (`L23, L34–35`) to promoted `alfars_data::storage::sources::tushare::mining_snapshot::MiningDataSnapshotId` & core `alfars_lab::{FactorResearchProfile, ChronologicalFold, FactorDateRange}` |
| `crates/alfars-executor/tests/executor_features.rs` | Integration | Delete legacy-only `serial_matrix` integration test (clean core execution covered by `t1_backtest_oracle.py`, `test_executor_core.py`, and `--lib`) |
| `crates/alfars-executor/tests/wave5_contracts.rs` | Integration | Delete legacy-only `serial_matrix`/`ShareExchangeSnapshot` integration test |
| `crates/alfars-warehouse/tests/public_api_contract.rs` | Integration | Remove `legacy::execution_storage` import (`L24`) & test case; retain all core warehouse store/closure/declarative contracts |
| `crates/alfars-book/src/tests.rs` | Unit | Remove legacy `neutral_qp` unit test block (`L39`); retain all core tests |
| `crates/alfars-expr/src/tests.rs` | Unit | Remove legacy `factor_warehouse`/`registry`/`qcut` unit test block (`L1123`); retain all core AST/kernel/eval tests |
| `crates/alfars-portfolio/src/tests.rs` | Unit | Remove legacy `t4` unit test block (`L9`); retain all core blend/rebalance tests |
| `crates/alfars-strat/src/tests.rs` | Unit | Remove legacy `factor_warehouse` unit test block (`L6`); retain all core walk-forward/LGBM/online tests |
| `crates/alfars-data/src/{panel/align/quarterly.rs, storage/sources/tushare/code_change.rs, storage/sources/tushare/source.rs, tests.rs}` | Unit | Update `security_code_history` / `universe` test imports to promoted clean `crate::storage::sources::tushare::*` |
| `crates/alfars-distributed/src/{coordinator.rs, worker.rs}` | Unit | Update test imports to promoted clean `mining_snapshot::*` and local `DirectedMineCandidate` (done in Stage 1) |

### 2.3 Cascading Manifest Diet (Stage 2 + Stage 3)

| Manifest | Dropped / Demoted Dependencies | Baseline → Target (`Prod / Dev`) | Architectural Impact |
|---|---|---|---|
| `crates/alfars-diag/Cargo.toml` | Drop `alfars-data`, `alfars-executor` (Stage 2) | `8 / 0 → 6 / 0` | Pure L0-only ex-post math sink (`0` L1, `0` L2 deps) |
| `crates/alfars-executor/Cargo.toml` | Drop `alfars-data`; demote `serde_json` → `[dev-dependencies]` (Stage 2) | `8 / 1 → 6 / 2` | `6/7` L2 crates (`strat`, `risk`, `book`, `portfolio`, `executor`, `diag`) completely decoupled from L1 `alfars-data` |
| `crates/alfars-expr/Cargo.toml` | Demote `serde_json` → `[dev-dependencies]` (Stage 2) | `13 / 3 → 12 / 4` | Leaner L2 expression compute manifest |
| `crates/alfars-warehouse/Cargo.toml` | Drop `alfars-data` (Stage 2) | `13 / 1 → 12 / 1` | Passive registry decoupled from L1 `alfars-data` |
| `crates/alfars-lab/Cargo.toml` | Drop `alfars-mine`, Linux-only `zip` & `crc32fast`, dev `parquet` (Stage 2) | `23 (21+2) / 3 → 20 / 2` | Zero platform-conditional dependencies; zero `alfars-mine` coupling |
| `crates/alfars-data/Cargo.toml` | Stage 2: drop dev `approx`, `proptest`, `rand`, `lz4`, `zip`<br>Stage 3: drop prod `dotenv`, `uuid`, `sha2` | `26 (24+2) / 6 → 23 (21+2) / 1` | Only `tempfile` in dev-deps; `lz4` exclusively in `alfars-persistence` (prod & dev); `zip` exclusively in `alfars-cli` |
| Root `Cargo.toml` & `deny.toml` | Stage 2: drop `crc32fast`, `rand` from `[workspace.dependencies]`<br>Stage 3: drop `dotenv` from `[workspace.dependencies]` & remove `RUSTSEC-2021-0141` ignore from `deny.toml` | `-3` workspace external crates; `-1` RustSec ignore | Eliminates `dotenv` UB advisory and dead workspace dependencies |
| `tools/policy.toml [architecture.heavy_deps]` | Add `zip = ["alfars-cli"]` (Stage 2) | `18 → 19` isolated heavy deps | Mechanically prevents `zip` from leaking back outside `alfars-cli` |

### 2.4 Permanent Zero-Legacy Policy Invariant (`tools/policy.toml` & `tools/check_policy.py`)

1. Remove all `25` entries from `[architecture.legacy_quarantine]`, `1` entry from `[architecture.legacy_internal_seams]`, and all `9` entries (`451` types) from `[architecture.legacy_forbid_inherent_impls]` in `tools/policy.toml` (deleting the three empty tables or locking them forbidden in `check_arch`).
2. Add permanent `scan_zero_legacy(repo_root)` inside `check_arch` (`tools/check_policy.py`):
   - Fail if `tools/policy.toml` defines any non-empty `legacy_quarantine`, `legacy_internal_seams`, or `legacy_forbid_inherent_impls` table.
   - Fail if any file matching `crates/*/src/legacy.rs` or any directory matching `crates/*/src/legacy` exists.
   - Fail if any `.rs` file under `crates/` contains non-comment `::legacy::`, `crate::legacy`, `super::legacy`, or `mod legacy\b`.
3. Update `py-alfars/tests/test_policy_guard.py`: replace obsolete legacy-quarantine fixture assertions with unit tests verifying `scan_zero_legacy` passes on the clean repo and rejects synthetic `crates/<x>/src/legacy.rs`, `crates/<x>/src/legacy/`, `mod legacy;`, and `::legacy::` imports.

---

## 3. Stage 3: L1 `alfars-data` Hardening, SCC Dissolution, Monolith Split, `21st / 21` Ratchet & `--lib` CI Revival

### 3.1 Complete `8`-Defect Security, FS & Concurrency Remediation Contract

| # | Defect Class & Baseline Location | Verified Baseline Vulnerability / Defect | Exact Stage-3 Remediation Contract |
|---|---|---|---|
| **1** | **POSIX UB `dotenv::dotenv()` (`RUSTSEC-2021-0141`)**<br>`storage/sources.rs:3264, 3322, 3593` | `dotenv::dotenv().ok()` mutates global `environ` inside multithreaded Rust/PyO3 processes (unsound under POSIX) and pulls unmaintained `dotenv 0.15`. | Delete both `dotenv::dotenv().ok()` calls; parse optional local `.env` password strictly read-only via `storage::fs_read::read_regular_nofollow` (bounded `64 KiB`, never mutating `std::env`); drop `dotenv` from `alfars-data/Cargo.toml` and root `Cargo.toml`; remove `RUSTSEC-2021-0141` from `deny.toml`. |
| **2** | **Unbounded ClickHouse HTTP Body**<br>`storage/sources/clickhouse.rs:718` | `resp.bytes().await` reads an arbitrarily large HTTP response into memory without ceiling. | Stream response chunks (`resp.chunk().await`) into a `Vec<u8>` capped at `MAX_CLICKHOUSE_RESPONSE_BYTES` (`256 * 1024 * 1024`, overridable below cap); return `Err(DataError::ResourceLimit { .. })` immediately if exceeded (also checking `Content-Length` header upfront). |
| **3** | **ClickHouse SQL Identifier & Client Hardening**<br>`storage/sources.rs:3183+` & `storage/sources/clickhouse.rs` | `ClickHouseBatchSource` in `storage/sources.rs` builds queries separately from `storage/sources/clickhouse.rs` without sharing identical identifier validation and redirect/timeout guards. | Route every table, database, and column identifier in both `ClickHouseBatchSource` and `storage/sources/clickhouse.rs` through shared `validate_ch_ident` / `validate_ch_table_ident`; enforce non-empty bounded HTTP connect/request timeouts and `redirect::Policy::none()`. |
| **4** | **PID-Only Temp-File Races**<br>`storage/sources/tushare/hive.rs:399–404, 461–473` | `data.parquet.tmp-{pid}` and `{name}.tmp-{pid}` collide when two threads in the same process write concurrently, and `if tmp.exists() { remove_file(&tmp)?; }` creates a TOCTOU race. | Replace with shared `unique_temp_path(parent, stem)` using `(std::process::id(), ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed))`, open exclusively with `OpenOptions::new().write(true).create_new(true)` (`O_EXCL`), `sync_all()`, RAII cleanup guard on error, then atomic `std::fs::rename`. |
| **5** | **`uuid` & `sha2` Direct Deps + Cache Write Hardening**<br>`storage/sources/clickhouse.rs:810–820`, `panel/dataspec/assemble.rs:949–1017`, `15` `sha2` files | `clickhouse.rs` pulls `uuid` solely for one `Uuid::new_v4()` temp suffix and uses non-`O_EXCL` `std::fs::write`; `15` core files import `sha2` directly instead of L0a `Sha256Sink`/`Sha256Hex`. | Replace `Uuid::new_v4()` with `unique_temp_path` (`pid + AtomicU64`), write ClickHouse & `assemble` cache temps via `create_new(true)` (`O_EXCL`) + `sync_all()` + RAII cleanup guard before atomic rename; migrate all `15` core `sha2` files (and promoted Tushare modules) to `alfars_core::ids::{Sha256Sink, Sha256Hex}`; drop **`uuid`** and **`sha2`** from `alfars-data/Cargo.toml`. |
| **6** | **Symlink-Following Unbounded Config/Metadata Reads**<br>`storage/config.rs:831`, `storage/sources/tushare.rs:59`, `storage/sources/tushare/state.rs:39`, `storage/sources.rs:3595`, `panel/dataspec/assemble.rs:895` | Raw `std::fs::read_to_string` / `std::fs::read` follow symlinks and have no maximum byte cap. | Extract `pub(crate) fn read_regular_nofollow(path: &Path, max_bytes: usize) -> Result<Vec<u8>, DataError>` into core `storage/fs_read.rs` (using `rustix` `O_NOFOLLOW` + `fstat` `RegularFile` check on Unix and `cap-std`/`cap-fs-ext` on Windows, keeping `alfars-data ⊥ alfars-persistence` locked); route all config, `.env`, state, and cache-metadata reads through bounded `read_regular_nofollow`. |
| **7** | **Silent `RwLock` Poison Recovery**<br>`feed/pool.rs:15–20` (+ audit of `feed/prices.rs`, `schema/master.rs`, `storage/store.rs`) | `read_infallible` and `write_infallible` recover poisoned `RwLock` via `PoisonError::into_inner`, violating ADR-008 fail-closed locking invariants. | Delete `read_infallible` / `write_infallible` (`// prod-check: allow-poison-recover`); return `Err(DataError::Internal { reason: "... lock poisoned" })` on every fallible read/write path and audit all remaining `RwLock` uses across `feed/`, `schema/master.rs`, and `storage/store.rs`. |
| **8** | **`testkit.rs` Unchecked Panics & Local-Env Assumptions**<br>`src/testkit.rs` (`1,229` LOC, `15` `.expect()`) | `testkit.rs` carries `15` `.expect()` calls (tripping `clippy::expect_used` under `--features test-support`) and assumes local developer lake paths. | Convert production-compiled `feature = "test-support"` helpers in `testkit.rs` to return `Result<_, DataError>` (zero `.expect()` outside `#[cfg(test)]`) and gate real-lake fixture constructors cleanly behind explicit env vars. |

### 3.2 Exact Dissolution of All `3` Core File-Level SCC Cycles

| Cycle # | Baseline Tarjan SCC | Exact Breaking Transformation (Strictly Acyclic DAG) |
|---|---|---|
| **1** | `panel::align::joins ↔ {joins_dense, joins_deriv, joins_ext, joins_intraday}` (`5`-file star cycle) | Extract shared key types (`KeyAtom`, `UniqueAtom`, `AggOutBuf`), row-alignment builders, and common join error helpers from `joins.rs` into pure leaf **`panel/align/common.rs`**. All join families (`joins_exact`, `joins_asof`, `joins_event`, `joins_dense`, `joins_deriv`, `joins_ext`, `joins_intraday`) depend downward on `common` only (`0` sibling back-edges). |
| **2** | `panel::dataspec::table ↔ panel::dataspec::table_arrow` (`2`-file cycle) | Extract `DataTable`, `ColumnData`, and core schema/type definitions into leaf **`panel/dataspec/table_types.rs`** (or orient strictly `table_types ← table_arrow ← table`), breaking every bidirectional edge between `table` and `table_arrow`. |
| **3** | `panel::dataspec::{dsl → dsl_parse → spec ↔ storage::sources::clickhouse, spec → dsl}` (`4`-file cross-domain cycle) | Move `ClickHouseTableSpec` (and its validation/builder impls) into **`storage/sources/clickhouse/spec.rs`** (Domain 2 `storage` never imports Domain 3 `panel`!). Inside `panel/dataspec/`, split pure AST/spec structs (`spec_types.rs`, Depth 0) from `dsl_parse` (Depth 1) → `dsl` (Depth 2) → `spec` validation/dispatch (Depth 3), eliminating both the intra-`dataspec` cycle and the cross-domain `storage → panel` back-edge! |

### 3.3 Balanced Rust 2024 Target Layout for `alfars-data` (Every Prod File `≤ 1,500` LOC)

Every core file exceeding `1,400` prod LOC (`13` baseline files) and every Stage-1 promoted Tushare module exceeding `1,500` prod LOC (`5` files: `universe.rs` `3,012`, `factor_state.rs` `2,684`, `security_code_history.rs` `1,803`, `pit_neutral_snapshots.rs` `1,726`, `mining_snapshot.rs` `1,617`) splits into balanced Rust 2024 sibling modules (`≤ 1,500` prod LOC, `0` single-file subdirs, `0` cycles):

| Oversized File (`crates/alfars-data/src/`) | Baseline Prod LOC | Stage-3 Target Sibling Submodules (Each `≤ 1,450` Prod LOC) |
|---|---|---|
| `storage/sources.rs` | `3,881` | Thin facade `storage/sources.rs` (`~80`) + `sources/{csv.rs (~350), parquet_layout.rs (~1,150), parquet_scan.rs (~1,250), clickhouse_batch.rs (~750), clickhouse.rs + clickhouse/{spec.rs, http.rs}, tushare.rs}` |
| `panel/dataspec/spec.rs` | `2,828` | `dataspec/{spec_types.rs (~1,050), spec_joins.rs (~950), spec.rs (~800)}` (moving `ClickHouseTableSpec` down to `storage/sources/clickhouse/spec.rs`) |
| `storage/config.rs` | `2,474` | Thin facade `storage/config.rs` (`~70`) + `storage/config/{raw.rs (~650), parse.rs (~850), assemble.rs (~900)}` |
| `panel/align/joins.rs` | `2,351` | `align/{common.rs (~550), joins.rs (~950), joins_event.rs (~900)}` (breaking SCC #1) |
| `feed/pool.rs` | `2,242` | Thin facade `feed/pool.rs` (`~60`) + `feed/pool/{columnar.rs (~700), store.rs (~750), query.rs (~800)}` |
| `panel/core.rs` | `1,779` | Thin facade `panel/core.rs` (`~60`) + `panel/core/{types.rs (~650), wire.rs (~500), version.rs (~650)}` |
| `feed/stream.rs` | `1,727` | Thin facade `feed/stream.rs` (`~50`) + `feed/stream/{sync.rs (~950), replay.rs (~780)}` |
| `storage/sources/tushare/source.rs` | `1,602` | Thin facade `tushare/source.rs` (`~50`) + `tushare/source/{catalog.rs (~750), reader.rs (~850)}` |
| `panel/dataspec/dsl_ops.rs` | `1,514` | `dataspec/{dsl_ops.rs (~850), dsl_ops_window.rs (~680)}` |
| `panel/align/joins_deriv.rs` | `1,512` | `align/{joins_futures.rs (~800), joins_options.rs (~720)}` |
| `panel/align/joins_intraday.rs` | `1,460` | Trim/extract shared session rollup helper into `align/common.rs` → `≤ 1,400` prod LOC |
| `panel/dataspec/memory_env.rs` | `1,422` | Keep `≤ 1,425` prod LOC (or split `memory_env/{source.rs, build.rs}` if needed) |
| `storage/io.rs` | `1,402` | Extract bounded `O_NOFOLLOW` helper to `storage/fs_read.rs` → `≤ 1,380` prod LOC |
| Promoted `tushare/{universe, factor_state, security_code_history, pit_neutral_snapshots, mining_snapshot}.rs` | `1,617–3,012` | Split each into `2–3` cohesive siblings under `storage/sources/tushare/{universe/, factor_state/, code_history/, pit_neutral/, mining_snapshot/}` (each `≤ 1,350` prod LOC, `≥ 2` files per subdir) |

### 3.4 Honest Strict-Lint Remediation & `21st / 21` `[strict_lint_ratchet]` Lock

1. **Crate-Root Lint Header (`crates/alfars-data/src/lib.rs`)**:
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
2. **Exact Honest Debt Elimination (Zero Blanket Suppressions)**:
   - **`12` `unreachable_pub`**: Narrow private-submodule `pub` items to `pub(crate)` / `pub(super)`.
   - **`7` `unused_self`**: Convert stateless methods to associated functions (`Self::...`) or private free functions (never `let _ = self;`).
   - **`35` core production `clippy::expect_used`** (`feed/pool.rs` 1, `feed/stream.rs` 1, `panel/align/pit_kernels.rs` 4, `panel/core.rs` 2, `panel/dataspec/memory_env.rs` 2, `panel/dense.rs` 2, `schema/registry.rs` 1, `storage/archive.rs` 1, `storage/config.rs` 3, `storage/io.rs` 1, `storage/sources.rs` 2, `storage/sources/tushare/hive.rs` 3, `storage/sources/tushare/source.rs` 12): replace every `.expect(...)` with fallible `Result<_, DataError>` (`ok_or_else(|| DataError::Internal { .. })?`) or total non-panicking control flow. *(Note: the `4` `self.expect(TokenKind::...)` calls in `panel/dataspec/dsl_parse.rs` are parser token-expectation methods, not `Option/Result::expect`.)*
   - **`64` bare `#[allow(...)]`** (incl. `36` in `storage/sources.rs`, `5` in `schema/types.rs`, `4` in `panel/core.rs`, `3` in `storage/store.rs`, `#![allow(dead_code)]` in `panel/align/quarterly.rs:27`, and `too_many_arguments` / `large_enum_variant` items): delete genuinely dead code, refactor internal multi-argument helpers into cohesive parameter structs, `Box` oversized enum variants where appropriate, and attach concrete `reason = "..."` to any strictly necessary non-safety lint attribute.
   - **`unused_crate_dependencies`**: Resolved cleanly by Stage 2/3 manifest diet (`-approx`, `-proptest`, `-rand`, `-lz4`, `-zip`, `-dotenv`, `-uuid`, `-sha2`).
3. **Policy Enrollment**: Add `"crates/alfars-data/src/lib.rs"` to `tools/policy.toml [strict_lint_ratchet].crates` — completing **`21/21` (100% of workspace)**!

### 3.5 `alfars-data --lib` Test Revival & CI Enrollment

1. **Fix All `40` Stale Post-ADR-008 `--lib` Test Errors**:
   - Update pre-ADR-008 crate-root paths in `crates/alfars-data/src/tests.rs` (`sources::` → `storage::sources::`, `canonical::` → `schema::canonical::`, `config::` → `storage::config::`, `tushare::` → `storage::sources::tushare::`).
   - Fix E0716 temporary borrow at `storage/sources/tushare/source.rs:1998` (`let cal = env.bound_calendar()?;`) and update remaining stale unit test imports after Stage 1/2 promotions.
2. **Resolve All `42` Local-Data / ClickHouse Test Blockers**:
   - Pure unit contracts that only require small Parquet/CSV/config inputs (e.g., `sync_loads_pool_and_publishes_version`, `sync_trade_date_day_to_count_lossless`, `sync_hive_trade_date_dedup_fail_closed`, `q1_visibility_and_caliber_integrity_fails_closed`, `config_startup_spec_sample_boots`) → convert to self-contained `tempfile::tempdir()` synthetic fixtures so they execute deterministically offline in CI.
   - Genuine live-provider integration/preflight checks requiring an external ClickHouse server or full real Tushare lake (`lane1_real_parquet_*`, `lane1_real_clickhouse_*`, `lane1_real_source_switch_*`, `lane1_ex_day_adjusted_continuity_hand_locked`, etc.) → annotate explicitly with `#[ignore = "requires local Tushare lake or live ClickHouse server"]`.
3. **CI & `Makefile` Enrollment**:
   - Add `-p alfars-data` to `cargo test ... --lib` in `Makefile:44` and `.github/workflows/ci.yml:47` (bringing **all `20` Rust library crates** — every crate except `alfars-py`, which is verified via `pytest` against `_core.abi3.so` — into offline `--lib` CI).

---

## 4. Stage 4: Workspace-Wide File Granularity Polish & Permanent Structural Hygiene Guard

### 4.1 Complete Disposition of All `7` Single-File Subdirectories (`7 → 0`)

| Group | Baseline Single-File Subdir | Child & Parent Baseline Prod LOC | Stage-4 Target Layout | API Compatibility Guarantee |
|---|---|---|---|---|
| **A (Flatten)** | `crates/alfars-contracts/src/alpha/` | `signal.rs` (`211`) / `alpha.rs` (`8`) | Inline `pub mod signal { ... }` directly inside `crates/alfars-contracts/src/alpha.rs` (`~219` prod LOC); delete `alpha/` dir | 100% identical `alfars_contracts::alpha::signal::*` paths |
| **A (Flatten)** | `crates/alfars-book/src/controls/` | `fill_bound.rs` (`157`) / `controls.rs` (`689`) | Merge private `fill_bound` helper into `crates/alfars-book/src/controls.rs` (`~846` prod LOC); delete `controls/` dir | 100% identical public API (`fill_bound` is private) |
| **A (Flatten)** | `crates/alfars-persistence/src/atomic/` | `lock.rs` (`172` prod / `29` test) / `atomic.rs` (`907` prod / `217` test) | Merge `lock.rs` into `crates/alfars-persistence/src/atomic.rs` (`~1,079` prod LOC, keeping inline `pub mod lock` or `pub use` re-exports); delete `atomic/` dir | 100% identical `alfars_persistence::atomic::{ExclusiveFileLock, lock::ExclusiveFileLock}` paths |
| **B (Split Parent)** | `crates/alfars-expr/src/eval/` | `partition.rs` (`181`) / `eval.rs` (`4,973`) | Thin facade `eval.rs` (`~60`) + `eval/{types.rs, engine.rs, ops_ts.rs, ops_cs.rs, ops_panel.rs, factor_value.rs, partition.rs}` (`7` siblings, each `≤ 1,350` prod LOC) | 100% identical `alfars_expr::eval::*` and crate-root re-exports |
| **B (Split Parent)** | `crates/alfars-executor/src/intraday/` | `index.rs` (`160`) / `intraday.rs` (`2,504`) | Thin facade `intraday.rs` (`~50`) + `intraday/{types.rs, index.rs, lob.rs, replay.rs}` (`4` siblings, each `≤ 1,100` prod LOC) | 100% identical `alfars_executor::intraday::*` and crate-root re-exports |
| **B (Split Parent)** | `crates/alfars-executor/src/nav_account/` | `t2_slice.rs` (`1,516` → shrinks after Stage 2 deletes `3` legacy hooks!) / `nav_account.rs` (`1,438`) | Thin facade `nav_account.rs` (`~50`) + `nav_account/{types.rs, continuous.rs, lot.rs, t2_slice.rs}` (`4` siblings, each `≤ 1,350` prod LOC) | 100% identical `alfars_executor::nav_account::*` and crate-root re-exports |
| **B (Split Parent)** | `crates/alfars-persistence/src/fs/windows/` | `storage.rs` (`631`) / `windows.rs` (`2,275`) | Thin facade `fs/windows.rs` (`~60`) + `fs/windows/{path.rs, identity.rs, publish.rs, storage.rs}` (`4` siblings, each `≤ 1,100` prod LOC) | 100% identical `alfars_persistence::fs::windows::*` paths |

### 4.2 Complete `22`-File `> 1,600` Production LOC Polish Map (All `21/21` Crates `≤ 1,550` Prod LOC)

Verified against `tools/check_policy.py::production_prefix_end_line` at `HEAD = 272e37a`, exactly **`22`** non-legacy production files exceed `1,600` LOC across **`6`** crates (`8` resolved in Stage 3 inside `alfars-data`, and **`14`** resolved in Stage 4 across `5` crates):

| # | Crate | Baseline File & Prod LOC | Stage | Exact Target Sibling Submodules (Each `≤ 1,500` Prod LOC) |
|---|---|---|---|---|
| **1–8** | `alfars-data` (`8` files) | `storage/sources.rs` (`3,881`), `panel/dataspec/spec.rs` (`2,828`), `storage/config.rs` (`2,474`), `panel/align/joins.rs` (`2,351`), `feed/pool.rs` (`2,242`), `panel/core.rs` (`1,779`), `feed/stream.rs` (`1,727`), `storage/sources/tushare/source.rs` (`1,602`) | **Stage 3** | Specified in Section 3.3 (`≤ 1,500` prod LOC per file) |
| **9** | `alfars-expr` | `src/eval.rs` (`4,973`) | **Stage 4** | Group B: `eval.rs` facade + `eval/{types.rs, engine.rs, ops_ts.rs, ops_cs.rs, ops_panel.rs, factor_value.rs, partition.rs}` |
| **10** | `alfars-expr` | `src/kernels/ts.rs` (`4,114`) | **Stage 4** | Thin facade `kernels/ts.rs` + `kernels/ts/{rolling.rs, moments.rs, ols.rs, rank_decay.rs, conditional.rs}` (`5` siblings, each `≤ 1,050` prod LOC) |
| **11** | `alfars-expr` | `src/operator.rs` (`2,801`) | **Stage 4** | Thin facade `operator.rs` + `operator/{spec.rs, registry_ts.rs, registry_cs.rs, registry_math.rs}` (`4` siblings, each `≤ 950` prod LOC) |
| **12** | `alfars-expr` | `src/parser.rs` (`2,167`) | **Stage 4** | Thin facade `parser.rs` + `parser/{lexer.rs, expr.rs, label.rs}` (`3` siblings, each `≤ 1,100` prod LOC) |
| **13** | `alfars-expr` | `src/checked.rs` (`1,862`) | **Stage 4** | Thin facade `checked.rs` + `checked/{types.rs, check.rs, normalize.rs}` (`3` siblings, each `≤ 900` prod LOC) |
| **14** | `alfars-expr` | `src/kernels/cs.rs` (`1,775`) | **Stage 4** | Thin facade `kernels/cs.rs` + `kernels/cs/{transform.rs, neutralize.rs, group_agg.rs}` (`3` siblings, each `≤ 800` prod LOC) |
| **15** | `alfars-warehouse` | `src/store.rs` (`3,293`) | **Stage 4** | Thin facade `store.rs` + `store/{lifecycle.rs, write.rs, read.rs, orphan_audit.rs}` (`4` siblings, each `≤ 1,100` prod LOC) |
| **16** | `alfars-warehouse` | `src/declarative.rs` (`2,880`) | **Stage 4** | Thin facade `declarative.rs` + `declarative/{types.rs, eval.rs, store.rs, queries.rs}` (`4` siblings, each `≤ 950` prod LOC) |
| **17** | `alfars-warehouse` | `src/types.rs` (`2,802`) | **Stage 4** | Thin facade `types.rs` + `types/{metrics.rs, manifests.rs, batch.rs, query.rs}` (`4` siblings, each `≤ 950` prod LOC) |
| **18** | `alfars-warehouse` | `src/parquet_io.rs` (`2,049`) | **Stage 4** | Thin facade `parquet_io.rs` + `parquet_io/{reader.rs, writer.rs, orphan_snapshot.rs}` (`3` siblings, each `≤ 900` prod LOC) |
| **19** | `alfars-persistence` | `src/fs/windows.rs` (`2,275`) | **Stage 4** | Group B: `fs/windows.rs` facade + `fs/windows/{path.rs, identity.rs, publish.rs, storage.rs}` |
| **20** | `alfars-persistence` | `src/checkpoint/local.rs` (`1,740`) | **Stage 4** | Thin facade `checkpoint/local.rs` + `checkpoint/local/{store.rs, codec.rs}` (`2` siblings, each `≤ 1,050` prod LOC) |
| **21** | `alfars-executor` | `src/intraday.rs` (`2,504`) *(+ `nav_account.rs` Group B)* | **Stage 4** | Group B: `intraday.rs` facade + `intraday/{types.rs, index.rs, lob.rs, replay.rs}` |
| **22** | `alfars-lab` | `src/execution/intraday.rs` (`1,619`) | **Stage 4** | Thin facade `execution/intraday.rs` + `execution/intraday/{parse.rs, replay.rs}` (`2` siblings, each `≤ 950` prod LOC) |

*(Note: After Stage 4 completes, the largest production Rust file across all `21` workspace crates is strictly `≤ 1,550` LOC — zero files `> 1,600` prod LOC, zero single-file subdirs, zero `mod.rs`, zero `#[path]`, zero `pub use *`, and zero internal SCC cycles.)*

### 4.3 Permanent Structural Hygiene Gate in `tools/check_policy.py`

Extend `tools/check_policy.py` (under `check_arch` or a dedicated 6th check `structural-hygiene`) and cover every rule with synthetic tempdir unit tests in `py-alfars/tests/test_policy_guard.py`:

1. **Zero `mod.rs`**: Reject any `crates/*/src/**/mod.rs` (Rust 2024 `<name>.rs` + `<name>/*.rs` layout mandatory).
2. **Zero `#[path = ...]`**: Reject any non-comment `#[path\s*=` attribute in `crates/**/*.rs`.
3. **Zero `pub use *` globs**: Reject any non-comment `pub\s+use\s+[^;]*::\*` in `crates/*/src/**/*.rs` production code.
4. **Zero Single-File Subdirectories**: For every directory `d` under `crates/*/src/**`, fail if `d` contains exactly `1` `.rs` file and `0` subdirectories.
5. **Zero `legacy/` & Zero `::legacy::`**: Permanent zero-legacy enforcement activated in Stage 2.

---

## 5. Stage 5: Final Workspace Closeout, Tombstone Retirement & Verification Gates

1. **Python `cp311-abi3` Wheel Rebuild & Parity Check**:
   - Rebuild `py-alfars/alfars/_core.abi3.so` via `make build` and verify `maturin build --release` emits a clean `cp311-abi3` wheel with all `32` CI Python suites (`pytest`), `ruff`, and `make demo` green.
2. **Retire All Legacy Specification Tombstones (`11` Files)**:
   - Delete the `10` standalone legacy quarantine specs (`docs/developer/specifications/l1/alfars-data/legacy.md`, `l1/alfars-persistence/legacy.md`, `l2/alfars-book/legacy.md`, `l2/alfars-diag/legacy.md`, `l2/alfars-executor/legacy.md`, `l2/alfars-expr/legacy.md`, `l2/alfars-portfolio/legacy.md`, `l2/alfars-risk/legacy.md`, `l2/alfars-strat/legacy.md`, `l3/alfars-lab/legacy.md`).
   - Rename/trim `docs/developer/specifications/l3/alfars-warehouse/declarative-and-legacy.md` → `declarative.md` (removing all retired legacy sections) and update every cross-reference link in `docs/developer/specifications/README.md` and architecture docs so `tools/check_policy.py` reports `0` broken links.
3. **Living Docs Closeout**:
   - Update `ADR-024` status from `Accepted (Phase 0A/0B — Planned)` to `Accepted / Implemented (Stages 1–5 Complete)` with measured final LOC, file counts, manifest sizes, and test counts.
   - Update `docs/developer/architecture/modules/l1/alfars-data.md`, `docs/developer/architecture/overview.md`, `docs/developer/architecture/verification-and-oracles.md`, `docs/developer/architecture/engineering-workflow.md`, `docs/developer/decisions/README.md`, `docs/developer/specifications/README.md`, and `AGENTS.md` to record **100% (`21/21`) legacy-free crates**, **100% (`21/21`) `[strict_lint_ratchet]`**, **`0` single-file subdirs / `≤ 1,550` prod LOC**, and **`alfars-data --lib` enrolled in CI**.
4. **Final Verification Matrix (All Mandatory Before Closeout)**:
   - `make check` (`cargo fmt --check`, `21/21` `cargo clippy --lib --no-deps -- -D warnings`, `cargo deny check`, `ruff check`, `tools/check_policy.py`)
   - `make test` (`20/20` Rust library crates `--lib` incl. `alfars-data` + all integration tests `--test '*'` + `32` CI Python suites)
   - `make demo`

---

## 6. Future Extensions (Not Implemented in ADR-024)

- **Retirement of `calamine` (`RUSTSEC-2026-0436` / `RUSTSEC-2026-0628`)**: Promoted `tushare/official_industry.rs` retains read-only `calamine` parsing solely for historical `.xls` Shenwan classification workbooks; once historical Shenwan snapshots are normalized offline into Parquet/CSV, `calamine` and its two `deny.toml` ignores can be removed cleanly without affecting any L2–L4 API.
- **Frozen-Debt Convergence Inside Core `alfars-data`**:
  - Migrating Stage-1 `panel/dataspec/dsl*` and `panel/align/joins_deriv` (`alfars-finmath` IV/Delta) into L2 `alfars-expr` once declarative `DataSpec` expressions share the unified L2 AST.
  - Converging `ClickHouseBatchSource` (`storage/sources/clickhouse_batch.rs`) and `storage/sources/clickhouse.rs` onto a single ClickHouse HTTP transport (removing the duplicate `clickhouse` crate).
  - Unifying `feed/pool` (`Pool`) and `feed/prices` (`DataPool`) into a single versioned in-memory market pool.
