# `alfars-cli` Operational CLIs, `lob_experiment` Domino Deletion, Tushare Seam & Hardening Specification

> Layer: **L4 Surface (`crates/alfars-cli` · 100% Legacy-Free)** + **L1 Read-Only Seam (`alfars_data::storage::sources::tushare::state`)** + **L2 Domino Deletion (`alfars_executor::legacy::lob_experiment`)** · Architecture: [alfars-cli.md](../../architecture/modules/l4/alfars-cli.md) · Governing ADR: [ADR-022](../../decisions/ADR-022-l4-facade-server-and-cli-decomposition.md)

This caller-first specification defines the exact domino-deletion manifest, manifest diet, clean L1/L4 read/write Tushare state boundary (with verified production callers for every newly promoted `pub` symbol in L1 `alfars-data`), balanced Rust 2024 module topology, security/raw-FS/HTTP/CLI hardening contracts, **19th / 21** strict lint ratchet, and `93+` offline CI test revival for **ADR-022 Stages 2–3**.

Companion specification:
- [alfars-facade-and-server.md](alfars-facade-and-server.md) — ADR-022 Stage 1 (`crates/alfars` facade, `tools/check_policy.py` facade-alias guard, `crates/alfars-server` hardened Axum control plane, and 17th–18th strict lint ratchets).

---

## 1. `lob_experiment` Domino Deletion (`-3,919` LOC) & Manifest Diet (`24/1 → 18/1`)

### 1.1 Domino Deletion Manifest (Stage 2)

`crates/alfars-cli` is the **sole** workspace consumer of `crates/alfars-executor/src/legacy/lob_experiment/` (`tools/policy.toml:120–122`). Deleting the private-`.7z` LOB binaries and archive reader enables immediate workspace-wide deletion of the entire upstream legacy subtree:

| Crate | Deleted Path / Entry | LOC | Exact Cleanup Action |
|---|---|---|---|
| `alfars-cli` | `crates/alfars-cli/src/lob_archive.rs` | `-752` | Delete file; remove `pub mod lob_archive;` from `crates/alfars-cli/src/lib.rs:11`. |
| `alfars-cli` | `crates/alfars-cli/src/bin/lob_core.rs` | `-171` | Delete file; remove `[[bin]] name = "lob_core"` from `crates/alfars-cli/Cargo.toml:59–61`. |
| `alfars-cli` | `crates/alfars-cli/src/bin/lob_experiment.rs` | `-268` | Delete file; remove `[[bin]] name = "lob_experiment"` from `crates/alfars-cli/Cargo.toml:63–65`. |
| `alfars-executor` | `crates/alfars-executor/src/legacy/lob_experiment.rs` | `-108` | Delete file; remove `pub mod lob_experiment;` from `crates/alfars-executor/src/legacy.rs:9`. |
| `alfars-executor` | `crates/alfars-executor/src/legacy/lob_experiment/corpus.rs` | `-118` | Delete file. |
| `alfars-executor` | `crates/alfars-executor/src/legacy/lob_experiment/engine.rs` | `-364` | Delete file. |
| `alfars-executor` | `crates/alfars-executor/src/legacy/lob_experiment/engine/matching.rs` | `-421` | Delete file. |
| `alfars-executor` | `crates/alfars-executor/src/legacy/lob_experiment/engine/replay.rs` | `-151` | Delete file. |
| `alfars-executor` | `crates/alfars-executor/src/legacy/lob_experiment/native.rs` | `-1,566` | Delete file and empty `lob_experiment/` tree. |
| Policy | `tools/policy.toml:120–122` | — | Delete `"alfars_executor::legacy::lob_experiment" = ["alfars-cli"]` completely (**`26 → 25`** workspace quarantine rules). |
| **Total** | **`9` files deleted across `2` crates** | **`-3,919`** | **`-1,191` CLI LOC + `-2,728` Executor LOC** |

### 1.2 `crates/alfars-cli/Cargo.toml` Manifest Diet (`24/1 → 18/1`)

| Disposition | Dependencies | Concrete Rationale |
|---|---|---|
| **Drop from `[dependencies]` (`5`)** | `dotenv`, `sha2`, `alfars-executor`, `csv`, `encoding_rs` | `dotenv`: `0` usages across `alfars-cli`. `sha2`: replaced by L0a `alfars_core::codec::canonical_json::Sha256Sink` in `hive_write.rs` (`schema_hash` & `publish_backup_listing`). `alfars-executor`, `csv`, `encoding_rs`: exclusively consumed by deleted `lob_*` files (`alfars-cli` becomes **zero-direct-L2**). *(Note: `csv`, `dotenv`, `encoding_rs` remain in root `Cargo.toml` because `alfars-data` still references them.)* |
| **Demote `[dependencies]` → `[dev-dependencies]` (`1`)** | `tempfile` | Consumed exclusively inside `#[cfg(test)]` modules; demoting satisfies `unused_crate_dependencies` on production builds. |
| **Drop from `[dev-dependencies]` (`1`)** | `alfars-data = { workspace = true, features = ["test-support"] }` | Consumed only by `targeted_tests.rs:121` (`require_tushare_root`); retired when `targeted_tests.rs` `#[path]` hack is removed (§5). |
| **Retain in `[dependencies]` (`18`: `4` workspace + `14` external)** | **Workspace (`4`)**: `alfars-core`, `alfars-data`, `alfars-distributed`, `alfars-persistence`. **External (`14`)**: `anyhow`, `arrow`, `chrono`, `parquet`, `reqwest`, `serde`, `serde_json`, `time`, `tokio`, `toml`, `tracing`, `tracing-appender`, `tracing-subscriber`, `zip`. | `alfars-distributed` & `tokio` are genuinely consumed in `lib.rs` via `pub mod cluster` (§3.1); `tracing-appender` & `time` remain exclusively isolated to `alfars-cli` in `tools/policy.toml [architecture.heavy_deps]`. |
| **Retain in `[dev-dependencies]` (`1`)** | `tempfile` | Used across offline unit tests (`config`, `client`, `state`, `hive_write`, `fetch/*`, `migrate`, `logging`). |

---

## 2. 100% Legacy-Free `alfars-cli` (`3 → 0` Allowlists) & Clean L1/L4 Tushare Read/Write Split

Per [ADR-008](../../decisions/ADR-008-l1-data-plane-decomposition.md), L1 `alfars-data` owns **read-only** Hive/PIT scanning and state/taxonomy schemas, while L4 `alfars-cli` owns **write-side** locking, atomic state mutation, failure logging, and backup-listing publication.

### 2.1 Clean Read-Only Promotion in L1 `alfars-data` (Caller-First Audit)

Create `crates/alfars-data/src/storage/sources/tushare/state.rs` (declared via `pub mod state;` in `crates/alfars-data/src/storage/sources/tushare.rs`) containing strictly **read-only** `_fetch_state.json` schema/getters and the `11` retired Shenwan 2014 L2 codes. **Zero** file locks, **zero** disk writes, **zero** mutation helpers live in L1.

Every newly promoted `pub` symbol in L1 `alfars_data::storage::sources::tushare::state` cites verified production callers:

| Newly Promoted `pub` Symbol in `alfars_data::storage::sources::tushare::state` | Exact Signature / Value | Verified Concrete Production Callers (`crate/file:line`) |
|---|---|---|
| `FetchState` | `#[derive(Debug, Clone, Default)] pub struct FetchState { pub version: u32, pub tables: BTreeMap<String, Map<String, Value>> }` | `crates/alfars-data/src/storage/sources/tushare/source.rs:381, 392, 493, 598, 617`; `crates/alfars-data/src/legacy/research/factor_coverage.rs:14`; `crates/alfars-lab/src/legacy/task_graph/tushare_hooks.rs:12`; `crates/alfars-cli/src/ingest/tushare/health.rs:58`; `crates/alfars-cli/src/bin/fetch_tushare.rs:166, 226` |
| `FetchState::load` | `pub fn load(path: &Path) -> Result<FetchState>` *(missing file returns empty v2 `FetchState`; present file decoded strictly via `from_bytes`)* | `crates/alfars-data/src/storage/sources/tushare/source.rs:382`; `crates/alfars-cli/src/bin/fetch_tushare.rs:166, 228`; `crates/alfars-lab/src/legacy/task_graph/tushare_hooks.rs:212` |
| `FetchState::from_bytes` | `pub fn from_bytes(bytes: &[u8]) -> Result<FetchState>` | `crates/alfars-data/src/legacy/research/lake_lock.rs:380`; `crates/alfars-data/src/legacy/research/factor_inputs.rs:4347` |
| `get_str` | `pub fn get_str(m: &Map<String, Value>, k: &str) -> Option<String>` | `crates/alfars-data/src/storage/sources/tushare/source.rs:403`; `crates/alfars-data/src/legacy/research/factor_coverage.rs:586`; `crates/alfars-lab/src/legacy/task_graph/tushare_hooks.rs:230`; `crates/alfars-cli/src/ingest/tushare/health.rs:69`; `crates/alfars-cli/src/ingest/tushare/fetch.rs:335` |
| `get_u64` | `pub fn get_u64(m: &Map<String, Value>, k: &str) -> Option<u64>` | `crates/alfars-cli/src/ingest/tushare/health.rs:105`; `crates/alfars-cli/src/ingest/tushare/hive_write.rs:1047, 1330` |
| `get_bool` | `pub fn get_bool(m: &Map<String, Value>, k: &str) -> Option<bool>` | `crates/alfars-cli/src/ingest/tushare/health.rs:159`; `crates/alfars-cli/src/ingest/tushare/fetch.rs:139, 397, 668` |
| `get_str_list` | `pub fn get_str_list(m: &Map<String, Value>, k: &str) -> Vec<String>` | `crates/alfars-cli/src/ingest/tushare/health.rs:157, 262`; `crates/alfars-cli/src/ingest/tushare/fetch.rs:814, 829, 830` |
| `instances` | `pub fn instances(m: &Map<String, Value>) -> Map<String, Value>` | `crates/alfars-cli/src/ingest/tushare/health.rs:252`; `crates/alfars-cli/src/ingest/tushare/fetch.rs:1271` |
| `RETIRED_SW2014_L2_CODES` | `pub const RETIRED_SW2014_L2_CODES: [&str; 11] = ["801031.SI", "801052.SI", "801061.SI", "801062.SI", "801071.SI", "801091.SI", "801121.SI", "801122.SI", "801201.SI", "801221.SI", "801224.SI"];` | `crates/alfars-cli/src/ingest/tushare/fetch.rs:2550, 2557`; `crates/alfars-data/src/legacy/research/legacy_industry.rs:6`; `crates/alfars-data/src/legacy/research/daily_style_history.rs:145`; `crates/alfars-data/src/legacy/research/universe.rs:1013, 1436, 1724` |

*(Re-export `pub use state::{FetchState, RETIRED_SW2014_L2_CODES};` in `crates/alfars-data/src/storage/sources/tushare.rs` alongside `pub mod state;`.)*

#### Companion Cleanup Inside `crates/alfars-data` (Replace-Don't-Append)

1. **`crates/alfars-data/src/storage/sources/tushare/source.rs`**:
   - Replace `use crate::legacy::research::lake_lock::{FetchState, get_str};` (`source.rs:10`) with `use super::state::{FetchState, get_str};`.
   - In `source.rs`'s `#[cfg(test)]` helpers (`source.rs:1623–1810`), write JSON fixtures directly with `serde_json::to_vec_pretty` instead of calling write-side `FetchState::save`.
   - **Explicit `legacy_internal_seams` tracking**: `source.rs:213, 292` still holds `Option<Arc<crate::legacy::research::security_code_history::SecurityCodeHistory>>`. Stage 2 evaluates whether `SecurityCodeHistory` can be inverted behind a read-only core trait in `tushare/code_change.rs` (retiring `source.rs` completely from `[architecture.legacy_internal_seams]` [`4 → 3`]); if `SecurityCodeHistory` depends deeply on `legacy::research::universe`, `source.rs` remains tracked explicitly in `legacy_internal_seams` solely for that hook with zero `lake_lock` back-edge.
2. **`crates/alfars-data/src/legacy/research/lake_lock.rs` & `legacy_industry.rs` & `backup_listings.rs`**:
   - `lake_lock.rs`: re-exports `pub use crate::storage::sources::tushare::state::{FetchState, get_str};` so internal `legacy::research` modules (`factor_coverage.rs:14`, `factor_inputs.rs:4347`) and `alfars-lab/src/legacy/task_graph/tushare_hooks.rs:12` keep compiling untouched; retains strictly `FetchLock` (consumed by `factor_state.rs`, `factor_coverage.rs`, `daily_style_history.rs`, `universe_listing.rs`, `local_mine_inputs.rs`) and `LegacyResearchTushareSourceExt`. Deletes write-side `FetchLocks`, `FetchState::save`, `log_fail`, `count_failures_24h*`, `set_*`, `instances_mut`, `today_yyyymmdd`, `norm_yyyymmdd`, and `now_iso` (verified `0` non-CLI production callers).
   - `legacy_industry.rs`: defines `pub use crate::storage::sources::tushare::state::RETIRED_SW2014_L2_CODES as RETIRED_L2_CODES;` (single source of truth).
   - `backup_listings.rs` & `research.rs:35`: remove `pub use backup_listings::publish as publish_backup_listing;` from `research.rs:35` and gate `backup_listings::publish` to `#[cfg(test)]` (verified `crates/alfars-cli/src/ingest/tushare/fetch.rs:2080` was its sole production caller).
   - Relocate `crates/alfars-data/tests/{data_fetch_locks.rs, data_state_merge.rs}` into `crates/alfars-cli`'s unit/integration tests for write-side `FetchLocks` & `WritableFetchState::save`.

### 2.2 Write-Side State, Locking & Backup-Listing Ownership in L4 `alfars-cli`

#### `crates/alfars-cli/src/ingest/tushare/state.rs` (Write-Side Coordination Leaf)

Owns all write-side state persistence, locking, failure logs, and date formatting over clean L1 `alfars-persistence` primitives:

1. **`FetchLock` & `FetchLocks` (Backed by L1 `ExclusiveFileLock`)**:
   - `FetchLock` wraps `alfars_persistence::atomic::lock::ExclusiveFileLock` (enforcing `O_NOFOLLOW | O_CLOEXEC`, `0o600`, `nlink == 1`, non-blocking `flock`/`try_lock`, automatic unlock on `Drop`).
   - `FetchLock::acquire_table(save_dir: &Path, table: &str) -> Result<Self>` validates `!table.is_empty() && table.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')`, ensures `save_dir` exists, and calls `ExclusiveFileLock::try_acquire(&save_dir.join(format!("_fetch.{table}.lock")))`, mapping `PersistenceError::Busy(_)` to `"another fetch/migrate process holds <path>; exiting"`.
   - `FetchLocks::acquire(save_dir: &Path, tables: &[&str]) -> Result<Self>` sorts and deduplicates `tables` prior to locking (preventing AB/BA deadlocks across concurrent disjoint/overlapping CLI runs) and drops all acquired locks on error.
2. **`WritableFetchState` (Dirty-Tracked Atomic Merge-on-Save)**:
   - Wraps `inner: alfars_data::storage::sources::tushare::state::FetchState` + `dirty: BTreeSet<String>` (with `Deref<Target = FetchState>` or `.as_ref()` so read-only callers such as `health::run_health` and `verify_table` accept `&FetchState` seamlessly!).
   - `WritableFetchState::load(path: &Path) -> Result<Self>` reads `_fetch_state.json` via bounded `O_NOFOLLOW` reader (§4.1) and parses via L1 `FetchState::from_bytes`.
   - `WritableFetchState::entry(&mut self, name: &str) -> &mut Map<String, Value>` records `name` in `self.dirty` and returns the mutable table map.
   - `WritableFetchState::save(&self, path: &Path) -> Result<()>`:
     1. Ensures parent directory exists.
     2. Acquires `ExclusiveFileLock::try_acquire(&path.with_file_name("_fetch_state.lock"))` with bounded retry (`600` attempts × `10ms` sleep on `PersistenceError::Busy`, failing closed after `6s` if contended; released automatically on `Drop` on both success and error paths!).
     3. Loads current on-disk `FetchState` (failing closed if corrupt), merges **only** `self.dirty` table entries (or `self.tables` when `dirty` is empty and file does not yet exist), serializes canonical pretty JSON with trailing newline, and publishes atomically via L1 `alfars_persistence::atomic::write_bytes_atomic(path, bytes, &AtomicWriteOptions { create_parents: true, unix_mode: Some(0o600), sync_parent: true })`.
3. **Panic-Free Write Mutators & Helpers**:
   - `set_str`, `set_u64`, `set_bool`, `set_str_list`.
   - `instances_mut(m: &mut Map<String, Value>) -> Result<&mut Map<String, Value>>` (replaces baseline `.expect("instances must be an object")` at `lake_lock.rs:178`, returning an error or resetting non-object cleanly — zero panics under `clippy::expect_used`).
   - `log_fail(path: &Path, table: &str, unit: &str, err: &dyn fmt::Display) -> Result<()>`, `count_failures_24h`, `count_failures_24h_for`, `today_yyyymmdd`, `norm_yyyymmdd`, `now_iso`.

#### `publish_backup_listing` in `crates/alfars-cli/src/ingest/tushare/hive_write.rs`

Relocates `publish_backup_listing(root: &Path, day: &str, observed: &str, batch: &RecordBatch) -> Result<()>` into L4 `alfars-cli`, preserving every invariant of baseline `backup_listings.rs:353–403`:
- Validates `day` via L1 `hive::validate_date_component("listing date", day)` and canonical `observed` (`%Y%m%dT%H%M%S%fZ` exact roundtrip).
- Validates `batch` rows (`1..7000` rows, `ts_code` 9-char `^\d{6}\.(SH|SZ|BJ)$`, every `trade_date == day`, zero duplicate `ts_code`, `list_date` either `"0"` or valid `YYYYMMDD <= day`).
- Enforces `MAX_DATES = 64`, `MAX_VERSIONS = 256`, `PUBLISH_CAP = 64 MiB`, path length `<= 4096`, current Hive file equals latest PIT revision if present, strictly increasing `observed` when content changes, and hashes via L0a `Sha256Sink` (zero `sha2`).
- Publishes via L1 `alfars_data::storage::sources::tushare::hive::publish_file_versioned`.

### 2.3 `alfars-cli` Legacy Exit Table (`3 → 0` Allowlists)

Remove `"alfars-cli"` from all `3` entries in `tools/policy.toml [architecture.legacy_quarantine]`:
1. `alfars_executor::legacy::lob_experiment` → entire rule deleted (`26 → 25` workspace rules).
2. `alfars_data::legacy::execution` → exited (`targeted_tests.rs:20` `compact_cutoff` eliminated).
3. `alfars_data::legacy::research` → exited (clean L1 `tushare::state` + L4 `ingest::tushare::{state, hive_write}` + `RETIRED_SW2014_L2_CODES`).

---

## 3. Balanced Rust 2024 Target Topology & Drift Elimination

**Structural Rules**: `0` single-file subdirectories, `0` `mod.rs`, `0` `#[path]`, `0` internal cycles, max production file `≤ ~1,150` LOC.

### 3.1 Shared Cluster Runner (`crates/alfars-cli/src/cluster.rs`)

Eliminates duplicated CLI parsing (`CliAction`, `non_empty_path`, `parse_args`) between `bin/alfars_coordinator.rs` and `bin/alfars_worker.rs`, moves `alfars-distributed` and `tokio` genuinely into `lib.rs` (satisfying `unused_crate_dependencies` on `lib.rs`), and centralizes `BrokenPipe`-safe stdout/stderr output:

```rust
pub enum CliAction { Help, Version, Run(PathBuf) }
pub fn parse_config_cli_args<I>(args: I, usage: &str) -> Result<CliAction, String>
where I: IntoIterator<Item = OsString>;
pub fn run_coordinator_with_signals(config_path: &Path) -> Result<(), String>;
pub fn run_worker(config_path: &Path) -> Result<(), String>;
pub fn write_stdout_line(text: &str) -> std::io::Result<()>;
pub fn write_stderr_line(text: &str) -> std::io::Result<()>;
```

- `write_stdout_line` / `write_stderr_line` lock stdout/stderr, emit `writeln!(out, "{text}")`, and swallow `io::ErrorKind::BrokenPipe` cleanly (`Ok(())`) while propagating any other I/O error. Used by all `5` binaries and `ingest/tushare/health.rs` (replacing every `println!`/`eprintln!`).
- Both `bin/alfars_coordinator.rs` and `bin/alfars_worker.rs` shrink to `~30`-line thin wrappers calling `alfars_cli::cluster::*`.

### 3.2 `ingest/tushare/` Balanced Acyclic Layout & Single-Source `TableSpec`

```text
crates/alfars-cli/src/
├── lib.rs                              # `#![forbid(unsafe_code)]` + 7/7 `[strict_lint_ratchet]` (19th / 21); `pub mod cluster; pub mod ingest;`
├── cluster.rs                          # Shared cluster arg parser, `tokio::signal` coordinator runner, worker runner, BrokenPipe-safe IO helpers
├── ingest.rs                           # `pub mod migrate; pub mod tushare;`
├── ingest/
│   ├── migrate.rs                      # Strict 4-digit `--years`, zip-bomb extraction cap, L1 atomic writes, syntheticized offline tests
│   ├── tushare.rs                      # Facade declaring config, table, state, logging, client, hive_write, hive_migrate, fetch, health
│   └── tushare/
│       ├── config.rs                   # Redacted L1 `SecretBytes` token, `O_NOFOLLOW` bounded `.env`/TOML, `0o600` `publish_bytes_no_replace` `init_config`
│       ├── table.rs                    # Single-source `TABLES` with `FullRefreshSchedule::{Daily, Weekly}` (fixes `FULL_DAILY`/`DATE_KIND_NAMES` drift)
│       ├── state.rs                    # Write-side `FetchLock`/`FetchLocks` (L1 `ExclusiveFileLock`), `WritableFetchState` (L1 `write_bytes_atomic`), `log_fail`, date helpers
│       ├── logging.rs                  # Exclusive `tracing-appender` + `time` rolling file logger
│       ├── client.rs                   # Hardened blocking `reqwest` (no redirects, connect timeout, status check, 64 MiB cap), `SecretBytes` token, L1 LZ4 archive
│       ├── hive_write.rs               # (~810 prod LOC) Layout validation, `schema_hash` (L0a `Sha256Sink`), `rows_to_batch`, PIT archival, atomic swap, normalization, `publish_backup_listing`
│       ├── hive_migrate.rs             # (~535 prod LOC) `migrate_table`, `migrate_full`, `migrate_classify`, `migrate_partitioned`, `verify_table` (derives schedule/kind from `TableSpec`)
│       ├── fetch.rs                    # (~45 prod LOC facade) Declares the 7 sibling submodules & re-exports public `fetch::*` API
│       ├── fetch/                      # 7 cohesive sibling modules (0 single-file dirs, 0 `#[path]`, max prod <= ~1,080 LOC)
│       │   ├── state.rs                # (~280 prod LOC) Pending-run lifecycle, L1 atomic refresh/empty/unsupported markers, schema promotion guard, lookback/monthly window state
│       │   ├── pit.rs                  # (~260 prod LOC) `ensure_pit_baseline`, `ensure_checkpoint_pit_baseline`, prerequisites, `universe_codes`, `trade_dates`, `trade_dates_static`
│       │   ├── compact.rs              # (~270 prod LOC) `compact_shards_to_hive`, `prune_stale_checkpoints`, `merge_stock_pages`, `trim_date_like_fields`
│       │   ├── runners.rs              # (~1,080 prod LOC) `run_full`, `run_date`, `run_index`, `run_stock`, `run_classify` (using clean L1 `RETIRED_SW2014_L2_CODES`)
│       │   ├── index_weight.rs         # (~480 prod LOC) `run_index_weight`, `refresh_index_weight_code`, `refresh_backup_listing_date`, `backup_listing_batch`, cap-halving fetch
│       │   ├── report_rc.rs            # (~260 prod LOC) `run_report_rc`, `report_window_start`, atomic `load_report_quota`/`save_report_quota`
│       │   └── dispatch.rs             # (~520 prod LOC) `RunOptions`, `resolve_names`, `run_target`, `run_resolved_targets`, `run_raw_only`, `run_sample`
│       └── health.rs                   # Read-only `--health` diagnostics, L1 atomic `_health.json` write, BrokenPipe-safe stdout/stderr
└── bin/                                # 5 hardened binary roots (all `#![forbid(unsafe_code)]` + 6-lint strict deny; `lob_*` deleted)
    ├── alfars.rs                       # `alfars init [--config PATH]`, `-h/--help`, `-V/--version`, `write_stdout_line`
    ├── alfars_coordinator.rs           # Thin wrapper over `alfars_cli::cluster`
    ├── alfars_worker.rs                # Thin wrapper over `alfars_cli::cluster`
    ├── fetch_tushare.rs                # Tushare CLI + `--health`, `-h/--help`, `-V/--version`, `WritableFetchState` + `FetchLocks`
    └── migrate_lake.rs                 # Hive migration CLI, strict 4-digit `--years`/`--full-verify`, `-h/--help`, `-V/--version`, `write_stdout_line`
```

#### Acyclic Internal Dependency Graph (`0` Cycles)

- **Top-level**: `cluster ⊥ ingest`; inside `ingest`: `migrate ⊥ tushare`.
- **Inside `ingest/tushare/`**:
  - Leaves: `config`, `table`, `logging`
  - `state` → `{config}`
  - `client` → `{config, state}`
  - `hive_write` → `{config, table, state}`
  - `hive_migrate` → `{config, table, state, hive_write}`
  - `fetch/*` DAG:
    - Depth 0: `fetch/state` → `{config, table, state, hive_write}`
    - Depth 1: `fetch/pit` → `{fetch/state, client, hive_write}`
    - Depth 2: `fetch/compact` → `{fetch/state, fetch/pit, hive_write}`
    - Depth 3 (orthogonal peers): `fetch/runners`, `fetch/index_weight`, `fetch/report_rc` → `{fetch/state, fetch/pit, fetch/compact}`
    - Depth 4: `fetch/dispatch` → `{fetch/state, fetch/pit, fetch/runners, fetch/index_weight, fetch/report_rc, hive_migrate}`
    - Depth 5: `fetch.rs` facade re-exports public `fetch::*` items
  - `health` → `{config, table, state, hive_write, fetch}`

#### Eliminating `FULL_DAILY` / `FULL_WEEKLY` / `DATE_KIND_NAMES` Drift (`table.rs`, `hive_migrate.rs`, `fetch/runners.rs`, `health.rs`)

Baseline `hive_write.rs:817–863` hardcoded `FULL_DAILY` (`7`), `FULL_WEEKLY` (`6`), and `DATE_KIND_NAMES` (`27`), silently drifting from `table::TABLES` (`79` tables — missing `cb_basic`, `cb_issue`, `cb_call`, `cb_price_chg`, `cb_rate`, `cb_share`, `cb_daily`, `moneyflow`, `fut_holding`, `fut_wsr`, `fund_nav`, `fund_portfolio`, `fund_div`).

1. **Delete `FULL_DAILY`, `FULL_WEEKLY`, and `DATE_KIND_NAMES` completely**.
2. **Add `pub enum FullRefreshSchedule { Daily, Weekly }` and `pub refresh_schedule: Option<FullRefreshSchedule>` on `TableSpec` in `table.rs`**:
   - Every `TableKind::Full` entry declares `Some(FullRefreshSchedule::Daily)` (`trade_cal`, `stock_basic`, `shibor`, `fund_basic`, `etf_basic`, `fut_basic`, `opt_basic`, `cb_basic`, `cb_call`, `cb_price_chg`, `cb_rate`, `cb_share`) or `Some(FullRefreshSchedule::Weekly)` (`index_basic`, `index_classify`, `index_classify_sw2014`, `bse_mapping`, `new_share`, `sge_basic`, `cb_issue`).
   - Every non-`Full` entry sets `refresh_schedule: None`.
   - Unit test in `table.rs` enforces exhaustively: `spec.refresh_schedule.is_some() == (spec.kind == TableKind::Full)` for all `79` entries.
3. **Replace `DATE_KIND_NAMES.contains(&spec.name)` in `hive_migrate.rs` (`migrate_partitioned`) with `matches!(spec.kind, TableKind::Date | TableKind::Sellside)`** (verified: every historical entry in `DATE_KIND_NAMES` plus every newer date table including `cb_daily`, `moneyflow`, `fut_holding`, `fut_wsr`, `fund_nav`, `fund_portfolio`, `fund_div` is `TableKind::Date`, and `report_rc` is `TableKind::Sellside`).
4. **Update `fetch/runners.rs` (`run_full`, `restore_full_metadata`, `full_due`) and `health.rs` (`check_full`)** to match `spec.refresh_schedule` directly.

---

## 4. Security, Raw-FS, HTTP & CLI Hardening Contracts (Stage 3)

### 4.1 Credential Security, `O_NOFOLLOW` Bounded Reads & `0o600` `alfars init` (`config.rs`)

1. **Redacted L1 `SecretBytes` Token**:
   - `TushareConfig.token: Option<alfars_persistence::fs::credential::SecretBytes>` (zeroized on drop; custom `fmt::Debug` prints `token: Some("SecretBytes([REDACTED])")` or `None`, never leaking plaintext credentials).
   - `TushareConfig::token_str(&self) -> Result<Option<&str>>` borrows UTF-8 `&str` without cloning plaintext into `String`; `resolve_token(...) -> Option<SecretBytes>`.
2. **`O_NOFOLLOW` Bounded Config & `.env` Readers**:
   - Replace `std::fs::read_to_string` at `config.rs:77, 83, 221` with `read_regular_utf8_nofollow(path: &Path, max_bytes: usize) -> Result<String>`:
     - **Unix**: delegates to L1 `alfars_persistence::fs::unix::{open_dir_nofollow, openat_fd, fstat_fd, is_symlink_loop}` (`RDONLY | NOFOLLOW | CLOEXEC`, verifying `stat.is_file`, rejecting symlinks/FIFOs/devices, streaming with `.take(max_bytes + 1)` and failing closed on overflow).
     - **Windows**: delegates to L1 `alfars_persistence::fs::windows::open_stable_input(path, max_bytes as u64)`.
   - Limits: `MAX_CONFIG_BYTES = 1_048_576` (1 MiB) for `config.toml`; `MAX_DOTENV_BYTES = 65_536` (64 KiB) for `.env`.
   - When loading default `~/.alfars/config.toml` (not explicitly passed via `--config`): `NotFound` returns defaults cleanly; symlink, permission, or oversize errors fail closed rather than silently falling back!
3. **Atomic `0o600` `O_CREAT | O_EXCL | O_NOFOLLOW` `alfars init` (`init_config`)**:
   - Replace TOCTOU `if dest.exists()` + `std::fs::write` (`config.rs:184–195`) with L1 `alfars_persistence::atomic::publish_bytes_no_replace(dest, EXAMPLE_CONFIG.as_bytes(), &AtomicWriteOptions { create_parents: true, unix_mode: Some(0o600), sync_parent: true })`.
   - On Unix, L1 creates an exclusive `0o600` temp file (`O_CREAT | O_EXCL | O_NOFOLLOW`), calls `sync_all()`, publishes via `renameat2(RENAME_NOREPLACE)`, and fsyncs the parent directory.
   - Maps `PersistenceError::AlreadyExists(_)` to `"config already exists at <path>; refusing to overwrite (edit it or remove it first)"`. Never follows a symlink at `dest`.

### 4.2 Path Traversal & Zip-Bomb Defense (`ingest/migrate.rs`, `bin/migrate_lake.rs`)

1. **Strict 4-Digit Year Validation**:
   - `pub fn validate_year(year: &str) -> Result<(), MigrateError>` accepts **only** `year.len() == 4 && year.bytes().all(|b| b.is_ascii_digit())`; otherwise returns `MigrateError::Layout { reason: format!("invalid year {year:?}: expected 4 ASCII digits (YYYY)") }`.
   - Called BOTH during CLI parsing of `--years` and `--full-verify` in `bin/migrate_lake.rs` AND as the first statement of `migrate_year(src_root, out_root, year, verify)` BEFORE computing `src_root.join(year)` or `out_root.join(".staging").join(year)`.
   - Closes the critical `--years ../../foo` traversal and arbitrary `remove_dir_all(&staging)` vulnerability (`migrate.rs:224–278`).
2. **Zip-Bomb Extraction Caps (`extract_zip`)**:
   - `pub const MAX_ZIP_ENTRIES: usize = 1_024;`
   - `pub const MAX_ZIP_ENTRY_BYTES: u64 = 512 * 1024 * 1024;` (512 MiB per single day parquet file)
   - `pub const MAX_ZIP_TOTAL_BYTES: u64 = 8 * 1024 * 1024 * 1024;` (8 GiB cumulative per year archive)
   - Fail closed if `archive.len() > MAX_ZIP_ENTRIES`.
   - Reject any entry name containing `/`, `\`, or `..` (strict `day_of_file` basename check — never extract nested or relative paths).
   - Stream each entry through `std::io::Read::take(&mut entry, entry_cap + 1)` where `entry_cap = MAX_ZIP_ENTRY_BYTES.min(MAX_ZIP_TOTAL_BYTES - total_extracted)`. If copied bytes `> entry_cap`, remove the partial staging file and fail closed with `MigrateError::Zip { path, reason: "zip extraction exceeded byte cap" }`.
   - Expose an internal `extract_zip_with_limits(..., max_entry_bytes, max_total_bytes)` helper so unit tests verify zip-bomb rejection instantaneously with small synthetic byte caps (e.g. `4 KiB`) without writing 512 MiB to disk!

### 4.3 Hardened `reqwest` HTTP Client (`ingest/tushare/client.rs`)

1. **Client Builder Hardening (`TushareClient::new`)**:
   - Store `token: SecretBytes` (`SecretBytes::from_bytes(token.as_bytes().to_vec())`; custom `Debug` redacts token).
   - Configure `reqwest::blocking::Client::builder()` with:
     - `.redirect(reqwest::redirect::Policy::none())` — **never follow HTTP `3xx` redirects** (prevents leaking POST body `token` to redirect targets).
     - `.connect_timeout(Duration::from_secs(5))`
     - `.timeout(Duration::from_secs(10))`
2. **HTTP Status Enforcement & Bounded Response Body Read (`MAX_RESPONSE_BYTES = 64 * 1024 * 1024`)**:
   - Inspect `resp.status()` before reading the body:
     - `3xx` redirects or non-429 `4xx` client errors: fail closed **immediately without retrying** with `TushareError::Http(format!("HTTP status {} (redirects/client errors not retried)", status.as_u16()))`.
     - `429 Too Many Requests` or `5xx` server errors: retry with existing backoff schedule (`RETRIES = 3`).
     - Only `status.is_success()` (`2xx`) proceeds to body read.
   - Replace unbounded `resp.text()` (`client.rs:220`) with bounded `read_response_bounded(resp, MAX_RESPONSE_BYTES)`:
     - Reads via `std::io::Read::take(resp, (MAX_RESPONSE_BYTES as u64) + 1)` into a `Vec<u8>`; if `bytes.len() > MAX_RESPONSE_BYTES`, fails closed with `TushareError::Http("response body exceeds 64 MiB limit")` (never OOMs).
     - Validates UTF-8, runs `self.reject_token_echo(&text)?`, then parses JSON.
   - Expose `#[cfg(test)] fn with_max_response_bytes(self, limit: usize) -> Self` (or internal field) so offline loopback HTTP tests exercise the oversize-body rejection with a tiny `1 KiB` cap.

### 4.4 Zero Raw Unatomic Production FS Writes (`9` `fs::write`, `7` `fs::rename`, `1` `fs::copy`)

Every single audited raw production file write/rename/copy site in `crates/alfars-cli/src/` migrates to clean L1 `alfars-persistence` atomic primitives:

| Baseline Site | Operation | Stage-3 Replacement |
|---|---|---|
| `config.rs:194` (`init_config`) | `fs::write` | L1 `publish_bytes_no_replace` (`create_parents: true`, `unix_mode: Some(0o600)`, `sync_parent: true`) |
| `health.rs:89` (`run_health` → `_health.json`) | `fs::write` | L1 `write_bytes_atomic` (`create_parents: true`, `unix_mode: Some(0o600)`, `sync_parent: true`) |
| `fetch.rs:314–315` (`mark_refresh_unit`) | `fs::write` + `fs::rename` | L1 `write_bytes_atomic` (`b"complete\n"`, `create_parents: true`, `unix_mode: Some(0o600)`, `sync_parent: true`) |
| `fetch.rs:1125` (`confirm_checkpoint_empty`) | `fs::write` (`.empty-pending`) | L1 `write_bytes_atomic` (`b""`, `create_parents: true`, `unix_mode: Some(0o600)`, `sync_parent: true`) |
| `fetch.rs:1133` (`finalize_checkpoint_empty`) | `fs::write` (`.empty`) | L1 `write_bytes_atomic` (`b""`, `create_parents: true`, `unix_mode: Some(0o600)`, `sync_parent: true`) |
| `fetch.rs:1848` (`prune_stale_checkpoints`) | `fs::write` (`.empty-pending`) | L1 `write_bytes_atomic` (`format!("{source_observed_at}\n").as_bytes()`, `create_parents: true`, `unix_mode: Some(0o600)`, `sync_parent: true`) |
| `fetch.rs:2301, 2354` (`run_index_weight`) | `2 × fs::write` (`.unsupported`) | L1 `write_bytes_atomic` (`b""`, `create_parents: true`, `unix_mode: Some(0o600)`, `sync_parent: true`) |
| `fetch.rs:3081–3082` (`save_report_quota`) | `fs::write` + `fs::rename` | L1 `write_bytes_atomic` (`create_parents: true`, `unix_mode: Some(0o600)`, `sync_parent: true`) |
| `hive_write.rs:467` (`seed_observed_empty_version`) | `write_parquet` tmp + `fs::rename` | L1 `publish_bytes_no_replace` / `write_with_atomic` or L1 `alfars_persistence::fs::rename_no_replace` + `sync_directory` (zero torn files, no silent overwrite of existing immutable PIT version) |
| `hive_write.rs:615, 628, 630, 632` (`atomic_swap_table`) | `4 × fs::rename` (directory swap) | Keep crash-safe directory backup/swap/rollback sequence with explicit L1 `alfars_persistence::fs::sync_directory` on parent directories after every swap transition and `O_NOFOLLOW` pre-checks (note: POSIX directory replacement requires directory rename; `sync_directory` makes transitions crash-durable) |
| `migrate.rs:254` (`migrate_year` day shard) | `fs::copy` | L1 `write_with_atomic(&target, &AtomicWriteOptions { create_parents: true, unix_mode: Some(0o600), sync_parent: true }, |dst| { std::io::copy(&mut src, dst)... })` (zero partial parquet shards on crash) |

### 4.5 Uniform CLI UX, `BrokenPipe` Safety & 19th Strict Lint Ratchet

1. **Uniform `-h`/`--help` and `-V`/`--version` on All `5` Binaries**:
   - `alfars`: add `-V` / `--version` (prints `alfars <CARGO_PKG_VERSION>`), preserve `-h` / `--help`.
   - `alfars-coordinator` & `alfars-worker`: shared via `alfars_cli::cluster::parse_config_cli_args` (`-h`/`--help`, `-V`/`--version`).
   - `fetch-tushare`: add `-h`/`--help` (prints concise usage & target/flag reference, exits `0`) and `-V`/`--version` (prints `fetch-tushare <CARGO_PKG_VERSION>`, exits `0`).
   - `migrate_lake`: add `-h`/`--help` (prints usage, defaults, and 4-digit `--years` format, exits `0`) and `-V`/`--version` (prints `migrate_lake <CARGO_PKG_VERSION>`, exits `0`).
2. **Zero `println!`/`eprintln!` Panics**:
   - Every stdout/stderr write in `crates/alfars-cli/src/bin/*.rs` and `crates/alfars-cli/src/ingest/tushare/health.rs` uses `cluster::{write_stdout_line, write_stderr_line}` (handling `ErrorKind::BrokenPipe` gracefully without panicking and satisfying `clippy::print_stdout` + `clippy::print_stderr`).
3. **19th / 21 `[strict_lint_ratchet]` Lock (`crates/alfars-cli/src/lib.rs`)**:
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
   Locked in `tools/policy.toml [strict_lint_ratchet].crates`.
4. **All `5` Binary Roots Locked on `#![forbid(unsafe_code)]` + 6-Lint Strict Deny**:
   - Add all `5` bin roots (`crates/alfars-cli/src/bin/{alfars, alfars_coordinator, alfars_worker, fetch_tushare, migrate_lake}.rs`) to `tools/policy.toml [unsafe_audit].forbid_crates`.
   - Enforce `#![forbid(unsafe_code)]` + `#![cfg_attr(not(test), deny(unreachable_pub, clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::print_stdout, clippy::print_stderr, clippy::unused_self, clippy::allow_attributes_without_reason))]` on every bin root (omitting only `unused_crate_dependencies`, which is enforced strictly on `lib.rs` because multi-bin packages share `[dependencies]`).

---

## 5. Offline CI Test Revival (`93+` Tests in `cargo test -p alfars-cli --lib --bins`)

Baseline `cargo test -p alfars-cli --lib --bins` has `102` total tests (`86` passing, `14` failing offline, `2` ignored) and is absent from `Makefile` and `.github/workflows/ci.yml`. Stage 3 revives and expands the suite to **`108+` offline passing tests** enrolled in both `Makefile` (`test-rust`) and `.github/workflows/ci.yml`:

| Category | Exact Tests & Baseline Cause | Stage-3 Action | Net Offline Passing |
|---|---|---|---|
| **Baseline passing tests** | `84` `--lib` + `2` bin tests (`coordinator`, `worker`) | Retained & verified across new submodules (`fetch/*`, `hive_write`, `hive_migrate`, `cluster`, `state`). | **`86`** |
| **`4` rotted manifest-count tests** | `table::tests::tushare_sw2014_manifest` (`table.rs:1145`: expects `74`/`73` vs actual `79`/`78`); `fetch::tests::tushare_resolve_names` (`fetch.rs:4755`: expects `66` & omits `moneyflow`, `fund_nav`, `fund_portfolio`, `fund_div`, `fut_holding`, `fut_wsr`); `tushare_raw_only_legacy_manifest_bootstraps_prerequisites_in_memory` (`fetch.rs:5279`) & `tushare_legacy_manifest_full_rerun_is_idempotent` (`fetch.rs:5353`: `legacy_fixture_names` excluded only 2 tables instead of the 50-table baseline cohort). | Update `tushare_sw2014_manifest` & `tushare_resolve_names` to the current `79`-table manifest (`78` unique API names, full `market`/`etf`/`commodity`/`cb` lists); scope `legacy_fixture_names` explicitly to the `50`-table historical fixture list so `EXPECTED_CALLS` (`61`/`73`) exercises the exact intended mock-server protocol offline. | **`+4`** (`90`) |
| **`3` local-fixture `migrate.rs` tests** | `migrate_sample_zip_value_level_identical`, `migrate_gate_blocks_value_divergence`, `discover_years_finds_dirs_and_zips` (`migrate.rs:342–452` depended on missing `target/tmp/cr057alpha_config_anchor/lake/20110104.parquet`). | Replace `real_lake()` with a deterministic, explicitly labeled **synthetic Arrow/Parquet day-file generator** inside `tempfile::tempdir()` (two distinct synthetic `RecordBatch` day files `20110104.parquet` & `20110105.parquet`) so all `3` migration & value-divergence gate tests run offline reliably. | **`+3`** (`93`) |
| **`7` real-lake `targeted_tests.rs` tests + `#[path]` removal** | `targeted_tests.rs` (`7` tests requiring `.data/tushare` local lake; `targeted_tests.rs:20` imported `alfars_data::legacy::execution::compact_cutoff`; `targeted_tests.rs:85` imported `LEGACY_RETIRED_L2_CODES`; `targeted_tests.rs:267` imported `alfars_data::legacy::research::universe`). | Delete `#[path = "targeted_tests.rs"]` and `targeted_tests.rs`. Absorb the `6` CLI publication/PIT/retired-code real-lake tests into clean `#[ignore = "requires local real Tushare lake via ALFARS_TEST_TUSHARE_ROOT"]` tests using clean L1 `RETIRED_SW2014_L2_CODES` and standard compact UTC timestamp formatting (zero legacy imports); delete `tushare_targeted_real_universe_and_benchmark_owner` (tested L1 `UniverseLake`, not CLI). | `0` offline failures (`6` clean `#[ignore]`) |
| **Deleted `lob_archive` ignored test** | `lob_archive::tests::lob_experiment_real_corpus_decode` (`#[ignore]`) | Deleted alongside `lob_archive.rs`. | — |
| **New security, raw-FS, HTTP, drift, state & CLI tests (`15+`)** | Previously untested security/CLI invariants + relocated `alfars-data` write-side tests. | Add offline tests covering: (1) `migrate` rejects `--years ../../etc`, `--years 202a`, zip-bomb entry & total byte caps, path-traversal zip entries; (2) `config` redacts `SecretBytes` token in `Debug`, `init_config` enforces `0o600` & atomic create-new / symlink rejection, `O_NOFOLLOW` rejects symlinked TOML/`.env` & oversize files; (3) `client` loopback mock server proves `302` redirect is NOT followed, `500` fails closed, oversize body fails closed; (4) `table` proves exhaustive `FullRefreshSchedule` alignment & `TableKind::Date` coverage of newer tables; (5) `state` relocated concurrent `FetchLocks` & `WritableFetchState::save` merge-on-save + lock-release-on-corrupt-state tests; (6) `cluster` + all `5` bin parsers verify `-h`/`--help`, `-V`/`--version`, and invalid flag rejection. | **`+15+`** (**`108+`**) |

### CI & `Makefile` Commands (Stage 3 Exit)

- `Makefile` (`test-rust`) and `.github/workflows/ci.yml`:
  - Add `-p alfars-cli` to `--lib` and enroll `cargo test -p alfars-cli --bins` (or `cargo test -p alfars-cli --lib --bins`).
  - Keep `cargo clippy -p alfars-server -p alfars-cli --bins --no-deps -- -D warnings` green with all `5` bins under `#![forbid(unsafe_code)]` + 6-lint strict deny and `lib.rs` under 7/7 `[strict_lint_ratchet]`.

---

## 6. Future Extensions (Not Implemented in ADR-022 Stages 2–3)

- **Decoupling `SecurityCodeHistory` from `crates/alfars-data/src/storage/sources/tushare/source.rs:213, 292`**: If Stage 2 determines that `SecurityCodeHistory` depends deeply on `alfars_data::legacy::research::universe`, retiring that final internal seam belongs to a dedicated `alfars-data` legacy-drainage follow-up rather than expanding ADR-022's L4 scope.
- **Unifying `alfars-cli` CLI flag parsing on a single declarative parser crate**: Adding `clap` would expand external dependencies and compile time across all 5 binaries; minimal zero-dep parsers over `OsString` slices remain preferred until subcommand complexity justifies a parser crate.
- **Replacing legacy `FetchLock` inside `alfars_data::legacy::research`**: Once `alfars-data`'s remaining internal `legacy::research` modules retire or migrate to L1 `alfars-persistence`, `lake_lock.rs` can be deleted completely in a future `alfars-data` cleanup.
