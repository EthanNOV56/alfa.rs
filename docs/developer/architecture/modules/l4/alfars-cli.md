# `alfars-cli` Architecture

> Layer: **L4 Surface / Write-Side Ingest, Lake Migration & Distributed Cluster CLIs (`alfars-cli` · 100% Legacy-Free)** · Governing ADR: [ADR-022](../../../decisions/ADR-022-l4-facade-server-and-cli-decomposition.md) (**Accepted / Implemented — Stages 1–3 Complete · 19th / 21 7/7 `[strict_lint_ratchet]` Crate**)
> Scope: **Implemented living architecture & boundaries (ADR-022 Stages 2–3 Complete)** contrasted against the verified pre-ADR-022 baseline (`f1b09cf`). Behavioral specifications live in [`specifications/l4/alfars-cli.md`](../../../specifications/l4/alfars-cli.md).

## Purpose & Responsibility Boundaries

- **Owns (Implemented — ADR-022 Stages 2–3 Complete)**:
  - **Five hardened pure-Rust operational binaries (`#![forbid(unsafe_code)]` + 6-lint strict deny on every bin root)** over a balanced internal library:
    - `alfars` (`bin/alfars.rs`): Project CLI (`alfars init [--config PATH]`) writing the starter config atomically with `0o600` + `O_EXCL` create-new semantics.
    - `alfars-coordinator` (`bin/alfars_coordinator.rs`) & `alfars-worker` (`bin/alfars_worker.rs`): Thin signal-coordinated wrappers over shared `alfars_cli::cluster`, owning `tokio::signal` (`SIGINT`/`SIGTERM`) shutdown over synchronous L3 [`alfars-distributed`](../l3/alfars-distributed.md) runtimes.
    - `fetch-tushare` (`bin/fetch_tushare.rs`): Write-side Tushare Pro HTTP acquisition, rate-limited retry, immutable raw `.json.lz4` archival (over L1 `alfars-persistence::compress`), Parquet Hive/PIT publication, atomic `_fetch_state.json` & `ExclusiveFileLock` table locking, and read-only `--health` diagnostics.
    - `migrate_lake` (`bin/migrate_lake.rs`): Local Parquet daily-lake to Hive-layout migration with strict 4-digit `--years`, zip-bomb-bounded archive extraction, atomic target publication, and exact Arrow batch value-level verification gates.
  - **Exclusive heavy-dependency owner** of `tracing-appender` and `time` (`tools/policy.toml [architecture.heavy_deps]`).
- **Write-Side L4 vs. Read-Only L1 Principle (ADR-008 Alignment)**:
  - Per [ADR-008](../../../decisions/ADR-008-l1-data-plane-decomposition.md), L1 [`alfars-data`](../l1/alfars-data.md) owns **read-only** Hive/PIT scanning, `FetchState` schema/getters, and `RETIRED_SW2014_L2_CODES`, whereas L4 `alfars-cli` exclusively owns **write-side** vendor HTTP fetching, per-table `FetchLocks` (via clean L1 `ExclusiveFileLock`), atomic `FetchState` writes (`write_bytes_atomic`), raw archival, and `publish_backup_listing`.
- **Does NOT Own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Private-archive LOB experiment harnesses (`lob_core`, `lob_experiment`, `lob_archive`)** → permanently deleted (`-1,191` LOC), triggering the **Domino Deletion of `alfars_executor::legacy::lob_experiment` (`-2,728` LOC)** (`-3,919` total LOB LOC) and removing `alfars-executor`, `csv`, and `encoding_rs` from `alfars-cli`.
  - **Read-only columnar market scans, PIT snapshot reading & `FetchState` read contract** → owned strictly by L1 [`alfars-data`](../l1/alfars-data.md).
  - **OS atomic writes, `ExclusiveFileLock`, `O_NOFOLLOW` bounded readers, `SecretBytes` & `lz4` compression** → owned strictly by 100% legacy-free L1 [`alfars-persistence`](../l1/alfars-persistence.md).
  - **SHA-256 digests (`Sha256Sink`)** → owned strictly by L0a [`alfars-core`](../l0/README.md) (direct `sha2` is forbidden).
  - **Distributed coordination state machines & HTTP control-plane** → owned strictly by L3 [`alfars-distributed`](../l3/alfars-distributed.md) (CLI owns only arg parsing and OS signal loops).
  - **Axum HTTP serving & PyO3 bindings** → owned strictly by sibling L4 [`alfars-server`](alfars-server.md) and `alfars-py`.

## Pre-ADR-022 Baseline (`f1b09cf`) vs. Implemented Architecture (ADR-022 Stages 2–3 Complete)

> **Status**: `ADR-022` is **Accepted / Implemented (Stages 1–3 Complete)**. The left column records the verified baseline (`crates/alfars-cli` at commit `f1b09cf`); the right column records the verified implemented architecture.

| Dimension | Pre-ADR-022 Baseline (Verified, `f1b09cf`) | Implemented Architecture (ADR-022 Stages 2–3 Complete) |
|---|---|---|
| **Crate Footprint & Monoliths** | `20` `.rs` files (`13,386` LOC: `9,203` prod / `4,183` test; `7` bins + `13` lib files); `fetch.rs` (`3,431` prod / `6,008` total LOC) & `hive_write.rs` (`1,348` prod / `1,660` total LOC) monoliths; `1` `#[path = "targeted_tests.rs"]`; `1,191` LOC dead/private-`.7z` `lob_*` files; duplicated cluster CLI arg parsing. | **`26` `.rs` files (`14,263` LOC: `9,466` prod / `4,797` test; `5` thin bin roots + `21` lib files)**: `cluster.rs`, `ingest/migrate.rs`, `ingest/tushare/{config, table, state, logging, client, hive_write, hive_migrate, health}.rs`, `fetch.rs` + `7` acyclic `fetch/*` submodules; max prod `table.rs` **`1,027 ≤ 1,150` LOC**, `0` single-file dirs, `0` `mod.rs`, `0` `#[path]`, `0` cycles. |
| **Domino Deletion & Legacy Quarantine** | Consumes **`3`** allowlists — **SOLE** workspace consumer of `alfars_executor::legacy::lob_experiment` (`2,728` LOC), plus `alfars_data::legacy::{execution, research}` (keeping `tushare/source.rs` on `legacy_internal_seams`). | **100% legacy-free (`3 → 0` allowlists)** + **Domino Deletion of `alfars_executor::legacy::lob_experiment` (`-3,919` total LOB LOC)** (`26 → 25` workspace quarantine rules); read-only `FetchState` + `RETIRED_SW2014_L2_CODES` promoted to clean L1 `alfars_data::storage::sources::tushare::state`; write-side `FetchLocks`/`WritableFetchState`/`publish_backup_listing` owned in `alfars-cli` over L1 `ExclusiveFileLock` + `write_bytes_atomic`. |
| **Cargo Dependency Profile** | **`24` prod / `1` dev deps**: dead `dotenv`, direct `sha2`, LOB-only `alfars-executor`/`csv`/`encoding_rs`, test-only `tempfile` in `[dependencies]`, unused dev `alfars-data[test-support]`. | **`18` prod / `1` dev deps** (`-6` prod): dropped `dotenv`, `sha2` (→ L0a `Sha256Sink`), `alfars-executor`, `csv`, `encoding_rs`, and dev `alfars-data[test-support]`; demoted `tempfile` → `[dev-dependencies]`; `cluster.rs` genuinely uses `alfars-distributed` & `tokio` in `lib.rs`. |
| **Security, Raw-FS, HTTP & CLI UX** | Plaintext `token` in `TushareConfig` `Debug`; raw `fs::write` (`9`), `fs::rename` (`7`), `fs::copy` (`1`); `alfars init` lacks `0o600`/`O_EXCL`; `--years ../../foo` traversal & arbitrary `remove_dir_all` + zip-bomb in `migrate.rs`; unhardened `reqwest` redirects/status/body-cap; `hive_write.rs` `FULL_DAILY`/`DATE_KIND_NAMES` registry drift; missing `--help`/`--version` & `BrokenPipe` panics; `5/7` bins missing `#![forbid(unsafe_code)]`. | All defects closed: redacted L1 `SecretBytes` token, `O_NOFOLLOW` bounded `.env`/TOML, `0o600` `publish_bytes_no_replace` `alfars init`, strict 4-digit `validate_year` + zip-bomb extraction cap + guarded `secs > 0.0`, hardened `reqwest` (no redirects, 5s connect timeout, status check, 64 MiB cap, fail-closed `Mutex`), L1 atomic writes & `ExclusiveFileLock` + `sync_directory` swaps, single-source `TableSpec::refresh_schedule`, `--help`/`--version`, `BrokenPipe`-safe `write_stdout_line`/`write_stderr_line`. |
| **Lint Ratchet & CI Revival** | `lib.rs` NOT on `[strict_lint_ratchet]`; `5/7` bins missing `#![forbid(unsafe_code)]`; `0/102` tests in CI (`14` offline failures: `4` rotted manifest counts, `3` local-fixture `migrate`, `7` local-lake `targeted_tests`). | **`19th / 21` 7/7 `[strict_lint_ratchet]` crate** (`crates/alfars-cli/src/lib.rs`) + **`#![forbid(unsafe_code)]` (in `[unsafe_audit].forbid_crates`) & 6-lint strict deny on all `5` bin roots**; `4` rotted + `3` syntheticized `migrate` tests fixed, `7` real-lake tests cleanly `#[ignore]`d, security/HTTP/FS/CLI regressions added, and `cargo test -p alfars-cli --lib --bins` (**`118` offline passing tests**: `113` lib + `5` bin) enrolled in `Makefile` & CI. |

## Cross-Layer Seam: L4 Operational CLIs (`alfars-cli` ↔ L0/L1/L3)

`alfars-cli` sits strictly at **L4** (zero downstream workspace crates) and carries **zero direct L2 dependencies** once `alfars-executor` is dropped alongside `lob_*`:

```text
[Operators & Cron / Shell Pipelines]
  alfars init · alfars-coordinator · alfars-worker · fetch-tushare · migrate_lake
                                  │
                                  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ L4 · crates/alfars-cli (100% Legacy-Free · 19th Ratchet · 5 Hardened Bins) │
│   cluster.rs       (Shared Arg Parsing · tokio::signal Coordinator/Worker) │
│   ingest/migrate.rs(4-Digit Years · Zip-Bomb Cap · Value-Level Gate)       │
│   ingest/tushare/  (config · table · state · logging · client · health ·   │
│                     hive_write/* · fetch/* — Write-Side Acquisition)       │
└──────────┬──────────────────────────────┬──────────────────────────────────┘
           ▼                              ▼
  [L3 Distributed Runtime]       [L0 & L1 Clean Core Planes (Zero L2!)]
  alfars-distributed             alfars-data        (Read-Only Hive/PIT, FetchState,
  (run_research_coordinator_until,                   RETIRED_SW2014_L2_CODES)
   run_research_worker)          alfars-persistence (100% Legacy-Free: ExclusiveFileLock,
                                                     write_bytes_atomic, SecretBytes,
                                                     O_NOFOLLOW Readers, Lz4StreamEncoder)
                                 alfars-core        (Sha256Sink · Time)
```

## Implemented Module Topology (Rust 2024 Edition — ADR-022 Stages 2–3 Complete)

```mermaid
flowchart TB
    subgraph BINS["5 Hardened Binary Roots (#![forbid(unsafe_code)] · 6-Lint Strict Deny · --help/--version · BrokenPipe-safe IO)"]
        b_alf["bin/alfars.rs (alfars init · 0o600 O_EXCL)"]
        b_crd["bin/alfars_coordinator.rs (Coordinator Signal Loop)"]
        b_wrk["bin/alfars_worker.rs (Worker Runner)"]
        b_fch["bin/fetch_tushare.rs (Tushare CLI & --health)"]
        b_mig["bin/migrate_lake.rs (Hive Migration CLI)"]
    end

    subgraph LIB["L4 · crates/alfars-cli Library (7/7 [strict_lint_ratchet] 19th/21 · Zero Legacy · Zero #[path])"]
        cls["cluster.rs (Shared CliAction · parse_config_cli_args · Coordinator/Worker Runners · BrokenPipe-safe IO)"]
        mig["ingest/migrate.rs (4-Digit validate_year · Bounded Zip Extract · L1 Atomic Copy · Value Gate)"]

        t_cfg["ingest/tushare/config.rs (SecretBytes Token · O_NOFOLLOW TOML/.env · 0o600 publish_bytes_no_replace)"]
        t_tbl["ingest/tushare/table.rs (Single-Source TABLES · Groups · FullRefreshSchedule Metadata)"]
        t_stt["ingest/tushare/state.rs (FetchLocks over L1 ExclusiveFileLock · WritableFetchState · write_atomic_0600 · Fail Log)"]
        t_log["ingest/tushare/logging.rs (Daily Rolling tracing-appender)"]
        t_cli["ingest/tushare/client.rs (Hardened reqwest · No Redirects · 64 MiB Cap · Fail-Closed Mutex · L1 LZ4 Archive)"]
        t_hw["ingest/tushare/{hive_write, hive_migrate}.rs (L0a Sha256Sink · L1 Atomic Swap & Empty PIT Seed · TableSpec Migration)"]
        t_fch["ingest/tushare/fetch.rs + 7 fetch/* Modules (state · pit · compact · runners · index_weight · report_rc · dispatch)"]
        t_hlt["ingest/tushare/health.rs (Read-Only Lake Health Diagnostics · Atomic _health.json · tracing::warn!)"]

        t_stt --> t_cfg
        t_cli --> t_cfg
        t_cli --> t_stt
        t_hw --> t_cfg
        t_hw --> t_tbl
        t_hw --> t_stt
        t_fch --> t_cfg
        t_fch --> t_tbl
        t_fch --> t_stt
        t_fch --> t_cli
        t_fch --> t_hw
        t_hlt --> t_cfg
        t_hlt --> t_tbl
        t_hlt --> t_stt
        t_hlt --> t_hw
        t_hlt --> t_fch
    end

    b_alf --> cls
    b_alf --> t_cfg
    b_crd --> cls
    b_wrk --> cls
    b_fch --> cls
    b_fch --> t_cfg
    b_fch --> t_stt
    b_fch --> t_log
    b_fch --> t_cli
    b_fch --> t_fch
    b_fch --> t_hlt
    b_mig --> cls
    b_mig --> mig
```

```text
crates/alfars-cli/src/                 # Balanced Acyclic Rust 2024 Layout (26 files · 0 single-file dirs · 0 mod.rs · 0 #[path] · 0 cycles · max prod 1,027 <= 1,150 LOC)
├── lib.rs                             # `#![forbid(unsafe_code)]`, 7/7 `[strict_lint_ratchet]` (19th / 21), `pub mod cluster; pub mod ingest;`
├── cluster.rs                         # Shared `CliAction`, `parse_config_cli_args`, `run_coordinator_with_signals`, `run_worker`, `write_stdout_line`, `write_stderr_line`
├── ingest.rs                          # `pub mod migrate; pub mod tushare;`
├── ingest/
│   ├── migrate.rs                     # Strict 4-digit `validate_year`, zip-bomb caps, L1 `write_with_atomic`, exact Arrow batch value-level gate
│   ├── tushare.rs                     # Facade module exporting Tushare acquisition submodules
│   └── tushare/
│       ├── config.rs                  # Redacted `SecretBytes` token, `O_NOFOLLOW` bounded `.env`/TOML reader, `0o600` `publish_bytes_no_replace` `init_config`
│       ├── table.rs                   # Single-source `TABLES` manifest (`FullRefreshSchedule::{Daily, Weekly}` eliminates `hive_write` drift)
│       ├── state.rs                   # Write-side `FetchLocks` (L1 `ExclusiveFileLock`), `WritableFetchState`, `write_atomic_0600`, fail log, date helpers
│       ├── logging.rs                 # Exclusive `tracing-appender` / `time` rolling file logger
│       ├── client.rs                  # Hardened blocking `reqwest` (no redirects, 5s connect timeout, status & 64 MiB cap, fail-closed Mutex), L1 LZ4 archive
│       ├── hive_write.rs              # Schema hash (L0a `Sha256Sink`), `rows_to_batch`, PIT archival, `publish_bytes_no_replace` empty seed, `sync_directory` table swap
│       ├── hive_migrate.rs            # `migrate_table` / `verify_table` reading schedule & kind directly from `table::TableSpec`
│       ├── fetch.rs                   # Thin facade re-exporting public `fetch::*` API
│       ├── fetch/                     # 7 cohesive acyclic sibling subfiles (0 single-file dirs, max prod 1,009 LOC)
│       │   ├── state.rs               #   [Depth 0] Pending-run lifecycle, L1 atomic refresh/empty markers, schema promotion guard, window helpers
│       │   ├── pit.rs                 #   [Depth 1] `ensure_pit_baseline`, `run_full`, `bootstrap_full_prerequisite`, `universe_codes`, `trade_dates`
│       │   ├── compact.rs             #   [Depth 2] `compact_shards_to_hive`, atomic `prune_stale_checkpoints`, stock page merge/trim
│       │   ├── runners.rs             #   [Depth 3] `run_date`, `run_index`, `run_stock`, `run_classify` (clean L1 `RETIRED_SW2014_L2_CODES`)
│       │   ├── index_weight.rs        #   [Depth 3] `run_index_weight`, `refresh_index_weight_code`, `refresh_backup_listing_date`, `publish_backup_listing`
│       │   ├── report_rc.rs           #   [Depth 3] `run_report_rc`, atomic `save_report_quota`, raw/sample helpers
│       │   └── dispatch.rs            #   [Depth 4] `resolve_names`, `run_target`, `run_resolved_targets`, `run_raw_only`, `run_sample`
│       └── health.rs                  # Read-only `--health` diagnostics, L1 atomic `_health.json`, `tracing::warn!` alerts
└── bin/                               # 5 hardened binary roots (all in `[unsafe_audit].forbid_crates` + 6-lint strict deny; `lob_*` deleted)
    ├── alfars.rs                      # `alfars init [--config PATH]` (`-h/--help`, `-V/--version`, `BrokenPipe`-safe IO)
    ├── alfars_coordinator.rs          # Thin wrapper over `alfars_cli::cluster`
    ├── alfars_worker.rs               # Thin wrapper over `alfars_cli::cluster`
    ├── fetch_tushare.rs               # Tushare acquisition & health CLI (`-h/--help`, `-V/--version`, `cb` support, `BrokenPipe`-safe IO)
    └── migrate_lake.rs                # Hive migration CLI (`-h/--help`, `-V/--version`, strict 4-digit `--years`, guarded `secs > 0.0`, `BrokenPipe`-safe IO)
```

### Internal Acyclic Dependency Rules

- **Strict Acyclic Module DAG (`0` cycles, `0` `#[path]`, `0` single-file dirs)**:
  - `cluster.rs` is completely independent of `ingest/*` (`cluster ⊥ ingest`).
  - `ingest/migrate.rs` is completely independent of `ingest/tushare/*` (`migrate ⊥ tushare`).
  - Inside `ingest/tushare/`: `{config, table, logging}` are leaves; `state` → `{config}`; `client` → `{config, state}`; `hive_write/*` → `{config, table, state}`; `fetch/*` → `{config, table, state, client, hive_write}`; `health` → `{config, table, state, hive_write, fetch}`.
  - All `5` binaries depend strictly downward on `alfars_cli` library modules (never on one another).

## Domino Deletion, Legacy Exit & Dependency Diet

### `lob_experiment` Domino Deletion (`-3,919` Total LOC) & Legacy Exit (`3 → 0` Allowlists)

| # | Baseline Allowlist (`f1b09cf`) | Baseline Consumer Role | Target Stage-2 Action | Workspace Outcome |
|---|---|---|---|---|
| **1** | `alfars_executor::legacy::lob_experiment` | **Sole consumer** (`lob_archive.rs` `752` + `bin/lob_core.rs` `171` + `bin/lob_experiment.rs` `268` = `1,191` LOC) | **Domino Deletion**: delete all `3` CLI files AND delete `crates/alfars-executor/src/legacy/lob_experiment/` (`6` files, `2,728` LOC); drop `alfars-executor`, `csv`, `encoding_rs`. | **`-3,919` total LOC deleted**; quarantine rule removed workspace-wide (`26 → 25`) |
| **2** | `alfars_data::legacy::execution` | `targeted_tests.rs:20` (`compact_cutoff`) | Migrate/gate real-lake tests cleanly and eliminate `#[path = "targeted_tests.rs"]`. | **Exited (`3 → 2` crates)** |
| **3** | `alfars_data::legacy::research` | `lake_lock::{FetchState, FetchLocks, ...}`, `publish_backup_listing`, `LEGACY_RETIRED_L2_CODES`, `targeted_tests.rs:267` | Promote read-only `FetchState` + `RETIRED_SW2014_L2_CODES` into clean L1 `alfars_data::storage::sources::tushare`; own write-side `FetchLocks` (L1 `ExclusiveFileLock`), atomic `FetchState::save` & `publish_backup_listing` in `alfars-cli`. *(Note: `tushare/source.rs:213, 292` also references `SecurityCodeHistory`; Stage 2 evaluates decoupling that remaining hook to retire `tushare/source.rs` completely from `legacy_internal_seams` [`4 → 3`].)* | **Exited (`7 → 6` crates)**; `alfars-cli` **100% legacy-free** |

### Manifest Diet (`24 prod / 1 dev` → `18 prod / 1 dev`)

| Dependency Group | Pre-ADR-022 Baseline (`f1b09cf`) | Target State (ADR-022 Stage 2) |
|---|---|---|
| **Retained Workspace Production Deps (`4`)** | `alfars-core`, `alfars-data`, `alfars-distributed`, `alfars-persistence` | **All `4` retained** (**zero direct L2 dependencies**; `alfars-distributed` genuinely used in `lib.rs` via `cluster.rs`) |
| **Retained External Production Deps (`14`)** | `anyhow`, `arrow`, `chrono`, `parquet`, `reqwest`, `serde`, `serde_json`, `time`, `tokio`, `toml`, `tracing`, `tracing-appender`, `tracing-subscriber`, `zip` | **All `14` retained** (`4 + 14 = 18` prod deps; `tracing-appender` & `time` exclusively isolated to `alfars-cli`) |
| **Dropped / Demoted Production Deps (`6`)** | `dotenv` (dead), `sha2` (→ L0a `Sha256Sink`), `alfars-executor` (LOB-only), `csv` (LOB-only), `encoding_rs` (LOB-only), `tempfile` (test-only) | **`5` dropped + `tempfile` demoted to `[dev-dependencies]`** (`24 → 18` prod deps) |
| **Dev Dependencies (`1 → 1`)** | `alfars-data[test-support]` (unused) | **`1` dev dep** (`tempfile`; unused `alfars-data[test-support]` dropped) |

## Security, Raw-FS, HTTP, UX & CI Defect Register (Closed in Stages 2–3)

| # | Severity | Baseline Location (`f1b09cf`) | Defect Summary | Target Structural Fix |
|---|---|---|---|---|
| **1** | **Critical (Path Traversal & Arbitrary Delete)** | `ingest/migrate.rs:224–278`, `bin/migrate_lake.rs:46–51` | `--years ../../foo` passes unvalidated into `src_root.join(year)` and `out_root.join(".staging").join(year)`, enabling traversal and arbitrary `remove_dir_all(&staging)`. | Reject any `--years` / `--full-verify` token that is not strictly 4 ASCII digits (`YYYY`) inside both CLI parsing and `migrate_year` before constructing any path. |
| **2** | **High (Zip-Bomb DoS)** | `ingest/migrate.rs:106–127` | `extract_zip` calls unbounded `std::io::copy(&mut entry, &mut out)` with zero per-entry or total extracted byte cap. | Bound every zip entry and archive total with `.take(limit + 1)` caps and fail closed before exhausting disk. |
| **3** | **High (Credential Leak & Weak File Mode)** | `ingest/tushare/config.rs:23–26, 77, 194, 221` | `TushareConfig` derives `Debug` printing plaintext `token`; `.env`/TOML reads use unbounded `std::fs::read_to_string`; `init_config` uses `std::fs::write` without `0o600` or `O_EXCL`. | Store token in redacted L1 `SecretBytes` with custom `Debug`; read `.env`/TOML via L1 `O_NOFOLLOW` bounded readers; write `init_config` with atomic create-new (`O_EXCL`) and `0o600` permissions on Unix. |
| **4** | **High (Raw Unatomic Production FS Writes)** | `fetch.rs`, `hive_write.rs`, `health.rs`, `migrate.rs` (`9` `fs::write`, `7` `fs::rename`, `1` `fs::copy`) | Marker files, state updates, health reports, and migrated parquet shards use raw `std::fs::write`/`rename`/`copy`, risking torn files on crash or symlink races. | Route production writes and file publications through clean L1 `alfars-persistence` (`write_bytes_atomic`, `write_with_atomic`, `ExclusiveFileLock`) and safe staging swaps. |
| **5** | **High (Unhardened HTTP Client)** | `ingest/tushare/client.rs:148–215` | `reqwest::blocking::Client` follows redirects by default (potentially leaking token on redirect), omits explicit HTTP status checks, and calls unbounded `.text()`. | Set `redirect::Policy::none()`, add explicit `connect_timeout`, verify `status().is_success()`, and read response bodies through an explicit maximum byte cap. |
| **6** | **Medium (Manifest Registry Drift)** | `ingest/tushare/hive_write.rs:817–863` | Hardcoded `FULL_DAILY`/`FULL_WEEKLY`/`DATE_KIND_NAMES` arrays duplicate and drift from `table::TABLES`. | Derive refresh schedule and table kind directly from `table::TableSpec` metadata (single source of truth). |
| **7** | **Medium (CLI UX & `BrokenPipe` Panics)** | `bin/{alfars, fetch_tushare, migrate_lake, alfars_coordinator, alfars_worker}.rs` | `fetch-tushare` and `migrate_lake` lack `--help`/`--version`; all bins call panicking `println!`/`eprintln!` (failing `clippy::print_stdout`/`print_stderr` and panicking on `BrokenPipe`). | Implement uniform `-h`/`--help` and `-V`/`--version` across all `5` binaries and emit output via `writeln!(std::io::stdout().lock(), ...)` / `stderr()` handling `ErrorKind::BrokenPipe` gracefully. |
| **8** | **High (Missing Unsafe Forbid, Ratchet & CI Blindness)** | `bin/*.rs`, `Makefile`, `.github/workflows/ci.yml`, `table.rs`, `migrate.rs`, `targeted_tests.rs` | `5/7` bins omit `#![forbid(unsafe_code)]`; `lib.rs` outside `[strict_lint_ratchet]`; `0/102` tests run in CI (`14` offline failures: `4` rotted manifest counts, `3` local-fixture `migrate`, `7` local-lake `targeted_tests`). | Lock `crates/alfars-cli/src/lib.rs` as **19th / 21** 7/7 `[strict_lint_ratchet]` crate + `#![forbid(unsafe_code)]` & 6-lint strict deny on all `5` bin roots; repair `4` rotted counts, syntheticize `3` `migrate` tests, cleanly gate `7` real-lake tests, add security/CLI regressions, and enroll `cargo test -p alfars-cli --lib --bins` (`93+` offline tests) in `Makefile` & CI. |

## Architectural Invariants

- **100% Legacy-Free & `lob_experiment` Domino Deletion**: `alfars-cli` consumes **`0`** `[architecture.legacy_quarantine]` allowlists (`3 → 0`), defines **`0`** `legacy/` modules, and permanently deletes `lob_*` + `alfars_executor::legacy::lob_experiment` (`-3,919` total LOC).
- **Clean Manifest (`18` Prod / `1` Dev) & Zero Direct L2 Deps**: `dotenv`, `sha2`, `alfars-executor`, `csv`, `encoding_rs`, and dev `alfars-data[test-support]` are permanently removed; `tempfile` is dev-only; `tracing-appender` and `time` remain exclusively isolated to `alfars-cli`.
- **Balanced Acyclic Rust 2024 Layout**: `0` single-file subdirectories, `0` `mod.rs`, `0` `#[path]`, `0` internal cycles, max prod file `≤ ~1,150` LOC, shared `cluster.rs` genuinely consumed by `lib.rs` and both cluster binaries.
- **Zero Unremediated Security, Raw-FS, HTTP & CLI Defects**: Redacted `SecretBytes` token, `O_NOFOLLOW` bounded `.env`/TOML, `0o600` `O_EXCL` `alfars init`, strict 4-digit `--years`, zip-bomb extraction cap, hardened no-redirect/bounded `reqwest`, L1 atomic writes & `ExclusiveFileLock`, single-source `TableSpec` metadata, `--help`/`--version`, and `BrokenPipe`-safe `writeln!`.
- **19th 7/7 `[strict_lint_ratchet]` Crate, Bin Safety & Offline CI**: `crates/alfars-cli/src/lib.rs` locked on 7/7 `[strict_lint_ratchet]`, all `5` bin roots locked in `[unsafe_audit].forbid_crates` + 6-lint strict deny, and `118` offline `--lib --bins` tests (`113` lib + `5` bin, plus `7` cleanly `#[ignore]`d) green in `Makefile` and `.github/workflows/ci.yml`.
