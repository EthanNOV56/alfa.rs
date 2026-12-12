# L1 Physical IO & Data Primitives (`alfars-data`, `alfars-persistence`)

> Governing decisions: [ADR-006](../../../decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md), [ADR-007](../../../decisions/ADR-007-l0-core-contracts-decomposition.md), [ADR-008](../../../decisions/ADR-008-l1-data-plane-decomposition.md), [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md), and [ADR-024](../../../decisions/ADR-024-workspace-zero-legacy-data-strict-lint-and-granularity.md).
> Scope: **Living architectural boundaries & topology** — concrete API contracts and algorithm notes live under [`specifications/l1/`](../../../specifications/README.md) and [`algorithms/l1/`](../../../algorithms/README.md).

## Layer Split: Data-Plane vs. Control-Plane

L1 partitions all physical I/O into two orthogonal planes with distinct dependency profiles and zero cyclic edges:

| Crate | Plane | Architectural Role | Physical Dependencies |
|---|---|---|---|
| `alfars-data` | **Data-Plane** | **100% Legacy-Free** (`21st / 21` `[strict_lint_ratchet]`, `0` SCC cycles, `106` files, `max_prod_loc = 1,421`): read-only market fact ingestion, uniform source parsers, PIT multi-table/cross-frequency panel alignment, promoted Tushare PIT/mining readers, and unified batch/streaming market feeds (`146` offline `--lib` + `60` integration tests in CI). | `arrow`/`parquet 60.2`, `rayon`, `csv`, read-only `clickhouse`/`reqwest`, `calamine 0.40`, `rustix` / Windows `cap-std` (zero `datafusion`, zero `dotenv`/`uuid`/`sha2`, zero write-side vendor scrapers) |
| `alfars-persistence` | **Control-Plane** | **100% Legacy-Free** domain-neutral, container-format-agnostic Control-Plane state durability, OS atomic FS & byte-compression primitives (`error` ← `{fs, compress}` ← `atomic` ← `{blob, checkpoint, wal}`, `0` single-file subdirs, `max_prod_loc <= 1,165`): hardened OS secure FS (`O_NOFOLLOW | O_NONBLOCK`, `read_regular_nofollow_bounded`, `open_append_regular_nofollow`) & credential/scratch sandboxes, exclusive `lz4` byte-level block/bounded-decompress & streaming compression, cross-platform atomic writes/locks & stale-temp cleanup, SHA-256 CAS blobs + physical sweep, memory-budgeted atomic checkpoints, and append-only hash-chained WAL. | `lz4` (exclusive), OS FS primitives (`rustix`, Windows `cap-std`/`cap-fs-ext`/`winsafe`/`windows-permissions`/`zeroize`); strictly L0a `alfars-core` only — zero `alfars-contracts`, `arrow`, `parquet`, `datafusion`, `tokio`, `zip`, `crc32fast`, `flate2`, or `alfars-data` |

## Architectural Principles

1. **Single Authoritative Owner per Capability**:
   - Calendars & date arithmetic belong exclusively to L0a `alfars-core::time`.
   - OS secure filesystem primitives, byte-level `lz4` compression (`compress`), atomic file/directory publication, process file locks, crash-residual stale-temp cleanup, content-addressed SHA-256 blobs + physical sweep, atomic checkpoints, and append-only hash-chained WAL belong exclusively to L1 `alfars-persistence` (container-format agnostic; GC retention policies stay in L3).
   - Expression evaluation, financial pricing (`alfars-finmath` consumers), and single-panel `1D→1W/1M/1Q` calendar resampling belong exclusively to L2 `alfars-expr`.
   - Named research universe policies belong exclusively to L3 `alfars-lab`.
   - Write-side vendor HTTP scrapers and lake migration belong exclusively to L4 `alfars-cli`.
2. **Read-Only Data-Plane vs. Write-Side Ingest**: External data sources separate write-side fetching, rate-limiting, archival, and migration (L4 `alfars-cli`) from read-side schema parsing and normalization (L1 `alfars-data::storage::sources`).
3. **Bidirectional Plane Separation (`alfars-data ⊥ alfars-persistence`)**: `alfars-data` and `alfars-persistence` are completely independent L1 siblings with zero dependency edges in either direction, mechanically locked by `independent_siblings = [["alfars-data", "alfars-persistence"]]` in `tools/policy.toml`.
4. **Zero Speculative Scope & Honest Frozen Debt**: L1 crates contain only concrete modules with active consumers; unresolved historical overlaps (Stage-1 DSL/`finmath`, ad-hoc disk caches, internal dual adapters) are explicitly marked frozen rather than disguised as permanent architecture.
5. **Rust 2024 Edition Layout & Permanent Zero-Legacy Hygiene**: Both L1 crates enforce `foo.rs` + `foo/*.rs` (`0` `mod.rs`, `0` `#[path]`, `0` prod `pub use *`, `0` single-file dirs, `max_prod_loc <= 1,550`), `#![forbid(unsafe_code)]`, 7/7 `[strict_lint_ratchet]`, and **100% zero-legacy** permanently guarded by `tools/check_policy.py`.

## Module Index

| Crate | Plane | Architecture Doc |
|---|---|---|
| `alfars-data` | Data-Plane (Schemas, Read-Only Sources, PIT Panel Alignment, Feeds) | [alfars-data.md](alfars-data.md) |
| `alfars-persistence` | Control-Plane (Hardened OS FS, Exclusive `lz4` Byte Compression, Atomic Writes/Locks & Stale-Temp Cleanup, SHA-256 CAS Blobs + Sweep, Atomic Checkpoints, Hash-Chained WAL) | [alfars-persistence.md](alfars-persistence.md) |
