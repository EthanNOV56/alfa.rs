# L1 Physical IO & Data Primitives (`alfars-data`, `alfars-persistence`)

> Governing decisions: [ADR-006](../../../decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md), [ADR-007](../../../decisions/ADR-007-l0-core-contracts-decomposition.md), and [ADR-008](../../../decisions/ADR-008-l1-data-plane-decomposition.md).
> Scope: **Pure architectural boundaries & topology only** — concrete API specs, symbol inventories, and algorithm specifications are defined separately after architecture lock.

## Layer Split: Data-Plane vs. Control-Plane

L1 partitions all physical I/O into two orthogonal planes with distinct dependency profiles and zero cyclic edges:

| Crate | Plane | Architectural Role | Physical Dependencies |
|---|---|---|---|
| `alfars-data` | **Data-Plane** | Stateless, read-only market fact ingestion, uniform source parsers, PIT multi-table/cross-frequency panel alignment, and unified batch/streaming market feeds. | `arrow`, `parquet`, `rayon`, `csv`, read-only `clickhouse`/`reqwest` (zero `datafusion`, zero write-side vendor scrapers, no new disk caches/locks) |
| `alfars-persistence` | **Control-Plane** | Internal state durability, content-addressed disk caching, and OS-level atomic filesystem primitives (atomic checkpoints, blobs, hash-chained WAL, garbage collection, `corpus_fs`, `windows_worker_fs`). | OS FS primitives (`rustix`, Windows `cap-std`/`windows-permissions`); zero `arrow`, `parquet`, `datafusion`, `tokio`, or `alfars-data` |

## Architectural Principles

1. **Single Authoritative Owner per Capability**:
   - Calendars & date arithmetic belong exclusively to L0a `alfars-core::time`.
   - Disk caching, atomic writes, and OS file locks belong exclusively to L1 `alfars-persistence`.
   - Expression evaluation, financial pricing (`alfars-finmath` consumers), and single-panel `1D→1W/1M/1Q` calendar resampling belong exclusively to L2 `alfars-expr`.
   - Named research universe policies belong exclusively to L3 `alfars-lab`.
   - Write-side vendor HTTP scrapers and lake migration belong exclusively to L4 `alfars-cli`.
2. **Read-Only Data-Plane vs. Write-Side Ingest**: External data sources separate write-side fetching, rate-limiting, archival, and migration (L4 `alfars-cli`) from read-side schema parsing and normalization (L1 `alfars-data::storage::sources`).
3. **Unidirectional Plane Separation**: `alfars-persistence` never depends on `alfars-data`. `alfars-data`'s sole remaining edge to `alfars-persistence` (`legacy::research::expr_corpus`) is quarantined for retirement so both L1 crates become completely independent siblings.
4. **Zero Speculative Scope & Honest Frozen Debt**: L1 crates contain only concrete modules with active consumers; unresolved historical overlaps (Stage-1 DSL/`finmath`, ad-hoc disk caches, internal dual adapters) are explicitly marked frozen rather than disguised as permanent architecture.
5. **Rust 2024 Edition Layout & Policy-Guarded Legacy Quarantine**: Refactored modules adopt `foo.rs` + `foo/*.rs` (zero `mod.rs`), `#![forbid(unsafe_code)]`, and explicit exports; zero-caller misplaced code is deleted directly while external-caller misplaced code is quarantined in `tools/policy.toml`-guarded `legacy/`.

## Module Index

| Crate | Plane | Architecture Doc |
|---|---|---|
| `alfars-data` | Data-Plane (Schemas, Read-Only Sources, PIT Panel Alignment, Feeds) | [alfars-data.md](alfars-data.md) |
| `alfars-persistence` | Control-Plane (State Durability & OS Atomic FS Primitives) | *(Planned)* |
