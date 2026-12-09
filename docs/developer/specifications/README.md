# Module Specifications (`docs/developer/specifications/`)

Behavioral and interface specifications organized by workspace layer and crate (mirroring `docs/developer/architecture/modules/`).

A **spec** defines **what** a module guarantees across its public boundary:
- Exact public types, traits, and error domains
- Preconditions, postconditions, truth tables, and domain invariants
- Wire/serialization formats and pruning/deprecation migration boundaries

> **Separation of concerns**: Module boundaries and crate topology live in [architecture/](../architecture/modules/README.md); mathematical derivations, complexity, and numerical stability live in [algorithms/](../algorithms/README.md); cross-cutting rationale ("why A, not B") lives in [decisions/](../decisions/README.md).

## Index

| Layer | Module | Spec |
|---|---|---|
| **L0a** | `alfars-core::time` | [l0/alfars-core/time.md](l0/alfars-core/time.md) |
| **L0a** | `alfars-core::codec` | [l0/alfars-core/codec.md](l0/alfars-core/codec.md) |
| **L0a** | `alfars-core::ids`, `provenance` & `fs_util` exit | [l0/alfars-core/ids.md](l0/alfars-core/ids.md) |
| **L0b** | `alfars-contracts` | [l0/alfars-contracts.md](l0/alfars-contracts.md) |
| **Standalone** | `alfars-finmath` | [l0/alfars-finmath.md](l0/alfars-finmath.md) |
| **L1** | `alfars-data::schema` (Types, catalog, registry, quality gate, master) | [l1/alfars-data/schema.md](l1/alfars-data/schema.md) |
| **L1** | `alfars-data::storage` (Source/Ingest split, native Hive I/O, truncation, config) | [l1/alfars-data/storage.md](l1/alfars-data/storage.md) |
| **L1** | `alfars-data::panel` (`DataSpec`, PIT alignment truth tables, `PanelCore`/`dense`) | [l1/alfars-data/panel.md](l1/alfars-data/panel.md) |
| **L1** | `alfars-data::feed` (`MarketFeed`, `Pool`, `DataPool`/`PriceView`) | [l1/alfars-data/feed.md](l1/alfars-data/feed.md) |
| **L1** | `alfars-data::legacy` (Quarantine allowlists & exit criteria) | [l1/alfars-data/legacy.md](l1/alfars-data/legacy.md) |
| **L1** | `alfars-persistence::{error, fs, compress}` (Physical errors, Unix/Windows FS, credentials, scratch, exclusive bounded `lz4`) | [l1/alfars-persistence/fs-and-compress.md](l1/alfars-persistence/fs-and-compress.md) |
| **L1** | `alfars-persistence::atomic` (Atomic write/publish, `AtomicStageDir`, deadlock-free `lock`, stale temp cleanup) | [l1/alfars-persistence/atomic.md](l1/alfars-persistence/atomic.md) |
| **L1** | `alfars-persistence::blob` (Immutable SHA-256 CAS store & physical Mark-and-Sweep Sweep executor) | [l1/alfars-persistence/blob.md](l1/alfars-persistence/blob.md) |
| **L1** | `alfars-persistence::checkpoint` (Memory-budgeted KV/snapshot store, `ALFARS-CKPT-V2`, Stage 1 direct-delete manifest) | [l1/alfars-persistence/checkpoint.md](l1/alfars-persistence/checkpoint.md) |
| **L1** | `alfars-persistence::wal` (Append-only hash-chained byte-frame WAL, crash tail recovery, L3 consumer contract) | [l1/alfars-persistence/wal.md](l1/alfars-persistence/wal.md) |
| **L1** | `alfars-persistence::legacy` (Quarantine allowlists, zero core back-edges & exit criteria) | [l1/alfars-persistence/legacy.md](l1/alfars-persistence/legacy.md) |
