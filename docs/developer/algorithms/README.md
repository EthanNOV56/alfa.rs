# Algorithms & Data Structures (`docs/developer/algorithms/`)

Computer-science algorithm and data-structure design documents organized by workspace layer and crate.

An **algorithm** document defines **how** a specification is achieved efficiently and safely in code:
- Data structures, index layouts, and memory/cache locality
- Time and space complexity bounds (construction vs. query)
- Parsing, framing, traversal, scheduling, and state-machine algorithms
- Zero-allocation / zero-copy invariants and concurrency mechanics

> **Separation of concerns**: Module boundaries live in [architecture/](../architecture/modules/README.md); public API contracts live in [specifications/](../specifications/README.md); financial & mathematical model derivations live in code comments or [reference/](../reference/finmath-models.md); irreversible trade-offs live in [decisions/](../decisions/README.md).

## Index

| Layer | Module | Algorithm Doc |
|---|---|---|
| **L0a** | `alfars-core::time` (Calendar pre-indexing & $O(\log N)$ queries) | [l0/alfars-core/calendar-index.md](l0/alfars-core/calendar-index.md) |
| **L0a** | `alfars-core::codec` (Bounded parsing, canonical JSON & wire framing) | [l0/alfars-core/bounded-codec.md](l0/alfars-core/bounded-codec.md) |
| **L1** | `alfars-data::storage` (Native Hive scan replacing DataFusion & physical truncation) | [l1/alfars-data/storage-io-and-truncation.md](l1/alfars-data/storage-io-and-truncation.md) |
| **L1** | `alfars-data::panel::align` (Dense 2D scatter-gather, sorted PIT joins & streaming Q1→D1) | [l1/alfars-data/pit-alignment-kernels.md](l1/alfars-data/pit-alignment-kernels.md) |
| **L1** | `alfars-data::panel` & `feed` (Columnar layouts, 1-byte missing interning & streaming wire) | [l1/alfars-data/columnar-panel-and-pool.md](l1/alfars-data/columnar-panel-and-pool.md) |
| **L1** | `alfars-persistence::{fs, compress, atomic}` (Anti-TOCTOU traversal, CR-183a bounds, atomic replace, exclusive locking, bounded LZ4) | [l1/alfars-persistence/secure-fs-and-atomic-durability.md](l1/alfars-persistence/secure-fs-and-atomic-durability.md) |
| **L1** | `alfars-persistence::{checkpoint, blob}` (`AllocationBudget` double-buffered snapshots, `ALFARS-CKPT-V2`, CAS publish & sweep) | [l1/alfars-persistence/checkpoint-snapshot-and-cas-sweep.md](l1/alfars-persistence/checkpoint-snapshot-and-cas-sweep.md) |
| **L1** | `alfars-persistence::wal` (Hash-chained binary framing, tamper proofs, tail-truncation vs. interior-corruption recovery) | [l1/alfars-persistence/hash-chained-wal-and-recovery.md](l1/alfars-persistence/hash-chained-wal-and-recovery.md) |
