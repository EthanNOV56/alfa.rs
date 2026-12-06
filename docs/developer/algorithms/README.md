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
