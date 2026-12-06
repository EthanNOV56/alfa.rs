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
