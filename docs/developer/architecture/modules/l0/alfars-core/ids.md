# `alfars-core::ids`, `provenance` & `fs_util` Exit Architecture

> Layer: **L0a (`alfars-core`)** · Governing ADR: [ADR-007](../../../../decisions/ADR-007-l0-core-contracts-decomposition.md)

## 1. `alfars-core::ids`

### Purpose & Responsibility Boundaries
- **Owns**: Workspace-wide scalar identity primitives, a single generic content-addressed digest identity primitive, and pure frequency/field-key parsing helpers.
- **Does NOT own**: Single-crate private identifiers (re-homed to their sole owning crate) or domain-specific contract identifiers (owned by `alfars-contracts::domain_ids`).

### Module Topology (Rust 2024 Edition)

```text
crates/alfars-core/src/
├── ids.rs                   # Module root & public facade
└── ids/
    ├── scalar.rs            # [Leaf] Core workspace-wide scalar identity & handle primitives
    ├── digest.rs            # [→ codec::serde_guard] Generic content-addressed digest identity primitive
    └── field_key.rs         # [→ time::frequency] Pure frequency & field-key parsing helpers
```

### Architectural Invariants
- **Single source of digest validation**: Domain IDs across `alfars-contracts` compose over `ids::digest` rather than duplicating digest parsing and bounded deserialization logic.
- **Error vs. panic boundary**: Invalid digests or field keys fail as **recoverable errors**.

---

## 2. `alfars-core::provenance`

### Purpose & Responsibility Boundaries
- **Owns**: Lightweight runtime build provenance resolved lazily from compile-time crate metadata or environment overrides — explicitly **no `build.rs`**.
- **Does NOT own**: Deployment configuration management or mathematical content-hash inputs inside pure L2 compute engines.

### Module Topology
- Single file `crates/alfars-core/src/provenance.rs` (transitional `build_info` alias in `lib.rs`).

---

## 3. `fs_util` Transitional Boundary & Exit Plan

### Architectural Verdict
- **End-state**: OS-level atomic filesystem primitives **do not belong in L0a `alfars-core`**. Under [ADR-006](../../../../decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md) and [ADR-007](../../../../decisions/ADR-007-l0-core-contracts-decomposition.md), physical state durability belongs exclusively to **L1 `alfars-persistence`**.
- **Transitional posture**: While legacy direct-disk callers in L1/L2 migrate onto `alfars-persistence`, OS primitives are renamed away from upper-layer vocabulary into a minimal transitional `atomic_fs` boundary with unused public surfaces pruned and new non-persistence callers forbidden.
- **Exit condition**: Once L1/L2 direct-disk callers are retired, `atomic_fs` and all OS-conditional dependencies are removed from `alfars-core` and consolidated into `alfars-persistence`, leaving `alfars-core` 100% platform-agnostic.
