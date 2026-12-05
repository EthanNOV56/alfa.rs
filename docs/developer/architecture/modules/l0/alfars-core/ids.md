# `alfars-core::ids`, `provenance` & `fs_util` Exit Architecture

> Layer: **L0a (`alfars-core`)** · Governing ADR: [ADR-007](../../../../decisions/ADR-007-l0-core-contracts-decomposition.md)

## 1. `alfars-core::ids`

### Purpose & Responsibility Boundaries
- **Owns**: Workspace-wide scalar identity primitives, a single generic content-addressed digest identity primitive, and pure frequency/field-key parsing helpers.
- **Does NOT own**: Single-crate private identifiers (re-homed to their sole owning crate, such as L1 `alfars-data`) or domain-specific contract identifiers (owned by `contracts/*_ids` and target L0b `alfars-contracts::domain_ids`).

### Module Topology (Rust 2024 Edition — Zero `mod.rs`)

```text
crates/alfars-core/src/
├── ids.rs                   # Module root & public facade
└── ids/
    ├── scalar.rs            # [Leaf] Core workspace-wide scalar identity & dataset-version primitives
    ├── digest.rs            # [Leaf] Generic content-addressed SHA-256 hex digest primitive & validator
    ├── field_key.rs         # [→ time::frequency] Pure frequency & field-key parsing helpers
    └── tests.rs             # [cfg(test)] Unit test suite
```

### Architectural Invariants
- **Single source of digest validation**: Domain IDs across `contracts` compose over `ids::digest` rather than duplicating SHA-256 hex validation and encoding logic.
- **Error vs. panic boundary**: Invalid digests or field keys fail as **recoverable errors**.
- **Strict L0 hygiene**: Zero `unsafe`, zero `#[allow(...)]`, zero `#[deprecated]` shims, and Rust 2024 zero-`mod.rs` layout across the entire crate.

---

## 2. `alfars-core::provenance`

### Purpose & Responsibility Boundaries
- **Owns**: Lightweight runtime build provenance resolved lazily from compile-time crate metadata or environment overrides — explicitly **no `build.rs`**.
- **Does NOT own**: Deployment configuration management or mathematical content-hash inputs inside pure L2 compute engines.

### Module Topology
- Single file `crates/alfars-core/src/provenance.rs`, directly replacing legacy `build_info` across the workspace with zero `#[deprecated]` shims.

---

## 3. `fs_util` Exit to L1 `alfars-persistence` (Complete)

### Architectural Verdict
- **End-state achieved**: OS-level atomic filesystem primitives no longer reside in L0a `alfars-core`. Under [ADR-006](../../../../decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md) and [ADR-007](../../../../decisions/ADR-007-l0-core-contracts-decomposition.md), physical state durability and OS filesystem primitives (`corpus_fs`, `windows_worker_fs`) live exclusively in **L1 `alfars-persistence`**.
- **Platform-agnostic L0a boundary**: `alfars-core` holds zero OS-conditional dependencies, zero workspace crate dependencies, zero `build.rs`, and crate-level strict L0 `deny` lints (`0` `#[allow]`).
- **Mechanical policy enforcement**: `tools/policy.toml` and `tools/check_policy.py` lock in the unidirectional L1 boundary (`alfars-persistence` cannot depend on `alfars-data`) and isolate OS filesystem crates away from L0.
