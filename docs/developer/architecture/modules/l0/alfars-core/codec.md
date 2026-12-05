# `alfars-core::codec` Architecture

> Layer: **L0a (`alfars-core`)** · Governing ADR: [ADR-007](../../../../decisions/ADR-007-l0-core-contracts-decomposition.md)

## Purpose & Responsibility Boundaries

- **Owns**: Lean, deterministic control-plane encoding and decoding — strict bounded JSON parsing (`max_input_bytes`, `max_depth`, duplicate-key rejection over `serde_json`), exact-length canonical JSON emission with streaming `Sha256Sink`, and closed canonical binary wire framing (`codec::wire`) with pure technical `WireError` and exact round-trip canonical verification.
- **Does NOT own**: Byte-level `AllocationLedger` accounting, custom OS allocators (`GlobalAlloc`), hand-rolled JSON lexers, field-level Serde reservation adapters (`#[serde(deserialize_with = ...)]`), fault-injection probes, compute-engine matrix memory (`nalgebra` / C++ FFI / Arrow), domain semantic validation, or any upper-layer domain error vocabulary (`DiagError` belongs strictly to L2 `alfars-diag`).

## Module Topology (Rust 2024 Edition)

```text
crates/alfars-core/src/
├── codec.rs                 # Module root, strict L0 lint gate, public facade (zero `mod.rs`)
└── codec/
    ├── json.rs              # [Leaf] Strict bounded JSON (`max_input_bytes`, `max_depth`, duplicate-key rejection)
    ├── canonical_json.rs    # [Leaf] Exact-length canonical JSON emission & streaming `Sha256Sink`
    ├── wire.rs              # [Leaf-codec] Closed deterministic binary wire codec facade
    ├── wire/
    │   ├── error.rs         # [Leaf] Pure technical `WireError` (zero upper-layer vocabulary)
    │   ├── encode.rs        # [→ error] Unified `WireBuilder` canonical binary sizing & encoding
    │   └── decode.rs        # [→ error, encode] Canonical-verified binary decoding
    └── tests.rs             # Unit tests for all three submodules
```

### Internal Acyclic Dependency Rules

- `json`, `canonical_json`, and `wire` are mutually independent sibling leaves inside `alfars-core::codec`, with zero dependencies on `contracts/*` or any L1–L4 crate.
- Inside `wire/`, `error` is the leaf; `encode` depends on `error`; `decode` depends on `error` and `encode` (for bit-exact round-trip canonical re-encode verification).

## Architectural Invariants

- **First-principles slimming (zero over-engineering)**: Control-plane resource safety is enforced at message boundaries via explicit byte caps (`max_input_bytes`, `max_bytes`, `max_depth`) and standard `Vec::try_reserve_exact` — never via pervasive byte-level ledgers or bespoke JSON lexers.
- **Zero semantic inversion**: Upper-layer diagnostic error vocabulary (`DiagError`) is completely absent from L0a; L2 `alfars-diag` owns `DiagError` and maps `WireError` via `From<WireError>`.
- **Bit-exact canonical round-trip integrity**: Both canonical JSON and binary wire codecs preserve bit-for-bit determinism (tags `0..=8`, big-endian numerics/lengths, strictly byte-sorted duplicate-free keys) and reject ambiguous or non-canonical encodings.
- **Zero-debt direct cut**: Legacy `alfars_core::resource` and `alfars_core::owner_wire` modules are deleted directly with zero `#[deprecated]` shims and zero `#[allow(...)]` in `codec/`.
- **Error vs. panic boundary**: All byte-cap violations, depth overflows, duplicate object keys, non-finite canonical floats, and non-canonical binary frames fail closed as **recoverable errors** (zero production panics).
