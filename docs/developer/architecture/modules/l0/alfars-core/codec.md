# `alfars-core::codec` Architecture

> Layer: **L0a (`alfars-core`)** · Governing ADR: [ADR-007](../../../../decisions/ADR-007-l0-core-contracts-decomposition.md)

## Purpose & Responsibility Boundaries

- **Owns**: Bounded, deterministic control-plane encoding and decoding — logical byte-limit accounting for payload carriers, OOM-resistant Serde deserialization guards, strict bounded JSON parsing, deterministic canonical JSON emission with streaming cryptographic hashing, and closed canonical binary wire framing with round-trip verification and memory profiling.
- **Does NOT own**: Process-wide OS allocators (`GlobalAlloc`), CPU/thread scheduling budgets, compute-engine matrix memory (`nalgebra` / C++ FFI / Arrow), domain semantic validation, artifact schema evolution, or any upper-layer domain error vocabulary.

## Module Topology (Rust 2024 Edition)

```text
crates/alfars-core/src/
├── codec.rs                 # Module root & public facade (transitional `resource` / `owner_wire` aliases in lib.rs)
└── codec/
    ├── limits.rs            # [Leaf] Payload logical byte-limit accounting & exact reservation primitives
    ├── serde_guard.rs       # [→ limits] Bounded Serde deserialization guards
    ├── bounded_json.rs      # [→ limits] Resource-bounded strict JSON parser & value tree
    ├── canonical_json.rs    # [→ limits] Deterministic canonical JSON emission & streaming digest sink
    ├── wire.rs              # [Leaf-codec] Closed deterministic binary wire codec facade
    └── wire/
        ├── error.rs         # [Leaf] Pure technical wire error domain (zero upper-layer vocabulary)
        ├── encode.rs        # [→ error] Deterministic canonical binary encoding
        ├── decode.rs        # [→ error] Canonical-verified binary decoding
        └── profile.rs       # [→ error] Encode/decode logical memory profiling
```

### Internal Acyclic Dependency Rules

- `limits` is the zero-internal-dependency leaf for byte-limit accounting.
- `serde_guard`, `bounded_json`, and `canonical_json` depend only on `limits` and are independent of each other.
- `wire` (`error`, `encode`, `decode`, `profile`) depends only on its closed binary grammar and technical error domain, with zero dependencies on contracts or upper layers.

## Architectural Invariants

- **Explicit codec-scoped accounting**: Logical byte accounting applies strictly to serialized/deserialized payload carriers; it never claims OS allocator RSS or governs compute-engine/FFI heap allocations.
- **Zero semantic inversion**: Upper-layer diagnostic error vocabulary is completely removed from L0a; downstream crates map technical wire errors into their own domain errors.
- **Canonical round-trip integrity**: Both canonical JSON and binary wire codecs enforce deterministic key ordering and reject ambiguous or non-canonical encodings.
- **Strict production/test separation**: Cross-crate fault-injection hooks are explicitly delineated from production codec semantics.
- **Error vs. panic boundary**: All byte-limit violations, arithmetic overflows, reservation failures, malformed/oversized JSON, duplicate keys, non-finite canonical floats, and non-canonical binary frames fail closed as **recoverable errors** (zero production panics).
