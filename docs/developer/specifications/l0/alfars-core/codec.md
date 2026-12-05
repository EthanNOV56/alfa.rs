# `alfars-core::codec` Specification

> Layer: **L0a (`alfars-core`)** · Architecture: [codec.md](../../../architecture/modules/l0/alfars-core/codec.md) · Governing ADR: [ADR-007](../../../decisions/ADR-007-l0-core-contracts-decomposition.md)

This specification defines the public types, signatures, invariants, error semantics, and removal ledger for `alfars-core::codec` (Stage 1b direct cut replacing legacy `resource.rs` and `owner_wire/`).

### Lint Compliance Baseline
All non-test code compiles cleanly under `#![forbid(unsafe_code)]` and the strict 11-lint L0 `deny` gate declared in `crates/alfars-core/src/codec.rs`, with **zero `#[allow(...)]`** and **zero `#[deprecated]` shims**.

---

## 1. Strict Bounded JSON (`codec/json.rs`)

Delegates JSON syntax parsing to `serde_json` while enforcing input byte caps, container nesting depth bounds, and strict duplicate-object-key rejection across all nesting levels.

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsonLimits {
    pub max_input_bytes: usize,
    pub max_depth: usize,
}

impl JsonLimits {
    pub const DEFAULT_MAX_DEPTH: usize = 64;

    #[must_use]
    pub const fn new(max_input_bytes: usize, max_depth: usize) -> Self;
}

#[derive(Debug)]
pub enum JsonError {
    InputTooLarge { actual: usize, limit: usize },
    DepthLimitExceeded { limit: usize },
    DuplicateKey { key: String },
    InvalidJson(serde_json::Error),
}
// Implements `fmt::Display` (human-readable) and `std::error::Error`.

pub fn parse_json_bounded(input: &[u8], limits: JsonLimits) -> Result<serde_json::Value, JsonError>;

pub fn deserialize_json_bounded<T: DeserializeOwned>(
    input: &[u8],
    limits: JsonLimits,
) -> Result<T, JsonError>;
```

### Invariants
- `input.len() > limits.max_input_bytes` fails closed with `JsonError::InputTooLarge` before invoking `serde_json`.
- Any nested array/object exceeding `limits.max_depth` fails closed with `JsonError::DepthLimitExceeded`.
- Any duplicate object key at any nesting depth fails closed with `JsonError::DuplicateKey { key }` (never silently overwritten).
- Trailing non-whitespace tokens after the root JSON value fail closed with `JsonError::InvalidJson`.

---

## 2. Canonical JSON & Streaming SHA-256 (`codec/canonical_json.rs`)

```rust
#[derive(Debug)]
pub enum CanonicalJsonError {
    Serialization(serde_json::Error),
    SizeLimit { required: usize, limit: usize },
    LengthOverflow,
    OutputTooSmall { required: usize, available: usize },
    LengthMismatch { expected: usize, written: usize },
}
// Implements `fmt::Display` and `std::error::Error`.

#[derive(Debug, Default)]
pub struct Sha256Sink { /* private */ }

impl Sha256Sink {
    #[must_use]
    pub fn new() -> Self;
    #[must_use]
    pub fn finish(self) -> (u64, [u8; 32]);
}
// Implements `std::io::Write`.

pub fn canonical_json_exact_len<T: Serialize + ?Sized>(
    value: &T,
) -> Result<usize, CanonicalJsonError>;

pub fn canonical_json_write_to<T: Serialize + ?Sized>(
    value: &T,
    output: &mut [u8],
) -> Result<usize, CanonicalJsonError>;

pub fn canonical_json_to_vec<T: Serialize + ?Sized>(
    value: &T,
) -> Result<Vec<u8>, CanonicalJsonError>;

pub fn canonical_json_to_vec_bounded<T: Serialize + ?Sized>(
    value: &T,
    max_bytes: usize,
) -> Result<Vec<u8>, CanonicalJsonError>;
```

### Invariants
- `canonical_json_exact_len` counts exact serialized bytes with zero output buffer allocation.
- `canonical_json_to_vec_bounded` checks `required <= max_bytes` and performs fallible `Vec::try_reserve_exact(required)` before writing, verifying `written == required`.
- `Sha256Sink` hashes streaming writes in $O(1)$ buffer memory and guards against `u64` byte-count overflow.

---

## 3. Closed Canonical Binary Wire Codec (`codec/wire.rs` + `codec/wire/`)

### Pure Technical Error Domain (`codec/wire/error.rs`)
Replaces legacy `alfars_core::owner_wire::DiagError` with a pure technical wire error domain carrying zero upper-layer business vocabulary.

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireError {
    InvalidInput,
    NonCanonical,
    SizeLimit,
    Internal,
}
// Implements `fmt::Display` (human-readable) and `std::error::Error`.
```

| Variant | Trigger Condition |
|---|---|
| `InvalidInput` | Malformed binary frame, unsupported value (e.g., non-finite `f64`, non-string map key), depth `> 128`, trailing bytes, or schema mismatch during decode. |
| `NonCanonical` | Unsorted or duplicate object keys, or decoded value fails exact canonical re-encoding verification against input `bytes`. |
| `SizeLimit` | Encoded/decoded frame size exceeds `max_bytes`, length overflows, or fallible `try_reserve_exact` fails. |
| `Internal` | Internal codec invariant failure (e.g., length pre-pass diverging from encode pass). |

### Encode & Decode APIs (`codec/wire/{encode,decode}.rs`)

```rust
pub fn canonical_wire<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, WireError>;

pub fn canonical_wire_bounded<T: Serialize + ?Sized>(
    value: &T,
    max_bytes: usize,
) -> Result<Vec<u8>, WireError>;

pub fn canonical_wire_len<T: Serialize + ?Sized>(value: &T) -> Result<usize, WireError>;

pub fn decode_canonical_wire<T: DeserializeOwned + Serialize>(
    bytes: &[u8],
) -> Result<T, WireError>;

pub fn decode_canonical_wire_bounded<T: DeserializeOwned + Serialize>(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<T, WireError>;
```

### Canonical Wire Format Contract (100% Bit-Compatible)
- Closed typed value tree with fixed 1-byte type tags:
  `0 = Null`, `1 = False`, `2 = True`, `3 = I64` (big-endian 8 bytes), `4 = U64` (big-endian 8 bytes), `5 = F64` (finite IEEE-754 bits, `-0.0` normalized to `+0.0`, big-endian 8 bytes), `6 = String` (big-endian `u64` len + UTF-8), `7 = Array` (big-endian `u64` len + elements), `8 = Object` (big-endian `u64` len + strictly ascending byte-sorted unique key/value pairs).
- `canonical_wire_len` and `canonical_wire` share one generic `WireBuilder` serializer (`WireLen` vs. `WireNode`) so sizing and encoding cannot drift.
- `decode_canonical_wire_bounded` enforces `bytes.len() <= max_bytes`, depth `<= 128`, strictly ascending unique object keys, zero trailing bytes, and bit-exact re-encode verification (`canonical_wire(&decoded)? == bytes`).

---

## 4. Stage 1b Direct-Cut Removals & Re-Homing

### Re-Homed Out of L0a
- `DiagError` (`CutoffViolation`, `UnknownSubject`, `OosReuse`, `InvalidInput`, `ResourceLimit`, `Internal`) → **L2 `alfars-diag`** (`impl From<WireError> for DiagError`).

### Deleted Over-Engineered Subsystems (Zero `#[deprecated]` Shims)
- Entire `alfars_core::resource` module (`3,029` LOC):
  - `AllocationLedger`, `AllocationError`, `AllocationFailure`, `LiveBytesError`, `live_bytes`
  - `reserve_vec_exact`, `reserve_string_exact`, `reserve_bytes_exact`, `copy_string`, `copy_bytes`
  - `FixedNodeProbe`, `FixedNodeSite`, `before_fixed_node`, `fail_next_owner_reservation_for_test`
  - Field-level Serde adapters (`deserialize_string`, `deserialize_option_string`, `deserialize_vec*`, `deserialize_reservation_error`) — replaced by standard `#[derive(Deserialize)]` + boundary size caps
  - Hand-rolled 1,413-line `BoundedJson` lexer/parser (`BoundedJsonValue`, `BoundedJsonLimits`, `BoundedJsonError`, `BoundedJsonDeserializeError`, `BoundedJsonDeserializer`, `SortedMapProxy`, `parse_bounded_json`, `deserialize_bounded_object_with`, `deserialize_bounded_vec`) — replaced by `codec::json::{JsonLimits, JsonError, parse_json_bounded, deserialize_json_bounded}`
- Entire `alfars_core::owner_wire` module (`2,037` LOC):
  - `canonical_owner_wire*` aliases and memory-profiling wrappers (`canonical_owner_wire_allocation`, `canonical_owner_wire_decode_allocation`, `canonical_owner_wire_scratch_upper_bound`, `json_owner_wire_heap_profile`) — replaced by `codec::wire::{canonical_wire, canonical_wire_bounded, canonical_wire_len, decode_canonical_wire, decode_canonical_wire_bounded}`.
