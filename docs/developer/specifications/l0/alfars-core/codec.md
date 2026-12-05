# `alfars-core::codec` Specification

> Layer: **L0a (`alfars-core`)** · Architecture: [codec.md](../../../architecture/modules/l0/alfars-core/codec.md) · Governing ADR: [ADR-007](../../../decisions/ADR-007-l0-core-contracts-decomposition.md)

This specification defines the public types, signatures, invariants, error semantics, pruning decisions, and deprecation boundaries for `alfars-core::codec` (consolidating legacy `resource.rs` and `owner_wire/` under one bounded deterministic codec boundary).

### Lint Compliance Baseline
All non-test code compiles cleanly under `#![forbid(unsafe_code)]` and the strict L0 `deny` lint baseline defined in [l0/README.md](../../../architecture/modules/l0/README.md).

---

## 1. Codec Logical Byte Limits (`codec/limits.rs`)

Tracks logical payload carrier bytes (inline fields, `Vec`/`String` headers, populated elements/UTF-8 bytes) during control-plane encoding and decoding. Does **not** act as a custom OS allocator or govern compute/FFI memory (`nalgebra`, LightGBM, DataFusion).

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AllocationFailure {
    Limit,
    Overflow,
    Reservation,
    FixedNodeFailpoint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AllocationError {
    pub stage: &'static str,
    pub requested: u64,
    pub limit: u64,
    pub failure: AllocationFailure,
}
// Implements `fmt::Display` (human-readable) and `std::error::Error`.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LiveBytesError;
// Implements `fmt::Display`, `std::error::Error`, and `serde::ser::Error`.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocationLedger { /* private: current, peak, limit */ }

impl AllocationLedger {
    #[must_use]
    pub const fn new(limit: usize) -> Self;
    pub fn charge_capacity(&mut self, stage: &'static str, bytes: usize) -> Result<(), AllocationError>;
    pub fn release(&mut self, bytes: usize);
    #[must_use]
    pub const fn peak(&self) -> usize;
    #[must_use]
    pub const fn current(&self) -> usize;
    #[must_use]
    pub const fn limit(&self) -> usize;
}

pub fn reserve_vec_exact<T>(
    ledger: &mut AllocationLedger,
    values: &mut Vec<T>,
    additional: usize,
    stage: &'static str,
) -> Result<(), AllocationError>;

pub fn reserve_string_exact(
    ledger: &mut AllocationLedger,
    value: &mut String,
    additional: usize,
    stage: &'static str,
) -> Result<(), AllocationError>;

pub fn copy_string(
    ledger: &mut AllocationLedger,
    source: &str,
    stage: &'static str,
) -> Result<String, AllocationError>;

pub fn copy_bytes(
    ledger: &mut AllocationLedger,
    source: &[u8],
    stage: &'static str,
) -> Result<Vec<u8>, AllocationError>;

pub fn live_bytes<T: Serialize + ?Sized>(value: &T) -> Result<usize, LiveBytesError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FixedNodeSite {
    BTreeMapMaterialization,
    JsonObjectMaterialization,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedNodeProbe { /* private */ }

impl FixedNodeProbe {
    #[must_use]
    pub const fn disabled() -> Self;
    #[must_use]
    pub const fn fail_at(site: FixedNodeSite, ordinal: usize) -> Self;
}
```

### Invariants
- `charge_capacity` updates `peak = peak.max(current)` only on `Ok(())`; failed charges leave `current` and `peak` unchanged.
- `release` saturates at zero (never underflows or panics).
- `reserve_*_exact` validates arithmetic overflow and ledger limits **before** reserving heap capacity.

---

## 2. Bounded Serde Deserialization Guards (`codec/serde_guard.rs`)

Fallibly-reserving Serde deserializers preventing OOM from untrusted or oversized serialized lengths.

```rust
pub fn deserialize_reservation_error<E: serde::de::Error>(
    stage: &'static str,
    requested: usize,
) -> E;

pub fn deserialize_string<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error>;
pub fn deserialize_option_string<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error>;
pub fn deserialize_vec<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Vec<T>, D::Error>;
pub fn deserialize_vec_string<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<String>, D::Error>;
pub fn deserialize_vec_string_pair<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<(String, String)>, D::Error>;
pub fn deserialize_vec_string_triple<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<(String, String, String)>, D::Error>;

/// Test-only cross-crate fault-injection hook (not part of production codec semantics).
pub fn fail_next_owner_reservation_for_test();
```

---

## 3. Bounded Strict JSON (`codec/bounded_json.rs`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DuplicateMapKey;
// Implements `fmt::Display` and `std::error::Error`.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundedJsonError {
    Allocation(AllocationError),
    Invalid { offset: usize, detail: &'static str },
}

impl BoundedJsonError {
    #[must_use]
    pub const fn allocation(self) -> Option<AllocationError>;
}
// Implements `fmt::Display`, `std::error::Error`, and `From<AllocationError>`.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundedJsonDeserializeError {
    Allocation(AllocationError),
    Invalid(&'static str),
}
// Implements `fmt::Display`, `std::error::Error`, `serde::de::Error`, and `From<AllocationError>`.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BoundedJsonLimits {
    pub max_input_bytes: usize,
    pub max_depth: usize,
    pub max_string_bytes: usize,
    pub max_number_bytes: usize,
    pub max_container_entries: usize,
    pub max_total_entries: usize,
    pub max_total_values: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub struct SortedMapProxy<V> { /* private: Vec<(String, V)> */ }

impl<V> SortedMapProxy<V> {
    #[must_use]
    pub const fn new() -> Self;
    pub fn try_reserve(
        &mut self,
        ledger: &mut AllocationLedger,
        additional: usize,
        stage: &'static str,
    ) -> Result<(), AllocationError>;
    pub fn push_reserved(&mut self, key: String, value: V);
    pub fn sort_unique(&mut self) -> Result<(), DuplicateMapKey>;
    #[must_use]
    pub const fn len(&self) -> usize;
    #[must_use]
    pub const fn is_empty(&self) -> bool;
    #[must_use]
    pub fn into_entries(self) -> Vec<(String, V)>;
    #[must_use]
    pub fn entries(&self) -> &[(String, V)];
}
// Implements `Default`.

#[derive(Debug, PartialEq)]
pub enum BoundedJsonValue {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<BoundedJsonValue>),
    Object(SortedMapProxy<BoundedJsonValue>),
}

impl BoundedJsonValue {
    pub fn deserialize_owned<T: DeserializeOwned>(
        self,
        ledger: &mut AllocationLedger,
        probe: &mut FixedNodeProbe,
    ) -> Result<T, BoundedJsonDeserializeError>;
}

pub const BOUNDED_JSON_VALUE_NEWTYPE: &str = "alfars.bounded-json-value.v1";

#[derive(Debug)]
pub struct BoundedJsonDeserializer<'a> { /* private */ }

impl<'a> BoundedJsonDeserializer<'a> {
    #[must_use]
    pub fn new(
        value: BoundedJsonValue,
        ledger: &'a mut AllocationLedger,
        probe: &'a mut FixedNodeProbe,
    ) -> Self;
}
// Implements `serde::Deserializer<'de>`.

pub fn parse_bounded_json(
    input: &[u8],
    limits: BoundedJsonLimits,
    ledger: &mut AllocationLedger,
) -> Result<BoundedJsonValue, BoundedJsonError>;

pub fn deserialize_bounded_object_with<T>(
    value: BoundedJsonValue,
    ledger: &mut AllocationLedger,
    probe: &mut FixedNodeProbe,
    f: impl FnOnce(
        &mut AllocationLedger,
        &mut FixedNodeProbe,
        Vec<(String, BoundedJsonValue)>,
    ) -> Result<T, BoundedJsonDeserializeError>,
) -> Result<T, BoundedJsonDeserializeError>;

pub fn deserialize_bounded_vec<T: DeserializeOwned>(
    value: BoundedJsonValue,
    ledger: &mut AllocationLedger,
    probe: &mut FixedNodeProbe,
    stage: &'static str,
) -> Result<Vec<T>, BoundedJsonDeserializeError>;
```

### Invariants
- Every limit field in `BoundedJsonLimits` must be `> 0`; zero limits fail closed with `AllocationFailure::Limit`.
- Parsed objects always have byte-sorted, duplicate-free keys before return; duplicate keys fail closed with `BoundedJsonError::Invalid`.

---

## 4. Canonical JSON & Streaming SHA-256 (`codec/canonical_json.rs`)

```rust
#[derive(Debug)]
pub enum CanonicalJsonError {
    Allocation(AllocationError),
    Serialization(serde_json::Error),
    LengthOverflow,
    OutputTooSmall { required: usize, available: usize },
    LengthMismatch { expected: usize, written: usize },
}
// Implements `fmt::Display`, `std::error::Error`, and `From<AllocationError>`.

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
    ledger: &mut AllocationLedger,
    stage: &'static str,
) -> Result<Vec<u8>, CanonicalJsonError>;
```

---

## 5. Closed Canonical Binary Wire Codec (`codec/wire.rs` + `codec/wire/`)

### Error Domain (`codec/wire/error.rs`)
Replaces the misplaced L2 `DiagError` with a pure technical wire error domain carrying zero upper-layer business vocabulary.

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WireError {
    InvalidInput,
    NonCanonical,
    ResourceLimit,
    Internal,
}
// Implements `fmt::Display` (human-readable) and `std::error::Error`.
```

| Variant | Trigger Condition |
|---|---|
| `InvalidInput` | Malformed binary frame, unsupported value (e.g., non-finite float), truncated payload, or type mismatch during decode. |
| `NonCanonical` | Decoded value fails exact canonical re-encoding verification (unsorted keys, non-canonical encoding, or trailing bytes). |
| `ResourceLimit` | Peak encode/decode logical memory or scratch budget exceeds the declared bound. |
| `Internal` | Unexpected serialization/codec invariant error. |

### Encode, Decode & Memory Profiling (`codec/wire/{encode,decode,profile}.rs`)

```rust
pub fn canonical_wire<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, WireError>;

pub fn canonical_wire_bounded<T: Serialize + ?Sized>(
    value: &T,
    max_peak_bytes: u64,
) -> Result<Vec<u8>, WireError>;

pub fn canonical_wire_len<T: Serialize + ?Sized>(value: &T) -> Result<u64, WireError>;

pub fn decode_canonical_wire<T: DeserializeOwned + Serialize>(
    bytes: &[u8],
) -> Result<T, WireError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WireAllocationProfile {
    pub payload_bytes: u64,
    pub scratch_bytes: u64,
    pub peak_bytes: u64,
}

pub fn canonical_wire_allocation<T: Serialize + ?Sized>(
    value: &T,
) -> Result<WireAllocationProfile, WireError>;

pub fn canonical_wire_decode_allocation(bytes: &[u8]) -> Result<u64, WireError>;

pub fn canonical_wire_scratch_upper_bound(payload_bytes: u64) -> Result<u64, WireError>;

pub fn json_wire_heap_profile(bytes: &[u8]) -> Result<u64, WireError>;
```

### Canonical Wire Format Contract
- Closed typed value tree with fixed type tags, big-endian lengths/numerics, and strictly byte-sorted duplicate-free map keys.
- `decode_canonical_wire` performs an exact canonical re-encode check against input `bytes`; any discrepancy fails closed with `WireError::NonCanonical`.
- `canonical_wire_bounded` fails closed with `WireError::ResourceLimit` before exceeding `max_peak_bytes`.

---

## 6. Surface Pruning, Re-Homing & Deprecation Summary

### Deleted (Zero External Callers)
- `before_fixed_node`
- `reserve_bytes_exact`

### Re-Homed Out of L0a
- `DiagError` (`CutoffViolation`, `UnknownSubject`, `OosReuse`) → **L2 `alfars-diag`** (`impl From<WireError> for DiagError`).

### Deprecated (Active External Callers — Retained for Coordinated Migration)

| Deprecated Item | Canonical Replacement |
|---|---|
| `alfars_core::resource` (module alias) | `alfars_core::codec::{limits, serde_guard, bounded_json, canonical_json}` |
| `alfars_core::owner_wire` (module alias) | `alfars_core::codec::wire` |
| `canonical_owner_wire` | `codec::wire::canonical_wire` |
| `canonical_owner_wire_bounded` | `codec::wire::canonical_wire_bounded` |
| `canonical_owner_wire_len` | `codec::wire::canonical_wire_len` |
| `decode_canonical_owner_wire` | `codec::wire::decode_canonical_wire` |
| `canonical_owner_wire_allocation` | `codec::wire::canonical_wire_allocation` |
| `canonical_owner_wire_decode_allocation` | `codec::wire::canonical_wire_decode_allocation` |
| `canonical_owner_wire_scratch_upper_bound` | `codec::wire::canonical_wire_scratch_upper_bound` |
| `json_owner_wire_heap_profile` | `codec::wire::json_wire_heap_profile` |
