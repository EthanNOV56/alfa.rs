# `alfars-core::codec` Bounded Parsing & Canonical Framing Algorithms

> Layer: **L0a (`alfars-core`)** · Architecture: [codec.md](../../../architecture/modules/l0/alfars-core/codec.md) · Specification: [codec.md](../../../specifications/l0/alfars-core/codec.md)

This document describes the computer-science algorithms, state machines, memory-accounting protocols, and complexity bounds behind `alfars-core::codec`.

---

## 1. Charge-Before-Reserve Accounting (`codec/limits.rs`)

### Algorithm
To prevent OOM kills from untrusted length prefixes without replacing the OS allocator:
1. Compute `delta_bytes = checked_mul(additional, size_of::<T>())` using checked arithmetic (`AllocationFailure::Overflow` on wrap).
2. Tentatively charge `ledger.charge_capacity(stage, delta_bytes)` (`AllocationFailure::Limit` if `current + delta_bytes > limit`).
3. Call Rust's fallible `Vec::try_reserve_exact(additional)` / `String::try_reserve_exact(additional)`.
4. **Rollback on reservation failure**: If the OS allocator rejects `try_reserve_exact`, immediately `ledger.release(delta_bytes)` and return `AllocationFailure::Reservation` so the ledger remains exact.

- **Complexity**: $O(1)$ per reservation check.
- **`live_bytes<T: Serialize>`**: Implements a zero-buffer `serde::Serializer` visitor that walks `T` in a single pass and sums logical inline + heap element bytes without allocating any serialized output buffer ($O(|T|)$ time, $O(\text{depth}(T))$ stack).

---

## 2. Explicit-Stack Bounded JSON Parser (`codec/bounded_json.rs`)

### Why Not `serde_json::from_slice`?
Standard recursive-descent JSON parsers allow unbounded recursion (stack overflow), unbounded container lengths (OOM), and silent overwrite of duplicate object keys (`{"a":1,"a":2}`).

### Algorithm
1. **Pre-scan input bound**: Reject `input.len() > limits.max_input_bytes` before allocating anything.
2. **Depth- & entry-bounded parsing**: Track `depth <= limits.max_depth`, `total_entries <= limits.max_total_entries`, `total_values <= limits.max_total_values`, and per-container `<= limits.max_container_entries` while charging every string/array/object allocation through `AllocationLedger`.
3. **Canonical object materialization (`SortedMapProxy`)**:
   - Collect `(key, value)` pairs into a fallibly reserved `Vec<(String, V)>` (avoiding `BTreeMap`'s infallible node allocations).
   - Run `sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()))` followed by a single linear adjacent scan (`windows(2)`) to reject duplicate keys (`DuplicateMapKey`) in $O(k \log k)$ time and $O(1)$ extra space.
4. **Drop-safe rollback (`BoundedJsonDeserializer`)**: As `BoundedJsonValue` is moved into typed Rust structs via Serde `SeqAccess`/`MapAccess`, consumed entries release their proxy charge as target allocations charge the ledger, bounding peak logical memory.

- **Complexity**: $O(n + \sum k_i \log k_i)$ time where $n$ is input bytes and $k_i$ are object sizes; peak memory strictly bounded by `AllocationLedger::limit()`.

---

## 3. Zero-Buffer Canonical JSON & Streaming SHA-256 (`codec/canonical_json.rs`)

### Algorithm
- **`canonical_json_exact_len`**: Streams Serde serialization into a `CountingSink` (`std::io::Write` that discards bytes and increments a checked `usize` counter), computing exact canonical output size with **zero output buffer allocation**.
- **`canonical_json_write_to`**: Streams directly into a caller-provided `&mut [u8]` via `SliceSink`, failing closed with `OutputTooSmall` rather than reallocating.
- **`canonical_json_to_vec`**: Two-pass bounded materialization — Pass 1 measures exact length via `CountingSink`; reserves exact bytes in `AllocationLedger`; Pass 2 writes into the pre-sized buffer and asserts `written == expected` (`LengthMismatch` guard).
- **`Sha256Sink`**: Implements `std::io::Write` directly over `sha2::Sha256`, hashing canonical JSON in a single streaming pass with $O(1)$ buffer memory.

- **Complexity**: $O(|T|)$ time, $O(1)$ extra buffer space for streaming length/hash (`CountingSink`/`Sha256Sink`), exact $O(\text{len})$ allocation for `canonical_json_to_vec`.

---

## 4. Closed Canonical Binary Wire Codec (`codec/wire/`)

### Encoding & Memory Profiling Algorithm
1. **Closed typed value tree**: Every Serde data-model value maps to a fixed 1-byte type tag followed by big-endian length/payload (rejecting non-finite `f64`/`f32`).
2. **Canonical map ordering**: Map entries are encoded into temporary key-sorted frames, rejecting duplicate keys and emitting keys strictly in ascending byte order.
3. **Bounded encode (`canonical_wire_bounded`)**: Tracks exact payload + scratch bytes against `max_peak_bytes`, aborting immediately with `WireError::ResourceLimit` before exceeding budget.
4. **Exact length pre-pass (`canonical_wire_len`)**: Mirrors `CountingSink` with a dedicated `OwnerWireLenSerializer` computing the exact binary frame length without allocating the output `Vec<u8>`.

### Canonical-Verified Decoding Algorithm (`decode_canonical_wire`)
1. **Single-pass cursor decode**: Parses the binary frame via `OwnerWireCursor<'a>`, enforcing bounds on every length prefix and rejecting trailing bytes after root completion.
2. **Round-trip canonical re-encode check**: Re-encodes the decoded `T` via `canonical_wire(&value)` and compares byte-for-byte against the original input slice `bytes`. Any discrepancy (non-canonical varint/tag, unsorted keys, ignored extra fields) fails closed with `WireError::NonCanonical`.

- **Complexity**: Encode $O(|T| + \sum k_i \log k_i)$; Decode $O(n + |T| + \sum k_i \log k_i)$ (including canonical re-encode verification).
