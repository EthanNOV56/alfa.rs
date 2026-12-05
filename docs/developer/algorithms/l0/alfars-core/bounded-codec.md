# `alfars-core::codec` Bounded Parsing & Canonical Framing Algorithms

> Layer: **L0a (`alfars-core`)** · Architecture: [codec.md](../../../architecture/modules/l0/alfars-core/codec.md) · Specification: [codec.md](../../../specifications/l0/alfars-core/codec.md)

This document describes the lean algorithms and complexity bounds behind `alfars-core::codec` after ADR-007 Stage 1b slimming.

---

## 1. Strict Bounded JSON Visitor (`codec/json.rs`)

### Problem
Raw `serde_json::from_slice` allows arbitrary input sizes and silently overwrites duplicate object keys (`{"a":1,"a":2}`), which undermines deterministic hashing and canonical contract verification. At the same time, maintaining a 1,400-line custom JSON lexer duplicates battle-tested UTF-8/escape/number parsing.

### Algorithm (`StrictValueSeed`)
1. **O(1) input-length pre-check**: Reject `input.len() > limits.max_input_bytes` before creating a `serde_json::Deserializer`.
2. **Depth- & duplicate-key-enforcing `DeserializeSeed`**:
   - Walk `serde_json::Deserializer::from_slice(input)` with a recursive `StrictValueSeed { depth, max_depth, reject_reason }`.
   - On every `visit_seq` and `visit_map`, check `depth.checked_add(1).filter(|&d| d <= max_depth)`; on breach, stash `JsonError::DepthLimitExceeded` in `reject_reason` and abort deserialization immediately.
   - On `visit_map`, before inserting each key into `serde_json::Map`, test `map.contains_key(&key)`; on collision, stash `JsonError::DuplicateKey { key }` and abort immediately.
3. **Trailing-bytes check**: Call `deserializer.end()` to reject concatenated/trailing garbage after the root value.
4. **Typed conversion**: `deserialize_json_bounded` passes the validated `serde_json::Value` to `serde_json::from_value::<T>`.

- **Complexity**: $O(n + \sum k_i \log k_i)$ time where $n \le \text{max\_input\_bytes}$ and $k_i$ are object cardinalities; stack depth strictly bounded by `limits.max_depth`.

---

## 2. Zero-Buffer Canonical JSON & Streaming SHA-256 (`codec/canonical_json.rs`)

### Algorithm
- **`canonical_json_exact_len`**: Streams Serde serialization into a `CountingSink` (`std::io::Write` that discards bytes and increments a checked `u64` counter), computing exact compact JSON byte length with **zero output buffer allocation**.
- **`canonical_json_write_to`**: Two-pass zero-reallocation write — Pass 1 counts exact length via `CountingSink`; rejects if `output.len() < required` (`OutputTooSmall`); Pass 2 writes directly into `&mut [u8]` via `SliceSink` and asserts `written == required` (`LengthMismatch` guard).
- **`canonical_json_to_vec_bounded`**: Counts exact length first; rejects `required > max_bytes` (`SizeLimit`) before allocating; calls fallible `Vec::try_reserve_exact(required)`; writes via `canonical_json_write_to`.
- **`Sha256Sink`**: Implements `std::io::Write` directly over `sha2::Sha256`, hashing canonical JSON in one streaming pass with $O(1)$ buffer memory and checked `u64` byte accounting.

- **Complexity**: $O(|T|)$ time, $O(1)$ extra buffer space for `CountingSink`/`Sha256Sink`, exact $O(\text{len})$ allocation for `canonical_json_to_vec_bounded`.

---

## 3. Closed Canonical Binary Wire Codec (`codec/wire/`)

### Unified `WireBuilder` Encoding Algorithm (`wire/encode.rs`)
1. **Why not serialize via `serde_json::to_value`?**
   `serde_json::Value` normalizes positive `i64` values into `PosInt(u64)`, which would emit `TAG_U64 (4)` instead of `TAG_I64 (3)` and break bit-for-bit binary wire compatibility with persisted artifacts.
2. **Single-source generic `WireBuilder` trait**:
   - `WireSerializer<B: WireBuilder>` implements `serde::Serializer` once, preserving exact signedness (`i64` → `TAG_I64`, `u64` → `TAG_U64`), finite-float `-0.0 → +0.0` normalization (`TAG_F64`), and depth guard (`<= 128`).
   - Instantiating `B = WireLen` computes the exact encoded byte length without allocating payload buffers (`canonical_wire_len`).
   - Instantiating `B = WireNode` builds the closed value tree, sorts object entries by raw UTF-8 key bytes (`a.0.as_bytes().cmp(b.0.as_bytes())`), rejects duplicate keys (`NonCanonical`), checks `len <= max_bytes` (`SizeLimit`), reserves exact output via `Vec::try_reserve_exact`, and emits the binary frame (`canonical_wire` / `canonical_wire_bounded`).

### Canonical-Verified Decoding Algorithm (`wire/decode.rs`)
1. **Boundary & cursor decode**: Reject `bytes.len() > max_bytes` upfront, then parse via `WireCursor` enforcing depth `<= 128`, remaining-byte bounds before `try_reserve_exact` on arrays/objects, strictly ascending byte-sorted unique object keys (`NonCanonical` on disorder or duplicate), finite `f64`, and zero trailing bytes.
2. **Round-trip canonical re-encode check**: Deserialize into `T`, re-encode via `canonical_wire(&decoded)?`, and assert byte-for-byte equality against the original `bytes`. Any discrepancy (e.g., `-0.0`, non-canonical integer tag, ignored unknown field) fails closed with `WireError::NonCanonical`.

- **Complexity**: Encode $O(|T| + \sum k_i \log k_i)$; Decode $O(n + |T| + \sum k_i \log k_i)$ (including round-trip canonical verification).
