# `alfars-core::ids`, `provenance` & `fs_util` Exit Specification

> Layer: **L0a (`alfars-core`)** · Architecture: [ids.md](../../../architecture/modules/l0/alfars-core/ids.md) · Governing ADR: [ADR-007](../../../decisions/ADR-007-l0-core-contracts-decomposition.md)

This specification defines the public contracts for `alfars-core::ids`, `alfars-core::provenance`, and records the completed exit of `fs_util` into L1 `alfars-persistence`.

### Lint & Layout Compliance Baseline
- All non-test code across `alfars-core` compiles cleanly with **0 `#[allow(...)]`** and **0 `#[deprecated]` shims** under crate-level `#![forbid(unsafe_code)]` and the 11 strict L0 `deny` lints in `crates/alfars-core/src/lib.rs` (defined in [l0/README.md](../../../architecture/modules/l0/README.md)).
- Rust 2024 module layout: zero `mod.rs` files anywhere under `crates/alfars-core/src/` (`time.rs`, `codec.rs`, `ids.rs`, `provenance.rs`).

---

## 1. Scalar Identity Primitives (`ids/scalar.rs`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct InstrumentId(pub u64);

impl InstrumentId {
    #[must_use]
    pub const fn new(v: u64) -> Self;
    #[must_use]
    pub const fn as_u64(self) -> u64;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SourceId(pub u64);

impl SourceId {
    #[must_use]
    pub const fn new(v: u64) -> Self;
    #[must_use]
    pub const fn as_u64(self) -> u64;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DatasetHandle(pub u64);

impl DatasetHandle {
    #[must_use]
    pub const fn new(v: u64) -> Self;
    #[must_use]
    pub const fn as_u64(self) -> u64;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StorageHandle(pub u64);

impl StorageHandle {
    #[must_use]
    pub const fn new(v: u64) -> Self;
    #[must_use]
    pub const fn as_u64(self) -> u64;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SchemaVersion {
    pub major: u32,
    pub minor: u32,
}

impl SchemaVersion {
    #[must_use]
    pub const fn new(major: u32, minor: u32) -> Self;
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DataVersion {
    pub dataset: DatasetHandle,
    pub schema: SchemaVersion,
    pub fingerprint: String,
    pub created_at: Timestamp,
    pub supersedes: Option<Box<DataVersion>>,
}

impl DataVersion {
    #[must_use]
    pub fn new(
        dataset: DatasetHandle,
        fingerprint: impl Into<String>,
        created_at: Timestamp,
    ) -> Self;
}
```

### Persistence Compatibility & Opaque Surrogate Key Contract
- `SchemaVersion` retains `u32` fields and `DataVersion` retains all 5 fields (`dataset`, `schema`, `fingerprint`, `created_at`, `supersedes`) to preserve wire/checkpoint and PyO3 compatibility.
- `InstrumentId(u64)` is a **multi-asset opaque surrogate key** allocated by L1 `alfars-data`'s Security Master — **not** an exchange ticker integer. It uniformly identifies equities (`000001.SZ`), futures (`rb2501.SHFE`, `IF2506.CFFEX`), options, convertible bonds, and derivatives while preventing historical ticker-reuse collisions and keeping hot-path axes 8-byte `Copy`.
- Contract metadata (exchange symbol, asset class, futures `VarietyId`, contract multiplier, expiry, margin rules, continuous-roll mapping) resides exclusively in L1 Security Master tables keyed by `InstrumentId`.
- **Prohibited**: Parsing `InstrumentId::as_u64()` as a numeric exchange ticker or relying on arbitrary insertion order across persisted artifacts without Security Master stability or canonical symbol binding.

### Re-Homed Out of L0a
- `IssuerId(pub u64)` and `VarietyId(pub u64)` (consumed exclusively by L1 `alfars-data`) are **re-homed to `crates/alfars-data/src/types.rs`** with zero L0 presence.

---

## 2. Generic Content-Addressed Digest Primitive (`ids/digest.rs`)

Single canonical 64-character lowercase SHA-256 hex identity primitive and validator composed by all `contracts/*_ids.rs` (`audit_ids`, `diag_ids`, `distributed_ids`, `expr_ids`, `opt_ids`, `warehouse_ids`) and `contracts/artifact_closure.rs`.

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DigestIdError {
    InvalidLength { expected: usize, actual: usize },
    InvalidHexByte { index: usize },
}
// Implements `fmt::Display` and `std::error::Error`.

pub const fn validate_sha256_hex(value: &str) -> Result<(), DigestIdError>;

#[must_use]
pub const fn is_valid_sha256_hex(value: &str) -> bool;

/// Phantom-tagged 64-char lowercase hexadecimal SHA-256 digest identity.
/// Deserializes via standard `String::deserialize` and validates canonical lowercase hex.
pub struct Sha256Hex<Tag> { /* private: String, PhantomData<fn() -> Tag> */ }

impl<Tag> Sha256Hex<Tag> {
    pub fn parse(value: impl Into<String>) -> Result<Self, DigestIdError>;
    #[must_use]
    pub fn from_bytes(digest: [u8; 32]) -> Self;
    #[must_use]
    pub fn as_str(&self) -> &str;
    #[must_use]
    pub fn into_inner(self) -> String;
}

// Manual trait implementations (zero trait bounds on `Tag`):
//   impl<Tag> fmt::Debug / Clone / PartialEq / Eq / PartialOrd / Ord / Hash for Sha256Hex<Tag>
//   impl<Tag> AsRef<str> for Sha256Hex<Tag>
//   impl<Tag> fmt::Display for Sha256Hex<Tag>
//   impl<Tag> FromStr for Sha256Hex<Tag>        (Err = DigestIdError)
//   impl<Tag> TryFrom<String> for Sha256Hex<Tag> (Error = DigestIdError)
//   impl<Tag> Serialize / Deserialize for Sha256Hex<Tag>  (transparent canonical lowercase hex)
```

### Invariants
- Exact length: `64` ASCII bytes.
- Allowed byte set: strictly lowercase hex (`'0'..='9' | 'a'..='f'`); uppercase hex is rejected to preserve byte-exact canonical identity.

---

## 3. Frequency & Field-Key Parsing (`ids/field_key.rs`)

```rust
#[must_use]
pub const fn parse_freq(s: &str) -> Option<Frequency>;

#[must_use]
pub fn split_field(s: &str) -> (Option<Frequency>, &str);
```

### Contract
- `parse_freq` recognizes canonical ASCII case-insensitive frequency tokens (`1m`, `5m`, `15m`, `30m`, `1h`, `8h`, `1d`, `1w`, `1mn`, `1q`) and returns `None` for unrecognized strings.
- `split_field("freq:name")` splits on the first `:` when the prefix is a valid frequency; otherwise returns `(None, s)`.

---

## 4. Runtime Build Provenance (`provenance.rs`)

```rust
#[must_use]
pub fn source_build_id() -> &'static str;

#[must_use]
pub fn git_hash() -> &'static str;

#[must_use]
pub fn rustc_semver() -> &'static str;

#[must_use]
pub fn cargo_lock_sha256() -> &'static str;
```

### Contract
- Zero `build.rs`: values are lazily initialized once via `OnceLock` from environment overrides (`ALFARS_BUILD_ID`, `ALFARS_GIT_HASH`, `ALFARS_RUSTC_SEMVER`, `ALFARS_CARGO_LOCK_SHA256`) with deterministic fallbacks (`alfars-<CARGO_PKG_VERSION>`, `"dev"`, `"rustc-workspace"`, and `option_env!("ALFARS_CARGO_LOCK_SHA256")` → `""` so distributed workers fail closed when no full lockfile SHA-256 is supplied).
- **Direct cut (zero `#[deprecated]` shims)**: `alfars_core::build_info` was removed and replaced directly by `alfars_core::provenance` (re-exported as `alfars::provenance`) across all workspace callers so strict `-- -D warnings` gates remain untouched.

---

## 5. `fs_util` Exit to L1 `alfars-persistence` (**COMPLETE — Stage 3**)

In ADR-007 Stage 3, `fs_util` was removed completely from L0a `alfars-core` with zero `#[deprecated]` shims:

- **Moved to L1 `alfars-persistence`**: `corpus_fs.rs` and `windows_worker_fs.rs` now live directly at `crates/alfars-persistence/src/{corpus_fs, windows_worker_fs}.rs` (zero `mod.rs`), exported as `alfars_persistence::corpus_fs` and `#[cfg(any(windows, test))] alfars_persistence::windows_worker_fs`.
- **Direct-cut callers**: All external callers (`alfars-warehouse`, `alfars-strat`, `alfars-expr`, `alfars-data`) were direct-cut onto `alfars_persistence::{corpus_fs, windows_worker_fs}`.
- **Platform-agnostic `alfars-core` end-state**:
  - Removed all OS-conditional dependencies (`rustix`, `cap-std`, `cap-fs-ext`, `windows-permissions`, `winsafe`, `rand`, `zeroize`) and `tempfile` dev-dependency from `crates/alfars-core/Cargo.toml`.
  - Direct `[dependencies]` of `alfars-core` are strictly `{chrono, serde, serde_json, sha2}` with zero workspace crate deps and zero `build.rs`.
  - All 11 strict L0 `deny` lints are enforced at crate root (`crates/alfars-core/src/lib.rs`) with `0` `#[allow]`.
- **Policy locks (`tools/policy.toml` + `py-alfars/tests/test_policy_guard.py`)**:
  - Unidirectional L1 pipeline `["alfars-persistence", "alfars-data"]` prevents Control-Plane `alfars-persistence` from ever depending on Data-Plane `alfars-data`.
  - `zero_workspace_deps = ["alfars-core", "alfars-finmath"]` and isolated OS heavy deps (`cap-std`, `cap-fs-ext`, `windows-permissions`, `winsafe`, `zeroize`) plus `test_alfars_core_is_pure_platform_agnostic` prevent OS dependency regression back into L0a.
