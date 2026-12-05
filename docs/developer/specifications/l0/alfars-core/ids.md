# `alfars-core::ids`, `provenance` & `fs_util` Exit Specification

> Layer: **L0a (`alfars-core`)** · Architecture: [ids.md](../../../architecture/modules/l0/alfars-core/ids.md) · Governing ADR: [ADR-007](../../../decisions/ADR-007-l0-core-contracts-decomposition.md)

This specification defines the public contracts for `alfars-core::ids`, `alfars-core::provenance`, and the transitional quarantine boundary of `fs_util` prior to its exit into L1 `alfars-persistence`.

### Lint & Layout Compliance Baseline
- All non-test code in `ids/` and `provenance.rs` compiles cleanly with **0 `#[allow(...)]`** and **0 `#[deprecated]` shims** under `#![forbid(unsafe_code)]` and the 11 strict L0 `deny` lints defined in [l0/README.md](../../../architecture/modules/l0/README.md).
- Rust 2024 module layout: zero `mod.rs` files anywhere under `crates/alfars-core/src/` (`ids.rs`, `contracts.rs`, `fs_util.rs`, `time.rs`, `codec.rs`).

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
```

### Contract
- Zero `build.rs`: values are lazily initialized once via `OnceLock` from environment overrides (`ALFARS_BUILD_ID`, `ALFARS_GIT_HASH`, `ALFARS_RUSTC_SEMVER`) with deterministic fallbacks (`alfars-<CARGO_PKG_VERSION>`, `"dev"`, `"rustc-workspace"`).
- **Direct cut (zero `#[deprecated]` shims)**: `alfars_core::build_info` was removed and replaced directly by `alfars_core::provenance` (re-exported as `alfars::provenance`) across all workspace callers so strict `-- -D warnings` gates remain untouched.

---

## 5. Transitional `fs_util` Quarantine & Exit Contract

While legacy L1/L2 direct-disk paths (`alfars-expr/src/corpus.rs`, `alfars-expr/src/bulk.rs`, `alfars-strat/src/model/scratch.rs`, `alfars-data/src/expr_corpus.rs`) are migrated onto L1 `alfars-persistence`, `crates/alfars-core/src/fs_util.rs` (`corpus_fs`, `windows_worker_fs`) underwent a cross-platform caller audit in Stage 1c:

### Deleted Dead Code (Zero External & Zero `#[cfg(windows)] mod platform` Callers)
- `validate_windows_object_facts`
- `validate_windows_object_facts_with_sddl`

### Demoted from `pub` to Internal (`#[cfg(any(windows, test))]`, Zero External Crate Callers)
- Private to `windows_worker_fs.rs`: `WindowsPathKind`, `WindowsAccessContract`, `WindowsObjectFacts`, `validate_windows_physical_facts`
- Crate-sibling `pub(super)` (consumed only by `fs_util::corpus_fs` and `mod platform`): `WindowsLexicalPath`, `parse_windows_fixed_path_text`

### Retained `pub` Surface (Verified External Callers Pending Stage 3 Exit to L1 `alfars-persistence`)
- `fs_util::corpus_fs`: `CorpusDirectory`, `sync_directory`, `rename_no_replace`, plus `#[cfg(windows)]` path/free-space helpers (`windows_free_bytes`, `windows_lexical_absolute`, `windows_canonical_path`)
- `fs_util::windows_worker_fs`:
  - Cross-platform value types referenced by `alfars-warehouse`: `WindowsNodeKind`, `WindowsFileIdentity`
  - `#[cfg(windows)]` types referenced by `alfars-persistence` / `alfars-distributed`: `WindowsPublishError` (returned by `WindowsCacheContext::publish_no_replace`), `WindowsCredentialFile` (returned by `open_credential`)
  - `#[cfg(windows)]` platform exports referenced by `alfars-warehouse`, `alfars-expr`, `alfars-strat`, `alfars-persistence`, `alfars-distributed`: `WindowsCacheContext`, `WindowsExecutionError`, `WindowsExecutionPathShape`, `WindowsStableDirectory`, `WindowsStableInput`, `execution_identity_scratch_bytes`, `execution_inspect_physical_object`, `execution_metadata_scratch_bytes`, `inspect_physical_object`, `open_credential`, `open_stable_input`, `open_stable_source_input`, `provision_worker_credential`, `seal_worker_root` (plus `#[cfg(all(windows, test))]` test helpers `secure_test_cache_root`, `secure_test_cache_root_read_only`, `secure_test_credential`)
- **Policy gate**: No new non-`alfars-persistence` caller may import `fs_util`.
- **Exit milestone (Stage 3)**: Remove the entire `fs_util` module and all OS-conditional dependencies (`rustix`, `cap-std`, `cap-fs-ext`, `windows-permissions`, `winsafe`, `rand`, `zeroize`) from `alfars-core` once those legacy direct-disk callers route through L1 `alfars-persistence`.
