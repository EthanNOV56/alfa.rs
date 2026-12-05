# `alfars-core::ids`, `provenance` & `fs_util` Exit Specification

> Layer: **L0a (`alfars-core`)** · Architecture: [ids.md](../../../architecture/modules/l0/alfars-core/ids.md) · Governing ADR: [ADR-007](../../../decisions/ADR-007-l0-core-contracts-decomposition.md)

This specification defines the public contracts for `alfars-core::ids`, `alfars-core::provenance`, and the transitional quarantine boundary of `fs_util` prior to its exit into L1 `alfars-persistence`.

### Lint Compliance Baseline
All non-test code compiles cleanly under `#![forbid(unsafe_code)]` and the strict L0 `deny` lint baseline defined in [l0/README.md](../../../architecture/modules/l0/README.md).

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
    pub major: u16,
    pub minor: u16,
}

impl SchemaVersion {
    #[must_use]
    pub const fn new(major: u16, minor: u16) -> Self;
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DataVersion {
    pub dataset: DatasetHandle,
    pub fingerprint: String,
    pub created_at: Timestamp,
}

impl DataVersion {
    #[must_use]
    pub fn new(dataset: DatasetHandle, fingerprint: impl Into<String>, created_at: Timestamp) -> Self;
}
```

### Opaque Surrogate Key Contract (`InstrumentId`)
- `InstrumentId(u64)` is a **multi-asset opaque surrogate key** allocated by L1 `alfars-data`'s Security Master — **not** an exchange ticker integer. It uniformly identifies equities (`000001.SZ`), futures (`rb2501.SHFE`, `IF2506.CFFEX`), options, convertible bonds, and derivatives while preventing historical ticker-reuse collisions and keeping hot-path axes 8-byte `Copy`.
- Contract metadata (exchange symbol, asset class, futures `VarietyId`, contract multiplier, expiry, margin rules, continuous-roll mapping) resides exclusively in L1 Security Master tables keyed by `InstrumentId`.
- **Prohibited**: Parsing `InstrumentId::as_u64()` as a numeric exchange ticker or relying on arbitrary insertion order across persisted artifacts without Security Master stability or canonical symbol binding.

### Re-Homed Out of L0a
- `IssuerId`, `VarietyId` (consumed exclusively by L1 `alfars-data`) → **re-homed to `alfars-data`** (no L0 presence).

---

## 2. Generic Content-Addressed Digest Primitive (`ids/digest.rs`)

Single canonical 64-character lowercase SHA-256 hex identity primitive composed by all `alfars-contracts::domain_ids` newtypes (eliminating 6 duplicate hex validators and bounded Serde adapters).

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DigestIdError {
    InvalidLength { expected: usize, actual: usize },
    InvalidHexByte { index: usize },
}
// Implements `fmt::Display` and `std::error::Error`.

/// Phantom-tagged 64-char lowercase hexadecimal SHA-256 digest identity.
/// Deserializes through `alfars_core::codec::serde_guard::deserialize_string` and validates canonical hex.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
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

// Canonical trait implementations:
//   impl<Tag> AsRef<str> for Sha256Hex<Tag>
//   impl<Tag> fmt::Display for Sha256Hex<Tag>
//   impl<Tag> FromStr for Sha256Hex<Tag>        (Err = DigestIdError)
//   impl<Tag> TryFrom<String> for Sha256Hex<Tag> (Error = DigestIdError)
//   impl<Tag> Serialize / Deserialize for Sha256Hex<Tag>  (transparent canonical string)
```

### Invariants
- Exact length: `64` ASCII bytes.
- Allowed byte set: strictly lowercase hex (`'0'..='9' | 'a'..='f'`); uppercase hex is rejected to preserve byte-exact canonical identity.

---

## 3. Frequency & Field-Key Parsing (`ids/field_key.rs`)

```rust
#[must_use]
pub fn parse_freq(s: &str) -> Option<Frequency>;

#[must_use]
pub fn split_field(s: &str) -> (Option<Frequency>, &str);
```

### Contract
- `parse_freq` recognizes canonical lowercase/case-insensitive frequency tokens (`1m`, `5m`, `15m`, `30m`, `1h`, `8h`, `1d`, `1w`, `1M`, `1q`, etc.) and returns `None` for unrecognized strings.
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
- Zero `build.rs`: values are lazily initialized once via `OnceLock` from environment overrides (`ALFARS_BUILD_ID`, `ALFARS_GIT_HASH`, `ALFARS_RUSTC_SEMVER`) with deterministic fallbacks (`alfars-<CARGO_PKG_VERSION>`, `"dev"`, `"unknown"`).
- Transitional alias `alfars_core::build_info` is marked `#[deprecated(note = "use alfars_core::provenance")]`.

---

## 5. Transitional `atomic_fs` Quarantine & Exit Contract

While legacy L1/L2 direct-disk paths (`alfars-expr/src/corpus.rs`, `alfars-expr/src/bulk.rs`, `alfars-strat/src/model/scratch.rs`, `alfars-data/src/expr_corpus.rs`) are migrated onto L1 `alfars-persistence`:

### Deleted Immediately (Zero External Callers in `windows_worker_fs.rs`)
- `WindowsAccessContract`
- `WindowsCredentialFile`
- `WindowsLexicalPath`
- `WindowsObjectFacts`
- `WindowsPathKind`
- `WindowsPublishError`
- `validate_windows_object_facts`
- `validate_windows_physical_facts`

### Transitional Deprecated Surface (`#[deprecated]` Pending Exit to L1 `alfars-persistence`)
- Retained solely for active callers until Stage 3 exit:
  - Directory sync & non-replacing atomic rename primitives (`CorpusDirectory` / `StableDirectory`, `sync_directory`, `rename_no_replace`, platform path helpers)
  - Minimal Windows stable-handle inspection primitives actively referenced by `alfars-warehouse` / `alfars-expr` / `alfars-strat` (`WindowsStableDirectory`, `WindowsFileIdentity`, `WindowsNodeKind`, `WindowsExecutionError`, `WindowsExecutionPathShape`, `open_stable_source_input`, `inspect_physical_object`, `execution_inspect_physical_object`, `execution_identity_scratch_bytes`, `execution_metadata_scratch_bytes`)
- **Policy gate**: No new non-`alfars-persistence` caller may import `fs_util` / `atomic_fs`.
- **Exit milestone**: Remove the entire module and all OS-conditional dependencies (`rustix`, `cap-std`, `cap-fs-ext`, `windows-permissions`, `winsafe`, `rand`, `zeroize`) from `alfars-core` once those 4 legacy files route through `alfars-persistence`.
