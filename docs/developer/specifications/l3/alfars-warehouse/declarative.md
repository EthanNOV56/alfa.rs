# `alfars-warehouse::declarative` Specification

> Layer: **L3 Business / Passive Research Artifact Registry Plane (`alfars-warehouse`, Depth-1 L3 Crate · 100% Legacy-Free)** · Architecture: [alfars-warehouse.md](../../../architecture/modules/l3/alfars-warehouse.md) · Governing ADRs: [ADR-018](../../../decisions/ADR-018-l3-research-artifact-registry-warehouse-decomposition.md), [ADR-024](../../../decisions/ADR-024-workspace-zero-legacy-data-strict-lint-and-granularity.md)

This specification defines the passive `declarative` catalog registry (`DeclarativeFactorWarehouse` and its DTOs, vertically absorbed into core `alfars-warehouse` in ADR-018 Stage 2 and decomposed into balanced Rust 2024 submodules `declarative/{types, eval, store, queries}.rs` in ADR-024 Stage 4). The temporary ADR-018 `legacy::{execution_storage, w2_diag}` quarantine modules were permanently deleted in ADR-024 Stage 2 (`alfars-warehouse` is 100% legacy-free).

Companion specification:
- [core-storage-isolation-and-promotion.md](core-storage-isolation-and-promotion.md) — Core acyclic modules (`types`, `fs_adapter`, `parquet_io`, `query_index`, `store`, `checkpoint`, `promotion`, `retention`), `lib.rs` facade, concurrency/isolation invariants, `[strict_lint_ratchet]` lock, CI `--lib` wiring, and Python surface.

---

## 1. Core `declarative` — Passive Declarative Factor Catalog Registry

`declarative` (`crates/alfars-warehouse/src/declarative.rs` + `declarative/{types, eval, store, queries}.rs`) is an orthogonal core leaf above `types` (`declarative ⊥ {fs_adapter, parquet_io, query_index, store, checkpoint, promotion, retention}`). It owns passive JSON factor-catalog persistence, canonical AST expression validation, fail-closed `WarehouseMode` isolation, cross-process `ExclusiveFileLock` mutation serialization, and pure multiple-testing/FDR scoring helpers.

### 1.1 Dependency & Responsibility Boundary

- **Allowed Dependencies**:
  - `std` (`collections`, `fs`, `path`, `sync::Mutex`, `time::SystemTime`)
  - L0a `alfars-core`: `codec::canonical_json::Sha256Sink`, `time::Date::from_civil` (for civil-date validation without `chrono`)
  - L0b `alfars-contracts`: `governance::artifact_closure::WarehouseMode`
  - L1 clean core `alfars-persistence`: `atomic::{AtomicWriteOptions, ExclusiveFileLock, write_bytes_atomic}`, `fs::{open_regular_nofollow, read_regular_file_bounded}`, and `PersistenceError`
  - L2 clean core `alfars-expr`: `OperatorRegistry::platform()`, `parse_checked_program`, `parser::reject_label_only_ops`
  - L2 clean core `alfars-diag`: `bh_fdr_nan_safe`, `by_fdr_nan_safe`, `statistical_power`
  - `serde`, `serde_json`
- **Strictly Forbidden Inside `alfars-warehouse::declarative`**:
  - Zero `chrono` (ISO `YYYY-MM-DD` validation uses `Date::from_civil`; wall-clock epoch micros uses `SystemTime::now().duration_since(UNIX_EPOCH)`; UTC RFC 3339 string formatting from epoch micros uses pure civil-calendar arithmetic).
  - Zero `sha2` (uses L0a `Sha256Sink`).
  - Zero `alfars-data` or `AlfarsLab` compute dependencies (`LabError`, `LabWindowGuard`, `run_declarative_test_batch`, `run_declarative_revise_policy`, `DeclarativeBatchOptions`, `FactorValueRecord`, `FactorCorrMatrixReport`, `QuantileBacktestReport`, `factor_board`, or HTML/Markdown catalog renderers remain in sibling L3 `alfars-lab`).

### 1.2 Native Typed Error Domain

Structured error enum replacing unstructured string matching:

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeclarativeWarehouseError {
    /// Invalid config field, asset class, date, role/status filter, expression syntax, or parameter bound.
    InvalidInput(String),
    /// Requested `store_dir`, asset-class state file, or `release_id` does not exist.
    NotFound(String),
    /// Mutating operation (`reserve`, `revise_policy*`, `commit_state_atomic`, `commit_with_locked_reload`) attempted under `WarehouseMode::ProductionRo`.
    ReadOnlyViolation(String),
    /// Fail-closed AST firewall rejected lookahead label-only ops (`fwd_ret`, `fwd_ret_c2c`).
    Lookahead(String),
    /// Underlying filesystem read, JSON parse/encode, atomic write, lock timeout, schema version, or mutex failure.
    Storage(String),
}
```

- Implements `std::fmt::Display`, `std::error::Error`, and `From<PersistenceError>` (`NotFound` → `NotFound`, `ReadOnlyViolation` → `ReadOnlyViolation`, `InvalidConfig` → `InvalidInput`, other → `Storage`).
- `alfars-lab` maps `DeclarativeWarehouseError::Lookahead(detail)` directly to `LabError::Lookahead { detail }` and all other variants to `LabError::Internal(...)`.
- `alfars-py` maps structurally: `NotFound` → `FileNotFoundError`, `InvalidInput` → `ValueError`, `Lookahead` → `LookaheadError`, `ReadOnlyViolation` → `PermissionError`, `Storage` → `AlfarsError`.

### 1.3 Public Enums, Configuration & DTO Surface

All non-finite `f64` fields preserve JSON wire compatibility (`null` ↔ `NaN` via internal `serde_opt_f64`, `serde_f64_or_nan`, and `serde_matrix_f64` codecs) and read both `schema_version == 1` and `schema_version == 2` (`WAREHOUSE_SCHEMA_VERSION = 2`, filename `"factor_warehouse_v1.json"`):

- **Lifecycle, Role & Verdict Enums**:
  - `pub enum FactorRole { Alpha, Context }` (`as_str`, `parse`)
  - `pub enum DeclarativeLifecycle { Candidate, Registered, Rejected, Invalidated, Retired }` (`as_str`, `parse_filter`)
  - `pub enum DeclarativeFreshness { Valid, Due, Invalid }` (`as_str`, `parse_filter`)
  - `pub enum DeclarativeOosVerdict { Fresh, Reused }` (`as_str`)
  - `pub enum DeclarativePowerStatus { Adequate, Inadequate, NotEvaluated }` (`as_str`)
  - `pub enum DeclarativeDisposition { Registered, Rejected, KeptValid, MarkedDue, Revalidated, RemainsDue, ExactAlias }` (`as_str`)
- **Configuration & Reservation DTOs**:
  - `pub struct DeclarativeWarehouseConfig` (`Default`, `validate(&self) -> Result<(), DeclarativeWarehouseError>`, `policy_id(&self, family_id: &str) -> String`, `family_id(&self, family_alias: &str) -> String`)
  - `pub struct DeclarativeCandidateInput`
  - `pub struct DeclarativeReservation`
  - `pub struct DeclarativeAliasRecord`
  - `pub struct DeclarativeFamilyPolicy`
- **Record, Pagination & Diagnostic Payload DTOs**:
  - `pub struct DeclarativeFactorRecord`
  - `pub struct DeclarativeFactorPage`
  - `pub struct DeclarativeFactorHistory`
  - `pub struct DeclarativeFactorBatchReport`
  - `pub struct IcDecayHorizonStats`
  - `pub struct YearlyIcStats`
  - `pub struct QuantileBucketStats`
  - `pub struct QuantileProfilePayload`
  - `pub struct NearestPeerEntry`
  - `pub struct DistributionSummaryPayload`
  - `pub struct DeclarativeWarehouseSummary`
  - `pub struct PersistedCorrMatrixView`
- **Caller-First Transactional State Carriers** *(strictly consumed by `alfars-lab::governance::declarative_warehouse::batch::run_declarative_test_batch` so compute evaluation stays outside the warehouse lock while storage remains owned by `alfars-warehouse`)*:
  - `pub struct AlphaAttemptRecord` (with `pub fn hypothesis_key(&self) -> String`, `pub fn ledger_match_key(&self) -> String`)
  - `pub struct PersistedCorrSnapshot`
  - `pub struct DeclarativeWarehouseState`

### 1.4 `DeclarativeFactorWarehouse` Public Methods & Shared Pure Helpers

- **Construction, Discovery & Mode Queries**:
  - `DeclarativeFactorWarehouse::new(config: DeclarativeWarehouseConfig) -> Result<Self, DeclarativeWarehouseError>` (`WarehouseMode::ResearchRw`)
  - `DeclarativeFactorWarehouse::open_readonly(store_dir: PathBuf, asset_class: &str) -> Result<Self, DeclarativeWarehouseError>` (`WarehouseMode::ProductionRo`; fails closed with `NotFound` if `store_dir` or `<store_dir>/<asset_class>/factor_warehouse_v1.json` is absent)
  - `DeclarativeFactorWarehouse::list_asset_classes(store_dir: &Path) -> Result<Vec<String>, DeclarativeWarehouseError>`
  - `mode(&self) -> WarehouseMode`, `is_read_only(&self) -> bool`, `config(&self) -> &DeclarativeWarehouseConfig`
- **Read-Only Queries & Stamp-Verified Reload** *(TOCTOU-free single-open `open_regular_nofollow` + `file.metadata()` stamp + `read_regular_file_bounded(..., 64 MiB)`)*:
  - `reload`, `get`, `history`, `aliases`, `list`, `list_filtered`, `summary`, `corr_matrix_with_meta`, `load_state_snapshot`
- **Cross-Process Lock-Serialized Mutations** *(guarded by L1 `ExclusiveFileLock` with bounded backoff + atomic `0o600` persistence)*:
  - `reserve`, `revise_policy`, `revise_policy_with_external_trials`, `reserve_in_state`, `commit_state_atomic`, `commit_with_locked_reload` (reloads authoritative disk state under exclusive file lock before merging concurrent updates and atomically committing)
- **Shared Pure Scoring Helpers** *(shared by `revise_policy_with_external_trials` and `alfars-lab::governance::declarative_warehouse::batch::run_declarative_test_batch`)*:
  - `compute_fdr_map`, `estimate_power_status`, `transition_lifecycle`, `has_overlapping_tested_window`, `count_unique_alpha_attempts`, `evaluate_alpha_rejections`

### 1.5 `WarehouseMode` Isolation Truth Table (`declarative`)

| Method | `WarehouseMode::ResearchRw` (`new`) | `WarehouseMode::ProductionRo` (`open_readonly`) |
|---|---|---|
| `reserve`, `revise_policy`, `revise_policy_with_external_trials`, `commit_state_atomic`, `commit_with_locked_reload` | Allowed (cross-process L1 `ExclusiveFileLock` + `write_bytes_atomic`, `0o600`, `sync_parent: true`) | **Fail-closed `Err(DeclarativeWarehouseError::ReadOnlyViolation)`** before acquiring any lock or touching disk |
| `reload`, `get`, `history`, `aliases`, `list`, `list_filtered`, `summary`, `corr_matrix_with_meta`, `load_state_snapshot` | Allowed (empty default if state file absent; bounded `O_NOFOLLOW` read) | Allowed with **zero filesystem writes** (returns `Err(NotFound)` if state file disappears; bounded `O_NOFOLLOW` read) |

---

## 2. Future Extensions

1. **Strategy-Library Catalog Storage (`StratRecord`)**: Passive strategy-artifact catalog indexing mirroring `DeclarativeFactorWarehouse` for alpha-strategy bundles can be introduced under `alfars-warehouse` if cross-process queryable strategy metadata becomes required.
