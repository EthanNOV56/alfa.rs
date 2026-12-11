# `alfars-warehouse::{declarative, legacy}` Specification

> Layer: **L3 Business / Passive Research Artifact Registry Plane (`alfars-warehouse`, Depth-1 L3 Crate · Second L3 Crate)** · Architecture: [alfars-warehouse.md](../../../architecture/modules/l3/alfars-warehouse.md) · Governing ADR: [ADR-018](../../../decisions/ADR-018-l3-research-artifact-registry-warehouse-decomposition.md)

This specification defines (1) the Stage 2 vertically absorbed clean core `declarative` catalog registry (`DeclarativeFactorWarehouse` and its DTOs, replacing `crates/alfars-lab/src/declarative_warehouse.rs:1–2208` + DTOs in `declarative_warehouse_diag.rs`), (2) the temporary deletion-bound policy-quarantined `legacy/` surface (`legacy::execution_storage` and `legacy::w2_diag`, allowlist strictly `["alfars-lab"]`) including its Stage 1a/1b defect fixes, double legacy exit, Stage 2 W3 replay absorption, complete `legacy_forbid_inherent_impls` core nominal type lock list, and retirement criteria, and (3) `Future Extensions (Do Not Implement Yet)`.

Companion specification:
- [core-storage-isolation-and-promotion.md](core-storage-isolation-and-promotion.md) — Core acyclic modules (`types`, `fs_adapter`, `parquet_io`, `query_index`, `store`, `checkpoint`, `promotion`, `retention`), `lib.rs` facade, Stage 1a/1b pruning and concurrency/isolation fixes, 13th 7/7 `[strict_lint_ratchet]` lock, CI `--lib` wiring, and Stage 3 Python surface.

---

## 1. Core `declarative` — Passive Declarative Factor Catalog Registry (Stage 2 Absorption)

`declarative` (`crates/alfars-warehouse/src/declarative.rs`) is an orthogonal core leaf above `types` (`declarative ⊥ {fs_adapter, parquet_io, query_index, store, checkpoint, promotion, retention}`). It vertically absorbs passive JSON factor-catalog persistence (`~2,500+` production LOC from `crates/alfars-lab/src/declarative_warehouse.rs:1–2208` and pure DTOs/filters from `crates/alfars-lab/src/declarative_warehouse_diag.rs:52–180, 649–761`) under strict `Replace-Don't-Append` discipline: upstream duplicates in `alfars-lab` are deleted and replaced by imports/re-exports from `alfars_warehouse::declarative` in the same Stage 2 commit.

### 1.1 Dependency & Responsibility Boundary

- **Allowed Dependencies (Zero New Cargo Deps — Stays `13 prod / 1 dev`)**:
  - `std` (`collections`, `fs`, `path`, `sync::Mutex`, `time::SystemTime`)
  - L0a `alfars-core`: `codec::canonical_json::Sha256Sink` (replaces `sha2`), `time::Date::from_civil` (for civil-date validation without `chrono`)
  - L0b `alfars-contracts`: `governance::artifact_closure::WarehouseMode` (replaces bare `read_only: bool`)
  - L1 clean core `alfars-persistence`: `atomic::{AtomicWriteOptions, write_bytes_atomic}` and `PersistenceError`
  - L2 clean core `alfars-expr`: `OperatorRegistry::platform()`, `parse_checked_program`, `parser::reject_label_only_ops` (zero `alfars_expr::legacy::*`)
  - L2 clean core `alfars-diag`: `bh_fdr_nan_safe`, `by_fdr_nan_safe`, `statistical_power` (zero `alfars_diag::legacy::*`)
  - `serde`, `serde_json`
- **Strictly Forbidden Inside `alfars-warehouse::declarative`**:
  - Zero `chrono` (ISO `YYYY-MM-DD` validation uses `Date::from_civil`; wall-clock epoch micros uses `SystemTime::now().duration_since(UNIX_EPOCH)`; UTC RFC 3339 string formatting from epoch micros uses pure civil-calendar arithmetic).
  - Zero `sha2` (uses L0a `Sha256Sink`).
  - Zero `AlfarsLab`, `LabError`, `LabWindowGuard`, `run_declarative_test_batch`, `run_declarative_revise_policy`, `DeclarativeBatchOptions`, `FactorValueRecord`, `FactorCorrMatrixReport`, `QuantileBacktestReport`, `factor_board`, or HTML/Markdown catalog renderers (`render_catalog_markdown`, `render_catalog_html`) — all active compute runners, market-panel diagnostic extractors, and UI renderers remain in sibling L3 `alfars-lab`.

### 1.2 Native Typed Error Domain

Replaces unstructured `LabError::Internal(String)` substring matching (`crates/alfars-py/src/declarative_warehouse.rs:51–72`) with a clean structured error enum:

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeclarativeWarehouseError {
    /// Invalid config field, asset class, date, role/status filter, expression syntax, or parameter bound.
    InvalidInput(String),
    /// Requested `store_dir`, asset-class state file, or `release_id` does not exist.
    NotFound(String),
    /// Mutating operation (`reserve`, `revise_policy*`, `commit_state_atomic`) attempted under `WarehouseMode::ProductionRo`.
    ReadOnlyViolation(String),
    /// Fail-closed AST firewall rejected lookahead label-only ops (`fwd_ret`, `fwd_ret_c2c`).
    Lookahead(String),
    /// Underlying filesystem read, JSON parse/encode, atomic write, schema version, or mutex failure.
    Storage(String),
}
```

- Implements `std::fmt::Display`, `std::error::Error`, and `From<PersistenceError>` (`NotFound` → `NotFound`, `ReadOnlyViolation` → `ReadOnlyViolation`, `InvalidConfig` → `InvalidInput`, other → `Storage`).
- `alfars-lab` maps `DeclarativeWarehouseError::Lookahead(detail)` directly to `LabError::Lookahead { detail }` and all other variants to `LabError::Internal(...)`.
- `alfars-py` maps structurally: `NotFound` → `FileNotFoundError`, `InvalidInput` → `ValueError`, `Lookahead` → `LookaheadError`, `ReadOnlyViolation` → `PermissionError`, `Storage` → `AlfarsError`.

### 1.3 Public Enums, Configuration & DTO Surface

All non-finite `f64` fields preserve existing JSON wire compatibility (`null` ↔ `NaN` via internal `serde_opt_f64`, `serde_f64_or_nan`, and `serde_matrix_f64` codecs) and read both `schema_version == 1` and `schema_version == 2` (`WAREHOUSE_SCHEMA_VERSION = 2`, filename `"factor_warehouse_v1.json"`):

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
- **Record, Pagination & Diagnostic Payload DTOs** *(absorbed from `declarative_warehouse.rs` + `declarative_warehouse_diag.rs`)*:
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
- **Caller-First Transactional State Carriers** *(strictly consumed by `alfars-lab::declarative_warehouse::run_declarative_test_batch` so compute evaluation stays outside the warehouse mutex while storage remains owned by `alfars-warehouse`)*:
  - `pub struct AlphaAttemptRecord` (with `pub fn hypothesis_key(&self) -> String`, `pub fn ledger_match_key(&self) -> String`)
  - `pub struct PersistedCorrSnapshot`
  - `pub struct DeclarativeWarehouseState` (serializable on-disk state file previously named private `WarehouseStateFile`)

### 1.4 `DeclarativeFactorWarehouse` Public Methods & Shared Pure Helpers

```rust
pub struct DeclarativeFactorWarehouse {
    config: DeclarativeWarehouseConfig,
    sanitized_asset: String,
    mode: WarehouseMode,
    state_lock: Mutex<Option<CachedWarehouseState>>,
}

impl DeclarativeFactorWarehouse {
    /// Construct and validate a read-write (`WarehouseMode::ResearchRw`) declarative catalog handle.
    pub fn new(config: DeclarativeWarehouseConfig) -> Result<Self, DeclarativeWarehouseError>;

    /// Open an existing declarative catalog strictly in `WarehouseMode::ProductionRo`.
    /// Fails closed with `NotFound` if `store_dir` or `<store_dir>/<asset_class>/factor_warehouse_v1.json` is absent.
    pub fn open_readonly(
        store_dir: PathBuf,
        asset_class: &str,
    ) -> Result<Self, DeclarativeWarehouseError>;

    /// Discover sorted asset-class subdirectories containing `factor_warehouse_v1.json`.
    pub fn list_asset_classes(store_dir: &Path) -> Result<Vec<String>, DeclarativeWarehouseError>;

    pub fn mode(&self) -> WarehouseMode;
    pub fn is_read_only(&self) -> bool; // delegates to `self.mode.is_read_only()`
    pub fn config(&self) -> &DeclarativeWarehouseConfig;

    /// Check underlying file stamp (`mtime_nanos`, `file_len`, Unix `ino`) and reload if modified.
    pub fn reload(&self) -> Result<bool, DeclarativeWarehouseError>;

    /// Reserve a candidate (AST canonicalization, `reject_label_only_ops` lookahead gate,
    /// synonym alias deduplication, atomic write). Rejects `ProductionRo` fail-closed.
    pub fn reserve(
        &self,
        input: &DeclarativeCandidateInput,
    ) -> Result<DeclarativeReservation, DeclarativeWarehouseError>;

    pub fn get(&self, release_id: &str) -> Result<DeclarativeFactorRecord, DeclarativeWarehouseError>;

    pub fn history(
        &self,
        release_id: &str,
        after_event_id: Option<&str>,
        limit: usize,
    ) -> Result<DeclarativeFactorHistory, DeclarativeWarehouseError>;

    pub fn aliases(
        &self,
        release_id: &str,
        after_candidate_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<DeclarativeAliasRecord>, DeclarativeWarehouseError>;

    #[allow(
        clippy::too_many_arguments,
        reason = "Preserves established multi-axis catalog filter API consumed by alfars-lab and alfars-py"
    )]
    pub fn list(
        &self,
        status: Option<DeclarativeLifecycle>,
        freshness: Option<DeclarativeFreshness>,
        family_id: Option<&str>,
        tags: &[String],
        role: Option<FactorRole>,
        after_release_id: Option<&str>,
        limit: usize,
    ) -> Result<DeclarativeFactorPage, DeclarativeWarehouseError>;

    #[allow(
        clippy::too_many_arguments,
        reason = "Preserves established AF-111 catalog filter API with pillar and substring search"
    )]
    pub fn list_filtered(
        &self,
        status: &str,
        freshness: &str,
        family_id: Option<&str>,
        tags: Option<&[String]>,
        role: Option<FactorRole>,
        pillar: Option<&str>,
        search: Option<&str>,
        after_release_id: Option<&str>,
        limit: usize,
    ) -> Result<DeclarativeFactorPage, DeclarativeWarehouseError>;

    pub fn summary(&self) -> Result<DeclarativeWarehouseSummary, DeclarativeWarehouseError>;

    /// Filtered read-only view of the persisted Train-only Spearman correlation snapshot.
    /// Zero market-data access; returns `Ok(None)` if absent or `< 2` factors match.
    pub fn corr_matrix_with_meta(
        &self,
        role: Option<FactorRole>,
        status: &str,
    ) -> Result<Option<PersistedCorrMatrixView>, DeclarativeWarehouseError>;

    /// Revise family FDR/admission policy and re-score all persisted attempts + external trials
    /// without re-evaluating market data. Rejects `ProductionRo` fail-closed.
    #[allow(
        clippy::too_many_arguments,
        reason = "Preserves explicit declarative policy-revision contract with external trial merge"
    )]
    pub fn revise_policy_with_external_trials(
        &self,
        family_id: &str,
        fdr_method: &str,
        fdr_alpha: f64,
        minimum_effect: f64,
        desired_power: f64,
        min_monotonicity: Option<f64>,
        actor: &str,
        reason: &str,
        extra_external_trials: &[(String, f64)],
    ) -> Result<DeclarativeFactorBatchReport, DeclarativeWarehouseError>;

    #[allow(
        clippy::too_many_arguments,
        reason = "Thin convenience wrapper over revise_policy_with_external_trials"
    )]
    pub fn revise_policy(
        &self,
        family_id: &str,
        fdr_method: &str,
        fdr_alpha: f64,
        minimum_effect: f64,
        desired_power: f64,
        min_monotonicity: Option<f64>,
        actor: &str,
        reason: &str,
    ) -> Result<DeclarativeFactorBatchReport, DeclarativeWarehouseError>;

    // Caller-First transactional seam consumed strictly by `alfars-lab::declarative_warehouse::run_declarative_test_batch`:
    pub fn load_state_snapshot(&self) -> Result<DeclarativeWarehouseState, DeclarativeWarehouseError>;
    pub fn reserve_in_state(
        &self,
        state: &mut DeclarativeWarehouseState,
        input: &DeclarativeCandidateInput,
    ) -> Result<DeclarativeReservation, DeclarativeWarehouseError>;
    pub fn commit_state_atomic(
        &self,
        state: &mut DeclarativeWarehouseState,
    ) -> Result<(), DeclarativeWarehouseError>;
}
```

- **Shared Pure Scoring Helpers** (used internally by `revise_policy_with_external_trials` and called directly by `alfars-lab::declarative_warehouse::run_declarative_test_batch` so zero duplicate scoring logic remains):
  - `pub fn compute_fdr_map(family_attempts: &[&AlphaAttemptRecord], external_trials: &[(String, f64)], fdr_method: &str) -> (usize, HashMap<String, f64>)`
  - `pub fn estimate_power_status(mean_ic: f64, std_ic: f64, scored_days: usize, fdr_alpha: f64, desired_power: f64) -> DeclarativePowerStatus`
  - `pub fn transition_lifecycle(prev_lifecycle: DeclarativeLifecycle, prev_freshness: DeclarativeFreshness, passed: bool) -> (DeclarativeLifecycle, DeclarativeFreshness, &'static str, DeclarativeDisposition)`
  - `pub fn has_overlapping_tested_window(tested_windows: &BTreeSet<String>, definition_id: &str, start_iso: &str, end_iso: &str) -> bool`
  - `pub fn count_unique_alpha_attempts(attempts: &[AlphaAttemptRecord], external_ledger_trials: &BTreeMap<String, f64>, family_id: &str) -> usize`
  - `pub fn evaluate_alpha_rejections(...) -> Vec<String>`
- **Thin Adapters Retained in `alfars-lab::declarative_warehouse`**:
  - `corr_matrix_report(wh: &DeclarativeFactorWarehouse, role: Option<FactorRole>, status: &str) -> Result<Option<FactorCorrMatrixReport>, LabError>` — converts `wh.corr_matrix_with_meta(...)` into `alfars-lab::factor_corr::FactorCorrMatrixReport` without pulling `factor_corr` into `alfars-warehouse`.
  - `export_declarative_catalog(wh: &DeclarativeFactorWarehouse, format: &str, role: Option<FactorRole>, include_graveyard: bool) -> Result<String, LabError>` — queries `wh.list(...)` + `wh.summary()` and delegates rendering to `render_catalog_markdown` / `render_catalog_html` in `alfars-lab`.

### 1.5 `WarehouseMode` Isolation Truth Table (`declarative`)

| Method | `WarehouseMode::ResearchRw` (`new`) | `WarehouseMode::ProductionRo` (`open_readonly`) |
|---|---|---|
| `reserve`, `revise_policy`, `revise_policy_with_external_trials`, `commit_state_atomic` | Allowed (writes via L1 `write_bytes_atomic`, `0o600`, `sync_parent: true`) | **Fail-closed `Err(DeclarativeWarehouseError::ReadOnlyViolation)`** before acquiring state lock or touching disk |
| `reload`, `get`, `history`, `aliases`, `list`, `list_filtered`, `summary`, `corr_matrix_with_meta`, `load_state_snapshot` | Allowed (empty default if state file absent) | Allowed with **zero filesystem writes** (returns `Err(NotFound)` if state file disappears) |

### 1.6 Caller-First Audit (`declarative`)

| `pub` Symbol | Concrete Production Callers (`crate/file:line`) |
|---|---|
| `DeclarativeFactorWarehouse::{new, open_readonly, list_asset_classes, mode, is_read_only, config, reload}` | `crates/alfars-lab/src/{lib.rs:389,4082,4095, factor_board.rs:82,97,127,227,762}`, `crates/alfars-py/src/declarative_warehouse.rs:1685,1714,1741,1811,1817,1823,2065` |
| `reserve`, `get`, `history`, `aliases`, `list`, `list_filtered`, `summary`, `corr_matrix_with_meta` | `crates/alfars-lab/src/factor_board.rs`, `crates/alfars-py/src/{declarative_warehouse.rs:1873,1893,1907,1922,1932,1964,2016, ns/factor.rs:1475,1762,1808,1851,1963}` |
| `revise_policy_with_external_trials`, `revise_policy` | `crates/alfars-lab/src/declarative_warehouse.rs:2159,2228` (`run_declarative_revise_policy`), `crates/alfars-py/src/ns/factor.rs:1720` |
| `load_state_snapshot`, `reserve_in_state`, `commit_state_atomic`, `DeclarativeWarehouseState`, `AlphaAttemptRecord`, `PersistedCorrSnapshot` | `crates/alfars-lab/src/declarative_warehouse.rs:2409,2455,3041,3346,3363` (`run_declarative_test_batch`) |
| `compute_fdr_map`, `estimate_power_status`, `transition_lifecycle`, `has_overlapping_tested_window`, `count_unique_alpha_attempts`, `evaluate_alpha_rejections` | `crates/alfars-warehouse/src/declarative.rs` (`revise_policy_with_external_trials`) + `crates/alfars-lab/src/declarative_warehouse.rs` (`run_declarative_test_batch`) |
| `FactorRole`, `DeclarativeLifecycle`, `DeclarativeFreshness`, `DeclarativeOosVerdict`, `DeclarativePowerStatus`, `DeclarativeDisposition` | `crates/alfars-lab/src/{lib.rs:73, factor_board.rs:27}`, `crates/alfars-py/src/{declarative_warehouse.rs:26–31, factor_warehouse.rs:79, ns/factor.rs:1932–1934}` |
| `DeclarativeWarehouseConfig`, `DeclarativeCandidateInput`, `DeclarativeReservation`, `DeclarativeAliasRecord`, `DeclarativeFamilyPolicy`, `DeclarativeFactorRecord`, `DeclarativeFactorPage`, `DeclarativeFactorHistory`, `DeclarativeFactorBatchReport` | `crates/alfars-lab/src/lib.rs:73–79,4079`, `crates/alfars-py/src/{declarative_warehouse.rs:26–32,175,572,1143,1235,1307, lab.rs:1811,1884, ns/factor.rs:1427,1624}` |
| `IcDecayHorizonStats`, `YearlyIcStats`, `QuantileBucketStats`, `QuantileProfilePayload`, `NearestPeerEntry`, `DistributionSummaryPayload`, `DeclarativeWarehouseSummary`, `PersistedCorrMatrixView` | `crates/alfars-lab/src/declarative_warehouse.rs:47–50`, `crates/alfars-py/src/declarative_warehouse.rs:30–32` |
| `DeclarativeWarehouseError` | `crates/alfars-lab/src/declarative_warehouse.rs`, `crates/alfars-py/src/declarative_warehouse.rs:44,51` |

---

## 2. Policy-Quarantined `legacy/` (Temporary Deletion-Bound Specification)

`crates/alfars-warehouse/src/legacy.rs` exposes exactly **two** quarantined subtrees:
- `alfars_warehouse::legacy::execution_storage`
- `alfars_warehouse::legacy::w2_diag`

### Quarantine Governance Rules (`tools/policy.toml`)

1. **Strict Allowlist (`["alfars-lab"]` Only)**:
   ```toml
   [architecture.legacy_quarantine]
   "alfars_warehouse::legacy::execution_storage" = ["alfars-lab"]
   "alfars_warehouse::legacy::w2_diag" = ["alfars-lab"]
   ```
   Neither L4 `alfars-py`, sibling L3 `alfars-distributed`, nor `alfars-mine` may import `alfars_warehouse::legacy::*` (enabled by keeping the 5 measurement enums in clean core `types` and relocating `FactorWarehouseCoordinatorAuthority` to `alfars-distributed`).
2. **One-Way Dependency Rule**: Zero core modules may reference `crate::legacy::*`; `lib.rs` MUST NOT re-export any symbol from `crate::legacy::*`.
3. **Zero Inherent Core Impls in `legacy/`**: Enforced mechanically by `tools/policy.toml [architecture.legacy_forbid_inherent_impls]."crates/alfars-warehouse/src/legacy"` (§2.3). All legacy behaviors on core structs MUST be exposed through explicit extension traits.

---

### 2.1 `legacy::execution_storage` (`allowlist = ["alfars-lab"]`)

Isolates the CR-183a bounded-memory `execution_*` Parquet artifact and checkpoint stack (`storage.rs:13300–15524` + `factor_warehouse_checkpoint.rs:1264–1749` + Windows execution helpers from `factor_warehouse_windows.rs`).

#### Public Trait & Plan Contract

```rust
/// Sealed bounded-memory admission token for CR-183a execution artifacts.
pub struct WarehouseExecutionArtifactPlan<'a> { /* private fields */ }

impl WarehouseExecutionArtifactPlan<'_> {
    pub fn encoder_grant(&self) -> usize;
    pub fn publication_grant(&self) -> usize;
    pub fn retained_allocation_bytes(&self) -> usize;
}

/// Extension trait isolating CR-183a bounded-memory execution storage operations
/// off core `FactorWarehouseStore` (zero inherent `impl FactorWarehouseStore` in `legacy/`).
pub trait LegacyExecutionStorageExt {
    fn plan_execution_artifact<'a>(
        &'a self,
        context: &'a ArtifactWriteContext,
        source_fingerprint: &'a str,
        additional_bytes: usize,
    ) -> Result<WarehouseExecutionArtifactPlan<'a>, PersistenceError>;

    #[allow(
        clippy::ptr_arg,
        reason = "CR-183a bounded-memory admission verifies Vec::capacity() against plan.encoded_capacity"
    )]
    fn put_execution_artifact(
        &self,
        plan: WarehouseExecutionArtifactPlan<'_>,
        encoder: &dyn CanonicalArtifactEncoder,
        encoded: &Vec<u8>,
    ) -> Result<PreparedArtifact, PersistenceError>;

    fn execution_checkpoint_lease(
        &self,
        key: &WarehouseForeignId,
        additional_bytes: usize,
    ) -> Result<WarehouseCheckpointLease, PersistenceError>;

    fn execution_checkpoint(
        &self,
        key: &WarehouseForeignId,
        additional_bytes: usize,
    ) -> Result<Option<WarehouseCheckpoint>, PersistenceError>;

    fn save_execution_checkpoint(
        &self,
        key: &WarehouseForeignId,
        expected_previous: Option<&str>,
        state: &PreparedArtifact,
        artifacts: &[PreparedArtifact],
        additional_bytes: usize,
    ) -> Result<WarehouseCheckpoint, PersistenceError>;

    fn open_execution_checkpoint_artifact(
        &self,
        checkpoint: &WarehouseCheckpoint,
        id: &WarehouseArtifactId,
        additional_bytes: usize,
    ) -> Result<WarehouseArtifactReader, PersistenceError>;
}

impl LegacyExecutionStorageExt for FactorWarehouseStore { /* ... */ }

/// Extension trait isolating CR-183a heap-accounting queries off core warehouse handles
/// (obeys `legacy_forbid_inherent_impls` with zero inherent impls in `legacy/`).
pub trait LegacyExecutionAllocationExt {
    fn retained_allocation_bytes(&self) -> Result<usize, PersistenceError>;
}

impl LegacyExecutionAllocationExt for PreparedArtifact { /* ... */ }
impl LegacyExecutionAllocationExt for WarehouseCheckpoint { /* ... */ }
impl LegacyExecutionAllocationExt for WarehouseCheckpointLease { /* ... */ }
impl LegacyExecutionAllocationExt for WarehouseArtifactReader { /* ... */ }
```

#### Mandatory Stage 1b Defect Fixes Inside `legacy::execution_storage`

1. **Defect #1 — Fail-Closed `ProductionRo` Guard on Execution Checkpoints**:
   - `plan_execution_artifact`, `put_execution_artifact`, `execution_checkpoint_lease`, and `save_execution_checkpoint` MUST invoke `self.require_writable(...)` as their **first statement** across **ALL targets** (`#[cfg(any(target_os = "linux", windows))]` AND `#[cfg(not(any(target_os = "linux", windows)))]`), failing closed with `PersistenceError::ReadOnlyViolation` before checking `additional_bytes`, verifying initialization, or touching locks.
   - `execution_checkpoint` and `open_execution_checkpoint_artifact` remain allowed on `ProductionRo` with **zero writes** and zero ancestor `fsync_fd` mutation calls when `self.mode().is_read_only()`.
2. **Defect #2 — Strict `O_RDONLY` Lock Verification in `execution_verify_initialized`**:
   - Replaces `execution_native_open_lock(&path, false)` (`O_RDWR`) + `file.sync_all()` (`storage.rs:15458–15466`) with `fs_adapter::open_lock_nofollow(&locks_dir, name, false, false)` opening strictly `UnixOpenFlags::RDONLY | UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC`, verifying `stat.is_file && !stat.is_symlink && stat.nlink == 1`, and performing **zero `sync_all()`** on read-only verification paths.
3. **Defects #6, #7 & #8 Alignment**:
   - `execution_verify_initialized` delegates local-FS validation to unified L1 `alfars_persistence::fs::unix::validate_local_filesystem` (19-entry superset table).
   - `with_execution_writer_lock` acquires the shared `Weak`-pruned `LOCAL_WRITER_MUTEXES` entry via `fs_adapter` before OS locking, and opens lock descriptors strictly with `O_NOFOLLOW`.
   - Execution head replacement and immutable artifact promotion delegate to unified `fs_adapter::write_atomic_head_file` and `renameat_noreplace` promotion.

#### Caller-First Audit (`legacy::execution_storage`)

| `pub` Symbol | Sole Concrete Production Caller (`crate/file:line`) |
|---|---|
| `WarehouseExecutionArtifactPlan<'a>` (`encoder_grant`, `publication_grant`, `retained_allocation_bytes`) | `crates/alfars-lab/src/controlled_opt_full_period.rs:79,84,86,826` |
| `LegacyExecutionStorageExt` (`plan_execution_artifact`, `put_execution_artifact`, `execution_checkpoint_lease`, `execution_checkpoint`, `save_execution_checkpoint`, `open_execution_checkpoint_artifact`) | `crates/alfars-lab/src/controlled_opt_full_period.rs:137,806,827,838` |
| `LegacyExecutionAllocationExt::retained_allocation_bytes` | `crates/alfars-lab/src/controlled_opt_full_period.rs:142,370,387,809,850` |

---

### 2.2 `legacy::w2_diag` (`allowlist = ["alfars-lab"]`)

Dissolves the `{diag ↔ diag_streamed}` SCC (`#[path = "diag_streamed.rs"]` + `pub use streamed::*`) into a single cohesive quarantined module tree under `crates/alfars-warehouse/src/legacy/w2_diag.rs` (zero `#[path]`, zero `pub use *`, zero `sha2` → L0a `Sha256Sink`).

- **Confined Legacy & L1 Data Dependencies (`0` Uses in Core)**:
  - `alfars_expr::legacy::factor_warehouse::{FactorCandidate, FactorReleaseInput}`
  - `alfars_diag::legacy::factor_evidence::*`
  - Clean core `alfars_data::PanelWire` (zero `alfars_data::legacy::research`!)

#### Double Legacy Exit #2 — 100% Crate-Wide Exit of `alfars_data::legacy::research` (Stage 1a)

Replaces `W2FactorValueView::stable_input_version(&self) -> &alfars_data::legacy::research::StablePanelVersion` (`diag_streamed.rs:302`, sole impl `crates/alfars-lab/src/records.rs:3305`) with two minimal, legacy-research-free methods:

```rust
pub trait W2FactorValueView: Serialize {
    fn stable_release_id(&self) -> Option<&str>;
    fn deterministic_fingerprint(&self) -> &str;
    /// Exact calendar equality check replacing `self.stable_input_version().calendar == label.source_input_version.calendar`.
    fn matches_label_calendar(&self, label: &FactorLabelEvidence) -> bool;
    /// Canonical calendar content fingerprint replacing `&self.stable_input_version().calendar.content_fingerprint`.
    fn calendar_content_fingerprint(&self) -> &str;
    fn lag_sessions(&self) -> u8;
    fn panel_wire(&self) -> &alfars_data::PanelWire;
    fn mask_fingerprint(&self) -> Option<String>;
    fn date_count(&self) -> usize;
    fn instrument_count(&self) -> usize;
    fn value_cell_count(&self) -> usize;
}
```

- **Sole External Implementation Update (`crates/alfars-lab/src/records.rs:3298–3326`)**:
  - `FactorValueRecord::matches_label_calendar` compares `self.stable_input_version().calendar == label.source_input_version.calendar` (bit-for-bit identical equality over all 7 `StableCalendarVersion` fields).
  - `FactorValueRecord::calendar_content_fingerprint` returns `&self.stable_input_version().calendar.content_fingerprint`.
- **Unit-Test Decoupling (`diag.rs:9448`)**:
  - Narrow internal helper `align_similarity_cells` from `&FactorLabelEvidence` to `&LabelPanel` (already in `alfars_diag::legacy::factor_evidence`), allowing `factor_warehouse_similarity_common_cell_different_outer_axes` to build `LabelPanel` directly with zero `alfars_data::legacy::research` imports.
- **Policy Update**: Remove `"alfars-warehouse"` from `tools/policy.toml [architecture.legacy_quarantine]."alfars_data::legacy::research"` (`9 → 8` workspace crates).

#### Stage 2 Vertical Absorption — W3 Decision/Family Replay & Alias Pagination

Moves `~430` production LOC out of `crates/alfars-lab/src/factor_warehouse.rs:1110–1450, 6239–6300` into `alfars_warehouse::legacy::w2_diag` and replaces the `alfars-lab` originals with thin error-mapping delegations (`Replace-Don't-Append`):

```rust
#[derive(Debug, Clone)]
pub struct ReplayedW3DecisionHistory {
    pub factor_events: Vec<alfars_audit::FactorDecisionEvent>,
    pub family_events: Vec<alfars_audit::FamilyDecisionEvent>,
    pub candidate_aliases: Vec<(u64, alfars_expr::legacy::factor_warehouse::FactorCandidate)>,
}

#[derive(Debug, Clone)]
pub struct ReplayedW3FamilyContext {
    pub family: FactorFamily,
    pub family_alias: FactorFamilyAlias,
    pub policy: FactorFamilyPolicy,
    pub attempts: Vec<HypothesisAttempt>,
    pub links: Vec<CohortAttemptLink>,
    pub out_of_sample_entries: Vec<OutOfSampleLedgerEntry>,
}

pub fn replay_w3_decision_history(
    store: &FactorWarehouseStore,
    family_id: &HypothesisFamilyId,
) -> Result<ReplayedW3DecisionHistory, PersistenceError>;

pub fn replay_w3_family_context(
    store: &FactorWarehouseStore,
    history: &ReplayedW3DecisionHistory,
    family_id: &HypothesisFamilyId,
) -> Result<Option<ReplayedW3FamilyContext>, PersistenceError>;

pub fn factor_warehouse_aliases(
    store: &FactorWarehouseStore,
    release_id: &alfars_contracts::domain_ids::expr::FactorReleaseId,
    after_candidate_id: Option<&alfars_contracts::domain_ids::expr::FactorCandidateId>,
    limit: usize,
) -> Result<Vec<alfars_expr::legacy::factor_warehouse::FactorCandidate>, PersistenceError>;
```

- **Error Contract**: Maps `AuditError`, `DiagError`, canonical decode/join failures, and ambiguity checks to `PersistenceError::Integrity(...)`, and out-of-bounds `limit` or `try_reserve_exact` failures to `PersistenceError::LimitExceeded(...)`. `alfars-lab` wraps these into `LabError` via a 3-line mapping helper.

#### Caller-First Audit (`legacy::w2_diag`)

All retained CR-074 W2 types and functions (excluding the pruned `freeze_factor_cohort`, `4` orphaned `#[cfg(test)] pub fn`, `4` unused L0b diag ID re-exports, and `5` measurement enums promoted to clean core `types`) are imported exclusively by `alfars-lab`:

| Symbol Group | Concrete Production Callers (`crate/file:line`) |
|---|---|
| `FactorEffectCaliber`, `FactorFamily`, `FactorFamilyAlias`, `FactorFamilyPolicy`, `ObservationDateImage`, `HoldoutInference`, `HypothesisAttempt`, `ExactDuplicateBasis`, `W2AliasRepresentative`, `W2ExactAliasDeclaration`, `W2HoldoutCompletion`, `HoldoutAttemptInput`, `HoldoutAttemptOutput`, `FactorCohort`, `CohortAttemptLink`, `CohortTestInput`, `CohortTestOutput`, `AdjustedHypothesis`, `PowerEvidence`, `MultipleTestingSnapshot`, `OutOfSampleLedgerEntry`, `PolicyRevisionTestInput`, `PolicyRevisionTestOutput` | `crates/alfars-lab/src/{factor_warehouse.rs:66–86, factor_research.rs:12,981–983,1992–2428, factor_onboarding.rs:21,2486, local_mine.rs:408}` |
| `SimilarityMethod`, `SimilarityNotEvaluatedReason`, `SimilarityResult`, `SimilarityPair`, `SimilaritySnapshot`, `SimilarityValuePanel`, `W2SelectedSimilarityCandidate`, `PeerSimilarityInput`, `SimilarityInput`, `SimilarityMeasurementSet`, `SimilarityMeasurementOutput`, `correlation_result`, `measure_factor_similarity` | `crates/alfars-lab/src/{factor_warehouse.rs:73–86,115, factor_research.rs:1397, strat_library.rs:16,131}` |
| `W2EvidenceArtifactRef`, `W2StatisticalRunTrigger`, `W2StatisticalRunRecord`, `W2ResourceTrigger`, `W2StatisticalStage`, `W2StageAllocation`, `W2CandidateResourceBound`, `W2FormationIncompleteBound`, `W2PeerResourceBound`, `W2LedgerResourceBound`, `W2EncodingResourceBound`, `W2StatisticalResourcePlan`, `W2StreamedAllocationBound`, `W2ResourceExecution`, `W2StageReceipt`, `W2CompletedStageEvidence`, `W2StageSkipReason`, `W2StageSkipEvidence`, `W2StageOutcomeEvidence`, `W2PotentialCandidateResourceInput`, `W2CohortResourcePlanInput`, `W2PolicyResourcePlanInput`, `W2OwnerEncodingInput`, `W2StatisticalRunInput`, `W2PreparedOwnerEncoding` | `crates/alfars-lab/src/{factor_warehouse.rs:75–86,2007–6507, factor_warehouse_streamed.rs:3,14,1031,1458, factor_research.rs:2341–2428}` |
| `stage_actual_fingerprint`, `derive_holdout_attempt`, `replay_holdout_from_committed_bound`, `test_factor_cohort`, `test_factor_policy_revision`, `plan_w2_cohort_resources`, `plan_w2_policy_resources`, `prepare_next_w2_owner_encoding`, `prepare_final_w2_statistical_run` | `crates/alfars-lab/src/factor_warehouse.rs:82–86` |
| Streamed W2 surface (`W2CompactCandidate`, `W2CompactPeer`, `W2CompactCompletion`, `W2CompactSelected`, `compact_w2_candidate`, `W2FactorValueView`, `W2BacktestDeclarationView`, `W2FormationIncompleteInput`, `compact_w2_formation_incomplete`, `W2ReplayedIncomplete`, `replay_w2_incomplete_owner`, `replay_streamed_incomplete_holdout`, `compact_w2_peer`, `W2StreamedCohortResourcePlanInput`, `w2_prior_ledger_live_bytes`, `plan_streamed_w2_cohort_resources`, `derive_streamed_holdout_attempt`, `test_streamed_factor_cohort`, `W2PhaseOneLoader`, `replay_streamed_holdout_from_committed_bound`, `StreamedSimilarityInput`, `measure_streamed_factor_similarity`) | `crates/alfars-lab/src/{records.rs:3298,3328, factor_warehouse_streamed.rs:3,929,963,1370,2165, factor_warehouse_nonevaluable.rs, factor_onboarding.rs:1932}` |
| Stage 2 Absorbed W3 Replay & Alias Pagination (`ReplayedW3DecisionHistory`, `ReplayedW3FamilyContext`, `replay_w3_decision_history`, `replay_w3_family_context`, `factor_warehouse_aliases`) | `crates/alfars-lab/src/{factor_research.rs:1470,2028–2404, factor_onboarding.rs:1879–1881,2493–2494, factor_warehouse.rs:5249,5476,5672,6220,6348, factor_warehouse_streamed.rs:2130,2320}` |

---

### 2.3 Complete `legacy_forbid_inherent_impls` Core Nominal Type Lock List

Locked in `tools/policy.toml [architecture.legacy_forbid_inherent_impls]` so `tools/check_policy.py` mechanically forbids any inherent `impl <CoreType>` block inside `crates/alfars-warehouse/src/legacy/` (`51` core types locked in Stage 1a; `29` Stage-2 `declarative` + `BytesArtifactEncoder` core types appended in Stage 2 = `80` total):

```toml
"crates/alfars-warehouse/src/legacy" = [
    # Stage 1a core nominal types (51):
    "ArtifactWriteContext",
    "AttemptNonEvaluationReason",
    "AttemptPValue",
    "BlobRetentionPolicy",
    "FactorValueManifest",
    "FactorWarehouseConfig",
    "FactorWarehouseStore",
    "FactorWarehouseView",
    "FalseDiscoveryRateMethod",
    "FamilyQueryIndexCursor",
    "FamilyQueryIndexEntry",
    "FamilyQueryIndexKind",
    "FamilyQueryIndexNode",
    "FamilyQueryIndexPage",
    "FamilyQueryIndexValue",
    "MultipleTestingTrigger",
    "NamespaceHeadRecord",
    "OutOfSampleVerdict",
    "PerformanceSnapshot",
    "PowerNotEvaluatedReason",
    "PowerStatus",
    "PreparedArtifact",
    "PreparedFamilyProjectionDelta",
    "PreparedWarehouseBatch",
    "ResearchBlobPin",
    "StablePanelVersion",
    "WarehouseArtifactChunk",
    "WarehouseArtifactManifest",
    "WarehouseArtifactReader",
    "WarehouseAuthorityLease",
    "WarehouseBatch",
    "WarehouseBatchCommit",
    "WarehouseBatchDraft",
    "WarehouseBatchTrigger",
    "WarehouseBlobSweepOutcome",
    "WarehouseCheckpoint",
    "WarehouseCheckpointLease",
    "WarehouseCursor",
    "WarehouseDependencyEdge",
    "WarehouseEntityKind",
    "WarehouseOrphanAuditPage",
    "WarehouseOrphanAuditSession",
    "WarehouseOrphanBatchEntry",
    "WarehouseOrphanBatchState",
    "WarehouseOrphanObjectEntry",
    "WarehouseOrphanObjectKind",
    "WarehousePage",
    "WarehousePayloadRef",
    "WarehouseQuery",
    "WarehouseQueryRoots",
    "WarehouseRow",
    # Stage 2 core nominal types (+29 = 80 total):
    "AlphaAttemptRecord",
    "BytesArtifactEncoder",
    "DeclarativeAliasRecord",
    "DeclarativeCandidateInput",
    "DeclarativeDisposition",
    "DeclarativeFactorBatchReport",
    "DeclarativeFactorHistory",
    "DeclarativeFactorPage",
    "DeclarativeFactorRecord",
    "DeclarativeFactorWarehouse",
    "DeclarativeFamilyPolicy",
    "DeclarativeFreshness",
    "DeclarativeLifecycle",
    "DeclarativeOosVerdict",
    "DeclarativePowerStatus",
    "DeclarativeReservation",
    "DeclarativeWarehouseConfig",
    "DeclarativeWarehouseError",
    "DeclarativeWarehouseState",
    "DeclarativeWarehouseSummary",
    "DistributionSummaryPayload",
    "FactorRole",
    "IcDecayHorizonStats",
    "NearestPeerEntry",
    "PersistedCorrMatrixView",
    "PersistedCorrSnapshot",
    "QuantileBucketStats",
    "QuantileProfilePayload",
    "YearlyIcStats",
]
```

### 2.4 Retirement Criteria

Both `alfars_warehouse::legacy::execution_storage` and `alfars_warehouse::legacy::w2_diag` are strictly temporary deletion-bound quarantine zones scheduled for full deletion during the sibling L3 **`alfars-lab` decomposition ADR**:
1. **`legacy::execution_storage` retires** when `crates/alfars-lab/src/controlled_opt_full_period.rs` exits the CR-183a bounded-memory checkpoint path onto core `FactorWarehouseStore` / L1 `BlobStore` / L1 `CheckpointStore`.
2. **`legacy::w2_diag` retires** when `alfars-lab`'s CR-074 W2/W3 family workflow migrates onto core `alfars_warehouse::declarative` + L3 Depth-0 `alfars_audit::factor_decision` + clean L2 `alfars-diag` / `alfars-expr`. Deleting `legacy::w2_diag` simultaneously removes `alfars-data` from `crates/alfars-warehouse/Cargo.toml` (`13 → 12` prod deps) and removes `"alfars-warehouse"` from `alfars_expr::legacy::factor_warehouse` and `alfars_diag::legacy::factor_evidence`, making `alfars-warehouse` **100% legacy-free**.

---

## 3. Future Extensions (Do Not Implement Yet)

The following items are explicitly deferred beyond ADR-018 and MUST NOT be implemented or added as zero-caller `pub` APIs during Stages 1a–3:

1. **`trial_ledger.rs` Relocation (`crates/alfars-lab/src/trial_ledger.rs`)**:
   - Currently imports L2 `alfars_risk::effective_rank_eigen` for Bailey-López de Prado effective independent trial count ($N_{\mathrm{eff}}$). Moving it into `alfars-warehouse` now would pull L2 `alfars-risk` into Depth-1 `alfars-warehouse`. Deferred until `alfars-lab` decomposition splits passive trial-ledger persistence from active $N_{\mathrm{eff}}$ computation.
2. **CR-082 `StratRecord` / Strategy-Library Catalog Storage (`crates/alfars-lab/src/{strat_library.rs, strat_catalog_source.rs}`)**:
   - Passive strategy-artifact catalog indexing (mirroring `DeclarativeFactorWarehouse` for alpha-strategy bundles) will be designed only once `alfars-strat::legacy::factor_warehouse` and `alfars-lab`'s strategy research pipeline are decomposed.
3. **Retirement of `alfars_expr::legacy::{factor_warehouse, registry}` & `alfars_strat::legacy::factor_warehouse`**:
   - Tracked to the subsequent L3 `alfars-lab` & `alfars-mine` decomposition ADRs; `alfars-warehouse` must neither expand its usage of these legacy modules nor introduce new bridging DTOs ahead of those milestones.
