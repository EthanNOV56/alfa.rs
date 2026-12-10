# `alfars-strat::legacy` Quarantine Specification

> Layer: **L2 Quarantine (`alfars-strat::legacy::factor_warehouse`)** · Architecture: [alfars-strat.md](../../../architecture/modules/l2/alfars-strat.md) · Governing ADR: [ADR-011](../../../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md)

This temporary, deletion-bound specification defines the policy-guarded quarantine boundary for CR-082 strategy-warehouse governance DTOs and compatibility adapters inside `alfars-strat` that retain active external callers (`alfars_strat::legacy::factor_warehouse`), its mechanical CI gates in `tools/policy.toml`, its zero-`alfars-data` decoupling seam (`StratLabelEvidenceView<'a>`), the L0b direct-cut migration table for `signal.rs`, and the concrete retirement exit criteria.

---

## 1. Structural Isolation Invariants

1. **Strictly One-Way Dependency (`legacy → core`, Zero `core → legacy`)**:
   - `crates/alfars-strat/src/legacy/factor_warehouse.rs` may import from core `alfars-strat` modules (`error`, `lgbm::{params, booster}`).
   - **Zero** modules in core `alfars-strat` (`error`, `schedule`, `preprocess`, `synthesis`, `linear`, `online`, `lgbm`) may import `crate::legacy::*` (**0** entries in `tools/policy.toml [architecture.legacy_internal_seams]`).
2. **Zero Crate-Root Re-Exports**:
   - `crates/alfars-strat/src/lib.rs` MUST NOT `pub use` any symbol from `legacy::factor_warehouse`. All allowlisted external callers import explicitly via `alfars_strat::legacy::factor_warehouse::*`.
3. **Zero Inherent Core `impl` Blocks**:
   - `legacy/` MUST NEVER define inherent `impl <CoreType>` blocks for any protected core type (`StratError`, `StratStage`, `FactorPanelView`, `PreviewMethod`, `MissingPolicy`, `LinearWfConfig`, `PrefixGrams`, `OnlineExpertConfig`, `LgbmTrainingDecl`, `ResearchLgbmParams`, `FittedLgbmPredictor`), enforced mechanically by `tools/policy.toml [architecture.legacy_forbid_inherent_impls]`.
4. **Zero L1 Dependencies (`alfars-data`, `alfars-persistence`), Zero `ndarray`, Zero Direct `sha2`**:
   - Quarantined CR-082 carriers and adapters MUST NOT import `alfars-data` (`StablePanelVersion`, `FactorLabelEvidence`, `LabelMissingReason`, `PanelWire`), `alfars-persistence`, `ndarray`, or `sha2`.
   - All SHA-256 fingerprinting delegates exclusively to L0a `alfars_core::codec::canonical_json::Sha256Sink` + `alfars_core::ids::Sha256Hex`.
5. **Mandatory Core Delegation & Monotonic Shrinkage**:
   - `train_native_lightgbm_series` delegates training to core `crate::lgbm::booster::fit_native_lightgbm`.
   - `predict_lgbm_window` delegates scoring to core `crate::lgbm::booster::predict_booster_bytes`.
   - `synthesize_owner_builtin` delegates cross-sectional ranking to `alfars_expr::kernels::cs::standardize_row_in_place` (zero hand-rolled ranker or `ndarray`).
   - No new features may be added to `legacy::factor_warehouse`; zero-caller legacy symbols are deleted directly rather than quarantined.

---

## 2. Mechanical Policy Gates (`tools/policy.toml`)

Enforced mechanically by `tools/check_policy.py` on every `make check` (allowlist verified against actual workspace callers):

```toml
[architecture.legacy_quarantine]
"alfars_strat::legacy::factor_warehouse" = [
    "alfars",
    "alfars-diag",
    "alfars-lab",
    "alfars-py",
]

[architecture.legacy_forbid_inherent_impls]
"crates/alfars-strat/src/legacy" = [
    "FactorPanelView",
    "FittedLgbmPredictor",
    "LgbmTrainingDecl",
    "LinearWfConfig",
    "MissingPolicy",
    "OnlineExpertConfig",
    "PrefixGrams",
    "PreviewMethod",
    "ResearchLgbmParams",
    "StratError",
    "StratStage",
]

[unsafe_audit]
# Replaces crates/alfars-strat/src/model/gbdt_blocks.rs with crates/alfars-strat/src/lgbm/ffi.rs
allowed_files = [
    # ... existing workspace entries ...
    "crates/alfars-strat/src/lgbm/ffi.rs",
]
```

> **Note on Dependency Isolation**: Removing `alfars-data`, `alfars-persistence`, `ndarray`, and `sha2` from `crates/alfars-strat/Cargo.toml` is locked permanently in `tools/policy.toml` layer/forbidden-dependency rules.

---

## 3. Decoupled `StratCommonLabel` & `StratLabelEvidenceView<'a>` Contract

In the baseline codebase, `StratCommonLabel` was the **sole** CR-082 carrier importing L1 `alfars-data::legacy::research::{StablePanelVersion, FactorLabelEvidence, LabelMissingReason}` (`factor_warehouse.rs:475,486,562`). ADR-011 severs that L1 dependency via two clean changes:

### 3.1 Pure Borrowed View (`StratLabelEvidenceView<'a>`)

```rust
/// Zero-copy, L1-independent borrowed view of one strict factor label owner passed to `StratCommonLabel::derive`.
#[derive(Debug, Clone, Copy)]
pub struct StratLabelEvidenceView<'a> {
    /// Canonical lowercase 64-char SHA-256 fingerprint of the underlying `StablePanelVersion`.
    pub panel_version_fingerprint: &'a str,
    pub dates: &'a [TradingDate],
    pub instruments: &'a [InstrumentId],
    pub values: &'a [Option<f64>],
    /// Canonical `serde` variant name of `LabelMissingReason` (e.g., `"OutsideParticipation"`,
    /// `"CloseMissing"`, `"ReturnSessionUnavailable"`) or `None` when value is present.
    pub missing_reason_tags: &'a [Option<&'a str>],
}
```

> **Bit-Exact Missing-Reason Fingerprint Preservation**: In `serde_json`, unit enum variants of `alfars_data::legacy::research::LabelMissingReason` serialize identically to their `&str` variant names (`Option<&str>` → JSON string or `null`). Passing `missing_reason_tags: &[Option<&str>]` therefore computes the **bit-exact** same `ordered_source_reason_fingerprint` with zero `alfars-data` imports.

### 3.2 Decoupled `StratCommonLabel`

```rust
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub enum StratCommonLabelMissingReason {
    BindingIntersection {
        missing_binding_ordinals: Vec<u32>,
        ordered_source_reason_fingerprint: String,
    },
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratCommonLabel {
    pub format_version: u16,
    pub ordered_binding_fingerprints: Vec<String>,
    /// Replaces baseline `label_panel_version: StablePanelVersion` with its canonical 64-char SHA-256 fingerprint.
    pub label_panel_version_fingerprint: String,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub values: Vec<Option<f64>>,
    pub missing: Vec<Option<StratCommonLabelMissingReason>>,
    pub deterministic_fingerprint: String,
}

impl StratCommonLabel {
    pub fn derive(
        ordered_binding_fingerprints: Vec<String>,
        labels: &[StratLabelEvidenceView<'_>],
    ) -> Result<Self, StratError>;

    pub fn validate(&self) -> Result<(), StratError>;
}
```

#### L3 & L2 Caller Adaptation Contract
- **`alfars-lab/src/strat_run.rs:549-555`**: Validates each `FactorLabelEvidence` (`label.validate()`), projects `panel_version_fingerprint: &label.source_input_version.fingerprint` and `missing_reason_tags` (mapping each `LabelMissingReason` variant to its exact `&'static str` serde variant name), and passes `&views` to `StratCommonLabel::derive`.
- **`alfars-diag/src/strat.rs:82,204,222-234`** (production) & **`alfars-diag/src/strat.rs:347-375`** (unit test): Production `StratBenchmarkScore::derive` and `DiagEngine::strat_benchmark_compare` only read `dates`, `instruments`, `values`, `deterministic_fingerprint`, and `validate()` (zero `StablePanelVersion` access!); unit test fixture updates `label_panel_version` → `label_panel_version_fingerprint: "d".repeat(64)`.

---

## 4. Quarantined `legacy::factor_warehouse` Inventory (Caller-Backed)

Every retained `pub` symbol in `alfars_strat::legacy::factor_warehouse` has verified active external callers across the 4 allowlisted crates:

### 4.1 Constants, Model & Weight Identity Carriers

| Symbol | Role | Concrete Production Callers |
|---|---|---|
| `STRAT_FORMAT_VERSION: u16` (`1`) | CR-082 record wire format version | `alfars-strat/src/legacy/factor_warehouse.rs`, `alfars-lab/src/strat_run.rs:556,867,1055` |
| `NATIVE_LGBM_MODEL_ID: &str` (`"lightgbm-native-c-api"`) & `native_lightgbm_model_id() -> ModelId` | Canonical CR-082 LightGBM model ID | `alfars-lab/src/strat_run.rs:708`, `alfars-lab/src/real_opt_fixture_tests.rs:314`, `alfars-py/src/strat.rs:232` |
| `ModelId` | Newtype model identifier (`new`, `as_str`) | `alfars-lab/src/strat_run.rs:708,923,1488`, `alfars-py/src/strat.rs:73,232` |
| `ModelVersion`, `ModelSnapshot`, `ModelHyperparams`, `ModelParams` | CR-082 per-window model provenance DTOs | `alfars-lab/src/strat_run.rs:12-13,751-779,964-992` |
| `WeightVersion`, `WeightAdjustmentRecord`, `AdjustmentTrigger`, `BuiltinPayload` | CR-082 weight version & adjustment lineage DTOs | `alfars-lab/src/strat_run.rs:43-47,651-679,1080-1108,1507` |
| `SynthesisParamVersionId` | Deterministic parameter-version identifier | `alfars-strat/src/legacy/factor_warehouse.rs` (`WeightVersion::param_version`), `alfars-lab/src/strat_run.rs` |
| `MissingAction`, `MissingHandling` | Declarative missing-value disposition DTOs (`Carry`, `Flat`, `Error`) | `alfars-lab/src/records.rs:30,1664,1713-1717`, `alfars-lab/src/scheduler.rs:1275` |
| `BuiltinMethod` (**slimmed to 4 variants**: `EqualWeight`, `RankAverage`, `ICWeighted { lookback_days }`, `InverseVolatility { lookback_days, min_observations, volatility_floor }`) | Declarative CR-082 builtin synthesis enum | `alfars-lab/src/strat_preview.rs:13,72-77`, `alfars-lab/src/strat_run.rs:12,652-704,899-915,1081-1108`, `alfars-lab/src/scheduler.rs:8316`, `alfars-py/src/strat.rs:64-72,151-177` |
| `SynthesisMethod` (`Builtin(BuiltinMethod)`, `Model(ModelId)`) | Top-level CR-082 synthesis method union | `alfars-lab/src/{config.rs:7,47,54, records.rs:30,1661, scheduler.rs:57,1269, strat_run.rs:16,696-708,899-923,1488}`, `alfars-py/src/strat.rs:62-74,151-232` |
| `LegacyStratContract` (renamed from `StratContract`, keeping only `new`, `fingerprint`, `mapping`, `sampling`, `missing`, `synthesis`) | Declarative fingerprint freeze carrier | `alfars-lab/src/scheduler.rs:57,1275` |

### 4.2 CR-082 Request, Snapshot, Resource, Artifact & Record Carriers

| Symbol | Role | Concrete Production Callers |
|---|---|---|
| `StratRunRequest` (`validate_submission`, `validate`) | CR-082 synthesis run submission DTO | `alfars-lab/src/strat_run.rs:15,236,257,293,581`, `alfars-lab/src/real_opt_fixture_tests.rs:312`, `alfars-py/src/strat.rs:23,275` |
| `StratBenchmarkDecl` (`validate`) | CR-082 benchmark comparison declaration | `alfars-diag/src/strat.rs:9,209`, `alfars-lab/src/real_opt_fixture_tests.rs:331`, `alfars-py/src/strat.rs:253` |
| `StratFactorInput` & `OwnerFactorPanel` | Replayed factor input provenance + panel payload | `alfars-lab/src/factor_warehouse.rs:7123-7124,7210,7233`, `alfars-lab/src/strat_run.rs:13,38,424,559` |
| `StratInputSnapshot` (`seal`, `validate`) | Immutable input snapshot for replay & diag | `alfars-diag/src/strat.rs:9,203`, `alfars-lab/src/strat_run.rs:14,36,57,555,893,1046,1314` |
| `StratCommonLabel`, `StratCommonLabelMissingReason`, `StratLabelEvidenceView<'a>` | Decoupled common label intersection owner | `alfars-diag/src/strat.rs:9,82,204`, `alfars-lab/src/strat_run.rs:13,554,591` |
| `StratResourcePlan`, `StratResourceDimensions`, `StratStageAllocation` | CR-082 per-stage memory budget plan | `alfars-lab/src/strat_run.rs:15,237-241,294,1424-1425` |
| `StratTrainingLayout`, `StratTrainingBatch` (`validate`) | Contiguous factor-date-instrument training batch | `alfars-lab/src/strat_run.rs:15-16,60,295,306,312,1417` |
| `StratPreparation` | Prepared run summary returned by `prepare_strat` | `alfars-lab/src/strat_run.rs:14,582`, `alfars-py/src/strat.rs:319`, `alfars-py/src/ns/strat.rs:486` |
| `LgbmWindowArtifact`, `LgbmArtifactSeries` (`seal`, `validate`) | Multi-window serialized LightGBM artifact series | `alfars-lab/src/strat_run.rs:12,61,728,934,1461,1753,1762` |
| `StratOwnerSynthesisRecord`, `SynthesisVersionGovernance` | Per-run / per-window governance binding | `alfars-lab/src/strat_run.rs:14,642,779,992,1071,1504-1507` |
| `StratRecord` (`seal`, `validate`) | Immutable persisted CR-082 strategy run record | `alfars/src/lib.rs:44,52`, `alfars-lab/src/lib.rs:220,2352`, `alfars-lab/src/research_bundle.rs:21,94,138`, `alfars-lab/src/strat_run.rs:14,56,866,892,1044,1172,1188,1302`, `alfars-py/src/strat.rs:406` |

### 4.3 Pure Value-Returning CR-082 Adapters (Delegating Strictly to Core)

```rust
/// Train a CR-082 walk-forward `LgbmArtifactSeries` by delegating each window to
/// core `crate::lgbm::booster::fit_native_lightgbm` and enforcing `max_artifact_series_bytes`.
pub fn train_native_lightgbm_series(
    batch: &StratTrainingBatch,
    windows: &[(DateRange, DateRange, usize)],
) -> Result<LgbmArtifactSeries, StratError>;

/// Predict one `LgbmWindowArtifact` over an inference matrix by delegating to
/// core `crate::lgbm::booster::predict_booster_bytes` and verifying bit-exact parity
/// against stored artifact predictions (replaces `ModelRegistry` / `ModelPredictInput` lookup).
pub fn predict_lgbm_window(
    artifact: &LgbmWindowArtifact,
    inference_features: &[f64],
    feature_count: usize,
) -> Result<Vec<f64>, StratError>;

/// Synthesize a CR-082 builtin strategy (`EqualWeight`, `ICWeighted`, `InverseVolatility`)
/// from owner panels and common label, delegating cross-sectional ranking to
/// `alfars_expr::kernels::cs::standardize_row_in_place` and SHA-256 hashing to L0a `Sha256Sink`.
pub fn synthesize_owner_builtin(
    method: &BuiltinMethod,
    panels: &[OwnerFactorPanel],
    common_label: &StratCommonLabel,
    fit_window: DateRange,
    inference_window: DateRange,
    governance: StratOwnerSynthesisRecord,
) -> Result<(WeightVersion, SignalValues), StratError>;
```

- **Concrete Production Callers**:
  - `train_native_lightgbm_series`: `alfars-lab/src/strat_run.rs:16,728`
  - `predict_lgbm_window`: `alfars-lab/src/strat_run.rs:956` (replacing baseline `strat_models.lock()...predict(ModelPredictInput)`)
  - `synthesize_owner_builtin`: `alfars-lab/src/strat_run.rs:16,651,660,679,1080,1089,1108`

---

## 5. L0b Direct-Cut Migration Table (`signal.rs` → `alfars-contracts`)

In ADR-011 Stage 1a, `crates/alfars-strat/src/signal.rs` and the L0b re-exports in `crates/alfars-strat/src/contract.rs:14,16,46` and `lib.rs:22-25,47-49` are **deleted directly** (never quarantined). All downstream crates import the 10 signal contract symbols directly from L0b `alfars_contracts::alpha::signal` and the 2 strategy/risk domain IDs directly from L0b `alfars_contracts::domain_ids::strat_risk`:

| Deleted Re-Export on `alfars-strat` | Authoritative L0b Path | Downstream Callers Migrated in Stage 1a |
|---|---|---|
| `SignalValues` | `alfars_contracts::alpha::signal::SignalValues` | `alfars/benches/opt_solve.rs:11`, `alfars-diag/src/strat.rs:9`, `alfars-lab/src/{scheduler.rs:1089,1185,1193, strat_preview.rs:13, strat_run.rs:13, strat_library_research.rs:18, strat_lgbm_backtest.rs:319,344, strat_factor_benchmarks.rs:17, strat_full_period_real.rs:159}` |
| `InfoSet`, `Signal`, `SignalCtx`, `SignalError`, `SignalHealth` | `alfars_contracts::alpha::signal::{InfoSet, Signal, SignalCtx, SignalError, SignalHealth}` | `alfars/benches/opt_solve.rs:11,40-47,121,127`, `alfars-diag/src/lib.rs:725` (`SignalHealth`), `alfars-lab/src/scheduler.rs:1189-1200`, `alfars-strat/src/error.rs` (`From<SignalError>`) |
| `SignalArtifactRef` | `alfars_contracts::alpha::signal::SignalArtifactRef` | **0 external callers** (re-export shim deleted directly) |
| `SignalMapping`, `MappingShape`, `SignConvention` | `alfars_contracts::alpha::signal::{SignalMapping, MappingShape, SignConvention}` | `alfars-lab/src/{config.rs:7, records.rs:30, scheduler.rs:57,1126,7117, real_opt_fixture_tests.rs:326-329}`, `alfars-py/src/strat.rs:119-120,128-129,145` |
| `StratId`, `SamplingSemantics` | `alfars_contracts::domain_ids::strat_risk::{StratId, SamplingSemantics}` | `alfars-diag/src/lib.rs:467,1284` (`StratId`), `alfars-lab/src/{records.rs:30,1663,1709-1710, scheduler.rs:5691}` (`SamplingSemantics`) |

---

## 6. Direct-Deleted Dead Legacy Symbols (Excluded from Quarantine)

The following legacy items have **0 external production callers** and are deleted directly (NOT moved into `legacy::factor_warehouse`):
- **Stage 1a**: `stream.rs` (`FitAccumulator`, `L3Degradation`, `plan_l3_fit`, `StreamCombiner`), `model/linear.rs` (`LinearModel`), `online.rs` (`MwuConfig`, `MwuLoss`, `InitWeights`), `WeightLedger`, `SynthesisParamVersion`, 7 dead `BuiltinMethod` variants (`SignalWeighted`, `ICIRWeighted`, `FactorZooCompress`, `RidgeCombine`, `StateAware`, `FactorComfortZone`, `Mwu`), dead `StratContract` methods (`fit`, `combine`, `stream`, `resolve_missing`, `window_from_factors`, `panel_from_factors`), dead `synthesis.rs` `FactorValue` paths (`Shape`, `validate_factors`, `fit_synthesis`, `combine_factors`, `resolve_missing`), `assign_percentiles`, `StratError::{DegradedFit, ContractViolation}`.
- **Stage 1b**: `ModelContract`, `ModelRegistry`, `NativeLightgbmModel`, `ModelFitInput`, `ModelPredictInput`, `ModelInputSchema`, `ModelOutputSchema`, `ModelOutputKind`, `ResourceDecl`, `ModelStreaming`, `NATIVE_LGBM_REGISTRY_MEMORY_FLOOR_BYTES`, `StratError::{ModelRegistrationConflict, UnknownModel, WeightConflict}`.

---

## 7. Retirement Exit Criteria

`crates/alfars-strat/src/legacy/factor_warehouse.rs` can be deleted in full (removing the `[architecture.legacy_quarantine]` entry for `alfars-strat` from `tools/policy.toml`) once all four conditions are satisfied:

1. **L3 Warehouse Consolidation**: CR-082 strategy-warehouse record orchestration (`StratRunRequest`, `StratInputSnapshot`, `StratCommonLabel`, `StratRecord`, `LgbmArtifactSeries`) moves into L3 `alfars-warehouse` / `alfars-lab` (with pure cross-layer DTOs promoted to L0b `alfars-contracts` if shared with `alfars-diag`).
2. **Legacy Scheduler Retirement**: `alfars-lab/src/{config.rs, records.rs, scheduler.rs}` retires `LegacyStratRecord` and `LegacyStratContract` (removing `MissingAction`, `MissingHandling`, `SynthesisMethod`, `BuiltinMethod` callers).
3. **Python Surface Migration**: `alfars-py/src/strat.rs` (`PySynthesizeConfig`, `PyStratPreparation`, `PyStrat`) migrates off `alfars_strat::legacy::factor_warehouse::*` onto the consolidated L3 warehouse API.
4. **Zero Allowlist Callers**: `rg "alfars_strat::legacy::factor_warehouse" crates/` returns zero matches across `alfars`, `alfars-diag`, `alfars-lab`, and `alfars-py`.
