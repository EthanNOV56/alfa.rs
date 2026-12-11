# `alfars-diag::legacy` Quarantine, Historic `alfars-risk::legacy` 100% Deletion, 6-of-8 Allowlist Exit, `statrs` Removal & Direct-Deletion Specification (Temporary · Deletion-Bound)

> **Status: Temporary / Deletion-Bound Quarantine Specification**
> Layer: **L2 Quarantine (`alfars-diag::legacy::{factor_evidence, screen}`)** · Architecture: [alfars-diag.md](../../../architecture/modules/l2/alfars-diag.md) · Governing ADR: [ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md)

This temporary, deletion-bound specification defines the policy-guarded `alfars_diag::legacy` quarantine boundary, records the complete Stage 1 zero-caller direct-deletion manifest (`~700+` LOC in baseline `src/lib.rs`), specifies the **historic 100% deletion of `crates/alfars-risk/src/legacy*`** (making `alfars-risk` the workspace's first 100% legacy-free L2 crate), specifies the **6-of-8 legacy allowlist exit** and **workspace-wide `statrs` elimination**, defines the `14 prod / 4 dev` → `8 prod / 0 dev` dependency diet, locks exact `tools/policy.toml` allowlists and `legacy_forbid_inherent_impls` guardrails for all `33` core nominal types, and specifies the **11th 7/7 `[strict_lint_ratchet]`** lockdown (completing **100% of L0 + L1 + L2**) and offline `--lib` CI revival.

Companion specifications:
- [core-stats-multiple-testing-and-tearsheet.md](core-stats-multiple-testing-and-tearsheet.md) — `error`, `stats`, `multiple_testing`, `tearsheet_metrics`, `verify`, `alfars.evaluate_multiple_testing`, Python repairs, and `diag_stats_oracle.py`.
- [performance-ic-and-quantile.md](performance-ic-and-quantile.md) — `performance`, `ic`, `quantile`, `alfars.evaluate_rank_ic`, and user guide scope.

---

## 1. Structural Isolation Invariants

1. **Strictly One-Way Dependency (`legacy/* → core`, Zero `core → legacy`)**:
   - `legacy::factor_evidence` depends strictly on core `crate::{error, stats, ic, multiple_testing}`, L0a `alfars-core`, L0b `alfars-contracts`, L1 `alfars-data` (confined **strictly** to `legacy/*`), `alfars_executor::legacy::serial_matrix`, `serde`, and `serde_json`.
   - `legacy::screen` depends strictly on core `crate::{error, stats, performance}`, L0a `alfars-core`, L0b `alfars-contracts`, `serde`, and `serde_json` (zero `alfars-executor::legacy::research`, zero `alfars-data` imports beyond clean L0b `MissingReason` and `TradingDate`/`InstrumentId`!).
   - **Zero** core modules (`error`, `stats`, `multiple_testing`, `performance`, `tearsheet_metrics`, `ic`, `quantile`, `verify`) may import `crate::legacy::*`, `alfars_data::*`, `alfars_executor::*`, `alfars_expr::*`, `alfars_strat::*`, `alfars_risk::*`, `alfars_book::*`, `statrs::*`, `sha2::*`, or `std::fs` (**`0`** entries for `alfars-diag` in `tools/policy.toml [architecture.legacy_internal_seams]`).
2. **Zero Crate-Root Re-Exports, Zero Wildcard Globs, Zero `mod.rs`, Zero `#[path]`**:
   - `crates/alfars-diag/src/lib.rs` MUST NOT `pub use` any symbol from `crate::legacy::*` (`0` legacy root re-exports) and deletes both baseline wildcard globs (`pub use factor_evidence::*;` at `lib.rs:12` and `pub use strat::*;` at `lib.rs:13`).
   - Every allowlisted external caller imports quarantined types explicitly via `alfars_diag::legacy::{factor_evidence, screen}::*`.
3. **Zero Inherent Core `impl` Blocks**:
   - `crates/alfars-diag/src/legacy/` MUST NEVER define inherent `impl <CoreType>` blocks for any of the `33` core nominal types of `alfars-diag`, mechanically enforced by `tools/policy.toml [architecture.legacy_forbid_inherent_impls]` (§6.3).
4. **Zero `sha2`, Zero `statrs`, Zero `alfars-expr`, Zero `alfars_executor::legacy::research`**:
   - All SHA-256 hashing across `legacy::factor_evidence` (`digest`, `CanonicalHashWriter`, `label_payload_hash_len`, `StrictFactorTestBinding::computed_fingerprint`) converges onto L0a `alfars_core::codec::canonical_json::Sha256Sink` + `Sha256Hex` — preserving bit-exact hex digests while dropping `sha2` from `Cargo.toml`.
   - `legacy::factor_evidence::hac_inference` delegates one-way to core `ic::hac_inference` (backed by `multiple_testing::two_sided_normal_p` → L0 `alfars_finmath::norm_cdf`), eliminating `statrs` and the production `.expect()` at baseline `factor_evidence.rs:1236`.
5. **Monotonic Shrinkage & Zero-Debt Safety**:
   - No new public types, fields, or statistical kernels may be added to `legacy/*`.
   - All `legacy/*` files satisfy `#![forbid(unsafe_code)]` and the crate-wide 7/7 `[strict_lint_ratchet]` (`0` production `.unwrap()`, `.expect()`, `todo!()`, bare `#[allow]`, `unreachable_pub`, `print_stdout`, `print_stderr`).

---

## 2. Stage 1 Zero-Caller Direct-Deletion Manifest

Roughly `~700+` LOC in baseline `crates/alfars-diag/src/lib.rs` was audited across all 21 workspace crates and verified to have **zero external production callers**. All items below are deleted directly in Stage 1.

### 2.1 Dissolved `DiagEngine` God-Struct & `11` Dead Methods

Baseline `DiagEngine` (`crates/alfars-diag/src/lib.rs:36–725` + split `impl DiagEngine` in `src/strat.rs:216–303`) is dissolved into three stateless domain functions (`verify::verify_opt_neutrality`, `verify::compare_strat_benchmarks`, `legacy::screen::factor_test`). The struct itself (`lib.rs:36–43`, `DiagEngine::new` at `lib.rs:46`, `ExecSessionFills` at `lib.rs:31`) and all **`11` zero-caller methods** are deleted directly:

| # | Deleted Method | Baseline Location | External Callers | Defect Eliminated |
|---|---|---|---|---|
| **1** | `DiagEngine::register_exec_session` | `lib.rs:62` | `0` | Drops `alfars_executor::legacy::matching::ExecSessionId` coupling |
| **2** | `DiagEngine::register_risk_series` | `lib.rs:76` | `0` | Drops `alfars_risk::RiskModelId` coupling |
| **3** | `DiagEngine::monitor` | `lib.rs:375` | `0` | Dead unmeasured monitor stub |
| **4** | `DiagEngine::monitor_with` | `lib.rs:398` | `0` | Dead `DEBT-040` `#[allow(dead_code)]` column-slice monitor |
| **5** | `DiagEngine::strat_cmp` | `lib.rs:468` | `0` | Dead empty `StratCmpReport` shell |
| **6** | `DiagEngine::portfolio_cmp` | `lib.rs:570` | `0` | **Eliminates production `todo!("DEBT-046")` panic** |
| **7** | `DiagEngine::exec_cmp` | `lib.rs:583` | `0` | Drops `alfars_executor::legacy::matching` & `Fill` coupling |
| **8** | `DiagEngine::pta` | `lib.rs:635` | `0` | Dead post-trade analysis shell |
| **9** | `DiagEngine::risk_model_cmp` | `lib.rs:649` | `0` | Drops `alfars_risk::RiskModelId` & private `.data/tick` test anchor |
| **10** | `DiagEngine::autopsy` | `lib.rs:682` | `0` | Dead hypothesis autopsy shell |
| **11** | `DiagEngine::produce_report` | `lib.rs:694` | `0` | Dead report aggregator shell |

### 2.2 `7` Dead `MeasurementInput` Variants (`lib.rs:728–747`)

Only `FactorPanel(FactorPanelInput)` and `ScreenResult(ScreenResultInput)` have external callers (`crates/alfars-lab/src/scheduler.rs:1451,1455`) and move into `legacy::screen::ScreenMeasurementInput`. All **`7` dead variants** are deleted directly:
1. `MeasurementInput::Factor(alfars_expr::FactorValue)` (`lib.rs:729`) — eliminates `alfars-expr` root import.
2. `MeasurementInput::Signal(alfars_contracts::alpha::signal::SignalHealth)` (`lib.rs:730`).
3. `MeasurementInput::Book(alfars_book::BookId)` (`lib.rs:731`) — eliminates `alfars-book` root import.
4. `MeasurementInput::Portfolio(alfars_contracts::domain_ids::strat_risk::NetPositionView)` (`lib.rs:732`).
5. `MeasurementInput::Exec(alfars_executor::legacy::matching::ExecReport)` (`lib.rs:733`) — **exits `alfars_executor::legacy::matching`**.
6. `MeasurementInput::Risk(alfars_risk::legacy::book_compat::RiskAssessment)` (`lib.rs:734`) — **sole workspace anchor for `alfars-risk::legacy` → enables 100% deletion of `crates/alfars-risk/src/legacy*` (§3)!**
7. `MeasurementInput::Data(alfars_data::ColumnSlice)` (`lib.rs:735`) — eliminates `alfars-data` root import.

### 2.3 `HypothesisLedger`, `39+` Dead DTOs, `4` Dead Root Re-Exports & `11` Dead Free Functions

- **`HypothesisLedger` (`lib.rs:1342–1427`)**: Struct, `Default` impl, and all 6 methods (`new`, `set_archived_at`, `register`, `record_oos_use`, `verdict`, `autopsy`) — deleted (`0` external callers).
- **Dead Report / Monitor / Hypothesis / Attribution / Placeholder DTOs (`lib.rs:793–1741`)** — all deleted (`0` external callers):
  - Report aggregators & dead domain reports (`11`): `DiagReport` (`L793`), `DiagReportParts` (`L807`), `DiagPart` (`L1593`), `MonitorReport` (`L1277`), `StratCmpReport` (`L1288`), `PortfolioCmpReport` (`L1295`), `ExecCmpReport` (`L1300`), `CalibrationDecl` (`L1313`), `PTAReport` (`L1322`), `PtaId` (`L1330`), `RiskModelCmpReport` (`L1333`).
  - Hypothesis & autopsy DTOs (`12`): `HypothesisEntry` (`L1430`), `HypothesisVerdict` (`L1436`), `HypothesisStatus` (`L1605`), `VerdictDecision` (`L1613`), `TransitionReason` (`L1620`), `OverfittingFlag` (`L1630`), `FailureCriterion` (`L1640`), `CriterionDirection` (`L1647`), `OosUsageRecord` (`L1703`), `TerminalMetrics` (`L1711`), `AutopsyReport` (`L1723`), `FailureMode` (`L1734`) + private helpers `classify_failure` (`L1744`) & `autopsy_confidence` (`L1761`).
  - Monitor & attribution DTOs (`11`): `ManifoldDrift` (`L1521`), `DriftResult` (`L1546`), `CrowdingResult` (`L1554`), `CrowdingLevel` (`L1565`), `RollingOOSResult` (`L1572`), `MonitorAlert` (`L1581`), `ExposureCaliber` (`L1653`), `EffectKind` (`L1660`), `AttributionCaliber` (`L1669`), `AttributionReport` (`L1676`), `AttributionEffect` (`L1683`).
  - Dead unmeasured `FactorTestReport` placeholder DTOs (`10`, never read by `alfars-lab/src/scheduler.rs:1462–1479` or any other crate): `FdrResult` (`L1471`), `ParamSensitivity` (`L1478`), `LabelAlignmentDecl` (`L1485`), `MultipleTestingDecl` (`L1491`), `TradabilityAnnotation` (`L1506`), `LayerMetrics` (`L1513`), `SamplingDecl` (`L1530`), `CvSummary` (`L1537` — **exits `alfars_executor::legacy::research::CvScheme`**), `GrossNet` (`L1690`), `ReturnCaliber` (`L1696`).
- **`4` Dead Root Contract Re-Exports (`lib.rs:25–27`)**: `DiagReportId`, `HypothesisId`, `LifecycleLabel`, `LifecycleTransition` (all live authoritatively in L0b `alfars_contracts::domain_ids::diag`; `alfars-audit` imports them directly from `alfars_contracts`).
- **`11` Dead Free Functions (`lib.rs:1767–2441`)**:
  1. `attribution_consistent` (`L1767`)
  2. `rank_ic_by_day` (`L1859`)
  3. `rank_ic_series` (`L2137`)
  4. `bh_fdr` (`L2202` — superseded by core `multiple_testing::bh_fdr_nan_safe`)
  5. `bonferroni` (`L2236`)
  6. `two_sample_ks` (`L2254`)
  7. `percentile_rank` (`L2309`)
  8. `crowding_composite` (`L2321`)
  9. `rolling_stats` (`L2350`)
  10. `monitor_alerts` (`L2365`)
  11. `layer_metrics_of` (`L2411`)
- **`4` Internal-Only Helpers Demoted `pub → private` inside `legacy/screen.rs`** (`0` external callers): `icir_of` (`L2149`), `decay_rate` (`L2178`), `decay_classify` (`L2187`), `monotonicity_of` (`L2396`).

### 2.4 Zero-Debt Safety, Lint & Broken Test Cleanup Manifest

| Category | Baseline Locations in `crates/alfars-diag/src/` | Stage 1 Action |
|---|---|---|
| **`6` Prod `.expect()`** | `lib.rs:193,251,262,263`, `factor_evidence.rs:1236`, `tearsheet_metrics.rs:1223` | `lib.rs:193` deleted with dead unmeasured path; `lib.rs:251,262,263` replaced with `DateRange::new` fallback / explicit slice `let (Some(first), Some(last))` match in `legacy/screen.rs`; `factor_evidence.rs:1236` replaced by `ic::hac_inference` (zero `statrs`); `tearsheet_metrics.rs:1223` replaced by `clean.last().copied().unwrap_or(f64::NAN)`. |
| **`1` Prod `todo!()`** | `lib.rs:575` (`portfolio_cmp` `DEBT-046`) | Deleted with `portfolio_cmp`. |
| **`17` Bare `#[allow(...)]`** | `lib.rs:61,75,397,727,1362,1592,1766,1858,2136,2201,2235,2253,2308,2320,2349,2410`, `factor_evidence.rs:1066` | `16` in `lib.rs` deleted with dead items/variants; `factor_evidence.rs:1066` adds explicit `reason = "..."` (or bundles arguments). |
| **`2` `pub use *` Globs** | `lib.rs:12` (`pub use factor_evidence::*;`), `lib.rs:13` (`pub use strat::*;`) | Deleted completely; explicit core-only root exports only. |
| **Broken `--lib` Tests** | `lib.rs:3297–3305` (`parquet::` — `7` `E0433` errors), `lib.rs:3357–3408` (private `.data/tick/20251231/600731.SH/trades.parquet` + dead `risk_model_cmp`), `lib.rs:3489–3589` (missing `tests/golden/math_dossier/fdr_golden.json` + dead `bh_fdr`/`bonferroni`), `factor_evidence.rs:1778–1826` (`Command::new("Rscript")` pinning `sandwich == 3.1.3` & `lmtest == 0.9.40`), `multiple_testing.rs:586` & `tests/multiple_testing_and_tearsheet.rs:10` (`statrs` test imports) | Delete `parquet::`/private-disk/missing-golden/`Rscript` unit tests; replace `Rscript` HAC golden with deterministic offline math reference values on the same 14-point `REAL_RANK_IC` vector (verified independently by `diag_stats_oracle.py`); replace `statrs` test assertions with exact `alfars_finmath::norm_cdf` round-trip & 16-digit analytical references. |

---

## 3. Historic `alfars-risk::legacy` 100% Deletion Specification (First 100% Legacy-Free L2 Crate)

Deleting dead `MeasurementInput::Risk(alfars_risk::legacy::book_compat::RiskAssessment)` removes the **sole remaining workspace reference** to `alfars_risk::legacy::book_compat` (amending [ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md) and executing the retirement criteria in [alfars-risk/legacy.md](../alfars-risk/legacy.md)).

### 3.1 Exact Stage 1 File & Policy Changes

| File | Exact Stage 1 Change |
|---|---|
| `crates/alfars-risk/src/legacy.rs` | **Delete file completely** (`6` LOC). |
| `crates/alfars-risk/src/legacy/book_compat.rs` | **Delete file completely** (`31` LOC — `Exposure`, `RiskAssessment`). |
| `crates/alfars-risk/src/lib.rs` | Remove `pub mod legacy;` (`L27`) and update crate doc comment (`L5–6`) to reflect `0` legacy submodules (100% legacy-free L2 crate). |
| `crates/alfars-risk/tests/public_api_contract.rs` | Remove `use alfars_risk::legacy::book_compat::{Exposure, RiskAssessment};` (`L19`) and `legacy_book_compat_dto_compile_contract` test (`L561–581`). |
| `tools/policy.toml` | Remove `"alfars_risk::legacy::book_compat" = ["alfars-diag"]` from `[architecture.legacy_quarantine]` (`L110–112`) and remove `"crates/alfars-risk/src/legacy" = [...]` from `[architecture.legacy_forbid_inherent_impls]` (`L218–237`). |
| `py-alfars/tests/test_policy_guard.py` | Remove `"alfars_risk::legacy::book_compat"` assertions (`L183–185`, `L226`) and add explicit assertion confirming `alfars-risk` has zero `legacy_quarantine` or `legacy_forbid_inherent_impls` entries (first 100% legacy-free L2 crate). |

---

## 4. 6-of-8 Legacy Allowlist Exit, Workspace-Wide `statrs` Elimination & Cargo Dependency Diet

### 4.1 Complete Disposition of All `8` Consumed Legacy Allowlists

| # | Allowlist in `tools/policy.toml` | Baseline Consumers | Post-ADR-016 Consumers | Exit Mechanism (Stage 1) |
|---|---|---|---|---|
| **1** | `alfars_risk::legacy::book_compat` | `["alfars-diag"]` | **Entry deleted (`0` crates)** | Delete dead `MeasurementInput::Risk` + delete `crates/alfars-risk/src/legacy*` (§3). |
| **2** | `alfars_executor::legacy::matching` | `["alfars-diag", "alfars-lab", "alfars-py"]` | `["alfars-lab", "alfars-py"]` (`3 → 2`) | Delete dead `MeasurementInput::Exec`, `register_exec_session`, `exec_cmp`, `pta`. |
| **3** | `alfars_book::legacy::neutral_qp` | `["alfars", "alfars-diag", "alfars-lab", "alfars-py"]` | `["alfars", "alfars-lab", "alfars-py"]` (`4 → 3`) | Replace `DiagEngine::opt_cmp` with pure-slice `verify::verify_opt_neutrality`; drop `alfars-book`. |
| **4** | `alfars_strat::legacy::factor_warehouse` | `["alfars", "alfars-diag", "alfars-lab", "alfars-py"]` | `["alfars", "alfars-lab", "alfars-py"]` (`4 → 3`) | Replace `DiagEngine::strat_benchmark_compare` with pure-slice `verify::compare_strat_benchmarks`; drop `alfars-strat`. |
| **5** | `alfars_expr::legacy::qcut` | `["alfars-diag", "alfars-lab", "alfars-py"]` | `["alfars-lab", "alfars-py"]` (`3 → 2`) | Replace `&QcutLabels` on `BacktestEvidence` with borrowed `QcutLabelsView<'_>` (§5.1); drop `alfars-expr`. |
| **6** | `alfars_executor::legacy::research` | `["alfars-diag", "alfars-lab"]` | `["alfars-lab"]` (`2 → 1`) | Replace `FreezeEvent` with `ScreenFreezeEvent`, prune dead `CvSummary`/`CvScheme`, delegate `leg_projection` to core `performance::compute_backtest_report` (§5.2). |
| **7** | `alfars_data::legacy::research` | `9` crates (incl. `alfars-diag`) | Confined strictly to `alfars-diag::legacy::factor_evidence` (`0` in core) | Retained solely for `FactorLabelEvidence`/`LabelPanel`/`StablePanelVersion`/`DailyTradableState` until L3 refactor. |
| **8** | `alfars_executor::legacy::serial_matrix` | `4` crates (incl. `alfars-diag`) | Confined strictly to `alfars-diag::legacy::factor_evidence` (`0` in core) | Retained solely for `AdditiveBacktestReport`/`AdditiveMetric`/`SerialFactorResult` until L3 refactor. |

### 4.2 Workspace-Wide `statrs` Removal & `acklam_norm_inv` Convergence onto L0 `alfars-finmath`

| Workspace Location | Baseline Code / Manifest | ADR-016 Replacement |
|---|---|---|
| `crates/alfars-diag/src/factor_evidence.rs:8,1236–1237` | `Normal::new(0.0, 1.0).expect(...).cdf(...)` | Delegate `hac_inference` to core `ic::hac_inference` → `multiple_testing::two_sided_normal_p` → L0 `alfars_finmath::norm_cdf` (Stage 1). |
| `crates/alfars-warehouse/src/diag.rs:16,7129–7132` | `Normal::new(0.0, 1.0)...inverse_cdf(...)` | Replace with `alfars_diag::multiple_testing::inv_norm_cdf` (or direct L0 `alfars_finmath::norm_inv_scalar`, validating finite outputs; Stage 1). |
| `crates/alfars-diag/src/multiple_testing.rs:77–141` | `79`-LOC hand-rolled Acklam + Halley `inv_norm_cdf` | Delegate interior `(0, 1)` directly to L0 `alfars_finmath::norm_inv_scalar` (Stage 1). |
| `crates/alfars-lab/src/ml_bundle.rs:231–279,316` | `49`-LOC hand-rolled `acklam_norm_inv(p)` clamping to `[1e-12, 1 - 1e-12]` | Delete `acklam_norm_inv`; call `alfars_finmath::norm_inv_scalar(p.clamp(1e-12, 1.0 - 1e-12))` (Stage 2). |
| `crates/alfars-lab/Cargo.toml:44` | Unused `statrs.workspace = true` | Remove line (Stage 1). |
| `crates/alfars-diag/Cargo.toml:24`, `crates/alfars-warehouse/Cargo.toml:25`, root `Cargo.toml:85` | `statrs = "0.17"` workspace dependency | Remove completely — **`0` `statrs` references anywhere in the 21-crate workspace** (Stage 1). |

### 4.3 `crates/alfars-diag/Cargo.toml` Dependency Diet (`14 prod / 4 dev` → `8 prod / 0 dev`)

| Category | Dependencies | Stage 1 Action |
|---|---|---|
| **Dropped Sibling L2 Crates (`4`)** | `alfars-risk`, `alfars-book`, `alfars-strat`, `alfars-expr` | **Remove** (severs transitive `clarabel`, `amd`, `nalgebra`, `lightgbm3-sys` C++ builds from `alfars-diag`). |
| **Dropped Third-Party Prod Deps (`2`)** | `statrs`, `sha2` | **Remove** (`statrs` → L0 `alfars-finmath`; `sha2` → L0a `Sha256Sink`). |
| **Dropped Dev Deps (`4`)** | `alfars-data[test-support]`, `approx`, `proptest`, `tempfile` | **Remove all `4` (`0` dev dependencies)** (`unused_crate_dependencies` enforced in Stage 1). |
| **Retained Core Prod Deps (`6`)** | `alfars-core`, `alfars-contracts`, `alfars-finmath`, `chrono`, `serde`, `serde_json` | **Retain** (sole dependencies allowed in core 8-module DAG). |
| **Retained Legacy-Only Prod Deps (`2`)** | `alfars-data`, `alfars-executor` | **Retain strictly for `legacy::factor_evidence`** (`0` imports in core modules or `legacy::screen`). |

---

## 5. Quarantined `alfars-diag::legacy/*` Submodule Layout & Zero-Coupling Adapters

### 5.1 `alfars_diag::legacy::factor_evidence` (`crates/alfars-diag/src/legacy/factor_evidence.rs`)

- **Allowlist**: `["alfars-lab", "alfars-mine", "alfars-py", "alfars-warehouse"]`.
- **Zero-`alfars-expr` Borrowed Carrier (`QcutLabelsView<'a>`)**:
  Replaces `&alfars_expr::legacy::qcut::QcutLabels` on `BacktestEvidence::qcut_labels`:
  ```rust
  #[derive(Debug, Clone, Copy)]
  pub struct QcutLabelsView<'a> {
      pub dates: &'a [TradingDate],
      pub instruments: &'a [InstrumentId],
      pub labels: &'a [Option<u32>],
      pub bins: usize,
      pub payload_fingerprint: &'a str,
  }
  ```
  - `pub trait BacktestEvidence` changes `fn qcut_labels(&self) -> &QcutLabels;` to `fn qcut_labels(&self) -> QcutLabelsView<'_>;`.
  - L3 adapter in `crates/alfars-lab/src/records.rs:1239` returns `QcutLabelsView { dates: &self.qcut_labels.dates, instruments: &self.qcut_labels.instruments, labels: &self.qcut_labels.labels, bins: self.qcut_labels.rule.bins, payload_fingerprint: &self.qcut_labels.payload_fingerprint }`.
  - `layer_measurement(labels: QcutLabelsView<'_>, outcome: &LabelPanel)` validates `labels.bins >= 2 && labels.labels.len() == labels.dates.len().checked_mul(labels.instruments.len())` fail-closed (`DiagError::InvalidInput`).
- **One-Way Delegation to Core**:
  - `pub fn hac_inference(values: &[f64], lag: usize) -> InferenceEvidence`: thin evidence-envelope wrapper around core `crate::ic::hac_inference(values, lag)` mapping `Ok(HacInferenceResult)` → `EvidenceState::Evaluated { value: RawInferenceResult { ... } }` and `Err(HacFailureReason)` → `EvidenceState::NotEvaluated { reason, owner: EvidenceOwner::Diag }` (preserves exact `InferenceDeclaration` strings & `alfars-warehouse/src/diag.rs` compatibility with zero `statrs`!).
  - Ranking, correlation, and OLS trend delegate one-way to `crate::stats::{average_ranks, pearson_corr, rank_ic, ols_slope}`.
  - All SHA-256 digests (`digest`, `label_payload_hash_len`, `StrictFactorTestBinding::computed_fingerprint`) use L0a `alfars_core::codec::canonical_json::Sha256Sink` + `Sha256Hex` (zero `sha2`).
- **Retained Quarantined Exports** (imported explicitly via `alfars_diag::legacy::factor_evidence::*`, zero root re-exports):
  `FactorLabelEvidence`, `LabelCaliber`, `LabelMissingReason`, `LabelPanel`, `FactorLabelSource`, `build_factor_label_evidence`, `StrictFactorTestBinding`, `StrictFactorTestOutput`, `FactorPanelEvidence`, `SensitivityDeclaration`, `ChronologyRange`, `ChronologyFold`, `ChronologyEvidence`, `QcutLabelsView`, `BacktestEvidence`, `PrefilterEvidence`, `FactorEvidenceInput`, `EvidenceOwner`, `EvidenceNotApplicableReason`, `EvidenceNotEvaluatedReason`, `EvidenceState`, `FactorIncompleteReason`, `FactorEvidenceCompletion`, `RankIcUnmeasuredReason`, `DatedRankIcState`, `DatedRankIc`, `DatedCumulativeRankIc`, `MetricState`, `IcEvidence`, `InferenceDeclaration`, `RawInferenceResult`, `InferenceEvidence`, `IcTimeTrend`, `DatedLayerLabelReturn`, `LayerLabelMeasurement`, `LayerMeasurement`, `FactorCoverage`, `EvidenceCheckStatus`, `EvidenceCheck`, `ChronologyRangeMeasurement`, `ChronologyFoldMeasurement`, `ChronologicalValidation`, `ParameterSensitivity`, `CrossRunOosStatus`, `MultipleTestingResult`, `AdmissionDecision`, `EconomicSummary`, `StrictFactorTestReport`, `RankIcMeasurements`, `hac_inference`, `factor_rank_ic_measurements`, `strict_factor_test`, `strict_factor_test_bound`.

### 5.2 `alfars_diag::legacy::screen` (`crates/alfars-diag/src/legacy/screen.rs`)

- **Allowlist**: `["alfars-lab", "alfars-py"]`.
- **Zero-`alfars_executor::legacy::research` Carrier (`ScreenFreezeEvent`)**:
  ```rust
  /// Wire-identical mirror of `alfars_executor::legacy::research::FreezeEvent`
  /// (exits `alfars_executor::legacy::research` from `alfars-diag`).
  #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
  pub struct ScreenFreezeEvent {
      pub matrix: String,
      pub instrument: InstrumentId,
      pub start: TradingDate,
      pub end: Option<TradingDate>,
      pub days: usize,
  }
  ```
  - `crates/alfars-lab/src/scheduler.rs:1759` maps `FreezeEvent` → `ScreenFreezeEvent` in `screen_product_of`.
  - `crates/alfars-py/src/diag.rs:704` reads the identical fields (`.matrix`, `.instrument`, `.start`, `.end`, `.days`) with zero Python schema change.
  - `screen_section_to_wire` and `screen_section_from_wire` remain **100% JSON wire-identical**.
- **Stateless Entrypoint & Pruned `FactorTestReport`**:
  - Replaces `DiagEngine::factor_test` with stateless `pub fn factor_test(cutoff: ResearchCutoff, factor: &FactorId, input: &ScreenMeasurementInput) -> FactorTestReport` (where `pub enum ScreenMeasurementInput { FactorPanel(FactorPanelInput), ScreenResult(ScreenResultInput) }`).
  - Prunes dead unmeasured placeholder fields (`fdr`, `bonferroni`, `statistical_power`, `tradability`, `return_caliber`, `label_alignment`, `sampling`, `overlap_cleansed`, `cv`, `layer_metrics`) from `FactorTestReport` (eliminating `CvSummary` / `CvScheme` cleanly), retaining all active measured fields (`factor`, `window`, `checks`, `ic`, `icir`, `ic_series`, `ic_positive_ratio`, `decay`, `coverage`, `screen`, `sample_size`, `passed`).
  - `leg_projection` delegates directly to core `crate::performance::compute_backtest_report(...)` (zero `alfars_executor::legacy::research::compute_report` import).
  - Cross-sectional IC and decay slope delegate one-way to core `crate::stats::{rank_ic, ols_slope, average_ranks, pearson_corr}`; `information_ratio` retains CR-068's population-std (`1 / n`) formula privately inside `legacy/screen.rs`.
- **Retained Quarantined Exports** (imported explicitly via `alfars_diag::legacy::screen::*`, zero root re-exports):
  `ScreenMeasurementInput`, `FactorPanelInput`, `MarketPanelRef`, `ScreenResultInput`, `ScreenProduct`, `ScreenFreezeEvent`, `FactorTestReport`, `ScreenSection`, `LayerSummary`, `LegSeries`, `LongShortSection`, `LegProjection`, `ProjectionCaliber`, `LayerExcess`, `CheckResult`, `CoverageDecl`, `DecayClassification`, `factor_test`, `screen_section_to_wire`, `screen_section_from_wire`.

---

## 6. Exact `tools/policy.toml` Guardrails, 11th Strict Lint Ratchet & Offline `--lib` CI Revival

### 6.1 `[architecture.legacy_quarantine]` Updates (`tools/policy.toml`)

```toml
# Remove completely (alfars-risk = first 100% legacy-free L2 crate!):
# DELETE "alfars_risk::legacy::book_compat" = ["alfars-diag"]

# Remove "alfars-diag" from 5 exited allowlists:
"alfars_expr::legacy::qcut" = ["alfars-lab", "alfars-py"]
"alfars_strat::legacy::factor_warehouse" = ["alfars", "alfars-lab", "alfars-py"]
"alfars_book::legacy::neutral_qp" = ["alfars", "alfars-lab", "alfars-py"]
"alfars_executor::legacy::matching" = ["alfars-lab", "alfars-py"]
"alfars_executor::legacy::research" = ["alfars-lab"]

# Add 2 quarantined alfars-diag::legacy submodules:
"alfars_diag::legacy::factor_evidence" = [
    "alfars-lab",
    "alfars-mine",
    "alfars-py",
    "alfars-warehouse",
]
"alfars_diag::legacy::screen" = [
    "alfars-lab",
    "alfars-py",
]
```

### 6.2 `[architecture.legacy_internal_seams]` (`0` Entries)

Neither `"alfars_diag::legacy::factor_evidence"` nor `"alfars_diag::legacy::screen"` may appear in `[architecture.legacy_internal_seams]` (**zero** `core → legacy` seams).

### 6.3 `[architecture.legacy_forbid_inherent_impls]` (All `33` Core Nominal Types Locked)

```toml
# DELETE "crates/alfars-risk/src/legacy" = [...] (alfars-risk has no legacy/ directory!)

# ADD in Stage 1 (core types present in Stage 1) and finalize in Stage 2 (all 33 core nominal types):
"crates/alfars-diag/src/legacy" = [
    "BacktestSeriesInput",
    "BacktestSummary",
    "DecileGeometryBlock",
    "DecileGeometrySummary",
    "DecileRole",
    "DiagError",
    "DrawdownEpisode",
    "DsrResult",
    "ExcessReturnSummary",
    "HacFailureReason",
    "HacInferenceResult",
    "LongOnlyExcessSummary",
    "MonthlyMatrixRow",
    "MrBootstrapInput",
    "OptNeutralityInput",
    "PboResult",
    "PeriodicFreq",
    "PeriodicRow",
    "PmTearsheet",
    "QuantileAssignment",
    "QuantileCoverage",
    "QuantileMinObsPolicy",
    "QuantileSliceSummary",
    "RankAutocorrSummary",
    "RankIcSummary",
    "RoleThresholds",
    "RollingMetricsRow",
    "StratBenchmarkComparison",
    "StratBenchmarkInput",
    "StratBenchmarkScore",
    "VolRegime",
    "VolRegimeActiveRet",
    "YearlyRankIc",
]
```

### 6.4 11th 7/7 `[strict_lint_ratchet]` Crate (100% of L0 + L1 + L2 Locked)

Add `"crates/alfars-diag/src/lib.rs"` to `tools/policy.toml [strict_lint_ratchet] crates` (11th / 21 crates, completing **7/7 L2 crates** and **100% of L0 + L1 + L2**):

```rust
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]
```

### 6.5 Stage 1 Offline `--lib` & Contract Suite CI Revival

- Author `crates/alfars-diag/tests/public_api_contract.rs` verifying public core contracts, zero-`statrs` normal CDF/ICDF precision, `-0.0` `average_ranks` parity, `verify_opt_neutrality`, `compare_strat_benchmarks`, `hac_inference`, `performance`, `ic`, `quantile`, and quarantined `legacy::{factor_evidence, screen}` wire round-trips.
- Wire `-p alfars-diag` into the offline `--lib` unit test command in both `Makefile` (`L42`) and `.github/workflows/ci.yml` (`L47`), alongside existing `--test '*'` (`public_api_contract` + `multiple_testing_and_tearsheet`).
- Wire `tests/test_diag_core.py` into `Makefile` (`test-py`) and `.github/workflows/ci.yml` (`python-surface-and-demo`) in Stage 3, verified under the `sys.meta_path` optional-dep import blocker.

---

## 7. Retirement Criteria (L3 Follow-Up Roadmap)

| Quarantined Submodule | Concrete Exit Trigger | Expected Outcome Upon Retirement |
|---|---|---|
| `alfars_diag::legacy::screen` | L3 `alfars-lab/src/{scheduler.rs, lib.rs}` and `alfars-py/src/diag.rs` retire CR-068 legacy panel/screen artifacts in favor of core `ic` & `performance` summaries | Delete `crates/alfars-diag/src/legacy/screen.rs` and remove `"alfars_diag::legacy::screen"` from `tools/policy.toml`. |
| `alfars_diag::legacy::factor_evidence` | L3 `alfars-lab`, `alfars-warehouse`, `alfars-mine`, and `alfars-py` decouple strict factor evidence assembly from `alfars_data::legacy::research` and `alfars_executor::legacy::serial_matrix` | Delete `crates/alfars-diag/src/legacy/factor_evidence.rs` & `crates/alfars-diag/src/legacy.rs`, drop `alfars-data` and `alfars-executor` from `crates/alfars-diag/Cargo.toml` (`8 → 6` prod deps, crate-wide zero-L1 & zero-sibling-L2!), and make `alfars-diag` 100% legacy-free. |
