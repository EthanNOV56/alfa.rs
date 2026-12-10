# `alfars-expr::legacy` Quarantine Specification

> Layer: **L2 Quarantine (`alfars-expr::legacy`)** · Architecture: [alfars-expr.md](../../../architecture/modules/l2/alfars-expr.md) · Governing ADR: [ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md)

This temporary, deletion-bound specification defines the policy-guarded quarantine boundary for misplaced L3 governance and portfolio-weight modules inside `alfars-expr` that retain active external callers (`alfars_expr::legacy::{factor_warehouse, registry, qcut}`), its mechanical CI gates in `tools/policy.toml`, its direct-deleted dead-code exclusions, and the concrete retirement roadmap for deleting each module.

---

## 1. Structural Isolation Invariants

1. **Strictly One-Way Dependency (`legacy → core`, Zero `core → legacy`)**:
   - Modules under `crates/alfars-expr/src/legacy/` may import from core `alfars-expr` domains (`error`, `ast`, `operator`, `checked`, `parser`, `kernels`, `eval`).
   - **Zero** modules in core `alfars-expr` may import `crate::legacy::*` (**0** entries in `tools/policy.toml [architecture.legacy_internal_seams]`).
2. **Zero Crate-Root Re-Exports**:
   - `crates/alfars-expr/src/lib.rs` MUST NOT `pub use` any symbol from `legacy::{factor_warehouse, registry, qcut}`. All allowlisted external callers import explicitly via `alfars_expr::legacy::<submodule>::*`.
3. **Zero Inherent Core `impl` Blocks**:
   - `legacy/` modules MUST NEVER define inherent `impl <CoreType>` blocks for any protected core type (`Expr`, `CheckedExpr`, `OperatorRegistry`, `EvalEngine`, `FactorValue`, `FactorError`), enforced mechanically by `tools/policy.toml [architecture.legacy_forbid_inherent_impls]`.
4. **Mandatory Zero-Duplication Delegation (`legacy::qcut → kernels::cs::cs_qcut`)**:
   - `legacy::qcut` MUST delegate 100% of cross-sectional quantile binning directly to core `crate::kernels::cs::cs_qcut` with zero duplicated rank/binning logic.
5. **Hashing Hygiene & Monotonic Shrinkage**:
   - Quarantined modules delegate SHA-256 hashing to L0a `alfars_core::codec::Sha256Sink` + `alfars_core::ids::Sha256Hex` (zero direct `sha2`).
   - No new features may be added to `legacy/`; zero-caller items are deleted directly rather than quarantined.

---

## 2. Mechanical Policy Gates (`tools/policy.toml`)

Enforced rules verified by `tools/check_policy.py` on every `make check` (allowlists verified against actual workspace callers):

```toml
[architecture.legacy_quarantine]
"alfars_expr::legacy::factor_warehouse" = [
    "alfars-distributed",
    "alfars-lab",
    "alfars-mine",
    "alfars-py",
    "alfars-warehouse",
]
"alfars_expr::legacy::registry" = [
    "alfars",
    "alfars-distributed",
    "alfars-lab",
    "alfars-mine",
    "alfars-py",
]
"alfars_expr::legacy::qcut" = [
    "alfars-book",
    "alfars-diag",
    "alfars-executor",
    "alfars-lab",
    "alfars-py",
]

[architecture.legacy_forbid_inherent_impls]
"crates/alfars-expr/src/legacy" = [
    "CheckedExpr",
    "EvalEngine",
    "Expr",
    "FactorError",
    "FactorValue",
    "OperatorRegistry",
]
```

> **Note on Direct-Cut L0b & Core Symbols**: The 6 Factor IDs, 7 lifecycle/freshness/admission enums, and `FactorDirection` live in L0b `alfars_contracts::domain_ids::expr`, while `FactorVersion` & `RevisionReason` live in core `alfars_expr::error` and `cs_qcut` / `lag_factor_panel_once` live in core `alfars-expr`. Consequently, `alfars-strat` requires **zero** `alfars_expr::legacy::*` access, `alfars-diag` requires only `legacy::qcut` (`QcutLabels`), and `alfars-portfolio` requires **zero** `alfars-expr` access.

---

## 3. Quarantined Submodule Inventory

### 3.1 `legacy::factor_warehouse`

- **Policy Allowlist**: `["alfars-distributed", "alfars-lab", "alfars-mine", "alfars-py", "alfars-warehouse"]`
- **Verified Active External Callers**:
  - `alfars-distributed/src/research.rs:2527,2541`: `UniverseSelectionDecl::from_named_pit`, `derive_research_scope_id`
  - `alfars-lab/src/{lib.rs:942, factor_warehouse.rs, records.rs, scheduler.rs}`: `CheckedFactorReleaseInput`, `CheckedFactorReservationInput`, `FactorAliasProjection`, `FactorCandidate`, `FactorDefinition`, `FactorRelease`, `FactorReleaseInput`, `FactorRevisionChain`, `FactorRevisionEntry`, `FactorUseScope`, `UniverseSelectionDecl`, `OperatorContractFingerprint`, `NamedUniverseSelectionSemantics`, `project_candidate_aliases`
  - `alfars-mine/src/lib.rs:54`: `CheckedFactorReleaseInput`, `FactorCandidate`, `FactorReleaseDependency`, `FactorDependencyRole`, `UniverseSelectionDecl`
  - `alfars-py/src/factor_warehouse.rs`: `FactorCandidate`
  - `alfars-warehouse/src/diag.rs:25-26`: `FactorCandidate`, `FactorReleaseInput`
- **Excluded / Direct-Deleted**: `FactorReservationInput`, `CheckedFactorReservationInput::into_raw`, and duplicate re-exports of L0b IDs (`FactorDefinitionId`, `FactorEvaluationId`, `FactorReleaseId`, `FactorCandidateId`, `FactorResearchScopeId`).

### 3.2 `legacy::registry`

- **Policy Allowlist**: `["alfars", "alfars-distributed", "alfars-lab", "alfars-mine", "alfars-py"]`
- **Verified Active External Callers**:
  - `alfars/tests/e2e_paper_dual_control.rs:48` (integration test): `GateEvidence`
  - `alfars-distributed/src/research.rs:2534-2535,4032`: `GateEvidence`, `MarketParams`, `MarketParamsDecl`
  - `alfars-lab/src/{lib.rs:146,468,512,572, factor_warehouse.rs, scheduler.rs, datasync_tests.rs}`: `FactorRegistry`, `FactorContract`, `CheckedFactorContract`, `FactorReservation`, `GateEvidence`, `CoverageDecl`, `Premise`, `PremiseDecl`, `MarketParams`, `MarketParamsDecl`, `CollinearPeer`, `CollinearVerdict`, `CollinearityReport`, `FactorAdmissionEvidence`, `CommittedFactorAdmissionEvidence`, `CommittedAdmissionEvidence`, `CommittedAdmissionInput`, `CommittedMaintenanceEvidence`, `CommittedMaintenanceInput`, `CommittedMaintenanceTransition`, plus thin `Dependency`, `DependencyKind`, and `DependencyGraph::new()` compatibility shims
  - `alfars-mine/src/{lib.rs:50-57,414, tests.rs:12}`: `CheckedFactorContract`, `CoverageDecl`, `CsPipelineDecl` (and nested declaration DTOs `WinsorDecl`, `WinsorMethod`, `StdDecl`, `StdMethod`, `NeutralizeDecl`, `NeutralizeFactor`, `MissingHandlingDecl`, `MissingAction`, `StatsWindow`, `StatsWindowKind`), `ExprRegistryHandle`, `FactorContract`, `GateEvidence`, `MarketParams`, `MarketParamsDecl`, `PremiseDecl`, `ScopedFactorHandle`
  - `alfars-py/src/{factor_warehouse.rs:19,283, declarative_warehouse.rs:98}`: `FactorReservation`, `GateEvidence`
- **Thin Compatibility Shims Absorbed Here (Breaking `registry <-> deps` and `eval <-> registry -> cs -> eval`)**:
  - `Dependency`, `DependencyKind`, and `DependencyGraph::new()` (with private internal forward-edge tracking supporting `FactorRegistry::deregister` without public `register`/`dependents`/`invalidate` or `UpstreamChange`/`ChangeKind`).
  - Declaration-only `CsPipelineDecl` DTOs (retaining zero execution logic from deleted dead `CsCtx`/`CsPipeline`).
- **Excluded / Direct-Deleted**: Unchecked `FactorRegistry::reserve_candidate(FactorReservationInput)`, public `DependencyGraph::{register, dependents, invalidate}`, `UpstreamChange`, `ChangeKind`, `CsCtx`, `CsPipeline`, and duplicate re-exports of L0b `FactorId` / lifecycle / freshness / admission enums.

### 3.3 `legacy::qcut`

Enforces [ADR-006](../../../decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md)'s boundary that core `alfars-expr` produces factor values and quantile indices (`kernels::cs::cs_qcut`), never target portfolio weights or formation-provenance carriers.

- **Policy Allowlist**: `["alfars-book", "alfars-diag", "alfars-executor", "alfars-lab", "alfars-py"]`
- **Verified Active External Callers**:
  - `alfars-book/src/{controls.rs:1235, controls_projected_tests.rs:118}` (unit tests): `signed_top_bottom_row`
  - `alfars-diag/src/factor_evidence.rs:15,621,1250`: `QcutLabels`
  - `alfars-executor/src/{research.rs:17,2181, serial_matrix.rs:21-22, share_exchange_result_tests.rs:7}`: `FactorFormationPolicy`, `FactorWeightMatrix`, `FactorWeightSubject`, `QcutLabelId`, `QcutLabels`, `factor_qcut_labels_from_panel`, `signed_top_bottom_weights` (plus test-only `factor_panel_weights` at `research.rs:2181`, migrated or retired with `share_exchange_result_tests.rs`)
  - `alfars-lab/src/{scheduler.rs:42-43,5513-5532,6619-6630, strat_lgbm_backtest.rs:223, records.rs}`: `FactorFormationPolicy`, `FactorWeightMatrix`, `FactorWeightSubject`, `QcutFormationState`, `QcutLabels`, `QcutLabelId`, `QcutRankMethod`, `QcutRule`, `factor_qcut_labels_from_panel`, `factor_weight_matrix`, `signed_top_bottom_weights`, `signed_top_bottom_row`
  - `alfars-py/src/factor.rs:230`: `FactorFormationPolicy`
- **Zero-Duplication Invariant**: `factor_qcut_labels_from_panel` calls `crate::kernels::cs::cs_qcut(&day, bins)?` directly — zero local quantile rank/binning implementation exists inside `legacy::qcut`.
- **Excluded / Moved / Direct-Deleted**:
  - `cs_qcut` → core `kernels::cs::cs_qcut`
  - `lag_factor_panel_once` → core `eval::lag_factor_panel_once`
  - `FactorDirection` → sunk to L0b `alfars_contracts::domain_ids::expr::FactorDirection`
  - `qcut_weights` and `factor_qcut_labels` (which depended on removed `FactorValue::input_version_wire`) → deleted directly (zero external callers).

---

## 4. Direct-Deleted Dead Legacy Items (Never Quarantined)

Zero-external-caller code is deleted directly across ADR-010 Stages 1–3 rather than moved into `legacy/`:

| Category | Directly Deleted Items | Approximate LOC |
|---|---|---|
| **Dead CLI Harnesses (`alfars-expr`)** | `corpus.rs` (`run_expr_corpus_diagnostic`), `lib.rs::corpus_tests`, `bulk.rs` (`run_expr_bulk_compare`) | `12,503` |
| **Dead Modules & Stubs (`alfars-expr`)** | `mine.rs` (`MineLanding`), dead `cs.rs` (`CsCtx`, `CsPipeline`), `version.rs` golden-diff types (`GoldenBaseline`, `GoldenDiffReport`, `GoldenViolation`) | `488` |
| **Dead Public APIs (`alfars-expr`)** | `FactorStream`/`evaluate_stream`, `DebugSnapshot`/`SnapshotStage`/`debug_snapshot`, `EvalRequest`/`PreparedEvalRequestSource`/`PreparedEvalRequest::check`, `ExprBuilder`/`ExprDraftId`/`OperatorRegistry::builder`, `Preflight*`/`OperatorRegistry::preflight`, `qcut_weights`, `factor_qcut_labels`, deprecated `parse_expression`/`parse_program`/`Expr::validate`, `DependencyGraph::{register, dependents, invalidate}`/`UpstreamChange`/`ChangeKind`, `FactorReservationInput`, `FactorError::{GoldenDrift, Storage}`, `kernels::norm_ppf`, approximate `cs_qbucket_panel`, 2 silent-skip tests in `tests/expr_contracts.rs` | `~750+` |
| **L1 Domino Deletions (`alfars-data::legacy::research`)** | `expr_corpus.rs` (Stage 1, sole consumer was `alfars-expr/src/{corpus,bulk}.rs`), `oracle_export.rs` (Stage 3, sole consumer was `alfars-expr --lib` local-lake tests) | `6,499` (`4,850 + 1,649`) |

---

## 5. Exit Criteria & Retirement Roadmap

| Quarantine Submodule | Target Destination | Concrete Exit Criteria for Deletion |
|---|---|---|
| `legacy::factor_warehouse` | L3 `alfars-warehouse` / `alfars-lab` | Move `FactorDefinition`, `FactorRelease`, `FactorCandidate`, `FactorRevisionChain`, `UniverseSelectionDecl`, `derive_research_scope_id`, and alias projection into L3 `alfars-warehouse` (with shared identity traits/IDs remaining in L0b `alfars-contracts`); all 5 allowlisted crates migrate; allowlist reaches `[]`; delete `legacy/factor_warehouse.rs`. |
| `legacy::registry` | L3 `alfars-warehouse` / `alfars-lab` | Move `FactorRegistry`, `FactorContract`/`CheckedFactorContract`, `GateEvidence`, `FactorReservation`, admission/maintenance verdicts, and `CsPipelineDecl` into L3 `alfars-warehouse` / `alfars-lab`; retire `alfars/tests/e2e_paper_dual_control.rs` legacy import; allowlist reaches `[]`; delete `legacy/registry.rs`. |
| `legacy::qcut` | L2 `alfars-portfolio` / `alfars-executor` / `alfars-diag` | Relocate `QcutLabels` / `QcutRule` / `FactorFormationPolicy` provenance carriers and `FactorWeightMatrix` / `signed_top_bottom_*` weight formation into L2 `alfars-portfolio` / `alfars-executor` (or `alfars-diag` for diagnostic quantile evidence) calling `alfars_expr::kernels::cs::cs_qcut` for binning; retire `alfars-book` test helper imports; allowlist reaches `[]`; delete `legacy/qcut.rs`. |
| **Entire `legacy/` tree** | N/A | When all 3 submodules reach empty allowlists `[]`, remove `crates/alfars-expr/src/legacy.rs`, remove `alfars_expr::legacy::*` and `crates/alfars-expr/src/legacy` entries from `tools/policy.toml`, remove `"alfars-expr"` from `"alfars_data::legacy::research"` in `tools/policy.toml`, and delete this document. |
