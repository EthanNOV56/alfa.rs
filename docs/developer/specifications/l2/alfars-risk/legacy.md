# `alfars-risk::legacy` Quarantine Specification (Temporary · Deletion-Bound)

> **Status: RETIRED & 100% DELETED ([ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md) Stage 1)** — `ConstraintDecl*`/`PortfolioBudget`/`Exposure` were absorbed by `alfars-book` in [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md) (`DEBT-081`), and the final symbol `RiskAssessment` was retired with dead `MeasurementInput::Risk` in [ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md) Stage 1. Both `crates/alfars-risk/src/legacy.rs` and `crates/alfars-risk/src/legacy/book_compat.rs` (together with all `alfars_risk::legacy::book_compat` policy entries) have been **100% deleted**, making `alfars-risk` the workspace's **first 100% legacy-free L2 crate**. This document is retained strictly as a historical retirement record.
> Layer: **L2 Quarantine (`alfars-risk::legacy::book_compat` — Retired)** · Architecture: [alfars-risk.md](../../../architecture/modules/l2/alfars-risk.md) · Governing ADR: [ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md) / [ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md)

This temporary, deletion-bound specification defines the policy-guarded quarantine boundary for downstream optimization and diagnostics DTOs inside `alfars-risk` that retain active external callers (`alfars_risk::legacy::book_compat`), explains why these types remain quarantined rather than being sunk into L0b `alfars-contracts`, documents why `RiskModelId` stays in core `cov`, locks the mechanical CI rules in `tools/policy.toml`, and states the concrete retirement exit triggers.

---

## 1. Architectural Rationale: Why Quarantine Instead of L0b Down-Sinking

### 1.1 Why Downstream DTOs Are NOT Sunk into L0b `alfars-contracts`
In `alfa.rs`'s bottom-up refactoring discipline, a refactored crate's `legacy/` module quarantines **active-caller types that logically belong to un-refactored sibling or downstream crates** until those crates undergo their own ADR decompositions:
- `ConstraintDeclId`, `ConstraintKind`, `GroupDecl`, `ConstraintDecl`, `PortfolioBudget`, and `Exposure` are optimization constraint-assembly DTOs owned logically by downstream `alfars-book` (tracked under `DEBT-081` at `crates/alfars-book/src/constraints.rs:5`).
- `RiskAssessment` is an assessment report carrier referenced solely by downstream `alfars-diag` (`crates/alfars-diag/src/lib.rs:733`).
- Sinking single-pipeline optimization or diagnostics schemas downward into L0b `alfars-contracts` merely to sever a temporary dependency edge out of `alfars-risk` violates L0 minimalism ([ADR-007](../../../decisions/ADR-007-l0-core-contracts-decomposition.md)) and turns `alfars-contracts` into an unbounded schema magnet.

### 1.2 Why `RiskModelId` Remains in Core `cov`
- Core `alfars_risk::cov::CovarianceView` carries `pub model: RiskModelId`.
- Placing `RiskModelId` inside `legacy::book_compat` would force core `cov` to import from `crate::legacy::book_compat`, violating the non-negotiable **zero `core → legacy` back-edge** invariant.
- Keeping `RiskModelId` in core `cov` ensures a strictly one-way **`legacy → core`** dependency (`legacy::book_compat::{Exposure, RiskAssessment}` import `crate::cov::RiskModelId`).

---

## 2. Structural Isolation Invariants

1. **Strictly One-Way Dependency (`legacy → core`, Zero `core → legacy`)**:
   - `crates/alfars-risk/src/legacy/book_compat.rs` may import only `crate::cov::RiskModelId` and L0a `alfars_core::{ids::InstrumentId, time::Timestamp}` + `serde`.
   - **Zero** modules in core `alfars-risk` (`error`, `spectral`, `attribution`, `cov`, `styles`) may import `crate::legacy::*` (**0** entries in `tools/policy.toml [architecture.legacy_internal_seams]`).
2. **Zero Crate-Root Re-Exports**:
   - `crates/alfars-risk/src/lib.rs` MUST NOT `pub use` any symbol from `legacy::book_compat`. All allowlisted external callers import explicitly via `alfars_risk::legacy::book_compat::*`.
3. **Zero Inherent Core `impl` Blocks**:
   - `crates/alfars-risk/src/legacy/` MUST NEVER define inherent `impl <CoreType>` blocks for any core `alfars-risk` type, enforced mechanically by `tools/policy.toml [architecture.legacy_forbid_inherent_impls]`.
4. **Monotonic Shrinkage Only**:
   - No new types, fields, or behavior may be added to `legacy::book_compat`. Zero-caller sibling types (`PredictedRealizedDiff`, `ConstraintStatus`, `ConstraintResult`, `ConstraintEvaluation`, `ConstraintViolation`, `constraints::{evaluate, view_total, view_quantities}`) are deleted directly in Stage 1a rather than quarantined.

---

## 3. Quarantined `legacy::book_compat` Inventory (Verified Caller-Backed)

Every single `pub` type in `crates/alfars-risk/src/legacy/book_compat.rs` has verified active external callers across the allowlisted downstream crates:

```rust
use alfars_core::ids::InstrumentId;
use alfars_core::time::Timestamp;
use crate::cov::RiskModelId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ConstraintDeclId(pub u64);

impl ConstraintDeclId {
    pub const fn new(v: u64) -> Self {
        Self(v)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintKind {
    MaxPosition,
    MinPosition,
    MaxLeverage,
    MaxTurnover,
    CashFloor,
    MarginFloor,
    FactorExposure,
    Group,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GroupDecl {
    pub members: Vec<InstrumentId>,
    pub min_weight: Option<f64>,
    pub max_weight: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConstraintDecl {
    pub id: ConstraintDeclId,
    pub name: String,
    pub kind: ConstraintKind,
    pub target: f64,
    pub tolerance: Option<f64>,
    pub version: String,
    pub source: String,
    pub group: Option<GroupDecl>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PortfolioBudget {
    pub total: f64,
    pub allocations: Vec<(String, f64)>,
    pub leverage_limit: Option<f64>,
    pub turnover_limit: Option<f64>,
    pub version: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Exposure {
    pub model: RiskModelId,
    pub dimension: String,
    pub value: f64,
    pub at: Timestamp,
}

/// Ex-ante risk assessment carrier retained solely for `alfars-diag::MeasurementInput::Risk`.
/// Note: baseline dead ex-post field `predicted_vs_realized: Option<PredictedRealizedDiff>`
/// is deleted in Stage 1a alongside `PredictedRealizedDiff` (0 external callers; Invariant I-08).
#[derive(Debug, Clone, PartialEq)]
pub struct RiskAssessment {
    pub at: Timestamp,
    pub model: RiskModelId,
    pub total_risk: f64,
    pub systematic_risk: f64,
    pub specific_risk: f64,
    pub exposures: Vec<Exposure>,
    pub factor_contributions: Vec<(String, f64)>,
    pub r_squared: f64,
}
```

### Exact Caller Audit Table

| Symbol | Baseline Origin | Verified External Callers | Logical Future Owner |
|---|---|---|---|
| `ConstraintDeclId` (`new`) | `crates/alfars-risk/src/constraints.rs:9-14` | `crates/alfars-book/src/constraints.rs:12,156`, `crates/alfars-book/src/solver.rs:204`, `crates/alfars-book/src/tests.rs:223,226,236,673`, `crates/alfars-lab/src/scheduler.rs:8443,8446` | `alfars-book` (`DEBT-081`) |
| `ConstraintKind` | `crates/alfars-risk/src/constraints.rs:17-26` | `crates/alfars-book/src/constraints.rs:6,99-134`, `crates/alfars-book/src/tests.rs:223,228,238`, `crates/alfars-lab/src/scheduler.rs:8443,8448` | `alfars-book` (`DEBT-081`) |
| `GroupDecl` | `crates/alfars-risk/src/constraints.rs:30-34` | `ConstraintDecl.group`, `crates/alfars-book/src/constraints.rs:125-131`, `crates/alfars-lab/src/scheduler.rs:8443,8453` | `alfars-book` (`DEBT-081`) |
| `ConstraintDecl` | `crates/alfars-risk/src/constraints.rs:37-46` | `crates/alfars-book/src/lib.rs:69,202`, `crates/alfars-book/src/constraints.rs:6,74`, `crates/alfars-book/src/tests.rs:223,225,235`, `crates/alfars-lab/src/scheduler.rs:8443,8445` | `alfars-book` (`DEBT-081`) |
| `PortfolioBudget` | `crates/alfars-risk/src/constraints.rs:49-55` | `crates/alfars-book/src/lib.rs:69,203`, `crates/alfars-book/src/constraints.rs:6,75`, `crates/alfars-book/src/tests.rs:246,673`, `crates/alfars-lab/src/scheduler.rs:8443,8459` | `alfars-book` (`DEBT-081`) |
| `Exposure` | `crates/alfars-risk/src/model.rs:56-61` | `crates/alfars-book/src/constraints.rs:29,140`, `RiskAssessment.exposures` | `alfars-book` (`DEBT-081`) |
| `RiskAssessment` | `crates/alfars-risk/src/report.rs:16-26` | `crates/alfars-diag/src/lib.rs:733` (`MeasurementInput::Risk`) | `alfars-diag` (retire or relocate) |

> **Workspace Facade Note**: `crates/alfars/src/lib.rs:20` re-exports `pub use alfars_risk as risk;`, which is why `"alfars"` is included in the allowlist alongside `"alfars-book"`, `"alfars-diag"`, and `"alfars-lab"`.

---

## 4. Mechanical Policy Gates (`tools/policy.toml`)

Enforced mechanically by `tools/check_policy.py` on every `make check`:

```toml
[architecture.legacy_quarantine]
# Stage 1a: quarantine downstream DTOs strictly to verified callers
"alfars_risk::legacy::book_compat" = [
    "alfars",
    "alfars-book",
    "alfars-diag",
    "alfars-lab",
]

# Stage 1b (Zero-L1 Exit): remove "alfars-risk" from "alfars_data::legacy::research"

[architecture.legacy_forbid_inherent_impls]
"crates/alfars-risk/src/legacy" = [
    "CompactCovarianceView",
    "CovarianceMatrix",
    "CovarianceRef",
    "CovarianceView",
    "DailyStyleDeclaration",
    "DailyStyleMissingReason",
    "DailyStyleReport",
    "ExposurePreprocessDeclaration",
    "LedoitWolfDeclaration",
    "MaskedCovarianceEstimate",
    "MaskedCovarianceMethod",
    "PureStylePortfolioReport",
    "RiskError",
    "RiskModelId",
    "StyleDescriptorKind",
    "StyleExposureInput",
    "StyleExposureView",
    "StyleModelPreset",
]

[strict_lint_ratchet]
# Stage 1b: add "crates/alfars-risk/src/lib.rs" as the 7th locked workspace crate (7/7 lints)
```

---

## 5. Concrete Retirement Triggers & Exit Criteria

`crates/alfars-risk/src/legacy.rs` and `crates/alfars-risk/src/legacy/book_compat.rs` (together with the `alfars_risk::legacy::book_compat` allowlist and `legacy_forbid_inherent_impls` entries in `tools/policy.toml`) MUST be deleted in full once both downstream ADRs complete:

1. **Upcoming `alfars-book` ADR (`DEBT-081` Absorption)**:
   - Absorbs or retires `ConstraintDeclId`, `ConstraintKind`, `GroupDecl`, `ConstraintDecl`, `PortfolioBudget`, and `Exposure` inside `alfars-book` (`crates/alfars-book/src/{lib.rs, constraints.rs, solver.rs, tests.rs}`).
   - Updates `crates/alfars-lab/src/scheduler.rs:8442-8468` (`lane4_constraints_assembly_only`) to import constraint declarations directly from `alfars-book`.
2. **Upcoming `alfars-diag` ADR (`RiskAssessment` Retirement/Relocation)**:
   - Retires `MeasurementInput::Risk(RiskAssessment)` at `crates/alfars-diag/src/lib.rs:733` (zero constructors remain workspace-wide after `FixedRiskModel` deletion in ADR-012 Stage 1a) or relocates an ex-post diagnostics carrier into `alfars-diag`.
3. **Final Zero-Caller Verification**:
   - `rg "alfars_risk::legacy::book_compat" crates/` returns zero matches across `alfars`, `alfars-book`, `alfars-diag`, and `alfars-lab`.
