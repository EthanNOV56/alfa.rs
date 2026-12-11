# ADR-012: First-Principles L2 Pure-Compute Risk Modeling Plane (`alfars-risk`) Decomposition, Zero-L1 Exit, Configurable Style Engine & Legacy Quarantine

Status: Accepted / Implemented (Stages 1–3 Complete — amends [ADR-001](ADR-001-layered-rust-workspace.md), [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md), and [ADR-007](ADR-007-l0-core-contracts-decomposition.md); coordinates with [ADR-008](ADR-008-l1-data-plane-decomposition.md), [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md), [ADR-010](ADR-010-l2-pure-compute-expression-plane-decomposition.md), and [ADR-011](ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md))

## Problem

With L0 decomposed into three strict crates ([ADR-007](ADR-007-l0-core-contracts-decomposition.md)), L1 split into two independent planes (`alfars-data` under [ADR-008](ADR-008-l1-data-plane-decomposition.md) and `alfars-persistence` under [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md)), and the first two L2 crates decomposed (`alfars-expr` under [ADR-010](ADR-010-l2-pure-compute-expression-plane-decomposition.md) and `alfars-strat` under [ADR-011](ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md)), Route B refactoring (`alfars-expr → alfars-strat → alfars-risk → alfars-book → alfars-portfolio → alfars-executor → alfars-diag`) advances to Depth-0 **`crates/alfars-risk`** — the upstream root of the unidirectional L2 allocation pipeline (`alfars-risk → alfars-book → alfars-portfolio → alfars-executor`).

A first-principles baseline audit of `crates/alfars-risk` (**18 `src/` files / 6,755 LOC** comprising `4,092` production + `2,663` unit-test LOC, plus **2 `tests/*.rs` files / 459 LOC** = **7,214 Rust LOC**; `2` `#[path]` test attachments at `compact_covariance_tests.rs` and `projected_daily_tests.rs`) exposes five structural defects:

1. **Internal dependency cycle collapse**:
   - Five core modules (`error`, `model`, `report`, `service`, `style_neutral_risk`) form a **5-module strongly connected component (SCC)**, paired with a crate-root hub cycle (`{lib, breaker, constraints}`) coupled via `super::RiskDecision`.
   - Two test files (`compact_covariance_tests.rs` and `projected_daily_tests.rs`) are wired via non-standard `#[path = "..."]` attributes instead of clean Rust 2024 module boundaries.
2. **~910+ production LOC of zero-caller control-plane shells & pseudo-stateful `RiskService`**:
   - Six entire control-plane shell modules (`breaker.rs`, `capacity.rs`, `governance.rs`, `layered.rs`, `pretrade.rs`, `stress.rs`), crate-root controller state (`lib.rs::{RiskController, RiskState, InterventionOutcome}`), unused constraint evaluators (`constraints::{evaluate, view_total, view_quantities, ConstraintStatus, ConstraintResult, ConstraintEvaluation, ConstraintViolation}`), dead model-registry abstractions (`model::{RiskModel, FixedRiskModel, RiskModelCapability, RiskModelDeclaration}`, `service::RiskService`'s `RwLock<HashMap<RiskModelId, Box<dyn RiskModel>>>` registry — which is `!Send + !Sync`, carries `#[allow(dead_code)]`, and silently recovers from `PoisonError`), unused report/helper code (`report::PredictedRealizedDiff`, `style_neutral_risk::{ledoit_wolf_dense, diagonal_variance_dense}`, `StyleExposureView::input_fingerprint`), dead `RiskError` variants (`UnregisteredModel`, `ApprovalRequired`, `UnknownModel`, `NoCoverage`, `PriceUnavailable`), and `tests/decision_facts.rs` have **zero external production callers**.
   - Nine stateless `impl RiskService` methods spread across four source files never read `self` (`7+` `clippy::unused_self` violations); every external production caller simply constructs an empty `RiskService::new()`.
3. **Misplaced downstream DTOs, dependency bloat & L1 dev-dependency leakage**:
   - Active-caller DTOs belonging logically to un-refactored downstream crates still live in `alfars-risk` (`ConstraintDeclId`, `ConstraintKind`, `GroupDecl`, `ConstraintDecl`, `PortfolioBudget`, `Exposure` belong to `alfars-book`; `RiskAssessment` belongs to `alfars-diag`).
   - `crates/alfars-risk/Cargo.toml` carries **8 production dependencies** (`alfars-contracts`, `alfars-core`, unused `chrono`, `nalgebra`, `ndarray` [used solely in `CovarianceMatrix::{new, matrix}`], `serde`, `serde_json` [used only in 4 production SHA-256 hashing helpers], `sha2`) and **3 dev dependencies** (`alfars-data[test-support]`, unused `approx`, unused `proptest`).
   - Although `alfars-risk` already enforces `#![forbid(unsafe_code)]` and has zero L1 production dependencies, `[dev-dependencies] alfars-data` forces `"alfars-risk"` onto `tools/policy.toml`'s `legacy_quarantine."alfars_data::legacy::research"` allowlist.
4. **Cross-workspace fragmentation of pure L2 risk primitives, $O(TN^2)$ Ledoit-Wolf waste & hardcoded 7-factor A-share style engine**:
   - Five pure L2 risk capabilities (**~368 LOC**) live outside `alfars-risk` across `alfars-book` and `alfars-lab`:
     - Masked-window covariance slicing, finite-observation counting, and unified estimator dispatch (`alfars-lab/src/research_opt.rs`, `~155 LOC`, shared with `live_predict.rs`).
     - Symmetric matrix PSD projection, condition number, and off-diagonal shrinkage (`alfars-book/src/solver.rs`, `~50 LOC`, duplicating two internal PSD loops in `style_neutral_risk.rs`).
     - Spectral effective rank / participation ratio (`alfars-lab/src/trial_ledger.rs`, `~18 LOC` — the sole remaining caller pulling `nalgebra` into `crates/alfars-lab/Cargo.toml`).
     - Ex-ante portfolio risk attribution (`portfolio_variance`, `portfolio_vol`, `marginal_risk_contribution`, `risk_contributions` in `alfars-book/src/{erc.rs, solver.rs}`, `~45 LOC`).
     - Unified dense/compact covariance read-only dispatch and risk workspace byte estimators (`alfars-book/src/{controls.rs, benchmark_neutral_qp.rs}` and `alfars-lab/src/controlled_opt_stream.rs`, `~100 LOC`).
   - Active `RiskService::ledoit_wolf_covariance` computes `beta_raw` via a naive $O(TN^2)$ triple loop instead of the exact $O(TN)$ row-norm algebraic identity $\sum_t (\sum_i x_{ti}^2)^2$ (~5,000× redundant operations at $N = 5000$), diverging from the compact estimator's math.
   - `daily_styles.rs` and `pure_styles.rs` hardcode `const NAMES: [&str; 7]`, `const K: usize = 7`, and A-share market-close assumptions rather than separating a descriptor- and market-configurable style-factor engine from a built-in `AsiaBarra7` preset.
5. **Lint debt, broken cross-crate test seam, omitted offline `--lib` CI, missing oracle & doc/surface drift**:
   - `alfars-risk` is omitted from `tools/policy.toml [strict_lint_ratchet]` and carries **4 production `.expect()`**, **1 bare `#[allow(dead_code)]`**, **7+ `clippy::unused_self`**, and **3 `unused_crate_dependencies`**.
   - `#[cfg(test)] pub use pure_styles::pinning_reference` is imported by `alfars-book` tests, breaking `cargo test -p alfars-book --lib`.
   - All **51 `--lib` tests** are excluded from `Makefile` and CI because 18 depend on a private local TuShare lake and broken `.venv/bin/python` paths; meanwhile `tests/cov_estimators.rs` duplicates inline unit tests.
   - `py-alfars/tests/oracles/cov_and_neutralize_oracle.py` cited in [`engineering-workflow.md`](../architecture/engineering-workflow.md) does not yet exist; `py-alfars/tests/test_pure_style_portfolios.py` is broken; the Python risk surface lacks `__repr__` on all 5 risk PyO3 classes, omits `LedoitWolfDeclaration` validation, carries 2 `.pyi` union omissions and bare `#[allow]` attributes, and exposes no lean Python covariance estimation helper.
   - Living docs have drifted: `docs/user-guide/optimization-and-risk.md` carries 4 factual errors, and workspace tables inaccurately list `nalgebra, ndarray` under "Isolated Heavy Deps" and misdescribe `pretrade.rs` as weight-box bounds.

## Decision

Decompose L2 `alfars-risk` into a **pure-compute, stateless, zero-L1-dependency, `#![forbid(unsafe_code)]` Ex-Ante Risk Modeling Engine** organized as an acyclic 6-domain Rust 2024 DAG (`error` ← `{spectral, attribution, styles}`; `{error, spectral}` ← `cov`; `core` ← `legacy::book_compat`), achieving a complete zero-L1 exit (**4 prod / 0 dev deps**, zero legacy allowlists), absorbing six cross-workspace risk primitives (`Replace-Don't-Append`), generalizing the cross-sectional style engine around a configurable descriptor/timezone core with a built-in **`AsiaBarra7`** preset, locking `alfars-risk` as the **7th** `[strict_lint_ratchet]` crate, restoring full offline `--lib` CI coverage alongside an independent pure-NumPy reference oracle (`cov_and_neutralize_oracle.py`), and cleaning up the Python surface and living docs.

### 1. Pure-Compute Ex-Ante Risk Plane, Strict 0-Caller Deletion & `RiskService` Dissolution (D1)

- **Narrow, authoritative plane identity**:
  - `alfars-risk` is Depth 0 of the unidirectional L2 allocation pipeline (`alfars-risk → alfars-book → alfars-portfolio → alfars-executor`), owning strictly pure-compute, stateless, **ex-ante** risk estimation (dense, compact, masked, pairwise, EWMA, diagonal covariance), symmetric matrix spectral regularization and conditioning, ex-ante portfolio risk attribution, and cross-sectional style-factor modeling and pure-style WLS-SVD portfolios.
- **Direct-delete ~910+ production LOC of zero-external-caller control-plane shells**:
  - Delete `breaker.rs`, `capacity.rs`, `governance.rs`, `layered.rs`, `pretrade.rs`, `stress.rs`, `lib.rs::{RiskController, RiskState, InterventionOutcome}`, `constraints::{evaluate, view_total, view_quantities, ConstraintStatus, ConstraintResult, ConstraintEvaluation, ConstraintViolation}`, `model::{RiskModel, FixedRiskModel, RiskModelCapability, RiskModelDeclaration}`, `service::RiskService` (`RwLock<HashMap>` registry), `report::PredictedRealizedDiff`, `style_neutral_risk::{ledoit_wolf_dense, diagonal_variance_dense}`, `StyleExposureView::input_fingerprint`, dead `RiskError` variants (`UnregisteredModel`, `ApprovalRequired`, `UnknownModel`, `NoCoverage`, `PriceUnavailable`), and `tests/decision_facts.rs`.
- **Dissolve pseudo-stateful `RiskService`**:
  - Replace the 9 stateless `impl RiskService` methods across 4 files with pure stateless free functions and domain methods across `cov` and `styles` — eliminating `RwLock`, `!Send + !Sync`, silent `PoisonError` recovery, and all `clippy::unused_self` violations.
- **Preserve Invariant I-08 (Ex-Ante vs. Ex-Post & Optimization Separation)**:
  - `alfars-risk` produces ex-ante risk estimates and ex-ante portfolio risk attribution only; ex-post performance analytics and VaR/coverage backtesting belong strictly to `alfars-diag`, and portfolio weight optimization (conic QP, ERC, RiskBudget, Black-Litterman) belongs strictly to `alfars-book`.

### 2. First-Principles `legacy::book_compat` Quarantine — Why Not L0 Down-Sinking (D2)

- **Workspace layering principle for `legacy/`**:
  - In a bottom-up crate refactoring, `legacy/` holds **active-caller types in a refactored crate that logically belong to un-refactored sibling or downstream crates** until those crates' own ADRs absorb or retire them.
  - Domain-specific downstream DTOs (`ConstraintDeclId`, `ConstraintKind`, `GroupDecl`, `ConstraintDecl`, `PortfolioBudget`, `Exposure` for `alfars-book`; `RiskAssessment` for `alfars-diag`) must **not** be blindly sunk downward into L0b `alfars-contracts` merely to sever a dependency edge: sinking downstream-specific schemas into L0 turns `alfars-contracts` into an unbounded dependency magnet, couples unrelated layers to optimization/reporting DTOs, and violates L0 minimalism ([ADR-007](ADR-007-l0-core-contracts-decomposition.md)).
- **Policy-guarded `alfars_risk::legacy::book_compat`**:
  - Quarantine `ConstraintDeclId`, `ConstraintKind`, `GroupDecl`, `ConstraintDecl`, `PortfolioBudget`, `Exposure` (tracked under `DEBT-081` for future `alfars-book` absorption) and `RiskAssessment` (future `alfars-diag` retirement/relocation) inside `crates/alfars-risk/src/legacy/book_compat.rs`, enforced by `tools/policy.toml`:
    - Per-crate allowlist locked strictly to `["alfars", "alfars-book", "alfars-diag", "alfars-lab"]`.
    - Zero crate-root `pub use` re-exports.
    - Zero `core → legacy` back-edges.
    - `[architecture.legacy_forbid_inherent_impls]` protecting core `alfars-risk` types.
- **Keep `RiskModelId` in core `cov`**:
  - Because core `CovarianceView` carries `model: RiskModelId`, keeping `RiskModelId` in core `cov` guarantees zero `core → legacy` back-edges; `legacy::book_compat::{Exposure, RiskAssessment}` reference core `RiskModelId`, preserving the strict one-way `legacy → core` direction.
- **Drop `ndarray` from core `CovarianceMatrix`**:
  - Replace `CovarianceMatrix::{new, matrix}` (`ndarray::Array2<f64>`) with a validated row-major `Vec<f64>` surface (`try_new(dim, data)` / `as_slice()` / checked `get(i, j)`), updating its only two external callers (`alfars-lab/src/scheduler.rs` and `alfars-book/src/solver.rs`).

### 3. Vertical Cross-Workspace Absorption (6 Primitives, Replace-Don't-Append) & Scope Boundaries (D3)

Absorb six pure L2 risk primitives vertically from `alfars-book` and `alfars-lab` and unify internal Ledoit-Wolf numerics, deleting the original duplicates in the same stage:

| # | Source Capability Replaced | Target Module in `alfars-risk` | Convergence Outcome |
|---|---|---|---|
| **1** | Masked-window covariance slicing, finite-observation counting & unified estimator dispatch (`alfars-lab/src/research_opt.rs`, `~155 LOC`, shared with `live_predict.rs`) | `cov::masked` | Single authoritative masked covariance slicing and estimator dispatch; eliminates risk estimation plumbing from L3 `alfars-lab` |
| **2** | Symmetric matrix spectral regularization & conditioning (`project_psd_in_place`, `condition_number`, `shrink_off_diagonal` in `alfars-book/src/solver.rs`, `~50 LOC`) + 2 duplicate internal PSD loops in `style_neutral_risk.rs` | `spectral` | Single audited symmetric eigendecomposition / conditioning kernel shared by `alfars-risk` and `alfars-book` |
| **3** | Spectral effective rank / participation ratio (`effective_rank_eigen` in `alfars-lab/src/trial_ledger.rs`, `~18 LOC`) | `spectral` | Enables **complete removal of `nalgebra` from `crates/alfars-lab/Cargo.toml`** |
| **4** | Ex-ante portfolio risk attribution (`portfolio_variance`, `portfolio_vol`, `marginal_risk_contribution`, `risk_contributions` in `alfars-book/src/{erc.rs, solver.rs}`, `~45 LOC`) | `attribution` | Authoritative ex-ante risk decomposition owned at Depth 0 and consumed cleanly by `alfars-book` |
| **5** | Unified dense/compact covariance read-only view & risk-owned workspace byte estimators (`alfars-book/src/{controls.rs, benchmark_neutral_qp.rs}` & `alfars-lab/src/controlled_opt_stream.rs`, `~100 LOC`) | `cov` (`CovarianceRef<'a>`, `dense_lw_workspace_bytes`, `compact_lw_workspace_bytes`) | Eliminates parallel dense vs. compact dispatch branches and centralizes memory-budget sizing in `alfars-risk` |
| **6** | Naive $O(TN^2)$ dense Ledoit-Wolf `beta_raw` triple loop (`crates/alfars-risk/src/style_neutral_risk.rs`) | `cov` (unified dense/compact LW math) | Collapses `beta_raw` to the exact $O(TN)$ algebraic identity $\sum_t (\sum_i x_{ti}^2)^2$ (~5,000× speedup at $N = 5000$) and guarantees dense/compact shrinkage parity |

- **Explicitly Reserved for Future ADRs (Preventing Scope Creep)**:
  - `resolve_group_risk_budgets` → future `alfars-book` ADR.
  - `DEBT-081` constraint DTO migration (`ConstraintDecl*`, `PortfolioBudget`, `Exposure`) out of `legacy::book_compat` → future `alfars-book` ADR.
  - `RiskAssessment` / `RiskModelId` retirement or relocation in `alfars-diag` → future `alfars-diag` ADR.
  - `alfars-data::legacy::research::{daily_styles*, pit_neutral_snapshots}` drainage → future L1/L3 legacy drainage ADR.
  - Duplicate `norm_inv` in `alfars-lab` / `alfars-diag` → convergence onto L0 `alfars-finmath`.
- **Explicitly Rejected from `alfars-risk`**:
  - Portfolio weight optimization solvers (ERC, RiskBudget, Black-Litterman, conic QP) → `alfars-book`.
  - Ex-post tearsheet analytics & VaR/coverage backtesting → `alfars-diag` (Invariant I-08).
  - Factor expression DSL & cross-sectional residualization over market panels → `alfars-expr` (which already depends on `alfars-data`).
  - T3 execution market-impact micro-EWMA → `alfars-executor`.

### 4. Complete Zero-L1 Exit, 4-Dep Pure Core, Offline CI & 7th Strict-Lint Crate (D4)

- **Minimal 4-prod / 0-dev Cargo dependency profile**:
  - Converge `crates/alfars-risk/Cargo.toml` to **4 production dependencies** (`alfars-core`, `alfars-contracts`, `nalgebra`, `serde`) and **0 dev dependencies** — dropping `chrono`, `ndarray`, `sha2`, `serde_json`, `alfars-data[test-support]`, `approx`, and `proptest`.
  - Converge all 4 SHA-256 and canonical-JSON hashing helpers onto L0a `alfars_core::codec::canonical_json::{Sha256Sink, canonical_json_to_vec}` (using `alfars_core::codec::json` in unit tests).
- **Complete Zero-L1 exit**:
  - Remove `"alfars-risk"` from `tools/policy.toml` `legacy_quarantine."alfars_data::legacy::research"` (**0 L1 production or dev dependencies**, **0 legacy allowlists**).
- **Hermetic offline tests & fixed cross-crate test seam**:
  - Replace all 18 private-lake `--lib` tests with deterministic offline in-memory synthetic L0 `data_views` test doubles; delete redundant `tests/cov_estimators.rs`; add `tests/public_api_contract.rs`; wire `cargo test -p alfars-risk --lib` into `Makefile` and `.github/workflows/ci.yml`.
  - Resolve the broken `#[cfg(test)] pub use pure_styles::pinning_reference` cross-crate import in `alfars-book` so `cargo test -p alfars-book --lib` builds cleanly.
- **7/7 Strict Lint Ratchet (`7/21` workspace crates)**:
  - Eliminate all **4 production `.expect()`**, **1 bare `#[allow(dead_code)]`**, **7+ `clippy::unused_self`**, and **3 `unused_crate_dependencies`**.
  - Lock `crates/alfars-risk/src/lib.rs` into `tools/policy.toml [strict_lint_ratchet]` (**7/7 required lints**, **7th** locked crate in the workspace) alongside existing `#![forbid(unsafe_code)]`.

### 5. Acyclic 6-Domain Rust 2024 DAG & Generalized Configurable Style Engine (`AsiaBarra7` Preset) (D5)

Break the 5-module core SCC (`{error, model, report, service, style_neutral_risk}`) and `{lib, breaker, constraints}` hub cycle into a strict acyclic Rust 2024 module tree (`0` internal cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`):

- **`error`** (leaf, `0` internal deps): pruned `RiskError` (`InvalidInput`, `ComputationFailed`).
- **`spectral`** (→ `error`): `project_psd_in_place`, `condition_number`, `shrink_off_diagonal`, `effective_rank_eigen`.
- **`attribution`** (→ `error`): `portfolio_variance`, `portfolio_vol`, `marginal_risk_contribution`, `risk_contributions`.
- **`cov`** (→ `{error, spectral}`): `RiskModelId`, validated row-major `CovarianceMatrix` (`try_new`, `as_slice`, `get`), `LedoitWolfDeclaration`, `CovarianceView`, `CompactCovarianceView`, `CovarianceRef<'a>`, unified dense/compact $O(TN)$ Ledoit-Wolf & pairwise/EWMA/diagonal/masked estimators (`cov::masked`), and workspace byte estimators (`dense_lw_workspace_bytes`, `compact_lw_workspace_bytes`).
- **`styles`** (→ `error`, shared L0a hashing): unified CS winsorize + z-score preprocessing (`ExposurePreprocessDeclaration`, `StyleExposureInput`, `StyleExposureView`), configurable descriptor engine (`StyleDescriptorKind`, `StyleModelPreset::AsiaBarra7`, configurable `market_tz: MarketTz` on `DailyStyleDeclaration` / `DailyStyleReport`, `DailyStyleMissingReason`), and dynamic $K$-factor WLS-SVD `PureStylePortfolioReport`.
- **`legacy::book_compat`** (→ Core `cov::RiskModelId` + L0 only): one-way policy-guarded quarantine (`ConstraintDeclId`, `ConstraintKind`, `GroupDecl`, `ConstraintDecl`, `PortfolioBudget`, `Exposure`, `RiskAssessment`; `0` `core → legacy`, `0` root re-exports, `legacy_forbid_inherent_impls`).

**Generalized Configurable Style Engine & Built-In `AsiaBarra7` Preset**:
- Decouple cross-sectional style construction and pure-style portfolio computation from any hardcoded market or factor count:
  - **Configurable descriptors**: `DailyStyleDeclaration` accepts any non-empty ordered subset of `StyleDescriptorKind` (`Size`, `NonlinearSize`, `Beta`, `Momentum`, `ResidualVolatility`, `Liquidity`, `BookToPrice`), validating structural dependencies (`NonlinearSize` requires `Size` to be present).
  - **Configurable market timezone**: `DailyStyleDeclaration` carries `market_tz: MarketTz` (from L0a `alfars_core::time::MarketTz`) so timestamp alignment and session-close anchoring are market-agnostic rather than hardcoded to China Standard Time.
  - **Dynamic $K$-factor WLS-SVD**: `PureStylePortfolioReport` removes hardcoded `const K: usize = 7` and operates dynamically over $K = \text{style\_names().len()}$ descriptors.
  - **Built-in `AsiaBarra7` preset with full serde compatibility**: The existing 7-factor A-share Barra specification (`[Size, NonlinearSize, Beta, Momentum, ResidualVolatility, Liquidity, BookToPrice]` + `MarketTz::AsiaShanghai`) is packaged as `StyleModelPreset::AsiaBarra7` / `DailyStyleDeclaration::asia_barra7()`, delegated by `DailyStyleDeclaration::default()` with `#[serde(default)]` so existing serialized declarations remain backwards compatible.

#### Implemented Topology (ADR-012 — Stages 1–3 Complete)

```mermaid
flowchart TB
    subgraph CORE["L2 Core · alfars-risk (Acyclic Rust 2024 DAG · Zero L1 Deps · #![forbid(unsafe_code)] · 7/7 Strict Lint Ratchet)"]
        err["error (Pruned RiskError · 0 Internal Deps)"]
        spec["spectral (project_psd_in_place · condition_number · shrink_off_diagonal · effective_rank_eigen)"]
        attr["attribution (portfolio_variance · portfolio_vol · marginal_risk_contribution · risk_contributions)"]
        cov["cov (RiskModelId · Vec CovarianceMatrix · CovarianceView · CompactCovarianceView · CovarianceRef · O(TN) LW · cov::masked · Workspace Sizing)"]
        sty["styles (CS Winsorize/Z-Score · Configurable StyleDescriptorKind · MarketTz · AsiaBarra7 Preset · Dynamic K-Factor WLS-SVD PureStylePortfolioReport)"]

        spec --> err
        attr --> err
        cov --> spec
        cov --> err
        sty --> err
    end

    subgraph LEGACY["alfars-risk::legacy (Policy-Quarantined · Allowlist: alfars/book/diag/lab · Zero Core Back-Edges)"]
        leg_bc["legacy::book_compat (ConstraintDeclId · ConstraintKind · GroupDecl · ConstraintDecl · PortfolioBudget · Exposure · RiskAssessment)"]
    end

    subgraph UP["Permitted Upstream Workspace Deps (Zero L1 alfars-data · Zero L1 alfars-persistence)"]
        l0b["L0b alfars-contracts (DailyReturnView · DailyStyleInputView · DailyStyleObservationsView · DailyStyleProjectionView · IndustryMembershipView · MissingReason)"]
        l0a["L0a alfars-core (Timestamp · TradingDate · MarketTz · Sha256Sink · canonical_json_to_vec · provenance)"]
    end

    leg_bc --> cov
    CORE --> l0b
    CORE --> l0a
    leg_bc --> l0a
```

### 6. Independent Offline Oracle, Python Surface Cleanup & Living Docs (D6)

- **Independent pure-NumPy/stdlib reference oracle (`cov_and_neutralize_oracle.py`)**:
  - Author offline **`py-alfars/tests/oracles/cov_and_neutralize_oracle.py`** using pure NumPy and Python stdlib only (zero `scipy`, zero `sklearn`, zero `alfars` imports), cross-checking dense and compact $O(TN)$ Ledoit-Wolf shrinkage, masked/pairwise/EWMA/diagonal covariance, symmetric PSD projection and effective rank, ex-ante risk attribution, and dynamic $K$-factor WLS-SVD pure-style neutralization, gated in `py-alfars/tests/test_human_oracles.py` and CI.
- **Python surface cleanup (three-place sync across `crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, `py-alfars/alfars/__init__.pyi`)**:
  - Expose a lean read-only Python covariance estimation helper.
  - Expose optional `descriptors` and `market_tz` parameters on `DailyStyleDeclaration`.
  - Fix `LedoitWolfDeclaration` validation, add `__repr__` across all 5 risk PyO3 classes, fix the 2 `.pyi` union omissions, remove bare `#[allow]` attributes in risk PyO3 bindings, and repair `py-alfars/tests/test_pure_style_portfolios.py`.
- **Living documentation synchronization**:
  - Rewrite `docs/user-guide/optimization-and-risk.md` (correcting all 4 factual errors) and close out living architecture docs and ADR-012 status upon Stage 3 completion.

### 7. Non-Negotiable Structural Invariants

1. **Strict Acyclic Core DAG & Rust 2024 Layout**: `error` ← `{spectral, attribution, styles}`; `{error, spectral}` ← `cov`; `spectral ⊥ attribution ⊥ styles` and `attribution ⊥ cov ⊥ styles`; zero `core → legacy/` back-edges; `0` `mod.rs`, `0` `pub use *`, `0` `#[path]`.
2. **Complete Zero-L1 Exit & 4-Dep Pure Core**: `alfars-risk` depends strictly on `alfars-core`, `alfars-contracts`, `nalgebra`, and `serde` (`0` dev deps, `0` `alfars-data`, `0` `alfars-persistence`, `0` `alfars_data::legacy::*` allowlists, `0` `ndarray`, `0` `chrono`, `0` direct `sha2`, `0` `serde_json`).
3. **Ex-Ante Purity & Invariant I-08**: `alfars-risk` computes stateless ex-ante risk estimates, spectral regularization, ex-ante portfolio attribution, and cross-sectional style exposures/pure portfolios only — zero `RwLock`/`Mutex` controller state, zero ex-post analytics (`alfars-diag`), zero portfolio weight optimization (`alfars-book`).
4. **First-Principles One-Way `legacy::book_compat` Quarantine**: Downstream DTOs (`ConstraintDecl*`, `PortfolioBudget`, `Exposure`, `RiskAssessment`) stay quarantined in `legacy::book_compat` (allowlist `["alfars", "alfars-book", "alfars-diag", "alfars-lab"]`, `0` root re-exports, `0` core back-edges, `legacy_forbid_inherent_impls`) rather than polluting L0b `alfars-contracts`; `RiskModelId` remains in core `cov`.
5. **Configurable Style Engine (`AsiaBarra7` Preset) & $O(TN)$ Ledoit-Wolf Parity**: `styles` supports arbitrary valid `StyleDescriptorKind` subsets (`NonlinearSize => Size`), configurable `MarketTz`, and dynamic $K$-factor WLS-SVD, with `AsiaBarra7` as the explicit default preset; dense and compact Ledoit-Wolf share the exact $O(TN)$ `beta_raw` formulation.
6. **Panic-Safe `#![forbid(unsafe_code)]`, 7/7 Strict Lint Ratchet, Offline CI & Independent Oracle**: `alfars-risk` retains `#![forbid(unsafe_code)]`, joins `tools/policy.toml [strict_lint_ratchet]` (**7/7**, 7th crate), carries zero production `.unwrap()`/`.expect()`/bare `#[allow]`/`unused_self`, runs full offline `--lib` + Python contract suites + pure-NumPy `cov_and_neutralize_oracle.py` in CI, and passes three-place Python surface sync.

## Alternatives Rejected

- **Sinking `ConstraintDecl*`, `PortfolioBudget`, `Exposure`, and `RiskAssessment` down into L0b `alfars-contracts` to eliminate `legacy::book_compat`**: Turns L0b into an unbounded schema magnet for optimization- and diagnostics-specific DTOs, violating L0 minimalism ([ADR-007](ADR-007-l0-core-contracts-decomposition.md)) solely to remove a temporary downstream edge. Quarantining them in `alfars_risk::legacy::book_compat` preserves L0 purity until `alfars-book` and `alfars-diag` ADRs absorb or retire them cleanly.
- **Placing `RiskModelId` inside `legacy::book_compat`**: Forces core `CovarianceView` to import from `legacy`, violating the strict zero `core → legacy` invariant. Keeping `RiskModelId` in core `cov` maintains a clean one-way `legacy → core` dependency.
- **Quarantining the ~910+ production LOC of control-plane shells (`breaker`, `capacity`, `governance`, `layered`, `pretrade`, `stress`, `RiskController`, `RiskService`) instead of deleting them**: Violates strict pre-release zero-caller disposition discipline, retains `!Send + !Sync` `RwLock` registry boilerplate and `PoisonError` recovery in an L2 pure-compute crate, and confuses L2 risk estimation with L3 live operational control.
- **Retaining `ndarray` solely for `CovarianceMatrix::{new, matrix}`**: Carries an entire multidimensional array dependency for two conversion call sites; a validated row-major `Vec<f64>` (`try_new`, `as_slice`, checked `get`) matches `CompactCovarianceView` and removes `ndarray` from `alfars-risk`.
- **Keeping `daily_styles` and `pure_styles` hardcoded to 7 A-share factors (`const K: usize = 7`) and CST close times**: Locks an L2 core risk engine to one market's factor slate and timezone. Separating configurable `StyleDescriptorKind` + `MarketTz` + dynamic $K$-factor WLS-SVD from the built-in `AsiaBarra7` preset delivers multi-market generality with full serde backwards compatibility.
- **Absorbing weight solvers (`ERC`/`RiskBudget`/`Black-Litterman`), ex-post analytics/VaR backtesting, factor DSL neutralization, or T3 execution micro-EWMA into `alfars-risk`**: Breaches Invariant I-08 and single-owner crate boundaries (`alfars-book`, `alfars-diag`, `alfars-expr`, `alfars-executor`).
- **Requiring `scipy`/`sklearn` for `cov_and_neutralize_oracle.py` or keeping private TuShare lake paths in `--lib` tests**: Prevents hermetic offline CI verification; pure-NumPy/stdlib oracles and synthetic in-memory L0 `data_views` doubles guarantee deterministic, network-free CI.

## Staged Migration Plan (Completed)

Implementation completed vertically across four stages (1a, 1b, 2, 3) following ratified Phase 0B specifications (`docs/developer/specifications/l2/alfars-risk/`) and algorithm design notes (`docs/developer/algorithms/l2/alfars-risk/`), keeping `make check` and `make test` green at every step:

| Stage | Scope | Entry Criteria | Exit Criteria |
|---|---|---|---|
| **Stage 1a: Dead-Code Deletion, `legacy::book_compat` Quarantine, `RiskService` Dissolution & Acyclic 6-Domain DAG** | Direct-delete ~910+ prod LOC of zero-caller shells (`breaker.rs`, `capacity.rs`, `governance.rs`, `layered.rs`, `pretrade.rs`, `stress.rs`, `RiskController`, `RiskState`, `InterventionOutcome`, dead `constraints` evaluators, `RiskModel`/`FixedRiskModel`, `RiskService`, `PredictedRealizedDiff`, dead dense helpers, `StyleExposureView::input_fingerprint`, dead `RiskError` variants) + `tests/decision_facts.rs`; quarantine active downstream DTOs (`ConstraintDecl*`, `PortfolioBudget`, `Exposure`, `RiskAssessment`) in `tools/policy.toml`-guarded `legacy::book_compat` (allowlist `["alfars", "alfars-book", "alfars-diag", "alfars-lab"]`, `0` root re-exports, `0` core back-edges, `legacy_forbid_inherent_impls`) while keeping `RiskModelId` in core `cov`; dissolve the 9 stateless `impl RiskService` methods into pure domain functions; migrate `CovarianceMatrix` from `ndarray` to validated row-major `Vec<f64>` (`try_new`, `as_slice`, `get`) across its 2 callers (`alfars-lab/src/scheduler.rs`, `alfars-book/src/solver.rs`); converge all 4 SHA-256 / JSON-hash helpers onto L0a `Sha256Sink`/`canonical_json_to_vec`; restructure into the acyclic 6-domain Rust 2024 layout (`0` cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`); fix broken `#[cfg(test)] pinning_reference` seam in `alfars-book`. | ADR-012 Phase 0A architecture, Phase 0B specs, and algorithm design notes ratified; baseline `make check` and `make test` green. | Zero 0-caller control shells; `RiskService` dissolved; `0` internal cycles / `0` `mod.rs` / `0` `#[path]` / `0` `pub use *`; `legacy::book_compat` verified by `check_policy.py`; `cargo test -p alfars-book --lib` builds cleanly; `make check` + `make test` green. |
| **Stage 1b: Zero-L1 Exit, Configurable Style Engine (`AsiaBarra7`), Offline `--lib` Revival & 7/7 Strict Lint Ratchet** | Generalize `styles` with configurable `StyleDescriptorKind` (`NonlinearSize => Size` validation), configurable `market_tz: MarketTz`, built-in `StyleModelPreset::AsiaBarra7` (`DailyStyleDeclaration::asia_barra7()`, `Default` + `#[serde(default)]`), and dynamic $K$-factor WLS-SVD `PureStylePortfolioReport`; replace all 18 private-lake `--lib` tests with deterministic offline synthetic L0 `data_views` doubles; delete redundant `tests/cov_estimators.rs`; add `tests/public_api_contract.rs`; drop `chrono`, `ndarray`, `sha2`, `serde_json`, `alfars-data[test-support]`, `approx`, `proptest` → **4 prod / 0 dev deps**; remove `"alfars-risk"` from `tools/policy.toml` `legacy_quarantine."alfars_data::legacy::research"`; eliminate all `4` prod `.expect()`, `1` bare `#[allow]`, `7+` `unused_self`, and `3` `unused_crate_dependencies`; lock `crates/alfars-risk/src/lib.rs` into `[strict_lint_ratchet]` (**7/7**, 7th locked crate) alongside `#![forbid(unsafe_code)]`. | Stage 1a merged and green. | `alfars-risk` has **4 prod deps / 0 dev deps**, **0 L1 deps**, **0 legacy allowlists**, **7/7 `[strict_lint_ratchet]`**; configurable `StyleDescriptorKind` + `MarketTz` + `AsiaBarra7` + dynamic $K$ tests green; `cargo test -p alfars-risk --lib` passes 100% offline; `make check` + `make test` green. |
| **Stage 2: Vertical Cross-Workspace Absorption (6 Primitives, Replace-Don't-Append) & $O(TN)$ LW Convergence** | Vertically absorb all 6 pure L2 risk primitives and delete original copies in the same stage: (1) `cov::masked` from `alfars-lab/src/research_opt.rs` (shared with `live_predict.rs`); (2) `spectral::{project_psd_in_place, condition_number, shrink_off_diagonal}` from `alfars-book/src/solver.rs` + deduplicate 2 internal PSD loops; (3) `spectral::effective_rank_eigen` from `alfars-lab/src/trial_ledger.rs` + **remove `nalgebra` from `crates/alfars-lab/Cargo.toml`**; (4) `attribution::{portfolio_variance, portfolio_vol, marginal_risk_contribution, risk_contributions}` from `alfars-book/src/{erc.rs, solver.rs}`; (5) `cov::{CovarianceRef<'a>, dense_lw_workspace_bytes, compact_lw_workspace_bytes}` from `alfars-book/src/{controls.rs, benchmark_neutral_qp.rs}` & `alfars-lab/src/controlled_opt_stream.rs`; (6) collapse naive $O(TN^2)$ dense LW `beta_raw` loop to the exact $O(TN)$ row-norm identity and unify dense/compact LW math. | Stage 1b merged and green. | Zero duplicate covariance slicing, PSD conditioning, effective rank, ex-ante attribution, or workspace sizing in `alfars-book`/`alfars-lab`; `nalgebra` removed from `crates/alfars-lab/Cargo.toml`; dense & compact $O(TN)$ LW parity verified; `make check` + `make test` green. |
| **Stage 3: Independent Pure-NumPy Oracle, Python Surface Cleanup, CI Wiring & Closeout** | Author offline pure-NumPy/stdlib `py-alfars/tests/oracles/cov_and_neutralize_oracle.py` (zero `scipy`/`sklearn`/`alfars` deps) and wire into `test_human_oracles.py` & CI; update Python surface in 3-place sync (lean read-only Python covariance estimation helper, optional `descriptors`/`market_tz` on `DailyStyleDeclaration`, fix `LedoitWolfDeclaration` validation, add `__repr__` to all 5 risk PyO3 classes, fix 2 `.pyi` unions, clean bare `#[allow]` in risk PyO3 bindings, repair `test_pure_style_portfolios.py`); wire `cargo test -p alfars-risk --lib` and offline Risk Python tests into `Makefile` & `.github/workflows/ci.yml`; rewrite `docs/user-guide/optimization-and-risk.md` (correcting all 4 factual errors) and close out living docs & ADR-012 status to Implemented. | Stage 2 merged and green. | `cov_and_neutralize_oracle.py`, `alfars-risk --lib`, offline Risk Python tests, and 3-place Python surface sync all green in `Makefile` & CI; `make check` + `make test` + `make demo` green; docs closed out. |

## Consequences

- **Expected Benefits**:
  - Completes `alfars-risk`'s exit from L1 (`0` `alfars-data` prod/dev deps, `0` `alfars_data::legacy::research` allowlist) and shrinks `crates/alfars-risk/Cargo.toml` to **4 prod / 0 dev deps** while removing `nalgebra` completely from L3 `alfars-lab`.
  - Eliminates the 5-module core SCC and crate-root hub cycle, removes **~910+ prod LOC** of zero-caller control-plane shells and `!Send + !Sync` `RiskService` boilerplate, and consolidates **~368 LOC** of fragmented risk primitives from `alfars-book` and `alfars-lab`.
  - Fixes a latent ~5,000× $O(TN^2) \to O(TN)$ Ledoit-Wolf bottleneck at $N = 5000$, generalizes the style engine across arbitrary descriptor subsets and market timezones with `AsiaBarra7` as the explicit built-in preset, locks `alfars-risk` as the **7th** 7/7 strict-lint crate, and adds hermetic offline `--lib` CI plus an independent pure-NumPy reference oracle.
- **Trade-offs & Risks**:
  - **Cross-crate import churn in `alfars-book`, `alfars-diag`, `alfars-lab`, and `alfars-py`**: Moving downstream DTOs into `legacy::book_compat`, dissolving `RiskService`, replacing `CovarianceMatrix` `ndarray` methods with validated `Vec<f64>`, and fixing the `pinning_reference` test seam touches callers across L2–L4 in Stage 1a; mitigated by single-workspace migration and policy-enforced quarantine allowlists.
  - **Deferred downstream drainage**: Keeping `ConstraintDecl*`, `PortfolioBudget`, `Exposure`, and `RiskAssessment` quarantined in `legacy::book_compat` defers their final relocation to the upcoming `alfars-book` and `alfars-diag` ADRs (preserving L0 minimalism at the cost of a bounded temporary quarantine).
  - **Expanded style-engine configuration surface**: Parameterizing `DailyStyleDeclaration` over `StyleDescriptorKind` and `MarketTz` requires strict validation (`NonlinearSize => Size`, non-empty descriptor set) and `#[serde(default)]` discipline to preserve `AsiaBarra7` backwards compatibility.

### Baseline vs. Final Verified Architectural Metrics (Stages 1–3 Complete)

| Metric | Pre-ADR-012 Baseline (Verified, `b7bdb1f`) | Final Implemented Architecture (ADR-012 — Stages 1–3 Complete) |
|---|---|---|
| `crates/alfars-risk` Footprint & Layout | `18` `src/` files (`6,755 LOC` = `4,092` prod + `2,663` unit-test) + `2` `tests/` (`459 LOC`) = **`7,214 LOC`**; `2` `#[path]` attachments; `~929` prod LOC dead 0-caller control shells | **`15` `src/` files** (`6,978 LOC` = **`4,123` prod** + **`2,855` unit-test**) + **`1` `tests/`** (`public_api_contract.rs`, **`607 LOC`**) = **`7,585 LOC`** (**`0` `mod.rs`**, **`0` `pub use *`**, **`0` `#[path]`**); `~929` prod LOC of 0-caller shells + `tests/{decision_facts, cov_estimators}.rs` deleted; 6 risk primitives absorbed (`-85 LOC` in `alfars-book/src`, `-113 LOC` in `alfars-lab/src`); configurable style engine & offline L0 test doubles added |
| Internal Module Graph | 5-module core SCC (`{error, model, report, service, style_neutral_risk}`) + `{lib, breaker, constraints}` hub cycle | **0 internal cycles** (strict 6-domain core DAG: `error` ← `{spectral, attribution, styles}`, `{error, spectral}` ← `cov`, plus one-way `legacy::book_compat` → `cov`) |
| Production & Dev Dependencies | **`8` prod deps** (`alfars-contracts`, `alfars-core`, unused `chrono`, `nalgebra`, `ndarray`, `serde`, `serde_json`, `sha2`) + **`3` dev deps** (`alfars-data[test-support]`, unused `approx`, unused `proptest`); allowlisted in `alfars_data::legacy::research` | **`4` prod deps** (`alfars-core`, `alfars-contracts`, `nalgebra`, `serde`), **`0` dev deps**; **Zero L1 prod/dev deps**, **0 legacy allowlists**, **0 direct `sha2`/`serde_json`/`ndarray`/`chrono`**; **`nalgebra` completely removed from `crates/alfars-lab/Cargo.toml`** |
| Quarantine, Style Engine & Numerics | Downstream DTOs mixed into core root; `RiskService` `!Send + !Sync` `RwLock` + 9 `unused_self` methods; hardcoded 7-factor A-share `daily_styles`/`pure_styles` (`K = 7`); naive $O(TN^2)$ dense LW `beta_raw` loop | `legacy::book_compat` quarantined in `tools/policy.toml` (allowlist `["alfars", "alfars-book", "alfars-diag", "alfars-lab"]`, `0` root re-exports, `0` core back-edges, `legacy_forbid_inherent_impls` on all 18 core nominal types; `RiskModelId` in core `cov`); pure stateless functions; configurable `StyleDescriptorKind` (`as_str`/`parse`) + `MarketTz` + `AsiaBarra7` preset + dynamic $K$-factor WLS-SVD; exact $O(TN)$ unified dense/compact LW math + `CovarianceRef<'a>` |
| Safety Ratchet, Oracles & Offline CI | `#![forbid(unsafe_code)]`, not in `[strict_lint_ratchet]`; `4` prod `.expect()`, `1` bare `#[allow]`, `7+` `unused_self`, `3` unused deps; broken `pinning_reference` seam in `alfars-book`; `51` `--lib` tests omitted from CI (`18` hit local lake); `cov_and_neutralize_oracle.py` missing; Python surface gaps & broken `test_pure_style_portfolios.py` | `#![forbid(unsafe_code)]` + **7/7 `[strict_lint_ratchet]`** (**`7/21`** locked crates); **0** prod `.unwrap()`/`.expect()`/bare `#[allow]`/`unused_self`; fixed `alfars-book` `pinning_reference` seam; **`35` offline `--lib` + `4` `public_api_contract` Rust tests** (`0.02s`), **`40` `test_human_oracles.py`** (incl. `14` pure-NumPy **`cov_and_neutralize_oracle.py`** tests, verified with `scipy`/`sklearn`/`lightgbm`/`clarabel` blocked), **`3` offline `test_pure_style_portfolios.py`** tests, and **`139 + 2` Python CI tests** (with `alfars.estimate_covariance`, configurable `DailyStyleDeclaration`, dynamic-$K$ reports, `LedoitWolfDeclaration` validation, `__repr__` on all 5 risk classes, and 3-place sync) |
