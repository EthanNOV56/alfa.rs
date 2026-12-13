# `alfars-risk` Architecture

> Layer: **L2 Pure-Compute Risk Modeling Plane (`alfars-risk`, Depth 0 Allocation Root — 100% Legacy-Free!)** · Governing ADR: [ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md) (**Implemented — Stages 1–3 Complete**) · Amended by [ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md) (**`legacy::book_compat` 100% retired & deleted in Stage 1**)
> Scope: **Living implemented architecture & boundaries** — behavioral specifications (`docs/developer/specifications/l2/alfars-risk/`) and algorithm design notes (`docs/developer/algorithms/l2/alfars-risk/`) live alongside this architecture document (see [`specifications/`](../../../specifications/README.md) and [`algorithms/`](../../../algorithms/README.md)).
>
> **Milestone Update ([ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md) Stage 1)**: Following `DEBT-081` absorption in [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md) and deletion of dead `MeasurementInput::Risk` in [ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md) Stage 1, **`alfars_risk::legacy::book_compat` (`crates/alfars-risk/src/legacy.rs` and `crates/alfars-risk/src/legacy/book_compat.rs`) and its `tools/policy.toml` allowlists have been 100% retired and deleted**, making `alfars-risk` (`13` `src/` + `1` `tests/` = `7,449` LOC) the workspace's **first 100% legacy-free L2 crate**.

## Purpose & Responsibility Boundaries

- **Owns (Implemented Architecture — ADR-012)**:
  - Minimal pure-compute risk error taxonomy (`error`: pruned `RiskError` with `InvalidInput` and `ComputationFailed`, zero internal dependencies, zero registry/approval/price-feed variants).
  - Symmetric matrix spectral regularization, conditioning, and effective-rank analytics (`spectral`: `project_psd_in_place`, `condition_number`, `shrink_off_diagonal`, `effective_rank_eigen`).
  - Ex-ante portfolio risk attribution (`attribution`: `portfolio_variance`, `portfolio_vol`, `marginal_risk_contribution`, `risk_contributions`).
  - Ex-ante covariance estimation, unified dense/compact views, masked-window covariance slicing/dispatch, and workspace sizing (`cov`: `RiskModelId`, validated row-major `CovarianceMatrix`, `LedoitWolfDeclaration`, `CovarianceView`, `CompactCovarianceView`, `CovarianceRef<'a>`, `LowRankCovariance` factorization $\Sigma = \operatorname{diag}(d) + B^\top B$, unified $O(TN)$ dense/compact Ledoit-Wolf and complete-case 4-row-blocked/SPD pairwise, EWMA, diagonal, and masked estimators in `cov::{dense, masked}` with $O(T^3)$ thin-SVD PSD projection & $O(N^3/6)$ Cholesky PSD verification in `spectral`, [ADR-025](../../../decisions/ADR-025-akshare-first-class-source-alpha-zoo-and-engine-perf.md), `dense_lw_workspace_bytes`, `compact_lw_workspace_bytes`).
  - Configurable cross-sectional style-factor modeling and pure-style diagnostic portfolios (`styles`: unified cross-sectional winsorization & standardization via `ExposurePreprocessDeclaration`, `StyleExposureInput`, `StyleExposureView`; descriptor- and timezone-configurable `StyleDescriptorKind` + `MarketTz` daily style engine with explicit built-in `StyleModelPreset::AsiaBarra7` preset on `DailyStyleDeclaration` / `DailyStyleReport`; and dynamic $K$-factor WLS-SVD `PureStylePortfolioReport`).
- **Does NOT own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Ex-post performance analytics & VaR/coverage backtesting** → owned strictly by Depth-4 L2 `alfars-diag` (**Invariant I-08**: `alfars-risk` produces ex-ante estimates and attribution only; it never self-validates realized vs. predicted risk).
  - **Portfolio weight optimization & allocation solvers** → owned strictly by L2 `alfars-book` (linearly constrained convex QP, exact KKT, ERC/RiskBudget, heuristic allocation, and single-section prep) and L2 `alfars-portfolio` (multi-sleeve netting).
  - **Factor expression DSL & cross-sectional panel residualization** → owned by L2 `alfars-expr` (which depends on L1 `alfars-data` read views).
  - **Live operational risk controllers, circuit breakers, pre-trade order gates, stress-governance state, or `RwLock` model registries** → zero-caller control-plane shells (`breaker`, `capacity`, `governance`, `layered`, `pretrade`, `stress`, `RiskController`, `RiskService`) are deleted directly rather than carried inside an L2 pure-compute crate.
  - **T3 execution market-impact micro-EWMA** → owned by L2 `alfars-executor`.
  - **L1 market-data storage, Parquet I/O, or `alfars_data::legacy::*` types** → owned by L1 `alfars-data` (`alfars-risk` exits `alfars-data` completely from both production and dev dependencies and exits `tools/policy.toml`'s `"alfars_data::legacy::research"` allowlist).
  - **SHA-256 & canonical JSON hashing** → owned by L0a `alfars-core` (`Sha256Sink`, `canonical_json_to_vec`, `codec::json`), eliminating direct `sha2` and `serde_json` from `alfars-risk`.
  - **Downstream book/diagnostics DTOs (`ConstraintDecl*`, `PortfolioBudget`, `Exposure`, `RiskAssessment`)** → temporarily quarantined under policy-guarded `alfars_risk::legacy::book_compat` until `alfars-book` and `alfars-diag` ADRs absorb or retire them (explicitly **not** sunk into L0b `alfars-contracts`).
  - **Reserved for Future ADRs (explicitly out of ADR-012 scope)**:
    - `resolve_group_risk_budgets` (future `alfars-book` ADR).
    - `DEBT-081` constraint DTO migration (`ConstraintDecl*`, `PortfolioBudget`, `Exposure`) from `legacy::book_compat` → `alfars-book`.
    - `RiskAssessment` / `RiskModelId` retirement or relocation in `alfars-diag`.
    - `alfars-data::legacy::research::{daily_styles*, pit_neutral_snapshots}` drainage.
    - Duplicate `norm_inv` in `alfars-lab` / `alfars-diag` → L0 `alfars-finmath`.

## Pre-ADR-012 Baseline vs. Implemented Architecture (Stages 1–3 Complete)

> **Status**: `ADR-012` is **Accepted / Implemented (Stages 1–3 Complete)**. The left column records the verified pre-ADR-012 baseline (`crates/alfars-risk` at commit `b7bdb1f`); the right column records the verified final implemented state across Stages 1a–3.

| Dimension | Pre-ADR-012 Baseline (Verified, `b7bdb1f`) | Implemented Architecture (ADR-012 — Stages 1–3 Complete) |
|---|---|---|
| **Crate Footprint & Layout** | `18` `src/` files / **`6,755 LOC`** (`4,092` prod + `2,663` unit-test) + `2` `tests/*.rs` (`459 LOC`: `cov_estimators.rs`, `decision_facts.rs`) = **`7,214 LOC`**; `2` `#[path]` test attachments; `~929` prod LOC of zero-caller control shells. | **`15` `src/` files / `6,978 LOC`** (`4,123` prod + `2,855` unit-test) + **`1` `tests/*.rs`** (`public_api_contract.rs`, **`607 LOC`**) = **`7,585 LOC`** (**`0` `mod.rs`**, **`0` `pub use *`**, **`0` `#[path]`**); `~929` prod LOC of dead shells + `tests/{decision_facts, cov_estimators}.rs` deleted; 6 primitives absorbed (`-85 LOC` in `alfars-book/src`, `-113 LOC` in `alfars-lab/src`). |
| **Internal Module Graph** | **5-module core SCC** (`{error, model, report, service, style_neutral_risk}`) + crate-root hub cycle (`{lib, breaker, constraints}` via `super::RiskDecision`). | **Strict acyclic 6-domain core DAG (`0` cycles)**: `error` ← `{spectral, attribution, styles}`; `{error, spectral}` ← `cov`; `core` ← `legacy::book_compat`. |
| **L1 Dependencies & Allowlists** | Zero L1 prod deps, **but** `[dev-dependencies] alfars-data[test-support]` forced `"alfars-risk"` onto `tools/policy.toml`'s `legacy_quarantine."alfars_data::legacy::research"` allowlist. | **Complete Zero-L1 Exit**: `0` `alfars-data` (prod and dev), `0` `alfars-persistence`, **`0` legacy allowlists** (`"alfars-risk"` removed from `alfars_data::legacy::research`). |
| **Cargo Dependency Profile** | **`8` prod deps** (`alfars-contracts`, `alfars-core`, unused `chrono`, `nalgebra`, `ndarray`, `serde`, `serde_json`, `sha2`) + **`3` dev deps** (`alfars-data[test-support]`, unused `approx`, unused `proptest`). | **`4` prod deps** (`alfars-core`, `alfars-contracts`, `nalgebra`, `serde`) + **`0` dev deps** (`sha2`/`serde_json` converged onto L0a `Sha256Sink`/`canonical_json_to_vec`; `ndarray` replaced by validated `Vec<f64>` in `CovarianceMatrix`; `nalgebra` removed completely from `crates/alfars-lab/Cargo.toml`). |
| **Quarantine & Service Layer** | Downstream DTOs (`ConstraintDecl*`, `PortfolioBudget`, `Exposure`, `RiskAssessment`) exported at crate root; `!Send + !Sync` `RiskService` `RwLock<HashMap>` registry + `9` stateless `impl RiskService` methods (`7+` `unused_self`). | `legacy::book_compat` quarantined in `tools/policy.toml` (allowlist `["alfars", "alfars-book", "alfars-diag", "alfars-lab"]`, `0` root re-exports, `0` core back-edges, `legacy_forbid_inherent_impls` across all 18 core nominal types; `RiskModelId` stays in core `cov`); `RiskService` dissolved into pure stateless domain functions. |
| **Style Engine & LW Numerics** | `daily_styles.rs` & `pure_styles.rs` hardcoded `const NAMES: [&str; 7]`, `const K: usize = 7`, and A-share market close; dense `ledoit_wolf_covariance` used naive $O(TN^2)$ `beta_raw` triple loop. | Configurable `StyleDescriptorKind` (`as_str`/`parse`, `NonlinearSize => Size` validation), configurable `MarketTz`, built-in **`AsiaBarra7`** preset (`DailyStyleDeclaration::asia_barra7()`, `Default` + `#[serde(default)]`), dynamic $K$-factor WLS-SVD; unified exact $O(TN)$ dense/compact Ledoit-Wolf math + `CovarianceRef<'a>`. |
| **Safety, Lints & Test Seams** | `#![forbid(unsafe_code)]`, not in `[strict_lint_ratchet]`; `4` prod `.expect()`, `1` bare `#[allow(dead_code)]`, `7+` `unused_self`, `3` unused deps; `#[cfg(test)] pub use pinning_reference` broke `cargo test -p alfars-book --lib`. | `#![forbid(unsafe_code)]` + locked in **`[strict_lint_ratchet]` (7/7 lints, `7/21` crates)**; `0` prod `.unwrap()`/`.expect()`/bare `#[allow]`/`unused_self`; broken `alfars-book` `pinning_reference` seam resolved. |
| **Offline CI, Oracles & Python Surface** | All `51` `--lib` tests omitted from `Makefile`/CI (`18` hit private local TuShare lake + broken `.venv/bin/python` paths); `cov_and_neutralize_oracle.py` missing; `test_pure_style_portfolios.py` broken; missing `__repr__` on 5 risk PyO3 classes, missing `LedoitWolfDeclaration` validation, 2 `.pyi` union omissions, bare `#[allow]`. | **`35` offline `--lib`** + **`4` `public_api_contract`** Rust tests (`0.02s`), **`3` offline `test_pure_style_portfolios.py`**, and independent pure-NumPy **`py-alfars/tests/oracles/cov_and_neutralize_oracle.py`** (`14` oracle tests in `test_human_oracles.py`, verified with `scipy`/`sklearn`/`lightgbm`/`clarabel` blocked) gated in `Makefile` & CI; 3-place Python surface synced (`alfars.estimate_covariance`, configurable `DailyStyleDeclaration`, dynamic-$K$ reports, `LedoitWolfDeclaration` validation, `__repr__` on all 5 risk classes, 2 `.pyi` union fixes). |

## Cross-Layer Seam: Zero-L1 Boundary (`alfars-risk` ↔ L0/L2/L3)

Under ADR-012, `alfars-risk` sits at **Depth 0 of the L2 allocation pipeline** with **zero production or dev dependencies on L1 (`alfars-data` or `alfars-persistence`)**. Market data and industry/style panels stay above `alfars-risk` and cross into L2 exclusively as L0b read-only trait views or borrowed numeric slices:

```text
[L3 Orchestration · alfars-lab]      [L2 Construction · alfars-book]      [L2 Ex-Post · alfars-diag]
  Loads market/style panels,           Consumes CovarianceRef<'a>,          Reads ex-ante risk outputs
  calls cov::masked & styles,          spectral conditioning,               (never flows back into
  calls spectral::effective_rank       ex-ante attribution &                ex-ante alfars-risk;
  (zero nalgebra in alfars-lab).       quarantined book_compat DTOs.        Invariant I-08).
            │                                     │                                  │
            │ Injects borrowed slices & L0b read-only trait views:                   │
            │  • DailyReturnView, DailyStyleInputView, DailyStyleObservationsView,   │
            │    DailyStyleProjectionView, IndustryMembershipView                    │
            │  • Masked return slices, symmetric matrices & weight slices            │
            ▼                                     ▼                                  ▼
[L2 Pure-Compute Ex-Ante Risk Plane · alfars-risk (Depth 0 · Zero L1 Deps · #![forbid(unsafe_code)])]
  error · spectral · attribution · cov (incl. cov::masked) · styles (configurable + AsiaBarra7 preset)
  (+ one-way policy-quarantined legacy::book_compat)
            │                                                       │
            │ (L0b read-only market views · MissingReason)          │ (Timestamp · TradingDate · MarketTz ·
            │                                                       │  Sha256Sink · canonical_json_to_vec · provenance)
            ▼                                                       ▼
[L0b alfars-contracts]                                     [L0a alfars-core]
```

## Implemented Core Topology (Rust 2024 Edition — ADR-012)

```mermaid
flowchart TB
    subgraph CORE["L2 Core · alfars-risk (Acyclic Rust 2024 DAG · Zero L1 Deps · #![forbid(unsafe_code)])"]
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

    leg_bc --> cov
```

```text
crates/alfars-risk/src/              # Implemented Rust 2024 Layout (15 files · 0 mod.rs · 0 pub use * · 0 #[path])
├── lib.rs                           # `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet, caller-backed exports, zero legacy root re-exports
├── error.rs                         # [Leaf · 0 internal deps] Pruned `RiskError` (`InvalidInput`, `ComputationFailed`)
├── spectral.rs                      # [→ error] `project_psd_in_place`, `condition_number`, `shrink_off_diagonal`, `effective_rank_eigen`
├── attribution.rs                   # [→ error] `portfolio_variance`, `portfolio_vol`, `marginal_risk_contribution`, `risk_contributions`
├── cov.rs                           # [→ {spectral, error}] `RiskModelId`, validated `Vec<f64>` `CovarianceMatrix`, `LedoitWolfDeclaration`, `CovarianceView`, `CompactCovarianceView`, `CovarianceRef<'a>`, unified O(TN) LW & workspace sizing façade
├── cov/
│   ├── dense.rs                     #   Dense O(TN) Ledoit-Wolf, pairwise PSD, EWMA pairwise PSD, diagonal variance, complete-case sample covariance
│   ├── compact.rs                   #   `CompactCovarianceView` centered-return representation sharing unified O(TN) LW math
│   └── masked.rs                    #   Masked-window covariance slicing, finite-observation counting & unified estimator dispatch (absorbed from `alfars-lab`)
├── styles.rs                        # [→ error] Configurable cross-sectional style-modeling façade & shared L0a hashing helpers
├── styles/
│   ├── preprocess.rs                #   Unified CS winsorize + z-score preprocessing (`ExposurePreprocessDeclaration`, `StyleExposureInput`, `StyleExposureView`)
│   ├── descriptors.rs               #   `StyleDescriptorKind` (`as_str`/`parse`), `StyleModelPreset::AsiaBarra7`, configurable `market_tz: MarketTz`, `DailyStyleDeclaration`, `DailyStyleReport`, `DailyStyleMissingReason`
│   └── pure_portfolios.rs           #   Dynamic K-factor WLS-SVD `PureStylePortfolioReport` (K = style_names().len())
├── legacy.rs                        # [Quarantine] Policy-guarded sink; zero core back-edges; zero inherent impls on core types
├── legacy/
│   └── book_compat.rs               #   Downstream DTOs (`ConstraintDeclId`, `ConstraintKind`, `GroupDecl`, `ConstraintDecl`, `PortfolioBudget`, `Exposure`, `RiskAssessment`) referencing core `RiskModelId`
└── tests.rs                         # [#[cfg(test)] only] Shared deterministic offline synthetic L0 `data_views` fixtures (zero L1 deps)
```

### Internal Acyclic Dependency Rules

- **Strict Core DAG (`0` cycles)**:
  - `error` has **0 internal dependencies** (pure leaf; pruning `UnknownModel(RiskModelId)` and `NoCoverage { model: RiskModelId, .. }` severs the baseline `error <-> model` cycle).
  - `spectral` → `error`; `attribution` → `error`; `styles` → `error`.
  - `cov` → `{spectral, error}` (covariance estimators delegate symmetric PSD projection directly to `spectral::project_psd_in_place`).
  - **Peer orthogonality**: `spectral ⊥ attribution ⊥ styles` and `attribution ⊥ cov ⊥ styles`.
- **One-Way Legacy Isolation**:
  - `legacy::book_compat` → Core `cov::RiskModelId` + L0 only. No core module may import `crate::legacy::*`.
  - `legacy/` is mechanically forbidden from defining inherent `impl` blocks on core `alfars-risk` types via `tools/policy.toml [architecture.legacy_forbid_inherent_impls]`.

## Core Module Boundaries & Visibility

| Module | Owns | Strictly Forbidden |
|---|---|---|
| **`error`** | Pruned `RiskError` (`InvalidInput`, `ComputationFailed`) | `UnknownModel`, `NoCoverage`, `UnregisteredModel`, `ApprovalRequired`, `PriceUnavailable`, L3 governance or storage errors |
| **`spectral`** | `project_psd_in_place`, `condition_number`, `shrink_off_diagonal`, `effective_rank_eigen` | Covariance estimation, market-view iteration, portfolio weights, `ndarray` |
| **`attribution`** | `portfolio_variance`, `portfolio_vol`, `marginal_risk_contribution`, `risk_contributions` | Weight optimization (`alfars-book`), ex-post return attribution (`alfars-diag`), `ndarray` |
| **`cov`** (`dense`, `compact`, `masked`) | `RiskModelId`, validated row-major `CovarianceMatrix` (`try_new`, `as_slice`, `get`), `LedoitWolfDeclaration`, `CovarianceView`, `CompactCovarianceView`, `CovarianceRef<'a>`, unified $O(TN)$ dense/compact Ledoit-Wolf, pairwise/EWMA/diagonal/complete-case/masked estimators, `dense_lw_workspace_bytes`, `compact_lw_workspace_bytes` | `ndarray`, direct `sha2`/`serde_json`, `RiskService` `RwLock` registry, `RiskModel`/`FixedRiskModel` trait boilerplate, naive $O(TN^2)$ `beta_raw` loops |
| **`styles`** (`preprocess`, `descriptors`, `pure_portfolios`) | Unified CS winsorize + z-score preprocessing (`ExposurePreprocessDeclaration`, `StyleExposureInput`, `StyleExposureView`), configurable `StyleDescriptorKind`, `StyleModelPreset::AsiaBarra7`, configurable `MarketTz`, `DailyStyleDeclaration`, `DailyStyleReport`, `DailyStyleMissingReason`, dynamic $K$-factor WLS-SVD `PureStylePortfolioReport` | Hardcoded `const K: usize = 7`, hardcoded A-share market close without `MarketTz`, `alfars-data` imports, direct `sha2`/`serde_json`, `#[cfg(test)]` cross-crate test-only re-exports (`pinning_reference`) |

## Configurable Style Engine & Built-In `AsiaBarra7` Preset

ADR-012 separates **general cross-sectional style-factor mathematics** from **market-specific factor conventions**:

1. **Configurable `StyleDescriptorKind` Subset & Ordering**:
   - `DailyStyleDeclaration` accepts any non-empty ordered list of `StyleDescriptorKind` values (`Size`, `NonlinearSize`, `Beta`, `Momentum`, `ResidualVolatility`, `Liquidity`, `BookToPrice`).
   - Validation rejects empty sets, duplicate kinds, or missing structural prerequisites (specifically, `NonlinearSize` requires `Size` because nonlinear size is orthogonalized against size).
2. **Configurable `MarketTz`**:
   - `DailyStyleDeclaration` carries `market_tz: MarketTz` (from L0a `alfars_core::time::MarketTz`) so timestamp alignment and session-close anchoring work cleanly across markets rather than assuming China Standard Time.
3. **Dynamic $K$-Factor WLS-SVD Pure Portfolios**:
   - `PureStylePortfolioReport` eliminates hardcoded `const K: usize = 7` and computes minimum-variance unit-exposure pure-style diagnostic portfolios dynamically for $K = \text{style\_names().len()}$ factors.
4. **Built-In `AsiaBarra7` Preset & Backwards-Compatible Defaults**:
   - The 7-factor A-share Barra specification (`[Size, NonlinearSize, Beta, Momentum, ResidualVolatility, Liquidity, BookToPrice]` paired with `MarketTz::AsiaShanghai`) is provided explicitly as `StyleModelPreset::AsiaBarra7` / `DailyStyleDeclaration::asia_barra7()`.
   - `DailyStyleDeclaration::default()` delegates to `asia_barra7()`, and the new `descriptors` and `market_tz` fields carry `#[serde(default)]` so existing serialized declarations deserialize identically.

## Policy-Quarantined `legacy::book_compat` Boundary (Why Not L0 Down-Sinking)

### First-Principles Layering Rationale

In `alfa.rs`, a refactored crate's `legacy/` module quarantines **active-caller types that logically belong to un-refactored sibling or downstream crates** until those crates undergo their own ADR decomposition. Sinking `ConstraintDecl*`, `PortfolioBudget`, `Exposure`, or `RiskAssessment` downward into L0b `alfars-contracts` merely to cut an edge out of `alfars-risk` is explicitly rejected: L0b must stay minimal and cross-layer ([ADR-007](../../../decisions/ADR-007-l0-core-contracts-decomposition.md)), never acting as a dumping ground for single-pipeline optimization or diagnostics schemas.

### Quarantined Submodule (`tools/policy.toml [architecture.legacy_quarantine]`)

| Legacy Submodule | Quarantined Responsibility | Zero-Duplication & Policy Rules | Exit Direction |
|---|---|---|---|
| `legacy::book_compat` | Downstream constraint & reporting DTOs: `ConstraintDeclId`, `ConstraintKind`, `GroupDecl`, `ConstraintDecl`, `PortfolioBudget`, `Exposure` (`DEBT-081` → `alfars-book`), and `RiskAssessment` (→ `alfars-diag`) | Allowlist strictly `["alfars", "alfars-book", "alfars-diag", "alfars-lab"]`; zero crate-root `pub use`; zero `core → legacy` back-edges; `legacy_forbid_inherent_impls` protecting core `alfars-risk` types | Absorb constraint DTOs into `alfars-book` (`DEBT-081`); retire or relocate `RiskAssessment` in `alfars-diag` |

`RiskModelId` intentionally remains in **core `cov`** because core `CovarianceView` carries `model: RiskModelId`; `legacy::book_compat::{Exposure, RiskAssessment}` import `RiskModelId` from core `cov`, guaranteeing zero `core → legacy` back-edges.

## Cross-Workspace Primitive Absorption (Replace-Don't-Append)

Six pure L2 risk primitives are vertically absorbed or converged in Stage 2, deleting original copies in `alfars-book` and `alfars-lab` in the same stage:

| # | Absorbed / Converged Capability | Replaced Location | Target Module in `alfars-risk` |
|---|---|---|---|
| **1** | **Masked-Window Covariance Slicing & Dispatch** (`~155 LOC`) | `alfars-lab/src/research_opt.rs` (shared with `live_predict.rs`) | `cov::masked` |
| **2** | **Symmetric PSD Projection, Condition Number & Off-Diagonal Shrinkage** (`~50 LOC` + 2 internal loops) | `alfars-book/src/solver.rs` + duplicate internal loops in `style_neutral_risk.rs` | `spectral` (`project_psd_in_place`, `condition_number`, `shrink_off_diagonal`) |
| **3** | **Spectral Effective Rank / Participation Ratio** (`~18 LOC`) | `alfars-lab/src/trial_ledger.rs` (**enables removing `nalgebra` from `crates/alfars-lab/Cargo.toml`**) | `spectral` (`effective_rank_eigen`) |
| **4** | **Ex-Ante Portfolio Risk Attribution** (`~45 LOC`) | `alfars-book/src/{erc.rs, solver.rs}` | `attribution` (`portfolio_variance`, `portfolio_vol`, `marginal_risk_contribution`, `risk_contributions`) |
| **5** | **Unified Dense/Compact Read-Only View & Workspace Sizing** (`~100 LOC`) | `alfars-book/src/{controls.rs, benchmark_neutral_qp.rs}` & `alfars-lab/src/controlled_opt_stream.rs` | `cov` (`CovarianceRef<'a>`, `dense_lw_workspace_bytes`, `compact_lw_workspace_bytes`) |
| **6** | **Exact $O(TN)$ Dense/Compact Ledoit-Wolf Convergence** | Naive $O(TN^2)$ `beta_raw` loop in `style_neutral_risk.rs` | `cov` (shared $O(TN)$ row-norm algebraic identity $\sum_t (\sum_i x_{ti}^2)^2$) |

### Explicitly Reserved vs. Rejected Scope

| Disposition | Items | Owning Crate / Follow-Up |
|---|---|---|
| **Reserved (Future ADRs)** | `resolve_group_risk_budgets`; `DEBT-081` constraint DTO migration (`legacy::book_compat` → `alfars-book`); `alfars-diag` `RiskAssessment`/`RiskModelId` retirement; `alfars-data::legacy::research::{daily_styles*, pit_neutral_snapshots}` drainage; duplicate `norm_inv` in `alfars-lab`/`alfars-diag` | `alfars-book`, `alfars-diag`, L1/L3 legacy drainage, L0 `alfars-finmath` |
| **Rejected (Out of `alfars-risk`)** | Portfolio weight solvers (ERC, RiskBudget, Black-Litterman, conic QP); ex-post tearsheets & VaR/coverage backtesting; factor expression DSL & panel CS residualization; T3 impact micro-EWMA | `alfars-book`, `alfars-diag` (Invariant I-08), `alfars-expr`, `alfars-executor` |

## Dependency Isolation, Disposition & Safety/CI Lockdown (Implemented)

### Dependency Profile (Pre-ADR-012 Baseline vs. Implemented ADR-012)

| Dependency Group | Pre-ADR-012 Baseline (`b7bdb1f`) | Implemented ADR-012 |
|---|---|---|
| **L1 Physical Plane Deps** | Dev `alfars-data[test-support]` (forces `"alfars-risk"` onto `alfars_data::legacy::research` allowlist) | **Removed completely (`0` L1 prod/dev deps, `0` legacy allowlists)** |
| **Unused / Redundant Prod Deps** | `chrono` (unused), `ndarray` (`CovarianceMatrix` only), `sha2` (direct hashing), `serde_json` (4 hashing calls) | **All 4 removed** (`ndarray` → validated `Vec<f64>`; `sha2`/`serde_json` → L0a `Sha256Sink`/`canonical_json_to_vec`) |
| **Core Math & Serialization Deps** | `nalgebra`, `serde` | `nalgebra` (shared L2 symmetric eigendecomposition / SVD; removed from `alfars-lab`), `serde` |
| **Dev Dependencies** | `alfars-data[test-support]`, `approx` (unused), `proptest` (unused) | **`0` dev dependencies** (deterministic offline synthetic L0 `data_views` fixtures) |
| **Permitted Workspace Prod Deps** | `alfars-core`, `alfars-contracts` | **`alfars-core`, `alfars-contracts` only** (**4 total prod deps**, **0 dev deps**) |

### Module & Item Disposition Summary

| Category | Modules / Items | Executed Action |
|---|---|---|
| **Direct Delete (`~910+` prod LOC + `tests/decision_facts.rs`)** | `breaker.rs`, `capacity.rs`, `governance.rs`, `layered.rs`, `pretrade.rs`, `stress.rs`, `RiskController`, `RiskState`, `InterventionOutcome`, `constraints::{evaluate, view_total, view_quantities, ConstraintStatus/Result/Evaluation/Violation}`, `model::{RiskModel, FixedRiskModel, RiskModelCapability, RiskModelDeclaration}`, `service::RiskService`, `report::PredictedRealizedDiff`, `style_neutral_risk::{ledoit_wolf_dense, diagonal_variance_dense}`, `StyleExposureView::input_fingerprint`, dead `RiskError` variants | Delete directly (zero external production callers); replace `RiskService` methods with pure stateless functions |
| **Quarantine (`legacy::book_compat`)** | `ConstraintDeclId`, `ConstraintKind`, `GroupDecl`, `ConstraintDecl`, `PortfolioBudget`, `Exposure`, `RiskAssessment` | Policy-guarded allowlist `["alfars", "alfars-book", "alfars-diag", "alfars-lab"]` + `legacy_forbid_inherent_impls`; `0` root re-exports; `0` `core → legacy` back-edges |
| **Core 6-Domain DAG + 6 Absorptions** | `error`, `spectral`, `attribution`, `cov/{dense, compact, masked}`, `styles/{preprocess, descriptors, pure_portfolios}` | Acyclic Rust 2024 tree (`0` `mod.rs`, `0` `pub use *`, `0` `#[path]`); absorb 6 risk primitives; configurable style engine + `AsiaBarra7` preset; unified $O(TN)$ LW |

### Safety Ratchet, Independent Oracle & Surface Lockdown (Verified)

1. **`#![forbid(unsafe_code)]` & 7/7 strict lint ratchet**: Retains `#![forbid(unsafe_code)]`, eliminates all `4` prod `.expect()`, `1` bare `#[allow(dead_code)]`, `7+` `clippy::unused_self`, and `3` `unused_crate_dependencies`, and locks `crates/alfars-risk/src/lib.rs` into `tools/policy.toml [strict_lint_ratchet]` (**7/7 lints**, **`7/21` workspace crates**).
2. **Offline Rust & Python CI coverage**: All 18 private-lake `--lib` tests replaced with deterministic in-memory synthetic L0 `data_views` fixtures (**`35` offline `--lib` tests + `4` `tests/public_api_contract.rs`**, `0.02s`), redundant `tests/cov_estimators.rs` deleted, broken `pinning_reference` seam moved to `alfars-book`, `py-alfars/tests/test_pure_style_portfolios.py` repaired (`3` offline tests), and all suites wired into `Makefile` and `.github/workflows/ci.yml`.
3. **Independent pure-NumPy/stdlib reference oracle**: Offline `py-alfars/tests/oracles/cov_and_neutralize_oracle.py` (zero `scipy`, zero `sklearn`, zero `alfars` runtime imports) cross-checks dense/compact $O(TN)$ Ledoit-Wolf, masked/pairwise/EWMA/diagonal covariance, PSD projection & effective rank, ex-ante risk attribution, discrete winsorization/z-score, and dynamic $K$-factor thin-QR WLS/OLS style neutralization across **`14` risk oracle tests in `test_human_oracles.py`** (verified under an import-blocked minimal-CI harness).
4. **Python surface cleanup (three-place sync)**: Exposes `alfars.estimate_covariance`, optional `descriptors` and `market_tz` parameters/properties on `DailyStyleDeclaration`, dynamic-$K$ `DailyStyleReport` & `PureStylePortfolioReport` reshaping, `LedoitWolfDeclaration` construction validation, `__repr__` on all 5 risk PyO3 classes, 2 `.pyi` union fixes, and reasoned lint attributes.

## Completed Migration Sequence (Stages 1a–3)

Full stage entry/exit criteria live in [ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md#staged-migration-plan):

1. **Stage 1a**: Direct-delete ~910+ prod LOC of 0-caller control shells & `tests/decision_facts.rs`, quarantine downstream DTOs in `legacy::book_compat` (`RiskModelId` in core `cov`), dissolve `RiskService`, migrate `CovarianceMatrix` off `ndarray` to validated `Vec<f64>`, converge hashing onto L0a `Sha256Sink`/`canonical_json_to_vec`, restructure into the acyclic 6-domain Rust 2024 DAG, and fix the `alfars-book` `pinning_reference` test seam.
2. **Stage 1b**: Generalize `styles` with configurable `StyleDescriptorKind` (`NonlinearSize => Size`), `MarketTz`, `AsiaBarra7` preset, and dynamic $K$-factor WLS-SVD; replace all 18 private-lake `--lib` tests with offline synthetic L0 `data_views` fixtures; drop 4 prod + 3 dev deps → **4 prod / 0 dev deps**; exit `alfars_data::legacy::research` allowlist; lock `alfars-risk` into `[strict_lint_ratchet]` (**7/7**, 7th crate).
3. **Stage 2**: Vertically absorb all 6 pure L2 risk primitives from `alfars-book` and `alfars-lab` (`Replace-Don't-Append`), remove `nalgebra` from `crates/alfars-lab/Cargo.toml`, and collapse dense LW `beta_raw` to the unified $O(TN)$ row-norm identity.
4. **Stage 3**: Deliver offline pure-NumPy `cov_and_neutralize_oracle.py`, clean up the 3-place Python risk surface & `test_pure_style_portfolios.py`, wire offline `alfars-risk --lib` and Risk Python tests into `Makefile` & CI, rewrite `docs/user-guide/optimization-and-risk.md`, and close out living docs.

## Architectural Invariants

- **Strict Acyclic Core DAG & Rust 2024 Layout**: `error` ← `{spectral, attribution, styles}`; `{error, spectral}` ← `cov`; `spectral ⊥ attribution ⊥ styles` and `attribution ⊥ cov ⊥ styles`; zero `core → legacy/` back-edges; `0` `mod.rs`, `0` `pub use *`, `0` `#[path]`.
- **Complete Zero-L1 Exit & 4-Dep Pure Core**: Depends strictly on `alfars-core`, `alfars-contracts`, `nalgebra`, and `serde` (`0` dev deps, `0` `alfars-data`, `0` `alfars-persistence`, `0` legacy allowlists, `0` direct `sha2`/`serde_json`/`ndarray`/`chrono`).
- **Ex-Ante Purity (Invariant I-08)**: Stateless ex-ante estimation, spectral conditioning, ex-ante risk attribution, and cross-sectional style modeling only — zero `RwLock`/`Mutex` registries, zero ex-post analytics (`alfars-diag`), zero portfolio weight solvers (`alfars-book`).
- **One-Way Policy-Guarded `legacy::book_compat` Quarantine**: Allowlist-locked (`["alfars", "alfars-book", "alfars-diag", "alfars-lab"]`), excluded from crate-root re-exports, forbidden from inherent `impl` blocks on core types, with `RiskModelId` retained in core `cov` (and zero L0b down-sinking).
- **Configurable Style Engine (`AsiaBarra7` Preset) & Unified $O(TN)$ Numerics**: Arbitrary valid `StyleDescriptorKind` subsets (`NonlinearSize => Size`), configurable `MarketTz`, dynamic $K$-factor WLS-SVD, `AsiaBarra7` as explicit default preset, and unified $O(TN)$ dense/compact Ledoit-Wolf shrinkage.
- **Panic-Safe `#![forbid(unsafe_code)]`, Oracle-Verified & CI-Gated**: Locked in `tools/policy.toml [strict_lint_ratchet]` (**7/7**, 7th crate), zero production `.unwrap()`/`.expect()`/bare `#[allow]`/`unused_self`, independently verified by offline pure-NumPy `cov_and_neutralize_oracle.py`, and running offline in `Makefile` & CI.
