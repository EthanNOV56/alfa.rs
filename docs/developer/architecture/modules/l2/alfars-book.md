# `alfars-book` Architecture

> Layer: **L2 Pure-Compute Book Construction & Optimization Plane (`alfars-book`, Depth 1 Allocation Pipeline)** · Governing ADR: [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md) (**Implemented — Stages 1–3 Complete**)
> Scope: **Implemented living architecture & boundaries** — behavioral specifications live under [`docs/developer/specifications/l2/alfars-book/`](../../../specifications/l2/alfars-book/prep-and-heuristic.md) and algorithm design notes live under [`docs/developer/algorithms/l2/alfars-book/`](../../../algorithms/l2/alfars-book/prep-heuristic-and-qp-oracle.md).

## Purpose & Responsibility Boundaries

- **Owns (Implemented — ADR-013)**:
  - **Single-book asset weight construction ($s, \Sigma, \mathcal{C} \mapsto w^*$)** across two unified, pure-compute modes inside L2 Depth 1 (`alfars-risk → alfars-book → alfars-portfolio → alfars-executor`):
    - **Lightweight rule-based / heuristic allocation (`heuristic`)**: Top-K selection with `top_hold` hysteresis and rank-centered dollar-neutral weight construction (`SignalAllocation`, `signal_to_weights*`, `tie_break_hash`) — zero Clarabel and zero risk-model overhead for optimization-less `strat` and factor-layer backtests.
    - **Constrained convex optimization & risk budgeting (`prep`, `kkt`, `qp`, `controls`, `erc`)**:
      - Minimal error taxonomy (`error`: pruned `FeasibilityError` with `Declaration`, `InfeasibleSet`, `ResourceLimit`, `ConstraintConflict`, `ConstraintViolation`, zero internal dependencies).
      - Numerical projection & weight cleanup (`numerics`: `BOX_BOUND_TOL`, `safe_clamp`, unified `project_box_simplex`, `clean_numerical_zero_weights`).
      - Single-book metadata & relaxation records (`book`: metadata-only `Book`, `BookId`, `BookSource`, `SolveStatus`, `NumericalQualityMarkers`, `ConstraintViolation`, `ConstraintSource`, `ConstraintDeclId` absorbed from `alfars-risk`, `RelaxStep`, `RelaxEvent`, explicit `MarketTz` on `Book::verified_metadata`, L0a canonical hashing).
      - Single-section constraint & weight preparation (`prep`: `AlphaTransform`, `transform_alpha`, `DisqualifiedPolicy`, `pinned_disqualified_weight`, ADV box caps, active/pinned partitioning, `min_feasible_turnover`, `drift_weights_causal`, `apply_off_rebalance_hard_exits`, `should_rebalance_hysteresis`).
      - Exact KKT projection (`kkt`: `KktSolveParams`, `solve_kkt_section`, `solve_l1_capped_simplex`, and `pub(crate)` active-set minimum-position dust enforcement).
      - Linearly constrained convex QP (`qp`: `ClarabelSolverDeclaration`, sole workspace owner of `clarabel` with unified sorted-column CSC/settings/solve helpers using `ZeroConeT` + `NonnegativeConeT` strictly — **zero `SecondOrderConeT` cones**, `ResearchQpProblem`, `ResearchQpMode`, `ResearchQpCovariance` including exact auxiliary-$y$ `LowRank` diagonal-`P` formulation cutting QDLDL KKT factorization from $O(N^3)$ to $O(NK^2)$ for wide universes per [ADR-025](../../../decisions/ADR-025-akshare-first-class-source-alpha-zoo-and-engine-perf.md), `ResearchQpSolution`, `solve_research_qp`).
      - Generalized projected long-only controls (`controls`: dynamic $K = \text{styles.style\_names().len()} \ge 1$ and `styles.declaration().market_tz` `LongOnlyControls`, `ProjectedLongOnlyControlInput`, `LongOnlyControlOutput`, `solve_projected_long_only_controls`, and sole workspace owner of `amd` fill bounds).
      - Risk-budgeting & ERC (`erc`: Spinu Newton + Roncalli CCD `solve_risk_budget`, `RiskBudgetSolution`, plus hierarchical/group risk-budget resolution `resolve_group_risk_budgets`, `group_labels_row_from_ids`, `normalize_group_key`).
- **Clean Quantitative Pipeline Separation**:
  - `alfars-expr` (label-free factors & binning via `cs_qcut`) → `alfars-strat` (supervised alpha prediction & model-synthesis weights) → `alfars-risk` (ex-ante risk & style models) → **`alfars-book` (single-book asset weight construction: heuristic + convex optimization)** → `alfars-portfolio` (multi-book netting, capital conservation & rounding) → `alfars-executor` (T+1 fills, lot rules & market impact) → `alfars-diag` (read-only ex-post analytics).
- **Does NOT own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Ex-ante covariance estimation, symmetric spectral conditioning, ex-ante risk attribution, or cross-sectional style construction** → owned strictly by Depth-0 L2 `alfars-risk` ([ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md)).
  - **Multi-sleeve book netting, capital conservation, lot/share rounding, or portfolio deadzone rebalancing** → owned strictly by Depth-2 L2 `alfars-portfolio`.
  - **T+1 cash-equity execution simulation, limit-order-book replay, or market impact** → owned strictly by Depth-3 L2 `alfars-executor`.
  - **Ex-post performance analytics, quantile-bucket tearsheets (`build_quantile_assignment`, `build_quantile_weights`), or risk backtesting** → owned strictly by Depth-4 L2 `alfars-diag`.
  - **Factor expression DSL, `cs_qcut` binning, or `qcut2weight`/`tradable_qcut2weight`** → owned by `alfars-expr` / `alfars-lab` (`alfars-book` exits `alfars-expr` and `alfars_expr::legacy::qcut` completely).
  - **L1 market-data storage, Parquet I/O, or `alfars_data::legacy::*` types** → owned by L1 `alfars-data` (`alfars-book` exits `alfars-data` from both production and dev dependencies and exits `tools/policy.toml`'s `"alfars_data::legacy::research"` allowlist).
  - **L3 workflow orchestration, `ResearchOptSpec` expression strings, `OptSummary`/`OptDiagnostics`, or `chrono::NaiveDate` anchor parsing** → owned by L3 `alfars-lab` / L0a `alfars-core`.
  - **SHA-256 hashing & exact canonical JSON byte counting** → owned by L0a `alfars-core` (`Sha256Sink`, `canonical_json_to_vec`, `canonical_json_exact_len`, `Sha256Hex`), eliminating direct `sha2`, `serde_json`, and `JsonByteCounter`.
  - **Active legacy stateful `Optimizer` / `solver` & CR-083 warehouse benchmark-neutral `OptRun` preflight shells** → quarantined under policy-guarded `alfars_book::legacy::{optimizer, neutral_qp}` (`0` root re-exports, `0` core back-edges, `legacy_forbid_inherent_impls`, with `legacy::neutral_qp` delegating Clarabel solving to core `qp`).
  - **Reserved for Future ADRs (explicitly out of ADR-013 scope)**:
    - Cross-sibling L0 lift of `project_bounded_simplex` (`alfars-strat` keeps its 50-LOC `pub(crate)` helper decoupled).
    - `alfars_risk::legacy::book_compat::{Exposure, RiskAssessment}` retirement/relocation (future `alfars-diag` ADR).
    - `alfars-portfolio::t4_target::project_long_only_weights` convergence (future `alfars-portfolio` ADR).
    - L3 `ResearchOptSpec` expression strings & `OptSummary` / `OptDiagnostics` (remain in L3 `alfars-lab`).

## Pre-ADR-013 Baseline vs. Implemented Architecture (Stages 1–3 Complete)

> **Status**: `ADR-013` is **Implemented (Stages 1–3 Complete)**. The left column records the verified pre-ADR-013 baseline (`crates/alfars-book` at commit `63f1e40`); the right column records the verified implemented architecture across Stages 1a, 1b, 2, and 3.

| Dimension | Pre-ADR-013 Baseline (Verified, `63f1e40`) | Implemented Architecture (ADR-013 Complete, Verified) |
|---|---|---|
| **Crate Footprint & Layout** | `19` `src/` files / **`12,240 LOC`** (`7,809` prod + `4,431` unit-test) + `3` `tests/*.rs` (`1,301 LOC`: `kkt_qp_dust_tests.rs`, `qp_erc_solver.rs`, `decision_facts.rs`) = **`13,541 LOC`**; **`4` `#[path]` attachments** (`controls.rs:12,18,895`, `controls_projected.rs:567`); `6` parallel optimizer engines; extensive 0-caller dead surface. | **`15` `src/` files / `12,231 LOC`** (`8,051` prod + `4,180` unit-test) + **`3` `tests/*.rs` (`2,150 LOC`)** = **`14,381 LOC`** (`0` `mod.rs`, `0` `pub use *`, `0` `#[path]`) after deleting all 0-caller dead code & absorbing 4 pure construction groups from `alfars-lab` (**`alfars-lab -3,566 LOC`**, **`alfars-risk -75 LOC`**). |
| **Internal Module Graph** | **12 of 16 prod modules** collapse into 1 cyclic SCC (incl. `lib.rs`); 2 cyclic SCCs excl. `lib.rs` (`{benchmark_neutral_qp, book, constraints, error}` + `{controls, controls_compact, controls_projected}`). | **Strict acyclic 9-domain core DAG (`0` cycles)**: `error` ← `{numerics, book, heuristic, erc}`; `{error, numerics}` ← `{prep, kkt}`; `{error, numerics, kkt}` ← `qp` ← `controls`; plus one-way `legacy::{optimizer, neutral_qp}`. |
| **L1 & Legacy Allowlist Consumption** | Consumes **3 `tools/policy.toml` allowlists**: `alfars_risk::legacy::book_compat` (`DEBT-081`, 4 crates), `alfars_expr::legacy::qcut` (4 test lines, 5 crates), and `alfars_data::legacy::research` (dev-test local-lake fixtures, 10 crates). | **Triple Legacy Exit & Complete Zero-L1 Exit**: **0** L1 prod/dev deps, **0** `alfars-expr` deps, **0 consumed legacy allowlists** (`DEBT-081` closed → `alfars_risk::legacy::book_compat` shrunk 4 → 1 crate `["alfars-diag"]` only [`31 LOC`]; `qcut` 5 → 4; `research` 10 → 9). |
| **Cargo Dependency Profile** | **`11` prod deps** (`alfars-core`, `alfars-contracts`, `alfars-risk`, `clarabel`, `amd`, `nalgebra`, `ndarray` [4 dead lines], `serde`, `serde_json` [4 hashing/byte-count sites + `JsonByteCounter`], `sha2`, unused `chrono`) + **`4` dev deps** (`alfars-data[test-support]`, `alfars-expr`, unused `approx`, unused `proptest`). | **`7` prod deps** (`alfars-core`, `alfars-contracts`, `alfars-risk`, `clarabel`, `amd`, `nalgebra`, `serde`) + **`0` dev deps** (`sha2`/`serde_json`/`JsonByteCounter` converged onto L0a `Sha256Sink`/`canonical_json_to_vec`/`canonical_json_exact_len`/`Sha256Hex`; `clarabel`/`amd` exclusively isolated). |
| **Solver & Control Architecture** | 4 separate Clarabel CSC wrappers (`research_qp`, dense/compact/projected `controls`, `benchmark_neutral_qp`); inaccurate "QP/SOCP" docs (0 `SecondOrderConeT` cones); `controls` hardcodes `k != 7` and `MarketTz::AsiaShanghai`; legacy `!Sync` `RefCell` `Optimizer` + `solver` duplicates CCD & simplex projection and silently drops `RelaxCategory::GroupCap \| FactorExposure`. | Unified linearly constrained convex QP (`ZeroConeT` + `NonnegativeConeT` only) in core `qp`, reused by `controls` and `legacy::neutral_qp`; generalized dynamic-$K$ ($1 \le K \le 128$) and `styles.declaration().market_tz` in `controls`; explicit `MarketTz` on `Book::verified_metadata`; unified `numerics::project_box_simplex`; two policy-guarded `legacy/{optimizer, neutral_qp}` shells (`legacy::optimizer` shrunk to `["alfars-lab"]` only; `legacy_forbid_inherent_impls` locks all **32** core types). |
| **Safety, Lints & `--lib` Compilation** | `#![forbid(unsafe_code)]`, not in `[strict_lint_ratchet]`; `7` prod `.expect()`, `2` prod `assert_eq!`/`unreachable!`, `4` `unused_self`, `5` bare `#[allow]`, `6+` `unreachable_pub`, `3` unused deps; **`cargo test -p alfars-book --lib` failed to compile (~25 errors)**, omitting all 49 offline unit tests from CI. | `#![forbid(unsafe_code)]` + locked in **`[strict_lint_ratchet]` (7/7 lints, `8/21` crates)**; `0` prod `.unwrap()`/`.expect()`/`assert_eq!`/`unreachable!`/bare `#[allow]`/`unused_self`; **`55 --lib + 20 --test '*' = 75` offline Rust tests** (0 `std::fs`, 0 `Command::new`) green in `Makefile` & CI. |
| **Oracles, Benchmarks & Python Surface** | `qp_optimizer_oracle.py` missing; `crates/alfars/benches/opt_solve.rs` ran no solver; Python surface carried dead `OptPreparation` shim, 5 unvalidated neutral declaration ctors, 10 missing `__repr__`, 3 `.pyi` bugs, 4 bare `#[allow]`, duplicated 45-line `PyBookSpec::new`, and unwired `test_research_ergonomics.py`. | Offline pure-NumPy/stdlib **`py-alfars/tests/oracles/qp_optimizer_oracle.py`** (`1,211 LOC`, zero `scipy`/`cvxpy`/`clarabel`/`sklearn`/`lightgbm`/`alfars`) active in `test_human_oracles.py` & CI (`152` CI Python tests green under optional-dep blocker); `opt_solve.rs` (`381 LOC`, 7 real solver benchmarks); 3-place synced Python surface (`alfars.solve_kkt`, dead `OptPreparation` deleted, 5 validated ctors, 10 `__repr__`s, 3 `.pyi` fixes, `PyBookSpec::new` deduplicated, offline `test_research_ergonomics.py` wired). |

## Cross-Layer Seam: Zero-L1 Boundary (`alfars-book` ↔ L0/L2/L3)

Under ADR-013, `alfars-book` sits at **Depth 1 of the unidirectional L2 allocation pipeline** with **zero production or dev dependencies on L1 (`alfars-data` or `alfars-persistence`) and zero dependencies on sibling `alfars-expr`**. Market data, style projections, and benchmark/industry views stay above `alfars-book` and cross into L2 exclusively as `alfars-risk` ex-ante outputs, L0b read-only trait views, or borrowed numeric slices:

```text
[L3 Orchestration · alfars-lab]      [L2 Multi-Sleeve · alfars-portfolio]   [L2 Ex-Post · alfars-diag]
  Orchestrates research & live         Consumes single-book target            Reads Book metadata &
  pipelines; calls heuristic,          weights & Book metadata for            quarantined neutral_qp
  prep, erc, kkt, qp, controls         multi-book netting & rounding          artifacts (read-only;
  & quarantined legacy shells.         (never flows back into book).          never flows back).
            │                                     │                                  │
            │ Injects slices, alfars-risk ex-ante models & L0b read-only trait views:│
            │  • CovarianceView, CovarianceRef<'a>, DailyStyleReport                 │
            │  • BenchmarkWeightView, IndustryMembershipView, DailyReturnView,       │
            │    DailyStyleProjectionView, TerminationNoticeView, Signal             │
            ▼                                     ▼                                  ▼
[L2 Pure-Compute Book Plane · alfars-book (Depth 1 · Zero L1 Deps · Isolated clarabel/amd · #![forbid(unsafe_code)])]
  error · numerics · book · heuristic · erc · prep · kkt · qp · controls
  (+ one-way policy-quarantined legacy::{optimizer, neutral_qp})
            │                           │                                   │
            │ (Ex-ante risk, spectral,  │ (L0b read-only market views,      │ (TradingDate · Timestamp ·
            │  attribution & styles)    │  Signal contracts)                │  MarketTz · Sha256Sink ·
            ▼                           ▼                                   ▼  canonical_json_exact_len)
[L2 Depth-0 alfars-risk]     [L0b alfars-contracts]                  [L0a alfars-core]
```

## Implemented Core Topology (Rust 2024 Edition — ADR-013)

```mermaid
flowchart TB
    subgraph CORE["L2 Core · alfars-book (Acyclic Rust 2024 DAG · Zero L1 Deps · #![forbid(unsafe_code)])"]
        err["error (Pruned FeasibilityError · 0 Internal Deps)"]
        num["numerics (BOX_BOUND_TOL · safe_clamp · project_box_simplex · clean_numerical_zero_weights)"]
        bk["book (Metadata Book · BookId · ConstraintDeclId · RelaxEvent · Explicit MarketTz)"]
        heu["heuristic (SignalAllocation · signal_to_weights · tie_break_hash)"]
        erc["erc (Spinu Newton & Roncalli CCD · solve_risk_budget · resolve_group_risk_budgets)"]
        prep["prep (AlphaTransform · Pinning · ADV Caps · Turnover Floor · Causal Drift · Hard Exits · Hysteresis)"]
        kkt["kkt (KktSolveParams · solve_kkt_section · Active-Set Dust Enforcement)"]
        qp["qp (ClarabelSolverDeclaration · Shared Convex QP CSC Helper · solve_research_qp)"]
        ctrl["controls (Dynamic-K & MarketTz solve_projected_long_only_controls · amd Fill Bound)"]

        num --> err
        bk --> err
        heu --> err
        erc --> err
        prep --> num
        prep --> err
        kkt --> num
        kkt --> err
        qp --> kkt
        qp --> num
        qp --> err
        ctrl --> qp
        ctrl --> num
        ctrl --> err
    end

    subgraph LEGACY["alfars-book::legacy (Policy-Quarantined · Zero Core Back-Edges · Zero Root Re-Exports)"]
        leg_opt["legacy::optimizer (Allowlist: alfars-lab · Legacy Optimizer/solver + Absorbed DEBT-081 DTOs)"]
        leg_nqp["legacy::neutral_qp (Allowlist: alfars/diag/lab/py · CR-083 OptRun Preflight · Delegates QP to core::qp)"]
    end

    leg_opt --> bk
    leg_opt --> num
    leg_opt --> err
    leg_nqp --> qp
    leg_nqp --> bk
    leg_nqp --> num
    leg_nqp --> err
```

```text
crates/alfars-book/src/              # Implemented Rust 2024 Layout (15 files · 0 mod.rs · 0 pub use * · 0 #[path])
├── lib.rs                           # `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet, caller-backed core exports, zero legacy root re-exports
├── error.rs                         # [Leaf · 0 internal deps] Pruned `FeasibilityError` (`Declaration`, `InfeasibleSet`, `ResourceLimit`, `ConstraintConflict`, `ConstraintViolation`)
├── numerics.rs                      # [→ error] `BOX_BOUND_TOL`, `safe_clamp`, unified `project_box_simplex`, `clean_numerical_zero_weights`
├── book.rs                          # [→ error] Metadata-only `Book`, `BookId`, `BookSource`, `SolveStatus`, `NumericalQualityMarkers`, `ConstraintViolation`, `ConstraintSource`, `ConstraintDeclId`, `RelaxStep`, `RelaxEvent`, explicit `MarketTz`, L0a canonical hashing
├── heuristic.rs                     # [→ error] `SignalAllocation`, `SignalMatrixView`, `HeuristicWeights`, `signal_to_weights`, `tie_break_hash` (absorbed from `alfars-lab/src/t2_weights.rs`)
├── erc.rs                           # [→ error] Spinu Newton + Roncalli CCD `solve_risk_budget`, `RiskBudgetSolution`, `GroupRiskBudgetSpec`, `resolve_group_risk_budgets`, `group_labels_row_from_ids`, `pub(crate) normalize_group_key`
├── prep.rs                          # [→ {error, numerics}] `PortfolioMode`, `AlphaTransform`, `transform_alpha`, `DisqualifiedPolicy`, `effective_max_weights`, `pinned_disqualified_weight`, `prepare_section`, `min_feasible_turnover`, `adjust_turnover_cap_for_feasibility`, `drift_weights_causal`, `apply_off_rebalance_hard_exits`, `should_rebalance_hysteresis`
├── kkt.rs                           # [→ {error, numerics}] `KktSolveParams`, `solve_kkt_section`, `solve_l1_capped_simplex`, `pub(crate)` `enforce_min_pos_weight_active_set` & dust-free fallback
├── qp.rs                            # [→ {error, numerics, kkt}] `ClarabelSolverDeclaration`, shared Clarabel convex QP CSC/settings/solve helper (`ZeroConeT` + `NonnegativeConeT` only), `ResearchQp*`, `solve_research_qp`
├── controls.rs                      # [→ {error, numerics, qp}] Dynamic-K & `MarketTz` `LongOnlyControls`, `ProjectedLongOnlyControlInput`, `LongOnlyControlOutput`, `solve_projected_long_only_controls`
├── controls/
│   └── fill_bound.rs                #   Checked-arithmetic `amd` symbolic KKT/QDLDL factorization fill-bound preflight
├── legacy.rs                        # [Quarantine] Policy-guarded sink; zero core back-edges; zero inherent impls on 32 core types
├── legacy/
│   ├── optimizer.rs                 #   Allowlist `["alfars-lab"]`: legacy stateful `Optimizer` + `solver` + absorbed `DEBT-081` constraint DTOs
│   └── neutral_qp.rs                #   Allowlist `["alfars", "alfars-diag", "alfars-lab", "alfars-py"]`: CR-083 warehouse benchmark-neutral QP & `OptRun` preflight delegating Clarabel solving to core `qp`
└── tests.rs                         # [#[cfg(test)] only] Deterministic offline synthetic L0 `data_views` test doubles (0 `std::fs`, 0 L1/expr deps)
```

### Internal Acyclic Dependency Rules

- **Strict Core DAG (`0` cycles)**:
  - `error` has **0 internal dependencies** (pure leaf).
  - `numerics` → `error`; `book` → `error`; `heuristic` → `error`; `erc` → `error`.
  - `prep` → `{error, numerics}`; `kkt` → `{error, numerics}`.
  - `qp` → `{error, numerics, kkt}` (research QP reuses `kkt` dust-free fallback and `numerics` projection/cleanup).
  - `controls` → `{error, numerics, qp}` (projected controls build directly on core `qp`'s Clarabel CSC/settings helper).
  - **Peer orthogonality**: `book ⊥ heuristic ⊥ erc ⊥ prep ⊥ kkt`; `heuristic ⊥ qp ⊥ erc`; `prep ⊥ kkt ⊥ qp ⊥ controls`.
- **One-Way Legacy Isolation**:
  - `legacy::optimizer` → `{book, numerics, error}` + L0/risk only.
  - `legacy::neutral_qp` → `{qp, book, numerics, error}` + L0/risk only (and must delegate Clarabel solving to core `qp`).
  - No core module may import `crate::legacy::*`, and `legacy/` is mechanically forbidden from defining inherent `impl` blocks on core `alfars-book` types via `tools/policy.toml [architecture.legacy_forbid_inherent_impls]`.

## Core Module Boundaries & Visibility

| Module | Owns | Strictly Forbidden |
|---|---|---|
| **`error`** | Pruned `FeasibilityError` (`Declaration`, `InfeasibleSet`, `ResourceLimit`, `ConstraintConflict`, `ConstraintViolation`) & clean `Display` | Dead `SolveDegenerate` / `ModelError` variants, internal module back-edges, L1 I/O errors |
| **`numerics`** | `BOX_BOUND_TOL`, `safe_clamp`, unified `project_box_simplex`, `clean_numerical_zero_weights` | Clarabel types, `ndarray`, duplicate simplex/box projectors |
| **`book`** | Metadata-only `Book`, `BookId`, `BookSource`, `SolveStatus`, `NumericalQualityMarkers`, `ConstraintViolation`, `ConstraintSource`, `ConstraintDeclId`, `RelaxStep`, `RelaxEvent`, explicit `MarketTz`, L0a canonical hashing | `Book::with_weights_artifact`, unused `RelaxEventId` re-export, hardcoded `AsiaShanghai` in `verified_metadata`, direct `sha2`/`serde_json` |
| **`heuristic`** | `SignalAllocation`, `signal_to_weights*`, `tie_break_hash` (Top-K + `top_hold` hysteresis + rank-centered dollar-neutral) | `clarabel`, `alfars-risk` covariance dependencies, `alfars-expr::legacy::qcut`, multi-sleeve netting |
| **`erc`** | Spinu Newton + Roncalli CCD `solve_risk_budget`, `RiskBudgetSolution`, `resolve_group_risk_budgets`, `group_labels_row_from_ids`, `normalize_group_key` | Duplicate naive CCD loops (`legacy::optimizer` delegates or stays isolated), covariance estimation (`alfars-risk`), `clarabel` |
| **`prep`** | `AlphaTransform`, `transform_alpha`, `DisqualifiedPolicy`, `pinned_disqualified_weight`, ADV box caps, active/pinned partitioning, `min_feasible_turnover`, `drift_weights_causal`, `apply_off_rebalance_hard_exits`, `should_rebalance_hysteresis` | L3 `ResearchOptSpec` expression strings, `OptSummary`/`OptDiagnostics`, `chrono::NaiveDate` string parsing, `clarabel` |
| **`kkt`** | `KktSolveParams`, `solve_kkt_section`, `solve_l1_capped_simplex`, `pub(crate)` `enforce_min_pos_weight_active_set` & dust-free fallback | `clarabel`, `alfars-data`, legacy stateful `Optimizer` state |
| **`qp`** | `ClarabelSolverDeclaration`, shared Clarabel CSC/settings/solve helper (`ZeroConeT` + `NonnegativeConeT` only), `ResearchQpProblem`, `ResearchQpMode`, `ResearchQpCovariance`, `ResearchQpSolution`, `solve_research_qp` | `SecondOrderConeT` claims when absent, duplicate Clarabel solver loops, L3 `OptRun` memory preflight |
| **`controls`** | Dynamic-$K$ ($K \ge 1$) & `MarketTz` `LongOnlyControls`, `ProjectedLongOnlyControlInput`, `LongOnlyControlOutput`, `solve_projected_long_only_controls`, `amd` factorization fill bound | Hardcoded `k != 7`, hardcoded `MarketTz::AsiaShanghai`, 0-prod-caller dense/compact control solvers, `alfars-expr::legacy::qcut`, `alfars-data` |

## Market- & Dimension-Agnostic Controls & Book Metadata

ADR-013 aligns `alfars-book` with `alfars-risk`'s configurable style engine ([ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md)) and clarifies the exact conic geometry:

1. **Dynamic $K$-Factor Style Neutralization (`controls`)**:
   - `solve_projected_long_only_controls` removes hardcoded `k != 7` checks and derives style dimension dynamically from $K = \text{styles.style\_names().len()} \ge 1$, matching `alfars-risk`'s configurable `StyleDescriptorKind` slate.
2. **Explicit `MarketTz` Everywhere (`controls` & `book`)**:
   - `controls` reads timezone semantics from `styles.declaration().market_tz` instead of hardcoding `MarketTz::AsiaShanghai`.
   - `Book::verified_metadata` accepts an explicit `MarketTz` parameter (with legacy callers supplying their existing default explicitly).
3. **Linearly Constrained Convex QP Precision**:
   - All Clarabel models in `alfars-book` (`qp`, `controls`, and delegated `legacy::neutral_qp`) formulate strictly **linearly constrained convex quadratic programs** using `ZeroConeT` (equality constraints) and `NonnegativeConeT` (inequality, box, L1 turnover epigraph, and style/industry band constraints) — **zero `SecondOrderConeT` cones**.

## Triple Legacy Domino Exit & Two-Module `legacy/` Quarantine

### Triple Legacy Domino Retirement (Consumed Allowlists: 3 → 0)

| Consumed Legacy Allowlist | Baseline State (`63f1e40`) | Target ADR-013 Exit Action | Workspace Impact |
|---|---|---|---|
| `alfars_risk::legacy::book_compat` | `4` crates (`alfars`, `alfars-book`, `alfars-diag`, `alfars-lab`); `DEBT-081` constraint DTOs live in `alfars-risk` | Move `ConstraintDeclId` to core `book` and `ConstraintDecl`/`ConstraintKind`/`GroupDecl`/`PortfolioBudget` to `alfars_book::legacy::optimizer` (book-local factor exposure spec drops dummy `Exposure`); update `alfars-lab/src/scheduler.rs`; remove stale `"alfars"` | Closes `DEBT-081`; shrinks `alfars-risk/src/legacy/book_compat.rs` (80 → ~25 LOC) and its allowlist **4 → 1 crate (`["alfars-diag"]` only)** |
| `alfars_expr::legacy::qcut` | `5` crates (4 test-only lines in `controls.rs` & `controls_projected_tests.rs`) | Replace 4 test lines with deterministic synthetic target vectors; drop `alfars-expr` dev-dep | Shrinks allowlist **5 → 4 crates**; eliminates `alfars-expr` from `alfars-book` |
| `alfars_data::legacy::research` | `10` crates (local-lake `--lib` tests in `benchmark_neutral_qp.rs`, `controls*.rs`) | Replace with offline synthetic L0 `data_views` test doubles; drop `alfars-data[test-support]` dev-dep | Shrinks allowlist **10 → 9 crates**; completes **zero-L1 exit** for `alfars-book` |

### Two-Module Policy-Quarantined `legacy/` Boundary (`tools/policy.toml [architecture.legacy_quarantine]`)

| Legacy Submodule | Quarantined Responsibility | Allowlist & Zero-Duplication Rules | Exit Direction |
|---|---|---|---|
| `legacy::optimizer` | Legacy stateful `!Sync` `Optimizer` + `solver` PGD/CCD engine (sole external prod caller: `alfars-lab/src/scheduler.rs::run_book`) + absorbed `DEBT-081` constraint DTOs (`ConstraintDecl`, `ConstraintKind`, `GroupDecl`, `PortfolioBudget`, `OptimizerConstraints`, `ObjectiveFunction`, `SolverDecl`, `RelaxLadder`) | Allowlist strictly `["alfars-lab"]` (shrunk from `["alfars", "alfars-lab"]` in Stage 3); zero crate-root `pub use`; zero `core → legacy` back-edges; `legacy_forbid_inherent_impls` (32 core types); delegates simplex projection to core `numerics` | Retire when L3 `alfars-lab/src/scheduler.rs` migrates off legacy `Optimizer` |
| `legacy::neutral_qp` | CR-083 warehouse benchmark-neutral QP & L3 `OptRun` memory-preflight shell (`OptRunRequest`, `ChinaStyleExposure*`, `NeutralObjectiveDeclaration`, `NeutralConstraintDeclaration`, `NeutralOptInput`, `OptResourcePlan`, `OptResourceUsage`, `OptProblemArtifact`, `OptSolveEvidence`, `OptSolveOutput`, `preflight_neutral_resource_plan`, `optimize_neutral`) | Allowlist strictly `["alfars", "alfars-diag", "alfars-lab", "alfars-py"]`; zero crate-root `pub use`; zero `core → legacy` back-edges; `legacy_forbid_inherent_impls`; **must delegate Clarabel CSC construction/solving & `ClarabelSolverDeclaration` to core `qp`** (zero duplicate Clarabel wrapper) | Retire or relocate L3 `OptRun` preflight & warehouse artifacts during L3 `alfars-lab`/`alfars-diag` refactoring |

## Cross-Workspace Primitive Absorption (Replace-Don't-Append)

Four pure single-book capability groups (~1,000 LOC) are vertically absorbed from L3 `alfars-lab` in Stage 2, alongside two intra-crate unifications, deleting all original duplicates in the same stage:

| # | Absorbed / Unified Capability | Replaced Location | Target Module in `alfars-book` |
|---|---|---|---|
| **1** | **Group Risk-Budget Resolution & Normalization** (`~131 LOC`; reserved in ADR-012) | `resolve_group_risk_budgets`, `group_labels_row_from_ids`, `normalize_group_key` in `alfars-lab/src/research_opt.rs` | `erc` |
| **2** | **Cross-Sectional Alpha Transformation** (`~95 LOC`; reserved in ADR-011) | `AlphaTransform`, `transform_alpha` in `alfars-lab/src/research_opt.rs` | `prep` |
| **3** | **Unified Single-Section Constraint Prep, Pinning, Turnover Floor, Causal Drift, Hard Exits & Hysteresis** (`~510 LOC` verbatim copy-paste + buggy duplicate `safe_clamp`) | `alfars-lab/src/{research_opt.rs, live_predict.rs}` | `prep` |
| **4** | **Lightweight Heuristic Single-Book Allocation** (`~307 LOC`; 3 active prod callers) | `SignalAllocation`, `signal_to_weights*`, `tie_break_hash` in `alfars-lab/src/t2_weights.rs` (consumed by `t2_weights.rs`, `pipeline_runner.rs`, `alfars-py/src/lab_backtest.rs`) | `heuristic` |
| **5** | **Intra-Crate Box-Simplex & Clarabel Unification** | `research_qp::project_bounded_simplex` + `solver::project_box_hyperplane`; 4 duplicate Clarabel CSC/settings builders | `numerics::project_box_simplex`; shared Clarabel helper in `qp` |

### Explicitly Reserved vs. Rejected Scope

| Disposition | Items | Owning Crate / Follow-Up |
|---|---|---|
| **Reserved (Future ADRs)** | Cross-sibling L0 lift of `project_bounded_simplex` (`alfars-strat` retains 50-LOC `pub(crate)` helper); `alfars_risk::legacy::book_compat::{Exposure, RiskAssessment}`; `alfars-portfolio::t4_target::project_long_only_weights`; L3 `ResearchOptSpec` expression strings & `OptSummary`/`OptDiagnostics` | `alfars-strat`, `alfars-diag`, `alfars-portfolio`, `alfars-lab` |
| **Rejected (Out of `alfars-book`)** | `build_quantile_assignment` / `build_quantile_weights`; `qcut2weight` / `tradable_qcut2weight`; multi-sleeve netting, rounding & deadzone; `chrono::NaiveDate` anchor string parsing | `alfars-diag`, `alfars-expr` / `alfars-lab`, `alfars-portfolio`, `alfars-lab` / `alfars-core` |

## Dependency Isolation, Disposition & Safety/CI Lockdown (Implemented)

### Dependency Profile (Pre-ADR-013 Baseline vs. Implemented ADR-013)

| Dependency Group | Pre-ADR-013 Baseline (`63f1e40`) | Implemented ADR-013 |
|---|---|---|
| **L1 & Sibling Dev Deps** | `alfars-data[test-support]`, `alfars-expr` (forcing 2 legacy allowlists) | **Removed completely (`0` L1 prod/dev deps, `0` `alfars-expr`, `0` consumed legacy allowlists)** |
| **Unused / Redundant Prod Deps** | `chrono` (0 uses), `ndarray` (4 dead lines in `solver.rs`), `sha2` (hashing only), `serde_json` (4 hashing/byte-count sites + `JsonByteCounter`) | **All 4 removed** (converged onto L0a `Sha256Sink`, `canonical_json_to_vec`, `canonical_json_exact_len`, `Sha256Hex`) |
| **Isolated Heavy Solver Deps** | `clarabel`, `amd` | **`clarabel`, `amd`** (exclusively isolated to `alfars-book` via `tools/policy.toml`) |
| **Core Math & Serialization Deps** | `nalgebra`, `serde` | `nalgebra`, `serde` |
| **Other Dev Dependencies** | `approx` (unused), `proptest` (unused) | **`0` dev dependencies** (deterministic offline synthetic L0 `data_views` fixtures) |
| **Permitted Workspace Prod Deps** | `alfars-core`, `alfars-contracts`, `alfars-risk` | **`alfars-core`, `alfars-contracts`, `alfars-risk` only** (**7 total prod deps**, **0 dev deps**) |

### Module & Item Disposition Summary

| Category | Modules / Items | Completed Action |
|---|---|---|
| **Direct Delete (0 External Prod Callers)** | `pub fn _unused`, `SharedRiskModelId`, `SecurityFilter*`, `BlackLittermanViews`, `signal_proportional_weights`, `volatility_inverse_weights`, `Optimizer::{assemble_constraints, take_pending_relax_events, take_pending_relax_facts, build_relax_decision_fact, to_book}`, `Book::with_weights_artifact`, `FeasibilityError::{SolveDegenerate, ModelError}`, unused `RelaxEventId` re-export, 12 `OptResourcePlan` & 13 `OptSolveEvidence` 0-caller getters, dense/compact `solve_long_only_controls*` & `solve_compact_long_only_controls`, 5 broken `#[cfg(test)] pub use` helpers, `tests/decision_facts.rs`, dead Python `OptPreparation` | Deleted directly (including 6 broken `alfars-lab` dense/compact control test files, `-2,737 LOC`) |
| **Quarantine (`legacy::{optimizer, neutral_qp}`)** | Legacy `Optimizer` + `solver` + absorbed `DEBT-081` DTOs (`legacy::optimizer`); CR-083 warehouse benchmark-neutral QP & `OptRun` preflight (`legacy::neutral_qp`) | Policy-guarded allowlists (`["alfars-lab"]` and `["alfars", "alfars-diag", "alfars-lab", "alfars-py"]`), `legacy_forbid_inherent_impls` (32 core nominal types), `0` root re-exports, `0` core back-edges; `neutral_qp` delegates Clarabel solving to core `qp` |
| **Core 9-Domain DAG + 4 Absorptions** | `error`, `numerics`, `book`, `heuristic`, `erc`, `prep`, `kkt`, `qp`, `controls` (+ `controls/fill_bound.rs`) | Acyclic Rust 2024 tree (`15` `src/` files, `0` `mod.rs`, `0` `pub use *`, `0` `#[path]`); absorbed 4 capability groups from `alfars-lab` (`-845 LOC` in Stage 2; `-3,566 LOC` cumulative); generalized dynamic-$K$ + `MarketTz` `controls` & explicit `MarketTz` on `Book` |

### Safety Ratchet, Independent Oracle & Surface Lockdown (Implemented)

1. **`#![forbid(unsafe_code)]` & 8th 7/7 strict lint ratchet**: Retains `#![forbid(unsafe_code)]`, eliminated all `7` prod `.expect()`, `2` prod `assert_eq!`/`unreachable!`, `4` `unused_self`, `5` bare `#[allow]`, `6+` `unreachable_pub`, and `3` unused deps, and locked `crates/alfars-book/src/lib.rs` into `tools/policy.toml [strict_lint_ratchet]` (**7/7 lints**, **`8/21`** locked crates).
2. **Offline `--lib` CI revival**: Fixed all ~25 broken `--lib` compile errors, replaced local-lake fixtures with deterministic in-memory synthetic L0 `data_views` doubles (`55 --lib + 20 --test '*' = 75` offline Rust tests, 0 `std::fs`, 0 `Command::new`), and wired `cargo test -p alfars-book --lib` into `Makefile` and `.github/workflows/ci.yml`.
3. **Independent pure-NumPy/stdlib reference oracle**: Active offline `py-alfars/tests/oracles/qp_optimizer_oracle.py` (`1,211 LOC`, zero `scipy`/`cvxpy`/`clarabel`/`sklearn`/`lightgbm`/`pandas`/`alfars`) cross-checks analytical equality-constrained Markowitz KKT, sorted-breakpoint KKT + turnover bisection, FISTA & scaled-ADMM linearly constrained convex QP + exact KKT optimality certificates, and Spinu log-barrier Newton ERC + hierarchical group risk budgets in `test_human_oracles.py` and CI.
4. **Python surface cleanup (three-place sync) & real Criterion benchmark**: Deleted dead `OptPreparation`, exposed top-level stateless `alfars.solve_kkt(...)`, validated all 5 neutral declaration constructors, added 10 `__repr__`s across book/opt PyO3 classes, fixed 3 `.pyi` inaccuracies, cleaned 4 bare `#[allow]` attributes and the duplicated 45-line `PyBookSpec::new` branch, wired offline `test_research_ergonomics.py` into `Makefile` & CI (`152` CI Python tests), and upgraded `crates/alfars/benches/opt_solve.rs` (`381 LOC`, 7 real core solver benchmarks).

## Completed Migration Sequence (Stages 1a–3)

Full verified stage records live in [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md#staged-vertical-implementation-plan-completed-across-stages-1a3):

1. **Stage 1a (`e603a27`)**: Direct-deleted 0-caller dead code & `tests/decision_facts.rs`, closed `DEBT-081` (`alfars_risk::legacy::book_compat` shrunk 4 → 1 crate `["alfars-diag"]`), exited `qcut` & `alfars-data` (`7 prod / 0 dev deps`), quarantined `legacy::{optimizer, neutral_qp}` (`neutral_qp` delegating Clarabel solving to core `qp`), converged hashing/byte-counting onto L0a `canonical_json`, and established the acyclic Rust 2024 core DAG.
2. **Stage 1b (`03d8e8d`)**: Generalized dynamic-$K$ & `MarketTz` in `controls` and explicit `MarketTz` on `Book::verified_metadata`, added hermetic synthetic L0 `data_views` unit (`src/tests.rs`) and external contract (`tests/public_api_contract.rs`) suites, wired `cargo test -p alfars-book --lib` into `Makefile`/CI, and locked `alfars-book` as the **8th** `[strict_lint_ratchet]` crate (7/7).
3. **Stage 2 (`990eb4d`)**: Vertically absorbed all 4 pure single-book capability groups from L3 `alfars-lab` (`erc`, `prep`, `heuristic`, `-845 LOC` in `alfars-lab`), deleted ~510 LOC of verbatim copy-paste and buggy duplicate `safe_clamp` in place, unified `numerics::project_box_simplex`, and expanded `legacy_forbid_inherent_impls` to all 32 core types.
4. **Stage 3 (Closeout)**: Delivered offline pure-NumPy `qp_optimizer_oracle.py`, completed 3-place Python surface cleanup (`alfars.solve_kkt`, dead `OptPreparation` deleted, 5 validated ctors, 10 `__repr__`s, 3 `.pyi` fixes) & wired offline `test_research_ergonomics.py`, upgraded `crates/alfars/benches/opt_solve.rs` to 7 real core solver benchmarks (shrinking `legacy::optimizer` allowlist to `["alfars-lab"]`), rewrote `docs/user-guide/optimization-and-risk.md`, and closed out living docs & ADR-013 status.

## Architectural Invariants

- **Strict Acyclic Core DAG & Rust 2024 Layout**: `error` ← `{numerics, book, heuristic, erc}`; `{error, numerics}` ← `{prep, kkt}`; `{error, numerics, kkt}` ← `qp` ← `controls`; zero `core → legacy/` back-edges; `15` `src/` files, `0` `mod.rs`, `0` `pub use *`, `0` `#[path]`.
- **Complete Zero-L1 & Zero-Allowlist Exit (7 Prod / 0 Dev Deps)**: Depends strictly on `alfars-core`, `alfars-contracts`, `alfars-risk`, `clarabel`, `amd`, `nalgebra`, and `serde` (`0` dev deps, `0` `alfars-data`, `0` `alfars-persistence`, `0` `alfars-expr`, `0` direct `sha2`/`serde_json`/`ndarray`/`chrono`, `0` consumed legacy allowlists); `clarabel` and `amd` remain isolated solely to `alfars-book`.
- **Unified Single-Book Weight Construction & Convex QP Honesty**: Authoritative owner of single-book asset weights (heuristic + linearly constrained convex QP with `ZeroConeT` + `NonnegativeConeT` only, exact KKT, ERC) — zero multi-sleeve netting (`alfars-portfolio`), zero ex-post diagnostics (`alfars-diag`), zero duplicate Clarabel solver wrappers.
- **Triple Domino Exit & One-Way Two-Module Quarantine**: `DEBT-081` closed (`alfars_risk::legacy::book_compat` = `["alfars-diag"]` only); `legacy::optimizer` (`["alfars-lab"]` only) and `legacy::neutral_qp` (`["alfars", "alfars-diag", "alfars-lab", "alfars-py"]`) enforce zero root re-exports, zero core back-edges, `legacy_forbid_inherent_impls` (32 core nominal types), and delegation to core `qp`.
- **Market- & Dimension-Agnostic Core**: Dynamic $1 \le K = \text{styles.style\_names().len()} \le 128$ and `styles.declaration().market_tz` in `controls` (no hardcoded `k != 7` or `MarketTz::AsiaShanghai`); explicit `MarketTz` on `Book::verified_metadata`.
- **Panic-Safe `#![forbid(unsafe_code)]`, 8th 7/7 Strict Lint Ratchet, Offline `--lib` CI & Pure-NumPy Oracle**: Locked as **8th / 21** `[strict_lint_ratchet]` crate (7/7), zero production panics/bare `#[allow]`/`unused_self`, `75` offline Rust tests & `152` CI Python tests, 7 real Criterion solver benchmarks, and active independent pure-NumPy `qp_optimizer_oracle.py`.
