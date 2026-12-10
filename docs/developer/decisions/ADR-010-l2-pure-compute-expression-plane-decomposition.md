# ADR-010: First-Principles L2 Pure-Compute Expression Plane (`alfars-expr`) Decomposition, Numerical Engine Convergence & Legacy Quarantine

Status: Accepted / Implemented (Stages 1–3 Complete — amends [ADR-001](ADR-001-layered-rust-workspace.md), [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md), and [ADR-007](ADR-007-l0-core-contracts-decomposition.md); coordinates with [ADR-008](ADR-008-l1-data-plane-decomposition.md) and [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md))

## Problem

With L0 decomposed into three strict crates ([ADR-007](ADR-007-l0-core-contracts-decomposition.md)) and L1 split into two bidirectionally independent planes (`alfars-data` under [ADR-008](ADR-008-l1-data-plane-decomposition.md) and `alfars-persistence` under [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md)), refactoring advances to **L2 (Compute & Analytics)** along Route B (`alfars-expr → alfars-strat → alfars-risk → alfars-book → alfars-portfolio → alfars-executor → alfars-diag`).

As a Depth-0 L2 crate with a **10-crate production fan-out**, `crates/alfars-expr` is the highest-leverage foundation in L2. A first-principles baseline audit of `crates/alfars-expr` (**32 `src/*.rs` files, 65,013 LOC** comprising `40,794` production + `24,219` test LOC, plus **6 `tests/*.rs` files / 4,545 LOC**, `0` `benches/` — Criterion benchmark lives at `crates/alfars/benches/expr_eval.rs` — `0` `mod.rs`, `0` `pub use *`) reveals five structural defects:

1. **Dead zero-caller CLI harnesses dragging physical I/O and misplaced dependencies into a pure-compute crate**:
   - `corpus.rs` (`10,852 LOC`), `lib.rs::corpus_tests` (`74 LOC`), and `bulk.rs` (`1,577 LOC`) total **12,503 LOC** with **zero external callers**. They account for **100%** of `alfars-expr`'s `std::fs`, `std::env`, `std::process`, and `std::os` calls, drag **8 misplaced production dependencies** into `alfars-expr` (`alfars-persistence`, `arrow`, `bytes`, `csv`, `parquet`, dead `parking_lot`, `tempfile`, `toml`), and are the sole reason `alfars-data/src/legacy/research/expr_corpus.rs` (`4,850 LOC`) remains alive in L1.
   - Additional zero-caller modules and APIs bloat the crate and workspace: `mine.rs` (`129 LOC`), dead stub `cs.rs` (`CsPipeline`/`CsCtx`, `248 LOC`), `version.rs` (`GoldenBaseline`/`GoldenDiffReport`/`GoldenViolation`, `111 LOC`), `FactorStream`/`evaluate_stream`, `DebugSnapshot`/`SnapshotStage`/`debug_snapshot`, `EvalRequest`/`PreparedEvalRequestSource`, `ExprBuilder`/`ExprDraftId`, `Preflight*` (`PreflightBoundary`/`PreflightProbe`/`PreflightReport`), `qcut_weights`, `factor_qcut_labels`, deprecated `parse_expression`/`parse_program`, `DependencyGraph::{register, dependents, invalidate}`/`UpstreamChange`, `FactorReservationInput`, `FactorError::{GoldenDrift, Storage}`, and `kernels::norm_ppf` (duplicating L0 `alfars_finmath::norm_inv_scalar`).
   - Three dead `[dev-dependencies]` (`flate2`, `rand`, `rand_distr`) plus redundant dev `parquet` linger in `crates/alfars-expr/Cargo.toml`, and `crates/alfars-cli/Cargo.toml` carries a dead `alfars-cli → alfars-expr` dependency.
   - Direct pruning eliminates **~13,700+ LOC** inside `alfars-expr` plus **6,499 LOC** domino-deleted in `alfars-data/src/legacy/research/{expr_corpus.rs (4,850), oracle_export.rs (1,649)}`.
2. **Upward layer inversion (L3 governance & portfolio-weight formation) and dirty L0/L1 seams**:
   - `factor_warehouse.rs` (`4,828 LOC`) and `registry.rs` (`2,077 LOC`) embed L3 factor-warehouse, reservation, admission, and registry governance state machines inside L2 `alfars-expr`, while re-exporting 6 Factor IDs and lifecycle/freshness/admission enums that already belong to L0b `alfars_contracts::domain_ids::expr`.
   - `qcut.rs` couples pure cross-sectional quantile binning with portfolio target-weight carriers and provenance DTOs (`QcutLabels`, `QcutLabelId`, `QcutRule`, `QcutFormationState`, `FactorFormationPolicy`, `FactorWeightMatrix`, `FactorWeightSubject`, `factor_qcut_labels_from_panel`, `factor_weight_matrix`, `signed_top_bottom_weights`, `signed_top_bottom_row`), violating [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md)'s boundary that `alfars-expr` produces factor values, never target portfolio weights.
   - `kernels.rs:5406` implements an approximate `f64` `cs_qbucket` separately from the exact `u128` `cs_qcut` engine.
   - Expression code reaches directly into L1 internal static functions (`alfars_data::storage::sources::{stable_category_hash_i64, lookup_category_label, lookup_instrument_symbol}`) and into `alfars_data::legacy::*` (including `FactorValue.input_version_wire`), leaking L1 storage/legacy details into L2.
3. **Internal cyclic collapse, dual-engine duplication, and severe public API bloat**:
   - **6 mutual internal dependency cycles** collapse **11+ modules** into a single global strongly connected component (SCC):
     1. `error <-> version <-> eval`
     2. `ast <-> operator`
     3. `kernels <-> fast_rolling`
     4. `registry <-> deps`
     5. `eval <-> registry -> cs -> eval`
     6. `eval <-> eval_partition`
   - `kernels.rs` and `fast_rolling.rs` duplicate **23 row-major vs. column-slice operator pairs**, fragmenting the three underlying numerical precision engines (exact `BigInt` dyadic + 35-limb superaccumulator, certified 106-bit Double-Double with `BigInt` fallback, and equilibrated Householder QR + Bareiss exact OLS).
   - **210 of 302 top-level `pub` items** have **0 external callers** (`27/27` in `fast_rolling`, `106/107` in `kernels`), over-exposing internal numerical kernels as accidental public API.
4. **Cross-workspace fragmentation of pure expression primitives**:
   - Stateless cross-sectional row transforms (MAD/Sigma/Quantile winsorize, FWL weighted group+covariate orthogonalization, ZScore/Rank/RankGauss) live in L3 `alfars-lab/src/factor_postprocess.rs`, duplicated across **4 parallel CS row transform sites** in `alfars-strat` (`linear_wf.rs`, `synthesis.rs`) and `alfars-lab` (`strat_factor_benchmarks.rs`), alongside a duplicate `norm_ppf` copy duplicating L0 `alfars_finmath::norm_inv_scalar`.
   - `alfars-lab/src/factor_library.rs:241-323` maintains a stale 6-operator copy of warmup inference outside `CheckedExpr`.
   - `alfars-lab/src/strat_label.rs:36-256` relies on a fragile raw-string parenthesis scanner to parse and guard forward-label syntax instead of reusing `alfars-expr`'s AST parser.
   - `alfars-mine/src/gp.rs:653-692` implements an external `Expr`-to-source printer instead of a canonical `Expr::render_source()` method.
5. **Safety-ratchet omission and CI testing blind spots**:
   - `alfars-expr` is omitted from `#![forbid(unsafe_code)]` and `tools/policy.toml [unsafe_audit.forbid_crates]` solely because `ndarray::s![]` expands with `#[allow(unsafe_code)]` on **1 production line** (`eval.rs:1195`, `ndarray::s![..valid_from, ..]`) and **9 test lines**.
   - Production code retains **23 panicking `.expect()` calls**, **20 `assert!`/`assert_eq!` calls**, stale `#[allow(dead_code)]` attributes, and **8 files** invoking `sha2` directly instead of delegating to L0a `alfars-core`.
   - All **461 `alfars-expr --lib` unit tests** are excluded from `Makefile` and CI because a subset depends on local TuShare lake artifacts (`oracle_export`, `UniverseLake`, missing `tests/golden/expr_corpus/`). In addition, `tests/expr_contracts.rs` contains **2 silent-skip early-return tests**, and `crates/alfars/tests/expr_operator_expansion.rs` is not wired into CI.

## Decision

Decompose L2 `alfars-expr` into a **pure, deterministic, I/O-free, `#![forbid(unsafe_code)]` Expression Compiler, Numerical Precision Core, and Rolling/Cross-Sectional Kernel Engine** structured as a strict acyclic Rust 2024 DAG (`error` ← `{numerics, ast}` ← `operator` ← `checked` ← `parser`; `{error, numerics, ast}` ← `kernels`; `{error, ast, operator, checked, kernels, numerics}` ← `eval`; `core` ← `legacy`), isolating misplaced L3 governance and portfolio-weight carriers inside policy-guarded `legacy/`, absorbing four fragmented expression primitives from `alfars-lab`/`alfars-strat`/`alfars-mine`, and restoring full `--lib` unit-test and operator-expansion CI coverage.

### 1. Direct Pruning of Dead Harnesses, Zero-Caller APIs & Misplaced Dependencies

Apply strict pre-release disposition discipline (delete all zero-external-caller code rather than carrying dead baggage):

- **Delete dead zero-caller CLI harnesses (`12,503 LOC`)**: Remove `corpus.rs` (`10,852 LOC`), `lib.rs::corpus_tests` (`74 LOC`), and `bulk.rs` (`1,577 LOC`) along with their `#[doc(hidden)]` re-exports (`run_expr_corpus_diagnostic`, `run_expr_bulk_compare`). This immediately removes 100% of `std::fs`/`std::env`/`std::process`/`std::os` calls from `alfars-expr`, removes **8 misplaced dependencies** (`alfars-persistence`, `arrow`, `bytes`, `csv`, `parquet`, dead `parking_lot`, `tempfile`, `toml`), and domino-deletes `alfars-data/src/legacy/research/expr_corpus.rs` (`4,850 LOC`).
- **Delete additional dead zero-caller modules and APIs (`~1,200+ LOC`)**: Remove `mine.rs` (`129 LOC`), dead stub `cs.rs` (`CsPipeline`/`CsCtx`, `248 LOC`), `version.rs` golden-diff types (`GoldenBaseline`/`GoldenDiffReport`/`GoldenViolation`, `111 LOC`), `FactorStream`/`evaluate_stream`, `DebugSnapshot`/`SnapshotStage`/`debug_snapshot`, `EvalRequest`/`PreparedEvalRequestSource`, `ExprBuilder`/`ExprDraftId`, `Preflight*`, `qcut_weights`, `factor_qcut_labels`, deprecated `parse_expression`/`parse_program`, `DependencyGraph::{register, dependents, invalidate}`/`UpstreamChange`, `FactorReservationInput`, `FactorError::{GoldenDrift, Storage}`, and `kernels::norm_ppf` (delegating exclusively to L0 `alfars_finmath::norm_inv_scalar`).
- **Prune dead workspace & dev dependencies**: Remove `flate2`, `rand`, `rand_distr`, and redundant `parquet` from `alfars-expr [dev-dependencies]`, and sever the dead `alfars-cli → alfars-expr` dependency.
- **Domino-delete local-lake test fixture export (Stage 3)**: Once `alfars-expr --lib` tests are decoupled from the local TuShare lake, domino-delete `alfars-data/src/legacy/research/oracle_export.rs` (`1,649 LOC`), bringing total L1 legacy domino deletion to **6,499 LOC**.

### 2. Core `alfars-expr` ↔ L0/L1 Seam & Explicit Q1 Deferral (Q1 & Q2)

- **Q1 — Defer Stage-1 Tabular DSL (`ADR-008 Frozen Debt #1`, `2,902 LOC`)**:
  - Convergence of `alfars-data/src/panel/dataspec/dsl*.rs` and `joins_deriv.rs` into `alfars-expr` is **explicitly deferred** to a dedicated Stage-1/Stage-2 `DataSpec` unification ADR.
  - Rationale: `alfars-data` currently traverses `DslAst` directly across 5 files (including `joins_intraday.rs`), and `joins_deriv.rs` independently invokes `alfars-finmath`. Decomposing `alfars-expr` cleanly first ensures future Stage-1 convergence targets a clean, acyclic AST/parser rather than a cyclic 65k-LOC monolith.
- **Q2 — Clean Frontend / Backend L1 Seam**:
  - **Lift shared primitives to L0a `alfars-core`**: Move `FieldName` and deterministic `stable_category_hash_i64` into L0a `alfars-core` so both L1 `alfars-data` and L2 `alfars-expr` share a single authoritative definition without cross-layer static coupling.
  - **Replace L1 internal static reaches with public `Panel` accessors**: Replace direct calls to `alfars_data::storage::sources::{stable_category_hash_i64, lookup_category_label, lookup_instrument_symbol}` with clean public read accessors on `alfars_data::panel::Panel`.
  - **Strict frontend/backend boundary**: Frontend modules (`ast`, `operator`, `checked`, `parser`, `numerics`, `kernels`) have **zero** `alfars-data` internal coupling; **only `eval`** consumes L1 `alfars-data::{Panel, PanelCore, VectorSlice, NeighborView, EventView}` public read surfaces.
  - **Zero `alfars_data::legacy::*` in core `alfars-expr`**: Eliminate all `alfars_data::legacy::*` imports from `alfars-expr` core (moving `FactorValue.input_version_wire` out of L2 `FactorValue` into L3 `FactorValueRecord`).

### 3. Strict 3-Layer Split for Governance & `qcut` (Q3 & Q3b)

Split misplaced governance, identity, and portfolio-weight code cleanly across three layers:

1. **L2 Pure Compute Core (`alfars-expr::kernels::cs` & `eval`)**:
   - Retain exact `u128` 0-based `cs_qcut` (`0..=bins-1`) for Rust callers.
   - Unify the sole 1-based DSL operator `cs_qbucket(x, k)` (`1..=k`, avoiding synonym bloat) to delegate directly to `cs_qcut + 1`, deleting the approximate `f64` duplicate at `kernels.rs:5406`.
   - Retain `lag_factor_panel_once` in core `eval` (taking `&alfars_data::PanelWire` so `kernels` maintains its strict zero-`alfars-data` invariant; re-exported at crate root).
2. **L0b Domain Contracts (`alfars-contracts`)**:
   - Direct-cut external callers of the 6 Factor IDs (`FactorId`, `FactorDefinitionId`, `FactorEvaluationId`, `FactorReleaseId`, `FactorCandidateId`, `FactorResearchScopeId`) and lifecycle/freshness/admission enums directly to existing `alfars_contracts::domain_ids::expr` (removing duplicate re-exports from `alfars-expr`).
   - Sink the pure 2-variant `FactorDirection` (`Long`/`Reverse`) enum into `alfars-contracts`.
3. **Policy-Quarantined `alfars_expr::legacy::{factor_warehouse, registry, qcut}`**:
   - **`legacy::factor_warehouse`**: Quarantines misplaced L3 factor-warehouse governance (`factor_warehouse.rs`, `4,828 LOC`).
   - **`legacy::registry`**: Quarantines misplaced L3 registry/admission/dependency governance (`registry.rs`, `2,077 LOC` plus thin `deps`/`CsPipelineDecl` compatibility shims).
   - **`legacy::qcut`**: Quarantines portfolio-weight and formation-provenance carriers (`QcutLabels`, `QcutLabelId`, `QcutRule`, `QcutFormationState`, `FactorFormationPolicy`, `FactorWeightMatrix`, `FactorWeightSubject`, `factor_qcut_labels_from_panel`, `factor_weight_matrix`, `signed_top_bottom_weights`, `signed_top_bottom_row`), enforcing [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md)'s invariant that `alfars-expr` produces values, not target portfolio weights. `legacy::qcut` delegates all quantile binning directly to core `kernels::cs::cs_qcut` with zero algorithmic duplication.
   - **Mechanical enforcement (`tools/policy.toml`)**: Guard all three legacy submodules under `[architecture.legacy_quarantine]` with strict per-crate allowlists, zero crate-root `pub use` re-exports, zero `core → legacy` back-edges, and `[architecture.legacy_forbid_inherent_impls]` protecting core types (`Expr`, `CheckedExpr`, `OperatorRegistry`, `EvalEngine`, `FactorValue`, `FactorError`).

### 4. Target Acyclic Rust 2024 DAG & Numerical Engine Convergence (Q4)

Break all **6 internal cycles** by restructuring `alfars-expr` into a strict unidirectional Rust 2024 Edition DAG (`foo.rs` + `foo/*.rs`, zero `mod.rs`, zero `pub use ...::*`):

- **`error`** (leaf, 0 internal deps): Pure expression compilation, type-checking, numerical, and evaluation error taxonomy (removing `GoldenDrift` and `Storage`) plus leaf revision value types `FactorVersion` and `RevisionReason` (breaking `error <-> version <-> eval`).
- **`numerics/{exact, dd, qr, regression}`** (pure leaf → `error`; `numerics ⊥ ast`): Houses the **3 distinct numerical precision engines** behind a clean internal boundary, permanently breaking `kernels <-> fast_rolling`:
  1. `exact`: Exact `BigInt` dyadic arithmetic and 35-limb superaccumulator summation.
  2. `dd`: Certified 106-bit Double-Double arithmetic with automatic `BigInt` fallback.
  3. `qr` & `regression`: Equilibrated Householder QR decomposition and Bareiss exact OLS solvers.
- **`ast`** (leaf → `error`; `ast ⊥ numerics`): Pure expression AST, literals, value types, group keys, and canonical `Expr::render_source()`.
- **`operator`** (→ `{ast, error}`): Canonical operator descriptor, contract, boundary semantics, capability metadata, and `OperatorRegistry` (breaking `ast <-> operator`).
- **`checked`** (→ `{operator, ast, error}`): Checked AST-to-DAG validation, structural statistics, closure entries, and canonical `CheckedExpr::warmup_requirements(&OperatorRegistry)`.
- **`parser`** (→ `{checked, operator, ast, error}`): Checked expression/program parser (`parse_checked_expression`, `parse_checked_program`) plus explicit non-causal label-mode AST syntax guard/parser (keeping standard `parse_checked_*` 100% PIT-safe).
- **`kernels/{ts, cs, group, ewm, microstructure, peer_graph, tail_econ, calendar, pricing}`** (→ `{error, numerics, ast}`; `kernels ⊥ {operator, checked, parser}`):
  - Collapses the **23 duplicated row-major vs. column-slice pairs** across `kernels.rs` and `fast_rolling.rs` into unified kernel implementations backed by `numerics/`, preserving 100% bit-exact accuracy and 106-bit DD performance.
  - Defaults internal kernel functions to `pub(crate)`, eliminating the baseline public-API bloat (`210/302` zero-caller top-level `pub` items) and exposing only concrete caller-backed public APIs (`kernels::cs` stateless row transforms and exact `u128` `cs_qcut`).
- **`eval`** (→ `{error, ast, operator, checked, kernels, numerics}`): DAG evaluation engine with common subexpression elimination, partition evaluation (internalized, breaking `eval <-> eval_partition`), causal single-session `lag_factor_panel_once` (preserving `kernels`'s zero-`alfars-data` invariant), and L1 `alfars-data` read-view dispatch.
- **`legacy/{factor_warehouse, registry, qcut}`** (→ `core` only): One-way quarantined sink with zero `core → legacy` edges.

### Implemented Topology (Stages 1–3 Complete)

```mermaid
flowchart TB
    subgraph CORE["L2 Core · alfars-expr (Acyclic Rust 2024 DAG · #![forbid(unsafe_code)] · Pure Compute · Zero Disk IO)"]
        err["error (Pure Compile, Type, Numerical & Eval Errors · FactorVersion · RevisionReason · 0 Internal Deps)"]
        num["numerics (exact: BigInt + 35-Limb · dd: Certified 106-bit DD · qr & regression: Householder QR + Bareiss OLS)"]
        ast["ast (Expr · ValueType · Literal · FactorKey · Expr::render_source)"]
        op["operator (OperatorRegistry · Contracts · BoundarySemantics)"]
        chk["checked (CheckedExpr · DAG Validation · warmup_requirements)"]
        par["parser (parse_checked_expression · parse_checked_program · Explicit Label-Mode Guard)"]
        kern["kernels (ts · cs · group · ewm · microstructure · peer_graph · tail_econ · calendar · pricing · pub(crate) default)"]
        ev["eval (EvalEngine · CSE · Partition Eval · lag_factor_panel_once · L1 Panel Read Dispatch)"]

        num --> err
        ast --> err
        op --> ast
        op --> err
        chk --> op
        chk --> ast
        chk --> err
        par --> chk
        par --> op
        par --> ast
        par --> err
        kern --> num
        kern --> ast
        kern --> err
        ev --> chk
        ev --> op
        ev --> ast
        ev --> kern
        ev --> num
        ev --> err
    end

    subgraph LEGACY["alfars-expr::legacy (Policy-Quarantined · Allowlisted · Zero Core Back-Edges · Zero Core Inherent Impls)"]
        leg_fw["legacy::factor_warehouse (L3 Factor Warehouse Governance)"]
        leg_reg["legacy::registry (L3 Registry · Admission · Thin deps/CsPipelineDecl Shims)"]
        leg_qcut["legacy::qcut (Portfolio Weight & Formation Carriers · Delegates Binning to kernels::cs::cs_qcut)"]
    end

    subgraph L1["L1 Data-Plane · alfars-data (Consumed by eval Only · Zero legacy::* Imports)"]
        data_l1["Panel · PanelCore · VectorSlice · NeighborView · EventView"]
    end

    subgraph L0["L0 Foundation"]
        l0a["alfars-core (FieldName · stable_category_hash_i64 · Sha256Hex · time · codec)"]
        l0b["alfars-contracts (6 Factor IDs · Lifecycle/Freshness/Admission Enums · FactorDirection)"]
        l0f["alfars-finmath (norm_inv_scalar · Scalar Pricing Solvers)"]
    end

    LEGACY --> CORE
    ev --> data_l1
    kern --> l0f
    CORE --> l0a
    CORE --> l0b
```

### 5. Cross-Workspace Primitive Absorption & Negative Boundaries (Q5 — Replace-Don't-Append)

Absorb four fragmented expression primitives from L2/L3 crates and delete their duplicate implementations in the same stage:

| # | Source Locations Replaced | Target Location in `alfars-expr` | Convergence Outcome |
|---|---|---|---|
| **1** | `alfars-lab/src/factor_postprocess.rs` (MAD/Sigma/Quantile winsorize, FWL weighted group+covariate orthogonalization, ZScore/Rank/RankGauss) + 4 parallel CS row transforms in `alfars-strat/{linear_wf.rs, synthesis.rs}` and `alfars-lab/src/strat_factor_benchmarks.rs` + both duplicate `norm_ppf` copies | `kernels::cs` (stateless CS row kernels) + L0 `alfars_finmath::norm_inv_scalar` | Replaces dead stub `cs.rs`; single authoritative CS row transform engine across `expr`, `strat`, and `lab`; zero duplicate `norm_ppf` |
| **2** | Stale 6-operator warmup inference copy in `alfars-lab/src/factor_library.rs:241-323` | `CheckedExpr::warmup_requirements(&OperatorRegistry)` (`checked`) | Single registry-driven warmup inference covering the full operator set |
| **3** | Fragile raw-string parenthesis scanner in `alfars-lab/src/strat_label.rs:36-256` | AST-backed label syntax guard/parser (`parser`) | Explicit non-causal label-mode gate using canonical AST parsing while keeping standard `parse_checked_*` 100% PIT-safe |
| **4** | External AST-to-DSL printer in `alfars-mine/src/gp.rs:653-692` | `Expr::render_source()` (`ast`) | Canonical round-trip AST printer; GP evolution, crossover, mutation, and path scoring remain strictly in `alfars-mine` |

**Explicitly Rejected / Out-of-Scope (Preventing Scope Creep)**:

The following capabilities remain strictly **outside** `alfars-expr`:
- **`alfars-mine`**: GP evolution, crossover/mutation, LLM prompting, and CUDA behavioral similarity.
- **`alfars-risk`**: Barra-style covariance estimation, factor risk models, and ex-ante risk gates.
- **`alfars-book`**: Conic QP/SOCP optimization, KKT projection, and single-sleeve book construction.
- **`alfars-diag`**: Ex-post Rank IC, HAC t-stats, BH-FDR/DSR/PBO, and performance attribution.
- **`alfars-strat`**: ML models (LightGBM, walk-forward linear regressions, online experts).
- **`alfars-executor` / `t2_weights`**: Target-weight rebalance schedules, order matching, and execution simulation.
- **`alfars-finmath`**: Scalar financial math solvers (invoked by `kernels::pricing` and `kernels::cs`, never duplicated).
- **`alfars-lab` / `alfars-warehouse`**: `.afac` disk caches, research sessions, and artifact registry workflows.
- **Existing L0/L1 `legacy/` modules**: Governed by ADR-007/008/009 exit plans (apart from domino-deleting dead `expr_corpus.rs` and `oracle_export.rs`).

### 6. Safety Lockdown, Test Decoupling & CI Restoration (Q6)

- **Enable `#![forbid(unsafe_code)]`**: Replace the **1 production line** `ndarray::s![..valid_from, ..]` (`eval.rs:1195`) and **9 test lines** with safe slice/index helpers; add `#![forbid(unsafe_code)]` to `crates/alfars-expr/src/lib.rs` and register `"crates/alfars-expr/src/lib.rs"` in `tools/policy.toml [unsafe_audit.forbid_crates]`.
- **Eliminate production panic paths & lint debt**: Zero out all **23 production `.expect()` calls**, **20 production `assert!`/`assert_eq!` calls**, stale `#[allow(dead_code)]` suppressions, and **8 files** invoking `sha2` directly (delegating hashing to L0a `alfars-core`).
- **Restore 100% reproducible offline unit & contract testing in CI**:
  - Decouple all **461 `alfars-expr --lib` unit tests** from local TuShare lake artifacts (`oracle_export`, `UniverseLake`, missing `tests/golden/expr_corpus/`), using deterministic in-memory/synthetic fixtures labeled explicitly as synthetic.
  - Domino-delete `alfars-data/src/legacy/research/oracle_export.rs` (`1,649 LOC`).
  - Delete the **2 silent-skip early-return tests** in `crates/alfars-expr/tests/expr_contracts.rs`.
  - Move `FactorValue.input_version_wire` out of L2 `FactorValue` into L3 `FactorValueRecord` so core `alfars-expr` carries zero `alfars_data::legacy::*` imports.
  - Wire both `cargo test -p alfars-expr --lib` and `cargo test -p alfars --test expr_operator_expansion` into `Makefile` and `.github/workflows/ci.yml`.

### 7. Non-Negotiable Structural Invariants

1. **Strict Acyclic Core DAG**: `error` ← `{numerics, ast}` ← `operator` ← `checked` ← `parser`; `{error, numerics, ast}` ← `kernels`; `{error, ast, operator, checked, kernels, numerics}` ← `eval`; `numerics ⊥ ast`; `kernels ⊥ {operator, checked, parser}`; zero `core → legacy/` back-edges; Rust 2024 layout (`0` `mod.rs`, `0` `pub use *`).
2. **Pure, I/O-Free Compute Core**: Zero `std::fs`, `std::env`, `std::process`, `std::os`, `alfars-persistence`, `arrow`, `parquet`, `csv`, `bytes`, `tempfile`, `toml`, or `parking_lot` in `alfars-expr`; `alfars-data` read views enter strictly through `eval` with zero `alfars_data::legacy::*` imports.
3. **Values Only (ADR-006 Enforcement)**: Core `alfars-expr` produces factor values and quantile indices (`cs_qcut` / `cs_qbucket`), never target portfolio weights or L3 warehouse/registry state machines.
4. **Caller-Backed Public API Surface**: Internal numerical engines and kernels default to `pub(crate)`; public exports require concrete production callers.
5. **One-Way Policy-Guarded Legacy Quarantine**: `legacy/{factor_warehouse, registry, qcut}` is restricted by `tools/policy.toml` allowlists, forbidden from crate-root re-exports, and forbidden from defining inherent `impl` blocks on core types (`Expr`, `CheckedExpr`, `OperatorRegistry`, `EvalEngine`, `FactorValue`, `FactorError`).
6. **Panic-Safe & Unsafe-Free Execution**: `#![forbid(unsafe_code)]`, zero production `.unwrap()`/`.expect()`/`assert!`, zero stale `#[allow(dead_code)]`, zero direct `sha2` outside L0a `alfars-core`, and full offline `--lib` + `expr_operator_expansion` CI execution.

## Alternatives Rejected

- **Unifying Stage-1 `alfars-data/src/panel/dataspec/dsl*` (`2,902 LOC`) inside ADR-010**: `alfars-data` deeply traverses `DslAst` in 5 files (including `joins_intraday.rs`) and calls `alfars-finmath` from `joins_deriv.rs`. Folding Stage-1 unification into ADR-010 would entangle L1 tabular join semantics with L2 expression decomposition; keeping it explicitly deferred under a dedicated follow-up ADR lets Stage-1 eventually target the clean new `alfars-expr` AST/parser.
- **Quarantining `corpus.rs` (`10,852 LOC`) and `bulk.rs` (`1,577 LOC`) in `legacy/` instead of deleting them**: Both have **0 external callers**. Quarantining them would preserve 12.5k LOC of dead CLI code, keep 8 misplaced dependencies (`alfars-persistence`, `arrow`, `parquet`, `csv`, `bytes`, `tempfile`, `toml`, `parking_lot`) attached to `alfars-expr`, and block domino-deletion of `alfars-data/src/legacy/research/expr_corpus.rs` (`4,850 LOC`).
- **Keeping `qcut` portfolio-weight carriers or `factor_warehouse`/`registry` inside core `alfars-expr`**: Perpetuates ADR-006 layer inversions (L2 producing portfolio weights and hosting L3 warehouse governance) and leaves the `eval <-> registry -> cs -> eval` cycle intact.
- **Adding synonym quantile DSL operators alongside `cs_qbucket` or keeping the approximate `f64` implementation**: Expands DSL vocabulary without semantic benefit while leaving a floating-point rounding divergence from exact `u128` `cs_qcut`. Delegating `cs_qbucket(x, k)` to `cs_qcut + 1` yields a single exact engine.
- **Splitting `alfars-expr` into multiple L2 crates (e.g., `alfars-numerics` + `alfars-kernels` + `alfars-expr`)**: Adds cross-crate boilerplate and Cargo graph depth without isolating any heavy native dependency (`alfars-expr` has zero heavy native deps once I/O crates are pruned). An internal acyclic Rust 2024 module DAG achieves full separation at zero workspace-graph cost.
- **Keeping `ndarray::s![]` and leaving `alfars-expr` outside `#![forbid(unsafe_code)]`**: Sacrifices crate-wide compile-time unsafe guarantees over a single production indexing line (`eval.rs:1195`) and 9 test lines.
- **Leaving `--lib` unit tests gated on local TuShare lake paths**: Masks regressions in 461 expression unit tests on every clean CI runner and keeps `alfars-data/src/legacy/research/oracle_export.rs` (`1,649 LOC`) alive solely for local developer fixtures.

## Staged Migration Plan

Implementation proceeds after Phase 0B specifications and algorithm design notes are ratified, sliced vertically into three stages so `make check` and `make test` remain green at every boundary:

| Stage | Scope | Entry Criteria | Exit Criteria |
|---|---|---|---|
| **Stage 1: Prune, Seam Cut, Quarantine, Acyclic DAG & Unsafe Lockdown** | Delete dead CLI harnesses (`corpus.rs`, `corpus_tests`, `bulk.rs` — `12,503 LOC`), dead zero-caller modules/APIs (`mine.rs`, dead `cs.rs`, golden-diff types in `version.rs`, `FactorStream`, `DebugSnapshot`, `EvalRequest`, `ExprBuilder`, `Preflight*`, `qcut_weights`, `factor_qcut_labels`, deprecated parsers, dead `DependencyGraph` methods, `FactorReservationInput`, `FactorError::{GoldenDrift, Storage}`), 8 misplaced prod deps, 3 dead dev-deps + redundant `parquet`, and dead `alfars-cli → alfars-expr` dep; domino-delete `alfars-data/src/legacy/research/expr_corpus.rs` (`4,850 LOC`); lift `FieldName` + `stable_category_hash_i64` to L0a `alfars-core` and add public `Panel` read accessors; direct-cut 6 Factor IDs + lifecycle/freshness/admission enums to L0b `alfars_contracts::domain_ids::expr` and sink `FactorDirection` into `alfars-contracts`; quarantine `legacy/{factor_warehouse, registry, qcut}` behind `tools/policy.toml` allowlists + `legacy_forbid_inherent_impls`; unify `cs_qbucket` → `cs_qcut + 1`; establish acyclic Rust 2024 module DAG breaking all 6 internal cycles; replace `ndarray::s![]` (1 prod + 9 test lines) and enable `#![forbid(unsafe_code)]` + `tools/policy.toml [unsafe_audit.forbid_crates]`. | ADR-010 architecture, Phase 0B specs, and algorithm design notes ratified; baseline `make check` and `make test` green. | Zero `std::fs`/`std::env`/`std::process`/`std::os` and zero 8 misplaced deps in `alfars-expr`; `expr_corpus.rs` deleted from L1; 0 internal cycles; policy-guarded `legacy/` allowlists and `legacy_forbid_inherent_impls` passing `check_policy.py`; `#![forbid(unsafe_code)]` locked; `make check` + `make test` green. |
| **Stage 2: Vertical Primitive Absorption & Numerical/Kernel Convergence** | Vertically absorb all 4 workspace primitives (Replace-Don't-Append): (1) stateless CS row kernels (`alfars-lab/src/factor_postprocess.rs` + 4 parallel CS row transforms in `alfars-strat`/`alfars-lab`) into `kernels::cs` and delete both `norm_ppf` copies in favor of L0 `alfars_finmath::norm_inv_scalar`; (2) `CheckedExpr::warmup_requirements(&OperatorRegistry)` replacing `alfars-lab/src/factor_library.rs:241-323`; (3) AST-backed non-causal label syntax guard/parser replacing `alfars-lab/src/strat_label.rs:36-256`; (4) `Expr::render_source()` replacing `alfars-mine/src/gp.rs:653-692`; converge all 3 precision engines into `numerics/{exact, dd, qr, regression}` and collapse the 23 duplicated row-major vs. column-slice pairs across `kernels.rs` and `fast_rolling.rs` into `kernels/{ts, cs, group, ewm, microstructure, peer_graph, tail_econ, calendar, pricing}`; demote internal kernels to `pub(crate)` keeping only concrete caller-backed public exports. | Stage 1 merged and green. | Zero parallel CS postprocess/row-transform stacks in `lab`/`strat`; zero duplicate `norm_ppf`, warmup inference, label paren scanner, or AST source printer; all 23 duplicated kernel pairs collapsed with bit-exact parity preserved; internal kernels `pub(crate)`; `make check` + `make test` green. |
| **Stage 3: Safety Hygiene, Test Decoupling, CI Restoration & Closeout** | Eliminate all 23 prod `.expect()`, 20 prod `assert!`/`assert_eq!`, stale `#[allow(dead_code)]`, and 8-file direct `sha2` (delegating to L0a `alfars-core`); decouple all 461 `alfars-expr --lib` unit tests from local TuShare lake artifacts; domino-delete `alfars-data/src/legacy/research/oracle_export.rs` (`1,649 LOC`); delete 2 silent-skip tests in `tests/expr_contracts.rs`; move `FactorValue.input_version_wire` to L3 `FactorValueRecord` achieving zero `alfars_data::legacy::*` in core `alfars-expr`; wire `cargo test -p alfars-expr --lib` and `cargo test -p alfars --test expr_operator_expansion` into `Makefile` and `.github/workflows/ci.yml`; update user guides, living docs, and ADR-010 status to Implemented. | Stage 2 merged and green. | Zero prod `.unwrap()`/`.expect()`/`assert!`/stale `#[allow(dead_code)]`/direct `sha2`; zero `alfars_data::legacy::*` in core `alfars-expr`; `oracle_export.rs` deleted from L1; all `--lib` and `expr_operator_expansion` tests running green offline in `Makefile` & CI; `make check` + `make test` + `make demo` green. |

## Consequences

- **Expected Benefits**:
  - Sheds **~13,700+ LOC** of dead harnesses/APIs inside `alfars-expr` and domino-deletes **6,499 LOC** (`expr_corpus.rs` + `oracle_export.rs`) from L1 `alfars-data::legacy::research`, while removing **8 misplaced production dependencies** and **4 dead/redundant dev dependencies**.
  - Transforms `alfars-expr` from a cyclic 65k-LOC monolith into an acyclic, `#![forbid(unsafe_code)]`, I/O-free pure-compute crate with three cleanly separated numerical engines (`exact`, `dd`, `qr`/`regression`) and zero duplicated row-major/column-slice kernels.
  - Eliminates four cross-crate duplications across `alfars-lab`, `alfars-strat`, and `alfars-mine`, enforces ADR-006's values-only invariant, and restores offline CI verification over 461 previously unrun `--lib` unit tests plus `expr_operator_expansion`.
- **Trade-offs & Risks**:
  - **Bit-exact numerical preservation during kernel convergence**: Collapsing 23 row-major vs. column-slice pairs across `kernels.rs` and `fast_rolling.rs` requires strict bit-exact regression verification against the 35-limb superaccumulator, 106-bit Double-Double fallback thresholds, and Criterion benchmarks (`crates/alfars/benches/expr_eval.rs`) so performance and precision never regress.
  - **Cross-crate import churn from L0b direct-cut and `legacy/` quarantine**: Moving the 6 Factor IDs, lifecycle/freshness/admission enums, and `FactorDirection` to `alfars-contracts` and quarantining `legacy/{factor_warehouse, registry, qcut}` touches downstream L2/L3/L4 callers in Stage 1; mitigated by keeping all changes internal to the single workspace and locking allowlists in `tools/policy.toml`.
  - **Deferred Stage-1 DSL convergence (`ADR-008 Frozen Debt #1`)**: Leaves `alfars-data/src/panel/dataspec/dsl*.rs` (`2,902 LOC`) frozen in L1 until a dedicated unification ADR runs against the clean post-ADR-010 `alfars-expr` frontend.

### Verified Baseline vs. Final Implementation Metrics

| Metric | Pre-ADR-010 Baseline | Post-ADR-010 Final (Verified, Stages 1–3 Complete) |
|---|---|---|
| `crates/alfars-expr/src` Footprint & Pruning | `65,013 LOC` (`32` files: `40,794` prod / `24,219` test; `12,503 LOC` dead CLI harnesses) | **`43,234 LOC`** (`31` files: **`30,819` prod** [`24,832` core + `5,987` quarantined `legacy/`] / **`12,415` unit-test** — net **`-21,779 LOC` / `-33.5%`**, `-9,975` prod LOC even after 4 workspace primitive absorptions) + **`-6,499 LOC`** domino-deleted in `alfars-data::legacy::research` (`expr_corpus.rs` + `oracle_export.rs`) |
| Production & Dev Dependencies | `8` misplaced prod deps (`alfars-persistence`, `arrow`, `bytes`, `csv`, `parquet`, `parking_lot`, `tempfile`, `toml`) + direct `sha2` (8 files) + `4` dead/redundant dev-deps + dead `alfars-cli → alfars-expr` | **`13` pure-compute prod deps** & **`3` dev deps** (`alfars-data [test-support]`, `approx`, `proptest`); **0** misplaced prod/dev deps; **0** `std::fs`/`std::env`/`std::process`/`std::os` in prod; **0** direct `sha2` (delegated to L0a `alfars-core`); dead `alfars-cli → alfars-expr` severed |
| Internal Module Graph & Kernel Convergence | `6` mutual internal cycles (`11+` modules in 1 SCC); `23` duplicated row-major vs. column-slice pairs; `210/302` zero-caller `pub` items | **0** internal cycles (strict Rust 2024 DAG, `0` `mod.rs`); **0** duplicated kernel pairs (`numerics/{exact, dd, qr, regression}` + `kernels/{ts, cs, group, ewm, microstructure, peer_graph, tail_econ, calendar, pricing, regression_cs}`); internal kernels `pub(crate)` with `deny(unreachable_pub)` |
| L0/L1/L3 Boundary & Primitive Convergence | Direct `alfars_data::storage::sources::*` & `alfars_data::legacy::*`; L3 governance & `qcut` weights in core; duplicate `cs_qbucket`, `norm_ppf`, CS row transforms, warmup inference, label paren scanner, AST printer | Frontend 100% decoupled from `alfars-data`; `eval` reads public `Panel` views only (**0** `alfars_data::legacy::*` in core); L0a `FieldName`/`stable_category_hash_i64` lifted; L0b IDs & `FactorDirection` cut; `legacy/{factor_warehouse, registry, qcut}` policy-guarded; `cs_qbucket` → `cs_qcut + 1`; all 4 workspace primitives absorbed (Replace-Don't-Append) |
| Safety Ratchet & Offline CI Coverage | Omitted from `#![forbid(unsafe_code)]` (1 prod + 9 test `ndarray::s![]`); `23` prod `.expect()`, `20` prod `assert!`; `--lib` tests & `expr_operator_expansion` omitted from CI; `2` silent-skip tests | **`#![forbid(unsafe_code)]`** locked in `tools/policy.toml` (`17` crates); **7/7 strict lint ratchet** locked; **0** prod `.unwrap()`/`.expect()`/`assert!`/stale `#[allow(dead_code)]`; **0** silent-skip tests; **`230` `--lib` unit tests** (`0` ignored, `0` warnings) + **`42` integration tests** (`7` files, `5,245 LOC`) + **`21` `expr_operator_expansion` tests** running green offline in `Makefile` & CI |
