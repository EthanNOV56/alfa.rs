# `alfars-expr` Architecture

> Layer: **L2 Pure-Compute Expression Plane (`alfars-expr`)** · Governing ADR: [ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md) (**Implemented — Stages 1–3 Complete**)
> Scope: **Living architecture & boundaries** — behavioral specifications live in [`specifications/l2/alfars-expr/`](../../../specifications/l2/alfars-expr/) and algorithm design notes live in [`algorithms/l2/alfars-expr/`](../../../algorithms/l2/alfars-expr/).

## Purpose & Responsibility Boundaries

- **Owns (Implemented — ADR-010)**:
  - Pure expression error taxonomy and leaf revision value types (`error`: `FactorError`, `ReferenceKind`, `FactorVersion`, `RevisionReason`) covering parsing, type checking, numerical boundaries, and evaluation failures (with zero storage or golden-diff error variants).
  - Three isolated numerical precision engines (`numerics`): exact `BigInt` dyadic arithmetic and 35-limb superaccumulator summation (`numerics::exact`), certified 106-bit Double-Double arithmetic with `BigInt` fallback (`numerics::dd`), and equilibrated Householder QR + Bareiss exact OLS (`numerics::{qr, regression}`).
  - Expression AST (`ast`) including canonical AST-to-source rendering (`Expr::render_source()`), operator contracts/metadata (`operator`), checked AST-to-DAG validation and registry-driven warmup inference (`checked::CheckedExpr::warmup_requirements`), and checked expression/program parsing plus an explicit non-causal label-mode AST syntax guard (`parser`).
  - Unified rolling, cross-sectional, group, exponential moving (`sma`, `ema`, `ts_decay_exp`), microstructure, peer-graph, tail-economics, single-panel `1D→1W/1M/1Q` calendar resampling, and pricing-dispatch kernels (`kernels`), including stateless cross-sectional row transforms (MAD/Sigma/Quantile winsorize, FWL weighted group+covariate orthogonalization, ZScore/Rank/RankGauss), exact `u128` 0-based `cs_qcut` (`0..=bins-1`), and unified 1-based DSL `cs_qbucket(x, k)` (`1..=k` delegating to `cs_qcut + 1`).
  - Canonical open-source expression catalogs (`catalog`: 450 factors — Microsoft Qlib Alpha158 [158], WorldQuant Alpha101 [101], Guotai Junan Alpha191 [191], mirrored 1:1 in `alfars.alpha_zoo` with PIT-safe 3-valued `lt3` comparisons on `alpha062`/`alpha092`, [ADR-025](../../../decisions/ADR-025-akshare-first-class-source-alpha-zoo-and-engine-perf.md)) and pure in-memory DAG evaluation (`eval`) with cross-factor structural CSE DAG (`eval/batch_cse.rs`), Dekker/106-bit DD fast-path kernels (`ts_corr`, `sma`/`ema`, `cs_zscore`, `ts_regresi`), partition evaluation, causal single-session `lag_factor_panel_once`, and read-only consumption of L1 `alfars-data` panel views (`Panel`, `PanelCore`, `PanelWire`, `VectorSlice`, `NeighborView`, `EventView`).
- **Does NOT own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Filesystem, environment, CLI harnesses, or disk persistence** → owned by L1 `alfars-persistence` / L4 `alfars-cli` (delete zero-caller `corpus.rs`, `bulk.rs`, and all `std::fs`/`std::env`/`std::process`/`std::os` calls; drop `alfars-persistence`, `arrow`, `bytes`, `csv`, `parquet`, `parking_lot`, `tempfile`, `toml`).
  - **Factor identity IDs & shared domain enums** → owned by L0b `alfars-contracts` (6 Factor IDs and lifecycle/freshness/admission enums belong in `alfars_contracts::domain_ids::expr`; pure 2-variant `FactorDirection` sinks into `alfars-contracts`).
  - **Shared field naming, deterministic category hashing & SHA-256 hashing** → owned by L0a `alfars-core` (`FieldName`, `stable_category_hash_i64`, `Sha256Hex`).
  - **Scalar financial mathematics & normal inverse CDF** → owned by L0 `alfars-finmath` (`alfars_finmath::norm_inv_scalar` replaces duplicate `norm_ppf` implementations; scalar pricing solvers are invoked, never duplicated).
  - **L3 factor-warehouse, registry, reservation & admission governance** → belongs in L3 `alfars-warehouse` / `alfars-lab` (quarantined in `legacy::{factor_warehouse, registry}` until downstream exit).
  - **Target portfolio-weight formation & provenance carriers (`QcutLabels`, `FactorWeightMatrix`, `signed_top_bottom_*`)** → enforces [ADR-006](../../../decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md)'s rule that `alfars-expr` produces factor values, never target portfolio weights (quarantined in `legacy::qcut`).
  - **Stage-1 tabular DSL (`alfars-data/src/panel/dataspec/dsl*.rs`, `2,902 LOC` — `ADR-008 Frozen Debt #1`)** → **explicitly deferred** to a dedicated Stage-1/Stage-2 `DataSpec` unification ADR so Stage-1 convergence targets the clean post-ADR-010 AST/parser (`alfars-data` traverses `DslAst` in 5 files including `joins_intraday.rs`, and `joins_deriv.rs` independently calls `alfars-finmath`).
  - **Out-of-scope domain engines (explicitly rejected scope creep)**:
    - GP evolution, crossover/mutation, LLM mining, and CUDA similarity (`alfars-mine`).
    - Barra covariance and ex-ante factor risk models (`alfars-risk`).
    - Linearly constrained convex QP optimization, exact KKT projection, ERC risk budgeting, and single-book heuristic allocation (`alfars-book`).
    - Ex-post Rank IC, HAC, BH-FDR/DSR/PBO, and attribution (`alfars-diag`).
    - ML models (`alfars-strat`).
    - Rebalance/execution simulation and `t2_weights` (`alfars-executor`).
    - `.afac` disk caches and research workflows (`alfars-lab` / `alfars-warehouse`).
    - Existing L0/L1 `legacy/` modules (apart from domino-deleting dead `expr_corpus.rs` and `oracle_export.rs`).

## Baseline vs. Implemented Architecture (ADR-010)

> **Status**: `ADR-010` is **Implemented (Stages 1–3 Complete)**. The table below records verified pre-ADR-010 baseline metrics alongside final post-ADR-010 measurements.

| Dimension | Pre-ADR-010 Baseline | Post-ADR-010 Implemented (Verified) |
|---|---|---|
| **Crate Footprint & Dead Code** | `32` `src/*.rs` files / **`65,013 LOC`** (`40,794` prod + `24,219` test), `6` `tests/*.rs` (`4,545 LOC`), `0` `benches/` (`crates/alfars/benches/expr_eval.rs`), `0` `mod.rs`; included `12,503 LOC` of 0-caller CLI harnesses (`corpus.rs` 10,852 + `corpus_tests` 74 + `bulk.rs` 1,577) plus ~1.2k LOC of 0-caller APIs. | **`31` `src/*.rs` files / `43,234 LOC`** (**`30,819` prod** [`24,832` core + `5,987` quarantined `legacy/`] + **`12,415` unit-test** — net **`-21,779 LOC` / `-33.5%`**), **`7` `tests/*.rs` (`5,245 LOC`, `42` integration tests)**; domino-deleted **`6,499 LOC`** in `alfars-data/src/legacy/research/{expr_corpus.rs (4,850), oracle_export.rs (1,649)}`. |
| **Internal Module Graph** | **6 mutual internal cycles** collapsing 11+ modules into one global SCC (`error <-> version <-> eval`, `ast <-> operator`, `kernels <-> fast_rolling`, `registry <-> deps`, `eval <-> registry -> cs -> eval`, `eval <-> eval_partition`). | **Strict acyclic Rust 2024 DAG (`0` cycles, `0` `mod.rs`)**: `error` ← `{numerics, ast}` ← `operator` ← `checked` ← `parser`; `{error, numerics, ast}` ← `kernels`; `{error, ast, operator, checked, kernels, numerics}` ← `eval`; `core` ← `legacy`. |
| **Kernel & Numerical Structure** | `23` duplicated row-major vs. column-slice pairs split across `kernels.rs` and `fast_rolling.rs`; duplicate approximate `f64` `cs_qbucket`; duplicate `kernels::norm_ppf`. | 3 precision engines unified under `numerics/{exact, dd, qr, regression}`; all 23 kernel pairs collapsed under `kernels/*` with 100% bit-exact accuracy and 106-bit DD performance; `cs_qbucket` → `cs_qcut + 1`; `norm_ppf` → `alfars_finmath::norm_inv_scalar`. |
| **Public API Surface** | `210` of `302` top-level `pub` items had **0 external callers** (`27/27` in `fast_rolling`, `106/107` in `kernels`). | Internal kernels are `pub(crate)` under `#![cfg_attr(not(test), deny(unreachable_pub, ...))]`; public exports are restricted strictly to caller-backed APIs (`kernels::cs` row transforms, `cs_qcut`, `lag_factor_panel_once`, core compiler/eval APIs). |
| **Dependencies & L1 Seam** | `8` misplaced prod deps (`alfars-persistence`, `arrow`, `bytes`, `csv`, `parquet`, `parking_lot`, `tempfile`, `toml`), `8`-file inline `sha2`, `3` dead dev-deps (`flate2`, `rand`, `rand_distr`) + redundant `parquet`, dead `alfars-cli → alfars-expr`; raw `alfars_data::storage::sources::*` & `alfars_data::legacy::*` reaches. | **`13` prod deps & `3` dev deps** (`alfars-data [test-support]`, `approx`, `proptest`); **0** misplaced I/O deps, **0** `std::fs`/`std::env`/`std::process`/`std::os` in prod, **0** direct `sha2` (via L0a `alfars-core`); frontend decoupled from `alfars-data`; only `eval` consumes public `Panel` views (**0** `alfars_data::legacy::*` in core). |
| **Governance & `qcut` Ownership** | `factor_warehouse.rs` (`4,828 LOC`), `registry.rs` (`2,077 LOC`), and `qcut` portfolio-weight carriers lived in core with crate-root re-exports alongside duplicate L0b Factor IDs/enums. | 6 Factor IDs & lifecycle/freshness/admission enums direct-cut to L0b `alfars_contracts::domain_ids::expr`; `FactorDirection` sunk into `alfars-contracts`; `legacy/{factor_warehouse, registry, qcut}` quarantined under `tools/policy.toml` (0 root re-exports, 0 core back-edges, 0 inherent core impls). |
| **Safety & CI Coverage** | Omitted from `#![forbid(unsafe_code)]` (1 prod + 9 test `ndarray::s![]`); `23` prod `.expect()`, `20` prod `assert!`/`assert_eq!`, stale `#[allow(dead_code)]`; `--lib` tests & `expr_operator_expansion` omitted from `Makefile`/CI; `2` silent-skip tests in `tests/expr_contracts.rs`. | **`#![forbid(unsafe_code)]`** locked in `tools/policy.toml [unsafe_audit.forbid_crates]`; **7/7 strict lint ratchet** locked; **0** prod `.unwrap()`/`.expect()`/`assert!`/stale `#[allow(dead_code)]`; **`230` `--lib` unit tests** (`0` ignored, `0` warnings) + **`42` integration tests** + **`21` `expr_operator_expansion` tests** running green offline in `Makefile` & CI; **0** silent-skip tests. |

## Cross-Layer Seam: Frontend vs. Backend (`alfars-expr` ↔ L0/L1)

ADR-010 enforces a clean separation between `alfars-expr`'s pure compilation/numerical frontend and its L1 data-view evaluation backend:

```text
[L2 Frontend · Zero alfars-data Coupling]
  error · numerics · ast · operator · checked · parser · kernels
       │                                                     │
       │ (FieldName · stable_category_hash_i64 · Sha256Hex)  │ (norm_inv_scalar · scalar pricing)
       ▼                                                     ▼
[L0a alfars-core]                                    [L0 alfars-finmath]
       ▲
[L0b alfars-contracts]  (6 Factor IDs · lifecycle/freshness/admission enums · FactorDirection)

[L2 Evaluation Backend · Read-Only L1 Views Only]
  eval  ──────▶  L1 alfars-data::{Panel, PanelCore, VectorSlice, NeighborView, EventView}
                 (Zero alfars_data::legacy::* · Zero raw storage::sources::* static reaches)
```

- **L0a lift**: `FieldName` and deterministic `stable_category_hash_i64` move into L0a `alfars-core`.
- **L1 `Panel` accessors**: Raw reaches into `alfars_data::storage::sources::{stable_category_hash_i64, lookup_category_label, lookup_instrument_symbol}` are replaced by public read accessors on `Panel`.
- **L3 provenance boundary**: `FactorValue.input_version_wire` moves out of L2 `FactorValue` into L3 `FactorValueRecord` so core `alfars-expr` holds zero `alfars_data::legacy::*` dependencies.
- **Stage-1 Tabular DSL (`ADR-008 Frozen Debt #1`, `2,902 LOC`)**: Remains explicitly frozen in L1 `alfars-data` and deferred to a dedicated Stage-1/Stage-2 `DataSpec` unification ADR.

## Implemented Core Topology (Rust 2024 Edition)

```mermaid
flowchart TB
    subgraph CORE["L2 Core · alfars-expr (Acyclic Rust 2024 DAG · #![forbid(unsafe_code)] · Pure Compute)"]
        err["error (Compile · Type · Numerical · Eval Errors · FactorVersion · RevisionReason · 0 Internal Deps)"]
        num["numerics (exact · dd · qr · regression)"]
        ast["ast (Expr · Literal · ValueType · FactorKey · render_source)"]
        op["operator (OperatorRegistry · Contracts · BoundarySemantics)"]
        chk["checked (CheckedExpr · DAG Validation · warmup_requirements)"]
        par["parser (parse_checked_expression · parse_checked_program · Label-Mode AST Guard)"]
        kern["kernels (ts · cs · group · ewm · microstructure · peer_graph · tail_econ · calendar · pricing · regression_cs)"]
        ev["eval (EvalEngine · CSE · Partition Eval · lag_factor_panel_once · L1 Panel Dispatch)"]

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

    subgraph LEGACY["alfars-expr::legacy (Policy-Quarantined · Allowlisted · Zero Core Back-Edges)"]
        leg_fw["legacy::factor_warehouse (L3 Factor Warehouse Governance)"]
        leg_reg["legacy::registry (L3 Registry · Admission · contract_decls Shims)"]
        leg_qcut["legacy::qcut (Portfolio Weight & Formation Carriers · Delegates to kernels::cs::cs_qcut)"]
    end

    LEGACY --> CORE
```

```text
crates/alfars-expr/src/              # Implemented Rust 2024 Layout (31 files · 43,234 LOC · 0 mod.rs)
├── lib.rs                           # `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet, explicit caller-backed exports, zero legacy root re-exports
├── error.rs                         # [Leaf · 0 internal deps] Pure compile/type/numerical/eval error taxonomy + `FactorVersion`/`RevisionReason`
├── numerics.rs                      # [Pure Leaf → error; numerics ⊥ ast] Unified precision engines:
├── numerics/
│   ├── exact.rs                     #   Exact `BigInt` dyadic arithmetic & 35-limb superaccumulator summation
│   ├── dd.rs                        #   Certified 106-bit Double-Double arithmetic with automatic `BigInt` fallback
│   ├── qr.rs                        #   Equilibrated Householder QR decomposition
│   └── regression.rs                #   Bareiss exact OLS & cross-sectional/rolling regression solvers
├── ast.rs                           # [Leaf → error; ast ⊥ numerics] `Expr`, `ValueType`, `Literal`, `FactorKey`, `Expr::render_source()`
├── operator.rs                      # [→ {ast, error}] `OperatorRegistry`, contracts, boundary & domain semantics
├── checked.rs                       # [→ {operator, ast, error}] `CheckedExpr`, DAG validation, `warmup_requirements(&OperatorRegistry)`
├── parser.rs                        # [→ {checked, operator, ast, error}] `parse_checked_{expression,program}` + explicit label-mode AST guard
├── kernels.rs                       # [→ {error, numerics, ast}; pub(crate) default] Unified rolling/CS kernels (23 duplicate pairs collapsed):
├── kernels/
│   ├── ts.rs                        #   Rolling/time-series kernels (unified over `numerics/{exact, dd, qr, regression}`)
│   ├── cs.rs                        #   Stateless CS row transforms (winsorize, FWL orthogonalize, ZScore/Rank/RankGauss), exact `u128` `cs_qcut`
│   ├── group.rs                     #   Group-wise cross-sectional statistics
│   ├── ewm.rs                       #   Exponentially weighted moving kernels
│   ├── microstructure.rs            #   Intraday & microstructure kernels
│   ├── peer_graph.rs                #   Graph / neighbor-view aggregation kernels
│   ├── tail_econ.rs                 #   Tail risk & econometrics kernels
│   ├── calendar.rs                  #   Single-panel causal `1D→1W/1M/1Q` calendar resampling
│   ├── pricing.rs                   #   L0 `alfars-finmath` pricing operator dispatch
│   └── regression_cs.rs             #   Cross-sectional multivariate & weighted regression kernels
├── eval.rs                          # [→ {error, ast, operator, checked, kernels, numerics}] `EvalEngine`, CSE, `FactorValue`, `lag_factor_panel_once`, L1 `Panel` read dispatch
├── eval/
│   └── partition.rs                 #   Internalized partition evaluator (breaks `eval <-> eval_partition`)
├── legacy.rs                        # [Quarantine] Policy-guarded sink; zero core back-edges; zero inherent impls on core types
├── legacy/
│   ├── contract_decls.rs            #   Quarantined legacy contract & `CsPipelineDecl` declaration shims
│   ├── factor_warehouse.rs          #   Misplaced L3 factor-warehouse governance
│   ├── registry.rs                  #   Misplaced L3 registry/admission governance
│   └── qcut.rs                      #   Misplaced portfolio-weight/formation carriers (delegates binning directly to `kernels::cs::cs_qcut`)
├── property_tests.rs                # [#[cfg(test)]] Deterministic offline `proptest` construction & equivalence suites
└── tests.rs                         # [#[cfg(test)]] Offline deterministic compiler, evaluator, hygiene & registry unit suites
```

### Internal Acyclic Dependency Rules

- **Strict Core DAG**:
  - `error` has **0 internal dependencies** (pure leaf).
  - `numerics` → `error`; `ast` → `error`; **`numerics ⊥ ast`**.
  - `operator` → `{ast, error}` (breaks baseline `ast <-> operator`).
  - `checked` → `{operator, ast, error}`.
  - `parser` → `{checked, operator, ast, error}`.
  - `kernels` → `{error, numerics, ast}`; **`kernels ⊥ {operator, checked, parser}`** (breaks baseline `kernels <-> fast_rolling`).
  - `eval` → `{error, ast, operator, checked, kernels, numerics}` (internalizes `eval/partition`, breaking baseline `eval <-> eval_partition`, `error <-> version <-> eval`, and `eval <-> registry -> cs -> eval`).
- **One-Way Legacy Isolation**:
  - `legacy` → Core domains only. No core module may import `crate::legacy::*`.
  - `legacy/` modules are mechanically forbidden from writing inherent `impl` blocks for core types (`Expr`, `CheckedExpr`, `OperatorRegistry`, `EvalEngine`, `FactorValue`, `FactorError`) via `tools/policy.toml [architecture.legacy_forbid_inherent_impls]`.

## Core Module Boundaries, Numerical Engines & Visibility

| Module | Owns | Strictly Forbidden |
|---|---|---|
| **`error`** | Pure compile, type-check, numerical, resource-limit, and evaluation error variants (`FactorError`, `ReferenceKind`), plus leaf revision value types (`FactorVersion`, `RevisionReason`) | `GoldenDrift`, `Storage`, `std::io::Error` disk storage errors, L3 warehouse/registry errors |
| **`numerics`** | Three precision engines: `exact` (`BigInt` dyadic + 35-limb superaccumulator), `dd` (certified 106-bit Double-Double with `BigInt` fallback), `qr`/`regression` (equilibrated Householder QR + Bareiss exact OLS) | `ast`/`operator`/`eval` imports, `alfars-data` imports, panicking `.expect()`/`assert!` |
| **`ast`** | `Expr`, `ValueType`, `Literal`, `FactorKey`, `GroupKeyDecl`, `VecReduceOp`, `Expr::render_source()` | `OperatorRegistry` references, evaluation state, GP mutation/crossover logic (`alfars-mine`) |
| **`operator`** | `OperatorRegistry`, `OperatorContract`, `BoundarySemantics`, `DomainSemantics`, capability metadata | Dead `Preflight*` types, runtime evaluation dispatch, warehouse registration |
| **`checked`** | `CheckedExpr`, structural validation, operator construction closures, `CheckedExpr::warmup_requirements(&OperatorRegistry)` | Dead `ExprBuilder`/`ExprDraftId`, L1 panel I/O, warehouse release records |
| **`parser`** | `parse_checked_expression`, `parse_checked_program`, explicit non-causal label-mode AST syntax guard/parser | Deprecated unchecked `parse_expression`/`parse_program`, allowing non-causal label operators in standard PIT-safe parsing |
| **`kernels`** | Unified rolling, CS, group, EWM, microstructure, peer-graph, tail-econ, calendar resampling, and pricing-dispatch kernels (`pub(crate)` by default; exports `kernels::cs` row transforms and exact `u128` `cs_qcut`) | Parallel `fast_rolling` duplicates, approximate `f64` `cs_qbucket` duplicate, local `norm_ppf` (must call `alfars_finmath::norm_inv_scalar`), portfolio weight carriers, `alfars-data` panel imports |
| **`eval`** | `EvalEngine`, CSE DAG scheduling, partition execution, `FactorValue`, causal single-session `lag_factor_panel_once`, read-only L1 `Panel`/`PanelWire`/`VectorSlice`/`NeighborView`/`EventView` dispatch, unified `cs_qbucket(x, k) = cs_qcut + 1` | `alfars_data::legacy::*`, raw `alfars_data::storage::sources::*`, `ndarray::s![]`, `FactorStream`, `DebugSnapshot`, `EvalRequest`, `FactorValue.input_version_wire` |

### Quantile Binning Unification (`cs_qcut` & `cs_qbucket`)

- **Rust API (`kernels::cs::cs_qcut`)**: Retains exact `u128` 0-based quantile binning (`0..=bins-1`) as the single authoritative binning engine.
- **DSL Operator (`cs_qbucket(x, k)`)**: Remains the sole 1-based DSL quantile-bucket operator (`1..=k`, avoiding synonym bloat) and delegates directly to `cs_qcut + 1`, deleting the approximate `f64` duplicate in `kernels.rs:5406`.
- **Legacy Weight Carriers (`legacy::qcut`)**: Delegates binning directly to `kernels::cs::cs_qcut` with zero duplication.

## Policy-Quarantined `legacy/` Boundaries & L0b Direct-Cut

### L0b Direct-Cut (`alfars-contracts`)

- External callers of the **6 Factor IDs** (`FactorId`, `FactorDefinitionId`, `FactorEvaluationId`, `FactorReleaseId`, `FactorCandidateId`, `FactorResearchScopeId`) and lifecycle/freshness/admission enums direct-cut to existing `alfars_contracts::domain_ids::expr`.
- Pure 2-variant `FactorDirection` (`Long`/`Reverse`) sinks into `alfars-contracts`.

### Quarantined Submodules (`tools/policy.toml [architecture.legacy_quarantine]`)

| Legacy Submodule | Quarantined Responsibility | Zero-Duplication & Policy Rules | Exit Direction |
|---|---|---|---|
| `legacy::factor_warehouse` | L3 factor-warehouse definitions, candidates, releases, revision chains, universe declarations, alias projection (`factor_warehouse.rs`, `4,828 LOC` baseline) | Per-crate allowlist locked in Stage 1; zero crate-root `pub use`; zero `core → legacy`; zero inherent core impls | Move into L3 `alfars-warehouse` / `alfars-lab` |
| `legacy::registry` | L3 `FactorRegistry`, admission/maintenance verdicts, collinearity checks (`registry.rs`, `2,077 LOC` baseline) + thin `deps`/`CsPipelineDecl` shims | Per-crate allowlist locked in Stage 1; zero crate-root `pub use`; zero `core → legacy`; zero inherent core impls | Move into L3 `alfars-warehouse` / `alfars-lab` |
| `legacy::qcut` | Portfolio-weight and formation-provenance carriers (`QcutLabels`, `QcutLabelId`, `QcutRule`, `QcutFormationState`, `FactorFormationPolicy`, `FactorWeightMatrix`, `FactorWeightSubject`, `factor_qcut_labels_from_panel`, `factor_weight_matrix`, `signed_top_bottom_weights`, `signed_top_bottom_row`) | Delegates all quantile binning directly to core `kernels::cs::cs_qcut`; per-crate allowlist locked in Stage 1; zero crate-root `pub use` | Retire into `alfars-book` / `alfars-diag` / `alfars-executor` (enforcing ADR-006) |

Protected core types under `[architecture.legacy_forbid_inherent_impls]` for `crates/alfars-expr/src/legacy`:
`Expr`, `CheckedExpr`, `OperatorRegistry`, `EvalEngine`, `FactorValue`, `FactorError`.

## Cross-Workspace Primitive Absorption (Replace-Don't-Append)

| Absorbed Capability | Replaced Workspace Locations | Target Module in `alfars-expr` |
|---|---|---|
| **Stateless CS Row Kernels** | `alfars-lab/src/factor_postprocess.rs` (MAD/Sigma/Quantile winsorize, FWL weighted group+covariate orthogonalization, ZScore/Rank/RankGauss) + 4 parallel CS row transforms in `alfars-strat/{linear_wf.rs, synthesis.rs}` and `alfars-lab/src/strat_factor_benchmarks.rs` + duplicate `norm_ppf` copies | `kernels::cs` (+ L0 `alfars_finmath::norm_inv_scalar`), replacing dead `cs.rs` |
| **Registry-Driven Warmup Inference** | Stale 6-operator warmup copy in `alfars-lab/src/factor_library.rs:241-323` | `checked::CheckedExpr::warmup_requirements(&OperatorRegistry)` |
| **AST-Backed Label Syntax Guard** | Fragile raw-string paren scanner in `alfars-lab/src/strat_label.rs:36-256` | `parser` (explicit non-causal label-mode gate; standard `parse_checked_*` stays 100% PIT-safe) |
| **Canonical AST Source Renderer** | External AST-to-source printer in `alfars-mine/src/gp.rs:653-692` | `ast::Expr::render_source()` (GP evolution/crossover/mutation/paths stay in `alfars-mine`) |

## Dependency Isolation, Disposition & Safety/CI Lockdown

### Dependency Profile (Pre-ADR-010 Baseline vs. Implemented ADR-010)

| Dependency Group | Pre-ADR-010 Baseline | Post-ADR-010 Implemented |
|---|---|---|
| **Misplaced I/O & Storage Prod Deps** | `alfars-persistence`, `arrow`, `bytes`, `csv`, `parquet`, `parking_lot` (dead), `tempfile`, `toml` | **All 8 removed** (`0` `std::fs`/`std::env`/`std::process`/`std::os` in prod) |
| **Direct Hashing (`sha2`)** | Invoked directly across 8 files | **Removed / delegated to L0a `alfars-core`** |
| **Dead / Redundant Dev-Deps** | `flate2`, `rand`, `rand_distr`, redundant `parquet` | **All 4 removed** (`3` dev deps remaining: `alfars-data [test-support]`, `approx`, `proptest`) |
| **Dead Reverse Workspace Edge** | `alfars-cli → alfars-expr` | **Removed** |
| **Permitted Workspace Deps** | `alfars-core`, `alfars-contracts`, `alfars-finmath`, `alfars-data`, `alfars-persistence` | `alfars-core`, `alfars-contracts`, `alfars-finmath`, `alfars-data` (public read views in `eval` only; **0** `alfars_data::legacy::*` in core) |

### Module & Item Disposition Summary

| Category | Modules / Items | Action |
|---|---|---|
| **Direct Delete** (`~13,700+ LOC` in `alfars-expr` + `6,499 LOC` domino in `alfars-data`) | `corpus.rs` (`10,852`), `lib.rs::corpus_tests` (`74`), `bulk.rs` (`1,577`), `mine.rs` (`129`), dead `cs.rs` (`248`), `version.rs` golden-diff types (`111`), `FactorStream`/`evaluate_stream`, `DebugSnapshot`/`SnapshotStage`/`debug_snapshot`, `EvalRequest`/`PreparedEvalRequestSource`, `ExprBuilder`/`ExprDraftId`, `Preflight*`, `qcut_weights`, `factor_qcut_labels`, deprecated `parse_expression`/`parse_program`, `DependencyGraph::{register, dependents, invalidate}`/`UpstreamChange`, `FactorReservationInput`, `FactorError::{GoldenDrift, Storage}`, `kernels::norm_ppf`, approximate `cs_qbucket` (`kernels.rs:5406`), 2 silent-skip tests in `tests/expr_contracts.rs`; domino-delete `alfars-data/src/legacy/research/{expr_corpus.rs (4,850), oracle_export.rs (1,649)}` | Delete directly (zero external callers or superseded) |
| **Lift / Sink to L0** | `FieldName` & `stable_category_hash_i64` → L0a `alfars-core`; 6 Factor IDs & lifecycle/freshness/admission enums → direct-cut to L0b `alfars_contracts::domain_ids::expr`; `FactorDirection` → L0b `alfars-contracts` | Clean L0 ownership |
| **Move to L3** | `FactorValue.input_version_wire` → L3 `FactorValueRecord` | Severs remaining `alfars_data::legacy::*` edge in core |
| **Quarantine (`legacy/`)** | `legacy::factor_warehouse`, `legacy::registry`, `legacy::qcut` | Policy-guarded allowlists + `legacy_forbid_inherent_impls` in `tools/policy.toml` |
| **Core Acyclic DAG + 4 Absorptions** | `error`, `numerics/{exact, dd, qr, regression}`, `ast`, `operator`, `checked`, `parser`, `kernels/*`, `eval` | Restructure into Rust 2024 DAG, collapse 23 kernel duplicates, absorb 4 workspace primitives, conceal internal kernels as `pub(crate)` |

### Safety & Offline CI Lockdown (Implemented)

1. Replaced `ndarray::s![]` across production and tests → enabled `#![forbid(unsafe_code)]` and registered `"crates/alfars-expr/src/lib.rs"` in `tools/policy.toml [unsafe_audit.forbid_crates]`.
2. Eliminated all **23 production `.expect()`**, **20 production `assert!`/`assert_eq!`**, stale `#[allow(dead_code)]`, and **8-file direct `sha2`**; locked **7/7 strict lint ratchet** (`unreachable_pub`, `unused_crate_dependencies`, `unwrap_used`, `expect_used`, `print_stdout`, `print_stderr`, `unused_self`, `allow_attributes_without_reason`).
3. Decoupled `--lib` unit tests from local lake artifacts (`oracle_export`, `UniverseLake`, missing external corpora), domino-deleted `oracle_export.rs` (`1,649 LOC`), deleted both silent-skip tests in `tests/expr_contracts.rs`, and wired `cargo test -p alfars-expr --lib` (**230 tests**, 0 ignored) and `cargo test -p alfars --test expr_operator_expansion` (**21 tests**) into `Makefile` and `.github/workflows/ci.yml`.

## Architectural Invariants

- **Strict Acyclic Core DAG**: `error` ← `{numerics, ast}` ← `operator` ← `checked` ← `parser`; `{error, numerics, ast}` ← `kernels`; `{error, ast, operator, checked, kernels, numerics}` ← `eval`; `numerics ⊥ ast`; `kernels ⊥ {operator, checked, parser}`; zero `core → legacy/`.
- **Pure, I/O-Free Execution**: Zero OS filesystem, environment, process, Parquet/Arrow, CSV, TOML, or persistence dependencies; read-only L1 `Panel` views enter strictly through `eval` with zero `alfars_data::legacy::*` imports.
- **PIT Causality Preservation**: Standard `parse_checked_expression` / `parse_checked_program` remain 100% causally safe; forward-looking label operators are permitted exclusively behind the explicit non-causal label-mode AST gate.
- **Bit-Exact Numerical Precision**: Exact `BigInt` + 35-limb superaccumulator, certified 106-bit Double-Double with `BigInt` fallback, equilibrated Householder QR + Bareiss exact OLS, and exact `u128` quantile binning (`cs_qcut` / `cs_qbucket = cs_qcut + 1`) serve as single-truth engines with zero parallel duplicate paths.
- **Values Only & Policy-Guarded Quarantine**: Core `alfars-expr` produces factor values, never target portfolio weights or L3 warehouse/registry state; `legacy/{factor_warehouse, registry, qcut}` is mechanically isolated via `tools/policy.toml`.
- **Unsafe-Free, Panic-Safe & CI-Verified**: Crate root enforces `#![forbid(unsafe_code)]`, zero production `.unwrap()`/`.expect()`/`assert!`, zero stale `#[allow(dead_code)]`, zero silent-skip tests, and full offline `--lib` + `expr_operator_expansion` execution in CI.
