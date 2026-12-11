# Module Specifications (`docs/developer/specifications/`)

Behavioral and interface specifications organized by workspace layer and crate (mirroring `docs/developer/architecture/modules/`).

A **spec** defines **what** a module guarantees across its public boundary:
- Exact public types, traits, and error domains
- Preconditions, postconditions, truth tables, and domain invariants
- Wire/serialization formats and pruning/deprecation migration boundaries

> **Separation of concerns**: Module boundaries and crate topology live in [architecture/](../architecture/modules/README.md); mathematical derivations, complexity, and numerical stability live in [algorithms/](../algorithms/README.md); cross-cutting rationale ("why A, not B") lives in [decisions/](../decisions/README.md).

## Index

| Layer | Module | Spec |
|---|---|---|
| **L0a** | `alfars-core::time` | [l0/alfars-core/time.md](l0/alfars-core/time.md) |
| **L0a** | `alfars-core::codec` | [l0/alfars-core/codec.md](l0/alfars-core/codec.md) |
| **L0a** | `alfars-core::ids`, `provenance` & `fs_util` exit | [l0/alfars-core/ids.md](l0/alfars-core/ids.md) |
| **L0b** | `alfars-contracts` | [l0/alfars-contracts.md](l0/alfars-contracts.md) |
| **Standalone** | `alfars-finmath` | [l0/alfars-finmath.md](l0/alfars-finmath.md) |
| **L1** | `alfars-data::schema` (Types, catalog, registry, quality gate, master) | [l1/alfars-data/schema.md](l1/alfars-data/schema.md) |
| **L1** | `alfars-data::storage` (Source/Ingest split, native Hive I/O, truncation, config) | [l1/alfars-data/storage.md](l1/alfars-data/storage.md) |
| **L1** | `alfars-data::panel` (`DataSpec`, PIT alignment truth tables, `PanelCore`/`dense`) | [l1/alfars-data/panel.md](l1/alfars-data/panel.md) |
| **L1** | `alfars-data::feed` (`MarketFeed`, `Pool`, `DataPool`/`PriceView`) | [l1/alfars-data/feed.md](l1/alfars-data/feed.md) |
| **L1** | `alfars-data::legacy` (Quarantine allowlists & exit criteria) | [l1/alfars-data/legacy.md](l1/alfars-data/legacy.md) |
| **L1** | `alfars-persistence::{error, fs, compress}` (Physical errors, Unix/Windows FS, credentials, scratch, exclusive bounded `lz4`) | [l1/alfars-persistence/fs-and-compress.md](l1/alfars-persistence/fs-and-compress.md) |
| **L1** | `alfars-persistence::atomic` (Atomic write/publish, `AtomicStageDir`, deadlock-free `lock`, stale temp cleanup) | [l1/alfars-persistence/atomic.md](l1/alfars-persistence/atomic.md) |
| **L1** | `alfars-persistence::blob` (Immutable SHA-256 CAS store & physical Mark-and-Sweep Sweep executor) | [l1/alfars-persistence/blob.md](l1/alfars-persistence/blob.md) |
| **L1** | `alfars-persistence::checkpoint` (Memory-budgeted KV/snapshot store, `ALFARS-CKPT-V2`, Stage 1 direct-delete manifest) | [l1/alfars-persistence/checkpoint.md](l1/alfars-persistence/checkpoint.md) |
| **L1** | `alfars-persistence::wal` (Append-only hash-chained byte-frame WAL, crash tail recovery, L3 consumer contract) | [l1/alfars-persistence/wal.md](l1/alfars-persistence/wal.md) |
| **L1** | `alfars-persistence::legacy` (Quarantine allowlists, zero core back-edges & exit criteria) | [l1/alfars-persistence/legacy.md](l1/alfars-persistence/legacy.md) |
| **L2** | `alfars-expr::{error, ast, operator, checked, parser}` (Pure frontend DAG, L0a/L0b seams, `render_source`, `warmup_requirements`, label-mode AST gate) | [l2/alfars-expr/ir-and-parser.md](l2/alfars-expr/ir-and-parser.md) |
| **L2** | `alfars-expr::numerics` (Internal `pub(crate)` 35-limb superaccumulator, dyadic `BigInt`, certified 106-bit DD, Householder QR & Bareiss OLS) | [l2/alfars-expr/numerics.md](l2/alfars-expr/numerics.md) |
| **L2** | `alfars-expr::kernels` (Caller-backed `kernels::cs` row transforms & exact `u128` `cs_qcut`, unified `pub(crate)` rolling/CS/group/EWM/pricing kernels) | [l2/alfars-expr/kernels.md](l2/alfars-expr/kernels.md) |
| **L2** | `alfars-expr::eval` (`EvalEngine`, CSE, `ScalarPartition`, `FactorValue`, L1 `Panel` accessors, `lag_factor_panel_once`, `#![forbid(unsafe_code)]`, offline CI tests) | [l2/alfars-expr/eval.md](l2/alfars-expr/eval.md) |
| **L2** | `alfars-expr::legacy` (Quarantine allowlists for `factor_warehouse`/`registry`/`qcut`, zero core back-edges & exit criteria) | [l2/alfars-expr/legacy.md](l2/alfars-expr/legacy.md) |
| **L2** | `alfars-strat::{error, schedule, preprocess, synthesis}` (Zero-dep error leaf, walk-forward/live-refit scheduling, `FactorPanelView<'a>`, parallel preprocessing, preview/live synthesis, Stage 1a deletion manifest) | [l2/alfars-strat/schedule-and-preprocess.md](l2/alfars-strat/schedule-and-preprocess.md) |
| **L2** | `alfars-strat::{linear, online}` & Stage 3 Surface (Walk-forward penalized linear & prefix-Gram engine, strictly causal online experts, Python surface unification & independent oracle) | [l2/alfars-strat/linear-and-online.md](l2/alfars-strat/linear-and-online.md) |
| **L2** | `alfars-strat::lgbm` (Zero-I/O `FeatureColumnSource` port, params & monotone/JSON resolvers, sole audited `unsafe` `lgbm::ffi`, pure `lgbm::booster`, Stage 1b polymorphism deletion manifest) | [l2/alfars-strat/lgbm.md](l2/alfars-strat/lgbm.md) |
| **L2** | `alfars-strat::legacy` (Quarantine allowlist for `factor_warehouse`, decoupled `StratCommonLabel`/`StratLabelEvidenceView<'a>`, L0b `signal.rs` direct-cut & exit criteria) | [l2/alfars-strat/legacy.md](l2/alfars-strat/legacy.md) |
| **L2** | `alfars-risk::{error, cov}` (Pruned `RiskError`, validated `Vec<f64>` `CovarianceMatrix`, unified $O(TN)$ dense/compact Ledoit-Wolf, `CovarianceRef<'a>`, `cov::masked`, workspace sizing, L0a hashing & Stage 1a deletion manifest) | [l2/alfars-risk/cov-and-masked.md](l2/alfars-risk/cov-and-masked.md) |
| **L2** | `alfars-risk::{spectral, attribution}` (Symmetric PSD projection, condition number, off-diagonal shrinkage, spectral effective rank, ex-ante portfolio variance/vol/MRC/risk contributions) | [l2/alfars-risk/spectral-and-attribution.md](l2/alfars-risk/spectral-and-attribution.md) |
| **L2** | `alfars-risk::styles` & Stage 3 Surface (Unified CS winsorize/z-score preprocessing, configurable `StyleDescriptorKind`/`MarketTz` & `AsiaBarra7` preset, dynamic $K$-factor WLS-SVD pure portfolios, Python surface & offline pure-NumPy oracle) | [l2/alfars-risk/styles-and-pure-portfolios.md](l2/alfars-risk/styles-and-pure-portfolios.md) |
| **L2** | `alfars-risk::legacy` (Temporary quarantine allowlist for `legacy::book_compat`, zero core back-edges, why not L0b down-sinking & retirement exit criteria) | [l2/alfars-risk/legacy.md](l2/alfars-risk/legacy.md) |
| **L2** | `alfars-book::{error, numerics, book, prep, heuristic}` (Pruned `FeasibilityError`, unified `numerics::project_box_simplex` & zero cleanup, explicit `MarketTz` `Book` & L0a hashing, absorbed single-section `prep` & `heuristic` weight construction) | [l2/alfars-book/prep-and-heuristic.md](l2/alfars-book/prep-and-heuristic.md) |
| **L2** | `alfars-book::{kkt, qp, erc, controls}` & Stage 3 Surface (Exact KKT & dust enforcement, shared Clarabel linearly constrained convex QP layer, Spinu Newton/CCD ERC & group budgets, dynamic-$K$/`MarketTz` projected controls with `amd` fill bound, Python surface, real solver benchmark & pure-NumPy oracle) | [l2/alfars-book/kkt-qp-erc-and-controls.md](l2/alfars-book/kkt-qp-erc-and-controls.md) |
| **L2** | `alfars-book::legacy` (Temporary quarantine allowlists for `legacy::{optimizer, neutral_qp}`, Stage 1a zero-caller direct-deletion manifest, triple legacy domino exit & retirement triggers) | [l2/alfars-book/legacy.md](l2/alfars-book/legacy.md) |
| **L2** | `alfars-portfolio::{error, semantics, target, blend}` (Native `PortfolioError` leaf, `PositionSemantics`, `TargetPosition`/`RebalancePlan`, market-agnostic multi-sleeve temporal blending & `1e-12` long-only projection with explicit `MarketTz`, Stage 3 `alfars.blend_sleeves`) | [l2/alfars-portfolio/core-and-blend.md](l2/alfars-portfolio/core-and-blend.md) |
| **L2** | `alfars-portfolio::{valuation, deadzone, rounding, planning}` & Stage 3 Surface (Absorbed MTM valuation/drifted weights, unified `1e-12` deadzone + full-exit bypass, canonical `LotRoundingPolicy`/cap headroom/lot rounding, target-notional & T+1 `TieredAccountSnapshot` planning, `alfars.plan_portfolio_rebalance`, 8 `Portfolio*` class repairs & pure-NumPy oracle) | [l2/alfars-portfolio/valuation-deadzone-rounding-and-planning.md](l2/alfars-portfolio/valuation-deadzone-rounding-and-planning.md) |
| **L2** | `alfars-portfolio::legacy` (Quarantine allowlist for `legacy::t4`, 6-type L0 drain vs. 24 L0-pinned DTOs, Stage 1 zero-caller deletion manifest, 9th `[strict_lint_ratchet]` & ADR-015 exit criteria) | [l2/alfars-portfolio/legacy.md](l2/alfars-portfolio/legacy.md) |
| **L2** | `alfars-executor::{error, tradability, cost, account, t1, gpu_t1}` (Drained native `ExecError`, unified L0b `TradableState` & CN PIT `LimitRule`/panel tradability, `CostConfig`/`NavFeeParams`/`FeeSchedule` PIT statutory resolvers, cycle-free `Account`, panic-free `t1_nav_flat_core`, sole audited `unsafe` `gpu_t1`) | [l2/alfars-executor/core-cost-tradability-and-account.md](l2/alfars-executor/core-cost-tradability-and-account.md) |
| **L2** | `alfars-executor::{nav_account, intraday}` & Stage 3 Surface (Unified compounding NAV settlement with `sell_before_buy` & exact 16-iter min-commission solver replacing `pipeline_runner.rs`, absorbed pure intraday snapshot & FIFO MBO `LimitOrderBook` engine from `pseudo_prod_intraday.rs`, real `executor_matching.rs` benchmarks, `alfars.simulate_nav_backtest`/`alfars.evaluate_t1_nav` + class repairs & pure-NumPy `t1_backtest_oracle.py`) | [l2/alfars-executor/nav-account-intraday-and-surface.md](l2/alfars-executor/nav-account-intraday-and-surface.md) |
| **L2** | `alfars-executor::legacy` (Stage 1a 5-module/30+-item/12-dep deletion manifest, `alfars-expr`/`qcut` exit `4 → 3` crates, 4-type L0 & ~1,430-LOC L1 drain, 6 policy-quarantined submodules, `legacy_forbid_inherent_impls`, 10th 7/7 `[strict_lint_ratchet]` & offline `--lib` CI revival) | [l2/alfars-executor/legacy.md](l2/alfars-executor/legacy.md) |
