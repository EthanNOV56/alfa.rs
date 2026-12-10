# Algorithms & Data Structures (`docs/developer/algorithms/`)

Computer-science algorithm and data-structure design documents organized by workspace layer and crate.

An **algorithm** document defines **how** a specification is achieved efficiently and safely in code:
- Data structures, index layouts, and memory/cache locality
- Time and space complexity bounds (construction vs. query)
- Parsing, framing, traversal, scheduling, and state-machine algorithms
- Zero-allocation / zero-copy invariants and concurrency mechanics

> **Separation of concerns**: Module boundaries live in [architecture/](../architecture/modules/README.md); public API contracts live in [specifications/](../specifications/README.md); financial & mathematical model derivations live in code comments or [reference/](../reference/finmath-models.md); irreversible trade-offs live in [decisions/](../decisions/README.md).

## Index

| Layer | Module | Algorithm Doc |
|---|---|---|
| **L0a** | `alfars-core::time` (Calendar pre-indexing & $O(\log N)$ queries) | [l0/alfars-core/calendar-index.md](l0/alfars-core/calendar-index.md) |
| **L0a** | `alfars-core::codec` (Bounded parsing, canonical JSON & wire framing) | [l0/alfars-core/bounded-codec.md](l0/alfars-core/bounded-codec.md) |
| **L1** | `alfars-data::storage` (Native Hive scan replacing DataFusion & physical truncation) | [l1/alfars-data/storage-io-and-truncation.md](l1/alfars-data/storage-io-and-truncation.md) |
| **L1** | `alfars-data::panel::align` (Dense 2D scatter-gather, sorted PIT joins & streaming Q1→D1) | [l1/alfars-data/pit-alignment-kernels.md](l1/alfars-data/pit-alignment-kernels.md) |
| **L1** | `alfars-data::panel` & `feed` (Columnar layouts, 1-byte missing interning & streaming wire) | [l1/alfars-data/columnar-panel-and-pool.md](l1/alfars-data/columnar-panel-and-pool.md) |
| **L1** | `alfars-persistence::{fs, compress, atomic}` (Anti-TOCTOU traversal, CR-183a bounds, atomic replace, exclusive locking, bounded LZ4) | [l1/alfars-persistence/secure-fs-and-atomic-durability.md](l1/alfars-persistence/secure-fs-and-atomic-durability.md) |
| **L1** | `alfars-persistence::{checkpoint, blob}` (`AllocationBudget` double-buffered snapshots, `ALFARS-CKPT-V2`, CAS publish & sweep) | [l1/alfars-persistence/checkpoint-snapshot-and-cas-sweep.md](l1/alfars-persistence/checkpoint-snapshot-and-cas-sweep.md) |
| **L1** | `alfars-persistence::wal` (Hash-chained binary framing, tamper proofs, tail-truncation vs. interior-corruption recovery) | [l1/alfars-persistence/hash-chained-wal-and-recovery.md](l1/alfars-persistence/hash-chained-wal-and-recovery.md) |
| **L2** | `alfars-expr::{ast, checked, parser, eval}` (Explicit-stack Pratt parser, `CanonRope` & `render_source`, DAG CSE/frontier reuse, 21-op closed-table warmup, partition slicing & label-mode AST guard) | [l2/alfars-expr/dag-cse-and-warmup.md](l2/alfars-expr/dag-cse-and-warmup.md) |
| **L2** | `alfars-expr::{numerics, kernels::ts, calendar}` (35-limb superaccumulator, `BigInt` dyadic moments, certified 106-bit Double-Double sliding windows, monotone-deque & order-stat rolling, causal `1D→1W/1M/1Q`, 23-pair layout convergence) | [l2/alfars-expr/exact-and-certified-rolling.md](l2/alfars-expr/exact-and-certified-rolling.md) |
| **L2** | `alfars-expr::{kernels::cs, numerics::{qr, regression}}` (Exact `u128` `cs_qcut`/`cs_qbucket`, stateless CS winsorize/FWL/RankGauss row transforms, equilibrated Householder QR & Bareiss exact `BigInt` OLS) | [l2/alfars-expr/cs-fwl-and-qr-solvers.md](l2/alfars-expr/cs-fwl-and-qr-solvers.md) |
| **L2** | `alfars-strat::{schedule, preprocess, linear}` (Purged walk-forward & live-refit scheduling, parallel row-major packing & `compute_fwd_ret_plane`, $O(p^2)$ `PrefixGrams` & date-grouped TSCV, Ridge/SVD, active-set CD & bounded-simplex bisection) | [l2/alfars-strat/purged-walkforward-and-linear-solvers.md](l2/alfars-strat/purged-walkforward-and-linear-solvers.md) |
| **L2** | `alfars-strat::{online, synthesis}` (Strictly causal `s + purge_gap <= t` cursor, average-rank Spearman Rank-IC loss, log-space Fixed-Share & Discounted-MWU updates, `N_eff`/turnover diagnostics & bit-exact live-row parity) | [l2/alfars-strat/online-experts-and-causality.md](l2/alfars-strat/online-experts-and-causality.md) |
| **L2** | `alfars-strat::lgbm` (Zero-I/O `FeatureColumnSource` port, two-pass sampled binning & 4096-row block push, `training_allocation` peak-RAM model, borrow-checked RAII FFI handles, canonical ordering, monotone CSV & multiclass dispatch) | [l2/alfars-strat/bounded-block-lgbm-and-ffi.md](l2/alfars-strat/bounded-block-lgbm-and-ffi.md) |
