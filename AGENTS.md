# `alfa.rs` Engineering & AI-Agent Guidelines

`alfa.rs` is a Rust/PyO3 quantitative research, optimization, and backtesting workspace developed under a **human-in-the-loop (carbon-silicon)** discipline: humans own financial invariants, architecture, and independent math oracles; automated gates enforce crate boundaries, panic safety, and numerical parity.

## Workspace Architecture & Layering

Code is organized as a pure virtual **21-crate Cargo workspace** (`crates/*`) paired with a dedicated Python subproject (`py-alfars/`). Across `ADR-007`–`ADR-025`, **all `21/21` crates are 100% permanently legacy-free** (`scan_zero_legacy`, `0` `legacy/` modules, `0` `::legacy::` imports), **all `21/21` crates enforce the 7/7 `[strict_lint_ratchet]`**, **`6/6` policy checks** pass (`tools/check_policy.py` incl. `structural-hygiene`: `615` `.rs` files, `0` `mod.rs`, `0` `#[path]`, `0` prod `pub use *`, `0` single-file dirs, global `max_prod_loc = 1,541 <= 1,550`; `25` `#![forbid(unsafe_code)]` roots & `2` audited `unsafe` files), **`deny.toml` carries `0` security/unsound CVEs** (`22 → 1` ignores; sole remaining entry `RUSTSEC-2026-0543` for upstream transitive `chrono 0.4`), and FFI/unsafe/concurrency/OS-FS boundaries are hardened across Tracks A & B:

- **L0 (`alfars-core`, `alfars-contracts`, `alfars-finmath` — 3/3 Legacy-Free & Ratcheted)**:
  - `alfars-core` (**L0a**): Pure platform-agnostic primitives — `time` (calendars/dates with isolated CoW `Clone` staleness counters, `MarketTz`, `FieldArrival`, `VisibilityCtx`), `codec` (`json`/`canonical_json`/`wire`), `ids` (`InstrumentId`, `DataVersion`, `Sha256Hex`), and `provenance`. Zero OS dependencies, zero workspace crate deps, `#![forbid(unsafe_code)]`, `no_build_rs`.
  - `alfars-contracts` (**L0b**): **100% legacy-free** pure cross-layer financial domain contracts depending strictly on `alfars-core` — `domain_ids`, `market` (`missing`, `data_views`, `prices`, `corporate_actions`), `alpha` (inline `signal` mod, `0` single-file dirs), `trading` (`exec`, `account_snapshot`), and `governance` (`decision_facts`, `risk_exec_facts`, `artifact_closure`). Zero business algorithms, `#![forbid(unsafe_code)]`, `no_build_rs`.
  - `alfars-finmath` (**Standalone L0**): Pure-Rust scalar financial math solvers (distributions, BSM/Black-76/Bachelier options & IV, bond YTM/IRR, convertible bond binomial tree, Merton DD); `1 prod / 0 dev` (`so-special = "0.6.0"`) with zero workspace crate deps.
- **L1 (Physical IO & Data Primitives — 2 Independent Legacy-Free Siblings, `alfars-data ⊥ alfars-persistence` locked in `tools/policy.toml`)**:
  - `alfars-data` (**100% legacy-free**, **`21st / 21` `[strict_lint_ratchet]`** via `ADR-024`): Read-only 4-domain columnar market data-plane (`schema` ← `storage` ← `panel` ← `feed`, `107` Rust 2024 files, `0` Tarjan SCC cycles, `max_prod_loc = 1,421`, `#![forbid(unsafe_code)]`, `21 [+2 win] prod / 1 dev` manifest dropping `dotenv`/`uuid`/`sha2` & dead dev-deps; native `arrow`/`parquet 60.2` Hive scans, `SourceKind::AkShare` [`storage/sources/akshare.rs`, `stock|etf|index|calendar`], `calamine 0.40`, `O_NOFOLLOW | O_NONBLOCK` `fs_read`, Tokio-safe row-capped `ClickHouseBatchSource`, shared RW `FetchLock`, fail-closed `Pool` `RwLock`, bounded `CATEGORY_INTERN`, zero `datafusion`/`alfars-persistence`, offline `--lib` + integration tests in CI).
  - `alfars-persistence` (**100% legacy-free** Control-Plane durability, OS atomic FS & byte-compression primitives — `error` ← `{fs, compress}` ← `atomic` ← `{blob, checkpoint, wal}`, `0` single-file dirs, `max_prod_loc <= 1,165`, `12 prod / 1 dev`): Unix `O_NOFOLLOW | O_NONBLOCK` / Windows `MoveFileEx` secure FS (`open_regular_nofollow`, `read_regular_nofollow_bounded`, `open_append_regular_nofollow`) & `SecretBytes`/scratch sandboxes, exclusive `lz4`, atomic publication/locks & stale-temp cleanup, immutable SHA-256 CAS blobs + physical sweep, atomic checkpoints, append-only hash-chained WAL; **sole workspace owner of `lz4`, `winsafe`, `zeroize`, and `windows-permissions`**; strictly L0a `alfars-core` only.
- **L2 (Compute & Analytics — 7/7 Legacy-Free & Ratcheted, zero `alfars-audit` deps; `6/7` decoupled from L1 `alfars-data`)**:
  - `alfars-expr` (**100% legacy-free**, sole L2 `alfars-data` reader, `12 prod / 4 dev`, `#![forbid(unsafe_code)]`, `0` single-file dirs, `max_prod_loc = 1,541`): checked AST/DAG compiler, cross-factor CSE DAG (`batch_cse.rs`), exact superaccumulator/106-bit DD/Dekker/QR numerics, rolling & stateless CS kernels (`ts_decay_exp`, `lt3`), 450-factor `catalog` (Alpha158/101/191), `calendar_resample`.
  - `alfars-strat` (**100% legacy-free**, zero-L1, `12 prod / 0 dev`, incl. `arborsum-core`/`arborsum-gbdt 0.1.0`, `so-linalg`/`so-optim`/`so-reg`/`so-stats 0.6.0`, `#![forbid(unsafe_code)]`): purged walk-forward linear models (Gram Ridge/ElasticNet via StatOxide `0.6.0`), strictly causal online experts, Rayon date-parallel contiguous `synthesis` blending, and pure-Rust ArborSum GBDT (`lgbm/{params, booster}` with 2-pass streaming quantization, `0`-ULP `1T == NT` determinism & LightGBM `.txt` interop; zero C++/CMake/unsafe FFI).
  - `alfars-risk` (**100% legacy-free**, zero-L1, `7 prod / 0 dev`, incl. `so-linalg`/`so-multivar`/`so-stats 0.6.0`, `#![forbid(unsafe_code)]`, zero `nalgebra`): complete-case blocked/SPD $O(TN)$ Ledoit-Wolf (`so_multivar::ledoit_wolf_cov*`) + masked/EWMA & `LowRankCovariance`, PSD spectral conditioning (`so_linalg`) & attribution, `AsiaBarra7` & dynamic $K$-factor WLS-SVD style modeling.
  - `alfars-book` (**100% legacy-free**, zero-L1, `7 prod / 0 dev`, incl. `so-linalg 0.6.0`, `#![forbid(unsafe_code)]`, `0` single-file dirs, zero `nalgebra`): sole owner of `clarabel`/`amd` (`ZeroConeT` + `NonnegativeConeT` only, incl. exact low-rank $O(NK^2)$ Clarabel QP), exact KKT, Spinu Newton/CCD ERC, heuristics, prep & controls.
  - `alfars-portfolio` (**100% legacy-free**, zero-L1, zero-solver, `3 prod / 0 dev`, `#![forbid(unsafe_code)]`): multi-sleeve blending, MTM valuation, deadzone, canonical lot rounding & rebalance planning.
  - `alfars-executor` (**100% legacy-free**, **zero-L1**, `6 prod / 2 dev`, `0` single-file dirs, `max_prod_loc <= 1,145`): T+1/NAV compounding settlement, intraday snapshot/FIFO MBO matching, fail-closed `Account` lock, and optional CUDA `gpu_t1.rs` (sole audited `unsafe` with LP64/LLP64 `long long` ABI, grid-stride & context checks).
  - `alfars-diag` (**100% legacy-free**, **pure L0-only sink**, `9 prod / 0 dev`, `so-core`/`so-special`/`so-stats`/`so-infer 0.6.0`, `#![forbid(unsafe_code)]`, zero `statrs` workspace-wide): Rank IC/HAC, BH/BY-FDR, DSR/CSCV-PBO, PM tearsheets, quantile/MR bootstrap & pure verification.
  - Unidirectional allocation pipeline: `alfars-risk` → `alfars-book` → `alfars-portfolio` → `alfars-executor`.
- **L3 (Vertical Workflows & Governance — 5/5 Legacy-Free & Ratcheted)**:
  - `alfars-audit` (Depth-0 governance leaf, `4 prod / 1 dev`, `#![forbid(unsafe_code)]`, *"never decides"*): WAL-backed `AuditEngine`, hash-chained `factor_decision`, $O(1)$ promotion verification & gross post-trade `recon`.
  - `alfars-warehouse` (Depth-1 passive artifact registry, `11 [+1 win] / 1` zero-`alfars-data` manifest, `#![forbid(unsafe_code)]`, `max_prod_loc <= 1,311`): physical `ResearchRw`/`ProductionRo` isolation, synchronous `parquet 60.2` index, panic-safe `AuthorityTransitionGuard`, and cross-process `ExclusiveFileLock` + TOCTOU-free `open_regular_nofollow` `DeclarativeFactorWarehouse`.
  - `alfars-mine` (Depth-0 expression mining leaf, `10 prod / 1 dev`, `#![forbid(unsafe_code)]`): deterministic GP (`xorshift64*`), checked grammar, cached fitness/dedup, L1 `SecretBytes` + `read_regular_nofollow_bounded` & connect-timeout-bounded LLM v1/v2 providers.
  - `alfars-lab` (Depth-2 session & workflow orchestrator, `20 prod / 2 dev` cross-platform manifest dropping `alfars-mine`/Linux `zip`/`crc32fast`, `#![forbid(unsafe_code)]`, `max_prod_loc <= 1,128`, `TushareLakeHooks`): mechanical PIT `cutoff` & epoch stain, `DataSpec`/`Pipeline`/`PipelineRunner`, bounded `t2_weights` decode & partitioned `audit_truncation` budgets, LightGBM thread-cap guard, cross-process `TrialLedger`, and hardened `FactorBoardServer`.
  - `alfars-distributed` (Depth-3 distributed research coordinator & worker runtime, `16`-file DAG, `11 prod / 2 dev` zero-direct-L2 manifest, `#![forbid(unsafe_code)]`): single-authority coordination, declarative wave admission (`DeclarativeFactorWarehouse` + `run_declarative_test_batch` + `alfars_mine::derive_gp_seed`), non-starving worker lease renewal + `cancel`-aware `ActiveTaskPool`, stop-aware `5s`-capped HTTP error writes, and fail-closed `coordination_audit` replay.
- **L4 (Surfaces — 4/4 Legacy-Free & Ratcheted)**:
  - `crates/alfars`: pure-Rust L0–L3 facade (`17 prod / 2 dev`, `#![forbid(unsafe_code)]`, offline tests & `6` benches in CI).
  - `crates/alfars-server`: hardened Axum HTTP/1.1 control plane (`5`-file DAG `max_prod_loc = 492`, `11 prod / 1 dev`, `#![forbid(unsafe_code)]`, exclusive `axum`, `RequestConcurrencyPermit` retained across `504` timeouts, `10/10` loopback TCP tests in CI).
  - `crates/alfars-cli`: write-side Tushare & pure-Rust AkShare (`fetch-akshare`, parallel Hive writer) ingest, Parquet Hive migration, config bootstrap & OS-signal cluster CLIs (`30` files, `18 prod / 1 dev` zero-direct-L2 manifest, exclusive `tracing-appender`/`time`/`zip 9.9`, unified `_fetch.lock` swap fencing, pagination cycle/cap guards, `#![forbid(unsafe_code)]` on lib & all `6` bins [`24` total workspace forbid roots], offline tests in CI).
  - `crates/alfars-py`: thin PyO3 `0.30` (`cp311-abi3` universal wheel) & NumPy `0.30` extension `alfars._core` (`22 prod / 0 dev`, `75`-file Rust 2024 layout `max_prod_loc = 1,129`, `6` typed read-only `Mapping` reports, `__all__ = 103`, `GIL ↔ Mutex<AlfarsLab>` AB-BA deadlock eliminated via `DetachedLabError`, alignment-checked/bounded Arrow PyCapsule [`arrow 60.2`, sole audited `unsafe` in `arrow_bridge.rs`], strided NumPy & timestamp bounds, `35` offline CI Python suites incl. `test_akshare_source.py`, `test_alpha_zoo_parity.py` & `test_feedback_regression_gaps.py`).
- **Python Subproject (`py-alfars/`)**: `alfars/` facade & `.pyi` stubs, `pyproject.toml`, `tests/`, `tests/oracles/`, `benches/`.

### Dependency Rules
- Never introduce upward or cyclic dependencies across layers. Shared IDs and pure financial contract DTOs belong in L0b `alfars-contracts`; platform-agnostic primitives belong in L0a `alfars-core`.
- Keep heavy dependencies isolated to their owning crate; never pull `libm`, `pyo3`, `axum`, `arborsum-core`, `arborsum-gbdt`, or `clarabel` into unrelated crates.
- Maintain three-place synchronization on the Python `alfars` / `alfars._core` surface (`py-alfars/alfars/__init__.py`, `py-alfars/alfars/__init__.pyi`, and `crates/alfars-py/src/lib.rs`).

## Financial & Engineering Red Lines

- **PIT & Causality**: No look-ahead bias, no survivorship bias, no silent forward-fill across unavailable disclosure dates. Verify pipelines with `lab.audit_truncation(..., tol=0.0)`.
- **Independent Oracles & Real vs. Synthetic Labeling**: Never present synthetic fixtures as live market evidence. Mathematical and regression fixtures must be explicitly labeled, and new algorithms must be cross-checked against independent pure-Python reference oracles (`tests/oracles/`, NumPy/SciPy/Clarabel/LightGBM/VectorBT) with explicit tolerances.
- **No Silent Degradation**: Do not swallow errors, silence warnings without root-cause fixes, or introduce `unsafe` without measured justification and `// SAFETY:` documentation.
- **Data, Secrets & OSS Hygiene**: Credentials live strictly in local gitignored `.env` files or environment variables. Never commit personal paths, private research assets, or third-party copyrighted documents.

### Refactoring & Spec Discipline

- **Caller-First Specs (No Speculative APIs)**: Every newly proposed `pub` type or function in a refactoring spec must cite at least one concrete production caller (`crate/file:line`) targeted in the current milestone. Future-reserved interfaces belong in a non-implemented `Future Extensions` note — never ship zero-caller APIs ahead of demand.
- **Zero-Legacy & Structural Hygiene**: `tools/check_policy.py` permanently rejects any `crates/*/src/legacy*` module, `::legacy::` import, `mod.rs`, `#[path = ...]`, production `pub use *`, single-file subdirectory, or production file exceeding `1,550` LOC. Misplaced or dead code with zero callers is deleted directly rather than parked in legacy modules.
- **Vertical Slicing & Replace-Don't-Append**: Never split a refactoring into "build all new primitives in isolation" followed by "migrate callers later." Slice vertically by capability so real caller constraints shape the API immediately, and mandate replacing/delegating old implementations in the same stage rather than leaving parallel stacks.
- **Owning-Layer Encapsulation**: Upper-layer crates must not depend directly on low-level OS or native C-FFI crates (e.g., `rustix`, `winsafe`, `lz4`); encapsulate them in their single authoritative owning crate and lock allowlists in `tools/policy.toml`.
- **Pre-Commit Quantitative Audit**: Before committing any refactoring stage, audit (1) external/internal production caller counts for every newly added `pub` symbol (reject 0-caller additions), (2) intra-crate duplication of low-level dependencies or parallel engines, and (3) net Rust LOC deltas separated into production vs. test code.

## Living Documentation

- `docs/user-guide/`: Update affected user guides (`pit-and-causality.md`, `expression-engine.md`, `alpha-modeling.md`, `optimization-and-risk.md`, `execution-and-backtest.md`, `diagnostics-and-tearsheet.md`) whenever financial semantics or algorithms change.
- `docs/developer/`: Keep living architecture boundaries (`architecture/overview.md`, `architecture/modules/`, `architecture/verification-and-oracles.md`, `architecture/engineering-workflow.md`), behavioral specifications (`specifications/`), algorithm design notes (`algorithms/`), and append-only decision records (`decisions/`: "why this, why not alternatives") in sync whenever workspace boundaries, contracts, or algorithms change.

## Verification Commands

```bash
just check   # rustfmt, clippy, ruff, cargo-deny, tools/check_policy.py, cargo check
just test    # Rust unit/integration suites + Python oracle/policy/contract tests
just demo    # Offline synthetic public examples

# Fast targeted feedback
cargo test -p <crate>
just policy --diff
```
