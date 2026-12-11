# `alfa.rs` Engineering & AI-Agent Guidelines

`alfa.rs` is a Rust/PyO3 quantitative research, optimization, and backtesting workspace developed under a **human-in-the-loop (carbon-silicon)** discipline: humans own financial invariants, architecture, and independent math oracles; automated gates enforce crate boundaries, panic safety, and numerical parity.

## Workspace Architecture & Layering

Code is organized as a pure virtual 21-crate Cargo workspace (`crates/*`) paired with a dedicated Python subproject (`py-alfars/`):

- **L0 (`alfars-core`, `alfars-contracts`, `alfars-finmath`)**:
  - `alfars-core` (**L0a**): Pure platform-agnostic primitives — `time` (calendars/dates, `MarketTz`, `FieldArrival`, `VisibilityCtx`), `codec` (`json`/`canonical_json`/`wire`), `ids` (`InstrumentId`, `DataVersion`, `Sha256Hex`), and `provenance`. Zero OS dependencies, zero workspace crate deps (strictly `chrono`, `serde`, `serde_json`, `sha2`), crate-level strict L0 `deny` lints (0 `#[allow]`), `#![forbid(unsafe_code)]`, `no_build_rs`.
  - `alfars-contracts` (**L0b**): Pure cross-layer financial domain contracts depending strictly on `alfars-core` — `domain_ids`, `market` (`missing`, `data_views`, `prices`, `corporate_actions`), `alpha` (`signal`), `trading` (`exec`, `account_snapshot`), `governance` (`decision_facts`, `risk_exec_facts`, `artifact_closure`), and policy-quarantined `legacy` (`portfolio_t4_dto`, `exec_decls`; allowlist strictly `alfars-data`, `alfars-executor`, `alfars-portfolio` enforced by `tools/check_policy.py`). Zero business algorithms, `#![forbid(unsafe_code)]`, `no_build_rs`.
  - `alfars-finmath` (**Standalone L0**): Pure-Rust scalar financial math solvers (distributions, BSM/Black-76/Bachelier options & IV, bond YTM/IRR, convertible bond binomial tree, Merton DD); sole workspace owner of `libm` with zero workspace crate deps.
- **L1 (Physical IO & Data Primitives — 2 Independent Siblings, `alfars-data ⊥ alfars-persistence` locked in `tools/policy.toml`)**: `alfars-data` (Data-Plane read-only columnar market scans & native `arrow`/`parquet` Hive pruning; zero `datafusion`, zero `alfars-persistence`, zero CLI ingest deps), `alfars-persistence` (Control-Plane state durability, OS atomic FS & byte-compression primitives — `error` ← `{fs, compress}` ← `atomic` ← `{blob, checkpoint, wal}` + policy-quarantined `legacy/`, ratified in `ADR-009`: Unix/Windows secure FS, exclusive `lz4` byte-level block/bounded-decompress/streaming primitives, atomic publication/locks & stale-temp cleanup, immutable SHA-256 CAS blobs + physical sweep, atomic checkpoints, append-only hash-chained WAL; container-format agnostic; sole converging owner of `lz4`/`rustix`/`winsafe`/`windows-permissions`; L0a `alfars-core` only, zero `alfars-contracts`/`parquet`/`arrow`/`tokio`/`zip`/`crc32fast`/`flate2`/`alfars-data`).
- **L2 (Compute & Analytics — zero `alfars-audit` deps)**:
  - `alfars-expr` (pure-compute expression AST/DAG compiler, unified rolling/stateless CS row kernels, exact superaccumulator/106-bit DD/QR numerics; implemented in `ADR-010`: acyclic Rust 2024 DAG `error` ← `{numerics, ast}` ← `operator` ← `checked` ← `parser` / `kernels` ← `eval` + policy-quarantined `legacy/{factor_warehouse, registry, qcut}`, `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet, zero disk/Parquet/persistence I/O, zero `alfars_data::legacy::*` in core, values-only per `ADR-006`, full offline `--lib` & `expr_operator_expansion` CI coverage)
  - `alfars-strat` (pure-compute, zero-L1-dependency, I/O-free alpha modeling plane; implemented in `ADR-011`: acyclic 7-domain Rust 2024 DAG `error` ← `{schedule, preprocess, lgbm::params}`, `preprocess` ← `{synthesis, linear, online}`, `lgbm::params` ← `lgbm::ffi` ← `lgbm::booster` + policy-quarantined `legacy::factor_warehouse`; isolates `lightgbm3`/`lightgbm3-sys` C++ build with `lgbm/ffi.rs` as sole audited `unsafe` file under `#![deny(unsafe_code)]`; 7/7 strict lint ratchet, 9 prod / 0 dev deps, zero `alfars-data`/`alfars-persistence`/disk I/O, independent `walk_forward_oracle.py`, full offline `--lib` & Strat Python CI coverage)
  - `alfars-risk` (pure-compute, stateless, zero-L1-dependency ex-ante risk modeling plane; implemented in `ADR-012`: acyclic 6-domain Rust 2024 DAG `error` ← `{spectral, attribution, styles}`, `{error, spectral}` ← `cov`, plus policy-quarantined `legacy::book_compat` → `cov`; `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet, 4 prod / 0 dev deps, zero `alfars-data`/`alfars-persistence`/legacy allowlists, `nalgebra` removed from `alfars-lab`, unified $O(TN)$ Ledoit-Wolf + `cov::masked`, configurable `StyleDescriptorKind` + `MarketTz` + `AsiaBarra7` preset + dynamic $K$-factor WLS-SVD, `alfars.estimate_covariance`, independent pure-NumPy `cov_and_neutralize_oracle.py`, and full offline `--lib` & Risk Python CI coverage)
  - `alfars-book` (pure-compute, stateless, zero-L1-dependency single-book portfolio construction & optimization plane; implemented in `ADR-013`: acyclic 9-domain Rust 2024 DAG `error` ← `{numerics, book, heuristic, erc}`, `{error, numerics}` ← `{prep, kkt}`, `{error, numerics, kkt}` ← `qp` ← `controls/{fill_bound}`, plus policy-quarantined `legacy::{optimizer, neutral_qp}`; isolates `clarabel`/`amd` strictly for linearly constrained convex QP [`ZeroConeT` + `NonnegativeConeT` only, zero SOCP cones], exact KKT + `alfars.solve_kkt`, Spinu Newton/CCD ERC + group budgets, Clarabel-free Top-$K$/rank heuristics, single-section prep/pinning/drift/hysteresis, and dynamic-$K$/`MarketTz` controls; `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet [`8/21` locked crates], 7 prod / 0 dev deps, zero `alfars-data`/`alfars-persistence`/`alfars-expr`/consumed legacy allowlists, `DEBT-081` closed, independent pure-NumPy `qp_optimizer_oracle.py`, 7 real Criterion solver benchmarks, and full offline `--lib` & Python CI coverage)
  - Unidirectional allocation pipeline: `alfars-risk` → `alfars-book` → `alfars-portfolio` → `alfars-executor` (`{risk, book, portfolio}` are decoupled from `alfars-data` via L0 `data_views`/`prices`)
  - `alfars-diag` (lean ex-post analytics, zero direct `alfars-persistence`)
- **L3 (Vertical Workflows & Governance)**: `alfars-lab` (`AlfarsLab` orchestrator, `#![forbid(unsafe_code)]`, pure-Rust `PipelineRunner`, research epoch `cutoff` enforcement, task scheduler, factor catalog; zero direct `reqwest`/`tokio`), `alfars-distributed` (`#![forbid(unsafe_code)]`, coordinator/worker HTTP & research-bundle dispatch), `alfars-warehouse` (`#![forbid(unsafe_code)]`, passive research artifact registry with `WarehouseMode::{ResearchRw, ProductionRo}` isolation, signed `ArtifactClosure` promotion, zero direct `tokio`, delegating state durability to L1 `alfars-persistence`), `alfars-audit` (governance, compliance, append-only audit trails; zero `tokio`), `alfars-mine` (GP/LLM expression mining).
- **L4 (Surfaces)**: `crates/alfars` pure-Rust facade, `crates/alfars-py` (isolates `pyo3`/`numpy` as `alfars._core`), `crates/alfars-server` (isolates `axum`), `crates/alfars-cli` (write-side Tushare ingest, lake migration, diagnostic & cluster CLIs; isolates `tracing-appender`/`time`).
- **Python Subproject (`py-alfars/`)**: `alfars/` facade & `.pyi` stubs, `pyproject.toml`, `tests/`, `tests/oracles/`, `benches/`.

### Dependency Rules
- Never introduce upward or cyclic dependencies across layers. Shared IDs and pure financial contract DTOs belong in L0b `alfars-contracts`; platform-agnostic primitives belong in L0a `alfars-core`.
- Keep heavy dependencies isolated to their owning crate; never pull `libm`, `pyo3`, `axum`, `lightgbm3`, or `clarabel` into unrelated crates.
- Maintain three-place synchronization on the Python `alfars` / `alfars._core` surface (`py-alfars/alfars/__init__.py`, `py-alfars/alfars/__init__.pyi`, and `crates/alfars-py/src/lib.rs`).

## Financial & Engineering Red Lines

- **PIT & Causality**: No look-ahead bias, no survivorship bias, no silent forward-fill across unavailable disclosure dates. Verify pipelines with `lab.audit_truncation(..., tol=0.0)`.
- **Independent Oracles & Real vs. Synthetic Labeling**: Never present synthetic fixtures as live market evidence. Mathematical and regression fixtures must be explicitly labeled, and new algorithms must be cross-checked against independent pure-Python reference oracles (`tests/oracles/`, NumPy/SciPy/Clarabel/LightGBM/VectorBT) with explicit tolerances.
- **No Silent Degradation**: Do not swallow errors, silence warnings without root-cause fixes, or introduce `unsafe` without measured justification and `// SAFETY:` documentation.
- **Data, Secrets & OSS Hygiene**: Credentials live strictly in local gitignored `.env` files or environment variables. Never commit personal paths, private research assets, or third-party copyrighted documents.

### Refactoring & Spec Discipline

- **Caller-First Specs (No Speculative APIs)**: Every newly proposed `pub` type or function in a refactoring spec must cite at least one concrete production caller (`crate/file:line`) targeted in the current milestone. Future-reserved interfaces belong in a non-implemented `Future Extensions` note — never ship zero-caller APIs ahead of demand.
- **Strict Disposition (Delete vs. Quarantine)**: Misplaced or dead code with **zero external callers** is deleted directly. Misplaced code with **active external callers** is isolated inside a `tools/policy.toml`-guarded `legacy/` module (zero `core -> legacy` back-edges, zero crate-root re-exports, zero inherent `impl` blocks for core types).
- **Vertical Slicing & Replace-Don't-Append**: Never split a refactoring into "build all new primitives in isolation" followed by "migrate callers later." Slice vertically by capability so real caller constraints shape the API immediately, and mandate replacing/delegating old implementations in the same stage rather than leaving parallel stacks.
- **Owning-Layer Encapsulation**: Upper-layer crates must not depend directly on low-level OS or native C-FFI crates (e.g., `rustix`, `winsafe`, `lz4`); encapsulate them in their single authoritative owning crate and lock allowlists in `tools/policy.toml`.
- **Pre-Commit Quantitative Audit**: Before committing any refactoring stage, audit (1) external/internal production caller counts for every newly added `pub` symbol (reject 0-caller additions), (2) intra-crate duplication of low-level dependencies or parallel engines, and (3) net Rust LOC deltas separated into production vs. test code.

## Living Documentation

- `docs/user-guide/`: Update affected user guides (`pit-and-causality.md`, `expression-engine.md`, `alpha-modeling.md`, `optimization-and-risk.md`, `execution-and-backtest.md`) whenever financial semantics or algorithms change.
- `docs/developer/`: Keep living architecture boundaries (`architecture/overview.md`, `architecture/modules/`, `architecture/verification-and-oracles.md`, `architecture/engineering-workflow.md`), behavioral specifications (`specifications/`), algorithm design notes (`algorithms/`), and append-only decision records (`decisions/`: "why this, why not alternatives") in sync whenever workspace boundaries, contracts, or algorithms change.

## Verification Commands

```bash
make check   # rustfmt, clippy, ruff, cargo-deny, tools/check_policy.py, cargo check
make test    # Rust unit/integration suites + Python oracle/policy/contract tests
make demo    # Offline synthetic public examples

# Fast targeted feedback
cargo test -p <crate>
uv run --project py-alfars --no-sync python tools/check_policy.py --diff
```
