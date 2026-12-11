# Carbon-Silicon Engineering Workflow & Phase 2 Roadmap

## Human-in-the-Loop Development Discipline

`alfa.rs` is developed through an explicit **human-in-the-loop (carbon-silicon)** workflow rather than unconstrained code generation:

- **Human owns**:
  - Domain & financial invariants (PIT causality, disclosure-date gating, A-share T+1 / limit-up / suspension rules, zero silent forward-filling).
  - Crate layering, dependency isolation, and public API ergonomics.
  - Independent mathematical reference oracles (`tests/oracles/`) and acceptance tolerances.
  - Final code review, trade-off decision records (`docs/developer/decisions/`), and release gates.
- **Mechanical gates enforce**:
  - [`AGENTS.md`](../../../AGENTS.md) codifies workspace boundaries, red lines, and verification commands.
  - [`tools/check_policy.py`](../../../tools/check_policy.py) + [`tools/policy.toml`](../../../tools/policy.toml) enforce acyclic L0–L4 layers, heavy-dependency isolation, `unsafe` file allowlists, diff-based panic/unwrap guards, and whole-repo OSS hygiene.
  - CI (`.github/workflows/ci.yml`) runs `rustfmt`, `cargo-deny`, `cargo clippy --no-deps -- -D warnings` on **21/21 workspace crates** (20/21 Rust crates in `rust-check-and-test` plus `alfars-py` in `python-surface-and-demo`), offline Rust unit/integration suites, three-place Python surface sync (`tests/test_lib_surface.py`), independent Python math oracles, and offline synthetic demos.

---

## Phase 2 Deep-Dive, Refactoring & Human-Oracle Roadmap

Following the clean Phase 1 public baseline (`v0.5.0-alpha.1`), ongoing work progresses subsystem by subsystem in small, human-reviewed PRs combining **independent Python oracle authorship**, **monolithic file splitting**, and **first-principles algorithm reviews**:

| Milestone | Subsystem | Hand-Written Python Oracle (`tests/oracles/`) | Engineering & Refactoring Targets |
|---|---|---|---|
| **M1** | `alfars-expr` | `classic_factors_oracle.py` (active — rolling mean/std/corr/rank, CS z-score & OLS resid, classic Alpha101/158 formulas) | Acyclic Rust 2024 decomposition, kernel convergence & dead `corpus.rs`/`bulk.rs` deletion complete ([ADR-010](../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md)); continue tightening SIMD/cache profiling benchmarks |
| **M2** | `alfars-data` | `pit_joins_oracle.py` (planned — strict backward AsOf join, `ann_date` fundamental disclosure gating, suspension mask propagation) | Streamline `DataSpec` test helpers; document canonical schema edge cases |
| **M3** | `alfars-risk` + `alfars-book` | `cov_and_neutralize_oracle.py` (**active** in `tests/test_human_oracles.py` under [ADR-012](../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md) — pure-NumPy/stdlib offline Ledoit-Wolf, causal pairwise EWMA, complete-case sample & masked diagonal covariance, spectral conditioning & effective rank, ex-ante risk attribution, discrete winsorize/z-score & dynamic $K$-factor thin-QR WLS/OLS style neutralization) & `qp_optimizer_oracle.py` (**active** in `tests/test_human_oracles.py` under [ADR-013](../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md) — pure-NumPy/stdlib offline analytical Markowitz KKT saddle-point solver, sorted-breakpoint KKT + turnover bisection, FISTA & scaled-ADMM linearly constrained convex QP + exact KKT optimality certificates & Spinu log-barrier Newton ERC / group budgets with zero `scipy`/`cvxpy`/`clarabel`/`alfars` deps) | **Complete (`alfars-risk` [ADR-012](../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md) + `alfars-book` [ADR-013](../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md), Stages 1–3)**: `alfars-risk` zero-L1 6-domain DAG (`4` prod / `0` dev deps, `nalgebra` removed from `alfars-lab`, `AsiaBarra7` preset + dynamic $K$ WLS-SVD, `alfars.estimate_covariance`, 7/7 `[strict_lint_ratchet]`); `alfars-book` zero-L1 9-domain DAG (`7` prod / `0` dev deps, triple legacy domino exit closing `DEBT-081` → `book_compat` `["alfars-diag"]` / `qcut` / `alfars-data`, 4 pure single-book capability groups absorbed from `alfars-lab` [`-3,566 LOC`], linearly constrained convex QP [`ZeroConeT` + `NonnegativeConeT` only], dynamic-$K$/`MarketTz` `controls`, `legacy::{optimizer, neutral_qp}`, **8th** 7/7 `[strict_lint_ratchet]` crate, `alfars.solve_kkt`, 75 offline Rust tests, `test_research_ergonomics.py` CI, and 7 real Criterion solver benchmarks) |
| **M4** | `alfars-executor` | `t1_backtest_oracle.py` (planned — T+1 holdings, lot rounding, limit-up/down lockup, suspension freeze, sided fees) | Decompose `serial_matrix.rs` & document LOB queue-priority edge cases |
| **M5** | `alfars-strat` | `walk_forward_oracle.py` (active in `tests/test_human_oracles.py` — purged rolling/expanding Ridge/OLS/Lasso/ElasticNet without PrefixGrams, bounded simplex, strictly causal Fixed-Share & Discounted-MWU online experts, CS transforms & preview blending) | **Complete ([ADR-011](../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md), Stages 1–3)**: zero-L1 acyclic 7-domain DAG, isolated `lgbm/ffi.rs`, 6 pure L2 primitives absorbed from `alfars-lab`, 7/7 `[strict_lint_ratchet]` (`6/21` crates), offline `--lib` + Strat Python CI coverage, and 3-place Python surface unification |
| **M6** | `alfars-mine` + Governance | Governance & oracle CI coverage across all M1–M5 modules | Split remaining monolithic `alfars-lab/src/scheduler.rs`; expand `[strict_lint_ratchet]` beyond the current **`8/21` locked crates** (`alfars-core`, `alfars-contracts`, `alfars-finmath`, `alfars-persistence`, `alfars-expr`, `alfars-strat`, `alfars-risk`, `alfars-book`) across remaining L2–L4 crates (21/21 Clippy `-D warnings` active; 17/21 `#![forbid(unsafe_code)]`; `PipelineRunner` sunk to `alfars-lab` in Wave 4; all 3 `DEBT` `unsafe` files retired in Wave 2) |
