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
| **M3** | `alfars-risk` + `alfars-book` | `cov_and_neutralize_oracle.py` (**active** in `tests/test_human_oracles.py` under [ADR-012](../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md) — pure-NumPy/stdlib offline Ledoit-Wolf, causal pairwise EWMA, complete-case sample & masked diagonal covariance, spectral conditioning & effective rank, ex-ante risk attribution, discrete winsorize/z-score & dynamic $K$-factor thin-QR WLS/OLS style neutralization) & `qp_optimizer_oracle.py` (planned — CVXPY/SciPy QP + L1 turnover + KKT checks) | **`alfars-risk` Complete ([ADR-012](../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md), Stages 1–3)**: acyclic 6-domain DAG, zero-L1 exit (`4` prod / `0` dev deps), `nalgebra` removed from `alfars-lab`, configurable style engine (`AsiaBarra7` preset + dynamic $K$ WLS-SVD), 6 cross-workspace risk absorptions, unified $O(TN)$ Ledoit-Wolf, `legacy::book_compat`, 7/7 `[strict_lint_ratchet]` (`7/21` crates), 3-place Python surface (`alfars.estimate_covariance`), and offline `--lib` + Risk Python CI; next: `alfars-book` decomposition, KKT residual diagnostics & infeasible-problem relax-ladder tests |
| **M4** | `alfars-executor` | `t1_backtest_oracle.py` (planned — T+1 holdings, lot rounding, limit-up/down lockup, suspension freeze, sided fees) | Decompose `serial_matrix.rs` & document LOB queue-priority edge cases |
| **M5** | `alfars-strat` | `walk_forward_oracle.py` (active in `tests/test_human_oracles.py` — purged rolling/expanding Ridge/OLS/Lasso/ElasticNet without PrefixGrams, bounded simplex, strictly causal Fixed-Share & Discounted-MWU online experts, CS transforms & preview blending) | **Complete ([ADR-011](../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md), Stages 1–3)**: zero-L1 acyclic 7-domain DAG, isolated `lgbm/ffi.rs`, 6 pure L2 primitives absorbed from `alfars-lab`, 7/7 `[strict_lint_ratchet]` (`6/21` crates), offline `--lib` + Strat Python CI coverage, and 3-place Python surface unification |
| **M6** | `alfars-mine` + Governance | Governance & oracle CI coverage across all M1–M5 modules | Split remaining monolithic `alfars-lab/src/scheduler.rs`; expand `[strict_lint_ratchet]` beyond the current `7/21` locked crates (`alfars-core`, `alfars-contracts`, `alfars-finmath`, `alfars-persistence`, `alfars-expr`, `alfars-strat`, `alfars-risk`) across remaining L2–L4 crates (21/21 Clippy `-D warnings` active; 17/21 `#![forbid(unsafe_code)]`; `PipelineRunner` sunk to `alfars-lab` in Wave 4; all 3 `DEBT` `unsafe` files retired in Wave 2) |
