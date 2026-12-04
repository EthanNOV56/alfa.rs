# Carbon-Silicon Engineering Workflow & Phase 2 Roadmap

## Human-in-the-Loop Development Discipline

`alfa.rs` is developed through an explicit **human-in-the-loop (carbon-silicon)** workflow rather than unconstrained code generation:

- **Human owns**:
  - Domain & financial invariants (PIT causality, disclosure-date gating, A-share T+1 / limit-up / suspension rules, zero silent forward-filling).
  - Crate layering, dependency isolation, and public API ergonomics.
  - Independent mathematical reference oracles (`tests/oracles/`) and acceptance tolerances.
  - Final code review, architectural trade-off decisions (`docs/architecture/decisions/`), and release gates.
- **Mechanical gates enforce**:
  - [`AGENTS.md`](../../AGENTS.md) codifies workspace boundaries, red lines, and verification commands.
  - [`tools/check_policy.py`](../../tools/check_policy.py) + [`tools/policy.toml`](../../tools/policy.toml) enforce acyclic L0–L4 layers, heavy-dependency isolation, `unsafe` file allowlists, diff-based panic/unwrap guards, and whole-repo OSS hygiene.
  - CI (`.github/workflows/ci.yml`) runs `rustfmt`, `cargo-deny`, `cargo clippy --no-deps -- -D warnings` on **13/19 core library crates** (all L0, `persistence`, L2 `expr`/`risk`/`strat`/`book`/`portfolio`/`executor`/`diag`, L3 `audit`/`warehouse`/`distributed`, and the `alfars` facade; remaining `alfars-data`, `alfars-mine`, `alfars-lab`, `alfars-py`, `alfars-server`, `alfars-cli` are slated for Phase 2 warning cleanup), offline Rust unit/integration suites, three-place Python surface sync (`tests/test_lib_surface.py`), independent Python math oracles, and offline synthetic demos.

---

## Phase 2 Deep-Dive, Refactoring & Human-Oracle Roadmap

Following the clean Phase 1 public baseline (`v0.5.0-alpha.1`), ongoing work progresses subsystem by subsystem in small, human-reviewed PRs combining **independent Python oracle authorship**, **monolithic file splitting**, and **first-principles algorithm reviews**:

| Milestone | Subsystem | Hand-Written Python Oracle (`tests/oracles/`) | Engineering & Refactoring Targets |
|---|---|---|---|
| **M1** | `alfars-expr` | `classic_factors_oracle.py` (rolling mean/std/corr/rank, CS z-score & OLS resid, classic Alpha101/158 formulas) | Split large `eval.rs` / `corpus.rs` modules; tighten SIMD/cache profiling benchmarks |
| **M2** | `alfars-data` | `pit_joins_oracle.py` (strict backward AsOf join, `ann_date` fundamental disclosure gating, suspension mask propagation) | Streamline `DataSpec` test helpers; document canonical schema edge cases |
| **M3** | `alfars-risk` + `alfars-book` | `cov_and_neutralize_oracle.py` (Ledoit-Wolf shrinkage, WLS neutralization) & `qp_optimizer_oracle.py` (CVXPY/SciPy QP + L1 turnover + KKT checks) | Expand KKT residual diagnostics and infeasible-problem relax-ladder tests |
| **M4** | `alfars-executor` | `t1_backtest_oracle.py` (T+1 holdings, lot rounding, limit-up/down lockup, suspension freeze, sided fees) | Decompose `serial_matrix.rs` & document LOB queue-priority edge cases |
| **M5** | `alfars-strat` | `walk_forward_oracle.py` (rolling Ridge/OLS walk-forward & online Hedge weight updates) | Verify LightGBM C-API vs Python feature-order & live-predict parity |
| **M6** | `alfars-mine` + Governance | Governance & oracle CI coverage across all M1–M5 modules | Split remaining monolithic `alfars-lab/src/scheduler.rs`; expand Clippy `-D warnings` to the remaining 6 crates (`data`/`mine`/`lab`/`py`/`server`/`cli`) (`PipelineRunner` sunk to `alfars-lab` in Wave 4; all 3 `DEBT` `unsafe` files retired in Wave 2) |
