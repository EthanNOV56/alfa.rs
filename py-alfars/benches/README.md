# Benchmarks

Reproducible performance harnesses separated cleanly across the Python and Rust boundaries:

1. **Python-vs-Rust End-to-End Benchmark (`py-alfars/benches/bench_python_vs_rust.py`)**:
   - Compares `alfa.rs` (compiled `--release`) against idiomatic `pandas`/`numpy` on identical deterministic synthetic panels (default: 500 instruments × 500 trading days = 250,000 cells).
   - Measures multi-factor expression evaluation, Clarabel QP portfolio optimization + T+1 account backtest, and truncation-invariance causality audit latency.
   - Run locally:
     ```sh
     cd py-alfars && uv run maturin develop --release && cd ..
     uv run --project py-alfars --no-sync python py-alfars/benches/bench_python_vs_rust.py
     ```

2. **Full Alpha Zoo Stage-by-Stage Profiler (`py-alfars/benches/bench_alpha_zoo_pipeline.py`)**:
   - Benchmarks all 6 pipeline stages (panel load, 450-factor Alpha158/101/191 evaluation vs. Pandas/NumPy, top-25 slowest factors & isolated operator kernels, equal-weight/rank-average synthesis vs. NumPy/SciPy, covariance & rolling Clarabel QP/KKT across `N = 50..1,000`, and T+1/T+2 backtest + `audit_truncation(..., tol=0.0)`) across live `.data/akshare` (`955 × 30`) and synthetic `500 × 500`, `500 × 1,000`, and optional `--include-n2000` (`500 × 2,000`) panels.
   - Run locally:
     ```sh
     uv run --project py-alfars --no-sync python py-alfars/benches/bench_alpha_zoo_pipeline.py
     uv run --project py-alfars --no-sync python py-alfars/benches/bench_alpha_zoo_pipeline.py --include-n2000
     ```
   - **Measured Wave 6A/6B Summary** (16-core Linux `--release`, full tables in [ADR-025](../../docs/developer/decisions/ADR-025-akshare-first-class-source-alpha-zoo-and-engine-perf.md)):
     - **450-Factor `eval_many_raw`**: `500 × 500` `5.98 s → 1.61 s` (`3.72x`), `500 × 1,000` `12.59 s → 3.15 s` (`4.00x`), `500 × 2,000` `25.35 s → 5.62 s` (`4.51x`, `80.0 Mcells/s`); Alpha158 `6.62x` faster than in-memory Pandas/NumPy at `500 × 500`.
     - **Composite Synthesis (`K=420`)**: Equal-weight `11.1x–18.1x` (`2.6x–4.45x` vs. NumPy `nanmean`); rank-average `10x–13x` (`15x–26x` vs. SciPy `rankdata`).
     - **Covariance & Low-Rank Clarabel QP (`T_cov=60`, 50 rebalances)**: Ledoit-Wolf `21x–50.3x` (`59.4 ms → 1.18 ms` at `N=500`), EWMA `33x–88.7x`, rolling `QP_LW` `11.5x` (`12.27 s → 1.07 s` at `N=500`, `109.5 ms` parallel at `turnover_l1=0.0`; `2.62 s` at `N=1,000`).
     - **Live 300-Stock CSI 300 (`955 × 300`, `431` factors)**: `1.53 s` evaluation (`80.6 Mcells/s`), `4.28–6.75 s` full 401-factor E2E QP+T+2 pipeline, `audit_truncation(..., tol=0.0)` `max_abs_diff = 0.0`.

3. **Rust Criterion Micro-Benchmarks (`crates/alfars/benches/*.rs`)**:
   - `expr_eval.rs`: Expression AST parse, canonicalization, and type checking.
   - `data_slice.rs`: Window slice filtering over synthetic (or `ALFARS_BENCH_DATA`) tick rows.
   - `opt_solve.rs`: Optimizer objective/solver/relax-ladder assembly.
   - `executor_matching.rs`: 4 real Criterion execution & matching benchmarks over deterministic in-memory synthetic panels (`nav_account_continuous_sqrt_impact`, `nav_account_lot_greedy_topup_min_comm`, `intraday_snapshot_replay`, `intraday_mbo_lob_replay`).
   - `executor_matrix_screen.rs`: T1/T2 date-serial vs. rejected SIMD plane rewrite on 4,000 × 250 × 10 panels.
   - `executor_matrix_screen_gpu.rs`: Optional CUDA (`--features gpu`) matrix-screen throughput vs. CPU reference.
   - Run locally:
     ```sh
     cargo bench -p alfars --bench expr_eval
     cargo bench -p alfars --bench executor_matrix_screen
     ```
