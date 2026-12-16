# Benchmarks

Reproducible performance harnesses separated cleanly across the Python and Rust boundaries:

1. **Python-vs-Rust End-to-End Benchmark (`py-alfars/benches/bench_python_vs_rust.py`)**:
   - Compares `alfa.rs` (compiled `--release`) against `pandas`, pure `numpy`, and optional `polars` on identical deterministic synthetic panels (default: 500 instruments × 500 trading days = 250,000 cells).
   - Measures cold Parquet-to-panel and warm in-memory 4-factor TS+CS evaluation, Clarabel QP portfolio optimization + Tier-2 (`tier="t2"`, compounding NAV) account backtest, and truncation-invariance causality audit latency.
   - Run locally:
     ```sh
     cd py-alfars && uv run maturin develop --release && cd ..
     uv run --project py-alfars --no-sync python py-alfars/benches/bench_python_vs_rust.py
     ```

2. **Full Alpha Zoo Stage-by-Stage Profiler (`py-alfars/benches/bench_alpha_zoo_pipeline.py`)**:
   - Benchmarks all 6 pipeline stages across live `.data/akshare` (`955 × 30`) and synthetic `500 × 500`, `500 × 1,000`, and optional `--include-n2000` (`500 × 2,000`) panels:
     - **4-Way Expression Engine Comparison**: Alpha158 (158 pure time-series factors, both in-memory and E2E from Parquet) and 10 nested TS+CS Alpha101-style factors comparing **Pandas**, **Pure NumPy**, **Polars** (native Rust `LazyFrame`, zero Python UDFs), and **`alfa.rs`** (`eval_many_raw` / `eval_many`), plus full 450-factor Alpha Zoo throughput and top-25 slowest operator kernels.
     - **Composite Synthesis**: equal-weight & rank-average (`K = 158 / 420`) vs. NumPy `nanmean` and SciPy `rankdata`.
     - **Covariance & Rolling Clarabel QP (`N = 50..1,000`)**: `estimate_covariance` vs. `sklearn.covariance.LedoitWolf` (pinned to 1 BLAS/OpenMP thread via `threadpoolctl` to avoid OpenBLAS oversubscription), and rolling 50-rebalance Clarabel QP (low-rank $O(NK^2)$ serial `turnover_l1=0.002` and parallel `turnover_l1=0.0`) vs. Python `sklearn` + dense `clarabel`.
     - **Execution & PIT Audit**: stateless `evaluate_t1_nav`, `simulate_nav_backtest`, `lab.backtest`, and `audit_truncation(..., tol=0.0)`.
   - Run locally:
     ```sh
     uv run --project py-alfars --no-sync python py-alfars/benches/bench_alpha_zoo_pipeline.py
     uv run --project py-alfars --no-sync python py-alfars/benches/bench_alpha_zoo_pipeline.py --skip-hotspots
     uv run --project py-alfars --no-sync python py-alfars/benches/bench_alpha_zoo_pipeline.py --only-qp
     uv run --project py-alfars --no-sync python py-alfars/benches/bench_alpha_zoo_pipeline.py --include-n2000
     ```
   - **Measured Highlights** (Intel Core Ultra 9 285H, 16-core Linux `--release`, full Wave 6A/6B tables in [ADR-025](../../docs/developer/decisions/ADR-025-akshare-first-class-source-alpha-zoo-and-engine-perf.md)):
     - **4-Way Expression Engine (`500 × 500` / `500 × 1,000`)**: Alpha158 in-memory `5.2x–6.0x` vs. Pandas, `4.0x–4.7x` vs. Pure NumPy, and `0.75x–0.83x` of native Rust Polars (single-axis naive `f64` without 106-bit DD/PIT masks); 10 nested TS+CS factors **`4.3x–5.9x`** vs. Pandas, **`2.6x–3.5x`** vs. Pure NumPy, and **`1.35x–1.91x`** faster than staged Polars.
     - **450-Factor `eval_many_raw`**: `1.65 s` (`500 × 500`), `3.53 s` (`500 × 1,000`), `5.62 s` (`500 × 2,000`, `80.0 Mcells/s`; Wave 6A `3.7x–4.5x` speedup over pre-optimization baseline).
     - **Composite Synthesis (`K=420`)**: Equal-weight **`2.3x–4.6x`** vs. NumPy `nanmean`; rank-average **`16.3x–17.6x`** vs. SciPy `rankdata` (`11x–18x` Wave 6A speedup).
     - **Covariance & Low-Rank Clarabel QP (`T_cov=60`, 50 rebalances)**: Ledoit-Wolf **`13.7x–71.6x`** vs. single-thread-BLAS `sklearn` (`0.95 ms` at `N=500`, `3.44 ms` at `N=1,000`); rolling `QP_LW` (`to=0.002`) **`6.1x–13.1x`** vs. Python `sklearn` + dense `clarabel` (`1.05 s` at `N=500`, `114.6 ms` / `120.1x` parallel at `to=0.0`; `2.61 s` at `N=1,000`).
     - **Live 300-Stock CSI 300 (`955 × 300`, `431` factors)**: `1.53 s` evaluation (`80.6 Mcells/s`), `4.28–6.75 s` full 401-factor E2E QP + Tier-2 (`tier="t2"`, compounding NAV) pipeline, `audit_truncation(..., tol=0.0)` `max_abs_diff = 0.0`.

3. **Rust Criterion Micro-Benchmarks (`crates/alfars/benches/*.rs`)**:
   - `expr_eval.rs`: Expression AST parse, canonicalization, and type checking.
   - `data_slice.rs`: Window slice filtering over synthetic (or `ALFARS_BENCH_DATA`) tick rows.
   - `opt_solve.rs`: Pure-compute `alfars-book` single-book solver benchmarks (`solve_kkt_section`, `solve_research_qp` diagonal & dense, `solve_risk_budget`, and `signal_to_weights` Top-K heuristic).
   - `executor_matching.rs`: 4 real Criterion execution & matching benchmarks over deterministic in-memory synthetic panels (`nav_account_continuous_sqrt_impact`, `nav_account_lot_greedy_topup_min_comm`, `intraday_snapshot_replay`, `intraday_mbo_lob_replay`).
   - `executor_matrix_screen.rs`: Tier-1 (`t1_nav_flat_core`) date-serial kernel vs. rejected SIMD plane rewrite on 4,000 × 250 × 10 synthetic panels.
   - `executor_matrix_screen_gpu.rs`: Optional CUDA (`--features gpu`) matrix-screen throughput vs. CPU reference.
   - Run locally:
     ```sh
     cargo bench -p alfars --bench expr_eval
     cargo bench -p alfars --bench executor_matrix_screen
     ```
