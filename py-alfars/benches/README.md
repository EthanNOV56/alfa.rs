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

2. **Rust Criterion Micro-Benchmarks (`crates/alfars/benches/*.rs`)**:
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
