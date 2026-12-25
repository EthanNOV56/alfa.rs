# Command runner for `alfa.rs`. Run `just` to list available recipes.

uv := "uv run --project py-alfars --no-sync"

rust_lib_crates := (
    "-p alfars-core -p alfars-contracts -p alfars-finmath"
    + " -p alfars-data -p alfars-persistence -p alfars-audit"
    + " -p alfars-learn -p alfars-expr -p alfars-risk -p alfars-strat -p alfars-book"
    + " -p alfars-portfolio -p alfars-executor -p alfars-diag"
    + " -p alfars-warehouse -p alfars-mine -p alfars-lab -p alfars-distributed"
    + " -p alfars -p alfars-cli"
)

clippy_crates := rust_lib_crates + " -p alfars-py"

rust_it_crates := (
    "-p alfars-data -p alfars-persistence"
    + " -p alfars-learn -p alfars-expr -p alfars-risk -p alfars-strat -p alfars-book"
    + " -p alfars-portfolio -p alfars-executor -p alfars-diag"
    + " -p alfars-audit -p alfars-warehouse -p alfars-mine -p alfars-lab -p alfars-distributed"
    + " -p alfars"
)

[private]
default:
    @just --list --unsorted

# Install Python dev/interop/demo dependencies into py-alfars/.venv
sync:
    cd py-alfars && uv sync --extra dev --extra interop --extra demo

# Compile release PyO3 extension via maturin
build:
    rm -f py-alfars/alfars/_core.cpython-*.so py-alfars/alfars/_core.cp*.pyd
    cd py-alfars && uv run maturin develop --release

# Compile release PyO3 extension with pure-Rust Burn neural backend (`nn`)
build-nn:
    rm -f py-alfars/alfars/_core.cpython-*.so py-alfars/alfars/_core.cp*.pyd
    cd py-alfars && uv run maturin develop --release --features nn

# Compile release PyO3 extension with Burn CUDA neural backend (`nn-cuda`)
build-nn-cuda:
    rm -f py-alfars/alfars/_core.cpython-*.so py-alfars/alfars/_core.cp*.pyd
    cd py-alfars && uv run maturin develop --release --features nn-cuda

# Compile debug PyO3 extension via maturin
build-dev:
    rm -f py-alfars/alfars/_core.cpython-*.so py-alfars/alfars/_core.cp*.pyd
    cd py-alfars && uv run maturin develop

# Check Rust formatting across the workspace
fmt:
    cargo fmt --all -- --check

# Run Clippy across all 22 crates and Ruff across Python sources
lint:
    cargo clippy {{ clippy_crates }} --lib --no-deps -- -D warnings
    cargo clippy -p alfars-server -p alfars-cli --bins --no-deps -- -D warnings
    {{ uv }} ruff check --config py-alfars/pyproject.toml py-alfars/alfars/ py-alfars/tests/ py-alfars/benches/ examples/

# Verify supply-chain advisories, bans, sources, and licenses
deny:
    cargo update --dry-run -q
    cargo deny fetch db index
    cargo deny check advisories bans sources licenses

# Run workspace architecture, safety, hygiene, and diff policy checks
[positional-arguments]
policy *args:
    {{ uv }} python tools/check_policy.py ${1+"$@"}

# Run all static checks (fmt, lint, deny, policy, cargo check)
check: fmt lint deny policy
    cargo check --workspace
    cargo check -p alfars --benches

# Run offline Rust unit, integration, and binary test suites
test-rust:
    cargo test {{ rust_lib_crates }} --lib
    cargo test {{ rust_it_crates }} --test '*'
    cargo test -p alfars-server -p alfars-cli --bins

# Run offline Rust neural backend test suites (`--features nn`)
test-rust-nn:
    cargo test -p alfars-learn -p alfars-strat -p alfars-lab --features nn --lib
    cargo test -p alfars-learn -p alfars-strat -p alfars-lab --features nn --test '*'

# Run offline Python oracle, policy, surface-sync, and contract tests
[positional-arguments]
test-py *args:
    cd py-alfars && uv run --no-sync pytest \
        tests/test_policy_guard.py \
        tests/test_akshare_source.py \
        tests/test_alpha_zoo_parity.py \
        tests/test_human_oracles.py \
        tests/test_expr_parser_oracle.py \
        tests/test_expr_semantics.py \
        tests/test_audit_core.py \
        tests/test_backtest_edge_cases.py \
        tests/test_batch_eval_and_reentrancy.py \
        tests/test_dataspec_pit_joins.py \
        tests/test_declarative_factor_warehouse.py \
        tests/test_diag_core.py \
        tests/test_distributed_core.py \
        tests/test_executor_core.py \
        tests/test_factor_board_server.py \
        tests/test_factor_cache.py \
        tests/test_factor_postprocess.py \
        tests/test_feedback_regression_gaps.py \
        tests/test_intraday_bar_and_futures_contracts.py \
        tests/test_intraday_snapshot_and_lob.py \
        tests/test_lab_core.py \
        tests/test_lab_workflow_regressions.py \
        tests/test_lib_surface.py \
        tests/test_opt_portfolio_v1.py \
        tests/test_execution_and_audit_contracts.py \
        tests/test_live_predict_and_hysteresis.py \
        tests/test_local_mining_lifecycle.py \
        tests/test_mine_core.py \
        tests/test_pipeline_replay_and_lgbm_contracts.py \
        tests/test_pit_universe_filtering.py \
        tests/test_portfolio_core.py \
        tests/test_pure_style_portfolios.py \
        tests/test_qp_cov_and_futures_contracts.py \
        tests/test_quant_infra_v3.py \
        tests/test_research_ergonomics.py \
        tests/test_strat_and_risk_contracts.py \
        tests/test_t2_backtest_oracle.py \
        tests/test_warehouse_core.py -q ${1+"$@"}

# Run all offline Rust and Python test suites
test: test-rust test-py

# Run offline synthetic public examples
demo:
    {{ uv }} python examples/fetch_public_etfs.py --synthetic
    {{ uv }} python examples/01_public_factor_research.py --synthetic
    {{ uv }} python examples/02_simple_etf_rotation_strategy.py --synthetic
    {{ uv }} python examples/03_akshare_alpha_zoo_e2e.py --synthetic

# Run reproducible Python-vs-Rust benchmark
[positional-arguments]
bench *args:
    {{ uv }} python py-alfars/benches/bench_python_vs_rust.py ${1+"$@"}
