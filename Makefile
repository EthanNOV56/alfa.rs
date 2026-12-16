.PHONY: sync build build-dev check fmt lint deny policy test test-rust test-py demo bench

UV := uv run --project py-alfars --no-sync

sync:
	cd py-alfars && uv sync --extra dev --extra interop --extra demo

build:
	rm -f py-alfars/alfars/_core.cpython-*.so py-alfars/alfars/_core.cp*.pyd
	cd py-alfars && uv run maturin develop --release

build-dev:
	rm -f py-alfars/alfars/_core.cpython-*.so py-alfars/alfars/_core.cp*.pyd
	cd py-alfars && uv run maturin develop

fmt:
	cargo fmt --all -- --check

CLIPPY_CRATES := \
	-p alfars-core -p alfars-contracts -p alfars-finmath -p alfars-data -p alfars-persistence -p alfars-audit \
	-p alfars-expr -p alfars-risk -p alfars-strat -p alfars-book \
	-p alfars-portfolio -p alfars-executor -p alfars-diag \
	-p alfars-warehouse -p alfars-mine -p alfars-lab -p alfars-distributed \
	-p alfars -p alfars-py -p alfars-cli

lint:
	cargo clippy $(CLIPPY_CRATES) --lib --no-deps -- -D warnings
	cargo clippy -p alfars-server -p alfars-cli --bins --no-deps -- -D warnings
	$(UV) ruff check --config py-alfars/pyproject.toml py-alfars/alfars/ py-alfars/tests/ py-alfars/benches/ examples/

deny:
	cargo update --dry-run -q
	cargo deny fetch db index
	cargo deny check advisories bans sources licenses

policy:
	$(UV) python tools/check_policy.py

check: fmt lint deny policy
	cargo check --workspace
	cargo check -p alfars --benches

test-rust:
	cargo test -p alfars-core -p alfars-contracts -p alfars-finmath -p alfars-data -p alfars-persistence -p alfars-audit -p alfars-expr -p alfars-risk -p alfars-strat -p alfars-book -p alfars-portfolio -p alfars-executor -p alfars-diag -p alfars-warehouse -p alfars-mine -p alfars-lab -p alfars-distributed -p alfars -p alfars-cli --lib
	cargo test -p alfars-data -p alfars-persistence -p alfars-expr -p alfars-risk -p alfars-strat -p alfars-book -p alfars-portfolio -p alfars-executor -p alfars-diag -p alfars-audit -p alfars-warehouse -p alfars-mine -p alfars-lab -p alfars-distributed -p alfars --test '*'
	cargo test -p alfars-server -p alfars-cli --bins

test-py:
	cd py-alfars && uv run --no-sync pytest \
		tests/test_policy_guard.py \
		tests/test_akshare_source.py \
		tests/test_alpha_zoo_parity.py \
		tests/test_human_oracles.py \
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
		tests/test_research_ergonomics.py \
		tests/test_strat_and_risk_contracts.py \
		tests/test_warehouse_core.py -q

test: test-rust test-py

demo:
	$(UV) python examples/fetch_public_etfs.py --synthetic
	$(UV) python examples/01_public_factor_research.py --synthetic
	$(UV) python examples/02_simple_etf_rotation_strategy.py --synthetic
	$(UV) python examples/03_akshare_alpha_zoo_e2e.py --synthetic

bench:
	$(UV) python py-alfars/benches/bench_python_vs_rust.py
