"""Offline deterministic parity suite for Alpha158 (158), Alpha101 (101), and Alpha191 (191).

All test datasets in this module are explicitly labeled synthetic multi-asset mathematical
verification fixtures (zero network access, deterministic RNG seed) cross-checked against
the independent zero-`alfars` reference oracle in `tests/oracles/alpha_zoo_oracle.py`.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import alfars as al
from alfars import alpha_zoo as az
from tests.oracles import alpha_zoo_oracle as zoo_oracle

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CATALOG_DIR = _REPO_ROOT / "crates" / "alfars-expr" / "src" / "catalog"
_ORACLE_PATH = Path(__file__).resolve().parent / "oracles" / "alpha_zoo_oracle.py"


def _parse_rust_const_pairs(rs_path: Path, const_name: str) -> list[tuple[str, str]]:
    """Parse `pub const <const_name>: &[(&str, &str)] = &[ ... ];` directly from Rust source."""
    text = rs_path.read_text(encoding="utf-8")
    m = re.search(
        rf"pub const {re.escape(const_name)}: &\[\(&str, &str\)\] = &\[(.*?)\];",
        text,
        flags=re.DOTALL,
    )
    assert m is not None, f"Could not find {const_name} in {rs_path}"
    body = m.group(1)
    pairs = re.findall(r'\(\s*"([^"]+)"\s*,\s*"([^"]+)"\s*,?\s*\)', body)
    assert pairs, f"No entries parsed for {const_name} in {rs_path}"
    return pairs


def _align_cols(values: np.ndarray, actual_codes: list[str], target_codes: list[str]) -> np.ndarray:
    idx = [actual_codes.index(c) for c in target_codes]
    return np.asarray(values, dtype=np.float64)[:, idx]


@pytest.fixture(scope="module")
def synthetic_zoo_fixture(tmp_path_factory: pytest.TempPathFactory):
    """Explicitly labeled synthetic multi-asset panel (`T=110`, `N=16`) for offline CI parity."""
    tmp_dir = tmp_path_factory.mktemp("alpha_zoo_synth")
    rng = np.random.default_rng(20261213)
    n_days, n_assets = 110, 16
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    symbols = [f"{600000 + i:06d}.SH" for i in range(n_assets)]

    # Generate synthetic benchmark index OHLC
    bench_rets = rng.normal(0.0004, 0.011, size=n_days)
    bench_close = 3500.0 * np.exp(np.cumsum(bench_rets))
    bench_open = bench_close * np.exp(rng.normal(0.0, 0.004, size=n_days))

    # Generate synthetic multi-asset OHLCV + VWAP + market cap + 4 sector codes
    betas = rng.uniform(0.6, 1.4, size=n_assets)
    idio = rng.normal(0.0002, 0.019, size=(n_days, n_assets))
    stock_rets = bench_rets[:, None] * betas[None, :] + idio

    base_px = rng.uniform(12.0, 85.0, size=n_assets)
    close = base_px[None, :] * np.exp(np.cumsum(stock_rets, axis=0))
    open_px = close * np.exp(rng.normal(0.0, 0.007, size=(n_days, n_assets)))
    body_hi = np.maximum(open_px, close)
    body_lo = np.minimum(open_px, close)
    high = body_hi * (1.0 + rng.uniform(0.002, 0.024, size=(n_days, n_assets)))
    low = body_lo * (1.0 - rng.uniform(0.002, 0.024, size=(n_days, n_assets)))
    w_vwap = rng.uniform(0.2, 0.8, size=(n_days, n_assets))
    vwap = low + w_vwap * (high - low)

    volume = rng.lognormal(mean=13.0, sigma=0.45, size=(n_days, n_assets))
    # Inject a few controlled exact ties on volume & returns to exercise tie-breaking
    volume[25, 1] = volume[25, 0]
    volume[60, 4] = volume[60, 3]
    close[40, 2] = close[39, 2]
    open_px[40, 2] = close[40, 2]
    high[40, 2] = max(high[40, 2], close[40, 2] * 1.005)
    low[40, 2] = min(low[40, 2], close[40, 2] * 0.995)
    vwap[40, 2] = close[40, 2]

    amount = vwap * volume
    prev_close = np.empty_like(close)
    prev_close[0] = base_px
    prev_close[1:] = close[:-1]

    shares_out = rng.uniform(5e7, 8e8, size=n_assets)
    cap = close * shares_out[None, :]
    industry_codes = np.array([(j % 4) + 1 for j in range(n_assets)], dtype=np.float64)
    industry = np.broadcast_to(industry_codes[None, :], (n_days, n_assets)).copy()

    # Write synthetic stock primary table and separate synthetic benchmark index table
    stock_rows = []
    for t, ds in enumerate(date_strs):
        for j, sym in enumerate(symbols):
            stock_rows.append(
                {
                    "trade_date": ds,
                    "ts_code": sym,
                    "open": float(open_px[t, j]),
                    "high": float(high[t, j]),
                    "low": float(low[t, j]),
                    "close": float(close[t, j]),
                    "prev_close": float(prev_close[t, j]),
                    "volume": float(volume[t, j]),
                    "amount": float(amount[t, j]),
                    "vwap": float(vwap[t, j]),
                    "cap": float(cap[t, j]),
                    "industry": float(industry[t, j]),
                }
            )
    stock_path = tmp_dir / "synth_stocks.parquet"
    pd.DataFrame(stock_rows).to_parquet(stock_path, index=False)

    bench_rows = [
        {
            "trade_date": ds,
            "benchmark_open": float(bench_open[t]),
            "benchmark_close": float(bench_close[t]),
        }
        for t, ds in enumerate(date_strs)
    ]
    bench_path = tmp_dir / "synth_benchmark.parquet"
    pd.DataFrame(bench_rows).to_parquet(bench_path, index=False)

    spec = al.DataSpec(
        primary=al.TableSource(stock_path),
        joins=[
            al.DateAsofJoin(
                al.TableSource(bench_path, key="", date_col="trade_date"),
                event_date="trade_date",
                fields=["benchmark_open", "benchmark_close"],
                date_offset_days=0,
            )
        ],
    )

    fields = {
        "open": open_px,
        "high": high,
        "low": low,
        "close": close,
        "prev_close": prev_close,
        "volume": volume,
        "amount": amount,
        "vwap": vwap,
        "cap": cap,
        "industry": industry,
        "benchmark_open": np.broadcast_to(bench_open[:, None], (n_days, n_assets)).copy(),
        "benchmark_close": np.broadcast_to(bench_close[:, None], (n_days, n_assets)).copy(),
    }

    return {
        "spec": spec,
        "dates": date_strs,
        "symbols": symbols,
        "fields": fields,
    }


def _assert_family_parity(
    lab: al.AlfarsLab,
    catalog: dict[str, str],
    symbols: list[str],
    fields: dict[str, np.ndarray],
    *,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> tuple[float, str]:
    """Evaluate an entire factor catalog in `alfars` vs independent Python oracle."""
    raw = lab.factor.eval_many_raw(catalog)
    assert raw["failed"] == 0, f"alfars eval_many_raw failures: {raw['failures']}"
    actual_codes = list(raw["codes"])

    max_abs_err = 0.0
    worst_name = ""

    for name, expr in catalog.items():
        got = _align_cols(raw["values"][name], actual_codes, symbols)
        exp = zoo_oracle.evaluate_expr(expr, fields)
        assert got.shape == exp.shape, f"{name}: shape {got.shape} != {exp.shape}"

        got_fin = np.isfinite(got)
        exp_fin = np.isfinite(exp)
        assert np.any(got_fin), f"{name}: zero finite observations produced"
        assert np.array_equal(got_fin, exp_fin), (
            f"{name}: finite-mask mismatch "
            f"(got_fin={int(got_fin.sum())}, exp_fin={int(exp_fin.sum())}, "
            f"diff_cells={int(np.sum(got_fin != exp_fin))})"
        )

        g_vals = got[got_fin]
        e_vals = exp[exp_fin]
        abs_diff = np.abs(g_vals - e_vals)
        cur_max = float(np.max(abs_diff))
        if cur_max > max_abs_err:
            max_abs_err = cur_max
            worst_name = name

        np.testing.assert_allclose(
            g_vals,
            e_vals,
            rtol=rtol,
            atol=atol,
            err_msg=f"Numerical parity failure on {name} (max_abs_err={cur_max:.3e})",
        )

    return max_abs_err, worst_name


def test_rust_python_catalog_sync_and_oracle_isolation() -> None:
    """Enforce exact 1:1 Rust<->Python catalog string sync (`158 + 101 + 191 = 450`)
    and verify `alpha_zoo_oracle.py` has strictly zero `alfars` imports."""
    rs_158 = dict(_parse_rust_const_pairs(_CATALOG_DIR / "alpha158.rs", "ALPHA158_EXPRESSIONS"))
    rs_101_pv = dict(
        _parse_rust_const_pairs(
            _CATALOG_DIR / "alpha101.rs", "ALPHA101_PRICE_VOLUME_EXPRESSIONS"
        )
    )
    rs_101_ind = dict(
        _parse_rust_const_pairs(_CATALOG_DIR / "alpha101.rs", "ALPHA101_INDUSTRY_EXPRESSIONS")
    )
    rs_191_pv = dict(
        _parse_rust_const_pairs(
            _CATALOG_DIR / "alpha191.rs", "ALPHA191_PRICE_VOLUME_EXPRESSIONS"
        )
    )
    rs_191_bm = dict(
        _parse_rust_const_pairs(_CATALOG_DIR / "alpha191.rs", "ALPHA191_BENCHMARK_EXPRESSIONS")
    )

    assert len(rs_158) == 158
    assert len(rs_101_pv) == 82
    assert len(rs_101_ind) == 19
    assert len(rs_101_pv) + len(rs_101_ind) == 101
    assert len(rs_191_pv) == 186
    assert len(rs_191_bm) == 5
    assert len(rs_191_pv) + len(rs_191_bm) == 191

    assert az.ALPHA158 == rs_158
    assert az.ALPHA101_PRICE_VOLUME == rs_101_pv
    assert az.ALPHA101_INDUSTRY == rs_101_ind
    assert az.ALPHA101 == dict(sorted({**rs_101_pv, **rs_101_ind}.items()))
    assert az.ALPHA191_PRICE_VOLUME == rs_191_pv
    assert az.ALPHA191_BENCHMARK == rs_191_bm
    assert az.ALPHA191 == dict(sorted({**rs_191_pv, **rs_191_bm}.items()))

    assert az.get_catalog("alpha158") == az.ALPHA158
    assert az.get_catalog("alpha101") == az.ALPHA101
    assert az.get_catalog("alpha101_pv") == az.ALPHA101_PRICE_VOLUME
    assert az.get_catalog("alpha101_industry") == az.ALPHA101_INDUSTRY
    assert az.get_catalog("alpha191") == az.ALPHA191
    assert az.get_catalog("alpha191_pv") == az.ALPHA191_PRICE_VOLUME
    assert az.get_catalog("alpha191_benchmark") == az.ALPHA191_BENCHMARK
    assert len(az.get_catalog("all")) == 450
    with pytest.raises(ValueError, match="Unknown alpha_zoo catalog family"):
        az.get_catalog("nonexistent_family")

    # AST-verify zero `alfars` imports in independent Python oracle
    tree = ast.parse(_ORACLE_PATH.read_text(encoding="utf-8"), filename=str(_ORACLE_PATH))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("alfars"), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("alfars"), f"Forbidden from-import: {mod}"


def test_ts_decay_exp_and_univariate_min_samples_parity(tmp_path: Path) -> None:
    """Verify `ts_decay_exp`, `ts_rsquare(..., min_samples)`, and `ts_resi(..., min_samples)`
    with NaN gaps against independent NumPy oracle to tight floating-point parity."""
    rng = np.random.default_rng(20261214)
    n_days, n_assets = 35, 6
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    symbols = [f"{600100 + i:06d}.SH" for i in range(n_assets)]

    close = 20.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=(n_days, n_assets)), axis=0))
    vwap = close * (1.0 + rng.normal(0.0, 0.005, size=(n_days, n_assets)))
    # Inject deterministic NaN gaps
    close[4, 0] = np.nan
    close[5, 0] = np.nan
    close[12, 2] = np.nan
    vwap[6, 1] = np.nan

    rows = []
    for t, ds in enumerate(date_strs):
        for j, sym in enumerate(symbols):
            rows.append(
                {
                    "trade_date": ds,
                    "ts_code": sym,
                    "close": float(close[t, j]),
                    "vwap": float(vwap[t, j]),
                }
            )
    pq_path = tmp_path / "decay_exp_synth.parquet"
    pd.DataFrame(rows).to_parquet(pq_path, index=False)

    exprs = {
        "wma_09": "ts_decay_exp(close, 10, 0.9)",
        "wma_09_mp5": "ts_decay_exp(close, 10, 0.9, 5)",
        "wma_10": "ts_decay_exp(close, 10, 1.0)",
        "mean_10": "ts_mean(close, 10)",
        "rsqr_uni_mp5": "ts_rsquare(close, 10, 5)",
        "resi_uni_mp5": "ts_resi(close, 10, 5)",
        "rsqr_biv_mp5": "ts_rsquare(close, vwap, 10, 5)",
    }

    with al.AlfarsLab.from_data_spec(
        al.DataSpec(primary=al.TableSource(pq_path)),
        cutoff=date_strs[-1],
        data_range=(date_strs[0], date_strs[-1]),
    ) as lab:
        _assert_family_parity(
            lab,
            exprs,
            symbols,
            {"close": close, "vwap": vwap},
            rtol=1e-11,
            atol=1e-11,
        )
        raw = lab.factor.eval_many_raw(exprs)
        # Boundary check: decay=1.0 equals ts_mean
        np.testing.assert_allclose(
            raw["values"]["wma_10"], raw["values"]["mean_10"], rtol=1e-12, atol=1e-12, equal_nan=True
        )


def test_alpha158_full_158_parity(synthetic_zoo_fixture) -> None:
    """Full 158/158 Microsoft Qlib Alpha158 numerical & NaN-mask parity vs independent oracle."""
    dates = synthetic_zoo_fixture["dates"]
    with al.AlfarsLab.from_data_spec(
        synthetic_zoo_fixture["spec"],
        cutoff=dates[-1],
        data_range=(dates[0], dates[-1]),
    ) as lab:
        _assert_family_parity(
            lab,
            az.ALPHA158,
            synthetic_zoo_fixture["symbols"],
            synthetic_zoo_fixture["fields"],
            rtol=1e-11,
            atol=1e-11,
        )


def test_alpha101_full_101_parity(synthetic_zoo_fixture) -> None:
    """Full 101/101 WorldQuant Alpha101 (82 PV + 19 Industry/Cap) parity vs independent oracle."""
    dates = synthetic_zoo_fixture["dates"]
    with al.AlfarsLab.from_data_spec(
        synthetic_zoo_fixture["spec"],
        cutoff=dates[-1],
        data_range=(dates[0], dates[-1]),
    ) as lab:
        _assert_family_parity(
            lab,
            az.ALPHA101,
            synthetic_zoo_fixture["symbols"],
            synthetic_zoo_fixture["fields"],
            rtol=1e-11,
            atol=1e-11,
        )


def test_alpha191_full_191_parity(synthetic_zoo_fixture) -> None:
    """Full 191/191 Guotai Junan Alpha191 (186 PV + 5 Benchmark) parity vs independent oracle."""
    dates = synthetic_zoo_fixture["dates"]
    with al.AlfarsLab.from_data_spec(
        synthetic_zoo_fixture["spec"],
        cutoff=dates[-1],
        data_range=(dates[0], dates[-1]),
    ) as lab:
        _assert_family_parity(
            lab,
            az.ALPHA191,
            synthetic_zoo_fixture["symbols"],
            synthetic_zoo_fixture["fields"],
            rtol=1e-9,
            atol=1e-9,
        )


@pytest.mark.parametrize("blend_method", ["equal_weight", "rank_average"])
def test_end_to_end_alpha_zoo_pipeline_qp_backtest_and_truncation_audit(
    synthetic_zoo_fixture,
    blend_method: str,
) -> None:
    """End-to-end Alpha158 + Alpha101 + Alpha191 -> Blend -> Clarabel QP -> T+1 NAV backtest
    parity against independent Python oracle, plus zero-lookahead `audit_truncation(..., tol=0.0)`."""
    dates = synthetic_zoo_fixture["dates"]
    symbols = synthetic_zoo_fixture["symbols"]
    fields = synthetic_zoo_fixture["fields"]

    # Representative multi-family basket covering KBAR/rolling (Alpha158),
    # industry-neutralized PV (Alpha101), and exponential-decay + benchmark (Alpha191)
    selected_factors = {
        "a158_kmid": az.ALPHA158["KMID"],
        "a158_roc10": az.ALPHA158["ROC10"],
        "a101_006": az.ALPHA101["alpha006"],
        "a101_048_ind": az.ALPHA101["alpha048"],
        "a191_027_wma": az.ALPHA191["alpha191_027"],
        "a191_030_bm": az.ALPHA191["alpha191_030"],
    }

    buy_fee, sell_fee = 0.0005, 0.0015
    buy_slip, sell_slip = 0.001, 0.001
    max_weight = 0.20
    rebalance_every = 5
    turnover_l1 = 0.002
    reg_l2 = 1e-2

    pipe = al.Pipeline(
        factors=selected_factors,
        blend=al.BlendSpec(method=blend_method, missing_policy="renormalize"),
        optimizer=al.BookSpec(
            solver="qp",
            mode="long_only",
            alpha_transform="zscore",
            max_weight=max_weight,
            rebalance_every=rebalance_every,
            turnover_l1=turnover_l1,
            regularization_l2=reg_l2,
            solver_tol=1e-10,
        ),
        execution=al.ExecutionSpec(
            tier="t1",
            sizing="booksize",
            execution="vwap",
            buy_fee=buy_fee,
            sell_fee=sell_fee,
            buy_slippage=buy_slip,
            sell_slippage=sell_slip,
            booksize=1.0,
            tradable=False,
        ),
    )

    with al.AlfarsLab.from_data_spec(
        synthetic_zoo_fixture["spec"],
        cutoff=dates[-1],
        data_range=(dates[0], dates[-1]),
    ) as lab:
        run = lab.run_pipeline(pipe)
        assert run.opt is not None
        assert run.backtest is not None

        # 1. Lagged factor parity (strictly lag_sessions == 1)
        lagged_oracle_factors: dict[str, np.ndarray] = {}
        for fname, expr in selected_factors.items():
            f_obj = run.factors[fname]
            assert f_obj.lag_sessions == 1
            got_f = _align_cols(f_obj.values, list(f_obj.symbols), symbols)
            raw_ora = zoo_oracle.evaluate_expr(expr, fields)
            lag_ora = np.full_like(raw_ora, np.nan)
            lag_ora[1:] = raw_ora[:-1]
            lagged_oracle_factors[fname] = lag_ora
            np.testing.assert_allclose(got_f, lag_ora, rtol=1e-10, atol=1e-10, equal_nan=True)

        # 2. Composite blend parity (`equal_weight` / `rank_average`)
        got_sig = _align_cols(run.signal.values, list(run.signal.symbols), symbols)
        exp_sig = zoo_oracle.equal_weight_composite(
            lagged_oracle_factors,
            method=blend_method,  # type: ignore[arg-type]
            missing_policy="renormalize",
        )
        np.testing.assert_allclose(got_sig, exp_sig, rtol=1e-11, atol=1e-11, equal_nan=True)

        # 3. Clarabel QP weight trajectory parity (including off-cadence causal weight drift)
        got_w = _align_cols(run.opt.values, list(run.opt.symbols), symbols)
        exp_w, _backend = zoo_oracle.solve_qp_weights_oracle(
            exp_sig,
            mode="long_only",
            max_weight=max_weight,
            rebalance_every=rebalance_every,
            turnover_l1=turnover_l1,
            regularization_l2=reg_l2,
            alpha_transform="zscore",
            close_prices=fields["close"],
            solver_tol=1e-10,
        )
        np.testing.assert_allclose(got_w, exp_w, rtol=1e-6, atol=1e-6)

        # 4. T+1 compounding NAV backtest parity
        exp_bt = zoo_oracle.t1_nav_backtest_oracle(
            exp_w,
            fields["vwap"],
            fields["close"],
            buy_fee=buy_fee,
            sell_fee=sell_fee,
            buy_slippage=buy_slip,
            sell_slippage=sell_slip,
            capital=1.0,
            nav_mode="compound",
        )
        got_ret = np.asarray(run.backtest["returns"], dtype=np.float64)
        got_nav = np.asarray(run.backtest["nav"], dtype=np.float64)
        got_to = np.asarray(run.backtest["turnover"], dtype=np.float64)
        np.testing.assert_allclose(got_ret, exp_bt["returns"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(got_nav, exp_bt["nav"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(got_to, exp_bt["turnover"], rtol=1e-6, atol=1e-6)

        # 5. Zero-lookahead PIT physical truncation certification (`tol=0.0`)
        audit = lab.audit_truncation(pipe, trunc_dates=[dates[50], dates[80]], tol=0.0)
        assert audit.passed, audit.per_date
        assert audit.max_abs_diff == 0.0


def test_alpha_zoo_mid_period_ipo_truncation_audit_zero_leakage(tmp_path: Path) -> None:
    """Offline synthetic mid-period IPO regression test across ALL Alpha101 + Alpha158 + Alpha191.

    Verifies that a mid-period IPO stock (absent / all-NaN before `trunc_date`, trading after
    `trunc_date`) cannot leak future universe cardinality into pre-IPO cross-sectional ranks
    (`alpha062` via 3-valued `lt3`) or rolling decay windows (`alpha092` via `lt3`), certifying
    `audit_truncation(..., tol=0.0)` with `max_abs_diff == 0.0` across the entire 450-factor zoo.
    """
    rng = np.random.default_rng(20261215)
    n_days, n_assets = 85, 10
    trunc_idx = 45
    late_ipo_idx = 60  # Strictly after `trunc_idx`: absent from truncated panel, NaN-padded in full
    early_ipo_idx = 20  # Starts before `trunc_idx`: exercises pre-IPO NaN -> live transition

    dates = pd.bdate_range("2024-01-02", periods=n_days)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    symbols = [f"{600200 + i:06d}.SH" for i in range(n_assets)]

    bench_rets = rng.normal(0.0003, 0.010, size=n_days)
    bench_close = 3400.0 * np.exp(np.cumsum(bench_rets))
    bench_open = bench_close * np.exp(rng.normal(0.0, 0.004, size=n_days))

    betas = rng.uniform(0.7, 1.3, size=n_assets)
    stock_rets = bench_rets[:, None] * betas[None, :] + rng.normal(
        0.0002, 0.018, size=(n_days, n_assets)
    )
    base_px = rng.uniform(15.0, 75.0, size=n_assets)
    close = base_px[None, :] * np.exp(np.cumsum(stock_rets, axis=0))
    open_px = close * np.exp(rng.normal(0.0, 0.006, size=(n_days, n_assets)))
    high = np.maximum(open_px, close) * (1.0 + rng.uniform(0.002, 0.02, size=(n_days, n_assets)))
    low = np.minimum(open_px, close) * (1.0 - rng.uniform(0.002, 0.02, size=(n_days, n_assets)))
    vwap = low + rng.uniform(0.25, 0.75, size=(n_days, n_assets)) * (high - low)
    volume = rng.lognormal(mean=13.0, sigma=0.4, size=(n_days, n_assets))
    amount = vwap * volume
    prev_close = np.empty_like(close)
    prev_close[0] = base_px
    prev_close[1:] = close[:-1]
    cap = close * rng.uniform(5e7, 5e8, size=n_assets)[None, :]
    industry = np.broadcast_to(
        np.array([(j % 3) + 1 for j in range(n_assets)], dtype=np.float64)[None, :],
        (n_days, n_assets),
    ).copy()

    # Build primary table omitting pre-IPO rows for early_ipo (col 8) and late_ipo (col 9)
    present = np.ones((n_days, n_assets), dtype=bool)
    present[:early_ipo_idx, n_assets - 2] = False
    present[:late_ipo_idx, n_assets - 1] = False

    stock_rows = []
    for t, ds in enumerate(date_strs):
        for j, sym in enumerate(symbols):
            if not present[t, j]:
                continue
            stock_rows.append(
                {
                    "trade_date": ds,
                    "ts_code": sym,
                    "open": float(open_px[t, j]),
                    "high": float(high[t, j]),
                    "low": float(low[t, j]),
                    "close": float(close[t, j]),
                    "prev_close": float(prev_close[t, j]),
                    "volume": float(volume[t, j]),
                    "amount": float(amount[t, j]),
                    "vwap": float(vwap[t, j]),
                    "cap": float(cap[t, j]),
                    "industry": float(industry[t, j]),
                }
            )
    stock_path = tmp_path / "ipo_synth_stocks.parquet"
    pd.DataFrame(stock_rows).to_parquet(stock_path, index=False)

    bench_path = tmp_path / "ipo_synth_bench.parquet"
    pd.DataFrame(
        {
            "trade_date": date_strs,
            "benchmark_open": bench_open,
            "benchmark_close": bench_close,
        }
    ).to_parquet(bench_path, index=False)

    spec = al.DataSpec(
        primary=al.TableSource(stock_path),
        joins=[
            al.DateAsofJoin(
                al.TableSource(bench_path, key="", date_col="trade_date"),
                event_date="trade_date",
                fields=["benchmark_open", "benchmark_close"],
                date_offset_days=0,
            )
        ],
    )

    # Deduplicate all 450 catalog expressions (Alpha158 + Alpha101 + Alpha191 -> 420 unique)
    all_catalog = az.get_catalog("all")
    seen_exprs: set[str] = set()
    unique_zoo: dict[str, str] = {}
    for name, expr in all_catalog.items():
        if expr not in seen_exprs:
            seen_exprs.add(expr)
            unique_zoo[name] = expr
    assert "alpha062" in unique_zoo and "alpha092" in unique_zoo

    pipe_all = al.Pipeline(
        name="ipo_pit_all_zoo",
        factors=unique_zoo,
        blend=al.BlendSpec(method="rank_average", missing_policy="renormalize"),
    )
    pipe_062_092 = al.Pipeline(
        name="ipo_pit_062_092",
        factors={"alpha062": az.ALPHA101["alpha062"], "alpha092": az.ALPHA101["alpha092"]},
        blend=al.BlendSpec(method="equal_weight", missing_policy="renormalize"),
    )

    with al.AlfarsLab.from_data_spec(
        spec,
        cutoff=date_strs[-1],
        data_range=(date_strs[0], date_strs[-1]),
    ) as lab:
        # 1. Exact zero-leakage truncation audit on alpha062/alpha092 and on ALL 450 factors
        audit_pair = lab.audit_truncation(pipe_062_092, trunc_dates=[date_strs[trunc_idx]], tol=0.0)
        assert audit_pair.passed, audit_pair.per_date
        assert audit_pair.max_abs_diff == 0.0

        audit_all = lab.audit_truncation(pipe_all, trunc_dates=[date_strs[trunc_idx]], tol=0.0)
        assert audit_all.passed, audit_all.per_date
        assert audit_all.max_abs_diff == 0.0

        # 2. Verify `lt3` parity on `alpha062` & `alpha092` against independent oracle with pre-IPO NaNs
        masked_fields = {
            "open": np.where(present, open_px, np.nan),
            "high": np.where(present, high, np.nan),
            "low": np.where(present, low, np.nan),
            "close": np.where(present, close, np.nan),
            "volume": np.where(present, volume, np.nan),
            "vwap": np.where(present, vwap, np.nan),
        }
        raw = lab.factor.eval_many_raw(
            {"alpha062": az.ALPHA101["alpha062"], "alpha092": az.ALPHA101["alpha092"]}
        )
        assert raw["failed"] == 0
        actual_codes = list(raw["codes"])
        for fname in ("alpha062", "alpha092"):
            got = _align_cols(raw["values"][fname], actual_codes, symbols)
            exp_raw = zoo_oracle.evaluate_expr(az.ALPHA101[fname], masked_fields)
            exp = np.where(present, exp_raw, np.nan)
            assert np.array_equal(np.isfinite(got), np.isfinite(exp)), f"{fname} mask mismatch"
            fin = np.isfinite(got)
            np.testing.assert_allclose(got[fin], exp[fin], rtol=1e-11, atol=1e-11)
