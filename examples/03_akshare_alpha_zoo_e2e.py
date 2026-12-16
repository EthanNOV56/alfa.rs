"""Example 03: Live AkShare & Full Open-Source Alpha Zoo End-to-End Pipeline.

Demonstrates the complete PIT-safe quantitative workflow in `alfa.rs`:
  1. Data loading:
     - Live mode (default when `.data/akshare` exists): loads the pure-Rust AkShare
       Hive lake via `AkShareLake(".data/akshare").data_spec("stock", benchmark_index="000300.SH",
       benchmark_lag=0)` and cross-checks bit-for-bit parity against
       `AlfarsLab.from_config(".data/akshare/config.toml")` on all core OHLCV/adj/vwap fields.
     - Offline synthetic mode (`--synthetic`): generates a deterministic synthetic multi-asset
       OHLCV + benchmark + industry + market-cap fixture in a temporary directory.
  2. Full Open-Source Alpha Zoo evaluation (`alfars.alpha_zoo`):
     - All 431 price-volume + benchmark factors (158 Alpha158 + 82 Alpha101 PV + 191 Alpha191)
       on live AkShare data, or all 450 factors (+ 19 Alpha101 industry/cap) in synthetic mode.
  3. Optional full numerical parity verification (`--verify-oracle`) against the independent
     zero-`alfars` reference oracle (`py-alfars/tests/oracles/alpha_zoo_oracle.py`) covering:
     - Every evaluated factor (all 431 live / 450 synthetic),
     - Equal-weight & rank-average composite signals,
     - Clarabel QP weight trajectories (with causal off-cadence drift),
     - Tier-1 (`tier="t1"`) matrix NAV backtest parity.
  4. End-to-end allocation & realistic suspension-safe Tier-2 (`tier="t2"`, compounding NAV) backtest for BOTH:
     - Equal-weight composite -> Clarabel QP -> NAV Backtest
     - Rank-average composite -> Clarabel QP -> NAV Backtest
  5. Mechanical PIT causality certification via `lab.audit_truncation(..., tol=0.0)`.

Usage:
    uv run --project py-alfars --no-sync python examples/03_akshare_alpha_zoo_e2e.py
    uv run --project py-alfars --no-sync python examples/03_akshare_alpha_zoo_e2e.py --verify-oracle
    uv run --project py-alfars --no-sync python examples/03_akshare_alpha_zoo_e2e.py --synthetic --verify-oracle
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import alfars as al
from alfars import alpha_zoo as az
from alfars.akshare import AkShareLake

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_LAKE = _REPO_ROOT / ".data" / "akshare"
_CORE_PARITY_FIELDS = [
    "open",
    "high",
    "low",
    "close",
    "prev_close",
    "volume",
    "amount",
    "adj_factor",
    "turnover_rate",
    "vwap",
]

# Worker globals for ProcessPoolExecutor oracle parity checks
_ORACLE_FIELDS: dict[str, np.ndarray] | None = None
_ORACLE_PRESENT: np.ndarray | None = None


def _import_alpha_zoo_oracle() -> Any:
    py_root = str(_REPO_ROOT / "py-alfars")
    if py_root not in sys.path:
        sys.path.insert(0, py_root)
    from tests.oracles import alpha_zoo_oracle as zoo_oracle

    return zoo_oracle


def _init_oracle_worker(fields: dict[str, np.ndarray], present: np.ndarray) -> None:
    global _ORACLE_FIELDS, _ORACLE_PRESENT
    _ORACLE_FIELDS = fields
    _ORACLE_PRESENT = present


def _verify_single_factor_worker(
    task: tuple[str, str, np.ndarray],
) -> tuple[str, int, int, int, float, float, bool]:
    name, expr, got = task
    assert _ORACLE_FIELDS is not None and _ORACLE_PRESENT is not None
    zoo_oracle = _import_alpha_zoo_oracle()
    exp_raw = zoo_oracle.evaluate_expr(expr, _ORACLE_FIELDS)
    # Match `alfars-lab` primary_present masking on suspended / missing bars
    exp = np.where(_ORACLE_PRESENT, exp_raw, np.nan)
    g_fin = np.isfinite(got)
    e_fin = np.isfinite(exp)
    mask_diff = int(np.sum(g_fin != e_fin))
    both = g_fin & e_fin
    if not np.any(both):
        return (name, mask_diff, int(g_fin.sum()), int(e_fin.sum()), float("inf"), float("inf"), False)
    g_vals = got[both]
    e_vals = exp[both]
    abs_diff = np.abs(g_vals - e_vals)
    # Relative error evaluated against `max(|e|, 1.0)` avoids dividing by 0 near exact cancellations
    rel_diff = abs_diff / np.maximum(np.abs(e_vals), 1.0)
    ok = bool(np.allclose(g_vals, e_vals, rtol=1e-6, atol=1e-6))
    return (
        name,
        mask_diff,
        int(g_fin.sum()),
        int(e_fin.sum()),
        float(np.max(abs_diff)),
        float(np.max(rel_diff)),
        ok,
    )


def _align_cols(values: np.ndarray, actual_codes: list[str], target_codes: list[str]) -> np.ndarray:
    idx = [actual_codes.index(c) for c in target_codes]
    return np.asarray(values, dtype=np.float64)[:, idx]


def _deduplicate_catalog(catalog: dict[str, str]) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Deduplicate identical canonical expressions across Alpha158/101/191 for Pipeline blending."""
    seen: dict[str, str] = {}
    unique: dict[str, str] = {}
    dups: list[tuple[str, str]] = []
    for name, expr in catalog.items():
        if expr in seen:
            dups.append((name, seen[expr]))
        else:
            seen[expr] = name
            unique[name] = expr
    return unique, dups


def _build_synthetic_panel(
    tmp_dir: Path,
    *,
    n_days: int = 160,
    n_assets: int = 30,
) -> dict[str, Any]:
    """Build an offline deterministic synthetic OHLCV + benchmark + industry + cap fixture."""
    rng = np.random.default_rng(20261213)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    symbols = [f"{600000 + i:06d}.SH" for i in range(n_assets)]

    bench_rets = rng.normal(0.0003, 0.011, size=n_days)
    bench_close = 3500.0 * np.exp(np.cumsum(bench_rets))
    bench_open = bench_close * np.exp(rng.normal(0.0, 0.004, size=n_days))

    betas = rng.uniform(0.65, 1.35, size=n_assets)
    idio = rng.normal(0.0002, 0.018, size=(n_days, n_assets))
    stock_rets = bench_rets[:, None] * betas[None, :] + idio

    base_px = rng.uniform(10.0, 90.0, size=n_assets)
    close = base_px[None, :] * np.exp(np.cumsum(stock_rets, axis=0))
    open_px = close * np.exp(rng.normal(0.0, 0.007, size=(n_days, n_assets)))
    body_hi = np.maximum(open_px, close)
    body_lo = np.minimum(open_px, close)
    high = body_hi * (1.0 + rng.uniform(0.002, 0.022, size=(n_days, n_assets)))
    low = body_lo * (1.0 - rng.uniform(0.002, 0.022, size=(n_days, n_assets)))
    vwap = low + rng.uniform(0.25, 0.75, size=(n_days, n_assets)) * (high - low)
    volume = rng.lognormal(mean=13.5, sigma=0.45, size=(n_days, n_assets))
    amount = vwap * volume
    prev_close = np.empty_like(close)
    prev_close[0] = base_px
    prev_close[1:] = close[:-1]

    shares_out = rng.uniform(5e7, 9e8, size=n_assets)
    cap = close * shares_out[None, :]
    industry_codes = np.array([(j % 6) + 1 for j in range(n_assets)], dtype=np.float64)
    industry = np.broadcast_to(industry_codes[None, :], (n_days, n_assets)).copy()

    date_col = np.repeat(date_strs, n_assets)
    sym_col = np.tile(symbols, n_days)
    stock_df = pd.DataFrame(
        {
            "trade_date": date_col,
            "ts_code": sym_col,
            "open": open_px.ravel(),
            "high": high.ravel(),
            "low": low.ravel(),
            "close": close.ravel(),
            "prev_close": prev_close.ravel(),
            "volume": volume.ravel(),
            "amount": amount.ravel(),
            "vwap": vwap.ravel(),
            "cap": cap.ravel(),
            "industry": industry.ravel(),
        }
    )
    stock_path = tmp_dir / "synthetic_stocks.parquet"
    stock_df.to_parquet(stock_path, index=False)

    bench_df = pd.DataFrame(
        {
            "trade_date": date_strs,
            "benchmark_open": bench_open,
            "benchmark_close": bench_close,
        }
    )
    bench_path = tmp_dir / "synthetic_benchmark.parquet"
    bench_df.to_parquet(bench_path, index=False)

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
    return {
        "spec": spec,
        "start_date": date_strs[0],
        "end_date": date_strs[-1],
        "dates": date_strs,
        "symbols": symbols,
        "has_industry": True,
    }


def _verify_live_config_parity(
    lab_spec: al.AlfarsLab,
    config_path: Path,
    start_date: str,
    end_date: str,
) -> None:
    """Cross-check `AkShareLake.data_spec` vs `AlfarsLab.from_config` bit-for-bit on core fields."""
    with al.AlfarsLab.from_config(config_path) as lab_cfg:
        lab_cfg.set_cutoff(end_date)
        lab_cfg.set_data_range(start_date, end_date)
        for adjusted in (False, True):
            p_spec = lab_spec.data.panel(fields=_CORE_PARITY_FIELDS, adjusted=adjusted)
            codes_sorted = list(p_spec["codes"])
            p_cfg = lab_cfg.data.panel(
                codes=codes_sorted,
                fields=_CORE_PARITY_FIELDS,
                adjusted=adjusted,
            )
            assert list(p_spec["dates"]) == list(p_cfg["dates"]), "Config/DataSpec dates mismatch"
            idx_cfg = [list(p_cfg["codes"]).index(c) for c in codes_sorted]
            max_diff = 0.0
            for field in _CORE_PARITY_FIELDS:
                a = np.asarray(p_spec[field], dtype=np.float64)
                b = np.asarray(p_cfg[field], dtype=np.float64)[:, idx_cfg]
                assert np.array_equal(np.isnan(a), np.isnan(b)), (
                    f"{field} NaN-mask mismatch (adjusted={adjusted})"
                )
                fin = np.isfinite(a)
                if np.any(fin):
                    max_diff = max(max_diff, float(np.max(np.abs(a[fin] - b[fin]))))
            assert max_diff == 0.0, f"Expected 0.0 diff, got {max_diff:.3e} (adjusted={adjusted})"
            print(
                f"  from_data_spec vs from_config (adjusted={adjusted!s:<5s}): "
                f"PASS (10 core fields, max_diff={max_diff:.1e})"
            )


def _extract_oracle_fields(
    lab: al.AlfarsLab,
    *,
    has_industry: bool,
    has_adj_factor: bool,
) -> tuple[list[str], list[str], dict[str, np.ndarray], np.ndarray]:
    """Extract raw panel inputs and construct causal backward-adjusted fields for oracle checks."""
    req_fields = [
        "open",
        "high",
        "low",
        "close",
        "prev_close",
        "volume",
        "amount",
        "vwap",
        "benchmark_open",
        "benchmark_close",
    ]
    if has_adj_factor:
        req_fields.append("adj_factor")
    if has_industry:
        req_fields.extend(["industry", "cap"])

    p_raw = lab.data.panel(fields=req_fields, adjusted=False)
    dates = list(p_raw["dates"])
    codes = list(p_raw["codes"])
    c_raw = np.asarray(p_raw["close"], dtype=np.float64)
    present = np.isfinite(c_raw)
    af = (
        np.asarray(p_raw["adj_factor"], dtype=np.float64)
        if has_adj_factor
        else np.ones_like(c_raw)
    )
    ora_fields: dict[str, np.ndarray] = {
        "open": np.asarray(p_raw["open"], dtype=np.float64) * af,
        "high": np.asarray(p_raw["high"], dtype=np.float64) * af,
        "low": np.asarray(p_raw["low"], dtype=np.float64) * af,
        "close": c_raw * af,
        "prev_close": np.asarray(p_raw["prev_close"], dtype=np.float64) * af,
        "vwap": np.asarray(p_raw["vwap"], dtype=np.float64) * af,
        "volume": np.asarray(p_raw["volume"], dtype=np.float64) / af,
        "amount": np.asarray(p_raw["amount"], dtype=np.float64),
        "benchmark_open": np.asarray(p_raw["benchmark_open"], dtype=np.float64),
        "benchmark_close": np.asarray(p_raw["benchmark_close"], dtype=np.float64),
    }
    if has_industry:
        ora_fields["industry"] = np.asarray(p_raw["industry"], dtype=np.float64)
        ora_fields["cap"] = np.asarray(p_raw["cap"], dtype=np.float64)
    return dates, codes, ora_fields, present


def _verify_all_factors_against_oracle(
    catalog: dict[str, str],
    raw_eval: dict[str, Any],
    codes: list[str],
    ora_fields: dict[str, np.ndarray],
    present: np.ndarray,
    *,
    workers: int,
) -> None:
    """Verify every evaluated factor against independent zero-`alfars` `alpha_zoo_oracle`."""
    e_codes = list(raw_eval["codes"])
    col_idx = [e_codes.index(c) for c in codes]
    tasks = [
        (name, expr, np.asarray(raw_eval["values"][name], dtype=np.float64)[:, col_idx])
        for name, expr in catalog.items()
    ]

    t0 = time.perf_counter()
    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_oracle_worker,
            initargs=(ora_fields, present),
        ) as pool:
            results = list(pool.map(_verify_single_factor_worker, tasks, chunksize=4))
    else:
        _init_oracle_worker(ora_fields, present)
        results = [_verify_single_factor_worker(t) for t in tasks]
    elapsed = time.perf_counter() - t0

    mask_mismatches = [r for r in results if r[1] > 0]
    val_failures = [r for r in results if not r[6]]
    worst_abs = max(results, key=lambda r: r[4])
    worst_rel = max(results, key=lambda r: r[5])

    print(
        f"  Factor Oracle Parity ({len(results)}/{len(catalog)} factors in {elapsed:.1f}s): "
        f"mask_mismatches={len(mask_mismatches)}, value_failures={len(val_failures)}"
    )
    print(
        f"    max_abs_err={worst_abs[4]:.3e} ({worst_abs[0]}) | "
        f"max_rel_err={worst_rel[5]:.3e} ({worst_rel[0]})"
    )
    assert not mask_mismatches, f"NaN-mask mismatches: {mask_mismatches[:5]}"
    assert not val_failures, f"Numerical parity failures: {val_failures[:5]}"


def _verify_t1_nav_oracle(
    spec: al.DataSpec,
    dedup_factors: dict[str, str],
    start_date: str,
    end_date: str,
    *,
    has_adj_factor: bool,
) -> None:
    """Verify end-to-end Tier-1 (`tier="t1"`) NAV backtest parity against `t1_nav_backtest_oracle`."""
    zoo_oracle = _import_alpha_zoo_oracle()
    buy_fee, sell_fee = 0.0005, 0.0015
    buy_slip, sell_slip = 0.001, 0.001

    with al.AlfarsLab.from_data_spec(
        spec,
        cutoff=end_date,
        data_range=(start_date, end_date),
    ) as lab_t1:
        p_fields = ["close", "vwap", *(["adj_factor"] if has_adj_factor else [])]
        p_raw = lab_t1.data.panel(fields=p_fields, adjusted=False)
        codes = list(p_raw["codes"])
        n_days = len(p_raw["dates"])
        af = (
            np.asarray(p_raw["adj_factor"], dtype=np.float64)
            if has_adj_factor
            else np.ones((n_days, len(codes)), dtype=np.float64)
        )
        c_adj = np.asarray(p_raw["close"], dtype=np.float64) * af
        v_adj = np.asarray(p_raw["vwap"], dtype=np.float64) * af

        for method, alpha_tf in (("equal_weight", "rank"), ("rank_average", "zscore")):
            pipe = al.Pipeline(
                name=f"t1_parity_{method}",
                factors=dedup_factors,
                blend=al.BlendSpec(method=method, missing_policy="renormalize"),
                optimizer=al.BookSpec(
                    solver="qp",
                    mode="long_only",
                    alpha_transform=alpha_tf,
                    max_weight=0.10,
                    rebalance_every=5,
                    turnover_l1=0.002,
                    regularization_l2=0.05,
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
            run = lab_t1.run_pipeline(pipe)
            assert run.opt is not None and run.backtest is not None
            got_w = _align_cols(run.opt.values, list(run.opt.symbols), codes)
            exp_bt = zoo_oracle.t1_nav_backtest_oracle(
                got_w,
                v_adj,
                c_adj,
                buy_fee=buy_fee,
                sell_fee=sell_fee,
                buy_slippage=buy_slip,
                sell_slippage=sell_slip,
                capital=1.0,
                nav_mode="compound",
            )
            ret_diff = float(np.max(np.abs(np.asarray(run.backtest["returns"]) - exp_bt["returns"])))
            nav_diff = float(np.max(np.abs(np.asarray(run.backtest["nav"]) - exp_bt["nav"])))
            to_diff = float(
                np.max(np.abs(np.asarray(run.backtest["turnover"]) - exp_bt["turnover"]))
            )
            print(
                f"  Tier-1 (t1) NAV Oracle Parity [{method:<12s}] ({n_days}d, {start_date}..{end_date}): "
                f"ret_diff={ret_diff:.3e} | nav_diff={nav_diff:.3e} | to_diff={to_diff:.3e}"
            )
            assert ret_diff < 1e-10 and nav_diff < 1e-10 and to_diff < 1e-10


def _run_workflow(
    *,
    mode_label: str,
    spec: al.DataSpec,
    start_date: str,
    end_date: str,
    has_industry: bool,
    has_adj_factor: bool,
    config_toml: Path | None,
    verify_oracle: bool,
    oracle_workers: int,
) -> None:
    print(f"=== alfa.rs AkShare & Open-Source Alpha Zoo E2E [{mode_label}] ===")
    t_load0 = time.perf_counter()
    with al.AlfarsLab.from_data_spec(
        spec,
        cutoff=end_date,
        data_range=(start_date, end_date),
    ) as lab:
        dates, codes, ora_fields, present = _extract_oracle_fields(
            lab,
            has_industry=has_industry,
            has_adj_factor=has_adj_factor,
        )
        t_load_ms = (time.perf_counter() - t_load0) * 1000.0
        n_days, n_assets = len(dates), len(codes)
        n_missing = int(np.sum(~present))
        print(
            f"Panel   : {n_days} trading days x {n_assets} symbols = {n_days * n_assets:,} cells "
            f"({dates[0]} .. {dates[-1]}) | load={t_load_ms:.1f} ms"
        )
        if n_missing > 0:
            print(f"Data note: {n_missing} suspended/missing primary stock-days detected.")

        if config_toml is not None and config_toml.is_file():
            print("\n--- Step 1: DataSpec vs. from_config Bit-for-Bit Parity ---")
            _verify_live_config_parity(lab, config_toml, start_date, end_date)
        else:
            print("\n--- Step 1: Synthetic Panel Assembly ([SYNTHETIC]) ---")
            print(
                f"  Loaded deterministic synthetic OHLCV + benchmark + industry + cap panel "
                f"({n_days} trading days x {n_assets} symbols; live config parity skipped)."
            )

        # Build target catalog (431 PV+benchmark live, or 450 full synthetic with industry/cap)
        if has_industry:
            catalog = az.get_catalog("all")
        else:
            catalog = {**az.ALPHA158, **az.ALPHA101_PRICE_VOLUME, **az.ALPHA191}

        print(f"\n--- Step 2: Evaluating ALL {len(catalog)} Open-Source Alpha Zoo Factors ---")
        t_eval0 = time.perf_counter()
        raw_eval = lab.factor.eval_many_raw(catalog)
        t_eval_ms = (time.perf_counter() - t_eval0) * 1000.0
        assert raw_eval["failed"] == 0, f"Factor evaluation failures: {raw_eval['failures']}"
        print(
            f"  Evaluated {raw_eval['succeeded']}/{len(catalog)} factors in Rust (`alfars-expr`) "
            f"in {t_eval_ms:.1f} ms (failed={raw_eval['failed']})"
        )

        if verify_oracle:
            _verify_all_factors_against_oracle(
                catalog,
                raw_eval,
                codes,
                ora_fields,
                present,
                workers=oracle_workers,
            )

        dedup_factors, dup_pairs = _deduplicate_catalog(catalog)
        print(
            f"\n--- Step 3: Composite Blend -> Clarabel QP -> NAV Backtest "
            f"({len(dedup_factors)} unique canonical expressions; "
            f"{len(dup_pairs)} exact Alpha101/191 duplicates excluded from blend) ---"
        )

        zoo_oracle = _import_alpha_zoo_oracle() if verify_oracle else None
        trunc_dates = [dates[n_days // 3], dates[(2 * n_days) // 3]]

        # Note: Raw Alpha191/101 includes `alpha191_017`/`alpha084` whose un-normalized power
        # transform can reach ~1e307 on backward-adjusted A-shares; `alpha_transform="rank"`
        # keeps equal-weight QP inputs strictly bounded while `rank_average` ranks every factor
        # cross-sectionally into [-0.5, +0.5] before averaging.
        strategies = [
            ("equal_weight", "rank"),
            ("rank_average", "zscore"),
        ]
        summary_rows: list[str] = []

        for method, alpha_tf in strategies:
            pipe = al.Pipeline(
                name=f"alpha_zoo_{method}",
                factors=dedup_factors,
                blend=al.BlendSpec(method=method, missing_policy="renormalize"),
                optimizer=al.BookSpec(
                    solver="qp",
                    mode="long_only",
                    alpha_transform=alpha_tf,
                    max_weight=0.10,
                    rebalance_every=5,
                    turnover_l1=0.002,
                    regularization_l2=0.05,
                    solver_tol=1e-10,
                ),
                execution=al.ExecutionSpec(
                    tier="t2",
                    sizing="nav",
                    execution="open",
                    fee=0.0005,
                    slippage=0.0002,
                    booksize=1_000_000.0,
                    tradable=True,
                ),
            )
            t_p0 = time.perf_counter()
            run = lab.run_pipeline(pipe)
            t_p_ms = (time.perf_counter() - t_p0) * 1000.0
            assert run.opt is not None and run.backtest is not None
            bt = run.backtest
            s_dict = bt.summary_dict()
            final_nav = float(bt["nav"][-1])
            avg_to = float(s_dict.get("avg_daily_turnover", float("nan")))
            summary_rows.append(
                f"  {method:<14s} | Sharpe={bt.sharpe:+6.3f} | CAGR={bt.cagr:+7.2%} | "
                f"MaxDD={bt.max_drawdown:+7.2%} | Turnover={avg_to:6.4f} | "
                f"FinalNAV={final_nav:12,.2f} | {t_p_ms:6.1f} ms"
            )

            if verify_oracle and zoo_oracle is not None:
                lagged_factors = {
                    fn: _align_cols(run.factors[fn].values, list(run.factors[fn].symbols), codes)
                    for fn in dedup_factors
                }
                exp_sig = zoo_oracle.equal_weight_composite(
                    lagged_factors,
                    method=method,
                    missing_policy="renormalize",
                )
                got_sig = _align_cols(run.signal.values, list(run.signal.symbols), codes)
                sig_mask_diff = int(np.sum(np.isfinite(got_sig) != np.isfinite(exp_sig)))
                fin_s = np.isfinite(got_sig) & np.isfinite(exp_sig)
                sig_rel = float(
                    np.max(
                        np.abs(got_sig[fin_s] - exp_sig[fin_s])
                        / np.maximum(np.abs(exp_sig[fin_s]), 1.0)
                    )
                )
                assert sig_mask_diff == 0 and sig_rel < 1e-11, (
                    f"{method} composite mismatch: mask={sig_mask_diff}, rel={sig_rel:.3e}"
                )

                got_w = _align_cols(run.opt.values, list(run.opt.symbols), codes)
                exp_w, backend = zoo_oracle.solve_qp_weights_oracle(
                    exp_sig,
                    mode="long_only",
                    max_weight=0.10,
                    rebalance_every=5,
                    turnover_l1=0.002,
                    regularization_l2=0.05,
                    alpha_transform=alpha_tf,
                    close_prices=ora_fields["close"],
                    solver_tol=1e-10,
                )
                w_diff = float(np.max(np.abs(got_w - exp_w)))
                assert w_diff < 1e-6, f"{method} QP weight diff={w_diff:.3e}"
                print(
                    f"  Oracle Parity [{method:<12s}] ({backend}): "
                    f"blend_rel={sig_rel:.3e} (mask=0) | qp_w_diff={w_diff:.3e}"
                )

            # Mechanical PIT causality audit (`tol=0.0`)
            t_a0 = time.perf_counter()
            audit = lab.audit_truncation(pipe, trunc_dates=trunc_dates, tol=0.0)
            t_a_ms = (time.perf_counter() - t_a0) * 1000.0
            print(
                f"  PIT Truncation Audit [{method:<12s}] (dates={trunc_dates}, tol=0.0): "
                f"passed={audit.passed}, max_abs_diff={audit.max_abs_diff:.1e} ({t_a_ms:.1f} ms)"
            )
            assert audit.passed and audit.max_abs_diff == 0.0, (
                f"PIT truncation audit failed for {method}: {audit.per_date}"
            )

        print("\n--- Tearsheet Summary (Tier-2 [tier='t2'] Realistic Suspension-Safe Compounding NAV) ---")
        for row in summary_rows:
            print(row)

    # Tier-1 (`tier="t1"`) matrix NAV oracle verification on the maximal suspension-free prefix
    if verify_oracle:
        print("\n--- Step 4: Tier-1 (tier='t1') Matrix NAV Oracle Verification ---")
        if n_missing == 0:
            t1_end = end_date
        else:
            # Stop right before the first real suspension day so frictionless Tier-1 stays finite
            first_susp_t = int(np.argwhere(np.any(~present, axis=1))[0, 0])
            t1_end = dates[first_susp_t - 1]
            print(
                f"  Note: Live market contains {n_missing} suspended stock-days starting at "
                f"{dates[first_susp_t]}; running frictionless Tier-1 (t1) oracle parity on the "
                f"suspension-free live prefix ({dates[0]} .. {t1_end})."
            )
        _verify_t1_nav_oracle(
            spec,
            dedup_factors,
            dates[0],
            t1_end,
            has_adj_factor=has_adj_factor,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end AkShare + Open-Source Alpha Zoo (Alpha158/101/191) demo."
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on an offline deterministic synthetic OHLCV+benchmark+industry+cap panel.",
    )
    parser.add_argument(
        "--lake",
        type=Path,
        default=_DEFAULT_LAKE,
        help="Path to the local `.data/akshare` Hive lake (default: .data/akshare).",
    )
    parser.add_argument(
        "--verify-oracle",
        action="store_true",
        help="Cross-check all factors, blends, Clarabel QP weights, and Tier-1 (t1) NAV against "
        "independent zero-alfars `alpha_zoo_oracle.py`.",
    )
    parser.add_argument(
        "--oracle-workers",
        type=int,
        default=max(1, min(12, os.cpu_count() or 1)),
        help="Parallel worker processes for `--verify-oracle` (default: min(12, cpu_count)).",
    )
    args = parser.parse_args()

    state_file = args.lake / "_akshare_state.json"
    use_synthetic = args.synthetic or not state_file.is_file()
    if not args.synthetic and not state_file.is_file():
        print(
            f"[Notice] AkShare lake not found at {args.lake}; falling back to offline "
            "synthetic fixture."
        )

    if use_synthetic:
        with tempfile.TemporaryDirectory(prefix="alfars_alpha_zoo_demo_") as tmp:
            fixture = _build_synthetic_panel(Path(tmp))
            _run_workflow(
                mode_label="SYNTHETIC",
                spec=fixture["spec"],
                start_date=fixture["start_date"],
                end_date=fixture["end_date"],
                has_industry=True,
                has_adj_factor=False,
                config_toml=None,
                verify_oracle=args.verify_oracle,
                oracle_workers=args.oracle_workers,
            )
    else:
        state = json.loads(state_file.read_text(encoding="utf-8"))
        stock_meta = state["tables"]["stock_daily"]
        lake = AkShareLake(args.lake)
        spec = lake.data_spec("stock", benchmark_index="000300.SH", benchmark_lag=0)
        cfg_toml = args.lake / "config.toml"
        _run_workflow(
            mode_label="LIVE PUBLIC AKSHARE DATA",
            spec=spec,
            start_date=stock_meta["min_date"],
            end_date=stock_meta["max_date"],
            has_industry=False,
            has_adj_factor=True,
            config_toml=cfg_toml if cfg_toml.is_file() else None,
            verify_oracle=args.verify_oracle,
            oracle_workers=args.oracle_workers,
        )


if __name__ == "__main__":
    main()
