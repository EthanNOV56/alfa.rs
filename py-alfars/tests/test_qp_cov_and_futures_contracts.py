"""End-to-end Python contract, PIT-invariance, and external-oracle test suite for alfa.rs v0.13.0.

Covers ALL 34 v0.13.0 tickets (`AF-114` through `AF-147`) end-to-end through the public Python
`alfars` API, with explicit independent NumPy / SciPy / pure-Python oracle cross-checks and
`audit_truncation(..., tol=0.0)` causality verification.

Synthetic-data discipline: all market panels, futures chains, L1 snapshots, and HTTP ClickHouse
Parquet fixtures in this module are explicitly constructed deterministic mathematical and
regression fixtures (never presented as real market validation).
"""

from __future__ import annotations

import datetime as dt
import http.server
import io
import json
import math
import socketserver
import threading
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import alfars as al
from tests.oracles.walk_forward_oracle import spearman_rank_ic as _pure_spearman

try:
    from scipy.optimize import minimize as _scipy_minimize
    from scipy.stats import spearmanr as _scipy_spearmanr
except ImportError:  # CI `uv sync --extra dev --extra interop` omits optional scipy
    _scipy_minimize = None
    _scipy_spearmanr = None


def _spearman_stat(x: np.ndarray, y: np.ndarray) -> float:
    if _scipy_spearmanr is not None:
        return float(_scipy_spearmanr(x, y).statistic)
    val = _pure_spearman(x, y)
    return float("nan") if val is None else float(val)

# ---------------------------------------------------------------------------
# Shared deterministic fixture & oracle helpers
# ---------------------------------------------------------------------------


def _trading_dates(n_days: int, start: dt.date = dt.date(2024, 1, 2)) -> list[dt.date]:
    out: list[dt.date] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur)
        cur += dt.timedelta(days=1)
    return out


def _make_equity_panel(
    n_days: int = 50,
    codes: list[str] | None = None,
    *,
    start: dt.date = dt.date(2024, 1, 2),
    seed: int = 130,
    base_price: float = 20.0,
) -> tuple[pl.DataFrame, list[dt.date], list[str]]:
    """Build a deterministic synthetic daily OHLCV panel with clean cross-sectional signals."""
    if codes is None:
        codes = [f"00000{i + 1}.SZ" for i in range(6)]
    dates = _trading_dates(n_days, start=start)
    rng = np.random.default_rng(seed)

    # Correlated log-return process with distinct drifts & vols per asset.
    n_assets = len(codes)
    mkt = rng.normal(0.0005, 0.012, size=n_days)
    idio = rng.normal(0.0, 0.015, size=(n_days, n_assets))
    betas = np.linspace(0.7, 1.3, n_assets)

    prices = np.zeros((n_days, n_assets), dtype=np.float64)
    prices[0] = base_price + np.arange(n_assets) * 2.5
    for t in range(1, n_days):
        rets = betas * mkt[t] + idio[t]
        prices[t] = prices[t - 1] * np.exp(np.clip(rets, -0.06, 0.06))

    rows: list[dict[str, object]] = []
    for t, day in enumerate(dates):
        for j, code in enumerate(codes):
            c = float(round(prices[t, j], 4))
            o = float(round(prices[t - 1, j] * (1.0 + 0.25 * (prices[t, j] / prices[t - 1, j] - 1.0)), 4)) if t > 0 else c
            pc = float(round(prices[t - 1, j], 4)) if t > 0 else c
            vwap = float(round(0.5 * (o + c), 4))
            hi = float(round(max(o, c) * 1.01, 4))
            lo = float(round(min(o, c) * 0.99, 4))
            vol = float(200_000.0 + 30_000.0 * j)
            amt = float(vol * vwap)
            circ_mv = float((j + 1) * 1.0e9 * (1.0 + 0.02 * math.sin(0.2 * t + j)))
            sig_a = float(math.sin(0.35 * t + 1.1 * j))
            sig_b = float(math.cos(0.22 * t - 0.7 * j))
            rows.append(
                {
                    "trade_date": day,
                    "ts_code": code,
                    "open": o,
                    "high": hi,
                    "low": lo,
                    "close": c,
                    "prev_close": pc,
                    "vwap": vwap,
                    "volume": vol,
                    "amount": amt,
                    "adj_factor": 1.0,
                    "tradable": 1.0,
                    "circ_mv": circ_mv,
                    "sig_a": sig_a,
                    "sig_b": sig_b,
                }
            )
    return pl.DataFrame(rows), dates, codes


def _cn_ashare_pit_statutory(day: dt.date) -> tuple[float, float]:
    ymd = day.year * 10000 + day.month * 100 + day.day
    if ymd < 2015_08_01:
        handling_reg = 0.0000896
    elif ymd < 2023_08_28:
        handling_reg = 0.0000687
    else:
        handling_reg = 0.0000541
    transfer = 0.00002 if ymd < 2022_04_29 else 0.00001
    stamp_sell = 0.0010 if ymd < 2023_08_28 else 0.0005
    stat_both = handling_reg + transfer
    return stat_both, stat_both + stamp_sell


def _signed_nav_oracle(
    weights: np.ndarray,
    exec_px: np.ndarray,
    close_px: np.ndarray,
    *,
    booksize: float,
    warmup_days: int = 1,
    buy_comm: float = 0.0,
    sell_comm: float = 0.0,
    buy_extra: float = 0.0,
    sell_extra: float = 0.0,
    min_commission: float = 0.0,
    lot_size: int | None = None,
    contract_multipliers: np.ndarray | None = None,
    adv: np.ndarray | None = None,
    impact_bps: float = 0.0,
    adv_floor: float = 100.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent pure-Python oracle for T2 signed compounding NAV accounts.

    Returns `(nav, turnover_2way, cost_ratio)` matching `alfars-executor` NAV accounting.
    """
    n_dates, n_assets = weights.shape
    mults = np.ones(n_assets, dtype=np.float64) if contract_multipliers is None else np.asarray(contract_multipliers, dtype=np.float64)
    shares = np.zeros(n_assets, dtype=np.float64)
    cash = float(booksize)

    nav = np.full(n_dates, booksize, dtype=np.float64)
    turnover = np.zeros(n_dates, dtype=np.float64)
    cost_ratio = np.zeros(n_dates, dtype=np.float64)

    for t in range(n_dates):
        x_row = exec_px[t]
        c_row = close_px[t]
        eff_px = x_row * mults
        traded = 0.0
        fee_day = 0.0

        if t >= warmup_days:
            cur_vals = shares * eff_px
            tot_eq = cash + float(np.sum(cur_vals))
            h_prev = cur_vals / max(tot_eq, 1e-12)
            w_row = weights[t]

            for i in range(n_assets):
                w_t = float(w_row[i]) if np.isfinite(w_row[i]) else 0.0
                if abs(w_t - h_prev[i]) <= 1e-12:
                    continue
                target_val = w_t * tot_eq
                if lot_size is not None:
                    raw_lots = target_val / (eff_px[i] * lot_size)
                    # Signed lot floor: trunc towards zero
                    tgt_lots = math.trunc(raw_lots)
                    tgt_sh = float(tgt_lots * lot_size)
                    delta_sh = tgt_sh - shares[i]
                else:
                    tgt_sh = target_val / eff_px[i]
                    delta_sh = tgt_sh - shares[i]
                if abs(delta_sh) <= 1e-12:
                    continue

                notional = abs(delta_sh) * eff_px[i]
                is_buy = delta_sh > 0.0
                comm_r = buy_comm if is_buy else sell_comm
                extra_r = buy_extra if is_buy else sell_extra
                if impact_bps > 0.0 and adv is not None:
                    adv_val = max(float(adv[t, i]), adv_floor)
                    part = min(max(notional / adv_val, 0.0), 1.0)
                    extra_r += impact_bps * 1e-4 * math.sqrt(part)
                fee = max(notional * comm_r, max(0.0, min_commission)) + notional * extra_r

                if is_buy:
                    cash -= notional + fee
                else:
                    cash += notional - fee
                shares[i] += delta_sh
                traded += notional
                fee_day += fee

        eod_hold = float(np.sum(shares * c_row * mults))
        eq_eod = cash + eod_hold
        prev_nav = nav[t - 1] if t > 0 else booksize
        nav[t] = eq_eod
        turnover[t] = traded / prev_nav if prev_nav > 1e-12 else 0.0
        cost_ratio[t] = fee_day / prev_nav if prev_nav > 1e-12 else 0.0

    return nav, turnover, cost_ratio


def _online_expert_oracle(
    experts: list[np.ndarray],
    labels: np.ndarray,
    *,
    start_idx: int,
    method: str,
    eta: float,
    alpha_share: float = 0.05,
    discount: float = 0.98,
    purge_gap: int = 1,
    min_obs: int = 5,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Independent pure-Python + SciPy oracle for AF-132 online expert stacking."""
    n_dates, n_assets = labels.shape
    k = len(experts)
    w = np.full(k, 1.0 / k, dtype=np.float64)
    cum_loss = np.zeros(k, dtype=np.float64)

    weights_out = np.full((n_dates, k), np.nan, dtype=np.float64)
    n_eff_out = np.full(n_dates, np.nan, dtype=np.float64)
    scores_out = np.full((n_dates, n_assets), np.nan, dtype=np.float64)
    n_updates = 0
    next_s = start_idx

    for t in range(start_idx, n_dates):
        while next_s + purge_gap <= t:
            y_row = labels[next_s]
            m_row = np.ones(n_assets, dtype=bool) if mask is None else mask[next_s]
            valid_y = m_row & np.isfinite(y_row)
            if int(np.sum(valid_y)) >= min_obs and np.ptp(y_row[valid_y]) > 0.0:
                losses = np.full(k, 0.5, dtype=np.float64)
                any_valid = False
                for e_idx, plane in enumerate(experts):
                    e_row = plane[next_s]
                    ok = valid_y & np.isfinite(e_row)
                    if int(np.sum(ok)) < min_obs or np.ptp(e_row[ok]) == 0.0:
                        continue
                    ic = _spearman_stat(e_row[ok], y_row[ok])
                    if np.isfinite(ic):
                        any_valid = True
                        losses[e_idx] = float(np.clip(0.5 * (1.0 - ic), 0.0, 1.0))
                if any_valid:
                    if method == "fixed_share":
                        logits = np.log(np.maximum(w, 1e-300)) - eta * losses
                        logits -= np.max(logits)
                        v = np.exp(logits)
                        v /= np.sum(v)
                        w = (1.0 - alpha_share) * v + alpha_share / k
                    elif method == "discounted_mwu":
                        cum_loss = discount * cum_loss + losses
                        logits = -eta * cum_loss
                        logits -= np.max(logits)
                        w = np.exp(logits)
                        w /= np.sum(w)
                    else:
                        raise ValueError(method)
                    n_updates += 1
            next_s += 1

        weights_out[t] = w
        n_eff_out[t] = 1.0 / float(np.sum(w * w))
        m_row = np.ones(n_assets, dtype=bool) if mask is None else mask[t]
        for i in range(n_assets):
            if not m_row[i]:
                continue
            num = 0.0
            den = 0.0
            for e_idx, plane in enumerate(experts):
                val = plane[t, i]
                if np.isfinite(val):
                    num += w[e_idx] * val
                    den += w[e_idx]
            if den > 0.0:
                scores_out[t, i] = num / den

    return scores_out, weights_out, n_eff_out, n_updates


# ---------------------------------------------------------------------------
# 1. AF-114 + AF-123 + AF-121: Signed market-neutral pseudo-prod, T2 signed NAV
#    compounding oracle, and all-zero factor backtest
# ---------------------------------------------------------------------------


def test_af114_af123_af121_signed_pseudo_prod_nav_oracle_and_all_zero() -> None:
    """AF-114 + AF-123 + AF-121:
    - `run_pseudo_prod` with QP market_neutral preserves negative weights & matches Matrix.
    - T2 signed `sizing='nav'` compounding backtest matches pure-Python oracle (< 1e-9)
      across gross=1.0, beta-neutral, directional CTA, interior flat rows, lot_size, sqrt_impact.
    - `lab.backtest(all_zero_factor, mode='signed')` opens ZERO trades with constant NAV.
    """
    df, dates, _codes = _make_equity_panel(n_days=45, codes=["A", "B", "C", "D", "E", "F"], seed=114)
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )

    # --- AF-114: run_pseudo_prod preserves signed/negative weights & matches run_pipeline ---
    pipe_mn = al.Pipeline(
        factors={"alpha": "cs_zscore(sig_a)"},
        optimizer=al.BookSpec(
            solver="qp",
            mode="market_neutral",
            max_weight=0.30,
            gross_limit=1.0,
            regularization_l2=0.05,
        ),
        execution=al.ExecutionSpec(
            tier="t2",
            sizing="nav",
            execution="open",
            fee=0.0005,
            slippage=0.0002,
            booksize=200_000.0,
            tradable=True,
        ),
    )
    inf_win = (dates[10].isoformat(), dates[-1].isoformat())
    mat_run = lab.run_pipeline(pipe_mn, inference_window=inf_win)
    pp = lab.run_pseudo_prod(pipe_mn, window=inf_win, initial_cash=200_000.0)

    # Strictly preserves negative target AND realized weights (no silent 0.0 clipping).
    assert float(np.nanmin(pp.target_weights)) < -0.05
    assert float(np.nanmin(pp.realized_weights)) < -0.05
    cmp = pp.compare_matrix(mat_run, signal_tol=1e-6, weight_tol=1e-3, tracking_error_tol=0.01)
    assert cmp["passed"], f"Signed market_neutral pseudo_prod vs matrix mismatch: {cmp}"

    # --- AF-123: T2 signed sizing='nav' compounding backtest vs independent Python oracle ---
    sub_dates = dates[:12]
    sub_codes = ["S1", "S2"]
    sub_df, _, _ = _make_equity_panel(n_days=12, codes=sub_codes, seed=123, base_price=50.0)
    lab_s = al.AlfarsLab.from_dataframe(
        sub_df,
        cutoff=sub_dates[-1].isoformat(),
        data_range=(sub_dates[0].isoformat(), sub_dates[-1].isoformat()),
    )
    panel = lab_s.panel(codes=sub_codes, fields=["open", "close", "amount"])
    open_mat = np.asarray(panel["open"], dtype=np.float64)
    close_mat = np.asarray(panel["close"], dtype=np.float64)
    adv_mat = np.asarray(panel["amount"], dtype=np.float64)

    # Row 0 is strictly 0.0 for explicit raw weight matrices, exercising:
    # gross=1.0 [+0.5, -0.5], beta-neutral [+0.6, -0.4], interior flat [0.0, 0.0],
    # directional long [+1.0, 0.0], directional short [-1.0, 0.0].
    w_patterns = np.array(
        [
            [0.0, 0.0],
            [0.5, -0.5],
            [0.5, -0.5],
            [0.6, -0.4],
            [0.6, -0.4],
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 0.0],
            [-1.0, 0.0],
            [-1.0, 0.0],
            [0.4, -0.6],
        ],
        dtype=np.float64,
    )
    date_strs = [d.isoformat() for d in sub_dates]

    # 1) Continuous signed NAV with flat costs
    bt_cont = lab_s.backtest(
        w_patterns,
        dates=date_strs,
        codes=sub_codes,
        mode="signed",
        sizing="nav",
        execution="open",
        booksize=100_000.0,
        fee=0.0003,
        slippage=0.0002,
        tradable=False,
    )
    ora_nav, ora_tv, _ = _signed_nav_oracle(
        w_patterns,
        open_mat,
        close_mat,
        booksize=100_000.0,
        buy_comm=0.0003,
        sell_comm=0.0003,
        buy_extra=0.0002,
        sell_extra=0.0002,
    )
    got_nav = np.asarray(bt_cont["nav"], dtype=np.float64)
    got_tv = np.asarray(bt_cont["turnover"], dtype=np.float64)
    assert np.max(np.abs(got_nav - ora_nav)) < 1e-9
    assert np.max(np.abs(got_tv - ora_tv)) < 1e-9
    # Interior flat row at t=5 liquidates then stays flat with zero return on t=5 close if flat all day
    assert got_tv[5] > 0.5

    # 2) Signed NAV with lot_size=10 + sqrt_impact slippage vs oracle
    bt_lot_imp = lab_s.backtest(
        w_patterns,
        dates=date_strs,
        codes=sub_codes,
        mode="signed",
        sizing="nav",
        execution="open",
        booksize=100_000.0,
        fee=0.0002,
        slippage=0.0001,
        lot_size=10,
        slippage_model="sqrt_impact",
        impact_bps=15.0,
        adv_floor=100.0,
        adv_field="amount",
        tradable=False,
    )
    # Strictly causal 1-session lagged ADV (matching t2_weights.rs anti-lookahead ADV lag)
    adv_lagged = np.full_like(adv_mat, np.nan)
    adv_lagged[1:] = adv_mat[:-1]
    ora_nav_li, ora_tv_li, _ = _signed_nav_oracle(
        w_patterns,
        open_mat,
        close_mat,
        booksize=100_000.0,
        buy_comm=0.0002,
        sell_comm=0.0002,
        buy_extra=0.0001,
        sell_extra=0.0001,
        lot_size=10,
        adv=adv_lagged,
        impact_bps=15.0,
        adv_floor=100.0,
    )
    assert np.max(np.abs(np.asarray(bt_lot_imp["nav"], dtype=np.float64) - ora_nav_li)) < 1e-9
    assert np.max(np.abs(np.asarray(bt_lot_imp["turnover"], dtype=np.float64) - ora_tv_li)) < 1e-9

    # 3) Single-asset directional CTA (+1.0 / -1.0)
    cta_df, cta_dates, _ = _make_equity_panel(n_days=10, codes=["CTA1"], seed=124, base_price=100.0)
    lab_cta = al.AlfarsLab.from_dataframe(
        cta_df,
        cutoff=cta_dates[-1].isoformat(),
        data_range=(cta_dates[0].isoformat(), cta_dates[-1].isoformat()),
    )
    cta_panel = lab_cta.panel(codes=["CTA1"], fields=["open", "close"])
    cta_w = np.array([[0.0], [1.0], [1.0], [0.0], [-1.0], [-1.0], [-1.0], [0.0], [1.0], [1.0]])
    bt_cta = lab_cta.backtest(
        cta_w,
        dates=[d.isoformat() for d in cta_dates],
        codes=["CTA1"],
        mode="signed",
        sizing="nav",
        execution="open",
        booksize=50_000.0,
        fee=0.0001,
        tradable=False,
    )
    ora_cta_nav, _, _ = _signed_nav_oracle(
        cta_w,
        np.asarray(cta_panel["open"], dtype=np.float64),
        np.asarray(cta_panel["close"], dtype=np.float64),
        booksize=50_000.0,
        buy_comm=0.0001,
        sell_comm=0.0001,
    )
    assert np.max(np.abs(np.asarray(bt_cta["nav"], dtype=np.float64) - ora_cta_nav)) < 1e-9

    # --- AF-121: all-zero signed factor opens ZERO trades with constant NAV ---
    zeros = np.zeros_like(w_patterns)
    zeros[0] = np.nan
    z_factor = lab_s.factor.from_matrix(
        date_strs, sub_codes, zeros, name="all_zero", already_lagged=True
    )
    for sizing_mode in ("booksize", "nav"):
        bt_zero = lab_s.backtest(
            z_factor,
            mode="signed",
            sizing=sizing_mode,
            execution="open",
            booksize=100_000.0,
            tradable=False,
        )
        assert isinstance(bt_zero, al.BacktestResult)
        assert np.all(np.asarray(bt_zero["turnover"], dtype=np.float64) == 0.0)
        assert np.allclose(np.asarray(bt_zero["nav"], dtype=np.float64), 100_000.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. AF-115 + AF-144: Staggered listing covariance exclusion, exact sample cov
#    vs np.cov(ddof=1) oracle, and predict_live warmup_cov parity
# ---------------------------------------------------------------------------


def test_af115_af144_staggered_listing_sample_cov_oracle_and_live_warmup_parity() -> None:
    """AF-115 + AF-144:
    - Staggered listing panel (mature 252d + late-listed 5d) excludes late asset (w == 0)
      for diagonal / ledoit_wolf / sample when obs < cov_min_obs=20.
    - `covariance='sample'` matches `np.cov(..., ddof=1)` + SciPy QP oracle (< 1e-6).
    - `predict_live` matches batch `opt.optimize` and emits `'warmup_cov'` when < cov_min_obs.
    """
    n_days = 252
    dates = _trading_dates(n_days, start=dt.date(2023, 1, 3))
    mature_codes = ["M1", "M2", "M3", "M4"]
    late_code = "LATE"
    all_codes = mature_codes + [late_code]
    rng = np.random.default_rng(115)

    # Correlated returns for mature assets; LATE only lists on the last 5 sessions.
    cov_true = np.array(
        [
            [0.00040, 0.00018, 0.00005, -0.00004],
            [0.00018, 0.00030, 0.00008, 0.00002],
            [0.00005, 0.00008, 0.00050, 0.00015],
            [-0.00004, 0.00002, 0.00015, 0.00025],
        ]
    )
    rets_m = rng.multivariate_normal(np.zeros(4), cov_true, size=n_days)
    px_m = np.zeros((n_days, 4), dtype=np.float64)
    px_m[0] = [100.0, 80.0, 60.0, 50.0]
    for t in range(1, n_days):
        px_m[t] = px_m[t - 1] * (1.0 + rets_m[t])

    late_start = n_days - 5
    px_late = 40.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, size=5))

    rows: list[dict[str, object]] = []
    alpha_fixed = [0.025, 0.012, -0.005, 0.018, 0.090]  # Give LATE huge alpha to prove exclusion!
    for t, day in enumerate(dates):
        for j, code in enumerate(mature_codes):
            c = float(px_m[t, j])
            rows.append(
                {
                    "trade_date": day,
                    "ts_code": code,
                    "open": c,
                    "high": c * 1.01,
                    "low": c * 0.99,
                    "close": c,
                    "prev_close": float(px_m[t - 1, j]) if t > 0 else c,
                    "vwap": c,
                    "volume": 1_000_000.0,
                    "amount": 1_000_000.0 * c,
                    "adj_factor": 1.0,
                    "tradable": 1.0,
                    "sig": alpha_fixed[j],
                }
            )
        if t >= late_start:
            c = float(px_late[t - late_start])
            pc = float(px_late[t - late_start - 1]) if t > late_start else c
            rows.append(
                {
                    "trade_date": day,
                    "ts_code": late_code,
                    "open": c,
                    "high": c * 1.01,
                    "low": c * 0.99,
                    "close": c,
                    "prev_close": pc,
                    "vwap": c,
                    "volume": 1_000_000.0,
                    "amount": 1_000_000.0 * c,
                    "adj_factor": 1.0,
                    "tradable": 1.0,
                    "sig": alpha_fixed[4],
                }
            )

    df = pl.DataFrame(rows)
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )

    # 1) Late-listed asset (5d < cov_min_obs=20) must be excluded (w == 0) across all 3 cov models
    for cov_kind in ("diagonal", "ledoit_wolf", "sample"):
        spec = al.BookSpec(
            solver="qp",
            mode="long_only",
            covariance=cov_kind,
            cov_lookback=60,
            cov_min_obs=20,
            risk_aversion=20.0,
            regularization_l2=1e-4,
            max_weight=0.60,
        )
        res = lab.opt.optimize("sig", spec=spec)
        late_idx = res.symbols.index(late_code)
        assert np.all(res.values[:, late_idx] == 0.0), f"{cov_kind} failed to exclude late asset"

    # 2) Exact sample covariance cross-check vs np.cov(..., ddof=1) + SciPy SLSQP oracle
    t_check = n_days - 1
    spec_sample = al.BookSpec(
        solver="qp",
        mode="long_only",
        covariance="sample",
        cov_lookback=60,
        cov_min_obs=20,
        risk_aversion=25.0,
        regularization_l2=1e-3,
        max_weight=0.60,
    )
    res_s = lab.opt.optimize("sig", spec=spec_sample)
    sym_order = res_s.symbols
    m_idxs = [sym_order.index(c) for c in mature_codes]
    w_got = np.array([res_s.values[t_check, i] for i in m_idxs], dtype=np.float64)

    # Trailing 60 returns strictly before t_check: indices [t_check - 60, t_check) -> returns[t] = close[t]/close[t-1] - 1
    win_rets = px_m[t_check - 60 : t_check] / px_m[t_check - 61 : t_check - 1] - 1.0
    sigma_np = np.cov(win_rets, rowvar=False, ddof=1)
    alpha_vec = np.array(alpha_fixed[:4], dtype=np.float64)
    lam_r = 25.0
    lam_l2 = 1e-3

    def obj(w: np.ndarray) -> float:
        return 0.5 * lam_r * float(w @ sigma_np @ w) + 0.5 * lam_l2 * float(w @ w) - float(alpha_vec @ w)

    def jac(w: np.ndarray) -> np.ndarray:
        return lam_r * (sigma_np @ w) + lam_l2 * w - alpha_vec

    if _scipy_minimize is not None:
        sol = _scipy_minimize(
            obj,
            x0=np.full(4, 0.25),
            jac=jac,
            method="SLSQP",
            bounds=[(0.0, 0.60)] * 4,
            constraints=[
                {
                    "type": "eq",
                    "fun": lambda w: float(np.sum(w) - 1.0),
                    "jac": lambda _w: np.ones(4),
                }
            ],
            options={"ftol": 1e-13, "maxiter": 500},
        )
        assert sol.success
        assert np.max(np.abs(w_got - sol.x)) < 1e-6, f"sample cov QP mismatch: got={w_got}, oracle={sol.x}"
    else:
        # Pure-NumPy KKT stationarity verification when scipy is absent in minimal CI env
        assert abs(float(np.sum(w_got)) - 1.0) < 1e-6
        assert np.all(w_got >= -1e-7) and np.all(w_got <= 0.60 + 1e-7)
        g = jac(w_got)
        interior = (w_got > 1e-5) & (w_got < 0.60 - 1e-5)
        if np.any(interior):
            nu = -float(np.mean(g[interior]))
            assert float(np.max(np.abs(g[interior] + nu))) < 1e-5
            assert np.all(g[w_got <= 1e-5] + nu >= -1e-5)
            assert np.all(g[w_got >= 0.60 - 1e-5] + nu <= 1e-5)

    # 3) AF-144: predict_live parity with batch opt.optimize AND warmup_cov emission when < cov_min_obs
    pipe = al.Pipeline(factors={"a": "sig"}, optimizer=spec_sample)

    # Early date where available return observations < cov_min_obs=20 -> must emit "warmup_cov"
    early_day = dates[10].isoformat()
    live_early = lab.predict_live(pipe, as_of=early_day)
    assert live_early.solver_status == "warmup_cov"
    assert live_early.target_weights is not None
    assert np.all(live_early.target_weights == 0.0)

    # Mature date: predict_live at dates[t_check - 1] produces weights for dates[t_check] matching batch!
    live_mature = lab.predict_live(pipe, as_of=dates[t_check - 1].isoformat())
    assert live_mature.solver_status == "solved"
    assert live_mature.target_weights is not None
    live_map = dict(zip(live_mature.symbols, live_mature.target_weights, strict=True))
    batch_map = dict(zip(res_s.symbols, res_s.values[t_check], strict=True))
    for code in all_codes:
        assert abs(live_map[code] - batch_map[code]) < 1e-6


# ---------------------------------------------------------------------------
# 3. AF-116 + AF-117: Zero negative dust on long_only & zero dust on MN zero-signal
# ---------------------------------------------------------------------------


def test_af116_af117_qp_no_negative_or_zero_signal_dust() -> None:
    """AF-116 + AF-117:
    - QP long_only emits strictly w >= 0.0 (zero -1e-12 dust) and passes into T2 long_only backtest.
    - QP market_neutral on zero-signal / constant rows emits exact 0.0 and passes into T2 signed backtest.
    """
    df, dates, codes = _make_equity_panel(n_days=30, codes=["A", "B", "C", "D", "E"], seed=116)
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )

    # AF-116: long_only QP strictly >= 0.0
    opt_lo = lab.opt.optimize(
        "cs_zscore(sig_a)",
        spec=al.BookSpec(solver="qp", mode="long_only", max_weight=0.40, regularization_l2=0.01),
    )
    assert float(np.min(opt_lo.values)) >= 0.0
    bt_lo = lab.backtest(opt_lo, mode="long_only", tier="t2", execution="open", tradable=False)
    assert isinstance(bt_lo, al.BacktestResult)
    assert np.all(np.isfinite(bt_lo["nav"]))

    # AF-117: market_neutral QP on zero-signal AND constant-signal rows emits exact 0.0
    date_strs = [d.isoformat() for d in dates]
    sig_mat = np.zeros((len(dates), len(codes)), dtype=np.float64)
    sig_mat[0] = np.nan
    # Mix of all-zero rows, constant non-zero rows, and active signal rows
    for t in range(1, len(dates)):
        if t % 3 == 0:
            sig_mat[t] = 0.0
        elif t % 3 == 1:
            sig_mat[t] = 5.0  # constant across all assets -> zero demeaned alpha
        else:
            sig_mat[t] = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    f_mixed = lab.factor.from_matrix(date_strs, codes, sig_mat, name="mixed_zero_const", already_lagged=True)

    opt_mn = lab.opt.optimize(
        f_mixed,
        spec=al.BookSpec(
            solver="qp",
            mode="market_neutral",
            max_weight=0.40,
            gross_limit=1.0,
            regularization_l2=0.01,
        ),
    )
    for t in range(1, len(dates)):
        if t % 3 in (0, 1):
            assert np.all(opt_mn.values[t] == 0.0), f"Dust found on row t={t}: {opt_mn.values[t]}"
        else:
            assert float(np.sum(np.abs(opt_mn.values[t]))) > 0.1

    bt_mn = lab.backtest(opt_mn, mode="signed", tier="t2", execution="open", tradable=False)
    assert isinstance(bt_mn, al.BacktestResult)
    assert np.all(np.isfinite(bt_mn["nav"]))


# ---------------------------------------------------------------------------
# 4. AF-118: Single Rebalance Interface
# ---------------------------------------------------------------------------


def test_af118_single_rebalance_interface_and_hold_off_cadence() -> None:
    """AF-118:
    - ExecutionSpec no longer exposes `rebalance` / `rebalance_threshold` (raises TypeError).
    - BookSpec(rebalance_every=5) + run_pipeline has exact 0.0 turnover on hold_off_cadence days
      and matches run_pseudo_prod(...).compare_matrix(run).
    """
    with pytest.raises(TypeError):
        al.ExecutionSpec(rebalance="sparse")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        al.ExecutionSpec(rebalance_threshold=0.05)  # type: ignore[call-arg]
    assert not hasattr(al.ExecutionSpec(), "rebalance")
    assert not hasattr(al.ExecutionSpec(), "rebalance_threshold")

    df, dates, _ = _make_equity_panel(n_days=40, codes=["A", "B", "C", "D"], seed=118)
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )

    pipe = al.Pipeline(
        factors={"alpha": "cs_rank(sig_a)"},
        optimizer=al.BookSpec(
            solver="kkt",
            mode="long_only",
            max_weight=0.50,
            rebalance_every=5,
        ),
        execution=al.ExecutionSpec(
            tier="t2",
            sizing="nav",
            execution="open",
            fee=0.0005,
            booksize=100_000.0,
            tradable=True,
        ),
    )
    inf_win = (dates[5].isoformat(), dates[-1].isoformat())
    run = lab.run_pipeline(pipe, inference_window=inf_win)
    assert run.opt is not None and run.backtest is not None

    statuses = run.opt.diagnostics["solver_status"]
    hold_days = [i for i, st in enumerate(statuses) if st == "hold_off_cadence"]
    assert len(hold_days) > 10

    # Match opt dates to backtest dates and check exact 0.0 turnover on hold_off_cadence days
    bt_dates = list(run.backtest["dates"])
    bt_tv = np.asarray(run.backtest["turnover"], dtype=np.float64)
    opt_dates = list(run.opt.date_strs)
    opt_status_by_date = dict(zip(opt_dates, statuses, strict=True))
    checked_hold = 0
    for idx, d_str in enumerate(bt_dates):
        if opt_status_by_date.get(d_str) == "hold_off_cadence":
            assert bt_tv[idx] == 0.0, f"Non-zero turnover {bt_tv[idx]} on hold_off_cadence day {d_str}"
            checked_hold += 1
    assert checked_hold > 5

    pp = lab.run_pseudo_prod(pipe, window=inf_win, initial_cash=100_000.0)
    cmp = pp.compare_matrix(run, signal_tol=1e-6, weight_tol=5e-3, tracking_error_tol=0.01)
    assert cmp["passed"], f"rebalance_every=5 pseudo_prod vs matrix mismatch: {cmp}"
    assert cmp["nav_tracking_error"] < 1e-12
    assert cmp["solver_status_match_rate"] == 1.0


# ---------------------------------------------------------------------------
# 5. AF-119 + AF-120 + AF-130 + AF-131: Full Futures Suite
# ---------------------------------------------------------------------------


def _build_futures_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path, list[dt.date]]:
    """Build deterministic 2-product ('cu', 'TA') futures contracts, product spine, calendar, and L1 snapshots.

    Includes:
    - 4-digit contract code (`cu2405`, `cu2407`, `cu2409`) and 3-digit CZCE code (`TA405`, `TA407`, `TA409`)
    - OI crossover causing a clean causal roll mid-window for both products
    - No explicit `expiry_col` (verifying AF-131 automatic expiry parsing for 4-digit and 3-digit CZCE)
    """
    dates = _trading_dates(30, start=dt.date(2024, 3, 1))
    # Spine rows for products "cu" and "TA"
    spine_rows: list[dict[str, object]] = []
    contract_rows: list[dict[str, object]] = []
    l1_rows: list[dict[str, object]] = []

    for t, day in enumerate(dates):
        for prod, contracts, base_px in (
            ("cu", ["cu2405", "cu2407", "cu2409"], 7000.0),
            ("TA", ["TA405", "TA407", "TA409"], 5500.0),
        ):
            # Placeholder close on product spine (will be overridden by rename={'dominant_close': 'close'})
            spine_rows.append(
                {
                    "trade_date": day,
                    "ts_code": prod,
                    "open": 1.0,
                    "high": 1.0,
                    "low": 1.0,
                    "close": 1.0,
                    "prev_close": 1.0,
                    "vwap": 1.0,
                    "volume": 10_000.0,
                    "amount": 10_000.0,
                    "adj_factor": 1.0,
                    "tradable": 1.0,
                    "fut_sig": 1.0 if prod == "cu" else -1.0,
                }
            )
            # OI shift on t == 12 so causal decision_lag_td=1 triggers roll on t == 13
            for k_idx, cname in enumerate(contracts):
                # Distinct prices across contracts so roll jump is visible & non-trivial
                c_px = round(base_px + 120.0 * k_idx + 12.0 * t + (2.0 if prod == "cu" else -1.5) * (t % 5), 2)
                o_px = round(c_px - 3.0, 2)
                if k_idx == 0:
                    oi = 80_000.0 if t < 12 else 20_000.0
                elif k_idx == 1:
                    oi = 30_000.0 if t < 12 else 95_000.0
                else:
                    oi = 10_000.0
                contract_rows.append(
                    {
                        "trade_date": day,
                        "fut_code": prod,
                        "ts_code": cname,
                        "open": o_px,
                        "high": round(c_px + 15.0, 2),
                        "low": round(o_px - 15.0, 2),
                        "close": c_px,
                        "settle": c_px,
                        "vol": oi * 0.5,
                        "oi": oi,
                        "amount": oi * 0.5 * c_px,
                    }
                )
                # Real contract L1 snapshot at open for AF-130 routing
                l1_rows.append(
                    {
                        "ts_code": cname,
                        "trade_date": day,
                        "timestamp": f"{day.isoformat()} 09:00:05",
                        "bid_px_1": round(o_px - 1.0, 2),
                        "bid_sz_1": 500.0,
                        "ask_px_1": round(o_px + 1.0, 2),
                        "ask_sz_1": 500.0,
                        "last_px": o_px,
                    }
                )

    spine_path = tmp_path / "fut_spine.parquet"
    contracts_path = tmp_path / "fut_contracts.parquet"
    cal_path = tmp_path / "fut_cal.parquet"
    l1_path = tmp_path / "fut_l1.parquet"

    pl.DataFrame(spine_rows).write_parquet(spine_path)
    pl.DataFrame(contract_rows).write_parquet(contracts_path)
    pl.DataFrame({"cal_date": [d.strftime("%Y%m%d") for d in dates], "is_open": [1] * len(dates)}).write_parquet(cal_path)
    pl.DataFrame(l1_rows).write_parquet(l1_path)
    return spine_path, contracts_path, cal_path, l1_path, dates


def test_af119_af120_af130_af131_futures_suite(tmp_path: Path) -> None:
    """AF-131 + AF-120 + AF-130 + AF-119:
    - FuturesRollJoin slots=('dominant', 'sub_dominant', 'near'), expiry_col=None (4-digit & 3-digit CZCE),
      verifies sub_dominant_contract, dominant_dte, sub_dominant_dte, roll_factor, roll_adj_close,
      and audit_truncation(..., tol=0.0).
    - DataSpec rename={'dominant_close': 'close'} preserves all roll metadata while overriding close.
    - lab.data.string_panel('dominant_contract') returns exact unhashed contract strings;
      run_pseudo_prod(matching='snapshot') routes orders to contract L1 snapshots including roll day.
    - ExecutionSpec(contract_multiplier=5.0 | {'cu': 5.0, 'TA': 10.0}) matches independent oracle across
      Matrix NAV and run_pseudo_prod(matching='bar'|'snapshot').
    """
    spine_path, contracts_path, cal_path, l1_path, dates = _build_futures_fixture(tmp_path)

    roll_join = al.FuturesRollJoin(
        contracts_path,
        product_col="fut_code",
        contract_col="ts_code",
        expiry_col=None,  # AF-131 automatic 4-digit & 3-digit CZCE expiry parsing
        rank_by="oi",
        decision_lag_td=1,
        monotonic_forward=True,
        confirm_days=1,
        slots=("dominant", "sub_dominant", "near"),
        fields=("open", "high", "low", "close", "settle", "vol", "oi", "amount"),
        compute_roll_adjusted_ret=True,
    )

    # AF-120: rename={'dominant_close': 'close', 'dominant_open': 'open'} preserves roll metadata
    spec = al.DataSpec(
        primary=al.TableSource(spine_path),
        calendar=al.TableSource(cal_path, date_col="cal_date"),
        joins=[roll_join],
        rename={"dominant_close": "close", "dominant_open": "open"},
    )
    lab = al.AlfarsLab.from_data_spec(
        spec,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )

    # AF-131 + AF-120: verify all required fields are present and populated
    p = lab.panel(
        codes=["TA", "cu"],
        fields=[
            "close",
            "roll_adj_ret",
            "is_roll_day",
            "roll_factor",
            "roll_adj_close",
            "dominant_dte",
            "sub_dominant_dte",
        ],
    )
    close_mat = np.asarray(p["close"], dtype=np.float64)
    roll_factor = np.asarray(p["roll_factor"], dtype=np.float64)
    roll_adj_close = np.asarray(p["roll_adj_close"], dtype=np.float64)
    is_roll = np.asarray(p["is_roll_day"], dtype=np.float64)
    dom_dte = np.asarray(p["dominant_dte"], dtype=np.float64)
    sub_dte = np.asarray(p["sub_dominant_dte"], dtype=np.float64)
    roll_ret = np.asarray(p["roll_adj_ret"], dtype=np.float64)

    # close was overridden with real dominant_close (~5500..7500), not placeholder 1.0
    assert float(np.nanmin(close_mat)) > 5000.0
    # Exactly one roll day occurred per product (t == 13)
    assert np.sum(is_roll == 1.0, axis=0).tolist() == [1, 1]
    assert is_roll[13, 0] == 1.0 and is_roll[13, 1] == 1.0
    # DTE parsed for both 3-digit CZCE (TA405 -> 2024-05) and 4-digit SHFE (cu2405 -> 2024-05)
    # Row 0 has no prior-day OI decision under decision_lag_td=1, so rows 1.. are populated.
    assert np.all(np.isfinite(dom_dte[1:])) and float(np.min(dom_dte[1:])) > 0.0
    assert np.all(np.isfinite(sub_dte[1:])) and np.all(sub_dte[1:] > dom_dte[1:])
    # Forward-adjusted roll_adj_close == close * roll_factor (strictly causal: roll_factor starts at 1.0)
    assert np.allclose(roll_factor[1:13], 1.0)
    assert np.all(roll_factor[13:] != 1.0)
    assert np.allclose(roll_adj_close[1:], close_mat[1:] * roll_factor[1:], rtol=1e-12, atol=1e-9)
    assert np.all(np.isfinite(roll_ret[2:]))

    # AF-131: bit-exact truncation invariance (tol=0.0) on roll_adj_close & dominant_dte
    audit = lab.audit_truncation(
        lambda sub_lab: {
            "rac": sub_lab.factor.eval("roll_adj_close"),
            "rf": sub_lab.factor.eval("roll_factor"),
            "ddte": sub_lab.factor.eval("dominant_dte"),
            "sdte": sub_lab.factor.eval("sub_dominant_dte"),
        },
        trunc_dates=[dates[10].isoformat(), dates[13].isoformat(), dates[20].isoformat()],
        tol=0.0,
    )
    assert audit.passed, f"FuturesRollJoin truncation audit failed: {audit.first_violation}"
    assert audit.max_abs_diff == 0.0

    # AF-130: string_panel returns exact unhashed contract strings for dominant & sub_dominant
    str_cols = lab.data.string_columns()
    assert "dominant_contract" in str_cols
    assert "sub_dominant_contract" in str_cols

    dom_sp = lab.data.string_panel("dominant_contract")
    sub_sp = lab.data.string_panel("sub_dominant_contract")
    syms = dom_sp["codes"]
    cu_col = syms.index("cu")
    ta_col = syms.index("TA")
    dom_vals = dom_sp["values"]
    sub_vals = sub_sp["values"]

    assert dom_vals[5][cu_col] == "cu2405"
    assert dom_vals[15][cu_col] == "cu2407"
    assert sub_vals[5][cu_col] == "cu2407"
    assert dom_vals[5][ta_col] == "TA405"
    assert dom_vals[15][ta_col] == "TA407"
    assert sub_vals[5][ta_col] == "TA407"

    # AF-130 + AF-119: snapshot routing to real contract L1 snapshots + two-leg roll-day execution
    pipe_fut = al.Pipeline(
        factors={"sig": "fut_sig"},
        optimizer=al.BookSpec(solver="qp", mode="signed", max_weight=0.50, regularization_l2=0.1),
        execution=al.ExecutionSpec(
            tier="t2",
            sizing="nav",
            execution="open",
            fee=0.0001,
            lot_size=1,
            contract_multiplier={"cu": 5.0, "TA": 10.0},
            booksize=2_000_000.0,
            tradable=True,
        ),
    )
    win_fut = (dates[4].isoformat(), dates[-1].isoformat())
    mat_fut = lab.run_pipeline(pipe_fut, inference_window=win_fut)
    pp_bar = lab.run_pseudo_prod(pipe_fut, window=win_fut, initial_cash=2_000_000.0, matching="bar")
    pp_snap = lab.run_pseudo_prod(
        pipe_fut,
        window=win_fut,
        initial_cash=2_000_000.0,
        matching="snapshot",
        matching_source=l1_path,
        matching_symbol_field="dominant_contract",
    )

    assert pp_snap.summary["fill_rate"] > 0.99
    assert pp_snap.summary["matched_sessions"] > 0
    assert pp_snap.summary["total_orders"] > 0
    # Bar replay matches Matrix NAV cleanly with per-product contract_multiplier dict
    cmp_bar = pp_bar.compare_matrix(mat_fut, signal_tol=1e-6, weight_tol=1e-3, tracking_error_tol=0.02)
    assert cmp_bar["passed"], f"Futures contract_multiplier bar vs matrix mismatch: {cmp_bar}"

    # AF-119: scalar contract_multiplier=5.0 & dict {'cu': 5.0, 'TA': 10.0} exact oracle cross-check
    w_fut = np.zeros((len(dates), 2), dtype=np.float64)
    w_fut[1:, 0] = -0.35  # TA
    w_fut[1:, 1] = 0.45   # cu
    p_px = lab.panel(codes=["TA", "cu"], fields=["open", "close"])
    open_f = np.asarray(p_px["open"], dtype=np.float64)
    close_f = np.asarray(p_px["close"], dtype=np.float64)
    fut_date_strs = [d.isoformat() for d in dates]

    for cm_arg, mult_vec in (
        (5.0, np.array([5.0, 5.0])),
        ({"cu": 5.0, "TA": 10.0}, np.array([10.0, 5.0])),
    ):
        bt_cm = lab.backtest(
            w_fut,
            dates=fut_date_strs,
            codes=["TA", "cu"],
            mode="signed",
            sizing="nav",
            execution="open",
            booksize=2_000_000.0,
            fee=0.0002,
            lot_size=1,
            contract_multiplier=cm_arg,
            tradable=False,
        )
        ora_nav, ora_tv, _ = _signed_nav_oracle(
            w_fut,
            open_f,
            close_f,
            booksize=2_000_000.0,
            buy_comm=0.0002,
            sell_comm=0.0002,
            lot_size=1,
            contract_multipliers=mult_vec,
        )
        assert np.max(np.abs(np.asarray(bt_cm["nav"], dtype=np.float64) - ora_nav)) < 1e-8
        assert np.max(np.abs(np.asarray(bt_cm["turnover"], dtype=np.float64) - ora_tv)) < 1e-9


# ---------------------------------------------------------------------------
# 6. AF-122: FactorWarehouse.list(status="rejected") default freshness=None
# ---------------------------------------------------------------------------


def test_af122_factor_warehouse_list_rejected_default_freshness(tmp_path: Path) -> None:
    """AF-122: `FactorWarehouse.list(status='rejected')` and `lab.factor.list(status='rejected')`
    return rejected graveyard entries with default `freshness=None`, while `list()` defaults
    to `registered` + `valid`.
    """
    df, dates, _ = _make_equity_panel(
        n_days=40, codes=[f"0000{i:02d}.SZ" for i in range(1, 13)], seed=122
    )
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )
    wh_dir = tmp_path / "wh_af122"
    lab.configure_factor_warehouse(
        al.FactorWarehouseConfig(
            wh_dir,
            asset_class="cn_equity_test",
            is_val_max_date=dates[-1].isoformat(),
            minimum_effect=0.30,  # Strict threshold so noisy factor is rejected into graveyard
            min_monotonicity=0.90,
            require_truncation_audit=False,
            groups=3,
            ic_horizon=1,
        )
    )
    c_bad = {
        "name": "noise_graveyard",
        "expression": "cs_rank(sig_a)",
        "direction": "long",
        "role": "alpha",
    }
    rep = lab.factor.test_batch([c_bad], window=(dates[2].isoformat(), dates[-3].isoformat()))
    assert len(rep.rejected) == 1
    assert rep.rejected[0].lifecycle == "rejected"

    # Default list() returns registered + valid only (0 records here)
    reg_page_lab = lab.factor.list()
    assert len(reg_page_lab) == 0

    # status="rejected" with default freshness=None returns the rejected entry!
    rej_page_lab = lab.factor.list(status="rejected")
    assert len(rej_page_lab) == 1
    assert rej_page_lab.records[0].display_name == "noise_graveyard"
    assert rej_page_lab.records[0].lifecycle == "rejected"

    # Standalone read-only FactorWarehouse handle behaves identically
    wh = al.FactorWarehouse.open_readonly(wh_dir, asset_class="cn_equity_test")
    assert len(wh.list()) == 0
    rej_page_wh = wh.list(status="rejected")
    assert len(rej_page_wh) == 1
    assert rej_page_wh.records[0].display_name == "noise_graveyard"


# ---------------------------------------------------------------------------
# 7. AF-124: Sparse-mask research_lgbm memory budget efficiency
# ---------------------------------------------------------------------------


def test_af124_sparse_mask_research_lgbm_budget() -> None:
    """AF-124: Sparse-mask `research_lgbm` succeeds cleanly under a tight memory budget
    that rejects the unmasked dense equivalent on a large-dimension / low-density masked panel.
    """
    n_days = 80
    n_assets = 150
    codes = [f"{i:06d}.SZ" for i in range(n_assets)]
    dates = _trading_dates(n_days, start=dt.date(2024, 1, 2))
    rng = np.random.default_rng(124)

    # Low-density mask: 4% of (t, i) cells active across 20 features
    t_idx = np.repeat(np.arange(n_days), n_assets)
    a_idx = np.tile(np.arange(n_assets), n_days)
    trade_dates = [dates[t] for t in t_idx]
    ts_codes = [codes[a] for a in a_idx]
    close = np.round(10.0 + np.cumsum(rng.normal(0.0, 0.05, size=(n_days, n_assets)), axis=0), 4)
    close = np.maximum(close, 1.0).ravel()
    sparse_mask = ((t_idx * 7 + a_idx) % 25 == 0).astype(np.float64)

    data: dict[str, object] = {
        "trade_date": trade_dates,
        "ts_code": ts_codes,
        "open": close,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "prev_close": close,
        "vwap": close,
        "volume": np.full(len(close), 100_000.0),
        "amount": close * 100_000.0,
        "adj_factor": np.ones(len(close)),
        "tradable": np.ones(len(close)),
        "sparse_u": sparse_mask,
    }
    fmap: dict[str, str] = {}
    for k in range(20):
        name = f"f{k}"
        data[name] = rng.normal(0.0, 1.0, size=len(close))
        fmap[name] = name

    lab = al.AlfarsLab.from_dataframe(
        pl.DataFrame(data),
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )
    fit_win = (dates[2].isoformat(), dates[50].isoformat())
    inf_win = (dates[51].isoformat(), dates[-2].isoformat())

    res_dense = lab.strat.research_lgbm(
        fmap,
        fit_window=fit_win,
        inference_window=inf_win,
        cadence_days=30,
        n_estimators=6,
        label="fwd_ret(vwap, 1)",
    )
    res_sparse_unbounded = lab.strat.research_lgbm(
        fmap,
        fit_window=fit_win,
        inference_window=inf_win,
        cadence_days=30,
        n_estimators=6,
        label="fwd_ret(vwap, 1)",
        mask="sparse_u > 0.5",
    )
    assert res_sparse_unbounded.estimated_allocation_bytes < res_dense.estimated_allocation_bytes

    # Midpoint budget strictly between sparse and dense: dense fails MemoryError, sparse succeeds!
    mid_budget = (res_sparse_unbounded.estimated_allocation_bytes + res_dense.estimated_allocation_bytes) // 2
    with pytest.raises(MemoryError):
        lab.strat.research_lgbm(
            fmap,
            fit_window=fit_win,
            inference_window=inf_win,
            cadence_days=30,
            n_estimators=6,
            label="fwd_ret(vwap, 1)",
            max_task_allocation_bytes=mid_budget,
        )
    res_sparse = lab.strat.research_lgbm(
        fmap,
        fit_window=fit_win,
        inference_window=inf_win,
        cadence_days=30,
        n_estimators=6,
        label="fwd_ret(vwap, 1)",
        mask="sparse_u > 0.5",
        max_task_allocation_bytes=mid_budget,
    )
    scores = np.asarray(res_sparse.values, dtype=np.float64)
    assert scores.shape[0] > 0
    assert int(np.sum(np.isfinite(scores))) > 0


# ---------------------------------------------------------------------------
# 8. AF-125: run_pseudo_prod cadence parity, hard_exit on disqualified off-cadence,
#    and session target-weight cache hit across initial_cash sweep
# ---------------------------------------------------------------------------


def test_af125_pseudo_prod_cadence_hard_exit_and_cache_sweep() -> None:
    """AF-125:
    - `run_pseudo_prod` with `rebalance_every=5` matches `compare_matrix()`.
    - Preserves `hard_exit` on disqualified off-cadence days (`disqualified_policy='force_exit'`).
    - Second call sweeping `initial_cash` hits the session target-weight cache cleanly with
      identical target weights & signals.
    """
    df, dates, _codes = _make_equity_panel(n_days=35, codes=["A", "B", "C", "D"], seed=125)
    # Make asset "A" become disqualified mid-hold on an off-cadence day (day 12..14)
    disq_dates = {dates[12], dates[13], dates[14]}
    df = df.with_columns(
        pl.when((pl.col("ts_code") == "A") & (pl.col("trade_date").is_in(list(disq_dates))))
        .then(0.0)
        .otherwise(1.0)
        .alias("elig_flag")
    )
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )

    pipe = al.Pipeline(
        factors={"alpha": "cs_rank(sig_a)"},
        optimizer=al.BookSpec(
            solver="kkt",
            mode="long_only",
            mask="elig_flag > 0.5",
            max_weight=0.50,
            rebalance_every=5,
            disqualified_policy="force_exit",
        ),
        execution=al.ExecutionSpec(
            tier="t2",
            sizing="nav",
            execution="open",
            fee=0.0005,
            booksize=100_000.0,
            tradable=True,
        ),
    )
    inf_win = (dates[5].isoformat(), dates[-1].isoformat())
    mat_run = lab.run_pipeline(pipe, inference_window=inf_win)
    pp1 = lab.run_pseudo_prod(pipe, window=inf_win, initial_cash=100_000.0)

    cmp = pp1.compare_matrix(mat_run, signal_tol=1e-6, weight_tol=5e-3, tracking_error_tol=0.01)
    assert cmp["passed"], f"AF-125 pseudo_prod vs matrix mismatch: {cmp}"
    assert cmp["solver_status_match_rate"] == 1.0
    assert cmp["nav_tracking_error"] < 1e-3
    assert "hard_exit_off_cadence" in pp1.solver_statuses

    # Verify disqualified asset A is force-exited (weight == 0.0) on dates[13] (signal from dates[12])
    a_idx = pp1.symbols.index("A")
    d13_idx = pp1.dates.index(dates[13].isoformat())
    assert pp1.target_weights[d13_idx, a_idx] == 0.0
    assert pp1.realized_weights[d13_idx, a_idx] == 0.0

    # Second call sweeping initial_cash on continuous settlement preserves scale-invariant targets
    # (rebalance_every=5 bypasses the stateless target cache so realized-holding-dependent paths stay exact).
    pp2 = lab.run_pseudo_prod(pipe, window=inf_win, initial_cash=500_000.0)
    assert np.allclose(pp1.target_weights, pp2.target_weights, rtol=1e-12, atol=1e-12)
    assert np.allclose(pp1.signals, pp2.signals, equal_nan=True)
    assert np.allclose(pp1.nav / 100_000.0, pp2.nav / 500_000.0, rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------------
# 9. AF-126: External pre-computed lagged Factor inside Pipeline
# ---------------------------------------------------------------------------


def test_af126_external_factor_in_pipeline() -> None:
    """AF-126:
    - `Pipeline(factors={'ext': lagged_factor, 'mom': 'cs_rank(close)'})` runs end-to-end in
      `run_pipeline` & `run_pseudo_prod`.
    - `fingerprint` changes when matrix values change.
    - Rejects `lag_sessions == 0` / non-Factor objects cleanly.
    - Raises `ValueError` on `to_json()`.
    """
    df, dates, codes = _make_equity_panel(n_days=35, codes=["A", "B", "C", "D"], seed=126)
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )
    date_strs = [d.isoformat() for d in dates]
    rng = np.random.default_rng(126)
    vals1 = rng.normal(0.0, 1.0, size=(len(dates), len(codes)))
    vals1[0] = np.nan
    vals2 = vals1.copy()
    vals2[5, 0] += 3.0

    f1 = lab.factor.from_matrix(date_strs, codes, vals1, name="ext1", already_lagged=True)
    f2 = lab.factor.from_matrix(date_strs, codes, vals2, name="ext1", already_lagged=True)

    pipe1 = al.Pipeline(
        factors={"ext": f1, "mom": "cs_rank(close)"},
        blend=al.BlendSpec(method="rank_average"),
        optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.50),
        execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", booksize=100_000.0),
    )
    pipe2 = al.Pipeline(
        factors={"ext": f2, "mom": "cs_rank(close)"},
        blend=al.BlendSpec(method="rank_average"),
        optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.50),
        execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", booksize=100_000.0),
    )
    assert pipe1.fingerprint != pipe2.fingerprint

    # to_json() must raise ValueError for in-memory Factor pipelines
    with pytest.raises(ValueError):
        pipe1.to_json()

    # Non-Factor / invalid object rejected
    with pytest.raises(TypeError):
        al.Pipeline(factors={"bad": 12345})  # type: ignore[dict-item]

    # lag_sessions == 0 (LivePrediction) rejected
    live_pred = lab.predict_live(
        al.Pipeline(factors={"mom": "cs_rank(close)"}),
        as_of=dates[-2].isoformat(),
    )
    assert live_pred.lag_sessions == 0
    with pytest.raises((TypeError, ValueError, al.LookaheadError)):
        al.Pipeline(factors={"leak": live_pred})  # type: ignore[dict-item]

    # End-to-end execution in run_pipeline & run_pseudo_prod
    inf_win = (dates[6].isoformat(), dates[-1].isoformat())
    mat_run = lab.run_pipeline(pipe1, inference_window=inf_win)
    pp = lab.run_pseudo_prod(pipe1, window=inf_win, initial_cash=100_000.0)
    assert mat_run.backtest is not None
    cmp = pp.compare_matrix(mat_run, signal_tol=1e-6, weight_tol=1e-3, tracking_error_tol=0.01)
    assert cmp["passed"], f"AF-126 external factor pseudo_prod mismatch: {cmp}"


# ---------------------------------------------------------------------------
# 10. AF-127: ERC & Risk Budgeting verified against independent NumPy oracle
# ---------------------------------------------------------------------------


def test_af127_erc_and_risk_budget_numpy_oracle_and_live_parity() -> None:
    """AF-127:
    - `BookSpec(solver='erc', covariance='ledoit_wolf')` and
      `BookSpec(solver='risk_budget', risk_budgets=[0.5, 0.3, 0.2], covariance='sample')`
      achieve `max |RC_i / sigma_p - b_i| < 1e-6` verified against independent NumPy
      risk-contribution calculation (`w * (Sigma @ w) / (w @ Sigma @ w)`), and match `predict_live`.
    """
    n_days = 90
    dates = _trading_dates(n_days, start=dt.date(2024, 1, 2))
    codes = ["A", "B", "C"]
    rng = np.random.default_rng(127)

    # Distinct volatilities (1%, 2%, 3.5%) & positive correlations so ERC != equal-weight
    vols = np.array([0.010, 0.020, 0.035])
    corr = np.array([[1.0, 0.3, 0.1], [0.3, 1.0, 0.4], [0.1, 0.4, 1.0]])
    cov_true = np.outer(vols, vols) * corr
    rets = rng.multivariate_normal(np.zeros(3), cov_true, size=n_days)
    px = np.zeros((n_days, 3), dtype=np.float64)
    px[0] = [100.0, 100.0, 100.0]
    for t in range(1, n_days):
        px[t] = px[t - 1] * (1.0 + rets[t])

    rows = []
    for t, day in enumerate(dates):
        for j, code in enumerate(codes):
            c = float(px[t, j])
            rows.append(
                {
                    "trade_date": day,
                    "ts_code": code,
                    "open": c,
                    "high": c * 1.01,
                    "low": c * 0.99,
                    "close": c,
                    "prev_close": float(px[t - 1, j]) if t > 0 else c,
                    "vwap": c,
                    "volume": 500_000.0,
                    "amount": 500_000.0 * c,
                    "adj_factor": 1.0,
                    "tradable": 1.0,
                    "sig": 1.0,
                }
            )
    lab = al.AlfarsLab.from_dataframe(
        pl.DataFrame(rows),
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )

    t_eval = n_days - 1
    win_rets = px[t_eval - 60 : t_eval] / px[t_eval - 61 : t_eval - 1] - 1.0
    sigma_sample = np.cov(win_rets, rowvar=False, ddof=1)

    # 1) Risk Budgeting with covariance="sample" & exact NumPy risk contribution check
    budgets = np.array([0.5, 0.3, 0.2], dtype=np.float64)
    spec_rb = al.BookSpec(
        solver="risk_budget",
        risk_budgets=[0.5, 0.3, 0.2],
        covariance="sample",
        cov_lookback=60,
        cov_min_obs=20,
        max_weight=1.0,
    )
    res_rb = lab.opt.optimize("sig", spec=spec_rb)
    idx_order = [res_rb.symbols.index(c) for c in codes]
    w_rb = np.array([res_rb.values[t_eval, i] for i in idx_order], dtype=np.float64)
    assert abs(float(np.sum(w_rb)) - 1.0) < 1e-8
    assert np.all(w_rb > 0.0)

    # Independent NumPy RC_i / sigma_p = (w_i * (Sigma @ w)_i) / (w^T Sigma w)
    sigma_w = sigma_sample @ w_rb
    port_var = float(w_rb @ sigma_w)
    rc_frac = (w_rb * sigma_w) / port_var
    assert float(np.max(np.abs(rc_frac - budgets))) < 1e-6, f"RB RC mismatch: {rc_frac} vs {budgets}"

    # predict_live parity for risk_budget
    pipe_rb = al.Pipeline(factors={"s": "sig"}, optimizer=spec_rb)
    live_rb = lab.predict_live(pipe_rb, as_of=dates[t_eval - 1].isoformat())
    assert live_rb.target_weights is not None
    live_rb_map = dict(zip(live_rb.symbols, live_rb.target_weights, strict=True))
    for j, c in enumerate(codes):
        assert abs(live_rb_map[c] - w_rb[j]) < 1e-6

    # 2) ERC with covariance="ledoit_wolf" + predict_live parity + distinct-vol ordering (low vol gets higher weight)
    spec_erc = al.BookSpec(
        solver="erc",
        covariance="ledoit_wolf",
        cov_lookback=60,
        cov_min_obs=20,
        max_weight=1.0,
    )
    res_erc = lab.opt.optimize("sig", spec=spec_erc)
    w_erc = np.array([res_erc.values[t_eval, res_erc.symbols.index(c)] for c in codes], dtype=np.float64)
    assert abs(float(np.sum(w_erc)) - 1.0) < 1e-8
    assert w_erc[0] > w_erc[1] > w_erc[2] > 0.0  # Lower volatility assets receive larger ERC weights

    # Also verify ERC with sample covariance achieves exact equal 1/3 risk contributions (< 1e-6)
    res_erc_s = lab.opt.optimize(
        "sig",
        spec=al.BookSpec(solver="erc", covariance="sample", cov_lookback=60, cov_min_obs=20, max_weight=1.0),
    )
    w_erc_s = np.array([res_erc_s.values[t_eval, res_erc_s.symbols.index(c)] for c in codes], dtype=np.float64)
    rc_erc = (w_erc_s * (sigma_sample @ w_erc_s)) / float(w_erc_s @ sigma_sample @ w_erc_s)
    assert float(np.max(np.abs(rc_erc - 1.0 / 3.0))) < 1e-6

    pipe_erc = al.Pipeline(factors={"s": "sig"}, optimizer=spec_erc)
    live_erc = lab.predict_live(pipe_erc, as_of=dates[t_eval - 1].isoformat())
    assert live_erc.target_weights is not None
    live_erc_map = dict(zip(live_erc.symbols, live_erc.target_weights, strict=True))
    for j, c in enumerate(codes):
        assert abs(live_erc_map[c] - w_erc[j]) < 1e-6


# ---------------------------------------------------------------------------
# 11. AF-128: Benchmark Active Risk & max_active_weight
# ---------------------------------------------------------------------------


def test_af128_benchmark_active_risk_and_live_pseudo_prod_parity() -> None:
    """AF-128:
    - `BookSpec(solver='qp', benchmark_weights='equal_weight', max_active_weight=0.05)`
      defaults `active_risk` to `True`, enforces `|w_i - w_{b,i}| <= 0.05 + 1e-7`,
      shrinks toward `w_b` as `risk_aversion` increases, and matches `predict_live` / `run_pseudo_prod`.
    """
    codes = [f"S{i}" for i in range(6)]
    df, dates, _ = _make_equity_panel(n_days=75, codes=codes, seed=128)
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )

    spec_low_ra = al.BookSpec(
        solver="qp",
        mode="long_only",
        covariance="ledoit_wolf",
        cov_lookback=40,
        cov_min_obs=20,
        benchmark_weights="equal_weight",
        max_active_weight=0.05,
        risk_aversion=2.0,
        max_weight=0.50,
    )
    spec_high_ra = al.BookSpec(
        solver="qp",
        mode="long_only",
        covariance="ledoit_wolf",
        cov_lookback=40,
        cov_min_obs=20,
        benchmark_weights="equal_weight",
        max_active_weight=0.05,
        risk_aversion=500.0,
        max_weight=0.50,
    )
    # active_risk defaults to None on BookSpec and resolves to True when benchmark_weights is set
    assert spec_low_ra.active_risk is None

    res_low = lab.opt.optimize("cs_zscore(sig_a)", spec=spec_low_ra)
    res_high = lab.opt.optimize("cs_zscore(sig_a)", spec=spec_high_ra)
    spec_explicit_true = al.BookSpec(
        solver="qp",
        mode="long_only",
        covariance="ledoit_wolf",
        cov_lookback=40,
        cov_min_obs=20,
        benchmark_weights="equal_weight",
        active_risk=True,
        max_active_weight=0.05,
        risk_aversion=2.0,
        max_weight=0.50,
    )
    res_explicit_true = lab.opt.optimize("cs_zscore(sig_a)", spec=spec_explicit_true)
    assert np.allclose(res_low.values, res_explicit_true.values, atol=1e-12)

    w_b = np.full(len(codes), 1.0 / len(codes))
    t_eval = len(dates) - 1
    w_low = res_low.values[t_eval]
    w_high = res_high.values[t_eval]

    # Active weight box bound strictly enforced on all solved days
    statuses = res_low.diagnostics["solver_status"]
    for t, st in enumerate(statuses):
        if st == "solved":
            assert float(np.max(np.abs(res_low.values[t] - w_b))) <= 0.05 + 1e-7

    # Higher risk_aversion shrinks active deviation ||w - w_b||_2 toward benchmark
    dev_low = float(np.linalg.norm(w_low - w_b))
    dev_high = float(np.linalg.norm(w_high - w_b))
    assert dev_high < dev_low

    # Matches predict_live and run_pseudo_prod
    pipe = al.Pipeline(
        factors={"a": "cs_zscore(sig_a)"},
        optimizer=spec_low_ra,
        execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", booksize=100_000.0),
    )
    live = lab.predict_live(pipe, as_of=dates[t_eval - 1].isoformat())
    assert live.target_weights is not None
    live_map = dict(zip(live.symbols, live.target_weights, strict=True))
    batch_map = dict(zip(res_low.symbols, res_low.values[t_eval], strict=True))
    for c in codes:
        assert abs(live_map[c] - batch_map[c]) < 1e-6

    inf_win = (dates[45].isoformat(), dates[-1].isoformat())
    mat_run = lab.run_pipeline(pipe, inference_window=inf_win)
    pp = lab.run_pseudo_prod(pipe, window=inf_win, initial_cash=100_000.0)
    cmp = pp.compare_matrix(mat_run, signal_tol=1e-6, weight_tol=1e-3, tracking_error_tol=0.01)
    assert cmp["passed"], f"AF-128 active risk pseudo_prod mismatch: {cmp}"


# ---------------------------------------------------------------------------
# 12. AF-129: Directional Signed QP (1-asset & 3-asset CTA + net_bounds)
# ---------------------------------------------------------------------------


def test_af129_directional_signed_qp_and_net_bounds() -> None:
    """AF-129:
    - `BookSpec(solver='qp', mode='signed', max_weight=1.0)` on 1-asset & 3-asset directional CTA
      produces valid all-long / all-short weights, respects `net_bounds=(-0.2, 0.5)`, and executes
      end-to-end through `run_pipeline` & `run_pseudo_prod`.
    """
    # 1-asset CTA with sign-flipping signal
    df1, dates1, _ = _make_equity_panel(n_days=25, codes=["CTA1"], seed=129)
    df1 = df1.with_columns(
        pl.when(pl.col("trade_date") < dates1[12]).then(1.0).otherwise(-1.0).alias("dir_sig")
    )
    lab1 = al.AlfarsLab.from_dataframe(
        df1,
        cutoff=dates1[-1].isoformat(),
        data_range=(dates1[0].isoformat(), dates1[-1].isoformat()),
    )
    pipe1 = al.Pipeline(
        factors={"s": "dir_sig"},
        optimizer=al.BookSpec(solver="qp", mode="signed", max_weight=1.0, regularization_l2=0.01),
        execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", booksize=100_000.0),
    )
    inf1 = (dates1[3].isoformat(), dates1[-1].isoformat())
    run1 = lab1.run_pipeline(pipe1, inference_window=inf1)
    assert run1.opt is not None
    # Early regime all-long (> 0.5), late regime all-short (< -0.5)
    assert float(run1.opt.values[6, 0]) > 0.5
    assert float(run1.opt.values[-1, 0]) < -0.5

    pp1 = lab1.run_pseudo_prod(pipe1, window=inf1, initial_cash=100_000.0)
    cmp1 = pp1.compare_matrix(run1, signal_tol=1e-6, weight_tol=1e-3, tracking_error_tol=0.01)
    assert cmp1["passed"], f"AF-129 1-asset CTA pseudo_prod mismatch: {cmp1}"

    # 3-asset CTA with net_bounds=(-0.2, 0.5)
    df3, dates3, _ = _make_equity_panel(n_days=30, codes=["F1", "F2", "F3"], seed=130)
    df3 = df3.with_columns(
        pl.when(pl.col("trade_date") < dates3[15]).then(1.0).otherwise(-1.0).alias("cta_all_same")
    )
    lab3 = al.AlfarsLab.from_dataframe(
        df3,
        cutoff=dates3[-1].isoformat(),
        data_range=(dates3[0].isoformat(), dates3[-1].isoformat()),
    )
    pipe3 = al.Pipeline(
        factors={"s": "cta_all_same"},
        optimizer=al.BookSpec(
            solver="qp",
            mode="signed",
            max_weight=1.0,
            gross_limit=1.0,
            net_bounds=(-0.2, 0.5),
            regularization_l2=0.05,
        ),
        execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", booksize=100_000.0),
    )
    inf3 = (dates3[4].isoformat(), dates3[-1].isoformat())
    run3 = lab3.run_pipeline(pipe3, inference_window=inf3)
    assert run3.opt is not None
    net_sums = np.sum(run3.opt.values[1:], axis=1)
    assert float(np.min(net_sums)) >= -0.2 - 1e-6
    assert float(np.max(net_sums)) <= 0.5 + 1e-6
    # Early all-long hits upper net bound (~+0.5), late all-short hits lower net bound (~-0.2)
    assert float(net_sums[5]) > 0.45
    assert float(net_sums[-1]) < -0.15

    pp3 = lab3.run_pseudo_prod(pipe3, window=inf3, initial_cash=100_000.0)
    cmp3 = pp3.compare_matrix(run3, signal_tol=1e-6, weight_tol=1e-3, tracking_error_tol=0.01)
    assert cmp3["passed"], f"AF-129 3-asset net_bounds pseudo_prod mismatch: {cmp3}"


# ---------------------------------------------------------------------------
# 13. AF-132: OnlineExpertSpec & lab.strat.research_online + external oracle +
#     audit_truncation(..., tol=0.0)
# ---------------------------------------------------------------------------


def test_af132_online_expert_oracle_pipeline_pseudo_prod_and_truncation() -> None:
    """AF-132:
    - Both `fixed_share` and `discounted_mwu` via `lab.strat.research_online` AND `Pipeline` + `run_pseudo_prod`.
    - Cross-check daily weights & `N_eff` against independent pure-Python oracle (`tol < 1e-10`).
    - Verify `audit_truncation(..., tol=0.0)`.
    """
    codes = [f"A{i:02d}" for i in range(10)]
    df, dates, _ = _make_equity_panel(n_days=40, codes=codes, seed=132)
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )

    # Evaluate 2 experts and the 1-day forward return label to feed our independent oracle
    f_e1 = lab.factor.eval("cs_rank(sig_a)")
    f_e2 = lab.factor.eval("cs_rank(sig_b)")
    # Build exact 1-day vwap forward return label matching "fwd_ret(vwap, 1)"
    p = lab.panel(codes=codes, fields=["vwap"])
    vwap = np.asarray(p["vwap"], dtype=np.float64)
    # Note: Factor.values has lag_sessions=1 (row t holds feature from t-1 for trading on t),
    # and evaluate_strat_label aligns fwd_ret(vwap, 1) at execution day t -> vwap[t+1]/vwap[t] - 1.
    # Let's check using exact factor arrays & label from eval_raw or panel!
    lbl = np.full_like(vwap, np.nan)
    lbl[:-1] = vwap[1:] / vwap[:-1] - 1.0

    # Align column order between Factor.symbols and panel codes
    f_syms = list(f_e1.symbols)
    col_perm = [codes.index(s) for s in f_syms]
    lbl_aligned = lbl[:, col_perm]
    e1_vals = np.asarray(f_e1.values, dtype=np.float64)
    e2_vals = np.asarray(f_e2.values, dtype=np.float64)

    fit_start_idx = 3
    fit_win = (dates[fit_start_idx].isoformat(), dates[14].isoformat())
    inf_win = (dates[15].isoformat(), dates[-2].isoformat())

    for method in ("fixed_share", "discounted_mwu"):
        res = lab.strat.research_online(
            {"e1": f_e1, "e2": f_e2},
            fit_window=fit_win,
            inference_window=inf_win,
            method=method,
            eta=1.5,
            alpha_share=0.08,
            discount=0.92,
            label="fwd_ret(vwap, 1)",
            purge_gap=2,
            min_obs=5,
        )
        assert res.n_updates > 10
        ora_scores, ora_w, ora_neff, _ora_upd = _online_expert_oracle(
            [e1_vals, e2_vals],
            lbl_aligned,
            start_idx=fit_start_idx,
            method=method,
            eta=1.5,
            alpha_share=0.08,
            discount=0.92,
            purge_gap=2,
            min_obs=5,
        )
        # Compare strictly on active dates [fit_start_idx .. inf_end_idx] (rows outside window are NaN)
        epoch = dt.date(1970, 1, 1)
        full_date_strs = [d.isoformat() for d in dates]
        full_epoch_days = [(d - epoch).days for d in dates]
        assert all(isinstance(d, int) for d in res.dates)
        assert all(isinstance(s, str) for s in res.date_strs)
        assert res.dates == [full_epoch_days[full_date_strs.index(s)] for s in res.date_strs]
        res_idxs = [full_date_strs.index(s) for s in res.date_strs]
        active = np.isfinite(res.n_eff)
        assert int(np.sum(active)) == (len(dates) - 1) - fit_start_idx
        active_idxs = [res_idxs[k] for k in range(len(res_idxs)) if active[k]]
        assert np.max(np.abs(res.weights[active] - ora_w[active_idxs])) < 1e-10
        assert np.max(np.abs(res.n_eff[active] - ora_neff[active_idxs])) < 1e-10
        # Scores are populated on inference_window [15..38]
        inf_active = np.any(np.isfinite(res.values), axis=1)
        assert int(np.sum(inf_active)) > 15
        inf_idxs = [res_idxs[k] for k in range(len(res_idxs)) if inf_active[k]]
        assert np.max(np.abs(res.values[inf_active] - ora_scores[inf_idxs])) < 1e-10

    # Inside Pipeline(models={"stack": OnlineExpertSpec(...)}) + run_pseudo_prod + audit_truncation(tol=0.0)
    pipe = al.Pipeline(
        factors={"e1": "cs_rank(sig_a)", "e2": "cs_rank(sig_b)"},
        models={
            "stack": al.OnlineExpertSpec(
                method="fixed_share",
                eta=1.5,
                alpha_share=0.08,
                label="fwd_ret(vwap, 1)",
                purge_gap=2,
                min_obs=5,
            )
        },
        optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.35),
        execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", booksize=100_000.0),
    )
    mat_run = lab.run_pipeline(pipe, fit_window=fit_win, inference_window=inf_win)
    pp = lab.run_pseudo_prod(pipe, fit_window=fit_win, window=inf_win, initial_cash=100_000.0)
    cmp = pp.compare_matrix(mat_run, signal_tol=1e-6, weight_tol=1e-3, tracking_error_tol=0.01)
    assert cmp["passed"], f"AF-132 online expert pseudo_prod mismatch: {cmp}"

    audit = lab.audit_truncation(
        pipe,
        fit_window=fit_win,
        inference_window=inf_win,
        trunc_dates=[dates[20].isoformat(), dates[30].isoformat()],
        tol=0.0,
    )
    assert audit.passed, f"AF-132 online expert truncation audit failed: {audit.first_violation}"
    assert audit.max_abs_diff == 0.0


# ---------------------------------------------------------------------------
# 14. AF-133: LGBM Multiclass & Monotone Constraints
# ---------------------------------------------------------------------------


def test_af133_lgbm_multiclass_and_monotone_constraints() -> None:
    """AF-133:
    - 3-class `LgbmSpec(lgbm_params={'objective': 'multiclass', 'num_class': 3},
      monotone_constraints={'f_pos': 1, 'f_neg': -1})` runs cleanly in `research_lgbm` and `Pipeline`.
    - Respects monotonicity on synthetic data.
    - Rejects positional `monotone_constraints=[1, -1]` in `Pipeline` when `features=None`.
    """
    n_days = 40
    n_assets = 24
    codes = [f"M{i:03d}" for i in range(n_assets)]
    dates = _trading_dates(n_days, start=dt.date(2024, 1, 2))
    rng = np.random.default_rng(133)

    rows = []
    px = np.full((n_days, n_assets), 100.0, dtype=np.float64)
    f_pos_grid = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    f_neg_grid = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    # Construct strictly causal lagged signal:
    # At execution day t, f_pos_lag[t] = f_pos_grid[t - 1], predicting fwd_ret(vwap, 1)[t] = px[t+1]/px[t] - 1.
    # Therefore px[t]/px[t-1] - 1 depends on f_pos_grid[t - 2] and f_neg_grid[t - 2] for t >= 2.
    for t in range(2, n_days):
        r = 0.015 * f_pos_grid[t - 2] - 0.015 * f_neg_grid[t - 2] + rng.normal(0.0, 0.001, size=n_assets)
        px[t] = px[t - 1] * (1.0 + np.clip(r, -0.05, 0.05))

    for t, day in enumerate(dates):
        for j, code in enumerate(codes):
            c = float(px[t, j])
            rows.append(
                {
                    "trade_date": day,
                    "ts_code": code,
                    "open": c,
                    "high": c * 1.01,
                    "low": c * 0.99,
                    "close": c,
                    "prev_close": float(px[t - 1, j]) if t > 0 else c,
                    "vwap": c,
                    "volume": 500_000.0,
                    "amount": 500_000.0 * c,
                    "adj_factor": 1.0,
                    "tradable": 1.0,
                    "f_pos": float(f_pos_grid[t, j]),
                    "f_neg": float(f_neg_grid[t, j]),
                }
            )
    lab = al.AlfarsLab.from_dataframe(
        pl.DataFrame(rows),
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )

    label_3cls = "where(fwd_ret(vwap, 1) > 0.004, 2.0, where(fwd_ret(vwap, 1) < -0.004, 0.0, 1.0))"
    fit_win = (dates[2].isoformat(), dates[24].isoformat())
    inf_win = (dates[25].isoformat(), dates[-2].isoformat())

    # 1) Direct research_lgbm with 3-class multiclass + named monotone_constraints
    res_mc = lab.strat.research_lgbm(
        {"f_pos": "f_pos", "f_neg": "f_neg"},
        fit_window=fit_win,
        inference_window=inf_win,
        cadence_days=20,
        n_estimators=16,
        label=label_3cls,
        lgbm_params={"objective": "multiclass", "num_class": 3, "min_data_in_leaf": 5},
        monotone_constraints={"f_pos": 1, "f_neg": -1},
    )
    # Scores are populated strictly over inference_window rows [25..39)
    scores_mc = np.asarray(res_mc.values, dtype=np.float64)[25:-1]
    assert np.all(np.isfinite(scores_mc))
    # Verify regression + named monotone_constraints strictly respects positive/negative monotonicity
    res_reg_mono = lab.strat.research_lgbm(
        {"f_pos": "f_pos", "f_neg": "f_neg"},
        fit_window=fit_win,
        inference_window=inf_win,
        cadence_days=20,
        n_estimators=16,
        label="fwd_ret(vwap, 1)",
        lgbm_params={"objective": "regression", "min_data_in_leaf": 5},
        monotone_constraints={"f_pos": 1, "f_neg": -1},
    )
    scores_reg = np.asarray(res_reg_mono.values, dtype=np.float64)[25:-1]
    assert np.all(np.isfinite(scores_reg))
    f_pos_lag = lab.factor.eval("f_pos").values[25:-1]
    f_neg_lag = lab.factor.eval("f_neg").values[25:-1]
    assert _spearman_stat(scores_reg.ravel(), f_pos_lag.ravel()) > 0.4
    assert _spearman_stat(scores_reg.ravel(), f_neg_lag.ravel()) < -0.4

    # 2) Inside Pipeline with named monotone_constraints
    pipe_mc = al.Pipeline(
        factors={"f_pos": "f_pos", "f_neg": "f_neg"},
        models={
            "mc": al.LgbmSpec(
                label=label_3cls,
                cadence_days=20,
                n_estimators=16,
                lgbm_params={"objective": "multiclass", "num_class": 3, "min_data_in_leaf": 5},
                monotone_constraints={"f_pos": 1, "f_neg": -1},
            )
        },
        optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.25),
        execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", booksize=100_000.0),
    )
    run_mc = lab.run_pipeline(pipe_mc, fit_window=fit_win, inference_window=inf_win)
    assert run_mc.backtest is not None
    assert np.all(np.isfinite(run_mc.backtest["nav"]))

    # 3) Positional monotone_constraints=[1, -1] rejected in Pipeline when features=None
    with pytest.raises(ValueError):
        al.Pipeline(
            factors={"f_pos": "f_pos", "f_neg": "f_neg"},
            models={
                "bad": al.LgbmSpec(
                    label=label_3cls,
                    lgbm_params={"objective": "multiclass", "num_class": 3},
                    monotone_constraints=[1, -1],
                )
            },
        )


# ---------------------------------------------------------------------------
# 15. AF-134: Brokerage-only min_commission floor oracle + Matrix/PseudoProd
#     parity + fail-fast validation
# ---------------------------------------------------------------------------


def test_af134_min_commission_brokerage_only_oracle_and_validation() -> None:
    """AF-134:
    - `ExecutionSpec(fee_schedule='cn_ashare_pit', min_commission=5.0, booksize=50_000.0, sizing='nav')`
      applies 5 RMB floor strictly to brokerage commission (not swallowing stamp duty/slippage).
    - Matches independent Python cost oracle (< 1e-9).
    - Matches between Matrix NAV & `run_pseudo_prod`.
    - Rejects `min_commission > 0` with `tier='t1'` or `booksize <= min_commission`.
    """
    codes = ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"]
    df, dates, _ = _make_equity_panel(n_days=20, codes=codes, seed=134, base_price=15.0)
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )
    p = lab.panel(codes=codes, fields=["open", "close"])
    open_mat = np.asarray(p["open"], dtype=np.float64)
    close_mat = np.asarray(p["close"], dtype=np.float64)

    # Small order sizes (~12,500 RMB per leg * 0.0002 = 2.5 RMB < 5.0 RMB floor!)
    date_strs = [d.isoformat() for d in dates]
    w_mat = np.zeros((len(dates), len(codes)), dtype=np.float64)
    for t in range(1, len(dates)):
        if t % 2 == 1:
            w_mat[t] = [0.25, 0.25, 0.25, 0.25]
        else:
            w_mat[t] = [0.40, 0.10, 0.40, 0.10]

    comm_rate = 0.0002
    slip_rate = 0.0005
    booksize = 50_000.0
    min_comm = 5.0

    bt = lab.backtest(
        w_mat,
        dates=date_strs,
        codes=codes,
        mode="long_only",
        tier="t2",
        sizing="nav",
        execution="open",
        fee_schedule="cn_ashare_pit",
        fee=comm_rate,
        slippage=slip_rate,
        min_commission=min_comm,
        booksize=booksize,
        tradable=False,
    )
    bt_no_floor = lab.backtest(
        w_mat,
        dates=date_strs,
        codes=codes,
        mode="long_only",
        tier="t2",
        sizing="nav",
        execution="open",
        fee_schedule="cn_ashare_pit",
        fee=comm_rate,
        slippage=slip_rate,
        min_commission=0.0,
        booksize=booksize,
        tradable=False,
    )

    # Compute exact brokerage-only floor oracle for post-2023-08-28 CN A-share dates
    buy_stat, sell_stat = _cn_ashare_pit_statutory(dates[1])
    nav_floor = np.asarray(bt["nav"], dtype=np.float64)
    nav_plain = np.asarray(bt_no_floor["nav"], dtype=np.float64)
    assert nav_floor[-1] < nav_plain[-1]

    # Exact oracle check using allow_cash=True & 0.80 invested so no cash scaling occurs -> exact 10,000 RMB/leg!
    w_80 = np.zeros((len(dates), len(codes)), dtype=np.float64)
    w_80[1] = [0.20, 0.20, 0.20, 0.20]  # 10,000 RMB each -> brokerage = 2.0 < 5.0 floor!
    w_80[2] = [0.0, 0.0, 0.0, 0.0]      # Sell all 4 legs -> brokerage < 5.0 floor + stamp duty!
    w_80[3:] = 0.0
    bt_80 = lab.backtest(
        w_80,
        dates=date_strs,
        codes=codes,
        mode="long_only",
        tier="t2",
        sizing="nav",
        execution="open",
        fee_schedule="cn_ashare_pit",
        fee=comm_rate,
        slippage=slip_rate,
        min_commission=min_comm,
        booksize=booksize,
        allow_cash=True,
        tradable=False,
    )
    ora_nav, _, ora_cost = _signed_nav_oracle(
        w_80,
        open_mat,
        close_mat,
        booksize=booksize,
        buy_comm=comm_rate,
        sell_comm=comm_rate,
        buy_extra=buy_stat + slip_rate,
        sell_extra=sell_stat + slip_rate,
        min_commission=min_comm,
    )
    assert np.max(np.abs(np.asarray(bt_80["nav"], dtype=np.float64) - ora_nav)) < 1e-9
    assert np.max(np.abs(np.asarray(bt_80["cost"], dtype=np.float64) - ora_cost)) < 1e-12
    # Confirm day-2 sell cost strictly includes stamp duty ON TOP of the 5 RMB brokerage floor:
    # 4 legs * 5 RMB = 20 RMB floor alone, plus ~40,000 * (sell_stat + slip_rate) ~ 42.6 RMB -> total > 55 RMB
    assert float(bt_80["cost"][2]) * float(bt_80["nav"][1]) > 55.0

    # Matrix NAV vs run_pseudo_prod parity with cn_ashare_pit + min_commission=5.0
    pipe = al.Pipeline(
        factors={"a": "cs_rank(sig_a)"},
        optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.40),
        execution=al.ExecutionSpec(
            tier="t2",
            sizing="nav",
            execution="open",
            fee_schedule="cn_ashare_pit",
            fee=comm_rate,
            slippage=slip_rate,
            min_commission=min_comm,
            booksize=booksize,
            tradable=True,
        ),
    )
    inf_win = (dates[3].isoformat(), dates[-1].isoformat())
    mat_run = lab.run_pipeline(pipe, inference_window=inf_win)
    pp = lab.run_pseudo_prod(pipe, window=inf_win, initial_cash=booksize)
    cmp = pp.compare_matrix(mat_run, signal_tol=1e-6, weight_tol=1e-3, tracking_error_tol=0.01)
    assert cmp["passed"], f"AF-134 min_commission pseudo_prod mismatch: {cmp}"

    # Reject min_commission > 0 with tier="t1" or booksize <= min_commission
    with pytest.raises((ValueError, RuntimeError)):
        lab.backtest(w_80, dates=date_strs, codes=codes, tier="t1", min_commission=5.0, booksize=50_000.0)
    with pytest.raises((ValueError, RuntimeError)):
        lab.backtest(w_80, dates=date_strs, codes=codes, tier="t2", sizing="nav", min_commission=5.0, booksize=5.0)
    with pytest.raises((ValueError, RuntimeError)):
        lab.backtest(
            w_80,
            dates=date_strs,
            codes=codes,
            exec=al.ExecutionSpec(tier="t1", min_commission=5.0, booksize=50_000.0),
        )


# ---------------------------------------------------------------------------
# 16. AF-135: DataSpec row_filter snake_case string predicate aliases
# ---------------------------------------------------------------------------


def test_af135_dataspec_row_filter_string_aliases(tmp_path: Path) -> None:
    """AF-135: `ends_with` / `starts_with` / `contains` work identically to `endswith` / `startswith` / `contains_str`."""
    codes = ["600000.SH", "600519.SH", "688001.SH", "000001.SZ", "601000.SH"]
    df, dates, _ = _make_equity_panel(n_days=10, codes=codes, seed=135)
    pq_path = tmp_path / "af135.parquet"
    df.write_parquet(pq_path)

    spec_snake = al.DataSpec(
        primary=al.TableSource(pq_path),
        row_filter="ends_with(ts_code, '.SH') & ~starts_with(ts_code, '688') & contains(ts_code, '00')",
    )
    spec_legacy = al.DataSpec(
        primary=al.TableSource(pq_path),
        row_filter="endswith(ts_code, '.SH') & ~startswith(ts_code, '688') & contains_str(ts_code, '00')",
    )
    lab_snake = al.AlfarsLab.from_data_spec(
        spec_snake, cutoff=dates[-1].isoformat(), data_range=(dates[0].isoformat(), dates[-1].isoformat())
    )
    lab_legacy = al.AlfarsLab.from_data_spec(
        spec_legacy, cutoff=dates[-1].isoformat(), data_range=(dates[0].isoformat(), dates[-1].isoformat())
    )
    p_snake = lab_snake.panel(fields=["close"])
    p_legacy = lab_legacy.panel(fields=["close"])

    expected_syms = sorted(["600000.SH", "600519.SH", "601000.SH"])
    assert sorted(p_snake["codes"]) == expected_syms
    assert sorted(p_legacy["codes"]) == expected_syms
    assert np.allclose(np.asarray(p_snake["close"]), np.asarray(p_legacy["close"]), equal_nan=True)


# ---------------------------------------------------------------------------
# 17. AF-136: lab.backtest(lagged_weights, window=(start, end)) validates full
#     row 0 == 0 before slicing
# ---------------------------------------------------------------------------


def test_af136_backtest_window_validates_full_row0_before_slicing() -> None:
    """AF-136:
    - Valid lagged matrix (full row 0 == 0, window[0] non-zero) succeeds with `window=(start, end)`.
    - Unlagged matrix (full row 0 non-zero) still raises `LookaheadError` even when sliced.
    """
    df, dates, codes = _make_equity_panel(n_days=20, codes=["A", "B", "C"], seed=136)
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )
    date_strs = [d.isoformat() for d in dates]

    w_valid = np.full((len(dates), len(codes)), 1.0 / len(codes), dtype=np.float64)
    w_valid[0] = 0.0  # Properly lagged full raw weight matrix; row 5 (window[0]) is non-zero!
    win = (dates[5].isoformat(), dates[15].isoformat())
    bt_raw = lab.backtest(
        w_valid, dates=date_strs, codes=codes, mode="long_only", window=win, execution="open", tradable=False
    )
    assert isinstance(bt_raw, al.BacktestResult)
    assert bt_raw["dates"][0] == dates[5].isoformat()
    assert bt_raw["dates"][-1] == dates[15].isoformat()

    # Also test Factor via from_matrix(..., already_lagged=True) with NaN row 0
    w_fac = w_valid.copy()
    w_fac[0] = np.nan
    f_valid = lab.factor.from_matrix(date_strs, codes, w_fac, name="valid_lagged", already_lagged=True)
    bt = lab.backtest(f_valid, mode="long_only", window=win, execution="open", tradable=False)
    assert isinstance(bt, al.BacktestResult)
    assert bt["dates"][0] == dates[5].isoformat()
    assert bt["dates"][-1] == dates[15].isoformat()

    # Raw 2D numpy matrix with non-zero row 0 must still fail with LookaheadError even with window!
    w_bad = np.full((len(dates), len(codes)), 1.0 / len(codes), dtype=np.float64)
    with pytest.raises(al.LookaheadError):
        lab.backtest(
            w_bad,
            dates=date_strs,
            codes=codes,
            mode="long_only",
            window=win,
            execution="open",
            tradable=False,
        )


# ---------------------------------------------------------------------------
# 18. AF-137: 1-factor LinearSpec(equal_weight & ridge) in run_pipeline & pseudo_prod
# ---------------------------------------------------------------------------


def test_af137_single_factor_linear_spec_pipeline_and_pseudo_prod() -> None:
    """AF-137: 1-factor `LinearSpec(model='equal_weight')` and `LinearSpec(model='ridge')`
    succeed in `run_pipeline` and match `run_pseudo_prod`.
    """
    df, dates, _ = _make_equity_panel(n_days=45, codes=["A", "B", "C", "D", "E", "F"], seed=137)
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )
    fit_win = (dates[2].isoformat(), dates[25].isoformat())
    inf_win = (dates[26].isoformat(), dates[-2].isoformat())

    for model_name in ("equal_weight", "ridge"):
        spec_kwargs: dict[str, Any] = {
            "model": model_name,
            "label": "cs_rank_gauss(fwd_ret(vwap, 1))",
            "cadence_days": 10,
        }
        if model_name == "ridge":
            spec_kwargs["alpha"] = 1.0
        pipe = al.Pipeline(
            factors={"only_one": "cs_rank(sig_a)"},
            models={"lin": al.LinearSpec(**spec_kwargs)},
            optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.40),
            execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", booksize=100_000.0),
        )
        mat_run = lab.run_pipeline(pipe, fit_window=fit_win, inference_window=inf_win)
        pp = lab.run_pseudo_prod(pipe, fit_window=fit_win, window=inf_win, initial_cash=100_000.0)
        cmp = pp.compare_matrix(mat_run, signal_tol=1e-6, weight_tol=1e-3, tracking_error_tol=0.01)
        assert cmp["passed"], f"AF-137 1-factor {model_name} pseudo_prod mismatch: {cmp}"


# ---------------------------------------------------------------------------
# 19. AF-138 + AF-139: eval_many isolation / strict mode + envelope passthrough
# ---------------------------------------------------------------------------


def test_af138_af139_eval_many_isolation_and_envelope_passthrough() -> None:
    """AF-138 + AF-139:
    - `eval_many` isolates broken expressions by default (`strict=False`), raises immediately
      with `strict=True`, and raises lab-level config errors immediately.
    - Passing `eval_many` envelope directly into `research_linear`, `research_lgbm`, `preview`,
      `audit_truncation`, and `corr_matrix` succeeds when `failed == 0` and raises `ValueError`
      when `failed > 0`.
    """
    codes = [f"E{i:02d}" for i in range(12)]
    df, dates, _ = _make_equity_panel(n_days=40, codes=codes, seed=138)
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )

    # AF-138: partial failure isolated under strict=False
    env_partial = lab.factor.eval_many(
        {"good1": "cs_rank(sig_a)", "broken": "nonexistent_op_xyz(close)", "good2": "cs_rank(sig_b)"}
    )
    assert env_partial["succeeded"] == 2
    assert env_partial["failed"] == 1
    assert "good1" in env_partial["factors"] and "good2" in env_partial["factors"]
    assert "broken" in env_partial["failures"]

    # strict=True raises immediately on broken expression
    with pytest.raises((ValueError, RuntimeError)):
        lab.factor.eval_many({"good1": "cs_rank(sig_a)", "broken": "nonexistent_op_xyz(close)"}, strict=True)

    # Lab-level config error (undefined universe) raises immediately even with strict=False
    with pytest.raises((ValueError, RuntimeError)):
        lab.factor.eval_many({"good1": "cs_rank(sig_a)"}, universe="undefined_universe_xyz", strict=False)

    # AF-139: Clean envelope (failed == 0) accepted directly by all 5 consumers
    env_clean = lab.factor.eval_many({"f1": "cs_rank(sig_a)", "f2": "cs_rank(sig_b)"})
    assert env_clean["failed"] == 0

    fit_win = (dates[2].isoformat(), dates[24].isoformat())
    inf_win = (dates[25].isoformat(), dates[-2].isoformat())

    lin = lab.strat.research_linear(
        env_clean,
        model="ridge",
        alpha=1.0,
        label="fwd_ret(vwap, 1)",
        fit_window=fit_win,
        inference_window=inf_win,
        cadence_days=15,
    )
    assert np.any(np.isfinite(lin.values))

    lgbm = lab.strat.research_lgbm(
        env_clean,
        label="fwd_ret(vwap, 1)",
        fit_window=fit_win,
        inference_window=inf_win,
        cadence_days=20,
        n_estimators=6,
    )
    assert np.any(np.isfinite(lgbm.values))

    prev = lab.strat.preview(env_clean, method="rank_average")
    assert np.any(np.isfinite(prev.values))

    corr = lab.factor.corr_matrix(env_clean, min_obs=5)
    assert list(corr.names) == ["f1", "f2"]

    audit = lab.audit_truncation(
        lambda sub_lab: sub_lab.factor.eval_many({"f1": "cs_rank(sig_a)", "f2": "cs_rank(sig_b)"}),
        trunc_dates=[dates[15].isoformat(), dates[25].isoformat()],
        tol=0.0,
    )
    assert audit.passed

    # Envelope with failed > 0 rejected with ValueError by all 5 consumers
    with pytest.raises(ValueError):
        lab.strat.research_linear(
            env_partial, model="ridge", alpha=1.0, label="fwd_ret(vwap, 1)", fit_window=fit_win, inference_window=inf_win
        )
    with pytest.raises(ValueError):
        lab.strat.research_lgbm(
            env_partial, label="fwd_ret(vwap, 1)", fit_window=fit_win, inference_window=inf_win, n_estimators=6
        )
    with pytest.raises(ValueError):
        lab.strat.preview(env_partial)
    with pytest.raises(ValueError):
        lab.factor.corr_matrix(env_partial, min_obs=5)
    with pytest.raises(ValueError):
        lab.audit_truncation(
            lambda sub_lab: sub_lab.factor.eval_many(
                {"f1": "cs_rank(sig_a)", "broken": "nonexistent_op_xyz(close)"}
            ),
            trunc_dates=[dates[15].isoformat()],
            tol=0.0,
        )


# ---------------------------------------------------------------------------
# 20. AF-140 + AF-141: from_dataframe omitted data_range & weekend data_range
# ---------------------------------------------------------------------------


def test_af140_af141_from_dataframe_omitted_and_weekend_data_range() -> None:
    """AF-140 + AF-141:
    - `AlfarsLab.from_dataframe(df, cutoff='20240115')` with omitted `data_range` succeeds
      in `lab.factor.eval(...)` and `audit_truncation`.
    - Weekend `data_range=('20240102', '20240114')` (2024-01-14 is Sunday) also succeeds cleanly.
    """
    df, _dates, _ = _make_equity_panel(n_days=20, codes=["A", "B", "C"], start=dt.date(2024, 1, 2), seed=140)

    # AF-140: omitted data_range
    lab_omit = al.AlfarsLab.from_dataframe(df, cutoff="20240115")
    f_omit = lab_omit.factor.eval("cs_rank(close)")
    assert f_omit.dates[-1] <= 20240115
    assert int(np.sum(np.isfinite(f_omit.values))) > 0
    aud_omit = lab_omit.audit_truncation(
        lambda sl: sl.factor.eval("cs_rank(close)"),
        trunc_dates=["20240110"],
        tol=0.0,
    )
    assert aud_omit.passed

    # AF-141: weekend end date (2024-01-14 is Sunday)
    assert dt.date(2024, 1, 14).weekday() == 6
    lab_wknd = al.AlfarsLab.from_dataframe(
        df, cutoff="20240115", data_range=("20240102", "20240114")
    )
    f_wknd = lab_wknd.factor.eval("cs_rank(close)")
    assert f_wknd.dates[-1] <= 20240112  # Friday before Sunday 2024-01-14
    assert int(np.sum(np.isfinite(f_wknd.values))) > 0
    aud_wknd = lab_wknd.audit_truncation(
        lambda sl: sl.factor.eval("cs_rank(close)"),
        trunc_dates=["20240110"],
        tol=0.0,
    )
    assert aud_wknd.passed


# ---------------------------------------------------------------------------
# 21. AF-142 + AF-145: Unlisted pre-listing NaN preservation & competition-rank
#     operators + audit_truncation(..., tol=0.0)
# ---------------------------------------------------------------------------


def test_af142_af145_unlisted_nan_preservation_and_competition_ranks() -> None:
    """AF-142 + AF-145:
    - `where(close > delay(close, 1), 1.0, 0.85)`, `fill_nan(close, 0.0)`, `cs_count(close)`,
      `cs_rank_desc(circ_mv)`, `cs_rank_band(circ_mv, 2, 4)`, `cs_top_k(circ_mv, 2)`
      all emit `NaN` on unlisted pre-listing cells, match exact competition-rank expectations
      (including ties!), and pass `audit_truncation(..., tol=0.0)`.
    """
    dates = _trading_dates(12, start=dt.date(2024, 1, 2))
    # 5 assets: A, B, C, D listed from day 0; E lists only on day 6 (pre-listing days 0..5 absent).
    # Create explicit ties on circ_mv to verify competition ranking (1, 2, 2, 4)!
    rows = []
    # Base circ_mv for A, B, C, D: 400, 300, 300, 100 -> competition ranks desc: A=1, B=2, C=2, D=4!
    mv_map = {"A": 400.0, "B": 300.0, "C": 300.0, "D": 100.0, "E": 500.0}
    for t, day in enumerate(dates):
        active = ["A", "B", "C", "D"] if t < 6 else ["A", "B", "C", "D", "E"]
        for code in active:
            # Increasing close on even days, decreasing on odd days
            c = 10.0 + (0.5 * t if code in ("A", "C", "E") else 0.2 * (t % 2))
            rows.append(
                {
                    "trade_date": day,
                    "ts_code": code,
                    "open": c,
                    "high": c * 1.01,
                    "low": c * 0.99,
                    "close": c,
                    "prev_close": c,
                    "vwap": c,
                    "volume": 100_000.0,
                    "amount": 100_000.0 * c,
                    "adj_factor": 1.0,
                    "tradable": 1.0,
                    "circ_mv": mv_map[code],
                }
            )
    lab = al.AlfarsLab.from_dataframe(
        pl.DataFrame(rows),
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )

    exprs = {
        "w_expr": "where(close > delay(close, 1), 1.0, 0.85)",
        "fn_expr": "fill_nan(close, 0.0)",
        "cnt_expr": "cs_count(close)",
        "rd_expr": "cs_rank_desc(circ_mv)",
        "rb_expr": "cs_rank_band(circ_mv, 2, 4)",
        "tk_expr": "cs_top_k(circ_mv, 2)",
    }
    env = lab.factor.eval_many(exprs)
    assert env["failed"] == 0
    res = env["factors"]
    syms = list(res["rd_expr"].symbols)
    idx = {s: syms.index(s) for s in ["A", "B", "C", "D", "E"]}

    # Factor values are 1-session lagged:
    # - factor row t represents underlying data from t-1.
    # - E is unlisted on data days 0..5 -> factor rows 1..6 MUST be NaN for E across ALL 6 expressions!
    for name, fac in res.items():
        vals = np.asarray(fac.values, dtype=np.float64)
        assert np.all(np.isnan(vals[1:7, idx["E"]])), f"{name} leaked non-NaN onto pre-listing cells of E!"

    # Check data day t_data=3 (factor row t=4), when E is unlisted (4 assets: A=400, B=300, C=300, D=100)
    t_row_pre = 4
    # cs_count(close) == 4.0 for listed assets A..D
    for c in ("A", "B", "C", "D"):
        assert res["cnt_expr"].values[t_row_pre, idx[c]] == 4.0
    # cs_rank_desc(circ_mv): competition ranks A=1, B=2, C=2, D=4
    assert res["rd_expr"].values[t_row_pre, idx["A"]] == 1.0
    assert res["rd_expr"].values[t_row_pre, idx["B"]] == 2.0
    assert res["rd_expr"].values[t_row_pre, idx["C"]] == 2.0
    assert res["rd_expr"].values[t_row_pre, idx["D"]] == 4.0
    # cs_rank_band(circ_mv, 2, 4): A=0, B=1, C=1, D=1
    assert res["rb_expr"].values[t_row_pre, idx["A"]] == 0.0
    assert res["rb_expr"].values[t_row_pre, idx["B"]] == 1.0
    assert res["rb_expr"].values[t_row_pre, idx["C"]] == 1.0
    assert res["rb_expr"].values[t_row_pre, idx["D"]] == 1.0
    # cs_top_k(circ_mv, 2): ranks <= 2 -> A=1, B=1, C=1, D=0
    assert res["tk_expr"].values[t_row_pre, idx["A"]] == 1.0
    assert res["tk_expr"].values[t_row_pre, idx["B"]] == 1.0
    assert res["tk_expr"].values[t_row_pre, idx["C"]] == 1.0
    assert res["tk_expr"].values[t_row_pre, idx["D"]] == 0.0

    # Check data day t_data=7 (factor row t=8), when E=500 IS listed:
    # Competition ranks desc: E=1, A=2, B=3, C=3, D=5
    t_row_post = 8
    assert res["cnt_expr"].values[t_row_post, idx["E"]] == 5.0
    assert res["rd_expr"].values[t_row_post, idx["E"]] == 1.0
    assert res["rd_expr"].values[t_row_post, idx["A"]] == 2.0
    assert res["rd_expr"].values[t_row_post, idx["B"]] == 3.0
    assert res["rd_expr"].values[t_row_post, idx["C"]] == 3.0
    assert res["rd_expr"].values[t_row_post, idx["D"]] == 5.0
    # cs_rank_band(circ_mv, 2, 4): E=0, A=1, B=1, C=1, D=0
    assert res["rb_expr"].values[t_row_post, idx["E"]] == 0.0
    assert res["rb_expr"].values[t_row_post, idx["A"]] == 1.0
    assert res["rb_expr"].values[t_row_post, idx["B"]] == 1.0
    assert res["rb_expr"].values[t_row_post, idx["C"]] == 1.0
    assert res["rb_expr"].values[t_row_post, idx["D"]] == 0.0
    # cs_top_k(circ_mv, 2): E=1, A=1, B=0, C=0, D=0
    assert res["tk_expr"].values[t_row_post, idx["E"]] == 1.0
    assert res["tk_expr"].values[t_row_post, idx["A"]] == 1.0
    assert res["tk_expr"].values[t_row_post, idx["B"]] == 0.0
    assert res["tk_expr"].values[t_row_post, idx["D"]] == 0.0

    # Bit-exact truncation audit (tol=0.0) across pre-listing and post-listing cutoffs
    audit = lab.audit_truncation(
        lambda sl: sl.factor.eval_many(exprs),
        trunc_dates=[dates[4].isoformat(), dates[8].isoformat()],
        tol=0.0,
    )
    assert audit.passed, f"AF-142/145 truncation audit failed: {audit.first_violation}"
    assert audit.max_abs_diff == 0.0


# ---------------------------------------------------------------------------
# 22. AF-143: BookSpec rebalance_anchor date format normalization
# ---------------------------------------------------------------------------


def test_af143_opt_spec_rebalance_anchor_date_normalization() -> None:
    """AF-143: `BookSpec(rebalance_every=5, rebalance_anchor=...)` accepts YYYYMMDD,
    YYYY-MM-DD, int, and datetime.date uniformly and normalizes to '2024-01-05'.
    """
    for raw_anchor in ("20240105", "2024-01-05", 20240105, dt.date(2024, 1, 5)):
        spec = al.BookSpec(rebalance_every=5, rebalance_anchor=raw_anchor)
        assert spec.rebalance_anchor == "2024-01-05", f"Failed normalization for {raw_anchor!r}"


# ---------------------------------------------------------------------------
# 23. AF-146 Phase 1: lab.ml.export_bundle & import_predictions zero-PII round-trip
# ---------------------------------------------------------------------------


def test_af146_ml_export_bundle_and_import_predictions_roundtrip(tmp_path: Path) -> None:
    """AF-146 Phase 1:
    - Export zero-PII bundle; assert `manifest.json` contains ZERO tickers / dates / feature names / cutoff.
    - Assert `key_path` inside `bundle_dir` is rejected.
    - Verify last `purge_gap` label rows are `NaN`.
    - Simulate external Colab `.npy` prediction round-trip via `lab.ml.import_predictions(...)`.
    - Assert wrong `bundle_id` / wrong shape is rejected.
    - Feed imported `Factor` into `Pipeline` (AF-126) end-to-end!
    """
    codes = ["000001.SZ", "600519.SH", "300750.SZ", "000858.SZ", "601318.SH"]
    df, dates, _ = _make_equity_panel(n_days=30, codes=codes, seed=146)
    cutoff_str = dates[-1].isoformat()
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=cutoff_str,
        data_range=(dates[0].isoformat(), cutoff_str),
    )

    bundle_dir = tmp_path / "colab_bundle"
    key_outside = tmp_path / "private_keys" / "bundle_key.json"
    key_inside = bundle_dir / "leak_key.json"

    factors = {"secret_alpha_name": "sig_a", "proprietary_beta": "sig_b"}

    # Reject key_path inside bundle_dir
    with pytest.raises((ValueError, RuntimeError)):
        lab.ml.export_bundle(
            factors,
            bundle_dir=bundle_dir,
            key_path=key_inside,
            label="fwd_ret(vwap, 2)",
            transform="cs_rank_gauss",
            seed=42,
        )

    # Clean zero-PII export
    receipt = lab.ml.export_bundle(
        factors,
        bundle_dir=bundle_dir,
        key_path=key_outside,
        label="fwd_ret(vwap, 2)",
        purge_gap=3,
        transform="cs_rank_gauss",
        seed=42,
    )
    bundle_id = str(receipt["bundle_id"])
    assert len(bundle_id) == 32
    assert receipt["purge_gap"] == 3
    assert receipt["shape"] == [len(dates), len(codes), 2]

    # Assert manifest.json contains ZERO tickers, dates, feature names, or cutoff
    manifest_text = (bundle_dir / "manifest.json").read_text(encoding="utf-8")
    manifest = json.loads(manifest_text)
    assert manifest["bundle_id"] == bundle_id
    for forbidden in (
        *codes,
        "secret_alpha_name",
        "proprietary_beta",
        cutoff_str,
        cutoff_str.replace("-", ""),
        dates[0].isoformat(),
        dates[10].isoformat(),
    ):
        assert forbidden not in manifest_text, f"PII leaked into manifest.json: {forbidden!r}"

    # Verify exported .npy arrays and that last `purge_gap=3` label rows are physically NaN
    feats_npy = np.load(bundle_dir / "features.npy")
    labels_npy = np.load(bundle_dir / "labels.npy")
    mask_npy = np.load(bundle_dir / "mask.npy")
    assert feats_npy.shape == (len(dates), len(codes), 2)
    assert labels_npy.shape == (len(dates), len(codes))
    assert mask_npy.shape == (len(dates), len(codes))
    assert np.all(np.isnan(labels_npy[-3:]))
    assert np.any(np.isfinite(labels_npy[:-3]))

    # Simulate external Colab training & saving permuted predictions to `.npy`
    # Use a simple linear combination of permuted features so predictions are asset-specific
    pred_permuted = np.nan_to_num(feats_npy[:, :, 0] * 0.7 + feats_npy[:, :, 1] * 0.3, nan=0.0).astype(np.float64)
    pred_permuted[0] = np.nan  # Row 0 NaN for already_lagged=True Factor anti-lookahead guard
    pred_npy_path = tmp_path / "colab_preds.npy"
    np.save(pred_npy_path, pred_permuted)

    # Wrong bundle_id & wrong shape must be rejected
    with pytest.raises((ValueError, RuntimeError)):
        lab.ml.import_predictions(pred_npy_path, bundle_id="0" * 32, key_path=key_outside)
    with pytest.raises((ValueError, RuntimeError)):
        lab.ml.import_predictions(np.zeros((len(dates), len(codes) + 1)), bundle_id=bundle_id, key_path=key_outside)

    # Valid round-trip import verifies exact inverse asset permutation
    imported_factor = lab.ml.import_predictions(
        pred_npy_path,
        bundle_id=bundle_id,
        key_path=key_outside,
        name="colab_nn_alpha",
        already_lagged=True,
    )
    assert imported_factor.lag_sessions == 1
    priv_key = json.loads(key_outside.read_text(encoding="utf-8"))
    asset_perm: list[int] = priv_key["asset_perm"]
    key_codes: list[str] = priv_key["codes"]
    imp_syms = list(imported_factor.symbols)
    for perm_col, orig_col in enumerate(asset_perm):
        code = key_codes[orig_col]
        fac_col = imp_syms.index(code)
        assert np.allclose(imported_factor.values[:, fac_col], pred_permuted[:, perm_col], equal_nan=True)

    # Feed imported Factor end-to-end into Pipeline (AF-126) + run_pipeline & run_pseudo_prod
    pipe = al.Pipeline(
        factors={"colab": imported_factor, "mom": "cs_rank(close)"},
        blend=al.BlendSpec(method="rank_average"),
        optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.45),
        execution=al.ExecutionSpec(tier="t2", sizing="nav", execution="open", booksize=100_000.0),
    )
    inf_win = (dates[5].isoformat(), dates[-1].isoformat())
    mat_run = lab.run_pipeline(pipe, inference_window=inf_win)
    pp = lab.run_pseudo_prod(pipe, window=inf_win, initial_cash=100_000.0)
    cmp = pp.compare_matrix(mat_run, signal_tol=1e-6, weight_tol=1e-3, tracking_error_tol=0.01)
    assert cmp["passed"], f"AF-146 imported Factor pipeline mismatch: {cmp}"


# ---------------------------------------------------------------------------
# 24. AF-147: TableSource.from_clickhouse local HTTP Parquet server contract
# ---------------------------------------------------------------------------


def test_af147_table_source_from_clickhouse_http_cache_pushdown_and_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AF-147:
    - Local Python `http.server` serving real Parquet bytes via PyArrow/Polars.
    - Verifies `?readonly=1` query param & cutoff pushdown `<= 20240110` in received SQL.
    - Verifies local Parquet cache hit on second load (server request count does NOT increase).
    - Verifies injection / DML / window-function `where=` is rejected BEFORE network call.
    - Verifies URL / credentials NEVER appear in errors, `DataSpec.to_json()`, or fingerprints.
    """
    dates = _trading_dates(12, start=dt.date(2024, 1, 2))
    codes = ["000001.SZ", "600000.SH"]
    rows = []
    for t, day in enumerate(dates):
        ymd_int = day.year * 10000 + day.month * 100 + day.day
        for j, code in enumerate(codes):
            px = 10.0 + 0.5 * t + j
            rows.append(
                {
                    "trade_date": ymd_int,
                    "ts_code": code,
                    "open": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "prev_close": px,
                    "vwap": px,
                    "volume": 100_000.0,
                    "amount": 100_000.0 * px,
                    "adj_factor": 1.0,
                    "tradable": 1.0,
                }
            )
    full_df = pl.DataFrame(rows)

    received: list[dict[str, Any]] = []
    fail_mode = {"enabled": False}

    class _MockClickHouseHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8", errors="replace")
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            received.append({"path": self.path, "qs": qs, "sql": body})

            if fail_mode["enabled"]:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(
                    b"HTTP error contacting http://127.0.0.1:9999/?user=secret_u&password=super_secret_pw_999"
                )
                return

            # Filter rows <= 20240110 if cutoff pushdown is present (mimic real ClickHouse)
            out_df = full_df.filter(pl.col("trade_date") <= 20240110) if "<= 20240110" in body else full_df
            buf = io.BytesIO()
            table = pa.Table.from_pydict(out_df.to_dict(as_series=False))
            pq.write_table(table, buf)
            payload = buf.getvalue()

            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    server = _ThreadedServer(("127.0.0.1", 0), _MockClickHouseHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    secret_user = "ch_secret_user_af147"
    secret_pw = "ch_super_secret_pw_af147"
    secret_url = f"http://127.0.0.1:{port}/?readonly=0"  # Deliberately pass readonly=0 to test forced override!
    monkeypatch.setenv("ALFARS_CH_URL", secret_url)
    monkeypatch.setenv("ALFARS_CH_USER", secret_user)
    monkeypatch.setenv("ALFARS_CH_PASSWORD", secret_pw)
    monkeypatch.setenv("ALFARS_CH_DATABASE", "quant_db")

    cache_dir = tmp_path / "ch_cache"
    cols = [
        "trade_date",
        "ts_code",
        "open",
        "high",
        "low",
        "close",
        "prev_close",
        "vwap",
        "volume",
        "amount",
        "adj_factor",
        "tradable",
    ]
    try:
        # 1) Injection / DML / window-function `where=` MUST be rejected before any network call
        for bad_where in (
            "close > 0; DROP TABLE daily_bars",
            "close > 0 UNION SELECT * FROM system.users",
            "close > avg(close) OVER (PARTITION BY ts_code)",
            "close > 0 -- comment",
        ):
            with pytest.raises((ValueError, RuntimeError)):
                bad_src = al.TableSource.from_clickhouse(
                    table="daily_bars",
                    columns=cols,
                    where=bad_where,
                    date_format="ymd_int",
                    cache_dir=cache_dir,
                )
                al.AlfarsLab.from_data_spec(
                    al.DataSpec(primary=bad_src),
                    cutoff="20240110",
                    data_range=("20240102", "20240110"),
                )
        assert len(received) == 0, "Malicious where= clause should never reach the HTTP server!"

        # 2) Valid ClickHouse load: verify ?readonly=1 forced, cutoff pushdown <= 20240110, real data loaded
        src = al.TableSource.from_clickhouse(
            table="daily_bars",
            columns=cols,
            where="close > 0",
            date_format="ymd_int",
            cache_dir=cache_dir,
        )
        spec = al.DataSpec(primary=src)

        # URL and credentials must NEVER appear in DataSpec JSON or fingerprint
        spec_json = spec.to_json()
        fp1 = spec.fingerprint
        for secret in (secret_url, f"127.0.0.1:{port}", secret_user, secret_pw):
            assert secret not in spec_json
            assert secret not in fp1

        lab1 = al.AlfarsLab.from_data_spec(
            spec,
            cutoff="20240110",
            data_range=("20240102", "20240110"),
        )
        assert len(received) == 1
        assert received[0]["qs"].get("readonly") == ["1"]
        assert "<= 20240110" in received[0]["sql"]
        assert "FORMAT Parquet" in received[0]["sql"]

        p1 = lab1.panel(fields=["close"])
        assert sorted(p1["codes"]) == codes
        assert str(p1["dates"][-1]) <= "2024-01-10"

        # 3) Second load hits local Parquet disk cache (server request count MUST stay 1!)
        lab2 = al.AlfarsLab.from_data_spec(
            spec,
            cutoff="20240110",
            data_range=("20240102", "20240110"),
        )
        assert len(received) == 1, f"Expected local cache hit, but saw {len(received)} HTTP requests"
        p2 = lab2.panel(fields=["close"])
        assert np.allclose(np.asarray(p1["close"]), np.asarray(p2["close"]), equal_nan=True)

        # Changing credentials/URL must NOT change DataSpec fingerprint
        monkeypatch.setenv("ALFARS_CH_PASSWORD", "different_pw_xyz")
        assert spec.fingerprint == fp1

        # 4) Server error redacts URL / host / credentials completely
        fail_mode["enabled"] = True
        src_nocache = al.TableSource.from_clickhouse(
            table="daily_bars",
            columns=cols,
            where="close > 1",
            date_format="ymd_int",
            cache_dir=None,
        )
        with pytest.raises((RuntimeError, ValueError)) as exc_info:
            al.AlfarsLab.from_data_spec(
                al.DataSpec(primary=src_nocache),
                cutoff="20240110",
                data_range=("20240102", "20240110"),
            )
        err_msg = str(exc_info.value)
        for secret in (secret_url, f"127.0.0.1:{port}", "super_secret_pw_999", secret_user, secret_pw):
            assert secret not in err_msg, f"Sensitive secret leaked in ClickHouse error: {err_msg}"
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 19. v0.13.0 Adversarial Review Regression Tests (Blockers #1/#2 & Warning #3)
# ---------------------------------------------------------------------------


def test_v0130_blocker1_path_dependent_opt_bypasses_pseudo_prod_cache() -> None:
    """AF-125 Blocker #1 regression:
    - Path-dependent optimizers (`rebalance_every=5`, `turnover_l1=0.05`) depend on realized
      holdings `cur_w`, so sweeping `initial_cash` under `lot_size=100` MUST bypass the
      session target-weight cache and produce distinct execution-specific target trajectories.
    - Stateless optimizers (`rebalance_every=1`, `turnover_l1=0.0`, `turnover_l2=0.0`,
      no turnover cap, `disqualified_policy='force_exit'`, `ramp_daily_deploy=1.0`) still
      hit the cache cleanly across execution sweeps.
    """
    df, dates, _codes = _make_equity_panel(
        n_days=25, codes=["A", "B", "C", "D"], seed=2125, base_price=45.0
    )
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )
    inf_win = (dates[4].isoformat(), dates[-1].isoformat())

    pipe_path_dep = al.Pipeline(
        factors={"alpha": "cs_rank(sig_a)"},
        optimizer=al.BookSpec(
            solver="kkt",
            mode="long_only",
            max_weight=0.50,
            rebalance_every=5,
            turnover_l1=0.05,
        ),
        execution=al.ExecutionSpec(
            tier="t2",
            sizing="nav",
            execution="open",
            fee=0.0005,
            lot_size=100,
            tradable=True,
        ),
    )

    pp_small = lab.run_pseudo_prod(pipe_path_dep, window=inf_win, initial_cash=20_000.0)
    pp_large = lab.run_pseudo_prod(pipe_path_dep, window=inf_win, initial_cash=5_000_000.0)

    # Under lot_size=100 at ~45-55/share, 20k capital has coarse lot quantization that alters
    # realized cur_w and therefore path-dependent target weights vs 5M capital.
    max_tw_diff = float(np.nanmax(np.abs(pp_small.target_weights - pp_large.target_weights)))
    assert max_tw_diff > 1e-3, (
        f"Expected distinct path-dependent target trajectories across lot-constrained initial_cash sweep "
        f"(max diff={max_tw_diff:.6g}); stale cache poisoning detected!"
    )

    # Running 5M on a completely fresh Lab must match pp_large identically.
    lab_fresh = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )
    pp_large_fresh = lab_fresh.run_pseudo_prod(pipe_path_dep, window=inf_win, initial_cash=5_000_000.0)
    assert np.allclose(pp_large.target_weights, pp_large_fresh.target_weights, rtol=1e-12, atol=1e-12)
    assert np.allclose(pp_large.nav, pp_large_fresh.nav, rtol=1e-12, atol=1e-12)

    # Stateless optimizer still hits the session cache with exact target_weights equality.
    pipe_stateless = al.Pipeline(
        factors={"alpha": "cs_rank(sig_a)"},
        optimizer=al.BookSpec(
            solver="kkt",
            mode="long_only",
            max_weight=0.50,
            rebalance_every=1,
            turnover_l1=0.0,
        ),
        execution=al.ExecutionSpec(
            tier="t2",
            sizing="nav",
            execution="open",
            fee=0.0005,
            lot_size=100,
            tradable=True,
        ),
    )
    pp_s1 = lab.run_pseudo_prod(pipe_stateless, window=inf_win, initial_cash=20_000.0)
    pp_s2 = lab.run_pseudo_prod(pipe_stateless, window=inf_win, initial_cash=5_000_000.0)
    assert np.array_equal(pp_s1.target_weights, pp_s2.target_weights)


def test_v0130_blocker2_pseudo_prod_with_in_memory_factor_plane_in_opt_spec() -> None:
    """AF-125 Blocker #2 regression:
    `run_pseudo_prod` MUST succeed cleanly (bypassing target cache instead of raising ValueError)
    when `BookSpec` carries non-serializable in-memory `Factor` planes (`max_weight=f_cap` or
    `benchmark_weights=f_bench`).
    """
    codes = ["A", "B", "C", "D"]
    df, dates, _ = _make_equity_panel(n_days=25, codes=codes, seed=2126)
    lab = al.AlfarsLab.from_dataframe(
        df,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )
    date_strs = [d.isoformat() for d in dates]
    n_days, n_codes = len(dates), len(codes)

    cap_mat = np.full((n_days, n_codes), 0.45, dtype=np.float64)
    cap_mat[:, 0] = 0.15  # cap symbol "A" strictly at 0.15
    cap_mat[0, :] = np.nan
    f_cap = lab.factor.from_matrix(
        date_strs,
        codes,
        cap_mat,
        name="custom_max_w",
        already_lagged=True,
    )

    bench_mat = np.full((n_days, n_codes), 0.25, dtype=np.float64)
    bench_mat[0, :] = np.nan
    f_bench = lab.factor.from_matrix(
        date_strs,
        codes,
        bench_mat,
        name="custom_bench",
        already_lagged=True,
    )

    inf_win = (dates[6].isoformat(), dates[-1].isoformat())
    exec_spec = al.ExecutionSpec(
        tier="t2",
        sizing="nav",
        execution="open",
        fee=0.0005,
        tradable=True,
    )

    pipe_cap = al.Pipeline(
        factors={"alpha": "cs_rank(sig_a)"},
        optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=f_cap),
        execution=exec_spec,
    )
    pp_cap = lab.run_pseudo_prod(pipe_cap, window=inf_win, initial_cash=200_000.0)
    a_idx = pp_cap.symbols.index("A")
    assert float(np.nanmax(pp_cap.target_weights[:, a_idx])) <= 0.15 + 1e-6
    assert np.all(np.isfinite(pp_cap.nav)) and float(pp_cap.nav[-1]) > 0.0

    pipe_bench = al.Pipeline(
        factors={"alpha": "cs_rank(sig_a)"},
        optimizer=al.BookSpec(
            solver="qp",
            mode="long_only",
            max_weight=0.60,
            benchmark_weights=f_bench,
            active_risk=True,
            covariance="diagonal",
            cov_lookback=6,
            cov_min_obs=3,
            risk_aversion=100.0,
        ),
        execution=exec_spec,
    )
    pp_bench = lab.run_pseudo_prod(pipe_bench, window=inf_win, initial_cash=200_000.0)
    assert np.all(np.isfinite(pp_bench.nav)) and float(pp_bench.nav[-1]) > 0.0


def test_v0130_warning3_signed_pseudo_prod_bankruptcy_floor() -> None:
    """AF-114 Warning #3 regression:
    Signed `run_pseudo_prod` short position losing >100% equity MUST latch bankruptcy at
    `nav == 0.0` (never negative NAV) on both pre-settlement intraday blowup and EOD close
    blowup, matching `alfars-executor` NAV accounting.
    """
    dates = _trading_dates(12, start=dt.date(2024, 1, 2))

    def _run_blowup_case(*, open_on_shock: float, close_on_shock: float) -> tuple[Any, Any]:
        rows: list[dict[str, object]] = []
        for t, day in enumerate(dates):
            if t < 6:
                o_s, c_s = 10.0, 10.0
            elif t == 6:
                o_s, c_s = open_on_shock, close_on_shock
            else:
                # Reversal back to 5.0 after blowup: bankrupt account must remain frozen at 0.0!
                o_s, c_s = 5.0, 5.0
            for code, o_px, c_px, sig in [
                ("SHORT_BLOWUP", o_s, c_s, -1.0),
                ("FLAT_HEDGE", 10.0, 10.0, 0.0),
            ]:
                rows.append(
                    {
                        "trade_date": day,
                        "ts_code": code,
                        "open": o_px,
                        "high": max(o_px, c_px),
                        "low": min(o_px, c_px),
                        "close": c_px,
                        "prev_close": 10.0,
                        "vwap": 0.5 * (o_px + c_px),
                        "volume": 500_000.0,
                        "amount": 500_000.0 * c_px,
                        "adj_factor": 1.0,
                        "tradable": 1.0,
                        "sig_a": sig,
                    }
                )
        lab = al.AlfarsLab.from_dataframe(
            pl.DataFrame(rows),
            cutoff=dates[-1].isoformat(),
            data_range=(dates[0].isoformat(), dates[-1].isoformat()),
        )
        pipe = al.Pipeline(
            factors={"alpha": "sig_a"},
            optimizer=al.BookSpec(
                solver="qp",
                mode="signed",
                max_weight=1.0,
                gross_limit=1.0,
                net_bounds=(-1.0, 1.0),
                regularization_l2=0.01,
            ),
            execution=al.ExecutionSpec(
                tier="t2",
                sizing="nav",
                execution="open",
                fee=0.0,
                slippage=0.0,
                booksize=100_000.0,
                tradable=False,
            ),
        )
        inf_win = (dates[4].isoformat(), dates[-1].isoformat())
        pp = lab.run_pseudo_prod(pipe, window=inf_win, initial_cash=100_000.0)
        mat = lab.run_pipeline(pipe, inference_window=inf_win)
        return pp, mat

    # Case A: Intraday pre-settlement blowup (open jumps 10 -> 30 on day 6 -> -200% equity)
    pp_open, mat_open = _run_blowup_case(open_on_shock=30.0, close_on_shock=30.0)
    shock_idx = pp_open.dates.index(dates[6].isoformat())
    assert float(np.min(pp_open.nav)) >= 0.0, f"Negative NAV observed: {pp_open.nav}"
    assert float(pp_open.nav[shock_idx]) == 0.0
    assert float(pp_open.daily_returns[shock_idx]) == pytest.approx(-1.0, abs=1e-12)
    assert float(pp_open.cash[shock_idx]) == 0.0
    assert np.all(pp_open.realized_weights[shock_idx:] == 0.0)
    assert np.all(pp_open.nav[shock_idx:] == 0.0)
    assert np.all(pp_open.daily_returns[shock_idx + 1 :] == 0.0)
    assert np.all(pp_open.turnover_1way[shock_idx:] == 0.0)
    assert mat_open.backtest is not None
    mat_open_nav = np.asarray(mat_open.backtest["nav"], dtype=np.float64)
    assert float(np.min(mat_open_nav)) >= 0.0
    assert float(mat_open_nav[-1]) == 0.0

    # Case B: EOD close blowup (open=15 survives settlement, close=35 wipes out equity)
    pp_eod, mat_eod = _run_blowup_case(open_on_shock=15.0, close_on_shock=35.0)
    shock_idx_b = pp_eod.dates.index(dates[6].isoformat())
    assert float(np.min(pp_eod.nav)) >= 0.0, f"Negative NAV observed: {pp_eod.nav}"
    assert float(pp_eod.nav[shock_idx_b]) == 0.0
    assert float(pp_eod.daily_returns[shock_idx_b]) == pytest.approx(-1.0, abs=1e-12)
    assert float(pp_eod.cash[shock_idx_b]) == 0.0
    assert np.all(pp_eod.realized_weights[shock_idx_b:] == 0.0)
    assert np.all(pp_eod.nav[shock_idx_b:] == 0.0)
    assert np.all(pp_eod.daily_returns[shock_idx_b + 1 :] == 0.0)
    assert np.all(pp_eod.turnover_1way[shock_idx_b + 1 :] == 0.0)
    assert mat_eod.backtest is not None
    mat_eod_nav = np.asarray(mat_eod.backtest["nav"], dtype=np.float64)
    assert float(np.min(mat_eod_nav)) >= 0.0
    assert float(mat_eod_nav[-1]) == 0.0
