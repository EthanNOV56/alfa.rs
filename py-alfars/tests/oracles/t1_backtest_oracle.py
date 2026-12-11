"""Independent pure-Python + NumPy reference oracle for `alfars-executor` (ADR-015).

Contract:
- Strictly ZERO imports from `alfars` and ZERO third-party ML/solver/dataframe dependencies
  (`scipy`, `pandas`, `vectorbt`, `sklearn`, `cvxpy`, `clarabel`, `lightgbm`) — pure Python
  stdlib (`collections`, `dataclasses`, `datetime`, `math`, `typing`) + `numpy` ONLY so this
  module executes hermetically inside minimal CI virtual environments under import blockers.
- Algorithmically independent reference implementations:
  1. `oracle_t1_nav`: explicit state-transition two-leg T+1 matrix NAV simulator with
     suspension-freeze carry, closed/unclosed span emission, and two-sided executed turnover.
  2. `oracle_cn_ashare_pit_rates`, `oracle_cn_cb_pit_rates`, `oracle_fill_cost`,
     `oracle_limit_thresholds`: pure `datetime.date` statutory fee regime and board/CB
     price-limit band reference tables covering every historical reform boundary.
  3. `oracle_simulate_nav_backtest`: independent daily compounding account simulator covering
     continuous & integer-lot (`floor`, IEEE half-away-from-zero `nearest`, `greedy_topup`),
     `sell_before_buy=True/False`, exact 16-iteration `(avail - S_fixed) / S_var` +
     smallest-order-drop `min_commission` solver, `sqrt_impact` slippage, signed shorting,
     contract multipliers, tradability masks, and absorbing bankruptcy floor.
  4. `oracle_snapshot_sweep` & `oracle_lob_fifo_replay`: independent `collections.deque`
     integer-tick (`round(price * 10_000)`) price-time FIFO MBO order book and multi-slice
     depth snapshot sweeper with tail-first lot/cash trimming and exact spread/impact bps
     attribution (`spread_bps + impact_bps == total_bps`).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import numpy as np

EPS: float = 1e-12
PRICE_TOL: float = 1e-9
PRICE_TICK_SCALE: float = 10_000.0
MAX_VWAP_SLICES: int = 8
OUR_ORDER_ID: int = (1 << 64) - 1


# ---------------------------------------------------------------------------
# Internal pure-stdlib helpers
# ---------------------------------------------------------------------------


def _half_away_from_zero(x: float) -> float:
    """IEEE-754 round-half-away-from-zero matching Rust `f64::round()` (never banker's round)."""
    if not math.isfinite(x):
        return x
    if x == 0.0:
        return 0.0
    return math.copysign(math.floor(abs(x) + 0.5), x)


def _to_date(value: date | int | str) -> date:
    if isinstance(value, bool):
        raise TypeError("bool is not a valid date")
    if isinstance(value, date):
        return value
    if isinstance(value, int):
        if not (10_000_000 <= value <= 99_999_999):
            raise ValueError(f"integer date must be YYYYMMDD, got {value}")
        return date(value // 10_000, (value // 100) % 100, value % 100)
    if isinstance(value, str):
        s = value.strip()
        if len(s) == 8 and s.isdigit():
            return date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        return date.fromisoformat(s)
    raise TypeError(f"unsupported date type: {type(value).__name__}")


def _price_to_ticks(price: float) -> int:
    if not math.isfinite(price) or price <= 0.0:
        return 0
    return int(_half_away_from_zero(price * PRICE_TICK_SCALE))


def _ticks_to_price(ticks: int) -> float:
    return float(ticks) / PRICE_TICK_SCALE


# ---------------------------------------------------------------------------
# Component 1: T+1 Matrix NAV & Suspension-Freeze Oracle
# ---------------------------------------------------------------------------


def oracle_t1_nav(
    weights: Sequence[Sequence[float]] | np.ndarray,
    exec_prices: Sequence[Sequence[float]] | np.ndarray,
    close_prices: Sequence[Sequence[float]] | np.ndarray,
    *,
    nav_mode: Literal["compound", "additive"] = "compound",
    capital: float = 1.0,
    buy_fee: float = 0.0005,
    sell_fee: float = 0.0015,
    buy_slippage: float = 0.001,
    sell_slippage: float = 0.001,
    prev_weights: Sequence[float] | np.ndarray | None = None,
    prev_closes: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Independent reference oracle for `t1_nav_flat_core` and `alfars.evaluate_t1_nav`."""
    w = np.asarray(weights, dtype=np.float64)
    x = np.asarray(exec_prices, dtype=np.float64)
    c = np.asarray(close_prices, dtype=np.float64)
    if w.ndim != 2 or x.shape != w.shape or c.shape != w.shape:
        raise ValueError("weights, exec_prices, and close_prices must have matching 2D shape")
    if not math.isfinite(capital) or capital <= 0.0:
        raise ValueError("capital must be finite positive")
    if nav_mode not in ("compound", "additive"):
        raise ValueError(f"unknown nav_mode {nav_mode!r}")
    for rate_name, rate_val in (
        ("buy_fee", buy_fee),
        ("sell_fee", sell_fee),
        ("buy_slippage", buy_slippage),
        ("sell_slippage", sell_slippage),
    ):
        if not math.isfinite(rate_val) or rate_val < 0.0:
            raise ValueError(f"{rate_name} must be finite non-negative")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite")

    n_dates, n_assets = w.shape
    ret = np.zeros(n_dates, dtype=np.float64)
    nav = np.full(n_dates + 1, float(capital), dtype=np.float64)
    turnover = np.zeros(n_dates, dtype=np.float64)

    if prev_weights is not None:
        pw = np.asarray(prev_weights, dtype=np.float64)
        if pw.shape != (n_assets,) or not np.all(np.isfinite(pw)):
            raise ValueError("prev_weights must be finite 1D of length N")
        effective = pw.copy()
    else:
        effective = np.zeros(n_assets, dtype=np.float64)

    last_close: list[float | None] = [None] * n_assets
    if prev_closes is not None:
        pc = np.asarray(prev_closes, dtype=np.float64)
        if pc.shape != (n_assets,):
            raise ValueError("prev_closes must be 1D of length N")
        for i in range(n_assets):
            val = float(pc[i])
            if math.isfinite(val) and val > 0.0:
                last_close[i] = val

    freeze_start: list[int | None] = [None] * n_assets
    freeze_events: list[dict[str, int | None]] = []
    buy_rate = float(buy_fee) + float(buy_slippage)
    sell_rate = float(sell_fee) + float(sell_slippage)
    cum_ret = 0.0

    for t in range(n_dates):
        day_r = 0.0
        day_to = 0.0
        for i in range(n_assets):
            target = float(w[t, i])
            holding = float(effective[i])
            dw = target - holding
            exec_px = float(x[t, i])
            exec_ok = math.isfinite(exec_px) and exec_px > 0.0

            # Suspension freeze: trade needed while execution price is unavailable.
            if dw != 0.0 and not exec_ok:
                if freeze_start[i] is None:
                    freeze_start[i] = t
                continue

            if freeze_start[i] is not None:
                start_t = freeze_start[i]
                freeze_start[i] = None
                freeze_events.append(
                    {
                        "instrument": i,
                        "start": start_t,
                        "end": t - 1,
                        "days": t - start_t,
                    }
                )

            close_px = float(c[t, i])
            close_ok = math.isfinite(close_px) and close_px > 0.0
            if holding != 0.0:
                if not close_ok:
                    raise ValueError(f"close must be finite positive when held (t={t}, i={i})")
                if last_close[i] is not None:
                    day_r += holding * (close_px / last_close[i] - 1.0)
            if dw != 0.0:
                if not close_ok:
                    raise ValueError(f"close must be finite positive when traded (t={t}, i={i})")
                day_r += dw * (close_px / exec_px - 1.0)
                day_r -= max(dw, 0.0) * buy_rate + max(-dw, 0.0) * sell_rate
                day_to += abs(dw)
            if close_ok:
                last_close[i] = close_px
            effective[i] = target

        ret[t] = day_r
        turnover[t] = day_to
        if nav_mode == "compound":
            nav[t + 1] = nav[t] * (1.0 + day_r)
        else:
            cum_ret += day_r
            nav[t + 1] = float(capital) * (1.0 + cum_ret)

    for i, start_t in enumerate(freeze_start):
        if start_t is not None:
            freeze_events.append(
                {
                    "instrument": i,
                    "start": start_t,
                    "end": None,
                    "days": n_dates - start_t,
                }
            )

    return {
        "ret": ret,
        "nav": nav,
        "turnover": turnover,
        "freeze_events": freeze_events,
    }


# ---------------------------------------------------------------------------
# Component 2: CN PIT Statutory Fee Schedules & Board Limit-Band Oracles
# ---------------------------------------------------------------------------


def oracle_cn_ashare_pit_rates(d: date | int | str) -> tuple[float, float]:
    """Return `(buy_statutory_rate, sell_statutory_rate)` for CN A-shares on date `d`.

    Covers all four historical statutory regimes (handling + CSRC regulatory + CSDC transfer +
    sell-side stamp duty; brokerage commission is intentionally excluded):
    - before `2015-08-01`: handling+reg `0.0000896`, transfer `0.00002`, stamp `0.0010`
    - `2015-08-01 .. 2022-04-28`: handling+reg `0.0000687`, transfer `0.00002`, stamp `0.0010`
    - `2022-04-29 .. 2023-08-27`: handling+reg `0.0000687`, transfer `0.00001`, stamp `0.0010`
    - on/after `2023-08-28`: handling+reg `0.0000541`, transfer `0.00001`, stamp `0.0005`
    """
    dt = _to_date(d)
    if dt < date(2015, 8, 1):
        handling_reg = 0.0000896
    elif dt < date(2023, 8, 28):
        handling_reg = 0.0000687
    else:
        handling_reg = 0.0000541
    transfer = 0.00002 if dt < date(2022, 4, 29) else 0.00001
    stamp_sell = 0.0010 if dt < date(2023, 8, 28) else 0.0005
    buy_stat = handling_reg + transfer
    sell_stat = buy_stat + stamp_sell
    return (buy_stat, sell_stat)


def oracle_cn_cb_pit_rates(d: date | int | str) -> tuple[float, float]:
    """Return `(buy_statutory_rate, sell_statutory_rate)` for CN convertible bonds (`0.4 bps`)."""
    _ = _to_date(d)
    return (0.00004, 0.00004)


def oracle_fill_cost(
    notional: float,
    comm_rate: float,
    extra_rate: float,
    min_commission: float = 0.0,
) -> float:
    """Brokerage-only minimum commission floor: `max(notional * comm_rate, floor) + notional * extra_rate`."""
    if not math.isfinite(notional) or notional <= 0.0:
        return 0.0
    floor = min_commission if (math.isfinite(min_commission) and min_commission > 0.0) else 0.0
    return max(notional * comm_rate, floor) + notional * extra_rate


def oracle_limit_thresholds(
    symbol: str,
    d: date | int | str,
    *,
    rule: Literal["cn_ashare_pit", "cn_cb_pit", "columns_only", "none"] = "cn_ashare_pit",
) -> tuple[float, float] | None:
    """Return PIT `(up_ratio, down_ratio)` threshold band (including `0.002` rounding tolerance)."""
    dt = _to_date(d)
    if rule in ("none", "columns_only"):
        return None
    if rule == "cn_cb_pit":
        return (1.198, 0.802) if dt >= date(2022, 8, 1) else None
    if rule == "cn_ashare_pit":
        code = symbol.split(".", 1)[0]
        if (
            code.startswith(("688", "689"))
            or (code.startswith(("300", "301")) and dt >= date(2020, 8, 24))
        ):
            return (1.198, 0.802)
        if code.startswith(("8", "4", "920")):
            return (1.298, 0.702)
        return (1.098, 0.902)
    raise ValueError(f"unknown limit rule {rule!r}")


# ---------------------------------------------------------------------------
# Component 3: Compounding NAV Account Settlement Oracle
# ---------------------------------------------------------------------------


def _impact_rate(
    slippage_model: str,
    impact_bps: float,
    adv_floor: float,
    trade_notional: float,
    adv_val: float | None,
) -> float:
    if slippage_model != "sqrt_impact":
        return 0.0
    if (
        not math.isfinite(trade_notional)
        or trade_notional <= 0.0
        or not math.isfinite(impact_bps)
        or impact_bps <= 0.0
    ):
        return 0.0
    floor = max(adv_floor, EPS) if math.isfinite(adv_floor) else EPS
    denom = max(adv_val, floor) if (adv_val is not None and math.isfinite(adv_val) and adv_val > 0.0) else floor
    part = min(max(trade_notional / denom, 0.0), 1.0)
    return impact_bps * 1e-4 * math.sqrt(part)


def _nav_fill_cost(
    notional: float,
    is_buy: bool,
    *,
    buy_comm: float,
    sell_comm: float,
    buy_extra: float,
    sell_extra: float,
    min_commission: float,
    slippage_model: str,
    impact_bps: float,
    adv_floor: float,
    adv_val: float | None,
) -> float:
    if not math.isfinite(notional) or notional <= 0.0:
        return 0.0
    imp = _impact_rate(slippage_model, impact_bps, adv_floor, notional, adv_val)
    if min_commission <= 0.0:
        base = (buy_comm + buy_extra) if is_buy else (sell_comm + sell_extra)
        return notional * (base + imp)
    comm = buy_comm if is_buy else sell_comm
    extra = (buy_extra if is_buy else sell_extra) + imp
    return oracle_fill_cost(notional, comm, extra, min_commission)


def _mtm(
    cash: float,
    shares: np.ndarray,
    prices: np.ndarray,
    fallback: np.ndarray,
    mults: np.ndarray | None,
    allow_short: bool,
) -> tuple[float, np.ndarray, np.ndarray, int, float]:
    n = shares.shape[0]
    pos_vals = np.zeros(n, dtype=np.float64)
    active = 0
    hold_val = 0.0
    for i in range(n):
        s_i = float(shares[i])
        is_active = abs(s_i) > EPS if allow_short else s_i > EPS
        if not is_active:
            continue
        active += 1
        p = float(prices[i])
        if not (math.isfinite(p) and p > 0.0):
            fb = float(fallback[i])
            p = fb if (math.isfinite(fb) and fb > 0.0) else 0.0
        m = float(mults[i]) if mults is not None else 1.0
        v = s_i * p * m
        pos_vals[i] = v
        hold_val += v
    nav = cash + hold_val
    weights = np.zeros(n, dtype=np.float64)
    if nav > EPS:
        for i in range(n):
            weights[i] = pos_vals[i] / nav
        cash_ratio = cash / nav
    else:
        cash_ratio = 0.0
    return nav, pos_vals, weights, active, cash_ratio


def _deadzone_targets(
    nav: float,
    cur_vals: np.ndarray,
    cur_w: np.ndarray,
    tgt_w: np.ndarray,
    exec_px: np.ndarray,
    min_trade_delta: float,
    allow_short: bool,
) -> tuple[np.ndarray, bool]:
    n = cur_vals.shape[0]
    out = np.zeros(n, dtype=np.float64)
    any_trade = False
    for i in range(n):
        raw_tw = float(tgt_w[i])
        w_t = 0.0 if not math.isfinite(raw_tw) else (raw_tw if allow_short else max(raw_tw, 0.0))
        px = float(exec_px[i])
        if not (math.isfinite(px) and px > 0.0):
            out[i] = float(cur_vals[i])
            continue
        cw = float(cur_w[i]) if math.isfinite(float(cur_w[i])) else 0.0
        dw = abs(w_t - cw)
        must_exit = abs(w_t) <= EPS and abs(cw) > EPS
        if min_trade_delta > 0.0:
            if must_exit or dw >= min_trade_delta:
                out[i] = w_t * nav
                any_trade = True
            else:
                out[i] = float(cur_vals[i])
        else:
            if dw > EPS or must_exit:
                out[i] = w_t * nav
                any_trade = True
            else:
                out[i] = float(cur_vals[i])
    return out, any_trade


def _round_signed_target_shares(
    tgt_val: float,
    unit_px: float,
    lot_size: int,
    lot_rounding: str,
) -> float:
    if not math.isfinite(unit_px) or unit_px <= 0.0 or not math.isfinite(tgt_val):
        return 0.0
    raw_lots = tgt_val / (unit_px * float(lot_size))
    if lot_rounding == "nearest":
        lots = _half_away_from_zero(raw_lots)
    else:
        lots = math.trunc(raw_lots)
    return lots * float(lot_size)


def _settle_long_only_lot_step(
    shares: np.ndarray,
    unit_px: np.ndarray,
    tgt_vals: np.ndarray,
    day_cb: np.ndarray,
    day_cs: np.ndarray,
    cash: float,
    adv_row: np.ndarray | None,
    lot_size: int,
    lot_rounding: str,
    sell_before_buy: bool,
    buy_base: float,
    fee_kw: dict[str, Any],
) -> tuple[float, float, float]:
    n_assets = shares.shape[0]
    lot = float(max(lot_size, 1))
    slippage_model = str(fee_kw["slippage_model"])
    impact_bps = float(fee_kw["impact_bps"])
    adv_floor = float(fee_kw["adv_floor"])
    min_commission = float(fee_kw["min_commission"])

    init_pos_val = sum(
        float(shares[i]) * float(unit_px[i])
        for i in range(n_assets)
        if math.isfinite(float(unit_px[i]))
        and float(unit_px[i]) > 0.0
        and float(shares[i]) > EPS
    )
    eq_ref = max(cash + init_pos_val, EPS)
    track_sells = lot_rounding != "floor"
    sold_flags = [False] * n_assets
    bought_flags = [False] * n_assets
    traded_amt = 0.0
    fee_day = 0.0

    def _exec_sells(skip_bought: list[bool]) -> None:
        nonlocal cash, traded_amt, fee_day
        for i in range(n_assets):
            upx = float(unit_px[i])
            if (
                (skip_bought[i] if skip_bought else False)
                or not day_cs[i]
                or not (math.isfinite(upx) and upx > 0.0)
                or shares[i] <= EPS
            ):
                continue
            cur_v = float(shares[i]) * upx
            tgt_v = max(float(tgt_vals[i]), 0.0)
            if tgt_v >= cur_v:
                continue
            if tgt_v <= EPS:
                sell_sh = float(shares[i])
            else:
                des_sh = (cur_v - tgt_v) / upx
                sell_sh = min(
                    _half_away_from_zero(des_sh / lot) * lot,
                    float(shares[i]),
                )
            if sell_sh <= EPS:
                continue
            sv = sell_sh * upx
            adv_i = float(adv_row[i]) if adv_row is not None else None
            sf = _nav_fill_cost(sv, False, adv_val=adv_i, **fee_kw)
            shares[i] = max(float(shares[i]) - sell_sh, 0.0)
            if shares[i] < EPS:
                shares[i] = 0.0
            if track_sells:
                sold_flags[i] = True
            cash += sv - sf
            traded_amt += sv
            fee_day += sf

    def _exec_buys() -> None:
        nonlocal cash, traded_amt, fee_day
        intents: list[tuple[int, float]] = []
        gross_need = 0.0
        for i in range(n_assets):
            upx = float(unit_px[i])
            if not day_cb[i] or not (math.isfinite(upx) and upx > 0.0):
                continue
            if track_sells and sold_flags[i]:
                continue
            cur_v = float(shares[i]) * upx
            tgt_v = max(float(tgt_vals[i]), 0.0)
            if tgt_v <= cur_v:
                continue
            want_v = tgt_v - cur_v
            adv_i = float(adv_row[i]) if adv_row is not None else None
            wf = _nav_fill_cost(want_v, True, adv_val=adv_i, **fee_kw)
            gross_need += want_v + wf
            intents.append((i, want_v))

        scale = max(cash / gross_need, 0.0) if (gross_need > cash and gross_need > EPS) else 1.0
        bought_val = [0.0] * n_assets
        bought_fee = [0.0] * n_assets

        for i, want_v in intents:
            upx = float(unit_px[i])
            scaled_v = want_v * scale
            adv_i = float(adv_row[i]) if adv_row is not None else None
            r_b = buy_base + _impact_rate(
                slippage_model, impact_bps, adv_floor, scaled_v, adv_i
            )
            if lot_rounding == "nearest":
                tgt_lots = _half_away_from_zero(scaled_v / (upx * lot))
            else:
                tgt_lots = math.floor(scaled_v / (upx * lot))
            max_cash_lots = math.floor(cash / (upx * lot * (1.0 + r_b)))
            lots = max(min(tgt_lots, max_cash_lots), 0.0)
            if lots < 1.0:
                continue
            if lot_rounding == "floor" and min_commission <= 0.0:
                buy_sh = lots * lot
                bv = buy_sh * upx
                bf = bv * (
                    buy_base
                    + _impact_rate(slippage_model, impact_bps, adv_floor, bv, adv_i)
                )
                if bv + bf > cash + 1e-10:
                    continue
                shares[i] += buy_sh
                cash -= bv + bf
                traded_amt += bv
                fee_day += bf
            else:
                while lots >= 1.0:
                    buy_sh = lots * lot
                    bv = buy_sh * upx
                    bf = _nav_fill_cost(bv, True, adv_val=adv_i, **fee_kw)
                    if bv + bf <= cash:
                        shares[i] += buy_sh
                        cash -= bv + bf
                        traded_amt += bv
                        fee_day += bf
                        if lot_rounding == "greedy_topup":
                            bought_val[i] = bv
                            bought_fee[i] = bf
                        break
                    lots -= 1.0

        if lot_rounding == "greedy_topup" and cash > 0.0:
            while True:
                best: tuple[int, float, float, float, float, float] | None = None
                for i in range(n_assets):
                    if sold_flags[i] or not day_cb[i]:
                        continue
                    upx = float(unit_px[i])
                    tgt_v = float(tgt_vals[i])
                    if not (math.isfinite(upx) and upx > 0.0):
                        continue
                    if not (math.isfinite(tgt_v) and tgt_v > 0.0):
                        continue
                    s_i = float(shares[i])
                    cur_v = s_i * upx
                    deficit_w = tgt_v / eq_ref - cur_v / eq_ref
                    if deficit_w <= EPS:
                        continue
                    next_sh = s_i + lot
                    max_sh = (math.floor(tgt_v / (upx * lot)) + 1.0) * lot
                    if next_sh > max_sh + 1e-9:
                        continue
                    lot_v = lot * upx
                    adv_i = float(adv_row[i]) if adv_row is not None else None
                    new_bv = bought_val[i] + lot_v
                    new_bf = _nav_fill_cost(new_bv, True, adv_val=adv_i, **fee_kw)
                    inc_fee = max(new_bf - bought_fee[i], 0.0)
                    if lot_v + inc_fee > cash:
                        continue
                    if best is None or deficit_w > best[1]:
                        best = (i, deficit_w, lot_v, inc_fee, new_bv, new_bf)
                if best is None:
                    break
                bi, _, lot_v, inc_fee, new_bv, new_bf = best
                shares[bi] += lot
                bought_val[bi] = new_bv
                bought_fee[bi] = new_bf
                cash -= lot_v + inc_fee
                traded_amt += lot_v
                fee_day += inc_fee

    if sell_before_buy:
        _exec_sells([])
        _exec_buys()
    else:
        pre_buy = shares.copy()
        _exec_buys()
        for i in range(n_assets):
            if shares[i] > pre_buy[i] + EPS:
                bought_flags[i] = True
        _exec_sells(bought_flags)
    if abs(cash) < 1e-10:
        cash = 0.0
    return cash, traded_amt, fee_day


def oracle_simulate_nav_backtest(
    weights: Sequence[Sequence[float]] | np.ndarray,
    exec_prices: Sequence[Sequence[float]] | np.ndarray,
    close_prices: Sequence[Sequence[float]] | np.ndarray,
    *,
    booksize: float = 1.0,
    buy_fee: float = 0.0005,
    sell_fee: float = 0.0015,
    buy_slippage: float = 0.001,
    sell_slippage: float = 0.001,
    lot_size: int | None = None,
    lot_rounding: Literal["floor", "nearest", "greedy_topup"] = "floor",
    slippage_model: Literal["flat", "sqrt_impact"] = "flat",
    impact_bps: float = 0.0,
    adv_floor: float = 1e6,
    adv: Sequence[Sequence[float]] | np.ndarray | None = None,
    min_trade_delta: float = 0.0,
    min_commission: float = 0.0,
    allow_short: bool = False,
    allow_cash: bool = True,
    sell_before_buy: bool = True,
    contract_multipliers: Sequence[float] | np.ndarray | None = None,
    can_buy: Sequence[Sequence[bool]] | np.ndarray | None = None,
    can_sell: Sequence[Sequence[bool]] | np.ndarray | None = None,
    skip_rebalance: Sequence[bool] | np.ndarray | None = None,
    warmup_days: int = 0,
) -> dict[str, Any]:
    """Independent reference oracle for `run_nav_account_weights` / `alfars.simulate_nav_backtest`."""
    _ = allow_cash  # retained in signature for parity with Python entrypoint
    w = np.asarray(weights, dtype=np.float64)
    x = np.asarray(exec_prices, dtype=np.float64)
    c = np.asarray(close_prices, dtype=np.float64)
    n_dates, n_assets = w.shape
    adv_arr = np.asarray(adv, dtype=np.float64) if adv is not None else None
    mults = (
        np.asarray(contract_multipliers, dtype=np.float64)
        if contract_multipliers is not None
        else None
    )
    cb_mask = np.asarray(can_buy, dtype=bool) if can_buy is not None else np.ones((n_dates, n_assets), dtype=bool)
    cs_mask = np.asarray(can_sell, dtype=bool) if can_sell is not None else np.ones((n_dates, n_assets), dtype=bool)
    skip_arr = np.asarray(skip_rebalance, dtype=bool) if skip_rebalance is not None else None

    shares = np.zeros(n_assets, dtype=np.float64)
    last_px = np.full(n_assets, np.nan, dtype=np.float64)
    cash = float(booksize)
    bankrupt = False
    prev_nav = float(booksize)

    nav_out = np.zeros(n_dates, dtype=np.float64)
    ret_out = np.zeros(n_dates, dtype=np.float64)
    pnl_out = np.zeros(n_dates, dtype=np.float64)
    to_out = np.zeros(n_dates, dtype=np.float64)
    cost_out = np.zeros(n_dates, dtype=np.float64)
    cash_r_out = np.zeros(n_dates, dtype=np.float64)
    rw_out = np.zeros((n_dates, n_assets), dtype=np.float64)
    hold_out = np.zeros(n_dates, dtype=np.int64)

    fee_kw = {
        "buy_comm": float(buy_fee),
        "sell_comm": float(sell_fee),
        "buy_extra": float(buy_slippage),
        "sell_extra": float(sell_slippage),
        "min_commission": float(min_commission),
        "slippage_model": slippage_model,
        "impact_bps": float(impact_bps),
        "adv_floor": float(adv_floor),
    }
    buy_base = float(buy_fee) + float(buy_slippage)

    for t in range(n_dates):
        c_row = c[t]
        x_row = x[t]
        adv_row = adv_arr[t] if adv_arr is not None else None

        day_cb = np.zeros(n_assets, dtype=bool)
        day_cs = np.zeros(n_assets, dtype=bool)
        unit_px = np.zeros(n_assets, dtype=np.float64)
        for i in range(n_assets):
            ci = float(c_row[i])
            if math.isfinite(ci) and ci > 0.0:
                last_px[i] = ci
            xi = float(x_row[i])
            has_x = math.isfinite(xi) and xi > 0.0
            day_cb[i] = has_x and bool(cb_mask[t, i])
            day_cs[i] = has_x and bool(cs_mask[t, i])
            m = float(mults[i]) if mults is not None else 1.0
            unit_px[i] = xi * m if has_x else xi

        if bankrupt:
            prev_nav = 0.0
            continue

        traded_amt = 0.0
        fee_day = 0.0
        skip_today = bool(skip_arr[t]) if skip_arr is not None else False

        if t >= warmup_days and not skip_today:
            tot_eq, cur_vals, h_prev, _, _ = _mtm(cash, shares, x_row, last_px, mults, allow_short)
            if allow_short and tot_eq <= 0.0:
                bankrupt = True
                shares.fill(0.0)
                cash = 0.0
                pnl_out[t] = -prev_nav
                ret_out[t] = -1.0 if prev_nav > EPS else 0.0
                prev_nav = 0.0
                continue

            tgt_vals, any_trade = _deadzone_targets(
                max(tot_eq, 0.0),
                cur_vals,
                h_prev,
                w[t],
                x_row,
                min_trade_delta,
                allow_short,
            )

            if any_trade:
                if allow_short and lot_size is None:
                    # Signed continuous settlement
                    for i in range(n_assets):
                        upx = float(unit_px[i])
                        if not (math.isfinite(upx) and upx > 0.0):
                            continue
                        old_v = float(cur_vals[i])
                        tgt = float(tgt_vals[i])
                        if not day_cb[i]:
                            tgt = min(tgt, old_v)
                        if not day_cs[i]:
                            tgt = max(tgt, old_v)
                        dv = tgt - old_v
                        if abs(dv) <= EPS:
                            continue
                        ds = -float(shares[i]) if abs(tgt) <= EPS else dv / upx
                        if abs(ds) <= EPS:
                            continue
                        exec_dv = ds * upx
                        notional = abs(exec_dv)
                        adv_i = float(adv_row[i]) if adv_row is not None else None
                        fee = _nav_fill_cost(notional, ds > 0.0, adv_val=adv_i, **fee_kw)
                        shares[i] += ds
                        if abs(shares[i]) < EPS:
                            shares[i] = 0.0
                        cash -= exec_dv + fee
                        traded_amt += notional
                        fee_day += fee
                    if abs(cash) < 1e-10:
                        cash = 0.0

                elif allow_short and lot_size is not None:
                    # Signed integer-lot settlement
                    for i in range(n_assets):
                        upx = float(unit_px[i])
                        if not (math.isfinite(upx) and upx > 0.0):
                            continue
                        old_s = float(shares[i])
                        desired = _round_signed_target_shares(
                            float(tgt_vals[i]), upx, lot_size, lot_rounding
                        )
                        ds = desired - old_s
                        if not day_cb[i] and ds > 0.0:
                            ds = 0.0
                        if not day_cs[i] and ds < 0.0:
                            ds = 0.0
                        if abs(ds) <= EPS:
                            continue
                        exec_dv = ds * upx
                        notional = abs(exec_dv)
                        adv_i = float(adv_row[i]) if adv_row is not None else None
                        fee = _nav_fill_cost(notional, ds > 0.0, adv_val=adv_i, **fee_kw)
                        shares[i] = old_s + ds
                        if abs(shares[i]) < EPS:
                            shares[i] = 0.0
                        cash -= exec_dv + fee
                        traded_amt += notional
                        fee_day += fee
                    if abs(cash) < 1e-10:
                        cash = 0.0

                elif lot_size is None:
                    # Long-only continuous settlement
                    clamped = np.zeros(n_assets, dtype=np.float64)
                    sell_vals = np.zeros(n_assets, dtype=np.float64)
                    buy_vals = np.zeros(n_assets, dtype=np.float64)
                    for i in range(n_assets):
                        old_v = float(cur_vals[i])
                        tgt = max(float(tgt_vals[i]), 0.0)
                        if not day_cb[i]:
                            tgt = min(tgt, old_v)
                        if not day_cs[i]:
                            tgt = max(tgt, old_v)
                        clamped[i] = tgt

                    sell_val_sum = 0.0
                    sell_fee_sum = 0.0
                    for i in range(n_assets):
                        old_v = float(cur_vals[i])
                        if clamped[i] < old_v:
                            sv = old_v - clamped[i]
                            adv_i = float(adv_row[i]) if adv_row is not None else None
                            sf = _nav_fill_cost(sv, False, adv_val=adv_i, **fee_kw)
                            sell_vals[i] = sv
                            sell_val_sum += sv
                            sell_fee_sum += sf

                    post_sell_cash = cash + (sell_val_sum - sell_fee_sum)
                    buy_budget = post_sell_cash if sell_before_buy else max(cash, 0.0)

                    if min_commission <= 0.0:
                        buy_rates = np.full(n_assets, buy_base, dtype=np.float64)
                        need_cash = 0.0
                        for i in range(n_assets):
                            old_v = float(cur_vals[i])
                            if clamped[i] > old_v:
                                bv = clamped[i] - old_v
                                adv_i = float(adv_row[i]) if adv_row is not None else None
                                r_b = buy_base + _impact_rate(
                                    slippage_model, impact_bps, adv_floor, bv, adv_i
                                )
                                buy_vals[i] = bv
                                buy_rates[i] = r_b
                                need_cash += bv * (1.0 + r_b)
                        if need_cash > buy_budget and need_cash > EPS:
                            s1 = max(buy_budget / need_cash, 0.0)
                            for i in range(n_assets):
                                if buy_vals[i] > 0.0:
                                    buy_vals[i] *= s1
                                    if slippage_model == "sqrt_impact":
                                        adv_i = float(adv_row[i]) if adv_row is not None else None
                                        buy_rates[i] = buy_base + _impact_rate(
                                            slippage_model, impact_bps, adv_floor, buy_vals[i], adv_i
                                        )
                            if slippage_model == "sqrt_impact":
                                need2 = float(np.sum(buy_vals * (1.0 + buy_rates)))
                                if need2 > buy_budget and need2 > EPS:
                                    s2 = max(buy_budget / need2, 0.0)
                                    buy_vals *= s2
                        buy_val_sum = float(np.sum(buy_vals))
                        buy_fee_sum = float(np.sum(buy_vals * buy_rates))
                    else:
                        # Exact 16-iteration (avail - S_fixed) / S_var + smallest-order drop solver
                        for i in range(n_assets):
                            old_v = float(cur_vals[i])
                            if clamped[i] > old_v:
                                buy_vals[i] = clamped[i] - old_v
                        if buy_budget <= 0.0:
                            buy_vals.fill(0.0)
                        else:
                            scale_iters = 0
                            while scale_iters < 16:
                                sum_need = 0.0
                                sum_fixed = 0.0
                                sum_var = 0.0
                                for i in range(n_assets):
                                    bv = float(buy_vals[i])
                                    if bv > EPS:
                                        adv_i = float(adv_row[i]) if adv_row is not None else None
                                        fi = _nav_fill_cost(bv, True, adv_val=adv_i, **fee_kw)
                                        sum_need += bv + fi
                                        if bv * buy_fee < min_commission:
                                            sum_fixed += min_commission
                                            imp = _impact_rate(
                                                slippage_model, impact_bps, adv_floor, bv, adv_i
                                            )
                                            sum_var += bv * (1.0 + buy_slippage + imp)
                                        else:
                                            sum_var += bv + fi
                                if sum_need <= buy_budget + 1e-10:
                                    break
                                if buy_budget <= sum_fixed or sum_var <= EPS:
                                    pos_idxs = [i for i in range(n_assets) if buy_vals[i] > EPS]
                                    if not pos_idxs:
                                        break
                                    drop_idx = min(pos_idxs, key=lambda idx: (buy_vals[idx], idx))
                                    buy_vals[drop_idx] = 0.0
                                    continue
                                scale_iters += 1
                                sc = min(max((buy_budget - sum_fixed) / sum_var, 0.0), 1.0)
                                for i in range(n_assets):
                                    if buy_vals[i] > EPS:
                                        buy_vals[i] *= sc
                                        if buy_vals[i] <= EPS:
                                            buy_vals[i] = 0.0
                        buy_val_sum = 0.0
                        buy_fee_sum = 0.0
                        for i in range(n_assets):
                            bv = float(buy_vals[i]) if buy_vals[i] > EPS else 0.0
                            buy_vals[i] = bv
                            adv_i = float(adv_row[i]) if adv_row is not None else None
                            buy_val_sum += bv
                            buy_fee_sum += _nav_fill_cost(bv, True, adv_val=adv_i, **fee_kw)

                    for i in range(n_assets):
                        nv = max(float(cur_vals[i]) - float(sell_vals[i]) + float(buy_vals[i]), 0.0)
                        upx = float(unit_px[i])
                        if (sell_vals[i] > 0.0 or buy_vals[i] > 0.0) and math.isfinite(upx) and upx > 0.0:
                            shares[i] = nv / upx if nv > EPS else 0.0

                    if sell_before_buy:
                        cash = post_sell_cash - (buy_val_sum + buy_fee_sum)
                    else:
                        cash = max(cash - (buy_val_sum + buy_fee_sum), 0.0) + (
                            sell_val_sum - sell_fee_sum
                        )
                    if abs(cash) < 1e-10:
                        cash = 0.0
                    traded_amt = sell_val_sum + buy_val_sum
                    fee_day = sell_fee_sum + buy_fee_sum

                else:
                    cash, traded_amt, fee_day = _settle_long_only_lot_step(
                        shares,
                        unit_px,
                        tgt_vals,
                        day_cb,
                        day_cs,
                        cash,
                        adv_row,
                        lot_size,
                        lot_rounding,
                        sell_before_buy,
                        buy_base,
                        fee_kw,
                    )

        eq_eod, _, rw_row, active_cnt, cash_r = _mtm(cash, shares, c_row, last_px, mults, allow_short)
        if allow_short and eq_eod <= 0.0:
            bankrupt = True
            shares.fill(0.0)
            cash = 0.0
            eq_eod = 0.0
            active_cnt = 0
            cash_r = 0.0
            rw_row.fill(0.0)

        nav_out[t] = eq_eod
        hold_out[t] = active_cnt
        cash_r_out[t] = cash_r
        rw_out[t] = rw_row
        pnl_out[t] = eq_eod - prev_nav
        ret_out[t] = eq_eod / prev_nav - 1.0 if prev_nav > EPS else 0.0
        to_out[t] = traded_amt / prev_nav if prev_nav > EPS else 0.0
        cost_out[t] = fee_day / prev_nav if prev_nav > EPS else 0.0
        prev_nav = eq_eod

    return {
        "nav": nav_out,
        "ret": ret_out,
        "pnl": pnl_out,
        "turnover": to_out,
        "cost": cost_out,
        "cash_ratio": cash_r_out,
        "realized_weights": rw_out,
        "active_holdings": hold_out,
    }


# ---------------------------------------------------------------------------
# Component 4: Intraday Snapshot Sweep & FIFO MBO LimitOrderBook Oracles
# ---------------------------------------------------------------------------


def _compute_bps_breakdown(
    side: Literal["buy", "sell"],
    arrival_mid: float,
    arrival_touch: float,
    fill_vwap: float,
) -> tuple[float, float, float]:
    if not math.isfinite(arrival_mid) or arrival_mid <= EPS:
        return (0.0, 0.0, 0.0)
    if side == "buy":
        spread = (arrival_touch - arrival_mid) / arrival_mid * 1e4
        impact = (fill_vwap - arrival_touch) / arrival_mid * 1e4
        total = (fill_vwap - arrival_mid) / arrival_mid * 1e4
        return (spread, impact, total)
    spread = (arrival_mid - arrival_touch) / arrival_mid * 1e4
    impact = (arrival_touch - fill_vwap) / arrival_mid * 1e4
    total = (arrival_mid - fill_vwap) / arrival_mid * 1e4
    return (spread, impact, total)


def _trim_segments_to_lot(
    segments: list[tuple[float, float]],
    lot_size: float | None,
) -> tuple[float, float]:
    total_qty = sum(q for _, q in segments)
    if total_qty <= EPS:
        segments.clear()
        return (0.0, 0.0)
    if lot_size is not None and math.isfinite(lot_size) and lot_size > EPS:
        target_qty = math.floor((total_qty + 1e-9) / lot_size) * lot_size
        excess = total_qty - target_qty
        while excess > EPS and segments:
            px, q = segments[-1]
            if q <= excess + EPS:
                excess -= q
                segments.pop()
            else:
                segments[-1] = (px, q - excess)
                excess = 0.0
    final_qty = sum(q for _, q in segments)
    final_notional = sum(px * q for px, q in segments)
    return (final_qty, final_notional)


def _trim_buy_segments_to_cash_and_lot(
    segments: list[tuple[float, float]],
    lot_size: float | None,
    avail_cash: float,
    buy_comm_rate: float,
    buy_extra_rate: float,
    min_commission: float,
    contract_mult: float,
) -> tuple[float, float]:
    qty, raw_notional = _trim_segments_to_lot(segments, lot_size)
    if qty <= EPS or not math.isfinite(avail_cash) or min_commission <= 0.0:
        return (qty, raw_notional)
    mult = max(contract_mult, EPS)
    while segments:
        notional = raw_notional * mult
        fee = oracle_fill_cost(notional, buy_comm_rate, buy_extra_rate, min_commission)
        if notional + fee <= avail_cash + 1e-10:
            return (qty, raw_notional)
        if lot_size is not None and math.isfinite(lot_size) and lot_size > EPS:
            drop = lot_size
            while drop > EPS and segments:
                px, q = segments[-1]
                if q <= drop + EPS:
                    drop -= q
                    segments.pop()
                else:
                    segments[-1] = (px, q - drop)
                    drop = 0.0
            qty, raw_notional = _trim_segments_to_lot(segments, lot_size)
        else:
            last_px = segments[-1][0]
            excess_cash = (notional + fee) - avail_cash
            unit_cost = max(last_px * mult * (1.0 + max(buy_extra_rate, 0.0)), EPS)
            drop = max(excess_cash / unit_cost, EPS)
            while drop > EPS and segments:
                px, q = segments[-1]
                if q <= drop + EPS:
                    drop -= q
                    segments.pop()
                else:
                    segments[-1] = (px, q - drop)
                    drop = 0.0
            qty = sum(q for _, q in segments)
            raw_notional = sum(px * q for px, q in segments)
    return (0.0, 0.0)


def _select_snapshot_indices(n_usable: int, exec_field: str) -> list[int]:
    if n_usable == 0:
        return []
    if exec_field == "open":
        return [0]
    if exec_field == "close":
        return [n_usable - 1]
    k = min(n_usable, MAX_VWAP_SLICES)
    if k <= 1:
        return [0]
    seen: list[int] = []
    for idx in range(k):
        pos = (idx * (n_usable - 1)) // (k - 1)
        if not seen or seen[-1] != pos:
            seen.append(pos)
    return seen


def oracle_snapshot_sweep(
    snapshots: Sequence[dict[str, Any]],
    side: Literal["buy", "sell"],
    order_qty: float,
    *,
    exec_field: Literal["open", "close", "vwap"] = "vwap",
    avail_cash: float = math.inf,
    buy_comm_rate: float = 0.0,
    buy_extra_rate: float = 0.0,
    min_commission: float = 0.0,
    lot_size: float | None = None,
    contract_mult: float = 1.0,
) -> dict[str, Any]:
    """Independent reference oracle for multi-slice L1/L2 depth snapshot sweep matching."""
    usable = [s for s in snapshots if s.get("bids") or s.get("asks")]
    indices = _select_snapshot_indices(len(usable), exec_field)
    if not indices or order_qty <= EPS:
        return {
            "filled_qty": 0.0,
            "filled_notional": 0.0,
            "fill_vwap": 0.0,
            "spread_bps": 0.0,
            "impact_bps": 0.0,
            "total_bps": 0.0,
            "segments": [],
        }

    first = usable[indices[0]]
    bids0 = first.get("bids") or []
    asks0 = first.get("asks") or []
    best_bid0 = float(bids0[0][0]) if bids0 else None
    best_ask0 = float(asks0[0][0]) if asks0 else None
    if best_bid0 is not None and best_ask0 is not None:
        arrival_mid = 0.5 * (best_bid0 + best_ask0)
    else:
        arrival_mid = best_ask0 if best_ask0 is not None else (best_bid0 or 0.0)
    if side == "buy":
        arrival_touch = best_ask0 if best_ask0 is not None else arrival_mid
    else:
        arrival_touch = best_bid0 if best_bid0 is not None else arrival_mid

    k = len(indices)
    base_slice = order_qty / float(k)
    carry = 0.0
    rem_total = order_qty
    rem_cash = avail_cash
    mult = max(contract_mult, EPS)
    total_buy_rate = max(buy_comm_rate + buy_extra_rate, 0.0)
    segments: list[tuple[float, float]] = []

    for s_idx, snap_i in enumerate(indices):
        snap = usable[snap_i]
        target = rem_total if s_idx == k - 1 else min(base_slice + carry, rem_total)
        filled_slice = 0.0
        if side == "buy":
            limit_up = snap.get("limit_up")
            for px, qty in snap.get("asks") or []:
                if target - filled_slice <= EPS:
                    break
                px_f, qty_f = float(px), float(qty)
                if not (math.isfinite(px_f) and px_f > 0.0 and qty_f > EPS):
                    continue
                if limit_up is not None and px_f > float(limit_up) + PRICE_TOL:
                    continue
                unit_cash = px_f * mult * (1.0 + total_buy_rate)
                max_aff = rem_cash / unit_cash if math.isfinite(rem_cash) else math.inf
                take = min(target - filled_slice, qty_f, max_aff)
                if take <= EPS:
                    continue
                segments.append((px_f, take))
                filled_slice += take
                if math.isfinite(rem_cash):
                    rem_cash = max(rem_cash - take * unit_cash, 0.0)
        else:
            limit_dn = snap.get("limit_down")
            for px, qty in snap.get("bids") or []:
                if target - filled_slice <= EPS:
                    break
                px_f, qty_f = float(px), float(qty)
                if not (math.isfinite(px_f) and px_f > 0.0 and qty_f > EPS):
                    continue
                if limit_dn is not None and px_f < float(limit_dn) - PRICE_TOL:
                    continue
                take = min(target - filled_slice, qty_f)
                if take <= EPS:
                    continue
                segments.append((px_f, take))
                filled_slice += take
        rem_total = max(rem_total - filled_slice, 0.0)
        carry = max(target - filled_slice, 0.0)

    if side == "buy":
        filled_qty, raw_notional = _trim_buy_segments_to_cash_and_lot(
            segments,
            lot_size,
            avail_cash,
            buy_comm_rate,
            buy_extra_rate,
            min_commission,
            mult,
        )
    else:
        filled_qty, raw_notional = _trim_segments_to_lot(segments, lot_size)

    if filled_qty <= EPS:
        return {
            "filled_qty": 0.0,
            "filled_notional": 0.0,
            "fill_vwap": 0.0,
            "spread_bps": 0.0,
            "impact_bps": 0.0,
            "total_bps": 0.0,
            "segments": [],
        }

    fill_vwap = raw_notional / filled_qty
    spread_bps, impact_bps, total_bps = _compute_bps_breakdown(
        side, arrival_mid, arrival_touch, fill_vwap
    )
    return {
        "filled_qty": filled_qty,
        "filled_notional": raw_notional * mult,
        "fill_vwap": fill_vwap,
        "spread_bps": spread_bps,
        "impact_bps": impact_bps,
        "total_bps": total_bps,
        "segments": list(segments),
    }


@dataclass
class _RestingOrder:
    order_id: int
    qty: float
    is_ours: bool = False


@dataclass
class _OurResting:
    side: Literal["buy", "sell"]
    price_ticks: int
    remaining_qty: float


@dataclass
class _OracleLobBook:
    bids: dict[int, deque[_RestingOrder]] = field(default_factory=dict)
    asks: dict[int, deque[_RestingOrder]] = field(default_factory=dict)
    order_index: dict[int, tuple[Literal["buy", "sell"], int]] = field(default_factory=dict)
    our_resting: _OurResting | None = None

    def _side_map(self, side: Literal["buy", "sell"]) -> dict[int, deque[_RestingOrder]]:
        return self.bids if side == "buy" else self.asks

    def best_market_bid_ticks(self) -> int | None:
        for ticks in sorted(self.bids.keys(), reverse=True):
            if any((not o.is_ours) and o.qty > EPS for o in self.bids[ticks]):
                return ticks
        return None

    def best_market_ask_ticks(self) -> int | None:
        for ticks in sorted(self.asks.keys()):
            if any((not o.is_ours) and o.qty > EPS for o in self.asks[ticks]):
                return ticks
        return None

    def _remove_order_by_id(self, order_id: int) -> None:
        loc = self.order_index.pop(order_id, None)
        if loc is None:
            return
        side, ticks = loc
        levels = self._side_map(side)
        q = levels.get(ticks)
        if q is None:
            return
        new_q = deque(o for o in q if o.order_id != order_id)
        if new_q:
            levels[ticks] = new_q
        else:
            del levels[ticks]

    def apply_add(
        self, side: Literal["buy", "sell"], price: float, qty: float, order_id: int
    ) -> None:
        ticks = _price_to_ticks(price)
        if ticks <= 0 or not math.isfinite(qty) or qty <= EPS:
            return
        if order_id != 0 and order_id in self.order_index:
            self._remove_order_by_id(order_id)
        levels = self._side_map(side)
        if ticks not in levels:
            levels[ticks] = deque()
        levels[ticks].append(_RestingOrder(order_id=order_id, qty=float(qty), is_ours=False))
        if order_id != 0:
            self.order_index[order_id] = (side, ticks)

    def apply_cancel(self, ev: dict[str, Any]) -> None:
        oid = int(ev.get("order_id", 0))
        qty = float(ev.get("qty", 0.0))
        if oid != 0:
            loc = self.order_index.get(oid)
            if loc is None:
                return
            side, ticks = loc
            levels = self._side_map(side)
            q = levels.get(ticks)
            if q is None:
                self.order_index.pop(oid, None)
                return
            for idx, order in enumerate(q):
                if order.order_id == oid:
                    if qty <= EPS or qty + EPS >= order.qty:
                        del q[idx]
                        self.order_index.pop(oid, None)
                        if not q:
                            del levels[ticks]
                    else:
                        order.qty -= qty
                    return
            return
        side = ev.get("side")
        ticks = _price_to_ticks(float(ev.get("price", 0.0)))
        if side not in ("buy", "sell") or ticks <= 0:
            return
        levels = self._side_map(side)
        q = levels.get(ticks)
        if q is None:
            return
        rem = math.inf if qty <= EPS else qty
        kept: deque[_RestingOrder] = deque()
        for order in q:
            if order.is_ours or rem <= EPS:
                kept.append(order)
                continue
            take = min(order.qty, rem)
            order.qty -= take
            rem -= take
            if order.qty > EPS:
                kept.append(order)
            elif order.order_id != 0:
                self.order_index.pop(order.order_id, None)
        if kept:
            levels[ticks] = kept
        else:
            del levels[ticks]

    def apply_modify(self, ev: dict[str, Any]) -> None:
        oid = int(ev.get("order_id", 0))
        new_qty = float(ev.get("qty", 0.0))
        new_price = float(ev.get("price", 0.0))
        new_side = ev.get("side")
        if new_qty <= EPS:
            if oid != 0:
                self._remove_order_by_id(oid)
            return
        loc = self.order_index.get(oid) if oid != 0 else None
        if loc is None:
            if new_side in ("buy", "sell"):
                self.apply_add(new_side, new_price, new_qty, oid)
            return
        old_side, old_ticks = loc
        eff_side: Literal["buy", "sell"] = new_side if new_side in ("buy", "sell") else old_side
        new_ticks = _price_to_ticks(new_price) if new_price > 0.0 else old_ticks
        levels = self._side_map(old_side)
        q = levels.get(old_ticks)
        if q is not None and eff_side == old_side and new_ticks == old_ticks:
            for order in q:
                if order.order_id == oid:
                    # Strictly preserve FIFO queue position iff qty decreases in place.
                    if new_qty <= order.qty + EPS:
                        order.qty = new_qty
                        return
                    break
        # Price/side change or qty increase forfeits queue priority -> move to back.
        self._remove_order_by_id(oid)
        self.apply_add(eff_side, _ticks_to_price(new_ticks), new_qty, oid)

    def place_our_passive(self, side: Literal["buy", "sell"], price_ticks: int, qty: float) -> None:
        if price_ticks <= 0 or qty <= EPS:
            return
        levels = self._side_map(side)
        if price_ticks not in levels:
            levels[price_ticks] = deque()
        levels[price_ticks].append(_RestingOrder(order_id=OUR_ORDER_ID, qty=qty, is_ours=True))
        self.our_resting = _OurResting(side=side, price_ticks=price_ticks, remaining_qty=qty)

    def sweep_opposite(
        self,
        side: Literal["buy", "sell"],
        qty: float,
        *,
        rem_cash: float,
        unit_cash_factor: float,
        segments: list[tuple[float, float]],
    ) -> tuple[float, float]:
        rem = qty
        opp_levels = self.asks if side == "buy" else self.bids
        sorted_ticks = sorted(opp_levels.keys()) if side == "buy" else sorted(opp_levels.keys(), reverse=True)
        for ticks in sorted_ticks:
            if rem <= EPS:
                break
            px = _ticks_to_price(ticks)
            q = opp_levels[ticks]
            kept: deque[_RestingOrder] = deque()
            for order in q:
                if order.is_ours or rem <= EPS:
                    kept.append(order)
                    continue
                max_aff = rem_cash / (px * unit_cash_factor) if (side == "buy" and math.isfinite(rem_cash)) else math.inf
                take = min(rem, order.qty, max_aff)
                if take > EPS:
                    segments.append((px, take))
                    order.qty -= take
                    rem -= take
                    if side == "buy" and math.isfinite(rem_cash):
                        rem_cash = max(rem_cash - take * px * unit_cash_factor, 0.0)
                if order.qty > EPS:
                    kept.append(order)
                elif order.order_id != 0:
                    self.order_index.pop(order.order_id, None)
            if kept:
                opp_levels[ticks] = kept
            else:
                del opp_levels[ticks]
        return rem, rem_cash

    def _fill_our_passive(
        self,
        fill_qty: float,
        *,
        rem_cash: float,
        unit_cash_factor: float,
        segments: list[tuple[float, float]],
    ) -> float:
        if self.our_resting is None or fill_qty <= EPS:
            return rem_cash
        our = self.our_resting
        px = _ticks_to_price(our.price_ticks)
        max_aff = (
            rem_cash / (px * unit_cash_factor)
            if (our.side == "buy" and math.isfinite(rem_cash))
            else math.inf
        )
        take = min(fill_qty, our.remaining_qty, max_aff)
        if take <= EPS:
            return rem_cash
        segments.append((px, take))
        our.remaining_qty -= take
        if our.side == "buy" and math.isfinite(rem_cash):
            rem_cash = max(rem_cash - take * px * unit_cash_factor, 0.0)
        levels = self._side_map(our.side)
        q = levels.get(our.price_ticks)
        if q is not None:
            for idx, order in enumerate(q):
                if order.is_ours:
                    order.qty = our.remaining_qty
                    if order.qty <= EPS:
                        del q[idx]
                    break
            if not q:
                del levels[our.price_ticks]
        if our.remaining_qty <= EPS:
            self.our_resting = None
        return rem_cash

    def _consume_external_id(self, oid: int, qty: float) -> float:
        if oid == 0 or qty <= EPS:
            return 0.0
        loc = self.order_index.get(oid)
        if loc is None:
            return 0.0
        side, ticks = loc
        levels = self._side_map(side)
        q = levels.get(ticks)
        if q is None:
            self.order_index.pop(oid, None)
            return 0.0
        for idx, order in enumerate(q):
            if order.order_id == oid:
                take = min(order.qty, qty)
                order.qty -= take
                if order.qty <= EPS:
                    del q[idx]
                    self.order_index.pop(oid, None)
                    if not q:
                        del levels[ticks]
                return take
        return 0.0

    def apply_trade(
        self,
        ev: dict[str, Any],
        *,
        rem_cash: float,
        unit_cash_factor: float,
        segments: list[tuple[float, float]],
    ) -> float:
        qty = float(ev.get("qty", 0.0))
        if qty <= EPS:
            return rem_cash
        trade_ticks = _price_to_ticks(float(ev.get("price", 0.0)))
        aggr_side = ev.get("side")
        bid_oid = int(ev.get("bid_order_id", 0))
        ask_oid = int(ev.get("ask_order_id", 0))
        consumed_bid = False
        consumed_ask = False

        if self.our_resting is not None:
            our = self.our_resting
            # 1. Trade-through strictly fills our passive order immediately at our limit price.
            if (our.side == "buy" and 0 < trade_ticks < our.price_ticks) or (
                our.side == "sell" and trade_ticks > our.price_ticks
            ):
                rem_cash = self._fill_our_passive(
                    qty, rem_cash=rem_cash, unit_cash_factor=unit_cash_factor, segments=segments
                )
            elif trade_ticks == our.price_ticks:
                passive_oid = bid_oid if our.side == "buy" else ask_oid
                hits_side = (
                    (aggr_side == ("sell" if our.side == "buy" else "buy"))
                    or (passive_oid != 0 and self.order_index.get(passive_oid) == (our.side, our.price_ticks))
                    or (
                        aggr_side is None
                        and (
                            (our.side == "buy" and self.best_market_bid_ticks() == our.price_ticks)
                            or (our.side == "sell" and self.best_market_ask_ticks() == our.price_ticks)
                        )
                    )
                )
                if hits_side:
                    levels = self._side_map(our.side)
                    q = levels.get(our.price_ticks)
                    if q is not None:
                        our_pos = next((idx for idx, o in enumerate(q) if o.is_ours), None)
                        if our_pos is not None:
                            queue_ahead = sum(o.qty for o in list(q)[:our_pos] if not o.is_ours)
                            t_pos = (
                                next((idx for idx, o in enumerate(q) if (not o.is_ours) and o.order_id == passive_oid), None)
                                if passive_oid != 0
                                else None
                            )
                            if t_pos is not None and t_pos < our_pos:
                                consumed = self._consume_external_id(passive_oid, qty)
                                if our.side == "buy":
                                    consumed_bid = True
                                else:
                                    consumed_ask = True
                                spillover = max(qty - consumed, 0.0)
                                if spillover > EPS and (queue_ahead - consumed) <= EPS:
                                    rem_cash = self._fill_our_passive(
                                        spillover,
                                        rem_cash=rem_cash,
                                        unit_cash_factor=unit_cash_factor,
                                        segments=segments,
                                    )
                            elif t_pos is not None and t_pos >= our_pos:
                                _ = self._consume_external_id(passive_oid, qty)
                                if our.side == "buy":
                                    consumed_bid = True
                                else:
                                    consumed_ask = True
                                if queue_ahead <= EPS:
                                    rem_cash = self._fill_our_passive(
                                        qty,
                                        rem_cash=rem_cash,
                                        unit_cash_factor=unit_cash_factor,
                                        segments=segments,
                                    )
                            else:
                                # Anonymous / pre-session passive trade drains queue front-to-back.
                                rem_trade = qty
                                while rem_trade > EPS and q and not q[0].is_ours:
                                    front = q[0]
                                    take = min(front.qty, rem_trade)
                                    front.qty -= take
                                    rem_trade -= take
                                    if front.qty <= EPS:
                                        q.popleft()
                                        if front.order_id != 0:
                                            self.order_index.pop(front.order_id, None)
                                if rem_trade > EPS and q and q[0].is_ours:
                                    rem_cash = self._fill_our_passive(
                                        rem_trade,
                                        rem_cash=rem_cash,
                                        unit_cash_factor=unit_cash_factor,
                                        segments=segments,
                                    )

        if not consumed_bid and bid_oid != 0:
            self._consume_external_id(bid_oid, qty)
        if not consumed_ask and ask_oid != 0:
            self._consume_external_id(ask_oid, qty)
        return rem_cash


def _find_lob_opening_inject_idx(events: Sequence[dict[str, Any]]) -> int:
    has_bid = False
    has_ask = False
    saw_add = False
    for idx, ev in enumerate(events):
        etype = ev["event_type"]
        if etype == "add":
            saw_add = True
            if ev.get("side") == "buy":
                has_bid = True
            elif ev.get("side") == "sell":
                has_ask = True
        elif (has_bid and has_ask) or (saw_add and etype == "trade"):
            return idx
    return len(events)


def oracle_lob_fifo_replay(
    mbo_events: Sequence[dict[str, Any]],
    side: Literal["buy", "sell"],
    order_qty: float,
    *,
    exec_field: Literal["open", "close", "vwap"] = "open",
    avail_cash: float = math.inf,
    buy_comm_rate: float = 0.0,
    buy_extra_rate: float = 0.0,
    min_commission: float = 0.0,
    lot_size: float | None = None,
    contract_mult: float = 1.0,
) -> dict[str, Any]:
    """Independent pure-Python deque price-time FIFO MBO LimitOrderBook replay oracle."""
    if not mbo_events or order_qty <= EPS:
        return {
            "filled_qty": 0.0,
            "filled_notional": 0.0,
            "fill_vwap": 0.0,
            "spread_bps": 0.0,
            "impact_bps": 0.0,
            "total_bps": 0.0,
            "segments": [],
        }

    open_idx = _find_lob_opening_inject_idx(mbo_events)
    inject_idx = max(open_idx, (9 * len(mbo_events)) // 10) if exec_field == "close" else open_idx

    book = _OracleLobBook()
    segments: list[tuple[float, float]] = []
    mult = max(contract_mult, EPS)
    unit_cash_factor = mult * (1.0 + max(buy_comm_rate + buy_extra_rate, 0.0))
    rem_cash = avail_cash

    def _apply_raw(ev: dict[str, Any]) -> None:
        nonlocal rem_cash
        et = ev["event_type"]
        if et == "add":
            if ev.get("side") in ("buy", "sell"):
                book.apply_add(ev["side"], float(ev["price"]), float(ev["qty"]), int(ev.get("order_id", 0)))
        elif et == "cancel":
            book.apply_cancel(ev)
        elif et == "modify":
            book.apply_modify(ev)
        elif et == "trade":
            rem_cash = book.apply_trade(
                ev, rem_cash=rem_cash, unit_cash_factor=unit_cash_factor, segments=segments
            )

    for ev in mbo_events[:inject_idx]:
        _apply_raw(ev)

    best_bid_t = book.best_market_bid_ticks()
    best_ask_t = book.best_market_ask_ticks()
    if best_bid_t is not None and best_ask_t is not None:
        arrival_mid = 0.5 * (_ticks_to_price(best_bid_t) + _ticks_to_price(best_ask_t))
    elif best_ask_t is not None:
        arrival_mid = _ticks_to_price(best_ask_t)
    elif best_bid_t is not None:
        arrival_mid = _ticks_to_price(best_bid_t)
    else:
        arrival_mid = 0.0

    if side == "buy":
        if best_ask_t is not None and _ticks_to_price(best_ask_t) >= arrival_mid:
            arrival_touch = _ticks_to_price(best_ask_t)
        else:
            arrival_touch = arrival_mid
    else:
        if best_bid_t is not None and _ticks_to_price(best_bid_t) <= arrival_mid:
            arrival_touch = _ticks_to_price(best_bid_t)
        else:
            arrival_touch = arrival_mid

    passive_first = exec_field == "vwap"
    if passive_first:
        own_t = best_bid_t if side == "buy" else best_ask_t
        if own_t is not None:
            book.place_our_passive(side, own_t, order_qty)
        else:
            rem_qty, rem_cash = book.sweep_opposite(
                side, order_qty, rem_cash=rem_cash, unit_cash_factor=unit_cash_factor, segments=segments
            )
            if rem_qty > EPS:
                fallback_t = book.best_market_bid_ticks() if side == "buy" else book.best_market_ask_ticks()
                if fallback_t is None:
                    fallback_t = _price_to_ticks(arrival_mid)
                if fallback_t > 0:
                    book.place_our_passive(side, fallback_t, rem_qty)
    else:
        rem_qty, rem_cash = book.sweep_opposite(
            side, order_qty, rem_cash=rem_cash, unit_cash_factor=unit_cash_factor, segments=segments
        )
        if rem_qty > EPS:
            rest_t = (
                book.best_market_bid_ticks() or book.best_market_ask_ticks()
                if side == "buy"
                else book.best_market_ask_ticks() or book.best_market_bid_ticks()
            )
            if rest_t is None:
                rest_t = _price_to_ticks(arrival_mid)
            if rest_t > 0:
                book.place_our_passive(side, rest_t, rem_qty)

    for ev in mbo_events[inject_idx:]:
        if book.our_resting is None:
            break
        _apply_raw(ev)

    if side == "buy":
        filled_qty, raw_notional = _trim_buy_segments_to_cash_and_lot(
            segments,
            lot_size,
            avail_cash,
            buy_comm_rate,
            buy_extra_rate,
            min_commission,
            mult,
        )
    else:
        filled_qty, raw_notional = _trim_segments_to_lot(segments, lot_size)

    if filled_qty <= EPS:
        return {
            "filled_qty": 0.0,
            "filled_notional": 0.0,
            "fill_vwap": 0.0,
            "spread_bps": 0.0,
            "impact_bps": 0.0,
            "total_bps": 0.0,
            "segments": [],
        }

    fill_vwap = raw_notional / filled_qty
    spread_bps, impact_bps, total_bps = _compute_bps_breakdown(
        side, arrival_mid, arrival_touch, fill_vwap
    )
    return {
        "filled_qty": filled_qty,
        "filled_notional": raw_notional * mult,
        "fill_vwap": fill_vwap,
        "spread_bps": spread_bps,
        "impact_bps": impact_bps,
        "total_bps": total_bps,
        "segments": list(segments),
    }
