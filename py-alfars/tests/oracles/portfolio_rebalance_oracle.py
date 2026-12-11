"""Independent pure-Python + NumPy reference oracle for `alfars-portfolio` (ADR-014).

Contract:
- Strictly ZERO imports from `alfars` and ZERO third-party ML/solver/dataframe dependencies
  (`scipy`, `pandas`, `vectorbt`, `sklearn`, `cvxpy`, `clarabel`, `lightgbm`) — pure Python
  stdlib (`math`, `fractions`, `datetime`, `dataclasses`, `typing`, `collections.abc`) +
  `numpy` ONLY so this module executes hermetically inside minimal CI virtual environments.
- Algorithmically independent from Rust internals:
  - Multi-sleeve temporal carry-forward blending uses vectorized
    `np.searchsorted(..., side="right") - 1` + Python `datetime.timezone` civil-date
    projection rather than Rust's monotone stateful cursor loop and L0 `MarketTz`.
  - Lot-cap headroom (`max_lots_for_cap`), min+increment flooring (`floor_quantity`),
    and side-aware board-lot rounding (`round_to_board_lot`) include exact rational
    `fractions.Fraction` ground-truth routines to prove zero off-by-1 lot drift on tricky
    binary/decimal boundaries (`0.3 * 100`, `10.1 * 100`, `100.0 * 10.0`).
  - `Nearest` lot quantization explicitly implements IEEE-754 half-away-from-zero
    (`math.copysign(math.floor(abs(r) + 0.5), r)`) rather than Python/NumPy's banker's
    round-half-to-even.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from fractions import Fraction
from typing import Any, Literal

import numpy as np

LONG_ONLY_ZERO_TOL: float = 1e-12
POSITION_EPS: float = 1e-12
FULL_EXIT_WEIGHT_EPS: float = 1e-12
NOTIONAL_EPS: float = 1e-9
CAP_EPS: float = 1e-9
BUDGET_EPS: float = 1e-8


# ---------------------------------------------------------------------------
# Internal helpers (pure stdlib + NumPy)
# ---------------------------------------------------------------------------


def _fixed_order_sum(values: Sequence[float] | np.ndarray) -> float:
    total = 0.0
    for v in values:
        total += float(v)
    return total


def _parse_market_tz_minutes(market_tz: str) -> int:
    trimmed = market_tz.strip()
    low = trimmed.lower()
    if low in ("utc", "z"):
        return 0
    if low in ("asia/shanghai", "asia_shanghai"):
        return 8 * 60
    if trimmed.startswith(("UTC", "utc")):
        trimmed = trimmed[3:]
    if len(trimmed) == 6 and trimmed[0] in ("+", "-") and trimmed[3] == ":":
        sign = 1 if trimmed[0] == "+" else -1
        hh_s, mm_s = trimmed[1:3], trimmed[4:6]
        if hh_s.isdigit() and mm_s.isdigit():
            hh, mm = int(hh_s), int(mm_s)
            if mm < 60:
                total = sign * (hh * 60 + mm)
                if -1440 < total < 1440:
                    return total
    raise ValueError(f"invalid market_tz {market_tz!r}")


def _to_utc_micros(value: date | datetime | int | str) -> int:
    if isinstance(value, bool):
        raise TypeError("bool is not a valid date or timestamp")
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        delta = dt.astimezone(UTC) - datetime(1970, 1, 1, tzinfo=UTC)
        micros = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
        if micros < 0:
            raise ValueError("timestamp precedes UNIX epoch")
        return micros
    if isinstance(value, date):
        days = (value - date(1970, 1, 1)).days
        if days < 0:
            raise ValueError("date precedes UNIX epoch")
        return days * 86_400_000_000
    if isinstance(value, int):
        if value < 0:
            raise ValueError("timestamp integer must be non-negative")
        if 10_000_000 <= value <= 99_999_999:
            d = date(value // 10_000, (value // 100) % 100, value % 100)
            return (d - date(1970, 1, 1)).days * 86_400_000_000
        return value
    if isinstance(value, str):
        s = value.strip()
        if len(s) == 8 and s.isdigit():
            d = date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        else:
            d = date.fromisoformat(s)
        return (d - date(1970, 1, 1)).days * 86_400_000_000
    raise TypeError(f"unsupported timestamp type: {type(value).__name__}")


def _to_civil_date(value: date | datetime | int | str) -> date:
    if isinstance(value, bool):
        raise TypeError("bool is not a valid date")
    if isinstance(value, datetime):
        return value.astimezone(UTC).date() if value.tzinfo is not None else value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, int):
        if 10_000_000 <= value <= 99_999_999:
            return date(value // 10_000, (value // 100) % 100, value % 100)
        return datetime.fromtimestamp(value / 1_000_000.0, tz=UTC).date()
    if isinstance(value, str):
        s = value.strip()
        if len(s) == 8 and s.isdigit():
            return date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        return date.fromisoformat(s)
    raise TypeError(f"unsupported date type: {type(value).__name__}")


def _micros_to_utc_datetime(micros: int) -> datetime:
    secs, rem_us = divmod(micros, 1_000_000)
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=secs, microseconds=rem_us)


def round_half_away_from_zero(x: float) -> float:
    """IEEE-754 round-half-away-from-zero matching Rust `f64::round()`."""
    if not math.isfinite(x):
        return x
    if x == 0.0:
        return 0.0
    return math.copysign(math.floor(abs(x) + 0.5), x)


# ---------------------------------------------------------------------------
# 1. Long-Only Simplex Bridge & Multi-Sleeve Blending Oracle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlendedPortfolioOracleResult:
    dates: list[datetime]
    instruments: np.ndarray
    weights: np.ndarray
    allocation_weights: np.ndarray
    active_book_indices: np.ndarray


def project_long_only_weights_oracle(original: Sequence[float] | np.ndarray) -> np.ndarray:
    """Independent reference for `blend::project_long_only_weights` (1e-12 bridge)."""
    arr = np.asarray(original, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("weights must be 1D")
    effective = np.empty(arr.shape[0], dtype=np.float64)
    neg_mass = 0.0
    for idx, raw in enumerate(arr):
        w = float(raw)
        if not math.isfinite(w) or w < -LONG_ONLY_ZERO_TOL:
            raise ValueError(f"weight outside numerical-zero bridge: {w:.17e}")
        if w <= 0.0:
            if w < 0.0:
                neg_mass += -w
                if not math.isfinite(neg_mass) or neg_mass > LONG_ONLY_ZERO_TOL:
                    raise ValueError(f"aggregate negative mass exceeds bridge: {neg_mass:.17e}")
            effective[idx] = 0.0
        else:
            effective[idx] = w
    total = _fixed_order_sum(effective)
    if not math.isfinite(total) or abs(total - 1.0) > LONG_ONLY_ZERO_TOL:
        raise ValueError(f"effective long-only weights not fully invested: sum={total:.17e}")
    return effective


def blend_sleeves_oracle(
    sleeves: Sequence[
        Sequence[tuple[date | datetime | int | str, Sequence[int], Sequence[float]]]
    ],
    *,
    allocation: Literal["equal"] | Sequence[float] = "equal",
    market_tz: str = "UTC",
    window: tuple[date | datetime | int | str, date | datetime | int | str] | None = None,
    max_rebalance_dates: int | None = None,
    max_assets: int | None = None,
    max_target_cells: int | None = None,
) -> BlendedPortfolioOracleResult:
    """Independent `np.searchsorted` + `datetime.timezone` oracle for `blend_sleeves`."""
    if len(sleeves) == 0:
        raise ValueError("sleeve blending requires at least one sleeve")
    offset_min = _parse_market_tz_minutes(market_tz)
    tz_obj = timezone(timedelta(minutes=offset_min))
    n_sleeves = len(sleeves)

    if isinstance(allocation, str):
        if allocation != "equal":
            raise ValueError(f"invalid allocation {allocation!r}")
        common = 1.0 / float(n_sleeves)
        alloc_list = [common] * max(n_sleeves - 1, 0)
        alloc_list.append(1.0 - _fixed_order_sum(alloc_list))
        alloc = np.array(alloc_list, dtype=np.float64)
    else:
        alloc = np.asarray(allocation, dtype=np.float64)
        if alloc.ndim != 1 or alloc.shape[0] != n_sleeves:
            raise ValueError("fixed allocation length mismatch")
        if not np.all(np.isfinite(alloc)) or np.any(alloc <= 0.0):
            raise ValueError("fixed allocation weights must be finite positive")
    if abs(_fixed_order_sum(alloc) - 1.0) > LONG_ONLY_ZERO_TOL:
        raise ValueError("sleeve allocation sum must equal 1.0 within 1e-12")

    win_bounds: tuple[date, date] | None = None
    if window is not None:
        w_start, w_end = _to_civil_date(window[0]), _to_civil_date(window[1])
        if w_start > w_end:
            raise ValueError("window start exceeds end")
        win_bounds = (w_start, w_end)

    parsed_sleeves: list[tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]] = []
    common_first: int | None = None
    emitted_ts_set: set[int] = set()
    all_inst_chunks: list[np.ndarray] = []

    for s_idx, books in enumerate(sleeves):
        if len(books) == 0:
            raise ValueError(f"sleeve {s_idx} has no books")
        ts_list: list[int] = []
        inst_list: list[np.ndarray] = []
        w_list: list[np.ndarray] = []
        for at_raw, inst_raw, w_raw in books:
            ts = _to_utc_micros(at_raw)
            if ts_list and ts <= ts_list[-1]:
                raise ValueError(f"non-increasing rebalance timestamps in sleeve {s_idx}")
            ts_list.append(ts)

            inst_arr = np.asarray(inst_raw, dtype=np.uint64)
            w_arr = np.asarray(w_raw, dtype=np.float64)
            if inst_arr.ndim != 1 or w_arr.ndim != 1 or inst_arr.size == 0:
                raise ValueError("book instruments and weights must be non-empty 1D arrays")
            if inst_arr.size != w_arr.size:
                raise ValueError("book instruments/weights length mismatch")
            if inst_arr.size > 1 and np.any(np.diff(inst_arr.astype(np.int64)) <= 0):
                raise ValueError("book instruments must be strictly ascending without duplicates")
            proj_w = project_long_only_weights_oracle(w_arr)
            inst_list.append(inst_arr)
            w_list.append(proj_w)
            all_inst_chunks.append(inst_arr)

            if win_bounds is None:
                emitted_ts_set.add(ts)
            else:
                local_date = _micros_to_utc_datetime(ts).astimezone(tz_obj).date()
                if win_bounds[0] <= local_date <= win_bounds[1]:
                    emitted_ts_set.add(ts)

        if common_first is None:
            common_first = ts_list[0]
        elif ts_list[0] != common_first:
            raise ValueError("all sleeves must share the same first rebalance instant")
        parsed_sleeves.append((np.array(ts_list, dtype=np.int64), inst_list, w_list))

    out_ts = np.array(sorted(emitted_ts_set), dtype=np.int64)
    if out_ts.size == 0:
        raise ValueError("no emitted rebalance dates")
    union_inst = np.unique(np.concatenate(all_inst_chunks)).astype(np.uint64)
    if union_inst.size == 0:
        raise ValueError("empty union instrument axis")

    if max_rebalance_dates is not None and out_ts.size > max_rebalance_dates:
        raise MemoryError("rebalance date cap exceeded")
    if max_assets is not None and union_inst.size > max_assets:
        raise MemoryError("asset cap exceeded")
    if max_target_cells is not None and out_ts.size * union_inst.size > max_target_cells:
        raise MemoryError("target cell cap exceeded")

    n_dates = int(out_ts.size)
    n_inst = int(union_inst.size)
    weights_mat = np.zeros((n_dates, n_inst), dtype=np.float64)
    active_indices = np.empty((n_dates, n_sleeves), dtype=np.int64)

    # Vectorized step-hold carry-forward via `np.searchsorted(..., side="right") - 1`.
    for s_idx, (sleeve_ts, inst_list, w_list) in enumerate(parsed_sleeves):
        idx_vec = np.searchsorted(sleeve_ts, out_ts, side="right") - 1
        if np.any(idx_vec < 0):
            raise ValueError("target date precedes sleeve history")
        active_indices[:, s_idx] = idx_vec
        a_s = float(alloc[s_idx])
        for d_idx in range(n_dates):
            b_idx = int(idx_vec[d_idx])
            col_positions = np.searchsorted(union_inst, inst_list[b_idx])
            for pos, w_src in zip(col_positions, w_list[b_idx], strict=True):
                weights_mat[d_idx, int(pos)] += a_s * float(w_src)

    for d_idx in range(n_dates):
        row = weights_mat[d_idx]
        if not np.all(np.isfinite(row)) or np.any(row < 0.0):
            raise ValueError("blended row has invalid or negative entry")
        if abs(_fixed_order_sum(row) - 1.0) > LONG_ONLY_ZERO_TOL:
            raise ValueError("blended row sum violates 1e-12 conservation")

    return BlendedPortfolioOracleResult(
        dates=[_micros_to_utc_datetime(int(t)) for t in out_ts],
        instruments=union_inst,
        weights=weights_mat,
        allocation_weights=alloc,
        active_book_indices=active_indices,
    )


# ---------------------------------------------------------------------------
# 2. Mark-to-Market Valuation & Drifted Weights Oracle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MtmValuationOracleResult:
    nav: float
    holdings_value: float
    cash_ratio: float
    active_holdings: int
    position_values: np.ndarray
    drifted_weights: np.ndarray


def mtm_valuation_oracle(
    cash: float,
    shares: Sequence[float] | np.ndarray,
    prices: Sequence[float] | np.ndarray,
    *,
    fallback_prices: Sequence[float] | np.ndarray | None = None,
    contract_multipliers: Sequence[float] | np.ndarray | None = None,
    allow_short: bool = False,
) -> MtmValuationOracleResult:
    """Vectorized NumPy reference for `valuation::mark_to_market_into`."""
    if not math.isfinite(cash):
        raise ValueError("cash must be finite")
    q = np.asarray(shares, dtype=np.float64)
    p = np.asarray(prices, dtype=np.float64)
    if q.ndim != 1 or p.ndim != 1 or q.shape != p.shape:
        raise ValueError("shares and prices must be equal-length 1D arrays")
    if not np.all(np.isfinite(q)):
        raise ValueError("shares must be finite")
    n = q.shape[0]

    if fallback_prices is not None:
        fb = np.asarray(fallback_prices, dtype=np.float64)
        if fb.ndim != 1 or fb.shape[0] != n:
            raise ValueError("fallback_prices length mismatch")
    else:
        fb = np.full(n, np.nan, dtype=np.float64)

    if contract_multipliers is not None:
        mult = np.asarray(contract_multipliers, dtype=np.float64)
        if mult.ndim != 1 or mult.shape[0] != n:
            raise ValueError("contract_multipliers length mismatch")
        if not np.all(np.isfinite(mult)) or np.any(mult <= 0.0):
            raise ValueError("contract_multipliers must be finite positive")
    else:
        mult = np.ones(n, dtype=np.float64)

    p_valid = np.isfinite(p) & (p > 0.0)
    fb_valid = np.isfinite(fb) & (fb > 0.0)
    eff_px = np.where(p_valid, p, np.where(fb_valid, fb, 0.0))

    active_qty = (np.abs(q) > POSITION_EPS) if allow_short else (q > POSITION_EPS)
    active = active_qty & (eff_px > 0.0)
    pos_vals = np.where(active, q * eff_px * mult, 0.0)
    holdings_value = _fixed_order_sum(pos_vals)
    nav = float(cash) + holdings_value
    if not math.isfinite(holdings_value) or not math.isfinite(nav):
        raise ValueError("valuation overflowed to non-finite NAV")

    if nav > POSITION_EPS:
        drifted_w = pos_vals / nav
        cash_ratio = float(cash) / nav
    else:
        drifted_w = np.zeros(n, dtype=np.float64)
        cash_ratio = 0.0

    return MtmValuationOracleResult(
        nav=nav,
        holdings_value=holdings_value,
        cash_ratio=cash_ratio,
        active_holdings=int(np.count_nonzero(active)),
        position_values=pos_vals,
        drifted_weights=drifted_w,
    )


def strict_marked_nav_oracle(
    cash: float,
    quantities: Sequence[float] | np.ndarray,
    unit_prices: Sequence[float] | np.ndarray,
) -> float:
    """Fail-closed scalar NAV reference matching `valuation::strict_marked_nav`."""
    if not math.isfinite(cash):
        raise ValueError("cash must be finite")
    q = np.asarray(quantities, dtype=np.float64)
    p = np.asarray(unit_prices, dtype=np.float64)
    if q.ndim != 1 or p.ndim != 1 or q.shape != p.shape:
        raise ValueError("quantities and unit_prices must have matching 1D shapes")
    if not np.all(np.isfinite(q)):
        raise ValueError("quantities must be finite")
    if not np.all(np.isfinite(p)) or np.any(p <= 0.0):
        raise ValueError("unit_prices must be finite positive")
    nav = float(cash) + _fixed_order_sum(q * p)
    if not math.isfinite(nav) or nav <= 0.0:
        raise ValueError("strict NAV must be finite positive")
    return nav


# ---------------------------------------------------------------------------
# 3. Weight-Level Deadzone & Unified Mandatory Full-Exit Oracle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeadzoneOracleResult:
    target_values: np.ndarray
    any_trade: bool
    suppressed_count: int
    full_exit_count: int
    traded_mask: np.ndarray


def deadzone_filter_oracle(
    nav: float,
    current_values: Sequence[float] | np.ndarray,
    current_weights: Sequence[float] | np.ndarray,
    target_weights: Sequence[float] | np.ndarray,
    *,
    min_trade_delta: float = 0.0,
    allow_short: bool = False,
    exec_prices: Sequence[float] | np.ndarray | None = None,
) -> DeadzoneOracleResult:
    """Vectorized NumPy boolean-mask oracle for `deadzone::apply_weight_deadzone_into`."""
    if not math.isfinite(nav) or nav < 0.0:
        raise ValueError("nav must be finite non-negative")
    if not math.isfinite(min_trade_delta) or min_trade_delta < 0.0:
        raise ValueError("min_trade_delta must be finite non-negative")
    cv = np.asarray(current_values, dtype=np.float64)
    cw_raw = np.asarray(current_weights, dtype=np.float64)
    tw_raw = np.asarray(target_weights, dtype=np.float64)
    if cv.ndim != 1 or cw_raw.shape != cv.shape or tw_raw.shape != cv.shape:
        raise ValueError("deadzone input slice length mismatch")
    n = cv.shape[0]

    if exec_prices is not None:
        ep = np.asarray(exec_prices, dtype=np.float64)
        if ep.ndim != 1 or ep.shape[0] != n:
            raise ValueError("exec_prices length mismatch")
        has_exec = np.isfinite(ep) & (ep > 0.0)
    else:
        has_exec = np.ones(n, dtype=bool)

    tw_clean = np.where(np.isfinite(tw_raw), tw_raw, 0.0)
    w_t = tw_clean if allow_short else np.maximum(tw_clean, 0.0)
    cur_w = np.where(np.isfinite(cw_raw), cw_raw, 0.0)
    dw = np.abs(w_t - cur_w)
    must_exit = (np.abs(w_t) <= FULL_EXIT_WEIGHT_EPS) & (np.abs(cur_w) > FULL_EXIT_WEIGHT_EPS)

    if min_trade_delta > 0.0:
        traded = has_exec & (must_exit | (dw >= min_trade_delta))
        suppressed = has_exec & (~traded) & (dw > FULL_EXIT_WEIGHT_EPS)
        exits = has_exec & must_exit
    else:
        traded = has_exec & (must_exit | (dw > FULL_EXIT_WEIGHT_EPS))
        suppressed = np.zeros(n, dtype=bool)
        exits = has_exec & must_exit

    # Bit-exact current_values retention on non-traded entries.
    target_values = np.where(traded, w_t * float(nav), cv)
    return DeadzoneOracleResult(
        target_values=target_values,
        any_trade=bool(np.any(traded)),
        suppressed_count=int(np.count_nonzero(suppressed)),
        full_exit_count=int(np.count_nonzero(exits)),
        traded_mask=traded,
    )


# ---------------------------------------------------------------------------
# 4. Canonical Lot Quantization, Min+Increment & Exact-Rational Cap Oracle
# ---------------------------------------------------------------------------


def max_lots_for_cap_exact_rational(
    cur_shares: float,
    unit_price: float,
    lot_size: float,
    cap: float | None,
) -> float | None:
    """Exact `fractions.Fraction` rational ground truth for `rounding::max_lots_for_cap`."""
    if cap is None:
        return None
    if math.isinf(cap) and cap > 0.0:
        return None
    if (
        not math.isfinite(cap)
        or not math.isfinite(cur_shares)
        or not math.isfinite(unit_price)
        or unit_price <= 0.0
        or not math.isfinite(lot_size)
        or lot_size <= 0.0
    ):
        return 0.0
    f_cur = Fraction(cur_shares)
    f_px = Fraction(unit_price)
    f_lot = Fraction(lot_size)
    f_cap = Fraction(cap) + Fraction(CAP_EPS)
    headroom = f_cap - f_cur * f_px
    if headroom <= 0:
        return 0.0
    k = int(headroom // (f_px * f_lot))
    while k >= 1 and (f_cur + k * f_lot) * f_px > f_cap:
        k -= 1
    return float(max(k, 0))


def round_order_qty_oracle(
    raw_qty: float,
    lot_size: float | None,
    policy: Literal["floor", "nearest", "greedy_topup"],
    max_qty: float,
    odd_lot_full_exit: bool,
) -> float:
    """Independent reference for `rounding::round_order_qty`."""
    max_bound = 0.0 if math.isnan(max_qty) else max(max_qty, 0.0)
    if odd_lot_full_exit:
        return max_bound if math.isfinite(max_bound) else 0.0
    clamped = 0.0 if math.isnan(raw_qty) else min(max(raw_qty, 0.0), max_bound)
    if not math.isfinite(clamped):
        return 0.0
    if lot_size is None or not math.isfinite(lot_size) or lot_size <= POSITION_EPS:
        return clamped
    ratio = clamped / lot_size
    if policy in ("floor", "greedy_topup"):
        lots = math.floor(ratio)
    elif policy == "nearest":
        lots = round_half_away_from_zero(ratio)
    else:
        raise ValueError(f"unknown lot_rounding policy: {policy!r}")
    max_lots = (
        math.inf
        if math.isinf(max_bound)
        else float(math.floor((max_bound + CAP_EPS) / lot_size))
    )
    return float(min(max(lots, 0.0), max_lots) * lot_size)


def round_target_shares_oracle(
    target_value: float,
    unit_price: float,
    lot_size: float | None,
    policy: Literal["floor", "nearest", "greedy_topup"],
) -> float:
    """Independent reference for `rounding::round_target_shares`."""
    if (
        not math.isfinite(target_value)
        or abs(target_value) <= POSITION_EPS
        or not math.isfinite(unit_price)
        or unit_price <= POSITION_EPS
    ):
        return 0.0
    if lot_size is None or not math.isfinite(lot_size) or lot_size <= POSITION_EPS:
        return target_value / unit_price
    raw_lots = target_value / (unit_price * lot_size)
    if policy in ("floor", "greedy_topup"):
        rounded = math.trunc(raw_lots)
    elif policy == "nearest":
        rounded = round_half_away_from_zero(raw_lots)
    else:
        raise ValueError(f"unknown lot_rounding policy: {policy!r}")
    shares = float(rounded * lot_size)
    return 0.0 if shares == 0.0 else shares


def floor_quantity_exact_rational(quantity: float, minimum: float, increment: float) -> float:
    """Exact `fractions.Fraction` reference for `rounding::floor_quantity`."""
    if (
        not math.isfinite(quantity)
        or not math.isfinite(minimum)
        or not math.isfinite(increment)
        or minimum < 0.0
        or increment <= 0.0
    ):
        return 0.0
    f_q = Fraction(quantity)
    f_m = Fraction(minimum)
    f_inc = Fraction(increment)
    if f_q + Fraction(POSITION_EPS) < f_m:
        return 0.0
    steps = max(0, int((f_q - f_m) // f_inc))
    return float(f_m + steps * f_inc)


def floor_integer_lots_oracle(quantity: int, increment: int) -> int:
    """Exact integer reference for `rounding::floor_integer_lots`."""
    if increment <= 0:
        raise ValueError("increment must be positive")
    return (quantity // increment) * increment


def round_to_board_lot_exact_rational(
    qty: float, board_lot: float, side: Literal["buy", "sell"]
) -> float:
    """Exact `fractions.Fraction` reference for `rounding::round_to_board_lot`."""
    if not math.isfinite(board_lot) or board_lot <= 0.0 or not math.isfinite(qty):
        return qty
    ratio = Fraction(qty) / Fraction(board_lot)
    if side == "buy":
        lots = math.floor(ratio)
    elif side == "sell":
        lots = math.ceil(ratio)
    else:
        raise ValueError(f"unknown side {side!r}")
    return float(Fraction(lots) * Fraction(board_lot))


def lot_rounding_and_cap_oracle(
    *,
    cur_shares: float,
    unit_price: float,
    lot_size: float | None,
    cap: float | None,
    raw_qty: float,
    policy: Literal["floor", "nearest", "greedy_topup"],
    max_qty: float,
    odd_lot_full_exit: bool,
) -> dict[str, float | None]:
    """Bundle exact-rational cap headroom and order lot quantization reference checks."""
    cap_lots = (
        max_lots_for_cap_exact_rational(cur_shares, unit_price, lot_size, cap)
        if lot_size is not None and math.isfinite(lot_size) and lot_size > 0.0
        else None
    )
    eff_max = max_qty if cap_lots is None else min(max_qty, cap_lots * float(lot_size or 1.0))
    rounded = round_order_qty_oracle(raw_qty, lot_size, policy, eff_max, odd_lot_full_exit)
    return {
        "max_lots_for_cap": cap_lots,
        "rounded_qty": rounded,
    }


# ---------------------------------------------------------------------------
# 5. End-to-End Dense Rebalance & T+1 TieredAccountSnapshot Oracle
# ---------------------------------------------------------------------------


def plan_order_intent_oracle(
    *,
    asset_index: int,
    reference_price: float,
    contract_multiplier: float,
    current_shares: float,
    target_value: float,
    cap_value: float | None,
    can_buy: bool = True,
    can_sell: bool = True,
    allow_short: bool = False,
    lot_size: float | None = None,
    lot_rounding: Literal["floor", "nearest", "greedy_topup"] = "floor",
    min_trade_notional: float = 0.0,
    allow_odd_lot_full_exit: bool = True,
) -> dict[str, Any] | None:
    """Independent reference for `planning::plan_order_intent`."""
    if not math.isfinite(current_shares) or not math.isfinite(target_value):
        raise ValueError("current_shares and target_value must be finite")
    if not math.isfinite(contract_multiplier) or contract_multiplier <= 0.0:
        raise ValueError("contract_multiplier must be finite positive")
    if not math.isfinite(min_trade_notional) or min_trade_notional < 0.0:
        raise ValueError("min_trade_notional must be finite non-negative")
    if cap_value is not None and math.isnan(cap_value):
        raise ValueError("cap_value must not be NaN")

    unit_px = reference_price * contract_multiplier
    if not math.isfinite(unit_px) or unit_px <= POSITION_EPS:
        return None
    cur_val = current_shares * unit_px
    delta_val = target_value - cur_val
    notional_eps = max(min_trade_notional, NOTIONAL_EPS)
    if abs(delta_val) <= notional_eps:
        return None

    has_lot = lot_size is not None and math.isfinite(lot_size) and lot_size > POSITION_EPS

    if delta_val < 0.0:
        if not can_sell or (not allow_short and current_shares <= POSITION_EPS):
            return None
        if allow_short:
            if abs(target_value) <= NOTIONAL_EPS:
                max_close = max(current_shares, 0.0)
                qty = round_order_qty_oracle(
                    max_close, lot_size, lot_rounding, max_close, allow_odd_lot_full_exit
                )
                is_full_close = abs(max_close - qty) <= POSITION_EPS
            elif has_lot:
                tgt_shares = round_target_shares_oracle(target_value, unit_px, lot_size, lot_rounding)
                if not allow_odd_lot_full_exit and abs(tgt_shares) <= POSITION_EPS and current_shares > POSITION_EPS:
                    qty = round_order_qty_oracle(
                        current_shares, lot_size, lot_rounding, current_shares, False
                    )
                    is_full_close = abs(current_shares - qty) <= POSITION_EPS
                else:
                    qty = max(current_shares - tgt_shares, 0.0)
                    is_full_close = abs(tgt_shares) <= POSITION_EPS
            else:
                qty = -delta_val / unit_px
                is_full_close = False
        elif target_value <= NOTIONAL_EPS:
            qty = round_order_qty_oracle(
                current_shares, lot_size, lot_rounding, current_shares, allow_odd_lot_full_exit
            )
            is_full_close = abs(current_shares - qty) <= POSITION_EPS
        else:
            raw_qty = min(-delta_val / unit_px, current_shares)
            qty = round_order_qty_oracle(raw_qty, lot_size, lot_rounding, current_shares, False)
            is_full_close = False

        if qty <= POSITION_EPS:
            return None
        return {
            "asset_index": asset_index,
            "side": "sell",
            "quantity": qty,
            "effective_target_value": target_value,
            "current_value": cur_val,
            "is_full_close": is_full_close,
        }

    # Buy path
    if not can_buy:
        return None
    if cap_value is not None:
        eff_tgt_val = min(target_value, cap_value if allow_short else max(cap_value, 0.0))
    else:
        eff_tgt_val = target_value
    eff_delta_val = eff_tgt_val - cur_val
    if eff_delta_val <= notional_eps:
        return None

    if allow_short:
        if abs(eff_tgt_val) <= NOTIONAL_EPS and current_shares < -POSITION_EPS:
            max_cover = -current_shares
            qty = round_order_qty_oracle(
                max_cover, lot_size, lot_rounding, max_cover, allow_odd_lot_full_exit
            )
            is_full_close = abs(max_cover - qty) <= POSITION_EPS
        elif has_lot:
            tgt_shares = round_target_shares_oracle(eff_tgt_val, unit_px, lot_size, lot_rounding)
            if not allow_odd_lot_full_exit and abs(tgt_shares) <= POSITION_EPS and current_shares < -POSITION_EPS:
                max_cover = -current_shares
                qty = round_order_qty_oracle(max_cover, lot_size, lot_rounding, max_cover, False)
                is_full_close = abs(max_cover - qty) <= POSITION_EPS
            else:
                qty = max(tgt_shares - current_shares, 0.0)
                is_full_close = abs(tgt_shares) <= POSITION_EPS
        else:
            qty = eff_delta_val / unit_px
            is_full_close = False
    else:
        if cap_value is not None and has_lot:
            cap_nonneg = max(cap_value, 0.0)
            cap_lots = max_lots_for_cap_exact_rational(
                current_shares, unit_px, float(lot_size), cap_nonneg
            )
            max_buy_qty = math.inf if cap_lots is None else cap_lots * float(lot_size)
            raw_buy_qty = (
                (target_value - cur_val) / unit_px
                if target_value > cap_nonneg
                else eff_delta_val / unit_px
            )
        elif cap_value is not None:
            raw_buy_qty = eff_delta_val / unit_px
            max_buy_qty = max(max(cap_value, 0.0) + NOTIONAL_EPS - cur_val, 0.0) / unit_px
        else:
            raw_buy_qty = eff_delta_val / unit_px
            max_buy_qty = math.inf
        qty = round_order_qty_oracle(raw_buy_qty, lot_size, lot_rounding, max_buy_qty, False)
        is_full_close = False

    if qty <= POSITION_EPS:
        return None
    return {
        "asset_index": asset_index,
        "side": "buy",
        "quantity": qty,
        "effective_target_value": eff_tgt_val,
        "current_value": cur_val,
        "is_full_close": is_full_close,
    }


def plan_portfolio_rebalance_oracle(
    cash: float,
    current_shares: Sequence[float] | np.ndarray,
    target_weights: Sequence[float] | np.ndarray,
    valuation_prices: Sequence[float] | np.ndarray,
    *,
    exec_prices: Sequence[float] | np.ndarray | None = None,
    fallback_prices: Sequence[float] | np.ndarray | None = None,
    contract_multipliers: Sequence[float] | np.ndarray | None = None,
    min_trade_delta: float = 0.0,
    lot_size: float | None = None,
    lot_rounding: Literal["floor", "nearest", "greedy_topup"] = "floor",
    max_position_values: Sequence[float] | np.ndarray | None = None,
    min_trade_notional: float = 0.0,
    allow_short: bool = False,
    allow_odd_lot_full_exit: bool = True,
) -> dict[str, Any]:
    """End-to-end independent oracle matching `alfars.plan_portfolio_rebalance`."""
    if lot_rounding not in ("floor", "nearest", "greedy_topup"):
        raise ValueError(f"unknown lot_rounding {lot_rounding!r}")
    if lot_size is not None and (not math.isfinite(lot_size) or lot_size <= 0.0):
        raise ValueError("lot_size must be finite positive when provided")
    if not math.isfinite(min_trade_delta) or min_trade_delta < 0.0:
        raise ValueError("min_trade_delta must be finite non-negative")
    if not math.isfinite(min_trade_notional) or min_trade_notional < 0.0:
        raise ValueError("min_trade_notional must be finite non-negative")

    shares = np.asarray(current_shares, dtype=np.float64)
    tw = np.asarray(target_weights, dtype=np.float64)
    val_px = np.asarray(valuation_prices, dtype=np.float64)
    n = shares.shape[0]
    if tw.shape != (n,) or val_px.shape != (n,):
        raise ValueError("input slice length mismatch")

    ep = val_px if exec_prices is None else np.asarray(exec_prices, dtype=np.float64)
    if ep.shape != (n,):
        raise ValueError("exec_prices length mismatch")
    mults = (
        np.ones(n, dtype=np.float64)
        if contract_multipliers is None
        else np.asarray(contract_multipliers, dtype=np.float64)
    )
    caps = (
        None
        if max_position_values is None
        else np.asarray(max_position_values, dtype=np.float64)
    )
    if caps is not None and (caps.shape != (n,) or np.any(np.isnan(caps))):
        raise ValueError("max_position_values must match length and contain no NaN")

    mtm = mtm_valuation_oracle(
        cash,
        shares,
        val_px,
        fallback_prices=fallback_prices,
        contract_multipliers=contract_multipliers,
        allow_short=allow_short,
    )
    if mtm.nav <= POSITION_EPS:
        return {
            "nav": mtm.nav,
            "holdings_value": mtm.holdings_value,
            "cash_ratio": mtm.cash_ratio,
            "active_holdings": mtm.active_holdings,
            "position_values": mtm.position_values,
            "drifted_weights": mtm.drifted_weights,
            "target_values": np.zeros(n, dtype=np.float64),
            "any_trade": False,
            "suppressed_count": 0,
            "full_exit_count": 0,
            "intents": [],
        }

    dz = deadzone_filter_oracle(
        mtm.nav,
        mtm.position_values,
        mtm.drifted_weights,
        tw,
        min_trade_delta=min_trade_delta,
        allow_short=allow_short,
        exec_prices=ep,
    )
    intents: list[dict[str, Any]] = []
    for i in range(n):
        if not bool(dz.traded_mask[i]):
            continue
        intent = plan_order_intent_oracle(
            asset_index=i,
            reference_price=float(ep[i]),
            contract_multiplier=float(mults[i]),
            current_shares=float(shares[i]),
            target_value=float(dz.target_values[i]),
            cap_value=None if caps is None else float(caps[i]),
            allow_short=allow_short,
            lot_size=lot_size,
            lot_rounding=lot_rounding,
            min_trade_notional=min_trade_notional,
            allow_odd_lot_full_exit=allow_odd_lot_full_exit,
        )
        if intent is not None:
            intents.append(intent)

    intents.sort(key=lambda row: (row["side"] == "buy", row["asset_index"]))
    return {
        "nav": mtm.nav,
        "holdings_value": mtm.holdings_value,
        "cash_ratio": mtm.cash_ratio,
        "active_holdings": mtm.active_holdings,
        "position_values": mtm.position_values,
        "drifted_weights": mtm.drifted_weights,
        "target_values": dz.target_values,
        "any_trade": dz.any_trade,
        "suppressed_count": dz.suppressed_count,
        "full_exit_count": dz.full_exit_count,
        "intents": intents,
    }


@dataclass(frozen=True)
class SnapshotPositionTier:
    settled_qty: float
    sellable_qty: float
    pending_buy_qty: float = 0.0
    pending_sell_qty: float = 0.0


def plan_rebalance_from_snapshot_oracle(
    *,
    targets: Sequence[tuple[int, float, float]],
    cash_available: float,
    cash_reserved: float,
    positions: Mapping[int, SnapshotPositionTier],
    prices: Mapping[int, float] | None = None,
    enforce_t1_sell_cap: bool = True,
) -> dict[str, Any]:
    """Independent reference for `planning::plan_rebalance_from_snapshot` T+1 netting & cash conservation.

    Each target is `(instrument_id, target_qty, target_value)`.
    """
    if not math.isfinite(cash_available) or cash_available < 0.0:
        raise ValueError("cash_available must be finite non-negative")
    if not math.isfinite(cash_reserved) or cash_reserved < 0.0:
        raise ValueError("cash_reserved must be finite non-negative")

    seen: set[int] = set()
    for inst, qty, val in targets:
        if inst in seen:
            raise ValueError(f"duplicate instrument {inst}")
        seen.add(inst)
        if not math.isfinite(qty) or not math.isfinite(val):
            raise ValueError(f"non-finite target for instrument {inst}")

    deltas: list[dict[str, Any]] = []
    for inst, target_qty, target_val in sorted(targets, key=lambda t: t[0]):
        tier = positions.get(inst, SnapshotPositionTier(0.0, 0.0, 0.0, 0.0))
        if (
            tier.pending_buy_qty < 0.0
            or tier.pending_sell_qty < 0.0
            or tier.sellable_qty < 0.0
            or tier.sellable_qty > max(tier.settled_qty, 0.0) + POSITION_EPS
        ):
            raise ValueError(f"invalid T+1 position tier for instrument {inst}")

        effective_qty = tier.settled_qty + tier.pending_buy_qty - tier.pending_sell_qty
        raw_delta = target_qty - effective_qty

        if prices is not None and inst in prices:
            ref_px = float(prices[inst])
            if not math.isfinite(ref_px) or ref_px <= 0.0:
                raise ValueError(f"invalid reference price for instrument {inst}")
        elif abs(target_qty) > POSITION_EPS:
            ref_px = target_val / target_qty
            if not math.isfinite(ref_px) or ref_px <= 0.0:
                raise ValueError(f"invalid derived price for instrument {inst}")
        elif abs(raw_delta) <= POSITION_EPS:
            ref_px = 0.0
        else:
            raise ValueError(f"explicit price required for zero-target liquidation of {inst}")

        if enforce_t1_sell_cap and raw_delta < -POSITION_EPS:
            rem_sell = max(tier.sellable_qty - tier.pending_sell_qty, 0.0)
            desired_sell = -raw_delta
            if desired_sell > rem_sell + POSITION_EPS:
                exec_delta = 0.0 if rem_sell <= POSITION_EPS else -rem_sell
                capped = True
            else:
                exec_delta = raw_delta
                capped = False
        else:
            exec_delta = raw_delta
            capped = False

        if abs(exec_delta) <= POSITION_EPS:
            exec_delta = 0.0

        deltas.append(
            {
                "instrument": inst,
                "target_qty": target_qty,
                "effective_qty": effective_qty,
                "raw_delta": raw_delta,
                "executable_delta": exec_delta,
                "sell_capped_by_t1": capped,
                "reference_price": ref_px,
                "estimated_notional": exec_delta * ref_px,
            }
        )

    sells = [
        {"instrument": d["instrument"], "side": "sell", "quantity": -d["executable_delta"]}
        for d in deltas
        if d["executable_delta"] < 0.0
    ]
    buys = [
        {"instrument": d["instrument"], "side": "buy", "quantity": d["executable_delta"]}
        for d in deltas
        if d["executable_delta"] > 0.0
    ]
    sell_proceeds = _fixed_order_sum(
        [-d["estimated_notional"] for d in deltas if d["executable_delta"] < 0.0]
    )
    buy_total = _fixed_order_sum(
        [d["estimated_notional"] for d in deltas if d["executable_delta"] > 0.0]
    )
    if buy_total > cash_available + sell_proceeds + BUDGET_EPS:
        raise ValueError(
            f"budget mismatch: buy_total={buy_total} > cash_available={cash_available} + sell_proceeds={sell_proceeds}"
        )

    return {
        "deltas": deltas,
        "sequence": sells + buys,
        "sell_proceeds": sell_proceeds,
        "buy_total": buy_total,
    }
