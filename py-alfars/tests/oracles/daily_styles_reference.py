"""CR-143 genuine Data export checked with NumPy and SciPy LAPACK least squares.

This consumes observations; it never manufactures financial rows. SciPy solves
OLS/WLS independently of the native centered normal equations.
"""

from __future__ import annotations

import json
import sys

import numpy as np
from scipy.linalg import lstsq
from scipy.stats import zscore


def verify(data: dict) -> dict:
    n = len(data["symbols"])
    h = len(data["dates"])
    assert n >= 1
    assert data["asset_keys"] == sorted(set(data["asset_keys"]))
    assert len(set(data["symbols"])) == n
    population = np.asarray(data.get("normalization_rows", range(n)), dtype=int)
    assert population.size > 0
    assert np.array_equal(population, np.unique(population))
    assert population[0] >= 0 and population[-1] < n
    if "normalization_keys" in data:
        assert data["normalization_keys"] == [data["asset_keys"][i] for i in population]
    if "rank_source" in data:
        scored = [
            (close * shares, symbol)
            for symbol, close, shares in data["rank_source"]
            if symbol is not None
            and not symbol.endswith(".BJ")
            and close is not None
            and shares is not None
        ]
        assert all(np.isfinite(value) for value, _ in scored)
        expected = sorted(scored, key=lambda row: (-row[0], row[1]))[:4000]
        assert sorted(data["symbols"]) == sorted(symbol for _, symbol in expected)
    d = data["declaration"]
    expected_history = max(
        d["beta_lookback_sessions"] + 1,
        d["momentum_lookback_sessions"] + 1,
        d["liquidity_sessions"],
    ) + d.get("suspension_warmup_sessions", 0)
    assert h == expected_history
    fields = {
        name: np.asarray(field["values"], dtype=float).reshape(h, n)
        for name, field in data["fields"].items()
    }
    masks = {
        name: np.asarray(field["missing"], dtype=bool).reshape(h, n)
        for name, field in data["fields"].items()
    }
    original_masks = {name: value.copy() for name, value in masks.items()}
    original_close = fields["close"].copy()
    derived = {name: np.zeros((h, n), dtype=bool) for name in fields}
    before_listing = np.zeros((h, n), dtype=bool)
    if d.get("verified_suspensions", False):
        suspended = np.asarray(data["whole_day"], dtype=bool).reshape(h, n)
        known = np.asarray(data.get("suspension_known", [True] * (h * n))).reshape(h, n)
        suspended &= known
        before_listing = np.asarray(data["before_listing"], dtype=bool).reshape(h, n)
        row = np.broadcast_to(np.arange(h)[:, None], (h, n))
        col = np.broadcast_to(np.arange(n)[None, :], (h, n))
        for name, values in fields.items():
            missing = masks[name]
            eligible = missing & suspended & ~before_listing
            if name == "turnover_rate":
                derived[name] = eligible
                values[eligible] = 0
            else:
                # Last actual observation OR chain-breaking event, independently
                # computed as a vectorized index scan. Never a future/back fill.
                event = ~missing | ~suspended | before_listing
                source = np.maximum.accumulate(np.where(event, row, -1), axis=0)
                safe = np.maximum(source, 0)
                eligible &= (source >= 0) & ~missing[safe, col] & ~before_listing[safe, col]
                derived[name] = eligible
                values[eligible] = values[safe[eligible], col[eligible]]
            missing[derived[name]] = False
    raw = np.full((n, 7), np.nan)
    reasons = np.full((n, 7), None, dtype=object)
    counts = np.zeros((n, 7), dtype=int)
    estimated_counts = np.zeros((n, 7), dtype=int)
    close = fields["close"]
    cm = masks["close"]
    index_close = np.asarray(data["index"])
    market = index_close[1:] / index_close[:-1] - 1

    for k, name in [(0, "total_mv"), (6, "pb")]:
        v = fields[name][-1]
        present = ~masks[name][-1]
        valid = present & np.isfinite(v) & ((v > 0) if k == 0 else (v != 0))
        raw[valid, k] = np.log(v[valid]) if k == 0 else 1 / v[valid]
        counts[:, k] = present
        reasons[~present, k] = "SourceMissing"
        reasons[present & ~valid, k] = "UndefinedArithmetic"

    targets = np.flatnonzero(np.isfinite(raw[:, 0]))
    peers = population[np.isfinite(raw[population, 0])]
    counts[:, 1] = counts[:, 0]
    reasons[:, 1] = reasons[:, 0]
    if len(peers) < 3:
        reasons[targets, 1] = "InsufficientHistory"
    elif np.std(raw[peers, 0], ddof=1) == 0:
        reasons[targets, 1] = "UndefinedArithmetic"
    else:
        z = zscore(raw[peers, 0], ddof=1)
        applied = (raw[targets, 0] - np.mean(raw[peers, 0])) / np.std(raw[peers, 0], ddof=1)
        design = np.column_stack([np.ones(len(peers)), z])
        weights = np.sqrt(fields["total_mv"][-1, peers])
        root_w = np.sqrt(weights)
        coef, _, rank, _ = lstsq(design * root_w[:, None], z**3 * root_w)
        assert rank == 2
        raw[targets, 1] = applied**3 - np.column_stack([np.ones(len(targets)), applied]) @ coef

    for i in range(n):
        w = d["beta_lookback_sessions"]
        start = max(0, h - w - 1)
        valid = ~cm[start:, i] & np.isfinite(close[start:, i]) & (close[start:, i] > 0)
        pair_mask = valid[1:] & valid[:-1]
        actual_valid = (
            ~original_masks["close"][start:, i]
            & np.isfinite(original_close[start:, i])
            & (original_close[start:, i] > 0)
        )
        actual_pairs = (actual_valid[1:] & actual_valid[:-1]).sum()
        counts[i, [2, 4]] = pair_mask.sum()
        if h <= w:
            reasons[i, [2, 4]] = "InsufficientHistory"
        elif np.any(~cm[start:, i] & ~valid):
            reasons[i, [2, 4]] = "UndefinedArithmetic"
        elif actual_pairs < d["beta_minimum_observations"]:
            reasons[i, [2, 4]] = "InsufficientHistory"
        else:
            prev = close[start:-1, i][pair_mask]
            curr = close[start + 1 :, i][pair_mask]
            y = curr / prev - 1
            x = market[start:][pair_mask]
            design = np.column_stack([np.ones(len(x)), x])
            coef, _, rank, _ = lstsq(design, y)
            if rank != 2:
                reasons[i, [2, 4]] = "UndefinedArithmetic"
            else:
                raw[i, 2] = coef[1]
                residuals = y - design @ coef
                raw[i, 4] = np.sqrt(residuals @ residuals / (len(y) - 2))

        endpoints = [
            h - 1 - d[key] for key in ("momentum_lookback_sessions", "momentum_skip_sessions")
        ]
        counts[i, 3] = sum(t >= 0 and not cm[t, i] for t in endpoints)
        a, b = endpoints
        if a >= 0 and d.get("estimate_ipo_momentum", False) and before_listing[a, i]:
            listed = np.flatnonzero(~before_listing[a + 1 : b + 1, i])
            seed = int(a + 1 + listed[0]) if listed.size else None
            end = b if seed is None else seed
            if seed is not None and cm[[seed, b], i].any():
                reasons[i, 3] = "SourceMissing"
            elif seed is not None and (
                np.any(close[[seed, b], i] <= 0) or not np.isfinite(close[[seed, b], i]).all()
            ):
                reasons[i, 3] = "UndefinedArithmetic"
            else:
                # Chronological log changes telescope independently of Rust's
                # two endpoint ratios. Interior gaps are not invented prices;
                # the descriptor itself requires only the seed and endpoint.
                market_part = np.diff(np.log(index_close[a : end + 1])).sum()
                stock_part = 0.0
                if seed is not None:
                    prices = close[seed : b + 1, i]
                    observed = ~cm[seed : b + 1, i] & np.isfinite(prices) & (prices > 0)
                    stock_part = np.diff(np.log(prices[observed])).sum()
                raw[i, 3] = market_part + stock_part
                estimated_counts[i, 3] = end - a
        elif min(endpoints) < 0 or before_listing[endpoints, i].any():
            reasons[i, 3] = "InsufficientHistory"
        elif cm[endpoints, i].any():
            reasons[i, 3] = "SourceMissing"
        elif np.any(close[endpoints, i] <= 0) or not np.isfinite(close[endpoints, i]).all():
            reasons[i, 3] = "UndefinedArithmetic"
        else:
            raw[i, 3] = np.log(close[endpoints[1], i] / close[endpoints[0], i])

        window = fields["turnover_rate"][-d["liquidity_sessions"] :, i]
        missing = masks["turnover_rate"][-d["liquidity_sessions"] :, i]
        counts[i, 5] = (~missing).sum()
        if h < d["liquidity_sessions"]:
            reasons[i, 5] = "InsufficientHistory"
        elif missing.any():
            reasons[i, 5] = "SourceMissing"
        elif not np.isfinite(window).all() or np.any(window < 0) or window.mean() <= 0:
            reasons[i, 5] = "UndefinedArithmetic"
        else:
            raw[i, 5] = np.log(window.mean())

    scaled = raw.copy()
    for k in range(7):
        good = np.isfinite(raw[:, k])
        fit_rows = population[good[population]]
        column = raw[fit_rows, k]
        applied = raw[good, k]
        q = d["winsorize_quantile"]
        if q is not None and len(column):
            ordered = np.sort(column)
            lo = ordered[int(np.floor(q * (len(column) - 1)))]
            hi = ordered[int(np.ceil((1 - q) * (len(column) - 1)))]
            column = np.clip(column, lo, hi)
            applied = np.clip(applied, lo, hi)
        if len(column) < 2 or np.std(column, ddof=1) == 0:
            scaled[good, k] = np.nan
            reasons[good, k] = "ConstantCrossSection"
        else:
            scaled[good, k] = (applied - np.mean(column)) / np.std(column, ddof=1)
    derived_counts = np.zeros((n, 7), dtype=int)
    if d.get("verified_suspensions", False):
        for k, name in [(0, "total_mv"), (1, "total_mv"), (6, "pb")]:
            counts[:, k] = ~original_masks[name][-1]
            derived_counts[:, k] = derived[name][-1]
        for i in range(n):
            endpoints = [
                h - 1 - d[key] for key in ("momentum_lookback_sessions", "momentum_skip_sessions")
            ]
            endpoints = [t for t in endpoints if t >= 0]
            counts[i, 3] = (~original_masks["close"][endpoints, i]).sum()
            derived_counts[i, 3] = derived["close"][endpoints, i].sum()
            start = max(0, h - d["liquidity_sessions"])
            counts[i, 5] = (~original_masks["turnover_rate"][start:, i]).sum()
            derived_counts[i, 5] = derived["turnover_rate"][start:, i].sum()
            start = max(0, h - d["beta_lookback_sessions"] - 1)
            present = (
                ~original_masks["close"][start:, i]
                & np.isfinite(original_close[start:, i])
                & (original_close[start:, i] > 0)
            )
            counts[i, [2, 4]] = (present[1:] & present[:-1]).sum()
            derived_counts[i, [2, 4]] = derived["close"][start:, i].sum()
    errors = {}
    for name, expected in [("raw", raw), ("values", scaled)]:
        actual = np.asarray(data[name], dtype=float).reshape(n, 7)
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10, equal_nan=True)
        errors[name] = float(np.nanmax(abs(actual - expected)))
    np.testing.assert_array_equal(counts, np.asarray(data["counts"]).reshape(n, 7))
    np.testing.assert_array_equal(reasons, np.asarray(data["reasons"], dtype=object).reshape(n, 7))
    if "derived_counts" in data:
        np.testing.assert_array_equal(
            derived_counts, np.asarray(data["derived_counts"]).reshape(n, 7)
        )
    if "estimated_counts" in data:
        np.testing.assert_array_equal(
            estimated_counts, np.asarray(data["estimated_counts"]).reshape(n, 7)
        )
    if "returns" in data:
        output = data["returns"]
        rows = np.flatnonzero(
            (~cm[-61:] & np.isfinite(close[-61:]) & (close[-61:] > 0)).all(axis=0)
        )
        np.testing.assert_array_equal(output["rows"], rows)
        assert output["keys"] == [data["asset_keys"][i] for i in rows]
        expected = close[-60:, rows] / close[-61:-1, rows] - 1
        actual = np.asarray(output["values"]).reshape(60, len(rows))
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
        flags = derived["close"][-60:, rows] | derived["close"][-61:-1, rows]
        np.testing.assert_array_equal(np.asarray(output["derived"]).reshape(60, len(rows)), flags)
        errors["returns"] = float(np.max(abs(actual - expected)))
    return {
        "assets": n,
        "styles": 7,
        "dates": h,
        "max_abs_errors": errors,
        "available_by_style": np.isfinite(scaled).sum(axis=0).tolist(),
        "complete_assets": int(np.isfinite(scaled).all(axis=1).sum()),
        "market_estimated_assets": int(np.count_nonzero(estimated_counts[:, 3])),
        "return_assets": len(data.get("returns", {}).get("keys", [])),
    }


if __name__ == "__main__":
    print(json.dumps(verify(json.load(sys.stdin))))
