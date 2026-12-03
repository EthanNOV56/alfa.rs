"""Replay genuine consumer artifacts through the retained independent accounting reference."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from controlled_opt_reference import quantile_positions, verify_accounting


def verify(directory: Path, method: str) -> dict:
    def read(suffix):
        return json.loads((directory / f"{method}-{suffix}.json").read_text())

    data, state = read("market"), read("state")
    history = read("score-history")
    m = len(history["assets"])
    first, score_first, end = (history[key] for key in ("first", "score_first", "end"))
    native_membership = np.asarray(history["membership"]).reshape(-1, m)
    historical_states = np.asarray(history["states"]).reshape(-1, m)
    reasons = np.asarray(history["missing"]).reshape(-1, m)
    scores_history = np.asarray(history["values"], dtype=float).reshape(-1, m)
    expected_gaps = np.zeros((end - first + 1, m), dtype=bool)
    # Independent per-asset scan from the original fitted history. A request or
    # publication chunk boundary cannot create or forget an entry/resumption.
    for i in range(m):
        active_gap = False
        for row in range(score_first, end):
            t, s = row - history["state_first"], row - score_first
            if not native_membership[t, i]:
                active_gap = False
            elif reasons[s, i] is None:
                assert np.isfinite(scores_history[s, i])
                active_gap = False
            else:
                active_gap |= (
                    not native_membership[t - 1, i] or historical_states[t - 1, i] == "Suspended"
                )
                if row >= first:
                    expected_gaps[row - first + 1, i] = active_gap and reasons[s, i] in (
                        "Missing",
                        "NotInUniverse",
                        "NotTradable",
                    )
    np.testing.assert_array_equal(np.asarray(history["allowed"]).reshape(-1, m), expected_gaps)
    n, m = len(data["dates"]), len(data["assets"])
    assert data["dates"] == state["dates"]
    assert state["status"] == "complete" and state["completed_sessions"] == n - 1
    parts = [json.loads(path.read_text()) for path in directory.glob(f"{method}-chunk-*.json")]
    parts.sort(key=lambda part: part["first_original_row"])
    trace, daily = {}, {key: [] for key in ("returns", "net_pnl", "turnover")}
    pure, seen = np.zeros((n - 1, m, 7)), 0
    lookup = {key: i for i, key in enumerate(data["assets"])}
    native_scores = np.asarray(data["native_scores"], dtype=float).reshape(n, m)
    native_states = np.asarray(data["states"]).reshape(n, m)
    for part in parts:
        assert part["first_original_row"] == seen
        assert part["asset_keys"] == data["assets"]
        count = len(part["dates"])
        assert part["dates"] == data["dates"][seen : seen + count]
        # The retained simple accounting reference has no share-exchange branch;
        # exchange arithmetic is independently covered by its existing event oracle.
        assert not part["share_exchange"]["resolutions"]
        assert not part["share_exchange"]["released_locks"]
        assert not any(part["share_exchange"]["pending_values"])
        for key, values in part["trace"].items():
            width = len(values) // count
            assert width in (1, m) and len(values) == count * width
            trace.setdefault(key, []).extend(values[width if seen else 0 :])
        for key, values in daily.items():
            values.extend(part[key][1 if seen else 0 :])
        for offset, day in enumerate(part["diagnostics"]):
            decision = seen + offset + 1
            assert history["assets"] == data["assets"]
            excluded = {}
            for row in day["eligible_rows"]:
                column = day["storage_rows"][row]
                if native_states[decision, column] == "Suspended":
                    continue
                if expected_gaps[decision, column]:
                    excluded[data["assets"][column]] = reasons[
                        first + decision - 1 - score_first, column
                    ]
            assert {
                entry["asset_key"]: entry["reason"] for entry in day["unavailable_strategy_scores"]
            } == excluded
            scores = native_scores[decision].copy()
            scores[native_states[decision] == "Suspended"] = np.nan
            positions = quantile_positions(scores)
            actual = np.zeros(m)
            actual[day["storage_rows"]] = day["target_positions"]
            np.testing.assert_array_equal(actual, positions)
            report = day["pure"]
            rows = [lookup[key] for key in report["asset_keys"]]
            pure[seen + offset, rows] = np.asarray(report["weights"]).reshape(-1, 7)
        seen += count - 1
    assert seen == n - 1
    data.update(daily, trace=trace)
    data.update(
        pure_weights=pure.ravel(),
        pure_pnl=np.asarray(state["pure_style_daily_pnl"]).ravel(),
        pure_cumulative=np.asarray(state["pure_style_cumulative_pnl"]).ravel(),
    )
    result = verify_accounting(data, require_pilot_witnesses=False)
    np.testing.assert_allclose(
        state["nav"], np.cumprod(1 + np.asarray(data["returns"])), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        state["excess"], np.asarray(state["nav"]) - state["benchmark_nav"], atol=1e-12, rtol=0
    )
    return dict(method=method, chunks=len(parts), **result)


def compare_partitions(baseline: Path, current: Path, method: str) -> dict:
    """Require exact financial results; warehouse/container identities may differ."""

    def load(directory):
        state = json.loads((directory / f"{method}-state.json").read_text())
        parts = [json.loads(path.read_text()) for path in directory.glob(f"{method}-chunk-*.json")]
        parts.sort(key=lambda part: part["first_original_row"])
        trace, diagnostics = {}, []
        for part in parts:
            n = len(part["dates"])
            for key, values in part["trace"].items():
                width = len(values) // n
                trace.setdefault(key, []).extend(values[width if diagnostics else 0 :])
            diagnostics.extend(part["diagnostics"])
        return state, trace, diagnostics, len(parts)

    before, before_trace, before_days, before_chunks = load(baseline)
    after, after_trace, after_days, after_chunks = load(current)
    for key in (
        "dates",
        "net_pnl",
        "gross_pnl",
        "commission",
        "slippage",
        "turnover",
        "nav",
        "gross_nav",
        "benchmark_nav",
        "excess",
        "opening_value",
        "pure_style_daily_pnl",
        "pure_style_cumulative_pnl",
    ):
        assert before[key] == after[key], key
    assert before_trace == after_trace, "execution trace"
    assert len(before_days) == len(after_days)
    for old, new in zip(before_days, after_days, strict=True):
        for key in (
            "date",
            "asset_keys",
            "storage_rows",
            "eligible_rows",
            "held_rows",
            "benchmark_weights",
            "industry_rows",
            "industries",
            "age_eligible",
            "eligible_scores",
            "target_positions",
            "target_weights",
            "style_values",
            "style_missing_reasons",
            "style_observation_counts",
            "suspension_derived_counts",
            "market_estimated_return_counts",
            "liquidity_clipped",
            "suspended_strategy_asset_keys",
            "unavailable_strategy_scores",
            "target_industry_active",
            "target_style_active",
            "target_one_way_turnover",
            "target_max_violation",
            "objective",
        ):
            assert old[key] == new[key], (old["date"], key)
        for key in ("asset_keys", "weights", "daily_pnl", "unavailable_return_asset_keys"):
            assert old["pure"][key] == new["pure"][key], (old["date"], "pure", key)
    return {
        "method": method,
        "baseline_chunks": before_chunks,
        "chunks": after_chunks,
        "financial_results": "exact",
        "decisions": len(after_days),
    }


if __name__ == "__main__":
    result = verify(Path(sys.argv[1]), sys.argv[2])
    if len(sys.argv) == 4:
        result["partition"] = compare_partitions(Path(sys.argv[3]), Path(sys.argv[1]), sys.argv[2])
    print(json.dumps(result, allow_nan=False))
