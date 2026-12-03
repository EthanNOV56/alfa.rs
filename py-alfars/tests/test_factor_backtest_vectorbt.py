"""External-provenance parity anchor for the strict signed CPU T2 route.

The alfars side uses the repository's real Tushare fixture.  VectorBT is an
independent order-accounting implementation; this test deliberately submits
the immutable executed quantity deltas rather than asking VectorBT to recreate
alfars' blocking allocator.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_lib_surface import _cr072_configs, _cr072_lab

import alfars as al

_VECTORBT_VERSION = "1.1.0"
_VECTORBT_WHEEL_SHA256 = "7fa055ccdb16a266b349e7b322410525c2923b119e13ac292b99bc4a9a5b2885"
_VECTORBT_INSTALLED_RECORD_SHA256 = (
    "ef7d14e6a34afa63fb89b225997622a1530af11159488995afda1628f615cfa2"
)
_REAL_INPUT_SHA256 = "20e4794c434bf5bf1e84bafa0219a27bd3bbf2c2689febd21ede6d3fdf3da011"
_OBSERVED_MAX_PNL_ERROR = 2.332853910047561e-10
_PNL_ATOL = 8.0 * _OBSERVED_MAX_PNL_ERROR


def _matrix(values, rows: int, columns: int, *, dtype=float) -> np.ndarray:
    result = np.asarray(values, dtype=dtype)
    assert result.size == rows * columns
    return result.reshape(rows, columns)


def _verify_vectorbt_distribution() -> None:
    """Verify every installed file covered by the official wheel RECORD.

    The requirements file independently pins the official PyPI wheel URL and
    SHA-256.  RECORD verification proves that the imported installation still
    has the exact content manifest captured for that pinned wheel.
    """
    distribution = importlib.metadata.distribution("vectorbt")
    manifest = hashlib.sha256()
    checked = 0
    for entry in sorted(distribution.files or (), key=str):
        expected = entry.hash
        if expected is None:
            continue
        raw = distribution.locate_file(entry).read_bytes()
        actual = (
            base64.urlsafe_b64encode(hashlib.new(expected.mode, raw).digest()).rstrip(b"=").decode()
        )
        assert actual == expected.value, str(entry)
        manifest.update(str(entry).encode())
        manifest.update(b"\0")
        manifest.update(expected.mode.encode())
        manifest.update(b":")
        manifest.update(expected.value.encode())
        manifest.update(b"\n")
        checked += 1
    assert checked == 104
    assert manifest.hexdigest() == _VECTORBT_INSTALLED_RECORD_SHA256
    requirement = (Path(__file__).parent / "requirements-vectorbt.txt").read_text()
    assert f"vectorbt-1.1.0-py3-none-any.whl#sha256={_VECTORBT_WHEEL_SHA256}" in requirement


@pytest.mark.slow
def test_factor_backtest_vectorbt_signed_real_data(tmp_path):
    """VectorBT 1.1.0 independently reproduces the realized T2 order path."""
    assert importlib.metadata.version("vectorbt") == _VECTORBT_VERSION
    _verify_vectorbt_distribution()
    import vectorbt as vbt

    lab = _cr072_lab(tmp_path)
    factor_run, backtest, _ = _cr072_configs(lab)
    report = lab.result(
        lab.submit(
            al.TaskGraph(
                tasks=[backtest.to_spec(), factor_run.to_spec()],
                edges=[],
                version="v1",
            )
        )
    )
    artifact = json.loads(report.to_json())
    result = artifact["result"]
    dates = result["dates"]
    instruments = [str(value) for value in result["instruments"]]
    rows = len(dates)
    columns = len(instruments)
    assert rows > 1 and columns > 1

    executed = result["executed_delta"]
    positions = result["ending_position"]
    marks = result["valuation_marks"]
    quantities = _matrix(executed["quantities"], rows, columns)
    execution_prices = _matrix(executed["execution_prices"], rows, columns)
    ending_positions = _matrix(positions["quantities"], rows, columns)
    valuation_prices = _matrix(marks["prices"], rows, columns)

    # Row zero is the contractually empty upstream-lag row.  VectorBT starts
    # from the first executable session, avoiding any fabricated valuation for
    # that intentionally unmeasured row.
    index = pd.Index(dates[1:], name="trading_date")
    close = pd.DataFrame(valuation_prices[1:], index=index, columns=instruments)
    size = pd.DataFrame(quantities[1:], index=index, columns=instruments)
    price = pd.DataFrame(execution_prices[1:], index=index, columns=instruments)
    booksize = float(artifact["return_caliber"]["booksize"])
    assert artifact["config"]["cost_profile"] == "AlphaBaseline"
    costs = {
        "buy_fee": report.buy_fee,
        "sell_fee": report.sell_fee,
        "buy_slippage": report.buy_slippage,
        "sell_slippage": report.sell_slippage,
    }
    assert costs == {
        "buy_fee": 0.0005,
        "sell_fee": 0.0015,
        "buy_slippage": 0.001,
        "sell_slippage": 0.001,
    }
    input_payload = {
        "dates": dates,
        "instruments": result["instruments"],
        "executed_quantities": executed["quantities"],
        "execution_prices": executed["execution_prices"],
        "valuation_prices": marks["prices"],
        "costs": costs,
        "booksize": booksize,
    }
    input_hash = hashlib.sha256(
        json.dumps(input_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert input_hash == _REAL_INPUT_SHA256

    # VectorBT applies slippage through the fill price and then charges its
    # percentage fee on that slipped price.  alfars charges both rates on the
    # declared benchmark notional.  Dividing the fee rate by the same
    # directional slippage multiplier makes the two published conventions
    # exactly comparable without changing either engine.
    slip = np.where(
        quantities[1:] > 0.0,
        costs["buy_slippage"],
        np.where(quantities[1:] < 0.0, costs["sell_slippage"], 0.0),
    )
    fees = np.where(
        quantities[1:] > 0.0,
        costs["buy_fee"] / (1.0 + costs["buy_slippage"]),
        np.where(
            quantities[1:] < 0.0,
            costs["sell_fee"] / (1.0 - costs["sell_slippage"]),
            0.0,
        ),
    )
    call_seq = np.tile(np.arange(columns, dtype=np.int64), (rows - 1, 1))
    portfolio = vbt.Portfolio.from_orders(
        close=close,
        size=size,
        size_type="amount",
        direction="both",
        price=price,
        fees=fees,
        fixed_fees=0.0,
        slippage=slip,
        lock_cash=False,
        allow_partial=False,
        raise_reject=True,
        val_price=close,
        init_cash=booksize,
        cash_sharing=True,
        call_seq=call_seq,
        ffill_val_price=False,
        update_value=False,
        group_by=True,
        freq="1D",
        attach_call_seq=True,
        engine="numba",
    )
    np.testing.assert_array_equal(portfolio.call_seq, call_seq)

    np.testing.assert_allclose(
        portfolio.assets().to_numpy(),
        ending_positions[1:],
        rtol=0.0,
        atol=2.0e-10,
    )
    values = np.asarray(portfolio.value(group_by=True), dtype=float)
    external_pnl = np.diff(np.concatenate(([booksize], values)))
    observed_pnl_error = float(np.max(np.abs(external_pnl - np.asarray(result["net_pnl"][1:]))))
    assert observed_pnl_error <= _PNL_ATOL
    np.testing.assert_allclose(
        external_pnl,
        np.asarray(result["net_pnl"][1:]),
        rtol=0.0,
        atol=_PNL_ATOL,
    )

    records = portfolio.orders.records_arr
    external_delta = np.zeros((rows - 1, columns), dtype=float)
    external_price = np.full((rows - 1, columns), np.nan, dtype=float)
    external_fees = np.zeros(rows - 1, dtype=float)
    for order in records:
        row = int(order["idx"])
        column = int(order["col"])
        signed_size = float(order["size"]) * (-1.0 if int(order["side"]) == 1 else 1.0)
        external_delta[row, column] += signed_size
        external_price[row, column] = float(order["price"])
        external_fees[row] += float(order["fees"])
    np.testing.assert_allclose(external_delta, quantities[1:], rtol=0.0, atol=2.0e-10)
    expected_fill_price = execution_prices[1:] * np.where(
        quantities[1:] > 0.0,
        1.0 + costs["buy_slippage"],
        np.where(quantities[1:] < 0.0, 1.0 - costs["sell_slippage"], np.nan),
    )
    np.testing.assert_allclose(external_price, expected_fill_price, rtol=0.0, atol=2.0e-12)
    np.testing.assert_allclose(
        external_fees,
        np.asarray(result["commission"][1:]),
        rtol=2.0e-13,
        atol=2.0e-10,
    )
    external_slippage = np.nansum(
        np.abs(external_delta) * np.abs(external_price - execution_prices[1:]), axis=1
    )
    np.testing.assert_allclose(
        external_slippage,
        np.asarray(result["slippage"][1:]),
        rtol=2.0e-13,
        atol=2.0e-10,
    )

    external_raw_price = external_price / np.where(
        external_delta > 0.0,
        1.0 + costs["buy_slippage"],
        np.where(external_delta < 0.0, 1.0 - costs["sell_slippage"], np.nan),
    )
    external_turnover = np.nansum(np.abs(external_delta * external_raw_price), axis=1) / booksize
    np.testing.assert_allclose(
        external_turnover,
        np.asarray(result["executed_turnover"][1:]),
        rtol=2.0e-13,
        atol=2.0e-12,
    )
