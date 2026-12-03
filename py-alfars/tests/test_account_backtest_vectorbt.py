"""External VectorBT parity for the real-source T3 flat-cost intersection."""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd

_VECTORBT_VERSION = "1.1.0"
_VECTORBT_WHEEL_SHA256 = "7fa055ccdb16a266b349e7b322410525c2923b119e13ac292b99bc4a9a5b2885"
_VECTORBT_INSTALLED_RECORD_SHA256 = (
    "f2c7d19ea8843107410fc14b793a83f1752d5467af5d76474645bb0f9218dfb4"
)
_CASE_SHA256 = "592790398fbb6d53de125b81406363b28acbdcaf4285a350558bd652208ea926"
_CASE = Path(__file__).parent / "golden" / "account_backtest_vectorbt_flat_real.json"


def _verify_vectorbt_distribution() -> None:
    distribution = importlib.metadata.distribution("vectorbt")
    manifest = hashlib.sha256()
    checked = 0
    for entry in sorted(distribution.files or (), key=str):
        # These three files are written by pip, not supplied by the wheel.
        if str(entry).endswith(("/INSTALLER", "/REQUESTED", "/direct_url.json")):
            continue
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
    assert checked == 102
    assert manifest.hexdigest() == _VECTORBT_INSTALLED_RECORD_SHA256
    requirement = (Path(__file__).parent / "requirements-vectorbt.txt").read_text()
    assert f"vectorbt-1.1.0-py3-none-any.whl#sha256={_VECTORBT_WHEEL_SHA256}" in requirement


def test_account_matrix_vectorbt_flat_cost_real_data() -> None:
    """VectorBT independently reproduces T3 cash, holdings, and daily NAV."""
    assert importlib.metadata.version("vectorbt") == _VECTORBT_VERSION
    _verify_vectorbt_distribution()
    import vectorbt as vbt

    raw = _CASE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == _CASE_SHA256
    case = json.loads(raw)
    rows = len(case["dates"])
    columns = len(case["instruments"])
    index = pd.Index(case["dates"], name="trading_date")
    names = [str(value) for value in case["instruments"]]
    close = pd.DataFrame(
        np.asarray(case["closing_marks"], dtype=float).reshape(rows, columns),
        index=index,
        columns=names,
    )
    size = pd.DataFrame(
        np.asarray(case["quantities"], dtype=float).reshape(rows, columns),
        index=index,
        columns=names,
    )
    price = pd.DataFrame(
        np.asarray(case["fill_prices"], dtype=float).reshape(rows, columns),
        index=index,
        columns=names,
    )
    call_seq = np.tile(np.arange(columns, dtype=np.int64), (rows, 1))
    portfolio = vbt.Portfolio.from_orders(
        close=close,
        size=size,
        size_type="amount",
        direction="both",
        price=price,
        fees=float(case["commission_rate"]),
        fixed_fees=0.0,
        slippage=0.0,
        lock_cash=False,
        allow_partial=False,
        raise_reject=True,
        val_price=close,
        init_cash=float(case["initial_cash"]),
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
        np.asarray(portfolio.value(group_by=True), dtype=float),
        np.asarray(case["nav"], dtype=float),
        rtol=0.0,
        atol=1e-10,
    )
