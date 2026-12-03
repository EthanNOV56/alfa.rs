"""Alignment gate comparing `alfars` Rust outputs against independent Python math oracles.

Every oracle module under `tests/oracles/` is pure NumPy/SciPy with zero imports
from `alfars`. This suite enforces exact NaN-mask agreement and tight numerical
tolerances between the Rust engine and human-readable mathematical specifications.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import alfars as al
from tests.oracles import classic_factors_oracle as oracle


def _build_deterministic_panel(tmp_path: Path, n_days: int = 80, n_assets: int = 12):
    rng = np.random.default_rng(20260401)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    symbols = [f"{600000 + i:06d}.SH" for i in range(n_assets)]

    log_rets = rng.normal(0.0003, 0.018, size=(n_days, n_assets))
    close = 10.0 * np.exp(np.cumsum(log_rets, axis=0))
    volume = rng.lognormal(mean=12.0, sigma=0.5, size=(n_days, n_assets))

    rows = []
    for t, d in enumerate(dates):
        ds = d.strftime("%Y-%m-%d")
        for j, sym in enumerate(symbols):
            c = float(close[t, j])
            rows.append(
                {
                    "trade_date": ds,
                    "ts_code": sym,
                    "open": c * 0.998,
                    "high": c * 1.012,
                    "low": c * 0.988,
                    "close": c,
                    "volume": float(volume[t, j]),
                    "amount": c * float(volume[t, j]),
                }
            )

    parquet_path = tmp_path / "oracle_panel.parquet"
    pd.DataFrame(rows).to_parquet(parquet_path, index=False)
    start_date = dates[0].strftime("%Y-%m-%d")
    end_date = dates[-1].strftime("%Y-%m-%d")
    return parquet_path, start_date, end_date, close, volume


def _assert_panel_matches(actual: np.ndarray, expected: np.ndarray, *, abs_tol: float) -> None:
    assert actual.shape == expected.shape
    actual_fin = np.isfinite(actual)
    expected_fin = np.isfinite(expected)
    np.testing.assert_array_equal(actual_fin, expected_fin)
    assert np.any(actual_fin), "Expected at least one finite observation"
    max_err = float(np.max(np.abs(actual[actual_fin] - expected[expected_fin])))
    assert max_err <= abs_tol, f"Oracle mismatch: max_abs_err={max_err:.3e} > tol={abs_tol:.3e}"


@pytest.mark.parametrize(
    ("name", "expr", "oracle_fn"),
    [
        (
            "mom_20d",
            "cs_zscore(ts_delta(close, 20) / ts_delay(close, 20))",
            lambda c, v: oracle.momentum_20d(c),
        ),
        (
            "rev_5d",
            "cs_zscore(-(ts_delta(close, 5) / ts_delay(close, 5)))",
            lambda c, v: oracle.reversal_5d(c),
        ),
        (
            "low_vol_20d",
            "cs_zscore(-ts_std(ts_delta(close, 1) / ts_delay(close, 1), 20))",
            lambda c, v: oracle.low_volatility_20d(c),
        ),
        (
            "pv_corr_10d",
            "cs_zscore(-ts_corr(close, volume, 10))",
            lambda c, v: oracle.pv_corr_10d(c, v),
        ),
    ],
)
def test_classic_factors_match_independent_numpy_oracle(
    tmp_path: Path, name: str, expr: str, oracle_fn
) -> None:
    parquet_path, start_date, end_date, close, volume = _build_deterministic_panel(tmp_path)
    lab = al.AlfarsLab.from_data_spec(
        al.DataSpec(primary=al.TableSource(parquet_path)),
        cutoff=end_date,
        data_range=(start_date, end_date),
    )
    run = lab.run_pipeline(al.Pipeline(factors={name: expr}))
    factor = run.factors[name]
    # AlfarsLab enforces a 1-session causality lag so close-derived signals at day t
    # only become tradable on day t+1.
    assert factor.lag_sessions == 1
    expected = oracle.ts_delay(oracle_fn(close, volume), factor.lag_sessions)
    _assert_panel_matches(np.asarray(factor.values, dtype=np.float64), expected, abs_tol=1e-13)
