"""Independent pure-NumPy reference oracle for classic quantitative factors.

Contract:
- Zero imports from `alfars`.
- Implemented directly from mathematical definitions on dense `(T, N)` float64 arrays.
- Used by `tests/test_human_oracles.py` to gate `alfars-expr` numerical accuracy.
"""

from __future__ import annotations

import numpy as np


def ts_delay(x: np.ndarray, period: int) -> np.ndarray:
    """Shift each column down by `period` trading days; leading cells are NaN."""
    out = np.full_like(x, np.nan, dtype=np.float64)
    if period == 0:
        return x.astype(np.float64, copy=True)
    if period < x.shape[0]:
        out[period:, :] = x[:-period, :]
    return out


def ts_delta(x: np.ndarray, period: int) -> np.ndarray:
    """`x[t] - x[t - period]`."""
    return x - ts_delay(x, period)


def ts_std(x: np.ndarray, window: int, ddof: int = 1, min_periods: int = 2) -> np.ndarray:
    """Rolling sample standard deviation along axis=0 (min_periods finite values)."""
    t_len, n_assets = x.shape
    out = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    for t in range(t_len):
        start = max(0, t - window + 1)
        sl = x[start : t + 1, :]
        for j in range(n_assets):
            col = sl[:, j]
            vals = col[np.isfinite(col)]
            if vals.size >= min_periods:
                out[t, j] = float(np.std(vals, ddof=ddof))
    return out


def ts_corr(x: np.ndarray, y: np.ndarray, window: int, min_periods: int = 2) -> np.ndarray:
    """Rolling Pearson correlation along axis=0 (min_periods paired finite values)."""
    t_len, n_assets = x.shape
    out = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    for t in range(t_len):
        start = max(0, t - window + 1)
        sx = x[start : t + 1, :]
        sy = y[start : t + 1, :]
        for j in range(n_assets):
            mask = np.isfinite(sx[:, j]) & np.isfinite(sy[:, j])
            if int(np.sum(mask)) < min_periods:
                continue
            vx = sx[mask, j]
            vy = sy[mask, j]
            dx = vx - float(np.mean(vx))
            dy = vy - float(np.mean(vy))
            denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
            if denom > 0.0:
                out[t, j] = float(np.sum(dx * dy)) / denom
    return out


def cs_zscore(x: np.ndarray) -> np.ndarray:
    """Cross-sectional z-score per row (sample std, ddof=1) over finite entries."""
    t_len, n_assets = x.shape
    out = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    for t in range(t_len):
        row = x[t, :]
        mask = np.isfinite(row)
        if np.sum(mask) < 2:
            continue
        vals = row[mask]
        std = float(np.std(vals, ddof=1))
        if std > 0.0:
            out[t, mask] = (vals - float(np.mean(vals))) / std
    return out


def momentum_20d(close: np.ndarray) -> np.ndarray:
    """Cross-sectionally standardized 20-day simple return."""
    ret20 = ts_delta(close, 20) / ts_delay(close, 20)
    return cs_zscore(ret20)


def reversal_5d(close: np.ndarray) -> np.ndarray:
    """Cross-sectionally standardized negated 5-day return."""
    ret5 = ts_delta(close, 5) / ts_delay(close, 5)
    return cs_zscore(-ret5)


def low_volatility_20d(close: np.ndarray) -> np.ndarray:
    """Cross-sectionally standardized negated 20-day realized volatility."""
    ret1 = ts_delta(close, 1) / ts_delay(close, 1)
    vol20 = ts_std(ret1, 20, ddof=1)
    return cs_zscore(-vol20)


def pv_corr_10d(close: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """Cross-sectionally standardized negated 10-day close-volume correlation."""
    return cs_zscore(-ts_corr(close, volume, 10))
