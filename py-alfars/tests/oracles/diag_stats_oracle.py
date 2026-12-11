"""Independent pure-NumPy + stdlib reference oracle for `alfars-diag` (ADR-016).

Contract:
- Strictly ZERO imports from `alfars` and ZERO optional third-party libraries
  (`scipy`, `statsmodels`, `sklearn`, `cvxpy`, `clarabel`, `lightgbm`, `pandas`, `polars`) —
  pure Python stdlib (`collections.abc`, `dataclasses`, `datetime`, `itertools`, `math`, `sys`,
  `typing`) + `numpy` ONLY so this module executes hermetically inside minimal CI virtual
  environments under `sys.meta_path` import blockers.
- Six algorithmically independent reference oracle families:
  1. `oracle_rank_ic_and_hac`: `-0.0`-canonicalized 1-based average ranks, scale-invariant
     Pearson correlation, pairwise-finite Spearman Rank IC, asymptotic `1/n` & small-sample
     `n/(n-1)` Newey-West/Bartlett HAC, and lag-1 cross-sectional rank autocorrelation.
  2. `oracle_fdr_bh_by`: NaN-safe Benjamini-Hochberg & Benjamini-Yekutieli step-up FDR,
     cancellation-free `math.erfc` normal p-values, and two-sided normal statistical power.
  3. `oracle_deflated_sharpe_ratio`: independent bracketed bisection/Newton inversion of
     `math.erfc` for `Phi^{-1}`, population central moments, Euler-Mascheroni `sr_benchmark_ann`,
     and Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR).
  4. `oracle_cscv_pbo`: exact `itertools.combinations(range(S), S // 2)` with direct NumPy
     sub-matrix slicing (independent of Rust's block sufficient-statistics complement subtraction),
     IS-best selection, OOS 1-based midrank/logit, `pbo`, `logit_mean`, `logit_median`, and
     IS-to-OOS performance `degradation_slope`.
  5. `oracle_pm_tearsheet`: calendar Monthly/ISO-Weekly/Yearly periodic tables, Year x Month YTD
     matrix, strictly backward-looking rolling metrics, underwater drawdown episodes, CVaR-95/99,
     Sortino, capture ratios, and strictly causal expanding-quantile volatility regimes.
  6. `oracle_quantile_and_mr_bootstrap`: `-0.0`-canonicalized quantile bucketing with 64-bit
     FNV-1a/SplitMix64 tie-breaking, decile geometry, 7-variant role classification, active
     excess, and Patton-Timmermann (2010) circular stationary MR bootstrap.
"""

from __future__ import annotations

import itertools
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import numpy as np

TRADING_DAYS_PER_YEAR: float = 252.0
EULER_GAMMA: float = 0.5772156649015329
SQRT2: float = math.sqrt(2.0)
SQRT2PI: float = math.sqrt(2.0 * math.pi)
MASK64: int = (1 << 64) - 1

MR_SLICE_TAG_FULL: int = 0x243F_6A88_85A3_08D3
MR_SLICE_TAG_IS: int = 0x1319_8A2E_0370_7344
MR_SLICE_TAG_OOS: int = 0xA409_3822_299F_31D0


# ---------------------------------------------------------------------------
# Pure-stdlib normal distribution & date helpers (zero SciPy / zero Acklam copy)
# ---------------------------------------------------------------------------


def oracle_normal_cdf(x: float) -> float:
    """Standard normal CDF Phi(x) = 0.5 * erfc(-x / sqrt(2)) via stdlib `math.erfc`."""
    if not math.isfinite(x):
        if math.isnan(x):
            return math.nan
        return 1.0 if x > 0.0 else 0.0
    return 0.5 * math.erfc(-x / SQRT2)


def oracle_two_sided_normal_p(z: float) -> float:
    """Two-sided standard normal p-value erfc(|z| / sqrt(2))."""
    if not math.isfinite(z):
        return math.nan
    return math.erfc(abs(z) / SQRT2)


def oracle_one_sided_normal_p(z: float) -> float:
    """Upper-tail one-sided standard normal p-value Phi(-z)."""
    if not math.isfinite(z):
        return math.nan
    return 0.5 * math.erfc(z / SQRT2)


def oracle_normal_p_value(z: float, alternative: str = "two-sided") -> float:
    """Directional standard normal p-value (`two-sided`, `greater`, `less`)."""
    if not math.isfinite(z):
        return math.nan
    if alternative == "two-sided":
        return oracle_two_sided_normal_p(z)
    if alternative == "greater":
        return oracle_one_sided_normal_p(z)
    if alternative == "less":
        return oracle_one_sided_normal_p(-z)
    return math.nan


def oracle_inv_norm_cdf(p: float) -> float:
    """Algorithmically independent inverse standard normal CDF via bracketed bisection + Newton.

    Inverts `0.5 * erfc(-x / sqrt(2)) == p` directly without sharing Acklam's rational polynomial
    coefficients with Rust `alfars-finmath`.
    """
    if not math.isfinite(p) or p < 0.0 or p > 1.0:
        return math.nan
    if p == 0.0:
        return -math.inf
    if p == 1.0:
        return math.inf
    if p == 0.5:
        return 0.0

    # Exploit odd symmetry so we always invert the lower tail q in (0, 0.5).
    sign = -1.0 if p < 0.5 else 1.0
    q = p if p < 0.5 else (1.0 - p)

    # Bracket z > 0 such that 0.5 * erfc(z / sqrt(2)) == q (monotonically decreasing in z).
    lo = 0.0
    hi = 1.0
    while 0.5 * math.erfc(hi / SQRT2) > q:
        lo = hi
        hi *= 2.0

    # 60 bisection steps narrow bracket width to < 1e-16 before Newton polish.
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if 0.5 * math.erfc(mid / SQRT2) > q:
            lo = mid
        else:
            hi = mid
    z = 0.5 * (lo + hi)

    # Two safeguarded Newton-Raphson steps on f(z) = 0.5 * erfc(z / sqrt(2)) - q.
    for _ in range(3):
        pdf = math.exp(-0.5 * z * z) / SQRT2PI
        if pdf <= 0.0:
            break
        err = 0.5 * math.erfc(z / SQRT2) - q
        step = err / pdf
        z_next = z + step
        if lo <= z_next <= hi:
            z = z_next
        if abs(step) <= 1e-15 * max(1.0, abs(z)):
            break

    return sign * z


def oracle_statistical_power(effect: float, standard_error: float, alpha: float) -> float:
    """Two-sided normal statistical power Phi(|effect| / se - Phi^{-1}(1 - alpha / 2))."""
    if (
        not math.isfinite(effect)
        or not math.isfinite(standard_error)
        or standard_error <= 0.0
        or not math.isfinite(alpha)
        or alpha <= 0.0
        or alpha >= 1.0
    ):
        return math.nan
    z_crit = oracle_inv_norm_cdf(1.0 - 0.5 * alpha)
    return oracle_normal_cdf(abs(effect) / standard_error - z_crit)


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


def _linear_quantile_sorted(sorted_vals: Sequence[float] | np.ndarray, q: float) -> float:
    """R-7 / NumPy linear quantile on an ascending finite sorted sequence."""
    n = len(sorted_vals)
    if n == 0 or not math.isfinite(q):
        return math.nan
    if n == 1:
        v = float(sorted_vals[0])
        return v if math.isfinite(v) else math.nan
    qc = min(max(q, 0.0), 1.0)
    pos = qc * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    v_lo = float(sorted_vals[lo])
    v_hi = float(sorted_vals[hi])
    if not (math.isfinite(v_lo) and math.isfinite(v_hi)):
        return math.nan
    return v_lo + (pos - lo) * (v_hi - v_lo)


def _return_moments(values: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Population central-moment (skew, excess_kurtosis) over finite entries."""
    arr = np.asarray(values, dtype=np.float64)
    clean = arr[np.isfinite(arr)]
    if clean.size < 3:
        return (math.nan, math.nan)
    mu = float(np.mean(clean))
    d = clean - mu
    m2 = float(np.mean(d * d))
    if not math.isfinite(m2) or m2 <= 1e-30:
        return (math.nan, math.nan)
    skew = float(np.mean(d**3)) / (m2**1.5)
    ex_kurt = float(np.mean(d**4)) / (m2 * m2) - 3.0
    return (
        skew if math.isfinite(skew) else math.nan,
        ex_kurt if math.isfinite(ex_kurt) else math.nan,
    )


def _splitmix64_step(state: int) -> tuple[int, int]:
    state = (state + 0x9E37_79B9_7F4A_7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def _xorshift64_star(state: int) -> tuple[int, int]:
    x = state & MASK64
    x = (x ^ (x >> 12)) & MASK64
    x = (x ^ (x << 25)) & MASK64
    x = (x ^ (x >> 27)) & MASK64
    out = (x * 0x2545_F491_4F6C_DD1D) & MASK64
    return x, out


def _tie_break_hash(date_days: int, symbol: str) -> int:
    h = (0xCBF2_9CE4_8422_2325 ^ (date_days & MASK64)) & MASK64
    for b in symbol.encode("utf-8"):
        h = ((h ^ b) * 0x0000_0100_0000_01B3) & MASK64
    h = ((h ^ (h >> 30)) * 0xBF58_476D_1CE4_E5B9) & MASK64
    h = ((h ^ (h >> 27)) * 0x94D0_49BB_1331_11EB) & MASK64
    return (h ^ (h >> 31)) & MASK64


# ---------------------------------------------------------------------------
# Family 1: Tie-Normalized Average Ranks, Spearman Rank IC, Dual HAC & Autocorr
# ---------------------------------------------------------------------------


def oracle_average_ranks(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """1-based exact average ranks canonicalizing `-0.0` to `+0.0`."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    canon = np.where(arr == 0.0, 0.0, arr)
    order = sorted(range(n), key=lambda i: (canon[i], i))
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and canon[order[j + 1]] == canon[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def oracle_pearson_corr(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float | None:
    """Scale-invariant pairwise-finite Pearson correlation with `1e-12 * max(|v|)` dispersion guard."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    n = min(ax.shape[0], ay.shape[0])
    if n < 2:
        return None
    ax = ax[:n]
    ay = ay[:n]
    mask = np.isfinite(ax) & np.isfinite(ay)
    if int(np.sum(mask)) < 2:
        return None
    xv = ax[mask]
    yv = ay[mask]
    max_x = float(np.max(np.abs(xv)))
    max_y = float(np.max(np.abs(yv)))
    if max_x == 0.0 or max_y == 0.0:
        return None
    sx = 1.0 if 1e-50 <= max_x <= 1e50 else max_x
    sy = 1.0 if 1e-50 <= max_y <= 1e50 else max_y
    xs = xv / sx
    ys = yv / sy
    dx = xs - float(np.mean(xs))
    dy = ys - float(np.mean(ys))
    sxx = float(np.dot(dx, dx))
    syy = float(np.dot(dy, dy))
    sd_x = math.sqrt(sxx / xv.size)
    sd_y = math.sqrt(syy / yv.size)
    if sd_x <= 1e-12 * (max_x / sx) or sd_y <= 1e-12 * (max_y / sy):
        return None
    denom = math.sqrt(sxx) * math.sqrt(syy)
    if not math.isfinite(denom) or denom <= 0.0:
        return None
    corr = float(np.dot(dx, dy)) / denom
    if not math.isfinite(corr):
        return None
    return max(-1.0, min(1.0, corr))


def oracle_rank_ic(factor: Sequence[float] | np.ndarray, fwd: Sequence[float] | np.ndarray) -> float | None:
    """Pairwise-finite cross-sectional Spearman Rank IC."""
    af = np.asarray(factor, dtype=np.float64)
    ar = np.asarray(fwd, dtype=np.float64)
    n = min(af.shape[0], ar.shape[0])
    af = af[:n]
    ar = ar[:n]
    mask = np.isfinite(af) & np.isfinite(ar)
    if int(np.sum(mask)) < 2:
        return None
    rf = oracle_average_ranks(af[mask])
    rr = oracle_average_ranks(ar[mask])
    return oracle_pearson_corr(rf, rr)


def oracle_hac_inference(values: Sequence[float] | np.ndarray, lag: int) -> dict[str, Any]:
    """Centered asymptotic (`1/n`) Newey-West/Bartlett HAC with fail-closed negative-LRV guard."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    if n < 2 or lag < 0 or lag >= n or not np.all(np.isfinite(arr)):
        return {
            "ok": False,
            "failure": "InsufficientObservations",
            "effect": math.nan,
            "standard_error": math.nan,
            "statistic": math.nan,
            "raw_two_sided_p_value": math.nan,
            "observation_count": n,
        }
    mean = float(np.mean(arr))
    c = arr - mean
    gamma0 = float(np.dot(c, c)) / n
    lrv = gamma0
    scale = abs(gamma0)
    for k in range(1, lag + 1):
        gamma_k = float(np.dot(c[k:], c[:-k])) / n
        w_k = 1.0 - k / (lag + 1.0)
        lrv += 2.0 * w_k * gamma_k
        scale += 2.0 * abs(w_k * gamma_k)
    tol = 64.0 * (lag + 1.0) * sys.float_info.epsilon * scale
    if not math.isfinite(lrv) or not math.isfinite(tol) or tol < 0.0:
        return {
            "ok": False,
            "failure": "InvalidInput",
            "effect": math.nan,
            "standard_error": math.nan,
            "statistic": math.nan,
            "raw_two_sided_p_value": math.nan,
            "observation_count": n,
        }
    if lrv < -tol:
        return {
            "ok": False,
            "failure": "MaterialNegativeLongRunVariance",
            "effect": math.nan,
            "standard_error": math.nan,
            "statistic": math.nan,
            "raw_two_sided_p_value": math.nan,
            "observation_count": n,
        }
    lrv = max(lrv, 0.0)
    se = math.sqrt(lrv / n)
    if se == 0.0:
        return {
            "ok": False,
            "failure": "ZeroStandardError",
            "effect": math.nan,
            "standard_error": math.nan,
            "statistic": math.nan,
            "raw_two_sided_p_value": math.nan,
            "observation_count": n,
        }
    z = mean / se
    p_val = oracle_two_sided_normal_p(z)
    return {
        "ok": True,
        "failure": None,
        "effect": mean,
        "standard_error": se,
        "statistic": z,
        "raw_two_sided_p_value": p_val,
        "observation_count": n,
    }


def oracle_compute_t_stats_dof(ics: Sequence[float] | np.ndarray, horizon: int = 1) -> tuple[float, float]:
    """IID sample-std t-stat and small-sample `n/(n-1)` DOF-adjusted Bartlett HAC t-stat."""
    arr = np.asarray(ics, dtype=np.float64)
    n = arr.shape[0]
    if n < 2:
        return (0.0, 0.0)
    mean_ic = float(np.mean(arr))
    std_ic = float(np.std(arr, ddof=1))
    t_iid = mean_ic / (std_ic / math.sqrt(n)) if std_ic > 1e-12 else 0.0
    max_lag = min(max(horizon - 1, 0), n - 1)
    if max_lag == 0:
        return (t_iid, t_iid)
    c = arr - mean_ic
    lrv = float(np.dot(c, c)) / n
    for k in range(1, max_lag + 1):
        w = 1.0 - k / (max_lag + 1.0)
        lrv += 2.0 * w * (float(np.dot(c[k:], c[:-k])) / n)
    lrv_dof = max(lrv * (n / (n - 1.0)), 0.0)
    se_hac = math.sqrt(lrv_dof / n)
    t_hac = mean_ic / se_hac if se_hac > 1e-12 else 0.0
    return (t_iid, t_hac)


def _summarize_ic_slice(vals: Sequence[float], horizon: int) -> dict[str, Any]:
    k = len(vals)
    if k == 0:
        return {"days": 0, "mean_rank_ic": 0.0, "ann_icir": 0.0, "win_rate": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if k > 1 else 0.0
    ann_scale = math.sqrt(TRADING_DAYS_PER_YEAR / max(horizon, 1))
    ann_icir = (mean / sd) * ann_scale if sd > 1e-12 else 0.0
    win_rate = float(np.mean(arr > 0.0))
    return {"days": k, "mean_rank_ic": mean, "ann_icir": ann_icir, "win_rate": win_rate}


def oracle_rank_ic_and_hac(
    factor: Sequence[Any] | np.ndarray,
    forward_returns: Sequence[Any] | np.ndarray,
    *,
    lag: int = 0,
    horizon: int = 1,
    oos_start: date | int | str | None = None,
    dates: Sequence[date | int | str] | None = None,
) -> dict[str, Any]:
    """End-to-end independent oracle matching `alfars.evaluate_rank_ic`."""
    f = np.asarray(factor, dtype=np.float64)
    r = np.asarray(forward_returns, dtype=np.float64)
    if f.ndim != r.ndim or f.shape != r.shape or f.ndim not in (1, 2):
        raise ValueError("factor and forward_returns must have matching 1D or 2D shape")
    if f.ndim == 1:
        f2 = f[None, :]
        r2 = r[None, :]
    else:
        f2 = f
        r2 = r
    t_len, n_assets = f2.shape
    if t_len < 1 or n_assets < 2:
        raise ValueError("require T >= 1 and N >= 2")
    if lag < 0 or horizon < 1:
        raise ValueError("require lag >= 0 and horizon >= 1")

    parsed_dates = [_to_date(d) for d in dates] if dates is not None else None
    if parsed_dates is not None and len(parsed_dates) != t_len:
        raise ValueError("dates length mismatch")
    if oos_start is not None and parsed_dates is None:
        raise ValueError("oos_start requires dates")
    split_date = _to_date(oos_start) if oos_start is not None else None

    daily_ic = np.full(t_len, np.nan, dtype=np.float64)
    valid_ics: list[float] = []
    is_ics: list[float] = []
    oos_ics: list[float] = []
    for t in range(t_len):
        val = oracle_rank_ic(f2[t], r2[t])
        if val is not None:
            daily_ic[t] = val
            valid_ics.append(val)
            if split_date is not None and parsed_dates is not None:
                if parsed_dates[t] < split_date:
                    is_ics.append(val)
                else:
                    oos_ics.append(val)

    scored_days = len(valid_ics)
    if scored_days == 0:
        mean_ic = std_ic = icir = ann_icir = t_stat = pos_rate = math.nan
    else:
        s_slice = _summarize_ic_slice(valid_ics, horizon)
        mean_ic = s_slice["mean_rank_ic"]
        pos_rate = s_slice["win_rate"]
        if scored_days < 2:
            std_ic = icir = ann_icir = t_stat = math.nan
        else:
            arr_v = np.asarray(valid_ics, dtype=np.float64)
            std_ic = float(np.std(arr_v, ddof=1))
            icir = mean_ic / std_ic if std_ic > 1e-12 else 0.0
            ann_icir = s_slice["ann_icir"]
            t_stat = mean_ic / (std_ic / math.sqrt(scored_days)) if std_ic > 1e-12 else 0.0

    hac = oracle_hac_inference(valid_ics, lag)
    t_stat_dof, t_stat_hac_dof = oracle_compute_t_stats_dof(valid_ics, horizon)

    if t_len >= 2:
        ac_vals: list[float] = []
        for t in range(1, t_len):
            rho = oracle_rank_ic(f2[t - 1], f2[t])
            if rho is not None:
                ac_vals.append(rho)
        rank_autocorr_lag1 = float(np.mean(ac_vals)) if ac_vals else math.nan
    else:
        rank_autocorr_lag1 = math.nan

    out: dict[str, Any] = {
        "daily_ic": daily_ic,
        "mean_ic": mean_ic,
        "std_ic": std_ic,
        "icir": icir,
        "ann_icir": ann_icir,
        "t_stat": t_stat,
        "t_stat_hac": hac["statistic"],
        "hac_se": hac["standard_error"],
        "hac_p_value": hac["raw_two_sided_p_value"],
        "hac_failure": hac["failure"],
        "scored_days": scored_days,
        "pos_rate": pos_rate,
        "rank_autocorr_lag1": rank_autocorr_lag1,
        # Companion DOF-adjusted multi-horizon t-stat reference (`ic::compute_t_stats`)
        "t_stat_dof": t_stat_dof,
        "t_stat_hac_dof": t_stat_hac_dof,
    }
    if split_date is not None:
        out["is_summary"] = _summarize_ic_slice(is_ics, horizon)
        out["oos_summary"] = _summarize_ic_slice(oos_ics, horizon)
    return out


# ---------------------------------------------------------------------------
# Family 2: NaN-Safe Benjamini-Hochberg & Benjamini-Yekutieli Step-Up FDR
# ---------------------------------------------------------------------------


def oracle_fdr_bh_by(
    pvalues: Sequence[float] | np.ndarray,
    *,
    method: Literal["bh", "by"] = "bh",
) -> np.ndarray:
    """NaN-safe BH (1995) and BY (2001) step-up FDR q-values clamped to `[0, 1]`."""
    if method not in ("bh", "by"):
        raise ValueError(f"method must be 'bh' or 'by', got {method!r}")
    arr = np.asarray(pvalues, dtype=np.float64)
    n = arr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    valid = [(i, float(arr[i])) for i in range(n) if math.isfinite(float(arr[i]))]
    m = len(valid)
    if m == 0:
        return out
    valid.sort(key=lambda pair: (pair[1], pair[0]))
    c_m = sum(1.0 / k for k in range(1, m + 1)) if method == "by" else 1.0
    running_min = math.inf
    for idx in range(m - 1, -1, -1):
        orig_i, p_i = valid[idx]
        rank = idx + 1.0
        q_raw = p_i * (m * c_m) / rank
        running_min = min(running_min, q_raw)
        out[orig_i] = min(max(running_min, 0.0), 1.0)
    return out


# ---------------------------------------------------------------------------
# Family 3: Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR)
# ---------------------------------------------------------------------------


def oracle_deflated_sharpe_from_moments(
    sr_ann: float,
    skew: float,
    excess_kurtosis: float,
    n_obs: int,
    *,
    n_trials: int = 1,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
    sr_trials_std_ann: float | None = None,
) -> dict[str, Any]:
    """Independent DSR from precomputed moments using `oracle_inv_norm_cdf` + `oracle_normal_cdf`."""
    eff_trials = max(n_trials, 1)

    def _nan_res() -> dict[str, Any]:
        return {
            "dsr": math.nan,
            "sr_ann": math.nan,
            "sr_benchmark_ann": math.nan,
            "skew": math.nan,
            "excess_kurtosis": math.nan,
            "n_obs": n_obs,
            "n_trials": eff_trials,
        }

    if (
        n_obs < 3
        or not math.isfinite(sr_ann)
        or not math.isfinite(skew)
        or not math.isfinite(excess_kurtosis)
        or not math.isfinite(periods_per_year)
        or periods_per_year <= 0.0
    ):
        return _nan_res()
    if sr_trials_std_ann is not None and (
        not math.isfinite(sr_trials_std_ann) or sr_trials_std_ann < 0.0
    ):
        return _nan_res()

    sqrt_p = math.sqrt(periods_per_year)
    sr = sr_ann / sqrt_p
    kurt = excess_kurtosis + 3.0

    if eff_trials <= 1:
        sr_star = 0.0
    else:
        std_sr = (1.0 if sr_trials_std_ann is None else sr_trials_std_ann) / sqrt_p
        z1 = oracle_inv_norm_cdf(1.0 - 1.0 / eff_trials)
        z2 = oracle_inv_norm_cdf(1.0 - 1.0 / (eff_trials * math.e))
        if not (math.isfinite(z1) and math.isfinite(z2)):
            return _nan_res()
        sr_star = std_sr * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)

    sr_benchmark_ann = sr_star * sqrt_p
    var_sr = max(1.0 - skew * sr + 0.25 * (kurt - 1.0) * sr * sr, 1e-12)
    z_dsr = (sr - sr_star) * math.sqrt(n_obs - 1.0) / math.sqrt(var_sr)
    dsr = min(max(oracle_normal_cdf(z_dsr), 0.0), 1.0)
    return {
        "dsr": dsr,
        "sr_ann": sr_ann,
        "sr_benchmark_ann": sr_benchmark_ann,
        "skew": skew,
        "excess_kurtosis": excess_kurtosis,
        "n_obs": n_obs,
        "n_trials": eff_trials,
    }


def oracle_deflated_sharpe_ratio(
    returns: Sequence[float] | np.ndarray,
    *,
    n_trials: int = 1,
    rf_per_period: Sequence[float] | np.ndarray | None = None,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
    sr_trials_std_ann: float | None = None,
) -> dict[str, Any]:
    """Independent Bailey & Lopez de Prado (2014) DSR over a periodic return stream."""
    eff_trials = max(n_trials, 1)
    if not math.isfinite(periods_per_year) or periods_per_year <= 0.0:
        return oracle_deflated_sharpe_from_moments(
            math.nan, math.nan, math.nan, 0, n_trials=eff_trials, periods_per_year=periods_per_year
        )
    if sr_trials_std_ann is not None and (
        not math.isfinite(sr_trials_std_ann) or sr_trials_std_ann < 0.0
    ):
        return oracle_deflated_sharpe_from_moments(
            math.nan, math.nan, math.nan, 0, n_trials=eff_trials, periods_per_year=periods_per_year
        )

    r_arr = np.asarray(returns, dtype=np.float64)
    if rf_per_period is None or len(rf_per_period) == 0:
        ex = r_arr[np.isfinite(r_arr)]
    elif len(rf_per_period) == 1:
        rf0 = float(rf_per_period[0])
        if not math.isfinite(rf0):
            ex = np.empty(0, dtype=np.float64)
        else:
            diff = r_arr - rf0
            ex = diff[np.isfinite(diff)]
    else:
        rf_arr = np.asarray(rf_per_period, dtype=np.float64)
        m = min(r_arr.shape[0], rf_arr.shape[0])
        diff = r_arr[:m] - rf_arr[:m]
        ex = diff[np.isfinite(diff)]

    t_len = int(ex.size)
    if t_len < 3:
        return oracle_deflated_sharpe_from_moments(
            math.nan, math.nan, math.nan, t_len, n_trials=eff_trials, periods_per_year=periods_per_year
        )
    sd = float(np.std(ex, ddof=1))
    if not math.isfinite(sd) or sd <= 1e-15:
        return oracle_deflated_sharpe_from_moments(
            math.nan, math.nan, math.nan, t_len, n_trials=eff_trials, periods_per_year=periods_per_year
        )
    sr_ann = (float(np.mean(ex)) / sd) * math.sqrt(periods_per_year)
    skew, ex_kurt = _return_moments(ex)
    return oracle_deflated_sharpe_from_moments(
        sr_ann,
        skew,
        ex_kurt,
        t_len,
        n_trials=eff_trials,
        periods_per_year=periods_per_year,
        sr_trials_std_ann=sr_trials_std_ann,
    )


# ---------------------------------------------------------------------------
# Family 4: Bailey et al. (2015/2017) CSCV Probability of Backtest Overfitting
# ---------------------------------------------------------------------------


def _sharpe_direct(excess: np.ndarray, sqrt_p: float) -> float:
    clean = excess[np.isfinite(excess)]
    if clean.size < 2:
        return 0.0
    sd = float(np.std(clean, ddof=1))
    if sd > 1e-15:
        return (float(np.mean(clean)) / sd) * sqrt_p
    return 0.0


def oracle_cscv_pbo(
    strategy_returns: Sequence[Sequence[float]] | np.ndarray,
    *,
    n_subperiods: int = 16,
    max_combos: int = 2000,
    seed: int = 0,
    rf_per_period: Sequence[float] | np.ndarray | None = None,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
) -> dict[str, Any]:
    """Independent CSCV-PBO oracle over a 2D `(T, N)` strategy return matrix.

    Uses `itertools.combinations(range(S), S // 2)` and direct NumPy sub-matrix concatenation
    (independent of Rust's `O(N * S)` block sufficient-statistics subtraction) plus OLS
    IS-to-OOS performance `degradation_slope`.
    """
    mat = np.asarray(strategy_returns, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError("strategy_returns must be 2D (T, N)")
    t_len, n_strats = mat.shape
    if (
        n_strats < 2
        or n_subperiods < 2
        or n_subperiods % 2 != 0
        or max_combos < 1
        or t_len < 2 * n_subperiods
        or not math.isfinite(periods_per_year)
        or periods_per_year <= 0.0
    ):
        return {
            "pbo": math.nan,
            "logit_median": math.nan,
            "logit_mean": math.nan,
            "degradation_slope": math.nan,
            "n_combos": 0,
            "n_subperiods": n_subperiods,
            "n_strategies": n_strats,
        }

    # Build excess return matrix (T, N)
    if rf_per_period is None or len(rf_per_period) == 0:
        excess = mat.copy()
    elif len(rf_per_period) == 1:
        rf0 = float(rf_per_period[0])
        if not math.isfinite(rf0):
            return {
                "pbo": math.nan,
                "logit_median": math.nan,
                "logit_mean": math.nan,
                "degradation_slope": math.nan,
                "n_combos": 0,
                "n_subperiods": n_subperiods,
                "n_strategies": n_strats,
            }
        excess = mat - rf0
    else:
        rf_arr = np.asarray(rf_per_period, dtype=np.float64)
        if rf_arr.shape[0] < t_len:
            return {
                "pbo": math.nan,
                "logit_median": math.nan,
                "logit_mean": math.nan,
                "degradation_slope": math.nan,
                "n_combos": 0,
                "n_subperiods": n_subperiods,
                "n_strategies": n_strats,
            }
        excess = mat - rf_arr[:t_len, None]

    s = n_subperiods
    block_len = t_len // s
    offset = t_len - block_len * s
    blocks = [excess[offset + b * block_len : offset + (b + 1) * block_len, :] for b in range(s)]

    half = s // 2
    total_combos = math.comb(s, half)
    if total_combos <= max_combos:
        combos: list[tuple[int, ...]] = list(itertools.combinations(range(s), half))
    else:
        # Match Rust's SplitMix64 partial Fisher-Yates sampling deterministically.
        rng_state = seed & MASK64
        seen: set[tuple[int, ...]] = set()
        combos = []
        pool = list(range(s))
        while len(combos) < max_combos:
            for i in range(half):
                rng_state, rnd = _splitmix64_step(rng_state)
                j = i + (rnd % (s - i))
                pool[i], pool[j] = pool[j], pool[i]
            choice = tuple(sorted(pool[:half]))
            if choice not in seen:
                seen.add(choice)
                combos.append(choice)

    sqrt_p = math.sqrt(periods_per_year)
    logits: list[float] = []
    best_is_srs: list[float] = []
    best_oos_srs: list[float] = []
    all_blocks = set(range(s))

    for is_idx in combos:
        oos_idx = sorted(all_blocks - set(is_idx))
        is_mat = np.concatenate([blocks[b] for b in is_idx], axis=0)
        oos_mat = np.concatenate([blocks[b] for b in oos_idx], axis=0)

        sr_is = [_sharpe_direct(is_mat[:, j], sqrt_p) for j in range(n_strats)]
        sr_oos = [_sharpe_direct(oos_mat[:, j], sqrt_p) for j in range(n_strats)]

        # Lowest-index deterministic argmax (strict `>`).
        best_n = 0
        best_val = sr_is[0]
        for j in range(1, n_strats):
            if sr_is[j] > best_val:
                best_val = sr_is[j]
                best_n = j

        target = sr_oos[best_n]
        less = sum(1 for v in sr_oos if v < target)
        equal = sum(1 for v in sr_oos if v == target)
        midrank = less + 0.5 * (equal + 1.0)
        w_bar = min(max(midrank / (n_strats + 1.0), 1e-12), 1.0 - 1e-12)
        logits.append(math.log(w_bar / (1.0 - w_bar)))
        best_is_srs.append(best_val)
        best_oos_srs.append(target)

    n_combos = len(logits)
    pbo = sum(1 for lv in logits if lv <= 0.0) / n_combos
    logit_mean = sum(logits) / n_combos
    sorted_logits = sorted(logits)
    if n_combos % 2 == 1:
        logit_median = sorted_logits[n_combos // 2]
    else:
        logit_median = 0.5 * (sorted_logits[n_combos // 2 - 1] + sorted_logits[n_combos // 2])

    x_arr = np.asarray(best_is_srs, dtype=np.float64)
    y_arr = np.asarray(best_oos_srs, dtype=np.float64)
    if x_arr.size >= 2:
        dx = x_arr - float(np.mean(x_arr))
        denom = float(np.dot(dx, dx))
        deg_slope = float(np.dot(dx, y_arr - float(np.mean(y_arr)))) / denom if denom > 1e-15 else math.nan
    else:
        deg_slope = math.nan

    return {
        "pbo": pbo,
        "logit_median": logit_median,
        "logit_mean": logit_mean,
        "degradation_slope": deg_slope,
        "n_combos": n_combos,
        "n_subperiods": s,
        "n_strategies": n_strats,
    }


# ---------------------------------------------------------------------------
# Family 5: PM Tearsheet, Periodic Tables, Rolling Metrics & Causal Regimes
# ---------------------------------------------------------------------------


def _compound(rets: Sequence[float] | np.ndarray) -> float:
    if len(rets) == 0:
        return math.nan
    acc = 1.0
    for r in rets:
        acc *= 1.0 + float(r)
    out = acc - 1.0
    return out if math.isfinite(out) else math.nan


def _cagr(rets: Sequence[float] | np.ndarray, periods_per_year: float) -> float:
    if len(rets) == 0 or not math.isfinite(periods_per_year) or periods_per_year <= 0.0:
        return math.nan
    tot = _compound(rets)
    if not math.isfinite(tot):
        return math.nan
    if tot > -1.0:
        out = (1.0 + tot) ** (periods_per_year / len(rets)) - 1.0
        return out if math.isfinite(out) else math.nan
    return -1.0


def _mdd_from_returns(rets: Sequence[float] | np.ndarray) -> float:
    if len(rets) == 0:
        return math.nan
    eq = 1.0
    peak = 1.0
    mdd = 0.0
    for r in rets:
        eq *= 1.0 + float(r)
        peak = max(peak, eq)
        dd = eq / peak - 1.0 if peak > 0.0 else 0.0
        mdd = min(mdd, dd)
    return mdd


def _rf_at(rf_vec: Sequence[float], idx: int) -> float:
    if len(rf_vec) == 0:
        return 0.0
    if len(rf_vec) == 1:
        return float(rf_vec[0])
    return float(rf_vec[idx]) if idx < len(rf_vec) else math.nan


def _resolve_rf(
    rf: float | Sequence[float] | Mapping[Any, float] | None,
    dates: Sequence[date],
    periods_per_year: float,
) -> list[float]:
    if rf is None:
        return []
    if isinstance(rf, (int, float)) and not isinstance(rf, bool):
        return [float(rf) / periods_per_year]
    if isinstance(rf, Mapping):
        by_date = {_to_date(k): float(v) for k, v in rf.items()}
        return [by_date.get(d, math.nan) for d in dates]
    return [float(v) for v in rf]


def _beta_ols(r: Sequence[float], bm: Sequence[float]) -> float:
    n = min(len(r), len(bm))
    if n < 2:
        return math.nan
    ar = np.asarray(r[:n], dtype=np.float64)
    ab = np.asarray(bm[:n], dtype=np.float64)
    dr = ar - float(np.mean(ar))
    db = ab - float(np.mean(ab))
    b_ss = float(np.dot(db, db))
    b_sd = math.sqrt(max(b_ss / (n - 1), 0.0))
    if b_sd > 1e-15 and b_ss > 0.0:
        return float(np.dot(dr, db)) / b_ss
    return math.nan


def _capture_ratios(strat_rets: Sequence[float], bm_rets: Sequence[float]) -> tuple[float, float]:
    up_s = up_b = dn_s = dn_b = 1.0
    up_cnt = dn_cnt = 0
    for s, b in zip(strat_rets, bm_rets, strict=False):
        if not (math.isfinite(s) and math.isfinite(b)):
            continue
        if b > 0.0:
            up_s *= 1.0 + s
            up_b *= 1.0 + b
            up_cnt += 1
        elif b < 0.0:
            dn_s *= 1.0 + s
            dn_b *= 1.0 + b
            dn_cnt += 1
    up_cap = (
        (up_s - 1.0) / (up_b - 1.0)
        if up_cnt > 0 and math.isfinite(up_s) and math.isfinite(up_b) and abs(up_b - 1.0) > 1e-15
        else math.nan
    )
    dn_cap = (
        (dn_s - 1.0) / (dn_b - 1.0)
        if dn_cnt > 0 and math.isfinite(dn_s) and math.isfinite(dn_b) and abs(dn_b - 1.0) > 1e-15
        else math.nan
    )
    return (up_cap, dn_cap)


def oracle_classify_vol_regimes_causal(bm: Sequence[float] | np.ndarray) -> list[str | None]:
    """Strictly causal expanding-quantile benchmark volatility tercile classifier (`RV_WINDOW = 20`)."""
    rv_window = 20
    arr = np.asarray(bm, dtype=np.float64)
    n = arr.shape[0]
    labels: list[str | None] = [None] * n
    seen_rv: list[float] = []
    for t in range(n):
        if t + 1 < rv_window or not math.isfinite(float(arr[t])):
            continue
        win = arr[t + 1 - rv_window : t + 1]
        win = win[np.isfinite(win)]
        if win.size < 2:
            continue
        rv = float(np.std(win, ddof=1))
        if not math.isfinite(rv):
            continue
        seen_rv.append(rv)
        seen_sorted = sorted(seen_rv)
        q33 = _linear_quantile_sorted(seen_sorted, 1.0 / 3.0)
        q67 = _linear_quantile_sorted(seen_sorted, 2.0 / 3.0)
        if rv <= q33:
            labels[t] = "Low"
        elif rv <= q67:
            labels[t] = "Mid"
        else:
            labels[t] = "High"
    return labels


def oracle_periodic_table(
    dates: Sequence[date | int | str],
    returns: Sequence[float] | np.ndarray,
    *,
    freq: Literal["M", "W", "Y"] = "M",
    benchmark: Sequence[float] | np.ndarray | None = None,
    turnover_1way: Sequence[float] | np.ndarray | None = None,
    cash_ratio: Sequence[float] | np.ndarray | None = None,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
) -> list[dict[str, Any]]:
    """Independent calendar periodic table (`M`, ISO `W`, `Y`)."""
    ds = [_to_date(d) for d in dates]
    rets = [float(x) for x in returns]
    n = min(len(ds), len(rets))
    groups: dict[str, list[int]] = {}
    for i in range(n):
        d = ds[i]
        if freq == "M":
            key = f"{d.year:04d}-{d.month:02d}"
        elif freq == "W":
            iso = d.isocalendar()
            key = f"{iso.year:04d}-W{iso.week:02d}"
        elif freq == "Y":
            key = f"{d.year:04d}"
        else:
            raise ValueError(f"unsupported freq {freq!r}")
        groups.setdefault(key, []).append(i)

    valid_ppy = math.isfinite(periods_per_year) and periods_per_year > 0.0
    sqrt_p = math.sqrt(periods_per_year) if valid_ppy else math.nan

    def _opt_mean(seq: Sequence[float] | np.ndarray | None, idxs: list[int]) -> float:
        if seq is None:
            return math.nan
        vals = [float(seq[i]) for i in idxs if i < len(seq) and math.isfinite(float(seq[i]))]
        return sum(vals) / len(vals) if vals else math.nan

    rows: list[dict[str, Any]] = []
    for period in sorted(groups.keys()):
        idxs = groups[period]
        p_rets = [rets[i] for i in idxs if math.isfinite(rets[i])]
        ret = _compound(p_rets)
        vol_ann = float(np.std(p_rets, ddof=1)) * sqrt_p if valid_ppy and len(p_rets) >= 2 else math.nan
        mdd = _mdd_from_returns(p_rets)
        to_mean = _opt_mean(turnover_1way, idxs)
        cash_mean = _opt_mean(cash_ratio, idxs)

        if benchmark is not None:
            b_rets = [
                float(benchmark[i])
                for i in idxs
                if i < len(benchmark) and math.isfinite(float(benchmark[i]))
            ]
            bm_ret = _compound(b_rets)
            active_ret = ret - bm_ret if math.isfinite(ret) and math.isfinite(bm_ret) else math.nan
            beat_bm = (active_ret > 0.0) if math.isfinite(active_ret) else None
        else:
            bm_ret = active_ret = math.nan
            beat_bm = None

        rows.append(
            {
                "period": period,
                "n_days": len(idxs),
                "ret": ret,
                "vol_ann": vol_ann,
                "mdd": mdd,
                "to_1way_mean": to_mean,
                "cash_mean": cash_mean,
                "bm_ret": bm_ret,
                "active_ret": active_ret,
                "beat_bm": beat_bm,
            }
        )
    return rows


def oracle_monthly_matrix(
    dates: Sequence[date | int | str],
    returns: Sequence[float] | np.ndarray,
) -> list[dict[str, Any]]:
    """Independent Year x Month return matrix with compounded YTD."""
    ds = [_to_date(d) for d in dates]
    rets = [float(x) for x in returns]
    n = min(len(ds), len(rets))
    by_year: dict[int, list[list[float]]] = {}
    for i in range(n):
        yr = ds[i].year
        buckets = by_year.setdefault(yr, [[] for _ in range(12)])
        if math.isfinite(rets[i]):
            buckets[ds[i].month - 1].append(rets[i])

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    rows: list[dict[str, Any]] = []
    for yr in sorted(by_year.keys()):
        buckets = by_year[yr]
        row: dict[str, Any] = {"year": yr}
        ytd_acc = 1.0
        has_any = False
        for m_idx, name in enumerate(month_names):
            if buckets[m_idx]:
                m_ret = _compound(buckets[m_idx])
                row[name] = m_ret
                if math.isfinite(m_ret):
                    ytd_acc *= 1.0 + m_ret
                    has_any = True
            else:
                row[name] = math.nan
        row["YTD"] = (ytd_acc - 1.0) if has_any and math.isfinite(ytd_acc) else math.nan
        rows.append(row)
    return rows


def oracle_rolling_metrics(
    dates: Sequence[date | int | str],
    returns: Sequence[float] | np.ndarray,
    *,
    window: int = 63,
    benchmark: Sequence[float] | np.ndarray | None = None,
    rf: float | Sequence[float] | Mapping[Any, float] | None = None,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
) -> list[dict[str, Any]]:
    """Independent strictly backward-looking rolling metrics over `[t - window + 1 ..= t]`."""
    ds = [_to_date(d) for d in dates]
    rets = [float(x) for x in returns]
    n = min(len(ds), len(rets))
    rf_vec = _resolve_rf(rf, ds[:n], periods_per_year)
    valid_cfg = window > 0 and math.isfinite(periods_per_year) and periods_per_year > 0.0
    sqrt_p = math.sqrt(periods_per_year) if valid_cfg else math.nan

    rows: list[dict[str, Any]] = []
    for t in range(n):
        d_str = ds[t].isoformat()
        if not valid_cfg or t + 1 < window:
            rows.append(
                {
                    "date": d_str,
                    "ret": math.nan,
                    "vol_ann": math.nan,
                    "sharpe": math.nan,
                    "mdd": math.nan,
                    "active_ret": math.nan,
                    "ir": math.nan,
                    "beta": math.nan,
                }
            )
            continue
        start = t + 1 - window
        w_rets = []
        w_ex = []
        for i in range(start, t + 1):
            r_i = rets[i]
            if math.isfinite(r_i):
                w_rets.append(r_i)
                rf_i = _rf_at(rf_vec, i)
                if math.isfinite(rf_i):
                    w_ex.append(r_i - rf_i)
        ret = _compound(w_rets)
        vol_ann = float(np.std(w_rets, ddof=1)) * sqrt_p if len(w_rets) >= 2 else math.nan
        if len(w_ex) >= 2:
            sd_ex = float(np.std(w_ex, ddof=1))
            sharpe = (float(np.mean(w_ex)) / sd_ex) * sqrt_p if sd_ex > 1e-15 else math.nan
        else:
            sharpe = math.nan
        mdd = _mdd_from_returns(w_rets)

        if benchmark is not None:
            r_pair, b_pair, r_ex_pair, b_ex_pair, act = [], [], [], [], []
            for i in range(start, t + 1):
                if i < len(benchmark):
                    r_i = rets[i]
                    b_i = float(benchmark[i])
                    if math.isfinite(r_i) and math.isfinite(b_i):
                        r_pair.append(r_i)
                        b_pair.append(b_i)
                        act.append(r_i - b_i)
                        rf_i = _rf_at(rf_vec, i)
                        if math.isfinite(rf_i):
                            r_ex_pair.append(r_i - rf_i)
                            b_ex_pair.append(b_i - rf_i)
            if r_pair:
                cr = _compound(r_pair)
                cb = _compound(b_pair)
                active_ret = cr - cb if math.isfinite(cr) and math.isfinite(cb) else math.nan
            else:
                active_ret = math.nan
            if len(act) >= 2:
                te = float(np.std(act, ddof=1))
                ir_val = (float(np.mean(act)) / te) * sqrt_p if te > 1e-15 else math.nan
            else:
                ir_val = math.nan
            beta_val = _beta_ols(r_ex_pair, b_ex_pair)
        else:
            active_ret = ir_val = beta_val = math.nan

        rows.append(
            {
                "date": d_str,
                "ret": ret,
                "vol_ann": vol_ann,
                "sharpe": sharpe,
                "mdd": mdd,
                "active_ret": active_ret,
                "ir": ir_val,
                "beta": beta_val,
            }
        )
    return rows


def oracle_pm_tearsheet(
    dates: Sequence[date | int | str],
    returns: Sequence[float] | np.ndarray,
    *,
    benchmark: Sequence[float] | np.ndarray | None = None,
    rf: float | Sequence[float] | Mapping[Any, float] | None = None,
    turnover_1way: Sequence[float] | np.ndarray | None = None,
    cash_ratio: Sequence[float] | np.ndarray | None = None,
    n_holdings: Sequence[float] | np.ndarray | None = None,
    ex_best_days: int = 5,
    rolling_window: int = 63,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
) -> dict[str, Any]:
    """Independent 4-layer PM tearsheet reference oracle matching `compute_pm_tearsheet`."""
    ds = [_to_date(d) for d in dates]
    rets = [float(x) for x in returns]
    n = min(len(ds), len(rets))
    ds = ds[:n]
    rets = rets[:n]
    rf_vec = _resolve_rf(rf, ds, periods_per_year)
    valid_ppy = math.isfinite(periods_per_year) and periods_per_year > 0.0
    sqrt_p = math.sqrt(periods_per_year) if valid_ppy else math.nan

    monthly = oracle_periodic_table(
        ds, rets, freq="M", benchmark=benchmark, turnover_1way=turnover_1way, cash_ratio=cash_ratio, periods_per_year=periods_per_year
    )
    weekly = oracle_periodic_table(
        ds, rets, freq="W", benchmark=benchmark, turnover_1way=turnover_1way, cash_ratio=cash_ratio, periods_per_year=periods_per_year
    )
    rolling = oracle_rolling_metrics(
        ds, rets, window=rolling_window, benchmark=benchmark, rf=rf_vec, periods_per_year=periods_per_year
    )

    m_rets = [r["ret"] for r in monthly if math.isfinite(r["ret"])]
    monthly_win_rate = sum(1 for x in m_rets if x > 0.0) / len(m_rets) if m_rets else math.nan
    worst_month = min(m_rets) if m_rets else math.nan

    cur_streak = max_streak = 0
    for row in monthly:
        rv = row["ret"]
        if math.isfinite(rv) and rv < 0.0:
            cur_streak += 1
            max_streak = max(max_streak, cur_streak)
        elif math.isfinite(rv):
            cur_streak = 0

    m_act = [r["active_ret"] for r in monthly if math.isfinite(r["active_ret"])]
    monthly_active_win_rate = sum(1 for x in m_act if x > 0.0) / len(m_act) if m_act else math.nan
    monthly_active_median = _linear_quantile_sorted(sorted(m_act), 0.50) if m_act else math.nan

    w_rets = [r["ret"] for r in weekly if math.isfinite(r["ret"])]
    weekly_win_rate = sum(1 for x in w_rets if x > 0.0) / len(w_rets) if w_rets else math.nan
    w_act = [r["active_ret"] for r in weekly if math.isfinite(r["active_ret"])]
    weekly_active_win_rate = sum(1 for x in w_act if x > 0.0) / len(w_act) if w_act else math.nan

    r_sh = sorted(r["sharpe"] for r in rolling if math.isfinite(r["sharpe"]))
    rolling_sharpe_p10 = _linear_quantile_sorted(r_sh, 0.10)
    rolling_sharpe_p25 = _linear_quantile_sorted(r_sh, 0.25)
    rolling_sharpe_median = _linear_quantile_sorted(r_sh, 0.50)

    r_act = [r["active_ret"] for r in rolling if math.isfinite(r["active_ret"])]
    rolling_active_pos_pct = sum(1 for x in r_act if x > 0.0) / len(r_act) if r_act else math.nan

    # Underwater episode state machine
    eq = peak = 1.0
    peak_date = ds[0] if n > 0 else date(1970, 1, 1)
    dd_sum = dd_sq_sum = 0.0
    dd_cnt = cur_uw = max_uw = 0
    in_ep = False
    ep_peak = ep_trough = peak_date
    ep_depth = 0.0
    episodes: list[dict[str, Any]] = []
    for i in range(n):
        r = rets[i]
        if not math.isfinite(r):
            continue
        eq *= 1.0 + r
        if eq >= peak * (1.0 - 1e-12):
            if in_ep:
                episodes.append(
                    {
                        "peak_date": ep_peak.isoformat(),
                        "trough_date": ep_trough.isoformat(),
                        "recovery_date": ds[i].isoformat(),
                        "depth": ep_depth,
                        "duration_days": cur_uw,
                    }
                )
                in_ep = False
            peak = max(peak, eq)
            peak_date = ds[i]
            cur_uw = 0
            dd_cnt += 1
        else:
            dd = eq / peak - 1.0 if peak > 0.0 else 0.0
            dd_sum += dd
            dd_sq_sum += dd * dd
            dd_cnt += 1
            cur_uw += 1
            max_uw = max(max_uw, cur_uw)
            if not in_ep:
                in_ep = True
                ep_peak = peak_date
                ep_trough = ds[i]
                ep_depth = dd
            elif dd < ep_depth:
                ep_depth = dd
                ep_trough = ds[i]
    if in_ep:
        episodes.append(
            {
                "peak_date": ep_peak.isoformat(),
                "trough_date": ep_trough.isoformat(),
                "recovery_date": None,
                "depth": ep_depth,
                "duration_days": cur_uw,
            }
        )
    episodes.sort(key=lambda e: (e["depth"], -e["duration_days"], e["peak_date"]))
    top_drawdowns = episodes[:3]
    avg_drawdown = dd_sum / dd_cnt if dd_cnt > 0 else math.nan
    ulcer_index = math.sqrt(dd_sq_sum / dd_cnt) if dd_cnt > 0 else math.nan

    # Layer 2: daily tail & concentration
    clean_rets = []
    clean_rfs = []
    clean_ex = []
    for i in range(n):
        if math.isfinite(rets[i]):
            clean_rets.append(rets[i])
            rf_i = _rf_at(rf_vec, i)
            clean_rfs.append(rf_i)
            if math.isfinite(rf_i):
                clean_ex.append(rets[i] - rf_i)

    if clean_rets and valid_ppy:
        trimmed = list(clean_rets)
        if ex_best_days > 0:
            order = sorted(range(len(trimmed)), key=lambda idx: (-trimmed[idx], idx))
            for idx in order[: min(ex_best_days, len(trimmed))]:
                trimmed[idx] = 0.0
        ex_best_n_cagr = _cagr(trimmed, periods_per_year)
        trimmed_ex = [r - rf_i for r, rf_i in zip(trimmed, clean_rfs, strict=True) if math.isfinite(r - rf_i)]
        if len(trimmed_ex) >= 2:
            sd_te = float(np.std(trimmed_ex, ddof=1))
            ex_best_n_sharpe = (float(np.mean(trimmed_ex)) / sd_te) * sqrt_p if sd_te > 1e-15 else math.nan
        else:
            ex_best_n_sharpe = math.nan
    else:
        ex_best_n_cagr = ex_best_n_sharpe = math.nan

    if valid_ppy and clean_ex:
        down_sq = sum(x * x for x in clean_ex if x < 0.0)
        down_dev = math.sqrt(down_sq / len(clean_ex))
        sortino = (float(np.mean(clean_ex)) / down_dev) * sqrt_p if down_dev > 1e-15 else math.nan
    else:
        sortino = math.nan

    skew, excess_kurtosis = _return_moments(clean_rets)
    sorted_rets = sorted(clean_rets)
    p01 = _linear_quantile_sorted(sorted_rets, 0.01)
    p05 = _linear_quantile_sorted(sorted_rets, 0.05)
    p95 = _linear_quantile_sorted(sorted_rets, 0.95)
    cvar_95 = float(np.mean([r for r in sorted_rets if r <= p05])) if math.isfinite(p05) else math.nan
    cvar_99 = float(np.mean([r for r in sorted_rets if r <= p01])) if math.isfinite(p01) else math.nan
    worst_1d = sorted_rets[0] if sorted_rets else math.nan
    if len(clean_rets) >= 5:
        worst_5d = min(_compound(clean_rets[i : i + 5]) for i in range(len(clean_rets) - 4))
    else:
        worst_5d = math.nan
    tail_ratio = p95 / abs(p05) if math.isfinite(p95) and math.isfinite(p05) and abs(p05) > 1e-15 else math.nan
    if clean_rets:
        pain = sum(abs(r) for r in clean_rets if r < 0.0)
        gain_to_pain = sum(clean_rets) / pain if pain > 1e-15 else math.nan
    else:
        gain_to_pain = math.nan

    # Layer 3: benchmark & strictly causal vol regimes
    if benchmark is not None:
        aligned_n = min(n, len(benchmark))
        r_al, b_al, r_ex_al, b_ex_al, act_al = [], [], [], [], []
        for i in range(aligned_n):
            r_i = rets[i]
            b_i = float(benchmark[i])
            if math.isfinite(r_i) and math.isfinite(b_i):
                r_al.append(r_i)
                b_al.append(b_i)
                act_al.append(r_i - b_i)
                rf_i = _rf_at(rf_vec, i)
                if math.isfinite(rf_i):
                    r_ex_al.append(r_i - rf_i)
                    b_ex_al.append(b_i - rf_i)
        corr_opt = oracle_pearson_corr(r_al, b_al)
        corr_val = corr_opt if corr_opt is not None else math.nan
        beta_val = _beta_ols(r_ex_al, b_ex_al)
        jensen_alpha = (
            (float(np.mean(r_ex_al)) - beta_val * float(np.mean(b_ex_al))) * periods_per_year
            if valid_ppy and math.isfinite(beta_val) and r_ex_al
            else math.nan
        )
        if valid_ppy and r_al:
            cr = _cagr(r_al, periods_per_year)
            cb = _cagr(b_al, periods_per_year)
            active_cagr = cr - cb if math.isfinite(cr) and math.isfinite(cb) else math.nan
        else:
            active_cagr = math.nan
        te_ann = float(np.std(act_al, ddof=1)) * sqrt_p if valid_ppy and len(act_al) >= 2 else math.nan
        info_ratio = (
            (float(np.mean(act_al)) * periods_per_year) / te_ann
            if valid_ppy and math.isfinite(te_ann) and te_ann > 1e-15
            else math.nan
        )
        up_m, dn_m = _capture_ratios([r["ret"] for r in monthly], [r["bm_ret"] for r in monthly])
        up_d, dn_d = _capture_ratios(r_al, b_al)

        regimes = oracle_classify_vol_regimes_causal(benchmark[:aligned_n])
        buckets: dict[str, list[float]] = {"Low": [], "Mid": [], "High": []}
        for t, reg in enumerate(regimes):
            if reg is None:
                continue
            r_i = rets[t]
            b_i = float(benchmark[t])
            if math.isfinite(r_i) and math.isfinite(b_i):
                buckets[reg].append(r_i - b_i)

        def _ann_reg(vals: list[float]) -> float:
            return (sum(vals) / len(vals)) * periods_per_year if valid_ppy and vals else math.nan

        vol_reg = {
            "low": _ann_reg(buckets["Low"]),
            "mid": _ann_reg(buckets["Mid"]),
            "high": _ann_reg(buckets["High"]),
            "n_low": len(buckets["Low"]),
            "n_mid": len(buckets["Mid"]),
            "n_high": len(buckets["High"]),
        }
    else:
        corr_val = beta_val = jensen_alpha = active_cagr = te_ann = info_ratio = math.nan
        up_m = dn_m = up_d = dn_d = math.nan
        vol_reg = {"low": math.nan, "mid": math.nan, "high": math.nan, "n_low": 0, "n_mid": 0, "n_high": 0}

    # Layer 4: microstructure
    if cash_ratio is not None:
        c_clean = sorted(float(x) for x in cash_ratio[:n] if math.isfinite(float(x)))
        if c_clean:
            cash_mean = sum(c_clean) / len(c_clean)
            cash_median = _linear_quantile_sorted(c_clean, 0.50)
            cash_p90 = _linear_quantile_sorted(c_clean, 0.90)
            cash_max = c_clean[-1]
            cash_pct_gt_20pct = sum(1 for c in c_clean if c > 0.20) / len(c_clean)
        else:
            cash_mean = cash_median = cash_p90 = cash_max = cash_pct_gt_20pct = math.nan
    else:
        cash_mean = cash_median = cash_p90 = cash_max = cash_pct_gt_20pct = math.nan

    if n_holdings is not None:
        h_clean = [float(x) for x in n_holdings[:n] if math.isfinite(float(x))]
        if h_clean:
            holdings_mean = sum(h_clean) / len(h_clean)
            holdings_min = min(h_clean)
            holdings_max = max(h_clean)
        else:
            holdings_mean = holdings_min = holdings_max = math.nan
    else:
        holdings_mean = holdings_min = holdings_max = math.nan

    if turnover_1way is not None:
        to_clean = [float(x) for x in turnover_1way[:n] if math.isfinite(float(x))]
        ann_to = (sum(to_clean) / len(to_clean)) * periods_per_year if valid_ppy and to_clean else math.nan
        if math.isfinite(ann_to) and ann_to > 1e-12:
            s_cagr = _cagr(clean_rets, periods_per_year)
            ret_per_to_bps = (s_cagr / ann_to) * 1e4 if math.isfinite(s_cagr) else math.nan
            act_per_to_bps = (active_cagr / ann_to) * 1e4 if math.isfinite(active_cagr) else math.nan
        else:
            ret_per_to_bps = act_per_to_bps = math.nan
    else:
        ret_per_to_bps = act_per_to_bps = math.nan

    return {
        "monthly_win_rate": monthly_win_rate,
        "monthly_active_win_rate": monthly_active_win_rate,
        "monthly_active_median": monthly_active_median,
        "worst_month": worst_month,
        "max_losing_months_streak": max_streak,
        "weekly_win_rate": weekly_win_rate,
        "weekly_active_win_rate": weekly_active_win_rate,
        "rolling_sharpe_p10": rolling_sharpe_p10,
        "rolling_sharpe_p25": rolling_sharpe_p25,
        "rolling_sharpe_median": rolling_sharpe_median,
        "rolling_active_pos_pct": rolling_active_pos_pct,
        "max_underwater_days": max_uw,
        "avg_drawdown": avg_drawdown,
        "ulcer_index": ulcer_index,
        "top_drawdowns": top_drawdowns,
        "ex_best_n_cagr": ex_best_n_cagr,
        "ex_best_n_sharpe": ex_best_n_sharpe,
        "sortino": sortino,
        "skew": skew,
        "excess_kurtosis": excess_kurtosis,
        "cvar_95": cvar_95,
        "cvar_99": cvar_99,
        "worst_1d": worst_1d,
        "worst_5d": worst_5d,
        "tail_ratio": tail_ratio,
        "gain_to_pain": gain_to_pain,
        "corr": corr_val,
        "beta": beta_val,
        "jensen_alpha_ann": jensen_alpha,
        "active_cagr": active_cagr,
        "tracking_error_ann": te_ann,
        "information_ratio": info_ratio,
        "up_capture_monthly": up_m,
        "down_capture_monthly": dn_m,
        "up_capture_daily": up_d,
        "down_capture_daily": dn_d,
        "vol_regime_active_ret": vol_reg,
        "cash_mean": cash_mean,
        "cash_median": cash_median,
        "cash_p90": cash_p90,
        "cash_max": cash_max,
        "cash_pct_gt_20pct": cash_pct_gt_20pct,
        "holdings_mean": holdings_mean,
        "holdings_min": holdings_min,
        "holdings_max": holdings_max,
        "ret_per_turnover_bps": ret_per_to_bps,
        "active_ret_per_turnover_bps": act_per_to_bps,
    }


# ---------------------------------------------------------------------------
# Family 6: Quantile Bucketing, Decile Geometry, Role & MR Stationary Bootstrap
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OracleRoleThresholds:
    min_daily_icir: float = 0.15
    min_mono: float = 0.70
    min_long_share: float = 0.48
    max_short_share: float = 0.35


DEFAULT_ROLE_THRESHOLDS: OracleRoleThresholds = OracleRoleThresholds()


def oracle_mr_stationary_bootstrap(
    oriented_daily: Sequence[Sequence[float]] | np.ndarray,
    *,
    reps: int = 500,
    block_len: float = 5.0,
    seed: int = 42,
    slice_tag: int = MR_SLICE_TAG_FULL,
) -> tuple[float | None, float | None]:
    """Patton & Timmermann (2010) MR test via Politis-Romano circular stationary bootstrap."""
    if not math.isfinite(block_len) or block_len <= 0.0:
        raise ValueError("block_len must be finite > 0")
    mat = np.asarray(oriented_daily, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 2:
        raise ValueError("oriented_daily must be 2D (G >= 2, T)")
    g, t_len = mat.shape
    if reps == 0 or t_len < 2:
        return (None, None)

    spreads = np.diff(mat, axis=0).T  # shape (T, G - 1)
    if not np.all(np.isfinite(spreads)):
        raise ValueError("non-finite daily spread encountered")
    obs = np.mean(spreads, axis=0)
    n_spreads = g - 1

    q = min(1.0 / block_len, 1.0)
    _, state = _splitmix64_step((seed ^ slice_tag) & MASK64)
    if state == 0:
        state = 0x9E37_79B9_7F4A_7C15
    scale_u53 = 1.0 / float(1 << 53)

    centered = np.empty((reps, n_spreads), dtype=np.float64)
    for b in range(reps):
        state, r0 = _xorshift64_star(state)
        idx = r0 % t_len
        acc = spreads[idx].copy()
        for _ in range(1, t_len):
            state, ru = _xorshift64_star(state)
            u = float(ru >> 11) * scale_u53
            if u < q:
                state, rn = _xorshift64_star(state)
                idx = rn % t_len
            else:
                idx = 0 if idx + 1 == t_len else idx + 1
            acc += spreads[idx]
        centered[b] = acc / t_len - obs

    j_obs = float(np.min(obs))
    j_stars = np.min(centered, axis=1)
    mr_pvalue = float(np.mean(j_stars > j_obs))

    if reps < 2:
        return (mr_pvalue, None)
    sd_c = np.std(centered, axis=0, ddof=1)
    if not np.all(np.isfinite(sd_c)) or np.any(sd_c <= 1e-15):
        return (mr_pvalue, None)
    j_obs_s = float(np.min(obs / sd_c))
    j_stars_s = np.min(centered / sd_c[None, :], axis=1)
    mr_stud_p = float(np.mean(j_stars_s > j_obs_s))
    return (mr_pvalue, mr_stud_p)


def oracle_quantile_and_mr_bootstrap(
    *,
    dates: Sequence[date | int | str] | None = None,
    values: Sequence[Sequence[float]] | np.ndarray | None = None,
    symbols: Sequence[str] | None = None,
    groups: int = 5,
    rebalance_every: int = 1,
    warmup: int = 1,
    auto_warmup: bool = False,
    min_obs_policy: Literal["raise", "skip_day"] = "raise",
    gross_ann: Sequence[float] | np.ndarray | None = None,
    daily_icir: float | None = None,
    thresholds: OracleRoleThresholds = DEFAULT_ROLE_THRESHOLDS,
    oriented_daily: Sequence[Sequence[float]] | np.ndarray | None = None,
    mr_reps: int = 200,
    mr_block_len: float = 5.0,
    mr_seed: int = 42,
    mr_slice_tag: int = MR_SLICE_TAG_FULL,
) -> dict[str, Any]:
    """Combined quantile assignment, decile geometry, role classification, and MR bootstrap oracle."""
    out: dict[str, Any] = {}

    if values is not None:
        if dates is None or symbols is None:
            raise ValueError("dates and symbols are required for quantile bucket assignment")
        mat = np.asarray(values, dtype=np.float64)
        n_dates, n_assets = mat.shape
        ds = [_to_date(d) for d in dates]
        epoch = date(1970, 1, 1)
        min_start_t = max(warmup, 1)
        if auto_warmup:
            start_t = next(
                (t for t in range(min_start_t, n_dates) if int(np.sum(np.isfinite(mat[t]))) >= groups),
                None,
            )
            if start_t is None:
                raise ValueError("no session satisfies auto_warmup >= groups")
        else:
            start_t = min_start_t

        group_of = np.zeros((n_dates, n_assets), dtype=np.uint8)
        skip_rebal = [False] * n_dates
        prev_rebal_t: int | None = None
        active_day = 0
        valid_counts: list[int] = []

        for t in range(start_t, n_dates):
            cands = [
                (0.0 if mat[t, i] == 0.0 else float(mat[t, i]), i)
                for i in range(n_assets)
                if math.isfinite(float(mat[t, i]))
            ]
            m = len(cands)
            valid_counts.append(m)
            if prev_rebal_t is not None and (active_day % rebalance_every != 0):
                group_of[t] = group_of[prev_rebal_t]
                skip_rebal[t] = True
                active_day += 1
                continue
            if m < groups:
                if min_obs_policy == "raise":
                    raise ValueError(f"session {ds[t].isoformat()} has {m} < groups={groups}")
                if prev_rebal_t is not None:
                    group_of[t] = group_of[prev_rebal_t]
                    skip_rebal[t] = True
                active_day += 1
                continue
            day_days = (ds[t] - epoch).days
            cands.sort(key=lambda item: (item[0], _tie_break_hash(day_days, symbols[item[1]]), symbols[item[1]]))
            base, rem = divmod(m, groups)
            cursor = 0
            for g in range(groups):
                sz = base + (1 if g < rem else 0)
                for _, asset_idx in cands[cursor : cursor + sz]:
                    group_of[t, asset_idx] = g + 1
                cursor += sz
            prev_rebal_t = t
            active_day += 1

        if prev_rebal_t is None:
            raise ValueError("no valid rebalance session found")
        vc_sorted = sorted(valid_counts)
        n_act = len(vc_sorted)
        med = float(vc_sorted[n_act // 2]) if n_act % 2 == 1 else 0.5 * (vc_sorted[n_act // 2 - 1] + vc_sorted[n_act // 2])
        out["assignment"] = {
            "start_t": start_t,
            "group_of": group_of,
            "skip_rebalance": skip_rebal,
            "coverage": {
                "active_days": n_act,
                "valid_min": vc_sorted[0],
                "valid_median": med,
                "valid_max": vc_sorted[-1],
            },
        }

    if gross_ann is not None:
        ga = np.asarray(gross_ann, dtype=np.float64)
        g_len = ga.shape[0]
        if g_len < 2 or not np.all(np.isfinite(ga)):
            raise ValueError("gross_ann must have length >= 2 and finite entries")
        xs = np.arange(1, g_len + 1, dtype=np.float64)
        mono = oracle_pearson_corr(oracle_average_ranks(xs), oracle_average_ranks(ga)) or 0.0
        r_lin = oracle_pearson_corr(xs, ga) or 0.0
        lin_r2 = (1.0 if r_lin >= 0.0 else -1.0) * r_lin * r_lin
        step_pos_rate = sum(1 for k in range(g_len - 1) if ga[k + 1] > ga[k]) / (g_len - 1)
        ew_mean = float(np.mean(ga))
        spread = float(ga[-1] - ga[0])
        top_step = float(ga[-1] - ga[-2])
        if spread > 1e-9:
            long_share: float | None = (float(ga[-1]) - ew_mean) / spread
            top_gap: float | None = top_step / (spread / (g_len - 1))
        else:
            long_share = None
            top_gap = None
        mr_p, mr_stud_p = (
            oracle_mr_stationary_bootstrap(
                oriented_daily,
                reps=mr_reps,
                block_len=mr_block_len,
                seed=mr_seed,
                slice_tag=mr_slice_tag,
            )
            if oriented_daily is not None
            else (None, None)
        )
        geom = {
            "groups": g_len,
            "spearman_mono": mono,
            "linearity_r2": lin_r2,
            "step_pos_rate": step_pos_rate,
            "spread_gross_ann": spread,
            "top_step_gross_ann": top_step,
            "ew_decile_mean_gross_ann": ew_mean,
            "long_share": long_share,
            "top_gap": top_gap,
            "mr_pvalue": mr_p,
            "mr_studentized_pvalue": mr_stud_p,
        }
        out["geometry"] = geom

        if daily_icir is not None:
            if not math.isfinite(daily_icir) or daily_icir < 0.0 or spread <= 1e-9:
                role = "inverted"
            elif daily_icir < thresholds.min_daily_icir:
                role = "weak"
            elif (top_gap if top_gap is not None else -1.0) < 0.0:
                role = "head_collapse"
            elif mono < thresholds.min_mono:
                role = "nonlinear"
            else:
                ls_v = long_share if long_share is not None else 0.0
                if ls_v <= thresholds.max_short_share:
                    role = "short_screen"
                elif ls_v >= thresholds.min_long_share:
                    role = "long_alpha"
                else:
                    role = "balanced"
            out["role"] = role
    elif oriented_daily is not None:
        mr_p, mr_stud_p = oracle_mr_stationary_bootstrap(
            oriented_daily,
            reps=mr_reps,
            block_len=mr_block_len,
            seed=mr_seed,
            slice_tag=mr_slice_tag,
        )
        out["mr_pvalue"] = mr_p
        out["mr_studentized_pvalue"] = mr_stud_p

    return out
