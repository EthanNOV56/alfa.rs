"""Independent pure-Python + NumPy reference oracle for `alfars-strat`.

Contract:
- Zero imports from `alfars` and zero optional `--extra oracle` / `scipy` dependencies
  (runs cleanly under CI's `uv sync --extra dev --extra interop` using Python stdlib + NumPy).
- Implements purged expanding/rolling walk-forward linear regression directly from raw
  cross-sectional feature slices (`np.linalg.solve` / `np.linalg.lstsq` / raw-sample
  coordinate descent — WITHOUT prefix-Gram differencing) to independently audit
  `alfars-strat::linear`'s `PrefixGrams` engine against catastrophic cancellation and
  window boundary errors.
- Implements strictly causal `FixedShare` and `DiscountedMwu` online expert aggregation
  enforcing `s + purge_gap <= t`, exact average-rank Spearman Rank-IC loss, log-space
  softmax, effective expert count `N_eff`, one-way weight turnover, and live-row scoring.
- Implements independent cross-sectional preprocessing (`cs_rank`, `cs_zscore`,
  `cs_rank_gauss`) and stateless preview blending (`rank_average`, `zscore_average`,
  `rank_gauss_average`, `equal_weight`) across missing policies (`renormalize`, `zero`, `drop`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

_STD_NORM = NormalDist()


# ---------------------------------------------------------------------------
# 1. Cross-sectional ranking, transforms, imputation & preview blending
# ---------------------------------------------------------------------------


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute exact 1-based average mid-ranks for a 1-D finite float64 array."""
    x = np.asarray(values, dtype=np.float64)
    n = x.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rank_ic(x: np.ndarray, y: np.ndarray) -> float | None:
    """Exact cross-sectional Spearman rank correlation with average-rank tie handling."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    if xv.size != yv.size or xv.size < 2:
        return None
    rx = average_ranks(xv)
    ry = average_ranks(yv)
    dx = rx - float(np.mean(rx))
    dy = ry - float(np.mean(ry))
    vx = float(np.dot(dx, dx))
    vy = float(np.dot(dy, dy))
    if vx <= 1e-18 or vy <= 1e-18:
        return None
    corr = float(np.dot(dx, dy) / np.sqrt(vx * vy))
    return float(np.clip(corr, -1.0, 1.0))


def transform_cs_row(row: np.ndarray, transform: str) -> np.ndarray:
    """Apply cross-sectional standardization (`none`, `cs_rank`, `cs_zscore`, `cs_rank_gauss`)."""
    out = np.asarray(row, dtype=np.float64).copy()
    if transform == "none":
        return out
    fin = np.isfinite(out)
    m = int(np.sum(fin))
    if m == 0:
        return out
    if m == 1:
        out[fin] = 0.0
        return out
    vals = out[fin]
    if transform == "cs_rank":
        r0 = average_ranks(vals) - 1.0
        out[fin] = r0 / float(m - 1) - 0.5
        return out
    if transform == "cs_zscore":
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1))
        floor = 1e-12 * max(abs(mean), 1.0)
        if not np.isfinite(std) or std <= floor:
            out[fin] = 0.0
        else:
            out[fin] = (vals - mean) / std
        return out
    if transform == "cs_rank_gauss":
        r1 = average_ranks(vals)
        probs = (r1 - 0.5) / float(m)
        out[fin] = np.array([_STD_NORM.inv_cdf(float(p)) for p in probs], dtype=np.float64)
        return out
    raise ValueError(f"unsupported feature_transform: {transform!r}")


def transform_and_impute_cs_row(
    row: np.ndarray,
    *,
    transform: str = "none",
    impute: str | None = None,
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Mask, cross-sectionally transform, and optionally impute active missing entries."""
    out = np.asarray(row, dtype=np.float64).copy()
    if active_mask is not None:
        active = np.asarray(active_mask, dtype=bool)
        out[~active] = np.nan
    else:
        active = np.ones(out.shape, dtype=bool)

    out = transform_cs_row(out, transform)
    if impute is None or impute == "drop":
        return out
    missing_active = active & ~np.isfinite(out)
    if not np.any(missing_active):
        return out
    if impute == "zero":
        out[missing_active] = 0.0
        return out
    if impute == "median":
        fin_vals = out[np.isfinite(out)]
        fill = float(np.median(fin_vals)) if fin_vals.size > 0 else 0.0
        out[missing_active] = fill
        return out
    raise ValueError(f"unsupported impute policy: {impute!r}")


def prepare_feature_tensor(
    features: Sequence[np.ndarray],
    *,
    transform: str = "cs_rank",
    impute: str | None = "zero",
    active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `(T, N, p)` transformed/imputed feature tensor and `(T, N)` eligible cell mask."""
    p = len(features)
    if p == 0:
        raise ValueError("features must be non-empty")
    raw = [np.asarray(f, dtype=np.float64) for f in features]
    t_len, n_assets = raw[0].shape
    for arr in raw[1:]:
        if arr.shape != (t_len, n_assets):
            raise ValueError("all feature panels must share identical (T, N) shape")

    any_fin = np.zeros((t_len, n_assets), dtype=bool)
    for arr in raw:
        any_fin |= np.isfinite(arr)
    if active_mask is not None:
        eligible = np.asarray(active_mask, dtype=bool) & any_fin
    else:
        eligible = any_fin.copy()

    x = np.full((t_len, n_assets, p), np.nan, dtype=np.float64)
    for t in range(t_len):
        elig_row = eligible[t]
        for f_idx in range(p):
            x[t, :, f_idx] = transform_and_impute_cs_row(
                raw[f_idx][t],
                transform=transform,
                impute=impute,
                active_mask=elig_row,
            )

    if impute == "drop":
        all_fin = np.all(np.isfinite(x), axis=-1)
        eligible = eligible & all_fin
    return x, eligible


def preview_blend_oracle(
    panels: Sequence[np.ndarray],
    *,
    method: str = "rank_average",
    weights: Sequence[float] | None = None,
    missing_policy: str = "renormalize",
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Independent reference for `lab.strat.preview` stateless multi-factor blending."""
    k = len(panels)
    if k == 0:
        raise ValueError("panels must be non-empty")
    raw = [np.asarray(p, dtype=np.float64) for p in panels]
    t_len, n_assets = raw[0].shape
    w = (
        np.full(k, 1.0 / k, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    if w.shape != (k,):
        raise ValueError("weights length must match panels")

    transform_map = {
        "equal_weight": "none",
        "rank_average": "cs_rank",
        "zscore_average": "cs_zscore",
        "rank_gauss_average": "cs_rank_gauss",
    }
    if method not in transform_map:
        raise ValueError(f"unsupported preview method: {method!r}")
    tf = transform_map[method]

    transformed = np.full((k, t_len, n_assets), np.nan, dtype=np.float64)
    for idx in range(k):
        for t in range(t_len):
            row = raw[idx][t].copy()
            if active_mask is not None:
                row[~active_mask[t]] = np.nan
            transformed[idx, t] = transform_cs_row(row, tf)

    out = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    w_abs_sum = float(np.sum(np.abs(w)))
    for t in range(t_len):
        for a in range(n_assets):
            if active_mask is not None and not active_mask[t, a]:
                continue
            vals = transformed[:, t, a]
            fin = np.isfinite(vals)
            if not np.any(fin):
                continue
            if missing_policy == "drop":
                if not np.all(fin) or w_abs_sum <= 1e-12:
                    continue
                out[t, a] = float(np.dot(w, vals) / w_abs_sum)
            elif missing_policy == "zero":
                if w_abs_sum <= 1e-12:
                    continue
                filled = np.where(fin, vals, 0.0)
                out[t, a] = float(np.dot(w, filled) / w_abs_sum)
            elif missing_policy == "renormalize":
                den = float(np.sum(np.abs(w[fin])))
                if den <= 1e-12:
                    continue
                out[t, a] = float(np.dot(w[fin], vals[fin]) / den)
            else:
                raise ValueError(f"unsupported missing_policy: {missing_policy!r}")
    return out


# ---------------------------------------------------------------------------
# 2. Purged Walk-Forward Schedule & Independent Linear Solvers (NO PrefixGram)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WalkForwardWindow:
    train_start: int
    train_end: int
    inf_start: int
    inf_end: int


def build_walkforward_schedule(
    fit_start: int,
    inf_start: int,
    inf_end: int,
    *,
    cadence_days: int,
    fit_mode: str = "expanding",
    rolling_window_days: int | None = None,
    effective_purge: int = 0,
) -> list[WalkForwardWindow]:
    """Independent index scheduler enforcing `train_end + effective_purge < inf_start`."""
    if cadence_days < 1:
        raise ValueError("cadence_days must be >= 1")
    if fit_mode not in ("expanding", "rolling"):
        raise ValueError(f"unsupported fit_mode: {fit_mode!r}")
    if fit_mode == "rolling" and (rolling_window_days is None or rolling_window_days < 1):
        raise ValueError("rolling_window_days must be >= 1 for rolling mode")

    windows: list[WalkForwardWindow] = []
    s = inf_start
    while s <= inf_end:
        e = min(s + cadence_days - 1, inf_end)
        train_end = s - 1 - effective_purge
        if train_end < fit_start:
            raise ValueError(
                f"empty purged training window: train_end={train_end} < fit_start={fit_start}"
            )
        if fit_mode == "expanding":
            train_start = fit_start
        else:
            assert rolling_window_days is not None
            train_start = max(fit_start, max(0, train_end + 1 - rolling_window_days))
        assert train_end + effective_purge < s
        windows.append(
            WalkForwardWindow(
                train_start=train_start,
                train_end=train_end,
                inf_start=s,
                inf_end=e,
            )
        )
        s += cadence_days
    return windows


def project_bounded_simplex(w: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Exact Euclidean projection onto `{v : sum(v) = 1, lo <= v_j <= hi}` via breakpoint search."""
    wv = np.asarray(w, dtype=np.float64)
    p = wv.size
    hi_eff = max(min(hi, 1.0 - (p - 1) * lo), lo)
    if p * lo >= 1.0 - 1e-12:
        return np.full(p, lo, dtype=np.float64)
    if p * hi_eff <= 1.0 + 1e-12:
        return np.full(p, hi_eff, dtype=np.float64)

    # Piecewise-linear breakpoints where clip(w_j - tau, lo, hi_eff) changes slope.
    bps = np.sort(np.concatenate([wv - hi_eff, wv - lo]))
    sums = np.array([float(np.sum(np.clip(wv - tau, lo, hi_eff))) for tau in bps])
    # sums is monotonically non-increasing from p * hi_eff (>= 1) to p * lo (<= 1).
    idx = int(np.searchsorted(-sums, -1.0, side="left"))
    if idx == 0:
        tau_star = float(bps[0])
    elif idx >= bps.size:
        tau_star = float(bps[-1])
    else:
        t0, t1 = float(bps[idx - 1]), float(bps[idx])
        s0, s1 = float(sums[idx - 1]), float(sums[idx])
        if abs(s0 - s1) <= 1e-15:
            tau_star = 0.5 * (t0 + t1)
        else:
            tau_star = t0 + (1.0 - s0) * (t1 - t0) / (s1 - s0)
    return np.clip(wv - tau_star, lo, hi_eff)


def solve_ols_or_ridge_raw(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    *,
    alpha: float = 0.0,
    fit_intercept: bool = False,
) -> tuple[np.ndarray, float]:
    """Solve `min ||y - X w - b||_2^2 + alpha ||w||_2^2` directly from raw `(X, y)` matrices."""
    x = np.asarray(x_mat, dtype=np.float64)
    y = np.asarray(y_vec, dtype=np.float64)
    n, p = x.shape
    if n == 0 or p == 0:
        return np.zeros(p, dtype=np.float64), 0.0

    if fit_intercept:
        mx = np.mean(x, axis=0)
        my = float(np.mean(y))
        xc = x - mx
        yc = y - my
    else:
        mx = np.zeros(p, dtype=np.float64)
        my = 0.0
        xc = x
        yc = y

    if alpha > 0.0:
        a = xc.T @ xc + alpha * np.eye(p, dtype=np.float64)
        rhs = xc.T @ yc
        try:
            w = np.linalg.solve(a, rhs)
        except np.linalg.LinAlgError:
            w, *_ = np.linalg.lstsq(a, rhs, rcond=1e-12)
    else:
        w, *_ = np.linalg.lstsq(xc, yc, rcond=1e-12)

    w = np.where(np.isfinite(w), w, 0.0)
    intercept = float(my - float(np.dot(mx, w))) if fit_intercept else 0.0
    return w, intercept


def solve_cd_raw(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    *,
    l1: float,
    l2: float,
    fit_intercept: bool = False,
    positive: bool = False,
    tol: float = 1e-10,
    max_iter: int = 10000,
) -> tuple[np.ndarray, float]:
    """Independent sample-space cyclic coordinate descent directly on raw `(X, y)` arrays.

    Minimizes `(1 / (2n)) ||y - X w - b||_2^2 + l1 ||w||_1 + (1/2) l2 ||w||_2^2`.
    """
    x = np.asarray(x_mat, dtype=np.float64)
    y = np.asarray(y_vec, dtype=np.float64)
    n, p = x.shape
    if n == 0 or p == 0:
        return np.zeros(p, dtype=np.float64), 0.0

    if fit_intercept:
        mx = np.mean(x, axis=0)
        my = float(np.mean(y))
        xc = x - mx
        yc = y - my
    else:
        mx = np.zeros(p, dtype=np.float64)
        my = 0.0
        xc = x
        yc = y

    w = np.zeros(p, dtype=np.float64)
    resid = yc.copy()
    col_sq = np.sum(xc * xc, axis=0) / float(n)
    inv_n = 1.0 / float(n)

    for _ in range(max_iter):
        max_delta = 0.0
        for j in range(p):
            denom = float(col_sq[j]) + l2
            old_w = float(w[j])
            if denom <= 1e-18:
                if old_w != 0.0:
                    resid += old_w * xc[:, j]
                    w[j] = 0.0
                continue
            xj = xc[:, j]
            z = float(np.dot(xj, resid)) * inv_n + float(col_sq[j]) * old_w
            if positive:
                numer = max(z - l1, 0.0)
            else:
                numer = np.sign(z) * max(abs(z) - l1, 0.0)
            new_w = float(numer / denom)
            delta = new_w - old_w
            if delta != 0.0:
                w[j] = new_w
                resid -= delta * xj
                max_delta = max(max_delta, abs(delta))
        scale = max(float(np.max(np.abs(w))), 1.0)
        if max_delta <= tol * scale:
            break

    intercept = float(my - float(np.dot(mx, w))) if fit_intercept else 0.0
    return w, intercept


def _postprocess_weights(
    w: np.ndarray,
    intercept: float,
    *,
    positive: bool,
    l1_normalize: bool,
    min_feature_weight: float | None,
    max_feature_weight: float | None,
) -> tuple[np.ndarray, float]:
    out = np.asarray(w, dtype=np.float64).copy()
    b = float(intercept)
    p = out.size
    has_bounds = min_feature_weight is not None or max_feature_weight is not None
    lo = float(min_feature_weight) if min_feature_weight is not None else -np.inf
    if positive:
        lo = max(lo, 0.0)
    hi = float(max_feature_weight) if max_feature_weight is not None else np.inf

    if l1_normalize and has_bounds:
        if positive or (min_feature_weight is not None and min_feature_weight >= 0.0):
            l1 = float(np.sum(np.abs(out)))
            if l1 > 1e-12:
                out /= l1
                b /= l1
            else:
                out.fill(1.0 / p)
                b = 0.0
            eff_lo = max(0.0, lo) if np.isfinite(lo) else 0.0
            eff_hi = min(1.0, hi) if np.isfinite(hi) else 1.0
            out = project_bounded_simplex(out, eff_lo, eff_hi)
        else:
            signs = np.where(out < 0.0, -1.0, 1.0)
            l1 = float(np.sum(np.abs(out)))
            if l1 > 1e-12:
                mags = np.abs(out) / l1
                b /= l1
            else:
                mags = np.full(p, 1.0 / p, dtype=np.float64)
                b = 0.0
            eff_hi = min(1.0, hi) if np.isfinite(hi) else 1.0
            out = signs * project_bounded_simplex(mags, 0.0, eff_hi)
        return out, b

    if l1_normalize:
        l1 = float(np.sum(np.abs(out)))
        if l1 > 1e-12:
            out /= l1
            b /= l1
        return out, b

    if has_bounds:
        out = np.clip(out, lo, hi)
    return out, b


@dataclass(frozen=True)
class WalkForwardLinearWindowFit:
    window: WalkForwardWindow
    training_samples: int
    weights: np.ndarray
    intercept: float


@dataclass(frozen=True)
class WalkForwardLinearOracleResult:
    values: np.ndarray
    windows: list[WalkForwardLinearWindowFit]


def walk_forward_linear_oracle(
    features: Sequence[np.ndarray],
    labels: np.ndarray,
    *,
    fit_start: int,
    inf_start: int,
    inf_end: int,
    cadence_days: int = 20,
    fit_mode: str = "expanding",
    rolling_window_days: int | None = None,
    effective_purge: int = 0,
    model: str = "ridge",
    alpha: float | None = None,
    l1_ratio: float = 0.5,
    positive: bool = False,
    fit_intercept: bool = False,
    l1_normalize: bool = False,
    feature_transform: str = "cs_rank",
    impute: str = "zero",
    post_zscore: bool = False,
    fixed_weights: Sequence[float] | None = None,
    min_feature_weight: float | None = None,
    max_feature_weight: float | None = None,
    active_mask: np.ndarray | None = None,
) -> WalkForwardLinearOracleResult:
    """Independent purged walk-forward linear regression directly from raw `(X, y)` slices."""
    x_tensor, eligible = prepare_feature_tensor(
        features,
        transform=feature_transform,
        impute=impute,
        active_mask=active_mask,
    )
    y_mat = np.asarray(labels, dtype=np.float64)
    t_len, n_assets, p = x_tensor.shape
    schedule = build_walkforward_schedule(
        fit_start,
        inf_start,
        inf_end,
        cadence_days=cadence_days,
        fit_mode=fit_mode,
        rolling_window_days=rolling_window_days,
        effective_purge=effective_purge,
    )

    out = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    win_fits: list[WalkForwardLinearWindowFit] = []

    for win in schedule:
        if model == "equal_weight" or fixed_weights is not None:
            raw_w = (
                np.asarray(fixed_weights, dtype=np.float64)
                if fixed_weights is not None
                else np.full(p, 1.0 / p, dtype=np.float64)
            )
            w, intercept = _postprocess_weights(
                raw_w,
                0.0,
                positive=positive,
                l1_normalize=l1_normalize,
                min_feature_weight=min_feature_weight,
                max_feature_weight=max_feature_weight,
            )
            n_obs = 0
        else:
            sl_x = x_tensor[win.train_start : win.train_end + 1]
            sl_y = y_mat[win.train_start : win.train_end + 1]
            sl_elig = eligible[win.train_start : win.train_end + 1]
            ok = sl_elig & np.isfinite(sl_y) & np.all(np.isfinite(sl_x), axis=-1)
            x_tr = sl_x[ok]
            y_tr = sl_y[ok]
            n_obs = int(y_tr.size)
            if n_obs == 0:
                w = np.zeros(p, dtype=np.float64)
                intercept = 0.0
            elif model == "ols":
                if positive:
                    w, intercept = solve_cd_raw(
                        x_tr, y_tr, l1=0.0, l2=0.0, fit_intercept=fit_intercept, positive=True
                    )
                else:
                    w, intercept = solve_ols_or_ridge_raw(
                        x_tr, y_tr, alpha=0.0, fit_intercept=fit_intercept
                    )
            elif model == "ridge":
                eff_alpha = 1.0 if alpha is None else float(alpha)
                if positive:
                    w, intercept = solve_cd_raw(
                        x_tr,
                        y_tr,
                        l1=0.0,
                        l2=eff_alpha / float(n_obs),
                        fit_intercept=fit_intercept,
                        positive=True,
                    )
                else:
                    w, intercept = solve_ols_or_ridge_raw(
                        x_tr, y_tr, alpha=eff_alpha, fit_intercept=fit_intercept
                    )
            elif model == "lasso":
                eff_alpha = 0.01 if alpha is None else float(alpha)
                w, intercept = solve_cd_raw(
                    x_tr,
                    y_tr,
                    l1=eff_alpha,
                    l2=0.0,
                    fit_intercept=fit_intercept,
                    positive=positive,
                )
            elif model == "elastic_net":
                eff_alpha = 0.01 if alpha is None else float(alpha)
                w, intercept = solve_cd_raw(
                    x_tr,
                    y_tr,
                    l1=eff_alpha * l1_ratio,
                    l2=eff_alpha * (1.0 - l1_ratio),
                    fit_intercept=fit_intercept,
                    positive=positive,
                )
            else:
                raise ValueError(f"unsupported linear model: {model!r}")

            w, intercept = _postprocess_weights(
                w,
                intercept,
                positive=positive,
                l1_normalize=l1_normalize,
                min_feature_weight=min_feature_weight,
                max_feature_weight=max_feature_weight,
            )

        for d in range(win.inf_start, win.inf_end + 1):
            for a in range(n_assets):
                if not eligible[d, a]:
                    continue
                row = x_tensor[d, a]
                pred = float(intercept + float(np.dot(row, w)))
                if np.isfinite(pred):
                    out[d, a] = pred

        win_fits.append(
            WalkForwardLinearWindowFit(
                window=win,
                training_samples=n_obs,
                weights=w,
                intercept=intercept,
            )
        )

    if post_zscore:
        for d in range(t_len):
            out[d] = transform_cs_row(out[d], "cs_zscore")

    return WalkForwardLinearOracleResult(values=out, windows=win_fits)


# ---------------------------------------------------------------------------
# 3. Strictly Causal Online Experts (`FixedShare` & `DiscountedMwu`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OnlineExpertOracleResult:
    scores: np.ndarray
    weights: np.ndarray
    n_eff: np.ndarray
    n_updates: int
    weight_turnover: float


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - float(np.max(logits))
    exps = np.exp(shifted)
    total = float(np.sum(exps))
    if not np.isfinite(total) or total <= 0.0:
        return np.full(logits.size, 1.0 / logits.size, dtype=np.float64)
    return exps / total


def score_online_row_oracle(
    expert_rows: Sequence[np.ndarray],
    weights: np.ndarray,
    *,
    mask_row: np.ndarray | None = None,
    post_zscore: bool = False,
) -> np.ndarray:
    """Score a single cross-section using causal weights renormalized over finite experts."""
    k = len(expert_rows)
    n_assets = expert_rows[0].size
    out = np.full(n_assets, np.nan, dtype=np.float64)
    for a in range(n_assets):
        if mask_row is not None and not bool(mask_row[a]):
            continue
        num = 0.0
        den = 0.0
        for e in range(k):
            v = float(expert_rows[e][a])
            if np.isfinite(v):
                we = float(weights[e])
                num += we * v
                den += we
        if den > 0.0:
            out[a] = num / den
    if post_zscore:
        out = transform_cs_row(out, "cs_zscore")
    return out


def run_online_expert_oracle(
    experts: Sequence[np.ndarray],
    labels: np.ndarray,
    *,
    start_idx: int,
    end_idx: int | None = None,
    score_start: int | None = None,
    method: str = "fixed_share",
    eta: float = 1.0,
    alpha_share: float = 0.05,
    discount: float = 0.98,
    purge_gap: int = 1,
    min_obs: int = 5,
    mask: np.ndarray | None = None,
    feature_transform: str = "none",
    post_zscore: bool = False,
) -> OnlineExpertOracleResult:
    """Strictly causal online expert oracle enforcing `s + purge_gap <= t`."""
    if purge_gap < 1:
        raise ValueError("purge_gap must be >= 1")
    k = len(experts)
    if k == 0:
        raise ValueError("experts must be non-empty")
    y_mat = np.asarray(labels, dtype=np.float64)
    t_len, n_assets = y_mat.shape
    t_end = t_len - 1 if end_idx is None else min(end_idx, t_len - 1)

    planes: list[np.ndarray] = []
    for raw in experts:
        arr = np.asarray(raw, dtype=np.float64).copy()
        if feature_transform != "none":
            for t in range(t_len):
                m_row = None if mask is None else mask[t]
                arr[t] = transform_and_impute_cs_row(
                    arr[t],
                    transform=feature_transform,
                    impute="drop",
                    active_mask=m_row,
                )
        planes.append(arr)

    w = np.full(k, 1.0 / k, dtype=np.float64)
    cum_loss = np.zeros(k, dtype=np.float64)

    weights_out = np.full((t_len, k), np.nan, dtype=np.float64)
    n_eff_out = np.full(t_len, np.nan, dtype=np.float64)
    scores_out = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    n_updates = 0
    next_s = start_idx

    for t in range(start_idx, t_end + 1):
        while next_s + purge_gap <= t:
            y_row = y_mat[next_s]
            m_row = np.ones(n_assets, dtype=bool) if mask is None else np.asarray(mask[next_s], bool)
            valid_y = m_row & np.isfinite(y_row)
            if int(np.sum(valid_y)) >= min_obs and float(np.ptp(y_row[valid_y])) > 0.0:
                losses = np.full(k, 0.5, dtype=np.float64)
                any_valid = False
                for e_idx in range(k):
                    e_row = planes[e_idx][next_s]
                    ok = valid_y & np.isfinite(e_row)
                    if int(np.sum(ok)) < min_obs:
                        continue
                    ic = spearman_rank_ic(e_row[ok], y_row[ok])
                    if ic is not None and np.isfinite(ic):
                        any_valid = True
                        losses[e_idx] = float(np.clip(0.5 * (1.0 - ic), 0.0, 1.0))
                if any_valid:
                    if method == "fixed_share":
                        logits = np.log(np.maximum(w, 1e-300)) - eta * losses
                        v = _softmax(logits)
                        w = (1.0 - alpha_share) * v + alpha_share / k
                    elif method == "discounted_mwu":
                        cum_loss = discount * cum_loss + losses
                        w = _softmax(-eta * cum_loss)
                    else:
                        raise ValueError(f"unsupported online expert method: {method!r}")
                    n_updates += 1
            next_s += 1

        weights_out[t] = w
        w2 = float(np.dot(w, w))
        n_eff_out[t] = (1.0 / w2) if w2 > 0.0 else 0.0
        m_row = None if mask is None else np.asarray(mask[t], bool)
        scores_out[t] = score_online_row_oracle(
            [p[t] for p in planes],
            w,
            mask_row=m_row,
            post_zscore=post_zscore,
        )

    # One-way daily weight turnover over [eff_score_start + 1, t_end]
    eff_score_start = start_idx if score_start is None else score_start
    turnovers: list[float] = []
    for t in range(eff_score_start + 1, t_end + 1):
        if np.all(np.isfinite(weights_out[t - 1])) and np.all(np.isfinite(weights_out[t])):
            turnovers.append(0.5 * float(np.sum(np.abs(weights_out[t] - weights_out[t - 1]))))
    weight_turnover = float(np.mean(turnovers)) if turnovers else 0.0

    return OnlineExpertOracleResult(
        scores=scores_out,
        weights=weights_out,
        n_eff=n_eff_out,
        n_updates=n_updates,
        weight_turnover=weight_turnover,
    )
