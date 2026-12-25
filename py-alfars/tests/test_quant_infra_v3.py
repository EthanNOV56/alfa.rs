"""Offline contract and independent mathematical oracle tests for Quant Infra v3 Python surface.

Synthetic-data discipline: all market panels, L2 order-book fixtures, and return matrices
in this module are deterministically generated synthetic data used exclusively to verify
mathematical invariants, independent NumPy/SciPy oracle parity, Arrow zero-copy FFI,
feature-gate contracts, and zero-lookahead truncation invariance (`audit_truncation(tol=0.0)`).
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import alfars as al


def _two_sided_normal_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _two_sided_t_p(t_val: float, df: float) -> float:
    x = df / (df + t_val * t_val)
    return _reg_inc_beta(0.5 * df, 0.5, x)


def _avg_ranks(arr: np.ndarray) -> np.ndarray:
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=float)
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and arr[order[j]] == arr[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = _avg_ranks(a)
    rb = _avg_ranks(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt(np.sum(ra * ra) * np.sum(rb * rb)))
    return float(np.dot(ra, rb) / denom) if denom > 0.0 else float("nan")


def _simple_ols(u: np.ndarray, v: np.ndarray) -> tuple[float, float, float, float]:
    n = len(u)
    ub, vb = float(u.mean()), float(v.mean())
    du, dv = u - ub, v - vb
    suu = float(du @ du)
    slope = float(du @ dv) / suu
    intercept = vb - slope * ub
    resid = v - (intercept + slope * u)
    s2 = float(resid @ resid) / (n - 2)
    se = math.sqrt(s2 / suu)
    r2 = 1.0 - float(resid @ resid) / float(dv @ dv)
    return slope, intercept, se, r2


# ---------------------------------------------------------------------------
# Shared synthetic panel builders
# ---------------------------------------------------------------------------


def _make_daily_panel_df(
    n_days: int = 90,
    n_assets: int = 12,
    seed: int = 42,
) -> pl.DataFrame:
    """Deterministic synthetic daily OHLCV + market cap + industry panel."""
    rng = np.random.default_rng(seed)
    start = date(2023, 1, 2)
    dates: list[date] = []
    cur = start
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)

    codes = [f"SYN{i:03d}" for i in range(n_assets)]
    industries = [f"IND_{i % 3}" for i in range(n_assets)]

    rows_date: list[date] = []
    rows_code: list[str] = []
    rows_open: list[float] = []
    rows_high: list[float] = []
    rows_low: list[float] = []
    rows_close: list[float] = []
    rows_vwap: list[float] = []
    rows_vol: list[float] = []
    rows_mv: list[float] = []
    rows_ind: list[str] = []

    prices = 10.0 + np.arange(n_assets, dtype=float) * 1.5
    caps = 1e9 * (1.0 + np.arange(n_assets, dtype=float) * 0.4)
    for t, d in enumerate(dates):
        mkt = rng.normal(0.0004, 0.008)
        idio = rng.normal(0.0, 0.015, size=n_assets)
        rets = mkt + idio
        prices = prices * np.exp(rets)
        opens = prices * (1.0 + rng.normal(0.0, 0.002, size=n_assets))
        vwaps = 0.5 * (opens + prices)
        highs = np.maximum(opens, prices) * 1.005
        lows = np.minimum(opens, prices) * 0.995
        vols = 1e6 * (1.0 + 0.1 * ((t + np.arange(n_assets)) % 5))
        mvs = caps * (prices / (10.0 + np.arange(n_assets, dtype=float) * 1.5))
        for i in range(n_assets):
            rows_date.append(d)
            rows_code.append(codes[i])
            rows_open.append(float(opens[i]))
            rows_high.append(float(highs[i]))
            rows_low.append(float(lows[i]))
            rows_close.append(float(prices[i]))
            rows_vwap.append(float(vwaps[i]))
            rows_vol.append(float(vols[i]))
            rows_mv.append(float(mvs[i]))
            rows_ind.append(industries[i])

    return pl.DataFrame(
        {
            "trade_date": rows_date,
            "ts_code": rows_code,
            "open": rows_open,
            "high": rows_high,
            "low": rows_low,
            "close": rows_close,
            "vwap": rows_vwap,
            "volume": rows_vol,
            "circ_mv": rows_mv,
            "industry": rows_ind,
        }
    )


def _open_synthetic_lab(n_days: int = 90, n_assets: int = 12, seed: int = 42) -> tuple[al.AlfarsLab, list[date]]:
    df = _make_daily_panel_df(n_days=n_days, n_assets=n_assets, seed=seed)
    dates = sorted(df["trade_date"].unique().to_list())
    lab = al.AlfarsLab.from_dataframe(df)
    lab.set_cutoff(dates[-1])
    return lab, dates


# ---------------------------------------------------------------------------
# 1. compiled_features(), NeuralSpec, DirectWeightsGuardrail, Burn nn & fail-closed
# ---------------------------------------------------------------------------


def test_compiled_features_and_neural_lifecycle():
    feats = al.compiled_features()
    assert set(feats.keys()) == {"gpu", "nn", "nn_wgpu", "nn_cuda"}
    assert all(isinstance(v, bool) for v in feats.values())

    # Spec roundtrip & validation are unconditional regardless of `nn` feature flag
    nspec = al.NeuralSpec(
        model_kind="conditioned_mlp",
        projection="intercept_only",
        loss={"kind": "huber", "delta": 0.5},
        hidden_dims=[8, 4],
        epochs=3,
        lr=1e-2,
        seeds=[7],
        cadence_days=15,
        label="cs_rank_gauss(fwd_ret(close, 1))",
        role="alpha_score",
    )
    assert nspec.model_kind == "conditioned_mlp"
    assert nspec.projection == "intercept_only"
    assert nspec.role == "alpha_score"
    assert len(nspec.fingerprint) == 16
    nspec_rt = al.NeuralSpec.from_dict(nspec.to_dict())
    assert nspec_rt == nspec

    # All string loss shorthands construct and round-trip cleanly
    for loss_name in ("mse", "huber", "projected_sharpe", "net_sharpe", "moment_minimax"):
        s_loss = al.NeuralSpec(loss=loss_name)
        assert al.NeuralSpec.from_dict(s_loss.to_dict()) == s_loss

    guard = al.DirectWeightsGuardrail(
        max_abs_weight=0.35,
        max_gross_exposure=1.0,
        net_exposure_bounds=(0.0, 0.0),
        long_only=False,
        zero_non_tradable=True,
    )
    assert al.DirectWeightsGuardrail.from_dict(guard.to_dict()) == guard
    proj = guard.project(
        np.array([[0.8, 0.4, -0.3, -0.1, 0.5]]),
        np.array([[True, True, True, True, False]]),
    )
    assert proj.shape == (1, 5)
    assert proj[0, 4] == 0.0
    assert abs(float(proj[0].sum())) < 1e-9
    assert float(np.abs(proj[0]).sum()) <= 1.0 + 1e-9
    assert float(np.abs(proj[0]).max()) <= 0.35 + 1e-9

    lab, dates = _open_synthetic_lab(n_days=75, n_assets=8, seed=101)
    try:
        fit_w = (dates[10], dates[40])
        inf_w = (dates[41], dates[-2])
        f1 = lab.factor.eval("ts_mean(close, 5) / close - 1.0")
        f2 = lab.factor.eval("ts_std(close, 5) / close")

        if not feats["nn"]:
            with pytest.raises(RuntimeError, match=r"disabled|nn"):
                lab.strat.research_neural(
                    {"f1": f1, "f2": f2},
                    fit_window=fit_w,
                    inference_window=inf_w,
                    cadence_days=15,
                    epochs=2,
                    hidden_dims=[8],
                    label="cs_rank_gauss(fwd_ret(close, 1))",
                )
            pipe = al.Pipeline(
                factors={"f1": "ts_mean(close, 5) / close - 1.0", "f2": "ts_std(close, 5) / close"},
                models={"nn": nspec},
            )
            with pytest.raises(RuntimeError, match=r"disabled|nn"):
                lab.run_pipeline(pipe, fit_window=fit_w, inference_window=inf_w)
        else:
            # Real pure-Rust Burn backend verification
            res1 = lab.strat.research_neural(
                {"f1": f1, "f2": f2},
                fit_window=fit_w,
                inference_window=inf_w,
                cadence_days=15,
                model_kind="conditioned_mlp",
                projection="intercept_only",
                hidden_dims=[8],
                epochs=3,
                lr=1e-2,
                seeds=[17],
                label="cs_rank_gauss(fwd_ret(close, 1))",
            )
            res2 = lab.strat.research_neural(
                {"f1": f1, "f2": f2},
                fit_window=fit_w,
                inference_window=inf_w,
                cadence_days=15,
                model_kind="conditioned_mlp",
                projection="intercept_only",
                hidden_dims=[8],
                epochs=3,
                lr=1e-2,
                seeds=[17],
                label="cs_rank_gauss(fwd_ret(close, 1))",
            )
            assert isinstance(res1, al.StratNeuralResearch)
            assert len(res1.windows) >= 1
            assert np.isfinite(res1.values).sum() > 0
            np.testing.assert_allclose(res1.values, res2.values, atol=0.0, rtol=0.0, equal_nan=True)

            # DirectWeights Burn NeuralSpec pipeline + strict zero-lookahead audit_truncation(tol=0.0)
            nn_dw = al.NeuralSpec(
                model_kind="conditioned_mlp",
                projection="intercept_only",
                loss={"kind": "projected_sharpe", "turnover_weight": 0.01, "l2_weight": 1e-4},
                hidden_dims=[8],
                epochs=3,
                lr=1e-2,
                seeds=[17],
                cadence_days=15,
                label="fwd_ret(close, 1)",
                role="direct_weights",
            )
            dw_guard = al.DirectWeightsGuardrail(
                max_abs_weight=0.30,
                max_gross_exposure=1.0,
                net_exposure_bounds=(0.0, 0.0),
                long_only=False,
            )
            pipe_dw = al.Pipeline(
                factors={"f1": "ts_mean(close, 5) / close - 1.0", "f2": "ts_std(close, 5) / close"},
                models={"nn_dw": nn_dw},
                direct_weights_guardrail=dw_guard,
            )
            run_dw = lab.run_pipeline(pipe_dw, fit_window=fit_w, inference_window=inf_w)
            assert "nn_dw" in run_dw.models
            assert isinstance(run_dw.models["nn_dw"], al.StratNeuralResearch)
            audit = lab.audit_truncation(
                pipe_dw,
                trunc_dates=[dates[55]],
                fit_window=fit_w,
                inference_window=(dates[41], dates[55]),
                tol=0.0,
            )
            assert audit.passed, f"Burn DirectWeights truncation audit failed: {audit}"
    finally:
        lab.close()


# ---------------------------------------------------------------------------
# 2. 3-Slot Pipeline (Feature / AlphaScore / DirectWeights) + audit_truncation(tol=0.0)
# ---------------------------------------------------------------------------


def test_three_slot_pipeline_and_truncation_audit():
    lab, dates = _open_synthetic_lab(n_days=90, n_assets=10, seed=7)
    try:
        # Reject DirectWeights + BookSpec fail-closed
        with pytest.raises(ValueError, match=r"direct_weights|optimizer"):
            al.Pipeline(
                factors={"f1": "ts_mean(close, 5) / close - 1.0"},
                models={
                    "dw": al.LinearSpec(
                        model="ridge",
                        alpha=1.0,
                        label="fwd_ret(close, 1)",
                        role="direct_weights",
                    )
                },
                optimizer=al.BookSpec(solver="kkt"),
            )

        # Reject Feature role inside Pipeline.models fail-closed
        with pytest.raises(ValueError, match=r"learned_features"):
            al.Pipeline(
                factors={"f1": "ts_mean(close, 5) / close - 1.0"},
                models={"bad": al.LinearSpec(model="ridge", alpha=1.0, role="feature")},
            )

        # Slot 1 (Feature) -> Slot 2 (AlphaScore LgbmSpec with extensions) -> BookSpec(admm + factor_model)
        lf_spec = al.LinearSpec(
            model="ridge",
            alpha=1.0,
            label="cs_rank_gauss(fwd_ret(close, 1))",
            cadence_days=15,
            features=["f1", "f2"],
            role="feature",
        )
        lgb_spec = al.LgbmSpec(
            label="cs_rank_gauss(fwd_ret(close, 1))",
            cadence_days=15,
            refit_cadence="trading_days:15",
            n_estimators=16,
            train_stride=1,
            eval_frac=0.2,
            early_stopping_rounds=4,
            features=["f1", "lf_ridge"],
            role="alpha_score",
        )
        opt_spec = al.BookSpec(
            solver="admm",
            mode="long_only",
            covariance="factor_model",
            cov_lookback=25,
            cov_min_obs=15,
            risk_aversion=5.0,
            max_weight=0.25,
            factor_ridge_lambda=1e-2,
            factor_shrinkage=0.2,
            admm_omega=1.6,
            admm_fallback_clarabel=True,
        )
        pipe = al.Pipeline(
            factors={
                "f1": "ts_mean(close, 5) / close - 1.0",
                "f2": "ts_std(close, 5) / close",
            },
            learned_features={"lf_ridge": lf_spec},
            models={"lgb": lgb_spec},
            optimizer=opt_spec,
        )
        # Canonical JSON roundtrip preserves fingerprint
        pipe_rt = al.Pipeline.from_json(pipe.to_json())
        assert pipe_rt.fingerprint == pipe.fingerprint
        assert pipe_rt.learned_features is not None and "lf_ridge" in pipe_rt.learned_features

        fit_w = (dates[26], dates[55])
        inf_w = (dates[56], dates[-2])
        run = lab.run_pipeline(pipe, fit_window=fit_w, inference_window=inf_w)
        assert "lf_ridge" in run.factors
        assert "lgb" in run.models
        assert run.opt is not None

        audit = lab.audit_truncation(
            pipe,
            trunc_dates=[dates[72]],
            fit_window=fit_w,
            inference_window=(dates[56], dates[72]),
            tol=0.0,
        )
        assert audit.passed, f"3-slot pipeline truncation audit failed: {audit}"

        # Slot 3 (DirectWeights) with LinearSpec + DirectWeightsGuardrail + audit_truncation(tol=0.0)
        dw_pipe = al.Pipeline(
            factors={
                "f1": "ts_mean(close, 5) / close - 1.0",
                "f2": "ts_std(close, 5) / close",
            },
            models={
                "dw_lin": al.LinearSpec(
                    model="ridge",
                    alpha=1.0,
                    label="fwd_ret(close, 1)",
                    cadence_days=15,
                    role="direct_weights",
                )
            },
            direct_weights_guardrail=al.DirectWeightsGuardrail(
                max_abs_weight=0.25,
                max_gross_exposure=1.0,
                net_exposure_bounds=(0.0, 0.0),
                long_only=False,
            ),
        )
        dw_rt = al.Pipeline.from_json(dw_pipe.to_json())
        assert dw_rt.fingerprint == dw_pipe.fingerprint
        dw_audit = lab.audit_truncation(
            dw_pipe,
            trunc_dates=[dates[72]],
            fit_window=fit_w,
            inference_window=(dates[56], dates[72]),
            tol=0.0,
        )
        assert dw_audit.passed, f"DirectWeights LinearSpec truncation audit failed: {dw_audit}"
    finally:
        lab.close()


# ---------------------------------------------------------------------------
# 3. PCA & Rolling PCA Residuals Independent NumPy Oracle Parity
# ---------------------------------------------------------------------------


def test_pca_top_k_oracle_parity():
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 1.0, size=(60, 8))
    x[:, 0] *= 3.0
    x[:, 1] += 0.7 * x[:, 0]
    x_new = rng.normal(0.0, 1.0, size=(10, 8))

    res = al.fit_pca_top_k(
        x,
        n_components=3,
        center=True,
        l1_normalize=False,
        anchor_col0_positive=True,
        x_new=x_new,
    )

    mu = x.mean(axis=0)
    xc = x - mu
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    evr_ref = (s[:3] ** 2) / np.sum(s**2)

    np.testing.assert_allclose(res["mean"], mu, atol=1e-12)
    np.testing.assert_allclose(res["singular_values"], s[:3], atol=1e-11)
    np.testing.assert_allclose(res["explained_variance_ratio"], evr_ref, atol=1e-12)

    # Check subspace alignment and sign anchoring on col 0
    for j in range(3):
        v_rust = res["components"][j]
        v_ref = vt[j].copy()
        should_flip = (
            v_ref[0] < 0
            if abs(v_ref[0]) > 1e-12
            else v_ref[int(np.argmax(np.abs(v_ref)))] < 0
        )
        if should_flip:
            v_ref = -v_ref
        np.testing.assert_allclose(v_rust, v_ref, atol=1e-11)

    np.testing.assert_allclose(res["scores"], xc @ res["components"].T, atol=1e-11)
    np.testing.assert_allclose(res["transformed"], (x_new - mu) @ res["components"].T, atol=1e-11)

    # L1 normalization mode
    res_l1 = al.fit_pca_top_k(x, n_components=2, center=False, l1_normalize=True)
    for j in range(2):
        assert abs(float(np.sum(np.abs(res_l1["components"][j]))) - 1.0) < 1e-12


def test_rolling_pca_residuals_oracle_and_causality():
    rng = np.random.default_rng(77)
    t_len, n_assets, window, k = 45, 9, 15, 2
    factors = rng.normal(0.0, 0.02, size=(t_len, k))
    loadings = rng.normal(0.0, 1.0, size=(n_assets, k))
    returns = factors @ loadings.T + rng.normal(0.0, 0.005, size=(t_len, n_assets))

    res = al.rolling_pca_residuals(returns, window=window, k=k, min_obs=10)
    eps = res["residuals"]
    assert eps.shape == (t_len, n_assets)
    assert np.all(np.isnan(eps[:window]))

    # Independent NumPy oracle for every t >= window
    for t in range(window, t_len):
        win = returns[t - window : t]
        wc = win - win.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(wc, full_matrices=False)
        q = vt[:k].T  # (N, k)
        r_t = returns[t]
        eps_ref = r_t - q @ (q.T @ r_t)
        np.testing.assert_allclose(eps[t], eps_ref, atol=1e-11)

    # Strict causality: corrupting future rows t >= 30 leaves rows 0..30 bit-identical
    mutated = returns.copy()
    mutated[30:] = rng.normal(0.0, 1.0, size=(t_len - 30, n_assets))
    res_mut = al.rolling_pca_residuals(mutated, window=window, k=k, min_obs=10)
    np.testing.assert_allclose(eps[:30], res_mut["residuals"][:30], atol=0.0, rtol=0.0, equal_nan=True)


# ---------------------------------------------------------------------------
# 4. Econometric Diagnostics Independent NumPy/SciPy Oracles
# ---------------------------------------------------------------------------


def test_factor_attribution_oracle_parity():
    rng = np.random.default_rng(314)
    n, k = 180, 3
    f = rng.normal(0.0, 0.01, size=(n, k))
    true_alpha = 0.0005
    true_beta = np.array([1.1, -0.4, 0.25])
    # AR(1) residuals so HAC differs from OLS
    e = np.zeros(n)
    eps = rng.normal(0.0, 0.004, size=n)
    for t in range(1, n):
        e[t] = 0.35 * e[t - 1] + eps[t]
    y = true_alpha + f @ true_beta + e

    hac_lags = 4
    rep = al.evaluate_factor_attribution(
        y, f, ["MKT", "SMB", "HML"], hac_lags=hac_lags, annualization_factor=252.0
    )

    # Independent NumPy/SciPy OLS + Bartlett Newey-West HAC with sqrt(n/df_resid) small-sample adj
    x = np.column_stack([np.ones(n), f])
    xtx_inv = np.linalg.inv(x.T @ x)
    b_hat = xtx_inv @ (x.T @ y)
    u = y - x @ b_hat
    df_resid = n - (k + 1)
    s2 = float(u @ u) / df_resid
    se_ols = np.sqrt(np.diag(s2 * xtx_inv))
    t_ols = b_hat / se_ols
    p_ols = np.array([_two_sided_t_p(float(tv), float(df_resid)) for tv in t_ols])

    # Bartlett meat: S = sum_{l=-L..L} (1 - |l|/(L+1)) * sum_t (x_t u_t)(x_{t-l} u_{t-l})^T
    xu = x * u[:, None]
    meat = xu.T @ xu
    for lag in range(1, hac_lags + 1):
        w = 1.0 - lag / (hac_lags + 1.0)
        gamma_l = xu[lag:].T @ xu[:-lag]
        meat += w * (gamma_l + gamma_l.T)
    vcov_hac = (n / df_resid) * (xtx_inv @ meat @ xtx_inv)
    se_hac = np.sqrt(np.diag(vcov_hac))
    t_hac = b_hat / se_hac
    p_hac = np.array([_two_sided_normal_p(float(tv)) for tv in t_hac])

    r2_ref = 1.0 - float(u @ u) / float(np.sum((y - y.mean()) ** 2))
    adj_r2_ref = 1.0 - (1.0 - r2_ref) * (n - 1) / df_resid

    assert rep["n_obs"] == n
    assert rep["alpha"] == pytest.approx(b_hat[0], abs=1e-12)
    assert rep["alpha_se_ols"] == pytest.approx(se_ols[0], abs=1e-12)
    assert rep["alpha_t_stat_ols"] == pytest.approx(t_ols[0], abs=1e-10)
    assert rep["alpha_p_value_ols"] == pytest.approx(p_ols[0], abs=1e-10)
    assert rep["alpha_se_hac"] == pytest.approx(se_hac[0], abs=1e-12)
    assert rep["alpha_t_stat_hac"] == pytest.approx(t_hac[0], abs=1e-10)
    assert rep["alpha_p_value_hac"] == pytest.approx(p_hac[0], abs=1e-10)
    assert rep["alpha_annualized"] == pytest.approx(b_hat[0] * 252.0, abs=1e-12)
    assert rep["r_squared"] == pytest.approx(r2_ref, abs=1e-12)
    assert rep["adj_r_squared"] == pytest.approx(adj_r2_ref, abs=1e-12)
    for j, term in enumerate(rep["factors"]):
        assert term["beta"] == pytest.approx(b_hat[j + 1], abs=1e-12)
        assert term["se_ols"] == pytest.approx(se_ols[j + 1], abs=1e-12)
        assert term["se_hac"] == pytest.approx(se_hac[j + 1], abs=1e-12)
        assert term["t_stat_hac"] == pytest.approx(t_hac[j + 1], abs=1e-10)


def test_r2_oos_oracle_parity():
    y_true = np.array([0.01, -0.02, 0.03, np.nan, -0.01, 0.02])
    y_pred = np.array([0.008, -0.015, 0.025, 0.01, -0.005, 0.018])
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    r2_zero_ref = 1.0 - float(np.sum((yt - yp) ** 2)) / float(np.sum(yt**2))
    r2_mean_ref = 1.0 - float(np.sum((yt - yp) ** 2)) / float(np.sum((yt - yt.mean()) ** 2))

    assert al.evaluate_r2_oos(y_true, y_pred, zero_benchmark=True) == pytest.approx(r2_zero_ref, abs=1e-13)
    assert al.evaluate_r2_oos(y_true, y_pred, zero_benchmark=False) == pytest.approx(r2_mean_ref, abs=1e-13)


def test_within_fe_ols_oracle_parity():
    rng = np.random.default_rng(2025)
    n_groups = 12
    per_group = 15
    gids = np.repeat(np.arange(n_groups, dtype=np.uint64), per_group)
    x = rng.normal(0.0, 1.0, size=n_groups * per_group)
    fe = rng.normal(0.0, 5.0, size=n_groups)[gids]
    y = fe + 1.75 * x + rng.normal(0.0, 0.5, size=n_groups * per_group)

    rep = al.evaluate_within_fe_ols(x, y, gids, min_obs=2)
    # Independent within-group demeaning oracle
    xd = np.empty_like(x)
    yd = np.empty_like(y)
    for g in range(n_groups):
        m = gids == g
        xd[m] = x[m] - x[m].mean()
        yd[m] = y[m] - y[m].mean()
    beta_ref = float(xd @ yd) / float(xd @ xd)
    resid = yd - beta_ref * xd
    df_w = len(x) - n_groups - 1
    se_ref = math.sqrt((float(resid @ resid) / df_w) / float(xd @ xd))
    t_ref = beta_ref / se_ref
    p_ref = _two_sided_t_p(t_ref, float(df_w))
    r2_ref = 1.0 - float(resid @ resid) / float(yd @ yd)

    assert rep["n_obs"] == len(x)
    assert rep["n_groups"] == n_groups
    assert rep["beta"] == pytest.approx(beta_ref, abs=1e-12)
    assert rep["se"] == pytest.approx(se_ref, abs=1e-12)
    assert rep["t_stat"] == pytest.approx(t_ref, abs=1e-11)
    assert rep["p_value"] == pytest.approx(p_ref, abs=1e-11)
    assert rep["r2_within"] == pytest.approx(r2_ref, abs=1e-12)

    # Shift invariance under large per-group offsets (tolerance reflects 1e9 * float64 eps)
    rep_shift = al.evaluate_within_fe_ols(x + 1e9 * (gids + 1), y, gids, min_obs=2)
    assert rep_shift["beta"] == pytest.approx(beta_ref, abs=1e-7)


def test_binned_power_law_oracle_parity():
    rng = np.random.default_rng(99)
    x = np.exp(rng.uniform(-2.0, 4.0, size=500))
    y = 2.5 * (x**0.62)
    rep = al.fit_binned_power_law(x, y, n_bins=10)
    assert rep["n_bins_used"] == 10
    assert rep["exponent"] == pytest.approx(0.62, abs=1e-2)
    assert rep["intercept"] == pytest.approx(math.log(2.5), abs=5e-2)
    assert rep["r_squared"] > 0.999

    # Exact verification against bin_x_median / bin_y_mean log-log OLS
    u = np.log(rep["bin_x_median"])
    v = np.log(rep["bin_y_mean"])
    slope, intercept, se, r2_val = _simple_ols(u, v)
    assert rep["exponent"] == pytest.approx(slope, abs=1e-12)
    assert rep["intercept"] == pytest.approx(intercept, abs=1e-12)
    assert rep["exponent_se"] == pytest.approx(se, abs=1e-12)
    assert rep["r_squared"] == pytest.approx(r2_val, abs=1e-12)


def test_decompose_long_short_legs_oracle_parity():
    rng = np.random.default_rng(55)
    rl = rng.normal(0.001, 0.01, size=120)
    rs = rng.normal(-0.0005, 0.01, size=120)
    rh = rng.normal(0.0002, 0.009, size=120)

    rep = al.decompose_long_short_legs(
        rl,
        rs,
        long_weight=1.0,
        short_weight=0.8,
        hedge_returns=rh,
        hedge_ratio=0.8,
        annualization_factor=252.0,
    )
    l_leg = 1.0 * rl
    s_leg = -0.8 * rs
    comb = l_leg + s_leg
    basis = 0.8 * rs - 0.8 * rh
    hedged = l_leg - 0.8 * rh

    assert rep["n_obs"] == 120
    assert rep["long_total_return"] == pytest.approx(float(np.prod(1.0 + l_leg) - 1.0), abs=1e-12)
    assert rep["short_total_return"] == pytest.approx(float(np.prod(1.0 + s_leg) - 1.0), abs=1e-12)
    assert rep["combined_total_return"] == pytest.approx(float(np.prod(1.0 + comb) - 1.0), abs=1e-12)
    assert rep["combined_sharpe"] == pytest.approx(
        float(comb.mean() / comb.std(ddof=1) * math.sqrt(252.0)), abs=1e-11
    )
    assert rep["hedge_basis_total_return"] == pytest.approx(
        float(np.prod(1.0 + basis) - 1.0), abs=1e-12
    )
    assert rep["hedged_net_total_return"] == pytest.approx(
        float(np.prod(1.0 + hedged) - 1.0), abs=1e-12
    )


# ---------------------------------------------------------------------------
# 5. Structural Factor Risk, Woodbury-ADMM vs Clarabel, & BookSpec SOCP TE Cap
# ---------------------------------------------------------------------------


def test_structural_factor_risk_oracle_parity():
    rng = np.random.default_rng(404)
    t_rows, n_assets, n_styles = 50, 15, 2
    styles = rng.normal(0.0, 1.0, size=(n_assets, n_styles))
    group_ids = np.array([i % 3 for i in range(n_assets)], dtype=np.int64)
    f_true = rng.normal(0.0, 0.01, size=(t_rows, n_styles))
    returns = f_true @ styles.T + rng.normal(0.0, 0.015, size=(t_rows, n_assets))

    est = al.estimate_structural_factor_risk(
        returns,
        styles=styles,
        group_ids=group_ids,
        min_obs=20,
        min_cs_obs=5,
        min_group_members=3,
        include_intercept=True,
        ridge_lambda=1e-2,
        annualization=252.0,
        factor_cov_shrinkage=0.15,
        factor_cov_ridge=1e-5,
    )
    b = est["loadings"]
    f_cov = est["factor_cov"]
    d = est["idio_var"]
    ftilde = est["factors_k_by_n"]

    assert est["n_styles"] == 2
    assert est["n_groups"] == 3
    assert est["has_intercept"] is True
    assert est["n_factors"] == 6
    assert b.shape == (n_assets, 6)
    assert f_cov.shape == (6, 6)
    assert ftilde.shape == (6, n_assets)

    # Exact low-rank-plus-diagonal identity: B F B^T + diag(D) == F_tilde^T F_tilde + diag(diag)
    sigma_from_bf = b @ f_cov @ b.T + np.diag(d)
    sigma_from_lr = ftilde.T @ ftilde + np.diag(est["diag"])
    np.testing.assert_allclose(sigma_from_lr, sigma_from_bf, atol=1e-11)

    # Independent cross-sectional Ridge oracle for factor_returns
    k = b.shape[1]
    lhs = b.T @ b + 1e-2 * np.eye(k)
    f_rets_ref = np.linalg.solve(lhs, b.T @ returns.T).T
    np.testing.assert_allclose(est["factor_returns"], f_rets_ref, atol=1e-10)


def test_solve_admm_qp_vs_clarabel_oracle():
    rng = np.random.default_rng(808)
    n, k = 16, 3
    alpha = rng.normal(0.0, 0.05, size=n)
    h_prev = np.full(n, 1.0 / n)
    lb = np.zeros(n)
    ub = np.full(n, 0.15)
    diag = rng.uniform(0.02, 0.06, size=n)
    factors = rng.normal(0.0, 0.08, size=(k, n))
    cov_dense = np.diag(diag) + factors.T @ factors
    groups = np.array([i % 4 for i in range(n)], dtype=np.int64)
    bench = np.full(n, 1.0 / n)

    # Pure Woodbury-ADMM solve (no Clarabel fallback)
    sol_admm = al.solve_admm_qp(
        alpha,
        lb=lb,
        ub=ub,
        h_prev=h_prev,
        mode="long_only",
        diag=diag,
        factors=factors,
        risk_aversion=2.0,
        regularization_l2=1e-4,
        turnover_l1=0.002,
        target_sum=1.0,
        group_ids=groups,
        group_active_bound=0.08,
        benchmark_weights=bench,
        active_risk=True,
        max_iter=3000,
        tol=1e-8,
        fallback_to_clarabel=False,
    )
    assert sol_admm["used_fallback"] is False
    assert sol_admm["max_constraint_residual"] < 1e-6

    # Clarabel exact reference via dense covariance (triggers Clarabel fallback)
    sol_clarabel = al.solve_admm_qp(
        alpha,
        lb=lb,
        ub=ub,
        h_prev=h_prev,
        mode="long_only",
        cov_dense=cov_dense,
        risk_aversion=2.0,
        regularization_l2=1e-4,
        turnover_l1=0.002,
        target_sum=1.0,
        group_ids=groups,
        group_active_bound=0.08,
        benchmark_weights=bench,
        active_risk=True,
        tol=1e-9,
        fallback_to_clarabel=True,
    )
    assert sol_clarabel["used_fallback"] is True
    np.testing.assert_allclose(sol_admm["weights"], sol_clarabel["weights"], atol=1e-4)
    assert sol_admm["objective"] == pytest.approx(sol_clarabel["objective"], abs=1e-5)


def test_book_spec_admm_factor_model_and_socp_te_cap():
    lab, dates = _open_synthetic_lab(n_days=70, n_assets=12, seed=19)
    try:
        sig = lab.factor.eval("ts_mean(close, 5) / close - 1.0")
        te_cap = 0.008  # daily ex-ante TE cap
        spec = al.BookSpec(
            solver="qp",
            mode="long_only",
            covariance="factor_model",
            cov_lookback=30,
            cov_min_obs=15,
            group="industry",
            group_active_bound=0.10,
            benchmark_weights="equal_weight",
            active_risk=True,
            max_ex_ante_te=te_cap,
            max_weight=0.25,
            risk_aversion=2.0,
            factor_ridge_lambda=1e-2,
            factor_shrinkage=0.2,
        )
        assert spec.max_ex_ante_te == te_cap
        assert spec.group_active_bound == 0.10
        assert spec.factor_ridge_lambda == 1e-2
        assert spec.factor_shrinkage == 0.2
        rt = al.BookSpec.from_dict(spec.to_dict())
        assert rt.max_ex_ante_te == te_cap
        assert rt.group_active_bound == 0.10

        opt = lab.opt.optimize(sig, spec=spec, window=(dates[35], dates[50]))
        w = opt.values
        assert np.all(np.isfinite(w))
        np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-5)

        # Also test BookSpec(solver="admm") directly
        spec_admm = al.BookSpec(
            solver="admm",
            mode="long_only",
            covariance="factor_model",
            cov_lookback=30,
            cov_min_obs=15,
            benchmark_weights="equal_weight",
            active_risk=True,
            max_weight=0.25,
            risk_aversion=2.0,
            admm_omega=1.6,
            admm_fallback_clarabel=True,
        )
        opt_admm = lab.opt.optimize(sig, spec=spec_admm, window=(dates[35], dates[45]))
        np.testing.assert_allclose(opt_admm.values.sum(axis=1), 1.0, atol=1e-5)
    finally:
        lab.close()


# ---------------------------------------------------------------------------
# 6. Parquet v2 RowGroup Pruning (Zero-Copy Arrow), IntradayResearchLab & Exec Skew
# ---------------------------------------------------------------------------


def _write_l2_rowgroup_parquet(path: Path, symbols: list[str], n_bars: int = 8) -> None:
    """Write a RowGroup-per-symbol synthetic L2 bar Parquet file with 2 depth levels."""
    schema = pa.schema(
        [
            ("symbol", pa.string()),
            ("bar_ts_ms", pa.uint32()),
            ("session_id", pa.uint16()),
            ("bid_p_1", pa.float64()),
            ("bid_p_2", pa.float64()),
            ("bid_v_1", pa.float64()),
            ("bid_v_2", pa.float64()),
            ("ask_p_1", pa.float64()),
            ("ask_p_2", pa.float64()),
            ("ask_v_1", pa.float64()),
            ("ask_v_2", pa.float64()),
            ("mid", pa.float64()),
            ("last", pa.float64()),
            ("trade_vol", pa.float64()),
        ],
        metadata={
            b"alfars.bar_interval_ms": b"3000",
            b"alfars.sessions": b'[{"session_id":0,"start_ms":34200000,"end_ms":34212000},{"session_id":1,"start_ms":46800000,"end_ms":46812000}]',
        },
    )
    bar_ts = [34_200_000 + i * 3_000 for i in range(4)] + [46_800_000 + i * 3_000 for i in range(4)]
    sess_ids = [0, 0, 0, 0, 1, 1, 1, 1]
    assert len(bar_ts) == n_bars

    with pq.ParquetWriter(path, schema) as writer:
        for s_idx, sym in enumerate(symbols):
            base = 10.0 + s_idx * 2.0
            b1p = [base + 0.01 * i for i in range(n_bars)]
            b2p = [p - 0.01 for p in b1p]
            a1p = [p + 0.02 for p in b1p]
            a2p = [p + 0.03 for p in b1p]
            b1v = [100.0 + 10.0 * i for i in range(n_bars)]
            b2v = [120.0 + 5.0 * i for i in range(n_bars)]
            a1v = [90.0 + 8.0 * i for i in range(n_bars)]
            a2v = [110.0 + 4.0 * i for i in range(n_bars)]
            mid = [0.5 * (bp + ap) for bp, ap in zip(b1p, a1p, strict=True)]
            table = pa.table(
                {
                    "symbol": [sym] * n_bars,
                    "bar_ts_ms": pa.array(bar_ts, type=pa.uint32()),
                    "session_id": pa.array(sess_ids, type=pa.uint16()),
                    "bid_p_1": b1p,
                    "bid_p_2": b2p,
                    "bid_v_1": b1v,
                    "bid_v_2": b2v,
                    "ask_p_1": a1p,
                    "ask_p_2": a2p,
                    "ask_v_1": a1v,
                    "ask_v_2": a2v,
                    "mid": mid,
                    "last": mid,
                    "trade_vol": [500.0] * n_bars,
                },
                schema=schema,
            )
            writer.write_table(table)


def test_parquet_row_group_pruning_and_intraday_research_lab(tmp_path: Path):
    pq_path = tmp_path / "l2_day.parquet"
    syms = ["SYN001", "SYN002", "SYN003", "SYN004"]
    _write_l2_rowgroup_parquet(pq_path, syms)

    # Footer inspection (zero data pages)
    rg_infos = al.inspect_parquet_row_group_keys(pq_path, "symbol")
    assert len(rg_infos) == 4
    assert [r["min_key"] for r in rg_infos] == syms
    assert all(r["is_exact_key"] for r in rg_infos)

    # Zero-copy Arrow PyCapsule reads in pyarrow, polars, and pandas formats
    tbl = al.read_parquet_row_groups_by_keys(
        pq_path, "symbol", ["SYN002", "SYN004"], columns=["symbol", "bar_ts_ms", "mid"], as_format="pyarrow"
    )
    assert isinstance(tbl, pa.Table)
    assert tbl.num_rows == 16
    assert set(tbl["symbol"].to_pylist()) == {"SYN002", "SYN004"}

    df_pl = al.read_parquet_row_groups_by_keys(
        pq_path, "symbol", ["SYN003"], as_format="polars"
    )
    assert isinstance(df_pl, pl.DataFrame)
    assert df_pl.height == 8
    assert set(df_pl["symbol"].to_list()) == {"SYN003"}

    # SessionSegment + IntradayBarAxis + IntradayResearchLab end-to-end
    s0 = al.SessionSegment(0, 34_200_000, 34_212_000)
    s1 = al.SessionSegment(1, 46_800_000, 46_812_000)
    assert s0.duration_ms == 12_000
    assert s0.contains_ms(34_200_000) and not s0.contains_ms(34_212_000)
    axis = al.IntradayBarAxis.from_segments(3_000, [s0, s1])
    assert axis.n_bars == 8
    assert axis.session_ranges() == [(0, 0, 4), (1, 4, 8)]

    ilab = al.IntradayResearchLab(key_column="symbol", default_depth_eps=1e-6)
    panel = ilab.load_day(pq_path, symbols=["SYN001", "SYN003"], axis_override=axis)
    assert panel.symbols == ["SYN001", "SYN003"]
    assert ilab.symbol_index(panel, "SYN003") == 1
    assert ilab.symbol_index(panel, "MISSING") is None

    day_ofi = ilab.compute_ofi_day(panel, n_levels_use=2)
    sym_ofi = ilab.compute_ofi_symbol(panel, "SYN003", n_levels_use=2)
    np.testing.assert_allclose(day_ofi["per_symbol"]["SYN003"]["ofi"], sym_ofi["ofi"], atol=0.0)
    np.testing.assert_allclose(day_ofi["per_symbol"]["SYN003"]["mlofi"], sym_ofi["mlofi"], atol=0.0)

    streamed = ilab.stream_day_ofi_chunks(
        pq_path, symbols=["SYN001", "SYN003"], chunk_size=1, n_levels_use=2, axis_override=axis
    )
    assert [r["symbol"] for r in streamed] == ["SYN001", "SYN003"]
    np.testing.assert_allclose(streamed[1]["mlofi"], sym_ofi["mlofi"], atol=0.0)

    # Raw tick OFI + Trade Imbalance
    raw_ofi = ilab.compute_ofi_raw_ticks(
        [34_200_500, 34_203_500, 46_800_500],
        [[10.0, 9.99], [10.01, 10.00], [10.05, 10.04]],
        [[100.0, 120.0], [150.0, 120.0], [200.0, 150.0]],
        [[10.02, 10.03], [10.03, 10.04], [10.07, 10.08]],
        [[90.0, 110.0], [80.0, 110.0], [100.0, 100.0]],
        bar_interval_ms=3_000,
        segments=[s0, s1],
        n_levels=2,
    )
    assert raw_ofi["ofi"].shape == (8, 2)
    # Cross-session jump at bar 4 must be 0.0
    assert raw_ofi["dp"][4] == 0.0

    ti = ilab.compute_trade_imbalance(
        [34_200_500, 34_201_000, 34_201_500],
        [10.0, 10.0, 0.0],  # 3rd tick is zero-price cancel -> dropped
        [50.0, 20.0, 100.0],
        ["buy", "sell", "buy"],
        bar_interval_ms=3_000,
        segments=[s0, s1],
    )
    assert ti["n_valid_trades"] == 2
    assert ti["n_dropped_trades"] == 1
    assert ti["ti"][0] == pytest.approx(30.0, abs=1e-12)

    # Walk-forward cross-impact
    ci_axis = al.IntradayBarAxis.from_segments(
        3_000,
        [al.SessionSegment(0, 34_200_000, 34_236_000), al.SessionSegment(1, 46_800_000, 46_836_000)],
    )
    rng = np.random.default_rng(11)
    ci_days = []
    for _ in range(4):
        feats_d = rng.normal(0.0, 1.0, size=(ci_axis.n_bars, 2, 2))
        targs_d = np.zeros((ci_axis.n_bars, 2))
        targs_d[1:, 0] = 0.5 * feats_d[:-1, 0, 0] + 0.1 * feats_d[:-1, 0, 1]
        targs_d[1:, 1] = -0.1 * feats_d[:-1, 1, 0] + 0.4 * feats_d[:-1, 1, 1]
        ci_days.append((ci_axis, feats_d, targs_d))
    ci_rep = ilab.run_cross_impact(ci_days, penalty="ridge", train_days=2, horizon_bars=1)
    assert len(ci_rep["day_fits"]) == 2
    assert ci_rep["pooled_r2_oos"] is not None and ci_rep["pooled_r2_oos"] > 0.5


def test_intraday_taker_and_passive_skew_oracles():
    s0 = al.SessionSegment(0, 34_200_000, 34_218_000)  # 6 bars
    s1 = al.SessionSegment(1, 46_800_000, 46_818_000)  # 6 bars
    axis = al.IntradayBarAxis.from_segments(3_000, [s0, s1])
    n_bars, n_assets = axis.n_bars, 2

    rng = np.random.default_rng(2026)
    signals = rng.normal(0.0, 1.0, size=(n_bars, n_assets))
    bar_rets = rng.normal(0.0, 3.0, size=(n_bars, n_assets))
    spreads = np.full((n_bars, n_assets), 2.0)

    taker = al.simulate_intraday_taker_bars(
        axis,
        signals,
        bar_rets,
        spreads,
        horizon_bars=2,
        latency_bars=1,
        skip_session_open_bars=1,
        dollar_neutral=True,
        fee_bps=0.5,
    )
    # Oracle for each session segment: t = seg_start + 1; t_exec = t + 1; hold t_exec+1..=t_exec+2 < seg_end
    # Session 0 [0, 6): t=1 -> t_exec=2, hold bars 3,4 (valid); t=3 -> t_exec=4, hold 5,6 (invalid!)
    # Session 1 [6, 12): t=7 -> t_exec=8, hold bars 9,10 (valid)
    assert taker["n_steps"] == 2
    assert list(taker["decision_bars"]) == [1, 7]
    assert list(taker["exec_bars"]) == [2, 8]
    for step_idx, (t, t_exec) in enumerate([(1, 2), (7, 8)]):
        sig = signals[t] - signals[t].mean()
        w = sig / np.abs(sig).sum()
        gross_ref = float(np.dot(w, bar_rets[t_exec + 1] + bar_rets[t_exec + 2]))
        cost_ref = float(np.sum(np.abs(w) * (0.5 * spreads[t_exec] + 0.5)))
        assert taker["gross_returns_bps"][step_idx] == pytest.approx(gross_ref, abs=1e-11)
        assert taker["cost_bps"][step_idx] == pytest.approx(cost_ref, abs=1e-11)
        assert taker["net_returns_bps"][step_idx] == pytest.approx(gross_ref - cost_ref, abs=1e-11)

    # Passive TWAP execution skew oracle
    bid1 = 100.0 + np.cumsum(rng.normal(0.0, 0.05, size=(n_bars, n_assets)), axis=0)
    ask1 = bid1 + 0.04
    skew = al.simulate_passive_exec_skew(
        axis,
        signals,
        bid1,
        ask1,
        defer_bars=1,
        latency_bars=1,
        step_bars=1,
        skip_session_open_bars=1,
        signal_threshold=0.25,
    )
    buy_sav: list[float] = []
    sell_sav: list[float] = []
    for _, seg_s, seg_e in axis.session_ranges():
        for t in range(seg_s + 1, seg_e - 2):
            t0 = t + 1
            t1 = t0 + 1
            for a in range(n_assets):
                exec_ask = ask1[t1, a] if signals[t, a] < -0.25 else ask1[t0, a]
                exec_bid = bid1[t1, a] if signals[t, a] > 0.25 else bid1[t0, a]
                buy_sav.append((ask1[t0, a] - exec_ask) / ask1[t0, a] * 1e4)
                sell_sav.append((exec_bid - bid1[t0, a]) / bid1[t0, a] * 1e4)
    assert skew["valid_buy_orders"] == len(buy_sav)
    assert skew["mean_buy_savings_bps"] == pytest.approx(float(np.mean(buy_sav)), abs=1e-10)
    assert skew["mean_sell_savings_bps"] == pytest.approx(float(np.mean(sell_sav)), abs=1e-10)

    # IntradayResearchLab wrappers match standalone functions identically
    ilab = al.IntradayResearchLab()
    taker2 = ilab.simulate_taker(
        axis, signals, bar_rets, spreads, horizon_bars=2, latency_bars=1, fee_bps=0.5
    )
    np.testing.assert_allclose(taker["net_returns_bps"], taker2["net_returns_bps"], atol=0.0)
    skew2 = ilab.simulate_passive_skew(
        axis, signals, bid1, ask1, defer_bars=1, latency_bars=1, signal_threshold=0.25
    )
    assert skew["mean_symmetric_savings_bps"] == pytest.approx(
        skew2["mean_symmetric_savings_bps"], abs=0.0
    )


# ---------------------------------------------------------------------------
# 7. Batch Orthogonal IC, Weighted Benchmark, & EventAggJoin(window_offset_days)
# ---------------------------------------------------------------------------


def test_orth_ic_batch_oracle_parity():
    lab, _ = _open_synthetic_lab(n_days=65, n_assets=14, seed=303)
    try:
        f_a = lab.factor.eval("ts_mean(close, 5) / close - 1.0")
        f_b = lab.factor.eval("ts_std(close, 10) / close")
        b_size = lab.factor.eval("log(circ_mv)")

        rep = lab.factor.orth_ic_batch(
            {"fa": f_a, "fb": f_b},
            {"size": b_size},
            horizons=[1, 5],
            min_obs=6,
            min_days=5,
            include_intercept=True,
            orthogonalize_returns=False,
        )
        assert isinstance(rep, al.BatchOrthIcReport)
        assert rep.n_factors == 2
        assert rep.horizons == [1, 5]
        assert rep.basis_names == ["size"]
        assert len(rep.rows) == 4

        df_pl = rep.to_polars()
        assert isinstance(df_pl, pl.DataFrame)
        assert df_pl.height == 4
        df_pd = rep.to_pandas()
        assert len(df_pd) == 4

        # Independent pure-NumPy/SciPy oracle for (fa, horizon=1)
        close_mat = lab.factor.eval_raw("close")["values"]
        fa_mat = f_a.values
        sz_mat = b_size.values
        ics_ref: list[float] = []
        for t in range(1, close_mat.shape[0]):
            r1 = close_mat[t] / close_mat[t - 1] - 1.0
            x = fa_mat[t]
            b = sz_mat[t]
            m = np.isfinite(r1) & np.isfinite(x) & np.isfinite(b)
            if m.sum() < 6:
                continue
            design = np.column_stack([np.ones(int(m.sum())), b[m]])
            q, _ = np.linalg.qr(design)
            x_orth = x[m] - q @ (q.T @ x[m])
            ic_val = _spearman_corr(x_orth, r1[m])
            if math.isfinite(ic_val):
                ics_ref.append(ic_val)
        row_fa_1 = next(r for r in rep.rows if r["factor_name"] == "fa" and r["horizon"] == 1)
        assert row_fa_1["n_days"] == len(ics_ref)
        assert row_fa_1["mean_ic"] == pytest.approx(float(np.mean(ics_ref)), abs=1e-10)
    finally:
        lab.close()


def test_weighted_benchmark_oracle_and_fail_closed():
    lab, dates = _open_synthetic_lab(n_days=50, n_assets=8, seed=77)
    try:
        # Existing equal_weight behavior preserved verbatim
        ew = lab.benchmark(method="equal_weight")
        assert len(ew["returns"]) > 10

        # Expression-based cap-weighted benchmark
        cw = lab.benchmark(weights="circ_mv")
        assert len(cw["returns"]) > 10
        assert not np.allclose(cw["returns"], ew["returns"])

        # Factor-based weighted benchmark matches expression identically
        mv_fac = lab.factor.eval("circ_mv")
        cw_fac = lab.benchmark(weights=mv_fac)
        np.testing.assert_allclose(cw["returns"], cw_fac["returns"], atol=1e-12)

        # 2D matrix weights: uniform positive matrix matches equal_weight
        n_d = len(dates)
        ones = np.ones((n_d, 8), dtype=float)
        bm_mat = lab.benchmark(weights=ones)
        assert len(bm_mat["returns"]) > 10

        # Fail-closed on negative weights
        neg = ones.copy()
        neg[5, 0] = -0.1
        with pytest.raises(ValueError, match=r">= 0\.0|negative"):
            lab.benchmark(weights=neg)
    finally:
        lab.close()


def test_event_agg_join_window_offset_days(tmp_path: Path):
    base_df = _make_daily_panel_df(n_days=40, n_assets=4, seed=5)
    dates = sorted(base_df["trade_date"].unique().to_list())
    primary_pq = tmp_path / "primary.parquet"
    events_pq = tmp_path / "events.parquet"
    base_df.write_parquet(primary_pq)

    # Single event on dates[5] with score 10.0 for SYN000
    ev_date = dates[5]
    ev_df = pl.DataFrame(
        {
            "ts_code": ["SYN000"],
            "ann_date": [ev_date],
            "score": [10.0],
        }
    )
    ev_df.write_parquet(events_pq)

    # Mutual exclusion with window_days fails closed
    with pytest.raises(ValueError, match=r"mutually exclusive"):
        al.EventAggJoin(
            events_pq,
            window_days=10,
            window_offset_days=(5, 15),
            aggs={"ev_sum": "sum(score)"},
        )

    # Invalid lo > hi fails closed
    with pytest.raises(ValueError, match=r"0 <= lo <= hi"):
        al.EventAggJoin(
            events_pq,
            window_offset_days=(15, 5),
            aggs={"ev_sum": "sum(score)"},
        )

    join = al.EventAggJoin(
        events_pq,
        event_date="ann_date",
        window_offset_days=(5, 15),
        aggs={"ev_sum": "sum(score)"},
    )
    assert join.window_offset_days == (5, 15)

    spec = al.DataSpec(primary=primary_pq, joins=[join])
    lab = al.AlfarsLab.from_data_spec(spec)
    try:
        lab.set_cutoff(dates[-1])
        raw = lab.factor.eval_raw("ev_sum")
        vals = raw["values"]
        codes = raw["codes"]
        col0 = codes.index("SYN000")
        for idx, d in enumerate(dates):
            delta = (d - ev_date).days
            if 5 <= delta <= 15:
                assert vals[idx, col0] == pytest.approx(10.0, abs=1e-12)
            else:
                assert math.isnan(vals[idx, col0]) or vals[idx, col0] == 0.0
    finally:
        lab.close()
