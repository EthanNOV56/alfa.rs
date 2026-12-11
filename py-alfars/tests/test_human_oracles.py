"""Alignment gate comparing `alfars` Rust outputs against independent Python math oracles.

Every oracle module under `tests/oracles/` is pure NumPy/SciPy with zero imports
from `alfars`. This suite enforces exact NaN-mask agreement and tight numerical
tolerances between the Rust engine and human-readable mathematical specifications.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import alfars as al
from tests.oracles import classic_factors_oracle as oracle
from tests.oracles import cov_and_neutralize_oracle as risk_oracle
from tests.oracles import diag_stats_oracle as diag_oracle
from tests.oracles import portfolio_rebalance_oracle as port_oracle
from tests.oracles import qp_optimizer_oracle as qp_oracle
from tests.oracles import t1_backtest_oracle as exec_oracle
from tests.oracles import walk_forward_oracle as wf_oracle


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


def _build_synthetic_strat_panel(tmp_path: Path, n_days: int = 75, n_assets: int = 12):
    """Explicitly labeled synthetic deterministic panel for `alfars-strat` oracle tests."""
    rng = np.random.default_rng(20261210)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    symbols = [f"{600000 + i:06d}.SH" for i in range(n_assets)]

    sig1 = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    sig2 = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    sig3 = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    # Inject deterministic NaNs to verify imputation & missing-policy parity
    sig1[10, 2] = np.nan
    sig2[15, 5] = np.nan
    sig3[22, 1] = np.nan

    # Synthetic return correlated with sig1 - 0.6 * sig2 so linear & online weights move non-trivially
    noise = rng.normal(0.0, 0.012, size=(n_days, n_assets))
    ret = 0.008 * np.nan_to_num(sig1, nan=0.0) - 0.005 * np.nan_to_num(sig2, nan=0.0) + noise
    close = np.empty((n_days, n_assets), dtype=np.float64)
    close[0] = 10.0
    for t in range(1, n_days):
        close[t] = close[t - 1] * np.exp(ret[t - 1])
    vwap = close * 1.001

    rows = []
    for t, d in enumerate(dates):
        ds = d.strftime("%Y-%m-%d")
        for j, sym in enumerate(symbols):
            c = float(close[t, j])
            rows.append(
                {
                    "trade_date": ds,
                    "ts_code": sym,
                    "open": c * 0.999,
                    "high": c * 1.01,
                    "low": c * 0.99,
                    "close": c,
                    "vwap": float(vwap[t, j]),
                    "volume": 100_000.0,
                    "amount": 100_000.0 * c,
                    "sig1": float(sig1[t, j]),
                    "sig2": float(sig2[t, j]),
                    "sig3": float(sig3[t, j]),
                }
            )

    parquet_path = tmp_path / "strat_oracle_panel.parquet"
    pd.DataFrame(rows).to_parquet(parquet_path, index=False)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    return parquet_path, date_strs, symbols, vwap


@pytest.mark.parametrize(
    (
        "model",
        "fit_mode",
        "rolling_window_days",
        "alpha",
        "fit_intercept",
        "positive",
        "l1_normalize",
        "feature_transform",
        "impute",
        "post_zscore",
        "min_w",
        "max_w",
        "abs_tol",
    ),
    [
        ("ols", "expanding", None, None, True, False, False, "cs_rank", "zero", False, None, None, 1e-10),
        ("ridge", "expanding", None, 2.5, True, False, False, "cs_zscore", "median", True, None, None, 1e-10),
        ("ridge", "rolling", 22, 1.5, False, False, True, "cs_rank_gauss", "drop", False, 0.05, 0.70, 1e-10),
        ("lasso", "expanding", None, 0.002, True, False, False, "cs_rank", "zero", False, None, None, 1e-6),
        ("elastic_net", "rolling", 25, 0.004, False, True, True, "cs_zscore", "zero", False, None, None, 1e-6),
    ],
)
def test_walk_forward_linear_matches_independent_raw_numpy_oracle(
    tmp_path: Path,
    model: str,
    fit_mode: str,
    rolling_window_days: int | None,
    alpha: float | None,
    fit_intercept: bool,
    positive: bool,
    l1_normalize: bool,
    feature_transform: str,
    impute: str,
    post_zscore: bool,
    min_w: float | None,
    max_w: float | None,
    abs_tol: float,
) -> None:
    parquet_path, date_strs, _symbols, vwap = _build_synthetic_strat_panel(tmp_path)
    lab = al.AlfarsLab.from_data_spec(
        al.DataSpec(primary=al.TableSource(parquet_path)),
        cutoff=date_strs[-1],
        data_range=(date_strs[0], date_strs[-1]),
    )
    f1 = lab.factor.eval("sig1")
    f2 = lab.factor.eval("sig2")
    f3 = lab.factor.eval("sig3")
    feats_dict = {"s1": f1, "s2": f2, "s3": f3}

    fit_start, fit_end = 2, 34
    inf_start, inf_end = 35, 68
    purge_gap = 3
    cadence_days = 10

    res = lab.strat.research_linear(
        feats_dict,
        model=model,
        label="fwd_ret(vwap, 2)",
        fit_window=(date_strs[fit_start], date_strs[fit_end]),
        inference_window=(date_strs[inf_start], date_strs[inf_end]),
        cadence_days=cadence_days,
        fit_mode=fit_mode,
        rolling_window_days=rolling_window_days,
        purge_gap=purge_gap,
        alpha=alpha,
        l1_ratio=0.5,
        positive=positive,
        fit_intercept=fit_intercept,
        l1_normalize=l1_normalize,
        feature_transform=feature_transform,
        impute=impute,
        post_zscore=post_zscore,
        min_feature_weight=min_w,
        max_feature_weight=max_w,
    )

    # Independent label matrix fwd_ret(vwap, 2)
    lbl = np.full_like(vwap, np.nan)
    lbl[:-2] = vwap[2:] / vwap[:-2] - 1.0
    ora = wf_oracle.walk_forward_linear_oracle(
        [
            np.asarray(f1.values, dtype=np.float64),
            np.asarray(f2.values, dtype=np.float64),
            np.asarray(f3.values, dtype=np.float64),
        ],
        lbl,
        fit_start=fit_start,
        inf_start=inf_start,
        inf_end=inf_end,
        cadence_days=cadence_days,
        fit_mode=fit_mode,
        rolling_window_days=rolling_window_days,
        effective_purge=purge_gap,
        model=model,
        alpha=alpha,
        l1_ratio=0.5,
        positive=positive,
        fit_intercept=fit_intercept,
        l1_normalize=l1_normalize,
        feature_transform=feature_transform,
        impute=impute,
        post_zscore=post_zscore,
        min_feature_weight=min_w,
        max_feature_weight=max_w,
    )

    # 1. Exact window boundaries & training sample counts
    assert len(res.windows) == len(ora.windows)
    for got_w, exp_w in zip(res.windows, ora.windows, strict=True):
        assert got_w["training_start"] == date_strs[exp_w.window.train_start]
        assert got_w["training_end"] == date_strs[exp_w.window.train_end]
        assert got_w["inference_start"] == date_strs[exp_w.window.inf_start]
        assert got_w["inference_end"] == date_strs[exp_w.window.inf_end]
        assert got_w["training_samples"] == exp_w.training_samples
        got_coefs = np.array(
            [got_w["coefficients"]["s1"], got_w["coefficients"]["s2"], got_w["coefficients"]["s3"]],
            dtype=np.float64,
        )
        assert float(np.max(np.abs(got_coefs - exp_w.weights))) <= abs_tol
        assert abs(float(got_w["intercept"]) - exp_w.intercept) <= abs_tol

    # 2. Exact NaN-mask agreement & numerical parity on full OOS score matrix
    _assert_panel_matches(np.asarray(res.values, dtype=np.float64), ora.values, abs_tol=abs_tol)


@pytest.mark.parametrize("method", ["fixed_share", "discounted_mwu"])
@pytest.mark.parametrize("feature_transform", ["none", "cs_rank"])
def test_online_expert_matches_independent_oracle_and_truncation_invariance(
    tmp_path: Path, method: str, feature_transform: str
) -> None:
    parquet_path, date_strs, _symbols, vwap = _build_synthetic_strat_panel(tmp_path)
    lab = al.AlfarsLab.from_data_spec(
        al.DataSpec(primary=al.TableSource(parquet_path)),
        cutoff=date_strs[-1],
        data_range=(date_strs[0], date_strs[-1]),
    )
    e1 = lab.factor.eval("cs_rank(sig1)")
    e2 = lab.factor.eval("cs_rank(sig2)")
    e3 = lab.factor.eval("cs_rank(sig3)")

    fit_start, fit_end = 3, 29
    inf_start, inf_end = 30, 68
    purge_gap = 2

    res = lab.strat.research_online(
        {"e1": e1, "e2": e2, "e3": e3},
        fit_window=(date_strs[fit_start], date_strs[fit_end]),
        inference_window=(date_strs[inf_start], date_strs[inf_end]),
        method=method,
        eta=1.8,
        alpha_share=0.06,
        discount=0.94,
        label="fwd_ret(vwap, 1)",
        purge_gap=purge_gap,
        min_obs=5,
        feature_transform=feature_transform,
        post_zscore=True,
    )

    lbl = np.full_like(vwap, np.nan)
    lbl[:-1] = vwap[1:] / vwap[:-1] - 1.0
    ora = wf_oracle.run_online_expert_oracle(
        [
            np.asarray(e1.values, dtype=np.float64),
            np.asarray(e2.values, dtype=np.float64),
            np.asarray(e3.values, dtype=np.float64),
        ],
        lbl,
        start_idx=fit_start,
        end_idx=inf_end,
        score_start=inf_start,
        method=method,
        eta=1.8,
        alpha_share=0.06,
        discount=0.94,
        purge_gap=purge_gap,
        min_obs=5,
        feature_transform=feature_transform,
        post_zscore=True,
    )

    assert res.n_updates == ora.n_updates
    assert res.n_updates > 20
    # Weight trajectory and N_eff are active across [fit_start .. inf_end]
    _assert_panel_matches(np.asarray(res.weights, dtype=np.float64), ora.weights, abs_tol=1e-12)
    _assert_panel_matches(np.asarray(res.n_eff, dtype=np.float64), ora.n_eff, abs_tol=1e-12)
    assert abs(float(res.weight_turnover) - ora.weight_turnover) <= 1e-12

    # OOS values are populated strictly on inference_window [inf_start .. inf_end]
    expected_oos = np.full_like(ora.scores, np.nan)
    expected_oos[inf_start : inf_end + 1] = ora.scores[inf_start : inf_end + 1]
    _assert_panel_matches(np.asarray(res.values, dtype=np.float64), expected_oos, abs_tol=1e-12)

    # Bit-exact truncation invariance (tol=0.0) via Pipeline
    pipe = al.Pipeline(
        factors={"e1": "cs_rank(sig1)", "e2": "cs_rank(sig2)", "e3": "cs_rank(sig3)"},
        models={
            "stack": al.OnlineExpertSpec(
                method=method,
                eta=1.8,
                alpha_share=0.06,
                discount=0.94,
                label="fwd_ret(vwap, 1)",
                purge_gap=purge_gap,
                min_obs=5,
                feature_transform=feature_transform,
                post_zscore=True,
            )
        },
    )
    audit = lab.audit_truncation(
        pipe,
        fit_window=(date_strs[fit_start], date_strs[fit_end]),
        inference_window=(date_strs[inf_start], date_strs[inf_end]),
        trunc_dates=[date_strs[45], date_strs[58]],
        tol=0.0,
    )
    assert audit.passed, f"OnlineExpert truncation violation: {audit.first_violation}"
    assert audit.max_abs_diff == 0.0


@pytest.mark.parametrize(
    "method", ["equal_weight", "rank_average", "zscore_average", "rank_gauss_average"]
)
@pytest.mark.parametrize("missing_policy", ["renormalize", "zero", "drop"])
def test_preview_blend_matches_independent_oracle(
    tmp_path: Path, method: str, missing_policy: str
) -> None:
    parquet_path, date_strs, _symbols, _vwap = _build_synthetic_strat_panel(tmp_path)
    lab = al.AlfarsLab.from_data_spec(
        al.DataSpec(primary=al.TableSource(parquet_path)),
        cutoff=date_strs[-1],
        data_range=(date_strs[0], date_strs[-1]),
    )
    f1 = lab.factor.eval("sig1")
    f2 = lab.factor.eval("sig2")
    f3 = lab.factor.eval("sig3")
    weights = [0.5, 0.3, 0.2]

    prev = lab.strat.preview(
        [f1, f2, f3],
        method=method,
        weights=weights,
        missing_policy=missing_policy,
    )
    expected = wf_oracle.preview_blend_oracle(
        [
            np.asarray(f1.values, dtype=np.float64),
            np.asarray(f2.values, dtype=np.float64),
            np.asarray(f3.values, dtype=np.float64),
        ],
        method=method,
        weights=weights,
        missing_policy=missing_policy,
    )
    _assert_panel_matches(np.asarray(prev.values, dtype=np.float64), expected, abs_tol=1e-12)


def test_stage3_python_surface_unification_contracts(tmp_path: Path) -> None:
    """Verify ADR-011 Stage 3 Python surface unification contracts."""
    parquet_path, date_strs, _symbols, _vwap = _build_synthetic_strat_panel(tmp_path)
    lab = al.AlfarsLab.from_data_spec(
        al.DataSpec(primary=al.TableSource(parquet_path)),
        cutoff=date_strs[-1],
        data_range=(date_strs[0], date_strs[-1]),
    )
    f1 = lab.factor.eval("cs_rank(sig1)")
    f2 = lab.factor.eval("cs_rank(sig2)")

    # 1. LinearSpec.fingerprint matches LgbmSpec / OnlineExpertSpec canonical 16-char hex digest
    ls1 = al.LinearSpec(model="ridge", alpha=1.5, fit_intercept=True)
    ls2 = al.LinearSpec.from_dict(ls1.to_dict())
    ls3 = al.LinearSpec(model="ridge", alpha=2.5, fit_intercept=True)
    assert isinstance(ls1.fingerprint, str) and len(ls1.fingerprint) == 16
    assert all(ch in "0123456789abcdef" for ch in ls1.fingerprint)
    assert ls1.fingerprint == ls2.fingerprint
    assert ls1.fingerprint != ls3.fingerprint

    # 2. StratPreview.to_factor drops silently ignored `include_fitted` parameter
    prev = lab.strat.preview([f1, f2], method="rank_average")
    pf = prev.to_factor("blend_sig")
    assert pf.values.shape == prev.values.shape
    with pytest.raises(TypeError):
        prev.to_factor("blend_sig", include_fitted=True)  # type: ignore[call-arg]

    # 3. OnlineExpertResult.dates -> list[int] epoch days (matching StratPreview) & .date_strs -> ISO
    oe = lab.strat.research_online(
        {"e1": f1, "e2": f2},
        fit_window=(date_strs[3], date_strs[29]),
        inference_window=(date_strs[30], date_strs[-1]),
        label="fwd_ret(vwap, 1)",
        purge_gap=2,
    )
    assert all(isinstance(d, int) for d in oe.dates)
    assert all(isinstance(s, str) and len(s) == 10 for s in oe.date_strs)
    assert oe.dates == prev.dates
    assert oe.date_strs == prev.date_strs

    # 4. Direct OnlineExpertResult interop across lab.backtest, quantiles, opt, and strat without .to_factor()
    bt_direct = lab.backtest(oe, top_k=4, tradable=False)
    bt_via_factor = lab.backtest(oe.to_factor(), top_k=4, tradable=False)
    assert abs(float(bt_direct.sharpe) - float(bt_via_factor.sharpe)) < 1e-12

    qr = lab.backtest_quantiles(oe, groups=3, active_start=date_strs[30], tradable=False)
    assert qr["rank_ic_vwap"]["scored_days"] > 0

    opt_res = lab.opt.optimize(oe, optimizer=al.BookSpec(max_weight=0.35))
    assert np.isfinite(opt_res.values).sum() > 0

    stacked_preview = lab.strat.preview([oe, f1], method="rank_average")
    assert np.isfinite(stacked_preview.values).sum() > 0

    stacked_linear = lab.strat.research_linear(
        {"oe": oe, "f1": f1},
        model="ridge",
        alpha=1.0,
        label="fwd_ret(vwap, 1)",
        fit_window=(date_strs[30], date_strs[49]),
        inference_window=(date_strs[50], date_strs[68]),
        purge_gap=2,
    )
    assert np.isfinite(stacked_linear.values).sum() > 0


# ---------------------------------------------------------------------------
# ADR-012: Independent Pure-NumPy Risk Oracle Alignment (`alfars-risk`)
# ---------------------------------------------------------------------------


def _synthetic_return_matrix(
    t_rows: int, n_assets: int, *, seed: int = 20261211, scale_hetero: bool = False
) -> np.ndarray:
    """Explicitly labeled synthetic correlated return matrix for `alfars-risk` oracle tests."""
    rng = np.random.default_rng(seed)
    factors = rng.normal(0.0, 0.012, size=(t_rows, 2))
    loadings = rng.normal(0.6, 0.35, size=(2, n_assets))
    idio = rng.normal(0.0, 0.015, size=(t_rows, n_assets))
    rets = factors @ loadings + idio
    if scale_hetero:
        # 10x volatility spread (100x variance ratio) mimicking bond vs. equity legs.
        scales = np.geomspace(0.1, 1.0, n_assets)
        rets = rets * scales[None, :]
    return np.ascontiguousarray(rets, dtype=np.float64)


@pytest.mark.parametrize(
    ("method", "kwargs", "oracle_fn", "abs_tol"),
    [
        (
            "ledoit_wolf",
            {"min_obs": 5},
            lambda r: risk_oracle.ledoit_wolf_pairwise_psd_oracle(r, min_obs=5),
            1e-10,
        ),
        (
            "ewma",
            {"min_obs": 5, "halflife": 15.0, "diag_shrink": 0.15},
            lambda r: risk_oracle.ewma_covariance_pairwise_psd_oracle(
                r, min_obs=5, halflife=15.0, diag_shrink=0.15
            ),
            1e-10,
        ),
        (
            "sample",
            {"min_obs": 5},
            lambda r: risk_oracle.sample_covariance_complete_case_oracle(r, min_obs=5),
            1e-12,
        ),
        (
            "diagonal",
            {"min_obs": 5},
            lambda r: risk_oracle.diagonal_covariance_masked_oracle(r, min_obs=5),
            1e-12,
        ),
    ],
)
@pytest.mark.parametrize("shape", [(45, 6), (12, 16)])
def test_estimate_covariance_matches_independent_pure_numpy_oracle(
    method: str, kwargs: dict[str, object], oracle_fn, abs_tol: float, shape: tuple[int, int]
) -> None:
    t_rows, n_assets = shape
    rets = _synthetic_return_matrix(t_rows, n_assets, seed=1000 + t_rows * 17 + n_assets)

    actual = al.estimate_covariance(rets, method=method, **kwargs)
    expected = oracle_fn(rets)

    assert actual.shape == (n_assets, n_assets)
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, actual.T)
    _assert_panel_matches(actual, expected, abs_tol=abs_tol)

    if method in ("ledoit_wolf", "ewma"):
        min_eig = float(np.min(np.linalg.eigvalsh(actual)))
        assert min_eig > 0.0, f"{method} returned non-PD matrix: min_eig={min_eig:.3e}"


def test_estimate_covariance_staggered_nan_masks_psd_and_error_rejection() -> None:
    # 1. Staggered IPO listing NaN mask across all 4 methods
    rets = _synthetic_return_matrix(40, 5, seed=202607, scale_hetero=True)
    rets[:14, 3] = np.nan  # asset 3 listed late (26 finite rows)
    rets[:20, 4] = np.nan  # asset 4 listed later (20 finite rows)
    rets[25, 1] = np.nan  # interior missing return on mature asset 1

    for method, kwargs, expected, tol in [
        (
            "ledoit_wolf",
            {"min_obs": 10},
            risk_oracle.ledoit_wolf_pairwise_psd_oracle(rets, min_obs=10),
            1e-10,
        ),
        (
            "ewma",
            {"min_obs": 10, "halflife": 18.0, "diag_shrink": 0.25},
            risk_oracle.ewma_covariance_pairwise_psd_oracle(
                rets, min_obs=10, halflife=18.0, diag_shrink=0.25
            ),
            1e-10,
        ),
        (
            "sample",
            {"min_obs": 10},
            risk_oracle.sample_covariance_complete_case_oracle(rets, min_obs=10),
            1e-12,
        ),
        (
            "diagonal",
            {"min_obs": 10},
            risk_oracle.diagonal_covariance_masked_oracle(rets, min_obs=10),
            1e-12,
        ),
    ]:
        actual = al.estimate_covariance(rets, method=method, **kwargs)
        np.testing.assert_array_equal(actual, actual.T)
        _assert_panel_matches(actual, expected, abs_tol=tol)

    # 2. Variance-preserving EWMA diagonal shrinkage under 100x bond/equity variance ratio
    ewma_0 = al.estimate_covariance(rets, method="ewma", min_obs=10, halflife=20.0, diag_shrink=0.0)
    ewma_half = al.estimate_covariance(
        rets, method="ewma", min_obs=10, halflife=20.0, diag_shrink=0.5
    )
    ewma_diag = al.estimate_covariance(
        rets, method="ewma", min_obs=10, halflife=20.0, diag_shrink=1.0
    )
    np.testing.assert_allclose(np.diag(ewma_0), np.diag(ewma_diag), atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(np.diag(ewma_half), np.diag(ewma_diag), atol=1e-14, rtol=0.0)
    off_mask = ~np.eye(5, dtype=bool)
    np.testing.assert_allclose(ewma_diag[off_mask], 0.0, atol=1e-15)

    # 3. Non-PSD staggered (+1, +1, -1) overlap block must be projected strictly PD
    t_block = 30
    wave = np.sin(np.linspace(0.0, 4.0 * np.pi, 10)) * 0.02
    staggered = np.full((t_block, 3), np.nan, dtype=np.float64)
    staggered[0:10, 0] = wave
    staggered[0:10, 1] = wave
    staggered[10:20, 1] = wave
    staggered[10:20, 2] = wave
    staggered[20:30, 0] = wave
    staggered[20:30, 2] = -wave

    for method, kwargs, expected in [
        (
            "ledoit_wolf",
            {"min_obs": 10},
            risk_oracle.ledoit_wolf_pairwise_psd_oracle(staggered, min_obs=10),
        ),
        (
            "ewma",
            {"min_obs": 10, "halflife": 15.0, "diag_shrink": 0.0},
            risk_oracle.ewma_covariance_pairwise_psd_oracle(
                staggered, min_obs=10, halflife=15.0, diag_shrink=0.0
            ),
        ),
    ]:
        actual = al.estimate_covariance(staggered, method=method, **kwargs)
        np.testing.assert_array_equal(actual, actual.T)
        assert float(np.min(np.linalg.eigvalsh(actual))) >= 1e-12 - 1e-15
        _assert_panel_matches(actual, expected, abs_tol=1e-10)

    # 4. Fail-closed error paths
    with pytest.raises(ValueError, match="unknown covariance method"):
        al.estimate_covariance(rets, method="bogus")
    with pytest.raises(ValueError, match="2D"):
        al.estimate_covariance(np.array([0.01, -0.01, 0.02]))
    with pytest.raises(ValueError):
        al.estimate_covariance(rets, method="ledoit_wolf", min_obs=100)
    with pytest.raises(ValueError):
        al.estimate_covariance(rets, method="ewma", halflife=-5.0)
    with pytest.raises(ValueError):
        al.estimate_covariance(rets, method="ewma", diag_shrink=1.5)


@pytest.mark.parametrize(
    ("cov_method", "cov_kwargs", "oracle_fn"),
    [
        (
            "ledoit_wolf",
            {},
            lambda r: risk_oracle.ledoit_wolf_pairwise_psd_oracle(r, min_obs=12),
        ),
        (
            "ewma",
            {"cov_halflife": 20.0, "cov_diag_shrink": 0.15},
            lambda r: risk_oracle.ewma_covariance_pairwise_psd_oracle(
                r, min_obs=12, halflife=20.0, diag_shrink=0.15
            ),
        ),
        (
            "sample",
            {},
            lambda r: risk_oracle.sample_covariance_complete_case_oracle(r, min_obs=12),
        ),
        (
            "diagonal",
            {},
            lambda r: risk_oracle.diagonal_covariance_masked_oracle(r, min_obs=12),
        ),
    ],
)
def test_book_spec_erc_and_risk_budget_match_risk_oracle(
    tmp_path: Path, cov_method: str, cov_kwargs: dict[str, float], oracle_fn
) -> None:
    """Cross-check `BookSpec(solver='erc' | 'risk_budget')` ex-ante risk parity against pure-NumPy oracle."""
    n_days, n_assets = 45, 6
    parquet_path, start_date, end_date, close, _volume = _build_deterministic_panel(
        tmp_path, n_days=n_days, n_assets=n_assets
    )
    lab = al.AlfarsLab.from_data_spec(
        al.DataSpec(primary=al.TableSource(parquet_path)),
        cutoff=end_date,
        data_range=(start_date, end_date),
    )
    sig = lab.factor.eval("cs_zscore(close)")

    lookback = 25
    min_obs = 12

    # 1. Equal Risk Contribution (ERC): every asset must hold 1/N ex-ante risk share under oracle Sigma
    erc_spec = al.BookSpec(
        solver="erc",
        mode="long_only",
        covariance=cov_method,
        cov_lookback=lookback,
        cov_min_obs=min_obs,
        max_weight=1.0,
        **cov_kwargs,
    )
    erc_res = lab.opt.optimize(sig, spec=erc_spec)
    t_last = n_days - 1
    assert erc_res.diagnostics["solver_status"][t_last] in ("solved", "almost_solved")

    # Reconstruct exact strictly causal trailing simple returns [t_last - lookback : t_last]
    # aligned in `erc_res.symbols` order.
    sym_order = [int(s.split(".")[0]) - 600000 for s in erc_res.symbols]
    close_ordered = close[:, sym_order]
    simple_rets = np.full_like(close_ordered, np.nan)
    simple_rets[1:] = close_ordered[1:] / close_ordered[:-1] - 1.0
    prior_window = simple_rets[max(1, t_last - lookback) : t_last]

    sigma_oracle = oracle_fn(prior_window)
    sigma_rust = al.estimate_covariance(
        prior_window,
        method=cov_method,
        min_obs=min_obs,
        halflife=float(cov_kwargs.get("cov_halflife", 20.0)),
        diag_shrink=float(cov_kwargs.get("cov_diag_shrink", 0.0)),
    )
    _assert_panel_matches(sigma_rust, sigma_oracle, abs_tol=1e-10)

    w_erc = np.asarray(erc_res.values[t_last], dtype=np.float64)
    assert abs(float(np.sum(w_erc)) - 1.0) <= 1e-6
    assert np.all(w_erc > 0.0)
    rc_erc = risk_oracle.risk_contributions_oracle(sigma_oracle, w_erc)
    mrc_erc = risk_oracle.marginal_risk_contribution_oracle(sigma_oracle, w_erc)
    vol_erc = risk_oracle.portfolio_vol_oracle(sigma_oracle, w_erc)
    assert abs(float(np.dot(w_erc, mrc_erc)) - vol_erc) <= 1e-12
    assert abs(float(np.sum(rc_erc)) - 1.0) <= 1e-12
    np.testing.assert_allclose(rc_erc, np.full(n_assets, 1.0 / n_assets), atol=1e-4)

    # 2. Custom Risk Budgets on EWMA / Ledoit-Wolf
    if cov_method in ("ledoit_wolf", "ewma"):
        target_budgets = np.array([0.30, 0.25, 0.15, 0.12, 0.10, 0.08], dtype=np.float64)
        rb_spec = al.BookSpec(
            solver="risk_budget",
            mode="long_only",
            covariance=cov_method,
            cov_lookback=lookback,
            cov_min_obs=min_obs,
            max_weight=1.0,
            risk_budgets=target_budgets.tolist(),
            **cov_kwargs,
        )
        rb_res = lab.opt.optimize(sig, spec=rb_spec)
        assert rb_res.diagnostics["solver_status"][t_last] in ("solved", "almost_solved")
        w_rb = np.asarray(rb_res.values[t_last], dtype=np.float64)
        rc_rb = risk_oracle.risk_contributions_oracle(sigma_oracle, w_rb)
        np.testing.assert_allclose(rc_rb, target_budgets, atol=1e-4)


def test_pure_numpy_risk_oracle_spectral_winsorize_and_dynamic_k_neutralize() -> None:
    """Verify pure-NumPy risk oracle spectral, winsorization, dense LW, and thin-QR neutralization anchors."""
    # 1. Dense LW outer-product oracle matches closed-form shrinkage invariants
    rets = _synthetic_return_matrix(40, 6, seed=9090)
    sigma_lw, alpha_lw = risk_oracle.ledoit_wolf_dense_oracle(rets)
    assert 0.0 <= alpha_lw <= 1.0
    np.testing.assert_array_equal(sigma_lw, sigma_lw.T)
    assert float(np.min(np.linalg.eigvalsh(sigma_lw))) > 0.0

    # 2. Equicorrelated effective rank exact closed form: k / (1 + (k - 1) * rho^2)
    k = 6
    for rho in (0.0, 0.35, 0.8, 1.0):
        c = np.full((k, k), rho, dtype=np.float64)
        np.fill_diagonal(c, 1.0)
        expected_neff = k / (1.0 + (k - 1) * rho * rho)
        assert abs(risk_oracle.effective_rank_eigen_oracle(c) - expected_neff) <= 1e-12

    # 3. Spectral PSD projection, condition number, and variance-preserving off-diagonal shrink
    indef = np.array([[1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]], dtype=np.float64)
    psd = risk_oracle.project_psd_oracle(indef, abs_floor=1e-4, rel_floor=0.0)
    assert float(np.min(np.linalg.eigvalsh(psd))) >= 1e-4 - 1e-12
    assert risk_oracle.condition_number_oracle(np.diag([10.0, 0.5])) == pytest.approx(20.0, abs=1e-12)
    assert risk_oracle.condition_number_oracle(np.diag([1.0, 0.0, 0.0])) is None
    assert risk_oracle.condition_number_oracle(np.zeros((3, 3))) is None
    shrunk = risk_oracle.shrink_off_diagonal_oracle(sigma_lw, 0.4)
    np.testing.assert_array_equal(np.diag(shrunk), np.diag(sigma_lw))

    # 4. Discrete lower/higher order-statistic winsorization + ddof=1 z-score
    raw = np.array([-100.0, 1.0, 2.0, 3.0, 100.0], dtype=np.float64)
    assert risk_oracle.winsorize_bounds_oracle(raw, 0.25) == (1.0, 3.0)
    z = risk_oracle.winsorize_and_standardize_oracle(raw, winsorize_quantile=0.25, standardize=True)
    assert abs(float(np.mean(z))) <= 1e-12
    assert abs(float(np.std(z, ddof=1)) - 1.0) <= 1e-12
    assert abs(z[0] - z[1]) <= 1e-14 and abs(z[4] - z[3]) <= 1e-14

    # 5. Dynamic K-factor thin-QR pure-style neutralization (Barra WLS + uniform OLS for K in {2, 4, 7})
    rng = np.random.default_rng(4242)
    n_assets = 28
    industries = [f"IND_{i % 4}" for i in range(n_assets)]
    raw_log_cap = rng.normal(22.0, 1.2, size=n_assets)
    for k_styles in (2, 4, 7):
        styles = rng.normal(0.0, 1.0, size=(n_assets, k_styles))
        for cap_arg in (raw_log_cap, None):
            res = risk_oracle.pure_style_portfolios_oracle(
                styles, industries, raw_log_cap=cap_arg
            )
            assert res.weights.shape == (n_assets, k_styles)
            np.testing.assert_allclose(res.style_exposures, np.eye(k_styles), atol=1e-10)
            np.testing.assert_allclose(res.industry_exposures, 0.0, atol=1e-10)
            np.testing.assert_allclose(res.net_weights, 0.0, atol=1e-10)
            assert abs(float(np.sum(res.regression_weights)) - 1.0) <= 1e-14
            if cap_arg is None:
                np.testing.assert_allclose(res.regression_weights, 1.0 / n_assets, atol=1e-14)


# ---------------------------------------------------------------------------
# ADR-013: Independent Pure-NumPy Book / QP / KKT / ERC Oracle Alignment
# ---------------------------------------------------------------------------


def _build_synthetic_book_panel(tmp_path: Path, n_days: int = 45, n_assets: int = 8):
    """Explicitly labeled synthetic deterministic panel for `alfars-book` oracle tests."""
    rng = np.random.default_rng(20261213)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    symbols = [f"{600000 + i:06d}.SH" for i in range(n_assets)]

    # Correlated synthetic returns so sample / Ledoit-Wolf / EWMA covariance is well-conditioned PD
    factors = rng.normal(0.0, 0.010, size=(n_days, 2))
    loadings = rng.normal(0.5, 0.35, size=(2, n_assets))
    idio = rng.normal(0.0, 0.015, size=(n_days, n_assets))
    log_rets = factors @ loadings + idio
    close = 10.0 * np.exp(np.cumsum(log_rets, axis=0))

    sig = rng.normal(0.0, 0.15, size=(n_days, n_assets))
    sty1 = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    sty2 = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    # Demean styles cross-sectionally so neutrality / narrow bands are always well-conditioned
    sty1 -= np.mean(sty1, axis=1, keepdims=True)
    sty2 -= np.mean(sty2, axis=1, keepdims=True)

    rows = []
    for t, d in enumerate(dates):
        ds = d.strftime("%Y-%m-%d")
        for j, sym in enumerate(symbols):
            c = float(close[t, j])
            rows.append(
                {
                    "trade_date": ds,
                    "ts_code": sym,
                    "open": c * 0.999,
                    "high": c * 1.01,
                    "low": c * 0.99,
                    "close": c,
                    "vwap": c * 1.001,
                    "volume": 500_000.0,
                    "amount": 500_000.0 * c,
                    "sig": float(sig[t, j]),
                    "zero_sig": 0.0,
                    "sty1": float(sty1[t, j]),
                    "sty2": float(sty2[t, j]),
                }
            )

    parquet_path = tmp_path / "book_oracle_panel.parquet"
    pd.DataFrame(rows).to_parquet(parquet_path, index=False)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    return parquet_path, date_strs, symbols, close


def test_solve_kkt_matches_independent_breakpoint_oracle_and_errors() -> None:
    """Cross-check top-level `alfars.solve_kkt` against sorted-breakpoint oracle (`atol=1e-10`)."""
    rng = np.random.default_rng(20260301)
    n = 24
    alpha = rng.normal(0.0, 1.2, size=n)
    h_prev = rng.dirichlet(np.ones(n))
    lb = np.zeros(n, dtype=np.float64)
    ub = np.full(n, 0.12, dtype=np.float64)

    # 1. Active L1 no-trade dead-zone + box caps
    w_rust = al.solve_kkt(alpha, h_prev, lb, ub, gamma=8.0, turnover_l1=0.35, target_sum=1.0)
    ora = qp_oracle.solve_kkt_l1_capped_simplex(
        alpha, h_prev, lb, ub, gamma=8.0, lam_tc=0.35, target_sum=1.0
    )
    np.testing.assert_allclose(w_rust, ora.weights, atol=1e-10, rtol=0.0)
    assert abs(float(np.sum(w_rust)) - 1.0) <= 1e-12
    cert = qp_oracle.verify_qp_kkt_certificate(
        w_rust,
        alpha,
        h_prev,
        lb,
        ub,
        risk_aversion=0.0,
        regularization_l2=8.0,
        turnover_l1=0.35,
        a_eq=np.ones((1, n)),
        b_eq=np.array([1.0]),
    )
    assert cert.primal_res <= 1e-12
    assert cert.stationarity_res <= 1e-10

    # Bit-exact parity between top-level `alfars.solve_kkt` and `lab.opt.solve_kkt`
    lab = al.AlfarsLab.from_env()
    w_ns = lab.opt.solve_kkt(alpha, h_prev, lb, ub, gamma=8.0, turnover_l1=0.35, target_sum=1.0)
    np.testing.assert_array_equal(w_rust, w_ns)
    lab.close()

    # 2. Hard 1-way turnover cap (`max_turnover_1way`)
    w_to = al.solve_kkt(
        alpha,
        h_prev,
        lb,
        np.maximum(ub, h_prev),
        gamma=8.0,
        turnover_l1=0.10,
        max_turnover_1way=0.12,
        target_sum=1.0,
    )
    ora_to = qp_oracle.solve_kkt_section_oracle(
        alpha,
        h_prev,
        lb,
        np.maximum(ub, h_prev),
        gamma=8.0,
        lam_tc=0.10,
        max_turnover_1way=0.12,
        target_sum=1.0,
    )
    # Rust's outer turnover-cap bisection runs 20 halvings (2^-20 / gamma ~= 1e-7 weight resolution)
    np.testing.assert_allclose(w_to, ora_to.weights, atol=1e-6, rtol=0.0)
    assert 0.5 * float(np.sum(np.abs(w_to - h_prev))) <= 0.12 + 1e-7

    # 3. Market-neutral (`target_sum=0.0`, `lb < 0`) must NOT short-circuit to zeros
    lb_mn = np.full(n, -0.10, dtype=np.float64)
    ub_mn = np.full(n, 0.10, dtype=np.float64)
    h_prev_mn = np.zeros(n, dtype=np.float64)
    w_mn = al.solve_kkt(
        alpha, h_prev_mn, lb_mn, ub_mn, gamma=6.0, turnover_l1=0.20, target_sum=0.0
    )
    ora_mn = qp_oracle.solve_kkt_l1_capped_simplex(
        alpha, h_prev_mn, lb_mn, ub_mn, gamma=6.0, lam_tc=0.20, target_sum=0.0
    )
    assert float(np.sum(np.abs(w_mn))) > 0.5
    np.testing.assert_allclose(w_mn, ora_mn.weights, atol=1e-10, rtol=0.0)

    # 4. All-cash short-circuit (`target_sum=0.0`, `lb=0.0`)
    w_cash = al.solve_kkt(alpha, h_prev, lb, ub, gamma=8.0, turnover_l1=0.2, target_sum=0.0)
    np.testing.assert_array_equal(w_cash, np.zeros(n, dtype=np.float64))

    # 5. Fail-closed error paths
    with pytest.raises(ValueError):
        al.solve_kkt(alpha[:-1], h_prev, lb, ub)
    with pytest.raises(ValueError):
        al.solve_kkt(alpha, h_prev, lb, ub, gamma=0.0)
    with pytest.raises(ValueError):
        al.solve_kkt(alpha, h_prev, lb, ub, gamma=float("nan"))
    with pytest.raises(ValueError):
        al.solve_kkt(alpha, h_prev, lb, ub, turnover_l1=-0.1)
    with pytest.raises(ValueError):
        al.solve_kkt(alpha, h_prev, ub + 0.05, ub)
    with pytest.raises(ValueError):
        al.solve_kkt(alpha, h_prev, lb, ub, max_turnover_1way=-0.01)


def test_book_spec_kkt_vs_qp_parity_and_analytical_markowitz_oracle(tmp_path: Path) -> None:
    """Cross-check KKT vs Clarabel QP parity (`atol=1e-6`) & analytical Markowitz KKT (`atol=1e-6`)."""
    n_days, n_assets = 45, 8
    parquet_path, date_strs, _symbols, close = _build_synthetic_book_panel(
        tmp_path, n_days=n_days, n_assets=n_assets
    )
    lab = al.AlfarsLab.from_data_spec(
        al.DataSpec(primary=al.TableSource(parquet_path)),
        cutoff=date_strs[-1],
        data_range=(date_strs[0], date_strs[-1]),
    )
    sig = lab.factor.eval("sig")
    zero_sig = lab.factor.eval("zero_sig")
    sty1 = lab.factor.eval("sty1")
    sty2 = lab.factor.eval("sty2")

    t_last = n_days - 1
    at_date = date_strs[t_last]
    alpha_vec = np.asarray(sig.values[t_last], dtype=np.float64)
    styles_mat = np.column_stack(
        [
            np.asarray(sty1.values[t_last], dtype=np.float64),
            np.asarray(sty2.values[t_last], dtype=np.float64),
        ]
    )
    # Causal trailing covariance matching `BookSpec(covariance="ledoit_wolf", cov_lookback=25, cov_min_obs=12)`
    sym_order = [int(s.split(".")[0]) - 600000 for s in sig.symbols]
    close_ordered = close[:, sym_order]
    simple_rets = np.full_like(close_ordered, np.nan)
    simple_rets[1:] = close_ordered[1:] / close_ordered[:-1] - 1.0
    sigma_oracle = risk_oracle.ledoit_wolf_pairwise_psd_oracle(
        simple_rets[max(1, t_last - 25) : t_last], min_obs=12
    )

    h_prev = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    lb_lo = np.zeros(n_assets, dtype=np.float64)
    ub_lo = np.full(n_assets, 0.25, dtype=np.float64)

    # 1. Cross-solver parity: `BookSpec(solver="kkt")` vs `BookSpec(solver="qp", covariance="none")`
    kkt_res = lab.opt.optimize(
        sig,
        at=at_date,
        initial_weights=h_prev,
        spec=al.BookSpec(
            solver="kkt",
            mode="long_only",
            gamma=6.0,
            turnover_l1=0.03,
            max_weight=0.25,
        ),
    )
    qp_match_res = lab.opt.optimize(
        sig,
        at=at_date,
        initial_weights=h_prev,
        spec=al.BookSpec(
            solver="qp",
            mode="long_only",
            covariance="none",
            regularization_l2=6.0,
            turnover_l1=0.03,
            max_weight=0.25,
            solver_tol=1e-10,
        ),
    )
    w_kkt = np.asarray(kkt_res.values[0], dtype=np.float64)
    w_qp = np.asarray(qp_match_res.values[0], dtype=np.float64)
    ora_kkt = qp_oracle.solve_kkt_l1_capped_simplex(
        alpha_vec, h_prev, lb_lo, ub_lo, gamma=6.0, lam_tc=0.03, target_sum=1.0
    )
    np.testing.assert_allclose(w_kkt, ora_kkt.weights, atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(w_qp, w_kkt, atol=1e-6, rtol=0.0)
    cert_match = qp_oracle.verify_qp_kkt_certificate(
        w_qp,
        alpha_vec,
        h_prev,
        lb_lo,
        ub_lo,
        risk_aversion=0.0,
        regularization_l2=6.0,
        turnover_l1=0.03,
        a_eq=np.ones((1, n_assets)),
        b_eq=np.array([1.0]),
    )
    assert cert_match.primal_res <= 1e-7
    assert cert_match.stationarity_res <= 1e-6

    # 2. Analytical equality-constrained Markowitz KKT (strictly interior LongOnly optimum)
    qp_int_res = lab.opt.optimize(
        sig,
        at=at_date,
        initial_weights=h_prev,
        spec=al.BookSpec(
            solver="qp",
            mode="long_only",
            covariance="ledoit_wolf",
            cov_lookback=25,
            cov_min_obs=12,
            risk_aversion=50.0,
            regularization_l2=3.0,
            turnover_l2=0.5,
            max_weight=1.0,
            solver_tol=1e-10,
        ),
    )
    w_int = np.asarray(qp_int_res.values[0], dtype=np.float64)
    ora_int = qp_oracle.solve_markowitz_equality_kkt(
        alpha_vec,
        covariance=sigma_oracle,
        risk_aversion=50.0,
        regularization_l2=3.0,
        turnover_l2=0.5,
        h_prev=h_prev,
        target_sum=1.0,
    )
    assert np.all((ora_int.weights > 1e-3) & (ora_int.weights < 0.999)), "expected interior optimum"
    np.testing.assert_allclose(w_int, ora_int.weights, atol=1e-6, rtol=0.0)

    # 3. Active-risk Markowitz KKT parity (`alpha = 0 => w* = w_b`, plus non-zero alpha parity)
    w_b = np.array([0.18, 0.16, 0.14, 0.12, 0.11, 0.10, 0.10, 0.09], dtype=np.float64)
    qp_active_zero = lab.opt.optimize(
        zero_sig,
        at=at_date,
        spec=al.BookSpec(
            solver="qp",
            mode="long_only",
            covariance="ledoit_wolf",
            cov_lookback=25,
            cov_min_obs=12,
            risk_aversion=50.0,
            regularization_l2=2.0,
            benchmark_weights=w_b.tolist(),
            active_risk=True,
            max_weight=1.0,
            solver_tol=1e-10,
        ),
    )
    np.testing.assert_allclose(np.asarray(qp_active_zero.values[0]), w_b, atol=1e-7, rtol=0.0)

    qp_active = lab.opt.optimize(
        sig,
        at=at_date,
        spec=al.BookSpec(
            solver="qp",
            mode="long_only",
            covariance="ledoit_wolf",
            cov_lookback=25,
            cov_min_obs=12,
            risk_aversion=50.0,
            regularization_l2=4.0,
            benchmark_weights=w_b.tolist(),
            active_risk=True,
            max_weight=1.0,
            solver_tol=1e-10,
        ),
    )
    ora_active = qp_oracle.solve_markowitz_equality_kkt(
        alpha_vec,
        covariance=sigma_oracle,
        risk_aversion=50.0,
        regularization_l2=4.0,
        benchmark_weights=w_b,
        active_risk=True,
        target_sum=1.0,
    )
    assert np.all((ora_active.weights > 1e-3) & (ora_active.weights < 0.999))
    np.testing.assert_allclose(np.asarray(qp_active.values[0]), ora_active.weights, atol=1e-6)

    # 4. Market-neutral group- & style-neutral analytical Markowitz KKT parity
    grp_map = {s: ("G0" if i < 4 else "G1") for i, s in enumerate(sig.symbols)}
    qp_mn_eq = lab.opt.optimize(
        sig,
        at=at_date,
        spec=al.BookSpec(
            solver="qp",
            mode="market_neutral",
            covariance="ledoit_wolf",
            cov_lookback=25,
            cov_min_obs=12,
            risk_aversion=40.0,
            regularization_l2=2.5,
            max_weight=1.0,
            group=grp_map,
            group_neutral=True,
            styles=[sty1, sty2],
            style_neutral=True,
            solver_tol=1e-10,
        ),
    )
    # G0 + G1 already span 1^T, so omit redundant sum=0 row from non-singular KKT saddle matrix
    e_mn = np.vstack(
        [
            np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.float64),
            np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float64),
            styles_mat[:, 0],
            styles_mat[:, 1],
        ]
    )
    ora_mn_eq = qp_oracle.solve_markowitz_equality_kkt(
        alpha_vec,
        covariance=sigma_oracle,
        risk_aversion=40.0,
        regularization_l2=2.5,
        eq_matrix=e_mn,
        eq_rhs=np.zeros(4, dtype=np.float64),
        target_sum=None,
    )
    assert float(np.max(np.abs(ora_mn_eq.weights))) < 0.95
    np.testing.assert_allclose(np.asarray(qp_mn_eq.values[0]), ora_mn_eq.weights, atol=1e-6)


def test_book_spec_qp_box_turnover_group_style_signed_and_kkt_certificates(tmp_path: Path) -> None:
    """Cross-check constrained QPs (box, L1/L2 turnover, group/style caps, signed) vs FISTA/ADMM + KKT cert."""
    n_days, n_assets = 45, 8
    parquet_path, date_strs, _symbols, close = _build_synthetic_book_panel(
        tmp_path, n_days=n_days, n_assets=n_assets
    )
    lab = al.AlfarsLab.from_data_spec(
        al.DataSpec(primary=al.TableSource(parquet_path)),
        cutoff=date_strs[-1],
        data_range=(date_strs[0], date_strs[-1]),
    )
    sig = lab.factor.eval("sig")
    sty1 = lab.factor.eval("sty1")
    sty2 = lab.factor.eval("sty2")

    t_last = n_days - 1
    at_date = date_strs[t_last]
    alpha_vec = np.asarray(sig.values[t_last], dtype=np.float64)
    styles_mat = np.column_stack(
        [
            np.asarray(sty1.values[t_last], dtype=np.float64),
            np.asarray(sty2.values[t_last], dtype=np.float64),
        ]
    )
    sym_order = [int(s.split(".")[0]) - 600000 for s in sig.symbols]
    close_ordered = close[:, sym_order]
    simple_rets = np.full_like(close_ordered, np.nan)
    simple_rets[1:] = close_ordered[1:] / close_ordered[:-1] - 1.0
    sigma_oracle = risk_oracle.ledoit_wolf_pairwise_psd_oracle(
        simple_rets[max(1, t_last - 25) : t_last], min_obs=12
    )

    h_prev = np.array([0.20, 0.18, 0.15, 0.12, 0.10, 0.10, 0.08, 0.07], dtype=np.float64)
    lb_lo = np.zeros(n_assets, dtype=np.float64)
    ub_lo = np.full(n_assets, 0.22, dtype=np.float64)

    # 1. Dense cov + tight box + L1 & L2 turnover -> match BOTH pure-NumPy FISTA and ADMM + KKT cert
    qp_fista_res = lab.opt.optimize(
        sig,
        at=at_date,
        initial_weights=h_prev,
        spec=al.BookSpec(
            solver="qp",
            mode="long_only",
            covariance="ledoit_wolf",
            cov_lookback=25,
            cov_min_obs=12,
            risk_aversion=30.0,
            regularization_l2=1.0,
            turnover_l1=0.02,
            turnover_l2=0.5,
            max_weight=0.22,
            solver_tol=1e-10,
        ),
    )
    w_rust_1 = np.asarray(qp_fista_res.values[0], dtype=np.float64)
    ora_fista = qp_oracle.solve_qp_fista(
        alpha_vec,
        h_prev,
        lb_lo,
        ub_lo,
        covariance=sigma_oracle,
        risk_aversion=30.0,
        regularization_l2=1.0,
        turnover_l1=0.02,
        turnover_l2=0.5,
        target_sum=1.0,
    )
    assert ora_fista.converged
    np.testing.assert_allclose(w_rust_1, ora_fista.weights, atol=1e-6, rtol=0.0)
    cert_1 = qp_oracle.verify_qp_kkt_certificate(
        w_rust_1,
        alpha_vec,
        h_prev,
        lb_lo,
        ub_lo,
        covariance=sigma_oracle,
        risk_aversion=30.0,
        regularization_l2=1.0,
        turnover_l1=0.02,
        turnover_l2=0.5,
        a_eq=np.ones((1, n_assets)),
        b_eq=np.array([1.0]),
    )
    assert cert_1.primal_res <= 1e-7
    assert cert_1.stationarity_res <= 1e-6

    # 2. Full polyhedral QP: box + L1/L2 turnover + hard turnover cap + group cap + style bounds
    grp_map = {s: (0 if i < 4 else 1) for i, s in enumerate(sig.symbols)}
    grp_ids = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    qp_poly_res = lab.opt.optimize(
        sig,
        at=at_date,
        initial_weights=h_prev,
        spec=al.BookSpec(
            solver="qp",
            mode="long_only",
            covariance="ledoit_wolf",
            cov_lookback=25,
            cov_min_obs=12,
            risk_aversion=25.0,
            regularization_l2=0.8,
            turnover_l1=0.015,
            turnover_l2=0.25,
            max_turnover_1way=0.20,
            max_weight=0.22,
            group=grp_map,
            max_group_weight=0.55,
            styles=[sty1, sty2],
            style_bounds=0.30,
            solver_tol=1e-10,
        ),
    )
    w_rust_2 = np.asarray(qp_poly_res.values[0], dtype=np.float64)
    ora_poly, a_eq_2, b_eq_2, a_ineq_2, b_ineq_2, to_dual_2 = qp_oracle.solve_research_qp_oracle(
        alpha_vec,
        h_prev,
        lb_lo,
        ub_lo,
        mode="long_only",
        covariance=sigma_oracle,
        risk_aversion=25.0,
        regularization_l2=0.8,
        turnover_l1=0.015,
        turnover_l2=0.25,
        max_turnover_1way=0.20,
        target_sum=1.0,
        group_ids=grp_ids,
        max_group_weight=0.55,
        styles=styles_mat,
        style_bounds=0.30,
    )
    assert ora_poly.converged
    np.testing.assert_allclose(w_rust_2, ora_poly.weights, atol=1e-6, rtol=0.0)
    cert_2 = qp_oracle.verify_qp_kkt_certificate(
        w_rust_2,
        alpha_vec,
        h_prev,
        lb_lo,
        ub_lo,
        covariance=sigma_oracle,
        risk_aversion=25.0,
        regularization_l2=0.8,
        turnover_l1=0.015,
        turnover_l2=0.25,
        a_eq=a_eq_2,
        b_eq=b_eq_2,
        a_ineq=a_ineq_2,
        b_ineq=b_ineq_2,
        eq_duals=ora_poly.eq_duals,
        ineq_duals=ora_poly.ineq_duals,
        turnover_cap_dual=to_dual_2,
    )
    assert cert_2.primal_res <= 1e-6
    assert cert_2.stationarity_res <= 1e-5
    assert cert_2.dual_feas_res <= 1e-6
    assert cert_2.comp_slack_res <= 1e-6

    # 3. Signed directional mode (`net_bounds=(-0.20, 0.30)`, `gross_limit=1.2`, `max_weight=0.25`)
    h_prev_signed = np.zeros(n_assets, dtype=np.float64)
    qp_signed_res = lab.opt.optimize(
        sig,
        at=at_date,
        initial_weights=h_prev_signed,
        spec=al.BookSpec(
            solver="qp",
            mode="signed",
            covariance="ledoit_wolf",
            cov_lookback=25,
            cov_min_obs=12,
            risk_aversion=20.0,
            regularization_l2=0.6,
            turnover_l1=0.01,
            max_weight=0.25,
            gross_limit=1.2,
            net_bounds=(-0.20, 0.30),
            solver_tol=1e-10,
        ),
    )
    w_rust_3 = np.asarray(qp_signed_res.values[0], dtype=np.float64)
    ora_signed, a_eq_3, b_eq_3, a_ineq_3, b_ineq_3, to_dual_3 = qp_oracle.solve_research_qp_oracle(
        alpha_vec,
        h_prev_signed,
        np.full(n_assets, -0.25),
        np.full(n_assets, 0.25),
        mode="signed",
        covariance=sigma_oracle,
        risk_aversion=20.0,
        regularization_l2=0.6,
        turnover_l1=0.01,
        enforce_target_sum=False,
        net_bounds=(-0.20, 0.30),
        gross_limit=1.2,
    )
    assert ora_signed.converged
    np.testing.assert_allclose(w_rust_3, ora_signed.weights, atol=1e-6, rtol=0.0)
    assert -0.20 - 1e-6 <= float(np.sum(w_rust_3)) <= 0.30 + 1e-6
    assert float(np.sum(np.abs(w_rust_3))) <= 1.2 + 1e-6
    # Verify net_bounds primal/dual KKT when gross_limit is slack (non-binding)
    if float(np.sum(np.abs(w_rust_3))) < 1.2 - 1e-4:
        cert_3 = qp_oracle.verify_qp_kkt_certificate(
            w_rust_3,
            alpha_vec,
            h_prev_signed,
            np.full(n_assets, -0.25),
            np.full(n_assets, 0.25),
            covariance=sigma_oracle,
            risk_aversion=20.0,
            regularization_l2=0.6,
            turnover_l1=0.01,
            a_eq=a_eq_3,
            b_eq=b_eq_3,
            a_ineq=a_ineq_3,
            b_ineq=b_ineq_3,
            eq_duals=ora_signed.eq_duals,
            ineq_duals=ora_signed.ineq_duals,
            turnover_cap_dual=to_dual_3,
        )
        assert cert_3.primal_res <= 1e-6
        assert cert_3.stationarity_res <= 1e-5
        assert cert_3.comp_slack_res <= 1e-6


def test_erc_and_group_risk_budgets_match_spinu_newton_oracle(tmp_path: Path) -> None:
    """Cross-check ERC, asymmetric budgets, `equal_group` & `group_risk_budgets` vs Spinu oracle (`atol=1e-7`)."""
    # 1. Pure oracle invariants: diagonal closed form + zero/NaN/negative exclusion
    diag_vols = np.array([0.10, 0.20, 0.40, 0.25], dtype=np.float64)
    diag_cov = np.diag(diag_vols**2)
    b_diag = np.array([0.4, 0.3, 0.0, 0.3], dtype=np.float64)
    res_diag = qp_oracle.solve_risk_budget_spinu(diag_cov, b_diag, target_sum=1.0)
    assert res_diag.converged
    expected_unnorm = np.array([np.sqrt(0.4) / 0.10, np.sqrt(0.3) / 0.20, 0.0, np.sqrt(0.3) / 0.25])
    expected_w = expected_unnorm / float(np.sum(expected_unnorm))
    np.testing.assert_allclose(res_diag.weights, expected_w, atol=1e-12)
    assert res_diag.weights[2] == 0.0

    # 2. End-to-end BookSpec ERC, custom budgets, `equal_group`, and `group_risk_budgets`
    n_days, n_assets = 45, 6
    parquet_path, date_strs, _symbols, close = _build_synthetic_book_panel(
        tmp_path, n_days=n_days, n_assets=n_assets
    )
    lab = al.AlfarsLab.from_data_spec(
        al.DataSpec(primary=al.TableSource(parquet_path)),
        cutoff=date_strs[-1],
        data_range=(date_strs[0], date_strs[-1]),
    )
    sig = lab.factor.eval("sig")
    t_last = n_days - 1
    at_date = date_strs[t_last]

    sym_order = [int(s.split(".")[0]) - 600000 for s in sig.symbols]
    close_ordered = close[:, sym_order]
    simple_rets = np.full_like(close_ordered, np.nan)
    simple_rets[1:] = close_ordered[1:] / close_ordered[:-1] - 1.0
    sigma_oracle = risk_oracle.ledoit_wolf_pairwise_psd_oracle(
        simple_rets[max(1, t_last - 25) : t_last], min_obs=12
    )

    # 2a. Equal Risk Contribution
    erc_res = lab.opt.optimize(
        sig,
        at=at_date,
        spec=al.BookSpec(
            solver="erc",
            mode="long_only",
            covariance="ledoit_wolf",
            cov_lookback=25,
            cov_min_obs=12,
            max_weight=1.0,
            solver_tol=1e-11,
        ),
    )
    ora_erc = qp_oracle.solve_risk_budget_spinu(
        sigma_oracle, np.ones(n_assets, dtype=np.float64), target_sum=1.0
    )
    w_erc = np.asarray(erc_res.values[0], dtype=np.float64)
    np.testing.assert_allclose(w_erc, ora_erc.weights, atol=1e-7, rtol=0.0)
    np.testing.assert_allclose(
        risk_oracle.risk_contributions_oracle(sigma_oracle, w_erc),
        ora_erc.risk_contributions,
        atol=1e-7,
    )

    # 2b. Hierarchical `equal_group` (asymmetric group sizes: 2 + 4 -> 50%/50% across groups)
    grp_labels = ["TECH", "TECH", "FIN", "FIN", "FIN", "FIN"]
    grp_map = dict(zip(sig.symbols, grp_labels, strict=True))
    eq_grp_res = lab.opt.optimize(
        sig,
        at=at_date,
        spec=al.BookSpec(
            solver="risk_budget",
            mode="long_only",
            covariance="ledoit_wolf",
            cov_lookback=25,
            cov_min_obs=12,
            max_weight=1.0,
            group=grp_map,
            risk_budgets="equal_group",
            solver_tol=1e-11,
        ),
    )
    b_eq_grp = qp_oracle.resolve_group_risk_budgets_oracle(grp_labels, equal_group=True)
    ora_eq_grp = qp_oracle.solve_risk_budget_spinu(sigma_oracle, b_eq_grp, target_sum=1.0)
    w_eq_grp = np.asarray(eq_grp_res.values[0], dtype=np.float64)
    np.testing.assert_allclose(w_eq_grp, ora_eq_grp.weights, atol=1e-7, rtol=0.0)
    rc_eq_grp = risk_oracle.risk_contributions_oracle(sigma_oracle, w_eq_grp)
    assert abs(float(np.sum(rc_eq_grp[:2])) - 0.5) <= 1e-7
    assert abs(float(np.sum(rc_eq_grp[2:])) - 0.5) <= 1e-7

    # 2c. Explicit `group_risk_budgets` (`TECH: 0.65`, `FIN: 0.35`)
    gmap_res = lab.opt.optimize(
        sig,
        at=at_date,
        spec=al.BookSpec(
            solver="risk_budget",
            mode="long_only",
            covariance="ledoit_wolf",
            cov_lookback=25,
            cov_min_obs=12,
            max_weight=1.0,
            group=grp_map,
            group_risk_budgets={"TECH": 0.65, "FIN": 0.35},
            solver_tol=1e-11,
        ),
    )
    b_gmap = qp_oracle.resolve_group_risk_budgets_oracle(
        grp_labels, group_map={"TECH": 0.65, "FIN": 0.35}
    )
    ora_gmap = qp_oracle.solve_risk_budget_spinu(sigma_oracle, b_gmap, target_sum=1.0)
    w_gmap = np.asarray(gmap_res.values[0], dtype=np.float64)
    np.testing.assert_allclose(w_gmap, ora_gmap.weights, atol=1e-7, rtol=0.0)
    rc_gmap = risk_oracle.risk_contributions_oracle(sigma_oracle, w_gmap)
    assert abs(float(np.sum(rc_gmap[:2])) - 0.65) <= 1e-7
    assert abs(float(np.sum(rc_gmap[2:])) - 0.35) <= 1e-7


def test_adr013_stage3_python_surface_validation_repr_and_cleanup() -> None:
    """Verify ADR-013 Stage 3 surface cleanup, constructor validation & informative `__repr__`."""
    # 1. Dead unconstructable OptPreparation shim deleted
    assert not hasattr(al, "OptPreparation")
    assert "OptPreparation" not in al.__all__
    assert "solve_kkt" in al.__all__

    pre = al.ExposurePreprocessDeclaration(0.01, True)
    rel_a = "a" * 64
    rel_b = "b" * 64

    # 2. ChinaStyleExposureDimension validation & __repr__
    dim_a = al.ChinaStyleExposureDimension("size", rel_a, pre)
    assert "ChinaStyleExposureDimension(" in repr(dim_a)
    assert "size" in repr(dim_a) and rel_a in repr(dim_a)
    for bad_name in ("", "   ", "\t\n"):
        with pytest.raises(ValueError):
            al.ChinaStyleExposureDimension(bad_name, rel_a, pre)
    with pytest.raises(ValueError):
        al.ChinaStyleExposureDimension("size", "not-a-sha256", pre)

    # 3. ChinaStyleExposureSet validation & __repr__
    dim_b = al.ChinaStyleExposureDimension("beta", rel_b, pre)
    dim_dup_name = al.ChinaStyleExposureDimension("size", rel_b, pre)
    dim_dup_rel = al.ChinaStyleExposureDimension("momentum", rel_a, pre)
    empty_set = al.ChinaStyleExposureSet([])
    assert "n_dimensions=0" in repr(empty_set)
    valid_set = al.ChinaStyleExposureSet([dim_a, dim_b])
    assert "ChinaStyleExposureSet(n_dimensions=2" in repr(valid_set)
    assert "size" in repr(valid_set) and "beta" in repr(valid_set)
    with pytest.raises(ValueError):
        al.ChinaStyleExposureSet([dim_a, dim_dup_name])
    with pytest.raises(ValueError):
        al.ChinaStyleExposureSet([dim_a, dim_dup_rel])

    # 4. NeutralObjectiveDeclaration validation & __repr__
    obj = al.NeutralObjectiveDeclaration(1.5, 0.25, 1e-5)
    assert "NeutralObjectiveDeclaration(" in repr(obj)
    assert "risk_aversion=1.5" in repr(obj)
    for bad_args in (
        (0.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        (float("nan"), 0.0, 0.0),
        (1.0, -0.01, 0.0),
        (1.0, float("nan"), 0.0),
        (1.0, 0.0, -1e-6),
        (1.0, 0.0, float("inf")),
    ):
        with pytest.raises(ValueError):
            al.NeutralObjectiveDeclaration(*bad_args)

    # 5. ClarabelSolverDeclaration validation & __repr__
    slv = al.ClarabelSolverDeclaration(1e-8, 500)
    assert "ClarabelSolverDeclaration(tolerance=" in repr(slv)
    assert "max_iterations=500" in repr(slv)
    for bad_args in (
        (0.0, 500),
        (-1e-8, 500),
        (float("nan"), 500),
        (1e-3, 500),
        (1e-8, 0),
        (1e-8, 1_000_001),
    ):
        with pytest.raises(ValueError):
            al.ClarabelSolverDeclaration(*bad_args)

    # 6. NeutralConstraintDeclaration validation & __repr__
    con_none = al.NeutralConstraintDeclaration(None, True, True)
    assert "max_position=None" in repr(con_none)
    con_cap = al.NeutralConstraintDeclaration(0.08, True, False)
    assert "NeutralConstraintDeclaration(max_position=0.08" in repr(con_cap)
    assert "style_neutral=False" in repr(con_cap)
    for bad_cap in (0.0, -0.05, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            al.NeutralConstraintDeclaration(bad_cap, True, True)

    # 7. OptimizeConfig & OptNS __repr__
    cfg = al.OptimizeConfig(
        "c" * 64,
        "2024-05-20",
        None,
        "hs300",
        "stock_1d",
        valid_set,
        al.LedoitWolfDeclaration(60, 20),
        obj,
        slv,
        con_cap,
        256 * 1024 * 1024,
    )
    assert "OptimizeConfig(" in repr(cfg)
    assert "hs300" in repr(cfg) and "n_styles=2" in repr(cfg)

    lab = al.AlfarsLab.from_env()
    assert repr(lab.opt) == "OptNS()"
    lab.close()


# ---------------------------------------------------------------------------
# ADR-014: Independent Pure-NumPy Portfolio Oracle Alignment (`alfars-portfolio`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_sleeves", [2, 3, 5])
@pytest.mark.parametrize(
    ("market_tz", "window"),
    [
        ("UTC", None),
        ("UTC", (date(2025, 4, 3), date(2025, 4, 9))),
        ("Asia/Shanghai", ("2025-04-03", "2025-04-09")),
        ("+09:00", (20250403, 20250409)),
        ("-05:00", ("2025-04-03", "2025-04-09")),
    ],
)
def test_blend_sleeves_matches_independent_pure_numpy_oracle(
    n_sleeves: int,
    market_tz: str,
    window: tuple[date | int | str, date | int | str] | None,
) -> None:
    """Cross-check `alfars.blend_sleeves` against vectorized `np.searchsorted` + `datetime.timezone` oracle."""
    rng = np.random.default_rng(20261214 + n_sleeves * 31 + len(market_tz))
    universe = np.array([101, 202, 303, 404, 505, 606, 707, 808], dtype=np.uint64)
    base_dt = datetime(2025, 4, 1, 22, 0, tzinfo=UTC)

    sleeves = []
    for s in range(n_sleeves):
        n_books = int(rng.integers(3, 6))
        # Common first timestamp `base_dt`, then staggered strictly increasing offsets.
        day_steps = np.cumsum(rng.integers(1, 3, size=n_books - 1))
        hour_jitters = rng.choice([0, 4, 14, 22], size=n_books - 1)
        stamps = [base_dt] + [
            datetime(2025, 4, 1, int(h), 0, tzinfo=UTC) + timedelta(days=int(d))
            for d, h in zip(day_steps, hour_jitters, strict=True)
        ]
        books = []
        for ts in stamps:
            k = int(rng.integers(2, len(universe) + 1))
            inst = np.sort(rng.choice(universe, size=k, replace=False))
            raw = rng.dirichlet(np.ones(k))
            # Inject harmless numerical-zero dust on the first slot occasionally.
            if rng.random() < 0.25 and k >= 3:
                w = raw.copy()
                w[0] = -1e-13
                w[1] = w[1] + raw[0]
            else:
                w = raw
            books.append((ts, inst.tolist(), w.tolist()))
        sleeves.append(books)

    for alloc in ("equal", rng.dirichlet(np.ones(n_sleeves)).tolist()):
        got = al.blend_sleeves(sleeves, allocation=alloc, market_tz=market_tz, window=window)
        exp = port_oracle.blend_sleeves_oracle(
            sleeves, allocation=alloc, market_tz=market_tz, window=window
        )
        assert got["dates"] == exp.dates
        np.testing.assert_array_equal(got["instruments"], exp.instruments)
        np.testing.assert_array_equal(got["active_book_indices"], exp.active_book_indices)
        np.testing.assert_allclose(got["allocation_weights"], exp.allocation_weights, atol=1e-14)
        np.testing.assert_allclose(got["weights"], exp.weights, atol=1e-12)
        np.testing.assert_allclose(np.sum(got["weights"], axis=1), 1.0, atol=1e-12)


@pytest.mark.parametrize("lot_rounding", ["floor", "nearest", "greedy_topup"])
@pytest.mark.parametrize("allow_short", [False, True])
@pytest.mark.parametrize("allow_odd_lot_full_exit", [True, False])
def test_plan_portfolio_rebalance_matches_independent_pure_numpy_oracle(
    lot_rounding: str,
    allow_short: bool,
    allow_odd_lot_full_exit: bool,
) -> None:
    """Cross-check randomized multi-asset MTM -> deadzone -> rounding -> planning against oracle."""
    rng = np.random.default_rng(
        20261215
        + {"floor": 1, "nearest": 2, "greedy_topup": 3}[lot_rounding] * 100
        + int(allow_short) * 10
        + int(allow_odd_lot_full_exit)
    )
    for trial in range(12):
        n = int(rng.integers(5, 14))
        cash = float(rng.uniform(20_000.0, 250_000.0))
        val_px = rng.uniform(5.0, 120.0, size=n)
        exec_px = val_px * rng.uniform(0.98, 1.02, size=n) if trial % 2 == 0 else None
        fallback_px = val_px * rng.uniform(0.97, 1.03, size=n)
        # Inject a suspended asset with missing valuation price (and missing exec price when provided).
        val_px[0] = np.nan
        if exec_px is not None:
            exec_px[0] = np.nan

        mults = rng.choice([1.0, 1.0, 10.0, 100.0], size=n) if trial % 3 == 0 else None
        if allow_short:
            shares = rng.choice([-137.0, -200.0, 0.0, 137.0, 300.0, 500.0], size=n)
            tw = rng.uniform(-0.25, 0.30, size=n)
        else:
            shares = rng.choice([0.0, 37.0, 137.0, 200.0, 500.0, 800.0], size=n)
            tw = rng.uniform(0.0, 0.25, size=n)
        # Force explicit full-exit and NaN target slots every trial.
        tw[1] = 0.0
        tw[2] = np.nan
        # Inject boundary target weight in (1e-12, 1e-9) to verify unified 1e-12 exit rule.
        if n > 4:
            tw[3] = 5e-10

        lot_size = None if trial % 4 == 0 else float(rng.choice([1.0, 10.0, 100.0]))
        min_trade_delta = float(rng.choice([0.0, 0.01, 0.03, 0.06]))
        min_trade_notional = float(rng.choice([0.0, 50.0, 500.0]))
        caps = (
            rng.choice([15_000.0, 35_000.0, np.inf], size=n)
            if trial % 2 == 1
            else None
        )

        got = al.plan_portfolio_rebalance(
            cash,
            shares,
            tw,
            val_px,
            exec_prices=exec_px,
            fallback_prices=fallback_px,
            contract_multipliers=mults,
            min_trade_delta=min_trade_delta,
            lot_size=lot_size,
            lot_rounding=lot_rounding,  # type: ignore[arg-type]
            max_position_values=caps,
            min_trade_notional=min_trade_notional,
            allow_short=allow_short,
            allow_odd_lot_full_exit=allow_odd_lot_full_exit,
        )
        exp = port_oracle.plan_portfolio_rebalance_oracle(
            cash,
            shares,
            tw,
            val_px,
            exec_prices=exec_px,
            fallback_prices=fallback_px,
            contract_multipliers=mults,
            min_trade_delta=min_trade_delta,
            lot_size=lot_size,
            lot_rounding=lot_rounding,  # type: ignore[arg-type]
            max_position_values=caps,
            min_trade_notional=min_trade_notional,
            allow_short=allow_short,
            allow_odd_lot_full_exit=allow_odd_lot_full_exit,
        )

        assert got["nav"] == pytest.approx(exp["nav"], abs=1e-12, rel=1e-12)
        assert got["holdings_value"] == pytest.approx(exp["holdings_value"], abs=1e-12, rel=1e-12)
        assert got["cash_ratio"] == pytest.approx(exp["cash_ratio"], abs=1e-12, rel=1e-12)
        assert got["active_holdings"] == exp["active_holdings"]
        np.testing.assert_allclose(got["position_values"], exp["position_values"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(got["drifted_weights"], exp["drifted_weights"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(got["target_values"], exp["target_values"], atol=1e-12, rtol=1e-12)
        assert got["any_trade"] == exp["any_trade"]
        assert got["suppressed_count"] == exp["suppressed_count"]
        assert got["full_exit_count"] == exp["full_exit_count"]

        assert len(got["intents"]) == len(exp["intents"])
        for g_ord, e_ord in zip(got["intents"], exp["intents"], strict=True):
            assert g_ord["asset_index"] == e_ord["asset_index"]
            assert g_ord["side"] == e_ord["side"]
            assert g_ord["is_full_close"] == e_ord["is_full_close"]
            assert g_ord["quantity"] == pytest.approx(e_ord["quantity"], abs=1e-12, rel=1e-12)
            assert g_ord["effective_target_value"] == pytest.approx(
                e_ord["effective_target_value"], abs=1e-12, rel=1e-12
            )
            assert g_ord["current_value"] == pytest.approx(
                e_ord["current_value"], abs=1e-12, rel=1e-12
            )


def test_portfolio_rebalance_oracle_exact_rational_caps_and_t1_snapshot_invariants() -> None:
    """Verify exact-rational Fraction cap/rounding boundaries and T+1 snapshot netting oracle."""
    # Exact-rational cap headroom & floor_quantity / board-lot ground truth.
    assert port_oracle.max_lots_for_cap_exact_rational(0.0, 0.3, 100.0, 0.03 * 100_000.0) == 100.0
    assert port_oracle.max_lots_for_cap_exact_rational(100.0, 10.1, 100.0, 3_030.0) == 2.0
    assert port_oracle.max_lots_for_cap_exact_rational(0.0, 0.1 + 0.2, 100.0, 30.0) == 1.0
    assert port_oracle.floor_quantity_exact_rational(237.5, 200.0, 1.0) == 237.0
    assert port_oracle.floor_quantity_exact_rational(199.0, 200.0, 1.0) == 0.0
    assert port_oracle.floor_integer_lots_oracle(257, 100) == 200
    assert port_oracle.round_to_board_lot_exact_rational(150.0, 100.0, "buy") == 100.0
    assert port_oracle.round_to_board_lot_exact_rational(150.0, 100.0, "sell") == 200.0
    assert port_oracle.round_half_away_from_zero(2.5) == 3.0
    assert port_oracle.round_half_away_from_zero(-2.5) == -3.0

    # Cross-check exact-multiple cap through live Rust `alfars.plan_portfolio_rebalance`.
    for cur_sh, px, lot, cap, expected_buy_lots in [
        (0.0, 0.3, 100.0, 0.03 * 100_000.0, 100.0),
        (100.0, 10.1, 100.0, 3_030.0, 2.0),
        (100.0, 10.0, 100.0, 10_000.0, 9.0),
        (0.0, 0.1 + 0.2, 100.0, 30.0, 1.0),
    ]:
        expected_lots = port_oracle.max_lots_for_cap_exact_rational(cur_sh, px, lot, cap)
        assert expected_lots == expected_buy_lots
        out = al.plan_portfolio_rebalance(
            500_000.0,
            [cur_sh],
            [0.8],
            [px],
            lot_size=lot,
            lot_rounding="floor",
            max_position_values=[cap],
        )
        assert len(out["intents"]) == 1
        assert out["intents"][0]["quantity"] == expected_buy_lots * lot

    # Golden T+1 TieredAccountSnapshot netting & cash_available conservation fixture
    # mirroring `crates/alfars-portfolio/tests/public_api_contract.rs`.
    snap_out = port_oracle.plan_rebalance_from_snapshot_oracle(
        targets=[(11, 0.0, 0.0), (22, 300.0, 4_500.0)],
        cash_available=1_000.0,
        cash_reserved=20_000.0,
        positions={11: port_oracle.SnapshotPositionTier(settled_qty=500.0, sellable_qty=300.0)},
        prices={11: 20.0, 22: 15.0},
        enforce_t1_sell_cap=True,
    )
    assert snap_out["deltas"][0]["sell_capped_by_t1"] is True
    assert snap_out["deltas"][0]["executable_delta"] == -300.0
    assert snap_out["deltas"][1]["executable_delta"] == 300.0
    assert snap_out["sequence"] == [
        {"instrument": 11, "side": "sell", "quantity": 300.0},
        {"instrument": 22, "side": "buy", "quantity": 300.0},
    ]
    assert snap_out["sell_proceeds"] == pytest.approx(6_000.0, abs=1e-12)

    # Verify frozen `cash_reserved` is never spent.
    with pytest.raises(ValueError, match="budget mismatch"):
        port_oracle.plan_rebalance_from_snapshot_oracle(
            targets=[(22, 300.0, 4_500.0)],
            cash_available=1_000.0,
            cash_reserved=20_000.0,
            positions={},
            prices={22: 15.0},
        )


# ---------------------------------------------------------------------------
# ADR-015: Independent Pure-NumPy Execution Simulation Oracle (`alfars-executor`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nav_mode", ["compound", "additive"])
@pytest.mark.parametrize("with_freezes", [False, True])
def test_evaluate_t1_nav_matches_independent_pure_numpy_oracle(
    nav_mode: str, with_freezes: bool
) -> None:
    """Cross-check `alfars.evaluate_t1_nav` against pure-NumPy `t1_backtest_oracle.oracle_t1_nav`."""
    rng = np.random.default_rng(20261215 + (1 if nav_mode == "additive" else 0) + (10 if with_freezes else 0))
    n_dates, n_assets = 25, 8
    raw = rng.uniform(0.0, 1.0, size=(n_dates, n_assets))
    weights = raw / np.sum(raw, axis=1, keepdims=True)
    # Introduce zero-target spans to exercise buy-in failure and full exits.
    weights[5:9, 2] = 0.0
    weights[12:18, 5] = 0.0
    rets = rng.normal(0.0005, 0.015, size=(n_dates, n_assets))
    close_px = 15.0 * np.exp(np.cumsum(rets, axis=0))
    exec_px = close_px * (1.0 + rng.normal(0.0, 0.003, size=(n_dates, n_assets)))

    if with_freezes:
        # Closed suspension freeze while held + buy-in freeze + window-end unclosed freeze.
        exec_px[6:9, 1] = np.nan
        close_px[6:9, 1] = np.nan
        exec_px[14:16, 5] = np.nan
        exec_px[22:, 3] = np.nan

    kwargs = {
        "nav_mode": nav_mode,
        "capital": 125_000.0,
        "buy_fee": 0.0005,
        "sell_fee": 0.0015,
        "buy_slippage": 0.0008,
        "sell_slippage": 0.0012,
    }
    got = al.evaluate_t1_nav(weights, exec_px, close_px, **kwargs)
    exp = exec_oracle.oracle_t1_nav(weights, exec_px, close_px, **kwargs)

    np.testing.assert_allclose(got["ret"], exp["ret"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(got["nav"], exp["nav"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(got["turnover"], exp["turnover"], atol=1e-12, rtol=1e-12)
    assert got["freeze_events"] == exp["freeze_events"]


@pytest.mark.parametrize(
    ("label", "cfg_kwargs", "tol"),
    [
        (
            "continuous_flat_sbb_true",
            {
                "booksize": 100_000.0,
                "lot_size": None,
                "slippage_model": "flat",
                "min_commission": 0.0,
                "sell_before_buy": True,
            },
            1e-11,
        ),
        (
            "continuous_min_comm_sqrt_sbb_false",
            {
                "booksize": 40_000.0,
                "lot_size": None,
                "slippage_model": "sqrt_impact",
                "impact_bps": 20.0,
                "adv_floor": 10_000.0,
                "min_commission": 5.0,
                "sell_before_buy": False,
                "min_trade_delta": 0.02,
            },
            1e-10,
        ),
        (
            "lot_floor_flat",
            {
                "booksize": 150_000.0,
                "lot_size": 100,
                "lot_rounding": "floor",
                "slippage_model": "flat",
                "min_commission": 5.0,
                "sell_before_buy": True,
            },
            1e-10,
        ),
        (
            "lot_nearest_sqrt_sbb_false",
            {
                "booksize": 120_000.0,
                "lot_size": 100,
                "lot_rounding": "nearest",
                "slippage_model": "sqrt_impact",
                "impact_bps": 15.0,
                "adv_floor": 5_000.0,
                "min_commission": 5.0,
                "sell_before_buy": False,
            },
            1e-10,
        ),
        (
            "lot_greedy_topup_min_comm_sqrt",
            {
                "booksize": 85_000.0,
                "lot_size": 100,
                "lot_rounding": "greedy_topup",
                "slippage_model": "sqrt_impact",
                "impact_bps": 18.0,
                "adv_floor": 10_000.0,
                "min_commission": 5.0,
                "sell_before_buy": True,
            },
            1e-10,
        ),
        (
            "signed_lot_multipliers",
            {
                "booksize": 250_000.0,
                "lot_size": 1,
                "lot_rounding": "nearest",
                "slippage_model": "sqrt_impact",
                "impact_bps": 12.0,
                "adv_floor": 20_000.0,
                "min_commission": 5.0,
                "allow_short": True,
                "contract_multipliers": [10.0, 5.0, 2.0, 1.0, 5.0, 10.0],
            },
            1e-10,
        ),
    ],
)
def test_simulate_nav_backtest_matches_independent_pure_numpy_oracle(
    label: str, cfg_kwargs: dict[str, object], tol: float
) -> None:
    """Cross-check `alfars.simulate_nav_backtest` across all settlement regimes against pure-NumPy oracle."""
    rng = np.random.default_rng(20261220 + len(label))
    n_dates, n_assets = 18, 6
    rets = rng.normal(0.0004, 0.016, size=(n_dates, n_assets))
    close_px = np.round(12.0 * np.exp(np.cumsum(rets, axis=0)), 2)
    exec_px = np.round(close_px * (1.0 + rng.normal(0.0, 0.004, size=(n_dates, n_assets))), 2)
    adv = rng.uniform(50_000.0, 500_000.0, size=(n_dates, n_assets))

    if cfg_kwargs.get("allow_short"):
        raw = rng.normal(0.0, 1.0, size=(n_dates, n_assets))
        weights = 0.8 * raw / np.sum(np.abs(raw), axis=1, keepdims=True)
    else:
        raw = rng.uniform(0.0, 1.0, size=(n_dates, n_assets))
        # Rotate sparse subset so sells, buys, full exits, and topups all activate.
        for t in range(n_dates):
            raw[t, (t % n_assets)] = 0.0
        weights = raw / np.sum(raw, axis=1, keepdims=True)

    can_buy = np.ones((n_dates, n_assets), dtype=bool)
    can_sell = np.ones((n_dates, n_assets), dtype=bool)
    can_buy[4, 1] = False  # Limit-up lock
    can_sell[7, 3] = False  # Limit-down lock
    can_buy[10, 2] = False  # Suspension
    can_sell[10, 2] = False
    skip = [t in (6, 13) for t in range(n_dates)]

    common = {
        "buy_fee": 0.0003,
        "sell_fee": 0.0013,
        "buy_slippage": 0.0005,
        "sell_slippage": 0.0005,
        "adv": adv,
        "can_buy": can_buy,
        "can_sell": can_sell,
        "skip_rebalance": skip,
        "warmup_days": 1,
        **cfg_kwargs,
    }
    got = al.simulate_nav_backtest(weights, exec_px, close_px, **common)
    exp = exec_oracle.oracle_simulate_nav_backtest(weights, exec_px, close_px, **common)

    for key in ("nav", "ret", "pnl", "turnover", "cost", "cash_ratio", "realized_weights"):
        np.testing.assert_allclose(got[key], exp[key], atol=tol, rtol=tol, err_msg=f"{label}:{key}")
    np.testing.assert_array_equal(got["active_holdings"], exp["active_holdings"])
    if not cfg_kwargs.get("allow_short"):
        assert float(np.min(got["cash_ratio"])) >= -1e-12


def test_execution_oracle_pit_rates_limits_snapshot_sweep_and_lob_fifo() -> None:
    """Verify standalone CN PIT statutory/limit oracle tables and snapshot/LOB FIFO matching invariants."""
    # 1. All 4 CN A-share statutory regimes (day-before & day-of boundary probes) + CB PIT.
    assert exec_oracle.oracle_cn_ashare_pit_rates("2015-07-31") == pytest.approx((0.0001096, 0.0011096), abs=1e-15)
    assert exec_oracle.oracle_cn_ashare_pit_rates("2015-08-01") == pytest.approx((0.0000887, 0.0010887), abs=1e-15)
    assert exec_oracle.oracle_cn_ashare_pit_rates("2022-04-28") == pytest.approx((0.0000887, 0.0010887), abs=1e-15)
    assert exec_oracle.oracle_cn_ashare_pit_rates("2022-04-29") == pytest.approx((0.0000787, 0.0010787), abs=1e-15)
    assert exec_oracle.oracle_cn_ashare_pit_rates("2023-08-27") == pytest.approx((0.0000787, 0.0010787), abs=1e-15)
    assert exec_oracle.oracle_cn_ashare_pit_rates("2023-08-28") == pytest.approx((0.0000641, 0.0005641), abs=1e-15)
    assert exec_oracle.oracle_cn_cb_pit_rates("2024-01-02") == pytest.approx((0.00004, 0.00004), abs=1e-15)

    # Brokerage-only min_commission never swallows statutory/extra rates.
    assert exec_oracle.oracle_fill_cost(10_000.0, 0.00025, 0.0005641 + 0.0005, 5.0) == pytest.approx(
        15.641, abs=1e-12
    )

    # 2. Board & CB PIT limit bands across historical reform dates.
    assert exec_oracle.oracle_limit_thresholds("600000.SH", "2024-01-02") == (1.098, 0.902)
    assert exec_oracle.oracle_limit_thresholds("688001.SH", "2019-07-22") == (1.198, 0.802)
    assert exec_oracle.oracle_limit_thresholds("300750.SZ", "2020-08-23") == (1.098, 0.902)
    assert exec_oracle.oracle_limit_thresholds("300750.SZ", "2020-08-24") == (1.198, 0.802)
    assert exec_oracle.oracle_limit_thresholds("830799.BJ", "2024-01-02") == (1.298, 0.702)
    assert exec_oracle.oracle_limit_thresholds("110059.SH", "2022-07-31", rule="cn_cb_pit") is None
    assert exec_oracle.oracle_limit_thresholds("110059.SH", "2022-08-01", rule="cn_cb_pit") == (1.198, 0.802)

    # 3. Snapshot sweep: limit-up gating, lot trimming, min_commission cash trimming, and exact bps identity.
    snapshots = [
        {
            "bids": [(9.99, 500.0), (9.98, 500.0)],
            "asks": [(10.01, 250.0), (10.05, 400.0), (11.20, 1_000.0)],
            "limit_up": 11.00,
            "limit_down": 9.00,
        },
        {
            "bids": [(10.00, 500.0)],
            "asks": [(10.02, 300.0), (10.06, 500.0)],
            "limit_up": 11.00,
            "limit_down": 9.00,
        },
    ]
    snap_res = exec_oracle.oracle_snapshot_sweep(
        snapshots,
        "buy",
        850.0,
        exec_field="vwap",
        avail_cash=5_100.0,
        buy_comm_rate=0.00025,
        buy_extra_rate=0.0000641,
        min_commission=5.0,
        lot_size=100.0,
    )
    assert snap_res["filled_qty"] == 500.0  # trimmed to 5 lots to preserve cash >= 0 with 5 RMB floor
    fee = exec_oracle.oracle_fill_cost(snap_res["filled_notional"], 0.00025, 0.0000641, 5.0)
    assert snap_res["filled_notional"] + fee <= 5_100.0 + 1e-10
    assert snap_res["spread_bps"] + snap_res["impact_bps"] == pytest.approx(
        snap_res["total_bps"], abs=1e-11
    )

    # 4. FIFO MBO LimitOrderBook: queue-preserving Modify decrease vs. priority-losing Modify increase & trade-through.
    mbo_stream = [
        {"event_type": "add", "side": "buy", "price": 10.00, "qty": 300.0, "order_id": 1},
        {"event_type": "add", "side": "sell", "price": 10.02, "qty": 100.0, "order_id": 2},
        # Injection occurs at index 2 (first non-Add once book is two-sided).
        # Passive buy ("vwap") rests at 10.00 behind order 1 (300 shares ahead).
        # Modify order 1 downward to 200 preserves its priority ahead of us:
        {"event_type": "modify", "side": "buy", "price": 10.00, "qty": 200.0, "order_id": 1},
        # At-level sell trade of 250 consumes 200 of order 1 and spills 50 into our resting buy!
        {"event_type": "trade", "side": "sell", "price": 10.00, "qty": 250.0, "bid_order_id": 1},
        # Trade-through below 10.00 fills remaining 150 immediately at our 10.00 limit:
        {"event_type": "trade", "side": "sell", "price": 9.99, "qty": 200.0, "bid_order_id": 0},
    ]
    lob_res = exec_oracle.oracle_lob_fifo_replay(
        mbo_stream,
        "buy",
        200.0,
        exec_field="vwap",
        lot_size=100.0,
    )
    assert lob_res["filled_qty"] == 200.0
    assert lob_res["fill_vwap"] == pytest.approx(10.00, abs=1e-12)
    assert lob_res["spread_bps"] + lob_res["impact_bps"] == pytest.approx(
        lob_res["total_bps"], abs=1e-11
    )


# ---------------------------------------------------------------------------
# ADR-016: Independent Pure-NumPy Diagnostics Oracle Alignment (`alfars-diag`)
# ---------------------------------------------------------------------------


def _assert_scalar_or_nan(actual: float, expected: float, *, atol: float, label: str = "") -> None:
    if np.isnan(expected):
        assert np.isnan(actual), f"{label}: expected NaN, got {actual}"
    else:
        assert np.isfinite(actual), f"{label}: expected {expected}, got non-finite {actual}"
        assert abs(float(actual) - float(expected)) <= atol, (
            f"{label}: actual={actual} vs expected={expected} (diff={abs(actual - expected):.3e} > {atol:.3e})"
        )


@pytest.mark.parametrize("lag", [0, 1, 3])
@pytest.mark.parametrize("horizon", [1, 5])
@pytest.mark.parametrize("with_nans_and_ties", [False, True])
def test_evaluate_rank_ic_matches_independent_pure_numpy_oracle(
    lag: int, horizon: int, with_nans_and_ties: bool
) -> None:
    """Cross-check `alfars.evaluate_rank_ic` against pure-NumPy `diag_stats_oracle.oracle_rank_ic_and_hac`."""
    rng = np.random.default_rng(20261230 + lag * 31 + horizon * 7 + int(with_nans_and_ties))
    n_dates, n_assets = 28, 15
    factor = rng.normal(0.0, 1.0, size=(n_dates, n_assets))
    fwd_ret = 0.008 * factor + rng.normal(0.0, 0.025, size=(n_dates, n_assets))

    if with_nans_and_ties:
        # Inject exact ties, signed zero (-0.0 vs +0.0), sparse NaNs, and an unmeasurable day.
        factor[:, 0] = -0.0
        factor[:, 1] = 0.0
        factor[3, 4] = np.nan
        fwd_ret[7, 2] = np.nan
        factor[12, :] = np.nan
        factor[18, 2:] = np.nan  # leaves 2 finite pairs

    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-02", periods=n_dates)]
    oos_start = dates[n_dates // 2]

    got = al.evaluate_rank_ic(
        factor, fwd_ret, lag=lag, horizon=horizon, oos_start=oos_start, dates=dates
    )
    exp = diag_oracle.oracle_rank_ic_and_hac(
        factor, fwd_ret, lag=lag, horizon=horizon, oos_start=oos_start, dates=dates
    )

    _assert_panel_matches(got["daily_ic"], exp["daily_ic"], abs_tol=1e-12)
    assert got["scored_days"] == exp["scored_days"]
    assert got["hac_failure"] == exp["hac_failure"]
    for key in (
        "mean_ic",
        "std_ic",
        "icir",
        "ann_icir",
        "t_stat",
        "t_stat_hac",
        "hac_se",
        "hac_p_value",
        "pos_rate",
        "rank_autocorr_lag1",
    ):
        _assert_scalar_or_nan(got[key], exp[key], atol=1e-12, label=key)
    for split_key in ("is_summary", "oos_summary"):
        assert got[split_key]["days"] == exp[split_key]["days"]
        for metric_key in ("mean_rank_ic", "ann_icir", "win_rate"):
            _assert_scalar_or_nan(
                got[split_key][metric_key],
                exp[split_key][metric_key],
                atol=1e-12,
                label=f"{split_key}.{metric_key}",
            )


@pytest.mark.parametrize("method", ["bh", "by"])
@pytest.mark.parametrize("n_trials", [1, 10, 50])
@pytest.mark.parametrize("n_subperiods", [4, 8])
def test_evaluate_multiple_testing_matches_independent_pure_numpy_oracle(
    method: str, n_trials: int, n_subperiods: int
) -> None:
    """Cross-check `alfars.evaluate_multiple_testing` (FDR, DSR, CSCV-PBO) against pure-NumPy oracle."""
    rng = np.random.default_rng(20261240 + n_trials * 13 + n_subperiods * 5)
    pvals = np.array([0.0005, np.nan, 0.042, 0.015, 0.015, 0.35, np.inf, 0.89], dtype=np.float64)
    # Asymmetric returns with negative skew & excess kurtosis to test non-normal DSR variance.
    rets = rng.normal(0.0011, 0.012, size=140)
    rets[::19] -= 0.035

    # Strategy return matrix (T, N) with non-divisible T to exercise tail-aligned CSCV blocks.
    t_len = n_subperiods * 6 + 3
    n_strats = 5
    strat_mat = rng.normal(0.0002, 0.011, size=(t_len, n_strats))
    strat_mat[:, 2] += 0.0018

    got = al.evaluate_multiple_testing(
        pvalues=pvals,
        method=method,
        returns=rets,
        n_trials=n_trials,
        sr_trials_std_ann=0.75,
        periods_per_year=252.0,
        strategy_returns=strat_mat,
        n_subperiods=n_subperiods,
        max_combos=50,
        seed=17,
    )
    exp_q = diag_oracle.oracle_fdr_bh_by(pvals, method=method)  # type: ignore[arg-type]
    exp_dsr = diag_oracle.oracle_deflated_sharpe_ratio(
        rets, n_trials=n_trials, periods_per_year=252.0, sr_trials_std_ann=0.75
    )
    exp_pbo = diag_oracle.oracle_cscv_pbo(
        strat_mat, n_subperiods=n_subperiods, max_combos=50, seed=17, periods_per_year=252.0
    )

    assert got["fdr_method"] == method
    _assert_panel_matches(got["qvalues"], exp_q, abs_tol=1e-12)

    assert got["dsr"]["n_obs"] == exp_dsr["n_obs"]
    assert got["dsr"]["n_trials"] == exp_dsr["n_trials"]
    for key in ("dsr", "sr_ann", "sr_benchmark_ann", "skew", "excess_kurtosis"):
        _assert_scalar_or_nan(got["dsr"][key], exp_dsr[key], atol=1e-11, label=f"dsr.{key}")

    assert got["pbo"]["n_combos"] == exp_pbo["n_combos"]
    assert got["pbo"]["n_subperiods"] == exp_pbo["n_subperiods"]
    assert got["pbo"]["n_strategies"] == exp_pbo["n_strategies"]
    for key in ("pbo", "logit_median", "logit_mean"):
        _assert_scalar_or_nan(got["pbo"][key], exp_pbo[key], atol=1e-12, label=f"pbo.{key}")


@pytest.mark.parametrize("freq", ["M", "W", "Y"])
@pytest.mark.parametrize("rf_mode", ["none", "scalar", "date_mapping"])
def test_backtest_tearsheet_periodic_matrix_rolling_match_pure_numpy_oracle(
    freq: str, rf_mode: str
) -> None:
    """Cross-check `BacktestResult.{periodic_table, monthly_matrix, rolling_metrics, tearsheet}` vs pure-NumPy oracle."""
    rng = np.random.default_rng(20261250 + len(rf_mode))
    # Cross year boundary (2024-10 to 2025-03) so M, ISO-W, Y, and multi-year matrix are all exercised.
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-10-01", periods=110)]
    bm_rets = rng.normal(0.0003, 0.011, size=len(dates))
    strat_rets = 0.7 * bm_rets + rng.normal(0.0006, 0.008, size=len(dates))
    # Inject a distinct drawdown trough and an unrecovered tail dip.
    strat_rets[30:36] = -0.025
    strat_rets[-4:] = -0.015
    turnover_2way = rng.uniform(0.05, 0.30, size=len(dates))
    cash_ratio = rng.uniform(0.02, 0.32, size=len(dates))
    n_holdings = rng.integers(12, 35, size=len(dates)).astype(np.float64)

    def _bt(rets: np.ndarray, name: str, extra: bool) -> al.BacktestResult:
        nav = np.cumprod(1.0 + rets)
        pnl = np.empty_like(rets)
        pnl[0] = nav[0] - 1.0
        pnl[1:] = nav[1:] - nav[:-1]
        payload: dict[str, object] = {
            "dates": dates,
            "returns": rets.tolist(),
            "nav": nav.tolist(),
            "pnl": pnl.tolist(),
            "turnover": turnover_2way.tolist(),
        }
        if extra:
            payload["cash_ratio"] = cash_ratio.tolist()
            payload["n_holdings"] = n_holdings.tolist()
        return al.BacktestResult(payload, name=name)

    bt = _bt(strat_rets, "strat_oracle", extra=True)
    bm = _bt(bm_rets, "bm_oracle", extra=False)

    if rf_mode == "none":
        rf_arg: object = None
    elif rf_mode == "scalar":
        rf_arg = 0.025
    else:
        rf_arg = {d: 0.00008 + 0.00002 * (i % 4) for i, d in enumerate(dates)}

    # 1. periodic_table (M / W / Y)
    pt_df = bt.periodic_table(freq, benchmark=bm)  # type: ignore[arg-type]
    pt_exp = diag_oracle.oracle_periodic_table(
        dates,
        strat_rets,
        freq=freq,  # type: ignore[arg-type]
        benchmark=bm_rets,
        turnover_1way=0.5 * turnover_2way,
        cash_ratio=cash_ratio,
    )
    assert len(pt_df) == len(pt_exp)
    for row_got, row_exp in zip(pt_df.to_dict(orient="records"), pt_exp, strict=True):
        assert row_got["period"] == row_exp["period"]
        assert int(row_got["n_days"]) == row_exp["n_days"]
        assert row_got["beat_bm"] == row_exp["beat_bm"]
        for col in ("ret", "vol_ann", "mdd", "to_1way_mean", "cash_mean", "bm_ret", "active_ret"):
            _assert_scalar_or_nan(float(row_got[col]), row_exp[col], atol=1e-11, label=f"pt.{col}")

    # 2. monthly_matrix
    mm_df = bt.monthly_matrix()
    mm_exp = diag_oracle.oracle_monthly_matrix(dates, strat_rets)
    assert len(mm_df) == len(mm_exp)
    for row_got, row_exp in zip(mm_df.to_dict(orient="records"), mm_exp, strict=True):
        assert int(row_got["year"]) == row_exp["year"]
        for col in ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "YTD"):
            val_got = float(row_got[col]) if pd.notna(row_got[col]) else float("nan")
            _assert_scalar_or_nan(val_got, row_exp[col], atol=1e-11, label=f"mm.{col}")

    # 3. rolling_metrics
    roll_df = bt.rolling_metrics(window=20, benchmark=bm, rf=rf_arg)  # type: ignore[arg-type]
    roll_exp = diag_oracle.oracle_rolling_metrics(
        dates, strat_rets, window=20, benchmark=bm_rets, rf=rf_arg  # type: ignore[arg-type]
    )
    assert len(roll_df) == len(roll_exp)
    for row_got, row_exp in zip(roll_df.to_dict(orient="records"), roll_exp, strict=True):
        assert row_got["date"] == row_exp["date"]
        for col in ("ret", "vol_ann", "sharpe", "mdd", "active_ret", "ir", "beta"):
            val_got = float(row_got[col]) if pd.notna(row_got[col]) else float("nan")
            _assert_scalar_or_nan(val_got, row_exp[col], atol=1e-11, label=f"roll.{col}")

    # 4. 4-layer PM tearsheet
    ts_got = bt.tearsheet(benchmark=bm, rf=rf_arg, ex_best_days=3, rolling_window=20)  # type: ignore[arg-type]
    ts_exp = diag_oracle.oracle_pm_tearsheet(
        dates,
        strat_rets,
        benchmark=bm_rets,
        rf=rf_arg,  # type: ignore[arg-type]
        turnover_1way=0.5 * turnover_2way,
        cash_ratio=cash_ratio,
        n_holdings=n_holdings,
        ex_best_days=3,
        rolling_window=20,
    )
    assert ts_got["max_losing_months_streak"] == ts_exp["max_losing_months_streak"]
    assert ts_got["max_underwater_days"] == ts_exp["max_underwater_days"]
    assert len(ts_got["top_drawdowns"]) == len(ts_exp["top_drawdowns"])
    for ep_got, ep_exp in zip(ts_got["top_drawdowns"], ts_exp["top_drawdowns"], strict=True):
        assert ep_got["peak_date"] == ep_exp["peak_date"]
        assert ep_got["trough_date"] == ep_exp["trough_date"]
        assert ep_got["recovery_date"] == ep_exp["recovery_date"]
        assert ep_got["duration_days"] == ep_exp["duration_days"]
        _assert_scalar_or_nan(ep_got["depth"], ep_exp["depth"], atol=1e-11, label="dd.depth")

    vr_got = ts_got["vol_regime_active_ret"]
    vr_exp = ts_exp["vol_regime_active_ret"]
    for ck in ("n_low", "n_mid", "n_high"):
        assert vr_got[ck] == vr_exp[ck]
    for vk in ("low", "mid", "high"):
        _assert_scalar_or_nan(vr_got[vk], vr_exp[vk], atol=1e-11, label=f"vol_regime.{vk}")

    scalar_keys = [
        k
        for k in ts_exp
        if k not in ("max_losing_months_streak", "max_underwater_days", "top_drawdowns", "vol_regime_active_ret")
    ]
    for k in scalar_keys:
        _assert_scalar_or_nan(ts_got[k], ts_exp[k], atol=1e-11, label=f"tearsheet.{k}")

    # 5. Strictly causal vol-regime invariance under a 15x future volatility shock.
    bm_shocked = bm_rets.copy()
    bm_shocked[80:] *= 15.0
    reg_base = diag_oracle.oracle_classify_vol_regimes_causal(bm_rets)
    reg_shock = diag_oracle.oracle_classify_vol_regimes_causal(bm_shocked)
    assert reg_base[:80] == reg_shock[:80]


def test_diag_oracle_quantile_decile_geometry_roles_and_mr_bootstrap(tmp_path: Path) -> None:
    """Cross-check quantile bucketing, decile geometry, 7-role classifier, and MR bootstrap oracle."""
    # 1. Cross-check live `lab.backtest_quantiles` decile geometry + MR bootstrap against pure-NumPy oracle.
    parquet_path, date_strs, _symbols, _vwap = _build_synthetic_strat_panel(tmp_path, n_days=45, n_assets=15)
    lab = al.AlfarsLab.from_data_spec(
        al.DataSpec(primary=al.TableSource(parquet_path)),
        cutoff=date_strs[-1],
        data_range=(date_strs[0], date_strs[-1]),
    )
    fac = lab.factor.eval("sig1")
    qr = lab.backtest_quantiles(
        fac,
        groups=3,
        tradable=False,
        mr_bootstrap_reps=100,
        mr_block_len=4.0,
        mr_seed=77,
        return_series=True,
    )
    geom_got = qr["decile_geometry"]["full"]
    dec_gross = [float(qr["deciles_gross"][f"Q{g}"]["ann_return"]) for g in range(1, 4)]
    dec_daily = []
    for g in range(1, 4):
        nav_arr = np.asarray(qr["deciles_gross"][f"Q{g}"]["nav"], dtype=np.float64)
        # Reconstruct daily gross returns from active-window compounded NAV (normalized to 1.0 before active_start).
        prev = np.concatenate(([1.0], nav_arr[:-1]))
        dec_daily.append(nav_arr / prev - 1.0)
    ora_geom = diag_oracle.oracle_quantile_and_mr_bootstrap(
        gross_ann=dec_gross,
        oriented_daily=dec_daily,
        mr_reps=100,
        mr_block_len=4.0,
        mr_seed=77,
    )["geometry"]
    for key in (
        "spearman_mono",
        "linearity_r2",
        "step_pos_rate",
        "spread_gross_ann",
        "top_step_gross_ann",
        "ew_decile_mean_gross_ann",
    ):
        _assert_scalar_or_nan(geom_got[key], ora_geom[key], atol=1e-11, label=f"geom.{key}")
    if ora_geom["long_share"] is not None:
        _assert_scalar_or_nan(geom_got["long_share"], ora_geom["long_share"], atol=1e-11, label="geom.long_share")
        _assert_scalar_or_nan(geom_got["top_gap"], ora_geom["top_gap"], atol=1e-11, label="geom.top_gap")
    assert geom_got["mr_pvalue"] == pytest.approx(ora_geom["mr_pvalue"], abs=1e-12)
    if ora_geom["mr_studentized_pvalue"] is not None:
        assert geom_got["mr_studentized_pvalue"] == pytest.approx(
            ora_geom["mr_studentized_pvalue"], abs=1e-12
        )
    lab.close()

    # 2. Verify all 7 DecileRole branches + FNV-1a/SplitMix64 tie-break + MR bootstrap monotonicity.
    q_dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    q_syms = ["000001.SZ", "000002.SZ", "600000.SH", "600001.SH", "600002.SH"]
    # Exact tie on -0.0 and +0.0 across all assets on day 1 -> deterministic hash partition (sizes 2, 2, 1).
    q_vals = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.0, 0.0, -0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0, 4.0, 5.0],
        ],
        dtype=np.float64,
    )
    asg = diag_oracle.oracle_quantile_and_mr_bootstrap(
        dates=q_dates, values=q_vals, symbols=q_syms, groups=3, warmup=1
    )["assignment"]
    assert sorted(np.bincount(asg["group_of"][1])[1:].tolist()) == [1, 2, 2]
    assert asg["group_of"][2].tolist() == [1, 1, 2, 2, 3]

    # Strongly monotone daily decile returns -> very low MR p-value.
    rng = np.random.default_rng(20261260)
    t_mr = 80
    base_noise = rng.normal(0.0, 0.002, size=(4, t_mr))
    monotone_daily = np.array([base_noise[g] + 0.0025 * g for g in range(4)], dtype=np.float64)
    mr_p, mr_stud_p = diag_oracle.oracle_mr_stationary_bootstrap(
        monotone_daily, reps=250, block_len=5.0, seed=42
    )
    assert mr_p is not None and mr_p < 0.05
    assert mr_stud_p is not None and mr_stud_p < 0.05

    # All 7 role taxonomy branches.
    role_cases = [
        ([0.10, 0.05, 0.00], 0.30, "inverted"),
        ([0.00, 0.05, 0.10], 0.05, "weak"),
        ([0.00, 0.12, 0.08], 0.30, "head_collapse"),
        ([0.02, 0.08, 0.00, 0.09], 0.30, "nonlinear"),
        ([-0.10, 0.02, 0.03, 0.04], 0.30, "short_screen"),
        ([0.00, 0.01, 0.02, 0.15], 0.30, "long_alpha"),
        ([0.00, 0.04, 0.07, 0.10], 0.30, "balanced"),
    ]
    for ga_vec, icir_v, expected_role in role_cases:
        res_role = diag_oracle.oracle_quantile_and_mr_bootstrap(gross_ann=ga_vec, daily_icir=icir_v)["role"]
        assert res_role == expected_role
