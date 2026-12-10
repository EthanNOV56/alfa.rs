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
