"""Offline risk declarations, configurable styles, `__repr__`, and covariance helper contracts (ADR-012).

Synthetic-data discipline: all return matrices in the offline contract tests below are
explicitly labeled deterministic synthetic mathematical fixtures. Optional local real-lake
smoke tests are strictly gated behind explicit environment-variable availability.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import alfars as al

_ASIA_BARRA7_NAMES = [
    "size",
    "nonlinear_size",
    "beta",
    "momentum",
    "residual_volatility",
    "liquidity",
    "book_to_price",
]


def test_daily_style_declaration_defaults_subsets_timezones_and_validation() -> None:
    # 1. Built-in AsiaBarra7 defaults (7 descriptors + Asia/Shanghai)
    default = al.DailyStyleDeclaration()
    assert default.descriptors == _ASIA_BARRA7_NAMES
    assert default.market_tz == "Asia/Shanghai"
    assert default.beta_lookback_sessions == 252
    assert default.beta_minimum_observations == 50
    assert default.momentum_lookback_sessions == 252
    assert default.momentum_skip_sessions == 21
    assert default.liquidity_sessions == 21
    assert default.winsorize_quantile == pytest.approx(0.01)
    assert not default.verified_suspensions
    assert default.suspension_warmup_sessions == 0
    assert not default.estimate_ipo_momentum
    assert not default.clip_suspended_zero_liquidity

    # 2. Custom descriptor subsets (including reversed [nonlinear_size, size])
    subset = al.DailyStyleDeclaration(descriptors=["momentum", "beta"])
    assert subset.descriptors == ["momentum", "beta"]
    assert subset.market_tz == "Asia/Shanghai"

    reversed_size = al.DailyStyleDeclaration(descriptors=["nonlinear_size", "size"])
    assert reversed_size.descriptors == ["nonlinear_size", "size"]

    # Case-insensitive / whitespace-tolerant descriptor parsing
    trimmed = al.DailyStyleDeclaration(descriptors=[" Size ", "BOOK_TO_PRICE"])
    assert trimmed.descriptors == ["size", "book_to_price"]

    # 3. Custom market_tz parsing and canonical round-tripping
    for raw_tz, expected_tz in [
        ("UTC", "UTC"),
        ("utc", "UTC"),
        ("Asia/Shanghai", "Asia/Shanghai"),
        ("asia_shanghai", "Asia/Shanghai"),
        ("+09:00", "+09:00"),
        ("-05:00", "-05:00"),
        ("UTC+09:00", "+09:00"),
        ("UTC-04:30", "-04:30"),
    ]:
        decl = al.DailyStyleDeclaration(market_tz=raw_tz)
        assert decl.market_tz == expected_tz
        # Round-trip canonical representation cleanly back into constructor
        assert al.DailyStyleDeclaration(market_tz=decl.market_tz).market_tz == expected_tz

    # 4. Fail-closed descriptor, timezone, and lookback rejections
    with pytest.raises(ValueError, match="nonlinear_size"):
        al.DailyStyleDeclaration(descriptors=["nonlinear_size"])
    with pytest.raises(ValueError, match="non-empty"):
        al.DailyStyleDeclaration(descriptors=[])
    with pytest.raises(ValueError, match="duplicate"):
        al.DailyStyleDeclaration(descriptors=["size", "size"])
    with pytest.raises(ValueError, match="unknown style descriptor"):
        al.DailyStyleDeclaration(descriptors=["size", "not_a_descriptor"])
    for bad_tz in ("", "Mars/Olympus", "+24:00", "-24:00", "+09:60", "09:00"):
        with pytest.raises(ValueError):
            al.DailyStyleDeclaration(market_tz=bad_tz)
    with pytest.raises(ValueError):
        al.DailyStyleDeclaration(beta_minimum_observations=2)
    with pytest.raises(ValueError):
        al.DailyStyleDeclaration(beta_lookback_sessions=10, beta_minimum_observations=20)
    with pytest.raises(ValueError):
        al.DailyStyleDeclaration(momentum_lookback_sessions=21, momentum_skip_sessions=21)
    with pytest.raises(ValueError):
        al.DailyStyleDeclaration(winsorize_quantile=0.5)
    with pytest.raises(ValueError):
        al.DailyStyleDeclaration(clip_suspended_zero_liquidity=True, verified_suspensions=False)


def test_ledoit_wolf_and_exposure_preprocess_validation_and_reprs() -> None:
    # 1. LedoitWolfDeclaration construction validation
    lw = al.LedoitWolfDeclaration(60, 20)
    assert lw.lookback_sessions == 60
    assert lw.minimum_observations == 20

    with pytest.raises(ValueError):
        al.LedoitWolfDeclaration(0, 0)
    with pytest.raises(ValueError):
        al.LedoitWolfDeclaration(10, 1)
    with pytest.raises(ValueError):
        al.LedoitWolfDeclaration(10, 20)

    # 2. ExposurePreprocessDeclaration construction validation
    ep_default = al.ExposurePreprocessDeclaration()
    assert ep_default.winsorize_quantile is None
    assert ep_default.standardize is False

    ep_valid = al.ExposurePreprocessDeclaration(0.025, True)
    assert ep_valid.winsorize_quantile == pytest.approx(0.025)
    assert ep_valid.standardize is True

    for bad_q in (0.0, -0.01, 0.5, 0.75, math.nan, math.inf):
        with pytest.raises(ValueError):
            al.ExposurePreprocessDeclaration(bad_q, True)

    # 3. Informative __repr__ across risk declaration classes
    ep_repr = repr(ep_valid)
    assert ep_repr.startswith("ExposurePreprocessDeclaration(")
    assert "winsorize_quantile=0.025" in ep_repr
    assert "standardize=True" in ep_repr

    lw_repr = repr(lw)
    assert lw_repr == "LedoitWolfDeclaration(lookback_sessions=60, minimum_observations=20)"

    ds = al.DailyStyleDeclaration(descriptors=["momentum", "beta"], market_tz="+09:00")
    ds_repr = repr(ds)
    assert ds_repr.startswith("DailyStyleDeclaration(")
    assert "descriptors=['momentum', 'beta']" in ds_repr
    assert "market_tz='+09:00'" in ds_repr

    # Report classes cannot be directly instantiated from Python without lab execution
    with pytest.raises(TypeError):
        al.PureStylePortfolioReport()
    with pytest.raises(TypeError):
        al.DailyStyleReport()


def test_estimate_covariance_happy_and_error_paths() -> None:
    rng = np.random.default_rng(20260315)
    t_rows, n_assets = 32, 4
    rets = rng.normal(0.0002, 0.015, size=(t_rows, n_assets))

    # 1. All 4 supported methods return symmetric (N, N) float64 matrices
    for method, extra in [
        ("ledoit_wolf", {"min_obs": 5}),
        ("ewma", {"min_obs": 5, "halflife": 12.0, "diag_shrink": 0.1}),
        ("sample", {"min_obs": 5}),
        ("diagonal", {"min_obs": 5}),
    ]:
        cov = al.estimate_covariance(rets, method=method, **extra)
        assert isinstance(cov, np.ndarray)
        assert cov.shape == (n_assets, n_assets)
        assert cov.dtype == np.float64
        assert np.all(np.isfinite(cov))
        np.testing.assert_array_equal(cov, cov.T)
        assert np.all(np.diag(cov) > 0.0)

    # Default method is "ledoit_wolf" and accepts Python list-of-lists / non-contiguous slices
    cov_default = al.estimate_covariance(rets)
    cov_explicit = al.estimate_covariance(rets, method="ledoit_wolf", min_obs=2)
    np.testing.assert_array_equal(cov_default, cov_explicit)

    cov_list = al.estimate_covariance(rets.tolist(), method="sample", min_obs=5)
    cov_strided = al.estimate_covariance(rets[::1, :], method="sample", min_obs=5)
    np.testing.assert_allclose(cov_list, cov_strided, atol=1e-15)

    # Diagonal method has exact zero off-diagonals
    cov_diag = al.estimate_covariance(rets, method="diagonal", min_obs=5)
    np.testing.assert_array_equal(cov_diag[~np.eye(n_assets, dtype=bool)], 0.0)

    # NaN-masked staggered inputs succeed on masked estimators
    masked = rets.copy()
    masked[:8, 0] = np.nan
    cov_lw_masked = al.estimate_covariance(masked, method="ledoit_wolf", min_obs=10)
    assert cov_lw_masked.shape == (n_assets, n_assets)
    assert float(np.min(np.linalg.eigvalsh(cov_lw_masked))) > 0.0

    # 2. Error paths fail closed with ValueError
    with pytest.raises(ValueError, match="unknown covariance method"):
        al.estimate_covariance(rets, method="invalid_method")
    with pytest.raises(ValueError, match="2D"):
        al.estimate_covariance(np.array([0.01, 0.02, -0.01]))
    with pytest.raises(ValueError, match="2D"):
        al.estimate_covariance(np.zeros((2, 3, 4)))
    with pytest.raises(ValueError):
        al.estimate_covariance(rets[:3], method="ledoit_wolf", min_obs=10)
    with pytest.raises(ValueError):
        al.estimate_covariance(rets, method="ewma", min_obs=5, halflife=0.0)
    with pytest.raises(ValueError):
        al.estimate_covariance(rets, method="ewma", min_obs=5, diag_shrink=-0.1)
    with pytest.raises(ValueError):
        al.estimate_covariance(np.empty((0, 4)), method="sample")
