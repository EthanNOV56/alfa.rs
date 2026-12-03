"""Pure-factor portfolios on authentic CSI300 observations through the public API."""

from datetime import UTC, datetime

import numpy as np
import pytest
from test_opt_daily_styles import style_lab

import alfars as al


def test_pure_style_portfolios_public_real(tmp_path):
    lab = style_lab(tmp_path)
    lab.set_cutoff(datetime(2026, 9, 30, tzinfo=UTC))
    result = lab.opt.pure_style_portfolios(
        universe="styles_hs300",
        at=datetime(2024, 6, 17, 1, tzinfo=UTC),
        declaration=al.DailyStyleDeclaration(),
        max_task_allocation_bytes=4 * 1024**3,
    )
    styles = result.styles
    assert result.weights.shape == (300, 7)
    assert styles.style_names[3] == "momentum"
    assert styles.asset_keys == sorted(set(styles.asset_keys))
    industry = np.asarray(result.industries)
    d = (industry[:, None] == np.asarray(result.industry_names)[None, :]).astype(float)
    np.testing.assert_allclose(styles.values.T @ result.weights, np.eye(7), atol=1e-9, rtol=0)
    np.testing.assert_allclose(d.T @ result.weights, 0, atol=1e-9, rtol=0)
    np.testing.assert_allclose(result.weights.sum(axis=0), 0, atol=1e-9, rtol=0)
    assert result.max_exposure_error <= 1e-9
    assert result.estimated_allocation_bytes < 4 * 1024**3
    weights = result.weights
    original = weights.copy()
    weights[:] = 0
    np.testing.assert_array_equal(result.weights, original)
    with pytest.raises(TypeError):
        al.PureStylePortfolioReport()
    print(
        {"maximum_exposure_error": result.max_exposure_error, "gross_weights": result.gross_weights}
    )
