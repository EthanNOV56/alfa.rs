"""Decimal regression for T3 square-root impact and fee line items."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

_CASE = Path(__file__).parent / "golden" / "account_backtest_decimal_square_root_real.json"
_CASE_SHA256 = "79bd670c37f23d694c7f6a3be20628d6565d20be9c6ba168268435b2487a2cf2"


def _decimal(value: object) -> Decimal:
    return Decimal(str(value))


def test_account_matrix_square_root_impact_decimal_real_data() -> None:
    raw = _CASE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == _CASE_SHA256
    case = json.loads(raw)
    with localcontext() as context:
        context.prec = 50
        alpha = Decimal(2) / (_decimal(case["span"]) + Decimal(1))
        mean = Decimal(0)
        variance = Decimal(0)
        for raw_return in case["warmup_returns"]:
            value = _decimal(raw_return)
            delta = value - mean
            mean += alpha * delta
            variance = (Decimal(1) - alpha) * (variance + alpha * delta * delta)
        sigma = variance.sqrt()
        participation = _decimal(case["participation"])
        impact_rate = (
            _decimal(case["half_spread_bps"]) / Decimal(10_000)
            + _decimal(case["kappa"]) * sigma * participation.sqrt()
        )
        quantity = _decimal(case["quantity"])
        vwap = _decimal(case["vwap"])
        fill_price = vwap * (Decimal(1) + impact_rate)
        executed_notional = abs(quantity) * fill_price
        commission = max(
            _decimal(case["minimum_commission"]),
            _decimal(case["commission_rate"]) * executed_notional,
        )
        stamp_tax = (
            _decimal(case["sell_stamp_rate"]) * executed_notional if quantity < 0 else Decimal(0)
        )
        impact_cost = abs(quantity) * abs(fill_price - vwap)
        total_cost = commission + _decimal(case["fixed_fee"]) + stamp_tax + impact_cost

    high_precision_tolerance = Decimal("1e-10")
    assert abs(fill_price - _decimal(case["fill_price"])) <= high_precision_tolerance
    assert abs(commission - _decimal(case["commission"])) <= high_precision_tolerance
    assert abs(stamp_tax - _decimal(case["stamp_tax"])) <= high_precision_tolerance
    assert abs(impact_cost - _decimal(case["impact_cost"])) <= high_precision_tolerance
    assert abs(total_cost - _decimal(case["total_cost"])) <= high_precision_tolerance

    alpha_f64 = 2.0 / (float(case["span"]) + 1.0)
    mean_f64 = 0.0
    variance_f64 = 0.0
    for value in map(float, case["warmup_returns"]):
        delta = value - mean_f64
        mean_f64 += alpha_f64 * delta
        variance_f64 = (1.0 - alpha_f64) * (variance_f64 + alpha_f64 * delta * delta)
    impact_rate_f64 = float(case["half_spread_bps"]) / 10_000.0 + float(case["kappa"]) * math.sqrt(
        variance_f64
    ) * math.sqrt(float(case["participation"]))
    fill_price_f64 = float(case["vwap"]) * (1.0 + impact_rate_f64)
    notional_f64 = abs(float(case["quantity"])) * fill_price_f64
    commission_f64 = max(
        float(case["minimum_commission"]), float(case["commission_rate"]) * notional_f64
    )
    stamp_f64 = (
        float(case["sell_stamp_rate"]) * notional_f64 if float(case["quantity"]) < 0.0 else 0.0
    )
    impact_f64 = abs(float(case["quantity"])) * abs(fill_price_f64 - float(case["vwap"]))
    total_f64 = commission_f64 + float(case["fixed_fee"]) + stamp_f64 + impact_f64
    binary_tolerance = 1e-12
    assert abs(fill_price_f64 - float(case["fill_price"])) <= binary_tolerance
    assert abs(commission_f64 - float(case["commission"])) <= binary_tolerance
    assert abs(stamp_f64 - float(case["stamp_tax"])) <= binary_tolerance
    assert abs(impact_f64 - float(case["impact_cost"])) <= binary_tolerance
    assert abs(total_f64 - float(case["total_cost"])) <= binary_tolerance
