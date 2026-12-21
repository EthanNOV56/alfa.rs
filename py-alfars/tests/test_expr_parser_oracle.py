"""Offline differential parser oracle & metamorphic evaluation suite for ``alfars-expr``.

NOTE: All market panels constructed in this file are deterministic synthetic mathematical
fixtures (NOT live market data) designed strictly to verify parser, AST, grammar, and
evaluation-invariance contracts.
"""

from __future__ import annotations

import importlib
import sys
from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

import alfars
from alfars import AlfarsLab
from tests.oracles.expr_parser_oracle import (
    OracleParseError,
    oracle_check_grammar,
    oracle_inline_let_program,
    oracle_parse_to_sexpr,
)

# Canonical operator & field allowlists for differential grammar parity tests.
FULL_TEST_OPERATORS: list[str] = [
    "add",
    "sub",
    "mul",
    "div",
    "pow",
    "power",
    "min",
    "max",
    "neg",
    "abs",
    "sign",
    "log",
    "log10",
    "exp",
    "sqrt",
    "not",
    "gt",
    "ge",
    "lt",
    "le",
    "eq",
    "ne",
    "and",
    "or",
    "where",
    "clip",
    "isnan",
    "isfinite",
    "cs_rank",
    "cs_zscore",
    "cs_winsor",
    "cs_cap_neu",
    "cs_demean",
    "cs_scale",
    "ts_delay",
    "ts_delta",
    "ts_mean",
    "ts_sum",
    "ts_std",
    "ts_max",
    "ts_min",
    "ts_argmax",
    "ts_argmin",
    "ts_correlation",
    "ts_cov",
    "ts_quantile",
    "ts_cumprod",
    "ts_cummax",
    "ts_cummin",
    "sma",
    "ema",
    "ffill",
]

FULL_TEST_FIELDS: list[str] = ["open", "high", "low", "close", "volume", "cap"]


def _make_synthetic_panel_df(n_days: int = 24, n_assets: int = 6) -> tuple[pl.DataFrame, str, str]:
    """Build a deterministic synthetic OHLCV panel (explicitly non-live mathematical fixture)."""
    rng = np.random.default_rng(20260417)
    start = date(2024, 1, 2)
    trading_days: list[date] = []
    cur = start
    while len(trading_days) < n_days:
        if cur.weekday() < 5:
            trading_days.append(cur)
        cur += timedelta(days=1)

    date_strs = [d.strftime("%Y%m%d") for d in trading_days]
    codes = [f"0000{i + 1:02d}.SZ" for i in range(n_assets)]

    base = np.linspace(12.0, 48.0, n_assets)
    close = np.empty((n_days, n_assets), dtype=np.float64)
    open_ = np.empty((n_days, n_assets), dtype=np.float64)
    high = np.empty((n_days, n_assets), dtype=np.float64)
    low = np.empty((n_days, n_assets), dtype=np.float64)
    volume = np.empty((n_days, n_assets), dtype=np.float64)
    cap = np.empty((n_days, n_assets), dtype=np.float64)

    for t in range(n_days):
        drift = 1.0 + 0.015 * np.sin(0.3 * t + np.arange(n_assets))
        noise = rng.normal(0.0, 0.01, size=n_assets)
        close[t] = (base if t == 0 else close[t - 1]) * (drift + noise)
        open_[t] = close[t] * (1.0 + rng.normal(0.0, 0.004, size=n_assets))
        spread = np.abs(rng.normal(0.008, 0.003, size=n_assets))
        high[t] = np.maximum(open_[t], close[t]) * (1.0 + spread)
        low[t] = np.minimum(open_[t], close[t]) * (1.0 - spread)
        volume[t] = 1_000.0 + rng.uniform(50.0, 5_000.0, size=n_assets)
        cap[t] = close[t] * (1_000_000.0 + 250_000.0 * np.arange(n_assets))

    # Inject controlled NaNs to exercise missing-value propagation parity.
    close[4, 1] = np.nan
    open_[7, 3] = np.nan
    volume[10, 0] = np.nan

    df = pl.DataFrame(
        {
            "ts_code": np.repeat(codes, n_days),
            "trade_date": np.tile(date_strs, n_assets),
            "open": open_.T.ravel(),
            "high": high.T.ravel(),
            "low": low.T.ravel(),
            "close": close.T.ravel(),
            "volume": volume.T.ravel(),
            "cap": cap.T.ravel(),
        }
    )
    return df, trading_days[0].isoformat(), trading_days[-1].isoformat()


@pytest.fixture(scope="module")
def synthetic_lab() -> Any:
    """Module-scoped offline synthetic ``AlfarsLab`` fixture (not real market data)."""
    df, start_iso, end_iso = _make_synthetic_panel_df()
    with AlfarsLab.from_dataframe(df) as lab:
        lab.set_cutoff(end_iso)
        lab.set_data_range(start_iso, end_iso)
        yield lab


def _assert_grammar_parity(
    expr: str,
    *,
    operators: list[str] = FULL_TEST_OPERATORS,
    fields: list[str] = FULL_TEST_FIELDS,
    max_depth: int = 12,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rust_res = alfars.validate_mine_grammar(expr, operators, fields, max_depth=max_depth)
    py_res = oracle_check_grammar(
        expr,
        allowed_operators=operators,
        allowed_fields=fields,
        max_depth=max_depth,
    )
    assert rust_res["admitted"] == py_res["admitted"], (
        f"admission mismatch for {expr!r}: rust={rust_res} vs py={py_res}"
    )
    assert rust_res["rejection_reason"] == py_res["error_kind"], (
        f"rejection reason mismatch for {expr!r}: rust={rust_res} vs py={py_res}"
    )
    if rust_res["admitted"]:
        assert rust_res["depth"] == py_res["depth"], (
            f"depth mismatch for {expr!r}: rust={rust_res['depth']} vs py={py_res['depth']}"
        )
        assert rust_res["node_count"] == py_res["node_count"], (
            f"node_count mismatch for {expr!r}: "
            f"rust={rust_res['node_count']} vs py={py_res['node_count']}"
        )
        assert rust_res["operators_used"] == py_res["operators_used"], (
            f"operators_used mismatch for {expr!r}: "
            f"rust={rust_res['operators_used']} vs py={py_res['operators_used']}"
        )
        assert rust_res["fields_used"] == py_res["fields_used"], (
            f"fields_used mismatch for {expr!r}: "
            f"rust={rust_res['fields_used']} vs py={py_res['fields_used']}"
        )
    return rust_res, py_res


# ---------------------------------------------------------------------------
# 1. Hermetic Stdlib-Only Isolation Test
# ---------------------------------------------------------------------------


def test_expr_parser_oracle_hermetic_stdlib_only_under_import_blocker() -> None:
    """Verify ``expr_parser_oracle`` imports and executes using Python stdlib ONLY."""
    blocked = {
        "alfars",
        "numpy",
        "scipy",
        "pandas",
        "polars",
        "pyarrow",
        "statsmodels",
        "sklearn",
        "cvxpy",
        "clarabel",
        "lightgbm",
        "vectorbt",
    }

    class _StrictBlocker:
        def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
            root = fullname.split(".", 1)[0]
            if root in blocked:
                raise ImportError(f"blocked dependency: {fullname}")
            return None

    blocker = _StrictBlocker()
    saved = sys.modules.pop("tests.oracles.expr_parser_oracle", None)
    sys.meta_path.insert(0, blocker)
    try:
        mod = importlib.import_module("tests.oracles.expr_parser_oracle")
        assert mod.oracle_parse_to_sexpr("-close ^ 2") == "(neg (pow (col 1d:close) (lit 2)))"
        checked = mod.oracle_check_grammar(
            "rank(ts_mean(1D:close, 5) - open)",
            allowed_operators=["cs_rank", "ts_mean", "sub"],
            allowed_fields=["close", "open"],
            max_depth=4,
        )
        assert checked["admitted"] is True
        assert checked["depth"] == 4
        assert checked["operators_used"] == ["cs_rank", "sub", "ts_mean"]
        assert checked["fields_used"] == ["close", "open"]
        inlined = mod.oracle_inline_let_program(
            "r = close / open - 1; cs_rank(r) + r",
            known_fields=["close", "open"],
        )
        assert inlined == (
            "add(cs_rank(sub(div(1d:close, 1d:open), 1)), sub(div(1d:close, 1d:open), 1))"
        )
    finally:
        sys.meta_path.remove(blocker)
        if saved is not None:
            sys.modules["tests.oracles.expr_parser_oracle"] = saved


# ---------------------------------------------------------------------------
# 2. Differential Parser Parity: Precedence, Associativity & Structure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expr_a", "expr_b"),
    [
        # Left-associativity of additive, multiplicative, comparison, and logical ops
        ("close - open - high", "(close - open) - high"),
        ("close / open / high", "(close / open) / high"),
        ("close + open + high", "(close + open) + high"),
        ("close * open * high", "(close * open) * high"),
        ("close & open & high", "(close & open) & high"),
        ("close | open | high", "(close | open) | high"),
        # Explicitly parenthesized comparisons & negated comparisons
        ("(close > open) > high", "gt(gt(1d:close, 1d:open), 1d:high)"),
        ("close > (open > high)", "gt(1d:close, gt(1d:open, 1d:high))"),
        ("not(close > open)", "not(gt(1d:close, 1d:open))"),
        ("~(close > open)", "not(gt(1d:close, 1d:open))"),
        ("(not close) > open", "gt(not(1d:close), 1d:open)"),
        ("(~close) > open", "gt(not(1d:close), 1d:open)"),
        ("not(close) > open", "gt(not(1d:close), 1d:open)"),
        ("close > (not open)", "gt(1d:close, not(1d:open))"),
        # Right-associativity of exponentiation `^`
        ("close ^ open ^ high", "close ^ (open ^ high)"),
        ("2 ^ 3 ^ 2", "2 ^ (3 ^ 2)"),
        # Full binary precedence tower: | < & < cmp < +- < */ < ^
        ("close | open & high", "close | (open & high)"),
        ("close or open and high", "close | (open & high)"),
        ("close & open > high", "close & (open > high)"),
        ("close == open & high != low", "(close == open) & (high != low)"),
        ("close + open > high * low", "(close + open) > (high * low)"),
        ("close + open * high - low / volume", "(close + (open * high)) - (low / volume)"),
        ("close * open ^ 2 + high / low ^ 3", "(close * (open ^ 2)) + (high / (low ^ 3))"),
        # Unary `-`, `~`, `not` vs right-associative `^`, `*`, comparisons & logical ops
        ("-close ^ 2", "-(close ^ 2)"),
        ("close ^ -2", "close ^ (-2)"),
        ("close ^ -open ^ 2", "close ^ (-(open ^ 2))"),
        ("-close ^ -open ^ 2", "-(close ^ (-(open ^ 2)))"),
        ("~close ^ 2", "~(close ^ 2)"),
        ("not close ^ 2", "not (close ^ 2)"),
        ("-close * open", "(-close) * open"),
        ("-close > -open", "(-close) > (-open)"),
        ("~close & open", "(~close) & open"),
        ("~close | open", "(~close) | open"),
        ("--close", "neg(neg(close))"),
        ("~~close", "not(not(close))"),
        # Zero-negation folding vs non-zero negative integer/float
        ("-0", "0"),
        ("neg(0)", "0"),
        ("-0.0", "0.0"),
        ("neg(0.0)", "0.0"),
        ("-1", "neg(1)"),
        ("-2.5", "neg(2.5)"),
        # Deeply nested parentheses & scientific notation
        ("((((close))))", "1d:close"),
        ("(((close + open))) * ((high - low))", "(close + open) * (high - low)"),
        ("close + 1e-6", "close + 0.000001"),
        ("close * 2.5E+3", "close * 2500.0"),
        # Frequency prefix normalization
        ("close", "1d:close"),
        ("1D:close", "1d:close"),
        # Conditional `if(cond, then, else)` & variadic logical calls
        ("if(close > open, high, low)", "if(gt(1d:close, 1d:open), 1d:high, 1d:low)"),
        ("and(close, open, high)", "(close & open) & high"),
        ("or(close, open, high)", "(close | open) | high"),
    ],
)
def test_precedence_and_associativity_equivalence_parity(expr_a: str, expr_b: str) -> None:
    """Equivalent precedence/associativity pairs agree in both Rust and Python recursive descent."""
    rust_a, py_a = _assert_grammar_parity(expr_a, max_depth=16)
    rust_b, py_b = _assert_grammar_parity(expr_b, max_depth=16)
    assert rust_a["admitted"] is True and rust_b["admitted"] is True
    assert rust_a["canonical_expression"] == rust_b["canonical_expression"]
    assert py_a["sexpr"] == py_b["sexpr"]


@pytest.mark.parametrize(
    ("expr_a", "expr_b"),
    [
        # Verify non-equivalent groupings remain structurally distinct in BOTH parsers!
        ("close - open - high", "close - (open - high)"),
        ("close / open / high", "close / (open / high)"),
        ("close ^ open ^ high", "(close ^ open) ^ high"),
        ("-close ^ 2", "(-close) ^ 2"),
        ("(close > open) > high", "close > (open > high)"),
        ("not(close > open)", "(not close) > open"),
        ("close | open & high", "(close | open) & high"),
        ("close + open * high", "(close + open) * high"),
        ("close + open + high", "close + (open + high)"),
    ],
)
def test_precedence_and_associativity_distinction_parity(expr_a: str, expr_b: str) -> None:
    """Non-equivalent groupings produce DISTINCT ASTs in both Rust and Python oracle."""
    rust_a, py_a = _assert_grammar_parity(expr_a, max_depth=16)
    rust_b, py_b = _assert_grammar_parity(expr_b, max_depth=16)
    assert rust_a["admitted"] is True and rust_b["admitted"] is True
    assert rust_a["canonical_expression"] != rust_b["canonical_expression"]
    assert py_a["sexpr"] != py_b["sexpr"]


# ---------------------------------------------------------------------------
# 3. Differential Alias & Infix<->Call Canonical Equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("alias_or_infix", "canonical_form"),
    [
        # Infix <-> elementwise call equivalence
        ("close + open", "add(1d:close, 1d:open)"),
        ("close - open", "sub(1d:close, 1d:open)"),
        ("close * open", "mul(1d:close, 1d:open)"),
        ("close / open", "div(1d:close, 1d:open)"),
        ("close ^ 2", "pow(1d:close, 2)"),
        ("close > open", "gt(1d:close, 1d:open)"),
        ("close gt open", "gt(1d:close, 1d:open)"),
        ("close >= open", "ge(1d:close, 1d:open)"),
        ("close ge open", "ge(1d:close, 1d:open)"),
        ("close < open", "lt(1d:close, 1d:open)"),
        ("close lt open", "lt(1d:close, 1d:open)"),
        ("close <= open", "le(1d:close, 1d:open)"),
        ("close le open", "le(1d:close, 1d:open)"),
        ("close == open", "eq(1d:close, 1d:open)"),
        ("close eq open", "eq(1d:close, 1d:open)"),
        ("close != open", "ne(1d:close, 1d:open)"),
        ("close ne open", "ne(1d:close, 1d:open)"),
        ("close & open", "and(1d:close, 1d:open)"),
        ("close and open", "and(1d:close, 1d:open)"),
        ("close | open", "or(1d:close, 1d:open)"),
        ("close or open", "or(1d:close, 1d:open)"),
        ("~close", "not(1d:close)"),
        ("not close", "not(1d:close)"),
        ("-close", "neg(1d:close)"),
        # Operator alias canonicalization
        ("rank(close)", "cs_rank(1d:close)"),
        ("zscore(close)", "cs_zscore(1d:close)"),
        ("winsor(close, 3)", "cs_winsor(1d:close, 3)"),
        ("cap_neu(close, cap)", "cs_cap_neu(1d:close, 1d:cap)"),
        ("delay(close, 5)", "ts_delay(1d:close, 5)"),
        ("highday(high, 10)", "ts_argmax(1d:high, 10)"),
        ("lowday(low, 10)", "ts_argmin(1d:low, 10)"),
        ("ts_corr(close, volume, 10)", "ts_correlation(1d:close, 1d:volume, 10)"),
        ("ts_covariance(close, volume, 10)", "ts_cov(1d:close, 1d:volume, 10)"),
        ("ts_abs(close - open)", "abs(sub(1d:close, 1d:open))"),
        ("ts_log(close)", "log(1d:close)"),
        ("pow1(close, 2)", "power(1d:close, 2)"),
        ("ts_less(open, close)", "min(1d:open, 1d:close)"),
        ("ts_greater(high, close)", "max(1d:high, 1d:close)"),
        ("ts_sma(close, 5, 1)", "sma(1d:close, 5, 1)"),
        ("ts_ema(close, 5)", "ema(1d:close, 5)"),
        ("ts_ffill(close, 2)", "ffill(1d:close, 2)"),
        ("is_nan(close)", "isnan(1d:close)"),
        ("is_finite(close)", "isfinite(1d:close)"),
        ("cumprod(close)", "ts_cumprod(1d:close)"),
        ("cummax(high)", "ts_cummax(1d:high)"),
        ("cummin(low)", "ts_cummin(1d:low)"),
        ("clamp(close, low, high)", "clip(1d:close, 1d:low, 1d:high)"),
        ("if_else(close > open, high, low)", "where(gt(1d:close, 1d:open), 1d:high, 1d:low)"),
    ],
)
def test_alias_and_infix_call_canonical_parity(alias_or_infix: str, canonical_form: str) -> None:
    """Aliases and infix/call forms match across Rust canonicalization, oracle sexpr, and telemetry."""
    rust_a, py_a = _assert_grammar_parity(alias_or_infix, max_depth=12)
    rust_b, py_b = _assert_grammar_parity(canonical_form, max_depth=12)
    assert rust_a["admitted"] is True and rust_b["admitted"] is True
    assert rust_a["canonical_expression"] == rust_b["canonical_expression"]
    assert py_a["sexpr"] == py_b["sexpr"]
    assert oracle_parse_to_sexpr(alias_or_infix) == oracle_parse_to_sexpr(canonical_form)


# ---------------------------------------------------------------------------
# 4. Differential Negative Rejection Matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_expr",
    [
        # Empty / whitespace / comment-only
        "",
        "   \t\n  ",
        "# comment only",
        # Unmatched parentheses
        "(close + open",
        "close + open)",
        "((close + open)",
        "ts_mean(close, 5",
        "()",
        # Trailing tokens & stray delimiters
        "close open",
        "close + open 1",
        "ts_mean(close, 5) close",
        "close, open",
        "ts_mean(close, 5,)",
        # Missing operands & unsupported prefix/infix syntax
        "close +",
        "* close",
        "close * / open",
        "+close",
        "!close",
        "close ? high : low",
        ".5",
        "1d:",
        "2h:close",
        "close @ open",
        # Bindings are rejected in single-expression mining grammar
        "x = close; x + 1",
        # Empty argument lists & arity violations
        "abs()",
        "ts_mean()",
        "add(close)",
        "add(close, open, high)",
        "abs(close, open)",
        "cs_rank(close, 5)",
        "cs_zscore(close, 5)",
        "cs_cap_neu(close)",
        "ts_mean(close)",
        "ts_mean(close, 5, 3, 1)",
        "ts_delay(close, 5, 1)",
        "ts_correlation(close, 5)",
        "where(close > open, high)",
        "if(close > open, high)",
        # Non-positive / non-integer / non-literal rolling windows & out-of-domain params
        "ts_mean(close, 0)",
        "ts_mean(close, -2)",
        "ts_mean(close, 2.5)",
        "ts_mean(close, open)",
        "ts_mean(close, 5, 0)",
        "ts_mean(close, 5, -1)",
        "ts_mean(close, 5, 1.5)",
        "ts_delay(close, 0)",
        "ts_delay(close, -1)",
        "ts_delay(close, 2.5)",
        "ts_quantile(close, 5, 1.5)",
        "ts_quantile(close, 5, -0.1)",
        # Unknown operators
        "totally_unknown_op(close)",
        "foo_bar(close, 5)",
        # Label-only forward-return ops forbidden in causal factor expressions
        "fwd_ret(close, 5)",
        "fwd_ret_c2c(close, 5)",
        "cs_rank(fwd_ret(close, 1))",
        # Ambiguous chained comparisons & unparenthesized logical negation in comparisons
        "close > open > high",
        "close < open <= high",
        "close == open != high",
        "close gt open lt high",
        "not close > open",
        "~close > open",
        "close > not open",
        "close == ~open",
        "~~close >= open",
    ],
)
def test_negative_parse_rejection_parity(bad_expr: str) -> None:
    """Every malformed/invalid expression is rejected as ``parse_error`` by BOTH Rust and oracle."""
    rust_res, py_res = _assert_grammar_parity(bad_expr, max_depth=12)
    assert rust_res["admitted"] is False
    assert rust_res["rejection_reason"] == "parse_error"
    assert py_res["admitted"] is False
    assert py_res["error_kind"] == "parse_error"
    with pytest.raises(OracleParseError):
        oracle_parse_to_sexpr(bad_expr)


def test_grammar_closure_depth_and_rejection_precedence_parity() -> None:
    """Verify exact operator/field closure, depth boundary, and rejection-reason precedence."""
    ops = ["add", "mul", "ts_mean"]
    fields = ["close", "open"]

    # Boundary: depth == max_depth accepted; depth == max_depth + 1 rejected.
    rust_ok, py_ok = _assert_grammar_parity(
        "ts_mean(close + open, 5)", operators=ops, fields=fields, max_depth=3
    )
    assert rust_ok["admitted"] is True and rust_ok["depth"] == 3 and py_ok["depth"] == 3

    rust_deep, py_deep = _assert_grammar_parity(
        "ts_mean(close + open, 5)", operators=ops, fields=fields, max_depth=2
    )
    assert rust_deep["admitted"] is False
    assert rust_deep["rejection_reason"] == "complexity_limit_exceeded"
    assert py_deep["error_kind"] == "complexity_limit_exceeded"

    # Operator not allowed
    rust_op, py_op = _assert_grammar_parity(
        "cs_rank(close)", operators=ops, fields=fields, max_depth=6
    )
    assert rust_op["rejection_reason"] == "operator_not_allowed"
    assert py_op["error_kind"] == "operator_not_allowed"

    # Field not allowed (both bare and 1d-prefixed)
    for expr in ("close + secret_field", "1d:close + 1d:secret_field"):
        rust_f, py_f = _assert_grammar_parity(expr, operators=ops, fields=fields, max_depth=6)
        assert rust_f["rejection_reason"] == "field_not_allowed"
        assert py_f["error_kind"] == "field_not_allowed"

    # Precedence: operator_not_allowed beats field_not_allowed and complexity_limit_exceeded
    rust_p1, py_p1 = _assert_grammar_parity(
        "cs_rank(ts_mean(secret_field + close, 5))",
        operators=ops,
        fields=fields,
        max_depth=1,
    )
    assert rust_p1["rejection_reason"] == "operator_not_allowed"
    assert py_p1["error_kind"] == "operator_not_allowed"

    # Precedence: field_not_allowed beats complexity_limit_exceeded
    rust_p2, py_p2 = _assert_grammar_parity(
        "ts_mean(secret_field + close, 5)",
        operators=ops,
        fields=fields,
        max_depth=1,
    )
    assert rust_p2["rejection_reason"] == "field_not_allowed"
    assert py_p2["error_kind"] == "field_not_allowed"

    # Precedence: parse_error beats everything else
    rust_p3, py_p3 = _assert_grammar_parity(
        "cs_rank(ts_mean(secret_field, 0))",
        operators=ops,
        fields=fields,
        max_depth=1,
    )
    assert rust_p3["rejection_reason"] == "parse_error"
    assert py_p3["error_kind"] == "parse_error"


# ---------------------------------------------------------------------------
# 5. End-to-End Metamorphic, `let`-Program & Batch CSE Evaluation Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variants",
    [
        [
            "rank((close - delay(close, 3)) / delay(close, 3))",
            "cs_rank(div(sub(1d:close, ts_delay(1D:close, 3)), ts_delay(close, 3)))",
            "  cs_rank(\n    ((1d:close - ts_delay(1d:close, 3)))\n    / ts_delay(1d:close, 3)\n  ) # mom3",
        ],
        [
            "zscore(ts_corr(close, volume, 6)) + ts_abs(high - low)",
            "add(cs_zscore(ts_correlation(1d:close, 1d:volume, 6)), abs(sub(1d:high, 1d:low)))",
            "(cs_zscore(ts_correlation(1D:close, 1D:volume, 6))) + (abs((high - low)))",
        ],
        [
            "if_else(close > open & ~isnan(volume), highday(high, 5), lowday(low, 5))",
            "where(and(gt(1d:close, 1d:open), not(isnan(1d:volume))), ts_argmax(1d:high, 5), ts_argmin(1d:low, 5))",
        ],
        [
            "-close ^ 2 + ts_greater(open, low) - ts_less(high, close)",
            "sub(add(neg(pow(1d:close, 2)), max(1d:open, 1d:low)), min(1d:high, 1d:close))",
        ],
    ],
)
def test_metamorphic_invariance_canonical_and_bit_exact_eval(
    synthetic_lab: AlfarsLab,
    variants: list[str],
) -> None:
    """Equivalent surface forms produce identical canonical ASTs, sexprs, and bit-exact matrices."""
    ref_expr = variants[0]
    ref_rust, ref_py = _assert_grammar_parity(ref_expr, max_depth=16)
    ref_vals = synthetic_lab.factor.eval_raw(ref_expr)["values"]

    for variant in variants[1:]:
        var_rust, var_py = _assert_grammar_parity(variant, max_depth=16)
        assert var_rust["canonical_expression"] == ref_rust["canonical_expression"]
        assert var_py["sexpr"] == ref_py["sexpr"]
        var_vals = synthetic_lab.factor.eval_raw(variant)["values"]
        assert np.array_equal(var_vals, ref_vals, equal_nan=True), (
            f"metamorphic eval divergence between {ref_expr!r} and {variant!r}"
        )


@pytest.mark.parametrize(
    "program",
    [
        # Multi-statement SSA program with shared intermediates
        (
            "ret = (close - ts_delay(close, 1)) / ts_delay(close, 1);\n"
            "mu = ts_mean(ret, 5);\n"
            "sd = ts_std(ret, 5);\n"
            "cs_rank((ret - mu) / sd) + cs_zscore(mu)"
        ),
        # Final-assignment implicit result expression + comments + multiline continuation
        (
            "mid = (high + low) / 2 # midpoint\n"
            "spread = (high - low)\n"
            " / mid\n"
            "score = cs_rank(mid) - cs_rank(spread)\n"
        ),
        # Diamond reuse across unary/power/conditional
        "x = close / open - 1;\nsq = x ^ 2;\nif(x > 0, sq + x, -sq - x)",
        # Leading unary minus on a new line starts a fresh statement (not continuation)
        "base = cs_rank(close - open)\n-base",
        # Field-name shadowing: binding `volume` without referencing column `volume`
        "volume = (high - low) / close;\ncs_rank(volume) + ts_mean(volume, 4)",
    ],
)
def test_let_program_differential_eval_parity(synthetic_lab: AlfarsLab, program: str) -> None:
    """Rust ``let`` programs match Python oracle's independently inlined expression bit-for-bit."""
    inlined = oracle_inline_let_program(program, known_fields=FULL_TEST_FIELDS)
    # Inlined expression must also parse cleanly as a single expression with no bindings.
    assert "=" not in inlined
    _ = oracle_parse_to_sexpr(inlined)

    rust_prog_vals = synthetic_lab.factor.eval_raw(program)["values"]
    inlined_vals = synthetic_lab.factor.eval_raw(inlined)["values"]
    assert np.array_equal(rust_prog_vals, inlined_vals, equal_nan=True), (
        f"let-program vs oracle-inlined eval mismatch:\nprogram={program!r}\ninlined={inlined!r}"
    )


@pytest.mark.parametrize(
    ("bad_program", "expected_kind"),
    [
        # Duplicate SSA binding rejected by both Rust and Python oracle
        ("x = close; x = x + 1; x", "ssa_error"),
        # Binding collides with referenced data field
        ("x = close; close = x + 1; close", "ssa_error"),
        # Reserved binding name
        ("if = close + 1; if", "ssa_error"),
        # Undefined variable (not bound and not a panel column)
        ("x = close + 1; x + nonexistent_col", "undefined_var"),
    ],
)
def test_let_program_negative_rejection_parity(
    synthetic_lab: AlfarsLab,
    bad_program: str,
    expected_kind: str,
) -> None:
    """Invalid SSA bindings, collisions, reserved names & undefined vars fail in both engines."""
    with pytest.raises(OracleParseError) as exc_info:
        oracle_inline_let_program(bad_program, known_fields=FULL_TEST_FIELDS)
    assert exc_info.value.kind == expected_kind

    with pytest.raises((alfars.AlfarsError, ValueError, RuntimeError)):
        synthetic_lab.factor.eval_raw(bad_program)


def test_batch_cse_eval_many_raw_bit_exact_parity(synthetic_lab: AlfarsLab) -> None:
    """Multi-factor CSE batch (``eval_many_raw``) matches per-factor ``eval_raw`` bit-for-bit."""
    batch: dict[str, str] = {
        "mom5": "ts_mean(close, 5) / ts_delay(close, 5) - 1",
        "z_mom5": "cs_zscore(ts_mean(close, 5) / ts_delay(close, 5) - 1)",
        "vol_adj": "(close - ts_mean(close, 5)) / ts_std(close, 5)",
        "vol_adj_rank": "rank((close - ts_mean(close, 5)) / ts_std(close, 5))",
        "hl_range": "(high - low) / ts_mean(close, 5)",
        "corr_pv": "ts_corr(close, volume, 6)",
        "corr_pv_canonical": "ts_correlation(1d:close, 1d:volume, 6)",
        "cond_hl": "if(close > ts_mean(close, 5), high - close, close - low)",
        "pow_neg": "-((close / open) ^ 2) + ts_mean(close, 5)",
        "let_shared": "m = ts_mean(close, 5); s = ts_std(close, 5); (close - m) / s + rank(m)",
    }

    batch_res = synthetic_lab.factor.eval_many_raw(batch)
    assert batch_res["succeeded"] == len(batch)
    assert batch_res["failed"] == 0
    assert batch_res["failures"] == {}

    for key, expr in batch.items():
        single = synthetic_lab.factor.eval_raw(expr)
        assert single["dates"] == batch_res["dates"]
        assert single["codes"] == batch_res["codes"]
        assert np.array_equal(batch_res["values"][key], single["values"], equal_nan=True), (
            f"CSE batch mismatch for factor {key!r} ({expr!r})"
        )
