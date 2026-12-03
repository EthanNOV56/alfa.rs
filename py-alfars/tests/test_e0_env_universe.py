"""cr-061 E0 anchors: environment & universe (README §1 · kimi design E0).

Real-lake tests (no synthetic data): the universe organ reads the actual
Tushare lake resolved through the TushareConfig chain. Anchor names follow
the design doc's `# anchors:` block (e0_*).
"""

from __future__ import annotations

import datetime as dt
import math
import os
import sys
from pathlib import Path

import pytest

import alfars as al
from alfars._core import _normalize_date as normalize_date


def test_normalize_date_three_forms() -> None:
    """date | int(YYYYMMDD) | str('YYYY-MM-DD') normalize to one date;
    datetime is a TypeError (date-only territory, cr-061)."""
    assert normalize_date(dt.date(2024, 6, 3)) == dt.date(2024, 6, 3)
    assert normalize_date(20240603) == dt.date(2024, 6, 3)
    assert normalize_date("2024-06-03") == dt.date(2024, 6, 3)
    with pytest.raises(TypeError):
        normalize_date(dt.datetime(2024, 6, 3, 15, 0))  # noqa: DTZ001 — deliberate naive datetime (date-only TypeError)
    with pytest.raises(ValueError):
        normalize_date(999)
    with pytest.raises(ValueError):
        normalize_date("2024/06/03")


def test_e0_epoch_same_cutoff_idempotent() -> None:
    """H1: same-value set_cutoff is idempotent (no generation bump, no
    stain — notebook re-runs are safe); a different value bumps."""
    lab = al.AlfarsLab.from_env()
    assert lab.epoch is None
    lab.set_cutoff("2025-06-30")
    assert lab.epoch.cutoff == "2025-06-30"
    assert lab.epoch.generation == 0
    lab.set_cutoff(dt.date(2025, 6, 30))  # same day, different input form
    lab.set_cutoff(20250630)
    assert lab.epoch.generation == 0, "same-cutoff re-entry must not stain"
    lab.set_cutoff("2025-07-31")
    assert lab.epoch.generation == 1


def test_e0_epoch_mutual_validation() -> None:
    """Epoch window semantics: set_data_range defines the R+PP span
    ([start, cutoff] = R, (cutoff, end] = PP). Three legal shapes and one
    rejected: the canonical R+PP mixed window, the pure-R window
    (end == cutoff, zero PP tail), and the pure-PP window (start == first
    prod day, zero research days — R/PP/P are adjacent by design); a window
    starting strictly after the first prod day is rejected."""
    lab = al.AlfarsLab.from_env()
    lab.set_cutoff("2025-06-30")  # first prod day = 2025-07-01
    # CANONICAL: R = 2020-01-01..2025-06-30, PP = 2025-07-01..2025-09-30.
    lab.set_data_range("2020-01-01", "2025-09-30")
    # Pure R: end == cutoff — a zero-PP research-only window.
    lab.set_data_range("2020-01-01", "2025-06-30")
    # Pure PP: start == first prod day — zero research days, deliberate
    # paper-window shape (lane adjacency ruling).
    lab.set_data_range("2025-07-01", "2025-09-30")
    with pytest.raises(RuntimeError, match="mutual validation"):
        lab.set_data_range("2025-07-02", "2025-12-31")  # gap after boundary


def test_e0_universe_pit_no_lookahead() -> None:
    """A3: PIT membership over the real lake — deterministic at a probed
    trading day, fail-closed beyond the cutoff (LookaheadError, no clamp);
    closed vocabulary; liquidity is an explicit reject (deferred layer)."""
    lab = al.AlfarsLab.from_env()
    lab.set_cutoff("2018-06-02")
    uni = lab.universe.define(
        name="hs300_ex_st", base="hs300", exclude=["st", "suspended", "listed_lt:1y"]
    )
    assert uni.base == "000300.SH"
    m1 = uni.members("2018-06-01")
    m2 = uni.members(20180601)
    assert m1 == m2, "deterministic PIT lookup"
    # Layer-exact at the probed date (300 − 2 ST − 15 suspended − 1 sub-new,
    # recomputed from the lake; the ST layer cross-validated against
    # stock_st in the Rust organ tests).
    assert len(m1) == 282
    with pytest.raises(al.LookaheadError):
        uni.members("2025-12-31")  # beyond cutoff = fail-closed
    with pytest.raises(ValueError, match="trading day"):
        uni.members("2018-06-02")  # Saturday within the epoch
    with pytest.raises(ValueError, match="closed vocabulary"):
        lab.universe.define(name="bad", base="hs300", exclude=["delisted"])
    with pytest.raises(ValueError, match="liquidity"):
        lab.universe.define(name="bad", base="hs300", liquidity="amount_20d > 50m")


def test_e0_universe_define_idempotent_and_anchor() -> None:
    """Identical re-define is idempotent; a different definition under the
    same name is an explicit reject (definitions are named anchors)."""
    lab = al.AlfarsLab.from_env()
    lab.set_cutoff("2018-06-02")
    lab.universe.define(name="u1", base="hs300", exclude=["st"])
    lab.universe.define(name="u1", base="hs300", exclude=["st"])  # idempotent
    with pytest.raises(ValueError, match="named anchors"):
        lab.universe.define(name="u1", base="hs300", exclude=["suspended"])
    with pytest.raises(ValueError, match="not defined"):
        lab.universe.members("nope", "2018-06-01")


def test_e0_data_sync_sugar() -> None:
    """A1: data.sync sugars DataSyncConfig+submit; the submit gate exempts
    DataSync-only graphs from data_range (ingest windows belong to the
    dataset); a non-DataSync submit without data_range still blocks."""
    lab = al.AlfarsLab.from_env()
    lab.set_cutoff("2025-06-30")
    task_id = lab.data.sync("stock_1d_pq", window=("2024-01-01", "2024-01-31"), mode="full")
    assert isinstance(task_id, str) and task_id.startswith("graph-")
    with pytest.raises(RuntimeError, match="data_range"):
        lab.submit(
            al.TaskGraph(
                [
                    al.TaskSpec(
                        id="r1",
                        kind="ReportRun",
                        inputs=["2024-01-01", "2024-01-31"],
                        outputs=["audit-report"],
                        retry=al.RetryPolicy("NonRetryable", 0, 0),
                        depends_on=[],
                    )
                ],
                [],
                "v1",
            )
        )


def test_sugar_delegation_and_exceptions() -> None:
    """The wrapper delegates core verbs one-for-one; the exception family
    exposes AlfarsError as the root with LookaheadError beneath it."""
    lab = al.AlfarsLab.from_env()
    assert hasattr(lab, "submit")
    assert hasattr(lab, "watchdog")
    lab.set_cutoff("2018-06-02")
    lab.universe.define(name="d1", base="hs300", exclude=[])
    with pytest.raises(al.LookaheadError):
        lab.universe.members("d1", "2025-01-06")
    assert issubclass(al.LookaheadError, al.AlfarsError)
    assert issubclass(al.AlfarsError, RuntimeError)


def _quickstart_config(tmp_path: Path) -> Path:
    """The cr-066 quickstart config: NO [instrument] block — the empty
    declaration means whole-table supply; the research axis comes from
    factor.run(universe=) injection."""
    import tomllib  # noqa: F401  (kept: parse check happens at caller)

    repo = Path(__file__).resolve().parent.parent
    root = Path(os.environ.get("ALFARS_TEST_TUSHARE_ROOT", repo / ".data" / "tushare"))
    config = tmp_path / "quickstart.toml"
    config.write_text(
        f"""
version = 1

[env]
scope = "research"

[data]
calendar_source = "tushare_daily"

[data.routes]
"1d" = "stock_1d"

[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{root}" }}
rename = {{ ts_code = "symbol", trade_date = "trade_date", open = "open", close = "close", pre_close = "prev_close", vol = "volume", amount = "amount", adj_factor = "adj_factor" }}
derive = ["vwap"]

[[data.datasets]]
name = "stock_1d"
source = "tushare_daily"
frequency = "1d"

[[data.market_inputs]]
market = "CN"
frequency = "1d"
dataset = "stock_1d"
"""
    )
    return config


def test_quickstart_readme_section1(tmp_path) -> None:
    """killer-registry #13: the README §1 quickstart, universe-driven shape
    (cr-066), against the real lake in one run — from_config (EMPTY
    [instrument] = whole-table supply) → epoch → explicit bounded sync →
    universe define/members → factor.run(universe=) injection (union axis +
    per-day mask + fingerprint) → A/B transplant → session-filter override
    → fail-closed arms."""
    import tomllib

    config = _quickstart_config(tmp_path)
    tomllib.loads(config.read_text())  # parses as valid TOML

    lab = al.AlfarsLab.from_config(str(config))  # empty declaration boots
    lab.set_cutoff("2024-06-14")  # R|PP boundary
    lab.set_data_range("2024-01-01", "2024-12-31")  # R+PP span (test economy;
    # the README narrative keeps the canonical 2019→2026 shape)

    uni = lab.universe.define(  # named PIT universe
        name="liquid4000", base="cap_top(4000)", exclude=["st", "suspended", "listed_lt:2y"]
    )
    members = uni.members("2024-06-03")
    assert len(members) == 4000 and members == sorted(members)

    # Explicit bounded sync — OPTIONAL in the README narrative (on-demand
    # materialization covers a bare run); the test keeps the explicit form
    # to pin the sync verb + the synced-boundary missing semantics.
    task_id = lab.data.sync("stock_1d", mode="full", window=("2024-01-02", "2024-06-14"))
    assert lab.rerun(task_id).state == "Succeeded"

    evidence = al.GateEvidence(
        definition_doc="docs/factor-def.md",
        inspection_report="docs/inspect.md",
        code_id="src/expr/registry.rs",
        dependency_data=[1],
        version="v1",
        author="tester",
    )
    # A realistic multi-step alpha: 20d reversal z-scored in the cross
    # section, volatility-scaled — ts windows + binary elementwise + cs
    # normalization in one expression.
    alpha = (
        "ret = close / ts_delay(close, 20) - 1;"
        "vol = ts_std(close / ts_delay(close, 1) - 1, 60);"
        "rev = cs_zscore(log(1 + ret));"
        "x = rev / (vol + 0.01); x"
    )
    reg = al.FactorRegisterConfig(expression=alpha, evidence=evidence, market="CN")
    report = lab.result(lab.submit(al.TaskGraph(tasks=[reg.to_spec()], edges=[], version="v1")))
    fid = report.factor_id

    def run_factor(universe=None):
        cfg = al.FactorRunConfig(str(fid), alpha, "CN", universe=universe)
        return lab.result(lab.submit(al.TaskGraph(tasks=[cfg.to_spec()], edges=[], version="v1")))

    factor = run_factor("liquid4000")
    # Panel = R side only (cutoff-1us clamp): ~110 trading days.
    assert 100 <= factor.values.shape[0] <= 112, factor.values.shape
    # UNION axis: wider than the per-day member cap (members churn).
    axis_width = factor.values.shape[1]
    assert axis_width > 4000, axis_width
    # Per-day finite values bounded by that day's member count (the mask).
    per_row_finite = [sum(1 for v in row if v == v) for row in factor.values]  # noqa: PLR0124 — finite probe (v == v)
    assert max(per_row_finite) <= 4000, max(per_row_finite)
    # Non-member cells carry NotInUniverse (I-04 fourth state), never a
    # generic Missing.
    flat_missing = [m for row in factor.missing for m in row if m is not None]
    assert any(m == "NotInUniverse" for m in flat_missing)
    # The mask fingerprint rides the record (universe provenance).
    assert factor.mask_fingerprint

    # A/B transplant (robustness workflow): same expression, a second
    # universe — narrower axis, DIFFERENT mask fingerprint (per-record
    # universe provenance; two distinguishable instances).
    lab.universe.define(
        name="hs300_ex_st", base="hs300", exclude=["st", "suspended", "listed_lt:1y"]
    )
    transplanted = run_factor("hs300_ex_st")
    assert 0 < transplanted.values.shape[1] < axis_width
    assert transplanted.mask_fingerprint != factor.mask_fingerprint

    # Session-filter override: a set_universe filter is set; the per-run
    # universe FULLY specifies the run — the axis stays the complete
    # union (never intersected with the session filter).
    lab.set_universe("symbol in ('000001.SZ')")
    overridden = run_factor("liquid4000")
    assert overridden.values.shape[1] == axis_width

    # Fail-closed arms.
    with pytest.raises(ValueError):  # blank universe name at construction
        al.FactorRunConfig(str(fid), alpha, "CN", universe="   ")
    # Unknown-universe / no-supply failures surface at result() with the
    # REAL node reason (cr-066 fail-closed surfacing), not a generic
    # "no report artifact".
    with pytest.raises(RuntimeError, match="no-such-universe"):
        run_factor("no-such-universe")
    with pytest.raises(RuntimeError, match="non-empty instrument supply"):
        run_factor()  # universe=None + empty declaration: no supply

    # Double-pinning arm (§2.2-4): a config WITH a non-empty [instrument]
    # declaration rejects a universe= run — a static subset supply must not
    # double-pin the axis (whole-table is the universe-axis precondition).
    declared_config = tmp_path / "declared.toml"
    declared_config.write_text(
        _quickstart_config(tmp_path)
        .read_text()
        .replace(
            "[data]",
            '[instrument]\nsymbols = ["000001.SZ"]\n\n[data]',
        )
    )
    lab2 = al.AlfarsLab.from_config(str(declared_config))
    lab2.set_cutoff("2024-06-14")
    lab2.set_data_range("2024-01-01", "2024-12-31")
    lab2.universe.define(name="u", base="hs300", exclude=[])
    reg2 = al.FactorRegisterConfig(expression=alpha, evidence=evidence, market="CN")
    fid2 = lab2.result(
        lab2.submit(al.TaskGraph(tasks=[reg2.to_spec()], edges=[], version="v1"))
    ).factor_id
    cfg2 = al.FactorRunConfig(str(fid2), alpha, "CN", universe="u")
    task2 = lab2.submit(al.TaskGraph(tasks=[cfg2.to_spec()], edges=[], version="v1"))
    with pytest.raises(RuntimeError, match="double-pins"):
        lab2.result(task2)


def test_factor_run_cs_rank_members_only_external_recompute(tmp_path) -> None:
    """cr-066 external correctness anchor: cs_rank over the universe
    members, recomputed INDEPENDENTLY from the lake with pyarrow
    (average-tie ranks, (avg-1)/(n-1) normalization), matches the engine
    output row-by-row (multiset equality — rank values are compared
    without column mapping)."""
    config = _quickstart_config(tmp_path)
    lab = al.AlfarsLab.from_config(str(config))
    lab.set_cutoff("2024-06-14")
    lab.set_data_range("2024-05-06", "2024-07-31")  # bounded R window (~30d)
    uni = lab.universe.define(
        name="liquid4000", base="cap_top(4000)", exclude=["st", "suspended", "listed_lt:2y"]
    )
    task_id = lab.data.sync("stock_1d", mode="full", window=("2024-05-06", "2024-06-14"))
    assert lab.rerun(task_id).state == "Succeeded"

    expression = "y = cs_rank(close); y"
    reg = al.FactorRegisterConfig(
        expression=expression,
        evidence=al.GateEvidence(
            definition_doc="docs/factor-def.md",
            inspection_report="docs/inspect.md",
            code_id="src/expr/registry.rs",
            dependency_data=[1],
            version="v1",
            author="tester",
        ),
        market="CN",
    )
    fid = lab.result(
        lab.submit(al.TaskGraph(tasks=[reg.to_spec()], edges=[], version="v1"))
    ).factor_id
    cfg = al.FactorRunConfig(str(fid), expression, "CN", universe="liquid4000")
    factor = lab.result(lab.submit(al.TaskGraph(tasks=[cfg.to_spec()], edges=[], version="v1")))

    # The LAST panel row is the last R day (2024-06-14) — the synced
    # boundary. Recompute that day's ranks from the lake directly.
    import pyarrow.parquet as pq

    day = "20240614"
    root = Path(
        os.environ.get(
            "ALFARS_TEST_TUSHARE_ROOT", Path(__file__).resolve().parent.parent / ".data" / "tushare"
        )
    )
    table = pq.read_table(
        root / "hive" / "daily" / f"trade_date={day}" / f"{day}.parquet",
        columns=["ts_code", "close"],
    )
    closes = {r["ts_code"]: r["close"] for r in table.to_pylist()}
    members = [s for s in uni.members("2024-06-14") if s in closes]
    values = sorted(closes[s] for s in members)
    n = len(values)

    def avg_rank(x):  # average-tie rank, 1-based
        less = sum(1 for v in values if v < x)
        equal = sum(1 for v in values if v == x)
        return less + (equal + 1) / 2

    expected = sorted((avg_rank(closes[s]) - 1) / (n - 1) for s in members)
    row = sorted(v for v in factor.values[-1] if v == v)  # noqa: PLR0124 — finite probe (v == v)
    assert len(row) == len(expected), (len(row), len(expected), n)
    for got, want in zip(row, expected):
        assert abs(got - want) < 1e-12, (got, want)


def test_e0_rank_base_cap_top_4000() -> None:
    """cr-065: the quickstart shape — cap_top(4000) with ST/suspended/
    2y-sub-new excludes (BSE pre-filtered, exclude-first, axis order)."""
    lab = al.AlfarsLab.from_env()
    lab.set_cutoff("2025-06-30")
    uni = lab.universe.define(
        name="liquid4000", base="cap_top(4000)", exclude=["st", "suspended", "listed_lt:2y"]
    )
    members = uni.members("2024-06-03")
    assert len(members) == 4000
    assert members == sorted(members)
    assert all(not m.endswith(".BJ") for m in members)
    # Vocabulary: the parameterized family is accepted end-to-end.
    lab.universe.define(name="lt1", base="cap_top(100)", exclude=["listed_lt:1y"])


# ---------------------------------------------------------------------------
# cr-068 anchors: single-factor test deepening (DiagConfig panel-driven form)
# ---------------------------------------------------------------------------


def _cr068_factor_test_chain(tmp_path):
    """cr-068 shared real-lake chain: cap_top(4000) universe, bounded ~30d R
    window — FactorRun(universe=) -> FactorScreenReport(bins=10) -> DiagRun
    (combined TaskGraph, the DiagRun spec declared first so lab.result
    surfaces the FactorTestReport). Returns (lab, uni, factor, test)."""
    config = _quickstart_config(tmp_path)
    lab = al.AlfarsLab.from_config(str(config))
    lab.set_cutoff("2024-06-14")
    lab.set_data_range("2024-05-06", "2024-07-31")  # bounded R window (~30d)
    uni = lab.universe.define(
        name="liquid4000", base="cap_top(4000)", exclude=["st", "suspended", "listed_lt:2y"]
    )
    # Explicit bounded sync (same shape as the cr-066 anchors).
    task_id = lab.data.sync("stock_1d", mode="full", window=("2024-05-06", "2024-06-14"))
    assert lab.rerun(task_id).state == "Succeeded"

    expression = "y = cs_rank(close); y"
    reg = al.FactorRegisterConfig(
        expression=expression,
        evidence=al.GateEvidence(
            definition_doc="docs/factor-def.md",
            inspection_report="docs/inspect.md",
            code_id="src/expr/registry.rs",
            dependency_data=[1],
            version="v1",
            author="tester",
        ),
        market="CN",
    )
    fid = lab.result(
        lab.submit(al.TaskGraph(tasks=[reg.to_spec()], edges=[], version="v1"))
    ).factor_id
    factor_run = al.FactorRunConfig(str(fid), expression, "CN", universe="liquid4000")
    factor = lab.result(
        lab.submit(al.TaskGraph(tasks=[factor_run.to_spec()], edges=[], version="v1"))
    )
    screen_cfg = al.FactorScreenConfig(
        factor=factor,
        bins=10,
        nav_mode="Compound",
        capital=1.0,
    )
    screen = lab.result(
        lab.submit(al.TaskGraph(tasks=[screen_cfg.to_spec()], edges=[], version="v1"))
    )
    assert isinstance(screen, al.FactorScreenReport)

    backtest_cfg = al.FactorBacktestConfig(
        factor_run=factor_run,
        bins=10,
        booksize=1_000_000.0,
        capacity_booksize=1_000_000.0,
        folds=[
            (
                ("2024-05-06", "2024-05-07"),
                ("2024-05-10", "2024-05-13"),
            )
        ],
        final_holdout=("2024-05-16", "2024-05-17"),
        max_task_allocation_bytes=8_000_000_000,
    )
    diag_spec = al.DiagConfig(
        factor_run=factor_run,
        backtest=backtest_cfg,
        prefilter=screen_cfg,
    ).to_spec()
    combined = al.TaskGraph(
        tasks=[
            diag_spec,
            factor_run.to_spec(),
            backtest_cfg.to_spec(),
            screen_cfg.to_spec(),
        ],
        edges=[],
        version="v1",
    )
    test = lab.result(lab.submit(combined))
    assert isinstance(test, al.FactorTestReport)
    return lab, uni, factor, screen, test


def factor_run_lagged_once_real_data(factor) -> None:
    """External-real-data precondition for every downstream factor test."""
    assert factor.lag_sessions == 1
    assert factor.raw_factor_fingerprint
    assert all(not math.isfinite(value) for value in factor.values[0])


def factor_test_layers_equal_date_real_union_breadth(test) -> None:
    """Give every measured date one vote despite unequal union-axis breadth."""
    layer_evidence = test.layers
    assert layer_evidence["status"] == "evaluated"
    layers = layer_evidence["payload"]["value"]["layers"]
    assert any(
        len({point["observed_count"] for point in layer["dated_label_returns"]}) > 1
        for layer in layers
    )
    for layer in layers:
        dated = layer["dated_label_returns"]
        assert dated
        expected = sum(point["value"] for point in dated) / len(dated)
        measured = layer["mean_label_return"]
        assert measured["status"] == "evaluated"
        assert abs(measured["value"] - expected) <= 1.0e-15


def test_universe_scale_factor_test_real_data(tmp_path) -> None:
    """cr-068 anchor: real-lake cap_top(4000) — FactorRun(universe=) ->
    FactorScreenConfig(bins=10) -> FactorScreenReport -> DiagConfig ->
    FactorTestReport end-to-end; layer count / axis width / member cap /
    IC-series finiteness / screen-section presence invariants."""
    _, _, factor, screen, test = _cr068_factor_test_chain(tmp_path)
    factor_run_lagged_once_real_data(factor)

    # Panel axis = the window member UNION: wider than the per-day cap;
    # per-day finite values bounded by that day's member count (the mask).
    assert factor.values.shape[1] > 4000, factor.values.shape
    per_row_finite = [sum(1 for v in row if v == v) for row in factor.values]  # noqa: PLR0124 — finite probe (v == v)
    assert max(per_row_finite) <= 4000, max(per_row_finite)

    # IC family: non-empty, finite per-day Rank IC series.
    assert test.ic_series
    assert all(math.isfinite(v) for _, v in test.ic_series)
    assert test.ic is not None and math.isfinite(test.ic)
    assert test.ic_positive_ratio is not None

    # The optional T1 artifact is retained as non-controlling evidence; the
    # strict completion and economics come from the CPU T2 artifact.
    assert test.completion == "Complete"
    assert test.economic_summary["status"] == "evaluated"
    assert test.prefilter_fingerprint == screen.deterministic_fingerprint
    assert test.long_short_weight_fingerprint == screen.long_short_weight_fingerprint
    assert len(screen.layers) == 10
    assert math.isfinite(test.ic)

    # Stratified measurement is a dated portfolio-return series: first take
    # each day's equal-weight layer return, then give each measured date one
    # observation in the window mean.  The real union-axis fixture has
    # naturally unequal valid breadth, so this distinguishes the intended
    # statistic from a pooled instrument-day mean.
    factor_test_layers_equal_date_real_union_breadth(test)


def factor_test_rank_ic_same_row_lagged_factor_external_recompute(tmp_path) -> None:
    """CR-073 external correctness anchor: independently recompute each
    strict daily RankIC from real Tushare ``daily.close``/``daily.pre_close``.
    Published factor row d is raw factor row d-1; it is paired with the
    same row's Raw ``close/pre_close - 1`` holding return.  The
    absolute 1e-12 tolerance covers only f64 reassociation; dates, members,
    missingness, and Expr's sole one-session lag are exact."""
    import datetime as dt

    import pyarrow.parquet as pq

    _, uni, factor, screen, test = _cr068_factor_test_chain(tmp_path)
    factor_run_lagged_once_real_data(factor)

    # Expr owns the lag: row zero is unavailable and every later factor row
    # is evaluated against the return on that same published row.
    factor_days = [
        (dt.date(1970, 1, 1) + dt.timedelta(days=int(d))).isoformat() for d in factor.dates
    ]
    engine_ic = dict(test.ic_series)
    assert set(engine_ic) == set(factor_days[1:]), sorted(set(factor_days[1:]) ^ set(engine_ic))
    assert len(screen.instruments) == factor.values.shape[1]
    members_by_day = {day: set(uni.members(day)) for day in factor_days}

    root = Path(
        os.environ.get(
            "ALFARS_TEST_TUSHARE_ROOT", Path(__file__).resolve().parent.parent / ".data" / "tushare"
        )
    )

    def read_day(day_iso: str) -> dict:
        day = day_iso.replace("-", "")
        daily = pq.read_table(
            root / "hive" / "daily" / f"trade_date={day}" / f"{day}.parquet",
            columns=["ts_code", "close", "pre_close"],
        )
        return {r["ts_code"]: r for r in daily.to_pylist()}

    def avg_ranks(xs: list[float]) -> list[float]:
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        ranks = [0.0] * len(xs)
        i = 0
        while i < len(order):
            j = i
            # Match the declared f64 average-rank tie rule: values separated
            # only by sub-1e-12 division roundoff share one economic rank.
            while j + 1 < len(order) and abs(xs[order[j + 1]] - xs[order[i]]) < 1e-12:
                j += 1
            mean_rank = (i + j + 2) / 2  # 1-based average-tie rank
            for k in range(i, j + 1):
                ranks[order[k]] = mean_rank
            i = j + 1
        return ranks

    def pearson(xs: list[float], ys: list[float]) -> float:
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        vx = sum((x - mx) ** 2 for x in xs)
        vy = sum((y - my) ** 2 for y in ys)
        return cov / (vx * vy) ** 0.5

    external_daily: list[tuple[str, float]] = []
    for day_index, day in enumerate(factor_days[1:], start=1):
        factor_day = factor_days[day_index - 1]
        raw_factor_day = read_day(factor_day)
        returns = read_day(day)
        source_members = members_by_day[factor_day]
        target_members = members_by_day[day]
        # Raw factor leg: cs_rank(close) over the prior day's PIT members.
        # Publication onto row d additionally applies row d's participation
        # mask, exactly matching FactorRun's lagged artifact.
        closes = {
            s: raw_factor_day[s]["close"]
            for s in source_members
            if s in raw_factor_day
            and raw_factor_day[s]["close"] is not None
            and raw_factor_day[s]["close"] == raw_factor_day[s]["close"]  # NaN guard
        }
        ranked = sorted(closes.values())
        n = len(ranked)

        def cs_rank(x: float, *, ranked=ranked, n=n) -> float:
            less = sum(1 for v in ranked if v < x)
            equal = sum(1 for v in ranked if v == x)
            return (less + (equal + 1) / 2 - 1) / (n - 1)

        factor_row = factor.values[day_index]
        engine_factor = {
            symbol: value
            for symbol, value in zip(screen.instruments, factor_row)
            if value == value  # noqa: PLR0124 — NaN guard
        }
        expected_symbols = set(closes) & target_members
        assert set(engine_factor) == expected_symbols, (
            day,
            sorted(expected_symbols - set(engine_factor)),
            sorted(set(engine_factor) - expected_symbols),
        )
        for symbol in expected_symbols:
            close = closes[symbol]
            assert abs(engine_factor[symbol] - cs_rank(close)) < 1e-12, symbol

        # Return leg: same-row Raw close over ex-right pre_close.
        pairs_f: list[float] = []
        pairs_r: list[float] = []
        for s in expected_symbols:
            close = closes[s]
            row = returns.get(s)
            if row is None:
                continue
            return_close = row["close"]
            prev_close = row["pre_close"]
            if return_close is None or prev_close is None:
                continue
            if not math.isfinite(return_close) or not math.isfinite(prev_close):
                continue
            if return_close <= 0.0 or prev_close <= 0.0:
                continue
            r = return_close / prev_close - 1.0
            pairs_f.append(cs_rank(close))
            pairs_r.append(r)
        assert len(pairs_f) >= 2, f"{day}: recomputation found < 2 pairs"
        expected = pearson(avg_ranks(pairs_f), avg_ranks(pairs_r))
        got = engine_ic[day]
        assert abs(got - expected) < 1e-12, (day, got, expected)
        external_daily.append((day, expected))

    expected_cumulative: list[tuple[str, float]] = []
    cumulative = 0.0
    for day, value in external_daily:
        cumulative += value
        expected_cumulative.append((day, cumulative))
    got_cumulative = test.cumulative_rank_ic_series
    assert [day for day, _ in got_cumulative] == [day for day, _ in expected_cumulative]
    cumulative_tolerance = len(external_daily) * 1e-12 + (
        64
        * len(external_daily)
        * sys.float_info.epsilon
        * max(1.0, sum(abs(value) for _, value in external_daily))
    )
    for got, expected in zip(got_cumulative, expected_cumulative):
        assert abs(got[1] - expected[1]) <= cumulative_tolerance, (got, expected)


def test_factor_test_panel_rank_ic_external_recompute(tmp_path) -> None:
    """Retained public anchor name; CR-073 owns the same-row oracle."""
    factor_test_rank_ic_same_row_lagged_factor_external_recompute(tmp_path)


def factor_test_cumulative_rank_ic_external_recompute(tmp_path) -> None:
    """Named CR-072b/073 helper: replay the daily oracle and measured fold."""
    factor_test_rank_ic_same_row_lagged_factor_external_recompute(tmp_path)


def test_factor_test_cumulative_rank_ic_external_recompute(tmp_path) -> None:
    factor_test_cumulative_rank_ic_external_recompute(tmp_path)
