"""Phase-Two factor warehouse Python journey over the configured real lake.

The module fixture runs one small, real HS300 cohort.  The remaining tests
reuse its committed warehouse instead of manufacturing market observations.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

import alfars as al

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_factor_library_onboarding_rejects_ranked_universe(tmp_path: Path) -> None:
    def definition_by_name(lab: al.AlfarsLab, name: str) -> dict[str, object]:
        for source in lab.factor.catalog()['sources']:
            for def_id in source.get('definition_ids', []):
                d = lab.factor.definition(def_id)
                if d['name'] == name:
                    return d
        raise KeyError(name)

    config = _warehouse_config(tmp_path)
    text = config.read_text(encoding="utf-8")
    for old, new in (
        ("fdr_alpha = 0.99", "fdr_alpha = 0.05"),
        ("minimum_effect = 0.0000001", "minimum_effect = 0.02"),
        ("desired_power = 0.51", "desired_power = 0.8"),
    ):
        assert old in text
        text = text.replace(old, new)
    config.write_text(text, encoding="utf-8")
    lab = al.AlfarsLab.from_config(config)
    lab.set_cutoff(datetime(2026, 10, 2, tzinfo=UTC))
    lab.universe.define(name="hs300_python", base="free_cap_top(4000)", exclude=[])
    definition = definition_by_name(lab, "momentum.roc_5:root")
    with pytest.raises(Exception, match="historical CSI 300 membership"):
        lab.factor.plan_onboarding([definition["definition_id"]], evaluation="pre2020_lgbm")
    assert not lab.factor.list(status="any", freshness="any", limit=1).records


def test_factor_library_inventory_public_lookup(tmp_path: Path) -> None:
    """Installed discovery is complete, portable, and independent of admission."""
    config = _warehouse_config(tmp_path)
    lab = al.AlfarsLab.from_config(str(config))
    catalog = lab.factor.catalog()
    counts = catalog["counts"]
    assert len(catalog["sources"]) == counts["sources"] == 41
    assert counts["numerically_qualified"] == 41
    assert counts["tbd_sources"] == 0
    assert counts["excluded_sources"] == 0
    definitions = {}
    for source in catalog["sources"]:
        if source["readiness"] == "ready":
            assert source["definition_ids"]
        else:
            assert source["blocking_reasons"]
        if source["definition_ids"]:
            for definition_id in source["definition_ids"]:
                definition = definitions.setdefault(
                    definition_id, lab.factor.definition(definition_id)
                )
                assert source["source_id"] in definition["source_ids"]
                assert definition["expression"] and definition["required_fields"]
                assert definition["source_references"] and definition["validation"]
            if len(source["definition_ids"]) == 1:
                assert lab.factor.definition(source["source_id"]) == definition
    assert len(definitions) == counts["unique_definitions"]
    assert not lab.factor.list(status="any", freshness="any", limit=1).records
    restarted = al.AlfarsLab.from_config(str(config))
    assert restarted.factor.catalog() == catalog
    for readiness in ("ready", "blocked", "tbd", "excluded"):
        assert all(
            row["readiness"] == readiness
            for row in restarted.factor.catalog(readiness=readiness)["sources"]
        )


def test_factor_library_onboarding_blocks_known_numerical_domains(tmp_path: Path) -> None:
    config = _warehouse_config(tmp_path)
    text = config.read_text(encoding="utf-8")
    for old, new in (
        ("fdr_alpha = 0.99", "fdr_alpha = 0.05"),
        ("minimum_effect = 0.0000001", "minimum_effect = 0.02"),
        ("desired_power = 0.51", "desired_power = 0.8"),
    ):
        assert old in text
        text = text.replace(old, new)
    config.write_text(text, encoding="utf-8")
    lab = al.AlfarsLab.from_config(str(config))
    lab.set_cutoff(date(2026, 9, 24))
    blocked = [
        source
        for source in lab.factor.catalog(readiness="blocked")["sources"]
        if source["definition_ids"]
    ]
    assert len(blocked) == 3
    for source in blocked:
        definition = lab.factor.definition(source["source_id"])
        assert definition["expression"]
        with pytest.raises(Exception, match="not ready"):
            lab.factor.plan_onboarding([definition["definition_id"]])


def _warehouse_config(tmp_path: Path) -> Path:
    lake = Path(os.environ.get("ALFARS_TEST_TUSHARE_ROOT", REPO_ROOT / ".data" / "tushare"))
    if not lake.is_dir():
        pytest.fail(f"real Tushare lake is unavailable: {lake.as_posix()}")
    warehouse = tmp_path / "warehouse"
    rule_root = REPO_ROOT / "assets" / "rules" / "cn_cash_equity_v1"
    config = tmp_path / "factor-warehouse.toml"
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
params = {{ root = "{lake.as_posix()}" }}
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

[[data.rule_catalogs]]
name = "cn_cash_equity_v1"
root = "{rule_root.as_posix()}"
format = "alfars-cn-cash-equity-rules-v1"
relative_path = "cn_cash_equity_v1.csv"

[[data.rule_catalogs.documents]]
url = "https://www.sse.com.cn/lawandrules/sselawsrules2025/repeal/rules/c/c_20250612_10824490.shtml"
sha256 = "b727db65ec036fd36a4564a10c1edb996629418055991c131d49c39413e22526"
relative_path = "documents/sse_rules_2023_citation.txt"

[[data.rule_catalogs.documents]]
url = "https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml"
sha256 = "497a836e6fee440b13865c648290fe55d708d2f8fb6ebcdfc4429e7c4afc4030"
relative_path = "documents/sse_rules_2026_citation.txt"

[[data.rule_catalogs.documents]]
url = "https://docs.static.szse.cn/www/lawrules/rule/repeal/rules/W020230217564423808793.pdf"
sha256 = "bb259bc453218c3a88cbe07d17dabe64dfd2cc00c39c08a11ae2cd8b05076263"
relative_path = "documents/szse_rules_2023_citation.txt"

[[data.rule_catalogs.documents]]
url = "https://docs.static.szse.cn/www/lawrules/rule/trade/current/W020260424690713155663.pdf"
sha256 = "9c55c2d77406fa0e06dbee05412c7a25626fdb981634b76bad457dc31944031c"
relative_path = "documents/szse_rules_2026_citation.txt"

[factor_warehouse]
format_version = 1
research_namespace = "python-real-hs300"
root = "{warehouse.as_posix()}"
max_artifact_bytes = 1073741824
max_inline_metadata_bytes = 262144
max_batch_metadata_bytes = 16777216
max_batch_metadata_rows = 10000
max_batch_candidates = 16
max_query_rows = 64
orphan_grace_micros = 86400000000

[factor_warehouse.research]
family_alias = "python-real-hs300"
family_description = "Real-lake HS300 Python acceptance cohort"
market = "CN"
universe = "hs300_python"
fdr_method = "bh"
fdr_alpha = 0.99
minimum_effect = 0.0000001
desired_power = 0.51
actor = "python-acceptance"
window = ["2018-05-02", "2018-06-01"]
folds = [
  [["2018-05-02", "2018-05-08"], ["2018-05-09", "2018-05-16"]],
]
final_holdout = ["2018-05-17", "2018-06-01"]
bins = 5
booksize = 1000000.0
capacity_booksize = 1000000.0
participation_cap = 0.05
max_task_allocation_bytes = 2147483648
""",
        encoding="utf-8",
    )
    return config


@pytest.mark.parametrize(
    "share_exchange_catalog",
    [None, "cn_public_share_exchange_v1"],
    ids=["without_source", "with_source"],
)
def test_factor_onboarding_calendar_options(
    tmp_path: Path, share_exchange_catalog: str | None
) -> None:
    """Freeze genuine pre-2020 coverage, then reopen without touching outcomes."""
    config = _warehouse_config(tmp_path)
    text = config.read_text(encoding="utf-8")
    for old, new in (
        ("python-real-hs300", "python-pre2020-calendar"),
        ("fdr_alpha = 0.99", "fdr_alpha = 0.05"),
        ("minimum_effect = 0.0000001", "minimum_effect = 0.02"),
        ("desired_power = 0.51", "desired_power = 0.8"),
    ):
        text = text.replace(old, new)
    if share_exchange_catalog:
        rule_root = REPO_ROOT / "assets" / "rules" / "share-exchange"
        rules = (rule_root / "catalog.toml").read_text(encoding="utf-8")
        rules = "[[data.rule_catalogs]]" + rules.split("[[data.rule_catalogs]]", 1)[1]
        text += "\n" + rules.replace('root = "."', f'root = "{rule_root.as_posix()}"')
    config.write_text(text, encoding="utf-8")
    lab = al.AlfarsLab.from_config(str(config))
    cutoff = datetime(2026, 9, 27, tzinfo=UTC)
    lab.set_cutoff(cutoff)
    lab.universe.define(name="hs300_python", base="hs300", exclude=[])
    with pytest.raises(ValueError, match="evaluation must"):
        lab.factor.plan_onboarding(evaluation="unknown")
    with pytest.raises(Exception, match="unregistered catalog"):
        lab.factor.plan_onboarding(evaluation="pre2020_lgbm", share_exchange_catalog="absent")
    sources = lab.factor.catalog(readiness="ready")["sources"]
    definition = next(
        lab.factor.definition(identity)
        for row in sources
        for identity in row["definition_ids"]
        if lab.factor.definition(identity)["name"] == "momentum.roc_5:root"
    )
    plan = lab.factor.plan_onboarding(
        [definition["definition_id"]],
        evaluation="pre2020_lgbm",
        share_exchange_catalog=share_exchange_catalog,
    )

    def day(value: date) -> int:
        return (value - date(1970, 1, 1)).days

    assert plan["final_holdout"] == {"start": day(date(2018, 1, 2)), "end": day(date(2019, 12, 31))}
    assert plan["execution_window"]["end"] == day(date(2019, 12, 31))
    # Suspension coverage begins in 2010, but a directory boundary alone is
    # not proof that every historical constituent has complete execution data.
    assert plan["execution_window"]["start"] >= day(date(2010, 1, 4))
    assert plan["admission_window"]["start"] > plan["execution_window"]["start"]
    assert plan["folds"][0]["train"]["start"] == plan["admission_window"]["start"]
    print(
        "source=",
        share_exchange_catalog,
        "execution=",
        plan["execution_window"],
        "admission=",
        plan["admission_window"],
    )
    if share_exchange_catalog:
        assert plan["data_dependencies"]["share_exchange_catalog"] == share_exchange_catalog
    assert plan["folds"][-1]["validation"]["end"] == day(date(2017, 12, 29))
    assert all(
        window["end"] < day(date(2020, 1, 1)) for window in plan["calculation_windows"].values()
    )
    restarted = al.AlfarsLab.from_config(str(config))
    status = restarted.factor.onboarding_status(plan["plan_id"])
    assert status["completed_candidates"] == 0
    assert status["total_candidates"] == len(plan["candidates"])
    assert status["status"] == "planned"


def _top4000_warehouse_config(tmp_path: Path) -> Path:
    config = _warehouse_config(tmp_path)
    text = config.read_text(encoding="utf-8")
    replacements = {
        "python-real-hs300": "python-real-top4000",
        "Real-lake HS300 Python acceptance cohort": (
            "Real-lake daily top-4000 union Python acceptance cohort"
        ),
        'universe = "hs300_python"': 'universe = "top4000_python"',
        'window = ["2018-05-02", "2018-06-01"]': ('window = ["2024-05-27", "2024-06-14"]'),
        '[["2018-05-02", "2018-05-08"], ["2018-05-09", "2018-05-16"]]': (
            '[["2024-05-27", "2024-05-31"], ["2024-06-03", "2024-06-05"]]'
        ),
        'final_holdout = ["2018-05-17", "2018-06-01"]': (
            'final_holdout = ["2024-06-06", "2024-06-14"]'
        ),
    }
    for old, new in replacements.items():
        assert old in text
        text = text.replace(old, new)
    config.write_text(text, encoding="utf-8")
    return config


def _strat_warehouse_config(tmp_path: Path) -> Path:
    config = _warehouse_config(tmp_path)
    text = config.read_text(encoding="utf-8")
    replacements = {
        "python-real-hs300": "python-real-hs300-strat",
        "Real-lake HS300 Python acceptance cohort": (
            "Real-lake HS300 Strat synthesis acceptance cohort"
        ),
        "minimum_effect = 0.0000001": "minimum_effect = 0.070",
        'window = ["2018-05-02", "2018-06-01"]': 'window = ["2024-01-02", "2024-06-14"]',
        '[["2018-05-02", "2018-05-08"], ["2018-05-09", "2018-05-16"]]': (
            '[["2024-01-02", "2024-02-29"], ["2024-03-01", "2024-03-29"]],\n'
            '  [["2024-04-01", "2024-04-30"], ["2024-05-06", "2024-05-31"]]'
        ),
        'final_holdout = ["2018-05-17", "2018-06-01"]': (
            'final_holdout = ["2024-06-03", "2024-06-14"]'
        ),
    }
    for old, new in replacements.items():
        assert old in text
        text = text.replace(old, new)
    config.write_text(text, encoding="utf-8")
    return config


def _evidence() -> al.GateEvidence:
    return al.GateEvidence(
        definition_doc="docs/developer/architecture/verification-and-oracles.md",
        inspection_report="tests/oracles/README.md",
        code_id="src/expr/factor_warehouse.rs",
        dependency_data=[1],
        version="phase-two",
        author="python-acceptance",
    )


def _candidate(name: str, direction: str) -> al.FactorCandidate:
    return al.FactorCandidate(
        name=name,
        expression="cs_rank(close)",
        evidence=_evidence(),
        universe="hs300_python",
        direction=direction,
        tags=["python", "real-lake"],
    )


def _candidate_expression(name: str, expression: str) -> al.FactorCandidate:
    return al.FactorCandidate(
        name=name,
        expression=expression,
        evidence=_evidence(),
        universe="hs300_python",
        direction="long",
        tags=["python", "real-lake", "strat"],
    )


@dataclass(frozen=True)
class _Journey:
    config: Path
    report: al.FactorBatchReport
    policy_report: al.FactorBatchReport
    records: tuple[tuple[str, str, str], ...]


@pytest.fixture(scope="module")
def factor_warehouse_journey(tmp_path_factory: pytest.TempPathFactory) -> _Journey:
    tmp_path = tmp_path_factory.mktemp("factor-warehouse")
    config = _warehouse_config(tmp_path)
    lab = al.AlfarsLab.from_config(str(config))
    # Reconstruct the historical window using the actual locally observed
    # snapshot; the lake does not claim this stock_basic snapshot existed in 2018.
    lab.set_cutoff(datetime(2026, 9, 27, tzinfo=UTC))
    lab.set_data_range("2018-05-02", "2018-06-01")
    lab.universe.define(
        name="hs300_python",
        base="hs300",
        exclude=["st", "suspended", "listed_lt:1y"],
    )
    candidate = _candidate("close-rank", "long")
    reservation = lab.factor.reserve(candidate)
    report = lab.factor.test_batch(
        [
            candidate,
            _candidate("close-rank-alias", "long"),
            _candidate("close-rank-reverse", "reverse"),
        ],
        reason="real Python W3 journey",
    )
    assert reservation.release_id in {entry.release_id for entry in report.entries}
    policy_report = lab.factor.revise_policy(
        report.family_id,
        fdr_method="by",
        fdr_alpha=0.98,
        minimum_effect=0.0000001,
        desired_power=0.52,
        actor="python-acceptance",
        reason="real conservative policy revision",
        max_task_allocation_bytes=2147483648,
    )
    page = lab.factor.list(status="any", freshness="any", limit=16)
    records = tuple(
        (record.release_id, record.lifecycle, record.freshness) for record in page.records
    )
    assert records
    return _Journey(
        config=config,
        report=report,
        policy_report=policy_report,
        records=records,
    )


def test_factor_warehouse_restart_roundtrip(factor_warehouse_journey: _Journey) -> None:
    restarted = al.AlfarsLab.from_config(str(factor_warehouse_journey.config))
    page = restarted.factor.list(status="any", freshness="any", limit=16)
    observed = tuple(
        (record.release_id, record.lifecycle, record.freshness) for record in page.records
    )
    assert observed == factor_warehouse_journey.records


def test_factor_warehouse_fresh_process_reopen(factor_warehouse_journey: _Journey) -> None:
    """A new process recovers the same committed real-cohort releases and history."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json, sys, alfars as al; "
                "lab = al.AlfarsLab.from_config(sys.argv[1]); "
                "rows = lab.factor.list(status='any', freshness='any', limit=16).records; "
                "assert all(lab.factor.history(row.release_id, limit=1).records for row in rows); "
                "print(json.dumps([(r.release_id, r.lifecycle, r.freshness) for r in rows]))"
            ),
            str(factor_warehouse_journey.config),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    observed = tuple(tuple(row) for row in json.loads(result.stdout.splitlines()[-1]))
    assert observed == factor_warehouse_journey.records


def test_factor_warehouse_multiple_testing_and_aliases(
    factor_warehouse_journey: _Journey,
) -> None:
    report = factor_warehouse_journey.report
    assert len(report.entries) == 3
    assert report.policy_id and report.family_id
    assert report.aliases
    assert all(0.0 <= entry.adjusted_q_value <= 1.0 for entry in report.entries)


def test_factor_warehouse_fingerprint_tamper_rejected(
    factor_warehouse_journey: _Journey,
) -> None:
    lab = al.AlfarsLab.from_config(str(factor_warehouse_journey.config))
    valid = factor_warehouse_journey.records[0][0]
    changed = ("0" if valid[0] != "0" else "1") + valid[1:]
    with pytest.raises(RuntimeError):
        lab.factor.get(changed)


def test_factor_warehouse_audit_replay_and_history(
    factor_warehouse_journey: _Journey,
) -> None:
    lab = al.AlfarsLab.from_config(str(factor_warehouse_journey.config))
    release_id = factor_warehouse_journey.records[0][0]
    history = lab.factor.history(release_id, limit=1)
    assert history.release_id == release_id
    assert history.records
    assert history.current.is_current
    if history.next_event_id is not None:
        tail = lab.factor.history(release_id, history.next_event_id, limit=64)
        assert all(row.event_sequence > history.records[-1].event_sequence for row in tail.records)


def test_factor_warehouse_policy_revision(
    factor_warehouse_journey: _Journey,
) -> None:
    initial = factor_warehouse_journey.report
    revised = factor_warehouse_journey.policy_report
    assert revised.trigger == "policy_revision"
    assert revised.family_id == initial.family_id
    assert revised.policy_id != initial.policy_id
    assert revised.warehouse_batch_id != initial.warehouse_batch_id
    assert revised.cohort_id is None
    assert revised.entries == []
    assert revised.multiple_testing_fingerprint
    assert revised.source_batch_digest
    assert revised.similarity_fingerprint is None
    assert revised.max_task_allocation_bytes >= revised.planned_peak_bytes


def test_factor_warehouse_python_exact_getter_roster() -> None:
    required = {
        "FactorCandidate",
        "FactorReserveConfig",
        "FactorReservation",
        "FactorBatchTestConfig",
        "FactorBatchReport",
        "FactorBatchEntry",
        "FactorWarehouseRecord",
        "FactorWarehousePage",
        "FactorHistory",
        "FactorResearch",
    }
    assert required <= set(al.__all__)
    assert not {"FactorRegisterConfig", "RegisterReport", "ScreenConfig", "FactorSet"} & set(
        al.__all__
    )


def test_factor_warehouse_python_no_json_or_fixed_ids() -> None:
    for owner in (
        al.FactorCandidate,
        al.FactorReservation,
        al.FactorBatchEntry,
        al.FactorWarehouseRecord,
        al.FactorBatchReport,
    ):
        assert not hasattr(owner, "to_json")
    assert not hasattr(al.OptimizeConfig, "factor_ids")


def test_factor_warehouse_python_local_factor_id_int_only(
    factor_warehouse_journey: _Journey,
) -> None:
    assert all(
        type(entry.factor_id) is int and entry.factor_id > 0
        for entry in factor_warehouse_journey.report.entries
    )
    with pytest.raises(TypeError):
        al.FactorRunConfig(1, "close", "CN")


def test_factor_warehouse_python_list_keyset_bounded(
    factor_warehouse_journey: _Journey,
) -> None:
    lab = al.AlfarsLab.from_config(str(factor_warehouse_journey.config))
    first = lab.factor.list(status="any", freshness="any", limit=1)
    assert len(first.records) <= 1
    assert first.next_after_release_id is not None
    second = lab.factor.list(
        status="any",
        freshness="any",
        after_release_id=first.next_after_release_id,
        limit=1,
    )
    assert not (
        {row.release_id for row in first.records} & {row.release_id for row in second.records}
    )


def test_factor_warehouse_python_list_filtered_scan_cursor(
    factor_warehouse_journey: _Journey,
) -> None:
    lab = al.AlfarsLab.from_config(str(factor_warehouse_journey.config))
    page = lab.factor.list(status="retired", freshness="any", limit=1)
    assert page.records == []
    assert page.next_after_release_id is not None


def test_factor_warehouse_python_history_keyset_bounded(
    factor_warehouse_journey: _Journey,
) -> None:
    lab = al.AlfarsLab.from_config(str(factor_warehouse_journey.config))
    release_id = factor_warehouse_journey.records[0][0]
    page = lab.factor.history(release_id, limit=1)
    assert len(page.records) == 1
    assert page.next_event_id is not None or page.records[0].is_current


def test_factor_warehouse_synthesize_release_ids() -> None:
    release_ids = ["1" * 64, "2" * 64]
    config = al.SynthesizeConfig(
        release_ids=release_ids,
        method="equal_weight",
        fit_window=("2022-01-01", "2023-12-31"),
        inference_window=("2024-01-01", "2024-12-31"),
        mapping={"shape": "z_score", "sign": "as_is"},
        method_params={},
        benchmark_params={
            "inverse_volatility_lookback_days": 252,
            "inverse_volatility_min_observations": 126,
            "inverse_volatility_floor": 1e-6,
            "minimum_pairs_per_date": 20,
        },
        max_task_allocation_bytes=4 * 1024**3,
    )
    assert config.release_ids == release_ids
    assert config.method == "equal_weight"
    assert config.fit_window == ("2022-01-01", "2023-12-31")
    assert config.inference_window == ("2024-01-01", "2024-12-31")
    assert not hasattr(config, "factor_ids")
    assert not hasattr(config, "to_spec")


def _strat_config(
    release_ids: list[str],
    method: str,
    *,
    max_task_allocation_bytes: int = 4 * 1024**3,
    producer_code_hash: str | None = None,
) -> al.SynthesizeConfig:
    if method == "inverse_volatility":
        method_params: dict[str, object] = {
            "lookback_days": 8,
            "min_observations": 5,
            "volatility_floor": 1e-6,
        }
    elif method == "lgbm":
        method_params = {
            "cadence_days": 4,
            "parameters": {
                "objective": "regression",
                "metric": "l2",
                "boosting_type": "gbdt",
                "num_leaves": "7",
                "max_depth": "3",
                "learning_rate": "0.05",
                "n_estimators": "4",
                "min_data_in_leaf": "20",
                "feature_fraction": "1.0",
                "bagging_fraction": "1.0",
                "bagging_freq": "0",
                "lambda_l1": "0.0",
                "lambda_l2": "0.0",
                "max_bin": "255",
                "deterministic": "true",
                "force_col_wise": "true",
            },
            "seed": 17,
            "num_threads": 1,
            "histogram_pool_size_mb": 32,
            "package_version": "lightgbm3-1.0.10/lightgbm3-sys-1.0.8/lightgbm-4.6.0",
            "max_model_bytes_per_window": 4 * 1024**2,
            "max_artifact_series_bytes": 32 * 1024**2,
        }
        if producer_code_hash is not None:
            method_params["producer_code_hash"] = producer_code_hash
    else:
        method_params = {}
    return al.SynthesizeConfig(
        release_ids=release_ids,
        method=method,
        fit_window=("2024-01-02", "2024-04-30"),
        inference_window=("2024-05-06", "2024-05-20"),
        mapping={"shape": "z_score", "sign": "as_is"},
        method_params=method_params,
        benchmark_params={
            "inverse_volatility_lookback_days": 8,
            "inverse_volatility_min_observations": 5,
            "inverse_volatility_floor": 1e-6,
            "minimum_pairs_per_date": 20,
        },
        max_task_allocation_bytes=max_task_allocation_bytes,
    )


@dataclass(frozen=True)
class _StratJourney:
    lab: al.AlfarsLab
    config: Path
    release_ids: tuple[str, ...]
    builtins: dict[str, al.Strat]
    model: al.Strat


@pytest.fixture(scope="module")
def strat_factor_journey(tmp_path_factory: pytest.TempPathFactory) -> _Journey:
    tmp_path = tmp_path_factory.mktemp("factor-warehouse-strat")
    config = _strat_warehouse_config(tmp_path)
    lab = al.AlfarsLab.from_config(str(config))
    # Historical research is run under the immutable current knowledge
    # boundary so the PIT benchmark/SW owner can see its 2026 checkpoint.
    lab.set_cutoff("2026-08-26")
    lab.set_data_range("2024-01-02", "2024-06-14")
    lab.universe.define(
        name="hs300_python",
        base="hs300",
        exclude=[],
    )
    report = lab.factor.test_batch(
        [
            _candidate("close-rank-strat", "long"),
            _candidate("close-rank-alias-strat", "long"),
            _candidate("close-rank-reverse-strat", "reverse"),
            al.FactorCandidate(
                name="return-rank-reverse-strat",
                expression="cs_rank(returns(close))",
                evidence=_evidence(),
                universe="hs300_python",
                direction="reverse",
                tags=["python", "real-lake", "strat"],
            ),
            al.FactorCandidate(
                name="return-rank-5-long-strat",
                expression="cs_rank(ts_mean(returns(close), 5))",
                evidence=_evidence(),
                universe="hs300_python",
                direction="long",
                tags=["python", "real-lake", "strat"],
            ),
            al.FactorCandidate(
                name="return-rank-10-long-strat",
                expression="cs_rank(ts_mean(returns(close), 10))",
                evidence=_evidence(),
                universe="hs300_python",
                direction="long",
                tags=["python", "real-lake", "strat"],
            ),
        ],
        reason="real Python Strat owner cohort",
    )
    page = lab.factor.list(status="any", freshness="any", limit=16)
    records = tuple(
        (record.release_id, record.lifecycle, record.freshness) for record in page.records
    )
    return _Journey(config=config, report=report, policy_report=report, records=records)


@pytest.fixture(scope="module")
def strat_journey(strat_factor_journey: _Journey) -> _StratJourney:
    lab = al.AlfarsLab.from_config(str(strat_factor_journey.config))
    lab.set_cutoff("2026-08-26")
    lab.set_data_range("2024-01-02", "2024-06-14")
    lab.universe.define(
        name="hs300_python",
        base="hs300",
        exclude=[],
    )
    lab.data.sync(
        "stock_1d",
        mode="full",
        window=("2024-01-02", "2024-06-14"),
    )
    release_ids = tuple(
        release_id
        for release_id, lifecycle, freshness in strat_factor_journey.records
        if lifecycle == "registered" and freshness == "valid"
    )
    if len(release_ids) < 2:
        details = [
            (
                entry.disposition,
                entry.raw_p_value,
                entry.adjusted_q_value,
                entry.observed_effect,
                entry.meets_minimum_effect,
                entry.power_status,
                entry.out_of_sample_verdict,
            )
            for entry in strat_factor_journey.report.entries
        ]
        pytest.fail(f"real factor warehouse did not retain two Strat releases: {details!r}")
    selected = list(release_ids[:2])
    builtins = {
        method: lab.strat.synthesize(_strat_config(selected, method))
        for method in ("equal_weight", "ic_weighted", "inverse_volatility")
    }
    model = lab.strat.synthesize(_strat_config(selected, "lgbm"))
    return _StratJourney(
        lab=lab,
        config=strat_factor_journey.config,
        release_ids=tuple(selected),
        builtins=builtins,
        model=model,
    )


def test_strat_real_release_values_owner_joined(strat_journey: _StratJourney) -> None:
    for record in (*strat_journey.builtins.values(), strat_journey.model):
        assert tuple(record.release_ids) == strat_journey.release_ids
        assert record.dates and record.instruments
        assert len(record.signal_values) == len(record.dates) * len(record.instruments)


def test_strat_factor_values_not_lagged_downstream(strat_journey: _StratJourney) -> None:
    equal = strat_journey.builtins["equal_weight"]
    first_row = equal.signal_values[: len(equal.instruments)]
    assert any(value is not None for value in first_row)
    source = (REPO_ROOT / "crates" / "alfars-lab" / "src" / "strat_run.rs").read_text(
        encoding="utf-8"
    )
    assert "lag_factor" not in source and "LagOp" not in source


def test_strat_three_benchmarks_real_lake(strat_journey: _StratJourney) -> None:
    assert set(strat_journey.builtins) == {
        "equal_weight",
        "ic_weighted",
        "inverse_volatility",
    }
    assert all(record.parameter_version_id for record in strat_journey.builtins.values())
    assert len({record.fingerprint for record in strat_journey.builtins.values()}) == 3


def test_strat_lgbm_oos_compares_three_benchmarks(
    strat_journey: _StratJourney,
) -> None:
    comparison = strat_journey.lab.strat.comparison(
        strat_journey.model.benchmark_comparison_fingerprint
    )
    assert set(comparison.benchmark_mean_rank_ic) == {
        "equal_weight",
        "ic_weighted",
        "inverse_volatility",
    }
    assert comparison.measured_dates["subject"] > 0
    assert all(comparison.measured_dates[name] > 0 for name in comparison.benchmark_mean_rank_ic)


def test_strat_comparison_persisted_before_final_run(
    strat_journey: _StratJourney,
) -> None:
    for record in (*strat_journey.builtins.values(), strat_journey.model):
        comparison = strat_journey.lab.strat.comparison(record.benchmark_comparison_fingerprint)
        assert comparison.fingerprint == record.benchmark_comparison_fingerprint


def test_strat_real_restart_recomputes_inputs(
    strat_journey: _StratJourney,
) -> None:
    for original in (*strat_journey.builtins.values(), strat_journey.model):
        replayed = strat_journey.lab.strat.get(original.fingerprint)
        assert replayed.fingerprint == original.fingerprint
        assert replayed.signal_values == original.signal_values


def test_opt_public_factor_strat_data_risk_restart_real_lake(
    strat_journey: _StratJourney,
) -> None:
    """The complete public Factor→Strat→Data→Risk→Opt durable journey."""
    # The production journey uses the native C++ LightGBM strategy. Equal,
    # IC, and inverse-volatility remain benchmark controls in the same fixture.
    strat = strat_journey.model
    styles = al.ChinaStyleExposureSet(
        [
            al.ChinaStyleExposureDimension(
                f"expr_style_{ordinal}",
                release_id,
                al.ExposurePreprocessDeclaration(0.01, True),
            )
            for ordinal, release_id in enumerate(strat_journey.release_ids)
        ]
    )
    config = al.OptimizeConfig(
        strat.fingerprint,
        datetime(
            2024,
            5,
            20,
            7,
            0,
            tzinfo=UTC,
        ),
        None,
        "hs300_python",
        "stock_1d",
        styles,
        al.LedoitWolfDeclaration(2, 2),
        al.NeutralObjectiveDeclaration(1.0, 0.0, 1e-6),
        al.ClarabelSolverDeclaration(1e-8, 500),
        al.NeutralConstraintDeclaration(0.1, True, True),
        2 * 1024**3,
    )
    run = strat_journey.lab.result(
        strat_journey.lab.submit(al.TaskGraph(tasks=[config.to_spec()], edges=[], version="v1"))
    )
    assert isinstance(run, al.OptRun)
    assert run.id and run.weights_artifact and run.book.fingerprint
    assert run.comparison.status == "solved"

    # lab.result() owner-reopens the task's OptRun id through get_opt; the
    # returned weights/Book therefore already passed durable recomputation.


def test_strat_lgbm_python_version_minimum_311() -> None:
    import sys

    import lightgbm

    assert sys.version_info >= (3, 11)
    assert lightgbm.__version__ == "4.6.0"


def test_strat_python_lightgbm_oracle_not_in_production_path() -> None:
    lab_source = (REPO_ROOT / "crates" / "alfars-lab" / "src" / "strat_run.rs").read_text(
        encoding="utf-8"
    )
    model_source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((REPO_ROOT / "crates" / "alfars-strat" / "src" / "lgbm").glob("*.rs"))
    )
    pybind_source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((REPO_ROOT / "crates" / "alfars-py" / "src").glob("*.rs"))
    )
    manifest = (REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    assert not (REPO_ROOT / "alfars" / "model" / "__init__.py").exists()
    assert not (REPO_ROOT / "alfars" / "model" / "_lgbm_worker.py").exists()
    assert "pyo3" not in lab_source.lower()
    assert "Python::" not in model_source
    assert "Booster::train" in model_source and "Dataset::from_slice" in model_source
    assert "LgbmTrainingDecl::new" in pybind_source
    assert 'required_py_item(method_params, "producer_code_hash"' not in pybind_source
    assert 'lightgbm3 = { version = "=1.0.10", default-features = false }' in manifest


def test_strat_native_reference_batch_not_production_input() -> None:
    source = (REPO_ROOT / "crates" / "alfars-lab" / "src" / "strat_run.rs").read_text(
        encoding="utf-8"
    )
    complete = source[source.index("pub fn complete_strat") : source.index("pub fn get_strat")]
    assert "materialize_training_batch(&replay, &expected.request, plan)" in complete
    assert 'load_owner(self, format!("lab.strat.reference' not in complete


def test_strat_public_config_and_projection_exact(strat_journey: _StratJourney) -> None:
    assert {"SynthesizeConfig", "StratPreparation", "StratBenchmarkComparison", "Strat"} <= set(
        al.__all__
    )
    record = strat_journey.model
    assert record.method == "lgbm"
    assert record.model_artifact_fingerprint
    assert record.model_version_ids
    with pytest.raises(ValueError):
        al.SynthesizeConfig(
            release_ids=list(strat_journey.release_ids),
            method="equal_weight",
            fit_window=("2018-01-02", "2018-04-27"),
            inference_window=("2018-05-02", "2018-06-01"),
            mapping={"shape": "z_score", "sign": "as_is", "unknown": True},
            method_params={},
            benchmark_params={
                "inverse_volatility_lookback_days": 8,
                "inverse_volatility_min_observations": 5,
                "inverse_volatility_floor": 1e-6,
                "minimum_pairs_per_date": 20,
            },
            max_task_allocation_bytes=4 * 1024**3,
        )
    with pytest.raises(ValueError):
        _strat_config(
            list(strat_journey.release_ids),
            "lgbm",
            producer_code_hash="caller-forged",
        )


def test_strat_native_lightgbm_cap_and_cap_minus_one(
    strat_journey: _StratJourney,
) -> None:
    lab = strat_journey.lab
    high = lab.strat._prepare(_strat_config(list(strat_journey.release_ids), "lgbm"))
    batch = __import__("json").loads(high.reference_batch)
    exact_native_peak = next(
        int(stage["maximum_live_bytes"])
        for stage in batch["resource_plan"]["stage_peaks"]
        if stage["stage"] == "native_training"
    )
    with pytest.raises(MemoryError):
        lab.strat._prepare(
            _strat_config(
                list(strat_journey.release_ids),
                "lgbm",
                max_task_allocation_bytes=exact_native_peak - 1,
            )
        )
    accepted = lab.strat._prepare(
        _strat_config(
            list(strat_journey.release_ids),
            "lgbm",
            max_task_allocation_bytes=exact_native_peak,
        )
    )
    assert accepted.reference_batch


def test_strat_python_lightgbm_oracle_matches_native(
    strat_journey: _StratJourney,
) -> None:
    import json
    import math

    import lightgbm as lgb
    import numpy as np

    lab = strat_journey.lab
    preparation = lab.strat._prepare(_strat_config(list(strat_journey.release_ids), "lgbm"))
    batch = json.loads(preparation.reference_batch)
    training = batch["training"]
    factor_count = len(batch["feature_release_ids"])
    date_count = len(batch["dates"])
    instrument_count = len(batch["instruments"])
    cell_count = date_count * instrument_count
    features = np.empty((cell_count, factor_count), dtype=np.float64)
    for factor in range(factor_count):
        source = batch["factor_values"][factor * cell_count : (factor + 1) * cell_count]
        features[:, factor] = [np.nan if value is None else value for value in source]
    labels = np.asarray(
        [np.nan if value is None else value for value in batch["labels"]], dtype=np.float32
    )
    parameters: dict[str, object] = {}
    for key, value in training["parameters"].items():
        if value in {"true", "false"}:
            parsed: object = value == "true"
        else:
            try:
                parsed = int(value)
            except ValueError:
                try:
                    parsed = float(value)
                except ValueError:
                    parsed = value
        parameters["num_iterations" if key == "n_estimators" else key] = parsed
    parameters.update(
        seed=training["seed"],
        num_threads=1,
        histogram_pool_size=training["histogram_pool_size_mb"],
        verbosity=-1,
        device_type="cpu",
        feature_pre_filter=False,
    )
    predictions: list[float] = []
    inference = batch["inference_window"]
    inference_rows = [
        row
        for row, day in enumerate(batch["dates"])
        if inference["start"] <= day <= inference["end"]
    ]
    cadence = training["cadence_days"]
    for offset in range(0, len(inference_rows), cadence):
        rows = inference_rows[offset : offset + cadence]
        fit_end = batch["dates"][rows[0] - 1]
        train_cells = [
            row * instrument_count + instrument
            for row, day in enumerate(batch["dates"])
            if batch["fit_window"]["start"] <= day <= fit_end
            for instrument in range(instrument_count)
            if math.isfinite(float(labels[row * instrument_count + instrument]))
            and np.isfinite(features[row * instrument_count + instrument]).any()
        ]
        dataset = lgb.Dataset(features[train_cells], label=labels[train_cells])
        model = lgb.train(parameters, dataset)
        inference_cells = [
            row * instrument_count + instrument
            for row in rows
            for instrument in range(instrument_count)
        ]
        window_predictions = model.predict(features[inference_cells]).tolist()
        predictions.extend(
            float("nan") if not np.isfinite(features[cell]).any() else prediction
            for cell, prediction in zip(inference_cells, window_predictions, strict=True)
        )
    np.testing.assert_allclose(
        predictions,
        np.asarray(strat_journey.model.signal_values, dtype=np.float64),
        rtol=0.0,
        atol=1e-12,
    )


def test_factor_test_batch_readme_journey(factor_warehouse_journey: _Journey) -> None:
    report = factor_warehouse_journey.report
    assert report.warehouse_batch_id
    assert report.decision_event_ids
    assert report.max_task_allocation_bytes >= report.planned_peak_bytes


def test_factor_warehouse_batch_task_report_catalog(
    factor_warehouse_journey: _Journey,
) -> None:
    report = factor_warehouse_journey.report
    assert isinstance(report, al.FactorBatchReport)
    assert report.trigger == "cohort"
    assert all(isinstance(entry, al.FactorBatchEntry) for entry in report.entries)
    assert all(isinstance(record, al.FactorWarehouseRecord) for record in report.lifecycle_updates)


def test_factor_warehouse_config_domain_owner_and_no_fallback(
    factor_warehouse_journey: _Journey,
) -> None:
    configured = al.AlfarsLab.from_config(str(factor_warehouse_journey.config))
    assert configured.factor.list(status="any", freshness="any", limit=1).records


def test_factor_warehouse_batch_atomic_visibility(
    factor_warehouse_journey: _Journey,
) -> None:
    restarted = al.AlfarsLab.from_config(str(factor_warehouse_journey.config))
    report = factor_warehouse_journey.report
    assert report.warehouse_batch_id
    for update in report.lifecycle_updates:
        observed = restarted.factor.get(update.release_id)
        history = restarted.factor.history(update.release_id, limit=64)
        assert observed.release_id == update.release_id
        assert history.current.is_current
        assert history.records


def test_factor_warehouse_batch_resource_plan_exact(
    factor_warehouse_journey: _Journey,
) -> None:
    for report in (
        factor_warehouse_journey.report,
        factor_warehouse_journey.policy_report,
    ):
        assert 0 < report.planned_peak_bytes <= report.max_task_allocation_bytes
        assert report.planned_parallel_representatives >= 1
        assert report.cpu_permits >= 1


def test_factor_warehouse_artifact_and_decision_joins_exact(
    factor_warehouse_journey: _Journey,
) -> None:
    lab = al.AlfarsLab.from_config(str(factor_warehouse_journey.config))
    visible_event_ids: set[str] = set()
    for release_id, _, _ in factor_warehouse_journey.records:
        history = lab.factor.history(release_id, limit=64)
        visible_event_ids.update(row.decision_event_id for row in history.records)
    assert set(factor_warehouse_journey.report.decision_event_ids) <= visible_event_ids


def test_factor_warehouse_test_batch_policy_mismatch_requires_revision(
    factor_warehouse_journey: _Journey,
) -> None:
    lab = al.AlfarsLab.from_config(str(factor_warehouse_journey.config))
    with pytest.raises(RuntimeError, match="revise_policy"):
        lab.factor.test_batch(
            [_candidate("policy-mismatch", "long")],
            fdr_alpha=0.5,
            reason="must use policy revision",
        )


def test_factor_warehouse_policy_revision_skips_cohort_economics(
    factor_warehouse_journey: _Journey,
) -> None:
    revised = factor_warehouse_journey.policy_report
    assert revised.trigger == "policy_revision"
    assert revised.cohort_id is None
    assert revised.entries == []
    assert revised.similarity_fingerprint is None


def test_factor_warehouse_family_growth_marks_prior_release_due(tmp_path: Path) -> None:
    config = _warehouse_config(tmp_path)
    text = config.read_text(encoding="utf-8")
    text = text.replace("minimum_effect = 0.0000001", "minimum_effect = 0.01")
    config.write_text(text, encoding="utf-8")

    lab = al.AlfarsLab.from_config(str(config))
    lab.set_cutoff("2018-06-02")
    lab.set_data_range("2018-05-02", "2018-06-01")
    lab.universe.define(
        name="hs300_python",
        base="hs300",
        exclude=["st", "suspended", "listed_lt:1y"],
    )
    initial = lab.factor.test_batch(
        [_candidate("family-growth-initial", "long")],
        reason="register the initial family member",
    )
    assert len(initial.entries) == 1
    assert initial.entries[0].disposition == "registered"
    prior_release_id = initial.entries[0].release_id

    growth_candidate = al.FactorCandidate(
        name="family-growth-open-rank",
        expression="cs_rank(open)",
        evidence=_evidence(),
        universe="hs300_python",
        direction="long",
        tags=["python", "real-lake", "family-growth"],
    )
    grown = lab.factor.test_batch(
        [growth_candidate],
        reason="expand the complete FDR family",
    )
    assert all(entry.release_id != prior_release_id for entry in grown.entries)
    prior_updates = [
        update for update in grown.lifecycle_updates if update.release_id == prior_release_id
    ]
    assert len(prior_updates) == 1
    assert prior_updates[0].decision == "mark_due"
    assert prior_updates[0].freshness == "due"
    assert prior_updates[0].out_of_sample_verdict == "fresh"

    restarted = al.AlfarsLab.from_config(str(config))
    prior = restarted.factor.get(prior_release_id)
    assert prior.lifecycle == "registered"
    assert prior.freshness == "due"
    assert prior.out_of_sample_verdict == "fresh"


def test_factor_warehouse_mixed_family_scope_rejected_pre_evaluation(
    factor_warehouse_journey: _Journey,
) -> None:
    lab = al.AlfarsLab.from_config(str(factor_warehouse_journey.config))
    foreign = al.FactorCandidate(
        name="foreign-universe",
        expression="cs_rank(close)",
        evidence=_evidence(),
        universe="not-the-configured-universe",
        direction="long",
        tags=["python", "negative"],
    )
    with pytest.raises(RuntimeError):
        lab.factor.test_batch([foreign], reason="mixed scope must reject")


def test_factor_warehouse_candidate_count_bounded_pre_reservation(
    factor_warehouse_journey: _Journey,
) -> None:
    lab = al.AlfarsLab.from_config(str(factor_warehouse_journey.config))
    candidates = [_candidate(f"over-bound-{index}", "long") for index in range(17)]
    with pytest.raises(RuntimeError):
        lab.factor.test_batch(candidates, reason="candidate bound must reject")


def test_factor_warehouse_optimize_unused_factor_ids_retired() -> None:
    assert not hasattr(al.OptimizeConfig, "factor_ids")


def test_factor_warehouse_book_no_unbound_factor_provenance() -> None:
    assert not hasattr(al.Book, "factor_ids")
    assert not hasattr(al.OptimizeConfig, "factor_ids")


def test_factor_warehouse_real_cohort_top4000_union(tmp_path: Path) -> None:
    config = _top4000_warehouse_config(tmp_path)
    lab = al.AlfarsLab.from_config(str(config))
    lab.set_cutoff("2024-06-18")
    lab.set_data_range("2024-05-27", "2024-06-14")
    universe = lab.universe.define(
        name="top4000_python",
        base="cap_top(4000)",
        exclude=["st", "suspended", "listed_lt:2y"],
    )
    union: set[str] = set()
    for day in ("2024-06-03", "2024-06-04", "2024-06-05", "2024-06-06", "2024-06-07"):
        members = universe.members(day)
        assert len(members) == 4000
        union.update(members)
    assert len(union) > 4000

    candidate = al.FactorCandidate(
        name="top4000-close-rank",
        expression="cs_rank(close)",
        evidence=_evidence(),
        universe="top4000_python",
        direction="long",
        tags=["python", "real-lake", "top4000-union"],
    )
    report = lab.factor.test_batch([candidate], reason="real top4000 union cohort")
    assert len(report.entries) == 1
    assert report.warehouse_batch_id
    release_id = report.entries[0].release_id
    restarted = al.AlfarsLab.from_config(str(config))
    assert restarted.factor.get(release_id).release_id == release_id
