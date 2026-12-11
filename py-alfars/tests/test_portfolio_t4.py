"""Python contract coverage for the owner-backed Portfolio T4 surface.

The input Books come from the accepted real-lake Factor -> native-LightGBM
Strat -> official-Clarabel Opt fixture.  They prove that the public
``PortfolioConfig`` accepts committed Opt owners and emits its canonical task
envelope.  They are not common-date evidence for the available 2017/2025 tick
corpus, so this module deliberately does not submit a valid PortfolioRun or
claim live execution results.  That runtime journey is deferred to the
common-date owner/tick-fixture boundary in ``DEBT-094``; synthetic data, date
relabeling/projection, and lower Factor-admission policy are not substitutes.

Malformed transport values below are protocol-adversarial inputs, never market
data; they fail before Portfolio owner resolution or publication.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime

import pytest
import test_factor_warehouse as _factor_warehouse

import alfars as al

# Reuse owner provenance from the accepted real Factor/Strat fixture.  This
# does not call another test as an oracle; its committed Strat is only the
# input needed to create two genuine public OptRun.book values.
strat_factor_journey = _factor_warehouse.strat_factor_journey
strat_journey = _factor_warehouse.strat_journey

_PORTFOLIO_DAY = date(2024, 5, 20)
_CONTINUOUS_SESSIONS_MS = (
    (9 * 3_600_000 + 30 * 60_000, 11 * 3_600_000 + 30 * 60_000),
    (13 * 3_600_000, 15 * 3_600_000),
)


@dataclass(frozen=True)
class _PortfolioInputs:
    books: tuple[al.Book, al.Book]


def _styles(journey) -> al.ChinaStyleExposureSet:
    return al.ChinaStyleExposureSet(
        [
            al.ChinaStyleExposureDimension(
                f"expr_style_{ordinal}",
                release_id,
                al.ExposurePreprocessDeclaration(0.01, True),
            )
            for ordinal, release_id in enumerate(journey.release_ids)
        ]
    )


def _complete_opt(
    journey,
    *,
    turnover_l2: float,
    previous_run_id: str | None = None,
) -> al.OptRun:
    config = al.OptimizeConfig(
        journey.model.fingerprint,
        datetime(2024, 5, 20, 7, 0, tzinfo=UTC),
        previous_run_id,
        "hs300_python",
        "stock_1d",
        _styles(journey),
        al.LedoitWolfDeclaration(2, 2),
        al.NeutralObjectiveDeclaration(1.0, turnover_l2, 1e-6),
        al.ClarabelSolverDeclaration(1e-8, 500),
        al.NeutralConstraintDeclaration(0.1, True, True),
        2 * 1024**3,
    )
    task_id = journey.lab.submit(al.TaskGraph(tasks=[config.to_spec()], edges=[], version="v1"))
    run = journey.lab.result(task_id)
    assert isinstance(run, al.OptRun)
    assert run.book.opt_run_id == run.id
    return run


@pytest.fixture(scope="module")
def portfolio_inputs(strat_journey) -> _PortfolioInputs:
    first = _complete_opt(strat_journey, turnover_l2=0.0)
    second = _complete_opt(
        strat_journey,
        turnover_l2=0.5,
        previous_run_id=first.id,
    )
    assert first.id != second.id
    return _PortfolioInputs((first.book, second.book))


def _portfolio_config(
    inputs: _PortfolioInputs,
    *,
    allocation: str | list[float] = "equal",
    research_cutoff: date | datetime | int = datetime(2026, 8, 26, 23, 59, 59, tzinfo=UTC),
    max_task_allocation_bytes: int = 2 * 1024**3,
) -> al.PortfolioConfig:
    segment = al.PortfolioReconstructionSegment(
        window=(_PORTFOLIO_DAY, _PORTFOLIO_DAY),
        mode="depth_snapshot_10",
    )
    matching = al.PortfolioMatchingConfig(
        participation_ratio=0.1,
        deadline_policy="carry",
        auction_phases=[],
        continuous_sessions=list(_CONTINUOUS_SESSIONS_MS),
    )
    return al.PortfolioConfig(
        [
            al.PortfolioSleeve("alpha", [inputs.books[0]]),
            al.PortfolioSleeve("beta", [inputs.books[1]]),
        ],
        allocation=allocation,
        window=(_PORTFOLIO_DAY, _PORTFOLIO_DAY),
        research_cutoff=research_cutoff,
        market_dataset="stock_1d",
        tick_dataset="portfolio_tick",
        rule_catalog="cn_cash_equity_v1",
        reconstruction_segments=[segment],
        matching=matching,
        execution_benchmark="canonical_daily_vwap",
        sizing_policy="fixed_at_decision",
        sizing_source="previous_session_close_v1",
        benchmark_window=None,
        initial_cash=1_000_000.0,
        commission_rate=0.0003,
        minimum_commission=5.0,
        fixed_fee_per_order=0.0,
        sell_stamp_rate=0.0005,
        max_sleeves=2,
        max_input_books=2,
        max_rebalance_dates=1,
        max_assets=64,
        max_target_cells=64,
        max_reconstruction_segments=1,
        max_market_events=2_000_000,
        max_event_chunks=256,
        max_events_per_chunk=10_000,
        max_book_levels=100,
        max_reconciliation_snapshots=1,
        max_mark_sessions=1,
        max_mark_cells=64,
        max_release_schedule_cells=160_000,
        max_orders=100_000,
        max_fills=100_000,
        max_dependency_edges=64,
        max_artifact_bytes=512 * 1024**2,
        max_task_allocation_bytes=max_task_allocation_bytes,
    )


def _portfolio_task(spec: al.TaskSpec, *, inputs: list[str]) -> al.TaskSpec:
    return al.TaskSpec(
        id=spec.id,
        kind="PortfolioRun",
        inputs=inputs,
        outputs=spec.outputs,
        retry=al.RetryPolicy("NonRetryable", 0, 0),
        depends_on=[],
    )


def _empty_research_lab() -> al.AlfarsLab:
    lab = al.AlfarsLab.from_env()
    lab.set_cutoff(datetime(2026, 8, 26, 23, 59, 59, tzinfo=UTC))
    lab.set_data_range(_PORTFOLIO_DAY, _PORTFOLIO_DAY)
    return lab


def test_portfolio_t4_config_emits_one_canonical_owner_envelope(
    portfolio_inputs: _PortfolioInputs,
) -> None:
    first = _portfolio_config(portfolio_inputs, allocation=[0.5, 0.5]).to_spec()
    second = _portfolio_config(portfolio_inputs, allocation=[0.5, 0.5]).to_spec()

    assert first.id == second.id
    assert first.kind == second.kind == "PortfolioRun"
    assert first.inputs == second.inputs
    assert first.outputs == second.outputs
    assert first.depends_on == second.depends_on == []

    request_fingerprint = first.id.removeprefix("portfolio-")
    assert re.fullmatch(r"[0-9a-f]{64}", request_fingerprint)
    assert first.outputs == [f"portfolio-result:{request_fingerprint}"]
    assert len(first.inputs) == 1

    prefix = "alfars-portfolio-request-v1:"
    envelope = first.inputs[0]
    assert envelope.startswith(prefix)
    payload = envelope.removeprefix(prefix)
    assert payload and re.fullmatch(r"[A-Za-z0-9_-]+", payload)
    assert "=" not in payload and "{" not in envelope
    assert all(book.opt_run_id not in envelope for book in portfolio_inputs.books)


def test_portfolio_t4_malformed_envelopes_reject_before_owner_resolution(
    portfolio_inputs: _PortfolioInputs,
) -> None:
    spec = _portfolio_config(portfolio_inputs).to_spec()
    malformed_inputs = (
        ['{"request":"raw-json"}'],
        ["alfars-portfolio-request-v1:***"],
        [spec.inputs[0], "extra-owner-fragment"],
    )
    for task_inputs in malformed_inputs:
        with pytest.raises(ValueError, match="unsupported Portfolio format"):
            _empty_research_lab().submit(
                al.TaskGraph(
                    tasks=[_portfolio_task(spec, inputs=task_inputs)],
                    edges=[],
                    version="v1",
                )
            )


def test_portfolio_t4_python_error_mapping(portfolio_inputs: _PortfolioInputs) -> None:
    with pytest.raises(ValueError, match="participation_ratio"):
        al.PortfolioMatchingConfig(
            participation_ratio=0.0,
            deadline_policy="carry",
            auction_phases=[],
            continuous_sessions=list(_CONTINUOUS_SESSIONS_MS),
        )
    with pytest.raises(ValueError, match="mode must be"):
        al.PortfolioReconstructionSegment(
            window=(_PORTFOLIO_DAY, _PORTFOLIO_DAY),
            mode="bars",
        )
    with pytest.raises(ValueError, match="only once within a sleeve"):
        al.PortfolioSleeve(
            "duplicate",
            [portfolio_inputs.books[0], portfolio_inputs.books[0]],
        )
    with pytest.raises(ValueError, match="fixed-order sum"):
        _portfolio_config(portfolio_inputs, allocation=[0.4, 0.4])

    cfg_date = _portfolio_config(portfolio_inputs, research_cutoff=_PORTFOLIO_DAY)
    cfg_int = _portfolio_config(portfolio_inputs, research_cutoff=20240520)
    cfg_str = _portfolio_config(portfolio_inputs, research_cutoff="2024-05-20")  # type: ignore[arg-type]
    assert cfg_date.to_spec().id == cfg_int.to_spec().id == cfg_str.to_spec().id
    assert "PortfolioConfig(n_sleeves=2" in repr(cfg_date)
    sleeve_repr = repr(al.PortfolioSleeve("alpha", [portfolio_inputs.books[0]]))
    assert "PortfolioSleeve(name=" in sleeve_repr and "n_books=1" in sleeve_repr
    _portfolio_config(
        portfolio_inputs,
        research_cutoff=datetime(2024, 5, 20, 23, 59, 59, 999_999, tzinfo=UTC),
    )
    for early_cutoff in (
        datetime(2024, 5, 20, 23, 59, 59, 999_998, tzinfo=UTC),
        datetime(2024, 5, 20, 0, 0, tzinfo=UTC),
    ):
        with pytest.raises(ValueError, match="research cutoff precedes"):
            _portfolio_config(portfolio_inputs, research_cutoff=early_cutoff)

    below_transport_cap = _portfolio_config(
        portfolio_inputs,
        max_task_allocation_bytes=1,
    )
    with pytest.raises(MemoryError, match="encoder requires"):
        below_transport_cap.to_spec()


def test_portfolio_t4_exact_registered_owner_surface() -> None:
    registered = {
        "PortfolioSleeve",
        "PortfolioReconstructionSegment",
        "PortfolioMatchingConfig",
        "PortfolioConfig",
        "PortfolioOrder",
        "PortfolioFill",
        "PortfolioDailySnapshot",
        "Portfolio",
    }
    assert registered <= set(al.__all__)
    assert all(hasattr(al, name) for name in registered)
    assert hasattr(al.PortfolioConfig, "to_spec")

    expected_getters = {
        al.Portfolio: {
            "id",
            "target_id",
            "execution_id",
            "dates",
            "assets",
            "target_weights",
            "orders",
            "fills",
            "daily",
            "nav",
            "report",
            "resource_plan",
        },
        al.PortfolioOrder: {
            "id",
            "target_id",
            "date_binding_fingerprint",
            "parent_ordinal",
            "child_ordinal",
            "instrument",
            "side",
            "disposition",
            "requested_quantity",
            "released_quantity",
            "filled_quantity",
            "terminal_residual",
            "submitted_at",
            "deadline_at",
            "deterministic_fingerprint",
        },
        al.PortfolioFill: {
            "id",
            "order_id",
            "event_fingerprint",
            "instrument",
            "side",
            "quantity",
            "price_ticks",
            "fee_cny",
            "at",
            "deterministic_fingerprint",
        },
        al.PortfolioDailySnapshot: {
            "date",
            "cash_cny",
            "nav_cny",
            "positions",
            "available_positions",
            "pending_order_ids",
            "deterministic_fingerprint",
        },
    }
    for owner, properties in expected_getters.items():
        assert {name for name in dir(owner) if not name.startswith("_")} == properties
        with pytest.raises(TypeError):
            owner()
