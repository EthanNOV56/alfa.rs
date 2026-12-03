"""End-to-end Python contract, oracle-parity, and PIT-invariance tests for
alfa.rs v0.11.0 (AF-091..AF-106).

Synthetic-data discipline: all market panels, calendars, universe flags,
future-IPO schedules, and sparse/directional signals in this module are
explicitly constructed mathematical and regression fixtures written to
temporary Parquet files (never presented as real market evidence).
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import alfars as al

ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _trading_dates(n_days: int, start: dt.date = dt.date(2023, 1, 3)) -> list[dt.date]:
    out: list[dt.date] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur)
        cur += dt.timedelta(days=1)
    return out


def _write_synthetic_market_parquet(
    tmp_path: Path,
    *,
    n_days: int = 90,
    n_assets: int = 24,
    seed: int = 42,
    base_price: float = 100.0,
    future_ipo_day: int | None = None,
    regime_shift_day: int | None = None,
    disqualify_asset0_day: int | None = None,
    predictive_open: bool = False,
    include_sparse_cols: bool = False,
    name: str = "panel",
) -> tuple[Path, Path, list[dt.date], list[str]]:
    """Build deterministic synthetic daily bar + calendar Parquet files."""
    rng = np.random.default_rng(seed)
    dates = _trading_dates(n_days)
    codes = [f"{110000 + i:06d}.SH" for i in range(n_assets)]
    if future_ipo_day is not None:
        codes.append("199999.SH")

    n_total = len(codes)
    # Pre-generate a clean cross-sectional signal matrix for predictive/regime tests.
    sig_mat = rng.standard_normal((n_days, n_total))
    sig_aux = rng.standard_normal((n_days, n_total))

    # Build open/close/vwap trajectories.
    opens = np.full((n_days, n_total), base_price, dtype=float)
    closes = np.full((n_days, n_total), base_price, dtype=float)
    for j in range(n_total):
        opens[0, j] = base_price + (j % 7) * 2.5
        closes[0, j] = opens[0, j] * (1.0 + rng.normal(0.0, 0.005))

    for t in range(1, n_days):
        for j in range(n_total):
            if predictive_open and t >= 2:
                # Strong causal link: open[t] / open[t-1] - 1 tracks sig_mat[t-2, j]
                # so lag=1 factor on session t-1 (using sig_mat[t-2]) predicts open[t]/open[t-1]-1.
                ret = 0.014 * sig_mat[t - 2, j] + rng.normal(0.0, 0.006)
            elif regime_shift_day is not None and t >= 2:
                sign = 1.0 if t < regime_shift_day else -1.0
                ret = sign * 0.012 * sig_mat[t - 2, j] + rng.normal(0.0, 0.007)
            else:
                ret = rng.normal(0.0004, 0.014)
            ret = float(np.clip(ret, -0.09, 0.09))
            opens[t, j] = max(20.0, opens[t - 1, j] * (1.0 + ret))
            intraday = float(np.clip(rng.normal(0.0, 0.004), -0.03, 0.03))
            closes[t, j] = max(20.0, opens[t, j] * (1.0 + intraday))

    rows: list[dict[str, object]] = []
    for t, day in enumerate(dates):
        for j, code in enumerate(codes):
            if future_ipo_day is not None and j == n_total - 1 and t < future_ipo_day:
                continue
            px_open = float(opens[t, j])
            px_close = float(closes[t, j])
            px_prev = float(closes[t - 1, j]) if t > 0 else px_open
            px_vwap = 0.5 * (px_open + px_close) * (1.0 + float(rng.normal(0.0, 0.001)))
            vol = 20_000.0 + 500.0 * (j % 10)
            cap_flag = 1.0 if j < max(1, (n_assets * 2) // 3) else 0.0
            if j == n_assets - 1 and t % 3 == 0:
                cap_flag = -1.0  # hits 0.0 hard cap boundary on alternating sessions
            u_hold = 1.0
            if disqualify_asset0_day is not None and j == 0 and t >= disqualify_asset0_day:
                u_hold = 0.0
            tight_flag = 1.0 if j < (n_assets // 2) else 0.0
            # Introduce sparse NaNs into raw_with_nan for AF-095 parity testing.
            raw_with_nan = float(sig_aux[t, j]) if not (j % 6 == 0 and t % 4 == 0) else float("nan")

            rec: dict[str, object] = {
                "trade_date": day,
                "ts_code": code,
                "open": px_open,
                "high": max(px_open, px_close) * 1.01,
                "low": min(px_open, px_close) * 0.99,
                "close": px_close,
                "prev_close": px_prev,
                "vwap": px_vwap,
                "volume": vol,
                "amount": vol * px_vwap,
                "adj_factor": 1.0,
                "tradable": 1.0,
                "sig_main": float(sig_mat[t, j]),
                "sig_aux": float(sig_aux[t, j]),
                "sig_nan": raw_with_nan,
                "cap_flag": cap_flag,
                "u_hold": u_hold,
                "tight_flag": tight_flag,
            }
            if include_sparse_cols:
                rec["all_nan_col"] = float("nan")
                # Finite everywhere except one middle session where only 2 assets are finite (< groups=5).
                sparse_day = n_days // 2
                if t == sparse_day and j >= 2:
                    rec["one_day_sparse_col"] = float("nan")
                else:
                    rec["one_day_sparse_col"] = float(sig_mat[t, j])
                # Always only 4 valid assets per day (< groups=10) to test ic_only=True.
                rec["four_valid_col"] = float(sig_mat[t, j]) if j < 4 else float("nan")
            rows.append(rec)

    panel_path = tmp_path / f"{name}.parquet"
    pl.DataFrame(rows).write_parquet(panel_path)

    cal_path = tmp_path / f"{name}_cal.parquet"
    pl.DataFrame(
        {
            "cal_date": [d.strftime("%Y%m%d") for d in dates],
            "is_open": [1] * len(dates),
        }
    ).write_parquet(cal_path)

    return panel_path, cal_path, dates, codes


def _open_lab(
    panel_path: Path,
    cal_path: Path,
    dates: list[dt.date],
) -> al.AlfarsLab:
    spec = al.DataSpec(
        primary=al.TableSource(panel_path),
        calendar=al.TableSource(cal_path, date_col="cal_date"),
    )
    return al.AlfarsLab.from_data_spec(
        spec,
        cutoff=dates[-1].isoformat(),
        data_range=(dates[0].isoformat(), dates[-1].isoformat()),
    )


# ---------------------------------------------------------------------------
# AF-091 & AF-106: QP min_pos_weight clamp boundary safety + BookSpec cov doc
# ---------------------------------------------------------------------------


def test_af091_optspec_qp_min_pos_weight_no_clamp_panic(tmp_path: Path):
    """AF-091 + AF-106: QP with min_pos_weight + dynamic max_weight hitting lower/zero
    bounds never panics, eliminates sub-threshold dust, sums to ~1.0, and documents
    daily-return-variance risk_aversion scaling."""
    assert al.BookSpec.__doc__ is not None
    assert "daily return variance" in al.BookSpec.__doc__

    panel_path, cal_path, dates, _ = _write_synthetic_market_parquet(
        tmp_path, n_days=80, n_assets=30, seed=91
    )
    # 20 assets get max_weight=0.08 (capacity 1.60 >= 1.0); 10 assets get 0.015 (< min_pos_weight=0.025)
    # or 0.0 on alternating sessions -> exercises boundary where lo > hi without panic.
    dyn_max_w = "where(cap_flag > 0.5, 0.08, where(cap_flag < -0.5, 0.0, 0.015))"

    with _open_lab(panel_path, cal_path, dates) as lab:
        sig = lab.factor.eval("sig_main")
        for cov in ("diagonal", "ledoit_wolf"):
            spec = al.BookSpec(
                solver="qp",
                mode="long_only",
                alpha_transform="rank",
                covariance=cov,
                cov_lookback=25,
                cov_min_obs=15,
                risk_aversion=1e3,
                min_pos_weight=0.025,
                max_turnover_1way=0.35,
                max_weight=dyn_max_w,
            )
            res = lab.opt.optimize(sig, spec=spec, window=(dates[30].isoformat(), dates[-1].isoformat()))
            assert res.summary["infeasible_days"] == 0, f"{cov}: infeasible days present"
            w = res.values
            statuses = res.diagnostics["solver_status"]
            solved_rows = [i for i, st in enumerate(statuses) if st in ("solved", "almost_solved")]
            assert len(solved_rows) >= 20
            for idx in solved_rows:
                row = w[idx]
                dust = row[(row > 1e-9) & (row < 0.025 - 1e-6)]
                assert dust.size == 0, f"{cov} row {idx} has dust weights: {dust}"
                assert abs(float(np.sum(row)) - 1.0) < 1e-3, (
                    f"{cov} row {idx} sum={float(np.sum(row))}"
                )


# ---------------------------------------------------------------------------
# AF-092: predict_live rebalance cadence, anchor, hold & hard-exit off-cadence
# ---------------------------------------------------------------------------


def test_af092_predict_live_rebalance_cadence_and_anchor(tmp_path: Path):
    """AF-092: predict_live matches run_pipeline on scheduled rebalance days AND
    off-cadence hold / force-exit days under rebalance_every=5 + rebalance_anchor."""
    panel_path, cal_path, dates, _ = _write_synthetic_market_parquet(
        tmp_path,
        n_days=75,
        n_assets=20,
        seed=92,
        disqualify_asset0_day=32,
    )
    inf_start_idx = 30
    anchor_iso = dates[inf_start_idx].isoformat()

    with _open_lab(panel_path, cal_path, dates) as lab:
        pipe = al.Pipeline(
            factors={"f": "sig_main"},
            optimizer=al.BookSpec(
                solver="kkt",
                mode="long_only",
                max_weight=0.20,
                rebalance_every=5,
                rebalance_anchor=anchor_iso,
                mask="u_hold",
                disqualified_policy="force_exit",
            ),
        )
        run = lab.run_pipeline(
            pipe,
            inference_window=(dates[inf_start_idx].isoformat(), dates[inf_start_idx + 12].isoformat()),
            run_backtest=False,
        )
        opt_res = run.opt
        opt_dates = list(opt_res.date_strs)
        opt_syms = list(opt_res.symbols)
        opt_statuses = list(opt_res.diagnostics["solver_status"])

        # Step chronologically from inf_start_idx through inf_start_idx + 6:
        # - t = 30 (exec day 0, anchor): scheduled rebalance -> solved, is_rebalance_day=True
        # - t = 31 (exec day 1): off-cadence, all held still eligible -> hold_off_cadence, False
        # - t = 32 (exec day 2): off-cadence, asset0 disqualified at bar 32 -> checked at as_of=32 (exec t=33)
        # - t = 35 (exec day 5): scheduled rebalance -> solved, is_rebalance_day=True
        prev_weights: dict[str, float] | None = None
        seen_statuses: set[str] = set()
        for step in range(7):
            exec_t = inf_start_idx + step
            as_of_iso = dates[exec_t - 1].isoformat()
            exec_iso = dates[exec_t].isoformat()
            row_idx = opt_dates.index(exec_iso)

            # Force a guaranteed holding in symbol 0 right before its disqualification test
            # if optimizer did not already pick symbol 0 on day 30.
            cw = prev_weights
            live = lab.predict_live(pipe, as_of=as_of_iso, current_weights=cw)
            assert live.symbols == opt_syms
            assert live.target_weights is not None
            assert live.solver_status is not None
            seen_statuses.add(live.solver_status)

            if step % 5 == 0:
                assert live.is_rebalance_day is True
                assert live.solver_status == "solved"
            else:
                assert live.is_rebalance_day is False
                assert live.solver_status in ("hold_off_cadence", "hard_exit_off_cadence")

            assert live.solver_status == opt_statuses[row_idx], (
                f"step={step} live={live.solver_status} vs opt={opt_statuses[row_idx]}"
            )
            if step == 0:
                np.testing.assert_allclose(
                    live.target_weights,
                    opt_res.values[row_idx],
                    atol=1e-6,
                    rtol=0.0,
                )
            elif live.solver_status == "hold_off_cadence":
                # Off-cadence hold leaves supplied EOD current_weights completely untouched (0 turnover).
                prev_arr = np.array([prev_weights[s] for s in live.symbols], dtype=float)
                np.testing.assert_allclose(live.target_weights, prev_arr, atol=1e-12, rtol=0.0)
            prev_weights = dict(zip(live.symbols, live.target_weights.tolist(), strict=True))

        assert "solved" in seen_statuses
        assert "hold_off_cadence" in seen_statuses

        # Explicit hard_exit_off_cadence check when holding symbol 0 on off-cadence bar t=32 (exec t=33)
        held_sym0 = {opt_syms[0]: 0.5, opt_syms[1]: 0.5}
        live_exit = lab.predict_live(
            pipe,
            as_of=dates[32].isoformat(),
            current_weights=held_sym0,
        )
        assert live_exit.is_rebalance_day is False
        assert live_exit.solver_status == "hard_exit_off_cadence"
        assert live_exit.target_weights is not None
        assert live_exit.target_weights[0] == 0.0
        assert abs(live_exit.target_weights[1] - 0.5) < 1e-12


# ---------------------------------------------------------------------------
# AF-093: predict_live LgbmSpec, mixed Linear+LGBM Blend, rank_gauss_average
# ---------------------------------------------------------------------------


def test_af093_predict_live_lgbm_and_rank_gauss_blend(tmp_path: Path):
    """AF-093: predict_live supports LgbmSpec, mixed LinearSpec+LgbmSpec BlendSpec,
    and BlendSpec(method='rank_gauss_average'), matching run_pipeline and keeping
    LookaheadError isolation."""
    panel_path, cal_path, dates, _ = _write_synthetic_market_parquet(
        tmp_path, n_days=85, n_assets=24, seed=93, predictive_open=True
    )
    fit_win = (dates[0].isoformat(), dates[49].isoformat())
    inf_win = (dates[50].isoformat(), dates[75].isoformat())
    target_exec_t = 58
    as_of_iso = dates[target_exec_t - 1].isoformat()
    exec_iso = dates[target_exec_t].isoformat()

    factors = {
        "f_sig": "sig_main",
        "f_aux": "sig_aux",
        "f_mom": "close / delay(close, 5) - 1.0",
    }
    lgbm_spec = al.LgbmSpec(
        label="cs_rank_gauss(fwd_ret(vwap, 3))",
        cadence_days=20,
        n_estimators=12,
        feature_transform="cs_rank",
    )
    lin_spec = al.LinearSpec(
        model="ridge",
        alpha=5.0,
        label="cs_rank_gauss(fwd_ret(vwap, 3))",
        cadence_days=20,
        feature_transform="cs_rank",
    )

    pipes = [
        al.Pipeline(factors=factors, models={"lgbm": lgbm_spec}),
        al.Pipeline(
            factors=factors,
            models={"lin": lin_spec, "lgbm": lgbm_spec},
            blend=al.BlendSpec(method="rank_average", weights={"lin": 0.5, "lgbm": 0.5}),
        ),
        al.Pipeline(
            factors=factors,
            models={"lin": lin_spec, "lgbm": lgbm_spec},
            blend=al.BlendSpec(method="rank_gauss_average", weights={"lin": 0.6, "lgbm": 0.4}),
        ),
    ]

    with _open_lab(panel_path, cal_path, dates) as lab:
        last_live: al.LivePrediction | None = None
        for pipe in pipes:
            run = lab.run_pipeline(
                pipe,
                fit_window=fit_win,
                inference_window=inf_win,
                run_backtest=False,
            )
            live = lab.predict_live(pipe, as_of=as_of_iso, fit_window=fit_win)
            last_live = live

            row_idx = list(run.signal.date_strs).index(exec_iso)
            mat_row = run.signal.values[row_idx]
            assert list(live.symbols) == list(run.signal.symbols)
            assert np.array_equal(np.isnan(live.signal), np.isnan(mat_row))
            fin = np.isfinite(mat_row)
            assert fin.sum() >= 15
            np.testing.assert_allclose(live.signal[fin], mat_row[fin], atol=1e-5, rtol=0.0)

        assert last_live is not None
        with pytest.raises(al.LookaheadError):
            lab.backtest(last_live)
        with pytest.raises(al.LookaheadError):
            lab.backtest_quantiles(last_live)


# ---------------------------------------------------------------------------
# AF-094: predict_live fit_window[1], cadence_days, and refit_mode semantics
# ---------------------------------------------------------------------------


def test_af094_predict_live_fit_window_end_and_cadence_days(tmp_path: Path):
    """AF-094: static cadence_days=10_000 honors fit_window[1]; cadence_days=20 matches
    run_pipeline across off-refit days under anchored_cadence vs fixed_fit_window vs
    latest_expanding."""
    panel_path, cal_path, dates, _ = _write_synthetic_market_parquet(
        tmp_path,
        n_days=105,
        n_assets=24,
        seed=94,
        regime_shift_day=42,
    )
    factors = {
        "f1": "sig_main",
        "f2": "sig_aux",
        "f3": "close / delay(close, 3) - 1.0",
    }

    with _open_lab(panel_path, cal_path, dates) as lab:
        # 1. Static cadence_days=10_000 MUST respect fit_window[1] (pre-shift vs post-shift fit)
        static_pipe = al.Pipeline(
            factors=factors,
            models={
                "lin": al.LinearSpec(
                    model="ridge",
                    alpha=1.0,
                    label="cs_rank_gauss(fwd_ret(open, 1))",
                    cadence_days=10_000,
                    feature_transform="cs_rank",
                )
            },
        )
        as_of_static = dates[85].isoformat()
        live_early = lab.predict_live(
            static_pipe,
            as_of=as_of_static,
            fit_window=(dates[0].isoformat(), dates[38].isoformat()),
        )
        live_late = lab.predict_live(
            static_pipe,
            as_of=as_of_static,
            fit_window=(dates[0].isoformat(), dates[72].isoformat()),
        )
        fin = np.isfinite(live_early.signal) & np.isfinite(live_late.signal)
        assert fin.sum() >= 15
        diff = float(np.max(np.abs(live_early.signal[fin] - live_late.signal[fin])))
        assert diff > 1e-3, f"changing fit_window[1] did not change static live signal (diff={diff})"

        # 2. Periodic cadence_days=20: anchored_cadence matches run_pipeline across off-refit days
        cadence_pipe = al.Pipeline(
            factors=factors,
            models={
                "lin": al.LinearSpec(
                    model="ridge",
                    alpha=1.0,
                    label="cs_rank_gauss(fwd_ret(open, 1))",
                    cadence_days=20,
                    feature_transform="cs_rank",
                )
            },
        )
        fit_win = (dates[0].isoformat(), dates[39].isoformat())
        inf_win = (dates[40].isoformat(), dates[95].isoformat())
        run = lab.run_pipeline(
            cadence_pipe,
            fit_window=fit_win,
            inference_window=inf_win,
            run_backtest=False,
        )
        sig_dates = list(run.signal.date_strs)

        # Check off-refit days in window 0 (t=47) and window 2 (t=85, past refits at 60 & 80)
        for exec_t in (47, 68, 85):
            as_of_iso = dates[exec_t - 1].isoformat()
            exec_iso = dates[exec_t].isoformat()
            mat_row = run.signal.values[sig_dates.index(exec_iso)]

            live_anc = lab.predict_live(
                cadence_pipe,
                as_of=as_of_iso,
                fit_window=fit_win,
                refit_mode="anchored_cadence",
            )
            fin_m = np.isfinite(mat_row)
            assert fin_m.sum() >= 15
            np.testing.assert_allclose(live_anc.signal[fin_m], mat_row[fin_m], atol=1e-9, rtol=0.0)

        # On exec_t=85 (past refit boundaries), fixed_fit_window stays frozen at fit_win
        # and differs from both anchored_cadence and latest_expanding.
        as_of_85 = dates[84].isoformat()
        live_anc_85 = lab.predict_live(
            cadence_pipe, as_of=as_of_85, fit_window=fit_win, refit_mode="anchored_cadence"
        )
        live_fix_85 = lab.predict_live(
            cadence_pipe, as_of=as_of_85, fit_window=fit_win, refit_mode="fixed_fit_window"
        )
        live_exp_85 = lab.predict_live(
            cadence_pipe, as_of=as_of_85, fit_window=fit_win, refit_mode="latest_expanding"
        )
        fin85 = np.isfinite(live_anc_85.signal)
        assert float(np.max(np.abs(live_anc_85.signal[fin85] - live_fix_85.signal[fin85]))) > 1e-4
        assert float(np.max(np.abs(live_exp_85.signal[fin85] - live_fix_85.signal[fin85]))) > 1e-4
        assert float(np.max(np.abs(live_exp_85.signal[fin85] - live_anc_85.signal[fin85]))) > 1e-6


# ---------------------------------------------------------------------------
# AF-095: predict_live vs LinearSpec transform parity across all 8 combos
# ---------------------------------------------------------------------------


def test_af095_predict_live_vs_linear_transform_parity(tmp_path: Path):
    """AF-095: all 8 (feature_transform x post_zscore) combos on equal_weight match
    between run_pipeline and predict_live within <= 1e-12 with zero NaN mismatch."""
    panel_path, cal_path, dates, _ = _write_synthetic_market_parquet(
        tmp_path, n_days=45, n_assets=24, seed=95
    )
    inf_win = (dates[10].isoformat(), dates[40].isoformat())
    exec_t = 24  # t-1=23 has partial NaNs in sig_nan
    as_of_iso = dates[exec_t - 1].isoformat()
    exec_iso = dates[exec_t].isoformat()

    with _open_lab(panel_path, cal_path, dates) as lab:
        lab.universe.register(al.UniverseSpec("U_mask", "tight_flag > 0.5"))
        for ft in ("none", "cs_rank", "cs_zscore", "cs_rank_gauss"):
            for pz in (False, True):
                pipe = al.Pipeline(
                    factors={"a": "sig_main", "b": "sig_nan", "c": "close / delay(close, 3) - 1.0"},
                    mask="U_mask",
                    models={
                        "ew": al.LinearSpec(
                            model="equal_weight",
                            label=None,
                            feature_transform=ft,
                            impute="zero",
                            post_zscore=pz,
                        )
                    },
                )
                run = lab.run_pipeline(pipe, inference_window=inf_win, run_backtest=False)
                live = lab.predict_live(pipe, as_of=as_of_iso)

                row_idx = list(run.signal.date_strs).index(exec_iso)
                mat_row = run.signal.values[row_idx]
                assert list(live.symbols) == list(run.signal.symbols)
                nan_mismatch = int(np.sum(np.isnan(live.signal) != np.isnan(mat_row)))
                assert nan_mismatch == 0, f"({ft}, post_zscore={pz}): nan_mismatch={nan_mismatch}"
                fin = np.isfinite(mat_row)
                assert fin.sum() >= 10
                max_diff = float(np.max(np.abs(live.signal[fin] - mat_row[fin])))
                assert max_diff <= 1e-12, f"({ft}, post_zscore={pz}): max_abs_diff={max_diff}"


# ---------------------------------------------------------------------------
# AF-096: OptResult.summary avg_daily_turnover_1way vs avg_rebalance_turnover_1way
# ---------------------------------------------------------------------------


def test_af096_optresult_avg_daily_turnover_all_days(tmp_path: Path):
    """AF-096: under rebalance_every=5, OptResult.summary['avg_daily_turnover_1way']
    equals np.nanmean(diagnostics['turnover_1way']) and avg_rebalance_turnover_1way is
    strictly larger."""
    panel_path, cal_path, dates, _ = _write_synthetic_market_parquet(
        tmp_path, n_days=70, n_assets=20, seed=96
    )
    with _open_lab(panel_path, cal_path, dates) as lab:
        sig = lab.factor.eval("sig_main")
        spec = al.BookSpec(
            solver="kkt",
            mode="long_only",
            max_weight=0.20,
            rebalance_every=5,
            rebalance_anchor=dates[15].isoformat(),
        )
        res = lab.opt.optimize(sig, spec=spec, window=(dates[15].isoformat(), dates[-1].isoformat()))
        diag_to = np.asarray(res.diagnostics["turnover_1way"], dtype=float)
        expected_all = float(np.nanmean(diag_to))
        assert abs(res.summary["avg_daily_turnover_1way"] - expected_all) <= 1e-12
        assert res.summary["avg_rebalance_turnover_1way"] > res.summary["avg_daily_turnover_1way"]
        assert res.summary["avg_daily_turnover_1way"] > 0.0


# ---------------------------------------------------------------------------
# AF-097: backtest_quantiles_many failure isolation, skip_day, ic_only
# ---------------------------------------------------------------------------


def test_af097_backtest_quantiles_many_ignore_failures_and_skip_day(tmp_path: Path):
    """AF-097: ignore_failures=True isolates sparse failures into bq.failures with factor
    name + YYYY-MM-DD date; min_obs_policy='skip_day' succeeds on 1-day-sparse factor;
    ic_only=True succeeds even when n_valid < groups."""
    panel_path, cal_path, dates, _ = _write_synthetic_market_parquet(
        tmp_path, n_days=60, n_assets=15, seed=97, include_sparse_cols=True
    )
    with _open_lab(panel_path, cal_path, dates) as lab:
        many = lab.factor.eval_many(
            {
                "dense": "sig_main",
                "all_nan": "all_nan_col",
                "one_day_sparse": "one_day_sparse_col",
                "four_valid": "four_valid_col",
            }
        )
        facs = many["factors"]

        # 1. Batch with dense + all_nan + one_day_sparse under default min_obs_policy="raise"
        bq = lab.backtest_quantiles_many(
            {
                "dense": facs["dense"],
                "all_nan": facs["all_nan"],
                "one_day_sparse": facs["one_day_sparse"],
            },
            groups=5,
            tradable=False,
            ignore_failures=True,
        )
        assert "dense" in bq
        assert "all_nan" not in bq
        assert "one_day_sparse" not in bq
        assert "all_nan" in bq.failures
        assert "one_day_sparse" in bq.failures
        err_sparse = bq.failures["one_day_sparse"]
        assert "one_day_sparse" in err_sparse
        assert re.search(r"\d{4}-\d{2}-\d{2}", err_sparse) is not None, (
            f"expected YYYY-MM-DD date in failure message: {err_sparse}"
        )

        # 2. min_obs_policy="skip_day" succeeds on 1-day-sparse factor
        bq_skip = lab.backtest_quantiles_many(
            {"one_day_sparse": facs["one_day_sparse"]},
            groups=5,
            tradable=False,
            min_obs_policy="skip_day",
        )
        assert "one_day_sparse" in bq_skip
        assert bq_skip.failures == {}

        # 3. ic_only=True succeeds even when n_valid (4) < groups (10)
        q_ic = lab.backtest_quantiles(
            facs["four_valid"],
            groups=10,
            ic_only=True,
            tradable=False,
        )
        assert q_ic["ic_only"] is True
        assert q_ic["rank_ic_vwap"]["scored_days"] > 0


# ---------------------------------------------------------------------------
# AF-098: execution="open" RankIC, quantiles alias, ic_source="auto", directional FDR
# ---------------------------------------------------------------------------


def test_af098_backtest_quantiles_open_rank_ic_and_directional_fdr(tmp_path: Path):
    """AF-098: execution='open' emits rank_ic_open, ic_decay[h]['open'], and 'quantiles'
    alias; ic_source='auto' aligns with execution='open'; alternative='greater' assigns
    high p_value/bh_q to strongly negative-IC factors while 'two-sided' flags them."""
    panel_path, cal_path, dates, _ = _write_synthetic_market_parquet(
        tmp_path, n_days=80, n_assets=25, seed=98, predictive_open=True
    )
    with _open_lab(panel_path, cal_path, dates) as lab:
        many = lab.factor.eval_many(
            {
                "alpha_pos": "sig_main",
                "alpha_neg": "neg(sig_main)",
                "noise": "sig_aux",
            }
        )
        bq = lab.backtest_quantiles_many(
            many,
            groups=5,
            execution="open",
            ic_horizon=1,
            ic_horizons=[1, 3],
            tradable=False,
        )

        pos_rep = bq["alpha_pos"]
        assert pos_rep["execution"] == "open"
        assert "rank_ic_open" in pos_rep
        assert pos_rep["rank_ic_open"]["scored_days"] > 30
        assert pos_rep["rank_ic_open"]["mean_rank_ic"] > 0.25
        assert "open" in pos_rep["ic_decay"][1]
        assert "open" in pos_rep["ic_decay"][3]
        assert "quantiles" in pos_rep
        assert set(pos_rep["quantiles"].keys()) == set(pos_rep["deciles"].keys())

        # ic_source="auto" matches explicit ic_source="open"
        df_auto = bq.to_polars()
        df_open = bq.to_polars(ic_source="open")
        assert isinstance(df_auto, pl.DataFrame)
        assert df_auto.equals(df_open)

        # Directional one-sided vs two-sided BH-FDR
        df_two = bq.to_polars(ic_source="open", alternative="two-sided")
        df_gt = bq.to_polars(ic_source="open", alternative="greater")

        neg_two = df_two.filter(pl.col("factor") == "alpha_neg").to_dicts()[0]
        neg_gt = df_gt.filter(pl.col("factor") == "alpha_neg").to_dicts()[0]
        pos_gt = df_gt.filter(pl.col("factor") == "alpha_pos").to_dicts()[0]

        assert neg_two["mean_ic"] < -0.25
        assert neg_two["p_value"] < 0.01
        assert neg_gt["p_value"] > 0.5
        assert neg_gt["bh_q"] > 0.5
        assert pos_gt["p_value"] < 0.01


# ---------------------------------------------------------------------------
# AF-099: ExecutionSpec.fingerprint + declarative TrialLedger auto-recording
# ---------------------------------------------------------------------------


def test_af099_declarative_trial_ledger_auto_record_and_exec_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """AF-099: ExecutionSpec.fingerprint determinism; ALFARS_TRIAL_LEDGER_DIR env
    resolution; auto-recording of backtest_quantiles_many (including failed factors at
    p=1.0), run_pipeline, and backtest_many; typed ledger reports with to_polars()."""
    # 1. ExecutionSpec.fingerprint deterministic & sensitive to parameter edits
    e1 = al.ExecutionSpec(execution="open", fee=0.0002, lot_size=10, lot_rounding="floor")
    e2 = al.ExecutionSpec(execution="open", fee=0.0002, lot_size=10, lot_rounding="floor")
    e3 = al.ExecutionSpec(execution="open", fee=0.0002, lot_size=10, lot_rounding="greedy_topup")
    e4 = al.ExecutionSpec(execution="open", fee=0.0002, lot_size=10, extra_lag_sessions=1)
    assert len(e1.fingerprint) == 16
    assert e1.fingerprint == e2.fingerprint
    assert e1.fingerprint != e3.fingerprint
    assert e1.fingerprint != e4.fingerprint

    # 2. TrialLedgerConfig(store_dir=None, mode="record") resolves ALFARS_TRIAL_LEDGER_DIR
    env_dir = tmp_path / "env_ledger"
    monkeypatch.setenv("ALFARS_TRIAL_LEDGER_DIR", str(env_dir))
    cfg_env = al.TrialLedgerConfig(store_dir=None, mode="record", asset_class="cn_synth")
    assert Path(cfg_env.store_dir) == env_dir

    # 3. End-to-end auto-recording across Factor & Strategy ledgers
    panel_path, cal_path, dates, _ = _write_synthetic_market_parquet(
        tmp_path, n_days=70, n_assets=20, seed=99, include_sparse_cols=True
    )
    ledger_dir = tmp_path / "ledger_store"
    with _open_lab(panel_path, cal_path, dates) as lab:
        lab.configure_trial_ledger(
            al.TrialLedgerConfig(ledger_dir, mode="record", asset_class="cn_synth")
        )
        many = lab.factor.eval_many(
            {
                "f_dense": "sig_main",
                "f_aux": "sig_aux",
                "f_nan": "all_nan_col",
            }
        )
        bq = lab.backtest_quantiles_many(
            many,
            groups=5,
            tradable=False,
            ignore_failures=True,
        )
        assert "f_nan" in bq.failures
        df_q = bq.to_polars()
        assert "bh_q_cum" in df_q.columns
        assert "by_q_cum" in df_q.columns
        assert df_q["bh_q_cum"].is_not_null().all()
        assert df_q["by_q_cum"].is_not_null().all()

        # Factor Ledger report: dict access + to_polars() includes failed factor at p=1.0
        fl = lab.query_factor_ledger()
        assert isinstance(fl, al.FactorLedgerReport)
        assert fl["m_cum"] >= 3
        fl_df = fl.to_polars()
        assert isinstance(fl_df, pl.DataFrame)
        assert fl_df.height >= 3
        nan_rows = fl_df.filter(pl.col("factor_name") == "f_nan").to_dicts()
        assert len(nan_rows) == 1
        assert nan_rows[0]["p_value"] == 1.0

        # Strategy Ledger auto-recording via run_pipeline and backtest_many
        exec_spec = al.ExecutionSpec(execution="open", fee=0.0, slippage=0.0, tradable=False)
        inf_win = (dates[20].isoformat(), dates[-1].isoformat())
        pipe = al.Pipeline(
            name="pipe_ew",
            factors={"f1": "sig_main", "f2": "sig_aux"},
            models={"ew": al.LinearSpec(model="equal_weight", label=None)},
            optimizer=al.BookSpec(solver="kkt", max_weight=0.20),
            execution=exec_spec,
        )
        _ = lab.run_pipeline(pipe, inference_window=inf_win, run_backtest=True)

        cmp = lab.backtest_many(
            {"strat_a": many["factors"]["f_dense"], "strat_b": many["factors"]["f_aux"]},
            exec=exec_spec,
            window=inf_win,
            top_k=5,
        )
        pm_tbl = cmp.summary_table(detail="pm", as_polars=True)
        assert "n_eff" in pm_tbl.columns
        assert "dsr_cum" in pm_tbl.columns
        assert pm_tbl["n_eff"].is_not_null().all()
        assert pm_tbl["dsr_cum"].is_not_null().all()

        sl = lab.query_strategy_ledger()
        assert isinstance(sl, al.StrategyLedgerReport)
        assert sl["n_strategies"] >= 3
        assert sl["n_eff"] > 0.0
        sl_df = sl.to_polars()
        assert isinstance(sl_df, pl.DataFrame)
        assert sl_df.height >= 3


# ---------------------------------------------------------------------------
# AF-100: audit_truncation in_universe NaN, native universes=, per-key diagnostics
# ---------------------------------------------------------------------------


def test_af100_audit_truncation_per_key_diagnostics_and_universes(tmp_path: Path):
    """AF-100: in_universe('U_alive') emits NaN on not-yet-listed cells and passes
    audit_truncation(tol=0.0) with future-IPO symbols; native universes= audit passes;
    leaky callback populates per_key_max_diff and exact first_violation coordinates."""
    panel_path, cal_path, dates, _ = _write_synthetic_market_parquet(
        tmp_path,
        n_days=60,
        n_assets=15,
        seed=100,
        future_ipo_day=40,  # 199999.SH only lists on day 40 (after trunc_date day 25)
    )
    trunc_iso = dates[25].isoformat()

    with _open_lab(panel_path, cal_path, dates) as lab:
        lab.universe.register(al.UniverseSpec("U_alive", "close > 0.0"))
        lab.universe.register(al.UniverseSpec("U_hold", "volume > 5000.0", parent="U_alive"))

        # 1. Not-yet-listed cells in in_universe("U_alive") must be NaN (not finite 0.0)
        f_in_u = lab.factor.eval('in_universe("U_alive")')
        ipo_col = list(f_in_u.symbols).index("199999.SH")
        assert np.all(np.isnan(f_in_u.values[:40, ipo_col]))
        assert np.all(f_in_u.values[41:, ipo_col] == 1.0)

        # 2. in_universe("U_alive") passes physical truncation audit with tol=0.0
        rep_in_u = lab.audit_truncation(
            lambda sub: sub.factor.eval('in_universe("U_alive")'),
            trunc_dates=[trunc_iso],
            tol=0.0,
        )
        assert rep_in_u.passed is True
        assert rep_in_u.max_abs_diff == 0.0
        assert rep_in_u.first_violation is None

        # 3. Native universes=["U_alive", "U_hold"] audit passes with zero mismatch cells
        rep_univs = lab.audit_truncation(
            universes=["U_alive", "U_hold"],
            trunc_dates=[trunc_iso],
            tol=0.0,
        )
        assert rep_univs.passed is True
        assert rep_univs.universe_mismatch_cells == 0

        # 4. Deliberately leaky callback populates per_key_max_diff and exact first_violation
        def leaky_cb(sub: al.AlfarsLab) -> dict[str, al.Factor]:
            clean = sub.factor.eval("close")
            # Leak the full-horizon mean of `close` (depends on future dates after trunc_date!)
            raw_vals = clean.values.copy()
            global_mean = float(np.nanmean(raw_vals))
            leaked_vals = np.where(np.isfinite(raw_vals), raw_vals - global_mean, np.nan)
            sub_dates = [dt.date.fromisoformat(d) for d in clean.date_strs]
            leaky = sub.factor.from_matrix(
                sub_dates, list(clean.symbols), leaked_vals, name="leaky"
            )
            return {"clean": clean, "leaky": leaky}

        rep_leak = lab.audit_truncation(leaky_cb, trunc_dates=[trunc_iso], tol=0.0)
        assert rep_leak.passed is False
        assert rep_leak.per_key_max_diff["clean"] == 0.0
        assert rep_leak.per_key_max_diff["leaky"] > 0.0
        fv = rep_leak.first_violation
        assert fv is not None
        assert fv["key"] == "leaky"
        assert fv["trunc_date"] == trunc_iso
        assert ISO_DATE_RE.match(fv["trade_date"])
        assert fv["symbol"] in set(f_in_u.symbols)
        assert fv["abs_diff"] > 0.0


# ---------------------------------------------------------------------------
# AF-101: BacktestComparison.from_results, lab.run_pipelines, conversion_funnel
# ---------------------------------------------------------------------------


def test_af101_run_pipelines_from_results_and_conversion_funnel(tmp_path: Path):
    """AF-101: BacktestComparison.from_results accepts PipelineRun & BacktestResult;
    lab.run_pipelines returns PipelineComparison (.runs, .comparison, .summary_table,
    .pbo); PipelineRun.conversion_funnel returns paper-to-live monetization stages."""
    panel_path, cal_path, dates, _ = _write_synthetic_market_parquet(
        tmp_path, n_days=85, n_assets=20, seed=101, predictive_open=True
    )
    fit_win = (dates[0].isoformat(), dates[39].isoformat())
    inf_win = (dates[40].isoformat(), dates[-1].isoformat())
    factors = {"f1": "sig_main", "f2": "sig_aux"}
    opt_spec = al.BookSpec(solver="kkt", mode="long_only", max_weight=0.20)
    exec_spec = al.ExecutionSpec(
        sizing="nav",
        execution="open",
        booksize=100_000.0,
        fee=0.0002,
        slippage=0.0002,
        lot_size=10,
        tradable=False,
    )

    ladder = {
        "ew": al.Pipeline(
            name="ew",
            factors=factors,
            models={"ew": al.LinearSpec(model="equal_weight", label=None)},
            optimizer=opt_spec,
            execution=exec_spec,
        ),
        "ridge": al.Pipeline(
            name="ridge",
            factors=factors,
            models={
                "r": al.LinearSpec(
                    model="ridge",
                    alpha=5.0,
                    label="cs_rank_gauss(fwd_ret(open, 1))",
                    cadence_days=20,
                )
            },
            optimizer=opt_spec,
            execution=exec_spec,
        ),
        "lgbm": al.Pipeline(
            name="lgbm",
            factors=factors,
            models={
                "g": al.LgbmSpec(
                    label="cs_rank_gauss(fwd_ret(open, 1))",
                    cadence_days=20,
                    n_estimators=10,
                )
            },
            optimizer=opt_spec,
            execution=exec_spec,
        ),
    }

    with _open_lab(panel_path, cal_path, dates) as lab:
        pc = lab.run_pipelines(ladder, fit_window=fit_win, inference_window=inf_win)
        assert isinstance(pc, al.PipelineComparison)
        assert set(pc.runs.keys()) == {"ew", "ridge", "lgbm"}
        assert isinstance(pc.comparison, al.BacktestComparison)

        pm_df = pc.summary_table(detail="pm")
        assert isinstance(pm_df, pl.DataFrame)
        assert pm_df.height == 3
        assert "cvar_95" in pm_df.columns
        assert "max_underwater_days" in pm_df.columns

        pbo_res = pc.pbo(n_subperiods=4)
        assert "pbo" in pbo_res
        assert 0.0 <= float(pbo_res["pbo"]) <= 1.0

        # BacktestComparison.from_results mixing PipelineRun and BacktestResult
        direct_bt = lab.backtest(
            lab.factor.eval("sig_main"),
            top_k=5,
            exec=exec_spec,
            window=inf_win,
        )
        mixed = al.BacktestComparison.from_results(
            {"from_pipe": pc.runs["ew"], "from_bt": direct_bt}
        )
        assert isinstance(mixed, al.BacktestComparison)
        mixed_tbl = mixed.summary_table(as_polars=True)
        assert set(mixed_tbl["strategy"].to_list()) == {"from_pipe", "from_bt"}

        # PipelineRun.conversion_funnel
        funnel = pc.runs["ew"].conversion_funnel(groups=5)
        assert isinstance(funnel, pl.DataFrame)
        stages = funnel["stage"].to_list()
        for expected_stage in (
            "Broad Top-Q (Paper)",
            "Broad Top-Q (Live)",
            "Zero-Cost Opt Target",
            "Base Friction (No Lot)",
            "Base Friction (With Lot)",
        ):
            assert expected_stage in stages, f"missing stage {expected_stage!r} in {stages}"


# ---------------------------------------------------------------------------
# AF-102: run_pseudo_prod bar replay, compare_matrix, audit_parity, matching guards
# ---------------------------------------------------------------------------


def test_af102_pseudo_prod_bar_replay_and_matrix_parity(tmp_path: Path):
    """AF-102: run_pseudo_prod(matching='bar') runs chronological replay with tight
    signal/weight parity against Matrix run_pipeline and audit_parity; matching='snapshot'
    and 'lob' enforce ValueError without matching_source and NotImplementedError with it."""
    panel_path, cal_path, dates, _ = _write_synthetic_market_parquet(
        tmp_path, n_days=60, n_assets=18, seed=102
    )
    eval_win = (dates[25].isoformat(), dates[45].isoformat())
    exec_spec = al.ExecutionSpec(
        sizing="nav",
        execution="open",
        booksize=250_000.0,
        fee=0.0,
        slippage=0.0,
        tradable=False,
    )
    pipe = al.Pipeline(
        name="pp_parity",
        factors={"f1": "sig_main", "f2": "sig_aux"},
        models={"ew": al.LinearSpec(model="equal_weight", label=None, feature_transform="cs_rank")},
        optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.20, rebalance_every=1),
        execution=exec_spec,
    )

    with _open_lab(panel_path, cal_path, dates) as lab:
        mat_run = lab.run_pipeline(pipe, inference_window=eval_win, run_backtest=True)
        pp = lab.run_pseudo_prod(
            pipe,
            window=eval_win,
            initial_cash=250_000.0,
            matching="bar",
        )
        assert isinstance(pp, al.PseudoProdResult)
        assert pp.matching == "bar"
        assert len(pp.dates) > 10
        assert pp.to_polars().height == len(pp.dates)

        cmp = pp.compare_matrix(mat_run)
        assert cmp["signal_max_abs_diff"] <= 1e-6
        assert cmp["weight_max_abs_diff"] <= 1e-3
        assert cmp["passed"] is True

        parity = lab.audit_parity(pipe, window=eval_win, initial_cash=250_000.0)
        assert parity["signal_max_abs_diff"] <= 1e-6
        assert parity["weight_max_abs_diff"] <= 1e-3
        assert parity["passed"] is True

        # Matching guards for intraday tiers (AF-108 implemented in v0.12.0; bar-only panel lacks depth/MBO schema)
        for tier in ("snapshot", "lob"):
            with pytest.raises(ValueError, match="matching_source"):
                lab.run_pseudo_prod(pipe, window=eval_win, matching=tier)
            with pytest.raises(ValueError):
                lab.run_pseudo_prod(
                    pipe,
                    window=eval_win,
                    matching=tier,
                    matching_source=al.TableSource(panel_path),
                )


# ---------------------------------------------------------------------------
# AF-103: ExecutionSpec lot_rounding="greedy_topup" and extra_lag_sessions
# ---------------------------------------------------------------------------


def test_af103_executionspec_lot_rounding_greedy_topup_and_extra_lag(tmp_path: Path):
    """AF-103: lot_rounding='greedy_topup' materially reduces idle cash vs 'floor' on
    small-NAV lot_size=10 backtest; extra_lag_sessions=1 shifts returns causally;
    extra_lag_sessions=-1 raises ValueError."""
    with pytest.raises(ValueError):
        al.ExecutionSpec(extra_lag_sessions=-1)

    panel_path, cal_path, dates, _ = _write_synthetic_market_parquet(
        tmp_path, n_days=55, n_assets=15, seed=103, base_price=120.0
    )
    with _open_lab(panel_path, cal_path, dates) as lab:
        sig = lab.factor.eval("sig_main")
        # 10 holdings at ~3000 RMB each with 1 lot (~1200 RMB): floor buys 2 lots (2400),
        # leaving ~20% idle cash; greedy_topup deploys residual cash into extra lots.
        opt = lab.opt.optimize(
            sig,
            spec=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.10, rebalance_every=5),
            window=(dates[10].isoformat(), dates[-1].isoformat()),
        )
        bt_floor = lab.backtest(
            opt,
            exec=al.ExecutionSpec(
                sizing="nav",
                execution="open",
                booksize=30_000.0,
                allow_cash=True,
                lot_size=10,
                lot_rounding="floor",
                fee=0.0,
                slippage=0.0,
                tradable=False,
            ),
        )
        bt_topup = lab.backtest(
            opt,
            exec=al.ExecutionSpec(
                sizing="nav",
                execution="open",
                booksize=30_000.0,
                allow_cash=True,
                lot_size=10,
                lot_rounding="greedy_topup",
                fee=0.0,
                slippage=0.0,
                tradable=False,
            ),
        )
        mean_cash_floor = float(np.mean(bt_floor["cash_ratio"][1:]))
        mean_cash_topup = float(np.mean(bt_topup["cash_ratio"][1:]))
        assert mean_cash_floor > 0.10
        assert mean_cash_topup < mean_cash_floor - 0.05, (
            f"expected greedy_topup cash ({mean_cash_topup:.4f}) << floor ({mean_cash_floor:.4f})"
        )

        # extra_lag_sessions=1 causally shifts signal by 1 session (matches delay(sig_main, 1))
        sig_delayed = lab.factor.eval("delay(sig_main, 1)")
        bt_lag0 = lab.backtest(
            sig,
            top_k=5,
            warmup=5,
            exec=al.ExecutionSpec(
                execution="open",
                extra_lag_sessions=0,
                fee=0.0,
                slippage=0.0,
                tradable=False,
            ),
        )
        bt_lag1 = lab.backtest(
            sig,
            top_k=5,
            warmup=5,
            exec=al.ExecutionSpec(
                execution="open",
                extra_lag_sessions=1,
                fee=0.0,
                slippage=0.0,
                tradable=False,
            ),
        )
        bt_manual_delay = lab.backtest(
            sig_delayed,
            top_k=5,
            warmup=6,
            exec=al.ExecutionSpec(
                execution="open",
                extra_lag_sessions=0,
                fee=0.0,
                slippage=0.0,
                tradable=False,
            ),
        )
        r0 = np.asarray(bt_lag0["returns"], dtype=float)
        r1 = np.asarray(bt_lag1["returns"], dtype=float)
        rm = np.asarray(bt_manual_delay["returns"], dtype=float)
        assert not np.allclose(r0[10:], r1[10:], atol=1e-9)
        np.testing.assert_allclose(r1[10:], rm[10:], atol=1e-12, rtol=0.0)


# ---------------------------------------------------------------------------
# AF-104: predict_live unknown symbol guard, mask=None override, universe=, state
# ---------------------------------------------------------------------------


def test_af104_predict_live_unknown_symbol_mask_override_and_state(tmp_path: Path):
    """AF-104: unknown_initial_policy='error' raises ValueError vs 'ignore' succeeds;
    explicit mask=None overrides lab.default_mask in eval/eval_many/predict_live;
    explicit universe='U_alive' with omitted mask does not apply lab.default_mask;
    LivePrediction exposes unmasked lag=0 ref_prices, universe_flags, max_weight_caps."""
    panel_path, cal_path, dates, codes = _write_synthetic_market_parquet(
        tmp_path, n_days=40, n_assets=20, seed=104
    )
    with _open_lab(panel_path, cal_path, dates) as lab:
        lab.universe.register(al.UniverseSpec("U_alive", "close > 0.0"))
        lab.universe.register(al.UniverseSpec("U_tight", "tight_flag > 0.5"))
        lab.set_default_mask("U_tight")

        # 1. eval / eval_many mask precedence vs lab.default_mask
        f_default = lab.factor.eval("close")
        f_unmasked = lab.factor.eval("close", mask=None)
        f_univ = lab.factor.eval("close", universe="U_alive")
        assert np.isnan(f_default.values[-1]).sum() == 10
        assert np.isfinite(f_unmasked.values[-1]).all()
        assert np.isfinite(f_univ.values[-1]).all()

        m_default = lab.factor.eval_many({"c": "close"})["factors"]["c"]
        m_unmasked = lab.factor.eval_many({"c": "close"}, mask=None)["factors"]["c"]
        m_univ = lab.factor.eval_many({"c": "close"}, universe="U_alive")["factors"]["c"]
        assert np.isnan(m_default.values[-1]).sum() == 10
        assert np.isfinite(m_unmasked.values[-1]).all()
        assert np.isfinite(m_univ.values[-1]).all()

        # BLOCKER 3 regression: eval_many_raw honors universe= precedence over lab.default_mask
        mr_default = lab.factor.eval_many_raw({"c": "close"})["values"]["c"]
        mr_unmasked = lab.factor.eval_many_raw({"c": "close"}, mask=None)["values"]["c"]
        mr_univ = lab.factor.eval_many_raw({"c": "close"}, universe="U_alive")["values"]["c"]
        assert np.isnan(mr_default[-1]).sum() == 10
        assert np.isfinite(mr_unmasked[-1]).all()
        assert np.isfinite(mr_univ[-1]).all()

        # 2. predict_live unknown_initial_policy="error" vs "ignore"
        pipe = al.Pipeline(
            factors={"f": "sig_main"},
            universes=[
                al.UniverseSpec("U_alive", "close > 0.0"),
                al.UniverseSpec("U_tight", "tight_flag > 0.5"),
            ],
            optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.15),
        )
        with pytest.raises(ValueError, match="UNKNOWN_999.SH"):
            lab.predict_live(
                pipe,
                current_weights={"UNKNOWN_999.SH": 0.5},
                unknown_initial_policy="error",
            )

        live_ign = lab.predict_live(
            pipe,
            current_weights={"UNKNOWN_999.SH": 0.5},
            unknown_initial_policy="ignore",
        )
        assert live_ign.target_weights is not None

        # 3. predict_live explicit mask=None overrides lab.default_mask
        live_masked = lab.predict_live(pipe)
        live_unmasked = lab.predict_live(pipe, mask=None)
        assert np.isnan(live_masked.signal).sum() == 10
        assert np.isfinite(live_unmasked.signal).all()

        # 4. LivePrediction exposes unmasked lag=0 ref_prices, universe_flags, max_weight_caps
        raw_close_last = lab.factor.eval_raw("close", mask=None)["values"][-1]
        assert live_masked.ref_prices is not None
        assert np.isfinite(live_masked.ref_prices).all()
        np.testing.assert_allclose(live_masked.ref_prices, raw_close_last, atol=1e-12, rtol=0.0)

        assert "U_alive" in live_masked.universe_flags
        assert "U_tight" in live_masked.universe_flags
        assert int(np.sum(live_masked.universe_flags["U_alive"])) == len(codes)
        assert int(np.sum(live_masked.universe_flags["U_tight"])) == 10

        assert live_masked.max_weight_caps is not None
        np.testing.assert_allclose(
            live_masked.max_weight_caps,
            np.full(len(codes), 0.15),
            atol=1e-12,
            rtol=0.0,
        )


# ---------------------------------------------------------------------------
# AF-105: Named LGBM feature_importance, ISO window dates, subsample bagging_freq guard
# ---------------------------------------------------------------------------


def test_af105_strat_lgbm_named_importance_iso_dates_and_subsample_guard(tmp_path: Path):
    """AF-105: StratLgbmResearch.windows[i]['feature_importance'] is dict[str, float]
    keyed by factor names; training_start/end & inference_start/end are ISO YYYY-MM-DD
    strings on both LGBM and Linear; lgbm_params={'subsample': 0.8} sets bagging_freq==1."""
    panel_path, cal_path, dates, _ = _write_synthetic_market_parquet(
        tmp_path, n_days=80, n_assets=20, seed=105, predictive_open=True
    )
    fit_win = (dates[0].isoformat(), dates[44].isoformat())
    inf_win = (dates[45].isoformat(), dates[-1].isoformat())
    feats = {
        "alpha_sig": "sig_main",
        "alpha_mom": "close / delay(close, 5) - 1.0",
        "alpha_aux": "sig_aux",
    }

    with _open_lab(panel_path, cal_path, dates) as lab:
        res_lgbm = lab.strat.research_lgbm(
            feats,
            label="cs_rank_gauss(fwd_ret(open, 1))",
            fit_window=fit_win,
            inference_window=inf_win,
            cadence_days=20,
            n_estimators=12,
            lgbm_params={"subsample": 0.8},
        )
        assert res_lgbm.parameters["bagging_fraction"] == pytest.approx(0.8)
        assert res_lgbm.parameters["bagging_freq"] == 1
        assert len(res_lgbm.windows) >= 1

        w0_lgbm = res_lgbm.windows[0]
        for key in ("training_start", "training_end", "inference_start", "inference_end"):
            val = w0_lgbm[key]
            assert isinstance(val, str), f"LGBM {key} must be ISO str, got {type(val)}"
            assert ISO_DATE_RE.match(val), f"LGBM {key}={val!r} not YYYY-MM-DD"
            assert dt.date.fromisoformat(val).isoformat() == val
        assert w0_lgbm["training_end"] < w0_lgbm["inference_start"]

        fi = w0_lgbm["feature_importance"]
        assert isinstance(fi, dict)
        assert list(fi.keys()) == w0_lgbm["feature_names"]
        assert set(fi.keys()) == set(feats.keys())
        assert all(isinstance(v, float) and np.isfinite(v) for v in fi.values())

        res_lin = lab.strat.research_linear(
            feats,
            model="ridge",
            alpha=2.0,
            label="cs_rank_gauss(fwd_ret(open, 1))",
            fit_window=fit_win,
            inference_window=inf_win,
            cadence_days=20,
        )
        assert len(res_lin.windows) >= 1
        w0_lin = res_lin.windows[0]
        for key in ("training_start", "training_end", "inference_start", "inference_end"):
            val = w0_lin[key]
            assert isinstance(val, str), f"Linear {key} must be ISO str, got {type(val)}"
            assert ISO_DATE_RE.match(val), f"Linear {key}={val!r} not YYYY-MM-DD"
            assert dt.date.fromisoformat(val).isoformat() == val
        assert w0_lin["training_end"] < w0_lin["inference_start"]


# ---------------------------------------------------------------------------
# Review regressions: extra_lag on opt/pseudo-prod, hold_off_cadence 0-trade,
# and lab.opt.backtest(lot_rounding=..., extra_lag_sessions=...)
# ---------------------------------------------------------------------------


def test_v0110_review_regressions_extra_lag_off_cadence_and_opt_backtest_kwargs(tmp_path: Path):
    """Regressions for BLOCKER 1 (extra_lag in closed-loop opt & pseudo-prod),
    BLOCKER 2 (zero turnover on hold_off_cadence days despite overnight gaps),
    WARNING 2 (implicit cadence anchor parity), and WARNING 3 (OptNS.backtest
    direct lot_rounding & extra_lag_sessions kwargs)."""
    panel_path, cal_path, dates, _ = _write_synthetic_market_parquet(
        tmp_path, n_days=65, n_assets=18, seed=110, base_price=120.0
    )
    eval_win = (dates[20].isoformat(), dates[45].isoformat())
    opt_spec = al.BookSpec(solver="kkt", mode="long_only", max_weight=0.15, rebalance_every=1)

    with _open_lab(panel_path, cal_path, dates) as lab:
        sig = lab.factor.eval("sig_main")

        # 1. BLOCKER 1a: closed-loop lab.backtest(sig, optimizer=opt_spec, extra_lag_sessions=1)
        bt_opt_lag0 = lab.backtest(
            sig,
            optimizer=opt_spec,
            window=eval_win,
            execution="open",
            booksize=100_000.0,
            fee=0.0,
            slippage=0.0,
            tradable=False,
            extra_lag_sessions=0,
        )
        bt_opt_lag1 = lab.backtest(
            sig,
            optimizer=opt_spec,
            window=eval_win,
            execution="open",
            booksize=100_000.0,
            fee=0.0,
            slippage=0.0,
            tradable=False,
            extra_lag_sessions=1,
        )
        r_opt0 = np.asarray(bt_opt_lag0["returns"], dtype=float)
        r_opt1 = np.asarray(bt_opt_lag1["returns"], dtype=float)
        assert not np.allclose(r_opt0[2:], r_opt1[2:], atol=1e-9), (
            "closed-loop optimizer backtest ignored extra_lag_sessions=1"
        )

        # 2. BLOCKER 1b: run_pseudo_prod honors ExecutionSpec(extra_lag_sessions=1)
        pipe_daily = al.Pipeline(
            name="pp_lag_check",
            factors={"f": "sig_main"},
            optimizer=opt_spec,
        )
        exec_lag0 = al.ExecutionSpec(
            sizing="nav",
            execution="open",
            booksize=100_000.0,
            fee=0.0,
            slippage=0.0,
            tradable=False,
            extra_lag_sessions=0,
        )
        exec_lag1 = al.ExecutionSpec(
            sizing="nav",
            execution="open",
            booksize=100_000.0,
            fee=0.0,
            slippage=0.0,
            tradable=False,
            extra_lag_sessions=1,
        )
        pp_lag0 = lab.run_pseudo_prod(
            pipe_daily,
            window=eval_win,
            initial_cash=100_000.0,
            execution=exec_lag0,
        )
        pp_lag1 = lab.run_pseudo_prod(
            pipe_daily,
            window=eval_win,
            initial_cash=100_000.0,
            execution=exec_lag1,
        )
        assert not np.allclose(pp_lag0.signals, pp_lag1.signals, atol=1e-9)
        np.testing.assert_allclose(pp_lag1.signals[1:], pp_lag0.signals[:-1], atol=1e-12, rtol=0.0)
        assert not np.allclose(pp_lag0.daily_returns[2:], pp_lag1.daily_returns[2:], atol=1e-9)

        # 3. WARNING 3: lab.opt.backtest accepts lot_rounding= & extra_lag_sessions= directly
        opt_bt_floor = lab.opt.backtest(
            sig,
            dates[20].isoformat(),
            dates[45].isoformat(),
            spec=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.10, rebalance_every=5),
            execution="open",
            booksize=30_000.0,
            fee=0.0,
            slippage=0.0,
            tradable=False,
            lot_size=10,
            lot_rounding="floor",
            extra_lag_sessions=0,
        )
        opt_bt_topup = lab.opt.backtest(
            sig,
            dates[20].isoformat(),
            dates[45].isoformat(),
            spec=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.10, rebalance_every=5),
            execution="open",
            booksize=30_000.0,
            fee=0.0,
            slippage=0.0,
            tradable=False,
            lot_size=10,
            lot_rounding="greedy_topup",
            extra_lag_sessions=0,
        )
        opt_bt_lag1 = lab.opt.backtest(
            sig,
            dates[20].isoformat(),
            dates[45].isoformat(),
            spec=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.10, rebalance_every=1),
            execution="open",
            booksize=100_000.0,
            fee=0.0,
            slippage=0.0,
            tradable=False,
            extra_lag_sessions=1,
        )
        opt_bt_lag0 = lab.opt.backtest(
            sig,
            dates[20].isoformat(),
            dates[45].isoformat(),
            spec=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.10, rebalance_every=1),
            execution="open",
            booksize=100_000.0,
            fee=0.0,
            slippage=0.0,
            tradable=False,
            extra_lag_sessions=0,
        )
        assert float(np.mean(opt_bt_topup["cash_ratio"][1:])) < float(
            np.mean(opt_bt_floor["cash_ratio"][1:])
        )
        assert not np.allclose(
            np.asarray(opt_bt_lag0["returns"], dtype=float)[2:],
            np.asarray(opt_bt_lag1["returns"], dtype=float)[2:],
            atol=1e-9,
        )

        # 4. BLOCKER 2 + WARNING 2: run_pseudo_prod with rebalance_every=3 (no explicit anchor)
        # produces 0.0 turnover & untouched cash on every hold_off_cadence session despite
        # overnight gaps (open[t] != close[t-1]), and matches Matrix cadence phase.
        exec_cad = al.ExecutionSpec(
            sizing="nav",
            execution="open",
            booksize=200_000.0,
            fee=0.001,
            slippage=0.0,
            tradable=False,
        )
        pipe_cad3 = al.Pipeline(
            name="pp_cad3",
            factors={"f": "sig_main"},
            optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.20, rebalance_every=3),
            execution=exec_cad,
        )
        mat_cad3 = lab.run_pipeline(pipe_cad3, inference_window=eval_win, run_backtest=True)
        pp_cad3 = lab.run_pseudo_prod(pipe_cad3, window=eval_win, initial_cash=200_000.0)
        df_cad = pp_cad3.to_polars()
        statuses = df_cad["solver_status"].to_list()
        turnovers = df_cad["turnover_1way"].to_list()
        cashes = df_cad["cash"].to_list()
        hold_indices = [i for i, st in enumerate(statuses) if st == "hold_off_cadence"]
        assert len(hold_indices) >= 10, f"expected >=10 hold_off_cadence days, got {statuses}"
        for idx in hold_indices:
            assert turnovers[idx] == 0.0, f"non-zero turnover {turnovers[idx]} on hold day {idx}"
            if idx > 0:
                assert cashes[idx] == pytest.approx(cashes[idx - 1], abs=1e-9), (
                    f"cash changed on hold day {idx}: {cashes[idx - 1]} -> {cashes[idx]}"
                )
        cmp_cad = pp_cad3.compare_matrix(mat_cad3)
        assert cmp_cad["solver_status_match_rate"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# AF-109: Canonical feature column ordering parity under colsample / feature_fraction
# ---------------------------------------------------------------------------


def test_af109_predict_live_lgbm_feature_order_colsample_parity(tmp_path: Path):
    """AF-109: run_pipeline and predict_live enforce identical canonical feature column
    ordering for LgbmSpec and LinearSpec when colsample_bytree < 1.0 or
    feature_fraction < 1.0 under non-alphabetical 8-factor dict insertion order,
    while preserving explicit non-alphabetical spec.features order verbatim."""
    panel_path, cal_path, dates, _ = _write_synthetic_market_parquet(
        tmp_path, n_days=95, n_assets=24, seed=109, predictive_open=True
    )
    fit_win = (dates[0].isoformat(), dates[49].isoformat())
    inf_win = (dates[50].isoformat(), dates[84].isoformat())
    # Check both window 0 (t=58) and post-refit window 1 (t=76).
    check_exec_indices = (58, 76)

    # 8 factors in deliberately non-alphabetical insertion order with heterogeneous
    # referenced fields so eval_many field-chunk packing also differs from insertion order.
    non_alpha_factors = {
        "z_mom_5": "close / delay(close, 5) - 1.0",
        "m_sig_main": "sig_main",
        "b_hl_spread": "(high - low) / close",
        "y_vol_ratio": "volume / ts_mean(volume, 5)",
        "a_sig_aux": "sig_aux",
        "q_vwap_bias": "(close - vwap) / vwap",
        "d_intraday": "(close - open) / open",
        "k_mom_3": "close / delay(close, 3) - 1.0",
    }
    expected_sorted_names = sorted(non_alpha_factors.keys())
    assert list(non_alpha_factors.keys()) != expected_sorted_names

    # Reversed insertion order of the exact same 8 factors must produce bit-identical results.
    reversed_factors = dict(reversed(list(non_alpha_factors.items())))
    assert list(reversed_factors.keys()) != list(non_alpha_factors.keys())

    # Explicit non-alphabetical feature subset must be preserved verbatim in both paths.
    explicit_non_alpha = [
        "z_mom_5",
        "a_sig_aux",
        "q_vwap_bias",
        "b_hl_spread",
        "m_sig_main",
        "d_intraday",
    ]
    assert explicit_non_alpha != sorted(explicit_non_alpha)

    with _open_lab(panel_path, cal_path, dates) as lab:
        # 1. Omitted spec.features with colsample_bytree=0.8 AND feature_fraction=0.7
        for param_name, param_val in (
            ("colsample_bytree", 0.8),
            ("feature_fraction", 0.7),
        ):
            lgbm_spec = al.LgbmSpec(
                label="cs_rank_gauss(fwd_ret(vwap, 3))",
                cadence_days=20,
                n_estimators=20,
                feature_transform="cs_rank",
                lgbm_params={param_name: param_val},
            )
            pipe = al.Pipeline(factors=non_alpha_factors, models={"lgbm": lgbm_spec})
            run = lab.run_pipeline(
                pipe,
                fit_window=fit_win,
                inference_window=inf_win,
                run_backtest=False,
            )

            # Verify canonical sorted feature_names & feature_importance alignment.
            lgbm_model = run.models["lgbm"]
            assert len(lgbm_model.windows) >= 2
            w0 = lgbm_model.windows[0]
            assert w0["feature_names"] == expected_sorted_names
            assert list(w0["feature_importance"].keys()) == expected_sorted_names

            # Verify dict insertion order invariance across Pipeline runs.
            pipe_rev = al.Pipeline(factors=reversed_factors, models={"lgbm": lgbm_spec})
            run_rev = lab.run_pipeline(
                pipe_rev,
                fit_window=fit_win,
                inference_window=inf_win,
                run_backtest=False,
            )
            fin_all = np.isfinite(run.signal.values)
            assert np.array_equal(fin_all, np.isfinite(run_rev.signal.values))
            assert float(np.max(np.abs(run.signal.values[fin_all] - run_rev.signal.values[fin_all]))) == 0.0

            # Verify run_pipeline vs predict_live parity across multiple walk-forward windows.
            sig_dates = list(run.signal.date_strs)
            for exec_t in check_exec_indices:
                as_of_iso = dates[exec_t - 1].isoformat()
                exec_iso = dates[exec_t].isoformat()
                live = lab.predict_live(pipe, as_of=as_of_iso, fit_window=fit_win)

                row_idx = sig_dates.index(exec_iso)
                mat_row = run.signal.values[row_idx]
                assert list(live.symbols) == list(run.signal.symbols)
                assert np.array_equal(np.isnan(live.signal), np.isnan(mat_row))
                fin = np.isfinite(mat_row)
                assert fin.sum() >= 15
                max_abs_diff = float(np.max(np.abs(live.signal[fin] - mat_row[fin])))
                assert max_abs_diff < 1e-12, (
                    f"{param_name}={param_val} exec_t={exec_t}: max_abs_diff={max_abs_diff}"
                )

        # 2. Explicit non-alphabetical LgbmSpec(features=[...]) under colsample_bytree=0.8
        #    and feature_fraction=0.7 preserves explicit order verbatim in both paths.
        for param_name, param_val in (
            ("colsample_bytree", 0.8),
            ("feature_fraction", 0.7),
        ):
            explicit_spec = al.LgbmSpec(
                label="cs_rank_gauss(fwd_ret(vwap, 3))",
                cadence_days=20,
                n_estimators=20,
                feature_transform="cs_rank",
                lgbm_params={param_name: param_val},
                features=explicit_non_alpha,
            )
            pipe_exp = al.Pipeline(factors=non_alpha_factors, models={"lgbm": explicit_spec})
            run_exp = lab.run_pipeline(
                pipe_exp,
                fit_window=fit_win,
                inference_window=inf_win,
                run_backtest=False,
            )
            w0_exp = run_exp.models["lgbm"].windows[0]
            assert w0_exp["feature_names"] == explicit_non_alpha
            assert list(w0_exp["feature_importance"].keys()) == explicit_non_alpha

            sig_dates_exp = list(run_exp.signal.date_strs)
            for exec_t in check_exec_indices:
                as_of_iso = dates[exec_t - 1].isoformat()
                exec_iso = dates[exec_t].isoformat()
                live_exp = lab.predict_live(pipe_exp, as_of=as_of_iso, fit_window=fit_win)
                mat_row = run_exp.signal.values[sig_dates_exp.index(exec_iso)]
                assert np.array_equal(np.isnan(live_exp.signal), np.isnan(mat_row))
                fin = np.isfinite(mat_row)
                assert fin.sum() >= 15
                max_abs_diff = float(np.max(np.abs(live_exp.signal[fin] - mat_row[fin])))
                assert max_abs_diff < 1e-12, (
                    f"explicit features {param_name}={param_val} exec_t={exec_t}: "
                    f"max_abs_diff={max_abs_diff}"
                )

        # 3. LinearSpec parity under non-alphabetical dict (omitted & explicit features)
        for lin_feats in (None, explicit_non_alpha):
            lin_spec = al.LinearSpec(
                model="lasso_cv",
                label="cs_rank_gauss(fwd_ret(vwap, 3))",
                cadence_days=20,
                feature_transform="cs_rank",
                features=lin_feats,
            )
            pipe_lin = al.Pipeline(factors=non_alpha_factors, models={"lin": lin_spec})
            run_lin = lab.run_pipeline(
                pipe_lin,
                fit_window=fit_win,
                inference_window=inf_win,
                run_backtest=False,
            )
            exec_t = check_exec_indices[0]
            live_lin = lab.predict_live(
                pipe_lin,
                as_of=dates[exec_t - 1].isoformat(),
                fit_window=fit_win,
            )
            mat_row = run_lin.signal.values[list(run_lin.signal.date_strs).index(dates[exec_t].isoformat())]
            assert np.array_equal(np.isnan(live_lin.signal), np.isnan(mat_row))
            fin = np.isfinite(mat_row)
            assert fin.sum() >= 15
            max_abs_diff = float(np.max(np.abs(live_lin.signal[fin] - mat_row[fin])))
            assert max_abs_diff < 1e-12, (
                f"LinearSpec features={lin_feats}: max_abs_diff={max_abs_diff}"
            )
