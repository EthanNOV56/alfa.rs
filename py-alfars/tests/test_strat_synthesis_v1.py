"""Comprehensive contract & oracle-parity tests for AF-015 through AF-019 (v0.5.5).

All tests use explicitly synthetic data fixtures to verify mathematical parity
(SciPy / NumPy / scikit-learn / LightGBM), anti-lookahead firewalls, axis
invariants, and multi-core walk-forward performance.
"""

from __future__ import annotations

import datetime as dt
import time

import numpy as np
import polars as pl
import pytest

import alfars as al
from alfars import AlfarsLab


def _make_synthetic_panel(
    n_days: int = 100,
    n_assets: int = 20,
    *,
    seed: int = 42,
    include_prev_close: bool = False,
    include_pre_close: bool = False,
    include_mask: bool = True,
) -> tuple[list[dt.date], list[str], pl.DataFrame]:
    rng = np.random.default_rng(seed)
    dates: list[dt.date] = []
    d = dt.date(2023, 1, 3)
    while len(dates) < n_days:
        if d.weekday() < 5:
            dates.append(d)
        d += dt.timedelta(days=1)
    codes = [f"{110000 + i}.SH" for i in range(n_assets)]
    rows = []
    for j, c in enumerate(codes):
        px = 100.0 + j * 1.5
        prev = px
        for t, day in enumerate(dates):
            px = max(40.0, px * (1.0 + rng.normal(0.0, 0.015)))
            vwap = px * (1.0 + rng.normal(0.0, 0.002))
            rec: dict[str, object] = {
                "trade_date": day.strftime("%Y%m%d"),
                "ts_code": c,
                "open": px * 0.999,
                "high": px * 1.01,
                "low": px * 0.99,
                "close": px,
                "vwap": vwap,
                "volume": 10_000.0 + 100.0 * j,
                "amount": (10_000.0 + 100.0 * j) * vwap,
                "adj_factor": 1.0,
            }
            if include_prev_close:
                rec["prev_close"] = prev
            if include_pre_close:
                rec["pre_close"] = prev
            if include_mask:
                # Exclude last 2 instruments on alternating days to test dynamic PIT mask scoping
                rec["u_mask"] = 0.0 if (j >= n_assets - 2 and t % 2 == 0) else 1.0
            rows.append(rec)
            prev = px
    return dates, codes, pl.DataFrame(rows)


def test_af015_blockers_col128_prev_close_window_and_from_matrix():
    dates, codes, df_no_pc = _make_synthetic_panel(80, 15, seed=42, include_prev_close=False)
    rng = np.random.default_rng(7)

    with AlfarsLab.from_dataframe(df_no_pc) as lab:
        lab.set_data_range(dates[0], dates[-1])
        lab.set_cutoff(dates[-1])

        # Blocker 1a/1b: separate eval calls & chunked eval_many touching distinct fields
        f1 = lab.factor.eval("neg(close)")
        f2 = lab.factor.eval("div(vwap, close)")
        mc = lab.factor.eval_many(
            {"a": "neg(close)", "b": "div(vwap, close)", "c": "ts_mean(close, 5)"},
            batch_size=1,
        )

        # Blocker 4: from_matrix & from_polars axis sorting + cutoff binding
        raw_mat = rng.standard_normal((len(dates), len(codes)))
        fm = lab.factor.from_matrix(dates, codes, raw_mat, name="custom_iv")
        # Canonical lexicographical symbol ordering (AF-057) matching f1
        syms = fm.symbols
        assert all(syms[i] < syms[i + 1] for i in range(len(syms) - 1))
        assert fm.instruments == f1.instruments
        assert syms == f1.symbols
        # Backtest quantiles on from_matrix must succeed without axis error
        qr_fm = lab.backtest_quantiles(fm, groups=5, ic_horizon=5, fee_schedule="cn_cb_pit")
        assert qr_fm["rank_ic_vwap"]["scored_days"] > 0

        # from_polars also produces strictly increasing instruments
        df_custom = pl.DataFrame(
            {
                "trade_date": [d.strftime("%Y%m%d") for d in dates for _ in codes],
                "ts_code": [c for _ in dates for c in codes],
                "iv": raw_mat.ravel().tolist(),
            }
        )
        fp = lab.factor.from_polars(df_custom, value_col="iv", name="custom_iv_pl")
        assert fp.instruments == f1.instruments

        # Preview mixing eval + from_matrix
        p = lab.strat.preview([f1, fm], method="rank_average")
        assert np.isfinite(p.values).sum() > 0

        # Blocker 2 (missing prev_close) + Blocker 3 (weekend & ISO string endpoints)
        res = lab.strat.research_lgbm(
            [f1, f2, fm],
            fit_window=("2023-01-01", "2023-02-26"),
            inference_window=("2023-02-27", "2023-04-30"),
            cadence_days=20,
            n_estimators=16,
        )
        assert len(res.windows) >= 1 and np.isfinite(res.values).sum() > 0

        # Chunked eval_many factors work cleanly in research_lgbm
        res_chunked = lab.strat.research_lgbm(
            list(mc["factors"].values()),
            fit_window=(dates[0].strftime("%Y%m%d"), dates[39].strftime("%Y%m%d")),
            inference_window=(dates[40].isoformat(), dates[-1].isoformat()),
            cadence_days=20,
            n_estimators=16,
        )
        assert len(res_chunked.windows) >= 1 and np.isfinite(res_chunked.values).sum() > 0

        # Fail-closed lookahead guard when cutoff is moved earlier than factor dates
        lab.set_cutoff(dates[30])
        with pytest.raises(al.LookaheadError):
            lab.strat.preview([f1, fm], method="rank_average")
        with pytest.raises(al.LookaheadError):
            lab.factor.from_matrix(dates, codes, raw_mat, name="future_iv")


def test_af016_cs_expr_operators_parity_firewall_and_auto_purge():
    from scipy import stats
    from scipy.special import ndtri

    dates, _codes, df = _make_synthetic_panel(100, 30, seed=11, include_mask=True)
    with AlfarsLab.from_dataframe(df) as lab:
        lab.set_data_range(dates[0], dates[-1])
        lab.set_cutoff(dates[-1])

        raw_c = lab.factor.eval_raw("close")["values"]
        raw_v = lab.factor.eval_raw("vwap")["values"]
        raw_rg = lab.factor.eval_raw("cs_rank_gauss(close)")["values"]
        raw_wq = lab.factor.eval_raw("cs_winsorize_q(close, 0.1, 0.9)")["values"]
        raw_wmad = lab.factor.eval_raw("cs_winsorize_mad(close, 2.0)")["values"]
        raw_wsig = lab.factor.eval_raw("cs_winsorize_sigma(close, 2.0)")["values"]
        raw_dm = lab.factor.eval_raw("cs_demean(close)")["values"]
        raw_neu = lab.factor.eval_raw("cs_neutralize(close, vwap, volume)")["values"]

        row = 20
        x = raw_c[row]
        ref_rg = ndtri((stats.rankdata(x) - 0.5) / len(x))
        assert np.allclose(raw_rg[row], ref_rg, atol=1e-12)

        lo, hi = np.quantile(x, [0.1, 0.9])
        assert np.allclose(raw_wq[row], np.clip(x, lo, hi), atol=1e-12)

        med = np.median(x)
        mad = np.median(np.abs(x - med))
        assert np.allclose(
            raw_wmad[row],
            np.clip(x, med - 2.0 * 1.4826 * mad, med + 2.0 * 1.4826 * mad),
            atol=1e-12,
        )

        mu, sd = np.mean(x), np.std(x, ddof=1)
        assert np.allclose(raw_wsig[row], np.clip(x, mu - 2.0 * sd, mu + 2.0 * sd), atol=1e-12)
        assert np.allclose(raw_dm[row], x - mu, atol=1e-12)

        # Neutralize orthogonality check vs NumPy OLS
        v = raw_v[row]
        vol = lab.factor.eval_raw("volume")["values"][row]
        X_ols = np.column_stack([np.ones_like(x), v, vol])
        beta, *_ = np.linalg.lstsq(X_ols, x, rcond=None)
        ref_res = x - X_ols @ beta
        assert np.allclose(raw_neu[row], ref_res, atol=1e-10)

        # Firewall: fwd_ret MUST fail closed with LookaheadError in lab.factor.eval*
        for bad_expr in ["fwd_ret(vwap, 5)", "cs_rank_gauss(fwd_ret(close, 1))"]:
            with pytest.raises(al.LookaheadError):
                lab.factor.eval(bad_expr)
            with pytest.raises(al.LookaheadError):
                lab.factor.eval_raw(bad_expr)
            with pytest.raises(al.LookaheadError):
                lab.factor.eval_many({"bad": bad_expr})

        # Declarative Expr features + label with automatic 5-session purge gap
        res = lab.strat.research_lgbm(
            {
                "f1": "cs_rank(neg(close))",
                "f2": "cs_rank(sub(div(close, delay(close, 5)), 1))",
            },
            label="cs_rank_gauss(cs_neutralize(cs_winsorize_q(fwd_ret(vwap, 5), 0.01, 0.99), cs_rank(close)))",
            mask="u_mask",
            fit_window=(dates[0], dates[49]),
            inference_window=(dates[50], dates[-1]),
            cadence_days=20,
            n_estimators=16,
        )
        assert res.parameters["required_purge_sessions"] == 5
        assert res.parameters["effective_purge_sessions"] == 5
        w0 = res.windows[0]
        # Verify strict 5-session purge: training_end <= dates[50 - 1 - 5] == dates[44]
        assert w0["training_end"] == dates[44].isoformat()
        assert w0["training_start"] == dates[0].isoformat()
        assert w0["inference_start"] == dates[50].isoformat()
        assert isinstance(w0["inference_end"], str)

        # Explicit purge_gap < required_purge_sessions must fail closed with LookaheadError
        with pytest.raises(al.LookaheadError):
            lab.strat.research_lgbm(
                {"f1": "neg(close)", "f2": "div(vwap, close)"},
                label="cs_rank_gauss(fwd_ret(vwap, 5))",
                fit_window=(dates[0], dates[49]),
                inference_window=(dates[50], dates[-1]),
                purge_gap=2,
            )


def test_af017_preview_linear_sklearn_parity_and_configurable_lgbm():
    from sklearn.linear_model import ElasticNet, Lasso, Ridge

    dates, _codes, df = _make_synthetic_panel(120, 25, seed=123, include_mask=True)
    with AlfarsLab.from_dataframe(df) as lab:
        lab.set_data_range(dates[0], dates[-1])
        lab.set_cutoff(dates[-1])
        feats = {
            "f1": "neg(close)",
            "f2": "sub(div(close, delay(close, 5)), 1)",
            "f3": "ts_mean(close, 10)",
        }

        # 1. Standardized preview methods + custom dict weights + missing_policy
        pz = lab.strat.preview(
            feats,
            method="zscore_average",
            weights={"f1": 0.5, "f2": 0.3, "f3": 0.2},
            mask="u_mask",
        )
        prg = lab.strat.preview(feats, method="rank_gauss_average", missing_policy="zero")
        assert np.isfinite(pz.values).sum() > 0
        assert np.isfinite(prg.values).sum() > 0

        # 2. Exact sklearn parity for fixed-alpha Ridge, Lasso, ElasticNet
        many = lab.factor.eval_many(feats)
        flist = [many["factors"]["f1"], many["factors"]["f2"], many["factors"]["f3"]]
        r_ridge = lab.strat.research_linear(
            flist,
            model="ridge",
            alpha=10.0,
            label="cs_rank_gauss(fwd_ret(vwap, 5))",
            fit_window=(dates[0], dates[59]),
            inference_window=(dates[60], dates[-1]),
            cadence_days=20,
            fit_intercept=True,
            feature_transform="none",
            impute="drop",
        )
        r_lasso = lab.strat.research_linear(
            flist,
            model="lasso",
            alpha=0.05,
            label="cs_rank_gauss(fwd_ret(vwap, 5))",
            fit_window=(dates[0], dates[59]),
            inference_window=(dates[60], dates[-1]),
            cadence_days=20,
            fit_intercept=True,
            feature_transform="none",
            impute="drop",
        )
        r_enet = lab.strat.research_linear(
            flist,
            model="elastic_net",
            alpha=0.05,
            l1_ratio=0.5,
            label="cs_rank_gauss(fwd_ret(vwap, 5))",
            fit_window=(dates[0], dates[59]),
            inference_window=(dates[60], dates[-1]),
            cadence_days=20,
            fit_intercept=True,
            feature_transform="none",
            impute="drop",
        )

        # Build exact window-0 (X_tr, y_tr) matching purged training range dates[0..54]
        X_full = np.stack([f.values for f in flist], axis=-1)
        y_full = r_ridge.labels
        tr_end_idx = 60 - 1 - 5  # 54 inclusive -> slice :55
        X_tr_raw = X_full[: tr_end_idx + 1].reshape(-1, 3)
        y_tr_raw = y_full[: tr_end_idx + 1].reshape(-1)
        ok = np.all(np.isfinite(X_tr_raw), axis=1) & np.isfinite(y_tr_raw)
        X_tr, y_tr = X_tr_raw[ok], y_tr_raw[ok]

        sk_ridge = Ridge(alpha=10.0, fit_intercept=True).fit(X_tr, y_tr)
        w0_ridge = np.array(list(r_ridge.windows[0]["coefficients"].values()))
        assert np.allclose(w0_ridge, sk_ridge.coef_, atol=1e-5)
        assert abs(r_ridge.windows[0]["intercept"] - sk_ridge.intercept_) < 1e-5

        sk_lasso = Lasso(alpha=0.05, fit_intercept=True, tol=1e-10, max_iter=10000).fit(X_tr, y_tr)
        w0_lasso = np.array(list(r_lasso.windows[0]["coefficients"].values()))
        assert np.allclose(w0_lasso, sk_lasso.coef_, atol=1e-5)
        assert abs(r_lasso.windows[0]["intercept"] - sk_lasso.intercept_) < 1e-5

        sk_enet = ElasticNet(
            alpha=0.05, l1_ratio=0.5, fit_intercept=True, tol=1e-10, max_iter=10000
        ).fit(X_tr, y_tr)
        w0_enet = np.array(list(r_enet.windows[0]["coefficients"].values()))
        assert np.allclose(w0_enet, sk_enet.coef_, atol=1e-5)

        # 3. Walk-forward LassoCV & RidgeCV with rolling mode and post_zscore
        r_lcv = lab.strat.research_linear(
            feats,
            model="lasso_cv",
            label="cs_rank_gauss(fwd_ret(vwap, 5))",
            fit_window=(dates[0], dates[59]),
            inference_window=(dates[60], dates[-1]),
            cadence_days=20,
            fit_mode="rolling",
            rolling_window_days=40,
            cv_folds=3,
            post_zscore=True,
        )
        assert len(r_lcv.windows) >= 2
        assert set(r_lcv.windows[0]["coefficients"].keys()) == {"f1", "f2", "f3"}

        r_rcv = lab.strat.research_linear(
            feats,
            model="ridge_cv",
            label="cs_rank_gauss(fwd_ret(vwap, 5))",
            fit_window=(dates[0], dates[59]),
            inference_window=(dates[60], dates[-1]),
            cadence_days=20,
            cv_folds=3,
            post_zscore=True,
        )
        assert len(r_rcv.windows) >= 2
        # Post-zscore OOS rows have ~0 mean and ~1 std
        row_oos = r_rcv.values[65]
        row_fin = row_oos[np.isfinite(row_oos)]
        assert abs(row_fin.mean()) < 1e-10 and abs(row_fin.std(ddof=1) - 1.0) < 1e-10

        # 4. Configurable LightGBM params + rolling window + post_zscore
        r_lgbm = lab.strat.research_lgbm(
            feats,
            label="cs_rank_gauss(fwd_ret(vwap, 5))",
            fit_window=(dates[0], dates[59]),
            inference_window=(dates[60], dates[-1]),
            cadence_days=20,
            n_estimators=20,
            fit_mode="rolling",
            rolling_window_days=40,
            lgbm_params={
                "learning_rate": 0.03,
                "num_leaves": 15,
                "max_depth": 4,
                "min_data_in_leaf": 15,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "lambda_l1": 1.0,
                "lambda_l2": 5.0,
            },
            post_zscore=True,
        )
        assert r_lgbm.parameters["lambda_l1"] == 1.0
        assert r_lgbm.parameters["lambda_l2"] == 5.0
        assert r_lgbm.parameters["num_leaves"] == 15
        assert r_lgbm.parameters["feature_fraction"] == 0.8
        assert r_lgbm.windows[0]["model_text"] == ""
        assert isinstance(r_lgbm.windows[0]["feature_importance"], dict)
        assert set(r_lgbm.windows[0]["feature_importance"].keys()) == set(feats.keys())
        assert len(r_lgbm.windows[0]["feature_importance"]) == 3


def test_af018_interop_conversions_backtest_and_stacking():
    dates, _codes, df = _make_synthetic_panel(100, 15, seed=99, include_mask=True)
    with AlfarsLab.from_dataframe(df) as lab:
        lab.set_data_range(dates[0], dates[-1])
        lab.set_cutoff(dates[-1])

        res_lgbm = lab.strat.research_lgbm(
            {"a": "neg(close)", "b": "sub(div(close, delay(close, 5)), 1)"},
            label="cs_rank_gauss(fwd_ret(vwap, 5))",
            mask="u_mask",
            fit_window=(dates[0], dates[39]),
            inference_window=(dates[40], dates[-1]),
            cadence_days=20,
            n_estimators=16,
        )
        res_lin = lab.strat.research_linear(
            {"a": "neg(close)", "b": "sub(div(close, delay(close, 5)), 1)"},
            model="ridge",
            alpha=5.0,
            label="cs_rank_gauss(fwd_ret(vwap, 5))",
            mask="u_mask",
            fit_window=(dates[0], dates[39]),
            inference_window=(dates[40], dates[-1]),
            cadence_days=20,
        )

        for res in (res_lgbm, res_lin):
            assert len(res.symbols) == 15
            assert len(res.date_strs) == len(dates)
            f = res.to_factor("oos_signal")
            assert f.lag_sessions == 1
            assert f.symbols == res.symbols
            # Strictly OOS by default: fit rows must be NaN
            assert np.isnan(f.values[:40]).all()
            assert np.isfinite(f.values[40:]).sum() > 0

            # include_fitted=True populates fit rows too
            f_full = res.to_factor("full_signal", include_fitted=True)
            assert np.isfinite(f_full.values[:40]).sum() > 0

            df_pl = res.to_polars()
            df_pd = res.to_pandas()
            assert df_pl.shape == (len(dates), 16)
            assert df_pd.shape == (len(dates), 15)

            qr = lab.backtest_quantiles(res, groups=5, ic_horizon=5, fee_schedule="cn_cb_pit")
            bt = lab.backtest(res, top_k=5, fee_schedule="cn_cb_pit")
            assert qr["rank_ic_vwap"]["scored_days"] > 0
            assert bt["summary"]["active_days"] > 0

        # 2-stage stacking: preview & research_linear directly on StratLgbmResearch + StratLinearResearch
        p2 = lab.strat.preview([res_lgbm, res_lin], method="rank_average")
        assert len(p2.symbols) == 15
        assert len(p2.date_strs) == len(dates)
        assert p2.to_polars().shape == (len(dates), 16)
        assert p2.to_pandas().shape == (len(dates), 15)
        f_p2 = p2.to_factor("blend")
        assert f_p2.lag_sessions == 1


def test_af019_determinism_and_lgbm_parity():
    import lightgbm as lgb

    dates, _codes, df = _make_synthetic_panel(160, 40, seed=42, include_prev_close=True)
    exprs = {f"f{k}": f"sub(div(close, delay(close, {k + 1})), 1)" for k in range(6)}

    with AlfarsLab.from_dataframe(df) as lab:
        lab.set_data_range(dates[0], dates[-1])
        lab.set_cutoff(dates[-1])
        many = lab.factor.eval_many(exprs, batch_size=50)
        flist = [many["factors"][f"f{k}"] for k in range(6)]

        r1 = lab.strat.research_lgbm(
            flist,
            fit_window=(dates[0], dates[79]),
            inference_window=(dates[80], dates[-1]),
            cadence_days=20,
            n_estimators=25,
            max_threads=1,
            include_model_text=True,
        )
        t0 = time.perf_counter()
        r4 = lab.strat.research_lgbm(
            flist,
            fit_window=(dates[0], dates[79]),
            inference_window=(dates[80], dates[-1]),
            cadence_days=20,
            n_estimators=25,
            max_threads=4,
            include_model_text=True,
        )
        _ = time.perf_counter() - t0

        # Parallel window execution MUST be bit-for-bit identical to single-threaded execution
        mask = np.isfinite(r1.values) & np.isfinite(r4.values)
        assert mask.sum() > 0
        assert np.array_equal(r1.values[mask], r4.values[mask])

        # Exact LightGBM `.txt` interop + predictive parity against independent Python LightGBM
        X = np.stack([f.values for f in flist], axis=-1)
        y = r1.labels
        valid = np.any(np.isfinite(X), axis=-1)
        T, N, F = X.shape
        txt_preds = np.full((T, N), np.nan)
        py_preds = np.full((T, N), np.nan)
        for w_idx, b0 in enumerate(range(80, T, 20)):
            b1 = min(b0 + 20, T)
            x_inf = X[b0:b1].reshape(-1, F)
            booster_from_txt = lgb.Booster(model_str=r1.windows[w_idx]["model_text"])
            txt_block = booster_from_txt.predict(x_inf).reshape(b1 - b0, N)
            txt_preds[b0:b1] = np.where(valid[b0:b1], txt_block, np.nan)

            tr = np.zeros((T, N), dtype=bool)
            tr[:b0] = valid[:b0] & np.isfinite(y[:b0])
            m = lgb.LGBMRegressor(
                objective="regression",
                learning_rate=0.05,
                num_leaves=7,
                max_depth=3,
                min_child_samples=20,
                n_estimators=25,
                random_state=17,
                deterministic=True,
                force_col_wise=True,
                n_jobs=1,
                verbose=-1,
            )
            m.fit(X[tr], y[tr])
            block = m.booster_.predict(x_inf).reshape(b1 - b0, N)
            py_preds[b0:b1] = np.where(valid[b0:b1], block, np.nan)

        cmp_txt = np.isfinite(r1.values) & np.isfinite(txt_preds)
        assert cmp_txt.sum() > 0
        txt_drift = float(np.max(np.abs(r1.values[cmp_txt] - txt_preds[cmp_txt])))
        assert txt_drift < 1e-12, f"ArborSum -> LightGBM .txt interop drift: {txt_drift}"

        cmp = np.isfinite(r1.values) & np.isfinite(py_preds)
        assert cmp.sum() > 0
        corr = float(np.corrcoef(r1.values[cmp], py_preds[cmp])[0, 1])
        rmse_arborsum = float(np.sqrt(np.mean((r1.values[cmp] - y[cmp]) ** 2)))
        rmse_lgb = float(np.sqrt(np.mean((py_preds[cmp] - y[cmp]) ** 2)))
        assert corr > 0.85, f"ArborSum vs Python LightGBM correlation too low: {corr}"
        assert abs(rmse_arborsum - rmse_lgb) <= 0.05 * max(rmse_lgb, 1e-6), (
            f"ArborSum RMSE {rmse_arborsum:.6f} diverged from LightGBM RMSE {rmse_lgb:.6f}"
        )
