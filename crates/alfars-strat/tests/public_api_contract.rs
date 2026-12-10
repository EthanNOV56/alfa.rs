//! External-crate public API contract test for `alfars-strat` (ADR-011 Stage 2b).
//!
//! Exercises strictly the public core surface end-to-end (`schedule`, `preprocess`,
//! `synthesis::preview_ext`, `linear::fit_linear_window`, `online::run_online_expert`,
//! `lgbm::booster::fit_predict_research`) on a synthetic multi-asset panel — zero
//! `pub(crate)` internals and zero `legacy` imports.

use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, TradingDate};
use alfars_expr::OperatorRegistry;
use alfars_expr::parser::parse_checked_label_expression;
use alfars_strat::lgbm::booster::{FittedLgbmPredictor, fit_predict_research};
use alfars_strat::lgbm::params::ResearchLgbmParams;
use alfars_strat::linear::{
    LinearModelKind, LinearWfConfig, PrefixGrams, accumulate_per_date_grams, fit_linear_window,
    post_zscore_plane,
};
use alfars_strat::online::{
    OnlineExpertConfig, OnlineExpertMethod, OnlineLossKind, build_expert_planes, run_online_expert,
};
use alfars_strat::preprocess::{
    FactorPanelView, FeatureTransformKind, ImputePolicy, compute_fwd_ret_plane,
    prepare_feature_matrix,
};
use alfars_strat::schedule::{FitMode, build_walkforward_schedule, resolve_walkforward_windows};
use alfars_strat::synthesis::{MissingPolicy, PreviewMethod, preview_ext};

#[test]
fn external_public_api_end_to_end_synthetic_workflow() {
    let (n_dates, n_assets, purge_gap) = (36usize, 8usize, 2usize);
    let cells = n_dates * n_assets;
    let dates: Vec<_> = (0..n_dates)
        .map(|i| TradingDate::from_days(19_800 + i as u64))
        .collect();
    let instruments: Vec<_> = (1..=n_assets as u64).map(InstrumentId).collect();

    let mut f0 = Vec::with_capacity(cells);
    let mut f1 = Vec::with_capacity(cells);
    let mut prices = Vec::with_capacity(cells);
    for t in 0..n_dates {
        for a in 0..n_assets {
            let x0 = (a as f64) - 3.5 + 0.1 * ((t % 7) as f64);
            let x1 = ((a * 3 + t) % 11) as f64 - 5.0;
            f0.push(Some(x0));
            f1.push(Some(x1));
            let prev = if t == 0 {
                100.0
            } else {
                prices[(t - 1) * n_assets + a]
            };
            prices.push((prev * (1.0 + 0.002 * x0 - 0.0005 * x1)).max(1.0));
        }
    }
    let missing = vec![None; cells];
    let panels = [
        FactorPanelView {
            dates: &dates,
            instruments: &instruments,
            values: &f0,
            missing: &missing,
        },
        FactorPanelView {
            dates: &dates,
            instruments: &instruments,
            values: &f1,
            missing: &missing,
        },
    ];

    // 1. Schedule
    let range = |lo, hi| {
        DateRange::new(
            Date::try_from(dates[lo]).unwrap(),
            Date::try_from(dates[hi]).unwrap(),
        )
        .unwrap()
    };
    let bounds = resolve_walkforward_windows(&dates, range(0, 17), range(18, 32)).unwrap();
    let sched = build_walkforward_schedule(
        bounds.fit_start,
        bounds.inf_start,
        bounds.inf_end,
        5,
        FitMode::Expanding,
        None,
        purge_gap,
    )
    .unwrap();
    let win = sched[0];
    assert!(win.train_end + purge_gap < win.inf_start);

    // 2. Preprocess (features + purged forward return label)
    let (x_mat, cell_missing) = prepare_feature_matrix(
        &panels,
        None,
        FeatureTransformKind::CsRank,
        Some(ImputePolicy::Median),
    )
    .unwrap();
    let ast =
        parse_checked_label_expression("fwd_ret(close, 1)", &OperatorRegistry::platform()).unwrap();
    let labels = compute_fwd_ret_plane(&ast.fwd_nodes[0], &prices, n_dates, n_assets).unwrap();

    // 3. Stateless synthesis preview_ext
    let prev = preview_ext(
        PreviewMethod::RankAverage,
        &panels,
        Some(&[0.6, 0.4]),
        None,
        MissingPolicy::Renormalize,
        1 << 20,
    )
    .unwrap();
    assert_eq!(prev.values.len(), cells);

    // 4. Walk-forward linear window fit + post-zscore
    let grams =
        accumulate_per_date_grams(&x_mat, &cell_missing, &labels, n_dates, n_assets, 2).unwrap();
    let prefix = PrefixGrams::build(grams, 2);
    let lin_cfg = LinearWfConfig {
        model: LinearModelKind::Ridge,
        alpha: Some(1.0),
        fit_intercept: true,
        ..Default::default()
    };
    let lin =
        fit_linear_window(&prefix, win.train_start, win.train_end, purge_gap, &lin_cfg).unwrap();
    assert_eq!(lin.coefficients.len(), 2);
    let mut scores: Vec<f64> = (0..n_assets)
        .map(|a| {
            let c = win.inf_start * n_assets + a;
            lin.intercept
                + x_mat[c * 2] * lin.coefficients[0]
                + x_mat[c * 2 + 1] * lin.coefficients[1]
        })
        .collect();
    post_zscore_plane(&mut scores, 1, n_assets);
    assert!(scores.iter().all(|v| v.is_finite()));

    // 5. Research LightGBM fit/predict + restored booster parity
    let (mut train_x, mut train_y) = (Vec::new(), Vec::new());
    for d in win.train_start..=win.train_end {
        for a in 0..n_assets {
            let c = d * n_assets + a;
            if labels[c].is_finite() {
                train_x.extend_from_slice(&x_mat[c * 2..(c + 1) * 2]);
                train_y.push(labels[c] as f32);
            }
        }
    }
    let inf_x = &x_mat[win.inf_start * n_assets * 2..(win.inf_end + 1) * n_assets * 2];
    let mut lgbm_params = ResearchLgbmParams::defaults(6);
    lgbm_params.include_model_text = true;
    let lgbm = fit_predict_research(&lgbm_params, &train_x, &train_y, inf_x, None, 2).unwrap();
    let restored = FittedLgbmPredictor::new(lgbm.model_text.as_bytes(), 2).unwrap();
    assert_eq!(restored.predict(inf_x).unwrap(), lgbm.predictions);

    // 6. Causal online expert stacking + summary
    let (planes, mask, _) =
        build_expert_planes(&panels, None, n_dates, FeatureTransformKind::CsRank).unwrap();
    let refs: Vec<&[f64]> = planes.iter().map(Vec::as_slice).collect();
    let onl_cfg = OnlineExpertConfig {
        method: OnlineExpertMethod::FixedShare,
        loss: OnlineLossKind::RankIc,
        purge_gap,
        min_obs: 4,
        ..Default::default()
    };
    let out =
        run_online_expert(&refs, &labels, Some(&mask), n_dates, n_assets, 0, &onl_cfg).unwrap();
    let summary = out.summarize(bounds.inf_start, bounds.inf_end);
    assert!((summary.final_weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}
