//! External consumer contract suite for `alfars-diag` core API (ADR-016 Stages 1–2).
//!
//! Exercises the pure-compute core surface strictly with in-memory synthetic inputs
//! and L0 contracts — zero `legacy::*`, zero `alfars-data`, zero `std::fs`, zero `Command`.

use alfars_contracts::alpha::signal::SignalValues;
use alfars_contracts::domain_ids::expr::FactorResearchScopeId;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, TradingDate};
use alfars_diag::{
    BacktestSeriesInput, DecileGeometryBlock, DecileRole, DiagError, ExcessReturnSummary,
    HacFailureReason, MR_SLICE_TAG_FULL, MR_SLICE_TAG_IS, MR_SLICE_TAG_OOS, MrBootstrapInput,
    OptNeutralityInput, PeriodicFreq, QuantileMinObsPolicy, QuantileSliceSummary, RoleThresholds,
    StratBenchmarkInput, TRADING_DAYS_PER_YEAR, average_ranks, bh_fdr_nan_safe,
    build_long_only_excess, build_quantile_assignment, by_fdr_nan_safe, classify_decile_role,
    compare_strat_benchmarks, compute_backtest_report, compute_decile_geometry, compute_drawdown,
    compute_monthly_matrix, compute_mr_stationary_bootstrap, compute_periodic_table,
    compute_pm_tearsheet, compute_rolling_metrics, deflated_sharpe_from_moments,
    deflated_sharpe_ratio, hac_inference, inv_norm_cdf, linear_quantile_sorted, normal_p_value,
    ols_slope, pearson_corr, pearson_corr_opt, probability_of_backtest_overfitting, rank_ic,
    return_moments, statistical_power, summarize_backtest_series, summarize_excess_returns,
    summarize_ic_slice, summarize_rank_autocorr, summarize_rank_ic_streaming, two_sided_normal_p,
    verify_opt_neutrality,
};
use chrono::NaiveDate;

#[test]
fn core_stats_public_api_contract() {
    // -0.0 tie normalization and small-scale invariance.
    assert_eq!(
        average_ranks(&[-1.0, -0.0, 0.0, 1.0]),
        vec![1.0, 2.5, 2.5, 4.0]
    );
    let base = [1.0, 2.0, 4.0, 8.0];
    let tiny = [1e-14, 2e-14, 4e-14, 8e-14];
    assert_eq!(average_ranks(&base), average_ranks(&tiny));
    let ic_base = rank_ic(&base, &[10.0, 20.0, 30.0, 40.0]).expect("base rank_ic");
    let ic_tiny = rank_ic(&tiny, &[10.0, 20.0, 30.0, 40.0]).expect("tiny rank_ic");
    assert!((ic_base - 1.0).abs() <= 1e-15);
    assert_eq!(ic_base.to_bits(), ic_tiny.to_bits());

    let r = pearson_corr(&[1.0, f64::NAN, 2.0, 3.0], &[2.0, 99.0, 4.0, 6.0]).expect("pearson");
    assert!((r - 1.0).abs() < 1e-15);
    let ro = pearson_corr_opt(
        &[Some(1.0), None, Some(2.0), Some(3.0)],
        &[Some(2.0), Some(99.0), Some(4.0), Some(6.0)],
    )
    .expect("pearson_corr_opt");
    assert!((ro - 1.0).abs() < 1e-15);
    assert_eq!(ols_slope(&[3.0, 5.0, 7.0, 9.0]), Some(2.0));

    let (skew, ex_kurt) = return_moments(&[-1.0, -1.0, 1.0, 1.0]);
    assert!(skew.abs() < 1e-15);
    assert!((ex_kurt - (-2.0)).abs() < 1e-15);

    assert!((linear_quantile_sorted(&[10.0, 20.0, 30.0, 40.0], 0.5) - 25.0).abs() < 1e-15);
}

#[test]
fn core_multiple_testing_and_hac_public_api_contract() {
    // Zero-statrs normal CDF/ICDF precision via so-special.
    let z_975 = inv_norm_cdf(0.975);
    assert!((z_975 - 1.959_963_984_540_054).abs() < 1e-14);
    assert!((two_sided_normal_p(z_975) - 0.05).abs() < 1e-14);
    assert!((normal_p_value(z_975, "greater") - 0.025).abs() < 1e-14);
    assert!((normal_p_value(-z_975, "less") - 0.025).abs() < 1e-14);

    let q = bh_fdr_nan_safe(&[0.01, f64::NAN, 0.04, 0.03]);
    assert!(q[1].is_nan());
    assert!((q[0] - 0.03).abs() < 1e-15);
    assert!((q[2] - 0.04).abs() < 1e-15);
    assert!((q[3] - 0.04).abs() < 1e-15);
    let q_by = by_fdr_nan_safe(&[0.01, f64::NAN, 0.04, 0.03]);
    assert!(q_by[1].is_nan());
    assert!(q_by[0] > q[0]);

    let rets: Vec<f64> = (0..120)
        .map(|i| 0.002 + 0.004 * if i % 2 == 0 { 1.0 } else { -0.5 })
        .collect();
    let dsr = deflated_sharpe_ratio(&rets, 10, &[], TRADING_DAYS_PER_YEAR, Some(0.5));
    let dsr_mom = deflated_sharpe_from_moments(
        dsr.sr_ann,
        dsr.skew,
        dsr.excess_kurtosis,
        dsr.n_obs,
        10,
        TRADING_DAYS_PER_YEAR,
        Some(0.5),
    );
    assert_eq!(dsr.dsr.to_bits(), dsr_mom.dsr.to_bits());
    assert!(dsr.dsr.is_finite() && (0.0..=1.0).contains(&dsr.dsr));
    assert_eq!(dsr.n_obs, 120);
    assert_eq!(dsr.n_trials, 10);

    let power = statistical_power(0.03, 0.01, 0.05);
    assert!(power.is_finite() && power > 0.8);

    let strat_b: Vec<f64> = (0..120)
        .map(|i| -0.001 + 0.005 * if i % 3 == 0 { 1.0 } else { -1.0 })
        .collect();
    let pbo = probability_of_backtest_overfitting(&[rets, strat_b], 4, 100, 7, &[], 252.0);
    assert_eq!(pbo.n_combos, 6);
    assert!((0.0..=1.0).contains(&pbo.pbo));

    // Centered Newey-West/Bartlett HAC contract.
    let series = [
        1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0,
    ];
    let hac = hac_inference(&series, 1).expect("HAC evaluated");
    assert_eq!(hac.observation_count, 14);
    assert!((hac.effect - 3.0 / 7.0).abs() < 1e-15);
    assert!((hac.standard_error - 94.0_f64.sqrt() / 49.0).abs() < 1e-15);
    assert!((hac.statistic - 21.0 / 94.0_f64.sqrt()).abs() < 1e-14);
    assert!((hac.raw_two_sided_p_value - 0.030_312_362_447_326_924).abs() < 1e-14);
    assert_eq!(
        hac_inference(&[0.25, 0.25, 0.25], 1),
        Err(HacFailureReason::ZeroStandardError)
    );
}

#[test]
fn core_performance_and_tearsheet_public_api_contract() {
    let tdates = vec![
        TradingDate::from_days(1),
        TradingDate::from_days(2),
        TradingDate::from_days(3),
    ];
    let rets = [0.04, -0.02, 0.03];
    let nav = [1.0, 1.04, 1.0192, 1.049_776];
    let report = compute_backtest_report(&nav, &rets, &[], 252.0, false, &tdates);
    assert_eq!(report.dates, tdates);
    assert!(report.annualized_return > 0.0);
    assert!((report.max_drawdown - (1.04 - 1.0192) / 1.04).abs() < 1e-14);
    assert!((report.win_rate - 2.0 / 3.0).abs() < 1e-15);

    let dates = vec![
        NaiveDate::from_ymd_opt(2024, 1, 2).expect("valid date"),
        NaiveDate::from_ymd_opt(2024, 1, 3).expect("valid date"),
        NaiveDate::from_ymd_opt(2024, 2, 1).expect("valid date"),
    ];
    let input = BacktestSeriesInput {
        dates: &dates,
        returns: &rets,
        turnover_1way: Some(&[0.1, 0.1, 0.1]),
        cash_ratio: Some(&[0.05, 0.05, 0.05]),
        n_holdings: Some(&[10.0, 10.0, 10.0]),
    };
    let periodic = compute_periodic_table(&input, PeriodicFreq::Monthly, None, 252.0);
    assert_eq!(periodic.len(), 2);
    let matrix = compute_monthly_matrix(&input);
    assert_eq!(matrix.len(), 1);
    let rolling = compute_rolling_metrics(&input, 2, None, &[], 252.0);
    assert_eq!(rolling.len(), 3);
    let tearsheet = compute_pm_tearsheet(&input, None, &[], 1, 2, 252.0);
    assert!((tearsheet.cash_max - 0.05).abs() < 1e-15);
    assert!((tearsheet.holdings_mean - 10.0).abs() < 1e-15);

    let summary = summarize_backtest_series(1.0, 0, &rets, &nav[1..], &[0.1, 0.2, 0.3], true);
    assert_eq!(summary.active_days, 3);
    assert!((summary.avg_daily_turnover - 0.2).abs() < 1e-15);
    let dd = compute_drawdown(&nav);
    assert_eq!(dd.len(), nav.len());
    assert!((dd[2] - (1.0192 / 1.04 - 1.0)).abs() < 1e-14);
    let ExcessReturnSummary {
        active_days,
        excess_ann_return,
        tracking_error,
        info_ratio,
        max_drawdown,
    } = summarize_excess_returns(&[0.03, -0.01, 0.02], TRADING_DAYS_PER_YEAR)
        .expect("excess summary");
    assert_eq!(active_days, 3);
    assert!(excess_ann_return > 0.0 && tracking_error > 0.0 && info_ratio > 0.0);
    assert!((max_drawdown + 0.01).abs() < 1e-15);
}

#[test]
fn core_streaming_ic_and_quantile_public_api_contract() {
    let n_dates = 6;
    let n_assets = 8;
    let dates: Vec<TradingDate> = (0..n_dates)
        .map(|d| TradingDate::from_days(19_600 + d as u64))
        .collect();
    let symbols: Vec<String> = (0..n_assets).map(|i| format!("{:06}.SZ", i + 1)).collect();
    let mut values = vec![0.0; n_dates * n_assets];
    let mut prices = vec![10.0; n_dates * n_assets];
    let valid_mask = vec![true; n_dates * n_assets];
    for t in 0..n_dates {
        for i in 0..n_assets {
            let idx = t * n_assets + i;
            values[idx] = i as f64;
            prices[idx] = 10.0 * (1.0 + 0.01 * (t as f64) * ((i + 1) as f64));
        }
    }
    let oos = Date::try_from(dates[3]).expect("civil date");

    let ic = summarize_rank_ic_streaming(
        &dates,
        &values,
        &valid_mask,
        &prices,
        true,
        1,
        n_dates,
        n_assets,
        1,
        Some(oos),
        true,
    );
    assert_eq!(ic.scored_days, 4);
    assert!((ic.mean_rank_ic - 1.0).abs() < 1e-12);
    let slice_ic = summarize_ic_slice(&[0.05, 0.07, 0.03], 1);
    assert_eq!(slice_ic.days, 3);
    let autocorr = summarize_rank_autocorr(
        &dates,
        &values,
        &valid_mask,
        n_dates,
        n_assets,
        1,
        2,
        Some(oos),
    );
    assert_eq!(autocorr.lag, 2);
    assert!((autocorr.mean - 1.0).abs() < 1e-12);

    let (assign, cov) = build_quantile_assignment(
        &dates,
        &values,
        &valid_mask,
        &symbols,
        n_dates,
        n_assets,
        4,
        1,
        1,
        false,
        None,
        None,
        QuantileMinObsPolicy::Raise,
    )
    .expect("quantile assignment");
    assert_eq!(cov.active_days, 5);
    assert!(assign.bytes() > 0);
    assert_eq!(assign.materialize_group(0).len(), n_dates * n_assets);
    assert_eq!(assign.materialize_ls().len(), n_dates * n_assets);
    assert_eq!(assign.materialize_ls_reverse().len(), n_dates * n_assets);

    let thresholds = RoleThresholds::default();
    thresholds.validate().expect("default thresholds valid");
    let daily_a = [0.001, 0.002, 0.001, 0.003];
    let daily_b = [0.004, 0.005, 0.004, 0.006];
    let mr_slices = [daily_a.as_slice(), daily_b.as_slice()];
    let (p_mr, _) = compute_mr_stationary_bootstrap(&mr_slices, 50, 2.0, 42, MR_SLICE_TAG_FULL)
        .expect("mr bootstrap");
    assert!(p_mr.is_some());
    assert_ne!(MR_SLICE_TAG_IS, MR_SLICE_TAG_OOS);

    let geom = compute_decile_geometry(
        &[-0.04, 0.02, 0.08, 0.14],
        Some(MrBootstrapInput {
            daily: &mr_slices,
            reps: 20,
            block_len: 2.0,
            seed: 42,
            slice_tag: MR_SLICE_TAG_OOS,
        }),
    )
    .expect("decile geometry");
    let block = DecileGeometryBlock {
        full: geom.clone(),
        is_summary: None,
        oos_summary: None,
    };
    assert_eq!(
        classify_decile_role(0.30, &block.full, &thresholds),
        DecileRole::LongAlpha
    );

    let slice = QuantileSliceSummary {
        active_days: 4,
        total_return: 0.04,
        ann_return: 0.14,
        ann_vol: 0.12,
        sharpe: 1.1,
        max_drawdown: -0.02,
        calmar: 7.0,
        avg_daily_turnover: 0.05,
        ann_turnover: 12.6,
    };
    let ew = QuantileSliceSummary {
        ann_return: 0.05,
        ..slice.clone()
    };
    let lo = build_long_only_excess(
        "Q4".into(),
        &slice,
        &slice,
        &ew,
        &ew,
        &ew,
        &daily_b,
        &daily_b,
        &daily_a,
    );
    assert!((lo.excess_gross_ann - 0.09).abs() < 1e-15);
}

#[test]
fn core_verify_opt_neutrality_and_strat_benchmarks_contract() {
    let industries = vec!["A".to_string(), "A".to_string(), "B".to_string()];
    let styles = [1.0, -1.0, 0.0];
    let solve_fp = "1".repeat(64);
    let weight_fp = "2".repeat(64);
    let opt = verify_opt_neutrality(&OptNeutralityInput {
        weights: &[0.3, 0.2, 0.5],
        benchmark_weights: &[0.25, 0.25, 0.5],
        industries: &industries,
        style_values: &styles,
        n_styles: 1,
        solve_status: "solved",
        solve_evidence_fingerprint: &solve_fp,
        weight_artifact_fingerprint: &weight_fp,
        tolerance: 0.15,
        max_position: Some(0.6),
    })
    .expect("neutrality check passes");
    assert_eq!(opt.deterministic_fingerprint, opt.computed_fingerprint());
    assert!(opt.max_industry_residual < 1e-15);
    assert!((opt.max_style_residual - 0.10).abs() < 1e-15);

    let err = verify_opt_neutrality(&OptNeutralityInput {
        weights: &[0.3, 0.2, 0.5],
        benchmark_weights: &[0.25, 0.25, 0.5],
        industries: &industries,
        style_values: &styles,
        n_styles: 1,
        solve_status: "solved",
        solve_evidence_fingerprint: &solve_fp,
        weight_artifact_fingerprint: &weight_fp,
        tolerance: 1e-6,
        max_position: Some(0.6),
    });
    assert!(matches!(err, Err(DiagError::InvalidParameter(_))));

    let dates = vec![TradingDate::from_days(100), TradingDate::from_days(101)];
    let instruments = vec![InstrumentId(1), InstrumentId(2), InstrumentId(3)];
    let sig = SignalValues::new(
        dates.clone(),
        instruments.clone(),
        vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
        vec![None::<MissingReason>; 6],
    )
    .expect("valid signal");
    let labels = vec![
        Some(0.01),
        Some(0.02),
        Some(0.03),
        Some(0.03),
        Some(0.02),
        Some(0.01),
    ];
    let scope = FactorResearchScopeId::from_digest(b"CN:CSI300:1d:close");
    let prep = "a".repeat(64);
    let label_fp = "b".repeat(64);
    let cmp = compare_strat_benchmarks(&StratBenchmarkInput {
        preparation_id: &prep,
        research_scope_id: &scope,
        inference_window: DateRange::new(Date::from_days(100), Date::from_days(101))
            .expect("valid range"),
        preparation_common_label_fingerprint: &label_fp,
        common_label_fingerprint: &label_fp,
        label_dates: &dates,
        label_instruments: &instruments,
        label_values: &labels,
        subject: &sig,
        equal_weight: &sig,
        ic_weighted: &sig,
        inverse_volatility: &sig,
        minimum_pairs_per_date: 3,
        model_build: Some((99, "0.5.0")),
    })
    .expect("strat benchmark comparison");
    cmp.validate().expect("sealed fingerprint");
    assert_eq!(cmp.subject.dated_rank_ic[0].1, Some(1.0));
    assert_eq!(cmp.subject.dated_rank_ic[1].1, Some(-1.0));
    assert_eq!(cmp.subject.mean_rank_ic, Some(0.0));
}
