//! External consumer contract suite for `alfars-diag` core API (ADR-016 Stage 1).
//!
//! Exercises the pure-compute core surface strictly with in-memory synthetic inputs
//! and L0 contracts — zero `legacy::*`, zero `alfars-data`, zero `std::fs`, zero `Command`.

use alfars_contracts::alpha::signal::SignalValues;
use alfars_contracts::domain_ids::expr::FactorResearchScopeId;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, TradingDate};
use alfars_diag::{
    BacktestSeriesInput, DiagError, HacFailureReason, OptNeutralityInput, PeriodicFreq,
    StratBenchmarkInput, average_ranks, bh_fdr_nan_safe, compare_strat_benchmarks,
    compute_backtest_report, compute_monthly_matrix, compute_periodic_table, compute_pm_tearsheet,
    compute_rolling_metrics, deflated_sharpe_ratio, hac_inference, inv_norm_cdf,
    linear_quantile_sorted, ols_slope, pearson_corr, probability_of_backtest_overfitting, rank_ic,
    return_moments, two_sided_normal_p, verify_opt_neutrality,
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
    assert_eq!(rank_ic(&base, &[10.0, 20.0, 30.0, 40.0]), Some(1.0));
    assert_eq!(rank_ic(&tiny, &[10.0, 20.0, 30.0, 40.0]), Some(1.0));

    let r = pearson_corr(&[1.0, f64::NAN, 2.0, 3.0], &[2.0, 99.0, 4.0, 6.0]).expect("pearson");
    assert!((r - 1.0).abs() < 1e-15);
    assert_eq!(ols_slope(&[3.0, 5.0, 7.0, 9.0]), Some(2.0));

    let (skew, ex_kurt) = return_moments(&[-1.0, -1.0, 1.0, 1.0]);
    assert!(skew.abs() < 1e-15);
    assert!((ex_kurt - (-2.0)).abs() < 1e-15);

    assert!((linear_quantile_sorted(&[10.0, 20.0, 30.0, 40.0], 0.5) - 25.0).abs() < 1e-15);
}

#[test]
fn core_multiple_testing_and_hac_public_api_contract() {
    // Zero-statrs normal CDF/ICDF precision via L0 alfars-finmath.
    let z_975 = inv_norm_cdf(0.975);
    assert!((z_975 - 1.959_963_984_540_054).abs() < 1e-14);
    assert!((two_sided_normal_p(z_975) - 0.05).abs() < 1e-14);

    let q = bh_fdr_nan_safe(&[0.01, f64::NAN, 0.04, 0.03]);
    assert!(q[1].is_nan());
    assert!((q[0] - 0.03).abs() < 1e-15);
    assert!((q[2] - 0.04).abs() < 1e-15);
    assert!((q[3] - 0.04).abs() < 1e-15);

    let rets: Vec<f64> = (0..120)
        .map(|i| 0.002 + 0.004 * if i % 2 == 0 { 1.0 } else { -0.5 })
        .collect();
    let dsr = deflated_sharpe_ratio(&rets, 10, &[], 252.0, Some(0.5));
    assert!(dsr.dsr.is_finite() && (0.0..=1.0).contains(&dsr.dsr));
    assert_eq!(dsr.n_obs, 120);
    assert_eq!(dsr.n_trials, 10);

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
