//! L2 pure-compute ex-post diagnostics plane (`alfars-diag`, ADR-016).
//!
//! Stateless, read-only ex-post statistical inference, multiple testing, performance KPIs,
//! PM tearsheet metrics, Newey-West HAC, streaming Rank IC, econometric factor attribution &
//! panel/power-law regression, quantile/MR diagnostics, and pure-slice neutrality/benchmark
//! verification. Strictly acyclic Rust 2024 core DAG (`error` & `stats` pure leaves;
//! `multiple_testing` -> `stats`; `performance` -> L0; `tearsheet_metrics` -> `stats`;
//! `ic` -> `{stats, multiple_testing}`; `quantile` -> `{error, stats}`;
//! `regression` -> `{error, stats, multiple_testing}`; `verify` -> `{error, stats}`;
//! `performance ⊥ ic ⊥ quantile`), `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet,
//! zero `statrs` workspace-wide, and zero L1 / sibling L2 dependencies.

#![forbid(unsafe_code)]
#![deny(unreachable_pub, unused_crate_dependencies)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod error;
pub mod ic;
pub mod multiple_testing;
pub mod performance;
pub mod quantile;
pub mod regression;
pub mod stats;
pub mod tearsheet_metrics;
pub mod verify;

pub use error::DiagError;
pub use ic::{
    HacFailureReason, HacInferenceResult, RankAutocorrSummary, RankIcSummary, YearlyRankIc,
    hac_inference, summarize_ic_slice, summarize_rank_autocorr, summarize_rank_ic_streaming,
};
pub use multiple_testing::{
    DsrResult, PboResult, bh_fdr_nan_safe, by_fdr_nan_safe, deflated_sharpe_from_moments,
    deflated_sharpe_ratio, inv_norm_cdf, normal_p_value, probability_of_backtest_overfitting,
    statistical_power, two_sided_normal_p,
};
pub use performance::{
    BacktestSummary, ExcessReturnSummary, TRADING_DAYS_PER_YEAR, compute_backtest_report,
    compute_drawdown, summarize_backtest_series, summarize_excess_returns,
};
pub use quantile::{
    DecileGeometryBlock, DecileGeometrySummary, DecileRole, LongOnlyExcessSummary,
    MR_SLICE_TAG_FULL, MR_SLICE_TAG_IS, MR_SLICE_TAG_OOS, MrBootstrapInput, QuantileAssignment,
    QuantileCoverage, QuantileMinObsPolicy, QuantileSliceSummary, RoleThresholds,
    build_long_only_excess, build_quantile_assignment, classify_decile_role,
    compute_decile_geometry, compute_mr_stationary_bootstrap,
};
pub use regression::{
    BinnedPowerLawReport, FactorAttributionReport, FactorAttributionTerm, LongShortDecomposition,
    WithinFeOlsReport, binned_power_law_fit, decompose_long_short_legs,
    evaluate_factor_attribution, r2_oos, within_group_fe_ols,
};
pub use stats::{
    average_ranks, linear_quantile_sorted, ols_slope, pearson_corr, pearson_corr_opt, rank_ic,
    return_moments,
};
pub use tearsheet_metrics::{
    BacktestSeriesInput, DrawdownEpisode, MonthlyMatrixRow, PeriodicFreq, PeriodicRow, PmTearsheet,
    RollingMetricsRow, VolRegimeActiveRet, compute_monthly_matrix, compute_periodic_table,
    compute_pm_tearsheet, compute_rolling_metrics,
};
pub use verify::{
    OptCmpReport, OptNeutralityInput, StratBenchmarkComparison, StratBenchmarkInput,
    StratBenchmarkScore, compare_strat_benchmarks, verify_opt_neutrality,
};
