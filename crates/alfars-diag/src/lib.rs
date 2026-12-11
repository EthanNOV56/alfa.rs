//! L2 pure-compute ex-post diagnostics plane (`alfars-diag`, ADR-016).
//!
//! Stateless, read-only ex-post statistical inference, multiple testing, performance KPIs,
//! PM tearsheet metrics, Newey-West HAC, and pure-slice neutrality/benchmark verification.
//! Strictly acyclic Rust 2024 core DAG (`error` & `stats` pure leaves; `multiple_testing` ->
//! `stats`; `performance` -> L0; `tearsheet_metrics` -> `stats`; `ic` -> `multiple_testing`;
//! `verify` -> `{error, stats}`; plus one-way policy-quarantined `legacy::{factor_evidence,
//! screen}`), `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet (`11/21` locked crates —
//! 100% of L0 + L1 + L2), zero `statrs` workspace-wide, zero L1 / sibling L2 dependencies in
//! core, and zero crate-root legacy re-exports.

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
pub mod legacy;
pub mod multiple_testing;
pub mod performance;
pub mod stats;
pub mod tearsheet_metrics;
pub mod verify;

pub use error::DiagError;
pub use ic::{HacFailureReason, HacInferenceResult, hac_inference};
pub use multiple_testing::{
    DsrResult, PboResult, bh_fdr_nan_safe, deflated_sharpe_ratio, inv_norm_cdf,
    probability_of_backtest_overfitting, two_sided_normal_p,
};
pub use performance::compute_backtest_report;
pub use stats::{
    average_ranks, linear_quantile_sorted, ols_slope, pearson_corr, rank_ic, return_moments,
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
