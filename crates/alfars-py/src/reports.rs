//! Native Rust report containers, execution specs, scoreboard tables, and tearsheets
//! (`ExecutionSpec`, `BacktestSpec`, `BacktestResult`, `BacktestComparison`,
//! `Tearsheet`, `QuantileReport`, `QuantileReportCollection`, `EpochView`).

mod backtest;
mod backtest_helpers;
mod comparison;
mod mapping;
mod quantile;
mod specs;

pub(crate) use backtest::PyBacktestResult;
pub(crate) use backtest_helpers::new_backtest_result_from_mapping;
pub(crate) use comparison::{PyBacktestComparison, new_backtest_comparison};
pub(crate) use mapping::{
    extract_f64_vec, extract_string_vec, mapping_bool, mapping_contains, mapping_get,
    mapping_getitem, mapping_items, mapping_iter, mapping_keys, mapping_len, mapping_richcmp,
    mapping_to_dict, mapping_values,
};
pub(crate) use quantile::{
    PyQuantileReport, PyQuantileReportCollection, new_quantile_collection_from_map,
    new_quantile_report_from_dict,
};
pub(crate) use specs::{
    PyBacktestSpec, PyEpochView, PyExecutionSpec, PyTearsheet, apply_execution_spec_overrides,
};
