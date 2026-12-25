//! Shared Python ↔ Rust value, error, temporal, array, and domain codecs.

mod arrays;
mod domain;
mod errors;
mod time;

pub(crate) use arrays::{
    canonical_symbol_perm, extract_1d_bool, extract_1d_f64, extract_1d_i64, extract_1d_u64,
    extract_2d_bool, extract_2d_f64, extract_initial_weights, permute_matrix_cols,
    serde_to_py_dict,
};
pub(crate) use domain::{
    contract_multiplier_to_py, explicit_report_to_py_dict, extract_factor_lagged_plane,
    extract_mask_arg, extract_signal_matrix, extract_strat_factor_records, extract_tearsheet_data,
    parse_contract_multiplier_arg, parse_explicit_sizing, parse_fee_schedule, parse_limit_rule,
    parse_monotone_constraints_arg, parse_role_thresholds, parse_slippage_model,
    parse_string_params_dict, parse_warmup_arg, quantile_report_to_py_dict, resolve_ic_source,
    unwrap_eval_many_envelope,
};
pub(crate) use errors::{
    OptArg, core_portfolio_err, disposition_from_str, exec_err_to_py, expand_tilde,
    gate_kind_from_str, gate_kind_name, lab_err, learn_err_to_py, nonnegative_u64_arg,
    positive_u64_arg, positive_usize_arg, verdict_str,
};
pub(crate) use time::{
    _normalize_date, date_from_py, fmt_date, fmt_trading_day, format_factor_research_range,
    naive_date_to_temporal, normalize_at_timestamp, normalize_date_iso, normalize_naive_date,
    parse_factor_research_range, parse_py_date_like, parse_window_pair, resolve_backtest_window,
    timestamp_to_py, trading_date_to_py, ts_from_py,
};
