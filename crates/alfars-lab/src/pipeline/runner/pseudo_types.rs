//! Pseudo-production target LRU cache, Arrow routing-table panel extraction,
//! and replay request/summary/parity/outcome DTOs.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

use arrow::array::{Array, ArrayRef, Float64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::error::ArrowError;
use arrow::record_batch::RecordBatch;
use chrono::NaiveDate;

use alfars_core::time::{Date, TradingDate};
use alfars_data::panel::dataspec::{
    ColumnData, DataTable, InMemoryEnvOptions, TableSource, naive_date_to_epoch_days,
};
use alfars_strat::LiveRefitMode;

use super::helpers::{ExternalFactorPanel, PipelineBookConfig, RawMatrix, invalid_arg};
use crate::error::LabError;
use crate::execution::intraday::IntradayExecutionAttribution;
use crate::execution::reports::ExecutionSpec;

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// 5. Bounded Session-Level Pseudo-Prod Target-Weight LRU Cache (AF-125)
// ---------------------------------------------------------------------------

pub const PSEUDO_PROD_CACHE_CAPACITY: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PseudoProdCacheKey {
    pub lab_instance_id: u64,
    pub mem_table_gen: u64,
    pub cutoff_micros: Option<u64>,
    pub data_range: Option<(NaiveDate, NaiveDate)>,
    pub default_mask: Option<String>,
    pub univ_digest: String,
    pub signal_opt_fp: String,
    pub fit_win_iso: Option<(String, String)>,
    pub win_start_iso: String,
    pub win_end_iso: String,
    pub extra_lag: usize,
    pub refit_mode: String,
}

#[derive(Debug, Clone)]
pub struct PseudoProdTargetCacheEntry {
    pub symbols: Vec<String>,
    pub signals: Vec<f64>,
    pub target_weights: Vec<f64>,
    pub solver_statuses: Vec<String>,
    pub day_caps: Vec<Option<Vec<f64>>>,
}

type PseudoProdCacheEntrySlot = (PseudoProdCacheKey, Arc<PseudoProdTargetCacheEntry>);

static PSEUDO_PROD_TARGET_CACHE: OnceLock<Mutex<VecDeque<PseudoProdCacheEntrySlot>>> =
    OnceLock::new();

pub fn pseudo_prod_cache_get(key: &PseudoProdCacheKey) -> Option<Arc<PseudoProdTargetCacheEntry>> {
    let lock = PSEUDO_PROD_TARGET_CACHE.get_or_init(|| Mutex::new(VecDeque::new()));
    let mut guard = lock.lock().ok()?;
    let pos = guard.iter().position(|(k, _)| k == key)?;
    let entry = guard.remove(pos)?;
    let val = Arc::clone(&entry.1);
    guard.push_back(entry);
    Some(val)
}

pub fn pseudo_prod_cache_put(key: PseudoProdCacheKey, val: Arc<PseudoProdTargetCacheEntry>) {
    let lock = PSEUDO_PROD_TARGET_CACHE.get_or_init(|| Mutex::new(VecDeque::new()));
    if let Ok(mut guard) = lock.lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
            guard.remove(pos);
        }
        while guard.len() >= PSEUDO_PROD_CACHE_CAPACITY {
            guard.pop_front();
        }
        guard.push_back((key, val));
    }
}

// ---------------------------------------------------------------------------
// Dominant-Contract Routing Panel Extraction (AF-130)
// ---------------------------------------------------------------------------

/// Owned reference to an in-memory panel table + schema aliases for dominant-contract routing.
#[derive(Clone)]
pub struct RoutingTableInput {
    pub table: Arc<DataTable>,
    pub env_opts: InMemoryEnvOptions,
    pub physical_date_col: String,
    pub physical_symbol_col: Option<String>,
}

pub fn resolve_table_string_column<'a>(
    state: &'a RoutingTableInput,
    logical_name: &str,
) -> Option<&'a StringArray> {
    let table = &state.table;
    if let Some(ColumnData::Str(arr)) = table.column(logical_name) {
        return Some(arr);
    }
    if let Some(ref aliases) = state.env_opts.aliases {
        if let Some(target) = aliases.get(logical_name)
            && let Some(ColumnData::Str(arr)) = table.column(target)
        {
            return Some(arr);
        }
        for (phys, aliased) in aliases {
            if aliased == logical_name
                && let Some(ColumnData::Str(arr)) = table.column(phys)
            {
                return Some(arr);
            }
        }
    }
    if let Some(ref rename) = state.env_opts.rename {
        for (phys, renamed) in rename {
            if renamed == logical_name
                && let Some(ColumnData::Str(arr)) = table.column(phys)
            {
                return Some(arr);
            }
        }
    }
    None
}

pub fn resolve_table_symbol_column(state: &RoutingTableInput) -> Option<&StringArray> {
    if let Some(ref sym_col) = state.physical_symbol_col
        && let Some(arr) = resolve_table_string_column(state, sym_col)
    {
        return Some(arr);
    }
    for candidate in ["symbol", "ts_code", "code", "instrument", "ticker"] {
        if let Some(arr) = resolve_table_string_column(state, candidate) {
            return Some(arr);
        }
    }
    None
}

pub fn extract_routing_symbol_panel(
    routing_table: Option<&RoutingTableInput>,
    explicit_field: Option<&str>,
    all_dates: &[TradingDate],
    canon_symbols: &[String],
    cutoff_date: Option<NaiveDate>,
) -> Result<Option<Vec<Option<String>>>, LabError> {
    let field_name = explicit_field.unwrap_or("dominant_contract");
    let Some(state) = routing_table else {
        if let Some(explicit) = explicit_field {
            return Err(invalid_arg(format!(
                "matching_symbol_field={explicit:?} requires a Lab with an in-memory panel table \
                 (from_dataframe / from_parquet / from_data_spec)"
            )));
        }
        return Ok(None);
    };
    let Some(val_arr) = resolve_table_string_column(state, field_name) else {
        if let Some(explicit) = explicit_field {
            return Err(invalid_arg(format!(
                "matching_symbol_field={explicit:?} not found as a string column in lab data"
            )));
        }
        return Ok(None);
    };
    let Some(sym_arr) = resolve_table_symbol_column(state) else {
        return Err(invalid_arg(format!(
            "matching_symbol_field={field_name:?}: could not locate symbol column in lab data"
        )));
    };
    let Some(date_col_data) = state.table.column(&state.physical_date_col) else {
        return Err(invalid_arg(format!(
            "matching_symbol_field={field_name:?}: date column {:?} not found in lab data",
            state.physical_date_col
        )));
    };

    let (date_days, date_valid) = date_col_data.to_date32();
    let cutoff_days = cutoff_date.map(naive_date_to_epoch_days);
    let mut date_to_row: HashMap<i32, usize> = HashMap::with_capacity(all_dates.len());
    for (t, d) in all_dates.iter().enumerate() {
        let civil =
            Date::try_from(*d).map_err(|_| invalid_arg("trading date out of civil Date range"))?;
        let nd = NaiveDate::try_from(civil)
            .map_err(|_| invalid_arg("trading date out of NaiveDate range"))?;
        let ed = naive_date_to_epoch_days(nd);
        if cutoff_days.is_none_or(|c| ed <= c) {
            date_to_row.insert(ed, t);
        }
    }
    let sym_to_col: HashMap<&str, usize> = canon_symbols
        .iter()
        .enumerate()
        .map(|(j, s)| (s.as_str(), j))
        .collect();
    let n_dates = all_dates.len();
    let n_syms = canon_symbols.len();
    let mut panel: Vec<Option<String>> = vec![None; n_dates * n_syms];
    let n_rows = state.table.num_rows();
    for r in 0..n_rows {
        if date_valid.get(r).copied().unwrap_or(0) == 0 {
            continue;
        }
        let Some(&ed) = date_days.get(r) else {
            continue;
        };
        let Some(&t) = date_to_row.get(&ed) else {
            continue;
        };
        if sym_arr.is_null(r) || val_arr.is_null(r) {
            continue;
        }
        let sym = sym_arr.value(r).trim();
        let routed = val_arr.value(r).trim();
        if routed.is_empty() {
            continue;
        }
        if let Some(&j) = sym_to_col.get(sym)
            && let Some(slot) = panel.get_mut(t * n_syms + j)
        {
            *slot = Some(routed.to_string());
        }
    }
    Ok(Some(panel))
}

// ---------------------------------------------------------------------------
// 6. Pseudo-Production Replay Request, Outcome & Pure-Rust Engine (AF-102..AF-157)
// ---------------------------------------------------------------------------

/// Optional session-identity metadata enabling bounded target-weight LRU caching (`AF-125`).
#[derive(Debug, Clone)]
pub struct PseudoProdCacheContext {
    pub lab_instance_id: u64,
    pub mem_table_gen: u64,
    pub data_range: Option<(NaiveDate, NaiveDate)>,
    pub default_mask: Option<String>,
    pub univ_digest: String,
    pub signal_opt_fp: Option<String>,
}

/// Pure-Rust request configuration for `PipelineRunner::run_pseudo_prod` / `run_pseudo_prod_pure`.
#[derive(Clone)]
pub struct PseudoProdRequest {
    pub fit_window: Option<(NaiveDate, NaiveDate)>,
    pub window: Option<(NaiveDate, NaiveDate)>,
    pub initial_cash: f64,
    pub matching: String,
    pub intraday_sources: Option<(TableSource, Option<TableSource>)>,
    pub lot_rounding: Option<String>,
    pub sell_before_buy: bool,
    pub refit_mode: LiveRefitMode,
    pub execution: Option<ExecutionSpec>,
    pub matching_symbol_field: Option<String>,
    pub optimizer: Option<PipelineBookConfig>,
    pub external_factors: BTreeMap<String, ExternalFactorPanel>,
    pub default_mask: Option<String>,
    pub max_threads: Option<usize>,
    pub cache_context: Option<PseudoProdCacheContext>,
    pub routing_table: Option<RoutingTableInput>,
}

impl Default for PseudoProdRequest {
    fn default() -> Self {
        Self {
            fit_window: None,
            window: None,
            initial_cash: 1_000_000.0,
            matching: "bar".to_string(),
            intraday_sources: None,
            lot_rounding: None,
            sell_before_buy: true,
            refit_mode: LiveRefitMode::AnchoredCadence,
            execution: None,
            matching_symbol_field: None,
            optimizer: None,
            external_factors: BTreeMap::new(),
            default_mask: None,
            max_threads: None,
            cache_context: None,
            routing_table: None,
        }
    }
}

/// Summary KPIs produced by `run_pseudo_prod_pure`.
#[derive(Debug, Clone)]
pub struct PseudoProdSummaryData {
    pub total_return: f64,
    pub ann_return: f64,
    pub ann_vol: f64,
    pub sharpe: f64,
    pub max_drawdown: f64,
    pub avg_daily_turnover_1way: f64,
    pub final_nav: f64,
    pub avg_cash_ratio: f64,
    pub n_days: usize,
    pub intraday_attribution: Option<IntradayExecutionAttribution>,
}

/// Per-day row in a Matrix-vs-Pseudo-Prod parity comparison (`AF-102`).
#[derive(Debug, Clone, PartialEq)]
pub struct PseudoProdParityDayRow {
    pub trade_date: String,
    pub signal_max_abs_diff: f64,
    pub weight_max_abs_diff: f64,
    pub pp_solver_status: String,
    pub matrix_solver_status: Option<String>,
    pub solver_status_match: bool,
    pub pp_return: f64,
    pub matrix_return: Option<f64>,
    pub return_diff: Option<f64>,
    pub pp_nav_norm: f64,
    pub matrix_nav_norm: Option<f64>,
}

/// Aggregate Matrix-vs-Pseudo-Prod parity diagnostics (`AF-102`).
#[derive(Debug, Clone, PartialEq)]
pub struct PseudoProdParityReport {
    pub signal_max_abs_diff: f64,
    pub weight_max_abs_diff: f64,
    pub solver_status_match_rate: f64,
    pub nav_tracking_error: f64,
    pub final_nav_diff: f64,
    pub n_days: usize,
    pub per_day: Vec<PseudoProdParityDayRow>,
    pub passed: bool,
}

/// Pure-Rust outcome of chronological day-by-day pseudo-production replay (`AF-102`, `AF-108`).
#[derive(Debug, Clone)]
pub struct PseudoProdOutcome {
    pub dates: Vec<String>,
    pub symbols: Vec<String>,
    pub matching: String,
    pub initial_cash: f64,
    pub nav: Vec<f64>,
    pub daily_returns: Vec<f64>,
    pub cash: Vec<f64>,
    pub cash_ratio: Vec<f64>,
    pub turnover_1way: Vec<f64>,
    pub realized_weights: Vec<f64>,
    pub target_weights: Vec<f64>,
    pub signals: Vec<f64>,
    pub solver_statuses: Vec<String>,
    pub summary_data: PseudoProdSummaryData,
}

impl PseudoProdOutcome {
    /// Build the 9-column Arrow `RecordBatch` backing `to_polars()` and `to_pandas()` (`AF-157`).
    pub fn build_record_batch(&self) -> Result<RecordBatch, ArrowError> {
        let turnover_2way: Vec<f64> = self.turnover_1way.iter().map(|&v| 2.0 * v).collect();
        let schema = Arc::new(Schema::new(vec![
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("nav", DataType::Float64, false),
            Field::new("daily_return", DataType::Float64, false),
            Field::new("return", DataType::Float64, false),
            Field::new("cash", DataType::Float64, false),
            Field::new("cash_ratio", DataType::Float64, false),
            Field::new("turnover_1way", DataType::Float64, false),
            Field::new("turnover_2way", DataType::Float64, false),
            Field::new("solver_status", DataType::Utf8, false),
        ]));
        let cols: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter_values(
                self.dates.iter().map(String::as_str),
            )),
            Arc::new(Float64Array::from(self.nav.clone())),
            Arc::new(Float64Array::from(self.daily_returns.clone())),
            Arc::new(Float64Array::from(self.daily_returns.clone())),
            Arc::new(Float64Array::from(self.cash.clone())),
            Arc::new(Float64Array::from(self.cash_ratio.clone())),
            Arc::new(Float64Array::from(self.turnover_1way.clone())),
            Arc::new(Float64Array::from(turnover_2way)),
            Arc::new(StringArray::from_iter_values(
                self.solver_statuses.iter().map(String::as_str),
            )),
        ];
        RecordBatch::try_new(schema, cols)
    }

    /// Compare this chronological replay against pre-extracted Matrix signal, optimizer weights,
    /// solver statuses, and backtest daily returns (`AF-102`).
    #[allow(
        clippy::too_many_arguments,
        reason = "pseudo-production parity summary binds reference and replay NAV/return/turnover series with tolerances"
    )]
    pub fn compare_matrix_raw(
        &self,
        mat_sig: Option<&RawMatrix>,
        mat_opt: Option<&RawMatrix>,
        mat_status_by_date: &HashMap<String, String>,
        mat_ret_by_date: &HashMap<String, f64>,
        signal_tol: f64,
        weight_tol: f64,
        tracking_error_tol: f64,
    ) -> Result<PseudoProdParityReport, LabError> {
        if !signal_tol.is_finite() || signal_tol < 0.0 {
            return Err(invalid_arg("signal_tol must be finite >= 0.0"));
        }
        if !weight_tol.is_finite() || weight_tol < 0.0 {
            return Err(invalid_arg("weight_tol must be finite >= 0.0"));
        }
        if !tracking_error_tol.is_finite() || tracking_error_tol < 0.0 {
            return Err(invalid_arg("tracking_error_tol must be finite >= 0.0"));
        }

        let n_syms = self.symbols.len();
        let sig_d_idx: HashMap<&str, usize> = mat_sig
            .map(|m| {
                m.dates
                    .iter()
                    .enumerate()
                    .map(|(i, d)| (d.as_str(), i))
                    .collect()
            })
            .unwrap_or_default();
        let sig_s_idx: HashMap<&str, usize> = mat_sig
            .map(|m| {
                m.symbols
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.as_str(), i))
                    .collect()
            })
            .unwrap_or_default();

        let opt_d_idx: HashMap<&str, usize> = mat_opt
            .map(|m| {
                m.dates
                    .iter()
                    .enumerate()
                    .map(|(i, d)| (d.as_str(), i))
                    .collect()
            })
            .unwrap_or_default();
        let opt_s_idx: HashMap<&str, usize> = mat_opt
            .map(|m| {
                m.symbols
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.as_str(), i))
                    .collect()
            })
            .unwrap_or_default();

        let mut signal_max_abs_diff = 0.0_f64;
        let mut weight_max_abs_diff = 0.0_f64;
        let mut status_matches: usize = 0;
        let mut status_total: usize = 0;
        let mut ret_diffs: Vec<f64> = Vec::with_capacity(self.dates.len());
        let mut pp_cum = 1.0_f64;
        let mut mat_cum = 1.0_f64;
        let mut has_mat_ret = false;
        let mut n_days: usize = 0;
        let mut per_day: Vec<PseudoProdParityDayRow> = Vec::with_capacity(self.dates.len());

        for (t, d) in self.dates.iter().enumerate() {
            let row_off = t * n_syms;
            let pp_st = self
                .solver_statuses
                .get(t)
                .map(String::as_str)
                .unwrap_or("");
            let is_skipped_hold_signal =
                matches!(pp_st, "hold_off_cadence" | "hard_exit_off_cadence")
                    && self
                        .signals
                        .get(row_off..row_off + n_syms)
                        .is_some_and(|row| row.iter().all(|v| v.is_nan()));
            let mut day_sig_diff = 0.0_f64;
            let mut aligned_any = false;

            if let Some(ms) = mat_sig
                && let Some(&mr) = sig_d_idx.get(d.as_str())
            {
                aligned_any = true;
                if !is_skipped_hold_signal {
                    let m_ncols = ms.symbols.len();
                    let m_off = mr * m_ncols;
                    for (j, sym) in self.symbols.iter().enumerate() {
                        if let Some(&mc) = sig_s_idx.get(sym.as_str()) {
                            let a = self.signals.get(row_off + j).copied().unwrap_or(f64::NAN);
                            let b = ms.values.get(m_off + mc).copied().unwrap_or(f64::NAN);
                            if a.is_nan() && b.is_nan() {
                                continue;
                            }
                            if a.is_nan() != b.is_nan() {
                                day_sig_diff = f64::INFINITY;
                                signal_max_abs_diff = f64::INFINITY;
                            } else {
                                let diff = (a - b).abs();
                                if diff > day_sig_diff {
                                    day_sig_diff = diff;
                                }
                                if diff > signal_max_abs_diff {
                                    signal_max_abs_diff = diff;
                                }
                            }
                        }
                    }
                }
            }

            let mat_st_opt = mat_status_by_date.get(d.as_str()).map(String::as_str);
            let is_agreed_hold_day =
                matches!(pp_st, "hold_off_cadence" | "no_eligible") && mat_st_opt == Some(pp_st);

            let mut day_w_diff = 0.0_f64;
            if let Some(mo) = mat_opt
                && let Some(&mr) = opt_d_idx.get(d.as_str())
            {
                aligned_any = true;
                if !is_agreed_hold_day {
                    let m_ncols = mo.symbols.len();
                    let m_off = mr * m_ncols;
                    for (j, sym) in self.symbols.iter().enumerate() {
                        if let Some(&mc) = opt_s_idx.get(sym.as_str()) {
                            let a = self.target_weights.get(row_off + j).copied().unwrap_or(0.0);
                            let b = mo.values.get(m_off + mc).copied().unwrap_or(0.0);
                            let a_eff = if a.is_finite() { a } else { 0.0 };
                            let b_eff = if b.is_finite() { b } else { 0.0 };
                            let diff = (a_eff - b_eff).abs();
                            if diff > day_w_diff {
                                day_w_diff = diff;
                            }
                            if diff > weight_max_abs_diff {
                                weight_max_abs_diff = diff;
                            }
                        }
                    }
                }
            }

            let st_match = match mat_st_opt {
                Some(mst) => {
                    aligned_any = true;
                    status_total += 1;
                    let ok = pp_st == mst;
                    if ok {
                        status_matches += 1;
                    }
                    ok
                }
                None => true,
            };

            let pp_r = self.daily_returns.get(t).copied().unwrap_or(0.0);
            let mat_r_opt = mat_ret_by_date.get(d.as_str()).copied();
            if mat_r_opt.is_some() {
                aligned_any = true;
            }
            if !aligned_any && mat_sig.is_some() {
                continue;
            }
            n_days += 1;
            if pp_r.is_finite() {
                pp_cum *= 1.0 + pp_r;
            }
            let (r_diff_opt, mat_cum_opt) = match mat_r_opt {
                Some(mr) if mr.is_finite() => {
                    has_mat_ret = true;
                    mat_cum *= 1.0 + mr;
                    let rd = pp_r - mr;
                    if rd.is_finite() {
                        ret_diffs.push(rd);
                    }
                    (Some(rd), Some(mat_cum))
                }
                _ => (None, None),
            };

            per_day.push(PseudoProdParityDayRow {
                trade_date: d.clone(),
                signal_max_abs_diff: day_sig_diff,
                weight_max_abs_diff: day_w_diff,
                pp_solver_status: pp_st.to_string(),
                matrix_solver_status: mat_st_opt.map(ToString::to_string),
                solver_status_match: st_match,
                pp_return: pp_r,
                matrix_return: mat_r_opt,
                return_diff: r_diff_opt,
                pp_nav_norm: pp_cum,
                matrix_nav_norm: mat_cum_opt,
            });
        }

        let solver_status_match_rate = if status_total > 0 {
            (status_matches as f64) / (status_total as f64)
        } else {
            1.0
        };

        let nav_tracking_error = if ret_diffs.len() > 1 {
            let nf = ret_diffs.len() as f64;
            let mean = ret_diffs.iter().sum::<f64>() / nf;
            let var = ret_diffs.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (nf - 1.0);
            var.max(0.0).sqrt() * 252.0_f64.sqrt()
        } else {
            0.0
        };

        let final_nav_diff = if has_mat_ret {
            (pp_cum - mat_cum).abs()
        } else {
            0.0
        };

        let passed = n_days > 0
            && signal_max_abs_diff.is_finite()
            && signal_max_abs_diff <= signal_tol
            && weight_max_abs_diff.is_finite()
            && weight_max_abs_diff <= weight_tol
            && solver_status_match_rate >= 0.99
            && nav_tracking_error.is_finite()
            && nav_tracking_error <= tracking_error_tol
            && final_nav_diff.is_finite()
            && final_nav_diff <= tracking_error_tol;

        Ok(PseudoProdParityReport {
            signal_max_abs_diff,
            weight_max_abs_diff,
            solver_status_match_rate,
            nav_tracking_error,
            final_nav_diff,
            n_days,
            per_day,
            passed,
        })
    }
}
