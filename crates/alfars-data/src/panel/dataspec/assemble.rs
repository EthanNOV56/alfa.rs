//! Stage-1 DataSpec assembly, causal `adj_factor` sanitization, warmup/lookback planning,
//! ForeignAsset static analysis, content-addressed cache keys, and atomic disk caching (L1).
//!
//! Zero Polars, zero PyO3, zero `unsafe`. Ready for L3 (`alfars-lab`) to orchestrate Step 8
//! (`ForeignAsset` ephemeral panel projection) between `assemble_stage1_primary` and
//! `apply_post_derived_and_finalize`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ahash::AHashMap;
use arrow::array::{Array, StringBuilder};
use chrono::{Duration, NaiveDate};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::DataError;

use super::dsl::{
    DslEvalContext, DslValueKind, ast_called_ops, ast_max_ts_delay, estimate_expr_lookback_td,
    eval_dsl, eval_dsl_bool_mask, parse_dsl, partition_derived_expressions,
};
use super::spec::{
    DataSpec, ForeignAsset, JoinSpec, SanitizeAdjFactor, TableSource, UniverseSpec, normalize_path,
    path_to_posix, sha256_hex_prefix,
};
pub use super::table::{ColumnData, ColumnKind, DataTable};
use super::table::{
    epoch_days_to_iso, epoch_days_to_naive_date, naive_date_to_epoch_days, naive_date_to_ymd_str,
};
use crate::panel::align::joins::execute_joins_with_full_calendar;
use crate::storage::io::{
    fingerprint_source, load_calendar_dates, load_table_raw, read_table_parquet,
    write_table_parquet,
};

// ---------------------------------------------------------------------------
// Causal adj_factor Sanitization (AF-037)
// ---------------------------------------------------------------------------

/// Sanitize `"adj_factor"` according to `policy`:
/// - `FfillOrOne`: strictly causal per-symbol forward-fill replacing null/non-finite/`<= 0.0`,
///   falling back to `1.0` before an instrument's first valid observation.
/// - `Strict`: fail-closed error (`"invalid adj_factor"`) if any cell is null/non-finite/`<= 0.0`.
pub fn sanitize_adj_factor(
    table: &mut DataTable,
    key_col: &str,
    policy: SanitizeAdjFactor,
) -> Result<(), DataError> {
    if table.is_empty() {
        return Ok(());
    }
    let n = table.num_rows();
    let Some(af_col) = table.column("adj_factor") else {
        return Ok(());
    };

    // Fast path: non-null F64 where all values are finite and > 0.0
    if let ColumnData::F64 {
        values,
        valid: None,
    } = af_col
        && values.iter().all(|&v| v.is_finite() && v > 0.0)
    {
        return Ok(());
    }

    let (vals, valid) = af_col.to_f64_with_valid();
    match policy {
        SanitizeAdjFactor::Strict => {
            for i in 0..n {
                if valid[i] == 0 || !vals[i].is_finite() || vals[i] <= 0.0 {
                    return Err(DataError::Contract {
                        detail: format!(
                            "invalid adj_factor at row {i}: {}",
                            if valid[i] == 0 {
                                "null".to_string()
                            } else {
                                vals[i].to_string()
                            }
                        ),
                    });
                }
            }
            Ok(())
        }
        SanitizeAdjFactor::FfillOrOne => {
            let key_arr = table
                .column(key_col)
                .ok_or_else(|| DataError::Contract {
                    detail: format!("sanitize_adj_factor missing key column {key_col:?}"),
                })?
                .to_str_array();
            let mut last_by_sym: AHashMap<Option<&str>, f64> = AHashMap::new();
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let k = (!key_arr.is_null(i)).then(|| key_arr.value(i));
                if valid[i] != 0 && vals[i].is_finite() && vals[i] > 0.0 {
                    last_by_sym.insert(k, vals[i]);
                    out.push(vals[i]);
                } else {
                    out.push(last_by_sym.get(&k).copied().unwrap_or(1.0));
                }
            }
            table.set_column("adj_factor", ColumnData::f64_non_null(out))
        }
    }
}

// ---------------------------------------------------------------------------
// Warmup / Lookback Planning & ForeignAsset Static Analysis (AF-035/037)
// ---------------------------------------------------------------------------

/// Compute a safe lower-bound date for pruning `spec.primary` before loading.
pub fn compute_safe_primary_min_date(
    spec: &DataSpec,
    warmup_start: Option<NaiveDate>,
) -> Option<NaiveDate> {
    let ws = warmup_start?;
    let (static_pre, _) = partition_derived_expressions(&spec.derived, &spec.foreign_assets, None);
    let mut has_bar_idx = false;
    let mut has_ffill = false;
    let mut max_delay = 0usize;

    for (_, expr_str) in &static_pre {
        if let Ok(ast) = parse_dsl(expr_str) {
            let ops = ast_called_ops(&ast);
            if ops.contains("bar_index_since_listing") {
                has_bar_idx = true;
            }
            if ops.contains("ffill") {
                has_ffill = true;
            }
            max_delay = max_delay.max(ast_max_ts_delay(&ast));
        }
    }

    if !has_bar_idx {
        if !has_ffill && max_delay == 0 {
            return Some(ws);
        }
        let buf_days = ((max_delay as f64 * 1.55) as i64 + 15).max(if has_ffill { 60 } else { 0 });
        return Some(ws - Duration::days(buf_days));
    }

    // `bar_index_since_listing()` is present: only prune Hive directory primary when `calendar`
    // is supplied so exact pre-window trading-day offset from `list_date` can be computed causally.
    let is_dir_src = spec
        .primary
        .source
        .as_path()
        .is_some_and(|p| normalize_path(p).is_dir());
    if is_dir_src && spec.calendar.is_some() {
        Some(ws)
    } else {
        None
    }
}

/// Collect expressions for `requested` universes plus all transitive `parent` universes.
pub fn collect_universe_chain_exprs(
    universes: &[UniverseSpec],
    requested: &[String],
) -> Vec<String> {
    if requested.is_empty() {
        return Vec::new();
    }
    let u_map: AHashMap<&str, &UniverseSpec> =
        universes.iter().map(|u| (u.name.as_str(), u)).collect();
    let mut seen: HashSet<String> = HashSet::new();
    let mut stack: Vec<String> = requested.to_vec();
    let mut exprs: Vec<String> = Vec::new();
    while let Some(name) = stack.pop() {
        if !seen.insert(name.clone()) {
            continue;
        }
        if let Some(spec) = u_map.get(name.as_str()) {
            exprs.push(spec.expr.clone());
            if let Some(parent) = &spec.parent {
                stack.push(parent.clone());
            }
        }
    }
    exprs
}

/// Infer required trading-day rolling/lag warmup lookback for a `ForeignAsset`.
pub fn infer_foreign_asset_lookback_td(fa: &ForeignAsset) -> usize {
    let mut exprs: Vec<String> = Vec::new();
    if let Some(pf) = &fa.project_fields {
        for (_, e) in pf {
            exprs.push(e.clone());
        }
    }
    if let Some(pu) = &fa.project_universes {
        exprs.extend(collect_universe_chain_exprs(&fa.data.universes, pu));
    }
    for (_, e) in &fa.data.derived {
        exprs.push(e.clone());
    }
    for (_, e) in &fa.data.post_derived {
        exprs.push(e.clone());
    }
    let mut max_td = exprs
        .iter()
        .map(|e| estimate_expr_lookback_td(e))
        .max()
        .unwrap_or(0);
    for j in &fa.data.joins {
        match j {
            JoinSpec::EventCount(ec) => {
                max_td = max_td.max(ec.window_td);
            }
            JoinSpec::EventAgg(ea) => {
                if let Some(w) = ea.window_days {
                    let td = ((w as usize * 5) / 7) + 5;
                    max_td = max_td.max(td);
                }
            }
            _ => {}
        }
    }
    max_td
}

/// Compute a cutoff-invariant warmup start date for a `ForeignAsset` source panel.
pub fn compute_lookback_start_date(
    parent_min_date: NaiveDate,
    lookback_td: usize,
    explicit: bool,
    calendar_source: Option<&TableSource>,
    cutoff: Option<NaiveDate>,
) -> Result<NaiveDate, DataError> {
    if explicit && lookback_td == 0 {
        return Ok(parent_min_date);
    }
    let eff_td = if explicit {
        lookback_td
    } else if lookback_td > 0 {
        lookback_td + 30
    } else {
        15
    };
    if let Some(cal_src) = calendar_source {
        let cal_dates = load_calendar_dates(cal_src, cutoff)?;
        if !cal_dates.is_empty() {
            let pos = cal_dates.partition_point(|&d| d < parent_min_date);
            let step = if explicit { eff_td } else { eff_td + 10 };
            let target_pos = pos.saturating_sub(step);
            return Ok(cal_dates[target_pos]);
        }
    }
    let cal_days = (eff_td as f64 * 1.55) as i64 + 25;
    Ok(parent_min_date - Duration::days(cal_days))
}

/// Compute causal `src_warmup_start` for a `ForeignAsset` (AF-035).
pub fn compute_foreign_warmup_start(
    fa: &ForeignAsset,
    parent_min_date: Option<NaiveDate>,
    cutoff: Option<NaiveDate>,
) -> Result<Option<NaiveDate>, DataError> {
    let Some(p_min) = parent_min_date else {
        return Ok(None);
    };
    if let Some(explicit_lb) = fa.lookback_days {
        return Ok(Some(compute_lookback_start_date(
            p_min,
            explicit_lb,
            true,
            fa.data.calendar.as_ref(),
            cutoff,
        )?));
    }
    let inferred = infer_foreign_asset_lookback_td(fa);
    Ok(Some(compute_lookback_start_date(
        p_min,
        inferred,
        false,
        fa.data.calendar.as_ref(),
        cutoff,
    )?))
}

fn expr_calls_cs_or_group(expr: &str) -> bool {
    let bytes = expr.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &expr[start..i];
            if ident.starts_with("cs_") || ident.starts_with("group_") {
                let mut j = i;
                while j < n && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < n && bytes[j] == b'(' {
                    return true;
                }
            }
        } else {
            i += 1;
        }
    }
    false
}

/// Return `true` if any projected field or universe (or ancestor) uses cross-sectional ops (`cs_*`/`group_*`).
pub fn foreign_asset_needs_full_market(fa: &ForeignAsset) -> bool {
    if let Some(pf) = &fa.project_fields
        && pf.iter().any(|(_, e)| expr_calls_cs_or_group(e))
    {
        return true;
    }
    if let Some(pu) = &fa.project_universes {
        let u_exprs = collect_universe_chain_exprs(&fa.data.universes, pu);
        if u_exprs.iter().any(|e| expr_calls_cs_or_group(e)) {
            return true;
        }
    }
    false
}

const OHLCV_PRICE_COLS: &[&str] = &[
    "open",
    "high",
    "low",
    "close",
    "vwap",
    "vol",
    "volume",
    "adj_factor",
    "raw_open",
    "raw_high",
    "raw_low",
    "raw_close",
    "raw_vwap",
    "raw_vol",
    "raw_volume",
];

/// Return minimal column subset needed to evaluate `exprs` in Rust without dropping `adj_factor`
/// when OHLCV price/volume fields are referenced.
pub fn slim_source_columns(
    df_cols: &[String],
    key_col: &str,
    date_col: &str,
    exprs: &[String],
    spec: &DataSpec,
) -> Vec<String> {
    let col_set: HashSet<&str> = df_cols.iter().map(String::as_str).collect();
    let mut tokens: HashSet<String> = HashSet::new();
    for e in exprs {
        let bytes = e.as_bytes();
        let n = bytes.len();
        let mut i = 0;
        while i < n {
            if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                let start = i;
                i += 1;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                tokens.insert(e[start..i].to_string());
            } else {
                i += 1;
            }
        }
    }

    let mut matched: HashSet<String> = tokens
        .iter()
        .filter(|t| col_set.contains(t.as_str()))
        .cloned()
        .collect();
    for tok in &tokens {
        if let Some(base) = tok.strip_prefix("raw_")
            && col_set.contains(base)
        {
            matched.insert(base.to_string());
        }
    }
    for (phys, alias) in &spec.aliases {
        if tokens.contains(alias) && col_set.contains(phys.as_str()) {
            matched.insert(phys.clone());
        }
    }
    for (phys, renamed) in &spec.rename {
        if tokens.contains(renamed) && col_set.contains(phys.as_str()) {
            matched.insert(phys.clone());
        }
    }
    if col_set.contains("adj_factor")
        && (OHLCV_PRICE_COLS
            .iter()
            .any(|&c| matched.contains(c) || tokens.contains(c)))
    {
        matched.insert("adj_factor".into());
    }

    let mut keep: Vec<String> = vec![key_col.to_string(), date_col.to_string()];
    for c in df_cols {
        if matched.contains(c) && c != key_col && c != date_col {
            keep.push(c.clone());
        }
    }
    if keep.len() == 2 {
        for c in df_cols {
            if c != key_col && c != date_col {
                keep.push(c.clone());
                break;
            }
        }
    }
    keep
}

// ---------------------------------------------------------------------------
// Content-Addressed Source Fingerprinting & Cache Key
// ---------------------------------------------------------------------------

/// Collect recursive source file/batch fingerprints for `spec` under `[min_date, cutoff]`.
pub fn collect_spec_fingerprints(
    spec: &DataSpec,
    cutoff: Option<NaiveDate>,
    min_date: Option<NaiveDate>,
    warmup_start: Option<NaiveDate>,
) -> Result<Value, DataError> {
    let fa_parent_min = warmup_start.or(min_date);
    let fa_fps = if spec.foreign_assets.is_empty() {
        Value::Null
    } else {
        let mut m = Map::new();
        for (k, fa) in &spec.foreign_assets {
            let fa_warmup = compute_foreign_warmup_start(fa, fa_parent_min, cutoff)?;
            let fa_min = compute_safe_primary_min_date(&fa.data, fa_warmup);
            let sub_fp = collect_spec_fingerprints(&fa.data, cutoff, fa_min, fa_warmup)?;
            m.insert(k.clone(), sub_fp);
        }
        Value::Object(m)
    };

    let primary_fp = fingerprint_source(&spec.primary, cutoff, min_date, None)?;
    let cal_fp = match &spec.calendar {
        Some(c) => fingerprint_source(c, None, None, None)?,
        None => Value::Null,
    };
    let mut join_fps = Vec::with_capacity(spec.joins.len());
    for j in &spec.joins {
        let j_min =
            match j {
                JoinSpec::Table(tj)
                    if tj.on.iter().any(|k| {
                        k == &spec.primary.date_col || k == "trade_date" || k == "date"
                    }) =>
                {
                    min_date
                }
                JoinSpec::EventCount(ec) => {
                    min_date.map(|d| d - Duration::days((ec.window_td as f64 * 1.55) as i64 + 45))
                }
                JoinSpec::EventAgg(ea) => {
                    let has_revision = ea.aggs.values().any(|e| {
                        super::spec::parse_event_agg_expr(e).is_ok_and(|op| op.is_revision())
                    });
                    if has_revision || ea.target_date.is_some() {
                        None
                    } else {
                        ea.window_days
                            .and_then(|w| min_date.map(|d| d - Duration::days(i64::from(w) + 30)))
                    }
                }
                _ => None,
            };
        join_fps.push(fingerprint_source(j.source(), cutoff, j_min, None)?);
    }

    Ok(json!({
        "calendar": cal_fp,
        "foreign_assets": fa_fps,
        "joins": join_fps,
        "primary": primary_fp,
        "spec": spec.to_json_value(),
    }))
}

/// Compute a deterministic 24-hex-char content-addressed cache key for `spec`.
pub fn compute_dataspec_cache_key(
    spec: &DataSpec,
    cutoff: Option<NaiveDate>,
    warmup_start: Option<NaiveDate>,
    data_range: Option<(NaiveDate, NaiveDate)>,
    primary_min_date: Option<NaiveDate>,
) -> Result<String, DataError> {
    let sources = collect_spec_fingerprints(spec, cutoff, primary_min_date, warmup_start)?;
    let payload = json!({
        "cutoff": cutoff.map(|d| d.format("%Y-%m-%d").to_string()),
        "data_range": data_range.map(|(s, e)| vec![
            s.format("%Y-%m-%d").to_string(),
            e.format("%Y-%m-%d").to_string(),
        ]),
        "primary_min_date": primary_min_date.map(|d| d.format("%Y-%m-%d").to_string()),
        "schema": "alfars.dataspec.cache.v2",
        "sources": sources,
        "warmup_start": warmup_start.map(|d| d.format("%Y-%m-%d").to_string()),
    });
    let raw = serde_json::to_string(&payload).map_err(|e| DataError::Internal {
        reason: format!("failed to serialize cache key payload: {e}"),
    })?;
    Ok(sha256_hex_prefix(raw.as_bytes(), 24))
}

// ---------------------------------------------------------------------------
// Stage-1 Primary Assembly & Finalization
// ---------------------------------------------------------------------------

/// Intermediate Stage-1 assembled primary table ready for `alfars-lab`'s Step 8
/// (`ForeignAsset` ephemeral panel projection) and Step 8.5 (`apply_post_derived_and_finalize`).
#[derive(Debug, Clone)]
pub struct Stage1Output {
    pub table: DataTable,
    pub key_col: String,
    pub date_col: String,
    /// Parsed primary dates `(days, valid)` aligned with `table` rows.
    pub parsed_dates: (Vec<i32>, Vec<u8>),
    /// Causal trading calendar (`<= cutoff`), sorted ascending.
    pub calendar_dates: Vec<NaiveDate>,
    /// Full untruncated static exchange calendar for `derived`/`post_derived` schedule arithmetic (`AF-082`).
    pub full_calendar_dates: Vec<NaiveDate>,
    /// Deferred `spec.derived` expressions referencing `ForeignAsset` outputs.
    pub deferred_derived: Vec<(String, String)>,
    /// Lower-bound date used when pruning primary Hive partitions.
    pub primary_min_date: Option<NaiveDate>,
}

/// Finalized Stage-1 output with sorted ISO dates, unique symbols, and canonical `Date32` `date_col`.
#[derive(Debug, Clone)]
pub struct AssembledDataSpec {
    pub table: DataTable,
    pub avail_dates: Vec<String>,
    pub avail_symbols: Vec<String>,
    pub calendar_dates: Vec<NaiveDate>,
}

/// Execute Steps 1–7 of Stage-1 DataSpec assembly:
/// 1. Load primary physically pruned at `[primary_min_date, cutoff]` + optional `symbols` filter
/// 2. Load causal trading calendar (`<= cutoff`)
/// 3. Execute all 7 PIT joins
/// 4. Apply `row_filter`
/// 5. Deterministic sort by `(key_col, parsed_date)`
/// 6. Partition `derived` & evaluate pre-foreign `derived` expressions
/// 7. Causal `adj_factor` sanitization (`ffill_or_one`)
/// 8. Optional `warmup_start` trim AFTER causal counters (`bar_index_since_listing`, `ffill`)
pub fn assemble_stage1_primary(
    spec: &DataSpec,
    cutoff: Option<NaiveDate>,
    warmup_start: Option<NaiveDate>,
) -> Result<Stage1Output, DataError> {
    spec.validate()?;
    let key_col = spec.primary.key.clone();
    let date_col = spec.primary.date_col.clone();
    let primary_min_date = compute_safe_primary_min_date(spec, warmup_start);

    // 1) Load primary physically truncated at [primary_min_date, cutoff]
    let mut table = load_table_raw(
        &spec.primary,
        cutoff,
        primary_min_date,
        Some(date_col.as_str()),
        None,
        None,
    )?;
    if table.is_empty() {
        return Err(DataError::Contract {
            detail: format!(
                "DataSpec primary source produced 0 rows (cutoff={cutoff:?}, min_date={primary_min_date:?})"
            ),
        });
    }

    if let Some(syms) = &spec.symbols {
        let sym_set: HashSet<&str> = syms.iter().map(String::as_str).collect();
        let k_arr = table
            .column(&key_col)
            .ok_or_else(|| DataError::Contract {
                detail: format!("DataSpec primary key column {key_col:?} not found"),
            })?
            .to_str_array();
        let keep: Vec<bool> = (0..table.num_rows())
            .map(|i| !k_arr.is_null(i) && sym_set.contains(k_arr.value(i)))
            .collect();
        table = table.filter_mask(&keep);
        if table.is_empty() {
            return Err(DataError::Contract {
                detail: "DataSpec symbol filter left 0 rows".into(),
            });
        }
    }

    // 2) Optional calendar loading: load full static exchange schedule with `cutoff = None`
    // for `derived` schedule arithmetic (AF-082: zero market/price/event leakage), while
    // retaining `calendar_dates` truncated to `<= cutoff` for causal panel/join boundaries.
    let (full_calendar_dates, calendar_dates): (Vec<NaiveDate>, Vec<NaiveDate>) =
        if let Some(cal_src) = &spec.calendar {
            let full = load_calendar_dates(cal_src, None)?;
            let truncated = match cutoff {
                Some(c) => full.iter().copied().filter(|&d| d <= c).collect(),
                None => full.clone(),
            };
            (full, truncated)
        } else {
            let (days, valid) = table
                .column(&date_col)
                .ok_or_else(|| DataError::Contract {
                    detail: format!("DataSpec primary date column {date_col:?} not found"),
                })?
                .to_date32();
            let mut uniq: Vec<i32> = days
                .iter()
                .zip(valid.iter())
                .filter_map(|(&d, &m)| (m != 0).then_some(d))
                .collect();
            uniq.sort_unstable();
            uniq.dedup();
            let panel_dates: Vec<NaiveDate> = uniq
                .into_iter()
                .filter_map(epoch_days_to_naive_date)
                .collect();
            (panel_dates.clone(), panel_dates)
        };
    let full_cal_i32: Vec<i32> = full_calendar_dates
        .iter()
        .map(|&d| naive_date_to_epoch_days(d))
        .collect();
    let pruned_min_i32 = primary_min_date.map(naive_date_to_epoch_days);

    // 3) Execute declarative PIT joins (retaining parsed primary dates)
    let (mut table, mut parsed_dates) = execute_joins_with_full_calendar(
        table,
        &spec.joins,
        &key_col,
        &date_col,
        cutoff,
        &calendar_dates,
        &full_calendar_dates,
    )?;

    // 4) Apply row_filter BEFORE listing-bar counts
    if let Some(rf) = &spec.row_filter
        && !rf.trim().is_empty()
    {
        let ctx = DslEvalContext {
            key_col: Some(&key_col),
            date_col: Some(&date_col),
            calendar_dates: &full_cal_i32,
            pruned_min_date: pruned_min_i32,
            sorted_by_key_date: false,
            preparsed_dates: Some(&parsed_dates),
        };
        let mask = eval_dsl_bool_mask(rf, &table, &ctx)?;
        table = table.filter_mask(&mask);
        let new_days: Vec<i32> = parsed_dates
            .0
            .iter()
            .zip(mask.iter())
            .filter_map(|(&d, &k)| k.then_some(d))
            .collect();
        let new_valid: Vec<u8> = parsed_dates
            .1
            .iter()
            .zip(mask.iter())
            .filter_map(|(&v, &k)| k.then_some(v))
            .collect();
        parsed_dates = (new_days, new_valid);
    }

    // 5) Sort deterministically by (key_col, parsed_date) so causal counters & ts_* are canonical
    let pairs: Vec<(i32, u8)> = parsed_dates
        .0
        .iter()
        .copied()
        .zip(parsed_dates.1.iter().copied())
        .collect();
    let (sorted_table, order) = table.sort_by_key_and_date(&key_col, &pairs)?;
    table = sorted_table;
    parsed_dates = (
        order.iter().map(|&i| parsed_dates.0[i]).collect(),
        order.iter().map(|&i| parsed_dates.1[i]).collect(),
    );

    // Partition spec.derived into pre-foreign vs auto-deferred post-foreign expressions (AF-037)
    let existing_pre: HashSet<String> = table.column_names().into_iter().collect();
    let (pre_derived, deferred_derived) =
        partition_derived_expressions(&spec.derived, &spec.foreign_assets, Some(&existing_pre));

    // 6) Evaluate pre-foreign derived columns in insertion order
    for (col_name, expr_str) in &pre_derived {
        let ctx = DslEvalContext {
            key_col: Some(&key_col),
            date_col: Some(&date_col),
            calendar_dates: &full_cal_i32,
            pruned_min_date: pruned_min_i32,
            sorted_by_key_date: true,
            preparsed_dates: Some(&parsed_dates),
        };
        let res = eval_dsl(expr_str, &table, &ctx)?;
        let col = if res.kind == DslValueKind::Bool {
            res.data.cast_to(ColumnKind::F64)
        } else {
            res.data
        };
        table.set_column(col_name.clone(), col)?;
    }

    // 6.5) Causal adj_factor sanitization BEFORE warmup_start trim (AF-037)
    if spec.sanitize_adj_factor == SanitizeAdjFactor::FfillOrOne && table.has_column("adj_factor") {
        sanitize_adj_factor(&mut table, &key_col, SanitizeAdjFactor::FfillOrOne)?;
    }

    // 7) Optional warmup_start lower-bound trim AFTER causal counters
    if let Some(ws) = warmup_start {
        let ws_day = naive_date_to_epoch_days(ws);
        let need_trim = parsed_dates
            .0
            .iter()
            .zip(parsed_dates.1.iter())
            .any(|(&d, &m)| m == 0 || d < ws_day);
        if need_trim {
            let keep: Vec<bool> = (0..table.num_rows())
                .map(|i| parsed_dates.1[i] != 0 && parsed_dates.0[i] >= ws_day)
                .collect();
            table = table.filter_mask(&keep);
            let new_days: Vec<i32> = parsed_dates
                .0
                .iter()
                .zip(keep.iter())
                .filter_map(|(&d, &k)| k.then_some(d))
                .collect();
            let new_valid: Vec<u8> = parsed_dates
                .1
                .iter()
                .zip(keep.iter())
                .filter_map(|(&v, &k)| k.then_some(v))
                .collect();
            parsed_dates = (new_days, new_valid);
        }
    }

    // Fail-closed strict adj_factor check if no post-derived expression will overwrite adj_factor
    if spec.sanitize_adj_factor == SanitizeAdjFactor::Strict
        && table.has_column("adj_factor")
        && !deferred_derived.iter().any(|(c, _)| c == "adj_factor")
        && !spec.post_derived.iter().any(|(c, _)| c == "adj_factor")
    {
        sanitize_adj_factor(&mut table, &key_col, SanitizeAdjFactor::Strict)?;
    }

    Ok(Stage1Output {
        table,
        key_col,
        date_col,
        parsed_dates,
        calendar_dates,
        full_calendar_dates,
        deferred_derived,
        primary_min_date,
    })
}

/// Execute Step 8.5 (auto-deferred `derived` + explicit `post_derived`) and finalize
/// canonical `Date32` `date_col`, `avail_dates`, and `avail_symbols`.
pub fn apply_post_derived_and_finalize(
    mut stage1: Stage1Output,
    spec: &DataSpec,
) -> Result<AssembledDataSpec, DataError> {
    let cal_i32: Vec<i32> = stage1
        .full_calendar_dates
        .iter()
        .map(|&d| naive_date_to_epoch_days(d))
        .collect();
    let pruned_min_i32 = stage1.primary_min_date.map(naive_date_to_epoch_days);

    let mut post_items: Vec<(String, String)> = stage1.deferred_derived;
    post_items.extend(spec.post_derived.iter().cloned());

    let mut post_touched_adj = false;
    for (col_name, expr_str) in &post_items {
        let ctx = DslEvalContext {
            key_col: Some(&stage1.key_col),
            date_col: Some(&stage1.date_col),
            calendar_dates: &cal_i32,
            pruned_min_date: pruned_min_i32,
            sorted_by_key_date: true,
            preparsed_dates: Some(&stage1.parsed_dates),
        };
        let res = eval_dsl(expr_str, &stage1.table, &ctx)?;
        let col = if res.kind == DslValueKind::Bool {
            res.data.cast_to(ColumnKind::F64)
        } else {
            res.data
        };
        stage1.table.set_column(col_name.clone(), col)?;
        if col_name == "adj_factor" {
            post_touched_adj = true;
        }
    }

    if post_touched_adj && stage1.table.has_column("adj_factor") {
        sanitize_adj_factor(&mut stage1.table, &stage1.key_col, spec.sanitize_adj_factor)?;
    }

    // Collect sorted available ISO dates & unique symbols
    let mut uniq_days: Vec<i32> = stage1
        .parsed_dates
        .0
        .iter()
        .zip(stage1.parsed_dates.1.iter())
        .filter_map(|(&d, &m)| (m != 0).then_some(d))
        .collect();
    uniq_days.sort_unstable();
    uniq_days.dedup();
    let avail_dates: Vec<String> = uniq_days
        .into_iter()
        .filter_map(epoch_days_to_iso)
        .collect();

    let key_arr = stage1
        .table
        .column(&stage1.key_col)
        .ok_or_else(|| DataError::Contract {
            detail: format!("missing key column {:?} during finalize", stage1.key_col),
        })?
        .to_str_array();
    let mut sym_set: HashSet<&str> = HashSet::new();
    for i in 0..key_arr.len() {
        if !key_arr.is_null(i) {
            sym_set.insert(key_arr.value(i));
        }
    }
    let mut avail_symbols: Vec<String> = sym_set.into_iter().map(str::to_string).collect();
    avail_symbols.sort();

    // Canonicalize date_col to Date32 for zero-HashMap Rust scanning
    stage1.table.set_column(
        stage1.date_col.clone(),
        ColumnData::date32_nullable(stage1.parsed_dates.0, stage1.parsed_dates.1),
    )?;

    Ok(AssembledDataSpec {
        table: stage1.table,
        avail_dates,
        avail_symbols,
        calendar_dates: stage1.calendar_dates,
    })
}

/// Convenience end-to-end Stage-1 assembly when no `ForeignAsset` projection is required.
pub fn assemble_no_foreign(
    spec: &DataSpec,
    cutoff: Option<NaiveDate>,
    warmup_start: Option<NaiveDate>,
) -> Result<AssembledDataSpec, DataError> {
    let stage1 = assemble_stage1_primary(spec, cutoff, warmup_start)?;
    apply_post_derived_and_finalize(stage1, spec)
}

// ---------------------------------------------------------------------------
// Content-Addressed Atomic Disk Cache Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheMetadata {
    pub dates: Vec<String>,
    pub symbols: Vec<String>,
    pub calendar_path: Option<String>,
}

/// Check `cache_dir` for an existing materialized `view_{cache_key}.parquet` + `.meta.json`.
pub fn read_cached_view(
    cache_dir: &Path,
    cache_key: &str,
) -> Result<Option<(PathBuf, CacheMetadata)>, DataError> {
    let root = normalize_path(cache_dir);
    let cache_pq = root.join(format!("view_{cache_key}.parquet"));
    let cache_meta = root.join(format!("view_{cache_key}.meta.json"));
    if !cache_pq.is_file() || !cache_meta.is_file() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(&cache_meta).map_err(|e| DataError::Storage {
        stage: "dataspec.cache".into(),
        reason: format!(
            "failed to read cache metadata {}: {e}",
            cache_meta.display()
        ),
    })?;
    let meta: CacheMetadata = serde_json::from_str(&raw).map_err(|e| DataError::Storage {
        stage: "dataspec.cache".into(),
        reason: format!(
            "failed to parse cache metadata {}: {e}",
            cache_meta.display()
        ),
    })?;
    Ok(Some((cache_pq, meta)))
}

static TEMP_NONCE: AtomicU64 = AtomicU64::new(0);

struct TempFileCleanup<'a> {
    path: &'a Path,
    armed: bool,
}

impl<'a> TempFileCleanup<'a> {
    fn arm(path: &'a Path) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileCleanup<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(self.path);
        }
    }
}

/// Atomically write assembled table + optional calendar + metadata JSON into `cache_dir`.
pub fn write_cached_view_atomic(
    cache_dir: &Path,
    cache_key: &str,
    assembled: &AssembledDataSpec,
    write_calendar: bool,
) -> Result<(PathBuf, Option<PathBuf>), DataError> {
    let root = normalize_path(cache_dir);
    std::fs::create_dir_all(&root).map_err(|e| DataError::Storage {
        stage: "dataspec.cache".into(),
        reason: format!("failed to create cache dir {}: {e}", root.display()),
    })?;
    let pid = std::process::id();
    let nonce = TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let cache_pq = root.join(format!("view_{cache_key}.parquet"));
    let tmp_pq = root.join(format!("view_{cache_key}.tmp.{pid}.{nonce}.parquet"));
    let mut tmp_pq_guard = TempFileCleanup::arm(&tmp_pq);
    write_table_parquet(&assembled.table, &tmp_pq, true)?;
    std::fs::rename(&tmp_pq, &cache_pq).map_err(|e| DataError::Storage {
        stage: "dataspec.cache".into(),
        reason: format!(
            "atomic rename {} -> {} failed: {e}",
            tmp_pq.display(),
            cache_pq.display()
        ),
    })?;
    tmp_pq_guard.disarm();

    let mut cal_out_path: Option<PathBuf> = None;
    if write_calendar && !assembled.calendar_dates.is_empty() {
        let cal_pq = root.join(format!("view_{cache_key}.cal.parquet"));
        let tmp_cal = root.join(format!("view_{cache_key}.cal.tmp.{pid}.{nonce}.parquet"));
        let mut b = StringBuilder::with_capacity(
            assembled.calendar_dates.len(),
            assembled.calendar_dates.len() * 8,
        );
        for &d in &assembled.calendar_dates {
            b.append_value(naive_date_to_ymd_str(d));
        }
        let cal_tbl = DataTable::try_new(vec![("trade_date".into(), ColumnData::Str(b.finish()))])?;
        let mut tmp_cal_guard = TempFileCleanup::arm(&tmp_cal);
        write_table_parquet(&cal_tbl, &tmp_cal, false)?;
        std::fs::rename(&tmp_cal, &cal_pq).map_err(|e| DataError::Storage {
            stage: "dataspec.cache".into(),
            reason: format!(
                "atomic rename {} -> {} failed: {e}",
                tmp_cal.display(),
                cal_pq.display()
            ),
        })?;
        tmp_cal_guard.disarm();
        cal_out_path = Some(cal_pq);
    }

    let meta = CacheMetadata {
        dates: assembled.avail_dates.clone(),
        symbols: assembled.avail_symbols.clone(),
        calendar_path: cal_out_path.as_deref().map(path_to_posix),
    };
    let cache_meta = root.join(format!("view_{cache_key}.meta.json"));
    let tmp_meta = root.join(format!("view_{cache_key}.tmp.{pid}.{nonce}.json"));
    let meta_json = serde_json::to_string(&meta).map_err(|e| DataError::Internal {
        reason: format!("failed to serialize cache metadata: {e}"),
    })?;
    let mut tmp_meta_guard = TempFileCleanup::arm(&tmp_meta);
    std::fs::write(&tmp_meta, meta_json).map_err(|e| DataError::Storage {
        stage: "dataspec.cache".into(),
        reason: format!(
            "failed to write temp cache metadata {}: {e}",
            tmp_meta.display()
        ),
    })?;
    std::fs::rename(&tmp_meta, &cache_meta).map_err(|e| DataError::Storage {
        stage: "dataspec.cache".into(),
        reason: format!(
            "atomic rename {} -> {} failed: {e}",
            tmp_meta.display(),
            cache_meta.display()
        ),
    })?;
    tmp_meta_guard.disarm();

    Ok((cache_pq, cal_out_path))
}

/// Load a cached Parquet table back into a `DataTable`.
pub fn load_cached_table(path: &Path) -> Result<DataTable, DataError> {
    read_table_parquet(path)
}
