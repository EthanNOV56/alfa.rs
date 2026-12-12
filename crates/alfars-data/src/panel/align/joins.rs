//! Pure-Rust execution kernels for all 7 Stage-1 PIT joins (L1).
//!
//! Zero Polars, zero PyO3, zero `unsafe`. Reuses `crate::pit_joins` Rayon-parallel dense 2D
//! scatter-gather fast paths (`pit_table_join_parquet`, `pit_interval_join_dense`,
//! `pit_event_count_join_dense`) and implements complete pure-Rust general paths for all 7 joins
//! (`TableJoin`, `StaticJoin`, `AsofJoin`, `EventTriggerJoin`, `EventCountJoin`, `IntervalJoin`,
//! `DateAsofJoin`) including in-memory `RecordBatch`, non-numeric columns, filters, and custom keys.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};

use ahash::{AHashMap, AHashSet};
use arrow::array::{Array, StringBuilder};
use chrono::{Duration, NaiveDate};
use rayon::prelude::*;

use crate::DataError;

use super::joins_dense::{DenseJoinIndex, is_dense_join_candidate, run_dense_join_worker};
use super::joins_deriv::{exec_futures_roll_join, exec_option_surface_join};
use super::joins_ext::{exec_event_state_join, exec_fundamental_asof_join};
use super::joins_intraday::exec_intraday_rollup_join;
use crate::panel::dataspec::dsl::{DslEvalContext, eval_dsl_bool_mask};
use crate::panel::dataspec::spec::{
    AsofJoin, DateAsofJoin, EventAggJoin, EventAggOp, EventCountJoin, EventTriggerJoin,
    IntervalJoin, JoinSpec, StaticJoin, TableJoin, parse_event_agg_expr,
};
use crate::panel::dataspec::table::{
    ColumnData, ColumnKind, DataTable, epoch_days_to_naive_date, naive_date_to_epoch_days,
};
use crate::storage::io::load_table_raw;

pub(super) fn apply_join_filter(
    table: DataTable,
    filter_expr: Option<&str>,
) -> Result<DataTable, DataError> {
    let Some(expr) = filter_expr else {
        return Ok(table);
    };
    if expr.trim().is_empty() || table.is_empty() {
        return Ok(table);
    }
    let ctx = DslEvalContext::default();
    let mask = eval_dsl_bool_mask(expr, &table, &ctx)?;
    Ok(table.filter_mask(&mask))
}

/// Resolve physical value columns and their output aliases from a join source table.
/// Returns `Vec<(physical_col_name, output_col_name)>`.
pub(super) fn resolve_value_col_mapping(
    src: &DataTable,
    keep_keys: &[&str],
    fields: Option<&[String]>,
    aliases: &BTreeMap<String, String>,
) -> Result<Vec<(String, String)>, DataError> {
    if let Some(phys) = fields {
        let missing: Vec<&String> = phys.iter().filter(|c| !src.has_column(c)).collect();
        if !missing.is_empty() {
            return Err(DataError::Contract {
                detail: format!(
                    "join requested missing field(s) {missing:?} (available: {:?})",
                    src.column_names()
                ),
            });
        }
        let mut out = Vec::with_capacity(phys.len());
        let mut seen = HashSet::new();
        for p in phys {
            if seen.insert(p.as_str()) {
                let target = aliases.get(p).cloned().unwrap_or_else(|| p.clone());
                out.push((p.clone(), target));
            }
        }
        Ok(out)
    } else {
        let mut out = Vec::new();
        for (name, _) in src.columns() {
            if keep_keys.contains(&name.as_str()) {
                continue;
            }
            let target = aliases.get(name).cloned().unwrap_or_else(|| name.clone());
            out.push((name.clone(), target));
        }
        Ok(out)
    }
}

/// Parsed `Date32` epoch-day buffer `(days, valid)`.
pub type ParsedDates = (Vec<i32>, Vec<u8>);

type DenseWorkerOutput = Option<Vec<(String, ColumnData)>>;

/// Execute all declarative PIT joins onto `table` in order.
/// Returns the updated `table` and the cached parsed `(days, valid)` of `date_col`.
pub fn execute_joins(
    table: DataTable,
    joins: &[JoinSpec],
    key_col: &str,
    date_col: &str,
    cutoff: Option<NaiveDate>,
    calendar_dates: &[NaiveDate],
) -> Result<(DataTable, ParsedDates), DataError> {
    execute_joins_with_full_calendar(
        table,
        joins,
        key_col,
        date_col,
        cutoff,
        calendar_dates,
        calendar_dates,
    )
}

/// Execute all declarative PIT joins with separate causal `calendar_dates` (`<= cutoff`) and
/// full static exchange schedule `full_calendar_dates` (used only for `CnFutures` night-session
/// next-trading-day rollover).
pub(in crate::panel) fn execute_joins_with_full_calendar(
    mut table: DataTable,
    joins: &[JoinSpec],
    key_col: &str,
    date_col: &str,
    cutoff: Option<NaiveDate>,
    calendar_dates: &[NaiveDate],
    full_calendar_dates: &[NaiveDate],
) -> Result<(DataTable, ParsedDates), DataError> {
    let primary_dates = table
        .column(date_col)
        .ok_or_else(|| DataError::Contract {
            detail: format!("primary date column {date_col:?} not found"),
        })?
        .to_date32();

    if table.is_empty() || joins.is_empty() {
        return Ok((table, primary_dates));
    }

    let primary_min_dt = primary_dates
        .0
        .iter()
        .zip(primary_dates.1.iter())
        .filter_map(|(&d, &m)| (m != 0).then_some(d))
        .min()
        .and_then(epoch_days_to_naive_date);

    let mut cal_i32: Vec<i32> = calendar_dates
        .iter()
        .map(|&d| naive_date_to_epoch_days(d))
        .collect();
    cal_i32.sort_unstable();
    cal_i32.dedup();

    let mut full_cal_i32: Vec<i32> = full_calendar_dates
        .iter()
        .map(|&d| naive_date_to_epoch_days(d))
        .collect();
    full_cal_i32.sort_unstable();
    full_cal_i32.dedup();

    let init_cols: HashSet<String> = table.column_names().into_iter().collect();
    let dense_idx = if joins
        .iter()
        .any(|j| is_dense_join_candidate(j, key_col, date_col, &init_cols))
    {
        DenseJoinIndex::try_build(&table, key_col, date_col, &primary_dates, primary_min_dt)
    } else {
        None
    };

    let mut idx = 0usize;
    let n_joins = joins.len();
    while idx < n_joins {
        let cur_cols: HashSet<String> = table.column_names().into_iter().collect();
        if let Some(d_idx) = dense_idx.as_ref()
            && is_dense_join_candidate(&joins[idx], key_col, date_col, &cur_cols)
        {
            let mut end = idx;
            while end < n_joins
                && is_dense_join_candidate(&joins[end], key_col, date_col, &cur_cols)
            {
                end += 1;
            }
            let batch = &joins[idx..end];
            let results: Result<Vec<DenseWorkerOutput>, DataError> = if batch.len() >= 2 {
                batch
                    .par_iter()
                    .map(|j| run_dense_join_worker(j, d_idx, cutoff, &cal_i32))
                    .collect()
            } else {
                Ok(vec![run_dense_join_worker(
                    &batch[0], d_idx, cutoff, &cal_i32,
                )?])
            };
            let results = results?;
            for (j_spec, res_opt) in batch.iter().zip(results) {
                match res_opt {
                    Some(cols) => {
                        for (nm, col) in cols {
                            table.set_column(nm, col)?;
                        }
                    }
                    None => {
                        let ctx = SingleJoinCtx {
                            key_col,
                            date_col,
                            primary_dates: &primary_dates,
                            primary_min_dt,
                            cutoff,
                            cal_i32: &cal_i32,
                            full_cal_i32: &full_cal_i32,
                        };
                        exec_single_join(&mut table, j_spec, &ctx)?;
                    }
                }
            }
            idx = end;
            continue;
        }

        let ctx = SingleJoinCtx {
            key_col,
            date_col,
            primary_dates: &primary_dates,
            primary_min_dt,
            cutoff,
            cal_i32: &cal_i32,
            full_cal_i32: &full_cal_i32,
        };
        exec_single_join(&mut table, &joins[idx], &ctx)?;
        idx += 1;
    }

    Ok((table, primary_dates))
}

struct SingleJoinCtx<'a> {
    key_col: &'a str,
    date_col: &'a str,
    primary_dates: &'a (Vec<i32>, Vec<u8>),
    primary_min_dt: Option<NaiveDate>,
    cutoff: Option<NaiveDate>,
    cal_i32: &'a [i32],
    full_cal_i32: &'a [i32],
}

fn exec_single_join(
    table: &mut DataTable,
    join: &JoinSpec,
    ctx: &SingleJoinCtx<'_>,
) -> Result<(), DataError> {
    match join {
        JoinSpec::Static(j) => exec_static_join(table, j, ctx.key_col),
        JoinSpec::Table(j) => exec_table_join(
            table,
            j,
            ctx.key_col,
            ctx.date_col,
            ctx.primary_dates,
            ctx.primary_min_dt,
            ctx.cutoff,
        ),
        JoinSpec::Asof(j) => exec_asof_join(
            table,
            j,
            ctx.key_col,
            ctx.primary_dates,
            ctx.cutoff,
            ctx.cal_i32,
        ),
        JoinSpec::DateAsof(j) => exec_date_asof_join(table, j, ctx.primary_dates, ctx.cutoff),
        JoinSpec::EventTrigger(j) => {
            exec_event_trigger_join(table, j, ctx.key_col, ctx.primary_dates, ctx.cutoff)
        }
        JoinSpec::EventCount(j) => exec_event_count_join(
            table,
            j,
            ctx.key_col,
            ctx.primary_dates,
            ctx.primary_min_dt,
            ctx.cutoff,
            ctx.cal_i32,
        ),
        JoinSpec::Interval(j) => {
            exec_interval_join(table, j, ctx.key_col, ctx.primary_dates, ctx.cutoff)
        }
        JoinSpec::EventAgg(j) => exec_event_agg_join(
            table,
            j,
            ctx.key_col,
            ctx.primary_dates,
            ctx.primary_min_dt,
            ctx.cutoff,
        ),
        JoinSpec::FundamentalAsof(j) => exec_fundamental_asof_join(
            table,
            j,
            ctx.key_col,
            ctx.primary_dates,
            ctx.cutoff,
            ctx.cal_i32,
        ),
        JoinSpec::EventState(j) => exec_event_state_join(
            table,
            j,
            ctx.key_col,
            ctx.primary_dates,
            ctx.cutoff,
            ctx.cal_i32,
        ),
        JoinSpec::IntradayRollup(j) => exec_intraday_rollup_join(
            table,
            j,
            ctx.key_col,
            ctx.primary_dates,
            ctx.cutoff,
            ctx.full_cal_i32,
        ),
        JoinSpec::FuturesRoll(j) => {
            exec_futures_roll_join(table, j, ctx.key_col, ctx.primary_dates, ctx.cutoff)
        }
        JoinSpec::OptionSurface(j) => {
            exec_option_surface_join(table, j, ctx.key_col, ctx.primary_dates, ctx.cutoff)
        }
    }
}

// ---------------------------------------------------------------------------
// 1. StaticJoin
// ---------------------------------------------------------------------------

fn exec_static_join(table: &mut DataTable, j: &StaticJoin, key_col: &str) -> Result<(), DataError> {
    let src = load_table_raw(&j.source, None, None, None, None, None)?;
    let src = apply_join_filter(src, j.filter.as_deref())?;
    if src.is_empty() {
        return Ok(());
    }
    let right_key = resolve_sym_col(&src, &j.on);
    let left_key = if table.has_column(&j.on) {
        j.on.as_str()
    } else {
        key_col
    };
    let val_map = resolve_value_col_mapping(&src, &[&right_key], j.fields.as_deref(), &j.aliases)?;
    if val_map.is_empty() {
        return Ok(());
    }

    let rk_arr = src
        .column(&right_key)
        .ok_or_else(|| DataError::Contract {
            detail: format!("StaticJoin right key {right_key:?} not found"),
        })?
        .to_str_array();
    let mut right_idx: AHashMap<String, usize> = AHashMap::with_capacity(src.num_rows());
    for r in 0..src.num_rows() {
        if !rk_arr.is_null(r) {
            right_idx.insert(rk_arr.value(r).to_string(), r);
        }
    }

    let lk_arr = table
        .column(left_key)
        .ok_or_else(|| DataError::Contract {
            detail: format!("StaticJoin left key {left_key:?} not found"),
        })?
        .to_str_array();
    let matches: Vec<Option<usize>> = (0..table.num_rows())
        .map(|i| {
            if lk_arr.is_null(i) {
                None
            } else {
                right_idx.get(lk_arr.value(i)).copied()
            }
        })
        .collect();

    for (phys, out_name) in val_map {
        let col = src
            .column(&phys)
            .ok_or_else(|| DataError::Contract {
                detail: format!("join value column {phys:?} not found"),
            })?
            .take_opt(&matches);
        table.set_column(out_name, col)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. TableJoin
// ---------------------------------------------------------------------------

#[derive(Hash, PartialEq, Eq)]
enum KeyAtom {
    Date(i32),
    Str(String),
}

fn exec_table_join(
    table: &mut DataTable,
    j: &TableJoin,
    key_col: &str,
    date_col: &str,
    primary_dates: &(Vec<i32>, Vec<u8>),
    primary_min_dt: Option<NaiveDate>,
    cutoff: Option<NaiveDate>,
) -> Result<(), DataError> {
    let j_date_col =
        j.on.iter()
            .find(|k| k.as_str() == date_col || k.as_str() == "trade_date" || k.as_str() == "date")
            .map(String::as_str);
    let has_date_key = j_date_col.is_some();

    let select_cols: Option<Vec<String>> = if j.fields.is_some() && j.filter.is_none() {
        let mut cols: Vec<String> = j.on.clone();
        if let Some(fs) = &j.fields {
            cols.extend(fs.iter().cloned());
        }
        dedup_preserve(&mut cols);
        Some(cols)
    } else {
        None
    };

    let src = load_table_raw(
        &j.source,
        if has_date_key { cutoff } else { None },
        if has_date_key { primary_min_dt } else { None },
        j_date_col,
        None,
        select_cols.as_deref(),
    )?;
    let src = apply_join_filter(src, j.filter.as_deref())?;
    if src.is_empty() {
        return Ok(());
    }

    let mut left_keys: Vec<String> = Vec::with_capacity(j.on.len());
    let mut right_keys: Vec<String> = Vec::with_capacity(j.on.len());
    for k in &j.on {
        let lk = if table.has_column(k) {
            k.clone()
        } else if k == "ts_code" || k == "symbol" {
            key_col.to_string()
        } else {
            date_col.to_string()
        };
        let rk = if src.has_column(k) {
            k.clone()
        } else if k == "ts_code" || k == "symbol" {
            resolve_sym_col(&src, k)
        } else {
            ["trade_date", "date"]
                .into_iter()
                .find(|&c| src.has_column(c))
                .map_or_else(|| k.clone(), str::to_string)
        };
        left_keys.push(lk);
        right_keys.push(rk);
    }

    let rk_refs: Vec<&str> = right_keys.iter().map(String::as_str).collect();
    let val_map = resolve_value_col_mapping(&src, &rk_refs, j.fields.as_deref(), &j.aliases)?;
    if val_map.is_empty() {
        return Ok(());
    }

    // Normalize each join key pair either as Date32 or String
    enum NormKeyCol {
        Date(Vec<i32>, Vec<u8>),
        Str(arrow::array::StringArray),
    }

    let mut left_norm: Vec<NormKeyCol> = Vec::with_capacity(left_keys.len());
    let mut right_norm: Vec<NormKeyCol> = Vec::with_capacity(right_keys.len());
    for (lk, rk) in left_keys.iter().zip(right_keys.iter()) {
        let l_col = table.column(lk).ok_or_else(|| DataError::Contract {
            detail: format!("TableJoin left key {lk:?} not found"),
        })?;
        let r_col = src.column(rk).ok_or_else(|| DataError::Contract {
            detail: format!("TableJoin right key {rk:?} not found"),
        })?;
        let is_dt = lk == date_col
            || rk == "trade_date"
            || rk == "date"
            || l_col.kind() == ColumnKind::Date32
            || r_col.kind() == ColumnKind::Date32;
        if is_dt {
            if lk == date_col {
                left_norm.push(NormKeyCol::Date(
                    primary_dates.0.clone(),
                    primary_dates.1.clone(),
                ));
            } else {
                let (d, m) = l_col.to_date32();
                left_norm.push(NormKeyCol::Date(d, m));
            }
            let (d, m) = r_col.to_date32();
            right_norm.push(NormKeyCol::Date(d, m));
        } else {
            left_norm.push(NormKeyCol::Str(l_col.to_str_array()));
            right_norm.push(NormKeyCol::Str(r_col.to_str_array()));
        }
    }

    let k_len = left_norm.len();
    let mut right_map: AHashMap<Vec<KeyAtom>, usize> = AHashMap::with_capacity(src.num_rows());
    for r in 0..src.num_rows() {
        let mut tuple = Vec::with_capacity(k_len);
        let mut ok = true;
        for nk in &right_norm {
            match nk {
                NormKeyCol::Date(d, m) => {
                    if m[r] == 0 {
                        ok = false;
                        break;
                    }
                    tuple.push(KeyAtom::Date(d[r]));
                }
                NormKeyCol::Str(arr) => {
                    if arr.is_null(r) {
                        ok = false;
                        break;
                    }
                    tuple.push(KeyAtom::Str(arr.value(r).to_string()));
                }
            }
        }
        if ok {
            // Overwrite on duplicate -> keep="last" in deterministic file/row order
            right_map.insert(tuple, r);
        }
    }

    let n = table.num_rows();
    let mut matches: Vec<Option<usize>> = Vec::with_capacity(n);
    let mut probe = Vec::with_capacity(k_len);
    for i in 0..n {
        probe.clear();
        let mut ok = true;
        for nk in &left_norm {
            match nk {
                NormKeyCol::Date(d, m) => {
                    if m[i] == 0 {
                        ok = false;
                        break;
                    }
                    probe.push(KeyAtom::Date(d[i]));
                }
                NormKeyCol::Str(arr) => {
                    if arr.is_null(i) {
                        ok = false;
                        break;
                    }
                    probe.push(KeyAtom::Str(arr.value(i).to_string()));
                }
            }
        }
        if ok {
            matches.push(right_map.get(&probe).copied());
        } else {
            matches.push(None);
        }
    }

    for (phys, out_name) in val_map {
        let col = src
            .column(&phys)
            .ok_or_else(|| DataError::Contract {
                detail: format!("join value column {phys:?} not found"),
            })?
            .take_opt(&matches);
        table.set_column(out_name, col)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 3. AsofJoin
// ---------------------------------------------------------------------------

fn exec_asof_join(
    table: &mut DataTable,
    j: &AsofJoin,
    key_col: &str,
    primary_dates: &(Vec<i32>, Vec<u8>),
    cutoff: Option<NaiveDate>,
    cal_i32: &[i32],
) -> Result<(), DataError> {
    if j.date_offset_days < 0 {
        return Err(DataError::Contract {
            detail: format!(
                "AsofJoin.date_offset_days must be >= 0 (got {})",
                j.date_offset_days
            ),
        });
    }
    let left_by =
        resolve_join_left_key(table, j.left_on.as_deref(), &j.by, key_col, "AsofJoin")?.to_string();
    let (_, right_by) = j.effective_keys(key_col);

    let src = load_table_raw(
        &j.source,
        cutoff,
        None,
        Some(j.event_date.as_str()),
        None,
        None,
    )?;
    let src = apply_join_filter(src, j.filter.as_deref())?;
    if src.is_empty() {
        if let Some(phys) = &j.fields {
            for p in phys {
                let out_name = j.aliases.get(p).cloned().unwrap_or_else(|| p.clone());
                if !table.has_column(&out_name) {
                    table.set_column(
                        out_name,
                        ColumnData::full_null(ColumnKind::F64, table.num_rows()),
                    )?;
                }
            }
        }
        return Ok(());
    }

    let order_cols: Vec<&ColumnData> = j
        .order_by
        .iter()
        .map(|c| {
            src.column(c).ok_or_else(|| DataError::Contract {
                detail: format!(
                    "AsofJoin order_by column {c:?} not found (available: {:?})",
                    src.column_names()
                ),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut keep_keys = vec![right_by, j.event_date.as_str()];
    if let Some(vc) = j.vintage_date.as_deref() {
        keep_keys.push(vc);
    }
    let val_map = resolve_value_col_mapping(&src, &keep_keys, j.fields.as_deref(), &j.aliases)?;
    if val_map.is_empty() {
        return Ok(());
    }

    let by_arr = src
        .column(right_by)
        .ok_or_else(|| DataError::Contract {
            detail: format!("AsofJoin right key column {right_by:?} not found"),
        })?
        .to_str_array();
    let (ev_days, ev_valid) = src
        .column(&j.event_date)
        .ok_or_else(|| DataError::Contract {
            detail: format!("AsofJoin event_date column {:?} not found", j.event_date),
        })?
        .to_date32();
    let vintage_opt = match j.vintage_date.as_deref() {
        Some(vc) => Some(
            src.column(vc)
                .ok_or_else(|| DataError::Contract {
                    detail: format!(
                        "AsofJoin vintage_date column {vc:?} not found (available: {:?})",
                        src.column_names()
                    ),
                })?
                .to_date32(),
        ),
        None => None,
    };
    let cutoff_day = cutoff.map(naive_date_to_epoch_days);
    let offset_i32 = i32::try_from(j.date_offset_days).unwrap_or(i32::MAX);
    let map_next_open = j.map_non_trading_to.as_deref() == Some("next_open") && !cal_i32.is_empty();

    let lby_arr = table
        .column(&left_by)
        .ok_or_else(|| DataError::Contract {
            detail: format!("AsofJoin left key column {left_by:?} not found"),
        })?
        .to_str_array();
    let (p_days, p_valid) = primary_dates;
    let n = table.num_rows();
    let mut matches: Vec<Option<usize>> = vec![None; n];

    if let Some((v_days, v_valid)) = vintage_opt {
        // Group vintage events by symbol: Vec<(v_day, eff_ed, src_row)>
        let mut by_events: AHashMap<String, Vec<(i32, i32, usize)>> = AHashMap::new();
        for r in 0..src.num_rows() {
            if ev_valid[r] == 0 || v_valid[r] == 0 || by_arr.is_null(r) {
                continue;
            }
            let raw_ed = ev_days[r];
            let vd = v_days[r];
            if cutoff_day.is_some_and(|c| raw_ed > c || vd > c) {
                continue;
            }
            let mut ed = raw_ed.saturating_add(offset_i32);
            if map_next_open {
                let pos = cal_i32.partition_point(|&c| c < ed);
                if pos >= cal_i32.len() {
                    continue;
                }
                ed = cal_i32[pos];
            }
            by_events
                .entry(by_arr.value(r).to_string())
                .or_default()
                .push((vd, ed, r));
        }
        for evs in by_events.values_mut() {
            sort_vintage_events_with_order_by(evs, &order_cols);
        }

        let mut p_groups: AHashMap<String, Vec<(i32, usize)>> = AHashMap::new();
        for i in 0..n {
            if p_valid[i] != 0 && !lby_arr.is_null(i) {
                p_groups
                    .entry(lby_arr.value(i).to_string())
                    .or_default()
                    .push((p_days[i], i));
            }
        }
        for rows in p_groups.values_mut() {
            rows.sort_by_key(|&(d, _)| d);
        }

        for (entity, p_rows) in &p_groups {
            let Some(evs) = by_events.get(entity) else {
                continue;
            };
            let mut active: BTreeMap<i32, usize> = BTreeMap::new();
            let mut ptr = 0usize;
            for &(pdt, p_row) in p_rows {
                while ptr < evs.len()
                    && if j.strict_after {
                        evs[ptr].0 < pdt
                    } else {
                        evs[ptr].0 <= pdt
                    }
                {
                    active.insert(evs[ptr].1, evs[ptr].2);
                    ptr += 1;
                }
                let found = if j.strict_after {
                    active.range(..pdt).next_back()
                } else {
                    active.range(..=pdt).next_back()
                };
                if let Some((&ed, &src_r)) = found
                    && !j
                        .freshness_days
                        .is_some_and(|lim| i64::from(pdt - ed) > lim)
                {
                    matches[p_row] = Some(src_r);
                }
            }
        }
    } else {
        // Group events by symbol: Vec<(event_day, src_row)>
        let mut by_events: AHashMap<String, Vec<(i32, usize)>> = AHashMap::new();
        for r in 0..src.num_rows() {
            if ev_valid[r] == 0 || by_arr.is_null(r) {
                continue;
            }
            let raw_ed = ev_days[r];
            if cutoff_day.is_some_and(|c| raw_ed > c) {
                continue;
            }
            let mut ed = raw_ed.saturating_add(offset_i32);
            if map_next_open {
                let pos = cal_i32.partition_point(|&c| c < ed);
                if pos >= cal_i32.len() {
                    continue;
                }
                let md = cal_i32[pos];
                if cutoff_day.is_some_and(|c| md > c) {
                    continue;
                }
                ed = md;
            }
            by_events
                .entry(by_arr.value(r).to_string())
                .or_default()
                .push((ed, r));
        }

        // Stable-sort by (event_day, *order_by, orig_row_idx) and keep last on duplicate event_day
        for evs in by_events.values_mut() {
            sort_events_with_order_by(evs, &order_cols);
            dedup_keep_last_by_day(evs);
        }

        for i in 0..n {
            if p_valid[i] == 0 || lby_arr.is_null(i) {
                continue;
            }
            let Some(evs) = by_events.get(lby_arr.value(i)) else {
                continue;
            };
            let pdt = p_days[i];
            let pos = if j.strict_after {
                evs.partition_point(|&(ed, _)| ed < pdt)
            } else {
                evs.partition_point(|&(ed, _)| ed <= pdt)
            };
            if pos == 0 {
                continue;
            }
            let (ed, src_r) = evs[pos - 1];
            if !j
                .freshness_days
                .is_some_and(|lim| i64::from(pdt - ed) > lim)
            {
                matches[i] = Some(src_r);
            }
        }
    }

    for (phys, out_name) in val_map {
        let col = src
            .column(&phys)
            .ok_or_else(|| DataError::Contract {
                detail: format!("join value column {phys:?} not found"),
            })?
            .take_opt(&matches);
        table.set_column(out_name, col)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 4. DateAsofJoin
// ---------------------------------------------------------------------------

fn exec_date_asof_join(
    table: &mut DataTable,
    j: &DateAsofJoin,
    primary_dates: &(Vec<i32>, Vec<u8>),
    cutoff: Option<NaiveDate>,
) -> Result<(), DataError> {
    if j.date_offset_days < 0 {
        return Err(DataError::Contract {
            detail: format!(
                "DateAsofJoin.date_offset_days must be >= 0 (got {})",
                j.date_offset_days
            ),
        });
    }
    let src = load_table_raw(
        &j.source,
        cutoff,
        None,
        Some(j.event_date.as_str()),
        None,
        None,
    )?;
    let src = apply_join_filter(src, j.filter.as_deref())?;
    if src.is_empty() {
        if let Some(phys) = &j.fields {
            for p in phys {
                let out_name = j.aliases.get(p).cloned().unwrap_or_else(|| p.clone());
                if !table.has_column(&out_name) {
                    table.set_column(
                        out_name,
                        ColumnData::full_null(ColumnKind::F64, table.num_rows()),
                    )?;
                }
            }
        }
        return Ok(());
    }

    let order_cols: Vec<&ColumnData> = j
        .order_by
        .iter()
        .map(|c| {
            src.column(c).ok_or_else(|| DataError::Contract {
                detail: format!(
                    "DateAsofJoin order_by column {c:?} not found (available: {:?})",
                    src.column_names()
                ),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut keep_keys = vec![j.event_date.as_str()];
    if let Some(vc) = j.vintage_date.as_deref() {
        keep_keys.push(vc);
    }
    let val_map = resolve_value_col_mapping(&src, &keep_keys, j.fields.as_deref(), &j.aliases)?;
    if val_map.is_empty() {
        return Ok(());
    }

    let (ev_days, ev_valid) = src
        .column(&j.event_date)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "DateAsofJoin event_date column {:?} not found",
                j.event_date
            ),
        })?
        .to_date32();
    let vintage_opt = match j.vintage_date.as_deref() {
        Some(vc) => Some(
            src.column(vc)
                .ok_or_else(|| DataError::Contract {
                    detail: format!(
                        "DateAsofJoin vintage_date column {vc:?} not found (available: {:?})",
                        src.column_names()
                    ),
                })?
                .to_date32(),
        ),
        None => None,
    };
    let cutoff_day = cutoff.map(naive_date_to_epoch_days);
    let offset_i32 = i32::try_from(j.date_offset_days).unwrap_or(i32::MAX);

    let (p_days, p_valid) = primary_dates;
    let n = table.num_rows();
    let mut matches: Vec<Option<usize>> = vec![None; n];

    if let Some((v_days, v_valid)) = vintage_opt {
        let mut evs: Vec<(i32, i32, usize)> = Vec::with_capacity(src.num_rows());
        for r in 0..src.num_rows() {
            if ev_valid[r] == 0 || v_valid[r] == 0 {
                continue;
            }
            let raw_ed = ev_days[r];
            let vd = v_days[r];
            if cutoff_day.is_some_and(|c| raw_ed > c || vd > c) {
                continue;
            }
            evs.push((vd, raw_ed.saturating_add(offset_i32), r));
        }
        sort_vintage_events_with_order_by(&mut evs, &order_cols);

        let mut p_rows: Vec<(i32, usize)> = (0..n)
            .filter_map(|i| (p_valid[i] != 0).then_some((p_days[i], i)))
            .collect();
        p_rows.sort_by_key(|&(d, _)| d);

        let mut active: BTreeMap<i32, usize> = BTreeMap::new();
        let mut ptr = 0usize;
        for (pdt, p_row) in p_rows {
            while ptr < evs.len()
                && if j.strict_after {
                    evs[ptr].0 < pdt
                } else {
                    evs[ptr].0 <= pdt
                }
            {
                active.insert(evs[ptr].1, evs[ptr].2);
                ptr += 1;
            }
            let found = if j.strict_after {
                active.range(..pdt).next_back()
            } else {
                active.range(..=pdt).next_back()
            };
            if let Some((&ed, &src_r)) = found
                && !j
                    .freshness_days
                    .is_some_and(|lim| i64::from(pdt - ed) > lim)
            {
                matches[p_row] = Some(src_r);
            }
        }
    } else {
        let mut evs: Vec<(i32, usize)> = Vec::with_capacity(src.num_rows());
        for r in 0..src.num_rows() {
            if ev_valid[r] != 0 && cutoff_day.is_none_or(|c| ev_days[r] <= c) {
                evs.push((ev_days[r].saturating_add(offset_i32), r));
            }
        }
        sort_events_with_order_by(&mut evs, &order_cols);
        dedup_keep_last_by_day(&mut evs);

        for i in 0..n {
            if p_valid[i] == 0 {
                continue;
            }
            let pdt = p_days[i];
            let pos = if j.strict_after {
                evs.partition_point(|&(ed, _)| ed < pdt)
            } else {
                evs.partition_point(|&(ed, _)| ed <= pdt)
            };
            if pos == 0 {
                continue;
            }
            let (ed, src_r) = evs[pos - 1];
            if !j
                .freshness_days
                .is_some_and(|lim| i64::from(pdt - ed) > lim)
            {
                matches[i] = Some(src_r);
            }
        }
    }

    for (phys, out_name) in val_map {
        let col = src
            .column(&phys)
            .ok_or_else(|| DataError::Contract {
                detail: format!("join value column {phys:?} not found"),
            })?
            .take_opt(&matches);
        table.set_column(out_name, col)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 5. EventTriggerJoin
// ---------------------------------------------------------------------------

fn exec_event_trigger_join(
    table: &mut DataTable,
    j: &EventTriggerJoin,
    key_col: &str,
    primary_dates: &(Vec<i32>, Vec<u8>),
    cutoff: Option<NaiveDate>,
) -> Result<(), DataError> {
    if j.mode != "ever_triggered" {
        return Err(DataError::Contract {
            detail: format!(
                "unsupported EventTriggerJoin mode {:?} (expected 'ever_triggered')",
                j.mode
            ),
        });
    }
    let left_by = resolve_join_left_key(
        table,
        j.left_on.as_deref(),
        &j.by,
        key_col,
        "EventTriggerJoin",
    )?
    .to_string();
    let (_, right_by) = j.effective_keys(key_col);

    let src = load_table_raw(
        &j.source,
        cutoff,
        None,
        Some(j.event_date.as_str()),
        None,
        None,
    )?;
    let src = apply_join_filter(src, j.filter.as_deref())?;
    let src = apply_join_filter(src, j.predicate.as_deref())?;
    let n = table.num_rows();
    if src.is_empty() {
        table.set_column(j.alias.clone(), ColumnData::f64_non_null(vec![0.0; n]))?;
        return Ok(());
    }

    let by_arr = src
        .column(right_by)
        .ok_or_else(|| DataError::Contract {
            detail: format!("EventTriggerJoin right key column {right_by:?} not found"),
        })?
        .to_str_array();
    let (ev_days, ev_valid) = src
        .column(&j.event_date)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "EventTriggerJoin event_date column {:?} not found",
                j.event_date
            ),
        })?
        .to_date32();
    let cutoff_day = cutoff.map(naive_date_to_epoch_days);

    let mut first_ev: AHashMap<String, i32> = AHashMap::new();
    for r in 0..src.num_rows() {
        if ev_valid[r] == 0 || by_arr.is_null(r) {
            continue;
        }
        let ed = ev_days[r];
        if cutoff_day.is_some_and(|c| ed > c) {
            continue;
        }
        first_ev
            .entry(by_arr.value(r).to_string())
            .and_modify(|cur| {
                if ed < *cur {
                    *cur = ed;
                }
            })
            .or_insert(ed);
    }

    let lby_arr = table
        .column(&left_by)
        .ok_or_else(|| DataError::Contract {
            detail: format!("EventTriggerJoin left key column {left_by:?} not found"),
        })?
        .to_str_array();
    let (p_days, p_valid) = primary_dates;
    let out: Vec<f64> = (0..n)
        .map(|i| {
            if p_valid[i] != 0
                && !lby_arr.is_null(i)
                && let Some(&fd) = first_ev.get(lby_arr.value(i))
                && p_days[i] >= fd
            {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    table.set_column(j.alias.clone(), ColumnData::f64_non_null(out))
}

// ---------------------------------------------------------------------------
// 6. EventCountJoin (General Sparse Path)
// ---------------------------------------------------------------------------

fn exec_event_count_join(
    table: &mut DataTable,
    j: &EventCountJoin,
    key_col: &str,
    primary_dates: &(Vec<i32>, Vec<u8>),
    primary_min_dt: Option<NaiveDate>,
    cutoff: Option<NaiveDate>,
    cal_i32: &[i32],
) -> Result<(), DataError> {
    let left_by = resolve_join_left_key(
        table,
        j.left_on.as_deref(),
        &j.by,
        key_col,
        "EventCountJoin",
    )?
    .to_string();
    let (_, right_by) = j.effective_keys(key_col);

    let n = table.num_rows();
    if j.window_td == 0 {
        table.set_column(j.alias.clone(), ColumnData::f64_non_null(vec![0.0; n]))?;
        return Ok(());
    }
    let ev_min_date =
        primary_min_dt.map(|d| d - Duration::days((j.window_td as f64 * 1.55) as i64 + 45));
    let src = load_table_raw(
        &j.source,
        cutoff,
        ev_min_date,
        Some(j.date_col.as_str()),
        None,
        None,
    )?;
    let src = apply_join_filter(src, j.filter.as_deref())?;
    let src = apply_join_filter(src, j.predicate.as_deref())?;
    if src.is_empty() {
        table.set_column(j.alias.clone(), ColumnData::f64_non_null(vec![0.0; n]))?;
        return Ok(());
    }

    let (p_days, p_valid) = primary_dates;
    let mut primary_u_dts: Vec<i32> = p_days
        .iter()
        .zip(p_valid.iter())
        .filter_map(|(&d, &m)| (m != 0).then_some(d))
        .collect();
    primary_u_dts.sort_unstable();
    primary_u_dts.dedup();
    let all_cal = merge_sorted_unique(cal_i32, &primary_u_dts);
    if all_cal.is_empty() {
        table.set_column(j.alias.clone(), ColumnData::f64_non_null(vec![0.0; n]))?;
        return Ok(());
    }

    let by_arr = src
        .column(right_by)
        .ok_or_else(|| DataError::Contract {
            detail: format!("EventCountJoin right key column {right_by:?} not found"),
        })?
        .to_str_array();
    let (ev_days, ev_valid) = src
        .column(&j.date_col)
        .ok_or_else(|| DataError::Contract {
            detail: format!("EventCountJoin date column {:?} not found", j.date_col),
        })?
        .to_date32();
    let cutoff_day = cutoff.map(naive_date_to_epoch_days);

    let mut sym_events: AHashMap<String, Vec<i64>> = AHashMap::new();
    for r in 0..src.num_rows() {
        if ev_valid[r] == 0 || by_arr.is_null(r) {
            continue;
        }
        let ed = ev_days[r];
        if cutoff_day.is_some_and(|c| ed > c) {
            continue;
        }
        if let Some(pos) = map_event_date_to_cal_pos(&all_cal, ed) {
            sym_events
                .entry(by_arr.value(r).to_string())
                .or_default()
                .push(pos);
        }
    }
    for v in sym_events.values_mut() {
        v.sort_unstable();
    }

    let lby_arr = table
        .column(&left_by)
        .ok_or_else(|| DataError::Contract {
            detail: format!("EventCountJoin left key column {left_by:?} not found"),
        })?
        .to_str_array();
    let w = j.window_td as i64;
    let out: Vec<f64> = (0..n)
        .map(|i| {
            if p_valid[i] == 0 || lby_arr.is_null(i) {
                return 0.0;
            }
            let Some(evs) = sym_events.get(lby_arr.value(i)) else {
                return 0.0;
            };
            let d_pos = all_cal.partition_point(|&c| c < p_days[i]) as i64;
            let hi = evs.partition_point(|&p| p <= d_pos);
            let lo = evs.partition_point(|&p| p <= d_pos - w);
            (hi - lo) as f64
        })
        .collect();
    table.set_column(j.alias.clone(), ColumnData::f64_non_null(out))
}

// ---------------------------------------------------------------------------
// 7. IntervalJoin (General Sparse Path + Optional Payload Fields)
// ---------------------------------------------------------------------------

fn exec_interval_join(
    table: &mut DataTable,
    j: &IntervalJoin,
    key_col: &str,
    primary_dates: &(Vec<i32>, Vec<u8>),
    cutoff: Option<NaiveDate>,
) -> Result<(), DataError> {
    let left_by =
        resolve_join_left_key(table, j.left_on.as_deref(), &j.by, key_col, "IntervalJoin")?
            .to_string();
    let (_, right_by) = j.effective_keys(key_col);

    let n = table.num_rows();
    let src = load_table_raw(
        &j.source,
        cutoff,
        None,
        Some(j.start_date.as_str()),
        None,
        None,
    )?;
    let src = apply_join_filter(src, j.filter.as_deref())?;
    let src = apply_join_filter(src, j.predicate.as_deref())?;

    if src.is_empty() {
        table.set_column(j.alias.clone(), ColumnData::f64_non_null(vec![0.0; n]))?;
        if let Some(phys) = &j.fields {
            for p in phys {
                let out_name = j.aliases.get(p).cloned().unwrap_or_else(|| p.clone());
                if !table.has_column(&out_name) {
                    table.set_column(out_name, ColumnData::full_null(ColumnKind::F64, n))?;
                }
            }
        }
        return Ok(());
    }

    let mut keep_keys = vec![right_by, j.start_date.as_str(), j.end_date.as_str()];
    if let Some(ac) = j.ann_date.as_deref() {
        keep_keys.push(ac);
    }
    let payload_map = if j.fields.is_some() {
        resolve_value_col_mapping(&src, &keep_keys, j.fields.as_deref(), &j.aliases)?
    } else {
        Vec::new()
    };

    let by_arr = src
        .column(right_by)
        .ok_or_else(|| DataError::Contract {
            detail: format!("IntervalJoin right key column {right_by:?} not found"),
        })?
        .to_str_array();
    let (s_days, s_valid) = src
        .column(&j.start_date)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "IntervalJoin start_date column {:?} not found",
                j.start_date
            ),
        })?
        .to_date32();
    let (e_days, e_valid) = match src.column(&j.end_date) {
        Some(c) => c.to_date32(),
        None => (vec![0i32; src.num_rows()], vec![0u8; src.num_rows()]),
    };
    let ann_opt = match j.ann_date.as_deref() {
        Some(ac) => Some(
            src.column(ac)
                .ok_or_else(|| DataError::Contract {
                    detail: format!(
                        "IntervalJoin ann_date column {ac:?} not found (available: {:?})",
                        src.column_names()
                    ),
                })?
                .to_date32(),
        ),
        None => None,
    };
    let cutoff_day = cutoff.map(naive_date_to_epoch_days);
    let open_end =
        naive_date_to_epoch_days(NaiveDate::from_ymd_opt(9999, 12, 31).unwrap_or(NaiveDate::MAX));

    let mut by_ivs: AHashMap<String, Vec<(i32, i32, usize)>> = AHashMap::new();
    for r in 0..src.num_rows() {
        if s_valid[r] == 0 || by_arr.is_null(r) {
            continue;
        }
        let sd = if let Some((ref a_days, ref a_valid)) = ann_opt {
            if a_valid[r] == 0 {
                // Conservative PIT: exclude rows with null ann_date when ann_date is specified
                continue;
            }
            let ad = a_days[r];
            if cutoff_day.is_some_and(|c| ad > c) {
                continue;
            }
            s_days[r].max(ad)
        } else {
            s_days[r]
        };
        if cutoff_day.is_some_and(|c| sd > c) {
            continue;
        }
        // Strict PIT: clamp future end_date > cutoff to open-ended
        let ed = if e_valid[r] != 0 && cutoff_day.is_none_or(|c| e_days[r] <= c) {
            e_days[r]
        } else {
            open_end
        };
        by_ivs
            .entry(by_arr.value(r).to_string())
            .or_default()
            .push((sd, ed, r));
    }

    let lby_arr = table
        .column(&left_by)
        .ok_or_else(|| DataError::Contract {
            detail: format!("IntervalJoin left key column {left_by:?} not found"),
        })?
        .to_str_array();
    let (p_days, p_valid) = primary_dates;

    let mut flags = vec![0.0_f64; n];
    let mut payload_matches: Vec<Option<usize>> = if payload_map.is_empty() {
        Vec::new()
    } else {
        vec![None; n]
    };

    for i in 0..n {
        if p_valid[i] == 0 || lby_arr.is_null(i) {
            continue;
        }
        let Some(ivs) = by_ivs.get(lby_arr.value(i)) else {
            continue;
        };
        let pdt = p_days[i];
        let mut matched_row: Option<usize> = None;
        for &(sd, ed, src_r) in ivs {
            if pdt >= sd && pdt <= ed {
                matched_row = Some(src_r);
                if payload_map.is_empty() {
                    break;
                }
            }
        }
        if let Some(mr) = matched_row {
            flags[i] = 1.0;
            if !payload_matches.is_empty() {
                payload_matches[i] = Some(mr);
            }
        }
    }

    table.set_column(j.alias.clone(), ColumnData::f64_non_null(flags))?;
    for (phys, out_name) in payload_map {
        let col = src
            .column(&phys)
            .ok_or_else(|| DataError::Contract {
                detail: format!("IntervalJoin payload column {phys:?} not found"),
            })?
            .take_opt(&payload_matches);
        table.set_column(out_name, col)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 8. EventAggJoin (PIT Rolling-Window & Cumulative Event-Stream Aggregation)
// ---------------------------------------------------------------------------

#[derive(Hash, PartialEq, Eq)]
enum UniqueAtom<'a> {
    F64(u64),
    I64(i64),
    Bool(u8),
    Date32(i32),
    Str(&'a str),
}

enum AggOutBuf {
    F64 { values: Vec<f64>, valid: Vec<u8> },
    Date32 { values: Vec<i32>, valid: Vec<u8> },
    Str { values: Vec<Option<String>> },
}

impl AggOutBuf {
    fn set_null(&mut self, row: usize) {
        match self {
            Self::F64 { values, valid } => {
                values[row] = f64::NAN;
                valid[row] = 0;
            }
            Self::Date32 { values, valid } => {
                values[row] = 0;
                valid[row] = 0;
            }
            Self::Str { values } => {
                values[row] = None;
            }
        }
    }

    fn copy_cell(&mut self, src_row: usize, dst_row: usize) {
        match self {
            Self::F64 { values, valid } => {
                values[dst_row] = values[src_row];
                valid[dst_row] = valid[src_row];
            }
            Self::Date32 { values, valid } => {
                values[dst_row] = values[src_row];
                valid[dst_row] = valid[src_row];
            }
            Self::Str { values } => {
                values[dst_row] = values[src_row].clone();
            }
        }
    }

    fn into_column_data(self) -> ColumnData {
        match self {
            Self::F64 { values, valid } => ColumnData::f64_nullable(values, valid),
            Self::Date32 { values, valid } => ColumnData::date32_nullable(values, valid),
            Self::Str { values } => {
                let mut b = StringBuilder::with_capacity(values.len(), values.len() * 8);
                for opt in values {
                    match opt {
                        Some(s) => b.append_value(s),
                        None => b.append_null(),
                    }
                }
                ColumnData::Str(b.finish())
            }
        }
    }
}

fn exec_event_agg_join(
    table: &mut DataTable,
    j: &EventAggJoin,
    key_col: &str,
    primary_dates: &(Vec<i32>, Vec<u8>),
    primary_min_dt: Option<NaiveDate>,
    cutoff: Option<NaiveDate>,
) -> Result<(), DataError> {
    if j.aggs.is_empty() {
        return Err(DataError::Contract {
            detail: "EventAggJoin.aggs must be non-empty".into(),
        });
    }
    if j.target_date.is_some() != j.target_window_days.is_some() {
        return Err(DataError::Contract {
            detail: "EventAggJoin.target_date and target_window_days must be set together".into(),
        });
    }
    if let Some((lo, hi)) = j.target_window_days
        && lo > hi
    {
        return Err(DataError::Contract {
            detail: format!("EventAggJoin.target_window_days requires lo <= hi (got ({lo}, {hi}))"),
        });
    }
    let parsed_aggs: Vec<(String, EventAggOp)> = j
        .aggs
        .iter()
        .map(|(out_name, expr)| Ok((out_name.clone(), parse_event_agg_expr(expr)?)))
        .collect::<Result<Vec<_>, DataError>>()?;

    let has_revision = parsed_aggs.iter().any(|(_, op)| op.is_revision());
    if has_revision && j.dedup_by.is_empty() {
        return Err(DataError::Contract {
            detail: "EventAggJoin revision aggregators require non-empty dedup_by".into(),
        });
    }

    let left_by =
        resolve_join_left_key(table, j.left_on.as_deref(), &j.by, key_col, "EventAggJoin")?
            .to_string();
    let (_, right_by) = j.effective_keys(key_col);

    // Do not prune historical events by window_days when revision aggs need preceding
    // observations or when target_date gates rows independently of event_date recency.
    let ev_min_date = if has_revision || j.target_date.is_some() {
        None
    } else {
        j.window_days
            .and_then(|w| primary_min_dt.map(|d| d - Duration::days(i64::from(w) + 30)))
    };
    let src = load_table_raw(
        &j.source,
        cutoff,
        ev_min_date,
        Some(j.event_date.as_str()),
        None,
        None,
    )?;
    let src = apply_join_filter(src, j.filter.as_deref())?;
    let n = table.num_rows();
    if src.is_empty() {
        for (out_name, op) in parsed_aggs {
            let col = match op {
                EventAggOp::Count | EventAggOp::NUnique(_) => {
                    ColumnData::f64_non_null(vec![0.0; n])
                }
                _ => ColumnData::full_null(ColumnKind::F64, n),
            };
            table.set_column(out_name, col)?;
        }
        return Ok(());
    }

    let rby_arr = src
        .column(right_by)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "EventAggJoin right key column {right_by:?} not found (available: {:?})",
                src.column_names()
            ),
        })?
        .to_str_array();
    let (ev_days, ev_valid) = src
        .column(&j.event_date)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "EventAggJoin event_date column {:?} not found (available: {:?})",
                j.event_date,
                src.column_names()
            ),
        })?
        .to_date32();

    let order_cols: Vec<&ColumnData> = j
        .order_by
        .iter()
        .map(|c| {
            src.column(c).ok_or_else(|| DataError::Contract {
                detail: format!(
                    "EventAggJoin order_by column {c:?} not found (available: {:?})",
                    src.column_names()
                ),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let dedup_cols: Vec<arrow::array::StringArray> = j
        .dedup_by
        .iter()
        .map(|c| {
            src.column(c)
                .ok_or_else(|| DataError::Contract {
                    detail: format!(
                        "EventAggJoin dedup_by column {c:?} not found (available: {:?})",
                        src.column_names()
                    ),
                })
                .map(ColumnData::to_str_array)
        })
        .collect::<Result<Vec<_>, _>>()?;

    let target_opt = match j.target_date.as_deref() {
        Some(tc) => Some(
            src.column(tc)
                .ok_or_else(|| DataError::Contract {
                    detail: format!(
                        "EventAggJoin target_date column {tc:?} not found (available: {:?})",
                        src.column_names()
                    ),
                })?
                .to_date32(),
        ),
        None => None,
    };

    // Validate all referenced agg columns exist and pre-convert numeric columns once
    let mut num_cache: AHashMap<String, (Vec<f64>, Vec<u8>)> = AHashMap::new();
    let mut rev_cols: Vec<String> = Vec::new();
    for (_, op) in &parsed_aggs {
        if let Some(col_name) = op.column() {
            let col = src.column(col_name).ok_or_else(|| DataError::Contract {
                detail: format!(
                    "EventAggJoin agg column {col_name:?} not found (available: {:?})",
                    src.column_names()
                ),
            })?;
            let needs_f64 = match op {
                EventAggOp::Sum(_)
                | EventAggOp::SumSq(_)
                | EventAggOp::Mean(_)
                | EventAggOp::Median(_)
                | EventAggOp::Min(_)
                | EventAggOp::Max(_)
                | EventAggOp::RevisionMean(_)
                | EventAggOp::RevisionMedian(_)
                | EventAggOp::RevisionUpRatio(_) => true,
                EventAggOp::First(_) | EventAggOp::Last(_) => {
                    !matches!(col.kind(), ColumnKind::Date32 | ColumnKind::Str)
                }
                EventAggOp::Count | EventAggOp::NUnique(_) => false,
            };
            if needs_f64 && !num_cache.contains_key(col_name) {
                num_cache.insert(col_name.to_string(), col.to_f64_with_valid());
            }
            if op.is_revision() && !rev_cols.iter().any(|c| c == col_name) {
                rev_cols.push(col_name.to_string());
            }
        }
    }

    // Filter event_date <= cutoff, group by right_by, stably sort by (event_date, *order_by, orig_row_idx)
    let cutoff_day = cutoff.map(naive_date_to_epoch_days);
    let mut by_events: AHashMap<String, Vec<(i32, usize)>> = AHashMap::new();
    for r in 0..src.num_rows() {
        if ev_valid[r] == 0 || rby_arr.is_null(r) {
            continue;
        }
        let ed = ev_days[r];
        if cutoff_day.is_some_and(|c| ed > c) {
            continue;
        }
        by_events
            .entry(rby_arr.value(r).to_string())
            .or_default()
            .push((ed, r));
    }
    for evs in by_events.values_mut() {
        sort_events_with_order_by(evs, &order_cols);
    }

    // Group primary rows by left_by and sort each group's dates ascending for two-pointer scan
    let lby_arr = table
        .column(&left_by)
        .ok_or_else(|| DataError::Contract {
            detail: format!("EventAggJoin left key column {left_by:?} not found"),
        })?
        .to_str_array();
    let (p_days, p_valid) = primary_dates;
    let mut primary_groups: AHashMap<String, Vec<(i32, usize)>> = AHashMap::new();
    for i in 0..n {
        if p_valid[i] != 0 && !lby_arr.is_null(i) {
            primary_groups
                .entry(lby_arr.value(i).to_string())
                .or_default()
                .push((p_days[i], i));
        }
    }
    for rows in primary_groups.values_mut() {
        rows.sort_by_key(|&(d, _)| d);
    }

    // Allocate output buffers with empty-window defaults (0.0 for count/n_unique, null for others)
    let mut out_bufs: Vec<AggOutBuf> = parsed_aggs
        .iter()
        .map(|(_, op)| -> Result<AggOutBuf, DataError> {
            Ok(match op {
                EventAggOp::Count | EventAggOp::NUnique(_) => AggOutBuf::F64 {
                    values: vec![0.0; n],
                    valid: vec![1u8; n],
                },
                EventAggOp::First(c) | EventAggOp::Last(c) => {
                    let col = src.column(c).ok_or_else(|| DataError::Contract {
                        detail: format!("EventAggJoin column {c:?} not found"),
                    })?;
                    match col.kind() {
                        ColumnKind::Date32 => AggOutBuf::Date32 {
                            values: vec![0i32; n],
                            valid: vec![0u8; n],
                        },
                        ColumnKind::Str => AggOutBuf::Str {
                            values: vec![None; n],
                        },
                        _ => AggOutBuf::F64 {
                            values: vec![f64::NAN; n],
                            valid: vec![0u8; n],
                        },
                    }
                }
                _ => AggOutBuf::F64 {
                    values: vec![f64::NAN; n],
                    valid: vec![0u8; n],
                },
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let use_dedup = !dedup_cols.is_empty();
    let target_win = j.target_window_days;
    let mut median_scratch: Vec<f64> = Vec::new();
    let mut uniq_scratch: AHashSet<UniqueAtom<'_>> = AHashSet::new();
    let mut win_idx_buf: Vec<usize> = Vec::new();
    let mut active_rows_buf: Vec<(i32, usize)> = Vec::new();

    for (entity, p_rows) in &primary_groups {
        let Some(evs) = by_events.get(entity) else {
            continue;
        };

        // Precompute per-event subkeys and causal previous same-subkey finite values for revisions
        let ev_subkeys: Vec<Option<Vec<&str>>> = if use_dedup {
            evs.iter()
                .map(|&(_, sr)| {
                    let mut parts = Vec::with_capacity(dedup_cols.len());
                    for dc in &dedup_cols {
                        if dc.is_null(sr) {
                            return None;
                        }
                        parts.push(dc.value(sr));
                    }
                    Some(parts)
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut prev_finite_by_col: AHashMap<&str, Vec<Option<f64>>> = AHashMap::new();
        if has_revision {
            for col_name in &rev_cols {
                let (cv, cm) = &num_cache[col_name];
                let mut prev_vals: Vec<Option<f64>> = vec![None; evs.len()];
                let mut last_by_sk: AHashMap<&[&str], f64> = AHashMap::new();
                for (idx, &(_, sr)) in evs.iter().enumerate() {
                    if let Some(sk) = ev_subkeys[idx].as_deref() {
                        if let Some(&pv) = last_by_sk.get(sk) {
                            prev_vals[idx] = Some(pv);
                        }
                        if cm[sr] != 0 && cv[sr].is_finite() {
                            last_by_sk.insert(sk, cv[sr]);
                        }
                    }
                }
                prev_finite_by_col.insert(col_name.as_str(), prev_vals);
            }
        }

        let mut l = 0usize;
        let mut r = 0usize;
        let mut prev_fresh_win: Option<(usize, usize, i32, usize)> = None;
        let mut dedup_latest: AHashMap<&[&str], usize> = AHashMap::new();

        for &(t, p_row) in p_rows {
            while r < evs.len() && evs[r].0 <= t {
                r += 1;
            }
            if let Some(w) = j.window_days {
                let min_ev = i64::from(t) - i64::from(w);
                while l < r && i64::from(evs[l].0) < min_ev {
                    l += 1;
                }
            }
            if l == r {
                // Empty window: count()=0.0, n_unique()=0.0, all other aggs stay null
                continue;
            }

            if let Some((pl, pr, pt, prev_row)) = prev_fresh_win
                && pl == l
                && pr == r
                && (pt == t || (target_opt.is_none() && j.freshness_days.is_none()))
            {
                for buf in &mut out_bufs {
                    buf.copy_cell(prev_row, p_row);
                }
                continue;
            }

            // Build candidate event indices in [l..r], applying optional target_date gate
            win_idx_buf.clear();
            if let (Some((t_days, t_valid)), Some((lo, hi))) = (&target_opt, target_win) {
                let lo_day = i64::from(t) + lo;
                let hi_day = i64::from(t) + hi;
                for (idx, &(_, sr)) in evs.iter().enumerate().take(r).skip(l) {
                    if t_valid[sr] != 0 {
                        let td = i64::from(t_days[sr]);
                        if td >= lo_day && td <= hi_day {
                            win_idx_buf.push(idx);
                        }
                    }
                }
            } else {
                for idx in l..r {
                    win_idx_buf.push(idx);
                }
            }

            if win_idx_buf.is_empty() {
                continue;
            }

            let Some(&last_ev_idx) = win_idx_buf.last() else {
                continue;
            };
            if let Some(f) = j.freshness_days
                && i64::from(t - evs[last_ev_idx].0) > i64::from(f)
            {
                for buf in &mut out_bufs {
                    buf.set_null(p_row);
                }
                continue;
            }

            // Optional per-(key, dedup_by) latest-row deduplication inside the window
            if use_dedup {
                dedup_latest.clear();
                let mut null_sk_indices: Vec<usize> = Vec::new();
                for &idx in &win_idx_buf {
                    if let Some(sk) = ev_subkeys[idx].as_deref() {
                        dedup_latest.insert(sk, idx);
                    } else {
                        null_sk_indices.push(idx);
                    }
                }
                win_idx_buf.clear();
                win_idx_buf.extend(dedup_latest.values().copied());
                win_idx_buf.extend(null_sk_indices);
                win_idx_buf.sort_unstable();
            }

            active_rows_buf.clear();
            for &idx in &win_idx_buf {
                active_rows_buf.push(evs[idx]);
            }
            let window = active_rows_buf.as_slice();

            for (agg_idx, (_, op)) in parsed_aggs.iter().enumerate() {
                match op {
                    EventAggOp::Count => {
                        if let AggOutBuf::F64 { values, valid } = &mut out_bufs[agg_idx] {
                            values[p_row] = window.len() as f64;
                            valid[p_row] = 1;
                        }
                    }
                    EventAggOp::Sum(c) => {
                        let (cv, cm) = &num_cache[c];
                        let mut acc = 0.0_f64;
                        let mut cnt = 0usize;
                        for &(_, sr) in window {
                            if cm[sr] != 0 && cv[sr].is_finite() {
                                acc += cv[sr];
                                cnt += 1;
                            }
                        }
                        if cnt > 0
                            && let AggOutBuf::F64 { values, valid } = &mut out_bufs[agg_idx]
                        {
                            values[p_row] = acc;
                            valid[p_row] = 1;
                        }
                    }
                    EventAggOp::SumSq(c) => {
                        let (cv, cm) = &num_cache[c];
                        let mut acc = 0.0_f64;
                        let mut cnt = 0usize;
                        for &(_, sr) in window {
                            if cm[sr] != 0 && cv[sr].is_finite() {
                                acc += cv[sr] * cv[sr];
                                cnt += 1;
                            }
                        }
                        if cnt > 0
                            && let AggOutBuf::F64 { values, valid } = &mut out_bufs[agg_idx]
                        {
                            values[p_row] = acc;
                            valid[p_row] = 1;
                        }
                    }
                    EventAggOp::Mean(c) => {
                        let (cv, cm) = &num_cache[c];
                        let mut acc = 0.0_f64;
                        let mut cnt = 0usize;
                        for &(_, sr) in window {
                            if cm[sr] != 0 && cv[sr].is_finite() {
                                acc += cv[sr];
                                cnt += 1;
                            }
                        }
                        if cnt > 0
                            && let AggOutBuf::F64 { values, valid } = &mut out_bufs[agg_idx]
                        {
                            values[p_row] = acc / (cnt as f64);
                            valid[p_row] = 1;
                        }
                    }
                    EventAggOp::Median(c) => {
                        let (cv, cm) = &num_cache[c];
                        median_scratch.clear();
                        for &(_, sr) in window {
                            if cm[sr] != 0 && cv[sr].is_finite() {
                                median_scratch.push(cv[sr]);
                            }
                        }
                        if !median_scratch.is_empty()
                            && let AggOutBuf::F64 { values, valid } = &mut out_bufs[agg_idx]
                        {
                            median_scratch.sort_by(f64::total_cmp);
                            let m = median_scratch.len();
                            values[p_row] = if m % 2 == 1 {
                                median_scratch[m / 2]
                            } else {
                                0.5 * (median_scratch[m / 2 - 1] + median_scratch[m / 2])
                            };
                            valid[p_row] = 1;
                        }
                    }
                    EventAggOp::Min(c) => {
                        let (cv, cm) = &num_cache[c];
                        let mut best: Option<f64> = None;
                        for &(_, sr) in window {
                            if cm[sr] != 0 && cv[sr].is_finite() {
                                best = Some(match best {
                                    None => cv[sr],
                                    Some(cur) => cur.min(cv[sr]),
                                });
                            }
                        }
                        if let Some(v) = best
                            && let AggOutBuf::F64 { values, valid } = &mut out_bufs[agg_idx]
                        {
                            values[p_row] = v;
                            valid[p_row] = 1;
                        }
                    }
                    EventAggOp::Max(c) => {
                        let (cv, cm) = &num_cache[c];
                        let mut best: Option<f64> = None;
                        for &(_, sr) in window {
                            if cm[sr] != 0 && cv[sr].is_finite() {
                                best = Some(match best {
                                    None => cv[sr],
                                    Some(cur) => cur.max(cv[sr]),
                                });
                            }
                        }
                        if let Some(v) = best
                            && let AggOutBuf::F64 { values, valid } = &mut out_bufs[agg_idx]
                        {
                            values[p_row] = v;
                            valid[p_row] = 1;
                        }
                    }
                    EventAggOp::First(c) => match &mut out_bufs[agg_idx] {
                        AggOutBuf::Date32 { values, valid } => {
                            if let Some(ColumnData::Date32 {
                                values: sv,
                                valid: sm,
                            }) = src.column(c)
                            {
                                for &(_, sr) in window {
                                    if !sm.as_ref().is_some_and(|m| m[sr] == 0) {
                                        values[p_row] = sv[sr];
                                        valid[p_row] = 1;
                                        break;
                                    }
                                }
                            }
                        }
                        AggOutBuf::Str { values } => {
                            if let Some(ColumnData::Str(arr)) = src.column(c) {
                                for &(_, sr) in window {
                                    if !arr.is_null(sr) {
                                        values[p_row] = Some(arr.value(sr).to_string());
                                        break;
                                    }
                                }
                            }
                        }
                        AggOutBuf::F64 { values, valid } => {
                            let (cv, cm) = &num_cache[c];
                            for &(_, sr) in window {
                                if cm[sr] != 0 && cv[sr].is_finite() {
                                    values[p_row] = cv[sr];
                                    valid[p_row] = 1;
                                    break;
                                }
                            }
                        }
                    },
                    EventAggOp::Last(c) => match &mut out_bufs[agg_idx] {
                        AggOutBuf::Date32 { values, valid } => {
                            if let Some(ColumnData::Date32 {
                                values: sv,
                                valid: sm,
                            }) = src.column(c)
                            {
                                for &(_, sr) in window.iter().rev() {
                                    if !sm.as_ref().is_some_and(|m| m[sr] == 0) {
                                        values[p_row] = sv[sr];
                                        valid[p_row] = 1;
                                        break;
                                    }
                                }
                            }
                        }
                        AggOutBuf::Str { values } => {
                            if let Some(ColumnData::Str(arr)) = src.column(c) {
                                for &(_, sr) in window.iter().rev() {
                                    if !arr.is_null(sr) {
                                        values[p_row] = Some(arr.value(sr).to_string());
                                        break;
                                    }
                                }
                            }
                        }
                        AggOutBuf::F64 { values, valid } => {
                            let (cv, cm) = &num_cache[c];
                            for &(_, sr) in window.iter().rev() {
                                if cm[sr] != 0 && cv[sr].is_finite() {
                                    values[p_row] = cv[sr];
                                    valid[p_row] = 1;
                                    break;
                                }
                            }
                        }
                    },
                    EventAggOp::NUnique(c) => {
                        let col = src.column(c).ok_or_else(|| DataError::Contract {
                            detail: format!("EventAggJoin column {c:?} not found"),
                        })?;
                        uniq_scratch.clear();
                        match col {
                            ColumnData::F64 {
                                values: sv,
                                valid: sm,
                            } => {
                                for &(_, sr) in window {
                                    if !sm.as_ref().is_some_and(|m| m[sr] == 0)
                                        && sv[sr].is_finite()
                                    {
                                        let v = if sv[sr] == 0.0 { 0.0 } else { sv[sr] };
                                        uniq_scratch.insert(UniqueAtom::F64(v.to_bits()));
                                    }
                                }
                            }
                            ColumnData::I64 {
                                values: sv,
                                valid: sm,
                            } => {
                                for &(_, sr) in window {
                                    if !sm.as_ref().is_some_and(|m| m[sr] == 0) {
                                        uniq_scratch.insert(UniqueAtom::I64(sv[sr]));
                                    }
                                }
                            }
                            ColumnData::Bool {
                                values: sv,
                                valid: sm,
                            } => {
                                for &(_, sr) in window {
                                    if !sm.as_ref().is_some_and(|m| m[sr] == 0) {
                                        uniq_scratch
                                            .insert(UniqueAtom::Bool(u8::from(sv[sr] != 0)));
                                    }
                                }
                            }
                            ColumnData::Date32 {
                                values: sv,
                                valid: sm,
                            } => {
                                for &(_, sr) in window {
                                    if !sm.as_ref().is_some_and(|m| m[sr] == 0) {
                                        uniq_scratch.insert(UniqueAtom::Date32(sv[sr]));
                                    }
                                }
                            }
                            ColumnData::Str(arr) => {
                                for &(_, sr) in window {
                                    if !arr.is_null(sr) {
                                        uniq_scratch.insert(UniqueAtom::Str(arr.value(sr)));
                                    }
                                }
                            }
                        }
                        if let AggOutBuf::F64 { values, valid } = &mut out_bufs[agg_idx] {
                            values[p_row] = uniq_scratch.len() as f64;
                            valid[p_row] = 1;
                        }
                    }
                    EventAggOp::RevisionMean(c)
                    | EventAggOp::RevisionMedian(c)
                    | EventAggOp::RevisionUpRatio(c) => {
                        let (cv, cm) = &num_cache[c];
                        let prev_vals = &prev_finite_by_col[c.as_str()];
                        median_scratch.clear();
                        for &idx in &win_idx_buf {
                            if ev_subkeys[idx].is_none() {
                                continue;
                            }
                            let sr = evs[idx].1;
                            if cm[sr] != 0
                                && cv[sr].is_finite()
                                && let Some(prev_v) = prev_vals[idx]
                            {
                                let delta = cv[sr] - prev_v;
                                if delta.is_finite() {
                                    median_scratch.push(delta);
                                }
                            }
                        }
                        if !median_scratch.is_empty()
                            && let AggOutBuf::F64 { values, valid } = &mut out_bufs[agg_idx]
                        {
                            let val = match op {
                                EventAggOp::RevisionMean(_) => {
                                    median_scratch.iter().sum::<f64>()
                                        / (median_scratch.len() as f64)
                                }
                                EventAggOp::RevisionMedian(_) => {
                                    median_scratch.sort_by(f64::total_cmp);
                                    let m = median_scratch.len();
                                    if m % 2 == 1 {
                                        median_scratch[m / 2]
                                    } else {
                                        0.5 * (median_scratch[m / 2 - 1] + median_scratch[m / 2])
                                    }
                                }
                                EventAggOp::RevisionUpRatio(_) => {
                                    let up = median_scratch.iter().filter(|&&d| d > 0.0).count();
                                    (up as f64) / (median_scratch.len() as f64)
                                }
                                _ => f64::NAN,
                            };
                            if val.is_finite() {
                                values[p_row] = val;
                                valid[p_row] = 1;
                            }
                        }
                    }
                }
            }
            prev_fresh_win = Some((l, r, t, p_row));
        }
    }

    for ((out_name, _), buf) in parsed_aggs.into_iter().zip(out_bufs) {
        table.set_column(out_name, buf.into_column_data())?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn resolve_join_left_key<'a>(
    table: &DataTable,
    left_on: Option<&'a str>,
    by: &'a str,
    primary_key: &'a str,
    join_name: &str,
) -> Result<&'a str, DataError> {
    if let Some(l) = left_on {
        if !table.has_column(l) {
            return Err(DataError::Contract {
                detail: format!(
                    "{join_name} left_on column {l:?} not found on left table (available: {:?})",
                    table.column_names()
                ),
            });
        }
        Ok(l)
    } else if table.has_column(by) {
        Ok(by)
    } else if table.has_column(primary_key) {
        Ok(primary_key)
    } else {
        Err(DataError::Contract {
            detail: format!(
                "{join_name} left key column {by:?} not found on left table (available: {:?})",
                table.column_names()
            ),
        })
    }
}

/// Compare two rows of `col` deterministically with nulls-first (`None < Some`, matching Polars
/// `nulls_last=False`). For `F64`, `NaN` is treated as null so finite values always win over `NaN`.
fn cmp_col_rows(col: &ColumnData, a: usize, b: usize) -> Ordering {
    match col {
        ColumnData::F64 { values, valid } => {
            let a_null = valid.as_ref().is_some_and(|m| m[a] == 0) || values[a].is_nan();
            let b_null = valid.as_ref().is_some_and(|m| m[b] == 0) || values[b].is_nan();
            match (a_null, b_null) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                (false, false) => values[a].total_cmp(&values[b]),
            }
        }
        ColumnData::I64 { values, valid } => {
            let ka = (!valid.as_ref().is_some_and(|m| m[a] == 0)).then_some(values[a]);
            let kb = (!valid.as_ref().is_some_and(|m| m[b] == 0)).then_some(values[b]);
            ka.cmp(&kb)
        }
        ColumnData::Bool { values, valid } => {
            let ka = (!valid.as_ref().is_some_and(|m| m[a] == 0)).then_some(values[a] != 0);
            let kb = (!valid.as_ref().is_some_and(|m| m[b] == 0)).then_some(values[b] != 0);
            ka.cmp(&kb)
        }
        ColumnData::Date32 { values, valid } => {
            let ka = (!valid.as_ref().is_some_and(|m| m[a] == 0)).then_some(values[a]);
            let kb = (!valid.as_ref().is_some_and(|m| m[b] == 0)).then_some(values[b]);
            ka.cmp(&kb)
        }
        ColumnData::Str(arr) => {
            let ka = (!arr.is_null(a)).then(|| arr.value(a));
            let kb = (!arr.is_null(b)).then(|| arr.value(b));
            ka.cmp(&kb)
        }
    }
}

/// Stably sort `(event_day, orig_row_idx)` pairs by `(event_day, *order_cols, orig_row_idx)`.
fn sort_events_with_order_by(evs: &mut [(i32, usize)], order_cols: &[&ColumnData]) {
    if order_cols.is_empty() {
        evs.sort_by(|&(da, ra), &(db, rb)| da.cmp(&db).then_with(|| ra.cmp(&rb)));
    } else {
        evs.sort_by(|&(da, ra), &(db, rb)| {
            da.cmp(&db).then_with(|| {
                for col in order_cols {
                    let ord = cmp_col_rows(col, ra, rb);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                ra.cmp(&rb)
            })
        });
    }
}

/// Stably sort `(vintage_day, eff_event_day, orig_row_idx)` tuples by `(vintage_day, *order_cols, orig_row_idx)`.
fn sort_vintage_events_with_order_by(evs: &mut [(i32, i32, usize)], order_cols: &[&ColumnData]) {
    if order_cols.is_empty() {
        evs.sort_by(|&(va, ea, ra), &(vb, eb, rb)| {
            va.cmp(&vb)
                .then_with(|| ea.cmp(&eb))
                .then_with(|| ra.cmp(&rb))
        });
    } else {
        evs.sort_by(|&(va, ea, ra), &(vb, eb, rb)| {
            va.cmp(&vb).then_with(|| {
                for col in order_cols {
                    let ord = cmp_col_rows(col, ra, rb);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                ea.cmp(&eb).then_with(|| ra.cmp(&rb))
            })
        });
    }
}

/// Map an event epoch day `ed` onto a strictly causal trading-calendar position `pos`
/// satisfying the exact biconditional `pos <= d_pos <=> ed <= all_cal[d_pos]` (AF-052).
///
/// - Non-trading-day events inside `[all_cal[0], all_cal.last()]` map FORWARD to the next trading day.
/// - Events strictly after `all_cal.last()` are dropped (`None`).
/// - Events strictly before `all_cal[0]` map to a negative trading-day offset
///   `-(((all_cal[0] - ed) * 5 + 6) / 7).max(1)` so pre-calendar weekend events remain causal
///   while ancient events do not falsely collapse onto `pos = 0`.
pub(super) fn map_event_date_to_cal_pos(all_cal: &[i32], ed: i32) -> Option<i64> {
    let &first = all_cal.first()?;
    let &last = all_cal.last()?;
    if ed > last {
        return None;
    }
    if ed < first {
        let delta = i64::from(first - ed);
        return Some(-((delta * 5 + 6) / 7).max(1));
    }
    Some(all_cal.partition_point(|&c| c < ed) as i64)
}

pub(super) fn resolve_sym_col(table: &DataTable, preferred: &str) -> String {
    if table.has_column(preferred) {
        return preferred.to_string();
    }
    for cand in ["ts_code", "symbol", "code"] {
        if table.has_column(cand) {
            return cand.to_string();
        }
    }
    preferred.to_string()
}

pub(super) fn dedup_preserve(items: &mut Vec<String>) {
    let mut seen = HashSet::new();
    items.retain(|x| seen.insert(x.clone()));
}

fn dedup_keep_last_by_day(evs: &mut Vec<(i32, usize)>) {
    if evs.len() <= 1 {
        return;
    }
    let mut write = 0usize;
    for read in 0..evs.len() {
        if read + 1 < evs.len() && evs[read].0 == evs[read + 1].0 {
            continue;
        }
        evs[write] = evs[read];
        write += 1;
    }
    evs.truncate(write);
}

pub(super) fn merge_sorted_unique(a: &[i32], b: &[i32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let next = if a[i] < b[j] {
            let v = a[i];
            i += 1;
            v
        } else if b[j] < a[i] {
            let v = b[j];
            j += 1;
            v
        } else {
            let v = a[i];
            i += 1;
            j += 1;
            v
        };
        if out.last().copied() != Some(next) {
            out.push(next);
        }
    }
    for &v in &a[i..] {
        if out.last().copied() != Some(v) {
            out.push(v);
        }
    }
    for &v in &b[j..] {
        if out.last().copied() != Some(v) {
            out.push(v);
        }
    }
    out
}
