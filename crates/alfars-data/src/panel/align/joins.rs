//! Pure-Rust execution dispatcher and core Stage-1 PIT join kernels (L1).
//!
//! Zero Polars, zero PyO3, zero `unsafe`. Dispatches eligible joins onto Rayon-parallel
//! dense 2D scatter-gather fast paths (`joins_dense`) and delegates event, derivative,
//! extended, and intraday join families cleanly downward without sibling back-edges.

use std::collections::{BTreeMap, HashSet};

use ahash::AHashMap;
use arrow::array::Array;
use chrono::NaiveDate;
use rayon::prelude::*;

use crate::DataError;

pub use super::common::ParsedDates;
use super::common::{
    KeyAtom, apply_join_filter, dedup_keep_last_by_day, dedup_preserve, resolve_join_left_key,
    resolve_sym_col, resolve_value_col_mapping, sort_events_with_order_by,
    sort_vintage_events_with_order_by,
};
use super::joins_dense::{DenseJoinIndex, is_dense_join_candidate, run_dense_join_worker};
use super::joins_event::{
    exec_event_agg_join, exec_event_count_join, exec_event_trigger_join, exec_interval_join,
};
use super::joins_ext::{exec_event_state_join, exec_fundamental_asof_join};
use super::joins_futures::exec_futures_roll_join;
use super::joins_intraday::exec_intraday_rollup_join;
use super::joins_options::exec_option_surface_join;
use crate::panel::dataspec::spec::{AsofJoin, DateAsofJoin, JoinSpec, StaticJoin, TableJoin};
use crate::panel::dataspec::table::{
    ColumnData, ColumnKind, DataTable, epoch_days_to_naive_date, naive_date_to_epoch_days,
};
use crate::storage::io::load_table_raw;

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
