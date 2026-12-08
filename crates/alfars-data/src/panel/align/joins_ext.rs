//! Extended Stage-1 PIT join kernels: `FundamentalAsofJoin` (AF-075) and `EventStateJoin` (AF-076).

use std::cmp::{Ordering, Reverse};

use ahash::AHashMap;
use arrow::array::Array;
use chrono::{Datelike, NaiveDate};

use crate::DataError;

use super::joins::apply_join_filter;
use crate::panel::dataspec::dsl::{DslEvalContext, eval_dsl_bool_mask};
use crate::panel::dataspec::spec::{
    EventStateJoinSpec, FundamentalAsofJoinSpec, FundamentalDedupMode,
};
use crate::panel::dataspec::table::{
    ColumnData, ColumnKind, DataTable, epoch_days_to_naive_date, naive_date_to_epoch_days,
};
use crate::storage::io::load_table_raw;

// ---------------------------------------------------------------------------
// 9. FundamentalAsofJoin (AF-075)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct FundRow {
    pit_ann: i32,
    upd_ord: i64,
    orig_row: usize,
    q_idx: i32,
    q_num: u8,
}

#[derive(Clone)]
struct FundSnapshot {
    eff_ann: i32,
    values: Vec<Option<f64>>,
}

fn parse_update_flag(col: &ColumnData, row: usize) -> Option<i64> {
    match col {
        ColumnData::I64 { values, valid } => {
            if valid
                .as_ref()
                .is_some_and(|m| m.get(row).copied().unwrap_or(0) == 0)
            {
                None
            } else {
                values.get(row).copied()
            }
        }
        ColumnData::F64 { values, valid } => {
            if valid
                .as_ref()
                .is_some_and(|m| m.get(row).copied().unwrap_or(0) == 0)
            {
                None
            } else {
                values
                    .get(row)
                    .copied()
                    .filter(|v| v.is_finite())
                    .map(|v| v.round() as i64)
            }
        }
        ColumnData::Bool { values, valid } => {
            if valid
                .as_ref()
                .is_some_and(|m| m.get(row).copied().unwrap_or(0) == 0)
            {
                None
            } else {
                values.get(row).map(|&v| i64::from(v != 0))
            }
        }
        ColumnData::Str(arr) => {
            if arr.is_null(row) {
                None
            } else {
                let s = arr.value(row).trim();
                if let Ok(iv) = s.parse::<i64>() {
                    Some(iv)
                } else if let Ok(fv) = s.parse::<f64>()
                    && fv.is_finite()
                {
                    Some(fv.round() as i64)
                } else {
                    None
                }
            }
        }
        ColumnData::Date32 { .. } => None,
    }
}

#[inline]
fn finite_f64_at(vals: &[f64], mask: &[u8], row: usize) -> Option<f64> {
    if mask.get(row).copied().unwrap_or(0) != 0 {
        vals.get(row).copied().filter(|v| v.is_finite())
    } else {
        None
    }
}

fn resolve_ext_left_key<'a>(
    table: &DataTable,
    left_key: &'a str,
    primary_key: &'a str,
    join_name: &str,
) -> Result<&'a str, DataError> {
    if table.has_column(left_key) {
        Ok(left_key)
    } else if left_key == "ts_code" && table.has_column(primary_key) {
        Ok(primary_key)
    } else {
        Err(DataError::Contract {
            detail: format!(
                "{join_name} left_key column {left_key:?} not found on left table (available: {:?})",
                table.column_names()
            ),
        })
    }
}

fn map_next_open_day(day: i32, map_next_open: bool, cal_i32: &[i32]) -> Option<i32> {
    if !map_next_open {
        return Some(day);
    }
    let pos = cal_i32.partition_point(|&c| c < day);
    cal_i32.get(pos).copied()
}

fn quarter_num_from_date(d: NaiveDate) -> Option<u8> {
    match (d.month(), d.day()) {
        (3, 31) => Some(1),
        (6, 30) => Some(2),
        (9, 30) => Some(3),
        (12, 31) => Some(4),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_kept_stream_outputs(
    kept: &[FundRow],
    ytd_cols: &[(Vec<f64>, Vec<u8>)],
    stock_cols: &[(Vec<f64>, Vec<u8>)],
    expose_period_index: bool,
    lag_plan: &[(usize, usize)], // (base_col_idx, lag_k)
) -> Vec<Vec<Option<f64>>> {
    let m = kept.len();
    let n_ytd = ytd_cols.len();
    let n_stock = stock_cols.len();
    let n_base = n_ytd * 2 + n_stock + usize::from(expose_period_index);
    let n_total = n_base + lag_plan.len();

    let mut cols: Vec<Vec<Option<f64>>> = vec![vec![None; m]; n_total];

    // 1. YTD -> SingleQ (_q) and 4Q-TTM (_ttm)
    if let Some(ytd_out) = cols.get_mut(..n_ytd * 2) {
        for ((yv, ym), [q_col, ttm_col]) in ytd_cols.iter().zip(ytd_out.as_chunks_mut::<2>().0) {
            let mut single_q: Vec<Option<f64>> = Vec::with_capacity(m);
            for (i, ((r, q_slot), ttm_slot)) in kept
                .iter()
                .zip(q_col.iter_mut())
                .zip(ttm_col.iter_mut())
                .enumerate()
            {
                let cur_ytd = finite_f64_at(yv, ym, r.orig_row);
                let q_val = if r.q_num == 1 {
                    cur_ytd
                } else if let Some(prev_row) = i.checked_sub(1).and_then(|pi| kept.get(pi))
                    && r.q_idx - prev_row.q_idx == 1
                {
                    let prev_ytd = finite_f64_at(yv, ym, prev_row.orig_row);
                    match (cur_ytd, prev_ytd) {
                        (Some(c), Some(p)) => {
                            let d = c - p;
                            d.is_finite().then_some(d)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                single_q.push(q_val);
                *q_slot = q_val;

                if let Some(i3) = i.checked_sub(3)
                    && let Some(prev3) = kept.get(i3)
                    && r.q_idx - prev3.q_idx == 3
                    && let Some([Some(q0), Some(q1), Some(q2), Some(q3)]) = single_q.get(i3..=i)
                {
                    let s = q0 + q1 + q2 + q3;
                    if s.is_finite() {
                        *ttm_slot = Some(s);
                    }
                }
            }
        }
    }

    // 2. Stock fields
    let stock_base = n_ytd * 2;
    if let Some(stock_out) = cols.get_mut(stock_base..stock_base + n_stock) {
        for ((sv, sm), out_col) in stock_cols.iter().zip(stock_out.iter_mut()) {
            for (r, slot) in kept.iter().zip(out_col.iter_mut()) {
                *slot = finite_f64_at(sv, sm, r.orig_row);
            }
        }
    }

    // 3. Period index
    if expose_period_index && let Some(p_col) = cols.get_mut(stock_base + n_stock) {
        for (r, slot) in kept.iter().zip(p_col.iter_mut()) {
            *slot = Some(f64::from(r.q_idx));
        }
    }

    // 4. Quarter lags: exact match q_idx == cur_q_idx - k strictly earlier in kept stream
    let (base_cols, lag_cols) = cols.split_at_mut(n_base);
    for (&(base_col_idx, k), out_col) in lag_plan.iter().zip(lag_cols.iter_mut()) {
        let Some(base_col) = base_cols.get(base_col_idx) else {
            continue;
        };
        let k_i32 = i32::try_from(k).unwrap_or(i32::MAX);
        for (i, (r, slot)) in kept.iter().zip(out_col.iter_mut()).enumerate() {
            let target_q = r.q_idx.saturating_sub(k_i32);
            let mut found = None;
            if let (Some(prev_kept), Some(prev_base)) = (kept.get(..i), base_col.get(..i)) {
                for (kr, &bv) in prev_kept.iter().zip(prev_base.iter()).rev() {
                    if kr.q_idx == target_q {
                        found = bv;
                        break;
                    }
                }
            }
            *slot = found;
        }
    }

    cols
}

fn filter_monotonic(rows: Vec<FundRow>, enforce: bool) -> Vec<FundRow> {
    if !enforce {
        return rows;
    }
    let mut out = Vec::with_capacity(rows.len());
    let mut prev_max_q: Option<i32> = None;
    for r in rows {
        if prev_max_q.is_none_or(|pq| r.q_idx > pq) {
            prev_max_q = Some(r.q_idx);
            out.push(r);
        }
    }
    out
}

fn emit_timeline_from_kept(
    kept: &[FundRow],
    cols: &[Vec<Option<f64>>],
    map_next_open: bool,
    cal_i32: &[i32],
) -> Vec<FundSnapshot> {
    let m = kept.len();
    let mut timeline: Vec<FundSnapshot> = Vec::with_capacity(m);
    for (i, r) in kept.iter().enumerate() {
        let Some(eff_ann) = map_next_open_day(r.pit_ann, map_next_open, cal_i32) else {
            continue;
        };
        let row_vals: Vec<Option<f64>> = cols
            .iter()
            .map(|col| col.get(i).copied().flatten())
            .collect();
        if let Some(last) = timeline.last_mut()
            && last.eff_ann == eff_ann
        {
            last.values = row_vals;
        } else {
            timeline.push(FundSnapshot {
                eff_ann,
                values: row_vals,
            });
        }
    }
    timeline
}

pub(super) fn exec_fundamental_asof_join(
    table: &mut DataTable,
    j: &FundamentalAsofJoinSpec,
    key_col: &str,
    primary_dates: &(Vec<i32>, Vec<u8>),
    cutoff: Option<NaiveDate>,
    cal_i32: &[i32],
) -> Result<(), DataError> {
    j.validate()?;
    let left_by =
        resolve_ext_left_key(table, &j.left_key, key_col, "FundamentalAsofJoin")?.to_string();

    // Build deterministic output column plan
    let mut out_names: Vec<String> = Vec::new();
    let mut base_name_to_idx: AHashMap<String, usize> = AHashMap::new();
    for (_, prefix) in &j.ytd_flow_fields {
        let q_name = format!("{prefix}_q");
        let ttm_name = format!("{prefix}_ttm");
        base_name_to_idx.insert(q_name.clone(), out_names.len());
        out_names.push(q_name);
        base_name_to_idx.insert(ttm_name.clone(), out_names.len());
        out_names.push(ttm_name);
    }
    for (_, out_name) in &j.stock_fields {
        base_name_to_idx.insert(out_name.clone(), out_names.len());
        out_names.push(out_name.clone());
    }
    if let Some(pcol) = &j.expose_period_index {
        out_names.push(pcol.clone());
    }
    let mut lag_plan: Vec<(usize, usize)> = Vec::new();
    for (col_name, lags) in &j.quarter_lags {
        let &base_idx = base_name_to_idx
            .get(col_name)
            .ok_or_else(|| DataError::Contract {
                detail: format!(
                    "FundamentalAsofJoin.quarter_lags unknown base column {col_name:?}"
                ),
            })?;
        for &k in lags {
            lag_plan.push((base_idx, k));
            out_names.push(format!("{col_name}_lag{k}q"));
        }
    }

    let n = table.num_rows();
    if out_names.is_empty() {
        return Ok(());
    }

    // Load full table (no pre-cutoff Hive prune on ann_date alone since pit_ann may use f_ann_date)
    let src = load_table_raw(&j.source, None, None, None, None, None)?;
    let src = apply_join_filter(src, j.filter.as_deref())?;
    if src.is_empty() {
        for out_name in out_names {
            table.set_column(out_name, ColumnData::full_null(ColumnKind::F64, n))?;
        }
        return Ok(());
    }

    let rby_arr = src
        .column(&j.right_key)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "FundamentalAsofJoin right_key {:?} not found (available: {:?})",
                j.right_key,
                src.column_names()
            ),
        })?
        .to_str_array();
    let (ann_days, ann_valid) = src
        .column(&j.ann_date)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "FundamentalAsofJoin ann_date {:?} not found (available: {:?})",
                j.ann_date,
                src.column_names()
            ),
        })?
        .to_date32();
    let f_ann_opt = j
        .f_ann_date
        .as_deref()
        .and_then(|c| src.column(c))
        .map(ColumnData::to_date32);
    let upd_col_opt = j.update_flag.as_deref().and_then(|c| src.column(c));

    let (pe_days, pe_valid) = src
        .column(&j.period_end)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "FundamentalAsofJoin period_end {:?} not found (available: {:?})",
                j.period_end,
                src.column_names()
            ),
        })?
        .to_date32();

    let ytd_cols: Vec<(Vec<f64>, Vec<u8>)> = j
        .ytd_flow_fields
        .iter()
        .map(|(src_col, _)| {
            src.column(src_col)
                .ok_or_else(|| DataError::Contract {
                    detail: format!(
                        "FundamentalAsofJoin ytd_flow_fields column {src_col:?} not found (available: {:?})",
                        src.column_names()
                    ),
                })
                .map(ColumnData::to_f64_with_valid)
        })
        .collect::<Result<Vec<_>, _>>()?;

    let stock_cols: Vec<(Vec<f64>, Vec<u8>)> = j
        .stock_fields
        .iter()
        .map(|(src_col, _)| {
            src.column(src_col)
                .ok_or_else(|| DataError::Contract {
                    detail: format!(
                        "FundamentalAsofJoin stock_fields column {src_col:?} not found (available: {:?})",
                        src.column_names()
                    ),
                })
                .map(ColumnData::to_f64_with_valid)
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut valid_q_bits: u8 = 0;
    for mmdd in &j.valid_period_mmdd {
        match mmdd.as_str() {
            "0331" => valid_q_bits |= 1 << 1,
            "0630" => valid_q_bits |= 1 << 2,
            "0930" => valid_q_bits |= 1 << 3,
            "1231" => valid_q_bits |= 1 << 4,
            _ => {}
        }
    }

    let cutoff_day = cutoff.map(naive_date_to_epoch_days);
    let mut by_key_rows: AHashMap<String, Vec<FundRow>> = AHashMap::new();

    for (r, (((&pe_d, &pe_v), &ann_d), &ann_v)) in pe_days
        .iter()
        .zip(&pe_valid)
        .zip(&ann_days)
        .zip(&ann_valid)
        .enumerate()
    {
        if rby_arr.is_null(r) || pe_v == 0 {
            continue;
        }
        // Step 1: compute row-local pit_ann
        let ann = (ann_v != 0).then_some(ann_d);
        let f_ann = f_ann_opt.as_ref().and_then(|(d, v)| {
            if v.get(r).copied().unwrap_or(0) != 0 {
                d.get(r).copied()
            } else {
                None
            }
        });
        let upd_flag = upd_col_opt.and_then(|c| parse_update_flag(c, r));
        let pit_ann = match (f_ann_opt.is_some(), upd_col_opt.is_some()) {
            (true, true) => {
                if upd_flag == Some(0) {
                    ann.or(f_ann)
                } else {
                    match (ann, f_ann) {
                        (Some(a), Some(fa)) => Some(a.max(fa)),
                        (Some(a), None) => Some(a),
                        (None, Some(fa)) => Some(fa),
                        (None, None) => None,
                    }
                }
            }
            (true, false) => match (ann, f_ann) {
                (Some(a), Some(fa)) => Some(a.max(fa)),
                (Some(a), None) => Some(a),
                (None, Some(fa)) => Some(fa),
                (None, None) => None,
            },
            (false, _) => ann,
        };

        // Step 2: physical cutoff pruning FIRST
        let Some(pit_ann) = pit_ann else {
            continue;
        };
        if cutoff_day.is_some_and(|c| pit_ann > c) {
            continue;
        }

        // Step 3: restrict period_end to valid_period_mmdd and compute q_idx
        let Some(pe_nd) = epoch_days_to_naive_date(pe_d) else {
            continue;
        };
        let Some(q_num) = quarter_num_from_date(pe_nd) else {
            continue;
        };
        if (valid_q_bits & (1 << q_num)) == 0 {
            continue;
        }
        let q_idx = pe_nd.year() * 4 + i32::from(q_num);

        by_key_rows
            .entry(rby_arr.value(r).to_string())
            .or_default()
            .push(FundRow {
                pit_ann,
                upd_ord: upd_flag.unwrap_or(0),
                orig_row: r,
                q_idx,
                q_num,
            });
    }

    let map_next_open = j.map_non_trading_to.as_deref() == Some("next_open") && !cal_i32.is_empty();
    let expose_p = j.expose_period_index.is_some();

    let mut timelines: AHashMap<String, Vec<FundSnapshot>> =
        AHashMap::with_capacity(by_key_rows.len());

    for (key, rows) in by_key_rows {
        let timeline = match j.dedup_mode {
            FundamentalDedupMode::FirstFiling => {
                // Keep earliest (pit_ann, upd_ord, orig_row) per q_idx
                let mut best: AHashMap<i32, FundRow> = AHashMap::new();
                for r in rows {
                    best.entry(r.q_idx)
                        .and_modify(|cur| {
                            if (r.pit_ann, r.upd_ord, r.orig_row)
                                < (cur.pit_ann, cur.upd_ord, cur.orig_row)
                            {
                                *cur = r;
                            }
                        })
                        .or_insert(r);
                }
                let mut deduped: Vec<FundRow> = best.into_values().collect();
                deduped.sort_by_key(|r| (r.pit_ann, r.q_idx, r.orig_row));
                let kept = filter_monotonic(deduped, j.enforce_monotonic_period);
                let cols =
                    compute_kept_stream_outputs(&kept, &ytd_cols, &stock_cols, expose_p, &lag_plan);
                emit_timeline_from_kept(&kept, &cols, map_next_open, cal_i32)
            }
            FundamentalDedupMode::LatestRestatement => {
                // Check if any q_idx has filings across multiple distinct pit_ann dates.
                // If not, single-pass dedup is already 100% truncation-invariant.
                let mut seen_q_ann: AHashMap<i32, i32> = AHashMap::new();
                let mut has_cross_date_restatement = false;
                for r in &rows {
                    if let Some(&prev_ann) = seen_q_ann.get(&r.q_idx) {
                        if prev_ann != r.pit_ann {
                            has_cross_date_restatement = true;
                            break;
                        }
                    } else {
                        seen_q_ann.insert(r.q_idx, r.pit_ann);
                    }
                }

                if !has_cross_date_restatement {
                    let mut best: AHashMap<i32, FundRow> = AHashMap::new();
                    for r in rows {
                        best.entry(r.q_idx)
                            .and_modify(|cur| {
                                if (r.pit_ann, r.upd_ord, r.orig_row)
                                    > (cur.pit_ann, cur.upd_ord, cur.orig_row)
                                {
                                    *cur = r;
                                }
                            })
                            .or_insert(r);
                    }
                    let mut deduped: Vec<FundRow> = best.into_values().collect();
                    deduped.sort_by_key(|r| (r.pit_ann, r.q_idx, r.orig_row));
                    let kept = filter_monotonic(deduped, j.enforce_monotonic_period);
                    let cols = compute_kept_stream_outputs(
                        &kept,
                        &ytd_cols,
                        &stock_cols,
                        expose_p,
                        &lag_plan,
                    );
                    emit_timeline_from_kept(&kept, &cols, map_next_open, cal_i32)
                } else {
                    // Causal vintage snapshots at each distinct pit_ann <= cutoff
                    // guaranteeing tol=0.0 truncation invariance even across restatements.
                    let mut sorted_rows = rows;
                    sorted_rows.sort_by_key(|r| (r.pit_ann, r.upd_ord, r.orig_row));

                    let mut by_q: AHashMap<i32, (i32, FundRow)> = AHashMap::new();
                    let mut raw_snaps: Vec<(i32, Vec<Option<f64>>)> = Vec::new();
                    let mut prev_kept_sig: Option<Vec<(i32, usize)>> = None;

                    let mut idx = 0usize;
                    while let Some(first_row) = sorted_rows.get(idx) {
                        let cur_ann = first_row.pit_ann;
                        while let Some(&r) = sorted_rows.get(idx) {
                            if r.pit_ann != cur_ann {
                                break;
                            }
                            by_q.entry(r.q_idx)
                                .and_modify(|(first_ann, cur)| {
                                    if r.pit_ann < *first_ann {
                                        *first_ann = r.pit_ann;
                                    }
                                    if (r.pit_ann, r.upd_ord, r.orig_row)
                                        > (cur.pit_ann, cur.upd_ord, cur.orig_row)
                                    {
                                        *cur = r;
                                    }
                                })
                                .or_insert((r.pit_ann, r));
                            idx += 1;
                        }

                        // Order periods by (first_ann, q_idx, orig_row) so restating an earlier
                        // quarter does not reorder fiscal history or drop newer quarters.
                        let mut snap_entries: Vec<(i32, FundRow)> =
                            by_q.values().copied().collect();
                        snap_entries
                            .sort_by_key(|&(first_ann, r)| (first_ann, r.q_idx, r.orig_row));
                        let snap_rows: Vec<FundRow> =
                            snap_entries.into_iter().map(|(_, r)| r).collect();
                        let kept = filter_monotonic(snap_rows, j.enforce_monotonic_period);
                        if kept.is_empty() {
                            continue;
                        }
                        let sig: Vec<(i32, usize)> =
                            kept.iter().map(|r| (r.q_idx, r.orig_row)).collect();
                        if prev_kept_sig.as_ref() == Some(&sig) {
                            continue;
                        }
                        prev_kept_sig = Some(sig);

                        let cols = compute_kept_stream_outputs(
                            &kept,
                            &ytd_cols,
                            &stock_cols,
                            expose_p,
                            &lag_plan,
                        );
                        let row_vals: Vec<Option<f64>> = cols
                            .iter()
                            .map(|col| col.last().copied().flatten())
                            .collect();
                        raw_snaps.push((cur_ann, row_vals));
                    }

                    let mut tl: Vec<FundSnapshot> = Vec::with_capacity(raw_snaps.len());
                    for (raw_ann, vals) in raw_snaps {
                        let Some(eff_ann) = map_next_open_day(raw_ann, map_next_open, cal_i32)
                        else {
                            continue;
                        };
                        if let Some(last) = tl.last_mut()
                            && last.eff_ann == eff_ann
                        {
                            last.values = vals;
                        } else {
                            tl.push(FundSnapshot {
                                eff_ann,
                                values: vals,
                            });
                        }
                    }
                    tl
                }
            }
        };

        if !timeline.is_empty() {
            timelines.insert(key, timeline);
        }
    }

    // Step 9: Asof match onto primary (left_key, trade_date) honoring freshness_days
    let lby_arr = table
        .column(&left_by)
        .ok_or_else(|| DataError::Contract {
            detail: format!("FundamentalAsofJoin left_key {left_by:?} not found"),
        })?
        .to_str_array();
    let (p_days, p_valid) = primary_dates;
    let n_out = out_names.len();
    let mut out_vals: Vec<Vec<f64>> = vec![vec![f64::NAN; n]; n_out];
    let mut out_valid: Vec<Vec<u8>> = vec![vec![0u8; n]; n_out];

    for (i, (&pdt, &pv)) in p_days.iter().zip(p_valid.iter()).enumerate() {
        if pv == 0 || lby_arr.is_null(i) {
            continue;
        }
        let Some(tl) = timelines.get(lby_arr.value(i)) else {
            continue;
        };
        let pos = tl.partition_point(|s| s.eff_ann <= pdt);
        let Some(snap) = pos.checked_sub(1).and_then(|p| tl.get(p)) else {
            continue;
        };
        if j.freshness_days
            .is_some_and(|lim| i64::from(pdt - snap.eff_ann) > lim)
        {
            continue;
        }
        for ((&v_opt, ov_col), om_col) in snap.values.iter().zip(&mut out_vals).zip(&mut out_valid)
        {
            if let Some(v) = v_opt
                && let (Some(vs), Some(ms)) = (ov_col.get_mut(i), om_col.get_mut(i))
            {
                *vs = v;
                *ms = 1;
            }
        }
    }

    for ((out_name, vals), valid) in out_names.into_iter().zip(out_vals).zip(out_valid) {
        table.set_column(out_name, ColumnData::f64_nullable(vals, valid))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 10. EventStateJoin (AF-076)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct StateEvent {
    ev_day: i32,
    priority: i32,
    rule_idx: usize,
    orig_row: usize,
    state_value: f64,
    expiry_day: Option<i32>,
}

#[derive(Clone)]
struct SubkeyEvent {
    ev_day: i32,
    orig_row: usize,
    subkey: String,
    value: Option<f64>,
    expiry_day: Option<i32>,
}

pub(super) fn exec_event_state_join(
    table: &mut DataTable,
    j: &EventStateJoinSpec,
    key_col: &str,
    primary_dates: &(Vec<i32>, Vec<u8>),
    cutoff: Option<NaiveDate>,
    cal_i32: &[i32],
) -> Result<(), DataError> {
    j.validate()?;
    let left_by = resolve_ext_left_key(table, &j.left_key, key_col, "EventStateJoin")?.to_string();
    let n = table.num_rows();

    let src = load_table_raw(
        &j.source,
        cutoff,
        None,
        Some(j.event_date.as_str()),
        None,
        None,
    )?;
    let src = apply_join_filter(src, j.filter.as_deref())?;

    let is_subkey_mode = j.subkey.is_some();
    let subkey_agg_mode = j.subkey_agg.as_deref().unwrap_or("sum");

    if src.is_empty() {
        let col = if is_subkey_mode {
            if subkey_agg_mode == "count" {
                ColumnData::f64_non_null(vec![0.0; n])
            } else {
                ColumnData::full_null(ColumnKind::F64, n)
            }
        } else if j.initial_state.is_finite() {
            ColumnData::f64_non_null(vec![j.initial_state; n])
        } else {
            ColumnData::full_null(ColumnKind::F64, n)
        };
        table.set_column(j.alias.clone(), col)?;
        return Ok(());
    }

    let rby_arr = src
        .column(&j.right_key)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "EventStateJoin right_key {:?} not found (available: {:?})",
                j.right_key,
                src.column_names()
            ),
        })?
        .to_str_array();
    let (ev_days, ev_valid) = src
        .column(&j.event_date)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "EventStateJoin event_date {:?} not found (available: {:?})",
                j.event_date,
                src.column_names()
            ),
        })?
        .to_date32();
    let exp_opt = match &j.expiry_date_col {
        Some(col_name) => Some(
            src.column(col_name)
                .ok_or_else(|| DataError::Contract {
                    detail: format!(
                        "EventStateJoin expiry_date_col {col_name:?} not found (available: {:?})",
                        src.column_names()
                    ),
                })?
                .to_date32(),
        ),
        None => None,
    };

    let cutoff_day = cutoff.map(naive_date_to_epoch_days);
    let map_next_open = j.map_non_trading_to.as_deref() == Some("next_open") && !cal_i32.is_empty();

    let lby_arr = table
        .column(&left_by)
        .ok_or_else(|| DataError::Contract {
            detail: format!("EventStateJoin left_key {left_by:?} not found"),
        })?
        .to_str_array();
    let (p_days, p_valid) = primary_dates;

    if let Some(subkey_col) = &j.subkey {
        // Subkey aggregation mode
        let sk_arr = src
            .column(subkey_col)
            .ok_or_else(|| DataError::Contract {
                detail: format!(
                    "EventStateJoin subkey column {subkey_col:?} not found (available: {:?})",
                    src.column_names()
                ),
            })?
            .to_str_array();
        let val_opt = match &j.subkey_value_col {
            Some(vc) => Some(
                src.column(vc)
                    .ok_or_else(|| DataError::Contract {
                        detail: format!(
                            "EventStateJoin subkey_value_col {vc:?} not found (available: {:?})",
                            src.column_names()
                        ),
                    })?
                    .to_f64_with_valid(),
            ),
            None => None,
        };

        let mut by_key: AHashMap<String, Vec<SubkeyEvent>> = AHashMap::new();
        for (r, (&raw_ed, &ev_v)) in ev_days.iter().zip(&ev_valid).enumerate() {
            if ev_v == 0 || rby_arr.is_null(r) || sk_arr.is_null(r) {
                continue;
            }
            if cutoff_day.is_some_and(|c| raw_ed > c) {
                continue;
            }
            let Some(eff_ed) = map_next_open_day(raw_ed, map_next_open, cal_i32) else {
                continue;
            };
            if cutoff_day.is_some_and(|c| eff_ed > c) {
                continue;
            }
            let expiry_day = exp_opt.as_ref().and_then(|(d, v)| {
                if v.get(r).copied().unwrap_or(0) != 0 {
                    d.get(r).copied()
                } else {
                    None
                }
            });
            let value = val_opt.as_ref().and_then(|(v, m)| finite_f64_at(v, m, r));
            by_key
                .entry(rby_arr.value(r).to_string())
                .or_default()
                .push(SubkeyEvent {
                    ev_day: eff_ed,
                    orig_row: r,
                    subkey: sk_arr.value(r).to_string(),
                    value,
                    expiry_day,
                });
        }
        for evs in by_key.values_mut() {
            evs.sort_by_key(|e| (e.ev_day, e.orig_row));
        }

        // Group primary rows by entity sorted by date for forward sweep
        let mut p_groups: AHashMap<String, Vec<(i32, usize)>> = AHashMap::new();
        for (i, (&pdt, &pv)) in p_days.iter().zip(p_valid.iter()).enumerate() {
            if pv != 0 && !lby_arr.is_null(i) {
                p_groups
                    .entry(lby_arr.value(i).to_string())
                    .or_default()
                    .push((pdt, i));
            }
        }
        for rows in p_groups.values_mut() {
            rows.sort_by_key(|&(d, _)| d);
        }

        let is_count = subkey_agg_mode == "count";
        let mut out_v = if is_count {
            vec![0.0; n]
        } else {
            vec![f64::NAN; n]
        };
        let mut out_m = if is_count { vec![1u8; n] } else { vec![0u8; n] };
        let require_finite_val = j.subkey_value_col.is_some();

        for (entity, p_rows) in &p_groups {
            let Some(evs) = by_key.get(entity) else {
                continue;
            };
            let mut active: std::collections::BTreeMap<&str, (i32, Option<i32>, Option<f64>)> =
                std::collections::BTreeMap::new();
            let mut ptr = 0usize;
            for &(t, p_row) in p_rows {
                while let Some(ev) = evs.get(ptr) {
                    if ev.ev_day > t {
                        break;
                    }
                    active.insert(ev.subkey.as_str(), (ev.ev_day, ev.expiry_day, ev.value));
                    ptr += 1;
                }
                let mut sum = 0.0_f64;
                let mut cnt = 0usize;
                for &(ev_day, exp_day, val_opt_row) in active.values() {
                    if j.ttl_days.is_some_and(|ttl| i64::from(t - ev_day) > ttl) {
                        continue;
                    }
                    if exp_day.is_some_and(|exp| t > exp) {
                        continue;
                    }
                    if is_count {
                        if !require_finite_val || val_opt_row.is_some() {
                            cnt += 1;
                        }
                    } else if let Some(v) = val_opt_row {
                        sum += v;
                        cnt += 1;
                    }
                }
                if let (Some(vs), Some(ms)) = (out_v.get_mut(p_row), out_m.get_mut(p_row)) {
                    if is_count {
                        *vs = cnt as f64;
                        *ms = 1;
                    } else if cnt > 0 {
                        *vs = sum;
                        *ms = 1;
                    }
                }
            }
        }

        let col = if is_count {
            ColumnData::f64_non_null(out_v)
        } else {
            ColumnData::f64_nullable(out_v, out_m)
        };
        table.set_column(j.alias.clone(), col)?;
        return Ok(());
    }

    // State machine mode
    let dsl_ctx = DslEvalContext::default();
    let mut rule_masks: Vec<Vec<bool>> = Vec::with_capacity(j.transitions.len());
    for tr in &j.transitions {
        rule_masks.push(eval_dsl_bool_mask(&tr.predicate, &src, &dsl_ctx)?);
    }

    let mut by_key: AHashMap<String, Vec<StateEvent>> = AHashMap::new();
    for (r, (&raw_ed, &ev_v)) in ev_days.iter().zip(&ev_valid).enumerate() {
        if ev_v == 0 || rby_arr.is_null(r) {
            continue;
        }
        if cutoff_day.is_some_and(|c| raw_ed > c) {
            continue;
        }
        let Some(eff_ed) = map_next_open_day(raw_ed, map_next_open, cal_i32) else {
            continue;
        };
        if cutoff_day.is_some_and(|c| eff_ed > c) {
            continue;
        }
        let expiry_day = exp_opt.as_ref().and_then(|(d, v)| {
            if v.get(r).copied().unwrap_or(0) != 0 {
                d.get(r).copied()
            } else {
                None
            }
        });

        let mut matched_any = false;
        let mut best_rule: Option<StateEvent> = None;
        for (rule_idx, (tr, mask)) in j.transitions.iter().zip(&rule_masks).enumerate() {
            if mask.get(r).copied().unwrap_or(false) {
                matched_any = true;
                let cand = StateEvent {
                    ev_day: eff_ed,
                    priority: tr.priority,
                    rule_idx,
                    orig_row: r,
                    state_value: tr.state_value,
                    expiry_day,
                };
                best_rule = Some(match best_rule {
                    None => cand,
                    Some(cur) => {
                        if cmp_state_precedence(&cand, &cur) == Ordering::Greater {
                            cand
                        } else {
                            cur
                        }
                    }
                });
            }
        }
        if matched_any && let Some(ev) = best_rule {
            by_key
                .entry(rby_arr.value(r).to_string())
                .or_default()
                .push(ev);
        }
    }

    // Sort per key by (ev_day, priority, Reverse(rule_idx), orig_row) and dedup same ev_day keeping winner
    for evs in by_key.values_mut() {
        evs.sort_by(|a, b| {
            a.ev_day
                .cmp(&b.ev_day)
                .then_with(|| cmp_state_precedence(a, b))
        });
        if evs.len() > 1 {
            let mut deduped: Vec<StateEvent> = Vec::with_capacity(evs.len());
            for ev in evs.drain(..) {
                if let Some(last) = deduped.last_mut()
                    && last.ev_day == ev.ev_day
                {
                    *last = ev;
                } else {
                    deduped.push(ev);
                }
            }
            *evs = deduped;
        }
    }

    let mut out_v = vec![j.initial_state; n];
    let mut out_m = vec![u8::from(j.initial_state.is_finite()); n];
    for (i, (((&pdt, &pv), ov), om)) in p_days
        .iter()
        .zip(p_valid.iter())
        .zip(&mut out_v)
        .zip(&mut out_m)
        .enumerate()
    {
        if pv == 0 || lby_arr.is_null(i) {
            continue;
        }
        let Some(evs) = by_key.get(lby_arr.value(i)) else {
            continue;
        };
        let pos = evs.partition_point(|e| e.ev_day <= pdt);
        let Some(&ev) = pos.checked_sub(1).and_then(|p| evs.get(p)) else {
            continue;
        };
        if j.ttl_days
            .is_some_and(|ttl| i64::from(pdt - ev.ev_day) > ttl)
        {
            continue;
        }
        if ev.expiry_day.is_some_and(|exp| pdt > exp) {
            continue;
        }
        *ov = ev.state_value;
        *om = u8::from(ev.state_value.is_finite());
    }

    let col = if out_m.contains(&0) {
        ColumnData::f64_nullable(out_v, out_m)
    } else {
        ColumnData::f64_non_null(out_v)
    };
    table.set_column(j.alias.clone(), col)
}

#[inline]
fn cmp_state_precedence(a: &StateEvent, b: &StateEvent) -> Ordering {
    a.priority
        .cmp(&b.priority)
        .then_with(|| Reverse(a.rule_idx).cmp(&Reverse(b.rule_idx)))
        .then_with(|| a.orig_row.cmp(&b.orig_row))
}
