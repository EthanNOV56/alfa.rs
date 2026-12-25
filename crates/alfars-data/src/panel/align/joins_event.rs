//! Event-stream Stage-1 PIT join kernels: `EventTriggerJoin`, `EventCountJoin`,
//! `IntervalJoin`, and `EventAggJoin` (L1).

use ahash::{AHashMap, AHashSet};
use arrow::array::Array;
use chrono::{Duration, NaiveDate};

use crate::DataError;

use super::common::{
    AggOutBuf, UniqueAtom, apply_join_filter, map_event_date_to_cal_pos, merge_sorted_unique,
    resolve_join_left_key, resolve_value_col_mapping, sort_events_with_order_by,
};
use crate::panel::dataspec::spec::{
    EventAggJoin, EventAggOp, EventCountJoin, EventTriggerJoin, IntervalJoin, parse_event_agg_expr,
};
use crate::panel::dataspec::table::{ColumnData, ColumnKind, DataTable, naive_date_to_epoch_days};
use crate::storage::io::load_table_raw;

// ---------------------------------------------------------------------------
// 5. EventTriggerJoin
// ---------------------------------------------------------------------------

pub(super) fn exec_event_trigger_join(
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

pub(super) fn exec_event_count_join(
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

pub(super) fn exec_interval_join(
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

pub(super) fn exec_event_agg_join(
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
    if j.window_days.is_some() && j.window_offset_days.is_some() {
        return Err(DataError::Contract {
            detail: "EventAggJoin.window_days and window_offset_days are mutually exclusive".into(),
        });
    }
    if let Some((lo, hi)) = j.window_offset_days
        && lo > hi
    {
        return Err(DataError::Contract {
            detail: format!(
                "EventAggJoin.window_offset_days requires 0 <= lo <= hi (got ({lo}, {hi}))"
            ),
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
    } else if let Some((_, hi)) = j.window_offset_days {
        primary_min_dt.map(|d| d - Duration::days(i64::from(hi) + 30))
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
            if let Some((lo, hi)) = j.window_offset_days {
                let max_ev = i64::from(t) - i64::from(lo);
                let min_ev = i64::from(t) - i64::from(hi);
                while r < evs.len() && i64::from(evs[r].0) <= max_ev {
                    r += 1;
                }
                while l < r && i64::from(evs[l].0) < min_ev {
                    l += 1;
                }
            } else {
                while r < evs.len() && evs[r].0 <= t {
                    r += 1;
                }
                if let Some(w) = j.window_days {
                    let min_ev = i64::from(t) - i64::from(w);
                    while l < r && i64::from(evs[l].0) < min_ev {
                        l += 1;
                    }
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
