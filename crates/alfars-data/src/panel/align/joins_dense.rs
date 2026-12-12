//! Rayon-parallel dense 2D join index & worker fast paths (L1).
//!
//! Dispatches eligible `StaticJoin`, Parquet `TableJoin`, `IntervalJoin`, and `EventCountJoin`
//! specs onto `crate::pit_joins` zero-hash O(N) scatter-gather kernels.

use std::collections::HashSet;
use std::fs::File;

use ahash::AHashMap;
use arrow::array::Array;
use chrono::{Duration, NaiveDate};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use super::pit_kernels::{
    pit_event_count_join_dense, pit_interval_join_dense, pit_table_join_parquet,
};
use crate::DataError;

use super::common::{
    apply_join_filter, dedup_preserve, map_event_date_to_cal_pos, merge_sorted_unique,
    resolve_sym_col, resolve_value_col_mapping,
};
use crate::panel::dataspec::spec::{IntervalJoin, JoinSpec};
use crate::panel::dataspec::table::{ColumnData, DataTable, naive_date_to_epoch_days};
use crate::storage::io::{load_table_raw, resolve_table_source_files};

const MAX_DENSE_GRID_CELLS: usize = 25_000_000;
const DENSE_ROW_THRESHOLD: usize = 50_000;

/// Shared `(symbol_id, date_id)` dense 2D index for Rayon-parallel O(N) PIT joins.
pub(super) struct DenseJoinIndex {
    pub(super) h: usize,
    pub(super) n_s: usize,
    pub(super) n_d: usize,
    pub(super) u_syms: Vec<String>,
    pub(super) sym_map: AHashMap<String, u32>,
    pub(super) u_dts_i32: Vec<i32>,
    pub(super) base_sid: Vec<Option<u32>>,
    pub(super) l_idx: Vec<i64>,
    pub(super) primary_min_dt: Option<NaiveDate>,
    pub(super) key_col: String,
    pub(super) date_col: String,
}

impl DenseJoinIndex {
    pub(super) fn try_build(
        table: &DataTable,
        key_col: &str,
        date_col: &str,
        primary_dates: &(Vec<i32>, Vec<u8>),
        primary_min_dt: Option<NaiveDate>,
    ) -> Option<Self> {
        let h = table.num_rows();
        if h < DENSE_ROW_THRESHOLD {
            return None;
        }
        let key_arr = table.column(key_col)?.to_str_array();
        let mut sym_set: HashSet<&str> = HashSet::new();
        for i in 0..h {
            if !key_arr.is_null(i) {
                sym_set.insert(key_arr.value(i));
            }
        }
        let mut u_syms: Vec<String> = sym_set.into_iter().map(str::to_string).collect();
        u_syms.sort();
        let n_s = u_syms.len();

        let (dt_vals, dt_valid) = primary_dates;
        let mut u_dts_i32: Vec<i32> = Vec::new();
        for i in 0..h {
            if dt_valid[i] != 0 {
                u_dts_i32.push(dt_vals[i]);
            }
        }
        u_dts_i32.sort_unstable();
        u_dts_i32.dedup();
        let n_d = u_dts_i32.len();

        if n_s == 0 || n_d == 0 || n_s.saturating_mul(n_d) > MAX_DENSE_GRID_CELLS {
            return None;
        }

        let mut sym_map: AHashMap<String, u32> = AHashMap::with_capacity(n_s);
        for (i, s) in u_syms.iter().enumerate() {
            sym_map.insert(s.clone(), i as u32);
        }

        let sentinel = (n_s * n_d) as i64;
        let mut base_sid = Vec::with_capacity(h);
        let mut l_idx = Vec::with_capacity(h);
        for i in 0..h {
            let sid = if key_arr.is_null(i) {
                None
            } else {
                sym_map.get(key_arr.value(i)).copied()
            };
            base_sid.push(sid);
            if let Some(s) = sid
                && dt_valid[i] != 0
                && let Ok(d_pos) = u_dts_i32.binary_search(&dt_vals[i])
            {
                l_idx.push((s as usize * n_d + d_pos) as i64);
            } else {
                l_idx.push(sentinel);
            }
        }

        Some(Self {
            h,
            n_s,
            n_d,
            u_syms,
            sym_map,
            u_dts_i32,
            base_sid,
            l_idx,
            primary_min_dt,
            key_col: key_col.to_string(),
            date_col: date_col.to_string(),
        })
    }
}

pub(super) fn is_dense_join_candidate(
    join: &JoinSpec,
    key_col: &str,
    date_col: &str,
    existing_cols: &HashSet<String>,
) -> bool {
    match join {
        JoinSpec::Static(j) => {
            let left_key = if existing_cols.contains(&j.on) {
                j.on.as_str()
            } else {
                key_col
            };
            left_key == key_col
        }
        JoinSpec::Table(j) => {
            if j.filter.is_some() || j.on.len() != 2 || !j.source.source.is_file_backed() {
                return false;
            }
            let lks: HashSet<&str> =
                j.on.iter()
                    .map(|k| {
                        if existing_cols.contains(k) {
                            k.as_str()
                        } else if k == "ts_code" || k == "symbol" {
                            key_col
                        } else {
                            date_col
                        }
                    })
                    .collect();
            lks.len() == 2 && lks.contains(key_col) && lks.contains(date_col)
        }
        JoinSpec::Interval(j) => {
            if j.ann_date.is_some() || j.fields.as_ref().is_some_and(|f| !f.is_empty()) {
                return false;
            }
            let (eff_left, _) = j.effective_keys(key_col);
            let left_by = if j.left_on.is_some() || existing_cols.contains(eff_left) {
                eff_left
            } else {
                key_col
            };
            left_by == key_col && existing_cols.contains(left_by)
        }
        JoinSpec::EventCount(j) => {
            let (eff_left, _) = j.effective_keys(key_col);
            let left_by = if j.left_on.is_some() || existing_cols.contains(eff_left) {
                eff_left
            } else {
                key_col
            };
            left_by == key_col && existing_cols.contains(left_by)
        }
        JoinSpec::Asof(_)
        | JoinSpec::DateAsof(_)
        | JoinSpec::EventTrigger(_)
        | JoinSpec::EventAgg(_)
        | JoinSpec::FundamentalAsof(_)
        | JoinSpec::EventState(_)
        | JoinSpec::IntradayRollup(_)
        | JoinSpec::FuturesRoll(_)
        | JoinSpec::OptionSurface(_) => false,
    }
}

pub(super) fn run_dense_join_worker(
    join: &JoinSpec,
    idx: &DenseJoinIndex,
    cutoff: Option<NaiveDate>,
    cal_i32: &[i32],
) -> Result<Option<Vec<(String, ColumnData)>>, DataError> {
    match join {
        JoinSpec::Static(j) => {
            let src = load_table_raw(&j.source, None, None, None, None, None)?;
            let src = apply_join_filter(src, j.filter.as_deref())?;
            if src.is_empty() {
                return Ok(Some(Vec::new()));
            }
            let right_key = resolve_sym_col(&src, &j.on);
            let val_map =
                resolve_value_col_mapping(&src, &[&right_key], j.fields.as_deref(), &j.aliases)?;
            if val_map.is_empty() {
                return Ok(Some(Vec::new()));
            }
            let rk_arr = src
                .column(&right_key)
                .ok_or_else(|| DataError::Contract {
                    detail: format!("StaticJoin right key {right_key:?} not found"),
                })?
                .to_str_array();
            let mut sym_to_src: Vec<Option<usize>> = vec![None; idx.n_s];
            for r in 0..src.num_rows() {
                if !rk_arr.is_null(r)
                    && let Some(&sid) = idx.sym_map.get(rk_arr.value(r))
                {
                    sym_to_src[sid as usize] = Some(r);
                }
            }
            let row_matches: Vec<Option<usize>> = idx
                .base_sid
                .iter()
                .map(|opt_s| opt_s.and_then(|s| sym_to_src[s as usize]))
                .collect();
            let mut out = Vec::with_capacity(val_map.len());
            for (phys, out_name) in val_map {
                let col = src
                    .column(&phys)
                    .ok_or_else(|| DataError::Contract {
                        detail: format!("StaticJoin value column {phys:?} not found"),
                    })?
                    .take_opt(&row_matches);
                out.push((out_name, col));
            }
            Ok(Some(out))
        }
        JoinSpec::Table(j) => {
            if !j.source.source.is_file_backed() {
                return Ok(None);
            }
            let resolved = resolve_table_source_files(
                &j.source,
                cutoff,
                idx.primary_min_dt,
                j.source.partition_keys.as_deref(),
                Some(idx.date_col.as_str()),
                false,
            )?;
            if resolved.files.is_empty() {
                return Ok(Some(Vec::new()));
            }
            let mut sym_cands: Vec<String> = vec![
                idx.key_col.clone(),
                "ts_code".into(),
                "symbol".into(),
                "code".into(),
            ];
            let mut date_cands: Vec<String> =
                vec![idx.date_col.clone(), "trade_date".into(), "date".into()];
            for k in &j.on {
                if k == &idx.date_col || k == "trade_date" || k == "date" {
                    if !date_cands.contains(k) {
                        date_cands.insert(0, k.clone());
                    }
                } else if !sym_cands.contains(k) {
                    sym_cands.insert(0, k.clone());
                }
            }
            dedup_preserve(&mut sym_cands);
            dedup_preserve(&mut date_cands);

            let phys_cols: Vec<String> = match &j.fields {
                Some(fs) => fs.clone(),
                None => {
                    let key_set: HashSet<&str> = sym_cands
                        .iter()
                        .chain(date_cands.iter())
                        .map(String::as_str)
                        .collect();
                    let mut cols: Vec<String> = Vec::new();
                    let mut seen: HashSet<String> = HashSet::new();
                    for path in &resolved.files {
                        let f = File::open(path).map_err(|e| DataError::Storage {
                            stage: "dataspec.joins".into(),
                            reason: format!("open parquet {}: {e}", path.display()),
                        })?;
                        let b = ParquetRecordBatchReaderBuilder::try_new(f).map_err(|e| {
                            DataError::Storage {
                                stage: "dataspec.joins".into(),
                                reason: format!("read schema {}: {e}", path.display()),
                            }
                        })?;
                        for fld in b.schema().fields() {
                            let nm = fld.name();
                            if !key_set.contains(nm.as_str()) && seen.insert(nm.clone()) {
                                cols.push(nm.clone());
                            }
                        }
                    }
                    cols
                }
            };
            if phys_cols.is_empty() {
                return if j.fields.is_some() {
                    Ok(Some(Vec::new()))
                } else {
                    Ok(None)
                };
            }
            let Some(dense_cols) = pit_table_join_parquet(
                &resolved.files,
                &sym_cands,
                &date_cands,
                &phys_cols,
                &idx.u_syms,
                &idx.u_dts_i32,
                &idx.l_idx,
            )?
            else {
                return Ok(None);
            };
            let mut out = Vec::with_capacity(dense_cols.len());
            for dc in dense_cols {
                let out_name = j.aliases.get(&dc.name).cloned().unwrap_or(dc.name);
                out.push((out_name, ColumnData::f64_nullable(dc.values, dc.valid)));
            }
            Ok(Some(out))
        }
        JoinSpec::Interval(j) => {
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
                return Ok(Some(vec![(
                    j.alias.clone(),
                    ColumnData::f64_non_null(vec![0.0; idx.h]),
                )]));
            }
            let (sids, i0s, i1s) = prepare_dense_intervals(&src, j, cutoff, idx)?;
            if sids.is_empty() {
                return Ok(Some(vec![(
                    j.alias.clone(),
                    ColumnData::f64_non_null(vec![0.0; idx.h]),
                )]));
            }
            let out = pit_interval_join_dense(idx.n_s, idx.n_d, &idx.l_idx, &sids, &i0s, &i1s)?;
            Ok(Some(vec![(j.alias.clone(), ColumnData::f64_non_null(out))]))
        }
        JoinSpec::EventCount(j) => {
            if j.window_td == 0 {
                return Ok(Some(vec![(
                    j.alias.clone(),
                    ColumnData::f64_non_null(vec![0.0; idx.h]),
                )]));
            }
            let ev_min_date = idx
                .primary_min_dt
                .map(|d| d - Duration::days((j.window_td as f64 * 1.55) as i64 + 45));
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
                return Ok(Some(vec![(
                    j.alias.clone(),
                    ColumnData::f64_non_null(vec![0.0; idx.h]),
                )]));
            }
            let (_, right_by) = j.effective_keys(&idx.key_col);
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
            let all_cal = merge_sorted_unique(cal_i32, &idx.u_dts_i32);
            if all_cal.is_empty() {
                return Ok(Some(vec![(
                    j.alias.clone(),
                    ColumnData::f64_non_null(vec![0.0; idx.h]),
                )]));
            }
            let d_pos: Vec<i64> = idx
                .u_dts_i32
                .iter()
                .map(|&d| all_cal.partition_point(|&c| c < d) as i64)
                .collect();

            let mut ev_sids = Vec::new();
            let mut ev_pos = Vec::new();
            for r in 0..src.num_rows() {
                if ev_valid[r] == 0 || by_arr.is_null(r) {
                    continue;
                }
                let ed = ev_days[r];
                if cutoff_day.is_some_and(|c| ed > c) {
                    continue;
                }
                let Some(&sid) = idx.sym_map.get(by_arr.value(r)) else {
                    continue;
                };
                if let Some(pos) = map_event_date_to_cal_pos(&all_cal, ed) {
                    ev_sids.push(sid);
                    ev_pos.push(pos);
                }
            }
            if ev_sids.is_empty() {
                return Ok(Some(vec![(
                    j.alias.clone(),
                    ColumnData::f64_non_null(vec![0.0; idx.h]),
                )]));
            }
            match pit_event_count_join_dense(
                idx.n_s,
                idx.n_d,
                &idx.l_idx,
                &ev_sids,
                &ev_pos,
                &d_pos,
                j.window_td,
            ) {
                Ok(out) => Ok(Some(vec![(j.alias.clone(), ColumnData::f64_non_null(out))])),
                Err(_) => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

type DenseIntervals = (Vec<u32>, Vec<i64>, Vec<i64>);

fn prepare_dense_intervals(
    src: &DataTable,
    j: &IntervalJoin,
    cutoff: Option<NaiveDate>,
    idx: &DenseJoinIndex,
) -> Result<DenseIntervals, DataError> {
    let (_, right_by) = j.effective_keys(&idx.key_col);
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
    let cutoff_day = cutoff.map(naive_date_to_epoch_days);
    let open_end =
        naive_date_to_epoch_days(NaiveDate::from_ymd_opt(9999, 12, 31).unwrap_or(NaiveDate::MAX));

    let mut sids = Vec::new();
    let mut i0s = Vec::new();
    let mut i1s = Vec::new();
    for r in 0..src.num_rows() {
        if s_valid[r] == 0 || by_arr.is_null(r) {
            continue;
        }
        let sd = s_days[r];
        if cutoff_day.is_some_and(|c| sd > c) {
            continue;
        }
        let Some(&sid) = idx.sym_map.get(by_arr.value(r)) else {
            continue;
        };
        let ed = if e_valid[r] != 0 && cutoff_day.is_none_or(|c| e_days[r] <= c) {
            e_days[r]
        } else {
            open_end
        };
        let i0 = idx.u_dts_i32.partition_point(|&d| d < sd) as i64;
        let i1 = idx.u_dts_i32.partition_point(|&d| d <= ed) as i64;
        sids.push(sid);
        i0s.push(i0);
        i1s.push(i1);
    }
    Ok((sids, i0s, i1s))
}
