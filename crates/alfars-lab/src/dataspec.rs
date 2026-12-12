//! Pure-Rust Stage-1 `DataSpec` + `ForeignAsset` orchestration and direct in-memory
//! `AlfarsLab` construction (L3, zero PyO3, zero temporary Parquet/TOML files).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::Array;
use chrono::NaiveDate;

use alfars_audit::{AuditEngine, SignerHandle};
use alfars_core::ids::{DataVersion, DatasetHandle, SchemaVersion, StorageHandle};
use alfars_core::time::{Clock, Date, DateRange, SystemClock, Timestamp};
use alfars_data::panel::dataspec::{
    AssembledDataSpec, ColumnData, DataSpec, DataTable, ForeignAsset, InMemoryEnvMeta,
    InMemoryEnvOptions, Stage1Output, TableSource, apply_post_derived_and_finalize,
    assemble_in_memory_env, assemble_stage1_primary, collect_universe_chain_exprs,
    compute_dataspec_cache_key, compute_foreign_warmup_start, compute_safe_primary_min_date,
    foreign_asset_needs_full_market, left_join_sidecar_table, load_cached_table, load_table_raw,
    naive_date_to_epoch_days, normalize_path, parse_date_str, read_cached_view,
    slim_source_columns, write_cached_view_atomic,
};
use alfars_data::panel::dense::EphemeralChannel;
use alfars_data::{DataError, DataPool};
use alfars_persistence::PersistenceStore;

use crate::ephemeral_eval::{EphemeralUniverseSpec, eval_and_project_ephemeral_with_calendar};
use crate::{AlfarsLab, LabError};

/// Zero-dependency ASCII byte scanner equivalent to `\b(?:cs_|group_)[a-zA-Z0-9_]*\s*\(`.
fn has_cs_or_group_op(expr: &str) -> bool {
    let bytes = expr.as_bytes();
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut i = 0usize;
    while i < bytes.len() {
        let at_word_start = i == 0 || !is_ident(bytes[i - 1]);
        if at_word_start {
            let prefix_len = if bytes[i..].starts_with(b"cs_") {
                3
            } else if bytes[i..].starts_with(b"group_") {
                6
            } else {
                0
            };
            if prefix_len > 0 {
                let mut j = i + prefix_len;
                while j < bytes.len() && is_ident(bytes[j]) {
                    j += 1;
                }
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'(' {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn data_err(e: DataError) -> LabError {
    match e {
        DataError::Contract { detail } => LabError::Internal(detail),
        DataError::VisibilityBreach { reason } => LabError::Lookahead { detail: reason },
        other => LabError::Internal(format!("{other:?}")),
    }
}

/// Convert a civil `NaiveDate` to A-07 Date-cutoff `Timestamp` (next day 00:00:00 UTC),
/// matching `Lab.set_cutoff(date)` semantics identically.
pub fn cutoff_date_to_timestamp(d: NaiveDate) -> Timestamp {
    let next_epoch_days = (naive_date_to_epoch_days(d) as i64) + 1;
    let micros = (next_epoch_days.max(0) as u64) * 86_400 * 1_000_000;
    Timestamp::from_micros(micros)
}

/// Convert a `NaiveDate` to `alfars_core::time::Date`.
pub fn naive_date_to_core_date(d: NaiveDate) -> Date {
    Date::from_days(naive_date_to_epoch_days(d).max(0) as u32)
}

// ---------------------------------------------------------------------------
// Step 8: Pure-Rust ForeignAsset Ephemeral Panel Evaluation & Projection
// ---------------------------------------------------------------------------

struct FloatChannelBuf {
    names: Vec<String>,
    values: Vec<f64>,
}

struct CategoryChannelBuf {
    names: Vec<String>,
    labels: Vec<String>,
    codes: Vec<i32>,
}

#[allow(clippy::too_many_arguments)]
fn run_ephemeral_tier(
    src_table: &DataTable,
    cols: &[String],
    key_col: &str,
    date_col: &str,
    spec: &DataSpec,
    panel_dates_i32: &[i32],
    symbols: &[String],
    p_date_idx: &[i32],
    parent_fk_arr: &arrow::array::StringArray,
    req_univs: &[String],
    fields: &[(String, String)],
    ns: &str,
    market: &str,
    row_date_idx_pre: Option<&[i32]>,
    calendar_days: Option<Arc<[i32]>>,
) -> Result<Vec<(String, ColumnData)>, LabError> {
    let h_parent = parent_fk_arr.len();
    if src_table.is_empty() || symbols.is_empty() {
        let null_col =
            ColumnData::full_null(alfars_data::panel::dataspec::ColumnKind::F64, h_parent);
        let mut out = Vec::with_capacity(req_univs.len() + fields.len() * 2);
        for u_name in req_univs {
            out.push((format!("__fa_univ__{ns}__{u_name}"), null_col.clone()));
        }
        for (alias, _) in fields {
            out.push((alias.clone(), null_col.clone()));
            out.push((format!("__fa__{ns}__{alias}"), null_col.clone()));
        }
        return Ok(out);
    }

    let row_date_idx_owned: Vec<i32>;
    let row_date_idx: &[i32] = if let Some(pre) = row_date_idx_pre {
        pre
    } else {
        let (days, valid) = src_table
            .column(date_col)
            .ok_or_else(|| {
                LabError::Internal(format!(
                    "ForeignAsset {ns:?} missing date column {date_col:?}"
                ))
            })?
            .to_date32();
        let mut idx = Vec::with_capacity(days.len());
        for i in 0..days.len() {
            if valid[i] == 0 {
                idx.push(-1);
            } else {
                match panel_dates_i32.binary_search(&days[i]) {
                    Ok(pos) => idx.push(pos as i32),
                    Err(_) => idx.push(-1),
                }
            }
        }
        row_date_idx_owned = idx;
        &row_date_idx_owned
    };

    let mut sym_to_idx: HashMap<&str, i32> = HashMap::with_capacity(symbols.len());
    for (i, s) in symbols.iter().enumerate() {
        sym_to_idx.insert(s.as_str(), i as i32);
    }

    let src_key_arr = src_table
        .column(key_col)
        .ok_or_else(|| {
            LabError::Internal(format!(
                "ForeignAsset {ns:?} missing key column {key_col:?}"
            ))
        })?
        .to_str_array();
    let mut row_sym_idx = Vec::with_capacity(src_key_arr.len());
    for i in 0..src_key_arr.len() {
        if src_key_arr.is_null(i) {
            row_sym_idx.push(-1);
        } else {
            row_sym_idx.push(sym_to_idx.get(src_key_arr.value(i)).copied().unwrap_or(-1));
        }
    }

    let mut parent_sym_idx = Vec::with_capacity(h_parent);
    for i in 0..h_parent {
        if parent_fk_arr.is_null(i) {
            parent_sym_idx.push(-1);
        } else {
            parent_sym_idx.push(
                sym_to_idx
                    .get(parent_fk_arr.value(i))
                    .copied()
                    .unwrap_or(-1),
            );
        }
    }

    let mut float_bufs: Vec<FloatChannelBuf> = Vec::new();
    let mut cat_bufs: Vec<CategoryChannelBuf> = Vec::new();
    let mut added_names: HashSet<String> = HashSet::new();

    for phys in cols {
        if phys == key_col || phys == date_col {
            continue;
        }
        let canon = spec
            .rename
            .get(phys)
            .cloned()
            .unwrap_or_else(|| phys.clone());
        let mut ch_names = vec![canon];
        if let Some(al) = spec.aliases.get(phys)
            && !ch_names.contains(al)
        {
            ch_names.push(al.clone());
        }
        ch_names.retain(|nm| {
            !matches!(nm.as_str(), "symbol" | "trade_date" | "date") && !added_names.contains(nm)
        });
        if ch_names.is_empty() {
            continue;
        }
        let Some(col) = src_table.column(phys) else {
            continue;
        };
        match col {
            ColumnData::F64 { values, .. } => {
                // ColumnData::F64 invariant: null positions already hold f64::NAN
                for nm in &ch_names {
                    added_names.insert(nm.clone());
                }
                float_bufs.push(FloatChannelBuf {
                    names: ch_names,
                    values: values.clone(),
                });
            }
            ColumnData::I64 { values, valid } => {
                let mut out = Vec::with_capacity(values.len());
                for i in 0..values.len() {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        out.push(f64::NAN);
                    } else {
                        out.push(values[i] as f64);
                    }
                }
                for nm in &ch_names {
                    added_names.insert(nm.clone());
                }
                float_bufs.push(FloatChannelBuf {
                    names: ch_names,
                    values: out,
                });
            }
            ColumnData::Bool { values, valid } => {
                let mut out = Vec::with_capacity(values.len());
                for i in 0..values.len() {
                    if valid.as_ref().is_some_and(|m| m[i] == 0) {
                        out.push(f64::NAN);
                    } else {
                        out.push(if values[i] != 0 { 1.0 } else { 0.0 });
                    }
                }
                for nm in &ch_names {
                    added_names.insert(nm.clone());
                }
                float_bufs.push(FloatChannelBuf {
                    names: ch_names,
                    values: out,
                });
            }
            ColumnData::Str(_) | ColumnData::Date32 { .. } => {
                let s_arr = col.to_str_array();
                let mut uniq: BTreeSet<&str> = BTreeSet::new();
                for i in 0..s_arr.len() {
                    if !s_arr.is_null(i) {
                        uniq.insert(s_arr.value(i));
                    }
                }
                let labels: Vec<String> = uniq.into_iter().map(str::to_string).collect();
                let mut lbl_map: HashMap<&str, i32> = HashMap::with_capacity(labels.len());
                for (idx, l) in labels.iter().enumerate() {
                    lbl_map.insert(l.as_str(), idx as i32);
                }
                let mut codes = Vec::with_capacity(s_arr.len());
                for i in 0..s_arr.len() {
                    if s_arr.is_null(i) {
                        codes.push(-1);
                    } else {
                        codes.push(lbl_map.get(s_arr.value(i)).copied().unwrap_or(-1));
                    }
                }
                for nm in &ch_names {
                    added_names.insert(nm.clone());
                }
                cat_bufs.push(CategoryChannelBuf {
                    names: ch_names,
                    labels,
                    codes,
                });
            }
        }
    }

    let mut channels: Vec<EphemeralChannel<'_>> = Vec::new();
    for fb in &float_bufs {
        for nm in &fb.names {
            channels.push(EphemeralChannel::Float {
                name: nm.as_str(),
                values: fb.values.as_slice(),
            });
        }
    }
    for cb in &cat_bufs {
        for nm in &cb.names {
            channels.push(EphemeralChannel::Category {
                name: nm.as_str(),
                labels: cb.labels.as_slice(),
                codes: cb.codes.as_slice(),
            });
        }
    }

    let univ_specs: Vec<EphemeralUniverseSpec> = spec
        .universes
        .iter()
        .map(|u| EphemeralUniverseSpec {
            name: u.name.clone(),
            expr: u.expr.clone(),
            parent: u.parent.clone(),
        })
        .collect();

    let eval_res = eval_and_project_ephemeral_with_calendar(
        panel_dates_i32,
        symbols,
        row_date_idx,
        &row_sym_idx,
        &channels,
        true,
        market,
        &univ_specs,
        req_univs,
        fields,
        p_date_idx,
        &parent_sym_idx,
        calendar_days,
    )?;

    let mut out: Vec<(String, ColumnData)> = Vec::with_capacity(
        eval_res.projected_universes.len() + eval_res.projected_fields.len() * 2,
    );

    for (u_name, vals) in eval_res.projected_universes {
        let valid: Vec<u8> = vals.iter().map(|v| u8::from(!v.is_nan())).collect();
        out.push((
            format!("__fa_univ__{ns}__{u_name}"),
            ColumnData::f64_nullable(vals, valid),
        ));
    }
    for (alias, vals) in eval_res.projected_fields {
        let valid: Vec<u8> = vals.iter().map(|v| u8::from(!v.is_nan())).collect();
        let col = ColumnData::f64_nullable(vals, valid);
        out.push((alias.clone(), col.clone()));
        out.push((format!("__fa__{ns}__{alias}"), col));
    }

    Ok(out)
}

/// Evaluate all declared `ForeignAsset` sources on their full-history / full-market
/// axes under the exact same `cutoff` and project fields + universes onto `stage1.table`.
///
/// Uses two-tier concurrent execution (`std::thread::scope`) when cross-sectional ops
/// require full-market evaluation alongside FK-prunable time-series fields — 100% pure
/// Rust in memory with zero temporary Parquet/TOML files and zero Python round-trips.
pub fn evaluate_and_project_foreign_assets(
    stage1: &mut Stage1Output,
    foreign_assets: &BTreeMap<String, ForeignAsset>,
    cutoff: Option<NaiveDate>,
    market: &str,
    scope: &str,
) -> Result<(), LabError> {
    if stage1.table.is_empty() || foreign_assets.is_empty() {
        return Ok(());
    }

    let parent_min_date: Option<NaiveDate> = stage1
        .parsed_dates
        .0
        .iter()
        .zip(stage1.parsed_dates.1.iter())
        .filter_map(|(&d, &m)| (m != 0).then_some(d))
        .min()
        .and_then(alfars_data::panel::dataspec::epoch_days_to_naive_date);

    for (ns, fa) in foreign_assets {
        let fk_col = &fa.foreign_key;
        let fk_arr = stage1
            .table
            .column(fk_col)
            .ok_or_else(|| {
                LabError::Internal(format!(
                    "ForeignAsset {ns:?} foreign_key {fk_col:?} not found in parent columns {:?}",
                    stage1.table.column_names()
                ))
            })?
            .to_str_array();

        let mut needed_fk_set: BTreeSet<String> = BTreeSet::new();
        for i in 0..fk_arr.len() {
            if !fk_arr.is_null(i) {
                needed_fk_set.insert(fk_arr.value(i).to_string());
            }
        }
        let needed_fk_syms: Vec<String> = needed_fk_set.iter().cloned().collect();

        let needs_full = foreign_asset_needs_full_market(fa);
        let mut src_spec = (*fa.data).clone();
        if !needs_full && src_spec.symbols.is_none() && !needed_fk_syms.is_empty() {
            src_spec.symbols = Some(needed_fk_syms.clone());
        }

        let src_warmup_start =
            compute_foreign_warmup_start(fa, parent_min_date, cutoff).map_err(data_err)?;

        let (src_assembled, src_full_calendar_dates) = assemble_data_spec_with_full_calendar(
            &src_spec,
            cutoff,
            src_warmup_start,
            market,
            scope,
        )?;
        if src_assembled.avail_dates.is_empty() || src_assembled.table.is_empty() {
            continue;
        }

        let src_key_col = if src_assembled.table.has_column(&fa.target_key) {
            fa.target_key.clone()
        } else {
            src_spec.primary.key.clone()
        };
        let src_date_col = src_spec.primary.date_col.clone();

        // Build canonical Rust trading-date grid matching BoundCalendar::trading_dates_between
        let eff_start_dt = src_assembled
            .avail_dates
            .first()
            .and_then(|s| parse_date_str(s))
            .ok_or_else(|| {
                LabError::Internal(format!(
                    "invalid ForeignAsset start date {:?}",
                    src_assembled.avail_dates.first()
                ))
            })?;
        let mut eff_end_dt = src_assembled
            .avail_dates
            .last()
            .and_then(|s| parse_date_str(s))
            .ok_or_else(|| {
                LabError::Internal(format!(
                    "invalid ForeignAsset end date {:?}",
                    src_assembled.avail_dates.last()
                ))
            })?;
        if let Some(c) = cutoff
            && c < eff_end_dt
        {
            eff_end_dt = c;
        }

        let grid_dates: Vec<NaiveDate> =
            if src_spec.calendar.is_some() && !src_assembled.calendar_dates.is_empty() {
                src_assembled
                    .calendar_dates
                    .iter()
                    .copied()
                    .filter(|&d| d >= eff_start_dt && d <= eff_end_dt)
                    .collect()
            } else {
                src_assembled
                    .avail_dates
                    .iter()
                    .filter_map(|s| parse_date_str(s))
                    .filter(|&d| d <= eff_end_dt)
                    .collect()
            };
        if grid_dates.is_empty() {
            continue;
        }
        let src_cal_source = if !src_full_calendar_dates.is_empty() {
            src_full_calendar_dates.as_slice()
        } else {
            src_assembled.calendar_dates.as_slice()
        };
        let src_calendar_days: Option<Arc<[i32]>> = if !src_cal_source.is_empty() {
            let mut days: Vec<i32> = src_cal_source
                .iter()
                .map(|&d| naive_date_to_epoch_days(d))
                .collect();
            days.sort_unstable();
            days.dedup();
            Some(Arc::from(days.into_boxed_slice()))
        } else {
            None
        };
        let panel_dates_i32: Vec<i32> = grid_dates
            .iter()
            .map(|&d| naive_date_to_epoch_days(d))
            .collect();

        let p_date_idx: Vec<i32> = stage1
            .parsed_dates
            .0
            .iter()
            .zip(stage1.parsed_dates.1.iter())
            .map(|(&d, &m)| {
                if m == 0 {
                    -1
                } else {
                    panel_dates_i32
                        .binary_search(&d)
                        .map(|p| p as i32)
                        .unwrap_or(-1)
                }
            })
            .collect();

        let all_fields: Vec<(String, String)> = fa.project_fields.clone().unwrap_or_default();
        let cs_fields: Vec<(String, String)> = all_fields
            .iter()
            .filter(|(_, e)| has_cs_or_group_op(e))
            .cloned()
            .collect();
        let ts_fields: Vec<(String, String)> = all_fields
            .iter()
            .filter(|(_, e)| !has_cs_or_group_op(e))
            .cloned()
            .collect();
        let req_univs: Vec<String> = fa.project_universes.clone().unwrap_or_default();
        let univ_exprs = collect_universe_chain_exprs(&src_spec.universes, &req_univs);

        let src_syms = &src_assembled.avail_symbols;
        let use_two_tier = needs_full
            && !ts_fields.is_empty()
            && !needed_fk_syms.is_empty()
            && needed_fk_syms.len() < ((src_syms.len() as f64) * 0.65) as usize
            && (!req_univs.is_empty() || !cs_fields.is_empty());

        let src_col_names = src_assembled.table.column_names();

        let projected_cols: Vec<(String, ColumnData)> = if use_two_tier {
            let mut full_exprs = univ_exprs.clone();
            full_exprs.extend(cs_fields.iter().map(|(_, e)| e.clone()));
            let full_cols = slim_source_columns(
                &src_col_names,
                &src_key_col,
                &src_date_col,
                &full_exprs,
                &src_spec,
            );
            let ts_exprs: Vec<String> = ts_fields.iter().map(|(_, e)| e.clone()).collect();
            let ts_cols = slim_source_columns(
                &src_col_names,
                &src_key_col,
                &src_date_col,
                &ts_exprs,
                &src_spec,
            );

            // Precompute full-table row_date_idx once
            let (s_days, s_valid) = src_assembled
                .table
                .column(&src_date_col)
                .ok_or_else(|| {
                    LabError::Internal(format!(
                        "ForeignAsset {ns:?} missing date column {src_date_col:?}"
                    ))
                })?
                .to_date32();
            let full_row_date_idx: Vec<i32> = s_days
                .iter()
                .zip(s_valid.iter())
                .map(|(&d, &m)| {
                    if m == 0 {
                        -1
                    } else {
                        panel_dates_i32
                            .binary_search(&d)
                            .map(|p| p as i32)
                            .unwrap_or(-1)
                    }
                })
                .collect();

            let src_sym_set: HashSet<&str> = src_syms.iter().map(String::as_str).collect();
            let fk_syms_present: Vec<String> = needed_fk_syms
                .iter()
                .filter(|s| src_sym_set.contains(s.as_str()))
                .cloned()
                .collect();
            let fk_present_set: HashSet<&str> =
                fk_syms_present.iter().map(String::as_str).collect();

            let src_key_arr = src_assembled
                .table
                .column(&src_key_col)
                .ok_or_else(|| {
                    LabError::Internal(format!(
                        "ForeignAsset {ns:?} missing key column {src_key_col:?}"
                    ))
                })?
                .to_str_array();
            let fk_keep: Vec<bool> = (0..src_assembled.table.num_rows())
                .map(|i| !src_key_arr.is_null(i) && fk_present_set.contains(src_key_arr.value(i)))
                .collect();
            let fk_sub = src_assembled.table.select(&ts_cols).map_err(data_err)?;
            let fk_table = fk_sub.filter_mask(&fk_keep);

            let (res_full, res_fk) = std::thread::scope(|s| {
                let h_full = s.spawn(|| {
                    run_ephemeral_tier(
                        &src_assembled.table,
                        &full_cols,
                        &src_key_col,
                        &src_date_col,
                        &src_spec,
                        &panel_dates_i32,
                        src_syms,
                        &p_date_idx,
                        &fk_arr,
                        &req_univs,
                        &cs_fields,
                        ns,
                        market,
                        Some(&full_row_date_idx),
                        src_calendar_days.clone(),
                    )
                });
                let h_fk = s.spawn(|| {
                    run_ephemeral_tier(
                        &fk_table,
                        &ts_cols,
                        &src_key_col,
                        &src_date_col,
                        &src_spec,
                        &panel_dates_i32,
                        &fk_syms_present,
                        &p_date_idx,
                        &fk_arr,
                        &[],
                        &ts_fields,
                        ns,
                        market,
                        None,
                        src_calendar_days.clone(),
                    )
                });
                let r1 = h_full.join().map_err(|_| {
                    LabError::Internal("ForeignAsset full-tier thread panicked".into())
                })?;
                let r2 = h_fk.join().map_err(|_| {
                    LabError::Internal("ForeignAsset fk-tier thread panicked".into())
                })?;
                Ok::<_, LabError>((r1, r2))
            })?;

            let mut combined = res_full?;
            combined.extend(res_fk?);
            combined
        } else {
            let mut all_exprs: Vec<String> = all_fields.iter().map(|(_, e)| e.clone()).collect();
            all_exprs.extend(univ_exprs);
            let slim_cols = if all_exprs.is_empty() {
                src_col_names
            } else {
                slim_source_columns(
                    &src_col_names,
                    &src_key_col,
                    &src_date_col,
                    &all_exprs,
                    &src_spec,
                )
            };
            run_ephemeral_tier(
                &src_assembled.table,
                &slim_cols,
                &src_key_col,
                &src_date_col,
                &src_spec,
                &panel_dates_i32,
                src_syms,
                &p_date_idx,
                &fk_arr,
                &req_univs,
                &all_fields,
                ns,
                market,
                None,
                src_calendar_days,
            )?
        };

        for (col_name, col_data) in projected_cols {
            stage1
                .table
                .set_column(col_name, col_data)
                .map_err(data_err)?;
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// End-to-End Pure-Rust DataSpec Assembly & Materialization
// ---------------------------------------------------------------------------

fn assemble_data_spec_with_full_calendar(
    spec: &DataSpec,
    cutoff: Option<NaiveDate>,
    warmup_start: Option<NaiveDate>,
    market: &str,
    scope: &str,
) -> Result<(AssembledDataSpec, Vec<NaiveDate>), LabError> {
    let mut stage1 = assemble_stage1_primary(spec, cutoff, warmup_start).map_err(data_err)?;
    if !spec.foreign_assets.is_empty() {
        evaluate_and_project_foreign_assets(
            &mut stage1,
            &spec.foreign_assets,
            cutoff,
            market,
            scope,
        )?;
    }
    let full_calendar_dates = stage1.full_calendar_dates.clone();
    let assembled = apply_post_derived_and_finalize(stage1, spec).map_err(data_err)?;
    Ok((assembled, full_calendar_dates))
}

/// Assemble a full `DataSpec` (Steps 1–8.5 including `ForeignAsset` ephemeral projection
/// and `post_derived`) completely in memory.
pub fn assemble_data_spec(
    spec: &DataSpec,
    cutoff: Option<NaiveDate>,
    warmup_start: Option<NaiveDate>,
    market: &str,
    scope: &str,
) -> Result<AssembledDataSpec, LabError> {
    let (assembled, _) =
        assemble_data_spec_with_full_calendar(spec, cutoff, warmup_start, market, scope)?;
    Ok(assembled)
}

/// Output of `materialize_data_spec`, honoring optional content-addressed `cache_dir`
/// while staying 100% in memory when `cache_dir` is `None`.
#[derive(Debug, Clone)]
pub struct MaterializedDataSpec {
    pub assembled: AssembledDataSpec,
    /// Untruncated static exchange calendar (`AF-082`) shared between Stage-1
    /// `DataSpec.derived`/`post_derived` and Stage-2 Expr DSL `cal_trading_days_between`.
    pub full_calendar_dates: Vec<NaiveDate>,
    pub cache_hit: bool,
    pub cached_parquet_path: Option<PathBuf>,
    pub cached_calendar_path: Option<PathBuf>,
}

/// Materialize a `DataSpec` under physical `cutoff`, reading/writing the content-addressed
/// `cache_dir` atomically when provided, or staying 100% in memory when `cache_dir` is `None`.
pub fn materialize_data_spec(
    spec: &DataSpec,
    cutoff: Option<NaiveDate>,
    warmup_start: Option<NaiveDate>,
    data_range: Option<(NaiveDate, NaiveDate)>,
    cache_dir: Option<&Path>,
    market: &str,
    scope: &str,
) -> Result<MaterializedDataSpec, LabError> {
    if let Some(dir) = cache_dir {
        let primary_min_date = compute_safe_primary_min_date(spec, warmup_start);
        let cache_key =
            compute_dataspec_cache_key(spec, cutoff, warmup_start, data_range, primary_min_date)
                .map_err(data_err)?;
        if let Some((cache_pq, meta)) = read_cached_view(dir, &cache_key).map_err(data_err)? {
            let table = load_cached_table(&cache_pq).map_err(data_err)?;
            let cal_path = meta.calendar_path.as_deref().map(PathBuf::from);
            let calendar_dates: Vec<NaiveDate> = if let Some(ref cp) = cal_path
                && cp.is_file()
            {
                let cal_src = TableSource::new(cp);
                alfars_data::panel::dataspec::load_calendar_dates(&cal_src, cutoff)
                    .map_err(data_err)?
            } else {
                meta.dates
                    .iter()
                    .filter_map(|s| parse_date_str(s))
                    .collect()
            };
            let full_calendar_dates = if let Some(ref cal_src) = spec.calendar {
                alfars_data::panel::dataspec::load_calendar_dates(cal_src, None)
                    .map_err(data_err)?
            } else {
                calendar_dates.clone()
            };
            return Ok(MaterializedDataSpec {
                assembled: AssembledDataSpec {
                    table,
                    avail_dates: meta.dates,
                    avail_symbols: meta.symbols,
                    calendar_dates,
                },
                full_calendar_dates,
                cache_hit: true,
                cached_parquet_path: Some(cache_pq),
                cached_calendar_path: cal_path,
            });
        }

        let (assembled, full_calendar_dates) =
            assemble_data_spec_with_full_calendar(spec, cutoff, warmup_start, market, scope)?;
        let (cache_pq, cal_pq) =
            write_cached_view_atomic(dir, &cache_key, &assembled, spec.calendar.is_some())
                .map_err(data_err)?;
        return Ok(MaterializedDataSpec {
            assembled,
            full_calendar_dates,
            cache_hit: false,
            cached_parquet_path: Some(cache_pq),
            cached_calendar_path: cal_pq,
        });
    }

    let (assembled, full_calendar_dates) =
        assemble_data_spec_with_full_calendar(spec, cutoff, warmup_start, market, scope)?;
    Ok(MaterializedDataSpec {
        assembled,
        full_calendar_dates,
        cache_hit: false,
        cached_parquet_path: None,
        cached_calendar_path: None,
    })
}

// ---------------------------------------------------------------------------
// Direct In-Memory AlfarsLab Construction (ZERO temp view.parquet / lab.toml)
// ---------------------------------------------------------------------------

/// Sidecar specification for upfront left-joins during `from_parquet_direct` / `from_dataframe`.
#[derive(Debug, Clone)]
pub struct SidecarJoinInput {
    pub table: DataTable,
    pub on: Vec<String>,
    pub fields: Option<Vec<String>>,
    pub aliases: Option<BTreeMap<String, String>>,
}

/// Options for direct in-memory `AlfarsLab` construction.
#[derive(Debug, Clone, Default)]
pub struct DirectLabOptions {
    pub env_opts: InMemoryEnvOptions,
    pub data_range: Option<(NaiveDate, NaiveDate)>,
}

/// Metadata retained for in-memory `AlfarsLab` instances (supports `attach` & `audit_truncation`).
pub struct DirectLabBuildResult {
    pub lab: AlfarsLab,
    pub table: Arc<DataTable>,
    pub meta: InMemoryEnvMeta,
}

fn new_bare_lab() -> AlfarsLab {
    let clock: Box<dyn Clock> = Box::new(SystemClock::new());
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(0));
    AlfarsLab::new(
        clock,
        PersistenceStore::new(StorageHandle(0), "env".to_string()),
        audit,
    )
}

fn register_universes_topological(
    lab: &mut AlfarsLab,
    universes: &[alfars_data::panel::dataspec::UniverseSpec],
) -> Result<(), LabError> {
    if universes.is_empty() {
        return Ok(());
    }
    let mut pending: Vec<&alfars_data::panel::dataspec::UniverseSpec> = universes.iter().collect();
    let mut registered: HashSet<String> = HashSet::new();
    while !pending.is_empty() {
        let mut progressed = false;
        let mut next_pending = Vec::new();
        for u in pending {
            let ready = match &u.parent {
                None => true,
                Some(p) => registered.contains(p),
            };
            if ready {
                lab.define_universe_spec(&u.name, &u.expr, u.parent.as_deref())?;
                registered.insert(u.name.clone());
                progressed = true;
            } else {
                next_pending.push(u);
            }
        }
        if !progressed {
            let first = next_pending[0];
            lab.define_universe_spec(&first.name, &first.expr, first.parent.as_deref())?;
            break;
        }
        pending = next_pending;
    }
    Ok(())
}

impl AlfarsLab {
    /// Construct an `AlfarsLab` directly from an in-memory `DataTable` with ZERO disk writes.
    pub fn from_data_table(
        table: DataTable,
        opts: DirectLabOptions,
    ) -> Result<DirectLabBuildResult, LabError> {
        let arc_table = Arc::new(table);
        let (env, meta) =
            assemble_in_memory_env(Arc::clone(&arc_table), &opts.env_opts).map_err(data_err)?;

        let mut lab = new_bare_lab();
        let version = DataVersion {
            dataset: DatasetHandle::new(1),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: format!("mem:{}:{}", env.scope, meta.content_fingerprint),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        lab.bind_data_pool(DataPool::new(version));
        lab.bind_profile(&env.scope, None);
        lab.bind_data_env(env);
        if let Some(ref cal_dates) = opts.env_opts.calendar_dates
            && !cal_dates.is_empty()
        {
            let mut days: Vec<i32> = cal_dates
                .iter()
                .map(|&d| naive_date_to_epoch_days(d))
                .collect();
            days.sort_unstable();
            days.dedup();
            lab.set_static_calendar_days(Some(Arc::from(days.into_boxed_slice())));
        }

        if let Some(c) = opts.env_opts.cutoff {
            lab.set_cutoff(cutoff_date_to_timestamp(c))?;
        }

        // AF-140 / AF-141: Match `from_data_spec_direct` (AF-041) for both `from_dataframe`
        // and `from_parquet`:
        //   - Compute `(first_avail, last_avail)` strictly from post-cutoff available dates.
        //   - AF-140: Clamp weekend/holiday calendar-end `data_range` backward to `last_avail`
        //     when `end <= cutoff && end > last_avail && start <= last_avail`.
        //   - AF-141: When `opts.data_range` is `None`, default to `(first_avail, last_avail)`
        //     and call `lab.set_data_range(...)` so `FactorRun` never fails lazily with N-16.
        let (first_avail, last_avail): (Option<NaiveDate>, Option<NaiveDate>) =
            if let Some(date_col) = arc_table.column(&meta.physical_date_col) {
                let (days, valid) = date_col.to_date32();
                let cutoff_day = opts.env_opts.cutoff.map(naive_date_to_epoch_days);
                let mut min_d: Option<i32> = None;
                let mut max_d: Option<i32> = None;
                for (&d, &m) in days.iter().zip(valid.iter()) {
                    if m == 0 || d < 0 {
                        continue;
                    }
                    if let Some(c) = cutoff_day
                        && d > c
                    {
                        continue;
                    }
                    min_d = Some(min_d.map_or(d, |cur| cur.min(d)));
                    max_d = Some(max_d.map_or(d, |cur| cur.max(d)));
                }
                (
                    min_d.and_then(alfars_data::panel::dataspec::epoch_days_to_naive_date),
                    max_d.and_then(alfars_data::panel::dataspec::epoch_days_to_naive_date),
                )
            } else {
                (None, None)
            };

        let effective_data_range = match opts.data_range {
            Some((start, end)) => {
                let clamped_end = if let Some(last) = last_avail {
                    if opts.env_opts.cutoff.is_none_or(|c| end <= c) && end > last && start <= last
                    {
                        last
                    } else {
                        end
                    }
                } else {
                    end
                };
                Some((start, clamped_end))
            }
            None => match (first_avail, last_avail) {
                (Some(first), Some(last)) => Some((first, last)),
                _ => None,
            },
        };

        if let Some((start, end)) = effective_data_range {
            let dr = DateRange::new(naive_date_to_core_date(start), naive_date_to_core_date(end))
                .ok_or_else(|| {
                LabError::Internal("effective data range is descending".into())
            })?;
            lab.set_data_range(dr)?;
        }

        Ok(DirectLabBuildResult {
            lab,
            table: arc_table,
            meta,
        })
    }

    /// Rebind an existing `AlfarsLab`'s in-memory `DataEnv` directly to a new `DataTable`
    /// (used by `lab.data.attach(...)` with zero disk I/O while preserving cutoff/range/universes/budget).
    pub fn rebind_data_table(
        &mut self,
        table: Arc<DataTable>,
        env_opts: &InMemoryEnvOptions,
    ) -> Result<InMemoryEnvMeta, LabError> {
        self.ensure_open()?;
        let (env, meta) = assemble_in_memory_env(Arc::clone(&table), env_opts).map_err(data_err)?;
        let version = DataVersion {
            dataset: DatasetHandle::new(1),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: format!("mem:{}:{}", env.scope, meta.content_fingerprint),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        self.clear_session_caches();
        self.bind_data_pool(DataPool::new(version));
        self.bind_profile(&env.scope, None);
        self.bind_data_env(env);
        Ok(meta)
    }

    /// Construct an `AlfarsLab` directly from a Parquet file or Hive directory in pure Rust
    /// (with physical `[warmup_start, cutoff]` pruning & optional sidecar left-joins, ZERO temp files).
    pub fn from_parquet_direct(
        path: &Path,
        sidecars: &[SidecarJoinInput],
        partition_keys: Option<Vec<String>>,
        warmup_start: Option<NaiveDate>,
        opts: DirectLabOptions,
    ) -> Result<DirectLabBuildResult, LabError> {
        let resolved = normalize_path(path);
        if !resolved.exists() {
            return Err(LabError::Internal(format!(
                "parquet path does not exist: {}",
                resolved.display()
            )));
        }

        // Determine physical date column override from rename/aliases before loading
        let date_col_override: Option<String> = opts
            .env_opts
            .rename
            .as_ref()
            .and_then(|m| {
                m.iter()
                    .find(|(_, v)| v.as_str() == "trade_date")
                    .map(|(k, _)| k.clone())
            })
            .or_else(|| {
                opts.env_opts.aliases.as_ref().and_then(|m| {
                    m.iter()
                        .find(|(_, v)| v.as_str() == "trade_date")
                        .map(|(k, _)| k.clone())
                })
            });

        let mut src = TableSource::new(&resolved);
        if let Some(pkeys) = partition_keys {
            src.partition_keys = Some(pkeys);
        }

        // Load with physical [warmup_start, cutoff] truncation & Hive partition pruning.
        // Note: if date_col_override is None, probe "trade_date" first and fall back to "date" if needed.
        let cutoff = opts.env_opts.cutoff;
        let mut table = if let Some(ref dc) = date_col_override {
            load_table_raw(&src, cutoff, warmup_start, Some(dc.as_str()), None, None)
                .map_err(data_err)?
        } else {
            // Check whether schema uses "date" instead of "trade_date" when filtering
            let raw = load_table_raw(&src, cutoff, warmup_start, Some("trade_date"), None, None)
                .map_err(data_err)?;
            if !raw.is_empty()
                && !raw.has_column("trade_date")
                && (cutoff.is_some() || warmup_start.is_some())
                && let Some(date_col) = raw.column("date")
            {
                let (days, valid) = date_col.to_date32();
                let lo = warmup_start.map(naive_date_to_epoch_days);
                let hi = cutoff.map(naive_date_to_epoch_days);
                let keep: Vec<bool> = (0..raw.num_rows())
                    .map(|i| {
                        valid[i] != 0
                            && lo.is_none_or(|m| days[i] >= m)
                            && hi.is_none_or(|c| days[i] <= c)
                    })
                    .collect();
                raw.filter_mask(&keep)
            } else {
                raw
            }
        };

        if table.is_empty() {
            return Err(LabError::Internal(format!(
                "parquet load produced 0 rows (path={}, cutoff={cutoff:?}, warmup_start={warmup_start:?})",
                resolved.display()
            )));
        }

        // Apply any upfront sidecar left-joins directly in memory
        for sc in sidecars {
            let (joined, _) = left_join_sidecar_table(
                &table,
                &sc.table,
                &sc.on,
                sc.fields.as_deref(),
                sc.aliases.as_ref(),
            )
            .map_err(data_err)?;
            table = joined;
        }

        Self::from_data_table(table, opts)
    }

    /// Construct an `AlfarsLab` directly from a declarative `DataSpec` completely in memory
    /// (zero temporary `view.parquet`, zero temporary `trade_cal.parquet`, zero temporary `lab.toml`).
    pub fn from_data_spec_direct(
        spec: &DataSpec,
        cutoff: Option<NaiveDate>,
        warmup_start: Option<NaiveDate>,
        data_range: Option<(NaiveDate, NaiveDate)>,
        cache_dir: Option<&Path>,
        market: &str,
        scope: &str,
    ) -> Result<(DirectLabBuildResult, Vec<String>, Vec<String>, bool), LabError> {
        let materialized = materialize_data_spec(
            spec,
            cutoff,
            warmup_start,
            data_range,
            cache_dir,
            market,
            scope,
        )?;
        let avail_dates = materialized.assembled.avail_dates;
        let avail_symbols = materialized.assembled.avail_symbols;
        let calendar_dates = materialized.assembled.calendar_dates;
        let full_calendar_dates = materialized.full_calendar_dates;
        let cache_hit = materialized.cache_hit;

        let mut rename_opt = if spec.rename.is_empty() {
            None
        } else {
            Some(spec.rename.clone())
        };
        let mut eff_aliases: Option<BTreeMap<String, String>> = if spec.aliases.is_empty() {
            None
        } else {
            Some(spec.aliases.clone())
        };
        let has_key_rename = rename_opt
            .as_ref()
            .is_some_and(|m| m.values().any(|v| v.as_str() == "symbol"));
        let has_date_rename = rename_opt
            .as_ref()
            .is_some_and(|m| m.values().any(|v| v.as_str() == "trade_date"));
        // `assemble_in_memory_env` accepts either `rename` or `aliases` (not both);
        // route custom primary key/date_col into `rename` if `rename` is already active.
        if let Some(ref mut rm) = rename_opt {
            if !has_key_rename
                && !matches!(spec.primary.key.as_str(), "ts_code" | "symbol" | "code")
            {
                rm.entry(spec.primary.key.clone())
                    .or_insert_with(|| "symbol".to_string());
            }
            if !has_date_rename && !matches!(spec.primary.date_col.as_str(), "trade_date" | "date")
            {
                rm.entry(spec.primary.date_col.clone())
                    .or_insert_with(|| "trade_date".to_string());
            }
        } else {
            if !matches!(spec.primary.key.as_str(), "ts_code" | "symbol" | "code") {
                eff_aliases
                    .get_or_insert_with(BTreeMap::new)
                    .entry(spec.primary.key.clone())
                    .or_insert_with(|| "symbol".to_string());
            }
            if !matches!(spec.primary.date_col.as_str(), "trade_date" | "date") {
                eff_aliases
                    .get_or_insert_with(BTreeMap::new)
                    .entry(spec.primary.date_col.clone())
                    .or_insert_with(|| "trade_date".to_string());
            }
        }

        let cal_dates_opt = if !calendar_dates.is_empty() {
            Some(calendar_dates)
        } else {
            None
        };

        // AF-041: clamp calendar-end data_range (e.g. weekend/holiday cutoff) backward
        // to the latest available trading date <= cutoff, and default omitted data_range
        // to the full available panel span so immediate factor.eval() never hits N-16.
        let first_avail = avail_dates
            .first()
            .and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok());
        let last_avail = avail_dates
            .last()
            .and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok());
        let effective_data_range = match data_range {
            Some((start, end)) => {
                let clamped_end = if let Some(last) = last_avail {
                    if cutoff.is_none_or(|c| end <= c) && end > last && start <= last {
                        last
                    } else {
                        end
                    }
                } else {
                    end
                };
                Some((start, clamped_end))
            }
            None => match (first_avail, last_avail) {
                (Some(first), Some(last)) => Some((first, last)),
                _ => None,
            },
        };

        let opts = DirectLabOptions {
            env_opts: InMemoryEnvOptions {
                symbols: spec.symbols.clone(),
                fields: None,
                rename: rename_opt,
                aliases: eff_aliases,
                calendar_source: None,
                calendar_dates: cal_dates_opt,
                custom_fields: spec.custom_fields.clone(),
                allow_custom_fields: spec.allow_custom_fields,
                market: market.to_string(),
                scope: scope.to_string(),
                precomputed_symbols: if spec.symbols.is_none() {
                    Some(avail_symbols.clone())
                } else {
                    None
                },
                cutoff,
            },
            data_range: effective_data_range,
        };

        let mut built = Self::from_data_table(materialized.assembled.table, opts)?;
        if !full_calendar_dates.is_empty() {
            let mut days: Vec<i32> = full_calendar_dates
                .iter()
                .map(|&d| naive_date_to_epoch_days(d))
                .collect();
            days.sort_unstable();
            days.dedup();
            built
                .lab
                .set_static_calendar_days(Some(Arc::from(days.into_boxed_slice())));
        }
        if !spec.universes.is_empty() {
            register_universes_topological(&mut built.lab, &spec.universes)?;
        }

        Ok((built, avail_dates, avail_symbols, cache_hit))
    }
}

#[cfg(test)]
mod cs_op_scanner_tests {
    use super::has_cs_or_group_op;

    #[test]
    fn ascii_scanner_matches_cs_and_group_ops_identically_to_regex() {
        assert!(has_cs_or_group_op("cs_rank(close)"));
        assert!(has_cs_or_group_op("1.0 + group_zscore (ret, sector)"));
        assert!(has_cs_or_group_op("cs_(x)"));
        assert!(has_cs_or_group_op("group_neutralize_v2\t(x)"));
        assert!(!has_cs_or_group_op("my_cs_rank(close)"));
        assert!(!has_cs_or_group_op("subgroup_zscore(x)"));
        assert!(!has_cs_or_group_op("cs_rank"));
        assert!(!has_cs_or_group_op("group_mean + 1"));
        assert!(!has_cs_or_group_op("ts_mean(close, 20)"));
    }
}
