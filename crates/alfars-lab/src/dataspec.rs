//! Pure-Rust Stage-1 `DataSpec` + `ForeignAsset` orchestration and core
//! data/factor record carriers (L3, zero PyO3, zero temporary Parquet/TOML files).

pub mod factor_record;

pub use factor_record::{
    FactorDataRefs, FactorPanelLineage, FactorPoolInput, FactorRevisionChainWire,
    FactorRevisionEntryWire, FactorUniverseMask, FactorUniverseSelection, FactorValueProvenance,
    FactorValueRecord, LabDataEnv, NamedDataRevision, NamedDataVersion, NamedPanelInputLineage,
    PoolRef, StableCalendarLineage, StablePanelVersion, StablePriceBasis, StableUniverseVersion,
    date_to_ymd_i64, fast_panel_wire_digest, format_ymd, materialize_dataset_columns_on_demand,
    parse_date, parse_universe_filter, sync_dataset, sync_dataset_projected,
};

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::Array;
use chrono::NaiveDate;

use alfars_core::time::{Date, Timestamp};
use alfars_data::DataError;
use alfars_data::panel::dataspec::{
    AssembledDataSpec, ColumnData, DataSpec, DataTable, ForeignAsset, InMemoryEnvOptions,
    Stage1Output, TableSource, apply_post_derived_and_finalize, assemble_stage1_primary,
    collect_universe_chain_exprs, compute_dataspec_cache_key, compute_foreign_warmup_start,
    compute_safe_primary_min_date, foreign_asset_needs_full_market, load_cached_table,
    naive_date_to_epoch_days, parse_date_str, read_cached_view, slim_source_columns,
    write_cached_view_atomic,
};
use alfars_data::panel::dense::EphemeralChannel;

use crate::ephemeral_eval::{EphemeralUniverseSpec, eval_and_project_ephemeral_with_calendar};
use crate::error::LabError;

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

pub(crate) fn data_err(e: DataError) -> LabError {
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
