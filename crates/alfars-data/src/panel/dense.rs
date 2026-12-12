//! Direct in-memory columnar `Panel` builder (L1).
//!
//! Constructs a validated `Panel` straight from indexed columnar arrays using
//! Rayon-parallel allocation and per-channel scatter, bypassing temporary
//! Parquet files and `Pool` staging while preserving exact `stable_instrument_id`
//! ordering, `MissingReason` invariants, and cumulative `adj_factor` semantics.

use alfars_core::time::TradingDate;
use rayon::prelude::*;

use crate::panel::core::{
    is_cumulative_adjusted_field, is_cumulative_adjusted_price_field,
    is_cumulative_adjusted_volume_field, raw_escape_hatch_physical_field,
};
use crate::schema::master::{stable_category_hash_i64, stable_instrument_id};
use crate::{
    AdjustmentAnchor, DataError, FieldName, InstrumentId, MissingReason, Panel, PanelCore,
    PanelPriceBasis,
};

/// Result of building an in-memory ephemeral `Panel`.
pub struct EphemeralPanelBuild {
    pub panel: Panel,
    /// Maps each input `orig_sym_idx` (`0..symbols.len()`) to its column index
    /// inside `panel.instruments()` (sorted ascending by `InstrumentId`).
    pub orig_sym_to_col: Vec<usize>,
}

/// A borrowed numeric or dictionary-encoded string channel for ephemeral panel build.
pub enum EphemeralChannel<'a> {
    Float {
        name: &'a str,
        values: &'a [f64],
    },
    Category {
        name: &'a str,
        labels: &'a [String],
        codes: &'a [i32],
    },
}

impl<'a> EphemeralChannel<'a> {
    pub fn name(&self) -> &'a str {
        match self {
            Self::Float { name, .. } | Self::Category { name, .. } => name,
        }
    }
}

/// Build an in-memory `Panel` directly from row-indexed columnar slices.
///
/// - `dates_days`: strictly increasing unique epoch days (`Date32` / Unix days).
/// - `symbols`: unique symbol strings (`0..n_syms`).
/// - `row_date_idx`: per-row index into `dates_days` (or `< 0` for null/out-of-range).
/// - `row_sym_idx`: per-row index into `symbols` (or `< 0` for null/out-of-range).
/// - `channels`: physical columns (numeric `f64` with `NaN` for null, or dictionary-encoded strings).
/// - `extra_raw_fields`: optional nominal escape-hatch fields (e.g. `raw_close`) to materialize from their physical counterparts before adjustment.
/// - `apply_cumulative_adj`: when `true` and `"adj_factor"` is present in `channels`, applies the exact same cumulative backward adjustment (`price * adj_factor`, `volume / adj_factor`) as `Pool::panel`.
#[allow(
    clippy::too_many_arguments,
    reason = "public dense panel scatter-gather entry point takes flat orthogonal Arrow/NumPy slices"
)]
pub fn build_ephemeral_panel(
    dates_days: &[i32],
    symbols: &[String],
    row_date_idx: &[i32],
    row_sym_idx: &[i32],
    channels: &[EphemeralChannel<'_>],
    extra_raw_fields: &[String],
    apply_cumulative_adj: bool,
    market: &str,
) -> Result<EphemeralPanelBuild, DataError> {
    let n_rows_in = row_date_idx.len();
    if row_sym_idx.len() != n_rows_in {
        return Err(DataError::Internal {
            reason: format!(
                "ephemeral panel row index length mismatch: dates {} vs syms {}",
                n_rows_in,
                row_sym_idx.len()
            ),
        });
    }
    if dates_days.is_empty() || symbols.is_empty() {
        return Err(DataError::Internal {
            reason: "ephemeral panel requires non-empty dates and symbols".to_string(),
        });
    }
    if channels.is_empty() {
        return Err(DataError::Internal {
            reason: "ephemeral panel requires at least one channel".to_string(),
        });
    }
    for ch in channels {
        let len = match ch {
            EphemeralChannel::Float { values, .. } => values.len(),
            EphemeralChannel::Category { codes, .. } => codes.len(),
        };
        if len != n_rows_in {
            return Err(DataError::Internal {
                reason: format!(
                    "ephemeral panel channel {:?} length {} != row count {}",
                    ch.name(),
                    len,
                    n_rows_in
                ),
            });
        }
    }

    // 1) Build strictly increasing TradingDate axis
    let mut dates: Vec<TradingDate> = Vec::with_capacity(dates_days.len());
    for &d in dates_days {
        if d < 0 {
            return Err(DataError::Internal {
                reason: format!("ephemeral panel received negative epoch day {d}"),
            });
        }
        dates.push(TradingDate::from_days(d as u64));
    }

    // 2) Intern symbols & sort by stable InstrumentId ascending (exact Pool::panel axis order)
    let mut keyed_syms: Vec<(InstrumentId, usize)> = Vec::with_capacity(symbols.len());
    for (orig_idx, sym) in symbols.iter().enumerate() {
        keyed_syms.push((stable_instrument_id(sym), orig_idx));
    }
    keyed_syms.sort_by_key(|&(id, _)| id);
    let n_instr = keyed_syms.len();
    let mut instruments: Vec<InstrumentId> = Vec::with_capacity(n_instr);
    let mut orig_sym_to_col = vec![0usize; n_instr];
    for (col_idx, (id, orig_idx)) in keyed_syms.into_iter().enumerate() {
        if let Some(&prev) = instruments.last()
            && prev == id
        {
            return Err(DataError::Internal {
                reason: format!("duplicate symbol InstrumentId {id:?} in ephemeral panel"),
            });
        }
        instruments.push(id);
        orig_sym_to_col[orig_idx] = col_idx;
    }

    // 3) Precompute flat target cell per input row: `date_idx * n_instr + col_idx` (or usize::MAX)
    let n_dates = dates.len();
    let plane_len = n_dates
        .checked_mul(n_instr)
        .ok_or_else(|| DataError::Internal {
            reason: "ephemeral panel plane shape overflow".to_string(),
        })?;
    let mut row_cells: Vec<usize> = vec![usize::MAX; n_rows_in];
    if n_rows_in >= 131_072 {
        row_cells
            .par_chunks_mut(65_536)
            .enumerate()
            .for_each(|(chunk_idx, dst)| {
                let base = chunk_idx * 65_536;
                for (j, slot) in dst.iter_mut().enumerate() {
                    let r = base + j;
                    let d = row_date_idx[r];
                    let s = row_sym_idx[r];
                    if d >= 0 && (d as usize) < n_dates && s >= 0 && (s as usize) < n_instr {
                        *slot = (d as usize) * n_instr + orig_sym_to_col[s as usize];
                    }
                }
            });
    } else {
        for r in 0..n_rows_in {
            let d = row_date_idx[r];
            let s = row_sym_idx[r];
            if d >= 0 && (d as usize) < n_dates && s >= 0 && (s as usize) < n_instr {
                row_cells[r] = (d as usize) * n_instr + orig_sym_to_col[s as usize];
            }
        }
    }

    // 4) Build sorted output channel plan (physical channels + optional raw_* aliases)
    let mut name_to_src: ahash::AHashMap<&str, usize> =
        ahash::AHashMap::with_capacity(channels.len());
    for (idx, ch) in channels.iter().enumerate() {
        name_to_src.insert(ch.name(), idx);
    }
    let has_adj = apply_cumulative_adj && name_to_src.contains_key("adj_factor");

    // Pre-intern category labels for any Category channel
    let category_hashes: Vec<Option<Vec<f64>>> = channels
        .iter()
        .map(|ch| match ch {
            EphemeralChannel::Float { .. } => None,
            EphemeralChannel::Category { labels, .. } => Some(
                labels
                    .iter()
                    .map(|lbl| stable_category_hash_i64(lbl) as f64)
                    .collect(),
            ),
        })
        .collect();

    // Collect output `(field_name, src_channel_idx)` sorted strictly ascending by FieldName
    let mut out_plan: Vec<(String, usize)> =
        Vec::with_capacity(channels.len() + extra_raw_fields.len());
    let mut seen_out: ahash::AHashSet<String> =
        ahash::AHashSet::with_capacity(channels.len() + extra_raw_fields.len());
    for (idx, ch) in channels.iter().enumerate() {
        let nm = ch.name().to_string();
        if seen_out.insert(nm.clone()) {
            out_plan.push((nm, idx));
        }
    }
    for raw_name in extra_raw_fields {
        if let Some(phys) = raw_escape_hatch_physical_field(raw_name.as_str())
            && let Some(&src_idx) = name_to_src.get(phys)
            && seen_out.insert(raw_name.clone())
        {
            out_plan.push((raw_name.clone(), src_idx));
        }
    }
    out_plan.sort_by(|a, b| a.0.cmp(&b.0));

    let n_ch = out_plan.len();
    let total_cells = n_ch
        .checked_mul(plane_len)
        .ok_or_else(|| DataError::Internal {
            reason: "ephemeral panel total cell overflow".to_string(),
        })?;

    // 5) Parallel zero-page-fault allocation + NaN/Missing fill
    let mut values = if total_cells >= 500_000 {
        let mut v = vec![0.0_f64; total_cells];
        v.par_chunks_mut(65_536).for_each(|c| c.fill(f64::NAN));
        v
    } else {
        vec![f64::NAN; total_cells]
    };
    let mut missing: Vec<Option<MissingReason>> = if total_cells >= 500_000 {
        let mut m = vec![None; total_cells];
        m.par_chunks_mut(65_536)
            .for_each(|c| c.fill(Some(MissingReason::Missing)));
        m
    } else {
        vec![Some(MissingReason::Missing); total_cells]
    };

    // 6) Parallel per-channel scatter (each thread owns one contiguous plane)
    values
        .par_chunks_mut(plane_len)
        .zip(missing.par_chunks_mut(plane_len))
        .enumerate()
        .for_each(|(out_ch, (plane_v, plane_m))| {
            let src_idx = out_plan[out_ch].1;
            match &channels[src_idx] {
                EphemeralChannel::Float {
                    values: src_vals, ..
                } => {
                    for r in 0..n_rows_in {
                        let cell = row_cells[r];
                        if cell == usize::MAX {
                            continue;
                        }
                        let v = src_vals[r];
                        if v.is_finite() {
                            plane_v[cell] = v;
                            plane_m[cell] = None;
                        } else {
                            plane_v[cell] = f64::NAN;
                            plane_m[cell] = Some(MissingReason::Missing);
                        }
                    }
                }
                EphemeralChannel::Category { codes, .. } => {
                    let Some(hashes) = category_hashes[src_idx].as_ref() else {
                        plane_v.fill(f64::NAN);
                        plane_m.fill(Some(MissingReason::Missing));
                        return;
                    };
                    for r in 0..n_rows_in {
                        let cell = row_cells[r];
                        if cell == usize::MAX {
                            continue;
                        }
                        let code = codes[r];
                        if code >= 0 && (code as usize) < hashes.len() {
                            plane_v[cell] = hashes[code as usize];
                            plane_m[cell] = None;
                        } else {
                            plane_v[cell] = f64::NAN;
                            plane_m[cell] = Some(MissingReason::Missing);
                        }
                    }
                }
            }
        });

    // 7) Optional exact cumulative adj_factor price/volume adjustment (parallel across channels)
    let needs_adj = has_adj
        && out_plan
            .iter()
            .any(|(nm, _)| is_cumulative_adjusted_field(nm.as_str()));
    let price_basis = if needs_adj {
        let adj_out_ch = out_plan
            .binary_search_by(|(nm, _)| nm.as_str().cmp("adj_factor"))
            .map_err(|_| DataError::UnknownReference {
                kind: crate::ReferenceKind::Field,
                key: "adj_factor".to_string(),
            })?;
        let adj_start = adj_out_ch * plane_len;
        let adj_vals = values[adj_start..adj_start + plane_len].to_vec();
        let adj_miss = missing[adj_start..adj_start + plane_len].to_vec();

        values
            .par_chunks_mut(plane_len)
            .zip(missing.par_chunks(plane_len))
            .enumerate()
            .try_for_each(|(out_ch, (plane_v, plane_m))| -> Result<(), DataError> {
                let nm = out_plan[out_ch].0.as_str();
                let is_price = is_cumulative_adjusted_price_field(nm);
                let is_volume = is_cumulative_adjusted_volume_field(nm);
                if !is_price && !is_volume {
                    return Ok(());
                }
                for cell in 0..plane_len {
                    if plane_m[cell].is_some() {
                        continue;
                    }
                    let af = adj_vals[cell];
                    if adj_miss[cell].is_some() || !af.is_finite() || af <= 0.0 {
                        return Err(DataError::PriceUnavailable {
                            reason: format!(
                                "ephemeral panel has present {nm:?} but invalid adj_factor at cell {cell}"
                            ),
                        });
                    }
                    let adjusted = if is_price {
                        plane_v[cell] * af
                    } else {
                        plane_v[cell] / af
                    };
                    if !adjusted.is_finite() {
                        return Err(DataError::PriceUnavailable {
                            reason: format!(
                                "ephemeral panel cumulative adjustment for {nm:?} is non-finite at cell {cell}"
                            ),
                        });
                    }
                    plane_v[cell] = adjusted;
                }
                Ok(())
            })?;
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::Cumulative,
        }
    } else {
        PanelPriceBasis::Raw
    };

    let field_names: Vec<FieldName> = out_plan
        .into_iter()
        .map(|(nm, _)| FieldName::new(nm))
        .collect();
    let core = PanelCore::try_new(n_ch, dates, instruments, values, missing)?;
    let panel = Panel::try_new_ephemeral(core, field_names, market, price_basis)?;
    Ok(EphemeralPanelBuild {
        panel,
        orig_sym_to_col,
    })
}
