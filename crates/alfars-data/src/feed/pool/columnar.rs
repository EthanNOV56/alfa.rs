//! Compact columnar storage table and fail-closed `RwLock` helpers for `Pool` (L1).

use std::collections::{HashMap, HashSet};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use alfars_core::time::Date;

use crate::schema::types::*;

pub(super) fn read_lock<'a, T>(
    lock: &'a RwLock<T>,
    name: &str,
) -> Result<RwLockReadGuard<'a, T>, DataError> {
    lock.read().map_err(|_| DataError::Internal {
        reason: format!("pool {name} lock poisoned"),
    })
}

pub(super) fn write_lock<'a, T>(
    lock: &'a RwLock<T>,
    name: &str,
) -> Result<RwLockWriteGuard<'a, T>, DataError> {
    lock.write().map_err(|_| DataError::Internal {
        reason: format!("pool {name} lock poisoned"),
    })
}

// cr-064: rows are date × instrument standard-table rows (the cr-057beta
// date-keyed single-symbol row model is retired; CleanRow.instrument was
// already the axis — the Pool no longer drops it at decode).
pub(super) type ColumnRow = (
    Date,
    InstrumentId,
    Vec<(FieldName, f64)>,
    Vec<(FieldName, MissingReason)>,
);
pub(super) type ColumnRows = Vec<ColumnRow>;

/// Compact columnar storage for a dataset in `Pool`.
///
/// Field names are interned once per dataset instead of cloning a heap `String`
/// per `(row, field)` cell. Each column stores dense `f64` values plus a 1-byte
/// status code:
/// - `0`: present (`values[col][row]` is the value)
/// - `1`: absent / not recorded on this row
/// - `2..=254`: explicitly missing with `missing_reasons[(code - 2) as usize]`
/// - `255`: explicitly missing with `overflow_reasons[&(col, row)]`
#[derive(Default)]
pub(super) struct ColumnarTable {
    pub(super) dates: Vec<Date>,
    pub(super) instruments: Vec<InstrumentId>,
    pub(super) field_names: Vec<FieldName>,
    pub(super) field_index: HashMap<String, usize>,
    pub(super) values: Vec<Vec<f64>>,
    pub(super) missing_codes: Vec<Vec<u8>>,
    pub(super) missing_reasons: Vec<MissingReason>,
    pub(super) overflow_reasons: HashMap<(usize, usize), MissingReason>,
    /// Tracks which dates have been materialized per canonical field name so
    /// projected incremental syncs skip already-resident columns.
    pub(super) materialized_columns: HashMap<String, HashSet<Date>>,
}

pub(super) const CELL_PRESENT: u8 = 0;
pub(super) const CELL_ABSENT: u8 = 1;
pub(super) const CELL_REASON_BASE: u8 = 2;
pub(super) const CELL_REASON_OVERFLOW: u8 = 255;

impl ColumnarTable {
    pub(super) fn len(&self) -> usize {
        self.dates.len()
    }

    fn ensure_column(&mut self, name: &FieldName) -> usize {
        if let Some(&idx) = self.field_index.get(name.as_str()) {
            return idx;
        }
        let idx = self.field_names.len();
        let n_rows = self.dates.len();
        self.field_names.push(name.clone());
        self.field_index.insert(name.as_str().to_string(), idx);
        self.values.push(vec![f64::NAN; n_rows]);
        self.missing_codes.push(vec![CELL_ABSENT; n_rows]);
        idx
    }

    fn intern_reason(&mut self, col: usize, row: usize, reason: MissingReason) -> u8 {
        if let Some(pos) = self.missing_reasons.iter().position(|r| r == &reason) {
            return CELL_REASON_BASE + pos as u8;
        }
        let max_inline = usize::from(CELL_REASON_OVERFLOW - CELL_REASON_BASE);
        if self.missing_reasons.len() < max_inline {
            let code = CELL_REASON_BASE + self.missing_reasons.len() as u8;
            self.missing_reasons.push(reason);
            code
        } else {
            self.overflow_reasons.insert((col, row), reason);
            CELL_REASON_OVERFLOW
        }
    }

    pub(super) fn reason_at(&self, col: usize, row: usize) -> Option<MissingReason> {
        match self.missing_codes[col][row] {
            CELL_PRESENT => None,
            CELL_ABSENT => Some(MissingReason::Missing),
            CELL_REASON_OVERFLOW => Some(
                self.overflow_reasons
                    .get(&(col, row))
                    .cloned()
                    .unwrap_or(MissingReason::Missing),
            ),
            code => Some(self.missing_reasons[usize::from(code - CELL_REASON_BASE)].clone()),
        }
    }

    pub(super) fn push_row(
        &mut self,
        date: Date,
        instrument: InstrumentId,
        fields: Vec<(FieldName, f64)>,
        missing: Vec<(FieldName, MissingReason)>,
    ) {
        for (name, _) in &fields {
            self.ensure_column(name);
        }
        for (name, _) in &missing {
            self.ensure_column(name);
        }
        let row_idx = self.dates.len();
        self.dates.push(date);
        self.instruments.push(instrument);
        for c in 0..self.field_names.len() {
            self.values[c].push(f64::NAN);
            self.missing_codes[c].push(CELL_ABSENT);
        }
        for (name, val) in fields {
            let c = self.field_index[name.as_str()];
            self.values[c][row_idx] = val;
            self.missing_codes[c][row_idx] = CELL_PRESENT;
        }
        for (name, reason) in missing {
            let c = self.field_index[name.as_str()];
            self.values[c][row_idx] = f64::NAN;
            self.missing_codes[c][row_idx] = self.intern_reason(c, row_idx, reason);
        }
    }

    pub(super) fn push_rows_batch(&mut self, rows: ColumnRows, mark_columns: Option<&[String]>) {
        if rows.is_empty() {
            return;
        }
        for (_, _, fields, missing) in &rows {
            for (name, _) in fields {
                self.ensure_column(name);
            }
            for (name, _) in missing {
                self.ensure_column(name);
            }
        }
        let extra = rows.len();
        self.dates.reserve(extra);
        self.instruments.reserve(extra);
        for c in 0..self.field_names.len() {
            self.values[c].reserve(extra);
            self.missing_codes[c].reserve(extra);
        }
        let mut touched_dates: HashSet<Date> = HashSet::new();
        for (date, instrument, fields, missing) in rows {
            touched_dates.insert(date);
            let row_idx = self.dates.len();
            self.dates.push(date);
            self.instruments.push(instrument);
            for c in 0..self.field_names.len() {
                self.values[c].push(f64::NAN);
                self.missing_codes[c].push(CELL_ABSENT);
            }
            for (name, val) in fields {
                let c = self.field_index[name.as_str()];
                self.values[c][row_idx] = val;
                self.missing_codes[c][row_idx] = CELL_PRESENT;
            }
            for (name, reason) in missing {
                let c = self.field_index[name.as_str()];
                self.values[c][row_idx] = f64::NAN;
                self.missing_codes[c][row_idx] = self.intern_reason(c, row_idx, reason);
            }
        }
        match mark_columns {
            Some(cols) => {
                for col in cols {
                    self.materialized_columns
                        .entry(col.clone())
                        .or_default()
                        .extend(touched_dates.iter().copied());
                }
            }
            None => {
                for field in &self.field_names {
                    self.materialized_columns
                        .entry(field.as_str().to_string())
                        .or_default()
                        .extend(touched_dates.iter().copied());
                }
            }
        }
    }

    pub(super) fn merge_projected_rows(
        &mut self,
        pulled_dates: &HashSet<Date>,
        rows: ColumnRows,
        projected_columns: &[String],
    ) {
        if rows.is_empty() {
            return;
        }
        for col in projected_columns {
            self.ensure_column(&FieldName::new(col.clone()));
        }
        for (_, _, fields, missing) in &rows {
            for (name, _) in fields {
                self.ensure_column(name);
            }
            for (name, _) in missing {
                self.ensure_column(name);
            }
        }
        // Index only existing rows whose date is in `pulled_dates` (bounded by
        // one chunk, e.g. ~20-64 sessions, never the full multi-year table).
        let mut existing: HashMap<(Date, InstrumentId), usize> =
            HashMap::with_capacity(rows.len().min(self.dates.len() + rows.len()));
        for (idx, (&d, &inst)) in self.dates.iter().zip(&self.instruments).enumerate() {
            if pulled_dates.contains(&d) {
                existing.insert((d, inst), idx);
            }
        }
        let proj_indices: Vec<usize> = projected_columns
            .iter()
            .filter_map(|c| self.field_index.get(c.as_str()).copied())
            .collect();
        // Reset projected columns on matched existing rows for pulled_dates so
        // incremental re-syncs overwrite stale values cleanly without touching
        // previously materialized columns.
        for &row_idx in existing.values() {
            for &c in &proj_indices {
                self.values[c][row_idx] = f64::NAN;
                self.missing_codes[c][row_idx] = CELL_ABSENT;
                self.overflow_reasons.remove(&(c, row_idx));
            }
        }
        // Pre-reserve columnar storage for incoming rows to avoid repeated Vec reallocations.
        let est_new = rows.len().saturating_sub(existing.len());
        if est_new > 0 {
            self.dates.reserve(est_new);
            self.instruments.reserve(est_new);
            for c in 0..self.field_names.len() {
                self.values[c].reserve(est_new);
                self.missing_codes[c].reserve(est_new);
            }
        }
        // Cache row 0's field-name -> column-index mapping for uniform rows.
        let cached_fields: Option<(Vec<String>, Vec<usize>)> =
            rows.first().and_then(|(_, _, f, m)| {
                if !m.is_empty() || f.is_empty() {
                    return None;
                }
                let names: Vec<String> = f.iter().map(|(n, _)| n.as_str().to_string()).collect();
                let idxs: Vec<usize> = f
                    .iter()
                    .map(|(n, _)| self.field_index[n.as_str()])
                    .collect();
                Some((names, idxs))
            });
        for (date, instrument, fields, missing) in rows {
            let row_idx = if let Some(&idx) = existing.get(&(date, instrument)) {
                idx
            } else {
                let idx = self.dates.len();
                self.dates.push(date);
                self.instruments.push(instrument);
                for c in 0..self.field_names.len() {
                    self.values[c].push(f64::NAN);
                    self.missing_codes[c].push(CELL_ABSENT);
                }
                existing.insert((date, instrument), idx);
                idx
            };
            if let Some((cached_names, cached_idxs)) = &cached_fields
                && missing.is_empty()
                && fields.len() == cached_names.len()
                && fields
                    .iter()
                    .zip(cached_names)
                    .all(|((n, _), cn)| n.as_str() == cn.as_str())
            {
                for ((_, val), &c) in fields.into_iter().zip(cached_idxs) {
                    self.values[c][row_idx] = val;
                    self.missing_codes[c][row_idx] = CELL_PRESENT;
                }
            } else {
                for (name, val) in fields {
                    let c = self.field_index[name.as_str()];
                    self.values[c][row_idx] = val;
                    self.missing_codes[c][row_idx] = CELL_PRESENT;
                }
                for (name, reason) in missing {
                    let c = self.field_index[name.as_str()];
                    self.values[c][row_idx] = f64::NAN;
                    self.missing_codes[c][row_idx] = self.intern_reason(c, row_idx, reason);
                }
            }
        }
        for col in projected_columns {
            self.materialized_columns
                .entry(col.clone())
                .or_default()
                .extend(pulled_dates.iter().copied());
        }
    }

    /// Direct columnar merge for `1d_panel` Parquet fast path: moves dense
    /// `Vec<f64>` columns straight into `ColumnarTable` with zero row pivoting.
    pub(super) fn merge_projected_columnar(
        &mut self,
        batch: ColumnarBatch,
        mark_columns: Option<&[String]>,
    ) {
        let n_rows = batch.dates.len();
        if n_rows == 0 {
            return;
        }
        // Fast O(N) distinct-date collection without 4.5M HashSet SipHash lookups:
        let (mut min_day, mut max_day) = (u32::MAX, 0u32);
        for &d in &batch.dates {
            let day = d.days();
            if day < min_day {
                min_day = day;
            }
            if day > max_day {
                max_day = day;
            }
        }
        let span = (max_day - min_day) as usize + 1;
        let pulled_dates: HashSet<Date> = if span <= 1_000_000 {
            let mut seen_days = vec![false; span];
            for &d in &batch.dates {
                seen_days[(d.days() - min_day) as usize] = true;
            }
            let mut set = HashSet::new();
            for (off, present) in seen_days.into_iter().enumerate() {
                if present {
                    set.insert(Date::from_days(min_day + off as u32));
                }
            }
            set
        } else {
            batch.dates.iter().copied().collect()
        };
        let mut col_names: Vec<String> = Vec::with_capacity(batch.columns.len());
        for (name, _) in &batch.columns {
            self.ensure_column(name);
            col_names.push(name.as_str().to_string());
        }
        if let Some(cols) = mark_columns {
            for col in cols {
                self.ensure_column(&FieldName::new(col.clone()));
            }
        }
        let missing_code = self.intern_reason(0, 0, MissingReason::Missing);

        // Fast path 1: empty table with unique (date, instrument) keys ->
        // direct zero-copy Vec<f64> move into columnar storage!
        // Check O(1)-memory strict ordering first (DataSpec outputs sorted by (key, date))
        // to avoid building a multi-million-entry HashSet.
        if self.dates.is_empty() {
            let mut ord_inst = true;
            let mut ord_date = true;
            for i in 1..n_rows {
                let pi = batch.instruments[i - 1];
                let ci = batch.instruments[i];
                let pd = batch.dates[i - 1];
                let cd = batch.dates[i];
                if ord_inst && !(pi < ci || (pi == ci && pd < cd)) {
                    ord_inst = false;
                }
                if ord_date && !(pd < cd || (pd == cd && pi < ci)) {
                    ord_date = false;
                }
                if !ord_inst && !ord_date {
                    break;
                }
            }
            let all_unique = if ord_inst || ord_date {
                true
            } else {
                let mut seen: HashSet<(Date, InstrumentId)> = HashSet::with_capacity(n_rows);
                batch
                    .dates
                    .iter()
                    .zip(&batch.instruments)
                    .all(|(&d, &inst)| seen.insert((d, inst)))
            };
            if all_unique {
                self.dates = batch.dates;
                self.instruments = batch.instruments;
                let total_cols = self.field_names.len();
                let mut filled = vec![false; total_cols];
                for (name, vals) in batch.columns {
                    let c = self.field_index[name.as_str()];
                    let codes: Vec<u8> = vals
                        .iter()
                        .map(|v| {
                            if v.is_nan() {
                                missing_code
                            } else {
                                CELL_PRESENT
                            }
                        })
                        .collect();
                    self.values[c] = vals;
                    self.missing_codes[c] = codes;
                    filled[c] = true;
                }
                for (c, is_filled) in filled.into_iter().enumerate() {
                    if !is_filled {
                        self.values[c] = vec![f64::NAN; n_rows];
                        self.missing_codes[c] = vec![CELL_ABSENT; n_rows];
                    }
                }
                Self::record_materialized_columns(
                    &mut self.materialized_columns,
                    &pulled_dates,
                    mark_columns,
                    &col_names,
                );
                return;
            }
        }

        // Fast path 2: incoming (dates, instruments) axis matches existing table
        // identically (common when lazily loading additional fields from the
        // same 1d_panel Parquet file!) -> direct O(1) Vec<f64> swap, zero HashMap!
        if self.dates == batch.dates && self.instruments == batch.instruments {
            for (name, vals) in batch.columns {
                let c = self.field_index[name.as_str()];
                let codes: Vec<u8> = vals
                    .iter()
                    .map(|v| {
                        if v.is_nan() {
                            missing_code
                        } else {
                            CELL_PRESENT
                        }
                    })
                    .collect();
                self.values[c] = vals;
                self.missing_codes[c] = codes;
                self.overflow_reasons.retain(|&(col, _), _| col != c);
            }
            Self::record_materialized_columns(
                &mut self.materialized_columns,
                &pulled_dates,
                mark_columns,
                &col_names,
            );
            return;
        }

        // General fallback: scatter columnar rows by (date, instrument).
        let mut existing: HashMap<(Date, InstrumentId), usize> =
            HashMap::with_capacity(n_rows.min(self.dates.len() + n_rows));
        for (idx, (&d, &inst)) in self.dates.iter().zip(&self.instruments).enumerate() {
            if pulled_dates.contains(&d) {
                existing.insert((d, inst), idx);
            }
        }
        let col_indices: Vec<usize> = batch
            .columns
            .iter()
            .map(|(n, _)| self.field_index[n.as_str()])
            .collect();
        for &row_idx in existing.values() {
            for &c in &col_indices {
                self.values[c][row_idx] = f64::NAN;
                self.missing_codes[c][row_idx] = CELL_ABSENT;
                self.overflow_reasons.remove(&(c, row_idx));
            }
        }
        let est_new = n_rows.saturating_sub(existing.len());
        if est_new > 0 {
            self.dates.reserve(est_new);
            self.instruments.reserve(est_new);
            for c in 0..self.field_names.len() {
                self.values[c].reserve(est_new);
                self.missing_codes[c].reserve(est_new);
            }
        }
        let mut target_rows: Vec<usize> = Vec::with_capacity(n_rows);
        for (&date, &inst) in batch.dates.iter().zip(&batch.instruments) {
            let row_idx = if let Some(&idx) = existing.get(&(date, inst)) {
                idx
            } else {
                let idx = self.dates.len();
                self.dates.push(date);
                self.instruments.push(inst);
                for c in 0..self.field_names.len() {
                    self.values[c].push(f64::NAN);
                    self.missing_codes[c].push(CELL_ABSENT);
                }
                existing.insert((date, inst), idx);
                idx
            };
            target_rows.push(row_idx);
        }
        for ((_, vals), c) in batch.columns.into_iter().zip(col_indices) {
            let dst_vals = &mut self.values[c];
            let dst_codes = &mut self.missing_codes[c];
            for (&row_idx, v) in target_rows.iter().zip(vals) {
                if v.is_nan() {
                    dst_vals[row_idx] = f64::NAN;
                    dst_codes[row_idx] = missing_code;
                } else {
                    dst_vals[row_idx] = v;
                    dst_codes[row_idx] = CELL_PRESENT;
                }
            }
        }
        Self::record_materialized_columns(
            &mut self.materialized_columns,
            &pulled_dates,
            mark_columns,
            &col_names,
        );
    }

    fn record_materialized_columns(
        materialized: &mut HashMap<String, HashSet<Date>>,
        pulled_dates: &HashSet<Date>,
        mark_columns: Option<&[String]>,
        fallback_cols: &[String],
    ) {
        let cols: &[String] = mark_columns.unwrap_or(fallback_cols);
        for col in cols {
            materialized
                .entry(col.clone())
                .or_default()
                .extend(pulled_dates.iter().copied());
        }
    }

    pub(super) fn remove_dates(&mut self, dates: &HashSet<Date>) {
        if self.dates.is_empty() || dates.is_empty() {
            return;
        }
        let mut keep_indices = Vec::with_capacity(self.dates.len());
        for (idx, d) in self.dates.iter().enumerate() {
            if !dates.contains(d) {
                keep_indices.push(idx);
            }
        }
        if keep_indices.len() == self.dates.len() {
            for set in self.materialized_columns.values_mut() {
                for d in dates {
                    set.remove(d);
                }
            }
            return;
        }
        let new_len = keep_indices.len();
        let mut new_dates = Vec::with_capacity(new_len);
        let mut new_instruments = Vec::with_capacity(new_len);
        for &old_idx in &keep_indices {
            new_dates.push(self.dates[old_idx]);
            new_instruments.push(self.instruments[old_idx]);
        }
        self.dates = new_dates;
        self.instruments = new_instruments;
        let mut new_overflow = HashMap::new();
        for c in 0..self.field_names.len() {
            let mut new_vals = Vec::with_capacity(new_len);
            let mut new_codes = Vec::with_capacity(new_len);
            for (new_idx, &old_idx) in keep_indices.iter().enumerate() {
                new_vals.push(self.values[c][old_idx]);
                let code = self.missing_codes[c][old_idx];
                new_codes.push(code);
                if code == CELL_REASON_OVERFLOW
                    && let Some(reason) = self.overflow_reasons.get(&(c, old_idx))
                {
                    new_overflow.insert((c, new_idx), reason.clone());
                }
            }
            self.values[c] = new_vals;
            self.missing_codes[c] = new_codes;
        }
        self.overflow_reasons = new_overflow;
        for set in self.materialized_columns.values_mut() {
            for d in dates {
                set.remove(d);
            }
        }
    }

    pub(super) fn materialize_row(&self, row_idx: usize) -> ColumnRow {
        let mut fields = Vec::new();
        let mut missing = Vec::new();
        for (c, name) in self.field_names.iter().enumerate() {
            match self.missing_codes[c][row_idx] {
                CELL_PRESENT => fields.push((name.clone(), self.values[c][row_idx])),
                CELL_ABSENT => {}
                CELL_REASON_OVERFLOW => {
                    let reason = self
                        .overflow_reasons
                        .get(&(c, row_idx))
                        .cloned()
                        .unwrap_or(MissingReason::Missing);
                    missing.push((name.clone(), reason));
                }
                code => {
                    missing.push((
                        name.clone(),
                        self.missing_reasons[usize::from(code - CELL_REASON_BASE)].clone(),
                    ));
                }
            }
        }
        (
            self.dates[row_idx],
            self.instruments[row_idx],
            fields,
            missing,
        )
    }

    pub(super) fn retained_bytes(&self) -> u64 {
        let mut bytes = 64_u64;
        bytes = bytes
            .saturating_add(self.dates.capacity() as u64 * std::mem::size_of::<Date>() as u64)
            .saturating_add(
                self.instruments.capacity() as u64 * std::mem::size_of::<InstrumentId>() as u64,
            );
        for name in &self.field_names {
            bytes = bytes.saturating_add(
                std::mem::size_of::<FieldName>() as u64 + name.allocated_bytes() + 32,
            );
        }
        for col in &self.values {
            bytes = bytes.saturating_add(col.capacity() as u64 * std::mem::size_of::<f64>() as u64);
        }
        for col in &self.missing_codes {
            bytes = bytes.saturating_add(col.capacity() as u64);
        }
        for (col, set) in &self.materialized_columns {
            bytes = bytes.saturating_add(
                col.capacity() as u64
                    + set.capacity() as u64 * (std::mem::size_of::<Date>() as u64 + 8),
            );
        }
        bytes = bytes.saturating_add(
            self.overflow_reasons.capacity() as u64 * 64
                + self.missing_reasons.capacity() as u64
                    * std::mem::size_of::<MissingReason>() as u64,
        );
        bytes
    }
}
